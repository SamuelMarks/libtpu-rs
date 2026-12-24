//! `GemmWorkerPool` lifecycle, `SpmdWorkerSubteamScope`, and `F32`/`BF16` GEMM parity tests.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[test]
fn test_worker_pool_drop_and_decode_raw_elem() {
    let local_pool = GemmWorkerPool::new(2);
    assert_eq!(local_pool.worker_count(), 2);
    let single_idle = GemmWorkDescriptor {
        kind: GemmWorkKind::Idle,
        total_rows: 1,
        rows_per_shard: 1,
        shard_count: 1,
        ..GemmWorkDescriptor::default()
    };
    local_pool.dispatch_descriptor(single_idle);
    let surplus_idle = GemmWorkDescriptor {
        kind: GemmWorkKind::Idle,
        total_rows: 1,
        rows_per_shard: 1,
        shard_count: 3,
        ..GemmWorkDescriptor::default()
    };
    local_pool.dispatch_descriptor(surplus_idle);
    drop(local_pool);

    let f32_b = 2.5_f32.to_le_bytes();
    assert!((decode_raw_elem_to_f32(ElementType::F32, &f32_b, 0) - 2.5).abs() < 1e-6);
    assert_eq!(decode_raw_elem_to_f32(ElementType::F32, &f32_b, 9), 0.0);

    let bf16_b = [0x00_u8, 0x40_u8];
    assert!((decode_raw_elem_to_f32(ElementType::Bf16, &bf16_b, 0) - 2.0).abs() < 1e-6);
    assert_eq!(decode_raw_elem_to_f32(ElementType::Bf16, &bf16_b, 9), 0.0);

    let f16_b = half::f16::from_f32(-1.5).to_le_bytes();
    assert!((decode_raw_elem_to_f32(ElementType::F16, &f16_b, 0) + 1.5).abs() < 1e-6);
    assert_eq!(decode_raw_elem_to_f32(ElementType::F16, &f16_b, 9), 0.0);

    assert!(decode_raw_elem_to_f32(ElementType::F8E4M3Fn, &[0x38], 0) > 0.0);
    assert_eq!(
        decode_raw_elem_to_f32(ElementType::F8E4M3Fn, &[0x38], 9),
        0.0
    );
    assert!(decode_raw_elem_to_f32(ElementType::F8E5M2, &[0x3c], 0) > 0.0);
    assert_eq!(decode_raw_elem_to_f32(ElementType::F8E5M2, &[0x3c], 9), 0.0);

    assert_eq!(decode_raw_elem_to_f32(ElementType::S8, &[0xfe], 0), -2.0);
    assert_eq!(decode_raw_elem_to_f32(ElementType::S8, &[0xfe], 9), 0.0);
    assert_eq!(decode_raw_elem_to_f32(ElementType::U8, &[7], 0), 7.0);
    assert_eq!(decode_raw_elem_to_f32(ElementType::U8, &[7], 9), 0.0);

    let s32_b = (-11_i32).to_le_bytes();
    assert_eq!(decode_raw_elem_to_f32(ElementType::S32, &s32_b, 0), -11.0);
    assert_eq!(decode_raw_elem_to_f32(ElementType::S32, &s32_b, 9), 0.0);
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_panel_packers_and_strided_gemm_edge_cases() {
    let mut pa = Vec::new();
    pack_panel_a(&[], 1, 1, 0, 0, 4, &mut pa);
    assert_eq!(pa.len(), 0);
    pack_panel_a(&[1.0, 2.0, 3.0, 4.0], 2, 2, 2, 2, 4, &mut pa);
    assert_eq!(pa.len(), 8);
    pack_panel_a(&[1.0], 4, 1, 4, 4, 4, &mut pa);
    assert_eq!(pa.len(), 16);

    pack_panel_a_bytes(ElementType::F32, &[], 0, 1, 1, 0, 0, 4, &mut pa);
    assert_eq!(pa.len(), 0);
    pack_panel_a_bytes(ElementType::F32, &[1_u8, 2], 0, 2, 1, 2, 2, 4, &mut pa);
    assert_eq!(pa.len(), 8);
    pack_panel_a_bytes(ElementType::Bf16, &[1_u8], 0, 2, 1, 2, 2, 4, &mut pa);
    assert_eq!(pa.len(), 8);
    pack_panel_a_bytes(ElementType::F8E4M3Fn, &[0x38], 0, 2, 1, 2, 2, 4, &mut pa);
    assert_eq!(pa.len(), 8);
    pack_panel_a_bytes(ElementType::S8, &[3_u8, 4, 5, 6], 0, 2, 1, 2, 2, 4, &mut pa);
    assert_eq!(pa.first().copied(), Some(3.0));

    let mut pb = Vec::new();
    pack_panel_b(&[], 1, 1, 0, 0, 8, &mut pb);
    assert_eq!(pb.len(), 0);
    pack_panel_b(&[1.0, 2.0, 3.0, 4.0], 2, 2, 2, 2, 8, &mut pb);
    assert_eq!(pb.len(), 16);
    pack_panel_b(&[1.0], 8, 1, 4, 8, 8, &mut pb);
    assert_eq!(pb.len(), 32);

    pack_panel_b_bytes(ElementType::F32, &[], 0, 1, 1, 0, 0, 8, &mut pb);
    assert_eq!(pb.len(), 0);
    pack_panel_b_bytes(ElementType::F32, &[1_u8, 2], 0, 2, 1, 2, 2, 8, &mut pb);
    assert_eq!(pb.len(), 16);
    pack_panel_b_bytes(ElementType::Bf16, &[1_u8], 0, 2, 1, 2, 2, 8, &mut pb);
    assert_eq!(pb.len(), 16);
    pack_panel_b_bytes(ElementType::F8E4M3Fn, &[0x38], 0, 2, 1, 2, 2, 8, &mut pb);
    assert_eq!(pb.len(), 16);
    pack_panel_b_bytes(ElementType::S8, &[2_u8, 3, 4, 5], 0, 2, 1, 2, 2, 8, &mut pb);
    assert_eq!(pb.first().copied(), Some(2.0));

    let mut empty_c = [0.0_f32; 4];
    multiply_packed_panels_into_c(
        &[],
        &[],
        0,
        0,
        0,
        2,
        0,
        0,
        SimdIsaLevel::ScalarPortable,
        true,
        &mut empty_c,
    );

    assert_eq!(
        batched_strided_gemm_bytes_with_isa(
            ElementType::F32,
            &[],
            &[],
            0,
            2,
            2,
            2,
            [4, 2, 1],
            [4, 2, 1],
            None,
        ),
        [] as [f32; 0]
    );
    assert_eq!(
        batched_strided_gemm_bytes_with_isa(
            ElementType::F32,
            &[],
            &[],
            1,
            2,
            0,
            2,
            [0, 0, 1],
            [0, 0, 1],
            None,
        ),
        vec![0.0; 4]
    );
    let one_row_lhs = vec![0_u8; 256 * 4];
    let one_row_rhs = vec![0_u8; 256 * 256 * 4];
    let one_row_out = batched_strided_gemm_bytes_with_isa(
        ElementType::F32,
        &one_row_lhs,
        &one_row_rhs,
        1,
        1,
        256,
        256,
        [256, 256, 1],
        [65_536, 256, 1],
        Some(SimdIsaLevel::ScalarPortable),
    );
    assert_eq!(one_row_out.len(), 256);
}

#[test]
fn test_dot_general_multi_axis_fallbacks() {
    let mk_shape = |dims: &[i64]| Shape {
        element_type: ElementType::F32,
        dims: dims.to_vec(),
        dynamic_dims: vec![false; dims.len()],
        layout: MemoryLayout::default_tpu_tiled(dims.len()),
    };
    let raw_zeros = vec![0_u8; 64];
    for attrs in [
        InstructionAttrs {
            input_shapes: vec![mk_shape(&[2, 2, 2, 2]), mk_shape(&[2, 2, 2, 2])],
            dot_lhs_batch_dims: vec![0, 1],
            dot_rhs_batch_dims: vec![0, 1],
            dot_lhs_contracting_dims: vec![3],
            dot_rhs_contracting_dims: vec![2],
            ..InstructionAttrs::default()
        },
        InstructionAttrs {
            input_shapes: vec![mk_shape(&[2, 2, 2]), mk_shape(&[2, 2])],
            dot_lhs_batch_dims: vec![0],
            dot_rhs_batch_dims: Vec::new(),
            dot_lhs_contracting_dims: vec![2],
            dot_rhs_contracting_dims: vec![0],
            ..InstructionAttrs::default()
        },
        InstructionAttrs {
            input_shapes: vec![mk_shape(&[2, 2, 2]), mk_shape(&[2, 2])],
            dot_lhs_contracting_dims: vec![2],
            dot_rhs_contracting_dims: vec![0],
            ..InstructionAttrs::default()
        },
        InstructionAttrs {
            input_shapes: vec![mk_shape(&[2, 2]), mk_shape(&[2, 2, 2])],
            dot_lhs_contracting_dims: vec![1],
            dot_rhs_contracting_dims: vec![0],
            ..InstructionAttrs::default()
        },
        InstructionAttrs {
            input_shapes: vec![mk_shape(&[2, 2, 2]), mk_shape(&[2, 2, 2])],
            dot_lhs_contracting_dims: vec![1, 2],
            dot_rhs_contracting_dims: vec![0, 1],
            ..InstructionAttrs::default()
        },
    ] {
        let res = eval_dot_general_bytes_fast(
            ElementType::F32,
            ElementType::F32,
            &raw_zeros,
            &raw_zeros,
            &attrs,
        );
        assert!(res.is_some());
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_grouped_depthwise_convolution_branches() {
    let mk_shape = |dims: &[i64]| Shape {
        element_type: ElementType::F32,
        dims: dims.to_vec(),
        dynamic_dims: vec![false; dims.len()],
        layout: MemoryLayout::default_tpu_tiled(dims.len()),
    };
    let dw_in = mk_shape(&[2, 4, 2]);
    let dw_ker_4 = mk_shape(&[2, 1, 4]);
    let dw_ker_1 = mk_shape(&[2, 1, 1]);
    let dw_x = vec![1.0_f64; 16];
    let dw_w = vec![0.5_f64; 8];

    let dw_attrs_hit = InstructionAttrs {
        input_shapes: vec![dw_in.clone(), dw_ker_4.clone()],
        feature_group_count: 2,
        batch_group_count: 1,
        pad_edge_low: vec![1],
        pad_edge_high: vec![1],
        ..InstructionAttrs::default()
    };
    let dw_out = eval_convolution_nd_tiled(
        ElementType::F32,
        &dw_x,
        &dw_w,
        &dw_in,
        &dw_ker_4,
        &dw_attrs_hit,
    );
    assert_ne!(dw_out.len(), 0);

    let dw_attrs_fg1 = InstructionAttrs {
        feature_group_count: 1,
        ..dw_attrs_hit.clone()
    };
    let _ = eval_convolution_nd_tiled(
        ElementType::F32,
        &dw_x,
        &dw_w,
        &dw_in,
        &dw_ker_4,
        &dw_attrs_fg1,
    );

    let batch_grouped_attrs = InstructionAttrs {
        feature_group_count: 2,
        batch_group_count: 2,
        ..dw_attrs_hit
    };
    let _ = eval_convolution_nd_tiled(
        ElementType::F32,
        &dw_x,
        &dw_w,
        &dw_in,
        &dw_ker_4,
        &batch_grouped_attrs,
    );

    let dw_attrs_co1 = InstructionAttrs {
        input_shapes: vec![dw_in.clone(), dw_ker_1.clone()],
        feature_group_count: 2,
        batch_group_count: 1,
        ..InstructionAttrs::default()
    };
    let _ = eval_convolution_nd_tiled(
        ElementType::F32,
        &dw_x,
        &dw_w,
        &dw_in,
        &dw_ker_1,
        &dw_attrs_co1,
    );

    let nested_pool = GemmWorkerPool::new(2);
    let visits = AtomicUsize::new(0);
    nested_pool.execute_parallel_items(3, 1, |_outer_start, outer_cnt| {
        for _ in 0..outer_cnt {
            nested_pool.execute_parallel_items(3, 1, |_inner_start, inner_cnt| {
                visits.fetch_add(inner_cnt, Ordering::Relaxed);
            });
        }
    });
    assert_eq!(visits.load(Ordering::Relaxed), 9);

    // Cover remaining edge branches: `execute_parallel_items(0, ...)`, `Idle` / `None` callback / out-of-range shard,
    // `kc_len == 0` / `k == 0` panel helpers, `num_pc > 16` (`K = 2176`) + `k * n > 2_097_152` streaming L2 window fallback,
    // parallel `pack_f32_to_bytes(Bf16)` (`>= 32_768` + `NaN`), and `batched_tiled_gemm_f32_with_precision` short-slice fallbacks:
    nested_pool.execute_parallel_items(0, 1, |_, _| {});
    GemmWorkerPool::run_descriptor_shard(
        &GemmWorkDescriptor {
            kind: GemmWorkKind::Idle,
            total_rows: 4,
            rows_per_shard: 2,
            ..GemmWorkDescriptor::default()
        },
        0,
    );
    GemmWorkerPool::run_descriptor_shard(
        &GemmWorkDescriptor {
            kind: GemmWorkKind::ParallelCallback,
            total_rows: 4,
            rows_per_shard: 2,
            callback_fn: None,
            ..GemmWorkDescriptor::default()
        },
        0,
    );
    GemmWorkerPool::run_descriptor_shard(
        &GemmWorkDescriptor {
            kind: GemmWorkKind::Idle,
            total_rows: 2,
            rows_per_shard: 2,
            ..GemmWorkDescriptor::default()
        },
        3,
    );

    let mut zero_out = [0.0_f32; 16];
    multiply_packed_panels_into_c(
        &[],
        &[],
        4,
        0,
        4,
        4,
        0,
        0,
        SimdIsaLevel::ScalarPortable,
        false,
        &mut zero_out,
    );
    multiply_all_pc_panels_into_c(
        &[],
        &[],
        4,
        0,
        4,
        4,
        0,
        0,
        SimdIsaLevel::ScalarPortable,
        &mut zero_out,
    );

    // `K = 2176` (`num_pc = 17 > 16`, `!in_l2_window`) and `K * N = 2176 * 1024 > 2_097_152`
    let m_big = 24_usize;
    let k_big = 2176_usize;
    let n_big = 1024_usize;
    let a_big = vec![0.5_f32; m_big * k_big];
    let b_big = vec![0.25_f32; k_big * n_big];
    let out_f32_big = batched_tiled_gemm_f32_with_isa(
        &a_big,
        &b_big,
        1,
        m_big,
        k_big,
        n_big,
        Some(SimdIsaLevel::ScalarPortable),
    );
    assert_eq!(out_f32_big.len(), m_big * n_big);

    let out_strided_big = batched_strided_gemm_bytes_with_precision(
        ElementType::F32,
        bytemuck::cast_slice(&a_big),
        bytemuck::cast_slice(&b_big),
        1,
        m_big,
        k_big,
        n_big,
        [m_big * k_big, k_big, 1],
        [k_big * n_big, n_big, 1],
        PrecisionMode::HighestF32,
        Some(SimdIsaLevel::ScalarPortable),
    );
    assert_eq!(out_strided_big.len(), m_big * n_big);

    // Short-slice & `k = 1` precision fallbacks
    let short_prec = batched_tiled_gemm_f32_with_precision(
        &[1.0_f32; 4],
        &[1.0_f32; 4],
        1,
        64,
        64,
        64,
        PrecisionMode::HighestF32,
        Some(SimdIsaLevel::ScalarPortable),
    );
    assert_eq!(short_prec.len(), 64 * 64);
    let full_lhs_short_rhs_prec = batched_tiled_gemm_f32_with_precision(
        &[1.0_f32; 64 * 64],
        &[1.0_f32; 4],
        1,
        64,
        64,
        64,
        PrecisionMode::HighestF32,
        Some(SimdIsaLevel::ScalarPortable),
    );
    assert_eq!(full_lhs_short_rhs_prec.len(), 64 * 64);
    let full_prec_par = batched_tiled_gemm_f32_with_precision(
        &[1.0_f32; 64 * 64],
        &[1.0_f32; 64 * 64],
        1,
        64,
        64,
        64,
        PrecisionMode::HighestF32,
        Some(SimdIsaLevel::ScalarPortable),
    );
    assert_eq!(full_prec_par.len(), 64 * 64);
    assert!(!in_l2_window(0));
    assert!(in_l2_window(1));
    assert!(!in_l2_window(17));
    let k1_bf16 = batched_tiled_gemm_f32_with_precision(
        &[1.0_f32; 4],
        &[2.0_f32; 4],
        1,
        4,
        1,
        4,
        PrecisionMode::DefaultBf16,
        Some(SimdIsaLevel::ScalarPortable),
    );
    assert_eq!(k1_bf16.len(), 16);
    let short_bf16 = batched_tiled_gemm_f32_with_precision(
        &[1.0_f32; 2],
        &[1.0_f32; 2],
        1,
        4,
        4,
        4,
        PrecisionMode::DefaultBf16,
        Some(SimdIsaLevel::ScalarPortable),
    );
    assert_eq!(short_bf16.len(), 16);

    // `pack_f32_to_bytes(ElementType::Bf16)` small + parallel (`>= 32_768`) with `NaN`
    let small_bf16_packed = pack_f32_to_bytes(ElementType::Bf16, &[f32::NAN, 1.5_f32]);
    assert_eq!(small_bf16_packed.len(), 4);
    let mut large_vals = vec![1.25_f32; 65_536];
    if let Some(first) = large_vals.first_mut() {
        *first = f32::NAN;
    }
    let large_bf16_packed = pack_f32_to_bytes(ElementType::Bf16, &large_vals);
    assert_eq!(large_bf16_packed.len(), 131_072);

    // Exercise `CacheBlockingParams` across L2/L3 cache hierarchies and `PackedPanelCache` LRU + HBM slab hit/miss
    let blk_zen4 =
        CacheBlockingParams::for_isa_and_caches(SimdIsaLevel::X86Avx512Bf16, 1_048_576, 33_554_432);
    let blk_zen3 =
        CacheBlockingParams::for_isa_and_caches(SimdIsaLevel::X86Avx2Fma, 524_288, 16_777_216);
    let blk_arm =
        CacheBlockingParams::for_isa_and_caches(SimdIsaLevel::Aarch64Neon, 131_072, 16_777_216);
    assert!(blk_zen4.mc >= blk_zen3.mc && blk_zen3.mc >= blk_arm.mc);
    assert_eq!(blk_zen4.kc, GEMM_KC);
    assert!(blk_zen4.nc >= blk_zen3.nc);

    let mut pcache = PackedPanelCache::new(1);
    let k1 = PackedPanelCacheKey {
        immutable_token: 1,
        k: 128,
        n: 128,
        jc_offset: 0,
        nc_len: 128,
        rhs_row_stride: 128,
        rhs_col_stride: 1,
        in_elem_type_raw: ElementType::F32.as_raw(),
        cast_fold_kind: crate::types::DotOperandCastFoldKind::NoCastFold,
        round_f32_to_bf16: false,
        isa_raw: SimdIsaLevel::ScalarPortable.as_raw(),
    };
    let k2 = PackedPanelCacheKey {
        immutable_token: 2,
        ..k1
    };
    assert!(pcache.get(&k1).is_none());
    pcache.insert(k1, Arc::new(vec![1.0_f32; 16]));
    pcache.insert(k1, Arc::new(vec![2.0_f32; 16]));
    assert!(pcache.get(&k1).is_some());
    pcache.insert(k2, Arc::new(vec![3.0_f32; 16]));
    assert!(pcache.get(&k1).is_none());
    assert_eq!(pcache.stats().0, 1);
    pcache.clear();
    assert_eq!(pcache.stats(), (0, 0, 0));

    // Exercise HBM slab token `PackedPanelCache` miss -> hit across consecutive warm GEMMs
    global_packed_panel_cache().lock().clear();
    let mut hbm = SparseHbmStore::new();
    let m_dim = 128_usize;
    let k_dim = 128_usize;
    let n_dim = 128_usize;
    let a_f32 = vec![0.5_f32; m_dim * k_dim];
    let b_f32 = vec![0.25_f32; k_dim * n_dim];
    hbm.write_owned_bytes(0x2000_0000, bytemuck::cast_slice(&b_f32).to_vec());
    if let Some(b_slice) = hbm.contiguous_slice(0x2000_0000, k_dim * n_dim * 4) {
        let out_miss = batched_strided_gemm_bytes_with_precision(
            ElementType::F32,
            bytemuck::cast_slice(&a_f32),
            b_slice,
            1,
            m_dim,
            k_dim,
            n_dim,
            [m_dim * k_dim, k_dim, 1],
            [k_dim * n_dim, n_dim, 1],
            PrecisionMode::HighestF32,
            Some(SimdIsaLevel::ScalarPortable),
        );
        let out_hit = batched_strided_gemm_bytes_with_precision(
            ElementType::F32,
            bytemuck::cast_slice(&a_f32),
            b_slice,
            1,
            m_dim,
            k_dim,
            n_dim,
            [m_dim * k_dim, k_dim, 1],
            [k_dim * n_dim, n_dim, 1],
            PrecisionMode::HighestF32,
            Some(SimdIsaLevel::ScalarPortable),
        );
        assert_eq!(out_miss, out_hit);
        assert!(global_packed_panel_cache().lock().stats().1 >= 1);
        let out_seq_miss = batched_strided_gemm_bytes_with_precision(
            ElementType::F32,
            bytemuck::cast_slice(&a_f32),
            b_slice,
            1,
            4,
            8,
            8,
            [32, 8, 1],
            [64, 8, 1],
            PrecisionMode::HighestF32,
            Some(SimdIsaLevel::ScalarPortable),
        );
        let out_seq_hit = batched_strided_gemm_bytes_with_precision(
            ElementType::F32,
            bytemuck::cast_slice(&a_f32),
            b_slice,
            1,
            4,
            8,
            8,
            [32, 8, 1],
            [64, 8, 1],
            PrecisionMode::HighestF32,
            Some(SimdIsaLevel::ScalarPortable),
        );
        assert_eq!(out_seq_miss, out_seq_hit);
    }

    // Exercise `SpmdWorkerSubteamScope` across all 4 sub-team slots (`0..4`) + single-device scope (`num_spmd_devices == 1`)
    for shard_id in 0..4 {
        let _scope = SpmdWorkerSubteamScope::enter(shard_id, 4);
        assert!(!std::ptr::eq(
            active_gemm_worker_pool(),
            global_gemm_worker_pool()
        ));
        let sub_out = batched_tiled_gemm_f32(&a_f32, &b_f32, 1, m_dim, k_dim, n_dim);
        assert_eq!(sub_out.len(), m_dim * n_dim);
    }
    let mut short_out = [0.0_f32; 1];
    batched_strided_gemm_bytes_into_f32(
        ElementType::F32,
        &[0_u8; 16],
        &[0_u8; 16],
        1,
        2,
        2,
        2,
        [4, 2, 1],
        [4, 2, 1],
        PrecisionMode::HighestF32,
        None,
        &mut short_out,
    );
    let empty_dot_attrs = InstructionAttrs {
        input_shapes: vec![
            Shape {
                element_type: ElementType::F32,
                dims: vec![0, 4],
                dynamic_dims: vec![false, false],
                layout: MemoryLayout::default_tpu_tiled(2),
            },
            Shape {
                element_type: ElementType::F32,
                dims: vec![4, 2],
                dynamic_dims: vec![false, false],
                layout: MemoryLayout::default_tpu_tiled(2),
            },
        ],
        dot_lhs_contracting_dims: vec![1],
        dot_rhs_contracting_dims: vec![0],
        ..InstructionAttrs::default()
    };
    assert_eq!(
        eval_dot_general_bytes_fast(
            ElementType::F32,
            ElementType::F32,
            &[],
            &[0_u8; 32],
            &empty_dot_attrs
        ),
        Some(Vec::new())
    );
    let _single_scope = SpmdWorkerSubteamScope::enter(0, 1);
    assert!(std::ptr::eq(
        active_gemm_worker_pool(),
        global_gemm_worker_pool()
    ));

    // Cover `batch == 1 && active_shards < 2` (`m = 2` two-row matrix above `GEMM_PARALLEL_THRESHOLD`)
    // and `max_strip_elems > MAX_CACHED_PACKED_STRIP_F32_LEN` (`k = 16_512, n = 512`)
    let vec_lhs = vec![1.0_f32; 2 * 2048];
    let mat_rhs = vec![0.5_f32; 2048 * 2048];
    let vm_out = batched_tiled_gemm_f32(&vec_lhs, &mat_rhs, 1, 2, 2048, 2048);
    assert_eq!(vm_out.len(), 2 * 2048);
    let vm_bytes_out = batched_strided_gemm_bytes_with_precision(
        ElementType::Pred,
        &vec![1_u8; 2 * 2048],
        &vec![1_u8; 2048 * 2048],
        1,
        2,
        2048,
        2048,
        [2 * 2048, 2048, 1],
        [2048 * 2048, 2048, 1],
        PrecisionMode::HighestF32,
        Some(SimdIsaLevel::ScalarPortable),
    );
    assert_eq!(vm_bytes_out.len(), 2 * 2048);

    let tall_k = 16_512_usize;
    let strip_n = 512_usize;
    let tall_lhs = vec![1_u8; 8 * tall_k];
    let tall_rhs = vec![1_u8; tall_k * strip_n];
    let tall_out = batched_strided_gemm_bytes_with_precision(
        ElementType::Pred,
        &tall_lhs,
        &tall_rhs,
        1,
        8,
        tall_k,
        strip_n,
        [8 * tall_k, tall_k, 1],
        [tall_k * strip_n, strip_n, 1],
        PrecisionMode::HighestF32,
        Some(SimdIsaLevel::ScalarPortable),
    );
    assert_eq!(tall_out.len(), 8 * strip_n);

    // Exercise `batched_bf16_pair_gemm_bytes_into_f32` (`bf16x2` interleaved `12x32` panels)
    // across `Bf16`, `F8E4M3Fn`, `F8E5M2`, strided/unaligned/short slices, `in_l2_window` vs
    // `K > 2048`, `PackedPanelCache` miss -> hit, and `ScalarPortable` vs `X86Avx512Fp16Fp8`!
    let mut empty_pair_out = [0.0_f32; 4];
    batched_bf16_pair_gemm_bytes_into_f32(
        ElementType::Bf16,
        &[],
        &[],
        1,
        2,
        0,
        2,
        [0, 0, 1],
        [0, 0, 1],
        SimdIsaLevel::ScalarPortable,
        &mut empty_pair_out,
    );
    for dt in [
        ElementType::Bf16,
        ElementType::F8E4M3Fn,
        ElementType::F8E5M2,
    ] {
        let bw = dt.byte_size();
        // 1. Strided small (`col_stride == 2`) + short raw slice fallback
        let m_s = 13_usize;
        let k_s = 17_usize;
        let n_s = 35_usize;
        let raw_a = vec![0x3C_u8; m_s * k_s * 2 * bw];
        let raw_b = vec![0x38_u8; k_s * n_s * 2 * bw];
        let mut out_sc = vec![0.0_f32; m_s * n_s];
        let mut out_av = vec![0.0_f32; m_s * n_s];
        batched_bf16_pair_gemm_bytes_into_f32(
            dt,
            &raw_a,
            &raw_b,
            1,
            m_s,
            k_s,
            n_s,
            [m_s * k_s * 2, k_s * 2, 2],
            [k_s * n_s * 2, n_s * 2, 2],
            SimdIsaLevel::ScalarPortable,
            &mut out_sc,
        );
        batched_bf16_pair_gemm_bytes_into_f32(
            dt,
            raw_a.get(..8).unwrap_or(&[]),
            raw_b.get(..8).unwrap_or(&[]),
            1,
            m_s,
            k_s,
            n_s,
            [m_s * k_s, k_s, 1],
            [k_s * n_s, n_s, 1],
            SimdIsaLevel::X86Avx512Fp16Fp8,
            &mut out_av,
        );

        // 2. Parallel + `SparseHbmStore` `PackedPanelCache` miss -> hit (`64 x 128 x 64`)
        let mp = 64_usize;
        let kp = 128_usize;
        let np = 64_usize;
        let a_contig = vec![0x3C_u8; mp * kp * bw];
        let b_contig = vec![0x38_u8; kp * np * bw];
        let mut hbm_bf = SparseHbmStore::new();
        hbm_bf.write_owned_bytes(0x3000_0000, b_contig.clone());
        if let Some(b_hbm) = hbm_bf.contiguous_slice(0x3000_0000, b_contig.len()) {
            let mut miss_out = vec![0.0_f32; mp * np];
            let mut hit_out = vec![0.0_f32; mp * np];
            batched_bf16_pair_gemm_bytes_into_f32(
                dt,
                &a_contig,
                b_hbm,
                1,
                mp,
                kp,
                np,
                [mp * kp, kp, 1],
                [kp * np, np, 1],
                SimdIsaLevel::ScalarPortable,
                &mut miss_out,
            );
            batched_bf16_pair_gemm_bytes_into_f32(
                dt,
                &a_contig,
                b_hbm,
                1,
                mp,
                kp,
                np,
                [mp * kp, kp, 1],
                [kp * np, np, 1],
                SimdIsaLevel::ScalarPortable,
                &mut hit_out,
            );
            assert_eq!(miss_out, hit_out);
            // Also non-parallel cached miss -> hit (`m = 1, k = 8, n = 8`)
            let mut sm_miss = [0.0_f32; 8];
            let mut sm_hit = [0.0_f32; 8];
            batched_bf16_pair_gemm_bytes_into_f32(
                dt,
                &a_contig,
                b_hbm,
                1,
                1,
                8,
                8,
                [8, 8, 1],
                [64, 8, 1],
                SimdIsaLevel::ScalarPortable,
                &mut sm_miss,
            );
            batched_bf16_pair_gemm_bytes_into_f32(
                dt,
                &a_contig,
                b_hbm,
                1,
                1,
                8,
                8,
                [8, 8, 1],
                [64, 8, 1],
                SimdIsaLevel::ScalarPortable,
                &mut sm_hit,
            );
            assert_eq!(sm_miss, sm_hit);
        }
    }
    // 3. `K > 8192` (`!single_panel_l2`, `k = 8320`, uncached parallel) for both `F32` and fused `Bf16Bytes`
    let k_deep = 8320_usize;
    let a_deep = vec![0x3C_u8; 24 * k_deep * 2];
    let b_deep = vec![0x3C_u8; k_deep * 32 * 2];
    let mut out_deep = vec![0.0_f32; 24 * 32];
    batched_bf16_pair_gemm_bytes_into_f32(
        ElementType::Bf16,
        &a_deep,
        &b_deep,
        1,
        24,
        k_deep,
        32,
        [24 * k_deep, k_deep, 1],
        [k_deep * 32, 32, 1],
        SimdIsaLevel::X86Avx512Fp16Fp8,
        &mut out_deep,
    );
    assert_eq!(out_deep.len(), 24 * 32);
    let mut out_deep_bf16 = vec![0_u8; 24 * 32 * 2];
    batched_bf16_pair_gemm_bytes_into_bf16_bytes(
        ElementType::Bf16,
        &a_deep,
        &b_deep,
        1,
        24,
        k_deep,
        32,
        [24 * k_deep, k_deep, 1],
        [k_deep * 32, 32, 1],
        SimdIsaLevel::ScalarPortable,
        &mut out_deep_bf16,
    );
    assert_eq!(out_deep_bf16.len(), 24 * 32 * 2);
    let mut out_shallow_bf16 = vec![0_u8; 24 * 32 * 2];
    batched_bf16_pair_gemm_bytes_into_bf16_bytes(
        ElementType::Bf16,
        &a_deep,
        &b_deep,
        1,
        24,
        256,
        32,
        [24 * 256, 256, 1],
        [256 * 32, 32, 1],
        SimdIsaLevel::detect_host(),
        &mut out_shallow_bf16,
    );
    assert!(out_shallow_bf16.iter().any(|&b| b != 0));
    batched_bf16_pair_gemm_bytes_into_bf16_bytes(
        ElementType::Bf16,
        &[],
        &[],
        0,
        4,
        4,
        4,
        [16, 4, 1],
        [16, 4, 1],
        SimdIsaLevel::ScalarPortable,
        &mut [],
    );
    let mut zero_k_bf16 = [0xFF_u8; 32];
    batched_bf16_pair_gemm_bytes_into_bf16_bytes(
        ElementType::Bf16,
        &[],
        &[],
        1,
        4,
        0,
        4,
        [0, 0, 1],
        [0, 4, 1],
        SimdIsaLevel::ScalarPortable,
        &mut zero_k_bf16,
    );
    assert!(zero_k_bf16.iter().all(|&b| b == 0));

    // 4. Exercise `batched_strided_gemm_bytes_into_f32` AVX-512 BF16 dispatch, `batch = 2` (`b_idx > 0`),
    // empty/short early returns, `panel_words == 0`, and strided/truncated `pack_panel_{a,b}_*` branches.
    let mut routed_out = [0.0_f32; 32];
    batched_strided_gemm_bytes_into_f32(
        ElementType::Bf16,
        &[0x3C_u8; 64],
        &[0x3C_u8; 64],
        2,
        4,
        4,
        4,
        [16, 4, 1],
        [16, 4, 1],
        PrecisionMode::DefaultBf16,
        Some(SimdIsaLevel::X86Avx512Bf16),
        &mut routed_out,
    );
    assert!(routed_out.iter().all(|&v| v > 0.0));
    let mut avx2_wide_out = [0.0_f32; 64];
    for (m_test, dst_test) in [
        (4_usize, &mut routed_out[..16]),
        (16_usize, &mut avx2_wide_out[..]),
    ] {
        batched_strided_gemm_bytes_into_f32(
            ElementType::Bf16,
            &[0x3C_u8; 128],
            &[0x3C_u8; 128],
            1,
            m_test,
            4,
            4,
            [64, 4, 1],
            [16, 4, 1],
            PrecisionMode::DefaultBf16,
            Some(SimdIsaLevel::X86Avx2Fma),
            dst_test,
        );
        assert!(dst_test.iter().all(|&v| v > 0.0));
    }
    batched_bf16_pair_gemm_bytes_into_f32(
        ElementType::Bf16,
        &[],
        &[],
        0,
        4,
        4,
        4,
        [16, 4, 1],
        [16, 4, 1],
        SimdIsaLevel::ScalarPortable,
        &mut [],
    );
    batched_bf16_pair_gemm_bytes_into_f32(
        ElementType::Bf16,
        &[],
        &[],
        1,
        4,
        0,
        4,
        [0, 0, 1],
        [0, 4, 1],
        SimdIsaLevel::ScalarPortable,
        &mut routed_out,
    );
    batched_bf16_pair_gemm_bytes_into_f32(
        ElementType::Bf16,
        &[],
        &[],
        1,
        8,
        4,
        8,
        [32, 4, 1],
        [32, 8, 1],
        SimdIsaLevel::ScalarPortable,
        &mut [0.0_f32; 4],
    );

    let mut pair_tmp = Vec::new();
    pack_panel_a_bf16_pairs(
        ElementType::Bf16,
        &[],
        0,
        1,
        1,
        0,
        0,
        SimdIsaLevel::ScalarPortable,
        &mut pair_tmp,
    );
    pack_panel_b_bf16_pairs(
        ElementType::Bf16,
        &[],
        0,
        1,
        1,
        0,
        0,
        SimdIsaLevel::ScalarPortable,
        &mut pair_tmp,
    );
    pack_panel_a_bf16_pairs(
        ElementType::F8E4M3Fn,
        &[0x38_u8; 2],
        0,
        4,
        1,
        2,
        4,
        SimdIsaLevel::ScalarPortable,
        &mut pair_tmp,
    );
    pack_panel_b_bf16_pairs(
        ElementType::F8E4M3Fn,
        &[0x38_u8; 2],
        0,
        4,
        1,
        2,
        4,
        SimdIsaLevel::ScalarPortable,
        &mut pair_tmp,
    );

    let mut f32_panel = Vec::new();
    for dt in [ElementType::F32, ElementType::Bf16, ElementType::F8E4M3Fn] {
        for col_stride in [1_usize, 2_usize] {
            for raw in [&[0x3C_u8; 128][..], &[0x3C_u8; 5][..], &[0x3C_u8; 1][..]] {
                pack_panel_a_bytes(dt, raw, 0, 4, col_stride, 3, 3, 4, &mut f32_panel);
                pack_panel_b_bytes_with_rounding(
                    dt,
                    raw,
                    0,
                    4,
                    col_stride,
                    3,
                    3,
                    4,
                    false,
                    &mut f32_panel,
                );
                pack_panel_b_bytes_with_rounding(
                    dt,
                    raw,
                    0,
                    4,
                    col_stride,
                    3,
                    3,
                    4,
                    true,
                    &mut f32_panel,
                );
            }
        }
    }

    // Parallel `total_work >= effective_gemm_parallel_threshold()` with cached HBM slab RHS (miss + hit)
    let mut hbm_store = SparseHbmStore::new();
    let big_b_addr = 0x3000_0000_u64;
    hbm_store.reserve_huge_slab(big_b_addr, 65_536);
    hbm_store.write_bytes(big_b_addr, &vec![0x3C_u8; 65_536]);
    let big_b_hbm = hbm_store
        .contiguous_slice(big_b_addr, 65_536)
        .unwrap_or(&[]);
    let big_a = vec![0x3C_u8; 64 * 128 * 2];
    let mut big_out = vec![0.0_f32; 64 * 256];
    for _ in 0..3 {
        batched_bf16_pair_gemm_bytes_into_f32(
            ElementType::Bf16,
            &big_a,
            big_b_hbm,
            1,
            64,
            128,
            256,
            [8192, 128, 1],
            [32768, 256, 1],
            SimdIsaLevel::ScalarPortable,
            &mut big_out,
        );
    }
    assert!(big_out.first().copied().unwrap_or(0.0) > 0.0);

    // Sequential `total_work < effective_gemm_parallel_threshold()` with contiguous `F8E4M3Fn` (`col_stride == 1`)
    let small_fp8_a = [0x38_u8; 16];
    let small_fp8_b = [0x38_u8; 16];
    let mut small_fp8_out = [0.0_f32; 16];
    batched_bf16_pair_gemm_bytes_into_f32(
        ElementType::F8E4M3Fn,
        &small_fp8_a,
        &small_fp8_b,
        1,
        4,
        4,
        4,
        [16, 4, 1],
        [16, 4, 1],
        SimdIsaLevel::X86Avx512Fp16Fp8,
        &mut small_fp8_out,
    );
    assert_eq!(small_fp8_out.first().copied(), Some(4.0));

    // Large single-row (`m = 1`, `total_work >= threshold` but `total_rows < 2`) sequential fallback
    let row1_a = vec![0x3C_u8; 1024 * 2];
    let row1_b = vec![0x3C_u8; 1024 * 1024 * 2];
    let mut row1_out = vec![0.0_f32; 1024];
    batched_bf16_pair_gemm_bytes_into_f32(
        ElementType::Bf16,
        &row1_a,
        &row1_b,
        1,
        1,
        1024,
        1024,
        [1024, 1024, 1],
        [1_048_576, 1024, 1],
        SimdIsaLevel::ScalarPortable,
        &mut row1_out,
    );
    assert!(row1_out.first().copied().unwrap_or(0.0) > 0.1);

    // `batched_strided_gemm_bytes_into_f32` with `batch = 2` and `active_shards == 1` (`total_rows == 4 <= mr`)
    // vs `active_shards >= 2` (`total_rows == 32 > mr`) when `total_work >= threshold`
    let f32_rhs_big = vec![0_u8; 512 * 256 * 4];
    let f32_lhs_4 = vec![0_u8; 4 * 512 * 4];
    let mut f32_out_4 = vec![0.0_f32; 4 * 256];
    batched_strided_gemm_bytes_into_f32(
        ElementType::F32,
        &f32_lhs_4,
        &f32_rhs_big,
        2,
        2,
        512,
        256,
        [2 * 512, 512, 1],
        [0, 256, 1],
        PrecisionMode::HighestF32,
        Some(SimdIsaLevel::ScalarPortable),
        &mut f32_out_4,
    );
    let f32_lhs_32 = vec![0_u8; 32 * 512 * 4];
    let mut f32_out_32 = vec![0.0_f32; 32 * 256];
    batched_strided_gemm_bytes_into_f32(
        ElementType::F32,
        &f32_lhs_32,
        &f32_rhs_big,
        2,
        16,
        512,
        256,
        [16 * 512, 512, 1],
        [0, 256, 1],
        PrecisionMode::HighestF32,
        Some(SimdIsaLevel::ScalarPortable),
        &mut f32_out_32,
    );

    // Phase 1 §4.3: Exercise `compute_effective_gemm_parallel_threshold`, `resolve_spmd_subteam_threads`,
    // and `current_spmd_subteam_threads` across single-device, non-oversubscribed 4-chip, oversubscribed,
    // and 1-thread-per-chip 8-chip virtual SPMD regimes.
    assert_eq!(current_spmd_subteam_threads(), None);
    assert_eq!(
        compute_effective_gemm_parallel_threshold(12, None),
        GEMM_PARALLEL_THRESHOLD
    );
    let chips4 = crate::types::VirtualSpmdShardCount(4);
    let sub1 = crate::types::SubteamThreadsPerVirtualChip(1);
    let sub3 = crate::types::SubteamThreadsPerVirtualChip(3);
    let sub4 = crate::types::SubteamThreadsPerVirtualChip(4);
    assert_eq!(
        compute_effective_gemm_parallel_threshold(12, Some((chips4, sub1))),
        usize::MAX
    );
    assert_eq!(
        compute_effective_gemm_parallel_threshold(12, Some((chips4, sub3))),
        GEMM_PARALLEL_THRESHOLD * 4
    );
    assert_eq!(
        compute_effective_gemm_parallel_threshold(12, Some((chips4, sub4))),
        SPMD_SUBTEAM_GEMM_PARALLEL_THRESHOLD
    );
    {
        let _scope = SpmdWorkerSubteamScope::enter(1, 4);
        assert!(current_spmd_subteam_threads().is_some());
        assert!(resolve_spmd_subteam_threads(4).as_usize() >= 1);
    }
    assert_eq!(current_spmd_subteam_threads(), None);

    let hc8 = PhysicalCoreCount(8);
    assert_eq!(
        parse_subteam_threads_from_init_args(None, hc8, chips4),
        None
    );
    assert_eq!(
        parse_subteam_threads_from_init_args(Some("--other=1"), hc8, chips4),
        None
    );
    assert_eq!(
        parse_subteam_threads_from_init_args(
            Some("--xla_tpu_virtual_chip_threads=auto"),
            hc8,
            chips4
        ),
        Some(crate::types::SubteamThreadsPerVirtualChip(2))
    );
    assert_eq!(
        parse_subteam_threads_from_init_args(Some("--xla_tpu_virtual_chip_threads=2"), hc8, chips4),
        Some(crate::types::SubteamThreadsPerVirtualChip(2))
    );
    assert_eq!(
        parse_subteam_threads_from_init_args(
            Some("--xla_tpu_virtual_chip_threads=0 --xla_tpu_virtual_chip_threads=bad"),
            hc8,
            chips4
        ),
        None
    );
    assert_eq!(
        parse_subteam_threads_from_init_args(
            Some("--xla_tpu_virtual_chip_threads=2 --other_flag=1"),
            hc8,
            chips4
        ),
        Some(crate::types::SubteamThreadsPerVirtualChip(2))
    );

    // Cover `pack_panel_b_bf16_pairs_into_slice` truncated `F32` fallback (`bf16_bfmmla_driver.rs:159`)
    // and `skinny_n_parallel` (`total_work < effective_gemm_parallel_threshold() && skinny_n_parallel`)
    // across both `Aarch64NeonBf16` (`bf16_bfmmla_driver.rs:1023`) and `Aarch64Neon` (`bnns_accelerate.rs:1186`)
    // inside an 8-chip oversubscribed `SpmdWorkerSubteamScope` (`effective_gemm_parallel_threshold() == 1_048_576`).
    let mut short_b_panel = [0_u32; 64];
    pack_panel_b_bf16_pairs_into_slice(
        ElementType::F32,
        &[0_u8; 4],
        0,
        4,
        1,
        4,
        4,
        SimdIsaLevel::Aarch64Neon,
        &mut short_b_panel,
    );
    {
        let _scope64 = SpmdWorkerSubteamScope::enter(0, 64);
        let skinny_a = vec![0_u8; 2 * 512 * 2];
        let skinny_b = vec![0_u8; 512 * 512 * 2];
        let mut skinny_c = vec![0.0_f32; 2 * 512];
        for isa in [SimdIsaLevel::Aarch64NeonBf16, SimdIsaLevel::Aarch64Neon] {
            batched_bf16_pair_gemm_typed_into_f32(
                Bf16PairGemmTypes::homogeneous(ElementType::Bf16),
                &skinny_a,
                &skinny_b,
                1,
                2,
                512,
                512,
                [1024, 512, 1],
                [512 * 512, 512, 1],
                isa,
                &mut skinny_c,
            );
        }
    }
}
