//! Unit tests for `ExecutionScratchPool`, `TypedRegisterSlot`, `ThreeFry`, `Iota`, and `Pad`.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Exercises `f32_to_bf16_bits_rne`, `ExecutionScratchPool::new`, all typed freelists, and TLS exit drop.
#[test]
fn test_bf16_rne_and_scratch_pool_bytes_f32_f64() {
    thread_local! {
        pub(super) static COPY_TLS_SENTINEL: u32 = const { 0x5A5A_u32 };
    }
    COPY_TLS_SENTINEL.with(|&v| assert_eq!(v, 0x5A5A_u32));
    assert_eq!(f32_to_bf16_bits_rne(f32::NAN), 0x7FC0_u16);
    assert_eq!(f32_to_bf16_bits_rne(1.5_f32), 0x3FC0_u16);
    assert_eq!(f32_to_bf16_bits_rne(f32::from_bits(0x3F80_8000)), 0x3F80);
    assert_eq!(f32_to_bf16_bits_rne(f32::from_bits(0x3F81_8000)), 0x3F82);

    let mut pool = ExecutionScratchPool::new();
    let b0 = pool.take_bytes(4);
    assert!(b0.capacity() >= 4);
    pool.recycle_bytes(Vec::new());
    pool.recycle_bytes(Vec::with_capacity(MAX_SCRATCH_RETAIN_BYTES + 1));
    pool.recycle_bytes(b0);
    let b1 = pool.take_bytes(64);
    assert!(b1.capacity() >= 64);
    pool.recycle_bytes(b1);
    let b2 = pool.take_bytes(8);
    assert!(b2.capacity() >= 64);
    pool.recycle_bytes(b2);
    for _ in 0..=MAX_SCRATCH_POOL_VECS {
        pool.recycle_bytes(Vec::with_capacity(2));
    }

    let f0 = pool.take_f32(4);
    pool.recycle_f32(Vec::new());
    pool.recycle_f32(Vec::with_capacity((MAX_SCRATCH_RETAIN_BYTES / 4) + 1));
    pool.recycle_f32(f0);
    let f1 = pool.take_f32(64);
    assert!(f1.capacity() >= 64);
    pool.recycle_f32(f1);
    let f2 = pool.take_f32(8);
    pool.recycle_f32(f2);
    for _ in 0..=MAX_SCRATCH_POOL_VECS {
        pool.recycle_f32(Vec::with_capacity(2));
    }

    let d0 = pool.take_f64(4);
    pool.recycle_f64(Vec::new());
    pool.recycle_f64(Vec::with_capacity((MAX_SCRATCH_RETAIN_BYTES / 8) + 1));
    pool.recycle_f64(d0);
    let d1 = pool.take_f64(64);
    assert!(d1.capacity() >= 64);
    pool.recycle_f64(d1);
    let d2 = pool.take_f64(8);
    pool.recycle_f64(d2);
    for _ in 0..=MAX_SCRATCH_POOL_VECS {
        pool.recycle_f64(Vec::with_capacity(2));
    }
}

/// Exercises `ExecutionScratchPool` integer pools, `recycle_slot`, `strip_scratch`, and worker-thread TLS teardown.
#[test]
fn test_scratch_pool_int_lanes_strip_and_tls_worker_thread() {
    let mut pool = ExecutionScratchPool::default();

    let i0 = pool.take_i32(4);
    pool.recycle_i32(Vec::new());
    pool.recycle_i32(Vec::with_capacity((MAX_SCRATCH_RETAIN_BYTES / 4) + 1));
    pool.recycle_i32(i0);
    let i1 = pool.take_i32(64);
    assert!(i1.capacity() >= 64);
    pool.recycle_i32(i1);
    let i2 = pool.take_i32(8);
    pool.recycle_i32(i2);
    for _ in 0..=MAX_SCRATCH_POOL_VECS {
        pool.recycle_i32(Vec::with_capacity(2));
    }

    let u0 = pool.take_u32(4);
    pool.recycle_u32(Vec::new());
    pool.recycle_u32(Vec::with_capacity((MAX_SCRATCH_RETAIN_BYTES / 4) + 1));
    pool.recycle_u32(u0);
    let u1 = pool.take_u32(64);
    assert!(u1.capacity() >= 64);
    pool.recycle_u32(u1);
    let u2 = pool.take_u32(8);
    pool.recycle_u32(u2);
    for _ in 0..=MAX_SCRATCH_POOL_VECS {
        pool.recycle_u32(Vec::with_capacity(2));
    }

    let l0 = pool.take_i64(4);
    pool.recycle_i64(Vec::new());
    pool.recycle_i64(Vec::with_capacity((MAX_SCRATCH_RETAIN_BYTES / 8) + 1));
    pool.recycle_i64(l0);
    let l1 = pool.take_i64(64);
    assert!(l1.capacity() >= 64);
    pool.recycle_i64(l1);
    let l2 = pool.take_i64(8);
    pool.recycle_i64(l2);
    for _ in 0..=MAX_SCRATCH_POOL_VECS {
        pool.recycle_i64(Vec::with_capacity(2));
    }

    pool.recycle_slot(TypedRegisterSlot::Bytes(vec![1, 2]));
    pool.recycle_slot(TypedRegisterSlot::F32(vec![1.0]));
    pool.recycle_slot(TypedRegisterSlot::F64(vec![1.0]));
    pool.recycle_slot(TypedRegisterSlot::I32(vec![1]));
    pool.recycle_slot(TypedRegisterSlot::U32(vec![1]));
    pool.recycle_slot(TypedRegisterSlot::I64(vec![1]));

    pool.recycle_strip_scratch(Vec::with_capacity((MAX_SCRATCH_RETAIN_BYTES / 4) + 1));
    assert_eq!(pool.take_strip_scratch(), Vec::<f32>::new());
    pool.recycle_strip_scratch(Vec::with_capacity(16));
    assert!(pool.take_strip_scratch().capacity() >= 16);

    let worker = std::thread::spawn(|| {
        ExecutionScratchPool::with_thread_local(|tl_pool| {
            let buf = tl_pool.take_f32(8);
            tl_pool.recycle_f32(buf);
        });
        let mut vm = TpuCoreVmState::new();
        let b = make_bundle(TpuOpCode::NegF32, &[0], 1);
        let prog = make_program(vec![b], vec![1], vec![make_shape(ElementType::F32, &[1])]);
        let out = vm.execute_compiled_program(&prog, vec![1.0_f32.to_le_bytes().to_vec()], 1);
        out.len()
    });
    assert_eq!(worker.join().unwrap_or(0), 1);
}

/// Exercises all `TypedRegisterSlot` slice accessors, emptiness, serialization, cloning, and truthiness.
#[test]
#[allow(clippy::too_many_lines)]
fn test_typed_register_slot_accessors_serialization_and_truthiness() {
    let mut pool = ExecutionScratchPool::new();
    assert!(TypedRegisterSlot::default().is_empty());

    let slots = [
        TypedRegisterSlot::Bytes(vec![1, 2, 3, 4]),
        TypedRegisterSlot::F32(vec![1.5_f32]),
        TypedRegisterSlot::F64(vec![2.5_f64]),
        TypedRegisterSlot::I32(vec![-7_i32]),
        TypedRegisterSlot::U32(vec![9_u32]),
        TypedRegisterSlot::I64(vec![-11_i64]),
    ];
    assert_eq!(
        slots.first().map(TypedRegisterSlot::as_bytes_slice),
        Some(&[1_u8, 2, 3, 4][..])
    );
    assert_eq!(
        slots.get(1).map(TypedRegisterSlot::as_bytes_slice),
        Some(&[][..])
    );
    assert_eq!(slots.get(1).map(|s| s.as_f32_slice().len()), Some(1));
    assert_eq!(
        slots.first().map(TypedRegisterSlot::as_f32_slice),
        Some(&[][..])
    );
    assert_eq!(slots.get(2).map(|s| s.as_f64_slice().len()), Some(1));
    assert_eq!(
        slots.first().map(TypedRegisterSlot::as_f64_slice),
        Some(&[][..])
    );
    assert_eq!(
        slots.get(3).map(TypedRegisterSlot::as_i32_slice),
        Some(&[-7_i32][..])
    );
    assert_eq!(
        slots.first().map(TypedRegisterSlot::as_i32_slice),
        Some(&[][..])
    );
    assert_eq!(
        slots.get(4).map(TypedRegisterSlot::as_u32_slice),
        Some(&[9_u32][..])
    );
    assert_eq!(
        slots.first().map(TypedRegisterSlot::as_u32_slice),
        Some(&[][..])
    );
    assert_eq!(
        slots.get(5).map(TypedRegisterSlot::as_i64_slice),
        Some(&[-11_i64][..])
    );
    assert_eq!(
        slots.first().map(TypedRegisterSlot::as_i64_slice),
        Some(&[][..])
    );

    for s in &slots {
        assert!(!s.is_empty());
        assert!(s.is_truthy());
        let direct = s.to_le_bytes_vec();
        let pooled = s.to_le_bytes_pooled(&mut pool);
        assert_eq!(direct, pooled);
        let mut cloned = s.clone_pooled(&mut pool);
        assert_eq!(&cloned, s);
        cloned.ensure_bytes_in_place(&mut pool);
        cloned.ensure_bytes_in_place(&mut pool);
        assert_eq!(cloned.as_bytes_slice(), direct.as_slice());
        let consumed = s.clone().into_le_bytes_vec(&mut pool);
        assert_eq!(consumed, direct);
    }

    let zero_slots = [
        TypedRegisterSlot::Bytes(vec![0, 0]),
        TypedRegisterSlot::F32(vec![0.0]),
        TypedRegisterSlot::F64(vec![0.0]),
        TypedRegisterSlot::I32(vec![0]),
        TypedRegisterSlot::U32(vec![0]),
        TypedRegisterSlot::I64(vec![0]),
    ];
    for zs in &zero_slots {
        assert!(!zs.is_truthy());
    }
    let empty_slots = [
        TypedRegisterSlot::Bytes(Vec::new()),
        TypedRegisterSlot::F32(Vec::new()),
        TypedRegisterSlot::F64(Vec::new()),
        TypedRegisterSlot::I32(Vec::new()),
        TypedRegisterSlot::U32(Vec::new()),
        TypedRegisterSlot::I64(Vec::new()),
    ];
    for es in &empty_slots {
        assert!(es.is_empty());
        assert!(!es.is_truthy());
    }
}

/// Exercises every match arm and guard of `promote_to_{f32,f64,i32,u32,i64}_in_place`.
#[test]
fn test_typed_register_slot_promotions_all_variants_and_guards() {
    let mut pool = ExecutionScratchPool::new();

    assert!(TypedRegisterSlot::F32(vec![1.0]).promote_to_f32_in_place(&mut pool));
    assert!(TypedRegisterSlot::U32(vec![1.0_f32.to_bits()]).promote_to_f32_in_place(&mut pool));
    assert!(!TypedRegisterSlot::U32(Vec::new()).promote_to_f32_in_place(&mut pool));
    assert!(TypedRegisterSlot::I32(vec![1]).promote_to_f32_in_place(&mut pool));
    assert!(!TypedRegisterSlot::I32(Vec::new()).promote_to_f32_in_place(&mut pool));
    assert!(TypedRegisterSlot::Bytes(vec![0; 4]).promote_to_f32_in_place(&mut pool));
    assert!(!TypedRegisterSlot::Bytes(vec![0; 3]).promote_to_f32_in_place(&mut pool));
    assert!(!TypedRegisterSlot::Bytes(Vec::new()).promote_to_f32_in_place(&mut pool));
    assert!(!TypedRegisterSlot::F64(vec![1.0]).promote_to_f32_in_place(&mut pool));

    assert!(TypedRegisterSlot::F64(vec![1.0]).promote_to_f64_in_place(&mut pool));
    assert!(TypedRegisterSlot::I64(vec![1]).promote_to_f64_in_place(&mut pool));
    assert!(!TypedRegisterSlot::I64(Vec::new()).promote_to_f64_in_place(&mut pool));
    assert!(TypedRegisterSlot::Bytes(vec![0; 8]).promote_to_f64_in_place(&mut pool));
    assert!(!TypedRegisterSlot::Bytes(vec![0; 5]).promote_to_f64_in_place(&mut pool));
    assert!(!TypedRegisterSlot::Bytes(Vec::new()).promote_to_f64_in_place(&mut pool));
    assert!(!TypedRegisterSlot::F32(vec![1.0]).promote_to_f64_in_place(&mut pool));

    assert!(TypedRegisterSlot::I32(vec![1]).promote_to_i32_in_place(&mut pool));
    assert!(TypedRegisterSlot::U32(vec![7]).promote_to_i32_in_place(&mut pool));
    assert!(!TypedRegisterSlot::U32(Vec::new()).promote_to_i32_in_place(&mut pool));
    assert!(TypedRegisterSlot::F32(vec![1.0]).promote_to_i32_in_place(&mut pool));
    assert!(!TypedRegisterSlot::F32(Vec::new()).promote_to_i32_in_place(&mut pool));
    assert!(TypedRegisterSlot::Bytes(vec![0; 4]).promote_to_i32_in_place(&mut pool));
    assert!(!TypedRegisterSlot::Bytes(vec![0; 3]).promote_to_i32_in_place(&mut pool));
    assert!(!TypedRegisterSlot::Bytes(Vec::new()).promote_to_i32_in_place(&mut pool));
    assert!(!TypedRegisterSlot::I64(vec![1]).promote_to_i32_in_place(&mut pool));

    assert!(TypedRegisterSlot::U32(vec![1]).promote_to_u32_in_place(&mut pool));
    assert!(TypedRegisterSlot::I32(vec![7]).promote_to_u32_in_place(&mut pool));
    assert!(!TypedRegisterSlot::I32(Vec::new()).promote_to_u32_in_place(&mut pool));
    assert!(TypedRegisterSlot::F32(vec![1.0]).promote_to_u32_in_place(&mut pool));
    assert!(!TypedRegisterSlot::F32(Vec::new()).promote_to_u32_in_place(&mut pool));
    assert!(TypedRegisterSlot::Bytes(vec![0; 4]).promote_to_u32_in_place(&mut pool));
    assert!(!TypedRegisterSlot::Bytes(vec![0; 3]).promote_to_u32_in_place(&mut pool));
    assert!(!TypedRegisterSlot::Bytes(Vec::new()).promote_to_u32_in_place(&mut pool));
    assert!(!TypedRegisterSlot::F64(vec![1.0]).promote_to_u32_in_place(&mut pool));

    assert!(TypedRegisterSlot::I64(vec![1]).promote_to_i64_in_place(&mut pool));
    assert!(TypedRegisterSlot::F64(vec![1.0]).promote_to_i64_in_place(&mut pool));
    assert!(!TypedRegisterSlot::F64(Vec::new()).promote_to_i64_in_place(&mut pool));
    assert!(TypedRegisterSlot::Bytes(vec![0; 8]).promote_to_i64_in_place(&mut pool));
    assert!(!TypedRegisterSlot::Bytes(vec![0; 5]).promote_to_i64_in_place(&mut pool));
    assert!(!TypedRegisterSlot::Bytes(Vec::new()).promote_to_i64_in_place(&mut pool));
    assert!(!TypedRegisterSlot::U32(vec![1]).promote_to_i64_in_place(&mut pool));
}

/// Exercises `store_typed_slot`, `read_typed_reg_u32_word`, `typed_reg_is_64bit_seed`, and `decode_prng_key_typed`.
#[test]
fn test_store_typed_slot_and_prng_seed_word_helpers() {
    let mut pool = ExecutionScratchPool::new();
    let mut regs = vec![TypedRegisterSlot::default()];
    TpuCoreVmState::store_typed_slot(&mut regs, 0, TypedRegisterSlot::U32(vec![42]), &mut pool);
    TpuCoreVmState::store_typed_slot(&mut regs, 9, TypedRegisterSlot::U32(vec![99]), &mut pool);
    assert_eq!(
        regs.first().map(TypedRegisterSlot::as_u32_slice),
        Some(&[42_u32][..])
    );

    assert_eq!(
        TpuCoreVmState::read_typed_reg_u32_word(&TypedRegisterSlot::U32(vec![7]), 0),
        7
    );
    assert_eq!(
        TpuCoreVmState::read_typed_reg_u32_word(&TypedRegisterSlot::I32(vec![5]), 0),
        5
    );
    assert_eq!(
        TpuCoreVmState::read_typed_reg_u32_word(&TypedRegisterSlot::F32(vec![1.0]), 0),
        1.0_f32.to_bits()
    );
    let i64_slot = TypedRegisterSlot::I64(vec![0x0000_0002_0000_0001_i64]);
    assert_eq!(TpuCoreVmState::read_typed_reg_u32_word(&i64_slot, 0), 1);
    assert_eq!(TpuCoreVmState::read_typed_reg_u32_word(&i64_slot, 1), 2);
    let f64_slot = TypedRegisterSlot::F64(vec![f64::from_bits(0x0000_0004_0000_0003)]);
    assert_eq!(TpuCoreVmState::read_typed_reg_u32_word(&f64_slot, 0), 3);
    assert_eq!(TpuCoreVmState::read_typed_reg_u32_word(&f64_slot, 1), 4);
    assert_eq!(
        TpuCoreVmState::read_typed_reg_u32_word(&TypedRegisterSlot::Bytes(vec![9, 0, 0, 0]), 0),
        9
    );
    assert_eq!(
        TpuCoreVmState::read_typed_reg_u32_word(&TypedRegisterSlot::Bytes(vec![1, 2]), 0),
        0
    );

    assert!(TpuCoreVmState::typed_reg_is_64bit_seed(&i64_slot));
    assert!(!TpuCoreVmState::typed_reg_is_64bit_seed(
        &TypedRegisterSlot::I64(Vec::new())
    ));
    assert!(TpuCoreVmState::typed_reg_is_64bit_seed(&f64_slot));
    assert!(TpuCoreVmState::typed_reg_is_64bit_seed(
        &TypedRegisterSlot::Bytes(vec![0; 8])
    ));
    assert!(TpuCoreVmState::typed_reg_is_64bit_seed(
        &TypedRegisterSlot::U32(vec![1, 2])
    ));
    assert!(TpuCoreVmState::typed_reg_is_64bit_seed(
        &TypedRegisterSlot::I32(vec![1, 2])
    ));
    assert!(TpuCoreVmState::typed_reg_is_64bit_seed(
        &TypedRegisterSlot::F32(vec![1.0, 2.0])
    ));

    let prng_regs = vec![
        i64_slot,
        TypedRegisterSlot::U32(vec![11]),
        TypedRegisterSlot::U32(vec![10, 20]),
    ];
    assert_eq!(
        TpuCoreVmState::decode_prng_key_typed(PrngKeyInputMode::ScalarSeed, &[0], &prng_regs),
        [2, 1]
    );
    assert_eq!(
        TpuCoreVmState::decode_prng_key_typed(PrngKeyInputMode::ScalarSeed, &[1], &prng_regs),
        [0, 11]
    );
    assert_eq!(
        TpuCoreVmState::decode_prng_key_typed(PrngKeyInputMode::PackedKey2xU32, &[2], &prng_regs),
        [10, 20]
    );
    assert_eq!(
        TpuCoreVmState::decode_prng_key_typed(PrngKeyInputMode::SplitKeyWords, &[1, 2], &prng_regs),
        [11, 10]
    );
}

/// Exercises all distribution arms and dynamic/constant bounds in `try_step_threefry_fused_typed`.
#[test]
#[allow(clippy::too_many_lines)]
fn test_try_step_threefry_fused_typed_all_distributions() {
    let mut vm = TpuCoreVmState::new();
    let mut pool = ExecutionScratchPool::new();
    let mut regs = vec![
        TypedRegisterSlot::U32(vec![7, 9]),
        TypedRegisterSlot::F32(vec![-2.0_f32]),
        TypedRegisterSlot::F32(vec![5.0_f32]),
        TypedRegisterSlot::I32(vec![10]),
        TypedRegisterSlot::I32(vec![20]),
        TypedRegisterSlot::default(),
    ];

    let b_def1 = make_bundle(TpuOpCode::Threefry2x32Fused, &[0], 5);
    assert!(vm.try_step_threefry_fused_typed(&b_def1, &mut regs, &mut pool));

    let mut b_def2 = make_bundle(TpuOpCode::Threefry2x32Fused, &[0, 3], 5);
    b_def2.attrs.output_shape = Some(make_shape(ElementType::U32, &[4]));
    assert!(vm.try_step_threefry_fused_typed(&b_def2, &mut regs, &mut pool));

    for attr in [
        RngDistributionFusionAttr::RawBits {
            key_mode: PrngKeyInputMode::PackedKey2xU32,
            half_lanes: 2,
            output_elems: 3,
            iota_counters: true,
        },
        RngDistributionFusionAttr::KeySplit {
            key_mode: PrngKeyInputMode::PackedKey2xU32,
            num_keys: 2,
            convert_to_f32: true,
        },
        RngDistributionFusionAttr::KeySplit {
            key_mode: PrngKeyInputMode::PackedKey2xU32,
            num_keys: 2,
            convert_to_f32: false,
        },
        RngDistributionFusionAttr::UniformF32 {
            key_mode: PrngKeyInputMode::PackedKey2xU32,
            half_lanes: 2,
            output_elems: 4,
            iota_counters: true,
            mantissa_shift: 9,
            const_minval_bits: Some(0.0_f32.to_bits()),
            const_maxval_bits: Some(1.0_f32.to_bits()),
        },
        RngDistributionFusionAttr::UniformF32 {
            key_mode: PrngKeyInputMode::PackedKey2xU32,
            half_lanes: 2,
            output_elems: 4,
            iota_counters: true,
            mantissa_shift: 9,
            const_minval_bits: None,
            const_maxval_bits: None,
        },
        RngDistributionFusionAttr::NormalF32 {
            key_mode: PrngKeyInputMode::PackedKey2xU32,
            half_lanes: 2,
            output_elems: 4,
            iota_counters: true,
        },
        RngDistributionFusionAttr::RandIntI32 {
            key_mode: PrngKeyInputMode::PackedKey2xU32,
            half_lanes: 2,
            output_elems: 4,
            const_minval: Some(1),
            const_maxval: Some(9),
        },
        RngDistributionFusionAttr::RandIntI32 {
            key_mode: PrngKeyInputMode::PackedKey2xU32,
            half_lanes: 2,
            output_elems: 4,
            const_minval: None,
            const_maxval: None,
        },
        RngDistributionFusionAttr::Philox4x32 {
            key_mode: PrngKeyInputMode::PackedKey2xU32,
            output_elems: 5,
        },
    ] {
        let ops = if matches!(attr, RngDistributionFusionAttr::RandIntI32 { .. }) {
            vec![0, 3, 4]
        } else {
            vec![0, 1, 2]
        };
        let mut b = make_bundle(TpuOpCode::Threefry2x32Fused, &ops, 5);
        b.attrs.prng_fusion = Some(attr);
        assert!(vm.try_step_threefry_fused_typed(&b, &mut regs, &mut pool));
    }

    let mut b_unavail = make_bundle(TpuOpCode::Threefry2x32Fused, &[0], 5);
    b_unavail.attrs.prng_fusion = Some(RngDistributionFusionAttr::RawBits {
        key_mode: PrngKeyInputMode::ScalarSeed,
        half_lanes: 2,
        output_elems: 4,
        iota_counters: false,
    });
    assert!(!vm.try_step_threefry_fused_typed(&b_unavail, &mut regs, &mut pool));
}

/// Exercises `Iota`, 1D/2D `Concatenate`, and 2D `Pad` fast-paths and all guard rejections.
#[test]
#[allow(clippy::too_many_lines)]
fn test_typed_iota_concatenate_1d_2d_and_pad_2d() {
    let mut vm = TpuCoreVmState::new();
    let mut pool = ExecutionScratchPool::new();
    let mut regs = vec![
        TypedRegisterSlot::U32(vec![1, 2]),
        TypedRegisterSlot::I32(vec![-1, 2]),
        TypedRegisterSlot::F32(vec![1.0, 2.0, 3.0, 4.0]),
        TypedRegisterSlot::F32(vec![9.0]),
        TypedRegisterSlot::F64(vec![1.0]),
        TypedRegisterSlot::default(),
    ];

    let b_iota_none = make_bundle(TpuOpCode::Iota, &[], 5);
    assert!(!vm.try_step_typed_convert_or_shape(
        &b_iota_none,
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    let mut b_iota_2d = make_bundle(TpuOpCode::Iota, &[], 5);
    b_iota_2d.attrs.output_shape = Some(make_shape(ElementType::F32, &[2, 2]));
    assert!(!vm.try_step_typed_convert_or_shape(
        &b_iota_2d,
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    for (et, ok) in [
        (ElementType::U32, true),
        (ElementType::S32, true),
        (ElementType::F32, true),
        (ElementType::F64, false),
    ] {
        let mut b = make_bundle(TpuOpCode::Iota, &[], 5);
        b.attrs.output_shape = Some(make_shape(et, &[4]));
        assert_eq!(
            vm.try_step_typed_convert_or_shape(&b, et, et, &mut regs, &mut pool),
            ok
        );
    }

    let b_cat_empty = make_bundle(TpuOpCode::Concatenate, &[], 5);
    assert!(!vm.try_step_typed_convert_or_shape(
        &b_cat_empty,
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    let mut b_cat_oob = make_bundle(TpuOpCode::Concatenate, &[99], 5);
    b_cat_oob.attrs.output_shape = Some(make_shape(ElementType::F32, &[2]));
    assert!(!vm.try_step_typed_convert_or_shape(
        &b_cat_oob,
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    for (et, slot, bad_slot, ok) in [
        (ElementType::U32, 0, 4, true),
        (ElementType::S32, 1, 4, true),
        (ElementType::F32, 2, 4, true),
        (ElementType::F64, 4, 4, false),
    ] {
        let mut b = make_bundle(TpuOpCode::Concatenate, &[slot, slot], 5);
        b.attrs.output_shape = Some(make_shape(et, &[4]));
        assert_eq!(
            vm.try_step_typed_convert_or_shape(&b, et, et, &mut regs, &mut pool),
            ok
        );
        let mut b_fail = make_bundle(TpuOpCode::Concatenate, &[bad_slot], 5);
        b_fail.attrs.output_shape = Some(make_shape(et, &[1]));
        assert!(!vm.try_step_typed_convert_or_shape(&b_fail, et, et, &mut regs, &mut pool));
    }

    let mut b_c2 = make_bundle(TpuOpCode::Concatenate, &[2, 2], 5);
    b_c2.attrs.input_shapes = vec![
        make_shape(ElementType::F32, &[2, 2]),
        make_shape(ElementType::F32, &[2, 2]),
    ];
    b_c2.attrs.output_shape = Some(make_shape(ElementType::F32, &[4, 2]));
    assert!(!vm.try_step_typed_convert_or_shape(
        &b_c2,
        ElementType::S32,
        ElementType::S32,
        &mut regs,
        &mut pool
    ));
    assert!(vm.try_step_typed_convert_or_shape(
        &b_c2,
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    b_c2.attrs.concat_dim = 1;
    b_c2.attrs.output_shape = Some(make_shape(ElementType::F32, &[2, 4]));
    assert!(vm.try_step_typed_convert_or_shape(
        &b_c2,
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    b_c2.attrs.concat_dim = 2;
    assert!(!vm.try_step_typed_convert_or_shape(
        &b_c2,
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    let mut b_c2_short = make_bundle(TpuOpCode::Concatenate, &[3, 2], 5);
    b_c2_short.attrs.concat_dim = 1;
    b_c2_short.attrs.input_shapes = vec![
        make_shape(ElementType::F32, &[2, 2]),
        make_shape(ElementType::F32, &[2, 2]),
    ];
    b_c2_short.attrs.output_shape = Some(make_shape(ElementType::F32, &[2, 4]));
    assert!(!vm.try_step_typed_convert_or_shape(
        &b_c2_short,
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    let mut b_c2_bad = b_c2.clone();
    b_c2_bad.operand_slots = vec![4, 2];
    b_c2_bad.attrs.concat_dim = 0;
    assert!(!vm.try_step_typed_convert_or_shape(
        &b_c2_bad,
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
}

/// Exercises 2D `Concatenate` remaining guard branches and all 2D `Pad` branches.
#[test]
#[allow(clippy::too_many_lines)]
fn test_typed_cat2d_guards_and_pad_2d_all_branches() {
    let mut vm = TpuCoreVmState::new();
    let mut pool = ExecutionScratchPool::new();
    let mut regs = vec![
        TypedRegisterSlot::F32(vec![1.0, 2.0, 3.0, 4.0]),
        TypedRegisterSlot::F32(vec![0.5]),
        TypedRegisterSlot::F64(vec![1.0]),
        TypedRegisterSlot::default(),
    ];

    let mut c_empty = make_bundle(TpuOpCode::Concatenate, &[], 3);
    c_empty.attrs.concat_dim = 1;
    assert!(!vm.try_step_typed_convert_or_shape(
        &c_empty,
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    let mut c_no_out = make_bundle(TpuOpCode::Concatenate, &[0], 3);
    c_no_out.attrs.concat_dim = 1;
    assert!(!vm.try_step_typed_convert_or_shape(
        &c_no_out,
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    let mut c_3d = c_no_out.clone();
    c_3d.attrs.output_shape = Some(make_shape(ElementType::F32, &[1, 2, 2]));
    assert!(!vm.try_step_typed_convert_or_shape(
        &c_3d,
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    let mut c_mis = c_no_out.clone();
    c_mis.attrs.output_shape = Some(make_shape(ElementType::F32, &[2, 2]));
    assert!(!vm.try_step_typed_convert_or_shape(
        &c_mis,
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    let mut c_oob = c_mis;
    c_oob.operand_slots = vec![99];
    c_oob.attrs.input_shapes = vec![make_shape(ElementType::F32, &[2, 2])];
    assert!(!vm.try_step_typed_convert_or_shape(
        &c_oob,
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));

    let mut pad = make_bundle(TpuOpCode::Pad, &[0, 1], 3);
    pad.attrs.input_shapes = vec![make_shape(ElementType::F32, &[2, 2])];
    pad.attrs.output_shape = Some(make_shape(ElementType::F32, &[4, 4]));
    pad.attrs.pad_edge_low = vec![1, 1];
    pad.attrs.pad_interior = vec![0, 0];
    assert!(!vm.try_step_typed_convert_or_shape(
        &pad,
        ElementType::S32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    assert!(!vm.try_step_typed_convert_or_shape(
        &pad,
        ElementType::F32,
        ElementType::S32,
        &mut regs,
        &mut pool
    ));
    assert!(vm.try_step_typed_convert_or_shape(
        &pad,
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));

    let mut pad_hi_r = pad.clone();
    pad_hi_r.attrs.pad_edge_low = vec![10, 0];
    assert!(vm.try_step_typed_convert_or_shape(
        &pad_hi_r,
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    let mut pad_hi_c = pad.clone();
    pad_hi_c.attrs.pad_edge_low = vec![0, 20];
    assert!(vm.try_step_typed_convert_or_shape(
        &pad_hi_c,
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));

    let mut p1 = pad.clone();
    p1.operand_slots = vec![0];
    assert!(!vm.try_step_typed_convert_or_shape(
        &p1,
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    let mut p2 = pad.clone();
    p2.attrs.output_shape = None;
    assert!(!vm.try_step_typed_convert_or_shape(
        &p2,
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    let mut p3 = pad.clone();
    p3.attrs.input_shapes = vec![make_shape(ElementType::F32, &[4])];
    assert!(!vm.try_step_typed_convert_or_shape(
        &p3,
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    let mut p4 = pad.clone();
    p4.attrs.output_shape = Some(make_shape(ElementType::F32, &[16]));
    assert!(!vm.try_step_typed_convert_or_shape(
        &p4,
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    let mut p5 = pad.clone();
    p5.attrs.pad_interior = vec![1, 0];
    assert!(!vm.try_step_typed_convert_or_shape(
        &p5,
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    for ops in [[99, 1], [0, 99], [2, 1], [0, 2]] {
        let mut px = pad.clone();
        px.operand_slots = ops.to_vec();
        assert!(!vm.try_step_typed_convert_or_shape(
            &px,
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
    }
}
