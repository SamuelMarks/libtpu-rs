//! `SparseHbmStore` slab demotion, `DecodedImemProgramCache` LRU, trace ring, and TLS teardown tests.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

use crate::compiler::isa::encode_bundle_for_generation;
use crate::compiler::sparsecore::{
    SparseCoreSubcoreKind, SparseCoreV2Instruction, SparseCoreV3Instruction,
};

/// Exercises [`SparseHbmStore`] multi-page slab allocation, unaligned head/tail writes, covered `4 KiB` page eviction, slab demotion on overlapping boundaries,
///
/// `read_into` slab boundary crossings, and `cached_imem_hash` range invalidation.
#[test]
fn test_sparse_hbm_store_slab_demotion_and_hash_invalidation() {
    let mut store = SparseHbmStore::new();
    assert_eq!(store.slab_count(), 0);
    store.write_bytes(0x1000, &[]);
    let mut empty_dst: [u8; 0] = [];
    store.read_into(0x1000, &mut empty_dst);

    // Pre-populate a 4 KiB page inside [0x3000_1000, 0x3001_1000) so slab creation removes it
    store.write_bytes(0x3000_2000, &[0xAA_u8; 64]);
    // Unaligned write spanning head (2048 B) + 64 KiB slab + tail (512 B)
    let unaligned_payload = vec![0x5A_u8; 2048 + HBM_SLAB_MIN_BYTES + 512];
    store.write_bytes(0x3000_0800, &unaligned_payload);
    assert_eq!(store.slab_count(), 1);

    // In-place write completely inside the 64 KiB slab [0x3000_1000, 0x3001_1000)
    store.write_bytes(0x3000_2000, &[0x11_u8, 0x22, 0x33, 0x44]);
    let mut inside_buf = [0_u8; 4];
    store.read_into(0x3000_2000, &mut inside_buf);
    assert_eq!(inside_buf, [0x11, 0x22, 0x33, 0x44]);

    // Read starting at slab_base but extending past slab_end (covers read_bytes & read_into L225/L249 F + L270..276)
    let over_vec = store.read_bytes(0x3000_1000, HBM_SLAB_MIN_BYTES + 128);
    assert_eq!(over_vec.len(), HBM_SLAB_MIN_BYTES + 128);
    let mut over_buf = vec![0_u8; HBM_SLAB_MIN_BYTES + 128];
    store.read_into(0x3000_1000, &mut over_buf);
    assert_eq!(over_buf.first().copied(), Some(0x5A));

    // Read starting inside predecessor slab and crossing past slab_end (L258 T, L261 T)
    let mut cross_tail = vec![0_u8; 8192];
    store.read_into(0x3001_0000, &mut cross_tail);
    assert_eq!(cross_tail.first().copied(), Some(0x5A));

    // Read completely after predecessor slab (L258 T, L261 F)
    let mut after_slab = [0_u8; 16];
    store.read_into(0x3005_0000, &mut after_slab);
    assert_eq!(after_slab, [0_u8; 16]);

    // Non-overlapping small write after slab (demote_overlapping_slabs pred_end > range_start FALSE)
    store.write_bytes(0x3005_0000, &[7_u8; 16]);
    assert_eq!(store.slab_count(), 1);

    // Overlapping write across end of slab -> demotes predecessor slab (pred_end > range_start TRUE)
    store.write_bytes(0x3001_0800, &[0xCC_u8; 4096]);
    assert_eq!(store.slab_count(), 0);

    // Create another 64 KiB slab and overlap its start -> demotes via range(range_start..range_end)
    store.write_bytes(0x4000_1000, &vec![0x77_u8; HBM_SLAB_MIN_BYTES]);
    assert_eq!(store.slab_count(), 1);
    store.write_bytes(0x4000_0800, &[0x88_u8; 4096]);
    assert_eq!(store.slab_count(), 0);

    // Exercise cached_imem_hash at iova >= HBM_XPLANE_TRACE_RING_BASE (both non-overlapping & overlapping writes)
    let h_a = store.imem_cmem_content_hash64(0x0200_0000, 64, 0);
    let h_b = store.imem_cmem_content_hash64(0x0200_0000, 128, 0);
    assert_ne!(h_a, h_b);
    store.write_bytes(0x01FF_0000, &[1, 2, 3, 4]);
    assert!(store.cached_imem_hash.is_some());
    store.write_bytes(0x0200_0010, &[9, 9, 9, 9]);
    assert!(store.cached_imem_hash.is_none());
}

/// Exercises [`DecodedImemProgramCache`] LRU eviction, duplicate-key update, `new(0)`, `stats()`, `clear()`, global program cache helpers,
///
/// and `register_precompiled_cmem_rodata` eviction.
#[test]
fn test_decoded_imem_cache_lru_and_precompiled_rodata_cap() -> LibTpuResult<()> {
    let mut cache = DecodedImemProgramCache::new(0);
    let entry = Arc::new(DecodedImemCacheEntry {
        bundles: Vec::new(),
        rodata_prog: None,
        cmem_output_slots: Vec::new(),
        precomputed_bundle_cycles: 1,
        precomputed_max_sync_flag: 1,
        preindexed_control_subprograms: 0,
    });
    let k1 = DecodedImemCacheKey {
        imem_iova: 0x80_0000,
        imem_byte_len: 64,
        cmem_byte_len: 0,
        generation_code: 1,
        content_hash64: 11,
    };
    let k2 = DecodedImemCacheKey {
        content_hash64: 22,
        ..k1
    };
    cache.insert(k1, Arc::clone(&entry));
    cache.insert(k1, Arc::clone(&entry));
    assert!(cache.get(&k1).is_some());
    cache.insert(k2, Arc::clone(&entry));
    assert!(cache.get(&k1).is_none());
    let (cnt, hits, misses) = cache.stats();
    assert_eq!((cnt, hits, misses), (1, 1, 1));
    cache.clear();
    assert_eq!(cache.stats(), (0, 0, 0));

    ArchitecturalBitStreamEngine::clear_program_cache();
    assert_eq!(ArchitecturalBitStreamEngine::program_cache_stats().0, 0);

    let leaf_b = crate::compiler::TpuInstructionBundle {
        pc_offset: 0,
        opcode: crate::compiler::TpuOpCode::AddF32,
        operand_slots: vec![0, 0],
        output_slot: 1,
        sync_flag_id: 0,
        attrs: crate::compiler::InstructionAttrs::default(),
    };
    let mut cond_b = leaf_b.clone();
    cond_b.opcode = crate::compiler::TpuOpCode::Conditional;
    cond_b.attrs.sub_computations = vec![vec![leaf_b.clone()], vec![leaf_b]];
    assert_eq!(count_preindexed_control_branches(&[cond_b]), 2);

    let add_mlir = b"module @m { func.func public @main(%arg0: tensor<4xf32>) -> tensor<4xf32> { %0 = stablehlo.add %arg0, %arg0 : tensor<4xf32> return %0 : tensor<4xf32> } }";
    let prog = CompiledProgram::compile("mlir", add_mlir, b"")?;
    for idx in 0_u8..70_u8 {
        let synthetic_cmem = [idx, 1, 2, 3, 4, 5, 6, 7];
        register_precompiled_cmem_rodata(&synthetic_cmem, &prog);
    }
    Ok(())
}

/// Exercises `execute_from_hbm` trace-ring emission (`MXU`, `Vector`, `Scalar/DMA`, `SparseCore V2/V3`)
/// and `end_profiler_session` saturation at zero.
#[test]
#[allow(clippy::too_many_lines)]
fn test_bitstream_engine_trace_ring_v5p_and_v6e() -> LibTpuResult<()> {
    let _prof_guard = PROFILER_TEST_SERIAL_LOCK.lock();
    while ArchitecturalBitStreamEngine::active_profiler_sessions() > 0 {
        ArchitecturalBitStreamEngine::end_profiler_session();
    }
    ArchitecturalBitStreamEngine::end_profiler_session();
    assert_eq!(ArchitecturalBitStreamEngine::active_profiler_sessions(), 0);

    let hbm_v5p = Arc::new(Mutex::new(SparseHbmStore::new()));
    let mut b_mxu = LloBundle::default();
    if let Some(m0) = b_mxu.matrix_slots.first_mut() {
        m0.opcode = 1;
    }
    b_mxu.dma_slot.dma_opcode = 1;
    let mut b_vec = LloBundle::default();
    if let Some(v0) = b_vec.vector_slots.first_mut() {
        v0.opcode = 1;
    }
    let b_nop = LloBundle::default();
    let mut v5p_imem = Vec::new();
    for b in [&b_mxu, &b_vec, &b_nop] {
        v5p_imem.extend_from_slice(&encode_bundle_for_generation(TpuGeneration::V5p, b));
    }
    let sc2_scatter = SparseCoreV2Codec::encode(&SparseCoreV2Instruction {
        subcore: SparseCoreSubcoreKind::Tec,
        op: SparseCoreOp::SpmemScatterWriteDma,
        optimizer_id: 0,
        spmem_offset: 0,
        hbm_page_offset: 0,
        transfer_bytes: 64,
        sync_flag_id: 2,
    });
    let sc2_empty_gather = SparseCoreV2Codec::encode(&SparseCoreV2Instruction {
        subcore: SparseCoreSubcoreKind::Tec,
        op: SparseCoreOp::SpmemGatherDma,
        optimizer_id: 0,
        spmem_offset: 0,
        hbm_page_offset: 0,
        transfer_bytes: 64,
        sync_flag_id: 3,
    });
    let mut sc2_stream = Vec::from(sc2_scatter);
    sc2_stream.extend_from_slice(&sc2_empty_gather);
    {
        let mut g = hbm_v5p.lock();
        g.write_bytes(HBM_IMEM_TENSORCORE_BASE, &v5p_imem);
        g.write_bytes(HBM_IMEM_SPARSECORE_BASE, &sc2_stream);
    }

    ArchitecturalBitStreamEngine::begin_profiler_session();
    let mut cursor_v5p = 0_u32;
    let sum_v5p = ArchitecturalBitStreamEngine::execute_from_hbm(
        TpuGeneration::V5p,
        DeviceId(0),
        &hbm_v5p,
        None,
        HBM_IMEM_TENSORCORE_BASE,
        v5p_imem.len(),
        0,
        sc2_stream.len(),
        &[(0x1000_0000, 0), (0x1000_1000, 0)],
        &[(0x1000_2000, 16)],
        0,
        &mut cursor_v5p,
    );

    let trillium_hbm = Arc::new(Mutex::new(SparseHbmStore::new()));
    let trillium_imem = encode_bundle_for_generation(TpuGeneration::V6e, &b_mxu);
    let sc3_gather = SparseCoreV3Codec::encode(&SparseCoreV3Instruction {
        subcore: SparseCoreSubcoreKind::Tec,
        op: SparseCoreOp::SpmemGatherDma,
        optimizer_id: 0,
        quant_mode: 0,
        vector_lanes: 16,
        spmem_offset: 0,
        hbm3e_byte_address: 0x1000_0000,
        sync_flag_id: 4,
    });
    {
        let mut g = trillium_hbm.lock();
        g.write_bytes(HBM_IMEM_TENSORCORE_BASE, &trillium_imem);
        g.write_bytes(HBM_IMEM_SPARSECORE_BASE, &sc3_gather);
    }
    let mut trillium_cursor = 0_u32;
    let trillium_summary = ArchitecturalBitStreamEngine::execute_from_hbm(
        TpuGeneration::V6e,
        DeviceId(0),
        &trillium_hbm,
        None,
        HBM_IMEM_TENSORCORE_BASE,
        trillium_imem.len(),
        0,
        sc3_gather.len(),
        &[],
        &[],
        10,
        &mut trillium_cursor,
    );
    ArchitecturalBitStreamEngine::end_profiler_session();
    assert_eq!(sum_v5p?.trace_records_emitted, 5);
    assert_eq!(trillium_summary?.trace_records_emitted, 2);
    Ok(())
}

/// Spawns a worker thread that exercises `THREAD_RODATA_CORE_VM` (plus non-F32/empty rodata input slots)
/// and joins it so the thread-local destructor executes on thread exit.
#[test]
#[allow(clippy::too_many_lines, clippy::similar_names)]
fn test_bitstream_engine_worker_thread_tls_teardown() -> LibTpuResult<()> {
    let b_nop = LloBundle::default();
    let worker_mlir = b"module @m { func.func public @main(%arg0: tensor<4xf32>) -> tensor<4xf32> { %0 = stablehlo.add %arg0, %arg0 : tensor<4xf32> return %0 : tensor<4xf32> } }";
    let prog = CompiledProgram::compile("mlir", worker_mlir, b"")?;
    let cmem_bytes = prog.serialize();
    register_precompiled_cmem_rodata(&cmem_bytes, &prog);
    let rodata_imem = encode_bundle_for_generation(TpuGeneration::V5e, &b_nop);

    let worker = std::thread::spawn(move || -> LibTpuResult<u32> {
        let hbm_worker = Arc::new(Mutex::new(SparseHbmStore::new()));
        {
            let mut g = hbm_worker.lock();
            g.write_bytes(HBM_IMEM_TENSORCORE_BASE, &rodata_imem);
            g.write_bytes(HBM_CMEM_RODATA_BASE, &cmem_bytes);
            g.write_bytes(
                0x1000_0000,
                &[1_u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
            );
        }
        let mut tc = 0_u32;
        let s_traced = {
            let _prof_guard = PROFILER_TEST_SERIAL_LOCK.lock();
            ArchitecturalBitStreamEngine::begin_profiler_session();
            let res = ArchitecturalBitStreamEngine::execute_from_hbm(
                TpuGeneration::V5e,
                DeviceId(0),
                &hbm_worker,
                None,
                HBM_IMEM_TENSORCORE_BASE,
                rodata_imem.len(),
                cmem_bytes.len(),
                0,
                &[(0x1000_0000, 16)],
                &[(0x1000_1000, 16)],
                0,
                &mut tc,
            );
            ArchitecturalBitStreamEngine::end_profiler_session();
            res
        };
        let _ = s_traced?;
        let s = ArchitecturalBitStreamEngine::execute_from_hbm(
            TpuGeneration::V5e,
            DeviceId(0),
            &hbm_worker,
            None,
            HBM_IMEM_TENSORCORE_BASE,
            rodata_imem.len(),
            cmem_bytes.len(),
            0,
            &[
                (0x1000_0000, 16),
                (0, 16),
                (0x1000_0000, 0),
                (0x1000_0000, 3),
            ],
            &[(0x1000_1000, 16)],
            0,
            &mut tc,
        )?;
        Ok(s.tc_bundles_retired)
    });
    let joined = worker.join().unwrap_or(Ok(0))?;
    assert_eq!(joined, 1);

    let mut reserve_big = SparseHbmStore::new();
    reserve_big.reserve_huge_slab(0x9000_0000, 16_777_216);
    assert_eq!(reserve_big.slab_count(), 1);
    drop(reserve_big);
    let mut slab_hbm = SparseHbmStore::new();
    slab_hbm.reserve_huge_slab(0x2000_0000, 1024);
    assert_eq!(slab_hbm.slab_count(), 0);
    slab_hbm.write_bytes(0x2000_1000, &[0xAB_u8; 16]);
    slab_hbm.reserve_huge_slab(0x2000_0000, 128 * 1024);
    assert_eq!(slab_hbm.slab_count(), 1);
    // Second reservation inside covered range is a no-op
    slab_hbm.reserve_huge_slab(0x2000_4000, 64 * 1024);
    assert_eq!(slab_hbm.slab_count(), 1);
    assert_eq!(slab_hbm.read_bytes(0x2000_1000, 4), vec![0xAB; 4]);

    // Exercise `write_owned_bytes`: empty, exact slab swap, sub-slab write, fresh slab with page cleanup, unaligned fallback, and IMEM hash invalidation
    slab_hbm.write_owned_bytes(0x3000_0000, Vec::new());
    slab_hbm.reserve_huge_slab(0x3000_0000, 64 * 1024);
    slab_hbm.write_owned_bytes(0x3000_0000, vec![0x33_u8; 64 * 1024]);
    assert_eq!(slab_hbm.read_bytes(0x3000_0000, 4), vec![0x33; 4]);
    slab_hbm.reserve_huge_slab(0x4000_0000, 128 * 1024);
    slab_hbm.write_owned_bytes(0x4000_0000, vec![0x44_u8; 64 * 1024]);
    assert_eq!(slab_hbm.read_bytes(0x4000_0000, 4), vec![0x44; 4]);
    slab_hbm.write_bytes(0x5000_0000, &[0x11_u8; 16]);
    let _ = slab_hbm.imem_cmem_content_hash64(0x5000_0000, 64 * 1024, 64);
    slab_hbm.write_owned_bytes(0x5000_0000, vec![0x55_u8; 64 * 1024]);
    assert_eq!(slab_hbm.read_bytes(0x5000_0000, 4), vec![0x55; 4]);
    slab_hbm.write_owned_bytes(0x5000_0100, vec![0x66_u8; 128]);
    assert_eq!(slab_hbm.read_bytes(0x5000_0100, 4), vec![0x66; 4]);
    // Aligned small `write_owned_bytes` (`< HBM_SLAB_MIN_BYTES`, `282:16 F`) and partially overlapping slab (`286:20 F`), plus `contiguous_slice(_, 0)` (`324:12 T`)
    slab_hbm.write_owned_bytes(0x6000_0000, vec![0x77_u8; 4096]);
    assert_eq!(slab_hbm.read_bytes(0x6000_0000, 4), vec![0x77; 4]);
    slab_hbm.write_owned_bytes(0x5000_8000, vec![0x88_u8; 64 * 1024]);
    assert_eq!(slab_hbm.read_bytes(0x5000_8000, 4), vec![0x88; 4]);
    assert_eq!(slab_hbm.contiguous_slice(0x5000_8000, 0), Some(&[][..]));

    // Cover `try_execute_rodata_borrowed_slices` (>64KiB contiguous slab input, zero-addr/len input, and >4MiB paged fallback),
    // `slot_fast_hit` (`imem_iova > HBM_IMEM_TENSORCORE_BASE`), `global_precompiled_cmem_cache`, and `>= 256 KiB` output commit:
    let big_prog = CompiledProgram::compile(
            "mlir",
            b"module { func.func @main(%x: tensor<65536xf32>, %y: tensor<4xf32>) -> tensor<65536xf32> { return %x : tensor<65536xf32> } }",
            &[],
        )?;
    let big_cmem = big_prog.serialize();
    let big_cmem_key = compute_cmem_rodata_key(&big_cmem);
    global_precompiled_cmem_cache()
        .lock()
        .insert(big_cmem_key, Arc::new(big_prog.clone()));
    let nop_bundle = LloBundle {
        generation: TpuGeneration::V6e,
        bundle_flags: 0x0001,
        pred_mask: 0x0001,
        ..LloBundle::default()
    };
    let big_imem = encode_bundle_for_generation(TpuGeneration::V6e, &nop_bundle);
    let big_hbm = Arc::new(Mutex::new(SparseHbmStore::new()));
    {
        let mut g = big_hbm.lock();
        g.write_bytes(HBM_IMEM_TENSORCORE_BASE, &big_imem);
        g.write_bytes(HBM_CMEM_RODATA_BASE, &big_cmem);
        g.write_owned_bytes(0x2000_0000, vec![0_u8; 262_144]);
    }
    let mut tc_big = 0_u32;
    // 1. Precompiled CMEM cache hit + >64KiB contiguous slab input + `(0, 0)` input + >=256KiB output commit
    let s_big = ArchitecturalBitStreamEngine::execute_from_hbm(
        TpuGeneration::V6e,
        DeviceId(0),
        &big_hbm,
        None,
        HBM_IMEM_TENSORCORE_BASE,
        big_imem.len(),
        big_cmem.len(),
        0,
        &[(0x2000_0000, 262_144), (0, 0)],
        &[(0x2100_0000, 262_144)],
        0,
        &mut tc_big,
    )?;
    assert_eq!(s_big.tc_bundles_retired, 1);

    // 2. `try_execute_rodata_borrowed_slices` with `> 4 MiB` unallocated/paged input -> returns `Ok(None)`
    assert_eq!(
        ArchitecturalBitStreamEngine::try_execute_rodata_borrowed_slices(
            &big_hbm,
            &big_prog,
            &[(0x7000_0000, 5 * 1024 * 1024), (0, 16)],
            &[(0x2100_0000, 262_144)],
        )?,
        None
    );

    // 3. `slot_fast_hit` (`imem_iova > HBM_IMEM_TENSORCORE_BASE`)
    let fast_slot_iova = HBM_IMEM_TENSORCORE_BASE + 0x4000;
    register_resident_imem_slot_entry(fast_slot_iova, TpuGeneration::V6e, &big_imem, &big_prog);
    let s_slot = ArchitecturalBitStreamEngine::execute_from_hbm(
        TpuGeneration::V6e,
        DeviceId(0),
        &big_hbm,
        None,
        fast_slot_iova,
        big_imem.len(),
        0,
        0,
        &[(0x2000_0000, 262_144), (0x7000_0000, 16), (0x1000, 0)],
        &[(0x2100_0000, 262_144)],
        0,
        &mut tc_big,
    )?;
    assert_eq!(s_slot.tc_bundles_retired, 1);

    // 4. `write_owned_bytes` unaligned length (`279 F`), sub-slab offset (`286 F`),
    //    `register_precompiled_cmem_program` with MXU bundle (`706`),
    //    and `execute_from_hbm` `.rodata` non-borrowed path with `(0, 4)`, `(addr, 0)`, `(addr, 3)`, and `>= 4 MiB` output (`1370..1390`, `1651`)
    {
        let mut hbm_mut = big_hbm.lock();
        hbm_mut.write_owned_bytes(0x4000_0000, vec![7_u8; 5000]);
        hbm_mut.reserve_huge_slab(0x5000_0000, 2 * HBM_SLAB_MIN_BYTES);
        hbm_mut.write_owned_bytes(
            0x5000_0000 + (HBM_PAGE_BYTES as u64),
            vec![9_u8; HBM_SLAB_MIN_BYTES],
        );
    }
    let mxu_prog = CompiledProgram::compile(
            "mlir",
            b"module { func.func @main(%a: tensor<4x4xf32>, %b: tensor<4x4xf32>) -> tensor<4x4xf32> { %c = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0] : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32> return %c : tensor<4x4xf32> } }",
            &[],
        )?;
    let mxu_imem = mxu_prog.relocate_generation_bitstream(TpuGeneration::V5e, &[], &[]);
    register_resident_imem_slot_entry(0x7000_0000, TpuGeneration::V5e, &mxu_imem, &mxu_prog);

    let mut huge_id_prog = CompiledProgram::compile(
            "mlir",
            b"module { func.func @main(%x: tensor<2097152xf32>, %y: tensor<3xi8>) -> tensor<2097152xf32> { return %x : tensor<2097152xf32> } }",
            &[],
        )?;
    huge_id_prog
        .instruction_bundles
        .push(crate::compiler::opcode::TpuInstructionBundle {
            pc_offset: 0,
            opcode: crate::compiler::opcode::TpuOpCode::Sort,
            operand_slots: vec![0],
            output_slot: 0,
            sync_flag_id: 0,
            attrs: crate::compiler::opcode::InstructionAttrs {
                custom_call_target: String::from("NoOp"),
                output_shape: Some(crate::types::Shape::new(
                    ElementType::F32,
                    vec![2_097_152],
                    None,
                    None,
                )?),
                ..crate::compiler::opcode::InstructionAttrs::default()
            },
        });
    assert!(!TpuCoreVmState::can_execute_program_with_borrowed_slices(
        &huge_id_prog
    ));
    let huge_imem = huge_id_prog.relocate_generation_bitstream(TpuGeneration::V5e, &[], &[]);
    let huge_cmem = huge_id_prog.serialize();
    {
        let mut hbm_mut = big_hbm.lock();
        hbm_mut.write_bytes(HBM_IMEM_TENSORCORE_BASE + 0x20000, &huge_imem);
        hbm_mut.write_bytes(HBM_CMEM_RODATA_BASE, &huge_cmem);
        hbm_mut.reserve_huge_slab(0x6000_0000, 8_388_608);
        hbm_mut.reserve_huge_slab(0x6200_0000, 8_388_608);
    }
    ArchitecturalBitStreamEngine::clear_program_cache();
    register_resident_imem_slot_entry(
        HBM_IMEM_TENSORCORE_BASE + 0x20000,
        TpuGeneration::V5e,
        &huge_imem,
        &huge_id_prog,
    );
    for out_desc in [(0x6200_0000_u64, 8_388_608_usize), (0_u64, 0_usize)] {
        let _ = ArchitecturalBitStreamEngine::execute_from_hbm(
            TpuGeneration::V5e,
            DeviceId(0),
            &big_hbm,
            None,
            HBM_IMEM_TENSORCORE_BASE + 0x20000,
            huge_imem.len(),
            huge_cmem.len(),
            0,
            &[
                (0x6000_0000, 8_388_608),
                (0x6000_0000, 3),
                (0, 4),
                (0x6000_0000, 0),
            ],
            &[out_desc],
            0,
            &mut tc_big,
        )?;
    }

    // Exercise `deallocate_range`, `take_large_hbm_slab_for_overwrite`, `recycle_large_hbm_slab`,
    // and `lookup_immutable_hbm_slab_token` across all branches
    assert_eq!(lookup_immutable_hbm_slab_token(&[0_u8; 64]), None);
    {
        let mut hbm_pool_test = SparseHbmStore::new();
        hbm_pool_test.deallocate_range(0x1000, 0);
        hbm_pool_test.write_bytes(0x7000_0000, &[0xAB_u8; 128]);
        hbm_pool_test.deallocate_range(0x7000_0100, 256);
        assert_eq!(hbm_pool_test.read_bytes(0x7000_0000, 4), vec![0xAB; 4]);
        let slab_data = vec![0x5C_u8; HBM_SLAB_MIN_BYTES];
        hbm_pool_test.write_owned_bytes(0x7100_0000, slab_data);
        hbm_pool_test.write_owned_bytes(0x7200_0000, vec![0x9D_u8; HBM_SLAB_MIN_BYTES * 2]);
        let tok_opt = hbm_pool_test
            .contiguous_slice(0x7100_0000, HBM_SLAB_MIN_BYTES)
            .and_then(lookup_immutable_hbm_slab_token);
        assert!(tok_opt.is_some());
        // Deallocate exact `0x7100_0000` slab while `0x7200_0000` extends past `end_addr`
        hbm_pool_test.deallocate_range(0x7000_0000, 0x0200_0000 + HBM_SLAB_MIN_BYTES);
        assert_eq!(hbm_pool_test.slab_count(), 1);
    }
    for _ in 0..=(MAX_RECYCLED_LARGE_HBM_SLABS + 1) {
        let big = take_large_hbm_slab_for_overwrite(LARGE_HBM_SLAB_RECYCLE_THRESHOLD_BYTES);
        assert_eq!(big.len(), LARGE_HBM_SLAB_RECYCLE_THRESHOLD_BYTES);
        recycle_large_hbm_slab(big);
    }
    // Exercise `v.len() >= byte_len` (`truncate`) and `v.len() < byte_len` (`resize`) on recycled slab
    let mut shrunk = take_large_hbm_slab_for_overwrite(LARGE_HBM_SLAB_RECYCLE_THRESHOLD_BYTES);
    shrunk.truncate(LARGE_HBM_SLAB_RECYCLE_THRESHOLD_BYTES - 4096);
    recycle_large_hbm_slab(shrunk);
    let regrown = take_large_hbm_slab_for_overwrite(LARGE_HBM_SLAB_RECYCLE_THRESHOLD_BYTES);
    assert_eq!(regrown.len(), LARGE_HBM_SLAB_RECYCLE_THRESHOLD_BYTES);
    let truncated = take_large_hbm_slab_for_overwrite(LARGE_HBM_SLAB_RECYCLE_THRESHOLD_BYTES);
    assert_eq!(truncated.len(), LARGE_HBM_SLAB_RECYCLE_THRESHOLD_BYTES);

    // Exercise `SparseHbmStore::contiguous_slice_mut` across zero, paged, out-of-range, and slab hit
    let mut hbm_mut_store = SparseHbmStore::new();
    assert_eq!(
        hbm_mut_store
            .contiguous_slice_mut(0x1000, 0)
            .as_deref()
            .map(<[u8]>::len),
        Some(0)
    );
    assert!(hbm_mut_store.contiguous_slice_mut(0x1000, 64).is_none());
    hbm_mut_store.write_owned_bytes(0x8000_0000, vec![0x11_u8; HBM_SLAB_MIN_BYTES]);
    assert!(
        hbm_mut_store
            .contiguous_slice_mut(0x8000_0000, HBM_SLAB_MIN_BYTES * 2)
            .is_none()
    );
    if let Some(mut_sl) = hbm_mut_store.contiguous_slice_mut(0x8000_0000, 16) {
        mut_sl.fill(0x22);
    }
    assert_eq!(hbm_mut_store.read_bytes(0x8000_0000, 4), vec![0x22; 4]);

    // Exercise `recycle_large_hbm_slab` (< threshold, overflow > MAX_RECYCLED_LARGE_HBM_SLABS, and > 2x capacity skip)
    recycled_large_slab_pool().lock().clear();
    recycle_large_hbm_slab(vec![0_u8; 64]);
    recycle_large_hbm_slab(Vec::with_capacity(
        LARGE_HBM_SLAB_RECYCLE_THRESHOLD_BYTES * 2 + 4096,
    ));
    let _ = take_large_hbm_slab_for_overwrite(LARGE_HBM_SLAB_RECYCLE_THRESHOLD_BYTES);
    recycled_large_slab_pool().lock().clear();
    for _ in 0..=(MAX_RECYCLED_LARGE_HBM_SLABS + 2) {
        recycle_large_hbm_slab(Vec::with_capacity(LARGE_HBM_SLAB_RECYCLE_THRESHOLD_BYTES));
    }
    let _ = take_large_hbm_slab_for_overwrite(LARGE_HBM_SLAB_RECYCLE_THRESHOLD_BYTES + 4096);
    let _ = take_large_hbm_slab_for_overwrite(LARGE_HBM_SLAB_RECYCLE_THRESHOLD_BYTES);

    // Exercise zero-copy donated in-place `SparseCoreEmbeddingUpdateFused` in `ArchitecturalBitStreamEngine`
    // (both unique donation `pending_in_place` + `in_place_mask` and duplicate input/output alias rejection)
    let sc_tbl_rows = 1024_usize;
    let sc_width = 512_usize; // `1024 * 512 * 4 = 2 MiB == HBM_SLAB_MIN_BYTES`
    let sc_tbl_bytes = sc_tbl_rows * sc_width * 4;
    let sc_tbl_sh = crate::types::Shape::new(ElementType::F32, vec![1024, 512], None, None)?;
    let sc_id_sh = crate::types::Shape::new(ElementType::S32, vec![1], None, None)?;
    let sc_upd_sh = crate::types::Shape::new(ElementType::F32, vec![1, 512], None, None)?;
    let mut sc_prog = CompiledProgram::compile(
            "mlir",
            b"module { func.func @main(%t: tensor<1024x512xf32>, %i: tensor<1xi32>, %u: tensor<1x512xf32>) -> (tensor<1024x512xf32>, tensor<1x512xf32>) { return %t, %u : tensor<1024x512xf32>, tensor<1x512xf32> } }",
            &[],
        )?;
    sc_prog.instruction_bundles = vec![crate::compiler::opcode::TpuInstructionBundle {
        pc_offset: 0,
        opcode: crate::compiler::opcode::TpuOpCode::SparseCoreEmbeddingUpdateFused,
        operand_slots: vec![0, 1, 2],
        output_slot: 3,
        sync_flag_id: 0,
        attrs: crate::compiler::opcode::InstructionAttrs {
            input_shapes: vec![sc_tbl_sh.clone(), sc_id_sh, sc_upd_sh.clone()],
            output_shape: Some(sc_tbl_sh.clone()),
            sparsecore_embedding_update: Some(Box::new(
                crate::compiler::opcode::SparseCoreEmbeddingUpdateAttr {
                    table_rows: sc_tbl_rows,
                    feature_width: sc_width,
                    scatter_overwrite: true,
                    has_probe_gather: false,
                    probe_col_start: 0,
                    probe_col_limit: sc_width,
                    probe_col_stride: 1,
                },
            )),
            ..crate::compiler::opcode::InstructionAttrs::default()
        },
    }];
    sc_prog.output_slots = vec![3, 2];
    sc_prog.output_shapes = vec![sc_tbl_sh, sc_upd_sh];
    let mut sc_imem = sc_prog.relocate_generation_bitstream(TpuGeneration::V5e, &[], &[]);
    let mut sc_cmem = sc_prog.serialize();
    let sc_imem_addr = HBM_IMEM_TENSORCORE_BASE + 0x30000;
    let sc_hbm = Arc::new(Mutex::new(SparseHbmStore::new()));
    let tbl_addr = 0x5000_0000_u64;
    let id_addr = 0x5100_0000_u64;
    let upd_addr = 0x5100_1000_u64;
    let out1_addr = 0x5100_4000_u64;
    {
        let mut g = sc_hbm.lock();
        g.write_bytes(sc_imem_addr, &sc_imem);
        g.write_bytes(HBM_CMEM_RODATA_BASE, &sc_cmem);
        g.write_owned_bytes(tbl_addr, vec![0_u8; sc_tbl_bytes]);
        g.write_bytes(id_addr, &2_i32.to_le_bytes());
        g.write_bytes(
            upd_addr,
            &vec![3.5_f32; sc_width]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<u8>>(),
        );
    }
    ArchitecturalBitStreamEngine::clear_program_cache();
    register_resident_imem_slot_entry(sc_imem_addr, TpuGeneration::V5e, &sc_imem, &sc_prog);
    // Unique donated table (`outputs[0] == inputs[0]`) -> mutated directly in-place
    let _ = ArchitecturalBitStreamEngine::execute_from_hbm(
        TpuGeneration::V5e,
        DeviceId(0),
        &sc_hbm,
        None,
        sc_imem_addr,
        sc_imem.len(),
        sc_cmem.len(),
        0,
        &[
            (tbl_addr, sc_tbl_bytes),
            (id_addr, 4),
            (upd_addr, sc_width * 4),
        ],
        &[(tbl_addr, sc_tbl_bytes), (out1_addr, sc_width * 4)],
        0,
        &mut tc_big,
    )?;
    let row2_off = u64::try_from(2 * sc_width * 4).unwrap_or(0);
    let row2_first = sc_hbm.lock().read_bytes(tbl_addr + row2_off, 4);
    assert_eq!(row2_first, 3.5_f32.to_le_bytes());

    // Duplicate output address (`outputs[0] == outputs[1] == tbl_addr`) and duplicate input address rejection
    sc_prog.output_slots = vec![3, 3];
    sc_imem = sc_prog.relocate_generation_bitstream(TpuGeneration::V5e, &[], &[]);
    sc_cmem = sc_prog.serialize();
    {
        let mut g = sc_hbm.lock();
        g.write_bytes(sc_imem_addr, &sc_imem);
        g.write_bytes(HBM_CMEM_RODATA_BASE, &sc_cmem);
    }
    ArchitecturalBitStreamEngine::clear_program_cache();
    register_resident_imem_slot_entry(sc_imem_addr, TpuGeneration::V5e, &sc_imem, &sc_prog);
    let _ = ArchitecturalBitStreamEngine::execute_from_hbm(
        TpuGeneration::V5e,
        DeviceId(0),
        &sc_hbm,
        None,
        sc_imem_addr,
        sc_imem.len(),
        sc_cmem.len(),
        0,
        &[
            (tbl_addr, sc_tbl_bytes),
            (id_addr, 4),
            (upd_addr, sc_width * 4),
        ],
        &[(tbl_addr, sc_tbl_bytes), (tbl_addr, sc_tbl_bytes)],
        0,
        &mut tc_big,
    )?;
    let _ = ArchitecturalBitStreamEngine::execute_from_hbm(
        TpuGeneration::V5e,
        DeviceId(0),
        &sc_hbm,
        None,
        sc_imem_addr,
        sc_imem.len(),
        sc_cmem.len(),
        0,
        &[
            (tbl_addr, sc_tbl_bytes),
            (tbl_addr, 4),
            (upd_addr, sc_width * 4),
        ],
        &[(tbl_addr, sc_tbl_bytes), (out1_addr, sc_tbl_bytes)],
        0,
        &mut tc_big,
    )?;

    // Cover `take_large_hbm_slab_for_overwrite` growth (`prev_len < byte_len`) tail-zeroing branch
    let mut cap96 = Vec::with_capacity(96 * 1024 * 1024);
    cap96.resize(64 * 1024 * 1024, 0xAA_u8);
    recycle_large_hbm_slab(cap96);
    let grown = take_large_hbm_slab_for_overwrite(96 * 1024 * 1024);
    assert_eq!(grown.len(), 96 * 1024 * 1024);
    assert_eq!(grown.get(64 * 1024 * 1024).copied(), Some(0_u8));
    assert_eq!(grown.last().copied(), Some(0_u8));
    recycle_large_hbm_slab(grown);
    let shrunk = take_large_hbm_slab_for_overwrite(64 * 1024 * 1024);
    assert_eq!(shrunk.len(), 64 * 1024 * 1024);
    recycle_large_hbm_slab(shrunk);
    let uninit_oversized = take_uninit_large_hbm_slab_capacity(256 * 1024 * 1024);
    assert_eq!(uninit_oversized.len(), 0);
    assert!(uninit_oversized.capacity() >= 256 * 1024 * 1024);
    recycle_large_hbm_slab(uninit_oversized);
    recycle_large_hbm_slab(Vec::with_capacity(112 * 1024 * 1024));
    let uninit_reused = take_uninit_large_hbm_slab_capacity(80 * 1024 * 1024);
    assert_eq!(uninit_reused.len(), 0);
    assert!(uninit_reused.capacity() >= 80 * 1024 * 1024);
    recycled_large_slab_pool().lock().clear();
    let fresh_16m = take_large_hbm_slab_for_overwrite(16 * 1024 * 1024);
    assert_eq!(fresh_16m.len(), 16 * 1024 * 1024);
    let fresh_2m_plus = take_large_hbm_slab_for_overwrite(2_105_344);
    assert_eq!(fresh_2m_plus.len(), 2_105_344);
    let fresh_small = take_large_hbm_slab_for_overwrite(1024);
    assert_eq!(fresh_small.len(), 1024);
    let uninit_16m = take_uninit_large_hbm_slab_capacity(16 * 1024 * 1024);
    assert_eq!(uninit_16m.len(), 0);
    let uninit_2m_plus = take_uninit_large_hbm_slab_capacity(2_105_344);
    assert_eq!(uninit_2m_plus.len(), 0);
    let uninit_small = take_uninit_large_hbm_slab_capacity(1024);
    assert_eq!(uninit_small.len(), 0);
    {
        let mut g = sc_hbm.lock();
        g.insert_periodic_slab(
            0x9000_0000,
            PeriodicHbmSlab {
                elem_count: 16,
                elem_bytes: 1,
                period_elems: 4,
                root_is_f32: false,
                period_bytes: vec![1_u8, 2, 3, 4],
            },
        );
        let res_bytes = g.resident_allocated_bytes();
        drop(g);
        assert!(res_bytes >= 16);
    }
    Ok(())
}
