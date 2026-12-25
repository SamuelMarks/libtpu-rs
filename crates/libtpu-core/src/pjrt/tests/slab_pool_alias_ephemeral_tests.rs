//! Unit tests for `AlignedTensorSlabPool`, zero-copy aliases, and ephemeral HBM pools.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use crate::proto::{CompileOptionsProtoExt as _, ProtoSchemaMessage as _};

/// Verifies [`AlignedTensorSlab`], [`AlignedTensorSlabPool`] size-class reuse/eviction, `64 KiB..=16 MiB` [`PjrtCoreBuffer`] pooled slab readouts,
///
/// and multi-output [`PjrtCoreLoadedExecutable::execute_on_device_fast_slots`].
#[test]
#[allow(clippy::too_many_lines)]
fn test_aligned_tensor_slab_pool_and_multi_output_fast_slots() -> LibTpuResult<()> {
    assert_eq!(AlignedTensorSlabPool::bucket_for_size(0), None);
    assert_eq!(
        AlignedTensorSlabPool::bucket_for_size(MAX_INLINE_SMALL_TENSOR_BYTES),
        None
    );
    assert_eq!(
        AlignedTensorSlabPool::bucket_for_size(MAX_POOLED_FAST_PATH_SLAB_BYTES + 1),
        None
    );
    assert_eq!(
        AlignedTensorSlabPool::bucket_for_size(MAX_INLINE_SMALL_TENSOR_BYTES + 1),
        Some((0, MAX_INLINE_SMALL_TENSOR_BYTES * 2))
    );
    assert_eq!(
        AlignedTensorSlabPool::bucket_for_size(MAX_POOLED_FAST_PATH_SLAB_BYTES),
        Some((7, MAX_POOLED_FAST_PATH_SLAB_BYTES))
    );

    let empty_slab = AlignedTensorSlab::from_slice_with_capacity(0, &[], 0);
    assert!(empty_slab.is_empty());
    assert_eq!(empty_slab.len(), 0);

    let pool = AlignedTensorSlabPool::default();
    assert!(pool.checkout_populated(&[1, 2], 2).is_none());
    let len_96k = 96 * 1024;
    let payload_a = vec![0x5A_u8; len_96k - 16];
    let mut slab1 = pool
        .checkout_populated(&payload_a, len_96k)
        .ok_or_else(|| LibTpuError::InvalidArgument {
            parameter: "len_96k",
            reason: String::from("expected 128 KiB bucket"),
        })?;
    assert!(!slab1.is_empty());
    assert_eq!(slab1.len(), len_96k);
    assert!(slab1.capacity() >= 128 * 1024);
    assert_eq!(slab1.as_slice().first().copied(), Some(0x5A));
    assert_eq!(slab1.as_slice().last().copied(), Some(0x00));
    slab1.populate_from_slice(&[0x3C_u8; 8], 16);
    assert_eq!(slab1.len(), 16);
    pool.recycle_slab(slab1);

    let slab2 = pool
        .checkout_populated(&vec![0xA5_u8; len_96k], len_96k)
        .ok_or_else(|| LibTpuError::InvalidArgument {
            parameter: "len_96k",
            reason: String::from("expected reused 128 KiB slab"),
        })?;
    assert_eq!(slab2.as_slice().last().copied(), Some(0xA5));
    assert_eq!(pool.stats(), (1, 1));
    pool.recycle_slab(slab2);
    pool.recycle_slab(empty_slab);
    for _ in 0..(MAX_RETAINED_ALIGNED_SLABS_PER_BUCKET + 2) {
        pool.recycle_slab(AlignedTensorSlab::from_slice_with_capacity(
            128 * 1024,
            &[1_u8; 4],
            4,
        ));
    }

    let hal = Arc::new(SimulatedTpuHal::new(&TpuInitConfig::default()));
    let client = PjrtCoreClient::new(hal, ProcessIndex(0))?;
    let med_shape = Shape::new(ElementType::F32, vec![20_000], None, None)?; // 80,000 B (> 64 KiB)
    let med_bytes = vec![7_u8; 80_000];
    let med_buf = client.buffer_from_host(DeviceId(0), med_shape.clone(), &med_bytes)?;
    assert!(!med_buf.has_inline_small_bytes());
    assert!(med_buf.has_pooled_fast_slab());

    let mut dst_slice = vec![0_u8; 80_000];
    assert_eq!(med_buf.read_into_host_slice(&mut dst_slice)?, 80_000);
    assert_eq!(dst_slice.first().copied(), Some(7));
    assert_eq!(med_buf.to_host_bytes()?.len(), 80_000);

    // Overwrite HBM + cache with fresh payload to exercise previous-slab replacement + CopyToDevice/Bitcast sharing
    let updated_bytes = vec![9_u8; 80_000];
    client
        .hal
        .write_device_memory(DeviceId(0), med_buf.address, &updated_bytes)?;
    med_buf.cache_inline_small_bytes(&updated_bytes);
    let copied_med = med_buf.copy_to_device(DeviceId(1), MemorySpaceId(3))?;
    assert!(copied_med.has_pooled_fast_slab());
    let bitcast_med = med_buf.bitcast(ElementType::S32, vec![20_000])?;
    assert!(bitcast_med.has_pooled_fast_slab());
    assert_eq!(bitcast_med.to_host_bytes()?.first().copied(), Some(9));
    med_buf.delete()?;
    bitcast_med.delete()?;
    copied_med.delete()?;

    // Multi-output tuple fast slots (`num_outputs == 2`) with `> 64 KiB` output tensors
    let multi_mlir = br"
module @multi_out_fast {
  func.func @main(%x: tensor<20000xf32>) -> (tensor<20000xf32>, tensor<20000xf32>) {
%0 = stablehlo.add %x, %x : tensor<20000xf32>
%1 = stablehlo.multiply %x, %0 : tensor<20000xf32>
return %0, %1 : tensor<20000xf32>, tensor<20000xf32>
  }
}
";
    let loaded = client.compile_and_load("mlir", multi_mlir, b"")?;
    let in_f32 = vec![2.0_f32; 20_000];
    let in_raw: &[u8] = bytemuck::cast_slice(&in_f32);
    let in_buf = client.buffer_from_host(DeviceId(0), med_shape, in_raw)?;
    let fast_outs =
        loaded.execute_on_device_fast_slots(DeviceId(0), MemorySpaceId(0), &[&in_buf], &[])?;
    assert_eq!(fast_outs.len(), 2);
    for out_b in &fast_outs {
        assert!(out_b.has_pooled_fast_slab());
    }
    let out0_bytes = fast_outs
        .first()
        .map(PjrtCoreBuffer::to_host_bytes)
        .transpose()?
        .unwrap_or_default();
    let out1_bytes = fast_outs
        .get(1)
        .map(PjrtCoreBuffer::to_host_bytes)
        .transpose()?
        .unwrap_or_default();
    assert_eq!(
        out0_bytes
            .get(..4)
            .and_then(|s| <[u8; 4]>::try_from(s).ok())
            .map(f32::from_le_bytes),
        Some(4.0_f32)
    );
    assert_eq!(
        out1_bytes
            .get(..4)
            .and_then(|s| <[u8; 4]>::try_from(s).ok())
            .map(f32::from_le_bytes),
        Some(8.0_f32)
    );

    // Cover non-pooled small slab recycle (`<= 64 KiB`), `> 16 MiB` `cache_inline_small_bytes`
    // skip, shared-`Arc` slab replacement, and stale-epoch `read_into_host_slice` / `to_host_bytes`
    // / `copy_to_device` branches on pooled fast slabs.
    let pool = AlignedTensorSlabPool::new();
    pool.recycle_slab(AlignedTensorSlab::from_slice_with_capacity(
        1024,
        &[1, 2],
        2,
    ));
    assert_eq!(pool.stats(), (0, 0));

    let huge_shape = Shape::new(ElementType::U8, vec![16_777_220], None, None)?;
    let huge_addr = client.hal.allocate_device_memory(
        DeviceId(0),
        MemoryKind::DeviceHbm,
        huge_shape.on_device_byte_size(),
    )?;
    let huge_buf = PjrtCoreBuffer::new(
        DeviceId(0),
        MemorySpaceId(0),
        huge_shape,
        huge_addr,
        Arc::clone(&client.hal),
    );
    huge_buf.cache_inline_small_bytes(&[1_u8; 64]);
    assert!(!huge_buf.has_inline_small_bytes());
    assert!(!huge_buf.has_pooled_fast_slab());
    huge_buf.delete()?;

    // Replace `pooled_fast_slab` both when uniquely owned and when shared via `bitcast`,
    // then bump HBM write epoch to exercise stale-epoch fallbacks.
    let epoch_shape = Shape::new(ElementType::U8, vec![80_000], None, None)?;
    let epoch_buf = client.buffer_from_host(DeviceId(0), epoch_shape, &vec![5_u8; 80_000])?;
    epoch_buf.cache_inline_small_bytes(&vec![6_u8; 80_000]);
    let shared_view = epoch_buf.bitcast(ElementType::U8, vec![80_000])?;
    epoch_buf.cache_inline_small_bytes(&vec![7_u8; 80_000]);
    let _ = crate::runtime_state::bump_hal_hbm_write_epoch();
    let mut partial_dst = [0_u8; 16];
    assert_eq!(epoch_buf.read_into_host_slice(&mut partial_dst)?, 16);
    let _ = crate::runtime_state::bump_hal_hbm_write_epoch();
    assert_eq!(epoch_buf.to_host_bytes()?.len(), 80_000);
    let _ = crate::runtime_state::bump_hal_hbm_write_epoch();
    let copied_stale = epoch_buf.copy_to_device(DeviceId(1), MemorySpaceId(3))?;
    copied_stale.delete()?;
    shared_view.delete()?;
    epoch_buf.delete()?;

    let small_shape = Shape::new(ElementType::F32, vec![4], None, None)?;
    let small_fresh = client.buffer_from_host(DeviceId(0), small_shape, &[0_u8; 16])?;
    let small_copied = small_fresh.copy_to_device(DeviceId(1), MemorySpaceId(3))?;
    small_copied.delete()?;
    small_fresh.delete()?;
    Ok(())
}

/// Exercises `is_zero_copy_spmd_alias` predicates, warm/cold/forward/reverse/empty-output
/// SPMD zero-copy alias propagation, and in-place `SPMDShardToFullShape`.
#[test]
#[allow(clippy::too_many_lines, clippy::similar_names)]
fn test_spmd_zero_copy_alias_and_shard_to_full_in_place_branches() -> LibTpuResult<()> {
    use crate::compiler::{
        FusedElementwiseDag, FusedExternalInputStride, FusedMicroInstruction, FusedOperandSource,
        InstructionAttrs, TpuInstructionBundle, TpuOpCode,
    };
    use crate::types::{FusionKind, FusionRegionId};

    let hal = Arc::new(SimulatedTpuHal::new(&TpuInitConfig::default()));
    let client = PjrtCoreClient::new(hal, ProcessIndex(0))?;
    let mk_sh = |et: ElementType, n: i64| Shape::new(et, vec![n], None, None);
    let sh_f32 = mk_sh(ElementType::F32, 4)?;
    let sh_s32 = mk_sh(ElementType::S32, 4)?;
    let d0 = client.buffer_from_host(DeviceId(0), sh_f32.clone(), &[1_u8; 16])?;
    let d1 = client.buffer_from_host(DeviceId(1), sh_f32.clone(), &[2_u8; 16])?;
    let s0 = [&d0];
    let s1 = [&d1];

    let mk_b = |opcode: TpuOpCode,
                ops: &[usize],
                out: usize,
                attrs: InstructionAttrs|
     -> TpuInstructionBundle {
        TpuInstructionBundle {
            pc_offset: 0,
            opcode,
            operand_slots: ops.to_vec(),
            output_slot: out,
            sync_flag_id: 0,
            attrs,
        }
    };
    let alias_attrs = |target: &str| InstructionAttrs {
        custom_call_target: String::from(target),
        input_shapes: vec![sh_f32.clone()],
        output_shape: Some(sh_f32.clone()),
        ..InstructionAttrs::default()
    };
    let barrier = |slot: usize| {
        mk_b(
            TpuOpCode::AllReduceSumF32,
            &[slot],
            slot,
            InstructionAttrs {
                input_shapes: vec![sh_f32.clone()],
                output_shape: Some(sh_f32.clone()),
                ..InstructionAttrs::default()
            },
        )
    };
    let dummy_dag = FusedElementwiseDag {
        kind: FusionKind::LoopElementwise,
        region_id: FusionRegionId(1),
        output_elems: 4,
        num_local_regs: 1,
        output_reg: 0,
        external_strides: vec![FusedExternalInputStride::contiguous(4)],
        ops: vec![FusedMicroInstruction {
            opcode: TpuOpCode::NegF32,
            dst_reg: 0,
            src0: FusedOperandSource::ExternalInput(0),
            src1: FusedOperandSource::InlineConstF32(0),
            src2: FusedOperandSource::InlineConstF32(0),
            cmp_dir: 0,
        }],
    };

    let base_loaded = client.compile_and_load(
        "mlir",
        br"module @spmd_alias { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { return %x : tensor<4xf32> } }",
        b"",
    )?;
    let mut p1 = base_loaded.executable.program.clone();
    p1.explicit_parameter_shardings.clear();
    p1.output_slots = vec![1];
    p1.instruction_bundles = vec![
        mk_b(TpuOpCode::Identity, &[0], 0, alias_attrs("")),
        mk_b(TpuOpCode::CustomCall, &[0], 2, alias_attrs("Sharding")),
        mk_b(
            TpuOpCode::Identity,
            &[2],
            3,
            InstructionAttrs {
                extra_output_shapes: vec![sh_f32.clone()],
                ..alias_attrs("")
            },
        ),
        barrier(3),
        mk_b(TpuOpCode::Identity, &[3], 1, alias_attrs("")),
        mk_b(
            TpuOpCode::FusedElementwise,
            &[1],
            4,
            InstructionAttrs {
                fused_dag: Some(dummy_dag),
                ..alias_attrs("")
            },
        ),
        barrier(1),
        mk_b(TpuOpCode::Identity, &[1], 4, InstructionAttrs::default()),
        barrier(1),
        mk_b(
            TpuOpCode::Convert,
            &[1],
            4,
            InstructionAttrs {
                input_shapes: vec![sh_f32.clone()],
                output_shape: Some(sh_s32),
                ..InstructionAttrs::default()
            },
        ),
        barrier(1),
        mk_b(
            TpuOpCode::NegF32,
            &[1],
            4,
            alias_attrs("xla.sdy.GlobalToLocalShape"),
        ),
        barrier(1),
        mk_b(
            TpuOpCode::CustomCall,
            &[1],
            4,
            alias_attrs("UnknownSpmdCustomTarget"),
        ),
        mk_b(
            TpuOpCode::CustomCall,
            &[0],
            0,
            alias_attrs("SPMDFullToShardShape"),
        ),
        mk_b(
            TpuOpCode::CustomCall,
            &[0],
            5,
            alias_attrs("SPMDFullToShardShape"),
        ),
        mk_b(
            TpuOpCode::CustomCall,
            &[4],
            2,
            alias_attrs("SPMDFullToShardShape"),
        ),
        mk_b(
            TpuOpCode::CustomCall,
            &[1],
            1,
            alias_attrs("SPMDShardToFullShape"),
        ),
    ];
    let exec1 = PjrtCoreLoadedExecutable::new(
        PjrtCoreExecutable::new(p1),
        vec![DeviceId(0), DeviceId(1)],
        Arc::clone(&client.hal),
    );
    let r_cold = exec1.execute_all_devices(MemorySpaceId(0), &[&s0, &s1])?;
    assert_eq!(r_cold.len(), 2);
    let _ = crate::runtime_state::bump_hal_hbm_write_epoch();
    let r_warm = exec1.execute_all_devices(MemorySpaceId(0), &[&s0, &s1])?;
    assert_eq!(r_warm.len(), 2);

    let mut p2 = base_loaded.executable.program;
    p2.explicit_parameter_shardings.clear();
    p2.output_slots.clear();
    p2.instruction_bundles = vec![
        mk_b(TpuOpCode::Identity, &[0], 2, alias_attrs("")),
        barrier(2),
        mk_b(TpuOpCode::Identity, &[2], 3, alias_attrs("")),
        barrier(3),
        mk_b(TpuOpCode::Identity, &[3], 1, alias_attrs("")),
    ];
    let exec2 = PjrtCoreLoadedExecutable::new(
        PjrtCoreExecutable::new(p2),
        vec![DeviceId(0), DeviceId(1)],
        Arc::clone(&client.hal),
    );
    let r_empty_slots = exec2.execute_all_devices(MemorySpaceId(0), &[&s0, &s1])?;
    assert_eq!(r_empty_slots.len(), 2);

    // Cover stationary `Slice` memoization across all predicate branches:
    // 1) Span with ONLY stationary `Slice` (`active_span.is_empty()` on 2nd warm step)
    // 2) Span with stationary `Slice` + overwritten-later `Slice` + written-in-span `Slice`
    //    + multi-operand/extra-output `Slice` + donated (`register_buf_ids == 0`) `Slice`
    let sl_attrs = InstructionAttrs {
        input_shapes: vec![sh_f32.clone()],
        output_shape: Some(sh_f32.clone()),
        slice_starts: vec![0],
        slice_limits: vec![4],
        slice_strides: vec![1],
        ..InstructionAttrs::default()
    };
    let mut p_slice_only = exec2.executable.program;
    p_slice_only.output_slots = vec![5];
    p_slice_only.instruction_bundles = vec![
        mk_b(TpuOpCode::Slice, &[0], 4, sl_attrs.clone()),
        mk_b(
            TpuOpCode::AllReduceSumF32,
            &[4],
            5,
            InstructionAttrs {
                input_shapes: vec![sh_f32.clone()],
                output_shape: Some(sh_f32.clone()),
                ..InstructionAttrs::default()
            },
        ),
    ];
    let exec_sl_only = PjrtCoreLoadedExecutable::new(
        PjrtCoreExecutable::new(p_slice_only),
        vec![DeviceId(0), DeviceId(1)],
        Arc::clone(&client.hal),
    );
    let _ = exec_sl_only.execute_all_devices(MemorySpaceId(0), &[&s0, &s1])?;
    let _ = crate::runtime_state::bump_hal_hbm_write_epoch();
    let _ = exec_sl_only.execute_all_devices(MemorySpaceId(0), &[&s0, &s1])?;

    let mut sl_extra_attrs = sl_attrs.clone();
    sl_extra_attrs.extra_output_shapes = vec![sh_f32.clone()];
    let mut p_slice_edges = exec_sl_only.executable.program;
    p_slice_edges.parameter_shapes = vec![sh_f32.clone(), sh_f32.clone()];
    p_slice_edges.buffer_donations = vec![crate::types::BufferDonationPair {
        param: crate::types::ParameterSlotIndex(1),
        output: crate::types::OutputSlotIndex(0),
        must_alias: false,
    }];
    p_slice_edges.instruction_bundles = vec![
        // Overwritten later in same span (`output_slot == 2` overwritten by `NegF32` -> slot 2)
        mk_b(TpuOpCode::Slice, &[0], 2, sl_attrs.clone()),
        mk_b(TpuOpCode::NegF32, &[0], 2, alias_attrs("")),
        // Reads `written_in_span` (`slot 2`)
        mk_b(TpuOpCode::Slice, &[2], 3, sl_attrs.clone()),
        // Multi-operand `Slice` (`operand_slots.len() != 1`)
        mk_b(TpuOpCode::Slice, &[0, 0], 4, sl_attrs.clone()),
        // Non-empty `extra_output_shapes`
        mk_b(TpuOpCode::Slice, &[0], 6, sl_extra_attrs),
        // Stationary `Slice` on immutable slot 0 (`already_memoized` hit on 2nd run while `active_span` non-empty)
        mk_b(TpuOpCode::Slice, &[0], 8, sl_attrs.clone()),
        // `Slice` on donated slot 1 (`register_buf_ids[1] == 0`)
        mk_b(TpuOpCode::Slice, &[1], 9, sl_attrs),
        mk_b(
            TpuOpCode::AllReduceSumF32,
            &[8],
            5,
            InstructionAttrs {
                input_shapes: vec![sh_f32.clone()],
                output_shape: Some(sh_f32.clone()),
                ..InstructionAttrs::default()
            },
        ),
    ];
    let exec_sl_edges = PjrtCoreLoadedExecutable::new(
        PjrtCoreExecutable::new(p_slice_edges),
        vec![DeviceId(0), DeviceId(1)],
        Arc::clone(&client.hal),
    );
    let don_a0 = client.buffer_from_host(DeviceId(0), sh_f32.clone(), &[0_u8; 16])?;
    let don_a1 = client.buffer_from_host(DeviceId(1), sh_f32.clone(), &[0_u8; 16])?;
    let _ =
        exec_sl_edges.execute_all_devices(MemorySpaceId(0), &[&[&d0, &don_a0], &[&d1, &don_a1]])?;
    let don_b0 = client.buffer_from_host(DeviceId(0), sh_f32.clone(), &[0_u8; 16])?;
    let don_b1 = client.buffer_from_host(DeviceId(1), sh_f32, &[0_u8; 16])?;
    let _ =
        exec_sl_edges.execute_all_devices(MemorySpaceId(0), &[&[&d0, &don_b0], &[&d1, &don_b1]])?;

    d0.delete()?;
    d1.delete()?;
    Ok(())
}

/// Exercises `ephemeral_small_hbm_bucket`, `EphemeralSmallHbmPool`, `TpuHal`/`LinuxDeviceHal`/ `HalBackend` ephemeral checkout/recycle, deferred `hbm_dirty` flushes,
///
/// and SPMD output staging.
#[test]
#[allow(clippy::too_many_lines, clippy::similar_names)]
fn test_ephemeral_small_hbm_pool_and_dirty_flush_branches() -> LibTpuResult<()> {
    use crate::compiler::{InstructionAttrs, TpuInstructionBundle, TpuOpCode};
    use crate::hal::{
        EphemeralSmallHbmPool, HalBackend, KernelDriverMode, LinuxDeviceHal, MockKernelSyscalls,
        VirtualVfioGasketDevice, ephemeral_small_hbm_bucket,
    };

    // 1. `ephemeral_small_hbm_bucket` & `EphemeralSmallHbmPool` edge cases.
    assert_eq!(
        ephemeral_small_hbm_bucket(ByteSize(128)),
        Some((0, ByteSize(4096)))
    );
    assert_eq!(
        ephemeral_small_hbm_bucket(ByteSize(8000)),
        Some((1, ByteSize(8192)))
    );
    assert_eq!(
        ephemeral_small_hbm_bucket(ByteSize(65_536)),
        Some((4, ByteSize(65_536)))
    );
    assert_eq!(
        ephemeral_small_hbm_bucket(ByteSize(16_777_216)),
        Some((12, ByteSize(16_777_216)))
    );
    assert_eq!(ephemeral_small_hbm_bucket(ByteSize(16_777_217)), None);

    let raw_pool = EphemeralSmallHbmPool::new();
    assert_eq!(raw_pool.try_checkout(99, DeviceId(0)), None);
    assert_eq!(raw_pool.try_checkout(0, DeviceId(0)), None);
    assert!(!raw_pool.try_recycle(99, DeviceId(0), DeviceAddress(0x1000)));
    assert!(raw_pool.try_recycle(0, DeviceId(1), DeviceAddress(0x2000)));
    assert_eq!(raw_pool.try_checkout(0, DeviceId(0)), None);
    for idx in 1..16_u64 {
        assert!(raw_pool.try_recycle(0, DeviceId(0), DeviceAddress(0x3000 + idx * 0x1000)));
    }
    assert!(!raw_pool.try_recycle(0, DeviceId(0), DeviceAddress(0x9_0000)));
    assert!(raw_pool.try_checkout(0, DeviceId(0)).is_some());
    assert_eq!(raw_pool.idle_bytes_for_device(DeviceId(0)), 14 * 4096);
    assert_eq!(raw_pool.idle_bytes_for_device(DeviceId(1)), 4096);
    assert_eq!(raw_pool.drain_all().len(), 15);
    assert_eq!(raw_pool.drain_all().len(), 0);

    // 2. Default `TpuHal`, `HalBackend::{Simulated, Linux}`, and non-emulated `LinuxDeviceHal`.
    let cfg = TpuInitConfig::default();
    let sim_backend = HalBackend::Simulated(SimulatedTpuHal::new(&cfg));
    let (sim_a, sim_b) = sim_backend.checkout_ephemeral_small_hbm(DeviceId(0), ByteSize(128))?;
    assert_eq!(sim_b, None);
    sim_backend.recycle_ephemeral_small_hbm(DeviceId(0), sim_a, 0)?;

    let vdev = VirtualVfioGasketDevice::from_config(&cfg);
    let linux_backend =
        HalBackend::Linux(LinuxDeviceHal::open(KernelDriverMode::Vfio, vdev, &cfg)?);
    let (lb_a, lb_b) = linux_backend.checkout_ephemeral_small_hbm(DeviceId(0), ByteSize(4096))?;
    assert_eq!(lb_b, Some(0));
    linux_backend.recycle_ephemeral_small_hbm(DeviceId(0), lb_a, 0)?;
    let (lb_reused, _) = linux_backend.checkout_ephemeral_small_hbm(DeviceId(0), ByteSize(4096))?;
    assert_eq!(lb_reused, lb_a);
    linux_backend.recycle_ephemeral_small_hbm(DeviceId(0), lb_reused, 0)?;
    let (lb_large, lb_large_b) =
        linux_backend.checkout_ephemeral_small_hbm(DeviceId(0), ByteSize(33_554_432))?;
    assert_eq!(lb_large_b, None);
    linux_backend.deallocate_device_memory(DeviceId(0), lb_large)?;
    assert!(
        linux_backend
            .checkout_ephemeral_small_hbm(DeviceId(99), ByteSize(4096))
            .is_err()
    );
    linux_backend.release_hardware_resources();

    let non_emu = LinuxDeviceHal::with_raw_fd(
        KernelDriverMode::Vfio,
        MockKernelSyscalls::new(65_536),
        77,
        &cfg,
    );
    let (ne_a, ne_b) = non_emu.checkout_ephemeral_small_hbm(DeviceId(0), ByteSize(128))?;
    assert_eq!(ne_b, None);
    non_emu.deallocate_device_memory(DeviceId(0), ne_a)?;

    // Overflow bucket on `LinuxDeviceHal` + `graceful_teardown_with_sysfs` non-empty drain.
    let vdev2 = VirtualVfioGasketDevice::from_config(&cfg);
    let lhal = Arc::new(LinuxDeviceHal::open(KernelDriverMode::Vfio, vdev2, &cfg)?);
    let mut checked_out = Vec::new();
    for _ in 0..17 {
        let (a, b) = lhal.checkout_ephemeral_small_hbm(DeviceId(0), ByteSize(128))?;
        assert_eq!(b, Some(0));
        checked_out.push(a);
    }
    for a in checked_out {
        lhal.recycle_ephemeral_small_hbm(DeviceId(0), a, 0)?;
    }
    assert!(
        lhal.recycle_ephemeral_small_hbm(DeviceId(0), DeviceAddress(0xdead_0000), 0)
            .is_err()
    );

    // 3. `PjrtCoreBuffer` ephemeral `copy_to_device`, epoch-independent dirty reads, bitcast,
    // `execute_on_device_fast_slots` flush (`Ok` + `Err`), `delete` (`Ok` + `Err`), and SPMD outputs.
    let lclient = PjrtCoreClient::new(Arc::clone(&lhal) as Arc<dyn TpuHal>, ProcessIndex(0))?;
    let sh4 = Shape::new(ElementType::F32, vec![4], None, None)?;
    let src = lclient.buffer_from_host(DeviceId(0), sh4.clone(), &[1_u8; 16])?;
    let ep_copy = src.copy_to_device(DeviceId(1), MemorySpaceId(3))?;
    let _ = crate::runtime_state::bump_hal_hbm_write_epoch();
    let mut host_sl = [0_u8; 16];
    assert_eq!(ep_copy.read_into_host_slice(&mut host_sl)?, 16);
    assert_eq!(host_sl, [1_u8; 16]);
    assert_eq!(ep_copy.to_host_bytes()?, vec![1_u8; 16]);
    let ep_chained = ep_copy.copy_to_device(DeviceId(0), MemorySpaceId(0))?;
    let bc_view = ep_chained.bitcast(ElementType::S32, vec![4])?;
    bc_view.delete()?;
    ep_chained.delete()?;

    // Zero-length buffer `copy_to_device` (`unpadded == 0` -> non-ephemeral fallback) + SPMD empty/large outputs.
    let sh0 = Shape::new(ElementType::F32, vec![0], None, None)?;
    let zbuf = lclient.buffer_from_host(DeviceId(0), sh0.clone(), &[])?;
    zbuf.cache_inline_small_bytes(&[]);
    let zcopy = zbuf.copy_to_device(DeviceId(1), MemorySpaceId(3))?;
    zcopy.delete()?;
    let _ = crate::runtime_state::bump_hal_hbm_write_epoch();
    let zcopy_stale = zbuf.copy_to_device(DeviceId(1), MemorySpaceId(3))?;
    zcopy_stale.delete()?;
    let stale_refreshed = src.copy_to_device(DeviceId(1), MemorySpaceId(3))?;
    stale_refreshed.delete()?;

    let add_exec = lclient.compile_and_load("mlir", b"module @add { stablehlo.add }", b"")?;
    let _ = src.to_host_bytes()?;
    let dirty_in0 = src.copy_to_device(DeviceId(0), MemorySpaceId(0))?;
    let dirty_in1 = src.copy_to_device(DeviceId(0), MemorySpaceId(0))?;
    let fast_outs = add_exec.execute_on_device_fast_slots(
        DeviceId(0),
        MemorySpaceId(0),
        &[&dirty_in0, &dirty_in1],
        &[],
    )?;
    for o in fast_outs {
        o.delete()?;
    }
    dirty_in0.delete()?;
    dirty_in1.delete()?;

    // Trigger `flush_dirty_hbm_if_needed` `Err` in `bitcast`, `execute_on_device_fast_slots`, and `delete` `Err`.
    let _ = src.to_host_bytes()?;
    let err_bc_buf = src.copy_to_device(DeviceId(0), MemorySpaceId(0))?;
    lhal.deallocate_device_memory(DeviceId(0), err_bc_buf.address)?;
    assert!(err_bc_buf.bitcast(ElementType::S32, vec![4]).is_err());

    let err_exec_buf = src.copy_to_device(DeviceId(0), MemorySpaceId(0))?;
    lhal.deallocate_device_memory(DeviceId(0), err_exec_buf.address)?;
    assert!(
        add_exec
            .execute_on_device_fast_slots(
                DeviceId(0),
                MemorySpaceId(0),
                &[&err_exec_buf, &src],
                &[],
            )
            .is_err()
    );

    let err_del_buf = src.copy_to_device(DeviceId(0), MemorySpaceId(0))?;
    // Fill bucket 0 BEFORE freeing `err_del_buf.address` so `err_del_buf.address` cannot be
    // re-issued by the buddy allocator and `err_del_buf.delete()` overflows into `Err`.
    let mut fillers = Vec::new();
    for _ in 0..16 {
        let (fa, _) = lhal.checkout_ephemeral_small_hbm(DeviceId(0), ByteSize(128))?;
        fillers.push(fa);
    }
    for fa in fillers {
        lhal.recycle_ephemeral_small_hbm(DeviceId(0), fa, 0)?;
    }
    lhal.deallocate_device_memory(DeviceId(0), err_del_buf.address)?;
    assert!(err_del_buf.delete().is_err());

    // SPMD output staging: `> 64 KiB` output, `0`-byte output, and invalid-device `checkout_ephemeral_small_hbm` `Err`.
    let sh_big = Shape::new(ElementType::U8, vec![80_000], None, None)?;
    let big0 = lclient.buffer_from_host(DeviceId(0), sh_big.clone(), &vec![2_u8; 80_000])?;
    let big1 = lclient.buffer_from_host(DeviceId(1), sh_big.clone(), &vec![2_u8; 80_000])?;
    let mk_ar_prog = |sh: &Shape| CompiledProgram {
        name: String::from("spmd_stage_test"),
        opcode: TpuOpCode::AllReduceSumF32,
        parameter_shapes: vec![sh.clone()],
        output_shapes: vec![sh.clone()],
        output_slots: vec![1],
        instruction_bundles: vec![TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::AllReduceSumF32,
            operand_slots: vec![0],
            output_slot: 1,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![sh.clone()],
                output_shape: Some(sh.clone()),
                ..InstructionAttrs::default()
            },
        }],
        ..add_exec.executable.program.clone()
    };
    let exec_big = PjrtCoreLoadedExecutable::new(
        PjrtCoreExecutable::new(mk_ar_prog(&sh_big)),
        vec![DeviceId(0), DeviceId(1)],
        Arc::clone(&lclient.hal),
    );
    for dev_outs in exec_big.execute_all_devices(MemorySpaceId(0), &[&[&big0], &[&big1]])? {
        for b in dev_outs {
            assert_eq!(b.to_host_bytes()?.len(), 80_000);
            b.delete()?;
        }
    }
    let z1 = lclient.buffer_from_host(DeviceId(1), sh0.clone(), &[])?;
    let exec_zero = PjrtCoreLoadedExecutable::new(
        PjrtCoreExecutable::new(mk_ar_prog(&sh0)),
        vec![DeviceId(0), DeviceId(1)],
        Arc::clone(&lclient.hal),
    );
    for dev_outs in exec_zero.execute_all_devices(MemorySpaceId(0), &[&[&zbuf], &[&z1]])? {
        for b in dev_outs {
            b.delete()?;
        }
    }
    let exec_bad_dev = PjrtCoreLoadedExecutable::new(
        PjrtCoreExecutable::new(mk_ar_prog(&sh4)),
        vec![DeviceId(0), DeviceId(99)],
        Arc::clone(&lclient.hal),
    );
    assert!(
        exec_bad_dev
            .execute_all_devices(MemorySpaceId(0), &[&[&src], &[&ep_copy]])
            .is_err()
    );

    big0.delete()?;
    big1.delete()?;
    zbuf.delete()?;
    z1.delete()?;
    ep_copy.delete()?;
    src.delete()?;

    // Phase 2 §5.2 `load_buffer_from_file_p2p` + `PjrtCoreAsyncTransferManager::transfer_file_slice_p2p`
    let p2p_tmp = std::env::temp_dir().join(format!("libtpu_pjrt_p2p_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&p2p_tmp);
    let p2p_file = p2p_tmp.join("shard.safetensors");
    let f32_payload: Vec<u8> = [1.5_f32, -2.5_f32, 3.25_f32, 8.0_f32]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let mut padded_file = vec![0_u8; 4096];
    padded_file.extend_from_slice(&f32_payload);
    let _ = std::fs::write(&p2p_file, &padded_file);
    let _ = lhal.pre_pin_bar2_hugepage_windows(2_097_152)?;
    let (p2p_buf, p2p_rep) =
        lclient.load_buffer_from_file_p2p(DeviceId(0), sh4.clone(), &p2p_file, 4096, false)?;
    assert_eq!(p2p_rep.bytes_transferred, 16);
    assert_eq!(p2p_buf.to_host_bytes()?, f32_payload);
    p2p_buf.delete()?;

    // Strict P2P failure on missing/unaligned file cleans up allocated HBM cleanly
    assert!(
        lclient
            .load_buffer_from_file_p2p(DeviceId(0), sh4.clone(), &p2p_file, 13, true)
            .is_err()
    );
    let tm = PjrtCoreAsyncTransferManager::create(
        DeviceId(0),
        MemorySpaceId(0),
        vec![sh4],
        &lclient.hal,
    )?;
    assert!(
        tm.transfer_file_slice_p2p(99, &p2p_file, 4096, false)
            .is_err()
    );
    let tm_rep = tm.transfer_file_slice_p2p(0, &p2p_file, 4096, false)?;
    assert_eq!(tm_rep.bytes_transferred, 16);
    let tm_buf = tm.retrieve_buffer(0)?;
    assert_eq!(tm_buf.to_host_bytes()?, f32_payload);

    {
        /// Mock `SyscallProvider` reporting `SamePciSwitchAcsCleared` for zero-copy `P2P` testing.
        #[derive(Debug)]
        struct ZeroCopySyscalls(MockKernelSyscalls);
        impl crate::hal::SyscallProvider for ZeroCopySyscalls {
            fn open_device(&self, path: &str) -> LibTpuResult<i32> {
                self.0.open_device(path)
            }
            fn ioctl_device(
                &self,
                fd: i32,
                request: u64,
                payload_size: usize,
            ) -> LibTpuResult<i32> {
                self.0.ioctl_device(fd, request, payload_size)
            }
            fn close_device(&self, fd: i32) -> LibTpuResult<()> {
                self.0.close_device(fd)
            }
            fn probe_sysfs_pci_p2p_topology(
                &self,
                _sysfs_root: &std::path::Path,
                _peer_bdf: &str,
                _tpu_bdf: &str,
            ) -> crate::types::PcieP2pDistanceClass {
                crate::types::PcieP2pDistanceClass::SamePciSwitchAcsCleared
            }
        }
        let zc_hal = Arc::new(LinuxDeviceHal::with_raw_fd(
            KernelDriverMode::Vfio,
            ZeroCopySyscalls(MockKernelSyscalls::new(65_536)),
            77,
            &cfg,
        ));
        let _ = zc_hal.pre_pin_bar2_hugepage_windows(2_097_152)?;
        let zc_client =
            PjrtCoreClient::new(Arc::clone(&zc_hal) as Arc<dyn TpuHal>, ProcessIndex(0))?;
        let (zc_buf, zc_rep) =
            zc_client.load_buffer_from_file_p2p(DeviceId(0), sh0, &p2p_file, 0, true)?;
        assert!(zc_rep.used_zero_copy_p2p);
        assert_eq!(
            zc_buf.host_pin_mode,
            crate::types::HostBufferPinMode::ZeroCopyBorrowed
        );
        zc_buf.delete()?;

        // Phase 2 §5.3 `load_safetensors_sharded_p2p` (ReplicatedAllChips, RowShardedAxis0, ColumnShardedAxis1, ZeroCopy + Fallback + Error)
        let st_path = p2p_tmp.join("sharded_4chip.safetensors");
        let mat_vals: [f32; 8] = [1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0]; // shape [2, 4]
        let mut mat_bytes = Vec::with_capacity(32);
        for v in mat_vals {
            mat_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let st_img = crate::hal::encode_safetensors_checkpoint_bytes(&[
            ("weight", "F32", &[2, 4], &mat_bytes),
            ("empty_col", "F32", &[0, 2], &[]),
        ]);
        std::fs::write(&st_path, &st_img).map_err(|e| LibTpuError::HardwareIoError {
            operation: "write",
            errno: 5,
            message: e.to_string(),
        })?;

        let rep_bufs = lclient.load_safetensors_sharded_p2p(
            &st_path,
            "weight",
            &[DeviceId(0), DeviceId(1)],
            crate::types::CheckpointShardPlacementSpec::ReplicatedAllChips,
            false,
        )?;
        assert_eq!(rep_bufs.len(), 2);
        for b in &rep_bufs {
            assert_eq!(b.to_host_bytes()?, mat_bytes);
        }

        let row_bufs = lclient.load_safetensors_sharded_p2p(
            &st_path,
            "weight",
            &[DeviceId(0), DeviceId(1)],
            crate::types::CheckpointShardPlacementSpec::RowShardedAxis0,
            false,
        )?;
        assert_eq!(row_bufs.len(), 2);
        assert_eq!(
            row_bufs.first().map(PjrtCoreBuffer::to_host_bytes),
            Some(Ok(mat_bytes.get(..16).unwrap_or(&[]).to_vec()))
        );
        assert_eq!(
            row_bufs.get(1).map(PjrtCoreBuffer::to_host_bytes),
            Some(Ok(mat_bytes.get(16..).unwrap_or(&[]).to_vec()))
        );

        let col_bufs = lclient.load_safetensors_sharded_p2p(
            &st_path,
            "weight",
            &[DeviceId(0), DeviceId(1)],
            crate::types::CheckpointShardPlacementSpec::ColumnShardedAxis1,
            false,
        )?;
        assert_eq!(col_bufs.len(), 2);
        let mut expected_col0 = Vec::new();
        for v in [1.0_f32, 2.0, 10.0, 20.0] {
            expected_col0.extend_from_slice(&v.to_le_bytes());
        }
        let mut expected_col1 = Vec::new();
        for v in [3.0_f32, 4.0, 30.0, 40.0] {
            expected_col1.extend_from_slice(&v.to_le_bytes());
        }
        assert_eq!(
            col_bufs.first().map(PjrtCoreBuffer::to_host_bytes),
            Some(Ok(expected_col0))
        );
        assert_eq!(
            col_bufs.get(1).map(PjrtCoreBuffer::to_host_bytes),
            Some(Ok(expected_col1))
        );

        // Empty 0-row column sharded + strict_p2p error rollback on ColumnShardedAxis1 + zero-copy ColumnShardedAxis1
        let empty_col_bufs = lclient.load_safetensors_sharded_p2p(
            &st_path,
            "empty_col",
            &[DeviceId(0), DeviceId(1)],
            crate::types::CheckpointShardPlacementSpec::ColumnShardedAxis1,
            false,
        )?;
        assert_eq!(empty_col_bufs.len(), 2);

        assert!(
            lclient
                .load_safetensors_sharded_p2p(
                    &st_path,
                    "weight",
                    &[DeviceId(0), DeviceId(1)],
                    crate::types::CheckpointShardPlacementSpec::ColumnShardedAxis1,
                    true,
                )
                .is_err()
        );

        // Also cover ZeroCopyBorrowed branch on ColumnShardedAxis1 with `zc_client` when 4 KiB-aligned!
        let aligned_hdr_pad = "p".repeat(3950);
        let mut aligned_json = format!(
            r#"{{"__metadata__":{{"pad":"{aligned_hdr_pad}"}},"w":{{"dtype":"F32","shape":[1,1],"data_offsets":[0,4]}}}}"#
        );
        while ((8 + aligned_json.len()) % 4096) != 0 {
            aligned_json.push(' ');
        }
        let mut aligned_st = (aligned_json.len() as u64).to_le_bytes().to_vec();
        aligned_st.extend_from_slice(aligned_json.as_bytes());
        aligned_st.extend_from_slice(&7.25_f32.to_le_bytes());
        let aligned_st_path = p2p_tmp.join("aligned_zc.safetensors");
        let _ = std::fs::write(&aligned_st_path, &aligned_st);
        let zc_col = zc_client.load_safetensors_sharded_p2p(
            &aligned_st_path,
            "w",
            &[DeviceId(0)],
            crate::types::CheckpointShardPlacementSpec::ColumnShardedAxis1,
            true,
        )?;
        assert_eq!(
            zc_col.first().map(|b| b.host_pin_mode),
            Some(crate::types::HostBufferPinMode::ZeroCopyBorrowed)
        );
    }

    let _ = std::fs::remove_dir_all(&p2p_tmp);

    let _ = lhal.graceful_teardown_with_sysfs(None)?;
    Ok(())
}
