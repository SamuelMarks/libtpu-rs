//! Post-`v0.0.54` Phase 2 & Phase 3 unit tests covering device-resident whole-step LLM training
//! budgets, arbitrary-batch streaming `dW = X^T @ dY -> AdamW`, SR-IOV physical-HBM buffer
//! residency, [`IndexedSparseCoreSgDmaPort`], [`PrecomputedMeshReplicaSchedule`], coalesced
//! dual-`pmap` reductions, and `#11` `@mhlo.erf`/`@mhlo.erfc`/Chebyshev `erfc` EUP folding.

use crate::compiler::ast::AstOpKind;
use crate::compiler::chlo::decompose_chlo_module_with_mode;
use crate::compiler::middle_end::{
    eval_streaming_outer_product_into_adamw_arbitrary_batch,
    validate_device_resident_whole_step_hbm_budget,
};
use crate::compiler::parser::parse_mlir_ast_module;
use crate::compiler::{CompiledProgram, TpuOpCode};
use crate::config::{HardwareDispatchMode, TpuInitConfig};
use crate::error::{LibTpuError, LibTpuResult};
use crate::hal::{
    IndexedSparseCoreAdagradRequest, IndexedSparseCoreSgDmaPort as _, KernelDriverMode,
    LinuxDeviceHal, SyscallProvider, TpuHal as _,
};
use crate::pjrt::{
    PjrtCoreEvent, PrecomputedMeshReplicaSchedule, PrecomputedReplicaGroupTopology,
    coalesce_dual_pmap_collectives_f32,
};
use crate::types::{
    AdamWHyperparamPacket, ByteSize, CollectiveReductionOp, DeviceId, FusedBackwardUpdateKind,
    LlmHiddenDimension, MemoryKind, SparseCoreSgDmaBatchCap, TpuGeneration,
    WholeStepFusionScheduleKind,
};

use super::MockGasketAndVfioSyscalls;

/// Mock SR-IOV POSIX kernel-driver syscall provider (`is_real_posix_kernel_driver() == true`,
/// `is_hardware_emulated_device() == false`) exercising the Cloud TPU guest-VF execution path.
#[derive(Debug, Default)]
struct MockSriovPosixSyscalls;

impl SyscallProvider for MockSriovPosixSyscalls {
    fn open_device(&self, _path: &str) -> LibTpuResult<i32> {
        Ok(77)
    }

    fn ioctl_device(&self, _fd: i32, _request: u64, _arg_size: usize) -> LibTpuResult<i32> {
        Ok(0)
    }

    fn ioctl_bytes(&self, _fd: i32, _request: u64, _payload: &mut [u8]) -> LibTpuResult<i32> {
        Ok(0)
    }

    fn close_device(&self, _fd: i32) -> LibTpuResult<()> {
        Ok(())
    }

    fn is_real_posix_kernel_driver(&self) -> bool {
        true
    }
}

/// Verifies `validate_device_resident_whole_step_hbm_budget` and
/// `eval_streaming_outer_product_into_adamw_arbitrary_batch` across all framework schedules,
/// tile sizes (`num_tokens <= 64` and `num_tokens > 64`), master formats, and error branches.
#[test]
fn test_post_v054_phase2_whole_step_budget_and_arbitrary_batch_adamw() -> LibTpuResult<()> {
    let h4096 = LlmHiddenDimension::new(4096)?;
    let h8192 = LlmHiddenDimension::new(8192)?;

    // Zero layers or zero chips -> `DeviceResidentWholeStepScheduleError`
    assert!(matches!(
        validate_device_resident_whole_step_hbm_budget(
            WholeStepFusionScheduleKind::JaxShardMapValueAndGradAdamW,
            h4096,
            0,
            4,
            32_000_000_000,
        ),
        Err(LibTpuError::DeviceResidentWholeStepScheduleError(_))
    ));
    assert!(matches!(
        validate_device_resident_whole_step_hbm_budget(
            WholeStepFusionScheduleKind::TorchDynamoAotAutogradAdamW,
            h4096,
            4,
            0,
            32_000_000_000,
        ),
        Err(LibTpuError::DeviceResidentWholeStepScheduleError(_))
    ));

    // HBM budget overflow -> `DeviceResidentWholeStepScheduleError`
    assert!(matches!(
        validate_device_resident_whole_step_hbm_budget(
            WholeStepFusionScheduleKind::TfXlaJitCrossReplicaAdamW,
            h8192,
            32,
            1,
            1_073_741_824,
        ),
        Err(LibTpuError::DeviceResidentWholeStepScheduleError(_))
    ));

    // Valid plans across all 3 frameworksSync only 4 bytes (scalar loss) per step
    for sched in [
        WholeStepFusionScheduleKind::JaxShardMapValueAndGradAdamW,
        WholeStepFusionScheduleKind::TorchDynamoAotAutogradAdamW,
        WholeStepFusionScheduleKind::TfXlaJitCrossReplicaAdamW,
    ] {
        let plan = validate_device_resident_whole_step_hbm_budget(
            sched,
            h4096,
            2,
            4,
            32_u64 * 1024 * 1024 * 1024,
        )?;
        assert_eq!(plan.host_d2h_sync_bytes_per_step, 4);
        assert!(plan.required_hbm_per_chip_bytes <= plan.available_hbm_per_chip_bytes);
    }

    // `PjrtCoreEvent::reset_ready_ok_in_place` coverage
    let mut ev = PjrtCoreEvent::ready_err(LibTpuError::InternalError {
        context: String::from("transient"),
    });
    ev.reset_ready_ok_in_place();
    assert!(ev.is_ready());
    ev.await_ready()?;

    // `eval_streaming_outer_product_into_adamw_arbitrary_batch`: `<= 64` delegation + `> 64` multi-tile
    let hp = AdamWHyperparamPacket::for_step(1.0e-3, 0.9, 0.999, 1.0e-8, 0.01, 1)?;
    let k_dim = 70_usize;
    let n_dim = 68_usize;
    let w_elems = k_dim * n_dim;

    // 1. `<= 64` delegation branch (`num_tokens = 16`)
    let x16 = vec![0.125_f32; 16 * k_dim];
    let dy16 = vec![0.25_f32; 16 * n_dim];
    let mut w = vec![0.5_f32; w_elems];
    let mut comp = vec![0.0_f32; w_elems];
    let mut m = vec![0.0_f32; w_elems];
    let mut v = vec![0.0_f32; w_elems];
    let mut bf16_out = vec![0_u16; w_elems];
    eval_streaming_outer_product_into_adamw_arbitrary_batch(
        FusedBackwardUpdateKind::StreamingOuterProductIntoFp32MasterAdamW,
        &hp,
        &x16,
        &dy16,
        16,
        k_dim,
        n_dim,
        &mut w,
        &mut comp,
        &mut m,
        &mut v,
        &mut bf16_out,
    )?;
    assert!(w.first().copied().unwrap_or(0.5) < 0.5_f32);

    // 2. `> 64` tokens (`num_tokens = 96`) across `Fp32Master`, `Bf16Kahan`, `SeparateGradAndAdamW`, & bad slice
    let x96 = vec![0.1_f32; 96 * k_dim];
    let dy96 = vec![0.2_f32; 96 * n_dim];
    assert!(matches!(
        eval_streaming_outer_product_into_adamw_arbitrary_batch(
            FusedBackwardUpdateKind::SeparateGradAndAdamW,
            &hp,
            &x96,
            &dy96,
            96,
            k_dim,
            n_dim,
            &mut w,
            &mut comp,
            &mut m,
            &mut v,
            &mut bf16_out,
        ),
        Err(LibTpuError::FusedBackwardAdamWTileError(_))
    ));
    assert!(matches!(
        eval_streaming_outer_product_into_adamw_arbitrary_batch(
            FusedBackwardUpdateKind::StreamingOuterProductIntoBf16KahanAdamW,
            &hp,
            &x96,
            &dy96,
            96,
            0,
            n_dim,
            &mut w,
            &mut comp,
            &mut m,
            &mut v,
            &mut bf16_out,
        ),
        Err(LibTpuError::FusedBackwardAdamWTileError(_))
    ));
    for kind in [
        FusedBackwardUpdateKind::StreamingOuterProductIntoFp32MasterAdamW,
        FusedBackwardUpdateKind::StreamingOuterProductIntoBf16KahanAdamW,
    ] {
        eval_streaming_outer_product_into_adamw_arbitrary_batch(
            kind,
            &hp,
            &x96,
            &dy96,
            96,
            k_dim,
            n_dim,
            &mut w,
            &mut comp,
            &mut m,
            &mut v,
            &mut bf16_out,
        )?;
    }
    assert_ne!(bf16_out.last().copied().unwrap_or(0), 0);
    Ok(())
}

/// Verifies `LinuxDeviceHal` SR-IOV physical-HBM device residency (`> 64 KiB` stationary &
/// donated buffers, lazy D2H sync, in-place host overwrite, D2D copy, `< 64 KiB` eager sync,
/// and `EphemeralSmallHbmPool` reuse on `is_real_posix_kernel_driver()`).
#[test]
#[allow(clippy::too_many_lines)]
fn test_post_v054_phase2_sriov_device_resident_hbm_and_ephemeral_pool() -> LibTpuResult<()> {
    let cfg = TpuInitConfig {
        generation: TpuGeneration::V6e,
        ..TpuInitConfig::default()
    };
    let hal = LinuxDeviceHal::open(KernelDriverMode::Vfio, MockSriovPosixSyscalls, &cfg)?;

    // 1. `EphemeralSmallHbmPool` checkout -> recycle -> reuse hit on `is_real_posix_kernel_driver()`
    let (eph_addr, eph_bucket) = hal.checkout_ephemeral_small_hbm(DeviceId(0), ByteSize(4096))?;
    assert!(eph_bucket.is_some());
    if let Some(b) = eph_bucket {
        hal.recycle_ephemeral_small_hbm(DeviceId(0), eph_addr, b)?;
    }
    let (eph_reused, _) = hal.checkout_ephemeral_small_hbm(DeviceId(0), ByteSize(4096))?;
    assert_eq!(eph_reused, eph_addr);
    hal.deallocate_device_memory(DeviceId(0), eph_reused)?;

    // 2. Compile a `> 64 KiB` (`32,768` `f32` = `131,072` B) program and run consecutive warm steps
    let large_mlir = r"
module @sriov_resident_step {
  func.func public @main(%x: tensor<32768xf32>, %w: tensor<32768xf32>) -> tensor<32768xf32> {
    %0 = stablehlo.add %x, %w : tensor<32768xf32>
    return %0 : tensor<32768xf32>
  }
}
";
    let large_prog = CompiledProgram::compile("mlir", large_mlir.as_bytes(), &[])?;
    let n_elems = 32_768_usize;
    let byte_len = n_elems * 4;
    let x_addr =
        hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(byte_len))?;
    let w_addr =
        hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(byte_len))?;
    let dst_copy_addr =
        hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(byte_len))?;

    let x_bytes: Vec<u8> = (0..n_elems).flat_map(|_| 2.0_f32.to_le_bytes()).collect();
    let w_bytes: Vec<u8> = (0..n_elems).flat_map(|_| 3.0_f32.to_le_bytes()).collect();
    hal.write_device_memory(DeviceId(0), x_addr, &x_bytes)?;
    hal.write_device_memory(DeviceId(0), w_addr, &w_bytes)?;

    // Step 1: Donated in-place update (`x_addr = x_addr + w_addr` -> `5.0`)
    hal.execute_program(DeviceId(0), &large_prog, &[x_addr, w_addr], &[x_addr])?;
    // Step 2 (warm): Both `x_addr` (device-resident dirty) and `w_addr` (stationary resident) stay on device (`5.0 + 3.0 = 8.0`)!
    hal.execute_program(DeviceId(0), &large_prog, &[x_addr, w_addr], &[x_addr])?;

    // Lazy `inspect_pinned_dma_buffer` & `read_device_memory` on `sriov_device_resident_dirty`
    let inspected = hal
        .inspect_pinned_dma_buffer(DeviceId(0), x_addr)
        .unwrap_or_default();
    let &[b0, b1, b2, b3] = inspected.first_chunk::<4>().unwrap_or(&[0_u8; 4]);
    assert!((f32::from_le_bytes([b0, b1, b2, b3]) - 8.0_f32).abs() < 1.0e-5);

    // `copy_device_to_device` from `sriov_device_resident_dirty` source
    hal.copy_device_to_device(
        DeviceId(0),
        x_addr,
        DeviceId(0),
        dst_copy_addr,
        ByteSize(byte_len),
    )?;
    let mut d2d_check = [0_u8; 4];
    hal.read_device_memory(DeviceId(0), dst_copy_addr, &mut d2d_check)?;
    assert!((f32::from_le_bytes(d2d_check) - 8.0_f32).abs() < 1.0e-5);

    // Host partial overwrite on `sriov_device_resident_dirty` buffer keeps `dev_hbm` coherent
    hal.write_device_memory(DeviceId(0), x_addr, &42.0_f32.to_le_bytes())?;
    let mut ow_check = [0_u8; 4];
    hal.read_device_memory(DeviceId(0), x_addr, &mut ow_check)?;
    assert!((f32::from_le_bytes(ow_check) - 42.0_f32).abs() < 1.0e-5);

    // 3. `< 64 KiB` output program exercises eager staging writeback branch
    let small_mlir = r"
module @sriov_small_step {
  func.func public @main(%a: tensor<4xf32>) -> tensor<4xf32> {
    %0 = stablehlo.add %a, %a : tensor<4xf32>
    return %0 : tensor<4xf32>
  }
}
";
    let small_prog = CompiledProgram::compile("mlir", small_mlir.as_bytes(), &[])?;
    let s_in = hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(16))?;
    let s_out = hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(16))?;
    let s_bytes: Vec<u8> = [1.5_f32; 4].iter().flat_map(|v| v.to_le_bytes()).collect();
    hal.write_device_memory(DeviceId(0), s_in, &s_bytes)?;
    hal.execute_program(DeviceId(0), &small_prog, &[s_in], &[s_out])?;
    let mut s_rx = [0_u8; 4];
    hal.read_device_memory(DeviceId(0), s_out, &mut s_rx)?;
    assert!((f32::from_le_bytes(s_rx) - 3.0_f32).abs() < 1.0e-5);

    hal.deallocate_device_memory(DeviceId(0), s_in)?;
    hal.deallocate_device_memory(DeviceId(0), s_out)?;
    hal.deallocate_device_memory(DeviceId(0), x_addr)?;
    hal.deallocate_device_memory(DeviceId(0), w_addr)?;
    hal.deallocate_device_memory(DeviceId(0), dst_copy_addr)?;
    hal.close()?;
    Ok(())
}

/// Verifies `IndexedSparseCoreSgDmaPort`, `PrecomputedMeshReplicaSchedule`,
/// `coalesce_dual_pmap_collectives_f32`, and `erfc_eup_rewriter` (`#11`) across all branches.
#[test]
#[allow(clippy::too_many_lines)]
fn test_post_v054_phase3_indexed_sparse_sg_dma_spmd_ring_and_erfc_eup() -> LibTpuResult<()> {
    let cfg = TpuInitConfig {
        generation: TpuGeneration::V6e,
        ..TpuInitConfig::default()
    };
    let mut gated_hal = LinuxDeviceHal::open(
        KernelDriverMode::Vfio,
        MockGasketAndVfioSyscalls::new(),
        &cfg,
    )?;
    let tbl_addr =
        gated_hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(64 * 16))?;
    let acc_addr =
        gated_hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(64 * 16))?;
    let init_tbl: Vec<u8> = (0..256).flat_map(|_| 1.0_f32.to_le_bytes()).collect();
    let init_acc: Vec<u8> = (0..256).flat_map(|_| 0.0_f32.to_le_bytes()).collect();
    gated_hal.write_device_memory(DeviceId(0), tbl_addr, &init_tbl)?;
    gated_hal.write_device_memory(DeviceId(0), acc_addr, &init_acc)?;

    let cap2 = SparseCoreSgDmaBatchCap::new(2)?;
    let cap8 = SparseCoreSgDmaBatchCap::new(8)?;

    // Error branches: empty/malformed, negative row ID, OOB row ID, batch-cap overflow
    assert!(matches!(
        gated_hal.execute_indexed_dirty_row_adagrad_sg_dma(&IndexedSparseCoreAdagradRequest {
            device_id: DeviceId(0),
            table_base_hbm: tbl_addr,
            accum_base_hbm: acc_addr,
            table_rows: 0,
            embedding_dim: 4,
            raw_row_ids: &[0],
            grad_f32: &[1.0; 4],
            lr: 0.1,
            eps: 1.0e-6,
            batch_cap: cap8,
        }),
        Err(LibTpuError::IndexedSparseCoreSgDmaError(_))
    ));
    assert!(matches!(
        gated_hal.execute_indexed_dirty_row_adagrad_sg_dma(&IndexedSparseCoreAdagradRequest {
            device_id: DeviceId(0),
            table_base_hbm: tbl_addr,
            accum_base_hbm: acc_addr,
            table_rows: 64,
            embedding_dim: 4,
            raw_row_ids: &[-1],
            grad_f32: &[1.0; 4],
            lr: 0.1,
            eps: 1.0e-6,
            batch_cap: cap8,
        }),
        Err(LibTpuError::IndexedSparseCoreSgDmaError(_))
    ));
    assert!(matches!(
        gated_hal.execute_indexed_dirty_row_adagrad_sg_dma(&IndexedSparseCoreAdagradRequest {
            device_id: DeviceId(0),
            table_base_hbm: tbl_addr,
            accum_base_hbm: acc_addr,
            table_rows: 64,
            embedding_dim: 4,
            raw_row_ids: &[64],
            grad_f32: &[1.0; 4],
            lr: 0.1,
            eps: 1.0e-6,
            batch_cap: cap8,
        }),
        Err(LibTpuError::IndexedSparseCoreSgDmaError(_))
    ));
    assert!(matches!(
        gated_hal.execute_indexed_dirty_row_adagrad_sg_dma(&IndexedSparseCoreAdagradRequest {
            device_id: DeviceId(0),
            table_base_hbm: tbl_addr,
            accum_base_hbm: acc_addr,
            table_rows: 64,
            embedding_dim: 4,
            raw_row_ids: &[1, 2, 3],
            grad_f32: &[1.0; 12],
            lr: 0.1,
            eps: 1.0e-6,
            batch_cap: cap2,
        }),
        Err(LibTpuError::IndexedSparseCoreSgDmaError(_))
    ));

    // Duplicate-row coalescing (`[5, 2, 5]` -> `2` unique dirty rows) on gated guest
    let rep_gated =
        gated_hal.execute_indexed_dirty_row_adagrad_sg_dma(&IndexedSparseCoreAdagradRequest {
            device_id: DeviceId(0),
            table_base_hbm: tbl_addr,
            accum_base_hbm: acc_addr,
            table_rows: 64,
            embedding_dim: 4,
            raw_row_ids: &[5, 2, 5],
            grad_f32: &[1.0_f32; 12],
            lr: 0.1,
            eps: 0.000_001,
            batch_cap: cap8,
        })?;
    assert_eq!(rep_gated.input_nnz_rows, 3);
    assert_eq!(rep_gated.unique_dirty_rows, 2);
    assert!(!rep_gated.rang_authenticated_sc_doorbells);

    // Authenticated silicon `SC0..SC3` doorbell branch
    let mut ungated_hal = LinuxDeviceHal::open(
        KernelDriverMode::Vfio,
        crate::hal::emulator::VirtualVfioGasketDevice::from_config(&cfg),
        &cfg,
    )?;
    let _ = ungated_hal.graduate_authenticated_bare_metal_hib(
        DeviceId(0),
        HardwareDispatchMode::Auto,
        None,
        None,
        None,
    )?;
    let u_tbl = ungated_hal.allocate_device_memory(
        DeviceId(0),
        MemoryKind::DeviceHbm,
        ByteSize(64 * 16),
    )?;
    let u_acc = ungated_hal.allocate_device_memory(
        DeviceId(0),
        MemoryKind::DeviceHbm,
        ByteSize(64 * 16),
    )?;
    ungated_hal.write_device_memory(DeviceId(0), u_tbl, &init_tbl)?;
    ungated_hal.write_device_memory(DeviceId(0), u_acc, &init_acc)?;
    let rep_ungated =
        ungated_hal.execute_indexed_dirty_row_adagrad_sg_dma(&IndexedSparseCoreAdagradRequest {
            device_id: DeviceId(0),
            table_base_hbm: u_tbl,
            accum_base_hbm: u_acc,
            table_rows: 64,
            embedding_dim: 4,
            raw_row_ids: &[3],
            grad_f32: &[2.0_f32; 4],
            lr: 0.05,
            eps: 1.0e-6,
            batch_cap: cap8,
        })?;
    assert!(rep_ungated.rang_authenticated_sc_doorbells);
    let _ = ungated_hal.close();

    // `PrecomputedMeshReplicaSchedule` & `coalesce_dual_pmap_collectives_f32`
    assert_eq!(
        PrecomputedMeshReplicaSchedule::classify_replica_groups(&[], 4),
        PrecomputedReplicaGroupTopology::FullWorldRing { world_size: 4 }
    );
    assert_eq!(
        PrecomputedMeshReplicaSchedule::classify_replica_groups(&[vec![0, 1, 2, 3]], 4),
        PrecomputedReplicaGroupTopology::FullWorldRing { world_size: 4 }
    );
    assert_eq!(
        PrecomputedMeshReplicaSchedule::classify_replica_groups(&[vec![0, 1], vec![2]], 4),
        PrecomputedReplicaGroupTopology::FullWorldRing { world_size: 4 }
    );
    assert!(matches!(
        PrecomputedMeshReplicaSchedule::classify_replica_groups(&[vec![0, 1], vec![2, 3]], 4),
        PrecomputedReplicaGroupTopology::SubgroupMesh2D(ref sub)
            if sub.num_groups == 2 && sub.group_size == 2 && sub.flattened_members.len() == 4
    ));

    let dual_ar_mlir = r"
module @dual_pmap {
  func.func public @main(%x: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
    %0 = stablehlo.all_reduce %x, replica_groups = dense<[[0, 1, 2, 3]]> : tensor<1x4xi64> : (tensor<4xf32>) -> tensor<4xf32>
    %1 = stablehlo.all_reduce %x, replica_groups = dense<[[0, 1, 2, 3]]> : tensor<1x4xi64> : (tensor<4xf32>) -> tensor<4xf32>
    return %0, %1 : tensor<4xf32>, tensor<4xf32>
  }
}
";
    let dual_prog = CompiledProgram::compile("mlir", dual_ar_mlir.as_bytes(), &[])?;
    let sched = PrecomputedMeshReplicaSchedule::compile_for_program(&dual_prog, 4);
    assert!(sched.coalesced_dual_pmap_pair.is_some());

    assert!(
        coalesce_dual_pmap_collectives_f32(
            &[],
            CollectiveReductionOp::Sum,
            false,
            CollectiveReductionOp::Sum,
            true,
        )
        .is_err()
    );
    assert!(
        coalesce_dual_pmap_collectives_f32(
            &[&[1.0, 2.0], &[3.0]],
            CollectiveReductionOp::Sum,
            false,
            CollectiveReductionOp::Sum,
            true,
        )
        .is_err()
    );
    let (psum, pmean) = coalesce_dual_pmap_collectives_f32(
        &[&[2.0, 4.0], &[6.0, 8.0]],
        CollectiveReductionOp::Sum,
        false,
        CollectiveReductionOp::Sum,
        true,
    )?;
    assert_eq!(psum, vec![8.0, 12.0]);
    assert_eq!(pmean, vec![4.0, 6.0]);

    let (pmax_mean, pmin) = coalesce_dual_pmap_collectives_f32(
        &[&[2.0, 10.0], &[6.0, 4.0]],
        CollectiveReductionOp::Max,
        true,
        CollectiveReductionOp::Min,
        false,
    )?;
    assert_eq!(pmax_mean, vec![3.0, 5.0]);
    assert_eq!(pmin, vec![2.0, 4.0]);

    let (pprod, _) = coalesce_dual_pmap_collectives_f32(
        &[&[2.0, 3.0], &[4.0, 5.0]],
        CollectiveReductionOp::Product,
        false,
        CollectiveReductionOp::Max,
        false,
    )?;
    assert_eq!(pprod, vec![8.0, 15.0]);

    // `#11` `@mhlo.erf`, `@mhlo.erfc`, and MLIR C++ 32+ op Chebyshev `erfc` folding
    let erfc_mlir = r"
module @jit_erf_erfc {
  func.func public @main(%x: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4xf32>) {
    %e0 = stablehlo.custom_call @mhlo.erf(%x) : (tensor<4xf32>) -> tensor<4xf32>
    %e1 = stablehlo.custom_call @mhlo.erfc(%x) : (tensor<4xf32>) -> tensor<4xf32>
    %keep_cc = stablehlo.custom_call @tpu.opaque_marker(%x) : (tensor<4xf32>) -> tensor<4xf32>
    %c_one = stablehlo.constant dense<1.000000e+00> : tensor<4xf32>
    %c_2pi = stablehlo.constant dense<1.12837911> : tensor<4xf32>
    %c_clamp = stablehlo.constant dense<-8.87228394e+01> : tensor<4xf32>
    %c_non_splat = stablehlo.constant dense<[1.0, 2.0, 3.0, 4.0]> : tensor<4xf32>
    %p0 = stablehlo.constant dense<0.1> : tensor<4xf32>
    %p1 = stablehlo.constant dense<0.2> : tensor<4xf32>
    %p2 = stablehlo.constant dense<0.3> : tensor<4xf32>
    %p3 = stablehlo.constant dense<0.4> : tensor<4xf32>
    %p4 = stablehlo.constant dense<0.5> : tensor<4xf32>
    %p5 = stablehlo.constant dense<0.6> : tensor<4xf32>
    %p6 = stablehlo.constant dense<0.7> : tensor<4xf32>
    %p7 = stablehlo.constant dense<0.8> : tensor<4xf32>
    %p8 = stablehlo.constant dense<0.9> : tensor<4xf32>
    %p9 = stablehlo.constant dense<1.1> : tensor<4xf32>
    %p10 = stablehlo.constant dense<1.2> : tensor<4xf32>
    %p11 = stablehlo.constant dense<1.3> : tensor<4xf32>
    %p12 = stablehlo.constant dense<1.4> : tensor<4xf32>
    %p13 = stablehlo.constant dense<1.5> : tensor<4xf32>
    %p14 = stablehlo.constant dense<1.6> : tensor<4xf32>
    %p15 = stablehlo.constant dense<1.7> : tensor<4xf32>
    %p16 = stablehlo.constant dense<1.8> : tensor<4xf32>
    %p17 = stablehlo.constant dense<1.9> : tensor<4xf32>
    %abs_x = stablehlo.abs %x : tensor<4xf32>
    %cmp = stablehlo.compare LT, %abs_x, %c_one, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
    %poly_a = stablehlo.add %p0, %c_2pi : tensor<4xf32>
    %mul_a = stablehlo.multiply %x, %poly_a : tensor<4xf32>
    %sub_a = stablehlo.subtract %c_one, %mul_a : tensor<4xf32>
    %mul_b = stablehlo.multiply %poly_a, %x : tensor<4xf32>
    %sub_b = stablehlo.subtract %c_one, %mul_b : tensor<4xf32>
    %large = stablehlo.exponential %c_clamp : tensor<4xf32>
    %cheb_a = stablehlo.select %cmp, %sub_a, %large : tensor<4xi1>, tensor<4xf32>
    %cheb_b = stablehlo.select %cmp, %sub_b, %c_non_splat : tensor<4xi1>, tensor<4xf32>
    %sum_cheb = stablehlo.add %cheb_a, %cheb_b : tensor<4xf32>
    return %e0, %e1, %sum_cheb, %keep_cc : tensor<4xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4xf32>
  }
}
";
    let mut ast = parse_mlir_ast_module(erfc_mlir)?;
    decompose_chlo_module_with_mode(&mut ast, true);
    let ops = &ast
        .functions
        .first()
        .and_then(|f| f.body.blocks.first())
        .map(|b| &b.operations)
        .ok_or_else(|| LibTpuError::InternalError {
            context: String::from("missing main block"),
        })?;
    let num_erf_ops = ops
        .iter()
        .filter(|o| o.op_kind == AstOpKind::HardwareOp(TpuOpCode::Erf))
        .count();
    let num_complement_ops = ops
        .iter()
        .filter(|o| o.op_kind == AstOpKind::HardwareOp(TpuOpCode::Erfc))
        .count();
    assert_eq!(num_erf_ops, 1);
    assert_eq!(num_complement_ops, 3);
    // Dead polynomial constants (`%p0..%p17`, `%c_clamp`, etc.) were pruned!
    assert!(ops.len() <= 8);

    Ok(())
}

/// Verifies 4-device SR-IOV POSIX (`is_real_posix_kernel_driver() && !is_hardware_emulated_device()`)
/// execution of a multi-output `stablehlo.send` + `stablehlo.recv` program across 1, 2, and 4 devices.
///
/// # Errors
///
/// Returns [`LibTpuError`] if buffer creation, compilation, or execution fails.
#[test]
fn test_sriov_posix_four_device_host_io_and_multi_device_exec() -> LibTpuResult<()> {
    use crate::pjrt::{PjrtCoreBuffer, PjrtCoreClient};
    use crate::types::{ElementType, MemorySpaceId, Shape};
    use std::sync::Arc;

    let mut cfg = TpuInitConfig::default();
    cfg.apply_init_args("--tpu_generation=v6e --tpu_chips_per_host_bounds=2,2,1")?;
    let hal = Arc::new(LinuxDeviceHal::with_raw_fd(
        KernelDriverMode::Vfio,
        MockSriovPosixSyscalls,
        77,
        &cfg,
    ));
    let client = PjrtCoreClient::new(hal, crate::types::ProcessIndex(0))?;
    assert_eq!(client.devices.len(), 4);

    let host_ir = br"module @host_io {
  func.func @main(%arg0: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
    %tok0 = stablehlo.send %arg0 {channel_id = 7} : (tensor<4xf32>) -> tensor<4xf32>
    %rec = stablehlo.recv %tok0 {channel_id = 8} : (tensor<4xf32>) -> tensor<4xf32>
    func.return %arg0, %rec : tensor<4xf32>, tensor<4xf32>
  }
}";
    let loaded = client.compile_and_load("mlir", host_ir, &[])?;
    let sh = Shape::new(ElementType::F32, vec![4], None, None)?;
    let raw: Vec<u8> = [1.0_f32, 2.0, 3.0, 4.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let mut bufs = Vec::with_capacity(4);
    for d in 0..4_u32 {
        bufs.push(client.buffer_from_host(DeviceId(d), sh.clone(), &raw)?);
    }
    let Some(b0) = bufs.first() else {
        return Ok(());
    };
    let Some(b1) = bufs.get(1) else {
        return Ok(());
    };
    let Some(b2) = bufs.get(2) else {
        return Ok(());
    };
    let Some(b3) = bufs.get(3) else {
        return Ok(());
    };

    // 1. Single-device fast slots (`DeviceId(0)`)
    let o0 = loaded.execute_on_device_fast_slots(DeviceId(0), MemorySpaceId(0), &[b0], &[])?;
    assert_eq!(o0.len(), 2);
    drop(o0);

    // 2. Host-I/O callback path (`DeviceId(0)`)
    let hio = loaded.execute_on_device_with_host_io(
        DeviceId(0),
        MemorySpaceId(0),
        &[b0],
        |_ch, _bytes| Ok(()),
        |_ch| Ok(raw.clone()),
    )?;
    assert_eq!(hio.len(), 2);
    drop(hio);

    // 3. Two-device sequential single-slot execution (`DeviceId(0)` & `DeviceId(1)`)
    for (d, b) in [(DeviceId(0), b0), (DeviceId(1), b1)] {
        let outs = loaded.execute_on_device_fast_slots(
            d,
            MemorySpaceId(i32::try_from(d.0).unwrap_or(0) * 3),
            &[b],
            &[],
        )?;
        assert_eq!(
            outs.first()
                .map(PjrtCoreBuffer::to_host_bytes)
                .transpose()?,
            Some(raw.clone())
        );
    }

    // 4. Four-device SPMD execution (`DeviceId(0..4)`)
    let all_outs = loaded.execute_all_devices(MemorySpaceId(0), &[&[b0], &[b1], &[b2], &[b3]])?;
    assert_eq!(all_outs.len(), 4);
    client.hal.release_hardware_resources();
    Ok(())
}
