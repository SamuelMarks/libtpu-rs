//! Unit tests for `DistributedCommunicator` and `CrossHostTransferRegistry`.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

use crate::config::TpuInitConfig;
use crate::pjrt::PjrtCoreClient;
use crate::types::Shape;

#[test]
#[allow(clippy::too_many_lines)]
fn test_numeric_element_reductions_all_types_and_ops() -> LibTpuResult<()> {
    assert!(numeric_element_byte_width(ElementType::Token).is_err());
    assert!(reduce_numeric_buffers(&[], ElementType::F32, CollectiveReductionOp::Sum).is_err());
    assert!(
        reduce_numeric_buffers(&[&[1, 2, 3]], ElementType::F32, CollectiveReductionOp::Sum)
            .is_err()
    );
    assert!(
        reduce_numeric_buffers(
            &[&[1, 2, 3, 4], &[1, 2, 3, 4, 5, 6, 7, 8]],
            ElementType::F32,
            CollectiveReductionOp::Sum
        )
        .is_err()
    );
    assert_eq!(
        reduce_numeric_buffers(&[&[7, 8]], ElementType::U8, CollectiveReductionOp::Sum)?,
        vec![7, 8]
    );
    assert_eq!(
        reduce_numeric_buffers(&[&[], &[]], ElementType::U8, CollectiveReductionOp::Sum)?,
        Vec::<u8>::new()
    );

    assert_eq!(
        reduce_numeric_buffers(
            &[&[0, 1, 1], &[0, 0, 1]],
            ElementType::Pred,
            CollectiveReductionOp::Sum
        )?,
        vec![0, 1, 1]
    );
    assert_eq!(
        reduce_numeric_buffers(
            &[&[0, 1, 1], &[0, 0, 1]],
            ElementType::Pred,
            CollectiveReductionOp::Product
        )?,
        vec![0, 0, 1]
    );

    for op in [
        CollectiveReductionOp::Sum,
        CollectiveReductionOp::Product,
        CollectiveReductionOp::Min,
        CollectiveReductionOp::Max,
    ] {
        let _ = reduce_numeric_buffers(&[&[2_u8, 10_u8], &[3_u8, 5_u8]], ElementType::S8, op)?;
        let _ = reduce_numeric_buffers(
            &[&(-10_i16).to_le_bytes(), &25_i16.to_le_bytes()],
            ElementType::S16,
            op,
        )?;
        let _ = reduce_numeric_buffers(
            &[&(-100_i32).to_le_bytes(), &40_i32.to_le_bytes()],
            ElementType::S32,
            op,
        )?;
        let _ = reduce_numeric_buffers(&[&[4_u8, 10_u8], &[9_u8, 2_u8]], ElementType::U8, op)?;
        let _ = reduce_numeric_buffers(
            &[&100_u16.to_le_bytes(), &50_u16.to_le_bytes()],
            ElementType::U16,
            op,
        )?;
        let _ = reduce_numeric_buffers(
            &[&1000_u32.to_le_bytes(), &500_u32.to_le_bytes()],
            ElementType::U32,
            op,
        )?;
        let _ = reduce_numeric_buffers(
            &[&1000_u64.to_le_bytes(), &2000_u64.to_le_bytes()],
            ElementType::U64,
            op,
        )?;
    }
    let big_a: i64 = (1_i64 << 60) + 3;
    let big_b: i64 = 4;
    let sum_s64 = reduce_numeric_buffers(
        &[&big_a.to_le_bytes(), &big_b.to_le_bytes()],
        ElementType::S64,
        CollectiveReductionOp::Sum,
    )?;
    assert_eq!(sum_s64, (big_a + big_b).to_le_bytes());
    let min_s64 = reduce_numeric_buffers(
        &[&big_a.to_le_bytes(), &big_b.to_le_bytes()],
        ElementType::S64,
        CollectiveReductionOp::Min,
    )?;
    assert_eq!(min_s64, big_b.to_le_bytes());
    let max_s64 = reduce_numeric_buffers(
        &[&big_b.to_le_bytes(), &big_a.to_le_bytes()],
        ElementType::S64,
        CollectiveReductionOp::Max,
    )?;
    assert_eq!(max_s64, big_a.to_le_bytes());
    let prod_s64 = reduce_numeric_buffers(
        &[&3_i64.to_le_bytes(), &(-5_i64).to_le_bytes()],
        ElementType::S64,
        CollectiveReductionOp::Product,
    )?;
    assert_eq!(prod_s64, (-15_i64).to_le_bytes());

    let f32_a: Vec<u8> = [1.5_f32, -2.0_f32]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let f32_b: Vec<u8> = [2.5_f32, 4.0_f32]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    for op in [
        CollectiveReductionOp::Sum,
        CollectiveReductionOp::Product,
        CollectiveReductionOp::Min,
        CollectiveReductionOp::Max,
    ] {
        let _ = reduce_numeric_buffers(&[&f32_a, &f32_b], ElementType::F32, op)?;
    }
    for dt in [
        ElementType::F16,
        ElementType::Bf16,
        ElementType::F64,
        ElementType::F8E5M2,
        ElementType::F8E4M3Fn,
        ElementType::F8E4M3B11Fnuz,
        ElementType::F8E5M2Fnuz,
        ElementType::F8E4M3Fnuz,
        ElementType::F8E8M0Fnu,
    ] {
        let b0 = dt.pack_from_f64_slice(&[2.0, 4.0]);
        let b1 = dt.pack_from_f64_slice(&[2.0, 1.0]);
        let summed = reduce_numeric_buffers(&[&b0, &b1], dt, CollectiveReductionOp::Sum)?;
        assert_eq!(summed.len(), b0.len());
    }
    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_collective_communicator_multi_rank_and_error_paths() -> LibTpuResult<()> {
    assert!(CollectiveCommunicator::new(CommunicatorId(1), Vec::new(), 0).is_err());
    assert!(CollectiveCommunicator::new(CommunicatorId(1), vec![DeviceId(0)], 1).is_err());
    assert!(CollectiveCommunicator::create_group(CommunicatorId(1), &[]).is_err());

    let c1 = CollectiveCommunicator::new(CommunicatorId(10), vec![DeviceId(0)], 0)?;
    assert!(c1.to_debug_string().contains("world_size=1"));
    assert!(c1.stage_rank_buffer(1, vec![1]).is_err());
    let id_bytes = 5.0_f32.to_le_bytes();
    assert_eq!(
        c1.all_reduce(
            &id_bytes,
            None,
            ElementType::F32,
            CollectiveReductionOp::Sum
        )?,
        id_bytes
    );
    assert_eq!(
        c1.reduce_scatter(&id_bytes, 4, ElementType::F32, CollectiveReductionOp::Sum)?,
        id_bytes
    );

    let group =
        CollectiveCommunicator::create_group(CommunicatorId(20), &[DeviceId(0), DeviceId(1)])?;
    let [g0, g1] = group.as_slice() else {
        return Err(LibTpuError::InvalidArgument {
            parameter: "group",
            reason: String::from("expected 2-rank group"),
        });
    };
    let two_peer = g0.all_reduce(
        &2.0_f32.to_le_bytes(),
        Some(&3.0_f32.to_le_bytes()),
        ElementType::F32,
        CollectiveReductionOp::Sum,
    )?;
    assert_eq!(two_peer, 5.0_f32.to_le_bytes());

    let r0: Vec<u8> = [10.0_f32, 20.0_f32]
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    let r1: Vec<u8> = [3.0_f32, 7.0_f32]
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    g0.stage_rank_buffer(0, r0.clone())?;
    g1.stage_rank_buffer(1, r1.clone())?;

    let ar0 = g0.all_reduce(&r0, None, ElementType::F32, CollectiveReductionOp::Sum)?;
    let expected_ar: Vec<u8> = [13.0_f32, 27.0_f32]
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    assert_eq!(ar0, expected_ar);
    assert_eq!(
        CollectiveCommunicator::all_reduce_group(
            &[&r0, &r1],
            ElementType::F32,
            CollectiveReductionOp::Sum
        )?,
        expected_ar
    );

    assert!(
        g0.reduce_scatter(
            &[1, 2, 3, 4],
            2,
            ElementType::F32,
            CollectiveReductionOp::Sum
        )
        .is_err()
    );
    assert!(
        g0.reduce_scatter(&r0, 8, ElementType::F32, CollectiveReductionOp::Sum)
            .is_err()
    );
    assert_eq!(
        g0.reduce_scatter(&r0, 4, ElementType::F32, CollectiveReductionOp::Sum)?,
        13.0_f32.to_le_bytes()
    );
    assert_eq!(
        g1.reduce_scatter(&r1, 4, ElementType::F32, CollectiveReductionOp::Sum)?,
        27.0_f32.to_le_bytes()
    );
    assert!(
        CollectiveCommunicator::reduce_scatter_group(
            &[],
            ElementType::F32,
            CollectiveReductionOp::Sum
        )
        .is_err()
    );
    assert!(
        CollectiveCommunicator::reduce_scatter_group(
            &[&[1, 2, 3, 4], &[1, 2, 3, 4]],
            ElementType::F32,
            CollectiveReductionOp::Sum
        )
        .is_err()
    );
    let rs_grp = CollectiveCommunicator::reduce_scatter_group(
        &[&r0, &r1],
        ElementType::F32,
        CollectiveReductionOp::Sum,
    )?;
    assert_eq!(
        rs_grp,
        vec![
            13.0_f32.to_le_bytes().to_vec(),
            27.0_f32.to_le_bytes().to_vec()
        ]
    );

    assert!(g0.all_gather(&r0, 4).is_err());
    let ag = g0.all_gather(&r0, 16)?;
    assert_eq!(ag.get(..8), Some(r0.as_slice()));
    assert_eq!(ag.get(8..), Some(r1.as_slice()));
    assert!(CollectiveCommunicator::all_gather_group(&[]).is_err());
    assert!(CollectiveCommunicator::all_gather_group(&[&[1, 2], &[1]]).is_err());

    assert!(g0.all_to_all(&[1, 2, 3], 3).is_err());
    assert!(g0.all_to_all(&r0, 4).is_err());
    let a2a_0 = g0.all_to_all(&r0, 8)?;
    let a2a_1 = g1.all_to_all(&r1, 8)?;
    assert_eq!(a2a_0.get(..4), Some(&10.0_f32.to_le_bytes()[..]));
    assert_eq!(a2a_0.get(4..), Some(&3.0_f32.to_le_bytes()[..]));
    assert_eq!(a2a_1.get(..4), Some(&20.0_f32.to_le_bytes()[..]));
    assert_eq!(a2a_1.get(4..), Some(&7.0_f32.to_le_bytes()[..]));
    assert!(CollectiveCommunicator::all_to_all_group(&[]).is_err());
    assert!(CollectiveCommunicator::all_to_all_group(&[&[1], &[1]]).is_err());
    assert!(CollectiveCommunicator::all_to_all_group(&[&[1, 2], &[1, 2, 3, 4]]).is_err());

    assert!(g0.collective_permute(&r0, 4, &[(0, 1)]).is_err());
    assert!(g0.collective_permute(&r0, 8, &[(0, 9)]).is_err());
    assert!(g0.collective_permute(&r0, 8, &[(9, 0)]).is_err());
    let cp_0 = g0.collective_permute(&r0, 8, &[(0, 1)])?;
    let cp_1 = g1.collective_permute(&r1, 8, &[(0, 1)])?;
    assert_eq!(cp_0, vec![0_u8; 8]);
    assert_eq!(cp_1, r0);
    assert!(CollectiveCommunicator::collective_permute_group(&[], &[]).is_err());
    assert!(CollectiveCommunicator::collective_permute_group(&[&[1, 2], &[1]], &[(0, 1)]).is_err());

    g0.clear_staged_buffers();
    assert!(
        g0.reduce_scatter(&[], 0, ElementType::F32, CollectiveReductionOp::Sum)
            .is_err()
    );
    assert_eq!(
        g0.reduce_scatter(&r0, 4, ElementType::F32, CollectiveReductionOp::Sum)?,
        10.0_f32.to_le_bytes()
    );
    assert!(
        CollectiveCommunicator::reduce_scatter_group(
            &[&[], &[]],
            ElementType::F32,
            CollectiveReductionOp::Sum
        )
        .is_err()
    );
    assert!(g0.all_gather(&[], 0).is_err());
    assert!(g0.all_to_all(&[], 0).is_err());
    assert!(CollectiveCommunicator::all_to_all_group(&[&[], &[]]).is_err());
    let unstaged_ag = g0.all_gather(&[1, 2], 4)?;
    assert_eq!(unstaged_ag, vec![1, 2, 1, 2]);

    // Phase 4 §7.2: `rabenseifner_all_reduce_group` across 4-rank power-of-two, non-power-of-two,
    // single-rank, and invalid error branches
    assert!(
        CollectiveCommunicator::rabenseifner_all_reduce_group(
            &[],
            ElementType::F32,
            CollectiveReductionOp::Sum
        )
        .is_err()
    );
    assert!(
        CollectiveCommunicator::rabenseifner_all_reduce_group(
            &[&[1, 2, 3]],
            ElementType::F32,
            CollectiveReductionOp::Sum
        )
        .is_err()
    );
    assert!(
        CollectiveCommunicator::rabenseifner_all_reduce_group(
            &[&[0_u8; 8], &[0_u8; 4]],
            ElementType::F32,
            CollectiveReductionOp::Sum
        )
        .is_err()
    );
    let (_, non_pow2_steps) = CollectiveCommunicator::rabenseifner_all_reduce_group(
        &[&r0, &r1, &r0],
        ElementType::F32,
        CollectiveReductionOp::Sum,
    )?;
    assert_eq!(non_pow2_steps, 0);
    let (_, single_rank_steps) = CollectiveCommunicator::rabenseifner_all_reduce_group(
        &[&r0],
        ElementType::F32,
        CollectiveReductionOp::Sum,
    )?;
    assert_eq!(single_rank_steps, 0);
    let (_, unaligned_elem_steps) = CollectiveCommunicator::rabenseifner_all_reduce_group(
        &[&[0_u8; 12], &[0_u8; 12]],
        ElementType::F32,
        CollectiveReductionOp::Sum,
    )?;
    assert_eq!(unaligned_elem_steps, 0);

    let mut four_ranks: Vec<Vec<u8>> = Vec::with_capacity(4);
    for rk in 0..4_u16 {
        let mut v = Vec::with_capacity(16);
        for c in 0..4_u16 {
            v.extend_from_slice(&f32::from((rk + 1) * 10 + c).to_le_bytes());
        }
        four_ranks.push(v);
    }
    let four_refs: Vec<&[u8]> = four_ranks.iter().map(Vec::as_slice).collect();
    let (rab_out, rab_phases) = CollectiveCommunicator::rabenseifner_all_reduce_group(
        &four_refs,
        ElementType::F32,
        CollectiveReductionOp::Sum,
    )?;
    assert_eq!(rab_phases, 4); // 2 halving + 2 doubling steps for N = 4
    let tree_ref =
        reduce_numeric_buffers(&four_refs, ElementType::F32, CollectiveReductionOp::Sum)?;
    for rank_res in &rab_out {
        assert_eq!(rank_res, &tree_ref);
    }
    Ok(())
}

#[test]
fn test_cross_host_transfer_registry_send_first_and_recv_first() -> LibTpuResult<()> {
    let client = PjrtCoreClient::from_config(&TpuInitConfig::default());
    let shape = Shape::new(ElementType::U8, vec![4], None, None)?;
    let src_a = client.buffer_from_host(DeviceId(0), shape.clone(), &[11, 22, 33, 44])?;
    let dst_a = client.buffer_from_host(DeviceId(1), shape.clone(), &[0, 0, 0, 0])?;
    let dst_b = client.buffer_from_host(DeviceId(1), shape.clone(), &[0, 0, 0, 0])?;
    let extra = client.buffer_from_host(DeviceId(0), shape, &[9, 9, 9, 9])?;

    let reg = CrossHostTransferRegistry::default();
    assert_ne!(format!("{reg:?}"), "");
    assert!(reg.send_buffers(1, &[], None).is_err());
    assert!(reg.receive_buffers(1, &[], None).is_err());

    let mut send_descs = Vec::new();
    let mut recv_descs = Vec::new();
    let mut s_cb = |idx: usize, d: &[u8]| send_descs.push((idx, d.to_vec()));
    let mut r_cb = |idx: usize, d: &[u8]| recv_descs.push((idx, d.to_vec()));
    let s_evs = reg.send_buffers(101, &[&src_a], Some(&mut s_cb))?;
    assert!(s_evs.first().is_some_and(|e| e.is_ready()));
    assert_eq!(send_descs.len(), 1);
    let r_evs = reg.receive_buffers(101, &[&dst_a], Some(&mut r_cb))?;
    assert!(r_evs.first().is_some_and(|e| e.is_ready()));
    assert_eq!(recv_descs.len(), 1);
    assert_eq!(dst_a.to_host_bytes()?, vec![11, 22, 33, 44]);

    let _ = reg.send_buffers(102, &[&src_a, &extra], None)?;
    assert!(reg.receive_buffers(102, &[&dst_a], None).is_err());

    let pending_evs = reg.receive_buffers(202, &[&dst_b], None)?;
    let p0 = pending_evs
        .first()
        .ok_or_else(|| LibTpuError::InvalidArgument {
            parameter: "pending_evs",
            reason: String::from("missing pending event"),
        })?;
    assert!(!p0.is_ready());
    let _ = reg.send_buffers(202, &[&src_a], None)?;
    assert!(p0.is_ready());
    p0.await_ready()?;
    assert_eq!(dst_b.to_host_bytes()?, vec![11, 22, 33, 44]);

    let mismatch_evs = reg.receive_buffers(203, &[&dst_b], None)?;
    let m0 = mismatch_evs
        .first()
        .ok_or_else(|| LibTpuError::InvalidArgument {
            parameter: "mismatch_evs",
            reason: String::from("missing mismatch event"),
        })?;
    assert!(reg.send_buffers(203, &[&src_a, &extra], None).is_err());
    assert!(m0.is_ready());
    assert!(m0.await_ready().is_err());

    let _ = reg.send_buffers(303, &[&src_a], None)?;
    let _ = reg.send_buffers(303, &[&extra], None)?;
    let _ = reg.receive_buffers(303, &[&dst_a], None)?;
    let _ = reg.receive_buffers(303, &[&dst_b], None)?;
    assert_eq!(dst_b.to_host_bytes()?, vec![9, 9, 9, 9]);

    let q1 = reg.receive_buffers(404, &[&dst_a], None)?;
    let q2 = reg.receive_buffers(404, &[&dst_b], None)?;
    let _ = reg.send_buffers(404, &[&src_a], None)?;
    assert!(q1.first().is_some_and(|e| e.is_ready()));
    assert!(q2.first().is_some_and(|e| !e.is_ready()));
    let _ = reg.send_buffers(404, &[&extra], None)?;
    assert!(q2.first().is_some_and(|e| e.is_ready()));

    extra.delete()?;
    assert!(reg.receive_buffers(505, &[&extra], None).is_err());
    assert_ne!(format!("{:?}", global_cross_host_transfer_registry()), "");
    Ok(())
}
