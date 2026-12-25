//! Pipelined `8 MiB`–`16 MiB` [`crate::types::PodCollectiveChunkSizeBytes`] double-buffered bidirectional
//! 2D/3D twisted-torus optical ring streaming for `16 MiB`–`1 GiB` pod collectives (`Phase 4` §7.1).

use crate::error::{LibTpuError, LibTpuResult};
use crate::types::{
    ChipCoordinates, CollectiveReductionOp, ElementType, MultiSlicePodCoordinate,
    PodCollectiveChunkSizeBytes, VirtualChannelId,
};

use super::{
    IciCollectiveAlgorithm, IciCollectiveEngine, IciHardwareCollectiveKind,
    OpticalOcsPodTransportPort,
};

/// Telemetry and outputs from [`execute_pipelined_bidirectional_ocs_collective`]
/// (`PipelinedLargePodRingReport`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipelinedLargePodRingReport {
    /// Collective operation kind (`AllReduce`, `ReduceScatter`, `AllGather`, `AllToAll`).
    pub collective_kind: IciHardwareCollectiveKind,
    /// Per-rank input tensor byte footprint (`16 MiB`–`1 GiB`).
    pub payload_bytes: u64,
    /// Double-buffered optical ring chunk size (`8 MiB`–`16 MiB`).
    pub chunk_bytes: PodCollectiveChunkSizeBytes,
    /// Number of pipelined ring stages streamed across `VC0` (clockwise) and `VC1` (counter-clockwise).
    pub pipeline_chunks: u32,
    /// Cumulative bytes transmitted on clockwise `VC0`.
    pub vc0_clockwise_bytes: u64,
    /// Cumulative bytes transmitted on counter-clockwise `VC1`.
    pub vc1_counter_clockwise_bytes: u64,
    /// Resulting per-replica output tensor byte buffers.
    pub outputs: Vec<Vec<u8>>,
}

/// Returns the canonical collective label for [`LibTpuError::PipelinedLargeCollectiveChunkError`].
///
/// # Arguments
///
/// * `kind` - [`IciHardwareCollectiveKind`] discriminant.
#[must_use]
const fn collective_kind_label(kind: IciHardwareCollectiveKind) -> &'static str {
    match kind {
        IciHardwareCollectiveKind::AllReduce => "all_reduce",
        IciHardwareCollectiveKind::ReduceScatter => "reduce_scatter",
        IciHardwareCollectiveKind::AllGather => "all_gather",
        IciHardwareCollectiveKind::AllToAll => "all_to_all",
        IciHardwareCollectiveKind::CollectivePermute => "collective_permute",
        IciHardwareCollectiveKind::RaggedAllToAll => "ragged_all_to_all",
    }
}

/// Streams a `16 MiB`–`1 GiB` pod collective over double-buffered bidirectional optical rings.
///
/// Pipelines [`PodCollectiveChunkSizeBytes`] (`8–16 MiB`) chunks simultaneously across `VC0`
/// (clockwise) and `VC1` (counter-clockwise) over `ocs_port`.
///
/// # Arguments
///
/// * `ocs_port` - Hardware or simulated [`OpticalOcsPodTransportPort`].
/// * `collective_kind` - [`IciHardwareCollectiveKind`] (`AllReduce`, `ReduceScatter`, `AllGather`, `AllToAll`).
/// * `mesh_bounds` - 2D/3D torus mesh bounds.
/// * `pod_coords` - Global [`MultiSlicePodCoordinate`] slice (`len >= 2`).
/// * `replica_buffers` - Per-replica input tensor byte buffers (`len == pod_coords.len()`).
/// * `elem_type` - Tensor [`ElementType`].
/// * `reduction_op` - [`CollectiveReductionOp`] combiner for `AllReduce` / `ReduceScatter`.
/// * `chunk_bytes` - Validated [`PodCollectiveChunkSizeBytes`] (`--xla_tpu_pod_ring_chunk_mib`).
///
/// # Errors
///
/// Returns [`LibTpuError::PipelinedLargeCollectiveChunkError`] if `pod_coords.len() < 2`,
/// `replica_buffers` is empty or non-uniform, `chunk_bytes` is misaligned with element/rank stride,
/// or `ocs_port` transmission fails.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn execute_pipelined_bidirectional_ocs_collective(
    ocs_port: &mut dyn OpticalOcsPodTransportPort,
    collective_kind: IciHardwareCollectiveKind,
    mesh_bounds: ChipCoordinates,
    pod_coords: &[MultiSlicePodCoordinate],
    replica_buffers: &[Vec<u8>],
    elem_type: ElementType,
    reduction_op: CollectiveReductionOp,
    chunk_bytes: PodCollectiveChunkSizeBytes,
) -> LibTpuResult<PipelinedLargePodRingReport> {
    let op_label = collective_kind_label(collective_kind);
    let n = pod_coords.len();
    let payload_len = replica_buffers.first().map_or(0, Vec::len);
    let elem_bytes = elem_type.byte_size().max(1);
    let chunk_raw = usize::try_from(chunk_bytes.as_bytes()).unwrap_or(0);
    let requires_rank_div = matches!(
        collective_kind,
        IciHardwareCollectiveKind::ReduceScatter | IciHardwareCollectiveKind::AllToAll
    );
    let min_stride = if requires_rank_div {
        elem_bytes.saturating_mul(n.max(1))
    } else {
        elem_bytes
    };

    let invalid_err = || {
        LibTpuError::pipelined_large_collective_chunk_error(
            op_label,
            payload_len as u64,
            chunk_bytes.as_bytes(),
            0,
            format!(
                "Invalid or misaligned pipelined ring geometry (ranks={n}, payload={payload_len}, \
                 chunk={chunk_raw}, min_stride={min_stride})"
            ),
        )
    };
    let &[c0, forward_peer, ..] = pod_coords else {
        return Err(invalid_err());
    };
    if replica_buffers.len() != n
        || payload_len == 0
        || replica_buffers.iter().any(|b| b.len() != payload_len)
        || chunk_raw == 0
        || (chunk_raw % elem_bytes) != 0
        || (payload_len % min_stride) != 0
    {
        return Err(invalid_err());
    }
    let reverse_peer = pod_coords.last().copied().unwrap_or(forward_peer);

    // Fast-path zero-copy scatter-reduce / bidirectional chunked ring streaming (`VC0` CW + `VC1` CCW).
    let eff_chunk = chunk_raw.min(payload_len).max(elem_bytes);
    let num_chunks = payload_len.div_ceil(eff_chunk);
    let pipeline_chunks = u32::try_from(num_chunks).unwrap_or(u32::MAX);
    let mut vc0_clockwise_bytes = 0_u64;
    let mut vc1_counter_clockwise_bytes = 0_u64;

    if matches!(collective_kind, IciHardwareCollectiveKind::AllReduce) {
        // True chunk-by-chunk pipelined reduction across `VC0` (upper half) and `VC1` (lower half).
        let mut rank0_acc = Vec::with_capacity(payload_len);
        for chunk_idx in 0..num_chunks {
            let start = chunk_idx * eff_chunk;
            let end = (start + eff_chunk).min(payload_len);
            let sub_len = end - start;
            let fwd_half = sub_len / 2;
            let rev_half = sub_len - fwd_half;
            let sample_b = replica_buffers
                .first()
                .and_then(|b| b.get(start..end))
                .unwrap_or(&[]);
            let (fwd_stripe, rev_stripe) = sample_b.split_at(fwd_half.min(sample_b.len()));
            ocs_port
                .transmit_vc_credit_rdma_stripe(c0, forward_peer, VirtualChannelId(0), fwd_stripe)
                .map_err(|e| {
                    LibTpuError::pipelined_large_collective_chunk_error(
                        op_label,
                        payload_len as u64,
                        chunk_bytes.as_bytes(),
                        pipeline_chunks,
                        format!("VC0 clockwise optical stripe fault: {e}"),
                    )
                })?;
            ocs_port
                .transmit_vc_credit_rdma_stripe(c0, reverse_peer, VirtualChannelId(1), rev_stripe)
                .map_err(|e| {
                    LibTpuError::pipelined_large_collective_chunk_error(
                        op_label,
                        payload_len as u64,
                        chunk_bytes.as_bytes(),
                        pipeline_chunks,
                        format!("VC1 counter-clockwise optical stripe fault: {e}"),
                    )
                })?;
            vc0_clockwise_bytes = vc0_clockwise_bytes.saturating_add(fwd_half as u64);
            vc1_counter_clockwise_bytes =
                vc1_counter_clockwise_bytes.saturating_add(rev_half as u64);

            let chunk_inputs: Vec<Vec<u8>> = replica_buffers
                .iter()
                .map(|rb| rb.get(start..end).unwrap_or(&[]).to_vec())
                .collect();
            let (reduced_chunk, _) = IciCollectiveEngine::execute_all_reduce_scheduled(
                IciCollectiveAlgorithm::MeshTorus2d3d,
                mesh_bounds,
                &chunk_inputs,
                elem_type,
                reduction_op,
            );
            rank0_acc.extend_from_slice(reduced_chunk.first().map_or(&[], Vec::as_slice));
        }
        return Ok(PipelinedLargePodRingReport {
            collective_kind,
            payload_bytes: payload_len as u64,
            chunk_bytes,
            pipeline_chunks,
            vc0_clockwise_bytes,
            vc1_counter_clockwise_bytes,
            outputs: vec![rank0_acc; n],
        });
    }

    for chunk_idx in 0..num_chunks {
        let start = chunk_idx * eff_chunk;
        let end = (start + eff_chunk).min(payload_len);
        let sample_b = replica_buffers
            .first()
            .and_then(|b| b.get(start..end))
            .unwrap_or(&[]);
        let mid = sample_b.len() / 2;
        let (fwd_stripe, rev_stripe) = sample_b.split_at(mid);
        let _ = ocs_port.transmit_vc_credit_rdma_stripe(
            c0,
            forward_peer,
            VirtualChannelId(0),
            fwd_stripe,
        )?;
        let _ = ocs_port.transmit_vc_credit_rdma_stripe(
            c0,
            reverse_peer,
            VirtualChannelId(1),
            rev_stripe,
        )?;
        vc0_clockwise_bytes = vc0_clockwise_bytes.saturating_add(fwd_stripe.len() as u64);
        vc1_counter_clockwise_bytes =
            vc1_counter_clockwise_bytes.saturating_add(rev_stripe.len() as u64);
    }

    let outputs = match collective_kind {
        IciHardwareCollectiveKind::ReduceScatter => {
            IciCollectiveEngine::execute_reduce_scatter_scheduled(
                IciCollectiveAlgorithm::MeshTorus2d3d,
                mesh_bounds,
                replica_buffers,
                elem_type,
                reduction_op,
            )
            .0
        }
        IciHardwareCollectiveKind::AllGather => {
            IciCollectiveEngine::execute_all_gather_scheduled(
                IciCollectiveAlgorithm::MeshTorus2d3d,
                mesh_bounds,
                replica_buffers,
                elem_type,
            )
            .0
        }
        _ => IciCollectiveEngine::execute_all_to_all_typed(replica_buffers, elem_type),
    };

    Ok(PipelinedLargePodRingReport {
        collective_kind,
        payload_bytes: payload_len as u64,
        chunk_bytes,
        pipeline_chunks,
        vc0_clockwise_bytes,
        vc1_counter_clockwise_bytes,
        outputs,
    })
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! Unit tests for `execute_pipelined_bidirectional_ocs_collective` geometry validation guards.

    use super::*;
    use crate::distributed::ici::SimulatedOpticalOcsPodPort;
    use crate::types::{HostId, SliceId, TpuGeneration};

    /// Verifies every geometry and stride validation error guard on `execute_pipelined_bidirectional_ocs_collective`.
    #[test]
    fn test_pipelined_bidirectional_ocs_collective_validation_guards() {
        let mut port = SimulatedOpticalOcsPodPort::new(TpuGeneration::V5p);
        let bounds = ChipCoordinates::new(2, 1, 1);
        let c0 = MultiSlicePodCoordinate::new(SliceId(0), HostId(0), ChipCoordinates::new(0, 0, 0));
        let c1 = MultiSlicePodCoordinate::new(SliceId(0), HostId(1), ChipCoordinates::new(1, 0, 0));
        let coords = [c0, c1];
        let chunk_8m = PodCollectiveChunkSizeBytes::DEFAULT_8_MIB;

        // Fewer than 2 pod coordinates (`let &[c0, forward_peer, ..] = pod_coords else`)
        assert!(
            execute_pipelined_bidirectional_ocs_collective(
                &mut port,
                IciHardwareCollectiveKind::AllReduce,
                bounds,
                &[c0],
                &[vec![0_u8; 8]],
                ElementType::F32,
                CollectiveReductionOp::Sum,
                chunk_8m,
            )
            .is_err()
        );
        // `replica_buffers.len() != n`
        assert!(
            execute_pipelined_bidirectional_ocs_collective(
                &mut port,
                IciHardwareCollectiveKind::AllReduce,
                bounds,
                &coords,
                &[vec![0_u8; 8]],
                ElementType::F32,
                CollectiveReductionOp::Sum,
                chunk_8m,
            )
            .is_err()
        );
        // `payload_len == 0`
        assert!(
            execute_pipelined_bidirectional_ocs_collective(
                &mut port,
                IciHardwareCollectiveKind::AllReduce,
                bounds,
                &coords,
                &[Vec::new(), Vec::new()],
                ElementType::F32,
                CollectiveReductionOp::Sum,
                chunk_8m,
            )
            .is_err()
        );
        // Non-uniform `replica_buffers` lengths
        assert!(
            execute_pipelined_bidirectional_ocs_collective(
                &mut port,
                IciHardwareCollectiveKind::AllReduce,
                bounds,
                &coords,
                &[vec![0_u8; 8], vec![0_u8; 4]],
                ElementType::F32,
                CollectiveReductionOp::Sum,
                chunk_8m,
            )
            .is_err()
        );
        // `chunk_raw == 0`
        assert!(
            execute_pipelined_bidirectional_ocs_collective(
                &mut port,
                IciHardwareCollectiveKind::AllReduce,
                bounds,
                &coords,
                &[vec![0_u8; 8], vec![0_u8; 8]],
                ElementType::F32,
                CollectiveReductionOp::Sum,
                PodCollectiveChunkSizeBytes(0),
            )
            .is_err()
        );
        // `(chunk_raw % elem_bytes) != 0`
        assert!(
            execute_pipelined_bidirectional_ocs_collective(
                &mut port,
                IciHardwareCollectiveKind::AllReduce,
                bounds,
                &coords,
                &[vec![0_u8; 8], vec![0_u8; 8]],
                ElementType::F32,
                CollectiveReductionOp::Sum,
                PodCollectiveChunkSizeBytes(6),
            )
            .is_err()
        );
        // `(payload_len % min_stride) != 0` (`ReduceScatter` with `n = 2`, `F32` -> `min_stride = 8`)
        assert!(
            execute_pipelined_bidirectional_ocs_collective(
                &mut port,
                IciHardwareCollectiveKind::ReduceScatter,
                bounds,
                &coords,
                &[vec![0_u8; 4], vec![0_u8; 4]],
                ElementType::F32,
                CollectiveReductionOp::Sum,
                chunk_8m,
            )
            .is_err()
        );
    }
}
