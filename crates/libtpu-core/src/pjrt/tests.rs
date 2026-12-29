//! Unit tests for the PJRT core state engine, SPMD collectives, and slab pools.

#![allow(clippy::too_many_lines, unused_imports)]

#[allow(clippy::wildcard_imports)]
use super::*;
/// Mock [`TpuHal`] returning [`LibTpuError::DeviceNotFound`] on every operation.
#[derive(Debug)]
pub(super) struct FailingTopologyHal;

impl TpuHal for FailingTopologyHal {
    fn discover_topology(&self) -> LibTpuResult<TopologySpec> {
        Err(LibTpuError::DeviceNotFound { device_id: 0 })
    }
    fn allocate_device_memory(
        &self,
        d: DeviceId,
        _k: MemoryKind,
        _s: ByteSize,
    ) -> LibTpuResult<DeviceAddress> {
        Err(LibTpuError::DeviceNotFound { device_id: d.0 })
    }
    fn deallocate_device_memory(&self, d: DeviceId, _a: DeviceAddress) -> LibTpuResult<()> {
        Err(LibTpuError::DeviceNotFound { device_id: d.0 })
    }
    fn write_device_memory(&self, d: DeviceId, _a: DeviceAddress, _b: &[u8]) -> LibTpuResult<()> {
        Err(LibTpuError::DeviceNotFound { device_id: d.0 })
    }
    fn read_device_memory(
        &self,
        d: DeviceId,
        _a: DeviceAddress,
        _o: &mut [u8],
    ) -> LibTpuResult<()> {
        Err(LibTpuError::DeviceNotFound { device_id: d.0 })
    }
    fn copy_device_to_device(
        &self,
        d: DeviceId,
        _sa: DeviceAddress,
        _dd: DeviceId,
        _da: DeviceAddress,
        _s: ByteSize,
    ) -> LibTpuResult<()> {
        Err(LibTpuError::DeviceNotFound { device_id: d.0 })
    }
    fn execute_program(
        &self,
        d: DeviceId,
        _p: &CompiledProgram,
        _i: &[DeviceAddress],
        _o: &[DeviceAddress],
    ) -> LibTpuResult<()> {
        Err(LibTpuError::DeviceNotFound { device_id: d.0 })
    }
    fn memory_stats(&self, d: DeviceId) -> LibTpuResult<DeviceMemoryStats> {
        Err(LibTpuError::DeviceNotFound { device_id: d.0 })
    }
    fn clear_memory_stats(&self, d: DeviceId) -> LibTpuResult<()> {
        Err(LibTpuError::DeviceNotFound { device_id: d.0 })
    }
    fn poison_device(&self, d: DeviceId, _r: String) -> LibTpuResult<()> {
        Err(LibTpuError::DeviceNotFound { device_id: d.0 })
    }
}

/// Unit tests for PJRT events, streams, client compilation, execution, and DMA.
///
mod client_buffer_compile_tests;
/// Unit tests for fused DMA-ring collectives, large meshes, and Safetensors P2P errors.
///
mod fused_dma_ring_part1_tests;
/// Unit tests for deferred small H2D staging, Orbax OCDBT P2P, and FTZ collectives.
///
mod fused_dma_ring_part2_tests;
/// Unit tests for pure small-output lineage memoization and topology failure paths.
///
mod pure_lineage_cache_tests;
/// Unit tests for `AlignedTensorSlabPool`, zero-copy aliases, and ephemeral HBM pools.
///
mod slab_pool_alias_ephemeral_tests;
/// Exhaustive unit tests for SPMD parameter shard stitching and output extraction.
///
mod spmd_shard_stitching_tests;

#[test]
fn test_buffer_from_host_strided_gather_proto_positive_negative_and_error() -> LibTpuResult<()> {
    let client = PjrtCoreClient::from_simulated(&TpuInitConfig::default());
    let shape = Shape::new(ElementType::F32, vec![2, 2], None, None)?;
    // Host allocation `[10.0, 20.0, 30.0, 40.0]`: gather rows in reverse (`offset = 8`, `strides = [-8, 4]`)
    let host_bytes: Vec<u8> = [10.0_f32, 20.0, 30.0, 40.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let gather_ok = crate::proto::StridedGatherProto {
        element_size: 4,
        counts: vec![2, 2],
        src_byte_offset: 8,
        src_byte_size: 16,
        src_byte_strides: vec![-8, 4],
    };
    let buf = client.buffer_from_host_strided_gather(
        DeviceId(0),
        shape.clone(),
        &host_bytes,
        &gather_ok,
    )?;
    let out = buf.to_host_bytes()?;
    let expected: Vec<u8> = [30.0_f32, 40.0, 10.0, 20.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    assert_eq!(out, expected);

    // Out-of-bounds negative gather (`src_byte_offset = 4`, `strides = [-8, 4]`) must fail with `StridedGatherPlanInvalid`
    let gather_bad = crate::proto::StridedGatherProto {
        element_size: 4,
        counts: vec![2, 2],
        src_byte_offset: 4,
        src_byte_size: 16,
        src_byte_strides: vec![-8, 4],
    };
    assert!(matches!(
        client.buffer_from_host_strided_gather(DeviceId(0), shape, &host_bytes, &gather_bad),
        Err(LibTpuError::StridedGatherPlanInvalid(_))
    ));
    Ok(())
}
