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
