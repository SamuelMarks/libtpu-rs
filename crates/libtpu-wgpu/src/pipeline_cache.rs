//! `Blake3`-Keyed `WGSL` Compute Pipeline Cache (`pipeline_cache.rs`).
//!
//! Caches compiled [`WgpuCompiledPipelineId`] handles by `(WgslPipelineDigest64, WgpuAdapterFeatureMask)`
//! with hit/miss telemetry reflected in [`libtpu_proto::WebGpuAdapterTelemetryProto`].

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};

use libtpu_proto::WgslComputeStageProto;
use libtpu_types::{LibTpuResult, WgpuAdapterFeatureMask, WgslPipelineDigest64};
use parking_lot::Mutex;

use crate::runtime_port::{WgpuCompiledPipelineId, WgpuRuntimePort};

/// Snapshot of [`WgslPipelineCache`] lookup counters (`WgslPipelineCacheStats`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct WgslPipelineCacheStats {
    /// Number of unique compiled pipelines currently resident in the cache.
    pub resident_pipelines: u64,
    /// Cumulative cache hits avoiding `wgpu::Device::create_compute_pipeline` recompilation.
    pub cache_hits: u64,
    /// Cumulative cache misses triggering `WGSL` compilation.
    pub cache_misses: u64,
}

/// Thread-safe `Blake3`-keyed `WGSL` compute pipeline cache (`WgslPipelineCache`).
#[derive(Debug, Default)]
pub struct WgslPipelineCache {
    /// Map from `(pipeline_blake3_tag64, adapter_feature_bits)` to [`WgpuCompiledPipelineId`].
    entries: Mutex<BTreeMap<(u64, u32), WgpuCompiledPipelineId>>,
    /// Cumulative cache hit counter.
    hits: AtomicU64,
    /// Cumulative cache miss counter.
    misses: AtomicU64,
}

impl WgslPipelineCache {
    /// Creates an empty [`WgslPipelineCache`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Looks up or compiles a [`WgpuCompiledPipelineId`] for `stage` on `port`.
    ///
    /// # Arguments
    ///
    /// * `port` - Active [`WgpuRuntimePort`] compiling misses.
    /// * `stage` - Lowered [`WgslComputeStageProto`] carrying `pipeline_blake3_tag64`.
    ///
    /// # Errors
    ///
    /// Returns [`libtpu_types::LibTpuError`] if `port.compile_compute_pipeline(stage)` fails on a cache miss.
    pub fn get_or_compile(
        &self,
        port: &dyn WgpuRuntimePort,
        stage: &WgslComputeStageProto,
    ) -> LibTpuResult<WgpuCompiledPipelineId> {
        let feat: WgpuAdapterFeatureMask = port.adapter_features();
        let digest = WgslPipelineDigest64(stage.pipeline_blake3_tag64);
        let key = (digest.0, feat.bits());
        if let Some(&cached_id) = self.entries.lock().get(&key) {
            self.hits.fetch_add(1, Ordering::Relaxed);
            return Ok(cached_id);
        }
        let compiled_id = port.compile_compute_pipeline(stage)?;
        self.misses.fetch_add(1, Ordering::Relaxed);
        self.entries.lock().insert(key, compiled_id);
        Ok(compiled_id)
    }

    /// Returns the number of cached pipelines currently resident.
    #[must_use]
    pub fn len(&self) -> u64 {
        u64::try_from(self.entries.lock().len()).unwrap_or(0)
    }

    /// Returns `true` when zero pipelines are cached.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.lock().is_empty()
    }

    /// Clears all cached pipeline handles while preserving lifetime hit/miss telemetry counters.
    pub fn clear(&self) {
        self.entries.lock().clear();
    }

    /// Returns a consistent [`WgslPipelineCacheStats`] snapshot.
    #[must_use]
    pub fn stats(&self) -> WgslPipelineCacheStats {
        WgslPipelineCacheStats {
            resident_pipelines: self.len(),
            cache_hits: self.hits.load(Ordering::Relaxed),
            cache_misses: self.misses.load(Ordering::Relaxed),
        }
    }
}
