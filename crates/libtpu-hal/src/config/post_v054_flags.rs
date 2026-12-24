//! Validation and typed accessors for post-`v0.0.54` `TpuInitConfig` runtime flags
//! (`--xla_tpu_hib_lease_socket`, `--xla_tpu_sparse_sg_dma_batch`, `--xla_tpu_pod_ring_chunk_mib`,
//! and `--xla_tpu_zero_copy_donated_host`).

use libtpu_types::error::{LibTpuError, LibTpuResult};
use libtpu_types::types::{
    DonatedHostAliasPolicy, PodCollectiveChunkSizeBytes, SparseCoreSgDmaBatchCap,
};

use super::TpuInitConfig;

/// Validates post-`v0.0.54` CLI / `LIBTPU_INIT_ARGS` flags on [`TpuInitConfig`].
///
/// # Arguments
///
/// * `key` - Normalized flag key without leading `--`.
/// * `value` - Raw flag string value.
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if `key` matches a post-`v0.0.54` flag and `value` is invalid.
pub(super) fn validate_post_v054_flag(key: &str, value: &str) -> LibTpuResult<()> {
    match key {
        "xla_tpu_hib_lease_socket" => {
            if value.trim().is_empty() {
                return Err(LibTpuError::InvalidArgument {
                    parameter: "xla_tpu_hib_lease_socket",
                    reason: String::from(
                        "Expected non-empty Unix socket path for 'xla_tpu_hib_lease_socket'",
                    ),
                });
            }
        }
        "xla_tpu_sparse_sg_dma_batch" => {
            let entries = value
                .parse::<u32>()
                .map_err(|_| LibTpuError::InvalidArgument {
                    parameter: "xla_tpu_sparse_sg_dma_batch",
                    reason: format!(
                        "Expected u32 in 1..=65536 for 'xla_tpu_sparse_sg_dma_batch', got '{value}'"
                    ),
                })?;
            let _ = SparseCoreSgDmaBatchCap::new(entries)?;
        }
        "xla_tpu_pod_ring_chunk_mib" => {
            let mib = value
                .parse::<u64>()
                .map_err(|_| LibTpuError::InvalidArgument {
                    parameter: "xla_tpu_pod_ring_chunk_mib",
                    reason: format!(
                        "Expected u64 MiB in 1..=64 for 'xla_tpu_pod_ring_chunk_mib', got '{value}'"
                    ),
                })?;
            let _ = PodCollectiveChunkSizeBytes::from_mib(mib)?;
        }
        "xla_tpu_zero_copy_donated_host" => {
            let _ = DonatedHostAliasPolicy::from_flag_str(value)?;
        }
        _ => {}
    }
    Ok(())
}

impl TpuInitConfig {
    /// Returns any configured `SCM_RIGHTS` VFIO lease Unix socket path
    /// (`--xla_tpu_hib_lease_socket` or `LIBTPU_VFIO_LEASE_SOCKET`).
    #[must_use]
    pub fn hib_lease_socket_path(&self) -> Option<&str> {
        self.extra_flags
            .get("xla_tpu_hib_lease_socket")
            .map(String::as_str)
            .filter(|s| !s.trim().is_empty())
    }

    /// Returns the configured physical-HBM `SparseCore` scatter-gather DMA batch capacity
    /// (`--xla_tpu_sparse_sg_dma_batch`, defaulting to `4,096` rows).
    #[must_use]
    pub fn sparse_sg_dma_batch_cap(&self) -> SparseCoreSgDmaBatchCap {
        self.extra_flags
            .get("xla_tpu_sparse_sg_dma_batch")
            .and_then(|v| v.parse::<u32>().ok())
            .and_then(|n| SparseCoreSgDmaBatchCap::new(n).ok())
            .unwrap_or(SparseCoreSgDmaBatchCap::DEFAULT_4096)
    }

    /// Returns the configured double-buffered optical ring chunk size for `>= 256 MiB` pod
    /// collectives (`--xla_tpu_pod_ring_chunk_mib`, defaulting to `8 MiB`).
    #[must_use]
    pub fn pod_ring_chunk_size_bytes(&self) -> PodCollectiveChunkSizeBytes {
        self.extra_flags
            .get("xla_tpu_pod_ring_chunk_mib")
            .and_then(|v| v.parse::<u64>().ok())
            .and_then(|mib| PodCollectiveChunkSizeBytes::from_mib(mib).ok())
            .unwrap_or(PodCollectiveChunkSizeBytes::DEFAULT_8_MIB)
    }

    /// Returns the configured local CPU host-pointer donation aliasing policy
    /// (`--xla_tpu_zero_copy_donated_host`, defaulting to [`DonatedHostAliasPolicy::ZeroCopyMutableAligned64B`]).
    #[must_use]
    pub fn donated_host_alias_policy(&self) -> DonatedHostAliasPolicy {
        self.extra_flags
            .get("xla_tpu_zero_copy_donated_host")
            .and_then(|v| DonatedHostAliasPolicy::from_flag_str(v).ok())
            .unwrap_or_default()
    }
}
