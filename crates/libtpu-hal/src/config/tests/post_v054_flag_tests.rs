//! Unit tests for post-`v0.0.54` `TpuInitConfig` runtime flags (`100%` branch coverage).

use libtpu_types::error::LibTpuResult;
use libtpu_types::types::{
    DonatedHostAliasPolicy, PodCollectiveChunkSizeBytes, SparseCoreSgDmaBatchCap,
};

use crate::config::TpuInitConfig;

/// Exercises valid defaults, valid overrides, and invalid value rejections for post-`v0.0.54` flags.
#[test]
fn test_post_v054_init_config_flags() -> LibTpuResult<()> {
    let mut cfg = TpuInitConfig::default();
    assert_eq!(cfg.hib_lease_socket_path(), None);
    assert_eq!(
        cfg.sparse_sg_dma_batch_cap(),
        SparseCoreSgDmaBatchCap::DEFAULT_4096
    );
    assert_eq!(
        cfg.pod_ring_chunk_size_bytes(),
        PodCollectiveChunkSizeBytes::DEFAULT_8_MIB
    );
    assert_eq!(
        cfg.donated_host_alias_policy(),
        DonatedHostAliasPolicy::ZeroCopyMutableAligned64B
    );

    cfg.apply_init_args(
        "--xla_tpu_hib_lease_socket=/run/libtpu/vfio.sock \
         --xla_tpu_sparse_sg_dma_batch=8192 \
         --xla_tpu_pod_ring_chunk_mib=16 \
         --xla_tpu_zero_copy_donated_host=direct_privateuse1_f32",
    )?;
    assert_eq!(cfg.hib_lease_socket_path(), Some("/run/libtpu/vfio.sock"));
    assert_eq!(cfg.sparse_sg_dma_batch_cap().as_usize(), 8192);
    assert_eq!(cfg.pod_ring_chunk_size_bytes().as_bytes(), 16 * 1024 * 1024);
    assert_eq!(
        cfg.donated_host_alias_policy(),
        DonatedHostAliasPolicy::DirectPrivateUse1ReadOnlyView
    );

    assert!(TpuInitConfig::validate_known_flag("xla_tpu_hib_lease_socket", "   ").is_err());
    assert!(TpuInitConfig::validate_known_flag("xla_tpu_sparse_sg_dma_batch", "bad").is_err());
    assert!(TpuInitConfig::validate_known_flag("xla_tpu_sparse_sg_dma_batch", "0").is_err());
    assert!(TpuInitConfig::validate_known_flag("xla_tpu_pod_ring_chunk_mib", "bad").is_err());
    assert!(TpuInitConfig::validate_known_flag("xla_tpu_pod_ring_chunk_mib", "99").is_err());
    assert!(
        TpuInitConfig::validate_known_flag("xla_tpu_zero_copy_donated_host", "invalid").is_err()
    );
    Ok(())
}
