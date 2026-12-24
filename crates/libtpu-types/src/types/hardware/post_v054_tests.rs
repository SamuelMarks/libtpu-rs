//! Unit tests for post-`v0.0.54` hardware, `PCIe` switch, `SparseCore` SG-DMA, multi-rack optical
//! OCS pod, `FlashAttentionGrad` tile, and zero-copy host-aliasing domain types (`100%` branch coverage).

use super::{
    DonatedHostAliasPolicy, FlashAttentionBwdTileGeometry, GasketAttWindowSlot,
    HibMicrocodeImageDigest, HierarchicalPodRingMode, MxuSystolicIslandMask, OcsRackCoordinate,
    PcieLinkSpeedGen, PodCollectiveChunkSizeBytes, SparseCoreDirtyRowIndex,
    SparseCoreSgDmaBatchCap, VfioDaemonLeaseFd,
};
use crate::error::LibTpuResult;

/// Exercises valid and invalid branches across all post-`v0.0.54` domain newtypes and enums.
#[test]
fn test_post_v054_domain_newtypes_and_enums() -> LibTpuResult<()> {
    assert!(VfioDaemonLeaseFd::new(-1).is_err());
    let lease = VfioDaemonLeaseFd::new(7)?;
    assert_eq!(lease.as_raw_fd(), 7);
    assert_eq!(lease.to_string(), "vfio_lease_fd(7)");

    let digest = HibMicrocodeImageDigest::from_microcode_bytes(b"deepsea-hib-fw");
    assert_eq!(digest.as_bytes().len(), 32);

    assert_eq!(MxuSystolicIslandMask::DUAL_MXU.active_mxu_count(), 2);
    assert_eq!(MxuSystolicIslandMask::QUAD_MXU.active_mxu_count(), 4);

    assert!(PcieLinkSpeedGen::from_lnksta_code(2).is_err());
    assert!(PcieLinkSpeedGen::from_lnksta_code(7).is_err());
    assert_eq!(
        PcieLinkSpeedGen::from_lnksta_code(3)?.theoretical_x_bandwidth_mbs(16),
        15_760
    );
    assert_eq!(
        PcieLinkSpeedGen::from_lnksta_code(4)?.theoretical_x_bandwidth_mbs(16),
        31_504
    );
    assert_eq!(
        PcieLinkSpeedGen::from_lnksta_code(5)?.theoretical_x_bandwidth_mbs(16),
        63_008
    );
    assert_eq!(
        PcieLinkSpeedGen::from_lnksta_code(6)?.theoretical_x_bandwidth_mbs(16),
        121_008
    );

    assert!(SparseCoreDirtyRowIndex::new_checked(100, 100).is_err());
    let row = SparseCoreDirtyRowIndex::new_checked(42, 1_000_000)?;
    assert_eq!(row.physical_hbm_row_offset(0x1000, 64), 0x1000 + 42 * 64);

    assert!(SparseCoreSgDmaBatchCap::new(0).is_err());
    assert!(SparseCoreSgDmaBatchCap::new(65_537).is_err());
    assert_eq!(SparseCoreSgDmaBatchCap::new(2048)?.as_usize(), 2048);

    let win0 = GasketAttWindowSlot::default();
    let win1 = win0.toggled();
    assert_eq!(win1, GasketAttWindowSlot::PongWindow1);
    assert_eq!(win1.toggled(), GasketAttWindowSlot::PingWindow0);
    assert_eq!(win0.iova_base_offset(256 * 1024 * 1024), 0);
    assert_eq!(win1.iova_base_offset(256 * 1024 * 1024), 256 * 1024 * 1024);

    let r0 = OcsRackCoordinate::new(0, 1, 2);
    let r1 = OcsRackCoordinate::new(2, 0, 5);
    assert_eq!(r0.manhattan_distance(r1), 2 + 1 + 3);

    assert!(PodCollectiveChunkSizeBytes::from_mib(0).is_err());
    assert!(PodCollectiveChunkSizeBytes::from_mib(65).is_err());
    assert_eq!(
        PodCollectiveChunkSizeBytes::from_mib(16)?.as_bytes(),
        16 * 1024 * 1024
    );

    assert_eq!(
        HierarchicalPodRingMode::select_for_topology(4, 1),
        HierarchicalPodRingMode::IntraSlice1DRing
    );
    assert_eq!(
        HierarchicalPodRingMode::select_for_topology(16, 1),
        HierarchicalPodRingMode::Twisted2DTorusBidirectional
    );
    assert_eq!(
        HierarchicalPodRingMode::select_for_topology(16, 2),
        HierarchicalPodRingMode::MultiRack3DOcsPlusDcnHybrid
    );
    assert_eq!(
        HierarchicalPodRingMode::select_for_topology(64, 1),
        HierarchicalPodRingMode::MultiRack3DOcsPlusDcnHybrid
    );

    assert!(FlashAttentionBwdTileGeometry::new(0, 32, 64).is_err());
    assert!(FlashAttentionBwdTileGeometry::new(512, 32, 64).is_err());
    assert!(FlashAttentionBwdTileGeometry::new(32, 0, 64).is_err());
    assert!(FlashAttentionBwdTileGeometry::new(32, 512, 64).is_err());
    assert!(FlashAttentionBwdTileGeometry::new(32, 32, 0).is_err());
    assert!(FlashAttentionBwdTileGeometry::new(32, 32, 512).is_err());
    let geom = FlashAttentionBwdTileGeometry::new(32, 32, 64)?;
    assert_eq!(geom, FlashAttentionBwdTileGeometry::DEFAULT_32X32X64);

    assert_eq!(
        DonatedHostAliasPolicy::from_flag_str("false")?,
        DonatedHostAliasPolicy::CopyStagedFallback
    );
    assert_eq!(
        DonatedHostAliasPolicy::from_flag_str("true")?,
        DonatedHostAliasPolicy::ZeroCopyMutableAligned64B
    );
    assert_eq!(
        DonatedHostAliasPolicy::from_flag_str("direct_privateuse1_f32")?,
        DonatedHostAliasPolicy::DirectPrivateUse1ReadOnlyView
    );
    assert!(DonatedHostAliasPolicy::from_flag_str("bogus").is_err());
    Ok(())
}
