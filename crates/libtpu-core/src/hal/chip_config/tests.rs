//! Unit tests for embedded `ChipConfigs` `.binarypb` decoding and HBM partition maps.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[test]
fn test_all_embedded_chip_configs_chip_parts_and_runtime_abi_decode() -> LibTpuResult<()> {
    let abi = load_embedded_tpu_runtime_abi()?;
    assert_eq!(abi.base_abi_version, OFFICIAL_TPU_RUNTIME_BASE_ABI_VERSION);
    assert!(abi.hardware_abi_versions.len() >= 25);
    assert_ne!(abi.host_command_abi_versions.len(), 0);

    let cfg_archives = embedded_chip_config_archives();
    assert_eq!(cfg_archives.len(), 30);
    for &(archive_name, _) in cfg_archives {
        let decoded = load_chip_config_by_archive_name(archive_name)?;
        assert!(decoded.version > 0);
    }
    // Verify compatibility alias `6acc60406_chip_configs_torch.binarypb`
    let torch_iw = load_chip_config_by_archive_name("6acc60406_chip_configs_torch.binarypb")?;
    let megachip_iw = load_chip_config_by_archive_name("6acc60406_chip_configs_megachip.binarypb")?;
    assert_eq!(torch_iw, megachip_iw);

    let parts_archives = embedded_chip_parts_archives();
    assert_eq!(parts_archives.len(), 8);
    for &(parts_name, _) in parts_archives {
        let parts = load_chip_parts_by_archive_name(parts_name)?;
        assert!(parts.version > 0);
        assert_ne!(parts.cores.len(), 0);
        assert_ne!(parts.shared_memories.len(), 0);
    }

    // Exercise canonical generation loaders across both megacore=true and megacore=false
    for generation in [
        TpuGeneration::V2,
        TpuGeneration::V3,
        TpuGeneration::V4,
        TpuGeneration::V4Lite,
        TpuGeneration::V5e,
        TpuGeneration::V5p,
        TpuGeneration::V6e,
        TpuGeneration::V7x,
    ] {
        let cfg_mega = load_chip_config_for_generation(generation, true)?;
        let cfg_legacy = load_chip_config_for_generation(generation, false)?;
        let parts = load_chip_parts_for_generation(generation)?;
        assert_eq!(cfg_mega.version, parts.version);
        assert_eq!(cfg_legacy.version, parts.version);

        let layout = GenerationGcsrLayout::for_generation(generation);
        assert_eq!(layout.generation, generation);
        assert_ne!(layout.chip_variant, "");
        assert_ne!(layout.asic_family, "");
        assert_eq!(layout.tc0.core_reset.0 + 0x18, layout.tc0.run_status.0);
    }

    // Verify exact GCSR addresses listed in REAL_TODO_PLAN.md §6.1
    let viperlite_layout = GenerationGcsrLayout::for_generation(TpuGeneration::V5e);
    assert_eq!(viperlite_layout.tc0.run_status, Bar2MmioOffset(0xA842_2018));
    assert!(viperlite_layout.tc1.is_none());
    assert_eq!(
        viperlite_layout.sparse_cores.first().map(|s| s.run_status),
        Some(Bar2MmioOffset(0xD184_1018))
    );

    let viperfish_layout = GenerationGcsrLayout::for_generation(TpuGeneration::V5p);
    assert_eq!(viperfish_layout.tc0.run_status, Bar2MmioOffset(0xC403_A018));
    assert_eq!(
        viperfish_layout.tc1.map(|t| t.run_status),
        Some(Bar2MmioOffset(0xCC03_A018))
    );
    assert_eq!(viperfish_layout.sparse_cores.len(), 4);

    let trillium_layout = GenerationGcsrLayout::for_generation(TpuGeneration::V6e);
    assert_eq!(trillium_layout.tc0.run_status, Bar2MmioOffset(0xC220_2018));
    assert_eq!(
        trillium_layout.sparse_cores.first().map(|s| s.run_status),
        Some(Bar2MmioOffset(0xD284_1018))
    );

    let ironwood_layout = GenerationGcsrLayout::for_generation(TpuGeneration::V7x);
    assert_eq!(ironwood_layout.tc0.run_status, Bar2MmioOffset(0xA668_0618));
    assert_eq!(
        ironwood_layout.sparse_cores.first().map(|s| s.run_status),
        Some(Bar2MmioOffset(0xA7F2_0118))
    );

    // Negative validation branches (empty bytes, corrupt protobuf wire bytes, unknown archive names)
    assert!(decode_runtime_abi_bytes(&[]).is_err());
    assert!(decode_runtime_abi_bytes(&[0xFF, 0xFF]).is_err());
    assert!(decode_chip_config_bytes(&[]).is_err());
    assert!(decode_chip_config_bytes(&[0xFF, 0xFF]).is_err());
    assert!(decode_chip_parts_bytes(&[]).is_err());
    assert!(decode_chip_parts_bytes(&[0xFF, 0xFF]).is_err());
    assert!(load_chip_config_by_archive_name("nonexistent_chip_config.binarypb").is_err());
    assert!(load_chip_parts_by_archive_name("nonexistent_chip_parts.binarypb").is_err());
    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_phase4_physical_hbm_partition_map_all_generations_and_modes() -> LibTpuResult<()> {
    for generation in [
        TpuGeneration::V2,
        TpuGeneration::V3,
        TpuGeneration::V4,
        TpuGeneration::V4Lite,
        TpuGeneration::V5e,
        TpuGeneration::V5p,
        TpuGeneration::V6e,
        TpuGeneration::V7x,
    ] {
        for megacore_req in [true, false] {
            let pmap = PhysicalHbmPartitionMap::for_chip(
                generation,
                megacore_req,
                ByteSize(4 * 1024 * 1024),
                8,
            )?;
            assert_eq!(
                pmap.total_chip_hbm_bytes,
                generation.hbm_capacity_bytes_per_chip().0 as u64
            );
            assert!(pmap.hbm_hash_proto.half_quadrant_hash > 0);
            assert_ne!(pmap.hbm_hash_proto.pseudo_channel_hash.len(), 0);

            let expected_parts = match pmap.addressing_mode {
                PhysicalHbmAddressingMode::SplitDualCore => 2,
                PhysicalHbmAddressingMode::SingleCore
                | PhysicalHbmAddressingMode::MegacoreUnified => 1,
            };
            assert_eq!(pmap.partitions.len(), expected_parts);

            for (p_idx, part) in pmap.partitions.iter().enumerate() {
                part.verify_non_overlapping()?;
                assert_ne!(part.reservations.len(), 0);
                for kind in PhysicalHbmRegionKind::ALL_ORDERED {
                    let span = part.region(kind);
                    assert_ne!(kind.as_str(), "");
                    assert!(span.byte_len > 0);
                    assert!(span.contains_range(span.start, span.byte_len));
                    assert!(
                        !span.contains_range(PhysicalHbmAddr(span.start.0.saturating_sub(1)), 1)
                            || span.start.0 == 0
                    );
                    assert!(!span.contains_range(span.start, span.byte_len + 1));
                    assert!(!span.contains_range(PhysicalHbmAddr(u64::MAX - 4), 16));
                    assert_eq!(part.classify_range(span.start, span.byte_len), Some(kind));
                }
                assert_eq!(part.classify_range(PhysicalHbmAddr(u64::MAX - 8), 4), None);

                // Verify BuddySlabHbmAllocator carved over UserTensorPool allocates strictly inside UserTensorPool
                let mut buddy = part.build_user_buddy_allocator();
                let user_span = part.region(PhysicalHbmRegionKind::UserTensorPool);
                let a0 = buddy.allocate(1024)?;
                let a1 = buddy.allocate(16 * 1024 * 1024)?;
                assert!(user_span.contains_range(PhysicalHbmAddr(a0.0), 1024));
                assert!(user_span.contains_range(PhysicalHbmAddr(a1.0), 16 * 1024 * 1024));
                let _ = buddy.deallocate(a1)?;
                let _ = buddy.deallocate(a0)?;

                let p_u32 = u32::try_from(p_idx).unwrap_or(0);
                let looked_up = pmap.partition_for_core(p_u32)?;
                assert_eq!(looked_up.partition_index, part.partition_index);
            }

            if expected_parts == 1 {
                assert!(pmap.partition_for_core(1).is_err());
            } else {
                assert!(pmap.partition_for_core(2).is_err());
            }
        }
    }

    // Exercise `from_init_config` and negative error branches
    let init_cfg = crate::config::TpuInitConfig {
        generation: TpuGeneration::V5p,
        ..crate::config::TpuInitConfig::default()
    };
    let v5p_map = PhysicalHbmPartitionMap::from_init_config(&init_cfg)?;
    assert_eq!(
        v5p_map.hbm_reserved_word_offset,
        ReservedHbmWordOffset(3_187_408_896)
    );
    assert_eq!(
        v5p_map.addressing_mode,
        PhysicalHbmAddressingMode::MegacoreUnified
    );

    assert!(
        PhysicalHbmPartitionMap::for_chip(TpuGeneration::V5e, false, ByteSize(4096), 0).is_err()
    );
    assert!(
        PhysicalHbmPartitionMap::for_chip(TpuGeneration::V5e, false, ByteSize(4096), 300).is_err()
    );
    // Oversized scratch stack budget exceeding 16 GiB partition
    assert!(
        PhysicalHbmPartitionMap::for_chip(
            TpuGeneration::V5e,
            false,
            ByteSize(1024 * 1024 * 1024),
            32,
        )
        .is_err()
    );

    // Exercise `verify_non_overlapping` corrupted region & capacity mismatch branches
    let mut corrupt_part =
        v5p_map
            .partitions
            .first()
            .cloned()
            .ok_or_else(|| LibTpuError::InvalidArgument {
                parameter: "partitions",
                reason: String::from("expected partition 0"),
            })?;
    let saved_cap = corrupt_part.physical_capacity_bytes;
    corrupt_part.physical_capacity_bytes += 4096;
    assert!(corrupt_part.verify_non_overlapping().is_err());
    corrupt_part.physical_capacity_bytes = saved_cap;

    let base_part = corrupt_part;
    // 1. `span.kind != expected_kind`
    let mut p_kind = base_part.clone();
    if let Some(r0) = p_kind.regions.first_mut() {
        r0.kind = PhysicalHbmRegionKind::UserTensorPool;
    }
    assert!(p_kind.verify_non_overlapping().is_err());
    // 2. `span.byte_len == 0`
    let mut p_len = base_part.clone();
    if let Some(r0) = p_len.regions.first_mut() {
        r0.byte_len = 0;
    }
    assert!(p_len.verify_non_overlapping().is_err());
    // 3. `span.start.0 != cursor`
    let mut p_start = base_part.clone();
    if let Some(r0) = p_start.regions.first_mut() {
        r0.start = PhysicalHbmAddr(r0.start.0 + 4096);
    }
    assert!(p_start.verify_non_overlapping().is_err());
    // 4. `span.end.0 != span.start.0 + span.byte_len`
    let mut p_end = base_part.clone();
    if let Some(r0) = p_end.regions.first_mut() {
        r0.end = PhysicalHbmAddr(r0.end.0 + 4096);
    }
    assert!(p_end.verify_non_overlapping().is_err());
    // 5. `(span.start.0 % span.alignment_bytes) != 0`
    let mut p_align = base_part;
    if let Some(r1) = p_align.regions.get_mut(1) {
        r1.alignment_bytes = r1.start.0 + 3;
    }
    assert!(p_align.verify_non_overlapping().is_err());

    let fallback_res = PhysicalHbmPartitionMap::decode_hbm_reservations(&[], 0x1000_0000, 4096);
    assert_eq!(fallback_res.len(), 4);
    assert_eq!(align_up_u64(17, 0), 17);
    assert_eq!(align_up_u64(17, 8), 24);
    assert_eq!(align_down_u64(17, 0), 17);
    assert_eq!(align_down_u64(17, 8), 16);
    Ok(())
}
