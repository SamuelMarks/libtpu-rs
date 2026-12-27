//! Unit tests for TPU hardware generations, ICI coordinates, and host SIMD/NUMA primitives.

#[allow(clippy::wildcard_imports)]
use super::*;
use crate::types::address::{ByteSize, PciDeviceId, PciVendorId};

#[test]
fn test_core_type_and_coordinates() {
    assert_eq!(CoreType::TensorCore.as_raw(), 0);
    assert_eq!(TpuCoreType::TensorCore.as_raw(), 0);
    assert_eq!(
        TpuCoreTypeEnum::from_raw(0).ok(),
        Some(TpuCoreTypeEnum::TensorCore)
    );
    assert_eq!(
        TpuCoreTypeEnum::from_raw(1).ok(),
        Some(TpuCoreTypeEnum::SparseCore)
    );
    assert_eq!(
        TpuCoreTypeEnum::from_raw(2).ok(),
        Some(TpuCoreTypeEnum::BarnaCore)
    );
    assert!(TpuCoreTypeEnum::from_raw(3).is_err());
    assert_eq!(TpuCoreTypeEnum::TensorCore.as_raw(), 0);
    assert_eq!(TpuCoreTypeEnum::SparseCore.as_raw(), 1);
    assert_eq!(TpuCoreTypeEnum::BarnaCore.as_raw(), 2);
    assert_eq!(TpuCoreTypeEnum::TensorCore.to_string(), "TensorCore");
    assert_eq!(TpuCoreTypeEnum::SparseCore.to_string(), "SparseCore");
    assert_eq!(TpuCoreTypeEnum::BarnaCore.to_string(), "BarnaCore");
    assert_ne!(format!("{:?}", TpuCoreTypeEnum::TensorCore), "");
    assert_eq!(i32::from(TpuCoreTypeEnum::SparseCore), 1);

    let c1 = ChipCoordinates::new(1, 2, 3);
    let c2 = ChipCoordinates::new(1, 2, 3);
    let c3 = ChipCoordinates::new(1, 2, 4);
    let c4 = ChipCoordinates::new(1, 9, 3);
    let c5 = ChipCoordinates::new(9, 2, 3);
    assert!(c1.matches(c2));
    assert!(!c1.matches(c3));
    assert!(!c1.matches(c4));
    assert!(!c1.matches(c5));
    assert_eq!(c1.manhattan_distance(c3), 1);
    let bounds = ChipCoordinates::new(4, 4, 4);
    assert_eq!(c1.row_major_index(bounds), 27);
    let far = ChipCoordinates::new(3, 3, 3);
    let origin = ChipCoordinates::new(0, 0, 0);
    assert_eq!(origin.torus_distance(far, bounds, (true, true, true)), 3);
    assert_eq!(origin.torus_distance(c1, bounds, (true, true, true)), 4);
    assert_eq!(origin.torus_distance(far, bounds, (false, false, false)), 9);
    assert_eq!(c1.to_string(), "(1, 2, 3)");
    assert_ne!(format!("{c1:?}"), "");
    let coord_bytes = bytemuck::bytes_of(&c1);
    assert_eq!(coord_bytes.len(), 12);
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_tpu_generation_specs() {
    let gens = [
        (
            "v2",
            TpuGeneration::V2,
            8,
            2,
            0,
            128,
            0x0027,
            16,
            1,
            128,
            600,
            45,
            4,
        ),
        (
            "v3",
            TpuGeneration::V3,
            16,
            2,
            0,
            128,
            0x0027,
            16,
            1,
            128,
            900,
            123,
            4,
        ),
        (
            "v4",
            TpuGeneration::V4,
            32,
            1,
            4,
            128,
            0x005e,
            32,
            1,
            128,
            1200,
            275,
            6,
        ),
        (
            "v4lite",
            TpuGeneration::V4Lite,
            16,
            1,
            0,
            128,
            0x0056,
            16,
            1,
            128,
            900,
            138,
            4,
        ),
        (
            "v5e",
            TpuGeneration::V5e,
            16,
            1,
            2,
            128,
            0x0063,
            32,
            1,
            128,
            820,
            197,
            4,
        ),
        (
            "v5p",
            TpuGeneration::V5p,
            95,
            1,
            4,
            128,
            0x0062,
            64,
            2,
            128,
            2765,
            459,
            6,
        ),
        (
            "v6e",
            TpuGeneration::V6e,
            32,
            1,
            2,
            256,
            0x006f,
            64,
            2,
            256,
            1640,
            918,
            4,
        ),
        (
            "tpu7x",
            TpuGeneration::V7x,
            192,
            1,
            4,
            256,
            0x0076,
            64,
            2,
            256,
            3280,
            1836,
            6,
        ),
    ];
    for (name, expected, gib, devs, sc, pad, pci, vmem_mib, smem_mib, mxu, bw, tflops, ici) in gens
    {
        let parsed = TpuGeneration::from_name(name);
        assert!(parsed.is_ok());
        if let Ok(g) = parsed {
            assert_eq!(g, expected);
            assert_eq!(g.pcie_vendor_id(), PciVendorId(0x1ae0));
            assert_eq!(g.pcie_device_id(), pci);
            assert_eq!(g.typed_pcie_device_id(), PciDeviceId(pci));
            assert_eq!(g.hbm_capacity_bytes(), ByteSize(gib * 1024 * 1024 * 1024));
            assert_eq!(g.vmem_capacity_bytes(), ByteSize(vmem_mib * 1024 * 1024));
            assert_eq!(g.smem_capacity_bytes(), ByteSize(smem_mib * 1024 * 1024));
            let _ = g.cmem_capacity_bytes();
            assert_eq!(g.mxu_dimension(), mxu);
            assert_eq!(g.hbm_bandwidth_gbps(), bw);
            assert_eq!(g.peak_bf16_tflops(), tflops);
            assert_eq!(g.ici_link_count(), ici);
            assert_eq!(g.logical_devices_per_chip(), devs);
            assert_eq!(g.sparse_cores_per_device(), sc);
            assert_eq!(g.sparse_cores_per_chip(), sc);
            let _ = g.tensor_cores_per_chip();
            let _ = g.mxu_count_per_core();
            assert_eq!(g.mxu_systolic_dim(), (mxu, mxu));
            assert_eq!(g.vpu_lanes_and_sublanes(), (128, 8));
            assert!(g.hbm_bytes_per_chip() >= g.hbm_bytes_per_device());
            assert_eq!(g.default_linear_memory_hbm_cap_bytes(32), 512 * 1024 * 1024);
            assert_eq!(
                g.default_linear_memory_hbm_cap_bytes(64),
                g.hbm_bytes_per_device()
            );
            let _ = g.hbm_capacity_bytes_per_chip();
            assert_eq!(g.vmem_capacity_bytes_per_core(), g.vmem_capacity_bytes());
            assert_eq!(g.smem_capacity_bytes_per_core(), g.smem_capacity_bytes());
            let _ = g.default_minor_to_major_tile();
            assert_eq!(g.xla_pad_size(), pad);
            assert_ne!(g.to_string(), "");
            assert_ne!(format!("{g:?}"), "");
        }
    }
    assert!(TpuGeneration::from_name("unknown_tpu").is_err());
    assert!(TpuGeneration::from_name("unknown-abc").is_err());
    assert!(TpuGeneration::from_name("v6e-").is_err());
    for (sku, expected_gen, expected_chips) in [
        ("v6e-4", TpuGeneration::V6e, Some(4)),
        ("v6litepod-8", TpuGeneration::V6e, Some(8)),
        ("ct6e-standard-4t", TpuGeneration::V6e, Some(4)),
        ("ct6e", TpuGeneration::V6e, None),
        ("v5litepod-4", TpuGeneration::V5e, Some(4)),
        ("ct5lp-hightpu-8t", TpuGeneration::V5e, Some(8)),
        ("ct5lp", TpuGeneration::V5e, None),
        ("v5p-8", TpuGeneration::V5p, Some(4)),
        ("ct5p-hightpu-4t", TpuGeneration::V5p, Some(4)),
        ("ct5p", TpuGeneration::V5p, None),
        ("v4-8", TpuGeneration::V4, Some(4)),
        ("ct4p-hightpu-4t", TpuGeneration::V4, Some(4)),
        ("ct4p", TpuGeneration::V4, None),
        ("v3-8", TpuGeneration::V3, Some(4)),
        ("ct3-hightpu-4t", TpuGeneration::V3, Some(4)),
        ("ct3p-hightpu-4t", TpuGeneration::V3, Some(4)),
        ("ct3", TpuGeneration::V3, None),
        ("tpu7x-8", TpuGeneration::V7x, Some(4)),
        ("ct7x-standard-4t", TpuGeneration::V7x, Some(4)),
        ("ct7x", TpuGeneration::V7x, None),
    ] {
        assert_eq!(TpuGeneration::from_name(sku).ok(), Some(expected_gen));
        assert_eq!(
            TpuGeneration::parse_accelerator_slice_chips(sku),
            expected_chips
        );
    }
    assert_eq!(
        TpuGeneration::parse_accelerator_slice_chips("ct6e-standard-0t"),
        None
    );
    assert_eq!(TpuGeneration::parse_accelerator_slice_chips("bogus"), None);
    assert_eq!(
        TpuGeneration::default_single_host_bounds_for_chips(0),
        ChipCoordinates::new(1, 1, 1)
    );
    assert_eq!(
        TpuGeneration::default_single_host_bounds_for_chips(1),
        ChipCoordinates::new(1, 1, 1)
    );
    assert_eq!(
        TpuGeneration::default_single_host_bounds_for_chips(2),
        ChipCoordinates::new(2, 1, 1)
    );
    assert_eq!(
        TpuGeneration::default_single_host_bounds_for_chips(4),
        ChipCoordinates::new(2, 2, 1)
    );
    assert_eq!(
        TpuGeneration::default_single_host_bounds_for_chips(8),
        ChipCoordinates::new(2, 4, 1)
    );
    assert_eq!(
        TpuGeneration::default_single_host_bounds_for_chips(6),
        ChipCoordinates::new(6, 1, 1)
    );
    assert_eq!(
        TpuVersionEnum::try_from(4_i32).ok(),
        Some(TpuGeneration::V4)
    );
    assert_eq!(i32::from(TpuGeneration::V7x), 8);
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_hardware_bringup_newtypes() {
    assert!(HibRevisionId::new(0).is_err());
    assert!(HibRevisionId::new(u32::MAX).is_err());
    let rev = HibRevisionId::new(0x005e_0102);
    assert!(rev.is_ok());
    if let Ok(r) = rev {
        assert_eq!(r.as_u32(), 0x005e_0102);
        assert_eq!(u32::from(r), 0x005e_0102);
        assert_eq!(HibRevisionId::from(0x005e_0102_u32), r);
        assert_eq!(r.to_string(), "0x005e0102");
        assert_ne!(format!("{r:?}"), "");
    }

    assert!(PllFrequencyKhz::new(50_000).is_err());
    assert!(PllFrequencyKhz::new(9_000_000).is_err());
    let pll = PllFrequencyKhz::new(1_050_000);
    assert!(pll.is_ok());
    if let Ok(p) = pll {
        assert_eq!(p.to_mhz(), 1_050);
        assert_eq!(u32::from(p), 1_050_000);
        assert_eq!(PllFrequencyKhz::from(1_050_000_u32), p);
        assert_eq!(p.to_string(), "1050000 kHz");
        assert_ne!(format!("{p:?}"), "");
    }

    assert!(ClockIslandMask::new(0).is_err());
    let m1 = ClockIslandMask::new(0b0011).unwrap_or(ClockIslandMask(0));
    let m2 = ClockIslandMask::new(0b0101).unwrap_or(ClockIslandMask(0));
    let merged = m1.union(m2);
    assert_eq!(u64::from(merged), 0b0111);
    assert_eq!(ClockIslandMask::from(0b0111_u64), merged);
    assert!(merged.contains_all(m1));
    assert!(!m1.contains_all(merged));
    assert_ne!(merged.to_string(), "");
    assert_ne!(format!("{merged:?}"), "");

    assert!(DmaQueueIndex::new(4, 4).is_err());
    let q = DmaQueueIndex::new(2, 4).unwrap_or(DmaQueueIndex(0));
    assert_eq!(q.as_u16(), 2);
    assert_eq!(u16::from(q), 2);
    assert_eq!(DmaQueueIndex::from(2_u16), q);
    assert_eq!(q.to_string(), "2");
    assert_ne!(format!("{q:?}"), "");

    assert!(IciPortId::new_for_generation(4, TpuGeneration::V6e).is_err());
    assert!(IciPortId::new_for_generation(6, TpuGeneration::V4).is_err());
    let port = IciPortId::new_for_generation(5, TpuGeneration::V4).unwrap_or(IciPortId(0));
    assert_eq!(port.as_u8(), 5);
    assert_eq!(u8::from(port), 5);
    assert_eq!(IciPortId::from(5_u8), port);
    assert_eq!(port.to_string(), "5");
    assert_ne!(format!("{port:?}"), "");

    assert!(VirtualChannelId::new(4).is_err());
    let vc = VirtualChannelId::new(1).unwrap_or(VirtualChannelId(0));
    assert_eq!(vc.as_u8(), 1);
    assert_eq!(u8::from(vc), 1);
    assert_eq!(VirtualChannelId::from(1_u8), vc);
    assert_eq!(vc.to_string(), "VC1");
    assert_ne!(format!("{vc:?}"), "");

    assert!(NumaNodeId::new(-2).is_err());
    let uniform_numa = NumaNodeId::new(-1).unwrap_or(NumaNodeId(0));
    assert!(!uniform_numa.is_specified());
    assert_eq!(uniform_numa.as_i32(), -1);
    let node0 = NumaNodeId::new(0).unwrap_or(NumaNodeId(-1));
    assert!(node0.is_specified());
    assert_eq!(i32::from(node0), 0);
    assert_eq!(NumaNodeId::from(0_i32), node0);
    assert_eq!(node0.to_string(), "numa_0");
    assert_ne!(format!("{node0:?}"), "");

    assert!(PhysicalCoreCount::new(0).is_err());
    let cores = PhysicalCoreCount::new(56).unwrap_or(PhysicalCoreCount(1));
    assert_eq!(cores.as_usize(), 56);
    assert_eq!(u16::from(cores), 56);
    assert_eq!(PhysicalCoreCount::from(56_u16), cores);
    assert_eq!(cores.to_string(), "56 cores");
    assert_eq!(
        PhysicalCoreCount::parse_linux_cpulist("0-55,112-167"),
        Ok(PhysicalCoreCount(56))
    );
    assert_eq!(
        PhysicalCoreCount::parse_linux_cpulist("0-7,8-11"),
        Ok(PhysicalCoreCount(12))
    );
    assert_eq!(
        PhysicalCoreCount::parse_linux_cpulist("0, 2, 4, 6"),
        Ok(PhysicalCoreCount(4))
    );
    assert!(PhysicalCoreCount::parse_linux_cpulist("   ").is_err());
    assert!(PhysicalCoreCount::parse_linux_cpulist("0-abc").is_err());
    assert!(PhysicalCoreCount::parse_linux_cpulist("10-4").is_err());
    assert!(PhysicalCoreCount::parse_linux_cpulist("0,xyz").is_err());

    assert!(WorkerThreadCount::new(0).is_err());
    let wt = WorkerThreadCount::new(16).unwrap_or(WorkerThreadCount(1));
    assert_eq!(wt.as_usize(), 16);
    assert_eq!(u16::from(wt), 16);
    assert_eq!(WorkerThreadCount::from(16_u16), wt);
    assert_eq!(wt.to_string(), "16 threads");

    assert!(L2CacheBytes::new(1024).is_err());
    let l2 = L2CacheBytes::new(1024 * 1024).unwrap_or(L2CacheBytes(MIN_L2_CACHE_BYTES));
    assert_eq!(l2.as_usize(), 1_048_576);
    assert_eq!(u32::from(l2), 1_048_576);
    assert_eq!(L2CacheBytes::from(1_048_576_u32), l2);
    assert_ne!(l2.to_string(), "");

    assert!(L3CacheBytes::new(4096).is_err());
    let l3 = L3CacheBytes::new(32 * 1024 * 1024).unwrap_or(L3CacheBytes(MIN_L3_CACHE_BYTES));
    assert_eq!(l3.as_u64(), 33_554_432);
    assert_eq!(u64::from(l3), 33_554_432);
    assert_eq!(L3CacheBytes::from(33_554_432_u64), l3);
    assert_ne!(l3.to_string(), "");

    for gbps in [50_u16, 100, 200, 400, 800] {
        let rate = SerdesLaneRateGbps::from_gbps(gbps);
        assert!(rate.is_ok());
        if let Ok(r) = rate {
            assert_eq!(r.as_gbps(), gbps);
            assert_ne!(r.to_string(), "");
            assert_ne!(format!("{r:?}"), "");
        }
    }
    assert!(SerdesLaneRateGbps::from_gbps(75).is_err());

    assert_eq!(
        VfioFlrResetState::default(),
        VfioFlrResetState::CleanColdBoot
    );
    for raw in 0_u8..=3 {
        let st = VfioFlrResetState::from_raw(raw);
        assert!(st.as_raw() <= 2);
        assert_ne!(st.to_string(), "");
        assert_ne!(format!("{st:?}"), "");
    }

    assert_eq!(
        SequencerGraduationPolicy::default(),
        SequencerGraduationPolicy::ConservativeHostFallback
    );
    for raw in 0_u8..=3 {
        let pol = SequencerGraduationPolicy::from_raw(raw);
        assert!(pol.as_raw() <= 2);
        assert_ne!(pol.to_string(), "");
        assert_ne!(format!("{pol:?}"), "");
    }

    assert!(HibFirmwareSlotId::new(8).is_err());
    let fw_slot = HibFirmwareSlotId::new(3).unwrap_or(HibFirmwareSlotId(0));
    assert_eq!(fw_slot.as_u8(), 3);
    assert_eq!(u8::from(fw_slot), 3);
    assert_eq!(HibFirmwareSlotId::from(3_u8), fw_slot);
    assert_eq!(fw_slot.to_string(), "fw_slot_3");

    assert!(MicrocodeImageVersion::new(0).is_err());
    assert!(MicrocodeImageVersion::new(u32::MAX).is_err());
    let uver = MicrocodeImageVersion::new(0x0054_0119).unwrap_or(MicrocodeImageVersion(1));
    assert_eq!(uver.as_u32(), 0x0054_0119);
    assert_eq!(u32::from(uver), 0x0054_0119);
    assert_eq!(MicrocodeImageVersion::from(0x0054_0119_u32), uver);
    assert_ne!(uver.to_string(), "");

    let digest = MicrocodeDigestBlake3::compute(b"viperfish_post_flr_ucode");
    assert_eq!(digest.as_bytes().len(), 32);
    assert_eq!(digest.to_lower_hex().len(), 64);
    assert_eq!(digest.to_string(), digest.to_lower_hex());
    let raw_bytes: [u8; 32] = digest.into();
    assert_eq!(MicrocodeDigestBlake3::from(raw_bytes), digest);
    assert_ne!(format!("{digest:?}"), "");

    assert!(PxcClockIslandMask::new(0).is_err());
    let pxc_all = PxcClockIslandMask::new(0b1111).unwrap_or(PxcClockIslandMask(1));
    let pxc_sub = PxcClockIslandMask::new(0b0011).unwrap_or(PxcClockIslandMask(1));
    assert!(pxc_all.contains_all(pxc_sub));
    assert!(!pxc_sub.contains_all(pxc_all));
    assert_eq!(u64::from(pxc_all), 0b1111);
    assert_eq!(PxcClockIslandMask::from(0b1111_u64), pxc_all);
    assert_ne!(pxc_all.to_string(), "");

    assert!(PcieCompletionTimeoutUs::new(5).is_err());
    assert!(PcieCompletionTimeoutUs::new(9_000_000).is_err());
    let cto = PcieCompletionTimeoutUs::new(50_000).unwrap_or(PcieCompletionTimeoutUs(10));
    assert_eq!(cto.as_u32(), 50_000);
    assert_eq!(u32::from(cto), 50_000);
    assert_eq!(PcieCompletionTimeoutUs::from(50_000_u32), cto);
    assert_eq!(cto.to_string(), "50000us");

    assert!(H2dChannelCount::new(0).is_err());
    assert!(H2dChannelCount::new(128).is_err());
    let h2d_ch = H2dChannelCount::new(8).unwrap_or(H2dChannelCount(1));
    assert_eq!(h2d_ch.as_usize(), 8);
    assert_eq!(u16::from(h2d_ch), 8);
    assert_eq!(H2dChannelCount::from(8_u16), h2d_ch);
    assert_eq!(h2d_ch.to_string(), "8_ch");

    assert_eq!(SparseCoreSubcoreMask::ALL_FOUR.active_subcore_count(), 4);
    assert_eq!(
        (SparseCoreSubcoreMask::SC0 | SparseCoreSubcoreMask::SC2).active_subcore_count(),
        2
    );

    assert!(SparseCoreDmaQueueId::new(8).is_err());
    let sc_q = SparseCoreDmaQueueId::new(3).unwrap_or(SparseCoreDmaQueueId(0));
    assert_eq!(sc_q.as_u8(), 3);
    assert_eq!(u8::from(sc_q), 3);
    assert_eq!(SparseCoreDmaQueueId::from(3_u8), sc_q);
    assert_eq!(sc_q.to_string(), "sc_dma_q3");

    assert!(CooDedupBucketCount::new(8).is_err());
    assert!(CooDedupBucketCount::new(24).is_err());
    let buckets = CooDedupBucketCount::new(1024).unwrap_or(CooDedupBucketCount(16));
    assert_eq!(buckets.as_usize(), 1024);
    assert_eq!(u32::from(buckets), 1024);
    assert_eq!(CooDedupBucketCount::from(1024_u32), buckets);
    assert_eq!(buckets.to_string(), "1024_buckets");

    assert_eq!(
        EmbeddingMutationResidency::default(),
        EmbeddingMutationResidency::ProbedDeltaElided
    );
    for raw_res in 0_u8..=3 {
        let res = EmbeddingMutationResidency::from_raw(raw_res);
        assert!(res.as_raw() <= 2);
        assert_ne!(res.to_string(), "");
        assert_ne!(format!("{res:?}"), "");
    }

    assert_eq!(
        ResetOnOpenPolicy::default(),
        ResetOnOpenPolicy::PreserveUngatedClockIslands
    );
    for raw_ro in 0_u8..=3 {
        let ro = ResetOnOpenPolicy::from_raw(raw_ro);
        assert!(ro.as_raw() <= 2);
        assert_ne!(ro.to_string(), "");
        assert_ne!(format!("{ro:?}"), "");
    }

    assert_eq!(
        FirmwareBlobSourceKind::default(),
        FirmwareBlobSourceKind::PreUngatedHardware
    );
    for raw_fb in 0_u8..=4 {
        let fb = FirmwareBlobSourceKind::from_raw(raw_fb);
        assert!(fb.as_raw() <= 3);
        assert_ne!(fb.to_string(), "");
        assert_ne!(format!("{fb:?}"), "");
    }

    assert_eq!(
        PmuCounterDomain::default(),
        PmuCounterDomain::MxuSystolicArray
    );
    assert_eq!(PmuCounterDomain::ALL.len(), 6);
    for raw_pmu in 0_u8..=6 {
        let dom = PmuCounterDomain::from_raw(raw_pmu);
        assert!(dom.as_raw() <= 5);
        assert!(dom.xstat_prefix().starts_with("pmu_"));
        assert_ne!(dom.to_string(), "");
        assert_ne!(format!("{dom:?}"), "");
    }

    let cyc = PmuCycleCount::from(100_u64).saturating_add(PmuCycleCount(250));
    assert_eq!(cyc.as_u64(), 350);
    assert_eq!(u64::from(cyc), 350);
    assert_eq!(cyc.to_string(), "350_cycles");

    assert!(BasisPointsUtilization::new(10_001).is_err());
    assert_eq!(BasisPointsUtilization::from_ratio(50, 0).as_u16(), 0);
    assert_eq!(
        BasisPointsUtilization::from_ratio(200, 100).as_u16(),
        10_000
    );
    let bps = BasisPointsUtilization::new(7_525).unwrap_or_default();
    assert_eq!(bps.as_u16(), 7_525);
    assert_eq!(u16::from(bps), 7_525);
    assert_eq!(BasisPointsUtilization::from_ratio(7_525, 10_000), bps);
    assert!((bps.as_percentage_f64() - 75.25).abs() < 1e-9);
    assert_eq!(bps.to_string(), "7525_bps");

    let vstalls = VmemBankConflictStalls::from(42_u64);
    assert_eq!(vstalls.as_u64(), 42);
    assert_eq!(u64::from(vstalls), 42);
    assert_eq!(vstalls.to_string(), "42_vmem_stalls");

    let istalls = IciCreditBackpressureCycles::from(19_u64);
    assert_eq!(istalls.as_u64(), 19);
    assert_eq!(u64::from(istalls), 19);
    assert_eq!(istalls.to_string(), "19_ici_credit_stalls");

    let cert = SignedHibCertificateDigest::compute(b"signed_hib_v5p_cert");
    assert_eq!(cert.as_bytes().len(), 32);
    assert_eq!(cert.to_lower_hex().len(), 64);
    assert_eq!(cert.to_string(), cert.to_lower_hex());
    let cert_arr: [u8; 32] = cert.into();
    assert_eq!(SignedHibCertificateDigest::from(cert_arr), cert);

    assert_eq!(
        HibSiliconSecurityState::default(),
        HibSiliconSecurityState::HypervisorGatedGuest
    );
    assert!(!HibSiliconSecurityState::HypervisorGatedGuest.is_silicon_ungated());
    assert!(HibSiliconSecurityState::PreUngatedWarmSilicon.is_silicon_ungated());
    assert!(HibSiliconSecurityState::AuthenticatedBareMetal.is_silicon_ungated());
    for raw_sec in 0_u8..=3 {
        let st = HibSiliconSecurityState::from_raw(raw_sec);
        assert!(st.as_raw() <= 2);
        assert_ne!(st.to_string(), "");
    }

    assert!(AmxTilePaletteId::new(2).is_err());
    let pal = AmxTilePaletteId::new(1).unwrap_or(AmxTilePaletteId(0));
    assert_eq!(pal.as_u8(), 1);
    assert_eq!(u8::from(pal), 1);
    assert_eq!(AmxTilePaletteId::from(1_u8), pal);
    assert_eq!(pal.to_string(), "amx_palette_1");

    assert!(AmxTileRowCount::new(0).is_err());
    assert!(AmxTileRowCount::new(17).is_err());
    let arows = AmxTileRowCount::new(16).unwrap_or(AmxTileRowCount(1));
    assert_eq!(arows.as_u8(), 16);
    assert_eq!(u8::from(arows), 16);
    assert_eq!(AmxTileRowCount::from(16_u8), arows);
    assert_eq!(arows.to_string(), "16_rows");

    assert!(AmxTileRowBytes::new(0).is_err());
    assert!(AmxTileRowBytes::new(63).is_err());
    assert!(AmxTileRowBytes::new(68).is_err());
    let abytes = AmxTileRowBytes::new(64).unwrap_or(AmxTileRowBytes(4));
    assert_eq!(abytes.as_u16(), 64);
    assert_eq!(u16::from(abytes), 64);
    assert_eq!(AmxTileRowBytes::from(64_u16), abytes);
    assert_eq!(abytes.to_string(), "64_row_bytes");

    let xfeat = XfeatureTilePermissionFlags::AMX_FULL;
    assert!(xfeat.contains(XfeatureTilePermissionFlags::XTILECFG));
    assert!(xfeat.contains(XfeatureTilePermissionFlags::XTILEDATA));

    let sp_off = SpmemByteOffset::from(0x4000_u32);
    assert_eq!(sp_off.as_u32(), 0x4000);
    assert_eq!(u32::from(sp_off), 0x4000);
    assert_eq!(sp_off.to_string(), "spmem+0x4000");
    assert_eq!(SpmemByteOffset::try_from(0x4000_u64), Ok(sp_off));
    assert!(SpmemByteOffset::try_from(u64::MAX).is_err());
    assert_eq!(
        sp_off
            .checked_add(SpmemByteOffset(0x100))
            .and_then(|x| x.checked_sub(SpmemByteOffset(0x100))),
        Ok(sp_off)
    );
    assert!(
        SpmemByteOffset(u32::MAX)
            .checked_add(SpmemByteOffset(1))
            .is_err()
    );
    assert!(SpmemByteOffset(0).checked_sub(SpmemByteOffset(1)).is_err());

    let ocs = OcsCircuitSwitchId::from(7_u16);
    assert_eq!(ocs.as_u16(), 7);
    assert_eq!(u16::from(ocs), 7);
    assert_eq!(ocs.to_string(), "ocs_7");

    assert!(PodHostCount::new(0).is_err());
    let phosts = PodHostCount::new(16).unwrap_or(PodHostCount(1));
    assert_eq!(phosts.as_u32(), 16);
    assert_eq!(u32::from(phosts), 16);
    assert_eq!(PodHostCount::from(16_u32), phosts);
    assert_eq!(phosts.to_string(), "16_hosts");

    assert_eq!(
        VpuDenormalFlushMode::default(),
        VpuDenormalFlushMode::PreserveIeeeSubnormals
    );
    for raw_df in 0_u8..=3 {
        let df = VpuDenormalFlushMode::from_raw(raw_df);
        assert!(df.as_raw() <= 2);
        assert_ne!(df.to_string(), "");
    }
    assert_eq!(
        VpuDenormalFlushMode::for_pallas_vpu_generation(TpuGeneration::V2),
        VpuDenormalFlushMode::FlushInputsAndOutputsToPositiveZero
    );
    assert_eq!(
        VpuDenormalFlushMode::for_pallas_vpu_generation(TpuGeneration::V5p),
        VpuDenormalFlushMode::FlushSignPreservingZero
    );
    assert_eq!(
        VpuDenormalFlushMode::for_pallas_vpu_generation(TpuGeneration::V6e),
        VpuDenormalFlushMode::PreserveIeeeSubnormals
    );
    let neg_sub = f32::from_bits(0x8000_0001);
    assert_eq!(
        VpuDenormalFlushMode::PreserveIeeeSubnormals
            .apply_f32(neg_sub)
            .to_bits(),
        0x8000_0001
    );
    assert_eq!(
        VpuDenormalFlushMode::FlushInputsAndOutputsToPositiveZero
            .apply_f32(neg_sub)
            .to_bits(),
        0x0000_0000
    );
    assert_eq!(
        VpuDenormalFlushMode::FlushSignPreservingZero
            .apply_f32(neg_sub)
            .to_bits(),
        0x8000_0000
    );
    assert_eq!(
        VpuDenormalFlushMode::FlushSignPreservingZero.apply_f32(1.5_f32),
        1.5_f32
    );
    assert_eq!(
        VpuDenormalFlushMode::FlushSignPreservingZero
            .apply_f32(-0.0_f32)
            .to_bits(),
        (-0.0_f32).to_bits()
    );

    let ulp = UlpErrorBound::from(1_u32);
    assert_eq!(ulp.as_u32(), 1);
    assert_eq!(u32::from(ulp), 1);
    assert_eq!(ulp.to_string(), "1_ulp");

    let wmark = PmuRingWatermarkSlots::from(512_u32);
    assert_eq!(wmark.as_u32(), 512);
    assert_eq!(u32::from(wmark), 512);
    assert_eq!(wmark.to_string(), "512_ring_slots");

    let pnum = PmuClockScaleNumerator::from(1_000_000_000_u64);
    assert_eq!(
        pnum.as_u64(),
        PmuClockScaleNumerator::PICOS_PER_MILLISECOND.as_u64()
    );
    assert_eq!(u64::from(pnum), 1_000_000_000);
    assert_ne!(pnum.to_string(), "");

    assert!(PmuClockScaleDenominator::try_from(0_u64).is_err());
    assert_eq!(
        PmuClockScaleDenominator(0).cycles_to_picoseconds(
            PmuCycleCount(10),
            PmuClockScaleNumerator::PICOS_PER_MILLISECOND
        ),
        0
    );
    let pden =
        PmuClockScaleDenominator::try_from(1_000_000_u64).unwrap_or(PmuClockScaleDenominator(1));
    assert_eq!(pden.as_u64(), 1_000_000);
    assert_eq!(u64::from(pden), 1_000_000);
    assert_ne!(pden.to_string(), "");
    assert_eq!(
        pden.cycles_to_picoseconds(
            PmuCycleCount(950),
            PmuClockScaleNumerator::PICOS_PER_MILLISECOND
        ),
        950_000
    );
    assert_eq!(
        PmuClockScaleDenominator(1)
            .cycles_to_picoseconds(PmuCycleCount(u64::MAX), PmuClockScaleNumerator(u64::MAX)),
        u64::MAX
    );

    assert_eq!(
        TensorCoreSpatialSplitMode::default(),
        TensorCoreSpatialSplitMode::SingleCoreFullMatrix
    );
    assert_eq!(
        TensorCoreSpatialSplitMode::select_for_contraction(TpuGeneration::V6e, 4096, 4096),
        TensorCoreSpatialSplitMode::SingleCoreFullMatrix
    );
    assert_eq!(
        TensorCoreSpatialSplitMode::select_for_contraction(TpuGeneration::V5p, 128, 128),
        TensorCoreSpatialSplitMode::SingleCoreFullMatrix
    );
    assert_eq!(
        TensorCoreSpatialSplitMode::select_for_contraction(TpuGeneration::V5p, 4096, 2048),
        TensorCoreSpatialSplitMode::DualCoreSplitM
    );
    assert_eq!(
        TensorCoreSpatialSplitMode::select_for_contraction(TpuGeneration::V4, 2048, 4096),
        TensorCoreSpatialSplitMode::DualCoreSplitN
    );
    assert_eq!(
        TensorCoreSpatialSplitMode::select_for_contraction(TpuGeneration::V5p, 128, 512),
        TensorCoreSpatialSplitMode::DualCoreSplitN
    );
    for raw_sm in 0_u8..=3 {
        let sm = TensorCoreSpatialSplitMode::from_raw(raw_sm);
        assert!(sm.as_raw() <= 2);
        assert_ne!(sm.to_string(), "");
    }

    assert_eq!(
        AmxOuterTileGeometry::default().tile_dims_m_n_k(),
        (32, 32, 32)
    );
    assert_eq!(
        AmxOuterTileGeometry::Tile16x32x32HalfM.tile_dims_m_n_k(),
        (16, 32, 32)
    );
    assert_eq!(
        AmxOuterTileGeometry::Tile32x16x32HalfN.tile_dims_m_n_k(),
        (32, 16, 32)
    );
    assert_eq!(
        AmxOuterTileGeometry::Tile64x32x32SoftwarePipelined.tile_dims_m_n_k(),
        (64, 32, 32)
    );
    assert_ne!(AmxOuterTileGeometry::Tile32x32x32FullQuad.to_string(), "");
    assert_eq!(Avx512Bf16Zen4TileShape::default().tile_mr_nr(), (16, 32));
    assert_eq!(
        Avx512Bf16Zen4TileShape::Tile8x32SkinnyM.tile_mr_nr(),
        (8, 32)
    );
    assert_ne!(
        Avx512Bf16Zen4TileShape::Tile16x32ZeroSpillZmm.to_string(),
        ""
    );

    assert!(VfioContainerLeaseFd::new_checked(0, -1, "/tmp/lease.sock").is_err());
    let lfd = VfioContainerLeaseFd::new_checked(0, 11, "/tmp/lease.sock")
        .unwrap_or(VfioContainerLeaseFd(0));
    assert_eq!(lfd.as_raw_fd(), 11);
    assert_eq!(i32::from(lfd), 11);
    assert_eq!(VfioContainerLeaseFd::from(11_i32), lfd);
    assert_eq!(lfd.to_string(), "vfio_lease_fd_11");

    let slep = SiliconLeaseEpoch::from(7_u64);
    assert_eq!(slep.as_u64(), 7);
    assert_eq!(u64::from(slep), 7);
    assert_eq!(SiliconLeaseEpoch::default().as_u64(), 0);
    assert_eq!(slep.to_string(), "silicon_lease_7");

    assert_eq!(
        SiliconClockLeaseMode::default(),
        SiliconClockLeaseMode::DirectKernelOpen
    );
    for raw_lm in 0_u8..=3 {
        let lm = SiliconClockLeaseMode::from_raw(raw_lm);
        assert!(lm.as_raw() <= 2);
        assert_ne!(lm.to_string(), "");
    }

    assert_eq!(
        OcsTopologyClass::default(),
        OcsTopologyClass::SingleHostSubSlice4
    );
    assert_eq!(
        OcsTopologyClass::classify(1, 4, TpuGeneration::V6e),
        OcsTopologyClass::SingleHostSubSlice4
    );
    assert_eq!(
        OcsTopologyClass::classify(4, 16, TpuGeneration::V6e),
        OcsTopologyClass::MultiHost2DTwistedTorus16
    );
    assert_eq!(
        OcsTopologyClass::classify(16, 64, TpuGeneration::V6e),
        OcsTopologyClass::MultiHost3DTwistedTorus64Plus
    );
    assert_eq!(
        OcsTopologyClass::classify(1, 16, TpuGeneration::V5p),
        OcsTopologyClass::MultiHost3DTwistedTorus64Plus
    );
    assert_eq!(
        OcsTopologyClass::classify(4, 16, TpuGeneration::V5p),
        OcsTopologyClass::MultiHost3DTwistedTorus64Plus
    );
    assert_eq!(
        OcsTopologyClass::classify(1, 16, TpuGeneration::V5p),
        OcsTopologyClass::MultiHost3DTwistedTorus64Plus
    );
    assert_ne!(
        OcsTopologyClass::MultiHost3DTwistedTorus64Plus.to_string(),
        ""
    );

    let anchor = XSpaceClockAlignmentAnchorNs::from(1_500_000_i64);
    assert_eq!(anchor.as_i64(), 1_500_000);
    assert_eq!(i64::from(anchor), 1_500_000);
    assert_eq!(XSpaceClockAlignmentAnchorNs::default().as_i64(), 0);
    assert_eq!(anchor.to_string(), "xspace_anchor_1500000ns");

    assert_eq!(BfmmlaRegisterQuadShape::default().tile_mr_nr(), (8, 16));
    assert_eq!(
        BfmmlaRegisterQuadShape::Tile4x16SkinnyM.tile_mr_nr(),
        (4, 16)
    );
    assert_ne!(BfmmlaRegisterQuadShape::Tile8x16ZeroSpill.to_string(), "");

    let ptp_off = PtpClockOffsetNs::from(-120_i64);
    assert_eq!(ptp_off.as_i64(), -120);
    assert_eq!(ptp_off.abs_skew_ns(), 120);
    assert_eq!(i64::from(ptp_off), -120);
    assert_ne!(ptp_off.to_string(), "");
    let ocs_ep = OcsGlobalSyncEpoch::from(9_u64);
    assert_eq!(ocs_ep.as_u64(), 9);
    assert_eq!(u64::from(ocs_ep), 9);
    assert_eq!(ocs_ep.to_string(), "ocs_sync_9");
    let budget = PtpMaxSkewBudgetNs::DEFAULT_POD_BUDGET;
    assert_eq!(budget.as_u64(), 500);
    assert_eq!(u64::from(budget), 500);
    assert_eq!(PtpMaxSkewBudgetNs::from(500_u64), budget);
    assert_ne!(budget.to_string(), "");
    assert!(budget.verify_offset(0, 1, ptp_off, ocs_ep).is_ok());
    assert!(
        budget
            .verify_offset(0, 1, PtpClockOffsetNs(900), ocs_ep)
            .is_err()
    );

    assert!(VirtualSpmdShardCount::new(0).is_err());
    let shards_4 = VirtualSpmdShardCount::new(4).unwrap_or(VirtualSpmdShardCount(1));
    assert_eq!(shards_4.as_u32(), 4);
    assert_eq!(shards_4.as_usize(), 4);
    assert_eq!(u32::from(shards_4), 4);
    assert_eq!(VirtualSpmdShardCount::from(4_u32), shards_4);
    assert_eq!(shards_4.to_string(), "4_virtual_shards");

    let cores_12 = PhysicalCoreCount(12);
    let balanced_3 = SubteamThreadsPerVirtualChip::balanced_for_host(cores_12, shards_4);
    assert_eq!(balanced_3.as_u32(), 3);
    assert_eq!(balanced_3.as_usize(), 3);
    assert_eq!(u32::from(balanced_3), 3);
    assert_eq!(SubteamThreadsPerVirtualChip::from(3_u32), balanced_3);
    assert_eq!(balanced_3.to_string(), "3_threads_per_virtual_chip");
    assert!(balanced_3.fits_physical_cores_without_oversubscription(cores_12, shards_4));
    assert!(
        !SubteamThreadsPerVirtualChip(4)
            .fits_physical_cores_without_oversubscription(cores_12, shards_4)
    );
    assert!(
        SubteamThreadsPerVirtualChip(1).fits_physical_cores_without_oversubscription(
            PhysicalCoreCount(0),
            VirtualSpmdShardCount(1)
        )
    );
    assert_eq!(
        SubteamThreadsPerVirtualChip::balanced_for_host(
            PhysicalCoreCount(0),
            VirtualSpmdShardCount(0)
        )
        .as_u32(),
        1
    );
    assert_eq!(
        SubteamThreadsPerVirtualChip::balanced_for_host(
            PhysicalCoreCount(2),
            VirtualSpmdShardCount(8)
        )
        .as_u32(),
        1
    );
    assert!(SubteamThreadsPerVirtualChip::from_explicit_override(0, cores_12, shards_4).is_err());
    assert!(
        SubteamThreadsPerVirtualChip::from_explicit_override(
            MAX_VIRTUAL_CHIP_THREADS + 1,
            cores_12,
            shards_4
        )
        .is_err()
    );
    assert_eq!(
        SubteamThreadsPerVirtualChip::from_explicit_override(2, cores_12, shards_4),
        Ok(SubteamThreadsPerVirtualChip(2))
    );
}
