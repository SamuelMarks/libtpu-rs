//! Unit tests for memory addresses, byte sizes, `PCIe` BDF slots, P2P flags, and checkpoint spans.

#[allow(clippy::wildcard_imports)]
use super::*;

#[test]
#[allow(clippy::too_many_lines)]
fn test_addresses_sizes_and_pci_primitives() {
    let addr: HbmOffset =
        DeviceAddress::from(0x1000_u64) + DeviceAddress(0x10) - DeviceAddress(0x10);
    assert_eq!(u64::from(addr), 0x1000);
    assert_eq!(addr.to_string(), "0x1000");

    let hva = HostVirtualAddress::from(0x2000_u64) + HostVirtualAddress(8) - HostVirtualAddress(8);
    assert_eq!(u64::from(hva), 0x2000);
    assert_eq!(hva.to_string(), "0x2000");

    let iova: IovaAddr = IovaAddress::from(0x3000_u64) + IovaAddress(8) - IovaAddress(8);
    assert_eq!(u64::from(iova), 0x3000);
    assert_eq!(iova.to_string(), "0x3000");

    let vmem_addr: VmemOffset = VmemAddress::from(0x400_u32) + VmemAddress(4) - VmemAddress(4);
    assert_eq!(u32::from(vmem_addr), 0x400);
    assert_eq!(vmem_addr.to_string(), "0x400");

    let smem_addr: SmemOffset = SmemAddress::from(0x80_u32) + SmemAddress(4) - SmemAddress(4);
    assert_eq!(u32::from(smem_addr), 0x80);
    assert_eq!(smem_addr.to_string(), "0x80");

    let cmem_addr: CmemOffset = CmemAddress::from(0x1000_u32) + CmemAddress(4) - CmemAddress(4);
    assert_eq!(u32::from(cmem_addr), 0x1000);
    assert_eq!(cmem_addr.to_string(), "0x1000");

    let imem_addr = ImemAddress::from(0x2000_u32) + ImemAddress(4) - ImemAddress(4);
    assert_eq!(u32::from(imem_addr), 0x2000);
    assert_eq!(imem_addr.to_string(), "0x2000");

    let scratch_addr = SpmemAddress::from(0x3000_u32) + SpmemAddress(4) - SpmemAddress(4);
    assert_eq!(u32::from(scratch_addr), 0x3000);
    assert_eq!(scratch_addr.to_string(), "0x3000");

    let vm_off = VmOffset::from(0x100_u32) + VmOffset(4) - VmOffset(4);
    assert_eq!(u32::from(vm_off), 0x100);
    assert_eq!(vm_off.to_string(), "0x100");

    let sm_off = SmOffset::from(0x40_u32) + SmOffset(4) - SmOffset(4);
    assert_eq!(u32::from(sm_off), 0x40);
    assert_eq!(sm_off.to_string(), "0x40");

    let b_pc: ImemBundleIndex = BundlePc::from(0x20_u32) + BundlePc(1) - BundlePc(1);
    assert_eq!(u32::from(b_pc), 0x20);
    assert_eq!(b_pc.to_string(), "0x20");

    let bw = BitWidth::from(16_u16) + BitWidth(8) - BitWidth(8);
    assert_eq!(u16::from(bw), 16);
    assert_eq!(bw.to_string(), "16b");

    let sublanes = SublaneCount::from(8_u16) + SublaneCount(2) - SublaneCount(2);
    assert_eq!(u16::from(sublanes), 8);
    assert_eq!(sublanes.to_string(), "8");

    let lanes = LaneCount::from(128_u16) + LaneCount(16) - LaneCount(16);
    assert_eq!(u16::from(lanes), 128);
    assert_eq!(lanes.to_string(), "128");

    let csr_addr = CsrAddress::from(0x3000_u64) + CsrAddress(8) - CsrAddress(8);
    assert_eq!(u64::from(csr_addr), 0x3000);
    assert_eq!(csr_addr.to_string(), "0x3000");

    let mmio: BarOffset = MmioOffset::from(0x400_u64) + MmioOffset(4) - MmioOffset(4);
    assert_eq!(u64::from(mmio), 0x400);
    assert_eq!(mmio.to_string(), "0x400");

    let bsize = ByteSize::from(512_usize) + ByteSize(64) - ByteSize(64);
    assert_eq!(usize::from(bsize), 512);
    assert_eq!(bsize.to_string(), "512");

    let gsize = GranuleSize::from(256_usize) + GranuleSize(16) - GranuleSize(16);
    assert_eq!(usize::from(gsize), 256);
    assert_eq!(gsize.to_string(), "256");

    let align: Alignment =
        AlignmentBytes::from(4096_usize) + AlignmentBytes(16) - AlignmentBytes(16);
    assert_eq!(usize::from(align), 4096);
    assert_eq!(align.to_string(), "4096");

    let dim = DimensionSize::from(128_i64) + DimensionSize(1) - DimensionSize(1);
    assert_eq!(i64::from(dim), 128);
    assert_eq!(dim.to_string(), "128");

    let dim_idx = DimensionIndex::from(2_usize) + DimensionIndex(1) - DimensionIndex(1);
    assert_eq!(usize::from(dim_idx), 2);
    assert_eq!(dim_idx.to_string(), "2");

    let st_sz = StructSize::from(32_usize) + StructSize(8) - StructSize(8);
    assert_eq!(usize::from(st_sz), 32);
    assert_eq!(st_sz.to_string(), "32");

    let bdf = BdfAddress::parse_bdf("0000:00:04.0");
    assert_eq!(bdf, Some(BdfAddress::new(0, 0, 4, 0)));
    assert_eq!(
        BdfAddress::parse_bdf("0000-00-04.0"),
        Some(BdfAddress::new(0, 0, 4, 0))
    );
    assert_eq!(BdfAddress::new(0, 0, 4, 0).to_string(), "0000:00:04.0");
    assert_eq!(BdfAddress::parse_bdf("invalid"), None);
    assert_eq!(BdfAddress::parse_bdf("0000:00"), None);
    assert_eq!(BdfAddress::parse_bdf("0000:00:04"), None);
    assert_eq!(BdfAddress::parse_bdf("zzzz:00:04.0"), None);
    assert_eq!(BdfAddress::parse_bdf("0000:zz:04.0"), None);
    assert_eq!(BdfAddress::parse_bdf("0000:00:zz.0"), None);
    assert_eq!(BdfAddress::parse_bdf("0000:00:04.z"), None);

    let bdf_slot: PciBdfSlot = BdfAddress::new(0, 0, 4, 0);
    let bdf_alias: PciBdfAddress = bdf_slot;
    assert_eq!(bdf_alias.device, 4);

    let pci_revision = PciRevisionId::from(1_u8) + PciRevisionId(1) - PciRevisionId(1);
    assert_eq!(u8::from(pci_revision), 1);
    assert_eq!(pci_revision.to_string(), "0x01");

    let bar = BarIndex::from(2_u32) + BarIndex(1) - BarIndex(1);
    assert_eq!(u32::from(bar), 2);
    assert_eq!(bar.to_string(), "2");

    let pt_idx = PageTableIndex::from(7_u32) + PageTableIndex(1) - PageTableIndex(1);
    assert_eq!(u32::from(pt_idx), 7);
    assert_eq!(pt_idx.to_string(), "7");

    let irq_vec = InterruptVector::from(3_u32) + InterruptVector(1) - InterruptVector(1);
    assert_eq!(u32::from(irq_vec), 3);
    assert_eq!(irq_vec.to_string(), "3");

    let fd = FileDescriptor::from(3_i32);
    assert_eq!(i32::from(fd), 3);
    assert_eq!(fd.to_string(), "3");

    let efd = EventFdHandle::from(4_i32);
    assert_eq!(i32::from(efd), 4);
    assert_eq!(efd.to_string(), "4");

    let dmabuf = DmaBufFd::from(5_i32);
    assert_eq!(i32::from(dmabuf), 5);
    assert_eq!(dmabuf.to_string(), "5");

    let ioctl_cmd = IoctlCommand::from(0x4020_dc08_u64);
    assert_eq!(u64::from(ioctl_cmd), 0x4020_dc08);
    assert_eq!(ioctl_cmd.to_string(), "0x4020dc08");

    let vendor_id = PciVendorId::from(0x1ae0_u16);
    assert_eq!(u16::from(vendor_id), 0x1ae0);
    assert_eq!(vendor_id.to_string(), "0x1ae0");

    let pci_dev_id = PciDeviceId::from(0x006f_u16);
    assert_eq!(u16::from(pci_dev_id), 0x006f);
    assert_eq!(pci_dev_id.to_string(), "0x006f");

    let iommu = IommuGroupId::from(12_u32);
    assert_eq!(u32::from(iommu), 12);
    assert_eq!(iommu.to_string(), "12");

    let hbm_addr: HbmAddress = DeviceAddress::from(0x1000_u64);
    assert_eq!(u64::from(hbm_addr), 0x1000);

    let vbo = VmemByteOffset::from(0x800_u64) + VmemByteOffset(16) - VmemByteOffset(16);
    assert_eq!(u64::from(vbo), 0x800);
    assert_eq!(vbo.to_string(), "0x800");
    assert_eq!(
        vbo.checked_add(VmemByteOffset(16))
            .and_then(|x| x.checked_sub(VmemByteOffset(16))),
        Ok(vbo)
    );
    assert!(
        VmemByteOffset(u64::MAX)
            .checked_add(VmemByteOffset(1))
            .is_err()
    );
    assert!(VmemByteOffset(0).checked_sub(VmemByteOffset(1)).is_err());

    let sbo = SmemByteOffset::from(0x100_u64) + SmemByteOffset(8) - SmemByteOffset(8);
    assert_eq!(u64::from(sbo), 0x100);
    assert_eq!(sbo.to_string(), "0x100");
    assert_eq!(
        sbo.checked_add(SmemByteOffset(8))
            .and_then(|x| x.checked_sub(SmemByteOffset(8))),
        Ok(sbo)
    );
    assert!(
        SmemByteOffset(u64::MAX)
            .checked_add(SmemByteOffset(1))
            .is_err()
    );
    assert!(SmemByteOffset(0).checked_sub(SmemByteOffset(1)).is_err());

    let cbo = CmemByteOffset::from(0x2000_u64) + CmemByteOffset(32) - CmemByteOffset(32);
    assert_eq!(u64::from(cbo), 0x2000);
    assert_eq!(cbo.to_string(), "0x2000");
    assert_eq!(
        cbo.checked_add(CmemByteOffset(32))
            .and_then(|x| x.checked_sub(CmemByteOffset(32))),
        Ok(cbo)
    );
    assert!(
        CmemByteOffset(u64::MAX)
            .checked_add(CmemByteOffset(1))
            .is_err()
    );
    assert!(CmemByteOffset(0).checked_sub(CmemByteOffset(1)).is_err());

    let hbo: HbmByteOffset = DeviceAddress::from(0x4000_u64);
    assert_eq!(u64::from(hbo), 0x4000);

    let ipc: ImemBundlePc = BundlePc::from(7_u32);
    assert_eq!(u32::from(ipc), 7);

    let smask = SublaneMask::from(0xFF_u8) + SublaneMask(0) - SublaneMask(0);
    assert_eq!(u8::from(smask), 0xFF);
    assert_eq!(smask.to_string(), "0xff");

    assert_eq!(VmemAddress::new_aligned(10, 1024), Ok(VmemAddress(256)));
    assert!(VmemAddress::new_aligned(2048, 1024).is_err());
    assert_eq!(
        VmemByteOffset::new_aligned(300, 1024),
        Ok(VmemByteOffset(512))
    );
    assert!(VmemByteOffset::new_aligned(2048, 1024).is_err());

    let pcie_bdf = PcieDomainBusDevFn::parse_bdf("0001:03:04.2");
    assert_eq!(pcie_bdf, PcieDomainBusDevFn::new_checked(1, 3, 4, 2));
    if let Ok(pb) = pcie_bdf {
        assert_eq!(
            (pb.domain(), pb.bus(), pb.device(), pb.function()),
            (1, 3, 4, 2)
        );
        assert_eq!(pb.to_string(), "0001:03:04.2");
        assert_eq!(u32::from(pb), pb.0);
        assert_eq!(
            PcieDomainBusDevFn::from(pb.0) + PcieDomainBusDevFn(0) - PcieDomainBusDevFn(0),
            pb
        );
    }
    assert!(PcieDomainBusDevFn::new_checked(0, 0, 32, 0).is_err());
    assert!(PcieDomainBusDevFn::new_checked(0, 0, 0, 8).is_err());
    assert!(PcieDomainBusDevFn::parse_bdf("bad").is_err());

    let vendor_id: PcieVendorId = PciVendorId(0x1ae0);
    let device_id: PcieDeviceId = PciDeviceId(0x006f);
    let sp_mem: SpMemAddress = SpmemAddress(0x400);
    let imem_pc: ImemPc = BundlePc(12);
    assert_eq!(
        (vendor_id.0, device_id.0, sp_mem.0, imem_pc.0),
        (0x1ae0, 0x006f, 0x400, 12)
    );

    assert_eq!(
        DeviceAddress(10).checked_add(DeviceAddress(5)),
        Ok(DeviceAddress(15))
    );
    assert!(
        DeviceAddress(u64::MAX)
            .checked_add(DeviceAddress(1))
            .is_err()
    );
    assert_eq!(
        DeviceAddress(10).checked_sub(DeviceAddress(5)),
        Ok(DeviceAddress(5))
    );
    assert!(DeviceAddress(0).checked_sub(DeviceAddress(1)).is_err());

    assert_eq!(
        HostVirtualAddress(2).checked_add(HostVirtualAddress(3)),
        Ok(HostVirtualAddress(5))
    );
    assert!(
        HostVirtualAddress(u64::MAX)
            .checked_add(HostVirtualAddress(1))
            .is_err()
    );
    assert_eq!(
        HostVirtualAddress(5).checked_sub(HostVirtualAddress(3)),
        Ok(HostVirtualAddress(2))
    );
    assert!(
        HostVirtualAddress(0)
            .checked_sub(HostVirtualAddress(1))
            .is_err()
    );

    assert_eq!(
        IovaAddress(2).checked_add(IovaAddress(3)),
        Ok(IovaAddress(5))
    );
    assert!(IovaAddress(u64::MAX).checked_add(IovaAddress(1)).is_err());
    assert_eq!(
        IovaAddress(5).checked_sub(IovaAddress(3)),
        Ok(IovaAddress(2))
    );
    assert!(IovaAddress(0).checked_sub(IovaAddress(1)).is_err());

    assert_eq!(
        VmemAddress(2).checked_add(VmemAddress(3)),
        Ok(VmemAddress(5))
    );
    assert!(VmemAddress(u32::MAX).checked_add(VmemAddress(1)).is_err());
    assert_eq!(
        VmemAddress(5).checked_sub(VmemAddress(3)),
        Ok(VmemAddress(2))
    );
    assert!(VmemAddress(0).checked_sub(VmemAddress(1)).is_err());

    assert_eq!(
        SmemAddress(2).checked_add(SmemAddress(3)),
        Ok(SmemAddress(5))
    );
    assert!(SmemAddress(u32::MAX).checked_add(SmemAddress(1)).is_err());
    assert_eq!(
        SmemAddress(5).checked_sub(SmemAddress(3)),
        Ok(SmemAddress(2))
    );
    assert!(SmemAddress(0).checked_sub(SmemAddress(1)).is_err());

    assert_eq!(
        CmemAddress(2).checked_add(CmemAddress(3)),
        Ok(CmemAddress(5))
    );
    assert!(CmemAddress(u32::MAX).checked_add(CmemAddress(1)).is_err());
    assert_eq!(
        CmemAddress(5).checked_sub(CmemAddress(3)),
        Ok(CmemAddress(2))
    );
    assert!(CmemAddress(0).checked_sub(CmemAddress(1)).is_err());

    assert_eq!(
        ImemAddress(2).checked_add(ImemAddress(3)),
        Ok(ImemAddress(5))
    );
    assert!(ImemAddress(u32::MAX).checked_add(ImemAddress(1)).is_err());
    assert_eq!(
        ImemAddress(5).checked_sub(ImemAddress(3)),
        Ok(ImemAddress(2))
    );
    assert!(ImemAddress(0).checked_sub(ImemAddress(1)).is_err());

    assert_eq!(
        SpmemAddress(2).checked_add(SpmemAddress(3)),
        Ok(SpmemAddress(5))
    );
    assert!(SpmemAddress(u32::MAX).checked_add(SpmemAddress(1)).is_err());
    assert_eq!(
        SpmemAddress(5).checked_sub(SpmemAddress(3)),
        Ok(SpmemAddress(2))
    );
    assert!(SpmemAddress(0).checked_sub(SpmemAddress(1)).is_err());

    assert_eq!(BundlePc(2).checked_add(BundlePc(3)), Ok(BundlePc(5)));
    assert!(BundlePc(u32::MAX).checked_add(BundlePc(1)).is_err());
    assert_eq!(BundlePc(5).checked_sub(BundlePc(3)), Ok(BundlePc(2)));
    assert!(BundlePc(0).checked_sub(BundlePc(1)).is_err());

    assert_eq!(
        SublaneCount(2).checked_add(SublaneCount(3)),
        Ok(SublaneCount(5))
    );
    assert!(SublaneCount(u16::MAX).checked_add(SublaneCount(1)).is_err());
    assert_eq!(
        SublaneCount(5).checked_sub(SublaneCount(3)),
        Ok(SublaneCount(2))
    );
    assert!(SublaneCount(0).checked_sub(SublaneCount(1)).is_err());

    assert_eq!(LaneCount(2).checked_add(LaneCount(3)), Ok(LaneCount(5)));
    assert!(LaneCount(u16::MAX).checked_add(LaneCount(1)).is_err());
    assert_eq!(LaneCount(5).checked_sub(LaneCount(3)), Ok(LaneCount(2)));
    assert!(LaneCount(0).checked_sub(LaneCount(1)).is_err());

    assert_eq!(CsrAddress(2).checked_add(CsrAddress(3)), Ok(CsrAddress(5)));
    assert!(CsrAddress(u64::MAX).checked_add(CsrAddress(1)).is_err());
    assert_eq!(CsrAddress(5).checked_sub(CsrAddress(3)), Ok(CsrAddress(2)));
    assert!(CsrAddress(0).checked_sub(CsrAddress(1)).is_err());

    assert_eq!(MmioOffset(2).checked_add(MmioOffset(3)), Ok(MmioOffset(5)));
    assert!(MmioOffset(u64::MAX).checked_add(MmioOffset(1)).is_err());
    assert_eq!(MmioOffset(5).checked_sub(MmioOffset(3)), Ok(MmioOffset(2)));
    assert!(MmioOffset(0).checked_sub(MmioOffset(1)).is_err());

    assert_eq!(ByteSize(2).checked_add(ByteSize(3)), Ok(ByteSize(5)));
    assert!(ByteSize(usize::MAX).checked_add(ByteSize(1)).is_err());
    assert_eq!(ByteSize(5).checked_sub(ByteSize(3)), Ok(ByteSize(2)));
    assert!(ByteSize(0).checked_sub(ByteSize(1)).is_err());

    assert_eq!(BarIndex(2).checked_add(BarIndex(1)), Ok(BarIndex(3)));
    assert!(BarIndex(u32::MAX).checked_add(BarIndex(1)).is_err());
    assert_eq!(BarIndex(3).checked_sub(BarIndex(1)), Ok(BarIndex(2)));
    assert!(BarIndex(0).checked_sub(BarIndex(1)).is_err());

    assert_eq!(
        PcieDomainBusDevFn(2).checked_add(PcieDomainBusDevFn(1)),
        Ok(PcieDomainBusDevFn(3))
    );
    assert!(
        PcieDomainBusDevFn(u32::MAX)
            .checked_add(PcieDomainBusDevFn(1))
            .is_err()
    );
    assert_eq!(
        PcieDomainBusDevFn(3).checked_sub(PcieDomainBusDevFn(1)),
        Ok(PcieDomainBusDevFn(2))
    );
    assert!(
        PcieDomainBusDevFn(0)
            .checked_sub(PcieDomainBusDevFn(1))
            .is_err()
    );

    assert!(ExternalPjrtLibraryPath::from_env_value("   ").is_none());
    let ext_p = ExternalPjrtLibraryPath::from_env_value(" /tmp/custom_pjrt.so ");
    assert!(ext_p.is_some());
    if let Some(valid_ext) = ext_p {
        assert_eq!(
            valid_ext.as_path(),
            std::path::Path::new("/tmp/custom_pjrt.so")
        );
        assert_eq!(valid_ext.to_string(), "/tmp/custom_pjrt.so");
        assert_ne!(format!("{valid_ext:?}"), "");
        assert!(valid_ext.points_to_same_file(std::path::Path::new("/tmp/custom_pjrt.so")));
        assert!(!valid_ext.points_to_same_file(std::path::Path::new("/tmp/other_pjrt.so")));
        let cargo_manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
        if let Some(real_ext) =
            ExternalPjrtLibraryPath::from_env_value(&cargo_manifest.to_string_lossy())
        {
            assert!(real_ext.points_to_same_file(&cargo_manifest));
        }
    }
    assert!(ExternalPjrtLibraryPath::same_file_identity(
        Some((1, 42)),
        Some((1, 42)),
        std::path::Path::new("/a"),
        std::path::Path::new("/b"),
    ));
    assert!(!ExternalPjrtLibraryPath::same_file_identity(
        Some((1, 42)),
        Some((1, 99)),
        std::path::Path::new("/a"),
        std::path::Path::new("/a"),
    ));
    assert!(ExternalPjrtLibraryPath::same_file_identity(
        None,
        Some((1, 42)),
        std::path::Path::new("/same"),
        std::path::Path::new("/same"),
    ));

    assert_eq!(HugepageSizeKind::default(), HugepageSizeKind::Standard4KiB);
    for (raw_hp, expected_bytes) in [
        (0_u8, 4 * 1024),
        (1_u8, 2 * 1024 * 1024),
        (2_u8, 2 * 1024 * 1024),
        (3_u8, 1024 * 1024 * 1024),
        (9_u8, 1024 * 1024 * 1024),
    ] {
        let hp = HugepageSizeKind::from_raw(raw_hp);
        assert!(hp.as_raw() <= 3);
        assert_eq!(hp.byte_size(), expected_bytes);
        assert_ne!(hp.to_string(), "");
        assert_ne!(format!("{hp:?}"), "");
    }

    assert!(StagingStripeBytes::new(0).is_err());
    assert!(StagingStripeBytes::new(5000).is_err());
    let stripe = StagingStripeBytes::new(2 * 1024 * 1024).unwrap_or(StagingStripeBytes(4 * 1024));
    assert_eq!(stripe.as_usize(), 2 * 1024 * 1024);
    assert_eq!(usize::from(stripe), 2 * 1024 * 1024);
    assert_eq!(StagingStripeBytes::from(2 * 1024 * 1024_usize), stripe);
    assert_ne!(stripe.to_string(), "");

    assert_eq!(
        HostBufferPinMode::default(),
        HostBufferPinMode::ParallelHugepagePinned
    );
    for raw_pm in 0_u8..=3 {
        let pm = HostBufferPinMode::from_raw(raw_pm);
        assert!(pm.as_raw() <= 2);
        assert_ne!(pm.to_string(), "");
        assert_ne!(format!("{pm:?}"), "");
    }

    let bar2_off = Bar2PinnedApertureOffset::from(BAR2_HUGEPAGE_ALIGNMENT_BYTES)
        + Bar2PinnedApertureOffset(0)
        - Bar2PinnedApertureOffset(0);
    assert!(bar2_off.is_hugepage_aligned());
    assert!(!Bar2PinnedApertureOffset(4096).is_hugepage_aligned());
    assert_eq!(bar2_off.as_u64(), BAR2_HUGEPAGE_ALIGNMENT_BYTES);
    assert_eq!(u64::from(bar2_off), BAR2_HUGEPAGE_ALIGNMENT_BYTES);
    assert_ne!(bar2_off.to_string(), "");
    assert_eq!(
        Bar2PinnedApertureOffset(2).checked_add(Bar2PinnedApertureOffset(3)),
        Ok(Bar2PinnedApertureOffset(5))
    );
    assert!(
        Bar2PinnedApertureOffset(u64::MAX)
            .checked_add(Bar2PinnedApertureOffset(1))
            .is_err()
    );
    assert_eq!(
        Bar2PinnedApertureOffset(5).checked_sub(Bar2PinnedApertureOffset(3)),
        Ok(Bar2PinnedApertureOffset(2))
    );
    assert!(
        Bar2PinnedApertureOffset(0)
            .checked_sub(Bar2PinnedApertureOffset(1))
            .is_err()
    );

    let vfio_flags = VfioDmaMapFlags::READ_WRITE | VfioDmaMapFlags::P2P_BAR_PEER;
    assert!(vfio_flags.contains(VfioDmaMapFlags::READ));
    assert!(vfio_flags.contains(VfioDmaMapFlags::WRITE));
    assert!(vfio_flags.contains(VfioDmaMapFlags::P2P_BAR_PEER));

    assert_eq!(NumaNodeMask::from_node_id(-1).as_u64(), 0);
    assert_eq!(NumaNodeMask::from_node_id(64).as_u64(), 0);
    let nmask = NumaNodeMask::from_node_id(1);
    assert!(nmask.contains_node(1));
    assert!(!nmask.contains_node(0));
    assert!(!nmask.contains_node(64));
    assert_eq!(u64::from(nmask), 2);
    assert_eq!(NumaNodeMask::from(2_u64), nmask);
    assert_ne!(nmask.to_string(), "");

    assert_eq!(
        NumaMemoryPolicyKind::default(),
        NumaMemoryPolicyKind::DefaultLocal
    );
    for raw_np in 0_u8..=3 {
        let np = NumaMemoryPolicyKind::from_raw(raw_np);
        assert!(np.as_raw() <= 2);
        assert_ne!(np.to_string(), "");
        assert_ne!(format!("{np:?}"), "");
    }

    assert!(NvmeDirectBlockOffset::new_block_aligned(512).is_err());
    let nvme_off = NvmeDirectBlockOffset::new_block_aligned(8192)
        .unwrap_or(NvmeDirectBlockOffset(0))
        + NvmeDirectBlockOffset(4096)
        - NvmeDirectBlockOffset(4096);
    assert_eq!(nvme_off.as_u64(), 8192);
    assert_eq!(u64::from(nvme_off), 8192);
    assert_eq!(NvmeDirectBlockOffset::from(8192_u64), nvme_off);
    assert_ne!(nvme_off.to_string(), "");

    let uslot = IoUringFixedBufferSlot::from(5_u16);
    assert_eq!(uslot.as_u16(), 5);
    assert_eq!(u16::from(uslot), 5);
    assert_eq!(uslot.to_string(), "uring_buf_5");

    let db_flags = DmaBufPeerAttachmentFlags::BAR2_EXPORT
        | DmaBufPeerAttachmentFlags::NVME_P2P_READ
        | DmaBufPeerAttachmentFlags::RDMA_NIC_MR
        | DmaBufPeerAttachmentFlags::IOMMU_COHERENT;
    assert!(db_flags.contains(DmaBufPeerAttachmentFlags::NVME_P2P_READ));
    assert!(db_flags.contains(DmaBufPeerAttachmentFlags::RDMA_NIC_MR));

    assert_eq!(
        PcieP2pDistanceClass::default(),
        PcieP2pDistanceClass::CrossSocketHostBounceRequired
    );
    assert!(PcieP2pDistanceClass::SamePciSwitchAcsCleared.supports_direct_bar2_p2p());
    assert!(PcieP2pDistanceClass::SameRootComplexPeer.supports_direct_bar2_p2p());
    assert!(!PcieP2pDistanceClass::CrossSocketHostBounceRequired.supports_direct_bar2_p2p());
    for raw_p2p in 0_u8..=3 {
        let cls = PcieP2pDistanceClass::from_raw(raw_p2p);
        assert!(cls.as_raw() <= 2);
        assert_ne!(cls.to_string(), "");
    }
    assert!(DmaBufFd::new_valid(-1).is_err());
    assert_eq!(DmaBufFd::new_valid(7).map(DmaBufFd::as_raw_fd), Ok(7));

    assert!(PcieAcsCapabilityFlags::empty().permits_direct_switch_p2p());
    assert!(PcieAcsCapabilityFlags::SOURCE_VALIDATION.permits_direct_switch_p2p());
    assert!(!PcieAcsCapabilityFlags::P2P_REQUEST_REDIRECT.permits_direct_switch_p2p());
    assert!(
        (PcieAcsCapabilityFlags::P2P_REQUEST_REDIRECT
            | PcieAcsCapabilityFlags::DIRECT_TRANSLATED_P2P)
            .permits_direct_switch_p2p()
    );

    let cmb = NvmeCmbBarOffset::from(0x4000_u64) + NvmeCmbBarOffset(16) - NvmeCmbBarOffset(16);
    assert_eq!(cmb.as_u64(), 0x4000);
    assert_eq!(u64::from(cmb), 0x4000);
    assert_eq!(cmb.to_string(), "nvme_cmb+0x4000");

    assert!(IoUringQueueDepth::new(0).is_err());
    assert!(IoUringQueueDepth::new(3).is_err());
    assert!(IoUringQueueDepth::new(8192).is_err());
    let qd = IoUringQueueDepth::new(64).unwrap_or(IoUringQueueDepth(1));
    assert_eq!(qd.as_u16(), 64);
    assert_eq!(u16::from(qd), 64);
    assert_eq!(IoUringQueueDepth::from(64_u16), qd);
    assert_eq!(qd.to_string(), "uring_qd_64");

    assert_eq!(IoUringPollMode::default(), IoUringPollMode::InterruptDriven);
    for raw_pm in 0_u8..=3 {
        let pm = IoUringPollMode::from_raw(raw_pm);
        assert!(pm.as_raw() <= 2);
        assert_ne!(pm.to_string(), "");
    }

    assert!(SafetensorsHeaderByteLen::new_checked("bad.safetensors", 0).is_err());
    assert!(
        SafetensorsHeaderByteLen::new_checked(
            "bad.safetensors",
            SafetensorsHeaderByteLen::MAX_HEADER_BYTES + 1
        )
        .is_err()
    );
    let shdr = SafetensorsHeaderByteLen::new_checked("ok.safetensors", 256)
        .unwrap_or(SafetensorsHeaderByteLen(1));
    assert_eq!(shdr.as_u64(), 256);
    assert_eq!(u64::from(shdr), 256);
    assert_eq!(SafetensorsHeaderByteLen::from(256_u64), shdr);
    assert_ne!(shdr.to_string(), "");

    assert!(
        CheckpointTensorByteSpan::new_checked("ok.safetensors", shdr, "w", 64, 32, 128).is_err()
    );
    assert!(
        CheckpointTensorByteSpan::new_checked("ok.safetensors", shdr, "w", 0, 256, 128).is_err()
    );
    let span = CheckpointTensorByteSpan::new_checked("ok.safetensors", shdr, "w", 0, 128, 128)
        .unwrap_or(CheckpointTensorByteSpan { start: 0, end: 0 });
    assert_eq!(span.byte_len(), 128);
    assert_eq!(span.to_string(), "[0..128)");

    assert_eq!(
        CheckpointShardPlacementSpec::default(),
        CheckpointShardPlacementSpec::ReplicatedAllChips
    );
    for raw_sp in 0_u8..=3 {
        let sp = CheckpointShardPlacementSpec::from_raw(raw_sp);
        assert!(sp.as_raw() <= 2);
        assert_ne!(sp.to_string(), "");
    }

    let lk = IbverbsLkey::from(0x1234_5678_u32);
    let rk = IbverbsRkey::from(0x8765_4321_u32);
    assert_eq!(lk.as_u32(), 0x1234_5678);
    assert_eq!(u32::from(lk), 0x1234_5678);
    assert_eq!(IbverbsLkey::default().as_u32(), 0);
    assert_ne!(lk.to_string(), "");
    assert_eq!(rk.as_u32(), 0x8765_4321);
    assert_eq!(u32::from(rk), 0x8765_4321);
    assert_eq!(IbverbsRkey::default().as_u32(), 0);
    assert_ne!(rk.to_string(), "");

    let rdma_acc = RdmaDmaBufAccessFlags::LOCAL_WRITE
        | RdmaDmaBufAccessFlags::REMOTE_WRITE
        | RdmaDmaBufAccessFlags::REMOTE_READ
        | RdmaDmaBufAccessFlags::RELAXED_ORDERING;
    assert!(rdma_acc.contains(RdmaDmaBufAccessFlags::RELAXED_ORDERING));
    assert!(RdmaDmaBufAccessFlags::default().is_empty());

    assert_eq!(
        Bar2WriteCombineMode::default(),
        Bar2WriteCombineMode::NonTemporalSimdStream64B
    );
    for raw_wc in 0_u8..=2 {
        let wc = Bar2WriteCombineMode::from_raw(raw_wc);
        assert!(wc.as_raw() <= 1);
        assert_ne!(wc.to_string(), "");
    }

    let ocdbt_root =
        OcdbtBtreeRootOffset::from(4096_u64) + OcdbtBtreeRootOffset(64) - OcdbtBtreeRootOffset(64);
    assert_eq!(ocdbt_root.as_u64(), 4096);
    assert_eq!(u64::from(ocdbt_root), 4096);
    assert_eq!(OcdbtBtreeRootOffset::default().as_u64(), 0);
    assert_eq!(ocdbt_root.to_string(), "ocdbt_root+0x1000");

    assert!(OcdbtChunkByteSpan::new_checked("m", "w", 0, u64::MAX, 4, 1024).is_err());
    assert!(OcdbtChunkByteSpan::new_checked("m", "w", 0, 16, 0, 1024).is_err());
    assert!(OcdbtChunkByteSpan::new_checked("m", "w", 0, 512, 1024, 1024).is_err());
    let ospan =
        OcdbtChunkByteSpan::new_checked("m", "w", 0, 64, 128, 1024).unwrap_or(OcdbtChunkByteSpan {
            offset: 0,
            length: 0,
        });
    assert_eq!(ospan.end_offset(), 192);
    assert_eq!(ospan.to_string(), "ocdbt_chunk[64..+128)");

    assert!(ZarrV3ChunkGridShape::new_checked("m", "w", 0, 16).is_err());
    assert!(ZarrV3ChunkGridShape::new_checked("m", "w", 16, 0).is_err());
    assert!(ZarrV3ChunkGridShape::new_checked("m", "w", usize::MAX, 2).is_err());
    let zgrid =
        ZarrV3ChunkGridShape::new_checked("m", "w", 64, 128).unwrap_or(ZarrV3ChunkGridShape {
            chunk_rows: 1,
            chunk_cols: 1,
        });
    assert_eq!(zgrid.elements_per_chunk(), 8192);
    assert_eq!(zgrid.to_string(), "zarr_chunk(64x128)");

    assert!(EmulatedHbmQuotaBytes::UNLIMITED.is_unlimited());
    assert_eq!(EmulatedHbmQuotaBytes::default().as_bytes(), 0);
    assert!(EmulatedHbmQuotaBytes::from_mib(0).is_err());
    assert!(EmulatedHbmQuotaBytes::from_mib(16_777_217).is_err());
    let quota_256 = EmulatedHbmQuotaBytes::from_mib(256).unwrap_or_default();
    assert!(!quota_256.is_unlimited());
    assert_eq!(quota_256.as_bytes(), 256 * 1024 * 1024);
    assert_eq!(quota_256.to_mib_ceil(), 256);
    assert_eq!(u64::from(quota_256), 256 * 1024 * 1024);
    assert_eq!(
        EmulatedHbmQuotaBytes::from(256_u64 * 1024 * 1024),
        quota_256
    );
    assert_eq!(
        (quota_256 + EmulatedHbmQuotaBytes(64) - EmulatedHbmQuotaBytes(64)).as_bytes(),
        256 * 1024 * 1024
    );
    assert!(quota_256.checked_add(EmulatedHbmQuotaBytes(64)).is_ok());
    assert!(
        EmulatedHbmQuotaBytes(u64::MAX)
            .checked_add(EmulatedHbmQuotaBytes(1))
            .is_err()
    );
    assert!(quota_256.checked_sub(EmulatedHbmQuotaBytes(64)).is_ok());
    assert!(
        EmulatedHbmQuotaBytes(0)
            .checked_sub(EmulatedHbmQuotaBytes(1))
            .is_err()
    );
    assert_ne!(quota_256.to_string(), "");
    assert_eq!(
        quota_256.checked_reserve(0, "v5e", 128 * 1024 * 1024, 64 * 1024 * 1024),
        Ok(192 * 1024 * 1024)
    );
    assert!(
        quota_256
            .checked_reserve(0, "v5e", 200 * 1024 * 1024, 64 * 1024 * 1024)
            .is_err()
    );
    assert!(quota_256.checked_reserve(0, "v5e", u64::MAX, 16).is_err());
    assert_eq!(
        EmulatedHbmQuotaBytes::UNLIMITED.checked_reserve(0, "v5e", 512 * 1024 * 1024, 1024),
        Ok(512 * 1024 * 1024 + 1024)
    );
    assert_eq!(EmulatedHbmQuotaBytes::release(1024, 256), 768);
    assert_eq!(EmulatedHbmQuotaBytes::release(256, 1024), 0);
    for tpu_gen in [
        crate::types::TpuGeneration::V2,
        crate::types::TpuGeneration::V3,
        crate::types::TpuGeneration::V4,
        crate::types::TpuGeneration::V4Lite,
        crate::types::TpuGeneration::V5e,
        crate::types::TpuGeneration::V5p,
        crate::types::TpuGeneration::V6e,
        crate::types::TpuGeneration::V7x,
    ] {
        let gen_quota = EmulatedHbmQuotaBytes::for_generation(tpu_gen);
        assert_eq!(gen_quota.as_bytes(), tpu_gen.hbm_bytes_per_device());
    }
}
