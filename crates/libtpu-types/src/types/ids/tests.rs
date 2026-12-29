//! Unit tests for strongly-typed hardware, compiler, ABI version, and pod identifier newtypes.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use crate::types::ChipCoordinates;

#[test]
#[allow(clippy::too_many_lines)]
fn test_identifier_newtypes() {
    let dev = DeviceId::from(3_u32) + DeviceId(1) - DeviceId(1);
    assert_eq!(u32::from(dev), 3);
    assert_eq!(dev.to_string(), "3");

    let chip = ChipId::from(1_u32) + ChipId(1) - ChipId(1);
    assert_eq!(u32::from(chip), 1);
    assert_eq!(chip.to_string(), "1");

    let core = CoreId::from(0_u32) + CoreId(1) - CoreId(1);
    assert_eq!(u32::from(core), 0);
    assert_eq!(core.to_string(), "0");

    let core_idx = CoreIndex::from(1_u8) + CoreIndex(1) - CoreIndex(1);
    assert_eq!(u8::from(core_idx), 1);
    assert_eq!(core_idx.to_string(), "1");

    let sc_id = SparseCoreId::from(2_u32) + SparseCoreId(1) - SparseCoreId(1);
    assert_eq!(u32::from(sc_id), 2);
    assert_eq!(sc_id.to_string(), "2");

    let host = HostId::from(2_u32) + HostId(1) - HostId(1);
    assert_eq!(u32::from(host), 2);
    assert_eq!(host.to_string(), "2");

    let proc_idx = ProcessIndex::from(0_i32) + ProcessIndex(1) - ProcessIndex(1);
    assert_eq!(i32::from(proc_idx), 0);
    assert_eq!(proc_idx.to_string(), "0");

    let slice_id = SliceId::from(0_u32) + SliceId(1) - SliceId(1);
    assert_eq!(u32::from(slice_id), 0);
    assert_eq!(slice_id.to_string(), "0");

    let rep = ReplicaId::from(0_u32) + ReplicaId(1) - ReplicaId(1);
    assert_eq!(u32::from(rep), 0);
    assert_eq!(rep.to_string(), "0");

    let part = PartitionId::from(1_u32) + PartitionId(1) - PartitionId(1);
    assert_eq!(u32::from(part), 1);
    assert_eq!(part.to_string(), "1");

    let launch_id = LaunchId::from(7_i32) + LaunchId(1) - LaunchId(1);
    assert_eq!(i32::from(launch_id), 7);
    assert_eq!(launch_id.to_string(), "7");

    let hw_id = LocalHardwareId::from(1_i32) + LocalHardwareId(1) - LocalHardwareId(1);
    assert_eq!(i32::from(hw_id), 1);
    assert_eq!(hw_id.to_string(), "1");

    let mem_id = MemorySpaceId::from(4_i32) + MemorySpaceId(1) - MemorySpaceId(1);
    assert_eq!(i32::from(mem_id), 4);
    assert_eq!(mem_id.to_string(), "4");

    let sf_val = SyncFlagValue::from(15_u32) + SyncFlagValue(1) - SyncFlagValue(1);
    assert_eq!(u32::from(sf_val), 15);
    assert_eq!(sf_val.to_string(), "15");

    let sem_id = SemaphoreId::from(6_u32) + SemaphoreId(1) - SemaphoreId(1);
    assert_eq!(u32::from(sem_id), 6);
    assert_eq!(sem_id.to_string(), "6");

    let sflag = SyncFlagId::from(7_u32) + SyncFlagId(1) - SyncFlagId(1);
    assert_eq!(u32::from(sflag), 7);
    assert_eq!(sflag.to_string(), "7");

    let sf16 = SflagId::from(12_u16) + SflagId(1) - SflagId(1);
    assert_eq!(u16::from(sf16), 12);
    assert_eq!(sf16.to_string(), "sf12");

    let ov_id = OverlayId::from(5_u32) + OverlayId(1) - OverlayId(1);
    assert_eq!(u32::from(ov_id), 5);
    assert_eq!(ov_id.to_string(), "5");

    let cont_id = ContinuationId::from(99_u64) + ContinuationId(1) - ContinuationId(1);
    assert_eq!(u64::from(cont_id), 99);
    assert_eq!(cont_id.to_string(), "99");

    let run_id = RunId::from(1001_u64) + RunId(1) - RunId(1);
    assert_eq!(u64::from(run_id), 1001);
    assert_eq!(run_id.to_string(), "1001");

    let traceme_id = TraceMeContextId::from(77_i64) + TraceMeContextId(1) - TraceMeContextId(1);
    assert_eq!(i64::from(traceme_id), 77);
    assert_eq!(traceme_id.to_string(), "77");

    let abi_ver = AbiVersionNumber::from(163_u64) + AbiVersionNumber(1) - AbiVersionNumber(1);
    assert_eq!(u64::from(abi_ver), 163);
    assert_eq!(abi_ver.to_string(), "163");

    let buf_id = BufferId::from(10_u64) + BufferId(1) - BufferId(1);
    assert_eq!(u64::from(buf_id), 10);
    assert_eq!(buf_id.to_string(), "10");

    let exec_id = ExecutableId::from(11_u64) + ExecutableId(1) - ExecutableId(1);
    assert_eq!(u64::from(exec_id), 11);
    assert_eq!(exec_id.to_string(), "11");

    let ev_id = EventId::from(12_u64) + EventId(1) - EventId(1);
    assert_eq!(u64::from(ev_id), 12);
    assert_eq!(ev_id.to_string(), "12");

    let ctx_id = ContextId::from(13_u64) + ContextId(1) - ContextId(1);
    assert_eq!(u64::from(ctx_id), 13);
    assert_eq!(ctx_id.to_string(), "13");

    let stream_id = StreamId::from(14_u64) + StreamId(1) - StreamId(1);
    assert_eq!(u64::from(stream_id), 14);
    assert_eq!(stream_id.to_string(), "14");

    let tm_id = TransferManagerId::from(15_u64) + TransferManagerId(1) - TransferManagerId(1);
    assert_eq!(u64::from(tm_id), 15);
    assert_eq!(tm_id.to_string(), "15");

    let cb_id = CallbackId::from(16_u64) + CallbackId(1) - CallbackId(1);
    assert_eq!(u64::from(cb_id), 16);
    assert_eq!(cb_id.to_string(), "16");

    let communicator_id = CommunicatorId::from(17_u64) + CommunicatorId(1) - CommunicatorId(1);
    assert_eq!(u64::from(communicator_id), 17);
    assert_eq!(communicator_id.to_string(), "17");

    let compiler_id = CompilerId::from(18_u64) + CompilerId(1) - CompilerId(1);
    assert_eq!(u64::from(compiler_id), 18);
    assert_eq!(compiler_id.to_string(), "18");

    let xform_id = TransformId::from(19_u64) + TransformId(1) - TransformId(1);
    assert_eq!(u64::from(xform_id), 19);
    assert_eq!(xform_id.to_string(), "19");

    let req_id = RequestId::from(20_i64) + RequestId(1) - RequestId(1);
    assert_eq!(i64::from(req_id), 20);
    assert_eq!(req_id.to_string(), "20");

    let seed = OrdinalSeed::from(21_u64) + OrdinalSeed(1) - OrdinalSeed(1);
    assert_eq!(u64::from(seed), 21);
    assert_eq!(seed.to_string(), "21");

    let chan_id = ChannelId::from(5_i64) + ChannelId(1) - ChannelId(1);
    assert_eq!(i64::from(chan_id), 5);
    assert_eq!(chan_id.to_string(), "5");

    let win_id = WindowId::from(9_u32) + WindowId(1) - WindowId(1);
    assert_eq!(u32::from(win_id), 9);
    assert_eq!(win_id.to_string(), "9");

    let inc_id = IncarnationId::from(42_i64) + IncarnationId(1) - IncarnationId(1);
    assert_eq!(i64::from(inc_id), 42);
    assert_eq!(inc_id.to_string(), "42");

    let gchip = GlobalChipId::from(100_u64) + GlobalChipId(1) - GlobalChipId(1);
    assert_eq!(u64::from(gchip), 100);
    assert_eq!(gchip.to_string(), "100");

    let bar_id = BarrierId::from(200_u64) + BarrierId(1) - BarrierId(1);
    assert_eq!(u64::from(bar_id), 200);
    assert_eq!(bar_id.to_string(), "200");

    let sreg = SregIndex::from(2_u8) + SregIndex(1) - SregIndex(1);
    assert_eq!(u8::from(sreg), 2);
    assert_eq!(sreg.to_string(), "s2");

    let vreg = VregIndex::from(4_u8) + VregIndex(1) - VregIndex(1);
    assert_eq!(u8::from(vreg), 4);
    assert_eq!(vreg.to_string(), "v4");

    let preg = PregIndex::from(1_u8) + PregIndex(1) - PregIndex(1);
    assert_eq!(u8::from(preg), 1);
    assert_eq!(preg.to_string(), "p1");

    let mask_reg_idx: VmaskIndex = VmregIndex::from(3_u8) + VmregIndex(1) - VmregIndex(1);
    assert_eq!(u8::from(mask_reg_idx), 3);
    assert_eq!(mask_reg_idx.to_string(), "vm3");

    let acc_reg = MatmulAccIndex::from(2_u8) + MatmulAccIndex(1) - MatmulAccIndex(1);
    assert_eq!(u8::from(acc_reg), 2);
    assert_eq!(acc_reg.to_string(), "acc2");

    let vmask = VmaskBits::from(0xff_u8);
    assert_eq!(u8::from(vmask), 0xff);
    assert_eq!(vmask.to_string(), "0xff");

    let ssa_id = SsaValueId::from(5_u32) + SsaValueId(1) - SsaValueId(1);
    assert_eq!(u32::from(ssa_id), 5);
    assert_eq!(ssa_id.to_string(), "%5");

    let blk_id = BlockId::from(0_u32) + BlockId(1) - BlockId(1);
    assert_eq!(u32::from(blk_id), 0);
    assert_eq!(blk_id.to_string(), "^bb0");

    let region_ident = RegionId::from(2_u32) + RegionId(1) - RegionId(1);
    assert_eq!(u32::from(region_ident), 2);
    assert_eq!(region_ident.to_string(), "region#2");

    let slot_id = LogicalSlotId::from(5_usize) + LogicalSlotId(1) - LogicalSlotId(1);
    assert_eq!(usize::from(slot_id), 5);
    assert_eq!(slot_id.to_string(), "slot#5");
    let pv: PhysicalVregId = VregIndex(3);
    let ps: PhysicalSregId = SregIndex(2);
    let pp: PhysicalPregId = VmregIndex(1);
    let gm: GmrAccumId = MatmulAccIndex(0);
    let pm: PhysicalMregId = MatmulAccIndex(1);
    let sf: SyncFlagIndex = SyncFlagId(7);
    assert_eq!((pv.0, ps.0, pp.0, gm.0, pm.0, sf.0), (3, 2, 1, 0, 1, 7));

    let vs: VirtualSlotId = LogicalSlotId(9);
    let vr: VirtualRegId = LogicalSlotId(10);
    assert_eq!((vs.0, vr.0), (9, 10));

    let ring_idx = DmaRingIndex::from(3_u32) + DmaRingIndex(1) - DmaRingIndex(1);
    assert_eq!(u32::from(ring_idx), 3);
    assert_eq!(ring_idx.to_string(), "ring[3]");

    let imem_off = ImemOffset::from(64_u32) + ImemOffset(64) - ImemOffset(64);
    assert_eq!(u32::from(imem_off), 64);
    assert_eq!(imem_off.to_string(), "0x40");

    assert_eq!(SregIndex::new_checked(31), Ok(SregIndex(31)));
    assert!(SregIndex::new_checked(32).is_err());

    assert_eq!(
        VregIndex::new_for_generation(31, TpuGeneration::V4),
        Ok(VregIndex(31))
    );
    assert!(VregIndex::new_for_generation(32, TpuGeneration::V4).is_err());
    assert_eq!(
        VregIndex::new_for_generation(63, TpuGeneration::V6e),
        Ok(VregIndex(63))
    );
    assert!(VregIndex::new_for_generation(64, TpuGeneration::V6e).is_err());

    assert_eq!(PregIndex::new_checked(15), Ok(PregIndex(15)));
    assert!(PregIndex::new_checked(16).is_err());

    assert_eq!(VmregIndex::new_checked(7), Ok(VmregIndex(7)));
    assert!(VmregIndex::new_checked(8).is_err());

    assert_eq!(MatmulAccIndex::new_checked(3), Ok(MatmulAccIndex(3)));
    assert!(MatmulAccIndex::new_checked(4).is_err());

    let tid = TaskId::from(3_i32) + TaskId(1) - TaskId(1);
    assert_eq!(i32::from(tid), 3);
    assert_eq!(tid.to_string(), "3");
    let mreg: MregIndex = MatmulAccIndex(2);
    let pred_reg: PredRegIndex = PregIndex(4);
    assert_eq!((mreg.0, pred_reg.0), (2, 4));

    assert_eq!(CoreId(1).checked_add(CoreId(2)), Ok(CoreId(3)));
    assert!(CoreId(u32::MAX).checked_add(CoreId(1)).is_err());
    assert_eq!(CoreId(3).checked_sub(CoreId(2)), Ok(CoreId(1)));
    assert!(CoreId(0).checked_sub(CoreId(1)).is_err());

    assert_eq!(ChipId(1).checked_add(ChipId(2)), Ok(ChipId(3)));
    assert!(ChipId(u32::MAX).checked_add(ChipId(1)).is_err());
    assert_eq!(ChipId(3).checked_sub(ChipId(2)), Ok(ChipId(1)));
    assert!(ChipId(0).checked_sub(ChipId(1)).is_err());

    assert_eq!(HostId(1).checked_add(HostId(2)), Ok(HostId(3)));
    assert!(HostId(u32::MAX).checked_add(HostId(1)).is_err());
    assert_eq!(HostId(3).checked_sub(HostId(2)), Ok(HostId(1)));
    assert!(HostId(0).checked_sub(HostId(1)).is_err());

    assert_eq!(SliceId(1).checked_add(SliceId(2)), Ok(SliceId(3)));
    assert!(SliceId(u32::MAX).checked_add(SliceId(1)).is_err());
    assert_eq!(SliceId(3).checked_sub(SliceId(2)), Ok(SliceId(1)));
    assert!(SliceId(0).checked_sub(SliceId(1)).is_err());

    assert_eq!(TaskId(1).checked_add(TaskId(2)), Ok(TaskId(3)));
    assert!(TaskId(i32::MAX).checked_add(TaskId(1)).is_err());
    assert_eq!(TaskId(3).checked_sub(TaskId(2)), Ok(TaskId(1)));
    assert!(TaskId(i32::MIN).checked_sub(TaskId(1)).is_err());

    assert_eq!(
        CommunicatorId(1).checked_add(CommunicatorId(2)),
        Ok(CommunicatorId(3))
    );
    assert!(
        CommunicatorId(u64::MAX)
            .checked_add(CommunicatorId(1))
            .is_err()
    );
    assert_eq!(
        CommunicatorId(3).checked_sub(CommunicatorId(2)),
        Ok(CommunicatorId(1))
    );
    assert!(CommunicatorId(0).checked_sub(CommunicatorId(1)).is_err());

    assert_eq!(ChannelId(1).checked_add(ChannelId(2)), Ok(ChannelId(3)));
    assert!(ChannelId(i64::MAX).checked_add(ChannelId(1)).is_err());
    assert_eq!(ChannelId(3).checked_sub(ChannelId(2)), Ok(ChannelId(1)));
    assert!(ChannelId(i64::MIN).checked_sub(ChannelId(1)).is_err());

    assert_eq!(SyncFlagId(1).checked_add(SyncFlagId(2)), Ok(SyncFlagId(3)));
    assert!(SyncFlagId(u32::MAX).checked_add(SyncFlagId(1)).is_err());
    assert_eq!(SyncFlagId(3).checked_sub(SyncFlagId(2)), Ok(SyncFlagId(1)));
    assert!(SyncFlagId(0).checked_sub(SyncFlagId(1)).is_err());

    assert_eq!(SregIndex(1).checked_add(SregIndex(2)), Ok(SregIndex(3)));
    assert!(SregIndex(u8::MAX).checked_add(SregIndex(1)).is_err());
    assert_eq!(SregIndex(3).checked_sub(SregIndex(2)), Ok(SregIndex(1)));
    assert!(SregIndex(0).checked_sub(SregIndex(1)).is_err());

    assert_eq!(VregIndex(1).checked_add(VregIndex(2)), Ok(VregIndex(3)));
    assert!(VregIndex(u8::MAX).checked_add(VregIndex(1)).is_err());
    assert_eq!(VregIndex(3).checked_sub(VregIndex(2)), Ok(VregIndex(1)));
    assert!(VregIndex(0).checked_sub(VregIndex(1)).is_err());

    assert_eq!(PregIndex(1).checked_add(PregIndex(2)), Ok(PregIndex(3)));
    assert!(PregIndex(u8::MAX).checked_add(PregIndex(1)).is_err());
    assert_eq!(PregIndex(3).checked_sub(PregIndex(2)), Ok(PregIndex(1)));
    assert!(PregIndex(0).checked_sub(PregIndex(1)).is_err());

    assert_eq!(
        MatmulAccIndex(1).checked_add(MatmulAccIndex(2)),
        Ok(MatmulAccIndex(3))
    );
    assert!(
        MatmulAccIndex(u8::MAX)
            .checked_add(MatmulAccIndex(1))
            .is_err()
    );
    assert_eq!(
        MatmulAccIndex(3).checked_sub(MatmulAccIndex(2)),
        Ok(MatmulAccIndex(1))
    );
    assert!(MatmulAccIndex(0).checked_sub(MatmulAccIndex(1)).is_err());

    let feat_id = TpuRuntimeAbiFeatureId::from(0x10_u32);
    let feat_ver = TpuRuntimeAbiFeatureVersion::from(131_077_u32);
    assert_eq!(u32::from(feat_id), 0x10);
    assert_eq!(u32::from(feat_ver), 131_077);
    assert_eq!(feat_id.to_string(), "0x10");
    assert_eq!(feat_ver.to_string(), "131077");
    assert_ne!(format!("{feat_id:?}:{feat_ver:?}"), "");

    let pjrt_v = PjrtApiVersion::new(0, 119);
    assert_eq!(pjrt_v, PjrtApiVersion::V0_119);
    assert_eq!(pjrt_v.to_string(), "0.119");
    assert_eq!(PjrtApiVersion::parse(" 0.119 "), Ok(PjrtApiVersion::V0_119));
    assert!(PjrtApiVersion::parse("119").is_err());
    assert!(PjrtApiVersion::parse("x.119").is_err());
    assert!(PjrtApiVersion::parse("0.y").is_err());
    assert!(PjrtApiVersion::V0_119.is_compatible_with_host(PjrtApiVersion::V0_117));
    assert!(PjrtApiVersion::V0_119.is_compatible_with_host(PjrtApiVersion::V0_119));
    assert!(!PjrtApiVersion::V0_119.is_compatible_with_host(PjrtApiVersion::new(0, 53)));
    assert!(!PjrtApiVersion::V0_119.is_compatible_with_host(PjrtApiVersion::new(0, 120)));
    assert!(!PjrtApiVersion::V0_119.is_compatible_with_host(PjrtApiVersion::new(1, 119)));
    assert_eq!(PjrtApiVersion::CURRENT, PjrtApiVersion::V0_120);
    assert_eq!(PjrtApiVersion::V0_120.to_string(), "0.120");
    assert!(PjrtApiVersion::V0_120.is_compatible_with_host(PjrtApiVersion::V0_116));
    assert!(PjrtApiVersion::V0_120.is_compatible_with_host(PjrtApiVersion::V0_119));
    assert!(PjrtApiVersion::V0_120.is_compatible_with_host(PjrtApiVersion::V0_120));

    assert_eq!(LibTpuReleaseVersion::V0_0_53_1.to_string(), "0.0.53.1");
    assert_eq!(LibTpuReleaseVersion::V0_0_53_2.to_string(), "0.0.53.2");
    assert_eq!(LibTpuReleaseVersion::V0_0_53_3.to_string(), "0.0.53.3");
    assert_eq!(LibTpuReleaseVersion::V0_0_54.to_string(), "0.0.54");
    assert_eq!(LibTpuReleaseVersion::V0_0_55.to_string(), "0.0.55");
    assert_eq!(LibTpuReleaseVersion::CURRENT, LibTpuReleaseVersion::V0_0_55);
    assert!(LibTpuReleaseVersion::V0_0_55 > LibTpuReleaseVersion::V0_0_54);
    assert!(LibTpuReleaseVersion::V0_0_54 > LibTpuReleaseVersion::V0_0_53_3);
    assert_eq!(
        LibTpuReleaseVersion::parse("0.0.53.3"),
        Ok(LibTpuReleaseVersion::V0_0_53_3)
    );
    assert_eq!(
        LibTpuReleaseVersion::parse("0.0.55"),
        Ok(LibTpuReleaseVersion::V0_0_55)
    );
    assert_eq!(
        LibTpuReleaseVersion::parse("0.0.53.2"),
        Ok(LibTpuReleaseVersion::V0_0_53_2)
    );
    assert_eq!(
        LibTpuReleaseVersion::parse("0.0.54"),
        Ok(LibTpuReleaseVersion::V0_0_54)
    );
    assert!(LibTpuReleaseVersion::parse("0.0").is_err());
    assert!(LibTpuReleaseVersion::parse("0.0.x").is_err());
    assert!(LibTpuReleaseVersion::parse("0.0.53.x").is_err());
    assert!(LibTpuReleaseVersion::parse("0.0.54.1.2").is_err());
    assert_ne!(
        format!(
            "{:?}:{:?}",
            PjrtApiVersion::V0_119,
            LibTpuReleaseVersion::V0_0_54
        ),
        ""
    );

    let p_idx = ParameterSlotIndex::from(2_u32);
    let o_idx = OutputSlotIndex::from(1_u32);
    assert_eq!(p_idx.as_usize(), 2);
    assert_eq!(o_idx.as_usize(), 1);
    assert_eq!(u32::from(p_idx), 2);
    assert_eq!(u32::from(o_idx), 1);
    assert_eq!(
        p_idx.checked_add(ParameterSlotIndex(1)),
        Ok(ParameterSlotIndex(3))
    );
    assert!(
        ParameterSlotIndex(u32::MAX)
            .checked_add(ParameterSlotIndex(1))
            .is_err()
    );
    assert_eq!(
        p_idx.checked_sub(ParameterSlotIndex(1)),
        Ok(ParameterSlotIndex(1))
    );
    assert!(
        ParameterSlotIndex(0)
            .checked_sub(ParameterSlotIndex(1))
            .is_err()
    );
    assert_eq!(
        o_idx.checked_add(OutputSlotIndex(2)),
        Ok(OutputSlotIndex(3))
    );
    assert!(
        OutputSlotIndex(u32::MAX)
            .checked_add(OutputSlotIndex(1))
            .is_err()
    );
    assert_eq!(
        o_idx.checked_sub(OutputSlotIndex(1)),
        Ok(OutputSlotIndex(0))
    );
    assert!(OutputSlotIndex(0).checked_sub(OutputSlotIndex(1)).is_err());

    let pair = BufferDonationPair::new(p_idx, o_idx, true);
    assert!(pair.must_alias);
    assert_eq!(pair.to_string(), "param_2 -> out_1 (must_alias=true)");
    assert_ne!(format!("{pair:?}"), "");

    let epoch = CollectiveBarrierEpoch::from(9_u64);
    assert_eq!(u64::from(epoch.next_wrapping()), 10);
    assert_eq!(
        epoch.checked_add(CollectiveBarrierEpoch(1)),
        Ok(CollectiveBarrierEpoch(10))
    );
    assert!(
        CollectiveBarrierEpoch(u64::MAX)
            .checked_add(CollectiveBarrierEpoch(1))
            .is_err()
    );
    assert_eq!(
        epoch.checked_sub(CollectiveBarrierEpoch(4)),
        Ok(CollectiveBarrierEpoch(5))
    );
    assert!(
        CollectiveBarrierEpoch(0)
            .checked_sub(CollectiveBarrierEpoch(1))
            .is_err()
    );
    assert_eq!(epoch.to_string(), "epoch_9");

    let ici_ep = IciRingEpochId::from(41_u64);
    assert_eq!(ici_ep.checked_next(), Ok(IciRingEpochId(42)));
    assert!(IciRingEpochId(u64::MAX).checked_next().is_err());
    assert_eq!(u64::from(ici_ep), 41);
    assert_eq!(IciRingEpochId(5) + IciRingEpochId(2), IciRingEpochId(7));
    assert_eq!(IciRingEpochId(5) - IciRingEpochId(2), IciRingEpochId(3));
    assert_eq!(ici_ep.to_string(), "ici_epoch_41");

    let r_target = RemoteSyncFlagTarget::new(ChipId(2), SyncFlagId(7));
    assert_eq!(r_target.peer_chip, ChipId(2));
    assert_eq!(r_target.flag, SyncFlagId(7));
    assert_eq!(r_target.to_string(), "chip_2:sflag_7");
    assert_ne!(format!("{r_target:?}"), "");

    let htok = HibMailboxAuthToken::from(0xCAFE_BABE_u64);
    assert_eq!(htok.as_u64(), 0xCAFE_BABE);
    assert_eq!(u64::from(htok), 0xCAFE_BABE);
    assert_ne!(htok.to_string(), "");

    assert!(AmxTileRegIndex::new(8).is_err());
    let treg = AmxTileRegIndex::new(7).unwrap_or(AmxTileRegIndex(0));
    assert_eq!(treg.as_u8(), 7);
    assert_eq!(u8::from(treg), 7);
    assert_eq!(AmxTileRegIndex::from(7_u8), treg);
    assert_eq!(treg.to_string(), "tmm7");

    assert!(TcScOverlapSemaphorePair::new(SyncFlagId(3), SyncFlagId(3)).is_err());
    let sem = TcScOverlapSemaphorePair::new(SyncFlagId(2), SyncFlagId(5)).unwrap_or(
        TcScOverlapSemaphorePair {
            tc_ready_flag: SyncFlagId(0),
            sc_done_flag: SyncFlagId(1),
        },
    );
    assert_eq!(sem.tc_ready_flag, SyncFlagId(2));
    assert_eq!(sem.sc_done_flag, SyncFlagId(5));
    assert_ne!(sem.to_string(), "");

    let pod_coord =
        MultiSlicePodCoordinate::new(SliceId(1), HostId(4), ChipCoordinates::new(2, 3, 1));
    assert_eq!(pod_coord.slice_id, SliceId(1));
    assert_eq!(pod_coord.host_id, HostId(4));
    assert_eq!(pod_coord.to_string(), "slice_1:host_4:(2, 3, 1)");

    let q_head = HibCommandQueueHead::from(4_u32) + HibCommandQueueHead(2) - HibCommandQueueHead(1);
    let q_tail = HibCommandQueueTail::from(8_u32) + HibCommandQueueTail(1) - HibCommandQueueTail(1);
    let db_epoch = HibDoorbellEpoch::from(100_u64) + HibDoorbellEpoch(5) - HibDoorbellEpoch(5);
    assert_eq!(q_head.as_u32(), 5);
    assert_eq!(u32::from(q_head), 5);
    assert_eq!(q_head.to_string(), "hib_head_5");
    assert_eq!(q_tail.as_u32(), 8);
    assert_eq!(u32::from(q_tail), 8);
    assert_eq!(q_tail.to_string(), "hib_tail_8");
    assert_eq!(db_epoch.as_u64(), 100);
    assert_eq!(u64::from(db_epoch), 100);
    assert_eq!(db_epoch.to_string(), "hib_epoch_100");

    let h_rank = PodSliceHostRank::from(3_u32) + PodSliceHostRank(1) - PodSliceHostRank(1);
    assert_eq!(h_rank.as_u32(), 3);
    assert_eq!(u32::from(h_rank), 3);
    assert_eq!(PodSliceHostRank::default().as_u32(), 0);
    assert_eq!(h_rank.to_string(), "pod_host_rank_3");

    let p_bytes = PodCollectivePayloadBytes::from(16_777_216_u64) + PodCollectivePayloadBytes(64)
        - PodCollectivePayloadBytes(64);
    assert_eq!(p_bytes.as_u64(), 16_777_216);
    assert_eq!(u64::from(p_bytes), 16_777_216);
    assert_eq!(PodCollectivePayloadBytes::default().as_u64(), 0);
    assert_eq!(p_bytes.to_string(), "16777216_pod_bytes");
}
