//! Unit tests for runtime, PJRT, DMA, collective, precision, and optimizer enumerations.

#[allow(clippy::wildcard_imports)]
use super::*;
use crate::types::HostBufferPinMode;
use crate::types::element::ElementType;

#[test]
#[allow(clippy::too_many_lines)]
fn test_runtime_and_memory_enums() {
    assert_eq!(ReductionKind::Sum.as_raw(), 0);
    assert_eq!(TilingSpec::Tile8x128, TilingKind::Tile8x128);
    assert_eq!(
        IciRoutingStrategy::DimensionOrder,
        RoutingStrategy::DimensionOrder
    );

    for tk in [
        TilingKind::Linear,
        TilingKind::Tile8x128,
        TilingKind::Tile2x4x128,
        TilingKind::CustomTile,
    ] {
        let tk_copy = tk;
        assert_eq!(tk, tk_copy);
        assert_ne!(tk.to_string(), "");
        assert_ne!(format!("{tk:?}"), "");
    }

    for raw in 0..=3 {
        let op = CollectiveReductionOp::from_raw(raw);
        assert!(op.is_ok());
        if let Ok(o) = op {
            assert_eq!(o.as_raw(), raw);
            assert_ne!(o.to_string(), "");
            assert_ne!(format!("{o:?}"), "");
        }
    }
    assert!(CollectiveReductionOp::from_raw(9).is_err());

    for hcmd_raw in 0..=8_i32 {
        let parsed = HostCommandOpcode::try_from(hcmd_raw);
        assert!(parsed.is_ok());
        if let Ok(op) = parsed {
            assert_eq!(i32::from(op), hcmd_raw);
            assert_ne!(op.to_string(), "");
            assert_ne!(format!("{op:?}"), "");
        }
    }
    assert!(HostCommandOpcode::try_from(999_i32).is_err());

    for raw_dir in 0..=3_u32 {
        let dir = DmaDirection::try_from(raw_dir);
        assert!(dir.is_ok());
        if let Ok(d) = dir {
            assert_eq!(u32::from(d), raw_dir);
            assert_ne!(d.to_string(), "");
            assert_ne!(format!("{d:?}"), "");
        }
    }
    assert!(DmaDirection::try_from(99_u32).is_err());

    let kinds = [
        (MemoryKind::DeviceHbm, "device", 0),
        (MemoryKind::PinnedHost, "pinned_host", 1),
        (MemoryKind::UnpinnedHost, "unpinned_host", 2),
        (MemoryKind::Vmem, "vmem", 3),
        (MemoryKind::Smem, "smem", 4),
        (MemoryKind::Cmem, "cmem", 5),
    ];
    for (k, s, id) in kinds {
        let alias_kind: MemorySpaceKind = k;
        assert_eq!(alias_kind.as_str(), s);
        assert_eq!(k.kind_id(), id);
        assert_eq!(i32::from(k), id);
        assert_eq!(MemoryKind::try_from(id).ok(), Some(k));
        assert_eq!(k.to_string(), s);
        assert_ne!(format!("{k:?}"), "");
    }

    let misc_enums = format!(
        "{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{:?}:{:?}:{:?}:{:?}:{:?}:{:?}:{:?}:{:?}:{:?}:{:?}:{:?}:{:?}",
        MemoryLayoutType::Tiled,
        MemoryLayoutType::Strides,
        HostBufferSemantics::ImmutableOnlyDuringCall,
        PjrtExtensionType::Profiler,
        PjrtValueType::String,
        CollectiveOpKind::AllReduce,
        RoutingStrategy::DimensionOrder,
        MegascaleTransportType::DcnTcp,
        CompilationPhase::HloVerification,
        BufferState::Allocated,
        ExecutableState::Loaded,
        ProfilerState::Idle,
        EmbeddingEnginePhase::Finalized,
        MemoryLayoutType::Tiled,
        HostBufferSemantics::MutableZeroCopy,
        PjrtExtensionType::XlaTransform,
        PjrtValueType::Bool,
        CollectiveOpKind::AllToAll,
        RoutingStrategy::Adaptive,
        MegascaleTransportType::IciOptical,
        CompilationPhase::BinarySerialization,
        BufferState::Deleted,
        ExecutableState::Deleted,
        ProfilerState::Recording,
    );
    assert_ne!(misc_enums, "");

    for raw in 0_u8..=7 {
        let mode = MxuPrecisionMode::from_raw(raw);
        assert!(mode.as_raw() <= 6);
        assert_ne!(mode.to_string(), "");
        assert_ne!(format!("{mode:?}"), "");
    }
    assert_eq!(MxuPrecisionMode::default(), MxuPrecisionMode::Bf16);

    for raw in 0_u8..=12 {
        let op = DmaOpcode::from_raw(raw);
        assert!(op.as_raw() <= 11);
        assert_ne!(op.to_string(), "");
        assert_ne!(format!("{op:?}"), "");
    }
    assert_eq!(DmaOpcode::default(), DmaOpcode::Noop);

    for raw in 0_u8..=5 {
        let color = MemorySpaceColor::from_raw(raw);
        assert!(color.as_raw() <= 4);
        assert_ne!(color.to_string(), "");
        assert_ne!(format!("{color:?}"), "");
    }
    assert_eq!(MemorySpaceColor::default(), MemorySpaceColor::Hbm);

    for raw in 0_u8..=10 {
        let sop = ScalarAluOpcode::from_raw(raw);
        assert!(sop.as_raw() <= 9);
        assert_ne!(sop.to_string(), "");
        assert_ne!(format!("{sop:?}"), "");
    }
    assert_eq!(ScalarAluOpcode::default(), ScalarAluOpcode::Noop);

    for cop in [
        CoordinationOpcode::default(),
        CoordinationOpcode::Heartbeat,
        CoordinationOpcode::WaitForAllTasks,
        CoordinationOpcode::ShutdownTask,
        CoordinationOpcode::ResetTask,
        CoordinationOpcode::ReportErrorToTask,
        CoordinationOpcode::ReportErrorToService,
        CoordinationOpcode::GetTaskState,
        CoordinationOpcode::InsertKeyValue,
        CoordinationOpcode::GetKeyValue,
        CoordinationOpcode::TryGetKeyValue,
        CoordinationOpcode::GetKeyValueDir,
        CoordinationOpcode::IncrementKeyValue,
        CoordinationOpcode::DeleteKeyValue,
        CoordinationOpcode::Barrier,
        CoordinationOpcode::CancelBarrier,
        CoordinationOpcode::GetAliveTasks,
        CoordinationOpcode::PollForError,
    ] {
        let alias: CoordinationMethodId = cop;
        assert_eq!(alias, cop);
        assert_ne!(cop.to_string(), "");
        assert_ne!(format!("{cop:?}"), "");
    }

    assert_eq!(PrecisionMode::default(), PrecisionMode::DefaultBf16);
    assert_eq!(
        PrecisionMode::from_xla_precision_proto(0, ElementType::F32),
        PrecisionMode::DefaultBf16
    );
    assert_eq!(
        PrecisionMode::from_xla_precision_proto(1, ElementType::F32),
        PrecisionMode::HighBf16ThreePass
    );
    assert_eq!(
        PrecisionMode::from_xla_precision_proto(2, ElementType::F32),
        PrecisionMode::HighestF32
    );
    assert_eq!(
        PrecisionMode::from_xla_precision_proto(0, ElementType::F64),
        PrecisionMode::ExactF64
    );
    assert_eq!(
        PrecisionMode::from_xla_precision_proto(0, ElementType::C128),
        PrecisionMode::ExactF64
    );
    assert_eq!(
        PrecisionMode::from_stablehlo_attr("DEFAULT", ElementType::F32).ok(),
        Some(PrecisionMode::DefaultBf16)
    );
    assert_eq!(
        PrecisionMode::from_stablehlo_attr("high", ElementType::F32).ok(),
        Some(PrecisionMode::HighBf16ThreePass)
    );
    assert_eq!(
        PrecisionMode::from_stablehlo_attr("HIGHEST", ElementType::F32).ok(),
        Some(PrecisionMode::HighestF32)
    );
    assert_eq!(
        PrecisionMode::from_stablehlo_attr("EXACT_F64", ElementType::F32).ok(),
        Some(PrecisionMode::ExactF64)
    );
    assert_eq!(
        PrecisionMode::from_stablehlo_attr("DEFAULT", ElementType::F64).ok(),
        Some(PrecisionMode::ExactF64)
    );
    assert!(PrecisionMode::from_stablehlo_attr("BOGUS", ElementType::F32).is_err());
    assert_eq!(
        PrecisionMode::from_xla_precision_config(&[], 0, ElementType::F64),
        PrecisionMode::ExactF64
    );
    assert_eq!(
        PrecisionMode::from_xla_precision_config(&[2], 6, ElementType::F32),
        PrecisionMode::DefaultBf16
    );
    assert_eq!(
        PrecisionMode::from_xla_precision_config(&[0], 7, ElementType::F32),
        PrecisionMode::HighBf16ThreePass
    );
    assert_eq!(
        PrecisionMode::from_xla_precision_config(&[0], 11, ElementType::F32),
        PrecisionMode::HighestF32
    );
    assert_eq!(
        PrecisionMode::from_xla_precision_config(&[0], 12, ElementType::F32),
        PrecisionMode::ExactF64
    );
    assert_eq!(
        PrecisionMode::from_xla_precision_config(&[0, 1], 0, ElementType::F32),
        PrecisionMode::HighBf16ThreePass
    );
    for pm in [
        PrecisionMode::DefaultBf16,
        PrecisionMode::HighBf16ThreePass,
        PrecisionMode::HighestF32,
        PrecisionMode::ExactF64,
    ] {
        assert!(pm.as_raw() <= 3);
        assert_ne!(pm.to_string(), "");
        assert_ne!(format!("{pm:?}"), "");
    }

    assert_eq!(FusionKind::default(), FusionKind::LoopElementwise);
    for raw_fk in 0_u8..=6 {
        let fk = FusionKind::from_raw(raw_fk);
        assert!(fk.as_raw() <= 5);
        assert_ne!(fk.to_string(), "");
        assert_ne!(format!("{fk:?}"), "");
    }

    let fid = FusionRegionId::from(0_u32);
    let fid_next = fid.checked_next();
    assert_eq!(fid_next.ok(), Some(FusionRegionId(1)));
    assert_eq!(u32::from(FusionRegionId(7)), 7);
    assert_eq!(FusionRegionId(2) + FusionRegionId(3), FusionRegionId(5));
    assert_eq!(FusionRegionId(5) - FusionRegionId(2), FusionRegionId(3));
    assert_eq!(fid.to_string(), "fusion_0");
    assert_ne!(format!("{fid:?}"), "");
    assert!(FusionRegionId(u32::MAX).checked_next().is_err());

    assert_eq!(DebugCallbackEventKind::ALL.len(), 14);
    assert_eq!(
        DebugCallbackEventKind::default(),
        DebugCallbackEventKind::BoundsCheckFail
    );
    for kind in DebugCallbackEventKind::ALL {
        let flag = kind.flag_name();
        assert_eq!(DebugCallbackEventKind::from_flag_name(flag), Ok(kind));
        assert_eq!(kind.to_string(), flag);
        assert_ne!(format!("{kind:?}"), "");
    }
    assert!(DebugCallbackEventKind::from_flag_name("is_unknown_event").is_err());

    assert_eq!(AttentionMaskKind::default(), AttentionMaskKind::Unmasked);
    for mask in [
        AttentionMaskKind::Unmasked,
        AttentionMaskKind::CausalLowerTriangular,
        AttentionMaskKind::SlidingWindow { window_size: 128 },
        AttentionMaskKind::ExplicitBooleanMask,
    ] {
        assert_ne!(mask.to_string(), "");
        assert_ne!(format!("{mask:?}"), "");
    }

    assert!(GqaHeadRatio::new(0, 2).is_err());
    assert!(GqaHeadRatio::new(8, 0).is_err());
    assert!(GqaHeadRatio::new(8, 3).is_err());
    assert!(GqaHeadRatio::new(usize::from(u16::MAX) + 2, 1).is_err());
    let gqa = GqaHeadRatio::new(8, 2).unwrap_or(GqaHeadRatio(1));
    assert_eq!(gqa.as_usize(), 4);
    assert_eq!(u16::from(gqa), 4);
    assert_eq!(GqaHeadRatio::from(4_u16), gqa);
    assert_eq!(gqa.to_string(), "4:1");

    for (fp8_kind, et) in [
        (Fp8FormatKind::E4M3Fn, ElementType::F8E4M3Fn),
        (Fp8FormatKind::E5M2, ElementType::F8E5M2),
        (Fp8FormatKind::E4M3FnUz, ElementType::F8E4M3Fnuz),
        (Fp8FormatKind::E5M2FnUz, ElementType::F8E5M2Fnuz),
        (Fp8FormatKind::E4M3B11FnUz, ElementType::F8E4M3B11Fnuz),
    ] {
        assert_eq!(Fp8FormatKind::from_element_type(et), Some(fp8_kind));
        assert_eq!(fp8_kind.to_element_type(), et);
        assert_ne!(fp8_kind.to_string(), "");
        assert_ne!(format!("{fp8_kind:?}"), "");
    }
    assert_eq!(Fp8FormatKind::from_element_type(ElementType::F32), None);

    assert_eq!(
        AccumulationTreeOrder::default(),
        AccumulationTreeOrder::SystolicTile128
    );
    assert_eq!(AccumulationTreeOrder::LinearSequential.tile_width(), None);
    assert_eq!(
        AccumulationTreeOrder::SystolicTile128.tile_width(),
        Some(128)
    );
    assert_eq!(
        AccumulationTreeOrder::SystolicTile256.tile_width(),
        Some(256)
    );
    for order in [
        AccumulationTreeOrder::LinearSequential,
        AccumulationTreeOrder::SystolicTile128,
        AccumulationTreeOrder::SystolicTile256,
    ] {
        assert_ne!(order.to_string(), "");
        assert_ne!(format!("{order:?}"), "");
    }

    assert!(MegatronTpShardDegree::new(0).is_err());
    assert!(MegatronTpShardDegree::new(3).is_err());
    assert!(MegatronTpShardDegree::new(512).is_err());
    let tp = MegatronTpShardDegree::new(4).unwrap_or(MegatronTpShardDegree(1));
    assert_eq!(tp.as_usize(), 4);
    assert_eq!(u16::from(tp), 4);
    assert_eq!(MegatronTpShardDegree::from(4_u16), tp);
    assert_eq!(tp.to_string(), "tp_4");

    assert_eq!(SwiGluGateLayout::default(), SwiGluGateLayout::SplitGateUp);
    for raw_sw in 0_u8..=2 {
        let sw = SwiGluGateLayout::from_raw(raw_sw);
        assert!(sw.as_raw() <= 1);
        assert_ne!(sw.to_string(), "");
        assert_ne!(format!("{sw:?}"), "");
    }

    for (sym, expected_cat) in [
        ("GetPjrtApi", Some(ExportedSymbolCategory::GooglePjrtCore)),
        ("_GetPjrtApi", Some(ExportedSymbolCategory::GooglePjrtCore)),
        (
            "GetLibtpuSdkApi",
            Some(ExportedSymbolCategory::GoogleLibtpuSdk),
        ),
        ("PyInit_sdk", Some(ExportedSymbolCategory::GoogleLibtpuSdk)),
        (
            "TpuDriver_Open",
            Some(ExportedSymbolCategory::GoogleTpuDriver),
        ),
        (
            "TFNPD_InitPlugin",
            Some(ExportedSymbolCategory::GoogleLegacyTf),
        ),
        (
            "TF_InitKernel",
            Some(ExportedSymbolCategory::GoogleLegacyTf),
        ),
        (
            "TfTpu_Initialize",
            Some(ExportedSymbolCategory::GoogleLegacyTf),
        ),
        (
            "TpuStatus_New",
            Some(ExportedSymbolCategory::GoogleLegacyTf),
        ),
        (
            "SetGlobalTPUArrayOp_DoWork",
            Some(ExportedSymbolCategory::GoogleLegacyTf),
        ),
        (
            "SparseCore_GetMaxIdsAndUniques",
            Some(ExportedSymbolCategory::GoogleLegacyTf),
        ),
        (
            "PJRT_Client_Create",
            Some(ExportedSymbolCategory::GooglePjrtCore),
        ),
        (
            "pjrt_tpu_Topology_Create",
            Some(ExportedSymbolCategory::GooglePjrtCore),
        ),
        (
            "LibtpuSdk_Client_Create",
            Some(ExportedSymbolCategory::GoogleLibtpuSdk),
        ),
        (
            "PLUGIN_Profiler_Create",
            Some(ExportedSymbolCategory::GoogleLegacyTf),
        ),
        (
            "ConfigureDistributedTpuOp_DoWork",
            Some(ExportedSymbolCategory::GoogleLegacyTf),
        ),
        (
            "InitializeCreateMeshGlobalState",
            Some(ExportedSymbolCategory::GoogleLegacyTf),
        ),
        (
            "libtpu_rs_get_version",
            Some(ExportedSymbolCategory::LibtpuRsC11Extension),
        ),
        (
            "libtpu_get_version",
            Some(ExportedSymbolCategory::LibtpuRsC11Extension),
        ),
        ("_ZN6libtpu8internal4leakE", None),
    ] {
        let cat = ExportedSymbolCategory::classify_symbol(sym);
        assert_eq!(cat, expected_cat);
        if let Some(c) = cat {
            assert_ne!(c.to_string(), "");
            assert_ne!(format!("{c:?}"), "");
        }
    }

    assert_eq!(
        HostBufferSemantics::from_raw(0),
        HostBufferSemantics::ImmutableOnlyDuringCall
    );
    assert_eq!(
        HostBufferSemantics::from_raw(1),
        HostBufferSemantics::ImmutableUntilTransferCompletes
    );
    assert_eq!(
        HostBufferSemantics::from_raw(2),
        HostBufferSemantics::ImmutableZeroCopy
    );
    assert_eq!(
        HostBufferSemantics::from_raw(3),
        HostBufferSemantics::MutableZeroCopy
    );
    assert_eq!(
        HostBufferSemantics::ImmutableZeroCopy.select_pin_mode(4096, true),
        HostBufferPinMode::ZeroCopyBorrowed
    );
    assert_eq!(
        HostBufferSemantics::MutableZeroCopy.select_pin_mode(4096, true),
        HostBufferPinMode::ZeroCopyBorrowed
    );
    assert_eq!(
        HostBufferSemantics::ImmutableZeroCopy.select_pin_mode(4096, false),
        HostBufferPinMode::BounceSlabStaged
    );
    assert_eq!(
        HostBufferSemantics::MutableZeroCopy.select_pin_mode(4096, false),
        HostBufferPinMode::BounceSlabStaged
    );
    assert_eq!(
        HostBufferSemantics::ImmutableOnlyDuringCall.select_pin_mode(16_777_216, true),
        HostBufferPinMode::ParallelHugepagePinned
    );

    assert_eq!(
        ComputeCollectiveOverlapGranularity::default(),
        ComputeCollectiveOverlapGranularity::FullTensorBarrier
    );
    for raw_ov in 0_u8..=3 {
        let ov = ComputeCollectiveOverlapGranularity::from_raw(raw_ov);
        assert!(ov.as_raw() <= 2);
        assert_ne!(ov.to_string(), "");
        assert_ne!(format!("{ov:?}"), "");
    }

    assert_eq!(FusedOptimizerKind::default(), FusedOptimizerKind::AdamW);
    for raw_opt in 0_u8..=6 {
        let opt = FusedOptimizerKind::from_raw(raw_opt);
        assert!(opt.as_raw() <= 5);
        assert_ne!(opt.to_string(), "");
        assert_ne!(format!("{opt:?}"), "");
    }

    assert_eq!(
        DualGemmBackwardKind::default(),
        DualGemmBackwardKind::InputAndWeightGradSharedDy
    );
    for raw_dg in 0_u8..=3 {
        let dg = DualGemmBackwardKind::from_raw(raw_dg);
        assert!(dg.as_raw() <= 2);
        assert_ne!(dg.to_string(), "");
        assert_ne!(format!("{dg:?}"), "");
    }

    assert_eq!(
        ActivationRematPolicyKind::default(),
        ActivationRematPolicyKind::SaveOnChipLseOnly
    );
    for raw_rm in 0_u8..=3 {
        let rm = ActivationRematPolicyKind::from_raw(raw_rm);
        assert!(rm.as_raw() <= 2);
        assert_ne!(rm.to_string(), "");
        assert_ne!(format!("{rm:?}"), "");
    }

    assert_eq!(
        WholeStepFusionScheduleKind::default(),
        WholeStepFusionScheduleKind::JaxShardMapValueAndGradAdamW
    );
    for raw_ws in 0_u8..=3 {
        let ws = WholeStepFusionScheduleKind::from_raw(raw_ws);
        assert!(ws.as_raw() <= 2);
        assert_ne!(ws.to_string(), "");
    }

    assert_eq!(
        MasterWeightPrecisionPolicy::default(),
        MasterWeightPrecisionPolicy::Fp32MasterFusedCastIntoPack
    );
    for raw_mw in 0_u8..=2 {
        let mw = MasterWeightPrecisionPolicy::from_raw(raw_mw);
        assert!(mw.as_raw() <= 1);
        assert_ne!(mw.to_string(), "");
    }

    assert_eq!(
        FusedBackwardUpdateKind::default(),
        FusedBackwardUpdateKind::StreamingOuterProductIntoFp32MasterAdamW
    );
    for raw_fb in 0_u8..=3 {
        let fb = FusedBackwardUpdateKind::from_raw(raw_fb);
        assert!(fb.as_raw() <= 2);
        assert_ne!(fb.to_string(), "");
    }

    assert!(AdamWHyperparamPacket::for_step(1e-3, 0.9, 0.999, 1e-8, 1e-2, 0).is_err());
    assert!(AdamWHyperparamPacket::for_step(f32::NAN, 0.9, 0.999, 1e-8, 1e-2, 1).is_err());
    assert!(AdamWHyperparamPacket::for_step(1e-3, 1.0, 0.999, 1e-8, 1e-2, 1).is_err());
    assert!(AdamWHyperparamPacket::for_step(1e-3, 0.9, -0.1, 1e-8, 1e-2, 1).is_err());
    assert!(AdamWHyperparamPacket::for_step(1e-3, 0.9, 0.999, f32::NAN, 1e-2, 1).is_err());
    assert!(AdamWHyperparamPacket::for_step(1e-3, 0.9, 0.999, 0.0, 1e-2, 1).is_err());
    assert!(AdamWHyperparamPacket::for_step(1e-3, 0.9, 0.999, 1e-8, f32::NAN, 1).is_err());
    assert!(AdamWHyperparamPacket::for_step(1e-3, 0.9, 0.999, 1e-8, -0.1, 1).is_err());
    let pkt = AdamWHyperparamPacket::for_step(1e-3, 0.9, 0.999, 1e-8, 1e-2, 1).unwrap_or(
        AdamWHyperparamPacket {
            lr: 0.0,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
            b1_inv: 1.0,
            b2_inv: 1.0,
        },
    );
    assert!((pkt.b1_inv - 10.0).abs() < 1e-4);
    assert!((pkt.weight_decay_multiplier() - 0.999_99).abs() < 1e-6);
    assert_eq!(pkt, pkt.clone());
    assert_ne!(format!("{pkt:?}"), "");

    assert_eq!(
        DotOperandCastFoldKind::default(),
        DotOperandCastFoldKind::NoCastFold
    );
    assert!(!DotOperandCastFoldKind::NoCastFold.is_folded());
    assert!(!DotOperandCastFoldKind::NoCastFold.packs_to_bf16_pair());
    for raw_fold in 0_u8..=5 {
        let fold = DotOperandCastFoldKind::from_raw(raw_fold);
        assert!(fold.as_raw() <= 4);
        assert_eq!(fold.is_folded(), fold != DotOperandCastFoldKind::NoCastFold);
        assert_eq!(
            fold.packs_to_bf16_pair(),
            fold != DotOperandCastFoldKind::NoCastFold
        );
        assert_ne!(fold.to_string(), "");
    }

    assert!(PagedKvBlockSizeTokens::new(8).is_err());
    assert!(PagedKvBlockSizeTokens::new(24).is_err());
    assert!(PagedKvBlockSizeTokens::new(512).is_err());
    let kv_block = PagedKvBlockSizeTokens::new(16).unwrap_or(PagedKvBlockSizeTokens(16));
    assert_eq!(kv_block.as_u16(), 16);
    assert_eq!(kv_block.as_usize(), 16);
    assert_eq!(u16::from(kv_block), 16);
    assert_eq!(PagedKvBlockSizeTokens::from(16_u16), kv_block);
    assert_eq!(kv_block.to_string(), "16_tokens_per_page");

    assert!(DecodeSkinnyRowCount::new(0).is_err());
    assert!(DecodeSkinnyRowCount::new(MAX_SKINNY_DECODE_ROWS + 1).is_err());
    let skinny = DecodeSkinnyRowCount::new(4).unwrap_or(DecodeSkinnyRowCount(1));
    assert_eq!(skinny.as_u16(), 4);
    assert_eq!(skinny.as_usize(), 4);
    assert_eq!(u16::from(skinny), 4);
    assert_eq!(DecodeSkinnyRowCount::from(4_u16), skinny);
    assert_eq!(skinny.to_string(), "skinny_m_4");
    assert_eq!(DecodeSkinnyRowCount::classify(0), None);
    assert_eq!(
        DecodeSkinnyRowCount::classify(8),
        Some(DecodeSkinnyRowCount(8))
    );
    assert_eq!(DecodeSkinnyRowCount::classify(17), None);

    assert_eq!(
        ShellEnvExportSyntax::default(),
        ShellEnvExportSyntax::PosixSh
    );
    for (cli_tok, expected_syn) in [
        ("sh", ShellEnvExportSyntax::PosixSh),
        ("zsh", ShellEnvExportSyntax::PosixSh),
        ("fish", ShellEnvExportSyntax::FishShell),
        ("powershell", ShellEnvExportSyntax::PowerShell),
        ("pwsh", ShellEnvExportSyntax::PowerShell),
        ("cmd", ShellEnvExportSyntax::WindowsCmd),
        ("json", ShellEnvExportSyntax::JsonDict),
    ] {
        let parsed = ShellEnvExportSyntax::from_cli_name(cli_tok);
        assert_eq!(parsed, Ok(expected_syn));
        assert_ne!(expected_syn.as_str(), "");
        assert!(expected_syn.as_raw() <= 4);
        assert_eq!(expected_syn.to_string(), expected_syn.as_str());
    }
    assert!(ShellEnvExportSyntax::from_cli_name("tcsh").is_err());
}
