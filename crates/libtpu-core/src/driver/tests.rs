//! Unit tests for `TpuCoreStatus`, `TpuCoreProfiler`, `TpuCoreEmbeddingEngine`, and `TpuCoreDriver`.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use crate::proto::ProtoSchemaMessage as _;

#[test]
#[allow(clippy::too_many_lines)]
fn test_status_selector_profiler_and_embedding() {
    let mut st = TpuCoreStatus::ok();
    assert!(st.is_ok());
    assert!(st.error.is_none());
    st.set(3, String::from("bad arg"));
    assert!(!st.is_ok());
    assert!(st.error.is_some());
    st.set(0, String::new());
    assert!(st.is_ok());
    assert!(st.error.is_none());
    let st_ok_new = TpuCoreStatus::new(0, String::new());
    assert!(st_ok_new.is_ok());
    let st_from_err = TpuCoreStatus::from_error(LibTpuError::ProfilerNotActive);
    assert_eq!(st_from_err.code, PjrtErrorCode::FailedPrecondition);
    assert!(st_from_err.error.is_some());
    let st2 = TpuCoreStatus::new(5, String::from("not found"));
    let st2_cloned = st2.clone();
    assert!(!st2.is_ok());
    drop(st2);
    assert_ne!(format!("{st2_cloned:?}"), "");

    let sel = TfTpuCoreOrdinalSelector::new(2);
    assert_ne!(format!("{sel:?}"), "");
    assert_eq!(sel.get_ordinal(), 0);
    assert_eq!(sel.get_ordinal(), 1);
    sel.dequeue_ordinal(0, 0);
    sel.dequeue_ordinal(1, 99);
    assert_eq!(sel.get_ordinal(), 0);

    let prof = TpuCoreProfiler::default();
    assert_ne!(format!("{prof:?}"), "");
    assert!(prof.stop().is_err());
    {
        let _prof_guard = crate::hal::emulator::core_engine::PROFILER_TEST_SERIAL_LOCK.lock();
        assert!(prof.start().is_ok());
        assert!(prof.start().is_err());
        prof.record_hardware_step(16, 4096, 2048, 1024, 4);
        assert!(prof.stop().is_ok());
    }
    let xspace_bytes = prof.collect_xspace_bytes();
    assert_ne!(xspace_bytes, [] as [u8; 0]);
    let decoded_xspace =
        <XSpaceProto as crate::proto::ProtoSchemaMessage>::decode_proto(&xspace_bytes);
    assert!(decoded_xspace.is_ok());
    let inp_analysis = prof.analyze_input_pipeline();
    assert!(inp_analysis.hardware_is_tpu);
    assert_ne!(
        prof.collect_tool_data_bytes("input_pipeline.pb"),
        [] as [u8; 0]
    );
    assert_ne!(
        prof.collect_tool_data_bytes("trace_viewer.json"),
        [] as [u8; 0]
    );
    assert_ne!(
        prof.collect_tool_data_bytes("memory_profile.json"),
        [] as [u8; 0]
    );
    assert_ne!(prof.collect_tool_data_bytes("xspace.pb"), [] as [u8; 0]);
    let prof_req_empty = crate::proto::ProfileRequestProto::default().encode();
    assert!(prof.handle_profiler_service_rpc(1, &prof_req_empty).is_ok());
    let prof_req_tools = crate::proto::ProfileRequestProto {
        tools: vec![
            String::from("trace_viewer.json"),
            String::from("input_pipeline.pb"),
        ],
        ..crate::proto::ProfileRequestProto::default()
    }
    .encode();
    assert!(prof.handle_profiler_service_rpc(1, &prof_req_tools).is_ok());
    assert!(prof.handle_profiler_service_rpc(2, &[]).is_ok());
    assert!(prof.handle_profiler_service_rpc(3, &[]).is_ok());
    assert!(prof.handle_profiler_service_rpc(4, &[]).is_ok());
    assert!(prof.handle_profiler_service_rpc(5, &[]).is_ok());
    for m_id in 1..=5 {
        assert!(
            prof.handle_profiler_service_rpc(m_id, &[0xFF, 0xFF, 0xFF])
                .is_err()
        );
    }

    let mut emb = TpuCoreEmbeddingEngine::default();
    assert!(!emb.initialized);
    let proto_cfg = crate::proto::TpuEmbeddingConfigurationProto {
        table_descriptor: vec![crate::proto::EmbeddingTableDescriptorProto {
            name: String::from("proto_tbl"),
            vocabulary_size: 4,
            dimension: 4,
            num_features: 1,
            optimization_parameters: None,
        }],
        mode: 1,
        batch_size_per_tensor_core: 8,
        num_hosts: 1,
        num_tensor_cores: 2,
        sharding_strategy: 0,
        pipeline_execution_with_tensor_core: false,
        profile_data_directory: String::new(),
        feature_descriptor: Vec::new(),
        spmd_sharding: None,
    };
    assert!(emb.execute_partitioner(b"").is_err());
    assert_ne!(
        emb.execute_partitioner(&crate::proto::ProtoSchemaMessage::encode_proto(&proto_cfg))
            .unwrap_or_default(),
        [] as [u8; 0]
    );
    assert!(emb.read_parameters("proto_tbl").is_some());
    let bin_seed = [0x00_u8, 0xFF, 0x80, 0x7F];
    let part_out = emb.execute_partitioner(&bin_seed).unwrap_or_default();
    assert_ne!(part_out, [] as [u8; 0]);
    let decoded_part = crate::proto::TpuEmbeddingPartitionedConfigProto::decode(&part_out);
    assert!(decoded_part.is_ok());
    assert_eq!(
        decoded_part.map(|p| p.raw_config_bytes).unwrap_or_default(),
        bin_seed
    );
    assert!(emb.configure_memory(b"").is_err());
    let mem_cfg_0 = emb
        .configure_memory(&[10, 0x00, 0xFF, 20])
        .unwrap_or_default();
    assert_eq!(emb.host_memory_configs.len(), 1);
    emb.host_memory_configs.push(vec![0xFF, 0xFE]);
    assert_ne!(emb.collate_memory(&[]).unwrap_or_default(), [] as [u8; 0]);
    assert!(emb.collate_memory(&[b""]).is_err());
    let collated_explicit = emb
        .collate_memory(&[&mem_cfg_0, &[0xAA, 0x00, 0xBB]])
        .unwrap_or_default();
    let decoded_collated =
        crate::proto::CollatedTpuEmbeddingMemoryProto::decode(&collated_explicit);
    assert_eq!(decoded_collated.map(|c| c.num_tasks).ok(), Some(2));
    assert!(emb.configure_host(b"").is_err());
    let host_net_pb = emb.configure_host(&bin_seed).unwrap_or_default();
    assert_ne!(host_net_pb, [] as [u8; 0]);
    assert!(emb.connect_hosts(&[b""]).is_err());
    assert!(emb.connect_hosts(&[b"not_an_endpoint"]).is_err());
    let empty_ep_pb = crate::proto::TpuEmbeddingHostNetworkConfigProto {
        endpoint_address: String::new(),
        partition_payload: vec![1],
    }
    .encode();
    assert!(emb.connect_hosts(&[&empty_ep_pb]).is_err());
    assert!(emb.connect_hosts(&[&[0xFF, 0xFE]]).is_err());
    assert!(
        emb.connect_hosts(&[&host_net_pb, b"127.0.0.1:8479", b"127.0.0.1:8479"])
            .is_ok()
    );
    assert!(emb.hosts_connected);
    assert_eq!(emb.connected_host_addresses.len(), 2);
    emb.enqueue_tensor_batch(1, 8, 8);
    assert_eq!(emb.enqueued_batches.len(), 1);
    let hlo_bytes = emb.generate_xla_computation("recv_activations");
    assert!(<HloModuleProto as crate::proto::ProtoSchemaMessage>::decode_proto(&hlo_bytes).is_ok());
    for kind in [
        "recv_activations",
        "send_gradients",
        "recv_dedup_data",
        "dedup_data_size",
        "dedup_tuple_mask",
        "custom_hook",
    ] {
        let comp_pb = emb.generate_xla_computation(kind);
        let compiled_sc = CompiledProgram::compile("hlo", &comp_pb, b"");
        assert!(
            compiled_sc.is_ok(),
            "Failed to compile SparseCore HLO for {kind}"
        );
        if let Ok(sc_prog) = compiled_sc {
            let mut vm = crate::hal::TpuCoreVmState::new();
            let in0 = vec![0_u8; 16];
            let in1 = vec![0_u8; 16];
            let out_vecs = vm.execute_compiled_program(&sc_prog, vec![in0, in1], 1);
            assert_eq!(out_vecs.len(), 1);
        }
    }
    let sc_grad_hlo = HloModuleProto {
        name: String::from("sc_grad_mod"),
        id: 1,
        entry_computation_name: String::from("main"),
        entry_computation_id: 1,
        computations: vec![HloComputationProto {
            name: String::from("main"),
            id: 1,
            root_id: 1,
            instructions: vec![HloInstructionProto {
                name: String::from("sc_op"),
                opcode: String::from("custom_call"),
                id: 1,
                custom_call_target: String::from("SparseCoreGradientUpdate"),
                shape: Some(ShapeProto {
                    element_type: 11,
                    dimensions: vec![4],
                    is_dynamic_dimension: vec![false],
                    ..ShapeProto::default()
                }),
                ..HloInstructionProto::default()
            }],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };
    if let Ok(sc_grad_prog) = CompiledProgram::compile(
        "hlo",
        &crate::proto::ProtoSchemaMessage::encode_proto(&sc_grad_hlo),
        b"",
    ) {
        let tpu_exec = sc_grad_prog.to_tpu_executable_proto();
        assert!(
            tpu_exec
                .ds_executable
                .as_ref()
                .and_then(|d| d.sparse_core_program.as_ref())
                .is_some()
        );
        assert_eq!(sc_grad_prog.build_isa_program_proto().scs_start_bundle, 1);
        let mut vm = crate::hal::TpuCoreVmState::new();
        let out_g =
            vm.execute_compiled_program(&sc_grad_prog, vec![vec![0_u8; 16], vec![0_u8; 16]], 1);
        assert_eq!(out_g.len(), 1);
    }
    emb.write_parameters(String::from("vocab"), vec![1, 2, 3, 4]);
    assert_eq!(emb.read_parameters("vocab"), Some(&[1_u8, 2, 3, 4][..]));
    assert_eq!(emb.read_parameters("missing"), None);
    assert!(
        emb.write_parameters_validated("", vec![1, 2, 3, 4])
            .is_err()
    );
    assert!(emb.write_parameters_validated("vocab", vec![1, 2]).is_err());
    assert!(
        emb.write_parameters_validated("vocab", vec![5, 6, 7, 8])
            .is_ok()
    );
    assert!(
        emb.write_parameters_validated("new_tbl", vec![9, 10])
            .is_ok()
    );
    assert_eq!(
        emb.read_parameters_validated("vocab").ok(),
        Some(&[5_u8, 6, 7, 8][..])
    );
    assert!(emb.read_parameters_validated("missing").is_err());

    let (uniq_ids, uniq_weights, csr_masks) =
        emb.deduplicate_coo_to_csr(&[(0, 10, 1.5), (2, 10, 0.5), (1, 25, 2.0)]);
    assert_eq!(uniq_ids, vec![10, 25]);
    assert_eq!(uniq_weights, vec![2.0, 2.0]);
    assert_eq!(csr_masks, vec![0b101, 0b010]);

    let mut init_weights = Vec::new();
    for w in [1.0_f32, 2.0, 3.0, 4.0] {
        init_weights.extend_from_slice(&w.to_le_bytes());
    }
    emb.write_parameters(String::from("opt_tbl"), init_weights);
    for opt in [
        SparseCoreOptimizer::Sgd,
        SparseCoreOptimizer::Adagrad,
        SparseCoreOptimizer::Adam,
        SparseCoreOptimizer::Ftrl,
        SparseCoreOptimizer::RmsProp,
        SparseCoreOptimizer::AdagradMomentum,
    ] {
        assert_ne!(format!("{opt:?}"), "");
        assert_eq!(opt, opt.clone());
        assert!(
            emb.apply_optimizer_gradients("opt_tbl", opt, 0.1, &[0.001, 0.5, -0.5, 0.0])
                .is_ok()
        );
    }
    assert!(
        emb.apply_optimizer_gradients("nonexistent_tbl", SparseCoreOptimizer::Sgd, 0.1, &[1.0])
            .is_err()
    );
    let fwd_res = emb.forward_embedding_lookup("opt_tbl", 2, 2, &[(0, 0, 1.0), (1, 1, 0.5)]);
    assert!(fwd_res.is_ok());
    assert_eq!(fwd_res.unwrap_or_default().len(), 4);
    assert!(
        emb.forward_embedding_lookup("nonexistent_tbl", 2, 2, &[(0, 0, 1.0)])
            .is_err()
    );

    let coord = DistributedCoordinationEngine::new();
    assert_ne!(format!("{coord:?}"), "");
    coord.kv_put(String::from("slice_0"), vec![1, 2, 3]);
    assert_eq!(coord.kv_get("slice_0"), Some(vec![1, 2, 3]));
    assert_eq!(coord.kv_get("missing"), None);
    assert!(coord.kv_delete("slice_0"));
    assert!(!coord.kv_delete("slice_0"));
    let global_topo = coord.assemble_global_topology(&[crate::proto::LocalTopologyProto {
        process_id: 0,
        boot_id: String::from("boot0"),
        devices: vec![crate::proto::DistributedDeviceProto::default()],
        partition_index: 0,
        network_nodes: Vec::new(),
    }]);
    assert_eq!(global_topo.processes.len(), 1);
    coord.send_cross_host_buffer(42, vec![9, 8, 7]);
    assert_eq!(coord.receive_cross_host_buffer(42), Some(vec![9, 8, 7]));
    assert_eq!(coord.receive_cross_host_buffer(42), None);
    assert_eq!(coord.arrive_megascale_barrier("step_1"), 1);
    assert_eq!(coord.arrive_megascale_barrier("step_1"), 2);
    coord.record_megascale_error(crate::proto::MegaScaleRuntimeErrorProto::default());
    assert_eq!(coord.recorded_errors.lock().len(), 1);

    emb.finalize();
    assert!(emb.initialized);
    assert_ne!(format!("{emb:?}"), "");
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_driver_and_sdk_client() {
    let drv = TpuCoreDriver::open(TpuInitConfig::default());
    assert_ne!(format!("{drv:?}"), "");
    assert!(drv.query_system_info().contains("TpuDriver"));
    assert!(drv.reset(DeviceId(0)).is_ok());
    let addr_res = drv.allocate(DeviceId(0), ByteSize(256));
    assert!(addr_res.is_ok());
    let addr = addr_res.unwrap_or(DeviceAddress(0));
    let addr2 = drv
        .allocate(DeviceId(0), ByteSize(256))
        .unwrap_or(DeviceAddress(0));
    assert!(
        drv.transfer_to_device(DeviceId(0), addr, &[1, 2, 3, 4])
            .is_ok()
    );
    let mut host_out = [0_u8; 4];
    assert!(
        drv.transfer_from_device(DeviceId(0), addr, &mut host_out)
            .is_ok()
    );
    assert_eq!(host_out, [1, 2, 3, 4]);
    assert!(
        drv.transfer_device_to_device(DeviceId(0), addr, DeviceId(0), addr2, ByteSize(4))
            .is_ok()
    );
    if let Ok(prog) = drv.compile(b"HloModule test") {
        assert!(
            drv.execute_program(DeviceId(0), &prog, &[addr], &[addr2])
                .is_ok()
        );
    }
    assert!(drv.deallocate(DeviceId(0), addr).is_ok());
    assert!(drv.deallocate(DeviceId(0), addr2).is_ok());
    assert!(drv.compile(b"").is_err());

    let sdk = LibtpuSdkCoreClient::default();
    assert_ne!(format!("{sdk:?}"), "");
    assert!(sdk.chip_coords(0).is_ok());
    assert!(sdk.chip_coords(99).is_err());
    assert_eq!(
        sdk.chip_index_for_coords(ChipCoordinates::new(1, 0, 0))
            .ok(),
        Some(1)
    );
    assert!(
        sdk.chip_index_for_coords(ChipCoordinates::new(9, 9, 9))
            .is_err()
    );
    assert_eq!(sdk.list_metric_names().len(), 30);
    assert!(sdk.refresh_from_hal(&*drv.hal).is_ok());
    let mut sdk_bad = LibtpuSdkCoreClient::new();
    sdk_bad.chip_coordinates.push(ChipCoordinates::new(9, 9, 9));
    assert!(sdk_bad.refresh_from_hal(&*drv.hal).is_err());
    for m_name in sdk.list_metric_names() {
        assert!(sdk.get_metric(&m_name).is_ok());
    }
    assert!(sdk.get_metric("unknown").is_err());

    // Hermetic SharedTpuRuntimeState end-to-end test across SimulatedTpuHal + Profiler + SDK
    let isolated = Arc::new(SharedTpuRuntimeState::new());
    let sdk_empty =
        LibtpuSdkCoreClient::with_runtime_state(&TpuInitConfig::default(), Arc::clone(&isolated));
    for m_name in sdk_empty.list_metric_names() {
        assert!(sdk_empty.get_metric(&m_name).is_ok());
    }
    assert!(sdk_empty.core_state_summary().contains("last_program=idle"));
    isolated.record_sequencer_readiness(DeviceId(0), true);
    isolated.record_ici_link_telemetry(0x07, 9, 3, 1);
    isolated.record_sparsecore_dispatch(0x03, 50);
    isolated.record_autotuner_event(true, 2);
    isolated.record_autotuner_event(false, 4);
    assert_eq!(
        sdk_empty
            .get_metric("tpu.runtime.sequencer.ready_mask")
            .map(|v| v.1),
        Ok(vec![1.0])
    );
    assert_eq!(
        sdk_empty
            .get_metric("tpu.runtime.ici.fec_symbol_errors")
            .map(|v| v.1),
        Ok(vec![9.0])
    );
    assert_eq!(
        sdk_empty
            .get_metric("tpu.runtime.sparsecore.subcore_utilization")
            .map(|v| v.1.first().copied()),
        Ok(Some(50.0))
    );
    assert_eq!(
        sdk_empty
            .get_metric("tpu.runtime.autotuner.cache_hits")
            .map(|v| v.1),
        Ok(vec![1.0])
    );

    let iso_hal =
        SimulatedTpuHal::with_runtime_state(&TpuInitConfig::default(), Arc::clone(&isolated));
    let sc_hlo = TpuCoreEmbeddingEngine::new().generate_xla_computation("SparseCoreLookup");
    if let Ok(sc_prog) = CompiledProgram::compile("hlo", &sc_hlo, b"") {
        let sc_buf = iso_hal
            .allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(256))
            .unwrap_or(DeviceAddress(0));
        let _ = iso_hal.execute_program(DeviceId(0), &sc_prog, &[sc_buf], &[sc_buf]);
    }
    assert_eq!(Arc::as_ptr(iso_hal.runtime_state()), Arc::as_ptr(&isolated));
    assert_eq!(
        Arc::as_ptr(sdk_empty.runtime_state()),
        Arc::as_ptr(&isolated)
    );
    {
        let _prof_guard = crate::hal::emulator::core_engine::PROFILER_TEST_SERIAL_LOCK.lock();
        let iso_prof = TpuCoreProfiler::with_runtime_state(Arc::clone(&isolated));
        assert!(iso_prof.start().is_ok());
        let iso_addr = iso_hal
            .allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(512))
            .unwrap_or(DeviceAddress(0));
        let _ = iso_hal.write_device_memory(DeviceId(0), iso_addr, &[1, 2, 3, 4]);
        let mut tmp_read = [0_u8; 4];
        let _ = iso_hal.read_device_memory(DeviceId(0), iso_addr, &mut tmp_read);
        isolated.record_compilation("iso_mod", 2_000);
        isolated.record_collective("all_reduce", 64);
        isolated.record_execution(
            DeviceId(1),
            crate::types::CoreIndex(1),
            true,
            "iso_exec",
            2,
            50,
            1024,
            512,
        );
        isolated.push_trace_span(
            TracePlaneKind::TpuDevice,
            "TensorCore 0",
            "tc0_op",
            1,
            2_000,
            128,
            256,
        );
        let iso_xs = iso_prof.collect_xspace_bytes();
        let decoded_iso_xs =
            <XSpaceProto as crate::proto::ProtoSchemaMessage>::decode_proto(&iso_xs);
        assert!(decoded_iso_xs.is_ok());
        if let Ok(xs_proto) = decoded_iso_xs {
            let plane_names: Vec<&str> = xs_proto.planes.iter().map(|p| p.name.as_str()).collect();
            assert!(plane_names.contains(&"/device:TPU:0"));
            assert!(plane_names.contains(&"/device:TPU:1"));
            assert!(plane_names.contains(&"/ici:Router"));
            assert!(plane_names.contains(&"/host:CPU"));
            if let Some(tpu0) = xs_proto.planes.iter().find(|p| p.name == "/device:TPU:0") {
                assert!(tpu0.stat_metadata.contains_key(&9));
                assert!(tpu0.stat_metadata.contains_key(&23));
                assert!(tpu0.stat_metadata.contains_key(&27));
                assert!(tpu0.stats.len() >= 20);
            }
        }
        // Cover `dev_id.0 >= 64` skip branch in `collect_xspace_bytes`
        isolated.register_device_capacity(DeviceId(65), 4096);
        let iso_xs_skip = iso_prof.collect_xspace_bytes();
        assert!(
            <XSpaceProto as crate::proto::ProtoSchemaMessage>::decode_proto(&iso_xs_skip).is_ok()
        );
        for m_name in sdk_empty.list_metric_names() {
            assert!(sdk_empty.get_metric(&m_name).is_ok());
        }
        assert!(sdk_empty.core_state_summary().contains("iso_exec"));
        // Drop iso_prof while still active to exercise Drop session cleanup
        drop(iso_prof);
        assert!(!isolated.is_profiling_active());
    }

    let cb_id = sdk.register_debug_callback(0x1234, 0x5678);
    let expected_cb = RegisteredDebugCallback {
        id: cb_id,
        callback_addr: 0x1234,
        user_data_addr: 0x5678,
    };
    assert_eq!(expected_cb.clone(), expected_cb);
    assert_ne!(format!("{expected_cb:?}"), "");
    assert_eq!(sdk.registered_debug_callbacks(), vec![expected_cb]);
    assert!(sdk.unregister_debug_callback(cb_id).is_ok());
    assert_eq!(
        sdk.registered_debug_callbacks(),
        [] as [RegisteredDebugCallback; 0]
    );
    assert!(sdk.unregister_debug_callback(cb_id).is_err());
    assert!(sdk.core_state_summary().contains("READY"));
}
