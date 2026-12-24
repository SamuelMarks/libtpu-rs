//! Unit tests for PJRT events, streams, client compilation, execution, and DMA.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use crate::proto::{CompileOptionsProtoExt as _, ProtoSchemaMessage as _};

#[test]
fn test_pjrt_events_and_stream() {
    let fhal = FailingTopologyHal;
    assert!(fhal.discover_topology().is_err());
    assert!(
        fhal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(1))
            .is_err()
    );
    assert!(
        fhal.deallocate_device_memory(DeviceId(0), DeviceAddress(0))
            .is_err()
    );
    assert!(
        fhal.write_device_memory(DeviceId(0), DeviceAddress(0), &[])
            .is_err()
    );
    assert!(
        fhal.read_device_memory(DeviceId(0), DeviceAddress(0), &mut [])
            .is_err()
    );
    assert!(
        fhal.copy_device_to_device(
            DeviceId(0),
            DeviceAddress(0),
            DeviceId(0),
            DeviceAddress(0),
            ByteSize(1)
        )
        .is_err()
    );
    if let Ok(p) = CompiledProgram::compile("mlir", b"return", b"") {
        assert!(fhal.execute_program(DeviceId(0), &p, &[], &[]).is_err());
    }
    assert!(fhal.memory_stats(DeviceId(0)).is_err());
    assert!(fhal.clear_memory_stats(DeviceId(0)).is_err());
    assert!(fhal.poison_device(DeviceId(0), String::new()).is_err());
    assert!(PjrtCoreClient::new(Arc::new(FailingTopologyHal), ProcessIndex(0)).is_err());
    let ev_ok = PjrtCoreEvent::ready_ok();
    assert!(ev_ok.is_ready());
    assert!(ev_ok.get_error().is_none());
    let imm_flag = Arc::new(AtomicBool::new(false));
    let imm_clone = Arc::clone(&imm_flag);
    ev_ok.on_ready(move |err| {
        if err.is_none() {
            imm_clone.store(true, Ordering::Release);
        }
    });
    assert!(imm_flag.load(Ordering::Acquire));
    assert!(ev_ok.await_ready().is_ok());
    assert_ne!(format!("{ev_ok:?}"), "");

    let ev_pend = PjrtCoreEvent::pending();
    assert!(!ev_pend.is_ready());
    let def_flag = Arc::new(AtomicBool::new(false));
    let def_clone = Arc::clone(&def_flag);
    ev_pend.on_ready(move |err| {
        if err.is_some() {
            def_clone.store(true, Ordering::Release);
        }
    });
    assert!(!def_flag.load(Ordering::Acquire));
    ev_pend.set(Some(LibTpuError::ProfilerNotActive));
    assert!(def_flag.load(Ordering::Acquire));
    assert!(ev_pend.is_ready());
    assert!(ev_pend.get_error().is_some());
    assert!(ev_pend.await_ready().is_err());

    let stream = PjrtCoreCopyToDeviceStream::new(256, 128);
    assert_ne!(format!("{stream:?}"), "");
    assert_eq!(stream.current_bytes(), 0);
    assert!(stream.add_chunk(-1).is_err());
    assert!(stream.add_chunk(512).is_err());
    assert!(stream.add_chunk_data(&vec![1_u8; 512]).is_err());
    assert!(stream.add_chunk_data(&[7_u8; 128]).is_ok());
    assert_eq!(stream.current_bytes(), 128);
    assert_eq!(stream.staged_data().len(), 128);
    assert!(stream.add_chunk(128).is_ok());
    assert_eq!(stream.current_bytes(), 256);
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_pjrt_client_buffers_compile_execute_and_dma() {
    let cfg = TpuInitConfig {
        host_bounds: crate::types::ChipCoordinates::new(2, 1, 1),
        chips_per_host_bounds: crate::types::ChipCoordinates::new(1, 1, 1),
        ..TpuInitConfig::default()
    };

    let _sim_client = PjrtCoreClient::from_simulated(&cfg);
    let mut sim_mode_cfg = cfg.clone();
    sim_mode_cfg
        .extra_flags
        .insert(String::from("--tpu_driver_mode"), String::from("simulated"));
    let _sim_mode_client = PjrtCoreClient::from_config(&sim_mode_cfg);
    if let Ok(client) = PjrtCoreClient::with_simulated_hal(&cfg) {
        assert_ne!(format!("{client:?}"), "");
        assert_ne!(format!("{:?}", client.topology), "");
        assert_ne!(format!("{:?}", client.devices), "");
        assert_ne!(format!("{:?}", client.memories), "");

        let topo_bytes = client.topology.serialize();
        assert!(PjrtCoreTopology::deserialize(&topo_bytes).is_ok());
        assert!(PjrtCoreTopology::deserialize(b"LTPUTOPO:gen=5").is_ok());
        for ver in [2, 3, 4, 5, 6, 7, 8] {
            let p_topo = crate::proto::TpuTopologyArgsProto {
                version: Some(ver),
                chips_per_host_bounds: if ver == 3 {
                    None
                } else {
                    Some(crate::proto::TpuDimensionsProto {
                        x: 1,
                        y: 1,
                        z: 1,
                        w: 1,
                    })
                },
                host_bounds: if ver % 2 == 0 {
                    Some(crate::proto::TpuDimensionsProto {
                        x: 1,
                        y: 1,
                        z: 1,
                        w: 1,
                    })
                } else {
                    None
                },
                variant: if ver == 2 {
                    None
                } else {
                    Some(String::from("custom_ver"))
                },
                ..crate::proto::TpuTopologyArgsProto::default()
            };
            assert!(
                PjrtCoreTopology::deserialize(&crate::proto::ProtoSchemaMessage::encode_proto(
                    &p_topo
                ))
                .is_ok()
            );
        }
        let zero_ver_topo = crate::proto::TpuTopologyArgsProto {
            version: Some(0),
            ..crate::proto::TpuTopologyArgsProto::default()
        };
        assert!(
            PjrtCoreTopology::deserialize(&crate::proto::ProtoSchemaMessage::encode_proto(
                &zero_ver_topo
            ))
            .is_err()
        );
        assert!(PjrtCoreTopology::deserialize(&[0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x7F]).is_err());

        assert!(client.lookup_device(DeviceId(0)).is_ok());
        assert!(client.lookup_device(DeviceId(99)).is_err());
        assert!(client.lookup_addressable_device(0).is_ok());
        assert!(client.lookup_addressable_device(99).is_err());

        assert_eq!(
            client.default_device_assignment(1, 2).ok(),
            Some(vec![0, 1])
        );
        assert!(client.default_device_assignment(0, 1).is_err());
        assert!(client.default_device_assignment(10, 10).is_err());

        if let Ok(shape) = Shape::new(ElementType::F32, vec![4], None, None) {
            let mut host_in0 = Vec::new();
            let mut host_in1 = Vec::new();
            for f in [1.0_f32, 2.0, 3.0, 4.0] {
                host_in0.extend_from_slice(&f.to_le_bytes());
            }
            for f in [10.0_f32, 20.0, 30.0, 40.0] {
                host_in1.extend_from_slice(&f.to_le_bytes());
            }

            let buf0_res = client.buffer_from_host(DeviceId(0), shape.clone(), &host_in0);
            let buf1_res = client.buffer_from_host(DeviceId(0), shape.clone(), &host_in1);
            let empty_buf_res = client.buffer_from_host(DeviceId(0), shape.clone(), &[]);
            assert!(
                client
                    .buffer_from_host(DeviceId(99), shape.clone(), &[])
                    .is_err()
            );
            assert!(
                client
                    .buffer_from_host(DeviceId(0), shape.clone(), &vec![0_u8; 4096])
                    .is_err()
            );
            if let (Ok(buf0), Ok(buf1), Ok(empty_buf)) = (&buf0_res, &buf1_res, &empty_buf_res) {
                assert_ne!(format!("{buf0:?}"), "");
                let flush_stream = PjrtCoreCopyToDeviceStream::new(16, 16);
                assert!(flush_stream.flush_to_buffer(buf0).is_ok());
                assert!(flush_stream.add_chunk_data(&host_in0).is_ok());
                assert!(flush_stream.flush_to_buffer(buf0).is_ok());
                assert_eq!(buf0.inc_external_ref(), 2);
                assert_eq!(buf0.dec_external_ref(), 1);

                let copied_res = buf0.copy_to_device(DeviceId(0), MemorySpaceId(0));
                assert!(copied_res.is_ok());
                assert!(buf0.copy_to_device(DeviceId(99), MemorySpaceId(0)).is_err());
                assert!(buf0.ready_error().is_none());
                assert!(buf0.ready_event().get_error().is_none());
                assert!(buf1.fulfill_from(buf0).is_ok());
                assert!(buf1.fulfill_from(buf0).is_err());
                let ev_fail = PjrtCoreEvent::pending();
                ev_fail.fail_with_reason(String::from("ev_failed"));
                assert!(ev_fail.await_ready().is_err());
                buf0.set_error(LibTpuError::ProfilerNotActive);
                assert!(buf0.ready_error().is_some());
                assert!(buf0.ready_event().get_error().is_some());
                let bitcast_res = buf0.bitcast(ElementType::S32, vec![4]);
                assert!(bitcast_res.is_ok());
                assert!(buf0.bitcast(ElementType::Invalid, vec![4]).is_err());

                let bad_dev_buf = PjrtCoreBuffer::new(
                    DeviceId(99),
                    MemorySpaceId(0),
                    shape.clone(),
                    DeviceAddress(0x1000),
                    Arc::clone(&client.hal),
                );
                assert!(bad_dev_buf.bitcast(ElementType::S32, vec![4]).is_err());

                if let Ok(hs) =
                    Shape::new(ElementType::F32, vec![1024 * 1024 * 1024 * 32], None, None)
                {
                    assert!(client.buffer_from_host(DeviceId(0), hs, &[]).is_err());
                }

                let bad_addr_buf = PjrtCoreBuffer::new(
                    DeviceId(0),
                    MemorySpaceId(0),
                    shape.clone(),
                    DeviceAddress(0xdead_beef),
                    Arc::clone(&client.hal),
                );
                assert!(bad_addr_buf.to_host_bytes().is_err());
                assert!(
                    bad_addr_buf
                        .copy_to_device(DeviceId(0), MemorySpaceId(0))
                        .is_err()
                );
                assert!(bad_addr_buf.bitcast(ElementType::S32, vec![4]).is_err());
                assert!(bad_addr_buf.delete().is_err());

                let loaded_res =
                    client.compile_and_load("mlir", b"module @add { stablehlo.add }", b"");
                assert!(loaded_res.is_ok());
                assert!(client.compile_and_load("bad_fmt", b"code", b"").is_err());
                assert!(
                    client
                        .compile_and_load("mlir", b"return", &[0xff, 0xff, 0xff, 0xff, 0xff, 0x7f])
                        .is_err()
                );
                if let Ok(loaded) = loaded_res {
                    assert_ne!(format!("{loaded:?}"), "");
                    assert_ne!(format!("{:?}", loaded.executable), "");
                    let _ = loaded.executable.cost_analysis();
                    let _ = loaded.executable.compiled_memory_stats();

                    let serialized_exec = loaded.executable.program.serialize();
                    assert!(client.deserialize_and_load(&serialized_exec).is_ok());
                    assert!(client.deserialize_and_load(b"bad").is_err());

                    let outs_res =
                        loaded.execute_on_device(DeviceId(0), MemorySpaceId(0), &[buf0, buf1]);
                    assert!(outs_res.is_ok());
                    if let Ok(outs) = outs_res
                        && let Some(out0) = outs.first()
                    {
                        let host_out = out0.to_host_bytes();
                        assert!(host_out.is_ok());
                    }
                    let all_outs = loaded
                        .execute_all_devices(MemorySpaceId(0), &[&[buf0, buf1], &[buf0, buf1]]);
                    assert!(all_outs.is_ok());
                    if let Ok(spmd_buf) =
                        client.buffer_from_host(DeviceId(0), shape.clone(), &host_in0)
                        && let Ok(spmd_buf1) =
                            client.buffer_from_host(DeviceId(1), shape.clone(), &host_in1)
                        && let Ok(spmd_loaded) =
                            client.compile_and_load("mlir", b"module @spmd { all_reduce }", b"")
                    {
                        let spmd_outs = spmd_loaded
                            .execute_all_devices(MemorySpaceId(0), &[&[&spmd_buf], &[&spmd_buf1]]);
                        assert!(spmd_outs.is_ok());
                    }
                    assert!(
                        loaded
                            .execute_on_device(DeviceId(99), MemorySpaceId(0), &[buf0, buf1])
                            .is_err()
                    );
                    assert!(
                        loaded
                            .execute_on_device(DeviceId(0), MemorySpaceId(0), &[buf0])
                            .is_err()
                    );

                    assert!(empty_buf.delete().is_ok());
                    assert!(empty_buf.delete().is_ok());
                    assert!(empty_buf.is_deleted());
                    let del_stream = PjrtCoreCopyToDeviceStream::new(16, 16);
                    assert!(del_stream.flush_to_buffer(empty_buf).is_err());
                    assert!(empty_buf.fulfill_from(buf0).is_err());
                    assert!(buf0.fulfill_from(empty_buf).is_err());
                    assert!(empty_buf.to_host_bytes().is_err());
                    assert!(
                        empty_buf
                            .copy_to_device(DeviceId(0), MemorySpaceId(0))
                            .is_err()
                    );
                    assert!(empty_buf.bitcast(ElementType::S32, vec![4]).is_err());
                    assert!(
                        loaded
                            .execute_on_device(DeviceId(0), MemorySpaceId(0), &[empty_buf, buf1])
                            .is_err()
                    );

                    loaded.delete();
                    assert!(loaded.is_deleted());
                    assert!(
                        loaded
                            .execute_on_device(DeviceId(0), MemorySpaceId(0), &[buf0, buf1])
                            .is_err()
                    );
                }
            }

            let mgr_res = PjrtCoreAsyncTransferManager::create(
                DeviceId(0),
                MemorySpaceId(0),
                vec![shape.clone()],
                &client.hal,
            );
            assert!(mgr_res.is_ok());
            assert!(
                PjrtCoreAsyncTransferManager::create(
                    DeviceId(99),
                    MemorySpaceId(0),
                    vec![shape],
                    &client.hal,
                )
                .is_err()
            );
            if let Ok(mgr) = mgr_res {
                assert_ne!(format!("{mgr:?}"), "");
                assert!(mgr.transfer_data(0, &host_in0).is_ok());
                assert!(mgr.transfer_data(99, &host_in0).is_err());
                assert!(mgr.transfer_literal(0, &host_in0).is_ok());
                assert!(mgr.transfer_literal(99, &host_in0).is_err());
                assert!(mgr.retrieve_buffer(0).is_ok());
                assert!(mgr.retrieve_buffer(99).is_err());
                mgr.set_buffer_error(0, LibTpuError::ProfilerNotActive);
                mgr.set_buffer_error(99, LibTpuError::ProfilerNotActive);
                mgr.add_metadata(vec![(String::from("k"), String::from("v"))]);
            }
        }

        assert!(client.dma_map(0, 1024).is_err());
        assert!(client.dma_map(0x2000, 0).is_err());
        assert!(client.dma_map(0x2000, 4096).is_ok());
        assert!(client.dma_unmap(0x9999).is_err());
        assert!(client.dma_unmap(0x2000).is_ok());
        assert!(client.device_memory_stats(DeviceId(0)).is_ok());
        let proc_rec = ProcessInfoRecord {
            process_id: 0,
            incarnation_id: 42,
            state: 1,
            error_code: 0,
            error_message: String::from("ok"),
        };
        assert_ne!(format!("{proc_rec:?}"), "");
        client.update_global_process_info(vec![proc_rec.clone()]);
        assert_eq!(client.global_process_infos(), vec![proc_rec]);

        let local_topo = client.build_local_topology_proto();
        assert_eq!(local_topo.process_id, 0);
        assert_ne!(
            local_topo.devices,
            [] as [crate::proto::DistributedDeviceProto; 0]
        );
        if let Ok(global_topo) = client.exchange_global_topology_proto(2) {
            assert_eq!(global_topo.processes.len(), 2);
            assert!(client.kv_get("global_topology").is_some());
        }
        client.kv_put("local_topology/1", vec![0x80]);
        assert!(client.exchange_global_topology_proto(2).is_err());

        // Cover execute_on_device_with_host_io, execute_all_devices, and resolve_executable_addressable_devices
        {
            use crate::proto::ProtoSchemaMessage as _;
            use crate::types::MemoryLayout;
            let mut multi_cfg = TpuInitConfig::default();
            let _ = multi_cfg.apply_init_args("--xla_tpu_chips_per_host_bounds=2,1,1");
            let multi_client = PjrtCoreClient::from_config(&multi_cfg);
            assert!(multi_client.addressable_device_indices.len() >= 2);

            if let Ok(base_prog) = CompiledProgram::compile("mlir", b"add_f32", b"") {
                assert_eq!(
                    multi_client
                        .resolve_executable_addressable_devices(&base_prog, &[0xFF, 0xFF, 0xFF])
                        .len(),
                    multi_client.addressable_device_indices.len()
                );
                assert_eq!(
                    multi_client
                        .resolve_executable_addressable_devices(&base_prog, b"")
                        .len(),
                    multi_client.addressable_device_indices.len()
                );
                let empty_da_opts = crate::proto::CompileOptionsProto {
                    executable_build_options: Some(crate::proto::ExecutableBuildOptionsProto {
                        device_assignment: Some(crate::proto::DeviceAssignmentProto {
                            replica_count: 2,
                            computation_count: 1,
                            computation_devices: Vec::new(),
                        }),
                        ..crate::proto::ExecutableBuildOptionsProto::default()
                    }),
                    ..crate::proto::CompileOptionsProto::default()
                }
                .encode_proto();
                assert_eq!(
                    multi_client
                        .resolve_executable_addressable_devices(&base_prog, &empty_da_opts)
                        .len(),
                    multi_client.addressable_device_indices.len()
                );
                let no_da_parts_opts = crate::proto::CompileOptionsProto {
                    executable_build_options: Some(crate::proto::ExecutableBuildOptionsProto {
                        num_replicas: 0,
                        num_partitions: 2,
                        device_assignment: None,
                        ..crate::proto::ExecutableBuildOptionsProto::default()
                    }),
                    ..crate::proto::CompileOptionsProto::default()
                }
                .encode_proto();
                assert_eq!(
                    multi_client
                        .resolve_executable_addressable_devices(&base_prog, &no_da_parts_opts)
                        .len(),
                    1
                );
                let zero_rep_da_opts = crate::proto::CompileOptionsProto {
                    executable_build_options: Some(crate::proto::ExecutableBuildOptionsProto {
                        device_assignment: Some(crate::proto::DeviceAssignmentProto {
                            replica_count: 0,
                            computation_count: 0,
                            computation_devices: Vec::new(),
                        }),
                        ..crate::proto::ExecutableBuildOptionsProto::default()
                    }),
                    ..crate::proto::CompileOptionsProto::default()
                }
                .encode_proto();
                assert_eq!(
                    multi_client
                        .resolve_executable_addressable_devices(&base_prog, &zero_rep_da_opts)
                        .len(),
                    multi_client.addressable_device_indices.len()
                );
                let unmatched_da_opts = crate::proto::CompileOptionsProto {
                    executable_build_options: Some(crate::proto::ExecutableBuildOptionsProto {
                        num_replicas: 1,
                        num_partitions: 1,
                        device_ordinal: 1,
                        device_assignment: Some(crate::proto::DeviceAssignmentProto {
                            replica_count: 2,
                            computation_count: 1,
                            computation_devices: vec![crate::proto::ComputationDeviceProto {
                                replica_device_ids: vec![-1, 9999],
                            }],
                        }),
                        ..crate::proto::ExecutableBuildOptionsProto::default()
                    }),
                    ..crate::proto::CompileOptionsProto::default()
                }
                .encode_proto();
                assert_eq!(
                    multi_client
                        .resolve_executable_addressable_devices(&base_prog, &unmatched_da_opts),
                    vec![DeviceId(1)]
                );
                let oob_ord_opts = crate::proto::CompileOptionsProto {
                    executable_build_options: Some(crate::proto::ExecutableBuildOptionsProto {
                        num_replicas: 1,
                        num_partitions: 0,
                        device_ordinal: 999,
                        device_assignment: Some(crate::proto::DeviceAssignmentProto {
                            replica_count: 2,
                            computation_count: 1,
                            computation_devices: vec![crate::proto::ComputationDeviceProto {
                                replica_device_ids: vec![9999],
                            }],
                        }),
                        ..crate::proto::ExecutableBuildOptionsProto::default()
                    }),
                    ..crate::proto::CompileOptionsProto::default()
                }
                .encode_proto();
                assert_eq!(
                    multi_client
                        .resolve_executable_addressable_devices(&base_prog, &oob_ord_opts)
                        .len(),
                    multi_client.addressable_device_indices.len()
                );
                let matched_da_opts = crate::proto::CompileOptionsProto {
                    executable_build_options: Some(crate::proto::ExecutableBuildOptionsProto {
                        device_assignment: Some(crate::proto::DeviceAssignmentProto {
                            replica_count: 2,
                            computation_count: 1,
                            computation_devices: vec![crate::proto::ComputationDeviceProto {
                                replica_device_ids: vec![0, 1],
                            }],
                        }),
                        ..crate::proto::ExecutableBuildOptionsProto::default()
                    }),
                    ..crate::proto::CompileOptionsProto::default()
                }
                .encode_proto();
                assert_eq!(
                    multi_client
                        .resolve_executable_addressable_devices(&base_prog, &matched_da_opts),
                    vec![DeviceId(0), DeviceId(1)]
                );

                // 2. execute_on_device_with_host_io (including zero-sized output, Send/Recv errors, out-of-range output_slot, deleted input, deleted executable)
                let host_io_mlir = br"module @hio {
            func.func @main(%arg0: tensor<4xf32>) -> (tensor<4xf32>, tensor<0xf32>) {
                %t = stablehlo.send %arg0 {channel_id = 3} : (tensor<4xf32>) -> tensor<4xf32>
                %r = stablehlo.recv %t {channel_id = 4} : (tensor<4xf32>) -> tensor<4xf32>
                %s = stablehlo.add %arg0, %r : tensor<4xf32>
                %z = stablehlo.constant dense<[]> : tensor<0xf32>
                func.return %s, %z : tensor<4xf32>, tensor<0xf32>
            }
        }";
                if let Ok(mut hio_exec) =
                    multi_client.compile_and_load("mlir", host_io_mlir, &matched_da_opts)
                {
                    PjrtCoreLoadedExecutable::write_register_slot(&mut [], 0, Vec::new());
                    let zero_sh = Shape {
                        element_type: ElementType::F32,
                        dims: vec![0],
                        dynamic_dims: vec![false],
                        layout: MemoryLayout::default_tpu_tiled(1),
                    };
                    let mut h_prog = hio_exec.executable.program.clone();
                    h_prog.output_shapes.push(zero_sh);
                    if let Some(b0) = h_prog.instruction_bundles.first_mut() {
                        b0.output_slot = 999;
                    }
                    if let Some(b1) = h_prog.instruction_bundles.get_mut(1) {
                        b1.output_slot = 999;
                    }
                    h_prog.output_slots = vec![999];
                    hio_exec.executable = PjrtCoreExecutable::new(h_prog);

                    let f32_4 = Shape {
                        element_type: ElementType::F32,
                        dims: vec![4],
                        dynamic_dims: vec![false],
                        layout: MemoryLayout::default_tpu_tiled(1),
                    };
                    if let Ok(in_b0) =
                        multi_client.buffer_from_host(DeviceId(0), f32_4, &[0_u8; 16])
                    {
                        let ok_outs = hio_exec.execute_on_device_with_host_io(
                            DeviceId(0),
                            MemorySpaceId(0),
                            &[&in_b0],
                            |_ch, _bytes| Ok(()),
                            |_ch| Ok(vec![0_u8; 16]),
                        );
                        assert!(ok_outs.is_ok());
                        assert!(
                            hio_exec
                                .execute_on_device_with_host_io(
                                    DeviceId(0),
                                    MemorySpaceId(0),
                                    &[&in_b0],
                                    |_ch, _bytes| Err(LibTpuError::ProfilerNotActive),
                                    |_ch| Ok(vec![0_u8; 16]),
                                )
                                .is_err()
                        );
                        assert!(
                            hio_exec
                                .execute_on_device_with_host_io(
                                    DeviceId(0),
                                    MemorySpaceId(0),
                                    &[&in_b0],
                                    |_ch, _bytes| Ok(()),
                                    |_ch| Err(LibTpuError::ProfilerNotActive),
                                )
                                .is_err()
                        );
                        let _ = in_b0.delete();
                        assert!(
                            hio_exec
                                .execute_on_device_with_host_io(
                                    DeviceId(0),
                                    MemorySpaceId(0),
                                    &[&in_b0],
                                    |_ch, _bytes| Ok(()),
                                    |_ch| Ok(vec![0_u8; 16]),
                                )
                                .is_err()
                        );
                    }
                    hio_exec.delete();
                    assert!(
                        hio_exec
                            .execute_on_device_with_host_io(
                                DeviceId(0),
                                MemorySpaceId(0),
                                &[],
                                |_ch, _bytes| Ok(()),
                                |_ch| Ok(Vec::new()),
                            )
                            .is_err()
                    );
                    assert!(hio_exec.execute_all_devices(MemorySpaceId(0), &[]).is_err());
                }

                // 3. execute_all_devices (non-collective & collective across 2 devices, zero-sized output, out-of-range output_slot, deleted buffer)
                let coll_mlir = br#"module @coll {
            func.func @main(%arg0: tensor<4xf32>) -> (tensor<4xf32>, tensor<0xf32>) {
                %a = stablehlo.add %arg0, %arg0 : tensor<4xf32>
                %g = "stablehlo.all_gather"(%a) {all_gather_dim = 0 : i64} : (tensor<4xf32>) -> tensor<4xf32>
                %z = stablehlo.constant dense<[]> : tensor<0xf32>
                func.return %g, %z : tensor<4xf32>, tensor<0xf32>
            }
        }"#;
                if let Ok(non_coll_exec) =
                    multi_client.compile_and_load("mlir", b"add_f32", &matched_da_opts)
                    && let Ok(mut coll_exec) =
                        multi_client.compile_and_load("mlir", coll_mlir, &matched_da_opts)
                {
                    let f32_4 = Shape {
                        element_type: ElementType::F32,
                        dims: vec![4],
                        dynamic_dims: vec![false],
                        layout: MemoryLayout::default_tpu_tiled(1),
                    };
                    if let (Ok(d0_buf), Ok(d1_buf)) = (
                        multi_client.buffer_from_host(DeviceId(0), f32_4.clone(), &[0_u8; 16]),
                        multi_client.buffer_from_host(DeviceId(1), f32_4, &[0_u8; 16]),
                    ) {
                        let s0 = [&d0_buf];
                        let s1 = [&d1_buf];
                        assert!(
                            non_coll_exec
                                .execute_all_devices(MemorySpaceId(0), &[&s0, &s1])
                                .is_ok()
                        );
                        assert!(
                            coll_exec
                                .execute_all_devices(MemorySpaceId(0), &[&s0, &s1])
                                .is_ok()
                        );

                        let mut c_prog = coll_exec.executable.program.clone();
                        c_prog.output_shapes.push(Shape {
                            element_type: ElementType::F32,
                            dims: vec![0],
                            dynamic_dims: vec![false],
                            layout: MemoryLayout::default_tpu_tiled(1),
                        });
                        for b in &mut c_prog.instruction_bundles {
                            if b.opcode == crate::compiler::TpuOpCode::AllGather {
                                b.output_slot = 999;
                            }
                        }
                        c_prog.output_slots = vec![999];
                        coll_exec.executable = PjrtCoreExecutable::new(c_prog);
                        assert!(
                            coll_exec
                                .execute_all_devices(MemorySpaceId(0), &[&s0, &s1])
                                .is_ok()
                        );
                        // Also test 1-device collective `execute_all_devices` (`num_devs <= 1 == true`)
                        coll_exec.addressable_devices = vec![DeviceId(0)];
                        assert!(
                            coll_exec
                                .execute_all_devices(MemorySpaceId(0), &[&s0])
                                .is_ok()
                        );
                        coll_exec.addressable_devices = vec![DeviceId(0), DeviceId(1)];

                        let _ = d1_buf.delete();
                        assert!(
                            coll_exec
                                .execute_all_devices(MemorySpaceId(0), &[&s0, &s1])
                                .is_err()
                        );
                        assert!(
                            non_coll_exec
                                .execute_all_devices(MemorySpaceId(0), &[&s0, &s1])
                                .is_err()
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn test_usage_md_section5_rust_core_snippet() -> LibTpuResult<()> {
    let mut cfg = TpuInitConfig::default();
    cfg.apply_init_args("--tpu_generation=v6e --tpu_chips_per_host_bounds=1,1,1")?;

    let client = PjrtCoreClient::from_config(&cfg);
    let shape = Shape::new(ElementType::F32, vec![4], None, None)?;

    let lhs_bytes: Vec<u8> = [1.0_f32, 2.0, 3.0, 4.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let rhs_bytes: Vec<u8> = [10.0_f32, 20.0, 30.0, 40.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();

    let b0 = client.buffer_from_host(DeviceId(0), shape.clone(), &lhs_bytes)?;
    let b1 = client.buffer_from_host(DeviceId(0), shape, &rhs_bytes)?;

    let mlir = br"
      module @add {
        func.func public @main(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
          %0 = stablehlo.add %a, %b : tensor<4xf32>
          return %0 : tensor<4xf32>
        }
      }
    ";

    let loaded = client.compile_and_load("mlir", mlir, b"")?;
    let outputs = loaded.execute_on_device(DeviceId(0), MemorySpaceId(0), &[&b0, &b1])?;
    let raw = outputs
        .first()
        .map(PjrtCoreBuffer::to_host_bytes)
        .transpose()?
        .unwrap_or_default();

    let vals: Vec<f32> = raw
        .chunks_exact(4)
        .map(|c| {
            let mut arr = [0_u8; 4];
            arr.copy_from_slice(c);
            f32::from_le_bytes(arr)
        })
        .collect();
    assert_eq!(vals, vec![11.0_f32, 22.0, 33.0, 44.0]);
    let stream = PjrtCoreCopyToDeviceStream::new(16, 4);
    let staged = stream.shared_staged_bytes();
    staged.lock().extend_from_slice(&[1, 2, 3, 4]);
    assert_eq!(stream.shared_staged_bytes().lock().len(), 4);
    Ok(())
}
