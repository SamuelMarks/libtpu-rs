//! Phase 8 tests for `MegaScale` congestion, `RapidEye`, and 16–1024-chip optical pods.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use crate::proto::LibTpuErrorStatusProtoExt as _;
use crate::proto::ProtoSchemaMessage as _;

#[test]
#[allow(clippy::too_many_lines)]
fn phase8_megascale_multisocket_dcn_congestion_action_graph_and_rapideye() -> LibTpuResult<()> {
    assert_ne!(compute_megascale_payload_checksum(b"megascale"), 0);

    // 1. Congestion controller (BBRv2 & TIMELY, ECN backoff, high-RTT backoff, unseen channel, pacing)
    let mut bbr = MegascaleCongestionController::default();
    let w_fast = bbr.on_ack_sample(0, 65_536, 20_000, false);
    assert!(w_fast.cwnd_bytes > 262_144);
    let w_ecn = bbr.on_ack_sample(0, 4096, 30_000, true);
    assert_eq!(w_ecn.ecn_marked_packets, 1);
    let _ = bbr.on_ack_sample(0, 4096, 500_000, false);
    let w_new = bbr.on_ack_sample(99, 8192, 25_000, false);
    assert_eq!(w_new.channel_id, 99);
    assert!(bbr.compute_pacing_delay_ns(0, 4096) > 0);
    assert!(bbr.compute_pacing_delay_ns(777, 4096) > 0);

    let mut timely = MegascaleCongestionController::new(
        MegascaleCongestionControlConfigProto {
            algorithm_name: String::from("TIMELY"),
            initial_cwnd_bytes: 65_536,
            min_cwnd_bytes: 8_192,
            max_cwnd_bytes: 1_048_576,
            active_windows: vec![MegascaleCongestionWindowStateProto {
                channel_id: 0,
                cwnd_bytes: 65_536,
                rtt_nanoseconds: 20_000,
                ecn_marked_packets: 0,
                pacing_rate_gbps: 25,
            }],
        },
        0,
        20_000,
    );
    let w_timely = timely.on_ack_sample(0, 4096, 200_000, false);
    assert!(w_timely.cwnd_bytes < 65_536);

    // 2. Multi-socket TCP/DCN striped transport & Hierarchical DCN+ICI collectives
    let transport = MegaScaleMultiSocketTransport::new(4, true, bbr);
    let raw_transport = MegaScaleMultiSocketTransport::new(2, false, timely);
    let echoed = raw_transport.striped_send_receive("raw_k", 0, 0, b"striped_hello_world")?;
    assert_eq!(echoed, b"striped_hello_world");

    // Validation errors on empty / mismatched slice counts
    assert!(
        HierarchicalDcnIciRuntime::execute_hierarchical_all_reduce(
            &transport,
            ChipCoordinates::new(2, 1, 1),
            &[],
            ElementType::F32,
            CollectiveReductionOp::Sum,
        )
        .is_err()
    );
    assert!(
        HierarchicalDcnIciRuntime::execute_hierarchical_all_reduce(
            &transport,
            ChipCoordinates::new(2, 1, 1),
            &[Vec::new()],
            ElementType::F32,
            CollectiveReductionOp::Sum,
        )
        .is_err()
    );
    assert!(
        HierarchicalDcnIciRuntime::execute_hierarchical_all_gather(
            &transport,
            ChipCoordinates::new(2, 1, 1),
            &[],
            ElementType::F32,
        )
        .is_err()
    );

    let s0c0 = ElementType::F32.pack_from_f64_slice(&[1.0, 2.0, 3.0, 4.0]);
    let s0c1 = ElementType::F32.pack_from_f64_slice(&[2.0, 3.0, 4.0, 5.0]);
    let s1c0 = ElementType::F32.pack_from_f64_slice(&[3.0, 4.0, 5.0, 6.0]);
    let s1c1 = ElementType::F32.pack_from_f64_slice(&[4.0, 5.0, 6.0, 7.0]);
    let slices = vec![vec![s0c0, s0c1], vec![s1c0, s1c1]];

    for op in [
        CollectiveReductionOp::Sum,
        CollectiveReductionOp::Product,
        CollectiveReductionOp::Min,
        CollectiveReductionOp::Max,
    ] {
        let (ar_out, sched) = HierarchicalDcnIciRuntime::execute_hierarchical_all_reduce(
            &transport,
            ChipCoordinates::new(2, 1, 1),
            &slices,
            ElementType::F32,
            op,
        )?;
        assert!(sched.hierarchical_ici_then_dcn);
        if op == CollectiveReductionOp::Sum {
            let first_buf = ar_out
                .first()
                .and_then(|s| s.first())
                .map_or(&[][..], Vec::as_slice);
            let vals = ElementType::F32.unpack_to_f64_vec(first_buf);
            assert_eq!(vals, vec![10.0, 14.0, 18.0, 22.0]);
        }
    }

    let rs_out = HierarchicalDcnIciRuntime::execute_hierarchical_reduce_scatter(
        &transport,
        ChipCoordinates::new(2, 1, 1),
        &slices,
        ElementType::F32,
        CollectiveReductionOp::Sum,
    )?;
    let ag_out = HierarchicalDcnIciRuntime::execute_hierarchical_all_gather(
        &transport,
        ChipCoordinates::new(2, 1, 1),
        &rs_out,
        ElementType::F32,
    )?;
    let ag_second = ag_out
        .get(1)
        .and_then(|s| s.get(1))
        .map_or(&[][..], Vec::as_slice);
    assert_eq!(
        ElementType::F32.unpack_to_f64_vec(ag_second),
        vec![10.0, 14.0, 18.0, 22.0]
    );

    // 3. Full 16-op MegaScaleActionGraphRunner
    let empty_mb_transport =
        MegaScaleMultiSocketTransport::new(1, false, MegascaleCongestionController::default());
    let mut ext = BTreeMap::new();
    ext.insert(
        String::from("device_0"),
        ElementType::F32.pack_from_f64_slice(&[4.0, 8.0]),
    );
    ext.insert(
        String::from("peer_buf"),
        ElementType::F32.pack_from_f64_slice(&[2.0, 3.0]),
    );

    let act = |index: i32,
               inputs: Vec<MegaScaleActionInputProto>,
               action: Option<mega_scale_action::Action>| MegaScaleActionProto {
        index,
        inputs,
        action,
    };
    let inp_idx = |i: i32| MegaScaleActionInputProto {
        source: Some(mega_scale_action::input::Source::ActionIndex(i)),
    };
    let inp_ext = |k: &str| MegaScaleActionInputProto {
        source: Some(mega_scale_action::input::Source::ExternalKey(String::from(
            k,
        ))),
    };
    let inp_none = MegaScaleActionInputProto { source: None };

    let graph = MegaScaleActionGraphProto {
        id: String::from("full_16_action_graph"),
        actions: vec![
            // Empty mailbox NetworkReceive zero-fill branch before any send
            act(
                0,
                Vec::new(),
                Some(mega_scale_action::Action::NetworkReceive(
                    mega_scale_action::NetworkReceive {
                        done_key: String::from("not_yet"),
                        buffer_size: 8,
                        dcn_topology_level: Some(0),
                        device_bound: false,
                    },
                )),
            ),
            act(
                0,
                vec![inp_idx(999), inp_ext("missing_ext"), inp_none],
                Some(mega_scale_action::Action::PrepareInput(
                    mega_scale_action::PrepareInput {
                        buffer: None,
                        host_command_action: None,
                        device_id: 0,
                    },
                )),
            ),
            act(
                0,
                vec![inp_idx(1)],
                Some(mega_scale_action::Action::PrepareInput(
                    mega_scale_action::PrepareInput {
                        buffer: None,
                        host_command_action: None,
                        device_id: 99,
                    },
                )),
            ),
            act(
                0,
                vec![inp_idx(1)],
                Some(mega_scale_action::Action::DeviceToHost(
                    mega_scale_action::DeviceToHost::default(),
                )),
            ),
            act(
                0,
                vec![inp_idx(3)],
                Some(mega_scale_action::Action::DeviceToHostDone(
                    mega_scale_action::DeviceToHostDone {},
                )),
            ),
            act(
                0,
                vec![inp_idx(4)],
                Some(mega_scale_action::Action::Slice(mega_scale_action::Slice {
                    offset: 0,
                    size: 8,
                })),
            ),
            act(
                0,
                vec![inp_idx(5)],
                Some(mega_scale_action::Action::Compress(
                    mega_scale_action::Compress::default(),
                )),
            ),
            act(
                0,
                vec![inp_idx(6)],
                Some(mega_scale_action::Action::Decompress(
                    mega_scale_action::Decompress::default(),
                )),
            ),
            act(
                0,
                vec![inp_idx(7)],
                Some(mega_scale_action::Action::NetworkSendPrepare(
                    mega_scale_action::NetworkSendPrepare::default(),
                )),
            ),
            act(
                0,
                vec![inp_idx(8)],
                Some(mega_scale_action::Action::NetworkSend(
                    mega_scale_action::NetworkSend {
                        transfer_info: None,
                        dcn_topology_level: Some(1),
                        ragged_shard_index: None,
                    },
                )),
            ),
            act(
                0,
                vec![inp_idx(9)],
                Some(mega_scale_action::Action::NetworkSendDone(
                    mega_scale_action::NetworkSendDone { total_bytes: 8 },
                )),
            ),
            // Exact key hit & fallback mailbox hit in NetworkReceive
            act(
                0,
                vec![inp_idx(10)],
                Some(mega_scale_action::Action::NetworkReceive(
                    mega_scale_action::NetworkReceive {
                        done_key: String::from("graph_full_16_action_graph_lvl_1"),
                        buffer_size: 8,
                        dcn_topology_level: Some(1),
                        device_bound: true,
                    },
                )),
            ),
            act(
                0,
                vec![inp_idx(11)],
                Some(mega_scale_action::Action::NetworkReceive(
                    mega_scale_action::NetworkReceive {
                        done_key: String::from("fallback_latest_entry"),
                        buffer_size: 8,
                        dcn_topology_level: None,
                        device_bound: false,
                    },
                )),
            ),
            act(
                0,
                vec![inp_idx(12), inp_ext("peer_buf")],
                Some(mega_scale_action::Action::Compute(
                    mega_scale_action::Compute {
                        operation: 2, // MAX
                        ..mega_scale_action::Compute::default()
                    },
                )),
            ),
            act(
                0,
                vec![inp_idx(13), inp_ext("peer_buf")],
                Some(mega_scale_action::Action::Compute(
                    mega_scale_action::Compute {
                        operation: 3, // MIN
                        ..mega_scale_action::Compute::default()
                    },
                )),
            ),
            act(
                0,
                vec![inp_idx(12), inp_ext("peer_buf")],
                Some(mega_scale_action::Action::Compute(
                    mega_scale_action::Compute {
                        operation: 4, // PRODUCT
                        ..mega_scale_action::Compute::default()
                    },
                )),
            ),
            act(
                0,
                vec![inp_idx(15), inp_ext("peer_buf")],
                Some(mega_scale_action::Action::SimulatedChannel(
                    mega_scale_action::SimulatedChannel {
                        bytes_txed: 8,
                        bytes_per_h2d: vec![8],
                        operation: Some(1), // SUM
                        group_size: Some(2),
                        data_type: None,
                    },
                )),
            ),
            act(
                0,
                vec![inp_idx(16)],
                Some(mega_scale_action::Action::HostToDevice(
                    mega_scale_action::HostToDevice::default(),
                )),
            ),
            act(
                0,
                vec![inp_idx(17)],
                Some(mega_scale_action::Action::HostToDeviceDone(
                    mega_scale_action::HostToDeviceDone {},
                )),
            ),
            act(
                0,
                vec![inp_idx(18)],
                Some(mega_scale_action::Action::PrepareOutput(
                    mega_scale_action::PrepareOutput::default(),
                )),
            ),
            act(0, vec![inp_idx(19)], None),
            act(
                21,
                vec![inp_idx(20)],
                Some(mega_scale_action::Action::End(mega_scale_action::End {})),
            ),
        ],
        ..MegaScaleActionGraphProto::default()
    };

    let (final_bytes, telem) =
        MegaScaleFullActionGraphRunner::execute_graph(&graph, &ext, &empty_mb_transport)?;
    // (4*2 + 2, 8*3 + 3) = (10.0, 27.0)
    assert_eq!(
        ElementType::F32.unpack_to_f64_vec(&final_bytes),
        vec![10.0, 27.0]
    );
    assert_eq!(telem.pending_graphs.len(), 1);

    // Corrupt Decompress action error branch
    let bad_decomp_graph = MegaScaleActionGraphProto {
        id: String::from("bad_decomp"),
        actions: vec![act(
            0,
            Vec::new(),
            Some(mega_scale_action::Action::Decompress(
                mega_scale_action::Decompress::default(),
            )),
        )],
        ..MegaScaleActionGraphProto::default()
    };
    let mut bad_ext = BTreeMap::new();
    bad_ext.insert(String::from("k"), vec![0xFF, 0xFF]);
    assert!(
        MegaScaleFullActionGraphRunner::execute_graph(
            &bad_decomp_graph,
            &bad_ext,
            &empty_mb_transport
        )
        .is_err()
    );

    // 4. RapidEyeInfo & RapidEyeErrorDigestProto telemetry (both hang and unrecoverable causes)
    let (hang_err, hang_digest) = RapidEyeTelemetryBuilder::build_error_and_digest(
        TpuGeneration::V7x,
        1,
        2,
        4,
        rapid_eye_error_digest_proto::Cause::NetworkingIssue,
        "transformer_step",
        "DCN slice 1 timeout",
    );
    assert!(
        hang_err
            .runtime_state
            .as_ref()
            .and_then(|s| s.rapid_eye_info.as_ref())
            .is_some()
    );
    assert_eq!(
        hang_digest.potential_cause,
        rapid_eye_error_digest_proto::Cause::NetworkingIssue as i32
    );
    assert!(LibTpuError::from_megascale_runtime_error_proto(&hang_err).is_err());

    let (hw_err, hw_digest) = RapidEyeTelemetryBuilder::build_error_and_digest(
        TpuGeneration::V6e,
        0,
        0,
        2,
        rapid_eye_error_digest_proto::Cause::BadTpuChip,
        "matmul_kernel",
        "HBM ECC uncorrectable",
    );
    assert_eq!(
        hw_digest.potential_cause,
        rapid_eye_error_digest_proto::Cause::BadTpuChip as i32
    );
    assert!(LibTpuError::from_megascale_runtime_error_proto(&hw_err).is_err());
    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn phase8_exhaustive_wire_and_router_branch_edges() -> LibTpuResult<()> {
    // 1. CoordinationService KV wait wakeup, AliveTasks filter/disconnected, PollForError healthy disconnected
    let mut server = CoordinationGrpcServer::start("127.0.0.1:0", 2)?;
    let client = CoordinationGrpcClient::new(server.local_addr());
    let t0 = CoordinatedTaskProto {
        job_name: String::from("jax_worker"),
        task_id: 0,
        recoverable: false,
    };
    let t1 = CoordinatedTaskProto {
        job_name: String::from("jax_worker"),
        task_id: 1,
        recoverable: false,
    };
    // PollForError on unregistered task (`tasks.get == None`)
    let _ = client.poll_for_error(&PollForErrorRequestProto {
        source_task: Some(t0.clone()),
    })?;
    let _ = client.register_task(&RegisterTaskRequestProto {
        incarnation: 1,
        source_task: Some(t0.clone()),
    })?;
    let _ = client.register_task(&RegisterTaskRequestProto {
        incarnation: 2,
        source_task: Some(t1.clone()),
    })?;
    // GetAliveTasks filtering out connected t1 (`filter_keys.contains == false`)
    let only_t0 = client.get_alive_tasks(&GetAliveTasksRequestProto {
        requesting_task: Some(t0.clone()),
        tasks: vec![t0.clone()],
    })?;
    assert_eq!(only_t0.alive_tasks.len(), 1);
    // Disconnect t1 -> PollForError on disconnected task (`state != TaskstateError`) & GetAliveTasks skips disconnected
    let _ = client.shutdown_task(&ShutdownTaskRequestProto {
        source_task: Some(t1.clone()),
    })?;
    let _ = client.poll_for_error(&PollForErrorRequestProto {
        source_task: Some(t1),
    })?;
    let after_disc = client.get_alive_tasks(&GetAliveTasksRequestProto {
        requesting_task: Some(t0),
        tasks: Vec::new(),
    })?;
    assert_eq!(after_disc.alive_tasks.len(), 1);

    // Concurrent GetKeyValue waking before timeout (`timed_out() == false`)
    let addr = server.local_addr();
    std::thread::scope(|s| -> LibTpuResult<()> {
        let writer = s.spawn(move || {
            std::thread::sleep(Duration::from_millis(15));
            let c = CoordinationGrpcClient::new(addr);
            c.insert_key_value(&InsertKeyValueRequestProto {
                kv: Some(KeyValueEntryProto {
                    key: String::from("delayed_key"),
                    value: b"arrived".to_vec(),
                }),
                allow_overwrite: true,
            })
        });
        let got = client.get_key_value(&GetKeyValueRequestProto {
            key: String::from("delayed_key"),
        })?;
        assert_eq!(got.kv.map(|k| k.value), Some(b"arrived".to_vec()));
        let _ = writer.join().map_err(|_| LibTpuError::InternalError {
            context: String::from("join"),
        })??;
        Ok(())
    })?;

    // Raw HTTP/2 server stream: SETTINGS(ACK) (`flags = 0x1`) + multi-chunk DATA (`flags = 0` then `END_STREAM`)
    {
        let mut raw_cli = TcpStream::connect(addr)?;
        raw_cli.write_all(HTTP2_CLIENT_PREFACE)?;
        Http2Frame {
            frame_type: Http2FrameType::Settings,
            flags: 0x1, // ACK flag set
            stream_id: 0,
            payload: Vec::new(),
        }
        .write_to(&mut raw_cli)?;
        let hdr_bytes = HpackCodec::encode_headers(&[
            (":method", "POST"),
            (":path", "/tensorflow.CoordinationService/DeleteKeyValue"),
        ]);
        Http2Frame {
            frame_type: Http2FrameType::Headers,
            flags: 0x4,
            stream_id: 3,
            payload: hdr_bytes,
        }
        .write_to(&mut raw_cli)?;
        let req_env = GrpcProtoEnvelope::frame(
            &DeleteKeyValueRequestProto {
                key: String::from("delayed_key"),
                is_directory: false,
            }
            .encode_proto(),
            false,
        );
        let (part1, part2) = req_env.split_at(2);
        Http2Frame {
            frame_type: Http2FrameType::Data,
            flags: 0, // non-END_STREAM chunk
            stream_id: 3,
            payload: part1.to_vec(),
        }
        .write_to(&mut raw_cli)?;
        Http2Frame {
            frame_type: Http2FrameType::Data,
            flags: 0x1, // END_STREAM chunk
            stream_id: 3,
            payload: part2.to_vec(),
        }
        .write_to(&mut raw_cli)?;
        raw_cli.flush()?;
        let _ = Http2Frame::read_from(&mut raw_cli)?;
    }
    server.shutdown();

    // Custom HTTP/2 mock server testing Client branches: WINDOW_UPDATE, empty body HEADERS(END_STREAM), and DATA(END_STREAM)
    for send_data_end_stream in [false, true] {
        let mock_listener = TcpListener::bind("127.0.0.1:0")?;
        let mock_addr = mock_listener.local_addr()?;
        std::thread::scope(|s| -> LibTpuResult<()> {
            s.spawn(move || {
                if let Ok((mut srv, _)) = mock_listener.accept() {
                    let mut pref = [0_u8; 24];
                    let _ = srv.read_exact(&mut pref);
                    while let Ok(f) = Http2Frame::read_from(&mut srv) {
                        if f.frame_type == Http2FrameType::Data && (f.flags & 0x1) != 0 {
                            break;
                        }
                    }
                    let _ = Http2Frame {
                        frame_type: Http2FrameType::WindowUpdate,
                        flags: 0,
                        stream_id: 0,
                        payload: 4096_u32.to_be_bytes().to_vec(),
                    }
                    .write_to(&mut srv);
                    let ok_hdrs =
                        HpackCodec::encode_headers(&[(":status", "200"), ("grpc-status", "0")]);
                    if send_data_end_stream {
                        let _ = Http2Frame {
                            frame_type: Http2FrameType::Headers,
                            flags: 0x4,
                            stream_id: 1,
                            payload: ok_hdrs,
                        }
                        .write_to(&mut srv);
                        let body = GrpcProtoEnvelope::frame(
                            &ResetTaskResponseProto {}.encode_proto(),
                            false,
                        );
                        let _ = Http2Frame {
                            frame_type: Http2FrameType::Data,
                            flags: 0x1, // END_STREAM directly on DATA
                            stream_id: 1,
                            payload: body,
                        }
                        .write_to(&mut srv);
                    } else {
                        let _ = Http2Frame {
                            frame_type: Http2FrameType::Headers,
                            flags: 0x5, // END_HEADERS | END_STREAM with empty resp_data
                            stream_id: 1,
                            payload: ok_hdrs,
                        }
                        .write_to(&mut srv);
                    }
                    let _ = srv.flush();
                    let _ = srv.shutdown(std::net::Shutdown::Write);
                    let mut d = [0_u8; 32];
                    while let Ok(n) = srv.read(&mut d) {
                        if n == 0 {
                            break;
                        }
                    }
                }
            });
            let c = CoordinationGrpcClient::new(mock_addr);
            let _ = c.reset_task(&ResetTaskRequestProto { source_task: None })?;
            Ok(())
        })?;
    }

    // 2. ICI 2D vs full 3D twisted-torus synthesis (`VcForceHigh`, `dim == 2`, out-of-range CollectivePermute, lazy bool edges)
    let off_win = SubsliceWindow::new(ChipCoordinates::new(1, 1, 1), ChipCoordinates::new(2, 2, 2));
    assert!(!off_win.contains(ChipCoordinates::new(0, 1, 1)));
    assert!(!off_win.contains(ChipCoordinates::new(1, 0, 1)));
    assert!(!off_win.contains(ChipCoordinates::new(1, 4, 1)));
    assert!(!off_win.contains(ChipCoordinates::new(1, 1, 0)));
    assert!(!off_win.contains(ChipCoordinates::new(1, 1, 4)));

    let _ = TwistedTorusMeshSpec::from_generation_and_bounds(
        TpuGeneration::V7x,
        ChipCoordinates::new(4, 8, 6),
    );
    let _ = TwistedTorusMeshSpec::from_generation_and_bounds(
        TpuGeneration::V7x,
        ChipCoordinates::new(4, 8, 10),
    );

    let router_2d = DeadlockFreeIciRouter::new(TpuGeneration::V6e, ChipCoordinates::new(4, 4, 1));
    let rt_2d = router_2d.synthesize_ici_routing_table_proto("v6e_2d")?;
    assert_eq!(rt_2d.torus_dimension, 2);
    assert!(!rt_2d.is_twisted_torus);

    let mut router_3d =
        DeadlockFreeIciRouter::new(TpuGeneration::V4, ChipCoordinates::new(4, 4, 4));
    let rt_3d = router_3d.synthesize_ici_routing_table_proto("v4_full_3d")?;
    assert_eq!(rt_3d.torus_dimension, 3);
    assert!(rt_3d.is_twisted_torus);
    let sp_3d = router_3d.synthesize_superpod_ici_network_config("v4_full_sp")?;
    assert_eq!(sp_3d.configs.len(), 64);

    assert!(
        router_3d
            .set_subslice_window(SubsliceWindow::new(
                ChipCoordinates::new(0, 2, 0),
                ChipCoordinates::new(2, 4, 2)
            ))
            .is_err()
    );
    assert!(
        router_3d
            .set_subslice_window(SubsliceWindow::new(
                ChipCoordinates::new(0, 0, 2),
                ChipCoordinates::new(2, 2, 4)
            ))
            .is_err()
    );
    router_3d.set_subslice_window(SubsliceWindow::new(
        ChipCoordinates::new(0, 0, 0),
        ChipCoordinates::new(4, 4, 4),
    ))?;
    assert_eq!(router_3d.effective_axis_wrap(), (true, true, true));
    router_3d.set_subslice_window(SubsliceWindow::new(
        ChipCoordinates::new(1, 0, 0),
        ChipCoordinates::new(2, 2, 2),
    ))?;
    assert!(
        router_3d
            .compute_deadlock_free_route(
                ChipCoordinates::new(0, 0, 0),
                ChipCoordinates::new(1, 0, 0)
            )
            .is_err()
    );
    router_3d.mark_chip_faulty(ChipCoordinates::new(2, 0, 0));
    assert!(
        router_3d
            .compute_deadlock_free_route(
                ChipCoordinates::new(1, 0, 0),
                ChipCoordinates::new(2, 0, 0)
            )
            .is_err()
    );

    let _ = IciCollectiveEngine::reduce_pair_typed(
        &[0, 1],
        &[1, 0],
        ElementType::Pred,
        CollectiveReductionOp::Sum,
    );
    let _ = IciCollectiveEngine::reduce_pair_typed(
        &[0, 1],
        &[1, 0],
        ElementType::Pred,
        CollectiveReductionOp::Min,
    );

    let cp_oob = IciCollectiveEngine::execute_collective_permute_routed(
        &router_2d,
        &[ChipCoordinates::new(0, 0, 0)],
        &[vec![1, 2, 3, 4]],
        &[(99, 99)],
    )?;
    assert_eq!(cp_oob.len(), 1);

    // 3. MegaScale stripe header/checksum error branches & inconsistent slice chip count error
    let transport =
        MegaScaleMultiSocketTransport::new(1, false, MegascaleCongestionController::default());
    assert!(
        HierarchicalDcnIciRuntime::execute_hierarchical_all_reduce(
            &transport,
            ChipCoordinates::new(2, 1, 1),
            &[vec![vec![0_u8; 8], vec![0_u8; 8]], vec![vec![0_u8; 8]]],
            ElementType::F32,
            CollectiveReductionOp::Sum,
        )
        .is_err()
    );

    // Missing header, bad checksum, and has_checksum=false on accept_and_verify_stripe
    let cases = [
        (
            MegascaleSendRequestProto {
                request_header: None,
                payload: Vec::new(),
            },
            true,
        ),
        (
            MegascaleSendRequestProto {
                request_header: Some(crate::proto::MegascaleTransferBufferRequestProto {
                    has_checksum: true,
                    checksum: 0xDEAD_u64,
                    ..crate::proto::MegascaleTransferBufferRequestProto::default()
                }),
                payload: vec![1, 2, 3, 4],
            },
            true,
        ),
        (
            MegascaleSendRequestProto {
                request_header: Some(crate::proto::MegascaleTransferBufferRequestProto {
                    has_checksum: false,
                    ..crate::proto::MegascaleTransferBufferRequestProto::default()
                }),
                payload: vec![7, 8],
            },
            false,
        ),
    ];
    for (req_msg, expect_err) in cases {
        let l = TcpListener::bind("127.0.0.1:0")?;
        let a = l.local_addr()?;
        std::thread::scope(|s| -> LibTpuResult<()> {
            let sender = s.spawn(move || -> LibTpuResult<()> {
                let mut cli = TcpStream::connect(a)?;
                let enc = req_msg.encode_proto();
                let len = u32::try_from(enc.len()).unwrap_or(0);
                cli.write_all(&len.to_be_bytes())?;
                cli.write_all(&enc)?;
                cli.flush()?;
                let mut ack_buf = [0_u8; 64];
                let _ = cli.read(&mut ack_buf);
                Ok(())
            });
            let res = MegaScaleMultiSocketTransport::accept_and_verify_stripe(&l);
            assert_eq!(res.is_err(), expect_err);
            sender.join().map_err(|_| LibTpuError::InternalError {
                context: String::from("join"),
            })?
        })?;
    }

    // Non-blocking listener accept error exit branch on CoordinationGrpcServer::run_accept_loop
    let nb_listener = TcpListener::bind("127.0.0.1:0")?;
    nb_listener.set_nonblocking(true)?;
    CoordinationGrpcServer::run_accept_loop(
        &nb_listener,
        &Arc::new(CoordinationServiceState::default()),
        &std::sync::atomic::AtomicBool::new(false),
    );

    // Non-wrapped (2,2,1) subslice effective_axis_wrap (`wx == false`, `wy == false`, `wz == false`)
    let mut small_2d =
        DeadlockFreeIciRouter::new(TpuGeneration::V6e, ChipCoordinates::new(2, 2, 1));
    small_2d.set_subslice_window(SubsliceWindow::new(
        ChipCoordinates::new(0, 0, 0),
        ChipCoordinates::new(2, 2, 1),
    ))?;
    assert_eq!(small_2d.effective_axis_wrap(), (false, false, false));

    // Fault-injected striped_send_receive exercising sender/receiver error propagation
    let faulty_transport =
        MegaScaleMultiSocketTransport::new(1, false, MegascaleCongestionController::default())
            .with_checksum_fault_injection(true);
    assert!(
        faulty_transport
            .striped_send_receive("fault_k", 0, 0, b"boom")
            .is_err()
    );
    assert!(
        HierarchicalDcnIciRuntime::execute_hierarchical_all_reduce(
            &faulty_transport,
            ChipCoordinates::new(1, 1, 1),
            &[vec![vec![0_u8; 4]], vec![vec![0_u8; 4]]],
            ElementType::F32,
            CollectiveReductionOp::Sum,
        )
        .is_err()
    );
    assert!(
        HierarchicalDcnIciRuntime::execute_hierarchical_all_gather(
            &faulty_transport,
            ChipCoordinates::new(1, 1, 1),
            &[vec![vec![0_u8; 4]], vec![vec![0_u8; 4]]],
            ElementType::F32,
        )
        .is_err()
    );

    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn phase8_hybrid_optical_ici_rdma_and_dcn_fallback_16_64_256_chips() -> LibTpuResult<()> {
    use super::DistributedCoordinator;
    use super::megascale::{
        HybridOpticalIciPodRuntime, IciPortHardwareStatus, MultiHostPodCollectiveOp,
        MultiHostTransportSelection,
    };
    use crate::hal::{IciLinkHealthFlags, OpticalPcsLockFlags};
    use crate::types::{IciPortId, SerdesLaneRateGbps};

    // 1. Wire codec roundtrip + short buffer error + invalid lane rate error
    assert!(IciPortHardwareStatus::decode_bytes(&[0_u8; 12]).is_err());
    let mut bad_rate_raw = [0_u8; IciPortHardwareStatus::WIRE_BYTES];
    bad_rate_raw[14..16].copy_from_slice(&75_u16.to_le_bytes());
    assert!(IciPortHardwareStatus::decode_bytes(&bad_rate_raw).is_err());

    let coord_svc = DistributedCoordinator::new();
    let dcn_tx =
        MegaScaleMultiSocketTransport::new(2, false, MegascaleCongestionController::default());

    // Empty host announcements and empty/mismatched host buffer validation errors
    assert!(
        HybridOpticalIciPodRuntime::discover_optical_torus_via_coordinator(
            &coord_svc,
            TpuGeneration::V4,
            ChipCoordinates::new(2, 2, 4),
            9001,
            &[],
        )
        .is_err()
    );
    assert!(
        HybridOpticalIciPodRuntime::execute_hybrid_pod_collective(
            &coord_svc,
            &dcn_tx,
            TpuGeneration::V4,
            ChipCoordinates::new(2, 2, 4),
            ChipCoordinates::new(2, 2, 1),
            9002,
            &[],
            MultiHostPodCollectiveOp::AllReduce,
            &[],
            ElementType::F32,
            CollectiveReductionOp::Sum,
        )
        .is_err()
    );
    assert!(
        HybridOpticalIciPodRuntime::execute_hybrid_pod_collective(
            &coord_svc,
            &dcn_tx,
            TpuGeneration::V4,
            ChipCoordinates::new(2, 2, 4),
            ChipCoordinates::new(2, 2, 1),
            9003,
            &[],
            MultiHostPodCollectiveOp::AllReduce,
            &[vec![vec![0_u8; 16], vec![0_u8; 16]], vec![vec![0_u8; 16]]],
            ElementType::F32,
            CollectiveReductionOp::Sum,
        )
        .is_err()
    );

    let healthy_pcs = OpticalPcsLockFlags::PCS_ALIGNED
        | OpticalPcsLockFlags::LANE_DESKEWED
        | OpticalPcsLockFlags::CREDIT_READY;

    let build_healthy_announcements = |tpu_gen: TpuGeneration,
                                       bounds: ChipCoordinates,
                                       chips_per_host: usize,
                                       rate_gbps: u16|
     -> LibTpuResult<Vec<(i32, Vec<IciPortHardwareStatus>)>> {
        let router = DeadlockFreeIciRouter::new(tpu_gen, bounds);
        let coords = router.active_healthy_coordinates();
        let lane_rate = SerdesLaneRateGbps::from_gbps(rate_gbps)?;
        let nominal_health = IciLinkHealthFlags::nominal_healthy_for_generation(tpu_gen);
        let num_ports = tpu_gen.ici_link_count().min(6);
        let mut hosts = Vec::new();
        for (h_idx, chunk) in coords.chunks(chips_per_host).enumerate() {
            let mut ports = Vec::new();
            for &c in chunk {
                for p in 0..num_ports {
                    #[allow(clippy::cast_possible_truncation)]
                    let pid = IciPortId(p as u8);
                    let peer_id = router
                        .neighbor_along_port(c, pid)
                        .map_or(0, |(nbr, _)| router.chip_id_of(nbr));
                    ports.push(IciPortHardwareStatus {
                        local_coord: c,
                        port_id: pid,
                        peer_global_chip_id: peer_id,
                        pcs_lock_flags: healthy_pcs,
                        health_flags: nominal_health,
                        lane_rate,
                        fec_symbol_errors: 0,
                        credit_stall_cycles: 0,
                    });
                }
            }
            hosts.push((i32::try_from(h_idx).unwrap_or(0), ports));
        }
        Ok(hosts)
    };

    // 2. Simulate `v4-16` (4 hosts x 4 chips, `(2,2,4)`), `v5litepod-16` (4 hosts x 4 chips, `(4,4,1)`),
    //    `v4-64` (16 hosts x 4 chips, `(4,4,4)` 3D twisted torus with VC0/VC1 dateline wrap),
    //    and `v6e-256` (64 hosts x 4 chips, `(16,16,1)` 2D torus at 800 Gbps)!
    let mut barrier_seq = 10_000_u64;
    for (tpu_gen, global_bounds, rate_gbps, expected_chips) in [
        (
            TpuGeneration::V4,
            ChipCoordinates::new(2, 2, 4),
            200_u16,
            16_usize,
        ),
        (
            TpuGeneration::V5e,
            ChipCoordinates::new(4, 4, 1),
            400_u16,
            16_usize,
        ),
        (
            TpuGeneration::V4,
            ChipCoordinates::new(4, 4, 4),
            200_u16,
            64_usize,
        ),
        (
            TpuGeneration::V6e,
            ChipCoordinates::new(16, 16, 1),
            800_u16,
            256_usize,
        ),
    ] {
        let chips_per_host = 4_usize;
        let num_hosts = expected_chips / chips_per_host;
        let announcements =
            build_healthy_announcements(tpu_gen, global_bounds, chips_per_host, rate_gbps)?;
        assert_eq!(announcements.len(), num_hosts);

        // Input tensor per chip: `expected_chips` `f32` elements (`1.0_f32` per element) so ReduceScatter/AllToAll divide evenly
        let chip_payload: Vec<u8> = vec![1.0_f32; expected_chips]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let host_buffers: Vec<Vec<Vec<u8>>> = vec![vec![chip_payload; chips_per_host]; num_hosts];

        // Exercise primary Optical ICI RDMA across AllReduce, ReduceScatter, AllGather, and AllToAll on 16-chip & AllReduce on 64/256-chip
        let ops: &[MultiHostPodCollectiveOp] = if expected_chips == 16 {
            &[
                MultiHostPodCollectiveOp::AllReduce,
                MultiHostPodCollectiveOp::ReduceScatter,
                MultiHostPodCollectiveOp::AllGather,
                MultiHostPodCollectiveOp::AllToAll,
            ]
        } else {
            &[MultiHostPodCollectiveOp::AllReduce]
        };

        for &op in ops {
            barrier_seq += 1;
            let rep = HybridOpticalIciPodRuntime::execute_hybrid_pod_collective(
                &coord_svc,
                &dcn_tx,
                tpu_gen,
                global_bounds,
                ChipCoordinates::new(2, 2, 1),
                barrier_seq,
                &announcements,
                op,
                &host_buffers,
                ElementType::F32,
                CollectiveReductionOp::Sum,
            )?;
            assert_eq!(
                rep.transport_selected,
                MultiHostTransportSelection::OpticalIciRdmaPrimary
            );
            assert_eq!(rep.routing_tables_programmed, expected_chips);
            assert!(rep.bar2_unicast_csr_words >= expected_chips);
            assert_ne!(rep.bar0_routing_ctrl_csr, 0);
            assert!(rep.stall_summary.is_none());
            assert!(rep.error_digest_event.is_none());
            assert_eq!(rep.outputs.len(), num_hosts);
        }
    }

    // 3. Inject live optical link degradations (PCS link down, FEC symbol warn > threshold, credit stall timeout)
    //    on `v4-16` and verify BFS fault-bypass rerouting + Stepwatch stall summary + MegascaleErrorDigestEvent +
    //    seamless pooled TCP `MegaScaleMultiSocketTransport` drain across all 4 collective ops!
    let v4_16_bounds = ChipCoordinates::new(2, 2, 4);
    let base_v4_16 = build_healthy_announcements(TpuGeneration::V4, v4_16_bounds, 4, 200)?;
    let chip_16_f32: Vec<u8> = vec![1.0_f32; 16]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let v4_16_bufs = vec![vec![chip_16_f32; 4]; 4];

    for (fault_idx, op) in [
        (0_usize, MultiHostPodCollectiveOp::AllReduce),
        (1_usize, MultiHostPodCollectiveOp::ReduceScatter),
        (2_usize, MultiHostPodCollectiveOp::AllGather),
        (3_usize, MultiHostPodCollectiveOp::AllToAll),
    ] {
        let mut degraded = base_v4_16.clone();
        if let Some((_, first_host_ports)) = degraded.first_mut()
            && let Some(p0) = first_host_ports.first_mut()
        {
            match fault_idx {
                0 => {
                    // PCS link down + LINK_FAULT
                    p0.pcs_lock_flags = OpticalPcsLockFlags::LINK_FAULT;
                    p0.health_flags.remove(IciLinkHealthFlags::PCS_ALIGN_LOCKED);
                }
                1 => {
                    // FEC symbol errors exceeding DEFAULT_FEC_WARN_THRESHOLD
                    p0.fec_symbol_errors =
                        HybridOpticalIciPodRuntime::DEFAULT_FEC_WARN_THRESHOLD + 50;
                }
                2 => {
                    // Credit stall cycle timeout
                    p0.credit_stall_cycles = 5_000;
                }
                _ => {
                    // Explicit CREDIT_STALL_FAULT flag
                    p0.health_flags |= IciLinkHealthFlags::CREDIT_STALL_FAULT;
                }
            }
        }
        barrier_seq += 1;
        let fb_rep = HybridOpticalIciPodRuntime::execute_hybrid_pod_collective(
            &coord_svc,
            &dcn_tx,
            TpuGeneration::V4,
            v4_16_bounds,
            ChipCoordinates::new(2, 2, 1),
            barrier_seq,
            &degraded,
            op,
            &v4_16_bufs,
            ElementType::F32,
            CollectiveReductionOp::Sum,
        )?;
        assert!(matches!(
            fb_rep.transport_selected,
            MultiHostTransportSelection::MegaScaleDcnFallback { rerouted_links } if rerouted_links >= 1
        ));
        assert!(fb_rep.stall_summary.is_some());
        assert!(fb_rep.error_digest_event.is_some());
        assert_eq!(fb_rep.outputs.len(), 4);
    }

    // Cover `is_optical_link_healthy` (`LINK_FAULT` with `req_pcs` set, and missing `req_health` with `req_pcs` set),
    // `chips_per_host == 0` error branch, and duplicate/unknown-port degraded announcements:
    let sample_healthy = base_v4_16
        .first()
        .and_then(|(_, ps)| ps.first())
        .copied()
        .ok_or_else(|| LibTpuError::InvalidArgument {
            parameter: "base_v4_16",
            reason: String::from("empty healthy announcements"),
        })?;
    let mut link_fault_only = sample_healthy;
    link_fault_only.pcs_lock_flags |= OpticalPcsLockFlags::LINK_FAULT;
    assert!(!link_fault_only.is_optical_link_healthy(1_000));

    let mut missing_health_lock = sample_healthy;
    missing_health_lock.health_flags = IciLinkHealthFlags::empty();
    assert!(!missing_health_lock.is_optical_link_healthy(1_000));

    assert!(
        HybridOpticalIciPodRuntime::execute_hybrid_pod_collective(
            &coord_svc,
            &dcn_tx,
            TpuGeneration::V4,
            v4_16_bounds,
            ChipCoordinates::new(2, 2, 1),
            999_001,
            &base_v4_16,
            MultiHostPodCollectiveOp::AllReduce,
            &[Vec::new()],
            ElementType::F32,
            CollectiveReductionOp::Sum,
        )
        .is_err()
    );

    let mut dup_and_oob_ports = base_v4_16;
    if let Some((_, first_ports)) = dup_and_oob_ports.first_mut() {
        let mut degraded_dup = sample_healthy;
        degraded_dup.fec_symbol_errors = 5_000;
        first_ports.push(degraded_dup);
        first_ports.push(degraded_dup);
        let mut degraded_oob = degraded_dup;
        degraded_oob.port_id = IciPortId(99);
        first_ports.push(degraded_oob);
    }
    let _ = HybridOpticalIciPodRuntime::discover_optical_torus_via_coordinator(
        &coord_svc,
        TpuGeneration::V4,
        v4_16_bounds,
        999_002,
        &dup_and_oob_ports,
    )?;

    Ok(())
}

/// Deterministically simulates `16`, `64`, `256`, and `1024`-chip multi-host optical `SerDes` RDMA pod collectives (`OpticalRdmaTransportPort`),
///
/// mid-step optical link drop -> live BFS reroute -> 8-rail `MSG_ZEROCOPY` DCN drain, `RaggedAllToAll`, and `OpticalRdmaPodCollectiveError`.
#[test]
#[allow(clippy::too_many_lines)]
fn phase8_pod_16_64_256_1024_optical_port_bfs_reroute_and_zerocopy_dcn() -> LibTpuResult<()> {
    use super::ici::{IciPortHealthTelemetry, SimulatedOpticalRdmaPort};
    use super::megascale::{
        HybridOpticalIciPodRuntime, MultiHostPodCollectiveOp, MultiHostTransportSelection,
    };
    use crate::hal::{EmulatedKernelDriverBackend, IciLinkHealthFlags, OpticalPcsLockFlags};
    use crate::types::IciPortId;

    // 1. `MultiHostTopologyHandshake::infer_pod_torus_bounds_for_slice` across all slice sizes
    assert!(
        MultiHostTopologyHandshake::infer_pod_torus_bounds_for_slice(TpuGeneration::V5p, 0)
            .is_err()
    );
    assert_eq!(
        MultiHostTopologyHandshake::infer_pod_torus_bounds_for_slice(TpuGeneration::V5p, 1)?,
        ChipCoordinates::new(1, 1, 1)
    );
    assert_eq!(
        MultiHostTopologyHandshake::infer_pod_torus_bounds_for_slice(TpuGeneration::V5e, 4)?,
        ChipCoordinates::new(2, 2, 1)
    );
    assert_eq!(
        MultiHostTopologyHandshake::infer_pod_torus_bounds_for_slice(TpuGeneration::V5e, 16)?,
        ChipCoordinates::new(4, 4, 1)
    );
    assert_eq!(
        MultiHostTopologyHandshake::infer_pod_torus_bounds_for_slice(TpuGeneration::V4, 16)?,
        ChipCoordinates::new(2, 2, 4)
    );
    assert_eq!(
        MultiHostTopologyHandshake::infer_pod_torus_bounds_for_slice(TpuGeneration::V6e, 64)?,
        ChipCoordinates::new(8, 8, 1)
    );
    assert_eq!(
        MultiHostTopologyHandshake::infer_pod_torus_bounds_for_slice(TpuGeneration::V4, 64)?,
        ChipCoordinates::new(4, 4, 4)
    );
    assert_eq!(
        MultiHostTopologyHandshake::infer_pod_torus_bounds_for_slice(TpuGeneration::V6e, 256)?,
        ChipCoordinates::new(16, 16, 1)
    );
    assert_eq!(
        MultiHostTopologyHandshake::infer_pod_torus_bounds_for_slice(TpuGeneration::V5p, 256)?,
        ChipCoordinates::new(4, 8, 8)
    );
    assert_eq!(
        MultiHostTopologyHandshake::infer_pod_torus_bounds_for_slice(TpuGeneration::V5p, 1024)?,
        ChipCoordinates::new(8, 8, 16)
    );
    assert_eq!(
        MultiHostTopologyHandshake::infer_pod_torus_bounds_for_slice(TpuGeneration::V5p, 8960)?,
        ChipCoordinates::new(16, 20, 28)
    );
    assert_eq!(
        MultiHostTopologyHandshake::infer_pod_torus_bounds_for_slice(TpuGeneration::V5p, 12)?,
        ChipCoordinates::new(12, 1, 1)
    );
    for (gen_arm, chips_arm, expected_arm) in [
        (TpuGeneration::V5e, 8, ChipCoordinates::new(2, 4, 1)),
        (TpuGeneration::V5e, 32, ChipCoordinates::new(4, 8, 1)),
        (TpuGeneration::V5p, 32, ChipCoordinates::new(2, 4, 4)),
        (TpuGeneration::V5e, 128, ChipCoordinates::new(8, 16, 1)),
        (TpuGeneration::V5p, 128, ChipCoordinates::new(4, 4, 8)),
        (TpuGeneration::V5p, 512, ChipCoordinates::new(8, 8, 8)),
        (TpuGeneration::V5p, 2048, ChipCoordinates::new(8, 16, 16)),
        (TpuGeneration::V5p, 4096, ChipCoordinates::new(16, 16, 16)),
    ] {
        assert_eq!(
            MultiHostTopologyHandshake::infer_pod_torus_bounds_for_slice(gen_arm, chips_arm)?,
            expected_arm
        );
    }
    assert!(
        MultiHostTopologyHandshake::discover_multi_slice_pod_coordinates(
            crate::types::SliceId(0),
            TpuGeneration::V5p,
            crate::types::PodHostCount::new(1)?,
            0,
        )
        .is_err()
    );

    // 2. Multi-rail (8 lanes) `MSG_ZEROCOPY` transport configuration & pinned zero-copy framing
    let dcn_8rail =
        MegaScaleMultiSocketTransport::new(4, false, MegascaleCongestionController::default())
            .with_multi_rail_zerocopy(8, 50, true);
    assert_eq!(dcn_8rail.num_sockets, 8);
    assert_eq!(dcn_8rail.busy_poll_us, 50);
    assert!(dcn_8rail.enable_msg_zerocopy);
    let emu_sys = EmulatedKernelDriverBackend::new(4096);
    let sent_zc =
        dcn_8rail.send_pinned_frame_zerocopy_via_syscalls(&emu_sys, 5, b"pinned_hugepage_slab")?;
    assert_eq!(sent_zc, 4 + b"pinned_hugepage_slab".len());

    // 3. Invalid buffer topology guards on `execute_pod_collective_over_optical_port`
    let mut port_guard = SimulatedOpticalRdmaPort::new(TpuGeneration::V4);
    assert!(
        HybridOpticalIciPodRuntime::execute_pod_collective_over_optical_port(
            &mut port_guard,
            None,
            TpuGeneration::V4,
            ChipCoordinates::new(2, 2, 4),
            ChipCoordinates::new(2, 2, 1),
            MultiHostPodCollectiveOp::AllReduce,
            &[],
            ElementType::F32,
            CollectiveReductionOp::Sum,
        )
        .is_err()
    );
    assert!(
        HybridOpticalIciPodRuntime::execute_pod_collective_over_optical_port(
            &mut port_guard,
            None,
            TpuGeneration::V4,
            ChipCoordinates::new(2, 2, 4),
            ChipCoordinates::new(2, 2, 1),
            MultiHostPodCollectiveOp::AllReduce,
            &[Vec::new()],
            ElementType::F32,
            CollectiveReductionOp::Sum,
        )
        .is_err()
    );

    // 4. Deterministic `16`, `64`, `256`, and `1024`-chip optical SerDes RDMA pod collectives!
    for (gen_pod, slice_chips) in [
        (TpuGeneration::V4, 16_usize),
        (TpuGeneration::V4, 64_usize),
        (TpuGeneration::V6e, 256_usize),
        (TpuGeneration::V5p, 1024_usize),
    ] {
        let bounds =
            MultiHostTopologyHandshake::infer_pod_torus_bounds_for_slice(gen_pod, slice_chips)?;
        let chips_per_host = 4_usize;
        let num_hosts = slice_chips / chips_per_host;
        // 4 `f32` elements per chip on 1024-chip AllReduce (or `slice_chips` elements on 16-chip all-ops)
        let elem_cnt = if slice_chips == 16 { 16 } else { 4 };
        let chip_buf: Vec<u8> = vec![1.0_f32; elem_cnt]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let host_bufs = vec![vec![chip_buf; chips_per_host]; num_hosts];
        let ops: &[MultiHostPodCollectiveOp] = if slice_chips == 16 {
            &[
                MultiHostPodCollectiveOp::AllReduce,
                MultiHostPodCollectiveOp::ReduceScatter,
                MultiHostPodCollectiveOp::AllGather,
                MultiHostPodCollectiveOp::AllToAll,
                MultiHostPodCollectiveOp::RaggedAllToAll,
            ]
        } else {
            &[MultiHostPodCollectiveOp::AllReduce]
        };
        for &op in ops {
            let mut opt_port = SimulatedOpticalRdmaPort::new(gen_pod);
            let rep = HybridOpticalIciPodRuntime::execute_pod_collective_over_optical_port(
                &mut opt_port,
                Some(&dcn_8rail),
                gen_pod,
                bounds,
                ChipCoordinates::new(2, 2, 1),
                op,
                &host_bufs,
                ElementType::F32,
                CollectiveReductionOp::Sum,
            )?;
            assert_eq!(
                rep.transport_selected,
                MultiHostTransportSelection::OpticalIciRdmaPrimary
            );
            assert_eq!(rep.routing_tables_programmed, slice_chips);
            assert_eq!(opt_port.programmed_bar2_words, slice_chips * slice_chips);
            assert_eq!(opt_port.transmitted_rdma_packets, slice_chips);
            assert_ne!(opt_port.committed_bar0_ctrl, 0);
        }
    }

    // 5. Mid-step single optical link drop on `v4-16` -> live BFS fault-bypass reroute (`OpticalIciBfsRerouted`)
    let v4_16_bounds = ChipCoordinates::new(2, 2, 4);
    let chip_16_buf: Vec<u8> = vec![1.0_f32; 16]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let host_16_bufs = vec![vec![chip_16_buf; 4]; 4];
    let mut single_drop_port = SimulatedOpticalRdmaPort::new(TpuGeneration::V4);
    single_drop_port.inject_link_override(
        ChipCoordinates::new(0, 0, 0),
        IciPortId(0),
        OpticalPcsLockFlags::LINK_FAULT,
        IciPortHealthTelemetry {
            port_id: IciPortId(0),
            health_flags: IciLinkHealthFlags::UNCORRECTABLE_CRC_FAULT,
            fec_symbol_errors: 2_000,
            credit_stall_cycles: 0,
        },
    );
    let bfs_rep = HybridOpticalIciPodRuntime::execute_pod_collective_over_optical_port(
        &mut single_drop_port,
        Some(&dcn_8rail),
        TpuGeneration::V4,
        v4_16_bounds,
        ChipCoordinates::new(2, 2, 1),
        MultiHostPodCollectiveOp::AllReduce,
        &host_16_bufs,
        ElementType::F32,
        CollectiveReductionOp::Sum,
    )?;
    assert!(matches!(
        bfs_rep.transport_selected,
        MultiHostTransportSelection::OpticalIciBfsRerouted { rerouted_links } if rerouted_links >= 1
    ));

    // 6. Complete optical isolation of chip `(0, 0, 0)` across all 6 ports:
    //    - With `dcn_fallback: None` -> returns `LibTpuError::OpticalRdmaPodCollectiveError`
    //    - With `dcn_fallback: Some(&dcn_8rail)` -> drains seamlessly across `AllReduce`, `ReduceScatter`,
    //      `AllGather`, `AllToAll`, and `RaggedAllToAll`!
    let mut isolated_port = SimulatedOpticalRdmaPort::new(TpuGeneration::V4);
    for p_u8 in 0..6_u8 {
        isolated_port.inject_link_override(
            ChipCoordinates::new(0, 0, 0),
            IciPortId(p_u8),
            OpticalPcsLockFlags::LINK_FAULT,
            IciPortHealthTelemetry {
                port_id: IciPortId(p_u8),
                health_flags: IciLinkHealthFlags::UNCORRECTABLE_CRC_FAULT,
                fec_symbol_errors: 5_000,
                credit_stall_cycles: 100,
            },
        );
    }
    let no_fb_err = HybridOpticalIciPodRuntime::execute_pod_collective_over_optical_port(
        &mut isolated_port,
        None,
        TpuGeneration::V4,
        v4_16_bounds,
        ChipCoordinates::new(2, 2, 1),
        MultiHostPodCollectiveOp::AllReduce,
        &host_16_bufs,
        ElementType::F32,
        CollectiveReductionOp::Sum,
    );
    assert!(matches!(
        no_fb_err,
        Err(LibTpuError::OpticalRdmaPodCollectiveError(_))
    ));

    for op in [
        MultiHostPodCollectiveOp::AllReduce,
        MultiHostPodCollectiveOp::ReduceScatter,
        MultiHostPodCollectiveOp::AllGather,
        MultiHostPodCollectiveOp::AllToAll,
        MultiHostPodCollectiveOp::RaggedAllToAll,
    ] {
        let fb_ok = HybridOpticalIciPodRuntime::execute_pod_collective_over_optical_port(
            &mut isolated_port,
            Some(&dcn_8rail),
            TpuGeneration::V4,
            v4_16_bounds,
            ChipCoordinates::new(2, 2, 1),
            op,
            &host_16_bufs,
            ElementType::F32,
            CollectiveReductionOp::Sum,
        )?;
        assert!(matches!(
            fb_ok.transport_selected,
            MultiHostTransportSelection::MegaScaleDcnFallback { rerouted_links } if rerouted_links >= 1
        ));
        assert_eq!(fb_ok.outputs.len(), 4);
    }
    Ok(())
}
