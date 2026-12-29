//! Phase 8 tests for HTTP/2, HPACK, 19-RPC gRPC coordination, and 29-dtype torus collectives.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use crate::proto::ProtoSchemaMessage as _;

#[test]
fn phase8_http2_hpack_and_grpc_envelope_codecs_cover_all_branches() -> LibTpuResult<()> {
    assert_eq!(Http2FrameType::from_raw(0x0)?, Http2FrameType::Data);
    assert_eq!(Http2FrameType::from_raw(0x1)?, Http2FrameType::Headers);
    assert_eq!(Http2FrameType::from_raw(0x4)?, Http2FrameType::Settings);
    assert_eq!(Http2FrameType::from_raw(0x8)?, Http2FrameType::WindowUpdate);
    assert!(Http2FrameType::from_raw(0xFF).is_err());

    let big_frame = Http2Frame {
        frame_type: Http2FrameType::Data,
        flags: 0,
        stream_id: 1,
        payload: vec![0_u8; 0x0100_0000],
    };
    assert!(big_frame.encode().is_err());

    let ok_frame = Http2Frame {
        frame_type: Http2FrameType::Headers,
        flags: HTTP2_FLAG_END_HEADERS,
        stream_id: 3,
        payload: vec![1, 2, 3],
    };
    let mut wire = Vec::new();
    ok_frame.write_to(&mut wire)?;
    let mut cur = Cursor::new(wire);
    assert_eq!(Http2Frame::read_from(&mut cur)?, ok_frame);
    let mut short = Cursor::new(vec![0_u8; 4]);
    assert!(Http2Frame::read_from(&mut short).is_err());
    let mut trunc_body = Cursor::new(vec![0, 0, 5, 0, 0, 0, 0, 0, 1, 9, 9]);
    assert!(Http2Frame::read_from(&mut trunc_body).is_err());
    let mut bad_type = Cursor::new(vec![0, 0, 0, 0x77, 0, 0, 0, 0, 0]);
    assert!(Http2Frame::read_from(&mut bad_type).is_err());

    // HPACK varint7 & header roundtrips + error branches
    let long_val = "x".repeat(320);
    let hdrs = HpackCodec::encode_headers(&[
        (":method", "POST"),
        (":scheme", "http"),
        (":status", "200"),
        ("x-long", &long_val),
    ]);
    let decoded = HpackCodec::decode_headers(&hdrs)?;
    assert_eq!(decoded.get(":method").map(String::as_str), Some("POST"));
    assert_eq!(decoded.get(":scheme").map(String::as_str), Some("http"));
    assert_eq!(decoded.get(":status").map(String::as_str), Some("200"));
    assert_eq!(decoded.get("x-long"), Some(&long_val));

    let mut c0 = 0_usize;
    assert!(HpackCodec::decode_varint7(&[], &mut c0).is_err());
    let mut c1 = 0_usize;
    assert!(HpackCodec::decode_varint7(&[0x7F, 0x81], &mut c1).is_err());
    let mut med = Vec::new();
    HpackCodec::encode_varint7(&mut med, 140);
    let mut cm = 0_usize;
    assert_eq!(HpackCodec::decode_varint7(&med, &mut cm)?, 140);

    // Literal 0x40 & error cases in decode_headers
    assert!(HpackCodec::decode_headers(&[0x40, 5, b'a']).is_err());
    assert!(HpackCodec::decode_headers(&[0x10, 1, b'k', 5, b'v']).is_err());
    assert!(HpackCodec::decode_headers(&[0x00, 1, 0xFF, 1, b'v']).is_err());
    assert!(HpackCodec::decode_headers(&[0x00, 1, b'k', 1, 0xFF]).is_err());
    assert!(HpackCodec::decode_headers(&[0x99]).is_err());

    // gRPC 5-byte envelope (raw + Brotli + errors)
    let raw_env = GrpcProtoEnvelope::frame(b"hello_grpc", false);
    assert_eq!(GrpcProtoEnvelope::unframe(&raw_env)?, b"hello_grpc");
    let br_env = GrpcProtoEnvelope::frame(b"compressed_grpc_payload", true);
    assert_eq!(
        GrpcProtoEnvelope::unframe(&br_env)?,
        b"compressed_grpc_payload"
    );
    assert!(GrpcProtoEnvelope::unframe(&[0, 1]).is_err());
    assert!(GrpcProtoEnvelope::unframe(&[0, 0, 0, 0, 10, 1, 2]).is_err());
    assert!(GrpcProtoEnvelope::unframe(&[1, 0, 0, 0, 2, 0xFF, 0xFF]).is_err());
    assert!(GrpcProtoEnvelope::unframe(&[2, 0, 0, 0, 0]).is_err());
    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn phase8_coordination_service_grpc_all_19_rpcs_and_fault_paths() -> LibTpuResult<()> {
    let default_st = CoordinationServiceState::default();
    let zero_st = CoordinationServiceState::new(0, 42);
    let (unk_code, _, _) =
        zero_st.dispatch_unary_rpc("/tensorflow.CoordinationService/NoSuchRpc", &[]);
    assert_eq!(unk_code, PjrtErrorCode::Unimplemented as i32);
    let (bad_pb, _, _) =
        default_st.dispatch_unary_rpc("RegisterTask", &[0xFF, 0xFF, 0xFF, 0xFF, 0xFF]);
    assert_eq!(bad_pb, PjrtErrorCode::InvalidArgument as i32);

    let mut server = CoordinationGrpcServer::start("127.0.0.1:0", 1)?;
    let addr = server.local_addr();
    let client = CoordinationGrpcClient::new(addr);
    let br_client = CoordinationGrpcClient::new(addr).with_brotli_compression(true);

    // Unregistered heartbeat & shutdown errors
    let t0 = CoordinatedTaskProto {
        job_name: String::from("jax_worker"),
        task_id: 0,
        recoverable: false,
    };
    let t_empty_job = CoordinatedTaskProto {
        job_name: String::new(),
        task_id: 0,
        recoverable: false,
    };
    assert!(
        client
            .heartbeat(&HeartbeatRequestProto {
                incarnation: 10,
                source_task: Some(t0.clone()),
            })
            .is_err()
    );
    assert!(
        client
            .shutdown_task(&ShutdownTaskRequestProto {
                source_task: Some(t0.clone()),
            })
            .is_err()
    );

    // 1. RegisterTask (empty job name normalization, idempotent same incarnation, conflicting incarnation)
    let reg = client.register_task(&RegisterTaskRequestProto {
        incarnation: 100,
        source_task: Some(t_empty_job),
    })?;
    assert_eq!(reg.leader_incarnation, 0xC00D_2026_0000_0001);
    let _ = br_client.register_task(&RegisterTaskRequestProto {
        incarnation: 100,
        source_task: None,
    })?;
    assert!(
        client
            .register_task(&RegisterTaskRequestProto {
                incarnation: 999,
                source_task: Some(t0.clone()),
            })
            .is_err()
    );

    // 2. WaitForAllTasks (with device_info)
    let wait_resp = br_client.wait_for_all_tasks(&WaitForAllTasksRequestProto {
        source_task: Some(t0.clone()),
        device_info: Some(CoordinationDeviceInfoProto {
            device: vec![ProtobufAny {
                type_url: String::from("type.googleapis.com/tpu.Device"),
                value: vec![1, 2, 3],
            }],
        }),
    })?;
    assert_eq!(wait_resp.device_info.map_or(0, |d| d.device.len()), 1);

    // 5. Heartbeat (valid + mismatched incarnation)
    let hb = client.heartbeat(&HeartbeatRequestProto {
        incarnation: 100,
        source_task: Some(t0.clone()),
    })?;
    assert_eq!(hb.leader_incarnation, reg.leader_incarnation);
    assert!(
        client
            .heartbeat(&HeartbeatRequestProto {
                incarnation: 101,
                source_task: Some(t0.clone()),
            })
            .is_err()
    );

    // 8, 9, 18, 19: GetTaskState, WatchJobState, GetAliveTasks, PollForError
    let t1 = CoordinatedTaskProto {
        job_name: String::from("other_job"),
        task_id: 1,
        recoverable: false,
    };
    let ts = client.get_task_state(&GetTaskStateRequestProto {
        source_task: vec![t0.clone(), t1.clone()],
    })?;
    assert_eq!(ts.task_state.len(), 2);

    let wj1 = client.watch_job_state(&WatchJobStateRequestProto {
        job_name: String::new(),
        version_number: 0,
    })?;
    assert_eq!(wj1.task_state.len(), 1);
    let wj2 = client.watch_job_state(&WatchJobStateRequestProto {
        job_name: String::from("jax_worker"),
        version_number: 999,
    })?;
    assert_eq!(wj2.version_number, 1000);

    let alive_all = client.get_alive_tasks(&GetAliveTasksRequestProto {
        requesting_task: Some(t0.clone()),
        tasks: Vec::new(),
    })?;
    assert_eq!(alive_all.alive_tasks.len(), 1);
    let alive_filtered = client.get_alive_tasks(&GetAliveTasksRequestProto {
        requesting_task: None,
        tasks: vec![t0.clone()],
    })?;
    assert_eq!(alive_filtered.incarnations, vec![100]);
    let _ = client.poll_for_error(&PollForErrorRequestProto {
        source_task: Some(t0.clone()),
    })?;

    // 10..15: KV Store RPCs
    assert!(
        client
            .insert_key_value(&InsertKeyValueRequestProto {
                kv: None,
                allow_overwrite: false,
            })
            .is_err()
    );
    let _ = client.insert_key_value(&InsertKeyValueRequestProto {
        kv: Some(KeyValueEntryProto {
            key: String::from("dir/a"),
            value: b"val_a".to_vec(),
        }),
        allow_overwrite: false,
    })?;
    assert!(
        client
            .insert_key_value(&InsertKeyValueRequestProto {
                kv: Some(KeyValueEntryProto {
                    key: String::from("dir/a"),
                    value: b"dup".to_vec(),
                }),
                allow_overwrite: false,
            })
            .is_err()
    );
    let got_kv = br_client.get_key_value(&GetKeyValueRequestProto {
        key: String::from("dir/a"),
    })?;
    assert_eq!(got_kv.kv.map(|e| e.value), Some(b"val_a".to_vec()));
    assert!(
        client
            .get_key_value(&GetKeyValueRequestProto {
                key: String::from("missing_kv"),
            })
            .is_err()
    );
    let try_ok = client.try_get_key_value(&TryGetKeyValueRequestProto {
        key: String::from("dir/a"),
    })?;
    assert!(try_ok.kv.is_some());
    assert!(
        client
            .try_get_key_value(&TryGetKeyValueRequestProto {
                key: String::from("missing_kv"),
            })
            .is_err()
    );

    // IncrementKeyValue (new key, existing key, non-integer key, invalid UTF-8 key)
    let inc1 = client.increment_key_value(&IncrementKeyValueRequestProto {
        key: String::from("dir/counter"),
        increment: 5,
    })?;
    assert_eq!(inc1.kv.map(|e| e.value), Some(b"5".to_vec()));
    let inc2 = client.increment_key_value(&IncrementKeyValueRequestProto {
        key: String::from("dir/counter"),
        increment: 7,
    })?;
    assert_eq!(inc2.kv.map(|e| e.value), Some(b"12".to_vec()));
    assert!(
        client
            .increment_key_value(&IncrementKeyValueRequestProto {
                key: String::from("dir/a"),
                increment: 1,
            })
            .is_err()
    );
    let _ = client.insert_key_value(&InsertKeyValueRequestProto {
        kv: Some(KeyValueEntryProto {
            key: String::from("dir/bad_utf8"),
            value: vec![0xFF, 0xFE],
        }),
        allow_overwrite: true,
    })?;
    assert!(
        client
            .increment_key_value(&IncrementKeyValueRequestProto {
                key: String::from("dir/bad_utf8"),
                increment: 1,
            })
            .is_err()
    );

    let dir_list = client.get_key_value_dir(&GetKeyValueDirRequestProto {
        directory_key: String::from("dir/"),
    })?;
    assert_eq!(dir_list.kv.len(), 3);
    let _ = client.delete_key_value(&DeleteKeyValueRequestProto {
        key: String::from("dir/bad_utf8"),
        is_directory: false,
    })?;
    let _ = client.delete_key_value(&DeleteKeyValueRequestProto {
        key: String::from("dir/"),
        is_directory: true,
    })?;
    let empty_dir = client.get_key_value_dir(&GetKeyValueDirRequestProto {
        directory_key: String::from("dir/"),
    })?;
    assert_eq!(empty_dir.kv.len(), 0);

    // 16 & 17: Barrier (1-task pass, explicit 2-task timeout, pre-cancel, empty cancel_barrier error)
    let b_ok = client.barrier(&BarrierRequestProto {
        barrier_id: String::from("b_single"),
        barrier_timeout_in_ms: 0,
        tasks: Vec::new(),
        source_task: Some(t0.clone()),
        counter: 1,
    })?;
    assert_eq!(b_ok.counter, 1);
    assert!(
        client
            .cancel_barrier(&CancelBarrierRequestProto {
                barrier_id: String::new(),
                source_task: None,
                counter: 0,
            })
            .is_err()
    );
    let _ = client.cancel_barrier(&CancelBarrierRequestProto {
        barrier_id: String::from("b_precancel"),
        source_task: Some(t0.clone()),
        counter: 0,
    })?;
    assert!(
        client
            .barrier(&BarrierRequestProto {
                barrier_id: String::from("b_precancel"),
                barrier_timeout_in_ms: 50,
                tasks: Vec::new(),
                source_task: Some(t0.clone()),
                counter: 0,
            })
            .is_err()
    );
    assert!(
        client
            .barrier(&BarrierRequestProto {
                barrier_id: String::from("b_timeout"),
                barrier_timeout_in_ms: 25,
                tasks: vec![t0.clone(), t1],
                source_task: Some(t0.clone()),
                counter: 0,
            })
            .is_err()
    );

    // 3, 4, 6, 7: ShutdownTask, ReportErrorToTask, PollForError, ResetTask, ReportErrorToService
    let _ = client.shutdown_task(&ShutdownTaskRequestProto {
        source_task: Some(t0.clone()),
    })?;
    let _ = client.report_error_to_task(&ReportErrorToTaskRequestProto {
        error_code: 0,
        error_message: String::from("task0_fault"),
        error_payload: Some(CoordinationServiceErrorProto {
            is_reported_error: true,
            source_task: Some(t0.clone()),
        }),
    })?;
    let _ = client.report_error_to_task(&ReportErrorToTaskRequestProto {
        error_code: PjrtErrorCode::DataLoss as i32,
        error_message: String::from("task0_ecc"),
        error_payload: None,
    })?;
    assert!(
        client
            .poll_for_error(&PollForErrorRequestProto {
                source_task: Some(t0.clone()),
            })
            .is_err()
    );
    let _ = client.reset_task(&ResetTaskRequestProto {
        source_task: Some(t0.clone()),
    })?;
    let _ = client.register_task(&RegisterTaskRequestProto {
        incarnation: 200,
        source_task: Some(t0.clone()),
    })?;
    let _ = client.report_error_to_service(&ReportErrorToServiceRequestProto {
        error_code: 0,
        error_message: String::from("cluster_fault_default_code"),
        error_origin: None,
    })?;
    let _ = client.report_error_to_service(&ReportErrorToServiceRequestProto {
        error_code: PjrtErrorCode::Internal as i32,
        error_message: String::from("cluster_fault"),
        error_origin: Some(t0.clone()),
    })?;
    assert!(
        client
            .poll_for_error(&PollForErrorRequestProto {
                source_task: Some(t0.clone()),
            })
            .is_err()
    );
    let post_err_state = client.get_task_state(&GetTaskStateRequestProto {
        source_task: vec![t0],
    })?;
    assert_eq!(
        post_err_state.task_state.first().map(|i| i.state),
        Some(CoordinatedTaskStateProto::TaskstateError as i32)
    );
    server.shutdown();
    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn phase8_multihost_topology_handshake_and_concurrent_barrier_cancel() -> LibTpuResult<()> {
    // 1. Live 2-host topology discovery handshake
    let server = CoordinationGrpcServer::start("127.0.0.1:0", 2)?;
    let addr = server.local_addr();

    let (g0, g1) = std::thread::scope(|s| -> LibTpuResult<(usize, usize)> {
        let h0 = s.spawn(move || {
            let cli0 = CoordinationGrpcClient::new(addr);
            let loc0 = LocalTopologyProto {
                process_id: 0,
                boot_id: String::from("host0"),
                devices: vec![DistributedDeviceProto {
                    local_device_ordinal: 0,
                    ..DistributedDeviceProto::default()
                }],
                partition_index: 0,
                network_nodes: vec![String::from("tor0")],
            };
            MultiHostTopologyHandshake::exchange_cluster_topology(&cli0, &loc0, 1001)
        });
        let h1 = s.spawn(move || {
            let cli1 = CoordinationGrpcClient::new(addr).with_brotli_compression(true);
            let loc1 = LocalTopologyProto {
                process_id: 1,
                boot_id: String::from("host1"),
                devices: vec![DistributedDeviceProto {
                    local_device_ordinal: 0,
                    ..DistributedDeviceProto::default()
                }],
                partition_index: 1,
                network_nodes: vec![String::from("tor1")],
            };
            MultiHostTopologyHandshake::exchange_cluster_topology(&cli1, &loc1, 1002)
        });
        let r0 = h0.join().unwrap_or_else(|_| {
            Err(LibTpuError::InternalError {
                context: String::from("h0 join"),
            })
        })?;
        let r1 = h1.join().unwrap_or_else(|_| {
            Err(LibTpuError::InternalError {
                context: String::from("h1 join"),
            })
        })?;
        Ok((r0.processes.len(), r1.processes.len()))
    })?;
    assert_eq!((g0, g1), (2, 2));

    // 2. CancelBarrier waking an in-flight waiter, WaitForAllTasks timeout & service_error paths
    let srv_cancel = CoordinationGrpcServer::start("127.0.0.1:0", 2)?;
    let c_addr = srv_cancel.local_addr();
    let cancel_state = Arc::clone(&srv_cancel.state);
    std::thread::scope(|s| {
        s.spawn(move || {
            while cancel_state.tracked_barrier_count() == 0 {
                std::thread::yield_now();
            }
            let cli = CoordinationGrpcClient::new(c_addr);
            let _ = cli.cancel_barrier(&CancelBarrierRequestProto {
                barrier_id: String::from("live_cancel"),
                source_task: None,
                counter: 7,
            });
        });
        let cli_wait = CoordinationGrpcClient::new(c_addr);
        let res = cli_wait.barrier(&BarrierRequestProto {
            barrier_id: String::from("live_cancel"),
            barrier_timeout_in_ms: 10_000,
            tasks: Vec::new(),
            source_task: None,
            counter: 7,
        });
        assert!(res.is_err());
    });

    // Service error waking a barrier waiter & WaitForAllTasks failing on service_error
    let srv_err = CoordinationGrpcServer::start("127.0.0.1:0", 2)?;
    let e_addr = srv_err.local_addr();
    let err_state = Arc::clone(&srv_err.state);
    std::thread::scope(|s| {
        s.spawn(move || {
            while err_state.tracked_barrier_count() == 0 {
                std::thread::yield_now();
            }
            let cli = CoordinationGrpcClient::new(e_addr);
            let _ = cli.report_error_to_service(&ReportErrorToServiceRequestProto {
                error_code: PjrtErrorCode::Aborted as i32,
                error_message: String::from("abort_waiters"),
                error_origin: None,
            });
        });
        let cli_wait = CoordinationGrpcClient::new(e_addr);
        assert!(
            cli_wait
                .barrier(&BarrierRequestProto {
                    barrier_id: String::from("err_barrier"),
                    barrier_timeout_in_ms: 10_000,
                    tasks: Vec::new(),
                    source_task: None,
                    counter: 0,
                })
                .is_err()
        );
        assert!(
            cli_wait
                .wait_for_all_tasks(&WaitForAllTasksRequestProto {
                    source_task: None,
                    device_info: None,
                })
                .is_err()
        );
        assert!(
            cli_wait
                .barrier(&BarrierRequestProto {
                    barrier_id: String::from("post_err_barrier"),
                    barrier_timeout_in_ms: 1_000,
                    tasks: Vec::new(),
                    source_task: None,
                    counter: 1,
                })
                .is_err()
        );
    });

    // WaitForAllTasks timeout on 2-worker server with only 1 worker (check directly via short-lived state)
    let st_timeout = Arc::new(CoordinationServiceState::new(2, 55));
    let _ = st_timeout.dispatch_unary_rpc(
        "RegisterTask",
        &RegisterTaskRequestProto {
            incarnation: 1,
            source_task: None,
        }
        .encode_proto(),
    );
    let (wt_code, _, _) = st_timeout.dispatch_unary_rpc(
        "WaitForAllTasks",
        &WaitForAllTasksRequestProto {
            source_task: None,
            device_info: None,
        }
        .encode_proto(),
    );
    assert_eq!(wt_code, PjrtErrorCode::DeadlineExceeded as i32);

    // 2-worker WaitForAllTasks woken before deadline by worker 1 registering
    let st_wakeup = Arc::new(CoordinationServiceState::new(2, 56));
    let _ = st_wakeup.dispatch_unary_rpc(
        "RegisterTask",
        &RegisterTaskRequestProto {
            incarnation: 1,
            source_task: Some(CoordinatedTaskProto {
                job_name: String::from("w"),
                task_id: 0,
                recoverable: false,
            }),
        }
        .encode_proto(),
    );
    std::thread::scope(|s| {
        let st_bg = Arc::clone(&st_wakeup);
        s.spawn(move || {
            while st_bg.waiting_device_task_count() == 0 {
                std::thread::yield_now();
            }
            let _ = st_bg.dispatch_unary_rpc(
                "RegisterTask",
                &RegisterTaskRequestProto {
                    incarnation: 2,
                    source_task: Some(CoordinatedTaskProto {
                        job_name: String::from("w"),
                        task_id: 1,
                        recoverable: false,
                    }),
                }
                .encode_proto(),
            );
        });
        let (ok_code, _, _) = st_wakeup.dispatch_unary_rpc(
            "WaitForAllTasks",
            &WaitForAllTasksRequestProto {
                source_task: Some(CoordinatedTaskProto {
                    job_name: String::from("w"),
                    task_id: 0,
                    recoverable: false,
                }),
                device_info: None,
            }
            .encode_proto(),
        );
        assert_eq!(ok_code, 0);
    });

    // Raw HTTP/2 preface error & SETTINGS_ACK / WindowUpdate / END_STREAM-on-Data handling
    let raw_listener = TcpListener::bind("127.0.0.1:0")?;
    let raw_addr = raw_listener.local_addr()?;
    std::thread::scope(|s| {
        let st_ref = &st_timeout;
        s.spawn(|| {
            if let Ok((mut s1, _)) = raw_listener.accept() {
                assert!(serve_http2_unary_stream(&mut s1, st_ref).is_err());
            }
            if let Ok((mut s2, _)) = raw_listener.accept() {
                let _ = s2.read_exact_or_ignore();
                let _ = s2.write_all(HTTP2_CLIENT_PREFACE);
                let _ = Http2Frame {
                    frame_type: Http2FrameType::Settings,
                    flags: HTTP2_FLAG_ACK,
                    stream_id: 0,
                    payload: Vec::new(),
                }
                .write_to(&mut s2);
                let _ = Http2Frame {
                    frame_type: Http2FrameType::WindowUpdate,
                    flags: 0,
                    stream_id: 0,
                    payload: vec![0, 0, 16, 0],
                }
                .write_to(&mut s2);
                let _ = Http2Frame {
                    frame_type: Http2FrameType::Headers,
                    flags: HTTP2_FLAG_END_HEADERS,
                    stream_id: 1,
                    payload: HpackCodec::encode_headers(&[(":status", "200")]),
                }
                .write_to(&mut s2);
                let _ = Http2Frame {
                    frame_type: Http2FrameType::Data,
                    flags: HTTP2_FLAG_END_STREAM,
                    stream_id: 1,
                    payload: GrpcProtoEnvelope::frame(&[], false),
                }
                .write_to(&mut s2);
            }
        });
        if let Ok(mut bad_cli) = TcpStream::connect(raw_addr) {
            let _ = bad_cli.write_all(b"NOT_AN_HTTP2_PREFACE_24B");
        }
        let custom_cli = CoordinationGrpcClient::new(raw_addr);
        let _ = custom_cli.reset_task(&ResetTaskRequestProto { source_task: None });
    });
    Ok(())
}

/// Helper trait reading a standard client request burst from a custom mock HTTP/2 server socket.
trait ReadPrefaceBurst {
    /// Reads the client preface + request frames before writing a custom server response.
    fn read_exact_or_ignore(&mut self) -> LibTpuResult<()>;
}

impl ReadPrefaceBurst for TcpStream {
    fn read_exact_or_ignore(&mut self) -> LibTpuResult<()> {
        use std::io::Read;
        let mut p = [0_u8; 24];
        self.read_exact(&mut p)?;
        loop {
            let f = Http2Frame::read_from(self)?;
            if f.frame_type == Http2FrameType::Data && (f.flags & HTTP2_FLAG_END_STREAM) != 0 {
                break;
            }
        }
        Ok(())
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn phase8_ici_2d_and_3d_twisted_torus_router_and_all_29_element_collectives() -> LibTpuResult<()> {
    let z_win = SubsliceWindow::new(ChipCoordinates::new(0, 0, 0), ChipCoordinates::new(0, 0, 0));
    assert!(z_win.contains(ChipCoordinates::new(0, 0, 0)));
    assert!(!z_win.contains(ChipCoordinates::new(1, 0, 0)));

    // Mesh specs across 2D & all 4 3D TwistedTorusShapes
    let s2d = TwistedTorusMeshSpec::from_generation_and_bounds(
        TpuGeneration::V6e,
        ChipCoordinates::new(0, 0, 5),
    );
    assert_eq!(s2d.mesh_bounds, ChipCoordinates::new(1, 1, 1));
    assert_eq!(
        s2d.twisted_shape,
        SuperpodTwistedTorusShapeProto::TwistShapeUnspecified
    );
    let s3d_min = TwistedTorusMeshSpec::from_generation_and_bounds(
        TpuGeneration::V7x,
        ChipCoordinates::new(0, 0, 0),
    );
    assert_eq!(s3d_min.mesh_bounds, ChipCoordinates::new(1, 1, 1));

    let shape_cube_2x = TwistedTorusMeshSpec::from_generation_and_bounds(
        TpuGeneration::V4,
        ChipCoordinates::new(4, 4, 8),
    );
    assert_eq!(
        shape_cube_2x.twisted_shape,
        SuperpodTwistedTorusShapeProto::TwistShapeKK2k
    );
    let shape_wide_2x = TwistedTorusMeshSpec::from_generation_and_bounds(
        TpuGeneration::V5p,
        ChipCoordinates::new(4, 8, 8),
    );
    assert_eq!(
        shape_wide_2x.twisted_shape,
        SuperpodTwistedTorusShapeProto::TwistShapeK2k2k
    );
    let shape_tall_nx = TwistedTorusMeshSpec::from_generation_and_bounds(
        TpuGeneration::V7x,
        ChipCoordinates::new(4, 8, 12),
    );
    assert_eq!(
        shape_tall_nx.twisted_shape,
        SuperpodTwistedTorusShapeProto::TwistShapeK2kNk
    );
    let custom = TwistedTorusMeshSpec::from_generation_and_bounds(
        TpuGeneration::V7x,
        ChipCoordinates::new(4, 4, 4),
    );
    assert_eq!(
        custom.twisted_shape,
        SuperpodTwistedTorusShapeProto::TwistShapeCustomized
    );

    // 3D Twisted-Torus routing, VC0->VC1 dateline wrap, link/chip fault bypass, subslice clamping
    let mut router = DeadlockFreeIciRouter::new(TpuGeneration::V4, ChipCoordinates::new(4, 4, 4));
    assert_eq!(
        router
            .compute_deadlock_free_route(
                ChipCoordinates::new(0, 0, 0),
                ChipCoordinates::new(0, 0, 0)
            )?
            .len(),
        0
    );
    // Z-wrap (0,0,0) -> (3,0,3) crosses -Z twisted wrap link and transitions to VC1;
    // inverse +Z wrap (3,0,3) -> (0,0,0) also takes 1 hop on VC1.
    let z_wrap_hops = router.compute_deadlock_free_route(
        ChipCoordinates::new(0, 0, 0),
        ChipCoordinates::new(3, 0, 3),
    )?;
    assert_eq!(z_wrap_hops.len(), 1);
    assert!(
        z_wrap_hops
            .first()
            .is_some_and(|h| h.is_wrap_around && h.virtual_channel == 1)
    );
    let pos_z_wrap_hops = router.compute_deadlock_free_route(
        ChipCoordinates::new(3, 0, 3),
        ChipCoordinates::new(0, 0, 0),
    )?;
    assert_eq!(pos_z_wrap_hops.len(), 1);

    // Inject link fault on direct +X (0,0,0)->(1,0,0) and faulty chip (0,1,0); verify bypass succeeds
    router.mark_link_faulty(ChipCoordinates::new(0, 0, 0), ChipCoordinates::new(1, 0, 0));
    router.mark_chip_faulty(ChipCoordinates::new(0, 1, 0));
    let bypass = router.compute_deadlock_free_route(
        ChipCoordinates::new(0, 0, 0),
        ChipCoordinates::new(1, 0, 0),
    )?;
    assert!(bypass.len() >= 2);
    assert!(
        router
            .compute_deadlock_free_route(
                ChipCoordinates::new(0, 1, 0),
                ChipCoordinates::new(1, 0, 0)
            )
            .is_err()
    );

    // Subslice clamp validation & synthesis
    assert!(
        router
            .set_subslice_window(SubsliceWindow::new(
                ChipCoordinates::new(2, 0, 0),
                ChipCoordinates::new(3, 2, 2),
            ))
            .is_err()
    );
    router.set_subslice_window(SubsliceWindow::new(
        ChipCoordinates::new(0, 0, 0),
        ChipCoordinates::new(2, 2, 2),
    ))?;
    assert!(
        router
            .compute_deadlock_free_route(
                ChipCoordinates::new(0, 0, 0),
                ChipCoordinates::new(3, 0, 0)
            )
            .is_err()
    );
    let rtable = router.synthesize_ici_routing_table_proto("v4_subslice")?;
    assert!(
        !rtable.route_hops.is_empty(),
        "expected non-empty route_hops"
    );
    let sp_cfg = router.synthesize_superpod_ici_network_config("net_v4")?;
    assert_eq!(sp_cfg.configs.len(), 7); // 2x2x2 - 1 faulty chip

    // Single-chip superpod config & disconnected fault error
    let one_chip = DeadlockFreeIciRouter::new(TpuGeneration::V6e, ChipCoordinates::new(1, 1, 1));
    assert_eq!(
        one_chip
            .synthesize_superpod_ici_network_config("single")?
            .configs
            .len(),
        1
    );
    let mut isolated =
        DeadlockFreeIciRouter::new(TpuGeneration::V6e, ChipCoordinates::new(2, 1, 1));
    isolated.mark_link_faulty(ChipCoordinates::new(0, 0, 0), ChipCoordinates::new(1, 0, 0));
    assert!(
        isolated
            .compute_deadlock_free_route(
                ChipCoordinates::new(0, 0, 0),
                ChipCoordinates::new(1, 0, 0)
            )
            .is_err()
    );

    // Schedules (`0`, `1`, `3`, `4` participants across MultiRing, MeshTorus2d3d, HalvingDoubling)
    assert_eq!(
        IciCollectiveEngine::build_schedule(
            IciCollectiveAlgorithm::MultiRing,
            1,
            ChipCoordinates::new(1, 1, 1)
        )
        .phases
        .len(),
        0
    );
    assert_eq!(
        IciCollectiveEngine::build_schedule(
            IciCollectiveAlgorithm::MultiRing,
            4,
            ChipCoordinates::new(2, 2, 1)
        )
        .phases
        .len(),
        6
    );
    assert_eq!(
        IciCollectiveEngine::build_schedule(
            IciCollectiveAlgorithm::MeshTorus2d3d,
            6,
            ChipCoordinates::new(2, 2, 2)
        )
        .phases
        .len(),
        3
    );
    assert_eq!(
        IciCollectiveEngine::build_schedule(
            IciCollectiveAlgorithm::HalvingDoubling,
            3,
            ChipCoordinates::new(3, 1, 1)
        )
        .phases
        .len(),
        2
    );

    // Empty buffer edge cases
    assert_eq!(
        IciCollectiveEngine::execute_all_reduce_scheduled(
            IciCollectiveAlgorithm::MultiRing,
            ChipCoordinates::new(2, 1, 1),
            &[],
            ElementType::F32,
            CollectiveReductionOp::Sum,
        )
        .0
        .len(),
        0
    );
    assert_eq!(
        IciCollectiveEngine::execute_reduce_scatter_scheduled(
            IciCollectiveAlgorithm::MultiRing,
            ChipCoordinates::new(2, 1, 1),
            &[],
            ElementType::F32,
            CollectiveReductionOp::Sum,
        )
        .0
        .len(),
        0
    );
    assert_eq!(
        IciCollectiveEngine::execute_all_gather_scheduled(
            IciCollectiveAlgorithm::MultiRing,
            ChipCoordinates::new(2, 1, 1),
            &[],
            ElementType::F32,
        )
        .0
        .len(),
        0
    );
    assert_eq!(
        IciCollectiveEngine::execute_all_to_all_typed(&[], ElementType::F32).len(),
        0
    );
    assert_eq!(
        IciCollectiveEngine::execute_ragged_all_to_all_typed(&[], ElementType::F32, &[], &[], &[])
            .len(),
        0
    );

    // Exhaustive execution across ALL 29 ElementTypes (`0..=28`) and all 4 reduction ops
    for raw_et in 0..=28 {
        let et = ElementType::from_raw(raw_et)?;
        let sample_a = vec![0x01_u8; 32];
        let sample_b = vec![0x02_u8; 32];
        let bufs = vec![sample_a, sample_b];
        for op in [
            CollectiveReductionOp::Sum,
            CollectiveReductionOp::Product,
            CollectiveReductionOp::Min,
            CollectiveReductionOp::Max,
        ] {
            let (ar, _) = IciCollectiveEngine::execute_all_reduce_scheduled(
                IciCollectiveAlgorithm::HalvingDoubling,
                ChipCoordinates::new(2, 1, 1),
                &bufs,
                et,
                op,
            );
            assert_eq!(ar.len(), 2);
            let (rs, _) = IciCollectiveEngine::execute_reduce_scatter_scheduled(
                IciCollectiveAlgorithm::MultiRing,
                ChipCoordinates::new(2, 1, 1),
                &bufs,
                et,
                op,
            );
            assert_eq!(rs.len(), 2);
            let (ag, _) = IciCollectiveEngine::execute_all_gather_scheduled(
                IciCollectiveAlgorithm::MeshTorus2d3d,
                ChipCoordinates::new(2, 1, 1),
                &rs,
                et,
            );
            assert_eq!(ag.len(), 2);
        }
        let a2a = IciCollectiveEngine::execute_all_to_all_typed(&bufs, et);
        assert_eq!(a2a.len(), 2);
        let ragged = IciCollectiveEngine::execute_ragged_all_to_all_typed(
            &bufs,
            et,
            &[vec![0, 1], vec![0, 1]],
            &[vec![1, 1], vec![1, 1]],
            &[vec![0, 1], vec![0, 1]],
        );
        assert_eq!(ragged.len(), 2);
    }

    // Also test C64 & C128 reverse ordering (`a > b`) for Min/Max branches + CollectivePermute routed
    let c64_hi = [2.0_f32.to_le_bytes(), 3.0_f32.to_le_bytes()].concat();
    let c64_lo = [1.0_f32.to_le_bytes(), 0.5_f32.to_le_bytes()].concat();
    let _ = IciCollectiveEngine::reduce_pair_typed(
        &c64_hi,
        &c64_lo,
        ElementType::C64,
        CollectiveReductionOp::Min,
    );
    let _ = IciCollectiveEngine::reduce_pair_typed(
        &c64_hi,
        &c64_lo,
        ElementType::C64,
        CollectiveReductionOp::Max,
    );
    let c128_hi = [5.0_f64.to_le_bytes(), 6.0_f64.to_le_bytes()].concat();
    let c128_lo = [1.0_f64.to_le_bytes(), 2.0_f64.to_le_bytes()].concat();
    let _ = IciCollectiveEngine::reduce_pair_typed(
        &c128_hi,
        &c128_lo,
        ElementType::C128,
        CollectiveReductionOp::Min,
    );
    let _ = IciCollectiveEngine::reduce_pair_typed(
        &c128_hi,
        &c128_lo,
        ElementType::C128,
        CollectiveReductionOp::Max,
    );

    let healthy_2 = DeadlockFreeIciRouter::new(TpuGeneration::V6e, ChipCoordinates::new(2, 1, 1));
    let coords_2 = [ChipCoordinates::new(0, 0, 0), ChipCoordinates::new(1, 0, 0)];
    let perm = IciCollectiveEngine::execute_collective_permute_routed(
        &healthy_2,
        &coords_2,
        &[vec![10, 20], vec![30, 40]],
        &[(0, 1), (1, 0)],
    )?;
    assert_eq!(perm, vec![vec![30, 40], vec![10, 20]]);
    assert!(
        IciCollectiveEngine::execute_collective_permute_routed(
            &isolated,
            &coords_2,
            &[vec![1], vec![2]],
            &[(0, 1)],
        )
        .is_err()
    );
    Ok(())
}
