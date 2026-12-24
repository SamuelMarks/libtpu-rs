//! Unit tests for `DistributedCoordinator`, DCN TCP transport, and `TorusIciRouter`.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use crate::proto::ProtoSchemaMessage as _;

use crate::proto::{DistributedDeviceProto, ProtoSchemaMessage as _};

#[test]
#[allow(clippy::too_many_lines)]
fn test_distributed_coordinator_and_topology_assembler() {
    let coord = DistributedCoordinator::new();
    assert_ne!(format!("{coord:?}"), "");
    coord.put_key_value("topo/host0", vec![1, 2, 3]);
    assert_eq!(coord.get_key_value("topo/host0").ok(), Some(vec![1, 2, 3]));
    assert!(coord.get_key_value("missing_key").is_err());
    assert!(coord.delete_key_value("topo/host0"));
    assert!(!coord.delete_key_value("topo/host0"));

    // Barrier with 2 participants
    assert!(coord.wait_at_barrier(0, 10, 0, 2).is_err());
    assert_eq!(coord.wait_at_barrier(0, 10, 1, 2).ok(), Some(1));

    // Heartbeats and hang detection
    coord.record_heartbeat(0, 0, 1000);
    coord.record_heartbeat(0, 1, 1900);
    let stale = coord.check_stale_tasks(2000, 500);
    assert_eq!(stale.len(), 1);
    assert!(stale.first().is_some_and(|s| s.task_id == 0));
    assert!(stale.first().is_some_and(|s| s.error_type == 1));

    // MultiSliceTopologyAssembler
    let assembler = MultiSliceTopologyAssembler;
    assert_eq!(assembler.clone(), MultiSliceTopologyAssembler);
    assert_ne!(format!("{assembler:?}"), "");
    let local1 = LocalTopologyProto {
        process_id: 1,
        boot_id: String::from("b1"),
        devices: vec![DistributedDeviceProto {
            local_device_ordinal: 0,
            ..DistributedDeviceProto::default()
        }],
        partition_index: 0,
        network_nodes: vec![String::from("sw1")],
    };
    let local0 = LocalTopologyProto {
        process_id: 0,
        boot_id: String::from("b0"),
        devices: vec![DistributedDeviceProto {
            local_device_ordinal: 0,
            ..DistributedDeviceProto::default()
        }],
        partition_index: 0,
        network_nodes: vec![String::from("sw0")],
    };
    let global = MultiSliceTopologyAssembler::assemble_global_topology(&[local1, local0]);
    assert_eq!(global.processes.len(), 2);
    assert!(global.processes.first().is_some_and(|p| p.process_id == 0));
    assert!(
        global
            .processes
            .first()
            .and_then(|p| p.devices.first())
            .is_some_and(|d| d.global_device_id == 0)
    );
    assert!(
        global
            .processes
            .get(1)
            .and_then(|p| p.devices.first())
            .is_some_and(|d| d.global_device_id == 1)
    );

    let endpoints = MultiSliceTopologyAssembler::build_endpoint_addresses(2, 2, 8471);
    assert_eq!(endpoints.address_mappings.len(), 4);

    let sym_dcn = proto::DcnTopologyTreeProto {
        representation: Some(proto::dcn_topology::Representation::SymmetricTree(
            proto::DcnSymmetricTreeProto {
                branching_per_layer: vec![2, 2],
            },
        )),
    };
    assert_eq!(
        MultiSliceTopologyAssembler::compute_dcn_topology_leaf_slices(&sym_dcn),
        vec![0, 1, 2, 3]
    );
    let asym_dcn = proto::DcnTopologyTreeProto {
        representation: Some(proto::dcn_topology::Representation::Tree(
            proto::DcnTreeNodeProto {
                label: Some(String::from("spine")),
                nodes: vec![proto::DcnTreeNodeProto {
                    label: Some(String::from("rack0")),
                    nodes: Vec::new(),
                    slice_ranges: vec![proto::DcnSliceRangeProto {
                        slice_id_start: 0,
                        slice_id_end: 2,
                    }],
                    egress_constraint: Some(1.0),
                    ring_transfers: true,
                }],
                slice_ranges: Vec::new(),
                egress_constraint: None,
                ring_transfers: false,
            },
        )),
    };
    assert_eq!(
        MultiSliceTopologyAssembler::compute_dcn_topology_leaf_slices(&asym_dcn),
        vec![0, 1]
    );
    let empty_tree_dcn = proto::DcnTopologyTreeProto {
        representation: Some(proto::dcn_topology::Representation::Tree(
            proto::DcnTreeNodeProto::default(),
        )),
    };
    assert_eq!(
        MultiSliceTopologyAssembler::compute_dcn_topology_leaf_slices(&empty_tree_dcn),
        vec![0]
    );
    assert_eq!(
        MultiSliceTopologyAssembler::compute_dcn_topology_leaf_slices(
            &proto::DcnTopologyTreeProto::default()
        ),
        vec![0]
    );

    let task0 = proto::CoordinatedTaskProto {
        job_name: String::from("worker"),
        task_id: 0,
        recoverable: true,
    };
    assert!(
        coord
            .handle_protobuf_rpc(
                1,
                &proto::RegisterTaskRequestProto {
                    incarnation: 7,
                    source_task: Some(task0.clone()),
                }
                .encode_proto()
            )
            .is_ok()
    );
    assert!(
        coord
            .handle_protobuf_rpc(
                2,
                &proto::HeartbeatRequestProto {
                    incarnation: 7,
                    source_task: Some(task0.clone()),
                }
                .encode_proto()
            )
            .is_ok()
    );
    assert!(
        coord
            .handle_protobuf_rpc(
                3,
                &proto::InsertKeyValueRequestProto {
                    kv: Some(proto::KeyValueEntryProto {
                        key: String::from("cnt/a"),
                        value: b"10".to_vec(),
                    }),
                    allow_overwrite: true,
                }
                .encode_proto()
            )
            .is_ok()
    );
    assert!(
        coord
            .handle_protobuf_rpc(
                3,
                &proto::InsertKeyValueRequestProto::default().encode_proto()
            )
            .is_ok()
    );
    assert!(
        coord
            .handle_protobuf_rpc(
                4,
                &proto::GetKeyValueRequestProto {
                    key: String::from("cnt/a"),
                }
                .encode_proto()
            )
            .is_ok()
    );
    assert!(
        coord
            .handle_protobuf_rpc(
                5,
                &proto::TryGetKeyValueRequestProto {
                    key: String::from("cnt/a"),
                }
                .encode_proto()
            )
            .is_ok()
    );
    assert!(
        coord
            .handle_protobuf_rpc(
                6,
                &proto::IncrementKeyValueRequestProto {
                    key: String::from("cnt/a"),
                    increment: 5,
                }
                .encode_proto()
            )
            .is_ok()
    );
    assert!(
        coord
            .handle_protobuf_rpc(
                7,
                &proto::GetKeyValueDirRequestProto {
                    directory_key: String::from("cnt/"),
                }
                .encode_proto()
            )
            .is_ok()
    );
    assert!(
        coord
            .handle_protobuf_rpc(
                8,
                &proto::DeleteKeyValueRequestProto {
                    key: String::from("cnt/a"),
                    is_directory: false,
                }
                .encode_proto()
            )
            .is_ok()
    );
    assert!(
        coord
            .handle_protobuf_rpc(
                9,
                &proto::BarrierRequestProto {
                    barrier_id: String::from("b0"),
                    barrier_timeout_in_ms: 100,
                    tasks: vec![task0.clone()],
                    source_task: Some(task0.clone()),
                    counter: 1,
                }
                .encode_proto()
            )
            .is_ok()
    );
    assert!(
        coord
            .handle_protobuf_rpc(
                10,
                &proto::CancelBarrierRequestProto {
                    barrier_id: String::from("b0"),
                    source_task: Some(task0.clone()),
                    counter: 1,
                }
                .encode_proto()
            )
            .is_ok()
    );
    assert!(
        coord
            .handle_protobuf_rpc(
                11,
                &proto::GetAliveTasksRequestProto {
                    requesting_task: Some(task0.clone()),
                    tasks: vec![task0.clone()],
                }
                .encode_proto()
            )
            .is_ok()
    );
    assert!(
        coord
            .handle_protobuf_rpc(
                12,
                &proto::ShutdownTaskRequestProto {
                    source_task: Some(task0),
                }
                .encode_proto()
            )
            .is_ok()
    );
    for m_id in 1..=12 {
        assert!(
            coord
                .handle_protobuf_rpc(m_id, &[0xFF, 0xFF, 0xFF])
                .is_err()
        );
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_dcn_transport_and_collective_runtime_engine() {
    let transport = DcnLoopbackAndTcpTransport::new(MegascaleTransportConfigProto {
        num_channels: 4,
        max_inflight_bytes: 1_048_576,
        timeout_ms: 5000,
        enable_zstd_compression: false,
        zstd_compression_level: 0,
    });
    assert_ne!(format!("{transport:?}"), "");
    assert!(transport.recv_loopback(0, 0, 99).is_err());
    transport.send_loopback(0, 1, 42, vec![10, 20, 30]);
    assert_eq!(
        transport.recv_loopback(0, 1, 42).ok(),
        Some(vec![10, 20, 30])
    );

    let tcp_rt = DcnLoopbackAndTcpTransport::roundtrip_tcp_frame(b"megascale_dcn_frame");
    assert_eq!(tcp_rt.as_slice(), b"megascale_dcn_frame");

    // Test MegascaleDcnSocketTransport::transmit_socket_dcn_packet (uncompressed and compressed)
    let (rx_uncomp, m_uncomp) = transport
        .transmit_socket_dcn_packet(b"hello_dcn_socket")
        .unwrap_or_default();
    assert_eq!(rx_uncomp, b"hello_dcn_socket");
    assert_eq!(m_uncomp.bytes_transferred, 16);
    let comp_transport = MegascaleDcnSocketTransport::new(MegascaleTransportConfigProto {
        num_channels: 4,
        max_inflight_bytes: 1_048_576,
        timeout_ms: 5000,
        enable_zstd_compression: true,
        zstd_compression_level: 3,
    });
    let (rx_comp, m_comp) = comp_transport
        .transmit_socket_dcn_packet(&[0x42_u8; 64])
        .unwrap_or_default();
    assert_eq!(rx_comp, vec![0x42_u8; 64]);
    assert_eq!(m_comp.collective_ops_count, 1);

    let eng = CollectiveRuntimeEngine;
    assert_eq!(eng.clone(), CollectiveRuntimeEngine);
    assert_ne!(format!("{eng:?}"), "");
    assert_eq!(
        CollectiveRuntimeEngine::execute_all_reduce(
            &[],
            ElementType::F32,
            CollectiveReductionOp::Sum
        )
        .len(),
        0
    );
    assert_eq!(
        CollectiveRuntimeEngine::execute_reduce_scatter(
            &[],
            ElementType::F32,
            CollectiveReductionOp::Sum
        )
        .len(),
        0
    );
    assert_eq!(
        CollectiveRuntimeEngine::execute_all_gather(&[], ElementType::F32).len(),
        0
    );
    assert_eq!(
        CollectiveRuntimeEngine::execute_all_to_all(&[], ElementType::F32).len(),
        0
    );

    let r0 = ElementType::F32.pack_from_f64_slice(&[1.0, 2.0, 3.0, 4.0]);
    let r1 = ElementType::F32.pack_from_f64_slice(&[5.0, 6.0, 7.0, 8.0]);
    let bufs = vec![r0, r1];

    for op in [
        CollectiveReductionOp::Sum,
        CollectiveReductionOp::Product,
        CollectiveReductionOp::Min,
        CollectiveReductionOp::Max,
    ] {
        let ar = CollectiveRuntimeEngine::execute_all_reduce(&bufs, ElementType::F32, op);
        assert_eq!(ar.len(), 2);
    }

    // Verify conservation identity: AllGather(ReduceScatter(X, Sum)) == AllReduce(X, Sum)
    let rs = CollectiveRuntimeEngine::execute_reduce_scatter(
        &bufs,
        ElementType::F32,
        CollectiveReductionOp::Sum,
    );
    let ag = CollectiveRuntimeEngine::execute_all_gather(&rs, ElementType::F32);
    let ar_sum = CollectiveRuntimeEngine::execute_all_reduce(
        &bufs,
        ElementType::F32,
        CollectiveReductionOp::Sum,
    );
    assert_eq!(ag, ar_sum);

    let a2a = CollectiveRuntimeEngine::execute_all_to_all(&bufs, ElementType::F32);
    assert_eq!(a2a.len(), 2);
    assert_eq!(
        ElementType::F32.unpack_to_f64_vec(a2a.first().map_or(&[][..], Vec::as_slice)),
        vec![1.0, 2.0, 5.0, 6.0]
    );
    assert_eq!(
        ElementType::F32.unpack_to_f64_vec(a2a.get(1).map_or(&[][..], Vec::as_slice)),
        vec![3.0, 4.0, 7.0, 8.0]
    );

    let perm =
        CollectiveRuntimeEngine::execute_collective_permute(&bufs, &[(0, 1), (1, 0), (9, 9)]);
    assert_eq!(perm.first(), bufs.get(1));
    assert_eq!(perm.get(1), bufs.first());
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_wire_framing_and_torus_ici_router() {
    let wire_frame = CoordinationWireFrame {
        request_id: 99,
        opcode: 3,
        payload: b"kv_payload".to_vec(),
    };
    assert_eq!(wire_frame.clone(), wire_frame);
    assert_ne!(format!("{wire_frame:?}"), "");
    let frame_bytes = wire_frame.encode_to_bytes();
    assert_eq!(
        CoordinationWireFrame::decode_from_bytes(&frame_bytes),
        Ok(wire_frame.clone())
    );
    assert!(CoordinationWireFrame::decode_from_bytes(&[0; 5]).is_err());
    assert!(
        CoordinationWireFrame::decode_from_bytes(frame_bytes.get(..15).unwrap_or(&[])).is_err()
    );
    assert_eq!(
        DcnLoopbackAndTcpTransport::exchange_wire_frame_over_tcp(&wire_frame),
        Ok(wire_frame)
    );

    let c0 = types::ChipCoordinates::new(0, 0, 0);
    let c3 = types::ChipCoordinates::new(3, 0, 0);
    let mut router = TorusIciRouter::new(types::ChipCoordinates::new(4, 4, 4), true);
    assert_eq!(router.clone(), router);
    assert_ne!(format!("{router:?}"), "");
    assert_eq!(router.compute_shortest_hop_count(c0, c3), Ok(1));
    assert_eq!(
        router.compute_shortest_hop_count(c0, types::ChipCoordinates::new(1, 0, 0)),
        Ok(1)
    );
    let non_wrap = TorusIciRouter::new(types::ChipCoordinates::new(4, 4, 4), false);
    assert_eq!(non_wrap.compute_shortest_hop_count(c0, c3), Ok(3));
    assert!(non_wrap.compute_fault_tolerant_route(c3, c0).is_ok());
    assert!(non_wrap.compute_fault_tolerant_route(c0, c3).is_ok());
    assert_eq!(router.compute_fault_tolerant_route(c0, c0), Ok(vec![c0]));
    router.inject_link_fault(c0, c3);
    assert!(router.compute_shortest_hop_count(c0, c3).is_err());
    let rerouted = router.compute_fault_tolerant_route(c0, c3);
    assert!(rerouted.is_ok());
    if let Ok(path) = rerouted {
        assert_eq!(path.first().copied(), Some(c0));
        assert_eq!(path.last().copied(), Some(c3));
        assert!(path.len() >= 4);
    }
    // Sever all outgoing links from c0 so BFS returns an error
    for neigh in [
        types::ChipCoordinates::new(1, 0, 0),
        types::ChipCoordinates::new(3, 0, 0),
        types::ChipCoordinates::new(0, 1, 0),
        types::ChipCoordinates::new(0, 3, 0),
        types::ChipCoordinates::new(0, 0, 1),
        types::ChipCoordinates::new(0, 0, 3),
    ] {
        router.inject_link_fault(c0, neigh);
    }
    assert!(router.compute_fault_tolerant_route(c0, c3).is_err());

    // Test DistributedCoordinator TCP RPC dispatcher across all opcodes (1..=11)
    let rpc_coord = DistributedCoordinator::new();
    assert_eq!(rpc_coord.try_get_key_value("absent"), None);
    let _ = rpc_coord.wait_at_barrier(0, 110, 0, 2);
    for (op, payload) in [
        (1_u8, b"register".as_slice()),
        (2_u8, b"hb".as_slice()),
        (3_u8, b"topo/k=val123".as_slice()),
        (8_u8, b"topo/k".as_slice()),
        (9_u8, b"topo/".as_slice()),
        (4_u8, b"topo/k".as_slice()),
        (5_u8, b"topo/k".as_slice()),
        (6_u8, b"barrier".as_slice()),
        (10_u8, b"cancel".as_slice()),
        (11_u8, b"dcn_link_error".as_slice()),
        (7_u8, b"shutdown".as_slice()),
    ] {
        let req = CoordinationWireFrame {
            request_id: 100 + u64::from(op),
            opcode: op,
            payload: payload.to_vec(),
        };
        assert!(rpc_coord.serve_tcp_rpc_once(&req).is_ok());
    }
    assert!(!rpc_coord.cancel_barrier(0, 999));
    let slice_bufs = [
        ElementType::F32.pack_from_f64_slice(&[1.0, 2.0]),
        ElementType::F32.pack_from_f64_slice(&[3.0, 4.0]),
    ];
    let tcp_ar = DcnLoopbackAndTcpTransport::execute_tcp_all_reduce(
        &slice_bufs,
        ElementType::F32,
        CollectiveReductionOp::Sum,
    );
    assert!(tcp_ar.is_ok());
    if let Ok(ar_bufs) = tcp_ar {
        assert_eq!(
            ElementType::F32.unpack_to_f64_vec(ar_bufs.first().map_or(&[][..], Vec::as_slice)),
            vec![4.0, 6.0]
        );
    }
    assert!(
        DcnLoopbackAndTcpTransport::execute_tcp_all_gather(&slice_bufs, ElementType::F32).is_ok()
    );
    assert!(
        DcnLoopbackAndTcpTransport::execute_tcp_reduce_scatter(
            &slice_bufs,
            ElementType::F32,
            CollectiveReductionOp::Sum
        )
        .is_ok()
    );
    assert!(
        DcnLoopbackAndTcpTransport::execute_tcp_all_to_all(&slice_bufs, ElementType::F32).is_ok()
    );

    let tcp_srv = CoordinationTcpServer::bind("127.0.0.1:0");
    assert!(tcp_srv.is_ok());
    if let Ok(srv) = tcp_srv {
        assert_ne!(format!("{srv:?}"), "");
        if let Ok(addr) = srv.local_addr() {
            let cli = CoordinationTcpClient::new(addr);
            assert_eq!(cli.clone(), cli);
            assert_ne!(format!("{cli:?}"), "");
            let local_p = LocalTopologyProto {
                process_id: 0,
                boot_id: String::from("b0"),
                devices: vec![DistributedDeviceProto {
                    local_device_ordinal: 0,
                    ..DistributedDeviceProto::default()
                }],
                partition_index: 0,
                network_nodes: Vec::new(),
            };
            let resp = cli.call_rpc(
                &srv,
                &CoordinationWireFrame {
                    request_id: 42,
                    opcode: 12,
                    payload: local_p.encode(),
                },
            );
            assert!(resp.is_ok());
            if let Ok(r_frame) = resp {
                let g_topo = GlobalTopologyProto::decode(&r_frame.payload);
                assert!(g_topo.is_ok());
            }
        }
    }
    assert!(
        rpc_coord
            .handle_wire_frame(&CoordinationWireFrame {
                request_id: 1,
                opcode: 4,
                payload: b"missing".to_vec(),
            })
            .is_err()
    );

    // Test wait_get_key_value (immediate hit, timeout miss, and cross-thread condvar wakeup)
    rpc_coord.put_key_value("ready_key", b"ready_val".to_vec());
    assert_eq!(
        rpc_coord.wait_get_key_value("ready_key", 0),
        Ok(b"ready_val".to_vec())
    );
    assert!(rpc_coord.wait_get_key_value("never_key", 0).is_err());
    assert!(rpc_coord.wait_get_key_value("never_key", 2).is_err());

    let shared_coord = std::sync::Arc::new(DistributedCoordinator::new());
    let writer_coord = std::sync::Arc::clone(&shared_coord);
    let handle = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(5));
        writer_coord.put_key_value("delayed_key", b"woken".to_vec());
    });
    assert_eq!(
        shared_coord.wait_get_key_value("delayed_key", 500),
        Ok(b"woken".to_vec())
    );
    let _ = handle.join();

    // Test 20-byte multi-participant barrier payload on opcode 6
    let mut barrier_payload = Vec::with_capacity(20);
    barrier_payload.extend_from_slice(&0_i32.to_le_bytes());
    barrier_payload.extend_from_slice(&777_u64.to_le_bytes());
    barrier_payload.extend_from_slice(&0_i32.to_le_bytes());
    barrier_payload.extend_from_slice(&1_u32.to_le_bytes());
    assert!(
        rpc_coord
            .handle_wire_frame(&CoordinationWireFrame {
                request_id: 777,
                opcode: 6,
                payload: barrier_payload,
            })
            .is_ok()
    );

    let raw_dcn = vec![0xAA_u8, 0xAA, 0xAA, 0xAA, 0xAA, 0x01, 0xFF, 0x02];
    let compressed = MegascaleTransport::compress_payload(&raw_dcn);
    assert_eq!(
        MegascaleTransport::decompress_payload(&compressed),
        Ok(raw_dcn)
    );
    assert_eq!(
        MegascaleTransport::decompress_payload(b"plain_uncompressed"),
        Ok(b"plain_uncompressed".to_vec())
    );
    assert!(MegascaleTransport::decompress_payload(b"MGSZshort").is_err());
    let mut trunc_rle = compressed.clone();
    trunc_rle.push(0xFF);
    assert!(MegascaleTransport::decompress_payload(&trunc_rle).is_err());
    trunc_rle.push(2);
    assert!(MegascaleTransport::decompress_payload(&trunc_rle).is_err());
    let mut bad_hash = compressed;
    if let Some(b) = bad_hash.get_mut(8) {
        *b ^= 0xFF;
    }
    assert!(MegascaleTransport::decompress_payload(&bad_hash).is_err());
    assert_eq!(MegascaleTransport.clone(), MegascaleTransport);
    assert_ne!(format!("{MegascaleTransport:?}"), "");

    // Test MegascaleWirePacketHeader & execute_ring_all_reduce_mscl
    let pkt = MegascaleWirePacketHeader::frame_packet(1, 0, 0, 0, 1, 0, b"shard0");
    let unframed = MegascaleWirePacketHeader::unframe_packet(&pkt);
    assert!(unframed.is_ok());
    if let Ok((hdr, body)) = unframed {
        assert_eq!(hdr.clone(), hdr);
        assert_ne!(format!("{hdr:?}"), "");
        assert_eq!(body, b"shard0");
    }
    assert!(MegascaleWirePacketHeader::unframe_packet(&[0_u8; 10]).is_err());
    let mut bad_magic = pkt.clone();
    if let Some(b) = bad_magic.first_mut() {
        *b = b'X';
    }
    assert!(MegascaleWirePacketHeader::unframe_packet(&bad_magic).is_err());
    assert!(MegascaleWirePacketHeader::unframe_packet(pkt.get(..34).unwrap_or(&[])).is_err());
    let mut bad_pkt_hash = pkt;
    if let Some(b) = bad_pkt_hash.get_mut(32) {
        *b ^= 0xFF;
    }
    assert!(MegascaleWirePacketHeader::unframe_packet(&bad_pkt_hash).is_err());

    let mscl_ar = DcnLoopbackAndTcpTransport::execute_ring_all_reduce_mscl(
        &slice_bufs,
        ElementType::F32,
        CollectiveReductionOp::Sum,
    );
    assert!(mscl_ar.is_ok());
    if let Ok(ar_out) = mscl_ar {
        assert_eq!(
            ElementType::F32.unpack_to_f64_vec(ar_out.first().map_or(&[][..], Vec::as_slice)),
            vec![4.0, 6.0]
        );
        assert_eq!(ar_out.first(), ar_out.get(1));
    }
    assert_eq!(
        DcnLoopbackAndTcpTransport::execute_ring_all_reduce_mscl(
            &[],
            ElementType::F32,
            CollectiveReductionOp::Sum,
        ),
        Ok(Vec::new())
    );
    for red_op in [
        CollectiveReductionOp::Max,
        CollectiveReductionOp::Min,
        CollectiveReductionOp::Product,
    ] {
        assert!(
            DcnLoopbackAndTcpTransport::execute_ring_all_reduce_mscl(
                &slice_bufs,
                ElementType::F32,
                red_op,
            )
            .is_ok()
        );
    }
    let dcn_tree = proto::DcnTopologyTreeProto {
        representation: Some(proto::dcn_topology::Representation::SymmetricTree(
            proto::DcnSymmetricTreeProto {
                branching_per_layer: vec![1, 2],
            },
        )),
    };
    let tree_ar = DcnLoopbackAndTcpTransport::execute_hierarchical_tree_all_reduce_mscl(
        &dcn_tree,
        &slice_bufs,
        ElementType::F32,
        CollectiveReductionOp::Sum,
    );
    assert!(tree_ar.is_ok());
    if let Ok(t_out) = tree_ar {
        assert_eq!(
            ElementType::F32.unpack_to_f64_vec(t_out.first().map_or(&[][..], Vec::as_slice)),
            vec![4.0, 6.0]
        );
    }
    let single_tree = proto::DcnTopologyTreeProto {
        representation: Some(proto::dcn_topology::Representation::SymmetricTree(
            proto::DcnSymmetricTreeProto {
                branching_per_layer: vec![4],
            },
        )),
    };
    assert!(
        DcnLoopbackAndTcpTransport::execute_hierarchical_tree_all_reduce_mscl(
            &single_tree,
            &slice_bufs,
            ElementType::F32,
            CollectiveReductionOp::Sum,
        )
        .is_ok()
    );
    assert!(
        DcnLoopbackAndTcpTransport::execute_hierarchical_tree_all_reduce_mscl(
            &proto::DcnTopologyTreeProto::default(),
            &slice_bufs,
            ElementType::F32,
            CollectiveReductionOp::Sum,
        )
        .is_ok()
    );

    let mut alias_router = IciTorusRouter::new(types::ChipCoordinates::new(2, 2, 1), false);
    let route_table_2d = alias_router.to_ici_routing_table_proto("v5e_2x2");
    assert_eq!(route_table_2d.torus_dimension, 2);
    assert_ne!(route_table_2d.route_hops.len(), 0);
    let router_3d = IciTorusRouter::new(types::ChipCoordinates::new(4, 2, 2), true);
    let route_table_3d = router_3d.to_ici_routing_table_proto("v5p_4x2x2");
    assert_eq!(route_table_3d.torus_dimension, 3);
    assert!(route_table_3d.is_twisted_torus);
    for red_op in [
        CollectiveReductionOp::Sum,
        CollectiveReductionOp::Product,
        CollectiveReductionOp::Min,
        CollectiveReductionOp::Max,
    ] {
        let hier_res = CollectiveRuntimeEngine::execute_hierarchical_ici_dcn_collective(
            "all_reduce_hier",
            &alias_router,
            &dcn_tree,
            &[slice_bufs.to_vec(), slice_bufs.to_vec()],
            ElementType::F32,
            red_op,
        );
        assert!(hier_res.is_ok());
        if let Ok((slices_out, sched_pb)) = hier_res {
            assert_eq!(slices_out.len(), 2);
            assert!(sched_pb.hierarchical_ici_then_dcn);
            assert_eq!(sched_pb.channel_descriptors.len(), 2);
        }
    }
    let two_tier_res = DcnLoopbackAndTcpTransport::execute_two_tier_torus_dcn_all_reduce(
        &alias_router,
        &dcn_tree,
        &slice_bufs,
        ElementType::F32,
        CollectiveReductionOp::Sum,
    );
    assert!(two_tier_res.is_ok());
    alias_router.disable_ici_link(c0, types::ChipCoordinates::new(1, 0, 0));
    assert!(
        alias_router
            .compute_shortest_hop_count(c0, types::ChipCoordinates::new(1, 0, 0))
            .is_err()
    );

    let mut ag_exec = MegaScaleActionGraphExecutor::default();
    assert_eq!(ag_exec.clone(), ag_exec);
    assert_ne!(format!("{ag_exec:?}"), "");
    let valid_graph = proto::MegaScaleActionGraphProto {
        id: String::from("ag_0"),
        actions: vec![
            proto::MegaScaleActionProto {
                inputs: Vec::new(),
                index: 0,
                ..proto::MegaScaleActionProto::default()
            },
            proto::MegaScaleActionProto {
                inputs: vec![
                    proto::MegaScaleActionInputProto {
                        source: Some(proto::mega_scale_action::input::Source::ActionIndex(0)),
                    },
                    proto::MegaScaleActionInputProto { source: None },
                ],
                index: 1,
                ..proto::MegaScaleActionProto::default()
            },
        ],
        hlo_module: String::from("main"),
        ..proto::MegaScaleActionGraphProto::default()
    };
    let exec_res = ag_exec.execute_action_graph(&valid_graph, b"dcn_action_payload");
    assert!(exec_res.is_ok());
    if let Ok((telem, xspace)) = exec_res {
        assert!(
            telem
                .pending_graphs
                .first()
                .is_some_and(|g| g.completed_actions == vec![0, 1])
        );
        assert!(
            xspace
                .planes
                .first()
                .is_some_and(|p| p.name == "/device:TPU:0:MegaScale DCN")
        );
    }
    let cyclic_graph = proto::MegaScaleActionGraphProto {
        id: String::from("ag_cycle"),
        actions: vec![proto::MegaScaleActionProto {
            inputs: vec![proto::MegaScaleActionInputProto {
                source: Some(proto::mega_scale_action::input::Source::ActionIndex(0)),
            }],
            index: 0,
            ..proto::MegaScaleActionProto::default()
        }],
        hlo_module: String::from("main"),
        ..proto::MegaScaleActionGraphProto::default()
    };
    assert!(ag_exec.execute_action_graph(&cyclic_graph, b"x").is_err());

    // Test Brotli DCN payload compression & error paths
    let brotli_dcn = MegascaleTransport::compress_brotli_payload(b"megascale_brotli_payload");
    assert_eq!(
        MegascaleTransport::decompress_payload(&brotli_dcn),
        Ok(b"megascale_brotli_payload".to_vec())
    );
    let mut corrupt_brotli = brotli_dcn;
    corrupt_brotli.truncate(17);
    if let Some(b) = corrupt_brotli.get_mut(16) {
        *b = 0xFF;
    }
    assert!(MegascaleTransport::decompress_payload(&corrupt_brotli).is_err());

    // Test 5-byte gRPC framing & all 19 CoordinationService methods via invoke_grpc_path / handle_protobuf_rpc
    assert!(DistributedCoordinator::decode_grpc_frame(&[]).is_err());
    assert!(DistributedCoordinator::decode_grpc_frame(&[0, 0, 0]).is_err());
    assert!(DistributedCoordinator::decode_grpc_frame(&[0, 0, 0, 0, 10, 1]).is_err());
    let grpc_coord = DistributedCoordinator::new();
    let reg_req = proto::RegisterTaskRequestProto {
        source_task: Some(proto::CoordinatedTaskProto {
            job_name: String::from("worker"),
            task_id: 0,
            recoverable: true,
        }),
        incarnation: 1,
    }
    .encode_proto();
    let reg_frame = DistributedCoordinator::encode_grpc_frame(&reg_req, false);
    let reg_frame_comp = DistributedCoordinator::encode_grpc_frame(&reg_req, true);
    assert!(
        grpc_coord
            .invoke_grpc_path("/tensorflow.CoordinationService/RegisterTask", &reg_frame)
            .is_ok()
    );
    assert!(
        grpc_coord
            .invoke_grpc_path("/tensorflow.CoordinationService/Heartbeat", &reg_frame_comp)
            .is_ok()
    );
    for (path, req_bytes) in [
        (
            "InsertKeyValue",
            proto::InsertKeyValueRequestProto {
                kv: Some(proto::KeyValueEntryProto {
                    key: String::from("/dir/k1"),
                    value: b"v1".to_vec(),
                }),
                allow_overwrite: false,
            }
            .encode_proto(),
        ),
        (
            "GetKeyValue",
            proto::GetKeyValueRequestProto {
                key: String::from("/dir/k1"),
            }
            .encode_proto(),
        ),
        (
            "TryGetKeyValue",
            proto::TryGetKeyValueRequestProto {
                key: String::from("/dir/k1"),
            }
            .encode_proto(),
        ),
        (
            "IncrementKeyValue",
            proto::IncrementKeyValueRequestProto {
                key: String::from("/dir/cnt"),
                increment: 1,
            }
            .encode_proto(),
        ),
        (
            "GetKeyValueDir",
            proto::GetKeyValueDirRequestProto {
                directory_key: String::from("/dir/"),
            }
            .encode_proto(),
        ),
        (
            "DeleteKeyValue",
            proto::DeleteKeyValueRequestProto {
                key: String::from("/dir/"),
                is_directory: true,
            }
            .encode_proto(),
        ),
        (
            "Barrier",
            proto::BarrierRequestProto {
                barrier_id: String::from("b1"),
                barrier_timeout_in_ms: 100,
                tasks: Vec::new(),
                source_task: None,
                counter: 1,
            }
            .encode_proto(),
        ),
        (
            "CancelBarrier",
            proto::CancelBarrierRequestProto {
                barrier_id: String::from("b1"),
                source_task: None,
                counter: 1,
            }
            .encode_proto(),
        ),
        (
            "GetAliveTasks",
            proto::GetAliveTasksRequestProto {
                requesting_task: None,
                tasks: Vec::new(),
            }
            .encode_proto(),
        ),
        (
            "WaitForAllTasks",
            proto::WaitForAllTasksRequestProto {
                source_task: None,
                device_info: None,
            }
            .encode_proto(),
        ),
        (
            "GetTaskState",
            proto::GetTaskStateRequestProto {
                source_task: vec![
                    proto::CoordinatedTaskProto {
                        job_name: String::from("worker"),
                        task_id: 0,
                        recoverable: true,
                    },
                    proto::CoordinatedTaskProto {
                        job_name: String::from("worker"),
                        task_id: 99,
                        recoverable: true,
                    },
                ],
            }
            .encode_proto(),
        ),
        (
            "WatchJobState",
            proto::WatchJobStateRequestProto {
                job_name: String::from("worker"),
                version_number: 1,
            }
            .encode_proto(),
        ),
        (
            "ReportErrorToTask",
            proto::ReportErrorToTaskRequestProto {
                error_code: 2,
                error_message: String::from("err"),
                error_payload: Some(proto::CoordinationServiceErrorProto {
                    is_reported_error: true,
                    source_task: Some(proto::CoordinatedTaskProto {
                        job_name: String::from("worker"),
                        task_id: 0,
                        recoverable: true,
                    }),
                }),
            }
            .encode_proto(),
        ),
        (
            "ReportErrorToService",
            proto::ReportErrorToServiceRequestProto {
                error_code: 2,
                error_message: String::from("err_srv"),
                error_origin: Some(proto::CoordinatedTaskProto {
                    job_name: String::from("worker"),
                    task_id: 0,
                    recoverable: true,
                }),
            }
            .encode_proto(),
        ),
        (
            "PollForError",
            proto::PollForErrorRequestProto { source_task: None }.encode_proto(),
        ),
        (
            "ResetTask",
            proto::ResetTaskRequestProto { source_task: None }.encode_proto(),
        ),
        (
            "ShutdownTask",
            proto::ShutdownTaskRequestProto { source_task: None }.encode_proto(),
        ),
    ] {
        let f = DistributedCoordinator::encode_grpc_frame(&req_bytes, false);
        assert!(
            grpc_coord.invoke_grpc_path(path, &f).is_ok(),
            "Failed gRPC method: {path}"
        );
    }
    // Duplicate InsertKeyValue with allow_overwrite == false
    grpc_coord.put_key_value("dup_k", b"1".to_vec());
    let dup_req = proto::InsertKeyValueRequestProto {
        kv: Some(proto::KeyValueEntryProto {
            key: String::from("dup_k"),
            value: b"2".to_vec(),
        }),
        allow_overwrite: false,
    }
    .encode_proto();
    assert!(grpc_coord.handle_protobuf_rpc(3, &dup_req).is_err());
    assert!(
        grpc_coord
            .invoke_grpc_path("UnknownMethod", &reg_frame)
            .is_err()
    );
    for m_id in 13..=19 {
        assert!(
            grpc_coord
                .handle_protobuf_rpc(m_id, &[0xFF, 0xFF, 0xFF])
                .is_err()
        );
    }

    // Test CollectiveBroadcast & RaggedAllToAll
    assert_eq!(
        CollectiveRuntimeEngine::execute_collective_broadcast(&[], 0).len(),
        0
    );
    let rep0 = ElementType::F32.pack_from_f64_slice(&[1.0, 2.0, 3.0, 4.0]);
    let rep1 = ElementType::F32.pack_from_f64_slice(&[10.0, 20.0, 30.0, 40.0]);
    let bcast0 =
        CollectiveRuntimeEngine::execute_collective_broadcast(&[rep0.clone(), rep1.clone()], 0);
    assert_eq!(bcast0.get(1), Some(&rep0));
    let bcast =
        CollectiveRuntimeEngine::execute_collective_broadcast(&[rep0.clone(), rep1.clone()], 99);
    assert_eq!(bcast.len(), 2);
    assert_eq!(bcast.get(1), Some(&rep0));
    assert_eq!(
        CollectiveRuntimeEngine::execute_ragged_all_to_all(&[], ElementType::F32, &[], &[], &[])
            .len(),
        0
    );
    let ragged = CollectiveRuntimeEngine::execute_ragged_all_to_all(
        &[rep0, rep1],
        ElementType::F32,
        &[vec![0, 2], vec![0, 2]],
        &[vec![2, 2], vec![2, 2]],
        &[vec![0, 2], vec![0, 2]],
    );
    assert_eq!(ragged.len(), 2);
}
