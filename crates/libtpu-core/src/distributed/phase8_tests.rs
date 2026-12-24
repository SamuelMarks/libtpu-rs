//! Exhaustive Phase 8 test suite verifying 100% function, line, and branch coverage across
//!
//! `distributed::coordination` (HTTP/2 + Protobuf gRPC `CoordinationService` & multi-host topology
//! handshake), `distributed::ici` (2D Torus & 3D Twisted-Torus DOR/VC router, subslice clamping,
//! link-fault bypass, and all 29 `ElementType` collectives), and `distributed::megascale`
//! (multi-socket TCP/DCN striping, congestion windowing, hierarchical DCN+ICI collectives,
//! full 16-op `MegaScaleActionGraph` runner, and `RapidEye` telemetry).
#![allow(clippy::too_many_lines)]
#![allow(unused_imports)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

use std::collections::BTreeMap;
use std::io::{Cursor, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::time::Duration;

use super::coordination::{
    CoordinationGrpcClient, CoordinationGrpcServer, CoordinationServiceState, GrpcProtoEnvelope,
    HTTP2_CLIENT_PREFACE, HTTP2_FLAG_ACK, HTTP2_FLAG_END_HEADERS, HTTP2_FLAG_END_STREAM,
    HpackCodec, Http2Frame, Http2FrameType, MultiHostTopologyHandshake, serve_http2_unary_stream,
};
use super::ici::{
    DeadlockFreeIciRouter, IciCollectiveAlgorithm, IciCollectiveEngine, SubsliceWindow,
    TwistedTorusMeshSpec,
};
use super::megascale::{
    HierarchicalDcnIciRuntime, MegaScaleFullActionGraphRunner, MegaScaleMultiSocketTransport,
    MegascaleCongestionController, RapidEyeTelemetryBuilder, compute_megascale_payload_checksum,
};
use crate::error::{LibTpuError, LibTpuResult, PjrtErrorCode};
use crate::proto::{
    BarrierRequestProto, CancelBarrierRequestProto, CoordinatedTaskProto,
    CoordinatedTaskStateProto, CoordinationDeviceInfoProto, CoordinationServiceErrorProto,
    DeleteKeyValueRequestProto, DistributedDeviceProto, GetAliveTasksRequestProto,
    GetKeyValueDirRequestProto, GetKeyValueRequestProto, GetTaskStateRequestProto,
    HeartbeatRequestProto, IncrementKeyValueRequestProto, InsertKeyValueRequestProto,
    KeyValueEntryProto, LocalTopologyProto, MegaScaleActionGraphProto, MegaScaleActionInputProto,
    MegaScaleActionProto, MegascaleCongestionControlConfigProto,
    MegascaleCongestionWindowStateProto, MegascaleSendRequestProto, PollForErrorRequestProto,
    ProtoSchemaMessage, ProtobufAny, RegisterTaskRequestProto, ReportErrorToServiceRequestProto,
    ReportErrorToTaskRequestProto, ResetTaskRequestProto, ResetTaskResponseProto,
    ShutdownTaskRequestProto, SuperpodTwistedTorusShapeProto, TryGetKeyValueRequestProto,
    WaitForAllTasksRequestProto, WatchJobStateRequestProto, mega_scale_action,
    rapid_eye_error_digest_proto,
};
use crate::types::{ChipCoordinates, CollectiveReductionOp, ElementType, TpuGeneration};

/// Phase 8 tests for HTTP/2, HPACK, 19-RPC gRPC coordination, and 29-dtype torus collectives.
///
mod http2_grpc_torus_tests;
/// Phase 8 tests for `MegaScale` congestion, `RapidEye`, and 16–1024-chip optical pods.
///
mod megascale_optical_pod_tests;
