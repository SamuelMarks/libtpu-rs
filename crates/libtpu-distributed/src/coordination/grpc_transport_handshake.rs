//! HTTP/2 gRPC server/client transport and `MultiHostTopologyHandshake`.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use prost::Message as _;

/// Serves a single HTTP/2 unary gRPC request burst (`request_burst`) against `state` in memory.
///
/// Returns the complete HTTP/2 server frame sequence (`SETTINGS`, `SETTINGS_ACK`, `HEADERS`,
/// `DATA`, and trailing `HEADERS`). Used as the zero-socket transport engine on `wasm32` targets
/// via [`crate::InMemoryChannelFrameTransport`] and tested directly on native hosts.
///
/// # Arguments
///
/// * `request_burst` - Client HTTP/2 connection preface + request frames.
/// * `state` - Shared [`CoordinationServiceState`].
///
/// # Errors
///
/// Returns [`LibTpuError`] if the HTTP/2 preface, frame headers, HPACK headers, or gRPC framing is malformed.
pub fn serve_http2_unary_bytes(
    request_burst: &[u8],
    state: &CoordinationServiceState,
) -> LibTpuResult<Vec<u8>> {
    let mut reader = std::io::Cursor::new(request_burst);
    let mut writer = Vec::new();
    serve_http2_unary_rw(&mut reader, &mut writer, state)?;
    Ok(writer)
}

/// Core target-independent HTTP/2 unary gRPC state machine operating over arbitrary `Read`/`Write` endpoints.
///
/// # Arguments
///
/// * `reader` - Inbound client byte stream.
/// * `writer` - Outbound server byte stream.
/// * `state` - Shared [`CoordinationServiceState`].
///
/// # Errors
///
/// Returns [`LibTpuError`] if the HTTP/2 preface, frame headers, HPACK headers, or gRPC framing is malformed.
#[allow(clippy::too_many_lines)]
fn serve_http2_unary_rw(
    reader: &mut dyn Read,
    writer: &mut dyn Write,
    state: &CoordinationServiceState,
) -> LibTpuResult<()> {
    let mut preface = [0_u8; 24];
    reader.read_exact(&mut preface)?;
    if &preface != HTTP2_CLIENT_PREFACE {
        return Err(LibTpuError::DeserializationFailed {
            reason: String::from("Invalid HTTP/2 client connection preface"),
        });
    }

    // Send server empty SETTINGS frame
    Http2Frame {
        frame_type: Http2FrameType::Settings,
        flags: 0,
        stream_id: 0,
        payload: Vec::new(),
    }
    .write_to(writer)?;

    let mut rpc_stream_id: Option<u32> = None;
    let mut req_headers = BTreeMap::new();
    let mut req_data = Vec::new();
    loop {
        let frame = Http2Frame::read_from(reader)?;
        match frame.frame_type {
            Http2FrameType::Settings => {
                if (frame.flags & HTTP2_FLAG_ACK) == 0 {
                    Http2Frame {
                        frame_type: Http2FrameType::Settings,
                        flags: HTTP2_FLAG_ACK,
                        stream_id: 0,
                        payload: Vec::new(),
                    }
                    .write_to(writer)?;
                }
            }
            Http2FrameType::WindowUpdate => {}
            Http2FrameType::Headers => {
                let _ = rpc_stream_id.insert(frame.stream_id);
                req_headers = HpackCodec::decode_headers(&frame.payload)?;
            }
            Http2FrameType::Data => {
                let _ = rpc_stream_id.insert(frame.stream_id);
                req_data.extend_from_slice(&frame.payload);
                if (frame.flags & HTTP2_FLAG_END_STREAM) != 0 {
                    break;
                }
            }
        }
    }
    let rpc_stream_id = rpc_stream_id.unwrap_or(1_u32);

    let path = req_headers.get(":path").map_or("", String::as_str);
    let compress_resp = req_headers
        .get("grpc-encoding")
        .is_some_and(|enc| enc == "brotli");
    let req_proto = GrpcProtoEnvelope::unframe(&req_data)?;
    let (grpc_status, grpc_msg, resp_proto) = state.dispatch_unary_rpc(path, &req_proto);

    let init_hdrs = HpackCodec::encode_headers(&[
        (":status", "200"),
        ("content-type", "application/grpc+proto"),
    ]);
    Http2Frame {
        frame_type: Http2FrameType::Headers,
        flags: HTTP2_FLAG_END_HEADERS,
        stream_id: rpc_stream_id,
        payload: init_hdrs,
    }
    .write_to(writer)?;

    if grpc_status == 0 {
        let framed_body = GrpcProtoEnvelope::frame(&resp_proto, compress_resp);
        Http2Frame {
            frame_type: Http2FrameType::Data,
            flags: 0,
            stream_id: rpc_stream_id,
            payload: framed_body,
        }
        .write_to(writer)?;
    }

    let status_str = grpc_status.to_string();
    let trailers =
        HpackCodec::encode_headers(&[("grpc-status", &status_str), ("grpc-message", &grpc_msg)]);
    Http2Frame {
        frame_type: Http2FrameType::Headers,
        flags: HTTP2_FLAG_END_HEADERS | HTTP2_FLAG_END_STREAM,
        stream_id: rpc_stream_id,
        payload: trailers,
    }
    .write_to(writer)?;
    writer.flush()?;
    Ok(())
}

/// Serves a single HTTP/2 unary gRPC connection on `stream` against `state`.
///
/// Validates the 24-byte HTTP/2 connection preface, exchanges `SETTINGS` + `SETTINGS_ACK`,
/// reads request `HEADERS` and `DATA` frames on stream `1`, invokes [`CoordinationServiceState::dispatch_unary_rpc`],
/// and writes response `HEADERS` (`:status = 200`), `DATA` (5-byte gRPC envelope), and trailing
/// `HEADERS` (`grpc-status`, `grpc-message`).
///
/// # Arguments
///
/// * `stream` - Bidirectional client/server stream.
/// * `state` - Shared [`CoordinationServiceState`].
///
/// # Errors
///
/// Returns [`LibTpuError`] if the HTTP/2 preface, frame headers, HPACK headers, or gRPC framing is malformed.
#[cfg(not(target_family = "wasm"))]
pub fn serve_http2_unary_stream(
    stream: &mut TcpStream,
    state: &CoordinationServiceState,
) -> LibTpuResult<()> {
    let mut reader = stream.try_clone()?;
    serve_http2_unary_rw(&mut reader, stream, state)?;
    let _ = stream.shutdown(std::net::Shutdown::Write);
    let _ = stream.read_to_end(&mut Vec::new());
    Ok(())
}

/// Concurrent HTTP/2 + Protobuf gRPC server for `tensorflow.CoordinationService`.
#[derive(Debug)]
pub struct CoordinationGrpcServer {
    /// Bound local TCP or virtual socket address.
    pub(super) local_addr: SocketAddr,
    /// Shared [`CoordinationServiceState`].
    pub state: Arc<CoordinationServiceState>,
    /// Shutdown flag signaled on drop or [`Self::shutdown`].
    pub(super) shutdown_flag: Arc<AtomicBool>,
    /// Background accept-loop thread handle on non-`wasm32` hosts.
    #[cfg(not(target_family = "wasm"))]
    pub(super) accept_thread: Option<std::thread::JoinHandle<()>>,
    /// Virtual in-memory transport handle on `wasm32` hosts.
    #[cfg(target_family = "wasm")]
    pub(super) virtual_transport: Option<crate::InMemoryChannelFrameTransport>,
}

impl CoordinationGrpcServer {
    /// Runs the TCP accept loop until `stop_flag` is set or `listener.accept()` returns an error.
    ///
    /// # Arguments
    ///
    /// * `listener` - Bound TCP listener socket.
    /// * `state` - Shared [`CoordinationServiceState`] instance.
    /// * `stop_flag` - Atomic shutdown signal flag.
    #[cfg(not(target_family = "wasm"))]
    pub fn run_accept_loop(
        listener: &TcpListener,
        state: &Arc<CoordinationServiceState>,
        stop_flag: &AtomicBool,
    ) {
        while let Ok((mut stream, _)) = listener.accept() {
            if stop_flag.load(Ordering::Acquire) {
                break;
            }
            let st_conn = Arc::clone(state);
            std::thread::spawn(move || {
                let _ = serve_http2_unary_stream(&mut stream, &st_conn);
            });
        }
    }

    /// Binds a live HTTP/2 gRPC `CoordinationService` server on `bind_addr` (e.g.,
    ///
    /// `"127.0.0.1:0"`) and starts a concurrent connection-dispatch accept loop supporting blocking multi-task barriers.
    ///
    /// # Arguments
    ///
    /// * `bind_addr` - Local socket address string to bind.
    /// * `expected_num_tasks` - Total cluster tasks expected by `WaitForAllTasks` and barriers.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if binding the TCP/virtual listener or querying its address fails.
    pub fn start(bind_addr: &str, expected_num_tasks: usize) -> LibTpuResult<Self> {
        let state = Arc::new(CoordinationServiceState::new(
            expected_num_tasks,
            0xC00D_2026_0000_0001,
        ));
        let shutdown_flag = Arc::new(AtomicBool::new(false));
        #[cfg(not(target_family = "wasm"))]
        {
            let listener = TcpListener::bind(bind_addr)?;
            let local_addr = listener.local_addr()?;
            let st_clone = Arc::clone(&state);
            let stop_clone = Arc::clone(&shutdown_flag);

            let handle = std::thread::spawn(move || {
                Self::run_accept_loop(&listener, &st_clone, &stop_clone);
            });

            Ok(Self {
                local_addr,
                state,
                shutdown_flag,
                accept_thread: Some(handle),
            })
        }
        #[cfg(target_family = "wasm")]
        {
            let st_clone = Arc::clone(&state);
            let vt = crate::InMemoryChannelFrameTransport::bind(
                bind_addr,
                Arc::new(move |req_burst| serve_http2_unary_bytes(req_burst, &st_clone)),
            )?;
            let local_addr = vt.local_addr();
            Ok(Self {
                local_addr,
                state,
                shutdown_flag,
                virtual_transport: Some(vt),
            })
        }
    }

    /// Returns the bound local [`SocketAddr`] of this gRPC server.
    #[must_use]
    pub const fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Stops the background accept loop cleanly.
    pub fn shutdown(&mut self) {
        self.shutdown_flag.store(true, Ordering::Release);
        #[cfg(not(target_family = "wasm"))]
        if let Some(handle) = self.accept_thread.take() {
            let _ = TcpStream::connect(self.local_addr);
            let _ = handle.join();
        }
        #[cfg(target_family = "wasm")]
        {
            let _ = self.virtual_transport.take();
        }
    }
}

impl Drop for CoordinationGrpcServer {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Wire-compatible HTTP/2 + Protobuf gRPC client for all 19 `tensorflow.CoordinationService` RPCs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoordinationGrpcClient {
    /// Target gRPC server socket address.
    pub endpoint: SocketAddr,
    /// Whether to Brotli-compress outgoing/incoming gRPC `DATA` frames (`grpc-encoding: brotli`).
    pub use_brotli_compression: bool,
}

impl CoordinationGrpcClient {
    /// Creates a new [`CoordinationGrpcClient`] targeting `endpoint`.
    ///
    /// # Arguments
    ///
    /// * `endpoint` - Bound [`SocketAddr`] of a [`CoordinationGrpcServer`].
    #[must_use]
    pub const fn new(endpoint: SocketAddr) -> Self {
        Self {
            endpoint,
            use_brotli_compression: false,
        }
    }

    /// Enables or disables Brotli gRPC payload compression (`grpc-encoding: brotli`).
    ///
    /// # Arguments
    ///
    /// * `enabled` - `true` to compress gRPC `DATA` envelopes with Brotli.
    #[must_use]
    pub const fn with_brotli_compression(mut self, enabled: bool) -> Self {
        self.use_brotli_compression = enabled;
        self
    }

    /// Executes a unary HTTP/2 + Protobuf gRPC call on `/tensorflow.CoordinationService/<rpc_method>`.
    ///
    /// # Arguments
    ///
    /// * `rpc_method` - Static `CoordinationService` method name (e.g., `"RegisterTask"`).
    /// * `task_id` - Originating worker task index attached to any returned [`LibTpuError`].
    /// * `req` - Typed Protobuf request message.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if TCP/HTTP/2 transport fails, `grpc-status != 0`, or Protobuf decoding fails.
    pub fn invoke_unary<Req, Resp>(
        &self,
        rpc_method: &'static str,
        task_id: i32,
        req: &Req,
    ) -> LibTpuResult<Resp>
    where
        Req: ProtoSchemaMessage,
        Resp: ProtoSchemaMessage,
    {
        let raw_resp = self.invoke_raw_http2_rpc(rpc_method, task_id, &req.encode_proto())?;
        Resp::decode_proto(&raw_resp)
    }

    /// Sends the HTTP/2 preface, `SETTINGS`, `WINDOW_UPDATE`, request `HEADERS`, and `DATA(END_STREAM)`.
    ///
    /// # Arguments
    ///
    /// * `writer` - Destination HTTP/2 byte stream.
    /// * `rpc_method` - Static `CoordinationService` RPC name.
    /// * `req_proto_bytes` - Serialized request Protobuf message bytes.
    pub(super) fn write_http2_unary_request(
        &self,
        writer: &mut dyn Write,
        rpc_method: &'static str,
        req_proto_bytes: &[u8],
    ) -> LibTpuResult<()> {
        writer.write_all(HTTP2_CLIENT_PREFACE)?;
        Http2Frame {
            frame_type: Http2FrameType::Settings,
            flags: 0,
            stream_id: 0,
            payload: Vec::new(),
        }
        .write_to(writer)?;
        Http2Frame {
            frame_type: Http2FrameType::WindowUpdate,
            flags: 0,
            stream_id: 0,
            payload: 1_048_576_u32.to_be_bytes().to_vec(),
        }
        .write_to(writer)?;

        let full_path = format!("/tensorflow.CoordinationService/{rpc_method}");
        let hdr_pairs: Vec<(&str, &str)> = if self.use_brotli_compression {
            vec![
                (":method", "POST"),
                (":scheme", "http"),
                (":path", &full_path),
                ("content-type", "application/grpc+proto"),
                ("te", "trailers"),
                ("grpc-encoding", "brotli"),
            ]
        } else {
            vec![
                (":method", "POST"),
                (":scheme", "http"),
                (":path", &full_path),
                ("content-type", "application/grpc+proto"),
                ("te", "trailers"),
            ]
        };
        Http2Frame {
            frame_type: Http2FrameType::Headers,
            flags: HTTP2_FLAG_END_HEADERS,
            stream_id: 1,
            payload: HpackCodec::encode_headers(&hdr_pairs),
        }
        .write_to(writer)?;
        Http2Frame {
            frame_type: Http2FrameType::Data,
            flags: HTTP2_FLAG_END_STREAM,
            stream_id: 1,
            payload: GrpcProtoEnvelope::frame(req_proto_bytes, self.use_brotli_compression),
        }
        .write_to(writer)?;
        writer.flush()?;
        Ok(())
    }

    /// Decodes a complete HTTP/2 response stream from `reader` (writing any `SETTINGS_ACK` onto `ack_writer`),
    /// returning the unframed gRPC Protobuf response bytes or [`LibTpuError::CoordinationServiceError`].
    ///
    /// # Arguments
    ///
    /// * `reader` - Inbound server HTTP/2 frame stream.
    /// * `ack_writer` - Outbound stream receiving `SETTINGS_ACK` frames.
    /// * `rpc_method` - Static `CoordinationService` RPC name.
    /// * `task_id` - Originating worker task index attached to any returned [`LibTpuError`].
    pub(super) fn decode_http2_unary_response(
        reader: &mut dyn Read,
        ack_writer: &mut dyn Write,
        rpc_method: &'static str,
        task_id: i32,
    ) -> LibTpuResult<Vec<u8>> {
        let mut resp_data = Vec::new();
        let mut trailers = BTreeMap::new();
        let mut saw_initial_headers = false;
        loop {
            let frame = Http2Frame::read_from(reader)?;
            match frame.frame_type {
                Http2FrameType::Settings => {
                    if (frame.flags & HTTP2_FLAG_ACK) == 0 {
                        Http2Frame {
                            frame_type: Http2FrameType::Settings,
                            flags: HTTP2_FLAG_ACK,
                            stream_id: 0,
                            payload: Vec::new(),
                        }
                        .write_to(ack_writer)?;
                    }
                }
                Http2FrameType::WindowUpdate => {}
                Http2FrameType::Headers => {
                    let decoded = HpackCodec::decode_headers(&frame.payload)?;
                    if saw_initial_headers {
                        trailers = decoded;
                    } else {
                        saw_initial_headers = true;
                    }
                    if (frame.flags & HTTP2_FLAG_END_STREAM) != 0 {
                        break;
                    }
                }
                Http2FrameType::Data => {
                    resp_data.extend_from_slice(&frame.payload);
                    if (frame.flags & HTTP2_FLAG_END_STREAM) != 0 {
                        break;
                    }
                }
            }
        }

        let status_code = trailers
            .get("grpc-status")
            .and_then(|s| s.parse::<i32>().ok())
            .unwrap_or(0);
        if status_code != 0 {
            let message = trailers.remove("grpc-message").unwrap_or_default();
            return Err(LibTpuError::CoordinationServiceError {
                rpc_method,
                task_id,
                status_code,
                message,
            });
        }
        if resp_data.is_empty() {
            return Ok(Vec::new());
        }
        GrpcProtoEnvelope::unframe(&resp_data)
    }

    /// Performs the concrete non-generic HTTP/2 connection preface, `SETTINGS`, `HEADERS`, `DATA`,
    ///
    /// and response/trailer exchange over TCP (or [`crate::InMemoryChannelFrameTransport`] on `wasm32`)
    /// so all 19 RPC methods share a single transport body.
    ///
    /// # Arguments
    ///
    /// * `rpc_method` - Static `CoordinationService` RPC name.
    /// * `task_id` - Originating worker task index attached to any returned [`LibTpuError`].
    /// * `req_proto_bytes` - Serialized request Protobuf message bytes.
    pub(super) fn invoke_raw_http2_rpc(
        &self,
        rpc_method: &'static str,
        task_id: i32,
        req_proto_bytes: &[u8],
    ) -> LibTpuResult<Vec<u8>> {
        #[cfg(not(target_family = "wasm"))]
        {
            let mut stream = TcpStream::connect(self.endpoint)?;
            self.write_http2_unary_request(&mut stream, rpc_method, req_proto_bytes)?;
            let mut reader = stream.try_clone()?;
            Self::decode_http2_unary_response(&mut reader, &mut stream, rpc_method, task_id)
        }
        #[cfg(target_family = "wasm")]
        {
            let mut req_burst = Vec::new();
            self.write_http2_unary_request(&mut req_burst, rpc_method, req_proto_bytes)?;
            let resp_burst =
                crate::InMemoryChannelFrameTransport::exchange(self.endpoint, &req_burst)?;
            let mut reader = std::io::Cursor::new(resp_burst.as_slice());
            let mut sink = std::io::sink();
            Self::decode_http2_unary_response(&mut reader, &mut sink, rpc_method, task_id)
        }
    }

    /// Invokes `RegisterTask` (`tensorflow.CoordinationService/RegisterTask`).
    ///
    /// # Arguments
    ///
    /// * `req` - [`RegisterTaskRequestProto`] payload.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the RPC fails or the task is already connected with another incarnation.
    pub fn register_task(
        &self,
        req: &RegisterTaskRequestProto,
    ) -> LibTpuResult<RegisterTaskResponseProto> {
        let tid = req.source_task.as_ref().map_or(0, |t| t.task_id);
        self.invoke_unary("RegisterTask", tid, req)
    }

    /// Invokes `WaitForAllTasks` (`tensorflow.CoordinationService/WaitForAllTasks`).
    ///
    /// # Arguments
    ///
    /// * `req` - [`WaitForAllTasksRequestProto`] payload.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if waiting times out or any cluster task reports an error.
    pub fn wait_for_all_tasks(
        &self,
        req: &WaitForAllTasksRequestProto,
    ) -> LibTpuResult<WaitForAllTasksResponseProto> {
        let tid = req.source_task.as_ref().map_or(0, |t| t.task_id);
        self.invoke_unary("WaitForAllTasks", tid, req)
    }

    /// Invokes `ShutdownTask` (`tensorflow.CoordinationService/ShutdownTask`).
    ///
    /// # Arguments
    ///
    /// * `req` - [`ShutdownTaskRequestProto`] payload.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the task is unregistered or transport fails.
    pub fn shutdown_task(
        &self,
        req: &ShutdownTaskRequestProto,
    ) -> LibTpuResult<ShutdownTaskResponseProto> {
        let tid = req.source_task.as_ref().map_or(0, |t| t.task_id);
        self.invoke_unary("ShutdownTask", tid, req)
    }

    /// Invokes `ResetTask` (`tensorflow.CoordinationService/ResetTask`).
    ///
    /// # Arguments
    ///
    /// * `req` - [`ResetTaskRequestProto`] payload.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] on HTTP/2 transport failure.
    pub fn reset_task(&self, req: &ResetTaskRequestProto) -> LibTpuResult<ResetTaskResponseProto> {
        let tid = req.source_task.as_ref().map_or(0, |t| t.task_id);
        self.invoke_unary("ResetTask", tid, req)
    }

    /// Invokes `Heartbeat` (`tensorflow.CoordinationService/Heartbeat`).
    ///
    /// # Arguments
    ///
    /// * `req` - [`HeartbeatRequestProto`] payload.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the task is unregistered or `incarnation` mismatches.
    pub fn heartbeat(&self, req: &HeartbeatRequestProto) -> LibTpuResult<HeartbeatResponseProto> {
        let tid = req.source_task.as_ref().map_or(0, |t| t.task_id);
        self.invoke_unary("Heartbeat", tid, req)
    }

    /// Invokes `ReportErrorToTask` (`tensorflow.CoordinationService/ReportErrorToTask`).
    ///
    /// # Arguments
    ///
    /// * `req` - [`ReportErrorToTaskRequestProto`] payload.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] on HTTP/2 transport failure.
    pub fn report_error_to_task(
        &self,
        req: &ReportErrorToTaskRequestProto,
    ) -> LibTpuResult<ReportErrorToTaskResponseProto> {
        self.invoke_unary("ReportErrorToTask", 0, req)
    }

    /// Invokes `ReportErrorToService` (`tensorflow.CoordinationService/ReportErrorToService`).
    ///
    /// # Arguments
    ///
    /// * `req` - [`ReportErrorToServiceRequestProto`] payload.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] on HTTP/2 transport failure.
    pub fn report_error_to_service(
        &self,
        req: &ReportErrorToServiceRequestProto,
    ) -> LibTpuResult<ReportErrorToServiceResponseProto> {
        let tid = req.error_origin.as_ref().map_or(0, |t| t.task_id);
        self.invoke_unary("ReportErrorToService", tid, req)
    }

    /// Invokes `GetTaskState` (`tensorflow.CoordinationService/GetTaskState`).
    ///
    /// # Arguments
    ///
    /// * `req` - [`GetTaskStateRequestProto`] payload.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] on HTTP/2 transport failure.
    pub fn get_task_state(
        &self,
        req: &GetTaskStateRequestProto,
    ) -> LibTpuResult<GetTaskStateResponseProto> {
        self.invoke_unary("GetTaskState", 0, req)
    }

    /// Invokes `WatchJobState` (`tensorflow.CoordinationService/WatchJobState`).
    ///
    /// # Arguments
    ///
    /// * `req` - [`WatchJobStateRequestProto`] payload.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] on HTTP/2 transport failure.
    pub fn watch_job_state(
        &self,
        req: &WatchJobStateRequestProto,
    ) -> LibTpuResult<WatchJobStateResponseProto> {
        self.invoke_unary("WatchJobState", 0, req)
    }

    /// Invokes `InsertKeyValue` (`tensorflow.CoordinationService/InsertKeyValue`).
    ///
    /// # Arguments
    ///
    /// * `req` - [`InsertKeyValueRequestProto`] payload.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `kv` is missing or the key already exists when `!allow_overwrite`.
    pub fn insert_key_value(
        &self,
        req: &InsertKeyValueRequestProto,
    ) -> LibTpuResult<InsertKeyValueResponseProto> {
        self.invoke_unary("InsertKeyValue", 0, req)
    }

    /// Invokes `GetKeyValue` (`tensorflow.CoordinationService/GetKeyValue`).
    ///
    /// # Arguments
    ///
    /// * `req` - [`GetKeyValueRequestProto`] payload.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the key is not found before timeout.
    pub fn get_key_value(
        &self,
        req: &GetKeyValueRequestProto,
    ) -> LibTpuResult<GetKeyValueResponseProto> {
        self.invoke_unary("GetKeyValue", 0, req)
    }

    /// Invokes `TryGetKeyValue` (`tensorflow.CoordinationService/TryGetKeyValue`).
    ///
    /// # Arguments
    ///
    /// * `req` - [`TryGetKeyValueRequestProto`] payload.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] (`NotFound`) if `req.key` is absent.
    pub fn try_get_key_value(
        &self,
        req: &TryGetKeyValueRequestProto,
    ) -> LibTpuResult<TryGetKeyValueResponseProto> {
        self.invoke_unary("TryGetKeyValue", 0, req)
    }

    /// Invokes `IncrementKeyValue` (`tensorflow.CoordinationService/IncrementKeyValue`).
    ///
    /// # Arguments
    ///
    /// * `req` - [`IncrementKeyValueRequestProto`] payload.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the existing value is not a valid signed 64-bit integer.
    pub fn increment_key_value(
        &self,
        req: &IncrementKeyValueRequestProto,
    ) -> LibTpuResult<IncrementKeyValueResponseProto> {
        self.invoke_unary("IncrementKeyValue", 0, req)
    }

    /// Invokes `GetKeyValueDir` (`tensorflow.CoordinationService/GetKeyValueDir`).
    ///
    /// # Arguments
    ///
    /// * `req` - [`GetKeyValueDirRequestProto`] payload.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] on HTTP/2 transport failure.
    pub fn get_key_value_dir(
        &self,
        req: &GetKeyValueDirRequestProto,
    ) -> LibTpuResult<GetKeyValueDirResponseProto> {
        self.invoke_unary("GetKeyValueDir", 0, req)
    }

    /// Invokes `DeleteKeyValue` (`tensorflow.CoordinationService/DeleteKeyValue`).
    ///
    /// # Arguments
    ///
    /// * `req` - [`DeleteKeyValueRequestProto`] payload.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] on HTTP/2 transport failure.
    pub fn delete_key_value(
        &self,
        req: &DeleteKeyValueRequestProto,
    ) -> LibTpuResult<DeleteKeyValueResponseProto> {
        self.invoke_unary("DeleteKeyValue", 0, req)
    }

    /// Invokes `Barrier` (`tensorflow.CoordinationService/Barrier`).
    ///
    /// # Arguments
    ///
    /// * `req` - [`BarrierRequestProto`] payload.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the barrier times out, is cancelled, or encounters a cluster error.
    pub fn barrier(&self, req: &BarrierRequestProto) -> LibTpuResult<BarrierResponseProto> {
        let tid = req.source_task.as_ref().map_or(0, |t| t.task_id);
        self.invoke_unary("Barrier", tid, req)
    }

    /// Invokes `CancelBarrier` (`tensorflow.CoordinationService/CancelBarrier`).
    ///
    /// # Arguments
    ///
    /// * `req` - [`CancelBarrierRequestProto`] payload.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `barrier_id` is empty or transport fails.
    pub fn cancel_barrier(
        &self,
        req: &CancelBarrierRequestProto,
    ) -> LibTpuResult<CancelBarrierResponseProto> {
        let tid = req.source_task.as_ref().map_or(0, |t| t.task_id);
        self.invoke_unary("CancelBarrier", tid, req)
    }

    /// Invokes `GetAliveTasks` (`tensorflow.CoordinationService/GetAliveTasks`).
    ///
    /// # Arguments
    ///
    /// * `req` - [`GetAliveTasksRequestProto`] payload.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] on HTTP/2 transport failure.
    pub fn get_alive_tasks(
        &self,
        req: &GetAliveTasksRequestProto,
    ) -> LibTpuResult<GetAliveTasksResponseProto> {
        let tid = req.requesting_task.as_ref().map_or(0, |t| t.task_id);
        self.invoke_unary("GetAliveTasks", tid, req)
    }

    /// Invokes `PollForError` (`tensorflow.CoordinationService/PollForError`).
    ///
    /// # Arguments
    ///
    /// * `req` - [`PollForErrorRequestProto`] payload.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the task or service is in an error state.
    pub fn poll_for_error(
        &self,
        req: &PollForErrorRequestProto,
    ) -> LibTpuResult<PollForErrorResponseProto> {
        let tid = req.source_task.as_ref().map_or(0, |t| t.task_id);
        self.invoke_unary("PollForError", tid, req)
    }
}

/// `OpenXLA` (`xla/pjrt/distributed/`) multi-host `LocalTopologyProto` -> `GlobalTopologyProto`
/// cluster topology discovery handshake over HTTP/2 gRPC [`CoordinationGrpcClient`].
#[derive(Debug, Clone, Copy, Default)]
pub struct MultiHostTopologyHandshake;

impl MultiHostTopologyHandshake {
    /// Executes the distributed PJRT topology exchange for `local_topology`.
    ///
    /// Performs the 4-stage `OpenXLA` coordination protocol:
    /// 1. `RegisterTask` & `WaitForAllTasks`
    /// 2. `InsertKeyValue("pjrt_topology/local/<process_id>", local_topology.encode())`
    /// 3. `Barrier("pjrt_topology_local_published")`
    /// 4. Leader (`process_id == 0`) reads `GetKeyValueDir("pjrt_topology/local/")`, assembles
    ///    [`GlobalTopologyProto`] via [`MultiSliceTopologyAssembler::assemble_global_topology`], and
    ///    publishes `"pjrt_topology/global"`; non-leaders await `"pjrt_topology/global"` via `GetKeyValue`
    ///    after `Barrier("pjrt_topology_global_ready")`.
    ///
    /// # Arguments
    ///
    /// * `client` - Connected [`CoordinationGrpcClient`].
    /// * `local_topology` - This host's [`LocalTopologyProto`].
    /// * `incarnation` - Worker process incarnation ID.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if registration, barrier synchronization, or topology decoding fails.
    pub fn exchange_cluster_topology(
        client: &CoordinationGrpcClient,
        local_topology: &LocalTopologyProto,
        incarnation: u64,
    ) -> LibTpuResult<GlobalTopologyProto> {
        let task = CoordinatedTaskProto {
            job_name: String::from("jax_worker"),
            task_id: local_topology.process_id,
            recoverable: false,
        };
        let _ = client.register_task(&RegisterTaskRequestProto {
            incarnation,
            source_task: Some(task.clone()),
        })?;
        let _ = client.wait_for_all_tasks(&WaitForAllTasksRequestProto {
            source_task: Some(task.clone()),
            device_info: None,
        })?;

        let local_key = format!("pjrt_topology/local/{:04}", local_topology.process_id);
        let _ = client.insert_key_value(&InsertKeyValueRequestProto {
            kv: Some(KeyValueEntryProto {
                key: local_key,
                value: local_topology.encode(),
            }),
            allow_overwrite: true,
        })?;

        let _ = client.barrier(&BarrierRequestProto {
            barrier_id: String::from("pjrt_topology_local_published"),
            barrier_timeout_in_ms: 2_000,
            tasks: Vec::new(),
            source_task: Some(task.clone()),
            counter: 0,
        })?;

        if local_topology.process_id == 0 {
            let dir_resp = client.get_key_value_dir(&GetKeyValueDirRequestProto {
                directory_key: String::from("pjrt_topology/local/"),
            })?;
            let mut locals = Vec::with_capacity(dir_resp.kv.len());
            for entry in &dir_resp.kv {
                locals.push(LocalTopologyProto::decode(&entry.value)?);
            }
            let global = MultiSliceTopologyAssembler::assemble_global_topology(&locals);
            let _ = client.insert_key_value(&InsertKeyValueRequestProto {
                kv: Some(KeyValueEntryProto {
                    key: String::from("pjrt_topology/global"),
                    value: global.encode(),
                }),
                allow_overwrite: true,
            })?;
            let _ = client.barrier(&BarrierRequestProto {
                barrier_id: String::from("pjrt_topology_global_ready"),
                barrier_timeout_in_ms: 2_000,
                tasks: Vec::new(),
                source_task: Some(task),
                counter: 0,
            })?;
            return Ok(global);
        }

        let _ = client.barrier(&BarrierRequestProto {
            barrier_id: String::from("pjrt_topology_global_ready"),
            barrier_timeout_in_ms: 2_000,
            tasks: Vec::new(),
            source_task: Some(task),
            counter: 0,
        })?;
        let kv_resp = client.get_key_value(&GetKeyValueRequestProto {
            key: String::from("pjrt_topology/global"),
        })?;
        let raw_bytes = kv_resp.kv.map(|e| e.value).unwrap_or_default();
        GlobalTopologyProto::decode(&raw_bytes)
    }

    /// Infers canonical 2D/3D twisted-torus [`crate::types::ChipCoordinates`] bounds for multi-host Cloud TPU pod slices (`v4-16`..`v4-64`, `v5litepod-16`..`v5litepod-256`,
    ///
    /// `v5p-16`..`v5p-8960`, `v6e-16`..`v6e-256`, and `v7x`).
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`crate::types::TpuGeneration`].
    /// * `total_chips` - Global chip count across all participating worker hosts (`>= 1`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `total_chips == 0`.
    pub fn infer_pod_torus_bounds_for_slice(
        generation: crate::types::TpuGeneration,
        total_chips: usize,
    ) -> LibTpuResult<crate::types::ChipCoordinates> {
        use crate::types::{ChipCoordinates, TpuGeneration};
        if total_chips == 0 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "total_chips",
                reason: String::from("Pod slice total_chips must be >= 1"),
            });
        }
        let is_2d = matches!(generation, TpuGeneration::V5e | TpuGeneration::V6e);
        let coords = match (is_2d, total_chips) {
            (_, 1) => ChipCoordinates::new(1, 1, 1),
            (_, 4) => ChipCoordinates::new(2, 2, 1),
            (true, 8) => ChipCoordinates::new(2, 4, 1),
            (false, 8) => ChipCoordinates::new(2, 2, 2),
            (true, 16) => ChipCoordinates::new(4, 4, 1),
            (false, 16) => ChipCoordinates::new(2, 2, 4),
            (true, 32) => ChipCoordinates::new(4, 8, 1),
            (false, 32) => ChipCoordinates::new(2, 4, 4),
            (true, 64) => ChipCoordinates::new(8, 8, 1),
            (false, 64) => ChipCoordinates::new(4, 4, 4),
            (true, 128) => ChipCoordinates::new(8, 16, 1),
            (false, 128) => ChipCoordinates::new(4, 4, 8),
            (true, 256) => ChipCoordinates::new(16, 16, 1),
            (false, 256) => ChipCoordinates::new(4, 8, 8),
            (false, 512) => ChipCoordinates::new(8, 8, 8),
            (false, 1024) => ChipCoordinates::new(8, 8, 16),
            (false, 2048) => ChipCoordinates::new(8, 16, 16),
            (false, 4096) => ChipCoordinates::new(16, 16, 16),
            (false, 8960) => ChipCoordinates::new(16, 20, 28),
            _ => {
                let x_u32 = u32::try_from(total_chips).unwrap_or(1);
                ChipCoordinates::new(x_u32, 1, 1)
            }
        };
        Ok(coords)
    }

    /// Computes canonical [`crate::types::MultiSlicePodCoordinate`] (`SliceId`, `HostId`, 3D `ChipCoordinates`) assignments across multi-host pod slices (`v4-16`..`v4-4096`,
    ///
    /// `v5p-16`..`v5p-8960`, `v6e-16`..`v6e-256`).
    ///
    /// # Arguments
    ///
    /// * `slice_id` - Logical `MegaScale` pod [`crate::types::SliceId`].
    /// * `generation` - Target [`crate::types::TpuGeneration`].
    /// * `num_hosts` - Validated [`crate::types::PodHostCount`] (`>= 1`).
    /// * `chips_per_host` - Physical TPU chips per worker host (`>= 1`, typically `4`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `chips_per_host == 0`.
    pub fn discover_multi_slice_pod_coordinates(
        slice_id: crate::types::SliceId,
        generation: crate::types::TpuGeneration,
        num_hosts: crate::types::PodHostCount,
        chips_per_host: usize,
    ) -> LibTpuResult<(
        crate::types::ChipCoordinates,
        Vec<crate::types::MultiSlicePodCoordinate>,
    )> {
        if chips_per_host == 0 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "chips_per_host",
                reason: String::from("chips_per_host must be >= 1"),
            });
        }
        let hosts_usize = num_hosts.as_u32() as usize;
        let total_chips = hosts_usize.saturating_mul(chips_per_host);
        let bounds = Self::infer_pod_torus_bounds_for_slice(generation, total_chips)?;
        let lx = bounds.x.max(1);
        let ly = bounds.y.max(1);
        let mut pod_coords = Vec::with_capacity(total_chips);
        for host_idx in 0..hosts_usize {
            let host_id = crate::types::HostId(u32::try_from(host_idx).unwrap_or(0));
            for local_idx in 0..chips_per_host {
                let global_linear =
                    u32::try_from(host_idx.saturating_mul(chips_per_host) + local_idx).unwrap_or(0);
                let x = global_linear % lx;
                let yz = global_linear / lx;
                let y = yz % ly;
                let z = yz / ly;
                pod_coords.push(crate::types::MultiSlicePodCoordinate::new(
                    slice_id,
                    host_id,
                    crate::types::ChipCoordinates::new(x, y, z),
                ));
            }
        }
        Ok((bounds, pod_coords))
    }
}
