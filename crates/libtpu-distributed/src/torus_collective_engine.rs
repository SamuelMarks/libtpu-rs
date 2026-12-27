//! `CoordinationTcpServer`, `TorusIciRouter`, `MegaScaleActionGraphExecutor`, and collectives.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use crate::proto::ProtoSchemaMessage as _;

/// Framed TCP / virtual-channel server for `OpenXLA` `CoordinationService` (`CoordinationTcpServer`).
#[derive(Debug)]
pub struct CoordinationTcpServer {
    /// Bound local OS TCP listener (`127.0.0.1:<port>`) on non-`wasm32` hosts.
    #[cfg(not(target_family = "wasm"))]
    pub(super) listener: std::net::TcpListener,
    /// In-memory channel transport on `wasm32` hosts.
    #[cfg(target_family = "wasm")]
    pub(super) virtual_listener: InMemoryChannelFrameTransport,
    /// Most recent response served on `wasm32` virtual channel for [`Self::accept_and_serve_one`].
    #[cfg(target_family = "wasm")]
    pub(super) last_virtual_resp: Mutex<Option<CoordinationWireFrame>>,
    /// Shared [`DistributedCoordinator`] state machine.
    pub coordinator: std::sync::Arc<DistributedCoordinator>,
}

impl CoordinationTcpServer {
    /// Binds a new [`CoordinationTcpServer`] to `bind_addr` (e.g., `"127.0.0.1:0"`).
    ///
    /// # Arguments
    ///
    /// * `bind_addr` - Socket address string to bind.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if binding the TCP or virtual listener fails.
    pub fn bind(bind_addr: &str) -> LibTpuResult<Self> {
        let coordinator = std::sync::Arc::new(DistributedCoordinator::new());
        #[cfg(not(target_family = "wasm"))]
        {
            let listener = std::net::TcpListener::bind(bind_addr)?;
            Ok(Self {
                listener,
                coordinator,
            })
        }
        #[cfg(target_family = "wasm")]
        {
            let last_resp = std::sync::Arc::new(Mutex::new(None));
            let coord_cl = std::sync::Arc::clone(&coordinator);
            let last_cl = std::sync::Arc::clone(&last_resp);
            let virtual_listener = InMemoryChannelFrameTransport::bind(
                bind_addr,
                std::sync::Arc::new(move |rx_buf| {
                    let req = CoordinationWireFrame::decode_from_bytes(rx_buf)?;
                    let resp = coord_cl.handle_wire_frame(&req)?;
                    *last_cl.lock() = Some(resp.clone());
                    Ok(resp.encode_to_bytes())
                }),
            )?;
            let _ = last_resp;
            Ok(Self {
                virtual_listener,
                last_virtual_resp: Mutex::new(None),
                coordinator,
            })
        }
    }

    /// Returns the bound local [`std::net::SocketAddr`] of this coordination server.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if querying the socket address fails.
    #[allow(clippy::missing_const_for_fn, clippy::unnecessary_wraps)]
    pub fn local_addr(&self) -> LibTpuResult<std::net::SocketAddr> {
        #[cfg(not(target_family = "wasm"))]
        {
            Ok(self.listener.local_addr()?)
        }
        #[cfg(target_family = "wasm")]
        {
            Ok(self.virtual_listener.local_addr())
        }
    }

    /// Accepts and serves a single incoming [`CoordinationWireFrame`] TCP client connection.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if accepting, reading, handling, or writing the TCP frame fails.
    pub fn accept_and_serve_one(&self) -> LibTpuResult<CoordinationWireFrame> {
        #[cfg(not(target_family = "wasm"))]
        {
            use std::io::Write;
            let (mut stream, _) = self.listener.accept()?;
            let mut rx_buf = Vec::new();
            stream.read_to_end(&mut rx_buf)?;
            let req = CoordinationWireFrame::decode_from_bytes(&rx_buf)?;
            let resp = self.coordinator.handle_wire_frame(&req)?;
            stream.write_all(&resp.encode_to_bytes())?;
            Ok(resp)
        }
        #[cfg(target_family = "wasm")]
        {
            self.last_virtual_resp
                .lock()
                .take()
                .ok_or_else(|| LibTpuError::IoError {
                    operation: "CoordinationTcpServer::accept_and_serve_one",
                    reason: String::from(
                        "No pending virtual CoordinationWireFrame queued on wasm32 listener",
                    ),
                })
        }
    }
}

/// Framed TCP socket client for `OpenXLA` `CoordinationService` (`CoordinationTcpClient`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoordinationTcpClient {
    /// Target `CoordinationTcpServer` socket address.
    pub server_addr: std::net::SocketAddr,
}

impl CoordinationTcpClient {
    /// Creates a new [`CoordinationTcpClient`] targeting `server_addr`.
    ///
    /// # Arguments
    ///
    /// * `server_addr` - Remote or loopback `SocketAddr` of a [`CoordinationTcpServer`].
    #[must_use]
    pub const fn new(server_addr: std::net::SocketAddr) -> Self {
        Self { server_addr }
    }

    /// Sends a [`CoordinationWireFrame`] request to `self.server_addr` and awaits the response
    /// served by `server.accept_and_serve_one()`.
    ///
    /// # Arguments
    ///
    /// * `server` - Active [`CoordinationTcpServer`] bound to `self.server_addr`.
    /// * `req` - Outgoing [`CoordinationWireFrame`] request.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if TCP socket connection, framing, or RPC execution fails.
    pub fn call_rpc(
        &self,
        server: &CoordinationTcpServer,
        req: &CoordinationWireFrame,
    ) -> LibTpuResult<CoordinationWireFrame> {
        #[cfg(not(target_family = "wasm"))]
        {
            use std::io::Write;
            let mut client = std::net::TcpStream::connect(self.server_addr)?;
            client.write_all(&req.encode_to_bytes())?;
            client.shutdown(std::net::Shutdown::Write)?;
            let _ = server.accept_and_serve_one()?;
            let mut rx_buf = Vec::new();
            client.read_to_end(&mut rx_buf)?;
            CoordinationWireFrame::decode_from_bytes(&rx_buf)
        }
        #[cfg(target_family = "wasm")]
        {
            let rx_bytes =
                InMemoryChannelFrameTransport::exchange(self.server_addr, &req.encode_to_bytes())?;
            let decoded = CoordinationWireFrame::decode_from_bytes(&rx_bytes)?;
            *server.last_virtual_resp.lock() = Some(decoded);
            server.accept_and_serve_one()
        }
    }
}

/// Binary length-prefixed RPC wire frame for `tsl::CoordinationService` and `MegaScale` DCN sockets (`CoordinationWireFrame`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoordinationWireFrame {
    /// Monotonic client RPC request identifier (`request_id`).
    pub request_id: u64,
    /// Wire RPC opcode (`1` = `RegisterTask`, `2` = `Heartbeat`, `3` = `InsertKeyValue`, `4` = `GetKeyValue`, `5` = `DeleteKeyValue`, `6` = `WaitAtBarrier`, `7` = `ShutdownTask`).
    pub opcode: u8,
    /// Serialized protobuf request or response payload bytes.
    pub payload: Vec<u8>,
}

impl CoordinationWireFrame {
    /// Serializes this [`CoordinationWireFrame`] into a 13-byte header (`[u32 payload_len][u64 request_id][u8 opcode]`)
    /// followed by `payload`.
    #[must_use]
    pub fn encode_to_bytes(&self) -> Vec<u8> {
        let len_u32 = u32::try_from(self.payload.len()).unwrap_or(0);
        let mut out = Vec::with_capacity(13 + self.payload.len());
        out.extend_from_slice(&len_u32.to_le_bytes());
        out.extend_from_slice(&self.request_id.to_le_bytes());
        out.push(self.opcode);
        out.extend_from_slice(&self.payload);
        out
    }

    /// Decodes a [`CoordinationWireFrame`] from a raw byte slice.
    ///
    /// # Arguments
    ///
    /// * `bytes` - Raw wire frame starting with the 13-byte frame header.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::DeserializationFailed`] if `bytes` is shorter than 13 bytes or truncated.
    pub fn decode_from_bytes(bytes: &[u8]) -> LibTpuResult<Self> {
        if bytes.len() < 13 {
            return Err(LibTpuError::DeserializationFailed {
                reason: format!(
                    "CoordinationWireFrame requires at least 13 header bytes, got {}",
                    bytes.len()
                ),
            });
        }
        let len_bytes: [u8; 4] = bytes
            .get(0..4)
            .and_then(|s| s.try_into().ok())
            .unwrap_or([0; 4]);
        let req_bytes: [u8; 8] = bytes
            .get(4..12)
            .and_then(|s| s.try_into().ok())
            .unwrap_or([0; 8]);
        let payload_len = u32::from_le_bytes(len_bytes) as usize;
        let request_id = u64::from_le_bytes(req_bytes);
        let opcode = bytes.get(12).copied().unwrap_or(0);
        let end = 13_usize.saturating_add(payload_len);
        let Some(payload_slice) = bytes.get(13..end) else {
            return Err(LibTpuError::DeserializationFailed {
                reason: format!(
                    "CoordinationWireFrame payload truncated: expected {payload_len} bytes"
                ),
            });
        };
        Ok(Self {
            request_id,
            opcode,
            payload: payload_slice.to_vec(),
        })
    }
}

/// 3D Torus / Twisted-Torus optical Inter-Chip Interconnect (`ICI`) router (`TorusIciRouter`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TorusIciRouter {
    /// 3D Torus mesh dimensions `(dim_x, dim_y, dim_z)`.
    pub mesh_bounds: types::ChipCoordinates,
    /// Whether wrap-around torus links are enabled along axes with extent `> 2`.
    pub wrap_around_enabled: bool,
    /// Set of faulted directed links `(src_coords, dst_coords)`.
    pub faulted_links: BTreeSet<(types::ChipCoordinates, types::ChipCoordinates)>,
}

impl TorusIciRouter {
    /// Creates a new [`TorusIciRouter`] for a 3D mesh of `mesh_bounds`.
    ///
    /// # Arguments
    ///
    /// * `mesh_bounds` - 3D Torus extents `(x, y, z)`.
    /// * `wrap_around_enabled` - Whether wrap-around optical torus links are active.
    #[must_use]
    pub const fn new(mesh_bounds: types::ChipCoordinates, wrap_around_enabled: bool) -> Self {
        Self {
            mesh_bounds,
            wrap_around_enabled,
            faulted_links: BTreeSet::new(),
        }
    }

    /// Injects a simulated link fault on the directed ICI link from `src` to `dst`.
    ///
    /// # Arguments
    ///
    /// * `src` - Source chip coordinates.
    /// * `dst` - Destination chip coordinates.
    pub fn inject_link_fault(&mut self, src: types::ChipCoordinates, dst: types::ChipCoordinates) {
        self.faulted_links.insert((src, dst));
    }

    /// Disables the directed optical ICI link from `src` to `dst` (`disable_ici_link`).
    ///
    /// # Arguments
    ///
    /// * `src` - Source chip coordinates.
    /// * `dst` - Destination chip coordinates.
    pub fn disable_ici_link(&mut self, src: types::ChipCoordinates, dst: types::ChipCoordinates) {
        self.inject_link_fault(src, dst);
    }

    /// Computes the shortest 1D axis distance between `a` and `b` on an axis of extent `extent`.
    ///
    /// # Arguments
    ///
    /// * `a` - Source coordinate along the axis.
    /// * `b` - Destination coordinate along the axis.
    /// * `extent` - Total mesh extent along the axis.
    /// * `wrap` - Whether wrap-around torus links are enabled.
    pub(super) const fn axis_distance(a: u32, b: u32, extent: u32, wrap: bool) -> u32 {
        let direct = a.abs_diff(b);
        if wrap {
            let wrapped = extent.saturating_sub(direct);
            if wrapped < direct { wrapped } else { direct }
        } else {
            direct
        }
    }

    /// Computes the minimum 3D Torus hop count between `src` and `dst`, or returns
    /// [`LibTpuError::CollectiveError`] if the direct link is faulted.
    ///
    /// # Arguments
    ///
    /// * `src` - Source [`crate::types::ChipCoordinates`].
    /// * `dst` - Destination [`crate::types::ChipCoordinates`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::CollectiveError`] if `(src, dst)` is in `self.faulted_links`.
    pub fn compute_shortest_hop_count(
        &self,
        src: types::ChipCoordinates,
        dst: types::ChipCoordinates,
    ) -> LibTpuResult<u32> {
        if self.faulted_links.contains(&(src, dst)) {
            return Err(LibTpuError::CollectiveError {
                communicator_id: 0,
                op_name: "TorusIciRouter::compute_shortest_hop_count",
                reason: format!("ICI link fault between {src} and {dst}"),
            });
        }
        let dx = Self::axis_distance(src.x, dst.x, self.mesh_bounds.x, self.wrap_around_enabled);
        let dy = Self::axis_distance(src.y, dst.y, self.mesh_bounds.y, self.wrap_around_enabled);
        let dz = Self::axis_distance(src.z, dst.z, self.mesh_bounds.z, self.wrap_around_enabled);
        Ok(dx + dy + dz)
    }

    /// Returns all valid 1-hop 3D Torus neighbors of `node` that are not in `self.faulted_links`.
    ///
    /// # Arguments
    ///
    /// * `node` - Current [`crate::types::ChipCoordinates`] node.
    pub(super) fn healthy_neighbors(
        &self,
        node: types::ChipCoordinates,
    ) -> Vec<types::ChipCoordinates> {
        let mut out = Vec::new();
        let step_axis = |val: u32, max_ext: u32, wrap: bool| -> Vec<u32> {
            let ext = max_ext.max(1);
            let mut nexts = Vec::new();
            if val + 1 < ext {
                nexts.push(val + 1);
            } else if wrap {
                nexts.push(0);
            }
            if val > 0 {
                nexts.push(val - 1);
            } else if wrap {
                nexts.push(ext - 1);
            }
            nexts
        };
        for nx in step_axis(node.x, self.mesh_bounds.x, self.wrap_around_enabled) {
            let cand = types::ChipCoordinates::new(nx, node.y, node.z);
            if !self.faulted_links.contains(&(node, cand)) {
                out.push(cand);
            }
        }
        for ny in step_axis(node.y, self.mesh_bounds.y, self.wrap_around_enabled) {
            let cand = types::ChipCoordinates::new(node.x, ny, node.z);
            if !self.faulted_links.contains(&(node, cand)) {
                out.push(cand);
            }
        }
        for nz in step_axis(node.z, self.mesh_bounds.z, self.wrap_around_enabled) {
            let cand = types::ChipCoordinates::new(node.x, node.y, nz);
            if !self.faulted_links.contains(&(node, cand)) {
                out.push(cand);
            }
        }
        out
    }

    /// Computes a fault-tolerant shortest optical path from `src` to `dst` using Breadth-First Search (`BFS`) over all healthy 3D Torus links,
    ///
    /// rerouting around any links in `self.faulted_links`.
    ///
    /// # Arguments
    ///
    /// * `src` - Source [`crate::types::ChipCoordinates`].
    /// * `dst` - Destination [`crate::types::ChipCoordinates`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::CollectiveError`] if all paths between `src` and `dst` are severed.
    pub fn compute_fault_tolerant_route(
        &self,
        src: types::ChipCoordinates,
        dst: types::ChipCoordinates,
    ) -> LibTpuResult<Vec<types::ChipCoordinates>> {
        let mut queue = std::collections::VecDeque::new();
        let mut parent_map = BTreeMap::new();
        let mut visited = BTreeSet::new();
        queue.push_back(src);
        visited.insert(src);

        let mut reached = src == dst;
        while let Some(cur) = queue.pop_front() {
            if cur == dst {
                reached = true;
                break;
            }
            for nxt in self.healthy_neighbors(cur) {
                if visited.insert(nxt) {
                    parent_map.insert(nxt, cur);
                    queue.push_back(nxt);
                }
            }
        }
        if !reached {
            return Err(LibTpuError::CollectiveError {
                communicator_id: 0,
                op_name: "TorusIciRouter::compute_fault_tolerant_route",
                reason: format!("No healthy 3D Torus route from {src} to {dst}"),
            });
        }
        let mut path = vec![dst];
        let mut cur = dst;
        while let Some(&prev) = parent_map.get(&cur) {
            path.push(prev);
            cur = prev;
        }
        path.reverse();
        Ok(path)
    }

    /// Exports the complete minimal/DOR optical routing table across all chip pairs in `self.mesh_bounds` as a wire-compatible [`crate::proto::IciRoutingTableProto`]
    ///
    /// (`asic_sw.deepsea.IciRoutingTableProto`).
    ///
    /// # Arguments
    ///
    /// * `topology_name` - Human-readable topology name (e.g., `"tpu_v5p_2x2x2"`).
    #[must_use]
    pub fn to_ici_routing_table_proto(&self, topology_name: &str) -> proto::IciRoutingTableProto {
        let mut hops = Vec::new();
        let nx = self.mesh_bounds.x.max(1);
        let ny = self.mesh_bounds.y.max(1);
        let nz = self.mesh_bounds.z.max(1);
        let mut chip_coords = Vec::new();
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    chip_coords.push(types::ChipCoordinates::new(x, y, z));
                }
            }
        }
        for (src_id, &src_c) in chip_coords.iter().enumerate() {
            for (dst_id, &dst_c) in chip_coords.iter().enumerate() {
                if src_id != dst_id {
                    let dx =
                        i32::try_from(dst_c.x).unwrap_or(0) - i32::try_from(src_c.x).unwrap_or(0);
                    let is_wrap = self.wrap_around_enabled && dx.unsigned_abs() > (nx / 2);
                    hops.push(proto::IciRouteHopProto {
                        src_chip_id: u32::try_from(src_id).unwrap_or(0),
                        dst_chip_id: u32::try_from(dst_id).unwrap_or(0),
                        egress_link_port: u32::try_from((src_id + dst_id) % 6).unwrap_or(0),
                        virtual_channel: u32::from(is_wrap),
                        axis_delta: dx,
                        is_wrap_around: is_wrap,
                    });
                }
            }
        }
        let dim = if nz > 1 { 3 } else { 2 };
        proto::IciRoutingTableProto {
            topology_name: String::from(topology_name),
            torus_dimension: dim,
            is_twisted_torus: self.wrap_around_enabled,
            route_hops: hops,
            semaphore_pool_size: 64,
        }
    }
}

/// Type alias for [`TorusIciRouter`] (`IciTorusRouter`).
pub type IciTorusRouter = TorusIciRouter;

/// Multi-host DAG executor for [`crate::proto::MegaScaleActionGraphProto`] (`MegaScaleActionGraphExecutor`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MegaScaleActionGraphExecutor {
    /// Underlying DCN transport configuration.
    pub transport_config: MegascaleTransportConfigProto,
    /// Monotonic launch identifier counter.
    pub next_launch_id: i32,
}

impl Default for MegaScaleActionGraphExecutor {
    fn default() -> Self {
        Self::new(MegascaleTransportConfigProto {
            num_channels: 4,
            max_inflight_bytes: 4 * 1024 * 1024,
            timeout_ms: 5000,
            enable_zstd_compression: false,
            zstd_compression_level: 0,
        })
    }
}

impl MegaScaleActionGraphExecutor {
    /// Creates a new [`MegaScaleActionGraphExecutor`] with `transport_config`.
    ///
    /// # Arguments
    ///
    /// * `transport_config` - [`MegascaleTransportConfigProto`] configuring DCN channels and compression.
    #[must_use]
    pub const fn new(transport_config: MegascaleTransportConfigProto) -> Self {
        Self {
            transport_config,
            next_launch_id: 1,
        }
    }

    /// Topologically validates and executes a [`crate::proto::MegaScaleActionGraphProto`] over [`DcnLoopbackAndTcpTransport`],
    ///
    /// returning an [`crate::proto::ExecutorTelemetryProto`] and a [`crate::proto::XSpaceProto`] containing the `"MegaScale DCN"` `XPlane`.
    ///
    /// # Arguments
    ///
    /// * `graph` - [`crate::proto::MegaScaleActionGraphProto`] DAG of DCN/DMA/compute actions.
    /// * `payload` - Tensor payload bytes transmitted across the graph stages.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::CollectiveError`] if an action references a cyclic or self-referential input dependency.
    pub fn execute_action_graph(
        &mut self,
        graph: &proto::MegaScaleActionGraphProto,
        payload: &[u8],
    ) -> LibTpuResult<(proto::ExecutorTelemetryProto, proto::XSpaceProto)> {
        let launch_id = self.next_launch_id;
        self.next_launch_id = self.next_launch_id.saturating_add(1);
        let transport = DcnLoopbackAndTcpTransport::new(self.transport_config);
        let mut completed_actions = Vec::with_capacity(graph.actions.len());
        let mut xevents = Vec::with_capacity(graph.actions.len());

        for (step_idx, action) in graph.actions.iter().enumerate() {
            for dep in &action.inputs {
                if let Some(proto::mega_scale_action::input::Source::ActionIndex(dep_idx)) =
                    dep.source
                {
                    if !completed_actions.contains(&dep_idx) {
                        return Err(LibTpuError::CollectiveError {
                            communicator_id: 0,
                            op_name: "MegaScaleActionGraphExecutor::execute_action_graph",
                            reason: format!(
                                "Unsatisfied or cyclic dependency: action {} depends on {dep_idx}",
                                action.index
                            ),
                        });
                    }
                }
            }
            let _ = transport.transmit_socket_dcn_packet(payload)?;
            completed_actions.push(action.index);
            let offset_ps = i64::try_from(step_idx * 1000).unwrap_or(0);
            xevents.push(proto::XEventProto {
                metadata_id: i64::from(action.index),
                duration_ps: 500,
                stats: Vec::new(),
                data: Some(proto::x_event::Data::OffsetPs(offset_ps)),
            });
        }

        let telemetry = proto::ExecutorTelemetryProto {
            pending_graphs: vec![proto::PendingGraphStateProto {
                graph: Some(graph.clone()),
                launch_id,
                completed_actions,
                pending_actions: Vec::new(),
                active_actions: Vec::new(),
                ..proto::PendingGraphStateProto::default()
            }],
        };
        let xspace = proto::XSpaceProto {
            planes: vec![proto::XPlaneProto {
                id: 1,
                name: String::from("/device:TPU:0:MegaScale DCN"),
                lines: vec![proto::XLineProto {
                    id: 1,
                    display_id: 1,
                    name: format!("MegaScaleActionGraph:{}", graph.id),
                    display_name: String::from("MegaScale DCN ActionGraph"),
                    timestamp_ns: 0,
                    duration_ps: i64::try_from(graph.actions.len() * 1000).unwrap_or(0),
                    events: xevents,
                }],
                event_metadata: BTreeMap::new(),
                stat_metadata: BTreeMap::new(),
                stats: Vec::new(),
            }],
            errors: Vec::new(),
            warnings: Vec::new(),
            hostnames: vec![String::from("localhost")],
        };
        Ok((telemetry, xspace))
    }
}

/// Multi-replica and multi-slice collective execution engine (`CollectiveRuntimeEngine`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CollectiveRuntimeEngine;

impl CollectiveRuntimeEngine {
    /// Executes a Ring / Halving-Doubling `AllReduce` across `replica_buffers` using `reduction_op` and `elem_type`.
    ///
    /// # Arguments
    ///
    /// * `replica_buffers` - Slice of input tensor byte buffers (one per participating replica).
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `reduction_op` - [`CollectiveReductionOp`] combiner (`Sum`, `Product`, `Min`, `Max`).
    #[must_use]
    pub fn execute_all_reduce(
        replica_buffers: &[Vec<u8>],
        elem_type: ElementType,
        reduction_op: CollectiveReductionOp,
    ) -> Vec<Vec<u8>> {
        let Some((head, tail)) = replica_buffers.split_first() else {
            return Vec::new();
        };
        if elem_type == ElementType::F32 && (head.len() % 4) == 0 {
            let n_f32 = head.len() / 4;
            let mut acc_f32: Vec<f32> = head
                .chunks_exact(4)
                .map(|c| {
                    let &[b0, b1, b2, b3] = c.first_chunk::<4>().unwrap_or(&[0; 4]);
                    f32::from_le_bytes([b0, b1, b2, b3])
                })
                .collect();
            for shard in tail {
                for (dst, c) in acc_f32.iter_mut().zip(shard.chunks_exact(4)) {
                    let &[b0, b1, b2, b3] = c.first_chunk::<4>().unwrap_or(&[0; 4]);
                    let val = f32::from_le_bytes([b0, b1, b2, b3]);
                    *dst = match reduction_op {
                        CollectiveReductionOp::Sum => *dst + val,
                        CollectiveReductionOp::Product => *dst * val,
                        CollectiveReductionOp::Min => dst.min(val),
                        CollectiveReductionOp::Max => dst.max(val),
                    };
                }
            }
            let mut packed = Vec::with_capacity(n_f32 * 4);
            for v in acc_f32 {
                packed.extend_from_slice(&v.to_le_bytes());
            }
            return vec![packed; replica_buffers.len()];
        }
        let unpacked: Vec<Vec<f64>> = replica_buffers
            .iter()
            .map(|b| elem_type.unpack_to_f64_vec(b))
            .collect();
        let elem_len = unpacked.first().map_or(0, Vec::len);
        let init_val = match reduction_op {
            CollectiveReductionOp::Sum => 0.0,
            CollectiveReductionOp::Product => 1.0,
            CollectiveReductionOp::Min => f64::INFINITY,
            CollectiveReductionOp::Max => f64::NEG_INFINITY,
        };
        let mut reduced = vec![init_val; elem_len];
        for r_vec in &unpacked {
            for (dst, &val) in reduced.iter_mut().zip(r_vec.iter()) {
                *dst = match reduction_op {
                    CollectiveReductionOp::Sum => *dst + val,
                    CollectiveReductionOp::Product => *dst * val,
                    CollectiveReductionOp::Min => dst.min(val),
                    CollectiveReductionOp::Max => dst.max(val),
                };
            }
        }
        let packed = elem_type.pack_from_f64_slice(&reduced);
        vec![packed; replica_buffers.len()]
    }

    /// Executes `ReduceScatter` across `replica_buffers`, reducing with `reduction_op` and scattering
    /// `1 / N` shards to each of the `N` participants.
    ///
    /// # Arguments
    ///
    /// * `replica_buffers` - Slice of input tensor byte buffers.
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `reduction_op` - [`CollectiveReductionOp`] combiner.
    #[must_use]
    pub fn execute_reduce_scatter(
        replica_buffers: &[Vec<u8>],
        elem_type: ElementType,
        reduction_op: CollectiveReductionOp,
    ) -> Vec<Vec<u8>> {
        let Some((first, _)) = replica_buffers.split_first() else {
            return Vec::new();
        };
        let n = replica_buffers.len();
        if elem_type == ElementType::F32
            && first.len() >= n * 4
            && (first.len() % (n * 4)) == 0
            && replica_buffers.iter().all(|b| b.len() == first.len())
        {
            let shard_bytes = first.len() / n;
            let shard_f32 = shard_bytes / 4;
            return (0..n)
                .map(|rank| {
                    let byte_off = rank * shard_bytes;
                    let mut acc = vec![0.0_f32; shard_f32];
                    for (s_idx, r_buf) in replica_buffers.iter().enumerate() {
                        let sub = r_buf.get(byte_off..byte_off + shard_bytes).unwrap_or(&[]);
                        for (dst, c) in acc.iter_mut().zip(sub.chunks_exact(4)) {
                            let &[b0, b1, b2, b3] = c.first_chunk::<4>().unwrap_or(&[0; 4]);
                            let val = f32::from_le_bytes([b0, b1, b2, b3]);
                            *dst = if s_idx == 0 {
                                val
                            } else {
                                match reduction_op {
                                    CollectiveReductionOp::Sum => *dst + val,
                                    CollectiveReductionOp::Product => *dst * val,
                                    CollectiveReductionOp::Min => dst.min(val),
                                    CollectiveReductionOp::Max => dst.max(val),
                                }
                            };
                        }
                    }
                    let mut out = Vec::with_capacity(shard_bytes);
                    for v in acc {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                    out
                })
                .collect();
        }
        let all_reduced = Self::execute_all_reduce(replica_buffers, elem_type, reduction_op);
        let full_vals = all_reduced
            .first()
            .map_or_else(Vec::new, |first_buf| elem_type.unpack_to_f64_vec(first_buf));
        let chunk_len = (full_vals.len() / n).max(1);
        (0..n)
            .map(|rep_idx| {
                let start = (rep_idx * chunk_len).min(full_vals.len());
                let end = (start + chunk_len).min(full_vals.len());
                elem_type.pack_from_f64_slice(full_vals.get(start..end).unwrap_or(&[]))
            })
            .collect()
    }

    /// Executes `AllGather` across `replica_buffers`, concatenating all participant shards in replica order.
    ///
    /// # Arguments
    ///
    /// * `replica_buffers` - Slice of shard byte buffers (one per replica).
    /// * `elem_type` - Tensor [`ElementType`].
    #[must_use]
    pub fn execute_all_gather(replica_buffers: &[Vec<u8>], elem_type: ElementType) -> Vec<Vec<u8>> {
        if replica_buffers.is_empty() {
            return Vec::new();
        }
        if elem_type.bit_size() >= 8 {
            let total_bytes: usize = replica_buffers.iter().map(Vec::len).sum();
            let mut packed = Vec::with_capacity(total_bytes);
            for buf in replica_buffers {
                packed.extend_from_slice(buf);
            }
            return vec![packed; replica_buffers.len()];
        }
        let mut gathered_vals = Vec::new();
        for buf in replica_buffers {
            gathered_vals.extend(elem_type.unpack_to_f64_vec(buf));
        }
        let packed = elem_type.pack_from_f64_slice(&gathered_vals);
        vec![packed; replica_buffers.len()]
    }

    /// Executes `AllToAll` across `replica_buffers`, splitting each replica's buffer into `N` chunks
    /// and transposing chunk `(src, dst)` to replica `dst`.
    ///
    /// # Arguments
    ///
    /// * `replica_buffers` - Slice of input tensor byte buffers.
    /// * `elem_type` - Tensor [`ElementType`].
    #[must_use]
    pub fn execute_all_to_all(replica_buffers: &[Vec<u8>], elem_type: ElementType) -> Vec<Vec<u8>> {
        let Some((first, _)) = replica_buffers.split_first() else {
            return Vec::new();
        };
        let n = replica_buffers.len();
        if elem_type.bit_size() >= 8
            && first.len() >= n
            && (first.len() % n) == 0
            && replica_buffers.iter().all(|b| b.len() == first.len())
        {
            let seg = first.len() / n;
            return (0..n)
                .map(|dst_rep| {
                    let mut out = Vec::with_capacity(first.len());
                    let off = dst_rep * seg;
                    for src_buf in replica_buffers {
                        out.extend_from_slice(src_buf.get(off..off + seg).unwrap_or(&[]));
                    }
                    out
                })
                .collect();
        }
        let unpacked: Vec<Vec<f64>> = replica_buffers
            .iter()
            .map(|b| elem_type.unpack_to_f64_vec(b))
            .collect();
        let elem_len = unpacked.first().map_or(0, Vec::len);
        let chunk_len = (elem_len / n).max(1);

        (0..n)
            .map(|dst_rep| {
                let mut dst_vals = Vec::with_capacity(elem_len);
                for src_vec in &unpacked {
                    let start = (dst_rep * chunk_len).min(src_vec.len());
                    let end = (start + chunk_len).min(src_vec.len());
                    dst_vals.extend_from_slice(src_vec.get(start..end).unwrap_or(&[]));
                }
                elem_type.pack_from_f64_slice(&dst_vals)
            })
            .collect()
    }

    /// Executes `CollectivePermute` routing full replica buffers across explicit `(source_replica, target_replica)` pairs.
    ///
    /// Unmapped target replicas receive a zero-filled buffer matching the first replica's byte length.
    ///
    /// # Arguments
    ///
    /// * `replica_buffers` - Slice of input tensor byte buffers.
    /// * `source_target_pairs` - Slice of `(source_replica_id, target_replica_id)` routing pairs.
    #[must_use]
    pub fn execute_collective_permute(
        replica_buffers: &[Vec<u8>],
        source_target_pairs: &[(usize, usize)],
    ) -> Vec<Vec<u8>> {
        let zero_len = replica_buffers.first().map_or(0, Vec::len);
        let mut outputs = vec![vec![0_u8; zero_len]; replica_buffers.len()];
        for &(src, dst) in source_target_pairs {
            if let (Some(src_buf), Some(dst_slot)) =
                (replica_buffers.get(src), outputs.get_mut(dst))
            {
                dst_slot.clone_from(src_buf);
            }
        }
        outputs
    }

    /// Executes `CollectiveBroadcast` copying the buffer of `source_replica_id` to all
    /// participating replicas in `replica_buffers`.
    ///
    /// # Arguments
    ///
    /// * `replica_buffers` - Slice of input tensor byte buffers (one per replica).
    /// * `source_replica_id` - Index of the root replica whose buffer is broadcast (`0..N`).
    #[must_use]
    pub fn execute_collective_broadcast(
        replica_buffers: &[Vec<u8>],
        source_replica_id: usize,
    ) -> Vec<Vec<u8>> {
        if replica_buffers.is_empty() {
            return Vec::new();
        }
        let root_buf = replica_buffers
            .get(source_replica_id)
            .or_else(|| replica_buffers.first())
            .cloned()
            .unwrap_or_default();
        vec![root_buf; replica_buffers.len()]
    }

    /// Executes variable-length `RaggedAllToAll` across `replica_buffers`,
    ///
    /// exchanging variable-sized element slices from each source replica `src` to each destination replica `dst` according to `input_offsets[src][dst]`, `send_sizes[src][dst]`, and `output_offsets[dst][src]`.
    ///
    /// # Arguments
    ///
    /// * `replica_buffers` - Slice of input tensor byte buffers (one per replica).
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `input_offsets` - Per-replica slice of element start offsets (`[N][N]`).
    /// * `send_sizes` - Per-replica slice of element counts to send (`[N][N]`).
    /// * `output_offsets` - Per-replica slice of destination element start offsets (`[N][N]`).
    #[must_use]
    pub fn execute_ragged_all_to_all(
        replica_buffers: &[Vec<u8>],
        elem_type: ElementType,
        input_offsets: &[Vec<usize>],
        send_sizes: &[Vec<usize>],
        output_offsets: &[Vec<usize>],
    ) -> Vec<Vec<u8>> {
        if replica_buffers.is_empty() {
            return Vec::new();
        }
        let unpacked: Vec<Vec<f64>> = replica_buffers
            .iter()
            .map(|b| elem_type.unpack_to_f64_vec(b))
            .collect();
        let n = unpacked.len();
        (0..n)
            .map(|dst_rep| {
                let mut dst_vals = unpacked.get(dst_rep).cloned().unwrap_or_default();
                for (src_rep, src_vec) in unpacked.iter().enumerate() {
                    let in_off = input_offsets
                        .get(src_rep)
                        .and_then(|r| r.get(dst_rep))
                        .copied()
                        .unwrap_or(0);
                    let count = send_sizes
                        .get(src_rep)
                        .and_then(|r| r.get(dst_rep))
                        .copied()
                        .unwrap_or(0);
                    let out_off = output_offsets
                        .get(dst_rep)
                        .and_then(|r| r.get(src_rep))
                        .copied()
                        .unwrap_or(0);
                    let safe_count = count
                        .min(src_vec.len().saturating_sub(in_off))
                        .min(dst_vals.len().saturating_sub(out_off));
                    dst_vals
                        .get_mut(out_off..out_off + safe_count)
                        .unwrap_or(&mut [])
                        .copy_from_slice(src_vec.get(in_off..in_off + safe_count).unwrap_or(&[]));
                }
                elem_type.pack_from_f64_slice(&dst_vals)
            })
            .collect()
    }

    /// Executes a two-tier hierarchical Intra-Slice ICI Torus + Inter-Slice `MegaScale` DCN collective (`AllReduce`, `ReduceScatter`,
    ///
    /// or `AllGather`) across `slices_of_chip_buffers` (`[num_slices][chips_per_slice]`), returning both the resulting per-slice chip buffers and the [`crate::proto::MegascaleCollectiveScheduleProto`].
    ///
    /// # Arguments
    ///
    /// * `collective_name` - Collective operation identifier.
    /// * `torus_router` - Intra-slice [`TorusIciRouter`] governing optical ICI ring reduction.
    /// * `dcn_tree` - Inter-slice [`crate::proto::DcnTopologyTreeProto`] governing DCN exchange.
    /// * `slices_of_chip_buffers` - Nested `[slice_idx][chip_idx]` input tensor byte buffers.
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `reduction_op` - [`CollectiveReductionOp`] combiner.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if intra-slice ICI routing or inter-slice DCN packet framing fails.
    pub fn execute_hierarchical_ici_dcn_collective(
        collective_name: &str,
        torus_router: &TorusIciRouter,
        dcn_tree: &proto::DcnTopologyTreeProto,
        slices_of_chip_buffers: &[Vec<Vec<u8>>],
        elem_type: ElementType,
        reduction_op: CollectiveReductionOp,
    ) -> LibTpuResult<(Vec<Vec<Vec<u8>>>, proto::MegascaleCollectiveScheduleProto)> {
        let mut slice_leaders = Vec::with_capacity(slices_of_chip_buffers.len());
        let mut channel_descriptors = Vec::new();
        for (s_idx, slice_chips) in slices_of_chip_buffers.iter().enumerate() {
            let local_reduced = Self::execute_all_reduce(slice_chips, elem_type, reduction_op);
            let leader = local_reduced.first().cloned().unwrap_or_default();
            let next_slice = (s_idx + 1) % slices_of_chip_buffers.len().max(1);
            channel_descriptors.push(proto::MegascaleChannelSliceDescriptorProto {
                channel_id: u32::try_from(s_idx).unwrap_or(0),
                src_slice_id: i32::try_from(s_idx).unwrap_or(0),
                dst_slice_id: i32::try_from(next_slice).unwrap_or(0),
                payload_bytes: leader.len() as u64,
                ici_ring_stage: torus_router.mesh_bounds.x.max(1),
            });
            slice_leaders.push(leader);
        }
        let dcn_reduced = DcnLoopbackAndTcpTransport::execute_two_tier_torus_dcn_all_reduce(
            torus_router,
            dcn_tree,
            &slice_leaders,
            elem_type,
            reduction_op,
        )?;
        let mut final_slices = Vec::with_capacity(slices_of_chip_buffers.len());
        for (slice_chips, dcn_buf) in slices_of_chip_buffers.iter().zip(dcn_reduced) {
            final_slices.push(vec![dcn_buf; slice_chips.len()]);
        }
        let red_code = match reduction_op {
            CollectiveReductionOp::Sum => 0,
            CollectiveReductionOp::Product => 1,
            CollectiveReductionOp::Min => 2,
            CollectiveReductionOp::Max => 3,
        };
        let sched = proto::MegascaleCollectiveScheduleProto {
            collective_name: String::from(collective_name),
            reduction_kind: red_code,
            hierarchical_ici_then_dcn: true,
            channel_descriptors,
        };
        Ok((final_slices, sched))
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! Unit tests for `CollectiveRuntimeEngine` non-`F32`, sub-byte, and fallback collective paths.

    use super::*;

    /// Verifies `execute_all_reduce` and `execute_reduce_scatter` across all reduction ops and fallback guards.
    #[test]
    fn test_collective_runtime_all_reduce_and_reduce_scatter_fallbacks() {
        assert_eq!(
            CollectiveRuntimeEngine::execute_all_reduce(
                &[],
                ElementType::F32,
                CollectiveReductionOp::Sum
            )
            .len(),
            0
        );
        // `elem_type == ElementType::F32` true, `(head.len() % 4) == 0` false
        let unaligned_f32 = [vec![1_u8, 2, 3], vec![4_u8, 5, 6]];
        assert_eq!(
            CollectiveRuntimeEngine::execute_all_reduce(
                &unaligned_f32,
                ElementType::F32,
                CollectiveReductionOp::Sum
            )
            .len(),
            2
        );

        // Non-`F32` (`S32`) `execute_all_reduce` across all 4 `CollectiveReductionOp` arms
        let s32_a = ElementType::S32.pack_from_f64_slice(&[2.0, 5.0]);
        let s32_b = ElementType::S32.pack_from_f64_slice(&[3.0, 4.0]);
        let s32_pair = [s32_a, s32_b];
        for op in [
            CollectiveReductionOp::Sum,
            CollectiveReductionOp::Product,
            CollectiveReductionOp::Min,
            CollectiveReductionOp::Max,
        ] {
            let outs = CollectiveRuntimeEngine::execute_all_reduce(&s32_pair, ElementType::S32, op);
            assert_eq!(outs.len(), 2);
        }

        // `execute_reduce_scatter` empty + `F32` fast path across `Sum`, `Product`, `Min`, `Max`
        assert_eq!(
            CollectiveRuntimeEngine::execute_reduce_scatter(
                &[],
                ElementType::F32,
                CollectiveReductionOp::Sum
            )
            .len(),
            0
        );
        let f32_a = [2.0_f32, 6.0].map(f32::to_le_bytes).concat();
        let f32_b = [3.0_f32, 4.0].map(f32::to_le_bytes).concat();
        let f32_pair = [f32_a.clone(), f32_b];
        for op in [
            CollectiveReductionOp::Sum,
            CollectiveReductionOp::Product,
            CollectiveReductionOp::Min,
            CollectiveReductionOp::Max,
        ] {
            let rs_outs =
                CollectiveRuntimeEngine::execute_reduce_scatter(&f32_pair, ElementType::F32, op);
            assert_eq!(rs_outs.len(), 2);
        }

        // `execute_reduce_scatter` fallback conditions:
        // 1) non-`F32` (`S32`)
        assert_eq!(
            CollectiveRuntimeEngine::execute_reduce_scatter(
                &s32_pair,
                ElementType::S32,
                CollectiveReductionOp::Sum
            )
            .len(),
            2
        );
        // 2) `F32` with `first.len() < n * 4` (`4 < 8`)
        let short_f32 = [
            1.0_f32.to_le_bytes().to_vec(),
            2.0_f32.to_le_bytes().to_vec(),
        ];
        assert_eq!(
            CollectiveRuntimeEngine::execute_reduce_scatter(
                &short_f32,
                ElementType::F32,
                CollectiveReductionOp::Sum
            )
            .len(),
            2
        );
        // 3) `F32` with `first.len() >= n * 4` (`12 >= 8`) but `12 % 8 != 0`
        let three_f32 = [1.0_f32, 2.0, 3.0].map(f32::to_le_bytes).concat();
        assert_eq!(
            CollectiveRuntimeEngine::execute_reduce_scatter(
                &[three_f32.clone(), three_f32],
                ElementType::F32,
                CollectiveReductionOp::Sum
            )
            .len(),
            2
        );
        // 4) `F32` with mismatched replica lengths (`8` vs `4`)
        assert_eq!(
            CollectiveRuntimeEngine::execute_reduce_scatter(
                &[f32_a, 1.0_f32.to_le_bytes().to_vec()],
                ElementType::F32,
                CollectiveReductionOp::Sum
            )
            .len(),
            2
        );
    }

    /// Verifies `execute_all_gather` and `execute_all_to_all` sub-byte (`U4`) and misaligned byte fallbacks.
    #[test]
    fn test_collective_runtime_all_gather_and_all_to_all_subbyte_fallbacks() {
        assert_eq!(
            CollectiveRuntimeEngine::execute_all_gather(&[], ElementType::U4).len(),
            0
        );
        let u4_pair = [vec![0x21_u8], vec![0x43_u8]];
        let ag_u4 = CollectiveRuntimeEngine::execute_all_gather(&u4_pair, ElementType::U4);
        assert_eq!(ag_u4.len(), 2);

        assert_eq!(
            CollectiveRuntimeEngine::execute_all_to_all(&[], ElementType::U4).len(),
            0
        );
        // Sub-byte (`bit_size() < 8`) fallback
        let a2a_u4 = CollectiveRuntimeEngine::execute_all_to_all(&u4_pair, ElementType::U4);
        assert_eq!(a2a_u4.len(), 2);
        // `bit_size() >= 8` (`U8`), `first.len() < n` (`1 < 2`)
        assert_eq!(
            CollectiveRuntimeEngine::execute_all_to_all(&[vec![1_u8], vec![2_u8]], ElementType::U8)
                .len(),
            2
        );
        // `bit_size() >= 8` (`U8`), `first.len() >= n` (`3 >= 2`), `3 % 2 != 0`
        assert_eq!(
            CollectiveRuntimeEngine::execute_all_to_all(
                &[vec![1_u8, 2, 3], vec![4_u8, 5, 6]],
                ElementType::U8
            )
            .len(),
            2
        );
        // `bit_size() >= 8` (`U8`), mismatched replica lengths (`2` vs `4`)
        assert_eq!(
            CollectiveRuntimeEngine::execute_all_to_all(
                &[vec![1_u8, 2], vec![3_u8, 4, 5, 6]],
                ElementType::U8
            )
            .len(),
            2
        );
    }
}
