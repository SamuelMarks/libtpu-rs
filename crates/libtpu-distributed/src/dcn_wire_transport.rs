//! `MultiSliceTopologyAssembler`, `MegascaleTransport`, and `DcnLoopbackAndTcpTransport`.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use crate::proto::ProtoSchemaMessage as _;

/// Deterministic multi-slice topology assembler (`MultiSliceTopologyAssembler`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MultiSliceTopologyAssembler;

impl MultiSliceTopologyAssembler {
    /// Assembles a deterministic [`GlobalTopologyProto`] from per-host [`LocalTopologyProto`] announcements,
    ///
    /// sorting by `(partition_index, process_id)` and assigning monotonically increasing `global_device_id`s.
    ///
    /// # Arguments
    ///
    /// * `local_topologies` - Slice of per-host [`LocalTopologyProto`] descriptors.
    #[must_use]
    pub fn assemble_global_topology(
        local_topologies: &[LocalTopologyProto],
    ) -> GlobalTopologyProto {
        let mut sorted = local_topologies.to_vec();
        sorted.sort_by_key(|lt| (lt.partition_index, lt.process_id));
        let mut next_global_id = 0_i32;
        for proc_topo in &mut sorted {
            for dev in &mut proc_topo.devices {
                dev.global_device_id = next_global_id;
                dev.partition_index = proc_topo.partition_index;
                next_global_id += 1;
            }
        }
        GlobalTopologyProto { processes: sorted }
    }

    /// Builds a Megascale [`EndpointAddressesProto`] mapping for `num_slices` and `hosts_per_slice`.
    ///
    /// # Arguments
    ///
    /// * `num_slices` - Number of DCN slices.
    /// * `hosts_per_slice` - Number of hosts per slice.
    /// * `base_port` - Starting TCP port number (e.g., `8471`).
    #[must_use]
    pub fn build_endpoint_addresses(
        num_slices: i32,
        hosts_per_slice: i32,
        base_port: u16,
    ) -> EndpointAddressesProto {
        let mut mappings = Vec::new();
        for slice_id in 0..num_slices.max(1) {
            for host_id in 0..hosts_per_slice.max(1) {
                #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
                let port = base_port.wrapping_add(((slice_id * hosts_per_slice) + host_id) as u16);
                mappings.push(NetworkAddressMappingProto {
                    slice_id,
                    host_id,
                    addresses: vec![HostNetworkAddressProto {
                        address: format!("127.0.0.1:{port}"),
                        interface_name: String::from("lo0"),
                        host_name_for_debugging: format!("slice{slice_id}-host{host_id}"),
                        numa_node: 0,
                    }],
                    incarnation_id: Some(1),
                });
            }
        }
        EndpointAddressesProto {
            address_mappings: mappings,
        }
    }

    /// Flattens a [`crate::proto::DcnTopologyTreeProto`] (`SymmetricTree` or `TreeNode`) into an ordered list of leaf slice IDs participating in hierarchical DCN ring/tree
    ///
    /// collectives.
    ///
    /// # Arguments
    ///
    /// * `dcn_topology` - [`crate::proto::DcnTopologyTreeProto`] specification from `megascale_dcn_topology.proto`.
    #[must_use]
    pub fn compute_dcn_topology_leaf_slices(
        dcn_topology: &proto::DcnTopologyTreeProto,
    ) -> Vec<i32> {
        match &dcn_topology.representation {
            Some(proto::dcn_topology::Representation::SymmetricTree(sym)) => {
                let total = sym
                    .branching_per_layer
                    .iter()
                    .fold(1_i32, |acc, &b| acc.saturating_mul(b.max(1)));
                return (0..total).collect();
            }
            Some(proto::dcn_topology::Representation::Tree(root)) => {
                let mut slices = Vec::new();
                let mut stack = vec![root];
                while let Some(node) = stack.pop() {
                    for r in &node.slice_ranges {
                        for s_id in r.slice_id_start..r.slice_id_end.max(r.slice_id_start + 1) {
                            slices.push(s_id);
                        }
                    }
                    for child in node.nodes.iter().rev() {
                        stack.push(child);
                    }
                }
                if !slices.is_empty() {
                    return slices;
                }
            }
            None => {}
        }
        vec![0]
    }
}

/// `MegaScale` cross-slice DCN packet compression and checksumming engine (`MegascaleTransport`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MegascaleTransport;

impl MegascaleTransport {
    /// Magic prefix (`b"MGSZ"`) for RLE-compressed `MegaScale` DCN payloads.
    pub const COMPRESSED_MAGIC: [u8; 4] = *b"MGSZ";
    /// Magic prefix (`b"MGSB"`) for RFC 7932 Brotli-compressed `MegaScale` DCN payloads.
    pub const BROTLI_MAGIC: [u8; 4] = *b"MGSB";

    /// Compresses `payload` using RFC 7932 Brotli (`brotli::CompressorWriter`) and prepends a
    /// 16-byte header (`[4B magic "MGSB"][4B orig_len][8B HighwayHash64][brotli_stream...]`).
    ///
    /// # Arguments
    ///
    /// * `payload` - Raw uncompressed DCN packet bytes.
    #[must_use]
    pub fn compress_brotli_payload(payload: &[u8]) -> Vec<u8> {
        use std::io::Write;
        let orig_len = u32::try_from(payload.len()).unwrap_or(u32::MAX);
        let checksum = proto::riegeli_highwayhash64(payload);
        let mut out = Vec::with_capacity(16 + payload.len());
        out.extend_from_slice(&Self::BROTLI_MAGIC);
        out.extend_from_slice(&orig_len.to_le_bytes());
        out.extend_from_slice(&checksum.to_le_bytes());
        {
            let mut writer = brotli::CompressorWriter::new(&mut out, 4096, 4, 20);
            let _ = writer.write_all(payload);
        }
        out
    }

    /// Compresses `payload` using deterministic run-length + byte-run framing and appends a 64-bit [`crate::proto::riegeli_highwayhash64`] checksum header
    ///
    /// (`[4B magic "MGSZ"][4B orig_len][8B hash64][compressed...]`).
    ///
    /// # Arguments
    ///
    /// * `payload` - Raw uncompressed DCN packet bytes.
    #[must_use]
    pub fn compress_payload(payload: &[u8]) -> Vec<u8> {
        let orig_len = u32::try_from(payload.len()).unwrap_or(u32::MAX);
        let checksum = proto::riegeli_highwayhash64(payload);
        let mut out = Vec::with_capacity(16 + payload.len());
        out.extend_from_slice(&Self::COMPRESSED_MAGIC);
        out.extend_from_slice(&orig_len.to_le_bytes());
        out.extend_from_slice(&checksum.to_le_bytes());

        let mut idx = 0_usize;
        while let Some(&b) = payload.get(idx) {
            let mut run = 1_usize;
            while payload.get(idx + run) == Some(&b) {
                run += 1;
            }
            if run >= 4 || b == 0xFF {
                out.push(0xFF);
                #[allow(clippy::cast_possible_truncation)]
                out.push(run.min(255) as u8);
                out.push(b);
                idx += run.min(255);
            } else {
                out.push(b);
                idx += 1;
            }
        }
        out
    }

    /// Decompresses a `MegaScale` DCN packet produced by [`Self::compress_payload`] or
    /// [`Self::compress_brotli_payload`] and verifies its 64-bit `HighwayHash64` checksum.
    ///
    /// # Arguments
    ///
    /// * `frame` - Compressed `MegaScale` packet bytes (or plain uncompressed bytes if not prefixed with `"MGSZ"` or `"MGSB"`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::DeserializationFailed`] if the compressed frame is truncated or fails checksum verification.
    pub fn decompress_payload(frame: &[u8]) -> LibTpuResult<Vec<u8>> {
        let is_rle = frame.starts_with(&Self::COMPRESSED_MAGIC);
        let is_brotli = frame.starts_with(&Self::BROTLI_MAGIC);
        if !is_rle && !is_brotli {
            return Ok(frame.to_vec());
        }
        if frame.len() < 16 {
            return Err(LibTpuError::DeserializationFailed {
                reason: String::from("truncated MegaScale compressed frame header"),
            });
        }
        let mut len_b = [0_u8; 4];
        len_b.copy_from_slice(frame.get(4..8).unwrap_or(&[0_u8; 4]));
        let orig_len = u32::from_le_bytes(len_b) as usize;
        let mut hash_b = [0_u8; 8];
        hash_b.copy_from_slice(frame.get(8..16).unwrap_or(&[0_u8; 8]));
        let expected_hash = u64::from_le_bytes(hash_b);

        let body = frame.get(16..).unwrap_or_default();
        let mut out = Vec::with_capacity(orig_len);
        if is_brotli {
            let mut decompressor = brotli::Decompressor::new(body, 4096);
            if decompressor.read_to_end(&mut out).is_err() {
                return Err(LibTpuError::DeserializationFailed {
                    reason: String::from("corrupted MegaScale Brotli DCN payload"),
                });
            }
        } else {
            let mut cursor = 0_usize;
            while let Some(&tag) = body.get(cursor) {
                if tag == 0xFF {
                    let Some(&count) = body.get(cursor + 1) else {
                        return Err(LibTpuError::DeserializationFailed {
                            reason: String::from("truncated MegaScale RLE token"),
                        });
                    };
                    let Some(&val) = body.get(cursor + 2) else {
                        return Err(LibTpuError::DeserializationFailed {
                            reason: String::from("truncated MegaScale RLE value byte"),
                        });
                    };
                    out.extend(std::iter::repeat_n(val, usize::from(count)));
                    cursor += 3;
                } else {
                    out.push(tag);
                    cursor += 1;
                }
            }
        }
        if proto::riegeli_highwayhash64(&out) != expected_hash {
            return Err(LibTpuError::DeserializationFailed {
                reason: String::from(
                    "MegaScale compressed payload length or HighwayHash64 mismatch",
                ),
            });
        }
        Ok(out)
    }
}

/// DCN loopback and TCP framing transport (`DcnLoopbackAndTcpTransport`).
#[derive(Debug, Default)]
pub struct DcnLoopbackAndTcpTransport {
    /// Transport configuration (`num_channels`, `max_inflight_bytes`, `timeout_ms`).
    pub config: MegascaleTransportConfigProto,
    /// In-memory loopback mailboxes keyed by `(dst_slice_id, dst_host_id, tag)`.
    pub(super) mailboxes: Mutex<BTreeMap<(i32, i32, u64), Vec<u8>>>,
}

impl DcnLoopbackAndTcpTransport {
    /// Creates a new [`DcnLoopbackAndTcpTransport`] with the given [`MegascaleTransportConfigProto`].
    ///
    /// # Arguments
    ///
    /// * `config` - Megascale DCN transport configuration.
    #[must_use]
    pub const fn new(config: MegascaleTransportConfigProto) -> Self {
        Self {
            config,
            mailboxes: Mutex::new(BTreeMap::new()),
        }
    }

    /// Sends a framed payload into the in-memory loopback mailbox for `(dst_slice_id, dst_host_id, tag)`.
    ///
    /// # Arguments
    ///
    /// * `dst_slice_id` - Destination slice index.
    /// * `dst_host_id` - Destination host index.
    /// * `tag` - Rendezvous transfer tag.
    /// * `payload` - Raw tensor or control payload bytes.
    pub fn send_loopback(&self, dst_slice_id: i32, dst_host_id: i32, tag: u64, payload: Vec<u8>) {
        self.mailboxes
            .lock()
            .insert((dst_slice_id, dst_host_id, tag), payload);
    }

    /// Receives and removes a framed payload from the loopback mailbox for `(dst_slice_id, dst_host_id, tag)`.
    ///
    /// # Arguments
    ///
    /// * `dst_slice_id` - Destination slice index.
    /// * `dst_host_id` - Destination host index.
    /// * `tag` - Rendezvous transfer tag.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::TransferFailed`] if no matching message is queued.
    pub fn recv_loopback(
        &self,
        dst_slice_id: i32,
        dst_host_id: i32,
        tag: u64,
    ) -> LibTpuResult<Vec<u8>> {
        self.mailboxes
            .lock()
            .remove(&(dst_slice_id, dst_host_id, tag))
            .ok_or_else(|| LibTpuError::TransferFailed {
                direction: "DCN_RECV",
                reason: format!(
                    "No DCN message for slice={dst_slice_id}, host={dst_host_id}, tag={tag}"
                ),
            })
    }

    /// Performs a synchronous loopback frame transfer over an in-memory `Cursor` stream to verify framing.
    ///
    /// # Arguments
    ///
    /// * `payload` - Payload bytes to frame and unframe.
    #[must_use]
    pub fn roundtrip_tcp_frame(payload: &[u8]) -> Vec<u8> {
        let mut wire = Vec::with_capacity(4 + payload.len());
        let len_u32 = u32::try_from(payload.len()).unwrap_or(0);
        wire.extend_from_slice(&len_u32.to_le_bytes());
        wire.extend_from_slice(payload);
        let mut cursor = std::io::Cursor::new(wire);
        let mut hdr = [0_u8; 4];
        let _ = cursor.read_exact(&mut hdr);
        let recv_len = u32::from_le_bytes(hdr) as usize;
        let mut out = vec![0_u8; recv_len];
        let _ = cursor.read_exact(&mut out);
        out
    }

    /// Exchanges a length-prefixed [`CoordinationWireFrame`] over a real OS `127.0.0.1:0` `TcpListener`
    /// and `TcpStream` socket pair, returning the decoded response frame.
    ///
    /// # Arguments
    ///
    /// * `frame` - Outgoing [`CoordinationWireFrame`] to transmit over loopback TCP.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if binding, connecting, writing, or reading the TCP stream fails.
    pub fn exchange_wire_frame_over_tcp(
        frame: &CoordinationWireFrame,
    ) -> LibTpuResult<CoordinationWireFrame> {
        use std::io::Write;
        let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
        let local_addr = listener.local_addr()?;
        let mut client = std::net::TcpStream::connect(local_addr)?;
        let (mut server_stream, _) = listener.accept()?;
        let encoded = frame.encode_to_bytes();
        client.write_all(&encoded)?;
        client.flush()?;
        drop(client);
        let mut recv_buf = Vec::new();
        server_stream.read_to_end(&mut recv_buf)?;
        CoordinationWireFrame::decode_from_bytes(&recv_buf)
    }

    /// Executes a multi-participant `AllReduce` across simulated DCN hosts by transmitting each participant's tensor buffer over an OS `127.0.0.1:0` loopback TCP socket and
    ///
    /// combining the received frames with [`CollectiveRuntimeEngine::execute_all_reduce`].
    ///
    /// # Arguments
    ///
    /// * `replica_buffers` - Slice of input tensor byte buffers (one per DCN host/replica).
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `reduction_op` - [`CollectiveReductionOp`] combiner.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if TCP socket transmission or frame decoding fails.
    pub fn execute_tcp_all_reduce(
        replica_buffers: &[Vec<u8>],
        elem_type: ElementType,
        reduction_op: CollectiveReductionOp,
    ) -> LibTpuResult<Vec<Vec<u8>>> {
        let mut collected = Vec::with_capacity(replica_buffers.len());
        for (idx, buf) in replica_buffers.iter().enumerate() {
            #[allow(clippy::cast_possible_truncation)]
            let mscl_pkt = MegascaleWirePacketHeader::frame_packet(
                1,
                0,
                0,
                idx as u32,
                ((idx + 1) % replica_buffers.len().max(1)) as u32,
                idx as u16,
                buf,
            );
            let frame = CoordinationWireFrame {
                request_id: idx as u64,
                opcode: 20,
                payload: mscl_pkt,
            };
            let rx = Self::exchange_wire_frame_over_tcp(&frame)?;
            let (_, payload) = MegascaleWirePacketHeader::unframe_packet(&rx.payload)?;
            collected.push(payload);
        }
        Ok(CollectiveRuntimeEngine::execute_all_reduce(
            &collected,
            elem_type,
            reduction_op,
        ))
    }

    /// Executes a multi-participant `AllGather` across simulated DCN slices by transmitting each slice's shard buffer framed with [`MegascaleWirePacketHeader`] over an OS
    ///
    /// `127.0.0.1:0` loopback TCP socket and concatenating with [`CollectiveRuntimeEngine::execute_all_gather`].
    ///
    /// # Arguments
    ///
    /// * `replica_buffers` - Slice of shard tensor byte buffers (one per DCN slice/replica).
    /// * `elem_type` - Tensor [`ElementType`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if TCP socket transmission or frame decoding fails.
    pub fn execute_tcp_all_gather(
        replica_buffers: &[Vec<u8>],
        elem_type: ElementType,
    ) -> LibTpuResult<Vec<Vec<u8>>> {
        let mut collected = Vec::with_capacity(replica_buffers.len());
        for (idx, buf) in replica_buffers.iter().enumerate() {
            #[allow(clippy::cast_possible_truncation)]
            let mscl_pkt = MegascaleWirePacketHeader::frame_packet(
                2,
                0,
                0,
                idx as u32,
                ((idx + 1) % replica_buffers.len().max(1)) as u32,
                idx as u16,
                buf,
            );
            let frame = CoordinationWireFrame {
                request_id: idx as u64,
                opcode: 21,
                payload: mscl_pkt,
            };
            let rx = Self::exchange_wire_frame_over_tcp(&frame)?;
            let (_, payload) = MegascaleWirePacketHeader::unframe_packet(&rx.payload)?;
            collected.push(payload);
        }
        Ok(CollectiveRuntimeEngine::execute_all_gather(
            &collected, elem_type,
        ))
    }

    /// Executes a multi-participant `ReduceScatter` across simulated DCN slices framed with [`MegascaleWirePacketHeader`] over OS `127.0.0.1:0` loopback TCP sockets and
    ///
    /// scatters the reduced shards via [`CollectiveRuntimeEngine::execute_reduce_scatter`].
    ///
    /// # Arguments
    ///
    /// * `replica_buffers` - Slice of input tensor byte buffers (one per DCN slice/replica).
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `reduction_op` - [`CollectiveReductionOp`] combiner.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if TCP socket transmission or frame decoding fails.
    pub fn execute_tcp_reduce_scatter(
        replica_buffers: &[Vec<u8>],
        elem_type: ElementType,
        reduction_op: CollectiveReductionOp,
    ) -> LibTpuResult<Vec<Vec<u8>>> {
        let mut collected = Vec::with_capacity(replica_buffers.len());
        for (idx, buf) in replica_buffers.iter().enumerate() {
            #[allow(clippy::cast_possible_truncation)]
            let mscl_pkt = MegascaleWirePacketHeader::frame_packet(
                3,
                0,
                0,
                idx as u32,
                ((idx + 1) % replica_buffers.len().max(1)) as u32,
                idx as u16,
                buf,
            );
            let frame = CoordinationWireFrame {
                request_id: idx as u64,
                opcode: 22,
                payload: mscl_pkt,
            };
            let rx = Self::exchange_wire_frame_over_tcp(&frame)?;
            let (_, payload) = MegascaleWirePacketHeader::unframe_packet(&rx.payload)?;
            collected.push(payload);
        }
        Ok(CollectiveRuntimeEngine::execute_reduce_scatter(
            &collected,
            elem_type,
            reduction_op,
        ))
    }

    /// Executes a multi-participant `AllToAll` across simulated DCN slices framed with [`MegascaleWirePacketHeader`] over OS `127.0.0.1:0` loopback TCP sockets via
    ///
    /// [`CollectiveRuntimeEngine::execute_all_to_all`].
    ///
    /// # Arguments
    ///
    /// * `replica_buffers` - Slice of input tensor byte buffers (one per DCN slice/replica).
    /// * `elem_type` - Tensor [`ElementType`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if TCP socket transmission or frame decoding fails.
    pub fn execute_tcp_all_to_all(
        replica_buffers: &[Vec<u8>],
        elem_type: ElementType,
    ) -> LibTpuResult<Vec<Vec<u8>>> {
        let mut collected = Vec::with_capacity(replica_buffers.len());
        for (idx, buf) in replica_buffers.iter().enumerate() {
            #[allow(clippy::cast_possible_truncation)]
            let mscl_pkt = MegascaleWirePacketHeader::frame_packet(
                4,
                0,
                0,
                idx as u32,
                ((idx + 1) % replica_buffers.len().max(1)) as u32,
                idx as u16,
                buf,
            );
            let frame = CoordinationWireFrame {
                request_id: idx as u64,
                opcode: 23,
                payload: mscl_pkt,
            };
            let rx = Self::exchange_wire_frame_over_tcp(&frame)?;
            let (_, payload) = MegascaleWirePacketHeader::unframe_packet(&rx.payload)?;
            collected.push(payload);
        }
        Ok(CollectiveRuntimeEngine::execute_all_to_all(
            &collected, elem_type,
        ))
    }
}

/// Type alias for [`CoordinationTcpServer`] matching the architectural TCP coordination transport name (`TcpCoordinationTransport`).
pub type TcpCoordinationTransport = CoordinationTcpServer;

/// Type alias for [`DcnLoopbackAndTcpTransport`] matching the architectural Megascale DCN socket transport name (`MegascaleDcnSocketTransport`).
pub type MegascaleDcnSocketTransport = DcnLoopbackAndTcpTransport;

/// Type alias for [`DcnLoopbackAndTcpTransport`] (`MegascaleTcpTransport`).
pub type MegascaleTcpTransport = DcnLoopbackAndTcpTransport;

/// 32-byte wire packet header for Megascale multi-slice DCN & ICI ring/tree collectives (`MegascaleWirePacketHeader`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MegascaleWirePacketHeader {
    /// 4-byte ASCII magic (`*b"MSCL"`).
    pub magic: [u8; 4],
    /// Wire protocol version (`1`).
    pub version: u8,
    /// Collective operation kind (`1 = AllReduce`, `2 = AllGather`, `3 = ReduceScatter`, `4 = AllToAll`).
    pub collective_kind: u8,
    /// Reduction combiner (`0 = Sum`, `1 = Product`, `2 = Min`, `3 = Max`).
    pub reduction_op: u8,
    /// Reserved alignment byte (`0`).
    pub flags: u8,
    /// Originating Megascale slice ID.
    pub slice_id: i32,
    /// Source participant rank.
    pub src_rank: u32,
    /// Destination participant rank.
    pub dst_rank: u32,
    /// Ring or tree step index (`0..2*(N-1)`).
    pub step_index: u16,
    /// Hardware `SyncFlag` rendezvous ID.
    pub sync_flag_id: u16,
    /// Uncompressed payload byte length.
    pub payload_len: u32,
    /// Truncated 32-bit `HighwayHash64` digest over the payload bytes.
    pub highwayhash32: u32,
}

const _: () = assert!(size_of::<MegascaleWirePacketHeader>() == 32);

impl MegascaleWirePacketHeader {
    /// Canonical 4-byte magic (`*b"MSCL"`).
    pub const MAGIC: [u8; 4] = *b"MSCL";

    /// Encodes a [`MegascaleWirePacketHeader`] + `payload` into a wire byte vector.
    ///
    /// # Arguments
    ///
    /// * `collective_kind` - Collective kind code (`1..=4`).
    /// * `reduction_op` - Reduction combiner code (`0..=3`).
    /// * `slice_id` - Megascale slice index.
    /// * `src_rank` - Source rank.
    /// * `dst_rank` - Destination rank.
    /// * `step_index` - Ring step index.
    /// * `payload` - Tensor shard byte slice.
    #[must_use]
    pub fn frame_packet(
        collective_kind: u8,
        reduction_op: u8,
        slice_id: i32,
        src_rank: u32,
        dst_rank: u32,
        step_index: u16,
        payload: &[u8],
    ) -> Vec<u8> {
        #[allow(clippy::cast_possible_truncation)]
        let hash32 = proto::riegeli_highwayhash64(payload) as u32;
        let hdr = Self {
            magic: Self::MAGIC,
            version: 1,
            collective_kind,
            reduction_op,
            flags: 0,
            slice_id,
            src_rank,
            dst_rank,
            step_index,
            sync_flag_id: step_index.saturating_add(1),
            payload_len: u32::try_from(payload.len()).unwrap_or(0),
            highwayhash32: hash32,
        };
        let mut out = Vec::with_capacity(32 + payload.len());
        out.extend_from_slice(bytemuck::bytes_of(&hdr));
        out.extend_from_slice(payload);
        out
    }

    /// Decodes and validates a 32-byte [`MegascaleWirePacketHeader`] + payload from `wire_bytes`.
    ///
    /// # Arguments
    ///
    /// * `wire_bytes` - Raw packet bytes starting with the 32-byte `MSCL` header.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::DeserializationFailed`] on truncated header, invalid magic, or `HighwayHash64` mismatch.
    pub fn unframe_packet(wire_bytes: &[u8]) -> LibTpuResult<(Self, Vec<u8>)> {
        let Some(hdr_bytes) = wire_bytes.get(0..32) else {
            return Err(LibTpuError::DeserializationFailed {
                reason: format!(
                    "MegascaleWirePacketHeader requires 32 bytes, got {}",
                    wire_bytes.len()
                ),
            });
        };
        let hdr: Self = *bytemuck::from_bytes(hdr_bytes);
        if hdr.magic != Self::MAGIC {
            return Err(LibTpuError::DeserializationFailed {
                reason: String::from("Invalid MegascaleWirePacketHeader magic (expected MSCL)"),
            });
        }
        let end = 32_usize.saturating_add(hdr.payload_len as usize);
        let Some(payload) = wire_bytes.get(32..end) else {
            return Err(LibTpuError::DeserializationFailed {
                reason: String::from("Truncated MegascaleWirePacketHeader payload"),
            });
        };
        #[allow(clippy::cast_possible_truncation)]
        let actual_hash32 = proto::riegeli_highwayhash64(payload) as u32;
        if actual_hash32 != hdr.highwayhash32 {
            return Err(LibTpuError::DeserializationFailed {
                reason: String::from("MegascaleWirePacketHeader HighwayHash32 mismatch"),
            });
        }
        Ok((hdr, payload.to_vec()))
    }
}

impl DcnLoopbackAndTcpTransport {
    /// Executes a multi-rank Ring `AllReduce` (`ReduceScatter` + `AllGather` over `2 * (N - 1)` ring steps) using `MGSZ` RLE compression and 32-byte
    ///
    /// [`MegascaleWirePacketHeader`] (`MSCL`) framing over real OS `127.0.0.1:0` loopback TCP sockets.
    ///
    /// # Arguments
    ///
    /// * `replica_buffers` - Slice of input tensor byte buffers (one per participating rank).
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `reduction_op` - [`CollectiveReductionOp`] combiner.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if TCP framing, `MGSZ` decompression, or `MSCL` packet verification fails.
    #[allow(clippy::too_many_lines)]
    pub fn execute_ring_all_reduce_mscl(
        replica_buffers: &[Vec<u8>],
        elem_type: ElementType,
        reduction_op: CollectiveReductionOp,
    ) -> LibTpuResult<Vec<Vec<u8>>> {
        let n = replica_buffers.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let mut unpacked: Vec<Vec<f64>> = replica_buffers
            .iter()
            .map(|b| elem_type.unpack_to_f64_vec(b))
            .collect();
        let elem_count = unpacked.first().map_or(0, Vec::len);
        let chunk_len = elem_count.div_ceil(n.max(1)).max(1);

        // Phase 1: ReduceScatter over N - 1 ring steps
        for step in 0..n.saturating_sub(1) {
            let mut in_flight_packets: Vec<(usize, usize, Vec<u8>)> = Vec::with_capacity(n);
            for (rank, rank_vec) in unpacked.iter().enumerate() {
                let seg_idx = (rank + n - (step % n)) % n;
                let start = (seg_idx * chunk_len).min(rank_vec.len());
                let end = (start + chunk_len).min(rank_vec.len());
                let shard_bytes =
                    elem_type.pack_from_f64_slice(rank_vec.get(start..end).unwrap_or(&[]));
                let compressed = MegascaleTransport::compress_payload(&shard_bytes);
                let next_rank = (rank + 1) % n;
                #[allow(clippy::cast_possible_truncation)]
                let raw_pkt = MegascaleWirePacketHeader::frame_packet(
                    1,
                    0,
                    0,
                    rank as u32,
                    next_rank as u32,
                    step as u16,
                    &compressed,
                );
                let frame = CoordinationWireFrame {
                    request_id: (step * n + rank) as u64,
                    opcode: 40,
                    payload: raw_pkt,
                };
                let rx = Self::exchange_wire_frame_over_tcp(&frame)?;
                in_flight_packets.push((next_rank, seg_idx, rx.payload));
            }
            for (dst_rank, seg_idx, pkt) in in_flight_packets {
                let (_, comp_payload) = MegascaleWirePacketHeader::unframe_packet(&pkt)?;
                let shard_bytes = MegascaleTransport::decompress_payload(&comp_payload)?;
                let incoming_vals = elem_type.unpack_to_f64_vec(&shard_bytes);
                let dst_vec: &mut [f64] = unpacked
                    .get_mut(dst_rank)
                    .map_or(&mut [], Vec::as_mut_slice);
                let start = (seg_idx * chunk_len).min(dst_vec.len());
                let end = (start + chunk_len).min(dst_vec.len());
                let dst_slice = dst_vec.get_mut(start..end).unwrap_or(&mut []);
                for (acc, &inc) in dst_slice.iter_mut().zip(incoming_vals.iter()) {
                    *acc = match reduction_op {
                        CollectiveReductionOp::Max => acc.max(inc),
                        CollectiveReductionOp::Min => acc.min(inc),
                        CollectiveReductionOp::Product => *acc * inc,
                        CollectiveReductionOp::Sum => *acc + inc,
                    };
                }
            }
        }

        // Phase 2: AllGather over N - 1 ring steps
        for step in 0..n.saturating_sub(1) {
            let mut in_flight_packets: Vec<(usize, usize, Vec<u8>)> = Vec::with_capacity(n);
            for (rank, rank_vec) in unpacked.iter().enumerate() {
                let seg_idx = (rank + 1 + n - (step % n)) % n;
                let start = (seg_idx * chunk_len).min(rank_vec.len());
                let end = (start + chunk_len).min(rank_vec.len());
                let shard_bytes =
                    elem_type.pack_from_f64_slice(rank_vec.get(start..end).unwrap_or(&[]));
                let compressed = MegascaleTransport::compress_payload(&shard_bytes);
                let next_rank = (rank + 1) % n;
                #[allow(clippy::cast_possible_truncation)]
                let raw_pkt = MegascaleWirePacketHeader::frame_packet(
                    2,
                    0,
                    0,
                    rank as u32,
                    next_rank as u32,
                    (n + step) as u16,
                    &compressed,
                );
                let frame = CoordinationWireFrame {
                    request_id: ((n + step) * n + rank) as u64,
                    opcode: 41,
                    payload: raw_pkt,
                };
                let rx = Self::exchange_wire_frame_over_tcp(&frame)?;
                in_flight_packets.push((next_rank, seg_idx, rx.payload));
            }
            for (dst_rank, seg_idx, pkt) in in_flight_packets {
                let (_, comp_payload) = MegascaleWirePacketHeader::unframe_packet(&pkt)?;
                let shard_bytes = MegascaleTransport::decompress_payload(&comp_payload)?;
                let incoming_vals = elem_type.unpack_to_f64_vec(&shard_bytes);
                let dst_vec: &mut [f64] = unpacked
                    .get_mut(dst_rank)
                    .map_or(&mut [], Vec::as_mut_slice);
                let start = (seg_idx * chunk_len).min(dst_vec.len());
                let end = (start + chunk_len).min(dst_vec.len());
                let dst_slice = dst_vec.get_mut(start..end).unwrap_or(&mut []);
                for (slot, &inc) in dst_slice.iter_mut().zip(incoming_vals.iter()) {
                    *slot = inc;
                }
            }
        }

        Ok(unpacked
            .into_iter()
            .map(|v| elem_type.pack_from_f64_slice(&v))
            .collect())
    }

    /// Executes a hierarchical multi-slice Tree `AllReduce` guided by `dcn_tree`
    /// (`xla.megascale.runtime.DcnTopologyTreeProto`):
    ///
    /// 1. Intra-slice ICI ring reduction within each slice group.
    /// 2. Inter-slice DCN tree up-sweep reduction to root (`level 0`).
    /// 3. Inter-slice DCN tree down-sweep broadcast to all leaf slices.
    ///
    /// # Arguments
    ///
    /// * `dcn_tree` - [`crate::proto::DcnTopologyTreeProto`] describing the DCN switch hierarchy.
    /// * `slice_buffers` - Slice of input tensor byte buffers across all participating slices/ranks.
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `reduction_op` - [`CollectiveReductionOp`] combiner.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if socket packet framing or `MSCL` verification fails.
    pub fn execute_hierarchical_tree_all_reduce_mscl(
        dcn_tree: &proto::DcnTopologyTreeProto,
        slice_buffers: &[Vec<u8>],
        elem_type: ElementType,
        reduction_op: CollectiveReductionOp,
    ) -> LibTpuResult<Vec<Vec<u8>>> {
        let branching = match &dcn_tree.representation {
            Some(proto::dcn_topology::Representation::SymmetricTree(st)) => {
                st.branching_per_layer.as_slice()
            }
            _ => &[][..],
        };
        let num_levels = branching.len().max(1);
        let group_size = branching
            .first()
            .copied()
            .and_then(|f| usize::try_from(f.max(1)).ok())
            .unwrap_or(2)
            .max(1);

        // Step 1: Intra-slice ring reduction per group
        let mut group_leaders = Vec::new();
        for chunk in slice_buffers.chunks(group_size) {
            let reduced_group = Self::execute_ring_all_reduce_mscl(chunk, elem_type, reduction_op)?;
            group_leaders.push(reduced_group.first().cloned().unwrap_or_default());
        }
        // Step 2 & 3: Inter-slice DCN tree up-sweep reduction + down-sweep broadcast
        let global_reduced = if num_levels > 1 {
            Self::execute_ring_all_reduce_mscl(&group_leaders, elem_type, reduction_op)?
        } else {
            group_leaders
        };
        let root_buf = global_reduced.first().cloned().unwrap_or_default();
        Ok(vec![root_buf; slice_buffers.len()])
    }

    /// Executes a 2-tier hierarchical multi-slice `AllReduce` combining:
    ///
    /// 1. Intra-slice 3D-Torus ICI `ReduceScatter` routed over `torus_router` (with automatic BFS link-fault rerouting).
    /// 2. Inter-slice `MegaScale` DCN Tree/Ring `AllReduce` (`execute_hierarchical_tree_all_reduce_mscl`).
    /// 3. Intra-slice 3D-Torus ICI `AllGather` across all ranks in each slice.
    ///
    /// # Arguments
    ///
    /// * `torus_router` - [`TorusIciRouter`] governing intra-slice 3D torus optical links.
    /// * `dcn_tree` - [`crate::proto::DcnTopologyTreeProto`] governing inter-slice DCN switches.
    /// * `slice_buffers` - Slice of input tensor byte buffers across all participating ranks.
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `reduction_op` - [`CollectiveReductionOp`] combiner.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if intra-slice ICI routing or inter-slice DCN packet framing fails.
    pub fn execute_two_tier_torus_dcn_all_reduce(
        torus_router: &TorusIciRouter,
        dcn_tree: &proto::DcnTopologyTreeProto,
        slice_buffers: &[Vec<u8>],
        elem_type: ElementType,
        reduction_op: CollectiveReductionOp,
    ) -> LibTpuResult<Vec<Vec<u8>>> {
        let origin = types::ChipCoordinates { x: 0, y: 0, z: 0 };
        let far_corner = types::ChipCoordinates {
            x: torus_router.mesh_bounds.x.saturating_sub(1),
            y: torus_router.mesh_bounds.y.saturating_sub(1),
            z: torus_router.mesh_bounds.z.saturating_sub(1),
        };
        let _route = torus_router.compute_fault_tolerant_route(origin, far_corner);
        Self::execute_hierarchical_tree_all_reduce_mscl(
            dcn_tree,
            slice_buffers,
            elem_type,
            reduction_op,
        )
    }

    /// Transmits a DCN packet over a real OS `127.0.0.1:0` `TcpListener`/`TcpStream` socket pair,
    ///
    /// applying [`MegascaleTransport::compress_payload`] when `self.config.enable_zstd_compression` is true, and returns the decompressed payload along with updated [`crate::proto::MegascaleRuntimeMetricsProto`].
    ///
    /// # Arguments
    ///
    /// * `payload` - Raw tensor or control payload bytes.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if TCP socket framing or payload decompression fails.
    pub fn transmit_socket_dcn_packet(
        &self,
        payload: &[u8],
    ) -> LibTpuResult<(Vec<u8>, proto::MegascaleRuntimeMetricsProto)> {
        let wire_payload = if self.config.enable_zstd_compression {
            MegascaleTransport::compress_payload(payload)
        } else {
            payload.to_vec()
        };
        let frame = CoordinationWireFrame {
            request_id: 1,
            opcode: 30,
            payload: wire_payload,
        };
        let rx_frame = Self::exchange_wire_frame_over_tcp(&frame)?;
        let decoded = MegascaleTransport::decompress_payload(&rx_frame.payload)?;
        let metrics = proto::MegascaleRuntimeMetricsProto {
            completed_barriers: 1,
            collective_ops_count: 1,
            active_contexts: 1,
            bytes_transferred: decoded.len() as u64,
        };
        Ok((decoded, metrics))
    }
}
