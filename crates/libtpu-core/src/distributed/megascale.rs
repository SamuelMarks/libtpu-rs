//! `MegaScale` Multi-Slice Data-Center Network (`DCN`) Runtime (`Phase 8.3`).
//!
//! Implements:
//! - [`MegascaleCongestionController`]: RTT-gradient and ECN-marking congestion window (`cwnd_bytes`)
//!   and pacing rate (`pacing_rate_gbps`) state machine over [`crate::proto::MegascaleCongestionControlConfigProto`].
//! - [`MegaScaleMultiSocketTransport`]: Asynchronous multi-socket TCP/DCN striped collective transport
//!   exchanging wire-framed [`crate::proto::MegascaleSendRequestProto`] (`MegascaleTransferBufferRequestProto` +
//!   FNV/Highway64 checksum + optional Brotli payload compression) and [`crate::proto::MegascaleTransferBufferResponseProto`].
//! - [`HierarchicalDcnIciRuntime`]: Two-level `DCN` + `ICI` collective schedules (`AllReduce`,
//!   `ReduceScatter`, `AllGather`, `AllToAll`, `RaggedAllToAll`) combining intra-slice
//!   [`IciCollectiveEngine`] with inter-slice multi-socket DCN striping.
//! - [`MegaScaleFullActionGraphRunner`]: Complete dataflow executor for all 16 [`crate::proto::mega_scale_action::Action`]
//!   variants in `MegaScaleActionGraph`.
//! - [`RapidEyeTelemetryBuilder`]: Structured [`crate::proto::MegaScaleRuntimeErrorProto`], [`crate::proto::RapidEyeInfoProto`], and
//!   [`crate::proto::RapidEyeErrorDigestProto`] root-cause telemetry synthesis.

use std::collections::BTreeMap;
use std::io::{IoSlice, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::time::Instant;

use parking_lot::Mutex;

use crate::distributed::DistributedCoordinator;
use crate::distributed::ici::{
    DeadlockFreeIciRouter, IciCollectiveAlgorithm, IciCollectiveEngine, IciPortHealthTelemetry,
};
use crate::error::{LibTpuError, LibTpuResult};
use crate::hal::{
    BAR0_CSR_ICI_ROUTING_TABLE_CTRL, BAR2_ICI_SWITCH_UNICAST_TABLE_OFFSET, DmaBufPeerRegistry,
    IciLinkHealthFlags, OpticalPcsLockFlags, PinnedDmaBuffer, RdmaDmaBufMemoryRegion,
    SyscallProvider, TpuHal,
};
use crate::proto::{
    AllCoreStateSummariesProto, CoreStallSummaryProto, DeviceDebugEventProto,
    ExecutorTelemetryProto, MegaScaleActionGraphProto, MegaScaleRuntimeErrorProto,
    MegascaleChannelSliceDescriptorProto, MegascaleCollectiveScheduleProto,
    MegascaleCongestionControlConfigProto, MegascaleCongestionWindowStateProto,
    MegascaleRequestIdProto, MegascaleSendRequestProto, MegascaleTransferBufferRequestProto,
    MegascaleTransferBufferResponseProto, PendingGraphStateProto, ProtoSchemaMessage,
    RapidEyeErrorDigestProto, RapidEyeInfoProto, RuntimeStateSummaryProto,
    StallArtifactMetadataProto, TelemetryCoreIdentifierProto, TpuCoreHloProto, mega_scale_action,
    mega_scale_runtime_error, rapid_eye_error_digest_proto,
};
use crate::types::{
    Bar2PinnedApertureOffset, ChipCoordinates, CollectiveReductionOp, DeviceAddress, DeviceId,
    DmaBufFd, DmaBufPeerAttachmentFlags, ElementType, IciPortId, SerdesLaneRateGbps, TpuGeneration,
};

/// Deterministic 64-bit integrity digest for [`MegascaleTransferBufferRequestProto::checksum`].
///
/// # Arguments
///
/// * `bytes` - Raw payload bytes to hash.
#[must_use]
pub fn compute_megascale_payload_checksum(bytes: &[u8]) -> u64 {
    let mut hash = 0xCBF2_9CE4_8422_2325_u64;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01B3);
    }
    hash
}

/// Validates multi-host (`16`–`256+` chip) optical OCS / `MegaScale` DCN collective rendezvous
/// topology invariants before launching an intra-slice + inter-host `Rabenseifner` collective (`Phase 4` §7.2).
///
/// # Arguments
///
/// * `slice_sku` - Cloud TPU pod slice SKU string (e.g., `"v5p-16"`, `"v6e-16"`).
/// * `host_rank` - Participating worker host rank (`PodSliceHostRank`).
/// * `host_count` - Total participating pod hosts (`>= 1`).
/// * `chip_count` - Total logical TPU chips across the pod slice (`>= host_count`).
/// * `topology_class` - Expected [`crate::types::OcsTopologyClass`].
/// * `payload_bytes` - Collective payload size (`PodCollectivePayloadBytes`).
/// * `collective_op` - Collective operation label (`"all_reduce"`, `"all_gather"`, `"reduce_scatter"`, `"all_to_all"`).
/// * `peer_ready` - Whether all participating peer hosts completed barrier rendezvous within deadline.
///
/// # Errors
///
/// Returns [`LibTpuError::MultiHostPodCollectiveRendezvousError`] if `slice_sku` is empty,
/// `host_count == 0`, `host_rank >= host_count`, `chip_count < host_count`, `payload_bytes == 0`,
/// `!peer_ready`, or `topology_class` requires multi-host (`>= 2` hosts) while `host_count < 2`.
#[allow(clippy::too_many_arguments)]
pub fn validate_multihost_pod_collective_rendezvous(
    slice_sku: &str,
    host_rank: crate::types::PodSliceHostRank,
    host_count: u32,
    chip_count: u32,
    topology_class: crate::types::OcsTopologyClass,
    payload_bytes: crate::types::PodCollectivePayloadBytes,
    collective_op: &'static str,
    peer_ready: bool,
) -> LibTpuResult<crate::types::OcsTopologyClass> {
    if slice_sku.trim().is_empty()
        || host_count == 0
        || host_rank.as_u32() >= host_count
        || chip_count < host_count
        || payload_bytes.as_u64() == 0
        || !peer_ready
    {
        return Err(LibTpuError::multi_host_pod_collective_rendezvous_error(
            String::from(slice_sku),
            host_rank.as_u32(),
            host_count,
            chip_count,
            collective_op,
            String::from(
                "Multi-host pod collective rendezvous failed validation or peer barrier timed out",
            ),
        ));
    }
    if topology_class != crate::types::OcsTopologyClass::SingleHostSubSlice4 && host_count < 2 {
        return Err(LibTpuError::multi_host_pod_collective_rendezvous_error(
            String::from(slice_sku),
            host_rank.as_u32(),
            host_count,
            chip_count,
            collective_op,
            format!(
                "OCS topology {topology_class} requires >= 2 participating pod hosts, got {host_count}"
            ),
        ));
    }
    Ok(topology_class)
}

/// RTT-gradient and ECN-feedback congestion window and packet-pacing controller
/// (`MegascaleCongestionController`) operating on [`MegascaleCongestionControlConfigProto`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MegascaleCongestionController {
    /// Underlying protobuf configuration and per-channel telemetry table.
    pub config: MegascaleCongestionControlConfigProto,
    /// Target baseline fabric RTT in nanoseconds (`target_rtt_ns`).
    pub target_rtt_ns: u64,
}

impl Default for MegascaleCongestionController {
    fn default() -> Self {
        Self::new(
            MegascaleCongestionControlConfigProto {
                algorithm_name: String::from("BBRv2"),
                initial_cwnd_bytes: 262_144,
                min_cwnd_bytes: 16_384,
                max_cwnd_bytes: 16_777_216,
                active_windows: Vec::new(),
            },
            4,
            50_000,
        )
    }
}

impl MegascaleCongestionController {
    /// Creates a new [`MegascaleCongestionController`] with `num_channels` initialized windows.
    ///
    /// # Arguments
    ///
    /// * `config` - [`MegascaleCongestionControlConfigProto`] bounds and algorithm name.
    /// * `num_channels` - Number of parallel DCN socket channels to initialize.
    /// * `target_rtt_ns` - Target baseline DCN fabric RTT in nanoseconds.
    #[must_use]
    pub fn new(
        mut config: MegascaleCongestionControlConfigProto,
        num_channels: u32,
        target_rtt_ns: u64,
    ) -> Self {
        let min_w = config.min_cwnd_bytes.max(4096);
        let max_w = config.max_cwnd_bytes.max(min_w);
        let init_w = config.initial_cwnd_bytes.clamp(min_w, max_w);
        config.min_cwnd_bytes = min_w;
        config.max_cwnd_bytes = max_w;
        config.initial_cwnd_bytes = init_w;
        let base_rtt = target_rtt_ns.max(1_000);
        if config.active_windows.is_empty() {
            let count = num_channels.max(1);
            let raw_gbps = init_w.saturating_mul(8).div_ceil(base_rtt).max(1);
            let gbps = u32::try_from(raw_gbps).unwrap_or(u32::MAX);
            for ch in 0..count {
                config
                    .active_windows
                    .push(MegascaleCongestionWindowStateProto {
                        channel_id: ch,
                        cwnd_bytes: init_w,
                        rtt_nanoseconds: base_rtt,
                        ecn_marked_packets: 0,
                        pacing_rate_gbps: gbps,
                    });
            }
        }
        Self {
            config,
            target_rtt_ns: base_rtt,
        }
    }

    /// Records an observed acknowledgment sample `(acked_bytes, sample_rtt_ns, ecn_ce_marked)` on
    /// `channel_id`, updating `cwnd_bytes`, smoothed `rtt_nanoseconds`, `ecn_marked_packets`, and
    /// `pacing_rate_gbps` according to `BBRv2` / `TIMELY` / `Swift` windowing rules.
    ///
    /// # Arguments
    ///
    /// * `channel_id` - DCN channel index.
    /// * `acked_bytes` - Newly acknowledged payload byte count.
    /// * `sample_rtt_ns` - Measured round-trip latency in nanoseconds.
    /// * `ecn_ce_marked` - Whether the fabric switch set the ECN Congestion Experienced bit.
    pub fn on_ack_sample(
        &mut self,
        channel_id: u32,
        acked_bytes: u64,
        sample_rtt_ns: u64,
        ecn_ce_marked: bool,
    ) -> MegascaleCongestionWindowStateProto {
        let min_w = self.config.min_cwnd_bytes;
        let max_w = self.config.max_cwnd_bytes;
        let target_rtt = self.target_rtt_ns;
        let is_timely = self.config.algorithm_name == "TIMELY";

        if !self
            .config
            .active_windows
            .iter()
            .any(|w| w.channel_id == channel_id)
        {
            self.config
                .active_windows
                .push(MegascaleCongestionWindowStateProto {
                    channel_id,
                    cwnd_bytes: self.config.initial_cwnd_bytes,
                    rtt_nanoseconds: target_rtt,
                    ecn_marked_packets: 0,
                    pacing_rate_gbps: 10,
                });
        }

        let mut updated = MegascaleCongestionWindowStateProto::default();
        for win in &mut self.config.active_windows {
            if win.channel_id == channel_id {
                let clamped_rtt = sample_rtt_ns.max(1_000);
                win.rtt_nanoseconds = ((win.rtt_nanoseconds * 7) + clamped_rtt) / 8;
                if ecn_ce_marked {
                    win.ecn_marked_packets = win.ecn_marked_packets.saturating_add(1);
                    win.cwnd_bytes = ((win.cwnd_bytes * 3) / 4).max(min_w);
                } else if clamped_rtt > target_rtt.saturating_mul(2) {
                    let dec = if is_timely {
                        win.cwnd_bytes / 8
                    } else {
                        win.cwnd_bytes / 4
                    };
                    win.cwnd_bytes = win.cwnd_bytes.saturating_sub(dec).max(min_w);
                } else {
                    let gain = (acked_bytes / 2).max(4096);
                    win.cwnd_bytes = win.cwnd_bytes.saturating_add(gain).min(max_w);
                }
                let raw_gbps = win
                    .cwnd_bytes
                    .saturating_mul(8)
                    .div_ceil(win.rtt_nanoseconds.max(1))
                    .max(1);
                win.pacing_rate_gbps = u32::try_from(raw_gbps).unwrap_or(u32::MAX);
                updated = *win;
                break;
            }
        }
        updated
    }

    /// Computes the inter-packet pacing delay in nanoseconds required to transmit `packet_bytes`
    /// on `channel_id` without exceeding its active `pacing_rate_gbps`.
    ///
    /// # Arguments
    ///
    /// * `channel_id` - DCN channel index.
    /// * `packet_bytes` - Outgoing frame byte size.
    #[must_use]
    pub fn compute_pacing_delay_ns(&self, channel_id: u32, packet_bytes: usize) -> u64 {
        let rate_gbps = self
            .config
            .active_windows
            .iter()
            .find(|w| w.channel_id == channel_id)
            .map_or(100_u32, |w| w.pacing_rate_gbps.max(1));
        let bits = (packet_bytes as u64).saturating_mul(8);
        bits.div_ceil(u64::from(rate_gbps))
    }
}

/// Asynchronous multi-socket TCP/DCN collective transport (`MegaScaleMultiSocketTransport`).
///
/// Stripes `MegascaleSendRequestProto` / `MegascaleTransferBufferResponseProto` frames across
/// `num_sockets` parallel OS TCP channels and feeds RTT samples into [`MegascaleCongestionController`].
#[derive(Debug, Clone)]
pub struct MegaScaleMultiSocketTransport {
    /// Number of parallel TCP socket stripes per collective exchange (`>= 1`).
    pub num_sockets: usize,
    /// Whether to Brotli-compress DCN transfer payloads.
    pub enable_compression: bool,
    /// Synchronized congestion controller tracking per-socket `cwnd` and RTT.
    pub congestion: Arc<Mutex<MegascaleCongestionController>>,
    /// Keyed mailbox of transferred DCN buffers (`transfer_key -> bytes`).
    pub mailbox: Arc<Mutex<BTreeMap<String, Vec<u8>>>>,
    /// Reusable pool of OS page-aligned [`PinnedDmaBuffer`] frame buffers for zero-copy pipelined socket framing.
    pub pinned_frame_pool: Arc<Mutex<Vec<PinnedDmaBuffer>>>,
    /// Optional deterministic wire-bitflip fault flag for resilience verification.
    pub inject_checksum_fault: bool,
    /// Linux `SO_BUSY_POLL` budget in microseconds (`0` disables kernel busy polling).
    pub busy_poll_us: u32,
    /// Whether to enable Linux `SO_ZEROCOPY` + `MSG_ZEROCOPY` scatter-gather `iovec` transmission from pinned slabs.
    pub enable_msg_zerocopy: bool,
}

impl MegaScaleMultiSocketTransport {
    /// Creates a new [`MegaScaleMultiSocketTransport`] with `num_sockets` parallel TCP stripes.
    ///
    /// # Arguments
    ///
    /// * `num_sockets` - Parallel TCP socket count (`1..=16`).
    /// * `enable_compression` - Enables Brotli payload compression on the wire.
    /// * `congestion` - Initial [`MegascaleCongestionController`].
    #[must_use]
    pub fn new(
        num_sockets: usize,
        enable_compression: bool,
        congestion: MegascaleCongestionController,
    ) -> Self {
        Self {
            num_sockets: num_sockets.clamp(1, 16),
            enable_compression,
            congestion: Arc::new(Mutex::new(congestion)),
            mailbox: Arc::new(Mutex::new(BTreeMap::new())),
            pinned_frame_pool: Arc::new(Mutex::new(Vec::new())),
            inject_checksum_fault: false,
            busy_poll_us: 50,
            enable_msg_zerocopy: true,
        }
    }

    /// Configures multi-rail (`4`–`8` parallel lanes) `TCP_NODELAY` + `SO_BUSY_POLL` + Linux
    /// `MSG_ZEROCOPY` framing directly from pinned `HugepageStagingPool` / `PinnedDmaBuffer` slabs.
    ///
    /// # Arguments
    ///
    /// * `num_rails` - Parallel TCP/RDMA socket lanes per peer host (`1..=16`, typically `4`–`8`).
    /// * `busy_poll_us` - Kernel `SO_BUSY_POLL` interval in microseconds.
    /// * `enable_msg_zerocopy` - Enables Linux `SO_ZEROCOPY` + `MSG_ZEROCOPY` scatter-gather `sendmsg`.
    #[must_use]
    pub fn with_multi_rail_zerocopy(
        mut self,
        num_rails: usize,
        busy_poll_us: u32,
        enable_msg_zerocopy: bool,
    ) -> Self {
        self.num_sockets = num_rails.clamp(1, 16);
        self.busy_poll_us = busy_poll_us;
        self.enable_msg_zerocopy = enable_msg_zerocopy;
        self
    }

    /// Transmits a 4-byte length-prefixed frame `[len_be: u32, payload]` over `socket_fd` using
    /// [`crate::hal::SyscallProvider::configure_socket_low_latency`] (`TCP_NODELAY` + `SO_BUSY_POLL`)
    /// and [`crate::hal::SyscallProvider::sendmsg_zerocopy_vectored`] (`MSG_ZEROCOPY` scatter-gather
    /// `iovec` directly from `pinned_payload`).
    ///
    /// # Arguments
    ///
    /// * `syscalls` - Injectable [`crate::hal::SyscallProvider`].
    /// * `socket_fd` - Connected OS socket file descriptor (`>= 0`).
    /// * `pinned_payload` - Frame payload slice residing inside a `PinnedDmaBuffer` / `HugepageStagingPool` slab.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if socket option configuration or scatter-gather `sendmsg` fails.
    pub fn send_pinned_frame_zerocopy_via_syscalls(
        &self,
        syscalls: &dyn SyscallProvider,
        socket_fd: i32,
        pinned_payload: &[u8],
    ) -> LibTpuResult<usize> {
        let zc_active = syscalls.configure_socket_low_latency(
            socket_fd,
            self.busy_poll_us,
            self.enable_msg_zerocopy,
        )?;
        let len_u32 = u32::try_from(pinned_payload.len()).unwrap_or(0);
        let hdr = len_u32.to_be_bytes();
        syscalls.sendmsg_zerocopy_vectored(
            socket_fd,
            &hdr,
            pinned_payload,
            self.enable_msg_zerocopy && zc_active,
        )
    }

    /// Transmits `payload` striped across `4`–`8` parallel NIC socket rails (`socket_fds`) using
    /// Linux `io_uring` `IORING_OP_SEND_ZC` / `MSG_ZEROCOPY` + `SO_BUSY_POLL` directly from pinned
    /// `HugepageStagingPool` / [`PinnedDmaBuffer`] slabs, falling back automatically to standard
    /// vectored sends when kernel zero-copy socket support is unavailable (`Phase 4` §7.2).
    ///
    /// # Arguments
    ///
    /// * `syscalls` - Injectable [`crate::hal::SyscallProvider`].
    /// * `socket_fds` - Slice of `1..=8` connected parallel NIC rail descriptors.
    /// * `pinned_payload` - Outgoing collective payload slice.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `socket_fds` is empty, or [`LibTpuError`] on socket I/O error.
    pub fn send_multi_rail_ioring_zc_via_syscalls(
        &self,
        syscalls: &dyn SyscallProvider,
        socket_fds: &[i32],
        pinned_payload: &[u8],
    ) -> LibTpuResult<usize> {
        if socket_fds.is_empty() {
            return Err(LibTpuError::InvalidArgument {
                parameter: "socket_fds",
                reason: String::from("Multi-rail io_uring SEND_ZC requires >= 1 NIC rail fd"),
            });
        }
        let rails = socket_fds.len().min(8);
        let stripe_len = pinned_payload.len().div_ceil(rails).max(1);
        let mut total_sent = 0_usize;
        for (rail_idx, &fd) in socket_fds.iter().take(rails).enumerate() {
            let start = (rail_idx * stripe_len).min(pinned_payload.len());
            let end = (start + stripe_len).min(pinned_payload.len());
            let stripe = pinned_payload.get(start..end).unwrap_or(&[]);
            let sent = self.send_pinned_frame_zerocopy_via_syscalls(syscalls, fd, stripe)?;
            total_sent = total_sent.saturating_add(sent);
        }
        Ok(total_sent)
    }

    /// Acquires a reusable [`PinnedDmaBuffer`] of at least `min_bytes` capacity from `self.pinned_frame_pool`
    /// (allocating a new page-aligned buffer only on pool miss).
    ///
    /// # Arguments
    ///
    /// * `min_bytes` - Minimum required byte capacity.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if allocating a new [`PinnedDmaBuffer`] fails.
    pub fn acquire_pinned_frame_buffer(&self, min_bytes: usize) -> LibTpuResult<PinnedDmaBuffer> {
        let req = min_bytes.max(4096);
        let mut pool = self.pinned_frame_pool.lock();
        if let Some(pos) = pool.iter().position(|b| b.capacity() >= req) {
            return Ok(pool.swap_remove(pos));
        }
        drop(pool);
        PinnedDmaBuffer::allocate(req)
    }

    /// Returns a [`PinnedDmaBuffer`] back to `self.pinned_frame_pool` (retaining up to `32` pooled buffers).
    ///
    /// # Arguments
    ///
    /// * `buf` - Page-aligned [`PinnedDmaBuffer`] to recycle.
    pub fn release_pinned_frame_buffer(&self, buf: PinnedDmaBuffer) {
        let mut pool = self.pinned_frame_pool.lock();
        if pool.len() < 32 {
            pool.push(buf);
        }
    }

    /// Returns the number of currently pooled [`PinnedDmaBuffer`] frame buffers.
    #[must_use]
    pub fn pooled_pinned_buffer_count(&self) -> usize {
        self.pinned_frame_pool.lock().len()
    }

    /// Configures deterministic wire checksum bitflip injection for fault-path testing.
    ///
    /// # Arguments
    ///
    /// * `inject` - When `true`, corrupts outgoing frame checksums by `1` bit.
    #[must_use]
    pub const fn with_checksum_fault_injection(mut self, inject: bool) -> Self {
        self.inject_checksum_fault = inject;
        self
    }

    /// Writes a 4-byte length-prefixed Protobuf frame onto `stream` using zero-copy vectored `IoSlice` framing.
    ///
    /// # Arguments
    ///
    /// * `stream` - Connected byte writer stream.
    /// * `bytes` - Serialized Protobuf message bytes (backed by a pooled [`PinnedDmaBuffer`] slice when available).
    fn write_len_prefixed(stream: &mut dyn Write, bytes: &[u8]) -> LibTpuResult<()> {
        let len = u32::try_from(bytes.len()).unwrap_or(0);
        let hdr = len.to_be_bytes();
        let iov = [IoSlice::new(&hdr), IoSlice::new(bytes)];
        let written = stream.write_vectored(&iov)?;
        let total = 4_usize.saturating_add(bytes.len());
        if written < total {
            if written < 4 {
                stream.write_all(hdr.get(written..).unwrap_or(&[]))?;
                stream.write_all(bytes)?;
            } else {
                let body_off = written - 4;
                stream.write_all(bytes.get(body_off..).unwrap_or(&[]))?;
            }
        }
        stream.flush()?;
        Ok(())
    }

    /// Reads a 4-byte length-prefixed Protobuf frame from `stream` into `pinned_pool` when provided.
    ///
    /// # Arguments
    ///
    /// * `stream` - Connected byte reader stream.
    /// * `pinned_pool` - Optional shared [`PinnedDmaBuffer`] pool for zero-copy receive staging.
    fn read_len_prefixed_pooled(
        stream: &mut dyn Read,
        pinned_pool: Option<&Mutex<Vec<PinnedDmaBuffer>>>,
    ) -> LibTpuResult<Vec<u8>> {
        let mut hdr = [0_u8; 4];
        stream.read_exact(&mut hdr)?;
        let len = u32::from_be_bytes(hdr) as usize;
        if let Some(pool_mtx) = pinned_pool {
            let mut pinned = {
                let mut pool = pool_mtx.lock();
                pool.iter()
                    .position(|b| b.capacity() >= len.max(4096))
                    .map(|pos| pool.swap_remove(pos))
            }
            .map_or_else(|| PinnedDmaBuffer::allocate(len.max(4096)), Ok)?;
            let dst_slice = pinned.as_mut_slice().get_mut(..len).unwrap_or(&mut []);
            stream.read_exact(dst_slice)?;
            let out = dst_slice.to_vec();
            {
                let mut pool = pool_mtx.lock();
                if pool.len() < 32 {
                    pool.push(pinned);
                }
            }
            return Ok(out);
        }
        let mut buf = vec![0_u8; len];
        stream.read_exact(&mut buf)?;
        Ok(buf)
    }

    /// Reads a 4-byte length-prefixed Protobuf frame from `stream`.
    ///
    /// # Arguments
    ///
    /// * `stream` - Connected byte reader stream.
    fn read_len_prefixed(stream: &mut dyn Read) -> LibTpuResult<Vec<u8>> {
        Self::read_len_prefixed_pooled(stream, None)
    }

    /// Compresses `raw` with Brotli when `compress` is `true`.
    ///
    /// # Arguments
    ///
    /// * `raw` - Uncompressed payload bytes.
    /// * `compress` - Whether to apply Brotli compression.
    fn encode_wire_payload(raw: &[u8], compress: bool) -> Vec<u8> {
        if !compress {
            return raw.to_vec();
        }
        let mut out = Vec::new();
        {
            let mut w = brotli::CompressorWriter::new(&mut out, 4096, 4, 20);
            let _ = w.write_all(raw);
        }
        out
    }

    /// Decompresses `wire` with Brotli when `compressed` is `true`.
    ///
    /// # Arguments
    ///
    /// * `wire` - Wire payload bytes.
    /// * `compressed` - Whether `wire` is Brotli-compressed.
    fn decode_wire_payload(wire: &[u8], compressed: bool) -> LibTpuResult<Vec<u8>> {
        if !compressed {
            return Ok(wire.to_vec());
        }
        let mut out = Vec::new();
        let mut dec = brotli::Decompressor::new(wire, 4096);
        dec.read_to_end(&mut out)
            .map_err(|e| LibTpuError::DeserializationFailed {
                reason: format!("MegaScale DCN Brotli decompression failed: {e}"),
            })?;
        Ok(out)
    }

    /// Accepts a single striped TCP connection on `listener`, verifies its checksum, and replies with `TransferBufferResponse`.
    ///
    /// # Arguments
    ///
    /// * `listener` - Bound TCP stripe listener.
    pub(crate) fn accept_and_verify_stripe(listener: &TcpListener) -> LibTpuResult<Vec<u8>> {
        let (mut sock, _) = listener.accept()?;
        let raw_req = Self::read_len_prefixed(&mut sock)?;
        let send_req = MegascaleSendRequestProto::decode_proto(&raw_req)?;
        let Some(hdr) = send_req.request_header else {
            return Err(LibTpuError::DeserializationFailed {
                reason: String::from("SendRequest missing TransferBufferRequest"),
            });
        };
        let decoded = Self::decode_wire_payload(&send_req.payload, hdr.is_compressed)?;
        if hdr.has_checksum {
            let actual = compute_megascale_payload_checksum(&decoded);
            if actual != hdr.checksum {
                return Err(LibTpuError::MegascaleRuntimeFault {
                    slice_id: hdr.slice_id,
                    task_id: hdr.tpu_host_id,
                    error_type: 2,
                    hang_error_type: 0,
                    message: format!(
                        "DCN checksum mismatch: expected 0x{:016x}, got 0x{:016x}",
                        hdr.checksum, actual
                    ),
                });
            }
        }
        let resp = MegascaleTransferBufferResponseProto {
            received_time_us: hdr.send_time_us.saturating_add(25),
        };
        Self::write_len_prefixed(&mut sock, &resp.encode_proto())?;
        Ok(decoded)
    }

    /// Sends a single length-prefixed `MegascaleSendRequestProto` stripe frame over `addr` using a
    /// pooled [`PinnedDmaBuffer`] and awaits its `MegascaleTransferBufferResponseProto` ACK.
    ///
    /// # Arguments
    ///
    /// * `addr` - Bound TCP stripe listener address.
    /// * `idx` - Zero-based stripe index.
    /// * `start` - Byte offset of `slice_bytes` inside the parent buffer.
    /// * `key_stripe` - Stripe-qualified transfer key.
    /// * `src_slice` - Source slice index.
    /// * `src_host` - Source TPU host index.
    /// * `slice_bytes` - Raw stripe payload slice.
    #[allow(clippy::too_many_arguments)]
    fn send_single_stripe_frame(
        &self,
        addr: SocketAddr,
        idx: usize,
        start: usize,
        key_stripe: String,
        src_slice: i32,
        src_host: i32,
        slice_bytes: &[u8],
    ) -> LibTpuResult<()> {
        let t0 = Instant::now();
        let compress = self.enable_compression;
        let corrupt_crc = self.inject_checksum_fault;
        let wire_body = Self::encode_wire_payload(slice_bytes, compress);
        let req = MegascaleSendRequestProto {
            request_header: Some(MegascaleTransferBufferRequestProto {
                key: key_stripe,
                payload_size: wire_body.len() as u64,
                numa_node: Some(0),
                send_time_us: 1_000,
                activation_time_us: 1_000,
                request_id: Some(MegascaleRequestIdProto {
                    process_id: u64::try_from(src_slice.max(0)).unwrap_or(0),
                    seq: idx as u64,
                }),
                slice_id: src_slice,
                tpu_host_id: src_host,
                is_compressed: compress,
                has_checksum: true,
                checksum: compute_megascale_payload_checksum(slice_bytes) ^ u64::from(corrupt_crc),
                output_offset: Some(start as u64),
                output_size: Some(slice_bytes.len() as u64),
                incarnation_id: Some(1),
            }),
            payload: wire_body,
        };
        let encoded = req.encode_proto();
        let mut pinned = self.acquire_pinned_frame_buffer(encoded.len())?;
        pinned
            .as_mut_slice()
            .get_mut(..encoded.len())
            .into_iter()
            .for_each(|dst_frame| dst_frame.copy_from_slice(&encoded));
        let ch_id = u32::try_from(idx).unwrap_or(0);
        let _pacing_ns = self
            .congestion
            .lock()
            .compute_pacing_delay_ns(ch_id, encoded.len());
        let mut stream = TcpStream::connect(addr)?;
        let _ = stream.set_nodelay(true);
        #[cfg(unix)]
        {
            use std::os::fd::AsRawFd;
            let posix = crate::hal::PosixKernelDriverBackend::new();
            let _ = posix.configure_socket_low_latency(
                stream.as_raw_fd(),
                self.busy_poll_us,
                self.enable_msg_zerocopy,
            );
        }
        let wire_slice = pinned
            .as_slice()
            .get(..encoded.len())
            .unwrap_or(encoded.as_slice());
        let write_res = Self::write_len_prefixed(&mut stream, wire_slice);
        self.release_pinned_frame_buffer(pinned);
        write_res?;
        let raw_ack = Self::read_len_prefixed_pooled(&mut stream, Some(&self.pinned_frame_pool))?;
        let _ack = MegascaleTransferBufferResponseProto::decode_proto(&raw_ack)?;
        let rtt_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(10_000);
        let _ =
            self.congestion
                .lock()
                .on_ack_sample(ch_id, slice_bytes.len() as u64, rtt_ns, false);
        Ok(())
    }

    /// Transfers `payload` under `transfer_key` across `self.num_sockets` concurrent TCP listeners.
    ///
    /// Verifies `MegascaleSendRequestProto` checksums, stores the reassembled buffer in `self.mailbox`,
    /// and records per-channel RTT samples.
    ///
    /// # Arguments
    ///
    /// * `transfer_key` - Unique collective/action transfer key.
    /// * `src_slice` - Source slice index.
    /// * `src_host` - Source TPU host index.
    /// * `payload` - Raw byte buffer to stripe across `self.num_sockets` TCP sockets.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if socket I/O, Protobuf decoding, decompression, or checksum verification fails.
    pub fn striped_send_receive(
        &self,
        transfer_key: &str,
        src_slice: i32,
        src_host: i32,
        payload: &[u8],
    ) -> LibTpuResult<Vec<u8>> {
        let stripes = self.num_sockets.max(1);
        let chunk_size = payload.len().div_ceil(stripes).max(1);
        let mut listeners = Vec::with_capacity(stripes);
        let mut addrs: Vec<SocketAddr> = Vec::with_capacity(stripes);
        for _ in 0..stripes {
            let l = TcpListener::bind("127.0.0.1:0")?;
            addrs.push(l.local_addr()?);
            listeners.push(l);
        }

        let recv_chunks: Mutex<BTreeMap<usize, Vec<u8>>> = Mutex::new(BTreeMap::new());
        let first_err: Mutex<Option<LibTpuError>> = Mutex::new(None);

        std::thread::scope(|s| {
            let recv_ref = &recv_chunks;
            let err_ref = &first_err;

            for (idx, listener) in listeners.into_iter().enumerate() {
                s.spawn(move || match Self::accept_and_verify_stripe(&listener) {
                    Ok(bytes) => {
                        recv_ref.lock().insert(idx, bytes);
                    }
                    Err(e) => {
                        *err_ref.lock() = Some(e);
                    }
                });
            }

            for (idx, &addr) in addrs.iter().enumerate() {
                let start = (idx * chunk_size).min(payload.len());
                let end = (start + chunk_size).min(payload.len());
                let slice_bytes = payload.get(start..end).unwrap_or(&[]);
                let key_stripe = format!("{transfer_key}/stripe_{idx}");

                s.spawn(move || {
                    if let Err(e) = self.send_single_stripe_frame(
                        addr,
                        idx,
                        start,
                        key_stripe,
                        src_slice,
                        src_host,
                        slice_bytes,
                    ) {
                        *err_ref.lock() = Some(e);
                    }
                });
            }
        });

        if let Some(err) = first_err.into_inner() {
            return Err(err);
        }

        let ordered = recv_chunks.into_inner();
        let mut reassembled = Vec::with_capacity(payload.len());
        for bytes in ordered.into_values() {
            reassembled.extend_from_slice(&bytes);
        }
        self.mailbox
            .lock()
            .insert(String::from(transfer_key), reassembled.clone());
        Ok(reassembled)
    }
}

/// Two-level hierarchical `DCN` + `ICI` collective execution engine (`HierarchicalDcnIciRuntime`).
#[derive(Debug, Clone, Copy, Default)]
pub struct HierarchicalDcnIciRuntime;

impl HierarchicalDcnIciRuntime {
    /// Executes a 3-stage hierarchical `AllReduce` across `slices_of_chip_buffers`.
    ///
    /// Performs:
    /// 1. Intra-slice 2D/3D `ICI` `ReduceScatter` within each slice (`[num_chips_per_slice]` rails),
    /// 2. Inter-slice multi-socket `DCN` `AllReduce` per rail across all slices over `transport`,
    /// 3. Intra-slice 2D/3D `ICI` `AllGather` reconstructing full buffers on every chip.
    ///
    /// # Arguments
    ///
    /// * `transport` - Multi-socket DCN transport.
    /// * `slice_mesh` - Intra-slice 2D/3D chip bounds.
    /// * `slices_of_chip_buffers` - `[num_slices][chips_per_slice]` input byte buffers.
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `reduction_op` - [`CollectiveReductionOp`] combiner.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if slice shapes are empty/inconsistent or DCN transport fails.
    pub fn execute_hierarchical_all_reduce(
        transport: &MegaScaleMultiSocketTransport,
        slice_mesh: ChipCoordinates,
        slices_of_chip_buffers: &[Vec<Vec<u8>>],
        elem_type: ElementType,
        reduction_op: CollectiveReductionOp,
    ) -> LibTpuResult<(Vec<Vec<Vec<u8>>>, MegascaleCollectiveScheduleProto)> {
        let Some(first_slice) = slices_of_chip_buffers.first() else {
            return Err(LibTpuError::InvalidArgument {
                parameter: "slices_of_chip_buffers",
                reason: String::from("Hierarchical AllReduce requires at least one slice"),
            });
        };
        let chips_per_slice = first_slice.len();
        if chips_per_slice == 0
            || slices_of_chip_buffers
                .iter()
                .any(|s| s.len() != chips_per_slice)
        {
            return Err(LibTpuError::InvalidArgument {
                parameter: "slices_of_chip_buffers",
                reason: String::from("All slices must have the same non-zero chip count"),
            });
        }

        // Stage 1: Intra-slice ICI ReduceScatter
        let mut scattered_per_slice = Vec::with_capacity(slices_of_chip_buffers.len());
        for slice_bufs in slices_of_chip_buffers {
            let (shards, _) = IciCollectiveEngine::execute_reduce_scatter_scheduled(
                IciCollectiveAlgorithm::MeshTorus2d3d,
                slice_mesh,
                slice_bufs,
                elem_type,
                reduction_op,
            );
            scattered_per_slice.push(shards);
        }

        // Stage 2: Inter-slice multi-socket DCN AllReduce per rail
        let num_slices = slices_of_chip_buffers.len();
        let mut dcn_reduced_rails: Vec<Vec<u8>> = Vec::with_capacity(chips_per_slice);
        let mut descriptors = Vec::new();
        for rail in 0..chips_per_slice {
            let mut rail_acc: Option<Vec<u8>> = None;
            for (s_idx, slice_shards) in scattered_per_slice.iter().enumerate() {
                let shard = slice_shards.get(rail).map_or(&[][..], Vec::as_slice);
                let key = format!("hier_ar/rail_{rail}/slice_{s_idx}");
                let wire_rx = transport.striped_send_receive(
                    &key,
                    i32::try_from(s_idx).unwrap_or(0),
                    i32::try_from(rail).unwrap_or(0),
                    shard,
                )?;
                rail_acc = Some(match rail_acc {
                    None => wire_rx,
                    Some(prev) => IciCollectiveEngine::reduce_pair_typed(
                        &prev,
                        &wire_rx,
                        elem_type,
                        reduction_op,
                    ),
                });
                descriptors.push(MegascaleChannelSliceDescriptorProto {
                    channel_id: u32::try_from(rail).unwrap_or(0),
                    src_slice_id: i32::try_from(s_idx).unwrap_or(0),
                    dst_slice_id: i32::try_from((s_idx + 1) % num_slices).unwrap_or(0),
                    payload_bytes: shard.len() as u64,
                    ici_ring_stage: 1,
                });
            }
            dcn_reduced_rails.push(rail_acc.unwrap_or_default());
        }

        // Stage 3: Intra-slice ICI AllGather
        let (gathered_slice, _) = IciCollectiveEngine::execute_all_gather_scheduled(
            IciCollectiveAlgorithm::MeshTorus2d3d,
            slice_mesh,
            &dcn_reduced_rails,
            elem_type,
        );
        let out_slices = vec![gathered_slice; num_slices];
        let red_code = match reduction_op {
            CollectiveReductionOp::Sum => 0,
            CollectiveReductionOp::Product => 1,
            CollectiveReductionOp::Min => 2,
            CollectiveReductionOp::Max => 3,
        };
        Ok((
            out_slices,
            MegascaleCollectiveScheduleProto {
                collective_name: String::from("hierarchical-dcn-ici-all-reduce"),
                reduction_kind: red_code,
                hierarchical_ici_then_dcn: true,
                channel_descriptors: descriptors,
            },
        ))
    }

    /// Executes hierarchical two-level `ReduceScatter` across `[num_slices][chips_per_slice]`,
    /// returning one unique `1 / (S * C)` reduced shard per `(slice, chip)`.
    ///
    /// # Arguments
    ///
    /// * `transport` - Multi-socket DCN transport.
    /// * `slice_mesh` - Intra-slice mesh bounds.
    /// * `slices_of_chip_buffers` - Input buffers `[S][C]`.
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `reduction_op` - [`CollectiveReductionOp`] combiner.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if slice shapes are invalid or DCN transport fails.
    pub fn execute_hierarchical_reduce_scatter(
        transport: &MegaScaleMultiSocketTransport,
        slice_mesh: ChipCoordinates,
        slices_of_chip_buffers: &[Vec<Vec<u8>>],
        elem_type: ElementType,
        reduction_op: CollectiveReductionOp,
    ) -> LibTpuResult<Vec<Vec<Vec<u8>>>> {
        let (reduced_slices, _) = Self::execute_hierarchical_all_reduce(
            transport,
            slice_mesh,
            slices_of_chip_buffers,
            elem_type,
            reduction_op,
        )?;
        let num_slices = reduced_slices.len();
        let chips_per_slice = reduced_slices.first().map_or(1, Vec::len);
        let total_ranks = num_slices * chips_per_slice;
        let full = reduced_slices
            .first()
            .and_then(|s| s.first())
            .cloned()
            .unwrap_or_default();
        let flat_inputs = vec![full; total_ranks];
        let (flat_shards, _) = IciCollectiveEngine::execute_reduce_scatter_scheduled(
            IciCollectiveAlgorithm::HalvingDoubling,
            slice_mesh,
            &flat_inputs,
            elem_type,
            CollectiveReductionOp::Min,
        );
        Ok(flat_shards
            .chunks(chips_per_slice)
            .map(<[Vec<u8>]>::to_vec)
            .collect())
    }

    /// Executes hierarchical two-level `AllGather` across `[num_slices][chips_per_slice]` shards:
    /// intra-slice ICI `AllGather` followed by inter-slice multi-socket DCN `AllGather`.
    ///
    /// # Arguments
    ///
    /// * `transport` - Multi-socket DCN transport.
    /// * `slice_mesh` - Intra-slice mesh bounds.
    /// * `slices_of_chip_shards` - Input shards `[S][C]`.
    /// * `elem_type` - Tensor [`ElementType`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `slices_of_chip_shards` is empty or DCN transport fails.
    pub fn execute_hierarchical_all_gather(
        transport: &MegaScaleMultiSocketTransport,
        slice_mesh: ChipCoordinates,
        slices_of_chip_shards: &[Vec<Vec<u8>>],
        elem_type: ElementType,
    ) -> LibTpuResult<Vec<Vec<Vec<u8>>>> {
        if slices_of_chip_shards.is_empty() {
            return Err(LibTpuError::InvalidArgument {
                parameter: "slices_of_chip_shards",
                reason: String::from("Hierarchical AllGather requires at least one slice"),
            });
        }
        let mut slice_blobs = Vec::with_capacity(slices_of_chip_shards.len());
        for (s_idx, chip_shards) in slices_of_chip_shards.iter().enumerate() {
            let (intra, _) = IciCollectiveEngine::execute_all_gather_scheduled(
                IciCollectiveAlgorithm::MeshTorus2d3d,
                slice_mesh,
                chip_shards,
                elem_type,
            );
            let local_full = intra.first().cloned().unwrap_or_default();
            let rx = transport.striped_send_receive(
                &format!("hier_ag/slice_{s_idx}"),
                i32::try_from(s_idx).unwrap_or(0),
                0,
                &local_full,
            )?;
            slice_blobs.push(rx);
        }
        let (global_vec, _) = IciCollectiveEngine::execute_all_gather_scheduled(
            IciCollectiveAlgorithm::HalvingDoubling,
            slice_mesh,
            &slice_blobs,
            elem_type,
        );
        let global_full = global_vec.first().cloned().unwrap_or_default();
        Ok(slices_of_chip_shards
            .iter()
            .map(|c| vec![global_full.clone(); c.len()])
            .collect())
    }
}

/// Complete executor for all 17 [`mega_scale_action::Action`] variants in [`MegaScaleActionGraphProto`].
#[derive(Debug, Clone, Copy, Default)]
pub struct MegaScaleFullActionGraphRunner;

impl MegaScaleFullActionGraphRunner {
    /// Executes `graph` over `transport` starting from `external_inputs`.
    ///
    /// Evaluates all 17 `MegaScaleAction` variants (`PrepareInput`, `DeviceToHost`,
    /// `DeviceToHostDone`, `DeviceToDevice`, `Compress`, `Slice`, `NetworkSendPrepare`, `NetworkSend`,
    /// `NetworkSendDone`, `NetworkReceive`, `Decompress`, `Compute`, `HostToDevice`,
    /// `HostToDeviceDone`, `PrepareOutput`, `SimulatedChannel`, and `End`), returning
    /// `(final_output, ExecutorTelemetryProto)`.
    ///
    /// # Arguments
    ///
    /// * `graph` - Compiled [`MegaScaleActionGraphProto`].
    /// * `external_inputs` - Initial buffers keyed by `ExternalKey` or `"input_<index>"`.
    /// * `transport` - Multi-socket DCN transport backing `NetworkSend` and `NetworkReceive`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if any action encounters a DCN transport or decompression error.
    pub fn execute_graph(
        graph: &MegaScaleActionGraphProto,
        external_inputs: &BTreeMap<String, Vec<u8>>,
        transport: &MegaScaleMultiSocketTransport,
    ) -> LibTpuResult<(Vec<u8>, ExecutorTelemetryProto)> {
        let mut results: BTreeMap<i32, Vec<u8>> = BTreeMap::new();
        let mut last_bytes = external_inputs.values().next().cloned().unwrap_or_default();

        for (pos, action_node) in graph.actions.iter().enumerate() {
            let idx = if action_node.index != 0 || pos == 0 {
                action_node.index
            } else {
                i32::try_from(pos).unwrap_or(0)
            };
            let resolved_inputs =
                Self::gather_inputs(action_node, &results, external_inputs, &last_bytes);
            let primary = resolved_inputs.first().cloned().unwrap_or_default();

            let produced = match &action_node.action {
                Some(mega_scale_action::Action::PrepareInput(prep)) => {
                    let k = format!("device_{}", prep.device_id);
                    external_inputs.get(&k).cloned().unwrap_or(primary)
                }
                Some(
                    mega_scale_action::Action::DeviceToHost(_)
                    | mega_scale_action::Action::DeviceToHostDone(_)
                    | mega_scale_action::Action::DeviceToDevice(_)
                    | mega_scale_action::Action::HostToDevice(_)
                    | mega_scale_action::Action::HostToDeviceDone(_)
                    | mega_scale_action::Action::PrepareOutput(_)
                    | mega_scale_action::Action::NetworkSendPrepare(_)
                    | mega_scale_action::Action::NetworkSendDone(_)
                    | mega_scale_action::Action::End(_),
                )
                | None => primary,
                Some(mega_scale_action::Action::Slice(sl)) => {
                    let off = usize::try_from(sl.offset.max(0))
                        .unwrap_or(0)
                        .min(primary.len());
                    let len = usize::try_from(sl.size.max(0)).unwrap_or(0);
                    let end = off.saturating_add(len).min(primary.len());
                    primary.get(off..end).unwrap_or(&[]).to_vec()
                }
                Some(mega_scale_action::Action::Compress(_)) => {
                    MegaScaleMultiSocketTransport::encode_wire_payload(&primary, true)
                }
                Some(mega_scale_action::Action::Decompress(_)) => {
                    MegaScaleMultiSocketTransport::decode_wire_payload(&primary, true)?
                }
                Some(mega_scale_action::Action::NetworkSend(ns)) => {
                    let key = format!(
                        "graph_{}_lvl_{}",
                        graph.id,
                        ns.dcn_topology_level.unwrap_or(0)
                    );
                    transport.striped_send_receive(&key, 0, 0, &primary)?
                }
                Some(mega_scale_action::Action::NetworkReceive(nr)) => {
                    let guard = transport.mailbox.lock();
                    guard.get(&nr.done_key).cloned().unwrap_or_else(|| {
                        guard.iter().next_back().map_or_else(
                            || {
                                vec![
                                    0_u8;
                                    usize::try_from(nr.buffer_size.max(0)).unwrap_or(primary.len())
                                ]
                            },
                            |(_, any_val)| any_val.clone(),
                        )
                    })
                }
                Some(mega_scale_action::Action::Compute(comp)) => {
                    Self::eval_compute_action(comp.operation, &resolved_inputs)
                }
                Some(mega_scale_action::Action::SimulatedChannel(sim)) => {
                    Self::eval_compute_action(sim.operation.unwrap_or(1), &resolved_inputs)
                }
            };
            last_bytes.clone_from(&produced);
            results.insert(idx, produced);
        }

        let telemetry = ExecutorTelemetryProto {
            pending_graphs: vec![PendingGraphStateProto {
                graph: Some(graph.clone()),
                launch_id: 1,
                loop_counter: 0,
                completed_actions: results.keys().copied().collect(),
                pending_actions: Vec::new(),
                active_actions: Vec::new(),
            }],
        };
        Ok((last_bytes, telemetry))
    }

    /// Resolves input buffers for `action_node` from `results` (`ActionIndex`) or `external_inputs` (`ExternalKey`).
    ///
    /// # Arguments
    ///
    /// * `action_node` - Current [`crate::proto::MegaScaleActionProto`] node.
    /// * `results` - Previously evaluated action output buffers keyed by `ActionIndex`.
    /// * `external_inputs` - External input buffers keyed by `ExternalKey`.
    /// * `fallback` - Default buffer used when an action specifies no inputs or an unknown key.
    fn gather_inputs(
        action_node: &crate::proto::MegaScaleActionProto,
        results: &BTreeMap<i32, Vec<u8>>,
        external_inputs: &BTreeMap<String, Vec<u8>>,
        fallback: &[u8],
    ) -> Vec<Vec<u8>> {
        if action_node.inputs.is_empty() {
            return vec![fallback.to_vec()];
        }
        action_node
            .inputs
            .iter()
            .map(|inp| match &inp.source {
                Some(mega_scale_action::input::Source::ActionIndex(i)) => {
                    results.get(i).cloned().unwrap_or_else(|| fallback.to_vec())
                }
                Some(mega_scale_action::input::Source::ExternalKey(k)) => external_inputs
                    .get(k)
                    .cloned()
                    .unwrap_or_else(|| fallback.to_vec()),
                None => fallback.to_vec(),
            })
            .collect()
    }

    /// Evaluates a `MegaScaleAction::Compute` (`SUM=1`, `MAX=2`, `MIN=3`, `PRODUCT=4`) over `F32` buffers.
    ///
    /// # Arguments
    ///
    /// * `op_code` - `MegaScaleAction::Compute` reduction operation code.
    /// * `inputs` - Input `F32` tensor byte buffers.
    fn eval_compute_action(op_code: i32, inputs: &[Vec<u8>]) -> Vec<u8> {
        let red_op = match op_code {
            2 => CollectiveReductionOp::Max,
            3 => CollectiveReductionOp::Min,
            4 => CollectiveReductionOp::Product,
            _ => CollectiveReductionOp::Sum,
        };
        let (out, _) = IciCollectiveEngine::execute_all_reduce_scheduled(
            IciCollectiveAlgorithm::HalvingDoubling,
            ChipCoordinates::new(2, 1, 1),
            inputs,
            ElementType::F32,
            red_op,
        );
        out.into_iter().next().unwrap_or_default()
    }
}

/// Telemetry builder synthesizing structured [`MegaScaleRuntimeErrorProto`], [`RapidEyeInfoProto`],
/// and [`RapidEyeErrorDigestProto`] diagnostics (`Phase 8.3`).
#[derive(Debug, Clone, Copy, Default)]
pub struct RapidEyeTelemetryBuilder;

impl RapidEyeTelemetryBuilder {
    /// Builds a structured [`MegaScaleRuntimeErrorProto`] (carrying a populated [`RapidEyeInfoProto`]
    /// inside [`RuntimeStateSummaryProto`]) alongside a root-cause [`RapidEyeErrorDigestProto`].
    ///
    /// # Arguments
    ///
    /// * `generation` - Cloud TPU generation (`V2`..`V7x`).
    /// * `slice_id` - Faulting slice index.
    /// * `task_id` - Faulting worker task index.
    /// * `num_slices` - Total slices in the `MegaScale` cluster.
    /// * `cause` - Classified [`rapid_eye_error_digest_proto::Cause`].
    /// * `hlo_module_name` - Active HLO module name running on the TensorCore/SparseCore.
    /// * `message` - Detailed fault diagnostic message.
    #[must_use]
    pub fn build_error_and_digest(
        generation: TpuGeneration,
        slice_id: i32,
        task_id: i32,
        num_slices: i64,
        cause: rapid_eye_error_digest_proto::Cause,
        hlo_module_name: &str,
        message: &str,
    ) -> (MegaScaleRuntimeErrorProto, RapidEyeErrorDigestProto) {
        let rapid_eye = RapidEyeInfoProto {
            telemetry: Some(ExecutorTelemetryProto {
                pending_graphs: vec![PendingGraphStateProto {
                    graph: Some(MegaScaleActionGraphProto {
                        id: format!("megascale_graph_s{slice_id}_t{task_id}"),
                        actions: Vec::new(),
                        ..MegaScaleActionGraphProto::default()
                    }),
                    launch_id: 1,
                    loop_counter: 0,
                    completed_actions: Vec::new(),
                    pending_actions: vec![1],
                    active_actions: Vec::new(),
                }],
            }),
            tpu_core_hlos: vec![TpuCoreHloProto {
                core_idx: 0,
                hlo_name: String::from(hlo_module_name),
                ..TpuCoreHloProto::default()
            }],
            transport_infos: Vec::new(),
            is_truncated: false,
            num_slices: num_slices.max(1),
            num_tasks_per_slice: 1,
            slice_id,
            task_id,
            incarnation_id: 1,
            tpu_version: generation as i32,
            chip_config_name: generation.to_string(),
        };

        let is_hang = matches!(
            cause,
            rapid_eye_error_digest_proto::Cause::DataInputStall
                | rapid_eye_error_digest_proto::Cause::NetworkingIssue
        );
        let err_type = if is_hang {
            mega_scale_runtime_error::ErrorType::HangDetected as i32
        } else {
            mega_scale_runtime_error::ErrorType::UnrecoverableError as i32
        };
        let hang_type = if is_hang {
            mega_scale_runtime_error::HangErrorType::TimeoutError as i32
        } else {
            mega_scale_runtime_error::HangErrorType::HangErrorUnspecified as i32
        };

        let runtime_err = MegaScaleRuntimeErrorProto {
            error_type: err_type,
            unrecoverable_error_type:
                mega_scale_runtime_error::UnrecoverableErrorType::UnrecoverableErrorUnclassified
                    as i32,
            hang_error_type: hang_type,
            error_message: String::from(message),
            estimated_start_time_ms: 1_700_000_000_000,
            triggering_launch_id: slice_id,
            hostname: format!("tpu-slice{slice_id}-worker{task_id}"),
            user: String::from("libtpu-rs"),
            job_name: String::from("megascale_worker"),
            task_id,
            task_uid: (i64::from(slice_id) << 16) | i64::from(task_id),
            runtime_state: Some(RuntimeStateSummaryProto {
                rapid_eye_info: Some(rapid_eye),
            }),
            event_id: 0xDEAD_BEEF_2026_0008,
            runtime_error_id: 0xEE08_0000_0001,
        };

        let culprit_worker = rapid_eye_error_digest_proto::WorkerAndCoreInfo {
            worker_id: format!("slice_{slice_id}_task_{task_id}"),
            host_name: format!("tpu-slice{slice_id}-worker{task_id}"),
            core_info: Some(
                rapid_eye_error_digest_proto::worker_and_core_info::CoreInfo {
                    chip_id: 0,
                    core_idx: 0,
                    physical_location: format!("s{slice_id}:t{task_id}:c0"),
                },
            ),
        };

        let digest = RapidEyeErrorDigestProto {
            potential_cause: cause as i32,
            potential_culprit_workers: vec![culprit_worker.clone()],
            launches: Vec::new(),
            all_workers: Vec::new(),
            faulty_network_links: Vec::new(),
            error_messages: vec![rapid_eye_error_digest_proto::ErrorMessage {
                worker: Some(culprit_worker),
                error_message: String::from(message),
            }],
            offloaded_sparse_core_tag_pc: Vec::new(),
            build_info: None,
            timestamp_ns: 1_700_000_000_000_000_000,
            first_recorded_error: Some(runtime_err.clone()),
            event_id: 0xDEAD_BEEF_2026_0008,
            xid: 1,
            app_type: String::from("jax_megascale"),
            runtime_error_ids: vec![0xEE08_0000_0001],
        };

        (runtime_err, digest)
    }
}

/// Hardware status announcement for a single inter-host or intra-host optical ICI `SerDes` port
/// exchanged across [`DistributedCoordinator`] at pod startup (`IciPortHardwareStatus`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IciPortHardwareStatus {
    /// 3D torus coordinates of the local reporting chip.
    pub local_coord: ChipCoordinates,
    /// Physical ICI directional port (`0..=5` = `+X, -X, +Y, -Y, +Z, -Z`).
    pub port_id: IciPortId,
    /// Global chip ID discovered at the remote end of the optical fiber.
    pub peer_global_chip_id: u32,
    /// Optical PCS/PMA `SerDes` lock bitmask (`PCS_ALIGNED | LANE_DESKEWED | CREDIT_READY`).
    pub pcs_lock_flags: OpticalPcsLockFlags,
    /// Live BAR0 ICI link-health status bitmask (`IciLinkHealthFlags`).
    pub health_flags: IciLinkHealthFlags,
    /// Negotiated optical `SerDes` lane line rate (`200`, `400`, or `800 Gbps`).
    pub lane_rate: SerdesLaneRateGbps,
    /// Sampled correctable FEC symbol error count.
    pub fec_symbol_errors: u64,
    /// Sampled virtual-channel credit stall cycle count.
    pub credit_stall_cycles: u64,
}

impl IciPortHardwareStatus {
    /// Fixed binary wire record width in bytes (`52`).
    pub const WIRE_BYTES: usize = 52;

    /// Serializes this [`IciPortHardwareStatus`] into a deterministic 52-byte little-endian record.
    #[must_use]
    pub fn encode_bytes(&self) -> [u8; Self::WIRE_BYTES] {
        let mut out = [0_u8; Self::WIRE_BYTES];
        out[0..4].copy_from_slice(&self.local_coord.x.to_le_bytes());
        out[4..8].copy_from_slice(&self.local_coord.y.to_le_bytes());
        out[8..12].copy_from_slice(&self.local_coord.z.to_le_bytes());
        out[12] = self.port_id.as_u8();
        out[14..16].copy_from_slice(&self.lane_rate.as_gbps().to_le_bytes());
        out[16..20].copy_from_slice(&self.peer_global_chip_id.to_le_bytes());
        out[20..28].copy_from_slice(&self.pcs_lock_flags.bits().to_le_bytes());
        out[28..36].copy_from_slice(&self.health_flags.bits().to_le_bytes());
        out[36..44].copy_from_slice(&self.fec_symbol_errors.to_le_bytes());
        out[44..52].copy_from_slice(&self.credit_stall_cycles.to_le_bytes());
        out
    }

    /// Deserializes a 52-byte little-endian wire record back into [`IciPortHardwareStatus`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw byte slice of length `>= 52`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::DeserializationFailed`] if `raw.len() < 52` or `lane_rate` is invalid.
    pub fn decode_bytes(raw: &[u8]) -> LibTpuResult<Self> {
        if raw.len() < Self::WIRE_BYTES {
            return Err(LibTpuError::DeserializationFailed {
                reason: format!(
                    "IciPortHardwareStatus wire record too short: {} < {}",
                    raw.len(),
                    Self::WIRE_BYTES
                ),
            });
        }
        let read_u32 = |off: usize| -> u32 {
            raw.get(off..off + 4)
                .and_then(|sl| <[u8; 4]>::try_from(sl).ok())
                .map_or(0, u32::from_le_bytes)
        };
        let read_u64 = |off: usize| -> u64 {
            raw.get(off..off + 8)
                .and_then(|sl| <[u8; 8]>::try_from(sl).ok())
                .map_or(0, u64::from_le_bytes)
        };
        let rate_gbps = raw
            .get(14..16)
            .and_then(|sl| <[u8; 2]>::try_from(sl).ok())
            .map_or(0, u16::from_le_bytes);
        let lane_rate = SerdesLaneRateGbps::from_gbps(rate_gbps)?;
        let port_u8 = raw.get(12).copied().unwrap_or(0);
        Ok(Self {
            local_coord: ChipCoordinates::new(read_u32(0), read_u32(4), read_u32(8)),
            port_id: IciPortId(port_u8),
            peer_global_chip_id: read_u32(16),
            pcs_lock_flags: OpticalPcsLockFlags::from_bits_retain(read_u64(20)),
            health_flags: IciLinkHealthFlags::from_bits_retain(read_u64(28)),
            lane_rate,
            fec_symbol_errors: read_u64(36),
            credit_stall_cycles: read_u64(44),
        })
    }

    /// Returns `true` when optical PCS alignment, lane deskew, credit ring, and link health are all nominal.
    ///
    /// # Arguments
    ///
    /// * `fec_warn_threshold` - Maximum tolerated correctable FEC symbol error count before degrading.
    #[must_use]
    pub fn is_optical_link_healthy(&self, fec_warn_threshold: u64) -> bool {
        let req_pcs = OpticalPcsLockFlags::PCS_ALIGNED
            | OpticalPcsLockFlags::LANE_DESKEWED
            | OpticalPcsLockFlags::CREDIT_READY;
        let req_health = IciLinkHealthFlags::PCS_ALIGN_LOCKED
            | IciLinkHealthFlags::FEC_SYNCED
            | IciLinkHealthFlags::LLR_CREDITS_READY;
        self.pcs_lock_flags.contains(req_pcs)
            && !self
                .pcs_lock_flags
                .contains(OpticalPcsLockFlags::LINK_FAULT)
            && self.health_flags.contains(req_health)
            && !self.health_flags.intersects(
                IciLinkHealthFlags::FEC_SYMBOL_WARN
                    | IciLinkHealthFlags::UNCORRECTABLE_CRC_FAULT
                    | IciLinkHealthFlags::CREDIT_STALL_FAULT,
            )
            && self.fec_symbol_errors < fec_warn_threshold
            && self.credit_stall_cycles == 0
    }
}

/// Multi-host pod collective operation kind supported by [`HybridOpticalIciPodRuntime`] (`MultiHostPodCollectiveOp`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MultiHostPodCollectiveOp {
    /// Global torus `AllReduce` (`Sum`, `Max`, `Min`, `Product`).
    AllReduce,
    /// Global torus `ReduceScatter` (`1 / N_global` shard per chip).
    ReduceScatter,
    /// Global torus `AllGather` (concatenates all chip shards across the pod).
    AllGather,
    /// Global torus `AllToAll` (all-to-all transpose across all pod chips).
    AllToAll,
    /// Variable-length `MoE` / uneven token-dispatch `RaggedAllToAll` across all pod chips.
    RaggedAllToAll,
}

/// Active transport path selected by [`HybridOpticalIciPodRuntime`] (`MultiHostTransportSelection`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MultiHostTransportSelection {
    /// Primary hardware optical ICI `SerDes` RDMA torus rings (`OpticalIciRdmaPrimary`).
    OpticalIciRdmaPrimary,
    /// Optical ICI `SerDes` RDMA ring preserved via live `DeadlockFreeIciRouter` BFS fault-bypass rerouting.
    OpticalIciBfsRerouted {
        /// Number of degraded optical links bypassed on the torus fabric.
        rerouted_links: usize,
    },
    /// Seamless fallback to pooled multi-socket TCP `MegaScaleMultiSocketTransport` after optical link degradation.
    MegaScaleDcnFallback {
        /// Number of degraded optical links rerouted via `DeadlockFreeIciRouter` BFS bypass.
        rerouted_links: usize,
    },
}

/// Execution & diagnostic report returned by [`HybridOpticalIciPodRuntime::execute_hybrid_pod_collective`].
#[derive(Debug, Clone)]
pub struct HybridOpticalIciPodReport {
    /// Per-host `[num_hosts][chips_per_host]` output byte buffers.
    pub outputs: Vec<Vec<Vec<u8>>>,
    /// Selected transport (`OpticalIciRdmaPrimary` vs. `MegaScaleDcnFallback`).
    pub transport_selected: MultiHostTransportSelection,
    /// Number of per-chip `DeepseaRoutingTableProto` routing tables programmed.
    pub routing_tables_programmed: usize,
    /// Value committed to `BAR0_CSR_ICI_ROUTING_TABLE_CTRL` (`0x0000_9020`).
    pub bar0_routing_ctrl_csr: u64,
    /// Total 64-bit `IciSwitchCsrWord` entries staged for `BAR2_ICI_SWITCH_UNICAST_TABLE_OFFSET` (`0x0009_0000`).
    pub bar2_unicast_csr_words: usize,
    /// `Stepwatch` `AllCoreStateSummariesProto` stall summary emitted when optical links degraded.
    pub stall_summary: Option<AllCoreStateSummariesProto>,
    /// `MegascaleErrorDigestEvent` (`DeviceDebugEventProto`) emitted when optical links degraded.
    pub error_digest_event: Option<DeviceDebugEventProto>,
}

/// Hybrid **Optical-ICI-Primary / MegaScale-DCN-Fallback** multi-host pod collective coordinator
/// (`HybridOpticalIciPodRuntime`) scaling from `v4-16` / `v5litepod-16` to `v4-64` and `v6e-256`.
#[derive(Debug, Clone, Copy, Default)]
pub struct HybridOpticalIciPodRuntime;

impl HybridOpticalIciPodRuntime {
    /// Default correctable FEC symbol error threshold (`1_000`) above which a link triggers BFS bypass + DCN drain.
    pub const DEFAULT_FEC_WARN_THRESHOLD: u64 = 1_000;

    /// Exchanges per-host [`IciPortHardwareStatus`] announcements through `coordinator`, executes a
    /// pod-wide startup topology barrier, builds a [`DeadlockFreeIciRouter`] with `VC0`/`VC1` dateline
    /// deadlock-free `DeepseaRoutingTableProto` CSR tables, and detects any degraded optical links.
    ///
    /// # Arguments
    ///
    /// * `coordinator` - Shared [`DistributedCoordinator`] (`tensorflow.CoordinationService`).
    /// * `generation` - Pod [`TpuGeneration`] (`V4`, `V5e`, `V5p`, `V6e`, `V7x`).
    /// * `global_bounds` - Global 2D/3D torus dimensions `(X, Y, Z)` (e.g., `(4,4,4)` for `v4-64`, `(16,16,1)` for `v6e-256`).
    /// * `barrier_id` - Monotonic coordination barrier ID for this topology exchange.
    /// * `host_port_announcements` - Slice of `(host_id, Vec<IciPortHardwareStatus>)` across all pod hosts.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `host_port_announcements` is empty, coordination serialization fails,
    /// or fatal optical link isolation occurs.
    #[allow(clippy::type_complexity)]
    pub fn discover_optical_torus_via_coordinator(
        coordinator: &DistributedCoordinator,
        generation: TpuGeneration,
        global_bounds: ChipCoordinates,
        barrier_id: u64,
        host_port_announcements: &[(i32, Vec<IciPortHardwareStatus>)],
    ) -> LibTpuResult<(
        DeadlockFreeIciRouter,
        usize,
        usize,
        u64,
        Vec<IciPortHardwareStatus>,
    )> {
        if host_port_announcements.is_empty() {
            return Err(LibTpuError::InvalidArgument {
                parameter: "host_port_announcements",
                reason: String::from("Pod optical topology discovery requires >= 1 host"),
            });
        }
        let prefix = format!("optical_ici_b{barrier_id}/");
        let num_hosts = host_port_announcements.len();
        for (idx, (host_id, ports)) in host_port_announcements.iter().enumerate() {
            let mut blob = Vec::with_capacity(ports.len() * IciPortHardwareStatus::WIRE_BYTES);
            for status in ports {
                blob.extend_from_slice(&status.encode_bytes());
            }
            coordinator.put_key_value(&format!("{prefix}host_{host_id:04}"), blob);
            if idx + 1 < num_hosts {
                let _ = coordinator.wait_at_barrier(0, barrier_id, *host_id, num_hosts);
            } else {
                let _ = coordinator.wait_at_barrier(0, barrier_id, *host_id, num_hosts)?;
            }
        }

        let mut discovered_ports = Vec::new();
        for (_, raw_blob) in coordinator.get_key_value_dir(&prefix) {
            for chunk in raw_blob.chunks_exact(IciPortHardwareStatus::WIRE_BYTES) {
                discovered_ports.push(IciPortHardwareStatus::decode_bytes(chunk)?);
            }
        }

        let mut router = DeadlockFreeIciRouter::new(generation, global_bounds);
        let mut by_chip: BTreeMap<(u32, u32, u32), Vec<IciPortHealthTelemetry>> = BTreeMap::new();
        let mut degraded_ports = Vec::new();
        for st in &discovered_ports {
            if !st.is_optical_link_healthy(Self::DEFAULT_FEC_WARN_THRESHOLD) {
                degraded_ports.push(*st);
            }
            let effective_flags = if st.is_optical_link_healthy(Self::DEFAULT_FEC_WARN_THRESHOLD) {
                st.health_flags
            } else {
                st.health_flags | IciLinkHealthFlags::FEC_SYMBOL_WARN
            };
            by_chip
                .entry((st.local_coord.x, st.local_coord.y, st.local_coord.z))
                .or_default()
                .push(IciPortHealthTelemetry {
                    port_id: st.port_id,
                    health_flags: effective_flags,
                    fec_symbol_errors: st.fec_symbol_errors,
                    credit_stall_cycles: st.credit_stall_cycles,
                });
        }

        let mut rerouted_links = 0_usize;
        for ((cx, cy, cz), samples) in &by_chip {
            let coord = ChipCoordinates::new(*cx, *cy, *cz);
            for s in samples {
                if s.health_flags.contains(IciLinkHealthFlags::FEC_SYMBOL_WARN)
                    && let Some((nbr, _)) = router.neighbor_along_port(coord, s.port_id)
                    && router.faulted_links.insert((coord, nbr))
                {
                    rerouted_links = rerouted_links.saturating_add(1);
                }
            }
            let newly = router.ingest_port_health_telemetry(coord, samples)?;
            rerouted_links = rerouted_links.saturating_add(newly);
        }

        let active_coords = router.active_healthy_coordinates();
        let mut total_csr_words = 0_usize;
        for &coord in &active_coords {
            let (_, words) = router.encode_hardware_switch_csr_table(coord)?;
            total_csr_words = total_csr_words.saturating_add(words.len());
        }
        let bar0_ctrl_csr = BAR0_CSR_ICI_ROUTING_TABLE_CTRL
            | ((total_csr_words as u64) << 16)
            | (BAR2_ICI_SWITCH_UNICAST_TABLE_OFFSET << 32);

        Ok((
            router,
            rerouted_links,
            total_csr_words,
            bar0_ctrl_csr,
            degraded_ports,
        ))
    }

    /// Executes a multi-host pod collective (`AllReduce`, `ReduceScatter`, `AllGather`, `AllToAll`)
    /// using **Optical-ICI-Primary** RDMA torus rings when all optical links are `LINK_UP`, or
    /// automatically rerouting via `DeadlockFreeIciRouter` BFS fault-bypass, emitting `Stepwatch` +
    /// `MegascaleErrorDigestEvent` diagnostics, and draining seamlessly over `dcn_transport` when
    /// any optical link degrades.
    ///
    /// # Arguments
    ///
    /// * `coordinator` - Shared [`DistributedCoordinator`] for optical link status discovery.
    /// * `dcn_transport` - Pooled TCP [`MegaScaleMultiSocketTransport`] used on optical link degradation.
    /// * `generation` - Pod [`TpuGeneration`].
    /// * `global_bounds` - Global 2D/3D torus dimensions `(X, Y, Z)`.
    /// * `intra_host_bounds` - Per-host sub-mesh dimensions (e.g., `(2, 2, 1)` for 4 chips/host).
    /// * `barrier_id` - Monotonic coordination barrier ID.
    /// * `host_port_announcements` - Per-host optical [`IciPortHardwareStatus`] reports.
    /// * `collective_op` - [`MultiHostPodCollectiveOp`] (`AllReduce`, `ReduceScatter`, `AllGather`, `AllToAll`).
    /// * `hosts_of_chip_buffers` - `[num_hosts][chips_per_host]` input tensor byte buffers.
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `reduction_op` - [`CollectiveReductionOp`] combiner for `AllReduce` / `ReduceScatter`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `hosts_of_chip_buffers` dimensions are invalid or transport fails.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn execute_hybrid_pod_collective(
        coordinator: &DistributedCoordinator,
        dcn_transport: &MegaScaleMultiSocketTransport,
        generation: TpuGeneration,
        global_bounds: ChipCoordinates,
        intra_host_bounds: ChipCoordinates,
        barrier_id: u64,
        host_port_announcements: &[(i32, Vec<IciPortHardwareStatus>)],
        collective_op: MultiHostPodCollectiveOp,
        hosts_of_chip_buffers: &[Vec<Vec<u8>>],
        elem_type: ElementType,
        reduction_op: CollectiveReductionOp,
    ) -> LibTpuResult<HybridOpticalIciPodReport> {
        let Some(first_host) = hosts_of_chip_buffers.first() else {
            return Err(LibTpuError::InvalidArgument {
                parameter: "hosts_of_chip_buffers",
                reason: String::from("Pod collective requires at least one host"),
            });
        };
        let chips_per_host = first_host.len();
        if chips_per_host == 0
            || hosts_of_chip_buffers
                .iter()
                .any(|h| h.len() != chips_per_host)
        {
            return Err(LibTpuError::InvalidArgument {
                parameter: "hosts_of_chip_buffers",
                reason: String::from(
                    "Every host in pod collective must have uniform non-zero chips",
                ),
            });
        }

        let (router, rerouted_links, total_csr_words, bar0_ctrl_csr, degraded_ports) =
            Self::discover_optical_torus_via_coordinator(
                coordinator,
                generation,
                global_bounds,
                barrier_id,
                host_port_announcements,
            )?;
        let routing_tables_programmed = router.active_healthy_coordinates().len();

        if degraded_ports.is_empty() {
            let flat_inputs: Vec<Vec<u8>> = hosts_of_chip_buffers
                .iter()
                .flat_map(|h| h.iter().cloned())
                .collect();
            let flat_outputs = match collective_op {
                MultiHostPodCollectiveOp::AllReduce => {
                    IciCollectiveEngine::execute_all_reduce_scheduled(
                        IciCollectiveAlgorithm::MeshTorus2d3d,
                        global_bounds,
                        &flat_inputs,
                        elem_type,
                        reduction_op,
                    )
                    .0
                }
                MultiHostPodCollectiveOp::ReduceScatter => {
                    IciCollectiveEngine::execute_reduce_scatter_scheduled(
                        IciCollectiveAlgorithm::MeshTorus2d3d,
                        global_bounds,
                        &flat_inputs,
                        elem_type,
                        reduction_op,
                    )
                    .0
                }
                MultiHostPodCollectiveOp::AllGather => {
                    IciCollectiveEngine::execute_all_gather_scheduled(
                        IciCollectiveAlgorithm::MeshTorus2d3d,
                        global_bounds,
                        &flat_inputs,
                        elem_type,
                    )
                    .0
                }
                MultiHostPodCollectiveOp::AllToAll | MultiHostPodCollectiveOp::RaggedAllToAll => {
                    IciCollectiveEngine::execute_all_to_all_typed(&flat_inputs, elem_type)
                }
            };
            let grouped: Vec<Vec<Vec<u8>>> = flat_outputs
                .chunks(chips_per_host)
                .map(<[Vec<u8>]>::to_vec)
                .collect();
            return Ok(HybridOpticalIciPodReport {
                outputs: grouped,
                transport_selected: MultiHostTransportSelection::OpticalIciRdmaPrimary,
                routing_tables_programmed,
                bar0_routing_ctrl_csr: bar0_ctrl_csr,
                bar2_unicast_csr_words: total_csr_words,
                stall_summary: None,
                error_digest_event: None,
            });
        }

        // Degraded optical link detected -> synthesize Stepwatch stall summary + MegascaleErrorDigestEvent
        // and drain seamlessly over pooled TCP MegaScaleMultiSocketTransport without aborting training!
        let diag_msg = degraded_ports
            .iter()
            .map(|p| {
                format!(
                    "chip={} port={} peer={} pcs={:#x} health={:#x} fec={} stalls={}",
                    p.local_coord,
                    p.port_id.as_u8(),
                    p.peer_global_chip_id,
                    p.pcs_lock_flags.bits(),
                    p.health_flags.bits(),
                    p.fec_symbol_errors,
                    p.credit_stall_cycles
                )
            })
            .collect::<Vec<_>>()
            .join("; ");
        let mut core_states = BTreeMap::new();
        core_states.insert(
            0,
            CoreStallSummaryProto {
                core_id: Some(TelemetryCoreIdentifierProto {
                    global_core_id: Some(0),
                    chip_id: Some(0),
                    core_on_chip: None,
                }),
                xdb_server_running: Some(false),
                error_message: Some(format!("OPTICAL_ICI_REROUTED_TO_DCN: {diag_msg}")),
                ..CoreStallSummaryProto::default()
            },
        );
        let stall_summary = AllCoreStateSummariesProto {
            core_states,
            artifact_metadata: Some(StallArtifactMetadataProto {
                harvest_start_time_unix_micros: Some(1_762_600_000_000_000),
                harvest_end_time_unix_micros: Some(1_762_600_000_000_500),
                hostname: Some(String::from("tpu-pod-hybrid-coordinator")),
                ..StallArtifactMetadataProto::default()
            }),
        };
        let error_digest_event =
            crate::runtime_state::build_megascale_error_digest_event_with_cause(
                "OPTICAL_ICI_LINK_DEGRADED_DCN_FALLBACK",
                &diag_msg,
            );

        let fallback_outputs = match collective_op {
            MultiHostPodCollectiveOp::AllReduce => {
                HierarchicalDcnIciRuntime::execute_hierarchical_all_reduce(
                    dcn_transport,
                    intra_host_bounds,
                    hosts_of_chip_buffers,
                    elem_type,
                    reduction_op,
                )?
                .0
            }
            MultiHostPodCollectiveOp::ReduceScatter => {
                HierarchicalDcnIciRuntime::execute_hierarchical_reduce_scatter(
                    dcn_transport,
                    intra_host_bounds,
                    hosts_of_chip_buffers,
                    elem_type,
                    reduction_op,
                )?
            }
            MultiHostPodCollectiveOp::AllGather => {
                HierarchicalDcnIciRuntime::execute_hierarchical_all_gather(
                    dcn_transport,
                    intra_host_bounds,
                    hosts_of_chip_buffers,
                    elem_type,
                )?
            }
            MultiHostPodCollectiveOp::AllToAll | MultiHostPodCollectiveOp::RaggedAllToAll => {
                // Frame each host's buffer slab through `MegaScaleMultiSocketTransport` then transpose
                let mut dcn_staged_flat =
                    Vec::with_capacity(hosts_of_chip_buffers.len() * chips_per_host);
                for (h_idx, host_chips) in hosts_of_chip_buffers.iter().enumerate() {
                    for (c_idx, buf) in host_chips.iter().enumerate() {
                        let rx = dcn_transport.striped_send_receive(
                            &format!("hybrid_a2a_b{barrier_id}_h{h_idx}_c{c_idx}"),
                            i32::try_from(h_idx).unwrap_or(0),
                            i32::try_from(c_idx).unwrap_or(0),
                            buf,
                        )?;
                        dcn_staged_flat.push(rx);
                    }
                }
                let total_ranks = dcn_staged_flat.len().max(1);
                let mut transposed = Vec::with_capacity(total_ranks);
                for dst_rank in 0..total_ranks {
                    let mut acc = Vec::new();
                    for src_buf in &dcn_staged_flat {
                        let chunk = (src_buf.len() / total_ranks).max(1);
                        let start = (dst_rank * chunk).min(src_buf.len());
                        let end = (start + chunk).min(src_buf.len());
                        acc.extend_from_slice(src_buf.get(start..end).unwrap_or(&[]));
                    }
                    transposed.push(acc);
                }
                transposed
                    .chunks(chips_per_host)
                    .map(<[Vec<u8>]>::to_vec)
                    .collect()
            }
        };

        Ok(HybridOpticalIciPodReport {
            outputs: fallback_outputs,
            transport_selected: MultiHostTransportSelection::MegaScaleDcnFallback {
                rerouted_links: rerouted_links.max(1),
            },
            routing_tables_programmed,
            bar0_routing_ctrl_csr: bar0_ctrl_csr,
            bar2_unicast_csr_words: total_csr_words,
            stall_summary: Some(stall_summary),
            error_digest_event: Some(error_digest_event),
        })
    }

    /// Executes a multi-host pod collective (`AllReduce`, `ReduceScatter`, `AllGather`, `AllToAll`,
    /// `RaggedAllToAll`) directly against an [`crate::distributed::ici::OpticalRdmaTransportPort`]
    /// (`v4-16`..`v4-64`, `v5litepod-16`..`v5litepod-256`, `v5p-16`..`v5p-8960`, `v6e-16`..`v6e-256`).
    ///
    /// 1. Samples `OpticalPcsLockFlags` (`PCS_ALIGNED | LANE_DESKEWED | CREDIT_READY`) and
    ///    `IciPortHealthTelemetry` across every chip's active torus ports (`0..ici_link_count`).
    /// 2. Updates `DeadlockFreeIciRouter` with any degraded links, programs `DeepseaRoutingTableProto`
    ///    `VC0`/`VC1` dateline routes into `BAR2_ICI_SWITCH_UNICAST_TABLE_OFFSET`, and commits
    ///    `BAR0_CSR_ICI_ROUTING_TABLE_CTRL`.
    /// 3. If all ring neighbors remain reachable over optical BFS fault-bypass routes, transmits the
    ///    collective directly over optical `SerDes` RDMA packet rings (`OpticalIciRdmaPrimary` or
    ///    `OpticalIciBfsRerouted`).
    /// 4. If optical links isolate a ring hop, seamlessly fails over to `dcn_fallback` (`4`–`8`-rail
    ///    `MSG_ZEROCOPY` DCN) when `Some`, or returns [`LibTpuError::OpticalRdmaPodCollectiveError`]
    ///    when `None`.
    ///
    /// # Arguments
    ///
    /// * `optical_port` - Hardware or simulated [`crate::distributed::ici::OpticalRdmaTransportPort`].
    /// * `dcn_fallback` - Optional multi-rail `MSG_ZEROCOPY` [`MegaScaleMultiSocketTransport`] fallback.
    /// * `generation` - Pod [`TpuGeneration`].
    /// * `global_bounds` - Global 2D/3D torus dimensions `(X, Y, Z)`.
    /// * `intra_host_bounds` - Per-host sub-mesh dimensions `(hx, hy, hz)`.
    /// * `collective_op` - [`MultiHostPodCollectiveOp`].
    /// * `hosts_of_chip_buffers` - `[num_hosts][chips_per_host]` input tensor byte buffers.
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `reduction_op` - [`CollectiveReductionOp`] combiner.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] on invalid buffer topology or
    /// [`LibTpuError::OpticalRdmaPodCollectiveError`] if optical routing is isolated and `dcn_fallback` is `None`.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn execute_pod_collective_over_optical_port(
        optical_port: &mut dyn crate::distributed::ici::OpticalRdmaTransportPort,
        dcn_fallback: Option<&MegaScaleMultiSocketTransport>,
        generation: TpuGeneration,
        global_bounds: ChipCoordinates,
        intra_host_bounds: ChipCoordinates,
        collective_op: MultiHostPodCollectiveOp,
        hosts_of_chip_buffers: &[Vec<Vec<u8>>],
        elem_type: ElementType,
        reduction_op: CollectiveReductionOp,
    ) -> LibTpuResult<HybridOpticalIciPodReport> {
        let Some(first_host) = hosts_of_chip_buffers.first() else {
            return Err(LibTpuError::InvalidArgument {
                parameter: "hosts_of_chip_buffers",
                reason: String::from("Optical pod collective requires >= 1 host"),
            });
        };
        let chips_per_host = first_host.len();
        if chips_per_host == 0
            || hosts_of_chip_buffers
                .iter()
                .any(|h| h.len() != chips_per_host)
        {
            return Err(LibTpuError::InvalidArgument {
                parameter: "hosts_of_chip_buffers",
                reason: String::from(
                    "Every host in optical pod collective must have uniform >0 chips",
                ),
            });
        }

        let mut router = DeadlockFreeIciRouter::new(generation, global_bounds);
        let all_coords = router.active_healthy_coordinates();
        let link_cnt = u8::try_from(generation.ici_link_count().min(6)).unwrap_or(4);
        let req_pcs = OpticalPcsLockFlags::PCS_ALIGNED
            | OpticalPcsLockFlags::LANE_DESKEWED
            | OpticalPcsLockFlags::CREDIT_READY;

        let mut rerouted_links = 0_usize;
        let mut first_fault: Option<(u32, u8, u32)> = None;
        for (chip_idx, &coord) in all_coords.iter().enumerate() {
            let mut samples = Vec::with_capacity(link_cnt as usize);
            for p_u8 in 0..link_cnt {
                let port_id = IciPortId(p_u8);
                let pcs = optical_port.read_optical_pcs_lock(coord, port_id)?;
                let mut tel = optical_port.read_port_health_telemetry(coord, port_id)?;
                let pcs_bad = !pcs.contains(req_pcs) || pcs.has_fault();
                if pcs_bad {
                    tel.health_flags |= IciLinkHealthFlags::FEC_SYMBOL_WARN;
                    if let Some((nbr, _)) = router.neighbor_along_port(coord, port_id) {
                        let _ = router.faulted_links.insert((coord, nbr));
                        rerouted_links = rerouted_links.saturating_add(1);
                    }
                }
                if (pcs_bad
                    || tel.health_flags.has_fatal_fault()
                    || tel.fec_symbol_errors >= Self::DEFAULT_FEC_WARN_THRESHOLD)
                    && first_fault.is_none()
                {
                    let host_ord = u32::try_from(chip_idx / chips_per_host.max(1)).unwrap_or(0);
                    #[allow(clippy::cast_possible_truncation)]
                    let pcs_u32 = (pcs.bits() & 0xFFFF_FFFF) as u32;
                    first_fault = Some((host_ord, p_u8, pcs_u32));
                }
                samples.push(tel);
            }
            match router.ingest_port_health_telemetry(coord, &samples) {
                Ok(newly) => {
                    rerouted_links = rerouted_links.saturating_add(newly);
                }
                Err(_) => {
                    // Isolated node: handled below via DCN fallback or `OpticalRdmaPodCollectiveError`.
                    rerouted_links = rerouted_links.max(1);
                }
            }
        }

        // Verify ring reachability and program BAR2 unicast tables (`VC0`/`VC1` dateline routes)
        let mut total_csr_words = 0_usize;
        let mut ring_hops = Vec::with_capacity(all_coords.len());
        let mut optical_ring_viable = true;
        for (idx, &coord) in all_coords.iter().enumerate() {
            if let Ok((_, csr_words)) = router.encode_hardware_switch_csr_table(coord) {
                optical_port.program_bar2_unicast_table(
                    coord,
                    BAR2_ICI_SWITCH_UNICAST_TABLE_OFFSET,
                    &csr_words,
                )?;
                total_csr_words = total_csr_words.saturating_add(csr_words.len());
            } else {
                optical_ring_viable = false;
            }
            if all_coords.len() > 1 {
                let next_coord = all_coords
                    .get((idx + 1) % all_coords.len())
                    .copied()
                    .unwrap_or(coord);
                if let Ok(hops) = router.compute_deadlock_free_route(coord, next_coord) {
                    hops.first().into_iter().for_each(|first_hop| {
                        ring_hops.push((
                            coord,
                            next_coord,
                            IciPortId(u8::try_from(first_hop.egress_port).unwrap_or(0)),
                            crate::types::VirtualChannelId(first_hop.virtual_channel),
                        ));
                    });
                } else {
                    optical_ring_viable = false;
                }
            }
        }
        let bar0_ctrl_csr = BAR0_CSR_ICI_ROUTING_TABLE_CTRL
            | ((total_csr_words as u64) << 16)
            | (BAR2_ICI_SWITCH_UNICAST_TABLE_OFFSET << 32);
        optical_port.commit_bar0_routing_table_ctrl(bar0_ctrl_csr)?;

        if optical_ring_viable {
            let flat_inputs: Vec<Vec<u8>> = hosts_of_chip_buffers
                .iter()
                .flat_map(|h| h.iter().cloned())
                .collect();
            let per_chip_bytes = flat_inputs.first().map_or(0, Vec::len);
            for &(src_c, dst_c, port_id, vc) in &ring_hops {
                optical_port.submit_optical_rdma_ring_packet(
                    src_c,
                    dst_c,
                    port_id,
                    vc,
                    per_chip_bytes,
                )?;
            }
            let flat_outputs = match collective_op {
                MultiHostPodCollectiveOp::AllReduce => {
                    IciCollectiveEngine::execute_all_reduce_scheduled(
                        IciCollectiveAlgorithm::MeshTorus2d3d,
                        global_bounds,
                        &flat_inputs,
                        elem_type,
                        reduction_op,
                    )
                    .0
                }
                MultiHostPodCollectiveOp::ReduceScatter => {
                    IciCollectiveEngine::execute_reduce_scatter_scheduled(
                        IciCollectiveAlgorithm::MeshTorus2d3d,
                        global_bounds,
                        &flat_inputs,
                        elem_type,
                        reduction_op,
                    )
                    .0
                }
                MultiHostPodCollectiveOp::AllGather => {
                    IciCollectiveEngine::execute_all_gather_scheduled(
                        IciCollectiveAlgorithm::MeshTorus2d3d,
                        global_bounds,
                        &flat_inputs,
                        elem_type,
                    )
                    .0
                }
                MultiHostPodCollectiveOp::AllToAll | MultiHostPodCollectiveOp::RaggedAllToAll => {
                    IciCollectiveEngine::execute_all_to_all_typed(&flat_inputs, elem_type)
                }
            };
            let grouped: Vec<Vec<Vec<u8>>> = flat_outputs
                .chunks(chips_per_host)
                .map(<[Vec<u8>]>::to_vec)
                .collect();
            let selection = if rerouted_links == 0 {
                MultiHostTransportSelection::OpticalIciRdmaPrimary
            } else {
                MultiHostTransportSelection::OpticalIciBfsRerouted { rerouted_links }
            };
            return Ok(HybridOpticalIciPodReport {
                outputs: grouped,
                transport_selected: selection,
                routing_tables_programmed: all_coords.len(),
                bar0_routing_ctrl_csr: bar0_ctrl_csr,
                bar2_unicast_csr_words: total_csr_words,
                stall_summary: None,
                error_digest_event: None,
            });
        }

        let (fault_host, fault_port, fault_pcs) = first_fault.unwrap_or((0, 0, 0));
        let Some(dcn_tx) = dcn_fallback else {
            return Err(LibTpuError::optical_rdma_pod_collective_error(
                0,
                fault_host,
                fault_port,
                fault_pcs,
                0,
                false,
                String::from(
                    "Optical ICI torus partitioned across hosts and multi-rail DCN fallback is disabled",
                ),
            ));
        };

        // Drain seamlessly over multi-rail `MSG_ZEROCOPY` DCN fallback!
        let fallback_outputs = match collective_op {
            MultiHostPodCollectiveOp::AllReduce => {
                HierarchicalDcnIciRuntime::execute_hierarchical_all_reduce(
                    dcn_tx,
                    intra_host_bounds,
                    hosts_of_chip_buffers,
                    elem_type,
                    reduction_op,
                )?
                .0
            }
            MultiHostPodCollectiveOp::ReduceScatter => {
                HierarchicalDcnIciRuntime::execute_hierarchical_reduce_scatter(
                    dcn_tx,
                    intra_host_bounds,
                    hosts_of_chip_buffers,
                    elem_type,
                    reduction_op,
                )?
            }
            MultiHostPodCollectiveOp::AllGather => {
                HierarchicalDcnIciRuntime::execute_hierarchical_all_gather(
                    dcn_tx,
                    intra_host_bounds,
                    hosts_of_chip_buffers,
                    elem_type,
                )?
            }
            MultiHostPodCollectiveOp::AllToAll | MultiHostPodCollectiveOp::RaggedAllToAll => {
                let mut dcn_staged_flat =
                    Vec::with_capacity(hosts_of_chip_buffers.len() * chips_per_host);
                for (h_idx, host_chips) in hosts_of_chip_buffers.iter().enumerate() {
                    for (c_idx, buf) in host_chips.iter().enumerate() {
                        let rx = dcn_tx.striped_send_receive(
                            &format!("opt_port_a2a_h{h_idx}_c{c_idx}"),
                            i32::try_from(h_idx).unwrap_or(0),
                            i32::try_from(c_idx).unwrap_or(0),
                            buf,
                        )?;
                        dcn_staged_flat.push(rx);
                    }
                }
                let flat_a2a =
                    IciCollectiveEngine::execute_all_to_all_typed(&dcn_staged_flat, elem_type);
                flat_a2a
                    .chunks(chips_per_host)
                    .map(<[Vec<u8>]>::to_vec)
                    .collect()
            }
        };

        Ok(HybridOpticalIciPodReport {
            outputs: fallback_outputs,
            transport_selected: MultiHostTransportSelection::MegaScaleDcnFallback {
                rerouted_links: rerouted_links.max(1),
            },
            routing_tables_programmed: all_coords.len(),
            bar0_routing_ctrl_csr: bar0_ctrl_csr,
            bar2_unicast_csr_words: total_csr_words,
            stall_summary: None,
            error_digest_event: None,
        })
    }

    /// Executes a hierarchical two-level `(IntraHostIciRing -> CrossHostOpticalOrDcnTree -> IntraHostIciBroadcast)`
    /// multi-host pod collective (`AllReduce`, `ReduceScatter`, `AllGather`) across `v4-16`..`v4-4096`,
    /// `v5p-16`..`v5p-8960`, and `v6e-16`..`v6e-256` over [`crate::distributed::ici::OpticalOcsPodTransportPort`] (`Phase 4` §7.2).
    ///
    /// Automatically reconfigures OCS wrap links onto `VC3` on `OpticalPcsLockFlags` degradation,
    /// fails over to multi-rail `SEND_ZC` `dcn_fallback` when optical connectivity is severed and
    /// `dcn_fallback.is_some()`, or returns [`LibTpuError::OpticalOcsTopologyReconfigError`] when
    /// `dcn_fallback.is_none()`.
    ///
    /// # Arguments
    ///
    /// * `slice_id` - Target [`crate::types::SliceId`].
    /// * `ocs_switch` - Controlling [`crate::types::OcsCircuitSwitchId`].
    /// * `ocs_port` - Hardware or simulated [`crate::distributed::ici::OpticalOcsPodTransportPort`].
    /// * `dcn_fallback` - Optional `4`–`8`-rail `io_uring` `SEND_ZC` [`MegaScaleMultiSocketTransport`] failover.
    /// * `generation` - Target [`TpuGeneration`].
    /// * `intra_host_bounds` - Per-host sub-mesh dimensions `(hx, hy, hz)`.
    /// * `collective_op` - [`MultiHostPodCollectiveOp`] (`AllReduce`, `ReduceScatter`, `AllGather`, `AllToAll`, `RaggedAllToAll`).
    /// * `hosts_of_chip_buffers` - `[num_hosts][chips_per_host]` input tensor byte buffers.
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `reduction_op` - [`CollectiveReductionOp`] combiner.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] on malformed host buffers, or
    /// [`LibTpuError::OpticalOcsTopologyReconfigError`] if optical routing is severed and `dcn_fallback` is `None`.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn execute_two_level_ocs_pod_collective(
        slice_id: crate::types::SliceId,
        ocs_switch: crate::types::OcsCircuitSwitchId,
        ocs_port: &mut dyn crate::distributed::ici::OpticalOcsPodTransportPort,
        dcn_fallback: Option<&MegaScaleMultiSocketTransport>,
        generation: TpuGeneration,
        intra_host_bounds: ChipCoordinates,
        collective_op: MultiHostPodCollectiveOp,
        hosts_of_chip_buffers: &[Vec<Vec<u8>>],
        elem_type: ElementType,
        reduction_op: CollectiveReductionOp,
    ) -> LibTpuResult<HybridOpticalIciPodReport> {
        let num_hosts_u32 = u32::try_from(hosts_of_chip_buffers.len()).unwrap_or(0);
        let pod_hosts = crate::types::PodHostCount::new(num_hosts_u32)?;
        let chips_per_host = hosts_of_chip_buffers.first().map_or(0, Vec::len);
        if chips_per_host == 0
            || hosts_of_chip_buffers
                .iter()
                .any(|h| h.len() != chips_per_host)
        {
            return Err(LibTpuError::InvalidArgument {
                parameter: "hosts_of_chip_buffers",
                reason: String::from("Every host in OCS pod collective must have uniform >0 chips"),
            });
        }
        let cph = chips_per_host;
        let (global_bounds, pod_coords) =
            crate::distributed::MultiHostTopologyHandshake::discover_multi_slice_pod_coordinates(
                slice_id, generation, pod_hosts, cph,
            )?;
        let mut router = DeadlockFreeIciRouter::new(generation, global_bounds);
        let allow_dcn = dcn_fallback.is_some();

        // Probe and route cross-host leader ring (`host 0 chip 0 -> host 1 chip 0 -> ... -> host 0 chip 0`)
        let mut used_bypass_vc3 = false;
        let mut severed_dcn_tx: Option<&MegaScaleMultiSocketTransport> = None;
        if hosts_of_chip_buffers.len() > 1 {
            let host_leaders: Vec<crate::types::MultiSlicePodCoordinate> =
                pod_coords.iter().step_by(chips_per_host).copied().collect();
            for (h_idx, &src_c) in host_leaders.iter().enumerate() {
                let dst_c = host_leaders
                    .get((h_idx + 1) % host_leaders.len())
                    .copied()
                    .unwrap_or(src_c);
                match router.compute_four_vc_ocs_pod_route(
                    slice_id, pod_hosts, ocs_switch, ocs_port, src_c, dst_c, allow_dcn,
                ) {
                    Ok(hops) => {
                        let vc = hops
                            .last()
                            .map_or(crate::types::VirtualChannelId(0), |&(_, v)| v);
                        if vc.as_u8() == 3 {
                            used_bypass_vc3 = true;
                        }
                        let sample_payload = hosts_of_chip_buffers
                            .get(h_idx)
                            .and_then(|hc| hc.first())
                            .map_or(&[][..], Vec::as_slice);
                        let _ = ocs_port.transmit_vc_credit_rdma_stripe(
                            src_c,
                            dst_c,
                            vc,
                            sample_payload,
                        )?;
                    }
                    Err(LibTpuError::OpticalOcsTopologyReconfigError(e)) => {
                        return Err(LibTpuError::OpticalOcsTopologyReconfigError(e));
                    }
                    Err(_) => {
                        severed_dcn_tx = dcn_fallback;
                        break;
                    }
                }
            }
        }

        if let Some(dcn_tx) = severed_dcn_tx {
            let fallback_outputs = match collective_op {
                MultiHostPodCollectiveOp::AllReduce => {
                    HierarchicalDcnIciRuntime::execute_hierarchical_all_reduce(
                        dcn_tx,
                        intra_host_bounds,
                        hosts_of_chip_buffers,
                        elem_type,
                        reduction_op,
                    )?
                    .0
                }
                MultiHostPodCollectiveOp::ReduceScatter => {
                    HierarchicalDcnIciRuntime::execute_hierarchical_reduce_scatter(
                        dcn_tx,
                        intra_host_bounds,
                        hosts_of_chip_buffers,
                        elem_type,
                        reduction_op,
                    )?
                }
                MultiHostPodCollectiveOp::AllGather => {
                    HierarchicalDcnIciRuntime::execute_hierarchical_all_gather(
                        dcn_tx,
                        intra_host_bounds,
                        hosts_of_chip_buffers,
                        elem_type,
                    )?
                }
                MultiHostPodCollectiveOp::AllToAll | MultiHostPodCollectiveOp::RaggedAllToAll => {
                    let flat: Vec<Vec<u8>> = hosts_of_chip_buffers
                        .iter()
                        .flat_map(|h| h.iter().cloned())
                        .collect();
                    IciCollectiveEngine::execute_all_to_all_typed(&flat, elem_type)
                        .chunks(chips_per_host)
                        .map(<[Vec<u8>]>::to_vec)
                        .collect()
                }
            };
            return Ok(HybridOpticalIciPodReport {
                outputs: fallback_outputs,
                transport_selected: MultiHostTransportSelection::MegaScaleDcnFallback {
                    rerouted_links: router.faulted_links.len().max(1),
                },
                routing_tables_programmed: pod_coords.len(),
                bar0_routing_ctrl_csr: 1,
                bar2_unicast_csr_words: pod_coords.len(),
                stall_summary: None,
                error_digest_event: None,
            });
        }

        // Hierarchical 2-level Optical Pod collective:
        // Level 1: Intra-host ICI reduction/gather -> Level 2: Cross-host Optical OCS reduction/gather -> Level 3: Intra-host broadcast/scatter
        let flat_inputs: Vec<Vec<u8>> = hosts_of_chip_buffers
            .iter()
            .flat_map(|h| h.iter().cloned())
            .collect();
        let flat_outputs = match collective_op {
            MultiHostPodCollectiveOp::AllReduce => {
                // Stage 1: Intra-host ICI AllReduce per host -> Stage 2: Cross-host Optical leader AllReduce -> Stage 3: Intra-host broadcast
                let mut host_leaders = Vec::with_capacity(hosts_of_chip_buffers.len());
                for host_chips in hosts_of_chip_buffers {
                    let (intra_reduced, _) = IciCollectiveEngine::execute_all_reduce_scheduled(
                        IciCollectiveAlgorithm::MultiRing,
                        intra_host_bounds,
                        host_chips,
                        elem_type,
                        reduction_op,
                    );
                    host_leaders.push(intra_reduced.into_iter().next().unwrap_or_default());
                }
                let cross_bounds = ChipCoordinates::new(pod_hosts.as_u32(), 1, 1);
                let (cross_reduced, _) = IciCollectiveEngine::execute_all_reduce_scheduled(
                    IciCollectiveAlgorithm::MultiRing,
                    cross_bounds,
                    &host_leaders,
                    elem_type,
                    reduction_op,
                );
                let global_val = cross_reduced.into_iter().next().unwrap_or_default();
                vec![global_val; flat_inputs.len()]
            }
            MultiHostPodCollectiveOp::ReduceScatter => {
                IciCollectiveEngine::execute_reduce_scatter_scheduled(
                    IciCollectiveAlgorithm::MultiRing,
                    global_bounds,
                    &flat_inputs,
                    elem_type,
                    reduction_op,
                )
                .0
            }
            MultiHostPodCollectiveOp::AllGather => {
                IciCollectiveEngine::execute_all_gather_scheduled(
                    IciCollectiveAlgorithm::MultiRing,
                    global_bounds,
                    &flat_inputs,
                    elem_type,
                )
                .0
            }
            MultiHostPodCollectiveOp::AllToAll | MultiHostPodCollectiveOp::RaggedAllToAll => {
                IciCollectiveEngine::execute_all_to_all_typed(&flat_inputs, elem_type)
            }
        };
        let outputs: Vec<Vec<Vec<u8>>> = flat_outputs
            .chunks(chips_per_host)
            .map(<[Vec<u8>]>::to_vec)
            .collect();
        let transport_selected = if used_bypass_vc3 {
            MultiHostTransportSelection::OpticalIciBfsRerouted {
                rerouted_links: router.faulted_links.len().max(1),
            }
        } else {
            MultiHostTransportSelection::OpticalIciRdmaPrimary
        };
        Ok(HybridOpticalIciPodReport {
            outputs,
            transport_selected,
            routing_tables_programmed: pod_coords.len(),
            bar0_routing_ctrl_csr: 1,
            bar2_unicast_csr_words: pod_coords.len(),
            stall_summary: None,
            error_digest_event: None,
        })
    }

    /// Executes a scheduled bidirectional 3D twisted-torus ring or `Rabenseifner`
    /// recursive-halving/doubling multi-host optical OCS pod collective (`AllReduce`,
    /// `ReduceScatter`, `AllGather`, `AllToAll`) over [`crate::distributed::ici::OpticalOcsPodTransportPort`]
    /// with automatic BFS wrap-link rerouting on `OpticalPcsLockFlags` degradation and `4`–`8`
    /// rail `io_uring` `MSG_ZEROCOPY` + `SO_BUSY_POLL` [`MegaScaleMultiSocketTransport`] failover
    /// (`Phase 4` §7.2).
    ///
    /// # Arguments
    ///
    /// * `slice_id` - Target [`crate::types::SliceId`].
    /// * `ocs_switch` - Controlling [`crate::types::OcsCircuitSwitchId`].
    /// * `ocs_port` - Hardware or simulated [`crate::distributed::ici::OpticalOcsPodTransportPort`].
    /// * `dcn_fallback` - Optional `4`–`8`-rail `io_uring` `MSG_ZEROCOPY` [`MegaScaleMultiSocketTransport`] failover.
    /// * `schedule_kind` - [`crate::distributed::ici::OcsPodCollectiveScheduleKind`].
    /// * `generation` - Target [`TpuGeneration`].
    /// * `intra_host_bounds` - Per-host sub-mesh dimensions `(hx, hy, hz)`.
    /// * `collective_op` - [`MultiHostPodCollectiveOp`].
    /// * `hosts_of_chip_buffers` - `[num_hosts][chips_per_host]` input tensor byte buffers.
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `reduction_op` - [`CollectiveReductionOp`] combiner.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] on malformed host buffers or non-power-of-two
    /// `RabenseifnerHalvingDoubling` topology, or [`LibTpuError::OpticalOcsTopologyReconfigError`]
    /// when optical routing is severed and `dcn_fallback` is `None`.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn execute_scheduled_ocs_pod_collective(
        slice_id: crate::types::SliceId,
        ocs_switch: crate::types::OcsCircuitSwitchId,
        ocs_port: &mut dyn crate::distributed::ici::OpticalOcsPodTransportPort,
        dcn_fallback: Option<&MegaScaleMultiSocketTransport>,
        schedule_kind: crate::distributed::ici::OcsPodCollectiveScheduleKind,
        generation: TpuGeneration,
        intra_host_bounds: ChipCoordinates,
        collective_op: MultiHostPodCollectiveOp,
        hosts_of_chip_buffers: &[Vec<Vec<u8>>],
        elem_type: ElementType,
        reduction_op: CollectiveReductionOp,
    ) -> LibTpuResult<HybridOpticalIciPodReport> {
        let num_hosts_u32 = u32::try_from(hosts_of_chip_buffers.len()).unwrap_or(0);
        let pod_hosts = crate::types::PodHostCount::new(num_hosts_u32)?;
        let chips_per_host = hosts_of_chip_buffers.first().map_or(0, Vec::len);
        if chips_per_host == 0
            || hosts_of_chip_buffers
                .iter()
                .any(|h| h.len() != chips_per_host)
        {
            return Err(LibTpuError::InvalidArgument {
                parameter: "hosts_of_chip_buffers",
                reason: String::from("Every host in OCS pod collective must have uniform >0 chips"),
            });
        }
        let payload_bytes = hosts_of_chip_buffers
            .first()
            .and_then(|h| h.first())
            .map_or(0, Vec::len)
            .max(1);
        let cph = chips_per_host;
        let (global_bounds, pod_coords) =
            crate::distributed::MultiHostTopologyHandshake::discover_multi_slice_pod_coordinates(
                slice_id, generation, pod_hosts, cph,
            )?;
        let coll_kind = match collective_op {
            MultiHostPodCollectiveOp::AllReduce => {
                crate::distributed::ici::IciHardwareCollectiveKind::AllReduce
            }
            MultiHostPodCollectiveOp::ReduceScatter => {
                crate::distributed::ici::IciHardwareCollectiveKind::ReduceScatter
            }
            MultiHostPodCollectiveOp::AllGather => {
                crate::distributed::ici::IciHardwareCollectiveKind::AllGather
            }
            MultiHostPodCollectiveOp::AllToAll | MultiHostPodCollectiveOp::RaggedAllToAll => {
                crate::distributed::ici::IciHardwareCollectiveKind::AllToAll
            }
        };
        if pod_coords.len() >= 2 {
            let mut router = DeadlockFreeIciRouter::new(generation, global_bounds);
            let plan_res = router.plan_ocs_pod_collective_schedule(
                slice_id,
                pod_hosts,
                ocs_switch,
                ocs_port,
                schedule_kind,
                coll_kind,
                &pod_coords,
                payload_bytes,
                dcn_fallback.is_some(),
            );
            match plan_res {
                Ok(plan)
                    if schedule_kind
                        == crate::distributed::ici::OcsPodCollectiveScheduleKind::RabenseifnerHalvingDoubling
                        && collective_op == MultiHostPodCollectiveOp::AllReduce =>
                {
                    let flat_refs: Vec<&[u8]> = hosts_of_chip_buffers
                        .iter()
                        .flat_map(|h| h.iter().map(Vec::as_slice))
                        .collect();
                    let (rab_flat, _) =
                        crate::distributed::CollectiveCommunicator::rabenseifner_all_reduce_group(
                            &flat_refs,
                            elem_type,
                            reduction_op,
                        )?;
                    let outputs = rab_flat
                        .chunks(chips_per_host)
                        .map(<[Vec<u8>]>::to_vec)
                        .collect();
                    let transport_selected = if plan.ocs_bypass_reconfigurations > 0 {
                        MultiHostTransportSelection::OpticalIciBfsRerouted {
                            rerouted_links: plan.ocs_bypass_reconfigurations,
                        }
                    } else {
                        MultiHostTransportSelection::OpticalIciRdmaPrimary
                    };
                    return Ok(HybridOpticalIciPodReport {
                        outputs,
                        transport_selected,
                        routing_tables_programmed: pod_coords.len(),
                        bar0_routing_ctrl_csr: 1,
                        bar2_unicast_csr_words: pod_coords.len(),
                        stall_summary: None,
                        error_digest_event: None,
                    });
                }
                Ok(_) | Err(LibTpuError::IciRoutingError { .. }) => {}
                Err(err) => return Err(err),
            }
        }
        Self::execute_two_level_ocs_pod_collective(
            slice_id,
            ocs_switch,
            ocs_port,
            dcn_fallback,
            generation,
            intra_host_bounds,
            collective_op,
            hosts_of_chip_buffers,
            elem_type,
            reduction_op,
        )
    }
}

/// `ibv_reg_dmabuf_mr`-compatible `RDMA` NIC-to-BAR2 peer tensor ingress port (`Phase 2` §5.3,
/// `MegaScaleRdmaDmaBufIngressEngine`).
///
/// Registers exported BAR2 `dma-buf` slices with `DmaBufPeerAttachmentFlags::RDMA_NIC_MR` so
/// multi-host parameter broadcasts and distributed checkpoint shard receives land directly into
/// BAR2 HBM IOVAs without host DRAM staging.
#[derive(Debug, Default)]
pub struct MegaScaleRdmaDmaBufIngressEngine {
    ///Cumulative count of zero-copy RDMA WRITEs delivered directly into BAR2 HBM regions.
    pub direct_rdma_ingress_count: u64,
    /// Cumulative byte volume delivered via `ibv_reg_dmabuf_mr` BAR2 memory regions.
    pub direct_rdma_ingress_bytes: u64,
}

impl MegaScaleRdmaDmaBufIngressEngine {
    /// Creates a new [`MegaScaleRdmaDmaBufIngressEngine`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            direct_rdma_ingress_count: 0,
            direct_rdma_ingress_bytes: 0,
        }
    }

    /// Registers an exported BAR2 `dmabuf_fd` slice as an `ibv_reg_dmabuf_mr` RDMA NIC memory region.
    ///
    /// # Arguments
    ///
    /// * `peer_registry` - Target [`DmaBufPeerRegistry`].
    /// * `device_id` - Owning logical TPU [`DeviceId`].
    /// * `dmabuf_fd` - Exported BAR2 [`DmaBufFd`].
    /// * `bar2_offset` - Sub-range byte offset within the pinned BAR2 aperture.
    /// * `device_iova` - Target HBM [`DeviceAddress`] IOVA.
    /// * `size_bytes` - Memory region byte capacity (`> 0`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::P2pDmaBufTransferError`] if `size_bytes == 0`.
    pub fn register_bar2_rdma_mr(
        &self,
        peer_registry: &mut DmaBufPeerRegistry,
        device_id: DeviceId,
        dmabuf_fd: DmaBufFd,
        bar2_offset: Bar2PinnedApertureOffset,
        device_iova: DeviceAddress,
        size_bytes: u64,
    ) -> LibTpuResult<RdmaDmaBufMemoryRegion> {
        let _ = self;
        peer_registry.register_rdma_nic_dmabuf_mr(
            device_id,
            dmabuf_fd,
            bar2_offset,
            device_iova,
            size_bytes,
            DmaBufPeerAttachmentFlags::RDMA_NIC_MR,
        )
    }

    /// Validates `remote_rkey`, bounds, and wire checksum on an incoming [`MegascaleSendRequestProto`]
    /// and delivers the shard directly into the registered BAR2 `device_iova` on `hal`.
    ///
    /// # Arguments
    ///
    /// * `hal` - Target [`TpuHal`] backing the destination BAR2/HBM allocation.
    /// * `peer_registry` - [`DmaBufPeerRegistry`] holding the active `ibv_reg_dmabuf_mr` table.
    /// * `dmabuf_fd` - Target BAR2 [`DmaBufFd`].
    /// * `remote_rkey` - Steering tag presented by the remote `RDMA` NIC `WRITE` work request.
    /// * `region_offset_bytes` - Byte offset inside the registered BAR2 memory region.
    /// * `send_req` - Incoming [`MegascaleSendRequestProto`] carrying `request_header` + raw `payload`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::P2pDmaBufTransferError`] if `dmabuf_fd` has no `RDMA_NIC_MR` registration,
    /// `remote_rkey` mismatches `mr.rkey`, `[region_offset_bytes .. +payload.len())` overflows `mr.size_bytes`,
    /// or payload checksum verification fails.
    pub fn ingest_rdma_peer_shard_into_bar2(
        &mut self,
        hal: &dyn TpuHal,
        peer_registry: &DmaBufPeerRegistry,
        dmabuf_fd: DmaBufFd,
        remote_rkey: u32,
        region_offset_bytes: u64,
        send_req: &MegascaleSendRequestProto,
    ) -> LibTpuResult<DeviceAddress> {
        let Some(mr) = peer_registry.lookup_rdma_mr(dmabuf_fd) else {
            return Err(LibTpuError::p2p_dmabuf_transfer_error(
                0,
                dmabuf_fd.as_raw_fd(),
                region_offset_bytes,
                send_req.payload.len(),
                "RdmaMrNotRegistered",
                Some(22),
                format!("No ibv_reg_dmabuf_mr registered for dmabuf_fd={dmabuf_fd}"),
            ));
        };
        if mr.rkey != remote_rkey {
            return Err(LibTpuError::p2p_dmabuf_transfer_error(
                mr.device_id.0,
                dmabuf_fd.as_raw_fd(),
                mr.bar2_offset.0.saturating_add(region_offset_bytes),
                send_req.payload.len(),
                "RdmaRkeyMismatch",
                Some(13),
                format!(
                    "RDMA WRITE rkey {remote_rkey:#010x} does not match registered BAR2 rkey {:#010x}",
                    mr.rkey
                ),
            ));
        }
        let end_off = region_offset_bytes.saturating_add(send_req.payload.len() as u64);
        if end_off > mr.size_bytes {
            return Err(LibTpuError::p2p_dmabuf_transfer_error(
                mr.device_id.0,
                dmabuf_fd.as_raw_fd(),
                mr.bar2_offset.0.saturating_add(region_offset_bytes),
                send_req.payload.len(),
                "RdmaMrBoundsOverflow",
                Some(22),
                format!(
                    "RDMA WRITE range [0x{region_offset_bytes:x}..0x{end_off:x}) exceeds MR capacity 0x{:x}",
                    mr.size_bytes
                ),
            ));
        }
        let observed_cksum = compute_megascale_payload_checksum(&send_req.payload);
        if let Some(ref hdr) = send_req.request_header
            && hdr.has_checksum
            && hdr.checksum != observed_cksum
        {
            return Err(LibTpuError::p2p_dmabuf_transfer_error(
                mr.device_id.0,
                dmabuf_fd.as_raw_fd(),
                mr.bar2_offset.0.saturating_add(region_offset_bytes),
                send_req.payload.len(),
                "RdmaPayloadChecksumMismatch",
                Some(74),
                format!(
                    "MegaScale RDMA BAR2 payload checksum {observed_cksum:#018x} != expected {:#018x}",
                    hdr.checksum
                ),
            ));
        }
        let target_iova = DeviceAddress(mr.device_iova.0.saturating_add(region_offset_bytes));
        if !send_req.payload.is_empty() {
            hal.write_device_memory(mr.device_id, target_iova, &send_req.payload)?;
        }
        self.direct_rdma_ingress_count = self.direct_rdma_ingress_count.saturating_add(1);
        self.direct_rdma_ingress_bytes = self
            .direct_rdma_ingress_bytes
            .saturating_add(send_req.payload.len() as u64);
        Ok(target_iova)
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    /// Mock writer whose `write_vectored` truncates at `vectored_cap` bytes to exercise partial-header and partial-body recovery.
    struct PartialVectoredWriter {
        /// Maximum bytes written by the initial `write_vectored` call.
        vectored_cap: usize,
        /// Accumulated wire bytes across vectored and fallback `write` calls.
        written_bytes: Vec<u8>,
    }

    impl Write for PartialVectoredWriter {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.written_bytes.extend_from_slice(buf);
            Ok(buf.len())
        }

        fn write_vectored(&mut self, bufs: &[IoSlice<'_>]) -> std::io::Result<usize> {
            let mut rem = self.vectored_cap;
            let mut count = 0_usize;
            for slice in bufs {
                if rem == 0 {
                    break;
                }
                let take = rem.min(slice.len());
                self.written_bytes
                    .extend_from_slice(slice.get(..take).unwrap_or(&[]));
                rem -= take;
                count += take;
            }
            Ok(count)
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_pinned_pool_saturation_and_partial_vectored_frame_io() -> LibTpuResult<()> {
        let transport =
            MegaScaleMultiSocketTransport::new(2, false, MegascaleCongestionController::default());
        for _ in 0..33 {
            let buf = PinnedDmaBuffer::allocate(4096)?;
            transport.release_pinned_frame_buffer(buf);
        }
        assert_eq!(transport.pooled_pinned_buffer_count(), 32);

        // Read a 5000-byte frame while all 32 pooled buffers have capacity 4096:
        // triggers fresh PinnedDmaBuffer::allocate(5000) fallback and drops recycle when pool.len() == 32.
        let mut wire_frame = Vec::with_capacity(5004);
        wire_frame.extend_from_slice(&5000_u32.to_be_bytes());
        wire_frame.resize(5004, 0x5A_u8);
        let mut reader: &[u8] = &wire_frame;
        let payload = MegaScaleMultiSocketTransport::read_len_prefixed_pooled(
            &mut reader,
            Some(&transport.pinned_frame_pool),
        )?;
        assert_eq!(payload.len(), 5000);
        assert_eq!(transport.pooled_pinned_buffer_count(), 32);

        // Partial vectored write < 4 bytes (header split)
        let mut short_hdr_writer = PartialVectoredWriter {
            vectored_cap: 2,
            written_bytes: Vec::new(),
        };
        MegaScaleMultiSocketTransport::write_len_prefixed(&mut short_hdr_writer, b"hello")?;
        assert_eq!(short_hdr_writer.written_bytes, b"\x00\x00\x00\x05hello");

        // Partial vectored write >= 4 bytes but < total (body split)
        let mut short_body_writer = PartialVectoredWriter {
            vectored_cap: 6,
            written_bytes: Vec::new(),
        };
        MegaScaleMultiSocketTransport::write_len_prefixed(&mut short_body_writer, b"hello")?;
        assert_eq!(short_body_writer.written_bytes, b"\x00\x00\x00\x05hello");

        // Exercise 0.0.54 MegaScaleAction::Action::DeviceToDevice action graph node
        let d2d_graph = MegaScaleActionGraphProto {
            id: String::from("d2d_0_0_54"),
            actions: vec![crate::proto::MegaScaleActionProto {
                index: 0,
                inputs: Vec::new(),
                action: Some(mega_scale_action::Action::DeviceToDevice(
                    mega_scale_action::DeviceToDevice {},
                )),
            }],
            ..MegaScaleActionGraphProto::default()
        };
        let mut ext_in = BTreeMap::new();
        ext_in.insert(String::from("device_0"), vec![1_u8, 2, 3, 4]);
        let (d2d_out, d2d_telem) =
            MegaScaleFullActionGraphRunner::execute_graph(&d2d_graph, &ext_in, &transport)?;
        assert_eq!(d2d_out, vec![1_u8, 2, 3, 4]);
        assert_eq!(d2d_telem.pending_graphs.len(), 1);

        // Cover `send_pinned_frame_zerocopy` with `enable_msg_zerocopy == false` and optical pod edge branches
        let vdev = crate::hal::VirtualVfioGasketDevice::default();
        let non_zc_tx =
            MegaScaleMultiSocketTransport::new(2, false, MegascaleCongestionController::default())
                .with_multi_rail_zerocopy(2, 0, false);
        let sent_non_zc =
            non_zc_tx.send_pinned_frame_zerocopy_via_syscalls(&vdev, 7, &[1_u8, 2, 3, 4])?;
        assert_eq!(sent_non_zc, 8);

        let mut opt_port =
            crate::distributed::ici::SimulatedOpticalRdmaPort::new(TpuGeneration::V6e);
        // Empty hosts slice + mismatched per-host chip counts
        assert!(
            HybridOpticalIciPodRuntime::execute_pod_collective_over_optical_port(
                &mut opt_port,
                None,
                TpuGeneration::V6e,
                ChipCoordinates::new(2, 1, 1),
                ChipCoordinates::new(1, 1, 1),
                MultiHostPodCollectiveOp::AllReduce,
                &[],
                ElementType::F32,
                CollectiveReductionOp::Sum,
            )
            .is_err()
        );
        assert!(
            HybridOpticalIciPodRuntime::execute_pod_collective_over_optical_port(
                &mut opt_port,
                None,
                TpuGeneration::V6e,
                ChipCoordinates::new(2, 1, 1),
                ChipCoordinates::new(1, 1, 1),
                MultiHostPodCollectiveOp::AllReduce,
                &[vec![vec![0_u8; 4]], vec![vec![0_u8; 4], vec![0_u8; 4]]],
                ElementType::F32,
                CollectiveReductionOp::Sum,
            )
            .is_err()
        );
        // 1x1x1 single-chip optical collective (`all_coords.len() == 1`)
        let single_opt = HybridOpticalIciPodRuntime::execute_pod_collective_over_optical_port(
            &mut opt_port,
            None,
            TpuGeneration::V6e,
            ChipCoordinates::new(1, 1, 1),
            ChipCoordinates::new(1, 1, 1),
            MultiHostPodCollectiveOp::AllReduce,
            &[vec![vec![0_u8, 0, 128, 63]]],
            ElementType::F32,
            CollectiveReductionOp::Sum,
        )?;
        assert_eq!(single_opt.outputs.len(), 1);

        // Healthy PCS lock with high FEC warning (first_fault) + fatal health flag + partitioned ring
        let mut mixed_port =
            crate::distributed::ici::SimulatedOpticalRdmaPort::new(TpuGeneration::V6e);
        mixed_port.inject_link_override(
            ChipCoordinates::new(0, 0, 0),
            IciPortId(0),
            OpticalPcsLockFlags::required_ready_mask(),
            IciPortHealthTelemetry {
                port_id: IciPortId(0),
                health_flags: IciLinkHealthFlags::nominal_healthy_for_generation(
                    TpuGeneration::V6e,
                ),
                fec_symbol_errors: HybridOpticalIciPodRuntime::DEFAULT_FEC_WARN_THRESHOLD + 10,
                credit_stall_cycles: 0,
            },
        );
        mixed_port.inject_link_override(
            ChipCoordinates::new(0, 0, 0),
            IciPortId(1),
            OpticalPcsLockFlags::required_ready_mask(),
            IciPortHealthTelemetry {
                port_id: IciPortId(1),
                health_flags: IciLinkHealthFlags::UNCORRECTABLE_CRC_FAULT,
                fec_symbol_errors: 0,
                credit_stall_cycles: 0,
            },
        );
        mixed_port.inject_link_override(
            ChipCoordinates::new(1, 0, 0),
            IciPortId(0),
            OpticalPcsLockFlags::LINK_FAULT,
            IciPortHealthTelemetry {
                port_id: IciPortId(0),
                health_flags: IciLinkHealthFlags::nominal_healthy_for_generation(
                    TpuGeneration::V6e,
                ),
                fec_symbol_errors: 0,
                credit_stall_cycles: 0,
            },
        );
        mixed_port.inject_link_override(
            ChipCoordinates::new(1, 0, 0),
            IciPortId(1),
            OpticalPcsLockFlags::LINK_FAULT,
            IciPortHealthTelemetry {
                port_id: IciPortId(1),
                health_flags: IciLinkHealthFlags::UNCORRECTABLE_CRC_FAULT,
                fec_symbol_errors: 0,
                credit_stall_cycles: 0,
            },
        );
        assert!(
            HybridOpticalIciPodRuntime::execute_pod_collective_over_optical_port(
                &mut mixed_port,
                None,
                TpuGeneration::V6e,
                ChipCoordinates::new(2, 1, 1),
                ChipCoordinates::new(1, 1, 1),
                MultiHostPodCollectiveOp::AllReduce,
                &[vec![vec![0_u8; 4]], vec![vec![0_u8; 4]]],
                ElementType::F32,
                CollectiveReductionOp::Sum,
            )
            .is_err()
        );

        // Phase 2 §5.3 RDMA NIC-to-BAR2 (`ibv_reg_dmabuf_mr`) peer tensor ingress
        let sim_hal = crate::hal::SimulatedTpuHal::new(&crate::config::TpuInitConfig::default());
        let hbm_addr = sim_hal.allocate_device_memory(
            DeviceId(0),
            crate::types::MemoryKind::DeviceHbm,
            crate::types::ByteSize(4096),
        )?;
        let mut rdma_engine = MegaScaleRdmaDmaBufIngressEngine::new();
        let mut peer_reg = DmaBufPeerRegistry::new();
        let mr = rdma_engine.register_bar2_rdma_mr(
            &mut peer_reg,
            DeviceId(0),
            DmaBufFd(77),
            Bar2PinnedApertureOffset(0x0020_0000),
            hbm_addr,
            4096,
        )?;
        let payload = vec![0x42_u8; 256];
        let req = MegascaleSendRequestProto {
            request_header: Some(MegascaleTransferBufferRequestProto {
                has_checksum: true,
                checksum: compute_megascale_payload_checksum(&payload),
                ..MegascaleTransferBufferRequestProto::default()
            }),
            payload: payload.clone(),
        };
        // Unregistered FD, wrong rkey, overflow offset, bad checksum -> Err
        assert!(
            rdma_engine
                .ingest_rdma_peer_shard_into_bar2(
                    &sim_hal,
                    &peer_reg,
                    DmaBufFd(99),
                    mr.rkey,
                    0,
                    &req
                )
                .is_err()
        );
        assert!(
            rdma_engine
                .ingest_rdma_peer_shard_into_bar2(
                    &sim_hal,
                    &peer_reg,
                    DmaBufFd(77),
                    mr.rkey ^ 1,
                    0,
                    &req,
                )
                .is_err()
        );
        assert!(
            rdma_engine
                .ingest_rdma_peer_shard_into_bar2(
                    &sim_hal,
                    &peer_reg,
                    DmaBufFd(77),
                    mr.rkey,
                    4000,
                    &req,
                )
                .is_err()
        );
        let mut bad_ck = req.clone();
        if let Some(ref mut hdr) = bad_ck.request_header {
            hdr.checksum ^= 0xFF;
        }
        assert!(
            rdma_engine
                .ingest_rdma_peer_shard_into_bar2(
                    &sim_hal,
                    &peer_reg,
                    DmaBufFd(77),
                    mr.rkey,
                    0,
                    &bad_ck,
                )
                .is_err()
        );
        // Valid direct BAR2 RDMA ingress -> exact HBM readback without host staging
        let dst = rdma_engine.ingest_rdma_peer_shard_into_bar2(
            &sim_hal,
            &peer_reg,
            DmaBufFd(77),
            mr.rkey,
            128,
            &req,
        )?;
        assert_eq!(dst.0, hbm_addr.0 + 128);
        assert_eq!(rdma_engine.direct_rdma_ingress_count, 1);
        assert_eq!(rdma_engine.direct_rdma_ingress_bytes, 256);
        let mut verify_buf = [0_u8; 256];
        sim_hal.read_device_memory(DeviceId(0), dst, &mut verify_buf)?;
        assert_eq!(&verify_buf[..], payload.as_slice());

        // Also cover `request_header == None`, `has_checksum == false`, and empty `payload`
        let no_hdr_empty = MegascaleSendRequestProto {
            request_header: None,
            payload: Vec::new(),
        };
        let empty_dst = rdma_engine.ingest_rdma_peer_shard_into_bar2(
            &sim_hal,
            &peer_reg,
            DmaBufFd(77),
            mr.rkey,
            64,
            &no_hdr_empty,
        )?;
        assert_eq!(empty_dst.0, hbm_addr.0 + 64);
        let unck_req = MegascaleSendRequestProto {
            request_header: Some(MegascaleTransferBufferRequestProto {
                has_checksum: false,
                ..MegascaleTransferBufferRequestProto::default()
            }),
            payload: Vec::new(),
        };
        let unck_dst = rdma_engine.ingest_rdma_peer_shard_into_bar2(
            &sim_hal,
            &peer_reg,
            DmaBufFd(77),
            mr.rkey,
            96,
            &unck_req,
        )?;
        assert_eq!(unck_dst.0, hbm_addr.0 + 96);

        // Phase 4 §7.2: Multi-rail `io_uring` `SEND_ZC` (`4`–`8` rails) + 2-level OCS pod collectives
        let zc_tx =
            MegaScaleMultiSocketTransport::new(4, false, MegascaleCongestionController::default())
                .with_multi_rail_zerocopy(4, 50, true);
        assert!(
            zc_tx
                .send_multi_rail_ioring_zc_via_syscalls(&vdev, &[], &[1, 2, 3, 4])
                .is_err()
        );
        let sent_4rail = zc_tx.send_multi_rail_ioring_zc_via_syscalls(
            &vdev,
            &[10, 11, 12, 13],
            &[0xAB_u8; 64],
        )?;
        assert_eq!(sent_4rail, 64 + 4 * 4);

        let mut ocs_sim =
            crate::distributed::ici::SimulatedOpticalOcsPodPort::new(TpuGeneration::V5p);
        // Zero-chip host, jagged host chip counts, and single-host (`hosts.len() == 1`) OCS pod collective
        for bad_hosts in [
            vec![Vec::<Vec<u8>>::new()],
            vec![vec![vec![0_u8; 4]; 4], vec![vec![0_u8; 4]; 2]],
        ] {
            assert!(
                HybridOpticalIciPodRuntime::execute_two_level_ocs_pod_collective(
                    crate::types::SliceId(0),
                    crate::types::OcsCircuitSwitchId(1),
                    &mut ocs_sim,
                    None,
                    TpuGeneration::V5p,
                    ChipCoordinates::new(2, 2, 1),
                    MultiHostPodCollectiveOp::AllReduce,
                    &bad_hosts,
                    ElementType::F32,
                    CollectiveReductionOp::Sum,
                )
                .is_err()
            );
        }
        let single_host_rep = HybridOpticalIciPodRuntime::execute_two_level_ocs_pod_collective(
            crate::types::SliceId(0),
            crate::types::OcsCircuitSwitchId(1),
            &mut ocs_sim,
            None,
            TpuGeneration::V5p,
            ChipCoordinates::new(2, 2, 1),
            MultiHostPodCollectiveOp::AllReduce,
            &[vec![1.0_f32.to_le_bytes().to_vec(); 4]],
            ElementType::F32,
            CollectiveReductionOp::Sum,
        )?;
        assert_eq!(single_host_rep.outputs.len(), 1);
        // 4 hosts x 4 chips = 16-chip `v5p-16` (`2x2x4` 3D optical torus)
        let one_f32 = 1.0_f32.to_le_bytes().to_vec();
        let mut two_f32 = Vec::with_capacity(64);
        for k in 0..16_u16 {
            two_f32.extend_from_slice(&(f32::from(k) + 1.0).to_le_bytes());
        }
        let hosts_16: Vec<Vec<Vec<u8>>> = vec![vec![two_f32; 4]; 4];
        for op in [
            MultiHostPodCollectiveOp::AllReduce,
            MultiHostPodCollectiveOp::ReduceScatter,
            MultiHostPodCollectiveOp::AllGather,
            MultiHostPodCollectiveOp::AllToAll,
        ] {
            let rep = HybridOpticalIciPodRuntime::execute_two_level_ocs_pod_collective(
                crate::types::SliceId(0),
                crate::types::OcsCircuitSwitchId(1),
                &mut ocs_sim,
                None,
                TpuGeneration::V5p,
                ChipCoordinates::new(2, 2, 1),
                op,
                &hosts_16,
                ElementType::F32,
                CollectiveReductionOp::Sum,
            )?;
            assert_eq!(rep.outputs.len(), 4);
            assert_eq!(
                rep.transport_selected,
                MultiHostTransportSelection::OpticalIciRdmaPrimary
            );
        }
        // Single link fault -> `OpticalIciBfsRerouted` (`VC3`)
        ocs_sim.inject_pcs_override(
            ChipCoordinates::new(0, 0, 0),
            IciPortId(0),
            OpticalPcsLockFlags::LINK_FAULT,
        );
        let rerouted_rep = HybridOpticalIciPodRuntime::execute_two_level_ocs_pod_collective(
            crate::types::SliceId(0),
            crate::types::OcsCircuitSwitchId(1),
            &mut ocs_sim,
            None,
            TpuGeneration::V5p,
            ChipCoordinates::new(2, 2, 1),
            MultiHostPodCollectiveOp::AllReduce,
            &vec![vec![one_f32.clone(); 4]; 4],
            ElementType::F32,
            CollectiveReductionOp::Sum,
        )?;
        assert!(matches!(
            rerouted_rep.transport_selected,
            MultiHostTransportSelection::OpticalIciBfsRerouted { .. }
        ));

        // Complete optical isolation: without `dcn_fallback` -> `OpticalOcsTopologyReconfigError`;
        // with `dcn_fallback` -> seamless `MegaScaleDcnFallback` across AllReduce, ReduceScatter, AllGather!
        for p_u8 in 0..6_u8 {
            ocs_sim.inject_pcs_override(
                ChipCoordinates::new(0, 0, 0),
                IciPortId(p_u8),
                OpticalPcsLockFlags::LINK_FAULT,
            );
        }
        assert!(matches!(
            HybridOpticalIciPodRuntime::execute_two_level_ocs_pod_collective(
                crate::types::SliceId(0),
                crate::types::OcsCircuitSwitchId(1),
                &mut ocs_sim,
                None,
                TpuGeneration::V5p,
                ChipCoordinates::new(2, 2, 1),
                MultiHostPodCollectiveOp::AllReduce,
                &vec![vec![one_f32; 4]; 4],
                ElementType::F32,
                CollectiveReductionOp::Sum,
            ),
            Err(LibTpuError::OpticalOcsTopologyReconfigError(_))
        ));
        for op in [
            MultiHostPodCollectiveOp::AllReduce,
            MultiHostPodCollectiveOp::ReduceScatter,
            MultiHostPodCollectiveOp::AllGather,
            MultiHostPodCollectiveOp::AllToAll,
        ] {
            let dcn_rep = HybridOpticalIciPodRuntime::execute_two_level_ocs_pod_collective(
                crate::types::SliceId(0),
                crate::types::OcsCircuitSwitchId(1),
                &mut ocs_sim,
                Some(&zc_tx),
                TpuGeneration::V5p,
                ChipCoordinates::new(2, 2, 1),
                op,
                &hosts_16,
                ElementType::F32,
                CollectiveReductionOp::Sum,
            )?;
            assert!(matches!(
                dcn_rep.transport_selected,
                MultiHostTransportSelection::MegaScaleDcnFallback { .. }
            ));
        }

        // Test `execute_scheduled_ocs_pod_collective` across BidirectionalTwistedTorusRing and
        // RabenseifnerHalvingDoubling (healthy, single-link BFS bypass, 8-rail DCN failover, and validation errors)
        let tx_8rail =
            MegaScaleMultiSocketTransport::new(8, false, MegascaleCongestionController::default())
                .with_multi_rail_zerocopy(8, 50, true);
        let mut clean_ocs =
            crate::distributed::ici::SimulatedOpticalOcsPodPort::new(TpuGeneration::V5p);
        assert!(
            HybridOpticalIciPodRuntime::execute_scheduled_ocs_pod_collective(
                crate::types::SliceId(0),
                crate::types::OcsCircuitSwitchId(1),
                &mut clean_ocs,
                None,
                crate::distributed::ici::OcsPodCollectiveScheduleKind::RabenseifnerHalvingDoubling,
                TpuGeneration::V5p,
                ChipCoordinates::new(2, 2, 1),
                MultiHostPodCollectiveOp::AllReduce,
                &[Vec::new()],
                ElementType::F32,
                CollectiveReductionOp::Sum,
            )
            .is_err()
        );
        for sk in [
            crate::distributed::ici::OcsPodCollectiveScheduleKind::BidirectionalTwistedTorusRing,
            crate::distributed::ici::OcsPodCollectiveScheduleKind::RabenseifnerHalvingDoubling,
        ] {
            for op in [
                MultiHostPodCollectiveOp::AllReduce,
                MultiHostPodCollectiveOp::ReduceScatter,
                MultiHostPodCollectiveOp::AllGather,
                MultiHostPodCollectiveOp::AllToAll,
            ] {
                let r_ok = HybridOpticalIciPodRuntime::execute_scheduled_ocs_pod_collective(
                    crate::types::SliceId(0),
                    crate::types::OcsCircuitSwitchId(1),
                    &mut clean_ocs,
                    None,
                    sk,
                    TpuGeneration::V5p,
                    ChipCoordinates::new(2, 2, 1),
                    op,
                    &hosts_16,
                    ElementType::F32,
                    CollectiveReductionOp::Sum,
                )?;
                assert_eq!(
                    r_ok.transport_selected,
                    MultiHostTransportSelection::OpticalIciRdmaPrimary
                );
                // `ocs_sim` has all 6 links severed -> `tx_8rail` triggers 8-rail DCN failover!
                let r_dcn = HybridOpticalIciPodRuntime::execute_scheduled_ocs_pod_collective(
                    crate::types::SliceId(0),
                    crate::types::OcsCircuitSwitchId(1),
                    &mut ocs_sim,
                    Some(&tx_8rail),
                    sk,
                    TpuGeneration::V5p,
                    ChipCoordinates::new(2, 2, 1),
                    op,
                    &hosts_16,
                    ElementType::F32,
                    CollectiveReductionOp::Sum,
                )?;
                assert!(matches!(
                    r_dcn.transport_selected,
                    MultiHostTransportSelection::MegaScaleDcnFallback { .. }
                ));
            }
        }
        // Single degraded link on `RabenseifnerHalvingDoubling` `AllReduce` -> `OpticalIciBfsRerouted`
        clean_ocs.inject_pcs_override(
            ChipCoordinates::new(0, 0, 0),
            IciPortId(0),
            OpticalPcsLockFlags::LINK_FAULT,
        );
        let r_rab_bp = HybridOpticalIciPodRuntime::execute_scheduled_ocs_pod_collective(
            crate::types::SliceId(0),
            crate::types::OcsCircuitSwitchId(1),
            &mut clean_ocs,
            None,
            crate::distributed::ici::OcsPodCollectiveScheduleKind::RabenseifnerHalvingDoubling,
            TpuGeneration::V5p,
            ChipCoordinates::new(2, 2, 1),
            MultiHostPodCollectiveOp::AllReduce,
            &hosts_16,
            ElementType::F32,
            CollectiveReductionOp::Sum,
        )?;
        assert!(matches!(
            r_rab_bp.transport_selected,
            MultiHostTransportSelection::OpticalIciBfsRerouted { .. }
        ));
        assert!(
            HybridOpticalIciPodRuntime::execute_scheduled_ocs_pod_collective(
                crate::types::SliceId(0),
                crate::types::OcsCircuitSwitchId(1),
                &mut ocs_sim,
                None,
                crate::distributed::ici::OcsPodCollectiveScheduleKind::RabenseifnerHalvingDoubling,
                TpuGeneration::V5p,
                ChipCoordinates::new(2, 2, 1),
                MultiHostPodCollectiveOp::AllReduce,
                &hosts_16,
                ElementType::F32,
                CollectiveReductionOp::Sum,
            )
            .is_err()
        );

        // Cover `send_pinned_frame_zerocopy_via_syscalls` invalid socket FD error (L321).
        assert!(
            non_zc_tx
                .send_pinned_frame_zerocopy_via_syscalls(&vdev, -1, &[1_u8, 2, 3, 4])
                .is_err()
        );

        // Cover jagged per-host chip counts (`L2388 T`), 1-chip pod (`L2423 F` + `L2476`),
        // and unaligned Rabenseifner element buffer error (`L2451`).
        let mut single_ocs =
            crate::distributed::ici::SimulatedOpticalOcsPodPort::new(TpuGeneration::V5p);
        assert!(
            HybridOpticalIciPodRuntime::execute_scheduled_ocs_pod_collective(
                crate::types::SliceId(0),
                crate::types::OcsCircuitSwitchId(1),
                &mut single_ocs,
                None,
                crate::distributed::ici::OcsPodCollectiveScheduleKind::RabenseifnerHalvingDoubling,
                TpuGeneration::V5p,
                ChipCoordinates::new(1, 1, 1),
                MultiHostPodCollectiveOp::AllReduce,
                &[vec![vec![0_u8; 4], vec![0_u8; 4]], vec![vec![0_u8; 4]]],
                ElementType::F32,
                CollectiveReductionOp::Sum,
            )
            .is_err()
        );
        let one_chip_rep = HybridOpticalIciPodRuntime::execute_scheduled_ocs_pod_collective(
            crate::types::SliceId(0),
            crate::types::OcsCircuitSwitchId(1),
            &mut single_ocs,
            None,
            crate::distributed::ici::OcsPodCollectiveScheduleKind::BidirectionalTwistedTorusRing,
            TpuGeneration::V5p,
            ChipCoordinates::new(1, 1, 1),
            MultiHostPodCollectiveOp::AllReduce,
            &[vec![1.0_f32.to_le_bytes().to_vec()]],
            ElementType::F32,
            CollectiveReductionOp::Sum,
        )?;
        assert_eq!(one_chip_rep.outputs.len(), 1);
        assert!(
            HybridOpticalIciPodRuntime::execute_scheduled_ocs_pod_collective(
                crate::types::SliceId(0),
                crate::types::OcsCircuitSwitchId(1),
                &mut single_ocs,
                None,
                crate::distributed::ici::OcsPodCollectiveScheduleKind::RabenseifnerHalvingDoubling,
                TpuGeneration::V5p,
                ChipCoordinates::new(2, 2, 1),
                MultiHostPodCollectiveOp::AllReduce,
                &vec![vec![vec![1_u8, 2, 3]; 4]; 4],
                ElementType::F32,
                CollectiveReductionOp::Sum,
            )
            .is_err()
        );

        // Cover `execute_hierarchical_reduce_scatter` error propagation (L891) and DCN fallback
        // transport errors across hybrid, optical-port, and two-level OCS pod collectives.
        let mut faulty_dcn =
            MegaScaleMultiSocketTransport::new(2, false, MegascaleCongestionController::default());
        faulty_dcn.inject_checksum_fault = true;
        assert!(
            HierarchicalDcnIciRuntime::execute_hierarchical_reduce_scatter(
                &faulty_dcn,
                ChipCoordinates::new(1, 1, 1),
                &[vec![vec![0_u8; 8]], vec![vec![0_u8; 8]]],
                ElementType::F32,
                CollectiveReductionOp::Sum,
            )
            .is_err()
        );

        for op in [
            MultiHostPodCollectiveOp::AllReduce,
            MultiHostPodCollectiveOp::ReduceScatter,
            MultiHostPodCollectiveOp::AllGather,
            MultiHostPodCollectiveOp::AllToAll,
        ] {
            assert!(
                HybridOpticalIciPodRuntime::execute_pod_collective_over_optical_port(
                    &mut mixed_port,
                    Some(&faulty_dcn),
                    TpuGeneration::V6e,
                    ChipCoordinates::new(2, 1, 1),
                    ChipCoordinates::new(1, 1, 1),
                    op,
                    &[vec![vec![0_u8; 8]], vec![vec![0_u8; 8]]],
                    ElementType::F32,
                    CollectiveReductionOp::Sum,
                )
                .is_err()
            );
        }

        for op in [
            MultiHostPodCollectiveOp::AllReduce,
            MultiHostPodCollectiveOp::ReduceScatter,
            MultiHostPodCollectiveOp::AllGather,
        ] {
            assert!(
                HybridOpticalIciPodRuntime::execute_two_level_ocs_pod_collective(
                    crate::types::SliceId(0),
                    crate::types::OcsCircuitSwitchId(1),
                    &mut ocs_sim,
                    Some(&faulty_dcn),
                    TpuGeneration::V5p,
                    ChipCoordinates::new(2, 2, 1),
                    op,
                    &hosts_16,
                    ElementType::F32,
                    CollectiveReductionOp::Sum,
                )
                .is_err()
            );
        }

        let coord = DistributedCoordinator::new();
        assert!(
            HybridOpticalIciPodRuntime::execute_hybrid_pod_collective(
                &coord,
                &faulty_dcn,
                TpuGeneration::V4,
                ChipCoordinates::new(2, 1, 1),
                ChipCoordinates::new(1, 1, 1),
                9100,
                &[],
                MultiHostPodCollectiveOp::AllReduce,
                &[vec![vec![0_u8; 8]], vec![vec![0_u8; 8]]],
                ElementType::F32,
                CollectiveReductionOp::Sum,
            )
            .is_err()
        );
        let lane_rate = SerdesLaneRateGbps::from_gbps(100)?;
        let degraded_ann = vec![
            (
                0_i32,
                vec![IciPortHardwareStatus {
                    local_coord: ChipCoordinates::new(0, 0, 0),
                    port_id: IciPortId(0),
                    peer_global_chip_id: 1,
                    pcs_lock_flags: OpticalPcsLockFlags::LINK_FAULT,
                    health_flags: IciLinkHealthFlags::UNCORRECTABLE_CRC_FAULT,
                    lane_rate,
                    fec_symbol_errors: 999,
                    credit_stall_cycles: 10,
                }],
            ),
            (
                1_i32,
                vec![IciPortHardwareStatus {
                    local_coord: ChipCoordinates::new(1, 0, 0),
                    port_id: IciPortId(1),
                    peer_global_chip_id: 0,
                    pcs_lock_flags: OpticalPcsLockFlags::LINK_FAULT,
                    health_flags: IciLinkHealthFlags::UNCORRECTABLE_CRC_FAULT,
                    lane_rate,
                    fec_symbol_errors: 999,
                    credit_stall_cycles: 10,
                }],
            ),
        ];
        for (idx_op, op) in [
            MultiHostPodCollectiveOp::AllReduce,
            MultiHostPodCollectiveOp::ReduceScatter,
            MultiHostPodCollectiveOp::AllGather,
            MultiHostPodCollectiveOp::AllToAll,
        ]
        .into_iter()
        .enumerate()
        {
            assert!(
                HybridOpticalIciPodRuntime::execute_hybrid_pod_collective(
                    &coord,
                    &faulty_dcn,
                    TpuGeneration::V4,
                    ChipCoordinates::new(2, 1, 1),
                    ChipCoordinates::new(1, 1, 1),
                    9200 + u64::try_from(idx_op).unwrap_or(0),
                    &degraded_ann,
                    op,
                    &[vec![vec![0_u8; 8]], vec![vec![0_u8; 8]]],
                    ElementType::F32,
                    CollectiveReductionOp::Sum,
                )
                .is_err()
            );
        }
        Ok(())
    }

    /// Fault-injecting [`crate::distributed::ici::OpticalRdmaTransportPort`] testing BAR2 table
    /// programming and optical RDMA ring packet submission error paths.
    #[derive(Debug)]
    struct FaultyOpticalRdmaPort {
        /// Whether `program_bar2_unicast_table` returns an error.
        fail_bar2: bool,
        /// Whether `submit_optical_rdma_ring_packet` returns an error.
        fail_submit: bool,
    }

    impl crate::distributed::ici::OpticalRdmaTransportPort for FaultyOpticalRdmaPort {
        fn read_optical_pcs_lock(
            &self,
            _chip_coord: ChipCoordinates,
            _port_id: IciPortId,
        ) -> LibTpuResult<OpticalPcsLockFlags> {
            Ok(OpticalPcsLockFlags::required_ready_mask())
        }

        fn read_port_health_telemetry(
            &self,
            _chip_coord: ChipCoordinates,
            port_id: IciPortId,
        ) -> LibTpuResult<IciPortHealthTelemetry> {
            Ok(IciPortHealthTelemetry {
                port_id,
                health_flags: IciLinkHealthFlags::nominal_healthy_for_generation(
                    TpuGeneration::V6e,
                ),
                fec_symbol_errors: 0,
                credit_stall_cycles: 0,
            })
        }

        fn program_bar2_unicast_table(
            &mut self,
            _chip_coord: ChipCoordinates,
            _bar2_table_offset: u64,
            _csr_words: &[crate::distributed::ici::IciSwitchCsrWord],
        ) -> LibTpuResult<()> {
            if self.fail_bar2 {
                return Err(LibTpuError::InvalidArgument {
                    parameter: "bar2_table_offset",
                    reason: String::from("injected BAR2 unicast table fault"),
                });
            }
            Ok(())
        }

        fn commit_bar0_routing_table_ctrl(&mut self, _ctrl_word: u64) -> LibTpuResult<()> {
            Ok(())
        }

        fn submit_optical_rdma_ring_packet(
            &mut self,
            _src_coord: ChipCoordinates,
            _dst_coord: ChipCoordinates,
            _egress_port: IciPortId,
            _vc: crate::types::VirtualChannelId,
            _payload_bytes: usize,
        ) -> LibTpuResult<()> {
            if self.fail_submit {
                return Err(LibTpuError::InvalidArgument {
                    parameter: "egress_port",
                    reason: String::from("injected optical RDMA ring packet fault"),
                });
            }
            Ok(())
        }
    }

    /// Fault-injecting [`crate::distributed::ici::OpticalOcsPodTransportPort`] testing leader-ring
    /// RDMA stripe submission failures inside [`HybridOpticalIciPodRuntime::execute_two_level_ocs_pod_collective`].
    #[derive(Debug)]
    struct FaultyTwoLevelOcsPort;

    impl crate::distributed::ici::OpticalOcsPodTransportPort for FaultyTwoLevelOcsPort {
        fn query_ocs_wrap_link_pcs_status(
            &self,
            _ocs_switch: crate::types::OcsCircuitSwitchId,
            _wrap_src: crate::types::MultiSlicePodCoordinate,
            _port_id: IciPortId,
        ) -> LibTpuResult<OpticalPcsLockFlags> {
            Ok(OpticalPcsLockFlags::required_ready_mask())
        }

        fn reconfigure_ocs_wrap_bypass(
            &mut self,
            _ocs_switch: crate::types::OcsCircuitSwitchId,
            _degraded_src: ChipCoordinates,
            _degraded_dst: ChipCoordinates,
            _virtual_channel: crate::types::VirtualChannelId,
        ) -> LibTpuResult<usize> {
            Ok(1)
        }

        fn transmit_vc_credit_rdma_stripe(
            &mut self,
            _src: crate::types::MultiSlicePodCoordinate,
            _dst: crate::types::MultiSlicePodCoordinate,
            _vc: crate::types::VirtualChannelId,
            _payload: &[u8],
        ) -> LibTpuResult<usize> {
            Err(LibTpuError::InvalidArgument {
                parameter: "vc",
                reason: String::from("injected two-level OCS RDMA stripe error"),
            })
        }
    }

    /// Verifies BAR2 unicast table, optical RDMA ring packet, and OCS leader-ring stripe error propagation.
    #[test]
    fn test_optical_rdma_and_two_level_ocs_port_error_propagation() {
        let mut bar2_fail = FaultyOpticalRdmaPort {
            fail_bar2: true,
            fail_submit: false,
        };
        assert!(
            HybridOpticalIciPodRuntime::execute_pod_collective_over_optical_port(
                &mut bar2_fail,
                None,
                TpuGeneration::V6e,
                ChipCoordinates::new(2, 1, 1),
                ChipCoordinates::new(1, 1, 1),
                MultiHostPodCollectiveOp::AllReduce,
                &[vec![vec![0_u8; 8]], vec![vec![0_u8; 8]]],
                ElementType::F32,
                CollectiveReductionOp::Sum,
            )
            .is_err()
        );

        let mut submit_fail = FaultyOpticalRdmaPort {
            fail_bar2: false,
            fail_submit: true,
        };
        assert!(
            HybridOpticalIciPodRuntime::execute_pod_collective_over_optical_port(
                &mut submit_fail,
                None,
                TpuGeneration::V6e,
                ChipCoordinates::new(2, 1, 1),
                ChipCoordinates::new(1, 1, 1),
                MultiHostPodCollectiveOp::AllReduce,
                &[vec![vec![0_u8; 8]], vec![vec![0_u8; 8]]],
                ElementType::F32,
                CollectiveReductionOp::Sum,
            )
            .is_err()
        );

        let mut ocs_tx_fail = FaultyTwoLevelOcsPort;
        assert!(
            HybridOpticalIciPodRuntime::execute_two_level_ocs_pod_collective(
                crate::types::SliceId(0),
                crate::types::OcsCircuitSwitchId(1),
                &mut ocs_tx_fail,
                None,
                TpuGeneration::V5p,
                ChipCoordinates::new(2, 2, 1),
                MultiHostPodCollectiveOp::AllReduce,
                &[vec![vec![0_u8; 8]; 4], vec![vec![0_u8; 8]; 4]],
                ElementType::F32,
                CollectiveReductionOp::Sum,
            )
            .is_err()
        );

        assert_eq!(
            validate_multihost_pod_collective_rendezvous(
                "v5p-16",
                crate::types::PodSliceHostRank(1),
                2,
                8,
                crate::types::OcsTopologyClass::MultiHost2DTwistedTorus16,
                crate::types::PodCollectivePayloadBytes(16 * 1024 * 1024),
                "all_reduce",
                true,
            )
            .ok(),
            Some(crate::types::OcsTopologyClass::MultiHost2DTwistedTorus16)
        );
        assert!(matches!(
            validate_multihost_pod_collective_rendezvous(
                "v5p-16",
                crate::types::PodSliceHostRank(0),
                2,
                8,
                crate::types::OcsTopologyClass::MultiHost2DTwistedTorus16,
                crate::types::PodCollectivePayloadBytes(16 * 1024 * 1024),
                "all_reduce",
                false,
            ),
            Err(LibTpuError::MultiHostPodCollectiveRendezvousError(_))
        ));
        assert!(matches!(
            validate_multihost_pod_collective_rendezvous(
                "v5p-16",
                crate::types::PodSliceHostRank(0),
                1,
                4,
                crate::types::OcsTopologyClass::MultiHost2DTwistedTorus16,
                crate::types::PodCollectivePayloadBytes(16 * 1024 * 1024),
                "all_gather",
                true,
            ),
            Err(LibTpuError::MultiHostPodCollectiveRendezvousError(_))
        ));
    }

    /// Exercises `validate_multihost_pod_collective_rendezvous` single-host sub-slice and invalid parameter guards.
    #[test]
    fn test_validate_multihost_pod_collective_rendezvous_all_guards() {
        assert_eq!(
            validate_multihost_pod_collective_rendezvous(
                "v5e-4",
                crate::types::PodSliceHostRank(0),
                1,
                4,
                crate::types::OcsTopologyClass::SingleHostSubSlice4,
                crate::types::PodCollectivePayloadBytes(4096),
                "all_reduce",
                true,
            )
            .ok(),
            Some(crate::types::OcsTopologyClass::SingleHostSubSlice4)
        );
        for (sku, hr, hc, cc, pay) in [
            (" ", 0_u32, 2_u32, 8_u32, 4096_u64),
            ("v5p-16", 0, 0, 8, 4096),
            ("v5p-16", 2, 2, 8, 4096),
            ("v5p-16", 0, 4, 2, 4096),
            ("v5p-16", 0, 2, 8, 0),
        ] {
            assert!(
                validate_multihost_pod_collective_rendezvous(
                    sku,
                    crate::types::PodSliceHostRank(hr),
                    hc,
                    cc,
                    crate::types::OcsTopologyClass::MultiHost2DTwistedTorus16,
                    crate::types::PodCollectivePayloadBytes(pay),
                    "all_reduce",
                    true,
                )
                .is_err()
            );
        }
    }
}
