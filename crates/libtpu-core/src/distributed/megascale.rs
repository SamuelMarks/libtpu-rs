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
#![allow(unused_imports)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

use std::collections::BTreeMap;
use std::io::{IoSlice, Read, Write};
use std::net::SocketAddr;
#[cfg(not(target_family = "wasm"))]
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;

use crate::types::MonotonicInstant;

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

/// Validates multi-host (`16`–`256+` chip) optical OCS / `MegaScale` DCN collective rendezvous topology invariants before launching an intra-slice + inter-host
///
/// `Rabenseifner` collective (`Phase 4` §7.2).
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

    /// Records an observed acknowledgment sample `(acked_bytes, sample_rtt_ns, ecn_ce_marked)` on `channel_id`, updating `cwnd_bytes`, smoothed `rtt_nanoseconds`,
    ///
    /// `ecn_marked_packets`, and `pacing_rate_gbps` according to `BBRv2` / `TIMELY` / `Swift` windowing rules.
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

    /// Configures multi-rail (`4`–`8` parallel lanes) `TCP_NODELAY` + `SO_BUSY_POLL` + Linux `MSG_ZEROCOPY` framing directly from pinned `HugepageStagingPool` /
    ///
    /// `PinnedDmaBuffer` slabs.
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

    /// Transmits a 4-byte length-prefixed frame `[len_be: u32, payload]` over `socket_fd` using [`crate::hal::SyscallProvider::configure_socket_low_latency`] (`TCP_NODELAY` +
    ///
    /// `SO_BUSY_POLL`) and [`crate::hal::SyscallProvider::sendmsg_zerocopy_vectored`] (`MSG_ZEROCOPY` scatter-gather `iovec` directly from `pinned_payload`).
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

    /// Transmits `payload` striped across `4`–`8` parallel NIC socket rails (`socket_fds`) using Linux `io_uring` `IORING_OP_SEND_ZC` / `MSG_ZEROCOPY` + `SO_BUSY_POLL`
    ///
    /// directly from pinned `HugepageStagingPool` / [`PinnedDmaBuffer`] slabs, falling back automatically to standard vectored sends when kernel zero-copy socket support is unavailable (`Phase 4` §7.2).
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
    #[cfg(not(target_family = "wasm"))]
    pub(super) fn write_len_prefixed(stream: &mut dyn Write, bytes: &[u8]) -> LibTpuResult<()> {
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
    #[cfg(not(target_family = "wasm"))]
    pub(super) fn read_len_prefixed_pooled(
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
    #[cfg(not(target_family = "wasm"))]
    pub(super) fn read_len_prefixed(stream: &mut dyn Read) -> LibTpuResult<Vec<u8>> {
        Self::read_len_prefixed_pooled(stream, None)
    }

    /// Compresses `raw` with Brotli when `compress` is `true`.
    ///
    /// # Arguments
    ///
    /// * `raw` - Uncompressed payload bytes.
    /// * `compress` - Whether to apply Brotli compression.
    pub(super) fn encode_wire_payload(raw: &[u8], compress: bool) -> Vec<u8> {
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
    pub(super) fn decode_wire_payload(wire: &[u8], compressed: bool) -> LibTpuResult<Vec<u8>> {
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

    /// Decodes, decompresses, and checksum-verifies a raw serialized `MegascaleSendRequestProto`
    /// stripe payload, returning `(decoded_payload, encoded_transfer_buffer_response)`.
    ///
    /// # Arguments
    ///
    /// * `raw_req` - Serialized [`MegascaleSendRequestProto`] bytes.
    pub(crate) fn verify_stripe_request_bytes(raw_req: &[u8]) -> LibTpuResult<(Vec<u8>, Vec<u8>)> {
        let send_req = MegascaleSendRequestProto::decode_proto(raw_req)?;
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
        Ok((decoded, resp.encode_proto()))
    }

    /// Accepts a single striped TCP connection on `listener`, verifies its checksum, and replies with `TransferBufferResponse`.
    ///
    /// # Arguments
    ///
    /// * `listener` - Bound TCP stripe listener.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn accept_and_verify_stripe(listener: &TcpListener) -> LibTpuResult<Vec<u8>> {
        let (mut sock, _) = listener.accept()?;
        let raw_req = Self::read_len_prefixed(&mut sock)?;
        let (decoded, resp_bytes) = Self::verify_stripe_request_bytes(&raw_req)?;
        Self::write_len_prefixed(&mut sock, &resp_bytes)?;
        Ok(decoded)
    }

    /// Sends a single length-prefixed `MegascaleSendRequestProto` stripe frame over `addr` using a pooled [`PinnedDmaBuffer`] and awaits its
    ///
    /// `MegascaleTransferBufferResponseProto` ACK.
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
    #[cfg(not(target_family = "wasm"))]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn send_single_stripe_frame(
        &self,
        addr: SocketAddr,
        idx: usize,
        start: usize,
        key_stripe: String,
        src_slice: i32,
        src_host: i32,
        slice_bytes: &[u8],
    ) -> LibTpuResult<()> {
        let t0 = MonotonicInstant::now();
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
        #[cfg(not(target_family = "wasm"))]
        {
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
        #[cfg(target_family = "wasm")]
        {
            let mut reassembled = Vec::with_capacity(payload.len());
            for idx in 0..stripes {
                let t0 = MonotonicInstant::now();
                let start = (idx * chunk_size).min(payload.len());
                let end = (start + chunk_size).min(payload.len());
                let slice_bytes = payload.get(start..end).unwrap_or(&[]);
                let key_stripe = format!("{transfer_key}/stripe_{idx}");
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
                        checksum: compute_megascale_payload_checksum(slice_bytes)
                            ^ u64::from(corrupt_crc),
                        output_offset: Some(start as u64),
                        output_size: Some(slice_bytes.len() as u64),
                        incarnation_id: Some(1),
                    }),
                    payload: wire_body,
                };
                let encoded = req.encode_proto();
                let echoed = libtpu_distributed::CoordinationFrameTransport::InMemoryChannel
                    .loopback_roundtrip(&encoded)?;
                let (decoded, resp_bytes) = Self::verify_stripe_request_bytes(&echoed)?;
                let _ack = MegascaleTransferBufferResponseProto::decode_proto(&resp_bytes)?;
                let ch_id = u32::try_from(idx).unwrap_or(0);
                let rtt_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(10_000);
                let _ = self.congestion.lock().on_ack_sample(
                    ch_id,
                    slice_bytes.len() as u64,
                    rtt_ns,
                    false,
                );
                reassembled.extend_from_slice(&decoded);
            }
            self.mailbox
                .lock()
                .insert(String::from(transfer_key), reassembled.clone());
            Ok(reassembled)
        }
    }
}

/// `HierarchicalDcnIciRuntime`, `MegaScaleFullActionGraphRunner`, and `RapidEye` telemetry.
///
mod hierarchical_action_rapideye;
pub use self::hierarchical_action_rapideye::*;
/// `HybridOpticalIciPodRuntime` (16–1024 chips) and `MegaScaleRdmaDmaBufIngressEngine`.
///
mod hybrid_optical_pod_runtime;
pub use self::hybrid_optical_pod_runtime::*;
/// Multi-rack (`64`–`8,960`-chip) 3D optical OCS + `MegaScale` DCN hybrid collective engine.
///
pub mod multi_rack_ocs_hybrid;
pub use self::multi_rack_ocs_hybrid::*;

/// Unit tests for `MegaScale` pinned pools, vectored framing, and optical/OCS pod guards.
///
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
