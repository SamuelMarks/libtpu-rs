//! Target-portable `CoordinationFrameTransport` abstracting POSIX TCP and `WebAssembly` in-memory
//! / callback wire framing across `CoordinationService` and `MegaScale` DCN transports.
//!
//! On non-`wasm32` hosts, [`PosixTcpFrameTransport`] exchanges raw wire payloads over real OS
//! `127.0.0.1` `TcpListener`/`TcpStream` sockets. On `wasm32` targets (and in deterministic native
//! unit tests), [`InMemoryChannelFrameTransport`] provides an in-process length-verified loopback
//! transport plus an optional host-registered external bridge callback
//! ([`register_wasm_coordination_bridge_fn`]) for `WebSocket` / `BroadcastChannel` cluster transports,
//! returning [`LibTpuError::WasmRuntimeUnsupported`] cleanly when an unbridged external TCP socket
//! bind is requested on bare `wasm32-unknown-unknown`.

use std::collections::BTreeMap;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::atomic::{AtomicU16, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use parking_lot::Mutex;

use crate::error::{LibTpuError, LibTpuResult};

/// Synchronous external coordination frame bridge callback (`fn(endpoint, request_bytes) -> Result<Vec<u8>, LibTpuError>`).
pub type WasmCoordinationBridgeCallback = fn(SocketAddr, &[u8]) -> LibTpuResult<Vec<u8>>;

/// Lock-free storage for an optional `WebAssembly` external coordination bridge (`0` when unset).
static REGISTERED_WASM_BRIDGE_FN_ADDR: AtomicUsize = AtomicUsize::new(0);

/// Monotonically advancing synthetic loopback port allocator (`49152..=65534`) for [`InMemoryChannelFrameTransport`].
static NEXT_VIRTUAL_LOOPBACK_PORT: AtomicU16 = AtomicU16::new(49_152);

/// Handler callback invoked synchronously by an in-memory virtual listener endpoint.
pub type InMemoryEndpointHandler = Arc<dyn Fn(&[u8]) -> LibTpuResult<Vec<u8>> + Send + Sync>;

/// Process-wide table of active [`InMemoryChannelFrameTransport`] virtual loopback endpoints.
static IN_MEMORY_LOOPBACK_ENDPOINTS: OnceLock<
    Mutex<BTreeMap<SocketAddr, InMemoryEndpointHandler>>,
> = OnceLock::new();

/// Returns the global virtual loopback endpoint table.
fn virtual_endpoint_table() -> &'static Mutex<BTreeMap<SocketAddr, InMemoryEndpointHandler>> {
    IN_MEMORY_LOOPBACK_ENDPOINTS.get_or_init(|| Mutex::new(BTreeMap::new()))
}

/// Registers or clears an external `WebSocket` / `BroadcastChannel` coordination frame bridge callback.
///
/// # Arguments
///
/// * `callback` - Optional bridge callback (`None` clears any previously registered bridge).
pub fn register_wasm_coordination_bridge_fn(callback: Option<WasmCoordinationBridgeCallback>) {
    let addr = callback.map_or(0_usize, |f| f as usize);
    REGISTERED_WASM_BRIDGE_FN_ADDR.store(addr, Ordering::Release);
}

/// Returns the currently registered [`WasmCoordinationBridgeCallback`], if any.
#[must_use]
pub fn registered_wasm_coordination_bridge_fn() -> Option<WasmCoordinationBridgeCallback> {
    let addr = REGISTERED_WASM_BRIDGE_FN_ADDR.load(Ordering::Acquire);
    if addr == 0 {
        None
    } else {
        // SAFETY: Non-zero addresses in `REGISTERED_WASM_BRIDGE_FN_ADDR` come solely from valid
        // `WasmCoordinationBridgeCallback` function pointers stored by `register_wasm_coordination_bridge_fn`.
        Some(unsafe { std::mem::transmute::<usize, WasmCoordinationBridgeCallback>(addr) })
    }
}

/// Returns `true` when `bind_addr` designates an IPv4/IPv6 loopback address (`127.0.0.1:*`, `[::1]:*`, or `localhost:*`).
///
/// # Arguments
///
/// * `bind_addr` - Candidate socket address string.
#[must_use]
pub fn is_loopback_bind_addr(bind_addr: &str) -> bool {
    let trimmed = bind_addr.trim();
    if trimmed.starts_with("localhost:") {
        return true;
    }
    trimmed
        .parse::<SocketAddr>()
        .is_ok_and(|sa| sa.ip().is_loopback())
}

/// Validates whether `bind_addr` is supported under bare `wasm32` networking rules (`target_triple`).
///
/// Returns [`LibTpuError::WasmRuntimeUnsupported`] if a non-loopback raw TCP socket bind is
/// requested without a registered [`WasmCoordinationBridgeCallback`].
///
/// # Arguments
///
/// * `bind_addr` - Requested bind or connect socket address string.
/// * `target_triple` - Target triple label (e.g., `"wasm32-unknown-unknown"`).
///
/// # Errors
///
/// Returns [`LibTpuError::WasmRuntimeUnsupported`] if `bind_addr` is non-loopback and no external
/// bridge callback is registered, or [`LibTpuError::InvalidArgument`] if `bind_addr` is malformed.
pub fn validate_wasm_socket_bind_addr(
    bind_addr: &str,
    target_triple: &'static str,
) -> LibTpuResult<SocketAddr> {
    let normalized = bind_addr.trim().strip_prefix("localhost:").map_or_else(
        || String::from(bind_addr.trim()),
        |port_str| format!("127.0.0.1:{port_str}"),
    );
    let parsed = normalized
        .parse::<SocketAddr>()
        .map_err(|e| LibTpuError::InvalidArgument {
            parameter: "bind_addr",
            reason: format!("Invalid coordination socket address '{bind_addr}': {e}"),
        })?;
    if !parsed.ip().is_loopback() && registered_wasm_coordination_bridge_fn().is_none() {
        return Err(LibTpuError::wasm_runtime_unsupported(
            target_triple,
            "std::net::TcpListener",
            format!(
                "Raw POSIX TCP bind to external address '{bind_addr}' is unsupported on {target_triple} without a registered WebSocket/BroadcastChannel bridge"
            ),
        ));
    }
    Ok(parsed)
}

/// Allocates a unique ephemeral `127.0.0.1:<port>` virtual [`SocketAddr`] for [`InMemoryChannelFrameTransport`].
///
/// # Arguments
///
/// * `requested` - Requested [`SocketAddr`] (`port == 0` assigns the next ephemeral virtual port).
#[must_use]
pub fn assign_virtual_loopback_addr(requested: SocketAddr) -> SocketAddr {
    if requested.port() != 0 {
        return requested;
    }
    let raw = NEXT_VIRTUAL_LOOPBACK_PORT.fetch_add(1, Ordering::Relaxed);
    let port = if raw < 49_152 {
        49_152_u16.wrapping_add(raw % 16_000)
    } else {
        raw
    };
    SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port)
}

/// In-memory channel-backed coordination and DCN wire-frame transport available on all targets
/// (including `wasm32-unknown-unknown`, `wasm32-wasip1`, and `wasm32-wasip2`).
#[derive(Debug)]
pub struct InMemoryChannelFrameTransport {
    /// Virtual bound loopback [`SocketAddr`].
    local_addr: SocketAddr,
}

impl InMemoryChannelFrameTransport {
    /// Binds an in-memory virtual endpoint at `bind_addr` served synchronously by `handler`.
    ///
    /// # Arguments
    ///
    /// * `bind_addr` - Loopback socket address string (e.g. `"127.0.0.1:0"`).
    /// * `handler` - Request-to-response wire frame handler.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `bind_addr` fails to parse or
    /// [`LibTpuError::WasmRuntimeUnsupported`] if `bind_addr` is an unbridged external IP.
    pub fn bind(bind_addr: &str, handler: InMemoryEndpointHandler) -> LibTpuResult<Self> {
        let req_addr = validate_wasm_socket_bind_addr(bind_addr, "wasm32-unknown-unknown")?;
        Ok(Self::bind_ephemeral_loopback(req_addr, handler))
    }

    /// Binds `handler` to a validated or ephemeral virtual `127.0.0.1` loopback [`SocketAddr`].
    ///
    /// # Arguments
    ///
    /// * `req_addr` - Requested loopback [`SocketAddr`] (port `0` allocates a fresh virtual port).
    /// * `handler` - Request-to-response wire frame handler.
    #[must_use]
    pub fn bind_ephemeral_loopback(req_addr: SocketAddr, handler: InMemoryEndpointHandler) -> Self {
        let local_addr = assign_virtual_loopback_addr(req_addr);
        virtual_endpoint_table().lock().insert(local_addr, handler);
        Self { local_addr }
    }

    /// Returns the bound virtual [`SocketAddr`] of this transport.
    #[must_use]
    pub const fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Exchanges `request_bytes` with `endpoint`, consulting any registered
    /// [`WasmCoordinationBridgeCallback`] when `endpoint` is not registered in the local virtual table.
    ///
    /// # Arguments
    ///
    /// * `endpoint` - Destination [`SocketAddr`].
    /// * `request_bytes` - Raw serialized wire frame or HTTP/2 gRPC request burst.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `endpoint` is unbound and no external bridge is registered, or if
    /// the endpoint handler returns an error.
    pub fn exchange(endpoint: SocketAddr, request_bytes: &[u8]) -> LibTpuResult<Vec<u8>> {
        let local_handler = virtual_endpoint_table().lock().get(&endpoint).cloned();
        if let Some(handler) = local_handler {
            return handler(request_bytes);
        }
        if let Some(bridge_cb) = registered_wasm_coordination_bridge_fn() {
            return bridge_cb(endpoint, request_bytes);
        }
        Err(LibTpuError::IoError {
            operation: "InMemoryChannelFrameTransport::exchange",
            reason: format!("Virtual endpoint {endpoint} is not bound"),
        })
    }
}

impl Drop for InMemoryChannelFrameTransport {
    fn drop(&mut self) {
        let _ = virtual_endpoint_table().lock().remove(&self.local_addr);
    }
}

/// POSIX OS loopback `TcpListener` / `TcpStream` wire-frame helper (`not(target_family = "wasm")`).
#[cfg(not(target_family = "wasm"))]
#[derive(Debug, Clone, Copy, Default)]
pub struct PosixTcpFrameTransport;

#[cfg(not(target_family = "wasm"))]
impl PosixTcpFrameTransport {
    /// Transmits `request_bytes` across a real OS `127.0.0.1:0` loopback `TcpListener`/`TcpStream`
    /// pair and returns the exact bytes received by the server socket.
    ///
    /// # Arguments
    ///
    /// * `request_bytes` - Raw wire frame payload to loop back over OS TCP.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if binding, connecting, writing, or reading the OS TCP socket fails.
    pub fn loopback_roundtrip_bytes(request_bytes: &[u8]) -> LibTpuResult<Vec<u8>> {
        use std::io::{Read as _, Write as _};
        let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
        let local_addr = listener.local_addr()?;
        let mut client = std::net::TcpStream::connect(local_addr)?;
        let (mut server_stream, _) = listener.accept()?;
        client.write_all(request_bytes)?;
        client.flush()?;
        drop(client);
        let mut recv_buf = Vec::new();
        server_stream.read_to_end(&mut recv_buf)?;
        Ok(recv_buf)
    }
}

/// Unified coordination wire-frame transport selector (`PosixTcp` on native OS targets;
/// `InMemoryChannel` on `wasm32` and deterministic unit tests).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoordinationFrameTransport {
    /// Real POSIX `std::net::{TcpListener, TcpStream}` socket transport (non-`wasm32` hosts).
    #[cfg(not(target_family = "wasm"))]
    PosixTcp,
    /// In-process channel + optional external callback bridge transport (all targets including `wasm32`).
    InMemoryChannel,
}

impl CoordinationFrameTransport {
    /// Returns the default [`CoordinationFrameTransport`] for the active compilation target.
    #[must_use]
    pub const fn platform_default() -> Self {
        #[cfg(not(target_family = "wasm"))]
        {
            Self::PosixTcp
        }
        #[cfg(target_family = "wasm")]
        {
            Self::InMemoryChannel
        }
    }

    /// Performs a single loopback byte-frame roundtrip using `self`.
    ///
    /// # Arguments
    ///
    /// * `request_bytes` - Raw frame bytes to transmit and receive back.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the underlying transport fails.
    pub fn loopback_roundtrip(self, request_bytes: &[u8]) -> LibTpuResult<Vec<u8>> {
        match self {
            #[cfg(not(target_family = "wasm"))]
            Self::PosixTcp => PosixTcpFrameTransport::loopback_roundtrip_bytes(request_bytes),
            Self::InMemoryChannel => {
                let server = InMemoryChannelFrameTransport::bind_ephemeral_loopback(
                    SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
                    Arc::new(|rx| Ok(rx.to_vec())),
                );
                InMemoryChannelFrameTransport::exchange(server.local_addr(), request_bytes)
            }
        }
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    /// Serializes global bridge hook registration across tests in this module.
    static BRIDGE_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Test bridge echoing non-empty `request_bytes` prefixed with `0xEE` and rejecting empty frames.
    fn echo_bridge_cb(endpoint: SocketAddr, request_bytes: &[u8]) -> LibTpuResult<Vec<u8>> {
        if request_bytes.is_empty() {
            return Err(LibTpuError::InvalidArgument {
                parameter: "request_bytes",
                reason: String::from("Empty bridge payload"),
            });
        }
        let mut out = Vec::with_capacity(request_bytes.len() + 3);
        out.push(0xEE);
        out.extend_from_slice(&endpoint.port().to_le_bytes());
        out.extend_from_slice(request_bytes);
        Ok(out)
    }

    #[test]
    fn coordination_frame_transport_all_branches() {
        let _guard = BRIDGE_TEST_LOCK.lock();
        register_wasm_coordination_bridge_fn(None);
        assert!(registered_wasm_coordination_bridge_fn().is_none());

        assert!(is_loopback_bind_addr("127.0.0.1:0"));
        assert!(is_loopback_bind_addr("localhost:8471"));
        assert!(!is_loopback_bind_addr("10.0.0.1:8471"));
        assert!(!is_loopback_bind_addr("not-an-addr"));

        assert!(validate_wasm_socket_bind_addr("bad_addr", "wasm32-unknown-unknown").is_err());
        assert!(validate_wasm_socket_bind_addr("localhost:9001", "wasm32-unknown-unknown").is_ok());
        let unsupported = validate_wasm_socket_bind_addr("10.1.2.3:8471", "wasm32-unknown-unknown");
        assert!(matches!(
            unsupported,
            Err(LibTpuError::WasmRuntimeUnsupported(_))
        ));

        let explicit_addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 55_123);
        assert_eq!(assign_virtual_loopback_addr(explicit_addr), explicit_addr);

        // Wrap-around branch on `NEXT_VIRTUAL_LOOPBACK_PORT`
        NEXT_VIRTUAL_LOOPBACK_PORT.store(100, Ordering::Relaxed);
        let wrapped =
            assign_virtual_loopback_addr(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0));
        assert!(wrapped.port() >= 49_152);
        NEXT_VIRTUAL_LOOPBACK_PORT.store(50_000, Ordering::Relaxed);

        let bound_explicit =
            InMemoryChannelFrameTransport::bind("127.0.0.1:0", Arc::new(|rx| Ok(rx.to_vec())));
        assert!(bound_explicit.is_ok());

        let def_tx = CoordinationFrameTransport::platform_default();
        assert_eq!(
            def_tx.loopback_roundtrip(b"hello_tcp").ok().as_deref(),
            Some(&b"hello_tcp"[..])
        );
        assert_eq!(
            CoordinationFrameTransport::InMemoryChannel
                .loopback_roundtrip(b"hello_mem")
                .ok()
                .as_deref(),
            Some(&b"hello_mem"[..])
        );

        // Unbound virtual endpoint without bridge returns IoError
        let unbound_addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 64_999);
        assert!(InMemoryChannelFrameTransport::exchange(unbound_addr, b"ping").is_err());

        // Registered external bridge handles both external bind validation and unbound exchange
        register_wasm_coordination_bridge_fn(Some(echo_bridge_cb));
        assert!(registered_wasm_coordination_bridge_fn().is_some());
        assert!(validate_wasm_socket_bind_addr("10.1.2.3:8471", "wasm32-unknown-unknown").is_ok());
        let bridged = InMemoryChannelFrameTransport::exchange(unbound_addr, b"abc");
        assert!(bridged.is_ok());
        assert!(InMemoryChannelFrameTransport::exchange(unbound_addr, b"").is_err());

        register_wasm_coordination_bridge_fn(None);
        assert!(registered_wasm_coordination_bridge_fn().is_none());

        // Exercise `serve_http2_unary_bytes` over an in-memory HTTP/2 unary gRPC request burst
        let svc = crate::CoordinationServiceState::new(1, 0xABCD);
        let mut req_burst = Vec::new();
        req_burst.extend_from_slice(crate::HTTP2_CLIENT_PREFACE);
        let _ = crate::Http2Frame {
            frame_type: crate::Http2FrameType::Settings,
            flags: 0,
            stream_id: 0,
            payload: Vec::new(),
        }
        .write_to(&mut req_burst);
        let hdrs = crate::HpackCodec::encode_headers(&[
            (":method", "POST"),
            (":scheme", "http"),
            (":path", "/tensorflow.CoordinationService/TryGetKeyValue"),
            ("content-type", "application/grpc+proto"),
        ]);
        let _ = crate::Http2Frame {
            frame_type: crate::Http2FrameType::Headers,
            flags: crate::coordination::HTTP2_FLAG_END_HEADERS,
            stream_id: 1,
            payload: hdrs,
        }
        .write_to(&mut req_burst);
        let _ = crate::Http2Frame {
            frame_type: crate::Http2FrameType::Data,
            flags: crate::coordination::HTTP2_FLAG_END_STREAM,
            stream_id: 1,
            payload: crate::GrpcProtoEnvelope::frame(&[], false),
        }
        .write_to(&mut req_burst);
        let resp_burst = crate::serve_http2_unary_bytes(&req_burst, &svc);
        assert!(resp_burst.is_ok_and(|b| !b.is_empty()));
    }
}
