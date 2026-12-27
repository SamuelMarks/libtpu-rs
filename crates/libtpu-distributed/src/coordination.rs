//! Wire-compatible HTTP/2 + Protobuf gRPC client and server for `tensorflow.CoordinationService`
//!
//! and `OpenXLA` multi-host `LocalTopologyProto` -> `GlobalTopologyProto` discovery (`Phase 8.1`).
//!
//! Implements:
//! - RFC 9113 HTTP/2 connection preface (`PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n`) and 9-byte binary frame
//!   encoding/decoding (`SETTINGS`, `WINDOW_UPDATE`, `HEADERS`, `DATA`).
//! - RFC 7541 HPACK static/literal header block codec for `:method`, `:scheme`, `:path`, `:status`,
//!   `content-type: application/grpc+proto`, `grpc-status`, and `grpc-message`.
//! - Canonical 5-byte gRPC length-prefixed Protobuf message framing (`[compressed: u8][len_be: u32]`).
//! - Complete client (`CoordinationGrpcClient`) and server (`CoordinationGrpcServer`) for all 19
//!   `tensorflow.CoordinationService` RPCs, mapping every wire and status fault into [`LibTpuError`].
//! - Multi-host `LocalTopologyProto` -> `GlobalTopologyProto` cluster handshake (`MultiHostTopologyHandshake`).
#![allow(unused_imports)]

use std::collections::{BTreeMap, BTreeSet};
use std::io::{Read, Write};
use std::net::SocketAddr;
#[cfg(not(target_family = "wasm"))]
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use libtpu_types::MonotonicInstant;
use parking_lot::{Condvar, Mutex};

use crate::MultiSliceTopologyAssembler;
use crate::error::{LibTpuError, LibTpuResult, PjrtErrorCode};
use crate::proto::{
    BarrierRequestProto, BarrierResponseProto, CancelBarrierRequestProto,
    CancelBarrierResponseProto, CoordinatedTaskProto, CoordinatedTaskStateInfoProto,
    CoordinatedTaskStateProto, CoordinationDeviceInfoProto, CoordinationServiceErrorProto,
    DeleteKeyValueRequestProto, DeleteKeyValueResponseProto, GetAliveTasksRequestProto,
    GetAliveTasksResponseProto, GetKeyValueDirRequestProto, GetKeyValueDirResponseProto,
    GetKeyValueRequestProto, GetKeyValueResponseProto, GetTaskStateRequestProto,
    GetTaskStateResponseProto, GlobalTopologyProto, HeartbeatRequestProto, HeartbeatResponseProto,
    IncrementKeyValueRequestProto, IncrementKeyValueResponseProto, InsertKeyValueRequestProto,
    InsertKeyValueResponseProto, KeyValueEntryProto, LocalTopologyProto, PollForErrorRequestProto,
    PollForErrorResponseProto, ProtoSchemaMessage, ProtobufAny, RegisterTaskRequestProto,
    RegisterTaskResponseProto, ReportErrorToServiceRequestProto, ReportErrorToServiceResponseProto,
    ReportErrorToTaskRequestProto, ReportErrorToTaskResponseProto, ResetTaskRequestProto,
    ResetTaskResponseProto, ShutdownTaskRequestProto, ShutdownTaskResponseProto,
    TryGetKeyValueRequestProto, TryGetKeyValueResponseProto, WaitForAllTasksRequestProto,
    WaitForAllTasksResponseProto, WatchJobStateRequestProto, WatchJobStateResponseProto,
};

/// RFC 9113 Section 3.4 24-byte HTTP/2 client connection preface.
pub const HTTP2_CLIENT_PREFACE: &[u8; 24] = b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n";

/// HTTP/2 binary frame type codes (RFC 9113 Section 6).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Http2FrameType {
    /// `DATA` frame (`0x0`) carrying gRPC length-prefixed message bytes.
    Data = 0x0,
    /// `HEADERS` frame (`0x1`) carrying initial request/response headers or gRPC trailers.
    Headers = 0x1,
    /// `SETTINGS` frame (`0x4`) exchanging connection parameters.
    Settings = 0x4,
    /// `WINDOW_UPDATE` frame (`0x8`) advertising flow-control credit.
    WindowUpdate = 0x8,
}

impl Http2FrameType {
    /// Converts a raw 8-bit HTTP/2 frame type tag into an [`Http2FrameType`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw HTTP/2 frame type byte (`0x0`, `0x1`, `0x4`, or `0x8`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::DeserializationFailed`] if `raw` is unsupported.
    pub fn from_raw(raw: u8) -> LibTpuResult<Self> {
        match raw {
            0x0 => Ok(Self::Data),
            0x1 => Ok(Self::Headers),
            0x4 => Ok(Self::Settings),
            0x8 => Ok(Self::WindowUpdate),
            other => Err(LibTpuError::DeserializationFailed {
                reason: format!("Unsupported HTTP/2 frame type 0x{other:02x}"),
            }),
        }
    }
}

/// HTTP/2 `END_STREAM` flag (`0x1`).
pub const HTTP2_FLAG_END_STREAM: u8 = 0x1;

/// HTTP/2 `ACK` flag (`0x1`) for `SETTINGS` frames.
pub const HTTP2_FLAG_ACK: u8 = 0x1;

/// HTTP/2 `END_HEADERS` flag (`0x4`) for `HEADERS` frames.
pub const HTTP2_FLAG_END_HEADERS: u8 = 0x4;

/// Decoded RFC 9113 HTTP/2 binary frame (`9`-byte header + variable payload).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Http2Frame {
    /// Frame type (`DATA`, `HEADERS`, `SETTINGS`, or `WINDOW_UPDATE`).
    pub frame_type: Http2FrameType,
    /// Frame bitflags (`END_STREAM`, `END_HEADERS`, `ACK`).
    pub flags: u8,
    /// 31-bit unsigned stream identifier (`0` for connection control, odd `>= 1` for RPC streams).
    pub stream_id: u32,
    /// Raw frame payload bytes.
    pub payload: Vec<u8>,
}

impl Http2Frame {
    /// Encodes this [`Http2Frame`] into its RFC 9113 9-byte header + payload wire representation.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::SerializationFailed`] if `payload.len()` exceeds the 24-bit (`16 MiB - 1`) limit.
    pub fn encode(&self) -> LibTpuResult<Vec<u8>> {
        if self.payload.len() > 0x00FF_FFFF {
            return Err(LibTpuError::SerializationFailed {
                reason: format!(
                    "HTTP/2 frame payload {} exceeds 24-bit maximum",
                    self.payload.len()
                ),
            });
        }
        let len_u32 = u32::try_from(self.payload.len()).unwrap_or(0);
        let len_be = len_u32.to_be_bytes();
        let sid_be = (self.stream_id & 0x7FFF_FFFF).to_be_bytes();
        let mut out = Vec::with_capacity(9 + self.payload.len());
        out.extend_from_slice(&[len_be[1], len_be[2], len_be[3]]);
        out.push(self.frame_type as u8);
        out.push(self.flags);
        out.extend_from_slice(&sid_be);
        out.extend_from_slice(&self.payload);
        Ok(out)
    }

    /// Writes this [`Http2Frame`] to `writer`.
    ///
    /// # Arguments
    ///
    /// * `writer` - Destination byte stream.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if frame encoding or stream I/O fails.
    pub fn write_to(&self, writer: &mut dyn Write) -> LibTpuResult<()> {
        let raw = self.encode()?;
        writer.write_all(&raw)?;
        Ok(())
    }

    /// Reads and decodes a single [`Http2Frame`] from `reader`.
    ///
    /// # Arguments
    ///
    /// * `reader` - Source byte stream positioned at an HTTP/2 frame boundary.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if reading the 9-byte header/payload fails or the frame type is unknown.
    pub fn read_from(reader: &mut dyn Read) -> LibTpuResult<Self> {
        let mut hdr = [0_u8; 9];
        reader.read_exact(&mut hdr)?;
        let length = u32::from_be_bytes([0, hdr[0], hdr[1], hdr[2]]) as usize;
        let frame_type = Http2FrameType::from_raw(hdr[3])?;
        let flags = hdr[4];
        let stream_id = u32::from_be_bytes([hdr[5], hdr[6], hdr[7], hdr[8]]) & 0x7FFF_FFFF;
        let mut payload = vec![0_u8; length];
        reader.read_exact(&mut payload)?;
        Ok(Self {
            frame_type,
            flags,
            stream_id,
            payload,
        })
    }
}

/// RFC 7541 HPACK header block encoder/decoder for HTTP/2 gRPC headers and trailers.
#[derive(Debug, Clone, Copy, Default)]
pub struct HpackCodec;

impl HpackCodec {
    /// Appends an RFC 7541 7-bit prefix unsigned integer onto `dst`.
    ///
    /// # Arguments
    ///
    /// * `dst` - Output byte buffer.
    /// * `value` - Non-negative integer length to encode.
    pub fn encode_varint7(dst: &mut Vec<u8>, mut value: usize) {
        if value < 127 {
            #[allow(clippy::cast_possible_truncation)]
            dst.push(value as u8);
            return;
        }
        dst.push(0x7F);
        value -= 127;
        while value >= 128 {
            #[allow(clippy::cast_possible_truncation)]
            dst.push(((value & 0x7F) as u8) | 0x80);
            value >>= 7;
        }
        #[allow(clippy::cast_possible_truncation)]
        dst.push(value as u8);
    }

    /// Decodes an RFC 7541 7-bit prefix unsigned integer from `src` starting at `*cursor`.
    ///
    /// # Arguments
    ///
    /// * `src` - Input HPACK block slice.
    /// * `cursor` - Mutable byte offset into `src`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::DeserializationFailed`] if `src` ends mid-varint.
    pub fn decode_varint7(src: &[u8], cursor: &mut usize) -> LibTpuResult<usize> {
        let Some(&first) = src.get(*cursor) else {
            return Err(LibTpuError::DeserializationFailed {
                reason: String::from("HPACK string length truncated"),
            });
        };
        *cursor += 1;
        let prefix = usize::from(first & 0x7F);
        if prefix < 127 {
            return Ok(prefix);
        }
        let mut val = 127_usize;
        let mut shift = 0_u32;
        loop {
            let Some(&b) = src.get(*cursor) else {
                return Err(LibTpuError::DeserializationFailed {
                    reason: String::from("HPACK multi-byte varint truncated"),
                });
            };
            *cursor += 1;
            val = val.saturating_add(usize::from(b & 0x7F) << shift);
            if (b & 0x80) == 0 {
                return Ok(val);
            }
            shift = shift.saturating_add(7);
        }
    }

    /// Encodes `(name, value)` header pairs into an RFC 7541 HPACK header block using static-table indices for `:method = POST` (`0x83`), `:scheme = http` (`0x86`),
    ///
    /// and `:status = 200` (`0x88`), and literal-without-indexing (`0x00`) fields for all other headers.
    ///
    /// # Arguments
    ///
    /// * `headers` - Ordered slice of `(name, value)` HTTP/2 header pairs.
    #[must_use]
    pub fn encode_headers(headers: &[(&str, &str)]) -> Vec<u8> {
        let mut out = Vec::new();
        for &(name, value) in headers {
            match (name, value) {
                (":method", "POST") => out.push(0x83),
                (":scheme", "http") => out.push(0x86),
                (":status", "200") => out.push(0x88),
                _ => {
                    out.push(0x00);
                    Self::encode_varint7(&mut out, name.len());
                    out.extend_from_slice(name.as_bytes());
                    Self::encode_varint7(&mut out, value.len());
                    out.extend_from_slice(value.as_bytes());
                }
            }
        }
        out
    }

    /// Decodes an HPACK header block produced by [`Self::encode_headers`] or standard HTTP/2 peers.
    ///
    /// # Arguments
    ///
    /// * `block` - Raw HPACK header block bytes.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::DeserializationFailed`] if any entry is truncated or non-UTF-8.
    pub fn decode_headers(block: &[u8]) -> LibTpuResult<BTreeMap<String, String>> {
        let mut map = BTreeMap::new();
        let mut cursor = 0_usize;
        while let Some(&tag) = block.get(cursor) {
            match tag {
                0x83 => {
                    map.insert(String::from(":method"), String::from("POST"));
                    cursor += 1;
                }
                0x86 => {
                    map.insert(String::from(":scheme"), String::from("http"));
                    cursor += 1;
                }
                0x88 => {
                    map.insert(String::from(":status"), String::from("200"));
                    cursor += 1;
                }
                0x00 | 0x10 | 0x40 => {
                    cursor += 1;
                    let name_len = Self::decode_varint7(block, &mut cursor)?;
                    let end_name = cursor.saturating_add(name_len);
                    let Some(name_bytes) = block.get(cursor..end_name) else {
                        return Err(LibTpuError::DeserializationFailed {
                            reason: String::from("HPACK literal header name truncated"),
                        });
                    };
                    cursor = end_name;
                    let val_len = Self::decode_varint7(block, &mut cursor)?;
                    let end_val = cursor.saturating_add(val_len);
                    let Some(val_bytes) = block.get(cursor..end_val) else {
                        return Err(LibTpuError::DeserializationFailed {
                            reason: String::from("HPACK literal header value truncated"),
                        });
                    };
                    cursor = end_val;
                    let name_str = std::str::from_utf8(name_bytes).map_err(|e| {
                        LibTpuError::DeserializationFailed {
                            reason: format!("HPACK header name UTF-8 error: {e}"),
                        }
                    })?;
                    let val_str = std::str::from_utf8(val_bytes).map_err(|e| {
                        LibTpuError::DeserializationFailed {
                            reason: format!("HPACK header value UTF-8 error: {e}"),
                        }
                    })?;
                    map.insert(String::from(name_str), String::from(val_str));
                }
                other => {
                    return Err(LibTpuError::DeserializationFailed {
                        reason: format!("Unsupported HPACK representation byte 0x{other:02x}"),
                    });
                }
            }
        }
        Ok(map)
    }
}

/// Wire-level gRPC 5-byte length-prefixed Protobuf message framing (`[1B compressed][4B len_be][body]`).
#[derive(Debug, Clone, Copy, Default)]
pub struct GrpcProtoEnvelope;

impl GrpcProtoEnvelope {
    /// Frames a serialized Protobuf message in the canonical 5-byte gRPC `DATA` payload envelope,
    /// optionally applying RFC 7932 Brotli compression (`compressed_flag = 1`).
    ///
    /// # Arguments
    ///
    /// * `proto_bytes` - Raw `prost`-encoded Protobuf message bytes.
    /// * `compress` - When `true`, compresses `proto_bytes` with Brotli and sets `compressed_flag = 1`.
    #[must_use]
    pub fn frame(proto_bytes: &[u8], compress: bool) -> Vec<u8> {
        let body = if compress {
            let mut comp = Vec::new();
            {
                let mut writer = brotli::CompressorWriter::new(&mut comp, 4096, 4, 20);
                let _ = writer.write_all(proto_bytes);
            }
            comp
        } else {
            proto_bytes.to_vec()
        };
        let len_u32 = u32::try_from(body.len()).unwrap_or(0);
        let mut out = Vec::with_capacity(5 + body.len());
        out.push(u8::from(compress));
        out.extend_from_slice(&len_u32.to_be_bytes());
        out.extend_from_slice(&body);
        out
    }

    /// Unframes and (when `compressed_flag == 1`) Brotli-decompresses a gRPC 5-byte length-prefixed envelope.
    ///
    /// # Arguments
    ///
    /// * `data` - Raw HTTP/2 `DATA` frame payload bytes.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::DeserializationFailed`] if the 5-byte prefix is missing, truncated,
    /// uses an invalid compression flag (`> 1`), or fails Brotli decompression.
    pub fn unframe(data: &[u8]) -> LibTpuResult<Vec<u8>> {
        let Some(&[comp_flag, b0, b1, b2, b3]) = data.get(0..5) else {
            return Err(LibTpuError::DeserializationFailed {
                reason: format!("gRPC DATA frame shorter than 5 bytes ({})", data.len()),
            });
        };
        let msg_len = u32::from_be_bytes([b0, b1, b2, b3]) as usize;
        let end = 5_usize.saturating_add(msg_len);
        let Some(raw_msg) = data.get(5..end) else {
            return Err(LibTpuError::DeserializationFailed {
                reason: format!(
                    "gRPC message truncated: expected {msg_len} bytes, got {}",
                    data.len().saturating_sub(5)
                ),
            });
        };
        match comp_flag {
            0 => Ok(raw_msg.to_vec()),
            1 => {
                let mut out = Vec::new();
                let mut dec = brotli::Decompressor::new(raw_msg, 4096);
                dec.read_to_end(&mut out)
                    .map_err(|e| LibTpuError::DeserializationFailed {
                        reason: format!("gRPC Brotli decompression failed: {e}"),
                    })?;
                Ok(out)
            }
            other => Err(LibTpuError::DeserializationFailed {
                reason: format!("Invalid gRPC compressed_flag {other}"),
            }),
        }
    }
}

/// `CoordinationServiceState` 19-RPC state machine, heartbeats, and barrier lifecycle.
///
mod service_state_rpcs;
pub use self::service_state_rpcs::*;
/// HTTP/2 gRPC server/client transport and `MultiHostTopologyHandshake`.
///
mod grpc_transport_handshake;
pub use self::grpc_transport_handshake::*;

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    #[allow(clippy::wildcard_imports)]
    use super::*;
    use crate::types::{ChipCoordinates, PodHostCount, SliceId, TpuGeneration};

    /// Exercises all 2D (`V5e`/`V6e`) and 3D (`V4`/`V5p`) pod torus dimension inference tiers
    /// (`8`, `32`, `128`, `512`, `2048`, `4096`) and `chips_per_host == 0` validation.
    #[test]
    fn test_infer_pod_torus_bounds_all_tiers_and_zero_chips_guard() -> LibTpuResult<()> {
        for (tpu_gen, total_chips, expected) in [
            (TpuGeneration::V6e, 8, ChipCoordinates::new(2, 4, 1)),
            (TpuGeneration::V5p, 8, ChipCoordinates::new(2, 2, 2)),
            (TpuGeneration::V6e, 32, ChipCoordinates::new(4, 8, 1)),
            (TpuGeneration::V5p, 32, ChipCoordinates::new(2, 4, 4)),
            (TpuGeneration::V6e, 128, ChipCoordinates::new(8, 16, 1)),
            (TpuGeneration::V5p, 128, ChipCoordinates::new(4, 4, 8)),
            (TpuGeneration::V5p, 512, ChipCoordinates::new(8, 8, 8)),
            (TpuGeneration::V5p, 2048, ChipCoordinates::new(8, 16, 16)),
            (TpuGeneration::V5p, 4096, ChipCoordinates::new(16, 16, 16)),
        ] {
            let got =
                MultiHostTopologyHandshake::infer_pod_torus_bounds_for_slice(tpu_gen, total_chips)?;
            assert_eq!(got, expected);
        }
        let err = MultiHostTopologyHandshake::discover_multi_slice_pod_coordinates(
            SliceId(0),
            TpuGeneration::V5p,
            PodHostCount::new(1)?,
            0,
        );
        assert!(matches!(
            err,
            Err(LibTpuError::InvalidArgument {
                parameter: "chips_per_host",
                ..
            })
        ));
        Ok(())
    }
}
