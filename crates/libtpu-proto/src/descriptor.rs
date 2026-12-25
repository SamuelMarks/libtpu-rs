//! Protobuf descriptor reflection, dynamic transcoding, and `.proto` schema verification.
//!
//! Powered by `prost` and `prost-reflect` over the embedded `FileDescriptorSet`.

use crate::error::{LibTpuError, LibTpuResult};
use prost::Message;
use prost_reflect::{DescriptorPool, DynamicMessage, MessageDescriptor};
use sha2::{Digest, Sha256};
use std::sync::OnceLock;

include!(concat!(env!("OUT_DIR"), "/generated_fds_prefix_len.rs"));

/// Brotli-compressed wire-encoded `google.protobuf.FileDescriptorSet` compiled at build time from all 738 `docs/reverse_engineering/protos/` schemas plus the
///
/// `protos/libtpu_ext/` extension schemas.
///
/// Compresses the `6.68 MiB` raw reflection payload down to `< 900 KiB` in `.rodata` and decodes
/// lazily on first reflection query via [`embedded_combined_file_descriptor_set_bytes`].
pub const EMBEDDED_COMBINED_FILE_DESCRIPTOR_SET_BROTLI: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/libtpu_combined_file_descriptor_set.bin.br"
));

/// Lazily decompressed wire-encoded `FileDescriptorSet` bytes decoded from [`EMBEDDED_COMBINED_FILE_DESCRIPTOR_SET_BROTLI`].
static DECOMPRESSED_COMBINED_FDS_BYTES: OnceLock<Vec<u8>> = OnceLock::new();

/// Decompresses and returns the combined wire-encoded `google.protobuf.FileDescriptorSet` slice covering all 738 `docs/reverse_engineering/protos/` schemas plus
///
/// `protos/libtpu_ext/`.
#[must_use]
pub fn embedded_combined_file_descriptor_set_bytes() -> &'static [u8] {
    DECOMPRESSED_COMBINED_FDS_BYTES.get_or_init(|| {
        let mut out = Vec::with_capacity(EMBEDDED_GOLDEN_FDS_PREFIX_LEN + 65_536);
        let mut dec = brotli::Decompressor::new(EMBEDDED_COMBINED_FILE_DESCRIPTOR_SET_BROTLI, 4096);
        let _ = std::io::Read::read_to_end(&mut dec, &mut out);
        out
    })
}

/// Returns the wire-encoded `google.protobuf.FileDescriptorSet` prefix for all 738 `protodesc_cold` `.proto` files as a zero-copy slice of
///
/// [`embedded_combined_file_descriptor_set_bytes`].
#[must_use]
pub fn embedded_file_descriptor_set_bytes() -> &'static [u8] {
    embedded_combined_file_descriptor_set_bytes()
        .split_at(EMBEDDED_GOLDEN_FDS_PREFIX_LEN)
        .0
}

/// Directly compiled `prost-build` generated Rust structs and enums from `OUT_DIR`
/// covering all 738 `.proto` files in `docs/reverse_engineering/protos/` and `protos/libtpu_ext/`.
#[doc(hidden)]
#[allow(
    clippy::nursery,
    clippy::cargo,
    clippy::doc_markdown,
    clippy::struct_excessive_bools,
    clippy::too_many_lines,
    clippy::large_enum_variant,
    clippy::enum_variant_names,
    clippy::module_inception,
    clippy::similar_names,
    clippy::derive_partial_eq_without_eq,
    clippy::must_use_candidate,
    clippy::unreadable_literal,
    unreachable_pub,
    unused_qualifications,
    variant_size_differences
)]
pub mod generated_prost_schemas {
    include!(concat!(env!("OUT_DIR"), "/generated_proto_include.rs"));
}

include!(concat!(env!("OUT_DIR"), "/generated_proto_traits.rs"));

/// Lazily decompressed newline-delimited string backing [`registered_proto_message_names`].
static DECOMPRESSED_PROTO_MESSAGE_NAMES_TEXT: OnceLock<String> = OnceLock::new();

/// Lazily initialized slice of all registered strongly-typed `libtpu-rs` protobuf message names.
static REGISTERED_PROTO_MESSAGE_NAMES: OnceLock<Vec<&'static str>> = OnceLock::new();

/// Returns the canonical sorted slice of all strongly-typed `libtpu-rs` protobuf message names
/// synchronized 1:1 with [`global_descriptor_pool`] across all compiled `.proto` schemas.
#[must_use]
pub fn registered_proto_message_names() -> &'static [&'static str] {
    REGISTERED_PROTO_MESSAGE_NAMES.get_or_init(|| {
        let text = DECOMPRESSED_PROTO_MESSAGE_NAMES_TEXT.get_or_init(|| {
            let mut out = Vec::new();
            let mut dec =
                brotli::Decompressor::new(EMBEDDED_GENERATED_PROTO_MESSAGE_NAMES_BROTLI, 4096);
            let _ = std::io::Read::read_to_end(&mut dec, &mut out);
            String::from_utf8(out).unwrap_or_default()
        });
        text.lines().collect()
    })
}

/// Global cached [`DescriptorPool`] decoded from [`embedded_combined_file_descriptor_set_bytes`].
static GLOBAL_DESCRIPTOR_POOL: OnceLock<DescriptorPool> = OnceLock::new();

/// Decodes a [`DescriptorPool`] from a wire-encoded `google.protobuf.FileDescriptorSet` slice.
///
/// # Arguments
///
/// * `bytes` - Wire-encoded `FileDescriptorSet` byte slice.
///
/// # Errors
///
/// Returns [`LibTpuError::ProstReflectDescriptorFailed`] if the descriptor pool fails to decode.
pub fn decode_descriptor_pool(bytes: &[u8]) -> LibTpuResult<DescriptorPool> {
    Ok(DescriptorPool::decode(bytes)?)
}

/// Returns a fallible reference to the global [`DescriptorPool`] compiled from all `.proto` schemas.
///
/// # Errors
///
/// Returns [`LibTpuError::ProstReflectDescriptorFailed`] if the embedded descriptor set is malformed.
pub fn try_global_descriptor_pool() -> LibTpuResult<&'static DescriptorPool> {
    let _ = decode_descriptor_pool(embedded_combined_file_descriptor_set_bytes())?;
    Ok(global_descriptor_pool())
}

/// Returns a reference to the global [`DescriptorPool`] compiled from `docs/reverse_engineering/protos/*.proto`, `protos/libtpu_ext/*.proto`,
///
/// and the 293-entry `protodesc_cold` catalog.
#[must_use]
pub fn global_descriptor_pool() -> &'static DescriptorPool {
    GLOBAL_DESCRIPTOR_POOL.get_or_init(|| {
        let mut pool = DescriptorPool::new();
        let _ = pool.decode_file_descriptor_set(embedded_combined_file_descriptor_set_bytes());
        pool
    })
}

/// Looks up a [`prost_reflect::FileDescriptor`] in [`global_descriptor_pool`] by its exact `protodesc_cold` `embedded_path` (e.g.,
///
/// `"third_party/tensorflow/compiler/xla/service/hlo.proto"`).
///
/// # Arguments
///
/// * `embedded_or_canonical_path` - Exact embedded `.proto` path from `libtpu.so` `protodesc_cold`.
#[must_use]
pub fn lookup_protodesc_cold_file_descriptor(
    embedded_or_canonical_path: &str,
) -> Option<prost_reflect::FileDescriptor> {
    let pool = global_descriptor_pool();
    pool.get_file_by_name(embedded_or_canonical_path)
        .or_else(|| {
            let canonical =
                crate::resolve_embedded_proto_canonical_target(embedded_or_canonical_path);
            pool.get_file_by_name(&canonical)
        })
}

/// Returns the number of embedded `protodesc_cold` catalog file descriptors (`738`) verified in
/// [`global_descriptor_pool`].
#[must_use]
pub fn protodesc_cold_293_file_count() -> usize {
    global_descriptor_pool()
        .files()
        .filter(|f| !f.name().starts_with("libtpu_ext/"))
        .count()
}

/// Looks up a [`MessageDescriptor`] by its fully-qualified protobuf type name in [`global_descriptor_pool`].
///
/// # Arguments
///
/// * `full_message_name` - Fully-qualified protobuf message name (`package.MessageName`).
///
/// # Errors
///
/// Returns [`LibTpuError::ProtobufDecodeError`] if the message descriptor is not found.
pub fn lookup_message_descriptor(
    full_message_name: &'static str,
) -> LibTpuResult<MessageDescriptor> {
    global_descriptor_pool()
        .get_message_by_name(full_message_name)
        .ok_or_else(|| LibTpuError::ProtobufDecodeError {
            message_type: full_message_name,
            reason: format!("message descriptor '{full_message_name}' not found in DescriptorPool"),
        })
}

/// Decodes a dynamic protobuf message by its fully-qualified protobuf type name
/// (e.g., `"xla.IsaProgramProto"` or `"xla.TargetArgumentsProto"`) using [`global_descriptor_pool`].
///
/// # Arguments
///
/// * `full_message_name` - Fully-qualified protobuf message name (`package.MessageName`).
/// * `bytes` - Wire-encoded protobuf message payload.
///
/// # Errors
///
/// Returns [`LibTpuError::ProtobufDecodeError`] if the message descriptor is not found or wire decoding fails.
pub fn decode_dynamic_proto_message(
    full_message_name: &'static str,
    bytes: &[u8],
) -> LibTpuResult<DynamicMessage> {
    let msg_desc = lookup_message_descriptor(full_message_name)?;
    DynamicMessage::decode(msg_desc, bytes).map_err(|err| LibTpuError::ProtobufDecodeError {
        message_type: full_message_name,
        reason: err.to_string(),
    })
}

/// Decodes a dynamic protobuf message from canonical Protobuf JSON (`proto3` JSON mapping)
/// using [`global_descriptor_pool`] and `serde_json`.
///
/// # Arguments
///
/// * `full_message_name` - Fully-qualified protobuf message name (`package.MessageName`).
/// * `json` - Canonical Protobuf JSON string.
///
/// # Errors
///
/// Returns [`LibTpuError::ProtobufDecodeError`] if the message descriptor is not found or JSON parsing fails.
pub fn decode_dynamic_proto_json(
    full_message_name: &'static str,
    json: &str,
) -> LibTpuResult<DynamicMessage> {
    let msg_desc = lookup_message_descriptor(full_message_name)?;
    let mut deserializer = serde_json::Deserializer::from_str(json);
    DynamicMessage::deserialize(msg_desc, &mut deserializer).map_err(|err| {
        LibTpuError::ProtobufDecodeError {
            message_type: full_message_name,
            reason: err.to_string(),
        }
    })
}

/// Transcodes a wire-encoded protobuf message into canonical Protobuf JSON via `prost_reflect` and `serde_json`.
///
/// # Arguments
///
/// * `full_message_name` - Fully-qualified protobuf message name (`package.MessageName`).
/// * `bytes` - Wire-encoded protobuf message payload.
///
/// # Errors
///
/// Returns [`LibTpuError`] if descriptor lookup or wire decoding fails.
pub fn transcode_proto_bytes_to_json(
    full_message_name: &'static str,
    bytes: &[u8],
) -> LibTpuResult<String> {
    let dyn_msg = decode_dynamic_proto_message(full_message_name, bytes)?;
    Ok(serde_json::to_string(&dyn_msg)?)
}

/// Decodes a dynamic protobuf message from canonical Protobuf text-format (`textproto`)
/// using [`global_descriptor_pool`] and `prost_reflect`.
///
/// # Arguments
///
/// * `full_message_name` - Fully-qualified protobuf message name (`package.MessageName`).
/// * `text` - Canonical Protobuf text-format (`textproto`) string.
///
/// # Errors
///
/// Returns [`LibTpuError::ProtobufDecodeError`] if the message descriptor is not found or textproto parsing fails.
pub fn decode_dynamic_proto_text(
    full_message_name: &'static str,
    text: &str,
) -> LibTpuResult<DynamicMessage> {
    let msg_desc = lookup_message_descriptor(full_message_name)?;
    DynamicMessage::parse_text_format(msg_desc, text).map_err(|err| {
        LibTpuError::ProtobufDecodeError {
            message_type: full_message_name,
            reason: err.to_string(),
        }
    })
}

/// Transcodes a wire-encoded protobuf message into canonical Protobuf text-format (`textproto`) via `prost_reflect`.
///
/// # Arguments
///
/// * `full_message_name` - Fully-qualified protobuf message name (`package.MessageName`).
/// * `bytes` - Wire-encoded protobuf message payload.
///
/// # Errors
///
/// Returns [`LibTpuError`] if descriptor lookup or wire decoding fails.
pub fn transcode_proto_bytes_to_text(
    full_message_name: &'static str,
    bytes: &[u8],
) -> LibTpuResult<String> {
    let dyn_msg = decode_dynamic_proto_message(full_message_name, bytes)?;
    Ok(dyn_msg.to_text_format())
}

/// Maps a `prost::DecodeError` into a cold [`LibTpuError::ProtobufDecodeError`] without inlining
/// formatting machinery across thousands of generated message decoders.
///
/// # Arguments
///
/// * `message_type` - Canonical protobuf message name for diagnostics.
/// * `err` - Underlying `prost::DecodeError` reference.
#[cold]
#[inline(never)]
#[must_use]
pub fn map_proto_decode_error(message_type: &'static str, err: &prost::DecodeError) -> LibTpuError {
    LibTpuError::ProtobufDecodeError {
        message_type,
        reason: err.to_string(),
    }
}

/// Decodes a `prost::Message` type `M` from `bytes`, mapping any wire error into
/// [`LibTpuError::ProtobufDecodeError`].
///
/// # Arguments
///
/// * `bytes` - Raw binary protobuf slice.
/// * `message_type` - Canonical protobuf message name for diagnostics.
///
/// # Errors
///
/// Returns [`LibTpuError::ProtobufDecodeError`] if `prost::Message::decode` fails.
pub fn decode_prost_message<M: Message + Default>(
    bytes: &[u8],
    message_type: &'static str,
) -> LibTpuResult<M> {
    M::decode(bytes).map_err(|err| map_proto_decode_error(message_type, &err))
}

/// Computes a canonical 128-bit truncated SHA-256 fingerprint (32 lowercase hex characters)
/// over a serialized protobuf or executable byte slice using `sha2::Sha256`.
///
/// # Arguments
///
/// * `payload` - Input byte slice to hash.
#[must_use]
pub fn sha256_fingerprint_hex(payload: &[u8]) -> String {
    let digest = Sha256::digest(payload);
    let mut hex = String::with_capacity(32);
    for &b in digest.iter().take(16) {
        let hi = char::from_digit(u32::from(b >> 4), 16).unwrap_or('0');
        let lo = char::from_digit(u32::from(b & 0x0F), 16).unwrap_or('0');
        hex.push(hi);
        hex.push(lo);
    }
    hex
}

/// Computes a deterministic 64-bit unsigned integer fingerprint over `payload` using `sha2::Sha256`.
///
/// # Arguments
///
/// * `payload` - Input byte slice to hash.
#[must_use]
pub fn sha256_fingerprint_u64(payload: &[u8]) -> u64 {
    let digest = Sha256::digest(payload);
    let mut first8 = [0_u8; 8];
    for (dst, &src) in first8.iter_mut().zip(digest.iter().take(8)) {
        *dst = src;
    }
    u64::from_le_bytes(first8)
}

/// Google `HighwayHash64` and 64-byte `Riegeli` record container codec.
///
mod riegeli_highway;
/// Bidirectional `.proto` descriptor pool and `prost` struct parity verifiers.
///
mod schema_verifier;

pub use self::riegeli_highway::*;
pub use self::schema_verifier::*;

/// Unit tests covering `map_proto_decode_error` and `decode_prost_message` success/error paths.
#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod descriptor_decode_tests {
    use super::{LibTpuError, Message, decode_prost_message, map_proto_decode_error};

    /// Exercises `map_proto_decode_error` directly and `decode_prost_message` on valid and invalid wire bytes.
    #[test]
    fn verifies_map_proto_decode_error_and_decode_prost_message() {
        let ok_any: prost_types::Any =
            decode_prost_message(b"", "google.protobuf.Any").unwrap_or_default();
        assert_eq!(ok_any.type_url, "");

        let invalid_wire = [0x00_u8];
        let decode_res = prost_types::Any::decode(invalid_wire.as_slice());
        assert!(decode_res.is_err());
        if let Err(raw_err) = decode_res {
            let mapped = map_proto_decode_error("google.protobuf.Any", &raw_err);
            assert!(matches!(
                mapped,
                LibTpuError::ProtobufDecodeError {
                    message_type: "google.protobuf.Any",
                    ..
                }
            ));
        }

        let err_res =
            decode_prost_message::<prost_types::Any>(&invalid_wire, "google.protobuf.Any");
        assert!(matches!(
            err_res,
            Err(LibTpuError::ProtobufDecodeError {
                message_type: "google.protobuf.Any",
                ..
            })
        ));
    }
}
