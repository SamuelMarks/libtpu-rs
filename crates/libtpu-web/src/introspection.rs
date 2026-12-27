//! 194,929-CSR Hardware Catalog, 741-File `.proto` Reflection & Structured JS Error Payloads (`introspection.rs`).
//!
//! Provides native-host testable core introspection and 29-`ElementType` packing/unpacking routines
//! backing [`crate::client::LibTpuWebClient`]:
//! - Structured `LibTpuWebErrorPayload` JSON serialization mapping [`LibTpuError`] into `JsValue`
//!   without panicking or throwing unstructured strings.
//! - Hardware CSR substring search across all 8 Cloud TPU generations (`V2`–`V7x`).
//! - Dynamic `.proto` schema reconstruction (`emit_proto_schema_core`) and binary-to-`ProtoJSON`
//!   transcoding (`transcode_proto_json_core`) over `libtpu-proto`'s 741-file `DescriptorPool`.
//! - Lossless / calibrated packing and unpacking between JavaScript `Float32Array` / `Uint8Array`
//!   and all **29** `OpenXLA` [`ElementType`]s.

use std::fmt::Write as _;

use libtpu_hal::registers::global_csr_register_catalog;
use libtpu_proto::global_descriptor_pool;
use libtpu_types::{ElementType, LibTpuError, LibTpuResult, TpuGeneration};
use prost_reflect::DynamicMessage;
use serde::Serialize;
#[cfg(target_family = "wasm")]
use wasm_bindgen::JsValue;

/// Structured JSON error envelope surfaced across the `wasm-bindgen` JS/TS boundary (`LibTpuWebErrorPayload`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct LibTpuWebErrorPayload {
    /// Canonical `PJRT_Error_Code` name (e.g., `"INVALID_ARGUMENT"`, `"RESOURCE_EXHAUSTED"`, `"INTERNAL"`).
    pub pjrt_code: String,
    /// Numeric `abseil` / gRPC canonical status code (`0..=16`).
    pub abseil_code: i32,
    /// Whether the failed operation is safe to retry.
    pub retriable: bool,
    /// Human-readable error message from [`LibTpuError`].
    pub message: String,
}

/// Converts a [`LibTpuError`] into a structured [`LibTpuWebErrorPayload`].
///
/// # Arguments
///
/// * `err` - Workspace [`LibTpuError`] value.
#[must_use]
pub fn build_web_error_payload(err: &LibTpuError) -> LibTpuWebErrorPayload {
    LibTpuWebErrorPayload {
        pjrt_code: format!("{:?}", err.pjrt_error_code()),
        abseil_code: err.abseil_status_code() as i32,
        retriable: err.is_retriable(),
        message: err.to_string(),
    }
}

/// Converts a [`LibTpuError`] into a `wasm_bindgen::JsValue` carrying serialized [`LibTpuWebErrorPayload`] JSON.
///
/// # Arguments
///
/// * `err` - Workspace [`LibTpuError`] value.
#[cfg(target_family = "wasm")]
#[must_use]
pub fn lib_tpu_error_to_js_value(err: &LibTpuError) -> JsValue {
    let payload = build_web_error_payload(err);
    let json = serde_json::to_string(&payload).unwrap_or_else(|_| err.to_string());
    JsValue::from_str(&json)
}

/// Parses a Cloud TPU generation string (`"v2"`, `"v3"`, `"v4"`, `"v4lite"`, `"v5e"`, `"v5p"`, `"v6e"`, `"v7x"`)
/// into a [`TpuGeneration`].
///
/// # Arguments
///
/// * `raw` - Case-insensitive generation identifier.
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if `raw` does not name a supported Cloud TPU generation.
pub fn parse_web_tpu_generation(raw: &str) -> LibTpuResult<TpuGeneration> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "v2" | "tpu_v2" | "jfc" => Ok(TpuGeneration::V2),
        "v3" | "tpu_v3" | "dfc" => Ok(TpuGeneration::V3),
        "v4" | "tpu_v4" | "pfc" => Ok(TpuGeneration::V4),
        "v4lite" | "v4i" | "tpu_v4lite" => Ok(TpuGeneration::V4Lite),
        "v5e" | "v5litepod" | "tpu_v5e" | "vfc" => Ok(TpuGeneration::V5e),
        "v5p" | "tpu_v5p" => Ok(TpuGeneration::V5p),
        "v6e" | "trillium" | "tpu_v6e" | "gfc" => Ok(TpuGeneration::V6e),
        "v7x" | "v7" | "ironwood" | "tpu_v7x" | "iwc" => Ok(TpuGeneration::V7x),
        _ => Err(LibTpuError::InvalidArgument {
            parameter: "generation",
            reason: format!("Unknown Cloud TPU generation '{raw}' (expected v2..v7x)"),
        }),
    }
}

/// Parses an `OpenXLA` element type mnemonic (`"F32"`, `"BF16"`, `"F16"`, `"F8E4M3FN"`, `"F4E2M1FN"`, `"S4"`, etc.)
/// across all 29 [`ElementType`]s.
///
/// # Arguments
///
/// * `raw` - Case-insensitive `OpenXLA` `PrimitiveType` mnemonic.
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if `raw` is not one of the 28 valid non-`Invalid` [`ElementType`]s.
pub fn parse_web_element_type(raw: &str) -> LibTpuResult<ElementType> {
    match raw.trim().to_ascii_uppercase().as_str() {
        "PRED" | "BOOL" => Ok(ElementType::Pred),
        "S2" => Ok(ElementType::S2),
        "S4" => Ok(ElementType::S4),
        "S8" | "I8" => Ok(ElementType::S8),
        "S16" | "I16" => Ok(ElementType::S16),
        "S32" | "I32" => Ok(ElementType::S32),
        "S64" | "I64" => Ok(ElementType::S64),
        "U2" => Ok(ElementType::U2),
        "U4" => Ok(ElementType::U4),
        "U8" => Ok(ElementType::U8),
        "U16" => Ok(ElementType::U16),
        "U32" => Ok(ElementType::U32),
        "U64" => Ok(ElementType::U64),
        "F16" => Ok(ElementType::F16),
        "F32" => Ok(ElementType::F32),
        "BF16" => Ok(ElementType::Bf16),
        "F64" => Ok(ElementType::F64),
        "C64" => Ok(ElementType::C64),
        "C128" => Ok(ElementType::C128),
        "TUPLE" => Ok(ElementType::Tuple),
        "TOKEN" => Ok(ElementType::Token),
        "F8E5M2" => Ok(ElementType::F8E5M2),
        "F8E4M3FN" => Ok(ElementType::F8E4M3Fn),
        "F8E4M3B11FNUZ" => Ok(ElementType::F8E4M3B11Fnuz),
        "F8E5M2FNUZ" => Ok(ElementType::F8E5M2Fnuz),
        "F8E4M3FNUZ" => Ok(ElementType::F8E4M3Fnuz),
        "F4E2M1FN" | "MXFP4" => Ok(ElementType::F4E2M1Fn),
        "F8E8M0FNU" | "E8M0" => Ok(ElementType::F8E8M0Fnu),
        _ => Err(LibTpuError::InvalidArgument {
            parameter: "dtype",
            reason: format!("Unsupported OpenXLA ElementType '{raw}'"),
        }),
    }
}

/// Packs a slice of `f32` values into raw little-endian device bytes for any of the 29 [`ElementType`]s.
///
/// # Arguments
///
/// * `values` - Host `f32` slice.
/// * `dtype` - Target [`ElementType`].
#[must_use]
pub fn pack_f32_slice_for_web_dtype(values: &[f32], dtype: ElementType) -> Vec<u8> {
    if dtype == ElementType::F32 {
        return bytemuck::cast_slice(values).to_vec();
    }
    let f64_vals: Vec<f64> = values.iter().map(|&v| f64::from(v)).collect();
    dtype.pack_subbyte_dense(&f64_vals)
}

/// Unpacks raw device bytes of any [`ElementType`] into an IEEE-754 `Vec<f32>`.
///
/// # Arguments
///
/// * `raw_bytes` - Raw little-endian tensor payload.
/// * `dtype` - Source [`ElementType`].
/// * `element_count` - Logical scalar element count.
#[must_use]
pub fn unpack_web_dtype_bytes_to_f32(
    raw_bytes: &[u8],
    dtype: ElementType,
    element_count: usize,
) -> Vec<f32> {
    #[allow(clippy::cast_possible_truncation)]
    dtype
        .unpack_subbyte_dense(raw_bytes, element_count)
        .into_iter()
        .map(|v| v as f32)
        .collect()
}

/// Searches the 194,929-entry Cloud TPU hardware CSR catalog by `generation` and case-insensitive `query`
/// and returns matching descriptors as a JSON array string (capped at 64 entries per query).
///
/// # Arguments
///
/// * `generation` - Generation name (`"v2"`..`"v7x"`).
/// * `query` - Case-insensitive CSR path substring (e.g., `"RUN_STATUS"`, `"PC"`, `"SYNC_FLAG"`).
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if `generation` is unrecognized.
pub fn lookup_csr_json_core(generation: &str, query: &str) -> LibTpuResult<String> {
    let tpu_gen = parse_web_tpu_generation(generation)?;
    let needle = query.trim().to_ascii_lowercase();
    let mut items = Vec::new();
    for entry in global_csr_register_catalog() {
        if entry.generation == tpu_gen
            && (needle.is_empty() || entry.full_path.to_ascii_lowercase().contains(&needle))
        {
            items.push(serde_json::json!({
                "generation": format!("{tpu_gen}"),
                "full_path": entry.full_path,
                "bar_index": entry.bar_index,
                "byte_offset": entry.byte_offset,
                "width_bits": entry.width_bits,
                "reset_value": entry.reset_value,
                "access": format!("{:?}", entry.access),
            }));
            if items.len() >= 64 {
                break;
            }
        }
    }
    Ok(serde_json::Value::Array(items).to_string())
}

/// Reconstructs human-readable `.proto` schema source for `full_message_name` from the embedded 741-file `DescriptorPool`.
///
/// # Arguments
///
/// * `full_message_name` - Fully-qualified protobuf message name (e.g., `"libtpu.ext.tpu.WgslExecutableBundleProto"`).
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if `full_message_name` does not exist in [`global_descriptor_pool`].
pub fn emit_proto_schema_core(full_message_name: &str) -> LibTpuResult<String> {
    emit_proto_schema_from_pool(global_descriptor_pool(), full_message_name)
}

/// Reconstructs human-readable `.proto` schema source for `full_message_name` from `pool`.
///
/// # Arguments
///
/// * `pool` - [`prost_reflect::DescriptorPool`] containing compiled file descriptors.
/// * `full_message_name` - Fully-qualified protobuf message name.
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if `full_message_name` is not present in `pool`.
pub(crate) fn emit_proto_schema_from_pool(
    pool: &prost_reflect::DescriptorPool,
    full_message_name: &str,
) -> LibTpuResult<String> {
    let trimmed = full_message_name.trim().trim_start_matches('.');
    let Some(msg) = pool.get_message_by_name(trimmed) else {
        return Err(LibTpuError::InvalidArgument {
            parameter: "fullMessageName",
            reason: format!("Message '{trimmed}' not found in embedded 741-file DescriptorPool"),
        });
    };
    let parent_file = msg.parent_file();
    let syntax_label = match parent_file.syntax() {
        prost_reflect::Syntax::Proto2 => "proto2",
        prost_reflect::Syntax::Proto3 => "proto3",
    };
    let mut out = String::with_capacity(512);
    let _ = writeln!(
        out,
        "// File: {}\nsyntax = \"{syntax_label}\";\npackage {};\n\nmessage {} {{",
        parent_file.name(),
        parent_file.package_name(),
        msg.name()
    );
    for field in msg.fields() {
        let card = if field.is_list() { "repeated " } else { "" };
        let _ = writeln!(
            out,
            "  {card}{:?} {} = {};",
            field.kind(),
            field.name(),
            field.number()
        );
    }
    out.push_str("}\n");
    Ok(out)
}

/// Dynamically transcodes wire-encoded binary protobuf `binary_bytes` of `full_message_name` into canonical `ProtoJSON`.
///
/// # Arguments
///
/// * `full_message_name` - Fully-qualified protobuf message name in [`global_descriptor_pool`].
/// * `binary_bytes` - Wire-encoded protobuf message bytes.
///
/// # Errors
///
/// Returns [`LibTpuError`] if `full_message_name` is unknown or `binary_bytes` is malformed.
pub fn transcode_proto_json_core(
    full_message_name: &str,
    binary_bytes: &[u8],
) -> LibTpuResult<String> {
    let pool = global_descriptor_pool();
    let trimmed = full_message_name.trim().trim_start_matches('.');
    let Some(msg_desc) = pool.get_message_by_name(trimmed) else {
        return Err(LibTpuError::InvalidArgument {
            parameter: "fullMessageName",
            reason: format!("Message '{trimmed}' not found in embedded DescriptorPool"),
        });
    };
    let dyn_msg = DynamicMessage::decode(msg_desc, binary_bytes).map_err(|err| {
        LibTpuError::InvalidArgument {
            parameter: "binaryBytes",
            reason: format!("Failed decoding '{trimmed}' protobuf payload: {err}"),
        }
    })?;
    serde_json::to_string_pretty(&dyn_msg).map_err(|err| LibTpuError::InvalidArgument {
        parameter: "binaryBytes",
        reason: format!("Failed serializing '{trimmed}' to ProtoJSON: {err}"),
    })
}
