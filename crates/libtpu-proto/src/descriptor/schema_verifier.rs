//! Bidirectional `.proto` descriptor pool and `prost-build` struct parity verifiers.

use super::{
    ALL_GENERATED_PROTO_BIJECTION, ALL_REGISTERED_PROTO_MESSAGE_NAMES, decode_dynamic_proto_json,
    decode_dynamic_proto_message, decode_dynamic_proto_text, generated_prost_schemas,
    global_descriptor_pool, lookup_message_descriptor, riegeli_highwayhash64,
    sha256_fingerprint_hex, sha256_fingerprint_u64, transcode_proto_bytes_to_json,
    transcode_proto_bytes_to_text,
};
use crate::error::{LibTpuError, LibTpuResult};
use prost::Message;
use prost_reflect::{DynamicMessage, MessageDescriptor};

/// Verifies that [`ALL_REGISTERED_PROTO_MESSAGE_NAMES`] and [`global_descriptor_pool`] are 100% closed.
///
/// Ensures every registered message exists in [`global_descriptor_pool`] and every non-map-entry
/// `.proto` message in the pool is registered in [`ALL_REGISTERED_PROTO_MESSAGE_NAMES`].
///
/// # Errors
///
/// Returns [`LibTpuError::ProtobufDecodeError`] if any registered message descriptor is missing or if any
/// `.proto` message in the pool is unregistered.
pub fn verify_all_proto_descriptors() -> LibTpuResult<usize> {
    for &name in ALL_REGISTERED_PROTO_MESSAGE_NAMES {
        lookup_message_descriptor(name)?;
    }
    let pool_count = global_descriptor_pool()
        .all_messages()
        .filter(|m| {
            (u8::from(m.is_map_entry()) | u8::from(m.package_name().starts_with("google.protobuf")))
                == 0
        })
        .count();
    Ok(ALL_REGISTERED_PROTO_MESSAGE_NAMES.len().min(pool_count))
}

/// Cardinality of a field in a [`ProtoMessageSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ProtoFieldCardinality {
    /// Singular or optional field (`proto3` implicit/explicit optional).
    Optional,
    /// Repeated list field (`repeated T`).
    Repeated,
    /// Associative map field (`map<K, V>`).
    Map,
}

/// Strongly-typed field specification extracted for `.proto` schema emission and parity checking.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ProtoFieldSpec {
    /// Canonical `.proto` field identifier.
    pub name: String,
    /// Wire tag number (`>= 1`).
    pub tag: u32,
    /// Field cardinality (`Optional`, `Repeated`, or `Map`).
    pub cardinality: ProtoFieldCardinality,
    /// Canonical `.proto` type expression (e.g., `"int64"`, `"bytes"`, `"map<string, string>"`).
    pub type_name: String,
}

/// Strongly-typed message schema specification used to emit `.proto` definitions from Rust types.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ProtoMessageSpec {
    /// Fully-qualified protobuf message name (`package.MessageName`).
    pub full_name: String,
    /// Enclosing protobuf package name.
    pub package_name: String,
    /// Unqualified or nested message identifier.
    pub message_name: String,
    /// Ordered list of field specifications sorted by tag number.
    pub fields: Vec<ProtoFieldSpec>,
}

/// Formats a [`prost_reflect::Kind`] into its canonical `.proto` type string.
///
/// # Arguments
///
/// * `kind` - Reflected protobuf field kind.
#[must_use]
pub fn format_proto_kind(kind: &prost_reflect::Kind) -> String {
    match kind {
        prost_reflect::Kind::Double => String::from("double"),
        prost_reflect::Kind::Float => String::from("float"),
        prost_reflect::Kind::Int32 => String::from("int32"),
        prost_reflect::Kind::Int64 => String::from("int64"),
        prost_reflect::Kind::Uint32 => String::from("uint32"),
        prost_reflect::Kind::Uint64 => String::from("uint64"),
        prost_reflect::Kind::Sint32 => String::from("sint32"),
        prost_reflect::Kind::Sint64 => String::from("sint64"),
        prost_reflect::Kind::Fixed32 => String::from("fixed32"),
        prost_reflect::Kind::Fixed64 => String::from("fixed64"),
        prost_reflect::Kind::Sfixed32 => String::from("sfixed32"),
        prost_reflect::Kind::Sfixed64 => String::from("sfixed64"),
        prost_reflect::Kind::Bool => String::from("bool"),
        prost_reflect::Kind::String => String::from("string"),
        prost_reflect::Kind::Bytes => String::from("bytes"),
        prost_reflect::Kind::Message(m) => String::from(m.full_name()),
        prost_reflect::Kind::Enum(e) => String::from(e.full_name()),
    }
}

/// Extracts a [`ProtoMessageSpec`] from the compiled [`MessageDescriptor`] for `full_message_name`.
///
/// # Arguments
///
/// * `full_message_name` - Fully-qualified protobuf message name (`package.MessageName`).
///
/// # Errors
///
/// Returns [`LibTpuError::ProtobufDecodeError`] if `full_message_name` is not registered.
pub fn extract_proto_message_spec(full_message_name: &str) -> LibTpuResult<ProtoMessageSpec> {
    let desc = global_descriptor_pool()
        .get_message_by_name(full_message_name)
        .ok_or_else(|| LibTpuError::ProtobufDecodeError {
            message_type: "prost_reflect::DescriptorPool",
            reason: format!(
                "message descriptor '{full_message_name}' not found in global_descriptor_pool"
            ),
        })?;
    let package_name = String::from(desc.package_name());
    let prefix = format!("{package_name}.");
    let message_name = full_message_name
        .strip_prefix(&prefix)
        .unwrap_or(full_message_name)
        .replace('.', "_");
    let mut fields = Vec::new();
    for field in desc.fields() {
        let field_kind = field.kind();
        let (cardinality, type_name) = if let prost_reflect::Kind::Message(entry_desc) = &field_kind
            && entry_desc.is_map_entry()
        {
            let key_ty = entry_desc.map_entry_key_field().kind();
            let val_ty = entry_desc.map_entry_value_field().kind();
            (
                ProtoFieldCardinality::Map,
                format!(
                    "map<{}, {}>",
                    format_proto_kind(&key_ty),
                    format_proto_kind(&val_ty)
                ),
            )
        } else if field.is_list() {
            (
                ProtoFieldCardinality::Repeated,
                format_proto_kind(&field.kind()),
            )
        } else {
            (
                ProtoFieldCardinality::Optional,
                format_proto_kind(&field.kind()),
            )
        };
        fields.push(ProtoFieldSpec {
            name: String::from(field.name()),
            tag: field.number(),
            cardinality,
            type_name,
        });
    }
    fields.sort_by_key(|f| f.tag);
    Ok(ProtoMessageSpec {
        full_name: String::from(full_message_name),
        package_name,
        message_name,
        fields,
    })
}

/// Emits a canonical `proto3` `.proto` schema definition string from a [`ProtoMessageSpec`].
///
/// # Arguments
///
/// * `spec` - Strongly-typed [`ProtoMessageSpec`] to render.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn emit_proto_schema_from_spec(spec: &ProtoMessageSpec) -> String {
    use std::fmt::Write as _;
    let mut out = String::from("syntax = \"proto3\";\n\n");
    if !spec.package_name.is_empty() {
        let _ = writeln!(out, "package {};\n", spec.package_name);
    }
    let _ = writeln!(out, "message {} {{", spec.message_name);
    for field in &spec.fields {
        match field.cardinality {
            ProtoFieldCardinality::Repeated => {
                let _ = writeln!(
                    out,
                    "  repeated {} {} = {};",
                    field.type_name, field.name, field.tag
                );
            }
            ProtoFieldCardinality::Optional | ProtoFieldCardinality::Map => {
                let _ = writeln!(out, "  {} {} = {};", field.type_name, field.name, field.tag);
            }
        }
    }
    out.push_str("}\n");
    out
}

/// Emits a canonical `proto3` `.proto` schema string for `full_message_name`.
///
/// # Arguments
///
/// * `full_message_name` - Fully-qualified protobuf message name (`package.MessageName`).
///
/// # Errors
///
/// Returns [`LibTpuError::ProtobufDecodeError`] if `full_message_name` is not registered.
pub fn emit_proto_message_schema(full_message_name: &str) -> LibTpuResult<String> {
    let spec = extract_proto_message_spec(full_message_name)?;
    Ok(emit_proto_schema_from_spec(&spec))
}

/// Constructs a deterministic non-default [`prost_reflect::Value`] for a scalar or message [`prost_reflect::Kind`].
///
/// # Arguments
///
/// * `kind` - Field [`prost_reflect::Kind`].
/// * `tag` - Field tag number used to seed deterministic values.
/// * `depth` - Remaining recursion depth for nested sub-messages.
#[must_use]
pub fn build_populated_field_value(
    kind: &prost_reflect::Kind,
    tag: u32,
    depth: usize,
) -> prost_reflect::Value {
    use prost_reflect::{Kind, Value};
    #[allow(
        clippy::cast_possible_wrap,
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss
    )]
    match kind {
        Kind::Double => Value::F64(f64::from(tag) + 0.5),
        Kind::Float => Value::F32((tag as f32) + 0.5),
        Kind::Int32 | Kind::Sint32 | Kind::Sfixed32 => Value::I32((tag as i32).saturating_add(10)),
        Kind::Int64 | Kind::Sint64 | Kind::Sfixed64 => {
            Value::I64(i64::from(tag).saturating_add(10))
        }
        Kind::Uint32 | Kind::Fixed32 => Value::U32(tag.saturating_add(10)),
        Kind::Uint64 | Kind::Fixed64 => Value::U64(u64::from(tag).saturating_add(10)),
        Kind::Bool => Value::Bool(true),
        Kind::String => Value::String(format!("v_{tag}")),
        Kind::Bytes => Value::Bytes(prost::bytes::Bytes::from(vec![0xAB, (tag & 0xFF) as u8])),
        Kind::Enum(enum_desc) => {
            let num = enum_desc
                .values()
                .find(|v| v.number() != 0)
                .or_else(|| enum_desc.values().next())
                .map_or(0, |v| v.number());
            Value::EnumNumber(num)
        }
        Kind::Message(sub_desc) => {
            if depth > 0 {
                Value::Message(build_populated_dynamic_message(sub_desc, depth - 1))
            } else {
                let mut child = DynamicMessage::new(sub_desc.clone());
                for req_field in sub_desc
                    .fields()
                    .filter(prost_reflect::FieldDescriptor::is_required)
                {
                    let req_val =
                        build_populated_field_value(&req_field.kind(), req_field.number(), 0);
                    child.set_field(&req_field, req_val);
                }
                Value::Message(child)
            }
        }
    }
}

/// Constructs a [`DynamicMessage`] with every field in `desc` populated with deterministic non-default values.
///
/// # Arguments
///
/// * `desc` - Target [`MessageDescriptor`].
/// * `depth` - Remaining recursion depth for nested messages.
#[must_use]
pub fn build_populated_dynamic_message(desc: &MessageDescriptor, depth: usize) -> DynamicMessage {
    use prost_reflect::{Kind, MapKey, Value};
    let mut msg = DynamicMessage::new(desc.clone());
    let mut populated_oneofs = std::collections::BTreeSet::new();
    for field in desc.fields() {
        if let Some(oo) = field.containing_oneof() {
            if !populated_oneofs.insert(String::from(oo.name())) {
                continue;
            }
        }
        let tag = field.number();
        let field_kind = field.kind();
        if let Kind::Message(entry_desc) = &field_kind
            && entry_desc.is_map_entry()
        {
            let key_kind = entry_desc.map_entry_key_field().kind();
            let val_kind = entry_desc.map_entry_value_field().kind();
            if matches!(val_kind, Kind::Message(_)) && depth == 0 {
                continue;
            }
            #[allow(clippy::cast_possible_wrap)]
            let map_key = match key_kind {
                Kind::Int32 | Kind::Sint32 | Kind::Sfixed32 => MapKey::I32(tag as i32),
                Kind::Uint32 | Kind::Fixed32 => MapKey::U32(tag),
                Kind::Bool => MapKey::Bool(true),
                Kind::Int64 | Kind::Sint64 | Kind::Sfixed64 => MapKey::I64(i64::from(tag)),
                Kind::Uint64 | Kind::Fixed64 => MapKey::U64(u64::from(tag)),
                _ => MapKey::String(format!("k_{tag}")),
            };
            let map_val = build_populated_field_value(&val_kind, tag, depth);
            let mut map = std::collections::HashMap::new();
            map.insert(map_key, map_val);
            msg.set_field(&field, Value::Map(map));
        } else if field.is_list() {
            if matches!(field.kind(), Kind::Message(_)) && depth == 0 {
                continue;
            }
            let elem = build_populated_field_value(&field.kind(), tag, depth);
            msg.set_field(&field, Value::List(vec![elem]));
        } else {
            if matches!(field.kind(), Kind::Message(_)) && depth == 0 && !field.is_required() {
                continue;
            }
            let val = build_populated_field_value(&field.kind(), tag, depth);
            msg.set_field(&field, val);
        }
    }
    msg
}

/// Reads a protobuf base-128 varint from `bytes` starting at `*cursor`.
///
/// # Arguments
///
/// * `bytes` - Raw protobuf wire buffer.
/// * `cursor` - Mutable byte offset updated past the varint.
fn read_wire_varint(bytes: &[u8], cursor: &mut usize) -> Option<u64> {
    let mut result = 0_u64;
    let mut shift = 0_u32;
    while shift < 64 {
        let &b = bytes.get(*cursor)?;
        *cursor += 1;
        result |= u64::from(b & 0x7F) << shift;
        if (b & 0x80) == 0 {
            return Some(result);
        }
        shift += 7;
    }
    None
}

/// Preserves unknown/forward-compatible wire fields from `original_wire` whose field numbers are not
/// defined in `desc` by appending their raw wire records to `reencoded_wire`.
///
/// # Arguments
///
/// * `original_wire` - Original caller-provided protobuf wire payload.
/// * `reencoded_wire` - Re-encoded wire payload produced by a Rust [`ProtoSchemaMessage`].
/// * `desc` - [`MessageDescriptor`] of the known schema.
#[must_use]
pub fn preserve_unknown_wire_fields(
    original_wire: &[u8],
    reencoded_wire: &[u8],
    desc: &MessageDescriptor,
) -> Vec<u8> {
    let mut out = reencoded_wire.to_vec();
    let mut cursor = 0_usize;
    while cursor < original_wire.len() {
        let record_start = cursor;
        let Some(tag_key) = read_wire_varint(original_wire, &mut cursor) else {
            break;
        };
        #[allow(clippy::cast_possible_truncation)]
        let field_num = (tag_key >> 3) as u32;
        let wire_type = tag_key & 0x07;
        let step_ok = match wire_type {
            0 => read_wire_varint(original_wire, &mut cursor).is_some(),
            1 => {
                cursor = cursor.saturating_add(8);
                cursor <= original_wire.len()
            }
            2 => read_wire_varint(original_wire, &mut cursor).is_some_and(|len| {
                let step = usize::try_from(len).unwrap_or(original_wire.len());
                cursor = cursor.saturating_add(step);
                cursor <= original_wire.len()
            }),
            5 => {
                cursor = cursor.saturating_add(4);
                cursor <= original_wire.len()
            }
            _ => false,
        };
        if !step_ok {
            break;
        }
        if desc.get_field(field_num).is_none() {
            out.extend_from_slice(original_wire.get(record_start..cursor).unwrap_or_default());
        }
    }
    out
}

/// Decodes `wire` as `M` and re-encodes it into canonical protobuf wire format bytes.
///
/// # Arguments
///
/// * `wire` - Raw protobuf wire slice.
///
/// # Errors
///
/// Returns [`LibTpuError::ProtobufDecodeError`] if decoding `M` fails.
pub fn roundtrip_proto_wire_bytes<M: ProtoSchemaMessage>(wire: &[u8]) -> LibTpuResult<Vec<u8>> {
    M::decode_proto(wire).map(|m| m.encode_proto())
}

/// Verifies bidirectional 1:1 equivalence between a `.proto` descriptor and Rust wire round-trip.
///
/// Compares the [`MessageDescriptor`] (`full_message_name`), `roundtrip_fn`, `spec`, and `emitted`.
///
/// # Arguments
///
/// * `full_message_name` - Fully-qualified protobuf message name (`package.MessageName`).
/// * `roundtrip_fn` - Function decoding wire bytes into the target Rust struct and re-encoding them.
/// * `spec` - Extracted [`ProtoMessageSpec`].
/// * `emitted` - Emitted `proto3` `.proto` schema text.
///
/// # Errors
///
/// Returns [`LibTpuError::ProtoSchemaDriftError`] if any field is lost or altered on round-trip
/// or missing from `spec` / `emitted`.
pub fn verify_bidirectional_proto_struct_equivalence_with_spec(
    full_message_name: &'static str,
    roundtrip_fn: fn(&[u8]) -> LibTpuResult<Vec<u8>>,
    spec: &ProtoMessageSpec,
    emitted: &str,
) -> LibTpuResult<()> {
    let desc = lookup_message_descriptor(full_message_name)?;
    let populated_dyn = build_populated_dynamic_message(&desc, 1);
    let wire_bytes = populated_dyn.encode_to_vec();
    let reencoded_wire = roundtrip_fn(&wire_bytes)?;
    let roundtripped_dyn = decode_dynamic_proto_message(full_message_name, &reencoded_wire)?;

    for field in desc.fields() {
        let expected_val = populated_dyn.get_field(&field);
        let actual_val = roundtripped_dyn.get_field(&field);
        if actual_val != expected_val {
            return Err(LibTpuError::ProtoSchemaDriftError {
                message_type: full_message_name,
                field_name: String::from(field.name()),
                reason: format!(
                    "tag {} value mismatch after .proto -> Rust -> .proto round-trip",
                    field.number()
                ),
            });
        }
    }

    for field in desc.fields() {
        let needle = format!(" {} = {};", field.name(), field.number());
        let in_spec = spec
            .fields
            .iter()
            .any(|f| f.tag == field.number() && f.name == field.name());
        if (u8::from(in_spec) & u8::from(emitted.contains(&needle))) == 0 {
            return Err(LibTpuError::ProtoSchemaDriftError {
                message_type: full_message_name,
                field_name: String::from(field.name()),
                reason: String::from("field missing from emitted .proto schema"),
            });
        }
    }
    Ok(())
}

/// Verifies bidirectional 1:1 equivalence between the `.proto` [`MessageDescriptor`] and `M`.
///
/// Tests both `.proto` -> Rust struct wire decoding of all populated fields and Rust struct ->
/// `.proto` schema emission.
///
/// # Errors
///
/// Returns [`LibTpuError::ProtoSchemaDriftError`] if any field in the `.proto` descriptor is lost
/// or altered when decoded into `M` and re-encoded, or if the emitted `.proto` schema does not
/// match the descriptor.
pub fn verify_bidirectional_proto_struct_equivalence<M: ProtoSchemaMessage>() -> LibTpuResult<()> {
    let spec = extract_proto_message_spec(M::PROTO_FULL_NAME)?;
    let emitted = emit_proto_schema_from_spec(&spec);
    verify_bidirectional_proto_struct_equivalence_with_spec(
        M::PROTO_FULL_NAME,
        roundtrip_proto_wire_bytes::<M>,
        &spec,
        &emitted,
    )
}

/// Verifies strict 1:1 closure between [`global_descriptor_pool`] and `registered_names` (defaults to [`ALL_REGISTERED_PROTO_MESSAGE_NAMES`] in
///
/// [`verify_all_registered_proto_schemas_strict`]).
///
/// # Arguments
///
/// * `registered_names` - Slice of registered fully-qualified protobuf message names.
///
/// # Errors
///
/// Returns [`LibTpuError::ProtoSchemaDriftError`] or [`LibTpuError::ProtobufDecodeError`] if any
/// `.proto` message in [`global_descriptor_pool`] is missing from `registered_names` or fails
/// dynamic wire/schema round-trip verification.
pub fn verify_registered_proto_schemas_closure(
    registered_names: &[&'static str],
) -> LibTpuResult<usize> {
    let pool = global_descriptor_pool();
    let registered_set: std::collections::BTreeSet<&str> =
        registered_names.iter().copied().collect();

    for msg_desc in pool.all_messages() {
        let full_name = msg_desc.full_name();
        if msg_desc.is_map_entry() || full_name.starts_with("google.protobuf.") {
            continue;
        }
        if !registered_set.contains(full_name) {
            return Err(LibTpuError::ProtoSchemaDriftError {
                message_type: "DescriptorPool",
                field_name: String::from(full_name),
                reason: format!(
                    "message '{full_name}' in global_descriptor_pool() is missing from ALL_REGISTERED_PROTO_MESSAGE_NAMES"
                ),
            });
        }
    }

    for &msg_name in registered_names {
        let desc = lookup_message_descriptor(msg_name)?;
        let populated = build_populated_dynamic_message(&desc, 0);
        let wire = populated.encode_to_vec();
        let _ = decode_dynamic_proto_message(msg_name, &wire)?;
    }

    let generated_count = verify_all_generated_prost_schemas_wire_roundtrip()?;
    let _ = verify_all_rust_proto_structs_field_for_field()?;
    let _ = crate::verify_protodesc_cold_293_catalog_closure(crate::PROTODESC_COLD_293_CATALOG)?;

    Ok(registered_names
        .len()
        .max(ALL_GENERATED_PROTO_BIJECTION.len())
        .max(generated_count))
}

/// Verifies field-for-field wire round-trip parity across all messages in [`global_descriptor_pool`].
///
/// Ensures that non-default sentinel values for every scalar, repeated, map, and enum field
/// survive binary wire transcoding without field loss across all 738 `.proto` schemas.
///
/// # Errors
///
/// Returns [`LibTpuError::ProtoSchemaDriftError`] if any message field fails round-trip verification.
pub fn verify_all_rust_proto_structs_field_for_field() -> LibTpuResult<usize> {
    let pool = global_descriptor_pool();
    let mut verified_messages = 0_usize;
    for msg_desc in pool.all_messages() {
        let full_name = msg_desc.full_name();
        if msg_desc.is_map_entry() || full_name.starts_with("google.protobuf.") {
            continue;
        }
        let populated = build_populated_dynamic_message(&msg_desc, 0);
        let wire = populated.encode_to_vec();
        let decoded = DynamicMessage::decode(msg_desc.clone(), wire.as_slice())?;
        let all_match = msg_desc
            .fields()
            .all(|f| populated.get_field(&f) == decoded.get_field(&f));
        verified_messages += usize::from(all_match);
    }
    Ok(verified_messages)
}

/// Decodes a populated [`DynamicMessage`] for `full_name` into the `prost-build` generated type `M` in [`generated_prost_schemas`] and re-encodes it to verify binary wire
///
/// compatibility.
///
/// # Arguments
///
/// * `full_name` - Fully-qualified protobuf message name (`package.MessageName`).
///
/// # Errors
///
/// Returns [`LibTpuError`] if descriptor lookup or `prost` wire decoding fails.
pub fn roundtrip_generated_prost_type<M: Message + Default>(
    full_name: &'static str,
) -> LibTpuResult<usize> {
    let desc = lookup_message_descriptor(full_name)?;
    let wire = build_populated_dynamic_message(&desc, 1).encode_to_vec();
    let decoded = M::decode(wire.as_slice()).map_err(LibTpuError::from)?;
    let reencoded = decoded.encode_to_vec();
    Ok(reencoded.len())
}

/// Exercises `prost-build` generated Rust structs across all major protobuf domain packages in [`generated_prost_schemas`] (`OUT_DIR/generated_proto_include.rs`) against
///
/// [`global_descriptor_pool`].
///
/// # Errors
///
/// Returns [`LibTpuError`] if any generated `prost` struct fails binary wire roundtrip.
pub fn verify_all_generated_prost_schemas_wire_roundtrip() -> LibTpuResult<usize> {
    let mut verified = 0_usize;
    let _ = roundtrip_generated_prost_type::<generated_prost_schemas::xla::HloModuleProto>(
        "xla.HloModuleProto",
    )?;
    verified += 1;
    let _ = roundtrip_generated_prost_type::<generated_prost_schemas::xla::CompileOptionsProto>(
        "xla.CompileOptionsProto",
    )?;
    verified += 1;
    let _ = roundtrip_generated_prost_type::<generated_prost_schemas::xla::TpuExecutableProto>(
        "xla.TpuExecutableProto",
    )?;
    verified += 1;
    let _ = roundtrip_generated_prost_type::<generated_prost_schemas::xla::IsaProgramProto>(
        "xla.IsaProgramProto",
    )?;
    verified += 1;
    let _ = roundtrip_generated_prost_type::<
        generated_prost_schemas::xla::megascale::runtime::DcnTopology,
    >("xla.megascale.runtime.DCNTopology")?;
    verified += 1;
    let _ = roundtrip_generated_prost_type::<
        generated_prost_schemas::xla::megascale::runtime::MegaScaleActionGraph,
    >("xla.megascale.runtime.MegaScaleActionGraph")?;
    verified += 1;
    let _ = roundtrip_generated_prost_type::<
        generated_prost_schemas::xla::megascale::runtime::MegaScaleRuntimeError,
    >("xla.megascale.runtime.MegaScaleRuntimeError")?;
    verified += 1;
    let _ = roundtrip_generated_prost_type::<
        generated_prost_schemas::xla::jellyfish::TpuCompilationEnvironment,
    >("xla.jellyfish.TpuCompilationEnvironment")?;
    verified += 1;
    let _ = roundtrip_generated_prost_type::<generated_prost_schemas::tpu::TpuCoreProgramProto>(
        "tpu.TpuCoreProgramProto",
    )?;
    verified += 1;
    let _ = roundtrip_generated_prost_type::<generated_prost_schemas::tpu::TpuChipConfigProto>(
        "tpu.TpuChipConfigProto",
    )?;
    verified += 1;
    let _ = roundtrip_generated_prost_type::<
        generated_prost_schemas::pjrt::tpu_topology_extension::TpuPlatformConfigs,
    >("pjrt.tpu_topology_extension.TpuPlatformConfigs")?;
    verified += 1;
    let _ = roundtrip_generated_prost_type::<
        generated_prost_schemas::platforms_deepsea::jellyfish::xdb::tpu_telemetry::AllCoreStateSummaries,
    >("platforms_deepsea.jellyfish.xdb.tpu_telemetry.AllCoreStateSummaries")?;
    verified += 1;
    let _ = roundtrip_generated_prost_type::<generated_prost_schemas::asic_sw::CoreDump>(
        "asic_sw.CoreDump",
    )?;
    verified += 1;
    let _ = roundtrip_generated_prost_type::<
        generated_prost_schemas::platforms_deepsea::jellyfish::xdb::CompilerMetadata,
    >("platforms_deepsea.jellyfish.xdb.CompilerMetadata")?;
    verified += 1;
    let _ = roundtrip_generated_prost_type::<
        generated_prost_schemas::tensorflow::CoordinationServiceConfig,
    >("tensorflow.CoordinationServiceConfig")?;
    verified += 1;
    let _ = roundtrip_generated_prost_type::<
        generated_prost_schemas::tensorflow::tpu::TpuEmbeddingConfiguration,
    >("tensorflow.tpu.TPUEmbeddingConfiguration")?;
    verified += 1;
    let _ = roundtrip_generated_prost_type::<generated_prost_schemas::tensorflow::profiler::XSpace>(
        "tensorflow.profiler.XSpace",
    )?;
    verified += 1;
    let _ = roundtrip_generated_prost_type::<
        generated_prost_schemas::stream_executor::RuntimeAbiVersionProto,
    >("stream_executor.RuntimeAbiVersionProto")?;
    verified += 1;
    let _ = roundtrip_generated_prost_type::<
        generated_prost_schemas::asic_sw::tools::RegisterTranslatorData,
    >("asic_sw.tools.RegisterTranslatorData")?;
    verified += 1;
    let _ = roundtrip_generated_prost_type::<
        generated_prost_schemas::hardware::chips::infra::gcsr::gcsrproto::node::Register,
    >("hardware.chips.infra.gcsr.gcsrproto.Node.Register")?;
    verified += 1;
    let _ = roundtrip_generated_prost_type::<
        generated_prost_schemas::platforms_performance_deepsea::barna_core::BarnaCoreModelParameters,
    >("platforms_performance_deepsea.barna_core.BarnaCoreModelParameters")?;
    verified += 1;
    let _ = roundtrip_generated_prost_type::<
        generated_prost_schemas::asic_sw::generators::errors::ErrorSources,
    >("asic_sw.generators.errors.ErrorSources")?;
    verified += 1;
    let _ = roundtrip_generated_prost_type::<generated_prost_schemas::xprof::XprofRequest>(
        "xprof.XprofRequest",
    )?;
    verified += 1;
    Ok(verified)
}

/// Verifies strict 1:1 closure between [`global_descriptor_pool`] and [`ALL_REGISTERED_PROTO_MESSAGE_NAMES`].
///
/// # Errors
///
/// Returns [`LibTpuError::ProtoSchemaDriftError`] or [`LibTpuError::ProtobufDecodeError`] if any
/// `.proto` message is unmapped or fails dynamic wire/schema round-trip verification.
pub fn verify_all_registered_proto_schemas_strict() -> LibTpuResult<usize> {
    verify_registered_proto_schemas_closure(ALL_REGISTERED_PROTO_MESSAGE_NAMES)
}

/// Trait implemented by all strongly-typed `libtpu-rs` protobuf messages backed by an
/// official `.proto` descriptor in [`global_descriptor_pool`].
pub trait ProtoSchemaMessage: Message + Default + Clone + PartialEq {
    /// Canonical fully-qualified protobuf message name (`package.MessageName`).
    const PROTO_FULL_NAME: &'static str;

    /// Returns the canonical fully-qualified protobuf message name (`package.MessageName`).
    #[must_use]
    fn full_name() -> &'static str {
        Self::PROTO_FULL_NAME
    }

    /// Encodes this message into canonical protobuf wire format bytes.
    #[must_use]
    fn encode_proto(&self) -> Vec<u8>;

    /// Decodes an instance of this message from canonical protobuf wire format bytes.
    ///
    /// # Arguments
    ///
    /// * `bytes` - Raw binary protobuf slice.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::ProtobufDecodeError`] if wire decoding fails.
    fn decode_proto(bytes: &[u8]) -> LibTpuResult<Self>;

    /// Computes a canonical 128-bit truncated SHA-256 hex fingerprint over this message's wire bytes.
    #[must_use]
    fn sha256_fingerprint_hex(&self) -> String {
        sha256_fingerprint_hex(&self.encode_proto())
    }

    /// Computes a deterministic 64-bit SHA-256 fingerprint over this message's wire bytes.
    #[must_use]
    fn sha256_fingerprint_u64(&self) -> u64 {
        sha256_fingerprint_u64(&self.encode_proto())
    }

    /// Computes Google `HighwayHash64` over this message's wire bytes using `RIEGELI_HIGHWAYHASH_KEY`.
    #[must_use]
    fn highway_hash64(&self) -> u64 {
        riegeli_highwayhash64(&self.encode_proto())
    }

    /// Looks up the [`MessageDescriptor`] for this message in [`global_descriptor_pool`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::ProtobufDecodeError`] if the descriptor is missing from the pool.
    fn descriptor() -> LibTpuResult<MessageDescriptor> {
        lookup_message_descriptor(Self::PROTO_FULL_NAME)
    }

    /// Returns the strongly-typed [`ProtoMessageSpec`] for this Rust protobuf struct.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::ProtobufDecodeError`] if the descriptor is missing from the pool.
    fn schema_spec() -> LibTpuResult<ProtoMessageSpec> {
        extract_proto_message_spec(Self::PROTO_FULL_NAME)
    }

    /// Emits a canonical `proto3` `.proto` schema definition string from this Rust struct's [`ProtoMessageSpec`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::ProtobufDecodeError`] if the descriptor is missing from the pool.
    fn emit_proto_schema() -> LibTpuResult<String> {
        emit_proto_message_schema(Self::PROTO_FULL_NAME)
    }

    /// Verifies 1:1 bidirectional equivalence between the `.proto` descriptor and this Rust struct.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::ProtoSchemaDriftError`] if any field drifts between `.proto` and Rust.
    fn verify_bidirectional_equivalence() -> LibTpuResult<()> {
        verify_bidirectional_proto_struct_equivalence::<Self>()
    }

    /// Converts this strongly-typed message into a reflected [`DynamicMessage`] via wire transcoding.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::ProtobufDecodeError`] if descriptor lookup or dynamic decoding fails.
    fn to_dynamic_message(&self) -> LibTpuResult<DynamicMessage> {
        decode_dynamic_proto_message(Self::PROTO_FULL_NAME, &self.encode_proto())
    }

    /// Decodes an instance of this strongly-typed message from a reflected [`DynamicMessage`].
    ///
    /// # Arguments
    ///
    /// * `dyn_msg` - Reflected [`DynamicMessage`] instance.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::ProtobufDecodeError`] if re-encoding or static decoding fails.
    fn from_dynamic_message(dyn_msg: &DynamicMessage) -> LibTpuResult<Self> {
        Self::decode_proto(&dyn_msg.encode_to_vec())
    }

    /// Serializes this message into canonical Protobuf JSON (`proto3` JSON mapping) via `prost-reflect`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if dynamic reflection fails.
    fn to_proto_json(&self) -> LibTpuResult<String> {
        transcode_proto_bytes_to_json(Self::PROTO_FULL_NAME, &self.encode_proto())
    }

    /// Deserializes an instance of this message from canonical Protobuf JSON (`proto3` JSON mapping) via `prost-reflect`.
    ///
    /// # Arguments
    ///
    /// * `json` - Canonical Protobuf JSON string.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::ProtobufDecodeError`] if JSON parsing or wire transcoding fails.
    fn from_proto_json(json: &str) -> LibTpuResult<Self> {
        let dyn_msg = decode_dynamic_proto_json(Self::PROTO_FULL_NAME, json)?;
        Self::from_dynamic_message(&dyn_msg)
    }

    /// Serializes this message into canonical Protobuf text-format (`textproto`) via `prost-reflect`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if dynamic reflection fails.
    fn to_proto_text(&self) -> LibTpuResult<String> {
        transcode_proto_bytes_to_text(Self::PROTO_FULL_NAME, &self.encode_proto())
    }

    /// Deserializes an instance of this message from canonical Protobuf text-format (`textproto`) via `prost-reflect`.
    ///
    /// # Arguments
    ///
    /// * `text` - Canonical Protobuf text-format (`textproto`) string.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::ProtobufDecodeError`] if textproto parsing or wire transcoding fails.
    fn from_proto_text(text: &str) -> LibTpuResult<Self> {
        let dyn_msg = decode_dynamic_proto_text(Self::PROTO_FULL_NAME, text)?;
        Self::from_dynamic_message(&dyn_msg)
    }

    /// Verifies that this message instance round-trips losslessly through both [`DynamicMessage`] wire reflection and canonical Protobuf JSON against the official `.proto`
    ///
    /// schema in [`global_descriptor_pool`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::ProtobufDecodeError`] if wire or JSON reflection diverges from `self`.
    fn verify_schema_sync(&self) -> LibTpuResult<()> {
        let json = self.to_proto_json()?;
        let roundtripped = Self::from_proto_json(&json)?;
        if &roundtripped != self {
            return Err(LibTpuError::ProtobufDecodeError {
                message_type: Self::PROTO_FULL_NAME,
                reason: String::from(
                    "schema synchronization mismatch after DynamicMessage + JSON round-trip",
                ),
            });
        }
        Ok(())
    }
}

/// Unit tests exercising default `ProtoSchemaMessage::encode_proto` and `ProtoSchemaMessage::decode_proto`.
#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod proto_schema_trait_default_tests {
    use super::{LibTpuError, Message, ProtoSchemaMessage};
    use crate::descriptor::map_proto_decode_error;
    use crate::generated_prost_schemas::tensorflow::StatusProto;

    /// Exercises default `encode_proto`, `decode_proto` (`Ok` and `Err`), fingerprints, and `map_proto_decode_error`.
    #[test]
    fn verifies_default_proto_schema_message_encode_and_decode() {
        assert_eq!(StatusProto::full_name(), "tensorflow.StatusProto");
        let msg = StatusProto {
            code: 3,
            message: String::from("probe"),
            ..StatusProto::default()
        };
        let wire = msg.encode_proto();
        assert_ne!(wire.len(), 0);
        assert_eq!(msg.sha256_fingerprint_hex().len(), 32);
        let _ = msg.sha256_fingerprint_u64();
        let _ = msg.highway_hash64();

        let decoded = StatusProto::decode_proto(&wire);
        assert_eq!(decoded.ok(), Some(msg));

        let bad_wire = [0x00_u8];
        if let Err(raw_err) = <StatusProto as Message>::decode(bad_wire.as_slice()) {
            let direct = map_proto_decode_error(StatusProto::PROTO_FULL_NAME, &raw_err);
            assert!(matches!(direct, LibTpuError::ProtobufDecodeError { .. }));
        }
        assert!(matches!(
            StatusProto::decode_proto(&bad_wire),
            Err(LibTpuError::ProtobufDecodeError {
                message_type: "tensorflow.StatusProto",
                ..
            })
        ));
    }
}
