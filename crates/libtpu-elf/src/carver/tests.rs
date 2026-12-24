//! Unit tests for `protodesc_cold`, `FileWrapper` MD5 TOC, and MMIO trace symbolization.

#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use std::fmt::Write as _;
use std::io::Read as _;

use crate::proto::TpuGenerationProtoExt as _;
use prost_types::{
    DescriptorProto, EnumDescriptorProto, EnumValueDescriptorProto, FieldDescriptorProto,
};

#[test]
fn test_carve_protodesc_cold_and_filewrapper_toc() {
    let fd1 = FileDescriptorProto {
        name: Some(String::from("xla_data.proto")),
        package: Some(String::from("xla")),
        syntax: Some(String::from("proto3")),
        dependency: vec![String::from("base.proto")],
        enum_type: vec![EnumDescriptorProto {
            name: Some(String::from("PrimitiveType")),
            value: vec![EnumValueDescriptorProto {
                name: Some(String::from("PRIMITIVE_TYPE_INVALID")),
                number: Some(0),
                options: None,
            }],
            options: None,
            reserved_range: Vec::new(),
            reserved_name: Vec::new(),
        }],
        message_type: vec![DescriptorProto {
            name: Some(String::from("TileProto")),
            field: vec![FieldDescriptorProto {
                name: Some(String::from("dimensions")),
                number: Some(1),
                type_name: Some(String::from("int64")),
                ..FieldDescriptorProto::default()
            }],
            ..DescriptorProto::default()
        }],
        ..FileDescriptorProto::default()
    };
    let fd2 = FileDescriptorProto {
        name: Some(String::from("hlo.proto")),
        package: None,
        syntax: None,
        enum_type: vec![EnumDescriptorProto {
            name: None,
            value: vec![EnumValueDescriptorProto {
                name: None,
                number: None,
                options: None,
            }],
            ..EnumDescriptorProto::default()
        }],
        message_type: vec![DescriptorProto {
            name: None,
            field: vec![FieldDescriptorProto {
                name: None,
                number: None,
                type_name: Some(String::new()),
                ..FieldDescriptorProto::default()
            }],
            ..DescriptorProto::default()
        }],
        ..FileDescriptorProto::default()
    };

    let mut proto_sec = vec![0x00, 0xFF];
    proto_sec.extend_from_slice(&fd1.encode_to_vec());
    proto_sec.extend_from_slice(&[0x50, 0x00]);
    proto_sec.extend_from_slice(&fd2.encode_to_vec());
    proto_sec.push(0x00);
    proto_sec.extend_from_slice(b"\x0A\x09bad.proto\x0A\x03abc\x22\x02\xFF\xFF\x09\x78\x00");
    proto_sec.extend_from_slice(b"\x0A\x0Bfld15.proto\x78\x00");
    proto_sec.extend_from_slice(b"\x0A\x0Btrunc.proto\x12\x7F\x00");
    proto_sec
        .extend_from_slice(b"\x0A\x0Cvarint.proto\x50\x80\x80\x80\x80\x80\x80\x80\x80\x80\x80");
    let _ = carve_protodesc_cold_entries(&fd1.encode_to_vec());
    let _ = carve_protodesc_cold_entries(b"\x0A\x0Cbadlen.proto\x12\x80");
    let eof_tag = b"\x0A\x0Ceoftag.proto\x80";
    let _ = carve_protodesc_cold_entries(eof_tag);
    proto_sec.extend_from_slice(b"\x0A\x08notproto\x00\x00");

    let carved = carve_protodesc_cold_entries(&proto_sec);
    assert!(carved.len() >= 2);
    assert_eq!(carved[0].name, "xla_data.proto");
    assert_eq!(carved[0].package, "xla");
    assert_eq!(carved[1].name, "hlo.proto");
    assert_eq!(carved[1].package, "");
    assert_eq!(carved[0].clone(), carved[0]);
    assert_ne!(format!("{:?}", carved[0]), "");

    if let Ok(decoded) = decode_carved_file_descriptor(&carved[0]) {
        assert_eq!(decoded.message_type.len(), 1);
        let rendered = render_proto_schema(&decoded);
        assert!(rendered.contains(r#"syntax = "proto3";"#));
        assert!(rendered.contains("package xla;"));
        assert!(rendered.contains(r#"import "base.proto";"#));
        assert!(rendered.contains("enum PrimitiveType"));
        assert!(rendered.contains("message TileProto"));
    }
    if let Ok(decoded2) = decode_carved_file_descriptor(&carved[1]) {
        let rendered2 = render_proto_schema(&decoded2);
        assert!(rendered2.contains(r#"syntax = "proto2";"#));
        assert!(rendered2.contains("UnnamedEnum"));
        assert!(rendered2.contains("UnnamedMessage"));
    }

    let standalone_fd = FileDescriptorProto {
        name: Some(String::from("standalone.proto")),
        package: Some(String::from("tpu.test")),
        syntax: Some(String::from("proto3")),
        message_type: vec![DescriptorProto {
            name: Some(String::from("StandaloneMsg")),
            field: vec![FieldDescriptorProto {
                name: Some(String::from("val")),
                number: Some(1),
                label: Some(1),
                r#type: Some(3),
                ..FieldDescriptorProto::default()
            }],
            ..DescriptorProto::default()
        }],
        ..FileDescriptorProto::default()
    };
    let valid_carved = CarvedProtoDesc {
        name: String::from("standalone.proto"),
        package: String::from("tpu.test"),
        raw_bytes: standalone_fd.encode_to_vec(),
    };
    let pool_ok = build_descriptor_pool_from_carved_protos(std::slice::from_ref(&valid_carved));
    assert!(pool_ok.is_ok());
    let bad_carved = CarvedProtoDesc {
        name: String::from("bad.proto"),
        package: String::new(),
        raw_bytes: vec![0x80],
    };
    assert!(build_descriptor_pool_from_carved_protos(&[bad_carved]).is_err());
    assert!(build_descriptor_pool_from_carved_protos(&carved[..1]).is_err());

    for type_id in 1..=18 {
        let _ = proto_scalar_type_name(Some(type_id));
    }
    assert!(proto_scalar_type_name(None).is_none());
    assert!(proto_scalar_type_name(Some(99)).is_none());

    let rich_fd = FileDescriptorProto {
        name: Some(String::from("rich.proto")),
        package: Some(String::from("xla.tpu")),
        syntax: Some(String::from("proto3")),
        message_type: vec![DescriptorProto {
            name: Some(String::from("OuterMsg")),
            enum_type: vec![EnumDescriptorProto {
                name: Some(String::from("InnerEnum")),
                value: vec![EnumValueDescriptorProto {
                    name: Some(String::from("INNER_ZERO")),
                    number: Some(0),
                    options: None,
                }],
                ..EnumDescriptorProto::default()
            }],
            nested_type: vec![
                DescriptorProto {
                    name: Some(String::from("AttrsEntry")),
                    options: Some(prost_types::MessageOptions {
                        map_entry: Some(true),
                        ..prost_types::MessageOptions::default()
                    }),
                    field: vec![
                        FieldDescriptorProto {
                            name: Some(String::from("key")),
                            number: Some(1),
                            r#type: Some(9),
                            ..FieldDescriptorProto::default()
                        },
                        FieldDescriptorProto {
                            name: Some(String::from("value")),
                            number: Some(2),
                            r#type: Some(3),
                            ..FieldDescriptorProto::default()
                        },
                    ],
                    ..DescriptorProto::default()
                },
                DescriptorProto {
                    name: Some(String::from("EmptyMapEntry")),
                    options: Some(prost_types::MessageOptions {
                        map_entry: Some(true),
                        ..prost_types::MessageOptions::default()
                    }),
                    ..DescriptorProto::default()
                },
                DescriptorProto {
                    name: Some(String::from("InnerMsg")),
                    field: vec![FieldDescriptorProto {
                        name: Some(String::from("flag")),
                        number: Some(1),
                        r#type: Some(8),
                        ..FieldDescriptorProto::default()
                    }],
                    ..DescriptorProto::default()
                },
            ],
            oneof_decl: vec![
                prost_types::OneofDescriptorProto {
                    name: Some(String::from("payload_kind")),
                    options: None,
                },
                prost_types::OneofDescriptorProto {
                    name: Some(String::from("_opt_val")),
                    options: None,
                },
            ],
            field: vec![
                FieldDescriptorProto {
                    name: Some(String::from("attrs")),
                    number: Some(1),
                    label: Some(3),
                    type_name: Some(String::from(".xla.tpu.OuterMsg.AttrsEntry")),
                    ..FieldDescriptorProto::default()
                },
                FieldDescriptorProto {
                    name: Some(String::from("rep_f64")),
                    number: Some(2),
                    label: Some(3),
                    r#type: Some(1),
                    ..FieldDescriptorProto::default()
                },
                FieldDescriptorProto {
                    name: Some(String::from("req_f32")),
                    number: Some(3),
                    label: Some(2),
                    r#type: Some(2),
                    ..FieldDescriptorProto::default()
                },
                FieldDescriptorProto {
                    name: Some(String::from("opt_val")),
                    number: Some(4),
                    label: Some(1),
                    r#type: Some(4),
                    oneof_index: Some(1),
                    proto3_optional: Some(true),
                    ..FieldDescriptorProto::default()
                },
                FieldDescriptorProto {
                    name: Some(String::from("choice_i32")),
                    number: Some(5),
                    label: Some(1),
                    r#type: Some(5),
                    oneof_index: Some(0),
                    ..FieldDescriptorProto::default()
                },
                FieldDescriptorProto {
                    name: Some(String::from("plain_u32")),
                    number: Some(6),
                    label: Some(1),
                    r#type: Some(13),
                    ..FieldDescriptorProto::default()
                },
            ],
            ..DescriptorProto::default()
        }],
        ..FileDescriptorProto::default()
    };
    let rich_rendered = render_proto_schema(&rich_fd);
    assert!(rich_rendered.contains("enum InnerEnum"));
    assert!(rich_rendered.contains("message InnerMsg"));
    assert!(rich_rendered.contains("oneof payload_kind"));
    assert!(rich_rendered.contains("map<string, int64> attrs = 1;"));
    assert!(rich_rendered.contains("repeated double rep_f64 = 2;"));
    assert!(rich_rendered.contains("required float req_f32 = 3;"));
    assert!(rich_rendered.contains("optional uint64 opt_val = 4;"));
    assert!(rich_rendered.contains("uint32 plain_u32 = 6;"));

    let proto2_fd = FileDescriptorProto {
        name: Some(String::from("p2.proto")),
        syntax: Some(String::from("proto2")),
        message_type: vec![DescriptorProto {
            name: Some(String::from("P2Msg")),
            field: vec![FieldDescriptorProto {
                name: Some(String::from("opt_i64")),
                number: Some(1),
                label: Some(1),
                r#type: Some(3),
                ..FieldDescriptorProto::default()
            }],
            ..DescriptorProto::default()
        }],
        ..FileDescriptorProto::default()
    };
    assert!(render_proto_schema(&proto2_fd).contains("optional int64 opt_i64 = 1;"));

    let edition_2023_fd = FileDescriptorProto {
        name: Some(String::from("ed2023.proto")),
        syntax: Some(String::from("editions")),
        ..FileDescriptorProto::default()
    };
    assert!(render_proto_schema(&edition_2023_fd).contains(r#"edition = "2023";"#));
    let edition_2024_fd = FileDescriptorProto {
        name: Some(String::from("ed2024.proto")),
        syntax: Some(String::from("edition_2024")),
        ..FileDescriptorProto::default()
    };
    assert!(render_proto_schema(&edition_2024_fd).contains(r#"edition = "2024";"#));

    // Multi-byte varint name_len (> 127 bytes) + wire types 1 (64-bit) & 5 (32-bit)
    let long_proto_name = format!("{}.proto", "a".repeat(130));
    let long_fd = FileDescriptorProto {
        name: Some(long_proto_name.clone()),
        package: Some(String::from("xla.long")),
        syntax: Some(String::from("editions")),
        ..FileDescriptorProto::default()
    };
    let mut long_sec = long_fd.encode_to_vec();
    // Append wire-type 1 (tag = (8 << 3) | 1 = 0x41) + 8 bytes, and wire-type 5 (tag = (8 << 3) | 5 = 0x45) + 4 bytes
    long_sec.push(0x41);
    long_sec.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
    long_sec.push(0x45);
    long_sec.extend_from_slice(&[9, 10, 11, 12]);
    // Followed by another descriptor to trigger lookahead break
    long_sec.extend_from_slice(&fd1.encode_to_vec());
    // Truncated wire-type 1 & wire-type 5 descriptors
    long_sec.extend_from_slice(b"\x0A\x0Bwtype1.proto\x41\x01\x02");
    let carved_long = carve_protodesc_cold_entries(&long_sec);
    assert!(carved_long.iter().any(|c| c.name == long_proto_name));
    let _ = carve_protodesc_cold_entries(b"\x0A\x0Cwtype5.proto\x45\x01");
    let _ = carve_protodesc_cold_entries(b"\x0A\x0Cbadwtype.proto\x43\x01");

    let blob = b"\0tpu_tiles.cfg\0TILE_8x128";
    let mut toc = Vec::new();
    toc.extend_from_slice(&0_u64.to_le_bytes());
    toc.extend_from_slice(&0_u64.to_le_bytes());
    toc.extend_from_slice(&0_u64.to_le_bytes());
    toc.extend_from_slice(&999_u64.to_le_bytes());
    toc.extend_from_slice(&0_u64.to_le_bytes());
    toc.extend_from_slice(&4_u64.to_le_bytes());
    toc.extend_from_slice(&1_u64.to_le_bytes());
    toc.extend_from_slice(&999_u64.to_le_bytes());
    toc.extend_from_slice(&4_u64.to_le_bytes());
    toc.extend_from_slice(&1_u64.to_le_bytes());
    toc.extend_from_slice(&15_u64.to_le_bytes());
    toc.extend_from_slice(&10_u64.to_le_bytes());

    assert_eq!(extract_filewrapper_toc(&[], blob).len(), 0);
    let toc_entries = extract_filewrapper_toc(&toc, blob);
    assert_eq!(toc_entries.len(), 1);
    assert_eq!(toc_entries[0].name, "tpu_tiles.cfg");
    assert_eq!(toc_entries[0].data, b"TILE_8x128");
    assert_eq!(toc_entries[0].clone(), toc_entries[0]);
    assert_ne!(format!("{:?}", toc_entries[0]), "");

    let mut toc_40 = Vec::new();
    toc_40.extend_from_slice(&1_u64.to_le_bytes());
    toc_40.extend_from_slice(&15_u64.to_le_bytes());
    toc_40.extend_from_slice(&10_u64.to_le_bytes());
    toc_40.extend_from_slice(&0_u64.to_le_bytes());
    toc_40.extend_from_slice(&0_u64.to_le_bytes());
    let toc_40_entries = extract_filewrapper_toc(&toc_40, blob);
    assert_eq!(toc_40_entries.len(), 1);
    assert_eq!(toc_40_entries[0].name, "tpu_tiles.cfg");

    let mut reloc_map = BTreeMap::new();
    let mut size_map = BTreeMap::new();
    let mut rodata_blobs = BTreeMap::new();
    reloc_map.insert(0x1008, 0x2000);
    reloc_map.insert(0x1010, 0x2020);
    reloc_map.insert(0x2020, 0x3000);
    reloc_map.insert(0x1018, 0x2040);
    reloc_map.insert(0x2040, 0x3000);
    reloc_map.insert(0x2048, 0x4000);
    reloc_map.insert(0x1020, 0x2060);
    reloc_map.insert(0x2060, 0x3010);
    reloc_map.insert(0x2068, 0x4000);
    rodata_blobs.insert(0x3010, b"deepsea_compiler_hash.txt\0".to_vec());
    reloc_map.insert(0x1028, 0x2080);
    reloc_map.insert(0x2080, 0x3020);
    reloc_map.insert(0x2088, 0x4010);
    rodata_blobs.insert(0x3020, b"\0".to_vec());
    rodata_blobs.insert(0x4010, b"00ef0b06".to_vec());
    reloc_map.insert(0x1030, 0x20A0);
    reloc_map.insert(0x20A0, 0x3010);
    reloc_map.insert(0x20A8, 0x4010);
    size_map.insert(0x20B0, 8);

    let indirect = extract_indirect_filewrapper_toc(
        &[0x1000, 0x1008, 0x1010, 0x1018, 0x1020, 0x1028, 0x1030],
        &reloc_map,
        &size_map,
        &rodata_blobs,
    );
    assert_eq!(indirect.len(), 1);
    assert_eq!(indirect[0].name, "deepsea_compiler_hash.txt");
    assert_eq!(indirect[0].data, b"00ef0b06");

    let mut compressed_csr = Vec::new();
    let raw_csr = b"asic_sw.tools.RegisterTranslatorData: vlc_pf_csrs";
    let mut compressor = brotli::CompressorReader::new(&raw_csr[..], 4096, 5, 20);
    let _ = compressor.read_to_end(&mut compressed_csr);
    if let Ok(decompressed) = decompress_brotli_csr_table(&compressed_csr) {
        assert_eq!(decompressed, raw_csr);
    }
    assert!(decompress_brotli_csr_table(&[0xFF, 0xFF, 0xFF]).is_err());

    let fd_base = FileDescriptorProto {
        name: Some(String::from("xla/xla_data.proto")),
        package: Some(String::from("xla")),
        syntax: Some(String::from("proto3")),
        dependency: Vec::new(),
        message_type: vec![DescriptorProto {
            name: Some(String::from("ShapeProto")),
            ..DescriptorProto::default()
        }],
        enum_type: vec![EnumDescriptorProto {
            name: Some(String::from("PrimitiveType")),
            ..EnumDescriptorProto::default()
        }],
        ..FileDescriptorProto::default()
    };
    let fd_dep = FileDescriptorProto {
        name: Some(String::from("xla/hlo.proto")),
        package: Some(String::from("xla")),
        syntax: None,
        dependency: vec![
            String::from("xla/xla_data.proto"),
            String::from("xla_data.proto"),
        ],
        ..FileDescriptorProto::default()
    };
    let fd_non_proto = FileDescriptorProto {
        name: Some(String::from("not_a_proto.txt")),
        ..FileDescriptorProto::default()
    };
    let mut cold_bytes = Vec::new();
    for fd in [&fd_base, &fd_dep, &fd_non_proto] {
        let wire = fd.encode_to_vec();
        cold_bytes.extend_from_slice(&u32::try_from(wire.len()).unwrap_or(0).to_le_bytes());
        cold_bytes.extend_from_slice(&wire);
    }
    cold_bytes.extend_from_slice(&3_u32.to_le_bytes());
    cold_bytes.extend_from_slice(&[0xFF, 0xFF, 0xFF]);
    cold_bytes.extend_from_slice(&999_u32.to_le_bytes());
    cold_bytes.push(0x0A);

    assert_eq!(carve_protodesc_cold_descriptors(&[]), Vec::new());
    let carved_descs = carve_protodesc_cold_descriptors(&cold_bytes);
    assert_eq!(carved_descs.len(), 2);
    assert_eq!(carved_descs[0].name, "xla/xla_data.proto");
    assert_eq!(carved_descs[0].syntax, "proto3");
    assert_eq!(carved_descs[0].message_names, vec!["ShapeProto"]);
    assert_eq!(carved_descs[0].enum_names, vec!["PrimitiveType"]);
    assert!(
        carved_descs[0]
            .rendered_proto
            .contains("message ShapeProto")
    );
    assert_eq!(carved_descs[1].syntax, "proto2");
    assert_eq!(carved_descs[0].clone(), carved_descs[0]);
    assert_ne!(format!("{:?}", carved_descs[0]), "");

    let closure_ok = verify_descriptor_topological_closure(&carved_descs);
    assert!(closure_ok.is_ok());
    if let Ok(ordered) = closure_ok {
        assert_eq!(ordered, vec!["xla/xla_data.proto", "xla/hlo.proto"]);
    }
    let mut broken_carved = carved_descs;
    broken_carved[1]
        .dependencies
        .push(String::from("missing_dep.proto"));
    assert!(verify_descriptor_topological_closure(&broken_carved).is_err());

    // Test decode_embedded_chip_resources and all TpuGeneration chip configs/parts
    for generation in [
        crate::types::TpuGeneration::V2,
        crate::types::TpuGeneration::V3,
        crate::types::TpuGeneration::V4,
        crate::types::TpuGeneration::V4Lite,
        crate::types::TpuGeneration::V5e,
        crate::types::TpuGeneration::V5p,
        crate::types::TpuGeneration::V6e,
        crate::types::TpuGeneration::V7x,
    ] {
        let cfg = crate::proto::TpuChipConfigProto::from_generation(generation);
        let parts = crate::proto::TpuChipPartsProto::from_generation(generation);
        let target = crate::proto::TargetArgumentsProto::from_generation(generation);
        assert_eq!(
            target.tpu_topology_args.as_ref().and_then(|t| t.version),
            Some(generation as i32)
        );
        assert_eq!(
            target
                .tpu_topology_args
                .as_ref()
                .and_then(|t| t.variant.as_deref()),
            Some(parts.variant_name.as_str())
        );
        assert!(crate::proto::ProtoSchemaMessage::verify_schema_sync(&cfg).is_ok());
        assert!(crate::proto::ProtoSchemaMessage::verify_schema_sync(&parts).is_ok());
        assert_eq!(cfg.clone(), cfg);
        assert_eq!(parts.clone(), parts);
        assert_ne!(format!("{cfg:?}"), "");
        assert_ne!(format!("{parts:?}"), "");
    }

    let abi_proto = crate::proto::TpuRuntimeAbiProto {
        base_abi_version: 1,
        compiler_hash: String::from("00ef0b06"),
        ..crate::proto::TpuRuntimeAbiProto::default()
    };
    assert!(crate::proto::ProtoSchemaMessage::verify_schema_sync(&abi_proto).is_ok());
    assert_eq!(abi_proto.clone(), abi_proto);
    assert_ne!(format!("{abi_proto:?}"), "");

    let toc_bundle_entries = vec![
        FileTocEntry::new(
            String::from("viperfish_chip_configs_megacore.binarypb"),
            crate::proto::ProtoSchemaMessage::encode_proto(
                &crate::proto::TpuChipConfigProto::from_generation(
                    crate::types::TpuGeneration::V5p,
                ),
            ),
        ),
        FileTocEntry::new(
            String::from("pufferfish_chip_parts.binarypb"),
            crate::proto::ProtoSchemaMessage::encode_proto(
                &crate::proto::TpuChipPartsProto::from_generation(crate::types::TpuGeneration::V4),
            ),
        ),
        FileTocEntry::new(
            String::from("tpu_platform_configs.binarypb"),
            crate::proto::ProtoSchemaMessage::encode_proto(
                &crate::proto::TpuPlatformConfigsProto::default(),
            ),
        ),
        FileTocEntry::new(
            String::from("current_tpu_runtime_abi.binarypb"),
            crate::proto::ProtoSchemaMessage::encode_proto(&abi_proto),
        ),
        FileTocEntry::new(
            String::from("deepsea_compiler_hash.txt"),
            b"00ef0b06\n".to_vec(),
        ),
        FileTocEntry::new(String::from("ignored_other_file.txt"), b"noop".to_vec()),
    ];
    assert!(verify_filewrapper_toc_md5(&toc_bundle_entries).is_ok());
    assert_eq!(
        format_md5_hex(&compute_rfc1321_md5(b"abc")),
        "900150983cd24fb0d6963f7d28e17f72"
    );
    let mut bad_md5_entry = FileTocEntry::new(String::from("corrupt.bin"), b"hello".to_vec());
    bad_md5_entry.md5_digest[0] ^= 0xFF;
    assert!(matches!(
        verify_filewrapper_toc_md5(&[bad_md5_entry]),
        Err(LibTpuError::TocPayloadChecksumMismatch { .. })
    ));
    let decoded_bundle = decode_embedded_chip_resources(&toc_bundle_entries);
    assert!(decoded_bundle.is_ok());
    if let Ok(b) = decoded_bundle {
        assert_eq!(b.chip_configs.len(), 1);
        assert_eq!(b.chip_parts.len(), 1);
        assert_eq!(b.platform_configs.len(), 1);
        assert_eq!(b.runtime_abi, Some(abi_proto));
        assert_eq!(b.compiler_hash.as_deref(), Some("00ef0b06"));
        assert_eq!(b.clone(), b);
        assert_ne!(format!("{b:?}"), "");
    }
    // Test Brotli *_csrs.br resource decoding
    let rmap_v5e = crate::hal::ChipRegisterMap::for_generation(crate::types::TpuGeneration::V5e);
    let reg_proto = rmap_v5e.to_register_translator_proto();
    let reg_proto_bytes = crate::proto::ProtoSchemaMessage::encode_proto(&reg_proto);
    let mut brotli_csr_bytes = Vec::new();
    {
        let mut writer = brotli::CompressorWriter::new(&mut brotli_csr_bytes, 4096, 4, 20);
        let _ = std::io::Write::write_all(&mut writer, &reg_proto_bytes);
    }
    let csr_bundle = decode_embedded_chip_resources(&[FileTocEntry::new(
        String::from("vlc_pf_csrs.br"),
        brotli_csr_bytes,
    )]);
    assert!(csr_bundle.is_ok());
    if let Ok(cb) = csr_bundle {
        assert_eq!(cb.csr_tables.len(), 1);
        assert_eq!(cb.csr_tables[0].nodes[0].mnemonic, "viperfish_lite");
    }
    let proto_parsed_tree = parse_and_verify_brotli_csr_tree(&reg_proto_bytes, &rmap_v5e);
    assert!(proto_parsed_tree.is_ok());
    assert!(parse_and_verify_brotli_csr_tree(&[], &rmap_v5e).is_ok());
    let mut reg_zero_width = reg_proto;
    if let Some(first) = reg_zero_width
        .nodes
        .first_mut()
        .and_then(|n| n.registers.first_mut())
    {
        first.width = 0;
    }
    let zero_w_bytes = crate::proto::ProtoSchemaMessage::encode_proto(&reg_zero_width);
    assert!(parse_and_verify_brotli_csr_tree(&zero_w_bytes, &rmap_v5e).is_ok());
    assert!(parse_and_verify_brotli_csr_tree(&[0xFF, 0xFF, 0xFF], &rmap_v5e).is_ok());
    assert!(
        decode_embedded_chip_resources(&[FileTocEntry::new(
            String::from("bad_platform_configs.binarypb"),
            vec![0xFF, 0xFF, 0xFF],
        )])
        .is_err()
    );
    assert!(
        decode_embedded_chip_resources(&[FileTocEntry::new(
            String::from("bad_csrs.br"),
            vec![0xFF, 0xFF, 0xFF],
        )])
        .is_err()
    );
    let mut brotli_bad_proto = Vec::new();
    {
        let mut writer = brotli::CompressorWriter::new(&mut brotli_bad_proto, 4096, 4, 20);
        let _ = std::io::Write::write_all(&mut writer, &[0xFF, 0xFF, 0xFF]);
    }
    assert!(
        decode_embedded_chip_resources(&[FileTocEntry::new(
            String::from("corrupt_proto_csrs.br"),
            brotli_bad_proto,
        )])
        .is_err()
    );
    assert!(
        decode_embedded_chip_resources(&[FileTocEntry::new(
            String::from("bad_chip_configs.binarypb"),
            vec![0xFF, 0xFF, 0xFF],
        )])
        .is_err()
    );
    assert!(
        decode_embedded_chip_resources(&[FileTocEntry::new(
            String::from("bad_chip_parts.binarypb"),
            vec![0xFF, 0xFF, 0xFF],
        )])
        .is_err()
    );
    assert!(
        decode_embedded_chip_resources(&[FileTocEntry::new(
            String::from("current_tpu_runtime_abi.binarypb"),
            vec![0xFF, 0xFF, 0xFF],
        )])
        .is_err()
    );

    // Test parse_and_verify_brotli_csr_tree & extract_carved_firmware_overlays
    let rmap = crate::hal::ChipRegisterMap::for_generation(crate::types::TpuGeneration::V5p);
    let csr_text = format!(
        "# comment\n\ntc0_program_location_csr = {:#x} 64\ntc0_pc_csr = {:#x} 64\ntc0_run_status_csr = {:#x} 32\ntc0_vwait_state_csr = {:#x} 64\ntc0_vwait_sync_flag_state_csr = {:#x} 64\nsc0_run_status_csr = {:#x} 32\nglobal_chip_id_csr = {} 32\ncustom_reg = 0X1234 64\nno_equals_line\n",
        rmap.tc0_program_location_csr,
        rmap.tc0_pc_csr,
        rmap.tc0_run_status_csr,
        rmap.tc0_vwait_state_csr,
        rmap.tc0_vwait_sync_flag_state_csr,
        rmap.sc0_run_status_csr,
        rmap.global_chip_id_csr
    );
    let parsed_tree = parse_and_verify_brotli_csr_tree(csr_text.as_bytes(), &rmap);
    assert!(parsed_tree.is_ok());
    if let Ok(entries) = parsed_tree {
        assert_eq!(entries.len(), 8);
        assert_eq!(entries[0].clone(), entries[0]);
        assert_ne!(format!("{:?}", entries[0]), "");
    }
    assert!(parse_and_verify_brotli_csr_tree(b"tc0_pc_csr = 0xDEAD 64", &rmap).is_err());
    assert!(parse_and_verify_brotli_csr_tree(b"tc0_pc_csr = not_a_num 64", &rmap).is_err());

    let fw_entries = vec![
        FileTocEntry::new(String::from("vfc_tc_init.bin"), vec![1, 2, 3, 4]),
        FileTocEntry::new(String::from("vfi_sc_init.bin"), vec![5, 6, 7, 8]),
        FileTocEntry::new(String::from("ici_link_train.bin"), vec![9, 10]),
        FileTocEntry::new(String::from("other.txt"), vec![0]),
    ];
    let overlays = extract_carved_firmware_overlays(&fw_entries);
    assert_eq!(overlays.len(), 3);
    assert_eq!(overlays[0].target, FirmwareOverlayTarget::TensorCore);
    assert_eq!(overlays[1].target, FirmwareOverlayTarget::SparseCore);
    assert_eq!(overlays[2].target, FirmwareOverlayTarget::IciRouter);
    assert_eq!(overlays[0].clone(), overlays[0]);
    assert_ne!(format!("{:?}", overlays[0]), "");
    assert_eq!(overlays[0].target.clone(), overlays[0].target);
    assert_ne!(format!("{:?}", overlays[0].target), "");

    let extractor = FileTocFirmwareExtractor::extract_and_validate(&fw_entries);
    assert!(extractor.is_ok());
    if let Ok(ext) = extractor {
        assert_eq!(
            ext.overlays_for_target(FirmwareOverlayTarget::TensorCore)
                .len(),
            1
        );
        assert_eq!(
            ext.overlays_for_target(FirmwareOverlayTarget::SparseCore)
                .len(),
            1
        );
        assert_eq!(
            ext.overlays_for_target(FirmwareOverlayTarget::IciRouter)
                .len(),
            1
        );
        assert_eq!(ext.clone(), ext);
        assert_ne!(format!("{ext:?}"), "");
    }
    assert!(
        FileTocFirmwareExtractor::extract_and_validate(&[FileTocEntry::new(
            String::from("bad_chip_configs.binarypb"),
            vec![0xFF, 0xFF, 0xFF],
        )])
        .is_err()
    );

    let embedded_sample_paths = [
        "platforms/asic_sw/proto/core_dump.proto",
        "third_party/tensorflow/core/protobuf/tpu/topology.proto",
        "third_party/tensorflow/compiler/xla/xla_data.proto",
        "third_party/tensorflow/compiler/xla/service/hlo.proto",
        "platforms/xla/service/jellyfish/tpu_compilation_environment.proto",
        "platforms/xla/service/jellyfish/isa_program.proto",
        "platforms/xla/megascale/runtime/common/runtime_config.proto",
        "platforms/asic_sw/tools/common/registers_memfile/encoded_gcsr.proto",
        "third_party/tensorflow/tsl/profiler/protobuf/xplane.proto",
        "hlo.proto",
        "xla/service/hlo.proto",
        "unknown/internal/fallback_schema.proto",
    ];
    let mappings = verify_protodesc_cold_293_closure(&embedded_sample_paths);
    assert_eq!(mappings.len(), embedded_sample_paths.len());
    assert!(
        mappings
            .iter()
            .filter(|m| m.embedded_path != "unknown/internal/fallback_schema.proto")
            .all(|m| m.present_in_pool)
    );
    assert!(mappings.iter().any(
        |m| m.embedded_path == "unknown/internal/fallback_schema.proto" && !m.present_in_pool
    ));
    assert_eq!(mappings[0].clone(), mappings[0]);
    assert_ne!(format!("{:?}", mappings[0]), "");
    let expected_proto_count = crate::parse_golden_proto_descriptors(include_str!(
        "../../../../docs/reverse_engineering/golden_proto_descriptors.json"
    ))
    .map_or(0, |m| m.proto_files_count);
    assert_eq!(PROTODESC_COLD_293_CATALOG.len(), expected_proto_count);
    let all_catalog_paths: Vec<&str> = PROTODESC_COLD_293_CATALOG
        .iter()
        .map(|e| e.embedded_path)
        .collect();
    let all_catalog_mappings = verify_protodesc_cold_293_closure(&all_catalog_paths);
    assert_eq!(all_catalog_mappings.len(), expected_proto_count);
    assert!(all_catalog_mappings.iter().all(|m| m.present_in_pool));
    assert_eq!(PROTODESC_COLD_293_CATALOG[0], PROTODESC_COLD_293_CATALOG[0]);
    assert_ne!(format!("{:?}", PROTODESC_COLD_293_CATALOG[0]), "");
    for entry in PROTODESC_COLD_293_CATALOG {
        assert_eq!(
            resolve_embedded_proto_canonical_target(entry.embedded_path),
            entry.canonical_filename
        );
        assert_eq!(
            resolve_embedded_proto_canonical_target(entry.canonical_filename),
            entry.canonical_filename
        );
    }
    assert_eq!(
        verify_protodesc_cold_293_catalog_closure(PROTODESC_COLD_293_CATALOG),
        Ok(expected_proto_count)
    );
    let synth_sec = synthesize_protodesc_cold_293_section_bytes();
    let carved_all = carve_protodesc_cold_entries(&synth_sec);
    assert_eq!(carved_all.len(), expected_proto_count);
    assert!(
        verify_protodesc_cold_293_catalog_closure(&[ProtodescColdCatalogEntry {
            embedded_path: "nonexistent/missing.proto",
            canonical_filename: "missing.proto",
            package: "xla",
            syntax: "proto3",
        }])
        .is_err()
    );
}

#[test]
fn test_mmio_trace_parser_symbolizer_and_golden_bringup_fixtures() {
    use crate::types::TpuGeneration;

    let golden_fixtures = [
        (
            TpuGeneration::V4,
            include_str!(
                "../../../../docs/reverse_engineering/golden_mmio_traces/v4_golden_bringup.json"
            ),
        ),
        (
            TpuGeneration::V5e,
            include_str!(
                "../../../../docs/reverse_engineering/golden_mmio_traces/v5e_golden_bringup.json"
            ),
        ),
        (
            TpuGeneration::V5p,
            include_str!(
                "../../../../docs/reverse_engineering/golden_mmio_traces/v5p_golden_bringup.json"
            ),
        ),
        (
            TpuGeneration::V6e,
            include_str!(
                "../../../../docs/reverse_engineering/golden_mmio_traces/v6e_golden_bringup.json"
            ),
        ),
        (
            TpuGeneration::V7x,
            include_str!(
                "../../../../docs/reverse_engineering/golden_mmio_traces/v7x_golden_bringup.json"
            ),
        ),
    ];

    for (generation, raw_json) in golden_fixtures {
        let parsed = parse_mmio_trace_json_records(raw_json);
        assert!(parsed.is_ok());
        let records = parsed.unwrap_or_default();
        assert_ne!(records.len(), 0);
        assert_eq!(records[0].clone(), records[0]);
        assert_ne!(format!("{:?}", records[0]), "");
        assert_eq!(records[0].kind.clone(), records[0].kind);

        let transitions = symbolize_mmio_trace_for_generation(generation, &records);
        assert_ne!(transitions.len(), 0);
        assert_eq!(transitions[0].clone(), transitions[0]);
        assert_ne!(format!("{:?}", transitions[0]), "");
        assert_eq!(
            transitions[0].poll_predicate.clone(),
            transitions[0].poll_predicate
        );
        assert_ne!(format!("{:?}", transitions[0].poll_predicate), "");
        assert!(
            validate_golden_bringup_transitions_for_generation(generation, &transitions).is_ok()
        );
    }

    // Cover all GASKET_IOCTL_* arms + fallback
    for cmd in [
        crate::hal::GASKET_IOCTL_RESET,
        crate::hal::GASKET_IOCTL_SET_EVENTFD,
        crate::hal::GASKET_IOCTL_CLEAR_EVENTFD,
        crate::hal::GASKET_IOCTL_NUMBER_PAGE_TABLES,
        crate::hal::GASKET_IOCTL_PAGE_TABLE_SIZE,
        crate::hal::GASKET_IOCTL_SIMPLE_PAGE_TABLE_SIZE,
        crate::hal::GASKET_IOCTL_PARTITION_PAGE_TABLE,
        crate::hal::GASKET_IOCTL_MAP_BUFFER,
        crate::hal::GASKET_IOCTL_UNMAP_BUFFER,
        crate::hal::GASKET_IOCTL_CLEAR_INTERRUPT_COUNTS,
        crate::hal::GASKET_IOCTL_REGISTER_INTERRUPT,
        crate::hal::GASKET_IOCTL_UNREGISTER_INTERRUPT,
        crate::hal::GASKET_IOCTL_MAP_DMABUF,
        0xDEAD_BEEF,
    ] {
        assert_ne!(resolve_gasket_ioctl_symbol(cmd), "");
    }

    // Cover all HIB BAR0 offsets + unnamed fallback
    for off in [
        0x0001_0000,
        0x0001_0008,
        0x0001_0010,
        0x0001_0018,
        0x0001_0100,
        0x0001_0108,
        0x0001_0110,
        0x0001_0118,
        0x0001_0120,
        0x0000_9018,
        0xA106_7000,
        0x0BAD_CAFE,
    ] {
        assert_ne!(resolve_csr_symbol_name(TpuGeneration::V4, 0, off), "");
    }
    assert!(
        resolve_csr_symbol_name(TpuGeneration::V4, 2, 0x0BAD_CAFE).starts_with("BAR2_UNNAMED_")
    );

    // Cover zero-converging `Equals` poll, differing bar/offset reads, and custom mmap offset
    let edge_records = [
        MmioTraceRecord {
            seq: 1,
            kind: MmioTraceRecordKind::MmioRead,
            fd_or_bar: 0,
            offset_or_cmd: 0x0001_0008,
            value_or_size: 1,
        },
        MmioTraceRecord {
            seq: 2,
            kind: MmioTraceRecordKind::MmioRead,
            fd_or_bar: 0,
            offset_or_cmd: 0x0001_0008,
            value_or_size: 0,
        },
        MmioTraceRecord {
            seq: 3,
            kind: MmioTraceRecordKind::MmioRead,
            fd_or_bar: 0,
            offset_or_cmd: 0x0001_0010,
            value_or_size: 4,
        },
        MmioTraceRecord {
            seq: 4,
            kind: MmioTraceRecordKind::MmioRead,
            fd_or_bar: 2,
            offset_or_cmd: 0x0001_0010,
            value_or_size: 4,
        },
        MmioTraceRecord {
            seq: 5,
            kind: MmioTraceRecordKind::Mmap,
            fd_or_bar: 3,
            offset_or_cmd: 0x2000_0000,
            value_or_size: 4096,
        },
    ];
    let edge_tr = symbolize_mmio_trace_for_generation(TpuGeneration::V4, &edge_records);
    assert_eq!(edge_tr[0].poll_predicate, CsrPollPredicate::Equals);
    assert_eq!(edge_tr[0].mask, u64::MAX);
    assert_eq!(edge_tr[1].poll_predicate, CsrPollPredicate::None);
    assert_eq!(edge_tr[3].register_name, "MMAP_0x20000000");

    // Cover all parser error branches
    assert!(parse_mmio_trace_json_records("{\"seq\": 1").is_err());
    assert!(parse_mmio_trace_json_records("{\"bad_no_colon\"}").is_err());
    assert!(parse_mmio_trace_json_records("{\"other\": 1}").is_err());
    assert!(parse_mmio_trace_json_records("{\"seq\": 1}").is_err());
    assert!(parse_mmio_trace_json_records("{\"seq\": 1, \"kind\": \"open\"}").is_err());
    assert!(
        parse_mmio_trace_json_records("{\"seq\": 1, \"kind\": \"open\", \"fd_or_bar\": 3}")
            .is_err()
    );
    assert!(
        parse_mmio_trace_json_records(
            "{\"seq\": 1, \"kind\": \"open\", \"fd_or_bar\": 3, \"offset_or_cmd\": 0}"
        )
        .is_err()
    );
    assert!(
        parse_mmio_trace_json_records(
            "{\"seq\": \"x\", \"kind\": \"open\", \"fd_or_bar\": 3, \"offset_or_cmd\": 0, \"value_or_size\": 0}"
        )
        .is_err()
    );
    assert!(
        parse_mmio_trace_json_records(
            "{\"seq\": 1, \"kind\": \"unknown\", \"fd_or_bar\": 3, \"offset_or_cmd\": 0, \"value_or_size\": 0}"
        )
        .is_err()
    );
    assert!(
        parse_mmio_trace_json_records(
            "{\"seq\": 1, \"kind\": \"open\", \"fd_or_bar\": \"x\", \"offset_or_cmd\": 0, \"value_or_size\": 0}"
        )
        .is_err()
    );
    assert!(
        parse_mmio_trace_json_records(
            "{\"seq\": 1, \"kind\": \"open\", \"fd_or_bar\": 3, \"offset_or_cmd\": \"x\", \"value_or_size\": 0}"
        )
        .is_err()
    );
    assert!(
        parse_mmio_trace_json_records(
            "{\"seq\": 1, \"kind\": \"open\", \"fd_or_bar\": 3, \"offset_or_cmd\": 0, \"value_or_size\": \"x\"}"
        )
        .is_err()
    );

    // Cover all validator error branches
    assert!(
        validate_golden_bringup_transitions_for_generation(TpuGeneration::V4, &edge_tr).is_err()
    );
    let v4_ok = symbolize_mmio_trace_for_generation(
        TpuGeneration::V4,
        &parse_mmio_trace_json_records(golden_fixtures[0].1).unwrap_or_default(),
    );
    let mut early_bar2 = vec![SymbolizedCsrTransition {
        stage_index: 0,
        generation: TpuGeneration::V4,
        bar_index: 2,
        byte_offset: 0x0403_A000,
        register_name: String::from("pxc_tc_0_tcs_core_state.CORE_RESET"),
        access_kind: MmioTraceRecordKind::MmioWrite,
        is_poll: false,
        mask: u64::MAX,
        expected_value: 0,
        poll_predicate: CsrPollPredicate::None,
        delay_us: 0,
    }];
    early_bar2.extend(v4_ok.clone());
    assert!(
        validate_golden_bringup_transitions_for_generation(TpuGeneration::V4, &early_bar2).is_err()
    );

    let mut bad_pll = v4_ok.clone();
    for t in &mut bad_pll {
        if t.register_name == "hib_pll.PLL_LOCK_STATUS" {
            t.expected_value = 1;
        }
    }
    assert!(
        validate_golden_bringup_transitions_for_generation(TpuGeneration::V4, &bad_pll).is_err()
    );

    let mut bad_pll_pred = v4_ok.clone();
    for t in &mut bad_pll_pred {
        if t.register_name == "hib_pll.PLL_LOCK_STATUS" {
            t.poll_predicate = CsrPollPredicate::None;
        }
    }
    assert!(
        validate_golden_bringup_transitions_for_generation(TpuGeneration::V4, &bad_pll_pred)
            .is_err()
    );

    let mut bad_island = v4_ok.clone();
    for t in &mut bad_island {
        if t.register_name == "hib_pll.CLOCK_ISLAND_POWER_STATUS" {
            t.expected_value = 1;
        }
    }
    assert!(
        validate_golden_bringup_transitions_for_generation(TpuGeneration::V4, &bad_island).is_err()
    );

    let mut bad_island_pred = v4_ok.clone();
    for t in &mut bad_island_pred {
        if t.register_name == "hib_pll.CLOCK_ISLAND_POWER_STATUS" {
            t.poll_predicate = CsrPollPredicate::None;
        }
    }
    assert!(
        validate_golden_bringup_transitions_for_generation(TpuGeneration::V4, &bad_island_pred)
            .is_err()
    );

    let mut bad_run_val = v4_ok.clone();
    for t in &mut bad_run_val {
        if t.register_name.contains("RUN_STATUS") {
            t.expected_value = 0;
        }
    }
    assert!(
        validate_golden_bringup_transitions_for_generation(TpuGeneration::V4, &bad_run_val)
            .is_err()
    );

    let mut no_bar2 = v4_ok.clone();
    for t in &mut no_bar2 {
        if t.bar_index == 2 {
            t.bar_index = 0;
        }
    }
    assert!(
        validate_golden_bringup_transitions_for_generation(TpuGeneration::V4, &no_bar2).is_ok()
    );

    let no_run: Vec<SymbolizedCsrTransition> = v4_ok
        .into_iter()
        .filter(|t| !t.register_name.contains("RUN_STATUS"))
        .collect();
    assert!(
        validate_golden_bringup_transitions_for_generation(TpuGeneration::V4, &no_run).is_err()
    );
}
