//! Phase 4.1 tests for MLIR bytecode varints, `APInt`/`APFloat`, and `builtin` codecs.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[test]
#[allow(clippy::too_many_lines)]
fn test_phase4_1_stream_varints_apint_apfloat_and_alignment() {
    for id in 0..=8_u8 {
        let sec = MlirSectionId::from_raw(id);
        assert!(sec.is_ok());
        assert_eq!(sec.map(MlirSectionId::as_u8), Ok(id));
    }
    assert!(MlirSectionId::from_raw(9).is_err());

    let mask = OpEncodingMask::HAS_ATTRS
        | OpEncodingMask::HAS_RESULTS
        | OpEncodingMask::HAS_OPERANDS
        | OpEncodingMask::HAS_SUCCESSORS
        | OpEncodingMask::HAS_INLINE_REGIONS
        | OpEncodingMask::HAS_USE_LIST_ORDERS
        | OpEncodingMask::HAS_PROPERTIES;
    assert_eq!(mask.bits(), 0x7F);

    for shift in [
        0_u32, 6, 7, 13, 14, 20, 21, 27, 28, 34, 35, 41, 42, 48, 49, 55, 56, 63,
    ] {
        let val = if shift == 63 {
            u64::MAX
        } else {
            1_u64 << shift
        };
        let enc = encode_prefix_varint(val);
        let mut cur = enc.as_slice();
        assert_eq!(decode_prefix_varint(&mut cur), Ok(val));
        assert_eq!(cur.len(), 0);
    }
    let mut empty_cur: &[u8] = &[];
    assert!(decode_prefix_varint(&mut empty_cur).is_err());
    let mut trunc9: &[u8] = &[0x00, 1, 2, 3];
    assert!(decode_prefix_varint(&mut trunc9).is_err());
    let mut trunc2: &[u8] = &[0x02];
    assert!(decode_prefix_varint(&mut trunc2).is_err());

    for sval in [0_i64, 1, -1, 127, -128, i64::MAX, i64::MIN] {
        let enc = encode_signed_varint(sval);
        let mut cur = enc.as_slice();
        assert_eq!(decode_signed_varint(&mut cur), Ok(sval));
    }
    let mut empty_signed: &[u8] = &[];
    assert!(decode_signed_varint(&mut empty_signed).is_err());

    let mut w = DialectBytecodeWriter::new();
    assert!(w.is_empty());
    assert_eq!(w.len(), 0);
    w.write_byte(0x42);
    w.write_bool(true);
    w.write_bool(false);
    w.write_varint(999_999);
    w.write_signed_varint(-123_456);
    w.write_blob(b"hello");
    w.write_nul_string("mlir");
    w.write_apint(0, 0);
    w.write_apint(1, 1);
    w.write_apint(4, -3);
    w.write_apint(8, -42);
    w.write_apint(32, -100_000);
    w.write_apint(128, -5);
    w.write_apint(128, 7);
    for et in [
        ElementType::F64,
        ElementType::F32,
        ElementType::Bf16,
        ElementType::F16,
        ElementType::F8E4M3Fn,
    ] {
        w.write_apfloat_f64_bits(et, 1.5_f64.to_bits());
    }
    w.write_list(&[10_u32, 20, 30], |wr, &x| wr.write_varint(u64::from(x)));
    w.align_to(1);
    w.align_to(3);
    w.align_to(8);
    assert_eq!(w.len() % 8, 0);
    w.align_to(8);
    assert_ne!(w.as_slice().len(), 0);

    let bytes = w.into_bytes();
    let mut r = DialectBytecodeReader::new(&bytes, 2);
    assert!(!r.is_empty());
    assert_eq!(r.offset(), 0);
    assert_eq!(r.remaining().len(), bytes.len());
    assert_eq!(r.read_byte(), Ok(0x42));
    assert_eq!(r.read_bool(), Ok(true));
    assert_eq!(r.read_bool(), Ok(false));
    assert_eq!(r.read_varint(), Ok(999_999));
    assert_eq!(r.read_signed_varint(), Ok(-123_456));
    assert_eq!(r.read_blob(), Ok(b"hello".as_slice()));
    assert_eq!(r.read_nul_string(), Ok("mlir"));
    assert_eq!(r.read_apint(0), Ok(0));
    assert_eq!(r.read_apint(1), Ok(1));
    assert_eq!(r.read_apint(4), Ok(-3));
    assert_eq!(r.read_apint(8), Ok(-42));
    assert_eq!(r.read_apint(32), Ok(-100_000));
    assert_eq!(r.read_apint(128), Ok(-5));
    assert_eq!(r.read_apint(128), Ok(7));
    for et in [
        ElementType::F64,
        ElementType::F32,
        ElementType::Bf16,
        ElementType::F16,
        ElementType::F8E4M3Fn,
    ] {
        let bits = r.read_apfloat_f64_bits(et);
        assert!(bits.is_ok());
    }
    let lst = r.read_list(DialectBytecodeReader::read_varint);
    assert_eq!(lst, Ok(vec![10, 20, 30]));
    assert!(r.align_to(0).is_err());
    assert!(r.align_to(3).is_err());
    assert_eq!(r.align_to(8), Ok(()));
    assert_eq!(r.align_to(8), Ok(()));
    assert!(r.is_empty());
    assert!(r.read_byte().is_err());
    assert!(r.read_varint().is_err());
    assert!(r.read_signed_varint().is_err());
    assert!(r.read_bytes(1).is_err());

    // Extra APInt word counts (0, 1, 3) and reader error paths
    let mut w_ap = DialectBytecodeWriter::with_capacity(32);
    w_ap.write_varint(0);
    w_ap.write_varint(1);
    w_ap.write_signed_varint(-9);
    w_ap.write_varint(1);
    w_ap.write_signed_varint(9);
    w_ap.write_varint(3);
    w_ap.write_signed_varint(1);
    w_ap.write_signed_varint(0);
    w_ap.write_signed_varint(0);
    let ap_bytes = w_ap.into_bytes();
    let mut r_ap = DialectBytecodeReader::new(&ap_bytes, 2);
    assert_eq!(r_ap.read_apint(128), Ok(0));
    assert_eq!(r_ap.read_apint(128), Ok(-9));
    assert_eq!(r_ap.read_apint(128), Ok(9));
    assert_eq!(r_ap.read_apint(128), Ok(1));

    let mut r_no_nul = DialectBytecodeReader::new(b"abc", 0);
    assert!(r_no_nul.read_nul_string().is_err());
    let mut r_bad_utf8 = DialectBytecodeReader::new(&[0xFF, 0x00], 0);
    assert!(r_bad_utf8.read_nul_string().is_err());
    let mut w_huge_list = DialectBytecodeWriter::new();
    w_huge_list.write_varint(100);
    let huge_bytes = w_huge_list.into_bytes();
    let mut r_huge = DialectBytecodeReader::new(&huge_bytes, 2);
    assert!(r_huge.read_list(DialectBytecodeReader::read_byte).is_err());
    let bad_pad = [0x01, 0x00, 0x00, 0x00];
    let mut r_pad = DialectBytecodeReader::new(&bad_pad, 5);
    let _ = r_pad.read_byte();
    assert!(r_pad.align_to(4).is_err());

    // Section framing with 0xCB alignment padding decoded by MlirBytecodeHeader
    let mut cw = DialectBytecodeWriter::new();
    cw.write_bytes(MLIR_BYTECODE_MAGIC);
    cw.write_varint(6);
    cw.write_nul_string("MLIR20.1.0");
    cw.write_section(0, None, b"func\0");
    cw.write_section(5, Some(8), &[1, 2, 3, 4]);
    cw.write_section(6, Some(1), &[]);
    let container = cw.into_bytes();
    assert!(container.contains(&MLIR_ALIGNMENT_BYTE));
    let decoded_hdr = MlirBytecodeHeader::decode(&container);
    assert!(decoded_hdr.is_ok());
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_phase4_1_builtin_custom_types_and_attributes_roundtrip() {
    for tag in 0..=20 {
        assert!(BuiltinTypeCode::from_tag(tag).is_ok());
    }
    assert!(BuiltinTypeCode::from_tag(21).is_err());
    for tag in 0..=23 {
        assert!(BuiltinAttrCode::from_tag(tag).is_ok());
    }
    assert!(BuiltinAttrCode::from_tag(24).is_err());

    let strings = vec![
        String::from("main"),
        String::from("model.py"),
        String::from("weights"),
        String::from("vmem"),
    ];
    let mut resolved_attrs = vec![
        MlirAttribute::SdyTensorSharding(SdyTensorShardingAttr {
            mesh_name: String::from("mesh"),
            dim_shardings: vec![SdyDimensionSharding {
                axes: vec![String::from("x")],
                is_open: false,
                priority: None,
            }],
            replicated_axes: Vec::new(),
            unreduced_axes: Vec::new(),
        }),
        MlirAttribute::Array(vec![
            MlirAttribute::Integer {
                value: 16,
                ty: Some(ElementType::S64),
            },
            MlirAttribute::String(String::from("?")),
        ]),
        MlirAttribute::String(String::from("custom_enc")),
        MlirAttribute::MosaicAttr(MosaicDialectAttr::MemorySpace(TpuMemorySpace::Vmem)),
        MlirAttribute::Integer {
            value: 2,
            ty: Some(ElementType::S32),
        },
        MlirAttribute::String(String::from("cmem")),
        MlirAttribute::AffineMap(AffineMapExpr {
            dims: vec![String::from("d0")],
            symbols: Vec::new(),
            results: vec![String::from("d0")],
        }),
        MlirAttribute::Bool(true),
    ];

    let all_types = vec![
        BuiltinCustomType::Integer {
            width: 1,
            signedness: 0,
        },
        BuiltinCustomType::Integer {
            width: 2,
            signedness: 1,
        },
        BuiltinCustomType::Integer {
            width: 2,
            signedness: 2,
        },
        BuiltinCustomType::Integer {
            width: 4,
            signedness: 0,
        },
        BuiltinCustomType::Integer {
            width: 4,
            signedness: 2,
        },
        BuiltinCustomType::Integer {
            width: 8,
            signedness: 0,
        },
        BuiltinCustomType::Integer {
            width: 8,
            signedness: 2,
        },
        BuiltinCustomType::Integer {
            width: 16,
            signedness: 0,
        },
        BuiltinCustomType::Integer {
            width: 16,
            signedness: 2,
        },
        BuiltinCustomType::Integer {
            width: 32,
            signedness: 0,
        },
        BuiltinCustomType::Integer {
            width: 32,
            signedness: 2,
        },
        BuiltinCustomType::Integer {
            width: 64,
            signedness: 0,
        },
        BuiltinCustomType::Integer {
            width: 64,
            signedness: 2,
        },
        BuiltinCustomType::Index,
        BuiltinCustomType::Float(BuiltinTypeCode::BFloat16Type),
        BuiltinCustomType::Float(BuiltinTypeCode::Float16Type),
        BuiltinCustomType::Float(BuiltinTypeCode::Float32Type),
        BuiltinCustomType::Float(BuiltinTypeCode::Float64Type),
        BuiltinCustomType::Float(BuiltinTypeCode::Float80Type),
        BuiltinCustomType::Float(BuiltinTypeCode::Float128Type),
        BuiltinCustomType::Complex {
            element_type_idx: 16,
        },
        BuiltinCustomType::Complex {
            element_type_idx: 17,
        },
        BuiltinCustomType::Function {
            inputs: vec![16],
            results: vec![17],
        },
        BuiltinCustomType::MemRef {
            memory_space_attr_idx: None,
            shape: vec![-1, 128],
            element_type_idx: 16,
            layout_attr_idx: Some(6),
        },
        BuiltinCustomType::MemRef {
            memory_space_attr_idx: Some(3),
            shape: vec![8, 128],
            element_type_idx: 16,
            layout_attr_idx: Some(7),
        },
        BuiltinCustomType::MemRef {
            memory_space_attr_idx: Some(4),
            shape: vec![8],
            element_type_idx: 16,
            layout_attr_idx: None,
        },
        BuiltinCustomType::MemRef {
            memory_space_attr_idx: Some(5),
            shape: vec![8],
            element_type_idx: 16,
            layout_attr_idx: None,
        },
        BuiltinCustomType::NoneType,
        BuiltinCustomType::RankedTensor {
            encoding_attr_idx: None,
            shape: vec![4, 8],
            element_type_idx: 16,
        },
        BuiltinCustomType::RankedTensor {
            encoding_attr_idx: Some(0),
            shape: vec![4, 8],
            element_type_idx: 16,
        },
        BuiltinCustomType::RankedTensor {
            encoding_attr_idx: Some(1),
            shape: vec![-1, -1],
            element_type_idx: 16,
        },
        BuiltinCustomType::RankedTensor {
            encoding_attr_idx: Some(2),
            shape: vec![4],
            element_type_idx: 16,
        },
        BuiltinCustomType::RankedTensor {
            encoding_attr_idx: Some(7),
            shape: vec![4],
            element_type_idx: 16,
        },
        BuiltinCustomType::Tuple {
            elements: vec![16, 28],
        },
        BuiltinCustomType::UnrankedMemRef {
            memory_space_attr_idx: None,
            element_type_idx: 16,
        },
        BuiltinCustomType::UnrankedMemRef {
            memory_space_attr_idx: Some(4),
            element_type_idx: 16,
        },
        BuiltinCustomType::UnrankedTensor {
            element_type_idx: 16,
        },
        BuiltinCustomType::Vector {
            shape: vec![8, 128],
            scalable_dims: vec![false, false],
            element_type_idx: 16,
        },
        BuiltinCustomType::Vector {
            shape: vec![4, 16],
            scalable_dims: vec![false, true],
            element_type_idx: 16,
        },
    ];

    let mut w = DialectBytecodeWriter::new();
    for ty in &all_types {
        ty.encode(&mut w);
    }
    let ty_bytes = w.into_bytes();
    let mut r = DialectBytecodeReader::new(&ty_bytes, 2);
    let mut resolved_types = Vec::new();
    for expected in &all_types {
        let dec = BuiltinCustomType::decode(&mut r);
        assert_eq!(dec.as_ref(), Ok(expected));
        let mlir_ty = expected.to_mlir_type(&resolved_types, &resolved_attrs);
        resolved_types.push(mlir_ty);
    }
    assert!(r.is_empty());

    // Also test remaining memory_space integer codes (1, 3, 4, 99) on MemRef/UnrankedMemRef
    for ms_val in [1_i128, 3, 4, 99] {
        let ms_idx = u32::try_from(resolved_attrs.len()).unwrap_or(0);
        resolved_attrs.push(MlirAttribute::Integer {
            value: ms_val,
            ty: Some(ElementType::S32),
        });
        let mr = BuiltinCustomType::MemRef {
            memory_space_attr_idx: Some(ms_idx),
            shape: vec![4],
            element_type_idx: 16,
            layout_attr_idx: None,
        };
        let _ = mr.to_mlir_type(&resolved_types, &resolved_attrs);
        let umr = BuiltinCustomType::UnrankedMemRef {
            memory_space_attr_idx: Some(ms_idx),
            element_type_idx: 16,
        };
        let _ = umr.to_mlir_type(&resolved_types, &resolved_attrs);
    }

    let mut all_attrs = vec![
        BuiltinCustomAttr::UnknownLoc,
        BuiltinCustomAttr::FileLineColLoc {
            file_string_idx: 1,
            line: 10,
            column: 4,
        },
        BuiltinCustomAttr::CallSiteLoc {
            callee_loc_idx: 0,
            caller_loc_idx: 1,
        },
        BuiltinCustomAttr::FusedLoc {
            loc_indices: vec![0, 1],
            metadata_attr_idx: None,
        },
        BuiltinCustomAttr::FusedLoc {
            loc_indices: vec![0, 1],
            metadata_attr_idx: Some(0),
        },
        BuiltinCustomAttr::NameLoc {
            name_string_idx: 0,
            child_loc_idx: 1,
        },
        BuiltinCustomAttr::FileLineColRange {
            file_string_idx: 1,
            start_line: 1,
            start_col: 2,
            end_line: 3,
            end_col: 4,
        },
        BuiltinCustomAttr::String {
            string_idx: 0,
            type_idx: None,
        },
        BuiltinCustomAttr::String {
            string_idx: 2,
            type_idx: Some(16),
        },
        BuiltinCustomAttr::FlatSymbolRef(0),
        BuiltinCustomAttr::SymbolRef {
            root_idx: 0,
            nested_indices: vec![9, 99],
        },
        BuiltinCustomAttr::TypeAttr(16),
        BuiltinCustomAttr::Unit,
        BuiltinCustomAttr::Integer {
            type_idx: 0,
            bit_width: 1,
            value: 1,
        },
        BuiltinCustomAttr::Integer {
            type_idx: 10,
            bit_width: 32,
            value: 42,
        },
        BuiltinCustomAttr::Array(vec![7, 8]),
        BuiltinCustomAttr::Dictionary(vec![(7, 14), (99, 13)]),
        BuiltinCustomAttr::DenseResourceElements {
            shaped_type_idx: 28,
            resource_handle_idx: 0,
        },
        BuiltinCustomAttr::DenseIntOrFpElements {
            shaped_type_idx: 28,
            raw_bytes: 2.0_f32.to_le_bytes().to_vec(),
        },
        BuiltinCustomAttr::DenseIntOrFpElements {
            shaped_type_idx: 0,
            raw_bytes: Vec::new(),
        },
        BuiltinCustomAttr::DenseStringElements {
            shaped_type_idx: 28,
            is_splat: true,
            string_indices: vec![0],
        },
        BuiltinCustomAttr::SparseElements {
            shaped_type_idx: 28,
            indices_attr_idx: 14,
            values_attr_idx: 18,
        },
        BuiltinCustomAttr::Distinct {
            referenced_attr_idx: 7,
        },
        BuiltinCustomAttr::AffineMap(AffineMapExpr {
            dims: vec![String::from("d0")],
            symbols: vec![String::from("s0")],
            results: vec![String::from("d0 + s0")],
        }),
    ];
    for et in [
        ElementType::Pred,
        ElementType::S8,
        ElementType::U8,
        ElementType::S16,
        ElementType::U16,
        ElementType::S32,
        ElementType::U32,
        ElementType::S64,
        ElementType::U64,
        ElementType::Bf16,
        ElementType::F16,
        ElementType::F32,
        ElementType::F64,
        ElementType::F8E4M3Fn,
    ] {
        all_attrs.push(BuiltinCustomAttr::DenseArray {
            element_type: et,
            size: 1,
            raw_bytes: et.pack_from_f64_slice(&[1.0]),
        });
    }
    for et in [
        ElementType::Bf16,
        ElementType::F16,
        ElementType::F32,
        ElementType::F64,
    ] {
        all_attrs.push(BuiltinCustomAttr::Float {
            type_idx: 16,
            element_type: et,
            f64_bits: 1.5_f64.to_bits(),
        });
    }

    let mut aw = DialectBytecodeWriter::new();
    for attr in &all_attrs {
        attr.encode(&mut aw);
    }
    let attr_bytes = aw.into_bytes();
    let mut ar = DialectBytecodeReader::new(&attr_bytes, 2);
    let mut out_attrs = Vec::new();
    let resource_keys = vec![String::from("weights_blob")];
    for expected in &all_attrs {
        let dec = BuiltinCustomAttr::decode(&mut ar);
        assert_eq!(dec.as_ref(), Ok(expected));
        let mlir_attr =
            expected.to_mlir_attribute(&strings, &resolved_types, &out_attrs, &resource_keys);
        out_attrs.push(mlir_attr);
    }
    assert!(ar.is_empty());
}
