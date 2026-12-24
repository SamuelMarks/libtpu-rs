//! Unit tests for zero-copy `AlignedTensorSlab` borrowing and Section 5 resources.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[test]
#[allow(clippy::too_many_lines)]
fn test_phase3_zero_copy_aligned_tensor_slabs_and_resource_borrowing() -> LibTpuResult<()> {
    use crate::compiler::ast::{AlignedTensorSlab, MlirAttribute};
    use crate::compiler::opcode::InstructionAttrs;
    use crate::compiler::{
        CompiledProgram, parse_unified_ast_module_with_slabs, stablehlo_to_hlo_module_proto,
    };

    // 1. `AlignedTensorSlab` methods, lazy `Blake3` caching, equality, Debug, Deref, and `InstructionAttrs` helpers
    let empty_slab = AlignedTensorSlab::default();
    assert!(empty_slab.is_empty());
    assert_eq!(empty_slab.len(), 0);
    assert_eq!(empty_slab.as_slice(), &[] as &[u8]);

    let raw_4k = vec![0x3F_u8; 4096];
    let slab_a = AlignedTensorSlab::from_vec(raw_4k.clone());
    let slab_b = AlignedTensorSlab::from_slice(&raw_4k);
    let slab_clone = slab_a.clone();
    assert!(!slab_a.is_empty());
    assert_eq!(slab_a.len(), 4096);
    assert!(slab_a.arc_ptr_eq(&slab_clone));
    assert!(!slab_a.arc_ptr_eq(&slab_b));
    assert_eq!(&*slab_a, raw_4k.as_slice());
    assert_eq!(slab_a, slab_clone);
    assert_eq!(slab_a, slab_b);
    let h1 = slab_a.content_hash_blake3();
    let h2 = slab_a.content_hash_blake3();
    assert_eq!(h1, h2);
    assert_eq!(slab_a, slab_b);
    assert!(format!("{slab_a:?}").contains("AlignedTensorSlab"));

    let mut iattrs = InstructionAttrs::default();
    assert!(!iattrs.has_constant_payload());
    assert_eq!(iattrs.constant_payload(), &[] as &[u8]);
    iattrs.constant_slab = Some(slab_a.clone());
    assert!(iattrs.has_constant_payload());
    assert_eq!(iattrs.constant_payload().len(), 4096);

    // 2. `decode_v6_attr` `>= 4 KiB` `DenseSlab` (`builtin` tag=18, `vhlo` tag=15), `DenseResourceRef` (`builtin` tag=16), and truncated error
    let strs = vec![String::from("w_slab")];
    let mut dense_4k_pl = uv(18);
    dense_4k_pl.extend(uv(0));
    dense_4k_pl.extend(uv(4096));
    dense_4k_pl.extend_from_slice(&raw_4k);
    assert!(matches!(
        decode_v6_attr("builtin", &dense_4k_pl, &strs),
        Ok(RawV6Attr::DenseSlab(0, ref s)) if s.len() == 4096
    ));

    let mut vhlo_4k_pl = uv(15);
    vhlo_4k_pl.extend(uv(0));
    vhlo_4k_pl.extend(uv(4096));
    vhlo_4k_pl.extend_from_slice(&raw_4k);
    assert!(matches!(
        decode_v6_attr("vhlo", &vhlo_4k_pl, &strs),
        Ok(RawV6Attr::DenseSlab(0, ref s)) if s.len() == 4096
    ));

    let mut trunc_4k_pl = uv(18);
    trunc_4k_pl.extend(uv(0));
    trunc_4k_pl.extend(uv(4096));
    trunc_4k_pl.extend_from_slice(&[0_u8; 64]);
    assert!(matches!(
        decode_v6_attr("builtin", &trunc_4k_pl, &strs),
        Err(LibTpuError::MlirDenseResourceBorrowError(_))
    ));

    let mut res_ref_pl = uv(16);
    res_ref_pl.extend(uv(0));
    res_ref_pl.extend(uv(0));
    assert!(matches!(
        decode_v6_attr("builtin", &res_ref_pl, &strs),
        Ok(RawV6Attr::DenseResourceRef(0, 0))
    ));

    // 3. `decode_v6_resource_section_blobs` happy path (with alignment byte + kind 1 + kind 2) and truncated error
    let mut s5_ok = vec![MLIR_ALIGNMENT_BYTE];
    s5_ok.extend(uv(0)); // key index 0
    s5_ok.push(0); // kind = blob
    s5_ok.extend(uv(4096)); // blob_len
    s5_ok.extend(uv(4)); // align = 4
    while (s5_ok.len() & 3) != 0 {
        s5_ok.push(MLIR_ALIGNMENT_BYTE);
    }
    s5_ok.extend_from_slice(&raw_4k);
    s5_ok.extend(uv(0));
    s5_ok.push(1); // kind = bool
    s5_ok.push(1);
    s5_ok.extend(uv(0));
    s5_ok.push(2); // kind = string varint
    s5_ok.extend(uv(0));
    let blobs = decode_v6_resource_section_blobs(&s5_ok, &strs)?;
    assert_eq!(blobs.len(), 1);
    assert_eq!(blobs.first().map(AlignedTensorSlab::len), Some(4096));

    let mut s5_trunc = Vec::new();
    s5_trunc.extend(uv(0));
    s5_trunc.push(0);
    s5_trunc.extend(uv(4096));
    s5_trunc.extend(uv(1));
    s5_trunc.extend_from_slice(&[0_u8; 32]);
    assert!(matches!(
        decode_v6_resource_section_blobs(&s5_trunc, &strs),
        Err(LibTpuError::MlirDenseResourceBorrowError(_))
    ));

    // Truncated Section-5 container header inside `decode_llvm_mlir_v6_with_slabs`
    let mut trunc_container = Vec::from(MLIR_BYTECODE_MAGIC.as_slice());
    trunc_container.extend(uv(6));
    trunc_container.extend_from_slice(b"MLIR20.0.0\0");
    trunc_container.push(5); // Section 5 (kResource)
    trunc_container.extend(uv(512)); // declares 512 bytes, only 4 follow
    trunc_container.extend_from_slice(&[1, 2, 3, 4]);
    assert!(matches!(
        decode_llvm_mlir_v6_with_slabs(&trunc_container),
        Err(LibTpuError::MlirDenseResourceBorrowError(_))
    ));
    assert!(decode_llvm_mlir_v6_with_slabs(b"not mlir bytecode")?.is_none());

    // `render_v6_module_text` emits `dense_resource<__libtpu_slab_2>` for `RawV6Attr::DenseSlab`
    let slab_tables = V6Tables {
        attrs: vec![
            RawV6Attr::Str(String::from("main")),
            RawV6Attr::TypeRef(2),
            RawV6Attr::DenseSlab(1, slab_a.clone()),
        ],
        types: vec![
            RawV6Type::Float("f32"),
            RawV6Type::Tensor(vec![1024], 0),
            RawV6Type::Func(Vec::new(), vec![1]),
        ],
        props: vec![vec![0, 1, 0, 0], vec![2]],
    };
    let const_mod = V6OpNode {
        name: String::from("builtin.module"),
        dict_attr_idx: None,
        prop_idx: None,
        result_types: Vec::new(),
        operands: Vec::new(),
        regions: vec![V6Region {
            is_isolated: true,
            arg_types: Vec::new(),
            ops: vec![V6OpNode {
                name: String::from("func.func"),
                dict_attr_idx: None,
                prop_idx: Some(0),
                result_types: Vec::new(),
                operands: Vec::new(),
                regions: vec![V6Region {
                    is_isolated: true,
                    arg_types: Vec::new(),
                    ops: vec![
                        V6OpNode {
                            name: String::from("stablehlo.constant"),
                            dict_attr_idx: None,
                            prop_idx: Some(1),
                            result_types: vec![1],
                            operands: Vec::new(),
                            regions: Vec::new(),
                        },
                        V6OpNode {
                            name: String::from("func.return"),
                            dict_attr_idx: None,
                            prop_idx: None,
                            result_types: Vec::new(),
                            operands: vec![0],
                            regions: Vec::new(),
                        },
                    ],
                }],
            }],
        }],
    };
    let txt_ds = render_v6_module_text(&slab_tables, &const_mod);
    assert!(txt_ds.contains("dense_resource<__libtpu_slab_2>"));
    let mut borrowed_map = BTreeMap::new();
    borrowed_map.insert(String::from("__libtpu_slab_2"), slab_a.clone());

    // 4. `parser.rs` & `hlo_bridge.rs` across `borrowed_slabs`, inline `>= 4 KiB` hex, `dialect_resources` truncation, and multi-dtype `LiteralProto`
    let parsed_ok = parse_unified_ast_module_with_slabs(&txt_ds, &borrowed_map)?;
    let hlo_ok = stablehlo_to_hlo_module_proto(&parsed_ok)?;
    assert_ne!(hlo_ok.computations.len(), 0);

    // Missing borrowed slab error, undersized borrowed slab error, & truncated `dialect_resources` error
    assert!(matches!(
        parse_unified_ast_module_with_slabs(&txt_ds, &BTreeMap::new()),
        Err(LibTpuError::MlirDenseResourceBorrowError(_))
    ));
    let mut tiny_borrowed = BTreeMap::new();
    tiny_borrowed.insert(
        String::from("__libtpu_slab_2"),
        AlignedTensorSlab::from_slice(&[0_u8; 16]),
    );
    assert!(matches!(
        parse_unified_ast_module_with_slabs(&txt_ds, &tiny_borrowed),
        Err(LibTpuError::MlirDenseResourceBorrowError(_))
    ));
    let trunc_res_mlir = r#"
module {
  func.func @main() -> tensor<4xf32> {
%0 = stablehlo.constant dense_resource<w0> : tensor<4xf32>
return %0 : tensor<4xf32>
  }
}
{-#
  dialect_resources: {
builtin: {
  w0: "0x400000000000803F"
}
  }
#-}
"#;
    assert!(matches!(
        parse_unified_ast_module_with_slabs(trunc_res_mlir, &BTreeMap::new()),
        Err(LibTpuError::MlirDenseResourceBorrowError(_))
    ));

    // Multi-dtype `BorrowedDenseSlab` lowering (`bf16`, `f16`, `f64`, `i32`, `ui32`, `ui8`) + inline `>= 4 KiB` hex
    let hex_8k = "00".repeat(4096);
    let multi_dtype_mlir = format!(
        r#"
module {{
  func.func @main() -> tensor<2048xbf16> {{
%0 = stablehlo.constant dense<"0x{hex_8k}"> : tensor<2048xbf16>
%1 = stablehlo.constant dense_resource<s_f16> : tensor<2048xf16>
%2 = stablehlo.constant dense_resource<s_f64> : tensor<512xf64>
%3 = stablehlo.constant dense_resource<s_i32> : tensor<1024xi32>
%4 = stablehlo.constant dense_resource<s_u32> : tensor<1024xui32>
%5 = stablehlo.constant dense_resource<s_u8> : tensor<4096xui8>
return %0 : tensor<2048xbf16>
  }}
}}
"#
    );
    let mut dtype_slabs = BTreeMap::new();
    dtype_slabs.insert(String::from("s_f16"), slab_a.clone());
    dtype_slabs.insert(String::from("s_f64"), slab_a.clone());
    dtype_slabs.insert(String::from("s_i32"), slab_a.clone());
    dtype_slabs.insert(String::from("s_u32"), slab_a.clone());
    dtype_slabs.insert(String::from("s_u8"), slab_a);
    let multi_ast = parse_unified_ast_module_with_slabs(&multi_dtype_mlir, &dtype_slabs)?;
    assert!(matches!(
        multi_ast
            .functions
            .first()
            .and_then(|f| f.body.blocks.first())
            .and_then(|b| b.operations.first())
            .and_then(|op| op.attributes.values().next()),
        Some(MlirAttribute::BorrowedDenseSlab { .. })
    ));
    let multi_hlo = stablehlo_to_hlo_module_proto(&multi_ast)?;
    assert_eq!(
        multi_hlo.computations.first().map(|c| c.instructions.len()),
        Some(6)
    );

    // 5. End-to-end `CompiledProgram::compile` on a `>= 64 KiB` weight constant exercising `OPAQUE_WEIGHT_FOLD_SKIP_BYTES`,
    // `source_slab`, `Blake3` `compute_fingerprint`, and zero-copy `seal_resident_hash64`
    let hex_64k = "0000803f".repeat(16_384); // 16,384 f32s = 65,536 bytes
    let large_mlir = format!(
        r#"
module {{
  func.func @main(%x: tensor<16384xf32>) -> tensor<16384xf32> {{
%w = stablehlo.constant dense<"0x{hex_64k}"> : tensor<16384xf32>
%nw = stablehlo.negate %w : tensor<16384xf32>
%y = stablehlo.add %x, %nw : tensor<16384xf32>
return %y : tensor<16384xf32>
  }}
}}
"#
    );
    let mut prog = CompiledProgram::compile("mlir", large_mlir.as_bytes(), &[])?;
    prog.seal_resident_hash64();
    assert!(prog.source_slab.is_some());
    assert_eq!(prog.source_payload().len(), large_mlir.len());
    assert_ne!(prog.sealed_resident_hash64, 0);
    Ok(())
}

/// Verifies truncated `VHLO` `TensorV1Attr` (`>= 4 KiB`), `DenseSlab` scalar/small formatting,
/// Mosaic `arith.constant` `DenseSlab`, and Section-5 `asm_resource_blob` edge cases.
#[test]
fn test_v6_dense_slab_formatting_and_section5_resource_edges() -> LibTpuResult<()> {
    let strs = vec![String::from("w0")];
    let mut trunc_vhlo = uv(15);
    trunc_vhlo.extend(uv(0));
    trunc_vhlo.extend(uv(4096));
    trunc_vhlo.extend_from_slice(&[0_u8; 32]);
    assert!(matches!(
        decode_v6_attr("vhlo", &trunc_vhlo, &strs),
        Err(LibTpuError::MlirDenseResourceBorrowError(_))
    ));

    let small_slab = AlignedTensorSlab::from_slice(&[0_u8, 0, 0x80, 0x3F, 0, 0, 0, 0x40]);
    let tables = V6Tables {
        attrs: vec![
            RawV6Attr::DenseSlab(0, small_slab.clone()),
            RawV6Attr::DenseSlab(1, small_slab),
        ],
        types: vec![RawV6Type::Float("f32"), RawV6Type::Tensor(vec![2], 0)],
        props: vec![vec![1]],
    };
    assert!(
        tables
            .fmt_dense_elements(0)
            .is_some_and(|(lit, _)| lit.starts_with("dense<"))
    );
    assert!(
        tables
            .fmt_dense_elements(1)
            .is_some_and(|(lit, _)| lit.starts_with("dense<"))
    );
    let mop = V6OpNode {
        name: String::from("arith.constant"),
        dict_attr_idx: None,
        prop_idx: Some(0),
        result_types: vec![1],
        operands: Vec::new(),
        regions: Vec::new(),
    };
    let (m_lit, m_ty) = format_mosaic_arith_constant(&mop, &tables);
    assert_ne!(m_lit, "");
    assert_eq!(m_ty, "tensor<2xf32>");

    assert_eq!(
        decode_v6_resource_section_blobs(&[MLIR_ALIGNMENT_BYTE], &strs)?.len(),
        0
    );
    assert_eq!(decode_v6_resource_section_blobs(&[0x00], &strs)?.len(), 0);
    assert_eq!(decode_v6_resource_section_blobs(&uv(99), &strs)?.len(), 0);
    assert_eq!(
        decode_v6_resource_section_blobs(&[uv(0), vec![0, 0x00]].concat(), &strs)?.len(),
        0
    );
    assert_eq!(
        decode_v6_resource_section_blobs(&[uv(0), vec![9]].concat(), &strs)?.len(),
        0
    );

    let s5_non_pow2 = [uv(0), vec![0], uv(4), uv(3), vec![1, 2, 3, 4]].concat();
    assert_eq!(
        decode_v6_resource_section_blobs(&s5_non_pow2, &strs)?.len(),
        1
    );
    let s5_unaligned_non_pad = [uv(0), vec![0], uv(4), uv(8), vec![1, 2, 3, 4]].concat();
    assert_eq!(
        decode_v6_resource_section_blobs(&s5_unaligned_non_pad, &strs)?.len(),
        1
    );
    Ok(())
}

/// Verifies Section-5 `DenseResourceElementsAttr` resolution (`< 4 KiB`, `>= 4 KiB`, scalar, and missing resource)
/// via [`decode_llvm_mlir_v6_with_slabs`].
#[test]
fn test_v6_dense_resource_elements_attr_resolution_and_missing_blob_error() -> LibTpuResult<()> {
    let strings = ["builtin", "module", "r0"];
    let dialects: &[DialectTestSpec<'_>] = &[("builtin", None, &["module"])];
    let types = vec![
        (0, uv(99)),
        (0, [uv(13), slist(&[1024]), uv(0)].concat()),
        (0, [uv(13), slist(&[4]), uv(0)].concat()),
    ];
    let attrs = vec![
        (0, true, [uv(16), uv(1), uv(0)].concat()),
        (0, true, [uv(16), uv(2), uv(1)].concat()),
        (0, true, [uv(16), uv(0), uv(2)].concat()),
    ];
    let root_ir = [uv(0), vec![0x00], uv(0)].concat();
    let no_s5 = build_container(
        6,
        "MLIR20.0.0",
        &strings,
        dialects,
        &attrs,
        &types,
        &[],
        &root_ir,
        false,
    );
    assert!(matches!(
        decode_llvm_mlir_v6_with_slabs(&no_s5),
        Err(LibTpuError::MlirDenseResourceBorrowError(_))
    ));

    let raw_4k = vec![0x3F_u8; 4096];
    let mut s5 = Vec::new();
    for payload in [raw_4k.as_slice(), &[0_u8; 16], raw_4k.as_slice()] {
        s5.extend(uv(2));
        s5.push(0);
        s5.extend(uv(payload.len() as u64));
        s5.extend(uv(1));
        s5.extend_from_slice(payload);
    }
    let mut with_s5 = no_s5.clone();
    with_s5.extend(build_section(5, &s5, None));
    let decoded = decode_llvm_mlir_v6_with_slabs(&with_s5)?;
    assert!(decoded.is_some());
    if let Some((_txt, slabs)) = decoded {
        assert_eq!(slabs.len(), 1);
        assert!(slabs.contains_key("__libtpu_slab_0"));
    }
    assert!(matches!(
        crate::compiler::CompiledProgram::compile("mlir", &no_s5, b""),
        Err(LibTpuError::MlirDenseResourceBorrowError(_))
    ));
    let compiled_with_s5 = crate::compiler::CompiledProgram::compile("mlir", &with_s5, b"")?;
    assert_ne!(compiled_with_s5.fingerprint, "");
    Ok(())
}

/// Verifies graceful `Ok(None)` returns across truncated Sections `0..=4` in [`decode_llvm_mlir_v6_with_slabs`].
#[test]
#[allow(clippy::too_many_lines)]
fn test_v6_container_truncated_sections_graceful_none() -> LibTpuResult<()> {
    let hdr = || -> Vec<u8> {
        let mut b = MLIR_BYTECODE_MAGIC.to_vec();
        b.extend(uv(6));
        b.extend_from_slice(b"MLIR20.0.0\0");
        b
    };
    let valid_s0 = [
        uv(2),
        uv(7),
        uv(8),
        b"builtin\0".to_vec(),
        b"module\0".to_vec(),
    ]
    .concat();
    let valid_s1 = [uv(1), uv(0), uv(1), uv(0), uv(1), uv(1 << 1)].concat();
    let valid_s2 = uv(99);
    let valid_s3 = [
        uv(0),
        uv(1),
        uv(0),
        uv(1),
        uv(((valid_s2.len() as u64) << 1) | 1),
    ]
    .concat();

    let mut bad_align = hdr();
    bad_align.extend([0x80]);
    bad_align.extend(uv(0));
    assert!(decode_llvm_mlir_v6_with_slabs(&bad_align)?.is_none());

    for bad_s0 in [Vec::new(), uv(1), [uv(1), uv(10), b"hi".to_vec()].concat()] {
        let mut c = hdr();
        c.extend(build_section(0, &bad_s0, None));
        assert!(decode_llvm_mlir_v6_with_slabs(&c)?.is_none());
    }

    let mut no_s1 = hdr();
    no_s1.extend(build_section(0, &valid_s0, None));
    assert!(decode_llvm_mlir_v6_with_slabs(&no_s1)?.is_none());

    for bad_s1 in [
        Vec::new(),
        uv(1),
        [uv(1), uv(99 << 1)].concat(),
        [uv(1), uv(1)].concat(),
        [uv(1), uv(1), uv(10), vec![0]].concat(),
        uv(0),
        [uv(0), uv(1), vec![0x00]].concat(),
        [uv(1), uv(0), uv(1), uv(0)].concat(),
        [uv(1), uv(0), uv(1), uv(9), uv(1)].concat(),
        [uv(1), uv(0), uv(1), uv(0), uv(1)].concat(),
        [uv(1), uv(0), uv(1), uv(0), uv(1), uv(99 << 1)].concat(),
    ] {
        let mut c = no_s1.clone();
        c.extend(build_section(1, &bad_s1, None));
        assert!(decode_llvm_mlir_v6_with_slabs(&c)?.is_none());
    }

    let mut s01 = no_s1;
    s01.extend(build_section(1, &valid_s1, None));
    assert!(decode_llvm_mlir_v6_with_slabs(&s01)?.is_none());

    let mut s013_no_s2 = s01.clone();
    s013_no_s2.extend(build_section(3, &valid_s3, None));
    assert!(decode_llvm_mlir_v6_with_slabs(&s013_no_s2)?.is_none());

    for (s2, s3) in [
        (Vec::new(), Vec::new()),
        (Vec::new(), uv(0)),
        (Vec::new(), [uv(1), uv(0), vec![0x00]].concat()),
        (Vec::new(), [uv(1), uv(0), uv(0)].concat()),
        (Vec::new(), [uv(1), uv(0), uv(0), uv(1)].concat()),
        (vec![0], [uv(1), uv(0), uv(0), uv(1), uv(10 << 1)].concat()),
        (vec![0], [uv(0), uv(1), uv(0), uv(1), uv(10 << 1)].concat()),
    ] {
        let mut c = s01.clone();
        c.extend(build_section(2, &s2, None));
        c.extend(build_section(3, &s3, None));
        assert!(decode_llvm_mlir_v6_with_slabs(&c)?.is_none());
    }

    let mut s0123 = s01.clone();
    s0123.extend(build_section(2, &valid_s2, None));
    s0123.extend(build_section(3, &valid_s3, None));
    assert!(decode_llvm_mlir_v6_with_slabs(&s0123)?.is_none());

    for bad_s4 in [Vec::new(), uv(0)] {
        let mut c = s0123.clone();
        c.extend(build_section(4, &bad_s4, None));
        assert!(decode_llvm_mlir_v6_with_slabs(&c)?.is_none());
    }

    // Cover `decode_v6_attr_with_container(...)?` error propagation (`L3718`) on truncated `>= 4 KiB` Section-2 constant
    let trunc_s2 = [
        uv(18),
        uv(0),
        uv(ZERO_COPY_DENSE_SLAB_MIN_BYTES as u64),
        vec![0_u8; 4],
    ]
    .concat();
    let trunc_s3 = [
        uv(1),
        uv(0),
        uv(0),
        uv(1),
        uv(((trunc_s2.len() as u64) << 1) | 1),
    ]
    .concat();
    let mut trunc_c = s01;
    trunc_c.extend(build_section(2, &trunc_s2, None));
    trunc_c.extend(build_section(3, &trunc_s3, None));
    trunc_c.extend(build_section(4, &[uv(0), uv(1)].concat(), None));
    assert!(matches!(
        decode_llvm_mlir_v6_with_slabs(&trunc_c),
        Err(LibTpuError::MlirDenseResourceBorrowError(_))
    ));

    // Cover all 4 `should_emit_func_sharding` arms when `has_sdy_mesh == false`:
    // 2-arg function, 1-arg `"replicated"`, 1-arg `"last_tile_dim"`, and 1-arg tile-only.
    let sh_tables = V6Tables {
        attrs: vec![
            RawV6Attr::Str(String::from("mhlo.sharding")), // 0
            RawV6Attr::Str(String::from("{devices=[2,2]<=[4]}")), // 1
            RawV6Attr::Str(String::from("{replicated}")),  // 2
            RawV6Attr::Str(String::from("{devices=[2,2]<=[4] last_tile_dim_replicate}")), // 3
            RawV6Attr::Dict(vec![(0, 1)]),                 // 4
            RawV6Attr::Dict(vec![(0, 2)]),                 // 5
            RawV6Attr::Dict(vec![(0, 3)]),                 // 6
            RawV6Attr::Array(vec![4, 4]),                  // 7 (2-arg)
            RawV6Attr::Array(vec![5]),                     // 8 (replicated)
            RawV6Attr::Array(vec![6]),                     // 9 (last_tile_dim)
            RawV6Attr::Array(vec![4]),                     // 10 (1-arg tile-only)
            RawV6Attr::Str(String::from("fn_a")),          // 11
            RawV6Attr::TypeRef(1),                         // 12 (TypeRef -> 2-arg Func)
            RawV6Attr::TypeRef(2),                         // 13 (TypeRef -> 1-arg Func)
        ],
        types: vec![
            RawV6Type::Float("f32"),              // 0
            RawV6Type::Func(vec![0, 0], vec![0]), // 1 (2-arg)
            RawV6Type::Func(vec![0], vec![0]),    // 2 (1-arg)
        ],
        props: vec![
            vec![(7 << 1) | 1, 12, (7 << 1) | 1, 11],
            vec![(8 << 1) | 1, 13, (8 << 1) | 1, 11],
            vec![(9 << 1) | 1, 13, (9 << 1) | 1, 11],
            vec![(10 << 1) | 1, 13, (10 << 1) | 1, 11],
        ],
    };
    let mk_fn_node = |p_idx: usize| V6OpNode {
        name: String::from("func.func"),
        dict_attr_idx: None,
        prop_idx: Some(p_idx),
        result_types: Vec::new(),
        operands: Vec::new(),
        regions: Vec::new(),
    };
    let sh_root = V6OpNode {
        name: String::from("builtin.module"),
        dict_attr_idx: None,
        prop_idx: None,
        result_types: Vec::new(),
        operands: Vec::new(),
        regions: vec![V6Region {
            is_isolated: true,
            arg_types: Vec::new(),
            ops: vec![mk_fn_node(0), mk_fn_node(1), mk_fn_node(2), mk_fn_node(3)],
        }],
    };
    let sh_rendered = render_v6_module_text(&sh_tables, &sh_root);
    assert!(sh_rendered.contains("{replicated}"));
    assert!(sh_rendered.contains("last_tile_dim_replicate"));

    // Verify `slice_to_zero_copy_slab` both within and outside a container slab
    let backing = vec![0x77_u8; ZERO_COPY_DENSE_SLAB_MIN_BYTES * 2];
    let root_slab = AlignedTensorSlab::from_vec(backing);
    let root_slice = root_slab.as_slice();
    let sub_in = root_slice
        .get(256..256 + ZERO_COPY_DENSE_SLAB_MIN_BYTES)
        .unwrap_or(&[]);
    let carved = slice_to_zero_copy_slab(sub_in, Some((root_slice.as_ptr() as usize, &root_slab)));
    assert_eq!(carved.len(), ZERO_COPY_DENSE_SLAB_MIN_BYTES);
    let standalone = [0x11_u8; 64];
    let fallback_carved = slice_to_zero_copy_slab(&standalone, Some((usize::MAX, &root_slab)));
    assert_eq!(fallback_carved.as_slice(), &standalone);
    let short_root = AlignedTensorSlab::from_slice(standalone.get(..16).unwrap_or(&[]));
    let out_of_bounds_sub = standalone.get(8..32).unwrap_or(&[]);
    let oob_carved = slice_to_zero_copy_slab(
        out_of_bounds_sub,
        Some((standalone.as_ptr() as usize, &short_root)),
    );
    assert_eq!(oob_carved.as_slice(), out_of_bounds_sub);
    Ok(())
}
