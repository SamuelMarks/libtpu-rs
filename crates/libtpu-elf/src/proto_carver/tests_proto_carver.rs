//! Unit tests for ELF64 descriptor-table carving, `FileTocEntry`, and Brotli CSR maps.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use crate::proto::ProtoSchemaMessage as _;
use prost::Message as _;
use std::fmt::Write as _;

use crate::carver::verify_filewrapper_toc_md5;
use std::io::Write as _;

/// Builds a minimal synthetic 64-bit ELF shared object containing `.rela.dyn`,
/// `.rodata`, `.data.rel.ro`, `protodesc_cold`, and `filewrapper_toc` for unit testing.
///
/// # Arguments
///
/// * `fd_bytes` - Wire-encoded `FileDescriptorProto` payload.
/// * `toc_name` - Raw C-string bytes for the `FileToc` resource name.
/// * `toc_payload` - Raw binary payload for the `FileToc` resource.
/// * `corrupt_toc_md5` - Whether to flip a bit in the expected MD5 digest.
fn build_synthetic_forensics_elf64(
    fd_bytes: &[u8],
    toc_name: &[u8],
    toc_payload: &[u8],
    corrupt_toc_md5: bool,
) -> Vec<u8> {
    let non_proto_fd = FileDescriptorProto {
        name: Some(String::from("ignored.txt")),
        ..FileDescriptorProto::default()
    }
    .encode_to_vec();
    build_one_pt_load_elf(
        fd_bytes,
        &non_proto_fd,
        toc_name,
        toc_payload,
        corrupt_toc_md5,
    )
}

/// Builds a 1:1 `PT_LOAD` mapped ELF64 (`vaddr = 0x100000 + file_offset`) with `PT_DYNAMIC`.
///
/// # Arguments
///
/// * `fd_bytes` - Valid `.proto` wire-encoded `FileDescriptorProto` slice.
/// * `non_proto_fd` - Non-`.proto` wire-encoded `FileDescriptorProto` slice.
/// * `toc_name` - Resource name bytes for `filewrapper_toc`.
/// * `toc_payload` - Resource data bytes for `filewrapper_toc`.
/// * `corrupt_toc_md5` - Whether to intentionally corrupt the `FileToc` MD5 checksum.
#[allow(clippy::too_many_lines)]
fn build_one_pt_load_elf(
    fd_bytes: &[u8],
    non_proto_fd: &[u8],
    toc_name: &[u8],
    toc_payload: &[u8],
    corrupt_toc_md5: bool,
) -> Vec<u8> {
    let base_va = 0x10_0000_u64;
    let shstrtab =
        b"\0.shstrtab\0.dynstr\0.dynsym\0.rela.dyn\0.rodata\0.data.rel.ro\0protodesc_cold\0filewrapper_toc\0";
    let ehdr_size = 64_usize;
    let phdr_size = 56_usize;
    let num_phdrs = 2_usize;
    let header_bytes = ehdr_size + num_phdrs * phdr_size;

    let mut buf = vec![0_u8; header_bytes];
    let pad8 = |b: &mut Vec<u8>| {
        while b.len() % 8 != 0 {
            b.push(0);
        }
    };

    let shstr_off = buf.len();
    buf.extend_from_slice(shstrtab);
    pad8(&mut buf);

    let dynstr_off = buf.len();
    buf.push(0);
    pad8(&mut buf);

    let dynsym_off = buf.len();
    buf.extend_from_slice(&[0_u8; 24]);
    pad8(&mut buf);

    let rodata_off = buf.len();
    let name_vaddr = base_va + (buf.len() as u64);
    buf.extend_from_slice(toc_name);
    buf.push(0);
    let payload_vaddr = base_va + (buf.len() as u64);
    buf.extend_from_slice(toc_payload);
    let empty_cstr_vaddr = base_va + (buf.len() as u64);
    buf.push(0);
    // Unterminated bytes at end of buffer check
    pad8(&mut buf);

    let pdesc_off = buf.len();
    let fd_vaddr = base_va + (buf.len() as u64);
    buf.extend_from_slice(fd_bytes);
    let non_proto_vaddr = base_va + (buf.len() as u64);
    buf.extend_from_slice(non_proto_fd);
    let bad_wire_vaddr = base_va + (buf.len() as u64);
    buf.extend_from_slice(&[0xFF; 12]);
    let pdesc_len = buf.len() - pdesc_off;
    pad8(&mut buf);

    let drel_off = buf.len();
    let tbl0_vaddr = base_va + (buf.len() as u64);
    buf.extend_from_slice(&0_u32.to_le_bytes());
    buf.extend_from_slice(&u32::try_from(fd_bytes.len()).unwrap_or(0).to_le_bytes());
    buf.extend_from_slice(&[0_u8; 24]);

    let tbl1_vaddr = base_va + (buf.len() as u64);
    buf.extend_from_slice(&0_u32.to_le_bytes());
    buf.extend_from_slice(&u32::try_from(non_proto_fd.len()).unwrap_or(0).to_le_bytes());
    buf.extend_from_slice(&[0_u8; 24]);

    let tbl2_vaddr = base_va + (buf.len() as u64);
    buf.extend_from_slice(&1_u32.to_le_bytes());
    buf.extend_from_slice(&16_u32.to_le_bytes());
    buf.extend_from_slice(&[0_u8; 24]);

    let tbl3_vaddr = base_va + (buf.len() as u64);
    buf.extend_from_slice(&0_u32.to_le_bytes());
    buf.extend_from_slice(&12_u32.to_le_bytes());
    buf.extend_from_slice(&[0_u8; 24]);

    let tbl4_vaddr = base_va + (buf.len() as u64);
    buf.extend_from_slice(&0_u32.to_le_bytes());
    buf.extend_from_slice(&9_999_999_u32.to_le_bytes());
    buf.extend_from_slice(&[0_u8; 24]);

    let tbl5_vaddr = base_va + (buf.len() as u64);
    buf.extend_from_slice(&0_u32.to_le_bytes());
    buf.extend_from_slice(&4_u32.to_le_bytes());
    buf.extend_from_slice(&[0_u8; 24]);

    let toc_a_vaddr = base_va + (buf.len() as u64);
    let mut md5 = compute_rfc1321_md5(toc_payload);
    if corrupt_toc_md5 && let Some(first_byte) = md5.first_mut() {
        *first_byte ^= 0xFF;
    }
    buf.extend_from_slice(&0_u64.to_le_bytes());
    buf.extend_from_slice(&0_u64.to_le_bytes());
    buf.extend_from_slice(&(toc_payload.len() as u64).to_le_bytes());
    buf.extend_from_slice(&md5);

    let toc_empty_vaddr = base_va + (buf.len() as u64);
    buf.extend_from_slice(&0_u64.to_le_bytes());
    buf.extend_from_slice(&0_u64.to_le_bytes());
    buf.extend_from_slice(&1_u64.to_le_bytes());
    buf.extend_from_slice(&[0_u8; 16]);

    let toc_baddata_vaddr = base_va + (buf.len() as u64);
    buf.extend_from_slice(&0_u64.to_le_bytes());
    buf.extend_from_slice(&0_u64.to_le_bytes());
    buf.extend_from_slice(&1_u64.to_le_bytes());
    buf.extend_from_slice(&[0_u8; 16]);

    let toc_oversize_vaddr = base_va + (buf.len() as u64);
    buf.extend_from_slice(&0_u64.to_le_bytes());
    buf.extend_from_slice(&0_u64.to_le_bytes());
    buf.extend_from_slice(&9_999_999_u64.to_le_bytes());
    buf.extend_from_slice(&[0_u8; 16]);

    let toc_zeromd5_vaddr = base_va + (buf.len() as u64);
    buf.extend_from_slice(&0_u64.to_le_bytes());
    buf.extend_from_slice(&0_u64.to_le_bytes());
    buf.extend_from_slice(&(toc_payload.len() as u64).to_le_bytes());
    buf.extend_from_slice(&[0_u8; 16]);

    let toc_nodata_vaddr = base_va + (buf.len() as u64);
    buf.extend_from_slice(&[0_u8; 40]);

    let toc_single_vaddr = base_va + (buf.len() as u64);
    buf.extend_from_slice(&0_u64.to_le_bytes());
    buf.extend_from_slice(&0_u64.to_le_bytes());
    buf.extend_from_slice(&(toc_payload.len() as u64).to_le_bytes());
    buf.extend_from_slice(&[0_u8; 16]);
    buf.extend_from_slice(&[0_u8; 40]);
    let drel_len = buf.len() - drel_off;
    pad8(&mut buf);

    let ftoc_off = buf.len();
    let ftoc_vaddr = base_va + (buf.len() as u64);
    buf.extend_from_slice(&[0_u8; 32]);
    let ftoc_len = 32_usize;
    pad8(&mut buf);

    let push_rela = |b: &mut Vec<u8>, r_off: u64, r_add: i64| {
        b.extend_from_slice(&r_off.to_le_bytes());
        b.extend_from_slice(&8_u64.to_le_bytes());
        b.extend_from_slice(&r_add.to_le_bytes());
    };
    let rela_off = buf.len();
    let rela_vaddr = base_va + (buf.len() as u64);
    let mut rela_bytes = Vec::new();
    push_rela(&mut rela_bytes, tbl0_vaddr + 8, -1);
    push_rela(&mut rela_bytes, tbl0_vaddr + 8, 0x100);
    push_rela(&mut rela_bytes, 4, i64::try_from(fd_vaddr).unwrap_or(0));
    push_rela(
        &mut rela_bytes,
        0x999_008,
        i64::try_from(fd_vaddr).unwrap_or(0),
    );
    push_rela(
        &mut rela_bytes,
        tbl0_vaddr + 8,
        i64::try_from(fd_vaddr).unwrap_or(0),
    );
    push_rela(
        &mut rela_bytes,
        tbl1_vaddr + 8,
        i64::try_from(non_proto_vaddr).unwrap_or(0),
    );
    push_rela(
        &mut rela_bytes,
        tbl2_vaddr + 8,
        i64::try_from(fd_vaddr).unwrap_or(0),
    );
    push_rela(
        &mut rela_bytes,
        tbl3_vaddr + 8,
        i64::try_from(bad_wire_vaddr).unwrap_or(0),
    );
    push_rela(
        &mut rela_bytes,
        tbl4_vaddr + 8,
        i64::try_from(fd_vaddr).unwrap_or(0),
    );
    push_rela(
        &mut rela_bytes,
        tbl5_vaddr + 8,
        i64::try_from(fd_vaddr).unwrap_or(0),
    );

    push_rela(
        &mut rela_bytes,
        ftoc_vaddr,
        i64::try_from(toc_a_vaddr).unwrap_or(0),
    );
    push_rela(&mut rela_bytes, ftoc_vaddr + 16, 0x999_000);
    push_rela(
        &mut rela_bytes,
        ftoc_vaddr + 24,
        i64::try_from(toc_single_vaddr).unwrap_or(0),
    );
    push_rela(
        &mut rela_bytes,
        0x999_000,
        i64::try_from(name_vaddr).unwrap_or(0),
    );
    push_rela(
        &mut rela_bytes,
        0x999_008,
        i64::try_from(payload_vaddr).unwrap_or(0),
    );

    push_rela(
        &mut rela_bytes,
        toc_a_vaddr,
        i64::try_from(name_vaddr).unwrap_or(0),
    );
    push_rela(
        &mut rela_bytes,
        toc_a_vaddr + 8,
        i64::try_from(payload_vaddr).unwrap_or(0),
    );
    push_rela(
        &mut rela_bytes,
        toc_empty_vaddr,
        i64::try_from(empty_cstr_vaddr).unwrap_or(0),
    );
    push_rela(
        &mut rela_bytes,
        toc_empty_vaddr + 8,
        i64::try_from(payload_vaddr).unwrap_or(0),
    );
    push_rela(
        &mut rela_bytes,
        toc_baddata_vaddr,
        i64::try_from(name_vaddr).unwrap_or(0),
    );
    push_rela(&mut rela_bytes, toc_baddata_vaddr + 8, 0x888_000);
    push_rela(
        &mut rela_bytes,
        toc_oversize_vaddr,
        i64::try_from(name_vaddr).unwrap_or(0),
    );
    push_rela(
        &mut rela_bytes,
        toc_oversize_vaddr + 8,
        i64::try_from(payload_vaddr).unwrap_or(0),
    );
    push_rela(
        &mut rela_bytes,
        toc_zeromd5_vaddr,
        i64::try_from(name_vaddr).unwrap_or(0),
    );
    push_rela(
        &mut rela_bytes,
        toc_zeromd5_vaddr + 8,
        i64::try_from(payload_vaddr).unwrap_or(0),
    );
    push_rela(
        &mut rela_bytes,
        toc_nodata_vaddr,
        i64::try_from(name_vaddr).unwrap_or(0),
    );
    push_rela(
        &mut rela_bytes,
        toc_single_vaddr,
        i64::try_from(name_vaddr).unwrap_or(0),
    );
    push_rela(
        &mut rela_bytes,
        toc_single_vaddr + 8,
        i64::try_from(payload_vaddr).unwrap_or(0),
    );

    buf.extend_from_slice(&rela_bytes);
    pad8(&mut buf);

    let dyn_off = buf.len();
    let dyn_vaddr = base_va + (buf.len() as u64);
    let mut dyn_bytes = Vec::new();
    for (tag, val) in [
        (5_u64, base_va + (dynstr_off as u64)),
        (10_u64, 1_u64),
        (6_u64, base_va + (dynsym_off as u64)),
        (11_u64, 24_u64),
        (7_u64, rela_vaddr),
        (8_u64, rela_bytes.len() as u64),
        (9_u64, 24_u64),
        (0_u64, 0_u64),
    ] {
        dyn_bytes.extend_from_slice(&tag.to_le_bytes());
        dyn_bytes.extend_from_slice(&val.to_le_bytes());
    }
    buf.extend_from_slice(&dyn_bytes);
    pad8(&mut buf);

    let load_filesz = buf.len();
    let shoff = buf.len();

    let pack_shdr = |name_idx: u32,
                     sh_type: u32,
                     flags: u64,
                     addr: u64,
                     off: usize,
                     sz: usize,
                     link: u32,
                     entsz: u64| {
        let mut v = Vec::with_capacity(64);
        v.extend_from_slice(&name_idx.to_le_bytes());
        v.extend_from_slice(&sh_type.to_le_bytes());
        v.extend_from_slice(&flags.to_le_bytes());
        v.extend_from_slice(&addr.to_le_bytes());
        v.extend_from_slice(&(off as u64).to_le_bytes());
        v.extend_from_slice(&(sz as u64).to_le_bytes());
        v.extend_from_slice(&link.to_le_bytes());
        v.extend_from_slice(&0_u32.to_le_bytes());
        v.extend_from_slice(&8_u64.to_le_bytes());
        v.extend_from_slice(&entsz.to_le_bytes());
        v
    };

    buf.extend_from_slice(&pack_shdr(0, 0, 0, 0, 0, 0, 0, 0));
    buf.extend_from_slice(&pack_shdr(1, 3, 0, 0, shstr_off, shstrtab.len(), 0, 0));
    buf.extend_from_slice(&pack_shdr(
        11,
        3,
        2,
        base_va + (dynstr_off as u64),
        dynstr_off,
        1,
        0,
        0,
    ));
    buf.extend_from_slice(&pack_shdr(
        19,
        11,
        2,
        base_va + (dynsym_off as u64),
        dynsym_off,
        24,
        2,
        24,
    ));
    buf.extend_from_slice(&pack_shdr(
        27,
        4,
        2,
        rela_vaddr,
        rela_off,
        rela_bytes.len(),
        3,
        24,
    ));
    buf.extend_from_slice(&pack_shdr(
        0,
        6,
        3,
        dyn_vaddr,
        dyn_off,
        dyn_bytes.len(),
        2,
        16,
    ));
    buf.extend_from_slice(&pack_shdr(
        37,
        1,
        2,
        base_va + (rodata_off as u64),
        rodata_off,
        pdesc_off - rodata_off,
        0,
        0,
    ));
    buf.extend_from_slice(&pack_shdr(
        45,
        1,
        3,
        base_va + (drel_off as u64),
        drel_off,
        drel_len,
        0,
        0,
    ));
    buf.extend_from_slice(&pack_shdr(
        58,
        1,
        2,
        base_va + (pdesc_off as u64),
        pdesc_off,
        pdesc_len,
        0,
        0,
    ));
    buf.extend_from_slice(&pack_shdr(73, 1, 3, ftoc_vaddr, ftoc_off, ftoc_len, 0, 0));
    buf.extend_from_slice(&pack_shdr(
        0,
        SHT_NOBITS,
        3,
        base_va + 0x80_0000,
        load_filesz,
        64,
        0,
        0,
    ));
    buf.extend_from_slice(&pack_shdr(
        0,
        1,
        2,
        base_va + 0x70_0000,
        load_filesz,
        0,
        0,
        0,
    ));

    let mut hdr = Vec::with_capacity(header_bytes);
    hdr.extend_from_slice(b"\x7fELF\x02\x01\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00");
    hdr.extend_from_slice(&3_u16.to_le_bytes());
    hdr.extend_from_slice(&62_u16.to_le_bytes());
    hdr.extend_from_slice(&1_u32.to_le_bytes());
    hdr.extend_from_slice(&0_u64.to_le_bytes());
    hdr.extend_from_slice(&(ehdr_size as u64).to_le_bytes());
    hdr.extend_from_slice(&(shoff as u64).to_le_bytes());
    hdr.extend_from_slice(&0_u32.to_le_bytes());
    hdr.extend_from_slice(&u16::try_from(ehdr_size).unwrap_or(0).to_le_bytes());
    hdr.extend_from_slice(&u16::try_from(phdr_size).unwrap_or(0).to_le_bytes());
    hdr.extend_from_slice(&u16::try_from(num_phdrs).unwrap_or(0).to_le_bytes());
    hdr.extend_from_slice(&64_u16.to_le_bytes());
    hdr.extend_from_slice(&12_u16.to_le_bytes());
    hdr.extend_from_slice(&1_u16.to_le_bytes());

    // PT_LOAD (type=1, flags=6) covering [0 .. load_filesz) at base_va
    hdr.extend_from_slice(&1_u32.to_le_bytes());
    hdr.extend_from_slice(&6_u32.to_le_bytes());
    hdr.extend_from_slice(&0_u64.to_le_bytes());
    hdr.extend_from_slice(&base_va.to_le_bytes());
    hdr.extend_from_slice(&base_va.to_le_bytes());
    hdr.extend_from_slice(&(load_filesz as u64).to_le_bytes());
    hdr.extend_from_slice(&(load_filesz as u64).to_le_bytes());
    hdr.extend_from_slice(&0x1000_u64.to_le_bytes());

    // PT_DYNAMIC (type=2, flags=6)
    hdr.extend_from_slice(&2_u32.to_le_bytes());
    hdr.extend_from_slice(&6_u32.to_le_bytes());
    hdr.extend_from_slice(&(dyn_off as u64).to_le_bytes());
    hdr.extend_from_slice(&dyn_vaddr.to_le_bytes());
    hdr.extend_from_slice(&dyn_vaddr.to_le_bytes());
    hdr.extend_from_slice(&(dyn_bytes.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&(dyn_bytes.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&8_u64.to_le_bytes());

    if let Some(dst) = buf.get_mut(..header_bytes) {
        dst.copy_from_slice(&hdr);
    }
    buf
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_descriptor_table_carver_and_filewrapper_toc_synthetic() -> LibTpuResult<()> {
    let sample_fd = FileDescriptorProto {
        name: Some(String::from("platforms/deepsea/6acc60406/test_isa.proto")),
        package: Some(String::from("asic_sw.6acc60406")),
        syntax: Some(String::from("editions")),
        dependency: vec![String::from("base_a.proto"), String::from("base_b.proto")],
        public_dependency: vec![0],
        enum_type: vec![prost_types::EnumDescriptorProto {
            name: Some(String::from("SlotKind")),
            value: vec![
                prost_types::EnumValueDescriptorProto {
                    name: Some(String::from("SLOT_NONE")),
                    number: Some(0),
                    options: None,
                },
                prost_types::EnumValueDescriptorProto {
                    name: Some(String::from("SLOT_ALIAS")),
                    number: Some(0),
                    options: None,
                },
            ],
            options: None,
            reserved_range: vec![],
            reserved_name: vec![],
        }],
        message_type: vec![prost_types::DescriptorProto {
            name: Some(String::from("BundleSpec")),
            field: vec![
                prost_types::FieldDescriptorProto {
                    name: Some(String::from("attrs")),
                    number: Some(1),
                    label: Some(3),
                    r#type: Some(11),
                    type_name: Some(String::from(".asic_sw.6acc60406.BundleSpec.AttrsEntry")),
                    ..prost_types::FieldDescriptorProto::default()
                },
                prost_types::FieldDescriptorProto {
                    name: Some(String::from("choice_i32")),
                    number: Some(2),
                    label: Some(1),
                    r#type: Some(5),
                    oneof_index: Some(0),
                    ..prost_types::FieldDescriptorProto::default()
                },
                prost_types::FieldDescriptorProto {
                    name: Some(String::from("opt_flag")),
                    number: Some(3),
                    label: Some(1),
                    r#type: Some(8),
                    oneof_index: Some(1),
                    proto3_optional: Some(true),
                    ..prost_types::FieldDescriptorProto::default()
                },
                prost_types::FieldDescriptorProto {
                    name: Some(String::from("tags")),
                    number: Some(4),
                    label: Some(3),
                    r#type: Some(9),
                    ..prost_types::FieldDescriptorProto::default()
                },
                prost_types::FieldDescriptorProto {
                    name: Some(String::from("plain_u32")),
                    number: Some(5),
                    label: Some(1),
                    r#type: Some(13),
                    ..prost_types::FieldDescriptorProto::default()
                },
                prost_types::FieldDescriptorProto {
                    name: Some(String::from("editions_legacy_req")),
                    number: Some(6),
                    label: Some(2),
                    r#type: Some(13),
                    ..prost_types::FieldDescriptorProto::default()
                },
            ],
            nested_type: vec![
                prost_types::DescriptorProto {
                    name: Some(String::from("AttrsEntry")),
                    field: vec![
                        prost_types::FieldDescriptorProto {
                            name: Some(String::from("key")),
                            number: Some(1),
                            label: Some(1),
                            r#type: Some(9),
                            ..prost_types::FieldDescriptorProto::default()
                        },
                        prost_types::FieldDescriptorProto {
                            name: Some(String::from("value")),
                            number: Some(2),
                            label: Some(1),
                            r#type: Some(4),
                            ..prost_types::FieldDescriptorProto::default()
                        },
                    ],
                    options: Some(prost_types::MessageOptions {
                        map_entry: Some(true),
                        ..prost_types::MessageOptions::default()
                    }),
                    ..prost_types::DescriptorProto::default()
                },
                prost_types::DescriptorProto {
                    name: Some(String::from("NestedSub")),
                    ..prost_types::DescriptorProto::default()
                },
            ],
            enum_type: vec![prost_types::EnumDescriptorProto {
                name: Some(String::from("InnerMode")),
                value: vec![prost_types::EnumValueDescriptorProto {
                    name: Some(String::from("MODE_A")),
                    number: Some(0),
                    options: None,
                }],
                options: None,
                reserved_range: vec![],
                reserved_name: vec![],
            }],
            oneof_decl: vec![
                prost_types::OneofDescriptorProto {
                    name: Some(String::from("payload_kind")),
                    options: None,
                },
                prost_types::OneofDescriptorProto {
                    name: Some(String::from("_opt_flag")),
                    options: None,
                },
            ],
            reserved_range: vec![
                prost_types::descriptor_proto::ReservedRange {
                    start: Some(10),
                    end: Some(11),
                },
                prost_types::descriptor_proto::ReservedRange {
                    start: Some(20),
                    end: Some(25),
                },
            ],
            reserved_name: vec![String::from("legacy_slot")],
            ..prost_types::DescriptorProto::default()
        }],
        ..FileDescriptorProto::default()
    };

    let proto_text = decompile_file_descriptor_to_proto(&sample_fd);
    assert!(proto_text.contains("package asic_sw.c_6acc60406;"));
    assert!(proto_text.contains(r#"import public "base_a.proto";"#));
    assert!(proto_text.contains(r#"import "base_b.proto";"#));
    assert!(proto_text.contains("option allow_alias = true;"));
    assert!(proto_text.contains("map<string, uint64> attrs = 1;"));
    assert!(proto_text.contains("oneof payload_kind {"));
    assert!(proto_text.contains("optional bool opt_flag = 3;"));
    assert!(proto_text.contains("reserved 10;"));
    assert!(proto_text.contains("reserved 20 to 24;"));
    assert!(proto_text.contains(r#"reserved "legacy_slot";"#));

    // Also test proto2 required + empty package + empty sanitize
    assert_eq!(sanitize_proto_qualified_name(""), "");
    let proto2_fd = FileDescriptorProto {
        name: Some(String::from("base_a.proto")),
        syntax: Some(String::from("proto2")),
        dependency: vec![String::from("google/protobuf/any.proto")],
        message_type: vec![prost_types::DescriptorProto {
            name: Some(String::from("ReqMsg")),
            field: vec![
                prost_types::FieldDescriptorProto {
                    name: Some(String::from("req_id")),
                    number: Some(1),
                    label: Some(2),
                    r#type: Some(5),
                    ..prost_types::FieldDescriptorProto::default()
                },
                prost_types::FieldDescriptorProto {
                    name: Some(String::from("opt_id")),
                    number: Some(2),
                    label: Some(1),
                    r#type: Some(5),
                    ..prost_types::FieldDescriptorProto::default()
                },
                prost_types::FieldDescriptorProto {
                    name: Some(String::from("unlabeled_id")),
                    number: Some(3),
                    label: None,
                    r#type: Some(5),
                    ..prost_types::FieldDescriptorProto::default()
                },
            ],
            ..prost_types::DescriptorProto::default()
        }],
        ..FileDescriptorProto::default()
    };
    let p2_text = decompile_file_descriptor_to_proto(&proto2_fd);
    assert!(p2_text.contains(r#"syntax = "proto2";"#));
    assert!(p2_text.contains("required int32 req_id = 1;"));
    assert!(p2_text.contains("optional int32 opt_id = 2;"));

    let base_b_fd = FileDescriptorProto {
        name: Some(String::from("base_b.proto")),
        dependency: vec![String::from("base_a.proto")],
        ..FileDescriptorProto::default()
    };
    let sorted = topological_sort_file_descriptors(&[
        FileDescriptorProto::default(),
        sample_fd.clone(),
        base_b_fd,
        proto2_fd,
    ])?;
    assert_eq!(sorted.len(), 3);
    assert_eq!(
        sorted.first().and_then(|f| f.name.as_deref()),
        Some("base_a.proto")
    );

    // Cyclic dependency detection
    let cyc1 = FileDescriptorProto {
        name: Some(String::from("c1.proto")),
        dependency: vec![String::from("c2.proto")],
        ..FileDescriptorProto::default()
    };
    let cyc2 = FileDescriptorProto {
        name: Some(String::from("c2.proto")),
        dependency: vec![String::from("c1.proto")],
        ..FileDescriptorProto::default()
    };
    assert!(topological_sort_file_descriptors(&[cyc1, cyc2]).is_err());

    // Synthetic ELF64 extraction tests
    let fd_wire = sample_fd.encode_to_vec();
    let elf_ok = build_synthetic_forensics_elf64(&fd_wire, b"sample_blob.bin", b"tpu-data", false);
    let carved = extract_elf64_descriptor_table_protos(&elf_ok)?;
    assert_eq!(carved.len(), 1);
    if let Some(first_rec) = carved.first() {
        let cloned_rec = first_rec.clone();
        assert_eq!(&cloned_rec, first_rec);
        assert_ne!(format!("{cloned_rec:?}"), "");
        assert_eq!(first_rec.raw_wire_bytes.as_slice(), fd_wire.as_slice());
    }

    let toc_entries = extract_elf64_filewrapper_toc_entries(&elf_ok)?;
    assert_eq!(toc_entries.len(), 3);
    assert_eq!(
        toc_entries.first().map(|e| e.name.as_str()),
        Some("sample_blob.bin")
    );
    verify_filewrapper_toc_md5(&toc_entries)?;

    // Corrupt MD5 flagged as md5_verified == false and rejected by verify_filewrapper_toc_md5
    let elf_bad_md5 =
        build_synthetic_forensics_elf64(&fd_wire, b"sample_blob.bin", b"tpu-data", true);
    let bad_entries = extract_elf64_filewrapper_toc_entries(&elf_bad_md5)?;
    assert_eq!(bad_entries.first().map(|e| e.md5_verified), Some(false));
    assert!(verify_filewrapper_toc_md5(&bad_entries).is_err());

    // Minimal valid 32-bit & 64-bit ELF headers without sections
    let mut min_elf32 = Vec::with_capacity(52);
    min_elf32.extend_from_slice(b"\x7fELF\x01\x01\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00");
    min_elf32.extend_from_slice(&3_u16.to_le_bytes());
    min_elf32.extend_from_slice(&3_u16.to_le_bytes());
    min_elf32.extend_from_slice(&1_u32.to_le_bytes());
    min_elf32.extend_from_slice(&[0_u8; 16]);
    min_elf32.extend_from_slice(&52_u16.to_le_bytes());
    min_elf32.extend_from_slice(&[0_u8; 10]);
    assert!(extract_elf64_descriptor_table_protos(&min_elf32).is_err());

    let mut min_elf64 = Vec::with_capacity(64);
    min_elf64.extend_from_slice(b"\x7fELF\x02\x01\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00");
    min_elf64.extend_from_slice(&3_u16.to_le_bytes());
    min_elf64.extend_from_slice(&62_u16.to_le_bytes());
    min_elf64.extend_from_slice(&1_u32.to_le_bytes());
    min_elf64.extend_from_slice(&[0_u8; 28]);
    min_elf64.extend_from_slice(&64_u16.to_le_bytes());
    min_elf64.extend_from_slice(&[0_u8; 10]);
    assert!(extract_elf64_descriptor_table_protos(&min_elf64).is_err());
    assert!(extract_elf64_filewrapper_toc_entries(&min_elf64).is_err());
    assert!(extract_elf64_descriptor_table_protos(b"not-an-elf").is_err());
    assert!(extract_elf64_filewrapper_toc_entries(b"not-an-elf").is_err());

    // Helper edge cases
    let spans = [AllocSectionSpan {
        addr: 0x1000,
        offset: 0,
        size: 4,
    }];
    if let Some(&span_copy) = spans.first() {
        assert_ne!(format!("{span_copy:?}"), "");
    }
    assert!(read_elf_cstring(b"abcd", &spans, 0x1000).is_none());

    Ok(())
}

#[test]
fn test_decode_encoded_gcsr_brotli_csr_map_and_cached_libtpu() -> LibTpuResult<()> {
    let gcsr = RegisterTranslatorData {
        nodes: vec![
            crate::proto::EncodedNode {
                mnemonic: String::from("vlc_tc_core_state"),
                registers: vec![EncodedRegister {
                    name: String::from("RUN_STATUS"),
                    offset: 0x18,
                    register_data: vec![],
                    width: 8,
                    register_data_index: 0,
                }],
                memories: vec![],
                tag: Vec::new(),
                base_offset: 0xa842_2000,
                layout_index: 0,
            },
            crate::proto::EncodedNode {
                mnemonic: String::from("shared_node"),
                registers: vec![],
                memories: vec![],
                tag: Vec::new(),
                base_offset: 0xb034_0000,
                layout_index: 0,
            },
            crate::proto::EncodedNode {
                mnemonic: String::from("unmapped_layout_node"),
                registers: vec![],
                memories: vec![],
                tag: Vec::new(),
                base_offset: 0xc000_0000,
                layout_index: -1,
            },
            crate::proto::EncodedNode {
                mnemonic: String::from("oob_layout_node"),
                registers: vec![],
                memories: vec![],
                tag: Vec::new(),
                base_offset: 0xd000_0000,
                layout_index: 99,
            },
        ],
        register_data_table: vec![],
        node_layout_table: vec![crate::proto::EncodedNode {
            mnemonic: String::new(),
            registers: vec![EncodedRegister {
                name: String::from("VIRT_FISH_ADDR"),
                offset: 0x0,
                register_data: vec![],
                width: 0,
                register_data_index: 0,
            }],
            memories: vec![],
            tag: Vec::new(),
            base_offset: 0,
            layout_index: 0,
        }],
    };

    let wire = gcsr.encode_proto();
    let mut br_bytes = Vec::new();
    {
        let mut writer = brotli::CompressorWriter::new(&mut br_bytes, 4096, 4, 20);
        writer
            .write_all(&wire)
            .map_err(|e| LibTpuError::BinaryFormatError {
                reason: format!("brotli compress failed: {e}"),
            })?;
    }

    let entries = decode_encoded_gcsr_brotli_csr_map(&br_bytes)?;
    assert_eq!(entries.len(), 2);
    assert_eq!(
        entries.first(),
        Some(&BrotliRegisterTreeEntry {
            full_path: String::from("vlc_tc_core_state.RUN_STATUS"),
            bar0_offset: 0xa842_2018,
            width_bits: 64,
        })
    );
    assert_eq!(
        entries.get(1),
        Some(&BrotliRegisterTreeEntry {
            full_path: String::from("shared_node.VIRT_FISH_ADDR"),
            bar0_offset: 0xb034_0000,
            width_bits: 64,
        })
    );
    assert!(decode_encoded_gcsr_brotli_csr_map(b"invalid-brotli").is_err());

    let expected_proto_count = crate::parse_golden_proto_descriptors(include_str!(
        "../../../../docs/reverse_engineering/golden_proto_descriptors.json"
    ))?
    .proto_files_count;

    let tmp_export_dir =
        std::env::temp_dir().join(format!("libtpu_proto_export_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_export_dir);
    let synth_records = vec![
        DescriptorTableRecord {
            table_vaddr: 0,
            descriptor_vaddr: 0,
            descriptor_size: 0,
            file_descriptor: FileDescriptorProto::default(),
            raw_wire_bytes: Vec::new(),
        },
        DescriptorTableRecord {
            table_vaddr: 8,
            descriptor_vaddr: 16,
            descriptor_size: 12,
            file_descriptor: FileDescriptorProto {
                name: Some(String::from("sub/sample.proto")),
                package: Some(String::from("sample")),
                syntax: Some(String::from("proto3")),
                ..FileDescriptorProto::default()
            },
            raw_wire_bytes: Vec::new(),
        },
        DescriptorTableRecord {
            table_vaddr: 16,
            descriptor_vaddr: 32,
            descriptor_size: 12,
            file_descriptor: FileDescriptorProto {
                name: Some(String::from("root_only.proto")),
                syntax: Some(String::from("proto3")),
                ..FileDescriptorProto::default()
            },
            raw_wire_bytes: Vec::new(),
        },
    ];
    assert_eq!(
        export_decompiled_protos_to_dir(&synth_records, &tmp_export_dir)?,
        2
    );
    assert_eq!(
        export_decompiled_protos_to_dir(&synth_records, &tmp_export_dir)?,
        2
    );
    let blocker_file = tmp_export_dir.join("blocker_file");
    std::fs::write(&blocker_file, b"x")?;
    assert!(export_decompiled_protos_to_dir(&synth_records, &blocker_file).is_err());
    let dir_target = tmp_export_dir.join("dir_target");
    std::fs::create_dir_all(dir_target.join("root_only.proto"))?;
    assert!(export_decompiled_protos_to_dir(&synth_records, &dir_target).is_err());
    let _ = std::fs::remove_dir_all(&tmp_export_dir);

    // Verify against the real cached 469.2 MB official 0.0.54 libtpu.so when present on disk
    let real_so = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../.cache/wheels/0.0.54/libtpu.so");
    if real_so.exists() {
        let raw_elf = std::fs::read(&real_so).map_err(|e| LibTpuError::BinaryFormatError {
            reason: format!("read real libtpu.so failed: {e}"),
        })?;
        let protos = extract_elf64_descriptor_table_protos(&raw_elf)?;
        assert_eq!(protos.len(), expected_proto_count);
        let proto_out = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../docs/reverse_engineering/protos");
        let exported = export_decompiled_protos_to_dir(&protos, &proto_out)?;
        assert_eq!(exported, expected_proto_count);
        let fds: Vec<FileDescriptorProto> = protos.into_iter().map(|r| r.file_descriptor).collect();
        let topo = topological_sort_file_descriptors(&fds)?;
        assert_eq!(topo.len(), expected_proto_count);

        let toc = extract_elf64_filewrapper_toc_entries(&raw_elf)?;
        assert_eq!(toc.len(), 230);
        assert_eq!(toc.iter().filter(|e| e.md5_verified).count(), 227);
        let csr_entries: Vec<&FileTocEntry> = toc
            .iter()
            .filter(|e| e.name.ends_with("_pf_csrs.br"))
            .collect();
        assert_eq!(csr_entries.len(), 4);
        assert!(csr_entries.iter().all(|e| e.md5_verified));
        let csr_count = csr_entries.iter().try_fold(0_usize, |acc, e| {
            let regs = decode_encoded_gcsr_brotli_csr_map(&e.data)?;
            Ok::<usize, LibTpuError>(acc + regs.len())
        })?;
        assert_eq!(csr_count, 2161);
    }

    Ok(())
}
