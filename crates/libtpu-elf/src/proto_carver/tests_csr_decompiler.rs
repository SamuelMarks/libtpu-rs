//! Unit tests for static CSR forensics and 738-file `.proto` decompiler parity.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use crate::proto::ProtoSchemaMessage as _;
use prost::Message as _;
use prost_types::FileDescriptorProto;
use std::fmt::Write as _;
use std::io::Write as _;

#[test]
#[allow(clippy::too_many_lines)]
fn test_phase1_2_hardware_csr_and_cost_model_forensics() -> LibTpuResult<()> {
    use crate::proto::{BarnaCoreAddressHandlerConfig, EncodedNode, GeneralErrorSource, RegField};

    // 1. StaticCsrFamily & gcsr_swaccess_to_code branch coverage
    assert_eq!(
        StaticCsrFamily::from_mangled_shard_symbol("unrelated"),
        None
    );
    assert_eq!(
        StaticCsrFamily::from_mangled_shard_symbol("PerformanceCounterNameToString_no_ens"),
        None
    );
    assert_eq!(
        StaticCsrFamily::from_mangled_shard_symbol(
            "_ZN7asic_sw6driver7deepsea3jxc30PerformanceCounterNameToStringENS2_"
        ),
        None
    );
    assert_eq!(
        StaticCsrFamily::from_mangled_shard_symbol(
            "_ZN7asic_sw6driver7deepsea3unk31PerformanceCounterNameToString0ENS2_"
        ),
        None
    );
    for (sym, expected) in [
        (
            "_ZN3jxc31PerformanceCounterNameToString0ENS_",
            StaticCsrFamily::Jxc,
        ),
        (
            "_ZN3pfc31PerformanceCounterNameToString0ENS_",
            StaticCsrFamily::Pfc,
        ),
        (
            "_ZN3plc31PerformanceCounterNameToString0ENS_",
            StaticCsrFamily::Plc,
        ),
        (
            "_ZN3vlc31PerformanceCounterNameToString0ENS_",
            StaticCsrFamily::Vlc,
        ),
        (
            "_ZN3vfc31PerformanceCounterNameToString0ENS_",
            StaticCsrFamily::Vfc,
        ),
        (
            "_ZN3glc31PerformanceCounterNameToString0ENS_",
            StaticCsrFamily::Glc,
        ),
        (
            "_ZN3gfc31PerformanceCounterNameToString0ENS_",
            StaticCsrFamily::Gfc,
        ),
    ] {
        assert_eq!(
            StaticCsrFamily::from_mangled_shard_symbol(sym),
            Some(expected)
        );
    }
    assert_eq!(StaticCsrFamily::Jxc.default_bar_index(0x100), 2);
    assert_eq!(StaticCsrFamily::Vlc.default_bar_index(0x10500), 0);
    assert_eq!(StaticCsrFamily::Vlc.default_bar_index(0xa205_4008), 2);

    assert_eq!(gcsr_swaccess_to_code(1, "X"), "RO");
    assert_eq!(gcsr_swaccess_to_code(2, "X"), "RW");
    assert_eq!(gcsr_swaccess_to_code(11, "X"), "W1C");
    assert_eq!(gcsr_swaccess_to_code(21, "X"), "WO");
    assert_eq!(gcsr_swaccess_to_code(0, "tc.CORE_RESET"), "WO");
    assert_eq!(gcsr_swaccess_to_code(0, "dma.DOORBELL"), "WO");
    assert_eq!(gcsr_swaccess_to_code(0, "mem.ECC_FAULT"), "W1C");
    assert_eq!(gcsr_swaccess_to_code(0, "mem.PARITY"), "W1C");
    assert_eq!(gcsr_swaccess_to_code(0, "vat.ERROR_LOG"), "W1C");
    assert_eq!(gcsr_swaccess_to_code(0, "irq.INTERRUPT_STATUS"), "W1C");
    assert_eq!(gcsr_swaccess_to_code(0, "tc.RUN_STATUS"), "RO");
    assert_eq!(gcsr_swaccess_to_code(0, "tc.VWAIT_STATE"), "RO");
    assert_eq!(gcsr_swaccess_to_code(0, "clk.CYCLE_COUNTER"), "RO");
    assert_eq!(gcsr_swaccess_to_code(0, "fifo.INSERTION_COUNT"), "RO");
    assert_eq!(gcsr_swaccess_to_code(0, "fifo.TOTAL_OCCUPANCY"), "RO");
    assert_eq!(gcsr_swaccess_to_code(0, "icr.IDLE_TIMESTAMP"), "RO");
    assert_eq!(gcsr_swaccess_to_code(0, "tc.PC"), "RW");

    assert_eq!(read_le_u16(&[1], 0), 0);
    assert_eq!(read_le_u32(&[1, 2], 0), 0);
    assert_eq!(read_le_i32(&[1, 2], 0), 0);
    assert_eq!(read_le_u64(&[1, 2], 0), 0);
    assert_eq!(read_le_i64(&[1, 2], 0), 0);

    // 2. decode_encoded_gcsr_brotli_detailed branch coverage
    let gcsr_meta_inline = GcsrRegister {
        width: Some(64),
        field: vec![
            RegField {
                mnemonic: Some(String::from("run_status")),
                swaccess: Some(1),
                init: Some(3),
                msb: Some(3),
                lsb: Some(0),
                ..RegField::default()
            },
            RegField {
                mnemonic: Some(String::from("full_word")),
                swaccess: Some(2),
                init: Some(5),
                msb: Some(63),
                lsb: Some(0),
                ..RegField::default()
            },
        ],
        ..GcsrRegister::default()
    }
    .encode_proto();
    let gcsr_meta_empty_fields = GcsrRegister {
        mnemonic: Some(String::from("pc_reg")),
        width: Some(0),
        field: Vec::new(),
        ..GcsrRegister::default()
    }
    .encode_proto();

    let rtd = RegisterTranslatorData {
        nodes: vec![
            EncodedNode {
                mnemonic: String::from("vf_node"),
                registers: vec![
                    EncodedRegister {
                        name: String::from("RUN_STATUS"),
                        offset: 0x18,
                        register_data: gcsr_meta_inline,
                        width: 0,
                        register_data_index: -1,
                    },
                    EncodedRegister {
                        name: String::from("PC"),
                        offset: 0x20,
                        register_data: Vec::new(),
                        width: 4,
                        register_data_index: 0,
                    },
                    EncodedRegister {
                        name: String::from("SCRATCH_NEG"),
                        offset: 0x28,
                        register_data: Vec::new(),
                        width: -1,
                        register_data_index: -1,
                    },
                    EncodedRegister {
                        name: String::from("SCRATCH_OOB"),
                        offset: 0x30,
                        register_data: Vec::new(),
                        width: 8,
                        register_data_index: 99,
                    },
                ],
                memories: Vec::new(),
                tag: Vec::new(),
                base_offset: 0x0001_0000,
                layout_index: -1,
            },
            EncodedNode {
                mnemonic: String::from("pf_shared"),
                registers: Vec::new(),
                memories: Vec::new(),
                tag: Vec::new(),
                base_offset: 0xa842_0000,
                layout_index: 0,
            },
            EncodedNode {
                mnemonic: String::from("neg_layout"),
                registers: Vec::new(),
                memories: Vec::new(),
                tag: Vec::new(),
                base_offset: 0,
                layout_index: -1,
            },
            EncodedNode {
                mnemonic: String::from("oob_layout"),
                registers: Vec::new(),
                memories: Vec::new(),
                tag: Vec::new(),
                base_offset: 0,
                layout_index: 99,
            },
        ],
        register_data_table: vec![gcsr_meta_empty_fields],
        node_layout_table: vec![EncodedNode {
            mnemonic: String::new(),
            registers: vec![EncodedRegister {
                name: String::from("CORE_RESET"),
                offset: 0,
                register_data: Vec::new(),
                width: 8,
                register_data_index: -1,
            }],
            memories: Vec::new(),
            tag: Vec::new(),
            base_offset: 0,
            layout_index: -1,
        }],
    };

    let compress_br = |payload: &[u8]| -> LibTpuResult<Vec<u8>> {
        let mut out = Vec::new();
        let mut writer = brotli::CompressorWriter::new(&mut out, 4096, 4, 20);
        writer
            .write_all(payload)
            .map_err(|e| LibTpuError::BinaryFormatError {
                reason: format!("brotli compress failed: {e}"),
            })?;
        drop(writer);
        Ok(out)
    };

    let detailed = decode_encoded_gcsr_brotli_detailed(&compress_br(&rtd.encode_proto())?)?;
    assert_eq!(detailed.len(), 5);
    assert_eq!(
        detailed.first().map(|e| (e.bar_index, e.reset_value)),
        Some((0, 7))
    );
    assert_eq!(detailed.get(1).map(|e| e.width_bits), Some(32));
    assert_eq!(
        detailed.get(4).map(|e| (e.bar_index, e.access.as_str())),
        Some((2, "WO"))
    );

    assert!(decode_encoded_gcsr_brotli_detailed(b"bad-brotli").is_err());
    assert!(decode_encoded_gcsr_brotli_detailed(&compress_br(&[0xFF])?).is_err());
    let bad_gcsr_rtd = RegisterTranslatorData {
        nodes: vec![EncodedNode {
            mnemonic: String::from("n"),
            registers: vec![EncodedRegister {
                name: String::from("R"),
                offset: 0,
                register_data: vec![0xFF],
                width: 8,
                register_data_index: -1,
            }],
            memories: Vec::new(),
            tag: Vec::new(),
            base_offset: 0,
            layout_index: -1,
        }],
        register_data_table: Vec::new(),
        node_layout_table: Vec::new(),
    };
    assert!(
        decode_encoded_gcsr_brotli_detailed(&compress_br(&bad_gcsr_rtd.encode_proto())?).is_err()
    );

    // 3. ErrorSources & BarnaCore cost-model decoders
    let err_src = ErrorSources {
        general_error_sources: vec![GeneralErrorSource {
            status_offset: 0xa800_1000,
            location: String::from("tcs"),
            ..GeneralErrorSource::default()
        }],
        memory_ecc_error_sources: Vec::new(),
    };
    let dec_err = decode_brotli_error_sources(&compress_br(&err_src.encode_proto())?)?;
    assert_eq!(dec_err.general_error_sources.len(), 1);
    assert!(decode_brotli_error_sources(b"bad").is_err());

    let model_params = BarnaCoreModelParameters {
        core_frequency_ghz: Some(0.7),
        hbm_bandwidth_per_stack_gbps: Some(180.0),
        ..BarnaCoreModelParameters::default()
    };
    let decoded_model = decode_barna_core_model_parameters(&model_params.encode_proto())?;
    assert!((decoded_model.core_frequency_ghz.unwrap_or(0.0) - 0.7).abs() < 1e-5);
    assert!(decode_barna_core_model_parameters(&[0xFF]).is_err());

    let const_params = BarnaCoreConstantParameters {
        address_handler_config: vec![BarnaCoreAddressHandlerConfig {
            name: Some(1),
            cycles_base: Some(12),
            ..BarnaCoreAddressHandlerConfig::default()
        }],
        ..BarnaCoreConstantParameters::default()
    };
    let decoded_consts = decode_barna_core_constant_parameters(&const_params.encode_proto())?;
    assert_eq!(decoded_consts.address_handler_config.len(), 1);
    assert!(decode_barna_core_constant_parameters(&[0xFF]).is_err());

    // 4. Synthetic ELF64 with .symtab + .strtab + .rodata + .text + .bss for extract_elf64_static_csr_maps
    assert!(extract_elf64_static_csr_maps(b"invalid-elf").is_err());
    let synth_csr_elf = build_synthetic_static_csr_elf64();
    let synth_maps = extract_elf64_static_csr_maps(&synth_csr_elf)?;
    assert_eq!(synth_maps.get(&StaticCsrFamily::Jxc).map(Vec::len), Some(2));
    assert_eq!(synth_maps.get(&StaticCsrFamily::Vlc).map(Vec::len), Some(1));
    assert_eq!(synth_maps.get(&StaticCsrFamily::Pfc).map(Vec::len), Some(0));

    // 5. Real cached 469.2 MB libtpu.so (0.0.54) verification
    let real_so = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../.cache/wheels/0.0.54/libtpu.so");
    if real_so.exists() {
        let raw_elf = std::fs::read(&real_so).map_err(|e| LibTpuError::BinaryFormatError {
            reason: format!("read real libtpu.so failed: {e}"),
        })?;
        let static_maps = extract_elf64_static_csr_maps(&raw_elf)?;
        assert_eq!(
            static_maps.get(&StaticCsrFamily::Jxc).map(Vec::len),
            Some(3808)
        );
        assert_eq!(
            static_maps.get(&StaticCsrFamily::Pfc).map(Vec::len),
            Some(25388)
        );
        assert_eq!(
            static_maps.get(&StaticCsrFamily::Plc).map(Vec::len),
            Some(11619)
        );
        assert_eq!(
            static_maps.get(&StaticCsrFamily::Vlc).map(Vec::len),
            Some(7964)
        );
        assert_eq!(
            static_maps.get(&StaticCsrFamily::Vfc).map(Vec::len),
            Some(52644)
        );
        assert_eq!(
            static_maps.get(&StaticCsrFamily::Glc).map(Vec::len),
            Some(37094)
        );
        assert_eq!(
            static_maps.get(&StaticCsrFamily::Gfc).map(Vec::len),
            Some(56412)
        );

        let toc = extract_elf64_filewrapper_toc_entries(&raw_elf)?;
        let mut detailed_total = 0_usize;
        let mut err_sources_total = 0_usize;
        let mut model_params_count = 0_usize;
        for entry in &toc {
            if entry.name.ends_with("_pf_csrs.br") {
                detailed_total += decode_encoded_gcsr_brotli_detailed(&entry.data)?.len();
            } else if entry.name.ends_with("_error_collector_error_sources.br") {
                let es = decode_brotli_error_sources(&entry.data)?;
                err_sources_total +=
                    es.general_error_sources.len() + es.memory_ecc_error_sources.len();
            } else if entry.name.ends_with("_model_parameters.binarypb") {
                let mp = decode_barna_core_model_parameters(&entry.data)?;
                assert!(mp.core_frequency_ghz.unwrap_or(0.0) > 0.5);
                model_params_count += 1;
            }
        }
        assert_eq!(detailed_total, 2161);
        assert_eq!(err_sources_total, 17378);
        assert_eq!(model_params_count, 3);
    }

    Ok(())
}

/// Builds a synthetic ELF64 containing `.rodata`, `.text`, `.bss`, `.symtab`, and `.strtab`
/// with multi-range, single-range, and no-op `PerformanceCounterNameToString` shards.
#[allow(clippy::too_many_lines)]
fn build_synthetic_static_csr_elf64() -> Vec<u8> {
    let base_va = 0x20_0000_u64;
    let shstrtab = b"\0.shstrtab\0.rodata\0.text\0.bss\0.strtab\0.symtab\0";
    let mut buf = vec![0_u8; 64];
    let pad8 = |b: &mut Vec<u8>| {
        while b.len() % 8 != 0 {
            b.push(0);
        }
    };

    let shstr_off = buf.len();
    buf.extend_from_slice(shstrtab);
    pad8(&mut buf);

    // .rodata: GOT placeholder (8B), string pool, kRelStrOffsets, kCounterRanges
    let rodata_off = buf.len();
    let got_va = base_va + rodata_off as u64;
    buf.extend_from_slice(&0_u64.to_le_bytes());

    let pool_va = base_va + buf.len() as u64;
    buf.extend_from_slice(b"MGT_USER_PCIE_CLK_COUNTERTN_0_USER_RUN_STATUSVF_VLC_DOORBELL");
    pad8(&mut buf);

    let rel_multi_va = base_va + buf.len() as u64;
    // 3 valid strings: [0..25], [25..45], and 1 inverted [10..5] to exercise get(start..end) == None
    for u in [0_u16, 25_u16, 45_u16, 10_u16, 5_u16] {
        buf.extend_from_slice(&u.to_le_bytes());
    }
    pad8(&mut buf);

    let rel_single_va = base_va + buf.len() as u64;
    // [45..60] ("VF_VLC_DOORBELL") and inverted [8..2]
    for u in [45_u16, 60_u16, 8_u16, 2_u16] {
        buf.extend_from_slice(&u.to_le_bytes());
    }
    pad8(&mut buf);

    let ranges_va = base_va + buf.len() as u64;
    // 1 CounterRange (24B): base=0x402008, stride=8, str_base=0, cnt=3 (2 valid + 1 inverted), rel_idx=0
    buf.extend_from_slice(&0x0040_2008_u64.to_le_bytes());
    buf.extend_from_slice(&8_u32.to_le_bytes());
    buf.extend_from_slice(&0_u32.to_le_bytes());
    buf.extend_from_slice(&3_u16.to_le_bytes());
    buf.extend_from_slice(&0_u16.to_le_bytes());
    buf.extend_from_slice(&0_u32.to_le_bytes());
    let rodata_len = buf.len() - rodata_off;

    // .text: Fn 0 (multi-range 3jxc), Fn 1 (single-range 3vlc), Fn 2 (noop 3pfc)
    let to_i64 = |v: u64| i64::try_from(v).unwrap_or(0);
    let len_i64 = |v: usize| i64::try_from(v).unwrap_or(0);
    let text_off = buf.len();
    let fn0_va = base_va + buf.len() as u64;
    let mut fn0 = Vec::new();
    // lea rsi, [rip + disp32] -> got_va
    fn0.extend_from_slice(&[0x48, 0x8d, 0x35]);
    let disp_got0 = i32::try_from(to_i64(got_va) - (to_i64(fn0_va) + 7)).unwrap_or(0);
    fn0.extend_from_slice(&disp_got0.to_le_bytes());
    // First 4c 8d 05 WITHOUT 0xba to cover the false branch of `code.get(i + 7) == Some(&0xba)`
    fn0.extend_from_slice(&[0x4c, 0x8d, 0x05, 0, 0, 0, 0, 0x90]);
    // Second 4c 8d 05 WITH 0xba 1
    let r_ip = to_i64(fn0_va) + len_i64(fn0.len()) + 7;
    fn0.extend_from_slice(&[0x4c, 0x8d, 0x05]);
    let disp_r = i32::try_from(to_i64(ranges_va) - r_ip).unwrap_or(0);
    fn0.extend_from_slice(&disp_r.to_le_bytes());
    fn0.push(0xba);
    fn0.extend_from_slice(&1_u32.to_le_bytes());
    // movabs rdx, rel_multi_va - got_va
    fn0.extend_from_slice(&[0x48, 0xba]);
    fn0.extend_from_slice(&(to_i64(rel_multi_va) - to_i64(got_va)).to_le_bytes());
    // movabs rcx, pool_va - got_va
    fn0.extend_from_slice(&[0x48, 0xb9]);
    fn0.extend_from_slice(&(to_i64(pool_va) - to_i64(got_va)).to_le_bytes());
    fn0.extend_from_slice(&[0xc3; 12]);
    buf.extend_from_slice(&fn0);
    pad8(&mut buf);

    let fn1_va = base_va + buf.len() as u64;
    let mut fn1 = Vec::new();
    // leaq -0x10500(%rdi), %rax
    fn1.extend_from_slice(&[0x48, 0x8d, 0x87]);
    fn1.extend_from_slice(&(-0x10500_i32).to_le_bytes());
    // cmpq $0x09, %rax -> count = (8 / 8) + 1 = 2 (1 valid + 1 inverted)
    fn1.extend_from_slice(&[0x48, 0x3d]);
    fn1.extend_from_slice(&9_u32.to_le_bytes());
    // Second 48 3d to cover `single_count == 0` false branch
    fn1.extend_from_slice(&[0x48, 0x3d, 1, 0, 0, 0]);
    // lea rdx, [rip + disp32] -> rel_single_va
    let rel1_ip = to_i64(fn1_va) + len_i64(fn1.len()) + 7;
    fn1.extend_from_slice(&[0x48, 0x8d, 0x15]);
    let disp_rel1 = i32::try_from(to_i64(rel_single_va) - rel1_ip).unwrap_or(0);
    fn1.extend_from_slice(&disp_rel1.to_le_bytes());
    // lea rsi, [rip + disp32] -> got_va
    let got1_ip = to_i64(fn1_va) + len_i64(fn1.len()) + 7;
    fn1.extend_from_slice(&[0x48, 0x8d, 0x35]);
    let disp_got1 = i32::try_from(to_i64(got_va) - got1_ip).unwrap_or(0);
    fn1.extend_from_slice(&disp_got1.to_le_bytes());
    // movabs rax, pool_va - got_va
    fn1.extend_from_slice(&[0x48, 0xb8]);
    fn1.extend_from_slice(&(to_i64(pool_va) - to_i64(got_va)).to_le_bytes());
    fn1.extend_from_slice(&[0xc3; 12]);
    buf.extend_from_slice(&fn1);
    pad8(&mut buf);

    let fn2_va = base_va + buf.len() as u64;
    let fn2 = [0x90_u8; 16];
    buf.extend_from_slice(&fn2);
    let text_len = buf.len() - text_off;
    pad8(&mut buf);

    // .strtab
    let strtab_off = buf.len();
    let mut strtab = vec![0_u8];
    let push_str = |st: &mut Vec<u8>, s: &[u8]| -> u32 {
        let off = u32::try_from(st.len()).unwrap_or(0);
        st.extend_from_slice(s);
        st.push(0);
        off
    };
    let s_obj = push_str(&mut strtab, b"kSomeObject");
    let s_zero_va = push_str(&mut strtab, b"_ZN3jxc31PerformanceCounterNameToString9ENS_");
    let s_zero_sz = push_str(&mut strtab, b"_ZN3jxc31PerformanceCounterNameToString8ENS_");
    let s_unmapped = push_str(&mut strtab, b"_ZN3jxc31PerformanceCounterNameToString7ENS_");
    let s_other_fn = push_str(&mut strtab, b"helper_fn");
    let s_fn0 = push_str(&mut strtab, b"_ZN3jxc31PerformanceCounterNameToString0ENS_");
    let s_fn1 = push_str(&mut strtab, b"_ZN3vlc31PerformanceCounterNameToString1ENS_");
    let s_fn2 = push_str(&mut strtab, b"_ZN3pfc31PerformanceCounterNameToString2ENS_");
    buf.extend_from_slice(&strtab);
    let strtab_len = strtab.len();
    pad8(&mut buf);

    // .symtab (24B Elf64_Sym entries)
    let symtab_off = buf.len();
    let push_sym = |b: &mut Vec<u8>, name: u32, info: u8, shndx: u16, val: u64, sz: u64| {
        b.extend_from_slice(&name.to_le_bytes());
        b.push(info);
        b.push(0);
        b.extend_from_slice(&shndx.to_le_bytes());
        b.extend_from_slice(&val.to_le_bytes());
        b.extend_from_slice(&sz.to_le_bytes());
    };
    push_sym(&mut buf, 0, 0, 0, 0, 0);
    push_sym(&mut buf, s_obj, 0x11, 2, got_va, 8);
    push_sym(&mut buf, s_zero_va, 0x12, 3, 0, 16);
    push_sym(&mut buf, s_zero_sz, 0x12, 3, fn0_va, 0);
    push_sym(&mut buf, s_unmapped, 0x12, 3, 0x9999_0000, 16);
    push_sym(&mut buf, s_other_fn, 0x12, 3, fn2_va, 16);
    push_sym(&mut buf, s_fn0, 0x12, 3, fn0_va, fn0.len() as u64);
    push_sym(&mut buf, s_fn1, 0x12, 3, fn1_va, fn1.len() as u64);
    push_sym(&mut buf, s_fn2, 0x12, 3, fn2_va, fn2.len() as u64);
    push_sym(&mut buf, u32::MAX / 2, 0x12, 3, fn2_va, 16);
    let symtab_len = buf.len() - symtab_off;
    pad8(&mut buf);

    // Section headers: 0=NULL, 1=.shstrtab, 2=.rodata, 3=.text, 4=.bss (SHT_NOBITS), 5=.strtab, 6=.symtab
    let shoff = buf.len();
    let push_shdr = |b: &mut Vec<u8>,
                     name: u32,
                     ty: u32,
                     flags: u64,
                     addr: u64,
                     off: usize,
                     sz: usize,
                     link: u32,
                     entsize: u64| {
        b.extend_from_slice(&name.to_le_bytes());
        b.extend_from_slice(&ty.to_le_bytes());
        b.extend_from_slice(&flags.to_le_bytes());
        b.extend_from_slice(&addr.to_le_bytes());
        b.extend_from_slice(&(off as u64).to_le_bytes());
        b.extend_from_slice(&(sz as u64).to_le_bytes());
        b.extend_from_slice(&link.to_le_bytes());
        b.extend_from_slice(&0_u32.to_le_bytes());
        b.extend_from_slice(&8_u64.to_le_bytes());
        b.extend_from_slice(&entsize.to_le_bytes());
    };
    push_shdr(&mut buf, 0, 0, 0, 0, 0, 0, 0, 0);
    push_shdr(&mut buf, 1, 3, 0, 0, shstr_off, shstrtab.len(), 0, 0);
    push_shdr(
        &mut buf,
        11,
        1,
        2,
        base_va + rodata_off as u64,
        rodata_off,
        rodata_len,
        0,
        0,
    );
    push_shdr(
        &mut buf,
        19,
        1,
        6,
        base_va + text_off as u64,
        text_off,
        text_len,
        0,
        0,
    );
    push_shdr(&mut buf, 25, 8, 3, base_va + 0x80000, 0, 64, 0, 0);
    push_shdr(&mut buf, 30, 3, 0, 0, strtab_off, strtab_len, 0, 0);
    push_shdr(&mut buf, 38, 2, 0, 0, symtab_off, symtab_len, 5, 24);

    // ELF64 header
    let mut eh = [0_u8; 64];
    eh[0..4].copy_from_slice(b"\x7fELF");
    eh[4] = 2;
    eh[5] = 1;
    eh[6] = 1;
    eh[16..18].copy_from_slice(&3_u16.to_le_bytes());
    eh[18..20].copy_from_slice(&62_u16.to_le_bytes());
    eh[20..24].copy_from_slice(&1_u32.to_le_bytes());
    eh[40..48].copy_from_slice(&(shoff as u64).to_le_bytes());
    eh[52..54].copy_from_slice(&64_u16.to_le_bytes());
    eh[58..60].copy_from_slice(&64_u16.to_le_bytes());
    eh[60..62].copy_from_slice(&7_u16.to_le_bytes());
    eh[62..64].copy_from_slice(&1_u16.to_le_bytes());
    if let Some(hdr) = buf.get_mut(0..64) {
        hdr.copy_from_slice(&eh);
    }
    buf
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_decompile_all_738_file_descriptors_and_editions_edge_cases() -> LibTpuResult<()> {
    let embedded =
        prost_types::FileDescriptorSet::decode(crate::proto::embedded_file_descriptor_set_bytes())
            .map_err(|e| LibTpuError::BinaryFormatError {
                reason: e.to_string(),
            })?;
    let expected_proto_count = crate::parse_golden_proto_descriptors(include_str!(
        "../../../../docs/reverse_engineering/golden_proto_descriptors.json"
    ))?
    .proto_files_count;
    let sorted = topological_sort_file_descriptors(&embedded.file)?;
    assert_eq!(sorted.len(), expected_proto_count);
    for fd in &sorted {
        let text = decompile_file_descriptor_to_proto(fd);
        assert!(text.starts_with("syntax = "));
    }

    // Cover editions syntax check, escaped string/bytes/blank defaults, double enum collision,
    // single-tag extension range, streaming service, and implicit descriptor.proto import.
    assert_eq!(sanitize_proto_qualified_name(".xla.6acc"), "xla.c_6acc");
    let pure_editions = FileDescriptorProto {
        name: Some(String::from("pure_ed.proto")),
        syntax: Some(String::from("editions")),
        enum_type: vec![prost_types::EnumDescriptorProto {
            name: Some(String::from("OpenEnum")),
            value: vec![prost_types::EnumValueDescriptorProto {
                name: Some(String::from("ZERO")),
                number: Some(0),
                options: None,
            }],
            options: None,
            reserved_range: Vec::new(),
            reserved_name: Vec::new(),
        }],
        message_type: vec![
            prost_types::DescriptorProto {
                name: None,
                nested_type: vec![prost_types::DescriptorProto {
                    name: None,
                    ..prost_types::DescriptorProto::default()
                }],
                ..prost_types::DescriptorProto::default()
            },
            prost_types::DescriptorProto {
                name: Some(String::from("MapCollisionMsg")),
                nested_type: vec![prost_types::DescriptorProto {
                    name: Some(String::from("ItemsEntry")),
                    field: vec![
                        prost_types::FieldDescriptorProto {
                            name: Some(String::from("key")),
                            number: Some(1),
                            r#type: Some(9),
                            ..prost_types::FieldDescriptorProto::default()
                        },
                        prost_types::FieldDescriptorProto {
                            name: Some(String::from("value")),
                            number: Some(2),
                            r#type: Some(9),
                            ..prost_types::FieldDescriptorProto::default()
                        },
                    ],
                    options: Some(prost_types::MessageOptions {
                        map_entry: Some(true),
                        ..prost_types::MessageOptions::default()
                    }),
                    ..prost_types::DescriptorProto::default()
                }],
                field: vec![prost_types::FieldDescriptorProto {
                    name: Some(String::from("other_entry")),
                    number: Some(1),
                    r#type: Some(11),
                    type_name: Some(String::from("other.ItemsEntry")),
                    ..prost_types::FieldDescriptorProto::default()
                }],
                ..prost_types::DescriptorProto::default()
            },
        ],
        ..FileDescriptorProto::default()
    };
    assert!(decompile_file_descriptor_to_proto(&pure_editions).contains("syntax = \"proto3\";"));

    for p2_msg in [
        prost_types::DescriptorProto {
            name: Some(String::from("M1")),
            enum_type: vec![prost_types::EnumDescriptorProto {
                name: Some(String::from("E")),
                value: vec![prost_types::EnumValueDescriptorProto {
                    name: Some(String::from("ONE")),
                    number: Some(1),
                    options: None,
                }],
                ..prost_types::EnumDescriptorProto::default()
            }],
            ..prost_types::DescriptorProto::default()
        },
        prost_types::DescriptorProto {
            name: Some(String::from("M2")),
            extension: vec![prost_types::FieldDescriptorProto {
                name: Some(String::from("nested_opt")),
                extendee: Some(String::from(".google.protobuf.FieldOptions")),
                number: Some(50002),
                r#type: Some(5),
                ..prost_types::FieldDescriptorProto::default()
            }],
            ..prost_types::DescriptorProto::default()
        },
        prost_types::DescriptorProto {
            name: Some(String::from("M3")),
            field: vec![prost_types::FieldDescriptorProto {
                name: Some(String::from("f_def")),
                number: Some(1),
                label: Some(1),
                r#type: Some(5),
                default_value: Some(String::from("7")),
                ..prost_types::FieldDescriptorProto::default()
            }],
            ..prost_types::DescriptorProto::default()
        },
        prost_types::DescriptorProto {
            name: Some(String::from("M4")),
            extension_range: vec![prost_types::descriptor_proto::ExtensionRange {
                start: Some(10),
                end: Some(20),
                options: None,
            }],
            ..prost_types::DescriptorProto::default()
        },
    ] {
        let m_fd = FileDescriptorProto {
            name: Some(String::from("m_p2.proto")),
            syntax: Some(String::from("editions")),
            message_type: vec![p2_msg],
            ..FileDescriptorProto::default()
        };
        assert!(decompile_file_descriptor_to_proto(&m_fd).contains("syntax = \"proto2\";"));
    }

    let explicit_desc_dep = FileDescriptorProto {
        name: Some(String::from("has_desc.proto")),
        syntax: Some(String::from("proto2")),
        dependency: vec![
            String::from("google/protobuf/descriptor.proto"),
            String::from("net/proto2/proto/descriptor.proto"),
        ],
        extension: vec![prost_types::FieldDescriptorProto {
            name: Some(String::from("no_target")),
            extendee: None,
            number: Some(50003),
            r#type: Some(5),
            ..prost_types::FieldDescriptorProto::default()
        }],
        ..FileDescriptorProto::default()
    };
    assert!(
        decompile_file_descriptor_to_proto(&explicit_desc_dep)
            .contains("import \"google/protobuf/descriptor.proto\";")
    );

    let ed_proto2_enum = FileDescriptorProto {
        name: Some(String::from("ed_closed_enum.proto")),
        syntax: Some(String::from("editions")),
        enum_type: vec![prost_types::EnumDescriptorProto {
            name: Some(String::from("ClosedEnum")),
            value: vec![prost_types::EnumValueDescriptorProto {
                name: Some(String::from("ONE")),
                number: Some(1),
                options: None,
            }],
            options: None,
            reserved_range: Vec::new(),
            reserved_name: Vec::new(),
        }],
        ..FileDescriptorProto::default()
    };
    assert!(decompile_file_descriptor_to_proto(&ed_proto2_enum).contains("syntax = \"proto2\";"));

    let rich_fd = FileDescriptorProto {
        name: Some(String::from("rich.proto")),
        package: Some(String::from("pkg")),
        syntax: Some(String::from("editions")),
        dependency: vec![String::from("dep_a.proto"), String::from("dep_b.proto")],
        public_dependency: vec![0],
        message_type: vec![prost_types::DescriptorProto {
            name: Some(String::from("RichMsg")),
            extension_range: vec![
                prost_types::descriptor_proto::ExtensionRange {
                    start: Some(5),
                    end: Some(6),
                    options: None,
                },
                prost_types::descriptor_proto::ExtensionRange {
                    start: Some(10),
                    end: Some(20),
                    options: None,
                },
            ],
            reserved_range: vec![prost_types::descriptor_proto::ReservedRange {
                start: Some(50),
                end: Some(55),
            }],
            reserved_name: vec![String::from("old_field")],
            enum_type: vec![prost_types::EnumDescriptorProto {
                name: Some(String::from("Kind")),
                value: vec![
                    prost_types::EnumValueDescriptorProto {
                        name: Some(String::from("dup")),
                        number: Some(0),
                        options: None,
                    },
                    prost_types::EnumValueDescriptorProto {
                        name: Some(String::from("dup")),
                        number: Some(0),
                        options: None,
                    },
                    prost_types::EnumValueDescriptorProto {
                        name: Some(String::from("blank_def")),
                        number: Some(1),
                        options: None,
                    },
                ],
                options: None,
                reserved_range: Vec::new(),
                reserved_name: Vec::new(),
            }],
            field: vec![
                prost_types::FieldDescriptorProto {
                    name: Some(String::from("dup")),
                    number: Some(1),
                    label: Some(1),
                    r#type: Some(9),
                    default_value: Some(String::from("a\\b\"c\nd\re\tf")),
                    ..prost_types::FieldDescriptorProto::default()
                },
                prost_types::FieldDescriptorProto {
                    name: Some(String::from("DUP")),
                    number: Some(2),
                    label: Some(1),
                    r#type: Some(12),
                    default_value: Some(String::from("raw")),
                    ..prost_types::FieldDescriptorProto::default()
                },
                prost_types::FieldDescriptorProto {
                    name: Some(String::from("blank_def")),
                    number: Some(3),
                    label: Some(1),
                    r#type: Some(9),
                    default_value: Some(String::from("   ")),
                    ..prost_types::FieldDescriptorProto::default()
                },
                prost_types::FieldDescriptorProto {
                    name: Some(String::from("enum_def")),
                    number: Some(4),
                    label: Some(1),
                    r#type: Some(14),
                    type_name: Some(String::from(".pkg.RichMsg.Kind")),
                    default_value: Some(String::from("dup")),
                    ..prost_types::FieldDescriptorProto::default()
                },
            ],
            ..prost_types::DescriptorProto::default()
        }],
        extension: vec![prost_types::FieldDescriptorProto {
            name: Some(String::from("my_msg_opt")),
            extendee: Some(String::from(".google.protobuf.MessageOptions")),
            number: Some(50001),
            label: Some(3),
            r#type: Some(5),
            options: Some(prost_types::FieldOptions {
                packed: Some(true),
                ..prost_types::FieldOptions::default()
            }),
            ..prost_types::FieldDescriptorProto::default()
        }],
        service: vec![prost_types::ServiceDescriptorProto {
            name: Some(String::from("StreamSvc")),
            method: vec![prost_types::MethodDescriptorProto {
                name: Some(String::from("BiStream")),
                input_type: Some(String::from(".pkg.RichMsg")),
                output_type: Some(String::from(".pkg.RichMsg")),
                client_streaming: Some(true),
                server_streaming: Some(true),
                options: None,
            }],
            options: None,
        }],
        ..FileDescriptorProto::default()
    };
    let rich_text = decompile_file_descriptor_to_proto(&rich_fd);
    assert!(rich_text.contains("import public \"dep_a.proto\";"));
    assert!(rich_text.contains("import \"google/protobuf/descriptor.proto\";"));
    assert!(rich_text.contains("option allow_alias = true;"));
    assert!(rich_text.contains("Kind_dup = 0;"));
    assert!(rich_text.contains("extensions 5;"));
    assert!(rich_text.contains("extensions 10 to 19;"));
    assert!(rich_text.contains("rpc BiStream(stream .pkg.RichMsg) returns (stream .pkg.RichMsg);"));
    Ok(())
}
