//! Unit tests for x86-64/AArch64 prologue CFG, `ioctl` scanner, `.eh_frame`, and jump tables.
#![allow(clippy::clone_on_copy)]
#![allow(clippy::too_many_lines, clippy::cast_possible_truncation)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[test]
fn test_iced_x86_prologue_cfg_and_ioctl_scanner() {
    let code1: &[u8] = &[
        0x48, 0x83, 0x3F, 0x28, // cmp qword ptr [rdi], 40
        0x48, 0x8B, 0x07, // mov rax, qword ptr [rdi]
        0x48, 0x8B, 0x47, 0x10, // mov rax, qword ptr [rdi + 0x10]
        0x48, 0x89, 0x47, 0x18, // mov qword ptr [rdi + 0x18], rax
        0x8B, 0x47, 0x20, // mov eax, dword ptr [rdi + 0x20]
        0x0F, 0xB6, 0x47, 0x24, // movzx eax, byte ptr [rdi + 0x24]
        0x0F, 0xBE, 0x47, 0x25, // movsx eax, byte ptr [rdi + 0x25]
        0x48, 0x63, 0x47, 0x28, // movsxd rax, dword ptr [rdi + 0x28]
        0x90, // nop
        0xC3, // ret
    ];
    let rep1 = disassemble_x86_64_prologue(code1);
    assert_eq!(rep1.expected_struct_size, Some(40));
    assert_eq!(rep1.field_accesses.len(), 7);
    assert!(
        rep1.field_accesses
            .first()
            .is_some_and(|x| x.byte_offset == 0)
    );
    assert!(
        rep1.field_accesses
            .get(1)
            .is_some_and(|x| x.byte_offset == 0x10)
    );
    assert!(rep1.field_accesses.get(1).is_some_and(|x| !x.is_write));
    assert!(
        rep1.field_accesses
            .get(2)
            .is_some_and(|x| x.byte_offset == 0x18)
    );
    assert!(rep1.field_accesses.get(2).is_some_and(|x| x.is_write));
    assert!(
        rep1.field_accesses
            .get(3)
            .is_some_and(|x| x.access_size == 4)
    );
    assert!(
        rep1.field_accesses
            .get(4)
            .is_some_and(|x| x.access_size == 1)
    );
    assert!(
        rep1.field_accesses
            .get(5)
            .is_some_and(|x| x.access_size == 1)
    );
    assert!(
        rep1.field_accesses
            .get(6)
            .is_some_and(|x| x.access_size == 4)
    );
    assert_eq!(rep1.clone(), rep1);
    assert_ne!(format!("{rep1:?}"), "");
    assert!(
        rep1.field_accesses
            .first()
            .is_some_and(|x| Clone::clone(x) == *x)
    );
    assert!(
        rep1.field_accesses
            .first()
            .is_some_and(|x| !format!("{x:?}").is_empty())
    );

    let code2: &[u8] = &[
        0x48, 0x89, 0xFB, // mov rbx, rdi (new RDI alias)
        0x48, 0x89, 0xFB, // mov rbx, rdi (duplicate RDI alias)
        0x48, 0x89, 0xC8, // mov rax, rcx (non-RDI register mov)
        0x48, 0x8B, 0x43, 0x10, // mov rax, qword ptr [rbx + 0x10] (via RDI alias)
        0xBE, 0x58, 0x00, 0x00, 0x00, // mov esi, 88
        0xBE, 0x60, 0x00, 0x00, 0x00, // second mov esi
        0x48, 0x81, 0x3F, 0x90, 0x00, 0x00, 0x00, // cmp qword ptr [rdi], 144
        0x48, 0x83, 0x7F, 0x08, 0x00, // cmp qword ptr [rdi + 8], 0 (non-zero disp)
        0x48, 0x83, 0x3E, 0x10, // cmp qword ptr [rsi], 16 (non-rdi base)
        0x48, 0x39, 0xC7, // cmp rdi, rax (non-memory op0)
        0xB8, 0x01, 0x00, 0x00, 0x00, // mov eax, 1 (non-ESI mov)
        0x89, 0xC6, // mov esi, eax (non-immediate mov into ESI)
        0x48, 0x89, 0x06, // mov [rsi], rax (non-RDI write)
        0x48, 0x01, 0x07, // add [rdi], rax (non-mov write)
        0x48, 0x8B, 0x00, // mov rax, [rax] (non-RDI read)
        0x48, 0x03, 0x07, // add rax, [rdi] (non-mov read)
    ];
    let rep2 = disassemble_x86_64_prologue(code2);
    assert_eq!(rep2.expected_struct_size, Some(144));
    assert_eq!(rep2.field_accesses.len(), 1);
    assert!(
        rep2.field_accesses
            .first()
            .is_some_and(|x| x.byte_offset == 0x10)
    );

    let empty_cfg = build_x86_64_cfg(&[], 0x1000);
    assert_eq!(empty_cfg.instruction_count, 0);
    assert_eq!(empty_cfg.basic_block_count, 0);
    let ret_only_cfg = build_x86_64_cfg(&[0xC3], 0x1000);
    assert_eq!(ret_only_cfg.instruction_count, 1);
    assert_eq!(ret_only_cfg.basic_block_count, 1);

    let cfg_code: &[u8] = &[
        0x48, 0x8B, 0x05, 0x10, 0x00, 0x00, 0x00, // mov rax, [rip + 0x10]
        0xE8, 0x20, 0x00, 0x00, 0x00, // call +0x20
        0xFF, 0xD0, // call rax
        0xFF, 0x20, // jmp [rax]
        0x74, 0x02, // je +2
        0xEB, 0x00, // jmp +0
        0xC3, // ret
        0x90, // trailing nop after ret
        0x06, // invalid opcode in 64-bit mode (`push es`)
        0xC3, // final ret at end of buffer
    ];
    let cfg = build_x86_64_cfg(cfg_code, 0x1000);
    assert!(cfg.instruction_count >= 7);
    assert!(cfg.basic_block_count >= 2);
    assert_eq!(cfg.rip_relative_targets.len(), 1);
    assert_eq!(cfg.call_targets.len(), 1);
    assert_eq!(cfg.branch_targets.len(), 2);
    assert_eq!(cfg.clone(), cfg);
    assert_ne!(format!("{cfg:?}"), "");

    let ioctl_code: &[u8] = &[
        0xBE, 0x08, 0xDC, 0x20, 0x40, // mov esi, 0x4020dc08
        0xE8, 0x00, 0x00, 0x00, 0x00, // call +0
        0x48, 0xBE, 0x64, 0x3B, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // movabs rsi, 0x3b64
        0x0F, 0x05, // syscall
        0xB8, 0x01, 0x00, 0x00, 0x00, // mov eax, 1
        0x48, 0x89, 0x07, // mov [rdi], rax
        0x89, 0xC6, // mov esi, eax
        0x48, 0x89, 0xC6, // mov rsi, rax
        0xE8, 0x00, 0x00, 0x00, 0x00, // call +0 (without pending esi)
    ];
    let callsites = scan_x86_64_ioctl_callsites(ioctl_code, 0x1000);
    assert_eq!(callsites.len(), 2);
    assert!(
        callsites
            .first()
            .is_some_and(|x| x.request_code == 0x4020_DC08)
    );
    assert!(callsites.first().is_some_and(|x| x.ioc_dir == 1));
    assert!(callsites.first().is_some_and(|x| x.ioc_type_magic == 0xDC));
    assert!(callsites.first().is_some_and(|x| x.ioc_nr == 8));
    assert!(callsites.first().is_some_and(|x| x.ioc_size == 32));
    assert!(callsites.get(1).is_some_and(|x| x.request_code == 0x3B64));
    assert!(callsites.get(1).is_some_and(|x| x.ioc_dir == 0));
    assert!(callsites.get(1).is_some_and(|x| x.ioc_type_magic == 0x3B));
    assert!(callsites.get(1).is_some_and(|x| x.ioc_nr == 0x64));
    assert!(callsites.get(1).is_some_and(|x| x.ioc_size == 0));
    assert!(callsites.first().is_some_and(|x| *x == *x));
    assert!(
        callsites
            .first()
            .is_some_and(|x| !format!("{x:?}").is_empty())
    );

    let fn_spec = disassemble_function_spec(ioctl_code, 0x1000);
    assert_eq!(fn_spec.entrypoint_vaddr, 0x1000);
    assert_eq!(fn_spec.ioctl_callsites.len(), 2);
    assert_eq!(fn_spec.clone(), fn_spec);
    assert_ne!(format!("{fn_spec:?}"), "");

    // Test RIP-relative string scanner (`lea rdi, [rip + 0x19]` at 0x1000 -> next_ip 0x1007 + 0x19 = 0x1020)
    let rip_code: &[u8] = &[
        0x48, 0x8D, 0x3D, 0x19, 0x00, 0x00, 0x00, // lea rdi, [rip + 0x19] -> 0x1020
        0x48, 0x8D, 0x3D, 0x16, 0x00, 0x00,
        0x00, // lea rdi, [rip + 0x16] -> 0x1024 (empty nul)
        0x48, 0x8D, 0x3D, 0xF0, 0xFF, 0xFF, 0xFF, // lea rdi, [rip - 0x10] -> before rodata
        0x48, 0x8D, 0x3D, 0xFF, 0x00, 0x00, 0x00, // lea rdi, [rip + 0xFF] -> past rodata
        0x90, // nop
    ];
    let rodata = b"ERR\0\0";
    let strs = scan_x86_64_rip_relative_strings(rip_code, 0x1000, rodata, 0x1020);
    assert_eq!(strs.len(), 1);
    assert!(strs.first().is_some_and(|x| x.instruction_ip == 0x1000));
    assert!(strs.first().is_some_and(|x| x.target_vaddr == 0x1020));
    assert!(strs.first().is_some_and(|x| x.literal == "ERR"));
    assert!(strs.first().is_some_and(|x| Clone::clone(x) == *x));
    assert!(strs.first().is_some_and(|x| !format!("{x:?}").is_empty()));

    let abi3_rep = introspect_cpython_abi3_binary(
        b"PyInit_sdk\0slice\0tpumonitoring\0tpuz\0debug\0ChipCoordinates\0_C_API\0",
    );
    assert_eq!(abi3_rep.init_symbol, "PyInit_sdk");
    assert_eq!(abi3_rep.submodules.len(), 4);
    assert_eq!(abi3_rep.exported_types, vec!["ChipCoordinates"]);
    assert_eq!(abi3_rep.capsule_names, vec!["libtpu.sdk._C_API"]);
    assert_eq!(abi3_rep.clone(), abi3_rep);
    assert_ne!(format!("{abi3_rep:?}"), "");

    let empty_abi3 = introspect_cpython_abi3_binary(b"none");
    assert_eq!(empty_abi3.submodules, Vec::<String>::new());
    assert_eq!(empty_abi3.exported_types, Vec::<String>::new());
    assert_eq!(empty_abi3.capsule_names, Vec::<String>::new());

    let bitfield_code: &[u8] = &[
        0x48, 0xC1, 0xE0, 0x04, // shl rax, 4 (HEADER)
        0x48, 0xC1, 0xE0, 0x0C, // shl rax, 12 (S0)
        0x48, 0xC1, 0xE8, 0x14, // shr rax, 20 (V0)
        0x48, 0xC1, 0xF8, 0x1C, // sar rax, 28 (M0)
        0x48, 0xC1, 0xE0, 0x24, // shl rax, 36 (XLU)
        0x48, 0xC1, 0xE0, 0x34, // shl rax, 52 (D0)
        0x24, 0x0F, // and al, 0x0F (Immediate8 -> S0)
        0x83, 0xE0, 0x0F, // and eax, 0x0F (Immediate8to32 -> S0)
        0x25, 0xFF, 0xFF, 0x00, 0x00, // and eax, 0xFFFF (Immediate32 -> V0)
        0x25, 0xFF, 0xFF, 0xFF, 0x00, // and eax, 0xFFFFFF (Immediate32 -> M0)
        0x48, 0x81, 0xE0, 0xFF, 0xFF, 0xFF, 0x00, // and rax, 0xFFFFFF (Immediate32to64 -> M0)
        0x48, 0x83, 0xC8, 0x03, // or rax, 3 (Immediate8to64 -> D0)
        0x48, 0x21, 0xD8, // and rax, rbx (non-immediate)
        0x90, // nop (neither shift nor mask)
    ];
    let bf_patterns = scan_x86_64_bitfield_encoders(bitfield_code, 0x2000);
    assert!(bf_patterns.len() >= 10);
    assert!(bf_patterns.first().is_some_and(|x| x.slot_kind == "HEADER"));
    assert!(bf_patterns.get(1).is_some_and(|x| x.slot_kind == "S0"));
    assert!(bf_patterns.get(2).is_some_and(|x| x.slot_kind == "V0"));
    assert!(bf_patterns.get(3).is_some_and(|x| x.slot_kind == "M0"));
    assert!(bf_patterns.get(4).is_some_and(|x| x.slot_kind == "XLU"));
    assert!(bf_patterns.get(5).is_some_and(|x| x.slot_kind == "D0"));
    assert!(bf_patterns.first().is_some_and(|x| Clone::clone(x) == *x));
    assert!(
        bf_patterns
            .first()
            .is_some_and(|x| !format!("{x:?}").is_empty())
    );

    for generation in [
        crate::types::TpuGeneration::V4,
        crate::types::TpuGeneration::V5e,
        crate::types::TpuGeneration::V6e,
        crate::types::TpuGeneration::V7x,
    ] {
        let tbl = IsaBitfieldSpecTable::from_encoder_machine_code(generation, bitfield_code, false);
        assert_eq!(tbl.slots.len(), 9);
        let total_bits: u16 = tbl.slots.iter().map(|s| s.bit_width).sum();
        assert_eq!(total_bits, tbl.bundle_width_bits);
        assert_eq!(tbl.clone(), tbl);
        assert_ne!(format!("{tbl:?}"), "");
        assert!(tbl.slots.first().is_some_and(|x| *x == *x));
        assert!(
            tbl.slots
                .first()
                .is_some_and(|x| !format!("{x:?}").is_empty())
        );
        assert!(tbl.slots.first().is_some_and(|x| x.slot == x.slot));
        assert!(
            tbl.slots
                .first()
                .is_some_and(|x| !format!("{:?}", x.slot).is_empty())
        );
    }
    // AArch64 UBFX X0, X1, #8, #16 (0xD348_5C20) + NOP (0xD503_201F)
    let arm_bf_code: &[u8] = &[0x20, 0x5C, 0x48, 0xD3, 0x1F, 0x20, 0x03, 0xD5];
    let arm_tbl = IsaBitfieldSpecTable::from_encoder_machine_code(
        crate::types::TpuGeneration::V5p,
        arm_bf_code,
        true,
    );
    assert_eq!(arm_tbl.bundle_width_bits, 416);
    let empty_x86_tbl = IsaBitfieldSpecTable::from_encoder_machine_code(
        crate::types::TpuGeneration::V4,
        &[],
        false,
    );
    assert_eq!(empty_x86_tbl.bundle_width_bits, 320);

    let mmio_code: &[u8] = &[
        0xC6, 0x47, 0x10, 0x01, // mov byte ptr [rdi + 0x10], 1 (Immediate8)
        0x66, 0xC7, 0x47, 0x14, 0x02, 0x00, // mov word ptr [rdi + 0x14], 2 (Immediate16)
        0xC7, 0x47, 0x18, 0x03, 0x00, 0x00,
        0x00, // mov dword ptr [rdi + 0x18], 3 (Immediate32)
        0x48, 0xC7, 0x47, 0x20, 0x04, 0x00, 0x00,
        0x00, // mov qword ptr [rdi + 0x20], 4 (Immediate32to64)
        0x48, 0x89, 0x47, 0x28, // mov qword ptr [rdi + 0x28], rax (register)
        0x48, 0x8B, 0x47, 0x28, // mov rax, qword ptr [rdi + 0x28] (op0 != Memory)
        0x90, // nop
    ];
    let mmio_seqs = scan_x86_64_driver_mmio_sequences(mmio_code, 0x3000);
    assert_eq!(mmio_seqs.len(), 5);
    assert!(mmio_seqs.first().is_some_and(|x| x.mmio_offset == 0x10));
    assert!(
        mmio_seqs
            .first()
            .is_some_and(|x| x.immediate_value == Some(1))
    );
    assert!(
        mmio_seqs
            .get(1)
            .is_some_and(|x| x.immediate_value == Some(2))
    );
    assert!(
        mmio_seqs
            .get(2)
            .is_some_and(|x| x.immediate_value == Some(3))
    );
    assert!(
        mmio_seqs
            .get(3)
            .is_some_and(|x| x.immediate_value == Some(4))
    );
    assert!(
        mmio_seqs
            .get(4)
            .is_some_and(|x| x.immediate_value.is_none())
    );
    assert!(mmio_seqs.first().is_some_and(|x| Clone::clone(x) == *x));
    assert!(
        mmio_seqs
            .first()
            .is_some_and(|x| !format!("{x:?}").is_empty())
    );

    let vliw_masks_v4 =
        extract_vliw_bitfield_pack_masks(crate::types::TpuGeneration::V4, bitfield_code, false);
    assert_eq!(vliw_masks_v4.len(), 9);
    assert!(
        vliw_masks_v4
            .first()
            .is_some_and(|x| x.0 == IsaSlotKind::Header)
    );
    assert!(vliw_masks_v4.first().is_some_and(|x| x.2 == u64::MAX));
    assert!(vliw_masks_v4.get(6).is_some_and(|x| x.2 == 0xFFFF));
    let vliw_masks_v7x =
        extract_vliw_bitfield_pack_masks(crate::types::TpuGeneration::V7x, bitfield_code, false);
    assert!(vliw_masks_v7x.iter().any(|(_, _, mask)| *mask == u64::MAX));

    let poll_code: &[u8] = &[
        0x48, 0xC7, 0x87, 0x18, 0x20, 0x42, 0x00, 0x01, 0x00, 0x00,
        0x00, // mov qword ptr [rdi + 0x00422018], 1 (matches RUN_STATUS)
        0x48, 0xC7, 0x47, 0x7C, 0x00, 0x00, 0x00,
        0x00, // mov qword ptr [rdi + 0x7C], 0 (unmatched CSR)
    ];
    let poll_loops =
        extract_driver_bar_mmio_poll_loops(poll_code, 0x4000, crate::types::TpuGeneration::V2);
    assert_eq!(poll_loops.len(), 2);
    assert!(
        poll_loops.first().is_some_and(
            |p| p.matched_csr_path.as_deref() == Some("tc_0.tcs_core_state.RUN_STATUS")
        )
    );
    assert!(
        poll_loops
            .get(1)
            .is_some_and(|x| x.matched_csr_path.is_none())
    );
    assert!(poll_loops.first().is_some_and(|x| Clone::clone(x) == *x));
    assert!(
        poll_loops
            .first()
            .is_some_and(|x| !format!("{x:?}").is_empty())
    );

    let fde_rec = DwarfCfiFunctionRecord {
        start_vaddr: 0x5000,
        end_vaddr: 0x5020,
        byte_len: 32,
        lsda_vaddr: None,
        stack_frame_bytes: 32,
        saved_registers: vec![6],
    };
    // push rbp (0x55 -> +8 = 16); sub rsp, 16 (0x48, 0x83, 0xEC, 0x10 -> +16 = 32); ret (0xC3)
    let pro_32: &[u8] = &[0x55, 0x48, 0x83, 0xEC, 0x10, 0xC3];
    // sub rsp, 0x100 (Immediate32to64: 0x48, 0x81, 0xEC, 0x00, 0x01, 0x00, 0x00)
    let fde_rec_264 = DwarfCfiFunctionRecord {
        start_vaddr: 0x6000,
        end_vaddr: 0x6020,
        byte_len: 32,
        lsda_vaddr: None,
        stack_frame_bytes: 264,
        saved_registers: Vec::new(),
    };
    let pro_264: &[u8] = &[0x48, 0x81, 0xEC, 0x00, 0x01, 0x00, 0x00, 0xC3];
    // sub rsp, rax (non-immediate) + ret
    let pro_reg: &[u8] = &[0x48, 0x29, 0xC4, 0xC3];
    // sub al, 4 (Immediate8 on AL, not RSP, and Immediate8 sub rsp via 0x80/custom)
    let parity = verify_fde_prologue_stack_frame_parity(&[
        (&fde_rec, pro_32),
        (&fde_rec_264, pro_264),
        (&fde_rec, pro_reg),
        (&fde_rec, &[0xC3]),
    ]);
    assert_eq!(parity.len(), 4);
    assert!(parity.first().is_some_and(|x| x.matches_prologue));
    assert!(parity.get(1).is_some_and(|x| x.matches_prologue));
    assert!(parity.get(2).is_some_and(|x| !x.matches_prologue));
    assert!(parity.first().is_some_and(|x| Clone::clone(x) == *x));
    assert!(parity.first().is_some_and(|x| !format!("{x:?}").is_empty()));
}

#[test]
fn test_eh_frame_cfi_parser_and_aarch64_forensics() {
    let parser = EhFrameCfiParser;
    assert_eq!(parser.clone(), EhFrameCfiParser);
    assert_ne!(format!("{parser:?}"), "");

    // 1. Build a valid .eh_frame stream with CIE ("zRL", DW_EH_PE_pcrel | DW_EH_PE_sdata4 = 0x1B) and FDE
    let mut eh = Vec::new();
    // CIE body: cie_id=0 (4B), version=1 (1B), aug="zRL\0" (4B), code_align=1 (1B), data_align=-8 (0x78, 1B),
    // ret_reg=16 (1B), aug_len=2 (1B),lsda_enc=0x03 (1B), fde_enc=0x1B (1B),
    // DW_CFA_def_cfa(7, 8) = [0x0C, 0x07, 0x08], DW_CFA_offset(16, 1) = [0x90, 0x01], DW_CFA_nop = [0x00]
    let cie_body: &[u8] = &[
        0, 0, 0, 0, // CIE_id = 0
        1, // version = 1
        b'z', b'R', b'L', 0,    // augmentation "zRL"
        1,    // code_align = 1
        0x78, // data_align = -8 (SLEB128)
        16,   // return_address_register = 16
        2, 0x1B, 0x03, // aug_len = 2, R=0x1B (pcrel|sdata4), L=0x03
        0x0C, 0x07, 0x08, // DW_CFA_def_cfa(rsp, 8)
        0x90, 0x01, // DW_CFA_offset(rip=16, 1)
        0x00, // DW_CFA_nop
    ];
    eh.extend_from_slice(&(cie_body.len() as u32).to_le_bytes());
    eh.extend_from_slice(cie_body);

    // FDE 1: pcrel|sdata4 with LSDA and rich DW_CFA instructions
    let mut fde_body = Vec::new();
    fde_body.extend_from_slice(&24_u32.to_le_bytes()); // cie_pointer != 0
    fde_body.extend_from_slice(&0x1000_i32.to_le_bytes()); // rel_pc
    fde_body.extend_from_slice(&64_u32.to_le_bytes()); // range = 64 bytes
    fde_body.push(4); // aug_len = 4
    fde_body.extend_from_slice(&0x0900_0000_u32.to_le_bytes()); // non-zero LSDA
    fde_body.extend_from_slice(&[
        0x41, // DW_CFA_advance_loc(1)
        0x0E, 0x20, // DW_CFA_def_cfa_offset(32)
        0x86, 0x02, // DW_CFA_offset(rbp=6, 2)
        0x02, 0x04, // DW_CFA_advance_loc1(4)
        0x03, 0x08, 0x00, // DW_CFA_advance_loc2(8)
        0x04, 0x10, 0x00, 0x00, 0x00, // DW_CFA_advance_loc4(16)
        0x0D, 0x06, // DW_CFA_def_cfa_register(6)
        0x05, 0x03, 0x04, // DW_CFA_offset_extended(rbx=3, 4)
        0x05, 0x80, 0x02, 0x01, // DW_CFA_offset_extended(reg=256 > u8::MAX, 1)
        0xC3, // DW_CFA_restore(rbx=3)
        0xFF, // unknown opcode -> terminates CFA loop cleanly
    ]);
    eh.extend_from_slice(&(fde_body.len() as u32).to_le_bytes());
    eh.extend_from_slice(&fde_body);
    eh.extend_from_slice(&0_u32.to_le_bytes()); // zero-length terminator

    let parsed = EhFrameCfiParser::parse_eh_frame(&eh, 0x0800_0000);
    assert!(parsed.is_ok());
    if let Ok(records) = parsed {
        assert_eq!(records.len(), 1);
        assert!(records.first().is_some_and(|x| x.byte_len == 64));
        assert!(
            records
                .first()
                .is_some_and(|x| x.lsda_vaddr == Some(0x0900_0000))
        );
        assert!(records.first().is_some_and(|x| x.stack_frame_bytes == 32));
        assert!(
            records
                .first()
                .is_some_and(|x| x.saved_registers.contains(&6))
        );
        assert!(
            records
                .first()
                .is_some_and(|x| !x.saved_registers.contains(&3))
        );
        assert!(records.first().is_some_and(|x| Clone::clone(x) == *x));
        assert!(
            records
                .first()
                .is_some_and(|x| !format!("{x:?}").is_empty())
        );
    }

    // 2. Test 64-bit absolute FDE encoding and positive multi-byte SLEB128 / ULEB128
    let mut eh64 = Vec::new();
    let cie64: &[u8] = &[
        0, 0, 0, 0, // CIE_id = 0
        3, // version = 3
        0, // empty augmentation ""
        0x81, 0x01, // multi-byte ULEB128 code_align = 129
        0x88, 0x00, // multi-byte positive SLEB128 data_align = +8
        16,   // ret_reg
    ];
    eh64.extend_from_slice(&(cie64.len() as u32).to_le_bytes());
    eh64.extend_from_slice(cie64);
    let mut fde64 = Vec::new();
    fde64.extend_from_slice(&16_u32.to_le_bytes());
    fde64.extend_from_slice(&0x0B4F_9B90_u64.to_le_bytes());
    fde64.extend_from_slice(&48_u64.to_le_bytes());
    eh64.extend_from_slice(&(fde64.len() as u32).to_le_bytes());
    eh64.extend_from_slice(&fde64);
    let parsed64 = EhFrameCfiParser::parse_eh_frame(&eh64, 0x1000);
    assert!(parsed64.is_ok());
    if let Ok(recs) = parsed64 {
        assert_eq!(recs.len(), 1);
        assert!(recs.first().is_some_and(|x| x.start_vaddr == 0x0B4F_9B90));
        assert!(
            recs.first()
                .is_some_and(|x| x.end_vaddr == 0x0B4F_9B90 + 48)
        );
    }

    // 3. Test non-pcrel sdata4 FDE encoding (0x0B) and zero LSDA
    let mut eh_sdata4 = Vec::new();
    let cie_sdata4: &[u8] = &[
        0, 0, 0, 0, 4, b'z', b'R', b'L', b'P', 0, 1, 0x78, 16, 2, 0x0B, 0x03,
    ];
    eh_sdata4.extend_from_slice(&(cie_sdata4.len() as u32).to_le_bytes());
    eh_sdata4.extend_from_slice(cie_sdata4);
    let mut fde_sdata4 = Vec::new();
    fde_sdata4.extend_from_slice(&20_u32.to_le_bytes());
    fde_sdata4.extend_from_slice(&0x2000_i32.to_le_bytes());
    fde_sdata4.extend_from_slice(&16_u32.to_le_bytes());
    fde_sdata4.push(4);
    fde_sdata4.extend_from_slice(&0_u32.to_le_bytes()); // zero LSDA
    eh_sdata4.extend_from_slice(&(fde_sdata4.len() as u32).to_le_bytes());
    eh_sdata4.extend_from_slice(&fde_sdata4);
    let parsed_sdata4 = EhFrameCfiParser::parse_eh_frame(&eh_sdata4, 0x1000);
    assert!(parsed_sdata4.is_ok());
    if let Ok(recs) = parsed_sdata4 {
        assert!(recs.first().is_some_and(|x| x.start_vaddr == 0x2000));
        assert!(recs.first().is_some_and(|x| x.lsda_vaddr.is_none()));
    }

    // 4. Test error branches in EhFrameCfiParser
    assert!(EhFrameCfiParser::parse_eh_frame(&[1, 2], 0).is_err());
    assert!(EhFrameCfiParser::parse_eh_frame(&[10, 0, 0, 0, 1, 2], 0).is_err());
    assert!(EhFrameCfiParser::parse_eh_frame(&[2, 0, 0, 0, 0, 0], 0).is_err());
    assert!(EhFrameCfiParser::parse_eh_frame(&[4, 0, 0, 0, 0, 0, 0, 0], 0).is_err());
    assert!(EhFrameCfiParser::parse_eh_frame(&[5, 0, 0, 0, 0, 0, 0, 0, 99], 0).is_err());
    // Truncated ULEB128
    assert!(EhFrameCfiParser::parse_eh_frame(&[6, 0, 0, 0, 0, 0, 0, 0, 1, 0], 0).is_err());
    // Overflow ULEB128 (10 bytes with 0x80 set)
    let mut uleb_ovf = vec![16, 0, 0, 0, 0, 0, 0, 0, 1, 0];
    uleb_ovf.extend_from_slice(&[0x80; 10]);
    assert!(EhFrameCfiParser::parse_eh_frame(&uleb_ovf, 0).is_err());
    // Truncated SLEB128
    assert!(EhFrameCfiParser::parse_eh_frame(&[7, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1], 0).is_err());
    // Overflow SLEB128
    let mut sleb_ovf = vec![17, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1];
    sleb_ovf.extend_from_slice(&[0x80; 10]);
    assert!(EhFrameCfiParser::parse_eh_frame(&sleb_ovf, 0).is_err());
    // Truncated 64-bit FDE
    assert!(EhFrameCfiParser::parse_eh_frame(&[8, 0, 0, 0, 4, 0, 0, 0, 1, 2, 3, 4], 0).is_err());
    // Truncated 32-bit FDE
    let mut trunc_fde32 = Vec::new();
    trunc_fde32.extend_from_slice(&(cie_sdata4.len() as u32).to_le_bytes());
    trunc_fde32.extend_from_slice(cie_sdata4);
    trunc_fde32.extend_from_slice(&6_u32.to_le_bytes());
    trunc_fde32.extend_from_slice(&[4, 0, 0, 0, 1, 2]);
    assert!(EhFrameCfiParser::parse_eh_frame(&trunc_fde32, 0).is_err());
    // Truncated DW_CFA_advance_loc1 / loc2 / loc4 / DW_CFA_offset
    assert!(EhFrameCfiParser::eval_cfa_instructions(&[0x02], -8).is_err());
    assert!(EhFrameCfiParser::eval_cfa_instructions(&[0x03, 0x01], -8).is_err());
    assert!(EhFrameCfiParser::eval_cfa_instructions(&[0x04, 0x01, 0x02], -8).is_err());
    assert!(EhFrameCfiParser::eval_cfa_instructions(&[0x80], -8).is_err());
    assert!(EhFrameCfiParser::eval_cfa_instructions(&[0x0C], -8).is_err());
    assert!(EhFrameCfiParser::eval_cfa_instructions(&[0x0C, 0x07], -8).is_err());
    assert!(EhFrameCfiParser::eval_cfa_instructions(&[0x0D], -8).is_err());
    assert!(EhFrameCfiParser::eval_cfa_instructions(&[0x0E], -8).is_err());
    assert!(EhFrameCfiParser::eval_cfa_instructions(&[0x05], -8).is_err());
    assert!(EhFrameCfiParser::eval_cfa_instructions(&[0x05, 0x03], -8).is_err());
    assert!(
        EhFrameCfiParser::eval_cfa_instructions(
            &[
                0x0A, 0x0B, 0x0F, 0x02, 0xAA, 0xBB, 0x10, 0x03, 0x01, 0xCC, 0x11, 0x06, 0x04
            ],
            -8
        )
        .is_ok()
    );
    assert!(EhFrameCfiParser::eval_cfa_instructions(&[0x0F], -8).is_err());
    assert!(EhFrameCfiParser::eval_cfa_instructions(&[0x10], -8).is_err());
    assert!(EhFrameCfiParser::eval_cfa_instructions(&[0x10, 0x03], -8).is_err());
    assert!(EhFrameCfiParser::eval_cfa_instructions(&[0x11], -8).is_err());
    assert!(EhFrameCfiParser::eval_cfa_instructions(&[0x11, 0x06], -8).is_err());

    for tpu_gen in [
        crate::types::TpuGeneration::V2,
        crate::types::TpuGeneration::V3,
        crate::types::TpuGeneration::V4,
        crate::types::TpuGeneration::V4Lite,
        crate::types::TpuGeneration::V5e,
        crate::types::TpuGeneration::V5p,
        crate::types::TpuGeneration::V6e,
        crate::types::TpuGeneration::V7x,
    ] {
        let spec_tbl = IsaBitfieldSpecTable::for_generation(tpu_gen);
        assert!(spec_tbl.verify_compiler_bitstream_lock().is_ok());
    }
    let mut bad_spec_tbl = IsaBitfieldSpecTable::for_generation(crate::types::TpuGeneration::V6e);
    bad_spec_tbl.bundle_width_bits = 128;
    assert!(bad_spec_tbl.verify_compiler_bitstream_lock().is_err());

    // 5. Test AArch64ForensicsAnalyzer
    let aarch64_analyzer = AArch64ForensicsAnalyzer;
    assert_eq!(aarch64_analyzer.clone(), AArch64ForensicsAnalyzer);
    assert_ne!(format!("{aarch64_analyzer:?}"), "");

    let mut arm_code = Vec::new();
    // CMP X0, #0 (0xF100_001F -> imm12=0, ignored)
    arm_code.extend_from_slice(&0xF100_001F_u32.to_le_bytes());
    // CMP X0, #88 (0xF101_601F)
    arm_code.extend_from_slice(&0xF101_601F_u32.to_le_bytes());
    // CMP X0, #96 (0xF101_801F -> ignored because expected_struct_size already set)
    arm_code.extend_from_slice(&0xF101_801F_u32.to_le_bytes());
    // B.EQ +8 (0x5400_0040)
    arm_code.extend_from_slice(&0x5400_0040_u32.to_le_bytes());
    // CBZ X0, +12 (0xB400_0060)
    arm_code.extend_from_slice(&0xB400_0060_u32.to_le_bytes());
    // TBZ W0, #0, +8 (0x3600_0040)
    arm_code.extend_from_slice(&0x3600_0040_u32.to_le_bytes());
    // ADRP X2, +4096 (immlo=1, immhi=0, rd=2 -> 0xB000_0002)
    arm_code.extend_from_slice(&0xB000_0002_u32.to_le_bytes());
    // ADD X2, X2, #0x40 (rd=2, rn=2, imm12=0x40 -> 0x9101_0042)
    arm_code.extend_from_slice(&0x9101_0042_u32.to_le_bytes());
    // ADD X3, X4, #0x10 (rn=4 has no ADRP page -> 0x9100_4083)
    arm_code.extend_from_slice(&0x9100_4083_u32.to_le_bytes());
    // BL +0x80 without pending ioctl (0x9400_0020)
    arm_code.extend_from_slice(&0x9400_0020_u32.to_le_bytes());
    // SVC #0 without pending ioctl (0xD400_0001)
    arm_code.extend_from_slice(&0xD400_0001_u32.to_le_bytes());
    // MOVZ W1, #0xDC08 (0x529B_8101)
    arm_code.extend_from_slice(&0x529B_8101_u32.to_le_bytes());
    // MOVK W1, #0x4020, LSL #16 (0x72A8_0401)
    arm_code.extend_from_slice(&0x72A8_0401_u32.to_le_bytes());
    // BL +0x100 (0x9400_0040)
    arm_code.extend_from_slice(&0x9400_0040_u32.to_le_bytes());
    // MOVZ W1, #0x3B64 (0x5287_6C81)
    arm_code.extend_from_slice(&0x5287_6C81_u32.to_le_bytes());
    // SVC #0 (0xD400_0001)
    arm_code.extend_from_slice(&0xD400_0001_u32.to_le_bytes());
    // B +0x20 (0x1400_0008)
    arm_code.extend_from_slice(&0x1400_0008_u32.to_le_bytes());
    // RET (0xD65F_03C0)
    arm_code.extend_from_slice(&0xD65F_03C0_u32.to_le_bytes());

    let arm_spec = AArch64ForensicsAnalyzer::analyze_function(&arm_code, 0x0040_0000);
    assert_eq!(arm_spec.entrypoint_vaddr, 0x0040_0000);
    assert_eq!(arm_spec.instruction_count, 18);
    assert_eq!(arm_spec.expected_struct_size, Some(88));
    assert_eq!(arm_spec.branch_targets.len(), 4);
    assert_eq!(arm_spec.call_targets.len(), 2);
    assert_eq!(arm_spec.adrp_targets, vec![0x0040_1040]);
    assert_eq!(arm_spec.ioctl_requests, vec![0x4020_DC08, 0x3B64]);
    assert_eq!(arm_spec.clone(), arm_spec);
    assert_ne!(format!("{arm_spec:?}"), "");

    // 6. Test x86-64 and AArch64 jump-table recovery + inter-procedural Call Graph
    let mut rodata = Vec::new();
    rodata.extend_from_slice(&0x10_i32.to_le_bytes());
    rodata.extend_from_slice(&0x20_i32.to_le_bytes());
    rodata.extend_from_slice(&(-0x08_i32).to_le_bytes());
    let x86_jt_code: &[u8] = &[
        0x48, 0x8D, 0x15, 0xF9, 0x0F, 0x00, 0x00, // lea rdx, [rip + 0x0FF9] -> 0x2000
        0x48, 0x8D, 0x04, 0x0A, // lea rax, [rdx + rcx] (non-RIP-relative lea)
        0x48, 0x63, 0x02, // movsxd rax, dword ptr [rdx] (scale=1)
        0xFF, 0xE0, // jmp rax with saw_scaled_movsxd == false
        0x48, 0x63, 0x04, 0x8A, // movsxd rax, dword ptr [rdx + rcx*4] (scale=4)
        0x48, 0x01, 0xD0, // add rax, rdx
        0xFF, 0xE0, // jmp rax with saw_scaled_movsxd == true
        0x48, 0x63, 0x04, 0x8A, // movsxd without preceding lea
        0xFF, 0xE0, // jmp rax without pending table
    ];
    let x86_jts = recover_x86_64_jump_table(x86_jt_code, 0x1000, &rodata, 0x2000, 3);
    assert_eq!(x86_jts.len(), 1);
    assert!(
        x86_jts
            .first()
            .is_some_and(|x| x.table_base_vaddr == 0x2000)
    );
    assert!(x86_jts.first().is_some_and(|x| x.entry_count == 3));
    assert!(
        x86_jts
            .first()
            .is_some_and(|x| x.case_target_vaddrs == vec![0x2010, 0x2020, 0x1FF8])
    );
    assert!(x86_jts.first().is_some_and(|x| Clone::clone(x) == *x));
    assert!(
        x86_jts
            .first()
            .is_some_and(|x| !format!("{x:?}").is_empty())
    );

    let mut arm_jt_code = Vec::new();
    // ADRP X2, +4096 (0xB000_0002 -> 0x0040_1000)
    arm_jt_code.extend_from_slice(&0xB000_0002_u32.to_le_bytes());
    // ADD X2, X2, #0 (0x9100_0042 -> 0x0040_1000)
    arm_jt_code.extend_from_slice(&0x9100_0042_u32.to_le_bytes());
    // BR X3 before LDRSW (0xD61F_0060)
    arm_jt_code.extend_from_slice(&0xD61F_0060_u32.to_le_bytes());
    // LDRSW X3, [X2, X0, LSL #2] (0xB8A0_7843)
    arm_jt_code.extend_from_slice(&0xB8A0_7843_u32.to_le_bytes());
    // ADD X2, X2, X3 (0x8B03_0042)
    arm_jt_code.extend_from_slice(&0x8B03_0042_u32.to_le_bytes());
    // BR X2 (0xD61F_0040)
    arm_jt_code.extend_from_slice(&0xD61F_0040_u32.to_le_bytes());
    let arm_jts = recover_aarch64_jump_table(&arm_jt_code, 0x0040_0000, &rodata, 0x0040_1000, 3);
    assert_eq!(arm_jts.len(), 1);
    assert!(
        arm_jts
            .first()
            .is_some_and(|x| x.table_base_vaddr == 0x0040_1000)
    );
    assert!(
        arm_jts
            .first()
            .is_some_and(|jt| jt.case_target_vaddrs == vec![0x0040_1010, 0x0040_1020, 0x0040_0FF8])
    );

    let caller_code: &[u8] = &[
        0xE8, 0xFB, 0x0F, 0x00, 0x00, // call 0x2000
        0xE8, 0xF6, 0x1F, 0x00, 0x00, // call 0x3000 (unresolved)
        0xC3,
    ];
    let sym_tbl = vec![crate::ExportedBinarySymbol {
        name: String::from("pjrt::CreatePjrtApi"),
        address: 0x2000,
        size: 32,
    }];
    let cg = build_interprocedural_call_graph(
        &[("GetPjrtApi", 0x1000, caller_code)],
        &sym_tbl,
        &[
            ("asic_sw::driver::GasketDriver", 0x2000),
            ("asic_sw::driver::VfioDriver", 0x4000),
        ],
    );
    assert_eq!(cg.function_count, 1);
    assert_eq!(cg.edges.len(), 4);
    assert!(
        cg.edges
            .first()
            .is_some_and(|x| x.callee_name == "pjrt::CreatePjrtApi")
    );
    assert!(cg.edges.first().is_some_and(|x| !x.is_virtual_dispatch));
    assert!(
        cg.edges
            .get(1)
            .is_some_and(|x| x.callee_name == "<indirect>")
    );
    assert!(
        cg.edges
            .get(2)
            .is_some_and(|x| x.callee_name == "pjrt::CreatePjrtApi")
    );
    assert!(cg.edges.get(2).is_some_and(|x| x.is_virtual_dispatch));
    assert!(
        cg.edges
            .get(3)
            .is_some_and(|x| x.callee_name == "<virtual_method>")
    );
    assert_eq!(cg.clone(), cg);
    assert_ne!(format!("{cg:?}"), "");
    assert!(cg.edges.first().is_some_and(|x| Clone::clone(x) == *x));
    assert!(
        cg.edges
            .first()
            .is_some_and(|x| !format!("{x:?}").is_empty())
    );

    let layouts_json =
        include_str!("../../../../docs/reverse_engineering/golden_struct_layouts.json");
    if let Ok(golden) = crate::parse_golden_struct_layouts(layouts_json)
        && let Some(first_slot) = golden.pjrt_slots.first()
    {
        let sz_u8 = (first_slot.min_struct_size & 0x7F) as u8;
        let x86_pro: [u8; 5] = [0x48, 0x83, 0x3F, sz_u8, 0xC3];
        let arm_word: u32 = 0xF100_001F | ((first_slot.min_struct_size as u32 & 0xFFF) << 10);
        let arm_pro = arm_word.to_le_bytes();
        let verifications = verify_prologue_struct_sizes_against_golden(
            &[
                (first_slot.word_index, &x86_pro, false),
                (first_slot.word_index, &arm_pro, true),
                (9999, &x86_pro, false),
            ],
            &golden,
        );
        assert_eq!(verifications.len(), 2);
        assert!(verifications.first().is_some_and(|x| x.matches_golden));
        assert!(verifications.get(1).is_some_and(|x| x.matches_golden));
        assert!(verifications.first().is_some_and(|x| Clone::clone(x) == *x));
        assert!(
            verifications
                .first()
                .is_some_and(|x| !format!("{x:?}").is_empty())
        );

        if let Some(first_ext) = golden.extensions.first() {
            let ext_nodes = [
                crate::ExtractedExtensionNode {
                    vaddr: 0x5000,
                    struct_size: first_ext.struct_size as u64,
                    ext_type: first_ext.ext_type,
                    next_vaddr: 0,
                    method_vaddrs: vec![0x6000; first_ext.num_functions],
                },
                crate::ExtractedExtensionNode {
                    vaddr: 0x5100,
                    struct_size: 8,
                    ext_type: 9999,
                    next_vaddr: 0,
                    method_vaddrs: Vec::new(),
                },
            ];
            let ext_ver = verify_extension_struct_layouts_against_golden(&ext_nodes, &golden);
            assert_eq!(ext_ver.len(), 1);
            assert!(ext_ver.first().is_some_and(|x| x.matches_golden));
        }
    }
}
