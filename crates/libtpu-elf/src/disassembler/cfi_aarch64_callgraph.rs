//! DWARF `.eh_frame` CFI parser, `AArch64` analyzer, jump tables, and call-graph lifter.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Decoded DWARF `.eh_frame` Call Frame Information (`CFI`) function record (`DwarfCfiFunctionRecord`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DwarfCfiFunctionRecord {
    /// Starting virtual address of the function (`initial_location`).
    pub start_vaddr: u64,
    /// Exclusive ending virtual address of the function (`start_vaddr + byte_len`).
    pub end_vaddr: u64,
    /// Function body size in bytes (`address_range`).
    pub byte_len: u64,
    /// Optional Language Specific Data Area (`LSDA`) virtual address for C++ exception tables.
    pub lsda_vaddr: Option<u64>,
    /// Maximum Canonical Frame Address (`CFA`) stack frame offset in bytes recovered from `DW_CFA_*` opcodes.
    pub stack_frame_bytes: u64,
    /// Sorted list of DWARF register numbers saved in the prologue via `DW_CFA_offset`.
    pub saved_registers: Vec<u8>,
}

/// Clean-room DWARF `.eh_frame` / `.eh_frame_hdr` Call Frame Information (`CFI`) parser (`EhFrameCfiParser`).
///
/// Decodes CIE (`Common Information Entry`) and FDE (`Frame Description Entry`) records and
/// executes the DWARF CFA state machine (`DW_CFA_advance_loc`, `DW_CFA_def_cfa`,
/// `DW_CFA_def_cfa_offset`, `DW_CFA_offset`, `DW_CFA_restore`) to recover exact function boundaries
/// and stack frame layouts for stripped C++ binaries.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EhFrameCfiParser;

impl EhFrameCfiParser {
    /// Decodes a little-endian unsigned LEB128 integer at `*cursor`.
    ///
    /// # Arguments
    ///
    /// * `bytes` - Raw byte slice containing the ULEB128 integer.
    /// * `cursor` - Mutable byte offset cursor into `bytes`.
    pub(super) fn read_uleb128(bytes: &[u8], cursor: &mut usize) -> LibTpuResult<u64> {
        let mut result = 0_u64;
        let mut shift = 0_u32;
        loop {
            let Some(&byte) = bytes.get(*cursor) else {
                return Err(LibTpuError::DwarfCfiParseError {
                    offset: *cursor as u64,
                    reason: "truncated ULEB128 in .eh_frame",
                });
            };
            *cursor += 1;
            result |= u64::from(byte & 0x7F) << shift;
            if (byte & 0x80) == 0 {
                return Ok(result);
            }
            shift += 7;
            if shift >= 64 {
                return Err(LibTpuError::DwarfCfiParseError {
                    offset: *cursor as u64,
                    reason: "ULEB128 overflow in .eh_frame",
                });
            }
        }
    }

    /// Decodes a little-endian signed LEB128 integer at `*cursor`.
    ///
    /// # Arguments
    ///
    /// * `bytes` - Raw byte slice containing the SLEB128 integer.
    /// * `cursor` - Mutable byte offset cursor into `bytes`.
    pub(super) fn read_sleb128(bytes: &[u8], cursor: &mut usize) -> LibTpuResult<i64> {
        let mut result = 0_i64;
        let mut shift = 0_u32;
        loop {
            let Some(&byte) = bytes.get(*cursor) else {
                return Err(LibTpuError::DwarfCfiParseError {
                    offset: *cursor as u64,
                    reason: "truncated SLEB128 in .eh_frame",
                });
            };
            *cursor += 1;
            result |= i64::from(byte & 0x7F) << shift;
            shift += 7;
            if (byte & 0x80) == 0 {
                if (byte & 0x40) != 0 {
                    result |= !0_i64 << shift;
                }
                return Ok(result);
            }
            if shift >= 63 {
                return Err(LibTpuError::DwarfCfiParseError {
                    offset: *cursor as u64,
                    reason: "SLEB128 overflow in .eh_frame",
                });
            }
        }
    }

    /// Executes a sequence of DWARF CFA instructions (`DW_CFA_*`) and returns `(max_cfa_offset, saved_regs)`.
    ///
    /// # Arguments
    ///
    /// * `instrs` - Raw DWARF CFA instruction stream.
    /// * `data_align_factor` - Signed data alignment factor from the enclosing CIE.
    #[allow(clippy::cast_possible_truncation)]
    pub(super) fn eval_cfa_instructions(
        instrs: &[u8],
        data_align_factor: i64,
    ) -> LibTpuResult<(u64, BTreeSet<u8>)> {
        let mut pc = 0_usize;
        let mut max_cfa_offset = 0_u64;
        let mut saved_regs = BTreeSet::new();

        while let Some(&op) = instrs.get(pc) {
            pc += 1;
            let primary = op & 0xC0;
            let low6 = op & 0x3F;
            match primary {
                0x40 => {}
                0x80 => {
                    let factored = Self::read_uleb128(instrs, &mut pc)?;
                    let _ = (data_align_factor, factored);
                    saved_regs.insert(low6);
                }
                0xC0 => {
                    saved_regs.remove(&low6);
                }
                _ => match op {
                    0x02..=0x04 => {
                        let step = match op {
                            0x02 => 1_usize,
                            0x03 => 2_usize,
                            _ => 4_usize,
                        };
                        if pc.saturating_add(step) > instrs.len() {
                            return Err(LibTpuError::DwarfCfiParseError {
                                offset: pc as u64,
                                reason: "truncated DW_CFA_advance_loc",
                            });
                        }
                        pc += step;
                    }
                    0x0C => {
                        let _reg = Self::read_uleb128(instrs, &mut pc)?;
                        let cfa_offset = Self::read_uleb128(instrs, &mut pc)?;
                        max_cfa_offset = max_cfa_offset.max(cfa_offset);
                    }
                    0x0D => {
                        let _reg = Self::read_uleb128(instrs, &mut pc)?;
                    }
                    0x0E => {
                        let cfa_offset = Self::read_uleb128(instrs, &mut pc)?;
                        max_cfa_offset = max_cfa_offset.max(cfa_offset);
                    }
                    0x05 => {
                        let reg = Self::read_uleb128(instrs, &mut pc)?;
                        let _off = Self::read_uleb128(instrs, &mut pc)?;
                        saved_regs.insert((reg & 0xFF) as u8);
                    }
                    0x0F => {
                        let expr_len =
                            usize::try_from(Self::read_uleb128(instrs, &mut pc)?).unwrap_or(0);
                        pc = pc.saturating_add(expr_len).min(instrs.len());
                    }
                    0x10 => {
                        let reg = Self::read_uleb128(instrs, &mut pc)?;
                        let expr_len =
                            usize::try_from(Self::read_uleb128(instrs, &mut pc)?).unwrap_or(0);
                        pc = pc.saturating_add(expr_len).min(instrs.len());
                        saved_regs.insert((reg & 0xFF) as u8);
                    }
                    0x11 => {
                        let reg = Self::read_uleb128(instrs, &mut pc)?;
                        let _s_off = Self::read_sleb128(instrs, &mut pc)?;
                        saved_regs.insert((reg & 0xFF) as u8);
                    }
                    _ => {}
                },
            }
        }
        Ok((max_cfa_offset, saved_regs))
    }

    /// Parses a DWARF `.eh_frame` section and extracts [`DwarfCfiFunctionRecord`] descriptors
    /// for all Frame Description Entries (`FDE`s).
    ///
    /// # Arguments
    ///
    /// * `eh_frame_bytes` - Raw `.eh_frame` section bytes.
    /// * `eh_frame_vaddr` - Load virtual address of `.eh_frame` in the ELF binary.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::DwarfCfiParseError`] if any CIE or FDE record is truncated or malformed.
    #[allow(clippy::too_many_lines)]
    pub fn parse_eh_frame(
        eh_frame_bytes: &[u8],
        eh_frame_vaddr: u64,
    ) -> LibTpuResult<Vec<DwarfCfiFunctionRecord>> {
        let mut cursor = 0_usize;
        let mut cie_data_align: i64 = -8;
        let mut cie_init_cfa: u64 = 8;
        let mut cie_init_regs = BTreeSet::new();
        let mut cie_fde_encoding: u8 = 0x00;
        let mut cie_has_lsda = false;
        let mut records = Vec::new();

        while cursor < eh_frame_bytes.len() {
            if cursor.saturating_add(4) > eh_frame_bytes.len() {
                return Err(LibTpuError::DwarfCfiParseError {
                    offset: cursor as u64,
                    reason: "truncated .eh_frame entry length header",
                });
            }
            let len = u32::from_le_bytes([
                eh_frame_bytes.get(cursor).copied().unwrap_or(0),
                eh_frame_bytes.get(cursor + 1).copied().unwrap_or(0),
                eh_frame_bytes.get(cursor + 2).copied().unwrap_or(0),
                eh_frame_bytes.get(cursor + 3).copied().unwrap_or(0),
            ]) as usize;
            cursor += 4;
            if len == 0 {
                break;
            }
            let entry_end = cursor.saturating_add(len);
            let Some(entry_slice) = eh_frame_bytes.get(cursor..entry_end) else {
                return Err(LibTpuError::DwarfCfiParseError {
                    offset: cursor as u64,
                    reason: "entry length exceeds .eh_frame section bounds",
                });
            };
            if entry_slice.len() < 4 {
                return Err(LibTpuError::DwarfCfiParseError {
                    offset: cursor as u64,
                    reason: "entry body shorter than 4-byte CIE_id",
                });
            }
            let cie_id = u32::from_le_bytes([
                entry_slice.first().copied().unwrap_or(0),
                entry_slice.get(1).copied().unwrap_or(0),
                entry_slice.get(2).copied().unwrap_or(0),
                entry_slice.get(3).copied().unwrap_or(0),
            ]);

            let mut p = 4_usize;
            if cie_id == 0 {
                let Some(&version) = entry_slice.get(p) else {
                    return Err(LibTpuError::DwarfCfiParseError {
                        offset: (cursor + p) as u64,
                        reason: "missing CIE version byte",
                    });
                };
                if version != 1 && version != 3 && version != 4 {
                    return Err(LibTpuError::DwarfCfiParseError {
                        offset: (cursor + p) as u64,
                        reason: "unsupported CIE version",
                    });
                }
                p += 1;
                let aug_start = p;
                let nul_rel = entry_slice
                    .get(p..)
                    .unwrap_or_default()
                    .iter()
                    .position(|&b| b == 0)
                    .unwrap_or(0);
                p = p
                    .saturating_add(nul_rel)
                    .saturating_add(1)
                    .min(entry_slice.len());
                let aug_bytes = entry_slice
                    .get(aug_start..p.saturating_sub(1))
                    .unwrap_or_default();
                let _code_align = Self::read_uleb128(entry_slice, &mut p)?;
                cie_data_align = Self::read_sleb128(entry_slice, &mut p)?;
                let _ret_reg = Self::read_uleb128(entry_slice, &mut p)?;
                cie_fde_encoding = 0x00;
                cie_has_lsda = false;
                if aug_bytes.first() == Some(&b'z') {
                    let aug_len =
                        usize::try_from(Self::read_uleb128(entry_slice, &mut p)?).unwrap_or(0);
                    let aug_end = p.saturating_add(aug_len).min(entry_slice.len());
                    for &ch in aug_bytes.get(1..).unwrap_or_default() {
                        if ch == b'R' {
                            cie_fde_encoding = entry_slice.get(p).copied().unwrap_or(0);
                            p = (p + 1).min(aug_end);
                        } else if ch == b'L' {
                            cie_has_lsda = true;
                            p = (p + 1).min(aug_end);
                        }
                    }
                    p = aug_end;
                }
                let instrs = entry_slice.get(p..).unwrap_or_default();
                let (init_cfa, init_regs) = Self::eval_cfa_instructions(instrs, cie_data_align)?;
                cie_init_cfa = init_cfa.max(8);
                cie_init_regs = init_regs;
            } else {
                let pc_field_vaddr = eh_frame_vaddr.wrapping_add((cursor + p) as u64);
                let (start_vaddr, byte_len) = if (cie_fde_encoding & 0x0F) == 0x0B {
                    if p.saturating_add(8) > entry_slice.len() {
                        return Err(LibTpuError::DwarfCfiParseError {
                            offset: (cursor + p) as u64,
                            reason: "truncated 32-bit FDE PC/range header",
                        });
                    }
                    let rel_pc = i32::from_le_bytes([
                        entry_slice.get(p).copied().unwrap_or(0),
                        entry_slice.get(p + 1).copied().unwrap_or(0),
                        entry_slice.get(p + 2).copied().unwrap_or(0),
                        entry_slice.get(p + 3).copied().unwrap_or(0),
                    ]);
                    let range32 = u32::from_le_bytes([
                        entry_slice.get(p + 4).copied().unwrap_or(0),
                        entry_slice.get(p + 5).copied().unwrap_or(0),
                        entry_slice.get(p + 6).copied().unwrap_or(0),
                        entry_slice.get(p + 7).copied().unwrap_or(0),
                    ]);
                    p += 8;
                    #[allow(clippy::cast_sign_loss)]
                    let resolved = if (cie_fde_encoding & 0x70) == 0x10 {
                        pc_field_vaddr.wrapping_add(i64::from(rel_pc) as u64)
                    } else {
                        i64::from(rel_pc) as u64
                    };
                    (resolved, u64::from(range32))
                } else {
                    if p.saturating_add(16) > entry_slice.len() {
                        return Err(LibTpuError::DwarfCfiParseError {
                            offset: (cursor + p) as u64,
                            reason: "truncated 64-bit FDE PC/range header",
                        });
                    }
                    let start64 = u64::from_le_bytes([
                        entry_slice.get(p).copied().unwrap_or(0),
                        entry_slice.get(p + 1).copied().unwrap_or(0),
                        entry_slice.get(p + 2).copied().unwrap_or(0),
                        entry_slice.get(p + 3).copied().unwrap_or(0),
                        entry_slice.get(p + 4).copied().unwrap_or(0),
                        entry_slice.get(p + 5).copied().unwrap_or(0),
                        entry_slice.get(p + 6).copied().unwrap_or(0),
                        entry_slice.get(p + 7).copied().unwrap_or(0),
                    ]);
                    let len64 = u64::from_le_bytes([
                        entry_slice.get(p + 8).copied().unwrap_or(0),
                        entry_slice.get(p + 9).copied().unwrap_or(0),
                        entry_slice.get(p + 10).copied().unwrap_or(0),
                        entry_slice.get(p + 11).copied().unwrap_or(0),
                        entry_slice.get(p + 12).copied().unwrap_or(0),
                        entry_slice.get(p + 13).copied().unwrap_or(0),
                        entry_slice.get(p + 14).copied().unwrap_or(0),
                        entry_slice.get(p + 15).copied().unwrap_or(0),
                    ]);
                    p += 16;
                    (start64, len64)
                };

                let mut lsda_vaddr = None;
                if cie_has_lsda {
                    let aug_len =
                        usize::try_from(Self::read_uleb128(entry_slice, &mut p)?).unwrap_or(0);
                    let lsda_raw = u32::from_le_bytes([
                        entry_slice.get(p).copied().unwrap_or(0),
                        entry_slice.get(p + 1).copied().unwrap_or(0),
                        entry_slice.get(p + 2).copied().unwrap_or(0),
                        entry_slice.get(p + 3).copied().unwrap_or(0),
                    ]);
                    if lsda_raw != 0 {
                        lsda_vaddr = Some(u64::from(lsda_raw));
                    }
                    p = p.saturating_add(aug_len).min(entry_slice.len());
                }

                let fde_instrs = entry_slice.get(p..).unwrap_or_default();
                let (fde_cfa, mut fde_regs) =
                    Self::eval_cfa_instructions(fde_instrs, cie_data_align)?;
                for &r in &cie_init_regs {
                    fde_regs.insert(r);
                }
                records.push(DwarfCfiFunctionRecord {
                    start_vaddr,
                    end_vaddr: start_vaddr.wrapping_add(byte_len),
                    byte_len,
                    lsda_vaddr,
                    stack_frame_bytes: fde_cfa.max(cie_init_cfa),
                    saved_registers: fde_regs.into_iter().collect(),
                });
            }

            cursor = entry_end;
        }

        Ok(records)
    }
}

/// Disassembled `AArch64` (`arm64`) function forensics specification (`AArch64FunctionSpec`) for
/// `manylinux_2_31_aarch64` `libtpu.so` binaries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AArch64FunctionSpec {
    /// Function entrypoint virtual address.
    pub entrypoint_vaddr: u64,
    /// Total 32-bit instructions decoded.
    pub instruction_count: usize,
    /// Expected `struct_size` extracted from `ldr xN, [x0]; cmp xN, #imm`.
    pub expected_struct_size: Option<u32>,
    /// Direct branch (`B`, `B.cond`, `CBZ`, `CBNZ`, `TBZ`, `TBNZ`) target virtual addresses.
    pub branch_targets: Vec<u64>,
    /// Direct function call (`BL`) target virtual addresses.
    pub call_targets: Vec<u64>,
    /// Page-relative `ADRP` + `ADD` resolved `.rodata` string or data virtual addresses.
    pub adrp_targets: Vec<u64>,
    /// Decoded `ioctl` / `SVC` request numbers loaded into `w1` / `x1`.
    pub ioctl_requests: Vec<u64>,
}

/// Clean-room `AArch64` (`arm64`) fixed-width 32-bit instruction analyzer (`AArch64ForensicsAnalyzer`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AArch64ForensicsAnalyzer;

impl AArch64ForensicsAnalyzer {
    /// Sign-extends a `bits`-wide unsigned integer to 64 bits.
    ///
    /// # Arguments
    ///
    /// * `val` - Raw unsigned bitfield value.
    /// * `bits` - Bit width of the signed immediate (`14`, `19`, `21`, or `26`).
    #[allow(clippy::cast_possible_wrap)]
    pub(super) const fn sign_extend(val: u64, bits: u32) -> i64 {
        let shift = 64_u32.saturating_sub(bits);
        ((val << shift) as i64) >> shift
    }

    /// Analyzes an `AArch64` (`arm64`) machine code slice starting at `entrypoint_vaddr`.
    ///
    /// Decodes:
    /// - `CMP Xn, #imm12` (`0xF100_001F` mask) for `PJRT_*_Args` `struct_size` checks
    /// - `B` (`0x1400_0000`) and `BL` (`0x9400_0000`) 26-bit PC-relative branches/calls
    /// - `B.cond` (`0x5400_0000`) and `CBZ`/`CBNZ` (`0x3400_0000`) 19-bit PC-relative branches
    /// - `TBZ`/`TBNZ` (`0x3600_0000`) 14-bit PC-relative bit-test branches
    /// - `ADRP Xd, #page` (`0x9000_0000`) paired with `ADD Xd, Xd, #lo12` (`0x9100_0000`)
    /// - `MOVZ W1, #imm16` / `MOVK W1, #imm16, LSL #16` followed by `BL` or `SVC #0` (`0xD400_0001`) for `ioctl` calls.
    ///
    /// # Arguments
    ///
    /// * `code` - Raw little-endian 32-bit `AArch64` instruction bytes.
    /// * `entrypoint_vaddr` - Starting virtual address (`PC`) of `code`.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn analyze_function(code: &[u8], entrypoint_vaddr: u64) -> AArch64FunctionSpec {
        let mut instruction_count = 0_usize;
        let mut expected_struct_size: Option<u32> = None;
        let mut branch_targets = Vec::new();
        let mut call_targets = Vec::new();
        let mut adrp_targets = Vec::new();
        let mut ioctl_requests = Vec::new();
        let mut pending_adrp_page: [u64; 32] = [0; 32];
        let mut pending_w1_ioctl: Option<u64> = None;

        for (idx, chunk) in code.chunks_exact(4).enumerate() {
            instruction_count += 1;
            let pc = entrypoint_vaddr.wrapping_add((idx as u64).wrapping_mul(4));
            let word = u32::from_le_bytes(*(chunk.first_chunk::<4>().unwrap_or(&[0; 4])));

            if (word & 0x7F80_001F) == 0x7100_001F {
                let imm12 = (word >> 10) & 0x0FFF;
                if expected_struct_size.is_none() && imm12 > 0 {
                    expected_struct_size = Some(imm12);
                }
            } else if (word & 0x7C00_0000) == 0x1400_0000 {
                let imm26 = u64::from(word & 0x03FF_FFFF);
                #[allow(clippy::cast_sign_loss)]
                let offset = (Self::sign_extend(imm26, 26) * 4) as u64;
                let target = pc.wrapping_add(offset);
                if (word & 0x8000_0000) != 0 {
                    call_targets.push(target);
                    if let Some(req) = pending_w1_ioctl.take() {
                        ioctl_requests.push(req);
                    }
                } else {
                    branch_targets.push(target);
                }
            } else if (word & 0xFE00_0000) == 0x5400_0000 || (word & 0x7E00_0000) == 0x3400_0000 {
                let imm19 = u64::from((word >> 5) & 0x0007_FFFF);
                #[allow(clippy::cast_sign_loss)]
                let offset = (Self::sign_extend(imm19, 19) * 4) as u64;
                branch_targets.push(pc.wrapping_add(offset));
            } else if (word & 0x7E00_0000) == 0x3600_0000 {
                let imm14 = u64::from((word >> 5) & 0x3FFF);
                #[allow(clippy::cast_sign_loss)]
                let offset = (Self::sign_extend(imm14, 14) * 4) as u64;
                branch_targets.push(pc.wrapping_add(offset));
            } else if (word & 0x9F00_0000) == 0x9000_0000 {
                let rd = (word & 0x1F) as usize;
                let immlo = u64::from((word >> 29) & 0x3);
                let immhi = u64::from((word >> 5) & 0x0007_FFFF);
                let imm21 = (immhi << 2) | immlo;
                #[allow(clippy::cast_sign_loss)]
                let page_offset = (Self::sign_extend(imm21, 21) << 12) as u64;
                {
                    let mut sc = 0_u64;
                    *pending_adrp_page.get_mut(rd).unwrap_or(&mut sc) =
                        (pc & !0x0FFF_u64).wrapping_add(page_offset);
                }
            } else if (word & 0xFFC0_0000) == 0x9100_0000 {
                let rd = (word & 0x1F) as usize;
                let rn = ((word >> 5) & 0x1F) as usize;
                let imm12 = u64::from((word >> 10) & 0x0FFF);
                let base_page = pending_adrp_page.get(rn).copied().unwrap_or(0);
                if base_page != 0 {
                    adrp_targets.push(base_page.wrapping_add(imm12));
                    {
                        let mut sc = 0_u64;
                        *pending_adrp_page.get_mut(rd).unwrap_or(&mut sc) = 0;
                    }
                }
            } else if (word & 0x7F80_001F) == 0x5280_0001 {
                let hw = ((word >> 21) & 0x3) * 16;
                let imm16 = u64::from((word >> 5) & 0xFFFF);
                pending_w1_ioctl = Some(imm16 << hw);
            } else if (word & 0x7F80_001F) == 0x7280_0001 {
                let hw = ((word >> 21) & 0x3) * 16;
                let imm16 = u64::from((word >> 5) & 0xFFFF);
                let prev = pending_w1_ioctl.unwrap_or(0) & !(0xFFFF_u64 << hw);
                pending_w1_ioctl = Some(prev | (imm16 << hw));
            } else if word == 0xD400_0001
                && let Some(req) = pending_w1_ioctl.take()
            {
                ioctl_requests.push(req);
            }
        }

        AArch64FunctionSpec {
            entrypoint_vaddr,
            instruction_count,
            expected_struct_size,
            branch_targets,
            call_targets,
            adrp_targets,
            ioctl_requests,
        }
    }
}

/// Recovered `.rodata` relative jump-table (`switch` dispatch table) descriptor (`JumpTableDescriptor`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JumpTableDescriptor {
    /// Virtual address of the indirect jump instruction (`jmp rax` or `br xN`).
    pub indirect_jump_ip: u64,
    /// Base virtual address of the `.rodata` signed-32-bit offset table.
    pub table_base_vaddr: u64,
    /// Number of case entries decoded from the jump table.
    pub entry_count: usize,
    /// Resolved target virtual addresses (`table_base_vaddr + i32_offset`) for each case index `0..entry_count`.
    pub case_target_vaddrs: Vec<u64>,
}

/// Directed edge in an inter-procedural Call Graph (`CallGraphEdge`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CallGraphEdge {
    /// Caller function symbol name.
    pub caller_name: String,
    /// Caller entrypoint virtual address.
    pub caller_vaddr: u64,
    /// Callee function or virtual method symbol name (`"<indirect>"` if unresolved).
    pub callee_name: String,
    /// Callee target virtual address.
    pub callee_vaddr: u64,
    /// Whether this edge originates from an Itanium `_ZTV*` virtual method table slot.
    pub is_virtual_dispatch: bool,
}

/// Inter-procedural Call Graph (`CallGraphReport`) linking `.symtab`/`.dynsym` functions to direct `CALL`/`BL` and `_ZTV*` targets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CallGraphReport {
    /// Total number of caller functions analyzed.
    pub function_count: usize,
    /// Directed call edges recovered across direct and virtual dispatch targets.
    pub edges: Vec<CallGraphEdge>,
}

/// Recovers `.rodata` relative 32-bit jump tables (`lea rReg, [rip + disp]; movsxd rIdx, dword ptr [rBase + rIdx*4]; add rIdx, rBase; jmp rIdx`) from an `x86-64`
///
/// instruction stream and a `.rodata` slice.
///
/// # Arguments
///
/// * `code` - Raw `x86-64` machine code bytes.
/// * `base_ip` - Starting virtual instruction pointer (`RIP`) for `code`.
/// * `rodata_bytes` - Raw `.rodata` section bytes containing signed 32-bit relative offsets.
/// * `rodata_vaddr` - Base virtual address of `rodata_bytes`.
/// * `max_entries` - Maximum number of 4-byte jump-table entries to decode per table.
#[must_use]
pub fn recover_x86_64_jump_table(
    code: &[u8],
    base_ip: u64,
    rodata_bytes: &[u8],
    rodata_vaddr: u64,
    max_entries: usize,
) -> Vec<JumpTableDescriptor> {
    let mut decoder = Decoder::with_ip(64, code, base_ip, DecoderOptions::NONE);
    let mut pending_table_base: Option<u64> = None;
    let mut saw_scaled_movsxd = false;
    let mut tables = Vec::new();
    let entry_cap = max_entries.max(1);

    while decoder.can_decode() {
        let instr = decoder.decode();
        if instr.mnemonic() == Mnemonic::Lea && instr.is_ip_rel_memory_operand() {
            pending_table_base = Some(instr.ip_rel_memory_address());
            saw_scaled_movsxd = false;
        } else if instr.mnemonic() == Mnemonic::Movsxd {
            saw_scaled_movsxd = instr.memory_index_scale() == 4;
        } else if instr.flow_control() == FlowControl::IndirectBranch && saw_scaled_movsxd {
            if let Some(tbl_vaddr) = pending_table_base.take() {
                let rel_off = usize::try_from(tbl_vaddr.saturating_sub(rodata_vaddr)).unwrap_or(0);
                let slice = rodata_bytes.get(rel_off..).unwrap_or_default();
                let mut targets = Vec::new();
                for chunk in slice.chunks_exact(4).take(entry_cap) {
                    let disp = i32::from_le_bytes([
                        chunk.first().copied().unwrap_or(0),
                        chunk.get(1).copied().unwrap_or(0),
                        chunk.get(2).copied().unwrap_or(0),
                        chunk.get(3).copied().unwrap_or(0),
                    ]);
                    #[allow(clippy::cast_sign_loss)]
                    let target = tbl_vaddr.wrapping_add(i64::from(disp) as u64);
                    targets.push(target);
                }
                tables.push(JumpTableDescriptor {
                    indirect_jump_ip: instr.ip(),
                    table_base_vaddr: tbl_vaddr,
                    entry_count: targets.len(),
                    case_target_vaddrs: targets,
                });
            }
            saw_scaled_movsxd = false;
        }
    }

    tables
}

/// Recovers `.rodata` relative 32-bit jump tables from an `AArch64` (`arm64`) instruction stream.
///
/// Matches `adrp/add xBase, #tbl; ldrsw xOff, [xBase, xIdx, lsl #2]; add xTarget, xBase, xOff; br xTarget`.
///
/// # Arguments
///
/// * `code` - Raw little-endian 32-bit `AArch64` instruction bytes.
/// * `entrypoint_vaddr` - Starting virtual address (`PC`) of `code`.
/// * `rodata_bytes` - Raw `.rodata` section bytes containing signed 32-bit relative offsets.
/// * `rodata_vaddr` - Base virtual address of `rodata_bytes`.
/// * `max_entries` - Maximum number of 4-byte jump-table entries to decode per table.
#[must_use]
pub fn recover_aarch64_jump_table(
    code: &[u8],
    entrypoint_vaddr: u64,
    rodata_bytes: &[u8],
    rodata_vaddr: u64,
    max_entries: usize,
) -> Vec<JumpTableDescriptor> {
    let spec = AArch64ForensicsAnalyzer::analyze_function(code, entrypoint_vaddr);
    let mut saw_ldrsw = false;
    let mut tables = Vec::new();
    let entry_cap = max_entries.max(1);
    let mut adrp_iter = spec.adrp_targets.into_iter();

    for (idx, chunk) in code.chunks_exact(4).enumerate() {
        let pc = entrypoint_vaddr.wrapping_add((idx as u64).wrapping_mul(4));
        let word = u32::from_le_bytes(*(chunk.first_chunk::<4>().unwrap_or(&[0; 4])));
        // LDRSW Xt, [Xn, Xm, LSL #2] (`0xB8A0_7800` mask `0xFFE0_FC00`)
        if (word & 0xFFE0_FC00) == 0xB8A0_7800 {
            saw_ldrsw = true;
        } else if (word & 0xFFFF_FC1F) == 0xD61F_0000 && saw_ldrsw {
            let tbl_vaddr = adrp_iter.next().unwrap_or(rodata_vaddr);
            let rel_off = usize::try_from(tbl_vaddr.saturating_sub(rodata_vaddr)).unwrap_or(0);
            let slice = rodata_bytes.get(rel_off..).unwrap_or_default();
            let mut targets = Vec::new();
            for c in slice.chunks_exact(4).take(entry_cap) {
                let disp = i32::from_le_bytes(*(c.first_chunk::<4>().unwrap_or(&[0; 4])));
                #[allow(clippy::cast_sign_loss)]
                let target = tbl_vaddr.wrapping_add(i64::from(disp) as u64);
                targets.push(target);
            }
            tables.push(JumpTableDescriptor {
                indirect_jump_ip: pc,
                table_base_vaddr: tbl_vaddr,
                entry_count: targets.len(),
                case_target_vaddrs: targets,
            });
            saw_ldrsw = false;
        }
    }

    tables
}

/// Constructs an inter-procedural [`CallGraphReport`] linking caller functions (`(name, vaddr, code_bytes)`) to their direct `CALL` targets in `symbol_table` and Itanium
///
/// `_ZTV*` virtual method targets.
///
/// # Arguments
///
/// * `functions` - Slice of `(caller_name, caller_vaddr, machine_code_bytes)` tuples.
/// * `symbol_table` - Slice of [`crate::ExportedBinarySymbol`] records for resolving target addresses to symbol names.
/// * `vtable_targets` - Slice of `(vtable_owner_class, method_vaddr)` pairs recovered from `.rela.dyn` / `_ZTV*`.
#[must_use]
pub fn build_interprocedural_call_graph(
    functions: &[(&str, u64, &[u8])],
    symbol_table: &[crate::ExportedBinarySymbol],
    vtable_targets: &[(&str, u64)],
) -> CallGraphReport {
    let mut addr_to_name = std::collections::BTreeMap::new();
    for sym in symbol_table {
        addr_to_name.insert(sym.address, sym.name.clone());
    }
    let mut edges = Vec::new();

    for &(caller_name, caller_vaddr, code) in functions {
        let cfg = build_x86_64_cfg(code, caller_vaddr);
        for target_vaddr in cfg.call_targets {
            let callee_name = addr_to_name
                .get(&target_vaddr)
                .cloned()
                .unwrap_or_else(|| String::from("<indirect>"));
            edges.push(CallGraphEdge {
                caller_name: String::from(caller_name),
                caller_vaddr,
                callee_name,
                callee_vaddr: target_vaddr,
                is_virtual_dispatch: false,
            });
        }
    }

    for &(vtable_class, method_vaddr) in vtable_targets {
        let callee_name = addr_to_name
            .get(&method_vaddr)
            .cloned()
            .unwrap_or_else(|| String::from("<virtual_method>"));
        edges.push(CallGraphEdge {
            caller_name: String::from(vtable_class),
            caller_vaddr: 0,
            callee_name,
            callee_vaddr: method_vaddr,
            is_virtual_dispatch: true,
        });
    }

    CallGraphReport {
        function_count: functions.len(),
        edges,
    }
}

/// Result of comparing an x86-64 or `AArch64` prologue's extracted `struct_size` against [`crate::GoldenStructLayouts`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrologueStructSizeVerification {
    /// `PJRT_Api` 64-bit word index (`5..=142`) or extension slot ordinal.
    pub slot_index: usize,
    /// Mangled C++ or C symbol name for the entrypoint.
    pub symbol_name: String,
    /// Extracted minimum `struct_size` from the prologue (`CMP QWORD PTR [RDI], imm` or `CMP Xn, #imm12`).
    pub extracted_struct_size: Option<usize>,
    /// Expected minimum `struct_size` recorded in `golden_struct_layouts.json`.
    pub golden_min_struct_size: usize,
    /// Whether the extracted prologue constant matches the golden specification.
    pub matches_golden: bool,
}

/// Scans a batch of x86-64 or `AArch64` PJRT entrypoint prologues (`(slot_index, code_bytes, is_aarch64)`) and verifies each extracted `struct_size` constant against
///
/// [`crate::GoldenStructLayouts`].
///
/// # Arguments
///
/// * `prologues` - Slice of `(word_index, machine_code_bytes, is_aarch64)` tuples.
/// * `golden_layouts` - Parsed [`crate::GoldenStructLayouts`] reference.
#[must_use]
pub fn verify_prologue_struct_sizes_against_golden(
    prologues: &[(usize, &[u8], bool)],
    golden_layouts: &crate::GoldenStructLayouts,
) -> Vec<PrologueStructSizeVerification> {
    let mut results = Vec::with_capacity(prologues.len());
    for &(word_idx, code, is_aarch64) in prologues {
        let extracted = if is_aarch64 {
            AArch64ForensicsAnalyzer::analyze_function(code, 0)
                .expected_struct_size
                .map(|v| v as usize)
        } else {
            disassemble_x86_64_prologue(code)
                .expected_struct_size
                .map(|v| v as usize)
        };
        if let Some(slot) = golden_layouts
            .pjrt_slots
            .iter()
            .find(|s| s.word_index == word_idx)
        {
            let matches_golden = extracted == Some(slot.min_struct_size);
            results.push(PrologueStructSizeVerification {
                slot_index: word_idx,
                symbol_name: slot.mangled_symbol.clone(),
                extracted_struct_size: extracted,
                golden_min_struct_size: slot.min_struct_size,
                matches_golden,
            });
        }
    }
    results
}

/// Verifies a slice of reconstructed [`crate::ExtractedExtensionNode`] records against
/// the 17 extension specifications in [`crate::GoldenStructLayouts`].
///
/// # Arguments
///
/// * `extracted_extensions` - Slice of [`crate::ExtractedExtensionNode`] nodes reconstructed from `.data.rel.ro`.
/// * `golden_layouts` - Parsed [`crate::GoldenStructLayouts`] reference.
#[must_use]
pub fn verify_extension_struct_layouts_against_golden(
    extracted_extensions: &[crate::ExtractedExtensionNode],
    golden_layouts: &crate::GoldenStructLayouts,
) -> Vec<PrologueStructSizeVerification> {
    let mut results = Vec::with_capacity(extracted_extensions.len());
    for ext in extracted_extensions {
        if let Some(golden_ext) = golden_layouts
            .extensions
            .iter()
            .find(|g| g.ext_type == ext.ext_type)
        {
            let actual_size = usize::try_from(ext.struct_size).unwrap_or(0);
            let matches_golden = (u8::from(actual_size == golden_ext.struct_size)
                & u8::from(ext.method_vaddrs.len() == golden_ext.num_functions))
                != 0;
            results.push(PrologueStructSizeVerification {
                slot_index: golden_ext.index,
                symbol_name: golden_ext.name.clone(),
                extracted_struct_size: Some(actual_size),
                golden_min_struct_size: golden_ext.struct_size,
                matches_golden,
            });
        }
    }
    results
}

/// Extracted BAR0 CSR polling loop descriptor (`DriverBarMmioPollLoop`) from `asic_sw::driver`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DriverBarMmioPollLoop {
    /// Virtual address (`RIP`) of the MMIO write or read instruction inside the polling loop.
    pub instruction_ip: u64,
    /// BAR0 byte offset accessed by the instruction.
    pub mmio_offset: u64,
    /// Optional immediate value compared or written in the polling loop.
    pub immediate_value: Option<u64>,
    /// Resolved symbolic CSR full path from [`crate::hal::ChipRegisterMap`] when matched.
    pub matched_csr_path: Option<String>,
}

/// Extracts and cross-validates LLO VLIW slot shift/mask constants (`(slot_kind, bit_offset, bit_mask)`)
/// from an x86-64 or `AArch64` instruction encoder stream for `generation`.
///
/// # Arguments
///
/// * `generation` - Target [`crate::types::TpuGeneration`].
/// * `code` - Raw machine code bytes of the encoder routine.
/// * `is_aarch64` - `true` for 32-bit little-endian `AArch64`, `false` for `x86-64`.
#[must_use]
pub fn extract_vliw_bitfield_pack_masks(
    generation: crate::types::TpuGeneration,
    code: &[u8],
    is_aarch64: bool,
) -> Vec<(IsaSlotKind, u16, u64)> {
    let table = IsaBitfieldSpecTable::from_encoder_machine_code(generation, code, is_aarch64);
    table
        .slots
        .into_iter()
        .map(|spec| {
            let mask = if spec.bit_width >= 64 {
                u64::MAX
            } else {
                (1_u64 << spec.bit_width) - 1
            };
            (spec.slot, spec.bit_offset, mask)
        })
        .collect()
}

/// Result of cross-checking a DWARF `.eh_frame` [`DwarfCfiFunctionRecord`]'s CFA stack-frame size
/// against `iced_x86` prologue disassembly (`push rReg` + `sub rsp, imm`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FdePrologueParityReport {
    /// Function entrypoint virtual address (`start_vaddr`).
    pub start_vaddr: u64,
    /// Stack frame size in bytes computed by DWARF CFA instructions (`stack_frame_bytes`).
    pub dwarf_cfa_bytes: u64,
    /// Stack frame size in bytes computed from `iced_x86` prologue instructions (`8` return address + `8 * pushes` + `sub rsp, imm`).
    pub prologue_rsp_bytes: u64,
    /// Whether `dwarf_cfa_bytes == prologue_rsp_bytes`.
    pub matches_prologue: bool,
}

/// Cross-checks DWARF `.eh_frame` [`DwarfCfiFunctionRecord`] stack-frame sizes against `iced_x86` prologue disassembly (`push rReg` and `sub rsp, imm`) across a slice of
///
/// `(fde_record, code_bytes)` pairs.
///
/// # Arguments
///
/// * `functions` - Slice of `(&DwarfCfiFunctionRecord, &[u8])` tuples containing the FDE record and its machine code bytes.
#[must_use]
pub fn verify_fde_prologue_stack_frame_parity(
    functions: &[(&DwarfCfiFunctionRecord, &[u8])],
) -> Vec<FdePrologueParityReport> {
    let mut reports = Vec::with_capacity(functions.len());
    for &(fde, code) in functions {
        let mut decoder = Decoder::with_ip(64, code, fde.start_vaddr, DecoderOptions::NONE);
        let mut rsp_delta = 8_u64;
        for instr in &mut decoder {
            if instr.mnemonic() == Mnemonic::Push {
                rsp_delta = rsp_delta.saturating_add(8);
            } else if instr.mnemonic() == Mnemonic::Sub {
                let sub_imm = match instr.op1_kind() {
                    OpKind::Immediate8to64 => u64::try_from(instr.immediate8to64()).unwrap_or(0),
                    OpKind::Immediate32 | OpKind::Immediate32to64 => {
                        u64::try_from(instr.immediate32to64()).unwrap_or(0)
                    }
                    _ => 0,
                };
                rsp_delta = rsp_delta.saturating_add(sub_imm);
                break;
            }
        }
        reports.push(FdePrologueParityReport {
            start_vaddr: fde.start_vaddr,
            dwarf_cfa_bytes: fde.stack_frame_bytes,
            prologue_rsp_bytes: rsp_delta,
            matches_prologue: fde.stack_frame_bytes == rsp_delta,
        });
    }
    reports
}

/// Scans an `x86-64` driver instruction stream for BAR0 MMIO sequences and cross-matches
/// each offset against the architectural [`crate::hal::ChipRegisterMap`] for `generation`.
///
/// # Arguments
///
/// * `code` - Raw `x86-64` machine code bytes.
/// * `base_ip` - Base virtual address (`RIP`) of `code`.
/// * `generation` - Target [`crate::types::TpuGeneration`] whose BAR0 CSR table is consulted.
#[must_use]
pub fn extract_driver_bar_mmio_poll_loops(
    code: &[u8],
    base_ip: u64,
    generation: crate::types::TpuGeneration,
) -> Vec<DriverBarMmioPollLoop> {
    let seqs = scan_x86_64_driver_mmio_sequences(code, base_ip);
    let rmap = crate::hal::ChipRegisterMap::for_generation(generation);
    let descriptors = rmap.csr_descriptors();
    seqs.into_iter()
        .map(|seq| {
            let matched_csr_path = descriptors
                .iter()
                .find(|d| {
                    d.byte_offset == seq.mmio_offset
                        || (d.byte_offset & 0xFFFF) == (seq.mmio_offset & 0xFFFF)
                })
                .map(|d| String::from(d.full_path));
            DriverBarMmioPollLoop {
                instruction_ip: seq.instruction_ip,
                mmio_offset: seq.mmio_offset,
                immediate_value: seq.immediate_value,
                matched_csr_path,
            }
        })
        .collect()
}
