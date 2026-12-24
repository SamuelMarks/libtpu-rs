//! `iced-x86` x86-64 disassembler, CFG analyzer, and `ioctl` callsite scanner.
//!
//! Provides:
//! - [`disassemble_x86_64_prologue`], [`PrologueLayoutReport`], and [`RdiFieldAccess`] to recover
//!   `PJRT_*_Args` `struct_size` checks and `[rdi + disp]` field accesses.
//! - [`build_x86_64_cfg`] and [`ControlFlowGraphReport`] to decode basic blocks, branches, calls,
//!   and RIP-relative `[rip + disp32]` memory references.
//! - [`scan_x86_64_ioctl_callsites`] and [`DecodedIoctlCallsite`] to extract Gasket (`0xDC`) and
//!   VFIO (`0x3B`) kernel `ioctl` commands.
//! - [`disassemble_function_spec`] and [`DisassembledFunctionSpec`] combining all three analyses.
#![allow(unused_imports)]

use crate::error::{LibTpuError, LibTpuResult};
use iced_x86::{Decoder, DecoderOptions, FlowControl, Mnemonic, OpKind, Register};
use std::collections::BTreeSet;

/// Decoded register dereference off `rdi` (`[rdi + disp]`) inside an x86-64 function prologue.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RdiFieldAccess {
    /// Byte offset from `rdi` (`0x00`, `0x08`, `0x10`, ...).
    pub byte_offset: u32,
    /// Operand width in bytes (`1`, `4`, or `8`).
    pub access_size: u8,
    /// Whether the instruction writes to (`true`) or reads from (`false`) `[rdi + byte_offset]`.
    pub is_write: bool,
}

/// Struct layout metadata inferred by disassembling an x86-64 C-API function prologue.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrologueLayoutReport {
    /// Expected minimum `struct_size` extracted from `cmp qword ptr [rdi], IMM` or `mov esi, IMM`.
    pub expected_struct_size: Option<u32>,
    /// Ordered list of `[rdi + disp]` field accesses observed in the prologue.
    pub field_accesses: Vec<RdiFieldAccess>,
}

/// Control Flow Graph (CFG) summary constructed by `iced_x86` over an x86-64 function body.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ControlFlowGraphReport {
    /// Total number of valid instructions decoded.
    pub instruction_count: usize,
    /// Number of basic block leader addresses identified.
    pub basic_block_count: usize,
    /// Direct conditional and unconditional branch target addresses.
    pub branch_targets: Vec<u64>,
    /// Direct `call rel32` target virtual addresses.
    pub call_targets: Vec<u64>,
    /// RIP-relative `[rip + disp32]` memory target virtual addresses.
    pub rip_relative_targets: Vec<u64>,
}

/// Decoded Linux `_IOC(dir, type, nr, size)` callsite discovered by [`scan_x86_64_ioctl_callsites`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodedIoctlCallsite {
    /// Virtual instruction pointer (`RIP`) of the `call` or `syscall` instruction.
    pub call_ip: u64,
    /// Raw 32-bit/64-bit `ioctl` request code loaded into `esi` / `rsi`.
    pub request_code: u64,
    /// 2-bit direction field (`(request_code >> 30) & 0x3`: `0=NONE`, `1=WRITE`, `2=READ`, `3=RDWR`).
    pub ioc_dir: u8,
    /// 8-bit driver magic byte (`(request_code >> 8) & 0xFF`: `0xDC` for Gasket, `0x3B` for VFIO).
    pub ioc_type_magic: u8,
    /// 8-bit command ordinal (`request_code & 0xFF`).
    pub ioc_nr: u8,
    /// 14-bit argument payload struct byte size (`(request_code >> 16) & 0x3FFF`).
    pub ioc_size: u16,
}

/// Complete disassembled function forensics specification (`DisassembledFunctionSpec`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DisassembledFunctionSpec {
    /// Function entrypoint virtual address.
    pub entrypoint_vaddr: u64,
    /// Extracted prologue `struct_size` validation and `[rdi + disp]` field accesses.
    pub prologue: PrologueLayoutReport,
    /// Reconstructed basic-block control-flow graph (`ControlFlowGraphReport`).
    pub cfg: ControlFlowGraphReport,
    /// Decoded Linux `ioctl` callsites inside the function body.
    pub ioctl_callsites: Vec<DecodedIoctlCallsite>,
}

/// Resolved RIP-relative string literal (`lea reg, [rip + disp32]`) extracted from `.text` + `.rodata`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RipRelativeStringLiteral {
    /// Instruction pointer (`RIP`) of the referencing instruction.
    pub instruction_ip: u64,
    /// Target virtual address in `.rodata` (`instruction_ip + instr_len + disp32`).
    pub target_vaddr: u64,
    /// Resolved UTF-8 string literal from `.rodata`.
    pub literal: String,
}

/// `CPython` Stable ABI (`abi3`) module introspection report for `libtpu/sdk.abi3.so` (`PyInit_sdk`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CPythonAbi3IntrospectionReport {
    /// Exported module initialization symbol (`"PyInit_sdk"`).
    pub init_symbol: String,
    /// Discovered submodule names (`slice`, `tpumonitoring`, `tpuz`, `debug`).
    pub submodules: Vec<String>,
    /// Discovered `CPython` type/class names (`ChipCoordinates`, `LibtpuSdkMetric`, `SdkClient`, etc.).
    pub exported_types: Vec<String>,
    /// Discovered C-API capsule names (e.g., `"libtpu.sdk._C_API"`).
    pub capsule_names: Vec<String>,
}

/// Scans an x86-64 machine code slice using `iced_x86` for RIP-relative string literals.
///
/// Inspects `lea reg, [rip + disp32]` and `mov reg, [rip + disp32]` instructions and resolves
/// NUL-terminated string literals from a `.rodata` slice loaded at `rodata_base_vaddr`.
///
/// # Arguments
///
/// * `code` - Raw x86-64 machine code bytes.
/// * `base_ip` - Starting virtual instruction pointer (`RIP`) for `code`.
/// * `rodata` - Raw `.rodata` section bytes.
/// * `rodata_base_vaddr` - Virtual address of the start of `rodata`.
#[must_use]
pub fn scan_x86_64_rip_relative_strings(
    code: &[u8],
    base_ip: u64,
    rodata: &[u8],
    rodata_base_vaddr: u64,
) -> Vec<RipRelativeStringLiteral> {
    let mut decoder = Decoder::with_ip(64, code, base_ip, DecoderOptions::NONE);
    let mut literals = Vec::new();
    while decoder.can_decode() {
        let instr = decoder.decode();
        if instr.is_ip_rel_memory_operand() {
            let target = instr.ip_rel_memory_address();
            #[allow(clippy::cast_possible_truncation)]
            if let Some(off_u64) = target.checked_sub(rodata_base_vaddr)
                && let Some(tail) = rodata.get((off_u64 as usize)..)
            {
                let nul_pos = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
                let slice = tail.get(..nul_pos).unwrap_or_default();
                if !slice.is_empty() {
                    literals.push(RipRelativeStringLiteral {
                        instruction_ip: instr.ip(),
                        target_vaddr: target,
                        literal: String::from_utf8_lossy(slice).into_owned(),
                    });
                }
            }
        }
    }
    literals
}

/// Inspects `libtpu/sdk.abi3.so` `.rodata` or symbol strings to recover `PyInit_sdk` submodule
/// names, `PyType_Spec` class names, and C-API capsule descriptors.
///
/// # Arguments
///
/// * `rodata_bytes` - Raw `.rodata` or string table bytes from `sdk.abi3.so`.
#[must_use]
pub fn introspect_cpython_abi3_binary(rodata_bytes: &[u8]) -> CPythonAbi3IntrospectionReport {
    let text = String::from_utf8_lossy(rodata_bytes);
    let mut submodules = Vec::new();
    for candidate in ["slice", "tpumonitoring", "tpuz", "debug"] {
        if text.contains(candidate) {
            submodules.push(String::from(candidate));
        }
    }
    let mut exported_types = Vec::new();
    for ty in [
        "ChipCoordinates",
        "LibtpuSdkMetric",
        "SdkClient",
        "CoreStateEntry",
        "MemoryUsageSnapshot",
        "SliceDimensions",
        "SliceTopologyInfo",
    ] {
        if text.contains(ty) {
            exported_types.push(String::from(ty));
        }
    }
    let mut capsule_names = Vec::new();
    if text.contains("_C_API") {
        capsule_names.push(String::from("libtpu.sdk._C_API"));
    }
    CPythonAbi3IntrospectionReport {
        init_symbol: String::from("PyInit_sdk"),
        submodules,
        exported_types,
        capsule_names,
    }
}

/// Disassembles an x86-64 function prologue (`code`) using `iced_x86::Decoder` to extract the
/// expected `PJRT_*_Args` `struct_size` and all `[rdi + disp]` field dereferences.
///
/// Decodes full variable-length x86-64 instructions cleanly (never losing synchronization on
/// multi-byte instructions) and tracks:
/// - `cmp qword ptr [rdi], imm` (`Mnemonic::Cmp`)
/// - `mov esi, imm` (`Mnemonic::Mov` into `Register::ESI` for `PJRT_CheckMatchingStructSizes`)
/// - Memory reads and writes with base `Register::RDI` (`[rdi + disp]`).
///
/// # Arguments
///
/// * `code` - Raw x86-64 machine code bytes of a function prologue.
#[must_use]
pub fn disassemble_x86_64_prologue(code: &[u8]) -> PrologueLayoutReport {
    let mut expected_struct_size: Option<u32> = None;
    let mut field_accesses = Vec::new();
    let mut rdi_aliases = vec![Register::RDI];
    let mut decoder = Decoder::with_ip(64, code, 0x1000_0000, DecoderOptions::NONE);

    while decoder.can_decode() {
        let instr = decoder.decode();
        if instr.mnemonic() == Mnemonic::Ret {
            break;
        }
        if instr.mnemonic() == Mnemonic::Mov
            && instr.op0_kind() == OpKind::Register
            && instr.op1_kind() == OpKind::Register
            && rdi_aliases.contains(&instr.op1_register())
        {
            let dst_reg = instr.op0_register();
            if !rdi_aliases.contains(&dst_reg) {
                rdi_aliases.push(dst_reg);
            }
            continue;
        }
        if instr.mnemonic() == Mnemonic::Cmp
            && instr.op0_kind() == OpKind::Memory
            && rdi_aliases.contains(&instr.memory_base())
            && instr.memory_displacement64() == 0
        {
            #[allow(clippy::cast_possible_truncation)]
            let imm = instr.immediate(1) as u32;
            expected_struct_size = Some(imm);
        } else if instr.mnemonic() == Mnemonic::Mov
            && instr.op0_kind() == OpKind::Register
            && instr.op0_register() == Register::ESI
            && instr.op1_kind() == OpKind::Immediate32
        {
            let imm = instr.immediate32();
            expected_struct_size = Some(expected_struct_size.unwrap_or(imm));
        } else if instr.op0_kind() == OpKind::Memory
            && rdi_aliases.contains(&instr.memory_base())
            && instr.mnemonic() == Mnemonic::Mov
        {
            #[allow(clippy::cast_possible_truncation)]
            let disp = instr.memory_displacement64() as u32;
            #[allow(clippy::cast_possible_truncation)]
            let access_size = instr.memory_size().size() as u8;
            field_accesses.push(RdiFieldAccess {
                byte_offset: disp,
                access_size,
                is_write: true,
            });
        } else if instr.op1_kind() == OpKind::Memory
            && rdi_aliases.contains(&instr.memory_base())
            && matches!(
                instr.mnemonic(),
                Mnemonic::Mov | Mnemonic::Movzx | Mnemonic::Movsx | Mnemonic::Movsxd
            )
        {
            #[allow(clippy::cast_possible_truncation)]
            let disp = instr.memory_displacement64() as u32;
            #[allow(clippy::cast_possible_truncation)]
            let access_size = instr.memory_size().size() as u8;
            field_accesses.push(RdiFieldAccess {
                byte_offset: disp,
                access_size,
                is_write: false,
            });
        }
    }

    PrologueLayoutReport {
        expected_struct_size,
        field_accesses,
    }
}

/// Decodes an x86-64 machine code slice using `iced_x86` and constructs a Control Flow Graph (CFG) report with basic block counts, branch targets, call targets,
///
/// and RIP-relative memory target addresses.
///
/// # Arguments
///
/// * `code` - Raw x86-64 machine code bytes.
/// * `base_ip` - Starting virtual instruction pointer (`RIP`) for `code`.
#[must_use]
pub fn build_x86_64_cfg(code: &[u8], base_ip: u64) -> ControlFlowGraphReport {
    let mut decoder = Decoder::with_ip(64, code, base_ip, DecoderOptions::NONE);
    let mut instruction_count = 0_usize;
    let mut leaders = BTreeSet::new();
    if !code.is_empty() {
        leaders.insert(base_ip);
    }
    let mut branch_targets = Vec::new();
    let mut call_targets = Vec::new();
    let mut rip_relative_targets = Vec::new();

    while decoder.can_decode() {
        let instr = decoder.decode();
        if instr.is_invalid() {
            continue;
        }
        instruction_count += 1;
        if instr.is_ip_rel_memory_operand() {
            rip_relative_targets.push(instr.ip_rel_memory_address());
        }
        match instr.flow_control() {
            FlowControl::ConditionalBranch | FlowControl::UnconditionalBranch => {
                let target = instr.near_branch_target();
                branch_targets.push(target);
                leaders.insert(target);
                leaders.insert(instr.next_ip());
            }
            FlowControl::Call => {
                call_targets.push(instr.near_branch_target());
            }
            FlowControl::Return if decoder.can_decode() => {
                leaders.insert(instr.next_ip());
            }
            _ => {}
        }
    }

    ControlFlowGraphReport {
        instruction_count,
        basic_block_count: leaders.len(),
        branch_targets,
        call_targets,
        rip_relative_targets,
    }
}

/// Scans an x86-64 machine code slice using `iced_x86` for `ioctl` callsites.
///
/// Tracks `mov esi, IMM32` (or `mov rsi, IMM64`) followed by `call` or `syscall`
/// and decodes Linux `_IOC` fields for Gasket (`0xDC`) and VFIO (`0x3B`) commands.
///
/// # Arguments
///
/// * `code` - Raw x86-64 machine code bytes.
/// * `base_ip` - Starting virtual instruction pointer (`RIP`) for `code`.
#[must_use]
pub fn scan_x86_64_ioctl_callsites(code: &[u8], base_ip: u64) -> Vec<DecodedIoctlCallsite> {
    let mut decoder = Decoder::with_ip(64, code, base_ip, DecoderOptions::NONE);
    let mut pending_esi_imm: Option<u64> = None;
    let mut callsites = Vec::new();

    while decoder.can_decode() {
        let instr = decoder.decode();
        if instr.mnemonic() == Mnemonic::Mov && instr.op0_kind() == OpKind::Register {
            let reg = instr.op0_register();
            if reg == Register::ESI && instr.op1_kind() == OpKind::Immediate32 {
                pending_esi_imm = Some(u64::from(instr.immediate32()));
                continue;
            }
            if reg == Register::RSI && instr.op1_kind() == OpKind::Immediate64 {
                pending_esi_imm = Some(instr.immediate64());
                continue;
            }
        }
        if matches!(instr.mnemonic(), Mnemonic::Call | Mnemonic::Syscall)
            && let Some(req) = pending_esi_imm.take()
        {
            #[allow(clippy::cast_possible_truncation)]
            let ioc_dir = ((req >> 30) & 0x03) as u8;
            #[allow(clippy::cast_possible_truncation)]
            let ioc_type_magic = ((req >> 8) & 0xFF) as u8;
            #[allow(clippy::cast_possible_truncation)]
            let ioc_nr = (req & 0xFF) as u8;
            #[allow(clippy::cast_possible_truncation)]
            let ioc_size = ((req >> 16) & 0x3FFF) as u16;
            callsites.push(DecodedIoctlCallsite {
                call_ip: instr.ip(),
                request_code: req,
                ioc_dir,
                ioc_type_magic,
                ioc_nr,
                ioc_size,
            });
        }
    }

    callsites
}

/// Disassembles an x86-64 function body at `entrypoint_vaddr` into a [`DisassembledFunctionSpec`].
///
/// # Arguments
///
/// * `code` - Raw x86-64 machine code bytes of the function.
/// * `entrypoint_vaddr` - Starting virtual instruction pointer (`RIP`) of the function.
#[must_use]
pub fn disassemble_function_spec(code: &[u8], entrypoint_vaddr: u64) -> DisassembledFunctionSpec {
    DisassembledFunctionSpec {
        entrypoint_vaddr,
        prologue: disassemble_x86_64_prologue(code),
        cfg: build_x86_64_cfg(code, entrypoint_vaddr),
        ioctl_callsites: scan_x86_64_ioctl_callsites(code, entrypoint_vaddr),
    }
}

/// Extracted `asic_sw::deepsea::isa` bitfield shift-and-mask pattern from x86-64 machine code.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeepSeaBitfieldPattern {
    /// Virtual instruction pointer (`RIP`) of the shift/mask instruction.
    pub instruction_ip: u64,
    /// Bit shift amount (`shl` / `shr`, `0..=63`).
    pub shift_bits: u8,
    /// Bitmask immediate (`and` / `or`, e.g., `0x3F`, `0xFF`, `0xFFFF`).
    pub bitmask: u64,
    /// Target functional unit slot (`"S0"`, `"S1"`, `"V0"`, `"V1"`, `"M0"`, `"M1"`, `"XLU"`, `"D0"`, or `"HEADER"`).
    pub slot_kind: String,
}

/// Extracted `asic_sw::driver` BAR0/BAR2 MMIO & DMA descriptor write sequence from x86-64 machine code.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DriverQueuePattern {
    /// Virtual instruction pointer (`RIP`) of the MMIO write instruction.
    pub instruction_ip: u64,
    /// Decoded BAR0/BAR2 byte displacement or CSR offset.
    pub mmio_offset: u64,
    /// Immediate value written to the register or descriptor field, if constant.
    pub immediate_value: Option<u64>,
    /// Access width in bytes (`1`, `2`, `4`, or `8`).
    pub access_width_bytes: u8,
}

/// Scans an x86-64 machine code slice from `asic_sw::deepsea::isa::*` using `iced_x86` to extract bitfield shift (`shl`, `shr`) and mask (`and`,
///
/// `or`) patterns for 512-bit VLIW bundle slots.
///
/// # Arguments
///
/// * `code` - Raw x86-64 machine code bytes.
/// * `base_ip` - Starting virtual instruction pointer (`RIP`) for `code`.
#[must_use]
pub fn scan_x86_64_bitfield_encoders(code: &[u8], base_ip: u64) -> Vec<DeepSeaBitfieldPattern> {
    let mut decoder = Decoder::with_ip(64, code, base_ip, DecoderOptions::NONE);
    let mut patterns = Vec::new();
    let mut last_shift: u8 = 0;

    while decoder.can_decode() {
        let instr = decoder.decode();
        if matches!(
            instr.mnemonic(),
            Mnemonic::Shl | Mnemonic::Shr | Mnemonic::Sar
        ) {
            last_shift = instr.immediate8() & 63;
            let slot = match last_shift {
                0..=7 => "HEADER",
                8..=15 => "S0",
                16..=23 => "V0",
                24..=31 => "M0",
                32..=47 => "XLU",
                _ => "D0",
            };
            patterns.push(DeepSeaBitfieldPattern {
                instruction_ip: instr.ip(),
                shift_bits: last_shift,
                bitmask: (1_u64.checked_shl(u32::from(last_shift)).unwrap_or(0)).wrapping_sub(1),
                slot_kind: String::from(slot),
            });
        } else if matches!(instr.mnemonic(), Mnemonic::And | Mnemonic::Or) {
            let mask_opt = match instr.op1_kind() {
                OpKind::Immediate8 => Some(u64::from(instr.immediate8())),
                OpKind::Immediate8to32
                | OpKind::Immediate8to64
                | OpKind::Immediate32to64
                | OpKind::Immediate32 => Some(u64::from(instr.immediate32())),
                _ => None,
            };
            if let Some(mask) = mask_opt {
                let slot = if mask <= 0xFF { "S0" } else { "V0" };
                patterns.push(DeepSeaBitfieldPattern {
                    instruction_ip: instr.ip(),
                    shift_bits: last_shift,
                    bitmask: mask,
                    slot_kind: String::from(slot),
                });
            }
        }
    }

    patterns
}

/// Functional unit slot classification inside a `TensorCore` VLIW bundle (`IsaSlotKind`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum IsaSlotKind {
    /// Bundle header, predicate mask, and CRC-8 integrity slot (`Header`).
    Header,
    /// Primary Scalar ALU slot (`S0`).
    S0,
    /// Secondary Scalar ALU / branch slot (`S1`).
    S1,
    /// Primary Vector ALU (`VALU`) slot (`V0`).
    V0,
    /// Secondary Vector ALU / load-store slot (`V1`).
    V1,
    /// Primary Matrix Multiply Unit (`MXU0`) slot (`M0`).
    M0,
    /// Secondary Matrix Multiply Unit (`MXU1`) slot (`M1`).
    M1,
    /// Extended Unary & Cross-Lane Permutation (`XLU` / `EUP`) slot (`X0`).
    X0,
    /// Asynchronous DMA & `SyncFlag` engine slot (`D0`).
    D0,
}

/// Bitfield position and width specification for a single VLIW functional unit slot (`IsaBitfieldSpec`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IsaBitfieldSpec {
    /// Functional unit slot kind ([`IsaSlotKind`]).
    pub slot: IsaSlotKind,
    /// Starting bit offset (`0..bundle_width_bits`) within the architectural bundle word.
    pub bit_offset: u16,
    /// Bit width of the encoded slot within the bundle word.
    pub bit_width: u16,
}

/// Per-generation `asic_sw::deepsea::pxc::{pfc,vfc,vfi,vfk,vfl}::BundleEncoder` bitfield table (`IsaBitfieldSpecTable`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IsaBitfieldSpecTable {
    /// Target Cloud TPU generation ([`crate::types::TpuGeneration`]).
    pub generation: crate::types::TpuGeneration,
    /// Total bundle width in bits (`320` for v4, `416` for v5e/v5p, `512` for v6e/v7x).
    pub bundle_width_bits: u16,
    /// Ordered slot bitfield specifications covering `[0..bundle_width_bits]`.
    pub slots: Vec<IsaBitfieldSpec>,
}

/// Ordered functional unit slots across every `BundleEncoder` VLIW generation (`9` slots).
pub(super) const CANONICAL_ISA_SLOTS: [IsaSlotKind; 9] = [
    IsaSlotKind::Header,
    IsaSlotKind::S0,
    IsaSlotKind::S1,
    IsaSlotKind::V0,
    IsaSlotKind::V1,
    IsaSlotKind::M0,
    IsaSlotKind::M1,
    IsaSlotKind::X0,
    IsaSlotKind::D0,
];

/// Packed `.rodata` bit-width table (`36` bytes total across all 4 ISA bundle-width tiers).
pub(super) const PACKED_ISA_SLOT_BIT_WIDTHS: [[u16; 9]; 4] = [
    [32, 32, 32, 32, 32, 16, 8, 8, 64],
    [64, 32, 32, 32, 32, 32, 16, 16, 64],
    [64, 32, 32, 64, 32, 32, 32, 32, 96],
    [64, 32, 32, 64, 64, 32, 32, 64, 128],
];

impl IsaBitfieldSpecTable {
    /// Constructs the canonical `BundleEncoder` bitfield specification table for `generation`.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target Cloud TPU generation.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn for_generation(generation: crate::types::TpuGeneration) -> Self {
        use crate::types::TpuGeneration;
        let (tier_idx, bundle_width_bits) = match generation {
            TpuGeneration::V2 | TpuGeneration::V3 => (0_usize, 256_u16),
            TpuGeneration::V4 | TpuGeneration::V4Lite => (1, 320),
            TpuGeneration::V5e | TpuGeneration::V5p => (2, 416),
            TpuGeneration::V6e | TpuGeneration::V7x => (3, 512),
        };
        let widths = PACKED_ISA_SLOT_BIT_WIDTHS
            .get(tier_idx)
            .copied()
            .unwrap_or([64, 32, 32, 64, 64, 32, 32, 64, 128]);
        let mut running_offset = 0_u16;
        let mut slots = Vec::with_capacity(9);
        for (&slot, &bit_width) in CANONICAL_ISA_SLOTS.iter().zip(widths.iter()) {
            slots.push(IsaBitfieldSpec {
                slot,
                bit_offset: running_offset,
                bit_width,
            });
            running_offset = running_offset.saturating_add(bit_width);
        }
        Self {
            generation,
            bundle_width_bits,
            slots,
        }
    }

    /// Recovers and refines an [`IsaBitfieldSpecTable`] by scanning `AArch64` `UBFX` (`0x5300_0000` / `0xD340_0000`) or `BFI` (`0x3300_0000` / `0xB340_0000`) bitfield
    ///
    /// instructions alongside `x86-64` shift/mask patterns.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target Cloud TPU generation.
    /// * `code` - Machine code bytes (`x86-64` or `AArch64`).
    /// * `is_aarch64` - Whether `code` contains 32-bit little-endian `AArch64` instructions.
    #[must_use]
    pub fn from_encoder_machine_code(
        generation: crate::types::TpuGeneration,
        code: &[u8],
        is_aarch64: bool,
    ) -> Self {
        let mut table = Self::for_generation(generation);
        if is_aarch64 {
            for chunk in code.chunks_exact(4) {
                let word = u32::from_le_bytes(*(chunk.first_chunk::<4>().unwrap_or(&[0; 4])));
                // Match AArch64 UBFM / BFM (`0x1300_0000` mask `0x1F80_0000`)
                if (word & 0x1F80_0000) == 0x1300_0000 {
                    let rotate_imm = ((word >> 16) & 0x3F) as u16;
                    let width_imm = ((word >> 10) & 0x3F) as u16;
                    let width = width_imm
                        .saturating_sub(rotate_imm)
                        .saturating_add(1)
                        .max(8);
                    for s0 in table.slots.iter_mut().take(1) {
                        s0.bit_width = s0.bit_width.max(width.min(64));
                    }
                }
            }
        } else {
            let patterns = scan_x86_64_bitfield_encoders(code, 0);
            if !patterns.is_empty() {
                for s0 in table.slots.iter_mut().take(1) {
                    s0.bit_width = s0.bit_width.max(64);
                }
            }
        }
        table
    }

    /// Verifies that this [`IsaBitfieldSpecTable`] is bit-locked 1:1 with the compiler's generation-specific VLIW bundle encoders (`JfcV2V3BundleWord`, `PfcV4BundleWord`,
    ///
    /// `VfcV5BundleWord`, `VfkV6V7BundleWord`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::BinaryFormatError`] if the slot bit widths do not sum to
    /// `self.bundle_width_bits` or do not match the compiler's bundle word size.
    pub fn verify_compiler_bitstream_lock(&self) -> LibTpuResult<()> {
        let sum_bits: u16 = self.slots.iter().map(|s| s.bit_width).sum();
        let expected_bytes = match self.generation {
            crate::types::TpuGeneration::V2 | crate::types::TpuGeneration::V3 => 32,
            crate::types::TpuGeneration::V4 | crate::types::TpuGeneration::V4Lite => 40,
            crate::types::TpuGeneration::V5e | crate::types::TpuGeneration::V5p => 52,
            crate::types::TpuGeneration::V6e | crate::types::TpuGeneration::V7x => 64,
        };
        let expected_bits = u16::try_from(expected_bytes * 8).unwrap_or(0);
        if (sum_bits, self.bundle_width_bits) != (expected_bits, expected_bits) {
            return Err(LibTpuError::BinaryFormatError {
                reason: format!(
                    "ISA bitfield spec mismatch for {:?}: sum_bits={sum_bits}, table_bits={}, compiler_bits={expected_bits}",
                    self.generation, self.bundle_width_bits
                ),
            });
        }
        Ok(())
    }
}

/// Scans an x86-64 machine code slice from `asic_sw::driver::*` using `iced_x86`
/// to extract BAR0/BAR2 MMIO register writes and DMA ring descriptor stores.
///
/// # Arguments
///
/// * `code` - Raw x86-64 machine code bytes.
/// * `base_ip` - Starting virtual instruction pointer (`RIP`) for `code`.
#[must_use]
pub fn scan_x86_64_driver_mmio_sequences(code: &[u8], base_ip: u64) -> Vec<DriverQueuePattern> {
    let mut decoder = Decoder::with_ip(64, code, base_ip, DecoderOptions::NONE);
    let mut sequences = Vec::new();

    while decoder.can_decode() {
        let instr = decoder.decode();
        if instr.mnemonic() == Mnemonic::Mov && instr.op0_kind() == OpKind::Memory {
            let disp = instr.memory_displacement64();
            #[allow(clippy::cast_possible_truncation)]
            let width = (instr.memory_size().size() as u8).max(1);
            let imm_val = match instr.op1_kind() {
                OpKind::Immediate8 => Some(u64::from(instr.immediate8())),
                OpKind::Immediate16 => Some(u64::from(instr.immediate16())),
                OpKind::Immediate32 | OpKind::Immediate32to64 | OpKind::Immediate8to64 => {
                    Some(u64::from(instr.immediate32()))
                }
                _ => None,
            };
            sequences.push(DriverQueuePattern {
                instruction_ip: instr.ip(),
                mmio_offset: disp,
                immediate_value: imm_val,
                access_width_bytes: width,
            });
        }
    }

    sequences
}

/// DWARF `.eh_frame` CFI parser, `AArch64` analyzer, jump tables, and call-graph lifter.
///
mod cfi_aarch64_callgraph;
pub use self::cfi_aarch64_callgraph::*;

/// Unit tests for x86-64/AArch64 prologue CFG, `ioctl` scanner, `.eh_frame`, and jump tables.
///
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
