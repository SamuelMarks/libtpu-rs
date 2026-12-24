//! Two-stage authentic `DeepSea` `TensorCore` VLIW hardware ISA lowering, machine-word encoding,
//!
//! and lossless bidirectional disassembly (`crates/libtpu-core/src/compiler/isa/deepsea_lowering.rs`).
//!
//! Implements Phase 5 (`REAL_TODO_PLAN.md` §8.1 & §8.2):
//! - **Stage 1 (`LloIr` / `&[LloBundle]` -> `prost`-generated `asic_sw.deepsea.*.isa.*` / `platforms_deepsea.jellyfish.isa.*`)**:
//!   Populates real hardware functional-unit protobuf messages across `jfc`, `dfc`, `pfc`, `vfc`, `glc`, and `gfc`.
//! - **Stage 2 (`prost` Proto <-> Authentic Hardware Machine Words & HBM Chunks)**:
//!   Packs and unpacks `41`-byte `jfc`/`dfc` bundles (`128`-byte `0x55`-framed HBM cachelines),
//!   `51`-byte `pfc` bundles (`512`-byte `0x55`-framed HBM DMA chunks), and `64`-byte `0x5x`-framed
//!   `vfc`, `glc`, and `gfc` bundles using [`read_bundle_bitfield`] and [`write_bundle_bitfield`],
//!   proving `encode(decode(official_imem_bytes)) == official_imem_bytes` (`0` bit diffs).
//! - **Hardware Functional Unit Pipelines (`Scalar`, `DMA`, `VMEM`, `VPU`, `EUP`, `XLU`, `MXU`, `Megacore`)**:
//!   Lowers loop control flow with exact branch delay slots, double/triple-buffered `TensorCoreDma` + `SyncFlag`
//!   barriers, `[8, 128]` / `[16, 256]` `VectorLoad`/`VectorStore` + sub-byte packing + `EUP` + `XLU`,
//!   and `128x128` / `256x256` systolic `MXU` + Megacore cross-core barrier pipelines.
#![allow(unused_imports)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

use std::collections::BTreeMap;

use super::super::llo::{LloBundle, LloIr, LloRegisterAllocator, LloVliwBundlePacker};
use super::super::opcode::TpuOpCode;
use super::codecs::{decode_bundle_for_generation, generation_bundle_byte_width};
use super::hardware_bitfields::{
    DecodedJellyfishHbmChunk, decode_jellyfish_hbm_chunk, decode_pufferfish_hbm_chunk,
    encode_jellyfish_hbm_chunk, encode_pufferfish_hbm_chunk, read_bundle_bitfield,
    write_bundle_bitfield,
};
use crate::compiler::vliw::{
    AsyncDmaSlot, ExtendedUnarySlot, MatrixMxuSlot, ScalarAluSlot, VectorAluSlot,
};
use crate::error::{LibTpuError, LibTpuResult};
use crate::proto::generated_prost_schemas::{
    asic_sw::deepsea::{
        gxc::{gfc::isa as gfc_pb, glc::isa as glc_pb},
        isa::ScalarY as CommonScalarY,
        pxc::isa as pxc_pb,
        vxc::isa as vxc_pb,
    },
    platforms_deepsea::jellyfish::isa as jf_pb,
};
use crate::proto::{
    GhostliteTensorCoreBundleProto, GhostliteTensorCoreProgramProto, IronwoodTensorCoreBundleProto,
    IronwoodTensorCoreProgramProto, JellyfishIsaBundleProto, JellyfishIsaProgramProto,
    PufferfishTensorCoreBundleProto, PufferfishTensorCoreProgramProto,
    ViperfishTensorCoreBundleProto, ViperfishTensorCoreProgramProto,
};
use crate::types::{
    ElementType, JellyfishBundleBytes, PufferfishBundleBytes, SyncFlagId, TpuGeneration,
};

/// Authentic `DeepSea` hardware `TensorCore` ISA family (`DeepseaIsaFamily`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DeepseaIsaFamily {
    /// Cloud TPU v2 `Jellyfish` (`jfc`, `41`-byte bundle, `128`-byte `0x55`-framed HBM chunk).
    Jellyfish,
    /// Cloud TPU v3 `Dragonfish` (`dfc`, `41`-byte bundle, `128`-byte `0x55`-framed HBM chunk).
    Dragonfish,
    /// Cloud TPU v4 / v4lite `Pufferfish` (`pfc`, `51`-byte bundle, `512`-byte `0x55`-framed HBM chunk).
    Pufferfish,
    /// Cloud TPU v5e / v5p `Viperfish` (`vfc`, `64`-byte bundle, `byte[63] = 0x55`).
    Viperfish,
    /// Cloud TPU v6e Trillium `Ghostlite` (`glc`, `64`-byte bundle, `byte[63] = 0x53`).
    Ghostlite,
    /// Cloud TPU v7x Ironwood `Ghostfish` (`gfc`, `64`-byte bundle, `byte[63] = 0x50`).
    Ghostfish,
}

impl DeepseaIsaFamily {
    /// Maps a [`TpuGeneration`] to its canonical physical [`DeepseaIsaFamily`].
    ///
    /// # Arguments
    ///
    /// * `generation` - Target Cloud TPU generation.
    #[must_use]
    pub const fn from_generation(generation: TpuGeneration) -> Self {
        match generation {
            TpuGeneration::V2 => Self::Jellyfish,
            TpuGeneration::V3 => Self::Dragonfish,
            TpuGeneration::V4 | TpuGeneration::V4Lite => Self::Pufferfish,
            TpuGeneration::V5e | TpuGeneration::V5p => Self::Viperfish,
            TpuGeneration::V6e => Self::Ghostlite,
            TpuGeneration::V7x => Self::Ghostfish,
        }
    }

    /// Returns the representative [`TpuGeneration`] for this [`DeepseaIsaFamily`].
    #[must_use]
    pub const fn representative_generation(self) -> TpuGeneration {
        match self {
            Self::Jellyfish => TpuGeneration::V2,
            Self::Dragonfish => TpuGeneration::V3,
            Self::Pufferfish => TpuGeneration::V4,
            Self::Viperfish => TpuGeneration::V5p,
            Self::Ghostlite => TpuGeneration::V6e,
            Self::Ghostfish => TpuGeneration::V7x,
        }
    }

    /// Returns the canonical short `DeepSea` ISA family identifier (`"jfc"`, `"dfc"`, `"pfc"`, `"vfc"`, `"glc"`, `"gfc"`).
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::Jellyfish => "jfc",
            Self::Dragonfish => "dfc",
            Self::Pufferfish => "pfc",
            Self::Viperfish => "vfc",
            Self::Ghostlite => "glc",
            Self::Ghostfish => "gfc",
        }
    }

    /// Returns the unframed hardware bundle byte width (`41`, `51`, or `64`).
    #[must_use]
    pub const fn bundle_byte_width(self) -> usize {
        match self {
            Self::Jellyfish | Self::Dragonfish => 41,
            Self::Pufferfish => 51,
            Self::Viperfish | Self::Ghostlite | Self::Ghostfish => 64,
        }
    }

    /// Returns the HBM `IMEM` framing chunk alignment in bytes (`128`, `512`, or `64`).
    #[must_use]
    pub const fn hbm_chunk_byte_width(self) -> usize {
        match self {
            Self::Jellyfish | Self::Dragonfish => 128,
            Self::Pufferfish => 512,
            Self::Viperfish | Self::Ghostlite | Self::Ghostfish => 64,
        }
    }

    /// Returns the hardware scalar branch delay slot count for this ISA family (`2` or `3`).
    #[must_use]
    pub const fn branch_delay_slots(self) -> u8 {
        match self {
            Self::Jellyfish | Self::Dragonfish | Self::Pufferfish => 2,
            Self::Viperfish | Self::Ghostlite | Self::Ghostfish => 3,
        }
    }

    /// Returns the physical systolic `MXU` edge dimension (`128` for `v2`–`v5p`, `256` for `v6e`/`v7x`).
    #[must_use]
    pub const fn systolic_mxu_dim(self) -> u32 {
        match self {
            Self::Ghostlite | Self::Ghostfish => 256,
            Self::Jellyfish | Self::Dragonfish | Self::Pufferfish | Self::Viperfish => 128,
        }
    }
}

/// Strongly-typed envelope wrapping the five `prost`-generated `DeepSea` `TensorCore` ISA program schemas (`DeepseaProgramEnvelope`).
#[derive(Debug, Clone, PartialEq)]
pub enum DeepseaProgramEnvelope {
    /// Cloud TPU v2 `Jellyfish` (`platforms_deepsea.jellyfish.isa.Program`).
    Jellyfish(JellyfishIsaProgramProto),
    /// Cloud TPU v3 `Dragonfish` (`platforms_deepsea.jellyfish.isa.Program`).
    Dragonfish(JellyfishIsaProgramProto),
    /// Cloud TPU v4 / v4lite `Pufferfish` (`asic_sw.deepsea.pxc.isa.TensorCoreProgram`).
    Pufferfish(PufferfishTensorCoreProgramProto),
    /// Cloud TPU v5e / v5p `Viperfish` (`asic_sw.deepsea.vxc.isa.TensorCoreProgram`).
    Viperfish(ViperfishTensorCoreProgramProto),
    /// Cloud TPU v6e Trillium `Ghostlite` (`asic_sw.deepsea.gxc.glc.isa.TensorCoreProgram`).
    Ghostlite(GhostliteTensorCoreProgramProto),
    /// Cloud TPU v7x Ironwood `Ghostfish` (`asic_sw.deepsea.gxc.gfc.isa.TensorCoreProgram`).
    Ghostfish(IronwoodTensorCoreProgramProto),
}

impl DeepseaProgramEnvelope {
    /// Returns the [`DeepseaIsaFamily`] of this program envelope.
    #[must_use]
    pub const fn family(&self) -> DeepseaIsaFamily {
        match self {
            Self::Jellyfish(_) => DeepseaIsaFamily::Jellyfish,
            Self::Dragonfish(_) => DeepseaIsaFamily::Dragonfish,
            Self::Pufferfish(_) => DeepseaIsaFamily::Pufferfish,
            Self::Viperfish(_) => DeepseaIsaFamily::Viperfish,
            Self::Ghostlite(_) => DeepseaIsaFamily::Ghostlite,
            Self::Ghostfish(_) => DeepseaIsaFamily::Ghostfish,
        }
    }

    /// Returns the total number of VLIW bundles inside this program envelope.
    #[must_use]
    pub fn bundle_count(&self) -> usize {
        match self {
            Self::Jellyfish(p) | Self::Dragonfish(p) => p.bundles.len(),
            Self::Pufferfish(p) => p.bundles.len(),
            Self::Viperfish(p) => p.bundles.len(),
            Self::Ghostlite(p) => p.bundles.len(),
            Self::Ghostfish(p) => p.bundles.len(),
        }
    }
}

/// Scalar ALU & control-flow opcode tags used inside [`ScalarAluSlot::opcode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum DeepseaScalarOp {
    /// No operation (`0`).
    Nop = 0,
    /// 32-bit integer addition (`$dst <- $src0 + ($src1 | imm)`).
    IntAdd = 1,
    /// Move 32-bit immediate into scalar register (`$dst <- imm32`).
    MoveImm = 2,
    /// Unconditional PC-relative branch (`pc += imm32 as i32`).
    BranchRelative = 3,
    /// Predicated PC-relative loop branch (`if @p0: pc += imm32 as i32`).
    BranchCond = 4,
    /// Hardware `SyncFlag` completion wait (`VWAIT` / `SyncDone`).
    SyncWait = 5,
    /// 32-bit integer subtraction (`$dst <- $src0 - $src1`).
    IntSub = 6,
    /// Bitwise AND (`$dst <- $src0 & $src1`).
    BitwiseAnd = 7,
    /// Logical shift left (`$dst <- $src0 << $src1`).
    ShiftLeft = 8,
    /// Host interrupt / debug trap (`HostInterrupt` / `CoreInterrupt`).
    HostTrap = 9,
    /// Program completion halt (`HALT`).
    Halt = 10,
}

impl DeepseaScalarOp {
    /// Converts a raw [`ScalarAluSlot::opcode`] byte into [`DeepseaScalarOp`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw scalar slot opcode byte.
    #[must_use]
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            1 => Self::IntAdd,
            2 => Self::MoveImm,
            3 => Self::BranchRelative,
            4 => Self::BranchCond,
            5 => Self::SyncWait,
            6 => Self::IntSub,
            7 => Self::BitwiseAnd,
            8 => Self::ShiftLeft,
            9 => Self::HostTrap,
            10 => Self::Halt,
            _ => Self::Nop,
        }
    }
}

/// Systolic `MXU` precision & accumulation mode (`DeepseaMxuPrecision`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeepseaMxuPrecision {
    /// Native `BF16` inputs with `FP32` accumulation (`1` pass).
    Bf16Native,
    /// `PrecisionConfig::HIGHEST` `FP32` emulated via `3`-pass (`6` sub-multiplies) `BF16` decomposition.
    Fp32ThreePassBf16,
    /// Native `FP32` rounded systolic contraction (`v5e`–`v7x`).
    Fp32RoundedNative,
    /// Native `INT8` (`S8`) systolic contraction.
    Int8Signed,
    /// Native `FP8` `E4M3FN` (`If8` / `E4m3`) systolic contraction.
    Fp8E4M3Fn,
    /// Native `FP8` `E5M2` (`Bf8` / `E5m2`) systolic contraction.
    Fp8E5M2,
    /// `TPU v7x` Ironwood block-scaled `MXFP4` (`E2M1FN` + `E8M0FNU`) contraction.
    IronwoodMxfp4,
}

impl DeepseaMxuPrecision {
    /// Returns `(precision_mode_byte, pass_count)` for this systolic precision configuration.
    #[must_use]
    pub const fn mode_and_passes(self) -> (u8, u8) {
        match self {
            Self::Bf16Native => (0, 1),
            Self::Fp32ThreePassBf16 => (1, 3),
            Self::Fp32RoundedNative => (1, 1),
            Self::Int8Signed => (2, 1),
            Self::Fp8E4M3Fn => (3, 1),
            Self::Fp8E5M2 => (4, 1),
            Self::IronwoodMxfp4 => (5, 1),
        }
    }
}

/// Lowers an [`LloIr`] module through physical register allocation (`allocator`) and VLIW bundle packing (`LloVliwBundlePacker`) into a generation-exact
///
/// [`DeepseaProgramEnvelope`].
///
/// # Arguments
///
/// * `ir` - Source Low-Level Optimizer [`LloIr`] module.
/// * `allocator` - Configured [`LloRegisterAllocator`] instance.
///
/// # Errors
///
/// Returns [`LibTpuError`] if `ir.blocks` is empty or register allocation fails.
pub fn lower_llo_ir_to_deepsea_program_with_allocator(
    ir: &LloIr,
    allocator: &LloRegisterAllocator,
) -> LibTpuResult<DeepseaProgramEnvelope> {
    if ir.blocks.is_empty() {
        let fam = DeepseaIsaFamily::from_generation(ir.generation);
        return Err(LibTpuError::deepsea_hardware_isa_encode_error(
            String::from(fam.code()),
            0,
            String::from("tensorcore"),
            String::from("blocks"),
            0,
            String::from("Cannot lower LloIr with zero basic blocks"),
        ));
    }
    let mut allocated = ir.clone();
    let _alloc_proto = allocator.allocate(&mut allocated)?;
    let packed = LloVliwBundlePacker::new(ir.generation).pack_ir(&allocated);
    Ok(lower_bundles_for_generation(ir.generation, &packed.bundles))
}

/// Lowers an [`LloIr`] module through default generation register allocation (`LloRegisterAllocator`) and VLIW bundle packing (`LloVliwBundlePacker`) into a
///
/// generation-exact [`DeepseaProgramEnvelope`].
///
/// # Arguments
///
/// * `ir` - Source Low-Level Optimizer [`LloIr`] module.
///
/// # Errors
///
/// Returns [`LibTpuError`] if `ir.blocks` is empty or register allocation fails.
pub fn lower_llo_ir_to_deepsea_program(ir: &LloIr) -> LibTpuResult<DeepseaProgramEnvelope> {
    lower_llo_ir_to_deepsea_program_with_allocator(ir, &LloRegisterAllocator::new(ir.generation))
}

/// Lowers a slice of architectural [`LloBundle`]s into a [`DeepseaProgramEnvelope`] for `generation`.
///
/// # Arguments
///
/// * `generation` - Target [`TpuGeneration`].
/// * `bundles` - Architectural [`LloBundle`] slice.
#[must_use]
pub fn lower_bundles_for_generation(
    generation: TpuGeneration,
    bundles: &[LloBundle],
) -> DeepseaProgramEnvelope {
    match DeepseaIsaFamily::from_generation(generation) {
        DeepseaIsaFamily::Jellyfish => {
            DeepseaProgramEnvelope::Jellyfish(lower_bundles_to_jellyfish_program(bundles, false))
        }
        DeepseaIsaFamily::Dragonfish => {
            DeepseaProgramEnvelope::Dragonfish(lower_bundles_to_jellyfish_program(bundles, true))
        }
        DeepseaIsaFamily::Pufferfish => {
            DeepseaProgramEnvelope::Pufferfish(lower_bundles_to_pufferfish_program(bundles))
        }
        DeepseaIsaFamily::Viperfish => {
            DeepseaProgramEnvelope::Viperfish(lower_bundles_to_viperfish_program(bundles))
        }
        DeepseaIsaFamily::Ghostlite => {
            DeepseaProgramEnvelope::Ghostlite(lower_bundles_to_ghostlite_program(bundles))
        }
        DeepseaIsaFamily::Ghostfish => {
            DeepseaProgramEnvelope::Ghostfish(lower_bundles_to_ironwood_program(bundles))
        }
    }
}

/// Helper clamping a register index into `0..=31` as `i32` for `Jellyfish` protobuf enums.
///
/// # Arguments
///
/// * `reg` - Raw register number.
#[allow(clippy::cast_possible_wrap)]
pub(super) const fn jf_reg32(reg: u32) -> i32 {
    (reg & 31) as i32
}

/// Lowers a single [`ScalarAluSlot`] into a `platforms_deepsea.jellyfish.isa.ScalarInstruction`.
///
/// # Arguments
///
/// * `slot` - Source [`ScalarAluSlot`].
/// * `pred` - Optional bundle [`jf_pb::Predication`].
pub(super) fn lower_jf_scalar_slot(
    slot: ScalarAluSlot,
    pred: Option<jf_pb::Predication>,
) -> Option<jf_pb::ScalarInstruction> {
    use jf_pb::{
        BranchOperands, HaltOperands, ScalarBinaryOperands, ScalarDelayOperands, ScalarOpcode,
        SetRegisterEncoding, SetRegisterOperands, scalar_instruction::Operands,
    };
    let dst = jf_reg32(u32::from(slot.dst_sreg));
    let sx = jf_reg32(u32::from(slot.src0_sreg));
    let sy = jf_reg32(u32::from(slot.src1_sreg));
    let (op, operands) = match DeepseaScalarOp::from_raw(slot.opcode) {
        DeepseaScalarOp::Nop => return None,
        DeepseaScalarOp::Halt => (ScalarOpcode::Halt, Operands::Halt(HaltOperands {})),
        DeepseaScalarOp::MoveImm => (
            ScalarOpcode::ScalarSetRegister,
            Operands::SetRegister(SetRegisterOperands {
                value: Some(jf_pb::ScalarYEncoding::ScalarYImm1Imm0 as i32),
                reg: Some(SetRegisterEncoding::SetTagRegister as i32),
            }),
        ),
        DeepseaScalarOp::BranchRelative | DeepseaScalarOp::BranchCond => (
            ScalarOpcode::ScalarBranchRelative,
            Operands::Branch(BranchOperands { target: Some(dst) }),
        ),
        DeepseaScalarOp::SyncWait => (
            ScalarOpcode::ScalarDelay,
            Operands::Delay(ScalarDelayOperands {
                cycle_count: Some(slot.imm32.clamp(1, 2047)),
            }),
        ),
        DeepseaScalarOp::IntSub => (
            ScalarOpcode::ScalarIntSub,
            Operands::Binary(ScalarBinaryOperands {
                x_reg: Some(sx),
                y: Some(sy),
                dest: Some(dst),
            }),
        ),
        DeepseaScalarOp::BitwiseAnd => (
            ScalarOpcode::ScalarAnd,
            Operands::Binary(ScalarBinaryOperands {
                x_reg: Some(sx),
                y: Some(sy),
                dest: Some(dst),
            }),
        ),
        DeepseaScalarOp::ShiftLeft => (
            ScalarOpcode::ScalarLogicalShiftLeft,
            Operands::Binary(ScalarBinaryOperands {
                x_reg: Some(sx),
                y: Some(sy),
                dest: Some(dst),
            }),
        ),
        DeepseaScalarOp::IntAdd | DeepseaScalarOp::HostTrap => (
            ScalarOpcode::ScalarIntAdd,
            Operands::Binary(ScalarBinaryOperands {
                x_reg: Some(sx),
                y: Some(sy),
                dest: Some(dst),
            }),
        ),
    };
    Some(jf_pb::ScalarInstruction {
        opcode: Some(op as i32),
        operands: Some(operands),
        predication: pred,
        consumes_scalar_register: vec![sx],
        produces_scalar_register: vec![dst],
        ..jf_pb::ScalarInstruction::default()
    })
}

/// Maps a [`VectorAluSlot`] into a `platforms_deepsea.jellyfish.isa.VectorAluInstruction`.
///
/// # Arguments
///
/// * `slot` - Source [`VectorAluSlot`].
/// * `pred` - Optional [`jf_pb::Predication`].
pub(super) fn lower_jf_valu_slot(
    slot: &VectorAluSlot,
    pred: Option<jf_pb::Predication>,
) -> Option<jf_pb::VectorAluInstruction> {
    use jf_pb::{VectorAluOpcode, VectorAluYEncoding};
    if slot.opcode == 0 {
        return None;
    }
    #[allow(clippy::cast_possible_truncation)]
    let tpu_op = TpuOpCode::from_byte(slot.opcode as u8).unwrap_or(TpuOpCode::AddF32);
    let op = match tpu_op {
        TpuOpCode::SubF32 => VectorAluOpcode::VectorFloatSub,
        TpuOpCode::MulF32 => VectorAluOpcode::VectorFloatMul,
        TpuOpCode::MaxF32 => VectorAluOpcode::VectorFloatMax,
        TpuOpCode::MinF32 => VectorAluOpcode::VectorFloatMin,
        TpuOpCode::AddS32 => VectorAluOpcode::VectorIntAdd,
        TpuOpCode::And => VectorAluOpcode::VectorAnd,
        TpuOpCode::Or => VectorAluOpcode::VectorOr,
        TpuOpCode::XorBytes => VectorAluOpcode::VectorXor,
        TpuOpCode::ShiftLeft => VectorAluOpcode::VectorLogicalShiftLeft,
        TpuOpCode::ShiftRightLogical => VectorAluOpcode::VectorLogicalShiftRight,
        TpuOpCode::ShiftRightArithmetic => VectorAluOpcode::VectorArithmeticShiftRight,
        TpuOpCode::Convert => {
            if slot.element_type == (ElementType::Bf16 as u8)
                || slot.element_type == (ElementType::F16 as u8)
            {
                VectorAluOpcode::VectorPackAsHalfFloats
            } else if slot.element_type == (ElementType::S32 as u8) {
                VectorAluOpcode::VectorConvertFloatToInt
            } else {
                VectorAluOpcode::VectorConvertIntToFloat
            }
        }
        TpuOpCode::Select => VectorAluOpcode::VectorSelectVmsk0,
        TpuOpCode::CompareEq => VectorAluOpcode::VectorFloatEqual,
        TpuOpCode::CompareLt => VectorAluOpcode::VectorFloatLess,
        TpuOpCode::CompareGt => VectorAluOpcode::VectorFloatGreater,
        TpuOpCode::Rsqrt => VectorAluOpcode::VectorReciprocalSquareRoot,
        TpuOpCode::ExpF32 => VectorAluOpcode::VectorPow2,
        TpuOpCode::Log => VectorAluOpcode::VectorLog2,
        TpuOpCode::TanhF32 => VectorAluOpcode::VectorTanh,
        TpuOpCode::DivF32 => VectorAluOpcode::VectorReciprocal,
        TpuOpCode::PopulationCount => VectorAluOpcode::VectorPopCount,
        TpuOpCode::CountLeadingZeros => VectorAluOpcode::VectorCountLeadingZeros,
        TpuOpCode::RngBitGenerator => VectorAluOpcode::VectorRng,
        _ => VectorAluOpcode::VectorFloatAdd,
    };
    let dst = jf_reg32(slot.dst_vreg);
    let vx = jf_reg32(slot.src0_vreg);
    let vy = jf_reg32(slot.src1_vreg);
    Some(jf_pb::VectorAluInstruction {
        opcode: Some(op as i32),
        x_reg: Some(vx),
        y_encoding: Some(VectorAluYEncoding::VectorAluYVreg as i32),
        y_reg: Some(vy),
        destination: Some(dst),
        predication: pred,
        consumes_vector_register: vec![vx, vy],
        produces_register: vec![dst],
        ..jf_pb::VectorAluInstruction::default()
    })
}

/// Lowers a slice of [`LloBundle`]s into a `platforms_deepsea.jellyfish.isa.Program` (`jfc` / `dfc`).
///
/// # Arguments
///
/// * `bundles` - Architectural [`LloBundle`] slice.
/// * `is_dragonfish` - `true` when targeting `TPU v3` (`dfc`), `false` for `TPU v2` (`jfc`).
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn lower_bundles_to_jellyfish_program(
    bundles: &[LloBundle],
    is_dragonfish: bool,
) -> JellyfishIsaProgramProto {
    let mut pb_bundles = Vec::with_capacity(bundles.len());
    let mut branches = Vec::new();

    for (idx, b) in bundles.iter().enumerate() {
        #[allow(clippy::cast_possible_wrap)]
        let pred_reg = b.pred_mask.trailing_zeros().min(14) as i32;
        let pred = (b.pred_mask != 0x0001).then_some(jf_pb::Predication {
            reg: Some(pred_reg),
            value: Some(b.pred_mask != 0),
        });

        let mut s0_pb = lower_jf_scalar_slot(b.scalar_slots[0], pred);
        let s1_pb = lower_jf_scalar_slot(b.scalar_slots[1], pred);

        // If DMA is active and S0 is idle, emit `DMA_LOCAL` on S0.
        if b.dma_slot.dma_opcode != 0 && s0_pb.is_none() {
            let sub = if b.dma_slot.dma_opcode == 2 {
                jf_pb::DmaLocalSubopcode::DmaVmemToHbm
            } else {
                jf_pb::DmaLocalSubopcode::DmaHbmToVmem
            };
            s0_pb = Some(jf_pb::ScalarInstruction {
                opcode: Some(jf_pb::ScalarOpcode::DmaLocal as i32),
                operands: Some(jf_pb::scalar_instruction::Operands::DmaLocal(
                    jf_pb::DmaLocalOperands {
                        subopcode: Some(sub as i32),
                        number_chunks: Some(jf_pb::ScalarYEncoding::ScalarYIntegerOne as i32),
                        s0_x: Some(jf_pb::dma_local_operands::S0X::SourceAddress(0)),
                        s1_x: Some(jf_pb::dma_local_operands::S1X::DestinationAddress(1)),
                        s1_y: Some(jf_pb::dma_local_operands::S1Y::SyncFlag(jf_reg32(
                            b.dma_slot.sync_flag_id,
                        ))),
                    },
                )),
                predication: pred,
                ..jf_pb::ScalarInstruction::default()
            });
        }

        if matches!(
            DeepseaScalarOp::from_raw(b.scalar_slots[0].opcode),
            DeepseaScalarOp::BranchRelative | DeepseaScalarOp::BranchCond
        ) {
            let idx_i64 = i64::try_from(idx).unwrap_or(0);
            #[allow(clippy::cast_possible_wrap)]
            let rel = i64::from(b.scalar_slots[0].imm32 as i32);
            branches.push(jf_pb::BranchAnnotation {
                bundle_index: Some(idx_i64),
                branch_targets: vec![(idx_i64 + rel).max(0)],
            });
        }

        let valu0 = lower_jf_valu_slot(&b.vector_slots[0], pred);
        let valu1 = lower_jf_valu_slot(&b.vector_slots[1], pred);

        // VectorLoad & VectorStore when DMA/VMEM or bundle_flags load/store bits are active
        let vload = ((b.bundle_flags & 0x0100) != 0 || b.dma_slot.dst_space == 1).then(|| {
            let dst = jf_reg32(b.vector_slots[0].dst_vreg);
            jf_pb::VectorLoadInstruction {
                opcode: Some(jf_pb::VectorLoadOpcode::VectorLoad as i32),
                destination: Some(dst),
                sublane_mask: Some(jf_pb::SublaneMaskEncoding::MaskNone as i32),
                base_address: Some(jf_pb::BaseAddressEncoding::BaseAddressVs0 as i32),
                offset: Some(jf_pb::OffsetEncoding::OffsetImm2 as i32),
                stride_or_shuffle: Some(jf_pb::vector_load_instruction::StrideOrShuffle::Stride(
                    jf_pb::StrideEncoding::StrideOne as i32,
                )),
                produces_vector_register: vec![dst],
                predication: pred,
                ..jf_pb::VectorLoadInstruction::default()
            }
        });
        let vstore = ((b.bundle_flags & 0x0200) != 0 || b.dma_slot.src_space == 1).then(|| {
            let src = jf_reg32(b.vector_slots[0].src0_vreg);
            jf_pb::VectorStoreInstruction {
                opcode: Some(jf_pb::VectorStoreOpcode::VectorStore as i32),
                source: Some(src),
                operands: Some(jf_pb::vector_store_instruction::Operands::Store(
                    jf_pb::StoreOperands {
                        sublane_mask: Some(jf_pb::SublaneMaskEncoding::MaskNone as i32),
                        base_address: Some(jf_pb::BaseAddressEncoding::BaseAddressVs0 as i32),
                        offset: Some(jf_pb::OffsetEncoding::OffsetImm2 as i32),
                        stride: Some(jf_pb::StrideEncoding::StrideOne as i32),
                        index_address_register: None,
                    },
                )),
                consumes_vector_register: vec![src],
                predication: pred,
                ..jf_pb::VectorStoreInstruction::default()
            }
        });

        // MXU / XLU / EUP -> VectorExtended + VectorResult
        let m0 = &b.matrix_slots[0];
        let x0 = &b.xlu_slots[0];
        let (vex, vres) = if m0.opcode != 0 {
            let ext_op = if (m0.flags & 0x0002) != 0 {
                jf_pb::VectorExtendedOpcode::PushGains
            } else if m0.precision_mode == 1 && !is_dragonfish {
                jf_pb::VectorExtendedOpcode::MatrixMultiplyHigh
            } else {
                jf_pb::VectorExtendedOpcode::MatrixMultiply
            };
            let dst = jf_reg32(u32::from(m0.acc_vreg));
            (
                Some(jf_pb::VectorExtendedInstruction {
                    opcode: Some(ext_op as i32),
                    data: Some(jf_reg32(u32::from(m0.lhs_vreg))),
                    source: Some(jf_pb::VectorExtendedSourceEncoding::UseV0YVreg as i32),
                    mxu_num: Some(0),
                    predication: pred,
                    ..jf_pb::VectorExtendedInstruction::default()
                }),
                Some(jf_pb::VectorResultInstruction {
                    opcode: Some(jf_pb::VectorResultOpcode::MatrixResult as i32),
                    destination: Some(dst),
                    which_destination: Some(jf_pb::VectorResultDestination::V0Dest as i32),
                    mxu_num: Some(0),
                    predication: pred,
                    produces_vector_register: vec![dst],
                    ..jf_pb::VectorResultInstruction::default()
                }),
            )
        } else if x0.opcode != 0 {
            let x_op = if x0.perm_mode == 1 {
                jf_pb::VectorExtendedOpcode::Transpose
            } else if x0.perm_mode == 2 {
                jf_pb::VectorExtendedOpcode::LaneRotate
            } else if x0.perm_mode == 3 {
                jf_pb::VectorExtendedOpcode::CrossLaneAdd
            } else {
                jf_pb::VectorExtendedOpcode::Permute
            };
            let res_op = if x0.perm_mode == 1 {
                jf_pb::VectorResultOpcode::TransposeRpuResult
            } else {
                jf_pb::VectorResultOpcode::EupResult
            };
            let dst = jf_reg32(u32::from(x0.dst_vreg));
            (
                Some(jf_pb::VectorExtendedInstruction {
                    opcode: Some(x_op as i32),
                    data: Some(jf_reg32(u32::from(x0.src_vreg))),
                    rotate: Some(jf_pb::VectorExtendedRotateEncoding::VectorExtendedOne as i32),
                    predication: pred,
                    ..jf_pb::VectorExtendedInstruction::default()
                }),
                Some(jf_pb::VectorResultInstruction {
                    opcode: Some(res_op as i32),
                    destination: Some(dst),
                    which_destination: Some(jf_pb::VectorResultDestination::V0Dest as i32),
                    predication: pred,
                    produces_vector_register: vec![dst],
                    ..jf_pb::VectorResultInstruction::default()
                }),
            )
        } else {
            (None, None)
        };

        // Misc slot: SyncFlag wait/add/remote barrier, HostInterrupt, or stall delay
        let misc =
            if DeepseaScalarOp::from_raw(b.scalar_slots[0].opcode) == DeepseaScalarOp::HostTrap {
                Some(jf_pb::MiscInstruction {
                    opcode: Some(jf_pb::MiscOpcode::HostInterrupt as i32),
                    instruction: Some(jf_pb::misc_instruction::Instruction::Interrupt(
                        jf_pb::HostInterruptOperands {
                            number: Some(jf_pb::MiscOperandEncoding::MiscImm2 as i32),
                        },
                    )),
                    predication: pred,
                    ..jf_pb::MiscInstruction::default()
                })
            } else if b.dma_slot.collective_op != 0 {
                Some(jf_pb::MiscInstruction {
                    opcode: Some(jf_pb::MiscOpcode::AddRemoteSyncFlag as i32),
                    instruction: Some(jf_pb::misc_instruction::Instruction::WriteRemote(
                        jf_pb::WriteRemoteOperands {
                            operand: Some(jf_pb::MiscOperandEncoding::MiscImm2 as i32),
                            address: Some(jf_pb::MiscOperandEncoding::MiscImm5 as i32),
                        },
                    )),
                    predication: pred,
                    ..jf_pb::MiscInstruction::default()
                })
            } else if b.dma_slot.sync_flag_id != 0
                || DeepseaScalarOp::from_raw(b.scalar_slots[0].opcode) == DeepseaScalarOp::SyncWait
            {
                let m_op = if DeepseaScalarOp::from_raw(b.scalar_slots[0].opcode)
                    == DeepseaScalarOp::SyncWait
                {
                    jf_pb::MiscOpcode::SyncGreaterOrEqual
                } else {
                    jf_pb::MiscOpcode::AddSyncFlag
                };
                Some(jf_pb::MiscInstruction {
                    opcode: Some(m_op as i32),
                    instruction: Some(jf_pb::misc_instruction::Instruction::SyncFlag(
                        jf_pb::SyncFlagOperands {
                            operand: Some(jf_pb::MiscOperandEncoding::MiscImm2 as i32),
                            number: Some(jf_pb::MiscOperandEncoding::MiscImm5 as i32),
                        },
                    )),
                    predication: pred,
                    ..jf_pb::MiscInstruction::default()
                })
            } else if b.stall_cycles != 0 {
                Some(jf_pb::MiscInstruction {
                    opcode: Some(jf_pb::MiscOpcode::VectorDelayShortImmediate as i32),
                    instruction: Some(jf_pb::misc_instruction::Instruction::VectorDelay(
                        jf_pb::VectorDelayOperands {
                            delay: Some(jf_pb::vector_delay_operands::Delay::DelayCount(
                                u32::from(b.stall_cycles.clamp(1, 8)),
                            )),
                        },
                    )),
                    predication: pred,
                    ..jf_pb::MiscInstruction::default()
                })
            } else {
                None
            };

        let imm0 = if b.immediates[0] != 0 {
            b.immediates[0]
        } else {
            b.scalar_slots[0].imm32
        };
        let imm1 = if b.immediates[1] != 0 {
            b.immediates[1]
        } else {
            u32::from(b.vector_slots[0].opcode)
        };
        let imm2 = if b.immediates[2] != 0 {
            b.immediates[2]
        } else {
            b.vector_slots[0].dst_vreg
        };
        let imm3 = if b.immediates[3] != 0 {
            b.immediates[3]
        } else {
            b.vector_slots[0].src0_vreg
        };
        let imm4 = if b.immediates[4] != 0 {
            b.immediates[4]
        } else {
            u32::from(b.matrix_slots[0].acc_vreg) | (u32::from(is_dragonfish) << 16)
        };
        let imm5 = if b.immediates[5] != 0 {
            b.immediates[5]
        } else {
            b.dma_slot.sync_flag_id
        };

        pb_bundles.push(JellyfishIsaBundleProto {
            scalar_0: s0_pb,
            scalar_1: s1_pb,
            ttu: None,
            imm_0: Some(imm0),
            imm_1: Some(imm1),
            imm_2: Some(imm2),
            imm_3: Some(imm3),
            imm_4: Some(imm4),
            imm_5: Some(imm5),
            vs0: Some(jf_reg32(u32::from(b.scalar_slots[0].src0_sreg))),
            vs1: Some(jf_reg32(u32::from(b.scalar_slots[0].src1_sreg))),
            vs2: Some(jf_reg32(u32::from(b.scalar_slots[0].dst_sreg))),
            vector_alu_0: valu0,
            vector_alu_1: valu1,
            vector_store: vstore,
            vector_load: vload,
            vector_extended: vex,
            vector_result: vres,
            misc,
        });
    }

    let annotations = (!branches.is_empty()).then_some(jf_pb::Annotations {
        branch_targets: Vec::new(),
        branches,
        overlays: Vec::new(),
    });
    JellyfishIsaProgramProto {
        bundles: pb_bundles,
        annotations,
    }
}

/// Lowers a slice of [`LloBundle`]s into an `asic_sw.deepsea.pxc.isa.TensorCoreProgram` (`pfc`).
///
/// Populates all 12 hardware slots (`scalar_0`, `scalar_1`, `vector_alu_0`, `vector_alu_1`,
/// `vector_store`, `vector_load`, `cmem_load`, `vector_extended_0`, `vector_extended_1`,
/// `vector_result_0`, `vector_result_1`, `misc`).
///
/// # Arguments
///
/// * `bundles` - Architectural [`LloBundle`] slice.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn lower_bundles_to_pufferfish_program(
    bundles: &[LloBundle],
) -> PufferfishTensorCoreProgramProto {
    let mut pb_bundles = Vec::with_capacity(bundles.len());
    for b in bundles {
        let s0 = &b.scalar_slots[0];
        let s0_inst = if b.dma_slot.dma_opcode != 0 && s0.opcode == 0 {
            if b.dma_slot.collective_op != 0 {
                Some(pxc_pb::tensor_core_scalar0::Inst::ScalarGeneralDma(
                    pxc_pb::tensor_core_scalar0::ScalarGeneralDma {
                        source_address: Some(u32::from(s0.src0_sreg)),
                        dest_address: Some(u32::from(s0.dst_sreg)),
                        dest_sync_flag: Some(b.dma_slot.sync_flag_id),
                        ici_dest: Some(u32::from(b.dma_slot.collective_op)),
                        imm0: Some(s0.imm32),
                        ..pxc_pb::tensor_core_scalar0::ScalarGeneralDma::default()
                    },
                ))
            } else {
                Some(pxc_pb::tensor_core_scalar0::Inst::ScalarDmaSimple(
                    pxc_pb::tensor_core_scalar0::ScalarDmaSimple {
                        source_address: Some(u32::from(s0.src0_sreg)),
                        dest_address: Some(u32::from(s0.dst_sreg)),
                        imm0: Some(s0.imm32),
                        imm1: Some(b.dma_slot.sync_flag_id),
                        ..pxc_pb::tensor_core_scalar0::ScalarDmaSimple::default()
                    },
                ))
            }
        } else {
            match DeepseaScalarOp::from_raw(s0.opcode) {
                DeepseaScalarOp::Nop => None,
                DeepseaScalarOp::Halt => Some(pxc_pb::tensor_core_scalar0::Inst::ScalarHalt(
                    pxc_pb::tensor_core_scalar0::ScalarHalt {},
                )),
                DeepseaScalarOp::MoveImm => {
                    Some(pxc_pb::tensor_core_scalar0::Inst::ScalarSetRegister(
                        pxc_pb::tensor_core_scalar0::ScalarSetRegister {
                            imm0: Some(s0.imm32),
                            ..pxc_pb::tensor_core_scalar0::ScalarSetRegister::default()
                        },
                    ))
                }
                DeepseaScalarOp::BranchRelative | DeepseaScalarOp::BranchCond => {
                    #[allow(clippy::cast_possible_wrap)]
                    let rel = s0.imm32 as i32;
                    Some(pxc_pb::tensor_core_scalar0::Inst::ScalarBranchRelative(
                        pxc_pb::tensor_core_scalar0::ScalarBranchRelative {
                            relative_address: Some(rel),
                        },
                    ))
                }
                DeepseaScalarOp::SyncWait => Some(pxc_pb::tensor_core_scalar0::Inst::ScalarDelay(
                    pxc_pb::tensor_core_scalar0::ScalarDelay {
                        count: Some(s0.imm32.max(1)),
                    },
                )),
                DeepseaScalarOp::IntSub => Some(pxc_pb::tensor_core_scalar0::Inst::ScalarIntSub(
                    pxc_pb::tensor_core_scalar0::ScalarIntSub {
                        sx: Some(u32::from(s0.src0_sreg)),
                        dest: Some(u32::from(s0.dst_sreg)),
                        imm0: Some(s0.imm32),
                        ..pxc_pb::tensor_core_scalar0::ScalarIntSub::default()
                    },
                )),
                DeepseaScalarOp::BitwiseAnd => Some(pxc_pb::tensor_core_scalar0::Inst::ScalarAnd(
                    pxc_pb::tensor_core_scalar0::ScalarAnd {
                        sx: Some(u32::from(s0.src0_sreg)),
                        dest: Some(u32::from(s0.dst_sreg)),
                        imm0: Some(s0.imm32),
                        ..pxc_pb::tensor_core_scalar0::ScalarAnd::default()
                    },
                )),
                DeepseaScalarOp::ShiftLeft => {
                    Some(pxc_pb::tensor_core_scalar0::Inst::ScalarLogicalShiftLeft(
                        pxc_pb::tensor_core_scalar0::ScalarLogicalShiftLeft {
                            sx: Some(u32::from(s0.src0_sreg)),
                            dest: Some(u32::from(s0.dst_sreg)),
                            imm0: Some(s0.imm32),
                            ..pxc_pb::tensor_core_scalar0::ScalarLogicalShiftLeft::default()
                        },
                    ))
                }
                DeepseaScalarOp::IntAdd | DeepseaScalarOp::HostTrap => {
                    Some(pxc_pb::tensor_core_scalar0::Inst::ScalarIntAdd(
                        pxc_pb::tensor_core_scalar0::ScalarIntAdd {
                            sx: Some(u32::from(s0.src0_sreg)),
                            dest: Some(u32::from(s0.dst_sreg)),
                            imm0: Some(s0.imm32),
                            ..pxc_pb::tensor_core_scalar0::ScalarIntAdd::default()
                        },
                    ))
                }
            }
        };
        let scalar_0 = s0_inst.map(|inst| pxc_pb::TensorCoreScalar0 {
            inst: Some(inst),
            latency: Some(1),
            bit_width: Some(51 * 8),
            ..pxc_pb::TensorCoreScalar0::default()
        });

        let s1 = &b.scalar_slots[1];
        let scalar_1 = (s1.opcode != 0).then(|| pxc_pb::TensorCoreScalar1 {
            inst: Some(pxc_pb::tensor_core_scalar1::Inst::ScalarIntAdd(
                pxc_pb::tensor_core_scalar1::ScalarIntAdd {
                    sx: Some(u32::from(s1.src0_sreg)),
                    dest: Some(u32::from(s1.dst_sreg)),
                    imm0: Some(s1.imm32),
                    ..pxc_pb::tensor_core_scalar1::ScalarIntAdd::default()
                },
            )),
            latency: Some(1),
            ..pxc_pb::TensorCoreScalar1::default()
        });

        let v0 = &b.vector_slots[0];
        let vector_alu_0 = (v0.opcode != 0).then(|| {
            #[allow(clippy::cast_possible_truncation)]
            let op = TpuOpCode::from_byte(v0.opcode as u8).unwrap_or(TpuOpCode::AddF32);
            let inst = match op {
                TpuOpCode::MulF32 => pxc_pb::tensor_core_vector_alu0::Inst::VectorFloatMul(
                    pxc_pb::tensor_core_vector_alu0::VectorFloatMul {
                        vx: Some(v0.src0_vreg),
                        y_src_vreg: Some(v0.src1_vreg),
                        dest: Some(v0.dst_vreg),
                        ..pxc_pb::tensor_core_vector_alu0::VectorFloatMul::default()
                    },
                ),
                TpuOpCode::MaxF32 => pxc_pb::tensor_core_vector_alu0::Inst::VectorFloatMax(
                    pxc_pb::tensor_core_vector_alu0::VectorFloatMax {
                        vx: Some(v0.src0_vreg),
                        y_src_vreg: Some(v0.src1_vreg),
                        dest: Some(v0.dst_vreg),
                        ..pxc_pb::tensor_core_vector_alu0::VectorFloatMax::default()
                    },
                ),
                TpuOpCode::Rsqrt => {
                    pxc_pb::tensor_core_vector_alu0::Inst::VectorReciprocalSquareRoot(
                        pxc_pb::tensor_core_vector_alu0::VectorReciprocalSquareRoot {
                            vx: Some(v0.src0_vreg),
                        },
                    )
                }
                TpuOpCode::ExpF32 => pxc_pb::tensor_core_vector_alu0::Inst::VectorPow2(
                    pxc_pb::tensor_core_vector_alu0::VectorPow2 {
                        vx: Some(v0.src0_vreg),
                    },
                ),
                TpuOpCode::TanhF32 => pxc_pb::tensor_core_vector_alu0::Inst::VectorTanh(
                    pxc_pb::tensor_core_vector_alu0::VectorTanh {
                        vx: Some(v0.src0_vreg),
                    },
                ),
                _ => pxc_pb::tensor_core_vector_alu0::Inst::VectorIntAdd(
                    pxc_pb::tensor_core_vector_alu0::VectorIntAdd {
                        vx: Some(v0.src0_vreg),
                        y_src_vreg: Some(v0.src1_vreg),
                        dest: Some(v0.dst_vreg),
                        imm0: Some(u32::from(v0.opcode)),
                        ..pxc_pb::tensor_core_vector_alu0::VectorIntAdd::default()
                    },
                ),
            };
            pxc_pb::TensorCoreVectorAlu0 {
                inst: Some(inst),
                latency: Some(2),
                ..pxc_pb::TensorCoreVectorAlu0::default()
            }
        });

        let v1 = &b.vector_slots[1];
        let vector_alu_1 = (v1.opcode != 0).then(|| pxc_pb::TensorCoreVectorAlu1 {
            latency: Some(2),
            bit_width: Some(u32::from(v1.opcode)),
            ..pxc_pb::TensorCoreVectorAlu1::default()
        });

        let cmem_active = (b.dma_slot.src_space == 3) || (b.dma_slot.dst_space == 3);
        let cmem_load = cmem_active.then(|| pxc_pb::TensorCoreCmemLoad {
            inst: Some(pxc_pb::tensor_core_cmem_load::Inst::CmemLoad(
                pxc_pb::tensor_core_cmem_load::CmemLoad {
                    vs0: Some(u32::from(s0.src0_sreg)),
                    ..pxc_pb::tensor_core_cmem_load::CmemLoad::default()
                },
            )),
            latency: Some(4),
            bit_width: Some(320),
            ..pxc_pb::TensorCoreCmemLoad::default()
        });

        let vector_load =
            ((b.bundle_flags & 0x0100) != 0 || b.dma_slot.dst_space == 1).then(|| {
                pxc_pb::TensorCoreVectorLoad {
                    inst: Some(pxc_pb::tensor_core_vector_load::Inst::VmemLoad(
                        pxc_pb::tensor_core_vector_load::VmemLoad {
                            dest: Some(v0.dst_vreg),
                            ..pxc_pb::tensor_core_vector_load::VmemLoad::default()
                        },
                    )),
                    latency: Some(2),
                    ..pxc_pb::TensorCoreVectorLoad::default()
                }
            });

        let vector_store =
            ((b.bundle_flags & 0x0200) != 0 || b.dma_slot.src_space == 1).then(|| {
                pxc_pb::TensorCoreVectorStore {
                    inst: Some(pxc_pb::tensor_core_vector_store::Inst::VmemStore(
                        pxc_pb::tensor_core_vector_store::VmemStore {
                            source: Some(v0.src0_vreg),
                            ..pxc_pb::tensor_core_vector_store::VmemStore::default()
                        },
                    )),
                    latency: Some(2),
                    ..pxc_pb::TensorCoreVectorStore::default()
                }
            });

        let m0 = &b.matrix_slots[0];
        let x0 = &b.xlu_slots[0];
        let (vector_extended_0, vector_result_0) = if m0.opcode != 0 {
            let vex_inst = if (m0.flags & 0x0002) != 0 {
                pxc_pb::tensor_core_vector_extended0::Inst::PushGainsRounded(
                    pxc_pb::tensor_core_vector_extended0::PushGainsRounded::default(),
                )
            } else {
                pxc_pb::tensor_core_vector_extended0::Inst::MatrixMultiplyRoundedMxu0(
                    pxc_pb::tensor_core_vector_extended0::MatrixMultiplyRoundedMxu0 {
                        v0_x: Some(u32::from(m0.lhs_vreg)),
                        v0_y_vreg: Some(u32::from(m0.rhs_vreg)),
                        ..pxc_pb::tensor_core_vector_extended0::MatrixMultiplyRoundedMxu0::default()
                    },
                )
            };
            (
                Some(pxc_pb::TensorCoreVectorExtended0 {
                    inst: Some(vex_inst),
                    latency: Some(8),
                    ..pxc_pb::TensorCoreVectorExtended0::default()
                }),
                Some(pxc_pb::TensorCoreVectorResult0 {
                    inst: Some(pxc_pb::tensor_core_vector_result0::Inst::PopMxuResult(
                        pxc_pb::tensor_core_vector_result0::PopMxuResult {
                            mrf_number: Some(0),
                            v0_dest: Some(u32::from(m0.acc_vreg)),
                            ..pxc_pb::tensor_core_vector_result0::PopMxuResult::default()
                        },
                    )),
                    latency: Some(1),
                    ..pxc_pb::TensorCoreVectorResult0::default()
                }),
            )
        } else if x0.opcode != 0 {
            let vex_inst = if x0.perm_mode == 1 {
                pxc_pb::tensor_core_vector_extended0::Inst::Transpose(
                    pxc_pb::tensor_core_vector_extended0::Transpose::default(),
                )
            } else {
                pxc_pb::tensor_core_vector_extended0::Inst::Permute(
                    pxc_pb::tensor_core_vector_extended0::Permute::default(),
                )
            };
            (
                Some(pxc_pb::TensorCoreVectorExtended0 {
                    inst: Some(vex_inst),
                    latency: Some(4),
                    ..pxc_pb::TensorCoreVectorExtended0::default()
                }),
                Some(pxc_pb::TensorCoreVectorResult0 {
                    inst: Some(
                        pxc_pb::tensor_core_vector_result0::Inst::PopTransposeResult(
                            pxc_pb::tensor_core_vector_result0::PopTransposeResult {
                                v0_dest: Some(u32::from(x0.dst_vreg)),
                                ..pxc_pb::tensor_core_vector_result0::PopTransposeResult::default()
                            },
                        ),
                    ),
                    latency: Some(1),
                    ..pxc_pb::TensorCoreVectorResult0::default()
                }),
            )
        } else {
            (None, None)
        };

        let m1 = &b.matrix_slots[1];
        let (vector_extended_1, vector_result_1) = if m1.opcode != 0 {
            (
                Some(pxc_pb::TensorCoreVectorExtended1 {
                    latency: Some(8),
                    bit_width: Some(u32::from(m1.acc_vreg)),
                    ..pxc_pb::TensorCoreVectorExtended1::default()
                }),
                Some(pxc_pb::TensorCoreVectorResult1 {
                    latency: Some(1),
                    bit_width: Some(u32::from(m1.acc_vreg)),
                    ..pxc_pb::TensorCoreVectorResult1::default()
                }),
            )
        } else {
            (None, None)
        };

        let misc = if DeepseaScalarOp::from_raw(s0.opcode) == DeepseaScalarOp::HostTrap {
            Some(pxc_pb::TensorCoreMisc {
                inst: Some(pxc_pb::tensor_core_misc::Inst::HostInterrupt(
                    pxc_pb::tensor_core_misc::HostInterrupt::default(),
                )),
                ..pxc_pb::TensorCoreMisc::default()
            })
        } else if b.dma_slot.collective_op != 0 {
            Some(pxc_pb::TensorCoreMisc {
                inst: Some(pxc_pb::tensor_core_misc::Inst::AtomicRemoteAdd(
                    pxc_pb::tensor_core_misc::AtomicRemoteAdd {
                        vs0: Some(b.dma_slot.sync_flag_id),
                        ..pxc_pb::tensor_core_misc::AtomicRemoteAdd::default()
                    },
                )),
                ..pxc_pb::TensorCoreMisc::default()
            })
        } else if DeepseaScalarOp::from_raw(s0.opcode) == DeepseaScalarOp::SyncWait {
            Some(pxc_pb::TensorCoreMisc {
                inst: Some(pxc_pb::tensor_core_misc::Inst::DelayUntilDone(
                    pxc_pb::tensor_core_misc::DelayUntilDone {
                        vs0: Some(b.dma_slot.sync_flag_id),
                        ..pxc_pb::tensor_core_misc::DelayUntilDone::default()
                    },
                )),
                ..pxc_pb::TensorCoreMisc::default()
            })
        } else if b.dma_slot.sync_flag_id != 0 {
            Some(pxc_pb::TensorCoreMisc {
                inst: Some(pxc_pb::tensor_core_misc::Inst::AddSyncFlag(
                    pxc_pb::tensor_core_misc::AddSyncFlag {
                        vs0: Some(b.dma_slot.sync_flag_id),
                        ..pxc_pb::tensor_core_misc::AddSyncFlag::default()
                    },
                )),
                ..pxc_pb::TensorCoreMisc::default()
            })
        } else if b.stall_cycles != 0 {
            Some(pxc_pb::TensorCoreMisc {
                inst: Some(pxc_pb::tensor_core_misc::Inst::DelayFixed(
                    pxc_pb::tensor_core_misc::DelayFixed {
                        delay_count: Some(u32::from(b.stall_cycles)),
                    },
                )),
                ..pxc_pb::TensorCoreMisc::default()
            })
        } else {
            None
        };

        pb_bundles.push(PufferfishTensorCoreBundleProto {
            scalar_0,
            scalar_1,
            vector_alu_0,
            vector_alu_1,
            vector_store,
            vector_load,
            cmem_load,
            vector_extended_0,
            vector_extended_1,
            vector_result_0,
            vector_result_1,
            misc,
        });
    }
    PufferfishTensorCoreProgramProto {
        bundles: pb_bundles,
    }
}

/// Stage-1 `DeepSea` proto lowering for `Viperfish` (`v5`), `Ghostlite` (`v6e`), and `Ironwood` (`v7x`).
///
mod viperfish_ghostlite_ironwood;
pub use self::viperfish_ghostlite_ironwood::*;
/// `TPU7x` (`Ironwood`) `gfc`/`iwc` OCP MX `E8M0`, Stochastic Rounding, and `SparseCore V3` VLIW validator.
///
mod ironwood_mx_vliw_validator;
pub use self::ironwood_mx_vliw_validator::*;
/// Stage-2 `IMEM` binary bitstream encoders/decoders for `Jellyfish`, `Pufferfish`, and `Viperfish`.
///
mod imem_jfc_pfc_vfc_codecs;
pub use self::imem_jfc_pfc_vfc_codecs::*;
/// Stage-2 `IMEM` binary encoders/decoders for `Ghostlite`, `Ironwood`, and `DeepseaProgramEnvelope`.
///
mod imem_glc_gfc_envelope;
pub use self::imem_glc_gfc_envelope::*;
/// Lossless `LloBundle` recovery, `DeepSea` disassembler, and hardware functional-unit pipelines.
///
mod disasm_unit_pipelines;
pub use self::disasm_unit_pipelines::*;

/// Unit tests for 2-stage `DeepSea` ISA lowering, 0-bit-diff `IMEM` round-trips, and pipelines.
///
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
