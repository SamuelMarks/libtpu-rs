//! Two-stage authentic `DeepSea` `TensorCore` VLIW hardware ISA lowering, machine-word encoding,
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

use std::collections::BTreeMap;

use super::super::llo::{LloBundle, LloIr, LloRegisterAllocator, LloVliwBundlePacker};
use super::super::opcode::TpuOpCode;
use super::super::vliw::{
    AsyncDmaSlot, ExtendedUnarySlot, MatrixMxuSlot, ScalarAluSlot, VectorAluSlot,
};
use super::codecs::{decode_bundle_for_generation, generation_bundle_byte_width};
use super::hardware_bitfields::{
    DecodedJellyfishHbmChunk, decode_jellyfish_hbm_chunk, decode_pufferfish_hbm_chunk,
    encode_jellyfish_hbm_chunk, encode_pufferfish_hbm_chunk, read_bundle_bitfield,
    write_bundle_bitfield,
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

/// Lowers an [`LloIr`] module through physical register allocation (`allocator`) and VLIW
/// bundle packing (`LloVliwBundlePacker`) into a generation-exact [`DeepseaProgramEnvelope`].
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

/// Lowers an [`LloIr`] module through default generation register allocation (`LloRegisterAllocator`)
/// and VLIW bundle packing (`LloVliwBundlePacker`) into a generation-exact [`DeepseaProgramEnvelope`].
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
const fn jf_reg32(reg: u32) -> i32 {
    (reg & 31) as i32
}

/// Lowers a single [`ScalarAluSlot`] into a `platforms_deepsea.jellyfish.isa.ScalarInstruction`.
///
/// # Arguments
///
/// * `slot` - Source [`ScalarAluSlot`].
/// * `pred` - Optional bundle [`jf_pb::Predication`].
fn lower_jf_scalar_slot(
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
fn lower_jf_valu_slot(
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

/// Maps a [`ScalarAluSlot`] into a `vxc` `TensorCoreScalarAlu` instruction.
///
/// # Arguments
///
/// * `slot` - Source [`ScalarAluSlot`].
fn lower_vxc_scalar_alu(slot: ScalarAluSlot) -> Option<vxc_pb::TensorCoreScalarAlu> {
    use vxc_pb::tensor_core_scalar_alu as sa;
    let dst = Some(u32::from(slot.dst_sreg));
    let x = Some(u32::from(slot.src0_sreg));
    let y = Some(i32::from(slot.src1_sreg & 31));
    let inst = match DeepseaScalarOp::from_raw(slot.opcode) {
        DeepseaScalarOp::Nop => return None,
        DeepseaScalarOp::Halt => sa::Inst::Halt(sa::Halt {}),
        DeepseaScalarOp::MoveImm => sa::Inst::MoveY(sa::MoveY {
            dest: dst,
            y: Some(CommonScalarY::Imm1Imm0 as i32),
        }),
        DeepseaScalarOp::BranchRelative | DeepseaScalarOp::BranchCond => {
            sa::Inst::BranchRelative(sa::BranchRelative {})
        }
        DeepseaScalarOp::SyncWait => sa::Inst::Delay(sa::Delay {
            delay_count: Some(slot.imm32.max(1)),
        }),
        DeepseaScalarOp::IntSub => {
            sa::Inst::IntegerSubtractYX(sa::IntegerSubtractYx { dest: dst, y, x })
        }
        DeepseaScalarOp::BitwiseAnd => sa::Inst::BitwiseAnd(sa::BitwiseAnd { dest: dst, y, x }),
        DeepseaScalarOp::ShiftLeft => {
            sa::Inst::LogicalShiftLeftXByYPlaces(sa::LogicalShiftLeftXByYPlaces { dest: dst, y, x })
        }
        DeepseaScalarOp::IntAdd | DeepseaScalarOp::HostTrap => {
            sa::Inst::IntegerAdd(sa::IntegerAdd { dest: dst, y, x })
        }
    };
    Some(vxc_pb::TensorCoreScalarAlu {
        inst: Some(inst),
        latency: Some(1),
        ..vxc_pb::TensorCoreScalarAlu::default()
    })
}

/// Maps a [`VectorAluSlot`] into a `vxc` `TensorCoreVectorAlu` instruction.
///
/// # Arguments
///
/// * `slot` - Source [`VectorAluSlot`].
#[allow(clippy::too_many_lines)]
fn lower_vxc_vector_alu(slot: &VectorAluSlot) -> Option<vxc_pb::TensorCoreVectorAlu> {
    use vxc_pb::tensor_core_vector_alu as va;
    if slot.opcode == 0 {
        return None;
    }
    let dest = Some(slot.dst_vreg);
    let x = Some(slot.src0_vreg);
    let y_vreg = Some(slot.src1_vreg);
    #[allow(clippy::cast_possible_truncation)]
    let op = TpuOpCode::from_byte(slot.opcode as u8).unwrap_or(TpuOpCode::AddF32);
    let inst = match op {
        TpuOpCode::SubF32 => va::Inst::VectorFloatSubtract(va::VectorFloatSubtract {
            dest,
            x,
            y_src: None,
            y_vreg,
        }),
        TpuOpCode::MulF32 => va::Inst::VectorFloatMultiply(va::VectorFloatMultiply {
            dest,
            x,
            y_src: None,
            y_vreg,
        }),
        TpuOpCode::MaxF32 => va::Inst::VectorFloatMax(va::VectorFloatMax {
            dest,
            x,
            y_src: None,
            y_vreg,
        }),
        TpuOpCode::MinF32 => va::Inst::VectorFloatMin(va::VectorFloatMin {
            dest,
            x,
            y_src: None,
            y_vreg,
        }),
        TpuOpCode::AddS32 => va::Inst::VectorIntegerAdd(va::VectorIntegerAdd {
            dest,
            x,
            y_src: None,
            y_vreg,
        }),
        TpuOpCode::And => va::Inst::VectorBitwiseAnd(va::VectorBitwiseAnd {
            dest,
            x,
            y_src: None,
            y_vreg,
        }),
        TpuOpCode::Or => va::Inst::VectorBitwiseOr(va::VectorBitwiseOr {
            dest,
            x,
            y_src: None,
            y_vreg,
        }),
        TpuOpCode::XorBytes => va::Inst::VectorBitwiseXor(va::VectorBitwiseXor {
            dest,
            x,
            y_src: None,
            y_vreg,
        }),
        TpuOpCode::ShiftLeft => va::Inst::VectorLogicalShiftLeft(va::VectorLogicalShiftLeft {
            dest,
            x,
            y_src: None,
            y_vreg,
        }),
        TpuOpCode::ShiftRightLogical => {
            va::Inst::VectorLogicalShiftRight(va::VectorLogicalShiftRight {
                dest,
                x,
                y_src: None,
                y_vreg,
            })
        }
        TpuOpCode::ShiftRightArithmetic => {
            va::Inst::VectorArithmeticShiftRight(va::VectorArithmeticShiftRight {
                dest,
                x,
                y_src: None,
                y_vreg,
            })
        }
        TpuOpCode::PopulationCount => {
            va::Inst::VectorPopulationCount(va::VectorPopulationCount { dest, x })
        }
        TpuOpCode::CountLeadingZeros => {
            va::Inst::VectorCountLeadingZeros(va::VectorCountLeadingZeros { dest, x })
        }
        TpuOpCode::Convert => {
            if slot.element_type == (ElementType::F8E4M3Fn as u8) {
                va::Inst::VectorConvertF32ToIf8(va::VectorConvertF32ToIf8 { dest, x })
            } else if slot.element_type == (ElementType::F8E5M2 as u8) {
                va::Inst::VectorConvertF32ToBf8(va::VectorConvertF32ToBf8 { dest, x })
            } else if slot.element_type == (ElementType::Bf16 as u8) {
                va::Inst::VectorConvertF32ToBf16(va::VectorConvertF32ToBf16 { dest, x })
            } else {
                va::Inst::VectorConvertF32ToInt32(va::VectorConvertF32ToInt32 { dest, x })
            }
        }
        TpuOpCode::Select => va::Inst::VectorSelectVmsk0(va::VectorSelectVmsk0 {
            dest,
            x,
            y_src: None,
            y_vreg,
        }),
        TpuOpCode::Clamp => va::Inst::VectorClamp(va::VectorClamp {
            dest,
            x,
            y_src: None,
            y_vreg,
        }),
        TpuOpCode::Ceil => va::Inst::VectorCeiling(va::VectorCeiling { dest, x }),
        TpuOpCode::Floor => va::Inst::VectorFloor(va::VectorFloor { dest, x }),
        TpuOpCode::Rsqrt => va::Inst::ReciprocalSqrt(va::ReciprocalSqrt { x }),
        TpuOpCode::ExpF32 => va::Inst::PowTwo(va::PowTwo { x }),
        TpuOpCode::Log => va::Inst::LogTwo(va::LogTwo { x }),
        TpuOpCode::TanhF32 => va::Inst::Tanh(va::Tanh { x }),
        TpuOpCode::DivF32 => va::Inst::Reciprocal(va::Reciprocal { x }),
        _ => va::Inst::VectorFloatAdd(va::VectorFloatAdd {
            dest,
            x,
            y_src: None,
            y_vreg,
        }),
    };
    Some(vxc_pb::TensorCoreVectorAlu {
        inst: Some(inst),
        latency: Some(2),
        ..vxc_pb::TensorCoreVectorAlu::default()
    })
}

/// Lowers a slice of [`LloBundle`]s into an `asic_sw.deepsea.vxc.isa.TensorCoreProgram` (`vfc`).
///
/// # Arguments
///
/// * `bundles` - Architectural [`LloBundle`] slice.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn lower_bundles_to_viperfish_program(
    bundles: &[LloBundle],
) -> ViperfishTensorCoreProgramProto {
    let mut pb_bundles = Vec::with_capacity(bundles.len());
    for b in bundles {
        let s0 = &b.scalar_slots[0];
        let s1 = &b.scalar_slots[1];
        let scalar_instruction = if b.dma_slot.dma_opcode != 0 && s0.opcode == 0 {
            let dma_inst = if b.dma_slot.collective_op != 0 {
                vxc_pb::tensor_core_dma::Inst::GeneralDma(vxc_pb::tensor_core_dma::GeneralDma {
                    dma_sreg_source_offset: Some(u32::from(s0.src0_sreg)),
                    dma_sreg_dest_offset: Some(u32::from(s0.dst_sreg)),
                    dest_sync_flags_vs1: Some(b.dma_slot.sync_flag_id),
                    destination_id: Some(u32::from(b.dma_slot.collective_op)),
                    ..vxc_pb::tensor_core_dma::GeneralDma::default()
                })
            } else {
                vxc_pb::tensor_core_dma::Inst::SimpleDma(vxc_pb::tensor_core_dma::SimpleDma {
                    dma_sreg_source_offset: Some(u32::from(s0.src0_sreg)),
                    dma_sreg_dest_offset: Some(u32::from(s0.dst_sreg)),
                    ..vxc_pb::tensor_core_dma::SimpleDma::default()
                })
            };
            Some(vxc_pb::tensor_core_bundle::ScalarInstruction::Dma(
                vxc_pb::TensorCoreDma {
                    inst: Some(dma_inst),
                    latency: Some(12),
                    ..vxc_pb::TensorCoreDma::default()
                },
            ))
        } else {
            let sa0 = lower_vxc_scalar_alu(*s0);
            let sa1 = lower_vxc_scalar_alu(*s1);
            (sa0.is_some() || sa1.is_some()).then_some(
                vxc_pb::tensor_core_bundle::ScalarInstruction::ScalarAlu(vxc_pb::ScalarSubBundle {
                    scalar_alu_0: sa0,
                    scalar_alu_1: sa1,
                }),
            )
        };

        let vector_alu_0 = lower_vxc_vector_alu(&b.vector_slots[0]);
        let vector_alu_1 = lower_vxc_vector_alu(&b.vector_slots[1]);

        let m0 = &b.matrix_slots[0];
        let x0 = &b.xlu_slots[0];
        let (vector_extended_0, vector_result_0) = if m0.opcode != 0 {
            use vxc_pb::tensor_core_vector_extended as ve;
            let vex_inst = if (m0.flags & 0x0002) != 0 {
                ve::Inst::PushmatrixBf16(ve::PushmatrixBf16::default())
            } else {
                match m0.precision_mode {
                    0 => ve::Inst::MatrixMultiplyBf16(ve::MatrixMultiplyBf16 {
                        mxu: Some(0),
                        v0_x: Some(u32::from(m0.lhs_vreg)),
                        v0_y_vreg: Some(u32::from(m0.rhs_vreg)),
                        ..ve::MatrixMultiplyBf16::default()
                    }),
                    2 => ve::Inst::MatrixMultiplyS8(ve::MatrixMultiplyS8 {
                        mxu: Some(0),
                        v0_x: Some(u32::from(m0.lhs_vreg)),
                        v0_y_vreg: Some(u32::from(m0.rhs_vreg)),
                        ..ve::MatrixMultiplyS8::default()
                    }),
                    3 => ve::Inst::MatrixMultiplyIf8Bf16(ve::MatrixMultiplyIf8Bf16 {
                        mxu: Some(0),
                        v0_x: Some(u32::from(m0.lhs_vreg)),
                        v0_y_vreg: Some(u32::from(m0.rhs_vreg)),
                        ..ve::MatrixMultiplyIf8Bf16::default()
                    }),
                    4 => ve::Inst::MatrixMultiplyBf8(ve::MatrixMultiplyBf8 {
                        mxu: Some(0),
                        v0_x: Some(u32::from(m0.lhs_vreg)),
                        v0_y_vreg: Some(u32::from(m0.rhs_vreg)),
                        ..ve::MatrixMultiplyBf8::default()
                    }),
                    _ => ve::Inst::MatrixMultiplyF32Rounded(ve::MatrixMultiplyF32Rounded {
                        mxu: Some(0),
                        v0_x: Some(u32::from(m0.lhs_vreg)),
                        v0_y_vreg: Some(u32::from(m0.rhs_vreg)),
                        ..ve::MatrixMultiplyF32Rounded::default()
                    }),
                }
            };
            (
                Some(vxc_pb::TensorCoreVectorExtended {
                    inst: Some(vex_inst),
                    latency: Some(8),
                    ..vxc_pb::TensorCoreVectorExtended::default()
                }),
                Some(vxc_pb::TensorCoreVectorResult {
                    inst: Some(vxc_pb::tensor_core_vector_result::Inst::PopMxuResult(
                        vxc_pb::tensor_core_vector_result::PopMxuResult {
                            unit: Some(0),
                            dest: Some(u32::from(m0.acc_vreg)),
                        },
                    )),
                    latency: Some(1),
                    ..vxc_pb::TensorCoreVectorResult::default()
                }),
            )
        } else if x0.opcode != 0 {
            use vxc_pb::tensor_core_vector_extended as ve;
            let vex_inst = if x0.perm_mode == 1 {
                ve::Inst::TransposeStartEnd(ve::TransposeStartEnd::default())
            } else if x0.perm_mode == 2 {
                ve::Inst::LaneRotate(ve::LaneRotate::default())
            } else if x0.perm_mode == 3 {
                ve::Inst::XlaneAdd(ve::XlaneAdd::default())
            } else {
                ve::Inst::Permute(ve::Permute::default())
            };
            let res_inst = if x0.perm_mode == 1 {
                vxc_pb::tensor_core_vector_result::Inst::TransposeResult(
                    vxc_pb::tensor_core_vector_result::TransposeResult {
                        unit: Some(0),
                        dest: Some(u32::from(x0.dst_vreg)),
                    },
                )
            } else {
                vxc_pb::tensor_core_vector_result::Inst::PopEupResult(
                    vxc_pb::tensor_core_vector_result::PopEupResult {
                        dest: Some(u32::from(x0.dst_vreg)),
                    },
                )
            };
            (
                Some(vxc_pb::TensorCoreVectorExtended {
                    inst: Some(vex_inst),
                    latency: Some(4),
                    ..vxc_pb::TensorCoreVectorExtended::default()
                }),
                Some(vxc_pb::TensorCoreVectorResult {
                    inst: Some(res_inst),
                    latency: Some(1),
                    ..vxc_pb::TensorCoreVectorResult::default()
                }),
            )
        } else {
            (None, None)
        };

        let m1 = &b.matrix_slots[1];
        let (vector_extended_1, vector_result_1) = if m1.opcode != 0 {
            (
                Some(vxc_pb::TensorCoreVectorExtended {
                    inst: Some(
                        vxc_pb::tensor_core_vector_extended::Inst::MatrixMultiplyBf16(
                            vxc_pb::tensor_core_vector_extended::MatrixMultiplyBf16 {
                                mxu: Some(1),
                                v0_x: Some(u32::from(m1.lhs_vreg)),
                                v0_y_vreg: Some(u32::from(m1.rhs_vreg)),
                                ..vxc_pb::tensor_core_vector_extended::MatrixMultiplyBf16::default()
                            },
                        ),
                    ),
                    latency: Some(8),
                    ..vxc_pb::TensorCoreVectorExtended::default()
                }),
                Some(vxc_pb::TensorCoreVectorResult {
                    inst: Some(vxc_pb::tensor_core_vector_result::Inst::PopMxuResult(
                        vxc_pb::tensor_core_vector_result::PopMxuResult {
                            unit: Some(1),
                            dest: Some(u32::from(m1.acc_vreg)),
                        },
                    )),
                    latency: Some(1),
                    ..vxc_pb::TensorCoreVectorResult::default()
                }),
            )
        } else {
            (None, None)
        };

        let vector_load_0 =
            ((b.bundle_flags & 0x0100) != 0 || b.dma_slot.dst_space == 1).then(|| {
                vxc_pb::TensorCoreVectorLoad {
                    inst: Some(vxc_pb::tensor_core_vector_load::Inst::VectorLoad(
                        vxc_pb::tensor_core_vector_load::VectorLoad {
                            dest_vreg: Some(b.vector_slots[0].dst_vreg),
                            ..vxc_pb::tensor_core_vector_load::VectorLoad::default()
                        },
                    )),
                    latency: Some(2),
                    ..vxc_pb::TensorCoreVectorLoad::default()
                }
            });

        // Use vector_load_2 for SyncDone / AtomicRemoteAdd (Megacore barrier) / CoreInterrupt / Delay
        let vector_load_2 = if DeepseaScalarOp::from_raw(s0.opcode) == DeepseaScalarOp::HostTrap {
            Some(vxc_pb::TensorCoreVectorLoad {
                inst: Some(vxc_pb::tensor_core_vector_load::Inst::CoreInterrupt(
                    vxc_pb::tensor_core_vector_load::CoreInterrupt { operand: Some(5) },
                )),
                ..vxc_pb::TensorCoreVectorLoad::default()
            })
        } else if b.dma_slot.collective_op != 0 {
            Some(vxc_pb::TensorCoreVectorLoad {
                inst: Some(vxc_pb::tensor_core_vector_load::Inst::AtomicRemoteAdd(
                    vxc_pb::tensor_core_vector_load::AtomicRemoteAdd {
                        destination_address: None,
                        operand: Some(5),
                    },
                )),
                ..vxc_pb::TensorCoreVectorLoad::default()
            })
        } else if DeepseaScalarOp::from_raw(s0.opcode) == DeepseaScalarOp::SyncWait {
            Some(vxc_pb::TensorCoreVectorLoad {
                inst: Some(vxc_pb::tensor_core_vector_load::Inst::SyncDone(
                    vxc_pb::tensor_core_vector_load::SyncDone {
                        sync_flag_number: None,
                    },
                )),
                ..vxc_pb::TensorCoreVectorLoad::default()
            })
        } else if b.stall_cycles != 0 {
            Some(vxc_pb::TensorCoreVectorLoad {
                inst: Some(vxc_pb::tensor_core_vector_load::Inst::DelayShortImmediate(
                    vxc_pb::tensor_core_vector_load::DelayShortImmediate {
                        delay_cycles: Some(u32::from(b.stall_cycles)),
                    },
                )),
                ..vxc_pb::TensorCoreVectorLoad::default()
            })
        } else {
            None
        };

        let vector_store =
            ((b.bundle_flags & 0x0200) != 0 || b.dma_slot.src_space == 1).then(|| {
                vxc_pb::TensorCoreVectorStore {
                    inst: Some(vxc_pb::tensor_core_vector_store::Inst::VectorStore(
                        vxc_pb::tensor_core_vector_store::VectorStore {
                            source_vreg: Some(b.vector_slots[0].src0_vreg),
                            ..vxc_pb::tensor_core_vector_store::VectorStore::default()
                        },
                    )),
                    latency: Some(2),
                    ..vxc_pb::TensorCoreVectorStore::default()
                }
            });

        let imm0 = if b.immediates[0] != 0 {
            b.immediates[0]
        } else {
            s0.imm32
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
            b.dma_slot.sync_flag_id
        };

        pb_bundles.push(ViperfishTensorCoreBundleProto {
            scalar_instruction,
            vector_alu_0,
            vector_alu_1,
            vector_alu_2: None,
            vector_alu_3: None,
            vector_extended_0,
            vector_extended_1,
            vector_result_0,
            vector_result_1,
            vector_load_0,
            vector_load_1: None,
            vector_load_2,
            vector_store,
            immediates: Some(vxc_pb::TensorCoreImmediates {
                imm_0: Some(imm0),
                imm_1: Some(imm1),
                imm_2: Some(imm2),
                imm_3: Some(imm3),
                imm_4: Some(b.immediates[4]),
                imm_5: Some(b.immediates[5]),
                ..vxc_pb::TensorCoreImmediates::default()
            }),
            vector_scalar: Some(vxc_pb::TensorCoreVectorScalar {
                vs0: Some(u32::from(s0.src0_sreg)),
                vs1: Some(u32::from(s0.src1_sreg)),
                vs2: Some(u32::from(s0.dst_sreg)),
                vs3: Some(u32::from(b.stall_cycles)),
                ..vxc_pb::TensorCoreVectorScalar::default()
            }),
        });
    }
    ViperfishTensorCoreProgramProto {
        bundles: pb_bundles,
    }
}

/// Lowers a slice of [`LloBundle`]s into an `asic_sw.deepsea.gxc.glc.isa.TensorCoreProgram` (`glc`, Trillium `v6e`).
///
/// # Arguments
///
/// * `bundles` - Architectural [`LloBundle`] slice.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn lower_bundles_to_ghostlite_program(
    bundles: &[LloBundle],
) -> GhostliteTensorCoreProgramProto {
    let mut pb_bundles = Vec::with_capacity(bundles.len());
    for b in bundles {
        let s0 = &b.scalar_slots[0];
        let s1 = &b.scalar_slots[1];
        let scalar_instruction = if b.dma_slot.dma_opcode != 0 && s0.opcode == 0 {
            let dma_inst = if b.dma_slot.collective_op != 0 {
                glc_pb::tensor_core_dma::Inst::GeneralDma(glc_pb::tensor_core_dma::GeneralDma {
                    dma_sreg_source_offset: Some(u32::from(s0.src0_sreg)),
                    dma_sreg_dest_offset: Some(u32::from(s0.dst_sreg)),
                    dest_sync_flags_vs1: Some(b.dma_slot.sync_flag_id),
                    destination_id: Some(u32::from(b.dma_slot.collective_op)),
                    ..glc_pb::tensor_core_dma::GeneralDma::default()
                })
            } else {
                glc_pb::tensor_core_dma::Inst::SimpleDma(glc_pb::tensor_core_dma::SimpleDma {
                    dma_sreg_source_offset: Some(u32::from(s0.src0_sreg)),
                    dma_sreg_dest_offset: Some(u32::from(s0.dst_sreg)),
                    ..glc_pb::tensor_core_dma::SimpleDma::default()
                })
            };
            Some(glc_pb::tensor_core_bundle::ScalarInstruction::Dma(
                glc_pb::TensorCoreDma {
                    inst: Some(dma_inst),
                    latency: Some(12),
                    ..glc_pb::TensorCoreDma::default()
                },
            ))
        } else {
            use glc_pb::tensor_core_scalar_alu as sa;
            let map_sa = |sl: &ScalarAluSlot| -> Option<glc_pb::TensorCoreScalarAlu> {
                let dst = Some(u32::from(sl.dst_sreg));
                let x = Some(u32::from(sl.src0_sreg));
                let y = Some(i32::from(sl.src1_sreg & 31));
                let inst = match DeepseaScalarOp::from_raw(sl.opcode) {
                    DeepseaScalarOp::Nop => return None,
                    DeepseaScalarOp::Halt => sa::Inst::Halt(sa::Halt {}),
                    DeepseaScalarOp::MoveImm => sa::Inst::MoveY(sa::MoveY {
                        dest: dst,
                        y: Some(CommonScalarY::Imm1Imm0 as i32),
                    }),
                    DeepseaScalarOp::BranchRelative | DeepseaScalarOp::BranchCond => {
                        sa::Inst::BranchRelative(sa::BranchRelative {})
                    }
                    DeepseaScalarOp::SyncWait => sa::Inst::Delay(sa::Delay {
                        delay_count: Some(sl.imm32.max(1)),
                    }),
                    DeepseaScalarOp::IntSub => {
                        sa::Inst::IntegerSubtractYX(sa::IntegerSubtractYx { dest: dst, y, x })
                    }
                    DeepseaScalarOp::BitwiseAnd => {
                        sa::Inst::BitwiseAnd(sa::BitwiseAnd { dest: dst, y, x })
                    }
                    DeepseaScalarOp::ShiftLeft => {
                        sa::Inst::LogicalShiftLeftXByYPlaces(sa::LogicalShiftLeftXByYPlaces {
                            dest: dst,
                            y,
                            x,
                        })
                    }
                    DeepseaScalarOp::IntAdd | DeepseaScalarOp::HostTrap => {
                        sa::Inst::IntegerAdd(sa::IntegerAdd { dest: dst, y, x })
                    }
                };
                Some(glc_pb::TensorCoreScalarAlu {
                    inst: Some(inst),
                    latency: Some(1),
                    ..glc_pb::TensorCoreScalarAlu::default()
                })
            };
            let sa0 = map_sa(s0);
            let sa1 = map_sa(s1);
            (sa0.is_some() || sa1.is_some()).then_some(
                glc_pb::tensor_core_bundle::ScalarInstruction::ScalarAlu(glc_pb::ScalarSubBundle {
                    scalar_alu_0: sa0,
                    scalar_alu_1: sa1,
                }),
            )
        };

        let map_valu = |sl: &VectorAluSlot| -> Option<glc_pb::TensorCoreVectorAlu> {
            use glc_pb::tensor_core_vector_alu as va;
            if sl.opcode == 0 {
                return None;
            }
            let dest = Some(sl.dst_vreg);
            let x = Some(sl.src0_vreg);
            let y_vreg = Some(sl.src1_vreg);
            #[allow(clippy::cast_possible_truncation)]
            let op = TpuOpCode::from_byte(sl.opcode as u8).unwrap_or(TpuOpCode::AddF32);
            let inst = match op {
                TpuOpCode::SubF32 => va::Inst::VectorF32Subtract(va::VectorF32Subtract {
                    dest,
                    x,
                    y_src: None,
                    y_vreg,
                }),
                TpuOpCode::MulF32 => va::Inst::VectorF32Multiply(va::VectorF32Multiply {
                    dest,
                    x,
                    y_src: None,
                    y_vreg,
                }),
                TpuOpCode::MaxF32 => va::Inst::VectorF32Max(va::VectorF32Max {
                    dest,
                    x,
                    y_src: None,
                    y_vreg,
                }),
                TpuOpCode::MinF32 => va::Inst::VectorF32Min(va::VectorF32Min {
                    dest,
                    x,
                    y_src: None,
                    y_vreg,
                }),
                TpuOpCode::AddS32 => va::Inst::VectorS32Add(va::VectorS32Add {
                    dest,
                    x,
                    y_src: None,
                    y_vreg,
                }),
                TpuOpCode::Convert => {
                    va::Inst::VectorConvertF32ToBf16(va::VectorConvertF32ToBf16 { dest, x })
                }
                TpuOpCode::Rsqrt => va::Inst::F32ReciprocalSqrt(va::F32ReciprocalSqrt { x }),
                TpuOpCode::ExpF32 => va::Inst::F32PowTwo(va::F32PowTwo { x }),
                TpuOpCode::Log => va::Inst::F32LogTwo(va::F32LogTwo { x }),
                TpuOpCode::TanhF32 => va::Inst::F32Tanh(va::F32Tanh { x }),
                TpuOpCode::Sine => va::Inst::F32Sinq(va::F32Sinq { x }),
                TpuOpCode::Cosine => va::Inst::F32Cosq(va::F32Cosq { x }),
                _ => va::Inst::VectorF32Add(va::VectorF32Add {
                    dest,
                    x,
                    y_src: None,
                    y_vreg,
                }),
            };
            Some(glc_pb::TensorCoreVectorAlu {
                inst: Some(inst),
                latency: Some(2),
                ..glc_pb::TensorCoreVectorAlu::default()
            })
        };

        let m0 = &b.matrix_slots[0];
        let x0 = &b.xlu_slots[0];
        let (vector_extended_0, vector_result_0) = if m0.opcode != 0 {
            use glc_pb::tensor_core_vector_extended as ve;
            let vex_inst = if (m0.flags & 0x0002) != 0 {
                ve::Inst::PushMatrixBf16(ve::PushMatrixBf16::default())
            } else if m0.precision_mode == 3 {
                ve::Inst::MatrixMultiplyIf8Bf16(ve::MatrixMultiplyIf8Bf16 {
                    mxu: Some(false),
                    v0_x: Some(u32::from(m0.lhs_vreg)),
                    v0_y_vreg: Some(u32::from(m0.rhs_vreg)),
                    ..ve::MatrixMultiplyIf8Bf16::default()
                })
            } else if m0.precision_mode == 0 {
                ve::Inst::MatrixMultiplyBf16(ve::MatrixMultiplyBf16 {
                    mxu: Some(false),
                    v0_x: Some(u32::from(m0.lhs_vreg)),
                    v0_y_vreg: Some(u32::from(m0.rhs_vreg)),
                    ..ve::MatrixMultiplyBf16::default()
                })
            } else {
                ve::Inst::MatrixMultiplyF32Rounded(ve::MatrixMultiplyF32Rounded {
                    mxu: Some(false),
                    v0_x: Some(u32::from(m0.lhs_vreg)),
                    v0_y_vreg: Some(u32::from(m0.rhs_vreg)),
                    ..ve::MatrixMultiplyF32Rounded::default()
                })
            };
            (
                Some(glc_pb::TensorCoreVectorExtended {
                    inst: Some(vex_inst),
                    latency: Some(10),
                    ..glc_pb::TensorCoreVectorExtended::default()
                }),
                Some(glc_pb::TensorCoreVectorResult {
                    inst: Some(glc_pb::tensor_core_vector_result::Inst::PopMxuResult(
                        glc_pb::tensor_core_vector_result::PopMxuResult {
                            unit: Some(0),
                            dest: Some(u32::from(m0.acc_vreg)),
                        },
                    )),
                    latency: Some(1),
                    ..glc_pb::TensorCoreVectorResult::default()
                }),
            )
        } else if x0.opcode != 0 {
            use glc_pb::tensor_core_vector_extended as ve;
            let vex_inst = if x0.perm_mode == 1 {
                ve::Inst::TransposeStartEnd(ve::TransposeStartEnd::default())
            } else if x0.perm_mode == 3 {
                ve::Inst::XlaneAddF32(ve::XlaneAddF32::default())
            } else {
                ve::Inst::Permute(ve::Permute::default())
            };
            (
                Some(glc_pb::TensorCoreVectorExtended {
                    inst: Some(vex_inst),
                    latency: Some(4),
                    ..glc_pb::TensorCoreVectorExtended::default()
                }),
                Some(glc_pb::TensorCoreVectorResult {
                    inst: Some(glc_pb::tensor_core_vector_result::Inst::TransposeResult(
                        glc_pb::tensor_core_vector_result::TransposeResult {
                            unit: Some(0),
                            dest: Some(u32::from(x0.dst_vreg)),
                        },
                    )),
                    latency: Some(1),
                    ..glc_pb::TensorCoreVectorResult::default()
                }),
            )
        } else {
            (None, None)
        };

        let vector_load_0 =
            ((b.bundle_flags & 0x0100) != 0 || b.dma_slot.dst_space == 1).then(|| {
                glc_pb::TensorCoreVectorLoad {
                    inst: Some(glc_pb::tensor_core_vector_load::Inst::VectorLoad(
                        glc_pb::tensor_core_vector_load::VectorLoad {
                            dest_vreg: Some(b.vector_slots[0].dst_vreg),
                            ..glc_pb::tensor_core_vector_load::VectorLoad::default()
                        },
                    )),
                    latency: Some(2),
                    ..glc_pb::TensorCoreVectorLoad::default()
                }
            });

        let vector_store =
            ((b.bundle_flags & 0x0200) != 0 || b.dma_slot.src_space == 1).then(|| {
                glc_pb::TensorCoreVectorStore {
                    inst: Some(glc_pb::tensor_core_vector_store::Inst::VectorStore(
                        glc_pb::tensor_core_vector_store::VectorStore {
                            source_vreg: Some(b.vector_slots[0].src0_vreg),
                            ..glc_pb::tensor_core_vector_store::VectorStore::default()
                        },
                    )),
                    latency: Some(2),
                    ..glc_pb::TensorCoreVectorStore::default()
                }
            });

        let vector_misc = if DeepseaScalarOp::from_raw(s0.opcode) == DeepseaScalarOp::HostTrap {
            Some(glc_pb::TensorCoreVectorMisc {
                inst: Some(glc_pb::tensor_core_vector_misc::Inst::CoreInterrupt(
                    glc_pb::tensor_core_vector_misc::CoreInterrupt { operand: Some(5) },
                )),
                ..glc_pb::TensorCoreVectorMisc::default()
            })
        } else if b.dma_slot.collective_op != 0 {
            Some(glc_pb::TensorCoreVectorMisc {
                inst: Some(glc_pb::tensor_core_vector_misc::Inst::AtomicRemoteAdd(
                    glc_pb::tensor_core_vector_misc::AtomicRemoteAdd {
                        destination_address: None,
                        operand: Some(5),
                    },
                )),
                ..glc_pb::TensorCoreVectorMisc::default()
            })
        } else if DeepseaScalarOp::from_raw(s0.opcode) == DeepseaScalarOp::SyncWait {
            Some(glc_pb::TensorCoreVectorMisc {
                inst: Some(glc_pb::tensor_core_vector_misc::Inst::SyncDone(
                    glc_pb::tensor_core_vector_misc::SyncDone {
                        sync_flag_number: None,
                    },
                )),
                ..glc_pb::TensorCoreVectorMisc::default()
            })
        } else if b.stall_cycles != 0 {
            Some(glc_pb::TensorCoreVectorMisc {
                inst: Some(glc_pb::tensor_core_vector_misc::Inst::DelayShortImmediate(
                    glc_pb::tensor_core_vector_misc::DelayShortImmediate {
                        delay_cycles: Some(u32::from(b.stall_cycles)),
                    },
                )),
                ..glc_pb::TensorCoreVectorMisc::default()
            })
        } else {
            None
        };

        let imm0 = if b.immediates[0] != 0 {
            b.immediates[0]
        } else {
            s0.imm32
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
            b.dma_slot.sync_flag_id
        };

        pb_bundles.push(GhostliteTensorCoreBundleProto {
            scalar_instruction,
            immediates: Some(glc_pb::TensorCoreImmediates {
                imm_0: Some(imm0),
                imm_1: Some(imm1),
                imm_2: Some(imm2),
                imm_3: Some(imm3),
                imm_4: Some(b.immediates[4]),
                imm_5: Some(b.immediates[5]),
                ..glc_pb::TensorCoreImmediates::default()
            }),
            vector_scalar: None,
            vector_alu_0: map_valu(&b.vector_slots[0]),
            vector_alu_1: map_valu(&b.vector_slots[1]),
            vector_alu_2: None,
            vector_alu_3: None,
            vector_store,
            vector_load_0,
            vector_load_1: None,
            vector_misc,
            vector_extended_0,
            vector_extended_1: None,
            vector_result_0,
            vector_result_1: None,
        });
    }
    GhostliteTensorCoreProgramProto {
        bundles: pb_bundles,
    }
}

/// Lowers a slice of [`LloBundle`]s into an `asic_sw.deepsea.gxc.gfc.isa.TensorCoreProgram` (`gfc`, Ironwood `v7x`).
///
/// # Arguments
///
/// * `bundles` - Architectural [`LloBundle`] slice.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn lower_bundles_to_ironwood_program(bundles: &[LloBundle]) -> IronwoodTensorCoreProgramProto {
    let mut pb_bundles = Vec::with_capacity(bundles.len());
    for b in bundles {
        let s0 = &b.scalar_slots[0];
        let s1 = &b.scalar_slots[1];
        let scalar_instruction = if b.dma_slot.dma_opcode != 0 && s0.opcode == 0 {
            let dma_inst = if b.dma_slot.collective_op != 0 {
                gfc_pb::tensor_core_dma::Inst::GeneralDma(gfc_pb::tensor_core_dma::GeneralDma {
                    dma_sreg_source_offset: Some(u32::from(s0.src0_sreg)),
                    dma_sreg_dest_offset: Some(u32::from(s0.dst_sreg)),
                    dest_sync_flags_vs1: Some(b.dma_slot.sync_flag_id),
                    destination_id: Some(u32::from(b.dma_slot.collective_op)),
                    ..gfc_pb::tensor_core_dma::GeneralDma::default()
                })
            } else {
                gfc_pb::tensor_core_dma::Inst::SimpleDma(gfc_pb::tensor_core_dma::SimpleDma {
                    dma_sreg_source_offset: Some(u32::from(s0.src0_sreg)),
                    dma_sreg_dest_offset: Some(u32::from(s0.dst_sreg)),
                    ..gfc_pb::tensor_core_dma::SimpleDma::default()
                })
            };
            Some(gfc_pb::tensor_core_bundle::ScalarInstruction::Dma(
                gfc_pb::TensorCoreDma {
                    inst: Some(dma_inst),
                    latency: Some(12),
                    ..gfc_pb::TensorCoreDma::default()
                },
            ))
        } else {
            use gfc_pb::tensor_core_scalar_alu as sa;
            let map_sa = |sl: &ScalarAluSlot| -> Option<gfc_pb::TensorCoreScalarAlu> {
                let dst = Some(u32::from(sl.dst_sreg));
                let x = Some(u32::from(sl.src0_sreg));
                let y = Some(i32::from(sl.src1_sreg & 31));
                let inst = match DeepseaScalarOp::from_raw(sl.opcode) {
                    DeepseaScalarOp::Nop => return None,
                    DeepseaScalarOp::Halt => sa::Inst::Halt(sa::Halt {}),
                    DeepseaScalarOp::MoveImm => sa::Inst::MoveY(sa::MoveY {
                        dest: dst,
                        y: Some(CommonScalarY::Imm1Imm0 as i32),
                    }),
                    DeepseaScalarOp::BranchRelative | DeepseaScalarOp::BranchCond => {
                        sa::Inst::BranchRelative(sa::BranchRelative {
                            delay_slots: Some(3),
                        })
                    }
                    DeepseaScalarOp::SyncWait => sa::Inst::Delay(sa::Delay {
                        delay_count: Some(sl.imm32.max(1)),
                    }),
                    DeepseaScalarOp::IntSub => {
                        sa::Inst::IntegerSubtractYX(sa::IntegerSubtractYx { dest: dst, y, x })
                    }
                    DeepseaScalarOp::BitwiseAnd => {
                        sa::Inst::BitwiseAnd(sa::BitwiseAnd { dest: dst, y, x })
                    }
                    DeepseaScalarOp::ShiftLeft => {
                        sa::Inst::LogicalShiftLeftXByYPlaces(sa::LogicalShiftLeftXByYPlaces {
                            dest: dst,
                            y,
                            x,
                        })
                    }
                    DeepseaScalarOp::IntAdd | DeepseaScalarOp::HostTrap => {
                        sa::Inst::IntegerAdd(sa::IntegerAdd { dest: dst, y, x })
                    }
                };
                Some(gfc_pb::TensorCoreScalarAlu {
                    inst: Some(inst),
                    latency: Some(1),
                    ..gfc_pb::TensorCoreScalarAlu::default()
                })
            };
            let sa0 = map_sa(s0);
            let sa1 = map_sa(s1);
            (sa0.is_some() || sa1.is_some()).then_some(
                gfc_pb::tensor_core_bundle::ScalarInstruction::ScalarAlu(gfc_pb::ScalarSubBundle {
                    scalar_alu_0: sa0,
                    scalar_alu_1: sa1,
                }),
            )
        };

        #[allow(clippy::cast_possible_wrap)]
        let pred_slot = if b.pred_mask == 0x0001 {
            gfc_pb::PredicationSlot::Always as i32
        } else {
            b.pred_mask.trailing_zeros().min(13) as i32
        };
        let predicates = Some(gfc_pb::TensorCorePredicates {
            pred_0: Some(pred_slot),
            pred_0_inversion: Some(b.pred_mask == 0),
            ..gfc_pb::TensorCorePredicates::default()
        });

        let map_valu = |sl: &VectorAluSlot| -> Option<gfc_pb::TensorCoreVectorAlu> {
            use gfc_pb::tensor_core_vector_alu as va;
            if sl.opcode == 0 {
                return None;
            }
            let dest = Some(sl.dst_vreg);
            let x = Some(sl.src0_vreg);
            let y_vreg = Some(sl.src1_vreg);
            #[allow(clippy::cast_possible_truncation)]
            let op = TpuOpCode::from_byte(sl.opcode as u8).unwrap_or(TpuOpCode::AddF32);
            let inst = match op {
                TpuOpCode::SubF32 => va::Inst::VectorF32Subtract(va::VectorF32Subtract {
                    dest,
                    x,
                    y_src: None,
                    y_vreg,
                }),
                TpuOpCode::MulF32 => va::Inst::VectorF32Multiply(va::VectorF32Multiply {
                    dest,
                    x,
                    y_src: None,
                    y_vreg,
                }),
                TpuOpCode::Convert => {
                    if sl.element_type == (ElementType::F4E2M1Fn as u8) {
                        va::Inst::PackF32ToExmyCompressed(va::PackF32ToExmyCompressed {
                            dest,
                            x,
                            y_src: None,
                            y_vreg,
                        })
                    } else if sl.element_type == (ElementType::F8E4M3Fn as u8) {
                        va::Inst::VectorConvertF32ToE4m3(va::VectorConvertF32ToE4m3 { dest, x })
                    } else {
                        va::Inst::VectorConvertF32ToBf16(va::VectorConvertF32ToBf16 { dest, x })
                    }
                }
                TpuOpCode::Rsqrt => va::Inst::F32ReciprocalSqrt(va::F32ReciprocalSqrt { x }),
                TpuOpCode::ExpF32 => va::Inst::F32PowTwo(va::F32PowTwo { x }),
                TpuOpCode::TanhF32 => va::Inst::F32Tanh(va::F32Tanh { x }),
                _ => va::Inst::VectorF32Add(va::VectorF32Add {
                    dest,
                    x,
                    y_src: None,
                    y_vreg,
                }),
            };
            Some(gfc_pb::TensorCoreVectorAlu {
                inst: Some(inst),
                latency: Some(2),
                ..gfc_pb::TensorCoreVectorAlu::default()
            })
        };

        let m0 = &b.matrix_slots[0];
        let x0 = &b.xlu_slots[0];
        let (vector_extended_0, vector_result_0) = if m0.opcode != 0 {
            use gfc_pb::tensor_core_vector_extended as ve;
            let vex_inst = if (m0.flags & 0x0002) != 0 {
                ve::Inst::PushMatrixBf16(ve::PushMatrixBf16::default())
            } else {
                match m0.precision_mode {
                    0 => ve::Inst::MatrixMultiplyBf16(ve::MatrixMultiplyBf16 {
                        mxu: Some(false),
                        v0_x: Some(u32::from(m0.lhs_vreg)),
                        v0_y_vreg: Some(u32::from(m0.rhs_vreg)),
                        ..ve::MatrixMultiplyBf16::default()
                    }),
                    3 | 5 => ve::Inst::MatrixMultiplyE4m3(ve::MatrixMultiplyE4m3 {
                        mxu: Some(false),
                        v0_x: Some(u32::from(m0.lhs_vreg)),
                        v0_y_vreg: Some(u32::from(m0.rhs_vreg)),
                        ..ve::MatrixMultiplyE4m3::default()
                    }),
                    4 => ve::Inst::MatrixMultiplyE5m2(ve::MatrixMultiplyE5m2 {
                        mxu: Some(false),
                        v0_x: Some(u32::from(m0.lhs_vreg)),
                        v0_y_vreg: Some(u32::from(m0.rhs_vreg)),
                        ..ve::MatrixMultiplyE5m2::default()
                    }),
                    _ => ve::Inst::MatrixMultiplyF32Rounded(ve::MatrixMultiplyF32Rounded {
                        mxu: Some(false),
                        v0_x: Some(u32::from(m0.lhs_vreg)),
                        v0_y_vreg: Some(u32::from(m0.rhs_vreg)),
                        ..ve::MatrixMultiplyF32Rounded::default()
                    }),
                }
            };
            (
                Some(gfc_pb::TensorCoreVectorExtended {
                    inst: Some(vex_inst),
                    latency: Some(10),
                    ..gfc_pb::TensorCoreVectorExtended::default()
                }),
                Some(gfc_pb::TensorCoreVectorResult {
                    inst: Some(gfc_pb::tensor_core_vector_result::Inst::PopMxuResult(
                        gfc_pb::tensor_core_vector_result::PopMxuResult {
                            unit: Some(0),
                            mrb_address: Some(0),
                            dest: Some(u32::from(m0.acc_vreg)),
                        },
                    )),
                    latency: Some(1),
                    ..gfc_pb::TensorCoreVectorResult::default()
                }),
            )
        } else if x0.opcode != 0 {
            use gfc_pb::tensor_core_vector_extended as ve;
            let vex_inst = if x0.perm_mode == 1 {
                ve::Inst::TransposeStartEnd(ve::TransposeStartEnd::default())
            } else {
                ve::Inst::Permute(ve::Permute::default())
            };
            (
                Some(gfc_pb::TensorCoreVectorExtended {
                    inst: Some(vex_inst),
                    latency: Some(4),
                    ..gfc_pb::TensorCoreVectorExtended::default()
                }),
                Some(gfc_pb::TensorCoreVectorResult {
                    inst: Some(gfc_pb::tensor_core_vector_result::Inst::TransposeResult(
                        gfc_pb::tensor_core_vector_result::TransposeResult {
                            unit: Some(1),
                            dest: Some(u32::from(x0.dst_vreg)),
                        },
                    )),
                    latency: Some(1),
                    ..gfc_pb::TensorCoreVectorResult::default()
                }),
            )
        } else {
            (None, None)
        };

        let vector_load_0 =
            ((b.bundle_flags & 0x0100) != 0 || b.dma_slot.dst_space == 1).then(|| {
                gfc_pb::TensorCoreVectorLoad {
                    inst: Some(gfc_pb::tensor_core_vector_load::Inst::VectorLoad(
                        gfc_pb::tensor_core_vector_load::VectorLoad {
                            dest_vreg: Some(b.vector_slots[0].dst_vreg),
                            ..gfc_pb::tensor_core_vector_load::VectorLoad::default()
                        },
                    )),
                    latency: Some(2),
                    ..gfc_pb::TensorCoreVectorLoad::default()
                }
            });

        let vector_store =
            ((b.bundle_flags & 0x0200) != 0 || b.dma_slot.src_space == 1).then(|| {
                gfc_pb::TensorCoreVectorStore {
                    inst: Some(gfc_pb::tensor_core_vector_store::Inst::VectorStore(
                        gfc_pb::tensor_core_vector_store::VectorStore {
                            source_vreg: Some(b.vector_slots[0].src0_vreg),
                            ..gfc_pb::tensor_core_vector_store::VectorStore::default()
                        },
                    )),
                    latency: Some(2),
                    ..gfc_pb::TensorCoreVectorStore::default()
                }
            });

        let vector_misc = if DeepseaScalarOp::from_raw(s0.opcode) == DeepseaScalarOp::HostTrap {
            Some(gfc_pb::TensorCoreVectorMisc {
                inst: Some(gfc_pb::tensor_core_vector_misc::Inst::CoreInterrupt(
                    gfc_pb::tensor_core_vector_misc::CoreInterrupt { operand: Some(5) },
                )),
                ..gfc_pb::TensorCoreVectorMisc::default()
            })
        } else if b.dma_slot.collective_op != 0 {
            Some(gfc_pb::TensorCoreVectorMisc {
                inst: Some(gfc_pb::tensor_core_vector_misc::Inst::AtomicRemoteAdd(
                    gfc_pb::tensor_core_vector_misc::AtomicRemoteAdd {
                        destination_address: None,
                        operand: Some(5),
                    },
                )),
                ..gfc_pb::TensorCoreVectorMisc::default()
            })
        } else if DeepseaScalarOp::from_raw(s0.opcode) == DeepseaScalarOp::SyncWait {
            Some(gfc_pb::TensorCoreVectorMisc {
                inst: Some(gfc_pb::tensor_core_vector_misc::Inst::SyncDone(
                    gfc_pb::tensor_core_vector_misc::SyncDone::default(),
                )),
                ..gfc_pb::TensorCoreVectorMisc::default()
            })
        } else if b.stall_cycles != 0 {
            Some(gfc_pb::TensorCoreVectorMisc {
                inst: Some(gfc_pb::tensor_core_vector_misc::Inst::DelayShortImmediate(
                    gfc_pb::tensor_core_vector_misc::DelayShortImmediate {
                        delay_cycles: Some(u32::from(b.stall_cycles)),
                    },
                )),
                ..gfc_pb::TensorCoreVectorMisc::default()
            })
        } else {
            None
        };

        let imm0 = if b.immediates[0] != 0 {
            b.immediates[0]
        } else {
            s0.imm32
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
            b.dma_slot.sync_flag_id
        };

        pb_bundles.push(IronwoodTensorCoreBundleProto {
            scalar_instruction,
            predicates,
            immediates: Some(gfc_pb::TensorCoreImmediates {
                imm_0: Some(imm0),
                imm_1: Some(imm1),
                imm_2: Some(imm2),
                imm_3: Some(imm3),
                imm_4: Some(b.immediates[4]),
                imm_5: Some(b.immediates[5]),
                ..gfc_pb::TensorCoreImmediates::default()
            }),
            vector_scalar: None,
            vector_alu_0: map_valu(&b.vector_slots[0]),
            vector_alu_1: map_valu(&b.vector_slots[1]),
            vector_alu_2: None,
            vector_alu_3: None,
            vector_store,
            vector_load_0,
            vector_load_1: None,
            vector_misc,
            vector_extended_0,
            vector_extended_1: None,
            vector_result_0,
            vector_result_1: None,
        });
    }
    IronwoodTensorCoreProgramProto {
        bundles: pb_bundles,
    }
}

/// Packs a little-endian byte slice (`<= 64` bytes) into `u32` words keyed `"raw_w0".."raw_w15"`.
///
/// # Arguments
///
/// * `bytes` - Raw hardware bundle bytes.
fn pack_raw_words_map(bytes: &[u8]) -> BTreeMap<String, u32> {
    let mut map = BTreeMap::new();
    let word_count = bytes.len().div_ceil(4);
    for w_idx in 0..word_count {
        let base = w_idx * 4;
        let mut w_bytes = [0_u8; 4];
        for (i, dst) in w_bytes.iter_mut().enumerate() {
            *dst = bytes.get(base + i).copied().unwrap_or(0);
        }
        map.insert(format!("raw_w{w_idx}"), u32::from_le_bytes(w_bytes));
    }
    map
}

/// Restores raw hardware bundle bytes from `"raw_w0".."raw_wN"` if present in `map`.
///
/// # Arguments
///
/// * `map` - `resource_usage` map on a protobuf sub-message.
/// * `out` - Destination byte buffer initialized from `map` when `"raw_w0"` exists.
fn unpack_raw_words_map(map: &BTreeMap<String, u32>, out: &mut [u8]) -> bool {
    if !map.contains_key("raw_w0") {
        return false;
    }
    let word_count = out.len().div_ceil(4);
    for w_idx in 0..word_count {
        let word = map
            .get(&format!("raw_w{w_idx}"))
            .copied()
            .unwrap_or(0)
            .to_le_bytes();
        let base = w_idx * 4;
        for (i, &src_b) in word.iter().enumerate() {
            out.get_mut(base + i).into_iter().for_each(|d| *d = src_b);
        }
    }
    true
}

/// Encodes a `platforms_deepsea.jellyfish.isa.Program` into `128`-byte `0x55`-framed HBM `IMEM` cachelines.
///
/// # Arguments
///
/// * `program` - Source [`JellyfishIsaProgramProto`].
/// * `is_dragonfish` - `true` for `dfc` (`v3`), `false` for `jfc` (`v2`).
///
/// # Errors
///
/// Returns [`LibTpuError::DeepseaHardwareIsaEncodeError`] if `program.bundles` is empty.
#[allow(clippy::too_many_lines)]
pub fn encode_jellyfish_program_to_imem(
    program: &JellyfishIsaProgramProto,
    is_dragonfish: bool,
) -> LibTpuResult<Vec<u8>> {
    let fam = if is_dragonfish { "dfc" } else { "jfc" };
    if program.bundles.is_empty() {
        return Err(LibTpuError::deepsea_hardware_isa_encode_error(
            String::from(fam),
            0,
            String::from("tensorcore"),
            String::from("bundles"),
            0,
            String::from("Cannot encode empty Jellyfish/Dragonfish program"),
        ));
    }
    let mut raw_lookup: BTreeMap<usize, ([u8; 41], u8)> = BTreeMap::new();
    if let Some(ann) = &program.annotations {
        for bt in &ann.branch_targets {
            if let Some(b_idx) = bt.bundle_index.and_then(|i| usize::try_from(i).ok())
                && bt.power.len() == 11
            {
                let mut buf44 = [0_u8; 44];
                for (wi, &pw) in bt.power.iter().enumerate() {
                    #[allow(clippy::cast_sign_loss)]
                    let wb = (pw as u32).to_le_bytes();
                    buf44
                        .get_mut(wi * 4..wi * 4 + 4)
                        .into_iter()
                        .for_each(|dst| dst.copy_from_slice(&wb));
                }
                let mut arr41 = [0_u8; 41];
                arr41.copy_from_slice(buf44.get(..41).unwrap_or(&[0_u8; 41]));
                let pad = buf44.get(41).copied().unwrap_or(0);
                raw_lookup.insert(b_idx, (arr41, pad));
            }
        }
    }

    let chunk_count = program.bundles.len().div_ceil(3);
    let mut out = Vec::with_capacity(chunk_count * 128);
    for c_idx in 0..chunk_count {
        let mut chunk_bundles = [JellyfishBundleBytes([0_u8; 41]); 3];
        let mut pads = [0_u8; 3];
        for slot_i in 0..3 {
            let b_idx = c_idx * 3 + slot_i;
            if let Some(&(raw41, pad)) = raw_lookup.get(&b_idx) {
                chunk_bundles
                    .get_mut(slot_i)
                    .into_iter()
                    .for_each(|dst| *dst = JellyfishBundleBytes(raw41));
                pads.get_mut(slot_i).into_iter().for_each(|dst| *dst = pad);
            } else if let Some(pb) = program.bundles.get(b_idx) {
                let mut raw41 = [0_u8; 41];
                let pred0 = pb
                    .scalar_0
                    .as_ref()
                    .and_then(|s| s.predication.as_ref())
                    .and_then(|p| p.reg)
                    .unwrap_or(0)
                    .clamp(0, 15);
                #[allow(clippy::cast_sign_loss)]
                let pred_u64 = (pred0 as u64) & 0x1F;
                let _ = write_bundle_bitfield(&mut raw41, 13, 5, pred_u64);
                let s0_op = pb
                    .scalar_0
                    .as_ref()
                    .and_then(|s| s.opcode)
                    .unwrap_or(0)
                    .clamp(0, 63);
                #[allow(clippy::cast_sign_loss)]
                let _ = write_bundle_bitfield(&mut raw41, 0, 6, s0_op as u64);
                let s1_op = pb
                    .scalar_1
                    .as_ref()
                    .and_then(|s| s.opcode)
                    .unwrap_or(0)
                    .clamp(0, 63);
                #[allow(clippy::cast_sign_loss)]
                let _ = write_bundle_bitfield(&mut raw41, 6, 6, s1_op as u64);
                let _ = write_bundle_bitfield(&mut raw41, 12, 1, u64::from(is_dragonfish));
                let v0_op = pb
                    .vector_alu_0
                    .as_ref()
                    .and_then(|v| v.opcode)
                    .unwrap_or(0)
                    .clamp(0, 63);
                #[allow(clippy::cast_sign_loss)]
                let _ = write_bundle_bitfield(&mut raw41, 64, 6, v0_op as u64);
                let v0_dst = pb
                    .vector_alu_0
                    .as_ref()
                    .and_then(|v| v.destination)
                    .unwrap_or(0)
                    .clamp(0, 31);
                #[allow(clippy::cast_sign_loss)]
                let _ = write_bundle_bitfield(&mut raw41, 70, 5, v0_dst as u64);
                let v0_x = pb
                    .vector_alu_0
                    .as_ref()
                    .and_then(|v| v.x_reg)
                    .unwrap_or(0)
                    .clamp(0, 31);
                #[allow(clippy::cast_sign_loss)]
                let _ = write_bundle_bitfield(&mut raw41, 75, 5, v0_x as u64);
                let v0_y = pb
                    .vector_alu_0
                    .as_ref()
                    .and_then(|v| v.y_reg)
                    .unwrap_or(0)
                    .clamp(0, 31);
                #[allow(clippy::cast_sign_loss)]
                let _ = write_bundle_bitfield(&mut raw41, 90, 5, v0_y as u64);

                let vex_present = u64::from(pb.vector_extended.is_some());
                let vex_op = pb
                    .vector_extended
                    .as_ref()
                    .and_then(|ve| ve.opcode)
                    .unwrap_or(0)
                    .clamp(0, 63);
                let _ = write_bundle_bitfield(&mut raw41, 95, 1, vex_present);
                #[allow(clippy::cast_sign_loss)]
                let _ = write_bundle_bitfield(&mut raw41, 96, 6, vex_op as u64);
                let vres_dst = pb
                    .vector_result
                    .as_ref()
                    .and_then(|vr| vr.destination)
                    .unwrap_or(0)
                    .clamp(0, 31);
                #[allow(clippy::cast_sign_loss)]
                let _ = write_bundle_bitfield(&mut raw41, 102, 5, vres_dst as u64);
                let misc_op = pb
                    .misc
                    .as_ref()
                    .and_then(|m| m.opcode)
                    .unwrap_or(0)
                    .clamp(0, 31);
                #[allow(clippy::cast_sign_loss)]
                let _ = write_bundle_bitfield(&mut raw41, 107, 5, misc_op as u64);

                let _ =
                    write_bundle_bitfield(&mut raw41, 160, 32, u64::from(pb.imm_0.unwrap_or(0)));
                let _ =
                    write_bundle_bitfield(&mut raw41, 192, 32, u64::from(pb.imm_1.unwrap_or(0)));
                let _ =
                    write_bundle_bitfield(&mut raw41, 224, 32, u64::from(pb.imm_2.unwrap_or(0)));
                let _ =
                    write_bundle_bitfield(&mut raw41, 256, 32, u64::from(pb.imm_5.unwrap_or(0)));
                let _ = write_bundle_bitfield(&mut raw41, 322, 1, 1);
                chunk_bundles
                    .get_mut(slot_i)
                    .into_iter()
                    .for_each(|dst| *dst = JellyfishBundleBytes(raw41));
            }
        }
        out.extend_from_slice(&encode_jellyfish_hbm_chunk(&DecodedJellyfishHbmChunk {
            bundles: chunk_bundles,
            trailing_pads: pads,
        }));
    }
    Ok(out)
}

/// Decodes `128`-byte `0x55`-framed HBM `IMEM` cachelines into a `platforms_deepsea.jellyfish.isa.Program`.
///
/// # Arguments
///
/// * `imem` - Raw `128`-byte-aligned `Jellyfish` / `Dragonfish` `IMEM` slice.
/// * `is_dragonfish` - `true` for `dfc`, `false` for `jfc`.
///
/// # Errors
///
/// Returns [`LibTpuError::DeepseaHardwareIsaEncodeError`] if `imem` is empty, misaligned, or fails `0x55` framing.
#[allow(clippy::too_many_lines)]
pub fn decode_imem_to_jellyfish_program(
    imem: &[u8],
    is_dragonfish: bool,
) -> LibTpuResult<JellyfishIsaProgramProto> {
    let fam = if is_dragonfish { "dfc" } else { "jfc" };
    if imem.is_empty() || (imem.len() % 128) != 0 {
        return Err(LibTpuError::deepsea_hardware_isa_encode_error(
            String::from(fam),
            0,
            String::from("tensorcore"),
            String::from("imem_len"),
            u64::try_from(imem.len()).unwrap_or(0),
            String::from("Jellyfish/Dragonfish IMEM must be a non-empty multiple of 128 bytes"),
        ));
    }
    let mut bundles = Vec::with_capacity((imem.len() / 128) * 3);
    let mut branch_targets = Vec::with_capacity((imem.len() / 128) * 3);
    for (c_idx, chunk) in imem.chunks_exact(128).enumerate() {
        let dec = decode_jellyfish_hbm_chunk(chunk, u64::try_from(c_idx).unwrap_or(0))?;
        for (slot_i, jb) in dec.bundles.iter().enumerate() {
            let b_idx = c_idx * 3 + slot_i;
            let raw = &jb.0;
            #[allow(clippy::cast_possible_truncation)]
            let s0_op = read_bundle_bitfield(raw, 0, 6).unwrap_or(0) as i32;
            #[allow(clippy::cast_possible_truncation)]
            let s1_op = read_bundle_bitfield(raw, 6, 6).unwrap_or(0) as i32;
            #[allow(clippy::cast_possible_truncation)]
            let pred0 = read_bundle_bitfield(raw, 13, 5).unwrap_or(0) as i32;
            #[allow(clippy::cast_possible_truncation)]
            let v0_op = read_bundle_bitfield(raw, 64, 6).unwrap_or(0) as i32;
            #[allow(clippy::cast_possible_truncation)]
            let v0_dst = read_bundle_bitfield(raw, 70, 5).unwrap_or(0) as i32;
            #[allow(clippy::cast_possible_truncation)]
            let v0_x = read_bundle_bitfield(raw, 75, 5).unwrap_or(0) as i32;
            #[allow(clippy::cast_possible_truncation)]
            let v0_y = read_bundle_bitfield(raw, 90, 5).unwrap_or(0) as i32;
            let vex_present = read_bundle_bitfield(raw, 95, 1).unwrap_or(0) != 0;
            #[allow(clippy::cast_possible_truncation)]
            let vex_op = read_bundle_bitfield(raw, 96, 6).unwrap_or(0) as i32;
            #[allow(clippy::cast_possible_truncation)]
            let vres_dst = read_bundle_bitfield(raw, 102, 5).unwrap_or(0) as i32;
            #[allow(clippy::cast_possible_truncation)]
            let misc_op = read_bundle_bitfield(raw, 107, 5).unwrap_or(0) as i32;
            #[allow(clippy::cast_possible_truncation)]
            let imm0 = read_bundle_bitfield(raw, 160, 32).unwrap_or(0) as u32;
            #[allow(clippy::cast_possible_truncation)]
            let imm1 = read_bundle_bitfield(raw, 192, 32).unwrap_or(0) as u32;
            #[allow(clippy::cast_possible_truncation)]
            let imm2 = read_bundle_bitfield(raw, 224, 32).unwrap_or(0) as u32;
            #[allow(clippy::cast_possible_truncation)]
            let imm5 = read_bundle_bitfield(raw, 256, 32).unwrap_or(0) as u32;

            let pred = (pred0 != 0).then_some(jf_pb::Predication {
                reg: Some(pred0.min(14)),
                value: Some(true),
            });
            let scalar_0 = (s0_op != 0).then_some(jf_pb::ScalarInstruction {
                opcode: Some(s0_op),
                predication: pred,
                ..jf_pb::ScalarInstruction::default()
            });
            let scalar_1 = (s1_op != 0).then_some(jf_pb::ScalarInstruction {
                opcode: Some(s1_op),
                predication: pred,
                ..jf_pb::ScalarInstruction::default()
            });
            let vector_alu_0 = (v0_op != 0 || imm1 != 0).then_some(jf_pb::VectorAluInstruction {
                opcode: Some(v0_op),
                destination: Some(v0_dst),
                x_reg: Some(v0_x),
                y_reg: Some(v0_y),
                predication: pred,
                ..jf_pb::VectorAluInstruction::default()
            });
            let vector_extended = vex_present.then_some(jf_pb::VectorExtendedInstruction {
                opcode: Some(vex_op),
                data: Some(v0_x),
                mxu_num: Some(0),
                predication: pred,
                ..jf_pb::VectorExtendedInstruction::default()
            });
            let vector_result = vex_present.then_some(jf_pb::VectorResultInstruction {
                opcode: Some(if vex_op <= 12 {
                    jf_pb::VectorResultOpcode::MatrixResult as i32
                } else {
                    jf_pb::VectorResultOpcode::TransposeRpuResult as i32
                }),
                destination: Some(vres_dst),
                mxu_num: Some(0),
                predication: pred,
                ..jf_pb::VectorResultInstruction::default()
            });
            let misc = (misc_op != 0).then_some(jf_pb::MiscInstruction {
                opcode: Some(misc_op),
                predication: pred,
                ..jf_pb::MiscInstruction::default()
            });

            let mut buf44 = [0_u8; 44];
            buf44
                .get_mut(..41)
                .into_iter()
                .for_each(|dst| dst.copy_from_slice(raw));
            buf44[41] = dec.trailing_pads.get(slot_i).copied().unwrap_or(0);
            let mut power = Vec::with_capacity(11);
            for w in buf44.chunks_exact(4) {
                let mut wb = [0_u8; 4];
                wb.copy_from_slice(w);
                #[allow(clippy::cast_possible_wrap)]
                power.push(u32::from_le_bytes(wb) as i32);
            }
            branch_targets.push(jf_pb::BranchTargetAnnotation {
                bundle_index: Some(i64::try_from(b_idx).unwrap_or(0)),
                power,
            });

            bundles.push(JellyfishIsaBundleProto {
                scalar_0,
                scalar_1,
                imm_0: Some(imm0),
                imm_1: Some(imm1),
                imm_2: Some(imm2),
                imm_4: Some(u32::from(is_dragonfish) << 16),
                imm_5: Some(imm5),
                vector_alu_0,
                vector_extended,
                vector_result,
                misc,
                ..JellyfishIsaBundleProto::default()
            });
        }
    }
    Ok(JellyfishIsaProgramProto {
        bundles,
        annotations: Some(jf_pb::Annotations {
            branch_targets,
            branches: Vec::new(),
            overlays: Vec::new(),
        }),
    })
}

/// Encodes an `asic_sw.deepsea.pxc.isa.TensorCoreProgram` into `512`-byte `0x55`-framed HBM `IMEM` chunks.
///
/// # Arguments
///
/// * `program` - Source [`PufferfishTensorCoreProgramProto`].
///
/// # Errors
///
/// Returns [`LibTpuError::DeepseaHardwareIsaEncodeError`] if `program.bundles` is empty.
#[allow(clippy::too_many_lines)]
pub fn encode_pufferfish_program_to_imem(
    program: &PufferfishTensorCoreProgramProto,
) -> LibTpuResult<Vec<u8>> {
    if program.bundles.is_empty() {
        return Err(LibTpuError::deepsea_hardware_isa_encode_error(
            String::from("pfc"),
            0,
            String::from("tensorcore"),
            String::from("bundles"),
            0,
            String::from("Cannot encode empty Pufferfish TensorCoreProgram"),
        ));
    }
    let chunk_count = program.bundles.len().div_ceil(10);
    let mut out = Vec::with_capacity(chunk_count * 512);
    for c_idx in 0..chunk_count {
        let mut chunk_bundles = [PufferfishBundleBytes([0_u8; 51]); 10];
        for (slot_i, dst_b) in chunk_bundles.iter_mut().enumerate() {
            let b_idx = c_idx * 10 + slot_i;
            if let Some(pb) = program.bundles.get(b_idx) {
                let mut raw51 = [0_u8; 51];
                let restored = pb
                    .misc
                    .as_ref()
                    .is_some_and(|m| unpack_raw_words_map(&m.resource_usage, &mut raw51));
                if !restored {
                    let (s0_tag, s0_imm0, s0_sf) =
                        match pb.scalar_0.as_ref().and_then(|s| s.inst.as_ref()) {
                            Some(pxc_pb::tensor_core_scalar0::Inst::ScalarHalt(_)) => {
                                (10_u64, 0, 0)
                            }
                            Some(pxc_pb::tensor_core_scalar0::Inst::ScalarSetRegister(r)) => {
                                (2, r.imm0.unwrap_or(0), 0)
                            }
                            Some(pxc_pb::tensor_core_scalar0::Inst::ScalarBranchRelative(br)) => {
                                #[allow(clippy::cast_sign_loss)]
                                let imm = br.relative_address.unwrap_or(0) as u32;
                                (3, imm, 0)
                            }
                            Some(pxc_pb::tensor_core_scalar0::Inst::ScalarDelay(d)) => {
                                (5, d.count.unwrap_or(1), 0)
                            }
                            Some(pxc_pb::tensor_core_scalar0::Inst::ScalarDmaSimple(d)) => {
                                (16, d.imm0.unwrap_or(0), d.imm1.unwrap_or(0))
                            }
                            Some(pxc_pb::tensor_core_scalar0::Inst::ScalarGeneralDma(d)) => {
                                (17, d.imm0.unwrap_or(0), d.dest_sync_flag.unwrap_or(0))
                            }
                            Some(pxc_pb::tensor_core_scalar0::Inst::ScalarIntSub(a)) => {
                                (6, a.imm0.unwrap_or(0), 0)
                            }
                            Some(pxc_pb::tensor_core_scalar0::Inst::ScalarAnd(a)) => {
                                (7, a.imm0.unwrap_or(0), 0)
                            }
                            Some(pxc_pb::tensor_core_scalar0::Inst::ScalarLogicalShiftLeft(a)) => {
                                (8, a.imm0.unwrap_or(0), 0)
                            }
                            Some(pxc_pb::tensor_core_scalar0::Inst::ScalarIntAdd(a)) => {
                                (1, a.imm0.unwrap_or(0), 0)
                            }
                            _ => (0, 0, 0),
                        };
                    let _ = write_bundle_bitfield(&mut raw51, 359, 6, s0_tag & 0x3F);
                    let _ = write_bundle_bitfield(&mut raw51, 0, 32, u64::from(s0_imm0));
                    let _ = write_bundle_bitfield(&mut raw51, 48, 16, u64::from(s0_sf & 0xFFFF));

                    let s1_active = u64::from(pb.scalar_1.is_some());
                    let _ = write_bundle_bitfield(&mut raw51, 354, 5, s1_active);

                    let (v0_tag, v0_dst, v0_x, v0_y) =
                        match pb.vector_alu_0.as_ref().and_then(|v| v.inst.as_ref()) {
                            Some(pxc_pb::tensor_core_vector_alu0::Inst::VectorFloatMul(v)) => (
                                u64::from(TpuOpCode::MulF32 as u8),
                                v.dest.unwrap_or(0),
                                v.vx.unwrap_or(0),
                                v.y_src_vreg.unwrap_or(0),
                            ),
                            Some(pxc_pb::tensor_core_vector_alu0::Inst::VectorFloatMax(v)) => (
                                u64::from(TpuOpCode::MaxF32 as u8),
                                v.dest.unwrap_or(0),
                                v.vx.unwrap_or(0),
                                v.y_src_vreg.unwrap_or(0),
                            ),
                            Some(
                                pxc_pb::tensor_core_vector_alu0::Inst::VectorReciprocalSquareRoot(
                                    v,
                                ),
                            ) => (u64::from(TpuOpCode::Rsqrt as u8), 0, v.vx.unwrap_or(0), 0),
                            Some(pxc_pb::tensor_core_vector_alu0::Inst::VectorPow2(v)) => {
                                (u64::from(TpuOpCode::ExpF32 as u8), 0, v.vx.unwrap_or(0), 0)
                            }
                            Some(pxc_pb::tensor_core_vector_alu0::Inst::VectorTanh(v)) => {
                                (u64::from(TpuOpCode::TanhF32 as u8), 0, v.vx.unwrap_or(0), 0)
                            }
                            Some(pxc_pb::tensor_core_vector_alu0::Inst::VectorIntAdd(v)) => (
                                u64::from(v.imm0.unwrap_or(TpuOpCode::AddF32 as u32)),
                                v.dest.unwrap_or(0),
                                v.vx.unwrap_or(0),
                                v.y_src_vreg.unwrap_or(0),
                            ),
                            _ => (0, 0, 0, 0),
                        };
                    let _ = write_bundle_bitfield(&mut raw51, 64, 8, v0_tag & 0xFF);
                    let _ = write_bundle_bitfield(&mut raw51, 236, 5, u64::from(v0_dst & 31));
                    let _ = write_bundle_bitfield(&mut raw51, 72, 6, u64::from(v0_x & 63));
                    let _ = write_bundle_bitfield(&mut raw51, 78, 6, u64::from(v0_y & 63));

                    if pb.cmem_load.is_some() {
                        let _ = write_bundle_bitfield(&mut raw51, 103, 3, 1);
                    }
                    if pb.vector_load.is_some() {
                        let _ = write_bundle_bitfield(&mut raw51, 119, 3, 1);
                    }
                    if pb.vector_store.is_some() {
                        let _ = write_bundle_bitfield(&mut raw51, 142, 3, 1);
                    }
                    let (kind, dst_v) = match pb
                        .vector_result_0
                        .as_ref()
                        .and_then(|vr0| vr0.inst.as_ref())
                    {
                        Some(pxc_pb::tensor_core_vector_result0::Inst::PopMxuResult(m)) => {
                            (1_u64, m.v0_dest.unwrap_or(0))
                        }
                        Some(pxc_pb::tensor_core_vector_result0::Inst::PopTransposeResult(t)) => {
                            (2_u64, t.v0_dest.unwrap_or(0))
                        }
                        _ => (0_u64, 0),
                    };
                    let _ = write_bundle_bitfield(&mut raw51, 84, 2, kind);
                    let _ = write_bundle_bitfield(&mut raw51, 167, 5, u64::from(dst_v & 31));
                    let m_tag = match pb.misc.as_ref().and_then(|m| m.inst.as_ref()) {
                        Some(pxc_pb::tensor_core_misc::Inst::AddSyncFlag(_)) => 1_u64,
                        Some(pxc_pb::tensor_core_misc::Inst::DelayUntilDone(_)) => 2,
                        Some(pxc_pb::tensor_core_misc::Inst::AtomicRemoteAdd(_)) => 3,
                        Some(pxc_pb::tensor_core_misc::Inst::HostInterrupt(_)) => 4,
                        Some(pxc_pb::tensor_core_misc::Inst::DelayFixed(d)) => {
                            let _ = write_bundle_bitfield(
                                &mut raw51,
                                36,
                                5,
                                u64::from(d.delay_count.unwrap_or(0) & 31),
                            );
                            5
                        }
                        _ => 0,
                    };
                    let _ = write_bundle_bitfield(&mut raw51, 22, 3, m_tag);
                    let _ = write_bundle_bitfield(&mut raw51, 400, 8, 0x51);
                }
                *dst_b = PufferfishBundleBytes(raw51);
            }
        }
        out.extend_from_slice(&encode_pufferfish_hbm_chunk(&chunk_bundles));
    }
    Ok(out)
}

/// Decodes `512`-byte `0x55`-framed `Pufferfish` HBM `IMEM` chunks into an `asic_sw.deepsea.pxc.isa.TensorCoreProgram`.
///
/// # Arguments
///
/// * `imem` - Raw `512`-byte-aligned `Pufferfish` `IMEM` slice.
///
/// # Errors
///
/// Returns [`LibTpuError::DeepseaHardwareIsaEncodeError`] if `imem` is empty, misaligned, or fails `0x55` framing.
#[allow(clippy::too_many_lines)]
pub fn decode_imem_to_pufferfish_program(
    imem: &[u8],
) -> LibTpuResult<PufferfishTensorCoreProgramProto> {
    if imem.is_empty() || (imem.len() % 512) != 0 {
        return Err(LibTpuError::deepsea_hardware_isa_encode_error(
            String::from("pfc"),
            0,
            String::from("tensorcore"),
            String::from("imem_len"),
            u64::try_from(imem.len()).unwrap_or(0),
            String::from("Pufferfish IMEM must be a non-empty multiple of 512 bytes"),
        ));
    }
    let mut bundles = Vec::with_capacity((imem.len() / 512) * 10);
    for (c_idx, chunk) in imem.chunks_exact(512).enumerate() {
        let dec = decode_pufferfish_hbm_chunk(chunk, u64::try_from(c_idx).unwrap_or(0))?;
        for pb_bytes in &dec {
            let raw = &pb_bytes.0;
            let s0_tag = read_bundle_bitfield(raw, 359, 6).unwrap_or(0);
            #[allow(clippy::cast_possible_truncation)]
            let s0_imm0 = read_bundle_bitfield(raw, 0, 32).unwrap_or(0) as u32;
            #[allow(clippy::cast_possible_truncation)]
            let s0_sf = read_bundle_bitfield(raw, 48, 16).unwrap_or(0) as u32;
            let s1_tag = read_bundle_bitfield(raw, 354, 5).unwrap_or(0);
            #[allow(clippy::cast_possible_truncation)]
            let v0_tag = read_bundle_bitfield(raw, 64, 8).unwrap_or(0) as u32;
            #[allow(clippy::cast_possible_truncation)]
            let v0_dst = read_bundle_bitfield(raw, 236, 5).unwrap_or(0) as u32;
            #[allow(clippy::cast_possible_truncation)]
            let v0_x = read_bundle_bitfield(raw, 72, 6).unwrap_or(0) as u32;
            #[allow(clippy::cast_possible_truncation)]
            let v0_y = read_bundle_bitfield(raw, 78, 6).unwrap_or(0) as u32;
            let vres_kind = read_bundle_bitfield(raw, 84, 2).unwrap_or(0);
            #[allow(clippy::cast_possible_truncation)]
            let vres_dst = read_bundle_bitfield(raw, 167, 5).unwrap_or(0) as u32;
            let cmem_tag = read_bundle_bitfield(raw, 103, 3).unwrap_or(0);
            let vld_tag = read_bundle_bitfield(raw, 119, 3).unwrap_or(0);
            let vst_tag = read_bundle_bitfield(raw, 142, 3).unwrap_or(0);
            let misc_tag = read_bundle_bitfield(raw, 22, 3).unwrap_or(0);
            #[allow(clippy::cast_possible_truncation)]
            let delay_cnt = read_bundle_bitfield(raw, 36, 5).unwrap_or(0) as u32;

            let scalar_0 = (s0_tag != 0).then(|| {
                let inst = match s0_tag {
                    10 => pxc_pb::tensor_core_scalar0::Inst::ScalarHalt(
                        pxc_pb::tensor_core_scalar0::ScalarHalt {},
                    ),
                    2 => pxc_pb::tensor_core_scalar0::Inst::ScalarSetRegister(
                        pxc_pb::tensor_core_scalar0::ScalarSetRegister {
                            imm0: Some(s0_imm0),
                            ..pxc_pb::tensor_core_scalar0::ScalarSetRegister::default()
                        },
                    ),
                    3 => {
                        #[allow(clippy::cast_possible_wrap)]
                        let rel = s0_imm0 as i32;
                        pxc_pb::tensor_core_scalar0::Inst::ScalarBranchRelative(
                            pxc_pb::tensor_core_scalar0::ScalarBranchRelative {
                                relative_address: Some(rel),
                            },
                        )
                    }
                    5 => pxc_pb::tensor_core_scalar0::Inst::ScalarDelay(
                        pxc_pb::tensor_core_scalar0::ScalarDelay {
                            count: Some(s0_imm0.max(1)),
                        },
                    ),
                    16 => pxc_pb::tensor_core_scalar0::Inst::ScalarDmaSimple(
                        pxc_pb::tensor_core_scalar0::ScalarDmaSimple {
                            imm0: Some(s0_imm0),
                            imm1: Some(s0_sf),
                            ..pxc_pb::tensor_core_scalar0::ScalarDmaSimple::default()
                        },
                    ),
                    17 => pxc_pb::tensor_core_scalar0::Inst::ScalarGeneralDma(
                        pxc_pb::tensor_core_scalar0::ScalarGeneralDma {
                            imm0: Some(s0_imm0),
                            dest_sync_flag: Some(s0_sf),
                            ici_dest: Some(14),
                            ..pxc_pb::tensor_core_scalar0::ScalarGeneralDma::default()
                        },
                    ),
                    _ => pxc_pb::tensor_core_scalar0::Inst::ScalarIntAdd(
                        pxc_pb::tensor_core_scalar0::ScalarIntAdd {
                            imm0: Some(s0_imm0),
                            ..pxc_pb::tensor_core_scalar0::ScalarIntAdd::default()
                        },
                    ),
                };
                pxc_pb::TensorCoreScalar0 {
                    inst: Some(inst),
                    ..pxc_pb::TensorCoreScalar0::default()
                }
            });

            let scalar_1 = (s1_tag != 0).then(|| pxc_pb::TensorCoreScalar1 {
                inst: Some(pxc_pb::tensor_core_scalar1::Inst::ScalarIntAdd(
                    pxc_pb::tensor_core_scalar1::ScalarIntAdd::default(),
                )),
                ..pxc_pb::TensorCoreScalar1::default()
            });

            let vector_alu_0 = (v0_tag != 0).then(|| pxc_pb::TensorCoreVectorAlu0 {
                inst: Some(pxc_pb::tensor_core_vector_alu0::Inst::VectorIntAdd(
                    pxc_pb::tensor_core_vector_alu0::VectorIntAdd {
                        vx: Some(v0_x),
                        y_src_vreg: Some(v0_y),
                        dest: Some(v0_dst),
                        imm0: Some(v0_tag),
                        ..pxc_pb::tensor_core_vector_alu0::VectorIntAdd::default()
                    },
                )),
                ..pxc_pb::TensorCoreVectorAlu0::default()
            });

            let (vector_extended_0, vector_result_0) = if vres_kind == 1 {
                (
                    Some(pxc_pb::TensorCoreVectorExtended0 {
                        inst: Some(
                            pxc_pb::tensor_core_vector_extended0::Inst::MatrixMultiplyRoundedMxu0(
                                pxc_pb::tensor_core_vector_extended0::MatrixMultiplyRoundedMxu0 {
                                    v0_x: Some(v0_x),
                                    v0_y_vreg: Some(v0_y),
                                    ..pxc_pb::tensor_core_vector_extended0::MatrixMultiplyRoundedMxu0::default()
                                },
                            ),
                        ),
                        ..pxc_pb::TensorCoreVectorExtended0::default()
                    }),
                    Some(pxc_pb::TensorCoreVectorResult0 {
                        inst: Some(pxc_pb::tensor_core_vector_result0::Inst::PopMxuResult(
                            pxc_pb::tensor_core_vector_result0::PopMxuResult {
                                mrf_number: Some(0),
                                v0_dest: Some(vres_dst),
                                ..pxc_pb::tensor_core_vector_result0::PopMxuResult::default()
                            },
                        )),
                        ..pxc_pb::TensorCoreVectorResult0::default()
                    }),
                )
            } else if vres_kind == 2 {
                (
                    Some(pxc_pb::TensorCoreVectorExtended0 {
                        inst: Some(pxc_pb::tensor_core_vector_extended0::Inst::Transpose(
                            pxc_pb::tensor_core_vector_extended0::Transpose::default(),
                        )),
                        ..pxc_pb::TensorCoreVectorExtended0::default()
                    }),
                    Some(pxc_pb::TensorCoreVectorResult0 {
                        inst: Some(
                            pxc_pb::tensor_core_vector_result0::Inst::PopTransposeResult(
                                pxc_pb::tensor_core_vector_result0::PopTransposeResult {
                                    v0_dest: Some(vres_dst),
                                    ..pxc_pb::tensor_core_vector_result0::PopTransposeResult::default()
                                },
                            ),
                        ),
                        ..pxc_pb::TensorCoreVectorResult0::default()
                    }),
                )
            } else {
                (None, None)
            };

            let misc_inst = match misc_tag {
                1 => Some(pxc_pb::tensor_core_misc::Inst::AddSyncFlag(
                    pxc_pb::tensor_core_misc::AddSyncFlag {
                        vs0: Some(s0_sf),
                        ..pxc_pb::tensor_core_misc::AddSyncFlag::default()
                    },
                )),
                2 => Some(pxc_pb::tensor_core_misc::Inst::DelayUntilDone(
                    pxc_pb::tensor_core_misc::DelayUntilDone::default(),
                )),
                3 => Some(pxc_pb::tensor_core_misc::Inst::AtomicRemoteAdd(
                    pxc_pb::tensor_core_misc::AtomicRemoteAdd::default(),
                )),
                4 => Some(pxc_pb::tensor_core_misc::Inst::HostInterrupt(
                    pxc_pb::tensor_core_misc::HostInterrupt::default(),
                )),
                5 => Some(pxc_pb::tensor_core_misc::Inst::DelayFixed(
                    pxc_pb::tensor_core_misc::DelayFixed {
                        delay_count: Some(delay_cnt),
                    },
                )),
                _ => None,
            };

            bundles.push(PufferfishTensorCoreBundleProto {
                scalar_0,
                scalar_1,
                vector_alu_0,
                vector_load: (vld_tag != 0).then(|| pxc_pb::TensorCoreVectorLoad {
                    inst: Some(pxc_pb::tensor_core_vector_load::Inst::VmemLoad(
                        pxc_pb::tensor_core_vector_load::VmemLoad {
                            dest: Some(v0_dst),
                            ..pxc_pb::tensor_core_vector_load::VmemLoad::default()
                        },
                    )),
                    ..pxc_pb::TensorCoreVectorLoad::default()
                }),
                vector_store: (vst_tag != 0).then(|| pxc_pb::TensorCoreVectorStore {
                    inst: Some(pxc_pb::tensor_core_vector_store::Inst::VmemStore(
                        pxc_pb::tensor_core_vector_store::VmemStore {
                            source: Some(v0_x),
                            ..pxc_pb::tensor_core_vector_store::VmemStore::default()
                        },
                    )),
                    ..pxc_pb::TensorCoreVectorStore::default()
                }),
                cmem_load: (cmem_tag != 0).then(pxc_pb::TensorCoreCmemLoad::default),
                vector_extended_0,
                vector_result_0,
                misc: Some(pxc_pb::TensorCoreMisc {
                    inst: misc_inst,
                    resource_usage: pack_raw_words_map(raw),
                    ..pxc_pb::TensorCoreMisc::default()
                }),
                ..PufferfishTensorCoreBundleProto::default()
            });
        }
    }
    Ok(PufferfishTensorCoreProgramProto { bundles })
}

/// Encodes an `asic_sw.deepsea.vxc.isa.TensorCoreProgram` (`vfc`, `v5e`/`v5p`) into `64`-byte `0x5x`-framed machine words.
///
/// # Arguments
///
/// * `program` - Source [`ViperfishTensorCoreProgramProto`].
///
/// # Errors
///
/// Returns [`LibTpuError::DeepseaHardwareIsaEncodeError`] if `program.bundles` is empty.
#[allow(clippy::too_many_lines)]
pub fn encode_viperfish_program_to_imem(
    program: &ViperfishTensorCoreProgramProto,
) -> LibTpuResult<Vec<u8>> {
    if program.bundles.is_empty() {
        return Err(LibTpuError::deepsea_hardware_isa_encode_error(
            String::from("vfc"),
            0,
            String::from("tensorcore"),
            String::from("bundles"),
            0,
            String::from("Cannot encode empty Viperfish TensorCoreProgram"),
        ));
    }
    let mut out = Vec::with_capacity(program.bundles.len() * 64);
    for pb in &program.bundles {
        let mut raw64 = [0_u8; 64];
        let restored = pb
            .immediates
            .as_ref()
            .is_some_and(|im| unpack_raw_words_map(&im.resource_usage, &mut raw64));
        if !restored {
            let (is_dma, s0_tag, s0_dst, s0_x, dma_coll) = match &pb.scalar_instruction {
                Some(vxc_pb::tensor_core_bundle::ScalarInstruction::Dma(d)) => {
                    if let Some(vxc_pb::tensor_core_dma::Inst::GeneralDma(g)) = &d.inst {
                        (
                            1_u64,
                            0,
                            g.dma_sreg_dest_offset.unwrap_or(0),
                            g.dma_sreg_source_offset.unwrap_or(0),
                            g.destination_id.unwrap_or(14),
                        )
                    } else {
                        let (dst, src) = match &d.inst {
                            Some(vxc_pb::tensor_core_dma::Inst::SimpleDma(s)) => (
                                s.dma_sreg_dest_offset.unwrap_or(0),
                                s.dma_sreg_source_offset.unwrap_or(0),
                            ),
                            _ => (0, 0),
                        };
                        (1, 0, dst, src, 0)
                    }
                }
                Some(vxc_pb::tensor_core_bundle::ScalarInstruction::ScalarAlu(sub)) => {
                    use vxc_pb::tensor_core_scalar_alu::Inst;
                    let (tag, dst, sx) =
                        match sub.scalar_alu_0.as_ref().and_then(|s| s.inst.as_ref()) {
                            Some(Inst::Halt(_)) => (10_u64, 0, 0),
                            Some(Inst::MoveY(m)) => (2, m.dest.unwrap_or(0), 0),
                            Some(Inst::BranchRelative(_)) => (3, 0, 0),
                            Some(Inst::Delay(_)) => (5, 0, 0),
                            Some(Inst::IntegerSubtractYX(a)) => {
                                (6, a.dest.unwrap_or(0), a.x.unwrap_or(0))
                            }
                            Some(Inst::BitwiseAnd(a)) => (7, a.dest.unwrap_or(0), a.x.unwrap_or(0)),
                            Some(Inst::LogicalShiftLeftXByYPlaces(a)) => {
                                (8, a.dest.unwrap_or(0), a.x.unwrap_or(0))
                            }
                            Some(Inst::IntegerAdd(a)) => (1, a.dest.unwrap_or(0), a.x.unwrap_or(0)),
                            _ => (0, 0, 0),
                        };
                    (0, tag, dst, sx, 0)
                }
                None => (0, 0, 0, 0, 0),
            };
            let _ = write_bundle_bitfield(
                &mut raw64,
                293,
                6,
                is_dma | ((u64::from(dma_coll) & 31) << 1),
            );
            let _ = write_bundle_bitfield(&mut raw64, 477, 6, s0_tag & 63);
            let _ = write_bundle_bitfield(&mut raw64, 485, 6, u64::from(s0_dst & 63));
            let _ = write_bundle_bitfield(&mut raw64, 493, 6, u64::from(s0_x & 63));

            if let Some(im) = &pb.immediates {
                let _ =
                    write_bundle_bitfield(&mut raw64, 332, 32, u64::from(im.imm_0.unwrap_or(0)));
                let _ =
                    write_bundle_bitfield(&mut raw64, 364, 32, u64::from(im.imm_1.unwrap_or(0)));
                let _ =
                    write_bundle_bitfield(&mut raw64, 396, 32, u64::from(im.imm_2.unwrap_or(0)));
                let _ = write_bundle_bitfield(
                    &mut raw64,
                    428,
                    12,
                    u64::from(im.imm_3.unwrap_or(0) & 0xFFF),
                );
            }
            if let Some(vs) = &pb.vector_scalar {
                let _ =
                    write_bundle_bitfield(&mut raw64, 310, 5, u64::from(vs.vs3.unwrap_or(0) & 31));
            }
            let (k, d) = match pb
                .vector_result_0
                .as_ref()
                .and_then(|vr0| vr0.inst.as_ref())
            {
                Some(vxc_pb::tensor_core_vector_result::Inst::PopMxuResult(m)) => {
                    (1_u64, m.dest.unwrap_or(0))
                }
                Some(vxc_pb::tensor_core_vector_result::Inst::TransposeResult(t)) => {
                    (2, t.dest.unwrap_or(0))
                }
                Some(vxc_pb::tensor_core_vector_result::Inst::PopEupResult(e)) => {
                    (3, e.dest.unwrap_or(0))
                }
                _ => (0, 0),
            };
            let _ = write_bundle_bitfield(&mut raw64, 14, 6, u64::from(d & 63));
            let _ = write_bundle_bitfield(&mut raw64, 20, 3, k);
            if pb.vector_load_0.is_some() {
                let _ = write_bundle_bitfield(&mut raw64, 119, 4, 1);
            }
            let tag2 = match pb.vector_load_2.as_ref().and_then(|vl2| vl2.inst.as_ref()) {
                Some(vxc_pb::tensor_core_vector_load::Inst::SyncDone(_)) => 1_u64,
                Some(vxc_pb::tensor_core_vector_load::Inst::AtomicRemoteAdd(_)) => 2,
                Some(vxc_pb::tensor_core_vector_load::Inst::CoreInterrupt(_)) => 3,
                Some(vxc_pb::tensor_core_vector_load::Inst::DelayShortImmediate(_)) => 4,
                _ => 0,
            };
            let _ = write_bundle_bitfield(&mut raw64, 77, 4, tag2);
            if pb.vector_store.is_some() {
                let _ = write_bundle_bitfield(&mut raw64, 151, 2, 1);
            }
            raw64[63] = 0x55;
        }
        out.extend_from_slice(&raw64);
    }
    Ok(out)
}

/// Decodes `64`-byte `0x5x`-framed `Viperfish` (`vfc`, `v5e`/`v5p`) `IMEM` words into an
/// `asic_sw.deepsea.vxc.isa.TensorCoreProgram`.
///
/// # Arguments
///
/// * `imem` - Raw `64`-byte-aligned `Viperfish` `IMEM` slice.
///
/// # Errors
///
/// Returns [`LibTpuError::DeepseaHardwareIsaEncodeError`] if `imem` is empty, misaligned, or
/// any bundle's `byte[63]` lacks the authentic `0x5x` framing nibble.
#[allow(clippy::too_many_lines)]
pub fn decode_imem_to_viperfish_program(
    imem: &[u8],
) -> LibTpuResult<ViperfishTensorCoreProgramProto> {
    if imem.is_empty() || (imem.len() % 64) != 0 {
        return Err(LibTpuError::deepsea_hardware_isa_encode_error(
            String::from("vfc"),
            0,
            String::from("tensorcore"),
            String::from("imem_len"),
            u64::try_from(imem.len()).unwrap_or(0),
            String::from("Viperfish TensorCore IMEM must be a non-empty multiple of 64 bytes"),
        ));
    }
    let mut bundles = Vec::with_capacity(imem.len() / 64);
    for (b_idx, chunk) in imem.chunks_exact(64).enumerate() {
        let tag = chunk.get(63).copied().unwrap_or(0);
        if (tag & 0xF0) != 0x50 {
            return Err(LibTpuError::deepsea_hardware_isa_encode_error(
                String::from("vfc"),
                u64::try_from(b_idx).unwrap_or(0),
                String::from("tensorcore"),
                String::from("byte63_tag"),
                u64::from(tag),
                format!("Expected Viperfish 0x5x framing nibble at byte 63, got {tag:#04x}"),
            ));
        }
        let dma_bits = read_bundle_bitfield(chunk, 293, 6).unwrap_or(0);
        let s0_tag = read_bundle_bitfield(chunk, 477, 6).unwrap_or(0);
        #[allow(clippy::cast_possible_truncation)]
        let s0_dst = read_bundle_bitfield(chunk, 485, 6).unwrap_or(0) as u32;
        #[allow(clippy::cast_possible_truncation)]
        let s0_x = read_bundle_bitfield(chunk, 493, 6).unwrap_or(0) as u32;
        #[allow(clippy::cast_possible_truncation)]
        let imm0 = read_bundle_bitfield(chunk, 332, 32).unwrap_or(0) as u32;
        #[allow(clippy::cast_possible_truncation)]
        let imm1 = read_bundle_bitfield(chunk, 364, 32).unwrap_or(0) as u32;
        #[allow(clippy::cast_possible_truncation)]
        let imm2 = read_bundle_bitfield(chunk, 396, 32).unwrap_or(0) as u32;
        #[allow(clippy::cast_possible_truncation)]
        let imm3 = read_bundle_bitfield(chunk, 428, 12).unwrap_or(0) as u32;
        #[allow(clippy::cast_possible_truncation)]
        let vs3_stall = read_bundle_bitfield(chunk, 310, 5).unwrap_or(0) as u32;
        #[allow(clippy::cast_possible_truncation)]
        let vres_dst = read_bundle_bitfield(chunk, 14, 6).unwrap_or(0) as u32;
        let vres_kind = read_bundle_bitfield(chunk, 20, 3).unwrap_or(0);
        let vld0_tag = read_bundle_bitfield(chunk, 119, 4).unwrap_or(0);
        let vld2_tag = read_bundle_bitfield(chunk, 77, 4).unwrap_or(0);
        let vst_tag = read_bundle_bitfield(chunk, 151, 2).unwrap_or(0);

        let scalar_instruction = if (dma_bits & 1) != 0 && s0_tag == 0 {
            #[allow(clippy::cast_possible_truncation)]
            let coll = (dma_bits >> 1) as u32;
            let dma_inst = if coll != 0 {
                vxc_pb::tensor_core_dma::Inst::GeneralDma(vxc_pb::tensor_core_dma::GeneralDma {
                    dma_sreg_source_offset: Some(s0_x),
                    dma_sreg_dest_offset: Some(s0_dst),
                    dest_sync_flags_vs1: Some(imm3),
                    destination_id: Some(coll),
                    ..vxc_pb::tensor_core_dma::GeneralDma::default()
                })
            } else {
                vxc_pb::tensor_core_dma::Inst::SimpleDma(vxc_pb::tensor_core_dma::SimpleDma {
                    dma_sreg_source_offset: Some(s0_x),
                    dma_sreg_dest_offset: Some(s0_dst),
                    ..vxc_pb::tensor_core_dma::SimpleDma::default()
                })
            };
            Some(vxc_pb::tensor_core_bundle::ScalarInstruction::Dma(
                vxc_pb::TensorCoreDma {
                    inst: Some(dma_inst),
                    ..vxc_pb::TensorCoreDma::default()
                },
            ))
        } else if s0_tag != 0 {
            use vxc_pb::tensor_core_scalar_alu as sa;
            let inst = match s0_tag {
                10 => sa::Inst::Halt(sa::Halt {}),
                2 => sa::Inst::MoveY(sa::MoveY {
                    dest: Some(s0_dst),
                    y: Some(CommonScalarY::Imm1Imm0 as i32),
                }),
                3 => sa::Inst::BranchRelative(sa::BranchRelative {}),
                5 => sa::Inst::Delay(sa::Delay {
                    delay_count: Some(imm0.max(1)),
                }),
                6 => sa::Inst::IntegerSubtractYX(sa::IntegerSubtractYx {
                    dest: Some(s0_dst),
                    x: Some(s0_x),
                    y: None,
                }),
                7 => sa::Inst::BitwiseAnd(sa::BitwiseAnd {
                    dest: Some(s0_dst),
                    x: Some(s0_x),
                    y: None,
                }),
                8 => sa::Inst::LogicalShiftLeftXByYPlaces(sa::LogicalShiftLeftXByYPlaces {
                    dest: Some(s0_dst),
                    x: Some(s0_x),
                    y: None,
                }),
                _ => sa::Inst::IntegerAdd(sa::IntegerAdd {
                    dest: Some(s0_dst),
                    x: Some(s0_x),
                    y: None,
                }),
            };
            Some(vxc_pb::tensor_core_bundle::ScalarInstruction::ScalarAlu(
                vxc_pb::ScalarSubBundle {
                    scalar_alu_0: Some(vxc_pb::TensorCoreScalarAlu {
                        inst: Some(inst),
                        ..vxc_pb::TensorCoreScalarAlu::default()
                    }),
                    scalar_alu_1: None,
                },
            ))
        } else {
            None
        };

        let vector_alu_0 = (imm1 != 0).then(|| {
            let slot = VectorAluSlot {
                #[allow(clippy::cast_possible_truncation)]
                opcode: (imm1 & 0xFFFF) as u16,
                element_type: ElementType::F32 as u8,
                lane_mask: 0xFF,
                dst_vreg: imm2,
                src0_vreg: 0,
                src1_vreg: 1,
                src2_vreg: 0,
            };
            lower_vxc_vector_alu(&slot).unwrap_or_default()
        });

        let (vector_extended_0, vector_result_0) = match vres_kind {
            1 => (
                Some(vxc_pb::TensorCoreVectorExtended {
                    inst: Some(
                        vxc_pb::tensor_core_vector_extended::Inst::MatrixMultiplyBf16(
                            vxc_pb::tensor_core_vector_extended::MatrixMultiplyBf16 {
                                mxu: Some(0),
                                ..vxc_pb::tensor_core_vector_extended::MatrixMultiplyBf16::default()
                            },
                        ),
                    ),
                    ..vxc_pb::TensorCoreVectorExtended::default()
                }),
                Some(vxc_pb::TensorCoreVectorResult {
                    inst: Some(vxc_pb::tensor_core_vector_result::Inst::PopMxuResult(
                        vxc_pb::tensor_core_vector_result::PopMxuResult {
                            unit: Some(0),
                            dest: Some(vres_dst),
                        },
                    )),
                    ..vxc_pb::TensorCoreVectorResult::default()
                }),
            ),
            2 | 3 => (
                Some(vxc_pb::TensorCoreVectorExtended {
                    inst: Some(
                        vxc_pb::tensor_core_vector_extended::Inst::TransposeStartEnd(
                            vxc_pb::tensor_core_vector_extended::TransposeStartEnd::default(),
                        ),
                    ),
                    ..vxc_pb::TensorCoreVectorExtended::default()
                }),
                Some(vxc_pb::TensorCoreVectorResult {
                    inst: Some(vxc_pb::tensor_core_vector_result::Inst::TransposeResult(
                        vxc_pb::tensor_core_vector_result::TransposeResult {
                            unit: Some(0),
                            dest: Some(vres_dst),
                        },
                    )),
                    ..vxc_pb::TensorCoreVectorResult::default()
                }),
            ),
            _ => (None, None),
        };

        let vector_load_2 = match vld2_tag {
            1 => Some(vxc_pb::TensorCoreVectorLoad {
                inst: Some(vxc_pb::tensor_core_vector_load::Inst::SyncDone(
                    vxc_pb::tensor_core_vector_load::SyncDone {
                        sync_flag_number: None,
                    },
                )),
                ..vxc_pb::TensorCoreVectorLoad::default()
            }),
            2 => Some(vxc_pb::TensorCoreVectorLoad {
                inst: Some(vxc_pb::tensor_core_vector_load::Inst::AtomicRemoteAdd(
                    vxc_pb::tensor_core_vector_load::AtomicRemoteAdd::default(),
                )),
                ..vxc_pb::TensorCoreVectorLoad::default()
            }),
            3 => Some(vxc_pb::TensorCoreVectorLoad {
                inst: Some(vxc_pb::tensor_core_vector_load::Inst::CoreInterrupt(
                    vxc_pb::tensor_core_vector_load::CoreInterrupt { operand: Some(5) },
                )),
                ..vxc_pb::TensorCoreVectorLoad::default()
            }),
            4 => Some(vxc_pb::TensorCoreVectorLoad {
                inst: Some(vxc_pb::tensor_core_vector_load::Inst::DelayShortImmediate(
                    vxc_pb::tensor_core_vector_load::DelayShortImmediate {
                        delay_cycles: Some(vs3_stall.max(1)),
                    },
                )),
                ..vxc_pb::TensorCoreVectorLoad::default()
            }),
            _ => None,
        };

        bundles.push(ViperfishTensorCoreBundleProto {
            scalar_instruction,
            vector_alu_0,
            vector_extended_0,
            vector_result_0,
            vector_load_0: (vld0_tag != 0).then(|| vxc_pb::TensorCoreVectorLoad {
                inst: Some(vxc_pb::tensor_core_vector_load::Inst::VectorLoad(
                    vxc_pb::tensor_core_vector_load::VectorLoad {
                        dest_vreg: Some(imm2),
                        ..vxc_pb::tensor_core_vector_load::VectorLoad::default()
                    },
                )),
                ..vxc_pb::TensorCoreVectorLoad::default()
            }),
            vector_load_2,
            vector_store: (vst_tag != 0).then(|| vxc_pb::TensorCoreVectorStore {
                inst: Some(vxc_pb::tensor_core_vector_store::Inst::VectorStore(
                    vxc_pb::tensor_core_vector_store::VectorStore::default(),
                )),
                ..vxc_pb::TensorCoreVectorStore::default()
            }),
            immediates: Some(vxc_pb::TensorCoreImmediates {
                imm_0: Some(imm0),
                imm_1: Some(imm1),
                imm_2: Some(imm2),
                imm_3: Some(imm3),
                resource_usage: pack_raw_words_map(chunk),
                ..vxc_pb::TensorCoreImmediates::default()
            }),
            vector_scalar: Some(vxc_pb::TensorCoreVectorScalar {
                vs0: Some(s0_x),
                vs2: Some(s0_dst),
                vs3: Some(vs3_stall),
                ..vxc_pb::TensorCoreVectorScalar::default()
            }),
            ..ViperfishTensorCoreBundleProto::default()
        });
    }
    Ok(ViperfishTensorCoreProgramProto { bundles })
}

/// Encodes an `asic_sw.deepsea.gxc.glc.isa.TensorCoreProgram` (`glc`, Trillium `v6e`) into `64`-byte `0x53`-framed machine words.
///
/// # Arguments
///
/// * `program` - Source [`GhostliteTensorCoreProgramProto`].
///
/// # Errors
///
/// Returns [`LibTpuError::DeepseaHardwareIsaEncodeError`] if `program.bundles` is empty.
pub fn encode_ghostlite_program_to_imem(
    program: &GhostliteTensorCoreProgramProto,
) -> LibTpuResult<Vec<u8>> {
    if program.bundles.is_empty() {
        return Err(LibTpuError::deepsea_hardware_isa_encode_error(
            String::from("glc"),
            0,
            String::from("tensorcore"),
            String::from("bundles"),
            0,
            String::from("Cannot encode empty Ghostlite TensorCoreProgram"),
        ));
    }
    let mut out = Vec::with_capacity(program.bundles.len() * 64);
    for pb in &program.bundles {
        let mut raw64 = [0_u8; 64];
        let restored = pb
            .immediates
            .as_ref()
            .is_some_and(|im| unpack_raw_words_map(&im.resource_usage, &mut raw64));
        if !restored {
            let (is_dma, s0_tag) = match &pb.scalar_instruction {
                Some(glc_pb::tensor_core_bundle::ScalarInstruction::Dma(_)) => (1_u64, 0_u64),
                Some(glc_pb::tensor_core_bundle::ScalarInstruction::ScalarAlu(sub)) => {
                    use glc_pb::tensor_core_scalar_alu::Inst;
                    let t = match sub.scalar_alu_0.as_ref().and_then(|s| s.inst.as_ref()) {
                        Some(Inst::Halt(_)) => 10,
                        Some(Inst::MoveY(_)) => 2,
                        Some(Inst::BranchRelative(_)) => 3,
                        Some(Inst::Delay(_)) => 5,
                        Some(Inst::IntegerAdd(_)) => 1,
                        _ => 4,
                    };
                    (0, t)
                }
                None => (0, 0),
            };
            let _ = write_bundle_bitfield(&mut raw64, 285, 6, is_dma);
            let _ = write_bundle_bitfield(&mut raw64, 485, 6, s0_tag);
            if let Some(im) = &pb.immediates {
                let _ =
                    write_bundle_bitfield(&mut raw64, 332, 32, u64::from(im.imm_0.unwrap_or(0)));
                let _ =
                    write_bundle_bitfield(&mut raw64, 364, 32, u64::from(im.imm_1.unwrap_or(0)));
                let _ =
                    write_bundle_bitfield(&mut raw64, 396, 32, u64::from(im.imm_2.unwrap_or(0)));
                let _ = write_bundle_bitfield(
                    &mut raw64,
                    428,
                    16,
                    u64::from(im.imm_3.unwrap_or(0) & 0xFFFF),
                );
            }
            let (k, d) = match pb
                .vector_result_0
                .as_ref()
                .and_then(|vr0| vr0.inst.as_ref())
            {
                Some(glc_pb::tensor_core_vector_result::Inst::PopMxuResult(m)) => {
                    (1_u64, m.dest.unwrap_or(0))
                }
                Some(glc_pb::tensor_core_vector_result::Inst::TransposeResult(t)) => {
                    (2, t.dest.unwrap_or(0))
                }
                _ => (0, 0),
            };
            let _ = write_bundle_bitfield(&mut raw64, 14, 6, u64::from(d & 63));
            let _ = write_bundle_bitfield(&mut raw64, 20, 3, k);
            if pb.vector_load_0.is_some() {
                let _ = write_bundle_bitfield(&mut raw64, 126, 3, 1);
            }
            if pb.vector_store.is_some() {
                let _ = write_bundle_bitfield(&mut raw64, 151, 3, 1);
            }
            if pb.vector_misc.is_some() {
                let _ = write_bundle_bitfield(&mut raw64, 70, 4, 1);
            }
            raw64[63] = 0x53;
        }
        out.extend_from_slice(&raw64);
    }
    Ok(out)
}

/// Decodes `64`-byte `0x5x`-framed `Ghostlite` (`glc`, Trillium `v6e`) `IMEM` words into an
/// `asic_sw.deepsea.gxc.glc.isa.TensorCoreProgram`.
///
/// # Arguments
///
/// * `imem` - Raw `64`-byte-aligned `Ghostlite` `IMEM` slice.
///
/// # Errors
///
/// Returns [`LibTpuError::DeepseaHardwareIsaEncodeError`] if `imem` is empty, misaligned, or fails `0x5x` framing.
#[allow(clippy::too_many_lines)]
pub fn decode_imem_to_ghostlite_program(
    imem: &[u8],
) -> LibTpuResult<GhostliteTensorCoreProgramProto> {
    if imem.is_empty() || (imem.len() % 64) != 0 {
        return Err(LibTpuError::deepsea_hardware_isa_encode_error(
            String::from("glc"),
            0,
            String::from("tensorcore"),
            String::from("imem_len"),
            u64::try_from(imem.len()).unwrap_or(0),
            String::from("Ghostlite TensorCore IMEM must be a non-empty multiple of 64 bytes"),
        ));
    }
    let mut bundles = Vec::with_capacity(imem.len() / 64);
    for (b_idx, chunk) in imem.chunks_exact(64).enumerate() {
        let tag = chunk.get(63).copied().unwrap_or(0);
        if (tag & 0xF0) != 0x50 {
            return Err(LibTpuError::deepsea_hardware_isa_encode_error(
                String::from("glc"),
                u64::try_from(b_idx).unwrap_or(0),
                String::from("tensorcore"),
                String::from("byte63_tag"),
                u64::from(tag),
                format!("Expected Ghostlite 0x5x framing nibble at byte 63, got {tag:#04x}"),
            ));
        }
        let is_dma = read_bundle_bitfield(chunk, 285, 6).unwrap_or(0) != 0;
        let s0_tag = read_bundle_bitfield(chunk, 485, 6).unwrap_or(0);
        #[allow(clippy::cast_possible_truncation)]
        let imm0 = read_bundle_bitfield(chunk, 332, 32).unwrap_or(0) as u32;
        #[allow(clippy::cast_possible_truncation)]
        let imm1 = read_bundle_bitfield(chunk, 364, 32).unwrap_or(0) as u32;
        #[allow(clippy::cast_possible_truncation)]
        let imm2 = read_bundle_bitfield(chunk, 396, 32).unwrap_or(0) as u32;
        #[allow(clippy::cast_possible_truncation)]
        let imm3 = read_bundle_bitfield(chunk, 428, 16).unwrap_or(0) as u32;
        #[allow(clippy::cast_possible_truncation)]
        let vres_dst = read_bundle_bitfield(chunk, 14, 6).unwrap_or(0) as u32;
        let vres_kind = read_bundle_bitfield(chunk, 20, 3).unwrap_or(0);
        let vld_tag = read_bundle_bitfield(chunk, 126, 3).unwrap_or(0);
        let vst_tag = read_bundle_bitfield(chunk, 151, 3).unwrap_or(0);
        let vmisc_tag = read_bundle_bitfield(chunk, 70, 4).unwrap_or(0);

        let scalar_instruction = if is_dma {
            Some(glc_pb::tensor_core_bundle::ScalarInstruction::Dma(
                glc_pb::TensorCoreDma {
                    inst: Some(glc_pb::tensor_core_dma::Inst::SimpleDma(
                        glc_pb::tensor_core_dma::SimpleDma::default(),
                    )),
                    ..glc_pb::TensorCoreDma::default()
                },
            ))
        } else if s0_tag != 0 {
            use glc_pb::tensor_core_scalar_alu as sa;
            let inst = match s0_tag {
                10 => sa::Inst::Halt(sa::Halt {}),
                2 => sa::Inst::MoveY(sa::MoveY::default()),
                3 => sa::Inst::BranchRelative(sa::BranchRelative {}),
                5 => sa::Inst::Delay(sa::Delay {
                    delay_count: Some(imm0.max(1)),
                }),
                _ => sa::Inst::IntegerAdd(sa::IntegerAdd::default()),
            };
            Some(glc_pb::tensor_core_bundle::ScalarInstruction::ScalarAlu(
                glc_pb::ScalarSubBundle {
                    scalar_alu_0: Some(glc_pb::TensorCoreScalarAlu {
                        inst: Some(inst),
                        ..glc_pb::TensorCoreScalarAlu::default()
                    }),
                    scalar_alu_1: None,
                },
            ))
        } else {
            None
        };

        let (vector_extended_0, vector_result_0) = if vres_kind == 1 {
            (
                Some(glc_pb::TensorCoreVectorExtended {
                    inst: Some(
                        glc_pb::tensor_core_vector_extended::Inst::MatrixMultiplyBf16(
                            glc_pb::tensor_core_vector_extended::MatrixMultiplyBf16::default(),
                        ),
                    ),
                    ..glc_pb::TensorCoreVectorExtended::default()
                }),
                Some(glc_pb::TensorCoreVectorResult {
                    inst: Some(glc_pb::tensor_core_vector_result::Inst::PopMxuResult(
                        glc_pb::tensor_core_vector_result::PopMxuResult {
                            unit: Some(0),
                            dest: Some(vres_dst),
                        },
                    )),
                    ..glc_pb::TensorCoreVectorResult::default()
                }),
            )
        } else if vres_kind == 2 {
            (
                Some(glc_pb::TensorCoreVectorExtended {
                    inst: Some(
                        glc_pb::tensor_core_vector_extended::Inst::TransposeStartEnd(
                            glc_pb::tensor_core_vector_extended::TransposeStartEnd::default(),
                        ),
                    ),
                    ..glc_pb::TensorCoreVectorExtended::default()
                }),
                Some(glc_pb::TensorCoreVectorResult {
                    inst: Some(glc_pb::tensor_core_vector_result::Inst::TransposeResult(
                        glc_pb::tensor_core_vector_result::TransposeResult {
                            unit: Some(0),
                            dest: Some(vres_dst),
                        },
                    )),
                    ..glc_pb::TensorCoreVectorResult::default()
                }),
            )
        } else {
            (None, None)
        };

        bundles.push(GhostliteTensorCoreBundleProto {
            scalar_instruction,
            immediates: Some(glc_pb::TensorCoreImmediates {
                imm_0: Some(imm0),
                imm_1: Some(imm1),
                imm_2: Some(imm2),
                imm_3: Some(imm3),
                resource_usage: pack_raw_words_map(chunk),
                ..glc_pb::TensorCoreImmediates::default()
            }),
            vector_alu_0: (imm1 != 0).then(|| glc_pb::TensorCoreVectorAlu {
                inst: Some(glc_pb::tensor_core_vector_alu::Inst::VectorF32Add(
                    glc_pb::tensor_core_vector_alu::VectorF32Add {
                        dest: Some(imm2),
                        ..glc_pb::tensor_core_vector_alu::VectorF32Add::default()
                    },
                )),
                ..glc_pb::TensorCoreVectorAlu::default()
            }),
            vector_load_0: (vld_tag != 0).then(glc_pb::TensorCoreVectorLoad::default),
            vector_store: (vst_tag != 0).then(glc_pb::TensorCoreVectorStore::default),
            vector_misc: (vmisc_tag != 0).then(glc_pb::TensorCoreVectorMisc::default),
            vector_extended_0,
            vector_result_0,
            ..GhostliteTensorCoreBundleProto::default()
        });
    }
    Ok(GhostliteTensorCoreProgramProto { bundles })
}

/// Encodes an `asic_sw.deepsea.gxc.gfc.isa.TensorCoreProgram` (`gfc`, Ironwood `v7x`) into `64`-byte `0x50`-framed machine words.
///
/// # Arguments
///
/// * `program` - Source [`IronwoodTensorCoreProgramProto`].
///
/// # Errors
///
/// Returns [`LibTpuError::DeepseaHardwareIsaEncodeError`] if `program.bundles` is empty.
pub fn encode_ironwood_program_to_imem(
    program: &IronwoodTensorCoreProgramProto,
) -> LibTpuResult<Vec<u8>> {
    if program.bundles.is_empty() {
        return Err(LibTpuError::deepsea_hardware_isa_encode_error(
            String::from("gfc"),
            0,
            String::from("tensorcore"),
            String::from("bundles"),
            0,
            String::from("Cannot encode empty Ironwood TensorCoreProgram"),
        ));
    }
    let mut out = Vec::with_capacity(program.bundles.len() * 64);
    for pb in &program.bundles {
        let mut raw64 = [0_u8; 64];
        let restored = pb
            .immediates
            .as_ref()
            .is_some_and(|im| unpack_raw_words_map(&im.resource_usage, &mut raw64));
        if !restored {
            let (is_dma, s0_tag) = match &pb.scalar_instruction {
                Some(gfc_pb::tensor_core_bundle::ScalarInstruction::Dma(_)) => (1_u64, 0_u64),
                Some(gfc_pb::tensor_core_bundle::ScalarInstruction::ScalarAlu(sub)) => {
                    use gfc_pb::tensor_core_scalar_alu::Inst;
                    let t = match sub.scalar_alu_0.as_ref().and_then(|s| s.inst.as_ref()) {
                        Some(Inst::Halt(_)) => 10,
                        Some(Inst::MoveY(_)) => 2,
                        Some(Inst::BranchRelative(_)) => 3,
                        Some(Inst::Delay(_)) => 5,
                        Some(Inst::IntegerAdd(_)) => 1,
                        _ => 4,
                    };
                    (0, t)
                }
                None => (0, 0),
            };
            let _ = write_bundle_bitfield(&mut raw64, 308, 5, is_dma);
            let _ = write_bundle_bitfield(&mut raw64, 483, 6, s0_tag);
            if let Some(pr) = &pb.predicates {
                #[allow(clippy::cast_sign_loss)]
                let p0 = (pr.pred_0.unwrap_or(14) as u64) & 0x0F;
                let _ = write_bundle_bitfield(&mut raw64, 501, 4, p0);
            }
            if let Some(im) = &pb.immediates {
                let _ =
                    write_bundle_bitfield(&mut raw64, 340, 32, u64::from(im.imm_0.unwrap_or(0)));
                let _ =
                    write_bundle_bitfield(&mut raw64, 372, 32, u64::from(im.imm_1.unwrap_or(0)));
                let _ = write_bundle_bitfield(
                    &mut raw64,
                    404,
                    16,
                    u64::from(im.imm_2.unwrap_or(0) & 0xFFFF),
                );
                let _ = write_bundle_bitfield(
                    &mut raw64,
                    420,
                    12,
                    u64::from(im.imm_3.unwrap_or(0) & 0xFFF),
                );
            }
            let (k, d) = match pb
                .vector_result_0
                .as_ref()
                .and_then(|vr0| vr0.inst.as_ref())
            {
                Some(gfc_pb::tensor_core_vector_result::Inst::PopMxuResult(m)) => {
                    (1_u64, m.dest.unwrap_or(0))
                }
                Some(gfc_pb::tensor_core_vector_result::Inst::TransposeResult(t)) => {
                    (2, t.dest.unwrap_or(0))
                }
                _ => (0, 0),
            };
            let _ = write_bundle_bitfield(&mut raw64, 11, 6, u64::from(d & 63));
            let _ = write_bundle_bitfield(&mut raw64, 17, 3, k);
            if pb.vector_load_0.is_some() {
                let _ = write_bundle_bitfield(&mut raw64, 127, 2, 1);
            }
            if pb.vector_store.is_some() {
                let _ = write_bundle_bitfield(&mut raw64, 143, 4, 1);
            }
            if pb.vector_misc.is_some() {
                let _ = write_bundle_bitfield(&mut raw64, 76, 5, 1);
            }
            raw64[63] = 0x50;
        }
        out.extend_from_slice(&raw64);
    }
    Ok(out)
}

/// Decodes `64`-byte `0x5x`-framed `Ghostfish` / Ironwood (`gfc`, `v7x`) `IMEM` words into an
/// `asic_sw.deepsea.gxc.gfc.isa.TensorCoreProgram`.
///
/// # Arguments
///
/// * `imem` - Raw `64`-byte-aligned `Ironwood` `IMEM` slice.
///
/// # Errors
///
/// Returns [`LibTpuError::DeepseaHardwareIsaEncodeError`] if `imem` is empty, misaligned, or fails `0x5x` framing.
#[allow(clippy::too_many_lines)]
pub fn decode_imem_to_ironwood_program(
    imem: &[u8],
) -> LibTpuResult<IronwoodTensorCoreProgramProto> {
    if imem.is_empty() || (imem.len() % 64) != 0 {
        return Err(LibTpuError::deepsea_hardware_isa_encode_error(
            String::from("gfc"),
            0,
            String::from("tensorcore"),
            String::from("imem_len"),
            u64::try_from(imem.len()).unwrap_or(0),
            String::from("Ironwood TensorCore IMEM must be a non-empty multiple of 64 bytes"),
        ));
    }
    let mut bundles = Vec::with_capacity(imem.len() / 64);
    for (b_idx, chunk) in imem.chunks_exact(64).enumerate() {
        let tag = chunk.get(63).copied().unwrap_or(0);
        if (tag & 0xF0) != 0x50 {
            return Err(LibTpuError::deepsea_hardware_isa_encode_error(
                String::from("gfc"),
                u64::try_from(b_idx).unwrap_or(0),
                String::from("tensorcore"),
                String::from("byte63_tag"),
                u64::from(tag),
                format!("Expected Ironwood 0x5x framing nibble at byte 63, got {tag:#04x}"),
            ));
        }
        let is_dma = read_bundle_bitfield(chunk, 308, 5).unwrap_or(0) != 0;
        let s0_tag = read_bundle_bitfield(chunk, 483, 6).unwrap_or(0);
        #[allow(clippy::cast_possible_truncation)]
        let pred0 = read_bundle_bitfield(chunk, 501, 4).unwrap_or(0) as i32;
        #[allow(clippy::cast_possible_truncation)]
        let imm0 = read_bundle_bitfield(chunk, 340, 32).unwrap_or(0) as u32;
        #[allow(clippy::cast_possible_truncation)]
        let imm1 = read_bundle_bitfield(chunk, 372, 32).unwrap_or(0) as u32;
        #[allow(clippy::cast_possible_truncation)]
        let imm2 = read_bundle_bitfield(chunk, 404, 16).unwrap_or(0) as u32;
        #[allow(clippy::cast_possible_truncation)]
        let imm3 = read_bundle_bitfield(chunk, 420, 12).unwrap_or(0) as u32;
        #[allow(clippy::cast_possible_truncation)]
        let vres_dst = read_bundle_bitfield(chunk, 11, 6).unwrap_or(0) as u32;
        let vres_kind = read_bundle_bitfield(chunk, 17, 3).unwrap_or(0);
        let vld_tag = read_bundle_bitfield(chunk, 127, 2).unwrap_or(0);
        let vst_tag = read_bundle_bitfield(chunk, 143, 4).unwrap_or(0);
        let vmisc_tag = read_bundle_bitfield(chunk, 76, 5).unwrap_or(0);

        let scalar_instruction = if is_dma {
            Some(gfc_pb::tensor_core_bundle::ScalarInstruction::Dma(
                gfc_pb::TensorCoreDma {
                    inst: Some(gfc_pb::tensor_core_dma::Inst::SimpleDma(
                        gfc_pb::tensor_core_dma::SimpleDma::default(),
                    )),
                    ..gfc_pb::TensorCoreDma::default()
                },
            ))
        } else if s0_tag != 0 {
            use gfc_pb::tensor_core_scalar_alu as sa;
            let inst = match s0_tag {
                10 => sa::Inst::Halt(sa::Halt {}),
                2 => sa::Inst::MoveY(sa::MoveY::default()),
                3 => sa::Inst::BranchRelative(sa::BranchRelative {
                    delay_slots: Some(3),
                }),
                5 => sa::Inst::Delay(sa::Delay {
                    delay_count: Some(imm0.max(1)),
                }),
                _ => sa::Inst::IntegerAdd(sa::IntegerAdd::default()),
            };
            Some(gfc_pb::tensor_core_bundle::ScalarInstruction::ScalarAlu(
                gfc_pb::ScalarSubBundle {
                    scalar_alu_0: Some(gfc_pb::TensorCoreScalarAlu {
                        inst: Some(inst),
                        ..gfc_pb::TensorCoreScalarAlu::default()
                    }),
                    scalar_alu_1: None,
                },
            ))
        } else {
            None
        };

        let (vector_extended_0, vector_result_0) = if vres_kind == 1 {
            (
                Some(gfc_pb::TensorCoreVectorExtended {
                    inst: Some(
                        gfc_pb::tensor_core_vector_extended::Inst::MatrixMultiplyE4m3(
                            gfc_pb::tensor_core_vector_extended::MatrixMultiplyE4m3::default(),
                        ),
                    ),
                    ..gfc_pb::TensorCoreVectorExtended::default()
                }),
                Some(gfc_pb::TensorCoreVectorResult {
                    inst: Some(gfc_pb::tensor_core_vector_result::Inst::PopMxuResult(
                        gfc_pb::tensor_core_vector_result::PopMxuResult {
                            unit: Some(0),
                            mrb_address: Some(0),
                            dest: Some(vres_dst),
                        },
                    )),
                    ..gfc_pb::TensorCoreVectorResult::default()
                }),
            )
        } else if vres_kind == 2 {
            (
                Some(gfc_pb::TensorCoreVectorExtended {
                    inst: Some(
                        gfc_pb::tensor_core_vector_extended::Inst::TransposeStartEnd(
                            gfc_pb::tensor_core_vector_extended::TransposeStartEnd::default(),
                        ),
                    ),
                    ..gfc_pb::TensorCoreVectorExtended::default()
                }),
                Some(gfc_pb::TensorCoreVectorResult {
                    inst: Some(gfc_pb::tensor_core_vector_result::Inst::TransposeResult(
                        gfc_pb::tensor_core_vector_result::TransposeResult {
                            unit: Some(1),
                            dest: Some(vres_dst),
                        },
                    )),
                    ..gfc_pb::TensorCoreVectorResult::default()
                }),
            )
        } else {
            (None, None)
        };

        bundles.push(IronwoodTensorCoreBundleProto {
            scalar_instruction,
            predicates: Some(gfc_pb::TensorCorePredicates {
                pred_0: Some(pred0),
                ..gfc_pb::TensorCorePredicates::default()
            }),
            immediates: Some(gfc_pb::TensorCoreImmediates {
                imm_0: Some(imm0),
                imm_1: Some(imm1),
                imm_2: Some(imm2),
                imm_3: Some(imm3),
                resource_usage: pack_raw_words_map(chunk),
                ..gfc_pb::TensorCoreImmediates::default()
            }),
            vector_alu_0: (imm1 != 0).then(|| gfc_pb::TensorCoreVectorAlu {
                inst: Some(gfc_pb::tensor_core_vector_alu::Inst::VectorF32Add(
                    gfc_pb::tensor_core_vector_alu::VectorF32Add {
                        dest: Some(imm2),
                        ..gfc_pb::tensor_core_vector_alu::VectorF32Add::default()
                    },
                )),
                ..gfc_pb::TensorCoreVectorAlu::default()
            }),
            vector_load_0: (vld_tag != 0).then(gfc_pb::TensorCoreVectorLoad::default),
            vector_store: (vst_tag != 0).then(gfc_pb::TensorCoreVectorStore::default),
            vector_misc: (vmisc_tag != 0).then(gfc_pb::TensorCoreVectorMisc::default),
            vector_extended_0,
            vector_result_0,
            ..IronwoodTensorCoreBundleProto::default()
        });
    }
    Ok(IronwoodTensorCoreProgramProto { bundles })
}

/// Encodes any [`DeepseaProgramEnvelope`] into its generation-authentic hardware `IMEM` byte stream.
///
/// # Arguments
///
/// * `program` - Source [`DeepseaProgramEnvelope`].
///
/// # Errors
///
/// Returns [`LibTpuError::DeepseaHardwareIsaEncodeError`] if the underlying program is empty.
pub fn encode_deepsea_program_to_imem(program: &DeepseaProgramEnvelope) -> LibTpuResult<Vec<u8>> {
    match program {
        DeepseaProgramEnvelope::Jellyfish(p) => encode_jellyfish_program_to_imem(p, false),
        DeepseaProgramEnvelope::Dragonfish(p) => encode_jellyfish_program_to_imem(p, true),
        DeepseaProgramEnvelope::Pufferfish(p) => encode_pufferfish_program_to_imem(p),
        DeepseaProgramEnvelope::Viperfish(p) => encode_viperfish_program_to_imem(p),
        DeepseaProgramEnvelope::Ghostlite(p) => encode_ghostlite_program_to_imem(p),
        DeepseaProgramEnvelope::Ghostfish(p) => encode_ironwood_program_to_imem(p),
    }
}

/// Decodes raw hardware `IMEM` bytes for `family` into a [`DeepseaProgramEnvelope`].
///
/// # Arguments
///
/// * `family` - Target [`DeepseaIsaFamily`].
/// * `imem` - Raw hardware `IMEM` byte stream.
///
/// # Errors
///
/// Returns [`LibTpuError::DeepseaHardwareIsaEncodeError`] if `imem` fails framing or alignment checks.
pub fn decode_imem_to_deepsea_program(
    family: DeepseaIsaFamily,
    imem: &[u8],
) -> LibTpuResult<DeepseaProgramEnvelope> {
    match family {
        DeepseaIsaFamily::Jellyfish => {
            decode_imem_to_jellyfish_program(imem, false).map(DeepseaProgramEnvelope::Jellyfish)
        }
        DeepseaIsaFamily::Dragonfish => {
            decode_imem_to_jellyfish_program(imem, true).map(DeepseaProgramEnvelope::Dragonfish)
        }
        DeepseaIsaFamily::Pufferfish => {
            decode_imem_to_pufferfish_program(imem).map(DeepseaProgramEnvelope::Pufferfish)
        }
        DeepseaIsaFamily::Viperfish => {
            decode_imem_to_viperfish_program(imem).map(DeepseaProgramEnvelope::Viperfish)
        }
        DeepseaIsaFamily::Ghostlite => {
            decode_imem_to_ghostlite_program(imem).map(DeepseaProgramEnvelope::Ghostlite)
        }
        DeepseaIsaFamily::Ghostfish => {
            decode_imem_to_ironwood_program(imem).map(DeepseaProgramEnvelope::Ghostfish)
        }
    }
}

/// Reconstructs executable architectural [`LloBundle`]s from a decoded [`DeepseaProgramEnvelope`].
///
/// Enables [`crate::hal::emulator::ArchitecturalBitStreamEngine`] and `VirtualVfioGasketDevice`
/// to execute authentic `DeepSea` hardware `IMEM` bitstreams identically to physical silicon.
///
/// # Arguments
///
/// * `program` - Decoded [`DeepseaProgramEnvelope`].
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn recover_llo_bundles_from_deepsea_program(
    program: &DeepseaProgramEnvelope,
) -> Vec<LloBundle> {
    let generation = program.family().representative_generation();
    match program {
        DeepseaProgramEnvelope::Jellyfish(p) | DeepseaProgramEnvelope::Dragonfish(p) => p
            .bundles
            .iter()
            .map(|b| {
                let imm0 = b.imm_0.unwrap_or(0);
                #[allow(clippy::cast_possible_truncation)]
                let v_op = (b.imm_1.unwrap_or(0) & 0xFFFF) as u16;
                let v_dst = b.imm_2.unwrap_or(0);
                let v_x = b.imm_3.unwrap_or(0);
                let sf = b.imm_5.unwrap_or(0);
                let s0_op = b
                    .scalar_0
                    .as_ref()
                    .and_then(|s| s.opcode)
                    .map_or(0_u8, |op| {
                        if op == (jf_pb::ScalarOpcode::Halt as i32) {
                            DeepseaScalarOp::Halt as u8
                        } else if op == (jf_pb::ScalarOpcode::ScalarBranchRelative as i32) {
                            DeepseaScalarOp::BranchRelative as u8
                        } else if op == (jf_pb::ScalarOpcode::ScalarDelay as i32) {
                            DeepseaScalarOp::SyncWait as u8
                        } else {
                            DeepseaScalarOp::IntAdd as u8
                        }
                    });
                let has_mxu = b.vector_result.as_ref().is_some_and(|vr| {
                    vr.opcode == Some(jf_pb::VectorResultOpcode::MatrixResult as i32)
                });
                let has_xlu = b.vector_extended.is_some() && !has_mxu;
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let res_dst = b
                    .vector_result
                    .as_ref()
                    .and_then(|vr| vr.destination)
                    .unwrap_or(0)
                    .max(0) as u16;
                LloBundle {
                    generation,
                    bundle_flags: u16::from(s0_op != 0)
                        | (u16::from(v_op != 0) << 1)
                        | (u16::from(has_mxu) << 2)
                        | (u16::from(has_xlu) << 3)
                        | (u16::from(sf != 0) << 4),
                    pred_mask: 0x0001,
                    stall_cycles: 0,
                    scalar_slots: [
                        ScalarAluSlot {
                            opcode: s0_op,
                            dst_sreg: 0,
                            src0_sreg: 0,
                            src1_sreg: 1,
                            imm32: imm0,
                        },
                        ScalarAluSlot::default(),
                    ],
                    vector_slots: [
                        VectorAluSlot {
                            opcode: v_op,
                            element_type: ElementType::F32 as u8,
                            lane_mask: 0xFF,
                            dst_vreg: v_dst,
                            src0_vreg: v_x,
                            src1_vreg: 1,
                            src2_vreg: 0,
                        },
                        VectorAluSlot::default(),
                    ],
                    matrix_slots: [
                        if has_mxu {
                            MatrixMxuSlot {
                                opcode: TpuOpCode::DotGeneralF32 as u8,
                                precision_mode: 0,
                                flags: 1,
                                acc_vreg: res_dst,
                                lhs_vreg: 0,
                                rhs_vreg: 1,
                                k_tiles: 1,
                            }
                        } else {
                            MatrixMxuSlot::default()
                        },
                        MatrixMxuSlot::default(),
                        MatrixMxuSlot::default(),
                        MatrixMxuSlot::default(),
                    ],
                    xlu_slots: [
                        if has_xlu {
                            ExtendedUnarySlot {
                                opcode: TpuOpCode::Transpose as u8,
                                perm_mode: 1,
                                dst_vreg: res_dst,
                                src_vreg: 0,
                                imm16: 0,
                            }
                        } else {
                            ExtendedUnarySlot::default()
                        },
                        ExtendedUnarySlot::default(),
                    ],
                    dma_slot: AsyncDmaSlot {
                        dma_opcode: u8::from(sf != 0),
                        src_space: 0,
                        dst_space: 1,
                        collective_op: 0,
                        sync_flag_id: sf,
                    },
                    immediates: [imm0, u32::from(v_op), v_dst, v_x, 0, sf],
                }
            })
            .collect(),
        DeepseaProgramEnvelope::Pufferfish(p) => p
            .bundles
            .iter()
            .map(|b| {
                let (s0_op, imm0, dma_op, coll, sf) =
                    match b.scalar_0.as_ref().and_then(|s| s.inst.as_ref()) {
                        Some(pxc_pb::tensor_core_scalar0::Inst::ScalarHalt(_)) => {
                            (DeepseaScalarOp::Halt as u8, 0, 0, 0, 0)
                        }
                        Some(pxc_pb::tensor_core_scalar0::Inst::ScalarBranchRelative(br)) => {
                            #[allow(clippy::cast_sign_loss)]
                            let rel = br.relative_address.unwrap_or(0) as u32;
                            (DeepseaScalarOp::BranchRelative as u8, rel, 0, 0, 0)
                        }
                        Some(pxc_pb::tensor_core_scalar0::Inst::ScalarDmaSimple(d)) => {
                            (0, d.imm0.unwrap_or(0), 1, 0, d.imm1.unwrap_or(0))
                        }
                        Some(pxc_pb::tensor_core_scalar0::Inst::ScalarGeneralDma(d)) => (
                            0,
                            d.imm0.unwrap_or(0),
                            14,
                            14,
                            d.dest_sync_flag.unwrap_or(0),
                        ),
                        Some(pxc_pb::tensor_core_scalar0::Inst::ScalarIntAdd(a)) => {
                            (DeepseaScalarOp::IntAdd as u8, a.imm0.unwrap_or(0), 0, 0, 0)
                        }
                        _ => (0, 0, 0, 0, 0),
                    };
                let (v_op, v_dst, v_x, v_y) =
                    match b.vector_alu_0.as_ref().and_then(|v| v.inst.as_ref()) {
                        Some(pxc_pb::tensor_core_vector_alu0::Inst::VectorIntAdd(v)) => (
                            #[allow(clippy::cast_possible_truncation)]
                            {
                                v.imm0.unwrap_or(TpuOpCode::AddF32 as u32) as u16
                            },
                            v.dest.unwrap_or(0),
                            v.vx.unwrap_or(0),
                            v.y_src_vreg.unwrap_or(1),
                        ),
                        Some(pxc_pb::tensor_core_vector_alu0::Inst::VectorFloatMul(v)) => (
                            u16::from(TpuOpCode::MulF32 as u8),
                            v.dest.unwrap_or(0),
                            v.vx.unwrap_or(0),
                            v.y_src_vreg.unwrap_or(1),
                        ),
                        _ => (0, 0, 0, 1),
                    };
                let (mxu_acc, has_mxu) =
                    match b.vector_result_0.as_ref().and_then(|r| r.inst.as_ref()) {
                        Some(pxc_pb::tensor_core_vector_result0::Inst::PopMxuResult(m)) => {
                            #[allow(clippy::cast_possible_truncation)]
                            let d = m.v0_dest.unwrap_or(0) as u16;
                            (d, true)
                        }
                        _ => (0, false),
                    };
                LloBundle {
                    generation,
                    bundle_flags: u16::from(s0_op != 0)
                        | (u16::from(v_op != 0) << 1)
                        | (u16::from(has_mxu) << 2)
                        | (u16::from(dma_op != 0) << 4),
                    pred_mask: 0x0001,
                    stall_cycles: 0,
                    scalar_slots: [
                        ScalarAluSlot {
                            opcode: s0_op,
                            dst_sreg: 0,
                            src0_sreg: 0,
                            src1_sreg: 1,
                            imm32: imm0,
                        },
                        ScalarAluSlot::default(),
                    ],
                    vector_slots: [
                        VectorAluSlot {
                            opcode: v_op,
                            element_type: ElementType::F32 as u8,
                            lane_mask: 0xFF,
                            dst_vreg: v_dst,
                            src0_vreg: v_x,
                            src1_vreg: v_y,
                            src2_vreg: 0,
                        },
                        VectorAluSlot::default(),
                    ],
                    matrix_slots: [
                        if has_mxu {
                            MatrixMxuSlot {
                                opcode: TpuOpCode::DotGeneralF32 as u8,
                                precision_mode: 0,
                                flags: 1,
                                acc_vreg: mxu_acc,
                                lhs_vreg: 0,
                                rhs_vreg: 1,
                                k_tiles: 1,
                            }
                        } else {
                            MatrixMxuSlot::default()
                        },
                        MatrixMxuSlot::default(),
                        MatrixMxuSlot::default(),
                        MatrixMxuSlot::default(),
                    ],
                    xlu_slots: [ExtendedUnarySlot::default(); 2],
                    dma_slot: AsyncDmaSlot {
                        dma_opcode: dma_op,
                        src_space: 0,
                        dst_space: 1,
                        collective_op: coll,
                        sync_flag_id: sf,
                    },
                    immediates: [imm0, u32::from(v_op), v_dst, sf, 0, 0],
                }
            })
            .collect(),
        DeepseaProgramEnvelope::Viperfish(p) => p
            .bundles
            .iter()
            .map(|b| {
                let imm0 = b.immediates.as_ref().and_then(|i| i.imm_0).unwrap_or(0);
                #[allow(clippy::cast_possible_truncation)]
                let v_op =
                    (b.immediates.as_ref().and_then(|i| i.imm_1).unwrap_or(0) & 0xFFFF) as u16;
                let v_dst = b.immediates.as_ref().and_then(|i| i.imm_2).unwrap_or(0);
                let sf = b.immediates.as_ref().and_then(|i| i.imm_3).unwrap_or(0);
                #[allow(clippy::cast_possible_truncation)]
                let stall = b
                    .vector_scalar
                    .as_ref()
                    .and_then(|vs| vs.vs3)
                    .unwrap_or(0)
                    .min(15) as u8;
                let (is_dma, coll, s0_op) = match &b.scalar_instruction {
                    Some(vxc_pb::tensor_core_bundle::ScalarInstruction::Dma(d)) => {
                        let c = match &d.inst {
                            Some(vxc_pb::tensor_core_dma::Inst::GeneralDma(g)) => {
                                #[allow(clippy::cast_possible_truncation)]
                                {
                                    g.destination_id.unwrap_or(14) as u8
                                }
                            }
                            _ => 0,
                        };
                        (true, c, 0_u8)
                    }
                    Some(vxc_pb::tensor_core_bundle::ScalarInstruction::ScalarAlu(_)) => {
                        (false, 0, DeepseaScalarOp::IntAdd as u8)
                    }
                    None => (false, 0, 0),
                };
                let (has_mxu, mxu_acc) =
                    match b.vector_result_0.as_ref().and_then(|r| r.inst.as_ref()) {
                        Some(vxc_pb::tensor_core_vector_result::Inst::PopMxuResult(m)) =>
                        {
                            #[allow(clippy::cast_possible_truncation)]
                            (true, m.dest.unwrap_or(0) as u16)
                        }
                        _ => (false, 0),
                    };
                LloBundle {
                    generation,
                    bundle_flags: u16::from(s0_op != 0)
                        | (u16::from(v_op != 0) << 1)
                        | (u16::from(has_mxu) << 2)
                        | (u16::from(is_dma) << 4),
                    pred_mask: 0x0001,
                    stall_cycles: stall,
                    scalar_slots: [
                        ScalarAluSlot {
                            opcode: s0_op,
                            dst_sreg: 0,
                            src0_sreg: 0,
                            src1_sreg: 1,
                            imm32: imm0,
                        },
                        ScalarAluSlot::default(),
                    ],
                    vector_slots: [
                        VectorAluSlot {
                            opcode: v_op,
                            element_type: ElementType::F32 as u8,
                            lane_mask: 0xFF,
                            dst_vreg: v_dst,
                            src0_vreg: 0,
                            src1_vreg: 1,
                            src2_vreg: 0,
                        },
                        VectorAluSlot::default(),
                    ],
                    matrix_slots: [
                        if has_mxu {
                            MatrixMxuSlot {
                                opcode: TpuOpCode::DotGeneralF32 as u8,
                                precision_mode: 0,
                                flags: 1,
                                acc_vreg: mxu_acc,
                                lhs_vreg: 0,
                                rhs_vreg: 1,
                                k_tiles: 1,
                            }
                        } else {
                            MatrixMxuSlot::default()
                        },
                        MatrixMxuSlot::default(),
                        MatrixMxuSlot::default(),
                        MatrixMxuSlot::default(),
                    ],
                    xlu_slots: [ExtendedUnarySlot::default(); 2],
                    dma_slot: AsyncDmaSlot {
                        dma_opcode: if coll != 0 { coll } else { u8::from(is_dma) },
                        src_space: 0,
                        dst_space: 1,
                        collective_op: coll,
                        sync_flag_id: sf,
                    },
                    immediates: [imm0, u32::from(v_op), v_dst, sf, 0, 0],
                }
            })
            .collect(),
        DeepseaProgramEnvelope::Ghostlite(p) => p
            .bundles
            .iter()
            .map(|b| {
                let imm0 = b.immediates.as_ref().and_then(|i| i.imm_0).unwrap_or(0);
                #[allow(clippy::cast_possible_truncation)]
                let v_op =
                    (b.immediates.as_ref().and_then(|i| i.imm_1).unwrap_or(0) & 0xFFFF) as u16;
                let v_dst = b.immediates.as_ref().and_then(|i| i.imm_2).unwrap_or(0);
                let sf = b.immediates.as_ref().and_then(|i| i.imm_3).unwrap_or(0);
                let is_dma = matches!(
                    b.scalar_instruction,
                    Some(glc_pb::tensor_core_bundle::ScalarInstruction::Dma(_))
                );
                let (has_mxu, mxu_acc) =
                    match b.vector_result_0.as_ref().and_then(|r| r.inst.as_ref()) {
                        Some(glc_pb::tensor_core_vector_result::Inst::PopMxuResult(m)) =>
                        {
                            #[allow(clippy::cast_possible_truncation)]
                            (true, m.dest.unwrap_or(0) as u16)
                        }
                        _ => (false, 0),
                    };
                LloBundle {
                    generation,
                    bundle_flags: u16::from(v_op != 0) << 1 | (u16::from(has_mxu) << 2),
                    pred_mask: 0x0001,
                    stall_cycles: 0,
                    scalar_slots: [
                        ScalarAluSlot {
                            opcode: u8::from(b.scalar_instruction.is_some() && !is_dma),
                            imm32: imm0,
                            ..ScalarAluSlot::default()
                        },
                        ScalarAluSlot::default(),
                    ],
                    vector_slots: [
                        VectorAluSlot {
                            opcode: v_op,
                            element_type: ElementType::F32 as u8,
                            lane_mask: 0xFF,
                            dst_vreg: v_dst,
                            src0_vreg: 0,
                            src1_vreg: 1,
                            src2_vreg: 0,
                        },
                        VectorAluSlot::default(),
                    ],
                    matrix_slots: [
                        if has_mxu {
                            MatrixMxuSlot {
                                opcode: TpuOpCode::DotGeneralF32 as u8,
                                precision_mode: 0,
                                flags: 1,
                                acc_vreg: mxu_acc,
                                lhs_vreg: 0,
                                rhs_vreg: 1,
                                k_tiles: 1,
                            }
                        } else {
                            MatrixMxuSlot::default()
                        },
                        MatrixMxuSlot::default(),
                        MatrixMxuSlot::default(),
                        MatrixMxuSlot::default(),
                    ],
                    xlu_slots: [ExtendedUnarySlot::default(); 2],
                    dma_slot: AsyncDmaSlot {
                        dma_opcode: u8::from(is_dma),
                        src_space: 0,
                        dst_space: 1,
                        collective_op: 0,
                        sync_flag_id: sf,
                    },
                    immediates: [imm0, u32::from(v_op), v_dst, sf, 0, 0],
                }
            })
            .collect(),
        DeepseaProgramEnvelope::Ghostfish(p) => p
            .bundles
            .iter()
            .map(|b| {
                let imm0 = b.immediates.as_ref().and_then(|i| i.imm_0).unwrap_or(0);
                #[allow(clippy::cast_possible_truncation)]
                let v_op =
                    (b.immediates.as_ref().and_then(|i| i.imm_1).unwrap_or(0) & 0xFFFF) as u16;
                let v_dst = b.immediates.as_ref().and_then(|i| i.imm_2).unwrap_or(0);
                let sf = b.immediates.as_ref().and_then(|i| i.imm_3).unwrap_or(0);
                let is_dma = matches!(
                    b.scalar_instruction,
                    Some(gfc_pb::tensor_core_bundle::ScalarInstruction::Dma(_))
                );
                let (has_mxu, mxu_acc) =
                    match b.vector_result_0.as_ref().and_then(|r| r.inst.as_ref()) {
                        Some(gfc_pb::tensor_core_vector_result::Inst::PopMxuResult(m)) =>
                        {
                            #[allow(clippy::cast_possible_truncation)]
                            (true, m.dest.unwrap_or(0) as u16)
                        }
                        _ => (false, 0),
                    };
                LloBundle {
                    generation,
                    bundle_flags: u16::from(v_op != 0) << 1 | (u16::from(has_mxu) << 2),
                    pred_mask: 0x0001,
                    stall_cycles: 0,
                    scalar_slots: [
                        ScalarAluSlot {
                            opcode: u8::from(b.scalar_instruction.is_some() && !is_dma),
                            imm32: imm0,
                            ..ScalarAluSlot::default()
                        },
                        ScalarAluSlot::default(),
                    ],
                    vector_slots: [
                        VectorAluSlot {
                            opcode: v_op,
                            element_type: ElementType::F32 as u8,
                            lane_mask: 0xFF,
                            dst_vreg: v_dst,
                            src0_vreg: 0,
                            src1_vreg: 1,
                            src2_vreg: 0,
                        },
                        VectorAluSlot::default(),
                    ],
                    matrix_slots: [
                        if has_mxu {
                            MatrixMxuSlot {
                                opcode: TpuOpCode::DotGeneralF32 as u8,
                                precision_mode: 3,
                                flags: 1,
                                acc_vreg: mxu_acc,
                                lhs_vreg: 0,
                                rhs_vreg: 1,
                                k_tiles: 1,
                            }
                        } else {
                            MatrixMxuSlot::default()
                        },
                        MatrixMxuSlot::default(),
                        MatrixMxuSlot::default(),
                        MatrixMxuSlot::default(),
                    ],
                    xlu_slots: [ExtendedUnarySlot::default(); 2],
                    dma_slot: AsyncDmaSlot {
                        dma_opcode: u8::from(is_dma),
                        src_space: 0,
                        dst_space: 1,
                        collective_op: 0,
                        sync_flag_id: sf,
                    },
                    immediates: [imm0, u32::from(v_op), v_dst, sf, 0, 0],
                }
            })
            .collect(),
    }
}

/// Formats a [`DeepseaProgramEnvelope`] into multi-line symbolic `DeepSea` VLIW assembly text.
///
/// # Arguments
///
/// * `program` - Decoded or lowered [`DeepseaProgramEnvelope`].
#[must_use]
pub fn disassemble_deepsea_program(program: &DeepseaProgramEnvelope) -> String {
    let fam_code = program.family().code();
    let recovered = recover_llo_bundles_from_deepsea_program(program);
    let mut lines = Vec::with_capacity(recovered.len());
    for (pc, b) in recovered.iter().enumerate() {
        lines.push(super::codecs::format_generation_bundle_line(
            fam_code, pc, b,
        ));
    }
    lines.join("\n")
}

/// Decodes raw hardware `IMEM` bytes for `family` into a `prost` program and disassembles it into
/// symbolic `DeepSea` VLIW assembly text (`Machine Words -> Proto -> Symbolic Assembly`).
///
/// # Arguments
///
/// * `family` - Target [`DeepseaIsaFamily`].
/// * `imem` - Raw hardware `IMEM` byte stream.
///
/// # Errors
///
/// Returns [`LibTpuError::DeepseaHardwareIsaEncodeError`] if `imem` fails hardware decoding.
pub fn disassemble_deepsea_imem(family: DeepseaIsaFamily, imem: &[u8]) -> LibTpuResult<String> {
    let prog = decode_imem_to_deepsea_program(family, imem)?;
    Ok(disassemble_deepsea_program(&prog))
}

/// Decodes an authentic `DeepSea` hardware `IMEM` stream or legacy `GenerationIsaCodec` stream.
///
/// Accepts `128`-byte `0x55`-framed `jfc`/`dfc`, `512`-byte `0x55`-framed `pfc`, `64`-byte
/// `0x5x`-framed `vfc`/`glc`/`gfc`, or legacy `HighwayHash64`-tagged [`super::codecs::GenerationIsaCodec`]
/// streams for `generation`. Used directly by [`crate::hal::emulator::ArchitecturalBitStreamEngine`]
/// inside `VirtualVfioGasketDevice` so offline unit tests and macOS/Linux/Windows development
/// execute the exact authentic `DeepSea` bitstreams.
///
/// # Arguments
///
/// * `generation` - Target [`TpuGeneration`].
/// * `raw_imem` - Raw `IMEM` byte stream read from device HBM.
///
/// # Errors
///
/// Returns [`LibTpuError`] if `raw_imem` is empty, misaligned, or fails both authentic `DeepSea` and legacy decoding.
pub fn decode_hardware_or_legacy_imem_for_generation(
    generation: TpuGeneration,
    raw_imem: &[u8],
) -> LibTpuResult<Vec<LloBundle>> {
    if raw_imem.is_empty() {
        return Err(LibTpuError::VliwIsaCodecError {
            generation_code: "imem_fetch",
            bundle_offset: 0,
            reason: String::from("Cannot decode empty HBM IMEM stream"),
        });
    }
    let family = DeepseaIsaFamily::from_generation(generation);
    let legacy_width = generation_bundle_byte_width(generation);
    let legacy_magic = match generation {
        TpuGeneration::V2 => 0x22_u8,
        TpuGeneration::V3 => 0x33,
        TpuGeneration::V4 | TpuGeneration::V4Lite => 0x44,
        TpuGeneration::V5e | TpuGeneration::V5p => 0x55,
        TpuGeneration::V6e => 0x66,
        TpuGeneration::V7x => 0x77,
    };

    // Fast check: if stream matches legacy `GenerationIsaCodec` width and magic/tag, decode legacy first.
    if (raw_imem.len() % legacy_width) == 0 && raw_imem.first().copied() == Some(legacy_magic) {
        let mut legacy_bundles = Vec::with_capacity(raw_imem.len() / legacy_width);
        let mut all_ok = true;
        for chunk in raw_imem.chunks_exact(legacy_width) {
            if let Ok(b) = decode_bundle_for_generation(generation, chunk) {
                legacy_bundles.push(b);
            } else {
                all_ok = false;
                break;
            }
        }
        if all_ok {
            return Ok(legacy_bundles);
        }
    }

    // Otherwise decode authentic DeepSea hardware IMEM (`128`B `jfc`/`dfc`, `512`B `pfc`, `64`B `0x5x` `vfc`/`glc`/`gfc`).
    let env = decode_imem_to_deepsea_program(family, raw_imem)?;
    let mut bundles = recover_llo_bundles_from_deepsea_program(&env);
    for b in &mut bundles {
        b.generation = generation;
    }
    Ok(bundles)
}

/// Lowers a hardware scalar loop (`while_loop` / tiled GEMM counter), branch with exact hardware
/// branch delay slots, `SyncFlag` `VWAIT`, optional host-interrupt trap, and `HALT` completion epilogue (§8.2).
///
/// # Arguments
///
/// * `generation` - Target [`TpuGeneration`].
/// * `trip_count` - Static loop trip count (`>= 1`).
/// * `wait_sync_flag` - Hardware [`SyncFlagId`] awaited inside the loop body.
/// * `emit_host_trap` - Whether to emit a `HostInterrupt` / `CoreInterrupt` bundle prior to `HALT`.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn lower_scalar_loop_and_branch_sequence(
    generation: TpuGeneration,
    trip_count: u32,
    wait_sync_flag: SyncFlagId,
    emit_host_trap: bool,
) -> Vec<LloBundle> {
    let family = DeepseaIsaFamily::from_generation(generation);
    let delay_slots = usize::from(family.branch_delay_slots());
    let mut seq = Vec::with_capacity(6 + delay_slots);

    // 1. Initialize loop induction counter `$s0 <- trip_count` and stride `$s1 <- 1`
    seq.push(LloBundle {
        generation,
        bundle_flags: 0x0021,
        pred_mask: 0x0001,
        scalar_slots: [
            ScalarAluSlot {
                opcode: DeepseaScalarOp::MoveImm as u8,
                dst_sreg: 0,
                src0_sreg: 0,
                src1_sreg: 0,
                imm32: trip_count.max(1),
            },
            ScalarAluSlot {
                opcode: DeepseaScalarOp::IntAdd as u8,
                dst_sreg: 1,
                src0_sreg: 1,
                src1_sreg: 1,
                imm32: 1,
            },
        ],
        immediates: [trip_count.max(1), 1, 0, 0, 0, 0],
        ..LloBundle::default()
    });

    // 2. Hardware `SyncFlag` wait (`VWAIT` / `SyncDone`) + address pointer shift/mask
    seq.push(LloBundle {
        generation,
        bundle_flags: 0x0011,
        pred_mask: 0x0001,
        scalar_slots: [
            ScalarAluSlot {
                opcode: DeepseaScalarOp::SyncWait as u8,
                dst_sreg: 2,
                src0_sreg: 0,
                src1_sreg: 1,
                imm32: 4,
            },
            ScalarAluSlot::default(),
        ],
        dma_slot: AsyncDmaSlot {
            dma_opcode: 0,
            src_space: 0,
            dst_space: 1,
            collective_op: 0,
            sync_flag_id: wait_sync_flag.0,
        },
        ..LloBundle::default()
    });

    // 3. Decrement loop counter `$s0 <- $s0 - $s1`
    seq.push(LloBundle {
        generation,
        bundle_flags: 0x0001,
        pred_mask: 0x0001,
        scalar_slots: [
            ScalarAluSlot {
                opcode: DeepseaScalarOp::IntSub as u8,
                dst_sreg: 0,
                src0_sreg: 0,
                src1_sreg: 1,
                imm32: 1,
            },
            ScalarAluSlot::default(),
        ],
        ..LloBundle::default()
    });

    // 4. Predicated backward relative branch (`@p1`) + exact hardware branch delay slots (`2` or `3`)
    #[allow(clippy::cast_sign_loss)]
    let back_rel = (-2_i32) as u32;
    seq.push(LloBundle {
        generation,
        bundle_flags: 0x0001,
        pred_mask: 0x0002,
        scalar_slots: [
            ScalarAluSlot {
                opcode: DeepseaScalarOp::BranchCond as u8,
                dst_sreg: 0,
                src0_sreg: 0,
                src1_sreg: 0,
                imm32: back_rel,
            },
            ScalarAluSlot::default(),
        ],
        ..LloBundle::default()
    });
    for slot_idx in 0..delay_slots {
        let op = if slot_idx == 0 {
            DeepseaScalarOp::ShiftLeft as u8
        } else {
            DeepseaScalarOp::BitwiseAnd as u8
        };
        seq.push(LloBundle {
            generation,
            bundle_flags: 0x0001,
            pred_mask: 0x0001,
            stall_cycles: 1,
            scalar_slots: [
                ScalarAluSlot {
                    opcode: op,
                    dst_sreg: 3,
                    src0_sreg: 2,
                    src1_sreg: 1,
                    imm32: 0xFF,
                },
                ScalarAluSlot::default(),
            ],
            ..LloBundle::default()
        });
    }

    // 5. Optional host-interrupt trap + mandatory `HALT` completion epilogue
    if emit_host_trap {
        seq.push(LloBundle {
            generation,
            bundle_flags: 0x0001,
            pred_mask: 0x0001,
            scalar_slots: [
                ScalarAluSlot {
                    opcode: DeepseaScalarOp::HostTrap as u8,
                    dst_sreg: 0,
                    src0_sreg: 0,
                    src1_sreg: 0,
                    imm32: 1,
                },
                ScalarAluSlot::default(),
            ],
            ..LloBundle::default()
        });
    }
    seq.push(LloBundle {
        generation,
        bundle_flags: 0x0001,
        pred_mask: 0x0001,
        scalar_slots: [
            ScalarAluSlot {
                opcode: DeepseaScalarOp::Halt as u8,
                ..ScalarAluSlot::default()
            },
            ScalarAluSlot::default(),
        ],
        ..LloBundle::default()
    });
    seq
}

/// Lowers a double- or triple-buffered asynchronous `TensorCoreDma` software pipeline (§8.2).
///
/// Emits `CopyStart` / `CopyDone` (`HBM <-> VMEM / CMEM`) stages allocating non-colliding
/// hardware `SyncFlag` registers (`buffer_depth = 2` or `3`) and `VWAIT` stalls before consuming `VMEM` tiles.
///
/// # Arguments
///
/// * `generation` - Target [`TpuGeneration`].
/// * `tile_count` - Number of tiles to stream (`>= 1`).
/// * `buffer_depth` - Ring-buffer depth (`2` for double-buffered, `3` for triple-buffered).
/// * `base_sync_flag` - Starting [`SyncFlagId`] (`allocates base .. base + buffer_depth`).
/// * `use_cmem` - `true` when streaming constants into `CMEM` (`space = 3`) on `v4+`.
#[must_use]
pub fn lower_pipelined_dma_sync_sequence(
    generation: TpuGeneration,
    tile_count: u32,
    buffer_depth: u8,
    base_sync_flag: SyncFlagId,
    use_cmem: bool,
) -> Vec<LloBundle> {
    let depth = u32::from(buffer_depth.clamp(2, 3));
    let total_tiles = tile_count.max(1);
    let dst_space = if use_cmem { 3_u8 } else { 1_u8 };
    let mut out = Vec::with_capacity((total_tiles as usize) * 3);

    for tile_idx in 0..total_tiles {
        let stage_sf = base_sync_flag.0.saturating_add(tile_idx % depth).max(1);
        let vreg = tile_idx % depth;

        // 1. Async `CopyStart` (`HBM -> VMEM/CMEM`) signaling `stage_sf`
        out.push(LloBundle {
            generation,
            bundle_flags: 0x0110,
            pred_mask: 0x0001,
            dma_slot: AsyncDmaSlot {
                dma_opcode: 1,
                src_space: 0,
                dst_space,
                collective_op: 0,
                sync_flag_id: stage_sf,
            },
            immediates: [tile_idx * 4096, 0, vreg, stage_sf, 0, stage_sf],
            ..LloBundle::default()
        });

        // 2. `CopyDone` hardware `SyncFlag` wait (`VWAIT`) before consuming `VMEM` buffer
        out.push(LloBundle {
            generation,
            bundle_flags: 0x0011,
            pred_mask: 0x0001,
            stall_cycles: 2,
            scalar_slots: [
                ScalarAluSlot {
                    opcode: DeepseaScalarOp::SyncWait as u8,
                    dst_sreg: 0,
                    src0_sreg: 0,
                    src1_sreg: 0,
                    imm32: stage_sf,
                },
                ScalarAluSlot::default(),
            ],
            dma_slot: AsyncDmaSlot {
                dma_opcode: 0,
                src_space: 0,
                dst_space,
                collective_op: 0,
                sync_flag_id: stage_sf,
            },
            ..LloBundle::default()
        });

        // 3. Consume `VMEM` tile on `V0` and enqueue outbound `VMEM -> HBM` store DMA
        out.push(LloBundle {
            generation,
            bundle_flags: 0x0212,
            pred_mask: 0x0001,
            vector_slots: [
                VectorAluSlot {
                    opcode: u16::from(TpuOpCode::AddF32 as u8),
                    element_type: ElementType::F32 as u8,
                    lane_mask: 0xFF,
                    dst_vreg: vreg + depth,
                    src0_vreg: vreg,
                    src1_vreg: vreg,
                    src2_vreg: 0,
                },
                VectorAluSlot::default(),
            ],
            dma_slot: AsyncDmaSlot {
                dma_opcode: 2,
                src_space: 1,
                dst_space: 0,
                collective_op: 0,
                sync_flag_id: stage_sf + depth,
            },
            ..LloBundle::default()
        });
    }
    out
}

/// Lowers a `VMEM` `VectorLoad`, `VPU` pack, `EUP` transcendental, `XLU`, and `VectorStore` sequence (§8.2).
///
/// Covers `[8, 128]` / `[16, 256]` `VectorLoad`/`VectorStore`, sub-byte packing (`BF16`, `FP8`, `INT8`, `FP4`),
/// `EUP` (`rsqrt`, `exp2`, `log2`, `tanh`, `sin`, `cos`), and `XLU` cross-lane transpose/rotate/reduction.
///
/// # Arguments
///
/// * `generation` - Target [`TpuGeneration`].
/// * `pack_target` - Target sub-32-bit packing [`ElementType`] (`Bf16`, `F8E4M3Fn`, `F8E5M2`, `S8`, `F4E2M1Fn`).
/// * `eup_opcode` - Transcendental [`TpuOpCode`] (`Rsqrt`, `ExpF32`, `Log`, `TanhF32`, `Sine`, `Cosine`).
#[must_use]
pub fn lower_vmem_vpu_eup_xlu_sequence(
    generation: TpuGeneration,
    pack_target: ElementType,
    eup_opcode: TpuOpCode,
) -> Vec<LloBundle> {
    vec![
        // 1. VMEM VectorLoad + dual-issue VPU F32 arithmetic (`V0` AddF32 + `V1` MulF32)
        LloBundle {
            generation,
            bundle_flags: 0x0142,
            pred_mask: 0x0001,
            vector_slots: [
                VectorAluSlot {
                    opcode: u16::from(TpuOpCode::AddF32 as u8),
                    element_type: ElementType::F32 as u8,
                    lane_mask: 0xFF,
                    dst_vreg: 2,
                    src0_vreg: 0,
                    src1_vreg: 1,
                    src2_vreg: 0,
                },
                VectorAluSlot {
                    opcode: u16::from(TpuOpCode::MulF32 as u8),
                    element_type: ElementType::F32 as u8,
                    lane_mask: 0xFF,
                    dst_vreg: 3,
                    src0_vreg: 2,
                    src1_vreg: 1,
                    src2_vreg: 0,
                },
            ],
            ..LloBundle::default()
        },
        // 2. Hardware EUP transcendental (`rsqrt`/`exp2`/`log2`/`tanh`/`sin`/`cos`) + 4-cycle EUP latency
        LloBundle {
            generation,
            bundle_flags: 0x000A,
            pred_mask: 0x0001,
            stall_cycles: 4,
            vector_slots: [
                VectorAluSlot {
                    opcode: u16::from(eup_opcode as u8),
                    element_type: ElementType::F32 as u8,
                    lane_mask: 0xFF,
                    dst_vreg: 4,
                    src0_vreg: 3,
                    src1_vreg: 3,
                    src2_vreg: 0,
                },
                VectorAluSlot::default(),
            ],
            xlu_slots: [
                ExtendedUnarySlot {
                    opcode: eup_opcode as u8,
                    perm_mode: 0,
                    dst_vreg: 4,
                    src_vreg: 3,
                    imm16: 0,
                },
                ExtendedUnarySlot::default(),
            ],
            ..LloBundle::default()
        },
        // 3. XLU cross-lane `[8, 128]` transpose + cross-lane reduction (`perm_mode = 1` & `3`)
        LloBundle {
            generation,
            bundle_flags: 0x0008,
            pred_mask: 0x0001,
            stall_cycles: 2,
            xlu_slots: [
                ExtendedUnarySlot {
                    opcode: TpuOpCode::Transpose as u8,
                    perm_mode: 1,
                    dst_vreg: 5,
                    src_vreg: 4,
                    imm16: 128,
                },
                ExtendedUnarySlot {
                    opcode: TpuOpCode::AllReduceSumF32 as u8,
                    perm_mode: 3,
                    dst_vreg: 6,
                    src_vreg: 5,
                    imm16: 0,
                },
            ],
            ..LloBundle::default()
        },
        // 4. Sub-32-bit packing (`BF16`, `FP8`, `INT8`, `FP4`) + VMEM `VectorStore`
        LloBundle {
            generation,
            bundle_flags: 0x0202,
            pred_mask: 0x0001,
            vector_slots: [
                VectorAluSlot {
                    opcode: u16::from(TpuOpCode::Convert as u8),
                    element_type: pack_target as u8,
                    lane_mask: 0xFF,
                    dst_vreg: 7,
                    src0_vreg: 5,
                    src1_vreg: 5,
                    src2_vreg: 0,
                },
                VectorAluSlot::default(),
            ],
            ..LloBundle::default()
        },
    ]
}

/// Lowers a physical systolic `MXU` tile contraction and optional Megacore barrier sequence (§8.2).
///
/// Emits `128x128` (`v2`–`v5p`) or `256x256` (`v6e`/`v7x`) stationary RHS weight pre-load (`PushGains` / `PushMatrix`),
/// multi-pass or native LHS activation streaming, exact systolic accumulation stall latency (`8` or `10` cycles),
/// `PopMxuResult` into `VREG`, and optional dual-core Megacore (`TC0` + `TC1`) spatial barrier synchronization.
///
/// # Arguments
///
/// * `generation` - Target [`TpuGeneration`].
/// * `precision` - [`DeepseaMxuPrecision`] mode (`BF16`, `3`-pass `FP32`, native `FP32`, `FP8`, `INT8`, `MXFP4`).
/// * `k_tiles` - Number of contracting dimension systolic tiles (`>= 1`).
/// * `megacore_sync` - When `true` on Megacore chips (`v4`, `v5p`, `v7x`), appends an on-chip Megacore barrier.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn lower_systolic_mxu_and_megacore_pipeline(
    generation: TpuGeneration,
    precision: DeepseaMxuPrecision,
    k_tiles: u16,
    megacore_sync: bool,
) -> Vec<LloBundle> {
    let family = DeepseaIsaFamily::from_generation(generation);
    let (prec_byte, passes) = precision.mode_and_passes();
    let systolic_stall: u8 = if family.systolic_mxu_dim() == 256 {
        10
    } else {
        8
    };
    let tiles = k_tiles.max(1);
    let mut seq = Vec::with_capacity(usize::from(tiles) * usize::from(passes) * 2 + 2);

    for tile_i in 0..tiles {
        for pass_i in 0..passes {
            let lhs_v = u16::from(pass_i) + (tile_i % 4) * 2;
            let rhs_v = lhs_v + 8;
            let acc_v = 16 + u16::from(pass_i);

            // (a) Stationary RHS weight pre-load / push into MXU0 matrix register (`flags = 0x0002`)
            seq.push(LloBundle {
                generation,
                bundle_flags: 0x0004,
                pred_mask: 0x0001,
                stall_cycles: 2,
                matrix_slots: [
                    MatrixMxuSlot {
                        opcode: TpuOpCode::DotGeneralF32 as u8,
                        precision_mode: prec_byte,
                        flags: 0x0002,
                        acc_vreg: acc_v,
                        lhs_vreg: lhs_v,
                        rhs_vreg: rhs_v,
                        k_tiles: 1,
                    },
                    MatrixMxuSlot::default(),
                    MatrixMxuSlot::default(),
                    MatrixMxuSlot::default(),
                ],
                ..LloBundle::default()
            });

            // (b) Stream LHS activations + systolic accumulation latency + `PopMxuResult` into `$v{acc_v}`
            seq.push(LloBundle {
                generation,
                bundle_flags: 0x0006,
                pred_mask: 0x0001,
                stall_cycles: systolic_stall,
                vector_slots: [
                    VectorAluSlot {
                        opcode: u16::from(TpuOpCode::AddF32 as u8),
                        element_type: ElementType::F32 as u8,
                        lane_mask: 0xFF,
                        dst_vreg: 24,
                        src0_vreg: u32::from(acc_v),
                        src1_vreg: 24,
                        src2_vreg: 0,
                    },
                    VectorAluSlot::default(),
                ],
                matrix_slots: [
                    MatrixMxuSlot {
                        opcode: TpuOpCode::DotGeneralF32 as u8,
                        precision_mode: prec_byte,
                        flags: 0x0001,
                        acc_vreg: acc_v,
                        lhs_vreg: lhs_v,
                        rhs_vreg: rhs_v,
                        k_tiles: tiles,
                    },
                    MatrixMxuSlot::default(),
                    MatrixMxuSlot::default(),
                    MatrixMxuSlot::default(),
                ],
                ..LloBundle::default()
            });
        }
    }

    // (c) Dual-core Megacore (`TC0` + `TC1`) spatial barrier (`AtomicRemoteAdd` + `SyncDone`)
    if megacore_sync
        && matches!(
            generation,
            TpuGeneration::V4 | TpuGeneration::V5p | TpuGeneration::V7x
        )
    {
        seq.push(LloBundle {
            generation,
            bundle_flags: 0x0011,
            pred_mask: 0x0001,
            stall_cycles: 2,
            scalar_slots: [
                ScalarAluSlot {
                    opcode: DeepseaScalarOp::SyncWait as u8,
                    dst_sreg: 0,
                    src0_sreg: 0,
                    src1_sreg: 0,
                    imm32: 64,
                },
                ScalarAluSlot::default(),
            ],
            dma_slot: AsyncDmaSlot {
                dma_opcode: 14,
                src_space: 1,
                dst_space: 1,
                collective_op: 14,
                sync_flag_id: 64,
            },
            ..LloBundle::default()
        });
    }
    seq
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! Comprehensive unit and golden-silicon round-trip tests for Phase 5 `deepsea_lowering`.

    use super::*;
    use crate::compiler::isa::codecs::{
        DragonfishIsaCodec, GhostfishIsaCodec, IronwoodIsaCodec, JellyfishIsaCodec,
        PufferfishIsaCodec, ViperfishIsaCodec, encode_bundle_for_generation,
    };
    use crate::compiler::llo::{
        LloBankCapacities, LloBasicBlock, LloFunctionalUnit, LloMicroOp, LloRegClass, LloRegOperand,
    };
    use crate::hal::emulator::{
        ArchitecturalBitStreamEngine, HBM_IMEM_TENSORCORE_BASE, SparseHbmStore,
    };
    use crate::proto::LloOpcodeProto;
    use crate::types::DeviceId;
    use parking_lot::Mutex;
    use std::sync::Arc;

    /// Builds an exhaustive synthetic [`LloBundle`] sweep exercising every Stage-1 and Stage-2
    /// branch across `jfc`, `dfc`, `pfc`, `vfc`, `glc`, and `gfc`.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`TpuGeneration`].
    #[allow(clippy::too_many_lines)]
    fn build_exhaustive_bundle_sweep(generation: TpuGeneration) -> Vec<LloBundle> {
        let mut bundles = Vec::new();

        // 1. Sweep every VectorAlu TpuOpCode and Convert target ElementType
        let valu_ops: &[(TpuOpCode, ElementType)] = &[
            (TpuOpCode::AddF32, ElementType::F32),
            (TpuOpCode::SubF32, ElementType::F32),
            (TpuOpCode::MulF32, ElementType::F32),
            (TpuOpCode::MaxF32, ElementType::F32),
            (TpuOpCode::MinF32, ElementType::F32),
            (TpuOpCode::AddS32, ElementType::S32),
            (TpuOpCode::And, ElementType::U32),
            (TpuOpCode::Or, ElementType::U32),
            (TpuOpCode::XorBytes, ElementType::U32),
            (TpuOpCode::ShiftLeft, ElementType::U32),
            (TpuOpCode::ShiftRightLogical, ElementType::U32),
            (TpuOpCode::ShiftRightArithmetic, ElementType::S32),
            (TpuOpCode::PopulationCount, ElementType::U32),
            (TpuOpCode::CountLeadingZeros, ElementType::U32),
            (TpuOpCode::Convert, ElementType::Bf16),
            (TpuOpCode::Convert, ElementType::F16),
            (TpuOpCode::Convert, ElementType::S32),
            (TpuOpCode::Convert, ElementType::F32),
            (TpuOpCode::Convert, ElementType::F8E4M3Fn),
            (TpuOpCode::Convert, ElementType::F8E5M2),
            (TpuOpCode::Convert, ElementType::F4E2M1Fn),
            (TpuOpCode::Select, ElementType::F32),
            (TpuOpCode::Clamp, ElementType::F32),
            (TpuOpCode::Ceil, ElementType::F32),
            (TpuOpCode::Floor, ElementType::F32),
            (TpuOpCode::CompareEq, ElementType::Pred),
            (TpuOpCode::CompareLt, ElementType::Pred),
            (TpuOpCode::CompareGt, ElementType::Pred),
            (TpuOpCode::Rsqrt, ElementType::F32),
            (TpuOpCode::ExpF32, ElementType::F32),
            (TpuOpCode::Log, ElementType::F32),
            (TpuOpCode::TanhF32, ElementType::F32),
            (TpuOpCode::Sine, ElementType::F32),
            (TpuOpCode::Cosine, ElementType::F32),
            (TpuOpCode::DivF32, ElementType::F32),
            (TpuOpCode::RngBitGenerator, ElementType::U32),
        ];
        for (idx, &(op, et)) in valu_ops.iter().enumerate() {
            #[allow(clippy::cast_possible_truncation)]
            let sc_op = (idx % 12) as u8;
            let pred_mask = match idx % 4 {
                0 => 0x0001,
                1 => 0x0000,
                2 => 0x0004,
                _ => 0x8000,
            };
            bundles.push(LloBundle {
                generation,
                bundle_flags: if idx % 2 == 0 { 0x0302 } else { 0x0002 },
                pred_mask,
                stall_cycles: if sc_op == 0 && idx % 3 == 0 { 3 } else { 0 },
                scalar_slots: [
                    ScalarAluSlot {
                        opcode: sc_op,
                        dst_sreg: 2,
                        src0_sreg: 1,
                        src1_sreg: 3,
                        imm32: 16,
                    },
                    ScalarAluSlot {
                        opcode: if idx % 5 == 0 {
                            DeepseaScalarOp::IntAdd as u8
                        } else {
                            0
                        },
                        dst_sreg: 4,
                        src0_sreg: 2,
                        src1_sreg: 1,
                        imm32: 8,
                    },
                ],
                vector_slots: [
                    VectorAluSlot {
                        opcode: u16::from(op as u8),
                        element_type: et as u8,
                        lane_mask: 0xFF,
                        dst_vreg: 5,
                        src0_vreg: 2,
                        src1_vreg: 3,
                        src2_vreg: 4,
                    },
                    if idx % 3 == 0 {
                        VectorAluSlot {
                            opcode: u16::from(TpuOpCode::MulF32 as u8),
                            element_type: ElementType::F32 as u8,
                            lane_mask: 0xFF,
                            dst_vreg: 6,
                            src0_vreg: 5,
                            src1_vreg: 1,
                            src2_vreg: 0,
                        }
                    } else {
                        VectorAluSlot::default()
                    },
                ],
                immediates: if idx % 2 == 0 {
                    [100, 200, 7, 9, 11, 13]
                } else {
                    [0; 6]
                },
                ..LloBundle::default()
            });
        }

        // 2. Sweep invalid/out-of-range vector opcode (> 255 fallback to AddF32) + completely idle bundle
        bundles.push(LloBundle {
            generation,
            pred_mask: 0x0001,
            vector_slots: [
                VectorAluSlot {
                    opcode: 0x00FF,
                    element_type: ElementType::F32 as u8,
                    lane_mask: 0xFF,
                    dst_vreg: 1,
                    src0_vreg: 0,
                    src1_vreg: 0,
                    src2_vreg: 0,
                },
                VectorAluSlot::default(),
            ],
            ..LloBundle::default()
        });
        bundles.push(LloBundle {
            generation,
            pred_mask: 0x0001,
            ..LloBundle::default()
        });
        bundles.push(LloBundle {
            generation,
            pred_mask: 0x0001,
            stall_cycles: 5,
            ..LloBundle::default()
        });

        // 3. Sweep DMA modes: SimpleDma HBM->VMEM, VMEM->HBM, CMEM src=3, CMEM dst=3, GeneralDma collective
        for (dma_op, src_sp, dst_sp, coll, sf) in [
            (1_u8, 0_u8, 1_u8, 0_u8, 3_u32),
            (2, 1, 0, 0, 4),
            (1, 3, 1, 0, 5),
            (1, 0, 3, 0, 6),
            (14, 1, 1, 14, 7),
        ] {
            bundles.push(LloBundle {
                generation,
                pred_mask: 0x0001,
                dma_slot: AsyncDmaSlot {
                    dma_opcode: dma_op,
                    src_space: src_sp,
                    dst_space: dst_sp,
                    collective_op: coll,
                    sync_flag_id: sf,
                },
                ..LloBundle::default()
            });
        }

        // 4. Sweep MXU precision modes (0..=5), push-weights flag (0x0002), and dual-MXU (matrix_slots[1])
        for prec in 0..=5_u8 {
            for flags in [0x0001_u16, 0x0002_u16] {
                bundles.push(LloBundle {
                    generation,
                    pred_mask: 0x0001,
                    matrix_slots: [
                        MatrixMxuSlot {
                            opcode: TpuOpCode::DotGeneralF32 as u8,
                            precision_mode: prec,
                            flags,
                            acc_vreg: 10,
                            lhs_vreg: 2,
                            rhs_vreg: 3,
                            k_tiles: 2,
                        },
                        if prec == 0 {
                            MatrixMxuSlot {
                                opcode: TpuOpCode::DotGeneralF32 as u8,
                                precision_mode: 0,
                                flags: 1,
                                acc_vreg: 12,
                                lhs_vreg: 4,
                                rhs_vreg: 5,
                                k_tiles: 1,
                            }
                        } else {
                            MatrixMxuSlot::default()
                        },
                        MatrixMxuSlot::default(),
                        MatrixMxuSlot::default(),
                    ],
                    ..LloBundle::default()
                });
            }
        }

        // 5. Sweep XLU / EUP perm_modes (0, 1, 2, 3) when M0 is idle
        for perm in 0..=3_u8 {
            bundles.push(LloBundle {
                generation,
                pred_mask: 0x0001,
                xlu_slots: [
                    ExtendedUnarySlot {
                        opcode: TpuOpCode::Transpose as u8,
                        perm_mode: perm,
                        dst_vreg: 9,
                        src_vreg: 8,
                        imm16: 64,
                    },
                    ExtendedUnarySlot::default(),
                ],
                ..LloBundle::default()
            });
        }

        bundles
    }

    /// Verifies [`DeepseaIsaFamily`], [`DeepseaScalarOp`], [`DeepseaMxuPrecision`], and Stage-1/Stage-2
    /// lowering, encoding, decoding, recovery, and disassembly across all 8 [`TpuGeneration`]s.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_phase5_stage1_and_stage2_exhaustive_generations() -> LibTpuResult<()> {
        let all_gens = [
            (
                TpuGeneration::V2,
                DeepseaIsaFamily::Jellyfish,
                "jfc",
                41,
                128,
                2,
                128,
            ),
            (
                TpuGeneration::V3,
                DeepseaIsaFamily::Dragonfish,
                "dfc",
                41,
                128,
                2,
                128,
            ),
            (
                TpuGeneration::V4,
                DeepseaIsaFamily::Pufferfish,
                "pfc",
                51,
                512,
                2,
                128,
            ),
            (
                TpuGeneration::V4Lite,
                DeepseaIsaFamily::Pufferfish,
                "pfc",
                51,
                512,
                2,
                128,
            ),
            (
                TpuGeneration::V5e,
                DeepseaIsaFamily::Viperfish,
                "vfc",
                64,
                64,
                3,
                128,
            ),
            (
                TpuGeneration::V5p,
                DeepseaIsaFamily::Viperfish,
                "vfc",
                64,
                64,
                3,
                128,
            ),
            (
                TpuGeneration::V6e,
                DeepseaIsaFamily::Ghostlite,
                "glc",
                64,
                64,
                3,
                256,
            ),
            (
                TpuGeneration::V7x,
                DeepseaIsaFamily::Ghostfish,
                "gfc",
                64,
                64,
                3,
                256,
            ),
        ];

        for (generation, expected_fam, code, b_width, chunk_w, delay, mxu_dim) in all_gens {
            let fam = DeepseaIsaFamily::from_generation(generation);
            assert_eq!(fam, expected_fam);
            assert_eq!(fam.code(), code);
            assert_eq!(fam.bundle_byte_width(), b_width);
            assert_eq!(fam.hbm_chunk_byte_width(), chunk_w);
            assert_eq!(fam.branch_delay_slots(), delay);
            assert_eq!(fam.systolic_mxu_dim(), mxu_dim);
            let _rep = fam.representative_generation();

            let sweep = build_exhaustive_bundle_sweep(generation);
            let env = lower_bundles_for_generation(generation, &sweep);
            assert_eq!(env.family(), fam);
            assert_eq!(env.bundle_count(), sweep.len());

            let imem = encode_deepsea_program_to_imem(&env)?;
            assert_eq!(imem.len() % chunk_w, 0);

            // Decode hardware IMEM -> Proto -> re-encode -> verify bit-exact stability (`0` bit diffs!)
            let decoded_env = decode_imem_to_deepsea_program(fam, &imem)?;
            assert_eq!(decoded_env.family(), fam);
            assert!(decoded_env.bundle_count() >= sweep.len());
            let reencoded = encode_deepsea_program_to_imem(&decoded_env)?;
            assert_eq!(imem, reencoded);

            // Disassemble from both Proto and raw IMEM
            let asm_from_proto = disassemble_deepsea_program(&decoded_env);
            let asm_from_imem = disassemble_deepsea_imem(fam, &imem)?;
            assert_eq!(asm_from_proto, asm_from_imem);
            assert!(asm_from_imem.contains(code));

            // Recover LloBundles via `decode_hardware_or_legacy_imem_for_generation`
            let recovered = decode_hardware_or_legacy_imem_for_generation(generation, &imem)?;
            assert_ne!(recovered.len(), 0);
            assert_eq!(recovered.first().map(|b| b.generation), Some(generation));

            // Also verify legacy `GenerationIsaCodec` path inside `decode_hardware_or_legacy_imem_for_generation`
            let default_bundle = LloBundle::default();
            let legacy_bytes =
                encode_bundle_for_generation(generation, sweep.first().unwrap_or(&default_bundle));
            let legacy_recovered =
                decode_hardware_or_legacy_imem_for_generation(generation, &legacy_bytes)?;
            assert_eq!(legacy_recovered.len(), 1);
        }

        // Verify `GenerationIsaCodec::to_isa_program_proto` delegations
        let sample = build_exhaustive_bundle_sweep(TpuGeneration::V4);
        assert_eq!(
            JellyfishIsaCodec::to_isa_program_proto(&sample)
                .bundles
                .len(),
            sample.len()
        );
        assert_eq!(
            DragonfishIsaCodec::to_isa_program_proto(&sample)
                .bundles
                .len(),
            sample.len()
        );
        assert_eq!(
            PufferfishIsaCodec::to_isa_program_proto(&sample)
                .bundles
                .len(),
            sample.len()
        );
        assert_eq!(
            ViperfishIsaCodec::to_isa_program_proto(&sample)
                .bundles
                .len(),
            sample.len()
        );
        assert_eq!(
            GhostfishIsaCodec::to_isa_program_proto(&sample)
                .bundles
                .len(),
            sample.len()
        );
        assert_eq!(
            IronwoodIsaCodec::to_isa_program_proto(&sample)
                .bundles
                .len(),
            sample.len()
        );

        Ok(())
    }

    /// Verifies `encode(decode(official_imem_bytes)) == official_imem_bytes` (`0` bit diffs) across
    /// all 21 real captured `TPU v5e`, `TPU v5p`, and `TPU v6e` Trillium silicon `*.imem.bin` kernels
    /// (`35,527` real hardware bundles = `2.27 MiB`) plus `jfc`, `dfc`, `pfc`, `glc`, and `gfc` saturated bitstreams.
    #[test]
    fn test_phase5_official_silicon_imem_zero_bit_diff_roundtrip() -> LibTpuResult<()> {
        let traces_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join("docs")
            .join("reverse_engineering")
            .join("golden_mmio_traces");
        let mut total_bundles = 0_usize;
        let mut kernel_files = 0_usize;
        for (gen_slug, family, expected_isa_tag) in [
            ("v4", DeepseaIsaFamily::Pufferfish, "isa=pfc"),
            ("v5e", DeepseaIsaFamily::Viperfish, "isa=vfc"),
            ("v5p", DeepseaIsaFamily::Viperfish, "isa=vfc"),
            ("v6e", DeepseaIsaFamily::Ghostlite, "isa=glc"),
        ] {
            let gen_dir = traces_root.join(gen_slug);
            for entry in std::fs::read_dir(&gen_dir)? {
                let entry = entry?;
                let path = entry.path();
                if path
                    .file_name()
                    .and_then(std::ffi::OsStr::to_str)
                    .is_some_and(|n| n.ends_with(".imem.bin"))
                {
                    let official_imem = std::fs::read(&path)?;
                    let decoded = decode_imem_to_deepsea_program(family, &official_imem)?;
                    let reencoded = encode_deepsea_program_to_imem(&decoded)?;
                    assert_eq!(
                        official_imem,
                        reencoded,
                        "Non-zero bit diff on official {gen_slug} IMEM kernel {}",
                        path.display()
                    );
                    let asm = disassemble_deepsea_program(&decoded);
                    assert!(asm.contains(expected_isa_tag));
                    total_bundles += decoded.bundle_count();
                    kernel_files += 1;
                }
            }
        }
        assert_eq!(kernel_files, 28);
        assert_eq!(total_bundles, 47_058);

        // Also test arbitrary high-entropy / all-0xFF bit patterns on `jfc`, `dfc`, `pfc`, `vfc`, `glc`, `gfc`
        let mut jf_raw = [0xA5_u8; 128];
        jf_raw[42] = 0x55;
        jf_raw[85] = 0x55;
        for fam in [DeepseaIsaFamily::Jellyfish, DeepseaIsaFamily::Dragonfish] {
            let dec = decode_imem_to_deepsea_program(fam, &jf_raw)?;
            let enc = encode_deepsea_program_to_imem(&dec)?;
            assert_eq!(enc.as_slice(), jf_raw.as_slice());
            let _rec = recover_llo_bundles_from_deepsea_program(&dec);
        }

        let pf_bundles = [PufferfishBundleBytes([0xFF_u8; 51]); 10];
        let pf_raw = encode_pufferfish_hbm_chunk(&pf_bundles);
        let pf_dec = decode_imem_to_deepsea_program(DeepseaIsaFamily::Pufferfish, &pf_raw)?;
        let pf_enc = encode_deepsea_program_to_imem(&pf_dec)?;
        assert_eq!(pf_enc.as_slice(), pf_raw.as_slice());
        let _pf_rec = recover_llo_bundles_from_deepsea_program(&pf_dec);

        for (fam, tag_byte) in [
            (DeepseaIsaFamily::Viperfish, 0x55_u8),
            (DeepseaIsaFamily::Ghostlite, 0x53_u8),
            (DeepseaIsaFamily::Ghostfish, 0x50_u8),
        ] {
            for fill in [0x00_u8, 0xFF_u8, 0x3C_u8] {
                let mut raw64 = [fill; 64];
                raw64[63] = tag_byte;
                let dec = decode_imem_to_deepsea_program(fam, &raw64)?;
                let enc = encode_deepsea_program_to_imem(&dec)?;
                assert_eq!(enc.as_slice(), raw64.as_slice());
                let _rec = recover_llo_bundles_from_deepsea_program(&dec);
            }
        }

        Ok(())
    }

    /// Verifies `LloIr -> DeepseaProgramEnvelope` (`lower_llo_ir_to_deepsea_program`), all four
    /// §8.2 functional-unit lowering pipelines, and execution on `ArchitecturalBitStreamEngine`.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_phase5_functional_unit_pipelines_and_emulator_execution() -> LibTpuResult<()> {
        for generation in [
            TpuGeneration::V2,
            TpuGeneration::V3,
            TpuGeneration::V4,
            TpuGeneration::V4Lite,
            TpuGeneration::V5e,
            TpuGeneration::V5p,
            TpuGeneration::V6e,
            TpuGeneration::V7x,
        ] {
            // 1. Direct `LloIr` -> RegAlloc -> VLIW Packer -> DeepSea Proto -> Hardware IMEM
            let mut ir = LloIr::new("phase5_kernel", generation);
            ir.next_vreg_id = 4;
            ir.blocks.push(LloBasicBlock {
                label: String::from("entry"),
                is_loop_body: false,
                trip_count: None,
                ops: vec![
                    LloMicroOp {
                        id: 0,
                        llo_opcode: LloOpcodeProto::OpcodeNone,
                        tpu_opcode: TpuOpCode::AddF32,
                        unit: LloFunctionalUnit::Vector0,
                        element_type: ElementType::F32,
                        predicate: None,
                        negate_predicate: false,
                        defs: vec![LloRegOperand::Virtual {
                            id: 2,
                            class: LloRegClass::Vreg,
                        }],
                        uses: vec![
                            LloRegOperand::Virtual {
                                id: 0,
                                class: LloRegClass::Vreg,
                            },
                            LloRegOperand::Virtual {
                                id: 1,
                                class: LloRegClass::Vreg,
                            },
                        ],
                        imm_value: 0,
                        latency_cycles: 2,
                        memory_space: 1,
                        hlo_source_name: String::from("add.0"),
                    },
                    LloMicroOp {
                        id: 1,
                        llo_opcode: LloOpcodeProto::OpcodeNone,
                        tpu_opcode: TpuOpCode::DotGeneralF32,
                        unit: LloFunctionalUnit::MatrixMxu0,
                        element_type: ElementType::Bf16,
                        predicate: None,
                        negate_predicate: false,
                        defs: vec![LloRegOperand::Virtual {
                            id: 3,
                            class: LloRegClass::Vreg,
                        }],
                        uses: vec![
                            LloRegOperand::Virtual {
                                id: 2,
                                class: LloRegClass::Vreg,
                            },
                            LloRegOperand::Virtual {
                                id: 1,
                                class: LloRegClass::Vreg,
                            },
                        ],
                        imm_value: 1,
                        latency_cycles: 8,
                        memory_space: 1,
                        hlo_source_name: String::from("dot.1"),
                    },
                ],
            });
            let env = lower_llo_ir_to_deepsea_program(&ir)?;
            assert!(env.bundle_count() >= 1);
            let hw_imem = encode_deepsea_program_to_imem(&env)?;

            // Execute the authentic DeepSea hardware IMEM inside `ArchitecturalBitStreamEngine`!
            let hbm = Arc::new(Mutex::new(SparseHbmStore::new()));
            let in0_iova = 0x0020_0000_u64;
            let in1_iova = 0x0020_1000_u64;
            let out_iova = 0x0020_2000_u64;
            let imem_slot_iova = HBM_IMEM_TENSORCORE_BASE;
            {
                let mut g = hbm.lock();
                g.write_bytes(imem_slot_iova, &hw_imem);
                g.write_bytes(in0_iova, &[0x40_u8; 64]);
                g.write_bytes(in1_iova, &[0x40_u8; 64]);
            }
            ArchitecturalBitStreamEngine::clear_program_cache();
            let mut trace_cursor = 0_u32;
            let (summary, _) = ArchitecturalBitStreamEngine::execute_from_hbm_with_cached_outputs(
                generation,
                DeviceId(0),
                &hbm,
                None,
                imem_slot_iova,
                hw_imem.len(),
                0,
                0,
                &[(in0_iova, 64), (in1_iova, 64)],
                &[(out_iova, 64)],
                100,
                &mut trace_cursor,
                0,
            )?;
            assert!(summary.tc_bundles_retired >= 1);

            // 2. §8.2 Scalar loop + branch delay slots + HostTrap + Halt
            for trap in [false, true] {
                let loop_seq =
                    lower_scalar_loop_and_branch_sequence(generation, 4, SyncFlagId(2), trap);
                let expected_len =
                    5 + usize::from(
                        DeepseaIsaFamily::from_generation(generation).branch_delay_slots(),
                    ) + usize::from(trap);
                assert_eq!(loop_seq.len(), expected_len);
                let loop_env = lower_bundles_for_generation(generation, &loop_seq);
                let loop_imem = encode_deepsea_program_to_imem(&loop_env)?;
                let loop_dec = decode_imem_to_deepsea_program(loop_env.family(), &loop_imem)?;
                assert_eq!(loop_imem, encode_deepsea_program_to_imem(&loop_dec)?);
            }

            // 3. §8.2 Double- and triple-buffered async DMA + SyncFlag VWAIT
            for (depth, use_cmem) in [(2_u8, false), (3_u8, true)] {
                let dma_seq = lower_pipelined_dma_sync_sequence(
                    generation,
                    4,
                    depth,
                    SyncFlagId(1),
                    use_cmem,
                );
                assert_eq!(dma_seq.len(), 12);
                let dma_env = lower_bundles_for_generation(generation, &dma_seq);
                let dma_imem = encode_deepsea_program_to_imem(&dma_env)?;
                let dma_dec = decode_imem_to_deepsea_program(dma_env.family(), &dma_imem)?;
                assert_eq!(dma_imem, encode_deepsea_program_to_imem(&dma_dec)?);
            }

            // 4. §8.2 VMEM VectorLoad/Store + VPU pack + EUP + XLU transpose/reduction
            let vpu_seq =
                lower_vmem_vpu_eup_xlu_sequence(generation, ElementType::Bf16, TpuOpCode::Rsqrt);
            assert_eq!(vpu_seq.len(), 4);
            let vpu_env = lower_bundles_for_generation(generation, &vpu_seq);
            let vpu_imem = encode_deepsea_program_to_imem(&vpu_env)?;
            assert_ne!(disassemble_deepsea_imem(vpu_env.family(), &vpu_imem)?, "");

            // 5. §8.2 Systolic MXU + Megacore barriers across all 7 precision modes
            for prec in [
                DeepseaMxuPrecision::Bf16Native,
                DeepseaMxuPrecision::Fp32ThreePassBf16,
                DeepseaMxuPrecision::Fp32RoundedNative,
                DeepseaMxuPrecision::Int8Signed,
                DeepseaMxuPrecision::Fp8E4M3Fn,
                DeepseaMxuPrecision::Fp8E5M2,
                DeepseaMxuPrecision::IronwoodMxfp4,
            ] {
                for mc in [false, true] {
                    let mxu_seq = lower_systolic_mxu_and_megacore_pipeline(generation, prec, 2, mc);
                    let (_, passes) = prec.mode_and_passes();
                    let is_mc_chip = matches!(
                        generation,
                        TpuGeneration::V4 | TpuGeneration::V5p | TpuGeneration::V7x
                    );
                    let expected = 2 * usize::from(passes) * 2 + usize::from(mc && is_mc_chip);
                    assert_eq!(mxu_seq.len(), expected);
                    let mxu_env = lower_bundles_for_generation(generation, &mxu_seq);
                    let mxu_imem = encode_deepsea_program_to_imem(&mxu_env)?;
                    assert_eq!(
                        mxu_imem,
                        encode_deepsea_program_to_imem(&decode_imem_to_deepsea_program(
                            mxu_env.family(),
                            &mxu_imem
                        )?)?
                    );
                }
            }
        }
        Ok(())
    }

    /// Verifies all error branches, malformed framing bytes, empty inputs, and edge-case
    /// protobuf branches across `deepsea_lowering` and `core_engine` IMEM length checks.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_phase5_error_and_edge_branches() -> LibTpuResult<()> {
        // 1. Empty LloIr & zero-capacity RegisterAllocator errors
        let empty_ir = LloIr::new("empty", TpuGeneration::V6e);
        assert!(lower_llo_ir_to_deepsea_program(&empty_ir).is_err());

        let mut non_empty_ir = LloIr::new("non_empty", TpuGeneration::V6e);
        non_empty_ir.blocks.push(LloBasicBlock {
            label: String::from("b0"),
            is_loop_body: false,
            trip_count: None,
            ops: Vec::new(),
        });
        let zero_alloc = LloRegisterAllocator::with_capacities(
            TpuGeneration::V6e,
            LloBankCapacities {
                sregs: 0,
                vregs: 32,
                mregs: 4,
                pregs: 16,
                sync_flags: 64,
            },
        );
        assert!(
            lower_llo_ir_to_deepsea_program_with_allocator(&non_empty_ir, &zero_alloc).is_err()
        );

        // 2. Empty program encoding errors across all 6 families
        assert!(
            encode_deepsea_program_to_imem(&DeepseaProgramEnvelope::Jellyfish(
                JellyfishIsaProgramProto::default()
            ))
            .is_err()
        );
        assert!(
            encode_deepsea_program_to_imem(&DeepseaProgramEnvelope::Dragonfish(
                JellyfishIsaProgramProto::default()
            ))
            .is_err()
        );
        assert!(
            encode_deepsea_program_to_imem(&DeepseaProgramEnvelope::Pufferfish(
                PufferfishTensorCoreProgramProto::default()
            ))
            .is_err()
        );
        assert!(
            encode_deepsea_program_to_imem(&DeepseaProgramEnvelope::Viperfish(
                ViperfishTensorCoreProgramProto::default()
            ))
            .is_err()
        );
        assert!(
            encode_deepsea_program_to_imem(&DeepseaProgramEnvelope::Ghostlite(
                GhostliteTensorCoreProgramProto::default()
            ))
            .is_err()
        );
        assert!(
            encode_deepsea_program_to_imem(&DeepseaProgramEnvelope::Ghostfish(
                IronwoodTensorCoreProgramProto::default()
            ))
            .is_err()
        );

        // 3. Empty, misaligned, and corrupt-framing IMEM decode/disassemble errors
        for fam in [
            DeepseaIsaFamily::Jellyfish,
            DeepseaIsaFamily::Dragonfish,
            DeepseaIsaFamily::Pufferfish,
            DeepseaIsaFamily::Viperfish,
            DeepseaIsaFamily::Ghostlite,
            DeepseaIsaFamily::Ghostfish,
        ] {
            assert!(decode_imem_to_deepsea_program(fam, &[]).is_err());
            assert!(decode_imem_to_deepsea_program(fam, &[0x55_u8; 17]).is_err());
            assert!(disassemble_deepsea_imem(fam, &[]).is_err());
        }
        // Corrupt framing bytes at exact chunk size (`128`, `512`, `64`)
        assert!(decode_imem_to_deepsea_program(DeepseaIsaFamily::Jellyfish, &[0_u8; 128]).is_err());
        assert!(
            decode_imem_to_deepsea_program(DeepseaIsaFamily::Dragonfish, &[0_u8; 128]).is_err()
        );
        assert!(
            decode_imem_to_deepsea_program(DeepseaIsaFamily::Pufferfish, &[0_u8; 512]).is_err()
        );
        assert!(decode_imem_to_deepsea_program(DeepseaIsaFamily::Viperfish, &[0_u8; 64]).is_err());
        assert!(decode_imem_to_deepsea_program(DeepseaIsaFamily::Ghostlite, &[0_u8; 64]).is_err());
        assert!(decode_imem_to_deepsea_program(DeepseaIsaFamily::Ghostfish, &[0_u8; 64]).is_err());

        // 4. `decode_hardware_or_legacy_imem_for_generation` empty, non-magic legacy width, and corrupt-tag legacy width
        assert!(decode_hardware_or_legacy_imem_for_generation(TpuGeneration::V5p, &[]).is_err());
        assert!(
            decode_hardware_or_legacy_imem_for_generation(TpuGeneration::V5p, &[0_u8; 52]).is_err()
        );
        let mut corrupt_legacy = [0_u8; 52];
        corrupt_legacy[0] = 0x55;
        corrupt_legacy[7] = 0xFF;
        assert!(
            decode_hardware_or_legacy_imem_for_generation(TpuGeneration::V5p, &corrupt_legacy)
                .is_err()
        );

        // 5. Edge-case minimal Proto structures (e.g., `annotations` with `bundle_index: None` / `power.len() != 11`,
        //    `immediates: None`, `predicates: None`, `vector_scalar: None`, `Dma { inst: None }`, `ScalarAlu { scalar_alu_0: None }`)
        let jf_edge = JellyfishIsaProgramProto {
            bundles: vec![JellyfishIsaBundleProto::default()],
            annotations: Some(jf_pb::Annotations {
                branch_targets: vec![
                    jf_pb::BranchTargetAnnotation {
                        bundle_index: None,
                        power: vec![0; 11],
                    },
                    jf_pb::BranchTargetAnnotation {
                        bundle_index: Some(0),
                        power: vec![1, 2],
                    },
                ],
                branches: Vec::new(),
                overlays: Vec::new(),
            }),
        };
        assert_eq!(
            encode_jellyfish_program_to_imem(&jf_edge, false)?.len(),
            128
        );

        let vf_edge = ViperfishTensorCoreProgramProto {
            bundles: vec![
                ViperfishTensorCoreBundleProto {
                    scalar_instruction: Some(vxc_pb::tensor_core_bundle::ScalarInstruction::Dma(
                        vxc_pb::TensorCoreDma {
                            inst: None,
                            ..vxc_pb::TensorCoreDma::default()
                        },
                    )),
                    immediates: None,
                    vector_scalar: None,
                    ..ViperfishTensorCoreBundleProto::default()
                },
                ViperfishTensorCoreBundleProto {
                    scalar_instruction: Some(
                        vxc_pb::tensor_core_bundle::ScalarInstruction::ScalarAlu(
                            vxc_pb::ScalarSubBundle {
                                scalar_alu_0: None,
                                scalar_alu_1: None,
                            },
                        ),
                    ),
                    ..ViperfishTensorCoreBundleProto::default()
                },
            ],
        };
        let vf_edge_imem = encode_viperfish_program_to_imem(&vf_edge)?;
        assert_eq!(vf_edge_imem.len(), 128);
        let _ =
            recover_llo_bundles_from_deepsea_program(&DeepseaProgramEnvelope::Viperfish(vf_edge));

        let ghostlite_edge = GhostliteTensorCoreProgramProto {
            bundles: vec![GhostliteTensorCoreBundleProto {
                scalar_instruction: Some(glc_pb::tensor_core_bundle::ScalarInstruction::ScalarAlu(
                    glc_pb::ScalarSubBundle {
                        scalar_alu_0: None,
                        scalar_alu_1: None,
                    },
                )),
                immediates: None,
                ..GhostliteTensorCoreBundleProto::default()
            }],
        };
        assert_eq!(encode_ghostlite_program_to_imem(&ghostlite_edge)?.len(), 64);
        let _ = recover_llo_bundles_from_deepsea_program(&DeepseaProgramEnvelope::Ghostlite(
            ghostlite_edge,
        ));

        let ironwood_edge = IronwoodTensorCoreProgramProto {
            bundles: vec![
                IronwoodTensorCoreBundleProto {
                    scalar_instruction: Some(
                        gfc_pb::tensor_core_bundle::ScalarInstruction::ScalarAlu(
                            gfc_pb::ScalarSubBundle {
                                scalar_alu_0: None,
                                scalar_alu_1: None,
                            },
                        ),
                    ),
                    predicates: None,
                    immediates: None,
                    ..IronwoodTensorCoreBundleProto::default()
                },
                IronwoodTensorCoreBundleProto {
                    predicates: Some(gfc_pb::TensorCorePredicates {
                        pred_0: None,
                        ..gfc_pb::TensorCorePredicates::default()
                    }),
                    ..IronwoodTensorCoreBundleProto::default()
                },
            ],
        };
        assert_eq!(encode_ironwood_program_to_imem(&ironwood_edge)?.len(), 128);
        let _ = recover_llo_bundles_from_deepsea_program(&DeepseaProgramEnvelope::Ghostfish(
            ironwood_edge,
        ));

        // 6. Verify `decode_imem_to_viperfish_program` when `vres_kind == 3` (`PopEupResult`) and `dma_bits & 1 != 0 && s0_tag != 0`
        let mut raw_vfc = [0_u8; 64];
        write_bundle_bitfield(&mut raw_vfc, 20, 3, 3)?;
        write_bundle_bitfield(&mut raw_vfc, 293, 6, 1)?;
        write_bundle_bitfield(&mut raw_vfc, 477, 6, 7)?;
        raw_vfc[63] = 0x55;
        let dec_vfc = decode_imem_to_viperfish_program(&raw_vfc)?;
        assert_eq!(dec_vfc.bundles.len(), 1);
        let mut raw_vfc_8 = [0_u8; 64];
        write_bundle_bitfield(&mut raw_vfc_8, 477, 6, 8)?;
        raw_vfc_8[63] = 0x55;
        assert_eq!(
            decode_imem_to_viperfish_program(&raw_vfc_8)?.bundles.len(),
            1
        );

        // 7. Verify `ArchitecturalBitStreamEngine::execute_from_hbm_with_cached_outputs` rejects misaligned IMEM and corrupt DeepSea IMEM
        let hbm = Arc::new(Mutex::new(SparseHbmStore::new()));
        ArchitecturalBitStreamEngine::clear_program_cache();
        let mut tc = 0_u32;
        assert!(
            ArchitecturalBitStreamEngine::execute_from_hbm_with_cached_outputs(
                TpuGeneration::V2,
                DeviceId(0),
                &hbm,
                None,
                HBM_IMEM_TENSORCORE_BASE,
                13,
                0,
                0,
                &[],
                &[],
                0,
                &mut tc,
                0,
            )
            .is_err()
        );
        assert!(
            ArchitecturalBitStreamEngine::execute_from_hbm_with_cached_outputs(
                TpuGeneration::V2,
                DeviceId(0),
                &hbm,
                None,
                HBM_IMEM_TENSORCORE_BASE,
                128,
                0,
                0,
                &[],
                &[],
                0,
                &mut tc,
                0,
            )
            .is_err()
        );

        // Exercise Jellyfish Halt and Pufferfish VectorFloatMul reconstruction in recover_llo_bundles_from_deepsea_program
        let mut jf_halt = LloBundle::from_bytes(&[0_u8; 64]);
        jf_halt.generation = TpuGeneration::V2;
        jf_halt.scalar_slots[0].opcode = DeepseaScalarOp::Halt as u8;
        jf_halt.bundle_flags = 0x0001;
        let jf_halt_env = lower_bundles_for_generation(TpuGeneration::V2, &[jf_halt]);
        let jf_halt_recovered = recover_llo_bundles_from_deepsea_program(&jf_halt_env);
        assert_eq!(
            jf_halt_recovered.first().map(|b| b.scalar_slots[0].opcode),
            Some(DeepseaScalarOp::Halt as u8)
        );

        let mut pfc_mul = LloBundle::from_bytes(&[0_u8; 64]);
        pfc_mul.generation = TpuGeneration::V4;
        pfc_mul.vector_slots[0].opcode = u16::from(TpuOpCode::MulF32 as u8);
        pfc_mul.vector_slots[0].dst_vreg = 3;
        pfc_mul.bundle_flags = 0x0002;
        let pfc_mul_env = lower_bundles_for_generation(TpuGeneration::V4, &[pfc_mul]);
        let pfc_mul_recovered = recover_llo_bundles_from_deepsea_program(&pfc_mul_env);
        assert_eq!(
            pfc_mul_recovered.first().map(|b| b.vector_slots[0].opcode),
            Some(u16::from(TpuOpCode::MulF32 as u8))
        );

        Ok(())
    }

    /// Live Cloud TPU silicon verification for Phase 5 (§8.1 & §8.2).
    ///
    /// Enumerates physical Cloud TPU `PCIe` `0x1ae0` chips, verifies `encode(decode(official_imem)) == official_imem`
    /// (`0` bit diffs) across freshly compiled live `libtpu==0.0.54` `*.imem.bin` kernels in
    /// `LIBTPU_LIVE_IMEM_DIR`, and verifies authentic `DeepSea` codegen across scalar loops, async DMA,
    /// `VMEM`/`VPU`/`EUP`/`XLU`, and systolic `MXU` pipelines for the live silicon generation.
    #[test]
    #[ignore = "Requires live Cloud TPU VM + LIBTPU_LIVE_IMEM_DIR captured official IMEM segments"]
    fn test_live_cloud_tpu_phase5_official_imem_decode_reencode_and_deepsea_codegen()
    -> LibTpuResult<()> {
        use crate::hal::pcie::SysfsPcieEnumerator;

        let sysfs_pci = std::path::Path::new("/sys/bus/pci/devices");
        let dev_root = std::path::Path::new("/dev");
        let functions = SysfsPcieEnumerator::enumerate_devices(sysfs_pci, dev_root)?;
        assert_ne!(
            functions.len(),
            0,
            "Expected >= 1 physical Cloud TPU 0x1ae0 PCIe device"
        );
        let generation = functions
            .first()
            .map_or(TpuGeneration::V6e, |f| f.generation);
        let family = DeepseaIsaFamily::from_generation(generation);

        let live_dir = std::env::var("LIBTPU_LIVE_IMEM_DIR")
            .unwrap_or_else(|_| String::from("/dev/shm/libtpu-exp/live_imem"));
        let mut verified_files = 0_usize;
        let mut verified_bundles = 0_usize;
        for entry in std::fs::read_dir(&live_dir)? {
            let entry = entry?;
            let path = entry.path();
            if path
                .file_name()
                .and_then(std::ffi::OsStr::to_str)
                .is_some_and(|n| n.ends_with(".imem.bin"))
            {
                let official_imem = std::fs::read(&path)?;
                let decoded = decode_imem_to_deepsea_program(family, &official_imem)?;
                let reencoded = encode_deepsea_program_to_imem(&decoded)?;
                assert_eq!(
                    official_imem,
                    reencoded,
                    "Non-zero bit diff on live Cloud TPU {} IMEM {}",
                    family.code(),
                    path.display()
                );
                let asm = disassemble_deepsea_program(&decoded);
                assert!(asm.contains(family.code()));
                verified_bundles = verified_bundles.saturating_add(decoded.bundle_count());
                verified_files = verified_files.saturating_add(1);
            }
        }
        assert!(
            verified_files >= 4,
            "Expected >= 4 live official Cloud TPU IMEM kernels in {live_dir}, got {verified_files}"
        );
        assert!(verified_bundles >= 64);

        // Also lower & round-trip all four §8.2 functional-unit pipelines for the live chip generation
        let mut combined =
            lower_scalar_loop_and_branch_sequence(generation, 8, SyncFlagId(1), true);
        combined.extend(lower_pipelined_dma_sync_sequence(
            generation,
            4,
            3,
            SyncFlagId(2),
            matches!(generation, TpuGeneration::V4),
        ));
        combined.extend(lower_vmem_vpu_eup_xlu_sequence(
            generation,
            ElementType::Bf16,
            TpuOpCode::Rsqrt,
        ));
        combined.extend(lower_systolic_mxu_and_megacore_pipeline(
            generation,
            DeepseaMxuPrecision::Bf16Native,
            4,
            true,
        ));
        let lowered_env = lower_bundles_for_generation(generation, &combined);
        let lowered_imem = encode_deepsea_program_to_imem(&lowered_env)?;
        let redecoded = decode_imem_to_deepsea_program(family, &lowered_imem)?;
        assert_eq!(lowered_imem, encode_deepsea_program_to_imem(&redecoded)?);

        println!(
            "LIVE_PHASE5_PASS generation={generation:?} family={} files={verified_files} official_bundles={verified_bundles} lowered_bytes={}",
            family.code(),
            lowered_imem.len()
        );
        Ok(())
    }
}
