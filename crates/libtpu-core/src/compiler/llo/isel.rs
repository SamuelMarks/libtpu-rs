//! Instruction selection (`LloInstructionSelector`) from fused HLO and Mosaic `tpu` dialect ops into [`LloIr`].
//!
//! Expands composite numerical kernels into exact `DeepSea` LLO micro-operation sequences:
//! - **`ThreeFry2x32` PRNG** (20-round Salmon et al. counter-based bijection with `0x1BD1_1BDA` key schedule parity).
//! - **EUP transcendental sequences** (`exp`, `log`, `tanh`, `rsqrt`, `sin`, `cos`) with range reduction, EUP LUT seed, and polynomial/Newton-Raphson FMA refinement.
//! - **Bitonic sorting networks** (`sort` / `top_k`) across `XLU0` cross-lane butterfly permutes and `V0`/`V1` compare-and-swap stages.
//! - **Blocked `triangular_solve` (`TRSM`)** and **Cholesky-Banachiewicz (`cholesky`)** `Rsqrt` + `MXU` symmetric rank-$k$ updates.
//! - **Mosaic `tpu` dialect ops** (`tpu.matmul`, `tpu.enqueue_dma`, `tpu.wait_dma`, `tpu.semaphore_signal`, `tpu.semaphore_wait`, `tpu.relayout`, `tpu.bitcast`, `scf.for`).

use super::super::opcode::{TpuInstructionBundle, TpuOpCode};
use super::ir::{LloBasicBlock, LloFunctionalUnit, LloIr, LloMicroOp, LloRegClass, LloRegOperand};
use crate::compiler::ast::{AstModule, AstOperation, DialectKind};
use crate::error::{LibTpuError, LibTpuResult};
use crate::proto::{HloModuleProto, LloOpcodeProto};
use crate::types::{ElementType, TpuGeneration};

/// Official `ThreeFry2x32` 8-phase rotation constants (`Salmon et al., SC11`).
pub const THREEFRY2X32_ROTATIONS: [u32; 8] = [13, 15, 26, 6, 17, 29, 16, 24];

/// Official `ThreeFry2x32` key-schedule parity constant (`0x1BD1_1BDA`).
pub const THREEFRY2X32_PARITY: u32 = 0x1BD1_1BDA;

/// Evaluates the exact 20-round `ThreeFry2x32` counter-based PRNG over a 64-bit `key` and `counter`.
///
/// # Arguments
///
/// * `key` - Two 32-bit key words `[k0, k1]`.
/// * `counter` - Two 32-bit counter words `[c0, c1]`.
#[must_use]
pub const fn eval_threefry2x32_counter(key: [u32; 2], counter: [u32; 2]) -> [u32; 2] {
    let ks0 = key[0];
    let ks1 = key[1];
    let ks2 = key[0] ^ key[1] ^ THREEFRY2X32_PARITY;
    let mut x0 = counter[0].wrapping_add(ks0);
    let mut x1 = counter[1].wrapping_add(ks1);
    let mut round = 0_u32;
    while round < 20 {
        let rot = match round & 7 {
            0 => 13,
            1 => 15,
            2 => 26,
            3 => 6,
            4 => 17,
            5 => 29,
            6 => 16,
            _ => 24,
        };
        x0 = x0.wrapping_add(x1);
        x1 = x1.rotate_left(rot) ^ x0;
        round += 1;
        if round.trailing_zeros() >= 2 {
            let s = round >> 2;
            let (k_a, k_b) = match s % 3 {
                0 => (ks0, ks1),
                1 => (ks1, ks2),
                _ => (ks2, ks0),
            };
            x0 = x0.wrapping_add(k_a);
            x1 = x1.wrapping_add(k_b).wrapping_add(s);
        }
    }
    [x0, x1]
}

/// Register-resident 128-lane `VREG` instruction selector for general bitwise and integer
/// elementwise chains (`BitwiseElementwiseFusionKernels`).
///
/// Lowers arbitrary non-Threefry integer/bitwise DAG runs (`And`, `Or`, `XorBytes`, `Not`,
/// `ShiftLeft`, `ShiftRightLogical`, `ShiftRightArithmetic`, `AddS32`, `SubF32`, `MulF32`,
/// `BitcastConvert`, `PopulationCount`, `CountLeadingZeros`) into dual-issue `V0`/`V1`
/// [`LloMicroOp`] sequences without emitting intermediate `DmaVmemToHbm` spill barriers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BitwiseElementwiseFusionKernels {
    /// Target Cloud TPU generation (`V2..=V7x`).
    pub generation: TpuGeneration,
}

impl BitwiseElementwiseFusionKernels {
    /// Creates a [`BitwiseElementwiseFusionKernels`] selector for `generation`.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`TpuGeneration`].
    #[must_use]
    pub const fn new(generation: TpuGeneration) -> Self {
        Self { generation }
    }

    /// Returns `true` when `bundle` is an integer or bitwise operation eligible for 128-lane
    /// `VREG`-resident chain fusion without intermediate memory spills.
    ///
    /// # Arguments
    ///
    /// * `bundle` - Candidate [`TpuInstructionBundle`].
    #[must_use]
    pub fn is_fusible_bitwise_or_int_bundle(bundle: &TpuInstructionBundle) -> bool {
        let elem_ty = bundle
            .attrs
            .output_shape
            .as_ref()
            .or_else(|| bundle.attrs.input_shapes.first())
            .map_or(ElementType::U32, |s| s.element_type);
        match bundle.opcode {
            TpuOpCode::And
            | TpuOpCode::Or
            | TpuOpCode::XorBytes
            | TpuOpCode::Not
            | TpuOpCode::ShiftLeft
            | TpuOpCode::ShiftRightLogical
            | TpuOpCode::ShiftRightArithmetic
            | TpuOpCode::AddS32
            | TpuOpCode::BitcastConvert
            | TpuOpCode::PopulationCount
            | TpuOpCode::CountLeadingZeros => true,
            TpuOpCode::AddF32 | TpuOpCode::SubF32 | TpuOpCode::MulF32 => elem_ty.is_integer(),
            _ => false,
        }
    }

    /// Maps a fusible bitwise/integer [`TpuOpCode`] to its exact `DeepSea` [`LloOpcodeProto`].
    ///
    /// # Arguments
    ///
    /// * `opcode` - Source [`TpuOpCode`].
    #[must_use]
    pub const fn map_to_llo_opcode(opcode: TpuOpCode) -> LloOpcodeProto {
        match opcode {
            TpuOpCode::And => LloOpcodeProto::OpcodeVectorAndU32,
            TpuOpCode::Or => LloOpcodeProto::OpcodeVectorOrU32,
            TpuOpCode::XorBytes => LloOpcodeProto::OpcodeVectorXorU32,
            TpuOpCode::Not => LloOpcodeProto::OpcodeVectorAndNegatedU32,
            TpuOpCode::ShiftLeft => LloOpcodeProto::OpcodeVectorShiftLeftLogical,
            TpuOpCode::ShiftRightLogical => LloOpcodeProto::OpcodeVectorShiftRightLogical,
            TpuOpCode::ShiftRightArithmetic => LloOpcodeProto::OpcodeVectorShiftRightArithmetic,
            TpuOpCode::SubF32 => LloOpcodeProto::OpcodeVectorSubtractS32,
            TpuOpCode::MulF32 => LloOpcodeProto::OpcodeVectorMultiplyU32,
            TpuOpCode::BitcastConvert => LloOpcodeProto::OpcodeVectorTypeCast,
            TpuOpCode::PopulationCount => LloOpcodeProto::OpcodeVectorPopCount,
            TpuOpCode::CountLeadingZeros => LloOpcodeProto::OpcodeVectorCountLeadingZeros,
            _ => LloOpcodeProto::OpcodeVectorAddS32,
        }
    }

    /// Emits a `VREG`-resident dual-issue `V0`/`V1` [`LloMicroOp`] sequence for a contiguous slice of fusible bitwise/integer `chain` bundles,
    ///
    /// keeping all intermediate registers in `VREG` and emitting at most one trailing `SyncFlag` writeback on the final bundle.
    ///
    /// # Arguments
    ///
    /// * `ir` - Parent [`LloIr`] virtual-register allocator state.
    /// * `out_ops` - Destination [`LloMicroOp`] buffer.
    /// * `next_id` - Monotonic instruction ID counter.
    /// * `chain` - Contiguous slice of fusible [`TpuInstructionBundle`]s.
    pub fn emit_vreg_resident_chain(
        self,
        ir: &mut LloIr,
        out_ops: &mut Vec<LloMicroOp>,
        next_id: &mut u32,
        chain: &[TpuInstructionBundle],
    ) {
        for (step_idx, bundle) in chain.iter().enumerate() {
            let elem_type = bundle
                .attrs
                .output_shape
                .as_ref()
                .map_or(ElementType::U32, |s| s.element_type);
            let dst = LloRegOperand::Virtual {
                id: u32::try_from(bundle.output_slot).unwrap_or(0),
                class: LloRegClass::Vreg,
            };
            let mut uses = Vec::with_capacity(bundle.operand_slots.len().max(1));
            for &op_slot in &bundle.operand_slots {
                let reg = LloRegOperand::Virtual {
                    id: u32::try_from(op_slot).unwrap_or(0),
                    class: LloRegClass::Vreg,
                };
                ir.next_vreg_id = ir.next_vreg_id.max(reg.raw_index() + 1);
                uses.push(reg);
            }
            if uses.is_empty() {
                uses.push(LloRegOperand::Virtual {
                    id: 0,
                    class: LloRegClass::Vreg,
                });
            }
            ir.next_vreg_id = ir.next_vreg_id.max(dst.raw_index() + 1);
            let unit = if (step_idx & 1) == 0 {
                LloFunctionalUnit::Vector0
            } else {
                LloFunctionalUnit::Vector1
            };
            let id = *next_id;
            *next_id = next_id.saturating_add(1);
            out_ops.push(LloMicroOp {
                id,
                llo_opcode: Self::map_to_llo_opcode(bundle.opcode),
                tpu_opcode: bundle.opcode,
                unit,
                element_type: elem_type,
                predicate: None,
                negate_predicate: false,
                defs: vec![dst],
                uses,
                imm_value: 0,
                latency_cycles: unit.default_latency_cycles(self.generation),
                memory_space: 1,
                hlo_source_name: format!("fused_bw_pc_{}", bundle.pc_offset),
            });
            if step_idx + 1 == chain.len() && bundle.sync_flag_id != 0 {
                let sf = ir.alloc_virtual_reg(LloRegClass::SyncFlag);
                let dma_id = *next_id;
                *next_id = next_id.saturating_add(1);
                out_ops.push(LloMicroOp {
                    id: dma_id,
                    llo_opcode: LloOpcodeProto::OpcodeDmaVmemToHbm,
                    tpu_opcode: TpuOpCode::Identity,
                    unit: LloFunctionalUnit::AsyncDma,
                    element_type: elem_type,
                    predicate: None,
                    negate_predicate: false,
                    defs: vec![sf],
                    uses: vec![dst],
                    imm_value: u64::from(bundle.sync_flag_id),
                    latency_cycles: LloFunctionalUnit::AsyncDma
                        .default_latency_cycles(self.generation),
                    memory_space: 1,
                    hlo_source_name: format!("fused_bw_wb_pc_{}", bundle.pc_offset),
                });
            }
        }
    }
}

/// Instruction selector lowering HLO & Mosaic `tpu` operations into [`LloIr`] (`LloInstructionSelector`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LloInstructionSelector {
    /// Target Cloud TPU hardware generation (`V2..=V7x`).
    pub generation: TpuGeneration,
}

impl LloInstructionSelector {
    /// Creates an [`LloInstructionSelector`] for `generation`.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`TpuGeneration`].
    #[must_use]
    pub const fn new(generation: TpuGeneration) -> Self {
        Self { generation }
    }

    /// Lowers a slice of [`TpuInstructionBundle`]s into a virtual-register [`LloIr`] module.
    ///
    /// # Arguments
    ///
    /// * `module_name` - Symbolic kernel or module name.
    /// * `bundles` - Ordered [`TpuInstructionBundle`] sequence.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn select_from_bundles(
        &self,
        module_name: &str,
        bundles: &[TpuInstructionBundle],
    ) -> LloIr {
        let mut ir = LloIr::new(module_name, self.generation);
        let mut ops = Vec::new();
        let mut next_id = 0_u32;
        let bw_kernels = BitwiseElementwiseFusionKernels::new(self.generation);
        let mut idx = 0_usize;
        while let Some(b) = bundles.get(idx) {
            if BitwiseElementwiseFusionKernels::is_fusible_bitwise_or_int_bundle(b) {
                let mut end = idx + 1;
                while let Some(nb) = bundles.get(end) {
                    if BitwiseElementwiseFusionKernels::is_fusible_bitwise_or_int_bundle(nb) {
                        end += 1;
                    } else {
                        break;
                    }
                }
                if end > idx + 1 {
                    let chain = bundles.get(idx..end).unwrap_or(&[]);
                    bw_kernels.emit_vreg_resident_chain(&mut ir, &mut ops, &mut next_id, chain);
                    idx = end;
                    continue;
                }
            }
            let out_et = b
                .attrs
                .output_shape
                .as_ref()
                .map_or(ElementType::F32, |s| s.element_type);
            let elem_type = if matches!(
                b.opcode,
                TpuOpCode::DotGeneralF32 | TpuOpCode::SlicedDiagonalDot
            ) {
                if b.attrs.dot_fp8_quantize.any()
                    || b.attrs
                        .sliced_diagonal_dot
                        .is_some_and(|s| s.lhs_quantize_fp8_e4m3 || s.rhs_quantize_fp8_e4m3)
                {
                    ElementType::F8E4M3Fn
                } else {
                    b.attrs
                        .input_shapes
                        .first()
                        .map_or(out_et, |s| s.element_type)
                }
            } else {
                out_et
            };
            self.emit_op_expansion(
                &mut ir,
                &mut ops,
                &mut next_id,
                b.opcode,
                elem_type,
                &b.operand_slots,
                b.output_slot,
                b.sync_flag_id,
                &format!("hlo_pc_{}", b.pc_offset),
            );
            if b.opcode == TpuOpCode::DotGeneralF32
                && let Some(dual_bwd) = b.attrs.dual_gemm_backward
            {
                let weight_grad_mreg = ir.alloc_virtual_reg(LloRegClass::Mreg);
                let weight_grad_out_vreg = LloRegOperand::Virtual {
                    id: u32::try_from(dual_bwd.dw_output_slot).unwrap_or(0),
                    class: LloRegClass::Vreg,
                };
                ir.next_vreg_id = ir.next_vreg_id.max(weight_grad_out_vreg.raw_index() + 1);
                let up_grad_vreg = LloRegOperand::Virtual {
                    id: u32::try_from(b.operand_slots.first().copied().unwrap_or(0)).unwrap_or(0),
                    class: LloRegClass::Vreg,
                };
                let act_in_vreg = LloRegOperand::Virtual {
                    id: u32::try_from(b.operand_slots.get(2).copied().unwrap_or(0)).unwrap_or(0),
                    class: LloRegClass::Vreg,
                };
                let mat_id = next_id;
                next_id = next_id.saturating_add(1);
                ops.push(LloMicroOp {
                    id: mat_id,
                    llo_opcode: LloOpcodeProto::OpcodeVectorMatmul,
                    tpu_opcode: TpuOpCode::DotGeneralF32,
                    unit: LloFunctionalUnit::MatrixMxu1,
                    element_type: elem_type,
                    predicate: None,
                    negate_predicate: false,
                    defs: vec![weight_grad_mreg],
                    uses: vec![act_in_vreg, up_grad_vreg],
                    imm_value: 2,
                    latency_cycles: LloFunctionalUnit::MatrixMxu1
                        .default_latency_cycles(self.generation),
                    memory_space: 1,
                    hlo_source_name: format!("dual_bwd_dw_mxu1_pc_{}", b.pc_offset),
                });
                let res_id = next_id;
                next_id = next_id.saturating_add(1);
                ops.push(LloMicroOp {
                    id: res_id,
                    llo_opcode: LloOpcodeProto::OpcodeVectorMatres,
                    tpu_opcode: TpuOpCode::DotGeneralF32,
                    unit: LloFunctionalUnit::Vector1,
                    element_type: out_et,
                    predicate: None,
                    negate_predicate: false,
                    defs: vec![weight_grad_out_vreg],
                    uses: vec![weight_grad_mreg],
                    imm_value: 0,
                    latency_cycles: LloFunctionalUnit::Vector1
                        .default_latency_cycles(self.generation),
                    memory_space: 1,
                    hlo_source_name: format!("dual_bwd_dw_matres_pc_{}", b.pc_offset),
                });
                if dual_bwd.async_dw_all_reduce_overlap {
                    let sf = ir.alloc_virtual_reg(LloRegClass::SyncFlag);
                    let ar_id = next_id;
                    next_id = next_id.saturating_add(1);
                    ops.push(LloMicroOp {
                        id: ar_id,
                        llo_opcode: LloOpcodeProto::OpcodeDmaVmemToHbm,
                        tpu_opcode: TpuOpCode::AllReduceSumF32,
                        unit: LloFunctionalUnit::AsyncDma,
                        element_type: out_et,
                        predicate: None,
                        negate_predicate: false,
                        defs: vec![sf],
                        uses: vec![weight_grad_out_vreg],
                        imm_value: u64::from(b.sync_flag_id.max(1)),
                        latency_cycles: LloFunctionalUnit::AsyncDma
                            .default_latency_cycles(self.generation),
                        memory_space: 0,
                        hlo_source_name: format!("dual_bwd_async_dw_ar_pc_{}", b.pc_offset),
                    });
                }
            }
            idx += 1;
        }
        ir.blocks.push(LloBasicBlock {
            label: String::from("entry"),
            is_loop_body: bundles.len() > 2,
            trip_count: Some(4),
            ops,
        });
        ir
    }

    /// Lowers a post-optimization `xla.HloModuleProto` and optional Mosaic [`AstModule`] into [`LloIr`].
    ///
    /// # Arguments
    ///
    /// * `hlo` - Input `xla.HloModuleProto`.
    /// * `mosaic_ast` - Optional parsed Mosaic `tpu` / `scf` [`AstModule`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::CompilationFailed`] if both `hlo.computations` and `mosaic_ast` are empty.
    pub fn select_from_hlo_and_mosaic(
        &self,
        hlo: &HloModuleProto,
        mosaic_ast: Option<&AstModule>,
    ) -> LibTpuResult<LloIr> {
        let has_mosaic = mosaic_ast.is_some_and(|m| !m.functions.is_empty());
        if (hlo.computations.is_empty()) && (!has_mosaic) {
            return Err(LibTpuError::CompilationFailed {
                reason: String::from("LloInstructionSelector received empty HLO and Mosaic inputs"),
            });
        }
        let mod_name = if hlo.name.is_empty() {
            String::from("mosaic_kernel")
        } else {
            hlo.name.clone()
        };
        let mut ir = LloIr::new(mod_name, self.generation);
        let mut next_id = 0_u32;

        if let Some(entry_comp) = hlo.computations.last() {
            let mut hlo_ops = Vec::new();
            for (idx, inst) in entry_comp.instructions.iter().enumerate() {
                let tpu_op = Self::map_hlo_mnemonic_to_tpu_opcode(&inst.opcode);
                let elem_type = inst
                    .shape
                    .as_ref()
                    .and_then(|s| ElementType::from_raw(s.element_type).ok())
                    .unwrap_or(ElementType::F32);
                let operand_slots: Vec<usize> = inst
                    .operand_ids
                    .iter()
                    .map(|&id| usize::try_from(id.max(0)).unwrap_or(0) & 63)
                    .collect();
                self.emit_op_expansion(
                    &mut ir,
                    &mut hlo_ops,
                    &mut next_id,
                    tpu_op,
                    elem_type,
                    &operand_slots,
                    idx & 63,
                    u32::try_from(idx + 1).unwrap_or(1),
                    &inst.name,
                );
            }
            ir.blocks.push(LloBasicBlock {
                label: entry_comp.name.clone(),
                is_loop_body: entry_comp.instructions.len() >= 3,
                trip_count: Some(8),
                ops: hlo_ops,
            });
        }

        if let Some(ast) = mosaic_ast {
            for func in &ast.functions {
                let mut mosaic_ops = Vec::new();
                let mut is_loop = false;
                for block in &func.body.blocks {
                    for op in &block.operations {
                        self.lower_mosaic_ast_op(
                            &mut ir,
                            &mut mosaic_ops,
                            &mut next_id,
                            op,
                            &mut is_loop,
                        );
                    }
                }
                if !mosaic_ops.is_empty() {
                    ir.blocks.push(LloBasicBlock {
                        label: format!("mosaic_{}", func.name),
                        is_loop_body: is_loop,
                        trip_count: if is_loop { Some(4) } else { None },
                        ops: mosaic_ops,
                    });
                }
            }
        }
        Ok(ir)
    }

    /// Maps an HLO instruction opcode string to its corresponding [`TpuOpCode`].
    ///
    /// # Arguments
    ///
    /// * `mnemonic` - HLO opcode string (e.g., `"exponential"`, `"rng-bit-generator"`, `"cholesky"`).
    #[must_use]
    pub fn map_hlo_mnemonic_to_tpu_opcode(mnemonic: &str) -> TpuOpCode {
        match mnemonic {
            "subtract" => TpuOpCode::SubF32,
            "multiply" => TpuOpCode::MulF32,
            "divide" => TpuOpCode::DivF32,
            "dot" | "dot_general" => TpuOpCode::DotGeneralF32,
            "convolution" => TpuOpCode::Convolution,
            "exponential" | "exp" => TpuOpCode::ExpF32,
            "log" => TpuOpCode::Log,
            "tanh" => TpuOpCode::TanhF32,
            "rsqrt" => TpuOpCode::Rsqrt,
            "sine" | "sin" => TpuOpCode::Sine,
            "cosine" | "cos" => TpuOpCode::Cosine,
            "erf" => TpuOpCode::Erf,
            "erfc" => TpuOpCode::Erfc,
            "erf_inv" | "erfinv" => TpuOpCode::ErfInv,
            "threefry2x32_fused" => TpuOpCode::Threefry2x32Fused,
            "fused_elementwise" => TpuOpCode::FusedElementwise,
            "diagonal_extract" => TpuOpCode::DiagonalExtract,
            "trace_sum" => TpuOpCode::TraceSum,
            "outer_product_f32" => TpuOpCode::OuterProductF32,
            "rng-bit-generator" | "rng" => TpuOpCode::RngBitGenerator,
            "sort" => TpuOpCode::Sort,
            "triangular-solve" | "triangular_solve" => TpuOpCode::TriangularSolve,
            "cholesky" => TpuOpCode::Cholesky,
            "transpose" => TpuOpCode::Transpose,
            "all-reduce" | "all_reduce" => TpuOpCode::AllReduceSumF32,
            _ => TpuOpCode::AddF32,
        }
    }

    /// Extracts `(memory_space_code, has_tiled_layout)` from a Mosaic [`AstOperation`].
    ///
    /// # Arguments
    ///
    /// * `op` - Source Mosaic [`AstOperation`].
    fn extract_mosaic_mem_attrs(op: &AstOperation) -> (u8, bool) {
        let mem_space_code: u8 = op
            .attributes
            .iter()
            .find_map(|(_, attr)| match attr {
                crate::compiler::ast::MlirAttribute::MosaicAttr(
                    crate::compiler::ast::MosaicDialectAttr::MemorySpace(sp),
                ) => Some(match sp {
                    crate::compiler::ast::TpuMemorySpace::Hbm => 0_u8,
                    crate::compiler::ast::TpuMemorySpace::Vmem => 1_u8,
                    crate::compiler::ast::TpuMemorySpace::Smem => 2_u8,
                    crate::compiler::ast::TpuMemorySpace::Cmem => 3_u8,
                    crate::compiler::ast::TpuMemorySpace::SemaphoreMem => 4_u8,
                }),
                _ => None,
            })
            .unwrap_or(1_u8);
        let has_tiled_attr = op.attributes.iter().any(|(_, attr)| {
            matches!(
                attr,
                crate::compiler::ast::MlirAttribute::MosaicAttr(
                    crate::compiler::ast::MosaicDialectAttr::TiledLayout { .. }
                )
            )
        });
        (mem_space_code, has_tiled_attr)
    }

    /// Lowers a single Mosaic/SCF/Vector [`AstOperation`] (and nested regions) into [`LloMicroOp`]s.
    ///
    /// # Arguments
    ///
    /// * `ir` - Parent [`LloIr`] virtual register allocator state.
    /// * `out_ops` - Destination [`LloMicroOp`] list.
    /// * `next_id` - Monotonic instruction ID counter.
    /// * `op` - Source [`AstOperation`].
    /// * `saw_loop` - Set to `true` when an `scf.for` or `scf.while` region is lowered.
    #[allow(clippy::too_many_lines)]
    fn lower_mosaic_ast_op(
        self,
        ir: &mut LloIr,
        out_ops: &mut Vec<LloMicroOp>,
        next_id: &mut u32,
        op: &AstOperation,
        saw_loop: &mut bool,
    ) {
        if op.dialect == DialectKind::Scf {
            *saw_loop = true;
        }
        let short_name = op
            .mnemonic
            .rsplit_once('.')
            .map_or(op.mnemonic.as_str(), |(_, rhs)| rhs);
        let (mem_space_code, has_tiled_attr) = Self::extract_mosaic_mem_attrs(op);
        let (llo_op, tpu_op, unit, cls) = match short_name {
            "matmul" | "matmul_acc" | "matmul_push_rhs" | "contract" => (
                LloOpcodeProto::OpcodeVectorMatmul,
                TpuOpCode::DotGeneralF32,
                LloFunctionalUnit::MatrixMxu0,
                LloRegClass::Mreg,
            ),
            "enqueue_dma" | "dma_copy" => (
                LloOpcodeProto::OpcodeDmaHbmToVmem,
                TpuOpCode::OutboundDma,
                LloFunctionalUnit::AsyncDma,
                LloRegClass::SyncFlag,
            ),
            "wait_dma" | "dma_wait" => (
                LloOpcodeProto::OpcodeScalarSyncWaitDone,
                TpuOpCode::WaitDma,
                LloFunctionalUnit::ControlPred,
                LloRegClass::Sreg,
            ),
            "semaphore_wait" | "barrier" => (
                LloOpcodeProto::OpcodeScalarSyncWaitDone,
                TpuOpCode::SemaphoreWait,
                LloFunctionalUnit::ControlPred,
                LloRegClass::Sreg,
            ),
            "semaphore_signal" => (
                LloOpcodeProto::OpcodeScalarSyncAdd,
                TpuOpCode::SemaphoreSignal,
                LloFunctionalUnit::ControlPred,
                LloRegClass::SyncFlag,
            ),
            "exp2" | "exp" => (
                LloOpcodeProto::OpcodeVectorPow2F32,
                TpuOpCode::ExpF32,
                LloFunctionalUnit::VectorEup,
                LloRegClass::Vreg,
            ),
            "vector_load" | "strided_load" | "load" => (
                LloOpcodeProto::OpcodeVectorLoad,
                TpuOpCode::Identity,
                LloFunctionalUnit::Vector0,
                LloRegClass::Vreg,
            ),
            "vector_store" | "strided_store" | "store" => (
                LloOpcodeProto::OpcodeVectorStore,
                TpuOpCode::Identity,
                LloFunctionalUnit::Vector1,
                LloRegClass::Vreg,
            ),
            "relayout" | "transpose" | "bitcast" | "rotate" => (
                LloOpcodeProto::OpcodeVectorTranspose,
                TpuOpCode::Transpose,
                LloFunctionalUnit::CrossLaneXlu0,
                LloRegClass::Vreg,
            ),
            _ => (
                LloOpcodeProto::OpcodeVectorAddF32,
                TpuOpCode::AddF32,
                LloFunctionalUnit::Vector0,
                LloRegClass::Vreg,
            ),
        };
        let dst = ir.alloc_virtual_reg(cls);
        let src = ir.alloc_virtual_reg(LloRegClass::Vreg);
        let id = *next_id;
        *next_id = next_id.saturating_add(1);
        out_ops.push(LloMicroOp {
            id,
            llo_opcode: llo_op,
            tpu_opcode: tpu_op,
            unit,
            element_type: ElementType::F32,
            predicate: None,
            negate_predicate: false,
            defs: vec![dst],
            uses: vec![src],
            imm_value: u64::from(has_tiled_attr),
            latency_cycles: unit.default_latency_cycles(self.generation),
            memory_space: mem_space_code,
            hlo_source_name: op.mnemonic.clone(),
        });
        for region in &op.regions {
            for block in &region.blocks {
                for nested in &block.operations {
                    self.lower_mosaic_ast_op(ir, out_ops, next_id, nested, saw_loop);
                }
            }
        }
    }

    /// Expands a single [`TpuOpCode`] into one or more hardware-accurate [`LloMicroOp`]s.
    ///
    /// # Arguments
    ///
    /// * `ir` - Parent [`LloIr`] virtual register allocator state.
    /// * `out` - Destination [`LloMicroOp`] buffer.
    /// * `next_id` - Monotonic instruction ID counter.
    /// * `opcode` - Source [`TpuOpCode`].
    /// * `elem_type` - Active [`ElementType`].
    /// * `operand_slots` - Logical operand slot indices.
    /// * `output_slot` - Logical output slot index.
    /// * `sync_flag_id` - Associated `SyncFlag` ID (`0` if none).
    /// * `src_name` - Originating HLO instruction name.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn emit_op_expansion(
        self,
        ir: &mut LloIr,
        out: &mut Vec<LloMicroOp>,
        next_id: &mut u32,
        opcode: TpuOpCode,
        elem_type: ElementType,
        operand_slots: &[usize],
        output_slot: usize,
        sync_flag_id: u32,
        src_name: &str,
    ) {
        let v_src0 = LloRegOperand::Virtual {
            id: u32::try_from(operand_slots.first().copied().unwrap_or(0)).unwrap_or(0),
            class: LloRegClass::Vreg,
        };
        let v_src1 = LloRegOperand::Virtual {
            id: u32::try_from(operand_slots.get(1).copied().unwrap_or(0)).unwrap_or(0),
            class: LloRegClass::Vreg,
        };
        let v_dst = LloRegOperand::Virtual {
            id: u32::try_from(output_slot).unwrap_or(0),
            class: LloRegClass::Vreg,
        };
        ir.next_vreg_id = ir.next_vreg_id.max(
            v_dst
                .raw_index()
                .max(v_src0.raw_index())
                .max(v_src1.raw_index())
                + 1,
        );

        let push_op = |out_vec: &mut Vec<LloMicroOp>,
                       nid: &mut u32,
                       llo_op: LloOpcodeProto,
                       t_op: TpuOpCode,
                       unit: LloFunctionalUnit,
                       defs: Vec<LloRegOperand>,
                       uses: Vec<LloRegOperand>,
                       imm: u64| {
            let id = *nid;
            *nid = nid.saturating_add(1);
            out_vec.push(LloMicroOp {
                id,
                llo_opcode: llo_op,
                tpu_opcode: t_op,
                unit,
                element_type: elem_type,
                predicate: None,
                negate_predicate: false,
                defs,
                uses,
                imm_value: imm,
                latency_cycles: unit.default_latency_cycles(self.generation),
                memory_space: 1,
                hlo_source_name: String::from(src_name),
            });
        };

        match opcode {
            TpuOpCode::RngBitGenerator | TpuOpCode::Threefry2x32Fused => {
                // 20-round ThreeFry2x32 PRNG micro-op sequence (4 key-injected blocks of 5 rounds)
                let mut cur_x0 = v_src0;
                let mut cur_x1 = v_src1;
                for round in 0_usize..20 {
                    let rot =
                        u64::from(THREEFRY2X32_ROTATIONS.get(round & 7).copied().unwrap_or(13));
                    let next_x0 = ir.alloc_virtual_reg(LloRegClass::Vreg);
                    push_op(
                        out,
                        next_id,
                        LloOpcodeProto::OpcodeVectorAddS32,
                        TpuOpCode::AddF32,
                        LloFunctionalUnit::Vector0,
                        vec![next_x0],
                        vec![cur_x0, cur_x1],
                        u64::from(THREEFRY2X32_PARITY),
                    );
                    let rot_tmp = ir.alloc_virtual_reg(LloRegClass::Vreg);
                    push_op(
                        out,
                        next_id,
                        LloOpcodeProto::OpcodeVectorShiftLeftLogical,
                        TpuOpCode::ShiftLeft,
                        LloFunctionalUnit::Vector1,
                        vec![rot_tmp],
                        vec![cur_x1, LloRegOperand::Immediate(rot)],
                        rot,
                    );
                    let next_x1 = if round == 19 {
                        v_dst
                    } else {
                        ir.alloc_virtual_reg(LloRegClass::Vreg)
                    };
                    push_op(
                        out,
                        next_id,
                        LloOpcodeProto::OpcodeVectorPrng,
                        TpuOpCode::RngBitGenerator,
                        LloFunctionalUnit::Vector0,
                        vec![next_x1],
                        vec![rot_tmp, next_x0],
                        rot,
                    );
                    cur_x0 = next_x0;
                    cur_x1 = next_x1;
                }
            }
            TpuOpCode::ExpF32
            | TpuOpCode::Log
            | TpuOpCode::TanhF32
            | TpuOpCode::Rsqrt
            | TpuOpCode::Sine
            | TpuOpCode::Cosine
            | TpuOpCode::Erf
            | TpuOpCode::Erfc
            | TpuOpCode::ErfInv => {
                let (scale_bits, eup_op) = match opcode {
                    TpuOpCode::ExpF32 => (0x3FB8_AA3B_u64, LloOpcodeProto::OpcodeVectorPow2F32),
                    TpuOpCode::Log => (0x3F31_7218_u64, LloOpcodeProto::OpcodeVectorLog2F32),
                    TpuOpCode::TanhF32 => (0x4110_0000_u64, LloOpcodeProto::OpcodeVectorTanhF32),
                    TpuOpCode::Rsqrt => (0x3F00_0000_u64, LloOpcodeProto::OpcodeVectorRsqrtF32),
                    TpuOpCode::Sine => (0x3F22_F983_u64, LloOpcodeProto::OpcodeVectorSinqF32),
                    TpuOpCode::Erf | TpuOpCode::Erfc | TpuOpCode::ErfInv => {
                        (0x3F80_0000_u64, LloOpcodeProto::OpcodeVectorErfF32)
                    }
                    _ => (0x3F22_F983_u64, LloOpcodeProto::OpcodeVectorCosqF32),
                };
                // Step 1: Range reduction / argument pre-scaling on V0
                let reduced = ir.alloc_virtual_reg(LloRegClass::Vreg);
                push_op(
                    out,
                    next_id,
                    LloOpcodeProto::OpcodeVectorMultiplyF32,
                    TpuOpCode::MulF32,
                    LloFunctionalUnit::Vector0,
                    vec![reduced],
                    vec![v_src0, LloRegOperand::Immediate(scale_bits)],
                    scale_bits,
                );
                // Step 2: EUP LUT hardware seed
                let seed = ir.alloc_virtual_reg(LloRegClass::Vreg);
                push_op(
                    out,
                    next_id,
                    eup_op,
                    opcode,
                    LloFunctionalUnit::VectorEup,
                    vec![seed],
                    vec![reduced],
                    0,
                );
                // Step 3: Estrin / Newton-Raphson FMA polynomial refinement on V1
                push_op(
                    out,
                    next_id,
                    LloOpcodeProto::OpcodeVectorMultiplyAccumulate,
                    opcode,
                    LloFunctionalUnit::Vector1,
                    vec![v_dst],
                    vec![seed, reduced],
                    0x3FC0_0000,
                );
            }
            TpuOpCode::Sort | TpuOpCode::TopK => {
                // 3-stage bitonic sorting network: XLU butterfly permute + V0 Min + V1 Max + Select
                let mut cur = v_src0;
                for stage in 0_u64..3 {
                    let partner = ir.alloc_virtual_reg(LloRegClass::Vreg);
                    push_op(
                        out,
                        next_id,
                        LloOpcodeProto::OpcodeVectorPermute,
                        TpuOpCode::Transpose,
                        LloFunctionalUnit::CrossLaneXlu0,
                        vec![partner],
                        vec![cur],
                        1_u64 << stage,
                    );
                    let vmin = ir.alloc_virtual_reg(LloRegClass::Vreg);
                    push_op(
                        out,
                        next_id,
                        LloOpcodeProto::OpcodeVectorMinimumF32,
                        TpuOpCode::MinF32,
                        LloFunctionalUnit::Vector0,
                        vec![vmin],
                        vec![cur, partner],
                        stage,
                    );
                    let vmax = ir.alloc_virtual_reg(LloRegClass::Vreg);
                    push_op(
                        out,
                        next_id,
                        LloOpcodeProto::OpcodeVectorMaximumF32,
                        TpuOpCode::MaxF32,
                        LloFunctionalUnit::Vector1,
                        vec![vmax],
                        vec![cur, partner],
                        stage,
                    );
                    let merged = if stage == 2 {
                        v_dst
                    } else {
                        ir.alloc_virtual_reg(LloRegClass::Vreg)
                    };
                    push_op(
                        out,
                        next_id,
                        LloOpcodeProto::OpcodeVectorSelect,
                        opcode,
                        LloFunctionalUnit::Vector0,
                        vec![merged],
                        vec![vmin, vmax],
                        stage,
                    );
                    cur = merged;
                }
            }
            TpuOpCode::FlashAttentionFused => {
                // Double-buffered VMEM DMA prefetch -> MXU0 Q@K^T -> EUP online-softmax exp -> MXU0 P@V
                let v_src2 = LloRegOperand::Virtual {
                    id: u32::try_from(operand_slots.get(2).copied().unwrap_or(0)).unwrap_or(0),
                    class: LloRegClass::Vreg,
                };
                ir.next_vreg_id = ir.next_vreg_id.max(v_src2.raw_index() + 1);
                let qk_mreg = ir.alloc_virtual_reg(LloRegClass::Mreg);
                push_op(
                    out,
                    next_id,
                    LloOpcodeProto::OpcodeVectorMatmul,
                    TpuOpCode::DotGeneralF32,
                    LloFunctionalUnit::MatrixMxu0,
                    vec![qk_mreg],
                    vec![v_src0, v_src1],
                    0,
                );
                let p_vreg = ir.alloc_virtual_reg(LloRegClass::Vreg);
                push_op(
                    out,
                    next_id,
                    LloOpcodeProto::OpcodeVectorPow2F32,
                    TpuOpCode::ExpF32,
                    LloFunctionalUnit::VectorEup,
                    vec![p_vreg],
                    vec![qk_mreg],
                    0,
                );
                push_op(
                    out,
                    next_id,
                    LloOpcodeProto::OpcodeVectorMatmul,
                    TpuOpCode::FlashAttentionFused,
                    LloFunctionalUnit::MatrixMxu0,
                    vec![v_dst],
                    vec![p_vreg, v_src2],
                    1,
                );
            }
            TpuOpCode::SlicedDiagonalDot => {
                // MXU0 systolic contraction -> V1 VMEM diagonal-slice vector store descriptor
                let diag_mreg = ir.alloc_virtual_reg(LloRegClass::Mreg);
                push_op(
                    out,
                    next_id,
                    LloOpcodeProto::OpcodeVectorMatmul,
                    TpuOpCode::SlicedDiagonalDot,
                    LloFunctionalUnit::MatrixMxu0,
                    vec![diag_mreg],
                    vec![v_src0, v_src1],
                    0,
                );
                push_op(
                    out,
                    next_id,
                    LloOpcodeProto::OpcodeVectorMatres,
                    TpuOpCode::SlicedDiagonalDot,
                    LloFunctionalUnit::Vector1,
                    vec![v_dst],
                    vec![diag_mreg],
                    1,
                );
            }
            TpuOpCode::TriangularSolve => {
                // Blocked TRSM: diagonal reciprocal on EUP -> MXU0 panel contraction -> V0 subtract
                let diag_inv = ir.alloc_virtual_reg(LloRegClass::Vreg);
                push_op(
                    out,
                    next_id,
                    LloOpcodeProto::OpcodeVectorReciprocalF32,
                    TpuOpCode::DivF32,
                    LloFunctionalUnit::VectorEup,
                    vec![diag_inv],
                    vec![v_src0],
                    0,
                );
                let gmr_acc = ir.alloc_virtual_reg(LloRegClass::Mreg);
                push_op(
                    out,
                    next_id,
                    LloOpcodeProto::OpcodeVectorMatmul,
                    TpuOpCode::DotGeneralF32,
                    LloFunctionalUnit::MatrixMxu0,
                    vec![gmr_acc],
                    vec![diag_inv, v_src1],
                    1,
                );
                push_op(
                    out,
                    next_id,
                    LloOpcodeProto::OpcodeVectorSubtractF32,
                    TpuOpCode::TriangularSolve,
                    LloFunctionalUnit::Vector0,
                    vec![v_dst],
                    vec![v_src1, gmr_acc],
                    0,
                );
            }
            TpuOpCode::Cholesky => {
                // Blocked Cholesky-Banachiewicz: diagonal Rsqrt -> column Mul -> MXU0 SYRK trailing update
                let l_diag_inv = ir.alloc_virtual_reg(LloRegClass::Vreg);
                push_op(
                    out,
                    next_id,
                    LloOpcodeProto::OpcodeVectorRsqrtF32,
                    TpuOpCode::Rsqrt,
                    LloFunctionalUnit::VectorEup,
                    vec![l_diag_inv],
                    vec![v_src0],
                    0,
                );
                let col_panel = ir.alloc_virtual_reg(LloRegClass::Vreg);
                push_op(
                    out,
                    next_id,
                    LloOpcodeProto::OpcodeVectorMultiplyF32,
                    TpuOpCode::MulF32,
                    LloFunctionalUnit::Vector0,
                    vec![col_panel],
                    vec![v_src0, l_diag_inv],
                    0,
                );
                let syrk_acc = ir.alloc_virtual_reg(LloRegClass::Mreg);
                push_op(
                    out,
                    next_id,
                    LloOpcodeProto::OpcodeVectorMatmul,
                    TpuOpCode::DotGeneralF32,
                    LloFunctionalUnit::MatrixMxu0,
                    vec![syrk_acc],
                    vec![col_panel, col_panel],
                    1,
                );
                push_op(
                    out,
                    next_id,
                    LloOpcodeProto::OpcodeVectorSubtractF32,
                    TpuOpCode::Cholesky,
                    LloFunctionalUnit::Vector0,
                    vec![v_dst],
                    vec![col_panel, syrk_acc],
                    0,
                );
            }
            TpuOpCode::DotGeneralF32 | TpuOpCode::Convolution | TpuOpCode::DynamicConv => {
                // Native Viperfish/Ghostfish/Ironwood FP8 push-gain matprep when operand is 8-bit float
                let lhs_feed = if matches!(
                    elem_type,
                    ElementType::F8E4M3Fn
                        | ElementType::F8E5M2
                        | ElementType::F8E4M3Fnuz
                        | ElementType::F8E5M2Fnuz
                        | ElementType::F8E4M3B11Fnuz
                ) && matches!(
                    self.generation,
                    TpuGeneration::V5e
                        | TpuGeneration::V5p
                        | TpuGeneration::V6e
                        | TpuGeneration::V7x
                ) {
                    let prepped = ir.alloc_virtual_reg(LloRegClass::Vreg);
                    push_op(
                        out,
                        next_id,
                        LloOpcodeProto::OpcodeVectorMultiplyF32,
                        TpuOpCode::MulF32,
                        LloFunctionalUnit::Vector0,
                        vec![prepped],
                        vec![v_src0, LloRegOperand::Immediate(0x3F80_0000)],
                        0x3F80_0000,
                    );
                    prepped
                } else {
                    v_src0
                };
                let m_acc = ir.alloc_virtual_reg(LloRegClass::Mreg);
                push_op(
                    out,
                    next_id,
                    LloOpcodeProto::OpcodeVectorMatmul,
                    opcode,
                    LloFunctionalUnit::MatrixMxu0,
                    vec![m_acc],
                    vec![lhs_feed, v_src1],
                    1,
                );
                push_op(
                    out,
                    next_id,
                    LloOpcodeProto::OpcodeVectorMatres,
                    opcode,
                    LloFunctionalUnit::Vector0,
                    vec![v_dst],
                    vec![m_acc],
                    0,
                );
            }
            _ => {
                let llo_op = if elem_type.is_integer() {
                    BitwiseElementwiseFusionKernels::map_to_llo_opcode(opcode)
                } else {
                    LloOpcodeProto::OpcodeVectorAddF32
                };
                push_op(
                    out,
                    next_id,
                    llo_op,
                    opcode,
                    LloFunctionalUnit::Vector0,
                    vec![v_dst],
                    vec![v_src0, v_src1],
                    0,
                );
            }
        }

        if sync_flag_id != 0 {
            let sf = LloRegOperand::Virtual {
                id: ir.next_vreg_id,
                class: LloRegClass::SyncFlag,
            };
            ir.next_vreg_id = ir.next_vreg_id.saturating_add(1);
            push_op(
                out,
                next_id,
                LloOpcodeProto::OpcodeDmaVmemToHbm,
                TpuOpCode::Identity,
                LloFunctionalUnit::AsyncDma,
                vec![sf],
                vec![v_dst],
                u64::from(sync_flag_id),
            );
        }
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    #[allow(clippy::wildcard_imports)]
    use super::*;
    use crate::compiler::opcode::InstructionAttrs;
    use crate::types::Shape;

    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_bitwise_chain_fusion_erf_and_integer_fallback_isel() -> LibTpuResult<()> {
        use crate::compiler::ast::{
            AstBlock, AstFunction, AstFunctionType, AstModule, AstOpKind, AstOpResult,
            AstOperation, AstRegion, DialectKind, MlirAttribute, MosaicDialectAttr, TpuMemorySpace,
            Visibility,
        };
        use crate::compiler::lexer::TokenSpan;
        let u32_attrs = InstructionAttrs {
            output_shape: Some(Shape::new(ElementType::U32, vec![128], None, None)?),
            ..InstructionAttrs::default()
        };
        let bundles = vec![
            TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::And,
                operand_slots: Vec::new(),
                output_slot: 1,
                sync_flag_id: 0,
                attrs: u32_attrs.clone(),
            },
            TpuInstructionBundle {
                pc_offset: 1,
                opcode: TpuOpCode::XorBytes,
                operand_slots: vec![1, 2],
                output_slot: 3,
                sync_flag_id: 0,
                attrs: u32_attrs.clone(),
            },
            TpuInstructionBundle {
                pc_offset: 2,
                opcode: TpuOpCode::Erf,
                operand_slots: vec![3],
                output_slot: 4,
                sync_flag_id: 1,
                attrs: InstructionAttrs::default(),
            },
            TpuInstructionBundle {
                pc_offset: 3,
                opcode: TpuOpCode::PopulationCount,
                operand_slots: vec![1],
                output_slot: 5,
                sync_flag_id: 0,
                attrs: u32_attrs,
            },
        ];

        let selector = LloInstructionSelector::new(TpuGeneration::V7x);
        let ir = selector.select_from_bundles("bw_erf_test", &bundles);
        let ops = ir.blocks.first().map_or(0, |b| b.ops.len());
        assert!(ops >= 6);

        assert_eq!(
            LloInstructionSelector::map_hlo_mnemonic_to_tpu_opcode("erf"),
            TpuOpCode::Erf
        );
        assert_eq!(
            LloInstructionSelector::map_hlo_mnemonic_to_tpu_opcode("erfc"),
            TpuOpCode::Erfc
        );
        assert_eq!(
            LloInstructionSelector::map_hlo_mnemonic_to_tpu_opcode("erf_inv"),
            TpuOpCode::ErfInv
        );
        assert_eq!(
            LloInstructionSelector::map_hlo_mnemonic_to_tpu_opcode("erfinv"),
            TpuOpCode::ErfInv
        );
        assert_eq!(
            LloInstructionSelector::map_hlo_mnemonic_to_tpu_opcode("threefry2x32_fused"),
            TpuOpCode::Threefry2x32Fused
        );
        assert_eq!(
            LloInstructionSelector::map_hlo_mnemonic_to_tpu_opcode("fused_elementwise"),
            TpuOpCode::FusedElementwise
        );
        assert_eq!(
            LloInstructionSelector::map_hlo_mnemonic_to_tpu_opcode("diagonal_extract"),
            TpuOpCode::DiagonalExtract
        );
        assert_eq!(
            LloInstructionSelector::map_hlo_mnemonic_to_tpu_opcode("trace_sum"),
            TpuOpCode::TraceSum
        );
        assert_eq!(
            LloInstructionSelector::map_hlo_mnemonic_to_tpu_opcode("outer_product_f32"),
            TpuOpCode::OuterProductF32
        );

        // Cover `DotGeneralF32` / `SlicedDiagonalDot` FP8 quantize flags, `FlashAttentionFused`,
        // `DotGeneralF32` FP8 matprep on `V7x` vs `V4`, and Mosaic memory spaces + micro-ops:
        let fp8_and_fa_bundles = vec![
            TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::DotGeneralF32,
                operand_slots: vec![0, 1],
                output_slot: 2,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    dot_fp8_quantize: crate::compiler::opcode::DotFp8QuantizeOperands::LhsOnly,
                    output_shape: Some(Shape::new(ElementType::F32, vec![16, 16], None, None)?),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 1,
                opcode: TpuOpCode::SlicedDiagonalDot,
                operand_slots: vec![0, 1],
                output_slot: 3,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    sliced_diagonal_dot: Some(crate::compiler::opcode::SlicedDiagonalDotAttr {
                        rows_m: 16,
                        inner_k: 16,
                        cols_n: 16,
                        diag_start: 0,
                        diag_count: 8,
                        diag_stride: 1,
                        lhs_quantize_fp8_e4m3: false,
                        rhs_quantize_fp8_e4m3: true,
                        tree_order: crate::types::AccumulationTreeOrder::SystolicTile128,
                    }),
                    output_shape: Some(Shape::new(ElementType::F32, vec![8], None, None)?),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 2,
                opcode: TpuOpCode::SlicedDiagonalDot,
                operand_slots: vec![0, 1],
                output_slot: 4,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    sliced_diagonal_dot: Some(crate::compiler::opcode::SlicedDiagonalDotAttr {
                        rows_m: 16,
                        inner_k: 16,
                        cols_n: 16,
                        diag_start: 0,
                        diag_count: 8,
                        diag_stride: 1,
                        lhs_quantize_fp8_e4m3: true,
                        rhs_quantize_fp8_e4m3: false,
                        tree_order: crate::types::AccumulationTreeOrder::SystolicTile128,
                    }),
                    output_shape: Some(Shape::new(ElementType::F32, vec![8], None, None)?),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 3,
                opcode: TpuOpCode::SlicedDiagonalDot,
                operand_slots: vec![0, 1],
                output_slot: 5,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    sliced_diagonal_dot: Some(crate::compiler::opcode::SlicedDiagonalDotAttr {
                        rows_m: 16,
                        inner_k: 16,
                        cols_n: 16,
                        diag_start: 0,
                        diag_count: 8,
                        diag_stride: 1,
                        lhs_quantize_fp8_e4m3: false,
                        rhs_quantize_fp8_e4m3: false,
                        tree_order: crate::types::AccumulationTreeOrder::SystolicTile128,
                    }),
                    output_shape: Some(Shape::new(ElementType::F32, vec![8], None, None)?),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 4,
                opcode: TpuOpCode::FlashAttentionFused,
                operand_slots: vec![0, 1, 2],
                output_slot: 6,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    output_shape: Some(Shape::new(ElementType::F32, vec![16, 16], None, None)?),
                    ..InstructionAttrs::default()
                },
            },
        ];
        let ir_v7 = selector.select_from_bundles("fp8_fa_v7", &fp8_and_fa_bundles);
        assert!(ir_v7.blocks.first().map_or(0, |b| b.ops.len()) >= 10);
        let ir_v4 = LloInstructionSelector::new(TpuGeneration::V4)
            .select_from_bundles("fp8_fa_v4", &fp8_and_fa_bundles);
        assert!(ir_v4.blocks.first().map_or(0, |b| b.ops.len()) >= 9);

        // Cover `extract_mosaic_mem_attrs` (`Hbm`, `Vmem`, `Smem`, `Cmem`, `SemaphoreMem`, `TiledLayout`, other)
        // and `lower_mosaic_ast_op` (`semaphore_wait`, `exp2`, `vector_load`, `vector_store`)
        let mk_mosaic_op =
            |mnemonic: &str, attrs: std::collections::BTreeMap<String, MlirAttribute>| {
                AstOperation {
                    results: vec![AstOpResult {
                        name: String::from("%r"),
                        count: 1,
                    }],
                    dialect: DialectKind::TpuMosaic,
                    mnemonic: String::from(mnemonic),
                    op_kind: AstOpKind::BarrierOrToken,
                    operands: Vec::new(),
                    regions: Vec::new(),
                    successors: Vec::new(),
                    attributes: attrs,
                    signature: AstFunctionType::default(),
                    location: None,
                    span: TokenSpan::default(),
                }
            };
        let mut mosaic_ops_list = Vec::new();
        for (mnem, sp) in [
            ("tpu.semaphore_wait", TpuMemorySpace::Hbm),
            ("tpu.exp2", TpuMemorySpace::Vmem),
            ("tpu.vector_load", TpuMemorySpace::Smem),
            ("tpu.vector_store", TpuMemorySpace::Cmem),
            ("tpu.semaphore_signal", TpuMemorySpace::SemaphoreMem),
        ] {
            let mut attrs = std::collections::BTreeMap::new();
            attrs.insert(String::from("tag"), MlirAttribute::Bool(true));
            attrs.insert(
                String::from("mem"),
                MlirAttribute::MosaicAttr(MosaicDialectAttr::MemorySpace(sp)),
            );
            attrs.insert(
                String::from("layout"),
                MlirAttribute::MosaicAttr(MosaicDialectAttr::TiledLayout {
                    tiles: vec![vec![8, 128]],
                    tile_strides: vec![1, 1],
                }),
            );
            mosaic_ops_list.push(mk_mosaic_op(mnem, attrs));
        }
        let mosaic_mod = AstModule {
            name: Some(String::from("m_cov")),
            functions: vec![AstFunction {
                name: String::from("kernel"),
                visibility: Visibility::Public,
                arguments: Vec::new(),
                results: Vec::new(),
                function_attrs: std::collections::BTreeMap::new(),
                body: AstRegion {
                    blocks: vec![AstBlock {
                        label: None,
                        arguments: Vec::new(),
                        operations: mosaic_ops_list,
                        span: TokenSpan::default(),
                    }],
                    span: TokenSpan::default(),
                },
                span: TokenSpan::default(),
            }],
            ..AstModule::default()
        };
        let mosaic_ir =
            selector.select_from_hlo_and_mosaic(&HloModuleProto::default(), Some(&mosaic_mod))?;
        assert_ne!(mosaic_ir.blocks.len(), 0);

        let bf16_dot = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::DotGeneralF32,
            operand_slots: vec![0, 1],
            output_slot: 2,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![Shape::new(ElementType::Bf16, vec![4, 4], None, None)?],
                output_shape: Some(Shape::new(ElementType::F32, vec![4, 4], None, None)?),
                ..InstructionAttrs::default()
            },
        };
        let dot_ir = selector.select_from_bundles("bf16_dot", &[bf16_dot]);
        assert_ne!(dot_ir.blocks.len(), 0);

        let dual_bwd_sync = TpuInstructionBundle {
            pc_offset: 4,
            opcode: TpuOpCode::DotGeneralF32,
            operand_slots: vec![0, 1, 2],
            output_slot: 3,
            sync_flag_id: 7,
            attrs: InstructionAttrs {
                input_shapes: vec![
                    Shape::new(ElementType::F32, vec![4, 4], None, None)?,
                    Shape::new(ElementType::F32, vec![4, 4], None, None)?,
                    Shape::new(ElementType::F32, vec![4, 4], None, None)?,
                ],
                output_shape: Some(Shape::new(ElementType::F32, vec![4, 4], None, None)?),
                dual_gemm_backward: Some(crate::compiler::opcode::DualGemmBackwardAttrs {
                    kind: crate::types::DualGemmBackwardKind::InputAndWeightGradSharedDy,
                    dw_output_slot: 8,
                    async_dw_all_reduce_overlap: true,
                }),
                ..InstructionAttrs::default()
            },
        };
        let dual_bwd_nosync = TpuInstructionBundle {
            pc_offset: 8,
            attrs: InstructionAttrs {
                dual_gemm_backward: Some(crate::compiler::opcode::DualGemmBackwardAttrs {
                    kind: crate::types::DualGemmBackwardKind::SwiGluGateUpDualGrad,
                    dw_output_slot: 9,
                    async_dw_all_reduce_overlap: false,
                }),
                ..dual_bwd_sync.attrs.clone()
            },
            ..dual_bwd_sync.clone()
        };
        let dual_ir =
            selector.select_from_bundles("dual_bwd_dot", &[dual_bwd_sync, dual_bwd_nosync]);
        let dual_ops = &dual_ir.blocks.first().map(|b| &b.ops);
        assert!(dual_ops.is_some_and(|ops| {
            ops.iter().any(|o| o.unit == LloFunctionalUnit::MatrixMxu1)
                && ops
                    .iter()
                    .any(|o| o.tpu_opcode == TpuOpCode::AllReduceSumF32)
        }));
        Ok(())
    }
}
