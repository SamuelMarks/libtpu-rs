//! Typed register execution for unary math, integer/float binary ALU, fused DAGs, and linear algebra.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

impl TpuCoreVmState {
    /// Evaluates unary CHLO/transcendental ops (`F32`/`F64`) and unary bitwise/integer ops
    /// (`U32`/`S32`) directly over [`TypedRegisterSlot`] lanes.
    ///
    /// # Arguments
    ///
    /// * `bundle` - Unary [`TpuInstructionBundle`].
    /// * `in_et` - Resolved [`ElementType`] (`in_et == out_et`).
    /// * `s0` - Validated source register slot index.
    /// * `typed_regs` - Active [`TypedRegisterSlot`] register slice.
    /// * `pool` - Thread-local [`ExecutionScratchPool`].
    #[allow(
        clippy::too_many_lines,
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss
    )]
    pub(super) fn try_step_typed_unary_ext(
        &mut self,
        bundle: &TpuInstructionBundle,
        in_et: ElementType,
        s0: usize,
        typed_regs: &mut [TypedRegisterSlot],
        pool: &mut ExecutionScratchPool,
    ) -> bool {
        use crate::compiler::TpuOpCode;
        if matches!(bundle.opcode, TpuOpCode::Identity | TpuOpCode::Reshape)
            && matches!(
                in_et,
                ElementType::F32
                    | ElementType::F64
                    | ElementType::U32
                    | ElementType::S32
                    | ElementType::S64
            )
        {
            let cloned = reg_ref(typed_regs, s0).clone_pooled(pool);
            self.pc = bundle.pc_offset;
            self.cycles_executed = self.cycles_executed.saturating_add(1);
            Self::store_typed_slot(typed_regs, bundle.output_slot, cloned, pool);
            return true;
        }

        if in_et == ElementType::F32
            && matches!(
                bundle.opcode,
                TpuOpCode::Erf
                    | TpuOpCode::Erfc
                    | TpuOpCode::ErfInv
                    | TpuOpCode::Sinh
                    | TpuOpCode::Cosh
                    | TpuOpCode::Asinh
                    | TpuOpCode::Acosh
                    | TpuOpCode::Atanh
                    | TpuOpCode::Sine
                    | TpuOpCode::Cosine
                    | TpuOpCode::Asin
                    | TpuOpCode::Acos
                    | TpuOpCode::Atan
            )
            && reg_promote_f32(typed_regs, s0, pool)
        {
            let src = reg_ref(typed_regs, s0).as_f32_slice();
            let mut out = pool.take_f32(src.len());
            match bundle.opcode {
                TpuOpCode::Sine => out.extend(src.iter().map(|&v| v.sin())),
                TpuOpCode::Cosine => out.extend(src.iter().map(|&v| v.cos())),
                TpuOpCode::Asin => out.extend(src.iter().map(|&v| v.clamp(-1.0, 1.0).asin())),
                TpuOpCode::Acos => out.extend(src.iter().map(|&v| v.clamp(-1.0, 1.0).acos())),
                TpuOpCode::Atan => out.extend(src.iter().map(|&v| v.atan())),
                _ => SimulatedTpuHal::eval_chlo_eup_slice_f32(bundle.opcode, src, &mut out),
            }
            self.pc = bundle.pc_offset;
            self.cycles_executed = self.cycles_executed.saturating_add(1);
            Self::store_typed_slot(
                typed_regs,
                bundle.output_slot,
                TypedRegisterSlot::F32(out),
                pool,
            );
            return true;
        }

        if in_et == ElementType::F64
            && matches!(
                bundle.opcode,
                TpuOpCode::Erf
                    | TpuOpCode::Erfc
                    | TpuOpCode::ErfInv
                    | TpuOpCode::Sinh
                    | TpuOpCode::Cosh
                    | TpuOpCode::Asinh
                    | TpuOpCode::Acosh
                    | TpuOpCode::Atanh
            )
            && reg_promote_f64(typed_regs, s0, pool)
        {
            let src = reg_ref(typed_regs, s0).as_f64_slice();
            let mut out = pool.take_f64(src.len());
            SimulatedTpuHal::eval_chlo_eup_slice_f64(bundle.opcode, src, &mut out);
            self.pc = bundle.pc_offset;
            self.cycles_executed = self.cycles_executed.saturating_add(1);
            Self::store_typed_slot(
                typed_regs,
                bundle.output_slot,
                TypedRegisterSlot::F64(out),
                pool,
            );
            return true;
        }

        if in_et == ElementType::U32
            && matches!(
                bundle.opcode,
                TpuOpCode::Not
                    | TpuOpCode::NegF32
                    | TpuOpCode::PopulationCount
                    | TpuOpCode::CountLeadingZeros
            )
            && reg_promote_u32(typed_regs, s0, pool)
        {
            let src = reg_ref(typed_regs, s0).as_u32_slice();
            let mut out = pool.take_u32(src.len());
            match bundle.opcode {
                TpuOpCode::Not => out.extend(src.iter().map(|&v| !v)),
                TpuOpCode::NegF32 => out.extend(src.iter().map(|&v| v.wrapping_neg())),
                TpuOpCode::PopulationCount => out.extend(src.iter().map(|&v| v.count_ones())),
                _ => out.extend(src.iter().map(|&v| v.leading_zeros())),
            }
            self.pc = bundle.pc_offset;
            self.cycles_executed = self.cycles_executed.saturating_add(1);
            Self::store_typed_slot(
                typed_regs,
                bundle.output_slot,
                TypedRegisterSlot::U32(out),
                pool,
            );
            return true;
        }

        if in_et == ElementType::S32
            && matches!(
                bundle.opcode,
                TpuOpCode::Not
                    | TpuOpCode::NegF32
                    | TpuOpCode::Abs
                    | TpuOpCode::PopulationCount
                    | TpuOpCode::CountLeadingZeros
            )
            && reg_promote_i32(typed_regs, s0, pool)
        {
            let src = reg_ref(typed_regs, s0).as_i32_slice();
            let mut out = pool.take_i32(src.len());
            match bundle.opcode {
                TpuOpCode::Not => out.extend(src.iter().map(|&v| !v)),
                TpuOpCode::NegF32 => out.extend(src.iter().map(|&v| v.wrapping_neg())),
                TpuOpCode::Abs => out.extend(src.iter().map(|&v| v.wrapping_abs())),
                TpuOpCode::PopulationCount => {
                    out.extend(src.iter().map(|&v| (v as u32).count_ones() as i32));
                }
                _ => out.extend(src.iter().map(|&v| (v as u32).leading_zeros() as i32)),
            }
            self.pc = bundle.pc_offset;
            self.cycles_executed = self.cycles_executed.saturating_add(1);
            Self::store_typed_slot(
                typed_regs,
                bundle.output_slot,
                TypedRegisterSlot::I32(out),
                pool,
            );
            return true;
        }
        false
    }

    /// Evaluates binary arithmetic, bitwise, shift (with XLA overflow semantics), and comparison ops across `U32`, `S32`, `Pred`,
    ///
    /// and `F32` [`TypedRegisterSlot`] lanes (including scalar splat broadcast).
    ///
    /// # Arguments
    ///
    /// * `bundle` - Binary [`TpuInstructionBundle`].
    /// * `in_et` - Resolved input [`ElementType`].
    /// * `out_et` - Resolved output [`ElementType`].
    /// * `typed_regs` - Active [`TypedRegisterSlot`] register slice.
    /// * `pool` - Thread-local [`ExecutionScratchPool`].
    #[allow(
        clippy::too_many_lines,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap,
        clippy::float_cmp
    )]
    pub(super) fn try_step_typed_binary_int_or_cmp(
        &mut self,
        bundle: &TpuInstructionBundle,
        in_et: ElementType,
        out_et: ElementType,
        typed_regs: &mut [TypedRegisterSlot],
        pool: &mut ExecutionScratchPool,
    ) -> bool {
        use crate::compiler::TpuOpCode;
        let s0 = val_at(&bundle.operand_slots, 0, 0);
        let s1 = val_at(&bundle.operand_slots, 1, 0);
        let is_cmp = matches!(
            bundle.opcode,
            TpuOpCode::CompareEq | TpuOpCode::CompareLt | TpuOpCode::CompareGt
        );
        if is_cmp && out_et != ElementType::Pred {
            return false;
        }
        if !is_cmp && in_et != out_et {
            return false;
        }

        if is_cmp && in_et == ElementType::F32 {
            if !reg_promote_f32(typed_regs, s0, pool) || !reg_promote_f32(typed_regs, s1, pool) {
                return false;
            }
            let lhs = reg_ref(typed_regs, s0).as_f32_slice();
            let rhs = reg_ref(typed_regs, s1).as_f32_slice();
            if lhs.len() != rhs.len() && lhs.len() != 1 && rhs.len() != 1 {
                return false;
            }
            let elem_len = lhs.len().max(rhs.len());
            let fa = lhs.first().copied().unwrap_or(0.0);
            let fb = rhs.first().copied().unwrap_or(0.0);
            let dir = bundle.attrs.comparison_direction.as_str();
            let opcode = bundle.opcode;
            let out = if elem_len >= 262_144 {
                let mut out = pool.take_zeroed_bytes(elem_len);
                let dst_base = out.as_mut_ptr() as usize;
                let total = out.len();
                active_gemm_worker_pool().execute_parallel_items(elem_len, 65_536, |start, cnt| {
                    let len = cnt.min(total.saturating_sub(start));
                    // SAFETY: Disjoint `[start .. start + len)` byte slice of `out`.
                    let dst_sub = unsafe {
                        std::slice::from_raw_parts_mut((dst_base as *mut u8).add(start), len)
                    };
                    for (off, slot_mut) in dst_sub.iter_mut().enumerate() {
                        let idx = start + off;
                        let lx = lhs.get(idx).copied().unwrap_or(fa);
                        let ry = rhs.get(idx).copied().unwrap_or(fb);
                        let bit = match (opcode, dir) {
                            (_, "NE") => lx != ry,
                            (_, "LE") => lx <= ry,
                            (_, "GE") => lx >= ry,
                            (TpuOpCode::CompareEq, _) => lx == ry,
                            (TpuOpCode::CompareLt, _) => lx < ry,
                            _ => lx > ry,
                        };
                        *slot_mut = u8::from(bit);
                    }
                });
                out
            } else {
                let mut out = pool.take_bytes(elem_len);
                for idx in 0..elem_len {
                    let lx = lhs.get(idx).copied().unwrap_or(fa);
                    let ry = rhs.get(idx).copied().unwrap_or(fb);
                    let bit = match (opcode, dir) {
                        (_, "NE") => lx != ry,
                        (_, "LE") => lx <= ry,
                        (_, "GE") => lx >= ry,
                        (TpuOpCode::CompareEq, _) => lx == ry,
                        (TpuOpCode::CompareLt, _) => lx < ry,
                        _ => lx > ry,
                    };
                    out.push(u8::from(bit));
                }
                out
            };
            self.pc = bundle.pc_offset;
            self.cycles_executed = self.cycles_executed.saturating_add(1);
            Self::store_typed_slot(
                typed_regs,
                bundle.output_slot,
                TypedRegisterSlot::Bytes(out),
                pool,
            );
            return true;
        }

        if in_et == ElementType::U32
            && (is_cmp
                || matches!(
                    bundle.opcode,
                    TpuOpCode::AddF32
                        | TpuOpCode::AddS32
                        | TpuOpCode::SubF32
                        | TpuOpCode::MulF32
                        | TpuOpCode::DivF32
                        | TpuOpCode::Rem
                        | TpuOpCode::MaxF32
                        | TpuOpCode::MinF32
                        | TpuOpCode::And
                        | TpuOpCode::Or
                        | TpuOpCode::XorBytes
                        | TpuOpCode::ShiftLeft
                        | TpuOpCode::ShiftRightLogical
                        | TpuOpCode::ShiftRightArithmetic
                ))
        {
            if !reg_promote_u32(typed_regs, s0, pool) || !reg_promote_u32(typed_regs, s1, pool) {
                return false;
            }
            let lhs = reg_ref(typed_regs, s0).as_u32_slice();
            let rhs = reg_ref(typed_regs, s1).as_u32_slice();
            if lhs.len() != rhs.len() && lhs.len() != 1 && rhs.len() != 1 {
                return false;
            }
            let elem_len = lhs.len().max(rhs.len());
            let fa = lhs.first().copied().unwrap_or(0);
            let fb = rhs.first().copied().unwrap_or(0);
            if is_cmp {
                let dir = bundle.attrs.comparison_direction.as_str();
                let mut out = pool.take_bytes(elem_len);
                for idx in 0..elem_len {
                    let lx = lhs.get(idx).copied().unwrap_or(fa);
                    let ry = rhs.get(idx).copied().unwrap_or(fb);
                    let bit = match (bundle.opcode, dir) {
                        (_, "NE") => lx != ry,
                        (_, "LE") => lx <= ry,
                        (_, "GE") => lx >= ry,
                        (TpuOpCode::CompareEq, _) => lx == ry,
                        (TpuOpCode::CompareLt, _) => lx < ry,
                        _ => lx > ry,
                    };
                    out.push(u8::from(bit));
                }
                self.pc = bundle.pc_offset;
                self.cycles_executed = self.cycles_executed.saturating_add(1);
                Self::store_typed_slot(
                    typed_regs,
                    bundle.output_slot,
                    TypedRegisterSlot::Bytes(out),
                    pool,
                );
                return true;
            }
            let eval_u32 = |lx: u32, ry: u32| -> u32 {
                match bundle.opcode {
                    TpuOpCode::AddF32 | TpuOpCode::AddS32 => lx.wrapping_add(ry),
                    TpuOpCode::SubF32 => lx.wrapping_sub(ry),
                    TpuOpCode::MulF32 => lx.wrapping_mul(ry),
                    TpuOpCode::DivF32 => lx.checked_div(ry).unwrap_or(u32::MAX),
                    TpuOpCode::Rem => lx.checked_rem(ry).unwrap_or(lx),
                    TpuOpCode::MaxF32 => lx.max(ry),
                    TpuOpCode::MinF32 => lx.min(ry),
                    TpuOpCode::And => lx & ry,
                    TpuOpCode::Or => lx | ry,
                    TpuOpCode::XorBytes => lx ^ ry,
                    TpuOpCode::ShiftLeft => {
                        if ry >= 32 {
                            0
                        } else {
                            lx << ry
                        }
                    }
                    _ => {
                        if ry >= 32 {
                            0
                        } else {
                            lx >> ry
                        }
                    }
                }
            };
            let mut out = pool.take_u32(elem_len);
            if lhs.len() == rhs.len() {
                out.extend(lhs.iter().zip(rhs).map(|(&lx, &ry)| eval_u32(lx, ry)));
            } else {
                for idx in 0..elem_len {
                    let lx = lhs.get(idx).copied().unwrap_or(fa);
                    let ry = rhs.get(idx).copied().unwrap_or(fb);
                    out.push(eval_u32(lx, ry));
                }
            }
            self.pc = bundle.pc_offset;
            self.cycles_executed = self.cycles_executed.saturating_add(1);
            Self::store_typed_slot(
                typed_regs,
                bundle.output_slot,
                TypedRegisterSlot::U32(out),
                pool,
            );
            return true;
        }

        if in_et == ElementType::S32
            && (is_cmp
                || matches!(
                    bundle.opcode,
                    TpuOpCode::AddF32
                        | TpuOpCode::AddS32
                        | TpuOpCode::SubF32
                        | TpuOpCode::MulF32
                        | TpuOpCode::DivF32
                        | TpuOpCode::Rem
                        | TpuOpCode::MaxF32
                        | TpuOpCode::MinF32
                        | TpuOpCode::And
                        | TpuOpCode::Or
                        | TpuOpCode::XorBytes
                        | TpuOpCode::ShiftLeft
                        | TpuOpCode::ShiftRightLogical
                        | TpuOpCode::ShiftRightArithmetic
                ))
        {
            if !reg_promote_i32(typed_regs, s0, pool) || !reg_promote_i32(typed_regs, s1, pool) {
                return false;
            }
            let lhs = reg_ref(typed_regs, s0).as_i32_slice();
            let rhs = reg_ref(typed_regs, s1).as_i32_slice();
            if lhs.len() != rhs.len() && lhs.len() != 1 && rhs.len() != 1 {
                return false;
            }
            let elem_len = lhs.len().max(rhs.len());
            let fa = lhs.first().copied().unwrap_or(0);
            let fb = rhs.first().copied().unwrap_or(0);
            if is_cmp {
                let dir = bundle.attrs.comparison_direction.as_str();
                let opcode = bundle.opcode;
                let out = if elem_len >= 262_144 {
                    let mut out = pool.take_zeroed_bytes(elem_len);
                    let dst_base = out.as_mut_ptr() as usize;
                    let total = out.len();
                    active_gemm_worker_pool().execute_parallel_items(
                        elem_len,
                        65_536,
                        |start, cnt| {
                            let len = cnt.min(total.saturating_sub(start));
                            // SAFETY: Disjoint `[start .. start + len)` byte slice of `out`.
                            let dst_sub = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (dst_base as *mut u8).add(start),
                                    len,
                                )
                            };
                            for (off, slot_mut) in dst_sub.iter_mut().enumerate() {
                                let idx = start + off;
                                let lx = lhs.get(idx).copied().unwrap_or(fa);
                                let ry = rhs.get(idx).copied().unwrap_or(fb);
                                let bit = match (opcode, dir) {
                                    (_, "NE") => lx != ry,
                                    (_, "LE") => lx <= ry,
                                    (_, "GE") => lx >= ry,
                                    (TpuOpCode::CompareEq, _) => lx == ry,
                                    (TpuOpCode::CompareLt, _) => lx < ry,
                                    _ => lx > ry,
                                };
                                *slot_mut = u8::from(bit);
                            }
                        },
                    );
                    out
                } else {
                    let mut out = pool.take_bytes(elem_len);
                    for idx in 0..elem_len {
                        let lx = lhs.get(idx).copied().unwrap_or(fa);
                        let ry = rhs.get(idx).copied().unwrap_or(fb);
                        let bit = match (opcode, dir) {
                            (_, "NE") => lx != ry,
                            (_, "LE") => lx <= ry,
                            (_, "GE") => lx >= ry,
                            (TpuOpCode::CompareEq, _) => lx == ry,
                            (TpuOpCode::CompareLt, _) => lx < ry,
                            _ => lx > ry,
                        };
                        out.push(u8::from(bit));
                    }
                    out
                };
                self.pc = bundle.pc_offset;
                self.cycles_executed = self.cycles_executed.saturating_add(1);
                Self::store_typed_slot(
                    typed_regs,
                    bundle.output_slot,
                    TypedRegisterSlot::Bytes(out),
                    pool,
                );
                return true;
            }
            let opcode = bundle.opcode;
            let eval_i32 = |lx: i32, ry: i32| -> i32 {
                match opcode {
                    TpuOpCode::AddF32 | TpuOpCode::AddS32 => lx.wrapping_add(ry),
                    TpuOpCode::SubF32 => lx.wrapping_sub(ry),
                    TpuOpCode::MulF32 => lx.wrapping_mul(ry),
                    TpuOpCode::DivF32 => {
                        if ry == 0 {
                            -1
                        } else {
                            lx.wrapping_div(ry)
                        }
                    }
                    TpuOpCode::Rem => {
                        if ry == 0 {
                            lx
                        } else {
                            lx.wrapping_rem(ry)
                        }
                    }
                    TpuOpCode::MaxF32 => lx.max(ry),
                    TpuOpCode::MinF32 => lx.min(ry),
                    TpuOpCode::And => lx & ry,
                    TpuOpCode::Or => lx | ry,
                    TpuOpCode::XorBytes => lx ^ ry,
                    TpuOpCode::ShiftLeft => {
                        if (0..32).contains(&ry) {
                            ((lx as u32) << (ry as u32)) as i32
                        } else {
                            0
                        }
                    }
                    TpuOpCode::ShiftRightLogical => {
                        if (0..32).contains(&ry) {
                            ((lx as u32) >> (ry as u32)) as i32
                        } else {
                            0
                        }
                    }
                    _ => {
                        if ry < 0 {
                            0
                        } else if ry >= 32 {
                            if lx < 0 { -1 } else { 0 }
                        } else {
                            lx >> (ry as u32)
                        }
                    }
                }
            };
            let out = if elem_len >= 262_144 {
                let mut out = pool.take_zeroed_i32(elem_len);
                let dst_base = out.as_mut_ptr() as usize;
                let total = out.len();
                let same_len = lhs.len() == rhs.len();
                active_gemm_worker_pool().execute_parallel_items(elem_len, 65_536, |start, cnt| {
                    let len = cnt.min(total.saturating_sub(start));
                    // SAFETY: Disjoint `[start .. start + len)` slice of `out`.
                    let dst_sub = unsafe {
                        std::slice::from_raw_parts_mut((dst_base as *mut i32).add(start), len)
                    };
                    if same_len {
                        let l_sub = lhs.get(start..start + len).unwrap_or(&[]);
                        let r_sub = rhs.get(start..start + len).unwrap_or(&[]);
                        for ((slot_mut, &lx), &ry) in dst_sub.iter_mut().zip(l_sub).zip(r_sub) {
                            *slot_mut = eval_i32(lx, ry);
                        }
                    } else {
                        for (off, slot_mut) in dst_sub.iter_mut().enumerate() {
                            let idx = start + off;
                            let lx = lhs.get(idx).copied().unwrap_or(fa);
                            let ry = rhs.get(idx).copied().unwrap_or(fb);
                            *slot_mut = eval_i32(lx, ry);
                        }
                    }
                });
                out
            } else {
                let mut out = pool.take_i32(elem_len);
                if lhs.len() == rhs.len() {
                    out.extend(lhs.iter().zip(rhs).map(|(&lx, &ry)| eval_i32(lx, ry)));
                } else {
                    for idx in 0..elem_len {
                        let lx = lhs.get(idx).copied().unwrap_or(fa);
                        let ry = rhs.get(idx).copied().unwrap_or(fb);
                        out.push(eval_i32(lx, ry));
                    }
                }
                out
            };
            self.pc = bundle.pc_offset;
            self.cycles_executed = self.cycles_executed.saturating_add(1);
            Self::store_typed_slot(
                typed_regs,
                bundle.output_slot,
                TypedRegisterSlot::I32(out),
                pool,
            );
            return true;
        }

        if in_et == ElementType::Pred
            && (is_cmp
                || matches!(
                    bundle.opcode,
                    TpuOpCode::And | TpuOpCode::Or | TpuOpCode::XorBytes
                ))
        {
            reg_ensure_bytes(typed_regs, s0, pool);
            reg_ensure_bytes(typed_regs, s1, pool);
            let lhs = reg_ref(typed_regs, s0).as_bytes_slice();
            let rhs = reg_ref(typed_regs, s1).as_bytes_slice();
            if lhs.len() != rhs.len() && lhs.len() != 1 && rhs.len() != 1 {
                return false;
            }
            let elem_len = lhs.len().max(rhs.len());
            let fa = u8::from(lhs.first().copied().unwrap_or(0) != 0);
            let fb = u8::from(rhs.first().copied().unwrap_or(0) != 0);
            let dir = bundle.attrs.comparison_direction.as_str();
            let opcode = bundle.opcode;
            let eval_pred = |lx: u8, ry: u8| -> u8 {
                let bx = u8::from(lx != 0);
                let by = u8::from(ry != 0);
                if is_cmp {
                    let bit = match (opcode, dir) {
                        (_, "NE") => bx != by,
                        (_, "LE") => bx <= by,
                        (_, "GE") => bx >= by,
                        (TpuOpCode::CompareEq, _) => bx == by,
                        (TpuOpCode::CompareLt, _) => bx < by,
                        _ => bx > by,
                    };
                    u8::from(bit)
                } else {
                    match opcode {
                        TpuOpCode::And => bx & by,
                        TpuOpCode::Or => bx | by,
                        _ => bx ^ by,
                    }
                }
            };
            let out = if elem_len >= 262_144 {
                let mut out = pool.take_zeroed_bytes(elem_len);
                let dst_base = out.as_mut_ptr() as usize;
                let total = out.len();
                let same_len = lhs.len() == rhs.len();
                active_gemm_worker_pool().execute_parallel_items(elem_len, 65_536, |start, cnt| {
                    let len = cnt.min(total.saturating_sub(start));
                    // SAFETY: Disjoint `[start .. start + len)` byte slice of `out`.
                    let dst_sub = unsafe {
                        std::slice::from_raw_parts_mut((dst_base as *mut u8).add(start), len)
                    };
                    if same_len {
                        let l_sub = lhs.get(start..start + len).unwrap_or(&[]);
                        let r_sub = rhs.get(start..start + len).unwrap_or(&[]);
                        for ((slot_mut, &lx), &ry) in dst_sub.iter_mut().zip(l_sub).zip(r_sub) {
                            *slot_mut = eval_pred(lx, ry);
                        }
                    } else {
                        for (off, slot_mut) in dst_sub.iter_mut().enumerate() {
                            let idx = start + off;
                            let lx = lhs.get(idx).copied().unwrap_or(fa);
                            let ry = rhs.get(idx).copied().unwrap_or(fb);
                            *slot_mut = eval_pred(lx, ry);
                        }
                    }
                });
                out
            } else {
                let mut out = pool.take_bytes(elem_len);
                if lhs.len() == rhs.len() {
                    out.extend(lhs.iter().zip(rhs).map(|(&lx, &ry)| eval_pred(lx, ry)));
                } else {
                    for idx in 0..elem_len {
                        let lx = lhs.get(idx).copied().unwrap_or(fa);
                        let ry = rhs.get(idx).copied().unwrap_or(fb);
                        out.push(eval_pred(lx, ry));
                    }
                }
                out
            };
            self.pc = bundle.pc_offset;
            self.cycles_executed = self.cycles_executed.saturating_add(1);
            Self::store_typed_slot(
                typed_regs,
                bundle.output_slot,
                TypedRegisterSlot::Bytes(out),
                pool,
            );
            return true;
        }
        false
    }

    /// Evaluates a [`crate::compiler::TpuOpCode::FusedElementwise`] bundle in `4096`-element L1-cache strip-mined chunks directly over [`TypedRegisterSlot::F32`] and `Pred` / `Bf16`
    ///
    /// [`TypedRegisterSlot::Bytes`] operands using `pool`'s persistent `strip_scratch` buffer.
    ///
    /// # Arguments
    ///
    /// * `bundle` - Fused [`TpuInstructionBundle`] carrying `attrs.fused_dag`.
    /// * `typed_regs` - Active [`TypedRegisterSlot`] register file.
    /// * `pool` - Thread-local [`ExecutionScratchPool`].
    pub(super) fn try_step_fused_elementwise_typed(
        &mut self,
        bundle: &TpuInstructionBundle,
        typed_regs: &mut [TypedRegisterSlot],
        pool: &mut ExecutionScratchPool,
    ) -> bool {
        let Some(ref dag) = bundle.attrs.fused_dag else {
            return false;
        };
        if bundle.operand_slots.iter().any(|&s| s >= typed_regs.len()) {
            return false;
        }
        let is_bf16_out = bundle
            .attrs
            .output_shape
            .as_ref()
            .is_some_and(|s| s.element_type == ElementType::Bf16);
        let default_in_et = if is_bf16_out {
            ElementType::Bf16
        } else {
            ElementType::F32
        };
        for (idx, &slot) in bundle.operand_slots.iter().enumerate() {
            let et = bundle
                .attrs
                .input_shapes
                .get(idx)
                .map_or(default_in_et, |s| s.element_type);
            if matches!(et, ElementType::Pred | ElementType::Bf16) {
                reg_ensure_bytes(typed_regs, slot, pool);
            } else if !reg_promote_f32(typed_regs, slot, pool) {
                return false;
            }
        }
        if is_bf16_out {
            let out_bytes = {
                let mut views: Vec<FusedExtInputView<'_>> =
                    Vec::with_capacity(bundle.operand_slots.len());
                for (idx, &slot) in bundle.operand_slots.iter().enumerate() {
                    let et = bundle
                        .attrs
                        .input_shapes
                        .get(idx)
                        .map_or(default_in_et, |s| s.element_type);
                    if et == ElementType::Pred {
                        views.push(FusedExtInputView::PredBytes(
                            reg_ref(typed_regs, slot).as_bytes_slice(),
                        ));
                    } else if et == ElementType::Bf16 {
                        views.push(FusedExtInputView::Bf16Bytes(
                            reg_ref(typed_regs, slot).as_bytes_slice(),
                        ));
                    } else {
                        views.push(FusedExtInputView::F32(
                            reg_ref(typed_regs, slot).as_f32_slice(),
                        ));
                    }
                }
                SimulatedTpuHal::eval_fused_elementwise_dag_to_typed_bytes(
                    dag,
                    &views,
                    ElementType::Bf16,
                )
            };
            self.pc = bundle.pc_offset;
            self.cycles_executed = self.cycles_executed.saturating_add(1);
            Self::store_typed_slot(
                typed_regs,
                bundle.output_slot,
                TypedRegisterSlot::Bytes(out_bytes),
                pool,
            );
            return true;
        }
        let mut out = pool.take_zeroed_f32(dag.output_elems);
        let mut scratch = pool.take_strip_scratch();
        {
            let mut views: Vec<FusedExtInputView<'_>> =
                Vec::with_capacity(bundle.operand_slots.len());
            for (idx, &slot) in bundle.operand_slots.iter().enumerate() {
                let et = bundle
                    .attrs
                    .input_shapes
                    .get(idx)
                    .map_or(ElementType::F32, |s| s.element_type);
                if et == ElementType::Pred {
                    views.push(FusedExtInputView::PredBytes(
                        reg_ref(typed_regs, slot).as_bytes_slice(),
                    ));
                } else {
                    views.push(FusedExtInputView::F32(
                        reg_ref(typed_regs, slot).as_f32_slice(),
                    ));
                }
            }
            SimulatedTpuHal::eval_fused_elementwise_dag_f32(dag, &views, &mut scratch, &mut out);
        }
        pool.recycle_strip_scratch(scratch);
        self.pc = bundle.pc_offset;
        self.cycles_executed = self.cycles_executed.saturating_add(1);
        Self::store_typed_slot(
            typed_regs,
            bundle.output_slot,
            TypedRegisterSlot::F32(out),
            pool,
        );
        true
    }

    /// Evaluates [`crate::compiler::TpuOpCode::DiagonalExtract`], [`crate::compiler::TpuOpCode::TraceSum`],
    ///
    /// and [`crate::compiler::TpuOpCode::OuterProductF32`] directly on [`TypedRegisterSlot::F32`] buffers.
    ///
    /// # Arguments
    ///
    /// * `bundle` - Linear-algebra special [`TpuInstructionBundle`].
    /// * `in_et` - Primary input [`ElementType`].
    /// * `out_et` - Output [`ElementType`].
    /// * `typed_regs` - Active [`TypedRegisterSlot`] register file.
    /// * `pool` - Thread-local [`ExecutionScratchPool`].
    #[allow(clippy::too_many_lines)]
    pub(super) fn try_step_linalg_special_typed(
        &mut self,
        bundle: &TpuInstructionBundle,
        in_et: ElementType,
        out_et: ElementType,
        typed_regs: &mut [TypedRegisterSlot],
        pool: &mut ExecutionScratchPool,
    ) -> bool {
        use crate::compiler::TpuOpCode;
        if in_et != ElementType::F32 || out_et != ElementType::F32 {
            return false;
        }
        match bundle.opcode {
            TpuOpCode::DiagonalExtract | TpuOpCode::TraceSum => {
                let Some(&s0) = bundle.operand_slots.first() else {
                    return false;
                };
                if s0 >= typed_regs.len() || !reg_promote_f32(typed_regs, s0, pool) {
                    return false;
                }
                let Some(in_sh) = bundle.attrs.input_shapes.first() else {
                    return false;
                };
                if in_sh.dims.len() != 2 {
                    return false;
                }
                let rows = usize::try_from(val_at(&in_sh.dims, 0, 0)).unwrap_or(0);
                let cols = usize::try_from(val_at(&in_sh.dims, 1, 0)).unwrap_or(0);
                let diag_len = rows.min(cols);
                let src = reg_ref(typed_regs, s0).as_f32_slice();
                let mut out = if bundle.opcode == TpuOpCode::DiagonalExtract {
                    let mut v = pool.take_f32(diag_len);
                    for i in 0..diag_len {
                        v.push(src.get(i * cols + i).copied().unwrap_or(0.0_f32));
                    }
                    v
                } else {
                    let mut v = pool.take_f32(1);
                    let sum: f32 = (0..diag_len)
                        .map(|i| src.get(i * cols + i).copied().unwrap_or(0.0_f32))
                        .sum();
                    v.push(sum);
                    v
                };
                if out.is_empty() {
                    out.push(0.0_f32);
                }
                self.pc = bundle.pc_offset;
                self.cycles_executed = self.cycles_executed.saturating_add(1);
                Self::store_typed_slot(
                    typed_regs,
                    bundle.output_slot,
                    TypedRegisterSlot::F32(out),
                    pool,
                );
                true
            }
            TpuOpCode::OuterProductF32 => {
                if bundle.operand_slots.len() != 2 {
                    return false;
                }
                let s0 = val_at(&bundle.operand_slots, 0, 0);
                let s1 = val_at(&bundle.operand_slots, 1, 0);
                if s0 >= typed_regs.len()
                    || s1 >= typed_regs.len()
                    || !reg_promote_f32(typed_regs, s0, pool)
                    || !reg_promote_f32(typed_regs, s1, pool)
                {
                    return false;
                }
                let lhs = reg_ref(typed_regs, s0).as_f32_slice();
                let rhs = reg_ref(typed_regs, s1).as_f32_slice();
                let mut out = pool.take_f32(lhs.len().saturating_mul(rhs.len()));
                for &x in lhs {
                    for &y in rhs {
                        out.push(x * y);
                    }
                }
                self.pc = bundle.pc_offset;
                self.cycles_executed = self.cycles_executed.saturating_add(1);
                Self::store_typed_slot(
                    typed_regs,
                    bundle.output_slot,
                    TypedRegisterSlot::F32(out),
                    pool,
                );
                true
            }
            _ => false,
        }
    }
}
