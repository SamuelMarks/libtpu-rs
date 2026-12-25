//! Typed register dispatcher for `FlashAttention`, reductions, control flow, and liveness recycling.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

impl TpuCoreVmState {
    /// Evaluates common straight-line `F32`, `Bf16`, `F64`, `S32`, `U32`, and `S64` elementwise, fused PRNG, CHLO transcendental, bitwise,
    ///
    /// and strided reduction bundles directly over [`TypedRegisterSlot`] lanes backed by `pool`.
    ///
    /// # Arguments
    ///
    /// * `bundle` - Lowered [`TpuInstructionBundle`] to evaluate.
    /// * `default_elem_type` - Fallback [`ElementType`] when shapes are omitted.
    /// * `typed_regs` - Mutable slice of active [`TypedRegisterSlot`] registers.
    /// * `pool` - Thread-local [`ExecutionScratchPool`] providing scratch vectors.
    #[allow(clippy::too_many_lines)]
    pub(super) fn try_step_typed_bundle(
        &mut self,
        bundle: &TpuInstructionBundle,
        default_elem_type: ElementType,
        typed_regs: &mut [TypedRegisterSlot],
        pool: &mut ExecutionScratchPool,
    ) -> bool {
        use crate::compiler::TpuOpCode;
        if !bundle.attrs.extra_output_shapes.is_empty() {
            return false;
        }
        if bundle.opcode == TpuOpCode::Threefry2x32Fused {
            return self.try_step_threefry_fused_typed(bundle, typed_regs, pool);
        }
        if bundle.opcode == TpuOpCode::FusedElementwise {
            return self.try_step_fused_elementwise_typed(bundle, typed_regs, pool);
        }
        let out_et = bundle
            .attrs
            .output_shape
            .as_ref()
            .map_or(default_elem_type, |s| s.element_type);
        let in_et = bundle
            .attrs
            .input_shapes
            .first()
            .map_or(out_et, |s| s.element_type);

        if bundle.opcode == TpuOpCode::FlashAttentionFused
            && out_et == ElementType::F32
            && bundle.attrs.slice_limits.is_empty()
            && bundle.operand_slots.len() >= 3
            && bundle.operand_slots.iter().all(|&s| s < typed_regs.len())
            && let Some(ref fa) = bundle.attrs.flash_attention
        {
            let sq = val_at(&bundle.operand_slots, 0, 0);
            let sk = val_at(&bundle.operand_slots, 1, 0);
            let sv = val_at(&bundle.operand_slots, 2, 0);
            let q_et = bundle
                .attrs
                .input_shapes
                .first()
                .map_or(in_et, |s| s.element_type);
            let k_et = bundle
                .attrs
                .input_shapes
                .get(1)
                .map_or(q_et, |s| s.element_type);
            let v_et = bundle
                .attrs
                .input_shapes
                .get(2)
                .map_or(k_et, |s| s.element_type);
            let unpack_reg = |regs: &mut [TypedRegisterSlot],
                              idx: usize,
                              et: ElementType,
                              p: &mut ExecutionScratchPool|
             -> Vec<f32> {
                if et == ElementType::F32 && reg_promote_f32(regs, idx, p) {
                    reg_ref(regs, idx).as_f32_slice().to_vec()
                } else {
                    reg_ensure_bytes(regs, idx, p);
                    emulator::unpack_bytes_to_f32(et, reg_ref(regs, idx).as_bytes_slice())
                }
            };
            let q_vec = unpack_reg(typed_regs, sq, q_et, pool);
            let k_vec = unpack_reg(typed_regs, sk, k_et, pool);
            let v_vec = unpack_reg(typed_regs, sv, v_et, pool);
            let mask_opt = if let Some(&sm) = bundle.operand_slots.get(3) {
                reg_ensure_bytes(typed_regs, sm, pool);
                let mdims = bundle
                    .attrs
                    .input_shapes
                    .get(3)
                    .map_or(&[][..], |s| s.dims.as_slice());
                Some((reg_ref(typed_regs, sm).as_bytes_slice(), mdims))
            } else {
                None
            };
            let out_f32 =
                emulator::eval_flash_attention_fused_f32(fa, &q_vec, &k_vec, &v_vec, mask_opt);
            self.pc = bundle.pc_offset;
            self.cycles_executed = self.cycles_executed.saturating_add(16);
            Self::store_typed_slot(
                typed_regs,
                bundle.output_slot,
                TypedRegisterSlot::F32(out_f32),
                pool,
            );
            return true;
        }

        if bundle.opcode == TpuOpCode::SlicedDiagonalDot
            && out_et == ElementType::F32
            && bundle.operand_slots.len() == 2
            && bundle.operand_slots.iter().all(|&s| s < typed_regs.len())
            && let Some(ref sd) = bundle.attrs.sliced_diagonal_dot
        {
            let sl = val_at(&bundle.operand_slots, 0, 0);
            let sr = val_at(&bundle.operand_slots, 1, 0);
            let lhs_et = bundle
                .attrs
                .input_shapes
                .first()
                .map_or(in_et, |s| s.element_type);
            let rhs_et = bundle
                .attrs
                .input_shapes
                .get(1)
                .map_or(lhs_et, |s| s.element_type);
            reg_ensure_bytes(typed_regs, sl, pool);
            reg_ensure_bytes(typed_regs, sr, pool);
            let out_f32 = emulator::eval_sliced_diagonal_dot_to_f32(
                sd,
                lhs_et,
                reg_ref(typed_regs, sl).as_bytes_slice(),
                rhs_et,
                reg_ref(typed_regs, sr).as_bytes_slice(),
                bundle.attrs.precision_mode,
            );
            self.pc = bundle.pc_offset;
            self.cycles_executed = self.cycles_executed.saturating_add(4);
            Self::store_typed_slot(
                typed_regs,
                bundle.output_slot,
                TypedRegisterSlot::F32(out_f32),
                pool,
            );
            return true;
        }

        if matches!(
            bundle.opcode,
            TpuOpCode::DiagonalExtract | TpuOpCode::TraceSum | TpuOpCode::OuterProductF32
        ) {
            return self.try_step_linalg_special_typed(bundle, in_et, out_et, typed_regs, pool);
        }
        if bundle.opcode == TpuOpCode::DotGeneralF32 {
            return self.try_step_dot_general_typed(bundle, in_et, out_et, typed_regs, pool);
        }
        if matches!(bundle.opcode, TpuOpCode::Select | TpuOpCode::Clamp) {
            return self.try_step_typed_ternary(bundle, out_et, typed_regs, pool);
        }

        if bundle.opcode == TpuOpCode::Constant && bundle.attrs.has_constant_payload() {
            let c_payload = bundle.attrs.constant_payload();
            let mut buf = pool.take_bytes(c_payload.len());
            buf.extend_from_slice(c_payload);
            self.pc = bundle.pc_offset;
            self.cycles_executed = self.cycles_executed.saturating_add(1);
            Self::store_typed_slot(
                typed_regs,
                bundle.output_slot,
                TypedRegisterSlot::Bytes(buf),
                pool,
            );
            return true;
        }

        if matches!(
            bundle.opcode,
            TpuOpCode::ReduceSumF32 | TpuOpCode::ReduceMax | TpuOpCode::ReduceMin
        ) && in_et == ElementType::F32
            && out_et == ElementType::F32
            && !bundle.attrs.reduce_dims.is_empty()
            && let Some(&s0) = bundle.operand_slots.first()
            && s0 < typed_regs.len()
            && reg_promote_f32(typed_regs, s0, pool)
        {
            let src = reg_ref(typed_regs, s0).as_f32_slice();
            let plan = StridedReductionPlan::from_attrs(src.len(), &bundle.attrs);
            let read_f = |i: usize| src.get(i).copied().unwrap_or(0.0_f32);
            let eff_op = match bundle.opcode {
                TpuOpCode::ReduceMax => CollectiveReductionOp::Max,
                TpuOpCode::ReduceMin => CollectiveReductionOp::Min,
                _ => bundle.attrs.reduce_op_kind,
            };
            let out_vec = match eff_op {
                CollectiveReductionOp::Max => {
                    plan.execute(src.len(), f32::NEG_INFINITY, read_f, f32::max)
                }
                CollectiveReductionOp::Min => {
                    plan.execute(src.len(), f32::INFINITY, read_f, f32::min)
                }
                CollectiveReductionOp::Product => {
                    plan.execute(src.len(), 1.0_f32, read_f, |a, b| a * b)
                }
                CollectiveReductionOp::Sum => {
                    plan.execute(src.len(), 0.0_f32, read_f, |a, b| a + b)
                }
            };
            self.pc = bundle.pc_offset;
            self.cycles_executed = self.cycles_executed.saturating_add(1);
            Self::store_typed_slot(
                typed_regs,
                bundle.output_slot,
                TypedRegisterSlot::F32(out_vec),
                pool,
            );
            return true;
        }

        if !bundle.attrs.reduce_dims.is_empty() || !bundle.attrs.sub_computations.is_empty() {
            return false;
        }

        if self.try_step_typed_convert_or_shape(bundle, in_et, out_et, typed_regs, pool) {
            return true;
        }

        if bundle.operand_slots.len() == 1 {
            if in_et != out_et {
                return false;
            }
            let s0 = val_at(&bundle.operand_slots, 0, 0);
            if s0 >= typed_regs.len() {
                return false;
            }
            if self.try_step_typed_unary_ext(bundle, in_et, s0, typed_regs, pool) {
                return true;
            }
            if in_et == ElementType::F32
                && matches!(
                    bundle.opcode,
                    TpuOpCode::NegF32
                        | TpuOpCode::Abs
                        | TpuOpCode::Floor
                        | TpuOpCode::Ceil
                        | TpuOpCode::Sqrt
                        | TpuOpCode::Rsqrt
                        | TpuOpCode::ExpF32
                        | TpuOpCode::Expm1
                        | TpuOpCode::Log
                        | TpuOpCode::Log1p
                        | TpuOpCode::TanhF32
                        | TpuOpCode::Logistic
                )
                && reg_promote_f32(typed_regs, s0, pool)
            {
                let src = reg_ref(typed_regs, s0).as_f32_slice();
                let vpu_prof = active_vpu_transcendental_profile();
                let mut out = pool.take_f32(src.len());
                match bundle.opcode {
                    TpuOpCode::NegF32 => out.extend(src.iter().map(|&v| -v)),
                    TpuOpCode::Abs => out.extend(src.iter().map(|&v| v.abs())),
                    TpuOpCode::Floor => out.extend(src.iter().map(|&v| v.floor())),
                    TpuOpCode::Ceil => out.extend(src.iter().map(|&v| v.ceil())),
                    TpuOpCode::Sqrt => {
                        out.extend(src.iter().map(|&v| {
                            vpu_eup_rom::eval_sqrt_with_profile_f32(vpu_prof, v.max(0.0))
                        }));
                    }
                    TpuOpCode::Rsqrt => out.extend(src.iter().map(|&v| 1.0 / v.max(1e-12).sqrt())),
                    TpuOpCode::ExpF32 => out.extend(
                        src.iter()
                            .map(|&v| vpu_eup_rom::eval_exp_with_profile_f32(vpu_prof, v)),
                    ),
                    TpuOpCode::Expm1 => {
                        out.extend(
                            src.iter()
                                .copied()
                                .map(SimulatedTpuHal::eval_expm1_taylor_pade_f32),
                        );
                    }
                    TpuOpCode::Log => {
                        out.extend(src.iter().copied().map(SimulatedTpuHal::eval_log_ieee_f32));
                    }
                    TpuOpCode::Log1p => {
                        out.extend(
                            src.iter()
                                .copied()
                                .map(SimulatedTpuHal::eval_log1p_taylor_pade_f32),
                        );
                    }
                    TpuOpCode::TanhF32 => out.extend(
                        src.iter()
                            .map(|&v| vpu_eup_rom::eval_tanh_with_profile_f32(vpu_prof, v)),
                    ),
                    _ => {
                        out.extend(
                            src.iter()
                                .map(|&v| vpu_eup_rom::eval_logistic_with_profile_f32(vpu_prof, v)),
                        );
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
                return true;
            }
            return false;
        }

        if bundle.operand_slots.len() != 2
            || bundle
                .attrs
                .input_shapes
                .get(1)
                .is_some_and(|s| s.element_type != in_et)
        {
            return false;
        }
        let s0 = val_at(&bundle.operand_slots, 0, 0);
        let s1 = val_at(&bundle.operand_slots, 1, 0);
        if s0 >= typed_regs.len() || s1 >= typed_regs.len() {
            return false;
        }

        if self.try_step_typed_binary_int_or_cmp(bundle, in_et, out_et, typed_regs, pool) {
            return true;
        }
        if in_et != out_et {
            return false;
        }

        match in_et {
            ElementType::F32
                if matches!(
                    bundle.opcode,
                    TpuOpCode::AddF32
                        | TpuOpCode::AddS32
                        | TpuOpCode::SubF32
                        | TpuOpCode::MulF32
                        | TpuOpCode::DivF32
                        | TpuOpCode::Rem
                        | TpuOpCode::Pow
                        | TpuOpCode::Atan2
                        | TpuOpCode::MaxF32
                        | TpuOpCode::MinF32
                ) =>
            {
                if !reg_promote_f32(typed_regs, s0, pool) || !reg_promote_f32(typed_regs, s1, pool)
                {
                    return false;
                }
                let lhs_vals = reg_ref(typed_regs, s0).as_f32_slice();
                let rhs_vals = reg_ref(typed_regs, s1).as_f32_slice();
                if lhs_vals.len() != rhs_vals.len() && lhs_vals.len() != 1 && rhs_vals.len() != 1 {
                    return false;
                }
                let elem_len = lhs_vals.len().max(rhs_vals.len());
                let opcode = bundle.opcode;
                let eval_f32_pair = |lx: f32, ry: f32| -> f32 {
                    match opcode {
                        TpuOpCode::AddF32 | TpuOpCode::AddS32 => lx + ry,
                        TpuOpCode::SubF32 => lx - ry,
                        TpuOpCode::MulF32 => lx * ry,
                        TpuOpCode::DivF32 => lx / ry,
                        TpuOpCode::Rem => xla_tpu_rem_f32(lx, ry),
                        TpuOpCode::Pow => SimulatedTpuHal::eval_cody_waite_pow_f32(lx, ry),
                        TpuOpCode::Atan2 => lx.atan2(ry),
                        TpuOpCode::MaxF32 => lx.max(ry),
                        _ => lx.min(ry),
                    }
                };
                let out = if elem_len >= 262_144 {
                    let mut out = pool.take_zeroed_f32(elem_len);
                    let dst_base = out.as_mut_ptr() as usize;
                    let total = out.len();
                    let fa = lhs_vals.first().copied().unwrap_or(0.0);
                    let fb = rhs_vals.first().copied().unwrap_or(0.0);
                    let same_len = lhs_vals.len() == rhs_vals.len();
                    active_gemm_worker_pool().execute_parallel_items(
                        elem_len,
                        65_536,
                        |start, cnt| {
                            let len = cnt.min(total.saturating_sub(start));
                            // SAFETY: Disjoint `[start .. start + len)` slice of `out`.
                            let dst_sub = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (dst_base as *mut f32).add(start),
                                    len,
                                )
                            };
                            if same_len {
                                let l_sub = lhs_vals.get(start..start + len).unwrap_or(&[]);
                                let r_sub = rhs_vals.get(start..start + len).unwrap_or(&[]);
                                for ((slot_mut, &lx), &ry) in
                                    dst_sub.iter_mut().zip(l_sub).zip(r_sub)
                                {
                                    *slot_mut = eval_f32_pair(lx, ry);
                                }
                            } else {
                                for (off, slot_mut) in dst_sub.iter_mut().enumerate() {
                                    let idx = start + off;
                                    let lx = lhs_vals.get(idx).copied().unwrap_or(fa);
                                    let ry = rhs_vals.get(idx).copied().unwrap_or(fb);
                                    *slot_mut = eval_f32_pair(lx, ry);
                                }
                            }
                        },
                    );
                    out
                } else if lhs_vals.len() == rhs_vals.len()
                    && matches!(
                        opcode,
                        TpuOpCode::AddF32
                            | TpuOpCode::AddS32
                            | TpuOpCode::SubF32
                            | TpuOpCode::MulF32
                    )
                {
                    let mut out = pool.take_zeroed_f32(elem_len);
                    let kind = match opcode {
                        TpuOpCode::SubF32 => 1_u8,
                        TpuOpCode::MulF32 => 2_u8,
                        _ => 0_u8,
                    };
                    SimulatedTpuHal::eval_simd_binary_arith_f32_strip(
                        kind, &mut out, lhs_vals, rhs_vals,
                    );
                    out
                } else if lhs_vals.len() == rhs_vals.len() {
                    let mut out = pool.take_f32(elem_len);
                    out.extend(
                        lhs_vals
                            .iter()
                            .zip(rhs_vals)
                            .map(|(&lx, &ry)| eval_f32_pair(lx, ry)),
                    );
                    out
                } else {
                    let mut out = pool.take_f32(elem_len);
                    let fa = lhs_vals.first().copied().unwrap_or(0.0);
                    let fb = rhs_vals.first().copied().unwrap_or(0.0);
                    for idx in 0..elem_len {
                        let lhs_el = lhs_vals.get(idx).copied().unwrap_or(fa);
                        let rhs_el = rhs_vals.get(idx).copied().unwrap_or(fb);
                        out.push(eval_f32_pair(lhs_el, rhs_el));
                    }
                    out
                };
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
            ElementType::Bf16
                if matches!(
                    bundle.opcode,
                    TpuOpCode::AddF32 | TpuOpCode::SubF32 | TpuOpCode::MulF32
                ) =>
            {
                reg_ensure_bytes(typed_regs, s0, pool);
                reg_ensure_bytes(typed_regs, s1, pool);
                let a = reg_ref(typed_regs, s0).as_bytes_slice();
                let b = reg_ref(typed_regs, s1).as_bytes_slice();
                if a.is_empty() || a.len() != b.len() || (a.len() % 2) != 0 {
                    return false;
                }
                let mut out = pool.take_bytes(a.len());
                for (ca, cb) in a.chunks_exact(2).zip(b.chunks_exact(2)) {
                    let xa = f32::from_bits(
                        u32::from(u16::from_le_bytes([val_at(ca, 0, 0), val_at(ca, 1, 0)])) << 16,
                    );
                    let yb = f32::from_bits(
                        u32::from(u16::from_le_bytes([val_at(cb, 0, 0), val_at(cb, 1, 0)])) << 16,
                    );
                    let r = match bundle.opcode {
                        TpuOpCode::AddF32 => xa + yb,
                        TpuOpCode::SubF32 => xa - yb,
                        _ => xa * yb,
                    };
                    out.extend_from_slice(&f32_to_bf16_bits_rne(r).to_le_bytes());
                }
                self.pc = bundle.pc_offset;
                self.cycles_executed = self.cycles_executed.saturating_add(1);
                Self::store_typed_slot(
                    typed_regs,
                    bundle.output_slot,
                    TypedRegisterSlot::Bytes(out),
                    pool,
                );
                true
            }
            ElementType::F64
                if matches!(
                    bundle.opcode,
                    TpuOpCode::AddF32 | TpuOpCode::SubF32 | TpuOpCode::MulF32
                ) =>
            {
                if !reg_promote_f64(typed_regs, s0, pool) || !reg_promote_f64(typed_regs, s1, pool)
                {
                    return false;
                }
                let a = reg_ref(typed_regs, s0).as_f64_slice();
                let b = reg_ref(typed_regs, s1).as_f64_slice();
                if a.len() != b.len() {
                    return false;
                }
                let mut out = pool.take_f64(a.len());
                match bundle.opcode {
                    TpuOpCode::AddF32 => out.extend(a.iter().zip(b).map(|(&x, &y)| x + y)),
                    TpuOpCode::SubF32 => out.extend(a.iter().zip(b).map(|(&x, &y)| x - y)),
                    _ => out.extend(a.iter().zip(b).map(|(&x, &y)| x * y)),
                }
                self.pc = bundle.pc_offset;
                self.cycles_executed = self.cycles_executed.saturating_add(1);
                Self::store_typed_slot(
                    typed_regs,
                    bundle.output_slot,
                    TypedRegisterSlot::F64(out),
                    pool,
                );
                true
            }
            ElementType::S64
                if matches!(
                    bundle.opcode,
                    TpuOpCode::AddF32
                        | TpuOpCode::AddS32
                        | TpuOpCode::SubF32
                        | TpuOpCode::MulF32
                        | TpuOpCode::And
                        | TpuOpCode::Or
                        | TpuOpCode::XorBytes
                ) =>
            {
                if !reg_promote_i64(typed_regs, s0, pool) || !reg_promote_i64(typed_regs, s1, pool)
                {
                    return false;
                }
                let a = reg_ref(typed_regs, s0).as_i64_slice();
                let b = reg_ref(typed_regs, s1).as_i64_slice();
                if a.len() != b.len() {
                    return false;
                }
                let mut out = pool.take_i64(a.len());
                match bundle.opcode {
                    TpuOpCode::AddF32 | TpuOpCode::AddS32 => {
                        out.extend(a.iter().zip(b).map(|(&x, &y)| x.wrapping_add(y)));
                    }
                    TpuOpCode::SubF32 => {
                        out.extend(a.iter().zip(b).map(|(&x, &y)| x.wrapping_sub(y)));
                    }
                    TpuOpCode::MulF32 => {
                        out.extend(a.iter().zip(b).map(|(&x, &y)| x.wrapping_mul(y)));
                    }
                    TpuOpCode::And => out.extend(a.iter().zip(b).map(|(&x, &y)| x & y)),
                    TpuOpCode::Or => out.extend(a.iter().zip(b).map(|(&x, &y)| x | y)),
                    _ => out.extend(a.iter().zip(b).map(|(&x, &y)| x ^ y)),
                }
                self.pc = bundle.pc_offset;
                self.cycles_executed = self.cycles_executed.saturating_add(1);
                Self::store_typed_slot(
                    typed_regs,
                    bundle.output_slot,
                    TypedRegisterSlot::I64(out),
                    pool,
                );
                true
            }
            _ => false,
        }
    }

    /// Executes a `While` loop bundle in-place across [`TypedRegisterSlot`] registers backed by `pool`,
    ///
    /// recycling previous iteration buffers into `pool` so small-trip-count (`<= 64`) and bounded integer/bitwise/float loops run with zero per-iteration heap allocations.
    ///
    /// # Arguments
    ///
    /// * `bundle` - `While` [`TpuInstructionBundle`] carrying condition and body sub-computations.
    /// * `default_elem_type` - Fallback [`ElementType`].
    /// * `typed_regs` - Mutable flat [`TypedRegisterSlot`] register slice.
    /// * `pool` - Thread-local [`ExecutionScratchPool`].
    /// * `last_result` - Mutable fallback output byte buffer.
    #[allow(clippy::too_many_lines)]
    pub(super) fn step_while_bundle_typed(
        &mut self,
        bundle: &TpuInstructionBundle,
        default_elem_type: ElementType,
        typed_regs: &mut [TypedRegisterSlot],
        pool: &mut ExecutionScratchPool,
        last_result: &mut Vec<u8>,
    ) {
        let mut init_slots: smallvec::SmallVec<[TypedRegisterSlot; 16]> =
            smallvec::SmallVec::with_capacity(bundle.attrs.while_state_slots.len());
        for &in_slot in &bundle.operand_slots {
            let cloned = typed_regs
                .get(in_slot)
                .map_or_else(TypedRegisterSlot::default, |r| r.clone_pooled(pool));
            init_slots.push(cloned);
        }
        for (&st_slot, init_val) in bundle.attrs.while_state_slots.iter().zip(init_slots) {
            Self::store_typed_slot(typed_regs, st_slot, init_val, pool);
        }
        let cond_bundles = bundle
            .attrs
            .sub_computations
            .first()
            .map_or(&[][..], Vec::as_slice);
        let body_bundles = bundle
            .attrs
            .sub_computations
            .get(1)
            .map_or(&[][..], Vec::as_slice);
        let body_slots = &bundle.attrs.while_body_slots;
        let state_slots = &bundle.attrs.while_state_slots;
        let can_ping_pong_move = body_slots.iter().enumerate().all(|(idx, &bs)| {
            !state_slots.contains(&bs)
                && body_slots
                    .iter()
                    .enumerate()
                    .all(|(other_idx, &other_bs)| idx == other_idx || bs != other_bs)
        });
        let mut next_vals: smallvec::SmallVec<[TypedRegisterSlot; 16]> =
            smallvec::SmallVec::with_capacity(body_slots.len());
        for _ in 0..MAX_WHILE_ITERATIONS {
            self.step_typed_bundle_list(
                cond_bundles,
                default_elem_type,
                typed_regs,
                pool,
                last_result,
            );
            let keep_going = bundle
                .attrs
                .while_cond_slot
                .and_then(|cs| typed_regs.get(cs))
                .is_some_and(TypedRegisterSlot::is_truthy);
            if !keep_going {
                break;
            }
            self.step_typed_bundle_list(
                body_bundles,
                default_elem_type,
                typed_regs,
                pool,
                last_result,
            );
            next_vals.clear();
            if can_ping_pong_move {
                for &bs in body_slots {
                    let moved = typed_regs
                        .get_mut(bs)
                        .map_or_else(TypedRegisterSlot::default, std::mem::take);
                    next_vals.push(moved);
                }
            } else {
                for &bs in body_slots {
                    let cloned = typed_regs
                        .get(bs)
                        .map_or_else(TypedRegisterSlot::default, |r| r.clone_pooled(pool));
                    next_vals.push(cloned);
                }
            }
            for (&st_slot, next_val) in state_slots.iter().zip(next_vals.drain(..)) {
                Self::store_typed_slot(typed_regs, st_slot, next_val, pool);
            }
        }
        if let Some(&last_st) = state_slots.last()
            && let Some(reg) = typed_regs.get(last_st)
        {
            let prev = std::mem::replace(last_result, reg.to_le_bytes_pooled(pool));
            pool.recycle_bytes(prev);
        }
    }

    /// Executes a `Conditional` branch bundle in-place across [`TypedRegisterSlot`] registers backed by `pool` with `O(1)` scalar branch selector indexing and stack-inline
    ///
    /// `SmallVec` result marshaling.
    ///
    /// # Arguments
    ///
    /// * `bundle` - `Conditional` [`TpuInstructionBundle`] carrying branch sub-computations.
    /// * `default_elem_type` - Fallback [`ElementType`].
    /// * `typed_regs` - Mutable flat [`TypedRegisterSlot`] register slice.
    /// * `pool` - Thread-local [`ExecutionScratchPool`].
    /// * `last_result` - Mutable fallback output byte buffer.
    pub(super) fn step_conditional_bundle_typed(
        &mut self,
        bundle: &TpuInstructionBundle,
        default_elem_type: ElementType,
        typed_regs: &mut [TypedRegisterSlot],
        pool: &mut ExecutionScratchPool,
        last_result: &mut Vec<u8>,
    ) {
        let num_br = bundle.attrs.sub_computations.len();
        let branch_idx = if bundle.attrs.conditional_is_indexed {
            let sel_ty = bundle
                .attrs
                .input_shapes
                .first()
                .map_or(ElementType::S32, |s| s.element_type);
            let raw_i = bundle
                .operand_slots
                .first()
                .and_then(|&s| typed_regs.get(s))
                .map_or(0_i64, |r| r.first_i64_scalar(sel_ty));
            if raw_i < 0 {
                num_br.saturating_sub(1)
            } else {
                let max_br = num_br.saturating_sub(1);
                usize::try_from(raw_i).unwrap_or(max_br).min(max_br)
            }
        } else if bundle
            .operand_slots
            .first()
            .and_then(|&s| typed_regs.get(s))
            .is_some_and(TypedRegisterSlot::is_truthy)
        {
            0
        } else {
            1.min(num_br.saturating_sub(1))
        };
        let chosen = bundle
            .attrs
            .sub_computations
            .get(branch_idx)
            .map_or(&[][..], Vec::as_slice);
        self.step_typed_bundle_list(chosen, default_elem_type, typed_regs, pool, last_result);
        if let Some(br_outs) = bundle.attrs.branch_output_slots.get(branch_idx) {
            let mut vals: smallvec::SmallVec<[TypedRegisterSlot; 16]> =
                smallvec::SmallVec::with_capacity(br_outs.len());
            for &s in br_outs {
                vals.push(
                    typed_regs
                        .get(s)
                        .map_or_else(TypedRegisterSlot::default, |r| r.clone_pooled(pool)),
                );
            }
            for (&dst_s, val) in bundle.attrs.conditional_result_slots.iter().zip(vals) {
                Self::store_typed_slot(typed_regs, dst_s, val, pool);
            }
        }
    }

    /// Marks every register slot referenced inside nested `sub_computations` as `usize::MAX`
    /// in `last_use` so nested control-flow operands are never prematurely recycled.
    ///
    /// # Arguments
    ///
    /// * `bundle` - Parent [`TpuInstructionBundle`] whose nested regions are scanned.
    /// * `last_use` - Per-slot last-use bundle index vector (`usize::MAX` = pinned live).
    pub(super) fn pin_nested_control_flow_slots(
        bundle: &TpuInstructionBundle,
        last_use: &mut [usize],
    ) {
        for &s in bundle
            .attrs
            .while_state_slots
            .iter()
            .chain(bundle.attrs.while_body_slots.iter())
            .chain(bundle.attrs.conditional_result_slots.iter())
        {
            if let Some(cell) = last_use.get_mut(s) {
                *cell = usize::MAX;
            }
        }
        if let Some(cs) = bundle.attrs.while_cond_slot
            && let Some(cell) = last_use.get_mut(cs)
        {
            *cell = usize::MAX;
        }
        for br in &bundle.attrs.branch_output_slots {
            for &s in br {
                if let Some(cell) = last_use.get_mut(s) {
                    *cell = usize::MAX;
                }
            }
        }
        for sub in &bundle.attrs.sub_computations {
            for sb in sub {
                for &op_s in &sb.operand_slots {
                    if let Some(cell) = last_use.get_mut(op_s) {
                        *cell = usize::MAX;
                    }
                }
                if let Some(cell) = last_use.get_mut(sb.output_slot) {
                    *cell = usize::MAX;
                }
                Self::pin_nested_control_flow_slots(sb, last_use);
            }
        }
    }

    /// Computes per-slot last-use top-level bundle indices (`usize::MAX` for live-out `output_slots`, multiply-defined slots,
    ///
    /// or slots accessed inside nested `While`/`Conditional` regions) so dead intermediate activations and superseded weight buffers recycle into [`ExecutionScratchPool`] immediately across unrolled multi-step training graphs.
    ///
    /// # Arguments
    ///
    /// * `bundles` - Top-level lowered [`TpuInstructionBundle`] sequence.
    /// * `output_slots` - Live-out program result slots.
    /// * `total_slots` - Total register slot count.
    pub(crate) fn compute_top_level_slot_last_uses(
        bundles: &[TpuInstructionBundle],
        output_slots: &[usize],
        total_slots: usize,
    ) -> Vec<usize> {
        let mut last_use = vec![0_usize; total_slots];
        let mut def_counts = vec![0_u16; total_slots];
        for (b_idx, b) in bundles.iter().enumerate() {
            for off in 0..=b.attrs.extra_output_shapes.len() {
                if let Some(dc) = def_counts.get_mut(b.output_slot + off) {
                    *dc = dc.saturating_add(1);
                }
            }
            for &op_s in &b.operand_slots {
                if let Some(lu) = last_use.get_mut(op_s)
                    && *lu != usize::MAX
                {
                    *lu = (*lu).max(b_idx);
                }
            }
            if !b.attrs.sub_computations.is_empty() {
                Self::pin_nested_control_flow_slots(b, &mut last_use);
            }
        }
        for (lu, &dc) in last_use.iter_mut().zip(&def_counts) {
            if dc > 1 {
                *lu = usize::MAX;
            }
        }
        for &out_s in output_slots {
            if let Some(lu) = last_use.get_mut(out_s) {
                *lu = usize::MAX;
            }
        }
        last_use
    }

    /// Evaluates a slice of [`TpuInstructionBundle`]s across `typed_regs` backed by `pool`,
    /// supporting nested `While` and `Conditional` structured control flow in-place.
    ///
    /// # Arguments
    ///
    /// * `bundles` - Slice of lowered [`TpuInstructionBundle`]s to step sequentially.
    /// * `default_elem_type` - Fallback [`ElementType`].
    /// * `typed_regs` - Mutable [`TypedRegisterSlot`] register file.
    /// * `pool` - Thread-local [`ExecutionScratchPool`].
    /// * `last_result` - Mutable fallback output byte buffer.
    pub(super) fn step_typed_bundle_list(
        &mut self,
        bundles: &[TpuInstructionBundle],
        default_elem_type: ElementType,
        typed_regs: &mut [TypedRegisterSlot],
        pool: &mut ExecutionScratchPool,
        last_result: &mut Vec<u8>,
    ) {
        self.step_typed_bundle_list_with_liveness(
            bundles,
            default_elem_type,
            typed_regs,
            pool,
            last_result,
            None,
        );
    }

    /// Evaluates a slice of [`TpuInstructionBundle`]s across `typed_regs` backed by `pool`,
    ///
    /// immediately recycling dead SSA [`TypedRegisterSlot`] buffers into `pool` when `slot_liveness` indicates a slot's final consumer has retired.
    ///
    /// # Arguments
    ///
    /// * `bundles` - Slice of lowered [`TpuInstructionBundle`]s to step sequentially.
    /// * `default_elem_type` - Fallback [`ElementType`].
    /// * `typed_regs` - Mutable [`TypedRegisterSlot`] register file.
    /// * `pool` - Thread-local [`ExecutionScratchPool`].
    /// * `last_result` - Mutable fallback output byte buffer.
    /// * `slot_liveness` - Optional `(base_bundle_index, slot_last_uses)` liveness descriptor.
    #[allow(clippy::too_many_lines)]
    pub(super) fn step_typed_bundle_list_with_liveness(
        &mut self,
        bundles: &[TpuInstructionBundle],
        default_elem_type: ElementType,
        typed_regs: &mut [TypedRegisterSlot],
        pool: &mut ExecutionScratchPool,
        last_result: &mut Vec<u8>,
        slot_liveness: Option<(usize, &[usize])>,
    ) {
        let (base_b_idx, slot_last_uses) = match slot_liveness {
            Some((base, lu)) => (base, Some(lu)),
            None => (0_usize, None),
        };
        for (b_idx, bundle) in bundles.iter().enumerate() {
            let global_b_idx = base_b_idx + b_idx;
            if bundle.opcode == crate::compiler::TpuOpCode::While
                && !bundle.attrs.while_state_slots.is_empty()
                && bundle.attrs.sub_computations.len() >= 2
            {
                self.step_while_bundle_typed(
                    bundle,
                    default_elem_type,
                    typed_regs,
                    pool,
                    last_result,
                );
                continue;
            }
            if bundle.opcode == crate::compiler::TpuOpCode::Conditional
                && !bundle.attrs.conditional_result_slots.is_empty()
                && !bundle.attrs.sub_computations.is_empty()
            {
                self.step_conditional_bundle_typed(
                    bundle,
                    default_elem_type,
                    typed_regs,
                    pool,
                    last_result,
                );
                continue;
            }
            let pt_src = bundle.operand_slots.first().copied().unwrap_or(usize::MAX);
            let is_typed_passthrough = bundle.attrs.extra_output_shapes.is_empty()
                && bundle.attrs.fused_dag.is_none()
                && bundle.operand_slots.len() == 1
                && pt_src < typed_regs.len()
                && bundle.output_slot < typed_regs.len()
                && (matches!(
                    bundle.opcode,
                    crate::compiler::TpuOpCode::Reshape
                        | crate::compiler::TpuOpCode::Identity
                        | crate::compiler::TpuOpCode::OutboundDma
                        | crate::compiler::TpuOpCode::WaitDma
                ) || (bundle.opcode == crate::compiler::TpuOpCode::CustomCall
                    && matches!(
                        bundle.attrs.custom_call_target.as_str(),
                        "Sharding"
                            | "SPMDFullToShardShape"
                            | "SPMDShardToFullShape"
                            | "xla.sdy.GlobalToLocalShape"
                            | "xla.sdy.LocalToGlobalShape"
                    )))
                && (matches!(
                    bundle.attrs.custom_call_target.as_str(),
                    "SPMDFullToShardShape"
                        | "SPMDShardToFullShape"
                        | "xla.sdy.GlobalToLocalShape"
                        | "xla.sdy.LocalToGlobalShape"
                ) || bundle
                    .attrs
                    .input_shapes
                    .first()
                    .zip(bundle.attrs.output_shape.as_ref())
                    .is_none_or(|(i_sh, o_sh)| {
                        i_sh.element_type == o_sh.element_type
                            && i_sh.unpadded_byte_size() == o_sh.unpadded_byte_size()
                    }));
            if is_typed_passthrough {
                self.pc = bundle.pc_offset;
                self.cycles_executed = self.cycles_executed.saturating_add(1);
                if pt_src != bundle.output_slot {
                    let can_move =
                        slot_last_uses.and_then(|lu| lu.get(pt_src)).copied() == Some(global_b_idx);
                    let next_slot = if can_move {
                        reg_take(typed_regs, pt_src)
                    } else {
                        reg_ref(typed_regs, pt_src).clone_pooled(pool)
                    };
                    Self::store_typed_slot(typed_regs, bundle.output_slot, next_slot, pool);
                }
                continue;
            }
            if bundle.opcode == crate::compiler::TpuOpCode::SparseCoreEmbeddingUpdateFused
                && let Some(ref sc_attr) = bundle.attrs.sparsecore_embedding_update
                && !sc_attr.has_probe_gather
                && bundle.operand_slots.len() >= 3
                && bundle.operand_slots.iter().all(|&s| s < typed_regs.len())
            {
                let t_slot = val_at(&bundle.operand_slots, 0, 0);
                let i_slot = val_at(&bundle.operand_slots, 1, 0);
                let s_slot = val_at(&bundle.operand_slots, 2, 0);
                let can_mutate_in_place = t_slot != i_slot
                    && t_slot != s_slot
                    && (t_slot == bundle.output_slot
                        || slot_last_uses.and_then(|lu| lu.get(t_slot)).copied()
                            == Some(global_b_idx));
                if can_mutate_in_place {
                    let in_et = bundle
                        .attrs
                        .input_shapes
                        .first()
                        .or(bundle.attrs.output_shape.as_ref())
                        .map_or(default_elem_type, |s| s.element_type);
                    let idx_et = bundle
                        .attrs
                        .input_shapes
                        .get(1)
                        .map_or(ElementType::S32, |s| s.element_type);
                    let ids_ok = SimulatedTpuHal::decode_and_validate_sparsecore_ids(
                        sc_attr,
                        idx_et,
                        reg_ref(typed_regs, i_slot).as_le_bytes_slice(),
                    );
                    if let Ok(validated_ids) = ids_ok {
                        reg_ensure_bytes(typed_regs, t_slot, pool);
                        let step_vec = reg_ref(typed_regs, s_slot).as_le_bytes_slice().to_vec();
                        let mut tbl_bytes = reg_take(typed_regs, t_slot).into_le_bytes_vec(pool);
                        SimulatedTpuHal::apply_validated_sparsecore_update_in_place(
                            sc_attr,
                            in_et,
                            &mut tbl_bytes,
                            &validated_ids,
                            &step_vec,
                            bundle.attrs.reduce_op_kind,
                        );
                        self.pc = bundle.pc_offset;
                        self.cycles_executed = self.cycles_executed.saturating_add(1);
                        Self::store_typed_slot(
                            typed_regs,
                            bundle.output_slot,
                            TypedRegisterSlot::Bytes(tbl_bytes),
                            pool,
                        );
                        if let Some(last_uses) = slot_last_uses {
                            for &op_slot in &[i_slot, s_slot] {
                                if op_slot != bundle.output_slot
                                    && last_uses.get(op_slot) == Some(&global_b_idx)
                                {
                                    typed_regs
                                        .get_mut(op_slot)
                                        .into_iter()
                                        .for_each(|dead_reg| {
                                            let dead = std::mem::take(dead_reg);
                                            pool.recycle_slot(dead);
                                        });
                                }
                            }
                        }
                        continue;
                    }
                }
            }
            if !self.try_step_typed_bundle(bundle, default_elem_type, typed_regs, pool) {
                let mut op_slices: Vec<&[u8]> = Vec::with_capacity(bundle.operand_slots.len());
                for &slot in &bundle.operand_slots {
                    let slice = typed_regs
                        .get(slot)
                        .map_or(&[][..], TypedRegisterSlot::as_le_bytes_slice);
                    op_slices.push(slice);
                }
                if bundle.attrs.extra_output_shapes.is_empty() {
                    let evaluated = if bundle.attrs.sub_computations.is_empty() {
                        let bundle_et = bundle
                            .attrs
                            .output_shape
                            .as_ref()
                            .map_or(default_elem_type, |s| s.element_type);
                        self.pc = bundle.pc_offset;
                        self.cycles_executed = self.cycles_executed.saturating_add(1);
                        SimulatedTpuHal::eval_bundle_with_attrs(bundle, bundle_et, &op_slices)
                    } else {
                        self.step_bundle_with_attrs(bundle, default_elem_type, &op_slices)
                    };
                    if bundle.output_slot < typed_regs.len() {
                        Self::store_typed_slot(
                            typed_regs,
                            bundle.output_slot,
                            TypedRegisterSlot::Bytes(evaluated),
                            pool,
                        );
                    } else {
                        let prev = std::mem::replace(last_result, evaluated);
                        pool.recycle_bytes(prev);
                    }
                } else {
                    let multi_outs = SimulatedTpuHal::eval_multi_output_bundle_with_attrs(
                        bundle,
                        default_elem_type,
                        &op_slices,
                    );
                    for (offset, val) in multi_outs.into_iter().enumerate() {
                        last_result.clone_from(&val);
                        Self::store_typed_slot(
                            typed_regs,
                            bundle.output_slot + offset,
                            TypedRegisterSlot::Bytes(val),
                            pool,
                        );
                    }
                }
            }

            if let Some(last_uses) = slot_last_uses {
                let extra_end = bundle.output_slot + bundle.attrs.extra_output_shapes.len();
                for &op_slot in &bundle.operand_slots {
                    if (op_slot < bundle.output_slot || op_slot > extra_end)
                        && last_uses.get(op_slot) == Some(&global_b_idx)
                        && let Some(dead_reg) = typed_regs.get_mut(op_slot)
                    {
                        let dead = std::mem::take(dead_reg);
                        pool.recycle_slot(dead);
                    }
                }
            }
        }
    }
}
