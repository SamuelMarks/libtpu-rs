//! Typed register execution for fused `ThreeFry` PRNG, casts, `Iota`, `Pad`, `Transpose`, and `Slice`.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

impl TpuCoreVmState {
    /// Evaluates a [`crate::compiler::TpuOpCode::Threefry2x32Fused`] bundle directly into pooled
    /// [`TypedRegisterSlot`] buffers without intermediate byte-buffer allocations.
    ///
    /// # Arguments
    ///
    /// * `bundle` - Fused PRNG [`TpuInstructionBundle`].
    /// * `typed_regs` - Active [`TypedRegisterSlot`] register file.
    /// * `pool` - Thread-local [`ExecutionScratchPool`].
    #[allow(
        clippy::too_many_lines,
        clippy::cast_precision_loss,
        clippy::cast_possible_wrap,
        clippy::cast_possible_truncation
    )]
    pub(super) fn try_step_threefry_fused_typed(
        &mut self,
        bundle: &TpuInstructionBundle,
        typed_regs: &mut [TypedRegisterSlot],
        pool: &mut ExecutionScratchPool,
    ) -> bool {
        use crate::compiler::{PrngKeyInputMode, RngDistributionFusionAttr};
        let fallback_elems = bundle
            .attrs
            .output_shape
            .as_ref()
            .map_or(4, |s| s.element_count().max(1));
        let default_attr = RngDistributionFusionAttr::RawBits {
            key_mode: if bundle.operand_slots.len() >= 2 {
                PrngKeyInputMode::SplitKeyWords
            } else {
                PrngKeyInputMode::ScalarSeed
            },
            half_lanes: fallback_elems.div_ceil(2),
            output_elems: fallback_elems,
            iota_counters: true,
        };
        let attr = bundle.attrs.prng_fusion.as_ref().unwrap_or(&default_attr);
        let part_xor = bundle.attrs.prng_stream_mode.is_partitionable_xor();
        let result_slot = match attr {
            RngDistributionFusionAttr::RawBits {
                key_mode,
                half_lanes,
                output_elems,
                iota_counters: true,
            } => {
                let key = Self::decode_prng_key_typed(*key_mode, &bundle.operand_slots, typed_regs);
                let cap = (*output_elems).max(half_lanes.saturating_mul(2));
                let mut words = pool.take_u32(cap);
                words.resize(cap, 0_u32);
                SimulatedTpuHal::eval_threefry2x32_stream_u32(
                    key,
                    *half_lanes,
                    *output_elems,
                    part_xor,
                    &mut words,
                );
                words.truncate(*output_elems);
                TypedRegisterSlot::U32(words)
            }
            RngDistributionFusionAttr::KeySplit {
                key_mode,
                num_keys,
                convert_to_f32,
            } => {
                let key = Self::decode_prng_key_typed(*key_mode, &bundle.operand_slots, typed_regs);
                let total = num_keys.saturating_mul(2);
                let mut words = pool.take_u32(total);
                words.resize(total, 0_u32);
                SimulatedTpuHal::eval_threefry2x32_key_split_u32(
                    key, *num_keys, part_xor, &mut words,
                );
                if *convert_to_f32 {
                    let mut floats = pool.take_f32(total);
                    floats.extend(words.iter().map(|&w| w as f32));
                    pool.recycle_u32(words);
                    TypedRegisterSlot::F32(floats)
                } else {
                    TypedRegisterSlot::U32(words)
                }
            }
            RngDistributionFusionAttr::UniformF32 {
                key_mode,
                half_lanes,
                output_elems,
                iota_counters: true,
                mantissa_shift,
                const_minval_bits,
                const_maxval_bits,
            } => {
                let key = Self::decode_prng_key_typed(*key_mode, &bundle.operand_slots, typed_regs);
                let idx = key_mode.key_operand_count();
                let minval = const_minval_bits.map_or_else(
                    || {
                        bundle
                            .operand_slots
                            .get(idx)
                            .and_then(|&s| typed_regs.get(s))
                            .map_or(0.0_f32, |r| {
                                f32::from_bits(Self::read_typed_reg_u32_word(r, 0))
                            })
                    },
                    f32::from_bits,
                );
                let maxval = const_maxval_bits.map_or_else(
                    || {
                        bundle
                            .operand_slots
                            .get(idx + 1)
                            .and_then(|&s| typed_regs.get(s))
                            .map_or(1.0_f32, |r| {
                                f32::from_bits(Self::read_typed_reg_u32_word(r, 0))
                            })
                    },
                    f32::from_bits,
                );
                let mut out = pool.take_f32(*output_elems);
                out.resize(*output_elems, 0.0_f32);
                SimulatedTpuHal::eval_threefry2x32_uniform_f32_mode(
                    key,
                    *half_lanes,
                    *output_elems,
                    *mantissa_shift,
                    minval,
                    maxval,
                    part_xor,
                    &mut out,
                );
                TypedRegisterSlot::F32(out)
            }
            RngDistributionFusionAttr::NormalF32 {
                key_mode,
                half_lanes,
                output_elems,
                iota_counters: true,
            } => {
                let key = Self::decode_prng_key_typed(*key_mode, &bundle.operand_slots, typed_regs);
                let mut out = pool.take_f32(*output_elems);
                out.resize(*output_elems, 0.0_f32);
                SimulatedTpuHal::eval_threefry2x32_normal_f32_mode(
                    key,
                    *half_lanes,
                    *output_elems,
                    part_xor,
                    &mut out,
                );
                TypedRegisterSlot::F32(out)
            }
            RngDistributionFusionAttr::RandIntI32 {
                key_mode,
                half_lanes,
                output_elems,
                const_minval,
                const_maxval,
            } => {
                let key = Self::decode_prng_key_typed(*key_mode, &bundle.operand_slots, typed_regs);
                let idx = key_mode.key_operand_count();
                let minval = const_minval.unwrap_or_else(|| {
                    bundle
                        .operand_slots
                        .get(idx)
                        .and_then(|&s| typed_regs.get(s))
                        .map_or(0_i32, |r| Self::read_typed_reg_u32_word(r, 0) as i32)
                });
                let maxval = const_maxval.unwrap_or_else(|| {
                    bundle
                        .operand_slots
                        .get(idx + 1)
                        .and_then(|&s| typed_regs.get(s))
                        .map_or(1_i32, |r| Self::read_typed_reg_u32_word(r, 0) as i32)
                });
                let mut out = pool.take_i32(*output_elems);
                out.resize(*output_elems, 0_i32);
                SimulatedTpuHal::eval_threefry2x32_randint_i32_mode(
                    key,
                    *half_lanes,
                    *output_elems,
                    minval,
                    maxval,
                    part_xor,
                    &mut out,
                );
                TypedRegisterSlot::I32(out)
            }
            RngDistributionFusionAttr::Philox4x32 {
                key_mode,
                output_elems,
            } => {
                let key = Self::decode_prng_key_typed(*key_mode, &bundle.operand_slots, typed_regs);
                let blocks = output_elems.div_ceil(4);
                let mut words = pool.take_u32(blocks.saturating_mul(4));
                for blk in 0..blocks {
                    let quad = SimulatedTpuHal::philox4x32_10(key, [blk as u32, 0, 0, 0]);
                    words.extend_from_slice(&quad);
                }
                words.truncate(*output_elems);
                TypedRegisterSlot::U32(words)
            }
            _ => return false,
        };
        self.pc = bundle.pc_offset;
        self.cycles_executed = self.cycles_executed.saturating_add(1);
        Self::store_typed_slot(typed_regs, bundle.output_slot, result_slot, pool);
        true
    }

    /// Evaluates 1D `Iota`, 32-bit `BitcastConvert`, `Convert`, scalar `BroadcastInDim`, 1D `Slice`,
    /// and rank-1 `Concatenate` directly over [`TypedRegisterSlot`] lanes.
    ///
    /// # Arguments
    ///
    /// * `bundle` - Lowered [`TpuInstructionBundle`] to evaluate.
    /// * `in_et` - Resolved primary input [`ElementType`].
    /// * `out_et` - Resolved output [`ElementType`].
    /// * `typed_regs` - Active [`TypedRegisterSlot`] register slice.
    /// * `pool` - Thread-local [`ExecutionScratchPool`].
    #[allow(
        clippy::too_many_lines,
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    pub(super) fn try_step_typed_convert_or_shape(
        &mut self,
        bundle: &TpuInstructionBundle,
        in_et: ElementType,
        out_et: ElementType,
        typed_regs: &mut [TypedRegisterSlot],
        pool: &mut ExecutionScratchPool,
    ) -> bool {
        use crate::compiler::TpuOpCode;
        if bundle.opcode == TpuOpCode::Iota
            && let Some(out_sh) = &bundle.attrs.output_shape
            && out_sh.dims.len() == 1
        {
            let n = out_sh.element_count();
            let slot = match out_et {
                ElementType::U32 => {
                    let v = if n >= 262_144 {
                        let mut v = pool.take_zeroed_u32(n);
                        let base_addr = v.as_mut_ptr() as usize;
                        let total = v.len();
                        active_gemm_worker_pool().execute_parallel_items(
                            n,
                            65_536,
                            |start, cnt| {
                                // SAFETY: Disjoint `[start .. start + len)` slice of `v`.
                                let sub = unsafe {
                                    let ptr = (base_addr as *mut u32).add(start);
                                    let len = cnt.min(total.saturating_sub(start));
                                    std::slice::from_raw_parts_mut(ptr, len)
                                };
                                for (off, slot_mut) in sub.iter_mut().enumerate() {
                                    *slot_mut = (start + off) as u32;
                                }
                            },
                        );
                        v
                    } else {
                        let mut v = pool.take_u32(n);
                        v.extend((0..n).map(|i| i as u32));
                        v
                    };
                    TypedRegisterSlot::U32(v)
                }
                ElementType::S32 => {
                    let v = if n >= 262_144 {
                        let mut v = pool.take_zeroed_i32(n);
                        let base_addr = v.as_mut_ptr() as usize;
                        let total = v.len();
                        active_gemm_worker_pool().execute_parallel_items(
                            n,
                            65_536,
                            |start, cnt| {
                                // SAFETY: Disjoint `[start .. start + len)` slice of `v`.
                                let sub = unsafe {
                                    let ptr = (base_addr as *mut i32).add(start);
                                    let len = cnt.min(total.saturating_sub(start));
                                    std::slice::from_raw_parts_mut(ptr, len)
                                };
                                for (off, slot_mut) in sub.iter_mut().enumerate() {
                                    *slot_mut = (start + off) as i32;
                                }
                            },
                        );
                        v
                    } else {
                        let mut v = pool.take_i32(n);
                        v.extend((0..n).map(|i| i as i32));
                        v
                    };
                    TypedRegisterSlot::I32(v)
                }
                ElementType::F32 => {
                    let v = if n >= 262_144 {
                        let mut v = pool.take_zeroed_f32(n);
                        let base_addr = v.as_mut_ptr() as usize;
                        let total = v.len();
                        active_gemm_worker_pool().execute_parallel_items(
                            n,
                            65_536,
                            |start, cnt| {
                                // SAFETY: Disjoint `[start .. start + cnt)` slice of `v`.
                                let sub = unsafe {
                                    let ptr = (base_addr as *mut f32).add(start);
                                    let len = cnt.min(total.saturating_sub(start));
                                    std::slice::from_raw_parts_mut(ptr, len)
                                };
                                for (off, slot_mut) in sub.iter_mut().enumerate() {
                                    *slot_mut = (start + off) as f32;
                                }
                            },
                        );
                        v
                    } else {
                        let mut v = pool.take_f32(n);
                        v.extend((0..n).map(|i| i as f32));
                        v
                    };
                    TypedRegisterSlot::F32(v)
                }
                _ => return false,
            };
            self.pc = bundle.pc_offset;
            self.cycles_executed = self.cycles_executed.saturating_add(1);
            Self::store_typed_slot(typed_regs, bundle.output_slot, slot, pool);
            return true;
        }

        if bundle.opcode == TpuOpCode::Concatenate
            && bundle.attrs.concat_dim == 0
            && !bundle.operand_slots.is_empty()
            && bundle
                .attrs
                .output_shape
                .as_ref()
                .is_some_and(|s| s.dims.len() == 1)
            && bundle.operand_slots.iter().all(|&s| s < typed_regs.len())
        {
            match out_et {
                ElementType::U32 => {
                    for &s in &bundle.operand_slots {
                        if !reg_promote_u32(typed_regs, s, pool) {
                            return false;
                        }
                    }
                    let mut out = pool.take_u32(
                        bundle
                            .attrs
                            .output_shape
                            .as_ref()
                            .map_or(0, crate::types::Shape::element_count),
                    );
                    for &s in &bundle.operand_slots {
                        out.extend_from_slice(reg_ref(typed_regs, s).as_u32_slice());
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
                ElementType::S32 => {
                    for &s in &bundle.operand_slots {
                        if !reg_promote_i32(typed_regs, s, pool) {
                            return false;
                        }
                    }
                    let mut out = pool.take_i32(
                        bundle
                            .attrs
                            .output_shape
                            .as_ref()
                            .map_or(0, crate::types::Shape::element_count),
                    );
                    for &s in &bundle.operand_slots {
                        out.extend_from_slice(reg_ref(typed_regs, s).as_i32_slice());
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
                ElementType::F32 => {
                    for &s in &bundle.operand_slots {
                        if !reg_promote_f32(typed_regs, s, pool) {
                            return false;
                        }
                    }
                    let mut out = pool.take_f32(
                        bundle
                            .attrs
                            .output_shape
                            .as_ref()
                            .map_or(0, crate::types::Shape::element_count),
                    );
                    for &s in &bundle.operand_slots {
                        out.extend_from_slice(reg_ref(typed_regs, s).as_f32_slice());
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
                _ => return false,
            }
        }

        if bundle.opcode == TpuOpCode::Concatenate
            && out_et == ElementType::F32
            && !bundle.operand_slots.is_empty()
            && let Some(out_sh) = &bundle.attrs.output_shape
            && out_sh.dims.len() == 2
            && bundle.attrs.input_shapes.len() == bundle.operand_slots.len()
            && bundle.operand_slots.iter().all(|&s| s < typed_regs.len())
        {
            for &s in &bundle.operand_slots {
                if !reg_promote_f32(typed_regs, s, pool) {
                    return false;
                }
            }
            let total_elems = out_sh.element_count();
            let mut out = pool.take_f32(total_elems);
            if bundle.attrs.concat_dim == 0 {
                for &s in &bundle.operand_slots {
                    out.extend_from_slice(reg_ref(typed_regs, s).as_f32_slice());
                }
            } else if bundle.attrs.concat_dim == 1 {
                let rows = usize::try_from(out_sh.dims.first().copied().unwrap_or(0)).unwrap_or(0);
                for r in 0..rows {
                    for (op_i, &s) in bundle.operand_slots.iter().enumerate() {
                        let cols_i = bundle
                            .attrs
                            .input_shapes
                            .get(op_i)
                            .and_then(|sh| sh.dims.get(1).copied())
                            .and_then(|d| usize::try_from(d).ok())
                            .unwrap_or(0);
                        if let Some(row_sl) = reg_ref(typed_regs, s)
                            .as_f32_slice()
                            .get(r * cols_i..(r + 1) * cols_i)
                        {
                            out.extend_from_slice(row_sl);
                        }
                    }
                }
            } else {
                pool.recycle_f32(out);
                return false;
            }
            if out.len() != total_elems {
                pool.recycle_f32(out);
                return false;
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

        if bundle.opcode == TpuOpCode::Pad
            && in_et == ElementType::F32
            && out_et == ElementType::F32
            && bundle.operand_slots.len() == 2
            && let (Some(in_sh), Some(out_sh)) = (
                bundle.attrs.input_shapes.first(),
                bundle.attrs.output_shape.as_ref(),
            )
            && in_sh.dims.len() == 2
            && out_sh.dims.len() == 2
            && bundle.attrs.pad_interior.iter().all(|&p| p == 0)
        {
            let s_in = val_at(&bundle.operand_slots, 0, 0);
            let s_pv = val_at(&bundle.operand_slots, 1, 0);
            if s_in < typed_regs.len()
                && s_pv < typed_regs.len()
                && reg_promote_f32(typed_regs, s_in, pool)
                && reg_promote_f32(typed_regs, s_pv, pool)
            {
                let src = reg_ref(typed_regs, s_in).as_f32_slice();
                let pv = reg_ref(typed_regs, s_pv).as_f32_slice();
                let in_r = usize::try_from(val_at(&in_sh.dims, 0, 0)).unwrap_or(0);
                let in_c = usize::try_from(val_at(&in_sh.dims, 1, 0)).unwrap_or(0);
                let out_r = usize::try_from(val_at(&out_sh.dims, 0, 0)).unwrap_or(0);
                let out_c = usize::try_from(val_at(&out_sh.dims, 1, 0)).unwrap_or(0);
                let low_r = bundle.attrs.pad_edge_low.first().copied().unwrap_or(0);
                let low_c = bundle.attrs.pad_edge_low.get(1).copied().unwrap_or(0);
                let fill = pv.first().copied().unwrap_or(0.0_f32);
                let mut out = pool.take_f32(out_r * out_c);
                out.resize(out_r * out_c, fill);
                for r in 0..in_r {
                    let dr = r + low_r;
                    if dr < out_r
                        && let (Some(src_row), Some(dst_row)) = (
                            src.get(r * in_c..(r + 1) * in_c),
                            out.get_mut(dr * out_c + low_c..dr * out_c + low_c + in_c),
                        )
                    {
                        dst_row.copy_from_slice(src_row);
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
        }

        if bundle.operand_slots.len() != 1 {
            return false;
        }
        let s0 = val_at(&bundle.operand_slots, 0, 0);
        if s0 >= typed_regs.len() {
            return false;
        }

        if bundle.opcode == TpuOpCode::BitcastConvert
            && matches!(
                in_et,
                ElementType::F32 | ElementType::U32 | ElementType::S32
            )
            && matches!(
                out_et,
                ElementType::F32 | ElementType::U32 | ElementType::S32
            )
        {
            let mut cloned = reg_ref(typed_regs, s0).clone_pooled(pool);
            let ok = match out_et {
                ElementType::F32 => cloned.promote_to_f32_in_place(pool),
                ElementType::U32 => cloned.promote_to_u32_in_place(pool),
                _ => cloned.promote_to_i32_in_place(pool),
            };
            if !ok {
                pool.recycle_slot(cloned);
                return false;
            }
            self.pc = bundle.pc_offset;
            self.cycles_executed = self.cycles_executed.saturating_add(1);
            Self::store_typed_slot(typed_regs, bundle.output_slot, cloned, pool);
            return true;
        }

        if bundle.opcode == TpuOpCode::Convert {
            let converted = match (in_et, out_et) {
                (ElementType::U32, ElementType::F32) if reg_promote_u32(typed_regs, s0, pool) => {
                    let src = reg_ref(typed_regs, s0).as_u32_slice();
                    let out = if src.len() >= 262_144 {
                        let mut out = pool.take_zeroed_f32(src.len());
                        let dst_base = out.as_mut_ptr() as usize;
                        let total = out.len();
                        active_gemm_worker_pool().execute_parallel_items(
                            src.len(),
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
                                let s_sub = src.get(start..start + len).unwrap_or(&[]);
                                for (d, &x) in dst_sub.iter_mut().zip(s_sub) {
                                    *d = x as f32;
                                }
                            },
                        );
                        out
                    } else {
                        let mut out = pool.take_f32(src.len());
                        out.extend(src.iter().map(|&x| x as f32));
                        out
                    };
                    TypedRegisterSlot::F32(out)
                }
                (ElementType::S32, ElementType::F32) if reg_promote_i32(typed_regs, s0, pool) => {
                    let src = reg_ref(typed_regs, s0).as_i32_slice();
                    let out = if src.len() >= 262_144 {
                        let mut out = pool.take_zeroed_f32(src.len());
                        let dst_base = out.as_mut_ptr() as usize;
                        let total = out.len();
                        active_gemm_worker_pool().execute_parallel_items(
                            src.len(),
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
                                let s_sub = src.get(start..start + len).unwrap_or(&[]);
                                for (d, &x) in dst_sub.iter_mut().zip(s_sub) {
                                    *d = x as f32;
                                }
                            },
                        );
                        out
                    } else {
                        let mut out = pool.take_f32(src.len());
                        out.extend(src.iter().map(|&x| x as f32));
                        out
                    };
                    TypedRegisterSlot::F32(out)
                }
                (ElementType::F32, ElementType::S32) if reg_promote_f32(typed_regs, s0, pool) => {
                    let src = reg_ref(typed_regs, s0).as_f32_slice();
                    let mut out = pool.take_i32(src.len());
                    out.extend(src.iter().map(|&x| x as i32));
                    TypedRegisterSlot::I32(out)
                }
                (ElementType::F32, ElementType::U32) if reg_promote_f32(typed_regs, s0, pool) => {
                    let src = reg_ref(typed_regs, s0).as_f32_slice();
                    let mut out = pool.take_u32(src.len());
                    out.extend(src.iter().map(|&x| x as u32));
                    TypedRegisterSlot::U32(out)
                }
                (ElementType::U32, ElementType::S32) | (ElementType::S32, ElementType::U32) => {
                    let mut cloned = reg_ref(typed_regs, s0).clone_pooled(pool);
                    let ok = if out_et == ElementType::S32 {
                        cloned.promote_to_i32_in_place(pool)
                    } else {
                        cloned.promote_to_u32_in_place(pool)
                    };
                    if !ok {
                        pool.recycle_slot(cloned);
                        return false;
                    }
                    cloned
                }
                (ElementType::Pred, ElementType::F32 | ElementType::S32 | ElementType::U32) => {
                    reg_ensure_bytes(typed_regs, s0, pool);
                    let b = reg_ref(typed_regs, s0).as_bytes_slice();
                    match out_et {
                        ElementType::F32 => {
                            let mut out = pool.take_f32(b.len());
                            out.extend(b.iter().map(|&v| if v != 0 { 1.0_f32 } else { 0.0_f32 }));
                            TypedRegisterSlot::F32(out)
                        }
                        ElementType::S32 => {
                            let mut out = pool.take_i32(b.len());
                            out.extend(b.iter().map(|&v| i32::from(v != 0)));
                            TypedRegisterSlot::I32(out)
                        }
                        _ => {
                            let mut out = pool.take_u32(b.len());
                            out.extend(b.iter().map(|&v| u32::from(v != 0)));
                            TypedRegisterSlot::U32(out)
                        }
                    }
                }
                (
                    ElementType::Bf16 | ElementType::F8E4M3Fn | ElementType::F8E5M2,
                    ElementType::F32,
                ) => {
                    reg_ensure_bytes(typed_regs, s0, pool);
                    let raw = reg_ref(typed_regs, s0).as_bytes_slice();
                    let out = emulator::unpack_bytes_to_f32(in_et, raw);
                    TypedRegisterSlot::F32(out)
                }
                (
                    ElementType::F32
                    | ElementType::Bf16
                    | ElementType::F8E4M3Fn
                    | ElementType::F8E5M2,
                    ElementType::Bf16 | ElementType::F8E4M3Fn,
                ) => {
                    let fast_opt = if in_et == ElementType::F32
                        && out_et == ElementType::Bf16
                        && matches!(reg_ref(typed_regs, s0), TypedRegisterSlot::F32(_))
                    {
                        let src_f32 = reg_ref(typed_regs, s0).as_f32_slice();
                        let out_len = src_f32.len().saturating_mul(2);
                        let mut out_b = pool.take_bytes(out_len);
                        out_b.resize(out_len, 0_u8);
                        emulator::quantize_f32_slice_to_bf16_bytes_with_isa(
                            src_f32,
                            &mut out_b,
                            SimdIsaLevel::detect_host(),
                        );
                        Some(out_b)
                    } else {
                        reg_ensure_bytes(typed_regs, s0, pool);
                        let raw = reg_ref(typed_regs, s0).as_bytes_slice();
                        emulator::try_convert_fast_float_bytes(in_et, out_et, raw)
                    };
                    let Some(fast_bytes) = fast_opt else {
                        return false;
                    };
                    TypedRegisterSlot::Bytes(fast_bytes)
                }
                _ => return false,
            };
            self.pc = bundle.pc_offset;
            self.cycles_executed = self.cycles_executed.saturating_add(1);
            Self::store_typed_slot(typed_regs, bundle.output_slot, converted, pool);
            return true;
        }

        if bundle.opcode == TpuOpCode::Transpose
            && in_et == out_et
            && let Some(in_sh) = bundle.attrs.input_shapes.first()
            && in_sh.dims.len() == 2
            && bundle.attrs.permutation == [1, 0]
        {
            let rows = usize::try_from(val_at(&in_sh.dims, 0, 0)).unwrap_or(0);
            let cols = usize::try_from(val_at(&in_sh.dims, 1, 0)).unwrap_or(0);
            if in_et == ElementType::F32 && reg_promote_f32(typed_regs, s0, pool) {
                let src = reg_ref(typed_regs, s0).as_f32_slice();
                if rows.saturating_mul(cols) == src.len() {
                    let mut out = pool.take_zeroed_f32(src.len());
                    emulator::transpose_2d_f32_into(src, rows, cols, &mut out);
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
            } else if matches!(in_et.byte_size(), 1 | 2 | 4 | 8) {
                let eb = in_et.byte_size();
                reg_ensure_bytes(typed_regs, s0, pool);
                let raw = reg_ref(typed_regs, s0).as_bytes_slice();
                if rows.saturating_mul(cols).saturating_mul(eb) == raw.len() {
                    let transposed = emulator::transpose_2d_fixed_elem_bytes(raw, rows, cols, eb)
                        .unwrap_or_default();
                    self.pc = bundle.pc_offset;
                    self.cycles_executed = self.cycles_executed.saturating_add(1);
                    Self::store_typed_slot(
                        typed_regs,
                        bundle.output_slot,
                        TypedRegisterSlot::Bytes(transposed),
                        pool,
                    );
                    return true;
                }
            }
        }

        if bundle.opcode == TpuOpCode::BroadcastInDim
            && in_et == out_et
            && let (Some(in_sh), Some(out_sh)) = (
                bundle.attrs.input_shapes.first(),
                bundle.attrs.output_shape.as_ref(),
            )
        {
            let count = out_sh.element_count();
            if in_sh.element_count() == 1 {
                let broadcasted = match out_et {
                    ElementType::F32 if reg_promote_f32(typed_regs, s0, pool) => {
                        let val = reg_ref(typed_regs, s0)
                            .as_f32_slice()
                            .first()
                            .copied()
                            .unwrap_or(0.0_f32);
                        let mut out = pool.take_zeroed_f32(count);
                        if count >= 262_144 {
                            if val != 0.0_f32 || val.to_bits() != 0 {
                                let dst_base = out.as_mut_ptr() as usize;
                                let total = out.len();
                                active_gemm_worker_pool().execute_parallel_items(
                                    count,
                                    65_536,
                                    |start, cnt| {
                                        // SAFETY: Disjoint `[start .. start + len)` slice of `out`.
                                        let sub = unsafe {
                                            let len = cnt.min(total.saturating_sub(start));
                                            std::slice::from_raw_parts_mut(
                                                (dst_base as *mut f32).add(start),
                                                len,
                                            )
                                        };
                                        sub.fill(val);
                                    },
                                );
                            }
                        } else if val != 0.0_f32 || val.to_bits() != 0 {
                            out.fill(val);
                        }
                        TypedRegisterSlot::F32(out)
                    }
                    ElementType::U32 if reg_promote_u32(typed_regs, s0, pool) => {
                        let val = reg_ref(typed_regs, s0)
                            .as_u32_slice()
                            .first()
                            .copied()
                            .unwrap_or(0_u32);
                        let mut out = pool.take_zeroed_u32(count);
                        if val != 0 {
                            out.fill(val);
                        }
                        TypedRegisterSlot::U32(out)
                    }
                    ElementType::S32 if reg_promote_i32(typed_regs, s0, pool) => {
                        let val = reg_ref(typed_regs, s0)
                            .as_i32_slice()
                            .first()
                            .copied()
                            .unwrap_or(0_i32);
                        let mut out = pool.take_zeroed_i32(count);
                        if val != 0 {
                            out.fill(val);
                        }
                        TypedRegisterSlot::I32(out)
                    }
                    ElementType::Pred => {
                        reg_ensure_bytes(typed_regs, s0, pool);
                        let val = u8::from(
                            reg_ref(typed_regs, s0)
                                .as_bytes_slice()
                                .first()
                                .copied()
                                .unwrap_or(0)
                                != 0,
                        );
                        let mut out = pool.take_zeroed_bytes(count);
                        if val != 0 {
                            out.fill(val);
                        }
                        TypedRegisterSlot::Bytes(out)
                    }
                    _ => return false,
                };
                self.pc = bundle.pc_offset;
                self.cycles_executed = self.cycles_executed.saturating_add(1);
                Self::store_typed_slot(typed_regs, bundle.output_slot, broadcasted, pool);
                return true;
            }
            if out_et == ElementType::F32
                && out_sh.dims.len() == 2
                && reg_promote_f32(typed_regs, s0, pool)
            {
                let src = reg_ref(typed_regs, s0).as_f32_slice();
                let rows = usize::try_from(val_at(&out_sh.dims, 0, 0)).unwrap_or(0);
                let cols = usize::try_from(val_at(&out_sh.dims, 1, 0)).unwrap_or(0);
                let is_row = (in_sh.dims.len() == 1
                    && bundle.attrs.broadcast_dims == [0]
                    && src.len() == rows)
                    || (in_sh.dims.len() == 2
                        && bundle.attrs.broadcast_dims == [0, 1]
                        && val_at(&in_sh.dims, 0, 0) == val_at(&out_sh.dims, 0, 0)
                        && val_at(&in_sh.dims, 1, 0) == 1
                        && src.len() == rows);
                let is_col = (in_sh.dims.len() == 1
                    && bundle.attrs.broadcast_dims == [1]
                    && src.len() == cols)
                    || (in_sh.dims.len() == 2
                        && bundle.attrs.broadcast_dims == [0, 1]
                        && val_at(&in_sh.dims, 0, 0) == 1
                        && val_at(&in_sh.dims, 1, 0) == val_at(&out_sh.dims, 1, 0)
                        && src.len() == cols);
                if is_row {
                    let mut out = pool.take_f32(rows * cols);
                    for &v in src {
                        for _ in 0..cols {
                            out.push(v);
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
                if is_col {
                    let mut out = pool.take_f32(rows * cols);
                    for _ in 0..rows {
                        out.extend_from_slice(src);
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
            }
        }

        if bundle.opcode == TpuOpCode::Slice
            && in_et == out_et
            && matches!(in_et, ElementType::F32 | ElementType::Bf16)
            && bundle.attrs.slice_starts.len() == 2
            && bundle.attrs.slice_limits.len() == 2
            && bundle.attrs.slice_strides.iter().all(|&st| st <= 1)
            && let Some(in_sh) = bundle.attrs.input_shapes.first()
            && in_sh.dims.len() == 2
        {
            let in_r = usize::try_from(val_at(&in_sh.dims, 0, 0)).unwrap_or(0);
            let in_c = usize::try_from(val_at(&in_sh.dims, 1, 0)).unwrap_or(0);
            let r0 = val_at(&bundle.attrs.slice_starts, 0, 0).min(in_r);
            let r1 = val_at(&bundle.attrs.slice_limits, 0, 0).min(in_r).max(r0);
            let c0 = val_at(&bundle.attrs.slice_starts, 1, 0).min(in_c);
            let c1 = val_at(&bundle.attrs.slice_limits, 1, 0).min(in_c).max(c0);
            let sliced_slot = if in_et == ElementType::Bf16 {
                let src = reg_ref(typed_regs, s0).as_le_bytes_slice();
                let row_bytes = in_c * 2;
                let mut out = pool.take_bytes((r1 - r0) * (c1 - c0) * 2);
                for r in r0..r1 {
                    if let Some(sl) = src.get(r * row_bytes + c0 * 2..r * row_bytes + c1 * 2) {
                        out.extend_from_slice(sl);
                    }
                }
                TypedRegisterSlot::Bytes(out)
            } else if reg_promote_f32(typed_regs, s0, pool) {
                let src = reg_ref(typed_regs, s0).as_f32_slice();
                let mut out = pool.take_f32((r1 - r0) * (c1 - c0));
                for r in r0..r1 {
                    if let Some(sl) = src.get(r * in_c + c0..r * in_c + c1) {
                        out.extend_from_slice(sl);
                    }
                }
                TypedRegisterSlot::F32(out)
            } else {
                return false;
            };
            self.pc = bundle.pc_offset;
            self.cycles_executed = self.cycles_executed.saturating_add(1);
            Self::store_typed_slot(typed_regs, bundle.output_slot, sliced_slot, pool);
            return true;
        }

        if bundle.opcode == TpuOpCode::Slice
            && in_et == out_et
            && bundle.attrs.slice_starts.len() == 1
            && bundle.attrs.slice_limits.len() == 1
            && bundle.attrs.slice_strides.first().copied().unwrap_or(1) == 1
            && bundle
                .attrs
                .input_shapes
                .first()
                .is_none_or(|s| s.dims.len() == 1)
        {
            let start = val_at(&bundle.attrs.slice_starts, 0, 0);
            let limit = val_at(&bundle.attrs.slice_limits, 0, 0);
            let sliced = match out_et {
                ElementType::U32 if reg_promote_u32(typed_regs, s0, pool) => {
                    let src = reg_ref(typed_regs, s0).as_u32_slice();
                    let st = start.min(src.len());
                    let lim = limit.min(src.len()).max(st);
                    let mut out = pool.take_u32(lim - st);
                    out.extend_from_slice(src.get(st..lim).unwrap_or(&[]));
                    TypedRegisterSlot::U32(out)
                }
                ElementType::S32 if reg_promote_i32(typed_regs, s0, pool) => {
                    let src = reg_ref(typed_regs, s0).as_i32_slice();
                    let st = start.min(src.len());
                    let lim = limit.min(src.len()).max(st);
                    let mut out = pool.take_i32(lim - st);
                    out.extend_from_slice(src.get(st..lim).unwrap_or(&[]));
                    TypedRegisterSlot::I32(out)
                }
                ElementType::F32 if reg_promote_f32(typed_regs, s0, pool) => {
                    let src = reg_ref(typed_regs, s0).as_f32_slice();
                    let st = start.min(src.len());
                    let lim = limit.min(src.len()).max(st);
                    let mut out = pool.take_f32(lim - st);
                    out.extend_from_slice(src.get(st..lim).unwrap_or(&[]));
                    TypedRegisterSlot::F32(out)
                }
                _ => return false,
            };
            self.pc = bundle.pc_offset;
            self.cycles_executed = self.cycles_executed.saturating_add(1);
            Self::store_typed_slot(typed_regs, bundle.output_slot, sliced, pool);
            return true;
        }
        false
    }
}
