//! Typed register execution for `DotGeneral` contractions and ternary `Select` / `Clamp` bundles.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

impl TpuCoreVmState {
    /// Evaluates [`crate::compiler::TpuOpCode::DotGeneralF32`] for all rank-2 (`[1]x[0]`, `[0]x[0]`, `[1]x[1]`,
    ///
    /// `[0]x[1]`) and rank-3 `[0]`-batched `F32` and `BF16` contractions via packed SIMD GEMM, including fused [`crate::types::FusionKind::OutputDotEpilogue`] chains when attached.
    ///
    /// # Arguments
    ///
    /// * `bundle` - `DotGeneralF32` [`TpuInstructionBundle`].
    /// * `in_et` - Primary input [`ElementType`].
    /// * `out_et` - Output [`ElementType`].
    /// * `typed_regs` - Active [`TypedRegisterSlot`] register file.
    /// * `pool` - Thread-local [`ExecutionScratchPool`].
    #[allow(clippy::too_many_lines)]
    pub(super) fn try_step_dot_general_typed(
        &mut self,
        bundle: &TpuInstructionBundle,
        in_et: ElementType,
        out_et: ElementType,
        typed_regs: &mut [TypedRegisterSlot],
        pool: &mut ExecutionScratchPool,
    ) -> bool {
        if !matches!(
            bundle.attrs.precision_mode,
            crate::types::PrecisionMode::DefaultBf16 | crate::types::PrecisionMode::HighestF32
        ) || bundle.operand_slots.len() < 2
            || bundle.attrs.input_shapes.len() < 2
            || bundle.attrs.ironwood_mx_dot.is_some()
            || bundle.attrs.dot_fp8_quantize.any()
            || bundle.operand_slots.iter().any(|&s| s >= typed_regs.len())
        {
            return false;
        }
        if bundle.operand_slots.len() > 2 && bundle.attrs.fused_dag.is_none() {
            return false;
        }
        let s_lhs = val_at(&bundle.operand_slots, 0, 0);
        let s_rhs = val_at(&bundle.operand_slots, 1, 0);
        let lhs_sh = shape_at(&bundle.attrs.input_shapes, 0);
        let rhs_sh = shape_at(&bundle.attrs.input_shapes, 1);
        let lhs_et = lhs_sh.element_type;
        let rhs_et = rhs_sh.element_type;
        let _ = in_et;
        let host_isa = SimdIsaLevel::detect_host();
        let pair_types = emulator::tiled_gemm::Bf16PairGemmTypes {
            lhs_elem_type: lhs_et,
            rhs_elem_type: rhs_et,
            lhs_cast_fold: bundle.attrs.lhs_cast_fold,
            rhs_cast_fold: bundle.attrs.rhs_cast_fold,
        };
        let can_fused_pair = host_isa.uses_fused_bf16_pair_gemm()
            & pair_types.supports_fused_bf16_pair_gemm(bundle.attrs.precision_mode);
        let is_bf16_homog = (lhs_et, rhs_et) == (ElementType::Bf16, ElementType::Bf16);
        let is_direct_bf16_out = out_et == ElementType::Bf16
            && bundle.attrs.fused_dag.is_none()
            && (can_fused_pair | is_bf16_homog);
        if out_et != ElementType::F32 && !is_direct_bf16_out {
            return false;
        }
        let homogeneous_supported = lhs_et == rhs_et
            && matches!(
                lhs_et,
                ElementType::F32 | ElementType::Bf16 | ElementType::F8E4M3Fn | ElementType::F8E5M2
            );
        if !homogeneous_supported && !can_fused_pair {
            return false;
        }

        let l_batch = &bundle.attrs.dot_lhs_batch_dims;
        let r_batch = &bundle.attrs.dot_rhs_batch_dims;
        let l_cont = &bundle.attrs.dot_lhs_contracting_dims;
        let r_cont = &bundle.attrs.dot_rhs_contracting_dims;
        let leading_batch_prefix = r_batch.len() == l_batch.len()
            && l_batch
                .iter()
                .enumerate()
                .all(|(i, &ax)| ax == i && r_batch.get(i) == Some(&i));
        if !leading_batch_prefix || l_cont.len() != 1 || r_cont.len() != 1 {
            return false;
        }
        let lc = val_at(l_cont, 0, usize::MAX);
        let rc = val_at(r_cont, 0, usize::MAX);
        if lc >= lhs_sh.dims.len()
            || rc >= rhs_sh.dims.len()
            || l_batch.contains(&lc)
            || r_batch.contains(&rc)
        {
            return false;
        }
        let l_free: smallvec::SmallVec<[usize; 4]> = (0..lhs_sh.dims.len())
            .filter(|d| !l_batch.contains(d) && !l_cont.contains(d))
            .collect();
        let r_free: smallvec::SmallVec<[usize; 4]> = (0..rhs_sh.dims.len())
            .filter(|d| !r_batch.contains(d) && !r_cont.contains(d))
            .collect();
        if l_free.is_empty()
            || r_free.is_empty()
            || !l_free
                .windows(2)
                .all(|w| w.first().copied().unwrap_or(0) + 1 == w.get(1).copied().unwrap_or(0))
            || !r_free
                .windows(2)
                .all(|w| w.first().copied().unwrap_or(0) + 1 == w.get(1).copied().unwrap_or(0))
        {
            return false;
        }
        let lhs_dims: smallvec::SmallVec<[usize; 6]> = lhs_sh
            .dims
            .iter()
            .map(|&d| usize::try_from(d).unwrap_or(0))
            .collect();
        let rhs_dims: smallvec::SmallVec<[usize; 6]> = rhs_sh
            .dims
            .iter()
            .map(|&d| usize::try_from(d).unwrap_or(0))
            .collect();
        if l_batch
            .iter()
            .any(|&ax| lhs_dims.get(ax) != rhs_dims.get(ax))
        {
            return false;
        }
        let k_lhs = lhs_dims.get(lc).copied().unwrap_or(0);
        let k_rhs = rhs_dims.get(rc).copied().unwrap_or(0);
        if k_lhs != k_rhs {
            return false;
        }
        let batch: usize = if l_batch.is_empty() {
            1
        } else {
            l_batch
                .iter()
                .map(|&ax| lhs_dims.get(ax).copied().unwrap_or(1))
                .product()
        };
        let m: usize = l_free
            .iter()
            .map(|&ax| lhs_dims.get(ax).copied().unwrap_or(1))
            .product();
        let k = k_lhs;
        let n: usize = r_free
            .iter()
            .map(|&ax| rhs_dims.get(ax).copied().unwrap_or(1))
            .product();
        let use_fused_pair = can_fused_pair && k > 1;
        let use_direct_bf16_out = is_direct_bf16_out && (is_bf16_homog || k > 1);
        if (out_et != ElementType::F32 && !use_direct_bf16_out)
            || (!homogeneous_supported && !use_fused_pair)
        {
            return false;
        }
        let eff_precision = if k > 1 {
            bundle.attrs.precision_mode
        } else {
            crate::types::PrecisionMode::HighestF32
        };

        let mut lhs_st: smallvec::SmallVec<[usize; 6]> = smallvec::smallvec![1; lhs_dims.len()];
        for ax in (0..lhs_dims.len().saturating_sub(1)).rev() {
            let next_s = lhs_st.get(ax + 1).copied().unwrap_or(1);
            let next_d = lhs_dims.get(ax + 1).copied().unwrap_or(1);
            lhs_st
                .get_mut(ax)
                .into_iter()
                .for_each(|cell| *cell = next_s.saturating_mul(next_d));
        }
        let mut rhs_st: smallvec::SmallVec<[usize; 6]> = smallvec::smallvec![1; rhs_dims.len()];
        for ax in (0..rhs_dims.len().saturating_sub(1)).rev() {
            let next_s = rhs_st.get(ax + 1).copied().unwrap_or(1);
            let next_d = rhs_dims.get(ax + 1).copied().unwrap_or(1);
            rhs_st
                .get_mut(ax)
                .into_iter()
                .for_each(|cell| *cell = next_s.saturating_mul(next_d));
        }
        let lhs_strides = [
            l_batch
                .last()
                .and_then(|&ax| lhs_st.get(ax).copied())
                .unwrap_or_else(|| m.saturating_mul(k)),
            l_free
                .last()
                .and_then(|&ax| lhs_st.get(ax).copied())
                .unwrap_or(1),
            lhs_st.get(lc).copied().unwrap_or(1),
        ];
        let rhs_strides = [
            r_batch
                .last()
                .and_then(|&ax| rhs_st.get(ax).copied())
                .unwrap_or_else(|| k.saturating_mul(n)),
            rhs_st.get(rc).copied().unwrap_or(1),
            r_free
                .last()
                .and_then(|&ax| rhs_st.get(ax).copied())
                .unwrap_or(1),
        ];

        // Promote only epilogue inputs (`idx >= 2`); keep `s_lhs` and `s_rhs` un-promoted so
        // stationary `Bytes` slabs preserve their `SparseHbmStore` immutable `PackedPanelCache` tokens!
        for (idx, &slot) in bundle.operand_slots.iter().enumerate().skip(2) {
            let et = bundle
                .attrs
                .input_shapes
                .get(idx)
                .map_or(ElementType::F32, |s| s.element_type);
            if et == ElementType::Pred {
                reg_ensure_bytes(typed_regs, slot, pool);
            } else if !reg_promote_f32(typed_regs, slot, pool) {
                return false;
            }
        }

        let gemm_out = {
            let lhs_elem_bytes = lhs_et.byte_size();
            let rhs_elem_bytes = rhs_et.byte_size();
            let lhs_raw = reg_ref(typed_regs, s_lhs).as_le_bytes_slice();
            let rhs_raw = reg_ref(typed_regs, s_rhs).as_le_bytes_slice();
            let out_len = batch * m * n;
            if lhs_raw.len() != batch * m * k * lhs_elem_bytes
                || rhs_raw.len() != batch * k * n * rhs_elem_bytes
            {
                return false;
            }
            if use_direct_bf16_out {
                let mut out_b = pool.take_bytes(out_len * 2);
                out_b.resize(out_len * 2, 0_u8);
                emulator::tiled_gemm::batched_bf16_pair_gemm_typed_into_bf16_bytes(
                    pair_types,
                    lhs_raw,
                    rhs_raw,
                    batch,
                    m,
                    k,
                    n,
                    lhs_strides,
                    rhs_strides,
                    host_isa,
                    &mut out_b,
                );
                self.pc = bundle.pc_offset;
                self.cycles_executed = self.cycles_executed.saturating_add(8);
                Self::store_typed_slot(
                    typed_regs,
                    bundle.output_slot,
                    TypedRegisterSlot::Bytes(out_b),
                    pool,
                );
                return true;
            }
            if !use_fused_pair && bundle.attrs.fused_dag.is_none() && out_len >= 262_144 {
                let mut out_b = take_large_hbm_slab_for_overwrite(out_len * 4);
                // SAFETY: `take_large_hbm_slab_for_overwrite` allocates `>= 1 MiB` via the system
                // allocator (`max_align_t >= 16 B >= align_of::<f32>()`), initialized to `out_len * 4` bytes.
                #[allow(clippy::cast_ptr_alignment)]
                let out_f32 = unsafe {
                    std::slice::from_raw_parts_mut(out_b.as_mut_ptr().cast::<f32>(), out_len)
                };
                emulator::tiled_gemm::batched_strided_gemm_bytes_into_f32(
                    lhs_et,
                    lhs_raw,
                    rhs_raw,
                    batch,
                    m,
                    k,
                    n,
                    lhs_strides,
                    rhs_strides,
                    eff_precision,
                    Some(host_isa),
                    out_f32,
                );
                self.pc = bundle.pc_offset;
                self.cycles_executed = self.cycles_executed.saturating_add(8);
                Self::store_typed_slot(
                    typed_regs,
                    bundle.output_slot,
                    TypedRegisterSlot::Bytes(out_b),
                    pool,
                );
                return true;
            }
            let mut out = pool.take_f32(out_len);
            out.resize(out_len, 0.0_f32);
            if use_fused_pair {
                emulator::tiled_gemm::batched_bf16_pair_gemm_typed_into_f32(
                    pair_types,
                    lhs_raw,
                    rhs_raw,
                    batch,
                    m,
                    k,
                    n,
                    lhs_strides,
                    rhs_strides,
                    host_isa,
                    &mut out,
                );
            } else {
                emulator::tiled_gemm::batched_strided_gemm_bytes_into_f32(
                    lhs_et,
                    lhs_raw,
                    rhs_raw,
                    batch,
                    m,
                    k,
                    n,
                    lhs_strides,
                    rhs_strides,
                    eff_precision,
                    Some(host_isa),
                    &mut out,
                );
            }
            out
        };

        let final_out = if let Some(ref dag) = bundle.attrs.fused_dag {
            let mut ep_out = pool.take_f32(dag.output_elems);
            ep_out.resize(dag.output_elems, 0.0_f32);
            let mut scratch = pool.take_strip_scratch();
            {
                let extra_slots = bundle.operand_slots.get(2..).unwrap_or(&[]);
                let mut views: Vec<FusedExtInputView<'_>> =
                    Vec::with_capacity(1 + extra_slots.len());
                views.push(FusedExtInputView::F32(&gemm_out));
                for (e_i, &slot) in extra_slots.iter().enumerate() {
                    let et = bundle
                        .attrs
                        .input_shapes
                        .get(2 + e_i)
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
                SimulatedTpuHal::eval_fused_elementwise_dag_f32(
                    dag,
                    &views,
                    &mut scratch,
                    &mut ep_out,
                );
            }
            pool.recycle_strip_scratch(scratch);
            pool.recycle_f32(gemm_out);
            ep_out
        } else {
            gemm_out
        };

        self.pc = bundle.pc_offset;
        self.cycles_executed = self.cycles_executed.saturating_add(8);
        Self::store_typed_slot(
            typed_regs,
            bundle.output_slot,
            TypedRegisterSlot::F32(final_out),
            pool,
        );
        true
    }

    /// Validates broadcast-compatible ternary operand lengths (`(a, b, c)` each equal to `n` or `1`
    /// with `n > 0`), returning `Some(n)` when valid.
    ///
    /// # Arguments
    ///
    /// * `a_len` - First operand element length.
    /// * `b_len` - Second operand element length.
    /// * `c_len` - Third operand element length.
    #[inline]
    pub(super) fn valid_ternary_broadcast_lens(
        a_len: usize,
        b_len: usize,
        c_len: usize,
    ) -> Option<usize> {
        let n = a_len.max(b_len).max(c_len);
        (n > 0
            && (a_len == n || a_len == 1)
            && (b_len == n || b_len == 1)
            && (c_len == n || c_len == 1))
            .then_some(n)
    }

    /// Evaluates 3-operand [`crate::compiler::TpuOpCode::Select`] and [`crate::compiler::TpuOpCode::Clamp`] directly over [`TypedRegisterSlot`] lanes (including scalar
    ///
    /// broadcast operands).
    ///
    /// # Arguments
    ///
    /// * `bundle` - Ternary [`TpuInstructionBundle`].
    /// * `out_et` - Output [`ElementType`].
    /// * `typed_regs` - Active [`TypedRegisterSlot`] register file.
    /// * `pool` - Thread-local [`ExecutionScratchPool`].
    #[allow(clippy::too_many_lines)]
    pub(super) fn try_step_typed_ternary(
        &mut self,
        bundle: &TpuInstructionBundle,
        out_et: ElementType,
        typed_regs: &mut [TypedRegisterSlot],
        pool: &mut ExecutionScratchPool,
    ) -> bool {
        use crate::compiler::TpuOpCode;
        if bundle.operand_slots.len() != 3
            || !matches!(
                out_et,
                ElementType::F32 | ElementType::S32 | ElementType::U32 | ElementType::Pred
            )
            || bundle.operand_slots.iter().any(|&s| s >= typed_regs.len())
        {
            return false;
        }
        let s0 = val_at(&bundle.operand_slots, 0, 0);
        let s1 = val_at(&bundle.operand_slots, 1, 0);
        let s2 = val_at(&bundle.operand_slots, 2, 0);
        if bundle.opcode == TpuOpCode::Select {
            reg_ensure_bytes(typed_regs, s0, pool);
            if out_et == ElementType::S32 {
                if !reg_promote_i32(typed_regs, s1, pool) || !reg_promote_i32(typed_regs, s2, pool)
                {
                    return false;
                }
                let cond = reg_ref(typed_regs, s0).as_bytes_slice();
                let t_vals = reg_ref(typed_regs, s1).as_i32_slice();
                let f_vals = reg_ref(typed_regs, s2).as_i32_slice();
                let Some(n) =
                    Self::valid_ternary_broadcast_lens(cond.len(), t_vals.len(), f_vals.len())
                else {
                    return false;
                };
                let c0 = cond.first().copied().unwrap_or(0);
                let t0 = t_vals.first().copied().unwrap_or(0);
                let f0 = f_vals.first().copied().unwrap_or(0);
                let out = if n >= 262_144 {
                    let mut out = pool.take_zeroed_i32(n);
                    let dst_base = out.as_mut_ptr() as usize;
                    let total = out.len();
                    active_gemm_worker_pool().execute_parallel_items(n, 65_536, |start, cnt| {
                        let len = cnt.min(total.saturating_sub(start));
                        // SAFETY: Disjoint `[start .. start + len)` slice of `out`.
                        let dst_sub = unsafe {
                            std::slice::from_raw_parts_mut((dst_base as *mut i32).add(start), len)
                        };
                        for (off, slot_mut) in dst_sub.iter_mut().enumerate() {
                            let i = start + off;
                            let c = cond.get(i).copied().unwrap_or(c0);
                            let tv = t_vals.get(i).copied().unwrap_or(t0);
                            let fv = f_vals.get(i).copied().unwrap_or(f0);
                            *slot_mut = if c != 0 { tv } else { fv };
                        }
                    });
                    out
                } else {
                    let mut out = pool.take_i32(n);
                    for i in 0..n {
                        let c = cond.get(i).copied().unwrap_or(c0);
                        let tv = t_vals.get(i).copied().unwrap_or(t0);
                        let fv = f_vals.get(i).copied().unwrap_or(f0);
                        out.push(if c != 0 { tv } else { fv });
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
            if out_et == ElementType::U32 {
                if !reg_promote_u32(typed_regs, s1, pool) || !reg_promote_u32(typed_regs, s2, pool)
                {
                    return false;
                }
                let cond = reg_ref(typed_regs, s0).as_bytes_slice();
                let t_vals = reg_ref(typed_regs, s1).as_u32_slice();
                let f_vals = reg_ref(typed_regs, s2).as_u32_slice();
                let Some(n) =
                    Self::valid_ternary_broadcast_lens(cond.len(), t_vals.len(), f_vals.len())
                else {
                    return false;
                };
                let c0 = cond.first().copied().unwrap_or(0);
                let t0 = t_vals.first().copied().unwrap_or(0);
                let f0 = f_vals.first().copied().unwrap_or(0);
                let mut out = pool.take_u32(n);
                for i in 0..n {
                    let c = cond.get(i).copied().unwrap_or(c0);
                    let tv = t_vals.get(i).copied().unwrap_or(t0);
                    let fv = f_vals.get(i).copied().unwrap_or(f0);
                    out.push(if c != 0 { tv } else { fv });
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
            if out_et == ElementType::Pred {
                reg_ensure_bytes(typed_regs, s1, pool);
                reg_ensure_bytes(typed_regs, s2, pool);
                let cond = reg_ref(typed_regs, s0).as_bytes_slice();
                let t_vals = reg_ref(typed_regs, s1).as_bytes_slice();
                let f_vals = reg_ref(typed_regs, s2).as_bytes_slice();
                let Some(n) =
                    Self::valid_ternary_broadcast_lens(cond.len(), t_vals.len(), f_vals.len())
                else {
                    return false;
                };
                let c0 = cond.first().copied().unwrap_or(0);
                let t0 = t_vals.first().copied().unwrap_or(0);
                let f0 = f_vals.first().copied().unwrap_or(0);
                let mut out = pool.take_bytes(n);
                for i in 0..n {
                    let c = cond.get(i).copied().unwrap_or(c0);
                    let tv = t_vals.get(i).copied().unwrap_or(t0);
                    let fv = f_vals.get(i).copied().unwrap_or(f0);
                    out.push(u8::from((if c != 0 { tv } else { fv }) != 0));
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
            if !reg_promote_f32(typed_regs, s1, pool) || !reg_promote_f32(typed_regs, s2, pool) {
                return false;
            }
            let cond = reg_ref(typed_regs, s0).as_bytes_slice();
            let t_vals = reg_ref(typed_regs, s1).as_f32_slice();
            let f_vals = reg_ref(typed_regs, s2).as_f32_slice();
            let Some(n) =
                Self::valid_ternary_broadcast_lens(cond.len(), t_vals.len(), f_vals.len())
            else {
                return false;
            };
            let c0 = cond.first().copied().unwrap_or(0);
            let t0 = t_vals.first().copied().unwrap_or(0.0);
            let f0 = f_vals.first().copied().unwrap_or(0.0);
            let out = if n >= 262_144 {
                let mut out = pool.take_zeroed_f32(n);
                let dst_base = out.as_mut_ptr() as usize;
                let total = out.len();
                active_gemm_worker_pool().execute_parallel_items(n, 65_536, |start, cnt| {
                    let len = cnt.min(total.saturating_sub(start));
                    // SAFETY: Disjoint `[start .. start + len)` slice of `out`.
                    let dst_sub = unsafe {
                        std::slice::from_raw_parts_mut((dst_base as *mut f32).add(start), len)
                    };
                    for (off, slot_mut) in dst_sub.iter_mut().enumerate() {
                        let i = start + off;
                        let c = cond.get(i).copied().unwrap_or(c0);
                        let tv = t_vals.get(i).copied().unwrap_or(t0);
                        let fv = f_vals.get(i).copied().unwrap_or(f0);
                        *slot_mut = if c != 0 { tv } else { fv };
                    }
                });
                out
            } else {
                let mut out = pool.take_f32(n);
                for i in 0..n {
                    let c = cond.get(i).copied().unwrap_or(c0);
                    let tv = t_vals.get(i).copied().unwrap_or(t0);
                    let fv = f_vals.get(i).copied().unwrap_or(f0);
                    out.push(if c != 0 { tv } else { fv });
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
            return true;
        }
        if bundle.opcode == TpuOpCode::Clamp && out_et == ElementType::F32 {
            if !reg_promote_f32(typed_regs, s0, pool)
                || !reg_promote_f32(typed_regs, s1, pool)
                || !reg_promote_f32(typed_regs, s2, pool)
            {
                return false;
            }
            let lo_v = reg_ref(typed_regs, s0).as_f32_slice();
            let mid_v = reg_ref(typed_regs, s1).as_f32_slice();
            let hi_v = reg_ref(typed_regs, s2).as_f32_slice();
            let Some(n) = Self::valid_ternary_broadcast_lens(lo_v.len(), mid_v.len(), hi_v.len())
            else {
                return false;
            };
            let l0 = lo_v.first().copied().unwrap_or(0.0);
            let m0 = mid_v.first().copied().unwrap_or(0.0);
            let h0 = hi_v.first().copied().unwrap_or(0.0);
            let mut out = pool.take_f32(n);
            for i in 0..n {
                let a = lo_v.get(i).copied().unwrap_or(l0);
                let b = mid_v.get(i).copied().unwrap_or(m0);
                let c = hi_v.get(i).copied().unwrap_or(h0);
                let lo = a.min(c);
                let hi = a.max(c);
                out.push(b.max(lo).min(hi));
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
        false
    }
}
