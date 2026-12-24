//! Variadic multi-output bundles (`Sort`, `TopK`, `argmax`), strided byte slicing, and parallel ALU.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

impl SimulatedTpuHal {
    /// Evaluates variadic multi-result instruction bundles (`Sort`, `TopK`, and variadic `Reduce`
    /// such as `argmax` / `argmin`), returning one byte vector per output tensor.
    ///
    /// # Arguments
    ///
    /// * `bundle` - Lowered [`crate::compiler::TpuInstructionBundle`].
    /// * `default_elem_type` - Fallback [`ElementType`].
    /// * `operands` - Slice of operand byte buffers.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn eval_multi_output_bundle_with_attrs(
        bundle: &crate::compiler::TpuInstructionBundle,
        default_elem_type: ElementType,
        operands: &[&[u8]],
    ) -> Vec<Vec<u8>> {
        let out0_et = bundle
            .attrs
            .output_shape
            .as_ref()
            .map_or(default_elem_type, |s| s.element_type);
        let out1_et = bundle
            .attrs
            .extra_output_shapes
            .first()
            .map_or(ElementType::S32, |s| s.element_type);
        let in0_et = bundle
            .attrs
            .input_shapes
            .first()
            .map_or(out0_et, |s| s.element_type);
        let b0 = operands.first().copied().unwrap_or(&[]);

        match bundle.opcode {
            TpuOpCode::TopK => {
                let vals = in0_et.unpack_to_f64_vec(b0);
                let default_in = Shape {
                    element_type: in0_et,
                    dims: vec![i64::try_from(vals.len().max(1)).unwrap_or(1)],
                    dynamic_dims: vec![false],
                    layout: MemoryLayout::default_tpu_tiled(1),
                };
                let in_sh = bundle.attrs.input_shapes.first().unwrap_or(&default_in);
                let rank = in_sh.rank().max(1);
                let last_ax = rank - 1;
                let last_ext = usize::try_from(in_sh.dims.get(last_ax).copied().unwrap_or(1))
                    .unwrap_or(1)
                    .max(1);
                let k = bundle
                    .attrs
                    .output_shape
                    .as_ref()
                    .and_then(|s| s.dims.last().copied())
                    .and_then(|d| usize::try_from(d).ok())
                    .unwrap_or(last_ext)
                    .min(last_ext);
                let outer_count = (in_sh.element_count() / last_ext).max(1);
                let mut top_vals = Vec::with_capacity(outer_count * k);
                let mut top_idxs = Vec::with_capacity(outer_count * k);
                for o in 0..outer_count {
                    let base = o * last_ext;
                    let mut pairs: Vec<(f64, i128)> = (0..last_ext)
                        .map(|c| {
                            let v = vals.get(base + c).copied().unwrap_or(0.0);
                            (v, i128::try_from(c).unwrap_or(0))
                        })
                        .collect();
                    pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                    for &(v, idx) in pairs.iter().take(k) {
                        top_vals.push(v);
                        top_idxs.push(idx);
                    }
                }
                vec![
                    out0_et.pack_from_f64_slice(&top_vals),
                    out1_et.pack_from_i128_slice(&top_idxs),
                ]
            }
            TpuOpCode::Sort => {
                let descending = bundle
                    .attrs
                    .sort_comparator
                    .is_some_and(crate::compiler::opcode::SortComparatorKind::is_descending)
                    || bundle.attrs.comparison_direction == "GT"
                    || bundle.attrs.comparison_direction == "GE"
                    || bundle
                        .attrs
                        .sub_computations
                        .first()
                        .into_iter()
                        .flatten()
                        .any(|sb| {
                            sb.opcode == TpuOpCode::CompareGt
                                || sb.attrs.comparison_direction == "GT"
                                || sb.attrs.comparison_direction == "GE"
                        });
                let elem_bw = in0_et.byte_size().max(1);
                let fallback_len = if matches!(in0_et, ElementType::S4 | ElementType::U4) {
                    b0.len().saturating_mul(2)
                } else {
                    b0.len() / elem_bw
                }
                .max(1);
                let default_sh = Shape {
                    element_type: in0_et,
                    dims: vec![i64::try_from(fallback_len).unwrap_or(1)],
                    dynamic_dims: vec![false],
                    layout: MemoryLayout::default_tpu_tiled(1),
                };
                let in_sh = bundle.attrs.input_shapes.first().unwrap_or(&default_sh);
                let rank = in_sh.rank().max(1);
                let sort_axis = bundle
                    .attrs
                    .reduce_dims
                    .first()
                    .copied()
                    .unwrap_or(bundle.attrs.concat_dim)
                    .min(rank - 1);
                let perm_map =
                    Self::compute_nd_sort_permutation(in_sh, sort_axis, in0_et, b0, descending);
                let total_outs = 1 + bundle.attrs.extra_output_shapes.len();
                let mut results = Vec::with_capacity(total_outs);
                for out_i in 0..total_outs {
                    let op_bytes = operands.get(out_i).copied().unwrap_or(b0);
                    let et = if out_i == 0 {
                        out0_et
                    } else {
                        bundle
                            .attrs
                            .extra_output_shapes
                            .get(out_i - 1)
                            .map_or(out1_et, |s| s.element_type)
                    };
                    results.push(Self::permute_tensor_bytes_with_map(et, op_bytes, &perm_map));
                }
                results
            }
            TpuOpCode::ReduceSumF32 | TpuOpCode::ReduceMax | TpuOpCode::ReduceMin => {
                if operands.len() < 4 {
                    let first = Self::eval_bundle_with_attrs(bundle, default_elem_type, operands);
                    let mut outs = vec![first.clone()];
                    for _ in &bundle.attrs.extra_output_shapes {
                        outs.push(first.clone());
                    }
                    return outs;
                }
                let vals = in0_et.unpack_to_f64_vec(b0);
                let in1_et = bundle
                    .attrs
                    .input_shapes
                    .get(1)
                    .map_or(out1_et, |s| s.element_type);
                let idxs = in1_et.unpack_to_i128_vec(operands.get(1).copied().unwrap_or(&[]));
                let init_val = in0_et
                    .unpack_to_f64_vec(operands.get(2).copied().unwrap_or(&[]))
                    .first()
                    .copied()
                    .unwrap_or(f64::NEG_INFINITY);
                let init_idx = in1_et
                    .unpack_to_i128_vec(operands.get(3).copied().unwrap_or(&[]))
                    .first()
                    .copied()
                    .unwrap_or(0);
                let is_argmin = if init_val < 0.0 {
                    false
                } else if init_val > 0.0 {
                    true
                } else {
                    bundle
                        .attrs
                        .sub_computations
                        .first()
                        .and_then(|s| s.first())
                        .is_some_and(|sb| {
                            sb.attrs.comparison_direction == "LT"
                                || sb.attrs.comparison_direction == "LE"
                        })
                };
                let default_sh = Shape {
                    element_type: in0_et,
                    dims: vec![i64::try_from(vals.len().max(1)).unwrap_or(1)],
                    dynamic_dims: vec![false],
                    layout: MemoryLayout::default_tpu_tiled(1),
                };
                let in_sh = bundle.attrs.input_shapes.first().unwrap_or(&default_sh);
                let kept_axes: Vec<usize> = (0..in_sh.rank())
                    .filter(|a| !bundle.attrs.reduce_dims.contains(a))
                    .collect();
                let kept_dims: Vec<i64> = kept_axes
                    .iter()
                    .map(|&a| in_sh.dims.get(a).copied().unwrap_or(1))
                    .collect();
                let out_sh = Shape {
                    element_type: out0_et,
                    dynamic_dims: vec![false; kept_dims.len()],
                    layout: MemoryLayout::default_tpu_tiled(kept_dims.len()),
                    dims: kept_dims,
                };
                let out_len = out_sh.element_count().max(1);
                let mut best_vals = vec![init_val; out_len];
                let mut best_idxs = vec![init_idx; out_len];
                let mut seen = vec![false; out_len];
                for src_lin in 0..in_sh.element_count() {
                    let src_coords = in_sh.linear_to_coords(src_lin);
                    let dst_coords: Vec<usize> = kept_axes
                        .iter()
                        .map(|&a| src_coords.get(a).copied().unwrap_or(0))
                        .collect();
                    let dst_lin = if kept_axes.is_empty() {
                        0
                    } else {
                        out_sh.coords_to_linear(&dst_coords).unwrap_or(0)
                    };
                    let v = vals.get(src_lin).copied().unwrap_or(init_val);
                    let fallback_idx = i128::try_from(src_lin).unwrap_or(0);
                    let idx = idxs.get(src_lin).copied().unwrap_or(fallback_idx);
                    let cur_v = best_vals.get(dst_lin).copied().unwrap_or(init_val);
                    let cur_i = best_idxs.get(dst_lin).copied().unwrap_or(init_idx);
                    let was_seen = seen.get(dst_lin).copied().unwrap_or(false);
                    let take = if !was_seen || (v.is_nan() && !cur_v.is_nan()) {
                        true
                    } else if cur_v.is_nan() {
                        false
                    } else if v.total_cmp(&cur_v).is_eq() {
                        idx < cur_i
                    } else if is_argmin {
                        v < cur_v
                    } else {
                        v > cur_v
                    };
                    for seen_slot in seen.iter_mut().skip(dst_lin).take(1) {
                        *seen_slot = true;
                    }
                    if take {
                        for (bv, bi) in best_vals
                            .iter_mut()
                            .zip(best_idxs.iter_mut())
                            .skip(dst_lin)
                            .take(1)
                        {
                            *bv = v;
                            *bi = idx;
                        }
                    }
                }
                vec![
                    out0_et.pack_from_f64_slice(&best_vals),
                    out1_et.pack_from_i128_slice(&best_idxs),
                ]
            }
            _ => {
                let first = Self::eval_bundle_with_attrs(bundle, default_elem_type, operands);
                let mut outs = vec![first.clone()];
                for _ in &bundle.attrs.extra_output_shapes {
                    outs.push(first.clone());
                }
                outs
            }
        }
    }

    /// Evaluates ternary `Select` or `Clamp` instruction bundles across integer, predicate, and float types.
    ///
    /// Copies `src` into a recycled/hugepage-backed slab of length `target_bytes`, parallelizing
    /// copies `>= 1 MiB` across [`super::global_gemm_worker_pool`].
    ///
    /// # Arguments
    ///
    /// * `src` - Source byte slice.
    /// * `target_bytes` - Exact destination byte length (`zero-padded` if `target_bytes > src.len()`).
    pub(super) fn copy_bytes_into_recycled_hbm_slab(src: &[u8], target_bytes: usize) -> Vec<u8> {
        let mut out = take_large_hbm_slab_for_overwrite(target_bytes);
        let copy_len = src.len().min(target_bytes);
        if copy_len >= 1_048_576 {
            let out_addr = out.as_mut_ptr() as usize;
            global_gemm_worker_pool().execute_parallel_items(copy_len, 262_144, |start, cnt| {
                let len = cnt.min(copy_len.saturating_sub(start));
                let src_sub = src.get(start..start + len).unwrap_or(&[]);
                // SAFETY: Disjoint `[start .. start + len)` sub-slices of `out` (`start + len <= copy_len <= out.len()`).
                let dst_sub = unsafe {
                    std::slice::from_raw_parts_mut((out_addr as *mut u8).add(start), src_sub.len())
                };
                dst_sub.copy_from_slice(src_sub);
            });
        } else {
            out.get_mut(..copy_len)
                .into_iter()
                .for_each(|dst| dst.copy_from_slice(src.get(..copy_len).unwrap_or(&[])));
        }
        if target_bytes > copy_len {
            out.get_mut(copy_len..target_bytes)
                .into_iter()
                .for_each(|tail| tail.fill(0));
        }
        out
    }

    /// Fast zero-`Vec<f64>` / zero-`Vec<i128>` byte-strided `Slice` evaluator iterating solely
    /// over output coordinates and copying contiguous inner-row spans directly.
    ///
    /// # Arguments
    ///
    /// * `in_et` - Input [`ElementType`].
    /// * `out_et` - Output [`ElementType`].
    /// * `in_sh` - Input tensor [`Shape`].
    /// * `b0` - Raw input byte slice.
    /// * `attrs` - [`InstructionAttrs`] containing `slice_starts`, `slice_limits`, and `slice_strides`.
    #[allow(clippy::too_many_lines)]
    pub(super) fn try_eval_strided_byte_slice(
        in_et: ElementType,
        out_et: ElementType,
        in_sh: &Shape,
        b0: &[u8],
        attrs: &InstructionAttrs,
    ) -> Option<Vec<u8>> {
        let bit_w = in_et.bit_size();
        if in_et != out_et || (bit_w % 8) != 0 || in_sh.dims.is_empty() {
            return None;
        }
        let elem_bw = bit_w / 8;
        let rank = in_sh.dims.len();
        let mut dim_exts: SmallVec<[usize; 8]> = SmallVec::with_capacity(rank);
        let mut starts: SmallVec<[usize; 8]> = SmallVec::with_capacity(rank);
        let mut strides: SmallVec<[usize; 8]> = SmallVec::with_capacity(rank);
        let mut out_exts: SmallVec<[usize; 8]> = SmallVec::with_capacity(rank);
        let mut in_elems = 1_usize;
        let mut out_count = 1_usize;
        for (ax, &d_i64) in in_sh.dims.iter().enumerate() {
            let dim_ext = usize::try_from(d_i64).unwrap_or(0);
            let st = attrs
                .slice_starts
                .get(ax)
                .copied()
                .unwrap_or(0)
                .min(dim_ext);
            let lim = attrs
                .slice_limits
                .get(ax)
                .copied()
                .unwrap_or(dim_ext)
                .min(dim_ext)
                .max(st);
            let stride = attrs.slice_strides.get(ax).copied().unwrap_or(1).max(1);
            let o_ext = (lim - st).div_ceil(stride);
            in_elems = in_elems.saturating_mul(dim_ext);
            out_count = out_count.saturating_mul(o_ext);
            dim_exts.push(dim_ext);
            starts.push(st);
            strides.push(stride);
            out_exts.push(o_ext);
        }
        if b0.len() < in_elems.saturating_mul(elem_bw) {
            return None;
        }
        if out_count == 0 {
            return Some(Vec::new());
        }
        let mut in_byte_strides: SmallVec<[usize; 8]> = smallvec::smallvec![elem_bw; rank];
        for ax in (0..rank - 1).rev() {
            let next_stride = in_byte_strides
                .get(ax + 1)
                .copied()
                .unwrap_or(elem_bw)
                .saturating_mul(dim_exts.get(ax + 1).copied().unwrap_or(1));
            let mut fb = 0_usize;
            *in_byte_strides.get_mut(ax).unwrap_or(&mut fb) = next_stride;
        }
        let mut out_bytes = take_large_hbm_slab_for_overwrite(out_count.saturating_mul(elem_bw));
        let last_ax = rank - 1;
        let last_stride = strides.get(last_ax).copied().unwrap_or(1);
        let last_out_ext = out_exts.get(last_ax).copied().unwrap_or(1);
        let outer_count = out_count / last_out_ext;
        let mut outer_coords: SmallVec<[usize; 8]> = smallvec::smallvec![0_usize; last_ax];
        let mut src_row_off: usize = starts
            .iter()
            .zip(in_byte_strides.iter())
            .map(|(&s, &bs)| s.saturating_mul(bs))
            .sum();
        let mut dst_off = 0_usize;
        let inner_step_bytes = last_stride.saturating_mul(elem_bw);
        let inner_span_bytes = last_out_ext.saturating_mul(elem_bw);
        for _ in 0..outer_count {
            if last_stride == 1 {
                b0.get(src_row_off..src_row_off + inner_span_bytes)
                    .zip(out_bytes.get_mut(dst_off..dst_off + inner_span_bytes))
                    .into_iter()
                    .for_each(|(src_sl, dst_sl)| dst_sl.copy_from_slice(src_sl));
                dst_off += inner_span_bytes;
            } else {
                let mut s_cur = src_row_off;
                for _ in 0..last_out_ext {
                    b0.get(s_cur..s_cur + elem_bw)
                        .zip(out_bytes.get_mut(dst_off..dst_off + elem_bw))
                        .into_iter()
                        .for_each(|(src_sl, dst_sl)| dst_sl.copy_from_slice(src_sl));
                    s_cur += inner_step_bytes;
                    dst_off += elem_bw;
                }
            }
            for ax in (0..last_ax).rev() {
                let step_b = strides
                    .get(ax)
                    .copied()
                    .unwrap_or(1)
                    .saturating_mul(in_byte_strides.get(ax).copied().unwrap_or(elem_bw));
                let out_ext_ax = out_exts.get(ax).copied().unwrap_or(1);
                let mut fb = 0_usize;
                let coord_slot = outer_coords.get_mut(ax).unwrap_or(&mut fb);
                *coord_slot += 1;
                src_row_off += step_b;
                if *coord_slot < out_ext_ax {
                    break;
                }
                src_row_off -= (*coord_slot).saturating_mul(step_b);
                *coord_slot = 0;
            }
        }
        Some(out_bytes)
    }

    /// Validates a pair of 32-bit raw byte buffers (`b0`, `b1`) with at least `min_elems` elements
    /// and optional 1-element scalar broadcasting.
    ///
    /// # Arguments
    ///
    /// * `b0` - First 32-bit operand byte slice.
    /// * `b1` - Second 32-bit operand byte slice.
    /// * `min_elems` - Minimum output element count required (`>= 1`).
    pub(super) fn check_32bit_pair_with_min(
        b0: &[u8],
        b1: &[u8],
        min_elems: usize,
    ) -> Option<(usize, usize, usize)> {
        if (b0.len() % 4) != 0 || (b1.len() % 4) != 0 {
            return None;
        }
        let n0 = b0.len() / 4;
        let n1 = b1.len() / 4;
        let n = n0.max(n1);
        (n >= min_elems && n0 > 0 && n1 > 0 && (n0 == n || n0 == 1) && (n1 == n || n1 == 1))
            .then_some((n0, n1, n))
    }

    /// Validates a pair of 32-bit raw byte buffers (`b0`, `b1`) for parallel `>= 262_144`-element
    /// evaluation with optional 1-element scalar broadcasting.
    ///
    /// # Arguments
    ///
    /// * `b0` - First 32-bit operand byte slice.
    /// * `b1` - Second 32-bit operand byte slice.
    pub(super) fn check_parallel_32bit_pair(b0: &[u8], b1: &[u8]) -> Option<(usize, usize, usize)> {
        Self::check_32bit_pair_with_min(b0, b1, 262_144)
    }

    /// Evaluates a ternary `Select` or `Clamp` instruction on raw byte operands.
    ///
    /// # Arguments
    ///
    /// * `opcode` - Ternary [`TpuOpCode`] (`Select` or `Clamp`).
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `operands` - Slice of three operand byte slices `(cond_or_min, on_true_or_operand, on_false_or_max)`.
    #[allow(clippy::too_many_lines)]
    pub(super) fn eval_select_or_clamp(
        opcode: TpuOpCode,
        elem_type: ElementType,
        operands: &[&[u8]],
    ) -> Vec<u8> {
        let raw_c = operands.first().copied().unwrap_or(&[]);
        let raw_t = operands.get(1).copied().unwrap_or(&[]);
        let raw_f = operands.get(2).copied().unwrap_or(&[]);
        if opcode == TpuOpCode::Select
            && matches!(
                elem_type,
                ElementType::F32 | ElementType::S32 | ElementType::U32
            )
            && let Some((nt, nf, n)) = Self::check_32bit_pair_with_min(raw_t, raw_f, 256)
            && (raw_c.len() == n || raw_c.len() == 1)
        {
            let nc = raw_c.len();
            let c0 = raw_c.first().copied().unwrap_or(0) != 0;
            let t0 = *raw_t.first_chunk::<4>().unwrap_or(&[0_u8; 4]);
            let f0 = *raw_f.first_chunk::<4>().unwrap_or(&[0_u8; 4]);
            let mut out = take_large_hbm_slab_for_overwrite(n.saturating_mul(4));
            let out_addr = out.as_mut_ptr() as usize;
            let eval_sel_range = |start: usize, len: usize| {
                // SAFETY: Disjoint `[start*4 .. (start+len)*4)` byte shards of `out`.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut((out_addr as *mut u8).add(start * 4), len * 4)
                };
                for (rel, dq) in dst.chunks_exact_mut(4).enumerate() {
                    let idx = start + rel;
                    let cond = if nc == 1 {
                        c0
                    } else {
                        raw_c.get(idx).copied().unwrap_or(0) != 0
                    };
                    let chosen = if cond {
                        if nt == 1 {
                            t0
                        } else {
                            *raw_t
                                .get(idx * 4..idx * 4 + 4)
                                .and_then(|s| s.first_chunk::<4>())
                                .unwrap_or(&[0_u8; 4])
                        }
                    } else if nf == 1 {
                        f0
                    } else {
                        *raw_f
                            .get(idx * 4..idx * 4 + 4)
                            .and_then(|s| s.first_chunk::<4>())
                            .unwrap_or(&[0_u8; 4])
                    };
                    dq.copy_from_slice(&chosen);
                }
            };
            if n >= 262_144 {
                global_gemm_worker_pool().execute_parallel_items(n, 65_536, |start, cnt| {
                    let len = cnt.min(n.saturating_sub(start));
                    eval_sel_range(start, len);
                });
            } else {
                eval_sel_range(0, n);
            }
            return out;
        }
        if opcode == TpuOpCode::Select && elem_type.is_integer() && elem_type != ElementType::Pred {
            let t = elem_type.unpack_to_i128_vec(raw_t);
            let f = elem_type.unpack_to_i128_vec(raw_f);
            let n = t.len().max(f.len());
            let use_pred_bytes = raw_c.len() == n || raw_c.len() == 1;
            let c_vals = if use_pred_bytes {
                Vec::new()
            } else {
                elem_type.unpack_to_i128_vec(raw_c)
            };
            let n_all = if use_pred_bytes {
                n.max(raw_c.len())
            } else {
                n.max(c_vals.len())
            };
            let first_c = raw_c.first();
            let first_cv = c_vals.first();
            let first_t = t.first();
            let first_f = f.first();
            let sel_i: Vec<i128> = (0..n_all)
                .map(|i| {
                    let cond_true = if use_pred_bytes {
                        raw_c.get(i).or(first_c).copied().unwrap_or(0) != 0
                    } else {
                        c_vals.get(i).or(first_cv).copied().unwrap_or(0) != 0
                    };
                    if cond_true {
                        t.get(i).or(first_t).copied().unwrap_or(0)
                    } else {
                        f.get(i).or(first_f).copied().unwrap_or(0)
                    }
                })
                .collect();
            return elem_type.pack_from_i128_slice(&sel_i);
        }
        if matches!(elem_type, ElementType::S64 | ElementType::U64) {
            let c = elem_type.unpack_to_i64_vec(raw_c);
            let t = elem_type.unpack_to_i64_vec(raw_t);
            let f = elem_type.unpack_to_i64_vec(raw_f);
            let n_all = c.len().max(t.len()).max(f.len());
            let fc = c.first();
            let ft = t.first();
            let ff = f.first();
            let sel_i64: Vec<i64> = (0..n_all)
                .map(|i| {
                    let first = c.get(i).or(fc).copied().unwrap_or(0);
                    let second = t.get(i).or(ft).copied().unwrap_or(0);
                    let third = f.get(i).or(ff).copied().unwrap_or(0);
                    let lo = first.min(third);
                    let hi = first.max(third);
                    second.max(lo).min(hi)
                })
                .collect();
            return elem_type.pack_from_i64_slice(&sel_i64);
        }
        let t = elem_type.unpack_to_f64_vec(raw_t);
        let f = elem_type.unpack_to_f64_vec(raw_f);
        let n_tf = t.len().max(f.len());
        let first_t = t.first();
        let first_f = f.first();
        let use_pred_bytes =
            opcode == TpuOpCode::Select && (raw_c.len() == n_tf || raw_c.len() == 1);
        if use_pred_bytes {
            let n_all = n_tf.max(raw_c.len());
            let first_c = raw_c.first();
            let sel: Vec<f64> = (0..n_all)
                .map(|i| {
                    let cond_true = raw_c.get(i).or(first_c).copied().unwrap_or(0) != 0;
                    if cond_true {
                        t.get(i).or(first_t).copied().unwrap_or(0.0)
                    } else {
                        f.get(i).or(first_f).copied().unwrap_or(0.0)
                    }
                })
                .collect();
            return elem_type.pack_from_f64_slice(&sel);
        }
        let c = elem_type.unpack_to_f64_vec(raw_c);
        let first_c = c.first();
        let n_all = c.len().max(n_tf);
        let sel: Vec<f64> = (0..n_all)
            .map(|i| {
                let first = c.get(i).or(first_c).copied().unwrap_or(0.0);
                let second = t.get(i).or(first_t).copied().unwrap_or(0.0);
                let third = f.get(i).or(first_f).copied().unwrap_or(0.0);
                if opcode == TpuOpCode::Clamp {
                    let lo = first.min(third);
                    let hi = first.max(third);
                    second.max(lo).min(hi)
                } else if first == 0.0 {
                    third
                } else {
                    second
                }
            })
            .collect();
        elem_type.pack_from_f64_slice(&sel)
    }

    /// Evaluates a single `TpuInstructionBundle` given `opcode`, `elem_type`, and `operands`.
    ///
    /// # Arguments
    ///
    /// * `opcode` - Instruction [`TpuOpCode`].
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `operands` - Slice of operand byte slices.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap
    )]
    pub(crate) fn eval_bundle(
        opcode: TpuOpCode,
        elem_type: ElementType,
        operands: &[&[u8]],
    ) -> Vec<u8> {
        if opcode == TpuOpCode::Select || opcode == TpuOpCode::Clamp {
            Self::eval_select_or_clamp(opcode, elem_type, operands)
        } else if opcode == TpuOpCode::Scatter || opcode == TpuOpCode::DynamicUpdateSlice {
            let mut dst = elem_type.unpack_to_f64_vec(operands.first().copied().unwrap_or(&[]));
            let idx_or_upd = elem_type.unpack_to_f64_vec(operands.get(1).copied().unwrap_or(&[]));
            let third = elem_type.unpack_to_f64_vec(operands.get(2).copied().unwrap_or(&[]));
            let len = dst.len().max(1);
            if opcode == TpuOpCode::Scatter {
                for (&idx_f, &upd_val) in idx_or_upd.iter().zip(third.iter()) {
                    let target_pos = (idx_f.max(0.0) as usize) % len;
                    for (pos, slot) in dst.iter_mut().enumerate() {
                        if pos == target_pos {
                            *slot = upd_val;
                        }
                    }
                }
            } else {
                let start = (third.first().copied().unwrap_or(0.0).max(0.0) as usize) % len;
                for (i, &upd_val) in idx_or_upd.iter().enumerate() {
                    let target_pos = (start + i) % len;
                    for (pos, slot) in dst.iter_mut().enumerate() {
                        if pos == target_pos {
                            *slot = upd_val;
                        }
                    }
                }
            }
            elem_type.pack_from_f64_slice(&dst)
        } else if opcode.is_binary() {
            Self::eval_binary_op(
                opcode,
                elem_type,
                operands.first().copied().unwrap_or(&[]),
                operands.get(1).copied().unwrap_or(&[]),
            )
        } else {
            Self::eval_unary_op(opcode, elem_type, operands.first().copied().unwrap_or(&[]))
        }
    }

    /// Executes a cross-device collective (`AllReduce`, `AllGather`, or `ReduceScatter`) across multiple
    /// device buffers on the simulated ICI torus mesh.
    ///
    /// # Arguments
    ///
    /// * `opcode` - Collective [`TpuOpCode`] (`AllReduceSumF32`, `AllGather`, or `ReduceScatter`).
    /// * `elem_type` - Element data type.
    /// * `participants` - Slice of `(DeviceId, input_addr, output_addr)` tuples for each replica.
    /// * `element_count` - Number of elements per replica input buffer.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if any participant device or buffer address is invalid.
    pub fn execute_collective(
        &self,
        opcode: TpuOpCode,
        elem_type: ElementType,
        participants: &[(DeviceId, DeviceAddress, DeviceAddress)],
        element_count: usize,
    ) -> LibTpuResult<()> {
        let mut guard = self.lock_devices()?;
        let mut replica_vecs: Vec<Vec<f64>> = Vec::with_capacity(participants.len());
        let byte_len = (element_count * elem_type.bit_size()).div_ceil(8);

        for &(dev_id, in_addr, out_addr) in participants {
            let dev = guard.get(&dev_id).ok_or(LibTpuError::DeviceNotFound {
                device_id: dev_id.0,
            })?;
            if !dev.allocations.contains_key(&out_addr) {
                return Err(LibTpuError::ExecutionFailed {
                    device_id: dev_id.0,
                    reason: format!("Collective output {out_addr} not found on device {dev_id}"),
                });
            }
            let buf =
                dev.allocations
                    .get(&in_addr)
                    .ok_or_else(|| LibTpuError::ExecutionFailed {
                        device_id: dev_id.0,
                        reason: format!("Collective input {in_addr} not found on device {dev_id}"),
                    })?;
            let slice = buf.get(..byte_len).unwrap_or(buf.as_slice());
            replica_vecs.push(elem_type.unpack_to_f64_vec(slice));
        }

        let mut reduced = vec![0.0_f64; element_count];
        for r_vec in &replica_vecs {
            for (dst, &val) in reduced.iter_mut().zip(r_vec.iter()) {
                *dst += val;
            }
        }

        let mut gathered = Vec::with_capacity(element_count * replica_vecs.len());
        for r_vec in &replica_vecs {
            gathered.extend_from_slice(r_vec);
        }

        let num_reps = replica_vecs.len().max(1);
        let chunk_len = (element_count / num_reps).max(1);
        for (rep_idx, &(dev_id, _, out_addr)) in participants.iter().enumerate() {
            let payload_f64: Vec<f64> = match opcode {
                TpuOpCode::AllGather => gathered.clone(),
                TpuOpCode::ReduceScatter => {
                    let start = (rep_idx * chunk_len).min(reduced.len());
                    let end = (start + chunk_len).min(reduced.len());
                    reduced.get(start..end).unwrap_or(&[]).to_vec()
                }
                TpuOpCode::CollectivePermute => {
                    let src_rep = (rep_idx + num_reps - 1) % num_reps;
                    replica_vecs.get(src_rep).cloned().unwrap_or_default()
                }
                TpuOpCode::AllToAll => {
                    let mut a2a = Vec::with_capacity(element_count);
                    for src_vec in &replica_vecs {
                        let start = (rep_idx * chunk_len).min(src_vec.len());
                        let end = (start + chunk_len).min(src_vec.len());
                        a2a.extend_from_slice(src_vec.get(start..end).unwrap_or(&[]));
                    }
                    a2a
                }
                _ => reduced.clone(),
            };
            let packed = elem_type.pack_from_f64_slice(&payload_f64);
            guard.get_mut(&dev_id).into_iter().for_each(|dev| {
                dev.allocations
                    .get_mut(&out_addr)
                    .into_iter()
                    .for_each(|out_buf| {
                        for (dst_b, &src_b) in out_buf.iter_mut().zip(packed.iter()) {
                            *dst_b = src_b;
                        }
                    });
            });
        }
        drop(guard);
        Ok(())
    }
}

/// Coverage tests for medium-sized (`256..262_144` element) 32-bit `Select` fast-path evaluation.
#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod control_flow_rng_fft_cov_tests {
    #[allow(clippy::wildcard_imports)]
    use super::*;

    /// Verifies synchronous 32-bit `Select` evaluation when `256 <= n < 262_144`.
    #[test]
    fn test_eval_select_32bit_medium_synchronous_range() {
        let count = 256_usize;
        let mut cond = vec![0_u8; count];
        for (idx, slot) in cond.iter_mut().enumerate() {
            *slot = u8::from(idx % 2 == 0);
        }
        let t_word = 3.5_f32.to_le_bytes();
        let f_word = (-1.25_f32).to_le_bytes();
        let mut raw_t = Vec::with_capacity(count * 4);
        let mut raw_f = Vec::with_capacity(count * 4);
        for _ in 0..count {
            raw_t.extend_from_slice(&t_word);
            raw_f.extend_from_slice(&f_word);
        }
        let out = SimulatedTpuHal::eval_select_or_clamp(
            TpuOpCode::Select,
            ElementType::F32,
            &[&cond, &raw_t, &raw_f],
        );
        assert_eq!(out.len(), count * 4);
        assert_eq!(out.get(0..4), Some(t_word.as_slice()));
        assert_eq!(out.get(4..8), Some(f_word.as_slice()));
    }
}
