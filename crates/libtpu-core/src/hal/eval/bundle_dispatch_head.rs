//! Primary [`SimulatedTpuHal::eval_bundle_with_attrs`] dispatcher (`FlashAttention`..`DotGeneral`).
#![allow(clippy::needless_return)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

impl SimulatedTpuHal {
    /// Evaluates a single [`crate::compiler::TpuInstructionBundle`] with its [`crate::compiler::InstructionAttrs`].
    ///
    /// # Arguments
    ///
    /// * `bundle` - Lowered [`crate::compiler::TpuInstructionBundle`].
    /// * `default_elem_type` - Default [`ElementType`] if not overridden by `bundle.attrs`.
    /// * `operands` - Slice of operand byte slices.
    #[allow(clippy::too_many_lines, clippy::or_fun_call)]
    pub(crate) fn eval_bundle_with_attrs(
        bundle: &crate::compiler::TpuInstructionBundle,
        default_elem_type: ElementType,
        operands: &[&[u8]],
    ) -> Vec<u8> {
        let out_elem_type = bundle
            .attrs
            .output_shape
            .as_ref()
            .map_or(default_elem_type, |s| s.element_type);
        let in_elem_type = bundle
            .attrs
            .input_shapes
            .first()
            .map_or(out_elem_type, |s| s.element_type);
        let b0 = operands.first().copied().unwrap_or(&[]);

        match bundle.opcode {
            TpuOpCode::FlashAttentionFused => {
                if let Some(ref fa) = bundle.attrs.flash_attention {
                    let q_et = bundle
                        .attrs
                        .input_shapes
                        .first()
                        .map_or(in_elem_type, |s| s.element_type);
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
                    let b1 = operands.get(1).copied().unwrap_or(&[]);
                    let b2 = operands.get(2).copied().unwrap_or(&[]);
                    let mask_opt = operands.get(3).copied().map(|mb| {
                        let mdims = bundle
                            .attrs
                            .input_shapes
                            .get(3)
                            .map_or(&[][..], |s| s.dims.as_slice());
                        (mb, mdims)
                    });
                    return emulator::eval_flash_attention_fused_bytes_with_slice_and_precision(
                        fa,
                        q_et,
                        b0,
                        k_et,
                        b1,
                        v_et,
                        b2,
                        mask_opt,
                        out_elem_type,
                        &bundle.attrs.slice_starts,
                        &bundle.attrs.slice_limits,
                        bundle.attrs.precision_mode,
                    );
                }
                return b0.to_vec();
            }
            TpuOpCode::SlicedDiagonalDot => {
                if let Some(ref sd) = bundle.attrs.sliced_diagonal_dot {
                    let lhs_et = bundle
                        .attrs
                        .input_shapes
                        .first()
                        .map_or(in_elem_type, |s| s.element_type);
                    let rhs_et = bundle
                        .attrs
                        .input_shapes
                        .get(1)
                        .map_or(lhs_et, |s| s.element_type);
                    let b1 = operands.get(1).copied().unwrap_or(&[]);
                    return emulator::eval_sliced_diagonal_dot_bytes(
                        sd,
                        lhs_et,
                        b0,
                        rhs_et,
                        b1,
                        bundle.attrs.precision_mode,
                        out_elem_type,
                    );
                }
                return b0.to_vec();
            }
            TpuOpCode::SparseCoreEmbeddingUpdateFused => {
                if let Some(ref sc_attr) = bundle.attrs.sparsecore_embedding_update {
                    let idx_et = bundle
                        .attrs
                        .input_shapes
                        .get(1)
                        .map_or(ElementType::S32, |s| s.element_type);
                    let probe_et = bundle
                        .attrs
                        .input_shapes
                        .get(3)
                        .map_or(idx_et, |s| s.element_type);
                    return Self::eval_sparsecore_embedding_update_checked(
                        sc_attr,
                        in_elem_type,
                        idx_et,
                        probe_et,
                        operands,
                        bundle.attrs.reduce_op_kind,
                    )
                    .unwrap_or_else(|_| b0.to_vec());
                }
                return b0.to_vec();
            }
            TpuOpCode::Threefry2x32Fused => {
                return Self::eval_threefry2x32_fused_bundle(bundle, operands);
            }
            TpuOpCode::FusedElementwise => {
                if let Some(ref dag) = bundle.attrs.fused_dag {
                    let elem_types: SmallVec<[ElementType; 8]> = (0..operands.len())
                        .map(|idx| {
                            bundle
                                .attrs
                                .input_shapes
                                .get(idx)
                                .map_or(out_elem_type, |s| s.element_type)
                        })
                        .collect();
                    return Self::eval_fused_dag_over_raw_slices(
                        dag,
                        operands,
                        &elem_types,
                        out_elem_type,
                    );
                }
                return b0.to_vec();
            }
            TpuOpCode::DiagonalExtract => {
                let in_sh = bundle.attrs.input_shapes.first();
                let rows = in_sh
                    .and_then(|s| s.dims.first().copied())
                    .and_then(|d| usize::try_from(d).ok())
                    .unwrap_or(1);
                let cols = in_sh
                    .and_then(|s| s.dims.get(1).copied())
                    .and_then(|d| usize::try_from(d).ok())
                    .unwrap_or(rows)
                    .max(1);
                let diag_len = rows.min(cols);
                let vals = in_elem_type.unpack_to_f64_vec(b0);
                let out_vals: Vec<f64> = (0..diag_len)
                    .map(|i| vals.get(i * cols + i).copied().unwrap_or(0.0))
                    .collect();
                return out_elem_type.pack_from_f64_slice(&out_vals);
            }
            TpuOpCode::TraceSum => {
                let in_sh = bundle.attrs.input_shapes.first();
                let rows = in_sh
                    .and_then(|s| s.dims.first().copied())
                    .and_then(|d| usize::try_from(d).ok())
                    .unwrap_or(1);
                let cols = in_sh
                    .and_then(|s| s.dims.get(1).copied())
                    .and_then(|d| usize::try_from(d).ok())
                    .unwrap_or(rows)
                    .max(1);
                let diag_len = rows.min(cols);
                let vals = in_elem_type.unpack_to_f64_vec(b0);
                let sum: f64 = (0..diag_len)
                    .map(|i| vals.get(i * cols + i).copied().unwrap_or(0.0))
                    .sum();
                return out_elem_type.pack_from_f64_slice(&[sum]);
            }
            TpuOpCode::OuterProductF32 => {
                let b1 = operands.get(1).copied().unwrap_or(&[]);
                let lhs = in_elem_type.unpack_to_f64_vec(b0);
                let rhs = in_elem_type.unpack_to_f64_vec(b1);
                let mut out_vals = Vec::with_capacity(lhs.len().saturating_mul(rhs.len()));
                for &x in &lhs {
                    for &y in &rhs {
                        out_vals.push(x * y);
                    }
                }
                return out_elem_type.pack_from_f64_slice(&out_vals);
            }
            TpuOpCode::Constant => {
                let c_payload = bundle.attrs.constant_payload();
                if !c_payload.is_empty() {
                    return Self::copy_bytes_into_recycled_hbm_slab(c_payload, c_payload.len());
                }
                return vec![0_u8; 16];
            }
            TpuOpCode::Reshape | TpuOpCode::Identity => {
                return Self::copy_bytes_into_recycled_hbm_slab(b0, b0.len());
            }
            TpuOpCode::BitcastConvert => {
                let target_bytes = bundle
                    .attrs
                    .output_shape
                    .as_ref()
                    .map_or(b0.len(), |s| s.unpadded_byte_size().0.max(1));
                return Self::copy_bytes_into_recycled_hbm_slab(b0, target_bytes);
            }
            TpuOpCode::Convert => {
                if let Some(fast) =
                    emulator::try_convert_fast_float_bytes(in_elem_type, out_elem_type, b0)
                {
                    return fast;
                }
                if u8::from(in_elem_type.is_integer()) & u8::from(out_elem_type.is_integer()) != 0 {
                    let ints = in_elem_type.unpack_to_i128_vec(b0);
                    return out_elem_type.pack_from_i128_slice(&ints);
                }
                let vals = in_elem_type.unpack_to_f64_vec(b0);
                return out_elem_type.pack_from_f64_slice(&vals);
            }
            TpuOpCode::Transpose => {
                let in_sh = bundle.attrs.input_shapes.first().cloned().unwrap_or(Shape {
                    element_type: in_elem_type,
                    dims: vec![2, 2],
                    dynamic_dims: vec![false; 2],
                    layout: MemoryLayout::default_tpu_tiled(2),
                });
                let perm = if bundle.attrs.permutation.len() == in_sh.rank() {
                    bundle.attrs.permutation.clone()
                } else {
                    (0..in_sh.rank()).rev().collect()
                };
                if in_elem_type == out_elem_type {
                    let eb = in_elem_type.byte_size();
                    if let [d0, d1] = *in_sh.dims.as_slice()
                        && perm == [1, 0]
                        && matches!(eb, 1 | 2 | 4 | 8)
                    {
                        let rows = usize::try_from(d0).unwrap_or(0);
                        let cols = usize::try_from(d1).unwrap_or(0);
                        if let Some(fast_2d) =
                            emulator::transpose_2d_fixed_elem_bytes(b0, rows, cols, eb)
                        {
                            return fast_2d;
                        }
                    }
                    let is_sub_byte = matches!(
                        in_elem_type,
                        ElementType::S2
                            | ElementType::U2
                            | ElementType::S4
                            | ElementType::U4
                            | ElementType::F4E2M1Fn
                    );
                    if !is_sub_byte && eb > 0 {
                        let out_sh = in_sh.transpose(&perm).unwrap_or_else(|_| in_sh.clone());
                        let total_elems = out_sh.element_count();
                        let avail_elems = b0.len() / eb;
                        let count = total_elems.min(avail_elems);
                        if count > 0 && count == total_elems {
                            let rank = in_sh.rank();
                            let in_exts: SmallVec<[usize; 8]> = in_sh
                                .dims
                                .iter()
                                .map(|&d| usize::try_from(d).unwrap_or(0))
                                .collect();
                            let out_exts: SmallVec<[usize; 8]> = out_sh
                                .dims
                                .iter()
                                .map(|&d| usize::try_from(d).unwrap_or(0))
                                .collect();
                            let mut in_strides: SmallVec<[usize; 8]> = smallvec::smallvec![1; rank];
                            for ax in (0..rank.saturating_sub(1)).rev() {
                                let next_st = in_strides.get(ax + 1).copied().unwrap_or(1);
                                let next_ext = in_exts.get(ax + 1).copied().unwrap_or(1);
                                let mut fallback_st = 0_usize;
                                *in_strides.get_mut(ax).unwrap_or(&mut fallback_st) =
                                    next_st.saturating_mul(next_ext);
                            }
                            let perm_in_strides: SmallVec<[usize; 8]> = perm
                                .iter()
                                .map(|&src_ax| in_strides.get(src_ax).copied().unwrap_or(0))
                                .collect();
                            let mut out = vec![0_u8; count.saturating_mul(eb)];
                            let mut coords: SmallVec<[usize; 8]> = smallvec::smallvec![0; rank];
                            let mut src_lin = 0_usize;
                            for dst_idx in 0..count {
                                let s_off = src_lin * eb;
                                let d_off = dst_idx * eb;
                                if let (Some(sb), Some(db)) =
                                    (b0.get(s_off..s_off + eb), out.get_mut(d_off..d_off + eb))
                                {
                                    db.copy_from_slice(sb);
                                }
                                for ax in (0..rank).rev() {
                                    let p_st = perm_in_strides.get(ax).copied().unwrap_or(0);
                                    let ext = out_exts.get(ax).copied().unwrap_or(1);
                                    let mut fallback_c = 0_usize;
                                    let c_slot = coords.get_mut(ax).unwrap_or(&mut fallback_c);
                                    *c_slot += 1;
                                    src_lin += p_st;
                                    if *c_slot < ext {
                                        break;
                                    }
                                    *c_slot = 0;
                                    src_lin = src_lin.saturating_sub(ext.saturating_mul(p_st));
                                }
                            }
                            return out;
                        }
                    }
                }
                let out_sh = in_sh.transpose(&perm).unwrap_or(in_sh.clone());
                let vals_i128 = in_elem_type.unpack_to_i128_vec(b0);
                let vals_f64 = in_elem_type.unpack_to_f64_vec(b0);
                let count = out_sh.element_count().min(vals_f64.len());
                let mut src_indices = Vec::with_capacity(count);
                for dst_idx in 0..count {
                    let dst_coords = out_sh.linear_to_coords(dst_idx);
                    let mut src_coords = vec![0_usize; in_sh.rank()];
                    for (src_axis, slot) in src_coords.iter_mut().enumerate() {
                        let dst_axis = perm.iter().position(|&p| p == src_axis).unwrap_or(src_axis);
                        *slot = dst_coords.get(dst_axis).copied().unwrap_or(0);
                    }
                    src_indices.push(in_sh.coords_to_linear(&src_coords).unwrap_or(0));
                }
                if out_elem_type.is_integer() {
                    let out_ints: Vec<i128> = src_indices
                        .iter()
                        .map(|&si| vals_i128.get(si).copied().unwrap_or(0))
                        .collect();
                    return out_elem_type.pack_from_i128_slice(&out_ints);
                }
                let out_vals: Vec<f64> = src_indices
                    .iter()
                    .map(|&si| vals_f64.get(si).copied().unwrap_or(0.0))
                    .collect();
                return out_elem_type.pack_from_f64_slice(&out_vals);
            }
            TpuOpCode::BroadcastInDim => {
                let out_sh = bundle.attrs.output_shape.clone().unwrap_or(Shape {
                    element_type: out_elem_type,
                    dims: vec![4],
                    dynamic_dims: vec![false],
                    layout: MemoryLayout::default_tpu_tiled(1),
                });
                let in_sh = bundle
                    .attrs
                    .input_shapes
                    .first()
                    .cloned()
                    .unwrap_or_else(|| out_sh.clone());
                let out_count = out_sh.element_count();
                let out_rank = out_sh.rank();
                let in_rank = in_sh.rank();

                // Precompute row-major source element strides and destination extents in inline SmallVecs.
                let out_exts: SmallVec<[usize; 8]> = out_sh
                    .dims
                    .iter()
                    .map(|&d| usize::try_from(d).unwrap_or(1).max(1))
                    .collect();
                let in_exts: SmallVec<[usize; 8]> = in_sh
                    .dims
                    .iter()
                    .map(|&d| usize::try_from(d).unwrap_or(1).max(1))
                    .collect();
                let mut in_strides: SmallVec<[usize; 8]> = smallvec::smallvec![1_usize; in_rank];
                for ax in (0..in_rank.saturating_sub(1)).rev() {
                    let next_s = in_strides.get(ax + 1).copied().unwrap_or(1);
                    let next_e = in_exts.get(ax + 1).copied().unwrap_or(1);
                    for slot in in_strides.iter_mut().skip(ax).take(1) {
                        *slot = next_s.saturating_mul(next_e);
                    }
                }

                // Fast zero-allocation odometer path when every mapped source axis either has extent 1
                // or matches its destination axis extent (100% of legal StableHLO/HLO `BroadcastInDim`).
                let mut dst_src_strides: SmallVec<[usize; 8]> =
                    smallvec::smallvec![0_usize; out_rank];
                let mut standard_bcast = true;
                for src_ax in 0..in_rank {
                    let dst_ax = bundle
                        .attrs
                        .broadcast_dims
                        .get(src_ax)
                        .copied()
                        .unwrap_or(src_ax);
                    let s_ext = in_exts.get(src_ax).copied().unwrap_or(1);
                    let d_ext = out_exts.get(dst_ax).copied().unwrap_or(0);
                    if dst_ax >= out_rank || (s_ext != 1 && s_ext != d_ext) {
                        standard_bcast = false;
                        break;
                    }
                    if s_ext > 1 {
                        let add_s = in_strides.get(src_ax).copied().unwrap_or(0);
                        for ds in dst_src_strides.iter_mut().skip(dst_ax).take(1) {
                            *ds = ds.saturating_add(add_s);
                        }
                    }
                }

                let elem_bw = in_elem_type.byte_size();
                if standard_bcast
                    && in_elem_type == out_elem_type
                    && !matches!(in_elem_type, ElementType::S4 | ElementType::U4)
                    && b0.len() >= in_sh.element_count().saturating_mul(elem_bw)
                {
                    let in_elems = in_sh.element_count();
                    let mut monotonic_nonunit = true;
                    let mut prev_dst: Option<usize> = None;
                    for src_ax in 0..in_rank {
                        if in_exts.get(src_ax).copied().unwrap_or(1) > 1 {
                            let dst_ax = bundle
                                .attrs
                                .broadcast_dims
                                .get(src_ax)
                                .copied()
                                .unwrap_or(src_ax);
                            if prev_dst.is_some_and(|p| dst_ax <= p) {
                                monotonic_nonunit = false;
                                break;
                            }
                            prev_dst = Some(dst_ax);
                        }
                    }
                    if in_elems == out_count && monotonic_nonunit {
                        return Self::copy_bytes_into_recycled_hbm_slab(
                            b0,
                            out_count.saturating_mul(elem_bw),
                        );
                    }
                    let mut out_bytes =
                        take_large_hbm_slab_for_overwrite(out_count.saturating_mul(elem_bw));
                    if in_elems == 1 {
                        let pat = b0.get(..elem_bw).unwrap_or(&[]);
                        if out_count >= 262_144 {
                            let out_addr = out_bytes.as_mut_ptr() as usize;
                            active_gemm_worker_pool().execute_parallel_items(
                                out_count,
                                65_536,
                                |start, cnt| {
                                    let len = cnt.min(out_count.saturating_sub(start));
                                    // SAFETY: Disjoint `[start*elem_bw .. (start+len)*elem_bw)` slices of `out_bytes`.
                                    let dst = unsafe {
                                        std::slice::from_raw_parts_mut(
                                            (out_addr as *mut u8).add(start * elem_bw),
                                            len * elem_bw,
                                        )
                                    };
                                    for slot in dst.chunks_exact_mut(elem_bw) {
                                        slot.copy_from_slice(pat);
                                    }
                                },
                            );
                        } else {
                            for slot in out_bytes.chunks_exact_mut(elem_bw) {
                                slot.copy_from_slice(pat);
                            }
                        }
                        return out_bytes;
                    }
                    if monotonic_nonunit && elem_bw > 0 {
                        let mut bcast_runs: SmallVec<[(usize, bool); 8]> = SmallVec::new();
                        for dst_ax in 0..out_rank {
                            let ext = out_exts.get(dst_ax).copied().unwrap_or(1);
                            if ext > 1 {
                                let is_bcast =
                                    dst_src_strides.get(dst_ax).copied().unwrap_or(0) == 0;
                                if let Some(last) = bcast_runs.last_mut()
                                    && last.1 == is_bcast
                                {
                                    last.0 = last.0.saturating_mul(ext);
                                } else {
                                    bcast_runs.push((ext, is_bcast));
                                }
                            }
                        }
                        let tri_opt = match *bcast_runs.as_slice() {
                            [(outer, false), (repeat, true)] => Some((outer, repeat, 1_usize)),
                            [(repeat, true), (inner, false)] => Some((1_usize, repeat, inner)),
                            [(outer, false), (repeat, true), (inner, false)] => {
                                Some((outer, repeat, inner))
                            }
                            _ => None,
                        };
                        if let Some((outer, repeat, inner)) = tri_opt {
                            let inner_bw = inner.saturating_mul(elem_bw);
                            let total_blocks = outer.saturating_mul(repeat);
                            if inner == 1 {
                                if out_count >= 262_144 && outer >= 16 {
                                    let out_addr = out_bytes.as_mut_ptr() as usize;
                                    let row_bw = repeat.saturating_mul(elem_bw);
                                    active_gemm_worker_pool().execute_parallel_items(
                                        outer,
                                        64,
                                        |o_start, o_cnt| {
                                            let o_len = o_cnt.min(outer.saturating_sub(o_start));
                                            for rel_o in 0..o_len {
                                                let o = o_start + rel_o;
                                                let pat = b0
                                                    .get(o * elem_bw..(o + 1) * elem_bw)
                                                    .unwrap_or(&[]);
                                                // SAFETY: Disjoint `[o * row_bw .. (o + 1) * row_bw)` rows of `out_bytes`.
                                                let dst = unsafe {
                                                    std::slice::from_raw_parts_mut(
                                                        (out_addr as *mut u8).add(o * row_bw),
                                                        row_bw,
                                                    )
                                                };
                                                for slot in dst.chunks_exact_mut(elem_bw) {
                                                    slot.copy_from_slice(pat);
                                                }
                                            }
                                        },
                                    );
                                } else {
                                    let row_bw = repeat.saturating_mul(elem_bw);
                                    for (o, dst_row) in
                                        out_bytes.chunks_exact_mut(row_bw).enumerate()
                                    {
                                        let pat =
                                            b0.get(o * elem_bw..(o + 1) * elem_bw).unwrap_or(&[]);
                                        for slot in dst_row.chunks_exact_mut(elem_bw) {
                                            slot.copy_from_slice(pat);
                                        }
                                    }
                                }
                            } else if out_count >= 262_144 && total_blocks >= 4 {
                                let out_addr = out_bytes.as_mut_ptr() as usize;
                                active_gemm_worker_pool().execute_parallel_items(
                                    total_blocks,
                                    1,
                                    |blk_start, blk_cnt| {
                                        let blk_len =
                                            blk_cnt.min(total_blocks.saturating_sub(blk_start));
                                        for rel_b in 0..blk_len {
                                            let blk = blk_start + rel_b;
                                            let o = blk / repeat;
                                            let src_blk = b0
                                                .get(o * inner_bw..(o + 1) * inner_bw)
                                                .unwrap_or(&[]);
                                            // SAFETY: Disjoint `[blk * inner_bw .. (blk + 1) * inner_bw)` blocks of `out_bytes`.
                                            let dst_blk = unsafe {
                                                std::slice::from_raw_parts_mut(
                                                    (out_addr as *mut u8).add(blk * inner_bw),
                                                    src_blk.len(),
                                                )
                                            };
                                            dst_blk.copy_from_slice(src_blk);
                                        }
                                    },
                                );
                            } else {
                                for (blk, dst_blk) in
                                    out_bytes.chunks_exact_mut(inner_bw).enumerate()
                                {
                                    let o = blk / repeat;
                                    let src_blk =
                                        b0.get(o * inner_bw..(o + 1) * inner_bw).unwrap_or(&[]);
                                    dst_blk.copy_from_slice(src_blk);
                                }
                            }
                            return out_bytes;
                        }
                    }
                    let mut coords: SmallVec<[usize; 8]> = smallvec::smallvec![0_usize; out_rank];
                    let mut src_idx = 0_usize;
                    for dst_idx in 0..out_count {
                        let s_off = src_idx * elem_bw;
                        let d_off = dst_idx * elem_bw;
                        let src_sl = b0.get(s_off..s_off + elem_bw).unwrap_or(&[]);
                        out_bytes
                            .get_mut(d_off..d_off + src_sl.len())
                            .unwrap_or(&mut [])
                            .copy_from_slice(src_sl);
                        'ax_loop: for ax in (0..out_rank).rev() {
                            let step = dst_src_strides.get(ax).copied().unwrap_or(0);
                            let ext = out_exts.get(ax).copied().unwrap_or(1);
                            for c in coords.iter_mut().skip(ax).take(1) {
                                *c += 1;
                                if *c < ext {
                                    src_idx = src_idx.saturating_add(step);
                                    break 'ax_loop;
                                }
                                *c = 0;
                                src_idx = src_idx.saturating_sub(step.saturating_mul(ext - 1));
                            }
                        }
                    }
                    return out_bytes;
                }

                let mut src_indices = Vec::with_capacity(out_count);
                let mut dst_coords: SmallVec<[usize; 8]> = smallvec::smallvec![0_usize; out_rank];
                let mut src_coords: SmallVec<[usize; 8]> = smallvec::smallvec![0_usize; in_rank];
                for _ in 0..out_count {
                    for (src_axis, slot) in src_coords.iter_mut().enumerate() {
                        let dst_axis = bundle
                            .attrs
                            .broadcast_dims
                            .get(src_axis)
                            .copied()
                            .unwrap_or(src_axis);
                        let src_ext = in_exts.get(src_axis).copied().unwrap_or(1);
                        let dc = dst_coords.get(dst_axis).copied().unwrap_or(0);
                        *slot = dc % src_ext;
                    }
                    src_indices.push(in_sh.coords_to_linear(&src_coords).unwrap_or(0));
                    'dst_ax: for ax in (0..out_rank).rev() {
                        let ext = out_exts.get(ax).copied().unwrap_or(1);
                        for c in dst_coords.iter_mut().skip(ax).take(1) {
                            *c += 1;
                            if *c < ext {
                                break 'dst_ax;
                            }
                            *c = 0;
                        }
                    }
                }
                if out_elem_type.is_integer() {
                    let vals_i128 = in_elem_type.unpack_to_i128_vec(b0);
                    let out_ints: Vec<i128> = src_indices
                        .iter()
                        .map(|&si| vals_i128.get(si).copied().unwrap_or(0))
                        .collect();
                    return out_elem_type.pack_from_i128_slice(&out_ints);
                }
                let vals = in_elem_type.unpack_to_f64_vec(b0);
                let out_vals: Vec<f64> = src_indices
                    .iter()
                    .map(|&si| vals.get(si).copied().unwrap_or(0.0))
                    .collect();
                return out_elem_type.pack_from_f64_slice(&out_vals);
            }
            TpuOpCode::Slice => {
                if bundle.attrs.slice_starts.is_empty() {
                    return Self::copy_bytes_into_recycled_hbm_slab(b0, b0.len());
                }
                let in_sh = bundle.attrs.input_shapes.first().cloned().unwrap_or(Shape {
                    element_type: in_elem_type,
                    dims: vec![4],
                    dynamic_dims: vec![false],
                    layout: MemoryLayout::default_tpu_tiled(1),
                });
                if let Some(fast_bytes) = Self::try_eval_strided_byte_slice(
                    in_elem_type,
                    out_elem_type,
                    &in_sh,
                    b0,
                    &bundle.attrs,
                ) {
                    return fast_bytes;
                }
                let vals_i128 = in_elem_type.unpack_to_i128_vec(b0);
                let vals = in_elem_type.unpack_to_f64_vec(b0);
                let mut kept_indices = Vec::new();
                let in_count = in_sh.element_count().min(vals.len());
                for idx in 0..in_count {
                    let coords = in_sh.linear_to_coords(idx);
                    let mut keep = true;
                    for (axis, &c) in coords.iter().enumerate() {
                        let st = bundle.attrs.slice_starts.get(axis).copied().unwrap_or(0);
                        let lim = bundle
                            .attrs
                            .slice_limits
                            .get(axis)
                            .copied()
                            .unwrap_or(usize::MAX);
                        let stride = bundle
                            .attrs
                            .slice_strides
                            .get(axis)
                            .copied()
                            .unwrap_or(1)
                            .max(1);
                        if c < st || c >= lim || (c - st) % stride != 0 {
                            keep = false;
                            break;
                        }
                    }
                    if keep {
                        kept_indices.push(idx);
                    }
                }
                if out_elem_type.is_integer() {
                    let out_ints: Vec<i128> = kept_indices
                        .iter()
                        .map(|&idx| vals_i128.get(idx).copied().unwrap_or(0))
                        .collect();
                    return out_elem_type.pack_from_i128_slice(&out_ints);
                }
                let out_vals: Vec<f64> = kept_indices
                    .iter()
                    .map(|&idx| vals.get(idx).copied().unwrap_or(0.0))
                    .collect();
                return out_elem_type.pack_from_f64_slice(&out_vals);
            }
            TpuOpCode::DotGeneralF32 => {
                let b1 = operands.get(1).copied().unwrap_or(&[]);
                let rhs_et = bundle
                    .attrs
                    .input_shapes
                    .get(1)
                    .map_or(in_elem_type, |s| s.element_type);
                if let Some(dual_bwd) = bundle.attrs.dual_gemm_backward
                    && let [sh0, sh1, ..] = bundle.attrs.input_shapes.as_slice()
                    && sh0.dims.len() == 2
                    && sh1.dims.len() == 2
                {
                    let (x_f32, dy_f32, w_f32, m_tok, k_in, n_out) = match dual_bwd.kind {
                        crate::types::DualGemmBackwardKind::QkvTripleGradSharedNormX => {
                            let m = usize::try_from(sh0.dims.first().copied().unwrap_or(1))
                                .unwrap_or(1);
                            let k =
                                usize::try_from(sh0.dims.get(1).copied().unwrap_or(1)).unwrap_or(1);
                            let n =
                                usize::try_from(sh1.dims.get(1).copied().unwrap_or(1)).unwrap_or(1);
                            (
                                emulator::unpack_bytes_to_f32(in_elem_type, b0),
                                emulator::unpack_bytes_to_f32(rhs_et, b1),
                                Vec::new(),
                                m,
                                k,
                                n,
                            )
                        }
                        crate::types::DualGemmBackwardKind::InputAndWeightGradSharedDy
                        | crate::types::DualGemmBackwardKind::SwiGluGateUpDualGrad => {
                            let b2 = operands.get(2).copied().unwrap_or(b0);
                            let x_et = bundle
                                .attrs
                                .input_shapes
                                .get(2)
                                .map_or(in_elem_type, |s| s.element_type);
                            let m = usize::try_from(sh0.dims.first().copied().unwrap_or(1))
                                .unwrap_or(1);
                            let n =
                                usize::try_from(sh0.dims.get(1).copied().unwrap_or(1)).unwrap_or(1);
                            let k = usize::try_from(sh1.dims.first().copied().unwrap_or(1))
                                .unwrap_or(1);
                            (
                                emulator::unpack_bytes_to_f32(x_et, b2),
                                emulator::unpack_bytes_to_f32(in_elem_type, b0),
                                emulator::unpack_bytes_to_f32(rhs_et, b1),
                                m,
                                k,
                                n,
                            )
                        }
                    };
                    if let Ok((dx, dw)) = emulator::tiled_gemm::execute_fused_dual_backward_gemm_f32(
                        dual_bwd.kind,
                        &x_f32,
                        &dy_f32,
                        &w_f32,
                        m_tok,
                        k_in,
                        n_out,
                        0,
                        0,
                    ) {
                        let primary = if dual_bwd.kind
                            == crate::types::DualGemmBackwardKind::QkvTripleGradSharedNormX
                        {
                            &dw
                        } else {
                            &dx
                        };
                        return emulator::pack_f32_to_bytes(out_elem_type, primary);
                    }
                }
                if let Some(mx_dot) = bundle.attrs.ironwood_mx_dot
                    && let [l_pay, l_sc, r_pay, r_sc, ..] = operands
                {
                    let rhs_n_major = bundle
                        .attrs
                        .input_shapes
                        .get(3)
                        .and_then(|s| s.dims.first().copied())
                        .is_some_and(|d0| {
                            let k_blks = mx_dot.inner_k / mx_dot.block_size.as_usize();
                            usize::try_from(d0).unwrap_or(0) == mx_dot.cols_n
                                && mx_dot.cols_n != k_blks
                        });
                    if let Ok(mx_f32) = emulator::eval_ironwood_mx_block_scaled_gemm_with_isa(
                        mx_dot.lhs_payload_dtype,
                        l_pay,
                        l_sc,
                        mx_dot.rhs_payload_dtype,
                        r_pay,
                        r_sc,
                        rhs_n_major,
                        mx_dot.block_size,
                        mx_dot.rows_m,
                        mx_dot.inner_k,
                        mx_dot.cols_n,
                        None,
                    ) {
                        return emulator::pack_f32_to_bytes(out_elem_type, &mx_f32);
                    }
                }
                let gemm_bytes = if bundle.attrs.dot_fp8_quantize.any()
                    && bundle.attrs.dot_lhs_batch_dims.is_empty()
                    && bundle.attrs.dot_rhs_batch_dims.is_empty()
                    && matches!(bundle.attrs.dot_lhs_contracting_dims.as_slice(), [] | [1])
                    && matches!(bundle.attrs.dot_rhs_contracting_dims.as_slice(), [] | [0])
                    && let [l_sh, r_sh, ..] = bundle.attrs.input_shapes.as_slice()
                    && let ([m_i, k_i], [_, n_i]) = (l_sh.dims.as_slice(), r_sh.dims.as_slice())
                {
                    let m = usize::try_from(*m_i).unwrap_or(0);
                    let k = usize::try_from(*k_i).unwrap_or(0);
                    let n = usize::try_from(*n_i).unwrap_or(0);
                    let f32_out = emulator::eval_batched_gemm_bytes_with_fp8_fusion(
                        in_elem_type,
                        b0,
                        bundle.attrs.dot_fp8_quantize.lhs(),
                        rhs_et,
                        b1,
                        bundle.attrs.dot_fp8_quantize.rhs(),
                        1,
                        m,
                        k,
                        n,
                        bundle.attrs.precision_mode,
                    );
                    emulator::pack_f32_to_bytes(out_elem_type, &f32_out)
                } else {
                    emulator::tiled_gemm::eval_dot_general_bytes_fast(
                        in_elem_type,
                        out_elem_type,
                        b0,
                        b1,
                        &bundle.attrs,
                    )
                    .unwrap_or_else(|| {
                        let v0 = in_elem_type.unpack_to_f64_vec(b0);
                        let v1 = rhs_et.unpack_to_f64_vec(b1);
                        Self::eval_dot_general(out_elem_type, &v0, &v1, &bundle.attrs)
                    })
                };
                if let Some(ref dag) = bundle.attrs.fused_dag
                    && out_elem_type == ElementType::F32
                {
                    let extra_ops = operands.get(2..).unwrap_or(&[]);
                    let mut raw_ops: SmallVec<[&[u8]; 8]> =
                        SmallVec::with_capacity(1 + extra_ops.len());
                    let mut elem_types: SmallVec<[ElementType; 8]> =
                        SmallVec::with_capacity(1 + extra_ops.len());
                    raw_ops.push(gemm_bytes.as_slice());
                    elem_types.push(ElementType::F32);
                    for (e_idx, &raw) in extra_ops.iter().enumerate() {
                        raw_ops.push(raw);
                        elem_types.push(
                            bundle
                                .attrs
                                .input_shapes
                                .get(2 + e_idx)
                                .map_or(ElementType::F32, |s| s.element_type),
                        );
                    }
                    let out_bytes = Self::eval_fused_dag_over_raw_slices(
                        dag,
                        &raw_ops,
                        &elem_types,
                        ElementType::F32,
                    );
                    drop(raw_ops);
                    recycle_large_hbm_slab(gemm_bytes);
                    return out_bytes;
                }
                return gemm_bytes;
            }
            _ => {
                Self::eval_bundle_tail_with_attrs(bundle, out_elem_type, in_elem_type, operands, b0)
            }
        }
    }
}

/// Coverage tests for `BroadcastInDim` run-coalescing, zero-byte token, and parallel stripe fast-paths.
#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod bundle_dispatch_head_cov_tests {
    #[allow(clippy::wildcard_imports)]
    use super::*;
    use crate::compiler::TpuInstructionBundle;

    /// Builds a [`Shape`] with default TPU tiled layout.
    ///
    /// # Arguments
    ///
    /// * `element_type` - Tensor [`ElementType`].
    /// * `dims` - Dimension extents.
    fn make_shape(element_type: ElementType, dims: Vec<i64>) -> Shape {
        let rank = dims.len();
        Shape {
            element_type,
            dims,
            dynamic_dims: vec![false; rank],
            layout: MemoryLayout::default_tpu_tiled(rank),
        }
    }

    /// Evaluates a `BroadcastInDim` bundle for `(et, in_dims, out_dims, bcast_dims, payload)`.
    ///
    /// # Arguments
    ///
    /// * `et` - Tensor [`ElementType`].
    /// * `in_dims` - Source shape extents.
    /// * `out_dims` - Destination shape extents.
    /// * `bcast_dims` - `broadcast_dims` axis mapping.
    /// * `payload` - Raw input operand bytes.
    fn run_bcast(
        et: ElementType,
        in_dims: Vec<i64>,
        out_dims: Vec<i64>,
        bcast_dims: Vec<usize>,
        payload: &[u8],
    ) -> Vec<u8> {
        let bundle = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::BroadcastInDim,
            operand_slots: vec![0],
            output_slot: 1,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![make_shape(et, in_dims)],
                output_shape: Some(make_shape(et, out_dims)),
                broadcast_dims: bcast_dims,
                ..InstructionAttrs::default()
            },
        };
        SimulatedTpuHal::eval_bundle_with_attrs(&bundle, et, &[payload])
    }

    /// Exercises zero-width `Token`, unit dims, coalesced runs, non-triad odometer, and parallel `>= 262_144` broadcasts.
    #[test]
    fn test_broadcast_in_dim_fast_path_branches() {
        // 1. `elem_bw == 0` (`ElementType::Token`) skips `elem_bw > 0` triad fast-path cleanly.
        let tok_out = run_bcast(ElementType::Token, vec![2], vec![2, 2], vec![0], &[]);
        assert_eq!(tok_out.len(), 0);

        // 2. Unit destination axis (`ext == 1`), run coalescing (`last.1 == is_bcast`), and small `inner == 1`.
        let small_in = [10_u8, 20, 30, 40, 50, 60];
        let coalesced_out = run_bcast(
            ElementType::U8,
            vec![2, 3],
            vec![1, 2, 3, 4, 5],
            vec![1, 2],
            &small_in,
        );
        assert_eq!(coalesced_out.len(), 120);
        assert_eq!(coalesced_out.first().copied(), Some(10));
        assert_eq!(coalesced_out.get(20).copied(), Some(20));

        // 3. 4-run alternating broadcast (`tri_opt == None`) falls through to general odometer.
        let quad_out = run_bcast(
            ElementType::U8,
            vec![2, 2],
            vec![2, 2, 2, 2],
            vec![0, 2],
            &[1_u8, 2, 3, 4],
        );
        assert_eq!(quad_out.len(), 16);

        // 4. Large `inner == 1` (`out_count = 262_144`) with `outer < 16` (`8`) vs `outer >= 16` (`16`).
        let in_8 = [7_u8; 8];
        let out_outer_8 = run_bcast(ElementType::U8, vec![8], vec![8, 32_768], vec![0], &in_8);
        assert_eq!(out_outer_8.len(), 262_144);
        assert_eq!(out_outer_8.last().copied(), Some(7));

        let in_16 = [9_u8; 16];
        let out_outer_16 = run_bcast(ElementType::U8, vec![16], vec![16, 16_384], vec![0], &in_16);
        assert_eq!(out_outer_16.len(), 262_144);
        assert_eq!(out_outer_16.last().copied(), Some(9));

        // 5. Large `inner > 1` (`out_count = 262_144`) with `total_blocks < 4` (`2`) vs `total_blocks >= 4` (`8`).
        let in_128k = vec![5_u8; 131_072];
        let out_blk_2 = run_bcast(
            ElementType::U8,
            vec![131_072],
            vec![2, 131_072],
            vec![1],
            &in_128k,
        );
        assert_eq!(out_blk_2.len(), 262_144);
        assert_eq!(out_blk_2.last().copied(), Some(5));

        let in_64k = vec![11_u8; 65_536];
        let out_blk_8 = run_bcast(
            ElementType::U8,
            vec![2, 32_768],
            vec![2, 4, 32_768],
            vec![0, 2],
            &in_64k,
        );
        assert_eq!(out_blk_8.len(), 262_144);
        assert_eq!(out_blk_8.last().copied(), Some(11));
    }
}
