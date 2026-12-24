//! Multi-dimensional `Concatenate`, `Gather` (`GatherDimensionNumbers`), and `Scatter`.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

impl SimulatedTpuHal {
    /// Evaluates N-dimensional tensor concatenation (`stablehlo.concatenate`) along `attrs.concat_dim`.
    ///
    /// # Arguments
    ///
    /// * `out_elem_type` - Output [`ElementType`].
    /// * `in_elem_type` - Input [`ElementType`].
    /// * `operands` - Slice of operand byte buffers.
    /// * `attrs` - [`InstructionAttrs`] containing `concat_dim`, `input_shapes`, and `output_shape`.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn eval_concatenate_nd(
        out_elem_type: ElementType,
        in_elem_type: ElementType,
        operands: &[&[u8]],
        attrs: &InstructionAttrs,
    ) -> Vec<u8> {
        let default_sh = Shape {
            element_type: out_elem_type,
            dims: vec![2, 2],
            dynamic_dims: vec![false, false],
            layout: MemoryLayout::default_tpu_tiled(2),
        };
        let out_sh = attrs.output_shape.as_ref().unwrap_or(&default_sh);
        if out_sh.rank() == 0 {
            let mut flat = Vec::new();
            for &op_b in operands {
                flat.extend_from_slice(op_b);
            }
            return flat;
        }
        let axis = attrs.concat_dim.min(out_sh.rank().saturating_sub(1));
        let out_count = out_sh.element_count();
        let mut op_src_pairs = Vec::with_capacity(out_count);
        for dst_idx in 0..out_count {
            let mut coords = out_sh.linear_to_coords(dst_idx);
            let c_ax = coords.get(axis).copied().unwrap_or(0);
            let mut prefix_offset = 0_usize;
            let mut chosen_op = operands.len().saturating_sub(1);
            let mut local_c = 0_usize;
            for (op_idx, _) in operands.iter().enumerate() {
                let ext = attrs
                    .input_shapes
                    .get(op_idx)
                    .and_then(|s| s.dims.get(axis).copied())
                    .and_then(|d| usize::try_from(d).ok())
                    .unwrap_or(1)
                    .max(1);
                if c_ax < prefix_offset + ext {
                    chosen_op = op_idx;
                    local_c = c_ax - prefix_offset;
                    break;
                }
                prefix_offset += ext;
            }
            coords
                .get_mut(axis)
                .into_iter()
                .for_each(|slot| *slot = local_c);
            let src_idx = attrs
                .input_shapes
                .get(chosen_op)
                .and_then(|s| s.coords_to_linear(&coords).ok())
                .unwrap_or(local_c);
            op_src_pairs.push((chosen_op, src_idx));
        }
        if out_elem_type.is_integer() {
            let unpacked_ints: Vec<Vec<i128>> = operands
                .iter()
                .map(|b| in_elem_type.unpack_to_i128_vec(b))
                .collect();
            let out_ints: Vec<i128> = op_src_pairs
                .into_iter()
                .map(|(op_i, s_i)| {
                    unpacked_ints
                        .get(op_i)
                        .and_then(|v| v.get(s_i))
                        .copied()
                        .unwrap_or(0)
                })
                .collect();
            return out_elem_type.pack_from_i128_slice(&out_ints);
        }
        let unpacked_ops: Vec<Vec<f64>> = operands
            .iter()
            .map(|b| in_elem_type.unpack_to_f64_vec(b))
            .collect();
        let out_vals: Vec<f64> = op_src_pairs
            .into_iter()
            .map(|(op_i, s_i)| {
                unpacked_ops
                    .get(op_i)
                    .and_then(|v| v.get(s_i))
                    .copied()
                    .unwrap_or(0.0)
            })
            .collect();
        out_elem_type.pack_from_f64_slice(&out_vals)
    }

    /// Evaluates N-dimensional `stablehlo.dynamic_slice` with per-axis index clamping.
    ///
    /// # Arguments
    ///
    /// * `out_elem_type` - Output [`ElementType`].
    /// * `in_elem_type` - Input [`ElementType`].
    /// * `operands` - Operand byte buffers (`operands[0]` is base tensor, `operands[1..]` are start indices).
    /// * `attrs` - [`InstructionAttrs`] with `input_shapes`, `output_shape`, and `slice_limits`.
    #[must_use]
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    pub fn eval_dynamic_slice_nd(
        out_elem_type: ElementType,
        in_elem_type: ElementType,
        operands: &[&[u8]],
        attrs: &InstructionAttrs,
    ) -> Vec<u8> {
        let b0 = operands.first().copied().unwrap_or(&[]);
        let v0 = in_elem_type.unpack_to_f64_vec(b0);
        let mut raw_starts = Vec::new();
        for &op_bytes in operands.iter().skip(1) {
            for val in ElementType::S32.unpack_to_f64_vec(op_bytes) {
                raw_starts.push(val.max(0.0) as usize);
            }
        }
        let default_sh = Shape {
            element_type: in_elem_type,
            dims: vec![i64::try_from(v0.len().max(1)).unwrap_or(1)],
            dynamic_dims: vec![false],
            layout: MemoryLayout::default_tpu_tiled(1),
        };
        let in_sh = attrs.input_shapes.first().unwrap_or(&default_sh);
        let out_sh = attrs.output_shape.as_ref().unwrap_or(in_sh);
        let rank = in_sh.rank();
        let mut clamped_starts = Vec::with_capacity(rank);
        for axis in 0..rank {
            let in_ext = usize::try_from(in_sh.dims.get(axis).copied().unwrap_or(1)).unwrap_or(1);
            let out_ext = usize::try_from(out_sh.dims.get(axis).copied().unwrap_or(1))
                .unwrap_or(1)
                .min(in_ext);
            let max_start = in_ext.saturating_sub(out_ext);
            let st = raw_starts.get(axis).copied().unwrap_or(0).min(max_start);
            clamped_starts.push(st);
        }
        let out_count = out_sh.element_count();
        let mut out_vals = Vec::with_capacity(out_count);
        for dst_idx in 0..out_count {
            let mut coords = out_sh.linear_to_coords(dst_idx);
            for (axis, slot) in coords.iter_mut().enumerate() {
                *slot = slot.saturating_add(clamped_starts.get(axis).copied().unwrap_or(0));
            }
            let src_idx = in_sh.coords_to_linear(&coords).unwrap_or(0);
            out_vals.push(v0.get(src_idx).copied().unwrap_or(0.0));
        }
        out_elem_type.pack_from_f64_slice(&out_vals)
    }

    /// Evaluates N-dimensional `stablehlo.dynamic_update_slice` with per-axis index clamping.
    ///
    /// # Arguments
    ///
    /// * `out_elem_type` - Output [`ElementType`].
    /// * `in_elem_type` - Input [`ElementType`].
    /// * `operands` - Operand byte buffers (`operands[0]` is base, `operands[1]` is update, `operands[2..]` are start indices).
    /// * `attrs` - [`InstructionAttrs`] with `input_shapes` and `output_shape`.
    #[must_use]
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    pub fn eval_dynamic_update_slice_nd(
        out_elem_type: ElementType,
        in_elem_type: ElementType,
        operands: &[&[u8]],
        attrs: &InstructionAttrs,
    ) -> Vec<u8> {
        let mut dst = in_elem_type.unpack_to_f64_vec(operands.first().copied().unwrap_or(&[]));
        let upd = in_elem_type.unpack_to_f64_vec(operands.get(1).copied().unwrap_or(&[]));
        let mut raw_starts = Vec::new();
        for &op_bytes in operands.iter().skip(2) {
            for val in ElementType::S32.unpack_to_f64_vec(op_bytes) {
                raw_starts.push(val.max(0.0) as usize);
            }
        }
        let default_base_sh = Shape {
            element_type: in_elem_type,
            dims: vec![i64::try_from(dst.len().max(1)).unwrap_or(1)],
            dynamic_dims: vec![false],
            layout: MemoryLayout::default_tpu_tiled(1),
        };
        let default_upd_sh = Shape {
            element_type: in_elem_type,
            dims: vec![i64::try_from(upd.len().max(1)).unwrap_or(1)],
            dynamic_dims: vec![false],
            layout: MemoryLayout::default_tpu_tiled(1),
        };
        let base_sh = attrs.input_shapes.first().unwrap_or(&default_base_sh);
        let upd_sh = attrs.input_shapes.get(1).unwrap_or(&default_upd_sh);
        let rank = base_sh.rank();
        let mut clamped_starts = Vec::with_capacity(rank);
        for axis in 0..rank {
            let b_ext = usize::try_from(base_sh.dims.get(axis).copied().unwrap_or(1)).unwrap_or(1);
            let u_ext = usize::try_from(upd_sh.dims.get(axis).copied().unwrap_or(1))
                .unwrap_or(1)
                .min(b_ext);
            let st = raw_starts
                .get(axis)
                .copied()
                .unwrap_or(0)
                .min(b_ext.saturating_sub(u_ext));
            clamped_starts.push(st);
        }
        for (u_idx, &u_val) in upd.iter().enumerate().take(upd_sh.element_count()) {
            let mut coords = upd_sh.linear_to_coords(u_idx);
            for (axis, slot) in coords.iter_mut().enumerate() {
                *slot = slot.saturating_add(clamped_starts.get(axis).copied().unwrap_or(0));
            }
            let dst_idx = base_sh.coords_to_linear(&coords).unwrap_or(0);
            dst.get_mut(dst_idx)
                .into_iter()
                .for_each(|slot| *slot = u_val);
        }
        out_elem_type.pack_from_f64_slice(&dst)
    }

    /// Evaluates N-dimensional spatial convolution (`stablehlo.convolution`) supporting 1D, 2D,
    ///
    /// and 3D spatial axes (`[N, spatial.., C_in] * [K_spatial.., C_in/G, C_out] -> [N, out_spatial.., C_out]`), `window_strides`, `pad_edge_low`, `lhs_dilation`, `rhs_dilation`, `feature_group_count`, and `batch_group_count`.
    ///
    /// # Arguments
    ///
    /// * `out_elem_type` - Output [`ElementType`].
    /// * `v0` - Unpacked LHS activation tensor.
    /// * `v1` - Unpacked RHS kernel tensor.
    /// * `attrs` - [`InstructionAttrs`] with input/output shapes and convolution parameters.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn eval_convolution_nd(
        out_elem_type: ElementType,
        v0: &[f64],
        v1: &[f64],
        attrs: &InstructionAttrs,
    ) -> Vec<u8> {
        if let (Some(lhs_sh), Some(rhs_sh)) =
            (attrs.input_shapes.first(), attrs.input_shapes.get(1))
        {
            return emulator::tiled_gemm::eval_convolution_nd_tiled(
                out_elem_type,
                v0,
                v1,
                lhs_sh,
                rhs_sh,
                attrs,
            );
        }

        let stride = attrs.window_strides.first().copied().unwrap_or(1).max(1);
        let r_dil = attrs.rhs_dilation.first().copied().unwrap_or(1).max(1);
        let out_len = v0.len().div_ceil(stride).max(1);
        let conv: Vec<f64> = (0..out_len)
            .map(|o_idx| {
                let base = o_idx * stride;
                let mut sum = 0.0_f64;
                for (k, &w) in v1.iter().enumerate() {
                    let x = v0.get(base + k * r_dil).copied().unwrap_or(0.0);
                    sum = x.mul_add(w, sum);
                }
                sum
            })
            .collect();
        out_elem_type.pack_from_f64_slice(&conv)
    }

    /// Evaluates N-dimensional sliding window reduction (`stablehlo.reduce_window`).
    ///
    /// # Arguments
    ///
    /// * `out_elem_type` - Output [`ElementType`].
    /// * `vals` - Unpacked input operand elements.
    /// * `init_val` - Optional initial reduction accumulator value.
    /// * `attrs` - [`InstructionAttrs`] with `window_dims`, `window_strides`, `pad_edge_low`, `pad_edge_high`, and `reduce_op_kind`.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn eval_reduce_window_nd(
        out_elem_type: ElementType,
        vals: &[f64],
        init_val: Option<f64>,
        attrs: &InstructionAttrs,
    ) -> Vec<u8> {
        let default_sh = Shape {
            element_type: out_elem_type,
            dims: vec![i64::try_from(vals.len().max(1)).unwrap_or(1)],
            dynamic_dims: vec![false],
            layout: MemoryLayout::default_tpu_tiled(1),
        };
        let in_sh = attrs.input_shapes.first().unwrap_or(&default_sh);
        let rank = in_sh.rank();
        let out_sh = attrs.output_shape.clone().unwrap_or_else(|| {
            let mut o_dims = Vec::with_capacity(rank);
            for axis in 0..rank {
                let in_d = usize::try_from(in_sh.dims.get(axis).copied().unwrap_or(1))
                    .unwrap_or(1)
                    .max(1);
                let w_d = attrs.window_dims.get(axis).copied().unwrap_or(1).max(1);
                let stride = attrs.window_strides.get(axis).copied().unwrap_or(1).max(1);
                let p_low = attrs.pad_edge_low.get(axis).copied().unwrap_or(0);
                let p_high = attrs.pad_edge_high.get(axis).copied().unwrap_or(0);
                let span = in_d + p_low + p_high;
                let out_d = span.saturating_sub(w_d) / stride + 1;
                o_dims.push(i64::try_from(out_d.max(1)).unwrap_or(1));
            }
            Shape {
                element_type: out_elem_type,
                dynamic_dims: vec![false; rank],
                layout: MemoryLayout::default_tpu_tiled(rank),
                dims: o_dims,
            }
        });
        let win_dims_i64: Vec<i64> = (0..rank)
            .map(|ax| {
                let w = attrs.window_dims.get(ax).copied().unwrap_or(1).max(1);
                i64::try_from(w).unwrap_or(1)
            })
            .collect();
        let win_sh = Shape {
            element_type: out_elem_type,
            dynamic_dims: vec![false; rank],
            layout: MemoryLayout::default_tpu_tiled(rank),
            dims: win_dims_i64,
        };
        let win_count = win_sh.element_count();
        let out_count = out_sh.element_count();
        let default_init = match attrs.reduce_op_kind {
            CollectiveReductionOp::Max => f64::NEG_INFINITY,
            CollectiveReductionOp::Min => f64::INFINITY,
            CollectiveReductionOp::Product => 1.0,
            CollectiveReductionOp::Sum => 0.0,
        };
        let base_acc = init_val.unwrap_or(default_init);
        let mut out_vals = Vec::with_capacity(out_count);
        for dst_idx in 0..out_count {
            let dst_coords = out_sh.linear_to_coords(dst_idx);
            let mut acc = base_acc;
            for w_idx in 0..win_count {
                let w_coords = win_sh.linear_to_coords(w_idx);
                let mut in_coords = Vec::with_capacity(rank);
                let mut in_bounds = true;
                for axis in 0..rank {
                    let dc = dst_coords.get(axis).copied().unwrap_or(0);
                    let wc = w_coords.get(axis).copied().unwrap_or(0);
                    let stride = attrs.window_strides.get(axis).copied().unwrap_or(1).max(1);
                    let w_dil = attrs.rhs_dilation.get(axis).copied().unwrap_or(1).max(1);
                    let b_dil = attrs.lhs_dilation.get(axis).copied().unwrap_or(1).max(1);
                    let p_low = attrs.pad_edge_low.get(axis).copied().unwrap_or(0);
                    let pos = dc * stride + wc * w_dil;
                    let in_ext =
                        usize::try_from(in_sh.dims.get(axis).copied().unwrap_or(1)).unwrap_or(1);
                    if pos < p_low {
                        in_bounds = false;
                        break;
                    }
                    let shifted = pos - p_low;
                    if shifted % b_dil != 0 || shifted / b_dil >= in_ext {
                        in_bounds = false;
                        break;
                    }
                    in_coords.push(shifted / b_dil);
                }
                if !in_bounds {
                    continue;
                }
                let lin = in_sh.coords_to_linear(&in_coords).unwrap_or(0);
                let v = vals.get(lin).copied().unwrap_or(0.0);
                acc = match attrs.reduce_op_kind {
                    CollectiveReductionOp::Max => acc.max(v),
                    CollectiveReductionOp::Min => acc.min(v),
                    CollectiveReductionOp::Product => acc * v,
                    CollectiveReductionOp::Sum => acc + v,
                };
            }
            out_vals.push(acc);
        }
        out_elem_type.pack_from_f64_slice(&out_vals)
    }

    /// Evaluates multi-dimensional `stablehlo.gather` supporting full XLA `GatherDimensionNumbers` (`gather_offset_dims`, `collapsed_slice_dims`, `gather_start_index_map`,
    ///
    /// `gather_index_vector_dim`, `gather_slice_sizes`) as well as row/slice gathering when `input_shapes[0]` has rank $\ge 2$.
    ///
    /// # Arguments
    ///
    /// * `out_elem_type` - Output [`ElementType`].
    /// * `in_elem_type` - Operand [`ElementType`].
    /// * `operands` - `[operand_bytes, start_indices_bytes]`.
    /// * `attrs` - [`InstructionAttrs`] with `input_shapes`, `output_shape`, and `gather_*` attributes.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::too_many_lines
    )]
    pub(crate) fn eval_gather_nd(
        out_elem_type: ElementType,
        in_elem_type: ElementType,
        operands: &[&[u8]],
        attrs: &InstructionAttrs,
    ) -> Vec<u8> {
        let b0 = operands.first().copied().unwrap_or(&[]);
        let b1 = operands.get(1).copied().unwrap_or(&[]);
        let idx_et = attrs
            .input_shapes
            .get(1)
            .map_or(in_elem_type, |s| s.element_type);
        let elem_bits = in_elem_type.bit_size();
        if in_elem_type == out_elem_type
            && !matches!(in_elem_type, ElementType::S4 | ElementType::U4)
            && let Some(in_sh) = attrs.input_shapes.first()
            && let [r_i64, c_i64] = in_sh.dims.as_slice()
            && attrs.gather_operand_batching_dims.is_empty()
            && matches!(attrs.collapsed_slice_dims.as_slice(), [] | [0])
            && matches!(attrs.gather_start_index_map.as_slice(), [] | [0])
            && attrs.gather_slice_sizes.first().copied().unwrap_or(1) == 1
            && let Some((rows, cols)) = usize::try_from(*r_i64)
                .ok()
                .filter(|&r| r > 0)
                .zip(usize::try_from(*c_i64).ok().filter(|&c| c > 0))
        {
            let elem_bytes = elem_bits / 8;
            let row_bytes = cols.saturating_mul(elem_bytes);
            if b0.len() >= rows.saturating_mul(row_bytes) {
                let slice_cols = attrs
                    .gather_slice_sizes
                    .get(1)
                    .copied()
                    .unwrap_or(cols)
                    .min(cols)
                    .max(1);
                let slice_row_bytes = slice_cols.saturating_mul(elem_bytes);
                let max_row = rows.saturating_sub(1);
                if idx_et == ElementType::S32 && (b1.len() % 4) == 0 {
                    let num_idx = b1.len() / 4;
                    let total_out_bytes = num_idx.saturating_mul(slice_row_bytes);
                    if total_out_bytes < 1_048_576 {
                        let mut out_bytes = vec![0_u8; total_out_bytes];
                        for (pos, chunk) in b1.chunks_exact(4).enumerate() {
                            let &[c0, c1, c2, c3] = chunk.first_chunk::<4>().unwrap_or(&[0_u8; 4]);
                            let raw_r = i32::from_le_bytes([c0, c1, c2, c3]);
                            let clamped_r = usize::try_from(raw_r.max(0))
                                .unwrap_or(max_row)
                                .min(max_row);
                            let src_off = clamped_r.saturating_mul(row_bytes);
                            let dst_off = pos.saturating_mul(slice_row_bytes);
                            let src_row = b0.get(src_off..src_off + slice_row_bytes).unwrap_or(&[]);
                            out_bytes
                                .get_mut(dst_off..dst_off + src_row.len())
                                .unwrap_or(&mut [])
                                .copy_from_slice(src_row);
                        }
                        return out_bytes;
                    }
                }
                let indices_i64 = Self::decode_signed_index_vec(idx_et, b1);
                let total_out_bytes = indices_i64.len().saturating_mul(slice_row_bytes);
                let mut out_bytes = vec![0_u8; total_out_bytes];
                let out_ptr_addr = out_bytes.as_mut_ptr() as usize;
                if total_out_bytes >= 1_048_576 && indices_i64.len() >= 64 {
                    global_gemm_worker_pool().execute_parallel_items(
                        indices_i64.len(),
                        64,
                        |start, count| {
                            for pos in start..start.saturating_add(count) {
                                let raw_r = indices_i64.get(pos).copied().unwrap_or(0);
                                let clamped_r = usize::try_from(raw_r.max(0))
                                    .unwrap_or(max_row)
                                    .min(max_row);
                                let src_off = clamped_r.saturating_mul(row_bytes);
                                let dst_off = pos.saturating_mul(slice_row_bytes);
                                let src_row =
                                    b0.get(src_off..src_off + slice_row_bytes).unwrap_or(&[]);
                                // SAFETY: Disjoint worker intervals `[start..start+count)` write
                                // non-overlapping `src_row.len() <= slice_row_bytes` ranges within `out_bytes`.
                                unsafe {
                                    std::ptr::copy_nonoverlapping(
                                        src_row.as_ptr(),
                                        (out_ptr_addr + dst_off) as *mut u8,
                                        src_row.len(),
                                    );
                                }
                            }
                        },
                    );
                } else {
                    for (pos, &raw_r) in indices_i64.iter().enumerate() {
                        let clamped_r = usize::try_from(raw_r.max(0))
                            .unwrap_or(max_row)
                            .min(max_row);
                        let src_off = clamped_r.saturating_mul(row_bytes);
                        let dst_off = pos.saturating_mul(slice_row_bytes);
                        let src_row = b0.get(src_off..src_off + slice_row_bytes).unwrap_or(&[]);
                        out_bytes
                            .get_mut(dst_off..dst_off + src_row.len())
                            .unwrap_or(&mut [])
                            .copy_from_slice(src_row);
                    }
                }
                return out_bytes;
            }
        }
        let v0 = in_elem_type.unpack_to_f64_vec(b0);
        let v1 = idx_et.unpack_to_f64_vec(b1);

        let default_sh = Shape {
            element_type: in_elem_type,
            dims: vec![i64::try_from(v0.len().max(1)).unwrap_or(1)],
            dynamic_dims: vec![false],
            layout: MemoryLayout::default_tpu_tiled(1),
        };
        let in_sh = attrs.input_shapes.first().unwrap_or(&default_sh);
        let has_dnums = !attrs.gather_offset_dims.is_empty()
            || !attrs.collapsed_slice_dims.is_empty()
            || !attrs.gather_start_index_map.is_empty()
            || !attrs.gather_operand_batching_dims.is_empty()
            || !attrs.gather_slice_sizes.is_empty();
        if has_dnums {
            let op_rank = in_sh.rank();
            let mut slice_extents = Vec::with_capacity(op_rank);
            for d in 0..op_rank {
                let op_ext = usize::try_from(in_sh.dims.get(d).copied().unwrap_or(1))
                    .unwrap_or(1)
                    .max(1);
                let sz = attrs
                    .gather_slice_sizes
                    .get(d)
                    .copied()
                    .unwrap_or_else(|| {
                        if attrs.collapsed_slice_dims.contains(&d)
                            || attrs.gather_operand_batching_dims.contains(&d)
                        {
                            1
                        } else {
                            op_ext
                        }
                    })
                    .min(op_ext)
                    .max(1);
                slice_extents.push(sz);
            }

            let start_map = if attrs.gather_start_index_map.is_empty() {
                vec![0_usize]
            } else {
                attrs.gather_start_index_map.clone()
            };
            let non_collapsed_op_dims: Vec<usize> = (0..op_rank)
                .filter(|d| {
                    !attrs.collapsed_slice_dims.contains(d)
                        && !attrs.gather_operand_batching_dims.contains(d)
                })
                .collect();

            if let (Some(idx_sh), Some(out_sh)) =
                (attrs.input_shapes.get(1), attrs.output_shape.as_ref())
            {
                let idx_rank = idx_sh.rank();
                let iv_dim = attrs.gather_index_vector_dim;
                let idx_outer_axes: Vec<usize> = (0..idx_rank).filter(|&d| d != iv_dim).collect();
                let out_batch_axes: Vec<usize> = (0..out_sh.rank())
                    .filter(|d| !attrs.gather_offset_dims.contains(d))
                    .collect();
                let out_count = out_sh.element_count();
                let mut out_vals = Vec::with_capacity(out_count);

                for out_lin in 0..out_count {
                    let out_coords = out_sh.linear_to_coords(out_lin);
                    let mut idx_base_coords = vec![0_usize; idx_rank];
                    for (pos, &idx_ax) in idx_outer_axes.iter().enumerate() {
                        let mut fb = 0_usize;
                        *idx_base_coords.get_mut(idx_ax).unwrap_or(&mut fb) = out_batch_axes
                            .get(pos)
                            .and_then(|&o_ax| out_coords.get(o_ax).copied())
                            .unwrap_or(0);
                    }

                    let mut op_coords = vec![0_usize; op_rank];
                    for (b_pos, &op_b_ax) in attrs.gather_operand_batching_dims.iter().enumerate() {
                        let idx_b_ax = attrs
                            .gather_start_indices_batching_dims
                            .get(b_pos)
                            .copied()
                            .unwrap_or(b_pos);
                        let mut fb = 0_usize;
                        *op_coords
                            .get_mut(op_b_ax.min(op_rank - 1))
                            .unwrap_or(&mut fb) =
                            idx_base_coords.get(idx_b_ax).copied().unwrap_or(0);
                    }

                    for (k, &op_axis) in start_map.iter().enumerate() {
                        let mut idx_coords = idx_base_coords.clone();
                        if let Some(iv_slot) = idx_coords.get_mut(iv_dim) {
                            *iv_slot = k;
                        }
                        let idx_lin = idx_sh.coords_to_linear(&idx_coords).unwrap_or(0);
                        let ax_clamped = op_axis.min(op_rank - 1);
                        let op_ext =
                            usize::try_from(in_sh.dims.get(ax_clamped).copied().unwrap_or(1))
                                .unwrap_or(1)
                                .max(1);
                        let sl_ext = slice_extents.get(ax_clamped).copied().unwrap_or(1);
                        let raw_coord = v1.get(idx_lin).copied().unwrap_or(0.0).max(0.0) as usize;
                        let mut fb = 0_usize;
                        *op_coords.get_mut(ax_clamped).unwrap_or(&mut fb) =
                            raw_coord.min(op_ext.saturating_sub(sl_ext));
                    }

                    for (&out_off_ax, &op_nc_ax) in attrs
                        .gather_offset_dims
                        .iter()
                        .zip(non_collapsed_op_dims.iter())
                    {
                        let off = out_coords.get(out_off_ax).copied().unwrap_or(0);
                        let mut fb = 0_usize;
                        let slot = op_coords.get_mut(op_nc_ax).unwrap_or(&mut fb);
                        *slot = slot.saturating_add(off);
                    }

                    let lin = in_sh.coords_to_linear(&op_coords).unwrap_or(0);
                    out_vals.push(v0.get(lin).copied().unwrap_or(0.0));
                }
                return out_elem_type.pack_from_f64_slice(&out_vals);
            }

            let idx_vec_len = start_map.len().max(1);
            let num_slices = (v1.len() / idx_vec_len).max(1);
            let win_dims_i64: Vec<i64> = non_collapsed_op_dims
                .iter()
                .map(|&d| i64::try_from(slice_extents.get(d).copied().unwrap_or(1)).unwrap_or(1))
                .collect();
            let win_sh = Shape {
                element_type: out_elem_type,
                dynamic_dims: vec![false; win_dims_i64.len()],
                layout: MemoryLayout::default_tpu_tiled(win_dims_i64.len()),
                dims: win_dims_i64,
            };
            let win_count = win_sh.element_count().max(1);
            let mut out_vals = Vec::with_capacity(num_slices * win_count);
            for s_idx in 0..num_slices {
                let mut base_coords = vec![0_usize; op_rank];
                for (k, &op_axis) in start_map.iter().enumerate() {
                    let ax_clamped = op_axis.min(op_rank - 1);
                    let op_ext = usize::try_from(in_sh.dims.get(ax_clamped).copied().unwrap_or(1))
                        .unwrap_or(1)
                        .max(1);
                    let sl_ext = slice_extents.get(ax_clamped).copied().unwrap_or(1);
                    let raw_coord = v1
                        .get(s_idx * idx_vec_len + k)
                        .copied()
                        .unwrap_or(0.0)
                        .max(0.0) as usize;
                    let mut fb = 0_usize;
                    *base_coords.get_mut(ax_clamped).unwrap_or(&mut fb) =
                        raw_coord.min(op_ext.saturating_sub(sl_ext));
                }
                for w_idx in 0..win_count {
                    let w_coords = win_sh.linear_to_coords(w_idx);
                    let mut op_coords = base_coords.clone();
                    for (nc_pos, &op_axis) in non_collapsed_op_dims.iter().enumerate() {
                        let off = w_coords.get(nc_pos).copied().unwrap_or(0);
                        let mut fb = 0_usize;
                        let slot = op_coords.get_mut(op_axis).unwrap_or(&mut fb);
                        *slot = slot.saturating_add(off);
                    }
                    let lin = in_sh.coords_to_linear(&op_coords).unwrap_or(0);
                    out_vals.push(v0.get(lin).copied().unwrap_or(0.0));
                }
            }
            return out_elem_type.pack_from_f64_slice(&out_vals);
        }
        if in_sh.rank() >= 2 {
            let rows = usize::try_from(in_sh.dims.first().copied().unwrap_or(1))
                .unwrap_or(1)
                .max(1);
            let row_stride = (in_sh.element_count() / rows).max(1);
            let slice_cols = attrs
                .gather_slice_sizes
                .get(1)
                .copied()
                .unwrap_or(row_stride)
                .min(row_stride)
                .max(1);
            let mut out_vals = Vec::with_capacity(v1.len() * slice_cols);
            for &idx_f in &v1 {
                let r = (idx_f.max(0.0) as usize).min(rows.saturating_sub(1));
                let row_base = r * row_stride;
                for c in 0..slice_cols {
                    out_vals.push(v0.get(row_base + c).copied().unwrap_or(0.0));
                }
            }
            return out_elem_type.pack_from_f64_slice(&out_vals);
        }
        let gathered: Vec<f64> = v1
            .iter()
            .map(|&idx| {
                let pos = (idx.max(0.0) as usize) % v0.len().max(1);
                v0.get(pos).copied().unwrap_or(0.0)
            })
            .collect();
        out_elem_type.pack_from_f64_slice(&gathered)
    }

    /// Evaluates multi-dimensional `stablehlo.scatter` supporting full XLA `ScatterDimensionNumbers` (`scatter_update_window_dims`, `scatter_inserted_window_dims`,
    ///
    /// `scatter_dims_to_operand_dims`) and reduction combiners (`Sum`, `Max`, `Min`, `Product`).
    ///
    /// # Arguments
    ///
    /// * `out_elem_type` - Output [`ElementType`].
    /// * `in_elem_type` - Operand [`ElementType`].
    /// * `operands` - `[operand_bytes, scatter_indices_bytes, updates_bytes]`.
    /// * `attrs` - [`InstructionAttrs`] with `input_shapes`, `reduce_op_kind`, and `scatter_*` attributes.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::too_many_lines
    )]
    pub(crate) fn eval_scatter_nd(
        out_elem_type: ElementType,
        in_elem_type: ElementType,
        operands: &[&[u8]],
        attrs: &InstructionAttrs,
    ) -> Vec<u8> {
        let b0 = operands.first().copied().unwrap_or(&[]);
        let b1 = operands.get(1).copied().unwrap_or(&[]);
        let b2 = operands.get(2).copied().unwrap_or(&[]);
        let idx_et = attrs
            .input_shapes
            .get(1)
            .map_or(in_elem_type, |s| s.element_type);
        let upd_et = attrs
            .input_shapes
            .get(2)
            .map_or(in_elem_type, |s| s.element_type);
        if in_elem_type == out_elem_type
            && upd_et == in_elem_type
            && matches!(
                in_elem_type,
                ElementType::F32 | ElementType::Bf16 | ElementType::S32
            )
            && let Some(in_sh) = attrs.input_shapes.first()
            && let [r_i64, c_i64] = in_sh.dims.as_slice()
            && attrs.scatter_input_batching_dims.is_empty()
            && matches!(attrs.scatter_dims_to_operand_dims.as_slice(), [] | [0])
            && matches!(attrs.scatter_inserted_window_dims.as_slice(), [] | [0])
            && let Some((rows, cols)) = usize::try_from(*r_i64)
                .ok()
                .filter(|&r| r > 0)
                .zip(usize::try_from(*c_i64).ok().filter(|&c| c > 0))
        {
            let elem_bytes = in_elem_type.bit_size() / 8;
            if b0.len() >= rows.saturating_mul(cols).saturating_mul(elem_bytes) {
                let overwrite = attrs.scatter_overwrite
                    || (attrs.scatter_dims_to_operand_dims.is_empty()
                        && attrs.scatter_update_window_dims.is_empty());
                return Self::eval_typed_row_scatter_2d(
                    in_elem_type,
                    b0,
                    &Self::decode_signed_index_vec(idx_et, b1),
                    b2,
                    rows,
                    cols,
                    overwrite,
                    attrs.reduce_op_kind,
                );
            }
        }
        let mut dst = in_elem_type.unpack_to_f64_vec(b0);
        let indices = idx_et.unpack_to_f64_vec(b1);
        let updates = upd_et.unpack_to_f64_vec(b2);
        let add_accumulate = !attrs.scatter_update_window_dims.is_empty();
        let default_sh = Shape {
            element_type: in_elem_type,
            dims: vec![i64::try_from(dst.len().max(1)).unwrap_or(1), 1],
            dynamic_dims: vec![false, false],
            layout: MemoryLayout::default_tpu_tiled(2),
        };
        let in_sh = attrs.input_shapes.first().unwrap_or(&default_sh);
        if !attrs.scatter_dims_to_operand_dims.is_empty() {
            let op_rank = in_sh.rank();
            let scatter_map = &attrs.scatter_dims_to_operand_dims;
            let idx_vec_len = scatter_map.len().max(1);
            let num_scatters = (indices.len() / idx_vec_len).max(1);
            let non_inserted: Vec<usize> = (0..op_rank)
                .filter(|d| !attrs.scatter_inserted_window_dims.contains(d))
                .collect();
            let win_dims_i64: Vec<i64> = non_inserted
                .iter()
                .map(|&d| in_sh.dims.get(d).copied().unwrap_or(1))
                .collect();
            let win_sh = Shape {
                element_type: out_elem_type,
                dynamic_dims: vec![false; win_dims_i64.len()],
                layout: MemoryLayout::default_tpu_tiled(win_dims_i64.len()),
                dims: win_dims_i64,
            };
            let win_count = win_sh.element_count().max(1);
            for s_idx in 0..num_scatters {
                let mut base_coords = vec![0_usize; op_rank];
                for (k, &op_axis) in scatter_map.iter().enumerate() {
                    let op_ext = usize::try_from(in_sh.dims.get(op_axis).copied().unwrap_or(1))
                        .unwrap_or(1)
                        .max(1);
                    let raw_coord = indices
                        .get(s_idx * idx_vec_len + k)
                        .copied()
                        .unwrap_or(0.0)
                        .max(0.0) as usize;
                    base_coords
                        .get_mut(op_axis)
                        .into_iter()
                        .for_each(|slot| *slot = raw_coord % op_ext);
                }
                for w_idx in 0..win_count {
                    let w_coords = win_sh.linear_to_coords(w_idx);
                    let mut op_coords = base_coords.clone();
                    for (ni_pos, &op_axis) in non_inserted.iter().enumerate() {
                        let off = w_coords.get(ni_pos).copied().unwrap_or(0);
                        let op_ext = usize::try_from(in_sh.dims.get(op_axis).copied().unwrap_or(1))
                            .unwrap_or(1)
                            .max(1);
                        op_coords
                            .get_mut(op_axis)
                            .into_iter()
                            .for_each(|slot| *slot = slot.saturating_add(off) % op_ext);
                    }
                    let dst_lin = in_sh.coords_to_linear(&op_coords).unwrap_or(0);
                    let u_val = updates
                        .get(s_idx * win_count + w_idx)
                        .copied()
                        .unwrap_or(0.0);
                    dst.get_mut(dst_lin).into_iter().for_each(|slot| {
                        *slot = if attrs.scatter_overwrite {
                            u_val
                        } else {
                            match attrs.reduce_op_kind {
                                CollectiveReductionOp::Max => slot.max(u_val),
                                CollectiveReductionOp::Min => slot.min(u_val),
                                CollectiveReductionOp::Product => *slot * u_val,
                                CollectiveReductionOp::Sum => *slot + u_val,
                            }
                        };
                    });
                }
            }
            return out_elem_type.pack_from_f64_slice(&dst);
        }
        let rows = usize::try_from(in_sh.dims.first().copied().unwrap_or(1))
            .unwrap_or(1)
            .max(1);
        let row_stride = (in_sh.element_count() / rows).max(1);
        for (i, &idx_f) in indices.iter().enumerate() {
            let r = (idx_f.max(0.0) as usize) % rows;
            for c in 0..row_stride {
                let u_val = updates.get(i * row_stride + c).copied().unwrap_or(0.0);
                dst.get_mut(r * row_stride + c)
                    .into_iter()
                    .for_each(|slot| {
                        *slot = if add_accumulate {
                            match attrs.reduce_op_kind {
                                CollectiveReductionOp::Max => slot.max(u_val),
                                CollectiveReductionOp::Min => slot.min(u_val),
                                CollectiveReductionOp::Product => *slot * u_val,
                                CollectiveReductionOp::Sum => *slot + u_val,
                            }
                        } else {
                            u_val
                        };
                    });
            }
        }
        out_elem_type.pack_from_f64_slice(&dst)
    }
}
