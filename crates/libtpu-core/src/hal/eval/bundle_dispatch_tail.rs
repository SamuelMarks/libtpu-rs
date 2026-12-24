//! Secondary bundle dispatcher (`Iota`, `Slice`, `Gather`, `Compare`, `Select`, `CustomCall`).

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

impl SimulatedTpuHal {
    /// Evaluates remaining shape, comparison, selection, and custom-call instruction bundles.
    ///
    /// # Arguments
    ///
    /// * `bundle` - Lowered [`crate::compiler::TpuInstructionBundle`].
    /// * `out_elem_type` - Resolved output [`ElementType`].
    /// * `in_elem_type` - Resolved primary operand [`ElementType`].
    /// * `operands` - Slice of operand byte buffers.
    /// * `b0` - First operand byte slice.
    #[allow(clippy::too_many_lines, clippy::or_fun_call)]
    pub(super) fn eval_bundle_tail_with_attrs(
        bundle: &crate::compiler::TpuInstructionBundle,
        out_elem_type: ElementType,
        in_elem_type: ElementType,
        operands: &[&[u8]],
        b0: &[u8],
    ) -> Vec<u8> {
        match bundle.opcode {
            TpuOpCode::Iota => {
                if let Some(out_sh) = &bundle.attrs.output_shape {
                    let axis = bundle.attrs.iota_dim.min(out_sh.rank().saturating_sub(1));
                    let count = out_sh.element_count();
                    let axis_len = out_sh
                        .dims
                        .get(axis)
                        .and_then(|&d| usize::try_from(d).ok())
                        .unwrap_or(count)
                        .max(1);
                    let inner_stride = out_sh
                        .dims
                        .get(axis.saturating_add(1)..)
                        .unwrap_or(&[])
                        .iter()
                        .fold(1_usize, |acc, &d| {
                            acc.saturating_mul(usize::try_from(d).unwrap_or(1).max(1))
                        });
                    if matches!(
                        out_elem_type,
                        ElementType::F32 | ElementType::S32 | ElementType::U32
                    ) {
                        let byte_len = count.saturating_mul(4);
                        let mut out_bytes = emulator::take_uninit_large_hbm_slab_capacity(byte_len);
                        let encode_coord_word = |coord: usize| -> [u8; 4] {
                            match out_elem_type {
                                ElementType::F32 => {
                                    #[allow(clippy::cast_precision_loss)]
                                    let fv = coord as f32;
                                    fv.to_le_bytes()
                                }
                                ElementType::S32 => {
                                    i32::try_from(coord).unwrap_or(i32::MAX).to_le_bytes()
                                }
                                _ => u32::try_from(coord).unwrap_or(u32::MAX).to_le_bytes(),
                            }
                        };
                        let write_chunk_raw =
                            |start: usize, chunk_elems: usize, dst_ptr: *mut u8| {
                                if inner_stride == 1
                                    && start.saturating_add(chunk_elems) <= axis_len
                                {
                                    for rel in 0..chunk_elems {
                                        let word_bytes = encode_coord_word(start + rel);
                                        // SAFETY: `dst_ptr` points to a disjoint `chunk_elems * 4` byte range within `out_bytes`'s allocated capacity.
                                        unsafe {
                                            std::ptr::copy_nonoverlapping(
                                                word_bytes.as_ptr(),
                                                dst_ptr.add(rel * 4),
                                                4,
                                            );
                                        }
                                    }
                                } else {
                                    for rel in 0..chunk_elems {
                                        let coord = ((start + rel) / inner_stride) % axis_len;
                                        let word_bytes = encode_coord_word(coord);
                                        // SAFETY: `dst_ptr` points to a disjoint `chunk_elems * 4` byte range within `out_bytes`'s allocated capacity.
                                        unsafe {
                                            std::ptr::copy_nonoverlapping(
                                                word_bytes.as_ptr(),
                                                dst_ptr.add(rel * 4),
                                                4,
                                            );
                                        }
                                    }
                                }
                            };
                        let dst_base = out_bytes.as_mut_ptr() as usize;
                        if count >= 262_144 {
                            global_gemm_worker_pool().execute_parallel_items(
                                count,
                                65_536,
                                |start, sub_cnt| {
                                    let len = sub_cnt.min(count.saturating_sub(start));
                                    // SAFETY: Disjoint `[start * 4 .. (start + len) * 4)` stripe within `out_bytes` capacity.
                                    let stripe_ptr =
                                        unsafe { (dst_base as *mut u8).add(start * 4) };
                                    write_chunk_raw(start, len, stripe_ptr);
                                },
                            );
                        } else {
                            write_chunk_raw(0, count, dst_base as *mut u8);
                        }
                        // SAFETY: Every byte in `[0 .. byte_len)` was initialized by `write_chunk_raw` above.
                        unsafe {
                            out_bytes.set_len(byte_len);
                        }
                        return out_bytes;
                    }
                    let mut out_vals = Vec::with_capacity(count);
                    for idx in 0..count {
                        let c = u32::try_from((idx / inner_stride) % axis_len).unwrap_or(0);
                        out_vals.push(f64::from(c));
                    }
                    return out_elem_type.pack_from_f64_slice(&out_vals);
                }
            }
            TpuOpCode::ReduceSumF32 | TpuOpCode::ReduceMax | TpuOpCode::ReduceMin => {
                return Self::eval_reduce_raw_bytes(
                    bundle.opcode,
                    in_elem_type,
                    out_elem_type,
                    b0,
                    &bundle.attrs,
                );
            }
            TpuOpCode::And | TpuOpCode::Or if !bundle.attrs.reduce_dims.is_empty() => {
                let out_bytes = Self::eval_reduce_raw_bytes(
                    bundle.opcode,
                    in_elem_type,
                    out_elem_type,
                    b0,
                    &bundle.attrs,
                );
                if out_elem_type == ElementType::Pred {
                    let clamped: Vec<u8> =
                        out_bytes.into_iter().map(|b| u8::from(b != 0)).collect();
                    return clamped;
                }
                return out_bytes;
            }
            TpuOpCode::ReduceWindow => {
                let vals = in_elem_type.unpack_to_f64_vec(b0);
                let init_val = operands
                    .get(1)
                    .and_then(|b| in_elem_type.unpack_to_f64_vec(b).first().copied());
                return Self::eval_reduce_window_nd(out_elem_type, &vals, init_val, &bundle.attrs);
            }
            TpuOpCode::Pad => {
                let v0 = in_elem_type.unpack_to_f64_vec(b0);
                let v1 = in_elem_type.unpack_to_f64_vec(operands.get(1).copied().unwrap_or(&[]));
                let pad_val = v1.first().copied().unwrap_or(0.0);
                return Self::eval_pad_with_attrs(out_elem_type, &v0, pad_val, &bundle.attrs);
            }
            TpuOpCode::Reverse if let Some(in_sh) = bundle.attrs.input_shapes.first() => {
                let rev_dims: &[usize] = if !bundle.attrs.broadcast_dims.is_empty() {
                    &bundle.attrs.broadcast_dims
                } else if !bundle.attrs.permutation.is_empty() {
                    &bundle.attrs.permutation
                } else {
                    &bundle.attrs.reduce_dims
                };
                let count = in_sh.element_count();
                let mut src_indices = Vec::with_capacity(count);
                for dst_idx in 0..count {
                    let mut coords = in_sh.linear_to_coords(dst_idx);
                    for &ax in rev_dims {
                        if let Some(c) = coords.get_mut(ax) {
                            let ext = usize::try_from(in_sh.dims.get(ax).copied().unwrap_or(1))
                                .unwrap_or(1);
                            *c = ext.saturating_sub(1).saturating_sub(*c);
                        }
                    }
                    src_indices.push(in_sh.coords_to_linear(&coords).unwrap_or(dst_idx));
                }
                if out_elem_type.is_integer() {
                    let v_i = in_elem_type.unpack_to_i128_vec(b0);
                    let out_i: Vec<i128> = src_indices
                        .into_iter()
                        .map(|si| v_i.get(si).copied().unwrap_or(0))
                        .collect();
                    return out_elem_type.pack_from_i128_slice(&out_i);
                }
                let v_f = in_elem_type.unpack_to_f64_vec(b0);
                let out_f: Vec<f64> = src_indices
                    .into_iter()
                    .map(|si| v_f.get(si).copied().unwrap_or(0.0))
                    .collect();
                return out_elem_type.pack_from_f64_slice(&out_f);
            }
            TpuOpCode::Sort if !bundle.attrs.input_shapes.is_empty() => {
                return Self::eval_sort_nd(out_elem_type, in_elem_type, operands, &bundle.attrs);
            }
            TpuOpCode::Concatenate
                if bundle.attrs.concat_dim > 0
                    || operands.len() > 2
                    || !bundle.attrs.input_shapes.is_empty() =>
            {
                return Self::eval_concatenate_nd(
                    out_elem_type,
                    in_elem_type,
                    operands,
                    &bundle.attrs,
                );
            }
            TpuOpCode::Gather => {
                return Self::eval_gather_nd(out_elem_type, in_elem_type, operands, &bundle.attrs);
            }
            TpuOpCode::CompareEq | TpuOpCode::CompareLt | TpuOpCode::CompareGt => {
                let b1 = operands.get(1).copied().unwrap_or(&[]);
                let dir = bundle.attrs.comparison_direction.as_str();
                if in_elem_type == ElementType::Pred
                    && out_elem_type == ElementType::Pred
                    && b0.len().max(b1.len()) >= 262_144
                    && !b0.is_empty()
                    && !b1.is_empty()
                    && (b0.len() == b1.len() || b0.len() == 1 || b1.len() == 1)
                {
                    let n0 = b0.len();
                    let n1 = b1.len();
                    let n = n0.max(n1);
                    let p0 = u8::from(b0.first().copied().unwrap_or(0) != 0);
                    let p1 = u8::from(b1.first().copied().unwrap_or(0) != 0);
                    let mut out = take_large_hbm_slab_for_overwrite(n);
                    let out_addr = out.as_mut_ptr() as usize;
                    let opc = bundle.opcode;
                    global_gemm_worker_pool().execute_parallel_items(n, 65_536, |start, cnt| {
                        let len = cnt.min(n.saturating_sub(start));
                        // SAFETY: Disjoint `[start .. start + len)` byte shards of `out`.
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut((out_addr as *mut u8).add(start), len)
                        };
                        for (rel, slot) in dst.iter_mut().enumerate() {
                            let idx = start + rel;
                            let x = if n0 == 1 {
                                p0
                            } else {
                                u8::from(b0.get(idx).copied().unwrap_or(0) != 0)
                            };
                            let y = if n1 == 1 {
                                p1
                            } else {
                                u8::from(b1.get(idx).copied().unwrap_or(0) != 0)
                            };
                            let ok = match dir {
                                "NE" => x != y,
                                "LE" => x <= y,
                                "GE" => x >= y,
                                "LT" => x < y,
                                "GT" => x > y,
                                "EQ" => x == y,
                                _ => match opc {
                                    TpuOpCode::CompareEq => x == y,
                                    TpuOpCode::CompareLt => x < y,
                                    _ => x > y,
                                },
                            };
                            *slot = u8::from(ok);
                        }
                    });
                    return out;
                }
                if in_elem_type == ElementType::S32
                    && out_elem_type == ElementType::Pred
                    && let Some((n0, n1, n)) = Self::check_32bit_pair_with_min(b0, b1, 256)
                {
                    let s0 = i32::from_le_bytes(*b0.first_chunk::<4>().unwrap_or(&[0_u8; 4]));
                    let s1 = i32::from_le_bytes(*b1.first_chunk::<4>().unwrap_or(&[0_u8; 4]));
                    let mut out = take_large_hbm_slab_for_overwrite(n);
                    let out_addr = out.as_mut_ptr() as usize;
                    let opc = bundle.opcode;
                    let eval_cmp_range = |start: usize, len: usize| {
                        // SAFETY: Disjoint `[start .. start + len)` byte shards of `out`.
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut((out_addr as *mut u8).add(start), len)
                        };
                        for (rel, slot) in dst.iter_mut().enumerate() {
                            let off = (start + rel) * 4;
                            let x = if n0 == 1 {
                                s0
                            } else {
                                i32::from_le_bytes(
                                    *b0.get(off..off + 4)
                                        .and_then(|s| s.first_chunk::<4>())
                                        .unwrap_or(&[0_u8; 4]),
                                )
                            };
                            let y = if n1 == 1 {
                                s1
                            } else {
                                i32::from_le_bytes(
                                    *b1.get(off..off + 4)
                                        .and_then(|s| s.first_chunk::<4>())
                                        .unwrap_or(&[0_u8; 4]),
                                )
                            };
                            let ok = match dir {
                                "NE" => x != y,
                                "LE" => x <= y,
                                "GE" => x >= y,
                                "LT" => x < y,
                                "GT" => x > y,
                                "EQ" => x == y,
                                _ => match opc {
                                    TpuOpCode::CompareEq => x == y,
                                    TpuOpCode::CompareLt => x < y,
                                    _ => x > y,
                                },
                            };
                            *slot = u8::from(ok);
                        }
                    };
                    if n >= 262_144 {
                        global_gemm_worker_pool().execute_parallel_items(
                            n,
                            65_536,
                            |start, cnt| {
                                let len = cnt.min(n.saturating_sub(start));
                                eval_cmp_range(start, len);
                            },
                        );
                    } else {
                        eval_cmp_range(0, n);
                    }
                    return out;
                }
                if in_elem_type == ElementType::F32
                    && out_elem_type == ElementType::Pred
                    && let Some((n0, n1, n)) = Self::check_parallel_32bit_pair(b0, b1)
                {
                    let f0 = f32::from_le_bytes(*b0.first_chunk::<4>().unwrap_or(&[0_u8; 4]));
                    let f1 = f32::from_le_bytes(*b1.first_chunk::<4>().unwrap_or(&[0_u8; 4]));
                    let mut out = take_large_hbm_slab_for_overwrite(n);
                    let out_addr = out.as_mut_ptr() as usize;
                    let opc = bundle.opcode;
                    global_gemm_worker_pool().execute_parallel_items(n, 65_536, |start, cnt| {
                        let len = cnt.min(n.saturating_sub(start));
                        // SAFETY: Disjoint `[start .. start + len)` byte shards of `out`.
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut((out_addr as *mut u8).add(start), len)
                        };
                        for (rel, slot) in dst.iter_mut().enumerate() {
                            let off = (start + rel) * 4;
                            let x = if n0 == 1 {
                                f0
                            } else {
                                f32::from_le_bytes(
                                    *b0.get(off..off + 4)
                                        .and_then(|s| s.first_chunk::<4>())
                                        .unwrap_or(&[0_u8; 4]),
                                )
                            };
                            let y = if n1 == 1 {
                                f1
                            } else {
                                f32::from_le_bytes(
                                    *b1.get(off..off + 4)
                                        .and_then(|s| s.first_chunk::<4>())
                                        .unwrap_or(&[0_u8; 4]),
                                )
                            };
                            #[allow(clippy::float_cmp)]
                            let eq = x == y;
                            let ok = match dir {
                                "NE" => !eq,
                                "LE" => x <= y,
                                "GE" => x >= y,
                                "LT" => x < y,
                                "GT" => x > y,
                                "EQ" => eq,
                                _ => match opc {
                                    TpuOpCode::CompareEq => eq,
                                    TpuOpCode::CompareLt => x < y,
                                    _ => x > y,
                                },
                            };
                            *slot = u8::from(ok);
                        }
                    });
                    return out;
                }
                let flags: Vec<i128> = if in_elem_type.is_integer() {
                    let v0 = in_elem_type.unpack_to_i128_vec(b0);
                    let v1 = in_elem_type.unpack_to_i128_vec(b1);
                    let first_v0 = v0.first();
                    let first_v1 = v1.first();
                    let n = v0.len().max(v1.len());
                    (0..n)
                        .map(|i| {
                            let x = v0.get(i).or(first_v0).copied().unwrap_or(0);
                            let y = v1.get(i).or(first_v1).copied().unwrap_or(0);
                            let ok = match dir {
                                "NE" => x != y,
                                "LE" => x <= y,
                                "GE" => x >= y,
                                "LT" => x < y,
                                "GT" => x > y,
                                "EQ" => x == y,
                                _ => match bundle.opcode {
                                    TpuOpCode::CompareEq => x == y,
                                    TpuOpCode::CompareLt => x < y,
                                    _ => x > y,
                                },
                            };
                            i128::from(u8::from(ok))
                        })
                        .collect()
                } else {
                    let v0 = in_elem_type.unpack_to_f64_vec(b0);
                    let v1 = in_elem_type.unpack_to_f64_vec(b1);
                    let first_v0 = v0.first();
                    let first_v1 = v1.first();
                    let n = v0.len().max(v1.len());
                    (0..n)
                        .map(|i| {
                            let x = v0.get(i).or(first_v0).copied().unwrap_or(0.0);
                            let y = v1.get(i).or(first_v1).copied().unwrap_or(0.0);
                            let eq = !x.is_nan()
                                && !y.is_nan()
                                && ((x.is_infinite()
                                    && y.is_infinite()
                                    && x.signum() == y.signum())
                                    || (x - y).abs() <= 1e-9);
                            let ok = match dir {
                                "NE" => !eq,
                                "LE" => x <= y,
                                "GE" => x >= y,
                                "LT" => x < y,
                                "GT" => x > y,
                                "EQ" => eq,
                                _ => match bundle.opcode {
                                    TpuOpCode::CompareEq => eq,
                                    TpuOpCode::CompareLt => x < y,
                                    _ => x > y,
                                },
                            };
                            i128::from(u8::from(ok))
                        })
                        .collect()
                };
                return out_elem_type.pack_from_i128_slice(&flags);
            }
            TpuOpCode::Scatter => {
                return Self::eval_scatter_nd(out_elem_type, in_elem_type, operands, &bundle.attrs);
            }
            TpuOpCode::DynamicSlice
                if let (Some(in_sh), Some(out_sh)) = (
                    bundle.attrs.input_shapes.first(),
                    bundle.attrs.output_shape.as_ref(),
                ) =>
            {
                let rank = in_sh.rank();
                let mut starts = Vec::with_capacity(rank);
                for ax in 0..rank {
                    let idx_bytes = operands.get(ax + 1).copied().unwrap_or(&[]);
                    let idx_ty = bundle
                        .attrs
                        .input_shapes
                        .get(ax + 1)
                        .map_or(ElementType::S32, |s| s.element_type);
                    let raw_idx = if idx_ty.is_integer() {
                        idx_ty
                            .unpack_to_i128_vec(idx_bytes)
                            .first()
                            .copied()
                            .unwrap_or(0)
                    } else {
                        #[allow(clippy::cast_possible_truncation)]
                        let as_i = idx_ty
                            .unpack_to_f64_vec(idx_bytes)
                            .first()
                            .copied()
                            .unwrap_or(0.0) as i128;
                        as_i
                    };
                    let dim_ext =
                        usize::try_from(in_sh.dims.get(ax).copied().unwrap_or(1)).unwrap_or(1);
                    let sl_ext =
                        usize::try_from(out_sh.dims.get(ax).copied().unwrap_or(1)).unwrap_or(1);
                    let max_start = dim_ext.saturating_sub(sl_ext);
                    let clamped = usize::try_from(raw_idx.max(0))
                        .unwrap_or(max_start)
                        .min(max_start);
                    starts.push(clamped);
                }
                let out_cnt = out_sh.element_count();
                if out_elem_type.is_integer() {
                    let src_i = in_elem_type.unpack_to_i128_vec(b0);
                    let mut out_i = Vec::with_capacity(out_cnt);
                    for oi in 0..out_cnt {
                        let mut c = out_sh.linear_to_coords(oi);
                        for (ax, slot) in c.iter_mut().enumerate() {
                            *slot += starts.get(ax).copied().unwrap_or(0);
                        }
                        let li = in_sh.coords_to_linear(&c).unwrap_or(0);
                        out_i.push(src_i.get(li).copied().unwrap_or(0));
                    }
                    return out_elem_type.pack_from_i128_slice(&out_i);
                }
                let src_f = in_elem_type.unpack_to_f64_vec(b0);
                let mut out_f = Vec::with_capacity(out_cnt);
                for oi in 0..out_cnt {
                    let mut c = out_sh.linear_to_coords(oi);
                    for (ax, slot) in c.iter_mut().enumerate() {
                        *slot += starts.get(ax).copied().unwrap_or(0);
                    }
                    let li = in_sh.coords_to_linear(&c).unwrap_or(0);
                    out_f.push(src_f.get(li).copied().unwrap_or(0.0));
                }
                return out_elem_type.pack_from_f64_slice(&out_f);
            }
            TpuOpCode::DynamicUpdateSlice
                if let [in_sh, upd_sh, _, ..] = bundle.attrs.input_shapes.as_slice() =>
            {
                let rank = in_sh.rank();
                let mut starts = Vec::with_capacity(rank);
                for ax in 0..rank {
                    let idx_bytes = operands.get(ax + 2).copied().unwrap_or(&[]);
                    let idx_ty = bundle
                        .attrs
                        .input_shapes
                        .get(ax + 2)
                        .map_or(ElementType::S32, |s| s.element_type);
                    let raw_idx = if idx_ty.is_integer() {
                        idx_ty
                            .unpack_to_i128_vec(idx_bytes)
                            .first()
                            .copied()
                            .unwrap_or(0)
                    } else {
                        #[allow(clippy::cast_possible_truncation)]
                        let as_i = idx_ty
                            .unpack_to_f64_vec(idx_bytes)
                            .first()
                            .copied()
                            .unwrap_or(0.0) as i128;
                        as_i
                    };
                    let dim_ext =
                        usize::try_from(in_sh.dims.get(ax).copied().unwrap_or(1)).unwrap_or(1);
                    let sl_ext =
                        usize::try_from(upd_sh.dims.get(ax).copied().unwrap_or(1)).unwrap_or(1);
                    let max_start = dim_ext.saturating_sub(sl_ext);
                    let clamped = usize::try_from(raw_idx.max(0))
                        .unwrap_or(max_start)
                        .min(max_start);
                    starts.push(clamped);
                }
                let upd_bytes = operands.get(1).copied().unwrap_or(&[]);
                let upd_cnt = upd_sh.element_count();
                if out_elem_type.is_integer() {
                    let mut dst_i = in_elem_type.unpack_to_i128_vec(b0);
                    let upd_i = upd_sh.element_type.unpack_to_i128_vec(upd_bytes);
                    for ui in 0..upd_cnt {
                        let mut c = upd_sh.linear_to_coords(ui);
                        for (ax, slot) in c.iter_mut().enumerate() {
                            *slot += starts.get(ax).copied().unwrap_or(0);
                        }
                        let li = in_sh.coords_to_linear(&c).unwrap_or(usize::MAX);
                        if let Some(d_slot) = dst_i.get_mut(li) {
                            *d_slot = upd_i.get(ui).copied().unwrap_or(0);
                        }
                    }
                    return out_elem_type.pack_from_i128_slice(&dst_i);
                }
                let mut dst_f = in_elem_type.unpack_to_f64_vec(b0);
                let upd_f = upd_sh.element_type.unpack_to_f64_vec(upd_bytes);
                for ui in 0..upd_cnt {
                    let mut c = upd_sh.linear_to_coords(ui);
                    for (ax, slot) in c.iter_mut().enumerate() {
                        *slot += starts.get(ax).copied().unwrap_or(0);
                    }
                    let li = in_sh.coords_to_linear(&c).unwrap_or(usize::MAX);
                    if let Some(d_slot) = dst_f.get_mut(li) {
                        *d_slot = upd_f.get(ui).copied().unwrap_or(0.0);
                    }
                }
                return out_elem_type.pack_from_f64_slice(&dst_f);
            }
            TpuOpCode::Convolution => {
                let v0 = in_elem_type.unpack_to_f64_vec(b0);
                let v1 = in_elem_type.unpack_to_f64_vec(operands.get(1).copied().unwrap_or(&[]));
                return Self::eval_convolution_nd(out_elem_type, &v0, &v1, &bundle.attrs);
            }
            TpuOpCode::Fft => {
                let vals = in_elem_type.unpack_to_f64_vec(b0);
                return Self::eval_fft_with_mode(
                    out_elem_type,
                    &vals,
                    &bundle.attrs.custom_call_target,
                );
            }
            TpuOpCode::BatchNormInference
            | TpuOpCode::BatchNormTraining
            | TpuOpCode::BatchNormGrad => {
                return Self::eval_batch_norm(bundle.opcode, out_elem_type, operands);
            }
            TpuOpCode::SelectAndScatter => {
                return Self::eval_select_and_scatter_nd(out_elem_type, operands, &bundle.attrs);
            }
            TpuOpCode::While => {
                let mut cur = b0.to_vec();
                let max_iters = if bundle.attrs.feature_index > 1 {
                    bundle.attrs.feature_index.min(1024)
                } else {
                    8
                };
                if let [cond_prog, body_prog, ..] = bundle.attrs.sub_computations.as_slice() {
                    for _ in 0..max_iters {
                        let mut cond_state = cur.clone();
                        for sb in cond_prog {
                            cond_state =
                                Self::eval_bundle_with_attrs(sb, out_elem_type, &[&cond_state]);
                        }
                        if cond_state.iter().all(|&b| b == 0) {
                            break;
                        }
                        for sb in body_prog {
                            cur = Self::eval_bundle_with_attrs(sb, out_elem_type, &[&cur]);
                        }
                    }
                    return cur;
                }
                for sub_prog in &bundle.attrs.sub_computations {
                    for sub_b in sub_prog {
                        cur = Self::eval_bundle_with_attrs(sub_b, out_elem_type, &[&cur]);
                    }
                }
                return cur;
            }
            TpuOpCode::Call => {
                let mut cur = b0.to_vec();
                let aux = operands.get(1).copied().unwrap_or(&[]);
                for sub_prog in &bundle.attrs.sub_computations {
                    for sub_b in sub_prog {
                        cur = if aux.is_empty() {
                            Self::eval_bundle_with_attrs(sub_b, out_elem_type, &[&cur])
                        } else {
                            Self::eval_bundle_with_attrs(sub_b, out_elem_type, &[&cur, aux])
                        };
                    }
                }
                return cur;
            }
            TpuOpCode::Conditional => {
                let num_branches = bundle.attrs.sub_computations.len();
                let (branch_idx, arg_idx) = if num_branches > 2 {
                    let raw_idx = ElementType::S32
                        .unpack_to_i64_vec(b0)
                        .first()
                        .copied()
                        .unwrap_or(0)
                        .max(0);
                    let clamped = usize::try_from(raw_idx)
                        .unwrap_or(0)
                        .min(num_branches.saturating_sub(1));
                    (clamped, (clamped + 1).min(operands.len().saturating_sub(1)))
                } else {
                    let pred = in_elem_type
                        .unpack_to_f64_vec(b0)
                        .first()
                        .copied()
                        .unwrap_or(0.0);
                    let idx = usize::from(pred == 0.0).min(num_branches.saturating_sub(1));
                    (idx, 1)
                };
                let mut cur = operands.get(arg_idx).copied().unwrap_or(b0).to_vec();
                for sb in bundle
                    .attrs
                    .sub_computations
                    .get(branch_idx)
                    .iter()
                    .flat_map(|p| p.iter())
                {
                    cur = Self::eval_bundle_with_attrs(sb, out_elem_type, &[&cur]);
                }
                return cur;
            }
            TpuOpCode::CustomCall => {
                if emulator::is_flash_attention_bwd_dq_custom_call_target(
                    bundle.attrs.custom_call_target.as_str(),
                ) {
                    return emulator::eval_flash_attention_bwd_dq_custom_call_bytes(
                        operands,
                        &bundle.attrs,
                        out_elem_type,
                    );
                }
                if emulator::is_paged_kv_decode_custom_call_target(
                    bundle.attrs.custom_call_target.as_str(),
                ) && let Ok(paged_bytes) = emulator::eval_paged_kv_decode_custom_call_bytes(
                    operands,
                    &bundle.attrs,
                    out_elem_type,
                ) {
                    return paged_bytes;
                }
                if let Some(Ok(custom_bytes)) = invoke_custom_call_handler(
                    &bundle.attrs.custom_call_target,
                    operands,
                    &bundle.attrs,
                ) {
                    return custom_bytes;
                }
                if matches!(
                    bundle.attrs.custom_call_target.as_str(),
                    "Sharding"
                        | "SPMDFullToShardShape"
                        | "SPMDShardToFullShape"
                        | "xla.sdy.GlobalToLocalShape"
                        | "xla.sdy.LocalToGlobalShape"
                ) {
                    return Self::copy_bytes_into_recycled_hbm_slab(b0, b0.len());
                }
                if bundle.attrs.custom_call_target.contains("SparseCore") {
                    let v0 = out_elem_type.unpack_to_f64_vec(b0);
                    let dim = v0.len().max(1);
                    let mut sc_vm = SparseCoreVmState::new(0, 4, dim, 1.0);
                    for (slot, &w) in sc_vm.table_weights.iter_mut().zip(v0.iter()) {
                        #[allow(clippy::cast_possible_truncation)]
                        {
                            *slot = w as f32;
                        }
                    }
                    let grad_bytes = operands.get(1).copied().unwrap_or(b0);
                    #[allow(clippy::cast_possible_truncation)]
                    let grads: Vec<f32> = out_elem_type
                        .unpack_to_f64_vec(grad_bytes)
                        .into_iter()
                        .map(|x| x as f32)
                        .collect();
                    sc_vm.sparse_scatter_update(
                        &[0],
                        &grads,
                        SparseCoreOptimizer::Adagrad {
                            learning_rate: 0.1,
                            epsilon: 1e-6,
                        },
                    );
                    let gathered: Vec<f64> = sc_vm
                        .sparse_gather(&[0])
                        .into_iter()
                        .map(f64::from)
                        .collect();
                    return out_elem_type.pack_from_f64_slice(&gathered);
                }
                let lower_t = bundle.attrs.custom_call_target.to_ascii_lowercase();
                if lower_t.contains("qr") || lower_t.contains("eigh") || lower_t.contains("lu") {
                    return Self::eval_linalg_custom_call(
                        &bundle.attrs.custom_call_target,
                        out_elem_type,
                        b0,
                    );
                }
            }
            _ => {}
        }
        Self::eval_bundle(bundle.opcode, out_elem_type, operands)
    }
}

/// Coverage tests for medium-range `S32` comparison and Pallas paged-KV `CustomCall` dispatch.
#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod bundle_dispatch_tail_cov_tests {
    #[allow(clippy::wildcard_imports)]
    use super::*;
    use crate::compiler::TpuInstructionBundle;

    /// Builds a test [`Shape`] with default TPU tiled layout.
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

    /// Verifies synchronous `256 <= n < 262_144` `S32 -> Pred` comparison and paged-KV `CustomCall` dispatch.
    #[test]
    fn test_s32_compare_medium_range_and_paged_kv_custom_call() {
        let n = 256_usize;
        let mut lhs_bytes = vec![0_u8; n * 4];
        lhs_bytes
            .get_mut(4..8)
            .unwrap_or(&mut [])
            .copy_from_slice(&7_i32.to_le_bytes());
        let rhs_bytes = 0_i32.to_le_bytes();
        let cmp_bundle = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::CompareEq,
            operand_slots: vec![0, 1],
            output_slot: 2,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![
                    make_shape(ElementType::S32, vec![256]),
                    make_shape(ElementType::S32, vec![1]),
                ],
                output_shape: Some(make_shape(ElementType::Pred, vec![256])),
                ..InstructionAttrs::default()
            },
        };
        let cmp_out = SimulatedTpuHal::eval_bundle_with_attrs(
            &cmp_bundle,
            ElementType::Pred,
            &[&lhs_bytes, &rhs_bytes],
        );
        assert_eq!(cmp_out.len(), n);
        assert_eq!(cmp_out.first().copied(), Some(1));
        assert_eq!(cmp_out.get(1).copied(), Some(0));

        let q_bytes = vec![0_u8; 4 * 4];
        let kv_bytes = vec![0_u8; 16 * 2 * 4 * 4];
        let bt_bytes = 0_i32.to_le_bytes();
        let cl_bytes = 1_i32.to_le_bytes();
        let paged_ok_bundle = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::CustomCall,
            operand_slots: vec![0, 1, 2, 3],
            output_slot: 4,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                custom_call_target: String::from("pallas_ragged_paged_attention"),
                input_shapes: vec![
                    make_shape(ElementType::F32, vec![1, 1, 4]),
                    make_shape(ElementType::F32, vec![1, 16, 2, 4]),
                    make_shape(ElementType::S32, vec![1, 1]),
                    make_shape(ElementType::S32, vec![1]),
                ],
                output_shape: Some(make_shape(ElementType::F32, vec![1, 1, 4])),
                ..InstructionAttrs::default()
            },
        };
        let paged_out = SimulatedTpuHal::eval_bundle_with_attrs(
            &paged_ok_bundle,
            ElementType::F32,
            &[&q_bytes, &kv_bytes, &bt_bytes, &cl_bytes],
        );
        assert_eq!(paged_out.len(), 16);

        let paged_err_bundle = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::CustomCall,
            operand_slots: vec![0],
            output_slot: 1,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                custom_call_target: String::from("pallas_ragged_paged_attention"),
                ..InstructionAttrs::default()
            },
        };
        let fallback_out = SimulatedTpuHal::eval_bundle_with_attrs(
            &paged_err_bundle,
            ElementType::F32,
            &[&q_bytes],
        );
        assert_eq!(fallback_out, q_bytes);

        let fa_dq_bundle = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::CustomCall,
            operand_slots: vec![0, 1, 2, 3],
            output_slot: 4,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                custom_call_target: String::from(
                    emulator::FLASH_ATTENTION_BWD_DQ_CUSTOM_CALL_TARGET,
                ),
                input_shapes: vec![
                    make_shape(ElementType::F32, vec![1, 1, 2, 4]),
                    make_shape(ElementType::F32, vec![1, 1, 2, 4]),
                    make_shape(ElementType::F32, vec![1, 1, 2, 4]),
                    make_shape(ElementType::F32, vec![1, 1, 2, 4]),
                ],
                output_shape: Some(make_shape(ElementType::F32, vec![1, 1, 2, 4])),
                ..InstructionAttrs::default()
            },
        };
        let fa_tensor = vec![0_u8; 2 * 4 * 4];
        let fa_dq_out = SimulatedTpuHal::eval_bundle_with_attrs(
            &fa_dq_bundle,
            ElementType::F32,
            &[&fa_tensor, &fa_tensor, &fa_tensor, &fa_tensor],
        );
        assert_eq!(fa_dq_out.len(), 2 * 4 * 4);
    }
}
