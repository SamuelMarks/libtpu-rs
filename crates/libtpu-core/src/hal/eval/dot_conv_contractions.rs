//! Tensor permutation/transpose odometers, `DotGeneral`, `Ironwood` `MX`, and N-D `Convolution`.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

impl SimulatedTpuHal {
    /// Permutes `op_bytes` of [`ElementType`] `et` according to `perm_map`,
    ///
    /// copying raw element bytes directly without intermediate `Vec<f64>`/`Vec<i128>` unpacking whenever `op_bytes` is full-sized.
    ///
    /// # Arguments
    ///
    /// * `et` - Operand [`ElementType`].
    /// * `op_bytes` - Source operand byte slice.
    /// * `perm_map` - Destination-to-source element index map (`perm_map[dst] = src`).
    pub(super) fn permute_tensor_bytes_with_map(
        et: ElementType,
        op_bytes: &[u8],
        perm_map: &[usize],
    ) -> Vec<u8> {
        let bw = et.byte_size();
        if !matches!(et, ElementType::S4 | ElementType::U4)
            && op_bytes.len() >= perm_map.len().saturating_mul(bw)
        {
            let mut out = vec![0_u8; perm_map.len().saturating_mul(bw)];
            for (dst_i, &src_i) in perm_map.iter().enumerate() {
                let d_off = dst_i * bw;
                let s_off = src_i * bw;
                let s_sl = op_bytes.get(s_off..s_off + bw).unwrap_or(&[]);
                out.get_mut(d_off..d_off + s_sl.len())
                    .unwrap_or(&mut [])
                    .copy_from_slice(s_sl);
            }
            return out;
        }
        if et.is_integer() {
            let src_i = et.unpack_to_i128_vec(op_bytes);
            let dst_i: Vec<i128> = perm_map
                .iter()
                .map(|&si| src_i.get(si).copied().unwrap_or(0))
                .collect();
            et.pack_from_i128_slice(&dst_i)
        } else {
            let src_f = et.unpack_to_f64_vec(op_bytes);
            let dst_f: Vec<f64> = perm_map
                .iter()
                .map(|&si| src_f.get(si).copied().unwrap_or(0.0))
                .collect();
            et.pack_from_f64_slice(&dst_f)
        }
    }

    /// Evaluates N-dimensional `stablehlo.sort` along any dimension (`attrs.reduce_dims.first()`)
    /// with ascending or descending comparator regions and variadic key-value co-sorting.
    ///
    /// # Arguments
    ///
    /// * `out_elem_type` - Output [`ElementType`].
    /// * `in_elem_type` - Primary key [`ElementType`].
    /// * `operands` - Slice of 1 or more operand byte buffers (`[keys, values...]`).
    /// * `attrs` - [`InstructionAttrs`] with `input_shapes`, `reduce_dims`, and `sub_computations`.
    #[must_use]
    pub fn eval_sort_nd(
        out_elem_type: ElementType,
        in_elem_type: ElementType,
        operands: &[&[u8]],
        attrs: &InstructionAttrs,
    ) -> Vec<u8> {
        let b0 = operands.first().copied().unwrap_or(&[]);
        let descending = attrs
            .sort_comparator
            .is_some_and(crate::compiler::opcode::SortComparatorKind::is_descending)
            || attrs.comparison_direction == "GT"
            || attrs.comparison_direction == "GE";
        let elem_bw = in_elem_type.byte_size().max(1);
        let fallback_len = if matches!(in_elem_type, ElementType::S4 | ElementType::U4) {
            b0.len().saturating_mul(2)
        } else {
            b0.len() / elem_bw
        }
        .max(1);
        let default_sh = Shape {
            element_type: in_elem_type,
            dims: vec![i64::try_from(fallback_len).unwrap_or(1)],
            dynamic_dims: vec![false],
            layout: MemoryLayout::default_tpu_tiled(1),
        };
        let in_sh = attrs.input_shapes.first().unwrap_or(&default_sh);
        let rank = in_sh.rank().max(1);
        let sort_axis = attrs
            .reduce_dims
            .first()
            .copied()
            .unwrap_or(rank - 1)
            .min(rank - 1);
        let perm_map =
            Self::compute_nd_sort_permutation(in_sh, sort_axis, in_elem_type, b0, descending);
        let target_bytes = if attrs.tuple_index == 1 {
            operands.get(1).copied().unwrap_or(b0)
        } else {
            b0
        };
        Self::permute_tensor_bytes_with_map(out_elem_type, target_bytes, &perm_map)
    }

    /// Evaluates a general `N x N` lower-triangular linear system (`L * X = B`) via forward substitution,
    /// or diagonal division for non-square buffers.
    ///
    /// # Arguments
    ///
    /// * `v0` - Unpacked lower-triangular matrix `L`.
    /// * `v1` - Unpacked right-hand side matrix `B`.
    pub(crate) fn eval_triangular_solve(v0: &[f64], v1: &[f64]) -> Vec<f64> {
        let len = v0.len().min(v1.len());
        let mut n = 2_usize;
        while n.saturating_mul(n) < len {
            n += 1;
        }
        if n.saturating_mul(n) == len {
            let mut x_mat = vec![0.0_f64; len];
            for col in 0..n {
                for row in 0..n {
                    let mut sum = v1.get(row * n + col).copied().unwrap_or(0.0);
                    for k in 0..row {
                        let l_rk = v0.get(row * n + k).copied().unwrap_or(0.0);
                        let x_kc = x_mat.get(k * n + col).copied().unwrap_or(0.0);
                        sum = l_rk.mul_add(-x_kc, sum);
                    }
                    let diag = v0.get(row * n + row).copied().unwrap_or(1.0);
                    let denom = if diag.abs() < 1e-12 { 1.0 } else { diag };
                    x_mat
                        .get_mut(row * n + col)
                        .into_iter()
                        .for_each(|slot| *slot = sum / denom);
                }
            }
            return x_mat;
        }
        v0.iter()
            .zip(v1.iter())
            .map(|(&l, &b)| b / if l.abs() < 1e-12 { 1.0 } else { l })
            .collect()
    }

    /// Evaluates a single unary operation across `input_bytes` for exact 64-bit integer [`ElementType`]s
    /// (`S64` and `U64`) without intermediate `f64` precision loss.
    ///
    /// # Arguments
    ///
    /// * `opcode` - Unary [`TpuOpCode`].
    /// * `elem_type` - 64-bit integer [`ElementType`] (`S64` or `U64`).
    /// * `input_bytes` - Source HBM byte buffer.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap
    )]
    pub(crate) fn eval_integer_unary_op(
        opcode: TpuOpCode,
        elem_type: ElementType,
        input_bytes: &[u8],
    ) -> Vec<u8> {
        let vals = elem_type.unpack_to_i128_vec(input_bytes);
        let bit_width = u32::try_from(elem_type.bit_size())
            .unwrap_or(64)
            .clamp(1, 64);
        let bit_mask = if bit_width >= 64 {
            u64::MAX
        } else {
            (1_u64 << bit_width) - 1
        };
        let mapped: Vec<i128> = match opcode {
            TpuOpCode::NegF32 => vals.iter().map(|&v| v.wrapping_neg()).collect(),
            TpuOpCode::Abs => vals.iter().map(|&v| v.wrapping_abs()).collect(),
            TpuOpCode::Sign => vals.iter().map(|&v| v.signum()).collect(),
            TpuOpCode::Not => vals
                .iter()
                .map(|&v| {
                    if elem_type == ElementType::Pred {
                        i128::from(v == 0)
                    } else {
                        !v
                    }
                })
                .collect(),
            TpuOpCode::PopulationCount => vals
                .iter()
                .map(|&v| i128::from(((v as u64) & bit_mask).count_ones()))
                .collect(),
            TpuOpCode::CountLeadingZeros => vals
                .iter()
                .map(|&v| {
                    i128::from(
                        ((v as u64) & bit_mask)
                            .leading_zeros()
                            .saturating_sub(64 - bit_width),
                    )
                })
                .collect(),
            TpuOpCode::Sort => {
                let mut sorted = vals;
                sorted.sort_unstable();
                sorted
            }
            TpuOpCode::TopK => {
                let mut desc = vals;
                desc.sort_unstable_by(|a, b| b.cmp(a));
                desc
            }
            TpuOpCode::Reverse => vals.iter().copied().rev().collect(),
            TpuOpCode::Iota => (0..vals.len()).map(|i| i as i128).collect(),
            TpuOpCode::ReduceMax => {
                let mx = vals.iter().copied().max().unwrap_or(0);
                vec![mx; vals.len()]
            }
            TpuOpCode::ReduceMin => {
                let mn = vals.iter().copied().min().unwrap_or(0);
                vec![mn; vals.len()]
            }
            TpuOpCode::ReduceSumF32 => {
                let sum = vals.iter().copied().fold(0_i128, i128::wrapping_add);
                vec![sum; vals.len()]
            }
            _ => return Vec::new(),
        };
        elem_type.pack_from_i128_slice(&mapped)
    }

    /// Evaluates a unary operation across `input_bytes` for complex [`ElementType`]s (`C64` and `C128`).
    ///
    /// # Arguments
    ///
    /// * `opcode` - Unary [`TpuOpCode`].
    /// * `elem_type` - Complex [`ElementType`] (`C64` or `C128`).
    /// * `input_bytes` - Source HBM byte buffer.
    pub(super) fn eval_complex_unary_op(
        opcode: TpuOpCode,
        elem_type: ElementType,
        input_bytes: &[u8],
    ) -> Vec<u8> {
        let pairs = elem_type.unpack_to_complex_vec(input_bytes);
        let mapped: Vec<(f64, f64)> = match opcode {
            TpuOpCode::NegF32 => pairs.iter().map(|&(re, im)| (-re, -im)).collect(),
            TpuOpCode::Abs => pairs.iter().map(|&(re, im)| (re.hypot(im), 0.0)).collect(),
            TpuOpCode::ExpF32 => pairs
                .iter()
                .map(|&(re, im)| {
                    let r = re.exp();
                    (r * im.cos(), r * im.sin())
                })
                .collect(),
            TpuOpCode::Log => pairs
                .iter()
                .map(|&(re, im)| (re.hypot(im).max(1e-24).ln(), im.atan2(re)))
                .collect(),
            TpuOpCode::Sqrt => pairs
                .iter()
                .map(|&(re, im)| {
                    let r = re.hypot(im).sqrt();
                    let theta = 0.5 * im.atan2(re);
                    (r * theta.cos(), r * theta.sin())
                })
                .collect(),
            TpuOpCode::Sine => pairs
                .iter()
                .map(|&(re, im)| (re.sin() * im.cosh(), re.cos() * im.sinh()))
                .collect(),
            TpuOpCode::Cosine => pairs
                .iter()
                .map(|&(re, im)| (re.cos() * im.cosh(), -re.sin() * im.sinh()))
                .collect(),
            TpuOpCode::TanhF32 => pairs
                .iter()
                .map(|&(re, im)| {
                    let denom = ((2.0 * re).cosh() + (2.0 * im).cos()).max(1e-24);
                    ((2.0 * re).sinh() / denom, (2.0 * im).sin() / denom)
                })
                .collect(),
            _ => return Vec::new(),
        };
        elem_type.pack_from_complex_slice(&mapped)
    }

    /// Evaluates a single unary operation across `input_bytes`.
    ///
    /// # Arguments
    ///
    /// * `opcode` - Unary [`TpuOpCode`].
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `input_bytes` - Source HBM byte buffer.
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::too_many_lines
    )]
    pub(crate) fn eval_unary_op(
        opcode: TpuOpCode,
        elem_type: ElementType,
        input_bytes: &[u8],
    ) -> Vec<u8> {
        if matches!(
            opcode,
            TpuOpCode::Identity
                | TpuOpCode::AllReduceSumF32
                | TpuOpCode::AllGather
                | TpuOpCode::ReduceScatter
                | TpuOpCode::CollectivePermute
                | TpuOpCode::AllToAll
                | TpuOpCode::CollectiveBroadcast
                | TpuOpCode::RaggedAllToAll
                | TpuOpCode::CustomCall
                | TpuOpCode::Reshape
                | TpuOpCode::DynamicReshape
                | TpuOpCode::DynamicBroadcastInDim
                | TpuOpCode::RealDynamicSlice
                | TpuOpCode::BitcastConvert
                | TpuOpCode::OptimizationBarrier
                | TpuOpCode::Tuple
                | TpuOpCode::GetTupleElement
                | TpuOpCode::Infeed
                | TpuOpCode::Outfeed
                | TpuOpCode::Send
                | TpuOpCode::Recv
                | TpuOpCode::SendDone
                | TpuOpCode::RecvDone
                | TpuOpCode::OutboundDma
                | TpuOpCode::WaitDma
                | TpuOpCode::SemaphoreSignal
                | TpuOpCode::SemaphoreWait
                | TpuOpCode::BroadcastInSublanes
                | TpuOpCode::While
                | TpuOpCode::Conditional
                | TpuOpCode::Call
        ) {
            return input_bytes.to_vec();
        }
        if elem_type.is_integer()
            || matches!(
                opcode,
                TpuOpCode::PopulationCount | TpuOpCode::CountLeadingZeros
            )
        {
            let int_out = Self::eval_integer_unary_op(opcode, elem_type, input_bytes);
            if !int_out.is_empty() {
                return int_out;
            }
        }
        if matches!(elem_type, ElementType::C64 | ElementType::C128) {
            let complex_out = Self::eval_complex_unary_op(opcode, elem_type, input_bytes);
            if !complex_out.is_empty() {
                return complex_out;
            }
        }
        if elem_type == ElementType::F32
            && let Some(eup_out) =
                vpu_eup_rom::try_eval_active_f32_eup_unary_op(opcode, input_bytes)
        {
            return eup_out;
        }
        if elem_type == ElementType::F32
            && input_bytes.len() >= 64
            && input_bytes.len() % 4 == 0
            && matches!(
                opcode,
                TpuOpCode::NegF32
                    | TpuOpCode::Abs
                    | TpuOpCode::ExpF32
                    | TpuOpCode::Expm1
                    | TpuOpCode::Log
                    | TpuOpCode::Log1p
                    | TpuOpCode::Sqrt
                    | TpuOpCode::Rsqrt
                    | TpuOpCode::TanhF32
                    | TpuOpCode::Logistic
                    | TpuOpCode::Sine
                    | TpuOpCode::Cosine
                    | TpuOpCode::Floor
                    | TpuOpCode::Ceil
                    | TpuOpCode::RoundNearestEven
                    | TpuOpCode::RoundNearestAfz
                    | TpuOpCode::Sign
            )
        {
            let n = input_bytes.len() / 4;
            let byte_total = n * 4;
            let mut out = emulator::take_uninit_large_hbm_slab_capacity(byte_total);
            let out_addr = out.as_mut_ptr() as usize;
            let vpu_prof = active_vpu_transcendental_profile();
            let apply_f32_shard = |start: usize, len: usize| {
                // SAFETY: Each `(start, len)` shard writes disjoint `[start*4 .. (start+len)*4)` bytes.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut((out_addr as *mut u8).add(start * 4), len * 4)
                };
                if opcode == TpuOpCode::ExpF32 {
                    let mut in_strip = [0.0_f32; 256];
                    let mut out_strip = [0.0_f32; 256];
                    let mut rel = 0_usize;
                    while rel < len {
                        let step = (len - rel).min(256);
                        let src_s = in_strip.get_mut(..step).unwrap_or(&mut []);
                        let dst_s = out_strip.get_mut(..step).unwrap_or(&mut []);
                        for (lane, slot_in) in src_s.iter_mut().enumerate() {
                            let off = (start + rel + lane) * 4;
                            *slot_in = f32::from_le_bytes(
                                *input_bytes
                                    .get(off..off + 4)
                                    .and_then(|s| s.first_chunk::<4>())
                                    .unwrap_or(&[0_u8; 4]),
                            );
                        }
                        Self::eval_fast_vectorizable_exp_f32_strip(src_s, dst_s);
                        dst.get_mut(rel * 4..(rel + step) * 4)
                            .unwrap_or(&mut [])
                            .copy_from_slice(bytemuck::cast_slice::<f32, u8>(dst_s));
                        rel += step;
                    }
                    return;
                }
                for (lane, dq) in dst.chunks_exact_mut(4).enumerate() {
                    let off = (start + lane) * 4;
                    let x = f32::from_le_bytes(
                        *input_bytes
                            .get(off..off + 4)
                            .and_then(|s| s.first_chunk::<4>())
                            .unwrap_or(&[0_u8; 4]),
                    );
                    let y = match opcode {
                        TpuOpCode::NegF32 => -x,
                        TpuOpCode::Abs => x.abs(),
                        TpuOpCode::Expm1 => Self::eval_expm1_taylor_pade_f32(x),
                        TpuOpCode::Log => Self::eval_log_ieee_f32(x),
                        TpuOpCode::Log1p => Self::eval_log1p_taylor_pade_f32(x),
                        TpuOpCode::Sqrt => {
                            vpu_eup_rom::eval_sqrt_with_profile_f32(vpu_prof, x.max(0.0))
                        }
                        TpuOpCode::Rsqrt => 1.0 / x.max(1e-12).sqrt(),
                        TpuOpCode::TanhF32 => vpu_eup_rom::eval_tanh_with_profile_f32(vpu_prof, x),
                        TpuOpCode::Logistic => {
                            vpu_eup_rom::eval_logistic_with_profile_f32(vpu_prof, x)
                        }
                        TpuOpCode::Sine => x.sin(),
                        TpuOpCode::Cosine => x.cos(),
                        TpuOpCode::Floor => x.floor(),
                        TpuOpCode::Ceil => x.ceil(),
                        TpuOpCode::RoundNearestEven => x.round_ties_even(),
                        TpuOpCode::RoundNearestAfz => x.round(),
                        _ => {
                            if x.is_nan() {
                                x
                            } else if x > 0.0 {
                                1.0
                            } else if x < 0.0 {
                                -1.0
                            } else {
                                0.0
                            }
                        }
                    };
                    dq.copy_from_slice(&y.to_le_bytes());
                }
            };
            if n >= 262_144 {
                active_gemm_worker_pool().execute_parallel_items(n, 65_536, |start, cnt| {
                    let len = cnt.min(n.saturating_sub(start));
                    apply_f32_shard(start, len);
                });
            } else {
                apply_f32_shard(0, n);
            }
            // SAFETY: All `n * 4` bytes `[0 .. byte_total)` were initialized across disjoint shards.
            unsafe {
                out.set_len(byte_total);
            }
            return out;
        }
        if elem_type == ElementType::Bf16
            && input_bytes.len() >= 128
            && (input_bytes.len() & 1) == 0
            && matches!(
                opcode,
                TpuOpCode::NegF32
                    | TpuOpCode::Abs
                    | TpuOpCode::ExpF32
                    | TpuOpCode::Expm1
                    | TpuOpCode::Log
                    | TpuOpCode::Log1p
                    | TpuOpCode::Sqrt
                    | TpuOpCode::Rsqrt
                    | TpuOpCode::TanhF32
                    | TpuOpCode::Logistic
                    | TpuOpCode::Sine
                    | TpuOpCode::Cosine
                    | TpuOpCode::Erf
                    | TpuOpCode::Floor
                    | TpuOpCode::Ceil
                    | TpuOpCode::RoundNearestEven
                    | TpuOpCode::RoundNearestAfz
                    | TpuOpCode::Sign
            )
        {
            let n = input_bytes.len() / 2;
            let byte_total = n * 2;
            let mut out = emulator::take_uninit_large_hbm_slab_capacity(byte_total);
            let out_addr = out.as_mut_ptr() as usize;
            let isa = SimdIsaLevel::detect_host();
            let vpu_prof = active_vpu_transcendental_profile();
            let apply_shard = |start: usize, len: usize| {
                // SAFETY: Each `(start, len)` shard writes disjoint `[start*2 .. (start+len)*2)` bytes.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut((out_addr as *mut u8).add(start * 2), len * 2)
                };
                let mut tmp = [0.0_f32; 256];
                let mut rel = 0_usize;
                while rel < len {
                    let step = (len - rel).min(256);
                    let sub_f = tmp.get_mut(..step).unwrap_or(&mut []);
                    for (lane, slot_f) in sub_f.iter_mut().enumerate() {
                        let off = (start + rel + lane) * 2;
                        let bits = u16::from_le_bytes(
                            *input_bytes
                                .get(off..off + 2)
                                .and_then(|s| s.first_chunk::<2>())
                                .unwrap_or(&[0_u8; 2]),
                        );
                        let x = f32::from_bits(u32::from(bits) << 16);
                        *slot_f = match opcode {
                            TpuOpCode::NegF32 => -x,
                            TpuOpCode::Abs => x.abs(),
                            TpuOpCode::ExpF32 => {
                                vpu_eup_rom::eval_exp_with_profile_f32(vpu_prof, x)
                            }
                            TpuOpCode::Expm1 => Self::eval_expm1_taylor_pade_f32(x),
                            TpuOpCode::Log => Self::eval_log_ieee_f32(x),
                            TpuOpCode::Log1p => Self::eval_log1p_taylor_pade_f32(x),
                            TpuOpCode::Sqrt => {
                                vpu_eup_rom::eval_sqrt_with_profile_f32(vpu_prof, x.max(0.0))
                            }
                            TpuOpCode::Rsqrt => 1.0 / x.max(1e-12).sqrt(),
                            TpuOpCode::TanhF32 => {
                                vpu_eup_rom::eval_tanh_with_profile_f32(vpu_prof, x)
                            }
                            TpuOpCode::Logistic => {
                                vpu_eup_rom::eval_logistic_with_profile_f32(vpu_prof, x)
                            }
                            TpuOpCode::Sine => x.sin(),
                            TpuOpCode::Cosine => x.cos(),
                            TpuOpCode::Erf => Self::eval_erf_f64(f64::from(x)) as f32,
                            TpuOpCode::Floor => x.floor(),
                            TpuOpCode::Ceil => x.ceil(),
                            TpuOpCode::RoundNearestEven => x.round_ties_even(),
                            TpuOpCode::RoundNearestAfz => x.round(),
                            _ => {
                                if x > 0.0 {
                                    1.0
                                } else if x < 0.0 {
                                    -1.0
                                } else {
                                    0.0
                                }
                            }
                        };
                    }
                    let dst_sub = dst.get_mut(rel * 2..(rel + step) * 2).unwrap_or(&mut []);
                    emulator::quantize_f32_slice_to_bf16_bytes_with_isa(sub_f, dst_sub, isa);
                    rel += step;
                }
            };
            if n >= 1_048_576 {
                active_gemm_worker_pool().execute_parallel_items(n, 262_144, |start, cnt| {
                    let len = cnt.min(n.saturating_sub(start));
                    apply_shard(start, len);
                });
            } else {
                apply_shard(0, n);
            }
            // SAFETY: All `n * 2` bytes `[0 .. byte_total)` were initialized across disjoint shards.
            unsafe {
                out.set_len(byte_total);
            }
            return out;
        }
        let vals = elem_type.unpack_to_f64_vec(input_bytes);
        let mapped: Vec<f64> = match opcode {
            TpuOpCode::ReplicaId | TpuOpCode::PartitionId | TpuOpCode::AfterAll => {
                vec![0.0; vals.len().max(1)]
            }
            TpuOpCode::GetDimensionSize => {
                vec![vals.len() as f64; vals.len().max(1)]
            }
            TpuOpCode::Real => vals.iter().step_by(2).copied().collect(),
            TpuOpCode::Imag => vals.iter().skip(1).step_by(2).copied().collect(),
            TpuOpCode::Conj => vals
                .iter()
                .enumerate()
                .map(|(idx, &v)| if idx % 2 == 1 { -v } else { v })
                .collect(),
            TpuOpCode::NegF32 => vals.iter().map(|&v| -v).collect(),
            TpuOpCode::ExpF32 => vals.iter().map(|&v| v.exp()).collect(),
            TpuOpCode::Expm1 => vals
                .iter()
                .copied()
                .map(Self::eval_expm1_taylor_pade_f64)
                .collect(),
            TpuOpCode::TanhF32 => vals.iter().map(|&v| v.tanh()).collect(),
            TpuOpCode::Acosh => vals.iter().copied().map(Self::eval_acosh_f64).collect(),
            TpuOpCode::Asinh => vals.iter().copied().map(Self::eval_asinh_f64).collect(),
            TpuOpCode::Atanh => vals.iter().copied().map(Self::eval_atanh_f64).collect(),
            TpuOpCode::Sinh => vals.iter().map(|&v| v.sinh()).collect(),
            TpuOpCode::Cosh => vals.iter().map(|&v| v.cosh()).collect(),
            TpuOpCode::Acos => vals.iter().map(|&v| v.clamp(-1.0, 1.0).acos()).collect(),
            TpuOpCode::Asin => vals.iter().map(|&v| v.clamp(-1.0, 1.0).asin()).collect(),
            TpuOpCode::Atan => vals.iter().map(|&v| v.atan()).collect(),
            TpuOpCode::Erf => vals.iter().map(|&v| Self::eval_erf_f64(v)).collect(),
            TpuOpCode::Erfc => vals.iter().map(|&v| Self::eval_erfc_f64(v)).collect(),
            TpuOpCode::ErfInv => vals.iter().map(|&v| Self::eval_erf_inv_f64(v)).collect(),
            TpuOpCode::Lgamma => vals
                .iter()
                .map(|&v| {
                    let z = v.abs().max(1e-6);
                    0.5_f64.mul_add(std::f64::consts::TAU.ln(), (z - 0.5).mul_add(z.ln(), -z))
                })
                .collect(),
            TpuOpCode::Digamma => vals
                .iter()
                .map(|&v| {
                    let z = v.abs().max(1e-6) + 6.0;
                    z.ln() - 1.0 / (2.0 * z)
                })
                .collect(),
            TpuOpCode::BesselI1e => vals
                .iter()
                .map(|&v| {
                    let ax = v.abs().max(1e-12);
                    v.signum() * (ax * 0.5) * (-ax).exp()
                })
                .collect(),
            TpuOpCode::ReducePrecision => vals
                .iter()
                .map(|&v| f64::from(half::bf16::from_f64(v).to_f32()))
                .collect(),
            TpuOpCode::Tan => vals.iter().map(|&v| v.tan()).collect(),
            TpuOpCode::Cbrt => vals.iter().map(|&v| v.cbrt()).collect(),
            TpuOpCode::Logistic => vals.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect(),
            TpuOpCode::Sign => vals
                .iter()
                .map(|&v| {
                    if v > 0.0 {
                        1.0
                    } else if v < 0.0 {
                        -1.0
                    } else {
                        0.0
                    }
                })
                .collect(),
            TpuOpCode::IsFinite => vals
                .iter()
                .map(|&v| f64::from(u8::from(v.is_finite())))
                .collect(),
            TpuOpCode::RoundNearestEven => vals.iter().map(|&v| v.round_ties_even()).collect(),
            TpuOpCode::RoundNearestAfz => vals.iter().map(|&v| v.round()).collect(),
            TpuOpCode::UniformQuantize => vals
                .iter()
                .map(|&v| (v * 127.0).round().clamp(-128.0, 127.0))
                .collect(),
            TpuOpCode::UniformDequantize => vals.iter().map(|&v| v / 127.0).collect(),
            TpuOpCode::Abs => vals.iter().map(|&v| v.abs()).collect(),
            TpuOpCode::Log => vals.iter().copied().map(Self::eval_log_ieee_f64).collect(),
            TpuOpCode::Log1p => vals
                .iter()
                .copied()
                .map(Self::eval_log1p_taylor_pade_f64)
                .collect(),
            TpuOpCode::Sqrt => vals.iter().map(|&v| v.max(0.0).sqrt()).collect(),
            TpuOpCode::Rsqrt => vals.iter().map(|&v| 1.0 / v.max(1e-12).sqrt()).collect(),
            TpuOpCode::Sine => vals.iter().map(|&v| v.sin()).collect(),
            TpuOpCode::Cosine => vals.iter().map(|&v| v.cos()).collect(),
            TpuOpCode::Floor => vals.iter().map(|&v| v.floor()).collect(),
            TpuOpCode::Ceil => vals.iter().map(|&v| v.ceil()).collect(),
            TpuOpCode::Not => vals
                .iter()
                .map(|&v| f64::from(u8::from(v == 0.0)))
                .collect(),
            TpuOpCode::Sort => {
                let mut sorted = vals;
                sorted.sort_by(f64::total_cmp);
                sorted
            }
            TpuOpCode::TopK => {
                let mut desc = vals;
                desc.sort_by(|a, b| b.total_cmp(a));
                desc
            }
            TpuOpCode::Cholesky => Self::eval_cholesky(&vals),
            TpuOpCode::Fft => Self::eval_fft(&vals),
            TpuOpCode::RngBitGenerator => {
                let seed = vals.first().copied().unwrap_or(1.0) as u32;
                let key = [seed, seed.wrapping_mul(0x9E37_79B9)];
                (0..vals.len())
                    .map(|i| {
                        let pair = Self::threefry2x32(key, [i as u32, 0]);
                        f64::from(pair[0] & 0xFFFF)
                    })
                    .collect()
            }
            TpuOpCode::ReduceWindow => vals
                .iter()
                .enumerate()
                .map(|(i, &v)| {
                    let next = vals.get(i + 1).copied().unwrap_or(v);
                    v.max(next)
                })
                .collect(),
            TpuOpCode::Iota | TpuOpCode::DynamicIota => (0..vals.len()).map(|i| i as f64).collect(),
            TpuOpCode::Reverse | TpuOpCode::RotateSublanes => vals.iter().copied().rev().collect(),
            TpuOpCode::ReduceMax => {
                let mx = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                vec![mx; vals.len()]
            }
            TpuOpCode::ReduceMin => {
                let mn = vals.iter().copied().fold(f64::INFINITY, f64::min);
                vec![mn; vals.len()]
            }
            _ => {
                let sum: f64 = vals.iter().sum();
                vec![sum; vals.len()]
            }
        };
        elem_type.pack_from_f64_slice(&mapped)
    }

    /// Evaluates a general N-dimensional matrix contraction (`dot_general`) when explicit
    /// contracting axes (`dot_lhs_contracting_dims` / `dot_rhs_contracting_dims`) are provided.
    ///
    /// # Arguments
    ///
    /// * `elem_type` - Output [`ElementType`].
    /// * `v0` - Unpacked LHS elements.
    /// * `v1` - Unpacked RHS elements.
    /// * `lhs_sh` - LHS operand [`Shape`].
    /// * `rhs_sh` - RHS operand [`Shape`].
    /// * `attrs` - [`crate::compiler::InstructionAttrs`] with contraction and batching axes.
    pub(super) fn eval_dot_general_nd(
        elem_type: ElementType,
        v0: &[f64],
        v1: &[f64],
        lhs_sh: &Shape,
        rhs_sh: &Shape,
        attrs: &InstructionAttrs,
    ) -> Vec<u8> {
        emulator::tiled_gemm::eval_dot_general_nd_tiled(elem_type, v0, v1, lhs_sh, rhs_sh, attrs)
    }

    /// Evaluates complex matrix multiplication on interleaved `[re, im]` `f64` slices.
    ///
    /// # Arguments
    ///
    /// * `elem_type` - Complex [`ElementType`] (`C64` or `C128`).
    /// * `v0` - Unpacked LHS interleaved complex scalars.
    /// * `v1` - Unpacked RHS interleaved complex scalars.
    pub(super) fn eval_complex_dot_general(
        elem_type: ElementType,
        v0: &[f64],
        v1: &[f64],
    ) -> Vec<u8> {
        let c0: Vec<num_complex::Complex64> = v0
            .chunks_exact(2)
            .map(|p| {
                num_complex::Complex64::new(
                    p.first().copied().unwrap_or(0.0),
                    p.get(1).copied().unwrap_or(0.0),
                )
            })
            .collect();
        let c1: Vec<num_complex::Complex64> = v1
            .chunks_exact(2)
            .map(|p| {
                num_complex::Complex64::new(
                    p.first().copied().unwrap_or(0.0),
                    p.get(1).copied().unwrap_or(0.0),
                )
            })
            .collect();
        let elem_len = c0.len().min(c1.len());
        let mut dim = 1_usize;
        while dim.saturating_mul(dim) < elem_len {
            dim += 1;
        }
        let (rows, inner, cols) = if dim.saturating_mul(dim) == elem_len {
            (dim, dim, dim)
        } else {
            (elem_len, 1, 1)
        };
        let mut out_complex = Vec::with_capacity(rows * cols * 2);
        for r in 0..rows {
            for c in 0..cols {
                let mut acc = num_complex::Complex64::new(0.0, 0.0);
                for idx in 0..inner {
                    let lv = c0
                        .get(r * inner + idx)
                        .copied()
                        .unwrap_or(num_complex::Complex64::new(0.0, 0.0));
                    let rv = c1
                        .get(idx * cols + c)
                        .copied()
                        .unwrap_or(num_complex::Complex64::new(0.0, 0.0));
                    acc += lv * rv;
                }
                out_complex.push(acc.re);
                out_complex.push(acc.im);
            }
        }
        elem_type.pack_from_f64_slice(&out_complex)
    }

    /// Evaluates a matrix contraction (`dot_general`) using a specific `OpenXLA` `PrecisionConfig.Algorithm` discriminant (`8 = ALG_DOT_BF16_BF16_F32_X3` 3-pass BF16 residual
    ///
    /// splitting, `9 = ALG_DOT_BF16_BF16_F32_X6` 6-pass BF16 FMA emulation, or standard `F32`/`F64`).
    ///
    /// # Arguments
    ///
    /// * `elem_type` - Output [`ElementType`].
    /// * `v0` - Unpacked LHS elements.
    /// * `v1` - Unpacked RHS elements.
    /// * `attrs` - [`crate::compiler::InstructionAttrs`] with input/output shapes and contraction axes.
    /// * `algorithm` - `PrecisionConfig.Algorithm` raw integer discriminant (`0..=12`).
    #[must_use]
    pub fn eval_dot_general_with_algorithm(
        elem_type: ElementType,
        v0: &[f64],
        v1: &[f64],
        attrs: &InstructionAttrs,
        algorithm: i32,
    ) -> Vec<u8> {
        let round_bf16 = |x: f64| -> f64 {
            #[allow(clippy::cast_possible_truncation)]
            let f = x as f32;
            let bits = f.to_bits();
            let rounded = (bits.wrapping_add(0x7FFF + ((bits >> 16) & 1))) & 0xFFFF_0000;
            f64::from(f32::from_bits(rounded))
        };
        if algorithm == 8 || algorithm == 9 {
            let a_hi: Vec<f64> = v0.iter().map(|&x| round_bf16(x)).collect();
            let a_lo: Vec<f64> = v0
                .iter()
                .zip(a_hi.iter())
                .map(|(&x, &hi)| round_bf16(x - hi))
                .collect();
            let b_hi: Vec<f64> = v1.iter().map(|&y| round_bf16(y)).collect();
            let b_lo: Vec<f64> = v1
                .iter()
                .zip(b_hi.iter())
                .map(|(&y, &hi)| round_bf16(y - hi))
                .collect();
            let p0 = elem_type
                .unpack_to_f64_vec(&Self::eval_dot_general(elem_type, &a_hi, &b_hi, attrs));
            let p1 = elem_type
                .unpack_to_f64_vec(&Self::eval_dot_general(elem_type, &a_hi, &b_lo, attrs));
            let p2 = elem_type
                .unpack_to_f64_vec(&Self::eval_dot_general(elem_type, &a_lo, &b_hi, attrs));
            let p3 = if algorithm == 9 {
                elem_type.unpack_to_f64_vec(&Self::eval_dot_general(elem_type, &a_lo, &b_lo, attrs))
            } else {
                vec![0.0; p0.len()]
            };
            let combined: Vec<f64> = p0
                .iter()
                .zip(p1.iter())
                .zip(p2.iter().zip(p3.iter()))
                .map(|((&v00, &v01), (&v10, &v11))| v00 + v01 + v10 + v11)
                .collect();
            return elem_type.pack_from_f64_slice(&combined);
        }
        Self::eval_dot_general(elem_type, v0, v1, attrs)
    }

    /// Evaluates a general N-dimensional matrix contraction (`dot_general`) supporting arbitrary batching dimensions (`dot_lhs_batch_dims`, `dot_rhs_batch_dims`),
    ///
    /// contracting dimensions (`dot_lhs_contracting_dims`, `dot_rhs_contracting_dims`), and free dimensions.
    ///
    /// # Arguments
    ///
    /// * `elem_type` - Output [`ElementType`].
    /// * `v0` - Unpacked LHS elements.
    /// * `v1` - Unpacked RHS elements.
    /// * `attrs` - [`crate::compiler::InstructionAttrs`] with input/output shapes and contraction axes.
    pub(crate) fn eval_dot_general(
        elem_type: ElementType,
        v0: &[f64],
        v1: &[f64],
        attrs: &InstructionAttrs,
    ) -> Vec<u8> {
        if let (Some(lhs_sh), Some(rhs_sh)) =
            (attrs.input_shapes.first(), attrs.input_shapes.get(1))
        {
            if !attrs.dot_lhs_contracting_dims.is_empty() {
                return Self::eval_dot_general_nd(elem_type, v0, v1, lhs_sh, rhs_sh, attrs);
            }
            let empty_rhs_and_batch_eq = (
                attrs.dot_rhs_contracting_dims.is_empty(),
                attrs.dot_lhs_batch_dims.len(),
            ) == (true, attrs.dot_rhs_batch_dims.len());
            let is_valid_outer_product = empty_rhs_and_batch_eq
                && attrs.output_shape.as_ref().is_some_and(|out_sh| {
                    out_sh.rank()
                        == lhs_sh
                            .rank()
                            .saturating_add(rhs_sh.rank())
                            .saturating_sub(attrs.dot_lhs_batch_dims.len())
                });
            if is_valid_outer_product {
                return Self::eval_dot_general_nd(elem_type, v0, v1, lhs_sh, rhs_sh, attrs);
            }
        }

        if matches!(elem_type, ElementType::C64 | ElementType::C128) {
            return Self::eval_complex_dot_general(elem_type, v0, v1);
        }

        let mut batch = 1_usize;
        let mut m = v0.len().min(v1.len());
        let mut k = 1_usize;
        let mut n = 1_usize;
        let mut d = 1_usize;
        while d.saturating_mul(d) < m {
            d += 1;
        }
        if d > 1 && d.saturating_mul(d) == m {
            m = d;
            k = d;
            n = d;
        }
        let lhs_dims = attrs
            .input_shapes
            .first()
            .map_or(&[][..], |s| s.dims.as_slice());
        let rhs_dims = attrs
            .input_shapes
            .get(1)
            .map_or(&[][..], |s| s.dims.as_slice());
        if lhs_dims.len() >= 2 && rhs_dims.len() >= 2 {
            let l_rank = lhs_dims.len();
            let r_rank = rhs_dims.len();
            let lhs_k_i64 = lhs_dims.get(l_rank - 1).copied().unwrap_or(0);
            let rhs_k_i64 = rhs_dims.get(r_rank - 2).copied().unwrap_or(-1);
            let m_i64 = lhs_dims.get(l_rank - 2).copied().unwrap_or(0);
            let n_i64 = rhs_dims.get(r_rank - 1).copied().unwrap_or(0);
            let out_matches = attrs
                .output_shape
                .as_ref()
                .filter(|out_sh| !out_sh.dims.is_empty())
                .is_none_or(|out_sh| {
                    let mut exp_dims = lhs_dims.get(..l_rank - 2).unwrap_or(&[]).to_vec();
                    exp_dims.push(m_i64);
                    exp_dims.push(n_i64);
                    out_sh.dims == exp_dims
                });
            if lhs_k_i64 == rhs_k_i64 && out_matches {
                batch = 1;
                for &bd in lhs_dims.iter().take(l_rank - 2) {
                    batch = batch.saturating_mul(usize::try_from(bd).unwrap_or(1));
                }
                m = usize::try_from(m_i64).unwrap_or(0);
                k = usize::try_from(lhs_k_i64).unwrap_or(0);
                n = usize::try_from(n_i64).unwrap_or(0);
            } else {
                let zero_bytes = attrs.output_shape.as_ref().map_or_else(
                    || elem_type.pack_from_f64_slice(&[]),
                    |s| vec![0_u8; s.unpadded_byte_size().0],
                );
                return zero_bytes;
            }
        }
        if elem_type == ElementType::F64
            || attrs.precision_mode == crate::types::PrecisionMode::ExactF64
        {
            let out_vals = emulator::tiled_gemm::batched_tiled_gemm_f64(v0, v1, batch, m, k, n);
            return elem_type.pack_from_f64_slice(&out_vals);
        }
        #[allow(clippy::cast_possible_truncation)]
        let v0_f32: Vec<f32> = v0.iter().map(|&x| x as f32).collect();
        #[allow(clippy::cast_possible_truncation)]
        let v1_f32: Vec<f32> = v1.iter().map(|&x| x as f32).collect();
        let eff_mode = if elem_type == ElementType::F32 {
            attrs.precision_mode
        } else {
            crate::types::PrecisionMode::HighestF32
        };
        let out_f32 = emulator::tiled_gemm::batched_tiled_gemm_f32_with_precision(
            &v0_f32, &v1_f32, batch, m, k, n, eff_mode, None,
        );
        emulator::tiled_gemm::pack_f32_to_bytes(elem_type, &out_f32)
    }

    /// Evaluates multi-dimensional edge and interior tensor padding (`stablehlo.pad`).
    ///
    /// # Arguments
    ///
    /// * `elem_type` - Output [`ElementType`].
    /// * `v0` - Unpacked operand tensor elements.
    /// * `pad_val` - Scalar padding value.
    /// * `attrs` - [`crate::compiler::InstructionAttrs`] with `pad_edge_low`, `pad_edge_high`, and `pad_interior`.
    pub(crate) fn eval_pad_with_attrs(
        elem_type: ElementType,
        v0: &[f64],
        pad_val: f64,
        attrs: &InstructionAttrs,
    ) -> Vec<u8> {
        let Some(in_sh) = attrs.input_shapes.first() else {
            let padded: Vec<f64> = v0.iter().map(|&x| x + pad_val).collect();
            return elem_type.pack_from_f64_slice(&padded);
        };
        let rank = in_sh.rank();
        let mut out_dims = Vec::with_capacity(rank);
        for axis in 0..rank {
            let d = usize::try_from(in_sh.dims.get(axis).copied().unwrap_or(1)).unwrap_or(1);
            let low = attrs.pad_edge_low.get(axis).copied().unwrap_or(0);
            let high = attrs.pad_edge_high.get(axis).copied().unwrap_or(0);
            let inter = attrs.pad_interior.get(axis).copied().unwrap_or(0);
            let span = d + d.saturating_sub(1) * inter + low + high;
            out_dims.push(i64::try_from(span).unwrap_or(1));
        }
        let out_sh = Shape {
            element_type: elem_type,
            dynamic_dims: vec![false; rank],
            layout: MemoryLayout::default_tpu_tiled(rank),
            dims: out_dims,
        };
        let out_count = out_sh.element_count();
        let mut out_vals = Vec::with_capacity(out_count);
        for dst_idx in 0..out_count {
            let dst_coords = out_sh.linear_to_coords(dst_idx);
            let mut src_coords = Vec::with_capacity(rank);
            let mut is_pad = false;
            for (axis, &dc) in dst_coords.iter().enumerate() {
                let d = usize::try_from(in_sh.dims.get(axis).copied().unwrap_or(1)).unwrap_or(1);
                let low = attrs.pad_edge_low.get(axis).copied().unwrap_or(0);
                let inter = attrs.pad_interior.get(axis).copied().unwrap_or(0);
                let stride = inter + 1;
                if dc < low {
                    is_pad = true;
                    break;
                }
                let shifted = dc - low;
                if shifted % stride != 0 {
                    is_pad = true;
                    break;
                }
                if (shifted / stride) >= d {
                    is_pad = true;
                    break;
                }
                src_coords.push(shifted / stride);
            }
            if is_pad {
                out_vals.push(pad_val);
            } else {
                let src_idx = in_sh.coords_to_linear(&src_coords).unwrap_or(0);
                out_vals.push(v0.get(src_idx).copied().unwrap_or(pad_val));
            }
        }
        elem_type.pack_from_f64_slice(&out_vals)
    }
}

/// Coverage tests for `>= 64`-byte `F32` unary shard dispatch and non-4-byte length fallback.
#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod dot_conv_contractions_cov_tests {
    #[allow(clippy::wildcard_imports)]
    use super::*;

    /// Verifies `>= 64`-byte `F32` unary shard arms (`Expm1`, `Log1p`, `Logistic`, `Round*`, `Sign`) and misaligned fallback.
    #[test]
    fn test_f32_unary_shard_arms_and_unaligned_length_fallback() {
        // Non-multiple-of-4 byte slice >= 64 bytes exercises `input_bytes.len() % 4 == 0` false branch.
        let unaligned = [0_u8; 65];
        let unaligned_out =
            SimulatedTpuHal::eval_unary_op(TpuOpCode::Abs, ElementType::F32, &unaligned);
        assert_eq!(unaligned_out.len(), 64);

        let mut vals = [1.25_f32; 16];
        for (idx, v) in [
            (0_usize, f32::NAN),
            (1, 2.5_f32),
            (2, -2.5_f32),
            (3, 0.0_f32),
        ] {
            if let Some(slot) = vals.get_mut(idx) {
                *slot = v;
            }
        }
        let raw = bytemuck::cast_slice::<f32, u8>(&vals);
        for op in [
            TpuOpCode::Expm1,
            TpuOpCode::Log1p,
            TpuOpCode::Logistic,
            TpuOpCode::RoundNearestEven,
            TpuOpCode::RoundNearestAfz,
            TpuOpCode::Sign,
        ] {
            let out = SimulatedTpuHal::eval_unary_op(op, ElementType::F32, raw);
            assert_eq!(out.len(), 64);
        }
        let sign_out = SimulatedTpuHal::eval_unary_op(TpuOpCode::Sign, ElementType::F32, raw);
        let sign_f32: &[f32] = bytemuck::try_cast_slice(&sign_out).unwrap_or(&[]);
        assert!(sign_f32.first().is_some_and(|v| v.is_nan()));
        assert_eq!(
            sign_f32.get(1).copied().map(f32::to_bits),
            Some(1.0_f32.to_bits())
        );
        assert_eq!(
            sign_f32.get(2).copied().map(f32::to_bits),
            Some((-1.0_f32).to_bits())
        );
        assert_eq!(
            sign_f32.get(3).copied().map(f32::to_bits),
            Some(0.0_f32.to_bits())
        );
    }
}
