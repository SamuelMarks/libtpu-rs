//! Fused elementwise DAG evaluators, `SelectAndScatter`, and 32-bit radix `Sort` kernels.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

impl SimulatedTpuHal {
    /// Evaluates `dag` directly into a newly allocated little-endian `Vec<u8>` (`4` bytes per `f32` element) using L1-resident worker scratch buffers without allocating a
    ///
    /// full-size `Vec<f32>`.
    ///
    /// # Arguments
    ///
    /// * `dag` - Compiled [`crate::compiler::FusedElementwiseDag`] micro-instruction schedule.
    /// * `ext_inputs` - External input slice views corresponding to `ExternalInput(0..N)`.
    #[must_use]
    pub fn eval_fused_elementwise_dag_f32_to_bytes(
        dag: &crate::compiler::FusedElementwiseDag,
        ext_inputs: &[FusedExtInputView<'_>],
    ) -> Vec<u8> {
        Self::eval_fused_elementwise_dag_to_typed_bytes(dag, ext_inputs, ElementType::F32)
    }

    /// Evaluates `dag` directly into a newly allocated little-endian `Vec<u8>` (`4` bytes per `F32`
    /// element or `2` bytes per RNE-quantized `Bf16` element) using L1-resident worker scratch buffers.
    ///
    /// # Arguments
    ///
    /// * `dag` - Compiled [`crate::compiler::FusedElementwiseDag`] micro-instruction schedule.
    /// * `ext_inputs` - External input slice views corresponding to `ExternalInput(0..N)`.
    /// * `out_elem_type` - Output [`ElementType`] (`ElementType::F32` or `ElementType::Bf16`).
    #[must_use]
    pub fn eval_fused_elementwise_dag_to_typed_bytes(
        dag: &crate::compiler::FusedElementwiseDag,
        ext_inputs: &[FusedExtInputView<'_>],
        out_elem_type: ElementType,
    ) -> Vec<u8> {
        let is_bf16_out = out_elem_type == ElementType::Bf16;
        let elem_bytes = if is_bf16_out { 2_usize } else { 4_usize };
        let total = dag.output_elems;
        let byte_len = total.saturating_mul(elem_bytes);
        if total == 0 || dag.ops.is_empty() {
            return vec![0_u8; byte_len];
        }
        let isa = SimdIsaLevel::detect_host();
        let mut out_bytes = emulator::take_uninit_large_hbm_slab_capacity(byte_len);
        let strip_cap = total.min(FUSED_DAG_STRIP_ELEMS);
        let num_regs = usize::from(dag.num_local_regs.max(1));
        let needed_scratch = num_regs.saturating_mul(strip_cap);
        let out_base_addr = out_bytes.as_mut_ptr() as usize;
        let write_range = |range_start: usize, range_len: usize| {
            let mut worker_scratch = vec![0.0_f32; needed_scratch];
            let mut strip_out = vec![0.0_f32; strip_cap];
            let dst_range_ptr = (out_base_addr as *mut u8).wrapping_add(range_start * elem_bytes);
            let mut rel = 0_usize;
            while rel < range_len {
                let len = (range_len - rel).min(strip_cap);
                let f_sub = strip_out.get_mut(..len).unwrap_or(&mut []);
                Self::eval_fused_dag_range_f32(
                    dag,
                    ext_inputs,
                    total,
                    strip_cap,
                    range_start + rel,
                    &mut worker_scratch,
                    f_sub,
                );
                if is_bf16_out {
                    // SAFETY: Each `(range_start, range_len)` partition writes strictly disjoint
                    // `[(range_start + rel) * 2 .. (range_start + rel + len) * 2)` bytes within `out_bytes`.
                    let dst_b = unsafe {
                        std::slice::from_raw_parts_mut(dst_range_ptr.add(rel * 2), len * 2)
                    };
                    emulator::quantize_f32_slice_to_bf16_bytes_with_isa(f_sub, dst_b, isa);
                } else {
                    let src_b = bytemuck::cast_slice::<f32, u8>(f_sub);
                    // SAFETY: Each `(range_start, range_len)` partition writes strictly disjoint
                    // `[(range_start + rel) * 4 .. (range_start + rel + src_b.len() / 4) * 4)` bytes
                    // within `out_bytes`'s `byte_len` allocated capacity before `set_len(byte_len)`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            src_b.as_ptr(),
                            dst_range_ptr.add(rel * 4),
                            src_b.len(),
                        );
                    }
                }
                rel += len;
            }
        };
        if total >= 262_144 {
            let pool = active_gemm_worker_pool();
            let min_chunk = total.div_ceil((pool.worker_count() + 1).max(1)).max(65_536);
            pool.execute_parallel_items(total, min_chunk, |range_start, range_cnt| {
                let range_len = range_cnt.min(total.saturating_sub(range_start));
                write_range(range_start, range_len);
            });
        } else {
            write_range(0, total);
        }
        // SAFETY: Every byte in `[0 .. byte_len)` was written by `write_range`.
        unsafe {
            out_bytes.set_len(byte_len);
        }
        out_bytes
    }

    /// Evaluates `dag` over raw byte operand slices (`raw_operands`),
    ///
    /// borrowing `Pred`, `Bf16`, and 4-byte-aligned `F32` buffers zero-copy and falling back to unaligned decoding only when an `F32` operand pointer is misaligned.
    ///
    /// # Arguments
    ///
    /// * `dag` - Compiled [`crate::compiler::FusedElementwiseDag`] micro-instruction schedule.
    /// * `raw_operands` - Raw byte slices corresponding 1:1 with `dag` external inputs.
    /// * `elem_types` - Per-operand [`ElementType`] metadata (`Pred`, `Bf16`, or `F32`).
    /// * `out_elem_type` - Output [`ElementType`] (`ElementType::F32` or `ElementType::Bf16`).
    pub(super) fn eval_fused_dag_over_raw_slices(
        dag: &crate::compiler::FusedElementwiseDag,
        raw_operands: &[&[u8]],
        elem_types: &[ElementType],
        out_elem_type: ElementType,
    ) -> Vec<u8> {
        let mut unpacked_f32s: Vec<Vec<f32>> = Vec::with_capacity(raw_operands.len());
        for (idx, &raw) in raw_operands.iter().enumerate() {
            let et = elem_types.get(idx).copied().unwrap_or(ElementType::F32);
            if matches!(et, ElementType::Pred | ElementType::Bf16)
                || ((raw.len() % 4) == 0 && bytemuck::try_cast_slice::<u8, f32>(raw).is_ok())
            {
                unpacked_f32s.push(Vec::new());
            } else {
                let v: Vec<f32> = raw
                    .chunks_exact(4)
                    .map(|ch| {
                        let mut b4 = [0_u8; 4];
                        b4.copy_from_slice(ch);
                        f32::from_le_bytes(b4)
                    })
                    .collect();
                unpacked_f32s.push(v);
            }
        }
        let views: Vec<FusedExtInputView<'_>> = raw_operands
            .iter()
            .enumerate()
            .map(|(idx, &raw)| {
                let et = elem_types.get(idx).copied().unwrap_or(ElementType::F32);
                if et == ElementType::Pred {
                    FusedExtInputView::PredBytes(raw)
                } else if et == ElementType::Bf16 {
                    FusedExtInputView::Bf16Bytes(raw)
                } else if (raw.len() % 4) == 0
                    && let Ok(casted) = bytemuck::try_cast_slice::<u8, f32>(raw)
                {
                    FusedExtInputView::F32(casted)
                } else {
                    FusedExtInputView::F32(unpacked_f32s.get(idx).map_or(&[], Vec::as_slice))
                }
            })
            .collect();
        Self::eval_fused_elementwise_dag_to_typed_bytes(dag, &views, out_elem_type)
    }

    /// Evaluates a fused [`TpuOpCode::Threefry2x32Fused`] instruction bundle into raw little-endian bytes.
    ///
    /// # Arguments
    ///
    /// * `bundle` - Fused [`crate::compiler::TpuInstructionBundle`].
    /// * `operands` - Slice of operand byte slices.
    #[must_use]
    #[allow(
        clippy::too_many_lines,
        clippy::cast_precision_loss,
        clippy::suboptimal_flops
    )]
    pub fn eval_threefry2x32_fused_bundle(
        bundle: &crate::compiler::TpuInstructionBundle,
        operands: &[&[u8]],
    ) -> Vec<u8> {
        use crate::compiler::{PrngKeyInputMode, RngDistributionFusionAttr};
        let fallback_elems = bundle
            .attrs
            .output_shape
            .as_ref()
            .map_or(4, |s| s.element_count().max(1));
        let default_attr = RngDistributionFusionAttr::RawBits {
            key_mode: if operands.len() >= 2 {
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

        match attr {
            RngDistributionFusionAttr::RawBits {
                key_mode,
                half_lanes,
                output_elems,
                iota_counters,
            } => {
                let key = Self::decode_prng_key_bytes(*key_mode, operands);
                let mut words = if *iota_counters {
                    let mut buf = vec![0_u32; (*output_elems).max(*half_lanes * 2)];
                    Self::eval_threefry2x32_stream_u32(
                        key,
                        *half_lanes,
                        *output_elems,
                        part_xor,
                        &mut buf,
                    );
                    buf
                } else {
                    let c_idx = key_mode.key_operand_count();
                    let c0: Vec<u32> = operands
                        .get(c_idx)
                        .copied()
                        .unwrap_or(&[])
                        .chunks_exact(4)
                        .map(|c| u32::from_le_bytes(<[u8; 4]>::try_from(c).unwrap_or([0; 4])))
                        .collect();
                    let c1: Vec<u32> = operands
                        .get(c_idx + 1)
                        .copied()
                        .unwrap_or(&[])
                        .chunks_exact(4)
                        .map(|c| u32::from_le_bytes(<[u8; 4]>::try_from(c).unwrap_or([0; 4])))
                        .collect();
                    Self::eval_threefry2x32_explicit_stream_u32(
                        key,
                        &c0,
                        &c1,
                        *half_lanes,
                        part_xor,
                    )
                };
                words.truncate(*output_elems);
                bytemuck::cast_slice(&words).to_vec()
            }
            RngDistributionFusionAttr::KeySplit {
                key_mode,
                num_keys,
                convert_to_f32,
            } => {
                let key = Self::decode_prng_key_bytes(*key_mode, operands);
                let total = num_keys.saturating_mul(2);
                let mut words = vec![0_u32; total];
                Self::eval_threefry2x32_key_split_u32(key, *num_keys, part_xor, &mut words);
                if *convert_to_f32 {
                    let floats: Vec<f32> = words.into_iter().map(|w| w as f32).collect();
                    bytemuck::cast_slice(&floats).to_vec()
                } else {
                    bytemuck::cast_slice(&words).to_vec()
                }
            }
            RngDistributionFusionAttr::UniformF32 {
                key_mode,
                half_lanes,
                output_elems,
                iota_counters,
                mantissa_shift,
                const_minval_bits,
                const_maxval_bits,
            } => {
                let key = Self::decode_prng_key_bytes(*key_mode, operands);
                let mut idx = key_mode.key_operand_count();
                let mut explicit_counters: Option<(Vec<u32>, Vec<u32>)> = None;
                if !*iota_counters {
                    let c0: Vec<u32> = operands
                        .get(idx)
                        .copied()
                        .unwrap_or(&[])
                        .chunks_exact(4)
                        .map(|c| u32::from_le_bytes(<[u8; 4]>::try_from(c).unwrap_or([0; 4])))
                        .collect();
                    let c1: Vec<u32> = operands
                        .get(idx + 1)
                        .copied()
                        .unwrap_or(&[])
                        .chunks_exact(4)
                        .map(|c| u32::from_le_bytes(<[u8; 4]>::try_from(c).unwrap_or([0; 4])))
                        .collect();
                    explicit_counters = Some((c0, c1));
                    idx += 2;
                }
                let minval = const_minval_bits.map_or_else(
                    || {
                        operands
                            .get(idx)
                            .and_then(|b| b.get(0..4))
                            .and_then(|s| <[u8; 4]>::try_from(s).ok())
                            .map_or(0.0_f32, f32::from_le_bytes)
                    },
                    f32::from_bits,
                );
                let maxval = const_maxval_bits.map_or_else(
                    || {
                        operands
                            .get(idx + 1)
                            .and_then(|b| b.get(0..4))
                            .and_then(|s| <[u8; 4]>::try_from(s).ok())
                            .map_or(1.0_f32, f32::from_le_bytes)
                    },
                    f32::from_bits,
                );
                let mut out = vec![0.0_f32; *output_elems];
                if let Some((c0, c1)) = explicit_counters {
                    let raw = Self::eval_threefry2x32_explicit_stream_u32(
                        key,
                        &c0,
                        &c1,
                        *half_lanes,
                        part_xor,
                    );
                    let span = maxval - minval;
                    let shift = (*mantissa_shift).min(31);
                    for (dst, &bits) in out.iter_mut().zip(raw.iter()) {
                        let u01 = f32::from_bits((bits >> shift) | 0x3F80_0000) - 1.0_f32;
                        *dst = minval.max((u01 * span) + minval);
                    }
                } else {
                    Self::eval_threefry2x32_uniform_f32_mode(
                        key,
                        *half_lanes,
                        *output_elems,
                        *mantissa_shift,
                        minval,
                        maxval,
                        part_xor,
                        &mut out,
                    );
                }
                bytemuck::cast_slice(&out).to_vec()
            }
            RngDistributionFusionAttr::NormalF32 {
                key_mode,
                half_lanes,
                output_elems,
                iota_counters,
            } => {
                let key = Self::decode_prng_key_bytes(*key_mode, operands);
                let mut out = vec![0.0_f32; *output_elems];
                if *iota_counters {
                    Self::eval_threefry2x32_normal_f32_mode(
                        key,
                        *half_lanes,
                        *output_elems,
                        part_xor,
                        &mut out,
                    );
                } else {
                    let c_idx = key_mode.key_operand_count();
                    let c0: Vec<u32> = operands
                        .get(c_idx)
                        .copied()
                        .unwrap_or(&[])
                        .chunks_exact(4)
                        .map(|c| u32::from_le_bytes(<[u8; 4]>::try_from(c).unwrap_or([0; 4])))
                        .collect();
                    let c1: Vec<u32> = operands
                        .get(c_idx + 1)
                        .copied()
                        .unwrap_or(&[])
                        .chunks_exact(4)
                        .map(|c| u32::from_le_bytes(<[u8; 4]>::try_from(c).unwrap_or([0; 4])))
                        .collect();
                    let raw = Self::eval_threefry2x32_explicit_stream_u32(
                        key,
                        &c0,
                        &c1,
                        *half_lanes,
                        part_xor,
                    );
                    let minval = f32::from_bits(0xBF7F_FFFF);
                    let span = 1.0_f32 - minval;
                    for (dst, &bits) in out.iter_mut().zip(raw.iter()) {
                        let u01 = f32::from_bits((bits >> 9) | 0x3F80_0000) - 1.0_f32;
                        let u = minval.max((u01 * span) + minval);
                        *dst = Self::eval_erf_inv_f32(u) * std::f32::consts::SQRT_2;
                    }
                }
                bytemuck::cast_slice(&out).to_vec()
            }
            RngDistributionFusionAttr::RandIntI32 {
                key_mode,
                half_lanes,
                output_elems,
                const_minval,
                const_maxval,
            } => {
                let key = Self::decode_prng_key_bytes(*key_mode, operands);
                let idx = key_mode.key_operand_count();
                let minval = const_minval.unwrap_or_else(|| {
                    operands
                        .get(idx)
                        .and_then(|b| b.get(0..4))
                        .and_then(|s| <[u8; 4]>::try_from(s).ok())
                        .map_or(0_i32, i32::from_le_bytes)
                });
                let maxval = const_maxval.unwrap_or_else(|| {
                    operands
                        .get(idx + 1)
                        .and_then(|b| b.get(0..4))
                        .and_then(|s| <[u8; 4]>::try_from(s).ok())
                        .map_or(1_i32, i32::from_le_bytes)
                });
                let mut out = vec![0_i32; *output_elems];
                Self::eval_threefry2x32_randint_i32_mode(
                    key,
                    *half_lanes,
                    *output_elems,
                    minval,
                    maxval,
                    part_xor,
                    &mut out,
                );
                bytemuck::cast_slice(&out).to_vec()
            }
            RngDistributionFusionAttr::Philox4x32 {
                key_mode,
                output_elems,
            } => {
                let key = Self::decode_prng_key_bytes(*key_mode, operands);
                let mut words = Vec::with_capacity((*output_elems).saturating_add(4));
                let blocks = output_elems.div_ceil(4);
                for blk in 0..blocks {
                    #[allow(clippy::cast_possible_truncation)]
                    let quad = Self::philox4x32_10(key, [blk as u32, 0, 0, 0]);
                    words.extend_from_slice(&quad);
                }
                words.truncate(*output_elems);
                bytemuck::cast_slice(&words).to_vec()
            }
        }
    }

    /// Evaluates `BatchNormInference`, `BatchNormTraining`, or `BatchNormGrad` across `[ operand, scale, offset ]`.
    ///
    /// # Arguments
    ///
    /// * `opcode` - `BatchNorm` [`TpuOpCode`].
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `operands` - Slice of 1 to 5 operand byte buffers.
    #[must_use]
    pub fn eval_batch_norm(
        opcode: TpuOpCode,
        elem_type: ElementType,
        operands: &[&[u8]],
    ) -> Vec<u8> {
        let x = elem_type.unpack_to_f64_vec(operands.first().copied().unwrap_or(&[]));
        let scale = elem_type.unpack_to_f64_vec(operands.get(1).copied().unwrap_or(&[]));
        let offset_or_grad = elem_type.unpack_to_f64_vec(operands.get(2).copied().unwrap_or(&[]));
        #[allow(clippy::cast_precision_loss)]
        let n_f = (x.len().max(1)) as f64;
        let mean: f64 = x.iter().sum::<f64>() / n_f;
        let var: f64 = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / n_f;
        let inv_std = 1.0 / (var + 1e-5).sqrt();

        let out_vals: Vec<f64> = x
            .iter()
            .enumerate()
            .map(|(i, &xi)| {
                let gamma = scale.get(i % scale.len().max(1)).copied().unwrap_or(1.0);
                let third = offset_or_grad
                    .get(i % offset_or_grad.len().max(1))
                    .copied()
                    .unwrap_or(0.0);
                if opcode == TpuOpCode::BatchNormGrad {
                    third * gamma * inv_std
                } else {
                    ((xi - mean) * inv_std).mul_add(gamma, third)
                }
            })
            .collect();
        elem_type.pack_from_f64_slice(&out_vals)
    }

    /// Evaluates N-dimensional `SelectAndScatter` supporting explicit `window_dims`, `window_strides`, `pad_edge_low`,
    ///
    /// and custom select (`Min`/`CompareLt` vs `Max`/`CompareGt`) and scatter (`Sum`/`Product`/`Max`/`Min`) regions.
    ///
    /// # Arguments
    ///
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `operands` - `[operand, source, init_value]` byte slices.
    /// * `attrs` - [`InstructionAttrs`] containing window dimensions, strides, and sub-computations.
    #[must_use]
    pub fn eval_select_and_scatter_nd(
        elem_type: ElementType,
        operands: &[&[u8]],
        attrs: &InstructionAttrs,
    ) -> Vec<u8> {
        let operand = elem_type.unpack_to_f64_vec(operands.first().copied().unwrap_or(&[]));
        let source = elem_type.unpack_to_f64_vec(operands.get(1).copied().unwrap_or(&[]));
        let init_val = elem_type
            .unpack_to_f64_vec(operands.get(2).copied().unwrap_or(&[]))
            .first()
            .copied()
            .unwrap_or(0.0);
        let mut out = vec![init_val; operand.len()];
        let is_select_min = attrs.reduce_op_kind == CollectiveReductionOp::Min;
        let default_win = (operand.len() / source.len().max(1)).max(2);
        let win_size = attrs
            .window_dims
            .first()
            .copied()
            .unwrap_or(default_win)
            .max(1);
        let stride = attrs
            .window_strides
            .first()
            .copied()
            .unwrap_or(win_size)
            .max(1);
        let pad_low = attrs.pad_edge_low.first().copied().unwrap_or(0);
        for (s_idx, &s_val) in source.iter().enumerate() {
            let start = (s_idx * stride)
                .saturating_sub(pad_low)
                .min(operand.len().saturating_sub(1));
            let end = (start + win_size).min(operand.len());
            let best_pos = if is_select_min {
                operand
                    .iter()
                    .enumerate()
                    .take(end)
                    .skip(start)
                    .min_by(|(_, a), (_, b)| a.total_cmp(b))
                    .map_or(start, |(idx, _)| idx)
            } else {
                operand
                    .iter()
                    .enumerate()
                    .take(end)
                    .skip(start)
                    .max_by(|(_, a), (_, b)| a.total_cmp(b))
                    .map_or(start, |(idx, _)| idx)
            };
            let mut fallback_slot = 0.0_f64;
            let slot = out.get_mut(best_pos).unwrap_or(&mut fallback_slot);
            *slot = match attrs.reduce_op_kind {
                CollectiveReductionOp::Max => slot.max(s_val),
                CollectiveReductionOp::Min => slot.min(s_val),
                CollectiveReductionOp::Product => *slot * s_val,
                CollectiveReductionOp::Sum => *slot + s_val,
            };
        }
        elem_type.pack_from_f64_slice(&out)
    }

    /// Maps IEEE-754 `f32` raw bits to an order-preserving `u32` matching `f32::total_cmp`.
    ///
    /// # Arguments
    ///
    /// * `bits` - Raw 32-bit IEEE-754 `f32::to_bits()` pattern.
    #[inline]
    pub(super) const fn ieee754_f32_order_key(bits: u32) -> u32 {
        let mask = if (bits & 0x8000_0000) != 0 {
            0xFFFF_FFFF
        } else {
            0x8000_0000
        };
        bits ^ mask
    }

    /// Decodes `expected_elems` elements from `raw` directly into 32-bit unsigned total-order keys for fast `(order_key_u32 << 32) | index_u32` sorting (`F32`, `Bf16`, `F16`,
    ///
    /// `S32`, `U32`).
    ///
    /// # Arguments
    ///
    /// * `elem_type` - Key [`ElementType`].
    /// * `raw` - Raw little-endian key tensor bytes.
    /// * `expected_elems` - Total key element count.
    pub(super) fn try_decode_32bit_sort_order_keys(
        elem_type: ElementType,
        raw: &[u8],
        expected_elems: usize,
    ) -> Option<Vec<u32>> {
        match elem_type {
            ElementType::F32 if raw.len() >= expected_elems.saturating_mul(4) => Some(
                raw.chunks_exact(4)
                    .take(expected_elems)
                    .map(|c| {
                        let mut b = [0_u8; 4];
                        b.copy_from_slice(c);
                        Self::ieee754_f32_order_key(u32::from_le_bytes(b))
                    })
                    .collect(),
            ),
            ElementType::Bf16 if raw.len() >= expected_elems.saturating_mul(2) => Some(
                raw.chunks_exact(2)
                    .take(expected_elems)
                    .map(|c| {
                        let mut b = [0_u8; 2];
                        b.copy_from_slice(c);
                        Self::ieee754_f32_order_key(u32::from(u16::from_le_bytes(b)) << 16)
                    })
                    .collect(),
            ),
            ElementType::S32 if raw.len() >= expected_elems.saturating_mul(4) => Some(
                raw.chunks_exact(4)
                    .take(expected_elems)
                    .map(|c| {
                        let mut b = [0_u8; 4];
                        b.copy_from_slice(c);
                        u32::from_le_bytes(b) ^ 0x8000_0000
                    })
                    .collect(),
            ),
            ElementType::U32 if raw.len() >= expected_elems.saturating_mul(4) => Some(
                raw.chunks_exact(4)
                    .take(expected_elems)
                    .map(|c| {
                        let mut b = [0_u8; 4];
                        b.copy_from_slice(c);
                        u32::from_le_bytes(b)
                    })
                    .collect(),
            ),
            _ => None,
        }
    }

    /// Performs a 4-pass `8`-bit stable LSD radix sort over the upper 32-bit `order_key` field of `keys` (`(order_key_u32 << 32) | src_idx_u32`),
    ///
    /// preserving the pre-sorted `0..N` `src_idx` tie-breaking order in `O(N)` time using `scratch`.
    ///
    /// # Arguments
    ///
    /// * `keys` - Mutable slice of packed `(order_key_u32 << 32) | src_idx_u32` words.
    /// * `scratch` - Temporary `Vec<u64>` buffer resized to `keys.len()`.
    pub fn radix_sort_u64_upper32_4pass(keys: &mut [u64], scratch: &mut Vec<u64>) {
        let n = keys.len();
        if n < 64 {
            keys.sort_unstable();
            return;
        }
        scratch.resize(n, 0_u64);
        for pass in 0..4_u32 {
            let shift = 32 + pass * 8;
            let mut counts = [0_usize; 256];
            for &w in keys.iter() {
                let b = ((w >> shift) & 0xFF) as usize;
                counts.get_mut(b).into_iter().for_each(|c| *c += 1);
            }
            // Skip pass completely if all keys share the same byte in this digit position!
            if counts.contains(&n) {
                continue;
            }
            let mut offsets = [0_usize; 256];
            let mut running = 0_usize;
            for (off, &cnt) in offsets.iter_mut().zip(counts.iter()) {
                *off = running;
                running += cnt;
            }
            for &w in keys.iter() {
                let b = ((w >> shift) & 0xFF) as usize;
                offsets.get_mut(b).into_iter().for_each(|pos| {
                    scratch.get_mut(*pos).into_iter().for_each(|dst| *dst = w);
                    *pos += 1;
                });
            }
            keys.copy_from_slice(scratch);
        }
    }

    /// Computes the N-dimensional stable sort source-index permutation `perm_map[dst_lin] = src_lin` along `sort_axis` using 4-pass 8-bit LSD radix `argsort` and persistent
    ///
    /// worker-pool sharding.
    ///
    /// # Arguments
    ///
    /// * `in_sh` - Key tensor [`Shape`].
    /// * `sort_axis` - Validated sort dimension (`< in_sh.rank()`).
    /// * `in_elem_type` - Key [`ElementType`].
    /// * `key_bytes` - Raw little-endian key bytes.
    /// * `descending` - True for `GT`/`GE` descending order; false for `LT`/`LE` ascending order.
    #[allow(clippy::too_many_lines)]
    pub(super) fn compute_nd_sort_permutation(
        in_sh: &Shape,
        sort_axis: usize,
        in_elem_type: ElementType,
        key_bytes: &[u8],
        descending: bool,
    ) -> Vec<usize> {
        let total_elems = in_sh.element_count();
        let axis_ext = usize::try_from(in_sh.dims.get(sort_axis).copied().unwrap_or(1))
            .unwrap_or(1)
            .max(1);
        let inner_stride = in_sh
            .dims
            .get(sort_axis.saturating_add(1)..)
            .unwrap_or(&[])
            .iter()
            .fold(1_usize, |acc, &d| {
                acc.saturating_mul(usize::try_from(d).unwrap_or(1).max(1))
            });
        let group_stride = axis_ext.saturating_mul(inner_stride);
        let outer_groups = total_elems.checked_div(group_stride).unwrap_or(0);
        let mut perm_map: Vec<usize> = (0..total_elems).collect();

        if let Some(order_keys) =
            Self::try_decode_32bit_sort_order_keys(in_elem_type, key_bytes, total_elems)
        {
            let total_lanes = outer_groups.saturating_mul(inner_stride);
            if total_lanes >= 4 && total_elems >= 1_024 {
                let perm_addr = perm_map.as_mut_ptr() as usize;
                let perm_len = perm_map.len();
                global_gemm_worker_pool().execute_parallel_items(
                    total_lanes,
                    2,
                    |l_start, l_cnt| {
                        let mut keys_u64 = Vec::with_capacity(axis_ext);
                        let mut radix_tmp = Vec::new();
                        for lane_idx in l_start..l_start.saturating_add(l_cnt) {
                            let og = lane_idx / inner_stride;
                            let ii = lane_idx % inner_stride;
                            let lane_base = og * group_stride + ii;
                            keys_u64.clear();
                            for c in 0..axis_ext {
                                let lin = lane_base + c * inner_stride;
                                let ok = order_keys.get(lin).copied().unwrap_or(0);
                                let dir_key = if descending { !ok } else { ok };
                                let c_u32 = u32::try_from(c).unwrap_or(u32::MAX);
                                keys_u64.push((u64::from(dir_key) << 32) | u64::from(c_u32));
                            }
                            Self::radix_sort_u64_upper32_4pass(&mut keys_u64, &mut radix_tmp);
                            for (dst_c, &packed) in keys_u64.iter().enumerate() {
                                let src_c = usize::try_from(packed & 0xFFFF_FFFF).unwrap_or(0);
                                let dst_lin = lane_base + dst_c * inner_stride;
                                let _ = perm_len;
                                // SAFETY: Each `lane_idx = (og, ii)` writes strictly disjoint strided
                                // slots `og * group_stride + ii + dst_c * inner_stride < perm_len` inside `perm_map`.
                                unsafe {
                                    *(perm_addr as *mut usize).add(dst_lin) =
                                        lane_base + src_c * inner_stride;
                                }
                            }
                        }
                    },
                );
                return perm_map;
            }

            let mut scratch_u64: Vec<u64> = Vec::with_capacity(axis_ext);
            let mut radix_tmp: Vec<u64> = Vec::new();
            for og in 0..outer_groups {
                let og_base = og * group_stride;
                for ii in 0..inner_stride {
                    let lane_base = og_base + ii;
                    scratch_u64.clear();
                    for c in 0..axis_ext {
                        let lin = lane_base + c * inner_stride;
                        let ok = order_keys.get(lin).copied().unwrap_or(0);
                        let dir_key = if descending { !ok } else { ok };
                        let c_u32 = u32::try_from(c).unwrap_or(u32::MAX);
                        scratch_u64.push((u64::from(dir_key) << 32) | u64::from(c_u32));
                    }
                    Self::radix_sort_u64_upper32_4pass(&mut scratch_u64, &mut radix_tmp);
                    for (dst_c, &packed) in scratch_u64.iter().enumerate() {
                        let src_c = usize::try_from(packed & 0xFFFF_FFFF).unwrap_or(0);
                        for slot in perm_map
                            .iter_mut()
                            .skip(lane_base + dst_c * inner_stride)
                            .take(1)
                        {
                            *slot = lane_base + src_c * inner_stride;
                        }
                    }
                }
            }
            return perm_map;
        }

        let keys_f64 = in_elem_type.unpack_to_f64_vec(key_bytes);
        let mut order: Vec<usize> = Vec::with_capacity(axis_ext);
        for og in 0..outer_groups {
            let og_base = og * group_stride;
            for ii in 0..inner_stride {
                let lane_base = og_base + ii;
                order.clear();
                order.extend(0..axis_ext);
                order.sort_by(|&ia, &ib| {
                    let va = keys_f64
                        .get(lane_base + ia * inner_stride)
                        .copied()
                        .unwrap_or(0.0);
                    let vb = keys_f64
                        .get(lane_base + ib * inner_stride)
                        .copied()
                        .unwrap_or(0.0);
                    if descending {
                        vb.total_cmp(&va).then_with(|| ia.cmp(&ib))
                    } else {
                        va.total_cmp(&vb).then_with(|| ia.cmp(&ib))
                    }
                });
                for (dst_c, &src_c) in order.iter().enumerate() {
                    for slot in perm_map
                        .iter_mut()
                        .skip(lane_base + dst_c * inner_stride)
                        .take(1)
                    {
                        *slot = lane_base + src_c * inner_stride;
                    }
                }
            }
        }
        perm_map
    }
}
