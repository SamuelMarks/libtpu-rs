//! `Reduce`, `ReduceWindow`, `Pad`, `DynamicSlice`, `DynamicUpdateSlice`, and `While`/`Conditional`.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

impl SimulatedTpuHal {
    /// Evaluates an N-dimensional `Reduce` operation (`Sum`, `Max`, `Min`, `Product`) over unpacked
    /// `f64` values using [`StridedReductionPlan`] with zero coordinate heap allocations.
    ///
    /// # Arguments
    ///
    /// * `opcode` - Reduction [`TpuOpCode`].
    /// * `elem_type` - Output [`ElementType`].
    /// * `vals` - Unpacked operand tensor elements.
    /// * `attrs` - [`crate::compiler::InstructionAttrs`] with `reduce_dims` and input/output shapes.
    pub(super) fn eval_reduce_with_attrs(
        opcode: TpuOpCode,
        elem_type: ElementType,
        vals: &[f64],
        attrs: &InstructionAttrs,
    ) -> Vec<u8> {
        let effective_kind = resolve_effective_reduction_op(opcode, attrs.reduce_op_kind);
        let plan = StridedReductionPlan::from_attrs(vals.len(), attrs);
        let read_f64 = |i: usize| vals.get(i).copied().unwrap_or(0.0);
        let out_vals = match effective_kind {
            CollectiveReductionOp::Max => {
                plan.execute(vals.len(), f64::NEG_INFINITY, read_f64, f64::max)
            }
            CollectiveReductionOp::Min => {
                plan.execute(vals.len(), f64::INFINITY, read_f64, f64::min)
            }
            CollectiveReductionOp::Product => {
                plan.execute(vals.len(), 1.0_f64, read_f64, |a, b| a * b)
            }
            CollectiveReductionOp::Sum => plan.execute(vals.len(), 0.0_f64, read_f64, |a, b| a + b),
        };
        elem_type.pack_from_f64_slice(&out_vals)
    }

    /// Evaluates an N-dimensional `Reduce` operation directly over raw little-endian `&[u8]` slices (`F32`, `F64`, `Bf16`, `S32`,
    ///
    /// `S64`) via [`StridedReductionPlan`] without allocating an intermediate `Vec<f64>` copy of the input tensor.
    ///
    /// # Arguments
    ///
    /// * `opcode` - Reduction [`TpuOpCode`].
    /// * `in_elem_type` - Input operand [`ElementType`].
    /// * `out_elem_type` - Output result [`ElementType`].
    /// * `raw_bytes` - Raw little-endian input tensor bytes.
    /// * `attrs` - [`InstructionAttrs`] with `reduce_dims` and input/output shapes.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn eval_reduce_raw_bytes(
        opcode: TpuOpCode,
        in_elem_type: ElementType,
        out_elem_type: ElementType,
        raw_bytes: &[u8],
        attrs: &InstructionAttrs,
    ) -> Vec<u8> {
        let effective_kind = resolve_effective_reduction_op(opcode, attrs.reduce_op_kind);
        match (in_elem_type, out_elem_type) {
            (ElementType::F32, ElementType::F32) => {
                let avail = raw_bytes.len() / 4;
                let plan = StridedReductionPlan::from_attrs(avail, attrs);
                let read_f32 = |i: usize| -> f32 {
                    let off = i * 4;
                    raw_bytes
                        .get(off..off + 4)
                        .and_then(|s| <[u8; 4]>::try_from(s).ok())
                        .map_or(0.0_f32, f32::from_le_bytes)
                };
                let out_f32 = match effective_kind {
                    CollectiveReductionOp::Max => {
                        plan.execute(avail, f32::NEG_INFINITY, read_f32, f32::max)
                    }
                    CollectiveReductionOp::Min => {
                        plan.execute(avail, f32::INFINITY, read_f32, f32::min)
                    }
                    CollectiveReductionOp::Product => {
                        plan.execute(avail, 1.0_f32, read_f32, |a, b| a * b)
                    }
                    CollectiveReductionOp::Sum => {
                        plan.execute(avail, 0.0_f32, read_f32, |a, b| a + b)
                    }
                };
                emulator::pack_f32_to_bytes(ElementType::F32, &out_f32)
            }
            (ElementType::Bf16, ElementType::Bf16 | ElementType::F32) => {
                let avail = raw_bytes.len() / 2;
                let plan = StridedReductionPlan::from_attrs(avail, attrs);
                let read_bf16 = |i: usize| -> f32 {
                    let off = i * 2;
                    raw_bytes
                        .get(off..off + 2)
                        .and_then(|s| <[u8; 2]>::try_from(s).ok())
                        .map_or(0.0_f32, |b| {
                            f32::from_bits(u32::from(u16::from_le_bytes(b)) << 16)
                        })
                };
                let out_f32 = match effective_kind {
                    CollectiveReductionOp::Max => {
                        plan.execute(avail, f32::NEG_INFINITY, read_bf16, f32::max)
                    }
                    CollectiveReductionOp::Min => {
                        plan.execute(avail, f32::INFINITY, read_bf16, f32::min)
                    }
                    CollectiveReductionOp::Product => {
                        plan.execute(avail, 1.0_f32, read_bf16, |a, b| a * b)
                    }
                    CollectiveReductionOp::Sum => {
                        plan.execute(avail, 0.0_f32, read_bf16, |a, b| a + b)
                    }
                };
                emulator::pack_f32_to_bytes(out_elem_type, &out_f32)
            }
            (ElementType::F64, ElementType::F64) => {
                let avail = raw_bytes.len() / 8;
                let plan = StridedReductionPlan::from_attrs(avail, attrs);
                let read_f64 = |i: usize| -> f64 {
                    let off = i * 8;
                    raw_bytes
                        .get(off..off + 8)
                        .and_then(|s| <[u8; 8]>::try_from(s).ok())
                        .map_or(0.0_f64, f64::from_le_bytes)
                };
                let out_f64 = match effective_kind {
                    CollectiveReductionOp::Max => {
                        plan.execute(avail, f64::NEG_INFINITY, read_f64, f64::max)
                    }
                    CollectiveReductionOp::Min => {
                        plan.execute(avail, f64::INFINITY, read_f64, f64::min)
                    }
                    CollectiveReductionOp::Product => {
                        plan.execute(avail, 1.0_f64, read_f64, |a, b| a * b)
                    }
                    CollectiveReductionOp::Sum => {
                        plan.execute(avail, 0.0_f64, read_f64, |a, b| a + b)
                    }
                };
                let mut bytes = Vec::with_capacity(out_f64.len() * 8);
                for v in out_f64 {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
                bytes
            }
            (ElementType::S32, ElementType::S32) => {
                let avail = raw_bytes.len() / 4;
                let plan = StridedReductionPlan::from_attrs(avail, attrs);
                let read_i32 = |i: usize| -> i32 {
                    let off = i * 4;
                    raw_bytes
                        .get(off..off + 4)
                        .and_then(|s| <[u8; 4]>::try_from(s).ok())
                        .map_or(0_i32, i32::from_le_bytes)
                };
                let out_i32 = match effective_kind {
                    CollectiveReductionOp::Max => plan.execute(avail, i32::MIN, read_i32, i32::max),
                    CollectiveReductionOp::Min => plan.execute(avail, i32::MAX, read_i32, i32::min),
                    CollectiveReductionOp::Product => {
                        plan.execute(avail, 1_i32, read_i32, i32::wrapping_mul)
                    }
                    CollectiveReductionOp::Sum => {
                        plan.execute(avail, 0_i32, read_i32, i32::wrapping_add)
                    }
                };
                let mut bytes = Vec::with_capacity(out_i32.len() * 4);
                for v in out_i32 {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
                bytes
            }
            (ElementType::S64, ElementType::S64) => {
                let avail = raw_bytes.len() / 8;
                let plan = StridedReductionPlan::from_attrs(avail, attrs);
                let read_i64 = |i: usize| -> i64 {
                    let off = i * 8;
                    raw_bytes
                        .get(off..off + 8)
                        .and_then(|s| <[u8; 8]>::try_from(s).ok())
                        .map_or(0_i64, i64::from_le_bytes)
                };
                let out_i64 = match effective_kind {
                    CollectiveReductionOp::Max => plan.execute(avail, i64::MIN, read_i64, i64::max),
                    CollectiveReductionOp::Min => plan.execute(avail, i64::MAX, read_i64, i64::min),
                    CollectiveReductionOp::Product => {
                        plan.execute(avail, 1_i64, read_i64, i64::wrapping_mul)
                    }
                    CollectiveReductionOp::Sum => {
                        plan.execute(avail, 0_i64, read_i64, i64::wrapping_add)
                    }
                };
                let mut bytes = Vec::with_capacity(out_i64.len() * 8);
                for v in out_i64 {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
                bytes
            }
            _ => {
                let vals = in_elem_type.unpack_to_f64_vec(raw_bytes);
                Self::eval_reduce_with_attrs(opcode, out_elem_type, &vals, attrs)
            }
        }
    }

    /// Evaluates complex multiplication or division on interleaved `[re, im]` `f64` slices.
    ///
    /// # Arguments
    ///
    /// * `opcode` - Binary [`TpuOpCode`] (`MulF32` or `DivF32`).
    /// * `elem_type` - Complex [`ElementType`] (`C64` or `C128`).
    /// * `v0` - Unpacked LHS interleaved complex scalars.
    /// * `v1` - Unpacked RHS interleaved complex scalars.
    pub(super) fn eval_complex_binary_op(
        opcode: TpuOpCode,
        elem_type: ElementType,
        v0: &[f64],
        v1: &[f64],
    ) -> Vec<u8> {
        let mut out_complex = Vec::with_capacity(v0.len().min(v1.len()));
        for (c0, c1) in v0.chunks_exact(2).zip(v1.chunks_exact(2)) {
            let a = num_complex::Complex64::new(
                c0.first().copied().unwrap_or(0.0),
                c0.get(1).copied().unwrap_or(0.0),
            );
            let b = num_complex::Complex64::new(
                c1.first().copied().unwrap_or(0.0),
                c1.get(1).copied().unwrap_or(0.0),
            );
            let res = match opcode {
                TpuOpCode::AddF32 | TpuOpCode::AddS32 => a + b,
                TpuOpCode::SubF32 => a - b,
                TpuOpCode::DivF32 => {
                    let denom = b.norm_sqr().max(1e-24);
                    num_complex::Complex64::new(
                        a.im.mul_add(b.im, a.re * b.re) / denom,
                        a.re.mul_add(-b.im, a.im * b.re) / denom,
                    )
                }
                TpuOpCode::Pow => {
                    let ln_r = a.re.hypot(a.im).max(1e-24).ln();
                    let theta = a.im.atan2(a.re);
                    let exp_re = b.re.mul_add(ln_r, -b.im * theta);
                    let exp_im = b.re.mul_add(theta, b.im * ln_r);
                    let mag = exp_re.exp();
                    num_complex::Complex64::new(mag * exp_im.cos(), mag * exp_im.sin())
                }
                _ => a * b,
            };
            out_complex.push(res.re);
            out_complex.push(res.im);
        }
        elem_type.pack_from_f64_slice(&out_complex)
    }

    /// Evaluates one scalar two's-complement integer lane for [`Self::eval_integer_binary_op`].
    ///
    /// # Arguments
    ///
    /// * `opcode` - Binary [`TpuOpCode`].
    /// * `x` - Left operand lane (`i128`).
    /// * `y` - Right operand lane (`i128`).
    /// * `bit_width` - Element bit width (`1..=64`).
    /// * `bit_mask` - Bitmask `(1 << bit_width) - 1` (`u64::MAX` for 64-bit).
    /// * `is_unsigned` - True when the element type is unsigned.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap
    )]
    pub(super) fn eval_integer_lane(
        opcode: TpuOpCode,
        x: i128,
        y: i128,
        bit_width: u32,
        bit_mask: u64,
        is_unsigned: bool,
    ) -> i128 {
        match opcode {
            TpuOpCode::CompareEq => return i128::from(x == y),
            TpuOpCode::CompareLt => return i128::from(x < y),
            TpuOpCode::CompareGt => return i128::from(x > y),
            _ => {}
        }
        let res = match opcode {
            TpuOpCode::AddF32 | TpuOpCode::AddS32 => x.wrapping_add(y),
            TpuOpCode::SubF32 => x.wrapping_sub(y),
            TpuOpCode::Pow => x.wrapping_pow(y.max(0) as u32),
            TpuOpCode::DivF32 => {
                if y == 0 {
                    -1
                } else if is_unsigned {
                    i128::from(((x as u64) & bit_mask) / ((y as u64) & bit_mask).max(1))
                } else {
                    x.wrapping_div(y)
                }
            }
            TpuOpCode::Rem => {
                if y == 0 {
                    x
                } else if is_unsigned {
                    i128::from(((x as u64) & bit_mask) % ((y as u64) & bit_mask).max(1))
                } else {
                    x.wrapping_rem(y)
                }
            }
            TpuOpCode::MaxF32 => x.max(y),
            TpuOpCode::MinF32 => x.min(y),
            TpuOpCode::And => x & y,
            TpuOpCode::Or => x | y,
            TpuOpCode::XorBytes => x ^ y,
            TpuOpCode::ShiftLeft => {
                if y < 0 || y >= i128::from(bit_width) {
                    0
                } else {
                    i128::from((((x as u64) & bit_mask) << (y as u32)) & bit_mask)
                }
            }
            TpuOpCode::ShiftRightArithmetic => {
                if y < 0 {
                    0
                } else if y >= i128::from(bit_width) {
                    if x < 0 { -1 } else { 0 }
                } else {
                    i128::from((x as i64) >> (y as u32))
                }
            }
            TpuOpCode::ShiftRightLogical => {
                if y < 0 || y >= i128::from(bit_width) {
                    0
                } else {
                    i128::from(((x as u64) & bit_mask) >> (y as u32))
                }
            }
            _ => x.wrapping_mul(y),
        };
        let masked = (res as u64) & bit_mask;
        if is_unsigned {
            i128::from(masked)
        } else if bit_width >= 64 {
            i128::from(masked as i64)
        } else {
            let sign_bit = 1_u64 << (bit_width - 1);
            if (masked & sign_bit) != 0 {
                i128::from((masked | !bit_mask) as i64)
            } else {
                i128::from(masked)
            }
        }
    }

    /// Evaluates 32-bit `U32` / `S32` arithmetic, bitwise, shift, and remainder binary ops directly
    /// in `u32` / `i32` registers without intermediate `Vec<i128>` unpacking.
    ///
    /// # Arguments
    ///
    /// * `opcode` - Binary instruction opcode.
    /// * `elem_type` - Integer element type (`U32` or `S32` eligible for fast path).
    /// * `b0` - First input HBM buffer.
    /// * `b1` - Second input HBM buffer.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap
    )]
    #[allow(clippy::too_many_lines)]
    pub(super) fn eval_integer_binary_op_32bit(
        opcode: TpuOpCode,
        elem_type: ElementType,
        b0: &[u8],
        b1: &[u8],
    ) -> Option<Vec<u8>> {
        if !matches!(elem_type, ElementType::U32 | ElementType::S32)
            || b0.is_empty()
            || b1.is_empty()
            || b0.len().trailing_zeros() < 2
            || b1.len().trailing_zeros() < 2
            || !matches!(
                opcode,
                TpuOpCode::AddF32
                    | TpuOpCode::AddS32
                    | TpuOpCode::SubF32
                    | TpuOpCode::MulF32
                    | TpuOpCode::And
                    | TpuOpCode::Or
                    | TpuOpCode::XorBytes
                    | TpuOpCode::ShiftLeft
                    | TpuOpCode::ShiftRightLogical
                    | TpuOpCode::ShiftRightArithmetic
                    | TpuOpCode::Rem
            )
        {
            return None;
        }
        let n = (b0.len() >> 2).max(b1.len() >> 2);
        let is_u32 = elem_type == ElementType::U32;
        let f0 = u32::from_le_bytes(*b0.first_chunk::<4>().unwrap_or(&[0_u8; 4]));
        let f1 = u32::from_le_bytes(*b1.first_chunk::<4>().unwrap_or(&[0_u8; 4]));
        let mut out = vec![0_u8; n << 2];
        for (idx, dst) in out.chunks_exact_mut(4).enumerate() {
            let u0 = b0
                .get((idx << 2)..((idx + 1) << 2))
                .and_then(|s| s.first_chunk::<4>())
                .map_or(f0, |c| u32::from_le_bytes(*c));
            let u1 = b1
                .get((idx << 2)..((idx + 1) << 2))
                .and_then(|s| s.first_chunk::<4>())
                .map_or(f1, |c| u32::from_le_bytes(*c));
            let r = match opcode {
                TpuOpCode::AddF32 | TpuOpCode::AddS32 => u0.wrapping_add(u1),
                TpuOpCode::SubF32 => u0.wrapping_sub(u1),
                TpuOpCode::And => u0 & u1,
                TpuOpCode::Or => u0 | u1,
                TpuOpCode::XorBytes => u0 ^ u1,
                TpuOpCode::ShiftLeft => {
                    let valid = if is_u32 {
                        u1 < 32
                    } else {
                        (0..32).contains(&(u1 as i32))
                    };
                    if valid { u0 << (u1 & 31) } else { 0 }
                }
                TpuOpCode::ShiftRightLogical => {
                    let valid = if is_u32 {
                        u1 < 32
                    } else {
                        (0..32).contains(&(u1 as i32))
                    };
                    if valid { u0 >> (u1 & 31) } else { 0 }
                }
                TpuOpCode::ShiftRightArithmetic => {
                    if is_u32 {
                        if u1 < 32 { u0 >> u1 } else { 0 }
                    } else {
                        let sx = u0 as i32;
                        let sy = u1 as i32;
                        if sy < 0 {
                            0
                        } else if sy >= 32 {
                            (if sx < 0 { -1_i32 } else { 0 }) as u32
                        } else {
                            (sx >> (sy as u32)) as u32
                        }
                    }
                }
                TpuOpCode::Rem => {
                    if u1 == 0 {
                        u0
                    } else if is_u32 {
                        u0 % u1
                    } else {
                        (u0 as i32).wrapping_rem(u1 as i32) as u32
                    }
                }
                _ => u0.wrapping_mul(u1),
            };
            dst.copy_from_slice(&r.to_le_bytes());
        }
        Some(out)
    }

    /// Evaluates an integer / bitwise binary operation on packed byte buffers.
    ///
    /// # Arguments
    ///
    /// * `opcode` - Binary instruction opcode.
    /// * `elem_type` - Integer / predicate element type.
    /// * `b0` - First input HBM buffer.
    /// * `b1` - Second input HBM buffer.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap
    )]
    pub(super) fn eval_integer_binary_op(
        opcode: TpuOpCode,
        elem_type: ElementType,
        b0: &[u8],
        b1: &[u8],
    ) -> Vec<u8> {
        if let Some(fast) = Self::eval_integer_binary_op_32bit(opcode, elem_type, b0, b1) {
            return fast;
        }
        let v0 = elem_type.unpack_to_i128_vec(b0);
        let v1 = elem_type.unpack_to_i128_vec(b1);
        if opcode == TpuOpCode::Concatenate {
            let mut joined = Vec::with_capacity(v0.len() + v1.len());
            joined.extend_from_slice(&v0);
            joined.extend_from_slice(&v1);
            return elem_type.pack_from_i128_slice(&joined);
        }
        if opcode == TpuOpCode::Gather {
            let gathered: Vec<i128> = v1
                .iter()
                .map(|&idx| {
                    let pos = (idx.max(0) as usize) % v0.len().max(1);
                    v0.get(pos).copied().unwrap_or(0)
                })
                .collect();
            return elem_type.pack_from_i128_slice(&gathered);
        }
        if opcode == TpuOpCode::DynamicSlice {
            let start = (v1.first().copied().unwrap_or(0).max(0) as usize) % v0.len().max(1);
            let rotated: Vec<i128> = (0..v0.len())
                .map(|i| v0.get((start + i) % v0.len().max(1)).copied().unwrap_or(0))
                .collect();
            return elem_type.pack_from_i128_slice(&rotated);
        }
        let bit_width = u32::try_from(elem_type.bit_size())
            .unwrap_or(64)
            .clamp(1, 64);
        let bit_mask = if bit_width >= 64 {
            u64::MAX
        } else {
            (1_u64 << bit_width) - 1
        };
        let is_unsigned = matches!(
            elem_type,
            ElementType::Pred
                | ElementType::U2
                | ElementType::U4
                | ElementType::U8
                | ElementType::U16
                | ElementType::U32
                | ElementType::U64
        );
        let n = v0.len().max(v1.len());
        let first_0 = v0.first();
        let first_1 = v1.first();
        let out_vals: Vec<i128> = (0..n)
            .map(|idx| {
                let x = v0.get(idx).or(first_0).copied().unwrap_or(0);
                let y = v1.get(idx).or(first_1).copied().unwrap_or(0);
                Self::eval_integer_lane(opcode, x, y, bit_width, bit_mask, is_unsigned)
            })
            .collect();
        elem_type.pack_from_i128_slice(&out_vals)
    }

    /// Fast zero-`Vec<f64>` / zero-`Vec<i128>` parallel evaluator for large (`>= 262_144`-element) 32-bit `F32`, `S32`, and 1-byte `Pred` binary operations (`#103`,
    ///
    /// `#104` cold staging).
    ///
    /// # Arguments
    ///
    /// * `opcode` - Binary [`TpuOpCode`].
    /// * `elem_type` - Operand [`ElementType`].
    /// * `b0` - Left-hand raw byte slice (full tensor or `1`-element scalar splat).
    /// * `b1` - Right-hand raw byte slice (full tensor or `1`-element scalar splat).
    pub(super) fn try_eval_large_parallel_binary_op(
        opcode: TpuOpCode,
        elem_type: ElementType,
        b0: &[u8],
        b1: &[u8],
    ) -> Option<Vec<u8>> {
        Self::try_eval_large_parallel_binary_op_with_isa(
            opcode,
            elem_type,
            b0,
            b1,
            SimdIsaLevel::detect_host(),
        )
    }

    /// Evaluates large/contiguous binary `Pred`, `Bf16`, `F32`, and `S32` tensors under `isa`
    /// (supporting [`SimdIsaLevel::ScalarPortable`] twin execution).
    ///
    /// # Arguments
    ///
    /// * `opcode` - Binary [`TpuOpCode`].
    /// * `elem_type` - Operand [`ElementType`].
    /// * `b0` - Left-hand raw byte slice (full tensor or `1`-element scalar splat).
    /// * `b1` - Right-hand raw byte slice (full tensor or `1`-element scalar splat).
    /// * `isa` - Target [`SimdIsaLevel`] (`ScalarPortable` selects pure scalar execution).
    #[allow(clippy::too_many_lines)]
    pub(super) fn try_eval_large_parallel_binary_op_with_isa(
        opcode: TpuOpCode,
        elem_type: ElementType,
        b0: &[u8],
        b1: &[u8],
        isa: SimdIsaLevel,
    ) -> Option<Vec<u8>> {
        const PAR_MIN: usize = 262_144;
        if elem_type == ElementType::Pred
            && matches!(opcode, TpuOpCode::And | TpuOpCode::Or | TpuOpCode::XorBytes)
        {
            let n0 = b0.len();
            let n1 = b1.len();
            let n = n0.max(n1);
            if n < PAR_MIN || n0 == 0 || n1 == 0 || (n0 != n && n0 != 1) || (n1 != n && n1 != 1) {
                return None;
            }
            let c0 = b0.first().copied().unwrap_or(0) != 0;
            let c1 = b1.first().copied().unwrap_or(0) != 0;
            let mut out = take_large_hbm_slab_for_overwrite(n);
            let out_addr = out.as_mut_ptr() as usize;
            global_gemm_worker_pool().execute_parallel_items(n, 65_536, |start, cnt| {
                let len = cnt.min(n.saturating_sub(start));
                // SAFETY: Each `(start, len)` shard of `out` is strictly disjoint and `start + len <= n`.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut((out_addr as *mut u8).add(start), len)
                };
                for (rel, slot) in dst.iter_mut().enumerate() {
                    let idx = start + rel;
                    let x = if n0 == 1 {
                        c0
                    } else {
                        b0.get(idx).copied().unwrap_or(0) != 0
                    };
                    let y = if n1 == 1 {
                        c1
                    } else {
                        b1.get(idx).copied().unwrap_or(0) != 0
                    };
                    let bit = match opcode {
                        TpuOpCode::And => x & y,
                        TpuOpCode::Or => x | y,
                        _ => x != y,
                    };
                    *slot = u8::from(bit);
                }
            });
            return Some(out);
        }

        if elem_type == ElementType::Bf16
            && matches!(
                opcode,
                TpuOpCode::AddF32
                    | TpuOpCode::AddS32
                    | TpuOpCode::SubF32
                    | TpuOpCode::MulF32
                    | TpuOpCode::DivF32
                    | TpuOpCode::Rem
                    | TpuOpCode::MaxF32
                    | TpuOpCode::MinF32
            )
            && (b0.len() & 1) == 0
            && (b1.len() & 1) == 0
        {
            let n0 = b0.len() / 2;
            let n1 = b1.len() / 2;
            let n = n0.max(n1);
            if n >= 256 && n0 > 0 && n1 > 0 && (n0 == n || n0 == 1) && (n1 == n || n1 == 1) {
                let decode_bf16 = |sl: &[u8], idx: usize| -> f32 {
                    let off = idx * 2;
                    let bits = u16::from_le_bytes(
                        *sl.get(off..off + 2)
                            .and_then(|s| s.first_chunk::<2>())
                            .unwrap_or(&[0_u8; 2]),
                    );
                    f32::from_bits(u32::from(bits) << 16)
                };
                let s0 = decode_bf16(b0, 0);
                let s1 = decode_bf16(b1, 0);
                let byte_total = n.saturating_mul(2);
                let mut out = emulator::take_uninit_large_hbm_slab_capacity(byte_total);
                let out_addr = out.as_mut_ptr() as usize;
                let apply_shard = |start: usize, len: usize| {
                    // SAFETY: Each `(start, len)` shard writes strictly disjoint `[start*2 .. (start+len)*2)` bytes.
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            (out_addr as *mut u8).add(start * 2),
                            len * 2,
                        )
                    };
                    let mut tmp = [0.0_f32; 256];
                    let mut rel = 0_usize;
                    while rel < len {
                        let step = (len - rel).min(256);
                        let sub_f = tmp.get_mut(..step).unwrap_or(&mut []);
                        for (lane, slot_f) in sub_f.iter_mut().enumerate() {
                            let idx = start + rel + lane;
                            let x = if n0 == 1 { s0 } else { decode_bf16(b0, idx) };
                            let y = if n1 == 1 { s1 } else { decode_bf16(b1, idx) };
                            *slot_f = match opcode {
                                TpuOpCode::AddF32 | TpuOpCode::AddS32 => x + y,
                                TpuOpCode::SubF32 => x - y,
                                TpuOpCode::MulF32 => x * y,
                                TpuOpCode::DivF32 => x / y,
                                TpuOpCode::Rem => vm::xla_tpu_rem_f32(x, y),
                                TpuOpCode::MaxF32 => x.max(y),
                                _ => x.min(y),
                            };
                        }
                        let dst_sub = dst.get_mut(rel * 2..(rel + step) * 2).unwrap_or(&mut []);
                        emulator::quantize_f32_slice_to_bf16_bytes_with_isa(sub_f, dst_sub, isa);
                        rel += step;
                    }
                };
                if n >= 262_144 {
                    let pool = active_gemm_worker_pool();
                    let min_chunk = n.div_ceil((pool.worker_count() + 1).max(1)).max(65_536);
                    pool.execute_parallel_items(n, min_chunk, |start, cnt| {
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
                return Some(out);
            }
        }

        let (n0, n1, n) = Self::check_32bit_pair_with_min(b0, b1, 16)?;

        if elem_type == ElementType::F32
            && matches!(
                opcode,
                TpuOpCode::AddF32
                    | TpuOpCode::AddS32
                    | TpuOpCode::SubF32
                    | TpuOpCode::MulF32
                    | TpuOpCode::DivF32
                    | TpuOpCode::Rem
                    | TpuOpCode::MaxF32
                    | TpuOpCode::MinF32
            )
        {
            let s0 = f32::from_le_bytes(*b0.first_chunk::<4>().unwrap_or(&[0_u8; 4]));
            let s1 = f32::from_le_bytes(*b1.first_chunk::<4>().unwrap_or(&[0_u8; 4]));
            let byte_total = n.saturating_mul(4);
            let mut out = emulator::take_uninit_large_hbm_slab_capacity(byte_total);
            let out_addr = out.as_mut_ptr() as usize;
            let eval_f32_bin_range = |start: usize, len: usize| {
                // SAFETY: Each `(start, len)` shard writes strictly disjoint `[start*4 .. (start+len)*4)` bytes.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut((out_addr as *mut u8).add(start * 4), len * 4)
                };
                let simd_done = if n0 == n
                    && n1 == n
                    && matches!(
                        opcode,
                        TpuOpCode::AddF32
                            | TpuOpCode::AddS32
                            | TpuOpCode::SubF32
                            | TpuOpCode::MulF32
                    ) {
                    #[cfg(any(
                        target_arch = "aarch64",
                        target_arch = "x86_64",
                        all(target_arch = "wasm32", target_feature = "simd128")
                    ))]
                    let vec_n = if isa == SimdIsaLevel::ScalarPortable {
                        0_usize
                    } else {
                        len & !3_usize
                    };
                    #[cfg(not(any(
                        target_arch = "aarch64",
                        target_arch = "x86_64",
                        all(target_arch = "wasm32", target_feature = "simd128")
                    )))]
                    let vec_n = {
                        let _ = isa;
                        0_usize
                    };
                    #[cfg(target_arch = "aarch64")]
                    {
                        use std::arch::aarch64::{
                            vaddq_f32, vld1q_f32, vmulq_f32, vst1q_f32, vsubq_f32,
                        };
                        let mut i = 0_usize;
                        while i < vec_n {
                            let byte_off = (start + i) * 4;
                            // SAFETY: `start + i + 4 <= n` and `b0.len() >= n * 4`, `b1.len() >= n * 4`, `dst.len() == len * 4`.
                            unsafe {
                                let va = vld1q_f32(b0.as_ptr().add(byte_off).cast());
                                let vb = vld1q_f32(b1.as_ptr().add(byte_off).cast());
                                let vr = if opcode == TpuOpCode::SubF32 {
                                    vsubq_f32(va, vb)
                                } else if opcode == TpuOpCode::MulF32 {
                                    vmulq_f32(va, vb)
                                } else {
                                    vaddq_f32(va, vb)
                                };
                                vst1q_f32(dst.as_mut_ptr().add(i * 4).cast(), vr);
                            }
                            i += 4;
                        }
                    }
                    #[cfg(target_arch = "x86_64")]
                    {
                        use std::arch::x86_64::{
                            _mm_add_ps, _mm_loadu_ps, _mm_mul_ps, _mm_storeu_ps, _mm_sub_ps,
                        };
                        let mut i = 0_usize;
                        while i < vec_n {
                            let byte_off = (start + i) * 4;
                            // SAFETY: `start + i + 4 <= n` and `b0.len() >= n * 4`, `b1.len() >= n * 4`, `dst.len() == len * 4`.
                            unsafe {
                                let va = _mm_loadu_ps(b0.as_ptr().add(byte_off).cast());
                                let vb = _mm_loadu_ps(b1.as_ptr().add(byte_off).cast());
                                let vr = if opcode == TpuOpCode::SubF32 {
                                    _mm_sub_ps(va, vb)
                                } else if opcode == TpuOpCode::MulF32 {
                                    _mm_mul_ps(va, vb)
                                } else {
                                    _mm_add_ps(va, vb)
                                };
                                _mm_storeu_ps(dst.as_mut_ptr().add(i * 4).cast(), vr);
                            }
                            i += 4;
                        }
                    }
                    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                    {
                        use core::arch::wasm32::{
                            f32x4_add, f32x4_mul, f32x4_sub, v128_load, v128_store,
                        };
                        let mut i = 0_usize;
                        while i < vec_n {
                            let byte_off = (start + i) * 4;
                            // SAFETY: `start + i + 4 <= n` and `b0.len() >= n * 4`, `b1.len() >= n * 4`, `dst.len() == len * 4`.
                            unsafe {
                                let va = v128_load(b0.as_ptr().add(byte_off).cast());
                                let vb = v128_load(b1.as_ptr().add(byte_off).cast());
                                let vr = if opcode == TpuOpCode::SubF32 {
                                    f32x4_sub(va, vb)
                                } else if opcode == TpuOpCode::MulF32 {
                                    f32x4_mul(va, vb)
                                } else {
                                    f32x4_add(va, vb)
                                };
                                v128_store(dst.as_mut_ptr().add(i * 4).cast(), vr);
                            }
                            i += 4;
                        }
                    }
                    vec_n
                } else {
                    0_usize
                };
                for (rel, dq) in dst.chunks_exact_mut(4).enumerate().skip(simd_done) {
                    let off = (start + rel) * 4;
                    let x = if n0 == 1 {
                        s0
                    } else {
                        f32::from_le_bytes(
                            *b0.get(off..off + 4)
                                .and_then(|s| s.first_chunk::<4>())
                                .unwrap_or(&[0_u8; 4]),
                        )
                    };
                    let y = if n1 == 1 {
                        s1
                    } else {
                        f32::from_le_bytes(
                            *b1.get(off..off + 4)
                                .and_then(|s| s.first_chunk::<4>())
                                .unwrap_or(&[0_u8; 4]),
                        )
                    };
                    let r = match opcode {
                        TpuOpCode::AddF32 | TpuOpCode::AddS32 => x + y,
                        TpuOpCode::SubF32 => x - y,
                        TpuOpCode::MulF32 => x * y,
                        TpuOpCode::DivF32 => x / y,
                        TpuOpCode::Rem => vm::xla_tpu_rem_f32(x, y),
                        TpuOpCode::MaxF32 => x.max(y),
                        _ => x.min(y),
                    };
                    dq.copy_from_slice(&r.to_le_bytes());
                }
            };
            if n >= 262_144 {
                global_gemm_worker_pool().execute_parallel_items(n, 65_536, |start, cnt| {
                    let len = cnt.min(n.saturating_sub(start));
                    eval_f32_bin_range(start, len);
                });
            } else {
                eval_f32_bin_range(0, n);
            }
            // SAFETY: All `n * 4` bytes `[0 .. byte_total)` were initialized across disjoint worker shards.
            unsafe {
                out.set_len(byte_total);
            }
            return Some(out);
        }

        if elem_type == ElementType::S32
            && matches!(
                opcode,
                TpuOpCode::AddF32
                    | TpuOpCode::AddS32
                    | TpuOpCode::SubF32
                    | TpuOpCode::MulF32
                    | TpuOpCode::Rem
            )
        {
            let s0 = i32::from_le_bytes(*b0.first_chunk::<4>().unwrap_or(&[0_u8; 4]));
            let s1 = i32::from_le_bytes(*b1.first_chunk::<4>().unwrap_or(&[0_u8; 4]));
            let byte_total = n.saturating_mul(4);
            let mut out = emulator::take_uninit_large_hbm_slab_capacity(byte_total);
            let out_addr = out.as_mut_ptr() as usize;
            let eval_s32_bin_range = |start: usize, len: usize| {
                // SAFETY: Each `(start, len)` shard writes strictly disjoint `[start*4 .. (start+len)*4)` bytes.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut((out_addr as *mut u8).add(start * 4), len * 4)
                };
                for (rel, dq) in dst.chunks_exact_mut(4).enumerate() {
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
                    let r = match opcode {
                        TpuOpCode::AddF32 | TpuOpCode::AddS32 => x.wrapping_add(y),
                        TpuOpCode::SubF32 => x.wrapping_sub(y),
                        TpuOpCode::MulF32 => x.wrapping_mul(y),
                        _ => {
                            if y == 0 {
                                x
                            } else {
                                x.wrapping_rem(y)
                            }
                        }
                    };
                    dq.copy_from_slice(&r.to_le_bytes());
                }
            };
            if n >= 262_144 {
                global_gemm_worker_pool().execute_parallel_items(n, 65_536, |start, cnt| {
                    let len = cnt.min(n.saturating_sub(start));
                    eval_s32_bin_range(start, len);
                });
            } else {
                eval_s32_bin_range(0, n);
            }
            // SAFETY: All `n * 4` bytes `[0 .. byte_total)` were initialized across disjoint worker shards.
            unsafe {
                out.set_len(byte_total);
            }
            return Some(out);
        }

        None
    }

    /// Evaluates a binary operation across `b0` and `b1`.
    ///
    /// # Arguments
    ///
    /// * `opcode` - Binary [`TpuOpCode`].
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `b0` - First input HBM buffer.
    /// * `b1` - Second input HBM buffer.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::too_many_lines
    )]
    pub(crate) fn eval_binary_op(
        opcode: TpuOpCode,
        elem_type: ElementType,
        b0: &[u8],
        b1: &[u8],
    ) -> Vec<u8> {
        if let Some(fast) = Self::try_eval_large_parallel_binary_op(opcode, elem_type, b0, b1) {
            return fast;
        }
        if opcode == TpuOpCode::XorBytes && !elem_type.is_integer() {
            return b0.iter().zip(b1.iter()).map(|(&x, &y)| x ^ y).collect();
        }
        if elem_type.is_integer()
            && matches!(
                opcode,
                TpuOpCode::AddF32
                    | TpuOpCode::AddS32
                    | TpuOpCode::SubF32
                    | TpuOpCode::MulF32
                    | TpuOpCode::DivF32
                    | TpuOpCode::Rem
                    | TpuOpCode::Pow
                    | TpuOpCode::MaxF32
                    | TpuOpCode::MinF32
                    | TpuOpCode::And
                    | TpuOpCode::Or
                    | TpuOpCode::XorBytes
                    | TpuOpCode::ShiftLeft
                    | TpuOpCode::ShiftRightArithmetic
                    | TpuOpCode::ShiftRightLogical
                    | TpuOpCode::CompareEq
                    | TpuOpCode::CompareLt
                    | TpuOpCode::CompareGt
            )
        {
            return Self::eval_integer_binary_op(opcode, elem_type, b0, b1);
        }
        let v0 = elem_type.unpack_to_f64_vec(b0);
        let v1 = elem_type.unpack_to_f64_vec(b1);
        if matches!(elem_type, ElementType::C64 | ElementType::C128)
            && matches!(
                opcode,
                TpuOpCode::AddF32
                    | TpuOpCode::AddS32
                    | TpuOpCode::SubF32
                    | TpuOpCode::MulF32
                    | TpuOpCode::DivF32
                    | TpuOpCode::Pow
            )
        {
            return Self::eval_complex_binary_op(opcode, elem_type, &v0, &v1);
        }
        if opcode == TpuOpCode::Concatenate {
            let mut joined = Vec::with_capacity(v0.len() + v1.len());
            joined.extend_from_slice(&v0);
            joined.extend_from_slice(&v1);
            return elem_type.pack_from_f64_slice(&joined);
        }
        if opcode == TpuOpCode::Gather || opcode == TpuOpCode::DynamicGather {
            let gathered: Vec<f64> = v1
                .iter()
                .map(|&idx| {
                    let pos = (idx.max(0.0) as usize) % v0.len().max(1);
                    v0.get(pos).copied().unwrap_or(0.0)
                })
                .collect();
            return elem_type.pack_from_f64_slice(&gathered);
        }
        if opcode == TpuOpCode::DynamicSlice {
            let start = (v1.first().copied().unwrap_or(0.0).max(0.0) as usize) % v0.len().max(1);
            let rotated: Vec<f64> = (0..v0.len())
                .map(|i| {
                    v0.get((start + i) % v0.len().max(1))
                        .copied()
                        .unwrap_or(0.0)
                })
                .collect();
            return elem_type.pack_from_f64_slice(&rotated);
        }
        if opcode == TpuOpCode::Convolution || opcode == TpuOpCode::DynamicConv {
            let conv: Vec<f64> = (0..v0.len())
                .map(|i| {
                    let mut sum = 0.0_f64;
                    for (k, &w) in v1.iter().enumerate() {
                        if let Some(&x) = v0.get(i + k) {
                            sum = x.mul_add(w, sum);
                        }
                    }
                    sum
                })
                .collect();
            return elem_type.pack_from_f64_slice(&conv);
        }
        if opcode == TpuOpCode::Pad || opcode == TpuOpCode::DynamicPad {
            let pad_val = v1.first().copied().unwrap_or(0.0);
            let padded: Vec<f64> = v0.iter().map(|&x| x + pad_val).collect();
            return elem_type.pack_from_f64_slice(&padded);
        }
        if opcode == TpuOpCode::TriangularSolve {
            return elem_type.pack_from_f64_slice(&Self::eval_triangular_solve(&v0, &v1));
        }
        if opcode == TpuOpCode::Complex {
            let mut interleaved = Vec::with_capacity(v0.len() * 2);
            for (&re, &im) in v0.iter().zip(v1.iter()) {
                interleaved.push(re);
                interleaved.push(im);
            }
            return elem_type.pack_from_f64_slice(&interleaved);
        }
        let n = v0.len().max(v1.len());
        let f0 = v0.first();
        let f1 = v1.first();
        let out_vals: Vec<f64> = (0..n)
            .map(|idx| {
                let x = v0.get(idx).or(f0).copied().unwrap_or(0.0);
                let y = v1.get(idx).or(f1).copied().unwrap_or(0.0);
                match opcode {
                    TpuOpCode::AddF32 | TpuOpCode::AddS32 => x + y,
                    TpuOpCode::SubF32 => x - y,
                    TpuOpCode::DivF32 => x / y,
                    TpuOpCode::Rem => {
                        if elem_type == ElementType::F32 {
                            #[allow(clippy::cast_possible_truncation)]
                            let r = f64::from(vm::xla_tpu_rem_f32(x as f32, y as f32));
                            r
                        } else {
                            x % y
                        }
                    }
                    TpuOpCode::Atan2 => x.atan2(y),
                    TpuOpCode::Pow => {
                        if elem_type == ElementType::F32 {
                            #[allow(clippy::cast_possible_truncation)]
                            let r = f64::from(Self::eval_cody_waite_pow_f32(x as f32, y as f32));
                            r
                        } else {
                            x.powf(y)
                        }
                    }
                    TpuOpCode::NextAfter => {
                        if y > x {
                            f64::from_bits(x.to_bits().wrapping_add(1))
                        } else if y < x {
                            f64::from_bits(x.to_bits().wrapping_sub(1))
                        } else {
                            y
                        }
                    }
                    TpuOpCode::SetDimensionSize => x,
                    TpuOpCode::MaxF32 => x.max(y),
                    TpuOpCode::MinF32 => x.min(y),
                    TpuOpCode::And => f64::from((x as i64 & y as i64) as i32),
                    TpuOpCode::Or => f64::from((x as i64 | y as i64) as i32),
                    TpuOpCode::CompareEq => f64::from(u8::from((x - y).abs() < 1e-9)),
                    TpuOpCode::CompareLt => f64::from(u8::from(x < y)),
                    TpuOpCode::CompareGt => f64::from(u8::from(x > y)),
                    _ => x * y,
                }
            })
            .collect();
        elem_type.pack_from_f64_slice(&out_vals)
    }
}

/// Unit tests verifying [`SimdIsaLevel::ScalarPortable`] twin parity for raw-byte `F32` binary strips.
#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod windowed_reductions_pad_simd_tests {
    #[allow(clippy::wildcard_imports)]
    use super::*;

    /// Verifies native SIMD and [`SimdIsaLevel::ScalarPortable`] produce bit-identical `F32` outputs.
    #[test]
    fn test_large_parallel_f32_binary_scalar_portable_twin() {
        let a_bytes: Vec<u8> = (0_u16..19_u16)
            .flat_map(|i| (f32::from(i) * 1.25_f32).to_le_bytes())
            .collect();
        let b_bytes: Vec<u8> = (0_u16..19_u16)
            .flat_map(|i| f32::from(i).mul_add(0.5_f32, 1.0_f32).to_le_bytes())
            .collect();
        for op in [TpuOpCode::AddF32, TpuOpCode::SubF32, TpuOpCode::MulF32] {
            let simd_out = SimulatedTpuHal::try_eval_large_parallel_binary_op_with_isa(
                op,
                ElementType::F32,
                &a_bytes,
                &b_bytes,
                SimdIsaLevel::detect_physical_host(),
            );
            let scalar_out = SimulatedTpuHal::try_eval_large_parallel_binary_op_with_isa(
                op,
                ElementType::F32,
                &a_bytes,
                &b_bytes,
                SimdIsaLevel::ScalarPortable,
            );
            assert!(simd_out.is_some());
            assert_eq!(simd_out, scalar_out);
        }
    }
}
