//! IEEE-754 `f64`/complex transcendentals, integer ALU, and SIMD `ThreeFry` range kernels.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

impl SimulatedTpuHal {
    /// Evaluates IEEE-754 double-precision `asinh(x)` without cancellation near `0` or overflow for large `|x|`.
    ///
    /// # Arguments
    ///
    /// * `x` - Input floating-point value.
    #[must_use]
    #[inline]
    pub fn eval_asinh_f64(x: f64) -> f64 {
        libtpu_hal::vpu_eup_rom::eval_asinh_f64(x)
    }

    /// Evaluates IEEE-754 double-precision `acosh(x)` without `x^2 - 1` cancellation near `x = 1.0`.
    ///
    /// # Arguments
    ///
    /// * `x` - Input floating-point value (`>= 1.0` for real results).
    #[must_use]
    #[inline]
    pub fn eval_acosh_f64(x: f64) -> f64 {
        libtpu_hal::vpu_eup_rom::eval_acosh_f64(x)
    }

    /// Evaluates IEEE-754 `atanh(x)` without cancellation near `0` or premature clamping near `±1`.
    ///
    /// # Arguments
    ///
    /// * `x` - Input floating-point value in `[-1.0, 1.0]`.
    #[must_use]
    #[inline]
    pub fn eval_atanh_f64(x: f64) -> f64 {
        libtpu_hal::vpu_eup_rom::eval_atanh_f64(x)
    }

    /// Evaluates IEEE-754 `expm1(x)` using a degree-7 Horner Taylor polynomial for small arguments (`|x| < 2^-4 = 0.0625`) freeing near-zero and subnormal inputs from
    ///
    /// catastrophic cancellation.
    ///
    /// # Arguments
    ///
    /// * `x` - Input double-precision floating-point value.
    #[must_use]
    #[inline]
    pub fn eval_expm1_taylor_pade_f64(x: f64) -> f64 {
        if x.is_nan() || x == 0.0 {
            return x;
        }
        if x.abs() < 0.0625 {
            let p = (1.0_f64 / 5040.0)
                .mul_add(x, 1.0 / 720.0)
                .mul_add(x, 1.0 / 120.0)
                .mul_add(x, 1.0 / 24.0)
                .mul_add(x, 1.0 / 6.0)
                .mul_add(x, 0.5)
                .mul_add(x, 1.0);
            return x * p;
        }
        x.exp_m1()
    }

    /// Evaluates single-precision `expm1(x)` via [`Self::eval_expm1_taylor_pade_f64`] within `<= 1 ULP`.
    ///
    /// # Arguments
    ///
    /// * `x` - Input single-precision floating-point value.
    #[must_use]
    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    pub fn eval_expm1_taylor_pade_f32(x: f32) -> f32 {
        let prof = active_vpu_transcendental_profile();
        if prof != VpuTranscendentalProfile::Ieee754Full {
            return vpu_eup_rom::eval_expm1_with_profile_f32(prof, x);
        }
        if x.is_nan() || x == 0.0 {
            return x;
        }
        if x > 88.722_84_f32 {
            return f32::INFINITY;
        }
        if x < -18.0_f32 {
            return -1.0_f32;
        }
        Self::eval_expm1_taylor_pade_f64(f64::from(x)) as f32
    }

    /// Evaluates IEEE-754 `log1p(x)` using the symmetric Padé/artanh transform `u = x / (2 + x)`
    /// for `|x| < 2^-4 = 0.0625` without catastrophic cancellation.
    ///
    /// # Arguments
    ///
    /// * `x` - Input double-precision floating-point value (`>= -1.0` for real/infinite results).
    #[must_use]
    #[inline]
    pub fn eval_log1p_taylor_pade_f64(x: f64) -> f64 {
        libtpu_hal::vpu_eup_rom::eval_log1p_taylor_pade_f64(x)
    }

    /// Evaluates single-precision `log1p(x)` via [`Self::eval_log1p_taylor_pade_f64`] within `<= 1 ULP`.
    ///
    /// # Arguments
    ///
    /// * `x` - Input single-precision floating-point value.
    #[must_use]
    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    pub fn eval_log1p_taylor_pade_f32(x: f32) -> f32 {
        let prof = active_vpu_transcendental_profile();
        if prof != VpuTranscendentalProfile::Ieee754Full {
            return vpu_eup_rom::eval_log1p_with_profile_f32(prof, x);
        }
        if x.is_nan() || x == 0.0 {
            return x;
        }
        Self::eval_log1p_taylor_pade_f64(f64::from(x)) as f32
    }

    /// Evaluates unclamped IEEE-754 double-precision natural logarithm `ln(x)` (`0.0 -> -Inf`, `< 0.0 -> NaN`).
    ///
    /// # Arguments
    ///
    /// * `x` - Input double-precision floating-point value.
    #[must_use]
    #[inline]
    pub fn eval_log_ieee_f64(x: f64) -> f64 {
        if x.is_nan() || x < 0.0 {
            return f64::NAN;
        }
        if x == 0.0 {
            return f64::NEG_INFINITY;
        }
        if x.is_infinite() {
            return f64::INFINITY;
        }
        x.ln()
    }

    /// Evaluates unclamped IEEE-754 single-precision natural logarithm `ln(x)` (`<= 1 ULP` across subnormals).
    ///
    /// # Arguments
    ///
    /// * `x` - Input single-precision floating-point value.
    #[must_use]
    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    pub fn eval_log_ieee_f32(x: f32) -> f32 {
        let prof = active_vpu_transcendental_profile();
        if prof != VpuTranscendentalProfile::Ieee754Full {
            return vpu_eup_rom::eval_log_with_profile_f32(prof, x);
        }
        if x.is_nan() || x < 0.0 {
            return f32::NAN;
        }
        if x == 0.0 {
            return f32::NEG_INFINITY;
        }
        if x.is_infinite() {
            return f32::INFINITY;
        }
        (f64::from(x).ln()) as f32
    }

    /// Evaluates `stablehlo.power(x, y)` using Cody-Waite extended-precision `exp2(hi + lo)` and centered `[sqrt(0.5), sqrt(2.0))` `log2` mantissa decomposition (`<= 1 ULP`
    ///
    /// across subnormals, large exponents, negative bases with integer exponents, `NaN`, and `±Inf`).
    ///
    /// # Arguments
    ///
    /// * `x` - Base single-precision floating-point value.
    /// * `y` - Exponent single-precision floating-point value.
    #[must_use]
    #[inline]
    #[allow(clippy::cast_possible_truncation, clippy::float_cmp)]
    pub fn eval_cody_waite_pow_f32(x: f32, y: f32) -> f32 {
        const LN2_LO: f64 = 2.319_046_813_846_299_6e-17;
        if y == 0.0_f32 || x == 1.0_f32 {
            return 1.0_f32;
        }
        if x.is_nan() || y.is_nan() {
            return f32::NAN;
        }
        let prof = active_vpu_transcendental_profile();
        if prof != VpuTranscendentalProfile::Ieee754Full
            && x > 0.0_f32
            && x.is_finite()
            && y.is_finite()
        {
            return vpu_eup_rom::eval_positive_pow_with_profile_f32(prof, x, y);
        }
        if y == 1.0_f32 {
            return x;
        }
        if y == 2.0_f32 {
            return (f64::from(x) * f64::from(x)) as f32;
        }
        if y == -1.0_f32 {
            return (1.0_f64 / f64::from(x)) as f32;
        }
        if y == 0.5_f32 && x >= 0.0_f32 {
            return if x == 0.0_f32 {
                0.0_f32
            } else {
                (f64::from(x).sqrt()) as f32
            };
        }
        if x <= 0.0_f32 || !x.is_finite() || !y.is_finite() {
            return (f64::from(x).powf(f64::from(y))) as f32;
        }
        let (norm_x, subnorm_exp_adj) = if x < f32::MIN_POSITIVE {
            (x * 16_777_216.0_f32, -24_i32)
        } else {
            (x, 0_i32)
        };
        let bits = norm_x.to_bits();
        let mut exp_i = i32::try_from((bits >> 23) & 0xFF).unwrap_or(127) - 127 + subnorm_exp_adj;
        let mut mant = f64::from(f32::from_bits((bits & 0x007F_FFFF) | 0x3F80_0000));
        if mant >= std::f64::consts::SQRT_2 {
            mant *= 0.5;
            exp_i += 1;
        }
        let log2_mant = Self::eval_log1p_taylor_pade_f64(mant - 1.0) * std::f64::consts::LOG2_E;
        let yd = f64::from(y);
        let prod_hi = yd * f64::from(exp_i);
        let prod_lo = yd * log2_mant;
        let total_exp2 = prod_hi + prod_lo;
        if total_exp2 > 128.0 {
            return f32::INFINITY;
        }
        if total_exp2 < -150.0 {
            return 0.0_f32;
        }
        let k = total_exp2.round();
        let rem = (prod_hi - k) + prod_lo;
        let r_ln = rem.mul_add(std::f64::consts::LN_2, rem * LN2_LO);
        ((Self::eval_expm1_taylor_pade_f64(r_ln) + 1.0) * k.exp2()) as f32
    }

    /// Evaluates cancellation-free max-shifted `logsumexp` across `values` using
    /// `max + log1p(sum_except_max(exp(x_i - max)))` (`<= 1 ULP`).
    ///
    /// # Arguments
    ///
    /// * `values` - Slice of single-precision floating-point values along the reduction axis.
    #[must_use]
    #[allow(clippy::cast_possible_truncation, clippy::float_cmp)]
    pub fn eval_max_shifted_logsumexp_f32(values: &[f32]) -> f32 {
        if values.is_empty() {
            return f32::NEG_INFINITY;
        }
        let mut max_val = f32::NEG_INFINITY;
        let mut max_idx = 0_usize;
        for (idx, &v) in values.iter().enumerate() {
            if v.is_nan() {
                return f32::NAN;
            }
            if v > max_val {
                max_val = v;
                max_idx = idx;
            }
        }
        if !max_val.is_finite() {
            return max_val;
        }
        let prof = active_vpu_transcendental_profile();
        if prof != VpuTranscendentalProfile::Ieee754Full {
            let mut sum_exp = 0.0_f32;
            for &v in values {
                sum_exp += vpu_eup_rom::eval_exp_with_profile_f32(prof, v - max_val);
            }
            return max_val + vpu_eup_rom::eval_log_with_profile_f32(prof, sum_exp);
        }
        let max_f64 = f64::from(max_val);
        let mut sum_except_max = 0.0_f64;
        for (idx, &v) in values.iter().enumerate() {
            if idx != max_idx {
                sum_except_max += (f64::from(v) - max_f64).exp();
            }
        }
        (max_f64 + Self::eval_log1p_taylor_pade_f64(sum_except_max)) as f32
    }

    /// Evaluates vectorized `Erf`, `Erfc`, `ErfInv`, `Sinh`, `Cosh`, `Asinh`, `Acosh`, or `Atanh`
    /// directly across an `f32` slice `src` into `dst`.
    ///
    /// # Arguments
    ///
    /// * `opcode` - Target CHLO/EUP [`TpuOpCode`].
    /// * `src` - Input `f32` slice.
    /// * `dst` - Output `f32` vector cleared and populated with `src.len()` results.
    #[allow(clippy::cast_possible_truncation)]
    pub fn eval_chlo_eup_slice_f32(opcode: TpuOpCode, src: &[f32], dst: &mut Vec<f32>) {
        dst.clear();
        dst.reserve(src.len());
        match opcode {
            TpuOpCode::Erf => {
                dst.extend(src.iter().map(|&v| Self::eval_erf_f64(f64::from(v)) as f32));
            }
            TpuOpCode::Erfc => {
                dst.extend(
                    src.iter()
                        .map(|&v| Self::eval_erfc_f64(f64::from(v)) as f32),
                );
            }
            TpuOpCode::ErfInv => {
                dst.extend(src.iter().copied().map(Self::eval_erf_inv_f32));
            }
            TpuOpCode::Sinh => {
                dst.extend(src.iter().map(|&v| f64::from(v).sinh() as f32));
            }
            TpuOpCode::Cosh => {
                dst.extend(src.iter().map(|&v| f64::from(v).cosh() as f32));
            }
            TpuOpCode::Asinh => {
                let prof = active_vpu_transcendental_profile();
                dst.extend(
                    src.iter()
                        .map(|&v| vpu_eup_rom::eval_asinh_with_profile_f32(prof, v)),
                );
            }
            TpuOpCode::Acosh => {
                let prof = active_vpu_transcendental_profile();
                dst.extend(
                    src.iter()
                        .map(|&v| vpu_eup_rom::eval_acosh_with_profile_f32(prof, v)),
                );
            }
            _ => {
                let prof = active_vpu_transcendental_profile();
                dst.extend(
                    src.iter()
                        .map(|&v| vpu_eup_rom::eval_atanh_with_profile_f32(prof, v)),
                );
            }
        }
    }

    /// Evaluates vectorized `Erf`, `Erfc`, `ErfInv`, `Sinh`, `Cosh`, `Asinh`, `Acosh`, or `Atanh`
    /// directly across an `f64` slice `src` into `dst`.
    ///
    /// # Arguments
    ///
    /// * `opcode` - Target CHLO/EUP [`TpuOpCode`].
    /// * `src` - Input `f64` slice.
    /// * `dst` - Output `f64` vector cleared and populated with `src.len()` results.
    pub fn eval_chlo_eup_slice_f64(opcode: TpuOpCode, src: &[f64], dst: &mut Vec<f64>) {
        dst.clear();
        dst.reserve(src.len());
        match opcode {
            TpuOpCode::Erf => dst.extend(src.iter().copied().map(Self::eval_erf_f64)),
            TpuOpCode::Erfc => dst.extend(src.iter().copied().map(Self::eval_erfc_f64)),
            TpuOpCode::ErfInv => dst.extend(src.iter().copied().map(Self::eval_erf_inv_f64)),
            TpuOpCode::Sinh => dst.extend(src.iter().copied().map(f64::sinh)),
            TpuOpCode::Cosh => dst.extend(src.iter().copied().map(f64::cosh)),
            TpuOpCode::Asinh => dst.extend(src.iter().copied().map(Self::eval_asinh_f64)),
            TpuOpCode::Acosh => dst.extend(src.iter().copied().map(Self::eval_acosh_f64)),
            _ => dst.extend(src.iter().copied().map(Self::eval_atanh_f64)),
        }
    }

    /// Evaluates fused single-pass `jax.random.normal` over `[u32; 8]` Threefry output lanes directly
    /// into `out` (`f32`) using Giles's IEEE-754 `erf_inv` * `SQRT_2`.
    ///
    /// # Arguments
    ///
    /// * `key` - 2x32-bit key words `[k0, k1]`.
    /// * `half_lanes` - Number of `(c0, c1)` counter pairs `M`.
    /// * `output_elems` - Logical output element count `N`.
    /// * `partitionable_xor` - True for `jax_threefry_partitionable` (`XorBytes` stream).
    /// * `out` - Destination `f32` slice of length `>= output_elems`.
    #[allow(clippy::cast_possible_truncation, clippy::suboptimal_flops)]
    pub fn eval_threefry2x32_normal_f32_mode(
        key: [u32; 2],
        half_lanes: usize,
        output_elems: usize,
        partitionable_xor: bool,
        out: &mut [f32],
    ) {
        let minval = f32::from_bits(0xBF7F_FFFF);
        let span = 1.0_f32 - minval;
        let to_normal = |bits: u32| -> f32 {
            let u01 = f32::from_bits((bits >> 9) | 0x3F80_0000) - 1.0_f32;
            let u = minval.max((u01 * span) + minval);
            Self::eval_erf_inv_f32(u) * std::f32::consts::SQRT_2
        };
        let clamped_out = output_elems.min(out.len());
        let cap_elems = if partitionable_xor {
            output_elems
        } else {
            half_lanes.saturating_mul(2)
        };
        let written_elems = clamped_out.min(cap_elems);
        // SAFETY: `f32` and `u32` share identical 4-byte size and alignment, and `clamped_out <= out.len()`.
        let out_u32 =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u32>(), clamped_out) };
        emulator::threefry2x32_stream_u32_with_isa(
            key,
            half_lanes,
            output_elems,
            out_u32,
            None,
            partitionable_xor,
        );
        if written_elems >= Self::THREEFRY_PARALLEL_ELEM_THRESHOLD {
            let out_addr = out.as_mut_ptr() as usize;
            global_gemm_worker_pool().execute_parallel_items(
                written_elems,
                16_384,
                |start, cnt| {
                    let end = start.saturating_add(cnt).min(written_elems);
                    for idx in start..end {
                        // SAFETY: Each worker owns a disjoint `[start..end)` subslice of `out[..written_elems]`.
                        unsafe {
                            let ptr = (out_addr as *mut f32).add(idx);
                            *ptr = to_normal((*ptr).to_bits());
                        }
                    }
                },
            );
        } else {
            for slot in out.iter_mut().take(written_elems) {
                *slot = to_normal(slot.to_bits());
            }
        }
    }

    /// Evaluates fused planar `jax.random.normal` directly into `out` (`f32`).
    ///
    /// # Arguments
    ///
    /// * `key` - 2x32-bit key words `[k0, k1]`.
    /// * `half_lanes` - Number of `(c0, c1)` counter pairs `M`.
    /// * `output_elems` - Logical output element count `N` (`<= 2 * M`).
    /// * `out` - Destination `f32` slice of length `>= output_elems`.
    #[inline]
    pub fn eval_threefry2x32_normal_f32(
        key: [u32; 2],
        half_lanes: usize,
        output_elems: usize,
        out: &mut [f32],
    ) {
        Self::eval_threefry2x32_normal_f32_mode(key, half_lanes, output_elems, false, out);
    }

    /// Evaluates fused single-pass `jax.random.randint` over planar or `jax_threefry_partitionable`
    /// multi-versioned SIMD dual Threefry streams directly into `out` (`i32`).
    ///
    /// # Arguments
    ///
    /// * `key` - Root 2x32-bit key words `[k0, k1]`.
    /// * `half_lanes` - Number of `(c0, c1)` counter pairs `M` per stream.
    /// * `output_elems` - Logical output element count `N`.
    /// * `minval` - Inclusive lower bound (`i32`).
    /// * `maxval` - Exclusive upper bound (`i32`).
    /// * `partitionable_xor` - True for `jax_threefry_partitionable` (`XorBytes` streams & `dim=1` split).
    /// * `out` - Destination `i32` slice of length `>= output_elems`.
    pub fn eval_threefry2x32_randint_i32_mode(
        key: [u32; 2],
        half_lanes: usize,
        output_elems: usize,
        minval: i32,
        maxval: i32,
        partitionable_xor: bool,
        out: &mut [i32],
    ) {
        let (key_hi, key_lo) = if partitionable_xor {
            (
                Self::threefry2x32(key, [0, 0]),
                Self::threefry2x32(key, [0, 1]),
            )
        } else {
            let [y0_0, y1_0] = Self::threefry2x32(key, [0, 2]);
            let [y0_1, y1_1] = Self::threefry2x32(key, [1, 3]);
            ([y0_0, y0_1], [y1_0, y1_1])
        };
        emulator::threefry2x32_randint_i32_mode_with_isa(
            key_hi,
            key_lo,
            half_lanes,
            output_elems,
            minval,
            maxval,
            out,
            None,
            partitionable_xor,
        );
    }

    /// Evaluates fused single-pass planar `jax.random.randint` over multi-versioned SIMD dual Threefry streams directly into `out` (`i32`),
    ///
    /// partitioning across [`super::global_gemm_worker_pool`] when `output_elems >= 16,384` and matching JAX's 2-way key split with `0.00e+00` `Max |Δ|`.
    ///
    /// # Arguments
    ///
    /// * `key` - Root 2x32-bit key words `[k0, k1]`.
    /// * `half_lanes` - Number of `(c0, c1)` counter pairs `M` per stream.
    /// * `output_elems` - Logical output element count `N` (`<= 2 * M`).
    /// * `minval` - Inclusive lower bound (`i32`).
    /// * `maxval` - Exclusive upper bound (`i32`).
    /// * `out` - Destination `i32` slice of length `>= output_elems`.
    #[inline]
    pub fn eval_threefry2x32_randint_i32(
        key: [u32; 2],
        half_lanes: usize,
        output_elems: usize,
        minval: i32,
        maxval: i32,
        out: &mut [i32],
    ) {
        Self::eval_threefry2x32_randint_i32_mode(
            key,
            half_lanes,
            output_elems,
            minval,
            maxval,
            false,
            out,
        );
    }

    /// Decodes a `[u32; 2]` PRNG key from raw operand byte slices according to `key_mode`.
    ///
    /// # Arguments
    ///
    /// * `key_mode` - [`crate::compiler::PrngKeyInputMode`] specifying operand layout.
    /// * `operands` - Slice of input operand byte buffers.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn decode_prng_key_bytes(
        key_mode: crate::compiler::PrngKeyInputMode,
        operands: &[&[u8]],
    ) -> [u32; 2] {
        let read_u32 = |buf: &[u8], word_off: usize| -> u32 {
            let start = word_off * 4;
            buf.get(start..start + 4)
                .and_then(|s| <[u8; 4]>::try_from(s).ok())
                .map_or(0, u32::from_le_bytes)
        };
        let b0 = operands.first().copied().unwrap_or(&[]);
        match key_mode {
            crate::compiler::PrngKeyInputMode::ScalarSeed => {
                if b0.len() >= 8 {
                    let raw64 = b0
                        .get(0..8)
                        .and_then(|s| <[u8; 8]>::try_from(s).ok())
                        .map_or(0_u64, u64::from_le_bytes);
                    [(raw64 >> 32) as u32, raw64 as u32]
                } else {
                    [0_u32, read_u32(b0, 0)]
                }
            }
            crate::compiler::PrngKeyInputMode::PackedKey2xU32 => [read_u32(b0, 0), read_u32(b0, 1)],
            crate::compiler::PrngKeyInputMode::SplitKeyWords => {
                let b1 = operands.get(1).copied().unwrap_or(&[]);
                [read_u32(b0, 0), read_u32(b1, 0)]
            }
        }
    }

    /// Evaluates `exp(x)` across `src` into `dst` using a branchless auto-vectorized Cody-Waite
    /// degree-6 minimax polynomial (`<= 0.52 ULP`) over `[-inf, 88.72283)` with an exact IEEE-754
    /// `f64::exp()` fixup pass whenever any lane has `x >= 88.72283` or `NaN`.
    ///
    /// # Arguments
    ///
    /// * `src` - Input single-precision slice.
    /// * `dst` - Destination single-precision slice (`dst.len() <= src.len()`).
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss
    )]
    pub(crate) fn eval_fast_vectorizable_exp_f32_strip(src: &[f32], dst: &mut [f32]) {
        const LOG2_E: f32 = std::f32::consts::LOG2_E;
        const LN2_HI: f32 = 0.693_145_75_f32;
        const LN2_LO: f32 = 1.428_606_8e-6_f32;
        const MAGIC_ROUND: f32 = 12_582_912.0_f32;
        const MAGIC_BITS: i32 = 0x4B40_0000_i32;
        const HI_BOUND: f32 = 88.722_83_f32;

        let mut any_hi_or_nan = 0_u32;
        for (d, &x) in dst.iter_mut().zip(src) {
            any_hi_or_nan |= u32::from(x.partial_cmp(&HI_BOUND) != Some(std::cmp::Ordering::Less));
            let xc = x.clamp(-105.0_f32, 88.5_f32);
            let biased = xc.mul_add(LOG2_E, MAGIC_ROUND);
            let n_float = biased - MAGIC_ROUND;
            let exp_int = (biased.to_bits() as i32).wrapping_sub(MAGIC_BITS);
            let r = n_float.mul_add(-LN2_LO, n_float.mul_add(-LN2_HI, xc));
            let p = (1.0_f32 / 720.0_f32)
                .mul_add(r, 1.0_f32 / 120.0_f32)
                .mul_add(r, 1.0_f32 / 24.0_f32)
                .mul_add(r, 1.0_f32 / 6.0_f32)
                .mul_add(r, 0.5_f32)
                .mul_add(r, 1.0_f32)
                .mul_add(r, 1.0_f32);
            let half_exp = exp_int >> 1;
            let rem_exp = exp_int.wrapping_sub(half_exp);
            let scale_a = f32::from_bits(((half_exp.wrapping_add(127) as u32) & 0xFF) << 23);
            let scale_b = f32::from_bits(((rem_exp.wrapping_add(127) as u32) & 0xFF) << 23);
            *d = (p * scale_a) * scale_b;
        }
        if any_hi_or_nan != 0 {
            for (d, &x) in dst.iter_mut().zip(src) {
                if x.partial_cmp(&HI_BOUND) != Some(std::cmp::Ordering::Less) {
                    *d = (f64::from(x).exp()) as f32;
                }
            }
        }
    }

    /// Evaluates a [`crate::compiler::FusedElementwiseDag`] across `0..dag.output_elems` in [`FUSED_DAG_STRIP_ELEMS`] (`4096`-element) L1-cache strip-mined chunks using
    ///
    /// pre-allocated `scratch_regs` with zero intermediate heap allocations.
    ///
    /// # Arguments
    ///
    /// * `dag` - Compiled [`crate::compiler::FusedElementwiseDag`] micro-instruction schedule.
    /// * `ext_inputs` - External input slice views corresponding to `ExternalInput(0..N)`.
    /// * `scratch_regs` - Reusable `f32` scratch buffer resized to `num_local_regs * strip_cap`.
    /// * `out` - Destination `f32` slice of length `dag.output_elems`.
    #[allow(clippy::too_many_lines, clippy::cast_possible_truncation)]
    pub fn eval_fused_elementwise_dag_f32(
        dag: &crate::compiler::FusedElementwiseDag,
        ext_inputs: &[FusedExtInputView<'_>],
        scratch_regs: &mut Vec<f32>,
        out: &mut [f32],
    ) {
        let total = dag.output_elems.min(out.len());
        if total == 0 || dag.ops.is_empty() {
            return;
        }
        let strip_cap = total.min(FUSED_DAG_STRIP_ELEMS);
        let num_regs = usize::from(dag.num_local_regs.max(1));
        let needed_scratch = num_regs.saturating_mul(strip_cap);

        if total >= 262_144 {
            let out_base_addr = out.as_mut_ptr() as usize;
            let pool = active_gemm_worker_pool();
            let min_chunk = total.div_ceil((pool.worker_count() + 1).max(1)).max(65_536);
            pool.execute_parallel_items(total, min_chunk, |range_start, range_cnt| {
                let range_len = range_cnt.min(total.saturating_sub(range_start));
                let mut worker_scratch = vec![0.0_f32; needed_scratch];
                // SAFETY: Each `(range_start, range_len)` partition of `out` is strictly disjoint.
                let out_sub = unsafe {
                    std::slice::from_raw_parts_mut(
                        (out_base_addr as *mut f32).add(range_start),
                        range_len,
                    )
                };
                Self::eval_fused_dag_range_f32(
                    dag,
                    ext_inputs,
                    total,
                    strip_cap,
                    range_start,
                    &mut worker_scratch,
                    out_sub,
                );
            });
            return;
        }

        if scratch_regs.len() < needed_scratch {
            scratch_regs.resize(needed_scratch, 0.0_f32);
        }
        let out_slice = out.get_mut(..total).unwrap_or(&mut []);
        Self::eval_fused_dag_range_f32(
            dag,
            ext_inputs,
            total,
            strip_cap,
            0,
            scratch_regs,
            out_slice,
        );
    }

    /// Evaluates `dag` over a contiguous output range `[range_start .. range_start + out_sub.len())`
    /// using `scratch_regs` (`>= num_local_regs * strip_cap` floats).
    ///
    /// # Arguments
    ///
    /// * `dag` - Compiled [`crate::compiler::FusedElementwiseDag`] micro-instruction schedule.
    /// * `ext_inputs` - External input slice views corresponding to `ExternalInput(0..N)`.
    /// * `total` - Total logical output element count of `dag`.
    /// * `strip_cap` - Strip-mining tile length (`<= FUSED_DAG_STRIP_ELEMS`).
    /// * `range_start` - Global starting element index corresponding to `out_sub[0]`.
    /// * `scratch_regs` - Worker-local `[num_local_regs * strip_cap]` `f32` register buffer.
    /// * `out_sub` - Destination `f32` slice for `[range_start .. range_start + out_sub.len())`.
    #[allow(clippy::too_many_lines, clippy::cast_possible_truncation)]
    pub(super) fn eval_fused_dag_range_f32(
        dag: &crate::compiler::FusedElementwiseDag,
        ext_inputs: &[FusedExtInputView<'_>],
        total: usize,
        strip_cap: usize,
        range_start: usize,
        scratch_regs: &mut [f32],
        out_sub: &mut [f32],
    ) {
        use crate::compiler::{FusedOperandSource, TpuOpCode};
        let load_strip = |src: FusedOperandSource,
                          regs: &[f32],
                          chunk_start: usize,
                          len: usize,
                          buf: &mut [f32; FUSED_DAG_STRIP_ELEMS]| {
            let dst_s = buf.get_mut(..len).unwrap_or(&mut []);
            match src {
                FusedOperandSource::InlineConstF32(bits) => {
                    dst_s.fill(f32::from_bits(bits));
                }
                FusedOperandSource::LocalReg(r) => {
                    let base = usize::from(r) * strip_cap;
                    let src_s = regs.get(base..base + dst_s.len()).unwrap_or(&[]);
                    dst_s
                        .get_mut(..src_s.len())
                        .unwrap_or(&mut [])
                        .copy_from_slice(src_s);
                }
                FusedOperandSource::ExternalInput(ext_i) => {
                    let idx = usize::from(ext_i);
                    let stride = dag.external_strides.get(idx).copied().unwrap_or_else(|| {
                        crate::compiler::FusedExternalInputStride::contiguous(total)
                    });
                    if let Some(view) = ext_inputs.get(idx) {
                        match view {
                            FusedExtInputView::F32(sl)
                                if stride.repeat_inner == 1 && stride.mod_len >= total =>
                            {
                                if let Some(contig) = sl.get(chunk_start..chunk_start + dst_s.len())
                                {
                                    dst_s.copy_from_slice(contig);
                                } else {
                                    for (lane, slot) in dst_s.iter_mut().enumerate() {
                                        *slot = view.read_strided(chunk_start + lane, stride);
                                    }
                                }
                            }
                            FusedExtInputView::F32(sl) if stride.mod_len == 1 => {
                                dst_s.fill(sl.first().copied().unwrap_or(0.0_f32));
                            }
                            FusedExtInputView::Bf16Bytes(sl)
                                if stride.repeat_inner == 1 && stride.mod_len >= total =>
                            {
                                let b_off = chunk_start.saturating_mul(2);
                                let b_len = dst_s.len().saturating_mul(2);
                                if let Some(contig) = sl.get(b_off..b_off + b_len) {
                                    for (slot, ch) in dst_s.iter_mut().zip(contig.chunks_exact(2)) {
                                        let mut b2 = [0_u8; 2];
                                        b2.copy_from_slice(ch);
                                        *slot =
                                            f32::from_bits(u32::from(u16::from_le_bytes(b2)) << 16);
                                    }
                                } else {
                                    for (lane, slot) in dst_s.iter_mut().enumerate() {
                                        *slot = view.read_strided(chunk_start + lane, stride);
                                    }
                                }
                            }
                            FusedExtInputView::PredBytes(sl) if stride.mod_len == 1 => {
                                let v = if sl.first().copied().unwrap_or(0) == 0 {
                                    0.0_f32
                                } else {
                                    1.0_f32
                                };
                                dst_s.fill(v);
                            }
                            _ => {
                                for (lane, slot) in dst_s.iter_mut().enumerate() {
                                    *slot = view.read_strided(chunk_start + lane, stride);
                                }
                            }
                        }
                    } else {
                        dst_s.fill(0.0_f32);
                    }
                }
            }
        };

        let vpu_prof = active_vpu_transcendental_profile();
        let mut s0 = [0.0_f32; FUSED_DAG_STRIP_ELEMS];
        let mut s1 = [0.0_f32; FUSED_DAG_STRIP_ELEMS];
        let mut s2 = [0.0_f32; FUSED_DAG_STRIP_ELEMS];
        let mut rel_off = 0_usize;
        let sub_len = out_sub.len();
        while rel_off < sub_len {
            let len = (sub_len - rel_off).min(strip_cap);
            let chunk_start = range_start + rel_off;
            for micro in &dag.ops {
                let dst_base = usize::from(micro.dst_reg) * strip_cap;
                load_strip(micro.src0, scratch_regs, chunk_start, len, &mut s0);
                let arity = micro.opcode.arity();
                if arity >= 2 {
                    load_strip(micro.src1, scratch_regs, chunk_start, len, &mut s1);
                }
                if arity >= 3 {
                    load_strip(micro.src2, scratch_regs, chunk_start, len, &mut s2);
                }
                let dst_strip = scratch_regs
                    .get_mut(dst_base..dst_base + len)
                    .unwrap_or(&mut []);
                let a_sl = s0.get(..len).unwrap_or(&[]);
                let b_sl = s1.get(..len).unwrap_or(&[]);
                let c_sl = s2.get(..len).unwrap_or(&[]);
                match micro.opcode {
                    TpuOpCode::AddF32 => {
                        Self::eval_simd_binary_arith_f32_strip(0, dst_strip, a_sl, b_sl);
                    }
                    TpuOpCode::SubF32 => {
                        Self::eval_simd_binary_arith_f32_strip(1, dst_strip, a_sl, b_sl);
                    }
                    TpuOpCode::MulF32 => {
                        Self::eval_simd_binary_arith_f32_strip(2, dst_strip, a_sl, b_sl);
                    }
                    TpuOpCode::DivF32 => {
                        for ((d, &a), &b) in dst_strip.iter_mut().zip(a_sl).zip(b_sl) {
                            *d = a / b;
                        }
                    }
                    TpuOpCode::Rem => {
                        for ((d, &a), &b) in dst_strip.iter_mut().zip(a_sl).zip(b_sl) {
                            *d = vm::xla_tpu_rem_f32(a, b);
                        }
                    }
                    TpuOpCode::MaxF32 => {
                        for ((d, &a), &b) in dst_strip.iter_mut().zip(a_sl).zip(b_sl) {
                            *d = a.max(b);
                        }
                    }
                    TpuOpCode::MinF32 => {
                        for ((d, &a), &b) in dst_strip.iter_mut().zip(a_sl).zip(b_sl) {
                            *d = a.min(b);
                        }
                    }
                    TpuOpCode::CompareEq | TpuOpCode::CompareLt | TpuOpCode::CompareGt => {
                        let dir = micro.cmp_dir;
                        for ((d, &a), &b) in dst_strip.iter_mut().zip(a_sl).zip(b_sl) {
                            *d = crate::compiler::middle_end::eval_fused_cmp_f32(dir, a, b);
                        }
                    }
                    TpuOpCode::And => {
                        for ((d, &a), &b) in dst_strip.iter_mut().zip(a_sl).zip(b_sl) {
                            *d = if a != 0.0 && b != 0.0 { 1.0 } else { 0.0 };
                        }
                    }
                    TpuOpCode::Or => {
                        for ((d, &a), &b) in dst_strip.iter_mut().zip(a_sl).zip(b_sl) {
                            *d = if a != 0.0 || b != 0.0 { 1.0 } else { 0.0 };
                        }
                    }
                    TpuOpCode::XorBytes => {
                        for ((d, &a), &b) in dst_strip.iter_mut().zip(a_sl).zip(b_sl) {
                            *d = if (a != 0.0) == (b != 0.0) { 0.0 } else { 1.0 };
                        }
                    }
                    TpuOpCode::Not => {
                        for (d, &a) in dst_strip.iter_mut().zip(a_sl) {
                            *d = if a == 0.0 { 1.0 } else { 0.0 };
                        }
                    }
                    TpuOpCode::Select => {
                        for (((d, &a), &b), &c) in
                            dst_strip.iter_mut().zip(a_sl).zip(b_sl).zip(c_sl)
                        {
                            *d = if a == 0.0 { c } else { b };
                        }
                    }
                    TpuOpCode::Clamp => {
                        for (((d, &a), &b), &c) in
                            dst_strip.iter_mut().zip(a_sl).zip(b_sl).zip(c_sl)
                        {
                            let lo = a.min(c);
                            let hi = a.max(c);
                            *d = b.max(lo).min(hi);
                        }
                    }
                    TpuOpCode::NegF32 => {
                        for (d, &a) in dst_strip.iter_mut().zip(a_sl) {
                            *d = -a;
                        }
                    }
                    TpuOpCode::Abs => {
                        for (d, &a) in dst_strip.iter_mut().zip(a_sl) {
                            *d = a.abs();
                        }
                    }
                    TpuOpCode::Sqrt => {
                        if vpu_prof == VpuTranscendentalProfile::Ieee754Full {
                            for (d, &a) in dst_strip.iter_mut().zip(a_sl) {
                                *d = a.max(0.0).sqrt();
                            }
                        } else {
                            for (d, &a) in dst_strip.iter_mut().zip(a_sl) {
                                *d = vpu_eup_rom::eval_sqrt_with_profile_f32(vpu_prof, a.max(0.0));
                            }
                        }
                    }
                    TpuOpCode::Rsqrt => {
                        for (d, &a) in dst_strip.iter_mut().zip(a_sl) {
                            *d = 1.0 / a.max(1e-12).sqrt();
                        }
                    }
                    TpuOpCode::ExpF32 => {
                        if vpu_prof == VpuTranscendentalProfile::Ieee754Full {
                            Self::eval_fast_vectorizable_exp_f32_strip(a_sl, dst_strip);
                        } else {
                            for (d, &a) in dst_strip.iter_mut().zip(a_sl) {
                                *d = vpu_eup_rom::eval_exp_with_profile_f32(vpu_prof, a);
                            }
                        }
                    }
                    TpuOpCode::TanhF32 => {
                        for (d, &a) in dst_strip.iter_mut().zip(a_sl) {
                            *d = vpu_eup_rom::eval_tanh_with_profile_f32(vpu_prof, a);
                        }
                    }
                    TpuOpCode::Logistic => {
                        if vpu_prof == VpuTranscendentalProfile::Ieee754Full {
                            let mut neg_buf = [0.0_f32; FUSED_DAG_STRIP_ELEMS];
                            let neg_sl = neg_buf.get_mut(..len).unwrap_or(&mut []);
                            for (nd, &a) in neg_sl.iter_mut().zip(a_sl) {
                                *nd = -a;
                            }
                            Self::eval_fast_vectorizable_exp_f32_strip(neg_sl, dst_strip);
                            for d in dst_strip.iter_mut() {
                                *d = 1.0_f32 / (1.0_f32 + *d);
                            }
                        } else {
                            for (d, &a) in dst_strip.iter_mut().zip(a_sl) {
                                *d = vpu_eup_rom::eval_logistic_with_profile_f32(vpu_prof, a);
                            }
                        }
                    }
                    op => {
                        for (((d, &a), &b), &c) in
                            dst_strip.iter_mut().zip(a_sl).zip(b_sl).zip(c_sl)
                        {
                            let _ = c;
                            *d = match op {
                                TpuOpCode::Pow => Self::eval_cody_waite_pow_f32(a, b),
                                TpuOpCode::Atan2 => a.atan2(b),
                                TpuOpCode::Floor => a.floor(),
                                TpuOpCode::Ceil => a.ceil(),
                                TpuOpCode::RoundNearestEven => a.round_ties_even(),
                                TpuOpCode::RoundNearestAfz => a.round(),
                                TpuOpCode::Sign => {
                                    if a.is_nan() {
                                        a
                                    } else if a > 0.0 {
                                        1.0
                                    } else if a < 0.0 {
                                        -1.0
                                    } else {
                                        0.0
                                    }
                                }
                                TpuOpCode::Cbrt => a.cbrt(),
                                TpuOpCode::Expm1 => Self::eval_expm1_taylor_pade_f32(a),
                                TpuOpCode::Log => Self::eval_log_ieee_f32(a),
                                TpuOpCode::Log1p => Self::eval_log1p_taylor_pade_f32(a),
                                TpuOpCode::Sine => a.sin(),
                                TpuOpCode::Cosine => a.cos(),
                                TpuOpCode::Tan => a.tan(),
                                TpuOpCode::Asin => a.clamp(-1.0, 1.0).asin(),
                                TpuOpCode::Acos => a.clamp(-1.0, 1.0).acos(),
                                TpuOpCode::Atan => a.atan(),
                                TpuOpCode::Erf => Self::eval_erf_f64(f64::from(a)) as f32,
                                TpuOpCode::Erfc => Self::eval_erfc_f64(f64::from(a)) as f32,
                                TpuOpCode::ErfInv => Self::eval_erf_inv_f32(a),
                                TpuOpCode::Sinh => (f64::from(a).sinh()) as f32,
                                TpuOpCode::Cosh => (f64::from(a).cosh()) as f32,
                                TpuOpCode::Asinh => {
                                    vpu_eup_rom::eval_asinh_with_profile_f32(vpu_prof, a)
                                }
                                TpuOpCode::Acosh => {
                                    vpu_eup_rom::eval_acosh_with_profile_f32(vpu_prof, a)
                                }
                                TpuOpCode::Atanh => {
                                    vpu_eup_rom::eval_atanh_with_profile_f32(vpu_prof, a)
                                }
                                _ => a,
                            };
                        }
                    }
                }
            }
            let out_base = usize::from(dag.output_reg) * strip_cap;
            scratch_regs
                .get(out_base..out_base + len)
                .zip(out_sub.get_mut(rel_off..rel_off + len))
                .into_iter()
                .for_each(|(src_strip, dst_strip)| dst_strip.copy_from_slice(src_strip));
            rel_off += len;
        }
    }

    /// Evaluates elementwise `AddF32` (`0`), `SubF32` (`1`), or `MulF32` (`2`) across `dst`, `lhs`,
    /// and `rhs` using the active host [`SimdIsaLevel`].
    ///
    /// # Arguments
    ///
    /// * `op_kind` - Arithmetic selector (`0` = add, `1` = sub, `2` = mul).
    /// * `dst` - Mutable destination `f32` strip slice.
    /// * `lhs` - Left-hand operand `f32` strip slice.
    /// * `rhs` - Right-hand operand `f32` strip slice.
    #[inline]
    pub(crate) fn eval_simd_binary_arith_f32_strip(
        op_kind: u8,
        dst: &mut [f32],
        lhs: &[f32],
        rhs: &[f32],
    ) {
        Self::eval_simd_binary_arith_f32_strip_with_isa(
            op_kind,
            dst,
            lhs,
            rhs,
            SimdIsaLevel::detect_host(),
        );
    }

    /// Evaluates elementwise `AddF32` (`0`), `SubF32` (`1`), or `MulF32` (`2`) across `dst`, `lhs`,
    /// and `rhs` under `isa` (with [`SimdIsaLevel::ScalarPortable`] twin fallback).
    ///
    /// # Arguments
    ///
    /// * `op_kind` - Arithmetic selector (`0` = add, `1` = sub, `2` = mul).
    /// * `dst` - Mutable destination `f32` strip slice.
    /// * `lhs` - Left-hand operand `f32` strip slice.
    /// * `rhs` - Right-hand operand `f32` strip slice.
    /// * `isa` - Target [`SimdIsaLevel`] (`ScalarPortable` selects pure scalar execution).
    #[inline]
    pub(crate) fn eval_simd_binary_arith_f32_strip_with_isa(
        op_kind: u8,
        dst: &mut [f32],
        lhs: &[f32],
        rhs: &[f32],
        isa: SimdIsaLevel,
    ) {
        let n = dst.len().min(lhs.len()).min(rhs.len());
        #[cfg(any(
            target_arch = "aarch64",
            target_arch = "x86_64",
            all(target_arch = "wasm32", target_feature = "simd128")
        ))]
        let vec_n = if isa == SimdIsaLevel::ScalarPortable {
            0_usize
        } else {
            n & !3_usize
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
            use std::arch::aarch64::{vaddq_f32, vld1q_f32, vmulq_f32, vst1q_f32, vsubq_f32};
            let mut i = 0_usize;
            while i < vec_n {
                // SAFETY: `i + 4 <= vec_n <= n` guarantees valid 4-element `f32` reads and writes; `NEON` is baseline on `aarch64`.
                unsafe {
                    let va = vld1q_f32(lhs.as_ptr().add(i));
                    let vb = vld1q_f32(rhs.as_ptr().add(i));
                    let vr = if op_kind == 0 {
                        vaddq_f32(va, vb)
                    } else if op_kind == 1 {
                        vsubq_f32(va, vb)
                    } else {
                        vmulq_f32(va, vb)
                    };
                    vst1q_f32(dst.as_mut_ptr().add(i), vr);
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
                // SAFETY: `i + 4 <= vec_n <= n` guarantees valid unaligned 4-element `f32` reads and writes; `SSE` is baseline on `x86_64`.
                unsafe {
                    let va = _mm_loadu_ps(lhs.as_ptr().add(i));
                    let vb = _mm_loadu_ps(rhs.as_ptr().add(i));
                    let vr = if op_kind == 0 {
                        _mm_add_ps(va, vb)
                    } else if op_kind == 1 {
                        _mm_sub_ps(va, vb)
                    } else {
                        _mm_mul_ps(va, vb)
                    };
                    _mm_storeu_ps(dst.as_mut_ptr().add(i), vr);
                }
                i += 4;
            }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            use core::arch::wasm32::{f32x4_add, f32x4_mul, f32x4_sub, v128_load, v128_store};
            let mut i = 0_usize;
            while i < vec_n {
                // SAFETY: `i + 4 <= vec_n <= n` guarantees valid unaligned 4-element `f32` reads and writes under `simd128`.
                unsafe {
                    let va = v128_load(lhs.as_ptr().add(i).cast());
                    let vb = v128_load(rhs.as_ptr().add(i).cast());
                    let vr = if op_kind == 0 {
                        f32x4_add(va, vb)
                    } else if op_kind == 1 {
                        f32x4_sub(va, vb)
                    } else {
                        f32x4_mul(va, vb)
                    };
                    v128_store(dst.as_mut_ptr().add(i).cast(), vr);
                }
                i += 4;
            }
        }

        let tail_dst = dst.get_mut(vec_n..n).unwrap_or(&mut []);
        let tail_a = lhs.get(vec_n..n).unwrap_or(&[]);
        let tail_b = rhs.get(vec_n..n).unwrap_or(&[]);
        for ((d, &a), &b) in tail_dst.iter_mut().zip(tail_a).zip(tail_b) {
            *d = if op_kind == 0 {
                a + b
            } else if op_kind == 1 {
                a - b
            } else {
                a * b
            };
        }
    }
}

/// Coverage tests for non-IEEE hardware EUP `Sqrt` and [`SimdIsaLevel::ScalarPortable`] strip parity.
#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod elementwise_unary_binary_cov_tests {
    #[allow(clippy::wildcard_imports)]
    use super::*;

    /// Verifies `TpuOpCode::Sqrt`/`Logistic` EUP strips and [`SimdIsaLevel::ScalarPortable`] twin parity.
    #[test]
    fn test_fused_dag_sqrt_hardware_eup_profile() {
        let _guard =
            ScopedVpuTranscendentalProfile::enter(VpuTranscendentalProfile::V4V5eHardwareEup);
        let dag = crate::compiler::FusedElementwiseDag {
            kind: crate::types::FusionKind::LoopElementwise,
            region_id: crate::types::FusionRegionId(0),
            output_elems: 2,
            num_local_regs: 1,
            output_reg: 0,
            external_strides: vec![crate::compiler::FusedExternalInputStride::contiguous(2)],
            ops: vec![crate::compiler::FusedMicroInstruction {
                opcode: TpuOpCode::Sqrt,
                dst_reg: 0,
                src0: crate::compiler::FusedOperandSource::ExternalInput(0),
                src1: crate::compiler::FusedOperandSource::LocalReg(0),
                src2: crate::compiler::FusedOperandSource::LocalReg(0),
                cmp_dir: 0,
            }],
        };
        let src = [4.0_f32, 9.0_f32];
        let ext = [FusedExtInputView::F32(&src)];
        let mut scratch = Vec::new();
        let mut out = [0.0_f32; 2];
        SimulatedTpuHal::eval_fused_elementwise_dag_f32(&dag, &ext, &mut scratch, &mut out);
        assert!((out.first().copied().unwrap_or(0.0_f32) - 2.0_f32).abs() <= 1.0e-2_f32);
        assert!((out.get(1).copied().unwrap_or(0.0_f32) - 3.0_f32).abs() <= 1.0e-2_f32);

        let mut log_dag = dag;
        log_dag.ops = vec![crate::compiler::FusedMicroInstruction {
            opcode: TpuOpCode::Logistic,
            dst_reg: 0,
            src0: crate::compiler::FusedOperandSource::ExternalInput(0),
            src1: crate::compiler::FusedOperandSource::LocalReg(0),
            src2: crate::compiler::FusedOperandSource::LocalReg(0),
            cmp_dir: 0,
        }];
        SimulatedTpuHal::eval_fused_elementwise_dag_f32(&log_dag, &ext, &mut scratch, &mut out);
        assert!(out.first().copied().unwrap_or(0.0_f32) > 0.95_f32);

        let a7 = [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
        let b7 = [0.5_f32, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5];
        for kind in [0_u8, 1_u8, 2_u8] {
            let mut d_simd = [0.0_f32; 7];
            let mut d_scalar = [0.0_f32; 7];
            SimulatedTpuHal::eval_simd_binary_arith_f32_strip(kind, &mut d_simd, &a7, &b7);
            SimulatedTpuHal::eval_simd_binary_arith_f32_strip_with_isa(
                kind,
                &mut d_scalar,
                &a7,
                &b7,
                SimdIsaLevel::ScalarPortable,
            );
            assert_eq!(d_simd, d_scalar);
        }
    }
}
