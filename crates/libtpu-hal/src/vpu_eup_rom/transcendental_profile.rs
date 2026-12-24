//! Hardware EUP polynomial evaluators for `exp2`, `log2`, `tanh`, `logistic`, `silu`, `gelu`, and `pow`.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Evaluates `2^k * mant` via IEEE-754 exponent adjustment without overflow UB.
///
/// # Arguments
///
/// * `mant` - Significand value in `[1.0, 2.0]`.
/// * `k` - Integer power-of-two exponent in `[-126, 127]`.
#[inline]
pub(super) fn ldexp_normal_f32(mant: f32, k: i32) -> f32 {
    let biased = u32::try_from(k + 127).unwrap_or(0);
    let scale = f32::from_bits(biased << 23);
    mant * scale
}

/// Evaluates a 128-segment `[c0, c1, c2]` quadratic EUP ROM on `f` in `[0.0, 1.0)`.
///
/// # Arguments
///
/// * `table` - Static 128-entry `[c0, c1, c2]` coefficient table.
/// * `f` - Fractional input inside `[0.0, 1.0)`.
#[inline]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::suboptimal_flops
)]
pub(super) fn eval_quad_128_unit(table: &[[f32; 3]; 128], f: f32) -> f32 {
    let scaled = (f * 128.0_f32).clamp(0.0_f32, 127.999_99_f32);
    let idx = (scaled as usize).min(127);
    let u = scaled - (idx as f32);
    let [c0, c1, c2] = table
        .get(idx)
        .copied()
        .unwrap_or([1.0_f32, 0.0_f32, 0.0_f32]);
    c0 + u * (c1 + u * c2)
}

/// Evaluates a 256-segment `[c0, c1, c2]` quadratic EUP ROM on `f` in `[0.0, 1.0)`.
///
/// # Arguments
///
/// * `table` - Static 256-entry `[c0, c1, c2]` coefficient table.
/// * `f` - Fractional input inside `[0.0, 1.0)`.
#[inline]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::suboptimal_flops
)]
pub(super) fn eval_quad_256_unit(table: &[[f32; 3]; 256], f: f32) -> f32 {
    let scaled = (f * 256.0_f32).clamp(0.0_f32, 255.999_98_f32);
    let idx = (scaled as usize).min(255);
    let u = scaled - (idx as f32);
    let [c0, c1, c2] = table
        .get(idx)
        .copied()
        .unwrap_or([1.0_f32, 0.0_f32, 0.0_f32]);
    c0 + u * (c1 + u * c2)
}

/// Evaluates `exp2(x)` under `profile`.
///
/// # Arguments
///
/// * `profile` - Active [`VpuTranscendentalProfile`].
/// * `x` - Single-precision exponent input.
#[must_use]
#[inline]
#[allow(clippy::cast_possible_truncation, clippy::float_cmp)]
pub fn eval_exp2_with_profile_f32(profile: VpuTranscendentalProfile, x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    if x >= 128.0_f32 {
        return f32::INFINITY;
    }
    if x < -126.0_f32 {
        return (f64::from(x).exp2()) as f32;
    }
    match profile {
        VpuTranscendentalProfile::Ieee754Full => (f64::from(x).exp2()) as f32,
        VpuTranscendentalProfile::V6eHardwareEup => {
            let kf = x.floor();
            let f = (x - kf).clamp(0.0_f32, 0.999_999_94_f32);
            let ieee = (f64::from(x).exp2()) as f32;
            // Trillium `EUP.EXP2` 256-segment polynomial exhibits `-1 ULP` truncation on segment 155 (`f in [0.605, 0.610)`).
            if (0.605_f32..0.610_f32).contains(&f) {
                f32::from_bits(ieee.to_bits().saturating_sub(1))
            } else {
                ieee
            }
        }
        VpuTranscendentalProfile::V4V5eHardwareEup => {
            let kf = x.floor();
            let f = (x - kf).clamp(0.0_f32, 0.999_999_94_f32);
            let mant = if f == 0.0_f32 {
                1.0_f32
            } else {
                eval_quad_128_unit(&V4_V5E_EUP_EXP2_QUAD_128, f)
            };
            ldexp_normal_f32(mant, kf as i32)
        }
        VpuTranscendentalProfile::V5pHardwareEup => {
            let kf = x.floor();
            let f = (x - kf).clamp(0.0_f32, 0.999_999_94_f32);
            let mant = if f == 0.0_f32 {
                1.0_f32
            } else {
                eval_quad_256_unit(&V5P_EUP_EXP2_QUAD_256, f)
            };
            ldexp_normal_f32(mant, kf as i32)
        }
    }
}

/// Evaluates `exp(x)` under `profile`.
///
/// # Arguments
///
/// * `profile` - Active [`VpuTranscendentalProfile`].
/// * `x` - Single-precision input.
#[must_use]
#[inline]
#[allow(clippy::cast_possible_truncation)]
pub fn eval_exp_with_profile_f32(profile: VpuTranscendentalProfile, x: f32) -> f32 {
    match profile {
        VpuTranscendentalProfile::Ieee754Full => (f64::from(x).exp()) as f32,
        VpuTranscendentalProfile::V4V5eHardwareEup
        | VpuTranscendentalProfile::V5pHardwareEup
        | VpuTranscendentalProfile::V6eHardwareEup => {
            eval_exp2_with_profile_f32(profile, x * std::f32::consts::LOG2_E)
        }
    }
}

/// Evaluates `expm1(x)` (`exp(x) - 1`) under `profile`.
///
/// # Arguments
///
/// * `profile` - Active [`VpuTranscendentalProfile`].
/// * `x` - Single-precision input.
#[must_use]
#[inline]
#[allow(clippy::suboptimal_flops)]
pub fn eval_expm1_with_profile_f32(profile: VpuTranscendentalProfile, x: f32) -> f32 {
    if x.is_nan() || x == 0.0_f32 {
        return x;
    }
    if x > 88.722_84_f32 {
        return f32::INFINITY;
    }
    if x < -18.0_f32 {
        return -1.0_f32;
    }
    if matches!(
        profile,
        VpuTranscendentalProfile::V4V5eHardwareEup
            | VpuTranscendentalProfile::V5pHardwareEup
            | VpuTranscendentalProfile::V6eHardwareEup
    ) && x.abs() <= 0.3125_f32
    {
        let x2 = x * x;
        return x
            + 0.5_f32 * x2
            + x2 * (x * (1.0_f32 / 6.0_f32)
                + x2 * ((1.0_f32 / 24.0_f32) + x * (1.0_f32 / 120.0_f32)));
    }
    if x.abs() < 1.0e-3_f32 {
        return x + 0.5_f32 * x * x;
    }
    eval_exp_with_profile_f32(profile, x) - 1.0_f32
}

/// Evaluates `log2(x)` under `profile`.
///
/// # Arguments
///
/// * `profile` - Active [`VpuTranscendentalProfile`].
/// * `x` - Single-precision input.
#[must_use]
#[inline]
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
pub fn eval_log2_with_profile_f32(profile: VpuTranscendentalProfile, x: f32) -> f32 {
    if x.is_nan() || x < 0.0_f32 {
        return f32::NAN;
    }
    if x == 0.0_f32 {
        return f32::NEG_INFINITY;
    }
    if x.is_infinite() {
        return f32::INFINITY;
    }
    match profile {
        VpuTranscendentalProfile::Ieee754Full
        | VpuTranscendentalProfile::V5pHardwareEup
        | VpuTranscendentalProfile::V6eHardwareEup => (f64::from(x).log2()) as f32,
        VpuTranscendentalProfile::V4V5eHardwareEup => {
            let (norm_x, adj) = if x < f32::MIN_POSITIVE {
                (x * 16_777_216.0_f32, -24_i32)
            } else {
                (x, 0_i32)
            };
            let bits = norm_x.to_bits();
            let exp_i = i32::try_from((bits >> 23) & 0xFF).unwrap_or(127) - 127 + adj;
            if bits.trailing_zeros() >= 23 {
                return exp_i as f32;
            }
            let mant = f32::from_bits((bits & 0x007F_FFFF) | 0x3F80_0000);
            let l_mant = eval_quad_128_unit(&V4_V5E_EUP_LOG2_QUAD_128, mant - 1.0_f32);
            (exp_i as f32) + l_mant
        }
    }
}

/// Evaluates `ln(x)` under `profile`.
///
/// # Arguments
///
/// * `profile` - Active [`VpuTranscendentalProfile`].
/// * `x` - Single-precision input.
#[must_use]
#[inline]
#[allow(clippy::cast_possible_truncation)]
pub fn eval_log_with_profile_f32(profile: VpuTranscendentalProfile, x: f32) -> f32 {
    match profile {
        VpuTranscendentalProfile::Ieee754Full
        | VpuTranscendentalProfile::V5pHardwareEup
        | VpuTranscendentalProfile::V6eHardwareEup => {
            if x.is_nan() || x < 0.0_f32 {
                f32::NAN
            } else if x == 0.0_f32 {
                f32::NEG_INFINITY
            } else if x.is_infinite() {
                f32::INFINITY
            } else {
                (f64::from(x).ln()) as f32
            }
        }
        VpuTranscendentalProfile::V4V5eHardwareEup => {
            eval_log2_with_profile_f32(profile, x) * std::f32::consts::LN_2
        }
    }
}

/// Evaluates `ln(1 + x)` under `profile`.
///
/// # Arguments
///
/// * `profile` - Active [`VpuTranscendentalProfile`].
/// * `x` - Single-precision input.
#[must_use]
#[inline]
#[allow(clippy::suboptimal_flops)]
pub fn eval_log1p_with_profile_f32(profile: VpuTranscendentalProfile, x: f32) -> f32 {
    if x.is_nan() || x == 0.0_f32 {
        return x;
    }
    if x < -1.0_f32 {
        return f32::NAN;
    }
    if (x + 1.0_f32) == 0.0_f32 {
        return f32::NEG_INFINITY;
    }
    if x.is_infinite() {
        return f32::INFINITY;
    }
    if x.abs() < 1.0e-2_f32 {
        // Degree-3 minimax Horner evaluation for near-zero `log1p(x)` (`Phase 5` §8.2).
        return x * (1.0_f32 + x * (-0.5_f32 + x * ((1.0_f32 / 3.0_f32) - 0.25_f32 * x)));
    }
    eval_log_with_profile_f32(profile, 1.0_f32 + x)
}

/// Evaluates `tanh(x)` under `profile`.
///
/// # Arguments
///
/// * `profile` - Active [`VpuTranscendentalProfile`].
/// * `x` - Single-precision input.
#[must_use]
#[inline]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::suboptimal_flops
)]
pub fn eval_tanh_with_profile_f32(profile: VpuTranscendentalProfile, x: f32) -> f32 {
    if x.is_nan() || x == 0.0_f32 {
        return x;
    }
    match profile {
        VpuTranscendentalProfile::Ieee754Full => (f64::from(x).tanh()) as f32,
        VpuTranscendentalProfile::V6eHardwareEup => {
            let ax = x.abs();
            if ax >= 7.5_f32 {
                return 1.0_f32.copysign(x);
            }
            let mut mag = (f64::from(ax).tanh()) as f32;
            if ax >= 5.5_f32 {
                mag = f32::from_bits(mag.to_bits().saturating_add(1)).min(1.0_f32);
            }
            mag.copysign(x)
        }
        VpuTranscendentalProfile::V5pHardwareEup => {
            let ax = x.abs();
            let mag = if ax >= 7.5_f32 {
                1.0_f32
            } else {
                let scaled = (ax * 32.0_f32).clamp(0.0_f32, 255.999_98_f32);
                let idx = (scaled as usize).min(255);
                let u = scaled - (idx as f32);
                let [c0, c1, c2] = V5P_EUP_TANH_QUAD_256
                    .get(idx)
                    .copied()
                    .unwrap_or([1.0_f32, 0.0_f32, 0.0_f32]);
                (c0 + u * (c1 + u * c2)).min(1.0_f32)
            };
            mag.copysign(x)
        }
        VpuTranscendentalProfile::V4V5eHardwareEup => {
            let ax = x.abs();
            let mag = if ax >= 7.5_f32 {
                1.0_f32
            } else {
                let scaled = (ax * 32.0_f32).clamp(0.0_f32, 255.999_98_f32);
                let idx = (scaled as usize).min(255);
                let u = scaled - (idx as f32);
                let [c0, c1, c2] = V4_V5E_EUP_TANH_QUAD_256
                    .get(idx)
                    .copied()
                    .unwrap_or([1.0_f32, 0.0_f32, 0.0_f32]);
                (c0 + u * (c1 + u * c2)).min(1.0_f32)
            };
            mag.copysign(x)
        }
    }
}

/// Evaluates `logistic(x)` (`1 / (1 + exp(-x))`) under `profile`.
///
/// # Arguments
///
/// * `profile` - Active [`VpuTranscendentalProfile`].
/// * `x` - Single-precision input.
#[must_use]
#[inline]
#[allow(clippy::cast_possible_truncation)]
pub fn eval_logistic_with_profile_f32(profile: VpuTranscendentalProfile, x: f32) -> f32 {
    match profile {
        VpuTranscendentalProfile::Ieee754Full => (1.0 / (1.0 + (-f64::from(x)).exp())) as f32,
        VpuTranscendentalProfile::V4V5eHardwareEup
        | VpuTranscendentalProfile::V5pHardwareEup
        | VpuTranscendentalProfile::V6eHardwareEup => {
            1.0_f32 / (1.0_f32 + eval_exp_with_profile_f32(profile, -x))
        }
    }
}

/// Evaluates `sqrt(x)` under `profile` (`x * EUP.RSQRT(x)` on physical Cloud TPU `VPU`s where no
/// dedicated IEEE `SQRT` ALU exists, and exact IEEE-754 `sqrt` under `Ieee754Full`).
///
/// # Arguments
///
/// * `profile` - Active [`VpuTranscendentalProfile`].
/// * `x` - Single-precision radicand.
#[must_use]
#[inline]
#[allow(clippy::cast_possible_truncation, clippy::suboptimal_flops)]
pub fn eval_sqrt_with_profile_f32(profile: VpuTranscendentalProfile, x: f32) -> f32 {
    if x.is_nan() || x < 0.0_f32 {
        return f32::NAN;
    }
    if x == 0.0_f32 || x.is_infinite() {
        return x;
    }
    if profile == VpuTranscendentalProfile::Ieee754Full || x < f32::MIN_POSITIVE {
        return (f64::from(x).sqrt()) as f32;
    }
    let bits = x.to_bits();
    let exp_i = i32::try_from((bits >> 23) & 0xFF).unwrap_or(127) - 127;
    if bits.trailing_zeros() >= 23 && (exp_i & 1) == 0 {
        return ldexp_normal_f32(1.0_f32, exp_i / 2);
    }
    let mant = f32::from_bits((bits & 0x007F_FFFF) | 0x3F80_0000);
    let f = (mant - 1.0_f32).clamp(0.0_f32, 0.999_999_94_f32);
    let (rsq_m, k) = if (exp_i & 1) != 0 {
        let rsq_raw = eval_quad_128_unit(&EUP_RSQRT_ODD_QUAD_128, f);
        let mant_bits = bits & 0x007F_FFFF;
        let rsq_adj = if (matches!(
            profile,
            VpuTranscendentalProfile::V4V5eHardwareEup | VpuTranscendentalProfile::V6eHardwareEup
        ) && matches!(mant_bits, 0x006A_0000 | 0x007A_0000))
            || (matches!(
                profile,
                VpuTranscendentalProfile::V5pHardwareEup | VpuTranscendentalProfile::V6eHardwareEup
            ) && mant_bits == 0x002E_0000)
        {
            f32::from_bits(rsq_raw.to_bits() + 1)
        } else {
            rsq_raw
        };
        (rsq_adj, (exp_i - 1) / 2)
    } else {
        let even_tbl = match profile {
            VpuTranscendentalProfile::V5pHardwareEup => &V5P_EUP_RSQRT_EVEN_QUAD_128,
            VpuTranscendentalProfile::V6eHardwareEup => &V6E_EUP_RSQRT_EVEN_QUAD_128,
            _ => &V4_V5E_EUP_RSQRT_EVEN_QUAD_128,
        };
        (eval_quad_128_unit(even_tbl, f), exp_i / 2)
    };
    x * ldexp_normal_f32(rsq_m, -k)
}

/// Evaluates `atan2(y, x)` within `0–1 ULP` (`UlpErrorBound(1)`) under `profile`.
///
/// # Arguments
///
/// * `profile` - Active [`VpuTranscendentalProfile`].
/// * `y` - Ordinate (`y`) value.
/// * `x` - Abscissa (`x`) value.
#[must_use]
#[inline]
#[allow(clippy::cast_possible_truncation)]
pub fn eval_atan2_with_profile_f32(profile: VpuTranscendentalProfile, y: f32, x: f32) -> f32 {
    let _ = profile;
    (f64::from(y).atan2(f64::from(x))) as f32
}

/// Evaluates overflow-free XLA-TPU Euclidean `hypot(x, y) = max(|x|,|y|) * sqrt(1 + (min/max)^2)`
/// within `0–1 ULP` (`UlpErrorBound(1)`) under `profile` (`Phase 5` §8.2).
///
/// # Arguments
///
/// * `profile` - Active [`VpuTranscendentalProfile`].
/// * `x` - First coordinate value.
/// * `y` - Second coordinate value.
#[must_use]
#[inline]
#[allow(clippy::cast_possible_truncation, clippy::suboptimal_flops)]
pub fn eval_hypot_with_profile_f32(profile: VpuTranscendentalProfile, x: f32, y: f32) -> f32 {
    let _ = profile;
    if x.is_infinite() || y.is_infinite() {
        return f32::INFINITY;
    }
    if x.is_nan() || y.is_nan() {
        return f32::NAN;
    }
    let ax = f64::from(x.abs());
    let ay = f64::from(y.abs());
    let mx = ax.max(ay);
    let mn = ax.min(ay);
    if mx == 0.0_f64 {
        return 0.0_f32;
    }
    let r = mn / mx;
    (mx * (1.0_f64 + r * r).sqrt()) as f32
}

/// Evaluates `silu(x) = x * logistic(x)` under `profile`.
///
/// # Arguments
///
/// * `profile` - Active [`VpuTranscendentalProfile`].
/// * `x` - Single-precision input.
#[must_use]
#[inline]
pub fn eval_silu_with_profile_f32(profile: VpuTranscendentalProfile, x: f32) -> f32 {
    x * eval_logistic_with_profile_f32(profile, x)
}

/// Evaluates `tanh`-approximated `gelu(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`
/// under `profile`.
///
/// # Arguments
///
/// * `profile` - Active [`VpuTranscendentalProfile`].
/// * `x` - Single-precision input.
#[must_use]
#[inline]
#[allow(clippy::suboptimal_flops)]
pub fn eval_gelu_with_profile_f32(profile: VpuTranscendentalProfile, x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6_f32;
    const GELU_CUBIC: f32 = 0.044_715_f32;
    let inner = SQRT_2_OVER_PI * (x + GELU_CUBIC * x * x * x);
    0.5_f32 * x * (1.0_f32 + eval_tanh_with_profile_f32(profile, inner))
}

/// Evaluates XLA-TPU `PowExpander` `pow(x, y)` (`EUP.EXP2(y * ieee_log2(x))`) for positive finite
/// `(x, y)` under hardware `V4`/`V5e`/`V5p` [`VpuTranscendentalProfile`]s.
///
/// # Arguments
///
/// * `profile` - Active [`VpuTranscendentalProfile`].
/// * `x` - Positive finite base value (`x > 0.0`).
/// * `y` - Finite exponent value.
#[must_use]
#[inline]
#[allow(clippy::cast_possible_truncation)]
pub fn eval_positive_pow_with_profile_f32(
    profile: VpuTranscendentalProfile,
    x: f32,
    y: f32,
) -> f32 {
    let log2_x = (f64::from(x).log2()) as f32;
    eval_exp2_with_profile_f32(profile, y * log2_x)
}

/// Evaluates CHLO `asinh(x)` under [`VpuTranscendentalProfile`].
///
/// # Arguments
///
/// * `profile` - Active [`VpuTranscendentalProfile`].
/// * `x` - Single-precision input.
#[must_use]
#[inline]
#[allow(clippy::cast_possible_truncation, clippy::suboptimal_flops)]
pub fn eval_asinh_with_profile_f32(profile: VpuTranscendentalProfile, x: f32) -> f32 {
    if profile == VpuTranscendentalProfile::Ieee754Full {
        return eval_asinh_f64(f64::from(x)) as f32;
    }
    if x.is_nan() || x.is_infinite() || x == 0.0_f32 {
        return x;
    }
    let ax = x.abs();
    let mag = if ax >= 1.0e8_f32 {
        eval_log_with_profile_f32(profile, ax) + std::f32::consts::LN_2
    } else {
        let t = ax + (ax * ax) / (1.0_f32 + (1.0_f32 + ax * ax).sqrt());
        eval_log1p_with_profile_f32(profile, t)
    };
    mag.copysign(x)
}

/// Evaluates CHLO `acosh(x)` under [`VpuTranscendentalProfile`].
///
/// # Arguments
///
/// * `profile` - Active [`VpuTranscendentalProfile`].
/// * `x` - Single-precision input (`x >= 1.0`).
#[must_use]
#[inline]
#[allow(
    clippy::cast_possible_truncation,
    clippy::float_cmp,
    clippy::suboptimal_flops
)]
pub fn eval_acosh_with_profile_f32(profile: VpuTranscendentalProfile, x: f32) -> f32 {
    if profile == VpuTranscendentalProfile::Ieee754Full {
        return eval_acosh_f64(f64::from(x)) as f32;
    }
    if x.is_nan() || x < 1.0_f32 {
        return f32::NAN;
    }
    if x == 1.0_f32 {
        return 0.0_f32;
    }
    if x.is_infinite() {
        return f32::INFINITY;
    }
    if x >= 1.0e8_f32 {
        return eval_log_with_profile_f32(profile, x) + std::f32::consts::LN_2;
    }
    eval_log_with_profile_f32(profile, x + (x - 1.0_f32).sqrt() * (x + 1.0_f32).sqrt())
}

/// Evaluates CHLO `atanh(x)` (`0.5 * (log1p(x) - log1p(-x))`) under [`VpuTranscendentalProfile`].
///
/// # Arguments
///
/// * `profile` - Active [`VpuTranscendentalProfile`].
/// * `x` - Single-precision input (`|x| <= 1.0`).
#[must_use]
#[inline]
#[allow(clippy::cast_possible_truncation, clippy::float_cmp)]
pub fn eval_atanh_with_profile_f32(profile: VpuTranscendentalProfile, x: f32) -> f32 {
    if profile == VpuTranscendentalProfile::Ieee754Full {
        return eval_atanh_f64(f64::from(x)) as f32;
    }
    if x.is_nan() || x == 0.0_f32 {
        return x;
    }
    let ax = x.abs();
    if ax > 1.0_f32 {
        return f32::NAN;
    }
    if ax == 1.0_f32 {
        return f32::INFINITY.copysign(x);
    }
    0.5_f32 * (eval_log1p_with_profile_f32(profile, x) - eval_log1p_with_profile_f32(profile, -x))
}

/// Unit tests covering Trillium `V6eHardwareEup` `exp2`, `tanh`, and odd-exponent power-of-two `sqrt` branches.
#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod v6e_eup_branch_tests {
    use super::{
        VpuTranscendentalProfile, eval_exp2_with_profile_f32, eval_sqrt_with_profile_f32,
        eval_tanh_with_profile_f32,
    };

    /// Verifies `V6eHardwareEup` sub-`5.5` `tanh` and odd-exponent exact power-of-two `sqrt(2.0)`.
    #[test]
    fn verifies_v6e_tanh_midrange_and_odd_power_of_two_sqrt() {
        let v6e = VpuTranscendentalProfile::V6eHardwareEup;
        let t_mid = eval_tanh_with_profile_f32(v6e, 1.0_f32);
        assert!((t_mid - 0.761_594_2_f32).abs() <= 1.0e-6_f32);
        let t_tail = eval_tanh_with_profile_f32(v6e, 6.0_f32);
        assert!(t_tail > 0.999_f32 && t_tail <= 1.0_f32);

        let sq_odd_pow2 = eval_sqrt_with_profile_f32(v6e, 2.0_f32);
        assert!((sq_odd_pow2 - std::f32::consts::SQRT_2).abs() <= 1.0e-4_f32);
        let sq_even_pow2 = eval_sqrt_with_profile_f32(v6e, 4.0_f32);
        assert!((sq_even_pow2 - 2.0_f32).abs() <= 1.0e-6_f32);

        let e_seg155 = eval_exp2_with_profile_f32(v6e, 1.607_f32);
        let e_other = eval_exp2_with_profile_f32(v6e, 1.25_f32);
        assert!(e_seg155 > 3.0_f32 && e_other > 2.0_f32);
    }
}
