//! Calibrated Cloud TPU VPU Extended Unary Pipeline (`EUP`) hardware polynomial ROM models.
//!
//! Models generation-specific `TensorCore` `VPU` `EUP` transcendental hardware execution across:
//! - [`VpuTranscendentalProfile::Ieee754Full`]: 23-bit IEEE-754 RNE (`TPU v6e` `Ghostfish`, `TPU v7x` `Ironwood`, and default host/CI simulator).
//! - [`VpuTranscendentalProfile::V4V5eHardwareEup`]: 18-bit 128/256-segment piecewise-quadratic silicon EUP ROM (`TPU v4` `Pufferfish` and `TPU v5e` `Viperfish-lite`).
//! - [`VpuTranscendentalProfile::V5pHardwareEup`]: 20-bit 128-segment `EUP.EXP2` + 23-bit `EUP.LOG2`/`EUP.TANH` (`TPU v5p` `Viperfish`).

use crate::compiler::TpuOpCode;
use crate::types::TpuGeneration;
use std::sync::atomic::{AtomicU8, Ordering};

/// Active process-wide hardware VPU transcendental profile discriminant (`0 = Ieee754Full`).
static ACTIVE_VPU_PROFILE: AtomicU8 = AtomicU8::new(0);

/// Generation-specific `TensorCore` VPU Extended Unary Pipeline (`EUP`) transcendental profile.
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum VpuTranscendentalProfile {
    /// Full 23-bit IEEE-754 round-to-nearest-even evaluation (`v6e`, `v7x`, and virtual/CI hosts).
    #[default]
    Ieee754Full = 0,
    /// Physical `TPU v4` (`Pufferfish`) and `TPU v5e` (`Viperfish-lite`) 18-bit quadratic EUP ROM.
    V4V5eHardwareEup = 1,
    /// Physical `TPU v5p` (`Viperfish`) 20-bit `EUP.EXP2` quadratic ROM + 23-bit `LOG2`/`TANH`.
    V5pHardwareEup = 2,
}

impl VpuTranscendentalProfile {
    /// Decodes a raw 8-bit atomic profile tag into [`VpuTranscendentalProfile`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw profile discriminant (`0..=2`).
    #[must_use]
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            1 => Self::V4V5eHardwareEup,
            2 => Self::V5pHardwareEup,
            _ => Self::Ieee754Full,
        }
    }

    /// Selects the hardware [`VpuTranscendentalProfile`] for `generation` when bound to a real POSIX
    /// `/dev/accel*` or `/dev/vfio/*` Cloud TPU device (`is_physical_posix == true`).
    ///
    /// # Arguments
    ///
    /// * `generation` - Discovered [`TpuGeneration`].
    /// * `is_physical_posix` - Whether the HAL is bound to a real POSIX character device node.
    #[must_use]
    pub const fn for_physical_generation(
        generation: TpuGeneration,
        is_physical_posix: bool,
    ) -> Self {
        if !is_physical_posix {
            return Self::Ieee754Full;
        }
        match generation {
            TpuGeneration::V4 | TpuGeneration::V4Lite | TpuGeneration::V5e => {
                Self::V4V5eHardwareEup
            }
            TpuGeneration::V5p => Self::V5pHardwareEup,
            TpuGeneration::V2 | TpuGeneration::V3 | TpuGeneration::V6e | TpuGeneration::V7x => {
                Self::Ieee754Full
            }
        }
    }
}

/// Returns the currently active [`VpuTranscendentalProfile`] across host evaluation workers.
#[must_use]
#[inline]
pub fn active_vpu_transcendental_profile() -> VpuTranscendentalProfile {
    VpuTranscendentalProfile::from_raw(ACTIVE_VPU_PROFILE.load(Ordering::Relaxed))
}

/// RAII scope guard temporarily activating a [`VpuTranscendentalProfile`] and restoring the prior
/// profile upon drop (`ScopedVpuTranscendentalProfile`).
#[derive(Debug)]
pub struct ScopedVpuTranscendentalProfile {
    /// Previous raw discriminant to restore on drop (`None` when entry was a no-op).
    prev_raw: Option<u8>,
}

impl ScopedVpuTranscendentalProfile {
    /// Enters `profile` for the lifetime of the returned guard.
    ///
    /// # Arguments
    ///
    /// * `profile` - Target [`VpuTranscendentalProfile`] to activate.
    #[must_use]
    #[inline]
    pub fn enter(profile: VpuTranscendentalProfile) -> Self {
        let next_raw = profile as u8;
        let cur_raw = ACTIVE_VPU_PROFILE.load(Ordering::Relaxed);
        if next_raw == cur_raw {
            return Self { prev_raw: None };
        }
        ACTIVE_VPU_PROFILE.store(next_raw, Ordering::Relaxed);
        Self {
            prev_raw: Some(cur_raw),
        }
    }
}

impl Drop for ScopedVpuTranscendentalProfile {
    fn drop(&mut self) {
        if let Some(prev) = self.prev_raw {
            ACTIVE_VPU_PROFILE.store(prev, Ordering::Relaxed);
        }
    }
}

/// Evaluates `2^k * mant` via IEEE-754 exponent adjustment without overflow UB.
///
/// # Arguments
///
/// * `mant` - Significand value in `[1.0, 2.0]`.
/// * `k` - Integer power-of-two exponent in `[-126, 127]`.
#[inline]
fn ldexp_normal_f32(mant: f32, k: i32) -> f32 {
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
fn eval_quad_128_unit(table: &[[f32; 3]; 128], f: f32) -> f32 {
    let scaled = (f * 128.0_f32).clamp(0.0_f32, 127.999_99_f32);
    let idx = (scaled as usize).min(127);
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
                eval_quad_128_unit(&V5P_EUP_EXP2_QUAD_128, f)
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
        VpuTranscendentalProfile::V4V5eHardwareEup | VpuTranscendentalProfile::V5pHardwareEup => {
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
        VpuTranscendentalProfile::Ieee754Full | VpuTranscendentalProfile::V5pHardwareEup => {
            (f64::from(x).log2()) as f32
        }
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
        VpuTranscendentalProfile::Ieee754Full | VpuTranscendentalProfile::V5pHardwareEup => {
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
    if x.abs() < 1.0e-3_f32 {
        return x - 0.5_f32 * x * x;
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
        VpuTranscendentalProfile::Ieee754Full | VpuTranscendentalProfile::V5pHardwareEup => {
            (f64::from(x).tanh()) as f32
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
        VpuTranscendentalProfile::V4V5eHardwareEup | VpuTranscendentalProfile::V5pHardwareEup => {
            1.0_f32 / (1.0_f32 + eval_exp_with_profile_f32(profile, -x))
        }
    }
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
        return super::SimulatedTpuHal::eval_asinh_f64(f64::from(x)) as f32;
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
        return super::SimulatedTpuHal::eval_acosh_f64(f64::from(x)) as f32;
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
        return super::SimulatedTpuHal::eval_atanh_f64(f64::from(x)) as f32;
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

/// Evaluates an `F32` unary EUP [`TpuOpCode`] slice directly under the active hardware
/// [`VpuTranscendentalProfile`] when a physical `V4`/`V5e`/`V5p` profile is active.
///
/// Returns `None` when [`VpuTranscendentalProfile::Ieee754Full`] is active or `opcode` is not an
/// EUP-calibrated unary transcendental.
///
/// # Arguments
///
/// * `opcode` - Target unary [`TpuOpCode`].
/// * `input_bytes` - Raw little-endian `f32` byte slice (`4` bytes per element).
#[must_use]
pub fn try_eval_active_f32_eup_unary_op(opcode: TpuOpCode, input_bytes: &[u8]) -> Option<Vec<u8>> {
    let profile = active_vpu_transcendental_profile();
    if profile == VpuTranscendentalProfile::Ieee754Full {
        return None;
    }
    let map_fn: fn(VpuTranscendentalProfile, f32) -> f32 = match opcode {
        TpuOpCode::ExpF32 => eval_exp_with_profile_f32,
        TpuOpCode::Expm1 => eval_expm1_with_profile_f32,
        TpuOpCode::Log => eval_log_with_profile_f32,
        TpuOpCode::Log1p => eval_log1p_with_profile_f32,
        TpuOpCode::TanhF32 => eval_tanh_with_profile_f32,
        TpuOpCode::Logistic => eval_logistic_with_profile_f32,
        TpuOpCode::Asinh => eval_asinh_with_profile_f32,
        TpuOpCode::Acosh => eval_acosh_with_profile_f32,
        TpuOpCode::Atanh => eval_atanh_with_profile_f32,
        _ => return None,
    };
    let mut out = Vec::with_capacity((input_bytes.len() / 4) * 4);
    for chunk in input_bytes.chunks_exact(4) {
        let &[b0, b1, b2, b3] = chunk.first_chunk::<4>().unwrap_or(&[0_u8; 4]);
        let y = map_fn(profile, f32::from_le_bytes([b0, b1, b2, b3]));
        out.extend_from_slice(&y.to_le_bytes());
    }
    Some(out)
}

/// Calibrated 128-segment `[c0, c1, c2]` quadratic EUP ROM for `exp2(f)` (`f in [0, 1)`) on `TPU v4` (`Pufferfish`) and `TPU v5e` (`Viperfish-lite`).
const V4_V5E_EUP_EXP2_QUAD_128: [[f32; 3]; 128] = [
    [
        f32::from_bits(0x3F7F_FFED),
        f32::from_bits(0x3BB1_1EAB),
        f32::from_bits(0x37D2_4925),
    ],
    [
        f32::from_bits(0x3F80_B1DB),
        f32::from_bits(0x3BB2_73CF),
        f32::from_bits(0x3779_E79E),
    ],
    [
        f32::from_bits(0x3F81_64CC),
        f32::from_bits(0x3BB3_69AB),
        f32::from_bits(0x377A_AAAB),
    ],
    [
        f32::from_bits(0x3F82_18B3),
        f32::from_bits(0x3BB4_61AB),
        f32::from_bits(0x3774_9249),
    ],
    [
        f32::from_bits(0x3F82_CD90),
        f32::from_bits(0x3BB5_56AB),
        f32::from_bits(0x3779_E79E),
    ],
    [
        f32::from_bits(0x3F83_8363),
        f32::from_bits(0x3BB6_4BCF),
        f32::from_bits(0x3779_E79E),
    ],
    [
        f32::from_bits(0x3F84_3A2C),
        f32::from_bits(0x3BB7_41AB),
        f32::from_bits(0x377A_AAAB),
    ],
    [
        f32::from_bits(0x3F84_F1EB),
        f32::from_bits(0x3BB8_39AB),
        f32::from_bits(0x3774_9249),
    ],
    [
        f32::from_bits(0x3F85_AAC0),
        f32::from_bits(0x3BB9_3E3D),
        f32::from_bits(0x3784_F3CF),
    ],
    [
        f32::from_bits(0x3F86_6483),
        f32::from_bits(0x3BBA_47E8),
        f32::from_bits(0x3783_CF3D),
    ],
    [
        f32::from_bits(0x3F87_1F4F),
        f32::from_bits(0x3BBB_4E92),
        f32::from_bits(0x3783_CF3D),
    ],
    [
        f32::from_bits(0x3F87_DB21),
        f32::from_bits(0x3BBC_5618),
        f32::from_bits(0x3784_9249),
    ],
    [
        f32::from_bits(0x3F88_97FC),
        f32::from_bits(0x3BBD_5B18),
        f32::from_bits(0x3787_3CF4),
    ],
    [
        f32::from_bits(0x3F89_55DD),
        f32::from_bits(0x3BBE_6655),
        f32::from_bits(0x3782_AAAB),
    ],
    [
        f32::from_bits(0x3F8A_14C7),
        f32::from_bits(0x3BBF_6B55),
        f32::from_bits(0x3785_5555),
    ],
    [
        f32::from_bits(0x3F8A_D4B7),
        f32::from_bits(0x3BC0_74AB),
        f32::from_bits(0x3783_CF3D),
    ],
    [
        f32::from_bits(0x3F8B_95C0),
        f32::from_bits(0x3BC1_7F86),
        f32::from_bits(0x3788_6186),
    ],
    [
        f32::from_bits(0x3F8C_57C8),
        f32::from_bits(0x3BC2_8E00),
        f32::from_bits(0x378B_6DB7),
    ],
    [
        f32::from_bits(0x3F8D_1AE1),
        f32::from_bits(0x3BC3_9E00),
        f32::from_bits(0x378B_6DB7),
    ],
    [
        f32::from_bits(0x3F8D_DF0A),
        f32::from_bits(0x3BC4_B1E8),
        f32::from_bits(0x3787_9E7A),
    ],
    [
        f32::from_bits(0x3F8E_A444),
        f32::from_bits(0x3BC5_C03D),
        f32::from_bits(0x378A_4925),
    ],
    [
        f32::from_bits(0x3F8F_6A8E),
        f32::from_bits(0x3BC6_D318),
        f32::from_bits(0x3787_3CF4),
    ],
    [
        f32::from_bits(0x3F90_31E9),
        f32::from_bits(0x3BC7_E318),
        f32::from_bits(0x3787_3CF4),
    ],
    [
        f32::from_bits(0x3F90_FA54),
        f32::from_bits(0x3BC8_F355),
        f32::from_bits(0x3788_6186),
    ],
    [
        f32::from_bits(0x3F91_C3E0),
        f32::from_bits(0x3BC9_FFE8),
        f32::from_bits(0x3790_0000),
    ],
    [
        f32::from_bits(0x3F92_8E70),
        f32::from_bits(0x3BCB_1E3D),
        f32::from_bits(0x3792_AAAB),
    ],
    [
        f32::from_bits(0x3F93_5A21),
        f32::from_bits(0x3BCC_3E3D),
        f32::from_bits(0x3792_AAAB),
    ],
    [
        f32::from_bits(0x3F94_26F2),
        f32::from_bits(0x3BCD_6155),
        f32::from_bits(0x3790_C30C),
    ],
    [
        f32::from_bits(0x3F94_F4E4),
        f32::from_bits(0x3BCE_8155),
        f32::from_bits(0x3790_C30C),
    ],
    [
        f32::from_bits(0x3F95_C3F6),
        f32::from_bits(0x3BCF_A2C3),
        f32::from_bits(0x3790_0000),
    ],
    [
        f32::from_bits(0x3F96_9429),
        f32::from_bits(0x3BD0_C118),
        f32::from_bits(0x3792_AAAB),
    ],
    [
        f32::from_bits(0x3F97_657C),
        f32::from_bits(0x3BD1_E3B7),
        f32::from_bits(0x3790_0000),
    ],
    [
        f32::from_bits(0x3F98_3800),
        f32::from_bits(0x3BD2_FDDB),
        f32::from_bits(0x3797_3CF4),
    ],
    [
        f32::from_bits(0x3F99_0B95),
        f32::from_bits(0x3BD4_2918),
        f32::from_bits(0x3795_B6DB),
    ],
    [
        f32::from_bits(0x3F99_E054),
        f32::from_bits(0x3BD5_533D),
        f32::from_bits(0x3795_5555),
    ],
    [
        f32::from_bits(0x3F9A_B63D),
        f32::from_bits(0x3BD6_7C00),
        f32::from_bits(0x3796_DB6E),
    ],
    [
        f32::from_bits(0x3F9B_8D50),
        f32::from_bits(0x3BD7_A5DB),
        f32::from_bits(0x3797_3CF4),
    ],
    [
        f32::from_bits(0x3F9C_658D),
        f32::from_bits(0x3BD8_D118),
        f32::from_bits(0x3795_B6DB),
    ],
    [
        f32::from_bits(0x3F9D_3EF4),
        f32::from_bits(0x3BD9_FB3D),
        f32::from_bits(0x3795_5555),
    ],
    [
        f32::from_bits(0x3F9E_1985),
        f32::from_bits(0x3BDB_2400),
        f32::from_bits(0x3796_DB6E),
    ],
    [
        f32::from_bits(0x3F9E_F540),
        f32::from_bits(0x3BDC_3D92),
        f32::from_bits(0x37A1_2492),
    ],
    [
        f32::from_bits(0x3F9F_D21E),
        f32::from_bits(0x3BDD_7C00),
        f32::from_bits(0x37A0_0000),
    ],
    [
        f32::from_bits(0x3FA0_B03A),
        f32::from_bits(0x3BDE_B900),
        f32::from_bits(0x379F_9E7A),
    ],
    [
        f32::from_bits(0x3FA1_8F92),
        f32::from_bits(0x3BDF_F7CF),
        f32::from_bits(0x379C_F3CF),
    ],
    [
        f32::from_bits(0x3FA2_7028),
        f32::from_bits(0x3BE1_32AB),
        f32::from_bits(0x37A0_0000),
    ],
    [
        f32::from_bits(0x3FA3_51FA),
        f32::from_bits(0x3BE2_71DB),
        f32::from_bits(0x379D_5555),
    ],
    [
        f32::from_bits(0x3FA4_350A),
        f32::from_bits(0x3BE3_AC00),
        f32::from_bits(0x37A0_0000),
    ],
    [
        f32::from_bits(0x3FA5_1956),
        f32::from_bits(0x3BE4_EA6E),
        f32::from_bits(0x379E_DB6E),
    ],
    [
        f32::from_bits(0x3FA5_FEE0),
        f32::from_bits(0x3BE5_FF7A),
        f32::from_bits(0x37A5_B6DB),
    ],
    [
        f32::from_bits(0x3FA6_E585),
        f32::from_bits(0x3BE7_4B9E),
        f32::from_bits(0x37A4_9249),
    ],
    [
        f32::from_bits(0x3FA7_CD76),
        f32::from_bits(0x3BE8_9531),
        f32::from_bits(0x37A5_B6DB),
    ],
    [
        f32::from_bits(0x3FA8_B6B1),
        f32::from_bits(0x3BE9_E0CF),
        f32::from_bits(0x37A5_B6DB),
    ],
    [
        f32::from_bits(0x3FA9_A138),
        f32::from_bits(0x3BEB_2A18),
        f32::from_bits(0x37A7_9E7A),
    ],
    [
        f32::from_bits(0x3FAA_8D09),
        f32::from_bits(0x3BEC_7755),
        f32::from_bits(0x37A5_5555),
    ],
    [
        f32::from_bits(0x3FAB_7A26),
        f32::from_bits(0x3BED_C0E8),
        f32::from_bits(0x37A6_79E8),
    ],
    [
        f32::from_bits(0x3FAC_688D),
        f32::from_bits(0x3BEF_0DE8),
        f32::from_bits(0x37A4_9249),
    ],
    [
        f32::from_bits(0x3FAD_5840),
        f32::from_bits(0x3BF0_3F25),
        f32::from_bits(0x37AB_6DB7),
    ],
    [
        f32::from_bits(0x3FAE_492A),
        f32::from_bits(0x3BF1_94DB),
        f32::from_bits(0x37AB_6DB7),
    ],
    [
        f32::from_bits(0x3FAF_3B6B),
        f32::from_bits(0x3BF2_EA00),
        f32::from_bits(0x37AB_6DB7),
    ],
    [
        f32::from_bits(0x3FB0_2F00),
        f32::from_bits(0x3BF4_4092),
        f32::from_bits(0x37AA_AAAB),
    ],
    [
        f32::from_bits(0x3FB1_23EC),
        f32::from_bits(0x3BF5_9592),
        f32::from_bits(0x37AA_4925),
    ],
    [
        f32::from_bits(0x3FB2_1A2C),
        f32::from_bits(0x3BF6_EDCF),
        f32::from_bits(0x37A8_6186),
    ],
    [
        f32::from_bits(0x3FB3_11C3),
        f32::from_bits(0x3BF8_4086),
        f32::from_bits(0x37AB_0C31),
    ],
    [
        f32::from_bits(0x3FB4_0AAE),
        f32::from_bits(0x3BF9_96E8),
        f32::from_bits(0x37AA_4925),
    ],
    [
        f32::from_bits(0x3FB5_04E0),
        f32::from_bits(0x3BFA_FEC3),
        f32::from_bits(0x37B0_0000),
    ],
    [
        f32::from_bits(0x3FB6_008E),
        f32::from_bits(0x3BFC_5BE8),
        f32::from_bits(0x37B0_0000),
    ],
    [
        f32::from_bits(0x3FB6_FD9A),
        f32::from_bits(0x3BFD_B8E8),
        f32::from_bits(0x37AF_9E7A),
    ],
    [
        f32::from_bits(0x3FB7_FC02),
        f32::from_bits(0x3BFF_1686),
        f32::from_bits(0x37AE_DB6E),
    ],
    [
        f32::from_bits(0x3FB8_FBC8),
        f32::from_bits(0x3C00_38D5),
        f32::from_bits(0x37B1_2492),
    ],
    [
        f32::from_bits(0x3FB9_FCEA),
        f32::from_bits(0x3C00_E8E2),
        f32::from_bits(0x37AD_5555),
    ],
    [
        f32::from_bits(0x3FBA_FF6A),
        f32::from_bits(0x3C01_95F4),
        f32::from_bits(0x37B0_0000),
    ],
    [
        f32::from_bits(0x3FBC_0346),
        f32::from_bits(0x3C02_45F4),
        f32::from_bits(0x37AC_F3CF),
    ],
    [
        f32::from_bits(0x3FBD_08A0),
        f32::from_bits(0x3C02_FF74),
        f32::from_bits(0x37BB_0C31),
    ],
    [
        f32::from_bits(0x3FBE_0F5A),
        f32::from_bits(0x3C03_B998),
        f32::from_bits(0x37BA_4925),
    ],
    [
        f32::from_bits(0x3FBF_1788),
        f32::from_bits(0x3C04_7374),
        f32::from_bits(0x37BB_0C31),
    ],
    [
        f32::from_bits(0x3FC0_212A),
        f32::from_bits(0x3C05_2D98),
        f32::from_bits(0x37BA_4925),
    ],
    [
        f32::from_bits(0x3FC1_2C40),
        f32::from_bits(0x3C05_E774),
        f32::from_bits(0x37BB_0C31),
    ],
    [
        f32::from_bits(0x3FC2_38CA),
        f32::from_bits(0x3C06_A198),
        f32::from_bits(0x37BA_4925),
    ],
    [
        f32::from_bits(0x3FC3_46C8),
        f32::from_bits(0x3C07_5B74),
        f32::from_bits(0x37BB_0C31),
    ],
    [
        f32::from_bits(0x3FC4_563A),
        f32::from_bits(0x3C08_1598),
        f32::from_bits(0x37BA_4925),
    ],
    [
        f32::from_bits(0x3FC5_6740),
        f32::from_bits(0x3C08_BEFA),
        f32::from_bits(0x37C7_3CF4),
    ],
    [
        f32::from_bits(0x3FC6_7985),
        f32::from_bits(0x3C09_8431),
        f32::from_bits(0x37C7_9E7A),
    ],
    [
        f32::from_bits(0x3FC7_8D55),
        f32::from_bits(0x3C0A_498C),
        f32::from_bits(0x37C7_3CF4),
    ],
    [
        f32::from_bits(0x3FC8_A2AF),
        f32::from_bits(0x3C0B_0F2B),
        f32::from_bits(0x37C5_B6DB),
    ],
    [
        f32::from_bits(0x3FC9_B994),
        f32::from_bits(0x3C0B_D498),
        f32::from_bits(0x37C5_B6DB),
    ],
    [
        f32::from_bits(0x3FCA_D203),
        f32::from_bits(0x3C0C_998C),
        f32::from_bits(0x37C7_3CF4),
    ],
    [
        f32::from_bits(0x3FCB_EBFD),
        f32::from_bits(0x3C0D_5EB1),
        f32::from_bits(0x37C7_3CF4),
    ],
    [
        f32::from_bits(0x3FCD_0781),
        f32::from_bits(0x3C0E_2498),
        f32::from_bits(0x37C5_B6DB),
    ],
    [
        f32::from_bits(0x3FCE_2480),
        f32::from_bits(0x3C0E_DF00),
        f32::from_bits(0x37CB_6DB7),
    ],
    [
        f32::from_bits(0x3FCF_4309),
        f32::from_bits(0x3C0F_A925),
        f32::from_bits(0x37CA_AAAB),
    ],
    [
        f32::from_bits(0x3FD0_6326),
        f32::from_bits(0x3C10_729E),
        f32::from_bits(0x37C9_E79E),
    ],
    [
        f32::from_bits(0x3FD1_84D5),
        f32::from_bits(0x3C11_3CE8),
        f32::from_bits(0x37C8_6186),
    ],
    [
        f32::from_bits(0x3FD2_A818),
        f32::from_bits(0x3C12_058C),
        f32::from_bits(0x37CA_4925),
    ],
    [
        f32::from_bits(0x3FD3_CCED),
        f32::from_bits(0x3C12_CFD5),
        f32::from_bits(0x37C8_C30C),
    ],
    [
        f32::from_bits(0x3FD4_F356),
        f32::from_bits(0x3C13_9812),
        f32::from_bits(0x37CB_0C31),
    ],
    [
        f32::from_bits(0x3FD6_1B51),
        f32::from_bits(0x3C14_6237),
        f32::from_bits(0x37CA_4925),
    ],
    [
        f32::from_bits(0x3FD7_4520),
        f32::from_bits(0x3C15_1FAB),
        f32::from_bits(0x37D7_9E7A),
    ],
    [
        f32::from_bits(0x3FD8_7037),
        f32::from_bits(0x3C15_F700),
        f32::from_bits(0x37D7_9E7A),
    ],
    [
        f32::from_bits(0x3FD9_9CFD),
        f32::from_bits(0x3C16_CE37),
        f32::from_bits(0x37D8_0000),
    ],
    [
        f32::from_bits(0x3FDA_CB71),
        f32::from_bits(0x3C17_A443),
        f32::from_bits(0x37DA_4925),
    ],
    [
        f32::from_bits(0x3FDB_FB94),
        f32::from_bits(0x3C18_7C62),
        f32::from_bits(0x37D8_6186),
    ],
    [
        f32::from_bits(0x3FDD_2D65),
        f32::from_bits(0x3C19_53B7),
        f32::from_bits(0x37D8_6186),
    ],
    [
        f32::from_bits(0x3FDE_60E5),
        f32::from_bits(0x3C1A_2B00),
        f32::from_bits(0x37D7_9E7A),
    ],
    [
        f32::from_bits(0x3FDF_9613),
        f32::from_bits(0x3C1B_023D),
        f32::from_bits(0x37D7_9E7A),
    ],
    [
        f32::from_bits(0x3FE0_CD00),
        f32::from_bits(0x3C1B_BE98),
        f32::from_bits(0x37E2_AAAB),
    ],
    [
        f32::from_bits(0x3FE2_055F),
        f32::from_bits(0x3C1C_9FC9),
        f32::from_bits(0x37DE_DB6E),
    ],
    [
        f32::from_bits(0x3FE3_3F7E),
        f32::from_bits(0x3C1D_7DE2),
        f32::from_bits(0x37E1_E79E),
    ],
    [
        f32::from_bits(0x3FE4_7B5B),
        f32::from_bits(0x3C1E_5E00),
        f32::from_bits(0x37E0_0000),
    ],
    [
        f32::from_bits(0x3FE5_B8F8),
        f32::from_bits(0x3C1F_3C80),
        f32::from_bits(0x37E2_AAAB),
    ],
    [
        f32::from_bits(0x3FE6_F853),
        f32::from_bits(0x3C20_1D3D),
        f32::from_bits(0x37E0_0000),
    ],
    [
        f32::from_bits(0x3FE8_396E),
        f32::from_bits(0x3C20_FC92),
        f32::from_bits(0x37E0_0000),
    ],
    [
        f32::from_bits(0x3FE9_7C47),
        f32::from_bits(0x3C21_DC18),
        f32::from_bits(0x37E0_0000),
    ],
    [
        f32::from_bits(0x3FEA_C0A0),
        f32::from_bits(0x3C22_BEF4),
        f32::from_bits(0x37E4_9249),
    ],
    [
        f32::from_bits(0x3FEC_0702),
        f32::from_bits(0x3C23_A312),
        f32::from_bits(0x37E2_AAAB),
    ],
    [
        f32::from_bits(0x3FED_4F2B),
        f32::from_bits(0x3C24_8537),
        f32::from_bits(0x37E3_6DB7),
    ],
    [
        f32::from_bits(0x3FEE_9918),
        f32::from_bits(0x3C25_6874),
        f32::from_bits(0x37E1_E79E),
    ],
    [
        f32::from_bits(0x3FEF_E4CC),
        f32::from_bits(0x3C26_4AAB),
        f32::from_bits(0x37E3_0C31),
    ],
    [
        f32::from_bits(0x3FF1_3244),
        f32::from_bits(0x3C27_2DEE),
        f32::from_bits(0x37E2_AAAB),
    ],
    [
        f32::from_bits(0x3FF2_8183),
        f32::from_bits(0x3C28_1080),
        f32::from_bits(0x37E2_AAAB),
    ],
    [
        f32::from_bits(0x3FF3_D286),
        f32::from_bits(0x3C28_F355),
        f32::from_bits(0x37E3_0C31),
    ],
    [
        f32::from_bits(0x3FF5_2580),
        f32::from_bits(0x3C29_DED5),
        f32::from_bits(0x37F4_30C3),
    ],
    [
        f32::from_bits(0x3FF6_7A31),
        f32::from_bits(0x3C2A_D29E),
        f32::from_bits(0x37F0_0000),
    ],
    [
        f32::from_bits(0x3FF7_D0C7),
        f32::from_bits(0x3C2B_C1C9),
        f32::from_bits(0x37F5_B6DB),
    ],
    [
        f32::from_bits(0x3FF9_293F),
        f32::from_bits(0x3C2C_B51E),
        f32::from_bits(0x37F2_AAAB),
    ],
    [
        f32::from_bits(0x3FFA_839C),
        f32::from_bits(0x3C2D_A68C),
        f32::from_bits(0x37F2_AAAB),
    ],
    [
        f32::from_bits(0x3FFB_DFDB),
        f32::from_bits(0x3C2E_9900),
        f32::from_bits(0x37F1_8618),
    ],
    [
        f32::from_bits(0x3FFD_3DFF),
        f32::from_bits(0x3C2F_8900),
        f32::from_bits(0x37F4_9249),
    ],
    [
        f32::from_bits(0x3FFE_9E05),
        f32::from_bits(0x3C30_7C0C),
        f32::from_bits(0x37F3_0C31),
    ],
];

/// Calibrated 128-segment `[c0, c1, c2]` quadratic EUP ROM for `log2(m)` (`m in [1, 2)`) on `TPU v4` (`Pufferfish`) and `TPU v5e` (`Viperfish-lite`).
const V4_V5E_EUP_LOG2_QUAD_128: [[f32; 3]; 128] = [
    [
        f32::from_bits(0xB40A_AAAB),
        f32::from_bits(0x3C38_AD62),
        f32::from_bits(0xB836_DB6E),
    ],
    [
        f32::from_bits(0x3C37_F800),
        f32::from_bits(0x3C37_0000),
        f32::from_bits(0xB7F0_0000),
    ],
    [
        f32::from_bits(0x3CB7_3800),
        f32::from_bits(0x3C36_0000),
        f32::from_bits(0xB848_0000),
    ],
    [
        f32::from_bits(0x3D08_EA00),
        f32::from_bits(0x3C34_7000),
        f32::from_bits(0xB848_0000),
    ],
    [
        f32::from_bits(0x3D35_D800),
        f32::from_bits(0x3C33_0000),
        f32::from_bits(0xB826_0000),
    ],
    [
        f32::from_bits(0x3D62_6E80),
        f32::from_bits(0x3C31_B400),
        f32::from_bits(0xB826_0000),
    ],
    [
        f32::from_bits(0x3D87_5900),
        f32::from_bits(0x3C30_6800),
        f32::from_bits(0xB826_0000),
    ],
    [
        f32::from_bits(0x3D9D_5140),
        f32::from_bits(0x3C2F_1C00),
        f32::from_bits(0xB826_0000),
    ],
    [
        f32::from_bits(0x3DB3_2800),
        f32::from_bits(0x3C2D_8000),
        f32::from_bits(0xB814_0000),
    ],
    [
        f32::from_bits(0x3DC8_C580),
        f32::from_bits(0x3C2C_5800),
        f32::from_bits(0xB814_0000),
    ],
    [
        f32::from_bits(0x3DDE_3E00),
        f32::from_bits(0x3C2B_3000),
        f32::from_bits(0xB814_0000),
    ],
    [
        f32::from_bits(0x3DF3_9180),
        f32::from_bits(0x3C2A_0800),
        f32::from_bits(0xB814_0000),
    ],
    [
        f32::from_bits(0x3E04_6000),
        f32::from_bits(0x3C28_E000),
        f32::from_bits(0xB814_0000),
    ],
    [
        f32::from_bits(0x3E0E_E4C0),
        f32::from_bits(0x3C27_B800),
        f32::from_bits(0xB814_0000),
    ],
    [
        f32::from_bits(0x3E19_5700),
        f32::from_bits(0x3C26_9000),
        f32::from_bits(0xB814_0000),
    ],
    [
        f32::from_bits(0x3E23_B6C0),
        f32::from_bits(0x3C25_6800),
        f32::from_bits(0xB814_0000),
    ],
    [
        f32::from_bits(0x3E2E_0000),
        f32::from_bits(0x3C23_FFDC),
        f32::from_bits(0xB806_1E7A),
    ],
    [
        f32::from_bits(0x3E38_379C),
        f32::from_bits(0x3C22_F35C),
        f32::from_bits(0xB806_1E7A),
    ],
    [
        f32::from_bits(0x3E42_5E70),
        f32::from_bits(0x3C21_E6DC),
        f32::from_bits(0xB806_1E7A),
    ],
    [
        f32::from_bits(0x3E4C_747C),
        f32::from_bits(0x3C20_DA5C),
        f32::from_bits(0xB806_1E7A),
    ],
    [
        f32::from_bits(0x3E56_79C0),
        f32::from_bits(0x3C1F_CDDC),
        f32::from_bits(0xB806_1E7A),
    ],
    [
        f32::from_bits(0x3E60_6E3C),
        f32::from_bits(0x3C1E_C15C),
        f32::from_bits(0xB806_1E7A),
    ],
    [
        f32::from_bits(0x3E6A_51F0),
        f32::from_bits(0x3C1D_B4DC),
        f32::from_bits(0xB806_1E7A),
    ],
    [
        f32::from_bits(0x3E74_24DC),
        f32::from_bits(0x3C1C_A85C),
        f32::from_bits(0xB806_1E7A),
    ],
    [
        f32::from_bits(0x3E7D_E700),
        f32::from_bits(0x3C1B_9BB4),
        f32::from_bits(0xB806_0000),
    ],
    [
        f32::from_bits(0x3E83_CC2E),
        f32::from_bits(0x3C1A_8F2B),
        f32::from_bits(0xB805_E79E),
    ],
    [
        f32::from_bits(0x3E88_9C78),
        f32::from_bits(0x3C19_82B4),
        f32::from_bits(0xB806_0000),
    ],
    [
        f32::from_bits(0x3E8D_645E),
        f32::from_bits(0x3C18_762B),
        f32::from_bits(0xB805_E79E),
    ],
    [
        f32::from_bits(0x3E92_23E0),
        f32::from_bits(0x3C17_69B4),
        f32::from_bits(0xB806_0000),
    ],
    [
        f32::from_bits(0x3E96_DAFE),
        f32::from_bits(0x3C16_5D2B),
        f32::from_bits(0xB805_E79E),
    ],
    [
        f32::from_bits(0x3E9B_89B8),
        f32::from_bits(0x3C15_50B4),
        f32::from_bits(0xB806_0000),
    ],
    [
        f32::from_bits(0x3EA0_300E),
        f32::from_bits(0x3C14_442B),
        f32::from_bits(0xB805_E79E),
    ],
    [
        f32::from_bits(0x3EA4_D800),
        f32::from_bits(0x3C12_FFEB),
        f32::from_bits(0xB7C6_AAAB),
    ],
    [
        f32::from_bits(0x3EA9_6CE5),
        f32::from_bits(0x3C12_38EB),
        f32::from_bits(0xB7C5_E79E),
    ],
    [
        f32::from_bits(0x3EAD_FB94),
        f32::from_bits(0x3C11_724B),
        f32::from_bits(0xB7C6_9249),
    ],
    [
        f32::from_bits(0x3EB2_840D),
        f32::from_bits(0x3C10_ABA6),
        f32::from_bits(0xB7C6_9249),
    ],
    [
        f32::from_bits(0x3EB7_0650),
        f32::from_bits(0x3C0F_E4EB),
        f32::from_bits(0xB7C6_AAAB),
    ],
    [
        f32::from_bits(0x3EBB_825D),
        f32::from_bits(0x3C0F_1DEB),
        f32::from_bits(0xB7C5_E79E),
    ],
    [
        f32::from_bits(0x3EBF_F834),
        f32::from_bits(0x3C0E_574B),
        f32::from_bits(0xB7C6_9249),
    ],
    [
        f32::from_bits(0x3EC4_67D5),
        f32::from_bits(0x3C0D_90A6),
        f32::from_bits(0xB7C6_9249),
    ],
    [
        f32::from_bits(0x3EC8_D140),
        f32::from_bits(0x3C0C_C9EB),
        f32::from_bits(0xB7C6_AAAB),
    ],
    [
        f32::from_bits(0x3ECD_3475),
        f32::from_bits(0x3C0C_02EB),
        f32::from_bits(0xB7C5_E79E),
    ],
    [
        f32::from_bits(0x3ED1_9174),
        f32::from_bits(0x3C0B_3C4B),
        f32::from_bits(0xB7C6_9249),
    ],
    [
        f32::from_bits(0x3ED5_E83D),
        f32::from_bits(0x3C0A_75A6),
        f32::from_bits(0xB7C6_9249),
    ],
    [
        f32::from_bits(0x3EDA_38D0),
        f32::from_bits(0x3C09_AEEB),
        f32::from_bits(0xB7C6_AAAB),
    ],
    [
        f32::from_bits(0x3EDE_832D),
        f32::from_bits(0x3C08_E7EB),
        f32::from_bits(0xB7C5_E79E),
    ],
    [
        f32::from_bits(0x3EE2_C754),
        f32::from_bits(0x3C08_214B),
        f32::from_bits(0xB7C6_9249),
    ],
    [
        f32::from_bits(0x3EE7_0545),
        f32::from_bits(0x3C07_5AA6),
        f32::from_bits(0xB7C6_9249),
    ],
    [
        f32::from_bits(0x3EEB_3D00),
        f32::from_bits(0x3C06_93EB),
        f32::from_bits(0xB7C6_AAAB),
    ],
    [
        f32::from_bits(0x3EEF_6E85),
        f32::from_bits(0x3C05_CCEB),
        f32::from_bits(0xB7C5_E79E),
    ],
    [
        f32::from_bits(0x3EF3_99D4),
        f32::from_bits(0x3C05_064B),
        f32::from_bits(0xB7C6_9249),
    ],
    [
        f32::from_bits(0x3EF7_BEED),
        f32::from_bits(0x3C04_3FA6),
        f32::from_bits(0xB7C6_9249),
    ],
    [
        f32::from_bits(0x3EFB_DDD0),
        f32::from_bits(0x3C03_78EB),
        f32::from_bits(0xB7C6_AAAB),
    ],
    [
        f32::from_bits(0x3EFF_F67D),
        f32::from_bits(0x3C02_B13B),
        f32::from_bits(0xB7C4_79E8),
    ],
    [
        f32::from_bits(0x3F02_047A),
        f32::from_bits(0x3C01_EB46),
        f32::from_bits(0xB7C6_AAAB),
    ],
    [
        f32::from_bits(0x3F04_0A9A),
        f32::from_bits(0x3C01_24EB),
        f32::from_bits(0xB7C7_0C31),
    ],
    [
        f32::from_bits(0x3F06_0DA0),
        f32::from_bits(0x3C00_5DD8),
        f32::from_bits(0xB7C6_AAAB),
    ],
    [
        f32::from_bits(0x3F08_0D8A),
        f32::from_bits(0x3BFF_2E8C),
        f32::from_bits(0xB7C6_AAAB),
    ],
    [
        f32::from_bits(0x3F0A_0A5A),
        f32::from_bits(0x3BFD_9F37),
        f32::from_bits(0xB7C5_2492),
    ],
    [
        f32::from_bits(0x3F0C_040E),
        f32::from_bits(0x3BFC_1349),
        f32::from_bits(0xB7C6_79E8),
    ],
    [
        f32::from_bits(0x3F0D_FAA8),
        f32::from_bits(0x3BFA_8500),
        f32::from_bits(0xB7C5_B6DB),
    ],
    [
        f32::from_bits(0x3F0F_EE26),
        f32::from_bits(0x3BF8_F737),
        f32::from_bits(0xB7C5_2492),
    ],
    [
        f32::from_bits(0x3F11_DE8A),
        f32::from_bits(0x3BF7_6A8C),
        f32::from_bits(0xB7C6_AAAB),
    ],
    [
        f32::from_bits(0x3F13_CBD2),
        f32::from_bits(0x3BF5_DDD5),
        f32::from_bits(0xB7C7_0C31),
    ],
    [
        f32::from_bits(0x3F15_C600),
        f32::from_bits(0x3BF4_FF8C),
        f32::from_bits(0xB78A_DB6E),
    ],
    [
        f32::from_bits(0x3F17_AEE9),
        f32::from_bits(0x3BF3_EA00),
        f32::from_bits(0xB78B_6DB7),
    ],
    [
        f32::from_bits(0x3F19_95A7),
        f32::from_bits(0x3BF2_D1F4),
        f32::from_bits(0xB789_8618),
    ],
    [
        f32::from_bits(0x3F1B_7A37),
        f32::from_bits(0x3BF1_BDD5),
        f32::from_bits(0xB78B_9E7A),
    ],
    [
        f32::from_bits(0x3F1D_5C9C),
        f32::from_bits(0x3BF0_A6B7),
        f32::from_bits(0xB78B_0C31),
    ],
    [
        f32::from_bits(0x3F1F_3CD3),
        f32::from_bits(0x3BEF_903D),
        f32::from_bits(0xB78A_4925),
    ],
    [
        f32::from_bits(0x3F21_1ADF),
        f32::from_bits(0x3BEE_78E2),
        f32::from_bits(0xB789_5555),
    ],
    [
        f32::from_bits(0x3F22_F6BD),
        f32::from_bits(0x3BED_6437),
        f32::from_bits(0xB78A_DB6E),
    ],
    [
        f32::from_bits(0x3F24_D070),
        f32::from_bits(0x3BEC_4D00),
        f32::from_bits(0xB78A_4925),
    ],
    [
        f32::from_bits(0x3F26_A7F5),
        f32::from_bits(0x3BEB_3774),
        f32::from_bits(0xB78A_DB6E),
    ],
    [
        f32::from_bits(0x3F28_7D4F),
        f32::from_bits(0x3BEA_2018),
        f32::from_bits(0xB789_E79E),
    ],
    [
        f32::from_bits(0x3F2A_507B),
        f32::from_bits(0x3BE9_0BEE),
        f32::from_bits(0xB78B_9E7A),
    ],
    [
        f32::from_bits(0x3F2C_217C),
        f32::from_bits(0x3BE7_F49E),
        f32::from_bits(0xB78B_0C31),
    ],
    [
        f32::from_bits(0x3F2D_F04F),
        f32::from_bits(0x3BE6_DE62),
        f32::from_bits(0xB78A_AAAB),
    ],
    [
        f32::from_bits(0x3F2F_BCF7),
        f32::from_bits(0x3BE5_C792),
        f32::from_bits(0xB78A_4925),
    ],
    [
        f32::from_bits(0x3F31_8771),
        f32::from_bits(0x3BE4_B2E8),
        f32::from_bits(0xB78B_CF3D),
    ],
    [
        f32::from_bits(0x3F33_4FC0),
        f32::from_bits(0x3BE3_9B8C),
        f32::from_bits(0xB78A_DB6E),
    ],
    [
        f32::from_bits(0x3F35_15E1),
        f32::from_bits(0x3BE2_8600),
        f32::from_bits(0xB78B_6DB7),
    ],
    [
        f32::from_bits(0x3F36_D9D7),
        f32::from_bits(0x3BE1_6DF4),
        f32::from_bits(0xB789_8618),
    ],
    [
        f32::from_bits(0x3F38_9B9F),
        f32::from_bits(0x3BE0_59D5),
        f32::from_bits(0xB78B_9E7A),
    ],
    [
        f32::from_bits(0x3F3A_5B3C),
        f32::from_bits(0x3BDF_42B7),
        f32::from_bits(0xB78B_0C31),
    ],
    [
        f32::from_bits(0x3F3C_18AB),
        f32::from_bits(0x3BDE_2C3D),
        f32::from_bits(0xB78A_4925),
    ],
    [
        f32::from_bits(0x3F3D_D3EF),
        f32::from_bits(0x3BDD_14E2),
        f32::from_bits(0xB789_5555),
    ],
    [
        f32::from_bits(0x3F3F_8D05),
        f32::from_bits(0x3BDC_0037),
        f32::from_bits(0xB78A_DB6E),
    ],
    [
        f32::from_bits(0x3F41_43F0),
        f32::from_bits(0x3BDA_E900),
        f32::from_bits(0xB78A_4925),
    ],
    [
        f32::from_bits(0x3F42_F8AD),
        f32::from_bits(0x3BD9_D374),
        f32::from_bits(0xB78A_DB6E),
    ],
    [
        f32::from_bits(0x3F44_AB3F),
        f32::from_bits(0x3BD8_BC18),
        f32::from_bits(0xB789_E79E),
    ],
    [
        f32::from_bits(0x3F46_5BA3),
        f32::from_bits(0x3BD7_A7EE),
        f32::from_bits(0xB78B_9E7A),
    ],
    [
        f32::from_bits(0x3F48_09DC),
        f32::from_bits(0x3BD6_909E),
        f32::from_bits(0xB78B_0C31),
    ],
    [
        f32::from_bits(0x3F49_B5E7),
        f32::from_bits(0x3BD5_7A62),
        f32::from_bits(0xB78A_AAAB),
    ],
    [
        f32::from_bits(0x3F4B_5FC7),
        f32::from_bits(0x3BD4_6392),
        f32::from_bits(0xB78A_4925),
    ],
    [
        f32::from_bits(0x3F4D_0779),
        f32::from_bits(0x3BD3_4EE8),
        f32::from_bits(0xB78B_CF3D),
    ],
    [
        f32::from_bits(0x3F4E_AF00),
        f32::from_bits(0x3BD2_FEC3),
        f32::from_bits(0xB763_0C31),
    ],
    [
        f32::from_bits(0x3F50_541A),
        f32::from_bits(0x3BD2_1A31),
        f32::from_bits(0xB764_9249),
    ],
    [
        f32::from_bits(0x3F51_F76A),
        f32::from_bits(0x3BD1_33E8),
        f32::from_bits(0xB763_0C31),
    ],
    [
        f32::from_bits(0x3F53_98EE),
        f32::from_bits(0x3BD0_4F98),
        f32::from_bits(0xB765_B6DB),
    ],
    [
        f32::from_bits(0x3F55_38A8),
        f32::from_bits(0x3BCF_6974),
        f32::from_bits(0xB764_F3CF),
    ],
    [
        f32::from_bits(0x3F56_D696),
        f32::from_bits(0x3BCE_8455),
        f32::from_bits(0xB765_5555),
    ],
    [
        f32::from_bits(0x3F58_72BA),
        f32::from_bits(0x3BCD_9E0C),
        f32::from_bits(0xB763_CF3D),
    ],
    [
        f32::from_bits(0x3F5A_0D12),
        f32::from_bits(0x3BCC_B90C),
        f32::from_bits(0xB764_9249),
    ],
    [
        f32::from_bits(0x3F5B_A5A0),
        f32::from_bits(0x3BCB_D2C3),
        f32::from_bits(0xB763_0C31),
    ],
    [
        f32::from_bits(0x3F5D_3C62),
        f32::from_bits(0x3BCA_EE31),
        f32::from_bits(0xB764_9249),
    ],
    [
        f32::from_bits(0x3F5E_D15A),
        f32::from_bits(0x3BCA_07E8),
        f32::from_bits(0xB763_0C31),
    ],
    [
        f32::from_bits(0x3F60_6486),
        f32::from_bits(0x3BC9_2398),
        f32::from_bits(0xB765_B6DB),
    ],
    [
        f32::from_bits(0x3F61_F5E8),
        f32::from_bits(0x3BC8_3D74),
        f32::from_bits(0xB764_F3CF),
    ],
    [
        f32::from_bits(0x3F63_857E),
        f32::from_bits(0x3BC7_5855),
        f32::from_bits(0xB765_5555),
    ],
    [
        f32::from_bits(0x3F65_134A),
        f32::from_bits(0x3BC6_720C),
        f32::from_bits(0xB763_CF3D),
    ],
    [
        f32::from_bits(0x3F66_9F4A),
        f32::from_bits(0x3BC5_8D0C),
        f32::from_bits(0xB764_9249),
    ],
    [
        f32::from_bits(0x3F68_2A00),
        f32::from_bits(0x3BC4_FFAB),
        f32::from_bits(0xB74E_79E8),
    ],
    [
        f32::from_bits(0x3F69_B331),
        f32::from_bits(0x3BC4_300C),
        f32::from_bits(0xB74C_F3CF),
    ],
    [
        f32::from_bits(0x3F6B_3AC4),
        f32::from_bits(0x3BC3_611E),
        f32::from_bits(0xB74D_5555),
    ],
    [
        f32::from_bits(0x3F6C_C0B9),
        f32::from_bits(0x3BC2_92BD),
        f32::from_bits(0xB74E_DB6E),
    ],
    [
        f32::from_bits(0x3F6E_4510),
        f32::from_bits(0x3BC1_C3AB),
        f32::from_bits(0xB74E_79E8),
    ],
    [
        f32::from_bits(0x3F6F_C7C9),
        f32::from_bits(0x3BC0_F40C),
        f32::from_bits(0xB74C_F3CF),
    ],
    [
        f32::from_bits(0x3F71_48E4),
        f32::from_bits(0x3BC0_251E),
        f32::from_bits(0xB74D_5555),
    ],
    [
        f32::from_bits(0x3F72_C861),
        f32::from_bits(0x3BBF_56BD),
        f32::from_bits(0xB74E_DB6E),
    ],
    [
        f32::from_bits(0x3F74_4640),
        f32::from_bits(0x3BBE_7EEE),
        f32::from_bits(0xB731_E79E),
    ],
    [
        f32::from_bits(0x3F75_C28C),
        f32::from_bits(0x3BBD_CAEE),
        f32::from_bits(0xB731_E79E),
    ],
    [
        f32::from_bits(0x3F77_3D70),
        f32::from_bits(0x3BBD_16EE),
        f32::from_bits(0xB731_E79E),
    ],
    [
        f32::from_bits(0x3F78_B6EC),
        f32::from_bits(0x3BBC_62EE),
        f32::from_bits(0xB731_E79E),
    ],
    [
        f32::from_bits(0x3F7A_2F20),
        f32::from_bits(0x3BBB_7EE2),
        f32::from_bits(0xB721_E79E),
    ],
    [
        f32::from_bits(0x3F7B_A57C),
        f32::from_bits(0x3BBA_DAE2),
        f32::from_bits(0xB721_E79E),
    ],
    [
        f32::from_bits(0x3F7D_1A80),
        f32::from_bits(0x3BBA_0000),
        f32::from_bits(0xB700_0000),
    ],
    [
        f32::from_bits(0x3F7E_8DF2),
        f32::from_bits(0x3BB9_69C9),
        f32::from_bits(0xB74A_4925),
    ],
];

/// Calibrated 256-segment `[c0, c1, c2]` quadratic EUP ROM for `tanh(|x|)` (`|x| in [0, 8)`) on `TPU v4` (`Pufferfish`) and `TPU v5e` (`Viperfish-lite`).
const V4_V5E_EUP_TANH_QUAD_256: [[f32; 3]; 256] = [
    [
        f32::from_bits(0xB418_0000),
        f32::from_bits(0x3D00_048D),
        f32::from_bits(0xB761_8618),
    ],
    [
        f32::from_bits(0x3CFF_EC00),
        f32::from_bits(0x3CFF_C000),
        f32::from_bits(0xB828_0000),
    ],
    [
        f32::from_bits(0x3D7F_AA00),
        f32::from_bits(0x3CFF_2000),
        f32::from_bits(0xB8B6_0000),
    ],
    [
        f32::from_bits(0x3DBF_6F80),
        f32::from_bits(0x3CFD_B400),
        f32::from_bits(0xB8B6_0000),
    ],
    [
        f32::from_bits(0x3DFE_AA00),
        f32::from_bits(0x3CFC_4000),
        f32::from_bits(0xB91C_0000),
    ],
    [
        f32::from_bits(0x3E1E_B600),
        f32::from_bits(0x3CF9_D000),
        f32::from_bits(0xB91C_0000),
    ],
    [
        f32::from_bits(0x3E3D_C700),
        f32::from_bits(0x3CF7_5FFE),
        f32::from_bits(0xB952_8000),
    ],
    [
        f32::from_bits(0x3E5C_7E60),
        f32::from_bits(0x3CF4_15FE),
        f32::from_bits(0xB952_8000),
    ],
    [
        f32::from_bits(0x3E7A_CA00),
        f32::from_bits(0x3CF1_2008),
        f32::from_bits(0xB98C_3492),
    ],
    [
        f32::from_bits(0x3E8C_53F4),
        f32::from_bits(0x3CEC_BE8E),
        f32::from_bits(0xB98C_3555),
    ],
    [
        f32::from_bits(0x3E9A_FCD0),
        f32::from_bits(0x3CE8_5D0E),
        f32::from_bits(0xB98C_3555),
    ],
    [
        f32::from_bits(0x3EA9_5F94),
        f32::from_bits(0x3CE3_FB8E),
        f32::from_bits(0xB98C_3555),
    ],
    [
        f32::from_bits(0x3EB7_7900),
        f32::from_bits(0x3CDF_7FE8),
        f32::from_bits(0xB9AF_0186),
    ],
    [
        f32::from_bits(0x3EC5_453E),
        f32::from_bits(0x3CDA_07B2),
        f32::from_bits(0xB9AF_079E),
    ],
    [
        f32::from_bits(0x3ED2_B9F8),
        f32::from_bits(0x3CD4_8F68),
        f32::from_bits(0xB9AF_0186),
    ],
    [
        f32::from_bits(0x3EDF_D72E),
        f32::from_bits(0x3CCF_1732),
        f32::from_bits(0xB9AF_079E),
    ],
    [
        f32::from_bits(0x3EEC_9A00),
        f32::from_bits(0x3CC9_7FE5),
        f32::from_bits(0xB9C0_E925),
    ],
    [
        f32::from_bits(0x3EF9_01C5),
        f32::from_bits(0x3CC3_7891),
        f32::from_bits(0xB9C0_EAAB),
    ],
    [
        f32::from_bits(0x3F02_848A),
        f32::from_bits(0x3CBD_70EB),
        f32::from_bits(0xB9C0_D555),
    ],
    [
        f32::from_bits(0x3F08_57F6),
        f32::from_bits(0x3CB7_69BD),
        f32::from_bits(0xB9C0_DB6E),
    ],
    [
        f32::from_bits(0x3F0D_FA00),
        f32::from_bits(0x3CB1_3FF7),
        f32::from_bits(0xB9C4_8000),
    ],
    [
        f32::from_bits(0x3F13_6B70),
        f32::from_bits(0x3CAB_1BF7),
        f32::from_bits(0xB9C4_8000),
    ],
    [
        f32::from_bits(0x3F18_ABC0),
        f32::from_bits(0x3CA4_F7F7),
        f32::from_bits(0xB9C4_8000),
    ],
    [
        f32::from_bits(0x3F1D_BAF0),
        f32::from_bits(0x3C9E_D3F7),
        f32::from_bits(0xB9C4_8000),
    ],
    [
        f32::from_bits(0x3F22_9900),
        f32::from_bits(0x3C98_9FBA),
        f32::from_bits(0xB9BC_BCF4),
    ],
    [
        f32::from_bits(0x3F27_4666),
        f32::from_bits(0x3C92_B943),
        f32::from_bits(0xB9BC_C30C),
    ],
    [
        f32::from_bits(0x3F2B_C498),
        f32::from_bits(0x3C8C_D2BA),
        f32::from_bits(0xB9BC_BCF4),
    ],
    [
        f32::from_bits(0x3F30_1396),
        f32::from_bits(0x3C86_EC43),
        f32::from_bits(0xB9BC_C30C),
    ],
    [
        f32::from_bits(0x3F34_3300),
        f32::from_bits(0x3C80_FFC0),
        f32::from_bits(0xB9AD_5B6E),
    ],
    [
        f32::from_bits(0x3F38_2552),
        f32::from_bits(0x3C77_289B),
        f32::from_bits(0xB9AD_5249),
    ],
    [
        f32::from_bits(0x3F3B_EC4A),
        f32::from_bits(0x3C6C_5246),
        f32::from_bits(0xB9AD_6AAB),
    ],
    [
        f32::from_bits(0x3F3F_87E6),
        f32::from_bits(0x3C61_7BEB),
        f32::from_bits(0xB9AD_70C3),
    ],
    [
        f32::from_bits(0x3F42_F800),
        f32::from_bits(0x3C56_7F8F),
        f32::from_bits(0xB999_6AAB),
    ],
    [
        f32::from_bits(0x3F46_3ED1),
        f32::from_bits(0x3C4C_E846),
        f32::from_bits(0xB999_6AAB),
    ],
    [
        f32::from_bits(0x3F49_5F45),
        f32::from_bits(0x3C43_50D8),
        f32::from_bits(0xB999_6AAB),
    ],
    [
        f32::from_bits(0x3F4C_595B),
        f32::from_bits(0x3C39_B98F),
        f32::from_bits(0xB999_6AAB),
    ],
    [
        f32::from_bits(0x3F4F_2E00),
        f32::from_bits(0x3C30_3FD8),
        f32::from_bits(0xB984_6AAB),
    ],
    [
        f32::from_bits(0x3F51_DE72),
        f32::from_bits(0x3C27_F946),
        f32::from_bits(0xB984_6AAB),
    ],
    [
        f32::from_bits(0x3F54_6DCA),
        f32::from_bits(0x3C1F_B19B),
        f32::from_bits(0xB984_5249),
    ],
    [
        f32::from_bits(0x3F56_DC06),
        f32::from_bits(0x3C17_6BA5),
        f32::from_bits(0xB984_679E),
    ],
    [
        f32::from_bits(0x3F59_2C00),
        f32::from_bits(0x3C0E_FF52),
        f32::from_bits(0xB95E_D555),
    ],
    [
        f32::from_bits(0x3F5B_5A0F),
        f32::from_bits(0x3C08_07FA),
        f32::from_bits(0xB95F_0000),
    ],
    [
        f32::from_bits(0x3F5D_6C3F),
        f32::from_bits(0x3C01_0F06),
        f32::from_bits(0xB95E_CF3D),
    ],
    [
        f32::from_bits(0x3F5F_628D),
        f32::from_bits(0x3BF4_2F31),
        f32::from_bits(0xB95F_0000),
    ],
    [
        f32::from_bits(0x3F61_3C00),
        f32::from_bits(0x3BE6_7F62),
        f32::from_bits(0xB939_0000),
    ],
    [
        f32::from_bits(0x3F62_FD6E),
        f32::from_bits(0x3BDA_EDF4),
        f32::from_bits(0xB939_0000),
    ],
    [
        f32::from_bits(0x3F64_A7BA),
        f32::from_bits(0x3BCF_5C74),
        f32::from_bits(0xB939_0618),
    ],
    [
        f32::from_bits(0x3F66_3AE2),
        f32::from_bits(0x3BC3_CB43),
        f32::from_bits(0xB939_1249),
    ],
    [
        f32::from_bits(0x3F67_B600),
        f32::from_bits(0x3BB8_7E37),
        f32::from_bits(0xB917_5B6E),
    ],
    [
        f32::from_bits(0x3F69_1D87),
        f32::from_bits(0x3BAF_0655),
        f32::from_bits(0xB917_79E8),
    ],
    [
        f32::from_bits(0x3F6A_721C),
        f32::from_bits(0x3BA5_8D8C),
        f32::from_bits(0xB917_8C31),
    ],
    [
        f32::from_bits(0x3F6B_B3BF),
        f32::from_bits(0x3B9C_1300),
        f32::from_bits(0xB917_4925),
    ],
    [
        f32::from_bits(0x3F6C_E400),
        f32::from_bits(0x3B92_7EF4),
        f32::from_bits(0xB8F4_9249),
    ],
    [
        f32::from_bits(0x3F6E_0159),
        f32::from_bits(0x3B8A_D980),
        f32::from_bits(0xB8F5_1862),
    ],
    [
        f32::from_bits(0x3F6F_0F64),
        f32::from_bits(0x3B83_3249),
        f32::from_bits(0xB8F4_F3CF),
    ],
    [
        f32::from_bits(0x3F70_0E21),
        f32::from_bits(0x3B77_1455),
        f32::from_bits(0xB8F4_B6DB),
    ],
    [
        f32::from_bits(0x3F70_FE00),
        f32::from_bits(0x3B67_FC00),
        f32::from_bits(0xB8C4_0000),
    ],
    [
        f32::from_bits(0x3F71_DFDB),
        f32::from_bits(0x3B5B_B5AB),
        f32::from_bits(0xB8C4_5555),
    ],
    [
        f32::from_bits(0x3F72_B56E),
        f32::from_bits(0x3B4F_6C00),
        f32::from_bits(0xB8C4_6186),
    ],
    [
        f32::from_bits(0x3F73_7EB7),
        f32::from_bits(0x3B43_25AB),
        f32::from_bits(0xB8C4_B6DB),
    ],
    [
        f32::from_bits(0x3F74_3C00),
        f32::from_bits(0x3B36_FD86),
        f32::from_bits(0xB89C_6186),
    ],
    [
        f32::from_bits(0x3F74_EE1A),
        f32::from_bits(0x3B2D_3462),
        f32::from_bits(0xB89C_9249),
    ],
    [
        f32::from_bits(0x3F75_966A),
        f32::from_bits(0x3B23_67CF),
        f32::from_bits(0xB89C_6186),
    ],
    [
        f32::from_bits(0x3F76_34EE),
        f32::from_bits(0x3B19_9F31),
        f32::from_bits(0xB89C_B6DB),
    ],
    [
        f32::from_bits(0x3F76_CC00),
        f32::from_bits(0x3B0D_FF86),
        f32::from_bits(0xB85D_E79E),
    ],
    [
        f32::from_bits(0x3F77_5688),
        f32::from_bits(0x3B07_11CF),
        f32::from_bits(0xB85D_E79E),
    ],
    [
        f32::from_bits(0x3F77_DA22),
        f32::from_bits(0x3B00_2418),
        f32::from_bits(0xB85E_4925),
    ],
    [
        f32::from_bits(0x3F78_56CE),
        f32::from_bits(0x3AF2_6631),
        f32::from_bits(0xB85D_6DB7),
    ],
    [
        f32::from_bits(0x3F78_CC8B),
        f32::from_bits(0x3AE4_8649),
        f32::from_bits(0xB85D_2492),
    ],
    [
        f32::from_bits(0x3F79_3B59),
        f32::from_bits(0x3AD6_A925),
        f32::from_bits(0xB85D_5555),
    ],
    [
        f32::from_bits(0x3F79_A338),
        f32::from_bits(0x3AC8_D6AB),
        f32::from_bits(0xB85E_AAAB),
    ],
    [
        f32::from_bits(0x3F7A_0429),
        f32::from_bits(0x3ABA_F492),
        f32::from_bits(0xB85E_1862),
    ],
    [
        f32::from_bits(0x3F7A_6000),
        f32::from_bits(0x3AAE_FEDB),
        f32::from_bits(0xB809_E79E),
    ],
    [
        f32::from_bits(0x3F7A_B558),
        f32::from_bits(0x3AA6_6462),
        f32::from_bits(0xB80A_1862),
    ],
    [
        f32::from_bits(0x3F7B_0662),
        f32::from_bits(0x3A9D_C155),
        f32::from_bits(0xB809_5555),
    ],
    [
        f32::from_bits(0x3F7B_531D),
        f32::from_bits(0x3A95_28F4),
        f32::from_bits(0xB80A_1862),
    ],
    [
        f32::from_bits(0x3F7B_9B8A),
        f32::from_bits(0x3A8C_8431),
        f32::from_bits(0xB809_2492),
    ],
    [
        f32::from_bits(0x3F7B_DFA7),
        f32::from_bits(0x3A83_EEAB),
        f32::from_bits(0xB80A_1862),
    ],
    [
        f32::from_bits(0x3F7C_1F76),
        f32::from_bits(0x3A76_9DB7),
        f32::from_bits(0xB809_E79E),
    ],
    [
        f32::from_bits(0x3F7C_5AF6),
        f32::from_bits(0x3A65_639E),
        f32::from_bits(0xB809_CF3D),
    ],
    [
        f32::from_bits(0x3F7C_9200),
        f32::from_bits(0x3A55_FC00),
        f32::from_bits(0xB7A8_F3CF),
    ],
    [
        f32::from_bits(0x3F7C_C62D),
        f32::from_bits(0x3A4B_6492),
        f32::from_bits(0xB7A9_2492),
    ],
    [
        f32::from_bits(0x3F7C_F7B4),
        f32::from_bits(0x3A40_CD25),
        f32::from_bits(0xB7A9_5555),
    ],
    [
        f32::from_bits(0x3F7D_2695),
        f32::from_bits(0x3A36_35B7),
        f32::from_bits(0xB7A9_8618),
    ],
    [
        f32::from_bits(0x3F7D_52D0),
        f32::from_bits(0x3A2B_9C00),
        f32::from_bits(0xB7A8_F3CF),
    ],
    [
        f32::from_bits(0x3F7D_7C65),
        f32::from_bits(0x3A21_0492),
        f32::from_bits(0xB7A9_2492),
    ],
    [
        f32::from_bits(0x3F7D_A354),
        f32::from_bits(0x3A16_6D25),
        f32::from_bits(0xB7A9_5555),
    ],
    [
        f32::from_bits(0x3F7D_C79D),
        f32::from_bits(0x3A0B_D5B7),
        f32::from_bits(0xB7A9_8618),
    ],
    [
        f32::from_bits(0x3F7D_EC00),
        f32::from_bits(0x3A01_FD55),
        f32::from_bits(0xB74E_79E8),
    ],
    [
        f32::from_bits(0x3F7E_0BB1),
        f32::from_bits(0x39F7_00C3),
        f32::from_bits(0xB74C_F3CF),
    ],
    [
        f32::from_bits(0x3F7E_29C4),
        f32::from_bits(0x39EA_1D55),
        f32::from_bits(0xB74E_1862),
    ],
    [
        f32::from_bits(0x3F7E_4639),
        f32::from_bits(0x39DD_3618),
        f32::from_bits(0xB750_0000),
    ],
    [
        f32::from_bits(0x3F7E_6111),
        f32::from_bits(0x39D0_39E8),
        f32::from_bits(0xB74D_B6DB),
    ],
    [
        f32::from_bits(0x3F7E_7A4A),
        f32::from_bits(0x39C3_5F3D),
        f32::from_bits(0xB750_0000),
    ],
    [
        f32::from_bits(0x3F7E_91E6),
        f32::from_bits(0x39B6_5D55),
        f32::from_bits(0xB74E_1862),
    ],
    [
        f32::from_bits(0x3F7E_A7E4),
        f32::from_bits(0x39A9_68C3),
        f32::from_bits(0xB74D_5555),
    ],
    [
        f32::from_bits(0x3F7E_BA00),
        f32::from_bits(0x39A0_0000),
        f32::from_bits(0xB700_0000),
    ],
    [
        f32::from_bits(0x3F7E_CD80),
        f32::from_bits(0x3998_16DB),
        f32::from_bits(0xB700_0000),
    ],
    [
        f32::from_bits(0x3F7E_E003),
        f32::from_bits(0x3990_22AB),
        f32::from_bits(0xB6FF_3CF4),
    ],
    [
        f32::from_bits(0x3F7E_F188),
        f32::from_bits(0x3988_2186),
        f32::from_bits(0xB6F9_E79E),
    ],
    [
        f32::from_bits(0x3F7F_020F),
        f32::from_bits(0x3980_2618),
        f32::from_bits(0xB6F6_DB6E),
    ],
    [
        f32::from_bits(0x3F7F_1197),
        f32::from_bits(0x3970_96DB),
        f32::from_bits(0xB6FE_79E8),
    ],
    [
        f32::from_bits(0x3F7F_2021),
        f32::from_bits(0x3960_C30C),
        f32::from_bits(0xB700_0000),
    ],
    [
        f32::from_bits(0x3F7F_2DAD),
        f32::from_bits(0x3950_CE7A),
        f32::from_bits(0xB6FC_30C3),
    ],
    [
        f32::from_bits(0x3F7F_3C00),
        f32::from_bits(0x393F_F000),
        f32::from_bits(0xB697_9E7A),
    ],
    [
        f32::from_bits(0x3F7F_47B3),
        f32::from_bits(0x3936_7618),
        f32::from_bits(0xB69A_AAAB),
    ],
    [
        f32::from_bits(0x3F7F_52CD),
        f32::from_bits(0x392C_B925),
        f32::from_bits(0xB694_9249),
    ],
    [
        f32::from_bits(0x3F7F_5D4D),
        f32::from_bits(0x3923_4492),
        f32::from_bits(0xB699_E79E),
    ],
    [
        f32::from_bits(0x3F7F_6735),
        f32::from_bits(0x3919_9862),
        f32::from_bits(0xB698_6186),
    ],
    [
        f32::from_bits(0x3F7F_7082),
        f32::from_bits(0x3910_23CF),
        f32::from_bits(0xB69A_AAAB),
    ],
    [
        f32::from_bits(0x3F7F_7937),
        f32::from_bits(0x3906_630C),
        f32::from_bits(0xB696_DB6E),
    ],
    [
        f32::from_bits(0x3F7F_8152),
        f32::from_bits(0x38F9_B555),
        f32::from_bits(0xB697_9E7A),
    ],
    [
        f32::from_bits(0x3F7F_8800),
        f32::from_bits(0x38EF_FCF4),
        f32::from_bits(0xB640_0000),
    ],
    [
        f32::from_bits(0x3F7F_8F50),
        f32::from_bits(0x38E4_2AAB),
        f32::from_bits(0xB63C_F3CF),
    ],
    [
        f32::from_bits(0x3F7F_9642),
        f32::from_bits(0x38D8_5862),
        f32::from_bits(0xB640_0000),
    ],
    [
        f32::from_bits(0x3F7F_9CD5),
        f32::from_bits(0x38CC_230C),
        f32::from_bits(0xB635_5555),
    ],
    [
        f32::from_bits(0x3F7F_A309),
        f32::from_bits(0x38C0_9CF4),
        f32::from_bits(0xB641_8618),
    ],
    [
        f32::from_bits(0x3F7F_A8DE),
        f32::from_bits(0x38B4_B3CF),
        f32::from_bits(0xB640_0000),
    ],
    [
        f32::from_bits(0x3F7F_AE54),
        f32::from_bits(0x38A8_B555),
        f32::from_bits(0xB63B_6DB7),
    ],
    [
        f32::from_bits(0x3F7F_B36B),
        f32::from_bits(0x389C_C79E),
        f32::from_bits(0xB635_5555),
    ],
    [
        f32::from_bits(0x3F7F_B800),
        f32::from_bits(0x388F_879E),
        f32::from_bits(0xB5C6_1862),
    ],
    [
        f32::from_bits(0x3F7F_BC63),
        f32::from_bits(0x3888_BCF4),
        f32::from_bits(0xB5DB_6DB7),
    ],
    [
        f32::from_bits(0x3F7F_C08D),
        f32::from_bits(0x3881_C492),
        f32::from_bits(0xB5EA_AAAB),
    ],
    [
        f32::from_bits(0x3F7F_C47E),
        f32::from_bits(0x3874_9555),
        f32::from_bits(0xB5D2_4925),
    ],
    [
        f32::from_bits(0x3F7F_C836),
        f32::from_bits(0x3866_A492),
        f32::from_bits(0xB5E1_8618),
    ],
    [
        f32::from_bits(0x3F7F_CBB4),
        f32::from_bits(0x3859_0000),
        f32::from_bits(0xB600_0000),
    ],
    [
        f32::from_bits(0x3F7F_CEF9),
        f32::from_bits(0x3849_A186),
        f32::from_bits(0xB5D2_4925),
    ],
    [
        f32::from_bits(0x3F7F_D205),
        f32::from_bits(0x383B_DE7A),
        f32::from_bits(0xB5EA_AAAB),
    ],
    [
        f32::from_bits(0x3F7F_D400),
        f32::from_bits(0x380F_5555),
        f32::from_bits(0xB4C3_0C31),
    ],
    [
        f32::from_bits(0x3F7F_D637),
        f32::from_bits(0x380B_5E7A),
        f32::from_bits(0xB50C_30C3),
    ],
    [
        f32::from_bits(0x3F7F_D85C),
        f32::from_bits(0x3806_DB6E),
        f32::from_bits(0xB4F3_CF3D),
    ],
    [
        f32::from_bits(0x3F7F_DA6F),
        f32::from_bits(0x3802_E492),
        f32::from_bits(0xB524_9249),
    ],
    [
        f32::from_bits(0x3F7F_DC71),
        f32::from_bits(0x37FB_9E7A),
        f32::from_bits(0xB4F3_CF3D),
    ],
    [
        f32::from_bits(0x3F7F_DE60),
        f32::from_bits(0x37F3_1862),
        f32::from_bits(0xB506_1862),
    ],
    [
        f32::from_bits(0x3F7F_E03E),
        f32::from_bits(0x37E9_B6DB),
        f32::from_bits(0xB4F3_CF3D),
    ],
    [
        f32::from_bits(0x3F7F_E20A),
        f32::from_bits(0x37E1_0000),
        f32::from_bits(0xB506_1862),
    ],
    [
        f32::from_bits(0x3F7F_E3C4),
        f32::from_bits(0x37D8_36DB),
        f32::from_bits(0xB500_0000),
    ],
    [
        f32::from_bits(0x3F7F_E56C),
        f32::from_bits(0x37CF_8000),
        f32::from_bits(0xB50C_30C3),
    ],
    [
        f32::from_bits(0x3F7F_E702),
        f32::from_bits(0x37C5_F3CF),
        f32::from_bits(0xB4DB_6DB7),
    ],
    [
        f32::from_bits(0x3F7F_E886),
        f32::from_bits(0x37BE_8C31),
        f32::from_bits(0xB524_9249),
    ],
    [
        f32::from_bits(0x3F7F_E9F9),
        f32::from_bits(0x37B3_E186),
        f32::from_bits(0xB4E7_9E7A),
    ],
    [
        f32::from_bits(0x3F7F_EB59),
        f32::from_bits(0x37AC_0000),
        f32::from_bits(0xB512_4925),
    ],
    [
        f32::from_bits(0x3F7F_ECA8),
        f32::from_bits(0x37A2_BCF4),
        f32::from_bits(0xB50C_30C3),
    ],
    [
        f32::from_bits(0x3F7F_EDE5),
        f32::from_bits(0x3798_F3CF),
        f32::from_bits(0xB4F3_CF3D),
    ],
    [
        f32::from_bits(0x3F7F_EF10),
        f32::from_bits(0x378F_E186),
        f32::from_bits(0xB4E7_9E7A),
    ],
    [
        f32::from_bits(0x3F7F_F029),
        f32::from_bits(0x3786_BCF4),
        f32::from_bits(0xB4B6_DB6E),
    ],
    [
        f32::from_bits(0x3F7F_F130),
        f32::from_bits(0x377F_3CF4),
        f32::from_bits(0xB52A_AAAB),
    ],
    [
        f32::from_bits(0x3F7F_F225),
        f32::from_bits(0x376C_2492),
        f32::from_bits(0xB50C_30C3),
    ],
    [
        f32::from_bits(0x3F7F_F309),
        f32::from_bits(0x3759_DB6E),
        f32::from_bits(0xB50C_30C3),
    ],
    [
        f32::from_bits(0x3F7F_F3DA),
        f32::from_bits(0x3748_79E8),
        f32::from_bits(0xB506_1862),
    ],
    [
        f32::from_bits(0x3F7F_F49A),
        f32::from_bits(0x3735_B6DB),
        f32::from_bits(0xB4F3_CF3D),
    ],
    [
        f32::from_bits(0x3F7F_F548),
        f32::from_bits(0x3723_6DB7),
        f32::from_bits(0xB4F3_CF3D),
    ],
    [
        f32::from_bits(0x3F7F_F5E4),
        f32::from_bits(0x3712_0000),
        f32::from_bits(0xB506_1862),
    ],
    [
        f32::from_bits(0x3F7F_F66E),
        f32::from_bits(0x36FF_3CF4),
        f32::from_bits(0xB4F3_CF3D),
    ],
    [
        f32::from_bits(0x3F7F_F6E6),
        f32::from_bits(0x36DC_6186),
        f32::from_bits(0xB506_1862),
    ],
    [
        f32::from_bits(0x3F7F_F74C),
        f32::from_bits(0x36BC_DB6E),
        f32::from_bits(0xB524_9249),
    ],
    [
        f32::from_bits(0x3F7F_F7A1),
        f32::from_bits(0x3693_CF3D),
        f32::from_bits(0xB4F3_CF3D),
    ],
    [
        f32::from_bits(0x3F7F_F7E3),
        f32::from_bits(0x3667_6DB7),
        f32::from_bits(0xB50C_30C3),
    ],
    [
        f32::from_bits(0x3F7F_F814),
        f32::from_bits(0x3612_AAAB),
        f32::from_bits(0xB4AA_AAAB),
    ],
    [
        f32::from_bits(0x3F7F_F833),
        f32::from_bits(0x35A6_1862),
        f32::from_bits(0xB4F3_CF3D),
    ],
    [
        f32::from_bits(0x3F7F_FC00),
        f32::from_bits(0x3674_0000),
        f32::from_bits(0x342A_AAAA),
    ],
    [
        f32::from_bits(0x3F7F_FC3E),
        f32::from_bits(0x3679_B6DB),
        f32::from_bits(0xB392_4925),
    ],
    [
        f32::from_bits(0x3F7F_FC7B),
        f32::from_bits(0x3672_1862),
        f32::from_bits(0xB42A_AAAB),
    ],
    [
        f32::from_bits(0x3F7F_FCB6),
        f32::from_bits(0x3660_0000),
        f32::from_bits(0xA59D_09F8),
    ],
    [
        f32::from_bits(0x3F7F_FCEE),
        f32::from_bits(0x3659_E79E),
        f32::from_bits(0xA71F_575B),
    ],
    [
        f32::from_bits(0x3F7F_FD24),
        f32::from_bits(0x3650_C30C),
        f32::from_bits(0xA714_E6C5),
    ],
    [
        f32::from_bits(0x3F7F_FD58),
        f32::from_bits(0x3649_2492),
        f32::from_bits(0x26D3_FC83),
    ],
    [
        f32::from_bits(0x3F7F_FD8A),
        f32::from_bits(0x3640_0000),
        f32::from_bits(0xA6F1_770D),
    ],
    [
        f32::from_bits(0x3F7F_FDBA),
        f32::from_bits(0x3634_9249),
        f32::from_bits(0xA783_8D3E),
    ],
    [
        f32::from_bits(0x3F7F_FDE7),
        f32::from_bits(0x362F_3CF4),
        f32::from_bits(0xA636_DF75),
    ],
    [
        f32::from_bits(0x3F7F_FE12),
        f32::from_bits(0x362F_3CF4),
        f32::from_bits(0xB443_0C31),
    ],
    [
        f32::from_bits(0x3F7F_FE3B),
        f32::from_bits(0x3626_1862),
        f32::from_bits(0xB443_0C31),
    ],
    [
        f32::from_bits(0x3F7F_FE62),
        f32::from_bits(0x3618_6186),
        f32::from_bits(0xB3C3_0C31),
    ],
    [
        f32::from_bits(0x3F7F_FE87),
        f32::from_bits(0x3606_4925),
        f32::from_bits(0x3392_4924),
    ],
    [
        f32::from_bits(0x3F7F_FEA9),
        f32::from_bits(0x360C_C30C),
        f32::from_bits(0xB42A_AAAB),
    ],
    [
        f32::from_bits(0x3F7F_FEC9),
        f32::from_bits(0x3600_F3CF),
        f32::from_bits(0xB3F3_CF3D),
    ],
    [
        f32::from_bits(0x3F7F_FEE8),
        f32::from_bits(0x35DE_79E8),
        f32::from_bits(0xA723_85F2),
    ],
    [
        f32::from_bits(0x3F7F_FF03),
        f32::from_bits(0x35E4_30C3),
        f32::from_bits(0xB42A_AAAB),
    ],
    [
        f32::from_bits(0x3F7F_FF1D),
        f32::from_bits(0x35C0_0000),
        f32::from_bits(0xA681_9F2F),
    ],
    [
        f32::from_bits(0x3F7F_FF35),
        f32::from_bits(0x35B7_3CF4),
        f32::from_bits(0xB3F3_CF3D),
    ],
    [
        f32::from_bits(0x3F7F_FF4A),
        f32::from_bits(0x3598_0000),
        f32::from_bits(0x32C3_0C2F),
    ],
    [
        f32::from_bits(0x3F7F_FF5D),
        f32::from_bits(0x359E_79E8),
        f32::from_bits(0xB443_0C31),
    ],
    [
        f32::from_bits(0x3F7F_FF6E),
        f32::from_bits(0x358C_30C3),
        f32::from_bits(0xB443_0C31),
    ],
    [
        f32::from_bits(0x3F7F_FF7D),
        f32::from_bits(0x3545_5555),
        f32::from_bits(0x32C3_0C2F),
    ],
    [
        f32::from_bits(0x3F7F_FF8A),
        f32::from_bits(0x3519_2492),
        f32::from_bits(0x3392_4924),
    ],
    [
        f32::from_bits(0x3F7F_FF94),
        f32::from_bits(0x3500_0000),
        f32::from_bits(0xA65C_C80B),
    ],
    [
        f32::from_bits(0x3F7F_FF9C),
        f32::from_bits(0x34CF_3CF4),
        f32::from_bits(0xA6B0_1C0F),
    ],
    [
        f32::from_bits(0x3F7F_FFA2),
        f32::from_bits(0x3486_1862),
        f32::from_bits(0xA6E1_D282),
    ],
    [
        f32::from_bits(0x3F7F_FFA6),
        f32::from_bits(0x3409_2492),
        f32::from_bits(0xB2C3_0C31),
    ],
    [
        f32::from_bits(0x3F7F_FFA8),
        f32::from_bits(0x33C3_0C31),
        f32::from_bits(0xB443_0C31),
    ],
    [
        f32::from_bits(0x3F7F_FFA7),
        f32::from_bits(0xB3C9_2492),
        f32::from_bits(0xB392_4925),
    ],
    [
        f32::from_bits(0x3F7F_FFA4),
        f32::from_bits(0xB409_2492),
        f32::from_bits(0xB42A_AAAB),
    ],
    [
        f32::from_bits(0x3F80_0000),
        f32::from_bits(0xB440_0000),
        f32::from_bits(0x342A_AAAB),
    ],
    [
        f32::from_bits(0x3F7F_FFFF),
        f32::from_bits(0x2697_739F),
        f32::from_bits(0xA696_148E),
    ],
    [
        f32::from_bits(0x3F7F_FFFF),
        f32::from_bits(0x2697_739F),
        f32::from_bits(0xA696_148E),
    ],
    [
        f32::from_bits(0x3F7F_FFFF),
        f32::from_bits(0x3273_CF40),
        f32::from_bits(0xB3F3_CF3D),
    ],
    [
        f32::from_bits(0x3F7F_FFFE),
        f32::from_bits(0x262D_166C),
        f32::from_bits(0xA6A7_03EB),
    ],
    [
        f32::from_bits(0x3F7F_FFFE),
        f32::from_bits(0xB440_0000),
        f32::from_bits(0x342A_AAAB),
    ],
    [
        f32::from_bits(0x3F7F_FFFD),
        f32::from_bits(0xB473_CF3D),
        f32::from_bits(0x3443_0C31),
    ],
    [
        f32::from_bits(0x3F7F_FFFC),
        f32::from_bits(0xB473_CF3D),
        f32::from_bits(0x3443_0C31),
    ],
    [
        f32::from_bits(0x3F7F_FFFB),
        f32::from_bits(0xB3AA_AAAA),
        f32::from_bits(0xA775_23CE),
    ],
    [
        f32::from_bits(0x3F7F_FFF9),
        f32::from_bits(0xB3C3_0C31),
        f32::from_bits(0xA696_D57C),
    ],
    [
        f32::from_bits(0x3F7F_FFF8),
        f32::from_bits(0xB3BC_F3CF),
        f32::from_bits(0xB2C3_0C31),
    ],
    [
        f32::from_bits(0x3F7F_FFF6),
        f32::from_bits(0xB3B6_DB6E),
        f32::from_bits(0xB343_0C31),
    ],
    [
        f32::from_bits(0x3F7F_FFF4),
        f32::from_bits(0xB3C3_0C31),
        f32::from_bits(0x25CC_F76E),
    ],
    [
        f32::from_bits(0x3F7F_FFF2),
        f32::from_bits(0x3212_4926),
        f32::from_bits(0xB42A_AAAB),
    ],
    [
        f32::from_bits(0x3F7F_FFF0),
        f32::from_bits(0xB3B6_DB6D),
        f32::from_bits(0xB343_0C31),
    ],
    [
        f32::from_bits(0x3F7F_FFEE),
        f32::from_bits(0xB464_9249),
        f32::from_bits(0x3392_4925),
    ],
    [
        f32::from_bits(0x3F7F_FFEC),
        f32::from_bits(0xB436_DB6E),
        f32::from_bits(0xA709_FE39),
    ],
    [
        f32::from_bits(0x3F7F_FFE9),
        f32::from_bits(0xB464_9249),
        f32::from_bits(0x3392_4924),
    ],
    [
        f32::from_bits(0x3F7F_FFE6),
        f32::from_bits(0xB464_9249),
        f32::from_bits(0x3392_4924),
    ],
    [
        f32::from_bits(0x3F7F_FFE3),
        f32::from_bits(0xB436_DB6E),
        f32::from_bits(0xA73D_2CE0),
    ],
    [
        f32::from_bits(0x3F7F_FFE0),
        f32::from_bits(0xB3F3_CF3D),
        f32::from_bits(0xB3C3_0C31),
    ],
    [
        f32::from_bits(0x3F7F_FFDD),
        f32::from_bits(0xB46A_AAAB),
        f32::from_bits(0x32C3_0C30),
    ],
    [
        f32::from_bits(0x3F7F_FFDA),
        f32::from_bits(0xB492_4925),
        f32::from_bits(0x33C3_0C31),
    ],
    [
        f32::from_bits(0x3F7F_FFD6),
        f32::from_bits(0xB473_CF3D),
        f32::from_bits(0xA76C_7E3E),
    ],
    [
        f32::from_bits(0x3F7F_FFD3),
        f32::from_bits(0xB486_1861),
        f32::from_bits(0xA6A6_0DCB),
    ],
    [
        f32::from_bits(0x3F7F_FFCF),
        f32::from_bits(0xB486_1861),
        f32::from_bits(0xA6F8_290C),
    ],
    [
        f32::from_bits(0x3F7F_FFCB),
        f32::from_bits(0xB486_1861),
        f32::from_bits(0xA6F5_959D),
    ],
    [
        f32::from_bits(0x3F7F_FFC7),
        f32::from_bits(0xB4D9_E79E),
        f32::from_bits(0x342A_AAAA),
    ],
    [
        f32::from_bits(0x3F7F_FFC2),
        f32::from_bits(0xB45B_6DB7),
        f32::from_bits(0xB3C3_0C31),
    ],
    [
        f32::from_bits(0x3F7F_FFBE),
        f32::from_bits(0xB48A_AAAB),
        f32::from_bits(0xB2C3_0C31),
    ],
    [
        f32::from_bits(0x3F7F_FFB9),
        f32::from_bits(0xB4A0_0000),
        f32::from_bits(0x32C3_0C30),
    ],
    [
        f32::from_bits(0x3F7F_FFB4),
        f32::from_bits(0xB45B_6DB7),
        f32::from_bits(0xB3C3_0C30),
    ],
    [
        f32::from_bits(0x3F80_0000),
        f32::from_bits(0xB440_0000),
        f32::from_bits(0x342A_AAAB),
    ],
    [
        f32::from_bits(0x3F7F_FFFF),
        f32::from_bits(0x2697_739F),
        f32::from_bits(0xA696_148E),
    ],
    [
        f32::from_bits(0x3F7F_FFFF),
        f32::from_bits(0x2697_739F),
        f32::from_bits(0xA696_148E),
    ],
    [
        f32::from_bits(0x3F7F_FFFF),
        f32::from_bits(0x2697_739F),
        f32::from_bits(0xA696_148E),
    ],
    [
        f32::from_bits(0x3F7F_FFFF),
        f32::from_bits(0x2697_739F),
        f32::from_bits(0xA696_148E),
    ],
    [
        f32::from_bits(0x3F7F_FFFF),
        f32::from_bits(0x2697_739F),
        f32::from_bits(0xA696_148E),
    ],
    [
        f32::from_bits(0x3F7F_FFFF),
        f32::from_bits(0x2697_739F),
        f32::from_bits(0xA696_148E),
    ],
    [
        f32::from_bits(0x3F7F_FFFF),
        f32::from_bits(0x2697_739F),
        f32::from_bits(0xA696_148E),
    ],
    [
        f32::from_bits(0x3F7F_FFFF),
        f32::from_bits(0xB440_0000),
        f32::from_bits(0x342A_AAAB),
    ],
    [
        f32::from_bits(0x3F7F_FFFE),
        f32::from_bits(0x262D_166C),
        f32::from_bits(0xA6A7_03EB),
    ],
    [
        f32::from_bits(0x3F7F_FFFE),
        f32::from_bits(0x262D_166C),
        f32::from_bits(0xA6A7_03EB),
    ],
    [
        f32::from_bits(0x3F7F_FFFE),
        f32::from_bits(0xB446_1861),
        f32::from_bits(0x33F3_CF3D),
    ],
    [
        f32::from_bits(0x3F7F_FFFD),
        f32::from_bits(0xA52D_166C),
        f32::from_bits(0x24E2_5B43),
    ],
    [
        f32::from_bits(0x3F7F_FFFD),
        f32::from_bits(0x33D5_5556),
        f32::from_bits(0xB42A_AAAB),
    ],
    [
        f32::from_bits(0x3F7F_FFFC),
        f32::from_bits(0x2717_739F),
        f32::from_bits(0xA71B_2A3A),
    ],
    [
        f32::from_bits(0x3F7F_FFFC),
        f32::from_bits(0x2717_739F),
        f32::from_bits(0xA71B_2A3A),
    ],
    [
        f32::from_bits(0x3F7F_FFFC),
        f32::from_bits(0xB440_0000),
        f32::from_bits(0x342A_AAAB),
    ],
    [
        f32::from_bits(0x3F7F_FFFB),
        f32::from_bits(0x262D_166C),
        f32::from_bits(0xA6A4_5346),
    ],
    [
        f32::from_bits(0x3F7F_FFFA),
        f32::from_bits(0xA5AD_166C),
        f32::from_bits(0x2643_191A),
    ],
    [
        f32::from_bits(0x3F7F_FFFA),
        f32::from_bits(0x3273_CF3D),
        f32::from_bits(0xB3F3_CF3D),
    ],
    [
        f32::from_bits(0x3F7F_FFF9),
        f32::from_bits(0x2737_E7D3),
        f32::from_bits(0xA721_00CE),
    ],
    [
        f32::from_bits(0x3F7F_FFF9),
        f32::from_bits(0xB473_CF3D),
        f32::from_bits(0x3443_0C31),
    ],
    [
        f32::from_bits(0x3F7F_FFF8),
        f32::from_bits(0x33C3_0C31),
        f32::from_bits(0xB443_0C31),
    ],
    [
        f32::from_bits(0x3F7F_FFF7),
        f32::from_bits(0x2722_4506),
        f32::from_bits(0xA73D_178E),
    ],
    [
        f32::from_bits(0x3F7F_FFF7),
        f32::from_bits(0xB440_0000),
        f32::from_bits(0x342A_AAAA),
    ],
    [
        f32::from_bits(0x3F7F_FFF6),
        f32::from_bits(0xB446_1861),
        f32::from_bits(0x33F3_CF3D),
    ],
    [
        f32::from_bits(0x3F7F_FFF5),
        f32::from_bits(0x3273_CF3E),
        f32::from_bits(0xB3F3_CF3D),
    ],
    [
        f32::from_bits(0x3F7F_FFF4),
        f32::from_bits(0x33C3_0C31),
        f32::from_bits(0xB443_0C31),
    ],
    [
        f32::from_bits(0x3F7F_FFF3),
        f32::from_bits(0x33D5_5556),
        f32::from_bits(0xB42A_AAAB),
    ],
    [
        f32::from_bits(0x3F7F_FFF2),
        f32::from_bits(0x2697_739F),
        f32::from_bits(0xA670_515F),
    ],
    [
        f32::from_bits(0x3F7F_FFF1),
        f32::from_bits(0xA658_5C07),
        f32::from_bits(0x2650_34B1),
    ],
    [
        f32::from_bits(0x3F7F_FFF0),
        f32::from_bits(0x2701_D0D1),
        f32::from_bits(0xA6BD_2FDA),
    ],
];

/// Calibrated 128-segment 20-bit `[c0, c1, c2]` quadratic EUP ROM for `exp2(f)` (`f in [0, 1)`) on `TPU v5p` (`Viperfish`).
const V5P_EUP_EXP2_QUAD_128: [[f32; 3]; 128] = [
    [
        f32::from_bits(0x3F80_0000),
        f32::from_bits(0x3BB1_7210),
        f32::from_bits(0x3775_FDC0),
    ],
    [
        f32::from_bits(0x3F80_B1E8),
        f32::from_bits(0x3BB2_68C0),
        f32::from_bits(0x3777_53C0),
    ],
    [
        f32::from_bits(0x3F81_64D0),
        f32::from_bits(0x3BB3_60C0),
        f32::from_bits(0x3778_AB80),
    ],
    [
        f32::from_bits(0x3F82_18A8),
        f32::from_bits(0x3BB4_5A10),
        f32::from_bits(0x377A_0540),
    ],
    [
        f32::from_bits(0x3F82_CD80),
        f32::from_bits(0x3BB5_54C0),
        f32::from_bits(0x377B_60C0),
    ],
    [
        f32::from_bits(0x3F83_8358),
        f32::from_bits(0x3BB6_50D0),
        f32::from_bits(0x377C_BE40),
    ],
    [
        f32::from_bits(0x3F84_3A28),
        f32::from_bits(0x3BB7_4E40),
        f32::from_bits(0x377E_1D80),
    ],
    [
        f32::from_bits(0x3F84_F1F0),
        f32::from_bits(0x3BB8_4D10),
        f32::from_bits(0x377F_7EC0),
    ],
    [
        f32::from_bits(0x3F85_AAC0),
        f32::from_bits(0x3BB9_4D40),
        f32::from_bits(0x3780_7100),
    ],
    [
        f32::from_bits(0x3F86_6490),
        f32::from_bits(0x3BBA_4ED0),
        f32::from_bits(0x3781_2380),
    ],
    [
        f32::from_bits(0x3F87_1F60),
        f32::from_bits(0x3BBB_51D0),
        f32::from_bits(0x3781_D700),
    ],
    [
        f32::from_bits(0x3F87_DB30),
        f32::from_bits(0x3BBC_5630),
        f32::from_bits(0x3782_8B80),
    ],
    [
        f32::from_bits(0x3F88_9808),
        f32::from_bits(0x3BBD_5C00),
        f32::from_bits(0x3783_4100),
    ],
    [
        f32::from_bits(0x3F89_55E8),
        f32::from_bits(0x3BBE_6330),
        f32::from_bits(0x3783_F760),
    ],
    [
        f32::from_bits(0x3F8A_14D0),
        f32::from_bits(0x3BBF_6BE0),
        f32::from_bits(0x3784_AEE0),
    ],
    [
        f32::from_bits(0x3F8A_D4C0),
        f32::from_bits(0x3BC0_75F0),
        f32::from_bits(0x3785_6740),
    ],
    [
        f32::from_bits(0x3F8B_95C0),
        f32::from_bits(0x3BC1_8180),
        f32::from_bits(0x3786_20C0),
    ],
    [
        f32::from_bits(0x3F8C_57C8),
        f32::from_bits(0x3BC2_8E70),
        f32::from_bits(0x3786_DB20),
    ],
    [
        f32::from_bits(0x3F8D_1AD8),
        f32::from_bits(0x3BC3_9CE0),
        f32::from_bits(0x3787_96A0),
    ],
    [
        f32::from_bits(0x3F8D_DF00),
        f32::from_bits(0x3BC4_ACD0),
        f32::from_bits(0x3788_5320),
    ],
    [
        f32::from_bits(0x3F8E_A438),
        f32::from_bits(0x3BC5_BE30),
        f32::from_bits(0x3789_10A0),
    ],
    [
        f32::from_bits(0x3F8F_6A80),
        f32::from_bits(0x3BC6_D110),
        f32::from_bits(0x3789_CF20),
    ],
    [
        f32::from_bits(0x3F90_31D8),
        f32::from_bits(0x3BC7_E570),
        f32::from_bits(0x378A_8EC0),
    ],
    [
        f32::from_bits(0x3F90_FA48),
        f32::from_bits(0x3BC8_FB50),
        f32::from_bits(0x378B_4F40),
    ],
    [
        f32::from_bits(0x3F91_C3D0),
        f32::from_bits(0x3BCA_12B0),
        f32::from_bits(0x378C_1100),
    ],
    [
        f32::from_bits(0x3F92_8E70),
        f32::from_bits(0x3BCB_2B90),
        f32::from_bits(0x378C_D3A0),
    ],
    [
        f32::from_bits(0x3F93_5A28),
        f32::from_bits(0x3BCC_4600),
        f32::from_bits(0x378D_9760),
    ],
    [
        f32::from_bits(0x3F94_26F8),
        f32::from_bits(0x3BCD_61F0),
        f32::from_bits(0x378E_5C40),
    ],
    [
        f32::from_bits(0x3F94_F4E8),
        f32::from_bits(0x3BCE_7F70),
        f32::from_bits(0x378F_2220),
    ],
    [
        f32::from_bits(0x3F95_C3F8),
        f32::from_bits(0x3BCF_9E80),
        f32::from_bits(0x378F_E920),
    ],
    [
        f32::from_bits(0x3F96_9428),
        f32::from_bits(0x3BD0_BF10),
        f32::from_bits(0x3790_B120),
    ],
    [
        f32::from_bits(0x3F97_6578),
        f32::from_bits(0x3BD1_E140),
        f32::from_bits(0x3791_7A40),
    ],
    [
        f32::from_bits(0x3F98_37F0),
        f32::from_bits(0x3BD3_0500),
        f32::from_bits(0x3792_4480),
    ],
    [
        f32::from_bits(0x3F99_0B80),
        f32::from_bits(0x3BD4_2A50),
        f32::from_bits(0x3793_0FC0),
    ],
    [
        f32::from_bits(0x3F99_E040),
        f32::from_bits(0x3BD5_5140),
        f32::from_bits(0x3793_DC40),
    ],
    [
        f32::from_bits(0x3F9A_B628),
        f32::from_bits(0x3BD6_79C0),
        f32::from_bits(0x3794_A9C0),
    ],
    [
        f32::from_bits(0x3F9B_8D38),
        f32::from_bits(0x3BD7_A3F0),
        f32::from_bits(0x3795_7860),
    ],
    [
        f32::from_bits(0x3F9C_6570),
        f32::from_bits(0x3BD8_CFB0),
        f32::from_bits(0x3796_4820),
    ],
    [
        f32::from_bits(0x3F9D_3ED8),
        f32::from_bits(0x3BD9_FD10),
        f32::from_bits(0x3797_1920),
    ],
    [
        f32::from_bits(0x3F9E_1968),
        f32::from_bits(0x3BDB_2C10),
        f32::from_bits(0x3797_EB20),
    ],
    [
        f32::from_bits(0x3F9E_F530),
        f32::from_bits(0x3BDC_5CB0),
        f32::from_bits(0x3798_BE40),
    ],
    [
        f32::from_bits(0x3F9F_D228),
        f32::from_bits(0x3BDD_8F10),
        f32::from_bits(0x3799_92A0),
    ],
    [
        f32::from_bits(0x3FA0_B050),
        f32::from_bits(0x3BDE_C300),
        f32::from_bits(0x379A_6820),
    ],
    [
        f32::from_bits(0x3FA1_8FA8),
        f32::from_bits(0x3BDF_F8B0),
        f32::from_bits(0x379B_3EC0),
    ],
    [
        f32::from_bits(0x3FA2_7040),
        f32::from_bits(0x3BE1_3000),
        f32::from_bits(0x379C_1680),
    ],
    [
        f32::from_bits(0x3FA3_5208),
        f32::from_bits(0x3BE2_6900),
        f32::from_bits(0x379C_EF80),
    ],
    [
        f32::from_bits(0x3FA4_3510),
        f32::from_bits(0x3BE3_A3C0),
        f32::from_bits(0x379D_C9A0),
    ],
    [
        f32::from_bits(0x3FA5_1950),
        f32::from_bits(0x3BE4_E030),
        f32::from_bits(0x379E_A500),
    ],
    [
        f32::from_bits(0x3FA5_FED0),
        f32::from_bits(0x3BE6_1E50),
        f32::from_bits(0x379F_8180),
    ],
    [
        f32::from_bits(0x3FA6_E590),
        f32::from_bits(0x3BE7_5E30),
        f32::from_bits(0x37A0_5F40),
    ],
    [
        f32::from_bits(0x3FA7_CD90),
        f32::from_bits(0x3BE8_9FD0),
        f32::from_bits(0x37A1_3E20),
    ],
    [
        f32::from_bits(0x3FA8_B6D0),
        f32::from_bits(0x3BE9_E330),
        f32::from_bits(0x37A2_1E40),
    ],
    [
        f32::from_bits(0x3FA9_A158),
        f32::from_bits(0x3BEB_2850),
        f32::from_bits(0x37A2_FFA0),
    ],
    [
        f32::from_bits(0x3FAA_8D20),
        f32::from_bits(0x3BEC_6F30),
        f32::from_bits(0x37A3_E240),
    ],
    [
        f32::from_bits(0x3FAB_7A38),
        f32::from_bits(0x3BED_B7D0),
        f32::from_bits(0x37A4_C600),
    ],
    [
        f32::from_bits(0x3FAC_6890),
        f32::from_bits(0x3BEF_0240),
        f32::from_bits(0x37A5_AB00),
    ],
    [
        f32::from_bits(0x3FAD_5838),
        f32::from_bits(0x3BF0_4E80),
        f32::from_bits(0x37A6_9160),
    ],
    [
        f32::from_bits(0x3FAE_4930),
        f32::from_bits(0x3BF1_9C90),
        f32::from_bits(0x37A7_78E0),
    ],
    [
        f32::from_bits(0x3FAF_3B78),
        f32::from_bits(0x3BF2_EC60),
        f32::from_bits(0x37A8_61A0),
    ],
    [
        f32::from_bits(0x3FB0_2F08),
        f32::from_bits(0x3BF4_3E10),
        f32::from_bits(0x37A9_4BC0),
    ],
    [
        f32::from_bits(0x3FB1_23F0),
        f32::from_bits(0x3BF5_9190),
        f32::from_bits(0x37AA_3720),
    ],
    [
        f32::from_bits(0x3FB2_1A30),
        f32::from_bits(0x3BF6_E6F0),
        f32::from_bits(0x37AB_23A0),
    ],
    [
        f32::from_bits(0x3FB3_11C0),
        f32::from_bits(0x3BF8_3E20),
        f32::from_bits(0x37AC_11A0),
    ],
    [
        f32::from_bits(0x3FB4_0AA8),
        f32::from_bits(0x3BF9_9740),
        f32::from_bits(0x37AD_00C0),
    ],
    [
        f32::from_bits(0x3FB5_04F0),
        f32::from_bits(0x3BFA_F230),
        f32::from_bits(0x37AD_F140),
    ],
    [
        f32::from_bits(0x3FB6_0090),
        f32::from_bits(0x3BFC_4F00),
        f32::from_bits(0x37AE_E300),
    ],
    [
        f32::from_bits(0x3FB6_FD90),
        f32::from_bits(0x3BFD_ADB0),
        f32::from_bits(0x37AF_D620),
    ],
    [
        f32::from_bits(0x3FB7_FBE8),
        f32::from_bits(0x3BFF_0E60),
        f32::from_bits(0x37B0_CA80),
    ],
    [
        f32::from_bits(0x3FB8_FBA8),
        f32::from_bits(0x3C00_3870),
        f32::from_bits(0x37B1_C040),
    ],
    [
        f32::from_bits(0x3FB9_FCD0),
        f32::from_bits(0x3C00_EAB0),
        f32::from_bits(0x37B2_B760),
    ],
    [
        f32::from_bits(0x3FBA_FF58),
        f32::from_bits(0x3C01_9DE0),
        f32::from_bits(0x37B3_AFC0),
    ],
    [
        f32::from_bits(0x3FBC_0348),
        f32::from_bits(0x3C02_5210),
        f32::from_bits(0x37B4_A9A0),
    ],
    [
        f32::from_bits(0x3FBD_08A0),
        f32::from_bits(0x3C03_0738),
        f32::from_bits(0x37B5_A4C0),
    ],
    [
        f32::from_bits(0x3FBE_0F68),
        f32::from_bits(0x3C03_BD58),
        f32::from_bits(0x37B6_A140),
    ],
    [
        f32::from_bits(0x3FBF_1798),
        f32::from_bits(0x3C04_7478),
        f32::from_bits(0x37B7_9F20),
    ],
    [
        f32::from_bits(0x3FC0_2138),
        f32::from_bits(0x3C05_2C98),
        f32::from_bits(0x37B8_9E60),
    ],
    [
        f32::from_bits(0x3FC1_2C48),
        f32::from_bits(0x3C05_E5B8),
        f32::from_bits(0x37B9_9F00),
    ],
    [
        f32::from_bits(0x3FC2_38D0),
        f32::from_bits(0x3C06_9FD8),
        f32::from_bits(0x37BA_A100),
    ],
    [
        f32::from_bits(0x3FC3_46C8),
        f32::from_bits(0x3C07_5AF8),
        f32::from_bits(0x37BB_A460),
    ],
    [
        f32::from_bits(0x3FC4_5638),
        f32::from_bits(0x3C08_1720),
        f32::from_bits(0x37BC_A940),
    ],
    [
        f32::from_bits(0x3FC5_6728),
        f32::from_bits(0x3C08_D448),
        f32::from_bits(0x37BD_AF80),
    ],
    [
        f32::from_bits(0x3FC6_7990),
        f32::from_bits(0x3C09_9280),
        f32::from_bits(0x37BE_B720),
    ],
    [
        f32::from_bits(0x3FC7_8D70),
        f32::from_bits(0x3C0A_51B8),
        f32::from_bits(0x37BF_C040),
    ],
    [
        f32::from_bits(0x3FC8_A2D8),
        f32::from_bits(0x3C0B_1200),
        f32::from_bits(0x37C0_CAC0),
    ],
    [
        f32::from_bits(0x3FC9_B9B8),
        f32::from_bits(0x3C0B_D350),
        f32::from_bits(0x37C1_D6C0),
    ],
    [
        f32::from_bits(0x3FCA_D220),
        f32::from_bits(0x3C0C_95B0),
        f32::from_bits(0x37C2_E440),
    ],
    [
        f32::from_bits(0x3FCB_EC10),
        f32::from_bits(0x3C0D_5918),
        f32::from_bits(0x37C3_F320),
    ],
    [
        f32::from_bits(0x3FCD_0788),
        f32::from_bits(0x3C0E_1D98),
        f32::from_bits(0x37C5_0380),
    ],
    [
        f32::from_bits(0x3FCE_2488),
        f32::from_bits(0x3C0E_E320),
        f32::from_bits(0x37C6_1560),
    ],
    [
        f32::from_bits(0x3FCF_4318),
        f32::from_bits(0x3C0F_A9C0),
        f32::from_bits(0x37C7_28C0),
    ],
    [
        f32::from_bits(0x3FD0_6330),
        f32::from_bits(0x3C10_7170),
        f32::from_bits(0x37C8_3DA0),
    ],
    [
        f32::from_bits(0x3FD1_84D8),
        f32::from_bits(0x3C11_3A38),
        f32::from_bits(0x37C9_53E0),
    ],
    [
        f32::from_bits(0x3FD2_A818),
        f32::from_bits(0x3C12_0418),
        f32::from_bits(0x37CA_6BC0),
    ],
    [
        f32::from_bits(0x3FD3_CCF0),
        f32::from_bits(0x3C12_CF10),
        f32::from_bits(0x37CB_8520),
    ],
    [
        f32::from_bits(0x3FD4_F358),
        f32::from_bits(0x3C13_9B28),
        f32::from_bits(0x37CC_A020),
    ],
    [
        f32::from_bits(0x3FD6_1B58),
        f32::from_bits(0x3C14_6858),
        f32::from_bits(0x37CD_BC80),
    ],
    [
        f32::from_bits(0x3FD7_44F8),
        f32::from_bits(0x3C15_36A0),
        f32::from_bits(0x37CE_DA80),
    ],
    [
        f32::from_bits(0x3FD8_7038),
        f32::from_bits(0x3C16_0608),
        f32::from_bits(0x37CF_FA00),
    ],
    [
        f32::from_bits(0x3FD9_9D10),
        f32::from_bits(0x3C16_D698),
        f32::from_bits(0x37D1_1B20),
    ],
    [
        f32::from_bits(0x3FDA_CB90),
        f32::from_bits(0x3C17_A840),
        f32::from_bits(0x37D2_3DC0),
    ],
    [
        f32::from_bits(0x3FDB_FBB0),
        f32::from_bits(0x3C18_7B10),
        f32::from_bits(0x37D3_6200),
    ],
    [
        f32::from_bits(0x3FDD_2D80),
        f32::from_bits(0x3C19_4F08),
        f32::from_bits(0x37D4_87E0),
    ],
    [
        f32::from_bits(0x3FDE_60F0),
        f32::from_bits(0x3C1A_2420),
        f32::from_bits(0x37D5_AF60),
    ],
    [
        f32::from_bits(0x3FDF_9610),
        f32::from_bits(0x3C1A_FA68),
        f32::from_bits(0x37D6_D860),
    ],
    [
        f32::from_bits(0x3FE0_CCD8),
        f32::from_bits(0x3C1B_D1D0),
        f32::from_bits(0x37D8_0300),
    ],
    [
        f32::from_bits(0x3FE2_0558),
        f32::from_bits(0x3C1C_AA68),
        f32::from_bits(0x37D9_2F40),
    ],
    [
        f32::from_bits(0x3FE3_3F88),
        f32::from_bits(0x3C1D_8430),
        f32::from_bits(0x37DA_5D20),
    ],
    [
        f32::from_bits(0x3FE4_7B68),
        f32::from_bits(0x3C1E_5F28),
        f32::from_bits(0x37DB_8CC0),
    ],
    [
        f32::from_bits(0x3FE5_B900),
        f32::from_bits(0x3C1F_3B48),
        f32::from_bits(0x37DC_BDE0),
    ],
    [
        f32::from_bits(0x3FE6_F858),
        f32::from_bits(0x3C20_18A0),
        f32::from_bits(0x37DD_F0C0),
    ],
    [
        f32::from_bits(0x3FE8_3968),
        f32::from_bits(0x3C20_F730),
        f32::from_bits(0x37DF_2540),
    ],
    [
        f32::from_bits(0x3FE9_7C38),
        f32::from_bits(0x3C21_D6F0),
        f32::from_bits(0x37E0_5B60),
    ],
    [
        f32::from_bits(0x3FEA_C0C0),
        f32::from_bits(0x3C22_B7E8),
        f32::from_bits(0x37E1_9340),
    ],
    [
        f32::from_bits(0x3FEC_0718),
        f32::from_bits(0x3C23_9A18),
        f32::from_bits(0x37E2_CCE0),
    ],
    [
        f32::from_bits(0x3FED_4F30),
        f32::from_bits(0x3C24_7D80),
        f32::from_bits(0x37E4_0820),
    ],
    [
        f32::from_bits(0x3FEE_9908),
        f32::from_bits(0x3C25_6228),
        f32::from_bits(0x37E5_4520),
    ],
    [
        f32::from_bits(0x3FEF_E4B8),
        f32::from_bits(0x3C26_4808),
        f32::from_bits(0x37E6_83C0),
    ],
    [
        f32::from_bits(0x3FF1_3230),
        f32::from_bits(0x3C27_2F30),
        f32::from_bits(0x37E7_C440),
    ],
    [
        f32::from_bits(0x3FF2_8170),
        f32::from_bits(0x3C28_1790),
        f32::from_bits(0x37E9_0660),
    ],
    [
        f32::from_bits(0x3FF3_D288),
        f32::from_bits(0x3C29_0140),
        f32::from_bits(0x37EA_4A40),
    ],
    [
        f32::from_bits(0x3FF5_2578),
        f32::from_bits(0x3C29_EC28),
        f32::from_bits(0x37EB_9000),
    ],
    [
        f32::from_bits(0x3FF6_7A40),
        f32::from_bits(0x3C2A_D860),
        f32::from_bits(0x37EC_D760),
    ],
    [
        f32::from_bits(0x3FF7_D0D8),
        f32::from_bits(0x3C2B_C5D8),
        f32::from_bits(0x37EE_20A0),
    ],
    [
        f32::from_bits(0x3FF9_2958),
        f32::from_bits(0x3C2C_B4A0),
        f32::from_bits(0x37EF_6BA0),
    ],
    [
        f32::from_bits(0x3FFA_83B0),
        f32::from_bits(0x3C2D_A4B0),
        f32::from_bits(0x37F0_B880),
    ],
    [
        f32::from_bits(0x3FFB_DFE8),
        f32::from_bits(0x3C2E_9610),
        f32::from_bits(0x37F2_0720),
    ],
    [
        f32::from_bits(0x3FFD_3E08),
        f32::from_bits(0x3C2F_88C0),
        f32::from_bits(0x37F3_5780),
    ],
    [
        f32::from_bits(0x3FFE_9E10),
        f32::from_bits(0x3C30_7CC0),
        f32::from_bits(0x37F4_A9C0),
    ],
];

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! Unit tests verifying 100% line, function, and branch coverage across [`VpuTranscendentalProfile`],
    //! [`ScopedVpuTranscendentalProfile`], and silicon-calibrated `V4`/`V5e` and `V5p` EUP ROM tables.

    use super::*;

    #[test]
    fn test_vpu_transcendental_profile_selection_and_scope_guard() {
        assert_eq!(
            VpuTranscendentalProfile::from_raw(0),
            VpuTranscendentalProfile::Ieee754Full
        );
        assert_eq!(
            VpuTranscendentalProfile::from_raw(1),
            VpuTranscendentalProfile::V4V5eHardwareEup
        );
        assert_eq!(
            VpuTranscendentalProfile::from_raw(2),
            VpuTranscendentalProfile::V5pHardwareEup
        );
        assert_eq!(
            VpuTranscendentalProfile::from_raw(99),
            VpuTranscendentalProfile::Ieee754Full
        );

        for tpu_gen in [
            TpuGeneration::V2,
            TpuGeneration::V3,
            TpuGeneration::V4,
            TpuGeneration::V4Lite,
            TpuGeneration::V5e,
            TpuGeneration::V5p,
            TpuGeneration::V6e,
            TpuGeneration::V7x,
        ] {
            assert_eq!(
                VpuTranscendentalProfile::for_physical_generation(tpu_gen, false),
                VpuTranscendentalProfile::Ieee754Full
            );
        }
        assert_eq!(
            VpuTranscendentalProfile::for_physical_generation(TpuGeneration::V4, true),
            VpuTranscendentalProfile::V4V5eHardwareEup
        );
        assert_eq!(
            VpuTranscendentalProfile::for_physical_generation(TpuGeneration::V4Lite, true),
            VpuTranscendentalProfile::V4V5eHardwareEup
        );
        assert_eq!(
            VpuTranscendentalProfile::for_physical_generation(TpuGeneration::V5e, true),
            VpuTranscendentalProfile::V4V5eHardwareEup
        );
        assert_eq!(
            VpuTranscendentalProfile::for_physical_generation(TpuGeneration::V5p, true),
            VpuTranscendentalProfile::V5pHardwareEup
        );
        assert_eq!(
            VpuTranscendentalProfile::for_physical_generation(TpuGeneration::V6e, true),
            VpuTranscendentalProfile::Ieee754Full
        );
        assert_eq!(
            VpuTranscendentalProfile::for_physical_generation(TpuGeneration::V7x, true),
            VpuTranscendentalProfile::Ieee754Full
        );

        assert_eq!(
            active_vpu_transcendental_profile(),
            VpuTranscendentalProfile::Ieee754Full
        );
        {
            let _noop =
                ScopedVpuTranscendentalProfile::enter(VpuTranscendentalProfile::Ieee754Full);
            assert_eq!(
                active_vpu_transcendental_profile(),
                VpuTranscendentalProfile::Ieee754Full
            );
            let _g1 =
                ScopedVpuTranscendentalProfile::enter(VpuTranscendentalProfile::V4V5eHardwareEup);
            assert_eq!(
                active_vpu_transcendental_profile(),
                VpuTranscendentalProfile::V4V5eHardwareEup
            );
            let _same =
                ScopedVpuTranscendentalProfile::enter(VpuTranscendentalProfile::V4V5eHardwareEup);
            let _g2 =
                ScopedVpuTranscendentalProfile::enter(VpuTranscendentalProfile::V5pHardwareEup);
            assert_eq!(
                active_vpu_transcendental_profile(),
                VpuTranscendentalProfile::V5pHardwareEup
            );
        }
        assert_eq!(
            active_vpu_transcendental_profile(),
            VpuTranscendentalProfile::Ieee754Full
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_vpu_eup_rom_transcendental_silicon_fidelity_and_edge_cases() {
        // Verify silicon parity on #3 (9.0^2.0 + 4.5), #8, #14, #57, #80 across V4/V5e and V5p
        let prof_lite = VpuTranscendentalProfile::V4V5eHardwareEup;
        let prof_viper = VpuTranscendentalProfile::V5pHardwareEup;
        let ieee = VpuTranscendentalProfile::Ieee754Full;

        let p3_lite = 4.5_f32 + eval_positive_pow_with_profile_f32(prof_lite, 9.0, 2.0);
        assert!((p3_lite - 85.499_77_f32).abs() < 1.5e-5);
        let p3_viper = 4.5_f32 + eval_positive_pow_with_profile_f32(prof_viper, 9.0, 2.0);
        assert!((p3_viper - 85.499_94_f32).abs() < 1.5e-5);
        let p3_ieee = 4.5_f32 + eval_positive_pow_with_profile_f32(ieee, 9.0, 2.0);
        assert!((p3_ieee - 85.5_f32).abs() < 1.0e-5);

        let w8_v5e = eval_exp_with_profile_f32(prof_lite, 0.5)
            + eval_expm1_with_profile_f32(prof_lite, 0.5)
            + eval_log_with_profile_f32(prof_lite, 0.5)
            + eval_log1p_with_profile_f32(prof_lite, 0.5);
        assert!((w8_v5e - 2.009_821_4_f32).abs() < 1.0e-5);

        let w14_v5e = eval_asinh_with_profile_f32(prof_lite, -0.2)
            + eval_acosh_with_profile_f32(prof_lite, 1.5)
            + eval_atanh_with_profile_f32(prof_lite, -0.2);
        assert!((w14_v5e - 0.560_892_46_f32).abs() < 1.5e-5);

        let t57 = eval_tanh_with_profile_f32(prof_lite, 1.8 * 1.8);
        let g57 = 2.0_f32 * 1.8_f32 * t57.mul_add(-t57, 1.0_f32);
        assert!((g57 - 0.022_122_672_f32).abs() < 1.5e-5);

        for prof in [ieee, prof_lite, prof_viper] {
            assert!(eval_exp2_with_profile_f32(prof, f32::NAN).is_nan());
            assert_eq!(eval_exp2_with_profile_f32(prof, 130.0), f32::INFINITY);
            assert!(eval_exp2_with_profile_f32(prof, -130.0) >= 0.0);
            assert_eq!(eval_exp2_with_profile_f32(prof, 0.0), 1.0);
            assert_eq!(eval_exp2_with_profile_f32(prof, 8.0), 256.0);
            assert!(
                (eval_exp2_with_profile_f32(prof, 0.5) - std::f32::consts::SQRT_2).abs() < 2.0e-5
            );
            assert!(eval_exp_with_profile_f32(prof, 0.25) > 1.2);

            assert!(eval_expm1_with_profile_f32(prof, f32::NAN).is_nan());
            assert_eq!(
                eval_expm1_with_profile_f32(prof, -0.0_f32).to_bits(),
                (-0.0_f32).to_bits()
            );
            assert_eq!(eval_expm1_with_profile_f32(prof, 100.0), f32::INFINITY);
            assert_eq!(eval_expm1_with_profile_f32(prof, -25.0), -1.0);
            assert!((eval_expm1_with_profile_f32(prof, 1.0e-4) - 1.0e-4).abs() < 1.0e-7);

            assert!(eval_log2_with_profile_f32(prof, f32::NAN).is_nan());
            assert!(eval_log2_with_profile_f32(prof, -1.0).is_nan());
            assert_eq!(eval_log2_with_profile_f32(prof, 0.0), f32::NEG_INFINITY);
            assert_eq!(
                eval_log2_with_profile_f32(prof, f32::INFINITY),
                f32::INFINITY
            );
            assert_eq!(eval_log2_with_profile_f32(prof, 0.5), -1.0);
            assert_eq!(eval_log2_with_profile_f32(prof, 8.0), 3.0);
            assert!((eval_log2_with_profile_f32(prof, 1.5) - 1.5_f32.log2()).abs() < 1.0e-4);
            assert_eq!(eval_log2_with_profile_f32(prof, f32::from_bits(1)), -149.0);
            assert!(eval_log2_with_profile_f32(prof, 1.0e-40) < -126.0);

            assert!(eval_log_with_profile_f32(prof, f32::NAN).is_nan());
            assert!(eval_log_with_profile_f32(prof, -1.0).is_nan());
            assert_eq!(eval_log_with_profile_f32(prof, 0.0), f32::NEG_INFINITY);
            assert_eq!(
                eval_log_with_profile_f32(prof, f32::INFINITY),
                f32::INFINITY
            );
            assert!((eval_log_with_profile_f32(prof, 2.5) - 2.5_f32.ln()).abs() < 2.0e-4);

            assert!(eval_log1p_with_profile_f32(prof, f32::NAN).is_nan());
            assert_eq!(eval_log1p_with_profile_f32(prof, 0.0), 0.0);
            assert!(eval_log1p_with_profile_f32(prof, -1.5).is_nan());
            assert_eq!(eval_log1p_with_profile_f32(prof, -1.0), f32::NEG_INFINITY);
            assert_eq!(
                eval_log1p_with_profile_f32(prof, f32::INFINITY),
                f32::INFINITY
            );
            assert!((eval_log1p_with_profile_f32(prof, 1.0e-4) - 1.0e-4).abs() < 1.0e-7);

            assert!(eval_tanh_with_profile_f32(prof, f32::NAN).is_nan());
            assert_eq!(eval_tanh_with_profile_f32(prof, 0.0), 0.0);
            assert_eq!(eval_tanh_with_profile_f32(prof, 10.0), 1.0);
            assert_eq!(eval_tanh_with_profile_f32(prof, -10.0), -1.0);
            assert!((eval_logistic_with_profile_f32(prof, 0.0) - 0.5).abs() < 1.0e-4);

            assert!(eval_asinh_with_profile_f32(prof, f32::NAN).is_nan());
            assert_eq!(
                eval_asinh_with_profile_f32(prof, f32::INFINITY),
                f32::INFINITY
            );
            assert_eq!(eval_asinh_with_profile_f32(prof, 0.0), 0.0);
            assert!(eval_asinh_with_profile_f32(prof, 2.0e8) > 18.0);

            assert!(eval_acosh_with_profile_f32(prof, f32::NAN).is_nan());
            assert!(eval_acosh_with_profile_f32(prof, 0.5).is_nan());
            assert_eq!(eval_acosh_with_profile_f32(prof, 1.0), 0.0);
            assert_eq!(
                eval_acosh_with_profile_f32(prof, f32::INFINITY),
                f32::INFINITY
            );
            assert!(eval_acosh_with_profile_f32(prof, 2.0e8) > 18.0);

            assert!(eval_atanh_with_profile_f32(prof, f32::NAN).is_nan());
            assert_eq!(eval_atanh_with_profile_f32(prof, 0.0), 0.0);
            assert!(eval_atanh_with_profile_f32(prof, 1.5).is_nan());
            assert_eq!(eval_atanh_with_profile_f32(prof, 1.0), f32::INFINITY);
            assert_eq!(eval_atanh_with_profile_f32(prof, -1.0), f32::NEG_INFINITY);
        }

        // Cover `try_eval_active_f32_eup_unary_op` under `Ieee754Full` (`None`) and `V4V5eHardwareEup`
        let sample_bytes = 1.25_f32.to_le_bytes();
        assert!(try_eval_active_f32_eup_unary_op(TpuOpCode::ExpF32, &sample_bytes).is_none());
        {
            let _guard = ScopedVpuTranscendentalProfile::enter(prof_lite);
            for op in [
                TpuOpCode::ExpF32,
                TpuOpCode::Expm1,
                TpuOpCode::Log,
                TpuOpCode::Log1p,
                TpuOpCode::TanhF32,
                TpuOpCode::Logistic,
                TpuOpCode::Asinh,
                TpuOpCode::Acosh,
            ] {
                assert_eq!(
                    try_eval_active_f32_eup_unary_op(op, &sample_bytes)
                        .as_ref()
                        .map(Vec::len),
                    Some(4)
                );
            }
            let atanh_bytes = 0.25_f32.to_le_bytes();
            assert_eq!(
                try_eval_active_f32_eup_unary_op(TpuOpCode::Atanh, &atanh_bytes)
                    .as_ref()
                    .map(Vec::len),
                Some(4)
            );
            assert!(try_eval_active_f32_eup_unary_op(TpuOpCode::NegF32, &sample_bytes).is_none());
        }
    }
}
