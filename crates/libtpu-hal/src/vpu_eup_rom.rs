//! Calibrated Cloud TPU VPU Extended Unary Pipeline (`EUP`) hardware polynomial ROM models.
//!
//! Models generation-specific `TensorCore` `VPU` `EUP` transcendental hardware execution across:
//! - [`VpuTranscendentalProfile::Ieee754Full`]: 23-bit IEEE-754 RNE (`TPU v7x` `Ironwood` and default host/CI simulator).
//! - [`VpuTranscendentalProfile::V4V5eHardwareEup`]: 18-bit 128/256-segment piecewise-quadratic silicon EUP ROM (`TPU v4` `Pufferfish` and `TPU v5e` `Viperfish-lite`).
//! - [`VpuTranscendentalProfile::V5pHardwareEup`]: 20-bit 256-segment `EUP.EXP2` + 23-bit `EUP.LOG2`/`EUP.TANH` (`TPU v5p` `Viperfish`).
//! - [`VpuTranscendentalProfile::V6eHardwareEup`]: 23-bit Trillium `EUP.EXP2`/`EUP.TANH`/`EUP.RSQRT` hardware profile (`TPU v6e` `Ghostlite`).

#![allow(unused_imports)]

use crate::error::{LibTpuError, LibTpuResult};
use crate::types::{TpuGeneration, UlpErrorBound, VpuDenormalFlushMode};
use std::sync::atomic::{AtomicU8, Ordering};

/// `TPU v5p` 256-segment `EUP.TANH` quadratic ROM table.
///
mod eup_poly_evaluator;
/// `TPU v4`/`v5e` 128-segment `EUP.EXP2` and `EUP.LOG2` quadratic ROM tables.
///
mod rom_exp_log_pow;
/// `TPU v5p` 256-segment `EUP.EXP2` quadratic ROM table.
///
mod rom_rcp_rsqrt;
/// `TPU v4`/`v5e`/`v5p` 128-segment `EUP.RSQRT` even-exponent quadratic ROM tables.
///
mod rom_rsqrt_sqrt;
/// `TPU v6e` even-exponent and shared odd-exponent 128-segment `EUP.RSQRT` quadratic ROM tables.
///
mod rom_rsqrt_sqrt_v6e_odd;
/// `TPU v4`/`v5e` 256-segment `EUP.TANH` quadratic ROM table.
///
mod rom_trig_tanh_erf;
/// `VpuTranscendentalProfile` state and Pallas VPU subnormal characterization.
///
mod subnormal_characterization;
/// Hardware EUP polynomial transcendental evaluators.
///
mod transcendental_profile;

#[allow(clippy::wildcard_imports, unused_imports)]
use self::eup_poly_evaluator::*;
#[allow(clippy::wildcard_imports, unused_imports)]
use self::rom_exp_log_pow::*;
#[allow(clippy::wildcard_imports, unused_imports)]
use self::rom_rcp_rsqrt::*;
#[allow(clippy::wildcard_imports, unused_imports)]
use self::rom_rsqrt_sqrt::*;
#[allow(clippy::wildcard_imports, unused_imports)]
use self::rom_rsqrt_sqrt_v6e_odd::*;
#[allow(clippy::wildcard_imports, unused_imports)]
use self::rom_trig_tanh_erf::*;
pub use self::subnormal_characterization::*;
pub use self::transcendental_profile::*;

/// Evaluates IEEE-754 `log1p(x)` using the symmetric Padé/artanh transform `u = x / (2 + x)`
/// for `|x| < 2^-4 = 0.0625` without catastrophic cancellation.
///
/// # Arguments
///
/// * `x` - Input double-precision floating-point value (`>= -1.0` for real/infinite results).
#[must_use]
#[inline]
#[allow(clippy::float_cmp)]
pub fn eval_log1p_taylor_pade_f64(x: f64) -> f64 {
    if x.is_nan() || x == 0.0 {
        return x;
    }
    if x < -1.0 {
        return f64::NAN;
    }
    if x == -1.0 {
        return f64::NEG_INFINITY;
    }
    if x.is_infinite() {
        return f64::INFINITY;
    }
    if x.abs() < 0.0625 {
        let u = x / (2.0 + x);
        let u2 = u * u;
        let poly = (1.0_f64 / 11.0)
            .mul_add(u2, 1.0 / 9.0)
            .mul_add(u2, 1.0 / 7.0)
            .mul_add(u2, 1.0 / 5.0)
            .mul_add(u2, 1.0 / 3.0)
            .mul_add(u2, 1.0);
        return 2.0 * u * poly;
    }
    x.ln_1p()
}

/// Evaluates IEEE-754 double-precision `asinh(x)` without cancellation near `0` or overflow for large `|x|`.
///
/// # Arguments
///
/// * `x` - Input floating-point value.
#[must_use]
#[inline]
pub fn eval_asinh_f64(x: f64) -> f64 {
    if x.is_nan() || x.is_infinite() {
        return x;
    }
    let ax = x.abs();
    let mag = if ax > 1.0e150 {
        ax.ln() + std::f64::consts::LN_2
    } else {
        let ax2 = ax * ax;
        (ax + ax2 / (1.0 + (1.0 + ax2).sqrt())).ln_1p()
    };
    mag.copysign(x)
}

/// Evaluates IEEE-754 double-precision `acosh(x)` without `x^2 - 1` cancellation near `x = 1.0`.
///
/// # Arguments
///
/// * `x` - Input floating-point value (`>= 1.0` for real results).
#[must_use]
#[inline]
pub fn eval_acosh_f64(x: f64) -> f64 {
    if x.is_nan() || x < 1.0 {
        return f64::NAN;
    }
    if x > 1.0e150 {
        return x.ln() + std::f64::consts::LN_2;
    }
    let t = x - 1.0;
    (t + (t * (x + 1.0)).sqrt()).ln_1p()
}

/// Evaluates IEEE-754 `atanh(x)` without cancellation near `0` or premature clamping near `±1`.
///
/// # Arguments
///
/// * `x` - Input floating-point value in `[-1.0, 1.0]`.
#[must_use]
#[inline]
#[allow(clippy::float_cmp)]
pub fn eval_atanh_f64(x: f64) -> f64 {
    let ax = x.abs();
    if x.is_nan() || ax > 1.0 {
        return f64::NAN;
    }
    if ax == 1.0 {
        return f64::INFINITY.copysign(x);
    }
    if ax < 0.0625 {
        return (0.5 * eval_log1p_taylor_pade_f64((2.0 * ax) / (1.0 - ax))).copysign(x);
    }
    (0.5 * ((2.0 * ax) / (1.0 - ax)).ln_1p()).copysign(x)
}

/// Unit tests for VPU EUP ROM profiles and Pallas subnormal characterization.
///
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
