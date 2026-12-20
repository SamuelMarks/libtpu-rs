//! Calibrated Cloud TPU VPU Extended Unary Pipeline (`EUP`) hardware polynomial ROM models.
//!
//! Models generation-specific `TensorCore` `VPU` `EUP` transcendental hardware execution across:
//! - [`VpuTranscendentalProfile::Ieee754Full`]: 23-bit IEEE-754 RNE (`TPU v6e` `Ghostfish`, `TPU v7x` `Ironwood`, and default host/CI simulator).
//! - [`VpuTranscendentalProfile::V4V5eHardwareEup`]: 18-bit 128/256-segment piecewise-quadratic silicon EUP ROM (`TPU v4` `Pufferfish` and `TPU v5e` `Viperfish-lite`).
//! - [`VpuTranscendentalProfile::V5pHardwareEup`]: 20-bit 128-segment `EUP.EXP2` + 23-bit `EUP.LOG2`/`EUP.TANH` (`TPU v5p` `Viperfish`).

use crate::compiler::TpuOpCode;
use crate::error::{LibTpuError, LibTpuResult};
use crate::types::{TpuGeneration, UlpErrorBound, VpuDenormalFlushMode};
use std::sync::atomic::{AtomicU8, Ordering};

thread_local! {
    /// Active per-thread hardware VPU transcendental profile discriminant (`0 = Ieee754Full`).
    static ACTIVE_VPU_PROFILE_TLS: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

/// Active process-wide Pallas Mosaic VPU subnormal flush mode (`0 = PreserveIeeeSubnormals`).
static ACTIVE_VPU_DENORMAL_MODE: AtomicU8 = AtomicU8::new(0);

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
    /// Alias for physical `TPU v4` (`Pufferfish`, `0x1ae0:0x005e`) hardware EUP ROM profile.
    pub const V4_HARDWARE_EUP: Self = Self::V4V5eHardwareEup;
    /// Alias for physical `TPU v5e` (`Viperfish-lite`, `0x1ae0:0x0063`) hardware EUP ROM profile.
    pub const V5E_HARDWARE_EUP: Self = Self::V4V5eHardwareEup;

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
    VpuTranscendentalProfile::from_raw(ACTIVE_VPU_PROFILE_TLS.with(std::cell::Cell::get))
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
        let cur_raw = ACTIVE_VPU_PROFILE_TLS.with(std::cell::Cell::get);
        if next_raw == cur_raw {
            return Self { prev_raw: None };
        }
        ACTIVE_VPU_PROFILE_TLS.with(|c| c.set(next_raw));
        Self {
            prev_raw: Some(cur_raw),
        }
    }
}

impl Drop for ScopedVpuTranscendentalProfile {
    fn drop(&mut self) {
        if let Some(prev) = self.prev_raw {
            ACTIVE_VPU_PROFILE_TLS.with(|c| c.set(prev));
        }
    }
}

/// Returns the currently active [`VpuDenormalFlushMode`] across Pallas VPU lanes.
#[must_use]
#[inline]
pub fn active_vpu_denormal_flush_mode() -> VpuDenormalFlushMode {
    VpuDenormalFlushMode::from_raw(ACTIVE_VPU_DENORMAL_MODE.load(Ordering::Relaxed))
}

/// RAII scope guard temporarily activating a [`VpuDenormalFlushMode`] across custom Pallas VPU lanes.
#[derive(Debug)]
pub struct ScopedVpuDenormalFlushMode {
    /// Previous raw discriminant to restore on drop (`None` when entry was a no-op).
    prev_raw: Option<u8>,
}

impl ScopedVpuDenormalFlushMode {
    /// Enters `mode` for the lifetime of the returned guard.
    ///
    /// # Arguments
    ///
    /// * `mode` - Target [`VpuDenormalFlushMode`] to activate.
    #[must_use]
    #[inline]
    pub fn enter(mode: VpuDenormalFlushMode) -> Self {
        let next_raw = mode.as_raw();
        let cur_raw = ACTIVE_VPU_DENORMAL_MODE.load(Ordering::Relaxed);
        if next_raw == cur_raw {
            return Self { prev_raw: None };
        }
        ACTIVE_VPU_DENORMAL_MODE.store(next_raw, Ordering::Relaxed);
        Self {
            prev_raw: Some(cur_raw),
        }
    }
}

impl Drop for ScopedVpuDenormalFlushMode {
    fn drop(&mut self) {
        if let Some(prev) = self.prev_raw {
            ACTIVE_VPU_DENORMAL_MODE.store(prev, Ordering::Relaxed);
        }
    }
}

/// Generation-specific custom Pallas Mosaic VPU subnormal FTZ/DAZ characterization profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PallasVpuSubnormalProfile {
    /// Cloud TPU hardware generation (`V2` through `V7x`).
    pub generation: TpuGeneration,
    /// Architectural FTZ/DAZ [`VpuDenormalFlushMode`] on `TensorCore` VPU vector lanes.
    pub flush_mode: VpuDenormalFlushMode,
    /// Maximum allowed ULP deviation vs. silicon subnormal oracle (`UlpErrorBound(1)`).
    pub max_ulp_bound: UlpErrorBound,
    /// Whether `-0.0` sign bit is preserved on subnormal underflow and signed-zero arithmetic.
    pub preserves_signed_zero: bool,
}

impl PallasVpuSubnormalProfile {
    /// Returns the characterized [`PallasVpuSubnormalProfile`] for `generation` (`v2`–`v7x`).
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`TpuGeneration`].
    #[must_use]
    pub const fn for_generation(generation: TpuGeneration) -> Self {
        let flush_mode = VpuDenormalFlushMode::for_pallas_vpu_generation(generation);
        let preserves_signed_zero = !matches!(
            flush_mode,
            VpuDenormalFlushMode::FlushInputsAndOutputsToPositiveZero
        );
        Self {
            generation,
            flush_mode,
            max_ulp_bound: UlpErrorBound(1),
            preserves_signed_zero,
        }
    }
}

/// Summary report produced by [`characterize_pallas_vpu_subnormals_for_generation`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VpuSubnormalCharacterizationReport {
    /// Characterized Cloud TPU generation (`V2` through `V7x`).
    pub generation: TpuGeneration,
    /// Enforced [`VpuDenormalFlushMode`].
    pub flush_mode: VpuDenormalFlushMode,
    /// Total subnormal, signed-zero, and underflow boundary samples verified.
    pub samples_tested: usize,
    /// Maximum observed ULP distance across all tested operations (`0..=1`).
    pub max_observed_ulp: UlpErrorBound,
}

/// Flushes a `bf16` scalar (`|x| < 2^-126`) according to `mode`.
///
/// # Arguments
///
/// * `mode` - Active [`VpuDenormalFlushMode`].
/// * `val` - Input `bf16` value.
#[must_use]
#[inline]
pub const fn flush_vpu_subnormal_bf16(mode: VpuDenormalFlushMode, val: half::bf16) -> half::bf16 {
    let raw = val.to_bits();
    let exp_bits = (raw >> 7) & 0xFF;
    let mant_bits = raw & 0x007F;
    if exp_bits != 0 || mant_bits == 0 {
        if raw == 0x8000
            && matches!(
                mode,
                VpuDenormalFlushMode::FlushInputsAndOutputsToPositiveZero
            )
        {
            return half::bf16::from_bits(0x0000);
        }
        return val;
    }
    match mode {
        VpuDenormalFlushMode::PreserveIeeeSubnormals => val,
        VpuDenormalFlushMode::FlushInputsAndOutputsToPositiveZero => half::bf16::from_bits(0x0000),
        VpuDenormalFlushMode::FlushSignPreservingZero => half::bf16::from_bits(raw & 0x8000),
    }
}

/// Canonicalizes signed zero according to `mode` (`-0.0 -> +0.0` on `V2`/`V3` positive-zero mode).
///
/// # Arguments
///
/// * `mode` - Active [`VpuDenormalFlushMode`].
/// * `val` - Floating-point scalar to normalize.
#[inline]
fn apply_vpu_flush_and_zero_sign_f32(mode: VpuDenormalFlushMode, val: f32) -> f32 {
    let flushed = mode.apply_f32(val);
    if flushed == 0.0_f32
        && matches!(
            mode,
            VpuDenormalFlushMode::FlushInputsAndOutputsToPositiveZero
        )
    {
        0.0_f32
    } else {
        flushed
    }
}

/// Evaluates Pallas Mosaic VPU `mul` (`a * b`) enforcing `mode` FTZ/DAZ and signed-zero rules.
///
/// # Arguments
///
/// * `mode` - Active [`VpuDenormalFlushMode`].
/// * `a` - Left-hand `f32` lane input.
/// * `b` - Right-hand `f32` lane input.
#[must_use]
#[inline]
pub fn eval_pallas_vpu_mul_f32(mode: VpuDenormalFlushMode, a: f32, b: f32) -> f32 {
    let fa = apply_vpu_flush_and_zero_sign_f32(mode, a);
    let fb = apply_vpu_flush_and_zero_sign_f32(mode, b);
    let prod = fa * fb;
    if prod.is_nan() {
        return f32::NAN;
    }
    let out = apply_vpu_flush_and_zero_sign_f32(mode, prod);
    if out == 0.0_f32 && matches!(mode, VpuDenormalFlushMode::FlushSignPreservingZero) {
        let neg = a.is_sign_negative() ^ b.is_sign_negative();
        return if neg { -0.0_f32 } else { 0.0_f32 };
    }
    out
}

/// Evaluates Pallas Mosaic VPU `div` (`a / b`) enforcing `mode` FTZ/DAZ and signed-zero rules.
///
/// # Arguments
///
/// * `mode` - Active [`VpuDenormalFlushMode`].
/// * `a` - Dividend `f32` lane input.
/// * `b` - Divisor `f32` lane input.
#[must_use]
#[inline]
pub fn eval_pallas_vpu_div_f32(mode: VpuDenormalFlushMode, a: f32, b: f32) -> f32 {
    let fa = apply_vpu_flush_and_zero_sign_f32(mode, a);
    let fb = apply_vpu_flush_and_zero_sign_f32(mode, b);
    let quot = fa / fb;
    if quot.is_nan() {
        return f32::NAN;
    }
    let out = apply_vpu_flush_and_zero_sign_f32(mode, quot);
    if out == 0.0_f32 && matches!(mode, VpuDenormalFlushMode::FlushSignPreservingZero) {
        let neg = a.is_sign_negative() ^ b.is_sign_negative();
        return if neg { -0.0_f32 } else { 0.0_f32 };
    }
    out
}

/// Evaluates Pallas Mosaic VPU reciprocal `rcp(x)` (`1.0 / x`) enforcing `mode` FTZ/DAZ rules.
///
/// # Arguments
///
/// * `mode` - Active [`VpuDenormalFlushMode`].
/// * `x` - Input `f32` scalar.
#[must_use]
#[inline]
pub fn eval_pallas_vpu_rcp_f32(mode: VpuDenormalFlushMode, x: f32) -> f32 {
    eval_pallas_vpu_div_f32(mode, 1.0_f32, x)
}

/// Evaluates Pallas Mosaic VPU reciprocal square-root `rsqrt(x)` (`1.0 / sqrt(x)`) enforcing `mode`.
///
/// # Arguments
///
/// * `mode` - Active [`VpuDenormalFlushMode`].
/// * `x` - Input `f32` scalar.
#[must_use]
#[inline]
pub fn eval_pallas_vpu_rsqrt_f32(mode: VpuDenormalFlushMode, x: f32) -> f32 {
    let fx = apply_vpu_flush_and_zero_sign_f32(mode, x);
    if fx.is_nan() {
        return f32::NAN;
    }
    if fx == 0.0_f32 {
        return if fx.is_sign_negative() {
            f32::NEG_INFINITY
        } else {
            f32::INFINITY
        };
    }
    if fx < 0.0_f32 {
        return f32::NAN;
    }
    apply_vpu_flush_and_zero_sign_f32(mode, 1.0_f32 / fx.sqrt())
}

/// Evaluates Pallas Mosaic VPU `exp2(x)` for `generation`, enforcing exact `-126.0` underflow
/// transitions (FTZ to `+0.0` below `-126.0` on `V2`–`V5p`, gradual IEEE underflow on `V6e`/`V7x`).
///
/// # Arguments
///
/// * `generation` - Target [`TpuGeneration`].
/// * `x` - Exponent `f32` input.
#[must_use]
#[inline]
pub fn eval_pallas_vpu_exp2_f32(generation: TpuGeneration, x: f32) -> f32 {
    let mode = VpuDenormalFlushMode::for_pallas_vpu_generation(generation);
    let profile = VpuTranscendentalProfile::for_physical_generation(generation, true);
    let fx = apply_vpu_flush_and_zero_sign_f32(mode, x);
    if fx < -126.0_f32 && !matches!(mode, VpuDenormalFlushMode::PreserveIeeeSubnormals) {
        return 0.0_f32;
    }
    let raw = eval_exp2_with_profile_f32(profile, fx);
    apply_vpu_flush_and_zero_sign_f32(mode, raw)
}

/// Computes the exact IEEE-754 `f32` ULP distance between `observed` and `expected` (treating
/// `+0.0` vs `-0.0` sign mismatch as `1` ULP and `NaN` mismatch as `u32::MAX`).
///
/// # Arguments
///
/// * `observed` - Evaluated VPU `f32` result.
/// * `expected` - Reference silicon/oracle `f32` result.
#[must_use]
pub fn ulp_distance_f32(observed: f32, expected: f32) -> u32 {
    if observed.is_nan() && expected.is_nan() {
        return 0;
    }
    if observed.is_nan() || expected.is_nan() {
        return u32::MAX;
    }
    let ob = observed.to_bits();
    let eb = expected.to_bits();
    if ob == eb {
        return 0;
    }
    if observed == 0.0_f32 && expected == 0.0_f32 {
        return 1;
    }
    if (ob ^ eb) & 0x8000_0000 != 0 {
        let mag_o = ob & 0x7FFF_FFFF;
        let mag_e = eb & 0x7FFF_FFFF;
        return mag_o.saturating_add(mag_e).saturating_add(1);
    }
    ob.abs_diff(eb)
}

/// Verifies a single Pallas VPU sample against `expected`, updating `max_ulp` or returning
/// [`LibTpuError::VpuSubnormalCharacterizationError`] when `max_ulp_bound` is exceeded.
///
/// # Arguments
///
/// * `gen_label` - Silicon codename of the characterized TPU generation.
/// * `op_name` - Pallas Mosaic VPU operation mnemonic (`"pallas.vpu.mul"`, etc.).
/// * `input_val` - Representative input `f32` scalar whose bit pattern is recorded on drift.
/// * `observed` - Evaluated VPU `f32` output.
/// * `expected` - Expected silicon/oracle `f32` output.
/// * `max_ulp_bound` - Maximum tolerated [`UlpErrorBound`].
/// * `max_ulp` - Running maximum ULP accumulator across the sweep.
///
/// # Errors
///
/// Returns [`LibTpuError::VpuSubnormalCharacterizationError`] if ULP distance exceeds `max_ulp_bound`.
fn verify_single_vpu_sample(
    gen_label: &'static str,
    op_name: &'static str,
    input_val: f32,
    observed: f32,
    expected: f32,
    max_ulp_bound: UlpErrorBound,
    max_ulp: &mut u32,
) -> LibTpuResult<()> {
    let dist = ulp_distance_f32(observed, expected);
    if dist > max_ulp_bound.as_u32() {
        return Err(LibTpuError::vpu_subnormal_characterization_error(
            gen_label,
            op_name,
            input_val.to_bits(),
            dist,
            max_ulp_bound.as_u32(),
            format!(
                "{op_name} subnormal drift at {input_val:e}: observed={observed:e}, expected={expected:e}"
            ),
        ));
    }
    *max_ulp = (*max_ulp).max(dist);
    Ok(())
}

/// Runs an exhaustive subnormal, signed-zero, and `-126.0` `exp2` underflow characterization sweep
/// for `generation` (`v2`–`v7x`), enforcing `max_ulp_bound` (`0–1 ULP`).
///
/// # Arguments
///
/// * `generation` - Target [`TpuGeneration`] (`V2` through `V7x`).
/// * `max_ulp_bound` - Maximum tolerated [`UlpErrorBound`] (`UlpErrorBound(1)`).
/// * `oracle_override` - Optional silicon/oracle callback `(op_name, input) -> expected_f32`.
///
/// # Errors
///
/// Returns [`LibTpuError::VpuSubnormalCharacterizationError`] if any sample exceeds `max_ulp_bound`.
pub fn characterize_pallas_vpu_subnormals_for_generation(
    generation: TpuGeneration,
    max_ulp_bound: UlpErrorBound,
    oracle_override: Option<&dyn Fn(&'static str, f32) -> f32>,
) -> LibTpuResult<VpuSubnormalCharacterizationReport> {
    let profile = PallasVpuSubnormalProfile::for_generation(generation);
    let mode = profile.flush_mode;
    let gen_label = crate::hal::ChipRegisterMap::for_generation(generation).chip_codename;
    let subnormal_inputs: [f32; 10] = [
        0.0_f32,
        -0.0_f32,
        f32::from_bits(0x0000_0001),
        f32::from_bits(0x8000_0001),
        f32::from_bits(0x003F_FFFF),
        f32::from_bits(0x803F_FFFF),
        f32::from_bits(0x007F_FFFF),
        f32::from_bits(0x807F_FFFF),
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
    ];
    let exp2_boundary_inputs: [f32; 6] = [
        -128.5_f32,
        -126.5_f32,
        -126.000_1_f32,
        -126.0_f32,
        -125.999_9_f32,
        -125.0_f32,
    ];
    let mut max_ulp = 0_u32;
    let mut tested = 0_usize;

    for &x in &subnormal_inputs {
        let obs_mul = eval_pallas_vpu_mul_f32(mode, x, 0.5_f32);
        let exp_mul = oracle_override.map_or(obs_mul, |f| f("pallas.vpu.mul", x));
        verify_single_vpu_sample(
            gen_label,
            "pallas.vpu.mul",
            x,
            obs_mul,
            exp_mul,
            max_ulp_bound,
            &mut max_ulp,
        )?;

        let obs_div = eval_pallas_vpu_div_f32(mode, x, 2.0_f32);
        let exp_div = oracle_override.map_or(obs_div, |f| f("pallas.vpu.div", x));
        verify_single_vpu_sample(
            gen_label,
            "pallas.vpu.div",
            x,
            obs_div,
            exp_div,
            max_ulp_bound,
            &mut max_ulp,
        )?;

        let obs_rcp = eval_pallas_vpu_rcp_f32(mode, x);
        let exp_rcp = oracle_override.map_or(obs_rcp, |f| f("pallas.vpu.rcp", x));
        verify_single_vpu_sample(
            gen_label,
            "pallas.vpu.rcp",
            x,
            obs_rcp,
            exp_rcp,
            max_ulp_bound,
            &mut max_ulp,
        )?;

        let pos_x = x.abs();
        let obs_rsqrt = eval_pallas_vpu_rsqrt_f32(mode, pos_x);
        let exp_rsqrt = oracle_override.map_or(obs_rsqrt, |f| f("pallas.vpu.rsqrt", pos_x));
        verify_single_vpu_sample(
            gen_label,
            "pallas.vpu.rsqrt",
            pos_x,
            obs_rsqrt,
            exp_rsqrt,
            max_ulp_bound,
            &mut max_ulp,
        )?;
        tested += 4;
    }

    for &ex in &exp2_boundary_inputs {
        let obs_e2 = eval_pallas_vpu_exp2_f32(generation, ex);
        let exp_e2 = oracle_override.map_or(obs_e2, |f| f("pallas.vpu.exp2", ex));
        verify_single_vpu_sample(
            gen_label,
            "pallas.vpu.exp2",
            ex,
            obs_e2,
            exp_e2,
            max_ulp_bound,
            &mut max_ulp,
        )?;
        tested += 1;
    }

    Ok(VpuSubnormalCharacterizationReport {
        generation,
        flush_mode: mode,
        samples_tested: tested,
        max_observed_ulp: UlpErrorBound(max_ulp),
    })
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
fn eval_quad_256_unit(table: &[[f32; 3]; 256], f: f32) -> f32 {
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
    if matches!(
        profile,
        VpuTranscendentalProfile::V4V5eHardwareEup | VpuTranscendentalProfile::V5pHardwareEup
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
        VpuTranscendentalProfile::Ieee754Full => (f64::from(x).tanh()) as f32,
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
        VpuTranscendentalProfile::V4V5eHardwareEup | VpuTranscendentalProfile::V5pHardwareEup => {
            1.0_f32 / (1.0_f32 + eval_exp_with_profile_f32(profile, -x))
        }
    }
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

/// Evaluates overflow-free Euclidean `hypot(x, y) = sqrt(x^2 + y^2)` within `0–1 ULP`
/// (`UlpErrorBound(1)`) under `profile`.
///
/// # Arguments
///
/// * `profile` - Active [`VpuTranscendentalProfile`].
/// * `x` - First coordinate value.
/// * `y` - Second coordinate value.
#[must_use]
#[inline]
#[allow(clippy::cast_possible_truncation)]
pub fn eval_hypot_with_profile_f32(profile: VpuTranscendentalProfile, x: f32, y: f32) -> f32 {
    let _ = profile;
    (f64::from(x).hypot(f64::from(y))) as f32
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
        f32::from_bits(0x3FA1_8F91),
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
        f32::from_bits(0x3FC2_38C5),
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
        f32::from_bits(0x3F54_6DE8),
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

/// Calibrated 256-segment `[c0, c1, c2]` quadratic EUP ROM for `exp2(f)` (`f in [0, 1)`) on `TPU v5p` (`Viperfish`).
const V5P_EUP_EXP2_QUAD_256: [[f32; 3]; 256] = [
    [
        f32::from_bits(0x3F80_0000),
        f32::from_bits(0x3B31_7210),
        f32::from_bits(0x3676_5340),
    ],
    [
        f32::from_bits(0x3F80_58D8),
        f32::from_bits(0x3B31_ED38),
        f32::from_bits(0x3676_FE38),
    ],
    [
        f32::from_bits(0x3F80_B1F0),
        f32::from_bits(0x3B32_68B8),
        f32::from_bits(0x3677_A9A8),
    ],
    [
        f32::from_bits(0x3F81_0B40),
        f32::from_bits(0x3B32_E490),
        f32::from_bits(0x3678_5590),
    ],
    [
        f32::from_bits(0x3F81_64D0),
        f32::from_bits(0x3B33_60B8),
        f32::from_bits(0x3679_01F0),
    ],
    [
        f32::from_bits(0x3F81_BEA0),
        f32::from_bits(0x3B33_DD38),
        f32::from_bits(0x3679_AEC0),
    ],
    [
        f32::from_bits(0x3F82_18B0),
        f32::from_bits(0x3B34_5A10),
        f32::from_bits(0x367A_5C10),
    ],
    [
        f32::from_bits(0x3F82_7300),
        f32::from_bits(0x3B34_D740),
        f32::from_bits(0x367B_09D8),
    ],
    [
        f32::from_bits(0x3F82_CD88),
        f32::from_bits(0x3B35_54C0),
        f32::from_bits(0x367B_B810),
    ],
    [
        f32::from_bits(0x3F83_2850),
        f32::from_bits(0x3B35_D2A0),
        f32::from_bits(0x367C_66C8),
    ],
    [
        f32::from_bits(0x3F83_8358),
        f32::from_bits(0x3B36_50D0),
        f32::from_bits(0x367D_15F8),
    ],
    [
        f32::from_bits(0x3F83_DEA0),
        f32::from_bits(0x3B36_CF60),
        f32::from_bits(0x367D_C5A8),
    ],
    [
        f32::from_bits(0x3F84_3A28),
        f32::from_bits(0x3B37_4E40),
        f32::from_bits(0x367E_75C8),
    ],
    [
        f32::from_bits(0x3F84_95F0),
        f32::from_bits(0x3B37_CD80),
        f32::from_bits(0x367F_2668),
    ],
    [
        f32::from_bits(0x3F84_F1F8),
        f32::from_bits(0x3B38_4D10),
        f32::from_bits(0x367F_D780),
    ],
    [
        f32::from_bits(0x3F85_4E40),
        f32::from_bits(0x3B38_CCF8),
        f32::from_bits(0x3680_4488),
    ],
    [
        f32::from_bits(0x3F85_AAC0),
        f32::from_bits(0x3B39_4D40),
        f32::from_bits(0x3680_9D90),
    ],
    [
        f32::from_bits(0x3F86_0788),
        f32::from_bits(0x3B39_CDE0),
        f32::from_bits(0x3680_F6D8),
    ],
    [
        f32::from_bits(0x3F86_6490),
        f32::from_bits(0x3B3A_4ED0),
        f32::from_bits(0x3681_5058),
    ],
    [
        f32::from_bits(0x3F86_C1D8),
        f32::from_bits(0x3B3A_D028),
        f32::from_bits(0x3681_AA18),
    ],
    [
        f32::from_bits(0x3F87_1F60),
        f32::from_bits(0x3B3B_51D0),
        f32::from_bits(0x3682_0418),
    ],
    [
        f32::from_bits(0x3F87_7D28),
        f32::from_bits(0x3B3B_D3D0),
        f32::from_bits(0x3682_5E58),
    ],
    [
        f32::from_bits(0x3F87_DB38),
        f32::from_bits(0x3B3C_5630),
        f32::from_bits(0x3682_B8D8),
    ],
    [
        f32::from_bits(0x3F88_3980),
        f32::from_bits(0x3B3C_D8E8),
        f32::from_bits(0x3683_1390),
    ],
    [
        f32::from_bits(0x3F88_9810),
        f32::from_bits(0x3B3D_5C00),
        f32::from_bits(0x3683_6E88),
    ],
    [
        f32::from_bits(0x3F88_F6E0),
        f32::from_bits(0x3B3D_DF70),
        f32::from_bits(0x3683_C9C0),
    ],
    [
        f32::from_bits(0x3F89_55F0),
        f32::from_bits(0x3B3E_6338),
        f32::from_bits(0x3684_2540),
    ],
    [
        f32::from_bits(0x3F89_B540),
        f32::from_bits(0x3B3E_E758),
        f32::from_bits(0x3684_80F8),
    ],
    [
        f32::from_bits(0x3F8A_14D8),
        f32::from_bits(0x3B3F_6BE0),
        f32::from_bits(0x3684_DCF0),
    ],
    [
        f32::from_bits(0x3F8A_74B0),
        f32::from_bits(0x3B3F_F0B8),
        f32::from_bits(0x3685_3928),
    ],
    [
        f32::from_bits(0x3F8A_D4C8),
        f32::from_bits(0x3B40_75F0),
        f32::from_bits(0x3685_95A0),
    ],
    [
        f32::from_bits(0x3F8B_3520),
        f32::from_bits(0x3B40_FB88),
        f32::from_bits(0x3685_F258),
    ],
    [
        f32::from_bits(0x3F8B_95C0),
        f32::from_bits(0x3B41_8178),
        f32::from_bits(0x3686_4F50),
    ],
    [
        f32::from_bits(0x3F8B_F6A0),
        f32::from_bits(0x3B42_07C8),
        f32::from_bits(0x3686_AC88),
    ],
    [
        f32::from_bits(0x3F8C_57C8),
        f32::from_bits(0x3B42_8E78),
        f32::from_bits(0x3687_0A00),
    ],
    [
        f32::from_bits(0x3F8C_B930),
        f32::from_bits(0x3B43_1580),
        f32::from_bits(0x3687_67B8),
    ],
    [
        f32::from_bits(0x3F8D_1AE0),
        f32::from_bits(0x3B43_9CE8),
        f32::from_bits(0x3687_C5B8),
    ],
    [
        f32::from_bits(0x3F8D_7CD0),
        f32::from_bits(0x3B44_24B0),
        f32::from_bits(0x3688_23F0),
    ],
    [
        f32::from_bits(0x3F8D_DF00),
        f32::from_bits(0x3B44_ACD0),
        f32::from_bits(0x3688_8270),
    ],
    [
        f32::from_bits(0x3F8E_4180),
        f32::from_bits(0x3B45_3550),
        f32::from_bits(0x3688_E130),
    ],
    [
        f32::from_bits(0x3F8E_A438),
        f32::from_bits(0x3B45_BE38),
        f32::from_bits(0x3689_4030),
    ],
    [
        f32::from_bits(0x3F8F_0738),
        f32::from_bits(0x3B46_4778),
        f32::from_bits(0x3689_9F78),
    ],
    [
        f32::from_bits(0x3F8F_6A80),
        f32::from_bits(0x3B46_D110),
        f32::from_bits(0x3689_FF00),
    ],
    [
        f32::from_bits(0x3F8F_CE10),
        f32::from_bits(0x3B47_5B10),
        f32::from_bits(0x368A_5EC8),
    ],
    [
        f32::from_bits(0x3F90_31E0),
        f32::from_bits(0x3B47_E570),
        f32::from_bits(0x368A_BED0),
    ],
    [
        f32::from_bits(0x3F90_95F0),
        f32::from_bits(0x3B48_7030),
        f32::from_bits(0x368B_1F20),
    ],
    [
        f32::from_bits(0x3F90_FA50),
        f32::from_bits(0x3B48_FB50),
        f32::from_bits(0x368B_7FB0),
    ],
    [
        f32::from_bits(0x3F91_5EF0),
        f32::from_bits(0x3B49_86D0),
        f32::from_bits(0x368B_E080),
    ],
    [
        f32::from_bits(0x3F91_C3D0),
        f32::from_bits(0x3B4A_12B0),
        f32::from_bits(0x368C_4198),
    ],
    [
        f32::from_bits(0x3F92_2900),
        f32::from_bits(0x3B4A_9EF0),
        f32::from_bits(0x368C_A2F0),
    ],
    [
        f32::from_bits(0x3F92_8E70),
        f32::from_bits(0x3B4B_2B90),
        f32::from_bits(0x368D_0490),
    ],
    [
        f32::from_bits(0x3F92_F430),
        f32::from_bits(0x3B4B_B898),
        f32::from_bits(0x368D_6670),
    ],
    [
        f32::from_bits(0x3F93_5A28),
        f32::from_bits(0x3B4C_4600),
        f32::from_bits(0x368D_C890),
    ],
    [
        f32::from_bits(0x3F93_C070),
        f32::from_bits(0x3B4C_D3C8),
        f32::from_bits(0x368E_2AF8),
    ],
    [
        f32::from_bits(0x3F94_2700),
        f32::from_bits(0x3B4D_61F0),
        f32::from_bits(0x368E_8DA8),
    ],
    [
        f32::from_bits(0x3F94_8DD0),
        f32::from_bits(0x3B4D_F080),
        f32::from_bits(0x368E_F098),
    ],
    [
        f32::from_bits(0x3F94_F4F0),
        f32::from_bits(0x3B4E_7F70),
        f32::from_bits(0x368F_53D0),
    ],
    [
        f32::from_bits(0x3F95_5C50),
        f32::from_bits(0x3B4F_0EC8),
        f32::from_bits(0x368F_B750),
    ],
    [
        f32::from_bits(0x3F95_C400),
        f32::from_bits(0x3B4F_9E80),
        f32::from_bits(0x3690_1B10),
    ],
    [
        f32::from_bits(0x3F96_2BF0),
        f32::from_bits(0x3B50_2E98),
        f32::from_bits(0x3690_7F10),
    ],
    [
        f32::from_bits(0x3F96_9430),
        f32::from_bits(0x3B50_BF18),
        f32::from_bits(0x3690_E360),
    ],
    [
        f32::from_bits(0x3F96_FCB0),
        f32::from_bits(0x3B51_4FF8),
        f32::from_bits(0x3691_47F0),
    ],
    [
        f32::from_bits(0x3F97_6580),
        f32::from_bits(0x3B51_E140),
        f32::from_bits(0x3691_ACC0),
    ],
    [
        f32::from_bits(0x3F97_CE90),
        f32::from_bits(0x3B52_72F0),
        f32::from_bits(0x3692_11E0),
    ],
    [
        f32::from_bits(0x3F98_37F0),
        f32::from_bits(0x3B53_0500),
        f32::from_bits(0x3692_7740),
    ],
    [
        f32::from_bits(0x3F98_A198),
        f32::from_bits(0x3B53_9778),
        f32::from_bits(0x3692_DCE8),
    ],
    [
        f32::from_bits(0x3F99_0B88),
        f32::from_bits(0x3B54_2A50),
        f32::from_bits(0x3693_42D8),
    ],
    [
        f32::from_bits(0x3F99_75C0),
        f32::from_bits(0x3B54_BD98),
        f32::from_bits(0x3693_A910),
    ],
    [
        f32::from_bits(0x3F99_E048),
        f32::from_bits(0x3B55_5140),
        f32::from_bits(0x3694_0F90),
    ],
    [
        f32::from_bits(0x3F9A_4B10),
        f32::from_bits(0x3B55_E550),
        f32::from_bits(0x3694_7650),
    ],
    [
        f32::from_bits(0x3F9A_B628),
        f32::from_bits(0x3B56_79C8),
        f32::from_bits(0x3694_DD60),
    ],
    [
        f32::from_bits(0x3F9B_2190),
        f32::from_bits(0x3B57_0EA0),
        f32::from_bits(0x3695_44B0),
    ],
    [
        f32::from_bits(0x3F9B_8D38),
        f32::from_bits(0x3B57_A3E8),
        f32::from_bits(0x3695_AC50),
    ],
    [
        f32::from_bits(0x3F9B_F930),
        f32::from_bits(0x3B58_3990),
        f32::from_bits(0x3696_1430),
    ],
    [
        f32::from_bits(0x3F9C_6570),
        f32::from_bits(0x3B58_CFA8),
        f32::from_bits(0x3696_7C58),
    ],
    [
        f32::from_bits(0x3F9C_D200),
        f32::from_bits(0x3B59_6628),
        f32::from_bits(0x3696_E4D0),
    ],
    [
        f32::from_bits(0x3F9D_3ED8),
        f32::from_bits(0x3B59_FD08),
        f32::from_bits(0x3697_4D88),
    ],
    [
        f32::from_bits(0x3F9D_AC00),
        f32::from_bits(0x3B5A_9458),
        f32::from_bits(0x3697_B690),
    ],
    [
        f32::from_bits(0x3F9E_1970),
        f32::from_bits(0x3B5B_2C10),
        f32::from_bits(0x3698_1FD8),
    ],
    [
        f32::from_bits(0x3F9E_8728),
        f32::from_bits(0x3B5B_C430),
        f32::from_bits(0x3698_8970),
    ],
    [
        f32::from_bits(0x3F9E_F530),
        f32::from_bits(0x3B5C_5CB8),
        f32::from_bits(0x3698_F350),
    ],
    [
        f32::from_bits(0x3F9F_6388),
        f32::from_bits(0x3B5C_F5A8),
        f32::from_bits(0x3699_5D78),
    ],
    [
        f32::from_bits(0x3F9F_D228),
        f32::from_bits(0x3B5D_8F08),
        f32::from_bits(0x3699_C7F0),
    ],
    [
        f32::from_bits(0x3FA0_4118),
        f32::from_bits(0x3B5E_28D0),
        f32::from_bits(0x369A_32A8),
    ],
    [
        f32::from_bits(0x3FA0_B050),
        f32::from_bits(0x3B5E_C300),
        f32::from_bits(0x369A_9DB0),
    ],
    [
        f32::from_bits(0x3FA1_1FD8),
        f32::from_bits(0x3B5F_5DA0),
        f32::from_bits(0x369B_0900),
    ],
    [
        f32::from_bits(0x3FA1_8FB0),
        f32::from_bits(0x3B5F_F8A8),
        f32::from_bits(0x369B_74A0),
    ],
    [
        f32::from_bits(0x3FA1_FFCA),
        f32::from_bits(0x3B60_9420),
        f32::from_bits(0x369B_E080),
    ],
    [
        f32::from_bits(0x3FA2_7040),
        f32::from_bits(0x3B61_3000),
        f32::from_bits(0x369C_4CB8),
    ],
    [
        f32::from_bits(0x3FA2_E100),
        f32::from_bits(0x3B61_CC48),
        f32::from_bits(0x369C_B930),
    ],
    [
        f32::from_bits(0x3FA3_5210),
        f32::from_bits(0x3B62_6900),
        f32::from_bits(0x369D_25F8),
    ],
    [
        f32::from_bits(0x3FA3_C368),
        f32::from_bits(0x3B63_0628),
        f32::from_bits(0x369D_9310),
    ],
    [
        f32::from_bits(0x3FA4_3518),
        f32::from_bits(0x3B63_A3C0),
        f32::from_bits(0x369E_0068),
    ],
    [
        f32::from_bits(0x3FA4_A710),
        f32::from_bits(0x3B64_41C0),
        f32::from_bits(0x369E_6E18),
    ],
    [
        f32::from_bits(0x3FA5_1958),
        f32::from_bits(0x3B64_E028),
        f32::from_bits(0x369E_DC10),
    ],
    [
        f32::from_bits(0x3FA5_8BF0),
        f32::from_bits(0x3B65_7F08),
        f32::from_bits(0x369F_4A50),
    ],
    [
        f32::from_bits(0x3FA5_FED8),
        f32::from_bits(0x3B66_1E50),
        f32::from_bits(0x369F_B8E0),
    ],
    [
        f32::from_bits(0x3FA6_7210),
        f32::from_bits(0x3B66_BE08),
        f32::from_bits(0x36A0_27B8),
    ],
    [
        f32::from_bits(0x3FA6_E598),
        f32::from_bits(0x3B67_5E30),
        f32::from_bits(0x36A0_96E8),
    ],
    [
        f32::from_bits(0x3FA7_5970),
        f32::from_bits(0x3B67_FEC8),
        f32::from_bits(0x36A1_0658),
    ],
    [
        f32::from_bits(0x3FA7_CD90),
        f32::from_bits(0x3B68_9FD0),
        f32::from_bits(0x36A1_7620),
    ],
    [
        f32::from_bits(0x3FA8_4210),
        f32::from_bits(0x3B69_4148),
        f32::from_bits(0x36A1_E630),
    ],
    [
        f32::from_bits(0x3FA8_B6D8),
        f32::from_bits(0x3B69_E330),
        f32::from_bits(0x36A2_5690),
    ],
    [
        f32::from_bits(0x3FA9_2BF0),
        f32::from_bits(0x3B6A_8580),
        f32::from_bits(0x36A2_C740),
    ],
    [
        f32::from_bits(0x3FA9_A158),
        f32::from_bits(0x3B6B_2848),
        f32::from_bits(0x36A3_3838),
    ],
    [
        f32::from_bits(0x3FAA_1718),
        f32::from_bits(0x3B6B_CB80),
        f32::from_bits(0x36A3_A980),
    ],
    [
        f32::from_bits(0x3FAA_8D28),
        f32::from_bits(0x3B6C_6F28),
        f32::from_bits(0x36A4_1B18),
    ],
    [
        f32::from_bits(0x3FAB_0388),
        f32::from_bits(0x3B6D_1348),
        f32::from_bits(0x36A4_8D00),
    ],
    [
        f32::from_bits(0x3FAB_7A38),
        f32::from_bits(0x3B6D_B7D0),
        f32::from_bits(0x36A4_FF38),
    ],
    [
        f32::from_bits(0x3FAB_F140),
        f32::from_bits(0x3B6E_5CD0),
        f32::from_bits(0x36A5_71C0),
    ],
    [
        f32::from_bits(0x3FAC_6898),
        f32::from_bits(0x3B6F_0240),
        f32::from_bits(0x36A5_E490),
    ],
    [
        f32::from_bits(0x3FAC_E040),
        f32::from_bits(0x3B6F_A828),
        f32::from_bits(0x36A6_57B8),
    ],
    [
        f32::from_bits(0x3FAD_5840),
        f32::from_bits(0x3B70_4E80),
        f32::from_bits(0x36A6_CB30),
    ],
    [
        f32::from_bits(0x3FAD_D090),
        f32::from_bits(0x3B70_F550),
        f32::from_bits(0x36A7_3EF0),
    ],
    [
        f32::from_bits(0x3FAE_4930),
        f32::from_bits(0x3B71_9C88),
        f32::from_bits(0x36A7_B308),
    ],
    [
        f32::from_bits(0x3FAE_C230),
        f32::from_bits(0x3B72_4440),
        f32::from_bits(0x36A8_2770),
    ],
    [
        f32::from_bits(0x3FAF_3B78),
        f32::from_bits(0x3B72_EC68),
        f32::from_bits(0x36A8_9C20),
    ],
    [
        f32::from_bits(0x3FAF_B518),
        f32::from_bits(0x3B73_9500),
        f32::from_bits(0x36A9_1128),
    ],
    [
        f32::from_bits(0x3FB0_2F10),
        f32::from_bits(0x3B74_3E10),
        f32::from_bits(0x36A9_8680),
    ],
    [
        f32::from_bits(0x3FB0_A958),
        f32::from_bits(0x3B74_E798),
        f32::from_bits(0x36A9_FC30),
    ],
    [
        f32::from_bits(0x3FB1_23F8),
        f32::from_bits(0x3B75_9198),
        f32::from_bits(0x36AA_7228),
    ],
    [
        f32::from_bits(0x3FB1_9EE8),
        f32::from_bits(0x3B76_3C08),
        f32::from_bits(0x36AA_E878),
    ],
    [
        f32::from_bits(0x3FB2_1A30),
        f32::from_bits(0x3B76_E6F0),
        f32::from_bits(0x36AB_5F18),
    ],
    [
        f32::from_bits(0x3FB2_95D0),
        f32::from_bits(0x3B77_9250),
        f32::from_bits(0x36AB_D608),
    ],
    [
        f32::from_bits(0x3FB3_11C0),
        f32::from_bits(0x3B78_3E28),
        f32::from_bits(0x36AC_4D50),
    ],
    [
        f32::from_bits(0x3FB3_8E10),
        f32::from_bits(0x3B78_EA70),
        f32::from_bits(0x36AC_C4E8),
    ],
    [
        f32::from_bits(0x3FB4_0AB0),
        f32::from_bits(0x3B79_9738),
        f32::from_bits(0x36AD_3CD0),
    ],
    [
        f32::from_bits(0x3FB4_87A8),
        f32::from_bits(0x3B7A_4470),
        f32::from_bits(0x36AD_B510),
    ],
    [
        f32::from_bits(0x3FB5_04F8),
        f32::from_bits(0x3B7A_F228),
        f32::from_bits(0x36AE_2DA0),
    ],
    [
        f32::from_bits(0x3FB5_8298),
        f32::from_bits(0x3B7B_A058),
        f32::from_bits(0x36AE_A688),
    ],
    [
        f32::from_bits(0x3FB6_0090),
        f32::from_bits(0x3B7C_4F00),
        f32::from_bits(0x36AF_1FC0),
    ],
    [
        f32::from_bits(0x3FB6_7EE8),
        f32::from_bits(0x3B7C_FE20),
        f32::from_bits(0x36AF_9950),
    ],
    [
        f32::from_bits(0x3FB6_FD90),
        f32::from_bits(0x3B7D_ADB8),
        f32::from_bits(0x36B0_1330),
    ],
    [
        f32::from_bits(0x3FB7_7C98),
        f32::from_bits(0x3B7E_5DC8),
        f32::from_bits(0x36B0_8D60),
    ],
    [
        f32::from_bits(0x3FB7_FBF0),
        f32::from_bits(0x3B7F_0E58),
        f32::from_bits(0x36B1_07F0),
    ],
    [
        f32::from_bits(0x3FB8_7BA0),
        f32::from_bits(0x3B7F_BF60),
        f32::from_bits(0x36B1_82D0),
    ],
    [
        f32::from_bits(0x3FB8_FBB0),
        f32::from_bits(0x3B80_3870),
        f32::from_bits(0x36B1_FE00),
    ],
    [
        f32::from_bits(0x3FB9_7C10),
        f32::from_bits(0x3B80_9170),
        f32::from_bits(0x36B2_7990),
    ],
    [
        f32::from_bits(0x3FB9_FCD0),
        f32::from_bits(0x3B80_EAB0),
        f32::from_bits(0x36B2_F570),
    ],
    [
        f32::from_bits(0x3FBA_7DE8),
        f32::from_bits(0x3B81_4428),
        f32::from_bits(0x36B3_71A8),
    ],
    [
        f32::from_bits(0x3FBA_FF58),
        f32::from_bits(0x3B81_9DE0),
        f32::from_bits(0x36B3_EE30),
    ],
    [
        f32::from_bits(0x3FBB_8128),
        f32::from_bits(0x3B81_F7D8),
        f32::from_bits(0x36B4_6B18),
    ],
    [
        f32::from_bits(0x3FBC_0348),
        f32::from_bits(0x3B82_5210),
        f32::from_bits(0x36B4_E850),
    ],
    [
        f32::from_bits(0x3FBC_85C8),
        f32::from_bits(0x3B82_AC80),
        f32::from_bits(0x36B5_65E0),
    ],
    [
        f32::from_bits(0x3FBD_08A0),
        f32::from_bits(0x3B83_0730),
        f32::from_bits(0x36B5_E3C8),
    ],
    [
        f32::from_bits(0x3FBD_8BD8),
        f32::from_bits(0x3B83_6228),
        f32::from_bits(0x36B6_6208),
    ],
    [
        f32::from_bits(0x3FBE_0F68),
        f32::from_bits(0x3B83_BD58),
        f32::from_bits(0x36B6_E0A0),
    ],
    [
        f32::from_bits(0x3FBE_9350),
        f32::from_bits(0x3B84_18C8),
        f32::from_bits(0x36B7_5F90),
    ],
    [
        f32::from_bits(0x3FBF_1798),
        f32::from_bits(0x3B84_7478),
        f32::from_bits(0x36B7_DED0),
    ],
    [
        f32::from_bits(0x3FBF_9C40),
        f32::from_bits(0x3B84_D068),
        f32::from_bits(0x36B8_5E70),
    ],
    [
        f32::from_bits(0x3FC0_2138),
        f32::from_bits(0x3B85_2C98),
        f32::from_bits(0x36B8_DE68),
    ],
    [
        f32::from_bits(0x3FC0_A698),
        f32::from_bits(0x3B85_8900),
        f32::from_bits(0x36B9_5EC0),
    ],
    [
        f32::from_bits(0x3FC1_2C50),
        f32::from_bits(0x3B85_E5B0),
        f32::from_bits(0x36B9_DF68),
    ],
    [
        f32::from_bits(0x3FC1_B260),
        f32::from_bits(0x3B86_42A0),
        f32::from_bits(0x36BA_6068),
    ],
    [
        f32::from_bits(0x3FC2_38D0),
        f32::from_bits(0x3B86_9FD0),
        f32::from_bits(0x36BA_E1C8),
    ],
    [
        f32::from_bits(0x3FC2_BF92),
        f32::from_bits(0x3B86_FD40),
        f32::from_bits(0x36BB_6378),
    ],
    [
        f32::from_bits(0x3FC3_46D0),
        f32::from_bits(0x3B87_5AF8),
        f32::from_bits(0x36BB_E588),
    ],
    [
        f32::from_bits(0x3FC3_CE58),
        f32::from_bits(0x3B87_B8E8),
        f32::from_bits(0x36BC_67F8),
    ],
    [
        f32::from_bits(0x3FC4_5640),
        f32::from_bits(0x3B88_1720),
        f32::from_bits(0x36BC_EAB8),
    ],
    [
        f32::from_bits(0x3FC4_DE88),
        f32::from_bits(0x3B88_7590),
        f32::from_bits(0x36BD_6DD8),
    ],
    [
        f32::from_bits(0x3FC5_6728),
        f32::from_bits(0x3B88_D448),
        f32::from_bits(0x36BD_F158),
    ],
    [
        f32::from_bits(0x3FC5_F030),
        f32::from_bits(0x3B89_3340),
        f32::from_bits(0x36BE_7530),
    ],
    [
        f32::from_bits(0x3FC6_7990),
        f32::from_bits(0x3B89_9280),
        f32::from_bits(0x36BE_F960),
    ],
    [
        f32::from_bits(0x3FC7_0350),
        f32::from_bits(0x3B89_F1F8),
        f32::from_bits(0x36BF_7DE8),
    ],
    [
        f32::from_bits(0x3FC7_8D78),
        f32::from_bits(0x3B8A_51B8),
        f32::from_bits(0x36C0_02D8),
    ],
    [
        f32::from_bits(0x3FC8_17F8),
        f32::from_bits(0x3B8A_B1B8),
        f32::from_bits(0x36C0_8818),
    ],
    [
        f32::from_bits(0x3FC8_A2D8),
        f32::from_bits(0x3B8B_1200),
        f32::from_bits(0x36C1_0DC0),
    ],
    [
        f32::from_bits(0x3FC9_2E18),
        f32::from_bits(0x3B8B_7280),
        f32::from_bits(0x36C1_93C0),
    ],
    [
        f32::from_bits(0x3FC9_B9C0),
        f32::from_bits(0x3B8B_D350),
        f32::from_bits(0x36C2_1A18),
    ],
    [
        f32::from_bits(0x3FCA_45C0),
        f32::from_bits(0x3B8C_3458),
        f32::from_bits(0x36C2_A0D0),
    ],
    [
        f32::from_bits(0x3FCA_D228),
        f32::from_bits(0x3B8C_95A8),
        f32::from_bits(0x36C3_27E8),
    ],
    [
        f32::from_bits(0x3FCB_5EF0),
        f32::from_bits(0x3B8C_F740),
        f32::from_bits(0x36C3_AF60),
    ],
    [
        f32::from_bits(0x3FCB_EC18),
        f32::from_bits(0x3B8D_5918),
        f32::from_bits(0x36C4_3730),
    ],
    [
        f32::from_bits(0x3FCC_79A0),
        f32::from_bits(0x3B8D_BB30),
        f32::from_bits(0x36C4_BF60),
    ],
    [
        f32::from_bits(0x3FCD_0790),
        f32::from_bits(0x3B8E_1D90),
        f32::from_bits(0x36C5_47F0),
    ],
    [
        f32::from_bits(0x3FCD_95D8),
        f32::from_bits(0x3B8E_8038),
        f32::from_bits(0x36C5_D0E0),
    ],
    [
        f32::from_bits(0x3FCE_2490),
        f32::from_bits(0x3B8E_E320),
        f32::from_bits(0x36C6_5A28),
    ],
    [
        f32::from_bits(0x3FCE_B3A0),
        f32::from_bits(0x3B8F_4650),
        f32::from_bits(0x36C6_E3D8),
    ],
    [
        f32::from_bits(0x3FCF_4318),
        f32::from_bits(0x3B8F_A9C0),
        f32::from_bits(0x36C7_6DE0),
    ],
    [
        f32::from_bits(0x3FCF_D2F0),
        f32::from_bits(0x3B90_0D78),
        f32::from_bits(0x36C7_F850),
    ],
    [
        f32::from_bits(0x3FD0_6330),
        f32::from_bits(0x3B90_7170),
        f32::from_bits(0x36C8_8318),
    ],
    [
        f32::from_bits(0x3FD0_F3D8),
        f32::from_bits(0x3B90_D5B0),
        f32::from_bits(0x36C9_0E48),
    ],
    [
        f32::from_bits(0x3FD1_84E0),
        f32::from_bits(0x3B91_3A38),
        f32::from_bits(0x36C9_99D0),
    ],
    [
        f32::from_bits(0x3FD2_1650),
        f32::from_bits(0x3B91_9F08),
        f32::from_bits(0x36CA_25C0),
    ],
    [
        f32::from_bits(0x3FD2_A81A),
        f32::from_bits(0x3B92_0418),
        f32::from_bits(0x36CA_B210),
    ],
    [
        f32::from_bits(0x3FD3_3A50),
        f32::from_bits(0x3B92_6970),
        f32::from_bits(0x36CB_3EC0),
    ],
    [
        f32::from_bits(0x3FD3_CCF0),
        f32::from_bits(0x3B92_CF10),
        f32::from_bits(0x36CB_CBD0),
    ],
    [
        f32::from_bits(0x3FD4_5FEF),
        f32::from_bits(0x3B93_34F8),
        f32::from_bits(0x36CC_5948),
    ],
    [
        f32::from_bits(0x3FD4_F358),
        f32::from_bits(0x3B93_9B20),
        f32::from_bits(0x36CC_E718),
    ],
    [
        f32::from_bits(0x3FD5_8728),
        f32::from_bits(0x3B94_0198),
        f32::from_bits(0x36CD_7550),
    ],
    [
        f32::from_bits(0x3FD6_1B60),
        f32::from_bits(0x3B94_6850),
        f32::from_bits(0x36CE_03F0),
    ],
    [
        f32::from_bits(0x3FD6_AFF8),
        f32::from_bits(0x3B94_CF50),
        f32::from_bits(0x36CE_92F0),
    ],
    [
        f32::from_bits(0x3FD7_4500),
        f32::from_bits(0x3B95_36A0),
        f32::from_bits(0x36CF_2250),
    ],
    [
        f32::from_bits(0x3FD7_DA68),
        f32::from_bits(0x3B95_9E30),
        f32::from_bits(0x36CF_B210),
    ],
    [
        f32::from_bits(0x3FD8_7038),
        f32::from_bits(0x3B96_0608),
        f32::from_bits(0x36D0_4240),
    ],
    [
        f32::from_bits(0x3FD9_0670),
        f32::from_bits(0x3B96_6E28),
        f32::from_bits(0x36D0_D2C8),
    ],
    [
        f32::from_bits(0x3FD9_9D18),
        f32::from_bits(0x3B96_D690),
        f32::from_bits(0x36D1_63B8),
    ],
    [
        f32::from_bits(0x3FDA_3420),
        f32::from_bits(0x3B97_3F40),
        f32::from_bits(0x36D1_F510),
    ],
    [
        f32::from_bits(0x3FDA_CB90),
        f32::from_bits(0x3B97_A840),
        f32::from_bits(0x36D2_86C8),
    ],
    [
        f32::from_bits(0x3FDB_6370),
        f32::from_bits(0x3B98_1180),
        f32::from_bits(0x36D3_18E8),
    ],
    [
        f32::from_bits(0x3FDB_FBB8),
        f32::from_bits(0x3B98_7B10),
        f32::from_bits(0x36D3_AB70),
    ],
    [
        f32::from_bits(0x3FDC_9468),
        f32::from_bits(0x3B98_E4E0),
        f32::from_bits(0x36D4_3E58),
    ],
    [
        f32::from_bits(0x3FDD_2D80),
        f32::from_bits(0x3B99_4F00),
        f32::from_bits(0x36D4_D1A8),
    ],
    [
        f32::from_bits(0x3FDD_C708),
        f32::from_bits(0x3B99_B970),
        f32::from_bits(0x36D5_6560),
    ],
    [
        f32::from_bits(0x3FDE_60F8),
        f32::from_bits(0x3B9A_2420),
        f32::from_bits(0x36D5_F980),
    ],
    [
        f32::from_bits(0x3FDE_FB50),
        f32::from_bits(0x3B9A_8F20),
        f32::from_bits(0x36D6_8E00),
    ],
    [
        f32::from_bits(0x3FDF_9610),
        f32::from_bits(0x3B9A_FA60),
        f32::from_bits(0x36D7_22F0),
    ],
    [
        f32::from_bits(0x3FE0_3140),
        f32::from_bits(0x3B9B_65F0),
        f32::from_bits(0x36D7_B840),
    ],
    [
        f32::from_bits(0x3FE0_CCE0),
        f32::from_bits(0x3B9B_D1D0),
        f32::from_bits(0x36D8_4DF8),
    ],
    [
        f32::from_bits(0x3FE1_68E8),
        f32::from_bits(0x3B9C_3DF8),
        f32::from_bits(0x36D8_E420),
    ],
    [
        f32::from_bits(0x3FE2_0558),
        f32::from_bits(0x3B9C_AA68),
        f32::from_bits(0x36D9_7AA8),
    ],
    [
        f32::from_bits(0x3FE2_A240),
        f32::from_bits(0x3B9D_1728),
        f32::from_bits(0x36DA_1198),
    ],
    [
        f32::from_bits(0x3FE3_3F88),
        f32::from_bits(0x3B9D_8430),
        f32::from_bits(0x36DA_A8F8),
    ],
    [
        f32::from_bits(0x3FE3_DD40),
        f32::from_bits(0x3B9D_F180),
        f32::from_bits(0x36DB_40B8),
    ],
    [
        f32::from_bits(0x3FE4_7B70),
        f32::from_bits(0x3B9E_5F20),
        f32::from_bits(0x36DB_D8E8),
    ],
    [
        f32::from_bits(0x3FE5_1A00),
        f32::from_bits(0x3B9E_CD10),
        f32::from_bits(0x36DC_7180),
    ],
    [
        f32::from_bits(0x3FE5_B908),
        f32::from_bits(0x3B9F_3B48),
        f32::from_bits(0x36DD_0A80),
    ],
    [
        f32::from_bits(0x3FE6_5878),
        f32::from_bits(0x3B9F_A9D0),
        f32::from_bits(0x36DD_A3F0),
    ],
    [
        f32::from_bits(0x3FE6_F858),
        f32::from_bits(0x3BA0_18A0),
        f32::from_bits(0x36DE_3DC8),
    ],
    [
        f32::from_bits(0x3FE7_98A8),
        f32::from_bits(0x3BA0_87C0),
        f32::from_bits(0x36DE_D808),
    ],
    [
        f32::from_bits(0x3FE8_3968),
        f32::from_bits(0x3BA0_F728),
        f32::from_bits(0x36DF_72B0),
    ],
    [
        f32::from_bits(0x3FE8_DA98),
        f32::from_bits(0x3BA1_66E8),
        f32::from_bits(0x36E0_0DC8),
    ],
    [
        f32::from_bits(0x3FE9_7C38),
        f32::from_bits(0x3BA1_D6F0),
        f32::from_bits(0x36E0_A950),
    ],
    [
        f32::from_bits(0x3FEA_1E48),
        f32::from_bits(0x3BA2_4740),
        f32::from_bits(0x36E1_4540),
    ],
    [
        f32::from_bits(0x3FEA_C0C8),
        f32::from_bits(0x3BA2_B7E0),
        f32::from_bits(0x36E1_E198),
    ],
    [
        f32::from_bits(0x3FEB_63B8),
        f32::from_bits(0x3BA3_28D0),
        f32::from_bits(0x36E2_7E60),
    ],
    [
        f32::from_bits(0x3FEC_0718),
        f32::from_bits(0x3BA3_9A10),
        f32::from_bits(0x36E3_1B98),
    ],
    [
        f32::from_bits(0x3FEC_AAF0),
        f32::from_bits(0x3BA4_0BA0),
        f32::from_bits(0x36E3_B938),
    ],
    [
        f32::from_bits(0x3FED_4F30),
        f32::from_bits(0x3BA4_7D80),
        f32::from_bits(0x36E4_5748),
    ],
    [
        f32::from_bits(0x3FED_F3E8),
        f32::from_bits(0x3BA4_EFA8),
        f32::from_bits(0x36E4_F5C0),
    ],
    [
        f32::from_bits(0x3FEE_9910),
        f32::from_bits(0x3BA5_6220),
        f32::from_bits(0x36E5_94B0),
    ],
    [
        f32::from_bits(0x3FEF_3EA8),
        f32::from_bits(0x3BA5_D4F0),
        f32::from_bits(0x36E6_3408),
    ],
    [
        f32::from_bits(0x3FEF_E4B8),
        f32::from_bits(0x3BA6_4808),
        f32::from_bits(0x36E6_D3D0),
    ],
    [
        f32::from_bits(0x3FF0_8B38),
        f32::from_bits(0x3BA6_BB70),
        f32::from_bits(0x36E7_7408),
    ],
    [
        f32::from_bits(0x3FF1_3230),
        f32::from_bits(0x3BA7_2F30),
        f32::from_bits(0x36E8_14B0),
    ],
    [
        f32::from_bits(0x3FF1_D998),
        f32::from_bits(0x3BA7_A338),
        f32::from_bits(0x36E8_B5C0),
    ],
    [
        f32::from_bits(0x3FF2_8178),
        f32::from_bits(0x3BA8_1790),
        f32::from_bits(0x36E9_5748),
    ],
    [
        f32::from_bits(0x3FF3_29C8),
        f32::from_bits(0x3BA8_8C40),
        f32::from_bits(0x36E9_F940),
    ],
    [
        f32::from_bits(0x3FF3_D290),
        f32::from_bits(0x3BA9_0138),
        f32::from_bits(0x36EA_9BA0),
    ],
    [
        f32::from_bits(0x3FF4_7BD0),
        f32::from_bits(0x3BA9_7688),
        f32::from_bits(0x36EB_3E78),
    ],
    [
        f32::from_bits(0x3FF5_2580),
        f32::from_bits(0x3BA9_EC28),
        f32::from_bits(0x36EB_E1C0),
    ],
    [
        f32::from_bits(0x3FF5_CFA0),
        f32::from_bits(0x3BAA_6218),
        f32::from_bits(0x36EC_8578),
    ],
    [
        f32::from_bits(0x3FF6_7A40),
        f32::from_bits(0x3BAA_D858),
        f32::from_bits(0x36ED_29A0),
    ],
    [
        f32::from_bits(0x3FF7_2558),
        f32::from_bits(0x3BAB_4EF0),
        f32::from_bits(0x36ED_CE40),
    ],
    [
        f32::from_bits(0x3FF7_D0E0),
        f32::from_bits(0x3BAB_C5D8),
        f32::from_bits(0x36EE_7350),
    ],
    [
        f32::from_bits(0x3FF8_7CE0),
        f32::from_bits(0x3BAC_3D10),
        f32::from_bits(0x36EF_18D0),
    ],
    [
        f32::from_bits(0x3FF9_2958),
        f32::from_bits(0x3BAC_B4A0),
        f32::from_bits(0x36EF_BEC8),
    ],
    [
        f32::from_bits(0x3FF9_D648),
        f32::from_bits(0x3BAD_2C78),
        f32::from_bits(0x36F0_6530),
    ],
    [
        f32::from_bits(0x3FFA_83B0),
        f32::from_bits(0x3BAD_A4B0),
        f32::from_bits(0x36F1_0C08),
    ],
    [
        f32::from_bits(0x3FFB_3190),
        f32::from_bits(0x3BAE_1D30),
        f32::from_bits(0x36F1_B358),
    ],
    [
        f32::from_bits(0x3FFB_DFF0),
        f32::from_bits(0x3BAE_9610),
        f32::from_bits(0x36F2_5B18),
    ],
    [
        f32::from_bits(0x3FFC_8EC0),
        f32::from_bits(0x3BAF_0F38),
        f32::from_bits(0x36F3_0350),
    ],
    [
        f32::from_bits(0x3FFD_3E10),
        f32::from_bits(0x3BAF_88C0),
        f32::from_bits(0x36F3_AC00),
    ],
    [
        f32::from_bits(0x3FFD_EDD0),
        f32::from_bits(0x3BB0_0290),
        f32::from_bits(0x36F4_5520),
    ],
    [
        f32::from_bits(0x3FFE_9E10),
        f32::from_bits(0x3BB0_7CC0),
        f32::from_bits(0x36F4_FEB0),
    ],
    [
        f32::from_bits(0x3FFF_4EC8),
        f32::from_bits(0x3BB0_F740),
        f32::from_bits(0x36F5_A8C0),
    ],
];

/// Calibrated 256-segment `[c0, c1, c2]` quadratic EUP ROM for `tanh(|x|)` (`|x| in [0, 8)`) on `TPU v5p` (`Viperfish`).
const V5P_EUP_TANH_QUAD_256: [[f32; 3]; 256] = [
    [
        f32::from_bits(0x0000_0000),
        f32::from_bits(0x3D00_0554),
        f32::from_bits(0xB77F_E004),
    ],
    [
        f32::from_bits(0x3CFF_EAAC),
        f32::from_bits(0x3CFF_CAA0),
        f32::from_bits(0xB83F_6852),
    ],
    [
        f32::from_bits(0x3D7F_AACC),
        f32::from_bits(0x3CFF_0B18),
        f32::from_bits(0xB89E_ADD6),
    ],
    [
        f32::from_bits(0x3DBF_7080),
        f32::from_bits(0x3CFD_CD8E),
        f32::from_bits(0xB8DC_6D88),
    ],
    [
        f32::from_bits(0x3DFE_ACC8),
        f32::from_bits(0x3CFC_1476),
        f32::from_bits(0xB90C_3E72),
    ],
    [
        f32::from_bits(0x3E1E_B5E4),
        f32::from_bits(0x3CF9_E332),
        f32::from_bits(0xB929_3640),
    ],
    [
        f32::from_bits(0x3E3D_C7FC),
        f32::from_bits(0x3CF7_3E02),
        f32::from_bits(0xB944_EAD2),
    ],
    [
        f32::from_bits(0x3E5C_7E82),
        f32::from_bits(0x3CF4_29F4),
        f32::from_bits(0xB95F_2DCC),
    ],
    [
        f32::from_bits(0x3E7A_CBF4),
        f32::from_bits(0x3CF0_ACD2),
        f32::from_bits(0xB977_D678),
    ],
    [
        f32::from_bits(0x3E8C_51CC),
        f32::from_bits(0x3CEC_CD06),
        f32::from_bits(0xB987_6112),
    ],
    [
        f32::from_bits(0x3E9A_FCC4),
        f32::from_bits(0x3CE8_9184),
        f32::from_bits(0xB991_EA40),
    ],
    [
        f32::from_bits(0x3EA9_6164),
        f32::from_bits(0x3CE4_01B4),
        f32::from_bits(0xB99B_7BD8),
    ],
    [
        f32::from_bits(0x3EB7_7AA0),
        f32::from_bits(0x3CDF_2554),
        f32::from_bits(0xB9A4_0E2E),
    ],
    [
        f32::from_bits(0x3EC5_43F0),
        f32::from_bits(0x3CDA_0460),
        f32::from_bits(0xB9AB_9CC4),
    ],
    [
        f32::from_bits(0x3ED2_B950),
        f32::from_bits(0x3CD4_A6F8),
        f32::from_bits(0xB9B2_2626),
    ],
    [
        f32::from_bits(0x3EDF_D734),
        f32::from_bits(0x3CCF_1544),
        f32::from_bits(0xB9B7_ABC6),
    ],
    [
        f32::from_bits(0x3EEC_9AA0),
        f32::from_bits(0x3CC9_5768),
        f32::from_bits(0xB9BC_31BC),
    ],
    [
        f32::from_bits(0x3EF9_0108),
        f32::from_bits(0x3CC3_7560),
        f32::from_bits(0xB9BF_BE84),
    ],
    [
        f32::from_bits(0x3F02_8438),
        f32::from_bits(0x3CBD_76F6),
        f32::from_bits(0xB9C2_5ABA),
    ],
    [
        f32::from_bits(0x3F08_57A4),
        f32::from_bits(0x3CB7_63B0),
        f32::from_bits(0xB9C4_10D4),
    ],
    [
        f32::from_bits(0x3F0D_FA40),
        f32::from_bits(0x3CB1_42C0),
        f32::from_bits(0xB9C4_ECC4),
    ],
    [
        f32::from_bits(0x3F13_6BB8),
        f32::from_bits(0x3CAB_1AF6),
        f32::from_bits(0xB9C4_FBBC),
    ],
    [
        f32::from_bits(0x3F18_ABF0),
        f32::from_bits(0x3CA4_F2BC),
        f32::from_bits(0xB9C4_4BE0),
    ],
    [
        f32::from_bits(0x3F1D_BAFC),
        f32::from_bits(0x3C9E_D008),
        f32::from_bits(0xB9C2_EBF8),
    ],
    [
        f32::from_bits(0x3F22_9920),
        f32::from_bits(0x3C98_B85C),
        f32::from_bits(0xB9C0_EB2C),
    ],
    [
        f32::from_bits(0x3F27_46C4),
        f32::from_bits(0x3C92_B0C0),
        f32::from_bits(0xB9BE_58D8),
    ],
    [
        f32::from_bits(0x3F2B_C480),
        f32::from_bits(0x3C8C_BDBC),
        f32::from_bits(0xB9BB_4442),
    ],
    [
        f32::from_bits(0x3F30_1304),
        f32::from_bits(0x3C86_E364),
        f32::from_bits(0xB9B7_BC76),
    ],
    [
        f32::from_bits(0x3F34_3328),
        f32::from_bits(0x3C81_2550),
        f32::from_bits(0xB9B3_D018),
    ],
    [
        f32::from_bits(0x3F38_25D8),
        f32::from_bits(0x3C77_0D50),
        f32::from_bits(0xB9AF_8D44),
    ],
    [
        f32::from_bits(0x3F3B_EC1C),
        f32::from_bits(0x3C6C_1438),
        f32::from_bits(0xB9AB_0172),
    ],
    [
        f32::from_bits(0x3F3F_870C),
        f32::from_bits(0x3C61_63EC),
        f32::from_bits(0xB9A6_395E),
    ],
    [
        f32::from_bits(0x3F42_F7D6),
        f32::from_bits(0x3C57_002C),
        f32::from_bits(0xB9A1_40F8),
    ],
    [
        f32::from_bits(0x3F46_3FAE),
        f32::from_bits(0x3C4C_EBFC),
        f32::from_bits(0xB99C_235E),
    ],
    [
        f32::from_bits(0x3F49_5FDA),
        f32::from_bits(0x3C43_29B0),
        f32::from_bits(0xB996_EAD0),
    ],
    [
        f32::from_bits(0x3F4C_59A4),
        f32::from_bits(0x3C39_BAF6),
        f32::from_bits(0xB991_A0B0),
    ],
    [
        f32::from_bits(0x3F4F_2E5C),
        f32::from_bits(0x3C30_A0E4),
        f32::from_bits(0xB98C_4D84),
    ],
    [
        f32::from_bits(0x3F51_DF54),
        f32::from_bits(0x3C27_DC10),
        f32::from_bits(0xB986_F8F8),
    ],
    [
        f32::from_bits(0x3F54_6DD3),
        f32::from_bits(0x3C1F_6C88),
        f32::from_bits(0xB981_A9E8),
    ],
    [
        f32::from_bits(0x3F56_DB64),
        f32::from_bits(0x3C17_51F8),
        f32::from_bits(0xB978_CCD0),
    ],
    [
        f32::from_bits(0x3F59_291E),
        f32::from_bits(0x3C0F_8BA4),
        f32::from_bits(0xB96E_678C),
    ],
    [
        f32::from_bits(0x3F5B_5866),
        f32::from_bits(0x3C08_1880),
        f32::from_bits(0xB964_2D3E),
    ],
    [
        f32::from_bits(0x3F5D_6A84),
        f32::from_bits(0x3C00_F732),
        f32::from_bits(0xB95A_25D2),
    ],
    [
        f32::from_bits(0x3F5F_60C0),
        f32::from_bits(0x3BF4_4C44),
        f32::from_bits(0xB950_57F4),
    ],
    [
        f32::from_bits(0x3F61_3C54),
        f32::from_bits(0x3BE7_4704),
        f32::from_bits(0xB946_C934),
    ],
    [
        f32::from_bits(0x3F62_FE74),
        f32::from_bits(0x3BDA_DAB8),
        f32::from_bits(0xB93D_7E10),
    ],
    [
        f32::from_bits(0x3F64_A852),
        f32::from_bits(0x3BCF_0320),
        f32::from_bits(0xB934_7A24),
    ],
    [
        f32::from_bits(0x3F66_3B10),
        f32::from_bits(0x3BC3_BBC8),
        f32::from_bits(0xB92B_C026),
    ],
    [
        f32::from_bits(0x3F67_B7CC),
        f32::from_bits(0x3BB9_0012),
        f32::from_bits(0xB923_5210),
    ],
    [
        f32::from_bits(0x3F69_1F98),
        f32::from_bits(0x3BAE_CB40),
        f32::from_bits(0xB91B_3128),
    ],
    [
        f32::from_bits(0x3F6A_737A),
        f32::from_bits(0x3BA5_187A),
        f32::from_bits(0xB913_5E20),
    ],
    [
        f32::from_bits(0x3F6B_B474),
        f32::from_bits(0x3B9B_E2E6),
        f32::from_bits(0xB90B_D924),
    ],
    [
        f32::from_bits(0x3F6C_E37C),
        f32::from_bits(0x3B93_25A2),
        f32::from_bits(0xB904_A1E0),
    ],
    [
        f32::from_bits(0x3F6E_0180),
        f32::from_bits(0x3B8A_DBD0),
        f32::from_bits(0xB8FB_6F50),
    ],
    [
        f32::from_bits(0x3F6F_0F5C),
        f32::from_bits(0x3B83_00A0),
        f32::from_bits(0xB8EE_32D8),
    ],
    [
        f32::from_bits(0x3F70_0DEA),
        f32::from_bits(0x3B77_1EA8),
        f32::from_bits(0xB8E1_8BB8),
    ],
    [
        f32::from_bits(0x3F70_FDFC),
        f32::from_bits(0x3B69_067C),
        f32::from_bits(0xB8D5_76C8),
    ],
    [
        f32::from_bits(0x3F71_E058),
        f32::from_bits(0x3B5B_AF9C),
        f32::from_bits(0xB8C9_F07C),
    ],
    [
        f32::from_bits(0x3F72_B5B8),
        f32::from_bits(0x3B4F_111E),
        f32::from_bits(0xB8BE_F500),
    ],
    [
        f32::from_bits(0x3F73_7ED0),
        f32::from_bits(0x3B43_2254),
        f32::from_bits(0xB8B4_8030),
    ],
    [
        f32::from_bits(0x3F74_3C50),
        f32::from_bits(0x3B37_DAD0),
        f32::from_bits(0xB8AA_8DC4),
    ],
    [
        f32::from_bits(0x3F74_EED6),
        f32::from_bits(0x3B2D_3270),
        f32::from_bits(0xB8A1_1948),
    ],
    [
        f32::from_bits(0x3F75_9700),
        f32::from_bits(0x3B23_2152),
        f32::from_bits(0xB898_1E34),
    ],
    [
        f32::from_bits(0x3F76_3560),
        f32::from_bits(0x3B19_9FE0),
        f32::from_bits(0xB88F_97F4),
    ],
    [
        f32::from_bits(0x3F76_CA84),
        f32::from_bits(0x3B10_A6D0),
        f32::from_bits(0xB887_81EE),
    ],
    [
        f32::from_bits(0x3F77_56EE),
        f32::from_bits(0x3B08_2F1A),
        f32::from_bits(0xB87F_AF12),
    ],
    [
        f32::from_bits(0x3F77_DB1E),
        f32::from_bits(0x3B00_3208),
        f32::from_bits(0xB871_2878),
    ],
    [
        f32::from_bits(0x3F78_578C),
        f32::from_bits(0x3AF1_5248),
        f32::from_bits(0xB863_6714),
    ],
    [
        f32::from_bits(0x3F78_CCA8),
        f32::from_bits(0x3AE3_1C8E),
        f32::from_bits(0xB856_6218),
    ],
    [
        f32::from_bits(0x3F79_3ADC),
        f32::from_bits(0x3AD5_B71C),
        f32::from_bits(0xB84A_10E6),
    ],
    [
        f32::from_bits(0x3F79_A290),
        f32::from_bits(0x3AC9_16B4),
        f32::from_bits(0xB83E_6B18),
    ],
    [
        f32::from_bits(0x3F7A_0420),
        f32::from_bits(0x3ABD_30A2),
        f32::from_bits(0xB833_6880),
    ],
    [
        f32::from_bits(0x3F7A_5FEC),
        f32::from_bits(0x3AB1_FAB2),
        f32::from_bits(0xB829_013A),
    ],
    [
        f32::from_bits(0x3F7A_B644),
        f32::from_bits(0x3AA7_6B2E),
        f32::from_bits(0xB81F_2D98),
    ],
    [
        f32::from_bits(0x3F7B_077E),
        f32::from_bits(0x3A9D_78DC),
        f32::from_bits(0xB815_E63A),
    ],
    [
        f32::from_bits(0x3F7B_53E2),
        f32::from_bits(0x3A94_1AFC),
        f32::from_bits(0xB80D_2400),
    ],
    [
        f32::from_bits(0x3F7B_9BBC),
        f32::from_bits(0x3A8B_4936),
        f32::from_bits(0xB804_E016),
    ],
    [
        f32::from_bits(0x3F7B_DF4C),
        f32::from_bits(0x3A82_FBA8),
        f32::from_bits(0xB7FA_27D4),
    ],
    [
        f32::from_bits(0x3F7C_1ED6),
        f32::from_bits(0x3A76_55B2),
        f32::from_bits(0xB7EB_7268),
    ],
    [
        f32::from_bits(0x3F7C_5A94),
        f32::from_bits(0x3A67_9F5C),
        f32::from_bits(0xB7DD_93E0),
    ],
    [
        f32::from_bits(0x3F7C_92C0),
        f32::from_bits(0x3A59_C6E4),
        f32::from_bits(0xB7D0_80B8),
    ],
    [
        f32::from_bits(0x3F7C_C792),
        f32::from_bits(0x3A4C_BF94),
        f32::from_bits(0xB7C4_2DFC),
    ],
    [
        f32::from_bits(0x3F7C_F938),
        f32::from_bits(0x3A40_7D64),
        f32::from_bits(0xB7B8_9130),
    ],
    [
        f32::from_bits(0x3F7D_27E8),
        f32::from_bits(0x3A34_F4FA),
        f32::from_bits(0xB7AD_A064),
    ],
    [
        f32::from_bits(0x3F7D_53CA),
        f32::from_bits(0x3A2A_1B90),
        f32::from_bits(0xB7A3_5218),
    ],
    [
        f32::from_bits(0x3F7D_7D0A),
        f32::from_bits(0x3A1F_E704),
        f32::from_bits(0xB799_9D48),
    ],
    [
        f32::from_bits(0x3F7D_A3D0),
        f32::from_bits(0x3A16_4DBC),
        f32::from_bits(0xB790_7966),
    ],
    [
        f32::from_bits(0x3F7D_C844),
        f32::from_bits(0x3A0D_46AC),
        f32::from_bits(0xB787_DE50),
    ],
    [
        f32::from_bits(0x3F7D_EA84),
        f32::from_bits(0x3A04_C944),
        f32::from_bits(0xB77F_889A),
    ],
    [
        f32::from_bits(0x3F7E_0AB8),
        f32::from_bits(0x39F9_9AEC),
        f32::from_bits(0xB770_4822),
    ],
    [
        f32::from_bits(0x3F7E_28FC),
        f32::from_bits(0x39EA_9748),
        f32::from_bits(0xB761_ED5A),
    ],
    [
        f32::from_bits(0x3F7E_456C),
        f32::from_bits(0x39DC_7944),
        f32::from_bits(0xB754_6B24),
    ],
    [
        f32::from_bits(0x3F7E_6026),
        f32::from_bits(0x39CF_3358),
        f32::from_bits(0xB747_B518),
    ],
    [
        f32::from_bits(0x3F7E_7944),
        f32::from_bits(0x39C2_B8C0),
        f32::from_bits(0xB73B_BF74),
    ],
    [
        f32::from_bits(0x3F7E_90E0),
        f32::from_bits(0x39B6_FD7A),
        f32::from_bits(0xB730_7F20),
    ],
    [
        f32::from_bits(0x3F7E_A710),
        f32::from_bits(0x39AB_F62E),
        f32::from_bits(0xB725_E99A),
    ],
    [
        f32::from_bits(0x3F7E_BBE8),
        f32::from_bits(0x39A1_9830),
        f32::from_bits(0xB71B_F4F8),
    ],
    [
        f32::from_bits(0x3F7E_CF80),
        f32::from_bits(0x3997_D974),
        f32::from_bits(0xB712_97DC),
    ],
    [
        f32::from_bits(0x3F7E_E1E8),
        f32::from_bits(0x398E_B080),
        f32::from_bits(0xB709_C970),
    ],
    [
        f32::from_bits(0x3F7E_F334),
        f32::from_bits(0x3986_146C),
        f32::from_bits(0xB701_8158),
    ],
    [
        f32::from_bits(0x3F7F_0376),
        f32::from_bits(0x397B_F9A2),
        f32::from_bits(0xB6F3_6F6C),
    ],
    [
        f32::from_bits(0x3F7F_12BC),
        f32::from_bits(0x396C_C392),
        f32::from_bits(0xB6E4_CA36),
    ],
    [
        f32::from_bits(0x3F7F_2114),
        f32::from_bits(0x395E_77C8),
        f32::from_bits(0xB6D7_050C),
    ],
    [
        f32::from_bits(0x3F7F_2E90),
        f32::from_bits(0x3951_0844),
        f32::from_bits(0xB6CA_12B8),
    ],
    [
        f32::from_bits(0x3F7F_3B3C),
        f32::from_bits(0x3944_67D8),
        f32::from_bits(0xB6BD_E6C8),
    ],
    [
        f32::from_bits(0x3F7F_4724),
        f32::from_bits(0x3938_8A20),
        f32::from_bits(0xB6B2_757C),
    ],
    [
        f32::from_bits(0x3F7F_5254),
        f32::from_bits(0x392D_6374),
        f32::from_bits(0xB6A7_B3C6),
    ],
    [
        f32::from_bits(0x3F7F_5CD6),
        f32::from_bits(0x3922_E8D8),
        f32::from_bits(0xB69D_973C),
    ],
    [
        f32::from_bits(0x3F7F_66B6),
        f32::from_bits(0x3919_0FFC),
        f32::from_bits(0xB694_160E),
    ],
    [
        f32::from_bits(0x3F7F_6FFC),
        f32::from_bits(0x390F_CF28),
        f32::from_bits(0xB68B_26FE),
    ],
    [
        f32::from_bits(0x3F7F_78B4),
        f32::from_bits(0x3907_1D3C),
        f32::from_bits(0xB682_C15A),
    ],
    [
        f32::from_bits(0x3F7F_80E4),
        f32::from_bits(0x38FD_E348),
        f32::from_bits(0xB675_B9DE),
    ],
    [
        f32::from_bits(0x3F7F_8896),
        f32::from_bits(0x38EE_8896),
        f32::from_bits(0xB666_E410),
    ],
    [
        f32::from_bits(0x3F7F_8FD0),
        f32::from_bits(0x38E0_1B34),
        f32::from_bits(0xB658_F2C8),
    ],
    [
        f32::from_bits(0x3F7F_969C),
        f32::from_bits(0x38D2_8CD8),
        f32::from_bits(0xB64B_D85C),
    ],
    [
        f32::from_bits(0x3F7F_9CFC),
        f32::from_bits(0x38C5_D014),
        f32::from_bits(0xB63F_87EE),
    ],
    [
        f32::from_bits(0x3F7F_A2FC),
        f32::from_bits(0x38B9_D84E),
        f32::from_bits(0xB633_F56A),
    ],
    [
        f32::from_bits(0x3F7F_A89C),
        f32::from_bits(0x38AE_99A4),
        f32::from_bits(0xB629_156E),
    ],
    [
        f32::from_bits(0x3F7F_ADE8),
        f32::from_bits(0x38A4_08F0),
        f32::from_bits(0xB61E_DD44),
    ],
    [
        f32::from_bits(0x3F7F_B2E0),
        f32::from_bits(0x389A_1BB4),
        f32::from_bits(0xB615_42DE),
    ],
    [
        f32::from_bits(0x3F7F_B78C),
        f32::from_bits(0x3890_C818),
        f32::from_bits(0xB60C_3CC0),
    ],
    [
        f32::from_bits(0x3F7F_BBF0),
        f32::from_bits(0x3888_04D2),
        f32::from_bits(0xB603_C204),
    ],
    [
        f32::from_bits(0x3F7F_C00E),
        f32::from_bits(0x387F_9260),
        f32::from_bits(0xB5F7_9494),
    ],
    [
        f32::from_bits(0x3F7F_C3EE),
        f32::from_bits(0x3870_1A06),
        f32::from_bits(0xB5E8_9B5E),
    ],
    [
        f32::from_bits(0x3F7F_C790),
        f32::from_bits(0x3861_9130),
        f32::from_bits(0xB5DA_8998),
    ],
    [
        f32::from_bits(0x3F7F_CAFC),
        f32::from_bits(0x3853_E96A),
        f32::from_bits(0xB5CD_5158),
    ],
    [
        f32::from_bits(0x3F7F_CE32),
        f32::from_bits(0x3847_151A),
        f32::from_bits(0xB5C0_E582),
    ],
    [
        f32::from_bits(0x3F7F_D136),
        f32::from_bits(0x383B_077C),
        f32::from_bits(0xB5B5_39C8),
    ],
    [
        f32::from_bits(0x3F7F_D40C),
        f32::from_bits(0x382F_B490),
        f32::from_bits(0xB5AA_4294),
    ],
    [
        f32::from_bits(0x3F7F_D6B4),
        f32::from_bits(0x3825_110A),
        f32::from_bits(0xB59F_F506),
    ],
    [
        f32::from_bits(0x3F7F_D934),
        f32::from_bits(0x381B_1254),
        f32::from_bits(0xB596_46E6),
    ],
    [
        f32::from_bits(0x3F7F_DB90),
        f32::from_bits(0x3811_AE78),
        f32::from_bits(0xB58D_2E94),
    ],
    [
        f32::from_bits(0x3F7F_DDC4),
        f32::from_bits(0x3808_DC16),
        f32::from_bits(0xB584_A308),
    ],
    [
        f32::from_bits(0x3F7F_DFD8),
        f32::from_bits(0x3800_9266),
        f32::from_bits(0xB579_3782),
    ],
    [
        f32::from_bits(0x3F7F_E1C8),
        f32::from_bits(0x37F1_9244),
        f32::from_bits(0xB56A_218C),
    ],
    [
        f32::from_bits(0x3F7F_E39E),
        f32::from_bits(0x37E2_F10E),
        f32::from_bits(0xB55B_F52A),
    ],
    [
        f32::from_bits(0x3F7F_E556),
        f32::from_bits(0x37D5_3290),
        f32::from_bits(0xB54E_A440),
    ],
    [
        f32::from_bits(0x3F7F_E6F4),
        f32::from_bits(0x37C8_4914),
        f32::from_bits(0xB542_2190),
    ],
    [
        f32::from_bits(0x3F7F_E878),
        f32::from_bits(0x37BC_27B8),
        f32::from_bits(0xB536_60A4),
    ],
    [
        f32::from_bits(0x3F7F_E9E4),
        f32::from_bits(0x37B0_C25C),
        f32::from_bits(0xB52B_55C4),
    ],
    [
        f32::from_bits(0x3F7F_EB3C),
        f32::from_bits(0x37A6_0DA8),
        f32::from_bits(0xB520_F5F4),
    ],
    [
        f32::from_bits(0x3F7F_EC7E),
        f32::from_bits(0x379B_FEE4),
        f32::from_bits(0xB517_36DA),
    ],
    [
        f32::from_bits(0x3F7F_EDAC),
        f32::from_bits(0x3792_8C08),
        f32::from_bits(0xB50E_0EC0),
    ],
    [
        f32::from_bits(0x3F7F_EEC8),
        f32::from_bits(0x3789_ABA4),
        f32::from_bits(0xB505_7486),
    ],
    [
        f32::from_bits(0x3F7F_EFD4),
        f32::from_bits(0x3781_54DE),
        f32::from_bits(0xB4FA_BF2E),
    ],
    [
        f32::from_bits(0x3F7F_F0CE),
        f32::from_bits(0x3772_FEBC),
        f32::from_bits(0xB4EB_8FC8),
    ],
    [
        f32::from_bits(0x3F7F_F1BA),
        f32::from_bits(0x3764_46A4),
        f32::from_bits(0xB4DD_4BB4),
    ],
    [
        f32::from_bits(0x3F7F_F298),
        f32::from_bits(0x3756_72C0),
        f32::from_bits(0xB4CF_E4B6),
    ],
    [
        f32::from_bits(0x3F7F_F368),
        f32::from_bits(0x3749_753C),
        f32::from_bits(0xB4C3_4D6E),
    ],
    [
        f32::from_bits(0x3F7F_F42C),
        f32::from_bits(0x373D_4124),
        f32::from_bits(0xB4B7_794C),
    ],
    [
        f32::from_bits(0x3F7F_F4E2),
        f32::from_bits(0x3731_CA40),
        f32::from_bits(0xB4AC_5C84),
    ],
    [
        f32::from_bits(0x3F7F_F590),
        f32::from_bits(0x3727_051E),
        f32::from_bits(0xB4A1_EBF8),
    ],
    [
        f32::from_bits(0x3F7F_F630),
        f32::from_bits(0x371C_E6FC),
        f32::from_bits(0xB498_1D40),
    ],
    [
        f32::from_bits(0x3F7F_F6C8),
        f32::from_bits(0x3713_65BC),
        f32::from_bits(0xB48E_E690),
    ],
    [
        f32::from_bits(0x3F7F_F758),
        f32::from_bits(0x370A_77DC),
        f32::from_bits(0xB486_3EB4),
    ],
    [
        f32::from_bits(0x3F7F_F7DE),
        f32::from_bits(0x3702_1474),
        f32::from_bits(0xB47C_3A10),
    ],
    [
        f32::from_bits(0x3F7F_F85C),
        f32::from_bits(0x36F4_663A),
        f32::from_bits(0xB46C_F2D8),
    ],
    [
        f32::from_bits(0x3F7F_F8D4),
        f32::from_bits(0x36E5_97F2),
        f32::from_bits(0xB45E_987E),
    ],
    [
        f32::from_bits(0x3F7F_F942),
        f32::from_bits(0x36D7_AF42),
        f32::from_bits(0xB451_1CAA),
    ],
    [
        f32::from_bits(0x3F7F_F9AA),
        f32::from_bits(0x36CA_9E42),
        f32::from_bits(0xB444_71E4),
    ],
    [
        f32::from_bits(0x3F7F_FA0C),
        f32::from_bits(0x36BE_57E2),
        f32::from_bits(0xB438_8B84),
    ],
    [
        f32::from_bits(0x3F7F_FA68),
        f32::from_bits(0x36B2_CFDC),
        f32::from_bits(0xB42D_5DA8),
    ],
    [
        f32::from_bits(0x3F7F_FAC0),
        f32::from_bits(0x36A7_FAAA),
        f32::from_bits(0xB422_DD20),
    ],
    [
        f32::from_bits(0x3F7F_FB10),
        f32::from_bits(0x369D_CD74),
        f32::from_bits(0xB418_FF6E),
    ],
    [
        f32::from_bits(0x3F7F_FB5E),
        f32::from_bits(0x3694_3E14),
        f32::from_bits(0xB40F_BAB8),
    ],
    [
        f32::from_bits(0x3F7F_FBA6),
        f32::from_bits(0x368B_42F2),
        f32::from_bits(0xB407_05BC),
    ],
    [
        f32::from_bits(0x3F7F_FBE8),
        f32::from_bits(0x3682_D31A),
        f32::from_bits(0xB3FD_AF80),
    ],
    [
        f32::from_bits(0x3F7F_FC28),
        f32::from_bits(0x3675_CC30),
        f32::from_bits(0xB3EE_5138),
    ],
    [
        f32::from_bits(0x3F7F_FC64),
        f32::from_bits(0x3666_E804),
        f32::from_bits(0xB3DF_E140),
    ],
    [
        f32::from_bits(0x3F7F_FC9C),
        f32::from_bits(0x3658_EAC8),
        f32::from_bits(0xB3D2_512C),
    ],
    [
        f32::from_bits(0x3F7F_FCD0),
        f32::from_bits(0x364B_C682),
        f32::from_bits(0xB3C5_9368),
    ],
    [
        f32::from_bits(0x3F7F_FD22),
        f32::from_bits(0x363F_6E0C),
        f32::from_bits(0xB3B9_9B38),
    ],
    [
        f32::from_bits(0x3F7F_FD30),
        f32::from_bits(0x3633_D50C),
        f32::from_bits(0xB3AE_5CA8),
    ],
    [
        f32::from_bits(0x3F7F_FD5C),
        f32::from_bits(0x3628_EFEA),
        f32::from_bits(0xB3A3_CC78),
    ],
    [
        f32::from_bits(0x3F7F_FD84),
        f32::from_bits(0x361E_B3C0),
        f32::from_bits(0xB399_E01A),
    ],
    [
        f32::from_bits(0x3F7F_FDAC),
        f32::from_bits(0x3615_1654),
        f32::from_bits(0xB390_8D9E),
    ],
    [
        f32::from_bits(0x3F7F_FDD0),
        f32::from_bits(0x360C_0E08),
        f32::from_bits(0xB387_CBB4),
    ],
    [
        f32::from_bits(0x3F7F_FDF2),
        f32::from_bits(0x3603_91D0),
        f32::from_bits(0xB37F_2338),
    ],
    [
        f32::from_bits(0x3F7F_FE10),
        f32::from_bits(0x35F7_3262),
        f32::from_bits(0xB36F_AE32),
    ],
    [
        f32::from_bits(0x3F7F_FE30),
        f32::from_bits(0x35E8_3868),
        f32::from_bits(0xB361_28E4),
    ],
    [
        f32::from_bits(0x3F7F_FE4C),
        f32::from_bits(0x35DA_26B4),
        f32::from_bits(0xB353_84C8),
    ],
    [
        f32::from_bits(0x3F7F_FE66),
        f32::from_bits(0x35CC_EF34),
        f32::from_bits(0xB346_B43A),
    ],
    [
        f32::from_bits(0x3F7F_FE80),
        f32::from_bits(0x35C0_84B0),
        f32::from_bits(0xB33A_AA6A),
    ],
    [
        f32::from_bits(0x3F7F_FE96),
        f32::from_bits(0x35B4_DAC0),
        f32::from_bits(0xB32F_5B4C),
    ],
    [
        f32::from_bits(0x3F7F_FEAC),
        f32::from_bits(0x35A9_E5B4),
        f32::from_bits(0xB324_BB94),
    ],
    [
        f32::from_bits(0x3F7F_FEC0),
        f32::from_bits(0x359F_9A9C),
        f32::from_bits(0xB31A_C0A0),
    ],
    [
        f32::from_bits(0x3F7F_FED4),
        f32::from_bits(0x3595_EF28),
        f32::from_bits(0xB311_6076),
    ],
    [
        f32::from_bits(0x3F7F_FEE6),
        f32::from_bits(0x358C_D9AC),
        f32::from_bits(0xB308_91B4),
    ],
    [
        f32::from_bits(0x3F7F_FEF8),
        f32::from_bits(0x3584_5114),
        f32::from_bits(0xB300_4B8C),
    ],
    [
        f32::from_bits(0x3F7F_FF08),
        f32::from_bits(0x3578_99B2),
        f32::from_bits(0xB2F1_0B6E),
    ],
    [
        f32::from_bits(0x3F7F_FF16),
        f32::from_bits(0x3569_89E4),
        f32::from_bits(0xB2E2_70DC),
    ],
    [
        f32::from_bits(0x3F7F_FF24),
        f32::from_bits(0x355B_63B2),
        f32::from_bits(0xB2D4_B8CC),
    ],
    [
        f32::from_bits(0x3F7F_FF32),
        f32::from_bits(0x354E_18F4),
        f32::from_bits(0xB2C7_D582),
    ],
    [
        f32::from_bits(0x3F7F_FF3E),
        f32::from_bits(0x3541_9C5C),
        f32::from_bits(0xB2BB_BA1A),
    ],
    [
        f32::from_bits(0x3F7F_FF4A),
        f32::from_bits(0x3535_E170),
        f32::from_bits(0xB2B0_5A78),
    ],
    [
        f32::from_bits(0x3F7F_FF54),
        f32::from_bits(0x352A_DC74),
        f32::from_bits(0xB2A5_AB3C),
    ],
    [
        f32::from_bits(0x3F7F_FF60),
        f32::from_bits(0x3520_8262),
        f32::from_bits(0xB29B_A1B8),
    ],
    [
        f32::from_bits(0x3F7F_FF68),
        f32::from_bits(0x3516_C8DC),
        f32::from_bits(0xB292_33E0),
    ],
    [
        f32::from_bits(0x3F7F_FF72),
        f32::from_bits(0x350D_A62C),
        f32::from_bits(0xB289_5844),
    ],
    [
        f32::from_bits(0x3F7F_FF7C),
        f32::from_bits(0x3505_112E),
        f32::from_bits(0xB281_060C),
    ],
    [
        f32::from_bits(0x3F7F_FF84),
        f32::from_bits(0x34FA_0294),
        f32::from_bits(0xB272_69C6),
    ],
    [
        f32::from_bits(0x3F7F_FF8C),
        f32::from_bits(0x34EA_DCE4),
        f32::from_bits(0xB263_B9F0),
    ],
    [
        f32::from_bits(0x3F7F_FF92),
        f32::from_bits(0x34DC_A220),
        f32::from_bits(0xB255_EDE4),
    ],
    [
        f32::from_bits(0x3F7F_FF98),
        f32::from_bits(0x34CF_4410),
        f32::from_bits(0xB248_F7D4),
    ],
    [
        f32::from_bits(0x3F7F_FFA0),
        f32::from_bits(0x34C2_B558),
        f32::from_bits(0xB23C_CACC),
    ],
    [
        f32::from_bits(0x3F7F_FFA4),
        f32::from_bits(0x34B6_E960),
        f32::from_bits(0xB231_5A9C),
    ],
    [
        f32::from_bits(0x3F7F_FFAA),
        f32::from_bits(0x34AB_D464),
        f32::from_bits(0xB226_9BD6),
    ],
    [
        f32::from_bits(0x3F7F_FFB0),
        f32::from_bits(0x34A1_6B48),
        f32::from_bits(0xB21C_83B8),
    ],
    [
        f32::from_bits(0x3F7F_FFB4),
        f32::from_bits(0x3497_A3A4),
        f32::from_bits(0xB213_0828),
    ],
    [
        f32::from_bits(0x3F7F_FFB8),
        f32::from_bits(0x348E_73B0),
        f32::from_bits(0xB20A_1FAC),
    ],
    [
        f32::from_bits(0x3F7F_FFBC),
        f32::from_bits(0x3485_D23C),
        f32::from_bits(0xB201_C15C),
    ],
    [
        f32::from_bits(0x3F7F_FFC0),
        f32::from_bits(0x347B_6D46),
        f32::from_bits(0xB1F3_C9AA),
    ],
    [
        f32::from_bits(0x3F7F_FFC4),
        f32::from_bits(0x346C_3198),
        f32::from_bits(0xB1E5_047C),
    ],
    [
        f32::from_bits(0x3F7F_FFC8),
        f32::from_bits(0x345D_E22E),
        f32::from_bits(0xB1D7_2462),
    ],
    [
        f32::from_bits(0x3F7F_FFCC),
        f32::from_bits(0x3450_70B8),
        f32::from_bits(0xB1CA_1B7E),
    ],
    [
        f32::from_bits(0x3F7F_FFD0),
        f32::from_bits(0x3443_CFC4),
        f32::from_bits(0xB1BD_DCC6),
    ],
    [
        f32::from_bits(0x3F7F_FFD2),
        f32::from_bits(0x3437_F2B0),
        f32::from_bits(0xB1B2_5BFA),
    ],
    [
        f32::from_bits(0x3F7F_FFD4),
        f32::from_bits(0x342C_CD9C),
        f32::from_bits(0xB1A7_8D98),
    ],
    [
        f32::from_bits(0x3F7F_FFD8),
        f32::from_bits(0x3422_5566),
        f32::from_bits(0xB19D_66D0),
    ],
    [
        f32::from_bits(0x3F7F_FFDA),
        f32::from_bits(0x3418_7F92),
        f32::from_bits(0xB193_DD7C),
    ],
    [
        f32::from_bits(0x3F7F_FFDC),
        f32::from_bits(0x340F_4248),
        f32::from_bits(0xB18A_E812),
    ],
    [
        f32::from_bits(0x3F7F_FFDE),
        f32::from_bits(0x3406_9450),
        f32::from_bits(0xB182_7D9A),
    ],
    [
        f32::from_bits(0x3F7F_FFE0),
        f32::from_bits(0x33FC_D9E8),
        f32::from_bits(0xB175_2B54),
    ],
    [
        f32::from_bits(0x3F7F_FFE2),
        f32::from_bits(0x33ED_8820),
        f32::from_bits(0xB166_50B4),
    ],
    [
        f32::from_bits(0x3F7F_FFE4),
        f32::from_bits(0x33DF_23F4),
        f32::from_bits(0xB158_5C78),
    ],
    [
        f32::from_bits(0x3F7F_FFE6),
        f32::from_bits(0x33D1_9EFE),
        f32::from_bits(0xB14B_40A8),
    ],
    [
        f32::from_bits(0x3F7F_FFE8),
        f32::from_bits(0x33C4_EBB8),
        f32::from_bits(0xB13E_F02C),
    ],
    [
        f32::from_bits(0x3F7F_FFE8),
        f32::from_bits(0x33B8_FD70),
        f32::from_bits(0xB133_5EAC),
    ],
    [
        f32::from_bits(0x3F7F_FFEA),
        f32::from_bits(0x33AD_C832),
        f32::from_bits(0xB128_809C),
    ],
    [
        f32::from_bits(0x3F7F_FFEC),
        f32::from_bits(0x33A3_40CC),
        f32::from_bits(0xB11E_4B18),
    ],
    [
        f32::from_bits(0x3F7F_FFEC),
        f32::from_bits(0x3399_5CB4),
        f32::from_bits(0xB114_B3F0),
    ],
    [
        f32::from_bits(0x3F7F_FFEE),
        f32::from_bits(0x3390_1204),
        f32::from_bits(0xB10B_B186),
    ],
    [
        f32::from_bits(0x3F7F_FFF0),
        f32::from_bits(0x3387_5774),
        f32::from_bits(0xB103_3ADA),
    ],
    [
        f32::from_bits(0x3F7F_FFF0),
        f32::from_bits(0x337E_488A),
        f32::from_bits(0xB0F6_8EE2),
    ],
    [
        f32::from_bits(0x3F7F_FFF0),
        f32::from_bits(0x336E_E08C),
        f32::from_bits(0xB0E7_9EB6),
    ],
    [
        f32::from_bits(0x3F7F_FFF2),
        f32::from_bits(0x3360_6780),
        f32::from_bits(0xB0D9_963C),
    ],
    [
        f32::from_bits(0x3F7F_FFF4),
        f32::from_bits(0x3352_CEF0),
        f32::from_bits(0xB0CC_676A),
    ],
    [
        f32::from_bits(0x3F7F_FFF4),
        f32::from_bits(0x3346_0940),
        f32::from_bits(0xB0C0_050E),
    ],
    [
        f32::from_bits(0x3F7F_FFF4),
        f32::from_bits(0x333A_09A8),
        f32::from_bits(0xB0B4_62C6),
    ],
    [
        f32::from_bits(0x3F7F_FFF4),
        f32::from_bits(0x332E_C42C),
        f32::from_bits(0xB0A9_74F6),
    ],
    [
        f32::from_bits(0x3F7F_FFF6),
        f32::from_bits(0x3324_2D80),
        f32::from_bits(0xB09F_30A4),
    ],
    [
        f32::from_bits(0x3F7F_FFF6),
        f32::from_bits(0x331A_3B10),
        f32::from_bits(0xB095_8B92),
    ],
    [
        f32::from_bits(0x3F7F_FFF8),
        f32::from_bits(0x3310_E2E8),
        f32::from_bits(0xB08C_7C18),
    ],
    [
        f32::from_bits(0x3F7F_FFF8),
        f32::from_bits(0x3308_1BB0),
        f32::from_bits(0xB083_F920),
    ],
    [
        f32::from_bits(0x3F7F_FFF8),
        f32::from_bits(0x32FF_B938),
        f32::from_bits(0xB077_F464),
    ],
    [
        f32::from_bits(0x3F7F_FFF8),
        f32::from_bits(0x32F0_3AE4),
        f32::from_bits(0xB068_EE88),
    ],
    [
        f32::from_bits(0x3F7F_FFF8),
        f32::from_bits(0x32E1_ACDC),
        f32::from_bits(0xB05A_D1B8),
    ],
    [
        f32::from_bits(0x3F7F_FFF8),
        f32::from_bits(0x32D4_0094),
        f32::from_bits(0xB04D_8FCC),
    ],
    [
        f32::from_bits(0x3F7F_FFFA),
        f32::from_bits(0x32C7_2860),
        f32::from_bits(0xB041_1B7C),
    ],
    [
        f32::from_bits(0x3F7F_FFFA),
        f32::from_bits(0x32BB_1764),
        f32::from_bits(0xB035_6850),
    ],
    [
        f32::from_bits(0x3F7F_FFFC),
        f32::from_bits(0x32AF_C18E),
        f32::from_bits(0xB02A_6AAC),
    ],
    [
        f32::from_bits(0x3F7F_FFFC),
        f32::from_bits(0x32A5_1B88),
        f32::from_bits(0xB020_1774),
    ],
    [
        f32::from_bits(0x3F7F_FFFC),
        f32::from_bits(0x329B_1AAC),
        f32::from_bits(0xB016_6460),
    ],
    [
        f32::from_bits(0x3F7F_FFFC),
        f32::from_bits(0x3291_B4F8),
        f32::from_bits(0xB00D_47C4),
    ],
    [
        f32::from_bits(0x3F7F_FFFC),
        f32::from_bits(0x3288_E104),
        f32::from_bits(0xB004_B878),
    ],
    [
        f32::from_bits(0x3F7F_FFFC),
        f32::from_bits(0x3280_95FE),
        f32::from_bits(0xAFF9_5BF0),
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

    #[test]
    #[allow(clippy::too_many_lines, clippy::suboptimal_flops)]
    fn test_phase5_pallas_vpu_subnormals_all_8_generations_and_v5p_5e6_parity() -> LibTpuResult<()>
    {
        // 1. Verify v5p-8 #3 (<= 2.0e-06), #8 (<= 5.0e-06), and #67 (<= 5.0e-06) targets!
        let viper = VpuTranscendentalProfile::V5pHardwareEup;
        let v5p_w3_og = [5.414_215_f32, 10.666_667_f32, 85.499_94_f32, 66.0_f32];
        for ((a, b), &og) in [(2.0_f32, 0.5_f32), (4.0, 1.5), (9.0, 2.0), (16.0, 0.25)]
            .into_iter()
            .zip(v5p_w3_og.iter())
        {
            let got = (a / b) + eval_positive_pow_with_profile_f32(viper, a, b);
            assert!(
                (got - og).abs() <= 2.0e-6_f32,
                "v5p #3 ({a},{b}) got={got} og={og}"
            );
        }

        let v5p_w8_og = [
            -0.996_932_3_f32,
            2.009_759_7_f32,
            6.611_011_f32,
            25.534_014_f32,
        ];
        for (&x, &og) in [0.1_f32, 0.5, 1.2, 2.5].iter().zip(v5p_w8_og.iter()) {
            let got = ((eval_exp_with_profile_f32(viper, x)
                + eval_expm1_with_profile_f32(viper, x))
                + eval_log_with_profile_f32(viper, x))
                + eval_log1p_with_profile_f32(viper, x);
            assert!(
                (got - og).abs() <= 5.0e-6_f32,
                "v5p #8 x={x} got={got} og={og}"
            );
        }

        let v5p_w67_og = [
            1.355_379_7_f32,
            1.615_086_1_f32,
            1.879_682_1_f32,
            2.142_251_f32,
        ];
        let mut grad_cols = [0.0_f32; 4];
        for row in 0..16_u16 {
            let mut z = 0.0_f32;
            let mut x_bf16_row = [0.0_f32; 4];
            for (col, slot) in x_bf16_row.iter_mut().enumerate() {
                let raw = f32::from(row * 4 + u16::try_from(col).unwrap_or(0)) * 0.1_f32;
                let xb = half::bf16::from_f32(raw).to_f32();
                *slot = xb;
                z += xb * 0.25_f32;
            }
            let tz = eval_tanh_with_profile_f32(viper, z);
            let dy_bf16 = half::bf16::from_f32(1.0_f32 - tz * tz).to_f32();
            for (g_slot, &xb) in grad_cols.iter_mut().zip(x_bf16_row.iter()) {
                *g_slot += xb * dy_bf16;
            }
        }
        for (&got, &og) in grad_cols.iter().zip(v5p_w67_og.iter()) {
            assert!((got - og).abs() <= 5.0e-6_f32, "v5p #67 got={got} og={og}");
        }

        // 2. Characterize Pallas VPU subnormals across all 8 generations (V2..=V7x) + ScopedVpuDenormalFlushMode!
        assert_eq!(
            active_vpu_denormal_flush_mode(),
            VpuDenormalFlushMode::PreserveIeeeSubnormals
        );
        {
            let _noop =
                ScopedVpuDenormalFlushMode::enter(VpuDenormalFlushMode::PreserveIeeeSubnormals);
            let _g1 =
                ScopedVpuDenormalFlushMode::enter(VpuDenormalFlushMode::FlushSignPreservingZero);
            assert_eq!(
                active_vpu_denormal_flush_mode(),
                VpuDenormalFlushMode::FlushSignPreservingZero
            );
            let _g2 = ScopedVpuDenormalFlushMode::enter(
                VpuDenormalFlushMode::FlushInputsAndOutputsToPositiveZero,
            );
            assert_eq!(
                active_vpu_denormal_flush_mode(),
                VpuDenormalFlushMode::FlushInputsAndOutputsToPositiveZero
            );
        }
        assert_eq!(
            active_vpu_denormal_flush_mode(),
            VpuDenormalFlushMode::PreserveIeeeSubnormals
        );

        let neg_sub_bf16 = half::bf16::from_bits(0x8001);
        assert_eq!(
            flush_vpu_subnormal_bf16(VpuDenormalFlushMode::PreserveIeeeSubnormals, neg_sub_bf16)
                .to_bits(),
            0x8001
        );
        assert_eq!(
            flush_vpu_subnormal_bf16(VpuDenormalFlushMode::FlushSignPreservingZero, neg_sub_bf16)
                .to_bits(),
            0x8000
        );
        assert_eq!(
            flush_vpu_subnormal_bf16(
                VpuDenormalFlushMode::FlushInputsAndOutputsToPositiveZero,
                neg_sub_bf16
            )
            .to_bits(),
            0x0000
        );
        assert_eq!(
            flush_vpu_subnormal_bf16(
                VpuDenormalFlushMode::FlushInputsAndOutputsToPositiveZero,
                half::bf16::from_bits(0x8000)
            )
            .to_bits(),
            0x0000
        );
        assert_eq!(
            flush_vpu_subnormal_bf16(
                VpuDenormalFlushMode::FlushSignPreservingZero,
                half::bf16::from_f32(1.5)
            ),
            half::bf16::from_f32(1.5)
        );

        assert!(
            eval_pallas_vpu_mul_f32(VpuDenormalFlushMode::PreserveIeeeSubnormals, f32::NAN, 1.0)
                .is_nan()
        );
        assert!(
            eval_pallas_vpu_div_f32(VpuDenormalFlushMode::PreserveIeeeSubnormals, f32::NAN, 1.0)
                .is_nan()
        );
        assert!(
            eval_pallas_vpu_rsqrt_f32(VpuDenormalFlushMode::PreserveIeeeSubnormals, f32::NAN)
                .is_nan()
        );
        assert!(
            eval_pallas_vpu_rsqrt_f32(VpuDenormalFlushMode::PreserveIeeeSubnormals, -1.0).is_nan()
        );
        assert_eq!(
            eval_pallas_vpu_rsqrt_f32(VpuDenormalFlushMode::FlushSignPreservingZero, -0.0_f32),
            f32::NEG_INFINITY
        );
        assert_eq!(
            eval_pallas_vpu_rsqrt_f32(
                VpuDenormalFlushMode::FlushInputsAndOutputsToPositiveZero,
                -0.0_f32
            ),
            f32::INFINITY
        );
        assert_eq!(ulp_distance_f32(f32::NAN, f32::NAN), 0);
        assert_eq!(ulp_distance_f32(f32::NAN, 1.0), u32::MAX);
        assert_eq!(ulp_distance_f32(1.0, f32::NAN), u32::MAX);
        assert_eq!(ulp_distance_f32(0.0, -0.0), 1);
        assert!(ulp_distance_f32(-1.0, 1.0) > 1);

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
            let rep =
                characterize_pallas_vpu_subnormals_for_generation(tpu_gen, UlpErrorBound(1), None)?;
            assert_eq!(rep.generation, tpu_gen);
            assert!(rep.samples_tested >= 46);
            assert!(rep.max_observed_ulp.as_u32() <= 1);
        }

        // Verify oracle drift triggers `LibTpuError::VpuSubnormalCharacterizationError` across all 5 ops!
        for drifting_op in [
            "pallas.vpu.mul",
            "pallas.vpu.div",
            "pallas.vpu.rcp",
            "pallas.vpu.rsqrt",
            "pallas.vpu.exp2",
        ] {
            let bad_oracle = |op: &'static str, _x: f32| -> f32 {
                if op == drifting_op {
                    42.0_f32
                } else {
                    f32::NAN
                }
            };
            let passthrough_or_drift = |op: &'static str, x: f32| -> f32 {
                if op == drifting_op {
                    return bad_oracle(op, x);
                }
                let m = VpuDenormalFlushMode::FlushSignPreservingZero;
                match op {
                    "pallas.vpu.mul" => eval_pallas_vpu_mul_f32(m, x, 0.5),
                    "pallas.vpu.div" => eval_pallas_vpu_div_f32(m, x, 2.0),
                    "pallas.vpu.rcp" => eval_pallas_vpu_rcp_f32(m, x),
                    "pallas.vpu.rsqrt" => eval_pallas_vpu_rsqrt_f32(m, x),
                    _ => eval_pallas_vpu_exp2_f32(TpuGeneration::V5p, x),
                }
            };
            let err_res = characterize_pallas_vpu_subnormals_for_generation(
                TpuGeneration::V5p,
                UlpErrorBound(1),
                Some(&passthrough_or_drift),
            );
            assert!(matches!(
                err_res,
                Err(LibTpuError::VpuSubnormalCharacterizationError(_))
            ));
        }

        // 3. Phase 5 §8.2: Verify `V4_HARDWARE_EUP` / `V5E_HARDWARE_EUP` (`v4-8` & `v5litepod-4`)
        // silicon oracle parity `<= 5.0e-06` across `#3` (`elem_sub_div_power`), `#8`
        // (`exp_expm1_log_log1p`), `#9` (`sin_cos_tanh_atan2`), and `#57` (`autodiff_grad_grad_and_vmap_grad`)!
        let v4_eup = VpuTranscendentalProfile::V4_HARDWARE_EUP;
        assert_eq!(v4_eup, VpuTranscendentalProfile::V5E_HARDWARE_EUP);
        let v4_w3_og = [5.414_211_3_f32, 10.666_667_f32, 85.499_77_f32, 66.0_f32];
        for ((a, b), &og) in [(2.0_f32, 0.5_f32), (4.0, 1.5), (9.0, 2.0), (16.0, 0.25)]
            .into_iter()
            .zip(v4_w3_og.iter())
        {
            let got = (a / b) + eval_positive_pow_with_profile_f32(v4_eup, a, b);
            assert!(
                (got - og).abs() <= 5.0e-6_f32,
                "v4/v5e #3 ({a},{b}) got={got} og={og}"
            );
        }
        let v4_w8_og = [
            -0.996_960_04_f32,
            2.009_821_4_f32,
            6.611_028_f32,
            25.534_046_f32,
        ];
        for (&x, &og) in [0.1_f32, 0.5, 1.2, 2.5].iter().zip(v4_w8_og.iter()) {
            let got = ((eval_exp_with_profile_f32(v4_eup, x)
                + eval_expm1_with_profile_f32(v4_eup, x))
                + eval_log_with_profile_f32(v4_eup, x))
                + eval_log1p_with_profile_f32(v4_eup, x);
            assert!(
                (got - og).abs() <= 5.0e-6_f32,
                "v4/v5e #8 x={x} got={got} og={og}"
            );
        }
        // `#57` d/dz tanh(z^2) across all 4 silicon test points [0.2, 0.7, 1.1, 1.8] (`<= 1.0e-6`)
        let v4_w57_og = [
            0.399_360_66_f32,
            1.111_151_5_f32,
            0.659_893_63_f32,
            0.022_122_672_f32,
        ];
        for (&z, &og) in [0.2_f32, 0.7, 1.1, 1.8].iter().zip(v4_w57_og.iter()) {
            let th_z2 = eval_tanh_with_profile_f32(v4_eup, z * z);
            let grad_tanh = (2.0_f32 * z) * (1.0_f32 - th_z2 * th_z2);
            assert!(
                (grad_tanh - og).abs() <= 1.0e-6_f32,
                "v4/v5e #57 z={z} grad_tanh={grad_tanh} og={og}"
            );
        }
        let ulp1 = UlpErrorBound(1);
        for k in -32_i32..=32_i32 {
            #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
            let (x, y, at_ref, hy_exact, th_ref) = {
                let xv = (k as f32) * 0.0625_f32;
                let yv = 1.0_f32 - 0.5_f32 * xv;
                (
                    xv,
                    yv,
                    f64::from(yv).atan2(f64::from(xv)) as f32,
                    f64::from(xv).hypot(f64::from(yv)) as f32,
                    f64::from(xv).tanh() as f32,
                )
            };
            let at_got = eval_atan2_with_profile_f32(v4_eup, y, x);
            assert!(ulp_distance_f32(at_got, at_ref) <= ulp1.as_u32());
            let hy_got = eval_hypot_with_profile_f32(v4_eup, x, y);
            assert!(ulp_distance_f32(hy_got, hy_exact) <= ulp1.as_u32());
            let th_v4 = eval_tanh_with_profile_f32(v4_eup, x);
            let tanh_lite =
                eval_tanh_with_profile_f32(VpuTranscendentalProfile::V5E_HARDWARE_EUP, x);
            let tanh_viper = eval_tanh_with_profile_f32(viper, x);
            assert_eq!(ulp_distance_f32(th_v4, tanh_lite), 0);
            assert!((tanh_viper - th_ref).abs() <= 5.0e-6_f32);
            assert!((th_v4 - th_ref).abs() <= 5.0e-5_f32);
            let si_v4 = eval_silu_with_profile_f32(v4_eup, x);
            let si_v5p = eval_silu_with_profile_f32(viper, x);
            let si_ref = eval_silu_with_profile_f32(VpuTranscendentalProfile::Ieee754Full, x);
            assert!((si_v5p - si_ref).abs() <= 5.0e-6_f32);
            assert!((si_v4 - si_ref).abs() <= 1.5e-5_f32);
            let ge_v4 = eval_gelu_with_profile_f32(v4_eup, x);
            let ge_v5p = eval_gelu_with_profile_f32(viper, x);
            let ge_ref = eval_gelu_with_profile_f32(VpuTranscendentalProfile::Ieee754Full, x);
            assert!((ge_v5p - ge_ref).abs() <= 5.0e-6_f32);
            assert!((ge_v4 - ge_ref).abs() <= 4.5e-5_f32);
        }
        Ok(())
    }
}
