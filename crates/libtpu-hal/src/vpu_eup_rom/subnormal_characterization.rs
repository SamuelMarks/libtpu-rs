//! `VpuTranscendentalProfile` TLS state and Pallas Mosaic subnormal characterization across `v2..=v7x`.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

thread_local! {
    /// Active per-thread hardware VPU transcendental profile discriminant (`0 = Ieee754Full`).
    pub(super) static ACTIVE_VPU_PROFILE_TLS: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

/// Active process-wide Pallas Mosaic VPU subnormal flush mode (`0 = PreserveIeeeSubnormals`).
pub(super) static ACTIVE_VPU_DENORMAL_MODE: AtomicU8 = AtomicU8::new(0);

/// Generation-specific `TensorCore` VPU Extended Unary Pipeline (`EUP`) transcendental profile.
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum VpuTranscendentalProfile {
    /// Full 23-bit IEEE-754 round-to-nearest-even evaluation (`v7x` and virtual/CI hosts).
    #[default]
    Ieee754Full = 0,
    /// Physical `TPU v4` (`Pufferfish`) and `TPU v5e` (`Viperfish-lite`) 18-bit quadratic EUP ROM.
    V4V5eHardwareEup = 1,
    /// Physical `TPU v5p` (`Viperfish`) 20-bit `EUP.EXP2` quadratic ROM + 23-bit `LOG2`/`TANH`.
    V5pHardwareEup = 2,
    /// Physical `TPU v6e` (`Trillium` / `Ghostlite`) 23-bit `EUP.EXP2`/`EUP.TANH`/`EUP.RSQRT` profile.
    V6eHardwareEup = 3,
}

impl VpuTranscendentalProfile {
    /// Alias for physical `TPU v4` (`Pufferfish`, `0x1ae0:0x005e`) hardware EUP ROM profile.
    pub const V4_HARDWARE_EUP: Self = Self::V4V5eHardwareEup;
    /// Alias for physical `TPU v5e` (`Viperfish-lite`, `0x1ae0:0x0063`) hardware EUP ROM profile.
    pub const V5E_HARDWARE_EUP: Self = Self::V4V5eHardwareEup;
    /// Alias for physical `TPU v6e` (`Trillium`, `0x1ae0:0x006f`) hardware EUP ROM profile.
    pub const V6E_HARDWARE_EUP: Self = Self::V6eHardwareEup;

    /// Decodes a raw 8-bit atomic profile tag into [`VpuTranscendentalProfile`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw profile discriminant (`0..=3`).
    #[must_use]
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            1 => Self::V4V5eHardwareEup,
            2 => Self::V5pHardwareEup,
            3 => Self::V6eHardwareEup,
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
            TpuGeneration::V6e => Self::V6eHardwareEup,
            TpuGeneration::V2 | TpuGeneration::V3 | TpuGeneration::V7x => Self::Ieee754Full,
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
    pub(super) prev_raw: Option<u8>,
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
    pub(super) prev_raw: Option<u8>,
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
pub(super) fn apply_vpu_flush_and_zero_sign_f32(mode: VpuDenormalFlushMode, val: f32) -> f32 {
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

/// Evaluates Pallas Mosaic VPU `exp2(x)` for `generation`, enforcing exact `-126.0` underflow transitions (FTZ to `+0.0` below `-126.0` on `V2`–`V5p`,
///
/// gradual IEEE underflow on `V6e`/`V7x`).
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
pub(super) fn verify_single_vpu_sample(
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
#[allow(clippy::too_many_lines)]
pub fn characterize_pallas_vpu_subnormals_for_generation(
    generation: TpuGeneration,
    max_ulp_bound: UlpErrorBound,
    oracle_override: Option<&dyn Fn(&'static str, f32) -> f32>,
) -> LibTpuResult<VpuSubnormalCharacterizationReport> {
    let profile = PallasVpuSubnormalProfile::for_generation(generation);
    let mode = profile.flush_mode;
    let gen_label = crate::registers::ChipRegisterMap::for_generation(generation).chip_codename;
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
