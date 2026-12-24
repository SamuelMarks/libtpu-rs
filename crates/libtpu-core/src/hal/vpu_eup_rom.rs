//! Calibrated Cloud TPU VPU Extended Unary Pipeline (`EUP`) hardware polynomial ROM models (re-exported from `libtpu-hal`).

use crate::compiler::TpuOpCode;
pub use libtpu_hal::vpu_eup_rom::*;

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
        TpuOpCode::Sqrt => eval_sqrt_with_profile_f32,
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

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    #[allow(clippy::wildcard_imports)]
    use super::*;

    #[test]
    fn test_try_eval_active_f32_eup_unary_op_all_opcodes() {
        let sample_bytes = 1.25_f32.to_le_bytes();
        assert!(try_eval_active_f32_eup_unary_op(TpuOpCode::ExpF32, &sample_bytes).is_none());
        let _guard =
            ScopedVpuTranscendentalProfile::enter(VpuTranscendentalProfile::V4V5eHardwareEup);
        for op in [
            TpuOpCode::ExpF32,
            TpuOpCode::Expm1,
            TpuOpCode::Log,
            TpuOpCode::Log1p,
            TpuOpCode::Sqrt,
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
