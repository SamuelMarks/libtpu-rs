//! Validation and typed accessors for `WebGPU`, `WGSL`, and `WebAssembly` `TpuInitConfig` flags
//! (`--xla_tpu_wgsl_mode` and `--xla_tpu_wgpu_power`).

use libtpu_types::error::LibTpuResult;
use libtpu_types::types::{WgpuPowerPreferenceKind, WgslDispatchMode};

use super::TpuInitConfig;

/// Validates `WebGPU` / `WGSL` CLI and `LIBTPU_INIT_ARGS` flags on [`TpuInitConfig`].
///
/// # Arguments
///
/// * `key` - Normalized flag key without leading `--`.
/// * `value` - Raw flag string value.
///
/// # Errors
///
/// Returns [`libtpu_types::error::LibTpuError::InvalidArgument`] if `key` matches a `WebGPU`/`WGSL` flag and `value` is invalid.
pub(super) fn validate_web_wgsl_flag(key: &str, value: &str) -> LibTpuResult<()> {
    match key {
        "xla_tpu_wgsl_mode" => {
            let _ = WgslDispatchMode::from_flag_str(value)?;
        }
        "xla_tpu_wgpu_power" => {
            let _ = WgpuPowerPreferenceKind::from_flag_str(value)?;
        }
        _ => {}
    }
    Ok(())
}

impl TpuInitConfig {
    /// Returns the configured [`WgslDispatchMode`] (`--xla_tpu_wgsl_mode`, defaulting to [`WgslDispatchMode::Auto`]).
    #[must_use]
    pub fn wgsl_dispatch_mode(&self) -> WgslDispatchMode {
        self.extra_flags
            .get("xla_tpu_wgsl_mode")
            .and_then(|v| WgslDispatchMode::from_flag_str(v).ok())
            .unwrap_or_default()
    }

    /// Returns the configured [`WgpuPowerPreferenceKind`] (`--xla_tpu_wgpu_power`, defaulting to
    /// [`WgpuPowerPreferenceKind::HighPerformance`]).
    #[must_use]
    pub fn wgpu_power_preference(&self) -> WgpuPowerPreferenceKind {
        self.extra_flags
            .get("xla_tpu_wgpu_power")
            .and_then(|v| WgpuPowerPreferenceKind::from_flag_str(v).ok())
            .unwrap_or_default()
    }

    /// Sets `--xla_tpu_wgsl_mode` on `self` to `mode`.
    ///
    /// # Arguments
    ///
    /// * `mode` - Desired [`WgslDispatchMode`].
    pub fn set_wgsl_dispatch_mode(&mut self, mode: WgslDispatchMode) {
        self.extra_flags.insert(
            String::from("xla_tpu_wgsl_mode"),
            String::from(mode.as_str()),
        );
    }

    /// Sets `--xla_tpu_wgpu_power` on `self` to `preference`.
    ///
    /// # Arguments
    ///
    /// * `preference` - Desired [`WgpuPowerPreferenceKind`].
    pub fn set_wgpu_power_preference(&mut self, preference: WgpuPowerPreferenceKind) {
        self.extra_flags.insert(
            String::from("xla_tpu_wgpu_power"),
            String::from(preference.as_str()),
        );
    }

    /// Sets `--xla_tpu_disable_dead_output_elision` on `self`.
    ///
    /// # Arguments
    ///
    /// * `disable` - When `true`, disables dead-output elision for full-matrix contraction parity.
    pub fn set_disable_dead_output_elision(&mut self, disable: bool) {
        self.extra_flags.insert(
            String::from("xla_tpu_disable_dead_output_elision"),
            String::from(if disable { "true" } else { "false" }),
        );
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    #[test]
    fn verifies_web_wgsl_flag_parsing_and_accessors() {
        let mut cfg = TpuInitConfig::default();
        assert_eq!(cfg.wgsl_dispatch_mode(), WgslDispatchMode::Auto);
        assert_eq!(
            cfg.wgpu_power_preference(),
            WgpuPowerPreferenceKind::HighPerformance
        );

        assert!(
            cfg.apply_init_args("--xla_tpu_wgsl_mode=raw_vliw_vm --xla_tpu_wgpu_power=low_power")
                .is_ok()
        );
        assert_eq!(
            cfg.wgsl_dispatch_mode(),
            WgslDispatchMode::RawVliwBitstreamVm
        );
        assert_eq!(
            cfg.wgpu_power_preference(),
            WgpuPowerPreferenceKind::LowPower
        );

        assert!(cfg.apply_init_args("--xla_tpu_wgsl_mode=bad_mode").is_err());
        assert!(
            cfg.apply_init_args("--xla_tpu_wgpu_power=bad_power")
                .is_err()
        );

        cfg.set_wgsl_dispatch_mode(WgslDispatchMode::FusedStructuredKernels);
        cfg.set_wgpu_power_preference(WgpuPowerPreferenceKind::HighPerformance);
        cfg.set_disable_dead_output_elision(true);
        assert_eq!(
            cfg.wgsl_dispatch_mode(),
            WgslDispatchMode::FusedStructuredKernels
        );
        assert_eq!(
            cfg.wgpu_power_preference(),
            WgpuPowerPreferenceKind::HighPerformance
        );
        assert!(cfg.disable_dead_output_elision());
        cfg.set_disable_dead_output_elision(false);
        assert!(!cfg.disable_dead_output_elision());
    }
}
