//! Protocol Buffers schemas, descriptor reflection, and `XSpace` correlation re-exported from [`libtpu_proto`].

use crate::config::TpuInitConfig;

/// Multi-slice BAR0 PMU & IEEE-1588 PTP/OCS `XSpace` timeline correlation helpers.
///
mod xplane_correlation;

/// TensorFlow / TSL `XPlane` and `Xprof` hardware profiler protobuf types and timeline correlation.
pub mod xplane {
    pub use super::xplane_correlation::*;
    pub use libtpu_proto::xplane::*;
}

pub use self::xplane_correlation::*;
pub use libtpu_proto::*;
pub use libtpu_proto::{deepsea, descriptor, hlo, megascale, pjrt, status_proto, tpu, xla_data};

/// Extension bridging [`TpuCompilationEnvironmentProto`] flag maps onto [`TpuInitConfig`].
pub trait TpuCompilationEnvironmentInitConfigExt {
    /// Exports all explicitly set fields on this [`TpuCompilationEnvironmentProto`] into `config`.
    ///
    /// # Arguments
    ///
    /// * `config` - Target [`TpuInitConfig`] to update.
    fn apply_to_init_config(&self, config: &mut TpuInitConfig);

    /// Exports set fields from `schema_name` on `self` into `config`.
    ///
    /// # Arguments
    ///
    /// * `schema_name` - Fully-qualified protobuf message name.
    /// * `config` - Target [`TpuInitConfig`] to update.
    fn apply_to_init_config_in_schema(&self, schema_name: &str, config: &mut TpuInitConfig);
}

impl TpuCompilationEnvironmentInitConfigExt for TpuCompilationEnvironmentProto {
    fn apply_to_init_config(&self, config: &mut TpuInitConfig) {
        self.apply_to_flag_map(
            &mut config.xla_tpu_scoped_vmem_limit_kib,
            &mut config.extra_flags,
        );
    }

    fn apply_to_init_config_in_schema(&self, schema_name: &str, config: &mut TpuInitConfig) {
        self.apply_to_flag_map_in_schema(
            schema_name,
            &mut config.xla_tpu_scoped_vmem_limit_kib,
            &mut config.extra_flags,
        );
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    #[allow(clippy::wildcard_imports)]
    use super::*;

    #[test]
    fn test_compilation_env_init_config_bridge() {
        let comp_env = TpuCompilationEnvironmentProto::from_cli_flags(
            "--xla_tpu_scoped_vmem_limit_kib=32768 --xla_tpu_custom_extra=hello",
        );
        let mut cfg = TpuInitConfig::default();
        comp_env.apply_to_init_config(&mut cfg);
        assert_eq!(cfg.xla_tpu_scoped_vmem_limit_kib, 32768);
        assert_eq!(
            cfg.extra_flags
                .get("xla_tpu_custom_extra")
                .map(String::as_str),
            Some("hello")
        );
        comp_env.apply_to_init_config_in_schema("nonexistent.Msg", &mut cfg);
    }
}
