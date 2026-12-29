//! Validation and strongly-typed accessors for `libtpu==0.0.55` `TpuCompilationEnvironment`
//! compiler flags (`tags 1391..1402`) and `AutoProto.assignment_algorithm_for_computations_without_ordering` (`tag 38`).

use serde::{Deserialize, Serialize};

use libtpu_types::error::{LibTpuError, LibTpuResult};

use super::TpuInitConfig;

/// Strongly-typed `0.0.55` non-sequential buffer assignment algorithm configured via
/// `--xla_tpu_buffer_assignment_non_sequential_algorithm` (`tag 1397` / `AutoProto` `tag 38`).
#[repr(u8)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub enum BufferAssignmentNonSequentialAlgorithm {
    /// Automatic / default XLA-TPU heuristic (`DEFAULT` / `"auto"`).
    #[default]
    Default = 0,
    /// Spatial packing (`AssignmentAlgorithmForComputationsWithoutOrderingProto::SPATIAL = 0`).
    Spatial = 1,
    /// Fast interval merge (`AssignmentAlgorithmForComputationsWithoutOrderingProto::FAST_MERGE = 1`).
    FastMerge = 2,
}

impl BufferAssignmentNonSequentialAlgorithm {
    /// Parses a CLI flag or `AutoProto` enum string into a [`BufferAssignmentNonSequentialAlgorithm`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw flag string (`"DEFAULT"`, `"auto"`, `"SPATIAL"`, `"0"`, `"FAST_MERGE"`, `"1"`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `raw` is not a valid non-sequential algorithm token.
    pub fn from_flag_str(raw: &str) -> LibTpuResult<Self> {
        match raw.trim() {
            "DEFAULT" | "default" | "auto" | "AUTO" => Ok(Self::Default),
            "SPATIAL" | "spatial" | "0" => Ok(Self::Spatial),
            "FAST_MERGE" | "fast_merge" | "1" => Ok(Self::FastMerge),
            other => Err(LibTpuError::InvalidArgument {
                parameter: "xla_tpu_buffer_assignment_non_sequential_algorithm",
                reason: format!(
                    "Expected 'DEFAULT', 'SPATIAL', or 'FAST_MERGE' for 'xla_tpu_buffer_assignment_non_sequential_algorithm', got '{other}'"
                ),
            }),
        }
    }

    /// Returns the canonical `TpuCompilationEnvironment` string representation of `self`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Default => "DEFAULT",
            Self::Spatial => "SPATIAL",
            Self::FastMerge => "FAST_MERGE",
        }
    }
}

/// Parses an `auto_bool` CLI value (`"true"`, `"1"`, `"false"`, `"0"`, `"auto"`) with `default_val` for `"auto"`.
///
/// # Arguments
///
/// * `raw` - Optional raw flag string.
/// * `default_val` - Default boolean returned when unset or `"auto"`.
#[must_use]
fn resolve_auto_bool(raw: Option<&String>, default_val: bool) -> bool {
    match raw.map(|s| s.trim()) {
        Some("true" | "1") => true,
        Some("false" | "0") => false,
        _ => default_val,
    }
}

/// Validates all 7 newly introduced `0.0.55` `TpuCompilationEnvironment` flags (`tags 1391..1402`).
///
/// # Arguments
///
/// * `key` - Normalized CLI flag name without leading `--`.
/// * `value` - Raw string value supplied to the flag.
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if `key` matches a `0.0.55` flag and `value` is malformed.
pub(super) fn validate_v055_flag(key: &str, value: &str) -> LibTpuResult<()> {
    match key {
        "xla_sc_use_agentic_copy_cost_model"
        | "xla_tpu_enable_partial_group_all_reduce_scatter_fusion"
        | "xla_sc_allow_id_dropping"
        | "xla_tpu_enable_fp8xn_rewrite"
        | "xla_tpu_llo_linter_track_strided_dmas"
        | "xla_tpu_lhs_respect_sc_hbm_temporaries" => {
            if !matches!(value.trim(), "true" | "false" | "1" | "0" | "auto") {
                return Err(LibTpuError::InvalidArgument {
                    parameter: "TpuCompilationEnvironment",
                    reason: format!("Expected boolean or 'auto' for '{key}', got '{value}'"),
                });
            }
        }
        "xla_tpu_buffer_assignment_non_sequential_algorithm" => {
            let _ = BufferAssignmentNonSequentialAlgorithm::from_flag_str(value)?;
        }
        _ => {}
    }
    Ok(())
}

impl TpuInitConfig {
    /// Returns whether the `0.0.55` `SparseCore` agentic copy cost model is enabled
    /// (`--xla_sc_use_agentic_copy_cost_model`, `tag 1391`, default `false`).
    #[must_use]
    pub fn sc_use_agentic_copy_cost_model(&self) -> bool {
        resolve_auto_bool(
            self.extra_flags.get("xla_sc_use_agentic_copy_cost_model"),
            false,
        )
    }

    /// Returns whether `0.0.55` partial-group `AllReduce` + `ReduceScatter` fusion is enabled
    /// (`--xla_tpu_enable_partial_group_all_reduce_scatter_fusion`, `tag 1393`, default `true`).
    #[must_use]
    pub fn enable_partial_group_all_reduce_scatter_fusion(&self) -> bool {
        resolve_auto_bool(
            self.extra_flags
                .get("xla_tpu_enable_partial_group_all_reduce_scatter_fusion"),
            true,
        )
    }

    /// Returns whether `0.0.55` `SparseCore` over-capacity ID dropping is enabled
    /// (`--xla_sc_allow_id_dropping`, `tag 1394`, default `false`).
    #[must_use]
    pub fn sc_allow_id_dropping(&self) -> bool {
        resolve_auto_bool(self.extra_flags.get("xla_sc_allow_id_dropping"), false)
    }

    /// Returns the configured `0.0.55` non-sequential buffer assignment algorithm
    /// (`--xla_tpu_buffer_assignment_non_sequential_algorithm`, `tag 1397`, default `Default`).
    #[must_use]
    pub fn buffer_assignment_non_sequential_algorithm(
        &self,
    ) -> BufferAssignmentNonSequentialAlgorithm {
        self.extra_flags
            .get("xla_tpu_buffer_assignment_non_sequential_algorithm")
            .and_then(|v| BufferAssignmentNonSequentialAlgorithm::from_flag_str(v).ok())
            .unwrap_or_default()
    }

    /// Returns whether the `0.0.55` `FP8xN` packed GEMM rewrite pass is enabled
    /// (`--xla_tpu_enable_fp8xn_rewrite`, `tag 1398`, default `true`).
    #[must_use]
    pub fn enable_fp8xn_rewrite(&self) -> bool {
        resolve_auto_bool(self.extra_flags.get("xla_tpu_enable_fp8xn_rewrite"), true)
    }

    /// Returns whether the `0.0.55` LLO linter tracks strided DMAs
    /// (`--xla_tpu_llo_linter_track_strided_dmas`, `tag 1399`, default `true`).
    #[must_use]
    pub fn llo_linter_track_strided_dmas(&self) -> bool {
        resolve_auto_bool(
            self.extra_flags
                .get("xla_tpu_llo_linter_track_strided_dmas"),
            true,
        )
    }

    /// Returns whether the `0.0.55` latency-hiding scheduler accounts for `SparseCore` HBM temporaries
    /// (`--xla_tpu_lhs_respect_sc_hbm_temporaries`, `tag 1402`, default `true`).
    #[must_use]
    pub fn lhs_respect_sc_hbm_temporaries(&self) -> bool {
        resolve_auto_bool(
            self.extra_flags
                .get("xla_tpu_lhs_respect_sc_hbm_temporaries"),
            true,
        )
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! Unit tests for `0.0.55` `TpuCompilationEnvironment` flags (`tags 1391..1402`) and `AutoProto` tag `38`.

    use super::*;
    use crate::proto::TpuCompilationEnvironmentProtoExt as _;

    /// Verifies defaults, CLI overrides, `TpuCompilationEnvironmentProto` wire sync, and invalid rejections.
    #[test]
    fn test_v055_compilation_env_flags_and_auto_proto_tag38() -> LibTpuResult<()> {
        let mut cfg = TpuInitConfig::default();
        assert!(!cfg.sc_use_agentic_copy_cost_model());
        assert!(cfg.enable_partial_group_all_reduce_scatter_fusion());
        assert!(!cfg.sc_allow_id_dropping());
        assert_eq!(
            cfg.buffer_assignment_non_sequential_algorithm(),
            BufferAssignmentNonSequentialAlgorithm::Default
        );
        assert_eq!(
            cfg.buffer_assignment_non_sequential_algorithm().as_str(),
            "DEFAULT"
        );
        assert!(cfg.enable_fp8xn_rewrite());
        assert!(cfg.llo_linter_track_strided_dmas());
        assert!(cfg.lhs_respect_sc_hbm_temporaries());

        cfg.apply_init_args(
            "--xla_sc_use_agentic_copy_cost_model=true \
             --xla_tpu_enable_partial_group_all_reduce_scatter_fusion=false \
             --xla_sc_allow_id_dropping=1 \
             --xla_tpu_buffer_assignment_non_sequential_algorithm=FAST_MERGE \
             --xla_tpu_enable_fp8xn_rewrite=0 \
             --xla_tpu_llo_linter_track_strided_dmas=false \
             --xla_tpu_lhs_respect_sc_hbm_temporaries=auto",
        )?;
        assert!(cfg.sc_use_agentic_copy_cost_model());
        assert!(!cfg.enable_partial_group_all_reduce_scatter_fusion());
        assert!(cfg.sc_allow_id_dropping());
        assert_eq!(
            cfg.buffer_assignment_non_sequential_algorithm(),
            BufferAssignmentNonSequentialAlgorithm::FastMerge
        );
        assert_eq!(
            cfg.buffer_assignment_non_sequential_algorithm().as_str(),
            "FAST_MERGE"
        );
        assert!(!cfg.enable_fp8xn_rewrite());
        assert!(!cfg.llo_linter_track_strided_dmas());
        assert!(cfg.lhs_respect_sc_hbm_temporaries());

        // Wire roundtrip to `TpuCompilationEnvironmentProto` & `get_field_as_string` reflection
        let env_pb = cfg.to_compilation_environment_proto();
        assert_eq!(
            env_pb.get_field_as_string("xla_sc_use_agentic_copy_cost_model"),
            "true"
        );
        assert_eq!(
            env_pb.get_field_as_string("xla_tpu_enable_fp8xn_rewrite"),
            "false"
        );
        assert_eq!(
            env_pb.get_field_as_string("xla_tpu_buffer_assignment_non_sequential_algorithm"),
            "FAST_MERGE"
        );

        let mut cfg_spatial = TpuInitConfig::default();
        cfg_spatial.apply_init_args(
            "--xla_tpu_buffer_assignment_non_sequential_algorithm=SPATIAL \
             --xla_tpu_llo_linter_track_strided_dmas=true",
        )?;
        assert_eq!(
            cfg_spatial
                .buffer_assignment_non_sequential_algorithm()
                .as_str(),
            "SPATIAL"
        );
        let env_spatial = cfg_spatial.to_compilation_environment_proto();
        assert_eq!(
            env_spatial.get_field_as_string("xla_tpu_buffer_assignment_non_sequential_algorithm"),
            "SPATIAL"
        );

        // Negative validation branches
        assert!(
            cfg.apply_init_args("--xla_tpu_enable_fp8xn_rewrite=not_a_bool")
                .is_err()
        );
        assert!(
            cfg.apply_init_args("--xla_tpu_llo_linter_track_strided_dmas=invalid")
                .is_err()
        );
        assert!(
            cfg.apply_init_args("--xla_tpu_buffer_assignment_non_sequential_algorithm=BOGUS_ALGO")
                .is_err()
        );
        assert!(validate_v055_flag("xla_tpu_llo_linter_track_strided_dmas", "nope").is_err());
        assert!(validate_v055_flag("xla_tpu_llo_linter_track_strided_dmas", "true").is_ok());
        assert!(
            validate_v055_flag(
                "xla_tpu_buffer_assignment_non_sequential_algorithm",
                "DEFAULT"
            )
            .is_ok()
        );
        assert!(validate_v055_flag("unrelated_flag", "anything").is_ok());
        Ok(())
    }
}
