//! `current_tpu_runtime_abi.binarypb` and `deepsea_compiler_hash.txt` constants and builders
//! for `libtpu==0.0.55` (`TpuRuntimeAbi` `v168`), `0.0.54` (`v167`), and `0.0.53.x` (`v166`).

/// Official `deepsea_compiler_hash.txt` embedded in `libtpu==0.0.55`.
pub const DEEPSEA_COMPILER_HASH_0_0_55: &str =
    "e3fedae1b04f1445cadc8008bb463434fe254ea86dd467c0b06c3e4e06256b92";

/// Official `deepsea_compiler_hash.txt` embedded in `libtpu==0.0.54`.
pub const DEEPSEA_COMPILER_HASH_0_0_54: &str =
    "f4add8d02efa78807fe870245f26bb6be233a5d2e08452d8d51d1b029045ecb7";

/// Legacy `deepsea_compiler_hash.txt` embedded in `libtpu==0.0.53.1`–`0.0.53.3`, accepted for backward-compatible AOT loads.
pub const LEGACY_DEEPSEA_COMPILER_HASH_0_0_53: &str =
    "f84a06ff88d86dee0671954c599f27eef7633769f4a591870a4e33a1da19ec33";

/// Canonical `base_abi_version` in `current_tpu_runtime_abi.binarypb` (`libtpu==0.0.55`, `TPU_RUNTIME_ABI_V168`).
pub const TPU_RUNTIME_BASE_ABI_VERSION_0_0_55: i64 = 168;

/// Canonical `base_abi_version` in `current_tpu_runtime_abi.binarypb` (`libtpu==0.0.54`, `TPU_RUNTIME_ABI_V167`).
pub const TPU_RUNTIME_BASE_ABI_VERSION_0_0_54: i64 = 167;

/// Canonical `(feature_opcode, version)` entries from `current_tpu_runtime_abi.binarypb` in `libtpu==0.0.54` and `0.0.55`.
pub const TPU_RUNTIME_ABI_FEATURE_MAP_0_0_55: &[(
    crate::types::TpuRuntimeAbiFeatureId,
    crate::types::TpuRuntimeAbiFeatureVersion,
)] = &[
    (
        crate::types::TpuRuntimeAbiFeatureId(0x01),
        crate::types::TpuRuntimeAbiFeatureVersion(1),
    ),
    (
        crate::types::TpuRuntimeAbiFeatureId(0x02),
        crate::types::TpuRuntimeAbiFeatureVersion(1),
    ),
    (
        crate::types::TpuRuntimeAbiFeatureId(0x05),
        crate::types::TpuRuntimeAbiFeatureVersion(3),
    ),
    (
        crate::types::TpuRuntimeAbiFeatureId(0x0b),
        crate::types::TpuRuntimeAbiFeatureVersion(65_537),
    ),
    (
        crate::types::TpuRuntimeAbiFeatureId(0x0d),
        crate::types::TpuRuntimeAbiFeatureVersion(1),
    ),
    (
        crate::types::TpuRuntimeAbiFeatureId(0x0e),
        crate::types::TpuRuntimeAbiFeatureVersion(2),
    ),
    (
        crate::types::TpuRuntimeAbiFeatureId(0x0f),
        crate::types::TpuRuntimeAbiFeatureVersion(2),
    ),
    (
        crate::types::TpuRuntimeAbiFeatureId(0x10),
        crate::types::TpuRuntimeAbiFeatureVersion(131_077),
    ),
    (
        crate::types::TpuRuntimeAbiFeatureId(0xfe),
        crate::types::TpuRuntimeAbiFeatureVersion(1),
    ),
];

/// Backward-compatible alias for [`TPU_RUNTIME_ABI_FEATURE_MAP_0_0_55`] (`0.0.54` and `0.0.55` share identical host-command feature versions).
pub const TPU_RUNTIME_ABI_FEATURE_MAP_0_0_54: &[(
    crate::types::TpuRuntimeAbiFeatureId,
    crate::types::TpuRuntimeAbiFeatureVersion,
)] = TPU_RUNTIME_ABI_FEATURE_MAP_0_0_55;

/// Builds the canonical `hardware_abi_versions` table shared by `current_tpu_runtime_abi.binarypb`.
#[must_use]
fn default_hardware_abi_versions() -> Vec<crate::proto::tpu_runtime_abi_proto::HardwareAbiVersion> {
    vec![
        crate::proto::tpu_runtime_abi_proto::HardwareAbiVersion {
            version: 3,
            variant: String::from("default"),
            chip_config: String::from("pufferfish_megacore_dense"),
            abi_version: 65_537,
        },
        crate::proto::tpu_runtime_abi_proto::HardwareAbiVersion {
            version: 5,
            variant: String::from("default"),
            chip_config: String::from("viperlite"),
            abi_version: 65_537,
        },
        crate::proto::tpu_runtime_abi_proto::HardwareAbiVersion {
            version: 6,
            variant: String::from("default"),
            chip_config: String::from("viperfish_megacore"),
            abi_version: 65_539,
        },
        crate::proto::tpu_runtime_abi_proto::HardwareAbiVersion {
            version: 7,
            variant: String::from("default"),
            chip_config: String::from("ghostlite"),
            abi_version: 65_539,
        },
        crate::proto::tpu_runtime_abi_proto::HardwareAbiVersion {
            version: 8,
            variant: String::from("default"),
            chip_config: String::from("6acc60406_torch"),
            abi_version: 65_539,
        },
    ]
}

/// Builds the `0.0.55` `host_command_abi_versions` table matching `current_tpu_runtime_abi.binarypb`.
#[must_use]
pub fn default_host_command_abi_versions_0_0_55()
-> Vec<crate::proto::TpuRuntimeAbiHostCommandVersionProto> {
    TPU_RUNTIME_ABI_FEATURE_MAP_0_0_55
        .iter()
        .map(
            |&(feat_id, feat_ver)| crate::proto::TpuRuntimeAbiHostCommandVersionProto {
                opcode: i32::try_from(feat_id.0).unwrap_or(0),
                version: i64::from(feat_ver.0),
            },
        )
        .collect()
}

/// Backward-compatible `0.0.54` alias for [`default_host_command_abi_versions_0_0_55`].
#[must_use]
pub fn default_host_command_abi_versions_0_0_54()
-> Vec<crate::proto::TpuRuntimeAbiHostCommandVersionProto> {
    default_host_command_abi_versions_0_0_55()
}

/// Constructs the canonical `0.0.55` [`crate::proto::TpuRuntimeAbiProto`] (`base_abi_version = 168`)
/// matching `current_tpu_runtime_abi.binarypb` in `libtpu==0.0.55`.
#[must_use]
pub fn current_tpu_runtime_abi_proto_0_0_55() -> crate::proto::TpuRuntimeAbiProto {
    crate::proto::TpuRuntimeAbiProto {
        base_abi_version: TPU_RUNTIME_BASE_ABI_VERSION_0_0_55,
        hardware_abi_versions: default_hardware_abi_versions(),
        compiler_hash: String::from(DEEPSEA_COMPILER_HASH_0_0_55),
        host_command_abi_versions: default_host_command_abi_versions_0_0_55(),
    }
}

/// Constructs the `0.0.54` [`crate::proto::TpuRuntimeAbiProto`] (`base_abi_version = 167`)
/// retained for backward-compatible AOT serialization checks.
#[must_use]
pub fn current_tpu_runtime_abi_proto_0_0_54() -> crate::proto::TpuRuntimeAbiProto {
    crate::proto::TpuRuntimeAbiProto {
        base_abi_version: TPU_RUNTIME_BASE_ABI_VERSION_0_0_54,
        hardware_abi_versions: default_hardware_abi_versions(),
        compiler_hash: String::from(DEEPSEA_COMPILER_HASH_0_0_54),
        host_command_abi_versions: default_host_command_abi_versions_0_0_54(),
    }
}

/// Returns `true` when `compiler_hash` matches `libtpu==0.0.55`, `0.0.54`, or a backward-compatible `0.0.53.x` hash.
///
/// # Arguments
///
/// * `compiler_hash` - Compiler hash string embedded in a serialized `TpuCoreProgramAbiProto` or `TpuRuntimeAbiProto`.
#[must_use]
pub fn is_compatible_deepsea_compiler_hash(compiler_hash: &str) -> bool {
    compiler_hash.is_empty()
        || compiler_hash == DEEPSEA_COMPILER_HASH_0_0_55
        || compiler_hash == DEEPSEA_COMPILER_HASH_0_0_54
        || compiler_hash == LEGACY_DEEPSEA_COMPILER_HASH_0_0_53
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! Unit tests for `0.0.55` and `0.0.54` `TpuRuntimeAbiProto` builders and compiler hash compatibility.

    use super::*;

    /// Verifies `current_tpu_runtime_abi_proto_0_0_55` (`v168`), `0.0.54` (`v167`), and hash checks.
    #[test]
    fn test_runtime_abi_0_0_55_and_backward_compat_hashes() {
        let abi55 = current_tpu_runtime_abi_proto_0_0_55();
        assert_eq!(abi55.base_abi_version, 168);
        assert_eq!(abi55.compiler_hash, DEEPSEA_COMPILER_HASH_0_0_55);
        assert_eq!(abi55.hardware_abi_versions.len(), 5);
        assert_eq!(abi55.host_command_abi_versions.len(), 9);

        let abi54 = current_tpu_runtime_abi_proto_0_0_54();
        assert_eq!(abi54.base_abi_version, 167);
        assert_eq!(abi54.compiler_hash, DEEPSEA_COMPILER_HASH_0_0_54);

        assert!(is_compatible_deepsea_compiler_hash(""));
        assert!(is_compatible_deepsea_compiler_hash(
            DEEPSEA_COMPILER_HASH_0_0_55
        ));
        assert!(is_compatible_deepsea_compiler_hash(
            DEEPSEA_COMPILER_HASH_0_0_54
        ));
        assert!(is_compatible_deepsea_compiler_hash(
            LEGACY_DEEPSEA_COMPILER_HASH_0_0_53
        ));
        assert!(!is_compatible_deepsea_compiler_hash("incompatible_hash"));
    }
}
