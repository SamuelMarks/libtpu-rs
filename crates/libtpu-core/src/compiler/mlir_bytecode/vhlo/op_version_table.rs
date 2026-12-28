//! 141-op `VHLO_OP_SPECS` version registry, `vhlo <-> stablehlo` passes, and portable artifacts.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Specification entry for one of the 126 upstream `VHLO_*OpV*` operations in `VhloOps.td`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VhloOpSpec {
    /// Fully-qualified `vhlo` operation name (e.g., `"vhlo.dot_general_v2"`).
    pub vhlo_name: &'static str,
    /// Target dialect after upgrading (`DialectKind::Func` for `func_v1`/`call_v1`, else `DialectKind::StableHlo`).
    pub target_dialect: DialectKind,
    /// Canonical `stablehlo` or `func` unqualified mnemonic (e.g., `"dot_general"`).
    pub stablehlo_mnemonic: &'static str,
    /// Operation version suffix (`1` for `_v1`, `2` for `_v2`).
    pub op_version: u8,
    /// Minimum `VhloVersion` supporting this exact versioned operation.
    pub min_version: VhloVersion,
}

/// Constructs a `v1` [`VhloOpSpec`] valid from [`VhloVersion::MIN_SUPPORTED`] (`0.9.0`).
macro_rules! op_v1 {
    ($vhlo_name:expr, $mnemonic:expr) => {
        VhloOpSpec {
            vhlo_name: $vhlo_name,
            target_dialect: DialectKind::StableHlo,
            stablehlo_mnemonic: $mnemonic,
            op_version: 1,
            min_version: VhloVersion::MIN_SUPPORTED,
        }
    };
}

/// Constructs a `v2` [`VhloOpSpec`] valid starting at `$min_version`.
macro_rules! op_v2 {
    ($vhlo_name:expr, $mnemonic:expr, $min_version:expr) => {
        VhloOpSpec {
            vhlo_name: $vhlo_name,
            target_dialect: DialectKind::StableHlo,
            stablehlo_mnemonic: $mnemonic,
            op_version: 2,
            min_version: $min_version,
        }
    };
}

/// Constructs a `v3` [`VhloOpSpec`] valid starting at `$min_version`.
macro_rules! op_v3 {
    ($vhlo_name:expr, $mnemonic:expr, $min_version:expr) => {
        VhloOpSpec {
            vhlo_name: $vhlo_name,
            target_dialect: DialectKind::StableHlo,
            stablehlo_mnemonic: $mnemonic,
            op_version: 3,
            min_version: $min_version,
        }
    };
}

/// Strips a trailing `"_v<digits>"` version suffix (`_v1`, `_v2`, `_v3`, ...) from a VHLO mnemonic.
///
/// # Arguments
///
/// * `mnemonic` - Potentially version-suffixed VHLO mnemonic.
#[must_use]
fn strip_vhlo_version_suffix(mnemonic: &str) -> &str {
    mnemonic
        .rsplit_once("_v")
        .filter(|(_, ver)| ver.parse::<u16>().is_ok())
        .map_or(mnemonic, |(stem, _)| stem)
}

/// Complete 141-entry versioned table covering all `VHLO_*OpV*` operations (`v1`..`v3` evolutions) from `openxla/stablehlo/dialect/VhloOps.td`.
pub const VHLO_OP_SPECS: &[VhloOpSpec] = &[
    op_v1!("vhlo.abs_v1", "abs"),
    op_v1!("vhlo.add_v1", "add"),
    op_v1!("vhlo.after_all_v1", "after_all"),
    op_v1!("vhlo.all_gather_v1", "all_gather"),
    op_v2!("vhlo.all_gather_v2", "all_gather", VhloVersion::V1_1_0),
    op_v1!("vhlo.all_reduce_v1", "all_reduce"),
    op_v2!("vhlo.all_reduce_v2", "all_reduce", VhloVersion::V1_1_0),
    op_v1!("vhlo.all_to_all_v1", "all_to_all"),
    op_v2!("vhlo.all_to_all_v2", "all_to_all", VhloVersion::V1_1_0),
    op_v1!("vhlo.and_v1", "and"),
    op_v1!("vhlo.atan2_v1", "atan2"),
    op_v1!("vhlo.batch_norm_grad_v1", "batch_norm_grad"),
    op_v1!("vhlo.batch_norm_inference_v1", "batch_norm_inference"),
    op_v1!("vhlo.batch_norm_training_v1", "batch_norm_training"),
    op_v1!("vhlo.bitcast_convert_v1", "bitcast_convert"),
    op_v1!("vhlo.broadcast_in_dim_v1", "broadcast_in_dim"),
    op_v1!("vhlo.broadcast_v1", "broadcast"),
    VhloOpSpec {
        vhlo_name: "vhlo.call_v1",
        target_dialect: DialectKind::Func,
        stablehlo_mnemonic: "call",
        op_version: 1,
        min_version: VhloVersion::MIN_SUPPORTED,
    },
    op_v1!("vhlo.case_v1", "case"),
    op_v1!("vhlo.cbrt_v1", "cbrt"),
    op_v2!("vhlo.cbrt_v2", "cbrt", VhloVersion::V1_9_0),
    op_v1!("vhlo.ceil_v1", "ceil"),
    op_v1!("vhlo.cholesky_v1", "cholesky"),
    op_v1!("vhlo.clamp_v1", "clamp"),
    op_v1!("vhlo.collective_broadcast_v1", "collective_broadcast"),
    op_v1!("vhlo.collective_permute_v1", "collective_permute"),
    op_v2!(
        "vhlo.collective_permute_v2",
        "collective_permute",
        VhloVersion::V1_3_0
    ),
    op_v1!("vhlo.compare_v1", "compare"),
    op_v1!("vhlo.complex_v1", "complex"),
    op_v1!("vhlo.composite_v1", "composite"),
    op_v1!("vhlo.compute_reshape_shape_v1", "compute_reshape_shape"),
    op_v1!("vhlo.concatenate_v1", "concatenate"),
    op_v1!("vhlo.constant_v1", "constant"),
    op_v1!("vhlo.convert_v1", "convert"),
    op_v1!("vhlo.convolution_v1", "convolution"),
    op_v1!("vhlo.cosine_v1", "cosine"),
    op_v2!("vhlo.cosine_v2", "cosine", VhloVersion::V1_9_0),
    op_v1!("vhlo.count_leading_zeros_v1", "count_leading_zeros"),
    op_v1!("vhlo.create_token_v1", "create_token"),
    op_v1!("vhlo.cross-replica-sum_v1", "cross-replica-sum"),
    op_v1!("vhlo.cstr_reshapable_v1", "cstr_reshapable"),
    op_v1!("vhlo.custom_call_v1", "custom_call"),
    op_v2!("vhlo.custom_call_v2", "custom_call", VhloVersion::V1_3_0),
    op_v1!("vhlo.divide_v1", "divide"),
    op_v1!("vhlo.dot_general_v1", "dot_general"),
    op_v2!("vhlo.dot_general_v2", "dot_general", VhloVersion::V1_6_0),
    op_v3!("vhlo.dot_general_v3", "dot_general", VhloVersion::V1_27_1),
    op_v1!("vhlo.dot_v1", "dot"),
    op_v1!(
        "vhlo.dynamic_broadcast_in_dim_v1",
        "dynamic_broadcast_in_dim"
    ),
    op_v1!("vhlo.dynamic_conv_v1", "dynamic_conv"),
    op_v1!("vhlo.dynamic_gather_v1", "dynamic_gather"),
    op_v2!(
        "vhlo.dynamic_gather_v2",
        "dynamic_gather",
        VhloVersion::V1_1_0
    ),
    op_v1!("vhlo.dynamic_iota_v1", "dynamic_iota"),
    op_v1!("vhlo.dynamic_pad_v1", "dynamic_pad"),
    op_v1!("vhlo.dynamic_reshape_v1", "dynamic_reshape"),
    op_v1!("vhlo.dynamic_slice_v1", "dynamic_slice"),
    op_v1!("vhlo.dynamic_update_slice_v1", "dynamic_update_slice"),
    op_v1!("vhlo.einsum_v1", "einsum"),
    op_v1!("vhlo.exponential_minus_one_v1", "exponential_minus_one"),
    op_v2!(
        "vhlo.exponential_minus_one_v2",
        "exponential_minus_one",
        VhloVersion::V1_9_0
    ),
    op_v1!("vhlo.exponential_v1", "exponential"),
    op_v2!("vhlo.exponential_v2", "exponential", VhloVersion::V1_9_0),
    op_v1!("vhlo.fft_v1", "fft"),
    op_v1!("vhlo.floor_v1", "floor"),
    VhloOpSpec {
        vhlo_name: "vhlo.func_v1",
        target_dialect: DialectKind::Func,
        stablehlo_mnemonic: "func",
        op_version: 1,
        min_version: VhloVersion::MIN_SUPPORTED,
    },
    op_v1!("vhlo.gather_v1", "gather"),
    op_v2!("vhlo.gather_v2", "gather", VhloVersion::V1_6_0),
    op_v1!("vhlo.get_dimension_size_v1", "get_dimension_size"),
    op_v1!("vhlo.get_tuple_element_v1", "get_tuple_element"),
    op_v1!("vhlo.if_v1", "if"),
    op_v1!("vhlo.imag_v1", "imag"),
    op_v1!("vhlo.infeed_v1", "infeed"),
    op_v1!("vhlo.iota_v1", "iota"),
    op_v1!("vhlo.is_finite_v1", "is_finite"),
    op_v1!("vhlo.log_plus_one_v1", "log_plus_one"),
    op_v2!("vhlo.log_plus_one_v2", "log_plus_one", VhloVersion::V1_9_0),
    op_v1!("vhlo.log_v1", "log"),
    op_v2!("vhlo.log_v2", "log", VhloVersion::V1_9_0),
    op_v1!("vhlo.logistic_v1", "logistic"),
    op_v2!("vhlo.logistic_v2", "logistic", VhloVersion::V1_9_0),
    op_v1!("vhlo.map_v1", "map"),
    op_v1!("vhlo.maximum_v1", "maximum"),
    op_v1!("vhlo.minimum_v1", "minimum"),
    op_v1!("vhlo.multiply_v1", "multiply"),
    op_v1!("vhlo.negate_v1", "negate"),
    op_v1!("vhlo.not_v1", "not"),
    op_v1!("vhlo.optimization_barrier_v1", "optimization_barrier"),
    op_v1!("vhlo.or_v1", "or"),
    op_v1!("vhlo.outfeed_v1", "outfeed"),
    op_v1!("vhlo.pad_v1", "pad"),
    op_v1!("vhlo.partition_id_v1", "partition_id"),
    op_v1!("vhlo.population_count_v1", "population_count"),
    op_v1!("vhlo.power_v1", "power"),
    op_v1!("vhlo.real_dynamic_slice_v1", "real_dynamic_slice"),
    op_v1!("vhlo.real_v1", "real"),
    op_v1!("vhlo.recv_v1", "recv"),
    op_v1!("vhlo.reduce_precision_v1", "reduce_precision"),
    op_v1!("vhlo.reduce_scatter_v1", "reduce_scatter"),
    op_v2!(
        "vhlo.reduce_scatter_v2",
        "reduce_scatter",
        VhloVersion::V1_3_0
    ),
    op_v1!("vhlo.reduce_v1", "reduce"),
    op_v1!("vhlo.reduce_window_v1", "reduce_window"),
    op_v1!("vhlo.remainder_v1", "remainder"),
    op_v1!("vhlo.replica_id_v1", "replica_id"),
    op_v1!("vhlo.reshape_v1", "reshape"),
    VhloOpSpec {
        vhlo_name: "vhlo.return_v1",
        target_dialect: DialectKind::Func,
        stablehlo_mnemonic: "return",
        op_version: 1,
        min_version: VhloVersion::MIN_SUPPORTED,
    },
    op_v1!("vhlo.reverse_v1", "reverse"),
    op_v1!("vhlo.rng_bit_generator_v1", "rng_bit_generator"),
    op_v1!("vhlo.rng_v1", "rng"),
    op_v1!("vhlo.round_nearest_afz_v1", "round_nearest_afz"),
    op_v1!("vhlo.round_nearest_even_v1", "round_nearest_even"),
    op_v1!("vhlo.rsqrt_v1", "rsqrt"),
    op_v2!("vhlo.rsqrt_v2", "rsqrt", VhloVersion::V1_9_0),
    op_v1!("vhlo.scatter_v1", "scatter"),
    op_v1!("vhlo.select_and_scatter_v1", "select_and_scatter"),
    op_v1!("vhlo.select_v1", "select"),
    op_v1!("vhlo.send_v1", "send"),
    op_v1!("vhlo.set_dimension_size_v1", "set_dimension_size"),
    op_v1!("vhlo.shift_left_v1", "shift_left"),
    op_v1!("vhlo.shift_right_arithmetic_v1", "shift_right_arithmetic"),
    op_v1!("vhlo.shift_right_logical_v1", "shift_right_logical"),
    op_v1!("vhlo.sign_v1", "sign"),
    op_v1!("vhlo.sine_v1", "sine"),
    op_v2!("vhlo.sine_v2", "sine", VhloVersion::V1_9_0),
    op_v1!("vhlo.slice_v1", "slice"),
    op_v1!("vhlo.sort_v1", "sort"),
    op_v1!("vhlo.sqrt_v1", "sqrt"),
    op_v2!("vhlo.sqrt_v2", "sqrt", VhloVersion::V1_9_0),
    op_v1!("vhlo.subtract_v1", "subtract"),
    op_v1!("vhlo.tan_v1", "tan"),
    op_v2!("vhlo.tan_v2", "tan", VhloVersion::V1_9_0),
    op_v1!("vhlo.tanh_v1", "tanh"),
    op_v2!("vhlo.tanh_v2", "tanh", VhloVersion::V1_9_0),
    op_v1!("vhlo.torch_index_select_v1", "torch_index_select"),
    op_v1!("vhlo.transpose_v1", "transpose"),
    op_v1!("vhlo.triangular_solve_v1", "triangular_solve"),
    op_v1!("vhlo.tuple_v1", "tuple"),
    op_v1!("vhlo.unary_einsum_v1", "unary_einsum"),
    op_v1!("vhlo.uniform_dequantize_v1", "uniform_dequantize"),
    op_v1!("vhlo.uniform_quantize_v1", "uniform_quantize"),
    op_v1!("vhlo.while_v1", "while"),
    op_v1!("vhlo.xor_v1", "xor"),
];

/// Looks up a [`VhloOpSpec`] by its exact `"vhlo.<mnemonic>_v<N>"` name across all versioned entries.
///
/// # Arguments
///
/// * `vhlo_name` - Fully-qualified VHLO operation name (e.g., `"vhlo.dot_general_v2"`).
#[must_use]
pub fn lookup_vhlo_op_by_name(vhlo_name: &str) -> Option<&'static VhloOpSpec> {
    VHLO_OP_SPECS
        .iter()
        .find(|spec| spec.vhlo_name == vhlo_name)
}

/// Selects the highest-versioned [`VhloOpSpec`] compatible with `target_version` for a `stablehlo` / `func` mnemonic.
///
/// # Arguments
///
/// * `mnemonic` - Canonical `stablehlo` or `func` mnemonic (e.g., `"dot_general"`, `"add"`, `"return"`).
/// * `target_version` - Requested portable artifact [`VhloVersion`].
///
/// # Errors
///
/// Returns [`LibTpuError::CompilationFailed`] if `target_version < VhloVersion::MIN_SUPPORTED` or
/// `mnemonic` has no legal `vhlo` counterpart at `target_version`.
pub fn select_vhlo_op_for_stablehlo(
    mnemonic: &str,
    target_version: VhloVersion,
) -> LibTpuResult<&'static VhloOpSpec> {
    if !target_version.is_supported() {
        return Err(LibTpuError::CompilationFailed {
            reason: format!(
                "Unsupported target VHLO version {target_version} (minimum is {})",
                VhloVersion::MIN_SUPPORTED
            ),
        });
    }
    let clean = strip_vhlo_version_suffix(mnemonic);
    let best = VHLO_OP_SPECS
        .iter()
        .filter(|spec| spec.stablehlo_mnemonic == clean && spec.min_version <= target_version)
        .max_by_key(|spec| spec.op_version);
    best.ok_or_else(|| LibTpuError::CompilationFailed {
        reason: format!("Operation '{mnemonic}' cannot be downgraded to VHLO v{target_version}"),
    })
}

/// Recursively upgrades `vhlo` operations inside an [`AstRegion`] to canonical `stablehlo` / `func` operations.
///
/// # Arguments
///
/// * `region` - Mutable [`AstRegion`] to upgrade.
pub(super) fn upgrade_vhlo_region(region: &mut AstRegion) {
    for block in &mut region.blocks {
        for op in &mut block.operations {
            upgrade_vhlo_op(op);
        }
    }
}

/// Upgrades a single [`AstOperation`] from `DialectKind::Vhlo` (or `_v1`/`_v2` mnemonics) to `stablehlo` / `func`.
///
/// # Arguments
///
/// * `op` - Mutable [`AstOperation`] to upgrade.
pub(super) fn upgrade_vhlo_op(op: &mut AstOperation) {
    for region in &mut op.regions {
        upgrade_vhlo_region(region);
    }
    if op.dialect == DialectKind::Vhlo {
        let candidate = format!("vhlo.{}", op.mnemonic);
        if let Some(spec) = lookup_vhlo_op_by_name(&candidate) {
            op.dialect = spec.target_dialect;
            op.mnemonic = String::from(spec.stablehlo_mnemonic);
        } else {
            let stripped = strip_vhlo_version_suffix(&op.mnemonic);
            op.dialect = if matches!(stripped, "return" | "call" | "func") {
                DialectKind::Func
            } else {
                DialectKind::StableHlo
            };
            op.mnemonic = String::from(stripped);
        }
        let elem_ty = op
            .signature
            .results
            .iter()
            .chain(&op.signature.inputs)
            .next()
            .map_or(ElementType::F32, MlirType::element_type);
        op.op_kind = classify_ast_operation(
            op.dialect,
            &op.mnemonic,
            elem_ty,
            &op.attributes,
            &op.regions,
        );
    }
}

/// Upgrades all `vhlo` (`v0.9.0`–`v1.11.0+`) operations, regions, and CHLO ops in `module` into canonical `stablehlo` + `func`.
///
/// # Arguments
///
/// * `module` - Mutable [`AstModule`] to upgrade in place.
///
/// # Errors
///
/// Returns [`LibTpuError::CompilationFailed`] if module-level `vhlo.version` metadata specifies an unsupported version `< 0.9.0`.
pub fn upgrade_vhlo_to_stablehlo(module: &mut AstModule) -> LibTpuResult<()> {
    if let Some(ver_str) = module
        .attributes
        .get("vhlo.version")
        .and_then(MlirAttribute::as_str)
    {
        let ver = VhloVersion::parse_str(ver_str)?;
        if !ver.is_supported() {
            return Err(LibTpuError::CompilationFailed {
                reason: format!("VHLO module version {ver} is older than minimum 0.9.0"),
            });
        }
    }
    module.attributes.remove("vhlo.version");
    for func in &mut module.functions {
        upgrade_vhlo_region(&mut func.body);
    }
    for op in &mut module.top_level_operations {
        upgrade_vhlo_op(op);
    }
    legalize_chlo_in_ast_module(module);
    Ok(())
}

/// Recursively downgrades `stablehlo` / `func` operations inside an [`AstRegion`] to version-checked `vhlo` operations.
///
/// # Arguments
///
/// * `region` - Mutable [`AstRegion`] to downgrade.
/// * `target_version` - Target [`VhloVersion`].
pub(super) fn downgrade_region_to_vhlo(
    region: &mut AstRegion,
    target_version: VhloVersion,
) -> LibTpuResult<()> {
    for block in &mut region.blocks {
        for op in &mut block.operations {
            downgrade_op_to_vhlo(op, target_version)?;
        }
    }
    Ok(())
}

/// Downgrades a single [`AstOperation`] to `DialectKind::Vhlo` at `target_version`.
///
/// # Arguments
///
/// * `op` - Mutable [`AstOperation`] to downgrade.
/// * `target_version` - Target [`VhloVersion`].
pub(super) fn downgrade_op_to_vhlo(
    op: &mut AstOperation,
    target_version: VhloVersion,
) -> LibTpuResult<()> {
    for region in &mut op.regions {
        downgrade_region_to_vhlo(region, target_version)?;
    }
    if matches!(
        op.dialect,
        DialectKind::StableHlo | DialectKind::Mhlo | DialectKind::Func | DialectKind::Vhlo
    ) {
        let spec = select_vhlo_op_for_stablehlo(&op.mnemonic, target_version)?;
        op.dialect = DialectKind::Vhlo;
        op.mnemonic = String::from(
            spec.vhlo_name
                .strip_prefix("vhlo.")
                .unwrap_or(spec.vhlo_name),
        );
    }
    Ok(())
}

/// Downgrades a canonical `stablehlo` [`AstModule`] into a version-pinned `vhlo` [`AstModule`] (`v0.9.0`–`v1.11.0+`).
///
/// # Arguments
///
/// * `module` - Source [`AstModule`] containing `stablehlo` / `chlo` / `func` operations.
/// * `target_version` - Target portable [`VhloVersion`].
///
/// # Errors
///
/// Returns [`LibTpuError::CompilationFailed`] if `target_version < 0.9.0` or any operation cannot be represented in `target_version`.
pub fn downgrade_stablehlo_to_vhlo(
    module: &AstModule,
    target_version: VhloVersion,
) -> LibTpuResult<AstModule> {
    if !target_version.is_supported() {
        return Err(LibTpuError::CompilationFailed {
            reason: format!("Target VHLO version {target_version} is below minimum 0.9.0"),
        });
    }
    let mut cloned = module.clone();
    crate::compiler::chlo::decompose_chlo_module(&mut cloned);
    for func in &mut cloned.functions {
        downgrade_region_to_vhlo(&mut func.body, target_version)?;
    }
    for op in &mut cloned.top_level_operations {
        downgrade_op_to_vhlo(op, target_version)?;
    }
    cloned.attributes.insert(
        String::from("vhlo.version"),
        MlirAttribute::String(target_version.to_string()),
    );
    Ok(cloned)
}

/// Serializes a `stablehlo` [`AstModule`] into an upstream `ML\xefR` v6 portable `vhlo` bytecode artifact
/// embedding `target_version` inside Section `7` (`kDialectVersions`).
///
/// # Arguments
///
/// * `module` - Source [`AstModule`] to downgrade and encode.
/// * `target_version` - Target portable [`VhloVersion`] (`v0.9.0`–`v1.11.0+`).
///
/// # Errors
///
/// Returns [`LibTpuError`] if `module` cannot be downgraded to `target_version`.
pub fn serialize_portable_vhlo_artifact(
    module: &AstModule,
    target_version: VhloVersion,
) -> LibTpuResult<Vec<u8>> {
    let vhlo_mod = downgrade_stablehlo_to_vhlo(module, target_version)?;
    Ok(MlirBytecodeHeader::encode_portable_vhlo_ast(
        &vhlo_mod,
        target_version,
    ))
}

/// Deserializes an `ML\xefR` portable `vhlo` bytecode artifact,
///
/// extracting its `VhloVersion` from Section `7` (`kDialectVersions`) and upgrading the module to canonical `stablehlo` + `func`.
///
/// # Arguments
///
/// * `bytes` - Raw `ML\xefR` portable artifact bytes.
///
/// # Errors
///
/// Returns [`LibTpuError`] if `bytes` is not a valid MLIR bytecode container or has an unsupported `VhloVersion`.
pub fn deserialize_portable_vhlo_artifact(bytes: &[u8]) -> LibTpuResult<(VhloVersion, AstModule)> {
    let hdr = MlirBytecodeHeader::decode(bytes)?;
    let version = if let Some(sec7) = hdr
        .sections
        .iter()
        .rfind(|s| s.section_id == MlirSectionId::DialectVersions.as_u8())
    {
        VhloVersion::decode_dialect_version(&sec7.data)?
    } else {
        VhloVersion::CURRENT
    };
    if !version.is_supported() {
        return Err(LibTpuError::CompilationFailed {
            reason: format!("Unsupported portable artifact VHLO version {version}"),
        });
    }
    let mut ast_mod = hdr.to_ast_module();
    upgrade_vhlo_to_stablehlo(&mut ast_mod)?;
    Ok((version, ast_mod))
}
