//! `libtpu==0.0.55` compiler lowering extensions (`Phase 4` §7.1 & §7.2):
//!
//! - Multi-axis `BlockScalingConfig::ScaleSubdimensions` (`TensorBlockScalingConfig.scale_subdimensions`, tag `6`)
//!   sub-block `MXFP8` / `MXFP4` + `F8E8M0FNU` contraction decoding and evaluation (`StableHLO` `v1.27.4` / `JAX 0.12.2`).
//! - Mosaic / Pallas `tpu` container serialization version validation up to
//!   [`MosaicDialectVersion::MAX_SUPPORTED_0_0_55`] (`v24`, supporting `v23`/`v24`) returning
//!   [`LibTpuError::MosaicDialectVersionUnsupported`] when exceeded.
//! - LLO structured annotation payloads [`DmaLocalityAnnotationProto`] and [`RoutingTableIndexAnnotationProto`]
//!   lowering into [`LloBundle`] with `--xla_tpu_llo_linter_track_strided_dmas` (`tag 1399`),
//!   `--xla_tpu_enable_fp8xn_rewrite` (`tag 1398`), and `--xla_tpu_lhs_respect_sc_hbm_temporaries` (`tag 1402`).

use crate::compiler::llo::LloBundle;
use crate::compiler::mlir_bytecode::decode_mlir_prefix_varint;
use crate::config::TpuInitConfig;
use crate::error::{LibTpuError, LibTpuResult};
use crate::hal::emulator::batched_tiled_gemm_f32_with_isa;
use crate::proto::{
    BlockScalingConfig, DmaLocalityAnnotationProto, DmaLocalityAnnotationProtoExt as _,
    RoutingTableIndexAnnotationProto, TensorBlockScalingConfigProto,
};
use crate::types::{DmaLocalityScope, E8m0BlockExponent, ElementType, MosaicDialectVersion};

/// Unpacks a low-precision `MXFP4` (`F4E2M1Fn`) or `MXFP8` (`F8E4M3Fn` | `F8E5M2`) byte slice into `expected_elems` unscaled `f32` values.
///
/// # Arguments
///
/// * `dtype` - Source payload [`ElementType`].
/// * `raw_bytes` - Packed payload byte slice.
/// * `expected_elems` - Expected logical element count.
///
/// # Errors
///
/// Returns [`LibTpuError::IronwoodMxBlockScaleError`] if `dtype` is unsupported or `raw_bytes` has insufficient elements.
fn unpack_mx_payload_f32(
    dtype: ElementType,
    raw_bytes: &[u8],
    expected_elems: usize,
) -> LibTpuResult<Vec<f32>> {
    if !matches!(
        dtype,
        ElementType::F4E2M1Fn | ElementType::F8E4M3Fn | ElementType::F8E5M2
    ) {
        return Err(LibTpuError::IronwoodMxBlockScaleError(Box::new(
            crate::error::IronwoodMxBlockScaleDetail {
                element_dtype: "unsupported",
                scale_dtype: "f8e8m0fnu",
                block_size: 32,
                contraction_k: expected_elems,
                scale_shape: Vec::new(),
                reason: format!("unsupported MX payload dtype {dtype:?}"),
            },
        )));
    }
    let vals_f64 = dtype.unpack_to_f64_vec(raw_bytes);
    if vals_f64.len() < expected_elems {
        return Err(LibTpuError::IronwoodMxBlockScaleError(Box::new(
            crate::error::IronwoodMxBlockScaleDetail {
                element_dtype: "mxfp",
                scale_dtype: "f8e8m0fnu",
                block_size: 32,
                contraction_k: expected_elems,
                scale_shape: vec![vals_f64.len()],
                reason: format!(
                    "MX payload unpacked {} elements, expected {expected_elems}",
                    vals_f64.len()
                ),
            },
        )));
    }
    #[allow(clippy::cast_possible_truncation)]
    Ok(vals_f64
        .into_iter()
        .take(expected_elems)
        .map(|v| v as f32)
        .collect())
}

/// Resolves `(outer_block_span, contracting_k_block_span)` from a `0.0.55` [`TensorBlockScalingConfigProto`].
///
/// Inspects `scale_subdimensions` (`tag 6` in `xla_data.proto`) and `block_sizes` (`tag 5`), falling
/// back to `(1, 32)` (`OCP MX v1.0`) when neither specifies explicit sub-block factors.
///
/// # Arguments
///
/// * `side_cfg` - Optional [`TensorBlockScalingConfigProto`] for `lhs` or `rhs`.
/// * `outer_dim` - Non-contracting matrix extent (`M` for LHS, `N` for RHS).
/// * `inner_k` - Contracting matrix extent `K`.
/// * `is_rhs` - `true` when `side_cfg` describes RHS `[K, N]` (`dimensions = [k_sub, n_sub]`), `false` for LHS `[M, K]`.
///
/// # Errors
///
/// Returns [`LibTpuError::IronwoodMxBlockScaleError`] if any sub-block dimension is `<= 0` or does
/// not evenly divide `(outer_dim, inner_k)`.
pub fn resolve_tensor_block_scale_subdimensions(
    side_cfg: Option<&TensorBlockScalingConfigProto>,
    outer_dim: usize,
    inner_k: usize,
    is_rhs: bool,
) -> LibTpuResult<(usize, usize)> {
    let fail = |reason: String| -> LibTpuError {
        LibTpuError::IronwoodMxBlockScaleError(Box::new(crate::error::IronwoodMxBlockScaleDetail {
            element_dtype: "mxfp",
            scale_dtype: "f8e8m0fnu",
            block_size: 32,
            contraction_k: inner_k,
            scale_shape: vec![outer_dim, inner_k],
            reason,
        }))
    };
    if outer_dim == 0 || inner_k == 0 {
        return Err(fail(format!(
            "BlockScalingConfig::ScaleSubdimensions requires non-zero extents, got outer={outer_dim}, K={inner_k}"
        )));
    }
    let Some(cfg) = side_cfg else {
        if inner_k % 32 != 0 {
            return Err(fail(format!(
                "default MX block size 32 does not divide K={inner_k}"
            )));
        }
        return Ok((1, 32));
    };

    let raw_pair: Option<(i64, i64)> = if let [d0, d1] = cfg.scale_subdimensions.as_slice() {
        let a = d0.dimensions.last().copied().unwrap_or(1);
        let b = d1.dimensions.last().copied().unwrap_or(32);
        Some(if is_rhs { (b, a) } else { (a, b) })
    } else if let [single] = cfg.scale_subdimensions.as_slice() {
        match single.dimensions.as_slice() {
            [a, b] => Some(if is_rhs { (*b, *a) } else { (*a, *b) }),
            [k_only] => Some((1, *k_only)),
            _ => None,
        }
    } else if let [a, b] = cfg.block_sizes.as_slice() {
        Some(if is_rhs { (*b, *a) } else { (*a, *b) })
    } else {
        None
    };

    let (outer_sub_i64, k_sub_i64) = raw_pair.unwrap_or((1, 32));
    let outer_sub = usize::try_from(outer_sub_i64)
        .ok()
        .filter(|&v| v > 0)
        .ok_or_else(|| {
            fail(format!(
                "non-positive outer scale subdimension {outer_sub_i64}"
            ))
        })?;
    let k_sub = usize::try_from(k_sub_i64)
        .ok()
        .filter(|&v| v > 0)
        .ok_or_else(|| {
            fail(format!(
                "non-positive contracting scale subdimension {k_sub_i64}"
            ))
        })?;
    if outer_dim % outer_sub != 0 || inner_k % k_sub != 0 {
        return Err(fail(format!(
            "scale_subdimensions ({outer_sub}, {k_sub}) must divide ({outer_dim}, {inner_k})"
        )));
    }
    Ok((outer_sub, k_sub))
}

/// Evaluates a `0.0.55` `dot_general_v3` block-scaled contraction into `F32` `[M, N]`.
///
/// Uses [`BlockScalingConfig`] (`ScaleSubdimensions` multi-axis `MXFP8` / `MXFP4` + `F8E8M0FNU` shared exponents).
///
/// # Arguments
///
/// * `config` - Decoded `xla.BlockScalingConfig` specifying `lhs` and `rhs` `scale_subdimensions`.
/// * `lhs_dtype` - LHS low-precision payload dtype (`F4E2M1Fn`, `F8E4M3Fn`, or `F8E5M2`).
/// * `lhs_bytes` - Packed LHS `[M, K]` payload bytes.
/// * `lhs_scales` - `F8E8M0FNU` LHS scale bytes of length `(M / lhs_m_sub) * (K / lhs_k_sub)`.
/// * `rhs_dtype` - RHS low-precision payload dtype (`F4E2M1Fn`, `F8E4M3Fn`, or `F8E5M2`).
/// * `rhs_bytes` - Packed RHS `[K, N]` payload bytes.
/// * `rhs_scales` - `F8E8M0FNU` RHS scale bytes of length `(K / rhs_k_sub) * (N / rhs_n_sub)`.
/// * `m` - LHS row count `M`.
/// * `k` - Contracting dimension `K`.
/// * `n` - RHS column count `N`.
///
/// # Errors
///
/// Returns [`LibTpuError::IronwoodMxBlockScaleError`] on invalid `scale_subdimensions`, dtype, or buffer length.
#[allow(clippy::too_many_arguments, clippy::similar_names)]
pub fn eval_dot_general_v3_with_scale_subdimensions(
    config: &BlockScalingConfig,
    lhs_dtype: ElementType,
    lhs_bytes: &[u8],
    lhs_scales: &[u8],
    rhs_dtype: ElementType,
    rhs_bytes: &[u8],
    rhs_scales: &[u8],
    m: usize,
    k: usize,
    n: usize,
) -> LibTpuResult<Vec<f32>> {
    let (lhs_m_sub, lhs_k_sub) =
        resolve_tensor_block_scale_subdimensions(config.lhs.as_ref(), m, k, false)?;
    let (rhs_n_sub, rhs_k_sub) =
        resolve_tensor_block_scale_subdimensions(config.rhs.as_ref(), n, k, true)?;
    let expected_lhs_scales = (m / lhs_m_sub) * (k / lhs_k_sub);
    let expected_rhs_scales = (n / rhs_n_sub) * (k / rhs_k_sub);
    if lhs_scales.len() != expected_lhs_scales || rhs_scales.len() != expected_rhs_scales {
        return Err(LibTpuError::IronwoodMxBlockScaleError(Box::new(
            crate::error::IronwoodMxBlockScaleDetail {
                element_dtype: "mxfp",
                scale_dtype: "f8e8m0fnu",
                block_size: u16::try_from(lhs_k_sub).unwrap_or(32),
                contraction_k: k,
                scale_shape: vec![lhs_scales.len(), rhs_scales.len()],
                reason: format!(
                    "scale lengths ({}, {}) != expected ({expected_lhs_scales}, {expected_rhs_scales})",
                    lhs_scales.len(),
                    rhs_scales.len()
                ),
            },
        )));
    }
    let lhs_k_blocks = k / lhs_k_sub;
    let mut lhs_f32 = unpack_mx_payload_f32(lhs_dtype, lhs_bytes, m * k)?;
    for (row, row_slice) in lhs_f32.chunks_exact_mut(k).enumerate() {
        let mb = row / lhs_m_sub;
        for (kk, val) in row_slice.iter_mut().enumerate() {
            let kb = kk / lhs_k_sub;
            let exp_b = lhs_scales
                .get(mb * lhs_k_blocks + kb)
                .copied()
                .unwrap_or(127);
            *val *= E8m0BlockExponent(exp_b).to_f32_scale();
        }
    }
    let rhs_n_blocks = n / rhs_n_sub;
    let mut rhs_f32 = unpack_mx_payload_f32(rhs_dtype, rhs_bytes, k * n)?;
    for (kk, row_slice) in rhs_f32.chunks_exact_mut(n).enumerate() {
        let kb = kk / rhs_k_sub;
        for (col, val) in row_slice.iter_mut().enumerate() {
            let nb = col / rhs_n_sub;
            let exp_b = rhs_scales
                .get(kb * rhs_n_blocks + nb)
                .copied()
                .unwrap_or(127);
            *val *= E8m0BlockExponent(exp_b).to_f32_scale();
        }
    }
    Ok(batched_tiled_gemm_f32_with_isa(
        &lhs_f32, &rhs_f32, 1, m, k, n, None,
    ))
}

/// Validates a `tpu` Mosaic dialect version byte payload from MLIR Section `1` against
/// [`MosaicDialectVersion::MAX_SUPPORTED_0_0_55`] (`v24`).
///
/// # Arguments
///
/// * `version_blob` - Raw MLIR Section-1 dialect version payload for the `"tpu"` dialect.
///
/// # Errors
///
/// Returns [`LibTpuError::MosaicDialectVersionUnsupported`] if the decoded version is `0` or exceeds `24`.
pub fn validate_mosaic_dialect_version_blob(
    version_blob: &[u8],
) -> LibTpuResult<Option<MosaicDialectVersion>> {
    if version_blob.is_empty() {
        return Ok(None);
    }
    let mut cur = version_blob;
    let Ok(raw_ver) = decode_mlir_prefix_varint(&mut cur) else {
        return Ok(None);
    };
    let ver_u32 = u32::try_from(raw_ver).unwrap_or(u32::MAX);
    MosaicDialectVersion(ver_u32).validate("tpu").map(Some)
}

/// Extracts and validates an optional `"version": <N>` field inside a Pallas/Mosaic `tpu_custom_call`
/// JSON `backend_config` against [`MosaicDialectVersion::MAX_SUPPORTED_0_0_55`] (`v24`).
///
/// # Arguments
///
/// * `backend_config` - JSON `backend_config` string on a `tpu_custom_call` operation.
///
/// # Errors
///
/// Returns [`LibTpuError::MosaicDialectVersionUnsupported`] if `"version"` is `0` or `> 24`.
pub fn validate_mosaic_backend_config_version(
    backend_config: &str,
) -> LibTpuResult<Option<MosaicDialectVersion>> {
    let Some((_, after_ver)) = backend_config.split_once("\"version\"") else {
        return Ok(None);
    };
    let trimmed = after_ver.trim_start();
    let Some(after_colon) = trimmed.strip_prefix(':') else {
        return Ok(None);
    };
    let digits: String = after_colon
        .trim_start()
        .chars()
        .take_while(char::is_ascii_digit)
        .collect();
    if digits.is_empty() {
        return Ok(None);
    }
    let ver_u32 = digits.parse::<u32>().unwrap_or(u32::MAX);
    MosaicDialectVersion(ver_u32)
        .validate("mosaic_custom_call")
        .map(Some)
}

/// Lowers `0.0.55` LLO structured annotation payloads onto an [`LloBundle`].
///
/// Stamps [`DmaLocalityAnnotationProto`] and optional [`RoutingTableIndexAnnotationProto`] while
/// enforcing `--xla_tpu_llo_linter_track_strided_dmas` (`tag 1399`) stride alignment when active.
///
/// # Arguments
///
/// * `bundle` - Target [`LloBundle`] whose `dma_slot` and `xlu_slots[0].imm16` receive locality and routing metadata.
/// * `locality` - Decoded [`DmaLocalityAnnotationProto`] (`is_chip_local`, `is_device_local`).
/// * `routing_annotation` - Optional [`RoutingTableIndexAnnotationProto`] marker enabling hardware routing-table indexing.
/// * `routing_table_index` - ICI routing-table slot index (`0..=65535`) stamped when `routing_annotation` is `Some`.
/// * `dma_byte_stride` - Strided DMA step in bytes validated when `track_strided_dmas` is `true`.
/// * `track_strided_dmas` - Value of `--xla_tpu_llo_linter_track_strided_dmas` (`tag 1399`).
///
/// # Errors
///
/// Returns [`LibTpuError::CompilationFailed`] if `track_strided_dmas` is `true` and a non-zero
/// `dma_byte_stride` is not a multiple of `4` bytes.
pub fn apply_llo_dma_locality_and_routing_annotations(
    bundle: &mut LloBundle,
    locality: &DmaLocalityAnnotationProto,
    routing_annotation: Option<&RoutingTableIndexAnnotationProto>,
    routing_table_index: u16,
    dma_byte_stride: usize,
    track_strided_dmas: bool,
) -> LibTpuResult<DmaLocalityScope> {
    if track_strided_dmas && dma_byte_stride != 0 && (dma_byte_stride % 4) != 0 {
        return Err(LibTpuError::CompilationFailed {
            reason: format!(
                "LLO strided DMA linter (--xla_tpu_llo_linter_track_strided_dmas) rejected misaligned byte stride {dma_byte_stride}"
            ),
        });
    }
    let scope = locality.to_locality_scope();
    match scope {
        DmaLocalityScope::DeviceLocal => {
            bundle.dma_slot.collective_op = 0;
        }
        DmaLocalityScope::ChipLocal => {
            bundle.dma_slot.collective_op = 1;
        }
        DmaLocalityScope::CrossChipRemote => {
            if bundle.dma_slot.dma_opcode < 3 {
                bundle.dma_slot.dma_opcode = 3;
            }
            bundle.dma_slot.collective_op = 2;
        }
    }
    if routing_annotation.is_some() {
        bundle.xlu_slots[0].imm16 = routing_table_index;
    }
    Ok(scope)
}

/// Returns `true` when the `0.0.55` `FP8xN` packed GEMM rewrite pass (`--xla_tpu_enable_fp8xn_rewrite`, `tag 1398`)
/// applies to a contraction with `(lhs_dtype, rhs_dtype)`.
///
/// # Arguments
///
/// * `config` - Active [`TpuInitConfig`].
/// * `lhs_dtype` - Left-hand operand [`ElementType`].
/// * `rhs_dtype` - Right-hand operand [`ElementType`].
#[must_use]
pub fn should_apply_fp8xn_packed_gemm_rewrite(
    config: &TpuInitConfig,
    lhs_dtype: ElementType,
    rhs_dtype: ElementType,
) -> bool {
    config.enable_fp8xn_rewrite()
        && matches!(lhs_dtype, ElementType::F8E4M3Fn | ElementType::F8E5M2)
        && matches!(rhs_dtype, ElementType::F8E4M3Fn | ElementType::F8E5M2)
}

/// Computes total latency-hiding scheduler HBM temporary bytes honoring `--xla_tpu_lhs_respect_sc_hbm_temporaries` (`tag 1402`).
///
/// # Arguments
///
/// * `config` - Active [`TpuInitConfig`].
/// * `tensor_core_temp_bytes` - Base `TensorCore` HBM scratch size in bytes.
/// * `sparse_core_temp_bytes` - `SparseCore` HBM staging scratch size in bytes.
#[must_use]
pub fn compute_lhs_hbm_temporary_budget_bytes(
    config: &TpuInitConfig,
    tensor_core_temp_bytes: i64,
    sparse_core_temp_bytes: i64,
) -> i64 {
    let base = tensor_core_temp_bytes.max(0);
    if config.lhs_respect_sc_hbm_temporaries() {
        base.saturating_add(sparse_core_temp_bytes.max(0))
    } else {
        base
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! Unit tests for `0.0.55` `ScaleSubdimensions`, Mosaic `v24` validation, and LLO DMA/routing annotations.

    use super::*;
    use crate::proto::ScaleSubdimensionsProto;

    /// Verifies `ScaleSubdimensions` sub-block `MXFP8`/`MXFP4` contraction evaluation and all error branches.
    #[test]
    fn test_scale_subdimensions_lowering_and_eval() -> LibTpuResult<()> {
        // Default `None` side config (`1 x 32` blocks)
        assert_eq!(
            resolve_tensor_block_scale_subdimensions(None, 2, 32, false)?,
            (1, 32)
        );
        assert!(resolve_tensor_block_scale_subdimensions(None, 0, 32, false).is_err());
        assert!(resolve_tensor_block_scale_subdimensions(None, 2, 16, false).is_err());

        // Explicit 2-axis `ScaleSubdimensions` (`[2, 32]` on `[M=4, K=32]` x `[K=32, N=4]` with `[32, 2]`)
        let cfg_2d = BlockScalingConfig {
            lhs: Some(TensorBlockScalingConfigProto {
                scale_subdimensions: vec![
                    ScaleSubdimensionsProto {
                        dimensions: vec![2],
                    },
                    ScaleSubdimensionsProto {
                        dimensions: vec![32],
                    },
                ],
                ..TensorBlockScalingConfigProto::default()
            }),
            rhs: Some(TensorBlockScalingConfigProto {
                scale_subdimensions: vec![ScaleSubdimensionsProto {
                    dimensions: vec![32, 2],
                }],
                ..TensorBlockScalingConfigProto::default()
            }),
        };
        // F8E4M3FN `0x38` == `1.0_f32`; E8M0 `128` == `2.0_f32`
        let lhs_pay = vec![0x38_u8; 4 * 32];
        let rhs_pay = vec![0x38_u8; 32 * 4];
        let lhs_sc = vec![128_u8; 2]; // (4 / 2) * (32 / 32) = 2
        let rhs_sc = vec![127_u8; 2]; // (4 / 2) * (32 / 32) = 2, scale = 1.0
        let out = eval_dot_general_v3_with_scale_subdimensions(
            &cfg_2d,
            ElementType::F8E4M3Fn,
            &lhs_pay,
            &lhs_sc,
            ElementType::F8E4M3Fn,
            &rhs_pay,
            &rhs_sc,
            4,
            32,
            4,
        )?;
        assert_eq!(out.len(), 16);
        assert!(out.iter().all(|&v| (v - 64.0).abs() < 1e-3));

        // 1-element `ScaleSubdimensions` `[32]`, `block_sizes` fallback `[1, 32]`, and empty fallback
        let cfg_1d = TensorBlockScalingConfigProto {
            scale_subdimensions: vec![ScaleSubdimensionsProto {
                dimensions: vec![32],
            }],
            ..TensorBlockScalingConfigProto::default()
        };
        assert_eq!(
            resolve_tensor_block_scale_subdimensions(Some(&cfg_1d), 2, 32, false)?,
            (1, 32)
        );
        let cfg_bs = TensorBlockScalingConfigProto {
            block_sizes: vec![32, 2],
            ..TensorBlockScalingConfigProto::default()
        };
        assert_eq!(
            resolve_tensor_block_scale_subdimensions(Some(&cfg_bs), 4, 32, true)?,
            (2, 32)
        );
        let cfg_empty_sd = TensorBlockScalingConfigProto {
            scale_subdimensions: vec![ScaleSubdimensionsProto {
                dimensions: Vec::new(),
            }],
            ..TensorBlockScalingConfigProto::default()
        };
        assert_eq!(
            resolve_tensor_block_scale_subdimensions(Some(&cfg_empty_sd), 2, 32, false)?,
            (1, 32)
        );
        let cfg_completely_empty = TensorBlockScalingConfigProto::default();
        assert_eq!(
            resolve_tensor_block_scale_subdimensions(Some(&cfg_completely_empty), 2, 32, false)?,
            (1, 32)
        );
        let cfg_2d_pair = TensorBlockScalingConfigProto {
            scale_subdimensions: vec![
                ScaleSubdimensionsProto {
                    dimensions: vec![2],
                },
                ScaleSubdimensionsProto {
                    dimensions: vec![32],
                },
            ],
            ..TensorBlockScalingConfigProto::default()
        };
        assert_eq!(
            resolve_tensor_block_scale_subdimensions(Some(&cfg_2d_pair), 4, 32, false)?,
            (2, 32)
        );
        assert_eq!(
            resolve_tensor_block_scale_subdimensions(Some(&cfg_2d_pair), 32, 4, true)?,
            (32, 2)
        );
        let cfg_single_2d = TensorBlockScalingConfigProto {
            scale_subdimensions: vec![ScaleSubdimensionsProto {
                dimensions: vec![2, 32],
            }],
            ..TensorBlockScalingConfigProto::default()
        };
        assert_eq!(
            resolve_tensor_block_scale_subdimensions(Some(&cfg_single_2d), 4, 32, false)?,
            (2, 32)
        );
        assert_eq!(
            resolve_tensor_block_scale_subdimensions(Some(&cfg_single_2d), 32, 4, true)?,
            (32, 2)
        );
        assert_eq!(
            resolve_tensor_block_scale_subdimensions(Some(&cfg_bs), 32, 2, false)?,
            (32, 2)
        );
        Ok(())
    }

    /// Verifies error branches of [`resolve_tensor_block_scale_subdimensions`] and [`eval_dot_general_v3_with_scale_subdimensions`].
    #[test]
    fn test_scale_subdimensions_error_branches() {
        let cfg_2d = BlockScalingConfig {
            lhs: Some(TensorBlockScalingConfigProto {
                scale_subdimensions: vec![ScaleSubdimensionsProto {
                    dimensions: vec![2, 32],
                }],
                ..TensorBlockScalingConfigProto::default()
            }),
            rhs: Some(TensorBlockScalingConfigProto {
                scale_subdimensions: vec![ScaleSubdimensionsProto {
                    dimensions: vec![32, 2],
                }],
                ..TensorBlockScalingConfigProto::default()
            }),
        };
        let lhs_pay = vec![0x38_u8; 4 * 32];
        let rhs_pay = vec![0x38_u8; 32 * 4];
        let lhs_sc = vec![128_u8; 2];
        let rhs_sc = vec![127_u8; 2];

        // Error branches: zero dims, negative subdim, non-divisible subdim, wrong scale length
        assert!(resolve_tensor_block_scale_subdimensions(None, 0, 32, false).is_err());
        assert!(resolve_tensor_block_scale_subdimensions(None, 2, 0, false).is_err());
        let bad_neg = TensorBlockScalingConfigProto {
            block_sizes: vec![-1, 32],
            ..TensorBlockScalingConfigProto::default()
        };
        assert!(resolve_tensor_block_scale_subdimensions(Some(&bad_neg), 2, 32, false).is_err());
        let bad_k_neg = TensorBlockScalingConfigProto {
            block_sizes: vec![1, 0],
            ..TensorBlockScalingConfigProto::default()
        };
        assert!(resolve_tensor_block_scale_subdimensions(Some(&bad_k_neg), 2, 32, false).is_err());
        let bad_div = TensorBlockScalingConfigProto {
            block_sizes: vec![3, 32],
            ..TensorBlockScalingConfigProto::default()
        };
        assert!(resolve_tensor_block_scale_subdimensions(Some(&bad_div), 4, 32, false).is_err());
        let bad_k_div = TensorBlockScalingConfigProto {
            block_sizes: vec![2, 7],
            ..TensorBlockScalingConfigProto::default()
        };
        assert!(resolve_tensor_block_scale_subdimensions(Some(&bad_k_div), 4, 32, false).is_err());
        assert!(
            eval_dot_general_v3_with_scale_subdimensions(
                &cfg_2d,
                ElementType::F8E4M3Fn,
                &lhs_pay,
                &lhs_sc,
                ElementType::F8E4M3Fn,
                &rhs_pay,
                &[127_u8; 1],
                4,
                32,
                4,
            )
            .is_err()
        );
        assert!(
            eval_dot_general_v3_with_scale_subdimensions(
                &cfg_2d,
                ElementType::F8E4M3Fn,
                &lhs_pay,
                &[127_u8; 1],
                ElementType::F8E4M3Fn,
                &rhs_pay,
                &rhs_sc,
                4,
                32,
                4,
            )
            .is_err()
        );
        // Cover unsupported dtype and short payload buffer branches in `unpack_mx_payload_f32`
        assert!(
            eval_dot_general_v3_with_scale_subdimensions(
                &cfg_2d,
                ElementType::F32,
                &lhs_pay,
                &lhs_sc,
                ElementType::F8E4M3Fn,
                &rhs_pay,
                &rhs_sc,
                4,
                32,
                4,
            )
            .is_err()
        );
        assert!(
            eval_dot_general_v3_with_scale_subdimensions(
                &cfg_2d,
                ElementType::F8E4M3Fn,
                &[0x38_u8; 4],
                &lhs_sc,
                ElementType::F8E4M3Fn,
                &rhs_pay,
                &rhs_sc,
                4,
                32,
                4,
            )
            .is_err()
        );
    }

    /// Verifies Mosaic dialect version validation (`v23`/`v24` accepted, `v25` rejected) and LLO annotations.
    #[test]
    fn test_mosaic_version_and_llo_annotations_and_v055_compiler_gates() -> LibTpuResult<()> {
        assert_eq!(validate_mosaic_dialect_version_blob(&[])?, None);
        assert_eq!(validate_mosaic_dialect_version_blob(&[0x00])?, None);
        // MLIR prefix varint: `(val << 1) | 1` for single-byte varint! `23 -> 47 (0x2F)`, `24 -> 49 (0x31)`, `25 -> 51 (0x33)`
        assert_eq!(
            validate_mosaic_dialect_version_blob(&[(23_u8 << 1) | 1])?,
            Some(MosaicDialectVersion(23))
        );
        assert_eq!(
            validate_mosaic_dialect_version_blob(&[(24_u8 << 1) | 1])?,
            Some(MosaicDialectVersion(24))
        );
        assert!(matches!(
            validate_mosaic_dialect_version_blob(&[(25_u8 << 1) | 1]),
            Err(LibTpuError::MosaicDialectVersionUnsupported(_))
        ));

        assert_eq!(
            validate_mosaic_backend_config_version(r#"{"body":"abc"}"#)?,
            None
        );
        assert_eq!(
            validate_mosaic_backend_config_version(r#"{"version" "bad"}"#)?,
            None
        );
        assert_eq!(
            validate_mosaic_backend_config_version(r#"{"version": "str"}"#)?,
            None
        );
        assert_eq!(
            validate_mosaic_backend_config_version(r#"{"version": 23, "body": "abc"}"#)?,
            Some(MosaicDialectVersion(23))
        );
        assert!(matches!(
            validate_mosaic_backend_config_version(r#"{"version": 99, "body": "abc"}"#),
            Err(LibTpuError::MosaicDialectVersionUnsupported(_))
        ));

        // LLO DmaLocalityAnnotationProto + RoutingTableIndexAnnotationProto + linter flag
        let mut bundle = LloBundle::default();
        for (is_chip, is_dev, expected_scope) in [
            (true, true, DmaLocalityScope::DeviceLocal),
            (true, false, DmaLocalityScope::ChipLocal),
            (false, false, DmaLocalityScope::CrossChipRemote),
        ] {
            let loc = DmaLocalityAnnotationProto {
                is_chip_local: is_chip,
                is_device_local: is_dev,
            };
            let scope = apply_llo_dma_locality_and_routing_annotations(
                &mut bundle,
                &loc,
                Some(&RoutingTableIndexAnnotationProto {}),
                42,
                16,
                true,
            )?;
            assert_eq!(scope, expected_scope);
            assert_eq!(bundle.xlu_slots[0].imm16, 42);
        }
        let remote_loc = DmaLocalityAnnotationProto::default();
        assert!(
            apply_llo_dma_locality_and_routing_annotations(
                &mut bundle,
                &remote_loc,
                None,
                0,
                3,
                true
            )
            .is_err()
        );
        assert!(
            apply_llo_dma_locality_and_routing_annotations(
                &mut bundle,
                &remote_loc,
                None,
                0,
                0,
                true
            )
            .is_ok()
        );
        assert!(
            apply_llo_dma_locality_and_routing_annotations(
                &mut bundle,
                &remote_loc,
                None,
                0,
                3,
                false
            )
            .is_ok()
        );

        // FP8xN rewrite & LHS SparseCore HBM temporary gates
        let mut cfg = TpuInitConfig::default();
        assert!(should_apply_fp8xn_packed_gemm_rewrite(
            &cfg,
            ElementType::F8E4M3Fn,
            ElementType::F8E5M2
        ));
        assert!(!should_apply_fp8xn_packed_gemm_rewrite(
            &cfg,
            ElementType::Bf16,
            ElementType::F8E5M2
        ));
        assert_eq!(
            compute_lhs_hbm_temporary_budget_bytes(&cfg, 4096, 2048),
            6144
        );
        cfg.apply_init_args(
            "--xla_tpu_enable_fp8xn_rewrite=false --xla_tpu_lhs_respect_sc_hbm_temporaries=false",
        )?;
        assert!(!should_apply_fp8xn_packed_gemm_rewrite(
            &cfg,
            ElementType::F8E4M3Fn,
            ElementType::F8E4M3Fn
        ));
        assert_eq!(
            compute_lhs_hbm_temporary_budget_bytes(&cfg, 4096, 2048),
            4096
        );
        Ok(())
    }
}
