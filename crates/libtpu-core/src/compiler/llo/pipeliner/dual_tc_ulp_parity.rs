//! `FlashAttentionBackwardVliwPlan` and dual-`TensorCore` spatial ULP parity evaluators.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// VLIW-scheduled `FlashAttentionGrad` backward execution plan with on-chip `LSE` recomputation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FlashAttentionBackwardVliwPlan {
    /// Target TPU hardware generation.
    pub generation: TpuGeneration,
    /// Number of `64`-row query tiles (`ceil(Q / 64)`).
    pub q_tiles: usize,
    /// Number of `64`-column key/value tiles (`ceil(K / 64)`).
    pub kv_tiles: usize,
    /// Software-pipelined loop schedule.
    pub pipelined_loop: SoftwarePipelinedLoop,
    /// Packed multi-slot VLIW bundles.
    pub packed_bundles: Vec<LloBundle>,
    /// Binary generation-specific ISA bitstream bytes.
    pub encoded_isa_bitstream: Vec<u8>,
}

/// Evaluates an un-elided `[M, K] x [K, N]` contraction under `plan`'s systolic accumulation order.
///
/// Applies input operand quantization (`BF16` or `F8E4M3FN`), `SystolicTile128`/`SystolicTile256`
/// reduction, fused VMEM `epilogue_kind`, and `downcast_kind` before returning `[M * N]`.
///
/// # Arguments
///
/// * `plan` - Scheduled [`UnelidedFullMatrixPipelinePlan`].
/// * `lhs` - Row-major `[M, K]` `f32` matrix.
/// * `rhs` - Row-major `[K, N]` `f32` matrix.
/// * `bias` - Optional `[N]` column bias vector (`None` defaults to `0.0`).
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if `lhs.len() < plan.m * plan.k` or `rhs.len() < plan.k * plan.n`.
pub fn evaluate_unelided_mxu_pipeline_reference(
    plan: &UnelidedFullMatrixPipelinePlan,
    lhs: &[f32],
    rhs: &[f32],
    bias: Option<&[f32]>,
) -> LibTpuResult<Vec<f32>> {
    let req_lhs = plan.m.saturating_mul(plan.k);
    let req_rhs = plan.k.saturating_mul(plan.n);
    if lhs.len() < req_lhs || rhs.len() < req_rhs {
        return Err(LibTpuError::InvalidArgument {
            parameter: "lhs/rhs",
            reason: format!(
                "Un-elided MXU evaluation expects lhs>={req_lhs} (got {}) and rhs>={req_rhs} (got {})",
                lhs.len(),
                rhs.len()
            ),
        });
    }
    let quant_input = |val: f32| -> f32 {
        match plan.operand_dtype {
            ElementType::Bf16 => UnelidedOutputDowncastKind::RneBf16.apply_roundtrip_f32(val, 0),
            ElementType::F8E4M3Fn => float8::F8E4M3::from_f32(val).to_f32(),
            ElementType::F8E5M2 => float8::F8E5M2::from_f32(val).to_f32(),
            _ => val,
        }
    };
    let cascade_edge = match plan.accumulation_order {
        AccumulationTreeOrder::SystolicTile256 => 256_usize,
        AccumulationTreeOrder::SystolicTile128 | AccumulationTreeOrder::LinearSequential => {
            128_usize
        }
    };
    let mut out = vec![0.0_f32; plan.m.saturating_mul(plan.n)];
    for (row, out_row) in out.chunks_exact_mut(plan.n).enumerate() {
        let lhs_row = lhs.get(row * plan.k..(row + 1) * plan.k).unwrap_or(&[]);
        for (col, slot) in out_row.iter_mut().enumerate() {
            let mut outer_acc = 0.0_f32;
            let mut k0 = 0_usize;
            while k0 < plan.k {
                let k_end = (k0 + cascade_edge).min(plan.k);
                let mut tile_acc = 0.0_f32;
                for (ki_local, &a_raw) in lhs_row.get(k0..k_end).unwrap_or(&[]).iter().enumerate() {
                    let ki = k0 + ki_local;
                    let b_raw = rhs.get(ki * plan.n + col).copied().unwrap_or(0.0_f32);
                    tile_acc = quant_input(a_raw).mul_add(quant_input(b_raw), tile_acc);
                }
                outer_acc += tile_acc;
                k0 = k_end;
            }
            let b_val = bias.and_then(|b| b.get(col).copied()).unwrap_or(0.0_f32);
            let post_epi = plan.epilogue_kind.apply_f32(outer_acc, b_val);
            let noise16 =
                u16::try_from(((row.wrapping_mul(131).wrapping_add(col)) * 0x9E37) & 0xFFFF)
                    .unwrap_or(0);
            *slot = plan.downcast_kind.apply_roundtrip_f32(post_epi, noise16);
        }
    }
    Ok(out)
}

/// Computes the IEEE-754 `f32` ULP distance between `observed` and `reference`.
///
/// # Arguments
///
/// * `observed` - Evaluated `f32` output element.
/// * `reference` - Oracle `f32` reference element.
#[inline]
pub(super) fn f32_ulp_distance(observed: f32, reference: f32) -> u32 {
    if observed.is_nan() && reference.is_nan() {
        return 0;
    }
    let obs_bits = observed.to_bits();
    let ref_bits = reference.to_bits();
    if obs_bits == ref_bits || (obs_bits.trailing_zeros() >= 31 && ref_bits.trailing_zeros() >= 31)
    {
        return 0;
    }
    let to_ordered = |bits: u32| -> i64 {
        if (bits & 0x8000_0000) != 0 {
            -i64::from(bits & 0x7FFF_FFFF)
        } else {
            i64::from(bits)
        }
    };
    let diff = (to_ordered(observed.to_bits()) - to_ordered(reference.to_bits())).unsigned_abs();
    u32::try_from(diff).unwrap_or(u32::MAX)
}

/// Evaluates a single `TensorCore` (`TC0` or `TC1`) spatial `[row_start..row_end, col_start..col_end]` output slice of `plan` into `out` using `SystolicTile128` /
///
/// `SystolicTile256` tile cascades.
///
/// # Arguments
///
/// * `plan` - Scheduled [`UnelidedFullMatrixPipelinePlan`].
/// * `lhs` - Row-major `[M, K]` `f32` matrix.
/// * `rhs` - Row-major `[K, N]` `f32` matrix.
/// * `bias` - Optional `[N]` column bias slice.
/// * `bounds` - `(row_start, row_end, col_start, col_end)` sub-matrix rectangle.
/// * `out` - Destination `[M * N]` output slice.
pub(super) fn eval_spatial_tc_submatrix(
    plan: &UnelidedFullMatrixPipelinePlan,
    lhs: &[f32],
    rhs: &[f32],
    bias: Option<&[f32]>,
    bounds: (usize, usize, usize, usize),
    out: &mut [f32],
) {
    let (row_start, row_end, col_start, col_end) = bounds;
    if row_start >= row_end || col_start >= col_end {
        return;
    }
    let quant_input = |val: f32| -> f32 {
        match plan.operand_dtype {
            ElementType::Bf16 => UnelidedOutputDowncastKind::RneBf16.apply_roundtrip_f32(val, 0),
            ElementType::F8E4M3Fn => float8::F8E4M3::from_f32(val).to_f32(),
            ElementType::F8E5M2 => float8::F8E5M2::from_f32(val).to_f32(),
            _ => val,
        }
    };
    let cascade_edge = match plan.accumulation_order {
        AccumulationTreeOrder::SystolicTile256 => 256_usize,
        AccumulationTreeOrder::SystolicTile128 | AccumulationTreeOrder::LinearSequential => {
            128_usize
        }
    };
    for row in row_start..row_end {
        let lhs_row = lhs.get(row * plan.k..(row + 1) * plan.k).unwrap_or(&[]);
        for col in col_start..col_end {
            let mut outer_acc = 0.0_f32;
            let mut k0 = 0_usize;
            while k0 < plan.k {
                let k_end = (k0 + cascade_edge).min(plan.k);
                let mut tile_acc = 0.0_f32;
                for (ki_local, &a_raw) in lhs_row.get(k0..k_end).unwrap_or(&[]).iter().enumerate() {
                    let ki = k0 + ki_local;
                    let b_raw = rhs.get(ki * plan.n + col).copied().unwrap_or(0.0_f32);
                    tile_acc = quant_input(a_raw).mul_add(quant_input(b_raw), tile_acc);
                }
                outer_acc += tile_acc;
                k0 = k_end;
            }
            let b_val = bias.and_then(|b| b.get(col).copied()).unwrap_or(0.0_f32);
            let post_epi = plan.epilogue_kind.apply_f32(outer_acc, b_val);
            let noise16 =
                u16::try_from(((row.wrapping_mul(131).wrapping_add(col)) * 0x9E37) & 0xFFFF)
                    .unwrap_or(0);
            if let Some(dst) = out.get_mut(row * plan.n + col) {
                *dst = plan.downcast_kind.apply_roundtrip_f32(post_epi, noise16);
            }
        }
    }
}

/// Verifies that every element in `observed` matches `reference` within `max_allowed_ulp` (`UlpErrorBound`).
///
/// # Arguments
///
/// * `observed` - Evaluated `[M * N]` `f32` output tensor.
/// * `reference` - Golden `[M * N]` `f32` reference tensor.
/// * `max_allowed_ulp` - Maximum permitted IEEE-754 `f32` ULP distance.
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if slice lengths differ or any element exceeds `max_allowed_ulp`.
pub fn verify_dual_tc_ulp_parity(
    observed: &[f32],
    reference: &[f32],
    max_allowed_ulp: UlpErrorBound,
) -> LibTpuResult<u32> {
    if observed.len() != reference.len() {
        return Err(LibTpuError::InvalidArgument {
            parameter: "observed/reference",
            reason: format!(
                "Dual-TC ULP parity slice length mismatch (observed={}, reference={})",
                observed.len(),
                reference.len()
            ),
        });
    }
    let mut max_ulp = 0_u32;
    for (&obs, &exp) in observed.iter().zip(reference.iter()) {
        max_ulp = max_ulp.max(f32_ulp_distance(obs, exp));
    }
    if max_ulp > max_allowed_ulp.0 {
        return Err(LibTpuError::InvalidArgument {
            parameter: "max_allowed_ulp",
            reason: format!(
                "Dual-TC spatial partition observed {max_ulp} ULP > allowed {} ULP",
                max_allowed_ulp.0
            ),
        });
    }
    Ok(max_ulp)
}

/// Executes a spatially partitioned un-elided `[M, K] x [K, N]` contraction across `TC0` + `TC1`.
///
/// Partitions output tiles across `active_chips` and dual `TensorCore`s, verifying
/// `max_ulp <= max_allowed_ulp` against [`evaluate_unelided_mxu_pipeline_reference`].
///
/// # Arguments
///
/// * `plan` - Scheduled [`UnelidedFullMatrixPipelinePlan`].
/// * `lhs` - Row-major `[M, K]` `f32` matrix.
/// * `rhs` - Row-major `[K, N]` `f32` matrix.
/// * `bias` - Optional `[N]` column bias vector.
/// * `max_allowed_ulp` - Maximum permitted ULP divergence (`UlpErrorBound`, e.g., `UlpErrorBound(1)`).
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if operand slices are undersized or if any element exceeds
/// `max_allowed_ulp`.
pub fn execute_dual_tc_partitioned_unelided_gemm(
    plan: &UnelidedFullMatrixPipelinePlan,
    lhs: &[f32],
    rhs: &[f32],
    bias: Option<&[f32]>,
    max_allowed_ulp: UlpErrorBound,
) -> LibTpuResult<(Vec<f32>, u32)> {
    let reference = evaluate_unelided_mxu_pipeline_reference(plan, lhs, rhs, bias)?;
    let mut out = vec![0.0_f32; plan.m.saturating_mul(plan.n)];
    for chip in 0..plan.active_chips {
        let part = plan.spatial_partition_for_chip(chip)?;
        eval_spatial_tc_submatrix(
            plan,
            lhs,
            rhs,
            bias,
            (
                part.tc0_row_start,
                part.tc0_row_end,
                part.tc0_col_start,
                part.tc0_col_end,
            ),
            &mut out,
        );
        eval_spatial_tc_submatrix(
            plan,
            lhs,
            rhs,
            bias,
            (
                part.tc1_row_start,
                part.tc1_row_end,
                part.tc1_col_start,
                part.tc1_col_end,
            ),
            &mut out,
        );
    }
    let max_ulp = verify_dual_tc_ulp_parity(&out, &reference, max_allowed_ulp)?;
    Ok((out, max_ulp))
}
