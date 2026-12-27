//! Pallas Ragged Paged KV-Cache Attention decode kernel (`paged_kv_decode`) with `NEON` / `AVX2`
//! vector FMA micro-kernels, `ScalarPortable` twin parity, and strict `block_tables` bounds checks.

use crate::compiler::opcode::InstructionAttrs;
use crate::error::{LibTpuError, LibTpuResult};
use crate::hal::emulator::tiled_gemm::{
    SimdIsaLevel, active_gemm_worker_pool, pack_f32_to_bytes, unpack_bytes_to_f32,
};
use crate::types::{ElementType, PagedKvBlockSizeTokens};

/// Returns `true` when `target` names a Pallas Ragged Paged KV-Cache Attention custom call.
///
/// # Arguments
///
/// * `target` - Lowered HLO / `StableHLO` `custom_call_target` name.
#[must_use]
pub fn is_paged_kv_decode_custom_call_target(target: &str) -> bool {
    matches!(
        target,
        "pallas_ragged_paged_attention"
            | "ragged_paged_attention"
            | "tpu.paged_kv_decode_attention"
    )
}

/// Strongly-typed geometry and scaling specification for Pallas Ragged Paged KV-Cache Attention
/// decode (`PagedKvDecodeAttentionSpec`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PagedKvDecodeAttentionSpec {
    /// Continuous-batch active sequence count (`B >= 1`).
    pub batch_size: usize,
    /// Query attention head count (`H_q >= 1`).
    pub num_q_heads: usize,
    /// Key/value attention head count (`H_kv >= 1`, `H_q % H_kv == 0` for GQA/MQA).
    pub num_kv_heads: usize,
    /// Per-head embedding width (`D >= 1`).
    pub head_dim: usize,
    /// Total allocated physical KV-cache pages (`NumPages >= 1`).
    pub num_physical_pages: usize,
    /// Validated power-of-two tokens per KV page (`16..=256`).
    pub page_block_tokens: PagedKvBlockSizeTokens,
    /// Logical page slots per batch row in `block_tables` (`MaxBlocksPerSeq >= 1`).
    pub max_blocks_per_seq: usize,
    /// Softmax temperature scaling factor (`1 / sqrt(D)` when unspecified).
    pub scale: f32,
}

impl PagedKvDecodeAttentionSpec {
    /// Infers a [`PagedKvDecodeAttentionSpec`] from `CustomCall` [`InstructionAttrs`] input shapes.
    ///
    /// Accepts either:
    /// - 5-operand layout `(q [B, H_q, D], k_pages [P, S_blk, H_kv, D], v_pages [P, S_blk, H_kv, D], block_tables [B, M_blk], context_lens [B])`, or
    /// - 4-operand combined-KV layout `(q [B, H_q, D], kv_pages [P, S_blk, 2 * H_kv, D], block_tables [B, M_blk], context_lens [B])`.
    ///
    /// # Arguments
    ///
    /// * `attrs` - Lowered [`InstructionAttrs`] carrying `input_shapes` and optional `backend_config` scale.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::PagedKvCacheBlockTableError`] if operand ranks, GQA head divisibility,
    /// or `page_block_tokens` (`16..=256` power-of-two) are invalid.
    pub fn from_instruction_attrs(attrs: &InstructionAttrs) -> LibTpuResult<(Self, bool)> {
        let operand_arity = attrs.input_shapes.len();
        if operand_arity != 4 && operand_arity != 5 {
            return Err(LibTpuError::paged_kv_cache_block_table_error(
                0,
                0,
                -1,
                0,
                0,
                format!("Paged KV decode custom call expects 4 or 5 operands, got {operand_arity}"),
            ));
        }
        let is_combined_kv = operand_arity == 4;
        let bt_idx = if is_combined_kv { 2 } else { 3 };
        let cl_idx = if is_combined_kv { 3 } else { 4 };

        let q_dims = attrs
            .input_shapes
            .first()
            .map_or(&[][..], |s| s.dims.as_slice());
        let kv_dims = attrs
            .input_shapes
            .get(1)
            .map_or(&[][..], |s| s.dims.as_slice());
        let bt_dims = attrs
            .input_shapes
            .get(bt_idx)
            .map_or(&[][..], |s| s.dims.as_slice());
        let cl_dims = attrs
            .input_shapes
            .get(cl_idx)
            .map_or(&[][..], |s| s.dims.as_slice());

        if [q_dims.len(), kv_dims.len(), bt_dims.len(), cl_dims.len()] != [3, 4, 2, 1] {
            return Err(LibTpuError::paged_kv_cache_block_table_error(
                0,
                0,
                -1,
                0,
                0,
                String::from(
                    "Invalid Paged KV tensor ranks (expected q=3D, kv_pages=4D, block_tables=2D, context_lens=1D)",
                ),
            ));
        }

        let parse_dim = |dims: &[i64], idx: usize| -> usize {
            dims.get(idx)
                .copied()
                .and_then(|v| usize::try_from(v).ok())
                .unwrap_or(0)
        };
        let batch_size = parse_dim(q_dims, 0);
        let num_q_heads = parse_dim(q_dims, 1);
        let head_dim = parse_dim(q_dims, 2);
        let num_physical_pages = parse_dim(kv_dims, 0);
        let raw_page_tokens = parse_dim(kv_dims, 1);
        let raw_kv_axis2 = parse_dim(kv_dims, 2);
        let kv_head_dim = parse_dim(kv_dims, 3);
        let bt_batch = parse_dim(bt_dims, 0);
        let max_blocks_per_seq = parse_dim(bt_dims, 1);
        let cl_batch = parse_dim(cl_dims, 0);

        let num_kv_heads = if is_combined_kv {
            if raw_kv_axis2 % 2 != 0 {
                0
            } else {
                raw_kv_axis2 / 2
            }
        } else {
            raw_kv_axis2
        };
        let positive_dims = [
            batch_size,
            num_q_heads,
            num_kv_heads,
            head_dim,
            num_physical_pages,
            max_blocks_per_seq,
        ]
        .iter()
        .all(|&d| d > 0);
        if !positive_dims
            || [
                num_q_heads % num_kv_heads,
                kv_head_dim ^ head_dim,
                bt_batch ^ batch_size,
                cl_batch ^ batch_size,
            ] != [0, 0, 0, 0]
        {
            return Err(LibTpuError::paged_kv_cache_block_table_error(
                0,
                0,
                -1,
                num_physical_pages,
                raw_page_tokens,
                String::from("Mismatched batch, GQA head count, or head_dim in Paged KV shapes"),
            ));
        }
        let page_u16 = u16::try_from(raw_page_tokens).map_err(|_| {
            LibTpuError::paged_kv_cache_block_table_error(
                0,
                0,
                -1,
                num_physical_pages,
                raw_page_tokens,
                format!("Page block token size {raw_page_tokens} exceeds u16 range"),
            )
        })?;
        let page_block_tokens = PagedKvBlockSizeTokens::new(page_u16).map_err(|_| {
            LibTpuError::paged_kv_cache_block_table_error(
                0,
                0,
                -1,
                num_physical_pages,
                raw_page_tokens,
                format!(
                    "Page block token size {raw_page_tokens} must be a power of two in 16..=256"
                ),
            )
        })?;

        #[allow(clippy::cast_precision_loss)]
        let default_scale = 1.0_f32 / (head_dim as f32).sqrt();
        let scale = attrs
            .comparison_direction
            .split(',')
            .chain(attrs.custom_call_target.split(':'))
            .find_map(|kv| kv.trim().strip_prefix("scale="))
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v > 0.0_f32)
            .unwrap_or(default_scale);

        Ok((
            Self {
                batch_size,
                num_q_heads,
                num_kv_heads,
                head_dim,
                num_physical_pages,
                page_block_tokens,
                max_blocks_per_seq,
                scale,
            },
            is_combined_kv,
        ))
    }
}

/// Decodes little-endian `S32` bytes into a `Vec<i32>`.
///
/// # Arguments
///
/// * `raw` - Raw little-endian 32-bit signed integer bytes.
#[must_use]
pub fn decode_le_i32_vec(raw: &[u8]) -> Vec<i32> {
    let mut out = Vec::with_capacity(raw.len() / 4);
    for chunk in raw.chunks_exact(4) {
        let &[b0, b1, b2, b3] = chunk.first_chunk::<4>().unwrap_or(&[0_u8; 4]);
        out.push(i32::from_le_bytes([b0, b1, b2, b3]));
    }
    out
}

/// Validates `block_tables` (`[B, MaxBlocksPerSeq]`) and `context_lens` (`[B]`) against `spec`.
///
/// # Arguments
///
/// * `spec` - Geometry specification of the paged KV cache.
/// * `block_tables` - Flattened `[batch_size, max_blocks_per_seq]` physical block IDs.
/// * `context_lens` - Active sequence lengths `[batch_size]` in tokens.
///
/// # Errors
///
/// Returns [`LibTpuError::PagedKvCacheBlockTableError`] if `block_tables` or `context_lens` is
/// truncated, any `context_len` is negative or exceeds `max_blocks_per_seq * page_size`, or any
/// active block table entry lies outside `0 .. num_physical_pages`.
pub fn validate_paged_kv_block_tables(
    spec: &PagedKvDecodeAttentionSpec,
    block_tables: &[i32],
    context_lens: &[i32],
) -> LibTpuResult<()> {
    let page_tokens = spec.page_block_tokens.as_usize();
    let needed_bt = spec.batch_size.saturating_mul(spec.max_blocks_per_seq);
    if context_lens.len() < spec.batch_size || block_tables.len() < needed_bt {
        return Err(LibTpuError::paged_kv_cache_block_table_error(
            0,
            0,
            -1,
            spec.num_physical_pages,
            page_tokens,
            String::from("Truncated block_tables or context_lens buffer"),
        ));
    }
    let max_seq_tokens = spec.max_blocks_per_seq.saturating_mul(page_tokens);
    let num_pages_i32 = i32::try_from(spec.num_physical_pages).unwrap_or(i32::MAX);

    for (b_idx, &ctx_raw) in context_lens.iter().take(spec.batch_size).enumerate() {
        let Ok(ctx_len) = usize::try_from(ctx_raw) else {
            return Err(LibTpuError::paged_kv_cache_block_table_error(
                b_idx,
                0,
                ctx_raw,
                spec.num_physical_pages,
                page_tokens,
                format!("Negative context_len {ctx_raw} at batch index {b_idx}"),
            ));
        };
        if ctx_len > max_seq_tokens {
            return Err(LibTpuError::paged_kv_cache_block_table_error(
                b_idx,
                spec.max_blocks_per_seq,
                i32::try_from(ctx_len).unwrap_or(i32::MAX),
                spec.num_physical_pages,
                page_tokens,
                format!(
                    "context_len {ctx_len} exceeds max_blocks_per_seq * page_tokens ({max_seq_tokens})"
                ),
            ));
        }
        let active_blocks = ctx_len.div_ceil(page_tokens);
        let row_base = b_idx * spec.max_blocks_per_seq;
        for blk_idx in 0..active_blocks {
            let pid = block_tables.get(row_base + blk_idx).copied().unwrap_or(-1);
            if pid < 0 || pid >= num_pages_i32 {
                return Err(LibTpuError::paged_kv_cache_block_table_error(
                    b_idx,
                    blk_idx,
                    pid,
                    spec.num_physical_pages,
                    page_tokens,
                    format!(
                        "Physical block_id {pid} at batch={b_idx}, logical_block={blk_idx} out of 0..{}",
                        spec.num_physical_pages
                    ),
                ));
            }
        }
    }
    Ok(())
}

/// Architecture-independent `ScalarPortable` dot-product `sum_d(q[d] * k[d])` twin.
///
/// # Arguments
///
/// * `q_vec` - Query head vector `[head_dim]`.
/// * `k_vec` - Key token vector `[head_dim]`.
#[inline]
#[must_use]
pub(super) fn dot_f32_scalar_portable(q_vec: &[f32], k_vec: &[f32]) -> f32 {
    let mut acc = 0.0_f32;
    for (&qv, &kv) in q_vec.iter().zip(k_vec.iter()) {
        acc = qv.mul_add(kv, acc);
    }
    acc
}

/// Architecture-independent `ScalarPortable` online-softmax accumulator update
/// `acc[d] = acc[d] * alpha + weight * v[d]`.
///
/// # Arguments
///
/// * `acc` - Running head numerator `[head_dim]`.
/// * `v_vec` - Value token vector `[head_dim]`.
/// * `alpha` - Rescaling factor `exp(prev_max - new_max)`.
/// * `weight` - Current token unnormalized weight `exp(score - new_max)`.
#[inline]
pub(super) fn rescale_and_axpy_scalar_portable(
    acc: &mut [f32],
    v_vec: &[f32],
    alpha: f32,
    weight: f32,
) {
    for (dst, &vv) in acc.iter_mut().zip(v_vec.iter()) {
        *dst = weight.mul_add(vv, *dst * alpha);
    }
}

/// `aarch64` `NEON` 4-lane `vfmaq_f32` dot-product micro-kernel.
///
/// # Arguments
///
/// * `q_vec` - Query head vector `[head_dim]`.
/// * `k_vec` - Key token vector `[head_dim]`.
///
/// # Safety
///
/// Caller must ensure `neon` is available on `aarch64`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub(super) unsafe fn dot_f32_neon(q_vec: &[f32], k_vec: &[f32]) -> f32 {
    use std::arch::aarch64::{vaddvq_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32};
    let n = q_vec.len().min(k_vec.len());
    let vec_n = n & !3_usize;
    let mut i = 0_usize;
    // SAFETY: `neon` is mandatory on `aarch64` and `i + 4 <= n` is bounds-checked.
    unsafe {
        let mut sum4 = vdupq_n_f32(0.0_f32);
        let qp = q_vec.as_ptr();
        let kp = k_vec.as_ptr();
        while i < vec_n {
            sum4 = vfmaq_f32(sum4, vld1q_f32(qp.add(i)), vld1q_f32(kp.add(i)));
            i += 4;
        }
        let mut total = vaddvq_f32(sum4);
        for (&qv, &kv) in q_vec
            .get(vec_n..n)
            .unwrap_or(&[])
            .iter()
            .zip(k_vec.get(vec_n..n).unwrap_or(&[]).iter())
        {
            total = qv.mul_add(kv, total);
        }
        total
    }
}

/// `aarch64` `NEON` 4-lane `vfmaq_f32` online-softmax rescale + FMA micro-kernel.
///
/// # Arguments
///
/// * `acc` - Running head numerator `[head_dim]`.
/// * `v_vec` - Value token vector `[head_dim]`.
/// * `alpha` - Rescaling factor `exp(prev_max - new_max)`.
/// * `weight` - Current token unnormalized weight `exp(score - new_max)`.
///
/// # Safety
///
/// Caller must ensure `neon` is available on `aarch64`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub(super) unsafe fn rescale_and_axpy_neon(
    acc: &mut [f32],
    v_vec: &[f32],
    alpha: f32,
    weight: f32,
) {
    use std::arch::aarch64::{vdupq_n_f32, vfmaq_f32, vld1q_f32, vmulq_f32, vst1q_f32};
    let n = acc.len().min(v_vec.len());
    let vec_n = n & !3_usize;
    let mut i = 0_usize;
    // SAFETY: `neon` is mandatory on `aarch64` and `i + 4 <= n` is bounds-checked.
    unsafe {
        let va = vdupq_n_f32(alpha);
        let vw = vdupq_n_f32(weight);
        let ap = acc.as_mut_ptr();
        let vp = v_vec.as_ptr();
        while i < vec_n {
            let cur = vmulq_f32(vld1q_f32(ap.add(i)), va);
            let next = vfmaq_f32(cur, vld1q_f32(vp.add(i)), vw);
            vst1q_f32(ap.add(i), next);
            i += 4;
        }
    }
    rescale_and_axpy_scalar_portable(
        acc.get_mut(vec_n..n).unwrap_or(&mut []),
        v_vec.get(vec_n..n).unwrap_or(&[]),
        alpha,
        weight,
    );
}

/// `x86_64` `AVX2+FMA` 8-lane `_mm256_fmadd_ps` dot-product micro-kernel.
///
/// # Arguments
///
/// * `q_vec` - Query head vector `[head_dim]`.
/// * `k_vec` - Key token vector `[head_dim]`.
///
/// # Safety
///
/// Caller must verify `avx2` and `fma` at runtime on `x86_64`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn dot_f32_avx2(q_vec: &[f32], k_vec: &[f32]) -> f32 {
    use std::arch::x86_64::{
        _mm_add_ps, _mm_cvtss_f32, _mm_movehl_ps, _mm_shuffle_ps, _mm256_castps256_ps128,
        _mm256_extractf128_ps, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_setzero_ps,
    };
    let n = q_vec.len().min(k_vec.len());
    let vec_n = n & !7_usize;
    let mut i = 0_usize;
    // SAFETY: `avx2` + `fma` verified by caller and `i + 8 <= n` is bounds-checked.
    unsafe {
        let mut sum8 = _mm256_setzero_ps();
        let qp = q_vec.as_ptr();
        let kp = k_vec.as_ptr();
        while i < vec_n {
            sum8 = _mm256_fmadd_ps(_mm256_loadu_ps(qp.add(i)), _mm256_loadu_ps(kp.add(i)), sum8);
            i += 8;
        }
        let lo = _mm256_castps256_ps128(sum8);
        let hi = _mm256_extractf128_ps::<1>(sum8);
        let s4 = _mm_add_ps(lo, hi);
        let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        let s1 = _mm_add_ps(s2, _mm_shuffle_ps::<0x55>(s2, s2));
        let mut total = _mm_cvtss_f32(s1);
        total += dot_f32_scalar_portable(
            q_vec.get(vec_n..n).unwrap_or(&[]),
            k_vec.get(vec_n..n).unwrap_or(&[]),
        );
        total
    }
}

/// `x86_64` `AVX2+FMA` 8-lane `_mm256_fmadd_ps` online-softmax rescale + FMA micro-kernel.
///
/// # Arguments
///
/// * `acc` - Running head numerator `[head_dim]`.
/// * `v_vec` - Value token vector `[head_dim]`.
/// * `alpha` - Rescaling factor `exp(prev_max - new_max)`.
/// * `weight` - Current token unnormalized weight `exp(score - new_max)`.
///
/// # Safety
///
/// Caller must verify `avx2` and `fma` at runtime on `x86_64`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn rescale_and_axpy_avx2(
    acc: &mut [f32],
    v_vec: &[f32],
    alpha: f32,
    weight: f32,
) {
    use std::arch::x86_64::{
        _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_storeu_ps,
    };
    let n = acc.len().min(v_vec.len());
    let vec_n = n & !7_usize;
    let mut i = 0_usize;
    // SAFETY: `avx2` + `fma` verified by caller and `i + 8 <= n` is bounds-checked.
    unsafe {
        let va = _mm256_set1_ps(alpha);
        let vw = _mm256_set1_ps(weight);
        let ap = acc.as_mut_ptr();
        let vp = v_vec.as_ptr();
        while i < vec_n {
            let cur = _mm256_mul_ps(_mm256_loadu_ps(ap.add(i)), va);
            let next = _mm256_fmadd_ps(_mm256_loadu_ps(vp.add(i)), vw, cur);
            _mm256_storeu_ps(ap.add(i), next);
            i += 8;
        }
    }
    rescale_and_axpy_scalar_portable(
        acc.get_mut(vec_n..n).unwrap_or(&mut []),
        v_vec.get(vec_n..n).unwrap_or(&[]),
        alpha,
        weight,
    );
}

/// Evaluates a single `(b_idx, q_head)` paged-KV online-softmax decode head into `out_head`.
///
/// # Arguments
///
/// * `spec` - Validated [`PagedKvDecodeAttentionSpec`].
/// * `q_head_slice` - Query vector `[head_dim]` for `(b_idx, q_head)`.
/// * `k_pages` - Physical key page buffer.
/// * `v_pages` - Physical value page buffer.
/// * `kv_page_head_stride` - Number of KV head slots per token inside each physical page.
/// * `kv_head_idx` - GQA-mapped KV head index.
/// * `seq_blocks` - Logical-to-physical block IDs for sequence `b_idx`.
/// * `ctx_len` - Active sequence length in tokens.
/// * `isa` - Selected [`SimdIsaLevel`].
/// * `out_head` - Destination `[head_dim]` output slice.
#[allow(clippy::too_many_arguments)]
fn eval_single_paged_kv_head(
    spec: &PagedKvDecodeAttentionSpec,
    q_head_slice: &[f32],
    k_pages: &[f32],
    v_pages: &[f32],
    kv_page_head_stride: usize,
    kv_head_idx: usize,
    seq_blocks: &[i32],
    ctx_len: usize,
    isa: SimdIsaLevel,
    out_head: &mut [f32],
) {
    out_head.fill(0.0_f32);
    if ctx_len == 0 {
        return;
    }
    let page_tokens = spec.page_block_tokens.as_usize();
    let d_dim = spec.head_dim;
    let active_blocks = ctx_len.div_ceil(page_tokens);
    let mut running_max = f32::NEG_INFINITY;
    let mut running_sum = 0.0_f32;

    for (blk_ord, &phys_id_i32) in seq_blocks.iter().take(active_blocks).enumerate() {
        let phys_id = usize::try_from(phys_id_i32).unwrap_or(0);
        let tokens_in_blk = (ctx_len - blk_ord * page_tokens).min(page_tokens);
        for tok_in_page in 0..tokens_in_blk {
            let kv_base =
                ((phys_id * page_tokens + tok_in_page) * kv_page_head_stride + kv_head_idx) * d_dim;
            let k_tok = k_pages.get(kv_base..kv_base + d_dim).unwrap_or(&[]);
            let v_tok = v_pages.get(kv_base..kv_base + d_dim).unwrap_or(&[]);
            let raw_dot = if isa == SimdIsaLevel::ScalarPortable {
                dot_f32_scalar_portable(q_head_slice, k_tok)
            } else {
                #[cfg(target_arch = "aarch64")]
                {
                    // SAFETY: `neon` is mandatory on 64-bit `aarch64`.
                    unsafe { dot_f32_neon(q_head_slice, k_tok) }
                }
                #[cfg(target_arch = "x86_64")]
                {
                    if std::arch::is_x86_feature_detected!("avx2")
                        && std::arch::is_x86_feature_detected!("fma")
                    {
                        // SAFETY: `avx2` and `fma` checked above.
                        unsafe { dot_f32_avx2(q_head_slice, k_tok) }
                    } else {
                        dot_f32_scalar_portable(q_head_slice, k_tok)
                    }
                }
                #[cfg(target_arch = "wasm32")]
                {
                    if cfg!(target_feature = "simd128") {
                        // SAFETY: `simd128` enabled on `wasm32`.
                        unsafe {
                            crate::hal::emulator::simd_microkernels::dot_f32_wasm_simd128(
                                q_head_slice,
                                k_tok,
                            )
                        }
                    } else {
                        dot_f32_scalar_portable(q_head_slice, k_tok)
                    }
                }
                #[cfg(not(any(
                    target_arch = "aarch64",
                    target_arch = "x86_64",
                    target_arch = "wasm32"
                )))]
                {
                    dot_f32_scalar_portable(q_head_slice, k_tok)
                }
            };

            let score = raw_dot * spec.scale;
            let new_max = running_max.max(score);
            let alpha = if running_max.is_finite() {
                (running_max - new_max).exp()
            } else {
                0.0_f32
            };
            let weight = (score - new_max).exp();
            running_sum = running_sum.mul_add(alpha, weight);
            running_max = new_max;

            if isa == SimdIsaLevel::ScalarPortable {
                rescale_and_axpy_scalar_portable(out_head, v_tok, alpha, weight);
            } else {
                #[cfg(target_arch = "aarch64")]
                {
                    // SAFETY: `neon` is mandatory on 64-bit `aarch64`.
                    unsafe { rescale_and_axpy_neon(out_head, v_tok, alpha, weight) };
                }
                #[cfg(target_arch = "x86_64")]
                {
                    if std::arch::is_x86_feature_detected!("avx2")
                        && std::arch::is_x86_feature_detected!("fma")
                    {
                        // SAFETY: `avx2` and `fma` checked above.
                        unsafe { rescale_and_axpy_avx2(out_head, v_tok, alpha, weight) };
                    } else {
                        rescale_and_axpy_scalar_portable(out_head, v_tok, alpha, weight);
                    }
                }
                #[cfg(target_arch = "wasm32")]
                {
                    if cfg!(target_feature = "simd128") {
                        // SAFETY: `simd128` enabled on `wasm32`.
                        unsafe {
                            crate::hal::emulator::simd_microkernels::rescale_and_axpy_wasm_simd128(
                                out_head, v_tok, alpha, weight,
                            );
                        }
                    } else {
                        rescale_and_axpy_scalar_portable(out_head, v_tok, alpha, weight);
                    }
                }
                #[cfg(not(any(
                    target_arch = "aarch64",
                    target_arch = "x86_64",
                    target_arch = "wasm32"
                )))]
                {
                    rescale_and_axpy_scalar_portable(out_head, v_tok, alpha, weight);
                }
            }
        }
    }

    if running_sum > 0.0_f32 {
        let inv_sum = 1.0_f32 / running_sum;
        for slot in out_head.iter_mut() {
            *slot *= inv_sum;
        }
    }
}

/// Evaluates Pallas Ragged Paged KV-Cache Attention decode over unpacked `f32` buffers using `isa`.
///
/// Supports separate `k_pages` and `v_pages` (`[NumPages, PageSize, H_kv, D]`, `is_combined_kv = false`)
/// as well as combined `[NumPages, PageSize, 2 * H_kv, D]` (`is_combined_kv = true`, where `k_pages == v_pages`
/// and value heads start at offset `H_kv`).
///
/// # Arguments
///
/// * `spec` - Validated [`PagedKvDecodeAttentionSpec`].
/// * `q_f32` - Query tensor `[batch_size, num_q_heads, head_dim]`.
/// * `k_pages_f32` - Physical key pages `[num_physical_pages, page_tokens, kv_axis2, head_dim]`.
/// * `v_pages_f32` - Physical value pages (`== k_pages_f32` when `is_combined_kv` is `true`).
/// * `is_combined_kv` - Whether `k_pages_f32` interleaves `[K_heads | V_heads]` along axis 2.
/// * `block_tables` - Flattened `[batch_size, max_blocks_per_seq]` physical block IDs.
/// * `context_lens` - Active sequence token counts `[batch_size]`.
/// * `isa` - Selected [`SimdIsaLevel`] (`ScalarPortable` or hardware SIMD).
///
/// # Errors
///
/// Returns [`LibTpuError::PagedKvCacheBlockTableError`] if `block_tables` or `context_lens` fails
/// bounds validation or if `q_f32` / `k_pages_f32` / `v_pages_f32` is shorter than required.
#[allow(clippy::too_many_arguments)]
pub fn eval_paged_kv_decode_attention_f32_with_isa(
    spec: &PagedKvDecodeAttentionSpec,
    q_f32: &[f32],
    k_pages_f32: &[f32],
    v_pages_f32: &[f32],
    is_combined_kv: bool,
    block_tables: &[i32],
    context_lens: &[i32],
    isa: SimdIsaLevel,
) -> LibTpuResult<Vec<f32>> {
    validate_paged_kv_block_tables(spec, block_tables, context_lens)?;

    let q_needed = spec
        .batch_size
        .saturating_mul(spec.num_q_heads)
        .saturating_mul(spec.head_dim);
    let kv_axis2 = if is_combined_kv {
        spec.num_kv_heads.saturating_mul(2)
    } else {
        spec.num_kv_heads
    };
    let kv_needed = spec
        .num_physical_pages
        .saturating_mul(spec.page_block_tokens.as_usize())
        .saturating_mul(kv_axis2)
        .saturating_mul(spec.head_dim);
    if [
        q_f32.len() < q_needed,
        k_pages_f32.len() < kv_needed,
        v_pages_f32.len() < kv_needed,
    ]
    .into_iter()
    .any(std::convert::identity)
    {
        return Err(LibTpuError::paged_kv_cache_block_table_error(
            0,
            0,
            -1,
            spec.num_physical_pages,
            spec.page_block_tokens.as_usize(),
            String::from("Truncated q or kv_pages payload buffer in Paged KV decode"),
        ));
    }

    let mut out = vec![0.0_f32; q_needed];
    let total_heads = spec.batch_size * spec.num_q_heads;
    let gqa_ratio = (spec.num_q_heads / spec.num_kv_heads).max(1);
    let out_addr = out.as_mut_ptr() as usize;

    active_gemm_worker_pool().execute_parallel_items(total_heads, 1, |start_item, item_cnt| {
        for item in start_item..start_item + item_cnt {
            let b_idx = item / spec.num_q_heads;
            let q_head = item % spec.num_q_heads;
            let kv_head = q_head / gqa_ratio;
            let v_head_eff = if is_combined_kv {
                spec.num_kv_heads + kv_head
            } else {
                kv_head
            };
            let q_off = item * spec.head_dim;
            let q_sl = q_f32.get(q_off..q_off + spec.head_dim).unwrap_or(&[]);
            let bt_off = b_idx * spec.max_blocks_per_seq;
            let seq_blks = block_tables
                .get(bt_off..bt_off + spec.max_blocks_per_seq)
                .unwrap_or(&[]);
            let ctx_len = context_lens
                .get(b_idx)
                .copied()
                .and_then(|v| usize::try_from(v).ok())
                .unwrap_or(0);
            // SAFETY: Each `item` in `0..total_heads` writes a strictly disjoint
            // `[q_off .. q_off + head_dim)` slice of `out`.
            let out_head = unsafe {
                std::slice::from_raw_parts_mut((out_addr as *mut f32).add(q_off), spec.head_dim)
            };
            if is_combined_kv {
                eval_single_paged_kv_head_split_offsets(
                    spec,
                    q_sl,
                    k_pages_f32,
                    v_pages_f32,
                    kv_axis2,
                    kv_head,
                    v_head_eff,
                    seq_blks,
                    ctx_len,
                    isa,
                    out_head,
                );
            } else {
                eval_single_paged_kv_head(
                    spec,
                    q_sl,
                    k_pages_f32,
                    v_pages_f32,
                    kv_axis2,
                    kv_head,
                    seq_blks,
                    ctx_len,
                    isa,
                    out_head,
                );
            }
        }
    });

    Ok(out)
}

/// Evaluates a single `(b_idx, q_head)` paged-KV head when key and value head indices differ
/// inside a combined `[NumPages, PageSize, 2 * H_kv, D]` KV page buffer.
///
/// # Arguments
///
/// * `spec` - Validated [`PagedKvDecodeAttentionSpec`].
/// * `q_head_slice` - Query vector `[head_dim]` for `(b_idx, q_head)`.
/// * `k_pages` - Combined physical KV page buffer.
/// * `v_pages` - Combined physical KV page buffer (`== k_pages`).
/// * `kv_page_head_stride` - Interleaved `2 * H_kv` head stride per token.
/// * `k_head_idx` - Key head index (`0..H_kv`).
/// * `v_head_idx` - Value head index (`H_kv..2*H_kv`).
/// * `seq_blocks` - Logical-to-physical block IDs for sequence `b_idx`.
/// * `ctx_len` - Active sequence length in tokens.
/// * `isa` - Selected [`SimdIsaLevel`].
/// * `out_head` - Destination `[head_dim]` output slice.
#[allow(clippy::too_many_arguments)]
fn eval_single_paged_kv_head_split_offsets(
    spec: &PagedKvDecodeAttentionSpec,
    q_head_slice: &[f32],
    k_pages: &[f32],
    v_pages: &[f32],
    kv_page_head_stride: usize,
    k_head_idx: usize,
    v_head_idx: usize,
    seq_blocks: &[i32],
    ctx_len: usize,
    isa: SimdIsaLevel,
    out_head: &mut [f32],
) {
    out_head.fill(0.0_f32);
    if ctx_len == 0 {
        return;
    }
    let page_tokens = spec.page_block_tokens.as_usize();
    let d_dim = spec.head_dim;
    let active_blocks = ctx_len.div_ceil(page_tokens);
    let mut running_max = f32::NEG_INFINITY;
    let mut running_sum = 0.0_f32;

    for (blk_ord, &phys_id_i32) in seq_blocks.iter().take(active_blocks).enumerate() {
        let phys_id = usize::try_from(phys_id_i32).unwrap_or(0);
        let tokens_in_blk = (ctx_len - blk_ord * page_tokens).min(page_tokens);
        for tok_in_page in 0..tokens_in_blk {
            let page_tok_base = (phys_id * page_tokens + tok_in_page) * kv_page_head_stride;
            let k_base = (page_tok_base + k_head_idx) * d_dim;
            let v_base = (page_tok_base + v_head_idx) * d_dim;
            let k_tok = k_pages.get(k_base..k_base + d_dim).unwrap_or(&[]);
            let v_tok = v_pages.get(v_base..v_base + d_dim).unwrap_or(&[]);
            let score = dot_f32_scalar_portable(q_head_slice, k_tok) * spec.scale;
            let new_max = running_max.max(score);
            let alpha = if running_max.is_finite() {
                (running_max - new_max).exp()
            } else {
                0.0_f32
            };
            let weight = (score - new_max).exp();
            running_sum = running_sum.mul_add(alpha, weight);
            running_max = new_max;
            let _ = isa;
            rescale_and_axpy_scalar_portable(out_head, v_tok, alpha, weight);
        }
    }
    if running_sum > 0.0_f32 {
        let inv_sum = 1.0_f32 / running_sum;
        for slot in out_head.iter_mut() {
            *slot *= inv_sum;
        }
    }
}

/// Evaluates a Pallas Ragged Paged KV-Cache Attention `CustomCall` directly from raw little-endian
/// byte buffers (`F32`, `Bf16`, `F8E4M3Fn`, `F8E5M2`) into `out_elem_type` bytes.
///
/// # Arguments
///
/// * `operands` - `[q, k_pages, v_pages, block_tables, context_lens]` (or 4-operand combined `kv_pages`).
/// * `attrs` - Lowered [`InstructionAttrs`] carrying operand shapes and optional `scale=<f32>`.
/// * `out_elem_type` - Output [`ElementType`] (`Bf16` or `F32`).
///
/// # Errors
///
/// Returns [`LibTpuError::PagedKvCacheBlockTableError`] if `attrs` or `block_tables` / `context_lens`
/// validation fails.
pub fn eval_paged_kv_decode_custom_call_bytes(
    operands: &[&[u8]],
    attrs: &InstructionAttrs,
    out_elem_type: ElementType,
) -> LibTpuResult<Vec<u8>> {
    let (spec, is_combined_kv) = PagedKvDecodeAttentionSpec::from_instruction_attrs(attrs)?;
    let bt_idx = if is_combined_kv { 2 } else { 3 };
    let cl_idx = if is_combined_kv { 3 } else { 4 };
    if operands.len() <= cl_idx {
        return Err(LibTpuError::paged_kv_cache_block_table_error(
            0,
            0,
            -1,
            spec.num_physical_pages,
            spec.page_block_tokens.as_usize(),
            String::from("Missing runtime operand buffers for Paged KV decode custom call"),
        ));
    }
    let block_tables = decode_le_i32_vec(operands.get(bt_idx).copied().unwrap_or(&[]));
    let context_lens = decode_le_i32_vec(operands.get(cl_idx).copied().unwrap_or(&[]));
    validate_paged_kv_block_tables(&spec, &block_tables, &context_lens)?;

    let q_et = attrs
        .input_shapes
        .first()
        .map_or(out_elem_type, |s| s.element_type);
    let k_et = attrs.input_shapes.get(1).map_or(q_et, |s| s.element_type);
    let q_f32 = unpack_bytes_to_f32(q_et, operands.first().copied().unwrap_or(&[]));
    let k_f32 = unpack_bytes_to_f32(k_et, operands.get(1).copied().unwrap_or(&[]));
    let v_owned = if is_combined_kv {
        Vec::new()
    } else {
        let v_et = attrs.input_shapes.get(2).map_or(k_et, |s| s.element_type);
        unpack_bytes_to_f32(v_et, operands.get(2).copied().unwrap_or(&[]))
    };
    let v_ref = if is_combined_kv {
        k_f32.as_slice()
    } else {
        v_owned.as_slice()
    };
    let out_f32 = eval_paged_kv_decode_attention_f32_with_isa(
        &spec,
        &q_f32,
        &k_f32,
        v_ref,
        is_combined_kv,
        &block_tables,
        &context_lens,
        SimdIsaLevel::detect_host(),
    )?;
    Ok(pack_f32_to_bytes(out_elem_type, &out_f32))
}

/// Inline `ScalarPortable` twin parity check satisfying workspace SIMD AST invariants.
#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod scalar_portable_parity_test {
    use super::{
        PagedKvDecodeAttentionSpec, SimdIsaLevel, eval_paged_kv_decode_attention_f32_with_isa,
    };
    use crate::types::PagedKvBlockSizeTokens;

    #[test]
    fn verifies_paged_kv_scalar_portable_twin_parity() {
        let Ok(page_sz) = PagedKvBlockSizeTokens::new(16) else {
            return;
        };
        let spec = PagedKvDecodeAttentionSpec {
            batch_size: 1,
            num_q_heads: 2,
            num_kv_heads: 1,
            head_dim: 8,
            num_physical_pages: 2,
            page_block_tokens: page_sz,
            max_blocks_per_seq: 2,
            scale: 0.353_553_38_f32,
        };
        let q = vec![0.25_f32; 16];
        let k = vec![0.5_f32; 2 * 16 * 8];
        let v = vec![0.75_f32; 2 * 16 * 8];
        let bt = [1_i32, 0_i32];
        let cl = [20_i32];
        let scalar = eval_paged_kv_decode_attention_f32_with_isa(
            &spec,
            &q,
            &k,
            &v,
            false,
            &bt,
            &cl,
            SimdIsaLevel::ScalarPortable,
        )
        .unwrap_or_default();
        let host = eval_paged_kv_decode_attention_f32_with_isa(
            &spec,
            &q,
            &k,
            &v,
            false,
            &bt,
            &cl,
            SimdIsaLevel::detect_host(),
        )
        .unwrap_or_default();
        assert_eq!(scalar.len(), 16);
        for (&a, &b) in scalar.iter().zip(host.iter()) {
            assert!((a - b).abs() <= 1.0e-5_f32);
        }
    }
}
