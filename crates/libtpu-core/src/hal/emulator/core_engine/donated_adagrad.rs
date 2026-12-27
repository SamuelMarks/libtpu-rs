//! Zero-staging in-place donated two-table `F32` `SparseCore` Adagrad fast-path.
//!
//! Eliminates `64 MiB`–`128 MiB` table staging copies and hash-table probing overhead when
//! `jax.jit(..., donate_argnums=(0, 1))` mutates `(table, accum)` in place inside
//! [`super::SparseHbmStore`], using 4-way unrolled 16-lane SIMD (`NEON` `vsqrtq_f32`/`vdivq_f32`,
//! `x86_64` `AVX2+FMA`, and an inline `ScalarPortable` twin) plus Apple Silicon P-core GCD
//! / [`crate::hal::active_gemm_worker_pool`] parallel scatter-updates across unique 64-byte rows.

use super::{ArchitecturalBitStreamEngine, SparseHbmStore};
use crate::compiler::CompiledProgram;
use crate::error::{LibTpuError, LibTpuResult};
use crate::hal::SimdIsaLevel;
use crate::types::{CollectiveReductionOp, ElementType};
use parking_lot::Mutex;
use std::sync::Arc;

/// Cached `(rows, cols, nnz, lr_scale, eps, wrap_neg)` two-table Adagrad step descriptor.
type DualAdagradSpec = (usize, usize, usize, f32, f32, bool);

/// Direct-mapped `(resolved_rows, seen_row, seen_epoch, epoch_counter)` TLS scratch tuple.
type AdagradIdxScratch = (Vec<usize>, Vec<usize>, Vec<u32>, u32);

std::thread_local! {
    /// Direct-mapped 8-slot TLS cache mapping `sealed_resident_hash64` -> `Option<DualAdagradSpec>`.
    static ADAGRAD_SPEC_TLS: std::cell::RefCell<[(u64, Option<DualAdagradSpec>); 8]> =
        const { std::cell::RefCell::new([(0, None); 8]) };
    /// Reusable `(resolved_rows, seen_row, seen_epoch, epoch_counter)` scratch for zero-alloc duplicate detection.
    static ADAGRAD_IDX_SCRATCH_TLS: std::cell::RefCell<AdagradIdxScratch> =
        const { std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new(), 1_u32)) };
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[link(name = "System", kind = "dylib")]
unsafe extern "C" {
    /// Returns the Darwin Grand Central Dispatch global concurrent queue for `identifier`
    /// (`0x21` = `QOS_CLASS_USER_INTERACTIVE`, pinned to Apple Silicon `perflevel0` P-cores).
    ///
    /// # Arguments
    ///
    /// * `identifier` - GCD `QoS` class (`0x21` = `QOS_CLASS_USER_INTERACTIVE`).
    /// * `flags` - Reserved queue flags (`0`).
    fn dispatch_get_global_queue(identifier: isize, flags: usize) -> *mut core::ffi::c_void;

    /// Synchronously executes `work(context, shard_index)` across `0..iterations` on `queue`.
    ///
    /// # Arguments
    ///
    /// * `iterations` - Number of parallel shard invocations.
    /// * `queue` - Target GCD queue handle returned by [`dispatch_get_global_queue`].
    /// * `context` - Opaque caller stack context pointer forwarded to `work`.
    /// * `work` - C callback `fn(context, shard_index)`.
    fn dispatch_apply_f(
        iterations: usize,
        queue: *mut core::ffi::c_void,
        context: *mut core::ffi::c_void,
        work: extern "C" fn(*mut core::ffi::c_void, usize),
    );
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
/// Stack context forwarded to [`apple_pcore_adagrad_shard_worker`] across disjoint unique rows.
#[repr(C)]
struct ApplePcoreAdagradShardCtx {
    /// Base mutable pointer to the donated `F32` parameter table (`[rows * cols]`).
    t_ptr: *mut f32,
    /// Total `f32` element length of `t_ptr`.
    t_len: usize,
    /// Base mutable pointer to the donated `F32` Adagrad accumulator table (`[rows * cols]`).
    a_ptr: *mut f32,
    /// Total `f32` element length of `a_ptr`.
    a_len: usize,
    /// Base read-only pointer to the `[nnz * cols]` gradient tensor.
    gr_ptr: *const f32,
    /// Total `f32` element length of `gr_ptr`.
    gr_len: usize,
    /// Base read-only pointer to validated, duplicate-free row indices (`[nnz]`).
    rows_ptr: *const usize,
    /// Total active row count (`nnz`).
    nnz: usize,
    /// Embedding feature width (`cols`).
    cols: usize,
    /// Rows assigned per P-core shard.
    rows_per_shard: usize,
    /// Signed learning-rate factor (e.g., `-0.05`).
    lr_scale: f32,
    /// Numerical stability epsilon (e.g., `1.0e-6`).
    eps: f32,
    /// Active [`SimdIsaLevel`] dispatch level.
    isa: SimdIsaLevel,
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
/// GCD `dispatch_apply_f` callback updating a disjoint `[start .. end)` slice of unique 64B-aligned rows.
///
/// # Arguments
///
/// * `raw_ctx` - Pointer to stack-allocated [`ApplePcoreAdagradShardCtx`].
/// * `shard_idx` - Zero-based P-core shard ordinal.
extern "C" fn apple_pcore_adagrad_shard_worker(raw_ctx: *mut core::ffi::c_void, shard_idx: usize) {
    // SAFETY: `raw_ctx` points to a live stack `ApplePcoreAdagradShardCtx` for the synchronous
    // duration of `dispatch_apply_f`, and every row index in `rows_ptr[0..nnz]` is verified
    // strictly unique and `< rows` with `(cols * 4) % 64 == 0`, so every worker mutates disjoint
    // 64-byte-aligned `[r * cols .. (r + 1) * cols)` sub-slices of `t_ptr` and `a_ptr`.
    let ctx = unsafe { &*(raw_ctx.cast::<ApplePcoreAdagradShardCtx>()) };
    let start = shard_idx.saturating_mul(ctx.rows_per_shard);
    if start >= ctx.nnz {
        return;
    }
    let end = (start + ctx.rows_per_shard).min(ctx.nnz);
    let cols = ctx.cols;
    // SAFETY: `rows_ptr` has `ctx.nnz` valid elements and `gr_ptr` has `ctx.gr_len` valid elements.
    let (idx_slice, gr_all) = unsafe {
        (
            std::slice::from_raw_parts(ctx.rows_ptr, ctx.nnz),
            std::slice::from_raw_parts(ctx.gr_ptr, ctx.gr_len),
        )
    };
    let sub_idx = idx_slice.get(start..end).unwrap_or(&[]);
    for (local_i, &r) in sub_idx.iter().enumerate() {
        if let Some(&ahead_r) = sub_idx.get(local_i + 12) {
            let ahead_off = ahead_r.saturating_mul(cols);
            if ahead_off < ctx.t_len && ahead_off < ctx.a_len {
                // SAFETY: `prfm pldl1keep` is a non-faulting L1 cache prefetch hint.
                unsafe {
                    let pa = ctx.a_ptr.add(ahead_off);
                    let pt = ctx.t_ptr.add(ahead_off);
                    std::arch::asm!(
                        "prfm pldl1keep, [{pa}]",
                        "prfm pldl1keep, [{pt}]",
                        pa = in(reg) pa,
                        pt = in(reg) pt,
                        options(nostack, readonly, preserves_flags),
                    );
                }
            }
        }
        let off = r.saturating_mul(cols);
        let g_off = (start + local_i).saturating_mul(cols);
        if off.saturating_add(cols) <= ctx.t_len
            && off.saturating_add(cols) <= ctx.a_len
            && let Some(g_row) = gr_all.get(g_off..g_off + cols)
        {
            // SAFETY: `r` is unique across the entire `[0..nnz)` batch, so `[off .. off + cols)`
            // in `t_ptr` and `a_ptr` is exclusively owned by this `shard_idx`.
            let (t_row, a_row) = unsafe {
                (
                    std::slice::from_raw_parts_mut(ctx.t_ptr.add(off), cols),
                    std::slice::from_raw_parts_mut(ctx.a_ptr.add(off), cols),
                )
            };
            apply_adagrad_fused_row_f32_with_isa(
                t_row,
                a_row,
                g_row,
                ctx.lr_scale,
                ctx.eps,
                ctx.isa,
            );
        }
    }
}

/// Architecture-independent `ScalarPortable` twin for single-pass fused Adagrad row updates
/// (`a += g^2; t += (lr_scale * g) / (sqrt(max(a, 0)) + eps)`).
///
/// # Arguments
///
/// * `t_row` - Mutable parameter row `[cols]`.
/// * `a_row` - Mutable Adagrad accumulator row `[cols]`.
/// * `g_row` - Read-only gradient row `[cols]`.
/// * `lr_scale` - Signed learning-rate factor (e.g., `-0.05`).
/// * `eps` - Numerical stability epsilon (e.g., `1.0e-6`).
#[inline]
pub(super) fn apply_adagrad_fused_row_f32_portable(
    t_row: &mut [f32],
    a_row: &mut [f32],
    g_row: &[f32],
    lr_scale: f32,
    eps: f32,
) {
    let len = t_row.len().min(a_row.len()).min(g_row.len());
    for ((t_slot, a_slot), &gv) in t_row
        .iter_mut()
        .zip(a_row.iter_mut())
        .zip(g_row.iter())
        .take(len)
    {
        let a_new = gv.mul_add(gv, *a_slot);
        *a_slot = a_new;
        *t_slot = (lr_scale * gv).mul_add(1.0_f32 / (a_new.max(0.0_f32).sqrt() + eps), *t_slot);
    }
}

/// Architecture-independent `ScalarPortable` twin for Pass-2 duplicate-index parameter updates
/// (`t += (lr_scale * g) / (sqrt(max(a, 0)) + eps)`).
///
/// # Arguments
///
/// * `t_row` - Mutable parameter row `[cols]`.
/// * `a_row` - Read-only updated Adagrad accumulator row `[cols]`.
/// * `g_row` - Read-only gradient row `[cols]`.
/// * `lr_scale` - Signed learning-rate factor.
/// * `eps` - Numerical stability epsilon.
#[inline]
pub(super) fn apply_adagrad_param_only_row_f32_portable(
    t_row: &mut [f32],
    a_row: &[f32],
    g_row: &[f32],
    lr_scale: f32,
    eps: f32,
) {
    let len = t_row.len().min(a_row.len()).min(g_row.len());
    for ((t_slot, &av), &gv) in t_row
        .iter_mut()
        .zip(a_row.iter())
        .zip(g_row.iter())
        .take(len)
    {
        *t_slot = (lr_scale * gv).mul_add(1.0_f32 / (av.max(0.0_f32).sqrt() + eps), *t_slot);
    }
}

#[cfg(target_arch = "x86_64")]
/// `x86_64` `AVX2+FMA` 8-lane fused Adagrad update kernel (`_mm256_fmadd_ps` + `_mm256_sqrt_ps` + `_mm256_div_ps`).
///
/// # Arguments
///
/// * `t_row` - Mutable parameter row `[cols]`.
/// * `a_row` - Mutable Adagrad accumulator row `[cols]`.
/// * `g_row` - Read-only gradient row `[cols]`.
/// * `lr_scale` - Signed learning-rate factor.
/// * `eps` - Numerical stability epsilon.
///
/// # Safety
///
/// Caller must verify `avx2` and `fma` CPU features are enabled on the active `x86_64` host.
#[target_feature(enable = "avx2,fma")]
unsafe fn apply_adagrad_fused_row_f32_avx2(
    t_row: &mut [f32],
    a_row: &mut [f32],
    g_row: &[f32],
    lr_scale: f32,
    eps: f32,
) -> usize {
    use core::arch::x86_64::{
        _mm256_add_ps, _mm256_div_ps, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_max_ps,
        _mm256_mul_ps, _mm256_set1_ps, _mm256_setzero_ps, _mm256_sqrt_ps, _mm256_storeu_ps,
    };
    let len = t_row.len().min(a_row.len()).min(g_row.len());
    let mut idx = 0_usize;
    // SAFETY: `avx2` + `fma` are active per `# Safety`, and `idx + 8 <= len` bounds all unaligned loads/stores.
    unsafe {
        let vlr = _mm256_set1_ps(lr_scale);
        let veps = _mm256_set1_ps(eps);
        let vzero = _mm256_setzero_ps();
        while idx + 8 <= len {
            let tp = t_row.as_mut_ptr().add(idx);
            let ap = a_row.as_mut_ptr().add(idx);
            let gp = g_row.as_ptr().add(idx);
            let vg = _mm256_loadu_ps(gp);
            let va = _mm256_loadu_ps(ap);
            let vt = _mm256_loadu_ps(tp);
            let an = _mm256_fmadd_ps(vg, vg, va);
            _mm256_storeu_ps(ap, an);
            let denom = _mm256_add_ps(_mm256_sqrt_ps(_mm256_max_ps(an, vzero)), veps);
            let step = _mm256_div_ps(_mm256_mul_ps(vlr, vg), denom);
            _mm256_storeu_ps(tp, _mm256_add_ps(vt, step));
            idx += 8;
        }
    }
    idx
}

/// Applies a single-pass fused Adagrad row update (`a += g^2; t += (lr_scale * g) / (sqrt(a) + eps)`),
/// saturating all 4 FP/SIMD pipes via 4-way unrolled 16-lane `NEON` `vsqrtq_f32`/`vdivq_f32` (or `AVX2+FMA`).
///
/// # Arguments
///
/// * `t_row` - Mutable parameter row `[cols]`.
/// * `a_row` - Mutable Adagrad accumulator row `[cols]`.
/// * `g_row` - Read-only gradient row `[cols]`.
/// * `lr_scale` - Signed learning-rate factor (e.g., `-0.05`).
/// * `eps` - Numerical stability epsilon (e.g., `1.0e-6`).
/// * `isa` - Active [`SimdIsaLevel`] (`ScalarPortable` selects [`apply_adagrad_fused_row_f32_portable`]).
#[inline]
pub(super) fn apply_adagrad_fused_row_f32_with_isa(
    t_row: &mut [f32],
    a_row: &mut [f32],
    g_row: &[f32],
    lr_scale: f32,
    eps: f32,
    isa: SimdIsaLevel,
) {
    if isa == SimdIsaLevel::ScalarPortable {
        apply_adagrad_fused_row_f32_portable(t_row, a_row, g_row, lr_scale, eps);
        return;
    }
    let len = t_row.len().min(a_row.len()).min(g_row.len());
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    let mut idx = 0_usize;
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let idx = 0_usize;
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::{
            vaddq_f32, vdivq_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32, vmaxq_f32, vmulq_f32,
            vsqrtq_f32, vst1q_f32,
        };
        // SAFETY: `aarch64` guarantees NEON (`float32x4_t`), and `idx + 16 <= len` / `idx + 4 <= len`
        // bounds every load and store within `t_row`, `a_row`, and `g_row`.
        unsafe {
            let vlr = vdupq_n_f32(lr_scale);
            let veps = vdupq_n_f32(eps);
            let vzero = vdupq_n_f32(0.0_f32);
            while idx + 16 <= len {
                let tp0 = t_row.as_mut_ptr().add(idx);
                let ap0 = a_row.as_mut_ptr().add(idx);
                let gp0 = g_row.as_ptr().add(idx);

                let vg0 = vld1q_f32(gp0);
                let vg1 = vld1q_f32(gp0.add(4));
                let vg2 = vld1q_f32(gp0.add(8));
                let vg3 = vld1q_f32(gp0.add(12));

                let va0 = vfmaq_f32(vld1q_f32(ap0), vg0, vg0);
                let va1 = vfmaq_f32(vld1q_f32(ap0.add(4)), vg1, vg1);
                let va2 = vfmaq_f32(vld1q_f32(ap0.add(8)), vg2, vg2);
                let va3 = vfmaq_f32(vld1q_f32(ap0.add(12)), vg3, vg3);

                vst1q_f32(ap0, va0);
                vst1q_f32(ap0.add(4), va1);
                vst1q_f32(ap0.add(8), va2);
                vst1q_f32(ap0.add(12), va3);

                let d0 = vaddq_f32(vsqrtq_f32(vmaxq_f32(va0, vzero)), veps);
                let d1 = vaddq_f32(vsqrtq_f32(vmaxq_f32(va1, vzero)), veps);
                let d2 = vaddq_f32(vsqrtq_f32(vmaxq_f32(va2, vzero)), veps);
                let d3 = vaddq_f32(vsqrtq_f32(vmaxq_f32(va3, vzero)), veps);

                let st0 = vdivq_f32(vmulq_f32(vlr, vg0), d0);
                let st1 = vdivq_f32(vmulq_f32(vlr, vg1), d1);
                let st2 = vdivq_f32(vmulq_f32(vlr, vg2), d2);
                let st3 = vdivq_f32(vmulq_f32(vlr, vg3), d3);

                vst1q_f32(tp0, vaddq_f32(vld1q_f32(tp0), st0));
                vst1q_f32(tp0.add(4), vaddq_f32(vld1q_f32(tp0.add(4)), st1));
                vst1q_f32(tp0.add(8), vaddq_f32(vld1q_f32(tp0.add(8)), st2));
                vst1q_f32(tp0.add(12), vaddq_f32(vld1q_f32(tp0.add(12)), st3));
                idx += 16;
            }
            while idx + 4 <= len {
                let tp = t_row.as_mut_ptr().add(idx);
                let ap = a_row.as_mut_ptr().add(idx);
                let gp = g_row.as_ptr().add(idx);
                let vg = vld1q_f32(gp);
                let va = vfmaq_f32(vld1q_f32(ap), vg, vg);
                vst1q_f32(ap, va);
                let denom = vaddq_f32(vsqrtq_f32(vmaxq_f32(va, vzero)), veps);
                let step = vdivq_f32(vmulq_f32(vlr, vg), denom);
                vst1q_f32(tp, vaddq_f32(vld1q_f32(tp), step));
                idx += 4;
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: Runtime `is_x86_feature_detected!("avx2")` and `"fma"` checks succeeded.
            idx = unsafe { apply_adagrad_fused_row_f32_avx2(t_row, a_row, g_row, lr_scale, eps) };
        }
    }
    if idx < len {
        apply_adagrad_fused_row_f32_portable(
            t_row.get_mut(idx..len).unwrap_or(&mut []),
            a_row.get_mut(idx..len).unwrap_or(&mut []),
            g_row.get(idx..len).unwrap_or(&[]),
            lr_scale,
            eps,
        );
    }
}

/// Applies Pass-2 Adagrad parameter updates (`t += (lr_scale * g) / (sqrt(a) + eps)`) when duplicate indices exist.
///
/// # Arguments
///
/// * `t_row` - Mutable parameter row `[cols]`.
/// * `a_row` - Read-only updated accumulator row `[cols]`.
/// * `g_row` - Read-only gradient row `[cols]`.
/// * `lr_scale` - Signed learning-rate factor.
/// * `eps` - Numerical stability epsilon.
/// * `isa` - Active [`SimdIsaLevel`] (`ScalarPortable` selects [`apply_adagrad_param_only_row_f32_portable`]).
#[inline]
pub(super) fn apply_adagrad_param_only_row_f32_with_isa(
    t_row: &mut [f32],
    a_row: &[f32],
    g_row: &[f32],
    lr_scale: f32,
    eps: f32,
    isa: SimdIsaLevel,
) {
    if isa == SimdIsaLevel::ScalarPortable {
        apply_adagrad_param_only_row_f32_portable(t_row, a_row, g_row, lr_scale, eps);
        return;
    }
    let len = t_row.len().min(a_row.len()).min(g_row.len());
    #[cfg(target_arch = "aarch64")]
    let mut idx = 0_usize;
    #[cfg(not(target_arch = "aarch64"))]
    let idx = 0_usize;
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::{
            vaddq_f32, vdivq_f32, vdupq_n_f32, vld1q_f32, vmaxq_f32, vmulq_f32, vsqrtq_f32,
            vst1q_f32,
        };
        // SAFETY: `aarch64` guarantees NEON (`float32x4_t`), and `idx + 4 <= len` bounds every load/store.
        unsafe {
            let vlr = vdupq_n_f32(lr_scale);
            let veps = vdupq_n_f32(eps);
            let vzero = vdupq_n_f32(0.0_f32);
            while idx + 4 <= len {
                let tp = t_row.as_mut_ptr().add(idx);
                let ap = a_row.as_ptr().add(idx);
                let gp = g_row.as_ptr().add(idx);
                let vg = vld1q_f32(gp);
                let va = vld1q_f32(ap);
                let denom = vaddq_f32(vsqrtq_f32(vmaxq_f32(va, vzero)), veps);
                let step = vdivq_f32(vmulq_f32(vlr, vg), denom);
                vst1q_f32(tp, vaddq_f32(vld1q_f32(tp), step));
                idx += 4;
            }
        }
    }
    if idx < len {
        apply_adagrad_param_only_row_f32_portable(
            t_row.get_mut(idx..len).unwrap_or(&mut []),
            a_row.get(idx..len).unwrap_or(&[]),
            g_row.get(idx..len).unwrap_or(&[]),
            lr_scale,
            eps,
        );
    }
}

/// Classifies whether `prog` is a 4-input (`table`, `accum`, `indices`, `grads`), 2-output
/// (`updated_table`, `updated_accum`) `F32` `SparseCore` Adagrad update kernel.
///
/// # Arguments
///
/// * `prog` - Candidate [`CompiledProgram`] to inspect.
#[must_use]
fn classify_dual_table_adagrad_program(prog: &CompiledProgram) -> Option<DualAdagradSpec> {
    if prog.parameter_shapes.len() != 4 || prog.output_slots.len() != 2 {
        return None;
    }
    let t_sh = prog.parameter_shapes.first()?;
    let a_sh = prog.parameter_shapes.get(1)?;
    let ix_sh = prog.parameter_shapes.get(2)?;
    let gr_sh = prog.parameter_shapes.get(3)?;
    if t_sh.element_type != ElementType::F32
        || a_sh.element_type != ElementType::F32
        || ix_sh.element_type != ElementType::S32
        || gr_sh.element_type != ElementType::F32
        || t_sh.dims != a_sh.dims
        || t_sh.dims.len() != 2
        || ix_sh.dims.len() != 1
        || gr_sh.dims.len() != 2
        || gr_sh.dims.first() != ix_sh.dims.first()
        || gr_sh.dims.get(1) != t_sh.dims.get(1)
    {
        return None;
    }
    let rows = usize::try_from(*t_sh.dims.first()?).ok()?;
    let cols = usize::try_from(*t_sh.dims.get(1)?).ok()?;
    let nnz = usize::try_from(*ix_sh.dims.first()?).ok()?;
    if rows == 0 || cols == 0 || nnz == 0 {
        return None;
    }
    let mut sc_accum_slot: Option<usize> = None;
    let mut sc_param_slot: Option<usize> = None;
    let mut sc_count = 0_usize;
    let mut has_gather_from_accum = false;
    let mut has_sqrt = false;
    let mut has_div = false;
    let mut wrap_neg = false;
    let mut f32_consts: smallvec::SmallVec<[f32; 8]> = smallvec::SmallVec::new();
    let push_const = |list: &mut smallvec::SmallVec<[f32; 8]>, val: f32| {
        if val != 0.0_f32 && val.is_finite() && !list.iter().any(|&c| (c - val).abs() <= 1.0e-12) {
            list.push(val);
        }
    };

    for b in &prog.instruction_bundles {
        match b.opcode {
            crate::compiler::TpuOpCode::SparseCoreEmbeddingUpdateFused => {
                sc_count += 1;
                let sc = b.attrs.sparsecore_embedding_update.as_ref()?;
                if sc.has_probe_gather
                    || sc.scatter_overwrite
                    || b.attrs.reduce_op_kind != CollectiveReductionOp::Sum
                    || sc.table_rows != rows
                    || sc.feature_width != cols
                {
                    return None;
                }
                if b.operand_slots.first() == Some(&1) {
                    sc_accum_slot = Some(b.output_slot);
                } else if b.operand_slots.first() == Some(&0) {
                    sc_param_slot = Some(b.output_slot);
                } else {
                    return None;
                }
            }
            crate::compiler::TpuOpCode::Gather => {
                if sc_accum_slot.is_some() && b.operand_slots.first() == sc_accum_slot.as_ref() {
                    has_gather_from_accum = true;
                }
            }
            crate::compiler::TpuOpCode::Sqrt => has_sqrt = true,
            crate::compiler::TpuOpCode::DivF32 => has_div = true,
            crate::compiler::TpuOpCode::CompareLt => wrap_neg = true,
            crate::compiler::TpuOpCode::Constant => {
                if b.attrs
                    .output_shape
                    .as_ref()
                    .is_some_and(|s| s.element_type == ElementType::F32)
                    && let Some(&b4) = b.attrs.constant_bytes.first_chunk::<4>().or_else(|| {
                        b.attrs
                            .constant_slab
                            .as_ref()
                            .and_then(|slab| slab.as_slice().first_chunk::<4>())
                    })
                {
                    push_const(&mut f32_consts, f32::from_le_bytes(b4));
                }
            }
            crate::compiler::TpuOpCode::FusedElementwise => {
                if let Some(ref dag) = b.attrs.fused_dag {
                    for op in &dag.ops {
                        if op.opcode == crate::compiler::TpuOpCode::Sqrt {
                            has_sqrt = true;
                        }
                        if op.opcode == crate::compiler::TpuOpCode::DivF32 {
                            has_div = true;
                        }
                        for src in [op.src0, op.src1, op.src2] {
                            if let crate::compiler::FusedOperandSource::InlineConstF32(bits) = src {
                                push_const(&mut f32_consts, f32::from_bits(bits));
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    if sc_count != 2
        || !has_gather_from_accum
        || !has_sqrt
        || !has_div
        || prog.output_slots.first().copied() != sc_param_slot
        || prog.output_slots.get(1).copied() != sc_accum_slot
        || f32_consts.len() != 2
    {
        return None;
    }
    let mut lr_opt: Option<f32> = None;
    let mut eps_opt: Option<f32> = None;
    for &c in &f32_consts {
        if c < 0.0_f32 {
            lr_opt = Some(c);
        } else if c <= 1.0e-2_f32 {
            eps_opt = Some(c);
        }
    }
    Some((rows, cols, nnz, lr_opt?, eps_opt?, wrap_neg))
}

impl ArchitecturalBitStreamEngine {
    /// Issues a non-faulting L1 cache prefetch hint for `buf[elem_off]` during sparse table updates.
    ///
    /// # Arguments
    ///
    /// * `buf` - Target embedding or accumulator `f32` table slice.
    /// * `elem_off` - Element offset to prefetch.
    #[inline]
    #[allow(clippy::missing_const_for_fn)]
    fn prefetch_adagrad_single_row(buf: &[f32], elem_off: usize) {
        if elem_off < buf.len() {
            #[cfg(target_arch = "aarch64")]
            {
                let ptr = buf.as_ptr().wrapping_add(elem_off);
                // SAFETY: `prfm pldl1keep` is a non-faulting hardware cache-line prefetch hint.
                unsafe {
                    std::arch::asm!(
                        "prfm pldl1keep, [{p}]",
                        p = in(reg) ptr,
                        options(nostack, readonly, preserves_flags),
                    );
                }
            }
            #[cfg(target_arch = "x86_64")]
            {
                let ptr = buf.as_ptr().wrapping_add(elem_off).cast::<i8>();
                // SAFETY: `_mm_prefetch` is a non-faulting hardware cache-line prefetch hint.
                unsafe {
                    core::arch::x86_64::_mm_prefetch(ptr, core::arch::x86_64::_MM_HINT_T0);
                }
            }
        }
    }

    /// Issues non-faulting L1 cache prefetch hints for both `t_buf[elem_off]` and `a_buf[elem_off]`.
    ///
    /// # Arguments
    ///
    /// * `t_buf` - Target parameter embedding `f32` table slice.
    /// * `a_buf` - Target Adagrad accumulator `f32` table slice.
    /// * `elem_off` - Element offset to prefetch in both tables.
    #[inline]
    fn prefetch_adagrad_row_pair(t_buf: &[f32], a_buf: &[f32], elem_off: usize) {
        Self::prefetch_adagrad_single_row(a_buf, elem_off);
        Self::prefetch_adagrad_single_row(t_buf, elem_off);
    }

    /// Inspects `rodata_prog` (memoized by `sealed_resident_hash64`) and executes donated two-table
    /// `F32` `SparseCore` Adagrad (`a_next = a + g^2; t_next = t + (lr_scale * g) / (sqrt(a_next[ix]) + eps)`)
    /// directly in-place over [`SparseHbmStore`] with **zero** intermediate heap buffer allocations.
    ///
    /// # Arguments
    ///
    /// * `hbm` - Shared [`SparseHbmStore`].
    /// * `rodata_prog` - Candidate [`CompiledProgram`].
    /// * `inputs` - `(input_hbm_addr, input_byte_len)` parameter descriptors.
    /// * `outputs` - `(output_hbm_addr, output_byte_len)` output descriptors.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::EmbeddingScatterBoundsError`] if any index in `inputs[2]` falls outside `[0, rows)`.
    #[allow(clippy::type_complexity)]
    pub(super) fn try_execute_donated_dual_table_adagrad_in_place(
        hbm: &Arc<Mutex<SparseHbmStore>>,
        rodata_prog: &CompiledProgram,
        inputs: &[(u64, usize)],
        outputs: &[(u64, usize)],
    ) -> LibTpuResult<Option<(Vec<Vec<u8>>, Vec<bool>)>> {
        Self::try_execute_donated_dual_table_adagrad_in_place_with_isa(
            hbm,
            rodata_prog,
            inputs,
            outputs,
            SimdIsaLevel::detect_host(),
        )
    }

    /// Executes [`Self::try_execute_donated_dual_table_adagrad_in_place`] using an explicit `host_isa`.
    ///
    /// # Arguments
    ///
    /// * `hbm` - Shared [`SparseHbmStore`].
    /// * `rodata_prog` - Candidate [`CompiledProgram`].
    /// * `inputs` - `(input_hbm_addr, input_byte_len)` parameter descriptors.
    /// * `outputs` - `(output_hbm_addr, output_byte_len)` output descriptors.
    /// * `host_isa` - Active [`SimdIsaLevel`] dispatch target.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::EmbeddingScatterBoundsError`] if any index in `inputs[2]` falls outside `[0, rows)`.
    #[allow(clippy::type_complexity, clippy::too_many_lines)]
    fn try_execute_donated_dual_table_adagrad_in_place_with_isa(
        hbm: &Arc<Mutex<SparseHbmStore>>,
        rodata_prog: &CompiledProgram,
        inputs: &[(u64, usize)],
        outputs: &[(u64, usize)],
        host_isa: SimdIsaLevel,
    ) -> LibTpuResult<Option<(Vec<Vec<u8>>, Vec<bool>)>> {
        let &[t_in, a_in, ix_in, gr_in] = inputs else {
            return Ok(None);
        };
        let &[t_out, a_out] = outputs else {
            return Ok(None);
        };
        if t_in != t_out || a_in != a_out || t_in.0 == 0 || a_in.0 == 0 || t_in.0 == a_in.0 {
            return Ok(None);
        }

        let hash = rodata_prog.sealed_resident_hash64;
        let spec_opt = if hash != 0 {
            let slot = usize::try_from(hash & 7).unwrap_or(0);
            ADAGRAD_SPEC_TLS.with(|cell| {
                if let Some((_, cached)) =
                    cell.borrow().get(slot).copied().filter(|&(k, _)| k == hash)
                {
                    return cached;
                }
                let computed = classify_dual_table_adagrad_program(rodata_prog);
                for entry in cell.borrow_mut().iter_mut().skip(slot).take(1) {
                    *entry = (hash, computed);
                }
                computed
            })
        } else {
            classify_dual_table_adagrad_program(rodata_prog)
        };
        let Some((rows, cols, nnz, lr_scale, eps, wrap_neg)) = spec_opt else {
            return Ok(None);
        };

        let row_bytes = cols.saturating_mul(4);
        let expected_tbl_bytes = rows.saturating_mul(row_bytes);
        let expected_ix_bytes = nnz.saturating_mul(4);
        let expected_gr_bytes = nnz.saturating_mul(row_bytes);
        if t_in.1 < expected_tbl_bytes
            || a_in.1 < expected_tbl_bytes
            || ix_in.1 < expected_ix_bytes
            || gr_in.1 < expected_gr_bytes
        {
            return Ok(None);
        }

        let mut hbm_guard = hbm.lock();
        hbm_guard.materialize_periodic_inputs(inputs);
        let Some((t_bytes, a_bytes, ix_bytes, gr_bytes)) = hbm_guard
            .borrow_two_disjoint_mut_and_two_ro(
                (t_in.0, expected_tbl_bytes),
                (a_in.0, expected_tbl_bytes),
                (ix_in.0, expected_ix_bytes),
                (gr_in.0, expected_gr_bytes),
            )
        else {
            return Ok(None);
        };
        let (Ok(t_f32), Ok(a_f32), Ok(gr_f32)) = (
            bytemuck::try_cast_slice_mut::<u8, f32>(t_bytes),
            bytemuck::try_cast_slice_mut::<u8, f32>(a_bytes),
            bytemuck::try_cast_slice::<u8, f32>(gr_bytes),
        ) else {
            return Ok(None);
        };

        let rows_i64 = i64::try_from(rows).unwrap_or(i64::MAX);
        ADAGRAD_IDX_SCRATCH_TLS.with(|scratch_cell| -> LibTpuResult<()> {
            let mut guard = scratch_cell.borrow_mut();
            let (resolved_rows, seen_row, seen_epoch, cur_epoch) = &mut *guard;
            if seen_epoch.is_empty() {
                seen_row.resize(16_384, 0_usize);
                seen_epoch.resize(16_384, 0_u32);
            }
            *cur_epoch = cur_epoch.wrapping_add(1);
            if *cur_epoch == 0 {
                seen_epoch.fill(0_u32);
                *cur_epoch = 1_u32;
            }
            let ep = *cur_epoch;
            let mask = seen_epoch.len() - 1;
            resolved_rows.clear();
            if resolved_rows.capacity() < nnz {
                resolved_rows.reserve(nnz - resolved_rows.capacity());
            }
            let mut has_duplicates = false;
            let mut strictly_monotonic = true;
            let mut prev_idx64 = -1_i64;
            let mut hash_seeded = false;
            for ch in ix_bytes.chunks_exact(4).take(nnz) {
                let &[b0, b1, b2, b3] = ch.first_chunk::<4>().unwrap_or(&[0_u8; 4]);
                let mut idx64 = i64::from(i32::from_le_bytes([b0, b1, b2, b3]));
                if wrap_neg && idx64 < 0 {
                    idx64 += rows_i64;
                }
                if idx64 < 0 || idx64 >= rows_i64 {
                    return Err(LibTpuError::EmbeddingScatterBoundsError(Box::new(
                        crate::error::EmbeddingScatterBoundsDetail {
                            table_rows: rows,
                            feature_width: cols,
                            offending_index: idx64,
                            reason: String::from("Scatter row index out of embedding table bounds"),
                        },
                    )));
                }
                let r = usize::try_from(idx64).unwrap_or(0);
                if strictly_monotonic && idx64 > prev_idx64 {
                    prev_idx64 = idx64;
                    resolved_rows.push(r);
                    continue;
                }
                strictly_monotonic = false;
                if nnz > (seen_epoch.len() / 2) {
                    has_duplicates = true;
                    resolved_rows.push(r);
                    continue;
                }
                if !hash_seeded {
                    hash_seeded = true;
                    for &prior_r in resolved_rows.iter() {
                        let mut ph = usize::try_from(
                            (prior_r as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15_u64)
                                & (mask as u64),
                        )
                        .unwrap_or(0);
                        loop {
                            if seen_epoch.get(ph).copied().unwrap_or(0) != ep {
                                let mut fb_ep = 0_u32;
                                let mut fb_r = 0_usize;
                                *seen_epoch.get_mut(ph).unwrap_or(&mut fb_ep) = ep;
                                *seen_row.get_mut(ph).unwrap_or(&mut fb_r) = prior_r;
                                break;
                            }
                            ph = (ph + 1) & mask;
                        }
                    }
                }
                resolved_rows.push(r);
                if !has_duplicates {
                    let mut h = usize::try_from(
                        (r as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15_u64) & (mask as u64),
                    )
                    .unwrap_or(0);
                    loop {
                        let slot_ep = seen_epoch.get(h).copied().unwrap_or(0);
                        if slot_ep != ep {
                            let mut fb_ep = 0_u32;
                            let mut fb_r = 0_usize;
                            *seen_epoch.get_mut(h).unwrap_or(&mut fb_ep) = ep;
                            *seen_row.get_mut(h).unwrap_or(&mut fb_r) = r;
                            break;
                        }
                        if seen_row.get(h).copied() == Some(r) {
                            has_duplicates = true;
                            break;
                        }
                        h = (h + 1) & mask;
                    }
                }
            }

            let prefetch_dist = 16_usize;
            if has_duplicates {
                for (pos, &r) in resolved_rows.iter().enumerate() {
                    if let Some(&ahead_r) = resolved_rows.get(pos + prefetch_dist) {
                        Self::prefetch_adagrad_single_row(a_f32, ahead_r.saturating_mul(cols));
                    }
                    let a_off = r * cols;
                    let g_off = pos * cols;
                    let a_row = a_f32.get_mut(a_off..a_off + cols).unwrap_or(&mut []);
                    let g_row = gr_f32.get(g_off..g_off + cols).unwrap_or(&[]);
                    for (a_slot, &gv) in a_row.iter_mut().zip(g_row.iter()) {
                        *a_slot = gv.mul_add(gv, *a_slot);
                    }
                }
                for (pos, &r) in resolved_rows.iter().enumerate() {
                    if let Some(&ahead_r) = resolved_rows.get(pos + prefetch_dist) {
                        Self::prefetch_adagrad_row_pair(t_f32, a_f32, ahead_r.saturating_mul(cols));
                    }
                    let off = r * cols;
                    let g_off = pos * cols;
                    let t_row = t_f32.get_mut(off..off + cols).unwrap_or(&mut []);
                    let a_row = a_f32.get_mut(off..off + cols).unwrap_or(&mut []);
                    let g_row = gr_f32.get(g_off..g_off + cols).unwrap_or(&[]);
                    apply_adagrad_param_only_row_f32_with_isa(
                        t_row, a_row, g_row, lr_scale, eps, host_isa,
                    );
                }
            } else {
                crate::hal::emulator::tiled_gemm::ensure_calling_thread_apple_pcore_qos();
                #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                if nnz >= 8_192 && (row_bytes % 64) == 0 && host_isa != SimdIsaLevel::ScalarPortable
                {
                    let shards = 4_usize;
                    let rps = nnz.div_ceil(shards);
                    let mut ctx = ApplePcoreAdagradShardCtx {
                        t_ptr: t_f32.as_mut_ptr(),
                        t_len: t_f32.len(),
                        a_ptr: a_f32.as_mut_ptr(),
                        a_len: a_f32.len(),
                        gr_ptr: gr_f32.as_ptr(),
                        gr_len: gr_f32.len(),
                        rows_ptr: resolved_rows.as_ptr(),
                        nnz,
                        cols,
                        rows_per_shard: rps,
                        lr_scale,
                        eps,
                        isa: host_isa,
                    };
                    // SAFETY: `0x21` (`QOS_CLASS_USER_INTERACTIVE`) resolves the static Darwin P-core
                    // GCD root queue (non-null for flags=0) and `dispatch_apply_f` joins synchronously.
                    unsafe {
                        let q = dispatch_get_global_queue(0x21, 0);
                        dispatch_apply_f(
                            shards,
                            q,
                            (&raw mut ctx).cast::<core::ffi::c_void>(),
                            apple_pcore_adagrad_shard_worker,
                        );
                    }
                    return Ok(());
                }
                for (pos, &r) in resolved_rows.iter().enumerate() {
                    if let Some(&ahead_r) = resolved_rows.get(pos + prefetch_dist) {
                        let ahead_off = ahead_r.saturating_mul(cols);
                        Self::prefetch_adagrad_row_pair(t_f32, a_f32, ahead_off);
                    }
                    let off = r * cols;
                    let g_off = pos * cols;
                    let t_row = t_f32.get_mut(off..off + cols).unwrap_or(&mut []);
                    let a_row = a_f32.get_mut(off..off + cols).unwrap_or(&mut []);
                    let g_row = gr_f32.get(g_off..g_off + cols).unwrap_or(&[]);
                    apply_adagrad_fused_row_f32_with_isa(
                        t_row, a_row, g_row, lr_scale, eps, host_isa,
                    );
                }
            }
            Ok(())
        })?;
        drop(hbm_guard);
        Ok(Some((vec![Vec::new(), Vec::new()], vec![true, true])))
    }
}

/// Unit tests for zero-staging donated two-table `F32` `SparseCore` Adagrad execution.
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::hal::HBM_SLAB_MIN_BYTES;

    /// Compiles a 4-input 2-output donated `SparseCore` Adagrad MLIR module into [`CompiledProgram`].
    ///
    /// # Arguments
    ///
    /// * `rows` - Embedding table row count.
    /// * `cols` - Embedding feature width.
    /// * `nnz` - Number of sparse indices per step.
    /// * `wrap_neg` - Whether to emit `stablehlo.compare LT` + `stablehlo.select` negative-index wrapping.
    /// * `hash` - `sealed_resident_hash64` (`0` exercises uncached classification).
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if compiling the test MLIR module fails.
    fn build_test_adagrad_program(
        rows: usize,
        cols: usize,
        nnz: usize,
        wrap_neg: bool,
        hash: u64,
    ) -> LibTpuResult<CompiledProgram> {
        let t_ty = format!("tensor<{rows}x{cols}xf32>");
        let ix_ty = format!("tensor<{nnz}xi32>");
        let scatter_ix_ty = format!("tensor<{nnz}x1xi32>");
        let gr_ty = format!("tensor<{nnz}x{cols}xf32>");
        let wrap_block = if wrap_neg {
            format!(
                "    %z = stablehlo.constant dense<0> : {ix_ty}\n\
                 %rc = stablehlo.constant dense<{rows}> : {ix_ty}\n\
                 %neg = stablehlo.compare LT, %ix_raw, %z : ({ix_ty}, {ix_ty}) -> tensor<{nnz}xi1>\n\
                 %shf = stablehlo.add %ix_raw, %rc : {ix_ty}\n\
                 %ix = stablehlo.select %neg, %shf, %ix_raw : (tensor<{nnz}xi1>, {ix_ty}, {ix_ty}) -> {ix_ty}\n"
            )
        } else {
            format!("    %ix = stablehlo.reshape %ix_raw : ({ix_ty}) -> {ix_ty}\n")
        };
        let mlir = format!(
            "module @donated_adagrad {{\n\
               func.func @main(%t: {t_ty}, %a: {t_ty}, %ix_raw: {ix_ty}, %gr: {gr_ty}) -> ({t_ty}, {t_ty}) {{\n\
             {wrap_block}\
                 %ix2 = stablehlo.broadcast_in_dim %ix, dims = [0] : ({ix_ty}) -> {scatter_ix_ty}\n\
                 %gsq = stablehlo.multiply %gr, %gr : {gr_ty}\n\
                 %a_next = \"stablehlo.scatter\"(%a, %ix2, %gsq) <{{\n\
                   scatter_dimension_numbers = #stablehlo.scatter<\n\
                     update_window_dims = [1],\n\
                     inserted_window_dims = [0],\n\
                     scatter_dims_to_operand_dims = [0],\n\
                     index_vector_dim = 1>\n\
                 }}> ({{\n\
                   ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):\n\
                     %sum = stablehlo.add %lhs, %rhs : tensor<f32>\n\
                     stablehlo.return %sum : tensor<f32>\n\
                 }}) : ({t_ty}, {scatter_ix_ty}, {gr_ty}) -> {t_ty}\n\
                 %ag = \"stablehlo.gather\"(%a_next, %ix2) <{{\n\
                   dimension_numbers = #stablehlo.gather<\n\
                     offset_dims = [1],\n\
                     collapsed_slice_dims = [0],\n\
                     start_index_map = [0],\n\
                     index_vector_dim = 1>,\n\
                   slice_sizes = array<i64: 1, {cols}>\n\
                 }}> : ({t_ty}, {scatter_ix_ty}) -> {gr_ty}\n\
                 %sq = stablehlo.sqrt %ag : {gr_ty}\n\
                 %eps_s = stablehlo.constant dense<1.0e-6> : tensor<f32>\n\
                 %eps = stablehlo.broadcast_in_dim %eps_s, dims = [] : (tensor<f32>) -> {gr_ty}\n\
                 %den = stablehlo.add %sq, %eps : {gr_ty}\n\
                 %lr_s = stablehlo.constant dense<-0.05> : tensor<f32>\n\
                 %lr = stablehlo.broadcast_in_dim %lr_s, dims = [] : (tensor<f32>) -> {gr_ty}\n\
                 %num = stablehlo.multiply %lr, %gr : {gr_ty}\n\
                 %upd = stablehlo.divide %num, %den : {gr_ty}\n\
                 %t_next = \"stablehlo.scatter\"(%t, %ix2, %upd) <{{\n\
                   scatter_dimension_numbers = #stablehlo.scatter<\n\
                     update_window_dims = [1],\n\
                     inserted_window_dims = [0],\n\
                     scatter_dims_to_operand_dims = [0],\n\
                     index_vector_dim = 1>\n\
                 }}> ({{\n\
                   ^bb0(%lhs2: tensor<f32>, %rhs2: tensor<f32>):\n\
                     %sum2 = stablehlo.add %lhs2, %rhs2 : tensor<f32>\n\
                     stablehlo.return %sum2 : tensor<f32>\n\
                 }}) : ({t_ty}, {scatter_ix_ty}, {gr_ty}) -> {t_ty}\n\
                 return %t_next, %a_next : {t_ty}, {t_ty}\n\
               }}\n\
             }}\n"
        );
        let mut prog = CompiledProgram::compile("mlir", mlir.as_bytes(), &[])?;
        prog.sealed_resident_hash64 = hash;
        Ok(prog)
    }

    /// Verifies bitwise/numerical parity between `ScalarPortable` and SIMD Adagrad row kernels.
    #[test]
    fn test_scalar_portable_twin_matches_simd_row_kernels() {
        for cols in [5_usize, 16, 19, 32] {
            let mut tbl_ref: Vec<f32> = (0..cols)
                .map(|i| f32::from(u16::try_from(i).unwrap_or(0)) * 0.01)
                .collect();
            let mut acc_ref: Vec<f32> = vec![0.1_f32; cols];
            let g_row: Vec<f32> = (0..cols)
                .map(|i| (f32::from(u16::try_from(i).unwrap_or(0)) - 7.0) * 0.005)
                .collect();
            let mut tbl_simd = tbl_ref.clone();
            let mut acc_simd = acc_ref.clone();

            apply_adagrad_fused_row_f32_with_isa(
                &mut tbl_ref,
                &mut acc_ref,
                &g_row,
                -0.05,
                1.0e-6,
                SimdIsaLevel::ScalarPortable,
            );
            apply_adagrad_fused_row_f32_with_isa(
                &mut tbl_simd,
                &mut acc_simd,
                &g_row,
                -0.05,
                1.0e-6,
                SimdIsaLevel::detect_host(),
            );
            for (r, s) in acc_ref.iter().zip(acc_simd.iter()) {
                assert!((r - s).abs() <= 1.0e-6);
            }
            for (r, s) in tbl_ref.iter().zip(tbl_simd.iter()) {
                assert!((r - s).abs() <= 1.0e-6);
            }

            let mut param_only_ref = tbl_ref.clone();
            let mut param_only_simd = tbl_ref;
            apply_adagrad_param_only_row_f32_with_isa(
                &mut param_only_ref,
                &acc_ref,
                &g_row,
                -0.05,
                1.0e-6,
                SimdIsaLevel::ScalarPortable,
            );
            apply_adagrad_param_only_row_f32_with_isa(
                &mut param_only_simd,
                &acc_ref,
                &g_row,
                -0.05,
                1.0e-6,
                SimdIsaLevel::detect_host(),
            );
            for (r, s) in param_only_ref.iter().zip(param_only_simd.iter()) {
                assert!((r - s).abs() <= 1.0e-6);
            }
        }
    }

    /// Verifies monotonic, unsorted, negative-wrapped, duplicate, and OOB donated Adagrad batches.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if baseline MLIR compilation fails.
    #[test]
    fn test_donated_dual_table_adagrad_monotonic_unsorted_duplicate_and_oob() -> LibTpuResult<()> {
        let rows = 32_768_usize;
        let cols = 16_usize;
        let tbl_bytes = rows * cols * 4;
        let t_addr = 0x1000_0000_u64;
        let a_addr = 0x2000_0000_u64;
        let ix_addr = 0x3000_0000_u64;
        let gr_addr = 0x4000_0000_u64;

        let hbm = Arc::new(Mutex::new(SparseHbmStore::new()));
        let init_table = vec![1.0_f32; rows * cols];
        let init_accum = vec![0.25_f32; rows * cols];

        // 1. Large monotonic unique batch (`nnz = 8192`, exercises P-core parallel fast-path)
        let nnz_par = 8_192_usize;
        let ix_par: Vec<i32> = (0..nnz_par)
            .map(|i| i32::try_from(i * 4).unwrap_or(0))
            .collect();
        let gr_par = vec![0.5_f32; nnz_par * cols];
        {
            let mut g = hbm.lock();
            g.write_owned_bytes(t_addr, bytemuck::cast_slice(&init_table).to_vec());
            g.write_owned_bytes(a_addr, bytemuck::cast_slice(&init_accum).to_vec());
            g.write_owned_bytes(ix_addr, bytemuck::cast_slice(&ix_par).to_vec());
            g.write_owned_bytes(gr_addr, bytemuck::cast_slice(&gr_par).to_vec());
        }
        let prog_par = build_test_adagrad_program(rows, cols, nnz_par, false, 0xABCD_0001)?;
        assert!(classify_dual_table_adagrad_program(&prog_par).is_some());
        let inputs_par = [
            (t_addr, tbl_bytes),
            (a_addr, tbl_bytes),
            (ix_addr, nnz_par * 4),
            (gr_addr, nnz_par * cols * 4),
        ];
        let outputs_par = [(t_addr, tbl_bytes), (a_addr, tbl_bytes)];
        let res1 = ArchitecturalBitStreamEngine::try_execute_donated_dual_table_adagrad_in_place(
            &hbm,
            &prog_par,
            &inputs_par,
            &outputs_par,
        );
        assert!(matches!(res1, Ok(Some((_, ref mask))) if mask == &[true, true]));
        let res2 = ArchitecturalBitStreamEngine::try_execute_donated_dual_table_adagrad_in_place(
            &hbm,
            &prog_par,
            &inputs_par,
            &outputs_par,
        );
        assert!(res2.is_ok());

        let out_table_bytes = hbm.lock().read_bytes(t_addr, cols * 4);
        let out_accum_bytes = hbm.lock().read_bytes(a_addr, cols * 4);
        let t0 = f32::from_le_bytes([
            out_table_bytes[0],
            out_table_bytes[1],
            out_table_bytes[2],
            out_table_bytes[3],
        ]);
        let a0 = f32::from_le_bytes([
            out_accum_bytes[0],
            out_accum_bytes[1],
            out_accum_bytes[2],
            out_accum_bytes[3],
        ]);
        assert!((a0 - 0.75_f32).abs() <= 1.0e-5);
        assert!(t0 < 1.0_f32);

        // 2. Unsorted unique + negative-wrapped indices (`wrap_neg = true`, `hash = 0`)
        let ix_unsorted: Vec<i32> = vec![12, 3, -1, 7];
        let gr_small = vec![0.2_f32; 4 * cols];
        {
            let mut g = hbm.lock();
            g.write_owned_bytes(ix_addr, bytemuck::cast_slice(&ix_unsorted).to_vec());
            g.write_owned_bytes(gr_addr, bytemuck::cast_slice(&gr_small).to_vec());
        }
        let prog_wrap = build_test_adagrad_program(rows, cols, 4, true, 0)?;
        let inputs_small = [
            (t_addr, tbl_bytes),
            (a_addr, tbl_bytes),
            (ix_addr, 16),
            (gr_addr, 4 * cols * 4),
        ];
        let res_wrap =
            ArchitecturalBitStreamEngine::try_execute_donated_dual_table_adagrad_in_place(
                &hbm,
                &prog_wrap,
                &inputs_small,
                &outputs_par,
            );
        assert!(matches!(res_wrap, Ok(Some(_))));

        // 3. Duplicate indices (`[5, 9, 5, 9]`) exercising Pass-1 + Pass-2 duplicate path
        let ix_dup: Vec<i32> = vec![5, 9, 5, 9];
        {
            let mut g = hbm.lock();
            g.write_owned_bytes(t_addr, bytemuck::cast_slice(&init_table).to_vec());
            g.write_owned_bytes(a_addr, bytemuck::cast_slice(&init_accum).to_vec());
            g.write_owned_bytes(ix_addr, bytemuck::cast_slice(&ix_dup).to_vec());
        }
        let res_dup = ArchitecturalBitStreamEngine::try_execute_donated_dual_table_adagrad_in_place(
            &hbm,
            &prog_wrap,
            &inputs_small,
            &outputs_par,
        );
        assert!(matches!(res_dup, Ok(Some(_))));
        let row5_a = hbm.lock().read_bytes(a_addr + 5 * 64, 4);
        let a5 = f32::from_le_bytes([row5_a[0], row5_a[1], row5_a[2], row5_a[3]]);
        assert!((a5 - (0.25 + 0.04 + 0.04)).abs() <= 1.0e-6);

        // 4. Out-of-bounds index returns `LibTpuError::EmbeddingScatterBoundsError`
        let ix_oob: Vec<i32> = vec![0, 1, 99_999, 2];
        hbm.lock()
            .write_owned_bytes(ix_addr, bytemuck::cast_slice(&ix_oob).to_vec());
        let res_oob = ArchitecturalBitStreamEngine::try_execute_donated_dual_table_adagrad_in_place(
            &hbm,
            &prog_wrap,
            &inputs_small,
            &outputs_par,
        );
        assert!(matches!(
            res_oob,
            Err(LibTpuError::EmbeddingScatterBoundsError(_))
        ));

        // 5. Non-donated outputs return `Ok(None)` cleanly
        let non_donated_out = [(0x5000_0000_u64, tbl_bytes), (a_addr, tbl_bytes)];
        let res_none =
            ArchitecturalBitStreamEngine::try_execute_donated_dual_table_adagrad_in_place(
                &hbm,
                &prog_wrap,
                &inputs_small,
                &non_donated_out,
            );
        assert!(matches!(res_none, Ok(None)));
        Ok(())
    }

    /// Exercises `prefetch_adagrad_single_row` and Darwin P-core shard worker defensive bounds.
    #[test]
    fn test_prefetch_and_pcore_shard_worker_defensive_bounds() {
        let sample = [1.0_f32, 2.0_f32];
        ArchitecturalBitStreamEngine::prefetch_adagrad_single_row(&sample, 0);
        ArchitecturalBitStreamEngine::prefetch_adagrad_single_row(&sample, 8);
        ArchitecturalBitStreamEngine::prefetch_adagrad_row_pair(&sample, &sample, 0);

        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let cols = 4_usize;
            let mut t_buf = vec![1.0_f32; 3 * cols];
            let mut a_buf = vec![0.5_f32; 2 * cols];
            let g_buf = vec![0.25_f32; 2 * cols];
            let rows_idx: [usize; 15] = [0, 2, 0, 5, 0, 0, 0, 0, 0, 0, 0, 0, 5, 2, 0];
            let mut ctx = ApplePcoreAdagradShardCtx {
                t_ptr: t_buf.as_mut_ptr(),
                t_len: t_buf.len(),
                a_ptr: a_buf.as_mut_ptr(),
                a_len: a_buf.len(),
                gr_ptr: g_buf.as_ptr(),
                gr_len: g_buf.len(),
                rows_ptr: rows_idx.as_ptr(),
                nnz: rows_idx.len(),
                cols,
                rows_per_shard: rows_idx.len(),
                lr_scale: -0.05_f32,
                eps: 1.0e-6_f32,
                isa: SimdIsaLevel::detect_host(),
            };
            apple_pcore_adagrad_shard_worker((&raw mut ctx).cast::<core::ffi::c_void>(), 0);
            apple_pcore_adagrad_shard_worker((&raw mut ctx).cast::<core::ffi::c_void>(), 1);
            assert!((a_buf.first().copied().unwrap_or(0.0) - 0.5625_f32).abs() <= 1.0e-6);
        }
    }

    /// Builds a `[dims]` test [`crate::types::Shape`] with default TPU tiled layout.
    ///
    /// # Arguments
    ///
    /// * `et` - Tensor [`ElementType`].
    /// * `dims` - Dimension extents.
    fn make_test_shape(et: ElementType, dims: Vec<i64>) -> crate::types::Shape {
        let rank = dims.len();
        crate::types::Shape {
            element_type: et,
            dims,
            dynamic_dims: vec![false; rank],
            layout: crate::types::MemoryLayout::default_tpu_tiled(rank),
        }
    }

    /// Exercises parameter/output arity, dtype, rank, and zero-dimension rejections in `classify_dual_table_adagrad_program`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if baseline MLIR compilation fails.
    #[test]
    fn test_classify_dual_table_adagrad_shape_rejections() -> LibTpuResult<()> {
        let base = build_test_adagrad_program(4_096, 16, 4, false, 0)?;
        let mut p_arity = base.clone();
        p_arity.parameter_shapes.pop();
        assert!(classify_dual_table_adagrad_program(&p_arity).is_none());
        let mut p_outs = base.clone();
        p_outs.output_slots = vec![1];
        assert!(classify_dual_table_adagrad_program(&p_outs).is_none());

        let f32_2d = make_test_shape(ElementType::F32, vec![16, 4]);
        let s32_1d = make_test_shape(ElementType::S32, vec![2]);
        let gr_2d = make_test_shape(ElementType::F32, vec![2, 4]);
        for params in [
            vec![
                make_test_shape(ElementType::S32, vec![16, 4]),
                f32_2d.clone(),
                s32_1d.clone(),
                gr_2d.clone(),
            ],
            vec![
                f32_2d.clone(),
                make_test_shape(ElementType::S32, vec![16, 4]),
                s32_1d.clone(),
                gr_2d.clone(),
            ],
            vec![
                f32_2d.clone(),
                f32_2d.clone(),
                make_test_shape(ElementType::F32, vec![2]),
                gr_2d.clone(),
            ],
            vec![
                f32_2d.clone(),
                f32_2d.clone(),
                s32_1d.clone(),
                make_test_shape(ElementType::S32, vec![2, 4]),
            ],
            vec![
                f32_2d.clone(),
                make_test_shape(ElementType::F32, vec![8, 4]),
                s32_1d.clone(),
                gr_2d.clone(),
            ],
            vec![
                make_test_shape(ElementType::F32, vec![16]),
                make_test_shape(ElementType::F32, vec![16]),
                s32_1d.clone(),
                gr_2d.clone(),
            ],
            vec![
                f32_2d.clone(),
                f32_2d.clone(),
                make_test_shape(ElementType::S32, vec![2, 1]),
                gr_2d.clone(),
            ],
            vec![
                f32_2d.clone(),
                f32_2d.clone(),
                s32_1d.clone(),
                make_test_shape(ElementType::F32, vec![8]),
            ],
            vec![
                f32_2d.clone(),
                f32_2d.clone(),
                s32_1d.clone(),
                make_test_shape(ElementType::F32, vec![4, 4]),
            ],
            vec![
                f32_2d.clone(),
                f32_2d.clone(),
                s32_1d.clone(),
                make_test_shape(ElementType::F32, vec![2, 8]),
            ],
            vec![
                make_test_shape(ElementType::F32, vec![0, 4]),
                make_test_shape(ElementType::F32, vec![0, 4]),
                s32_1d.clone(),
                gr_2d,
            ],
            vec![
                make_test_shape(ElementType::F32, vec![16, 0]),
                make_test_shape(ElementType::F32, vec![16, 0]),
                s32_1d,
                make_test_shape(ElementType::F32, vec![2, 0]),
            ],
            vec![
                f32_2d.clone(),
                f32_2d,
                make_test_shape(ElementType::S32, vec![0]),
                make_test_shape(ElementType::F32, vec![0, 4]),
            ],
        ] {
            let mut p = base.clone();
            p.parameter_shapes = params;
            assert!(classify_dual_table_adagrad_program(&p).is_none());
        }
        Ok(())
    }

    /// Exercises invalid `SparseCoreEmbeddingUpdateFused` bundle rejections in `classify_dual_table_adagrad_program`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if baseline MLIR compilation fails.
    #[test]
    fn test_classify_dual_table_adagrad_bundle_rejections() -> LibTpuResult<()> {
        use crate::compiler::opcode::SparseCoreEmbeddingUpdateAttr;
        use crate::compiler::{InstructionAttrs, TpuInstructionBundle, TpuOpCode};

        let base = build_test_adagrad_program(4_096, 16, 4, false, 0)?;
        let valid_sc = SparseCoreEmbeddingUpdateAttr {
            table_rows: 4_096,
            feature_width: 16,
            scatter_overwrite: false,
            has_probe_gather: false,
            probe_col_start: 0,
            probe_col_limit: 16,
            probe_col_stride: 1,
        };
        let mk_sc = |op0: usize,
                     out: usize,
                     sc: SparseCoreEmbeddingUpdateAttr,
                     red: CollectiveReductionOp| {
            TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::SparseCoreEmbeddingUpdateFused,
                operand_slots: vec![op0, 2, 3],
                output_slot: out,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    reduce_op_kind: red,
                    sparsecore_embedding_update: Some(Box::new(sc)),
                    ..InstructionAttrs::default()
                },
            }
        };
        for bad_bundle in [
            mk_sc(
                1,
                5,
                SparseCoreEmbeddingUpdateAttr {
                    has_probe_gather: true,
                    ..valid_sc.clone()
                },
                CollectiveReductionOp::Sum,
            ),
            mk_sc(
                1,
                5,
                SparseCoreEmbeddingUpdateAttr {
                    scatter_overwrite: true,
                    ..valid_sc.clone()
                },
                CollectiveReductionOp::Sum,
            ),
            mk_sc(1, 5, valid_sc.clone(), CollectiveReductionOp::Max),
            mk_sc(
                1,
                5,
                SparseCoreEmbeddingUpdateAttr {
                    table_rows: 8_192,
                    ..valid_sc.clone()
                },
                CollectiveReductionOp::Sum,
            ),
            mk_sc(
                1,
                5,
                SparseCoreEmbeddingUpdateAttr {
                    feature_width: 8,
                    ..valid_sc
                },
                CollectiveReductionOp::Sum,
            ),
            mk_sc(
                2,
                5,
                SparseCoreEmbeddingUpdateAttr {
                    table_rows: 4_096,
                    feature_width: 16,
                    scatter_overwrite: false,
                    has_probe_gather: false,
                    probe_col_start: 0,
                    probe_col_limit: 16,
                    probe_col_stride: 1,
                },
                CollectiveReductionOp::Sum,
            ),
        ] {
            let mut p = base.clone();
            p.instruction_bundles = vec![bad_bundle];
            assert!(classify_dual_table_adagrad_program(&p).is_none());
        }
        Ok(())
    }

    /// Exercises constant-slab and completeness branches in `classify_dual_table_adagrad_program`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if baseline MLIR compilation fails.
    #[test]
    fn test_classify_dual_table_adagrad_const_and_completeness_branches() -> LibTpuResult<()> {
        use crate::compiler::opcode::SparseCoreEmbeddingUpdateAttr;
        use crate::compiler::{
            AlignedTensorSlab, InstructionAttrs, TpuInstructionBundle, TpuOpCode,
        };

        let base = build_test_adagrad_program(4_096, 16, 4, false, 0)?;
        let valid_sc = SparseCoreEmbeddingUpdateAttr {
            table_rows: 4_096,
            feature_width: 16,
            scatter_overwrite: false,
            has_probe_gather: false,
            probe_col_start: 0,
            probe_col_limit: 16,
            probe_col_stride: 1,
        };
        let mk_sc =
            |op0: usize, out: usize, sc: SparseCoreEmbeddingUpdateAttr| TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::SparseCoreEmbeddingUpdateFused,
                operand_slots: vec![op0, 2, 3],
                output_slot: out,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    reduce_op_kind: CollectiveReductionOp::Sum,
                    sparsecore_embedding_update: Some(Box::new(sc)),
                    ..InstructionAttrs::default()
                },
            };
        let f32_scalar = Some(make_test_shape(ElementType::F32, vec![1]));
        let mk_simple = |opcode: TpuOpCode, ops: Vec<usize>, out: usize| TpuInstructionBundle {
            pc_offset: 0,
            opcode,
            operand_slots: ops,
            output_slot: out,
            sync_flag_id: 0,
            attrs: InstructionAttrs::default(),
        };
        let mk_const =
            |out: usize, bytes: Vec<u8>, slab: Option<AlignedTensorSlab>| TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::Constant,
                operand_slots: Vec::new(),
                output_slot: out,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    output_shape: f32_scalar.clone(),
                    constant_bytes: bytes,
                    constant_slab: slab,
                    ..InstructionAttrs::default()
                },
            };
        let mut p_synth = base;
        p_synth.output_slots = vec![11, 10];
        p_synth.instruction_bundles = vec![
            mk_simple(TpuOpCode::Gather, vec![1, 2], 4),
            mk_sc(1, 10, valid_sc.clone()),
            mk_simple(TpuOpCode::Gather, vec![0, 2], 5),
            mk_simple(TpuOpCode::Gather, vec![10, 2], 6),
            mk_simple(TpuOpCode::Sqrt, vec![6], 7),
            mk_simple(TpuOpCode::DivF32, vec![3, 7], 8),
            mk_simple(TpuOpCode::FusedElementwise, vec![8], 9),
            mk_const(12, f32::INFINITY.to_le_bytes().to_vec(), None),
            mk_const(
                13,
                Vec::new(),
                Some(AlignedTensorSlab::from_slice(&[1_u8, 2])),
            ),
            mk_const(
                14,
                Vec::new(),
                Some(AlignedTensorSlab::from_slice(&(-0.05_f32).to_le_bytes())),
            ),
            mk_const(15, (-0.05_f32).to_le_bytes().to_vec(), None),
            mk_const(16, 1.0e-6_f32.to_le_bytes().to_vec(), None),
            mk_sc(0, 11, valid_sc),
        ];
        assert_eq!(
            classify_dual_table_adagrad_program(&p_synth),
            Some((4_096, 16, 4, -0.05_f32, 1.0e-6_f32, false))
        );

        for drop_slot in [11_usize, 6, 7, 8] {
            let mut p_drop = p_synth.clone();
            p_drop
                .instruction_bundles
                .retain(|b| b.output_slot != drop_slot);
            assert!(classify_dual_table_adagrad_program(&p_drop).is_none());
        }
        let mut p_bad_out0 = p_synth.clone();
        p_bad_out0.output_slots = vec![99, 10];
        assert!(classify_dual_table_adagrad_program(&p_bad_out0).is_none());
        let mut p_bad_out1 = p_synth.clone();
        p_bad_out1.output_slots = vec![11, 99];
        assert!(classify_dual_table_adagrad_program(&p_bad_out1).is_none());
        let mut p_three_c = p_synth.clone();
        p_three_c
            .instruction_bundles
            .push(mk_const(20, 0.25_f32.to_le_bytes().to_vec(), None));
        assert!(classify_dual_table_adagrad_program(&p_three_c).is_none());
        let mut p_big_eps = p_synth;
        for b in &mut p_big_eps.instruction_bundles {
            if b.output_slot == 16 {
                b.attrs.constant_bytes = 0.5_f32.to_le_bytes().to_vec();
            }
        }
        assert!(classify_dual_table_adagrad_program(&p_big_eps).is_none());
        Ok(())
    }

    /// Exercises HBM donation/size/alignment guards on `try_execute_donated_dual_table_adagrad_in_place`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if MLIR compilation fails.
    #[test]
    fn test_donated_adagrad_hbm_donation_and_alignment_guards() -> LibTpuResult<()> {
        let rows = 4_096_usize;
        let cols = 16_usize;
        let tbl_bytes = rows * cols * 4;
        let t_addr = 0x1000_0000_u64;
        let a_addr = 0x2000_0000_u64;
        let ix_addr = 0x3000_0000_u64;
        let gr_addr = 0x4000_0000_u64;

        let prog4 = build_test_adagrad_program(rows, cols, 4, false, 0xABCD_0002)?;
        let empty_hbm = Arc::new(Mutex::new(SparseHbmStore::new()));
        let valid_in = [
            (t_addr, tbl_bytes),
            (a_addr, tbl_bytes),
            (ix_addr, 16),
            (gr_addr, 256),
        ];
        let valid_out = [(t_addr, tbl_bytes), (a_addr, tbl_bytes)];

        assert!(
            ArchitecturalBitStreamEngine::try_execute_donated_dual_table_adagrad_in_place(
                &empty_hbm,
                &prog4,
                valid_in.get(..3).unwrap_or(&[]),
                &valid_out,
            )?
            .is_none()
        );
        assert!(
            ArchitecturalBitStreamEngine::try_execute_donated_dual_table_adagrad_in_place(
                &empty_hbm,
                &prog4,
                &valid_in,
                valid_out.get(..1).unwrap_or(&[]),
            )?
            .is_none()
        );
        for (ins, outs) in [
            (valid_in, [(t_addr, tbl_bytes), (0x5000_0000, tbl_bytes)]),
            (
                [
                    (0, tbl_bytes),
                    (a_addr, tbl_bytes),
                    (ix_addr, 16),
                    (gr_addr, 256),
                ],
                [(0, tbl_bytes), (a_addr, tbl_bytes)],
            ),
            (
                [
                    (t_addr, tbl_bytes),
                    (0, tbl_bytes),
                    (ix_addr, 16),
                    (gr_addr, 256),
                ],
                [(t_addr, tbl_bytes), (0, tbl_bytes)],
            ),
            (
                [
                    (t_addr, tbl_bytes),
                    (t_addr, tbl_bytes),
                    (ix_addr, 16),
                    (gr_addr, 256),
                ],
                [(t_addr, tbl_bytes), (t_addr, tbl_bytes)],
            ),
            (
                [
                    (t_addr, tbl_bytes - 4),
                    (a_addr, tbl_bytes),
                    (ix_addr, 16),
                    (gr_addr, 256),
                ],
                [(t_addr, tbl_bytes - 4), (a_addr, tbl_bytes)],
            ),
            (
                [
                    (t_addr, tbl_bytes),
                    (a_addr, tbl_bytes - 4),
                    (ix_addr, 16),
                    (gr_addr, 256),
                ],
                [(t_addr, tbl_bytes), (a_addr, tbl_bytes - 4)],
            ),
            (
                [
                    (t_addr, tbl_bytes),
                    (a_addr, tbl_bytes),
                    (ix_addr, 12),
                    (gr_addr, 256),
                ],
                valid_out,
            ),
            (
                [
                    (t_addr, tbl_bytes),
                    (a_addr, tbl_bytes),
                    (ix_addr, 16),
                    (gr_addr, 128),
                ],
                valid_out,
            ),
            (valid_in, valid_out),
        ] {
            assert!(
                ArchitecturalBitStreamEngine::try_execute_donated_dual_table_adagrad_in_place(
                    &empty_hbm, &prog4, &ins, &outs,
                )?
                .is_none()
            );
        }

        let non_adagrad = CompiledProgram::compile(
            "mlir",
            b"module { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { return %x : tensor<4xf32> } }",
            &[],
        )?;
        assert!(
            ArchitecturalBitStreamEngine::try_execute_donated_dual_table_adagrad_in_place(
                &empty_hbm,
                &non_adagrad,
                &valid_in,
                &valid_out,
            )?
            .is_none()
        );

        let hbm = Arc::new(Mutex::new(SparseHbmStore::new()));
        {
            let mut g = hbm.lock();
            g.write_owned_bytes(t_addr, vec![0_u8; tbl_bytes + 4_096]);
            g.write_owned_bytes(a_addr, vec![0_u8; tbl_bytes + 4_096]);
            g.write_owned_bytes(ix_addr, vec![0_u8; HBM_SLAB_MIN_BYTES]);
            g.write_owned_bytes(gr_addr, vec![0_u8; HBM_SLAB_MIN_BYTES + 4_096]);
        }
        for (mt, ma, mg) in [
            (t_addr + 1, a_addr, gr_addr),
            (t_addr, a_addr + 1, gr_addr),
            (t_addr, a_addr, gr_addr + 1),
        ] {
            let mis_in = [(mt, tbl_bytes), (ma, tbl_bytes), (ix_addr, 16), (mg, 256)];
            let mis_out = [(mt, tbl_bytes), (ma, tbl_bytes)];
            assert!(
                ArchitecturalBitStreamEngine::try_execute_donated_dual_table_adagrad_in_place(
                    &hbm, &prog4, &mis_in, &mis_out,
                )?
                .is_none()
            );
        }
        Ok(())
    }

    /// Exercises epoch wraparound, negative OOB, linear-probing hash collisions, `>= 17` prefetch, and non-GCD fallbacks.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if MLIR compilation or valid Adagrad execution fails.
    #[test]
    fn test_donated_adagrad_epoch_wrap_collisions_prefetch_and_fallbacks() -> LibTpuResult<()> {
        let rows = 65_536_usize;
        let cols = 16_usize;
        let tbl_bytes = rows * cols * 4;
        let t_addr = 0x1000_0000_u64;
        let a_addr = 0x2000_0000_u64;
        let ix_addr = 0x3000_0000_u64;
        let gr_addr = 0x4000_0000_u64;

        let hbm = Arc::new(Mutex::new(SparseHbmStore::new()));
        {
            let mut g = hbm.lock();
            g.write_owned_bytes(t_addr, vec![0_u8; tbl_bytes]);
            g.write_owned_bytes(a_addr, vec![0_u8; tbl_bytes]);
            g.write_owned_bytes(ix_addr, vec![0_u8; 65_536]);
            g.write_owned_bytes(gr_addr, vec![0_u8; 9_000 * cols * 4]);
        }
        let prog4 = build_test_adagrad_program(rows, cols, 4, false, 0xABCD_0010)?;
        let valid_in = [
            (t_addr, tbl_bytes),
            (a_addr, tbl_bytes),
            (ix_addr, 16),
            (gr_addr, 256),
        ];
        let valid_out = [(t_addr, tbl_bytes), (a_addr, tbl_bytes)];

        hbm.lock()
            .write_bytes(ix_addr, bytemuck::cast_slice::<i32, u8>(&[-3_i32, 0, 1, 2]));
        assert!(matches!(
            ArchitecturalBitStreamEngine::try_execute_donated_dual_table_adagrad_in_place(
                &hbm, &prog4, &valid_in, &valid_out,
            ),
            Err(LibTpuError::EmbeddingScatterBoundsError(_))
        ));

        ADAGRAD_IDX_SCRATCH_TLS.with(|c| c.borrow_mut().3 = u32::MAX);
        hbm.lock().write_bytes(
            ix_addr,
            bytemuck::cast_slice::<i32, u8>(&[1_i32, 16_385, 0, 32_769]),
        );
        assert!(
            ArchitecturalBitStreamEngine::try_execute_donated_dual_table_adagrad_in_place(
                &hbm, &prog4, &valid_in, &valid_out,
            )?
            .is_some()
        );

        let prog20 = build_test_adagrad_program(rows, cols, 20, false, 0xABCD_0011)?;
        let in20 = [
            (t_addr, tbl_bytes),
            (a_addr, tbl_bytes),
            (ix_addr, 80),
            (gr_addr, 20 * cols * 4),
        ];
        hbm.lock()
            .write_bytes(ix_addr, bytemuck::cast_slice::<i32, u8>(&[2_i32; 20]));
        assert!(
            ArchitecturalBitStreamEngine::try_execute_donated_dual_table_adagrad_in_place(
                &hbm, &prog20, &in20, &valid_out,
            )?
            .is_some()
        );
        let uniq20: Vec<i32> = (0..20_i32).collect();
        hbm.lock()
            .write_bytes(ix_addr, bytemuck::cast_slice::<i32, u8>(&uniq20));
        assert!(
            ArchitecturalBitStreamEngine::try_execute_donated_dual_table_adagrad_in_place(
                &hbm, &prog20, &in20, &valid_out,
            )?
            .is_some()
        );

        let prog8193 = build_test_adagrad_program(rows, cols, 8_193, false, 0xABCD_0012)?;
        let mut non_mono: Vec<i32> = (0..8_193_i32).collect();
        non_mono.swap(0, 1);
        hbm.lock()
            .write_bytes(ix_addr, bytemuck::cast_slice::<i32, u8>(&non_mono));
        let in8193 = [
            (t_addr, tbl_bytes),
            (a_addr, tbl_bytes),
            (ix_addr, 8_193 * 4),
            (gr_addr, 8_193 * cols * 4),
        ];
        assert!(
            ArchitecturalBitStreamEngine::try_execute_donated_dual_table_adagrad_in_place(
                &hbm, &prog8193, &in8193, &valid_out,
            )?
            .is_some()
        );

        let mono8192: Vec<i32> = (0..8_192_i32).collect();
        hbm.lock()
            .write_bytes(ix_addr, bytemuck::cast_slice::<i32, u8>(&mono8192));
        let prog_c8 = build_test_adagrad_program(8_192, 8, 8_192, false, 0xABCD_0013)?;
        let c8_tbl = 8_192 * 8 * 4;
        assert!(
            ArchitecturalBitStreamEngine::try_execute_donated_dual_table_adagrad_in_place(
                &hbm,
                &prog_c8,
                &[
                    (t_addr, c8_tbl),
                    (a_addr, c8_tbl),
                    (ix_addr, 8_192 * 4),
                    (gr_addr, c8_tbl)
                ],
                &[(t_addr, c8_tbl), (a_addr, c8_tbl)],
            )?
            .is_some()
        );

        let prog8192 = build_test_adagrad_program(rows, cols, 8_192, false, 0xABCD_0014)?;
        let in8192 = [
            (t_addr, tbl_bytes),
            (a_addr, tbl_bytes),
            (ix_addr, 8_192 * 4),
            (gr_addr, 8_192 * cols * 4),
        ];
        assert!(
            ArchitecturalBitStreamEngine::try_execute_donated_dual_table_adagrad_in_place_with_isa(
                &hbm,
                &prog8192,
                &in8192,
                &valid_out,
                SimdIsaLevel::ScalarPortable,
            )?
            .is_some()
        );
        Ok(())
    }
}
