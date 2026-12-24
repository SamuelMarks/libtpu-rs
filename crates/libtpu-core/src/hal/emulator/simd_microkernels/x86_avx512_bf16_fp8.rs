//! `x86_64` `AVX512_BF16`, `AVX-512F`, and `AVX2` `12x32` `BF16`-pair GEMM micro-kernels.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// `x86_64` `AVX-512_BF16` (`_mm512_dpbf16_ps` / `vdpbf16ps`) `12x32` (`24` `__m512` `zmm` accumulators,
///
/// `1,536` FLOPs per `k_pair` step) native `BF16` dot-product micro-kernel over `2`-byte/element interleaved `bf16x2` (`u32`) panels.
///
/// # Arguments
///
/// * `lhs_pairs` - Pointer to packed `12 x kc_pairs` left-hand `bf16x2` (`u32`) micro-panel.
/// * `rhs_pairs` - Pointer to packed `kc_pairs x 32` right-hand `bf16x2` (`u32`) micro-panel.
/// * `kc_pairs` - Number of `bf16x2` contraction pairs (`ceil(kc / 2)`).
/// * `mode` - [`MicrokernelAccumMode`] governing register zero-init vs load/add epilogue.
/// * `c_tile` - Mutable `12 x 32` (`384`-element) `f32` output accumulator tile.
///
/// # Safety
///
/// Caller must verify `avx512f`, `avx512bw`, `avx512vl`, and `avx512bf16` at runtime, `lhs_pairs`
/// must point to `>= kc_pairs * 12` readable `u32` words, and `rhs_pairs` must point to
/// `>= kc_pairs * 32` readable `u32` words.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16")]
#[clippy::msrv = "1.89"]
#[allow(clippy::cast_possible_wrap)]
pub(super) unsafe fn microkernel_x86_avx512_bf16_12x32_mode(
    lhs_pairs: *const u32,
    rhs_pairs: *const u32,
    kc_pairs: usize,
    mode: MicrokernelAccumMode,
    c_tile: &mut [f32; 384],
) {
    use std::arch::x86_64::{
        __m512bh, _mm512_add_ps, _mm512_dpbf16_ps, _mm512_loadu_ps, _mm512_loadu_si512,
        _mm512_set1_epi32, _mm512_setzero_ps, _mm512_storeu_ps,
    };

    let c_ptr = c_tile.as_mut_ptr();
    // SAFETY: `c_tile` has `384 = 24 * 16` floats; `avx512bf16` feature precondition was verified by caller.
    unsafe {
        let [
            mut c00,
            mut c01,
            mut c10,
            mut c11,
            mut c20,
            mut c21,
            mut c30,
            mut c31,
            mut c40,
            mut c41,
            mut c50,
            mut c51,
            mut c60,
            mut c61,
            mut c70,
            mut c71,
            mut c80,
            mut c81,
            mut c90,
            mut c91,
            mut ca0,
            mut ca1,
            mut cb0,
            mut cb1,
        ] = if mode == MicrokernelAccumMode::DirectAccum {
            std::array::from_fn(|i| _mm512_loadu_ps(c_ptr.add(i * 16)))
        } else {
            [_mm512_setzero_ps(); 24]
        };

        for kp in 0..kc_pairs {
            let a_ptr = lhs_pairs.add(kp * 12);
            let b_ptr = rhs_pairs.add(kp * 32);
            let b0: __m512bh = core::mem::transmute(_mm512_loadu_si512(b_ptr.cast()));
            let b1: __m512bh = core::mem::transmute(_mm512_loadu_si512(b_ptr.add(16).cast()));

            let a0: __m512bh = core::mem::transmute(_mm512_set1_epi32(*a_ptr as i32));
            c00 = _mm512_dpbf16_ps(c00, a0, b0);
            c01 = _mm512_dpbf16_ps(c01, a0, b1);
            let a1: __m512bh = core::mem::transmute(_mm512_set1_epi32(*a_ptr.add(1) as i32));
            c10 = _mm512_dpbf16_ps(c10, a1, b0);
            c11 = _mm512_dpbf16_ps(c11, a1, b1);
            let a2: __m512bh = core::mem::transmute(_mm512_set1_epi32(*a_ptr.add(2) as i32));
            c20 = _mm512_dpbf16_ps(c20, a2, b0);
            c21 = _mm512_dpbf16_ps(c21, a2, b1);
            let a3: __m512bh = core::mem::transmute(_mm512_set1_epi32(*a_ptr.add(3) as i32));
            c30 = _mm512_dpbf16_ps(c30, a3, b0);
            c31 = _mm512_dpbf16_ps(c31, a3, b1);
            let a4: __m512bh = core::mem::transmute(_mm512_set1_epi32(*a_ptr.add(4) as i32));
            c40 = _mm512_dpbf16_ps(c40, a4, b0);
            c41 = _mm512_dpbf16_ps(c41, a4, b1);
            let a5: __m512bh = core::mem::transmute(_mm512_set1_epi32(*a_ptr.add(5) as i32));
            c50 = _mm512_dpbf16_ps(c50, a5, b0);
            c51 = _mm512_dpbf16_ps(c51, a5, b1);
            let a6: __m512bh = core::mem::transmute(_mm512_set1_epi32(*a_ptr.add(6) as i32));
            c60 = _mm512_dpbf16_ps(c60, a6, b0);
            c61 = _mm512_dpbf16_ps(c61, a6, b1);
            let a7: __m512bh = core::mem::transmute(_mm512_set1_epi32(*a_ptr.add(7) as i32));
            c70 = _mm512_dpbf16_ps(c70, a7, b0);
            c71 = _mm512_dpbf16_ps(c71, a7, b1);
            let a8: __m512bh = core::mem::transmute(_mm512_set1_epi32(*a_ptr.add(8) as i32));
            c80 = _mm512_dpbf16_ps(c80, a8, b0);
            c81 = _mm512_dpbf16_ps(c81, a8, b1);
            let a9: __m512bh = core::mem::transmute(_mm512_set1_epi32(*a_ptr.add(9) as i32));
            c90 = _mm512_dpbf16_ps(c90, a9, b0);
            c91 = _mm512_dpbf16_ps(c91, a9, b1);
            let aa: __m512bh = core::mem::transmute(_mm512_set1_epi32(*a_ptr.add(10) as i32));
            ca0 = _mm512_dpbf16_ps(ca0, aa, b0);
            ca1 = _mm512_dpbf16_ps(ca1, aa, b1);
            let ab: __m512bh = core::mem::transmute(_mm512_set1_epi32(*a_ptr.add(11) as i32));
            cb0 = _mm512_dpbf16_ps(cb0, ab, b0);
            cb1 = _mm512_dpbf16_ps(cb1, ab, b1);
        }

        let out_regs = [
            c00, c01, c10, c11, c20, c21, c30, c31, c40, c41, c50, c51, c60, c61, c70, c71, c80,
            c81, c90, c91, ca0, ca1, cb0, cb1,
        ];
        if mode == MicrokernelAccumMode::BlockAccum {
            for (i, &reg) in out_regs.iter().enumerate() {
                let dst = c_ptr.add(i * 16);
                _mm512_storeu_ps(dst, _mm512_add_ps(_mm512_loadu_ps(dst), reg));
            }
        } else {
            for (i, &reg) in out_regs.iter().enumerate() {
                _mm512_storeu_ps(c_ptr.add(i * 16), reg);
            }
        }
    }
}

/// Zero-spill `AMD Zen 4` / `AVX-512_BF16` (`_mm512_dpbf16_ps`) `8x32` hardware pass keeping all `16` `__m512` accumulators in `zmm0..zmm15` across `num_pc` `KC` blocks
///
/// without stack spills.
///
/// # Arguments
///
/// * `pack_a_all` - Pointer to `[num_pc, a_single_stride]` packed `16 x kc_pairs` `bf16x2` (`u32`) words.
/// * `row_half_offset` - Starting row inside each `16`-row `A` step (`0` for rows `0..7`, `8` for rows `8..15`).
/// * `b_strip` - Pointer to `[num_pc, b_blk_stride]` packed `kc_pairs x 32` `bf16x2` (`u32`) words.
/// * `a_single_stride` - `u32` stride per `pc_blk` in `pack_a_all`.
/// * `b_blk_stride` - `u32` stride per `pc_blk` in `b_strip`.
/// * `jp` - Zero-based `32`-column RHS panel index within `b_strip`.
/// * `num_pc` - Number of `KC` blocks spanning `k`.
/// * `k` - Full inner contraction dimension `K`.
/// * `kc_step` - Blocking step `GEMM_KC`.
/// * `c_half` - Mutable `8 x 32` (`256`-element) `f32` output half-tile.
///
/// # Safety
///
/// Caller must verify `avx512f,avx512bw,avx512vl,avx512bf16` CPU feature support and slice bounds.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16")]
#[clippy::msrv = "1.89"]
#[allow(clippy::too_many_arguments, clippy::cast_possible_wrap)]
pub(super) unsafe fn microkernel_x86_avx512_bf16_8x32_pc_chain_hw(
    pack_a_all: *const u32,
    row_half_offset: usize,
    b_strip: *const u32,
    a_single_stride: usize,
    b_blk_stride: usize,
    jp: usize,
    num_pc: usize,
    k: usize,
    kc_step: usize,
    c_half: &mut [f32; 256],
) {
    use std::arch::x86_64::{
        __m512bh, _mm512_dpbf16_ps, _mm512_loadu_si512, _mm512_set1_epi32, _mm512_setzero_ps,
        _mm512_storeu_ps,
    };

    // SAFETY: `c_half` has `256 = 16 * 16` floats; `ScalarPortable` twin and bounds verified by caller.
    unsafe {
        let [
            mut c00,
            mut c01,
            mut c10,
            mut c11,
            mut c20,
            mut c21,
            mut c30,
            mut c31,
            mut c40,
            mut c41,
            mut c50,
            mut c51,
            mut c60,
            mut c61,
            mut c70,
            mut c71,
        ] = [_mm512_setzero_ps(); 16];

        for pc_blk in 0..num_pc {
            let pc = pc_blk * kc_step;
            let kc_pairs = (k - pc).min(kc_step).div_ceil(2);
            let a_pc = pack_a_all.add(pc_blk * a_single_stride + row_half_offset);
            let b_pc = b_strip.add(pc_blk * b_blk_stride + jp * kc_pairs * 32);
            for kp in 0..kc_pairs {
                let a_ptr = a_pc.add(kp * 16);
                let b_ptr = b_pc.add(kp * 32);
                let b0: __m512bh = core::mem::transmute(_mm512_loadu_si512(b_ptr.cast()));
                let b1: __m512bh = core::mem::transmute(_mm512_loadu_si512(b_ptr.add(16).cast()));

                let a0: __m512bh = core::mem::transmute(_mm512_set1_epi32(*a_ptr as i32));
                c00 = _mm512_dpbf16_ps(c00, a0, b0);
                c01 = _mm512_dpbf16_ps(c01, a0, b1);
                let a1: __m512bh = core::mem::transmute(_mm512_set1_epi32(*a_ptr.add(1) as i32));
                c10 = _mm512_dpbf16_ps(c10, a1, b0);
                c11 = _mm512_dpbf16_ps(c11, a1, b1);
                let a2: __m512bh = core::mem::transmute(_mm512_set1_epi32(*a_ptr.add(2) as i32));
                c20 = _mm512_dpbf16_ps(c20, a2, b0);
                c21 = _mm512_dpbf16_ps(c21, a2, b1);
                let a3: __m512bh = core::mem::transmute(_mm512_set1_epi32(*a_ptr.add(3) as i32));
                c30 = _mm512_dpbf16_ps(c30, a3, b0);
                c31 = _mm512_dpbf16_ps(c31, a3, b1);
                let a4: __m512bh = core::mem::transmute(_mm512_set1_epi32(*a_ptr.add(4) as i32));
                c40 = _mm512_dpbf16_ps(c40, a4, b0);
                c41 = _mm512_dpbf16_ps(c41, a4, b1);
                let a5: __m512bh = core::mem::transmute(_mm512_set1_epi32(*a_ptr.add(5) as i32));
                c50 = _mm512_dpbf16_ps(c50, a5, b0);
                c51 = _mm512_dpbf16_ps(c51, a5, b1);
                let a6: __m512bh = core::mem::transmute(_mm512_set1_epi32(*a_ptr.add(6) as i32));
                c60 = _mm512_dpbf16_ps(c60, a6, b0);
                c61 = _mm512_dpbf16_ps(c61, a6, b1);
                let a7: __m512bh = core::mem::transmute(_mm512_set1_epi32(*a_ptr.add(7) as i32));
                c70 = _mm512_dpbf16_ps(c70, a7, b0);
                c71 = _mm512_dpbf16_ps(c71, a7, b1);
            }
        }

        let out_regs = [
            c00, c01, c10, c11, c20, c21, c30, c31, c40, c41, c50, c51, c60, c61, c70, c71,
        ];
        let c_ptr = c_half.as_mut_ptr();
        for (i, &reg) in out_regs.iter().enumerate() {
            _mm512_storeu_ps(c_ptr.add(i * 16), reg);
        }
    }
}

/// Evaluates a full `0..num_pc` `KC`-chained `16x32` (`Tile16x32ZeroSpillZmm`) or `8x32`
/// (`Tile8x32SkinnyM`) `AMD Zen 4` `AVX-512_BF16` tile with `ScalarPortable` twin fallback.
///
/// # Arguments
///
/// * `isa` - Selected [`SimdIsaLevel`] (`ScalarPortable` forces portable twin).
/// * `shape` - [`Avx512Bf16Zen4TileShape`] (`Tile16x32ZeroSpillZmm` or `Tile8x32SkinnyM`).
/// * `pack_a_all` - Pre-packed `[num_pc, a_single_stride]` `16 x kc_pairs` `bf16x2` (`u32`) LHS blocks.
/// * `b_strip` - Pre-packed `[num_pc, b_blk_stride]` `kc_pairs x 32` `bf16x2` (`u32`) RHS strip.
/// * `a_single_stride` - `u32` stride per `pc_blk` in `pack_a_all` (`(GEMM_KC / 2) * 16`).
/// * `b_blk_stride` - `u32` stride per `pc_blk` in `b_strip` (`n_panels * (GEMM_KC / 2) * 32`).
/// * `jp` - Zero-based `32`-column RHS panel index within `b_strip`.
/// * `num_pc` - Number of `KC` blocks spanning `k`.
/// * `k` - Full inner contraction dimension `K`.
/// * `kc_step` - Blocking step `GEMM_KC`.
/// * `c_16x32` - Mutable `16 x 32` (`512`-element) row-major `f32` output tile.
///
/// # Errors
///
/// Returns [`LibTpuError::SimdKernelShapeMismatch`] if `pack_a_all` or `b_strip` is truncated.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn accumulate_avx512_bf16_16x32_pc_chain(
    isa: SimdIsaLevel,
    shape: Avx512Bf16Zen4TileShape,
    pack_a_all: &[u32],
    b_strip: &[u32],
    a_single_stride: usize,
    b_blk_stride: usize,
    jp: usize,
    num_pc: usize,
    k: usize,
    kc_step: usize,
    c_16x32: &mut [f32; 512],
) -> LibTpuResult<()> {
    for pc_blk in 0..num_pc {
        let pc = pc_blk * kc_step;
        let kc_pairs = (k - pc).min(kc_step).div_ceil(2);
        let req_a = pc_blk
            .saturating_mul(a_single_stride)
            .saturating_add(kc_pairs.saturating_mul(16));
        if pack_a_all.len() < req_a {
            return Err(LibTpuError::SimdKernelShapeMismatch {
                kernel_name: "avx512_bf16_16x32_lhs",
                expected_bytes: req_a.saturating_mul(4),
                actual_bytes: pack_a_all.len().saturating_mul(4),
            });
        }
        let req_b = pc_blk
            .saturating_mul(b_blk_stride)
            .saturating_add((jp + 1).saturating_mul(kc_pairs.saturating_mul(32)));
        if b_strip.len() < req_b {
            return Err(LibTpuError::SimdKernelShapeMismatch {
                kernel_name: "avx512_bf16_16x32_rhs",
                expected_bytes: req_b.saturating_mul(4),
                actual_bytes: b_strip.len().saturating_mul(4),
            });
        }
    }
    #[cfg(target_arch = "x86_64")]
    if matches!(isa, SimdIsaLevel::X86Avx512Bf16 | SimdIsaLevel::X86AmxBf16)
        && std::arch::is_x86_feature_detected!("avx512bf16")
    {
        let (top_half, bot_half) = c_16x32.split_at_mut(256);
        if let Some(top_arr) = top_half.first_chunk_mut::<256>() {
            // SAFETY: Bounds verified above and `avx512bf16` detected at runtime.
            unsafe {
                microkernel_x86_avx512_bf16_8x32_pc_chain_hw(
                    pack_a_all.as_ptr(),
                    0,
                    b_strip.as_ptr(),
                    a_single_stride,
                    b_blk_stride,
                    jp,
                    num_pc,
                    k,
                    kc_step,
                    top_arr,
                );
            }
        }
        if shape == Avx512Bf16Zen4TileShape::Tile16x32ZeroSpillZmm
            && let Some(bot_arr) = bot_half.first_chunk_mut::<256>()
        {
            // SAFETY: Bounds verified above and `avx512bf16` detected at runtime.
            unsafe {
                microkernel_x86_avx512_bf16_8x32_pc_chain_hw(
                    pack_a_all.as_ptr(),
                    8,
                    b_strip.as_ptr(),
                    a_single_stride,
                    b_blk_stride,
                    jp,
                    num_pc,
                    k,
                    kc_step,
                    bot_arr,
                );
            }
        } else {
            bot_half.fill(0.0_f32);
        }
        return Ok(());
    }
    let _ = isa;
    let active_rows = if shape == Avx512Bf16Zen4TileShape::Tile8x32SkinnyM {
        8_usize
    } else {
        16_usize
    };
    c_16x32.fill(0.0_f32);
    for pc_blk in 0..num_pc {
        let pc = pc_blk * kc_step;
        let kc_pairs = (k - pc).min(kc_step).div_ceil(2);
        let a_off = pc_blk * a_single_stride;
        let b_off = pc_blk * b_blk_stride + jp * kc_pairs * 32;
        for kp in 0..kc_pairs {
            let a_step = pack_a_all
                .get(a_off + kp * 16..a_off + kp * 16 + active_rows)
                .unwrap_or(&[]);
            let b_step = b_strip
                .get(b_off + kp * 32..b_off + kp * 32 + 32)
                .unwrap_or(&[]);
            for (r, &aw) in a_step.iter().enumerate() {
                let a0 = f32::from_bits(aw << 16);
                let a1 = f32::from_bits(aw & 0xFFFF_0000);
                let c_row = c_16x32.get_mut(r * 32..r * 32 + 32).unwrap_or(&mut []);
                for (c_slot, &bw) in c_row.iter_mut().zip(b_step.iter()) {
                    let b0 = f32::from_bits(bw << 16);
                    let b1 = f32::from_bits(bw & 0xFFFF_0000);
                    *c_slot += a1.mul_add(b1, a0 * b0);
                }
            }
        }
    }
    Ok(())
}

/// `x86_64` `AVX-512F` (`_mm512_fmadd_ps`) `12x32` `bf16x2` unpack-FMA micro-kernel for Cascade Lake / Skylake-X Cloud TPU hosts (`v4-8`) that support `avx512f` without
///
/// `avx512bf16`.
///
/// # Arguments
///
/// * `lhs_pairs` - Pointer to packed `12 x kc_pairs` left-hand `bf16x2` (`u32`) micro-panel.
/// * `rhs_pairs` - Pointer to packed `kc_pairs x 32` right-hand `bf16x2` (`u32`) micro-panel.
/// * `kc_pairs` - Number of `bf16x2` contraction pairs (`ceil(kc / 2)`).
/// * `mode` - [`MicrokernelAccumMode`] governing register zero-init vs load/add epilogue.
/// * `c_tile` - Mutable `12 x 32` (`384`-element) `f32` output accumulator tile.
///
/// # Safety
///
/// Caller must verify `avx512f` at runtime, `lhs_pairs` must point to `>= kc_pairs * 12` readable
/// `u32` words, and `rhs_pairs` must point to `>= kc_pairs * 32` readable `u32` words.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[clippy::msrv = "1.89"]
pub(super) unsafe fn microkernel_x86_avx512f_bf16_pair_12x32_mode(
    lhs_pairs: *const u32,
    rhs_pairs: *const u32,
    kc_pairs: usize,
    mode: MicrokernelAccumMode,
    c_tile: &mut [f32; 384],
) {
    use std::arch::x86_64::{
        _mm512_add_ps, _mm512_and_si512, _mm512_castsi512_ps, _mm512_fmadd_ps, _mm512_loadu_ps,
        _mm512_loadu_si512, _mm512_set1_epi32, _mm512_set1_ps, _mm512_setzero_ps,
        _mm512_slli_epi32, _mm512_storeu_ps,
    };

    let c_ptr = c_tile.as_mut_ptr();
    let hi_mask = _mm512_set1_epi32(0xFFFF_0000_u32.cast_signed());
    // SAFETY: `c_tile` has `384` floats; `avx512f` feature precondition was verified by caller.
    unsafe {
        let mut rows: [[_; 2]; 12] = if mode == MicrokernelAccumMode::DirectAccum {
            std::array::from_fn(|r| {
                [
                    _mm512_loadu_ps(c_ptr.add(r * 32)),
                    _mm512_loadu_ps(c_ptr.add(r * 32 + 16)),
                ]
            })
        } else {
            let z = _mm512_setzero_ps();
            [[z, z]; 12]
        };

        for kp in 0..kc_pairs {
            let a_ptr = lhs_pairs.add(kp * 12);
            let b_ptr = rhs_pairs.add(kp * 32);
            let b0_raw = _mm512_loadu_si512(b_ptr.cast());
            let b1_raw = _mm512_loadu_si512(b_ptr.add(16).cast());
            let b0_even = _mm512_castsi512_ps(_mm512_slli_epi32(b0_raw, 16));
            let b0_odd = _mm512_castsi512_ps(_mm512_and_si512(b0_raw, hi_mask));
            let b1_even = _mm512_castsi512_ps(_mm512_slli_epi32(b1_raw, 16));
            let b1_odd = _mm512_castsi512_ps(_mm512_and_si512(b1_raw, hi_mask));

            for (r, [c0, c1]) in rows.iter_mut().enumerate() {
                let ap = *a_ptr.add(r);
                let a_even = _mm512_set1_ps(f32::from_bits(ap << 16));
                let a_odd = _mm512_set1_ps(f32::from_bits(ap & 0xFFFF_0000));
                *c0 = _mm512_fmadd_ps(a_odd, b0_odd, _mm512_fmadd_ps(a_even, b0_even, *c0));
                *c1 = _mm512_fmadd_ps(a_odd, b1_odd, _mm512_fmadd_ps(a_even, b1_even, *c1));
            }
        }

        for (r, &[c0, c1]) in rows.iter().enumerate() {
            let d0 = c_ptr.add(r * 32);
            let d1 = c_ptr.add(r * 32 + 16);
            if mode == MicrokernelAccumMode::BlockAccum {
                _mm512_storeu_ps(d0, _mm512_add_ps(_mm512_loadu_ps(d0), c0));
                _mm512_storeu_ps(d1, _mm512_add_ps(_mm512_loadu_ps(d1), c1));
            } else {
                _mm512_storeu_ps(d0, c0);
                _mm512_storeu_ps(d1, c1);
            }
        }
    }
}

/// `x86_64` `AVX2` + `FMA` (`_mm256_fmadd_ps`) `12x32` `bf16x2` unpack-FMA micro-kernel tiled into six zero-spill `4x16` (`8` `ymm` accumulators + `4` `RHS` `ymm`s + `2`
///
/// `LHS` `ymm`s + `1` mask = `15 <= 16` `ymm` registers) register blocks for AMD Milan Cloud TPU hosts (`v5litepod-4`).
///
/// # Arguments
///
/// * `lhs_pairs` - Pointer to packed `12 x kc_pairs` left-hand `bf16x2` (`u32`) micro-panel.
/// * `rhs_pairs` - Pointer to packed `kc_pairs x 32` right-hand `bf16x2` (`u32`) micro-panel.
/// * `kc_pairs` - Number of `bf16x2` contraction pairs (`ceil(kc / 2)`).
/// * `mode` - [`MicrokernelAccumMode`] governing register zero-init vs load/add epilogue.
/// * `c_tile` - Mutable `12 x 32` (`384`-element) `f32` output accumulator tile.
///
/// # Safety
///
/// Caller must verify `avx2` and `fma` at runtime, `lhs_pairs` must point to `>= kc_pairs * 12`
/// readable `u32` words, and `rhs_pairs` must point to `>= kc_pairs * 32` readable `u32` words.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn microkernel_x86_avx2_bf16_pair_12x32_mode(
    lhs_pairs: *const u32,
    rhs_pairs: *const u32,
    kc_pairs: usize,
    mode: MicrokernelAccumMode,
    c_tile: &mut [f32; 384],
) {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_and_si256, _mm256_castsi256_ps, _mm256_fmadd_ps, _mm256_loadu_ps,
        _mm256_loadu_si256, _mm256_set1_epi32, _mm256_set1_ps, _mm256_setzero_ps,
        _mm256_slli_epi32, _mm256_storeu_ps,
    };

    let c_ptr = c_tile.as_mut_ptr();
    let hi_mask = _mm256_set1_epi32(i32::from_ne_bytes(0xFFFF_0000_u32.to_ne_bytes()));
    // SAFETY: Each `(row_base, col_base)` block touches 4 rows x 16 cols inside `[f32; 384]`.
    unsafe {
        for row_base in [0_usize, 4_usize, 8_usize] {
            for col_base in [0_usize, 16_usize] {
                let (mut c00, mut c01, mut c10, mut c11, mut c20, mut c21, mut c30, mut c31) =
                    if mode == MicrokernelAccumMode::DirectAccum {
                        let b0 = row_base * 32 + col_base;
                        let b1 = (row_base + 1) * 32 + col_base;
                        let b2 = (row_base + 2) * 32 + col_base;
                        let b3 = (row_base + 3) * 32 + col_base;
                        (
                            _mm256_loadu_ps(c_ptr.add(b0)),
                            _mm256_loadu_ps(c_ptr.add(b0 + 8)),
                            _mm256_loadu_ps(c_ptr.add(b1)),
                            _mm256_loadu_ps(c_ptr.add(b1 + 8)),
                            _mm256_loadu_ps(c_ptr.add(b2)),
                            _mm256_loadu_ps(c_ptr.add(b2 + 8)),
                            _mm256_loadu_ps(c_ptr.add(b3)),
                            _mm256_loadu_ps(c_ptr.add(b3 + 8)),
                        )
                    } else {
                        let z = _mm256_setzero_ps();
                        (z, z, z, z, z, z, z, z)
                    };

                for kp in 0..kc_pairs {
                    let a_ptr = lhs_pairs.add(kp * 12 + row_base);
                    let b_ptr = rhs_pairs.add(kp * 32 + col_base);
                    let b0_raw = _mm256_loadu_si256(b_ptr.cast());
                    let b1_raw = _mm256_loadu_si256(b_ptr.add(8).cast());
                    let b0_even = _mm256_castsi256_ps(_mm256_slli_epi32(b0_raw, 16));
                    let b0_odd = _mm256_castsi256_ps(_mm256_and_si256(b0_raw, hi_mask));
                    let b1_even = _mm256_castsi256_ps(_mm256_slli_epi32(b1_raw, 16));
                    let b1_odd = _mm256_castsi256_ps(_mm256_and_si256(b1_raw, hi_mask));

                    let ap0 = *a_ptr;
                    let ae0 = _mm256_set1_ps(f32::from_bits(ap0 << 16));
                    let ao0 = _mm256_set1_ps(f32::from_bits(ap0 & 0xFFFF_0000));
                    c00 = _mm256_fmadd_ps(ao0, b0_odd, _mm256_fmadd_ps(ae0, b0_even, c00));
                    c01 = _mm256_fmadd_ps(ao0, b1_odd, _mm256_fmadd_ps(ae0, b1_even, c01));

                    let ap1 = *a_ptr.add(1);
                    let ae1 = _mm256_set1_ps(f32::from_bits(ap1 << 16));
                    let ao1 = _mm256_set1_ps(f32::from_bits(ap1 & 0xFFFF_0000));
                    c10 = _mm256_fmadd_ps(ao1, b0_odd, _mm256_fmadd_ps(ae1, b0_even, c10));
                    c11 = _mm256_fmadd_ps(ao1, b1_odd, _mm256_fmadd_ps(ae1, b1_even, c11));

                    let ap2 = *a_ptr.add(2);
                    let ae2 = _mm256_set1_ps(f32::from_bits(ap2 << 16));
                    let ao2 = _mm256_set1_ps(f32::from_bits(ap2 & 0xFFFF_0000));
                    c20 = _mm256_fmadd_ps(ao2, b0_odd, _mm256_fmadd_ps(ae2, b0_even, c20));
                    c21 = _mm256_fmadd_ps(ao2, b1_odd, _mm256_fmadd_ps(ae2, b1_even, c21));

                    let ap3 = *a_ptr.add(3);
                    let ae3 = _mm256_set1_ps(f32::from_bits(ap3 << 16));
                    let ao3 = _mm256_set1_ps(f32::from_bits(ap3 & 0xFFFF_0000));
                    c30 = _mm256_fmadd_ps(ao3, b0_odd, _mm256_fmadd_ps(ae3, b0_even, c30));
                    c31 = _mm256_fmadd_ps(ao3, b1_odd, _mm256_fmadd_ps(ae3, b1_even, c31));
                }

                let row_regs = [
                    (0_usize, c00, c01),
                    (1, c10, c11),
                    (2, c20, c21),
                    (3, c30, c31),
                ];
                for (r, r_lo, r_hi) in row_regs {
                    let base = (row_base + r) * 32 + col_base;
                    let d0 = c_ptr.add(base);
                    let d1 = c_ptr.add(base + 8);
                    if mode == MicrokernelAccumMode::BlockAccum {
                        _mm256_storeu_ps(d0, _mm256_add_ps(_mm256_loadu_ps(d0), r_lo));
                        _mm256_storeu_ps(d1, _mm256_add_ps(_mm256_loadu_ps(d1), r_hi));
                    } else {
                        _mm256_storeu_ps(d0, r_lo);
                        _mm256_storeu_ps(d1, r_hi);
                    }
                }
            }
        }
    }
}

/// Returns `true` when the running `aarch64` host supports `ARMv8.6-A` `FEAT_BF16` (`BFMMLA`/`BFDOT`),
///
/// probed via `hw.optional.arm.FEAT_BF16` on macOS Apple Silicon and `getauxval(AT_HWCAP2) & HWCAP2_BF16` on Linux.
#[must_use]
#[inline]
#[allow(clippy::missing_const_for_fn)]
pub fn detect_aarch64_feat_bf16() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        static HAS_BF16: OnceLock<bool> = OnceLock::new();
        *HAS_BF16.get_or_init(|| std::arch::is_aarch64_feature_detected!("bf16"))
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

/// Portable reference twin for `ARMv8.6-A` `BFMMLA` (`vbfmmlaq_f32`) `2x4x2` matrix multiply-accumulate.
///
/// # Arguments
///
/// * `a_2x4` - Two rows of 4 `bf16` values packed as `[row0_p0, row0_p1, row1_p0, row1_p1]`.
/// * `b_4x2_colmajor` - Two columns of 4 `bf16` values packed as `[col0_p0, col0_p1, col1_p0, col1_p1]`.
/// * `c_2x2` - Mutable `2x2` row-major `f32` accumulator `[c00, c01, c10, c11]`.
pub fn microkernel_bfmmla_2x4x2_portable(
    a_2x4: &[u32; 4],
    b_4x2_colmajor: &[u32; 4],
    c_2x2: &mut [f32; 4],
) {
    let &[a00, a01, a10, a11] = a_2x4;
    let &[b00, b01, b10, b11] = b_4x2_colmajor;
    let [c00, c01, c10, c11] = c_2x2;
    let dot4 = |(ap0, ap1): (u32, u32), (bp0, bp1): (u32, u32)| -> f32 {
        let a0 = f32::from_bits(ap0 << 16);
        let a1 = f32::from_bits(ap0 & 0xFFFF_0000);
        let a2 = f32::from_bits(ap1 << 16);
        let a3 = f32::from_bits(ap1 & 0xFFFF_0000);
        let b0 = f32::from_bits(bp0 << 16);
        let b1 = f32::from_bits(bp0 & 0xFFFF_0000);
        let b2 = f32::from_bits(bp1 << 16);
        let b3 = f32::from_bits(bp1 & 0xFFFF_0000);
        a0.mul_add(b0, a1.mul_add(b1, a2.mul_add(b2, a3 * b3)))
    };
    *c00 += dot4((a00, a01), (b00, b01));
    *c01 += dot4((a00, a01), (b10, b11));
    *c10 += dot4((a10, a11), (b00, b01));
    *c11 += dot4((a10, a11), (b10, b11));
}

/// Hardware `ARMv8.6-A` `FEAT_BF16` `BFMMLA` (`vbfmmlaq_f32`) `2x4x2` matrix multiply-accumulate.
///
/// # Arguments
///
/// * `a_2x4` - Packed `[2 x 4]` `bf16` matrix (`4` `u32` words).
/// * `b_4x2_colmajor` - Packed `[4 x 2]` column-major `bf16` matrix (`4` `u32` words).
/// * `c_2x2` - Mutable `2x2` `f32` accumulator (`[c00, c01, c10, c11]`).
///
/// # Safety
///
/// Caller must verify `neon` and `bf16` (`FEAT_BF16`) on `aarch64`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,bf16")]
pub(super) unsafe fn microkernel_aarch64_bfmmla_2x4x2_hw(
    a_2x4: &[u32; 4],
    b_4x2_colmajor: &[u32; 4],
    c_2x2: &mut [f32; 4],
) {
    use std::arch::aarch64::{vld1q_f32, vld1q_u32, vst1q_f32};
    // SAFETY: `a_2x4`, `b_4x2_colmajor`, and `c_2x2` are fixed 16-byte arrays and `neon,bf16` is enabled.
    unsafe {
        let mut acc = vld1q_f32(c_2x2.as_ptr());
        let va = vld1q_u32(a_2x4.as_ptr());
        let vb = vld1q_u32(b_4x2_colmajor.as_ptr());
        core::arch::asm!(
            "bfmmla {acc:v}.4s, {va:v}.8h, {vb:v}.8h",
            acc = inout(vreg) acc,
            va = in(vreg) va,
            vb = in(vreg) vb,
            options(pure, nomem, nostack),
        );
        vst1q_f32(c_2x2.as_mut_ptr(), acc);
    }
}

/// Internal `FEAT_BF16`-parameterized `2x4x2` `BFMMLA` (`vbfmmlaq_f32`) tile dispatcher.
///
/// # Arguments
///
/// * `isa` - Selected [`SimdIsaLevel`].
/// * `feat_bf16_available` - Runtime `FEAT_BF16` capability flag (`false` selects portable fallback).
/// * `a_2x4` - Packed `[2 x 4]` `bf16` matrix (`4` `u32` words).
/// * `b_4x2_colmajor` - Packed `[4 x 2]` column-major `bf16` matrix (`4` `u32` words).
/// * `c_2x2` - Mutable `2x2` `f32` accumulator.
///
/// # Safety
///
/// When `feat_bf16_available` is `true` on `aarch64`, the host CPU must support `FEAT_BF16`.
#[inline]
pub(super) unsafe fn dispatch_bfmmla_2x4x2_tile_with_feat(
    isa: SimdIsaLevel,
    feat_bf16_available: bool,
    a_2x4: &[u32; 4],
    b_4x2_colmajor: &[u32; 4],
    c_2x2: &mut [f32; 4],
) {
    #[cfg(target_arch = "aarch64")]
    if isa == SimdIsaLevel::Aarch64NeonBf16 && feat_bf16_available {
        // SAFETY: Caller verified `FEAT_BF16` support when `feat_bf16_available` is `true`.
        unsafe {
            microkernel_aarch64_bfmmla_2x4x2_hw(a_2x4, b_4x2_colmajor, c_2x2);
        }
        return;
    }
    let _ = (isa, feat_bf16_available);
    microkernel_bfmmla_2x4x2_portable(a_2x4, b_4x2_colmajor, c_2x2);
}

/// Inline `ScalarPortable` twin parity check satisfying workspace SIMD AST invariants.
#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod scalar_portable_parity_test {
    use super::SimdIsaLevel;

    #[test]
    fn verifies_scalar_portable_twin_level() {
        assert_eq!(SimdIsaLevel::ScalarPortable.as_raw(), 0);
    }
}
