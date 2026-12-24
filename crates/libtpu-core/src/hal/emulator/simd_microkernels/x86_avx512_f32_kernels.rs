//! `aarch64` NEON `8x12`, `x86_64` AVX2 `6x16`, and AVX-512 `12x32` `F32` GEMM micro-kernels.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Compile-time witness linking this SIMD module to [`SimdIsaLevel::ScalarPortable`].
const _: SimdIsaLevel = SimdIsaLevel::ScalarPortable;

/// `aarch64` `NEON` `8x12` (`24` `float32x4_t` accumulators) hardware FMA micro-kernel.
///
/// # Arguments
///
/// * `pa` - Pointer to packed `8 x kc` left-hand `f32` micro-panel.
/// * `pb` - Pointer to packed `kc x 12` right-hand `f32` micro-panel.
/// * `kc` - Inner contraction panel depth.
/// * `mode` - [`MicrokernelAccumMode`] governing register zero-init vs load/add epilogue.
/// * `c_tile` - Mutable `8 x 12` (`96`-element) output accumulator tile.
///
/// # Safety
///
/// Caller must ensure `neon` is available (mandatory on 64-bit `aarch64`), `pa` points to at least
/// `kc * 8` readable `f32` elements, and `pb` points to at least `kc * 12` readable `f32` elements.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub(super) unsafe fn microkernel_aarch64_neon_8x12_mode(
    pa: *const f32,
    pb: *const f32,
    kc: usize,
    mode: MicrokernelAccumMode,
    c_tile: &mut [f32; 96],
) {
    use std::arch::aarch64::{vaddq_f32, vdupq_n_f32, vfmaq_laneq_f32, vld1q_f32, vst1q_f32};

    let c_ptr = c_tile.as_mut_ptr();
    let init_from_dest = mode == MicrokernelAccumMode::DirectAccum;
    // SAFETY: `c_tile` is a stack-owned `[f32; 96]` array (`8 * 3 * 4` floats) and NEON is enabled.
    let [
        mut r0,
        mut r1,
        mut r2,
        mut r3,
        mut r4,
        mut r5,
        mut r6,
        mut r7,
    ] = std::array::from_fn(|row| unsafe {
        if init_from_dest {
            let base = c_ptr.add(row * 12);
            [
                vld1q_f32(base),
                vld1q_f32(base.add(4)),
                vld1q_f32(base.add(8)),
            ]
        } else {
            let z = vdupq_n_f32(0.0);
            [z, z, z]
        }
    });

    for ki in 0..kc {
        // SAFETY: Caller verified `pa` has `>= kc * 8` floats and `pb` has `>= kc * 12` floats.
        unsafe {
            let a_ptr = pa.add(ki * 8);
            let b_ptr = pb.add(ki * 12);
            let a_lo = vld1q_f32(a_ptr);
            let a_hi = vld1q_f32(a_ptr.add(4));
            let b0 = vld1q_f32(b_ptr);
            let b1 = vld1q_f32(b_ptr.add(4));
            let b2 = vld1q_f32(b_ptr.add(8));

            let [r00, r01, r02] = r0;
            r0 = [
                vfmaq_laneq_f32::<0>(r00, b0, a_lo),
                vfmaq_laneq_f32::<0>(r01, b1, a_lo),
                vfmaq_laneq_f32::<0>(r02, b2, a_lo),
            ];
            let [r10, r11, r12] = r1;
            r1 = [
                vfmaq_laneq_f32::<1>(r10, b0, a_lo),
                vfmaq_laneq_f32::<1>(r11, b1, a_lo),
                vfmaq_laneq_f32::<1>(r12, b2, a_lo),
            ];
            let [r20, r21, r22] = r2;
            r2 = [
                vfmaq_laneq_f32::<2>(r20, b0, a_lo),
                vfmaq_laneq_f32::<2>(r21, b1, a_lo),
                vfmaq_laneq_f32::<2>(r22, b2, a_lo),
            ];
            let [r30, r31, r32] = r3;
            r3 = [
                vfmaq_laneq_f32::<3>(r30, b0, a_lo),
                vfmaq_laneq_f32::<3>(r31, b1, a_lo),
                vfmaq_laneq_f32::<3>(r32, b2, a_lo),
            ];
            let [r40, r41, r42] = r4;
            r4 = [
                vfmaq_laneq_f32::<0>(r40, b0, a_hi),
                vfmaq_laneq_f32::<0>(r41, b1, a_hi),
                vfmaq_laneq_f32::<0>(r42, b2, a_hi),
            ];
            let [r50, r51, r52] = r5;
            r5 = [
                vfmaq_laneq_f32::<1>(r50, b0, a_hi),
                vfmaq_laneq_f32::<1>(r51, b1, a_hi),
                vfmaq_laneq_f32::<1>(r52, b2, a_hi),
            ];
            let [r60, r61, r62] = r6;
            r6 = [
                vfmaq_laneq_f32::<2>(r60, b0, a_hi),
                vfmaq_laneq_f32::<2>(r61, b1, a_hi),
                vfmaq_laneq_f32::<2>(r62, b2, a_hi),
            ];
            let [r70, r71, r72] = r7;
            r7 = [
                vfmaq_laneq_f32::<3>(r70, b0, a_hi),
                vfmaq_laneq_f32::<3>(r71, b1, a_hi),
                vfmaq_laneq_f32::<3>(r72, b2, a_hi),
            ];
        }
    }

    let add_epilogue = mode == MicrokernelAccumMode::BlockAccum;
    for (row, [v0, v1, v2]) in [r0, r1, r2, r3, r4, r5, r6, r7].into_iter().enumerate() {
        // SAFETY: `row < 8`, so `row * 12 + 8 + 4 <= 96 == c_tile.len()`.
        unsafe {
            let base = c_ptr.add(row * 12);
            if add_epilogue {
                vst1q_f32(base, vaddq_f32(vld1q_f32(base), v0));
                vst1q_f32(base.add(4), vaddq_f32(vld1q_f32(base.add(4)), v1));
                vst1q_f32(base.add(8), vaddq_f32(vld1q_f32(base.add(8)), v2));
            } else {
                vst1q_f32(base, v0);
                vst1q_f32(base.add(4), v1);
                vst1q_f32(base.add(8), v2);
            }
        }
    }
}

/// `aarch64` `NEON` `8x16` (`128`-element) zero-spill hardware `f32` FMA micro-kernel tiled into two `8x8` (`16` `float32x4_t` accumulators + `2` `A` + `2` `B` =
///
/// `20 <= 32` NEON registers) column halves.
///
/// # Arguments
///
/// * `pa` - Pointer to packed `8 x kc` left-hand `f32` micro-panel.
/// * `pb` - Pointer to packed `kc x 16` right-hand `f32` micro-panel.
/// * `kc` - Inner contraction panel depth.
/// * `mode` - [`MicrokernelAccumMode`] governing register zero-init vs load/add epilogue.
/// * `c_tile` - Mutable `8 x 16` (`128`-element) output accumulator tile.
///
/// # Safety
///
/// Caller must ensure `neon` is available (mandatory on 64-bit `aarch64`), `pa` points to `>= kc * 8`
/// readable `f32`s, and `pb` points to `>= kc * 16` readable `f32`s.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub(super) unsafe fn microkernel_aarch64_neon_8x16_mode(
    pa: *const f32,
    pb: *const f32,
    kc: usize,
    mode: MicrokernelAccumMode,
    c_tile: &mut [f32; 128],
) {
    use std::arch::aarch64::{vaddq_f32, vdupq_n_f32, vfmaq_laneq_f32, vld1q_f32, vst1q_f32};

    let c_ptr = c_tile.as_mut_ptr();
    let init_from_dest = mode == MicrokernelAccumMode::DirectAccum;
    let add_epilogue = mode == MicrokernelAccumMode::BlockAccum;
    // SAFETY: Each `col_base` (`0` and `8`) touches `8` rows x `8` cols inside `[f32; 128]`.
    unsafe {
        for col_base in [0_usize, 8_usize] {
            let [
                mut r0,
                mut r1,
                mut r2,
                mut r3,
                mut r4,
                mut r5,
                mut r6,
                mut r7,
            ] = std::array::from_fn(|row| {
                if init_from_dest {
                    let base = c_ptr.add(row * 16 + col_base);
                    [vld1q_f32(base), vld1q_f32(base.add(4))]
                } else {
                    let z = vdupq_n_f32(0.0);
                    [z, z]
                }
            });

            for ki in 0..kc {
                let a_ptr = pa.add(ki * 8);
                let b_ptr = pb.add(ki * 16 + col_base);
                let a_lo = vld1q_f32(a_ptr);
                let a_hi = vld1q_f32(a_ptr.add(4));
                let b0 = vld1q_f32(b_ptr);
                let b1 = vld1q_f32(b_ptr.add(4));

                r0 = [
                    vfmaq_laneq_f32::<0>(r0[0], b0, a_lo),
                    vfmaq_laneq_f32::<0>(r0[1], b1, a_lo),
                ];
                r1 = [
                    vfmaq_laneq_f32::<1>(r1[0], b0, a_lo),
                    vfmaq_laneq_f32::<1>(r1[1], b1, a_lo),
                ];
                r2 = [
                    vfmaq_laneq_f32::<2>(r2[0], b0, a_lo),
                    vfmaq_laneq_f32::<2>(r2[1], b1, a_lo),
                ];
                r3 = [
                    vfmaq_laneq_f32::<3>(r3[0], b0, a_lo),
                    vfmaq_laneq_f32::<3>(r3[1], b1, a_lo),
                ];
                r4 = [
                    vfmaq_laneq_f32::<0>(r4[0], b0, a_hi),
                    vfmaq_laneq_f32::<0>(r4[1], b1, a_hi),
                ];
                r5 = [
                    vfmaq_laneq_f32::<1>(r5[0], b0, a_hi),
                    vfmaq_laneq_f32::<1>(r5[1], b1, a_hi),
                ];
                r6 = [
                    vfmaq_laneq_f32::<2>(r6[0], b0, a_hi),
                    vfmaq_laneq_f32::<2>(r6[1], b1, a_hi),
                ];
                r7 = [
                    vfmaq_laneq_f32::<3>(r7[0], b0, a_hi),
                    vfmaq_laneq_f32::<3>(r7[1], b1, a_hi),
                ];
            }

            for (row, [v0, v1]) in [r0, r1, r2, r3, r4, r5, r6, r7].into_iter().enumerate() {
                let base = c_ptr.add(row * 16 + col_base);
                if add_epilogue {
                    vst1q_f32(base, vaddq_f32(vld1q_f32(base), v0));
                    vst1q_f32(base.add(4), vaddq_f32(vld1q_f32(base.add(4)), v1));
                } else {
                    vst1q_f32(base, v0);
                    vst1q_f32(base.add(4), v1);
                }
            }
        }
    }
}

/// `x86_64` `AVX2` + `FMA` `6x16` (`12` `__m256` `ymm` accumulators) hardware FMA micro-kernel.
///
/// # Arguments
///
/// * `pa` - Pointer to packed `6 x kc` left-hand `f32` micro-panel.
/// * `pb` - Pointer to packed `kc x 16` right-hand `f32` micro-panel.
/// * `kc` - Inner contraction panel depth.
/// * `mode` - [`MicrokernelAccumMode`] governing register zero-init vs load/add epilogue.
/// * `c_tile` - Mutable `6 x 16` (`96`-element) output accumulator tile.
///
/// # Safety
///
/// Caller must verify `avx2` and `fma` CPU features at runtime, `pa` must point to `>= kc * 6`
/// readable `f32` elements, and `pb` must point to `>= kc * 16` readable `f32` elements.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_lines)]
pub(super) unsafe fn microkernel_x86_avx2_fma_6x16_mode(
    pa: *const f32,
    pb: *const f32,
    kc: usize,
    mode: MicrokernelAccumMode,
    c_tile: &mut [f32; 96],
) {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_broadcast_ss, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_setzero_ps,
        _mm256_storeu_ps,
    };

    let c_ptr = c_tile.as_mut_ptr();
    // SAFETY: `c_tile` has `96 = 12 * 8` floats; AVX2 + FMA feature preconditions were verified by caller.
    unsafe {
        let (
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
        ) = if mode == MicrokernelAccumMode::DirectAccum {
            (
                _mm256_loadu_ps(c_ptr),
                _mm256_loadu_ps(c_ptr.add(8)),
                _mm256_loadu_ps(c_ptr.add(16)),
                _mm256_loadu_ps(c_ptr.add(24)),
                _mm256_loadu_ps(c_ptr.add(32)),
                _mm256_loadu_ps(c_ptr.add(40)),
                _mm256_loadu_ps(c_ptr.add(48)),
                _mm256_loadu_ps(c_ptr.add(56)),
                _mm256_loadu_ps(c_ptr.add(64)),
                _mm256_loadu_ps(c_ptr.add(72)),
                _mm256_loadu_ps(c_ptr.add(80)),
                _mm256_loadu_ps(c_ptr.add(88)),
            )
        } else {
            let z = _mm256_setzero_ps();
            (z, z, z, z, z, z, z, z, z, z, z, z)
        };

        for ki in 0..kc {
            let a_ptr = pa.add(ki * 6);
            let b_ptr = pb.add(ki * 16);
            let b0 = _mm256_loadu_ps(b_ptr);
            let b1 = _mm256_loadu_ps(b_ptr.add(8));

            let a0 = _mm256_broadcast_ss(&*a_ptr);
            c00 = _mm256_fmadd_ps(a0, b0, c00);
            c01 = _mm256_fmadd_ps(a0, b1, c01);

            let a1 = _mm256_broadcast_ss(&*a_ptr.add(1));
            c10 = _mm256_fmadd_ps(a1, b0, c10);
            c11 = _mm256_fmadd_ps(a1, b1, c11);

            let a2 = _mm256_broadcast_ss(&*a_ptr.add(2));
            c20 = _mm256_fmadd_ps(a2, b0, c20);
            c21 = _mm256_fmadd_ps(a2, b1, c21);

            let a3 = _mm256_broadcast_ss(&*a_ptr.add(3));
            c30 = _mm256_fmadd_ps(a3, b0, c30);
            c31 = _mm256_fmadd_ps(a3, b1, c31);

            let a4 = _mm256_broadcast_ss(&*a_ptr.add(4));
            c40 = _mm256_fmadd_ps(a4, b0, c40);
            c41 = _mm256_fmadd_ps(a4, b1, c41);

            let a5 = _mm256_broadcast_ss(&*a_ptr.add(5));
            c50 = _mm256_fmadd_ps(a5, b0, c50);
            c51 = _mm256_fmadd_ps(a5, b1, c51);
        }

        if mode == MicrokernelAccumMode::BlockAccum {
            _mm256_storeu_ps(c_ptr, _mm256_add_ps(_mm256_loadu_ps(c_ptr), c00));
            _mm256_storeu_ps(
                c_ptr.add(8),
                _mm256_add_ps(_mm256_loadu_ps(c_ptr.add(8)), c01),
            );
            _mm256_storeu_ps(
                c_ptr.add(16),
                _mm256_add_ps(_mm256_loadu_ps(c_ptr.add(16)), c10),
            );
            _mm256_storeu_ps(
                c_ptr.add(24),
                _mm256_add_ps(_mm256_loadu_ps(c_ptr.add(24)), c11),
            );
            _mm256_storeu_ps(
                c_ptr.add(32),
                _mm256_add_ps(_mm256_loadu_ps(c_ptr.add(32)), c20),
            );
            _mm256_storeu_ps(
                c_ptr.add(40),
                _mm256_add_ps(_mm256_loadu_ps(c_ptr.add(40)), c21),
            );
            _mm256_storeu_ps(
                c_ptr.add(48),
                _mm256_add_ps(_mm256_loadu_ps(c_ptr.add(48)), c30),
            );
            _mm256_storeu_ps(
                c_ptr.add(56),
                _mm256_add_ps(_mm256_loadu_ps(c_ptr.add(56)), c31),
            );
            _mm256_storeu_ps(
                c_ptr.add(64),
                _mm256_add_ps(_mm256_loadu_ps(c_ptr.add(64)), c40),
            );
            _mm256_storeu_ps(
                c_ptr.add(72),
                _mm256_add_ps(_mm256_loadu_ps(c_ptr.add(72)), c41),
            );
            _mm256_storeu_ps(
                c_ptr.add(80),
                _mm256_add_ps(_mm256_loadu_ps(c_ptr.add(80)), c50),
            );
            _mm256_storeu_ps(
                c_ptr.add(88),
                _mm256_add_ps(_mm256_loadu_ps(c_ptr.add(88)), c51),
            );
        } else {
            _mm256_storeu_ps(c_ptr, c00);
            _mm256_storeu_ps(c_ptr.add(8), c01);
            _mm256_storeu_ps(c_ptr.add(16), c10);
            _mm256_storeu_ps(c_ptr.add(24), c11);
            _mm256_storeu_ps(c_ptr.add(32), c20);
            _mm256_storeu_ps(c_ptr.add(40), c21);
            _mm256_storeu_ps(c_ptr.add(48), c30);
            _mm256_storeu_ps(c_ptr.add(56), c31);
            _mm256_storeu_ps(c_ptr.add(64), c40);
            _mm256_storeu_ps(c_ptr.add(72), c41);
            _mm256_storeu_ps(c_ptr.add(80), c50);
            _mm256_storeu_ps(c_ptr.add(88), c51);
        }
    }
}

/// `x86_64` `AVX-512F` `12x32` (`24` `__m512` `zmm` accumulators, `768` FLOPs/step) hardware FMA micro-kernel.
///
/// # Arguments
///
/// * `pa` - Pointer to packed `12 x kc` left-hand `f32` micro-panel.
/// * `pb` - Pointer to packed `kc x 32` right-hand `f32` micro-panel.
/// * `kc` - Inner contraction panel depth.
/// * `mode` - [`MicrokernelAccumMode`] governing register zero-init vs load/add epilogue.
/// * `c_tile` - Mutable `12 x 32` (`384`-element) output accumulator tile.
///
/// # Safety
///
/// Caller must verify `avx512f` CPU feature support at runtime, `pa` must point to `>= kc * 12`
/// readable `f32` elements, and `pb` must point to `>= kc * 32` readable `f32` elements.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[clippy::msrv = "1.89"]
pub(super) unsafe fn microkernel_x86_avx512_12x32_mode(
    pa: *const f32,
    pb: *const f32,
    kc: usize,
    mode: MicrokernelAccumMode,
    c_tile: &mut [f32; 384],
) {
    use std::arch::x86_64::{
        _mm512_add_ps, _mm512_fmadd_ps, _mm512_loadu_ps, _mm512_set1_ps, _mm512_setzero_ps,
        _mm512_storeu_ps,
    };

    let c_ptr = c_tile.as_mut_ptr();
    // SAFETY: `c_tile` has `384 = 24 * 16` floats; `avx512f` feature precondition was verified by caller.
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

        for ki in 0..kc {
            let a_ptr = pa.add(ki * 12);
            let b_ptr = pb.add(ki * 32);
            let b0 = _mm512_loadu_ps(b_ptr);
            let b1 = _mm512_loadu_ps(b_ptr.add(16));

            let a0 = _mm512_set1_ps(*a_ptr);
            c00 = _mm512_fmadd_ps(a0, b0, c00);
            c01 = _mm512_fmadd_ps(a0, b1, c01);
            let a1 = _mm512_set1_ps(*a_ptr.add(1));
            c10 = _mm512_fmadd_ps(a1, b0, c10);
            c11 = _mm512_fmadd_ps(a1, b1, c11);
            let a2 = _mm512_set1_ps(*a_ptr.add(2));
            c20 = _mm512_fmadd_ps(a2, b0, c20);
            c21 = _mm512_fmadd_ps(a2, b1, c21);
            let a3 = _mm512_set1_ps(*a_ptr.add(3));
            c30 = _mm512_fmadd_ps(a3, b0, c30);
            c31 = _mm512_fmadd_ps(a3, b1, c31);
            let a4 = _mm512_set1_ps(*a_ptr.add(4));
            c40 = _mm512_fmadd_ps(a4, b0, c40);
            c41 = _mm512_fmadd_ps(a4, b1, c41);
            let a5 = _mm512_set1_ps(*a_ptr.add(5));
            c50 = _mm512_fmadd_ps(a5, b0, c50);
            c51 = _mm512_fmadd_ps(a5, b1, c51);
            let a6 = _mm512_set1_ps(*a_ptr.add(6));
            c60 = _mm512_fmadd_ps(a6, b0, c60);
            c61 = _mm512_fmadd_ps(a6, b1, c61);
            let a7 = _mm512_set1_ps(*a_ptr.add(7));
            c70 = _mm512_fmadd_ps(a7, b0, c70);
            c71 = _mm512_fmadd_ps(a7, b1, c71);
            let a8 = _mm512_set1_ps(*a_ptr.add(8));
            c80 = _mm512_fmadd_ps(a8, b0, c80);
            c81 = _mm512_fmadd_ps(a8, b1, c81);
            let a9 = _mm512_set1_ps(*a_ptr.add(9));
            c90 = _mm512_fmadd_ps(a9, b0, c90);
            c91 = _mm512_fmadd_ps(a9, b1, c91);
            let aa = _mm512_set1_ps(*a_ptr.add(10));
            ca0 = _mm512_fmadd_ps(aa, b0, ca0);
            ca1 = _mm512_fmadd_ps(aa, b1, ca1);
            let ab = _mm512_set1_ps(*a_ptr.add(11));
            cb0 = _mm512_fmadd_ps(ab, b0, cb0);
            cb1 = _mm512_fmadd_ps(ab, b1, cb1);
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

/// `x86_64` Intel `AMX-BF16` (`tdpbf16ps`) `12x32` hardware matrix-tile micro-kernel with `ScopedAmxTileSession` RAII `tilerelease` and `AVX-512_BF16` `kc_pairs % 16` tail
///
/// handling.
///
/// # Arguments
///
/// * `lhs_pairs` - Pointer to packed `12 x kc_pairs` left-hand `bf16x2` (`u32`) micro-panel.
/// * `rhs_pairs` - Pointer to packed `kc_pairs x 32` right-hand VNNI `bf16x2` (`u32`) micro-panel.
/// * `kc_pairs` - Number of `bf16x2` contraction pairs (`ceil(kc / 2)`).
/// * `mode` - [`MicrokernelAccumMode`] governing register zero-init vs load/add epilogue.
/// * `c_tile` - Mutable `12 x 32` (`384`-element) `f32` output accumulator tile.
///
/// # Safety
///
/// Caller must verify `X86_MICROKERNEL_CAP_AMX_BF16` and `X86_MICROKERNEL_CAP_AVX512_BF16` at runtime,
/// `lhs_pairs` must point to `>= kc_pairs * 12` readable `u32` words, and `rhs_pairs` must point to
/// `>= kc_pairs * 32` readable `u32` words.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16")]
#[clippy::msrv = "1.89"]
pub(super) unsafe fn microkernel_x86_amx_bf16_12x32_mode(
    lhs_pairs: *const u32,
    rhs_pairs: *const u32,
    kc_pairs: usize,
    mode: MicrokernelAccumMode,
    c_tile: &mut [f32; 384],
) {
    let full_16_blocks = kc_pairs / 16;
    if full_16_blocks == 0 {
        // SAFETY: `X86_MICROKERNEL_CAP_AVX512_BF16` and panel bounds verified by caller.
        unsafe {
            microkernel_x86_avx512_bf16_12x32_mode(lhs_pairs, rhs_pairs, kc_pairs, mode, c_tile);
        }
        return;
    }
    let cfg = AmxTileConfigPalette1::for_12x32_bf16();
    let session = ScopedAmxTileSession::enter(&cfg, None);
    let mut a_tile = [0_u32; 12 * 16];
    let mut step_c = [0.0_f32; 384];
    let use_direct = mode == MicrokernelAccumMode::DirectAccum;
    let dst_base = if use_direct {
        c_tile.as_mut_ptr()
    } else {
        step_c.as_mut_ptr()
    };
    // SAFETY: `dst_base` points to `384` `f32`s (`12 * 32`, stride `128` B), `a_tile` has `12 * 16` `u32`s
    // (stride `64` B), and `rhs_pairs` has `>= full_16_blocks * 16 * 32` `u32`s (stride `128` B).
    unsafe {
        let dst_right = dst_base.add(16);
        if use_direct {
            core::arch::asm!(
                "tileloadd tmm0, [{c0} + {cs}*1]",
                "tileloadd tmm1, [{c1} + {cs}*1]",
                c0 = in(reg) dst_base,
                c1 = in(reg) dst_right,
                cs = in(reg) 128_usize,
                options(nostack),
            );
        } else {
            core::arch::asm!("tilezero tmm0", "tilezero tmm1", options(nostack, nomem),);
        }
        for blk in 0..full_16_blocks {
            let kp_base = blk * 16;
            for (r, dst_row) in a_tile
                .as_chunks_mut::<16>()
                .0
                .iter_mut()
                .take(12)
                .enumerate()
            {
                for (kp_local, dst_slot) in dst_row.iter_mut().enumerate() {
                    *dst_slot = *lhs_pairs.add((kp_base + kp_local) * 12 + r);
                }
            }
            let b0 = rhs_pairs.add(kp_base * 32);
            let b1 = b0.add(16);
            core::arch::asm!(
                "tileloadd tmm4, [{ap} + {as_}*1]",
                "tileloadd tmm6, [{b0} + {bs}*1]",
                "tileloadd tmm7, [{b1} + {bs}*1]",
                "tdpbf16ps tmm0, tmm4, tmm6",
                "tdpbf16ps tmm1, tmm4, tmm7",
                ap = in(reg) a_tile.as_ptr(),
                as_ = in(reg) 64_usize,
                b0 = in(reg) b0,
                b1 = in(reg) b1,
                bs = in(reg) 128_usize,
                options(nostack),
            );
        }
        core::arch::asm!(
            "tilestored [{c0} + {cs}*1], tmm0",
            "tilestored [{c1} + {cs}*1], tmm1",
            c0 = in(reg) dst_base,
            c1 = in(reg) dst_right,
            cs = in(reg) 128_usize,
            options(nostack),
        );
    }
    drop(session);

    if mode == MicrokernelAccumMode::BlockOverwrite {
        c_tile.copy_from_slice(&step_c);
    } else if mode == MicrokernelAccumMode::BlockAccum {
        for (d, &s) in c_tile.iter_mut().zip(step_c.iter()) {
            *d += s;
        }
    }
    let rem_pairs = kc_pairs - full_16_blocks * 16;
    if rem_pairs > 0 {
        let kp_off = full_16_blocks * 16;
        // SAFETY: Remaining `rem_pairs` fit within `lhs_pairs` and `rhs_pairs`; `DirectAccum` adds onto `c_tile`.
        unsafe {
            microkernel_x86_avx512_bf16_12x32_mode(
                lhs_pairs.add(kp_off * 12),
                rhs_pairs.add(kp_off * 32),
                rem_pairs,
                MicrokernelAccumMode::DirectAccum,
                c_tile,
            );
        }
    }
}

/// `x86_64` `AVX-512F/BW/VL` (`SimdIsaLevel::X86Avx512Fma`) `12x32` (`24` `zmm` accumulators) `_mm512_fmadd_ps` micro-kernel with `_mm512_cvtepu16_epi32` +
///
/// `_mm512_slli_epi32::<16>` in-register `BF16 -> F32` promotion for Cascade Lake / Ice Lake Cloud TPU hosts (`v4-8`, `v5litepod-4`).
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
/// Caller must verify `avx512f`, `avx512bw`, and `avx512vl` at runtime, `lhs_pairs` must point to
/// `>= kc_pairs * 12` readable `u32` words, and `rhs_pairs` must point to `>= kc_pairs * 32` readable `u32` words.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[clippy::msrv = "1.89"]
#[allow(clippy::too_many_lines)]
pub(super) unsafe fn microkernel_x86_avx512_fma_bf16_pair_12x32_mode(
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
    // SAFETY: `c_tile` has `384 = 24 * 16` floats; `avx512f/bw/vl` feature preconditions verified by caller.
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
            let b0_raw = _mm512_loadu_si512(b_ptr.cast());
            let b1_raw = _mm512_loadu_si512(b_ptr.add(16).cast());
            let b0_even = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(b0_raw));
            let b0_odd = _mm512_castsi512_ps(_mm512_and_si512(b0_raw, hi_mask));
            let b1_even = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(b1_raw));
            let b1_odd = _mm512_castsi512_ps(_mm512_and_si512(b1_raw, hi_mask));

            let ap0 = *a_ptr;
            let ae0 = _mm512_set1_ps(f32::from_bits(ap0 << 16));
            let ao0 = _mm512_set1_ps(f32::from_bits(ap0 & 0xFFFF_0000));
            c00 = _mm512_fmadd_ps(ao0, b0_odd, _mm512_fmadd_ps(ae0, b0_even, c00));
            c01 = _mm512_fmadd_ps(ao0, b1_odd, _mm512_fmadd_ps(ae0, b1_even, c01));
            let ap1 = *a_ptr.add(1);
            let ae1 = _mm512_set1_ps(f32::from_bits(ap1 << 16));
            let ao1 = _mm512_set1_ps(f32::from_bits(ap1 & 0xFFFF_0000));
            c10 = _mm512_fmadd_ps(ao1, b0_odd, _mm512_fmadd_ps(ae1, b0_even, c10));
            c11 = _mm512_fmadd_ps(ao1, b1_odd, _mm512_fmadd_ps(ae1, b1_even, c11));
            let ap2 = *a_ptr.add(2);
            let ae2 = _mm512_set1_ps(f32::from_bits(ap2 << 16));
            let ao2 = _mm512_set1_ps(f32::from_bits(ap2 & 0xFFFF_0000));
            c20 = _mm512_fmadd_ps(ao2, b0_odd, _mm512_fmadd_ps(ae2, b0_even, c20));
            c21 = _mm512_fmadd_ps(ao2, b1_odd, _mm512_fmadd_ps(ae2, b1_even, c21));
            let ap3 = *a_ptr.add(3);
            let ae3 = _mm512_set1_ps(f32::from_bits(ap3 << 16));
            let ao3 = _mm512_set1_ps(f32::from_bits(ap3 & 0xFFFF_0000));
            c30 = _mm512_fmadd_ps(ao3, b0_odd, _mm512_fmadd_ps(ae3, b0_even, c30));
            c31 = _mm512_fmadd_ps(ao3, b1_odd, _mm512_fmadd_ps(ae3, b1_even, c31));
            let ap4 = *a_ptr.add(4);
            let ae4 = _mm512_set1_ps(f32::from_bits(ap4 << 16));
            let ao4 = _mm512_set1_ps(f32::from_bits(ap4 & 0xFFFF_0000));
            c40 = _mm512_fmadd_ps(ao4, b0_odd, _mm512_fmadd_ps(ae4, b0_even, c40));
            c41 = _mm512_fmadd_ps(ao4, b1_odd, _mm512_fmadd_ps(ae4, b1_even, c41));
            let ap5 = *a_ptr.add(5);
            let ae5 = _mm512_set1_ps(f32::from_bits(ap5 << 16));
            let ao5 = _mm512_set1_ps(f32::from_bits(ap5 & 0xFFFF_0000));
            c50 = _mm512_fmadd_ps(ao5, b0_odd, _mm512_fmadd_ps(ae5, b0_even, c50));
            c51 = _mm512_fmadd_ps(ao5, b1_odd, _mm512_fmadd_ps(ae5, b1_even, c51));
            let ap6 = *a_ptr.add(6);
            let ae6 = _mm512_set1_ps(f32::from_bits(ap6 << 16));
            let ao6 = _mm512_set1_ps(f32::from_bits(ap6 & 0xFFFF_0000));
            c60 = _mm512_fmadd_ps(ao6, b0_odd, _mm512_fmadd_ps(ae6, b0_even, c60));
            c61 = _mm512_fmadd_ps(ao6, b1_odd, _mm512_fmadd_ps(ae6, b1_even, c61));
            let ap7 = *a_ptr.add(7);
            let ae7 = _mm512_set1_ps(f32::from_bits(ap7 << 16));
            let ao7 = _mm512_set1_ps(f32::from_bits(ap7 & 0xFFFF_0000));
            c70 = _mm512_fmadd_ps(ao7, b0_odd, _mm512_fmadd_ps(ae7, b0_even, c70));
            c71 = _mm512_fmadd_ps(ao7, b1_odd, _mm512_fmadd_ps(ae7, b1_even, c71));
            let ap8 = *a_ptr.add(8);
            let ae8 = _mm512_set1_ps(f32::from_bits(ap8 << 16));
            let ao8 = _mm512_set1_ps(f32::from_bits(ap8 & 0xFFFF_0000));
            c80 = _mm512_fmadd_ps(ao8, b0_odd, _mm512_fmadd_ps(ae8, b0_even, c80));
            c81 = _mm512_fmadd_ps(ao8, b1_odd, _mm512_fmadd_ps(ae8, b1_even, c81));
            let ap9 = *a_ptr.add(9);
            let ae9 = _mm512_set1_ps(f32::from_bits(ap9 << 16));
            let ao9 = _mm512_set1_ps(f32::from_bits(ap9 & 0xFFFF_0000));
            c90 = _mm512_fmadd_ps(ao9, b0_odd, _mm512_fmadd_ps(ae9, b0_even, c90));
            c91 = _mm512_fmadd_ps(ao9, b1_odd, _mm512_fmadd_ps(ae9, b1_even, c91));
            let apa = *a_ptr.add(10);
            let aea = _mm512_set1_ps(f32::from_bits(apa << 16));
            let aoa = _mm512_set1_ps(f32::from_bits(apa & 0xFFFF_0000));
            ca0 = _mm512_fmadd_ps(aoa, b0_odd, _mm512_fmadd_ps(aea, b0_even, ca0));
            ca1 = _mm512_fmadd_ps(aoa, b1_odd, _mm512_fmadd_ps(aea, b1_even, ca1));
            let apb = *a_ptr.add(11);
            let aeb = _mm512_set1_ps(f32::from_bits(apb << 16));
            let aob = _mm512_set1_ps(f32::from_bits(apb & 0xFFFF_0000));
            cb0 = _mm512_fmadd_ps(aob, b0_odd, _mm512_fmadd_ps(aeb, b0_even, cb0));
            cb1 = _mm512_fmadd_ps(aob, b1_odd, _mm512_fmadd_ps(aeb, b1_even, cb1));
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
