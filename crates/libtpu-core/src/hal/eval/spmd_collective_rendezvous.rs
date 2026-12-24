//! `ThreeFry2x32`, `Philox4x32-10`, transcendental math, and scalar unary/binary evaluators.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

impl SimulatedTpuHal {
    /// Evaluates a general `N x N` lower-triangular Cholesky decomposition (`A = L * L^T`)
    /// or elementwise square root for non-square buffers.
    ///
    /// # Arguments
    ///
    /// * `vals` - Unpacked input matrix elements.
    pub(crate) fn eval_cholesky(vals: &[f64]) -> Vec<f64> {
        let len = vals.len();
        let mut n = 2_usize;
        while n.saturating_mul(n) < len {
            n += 1;
        }
        if n.saturating_mul(n) == len {
            let mut l_mat = vec![0.0_f64; len];
            for i in 0..n {
                for j in 0..=i {
                    let mut sum = 0.0_f64;
                    for k in 0..j {
                        let lik = l_mat.get(i * n + k).copied().unwrap_or(0.0);
                        let ljk = l_mat.get(j * n + k).copied().unwrap_or(0.0);
                        sum = lik.mul_add(ljk, sum);
                    }
                    let a_ij = vals.get(i * n + j).copied().unwrap_or(0.0);
                    let val = if i == j {
                        (a_ij - sum).max(1e-12).sqrt()
                    } else {
                        let l_jj = l_mat.get(j * n + j).copied().unwrap_or(1.0).max(1e-12);
                        (a_ij - sum) / l_jj
                    };
                    l_mat
                        .get_mut(i * n + j)
                        .into_iter()
                        .for_each(|slot| *slot = val);
                }
            }
            l_mat
        } else {
            vals.iter().map(|&v| v.max(0.0).sqrt()).collect()
        }
    }

    /// Evaluates a real-part Discrete Fourier Transform projection (`X[k] = sum_n x[n] cos(2*pi*k*n/N)`).
    ///
    /// # Arguments
    ///
    /// * `vals` - Unpacked time-domain signal elements.
    #[allow(clippy::cast_precision_loss)]
    pub(super) fn eval_fft(vals: &[f64]) -> Vec<f64> {
        let n_f = vals.len().max(1) as f64;
        (0..vals.len())
            .map(|k| {
                vals.iter()
                    .enumerate()
                    .map(|(n, &x)| {
                        let angle = -2.0 * std::f64::consts::PI * (k as f64) * (n as f64) / n_f;
                        x * angle.cos()
                    })
                    .sum()
            })
            .collect()
    }

    /// Evaluates full complex 1D/ND `FFT`, `IFFT`, `RFFT`, or `IRFFT` using `num_complex::Complex64`.
    ///
    /// # Arguments
    ///
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `vals` - Unpacked input scalars (interleaved `[re, im]` for `C64`/`C128` or real scalars for `F32`/`F64`).
    /// * `fft_type` - Mode string (`"FFT"`, `"IFFT"`, `"RFFT"`, or `"IRFFT"`).
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn eval_fft_with_mode(elem_type: ElementType, vals: &[f64], fft_type: &str) -> Vec<u8> {
        let is_inverse =
            fft_type.eq_ignore_ascii_case("IFFT") || fft_type.eq_ignore_ascii_case("IRFFT");
        if matches!(elem_type, ElementType::C64 | ElementType::C128) {
            let complex_in: Vec<num_complex::Complex64> = vals
                .chunks_exact(2)
                .map(|c| {
                    num_complex::Complex64::new(
                        c.first().copied().unwrap_or(0.0),
                        c.get(1).copied().unwrap_or(0.0),
                    )
                })
                .collect();
            let n = complex_in.len().max(1);
            let n_f = n as f64;
            let sign = if is_inverse { 1.0 } else { -1.0 };
            let scale = if is_inverse { 1.0 / n_f } else { 1.0 };
            let mut out_interleaved = Vec::with_capacity(n * 2);
            for k in 0..n {
                let mut sum = num_complex::Complex64::new(0.0, 0.0);
                for (t, &x_t) in complex_in.iter().enumerate() {
                    let theta = sign * 2.0 * std::f64::consts::PI * (k as f64) * (t as f64) / n_f;
                    let twiddle = num_complex::Complex64::new(theta.cos(), theta.sin());
                    sum += x_t * twiddle;
                }
                sum *= scale;
                out_interleaved.push(sum.re);
                out_interleaved.push(sum.im);
            }
            return elem_type.pack_from_f64_slice(&out_interleaved);
        }
        let mut real_dft = Self::eval_fft(vals);
        if is_inverse {
            let scale = 1.0 / (vals.len().max(1) as f64);
            for v in &mut real_dft {
                *v *= scale;
            }
        }
        elem_type.pack_from_f64_slice(&real_dft)
    }

    /// Official XLA 20-round **Threefry2x32** counter-based bijection (`threefry2x32`).
    ///
    /// Uses the canonical Skein/Threefry rotation constants `[[13, 15, 26, 6], [17, 29, 16, 24]]`
    /// and key-schedule parity constant `0x1BD1_1BDA`.
    ///
    /// # Arguments
    ///
    /// * `key` - 2x32-bit key words `[k0, k1]`.
    /// * `counter` - 2x32-bit counter words `[c0, c1]`.
    #[must_use]
    #[allow(clippy::manual_is_multiple_of)]
    pub const fn threefry2x32(key: [u32; 2], counter: [u32; 2]) -> [u32; 2] {
        let ks2 = key[0] ^ key[1] ^ 0x1BD1_1BDA_u32;
        let ks = [key[0], key[1], ks2];
        let mut x0 = counter[0].wrapping_add(ks[0]);
        let mut x1 = counter[1].wrapping_add(ks[1]);

        let mut round = 0_usize;
        while round < 20 {
            let rot = match ((round / 4) & 1, round & 3) {
                (0, 0) => 13,
                (0, 1) => 15,
                (0, 2) => 26,
                (0, _) => 6,
                (_, 0) => 17,
                (_, 1) => 29,
                (_, 2) => 16,
                _ => 24,
            };
            x0 = x0.wrapping_add(x1);
            x1 = x1.rotate_left(rot) ^ x0;
            if (round + 1) % 4 == 0 {
                let inj = (round + 1) / 4;
                let ks_a = match inj % 3 {
                    0 => ks[0],
                    1 => ks[1],
                    _ => ks[2],
                };
                let ks_b = match (inj + 1) % 3 {
                    0 => ks[0],
                    1 => ks[1],
                    _ => ks[2],
                };
                x0 = x0.wrapping_add(ks_a);
                #[allow(clippy::cast_possible_truncation)]
                let inj_u32 = inj as u32;
                x1 = x1.wrapping_add(ks_b).wrapping_add(inj_u32);
            }
            round += 1;
        }
        [x0, x1]
    }

    /// Official XLA 10-round **Philox4x32-10** counter-based PRNG bijection (`philox4x32_10`).
    ///
    /// # Arguments
    ///
    /// * `key` - 2x32-bit key words `[k0, k1]`.
    /// * `counter` - 4x32-bit counter words `[c0, c1, c2, c3]`.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub const fn philox4x32_10(key: [u32; 2], mut counter: [u32; 4]) -> [u32; 4] {
        const M0: u64 = 0xD251_1F53;
        const M1: u64 = 0xCD9E_8D57;
        const W0: u32 = 0x9E37_79B9;
        const W1: u32 = 0xBB67_AE85;
        let mut k0 = key[0];
        let mut k1 = key[1];
        let mut round = 0_usize;
        while round < 10 {
            let p0 = (counter[0] as u64).wrapping_mul(M0);
            let p1 = (counter[2] as u64).wrapping_mul(M1);
            let hi0 = (p0 >> 32) as u32;
            let lo0 = p0 as u32;
            let hi1 = (p1 >> 32) as u32;
            let lo1 = p1 as u32;
            counter = [hi1 ^ counter[1] ^ k0, lo1, hi0 ^ counter[3] ^ k1, lo0];
            k0 = k0.wrapping_add(W0);
            k1 = k1.wrapping_add(W1);
            round += 1;
        }
        counter
    }

    /// Evaluates 8 parallel lanes of the 20-round **Threefry2x32** counter-based bijection (`threefry2x32_8lanes`) over `[u32; 8]` register arrays for LLVM `NEON`
    ///
    /// (`uint32x4_t` x2) and `AVX2` (`_mm256_epi32`) autovectorization.
    ///
    /// # Arguments
    ///
    /// * `key` - 2x32-bit key words `[k0, k1]`.
    /// * `c0` - 8 lanes of first 32-bit counter words.
    /// * `c1` - 8 lanes of second 32-bit counter words.
    #[must_use]
    #[inline]
    pub fn threefry2x32_8lanes(key: [u32; 2], c0: [u32; 8], c1: [u32; 8]) -> ([u32; 8], [u32; 8]) {
        const ROTS: [[u32; 4]; 2] = [[13, 15, 26, 6], [17, 29, 16, 24]];
        let ks = [key[0], key[1], key[0] ^ key[1] ^ 0x1BD1_1BDA_u32];
        let mut x0 = [0_u32; 8];
        let mut x1 = [0_u32; 8];
        for (((d0, &s0), d1), &s1) in x0.iter_mut().zip(&c0).zip(x1.iter_mut()).zip(&c1) {
            *d0 = s0.wrapping_add(ks[0]);
            *d1 = s1.wrapping_add(ks[1]);
        }
        for step in 0..5_usize {
            let rot_block = ROTS.get(step & 1).copied().unwrap_or([13, 15, 26, 6]);
            for &rot in &rot_block {
                for (a, b) in x0.iter_mut().zip(x1.iter_mut()) {
                    *a = a.wrapping_add(*b);
                    *b = b.rotate_left(rot) ^ *a;
                }
            }
            let inj = step + 1;
            let ka = ks.get(inj % 3).copied().unwrap_or(0);
            #[allow(clippy::cast_possible_truncation)]
            let kb = ks
                .get((inj + 1) % 3)
                .copied()
                .unwrap_or(0)
                .wrapping_add(inj as u32);
            for (a, b) in x0.iter_mut().zip(x1.iter_mut()) {
                *a = a.wrapping_add(ka);
                *b = b.wrapping_add(kb);
            }
        }
        (x0, x1)
    }

    /// Minimum output element count (`16,384`, i.e., `8,192` counter pairs) before sharding
    /// Threefry `2x32` streams across [`super::global_gemm_worker_pool`] worker threads.
    pub(super) const THREEFRY_PARALLEL_ELEM_THRESHOLD: usize = 16_384;

    /// Zero-intermediate-allocation lane-vectorized `Threefry2x32` kernel (`eval_threefry2x32_lanes_u32`) operating directly on `&[u32]` counter slices and `&mut [u32]` output
    ///
    /// slices in `[u32; 8]` chunks, partitioning across [`super::global_gemm_worker_pool`] when `2 * n >= 65,536`.
    ///
    /// # Arguments
    ///
    /// * `key` - 2x32-bit key words `[k0, k1]`.
    /// * `c0` - Input slice of first 32-bit counter words.
    /// * `c1` - Input slice of second 32-bit counter words.
    /// * `out_y0` - Output slice receiving first 32-bit PRNG words (`y0`).
    /// * `out_y1` - Output slice receiving second 32-bit PRNG words (`y1`).
    pub fn eval_threefry2x32_lanes_u32(
        key: [u32; 2],
        c0: &[u32],
        c1: &[u32],
        out_y0: &mut [u32],
        out_y1: &mut [u32],
    ) {
        let n = c0.len().min(c1.len()).min(out_y0.len()).min(out_y1.len());
        let blocks8 = n / 8;
        if n.saturating_mul(2) >= Self::THREEFRY_PARALLEL_ELEM_THRESHOLD {
            let y0_addr = out_y0.as_mut_ptr() as usize;
            let y1_addr = out_y1.as_mut_ptr() as usize;
            global_gemm_worker_pool().execute_parallel_items(blocks8, 512, |blk_start, blk_cnt| {
                for blk in blk_start..blk_start.saturating_add(blk_cnt) {
                    let base = blk * 8;
                    let mut in0 = [0_u32; 8];
                    let mut in1 = [0_u32; 8];
                    in0.copy_from_slice(c0.get(base..base + 8).unwrap_or(&[0_u32; 8]));
                    in1.copy_from_slice(c1.get(base..base + 8).unwrap_or(&[0_u32; 8]));
                    let (y0, y1) = Self::threefry2x32_8lanes(key, in0, in1);
                    // SAFETY: Each `blk` owns a strictly disjoint 8-word range `[base .. base + 8)`
                    // inside `out_y0` and `out_y1` (`base + 8 <= n`).
                    unsafe {
                        std::slice::from_raw_parts_mut((y0_addr as *mut u32).add(base), 8)
                            .copy_from_slice(&y0);
                        std::slice::from_raw_parts_mut((y1_addr as *mut u32).add(base), 8)
                            .copy_from_slice(&y1);
                    }
                }
            });
        } else {
            for blk in 0..blocks8 {
                let base = blk * 8;
                let mut in0 = [0_u32; 8];
                let mut in1 = [0_u32; 8];
                in0.copy_from_slice(c0.get(base..base + 8).unwrap_or(&[0_u32; 8]));
                in1.copy_from_slice(c1.get(base..base + 8).unwrap_or(&[0_u32; 8]));
                let (y0, y1) = Self::threefry2x32_8lanes(key, in0, in1);
                out_y0
                    .get_mut(base..base + 8)
                    .unwrap_or(&mut [])
                    .copy_from_slice(&y0);
                out_y1
                    .get_mut(base..base + 8)
                    .unwrap_or(&mut [])
                    .copy_from_slice(&y1);
            }
        }
        for base in (blocks8 * 8)..n {
            let v0 = c0.get(base).copied().unwrap_or(0);
            let v1 = c1.get(base).copied().unwrap_or(0);
            let [r0, r1] = Self::threefry2x32(key, [v0, v1]);
            for d0 in out_y0.iter_mut().skip(base).take(1) {
                *d0 = r0;
            }
            for d1 in out_y1.iter_mut().skip(base).take(1) {
                *d1 = r1;
            }
        }
    }

    /// Evaluates JAX's planar or `jax_threefry_partitionable` `iota` Threefry `2x32` stream
    /// directly into `out[0..output_elems]`.
    ///
    /// # Arguments
    ///
    /// * `key` - 2x32-bit key words `[k0, k1]`.
    /// * `half_lanes` - Number of `(c0, c1)` counter pairs `M`.
    /// * `output_elems` - Logical output element count `N`.
    /// * `partitionable_xor` - True for `jax_threefry_partitionable` (`XorBytes` stream).
    /// * `out` - Destination `u32` slice of length `>= output_elems`.
    #[inline]
    pub fn eval_threefry2x32_stream_u32(
        key: [u32; 2],
        half_lanes: usize,
        output_elems: usize,
        partitionable_xor: bool,
        out: &mut [u32],
    ) {
        emulator::threefry2x32_stream_u32_with_isa(
            key,
            half_lanes,
            output_elems,
            out,
            None,
            partitionable_xor,
        );
    }

    /// Evaluates `jax.random.split(key, num_keys)` into `2 * num_keys` `u32` words under either legacy planar `[y0.., y1..]` or `jax_threefry_partitionable` interleaved
    ///
    /// `[[y0_i, y1_i], ...]` layout.
    ///
    /// # Arguments
    ///
    /// * `key` - 2x32-bit key words `[k0, k1]`.
    /// * `num_keys` - Number of split keys `K`.
    /// * `partitionable_xor` - True for `jax_threefry_partitionable` (`Concatenate(..., dim=1)`).
    /// * `out` - Destination `u32` slice of length `>= 2 * num_keys`.
    #[allow(clippy::cast_possible_truncation)]
    pub fn eval_threefry2x32_key_split_u32(
        key: [u32; 2],
        num_keys: usize,
        partitionable_xor: bool,
        out: &mut [u32],
    ) {
        if partitionable_xor {
            for (idx, pair) in out.chunks_exact_mut(2).take(num_keys).enumerate() {
                let [y0, y1] = Self::threefry2x32(key, [((idx as u64) >> 32) as u32, idx as u32]);
                pair.copy_from_slice(&[y0, y1]);
            }
        } else {
            let total = num_keys.saturating_mul(2);
            Self::eval_threefry2x32_iota_planar_u32(key, num_keys, total, out);
        }
    }

    /// Evaluates explicit `(c0, c1)` counter vectors through Threefry `2x32` in planar or `XorBytes` mode.
    ///
    /// # Arguments
    ///
    /// * `key` - 2x32-bit key words `[k0, k1]`.
    /// * `c0` - High/first counter vector.
    /// * `c1` - Low/second counter vector.
    /// * `half_lanes` - Maximum counter-pair count.
    /// * `partitionable_xor` - True to combine `y0 ^ y1` (`m` words); false for planar `[y0.., y1..]` (`2 * m` words).
    #[must_use]
    pub fn eval_threefry2x32_explicit_stream_u32(
        key: [u32; 2],
        c0: &[u32],
        c1: &[u32],
        half_lanes: usize,
        partitionable_xor: bool,
    ) -> Vec<u32> {
        let m = half_lanes.min(c0.len()).min(c1.len());
        let mut raw = vec![0_u32; m.saturating_mul(2)];
        let (y0_dst, y1_dst) = raw.split_at_mut(m);
        Self::eval_threefry2x32_lanes_u32(key, c0, c1, y0_dst, y1_dst);
        if partitionable_xor {
            for (d0, &v1) in y0_dst.iter_mut().zip(y1_dst.iter()) {
                *d0 ^= v1;
            }
            raw.truncate(m);
        }
        raw
    }

    /// Evaluates JAX's planar `iota` Threefry `2x32` stream directly into `out[0..output_elems]` without allocating intermediate counter buffers,
    ///
    /// partitioning across [`super::global_gemm_worker_pool`] when `output_elems >= 65,536`.
    ///
    /// # Arguments
    ///
    /// * `key` - 2x32-bit key words `[k0, k1]`.
    /// * `half_lanes` - Number of `(c0, c1)` counter pairs `M`.
    /// * `output_elems` - Logical output element count `N` (`<= 2 * M`).
    /// * `out` - Destination `u32` slice of length `>= output_elems`.
    #[inline]
    pub fn eval_threefry2x32_iota_planar_u32(
        key: [u32; 2],
        half_lanes: usize,
        output_elems: usize,
        out: &mut [u32],
    ) {
        Self::eval_threefry2x32_stream_u32(key, half_lanes, output_elems, false, out);
    }

    /// Evaluates fused single-pass `jax.random.uniform` over planar or `jax_threefry_partitionable`
    /// Threefry output lanes directly into `out` (`f32`).
    ///
    /// # Arguments
    ///
    /// * `key` - 2x32-bit key words `[k0, k1]`.
    /// * `half_lanes` - Number of `(c0, c1)` counter pairs `M`.
    /// * `output_elems` - Logical output element count `N`.
    /// * `mantissa_shift` - Logical right shift for IEEE-754 mantissa alignment (`9` for `f32`).
    /// * `minval` - Inclusive lower bound (`f32`).
    /// * `maxval` - Exclusive upper bound (`f32`).
    /// * `partitionable_xor` - True for `jax_threefry_partitionable` (`XorBytes` stream).
    /// * `out` - Destination `f32` slice of length `>= output_elems`.
    #[allow(clippy::cast_possible_truncation, clippy::too_many_arguments)]
    pub fn eval_threefry2x32_uniform_f32_mode(
        key: [u32; 2],
        half_lanes: usize,
        output_elems: usize,
        mantissa_shift: u32,
        minval: f32,
        maxval: f32,
        partitionable_xor: bool,
        out: &mut [f32],
    ) {
        let span = maxval - minval;
        let shift = mantissa_shift.min(31);
        #[allow(clippy::suboptimal_flops)]
        let to_uniform = |bits: u32| -> f32 {
            let u01 = f32::from_bits((bits >> shift) | 0x3F80_0000) - 1.0_f32;
            minval.max((u01 * span) + minval)
        };
        let clamped_out = output_elems.min(out.len());
        let cap_elems = if partitionable_xor {
            output_elems
        } else {
            half_lanes.saturating_mul(2)
        };
        let written_elems = clamped_out.min(cap_elems);
        // SAFETY: `f32` and `u32` share identical 4-byte size and alignment, and `clamped_out <= out.len()`.
        let out_u32 =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u32>(), clamped_out) };
        emulator::threefry2x32_stream_u32_with_isa(
            key,
            half_lanes,
            output_elems,
            out_u32,
            None,
            partitionable_xor,
        );
        if written_elems >= Self::THREEFRY_PARALLEL_ELEM_THRESHOLD {
            let out_addr = out.as_mut_ptr() as usize;
            global_gemm_worker_pool().execute_parallel_items(
                written_elems,
                16_384,
                |start, cnt| {
                    let end = start.saturating_add(cnt).min(written_elems);
                    for idx in start..end {
                        // SAFETY: Each worker owns a disjoint `[start..end)` subslice of `out[..written_elems]`.
                        unsafe {
                            let ptr = (out_addr as *mut f32).add(idx);
                            *ptr = to_uniform((*ptr).to_bits());
                        }
                    }
                },
            );
        } else {
            for slot in out.iter_mut().take(written_elems) {
                *slot = to_uniform(slot.to_bits());
            }
        }
    }

    /// Evaluates fused single-pass planar `jax.random.uniform` over Threefry output lanes directly into `out` (`f32`),
    ///
    /// partitioning across [`super::global_gemm_worker_pool`] when `output_elems >= 65,536`.
    ///
    /// # Arguments
    ///
    /// * `key` - 2x32-bit key words `[k0, k1]`.
    /// * `half_lanes` - Number of `(c0, c1)` counter pairs `M`.
    /// * `output_elems` - Logical output element count `N` (`<= 2 * M`).
    /// * `mantissa_shift` - Logical right shift for IEEE-754 mantissa alignment (`9` for `f32`).
    /// * `minval` - Inclusive lower bound (`f32`).
    /// * `maxval` - Exclusive upper bound (`f32`).
    /// * `out` - Destination `f32` slice of length `>= output_elems`.
    #[inline]
    pub fn eval_threefry2x32_uniform_f32(
        key: [u32; 2],
        half_lanes: usize,
        output_elems: usize,
        mantissa_shift: u32,
        minval: f32,
        maxval: f32,
        out: &mut [f32],
    ) {
        Self::eval_threefry2x32_uniform_f32_mode(
            key,
            half_lanes,
            output_elems,
            mantissa_shift,
            minval,
            maxval,
            false,
            out,
        );
    }

    /// Evaluates IEEE-754 single-precision inverse error function (`erf_inv`) using Mike Giles's two-region rational minimax Chebyshev polynomial (matching XLA's
    ///
    /// `EmitErfInv32` to `<= 9e-6`).
    ///
    /// # Arguments
    ///
    /// * `x` - Input scalar in `(-1.0, 1.0)`.
    #[must_use]
    #[inline]
    #[allow(clippy::cast_possible_truncation, clippy::float_cmp)]
    pub fn eval_erf_inv_f32(x: f32) -> f32 {
        let ax_f32 = x.abs();
        let ax = f64::from(ax_f32);
        if ax >= 1.0 {
            return if ax == 1.0 {
                f32::INFINITY.copysign(x)
            } else {
                f32::NAN
            };
        }
        let active_profile = active_vpu_transcendental_profile();
        let w = if active_profile == VpuTranscendentalProfile::V4V5eHardwareEup {
            let one_minus_x2 = (1.0_f32 - ax_f32) * (1.0_f32 + ax_f32);
            -f64::from(vpu_eup_rom::eval_log_with_profile_f32(
                active_profile,
                one_minus_x2,
            ))
        } else {
            -((1.0 - ax) * (1.0 + ax)).ln()
        };
        let p = if w < 5.0 {
            let t = w - 2.5;
            let mut acc = 2.810_226_36e-08_f64;
            acc = acc.mul_add(t, 3.432_739_39e-07);
            acc = acc.mul_add(t, -3.523_387_7e-06);
            acc = acc.mul_add(t, -4.391_506_54e-06);
            acc = acc.mul_add(t, 0.000_218_580_87);
            acc = acc.mul_add(t, -0.001_253_725_03);
            acc = acc.mul_add(t, -0.004_177_681_64);
            acc = acc.mul_add(t, 0.246_640_727);
            acc.mul_add(t, 1.501_409_41)
        } else {
            let t = w.sqrt() - 3.0;
            let mut acc = -0.000_200_214_257_f64;
            acc = acc.mul_add(t, 0.000_100_950_558);
            acc = acc.mul_add(t, 0.001_349_343_22);
            acc = acc.mul_add(t, -0.003_673_428_44);
            acc = acc.mul_add(t, 0.005_739_507_73);
            acc = acc.mul_add(t, -0.007_622_461_3);
            acc = acc.mul_add(t, 0.009_438_870_47);
            acc = acc.mul_add(t, 1.001_674_06);
            acc.mul_add(t, 2.832_976_82)
        };
        (p * f64::from(x)) as f32
    }

    /// Evaluates double-precision inverse error function (`erf_inv`) using Giles's rational seed refined by two Halley-Newton steps
    ///
    /// (`x_next = y - (erf(y) - x) / ((2/sqrt(pi)) * exp(-y^2))`).
    ///
    /// # Arguments
    ///
    /// * `x` - Input scalar in `(-1.0, 1.0)`.
    #[must_use]
    #[inline]
    #[allow(clippy::float_cmp)]
    pub fn eval_erf_inv_f64(x: f64) -> f64 {
        if x.is_nan() || x.abs() > 1.0 {
            return f64::NAN;
        }
        if x.abs() == 1.0 {
            return f64::INFINITY.copysign(x);
        }
        #[allow(clippy::cast_possible_truncation)]
        let mut y = f64::from(Self::eval_erf_inv_f32(x as f32));
        for _ in 0..2 {
            let err = Self::eval_erf_f64(y) - x;
            let deriv = std::f64::consts::FRAC_2_SQRT_PI * (-y * y).exp();
            if deriv > 1e-300 {
                let step = err / deriv;
                y -= step / y.mul_add(step, 1.0);
            }
        }
        y
    }

    /// Evaluates IEEE-754 double-precision Gauss error function `erf(x)` using Sun `fdlibm` /
    /// Cody (1969) multi-interval Chebyshev rational minimax polynomials (`<= 1 ULP` error).
    ///
    /// # Arguments
    ///
    /// * `x` - Input floating-point value.
    #[must_use]
    #[inline]
    pub fn eval_erf_f64(x: f64) -> f64 {
        const ERX: f64 = 8.450_629_115_104_675e-1;
        const PP0: f64 = 1.283_791_670_955_125_6e-1;
        const PP1: f64 = -3.250_421_072_470_015e-1;
        const PP2: f64 = -2.848_174_957_559_851e-2;
        const PP3: f64 = -5.770_270_296_489_442e-3;
        const PP4: f64 = -2.376_301_665_665_016_3e-5;
        const QQ1: f64 = 3.979_172_239_591_553_5e-1;
        const QQ2: f64 = 6.502_224_998_876_73e-2;
        const QQ3: f64 = 5.081_306_281_875_766e-3;
        const QQ4: f64 = 1.324_947_380_043_216_4e-4;
        const QQ5: f64 = -3.960_228_278_775_368e-6;
        if x.is_nan() {
            return x;
        }
        let ax = x.abs();
        if ax < 0.843_75 {
            if ax < 3.725_290_298_461_914e-9 {
                return x * std::f64::consts::FRAC_2_SQRT_PI;
            }
            let z = x * x;
            let r = z.mul_add(z.mul_add(z.mul_add(z.mul_add(PP4, PP3), PP2), PP1), PP0);
            let s = z.mul_add(
                z.mul_add(z.mul_add(z.mul_add(z.mul_add(QQ5, QQ4), QQ3), QQ2), QQ1),
                1.0,
            );
            return x.mul_add(r / s, x);
        }
        if ax < 1.25 {
            let pq = Self::eval_erf_mid_rational(ax - 1.0);
            let res = ERX + pq;
            return if x.is_sign_negative() { -res } else { res };
        }
        if ax >= 6.0 {
            return if x.is_sign_negative() { -1.0 } else { 1.0 };
        }
        let tail = Self::eval_erfc_pos_tail(ax);
        if x.is_sign_negative() {
            tail - 1.0
        } else {
            1.0 - tail
        }
    }

    /// Evaluates IEEE-754 double-precision complementary error function `erfc(x)` using Cody (1969) asymptotic rational tail polynomials,
    ///
    /// preserving full accuracy for `x > 4.0` without `1.0 - erf(x)` catastrophic cancellation.
    ///
    /// # Arguments
    ///
    /// * `x` - Input floating-point value.
    #[must_use]
    #[inline]
    pub fn eval_erfc_f64(x: f64) -> f64 {
        const ERX: f64 = 8.450_629_115_104_675e-1;
        if x.is_nan() {
            return x;
        }
        let ax = x.abs();
        if ax < 0.843_75 {
            return 1.0 - Self::eval_erf_f64(x);
        }
        if ax < 1.25 {
            let pq = Self::eval_erf_mid_rational(ax - 1.0);
            return if x.is_sign_negative() {
                1.0 + (ERX + pq)
            } else {
                (1.0 - ERX) - pq
            };
        }
        if ax >= 28.0 {
            return if x.is_sign_negative() { 2.0 } else { 0.0 };
        }
        let tail = Self::eval_erfc_pos_tail(ax);
        if x.is_sign_negative() {
            2.0 - tail
        } else {
            tail
        }
    }

    /// Evaluates Cody's `[0.84375, 1.25)` rational approximation `P(|x| - 1) / Q(|x| - 1)`.
    ///
    /// # Arguments
    ///
    /// * `s` - Shifted argument `|x| - 1.0`.
    #[inline]
    pub(super) fn eval_erf_mid_rational(s: f64) -> f64 {
        let p = (-2.166_375_594_868_791e-3_f64)
            .mul_add(s, 3.547_830_432_561_823_6e-2)
            .mul_add(s, -1.108_946_942_823_966_8e-1)
            .mul_add(s, 3.183_466_199_011_617_5e-1)
            .mul_add(s, -3.722_078_760_357_013e-1)
            .mul_add(s, 4.148_561_186_837_483_3e-1)
            .mul_add(s, -2.362_118_560_752_659_4e-3);
        let q = 1.198_449_984_679_910_7e-2_f64
            .mul_add(s, 1.363_708_391_202_905e-2)
            .mul_add(s, 1.261_712_198_087_616_4e-1)
            .mul_add(s, 7.182_865_441_419_627e-2)
            .mul_add(s, 5.403_979_177_021_71e-1)
            .mul_add(s, 1.064_208_804_008_442_3e-1)
            .mul_add(s, 1.0);
        p / q
    }

    /// Evaluates Cody's positive asymptotic tail `erfc(ax)` for `ax >= 1.25` using exact exponent splitting.
    ///
    /// # Arguments
    ///
    /// * `ax` - Positive magnitude `|x| >= 1.25`.
    #[inline]
    pub(super) fn eval_erfc_pos_tail(ax: f64) -> f64 {
        let s = 1.0 / (ax * ax);
        let ratio = if ax < 2.857_142_857_142_857 {
            let r = (-9.814_329_344_169_145_f64)
                .mul_add(s, -8.128_743_550_630_66e1)
                .mul_add(s, -1.846_050_929_067_110_4e2)
                .mul_add(s, -1.623_966_694_625_734_7e2)
                .mul_add(s, -6.237_533_245_032_601e1)
                .mul_add(s, -1.055_862_622_532_329_1e1)
                .mul_add(s, -6.938_585_727_071_818e-1)
                .mul_add(s, -9.864_944_034_847_148e-3);
            let q = (-6.042_441_521_485_81e-2_f64)
                .mul_add(s, 6.570_249_770_319_282)
                .mul_add(s, 1.086_350_055_417_794_4e2)
                .mul_add(s, 4.290_081_400_275_678_3e2)
                .mul_add(s, 6.453_872_717_332_679e2)
                .mul_add(s, 4.345_658_774_752_292e2)
                .mul_add(s, 1.376_577_541_435_190_4e2)
                .mul_add(s, 1.965_127_166_743_925_7e1)
                .mul_add(s, 1.0);
            r / q
        } else {
            let r = (-4.835_191_916_086_514e2_f64)
                .mul_add(s, -1.025_095_131_611_077_2e3)
                .mul_add(s, -6.375_664_433_683_896e2)
                .mul_add(s, -1.606_363_848_558_219_2e2)
                .mul_add(s, -1.775_795_491_775_475_2e1)
                .mul_add(s, -7.992_832_376_805_23e-1)
                .mul_add(s, -9.864_942_924_700_1e-3);
            let q = (-2.244_095_244_658_582e1_f64)
                .mul_add(s, 4.745_285_412_069_553_7e2)
                .mul_add(s, 2.553_050_406_433_164_4e3)
                .mul_add(s, 3.199_858_219_508_595_5e3)
                .mul_add(s, 1.536_729_586_084_437e3)
                .mul_add(s, 3.257_925_129_965_739e2)
                .mul_add(s, 3.033_806_074_348_246e1)
                .mul_add(s, 1.0);
            r / q
        };
        #[allow(clippy::cast_possible_truncation)]
        let z = f64::from(ax as f32);
        ((-z).mul_add(z, -0.5625)).exp() * ((z - ax).mul_add(z + ax, ratio)).exp() / ax
    }
}
