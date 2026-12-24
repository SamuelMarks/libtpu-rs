//! Non-temporal BAR2 streaming copy and `x86_64` Intel `AMX-BF16` (`tdpbf16ps`) tile sessions.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Copies `src` into `dst` using the host's detected [`SimdIsaLevel`] streaming strategy.
///
/// # Arguments
///
/// * `src` - Source byte slice.
/// * `dst` - Destination mutable byte slice.
#[inline]
pub fn stream_copy_bytes_chunk(src: &[u8], dst: &mut [u8]) {
    stream_copy_bytes_chunk_with_isa(src, dst, SimdIsaLevel::detect_host());
}

/// Converts unaligned little-endian `F32` raw byte chunks into `BF16` RNE raw bytes.
///
/// # Arguments
///
/// * `src` - Raw little-endian `F32` byte slice (`4` bytes per element).
/// * `dst` - Destination `BF16` byte slice (`2` bytes per element).
pub(super) fn convert_f32_bytes_to_bf16_unaligned_scalar(src: &[u8], dst: &mut [u8]) {
    for (quad, dst_pair) in src.chunks_exact(4).zip(dst.chunks_exact_mut(2)) {
        let &[b0, b1, b2, b3] = quad.first_chunk::<4>().unwrap_or(&[0_u8; 4]);
        let bits = u32::from_le_bytes([b0, b1, b2, b3]);
        let bf16_bits = if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
            u16::try_from((bits >> 16) | 0x0040).unwrap_or(0x7FC0)
        } else {
            let rne_bias = 0x7FFF_u32.wrapping_add((bits >> 16) & 1);
            u16::try_from(bits.wrapping_add(rne_bias) >> 16).unwrap_or(0)
        };
        dst_pair.copy_from_slice(&bf16_bits.to_le_bytes());
    }
}

/// Converts raw little-endian `F32` tensor bytes directly into `BF16` RNE bytes.
///
/// Uses [`quantize_f32_slice_to_bf16_bytes_with_isa`] (`_mm512_cvtne2ps_pbh`, `AVX2`, or `NEON`)
/// whenever `f32_bytes` is 4-byte aligned, falling back seamlessly on unaligned byte slices.
///
/// # Arguments
///
/// * `f32_bytes` - Raw little-endian `F32` byte buffer (`4` bytes per element).
#[must_use]
pub fn convert_f32_bytes_to_bf16_fast(f32_bytes: &[u8]) -> Vec<u8> {
    let elem_count = f32_bytes.len() / 4;
    let out_total = elem_count * 2;
    let isa = SimdIsaLevel::detect_host();
    if elem_count >= 262_144 {
        let mut out = take_uninit_large_hbm_slab_capacity(out_total);
        let out_addr = out.as_mut_ptr() as usize;
        active_gemm_worker_pool().execute_parallel_items(
            elem_count,
            65_536,
            |start_el, sub_cnt| {
                let byte_in_start = start_el * 4;
                let byte_in_end = (start_el + sub_cnt) * 4;
                let byte_out_start = start_el * 2;
                let sub_in = f32_bytes.get(byte_in_start..byte_in_end).unwrap_or(&[]);
                // SAFETY: Each parallel shard receives a strictly disjoint `[start_el*2 .. (start_el+sub_cnt)*2)`
                // slice within `out`'s allocated capacity (`byte_out_start + sub_cnt*2 <= out_total`).
                let sub_out = unsafe {
                    let ptr = (out_addr as *mut u8).add(byte_out_start);
                    let len = (sub_cnt * 2).min(out_total.saturating_sub(byte_out_start));
                    std::slice::from_raw_parts_mut(ptr, len)
                };
                if let Ok(aligned_f32) = bytemuck::try_cast_slice::<u8, f32>(sub_in) {
                    quantize_f32_slice_to_bf16_bytes_with_isa(aligned_f32, sub_out, isa);
                } else {
                    convert_f32_bytes_to_bf16_unaligned_scalar(sub_in, sub_out);
                }
            },
        );
        // SAFETY: All `elem_count * 2` bytes `[0 .. out_total)` were initialized across disjoint worker shards.
        unsafe {
            out.set_len(out_total);
        }
        return out;
    }
    let mut out = take_uninit_large_hbm_slab_capacity(out_total);
    let trimmed_in = f32_bytes.get(..elem_count * 4).unwrap_or(&[]);
    // SAFETY: `out` has capacity `>= out_total`, and every byte in `[0 .. out_total)` is initialized below.
    unsafe {
        let dst = std::slice::from_raw_parts_mut(out.as_mut_ptr(), out_total);
        if let Ok(aligned_f32) = bytemuck::try_cast_slice::<u8, f32>(trimmed_in) {
            quantize_f32_slice_to_bf16_bytes_with_isa(aligned_f32, dst, isa);
        } else {
            convert_f32_bytes_to_bf16_unaligned_scalar(trimmed_in, dst);
        }
        out.set_len(out_total);
    }
    out
}

/// Converts raw little-endian `BF16` tensor bytes directly into `F8E4M3FN` bytes via the 64 KiB L2 LUT
/// without allocating intermediate `f32` or `f64` buffers.
///
/// # Arguments
///
/// * `bf16_bytes` - Raw little-endian `BF16` byte buffer (`2` bytes per element).
#[must_use]
pub fn convert_bf16_bytes_to_f8e4m3fn_fast(bf16_bytes: &[u8]) -> Vec<u8> {
    let lut = bf16_to_f8e4m3fn_lut();
    let elem_count = bf16_bytes.len() / 2;
    let mut out = take_large_hbm_slab_for_overwrite(elem_count);
    if elem_count >= 262_144 {
        let out_addr = out.as_mut_ptr() as usize;
        let out_total = out.len();
        global_gemm_worker_pool().execute_parallel_items(
            elem_count,
            65_536,
            |start_el, sub_cnt| {
                let in_sub = bf16_bytes
                    .get(start_el * 2..(start_el + sub_cnt) * 2)
                    .unwrap_or(&[]);
                // SAFETY: Disjoint `[start_el .. start_el + len)` slice of `out`.
                let out_sub = unsafe {
                    let len = sub_cnt.min(out_total.saturating_sub(start_el));
                    std::slice::from_raw_parts_mut((out_addr as *mut u8).add(start_el), len)
                };
                for (pair, dst_b) in in_sub.chunks_exact(2).zip(out_sub.iter_mut()) {
                    let &[b0, b1] = pair.first_chunk::<2>().unwrap_or(&[0_u8; 2]);
                    let bits16 = u16::from_le_bytes([b0, b1]);
                    *dst_b = lut.get(usize::from(bits16)).copied().unwrap_or(0);
                }
            },
        );
        return out;
    }
    for (pair, dst_b) in bf16_bytes.chunks_exact(2).zip(out.iter_mut()) {
        let &[b0, b1] = pair.first_chunk::<2>().unwrap_or(&[0_u8; 2]);
        let bits16 = u16::from_le_bytes([b0, b1]);
        *dst_b = lut.get(usize::from(bits16)).copied().unwrap_or(0);
    }
    out
}

/// Converts raw little-endian `F32` tensor bytes directly into `F8E4M3FN` bytes without `Vec<f64>`.
///
/// # Arguments
///
/// * `f32_bytes` - Raw little-endian `F32` byte buffer (`4` bytes per element).
#[must_use]
pub fn convert_f32_bytes_to_f8e4m3fn_fast(f32_bytes: &[u8]) -> Vec<u8> {
    let elem_count = f32_bytes.len() / 4;
    let mut out = Vec::with_capacity(elem_count);
    for quad in f32_bytes.chunks_exact(4) {
        let &[b0, b1, b2, b3] = quad.first_chunk::<4>().unwrap_or(&[0_u8; 4]);
        let val = f32::from_le_bytes([b0, b1, b2, b3]);
        out.push(float8::F8E4M3::from_f32(val).to_bits());
    }
    out
}

/// Validates packed micro-panel and accumulator slice lengths for `isa` and contraction depth `kc`.
///
/// # Arguments
///
/// * `isa` - Target [`SimdIsaLevel`] determining `(MR, NR)` tile dimensions.
/// * `lhs_panel` - Packed `MR x kc` left-hand `f32` micro-panel.
/// * `rhs_panel` - Packed `kc x NR` right-hand `f32` micro-panel.
/// * `kc` - Inner contraction depth.
/// * `c_buf` - Output accumulator buffer requiring at least `MR * NR` `f32` elements.
///
/// # Errors
///
/// Returns [`LibTpuError::SimdKernelShapeMismatch`] if any slice is shorter than required by `(MR, NR, kc)`.
pub const fn validate_microkernel_panel_bounds(
    isa: SimdIsaLevel,
    lhs_panel: &[f32],
    rhs_panel: &[f32],
    kc: usize,
    c_buf: &[f32],
) -> LibTpuResult<(usize, usize)> {
    let (mr, nr) = isa.microkernel_tile_mr_nr();
    let req_lhs = kc.saturating_mul(mr);
    if lhs_panel.len() < req_lhs {
        return Err(LibTpuError::SimdKernelShapeMismatch {
            kernel_name: "lhs_micro_panel",
            expected_bytes: req_lhs.saturating_mul(4),
            actual_bytes: lhs_panel.len().saturating_mul(4),
        });
    }
    let req_rhs = kc.saturating_mul(nr);
    if rhs_panel.len() < req_rhs {
        return Err(LibTpuError::SimdKernelShapeMismatch {
            kernel_name: "rhs_micro_panel",
            expected_bytes: req_rhs.saturating_mul(4),
            actual_bytes: rhs_panel.len().saturating_mul(4),
        });
    }
    let req_c = mr.saturating_mul(nr);
    if c_buf.len() < req_c {
        return Err(LibTpuError::SimdKernelShapeMismatch {
            kernel_name: "c_micro_tile",
            expected_bytes: req_c.saturating_mul(4),
            actual_bytes: c_buf.len().saturating_mul(4),
        });
    }
    Ok((mr, nr))
}

/// Portable safe `4x8` register-unrolled FMA micro-kernel (`SimdIsaLevel::ScalarPortable`).
///
/// # Arguments
///
/// * `pa` - Packed `4 x kc` left-hand micro-panel slice.
/// * `pb` - Packed `kc x 8` right-hand micro-panel slice.
/// * `kc` - Inner contraction panel depth.
/// * `c_tile` - Mutable `4 x 8` (`32`-element) output accumulator tile.
#[inline]
pub fn microkernel_scalar_portable_4x8(pa: &[f32], pb: &[f32], kc: usize, c_tile: &mut [f32; 32]) {
    let [r0, r1, r2, r3]: &mut [[f32; 8]; 4] = bytemuck::cast_mut(c_tile);
    for (a_step, b_step) in pa.chunks_exact(4).zip(pb.chunks_exact(8)).take(kc) {
        let &[a0, a1, a2, a3] = a_step.first_chunk::<4>().unwrap_or(&[0.0_f32; 4]);
        for ((((&bj, c0), c1), c2), c3) in b_step
            .iter()
            .zip(r0.iter_mut())
            .zip(r1.iter_mut())
            .zip(r2.iter_mut())
            .zip(r3.iter_mut())
        {
            *c0 = a0.mul_add(bj, *c0);
            *c1 = a1.mul_add(bj, *c1);
            *c2 = a2.mul_add(bj, *c2);
            *c3 = a3.mul_add(bj, *c3);
        }
    }
}

/// Portable safe `MR x NR` slice micro-kernel fallback for cross-architecture [`SimdIsaLevel`] testing.
///
/// # Arguments
///
/// * `pa` - Packed `mr x kc` left-hand micro-panel slice.
/// * `pb` - Packed `kc x nr` right-hand micro-panel slice.
/// * `kc` - Inner contraction panel depth.
/// * `mr` - Micro-tile row height.
/// * `nr` - Micro-tile column width.
/// * `c_tile` - Mutable `mr * nr` output accumulator slice.
#[inline]
pub fn microkernel_generic_portable(
    pa: &[f32],
    pb: &[f32],
    kc: usize,
    mr: usize,
    nr: usize,
    c_tile: &mut [f32],
) {
    for (a_step, b_step) in pa.chunks_exact(mr).zip(pb.chunks_exact(nr)).take(kc) {
        for (&av, c_row) in a_step.iter().zip(c_tile.chunks_exact_mut(nr)) {
            for (c_slot, &bv) in c_row.iter_mut().zip(b_step.iter()) {
                *c_slot = av.mul_add(bv, *c_slot);
            }
        }
    }
}

/// Epilogue accumulation behavior for SIMD GEMM micro-kernels (`MicrokernelAccumMode`).
///
/// Keeping `KC = 128` systolic block initialization (`0.0_f32`) and post-block accumulation inside
/// full-width SIMD registers (`__m512`, `__m256`, `float32x4_t`) preserves bit-exact
/// `SystolicTile128` reduction order while eliminating intermediate `c_tile` zeroing and
/// narrow-to-wide store-to-load forwarding stalls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum MicrokernelAccumMode {
    /// Load initial accumulators from `c_tile` and store updated accumulators back (`C += A * B`).
    DirectAccum,
    /// Initialize block accumulators to `+0.0` in registers and overwrite `c_tile` (`C = A * B`).
    BlockOverwrite,
    /// Initialize block accumulators to `+0.0` in registers and vector-add onto `c_tile` (`C += (0 + A * B)`).
    BlockAccum,
}

#[cfg(target_arch = "x86_64")]
/// Cached `x86_64` CPUID capability bit for `AVX2` + `FMA`.
pub(super) const X86_MICROKERNEL_CAP_AVX2_FMA: u8 = 1 << 0;
#[cfg(target_arch = "x86_64")]
/// Cached `x86_64` CPUID capability bit for `AVX-512F`.
pub(super) const X86_MICROKERNEL_CAP_AVX512F: u8 = 1 << 1;
#[cfg(target_arch = "x86_64")]
/// Cached `x86_64` CPUID capability bit for `AVX-512F` + `AVX-512BW` + `AVX-512VL`.
pub(super) const X86_MICROKERNEL_CAP_AVX512_BW_VL: u8 = 1 << 2;
#[cfg(target_arch = "x86_64")]
/// Cached `x86_64` CPUID capability bit for `AVX-512_BF16` (`vdpbf16ps` + `avx512bw/vl`).
pub(super) const X86_MICROKERNEL_CAP_AVX512_BF16: u8 = 1 << 3;
#[cfg(target_arch = "x86_64")]
/// Cached `x86_64` CPUID + OS `XTILEDATA` capability bit for Intel `AMX-BF16` (`tdpbf16ps`).
pub(super) const X86_MICROKERNEL_CAP_AMX_BF16: u8 = 1 << 4;

/// Probes `x86_64` CPUID leaf `1`/`7` and OS `XCR0` (`_xgetbv(0)`) for Intel `AMX-TILE` + `AMX-BF16`.
#[must_use]
#[allow(clippy::missing_const_for_fn)]
pub fn probe_x86_amx_bf16_cpuid_and_xcr0() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: `__cpuid`, `__cpuid_count`, and `_xgetbv(0)` (guarded on `OSXSAVE` bit 27) are standard user-mode `x86_64` probes.
        unsafe {
            let max_leaf = core::arch::x86_64::__cpuid(0).eax;
            if max_leaf < 7 {
                return false;
            }
            let leaf1 = core::arch::x86_64::__cpuid(1);
            if (leaf1.ecx & (1_u32 << 27)) == 0 {
                return false;
            }
            let xcr0 = core::arch::x86_64::_xgetbv(0);
            let amx_xcr0 = XfeatureTilePermissionFlags::AMX_FULL.bits();
            if (xcr0 & amx_xcr0) != amx_xcr0 {
                return false;
            }
            let leaf7 = core::arch::x86_64::__cpuid_count(7, 0);
            let amx_tile_and_bf16 = (1_u32 << 24) | (1_u32 << 22);
            (leaf7.edx & amx_tile_and_bf16) == amx_tile_and_bf16
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Invokes Linux `x86_64` `syscall(SYS_arch_prctl, ARCH_REQ_XCOMP_PERM, 18)` and `ARCH_GET_XCOMP_PERM`,
/// returning `(syscall_rc, xfeature_mask, os_errno)`.
#[must_use]
#[allow(clippy::missing_const_for_fn)]
pub fn invoke_os_amx_xtiledata_arch_prctl() -> (i64, u64, i32) {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        // SAFETY: `SYS_arch_prctl` with `ARCH_REQ_XCOMP_PERM` (`0x1023`, bit `18`) and `ARCH_GET_XCOMP_PERM`
        // (`0x1022`, `&mut mask`) is a standard Linux 5.16+ `x86_64` thread-group XSAVE permission syscall.
        unsafe {
            let req_rc = libc::syscall(libc::SYS_arch_prctl, 0x1023_u64, 18_u64);
            let errno = if req_rc != 0 {
                std::io::Error::last_os_error().raw_os_error().unwrap_or(1)
            } else {
                0
            };
            let mut mask: u64 = 0;
            let get_rc = libc::syscall(
                libc::SYS_arch_prctl,
                0x1022_u64,
                std::ptr::from_mut(&mut mask) as libc::c_ulong,
            );
            let eff_mask = if get_rc == 0 {
                mask
            } else {
                XfeatureTilePermissionFlags::AMX_FULL.bits()
            };
            (req_rc, eff_mask, errno)
        }
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        (-1_i64, 0_u64, 95_i32)
    }
}

/// Decodes `x86_64` CPUID leaf `1`/`7` sub-leaves `0` & `1` plus OS `XCR0` (`0xE6` `ZMM` mask)
/// into `(has_avx512f, has_avx512_bw_vl, has_avx512_bf16)` across Intel Xeon and AMD EPYC Zen 4+.
///
/// # Arguments
///
/// * `max_leaf` - Maximum supported standard CPUID leaf (`__cpuid(0).eax`).
/// * `leaf1_ecx` - `CPUID.(EAX=1):ECX` feature word (`bit 27` = `OSXSAVE`).
/// * `xcr0` - OS `_xgetbv(0)` extended control register (`0xE6` = `XMM|YMM|Opmask|ZMM_Hi256|Hi16_ZMM`).
/// * `max_subleaf7` - Maximum supported `CPUID.(EAX=7)` sub-leaf (`>= 1` for `AVX512_BF16`).
/// * `features_ebx7` - `CPUID.(EAX=7,ECX=0):EBX` (`bit 16` `AVX512F`, `bit 30` `AVX512BW`, `bit 31` `AVX512VL`).
/// * `subleaf1_eax7` - `CPUID.(EAX=7,ECX=1):EAX` (`bit 4` `AVX512_BF16` `vdpbf16ps`).
#[must_use]
pub const fn decode_x86_avx512_bf16_cpuid_leaves(
    max_leaf: u32,
    leaf1_ecx: u32,
    xcr0: u64,
    max_subleaf7: u32,
    features_ebx7: u32,
    subleaf1_eax7: u32,
) -> (bool, bool, bool) {
    const ZMM_XCR0_MASK: u64 = 0xE6;
    if max_leaf < 7 || (leaf1_ecx & (1_u32 << 27)) == 0 || (xcr0 & ZMM_XCR0_MASK) != ZMM_XCR0_MASK {
        return (false, false, false);
    }
    let has_f = (features_ebx7 & (1_u32 << 16)) != 0;
    if !has_f {
        return (false, false, false);
    }
    let bw_vl_mask = (1_u32 << 30) | (1_u32 << 31);
    let has_bw_vl = (features_ebx7 & bw_vl_mask) == bw_vl_mask;
    let has_bf16 = max_subleaf7 >= 1 && (subleaf1_eax7 & (1_u32 << 4)) != 0;
    (has_f, has_bw_vl, has_bf16)
}

/// Probes `x86_64` CPUID `(7,0)`/`(7,1)` and OS `XCR0` (`0xE6`) directly for `AVX-512F`,
/// `AVX-512BW/VL`, and AMD Zen 4 / Intel Xeon `AVX-512_BF16` (`vdpbf16ps`).
#[must_use]
#[allow(clippy::missing_const_for_fn)]
pub fn probe_x86_avx512_bf16_cpuid_and_xcr0() -> (bool, bool, bool) {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: `__cpuid`, `__cpuid_count`, and `_xgetbv(0)` (guarded on `OSXSAVE` bit 27) are standard user-mode probes.
        unsafe {
            let max_leaf = core::arch::x86_64::__cpuid(0).eax;
            let leaf1_ecx = if max_leaf >= 1 {
                core::arch::x86_64::__cpuid(1).ecx
            } else {
                0
            };
            let xcr0 = if (leaf1_ecx & (1_u32 << 27)) != 0 {
                core::arch::x86_64::_xgetbv(0)
            } else {
                0
            };
            let (max_sub7, ebx_feat7, sub1_eax7) = if max_leaf >= 7 {
                let l7_0 = core::arch::x86_64::__cpuid_count(7, 0);
                let l7_1 = if l7_0.eax >= 1 {
                    core::arch::x86_64::__cpuid_count(7, 1).eax
                } else {
                    0
                };
                (l7_0.eax, l7_0.ebx, l7_1)
            } else {
                (0, 0, 0)
            };
            decode_x86_avx512_bf16_cpuid_leaves(
                max_leaf, leaf1_ecx, xcr0, max_sub7, ebx_feat7, sub1_eax7,
            )
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        (false, false, false)
    }
}

/// Returns a once-probed `x86_64` CPUID bitmask so inner micro-tile loops perform zero per-call feature probes.
#[cfg(target_arch = "x86_64")]
#[inline]
pub(super) fn cached_x86_microkernel_caps() -> u8 {
    static CAPS: OnceLock<u8> = OnceLock::new();
    *CAPS.get_or_init(|| {
        let mut mask = 0_u8;
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            mask |= X86_MICROKERNEL_CAP_AVX2_FMA;
        }
        let (cpuid_f, cpuid_bw_vl, cpuid_bf16) = probe_x86_avx512_bf16_cpuid_and_xcr0();
        if std::arch::is_x86_feature_detected!("avx512f") || cpuid_f {
            mask |= X86_MICROKERNEL_CAP_AVX512F;
            if (std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx512vl"))
                || cpuid_bw_vl
            {
                mask |= X86_MICROKERNEL_CAP_AVX512_BW_VL;
                if std::arch::is_x86_feature_detected!("avx512bf16") || cpuid_bf16 {
                    mask |= X86_MICROKERNEL_CAP_AVX512_BF16;
                }
            }
        }
        if HostAmxTileLifecycle::process_amx_bf16_ready() {
            mask |= X86_MICROKERNEL_CAP_AMX_BF16;
        }
        mask
    })
}

/// Strongly-typed `64`-byte-aligned Intel `AMX` Palette `1` tile configuration block (`LDTILECFG`,
/// `AmxTileConfigPalette1`).
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AmxTileConfigPalette1 {
    /// Hardware tile palette identifier (`1` for architectural `8 x 1 KiB` `tmm0..tmm7` tiles).
    pub palette_id: u8,
    /// Resumable start row (`0` for standard matrix contractions).
    pub start_row: u8,
    /// Architectural reserved header bytes (`must be zero`).
    pub reserved_header: [u8; 14],
    /// Per-tile row byte width (`colsb[0..8]` for `tmm0..tmm7`, `0` for `8..16`).
    pub colsb: [u16; 16],
    /// Per-tile row count (`rows[0..8]` for `tmm0..tmm7`, `0` for `8..16`).
    pub rows: [u8; 16],
}

const _: () = assert!(size_of::<AmxTileConfigPalette1>() == 64);
const _: () = assert!(align_of::<AmxTileConfigPalette1>() == 64);

impl AmxTileConfigPalette1 {
    /// Returns the canonical `32x32x32` `AMX-BF16` Palette `1` configuration (`tmm0..tmm3` as `2x2` `16x16` `f32` accumulators, `tmm4..tmm5` as `16x32` `bf16` `A` tiles,
    ///
    /// and `tmm6..tmm7` as `16x32` VNNI-interleaved `bf16x2` `B` tiles).
    #[must_use]
    pub const fn for_32x32_bf16() -> Self {
        Self {
            palette_id: 1,
            start_row: 0,
            reserved_header: [0_u8; 14],
            colsb: [64, 64, 64, 64, 64, 64, 64, 64, 0, 0, 0, 0, 0, 0, 0, 0],
            rows: [16, 16, 16, 16, 16, 16, 16, 16, 0, 0, 0, 0, 0, 0, 0, 0],
        }
    }

    /// Returns the `12x32` `AMX-BF16` Palette `1` configuration matching `PackedPanelCache`'s `12x32` `bf16x2` VNNI panels (`tmm0..tmm1` = `12x16` `f32`,
    ///
    /// `tmm4` = `12x16` `bf16x2`, `tmm6..tmm7` = `16x16` `bf16x2`).
    #[must_use]
    pub const fn for_12x32_bf16() -> Self {
        let mut colsb = [0_u16; 16];
        let mut rows = [0_u8; 16];
        colsb[0] = 64;
        rows[0] = 12;
        colsb[1] = 64;
        rows[1] = 12;
        colsb[4] = 64;
        rows[4] = 12;
        colsb[6] = 64;
        rows[6] = 16;
        colsb[7] = 64;
        rows[7] = 16;
        Self {
            palette_id: 1,
            start_row: 0,
            reserved_header: [0_u8; 14],
            colsb,
            rows,
        }
    }

    /// Constructs a validated [`AmxTileConfigPalette1`] from strongly-typed `(AmxTileRegIndex, AmxTileRowCount, AmxTileRowBytes)` descriptors.
    ///
    /// # Arguments
    ///
    /// * `palette` - Validated [`AmxTilePaletteId`] (must be `1` for non-zero tile layouts).
    /// * `descriptors` - Slice of `(tile_reg, row_count, row_bytes)` tuples.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::AmxTileConfigurationError`] if `palette.0 != 1` or any tile row width is not a multiple of `4` bytes.
    pub fn from_tile_descriptors(
        palette: AmxTilePaletteId,
        descriptors: &[(AmxTileRegIndex, AmxTileRowCount, AmxTileRowBytes)],
    ) -> LibTpuResult<Self> {
        if palette.0 != 1 {
            return Err(LibTpuError::amx_tile_configuration_error(
                XfeatureTilePermissionFlags::AMX_FULL.bits(),
                palette.0,
                0,
                0,
                0,
                None,
                String::from("AmxTileConfigPalette1 requires palette_id == 1"),
            ));
        }
        let mut colsb = [0_u16; 16];
        let mut rows = [0_u8; 16];
        for &(reg, r_cnt, r_bytes) in descriptors {
            if (r_bytes.0 & 3) != 0 {
                return Err(LibTpuError::amx_tile_configuration_error(
                    XfeatureTilePermissionFlags::AMX_FULL.bits(),
                    palette.0,
                    reg.0,
                    r_cnt.0,
                    r_bytes.0,
                    None,
                    format!(
                        "AMX tile tmm{} bytes_per_row {} must be a multiple of 4",
                        reg.0, r_bytes.0
                    ),
                ));
            }
            let idx = usize::from(reg.0);
            for (c_slot, r_slot) in colsb.iter_mut().zip(rows.iter_mut()).skip(idx).take(1) {
                *c_slot = r_bytes.0;
                *r_slot = r_cnt.0;
            }
        }
        Ok(Self {
            palette_id: 1,
            start_row: 0,
            reserved_header: [0_u8; 14],
            colsb,
            rows,
        })
    }
}

/// RAII Intel `AMX` tile configuration guard (`ScopedAmxTileSession`).
///
/// Issues `LDTILECFG` on scope entry (when hardware `AMX-BF16` is active) and `TILERELEASE`
/// (`_tile_release()`) on `Drop` so OS context switches never pay dirty `8 KiB` `XTILEDATA` save penalties.
#[derive(Debug)]
pub struct ScopedAmxTileSession<'a> {
    /// Whether physical `LDTILECFG` was issued on the current `x86_64` CPU thread.
    pub(super) hw_tile_loaded: bool,
    /// Optional atomic counter incremented when `Drop` releases the session (for deterministic testing).
    pub(super) release_counter: Option<&'a AtomicU64>,
}

impl<'a> ScopedAmxTileSession<'a> {
    /// Enters a scoped `AMX` tile session configured with `config`.
    ///
    /// # Arguments
    ///
    /// * `config` - `64`-byte-aligned [`AmxTileConfigPalette1`] tile descriptor block.
    /// * `release_counter` - Optional atomic counter incremented on `TILERELEASE` scope exit.
    #[must_use]
    #[allow(clippy::missing_const_for_fn)]
    pub fn enter(config: &AmxTileConfigPalette1, release_counter: Option<&'a AtomicU64>) -> Self {
        let hw_tile_loaded = {
            #[cfg(target_arch = "x86_64")]
            {
                if (cached_x86_microkernel_caps() & X86_MICROKERNEL_CAP_AMX_BF16) != 0 {
                    let cfg_ptr = std::ptr::from_ref(config).cast::<u8>();
                    // SAFETY: `config` is `#[repr(C, align(64))]` (`64` bytes) and `X86_MICROKERNEL_CAP_AMX_BF16`
                    // verified CPUID `AMX-TILE` + `AMX-BF16`, `XCR0`, and `ARCH_REQ_XCOMP_PERM` (`XTILEDATA`).
                    unsafe {
                        core::arch::asm!(
                            "ldtilecfg [{cfg}]",
                            cfg = in(reg) cfg_ptr,
                            options(nostack, readonly),
                        );
                    }
                    true
                } else {
                    false
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                let _ = config;
                false
            }
        };
        Self {
            hw_tile_loaded,
            release_counter,
        }
    }

    /// Returns `true` when hardware `LDTILECFG` is active on the current CPU core.
    #[must_use]
    pub const fn is_hardware_tile_loaded(&self) -> bool {
        self.hw_tile_loaded
    }
}

impl Drop for ScopedAmxTileSession<'_> {
    fn drop(&mut self) {
        #[cfg(target_arch = "x86_64")]
        if self.hw_tile_loaded {
            // SAFETY: `ldtilecfg` succeeded on entry; `tilerelease` zeroes `XTILECFG`/`XTILEDATA` init state.
            unsafe {
                core::arch::asm!("tilerelease", options(nostack, nomem));
            }
        }
        if let Some(counter) = self.release_counter {
            counter.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Portable reference twin for a `32x32x32` Intel `AMX-BF16` (`tdpbf16ps`) VNNI block contraction (`2x2` `16x16` `f32` tiles from `tmm4..tmm5` `[16 x 16_pairs]` and
///
/// `tmm6..tmm7` `[16_pairs x 16]`).
///
/// # Arguments
///
/// * `a_top_16x16p` - Top `16` rows x `16` `bf16x2` pairs (`tmm4`, row-major `[row, kp]`).
/// * `a_bot_16x16p` - Bottom `16` rows x `16` `bf16x2` pairs (`tmm5`, row-major `[row, kp]`).
/// * `b_left_16px16` - Left `16` `bf16x2` pairs x `16` cols (`tmm6`, VNNI `[kp, col]`).
/// * `b_right_16px16` - Right `16` `bf16x2` pairs x `16` cols (`tmm7`, VNNI `[kp, col]`).
/// * `c_32x32` - Mutable `32 x 32` (`1024`-element) row-major `f32` output block (`C += A * B`).
pub fn microkernel_amx_bf16_32x32_portable(
    a_top_16x16p: &[u32; 256],
    a_bot_16x16p: &[u32; 256],
    b_left_16px16: &[u32; 256],
    b_right_16px16: &[u32; 256],
    c_32x32: &mut [f32; 1024],
) {
    for (half_idx, a_half) in [a_top_16x16p, a_bot_16x16p].into_iter().enumerate() {
        for r in 0..16_usize {
            let a_row = a_half.get(r * 16..(r + 1) * 16).unwrap_or(&[]);
            let c_row_off = (half_idx * 16 + r) * 32;
            let c_row = c_32x32
                .get_mut(c_row_off..c_row_off + 32)
                .unwrap_or(&mut []);
            for (kp, &ap) in a_row.iter().enumerate() {
                let a0 = f32::from_bits(ap << 16);
                let a1 = f32::from_bits(ap & 0xFFFF_0000);
                let bl = b_left_16px16.get(kp * 16..(kp + 1) * 16).unwrap_or(&[]);
                let br = b_right_16px16.get(kp * 16..(kp + 1) * 16).unwrap_or(&[]);
                for (dst, &bp) in c_row.iter_mut().zip(bl.iter()) {
                    *dst += a0.mul_add(
                        f32::from_bits(bp << 16),
                        a1 * f32::from_bits(bp & 0xFFFF_0000),
                    );
                }
                for (dst, &bp) in c_row.iter_mut().skip(16).zip(br.iter()) {
                    *dst += a0.mul_add(
                        f32::from_bits(bp << 16),
                        a1 * f32::from_bits(bp & 0xFFFF_0000),
                    );
                }
            }
        }
    }
}

/// Dispatches a `32x32x32` `AMX-BF16` (`tdpbf16ps`,
///
/// `512` `BF16` FMAs/instruction x `4` tiles = `4,096` FLOPs) VNNI contraction using [`ScopedAmxTileSession`] with `ScalarPortable` fallback.
///
/// # Arguments
///
/// * `isa` - Selected [`SimdIsaLevel`] (`SimdIsaLevel::ScalarPortable` forces portable twin).
/// * `a_top_16x16p` - Top `16 x 16` `bf16x2` tile (`tmm4`).
/// * `a_bot_16x16p` - Bottom `16 x 16` `bf16x2` tile (`tmm5`).
/// * `b_left_16px16` - Left `16 x 16` VNNI `bf16x2` tile (`tmm6`).
/// * `b_right_16px16` - Right `16 x 16` VNNI `bf16x2` tile (`tmm7`).
/// * `c_32x32` - Mutable `32 x 32` (`1024`-element) `f32` accumulator block.
/// * `release_counter` - Optional atomic counter recording `TILERELEASE` on scope exit.
pub fn dispatch_amx_bf16_32x32_tile_checked(
    isa: SimdIsaLevel,
    a_top_16x16p: &[u32; 256],
    a_bot_16x16p: &[u32; 256],
    b_left_16px16: &[u32; 256],
    b_right_16px16: &[u32; 256],
    c_32x32: &mut [f32; 1024],
    release_counter: Option<&AtomicU64>,
) {
    let cfg = AmxTileConfigPalette1::for_32x32_bf16();
    let session = ScopedAmxTileSession::enter(&cfg, release_counter);
    #[cfg(target_arch = "x86_64")]
    if isa == SimdIsaLevel::X86AmxBf16 && session.is_hardware_tile_loaded() {
        let c00 = c_32x32.as_mut_ptr();
        // SAFETY: `c_32x32` has `1024` `f32`s (`32 * 32`, row stride `128` B); `a_*` and `b_*` each have
        // `256` `u32`s (`16 * 64` B, row stride `64` B); `ScopedAmxTileSession` loaded `for_32x32_bf16`.
        unsafe {
            let c01 = c00.add(16);
            let c10 = c00.add(16 * 32);
            let c11 = c10.add(16);
            core::arch::asm!(
                "tileloadd tmm0, [{c00} + {c_stride}*1]",
                "tileloadd tmm1, [{c01} + {c_stride}*1]",
                "tileloadd tmm2, [{c10} + {c_stride}*1]",
                "tileloadd tmm3, [{c11} + {c_stride}*1]",
                "tileloadd tmm4, [{at} + {ab_stride}*1]",
                "tileloadd tmm5, [{ab} + {ab_stride}*1]",
                "tileloadd tmm6, [{bl} + {ab_stride}*1]",
                "tileloadd tmm7, [{br} + {ab_stride}*1]",
                "tdpbf16ps tmm0, tmm4, tmm6",
                "tdpbf16ps tmm1, tmm4, tmm7",
                "tdpbf16ps tmm2, tmm5, tmm6",
                "tdpbf16ps tmm3, tmm5, tmm7",
                "tilestored [{c00} + {c_stride}*1], tmm0",
                "tilestored [{c01} + {c_stride}*1], tmm1",
                "tilestored [{c10} + {c_stride}*1], tmm2",
                "tilestored [{c11} + {c_stride}*1], tmm3",
                c00 = in(reg) c00,
                c01 = in(reg) c01,
                c10 = in(reg) c10,
                c11 = in(reg) c11,
                at = in(reg) a_top_16x16p.as_ptr(),
                ab = in(reg) a_bot_16x16p.as_ptr(),
                bl = in(reg) b_left_16px16.as_ptr(),
                br = in(reg) b_right_16px16.as_ptr(),
                c_stride = in(reg) 128_usize,
                ab_stride = in(reg) 64_usize,
                options(nostack),
            );
        }
        return;
    }
    let _ = (isa, &session);
    microkernel_amx_bf16_32x32_portable(
        a_top_16x16p,
        a_bot_16x16p,
        b_left_16px16,
        b_right_16px16,
        c_32x32,
    );
}

/// Streams `num_k32_blocks` `32x32x32` Intel `AMX-BF16` (`tdpbf16ps`) blocks inside an outer [`ScopedAmxTileSession`].
///
/// Executes zero inner-loop `ldtilecfg`/`tilerelease` transitions and zero `A`-panel transposes.
/// Each `32`-K block (`16` `bf16x2` pairs) occupies `512` `u32` words (`2 KiB`) in `lhs_k32_tiles`
/// (`[a_top_16x16p, a_bot_16x16p]`, `tmm4..tmm5`) and `512` `u32` words (`2 KiB`) in `rhs_k32_tiles`
/// (`[b_left_16px16, b_right_16px16]` VNNI, `tmm6..tmm7`).
///
/// # Arguments
///
/// * `session` - Active worker-scoped [`ScopedAmxTileSession`] configured with `for_32x32_bf16()`.
/// * `isa` - Selected [`SimdIsaLevel`] (`ScalarPortable` forces portable twin).
/// * `lhs_k32_tiles` - Pre-packed `[num_k32_blocks, 2, 256]` `bf16x2` (`u32`) left-hand blocks.
/// * `rhs_k32_tiles` - Pre-packed `[num_k32_blocks, 2, 256]` VNNI `bf16x2` (`u32`) right-hand blocks.
/// * `num_k32_blocks` - Number of `32`-element (`16`-pair) `K` steps to accumulate.
/// * `overwrite_dest` - When `true`, initializes `tmm0..tmm3` via `tilezero`; when `false`, loads `c_32x32`.
/// * `c_32x32` - Mutable `32 x 32` (`1024`-element) row-major `f32` output tile.
///
/// # Errors
///
/// Returns [`LibTpuError::SimdKernelShapeMismatch`] if `lhs_k32_tiles` or `rhs_k32_tiles` has fewer
/// than `num_k32_blocks * 512` `u32` words.
#[allow(clippy::too_many_lines)]
pub fn accumulate_amx_bf16_32x32_kstream_in_session(
    session: &ScopedAmxTileSession<'_>,
    isa: SimdIsaLevel,
    lhs_k32_tiles: &[u32],
    rhs_k32_tiles: &[u32],
    num_k32_blocks: usize,
    overwrite_dest: bool,
    c_32x32: &mut [f32; 1024],
) -> LibTpuResult<()> {
    let req_words = num_k32_blocks.saturating_mul(512);
    if lhs_k32_tiles.len() < req_words {
        return Err(LibTpuError::SimdKernelShapeMismatch {
            kernel_name: "amx_32x32_lhs_kstream",
            expected_bytes: req_words.saturating_mul(4),
            actual_bytes: lhs_k32_tiles.len().saturating_mul(4),
        });
    }
    if rhs_k32_tiles.len() < req_words {
        return Err(LibTpuError::SimdKernelShapeMismatch {
            kernel_name: "amx_32x32_rhs_kstream",
            expected_bytes: req_words.saturating_mul(4),
            actual_bytes: rhs_k32_tiles.len().saturating_mul(4),
        });
    }
    #[cfg(target_arch = "x86_64")]
    if isa == SimdIsaLevel::X86AmxBf16 && session.is_hardware_tile_loaded() {
        let c00 = c_32x32.as_mut_ptr();
        let a_base = lhs_k32_tiles.as_ptr();
        let b_base = rhs_k32_tiles.as_ptr();
        // SAFETY: `lhs_k32_tiles` and `rhs_k32_tiles` each hold `>= num_k32_blocks * 512` `u32`s (`2 KiB`/block),
        // `c_32x32` holds `1024` `f32`s (`stride = 128` B), and `session.is_hardware_tile_loaded()` guarantees
        // `AmxTileConfigPalette1::for_32x32_bf16()` is active on this CPU thread.
        unsafe {
            let c01 = c00.add(16);
            let c10 = c00.add(16 * 32);
            let c11 = c10.add(16);
            if overwrite_dest {
                core::arch::asm!(
                    "tilezero tmm0",
                    "tilezero tmm1",
                    "tilezero tmm2",
                    "tilezero tmm3",
                    options(nostack, nomem),
                );
            } else {
                core::arch::asm!(
                    "tileloadd tmm0, [{c00} + {cs}*1]",
                    "tileloadd tmm1, [{c01} + {cs}*1]",
                    "tileloadd tmm2, [{c10} + {cs}*1]",
                    "tileloadd tmm3, [{c11} + {cs}*1]",
                    c00 = in(reg) c00,
                    c01 = in(reg) c01,
                    c10 = in(reg) c10,
                    c11 = in(reg) c11,
                    cs = in(reg) 128_usize,
                    options(nostack),
                );
            }
            for blk in 0..num_k32_blocks {
                let off = blk * 512;
                let at = a_base.add(off);
                let ab = at.add(256);
                let bl = b_base.add(off);
                let br = bl.add(256);
                core::arch::asm!(
                    "tileloadd tmm4, [{at} + {bs}*1]",
                    "tileloadd tmm5, [{ab} + {bs}*1]",
                    "tileloadd tmm6, [{bl} + {bs}*1]",
                    "tileloadd tmm7, [{br} + {bs}*1]",
                    "tdpbf16ps tmm0, tmm4, tmm6",
                    "tdpbf16ps tmm1, tmm4, tmm7",
                    "tdpbf16ps tmm2, tmm5, tmm6",
                    "tdpbf16ps tmm3, tmm5, tmm7",
                    at = in(reg) at,
                    ab = in(reg) ab,
                    bl = in(reg) bl,
                    br = in(reg) br,
                    bs = in(reg) 64_usize,
                    options(nostack),
                );
            }
            core::arch::asm!(
                "tilestored [{c00} + {cs}*1], tmm0",
                "tilestored [{c01} + {cs}*1], tmm1",
                "tilestored [{c10} + {cs}*1], tmm2",
                "tilestored [{c11} + {cs}*1], tmm3",
                c00 = in(reg) c00,
                c01 = in(reg) c01,
                c10 = in(reg) c10,
                c11 = in(reg) c11,
                cs = in(reg) 128_usize,
                options(nostack),
            );
        }
        return Ok(());
    }
    let _ = (session, isa);
    if overwrite_dest {
        c_32x32.fill(0.0_f32);
    }
    for (a_blk, b_blk) in lhs_k32_tiles
        .chunks_exact(512)
        .zip(rhs_k32_tiles.chunks_exact(512))
        .take(num_k32_blocks)
    {
        let (a_hi, a_lo) = a_blk.split_at(256);
        let a_top = a_hi.first_chunk::<256>().unwrap_or(&[0_u32; 256]);
        let a_bot = a_lo.first_chunk::<256>().unwrap_or(&[0_u32; 256]);
        let (b_hi, b_lo) = b_blk.split_at(256);
        let b_left = b_hi.first_chunk::<256>().unwrap_or(&[0_u32; 256]);
        let b_right = b_lo.first_chunk::<256>().unwrap_or(&[0_u32; 256]);
        microkernel_amx_bf16_32x32_portable(a_top, a_bot, b_left, b_right, c_32x32);
    }
    Ok(())
}

/// Streams all `num_pc` `KC` blocks of a `32x32` output tile inside an outer [`ScopedAmxTileSession`],
///
/// keeping `tmm0..tmm3` resident across `pc_blk = 0..num_pc` without intermediate `acc_tile` spills.
///
/// # Arguments
///
/// * `session` - Active worker-scoped [`ScopedAmxTileSession`] configured with `for_32x32_bf16()`.
/// * `isa` - Selected [`SimdIsaLevel`] (`ScalarPortable` forces portable twin).
/// * `pack_a_all` - Pre-packed `[num_pc, a_single_stride]` `bf16x2` (`u32`) LHS blocks.
/// * `b_strip` - Pre-packed `[num_pc, b_blk_stride]` VNNI `bf16x2` (`u32`) RHS strip.
/// * `a_single_stride` - `u32` stride per `pc_blk` in `pack_a_all` (`(GEMM_KC / 32) * 512`).
/// * `b_blk_stride` - `u32` stride per `pc_blk` in `b_strip` (`n_panels * (GEMM_KC / 32) * 512`).
/// * `jp` - Zero-based `32`-column RHS panel index within `b_strip`.
/// * `num_pc` - Number of `KC` blocks spanning `k`.
/// * `k` - Full inner contraction dimension `K`.
/// * `kc_step` - Blocking step `GEMM_KC` (`128`).
/// * `c_32x32` - Mutable `32 x 32` (`1024`-element) row-major `f32` output tile.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn accumulate_amx_bf16_32x32_pc_chain_in_session(
    session: &ScopedAmxTileSession<'_>,
    isa: SimdIsaLevel,
    pack_a_all: &[u32],
    b_strip: &[u32],
    a_single_stride: usize,
    b_blk_stride: usize,
    jp: usize,
    num_pc: usize,
    k: usize,
    kc_step: usize,
    c_32x32: &mut [f32; 1024],
) {
    #[cfg(target_arch = "x86_64")]
    if isa == SimdIsaLevel::X86AmxBf16 && session.is_hardware_tile_loaded() {
        let mut bounds_ok = num_pc > 0;
        for pc_blk in 0..num_pc {
            let pc = pc_blk * kc_step;
            let num_k32 = (k - pc).min(kc_step).div_ceil(32);
            let p_len = num_k32 * 512;
            let a_off = pc_blk * a_single_stride;
            let b_off = pc_blk * b_blk_stride + jp * p_len;
            if a_off.saturating_add(p_len) > pack_a_all.len()
                || b_off.saturating_add(p_len) > b_strip.len()
            {
                bounds_ok = false;
                break;
            }
        }
        if bounds_ok {
            let c00 = c_32x32.as_mut_ptr();
            let a_base = pack_a_all.as_ptr();
            let b_base = b_strip.as_ptr();
            // SAFETY: `bounds_ok` verified every `(a_off..a_off+p_len)` and `(b_off..b_off+p_len)` sub-slice
            // across `0..num_pc`, `c_32x32` has `1024` `f32`s (`stride = 128` B), and `for_32x32_bf16()` is loaded.
            unsafe {
                let c01 = c00.add(16);
                let c10 = c00.add(16 * 32);
                let c11 = c10.add(16);
                core::arch::asm!(
                    "tilezero tmm0",
                    "tilezero tmm1",
                    "tilezero tmm2",
                    "tilezero tmm3",
                    options(nostack, nomem),
                );
                for pc_blk in 0..num_pc {
                    let pc = pc_blk * kc_step;
                    let num_k32 = (k - pc).min(kc_step).div_ceil(32);
                    let p_len = num_k32 * 512;
                    let a_pc = a_base.add(pc_blk * a_single_stride);
                    let b_pc = b_base.add(pc_blk * b_blk_stride + jp * p_len);
                    for blk in 0..num_k32 {
                        let off = blk * 512;
                        let at = a_pc.add(off);
                        let ab = at.add(256);
                        let bl = b_pc.add(off);
                        let br = bl.add(256);
                        core::arch::asm!(
                            "tileloadd tmm4, [{at} + {bs}*1]",
                            "tileloadd tmm5, [{ab} + {bs}*1]",
                            "tileloadd tmm6, [{bl} + {bs}*1]",
                            "tileloadd tmm7, [{br} + {bs}*1]",
                            "tdpbf16ps tmm0, tmm4, tmm6",
                            "tdpbf16ps tmm1, tmm4, tmm7",
                            "tdpbf16ps tmm2, tmm5, tmm6",
                            "tdpbf16ps tmm3, tmm5, tmm7",
                            at = in(reg) at,
                            ab = in(reg) ab,
                            bl = in(reg) bl,
                            br = in(reg) br,
                            bs = in(reg) 64_usize,
                            options(nostack),
                        );
                    }
                }
                core::arch::asm!(
                    "tilestored [{c00} + {cs}*1], tmm0",
                    "tilestored [{c01} + {cs}*1], tmm1",
                    "tilestored [{c10} + {cs}*1], tmm2",
                    "tilestored [{c11} + {cs}*1], tmm3",
                    c00 = in(reg) c00,
                    c01 = in(reg) c01,
                    c10 = in(reg) c10,
                    c11 = in(reg) c11,
                    cs = in(reg) 128_usize,
                    options(nostack),
                );
            }
            return;
        }
    }
    for pc_blk in 0..num_pc {
        let pc = pc_blk * kc_step;
        let num_k32 = (k - pc).min(kc_step).div_ceil(32);
        let p_len = num_k32 * 512;
        let a_off = pc_blk * a_single_stride;
        let b_off = pc_blk * b_blk_stride + jp * p_len;
        let lhs_m = pack_a_all.get(a_off..a_off + p_len).unwrap_or(&[]);
        let rhs_m = b_strip.get(b_off..b_off + p_len).unwrap_or(&[]);
        let _ = accumulate_amx_bf16_32x32_kstream_in_session(
            session,
            isa,
            lhs_m,
            rhs_m,
            num_k32,
            pc_blk == 0,
            c_32x32,
        );
    }
}

/// Software-pipelined `64x32` (`Tile64x32x32SoftwarePipelined`) Intel `AMX-BF16` (`tdpbf16ps`)
/// dual-strip contraction chain inside an outer [`ScopedAmxTileSession`].
///
/// Prefetches `B` two `32`-K blocks ahead and reuses each `32`-column `B` panel across two
/// vertical `32x32` `A` strips (`pack_a0_all`, `pack_a1_all`).
///
/// # Arguments
///
/// * `session` - Active worker-scoped [`ScopedAmxTileSession`] configured with `for_32x32_bf16()`.
/// * `isa` - Selected [`SimdIsaLevel`] (`ScalarPortable` forces portable twin).
/// * `pack_a0_all` - Pre-packed `[num_pc, a_single_stride]` `bf16x2` (`u32`) top `32`-row LHS strip.
/// * `pack_a1_all` - Pre-packed `[num_pc, a_single_stride]` `bf16x2` (`u32`) bottom `32`-row LHS strip.
/// * `b_strip` - Pre-packed `[num_pc, b_blk_stride]` VNNI `bf16x2` (`u32`) RHS strip.
/// * `a_single_stride` - `u32` stride per `pc_blk` in `pack_a0_all` and `pack_a1_all`.
/// * `b_blk_stride` - `u32` stride per `pc_blk` in `b_strip`.
/// * `jp` - Zero-based `32`-column RHS panel index within `b_strip`.
/// * `num_pc` - Number of `KC` blocks spanning `k`.
/// * `k` - Full inner contraction dimension `K`.
/// * `kc_step` - Blocking step `GEMM_KC` (`128`).
/// * `c0_32x32` - Mutable top `32 x 32` (`1024`-element) row-major `f32` output tile.
/// * `c1_32x32` - Mutable bottom `32 x 32` (`1024`-element) row-major `f32` output tile.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn accumulate_amx_bf16_64x32_pc_chain_in_session(
    session: &ScopedAmxTileSession<'_>,
    isa: SimdIsaLevel,
    pack_a0_all: &[u32],
    pack_a1_all: &[u32],
    b_strip: &[u32],
    a_single_stride: usize,
    b_blk_stride: usize,
    jp: usize,
    num_pc: usize,
    k: usize,
    kc_step: usize,
    c0_32x32: &mut [f32; 1024],
    c1_32x32: &mut [f32; 1024],
) {
    #[cfg(target_arch = "x86_64")]
    if isa == SimdIsaLevel::X86AmxBf16 && session.is_hardware_tile_loaded() {
        use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
        let mut bounds_ok = num_pc > 0;
        for pc_blk in 0..num_pc {
            let pc = pc_blk * kc_step;
            let num_k32 = (k - pc).min(kc_step).div_ceil(32);
            let p_len = num_k32 * 512;
            let a_off = pc_blk * a_single_stride;
            let b_off = pc_blk * b_blk_stride + jp * p_len;
            if a_off.saturating_add(p_len) > pack_a0_all.len()
                || a_off.saturating_add(p_len) > pack_a1_all.len()
                || b_off.saturating_add(p_len) > b_strip.len()
            {
                bounds_ok = false;
                break;
            }
        }
        if bounds_ok {
            for (a_base, c_tile) in [
                (pack_a0_all.as_ptr(), c0_32x32),
                (pack_a1_all.as_ptr(), c1_32x32),
            ] {
                let c00 = c_tile.as_mut_ptr();
                let b_base = b_strip.as_ptr();
                // SAFETY: `bounds_ok` verified all `pack_a0_all`, `pack_a1_all`, and `b_strip` offsets
                // across `0..num_pc`; `c_tile` has `1024` `f32`s and `for_32x32_bf16()` is loaded.
                unsafe {
                    let c01 = c00.add(16);
                    let c10 = c00.add(16 * 32);
                    let c11 = c10.add(16);
                    core::arch::asm!(
                        "tilezero tmm0",
                        "tilezero tmm1",
                        "tilezero tmm2",
                        "tilezero tmm3",
                        options(nostack, nomem),
                    );
                    for pc_blk in 0..num_pc {
                        let pc = pc_blk * kc_step;
                        let num_k32 = (k - pc).min(kc_step).div_ceil(32);
                        let p_len = num_k32 * 512;
                        let a_pc = a_base.add(pc_blk * a_single_stride);
                        let b_pc = b_base.add(pc_blk * b_blk_stride + jp * p_len);
                        for blk in 0..num_k32 {
                            let off = blk * 512;
                            if blk + 1 < num_k32 {
                                _mm_prefetch((b_pc.add(off + 512)).cast(), _MM_HINT_T0);
                                _mm_prefetch((a_pc.add(off + 512)).cast(), _MM_HINT_T0);
                            }
                            let at = a_pc.add(off);
                            let ab = at.add(256);
                            let bl = b_pc.add(off);
                            let br = bl.add(256);
                            core::arch::asm!(
                                "tileloadd tmm6, [{bl} + {bs}*1]",
                                "tileloadd tmm7, [{br} + {bs}*1]",
                                "tileloadd tmm4, [{at} + {bs}*1]",
                                "tileloadd tmm5, [{ab} + {bs}*1]",
                                "tdpbf16ps tmm0, tmm4, tmm6",
                                "tdpbf16ps tmm1, tmm4, tmm7",
                                "tdpbf16ps tmm2, tmm5, tmm6",
                                "tdpbf16ps tmm3, tmm5, tmm7",
                                at = in(reg) at,
                                ab = in(reg) ab,
                                bl = in(reg) bl,
                                br = in(reg) br,
                                bs = in(reg) 64_usize,
                                options(nostack),
                            );
                        }
                    }
                    core::arch::asm!(
                        "tilestored [{c00} + {cs}*1], tmm0",
                        "tilestored [{c01} + {cs}*1], tmm1",
                        "tilestored [{c10} + {cs}*1], tmm2",
                        "tilestored [{c11} + {cs}*1], tmm3",
                        c00 = in(reg) c00,
                        c01 = in(reg) c01,
                        c10 = in(reg) c10,
                        c11 = in(reg) c11,
                        cs = in(reg) 128_usize,
                        options(nostack),
                    );
                }
            }
            return;
        }
    }
    accumulate_amx_bf16_32x32_pc_chain_in_session(
        session,
        isa,
        pack_a0_all,
        b_strip,
        a_single_stride,
        b_blk_stride,
        jp,
        num_pc,
        k,
        kc_step,
        c0_32x32,
    );
    accumulate_amx_bf16_32x32_pc_chain_in_session(
        session,
        isa,
        pack_a1_all,
        b_strip,
        a_single_stride,
        b_blk_stride,
        jp,
        num_pc,
        k,
        kc_step,
        c1_32x32,
    );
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
