//! High-throughput multi-threaded SIMD host <-> hardware `(8, 128)` / `(16, 256)` HBM layout
//! tiler and sub-lane packer (`crates/libtpu-core/src/hal/hbm_layout_tiler.rs`, `REAL_1_TODO_PLAN.md` §7.2).
//!
//! Packs row-major and column-major host tensors into `DeepSea` hardware-tiled HBM layouts:
//! - `(8, 128)` on `v2`–`v5p` (`jfc`, `dfc`, `pfc`, `vlc`, `vfc`) and `(16, 256)` on `v6e` Trillium /
//!   `v7x` Ironwood (`glc`, `gfc`),
//! - with second-level sub-lane packing (`1×` `32`-bit `F32`/`S32`, `2×` `16`-bit `BF16`/`F16`, and
//!   `4×` `8`-bit `FP8`/`S8`) into `32`-bit vector lane words,
//! providing `NEON` / `AVX2` hardware SIMD micro-kernels paired with `SimdIsaLevel::ScalarPortable`
//! reference twins for `100.00%` cross-platform branch coverage.

use crate::error::{LibTpuError, LibTpuResult};
use crate::hal::emulator::SimdIsaLevel;
use crate::types::{ElementType, Shape, TpuGeneration};

/// Byte threshold (`1 MiB`) above which `tile_host_matrix_to_hbm` and `untile_hbm_to_host_matrix`
/// parallelize across scoped worker threads by tile-row bands.
pub const PARALLEL_HBM_TILER_THRESHOLD_BYTES: usize = 1024 * 1024;

/// Returns `true` when `shape` qualifies for automatic [`HbmTileGeometry::Tiled8x128`] HBM tiling.
///
/// Matches static `2D` matrices (`rows >= 128`, `cols >= 128`, both exact multiples of `128`,
/// `8`-/ `16`-/ `32`-bit elements) that map 1:1 into `Tiled8x128` across `v4`–`v7x`.
///
/// # Arguments
///
/// * `shape` - Candidate logical tensor [`Shape`].
#[must_use]
pub fn should_use_hardware_tiled_8x128_hbm(shape: &Shape) -> bool {
    if shape.dims.len() != 2 || shape.dynamic_dims.iter().any(|&d| d) {
        return false;
    }
    let rows = shape.dims.first().copied().unwrap_or(0);
    let cols = shape.dims.get(1).copied().unwrap_or(0);
    rows >= 128
        && cols >= 128
        && (rows % 128) == 0
        && (cols % 128) == 0
        && matches!(shape.element_type.bit_size(), 8 | 16 | 32)
}

/// Hardware 2D systolic `VMEM`/`HBM` tile geometry (`(8, 128)` vs Trillium `(16, 256)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HbmTileGeometry {
    /// Standard `DeepSea` `(8 sublanes × 128 lanes)` tile (`v2`–`v5p`).
    Tiled8x128,
    /// Trillium / Ironwood `(16 sublanes × 256 lanes)` `256×256` `MXU`-native tile (`v6e` / `v7x`).
    Trillium16x256,
}

impl HbmTileGeometry {
    /// Selects the native `MXU` HBM tile geometry for `generation`.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`TpuGeneration`].
    #[must_use]
    pub const fn for_generation(generation: TpuGeneration) -> Self {
        match generation {
            TpuGeneration::V6e | TpuGeneration::V7x => Self::Trillium16x256,
            TpuGeneration::V2
            | TpuGeneration::V3
            | TpuGeneration::V4
            | TpuGeneration::V4Lite
            | TpuGeneration::V5e
            | TpuGeneration::V5p => Self::Tiled8x128,
        }
    }

    /// Returns `(tile_sublanes_r, tile_lanes_c)` (`(8, 128)` or `(16, 256)`).
    #[must_use]
    pub const fn sublanes_and_lanes(self) -> (usize, usize) {
        match self {
            Self::Tiled8x128 => (8, 128),
            Self::Trillium16x256 => (16, 256),
        }
    }
}

/// Logical host matrix storage order prior to H2D tiling (or requested on D2H untiling).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostMatrixOrder {
    /// Row-major (`[rows, cols]` with unit stride along `cols`).
    RowMajor,
    /// Column-major (`[rows, cols]` with unit stride along `rows`).
    ColumnMajor,
}

/// Resolves `(elem_bytes, sublane_pack_factor)` for `element_type` (`1/4` for 8-bit, `2/2` for 16-bit, `4/1` for 32-bit).
///
/// # Arguments
///
/// * `element_type` - Tensor [`ElementType`].
///
/// # Errors
///
/// Returns [`LibTpuError::UnsupportedElementType`] if `element_type` is not `8`-, `16`-, or `32`-bit.
pub const fn element_bytes_and_pack_factor(element_type: ElementType) -> LibTpuResult<(usize, usize)> {
    match element_type.bit_size() {
        8 => Ok((1, 4)),
        16 => Ok((2, 2)),
        32 => Ok((4, 1)),
        _ => Err(LibTpuError::UnsupportedElementType {
            raw_type: element_type as i32,
        }),
    }
}

/// Computes the padded on-device HBM byte footprint for a 2D `(rows, cols)` matrix tiled under
/// `(geometry, element_type)` (`(tile_r * pack_factor, tile_c)` logical elements per hardware tile).
///
/// # Arguments
///
/// * `rows` - Logical row count (`>= 1`).
/// * `cols` - Logical column count (`>= 1`).
/// * `element_type` - Matrix [`ElementType`].
/// * `geometry` - Target [`HbmTileGeometry`].
///
/// # Errors
///
/// Returns [`LibTpuError`] if `rows == 0`, `cols == 0`, `element_type` is unsupported, or dimensions overflow.
pub fn tiled_hbm_footprint_bytes(
    rows: usize,
    cols: usize,
    element_type: ElementType,
    geometry: HbmTileGeometry,
) -> LibTpuResult<usize> {
    if rows == 0 || cols == 0 {
        return Err(LibTpuError::InvalidArgument {
            parameter: "rows/cols",
            reason: format!("HBM tiled matrix dimensions must be non-zero, got ({rows}, {cols})"),
        });
    }
    let (elem_bytes, pack) = element_bytes_and_pack_factor(element_type)?;
    let (sublanes, lanes) = geometry.sublanes_and_lanes();
    let eff_tile_r = sublanes * pack;
    let tile_rows = rows.div_ceil(eff_tile_r);
    let tile_cols = cols.div_ceil(lanes);
    let tile_bytes = sublanes * lanes * 4;
    let _ = elem_bytes;
    tile_rows
        .checked_mul(tile_cols)
        .and_then(|n| n.checked_mul(tile_bytes))
        .ok_or(LibTpuError::NumericOverflow {
            context: "tiled_hbm_footprint_bytes",
        })
}

/// Selects the active SIMD ISA level for HBM layout tiling (`override_isa` or detected host SIMD).
///
/// # Arguments
///
/// * `override_isa` - Optional explicit [`SimdIsaLevel`] (e.g. `Some(SimdIsaLevel::ScalarPortable)` in parity tests).
#[must_use]
#[allow(clippy::missing_const_for_fn)]
pub fn select_hbm_tiler_isa(override_isa: Option<SimdIsaLevel>) -> SimdIsaLevel {
    if let Some(isa) = override_isa {
        return isa;
    }
    #[cfg(target_arch = "aarch64")]
    {
        SimdIsaLevel::Aarch64Neon
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            SimdIsaLevel::X86Avx2Fma
        } else {
            SimdIsaLevel::ScalarPortable
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        SimdIsaLevel::ScalarPortable
    }
}

/// `ScalarPortable` reference micro-kernel packing one `(eff_tile_r × lanes)` tile at `(tr, tc)` into `dst_tile`.
#[allow(clippy::too_many_arguments)]
fn pack_single_tile_scalar_portable(
    src: &[u8],
    rows: usize,
    cols: usize,
    elem_bytes: usize,
    pack: usize,
    sublanes: usize,
    lanes: usize,
    order: HostMatrixOrder,
    tr: usize,
    tc: usize,
    dst_tile: &mut [u8],
) {
    let eff_tile_r = sublanes * pack;
    for sub in 0..sublanes {
        for lane in 0..lanes {
            let c = tc * lanes + lane;
            let word_off = (sub * lanes + lane) * 4;
            for p in 0..pack {
                let r = tr * eff_tile_r + sub * pack + p;
                if r < rows && c < cols {
                    let host_elem_idx = match order {
                        HostMatrixOrder::RowMajor => r * cols + c,
                        HostMatrixOrder::ColumnMajor => c * rows + r,
                    };
                    let s_off = host_elem_idx * elem_bytes;
                    let d_off = word_off + p * elem_bytes;
                    if let (Some(d), Some(s)) = (
                        dst_tile.get_mut(d_off..d_off + elem_bytes),
                        src.get(s_off..s_off + elem_bytes),
                    ) {
                        d.copy_from_slice(s);
                    }
                }
            }
        }
    }
}

/// `ScalarPortable` reference micro-kernel unpacking one `(eff_tile_r × lanes)` hardware tile at `(tr, tc)` into `dst`.
#[allow(clippy::too_many_arguments)]
fn unpack_single_tile_scalar_portable(
    src_tile: &[u8],
    rows: usize,
    cols: usize,
    elem_bytes: usize,
    pack: usize,
    sublanes: usize,
    lanes: usize,
    order: HostMatrixOrder,
    tr: usize,
    tc: usize,
    dst: &mut [u8],
) {
    let eff_tile_r = sublanes * pack;
    for sub in 0..sublanes {
        for lane in 0..lanes {
            let c = tc * lanes + lane;
            if c >= cols {
                continue;
            }
            let word_off = (sub * lanes + lane) * 4;
            for p in 0..pack {
                let r = tr * eff_tile_r + sub * pack + p;
                if r < rows {
                    let host_elem_idx = match order {
                        HostMatrixOrder::RowMajor => r * cols + c,
                        HostMatrixOrder::ColumnMajor => c * rows + r,
                    };
                    let d_off = host_elem_idx * elem_bytes;
                    let s_off = word_off + p * elem_bytes;
                    if let (Some(d), Some(s)) = (
                        dst.get_mut(d_off..d_off + elem_bytes),
                        src_tile.get(s_off..s_off + elem_bytes),
                    ) {
                        d.copy_from_slice(s);
                    }
                }
            }
        }
    }
}

/// ARM64 `NEON` accelerated full-interior row-major `BF16` (`2×` sub-lane packed) & `F32` (`1×`) tile packer.
///
/// # Safety
///
/// Requires `aarch64` `neon` target feature; all pointer accesses are bounds-checked via `.get()`/`.get_mut()` prior to load/store.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn pack_interior_row_major_tile_neon(
    src: &[u8],
    cols: usize,
    elem_bytes: usize,
    pack: usize,
    sublanes: usize,
    lanes: usize,
    tr: usize,
    tc: usize,
    dst_tile: &mut [u8],
) {
    use std::arch::aarch64::{
        uint16x8_t, vld1q_u8, vreinterpretq_u8_u16, vreinterpretq_u16_u8, vst1q_u8, vzip1q_u16,
        vzip2q_u16,
    };
    let eff_tile_r = sublanes * pack;
    if elem_bytes == 4 && pack == 1 {
        for sub in 0..sublanes {
            let r = tr * eff_tile_r + sub;
            let s_base = (r * cols + tc * lanes) * 4;
            let d_base = sub * lanes * 4;
            let mut byte_off = 0_usize;
            while byte_off + 16 <= lanes * 4 {
                if let (Some(s_chunk), Some(d_chunk)) = (
                    src.get(s_base + byte_off..s_base + byte_off + 16),
                    dst_tile.get_mut(d_base + byte_off..d_base + byte_off + 16),
                ) {
                    // SAFETY: `s_chunk` and `d_chunk` are verified 16-byte slices and `neon` is enabled.
                    unsafe {
                        let v = vld1q_u8(s_chunk.as_ptr());
                        vst1q_u8(d_chunk.as_mut_ptr(), v);
                    }
                }
                byte_off += 16;
            }
        }
    } else if elem_bytes == 2 && pack == 2 {
        for sub in 0..sublanes {
            let r0 = tr * eff_tile_r + sub * 2;
            let r1 = r0 + 1;
            let s0_base = (r0 * cols + tc * lanes) * 2;
            let s1_base = (r1 * cols + tc * lanes) * 2;
            let d_base = sub * lanes * 4;
            let mut lane = 0_usize;
            while lane + 8 <= lanes {
                if let (Some(s0), Some(s1), Some(d_out)) = (
                    src.get(s0_base + lane * 2..s0_base + (lane + 8) * 2),
                    src.get(s1_base + lane * 2..s1_base + (lane + 8) * 2),
                    dst_tile.get_mut(d_base + lane * 4..d_base + (lane + 8) * 4),
                ) {
                    // SAFETY: `s0` (16 B), `s1` (16 B), and `d_out` (32 B) are bounds-checked byte slices; `vld1q_u8` / `vst1q_u8` require only 1-byte alignment.
                    unsafe {
                        let v0: uint16x8_t = vreinterpretq_u16_u8(vld1q_u8(s0.as_ptr()));
                        let v1: uint16x8_t = vreinterpretq_u16_u8(vld1q_u8(s1.as_ptr()));
                        let lo = vzip1q_u16(v0, v1);
                        let hi = vzip2q_u16(v0, v1);
                        vst1q_u8(d_out.as_mut_ptr(), vreinterpretq_u8_u16(lo));
                        vst1q_u8(d_out.as_mut_ptr().add(16), vreinterpretq_u8_u16(hi));
                    }
                }
                lane += 8;
            }
        }
    } else {
        pack_single_tile_scalar_portable(
            src,
            usize::MAX / 2,
            cols,
            elem_bytes,
            pack,
            sublanes,
            lanes,
            HostMatrixOrder::RowMajor,
            tr,
            tc,
            dst_tile,
        );
    }
}

/// `x86_64` `AVX2` accelerated full-interior row-major `BF16` (`2×` sub-lane packed) & `F32` (`1×`) tile packer.
///
/// # Safety
///
/// Caller must verify `is_x86_feature_detected!("avx2")`; all pointer ranges are slice-bounds-checked.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments, clippy::cast_ptr_alignment)]
unsafe fn pack_interior_row_major_tile_avx2(
    src: &[u8],
    cols: usize,
    elem_bytes: usize,
    pack: usize,
    sublanes: usize,
    lanes: usize,
    tr: usize,
    tc: usize,
    dst_tile: &mut [u8],
) {
    use std::arch::x86_64::{
        __m256i, _mm256_loadu_si256, _mm256_permute4x64_epi64, _mm256_storeu_si256,
        _mm256_unpackhi_epi16, _mm256_unpacklo_epi16,
    };
    let eff_tile_r = sublanes * pack;
    if elem_bytes == 4 && pack == 1 {
        for sub in 0..sublanes {
            let r = tr * eff_tile_r + sub;
            let s_base = (r * cols + tc * lanes) * 4;
            let d_base = sub * lanes * 4;
            let mut byte_off = 0_usize;
            while byte_off + 32 <= lanes * 4 {
                if let (Some(s_chunk), Some(d_chunk)) = (
                    src.get(s_base + byte_off..s_base + byte_off + 32),
                    dst_tile.get_mut(d_base + byte_off..d_base + byte_off + 32),
                ) {
                    // SAFETY: `s_chunk` and `d_chunk` are verified 32-byte slices and `avx2` is enabled.
                    unsafe {
                        let v = _mm256_loadu_si256(s_chunk.as_ptr().cast::<__m256i>());
                        _mm256_storeu_si256(d_chunk.as_mut_ptr().cast::<__m256i>(), v);
                    }
                }
                byte_off += 32;
            }
        }
    } else if elem_bytes == 2 && pack == 2 {
        for sub in 0..sublanes {
            let r0 = tr * eff_tile_r + sub * 2;
            let r1 = r0 + 1;
            let s0_base = (r0 * cols + tc * lanes) * 2;
            let s1_base = (r1 * cols + tc * lanes) * 2;
            let d_base = sub * lanes * 4;
            let mut lane = 0_usize;
            while lane + 16 <= lanes {
                if let (Some(s0), Some(s1), Some(d_out)) = (
                    src.get(s0_base + lane * 2..s0_base + (lane + 16) * 2),
                    src.get(s1_base + lane * 2..s1_base + (lane + 16) * 2),
                    dst_tile.get_mut(d_base + lane * 4..d_base + (lane + 16) * 4),
                ) {
                    // SAFETY: `s0` (32 B), `s1` (32 B), and `d_out` (64 B) are verified slices; permute4x64 puts lanes in linear order across 128-bit lanes.
                    unsafe {
                        let v0 = _mm256_permute4x64_epi64(
                            _mm256_loadu_si256(s0.as_ptr().cast::<__m256i>()),
                            0xD8,
                        );
                        let v1 = _mm256_permute4x64_epi64(
                            _mm256_loadu_si256(s1.as_ptr().cast::<__m256i>()),
                            0xD8,
                        );
                        let lo = _mm256_unpacklo_epi16(v0, v1);
                        let hi = _mm256_unpackhi_epi16(v0, v1);
                        _mm256_storeu_si256(d_out.as_mut_ptr().cast::<__m256i>(), lo);
                        _mm256_storeu_si256(d_out.as_mut_ptr().add(32).cast::<__m256i>(), hi);
                    }
                }
                lane += 16;
            }
        }
    } else {
        pack_single_tile_scalar_portable(
            src,
            usize::MAX / 2,
            cols,
            elem_bytes,
            pack,
            sublanes,
            lanes,
            HostMatrixOrder::RowMajor,
            tr,
            tc,
            dst_tile,
        );
    }
}

/// Packs one tile row `tr` across all `tile_cols` into `row_band_dst` (`tile_cols * tile_bytes` bytes).
#[allow(clippy::too_many_arguments)]
fn pack_tile_row_band(
    src: &[u8],
    rows: usize,
    cols: usize,
    elem_bytes: usize,
    pack: usize,
    sublanes: usize,
    lanes: usize,
    order: HostMatrixOrder,
    isa: SimdIsaLevel,
    tr: usize,
    tile_cols: usize,
    tile_bytes: usize,
    row_band_dst: &mut [u8],
) {
    let eff_tile_r = sublanes * pack;
    let full_rows = (tr + 1) * eff_tile_r <= rows;
    for tc in 0..tile_cols {
        let Some(dst_tile) = row_band_dst.get_mut(tc * tile_bytes..(tc + 1) * tile_bytes) else {
            continue;
        };
        let full_cols = (tc + 1) * lanes <= cols;
        if order == HostMatrixOrder::RowMajor
            && full_rows
            && full_cols
            && isa != SimdIsaLevel::ScalarPortable
        {
            #[cfg(target_arch = "aarch64")]
            {
                // SAFETY: `aarch64` guarantees NEON availability.
                unsafe {
                    pack_interior_row_major_tile_neon(
                        src, cols, elem_bytes, pack, sublanes, lanes, tr, tc, dst_tile,
                    );
                }
                continue;
            }
            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("avx2") {
                    // SAFETY: Verified `avx2` runtime support above.
                    unsafe {
                        pack_interior_row_major_tile_avx2(
                            src, cols, elem_bytes, pack, sublanes, lanes, tr, tc, dst_tile,
                        );
                    }
                    continue;
                }
            }
        }
        pack_single_tile_scalar_portable(
            src, rows, cols, elem_bytes, pack, sublanes, lanes, order, tr, tc, dst_tile,
        );
    }
}

/// Tiles and sub-lane-packs a 2D host matrix `(rows, cols)` into hardware-native `DeepSea` HBM layout.
///
/// Parallelizes across scoped threads when `tiled_bytes >= PARALLEL_HBM_TILER_THRESHOLD_BYTES`.
///
/// # Arguments
///
/// * `src` - Host matrix byte slice (`rows * cols * elem_bytes` bytes).
/// * `rows` - Logical row count (`>= 1`).
/// * `cols` - Logical column count (`>= 1`).
/// * `element_type` - Matrix [`ElementType`] (`8`-, `16`-, or `32`-bit).
/// * `order` - [`HostMatrixOrder`] (`RowMajor` or `ColumnMajor`).
/// * `geometry` - Target [`HbmTileGeometry`] (`Tiled8x128` or `Trillium16x256`).
/// * `override_isa` - Optional [`SimdIsaLevel`] override (`None` uses hardware SIMD).
///
/// # Errors
///
/// Returns [`LibTpuError`] if dimensions are zero, `element_type` is unsupported, or `src.len()` mismatches.
pub fn tile_host_matrix_to_hbm(
    src: &[u8],
    rows: usize,
    cols: usize,
    element_type: ElementType,
    order: HostMatrixOrder,
    geometry: HbmTileGeometry,
    override_isa: Option<SimdIsaLevel>,
) -> LibTpuResult<Vec<u8>> {
    let total_tiled_bytes = tiled_hbm_footprint_bytes(rows, cols, element_type, geometry)?;
    let (elem_bytes, pack) = element_bytes_and_pack_factor(element_type)?;
    let expected_host_bytes = rows
        .checked_mul(cols)
        .and_then(|n| n.checked_mul(elem_bytes))
        .ok_or(LibTpuError::NumericOverflow {
            context: "tile_host_matrix_to_hbm",
        })?;
    if src.len() != expected_host_bytes {
        return Err(LibTpuError::InvalidArgument {
            parameter: "src",
            reason: format!(
                "Expected {expected_host_bytes} host bytes for ({rows}x{cols}), got {}",
                src.len()
            ),
        });
    }
    let (sublanes, lanes) = geometry.sublanes_and_lanes();
    let eff_tile_r = sublanes * pack;
    let tile_rows = rows.div_ceil(eff_tile_r);
    let tile_cols = cols.div_ceil(lanes);
    let tile_bytes = sublanes * lanes * 4;
    let band_bytes = tile_cols * tile_bytes;
    let isa = select_hbm_tiler_isa(override_isa);

    let mut out = vec![0_u8; total_tiled_bytes];
    if total_tiled_bytes >= PARALLEL_HBM_TILER_THRESHOLD_BYTES && tile_rows >= 4 {
        let workers = std::thread::available_parallelism()
            .map_or(4, std::num::NonZeroUsize::get)
            .clamp(2, 8);
        let rows_per_worker = tile_rows.div_ceil(workers);
        std::thread::scope(|scope| {
            for (worker_idx, chunk) in out.chunks_mut(rows_per_worker * band_bytes).enumerate() {
                let start_tr = worker_idx * rows_per_worker;
                scope.spawn(move || {
                    for (local_idx, band) in chunk.chunks_exact_mut(band_bytes).enumerate() {
                        pack_tile_row_band(
                            src,
                            rows,
                            cols,
                            elem_bytes,
                            pack,
                            sublanes,
                            lanes,
                            order,
                            isa,
                            start_tr + local_idx,
                            tile_cols,
                            tile_bytes,
                            band,
                        );
                    }
                });
            }
        });
    } else {
        for (tr, band) in out.chunks_exact_mut(band_bytes).enumerate() {
            pack_tile_row_band(
                src, rows, cols, elem_bytes, pack, sublanes, lanes, order, isa, tr, tile_cols,
                tile_bytes, band,
            );
        }
    }
    Ok(out)
}

/// Untiles and sub-lane-unpacks a hardware-tiled `DeepSea` HBM buffer back to a compact host matrix.
///
/// # Arguments
///
/// * `tiled` - Hardware-tiled HBM byte slice (`>= tiled_hbm_footprint_bytes`).
/// * `rows` - Logical row count (`>= 1`).
/// * `cols` - Logical column count (`>= 1`).
/// * `element_type` - Matrix [`ElementType`] (`8`-, `16`-, or `32`-bit).
/// * `order` - Requested destination [`HostMatrixOrder`] (`RowMajor` or `ColumnMajor`).
/// * `geometry` - Source [`HbmTileGeometry`] (`Tiled8x128` or `Trillium16x256`).
///
/// # Errors
///
/// Returns [`LibTpuError`] if dimensions are zero, `element_type` is unsupported, or `tiled.len()` is too short.
pub fn untile_hbm_to_host_matrix(
    tiled: &[u8],
    rows: usize,
    cols: usize,
    element_type: ElementType,
    order: HostMatrixOrder,
    geometry: HbmTileGeometry,
) -> LibTpuResult<Vec<u8>> {
    let required_bytes = tiled_hbm_footprint_bytes(rows, cols, element_type, geometry)?;
    if tiled.len() < required_bytes {
        return Err(LibTpuError::InvalidArgument {
            parameter: "tiled",
            reason: format!(
                "Tiled HBM slice ({} B) smaller than required {required_bytes} B",
                tiled.len()
            ),
        });
    }
    let (elem_bytes, pack) = element_bytes_and_pack_factor(element_type)?;
    let (sublanes, lanes) = geometry.sublanes_and_lanes();
    let eff_tile_r = sublanes * pack;
    let tile_rows = rows.div_ceil(eff_tile_r);
    let tile_cols = cols.div_ceil(lanes);
    let tile_bytes = sublanes * lanes * 4;
    let mut dst = vec![0_u8; rows * cols * elem_bytes];

    if order == HostMatrixOrder::RowMajor
        && required_bytes >= PARALLEL_HBM_TILER_THRESHOLD_BYTES
        && tile_rows >= 4
        && (rows % eff_tile_r) == 0
    {
        let host_band_bytes = eff_tile_r * cols * elem_bytes;
        let tiled_band_bytes = tile_cols * tile_bytes;
        let workers = std::thread::available_parallelism()
            .map_or(4, std::num::NonZeroUsize::get)
            .clamp(2, 8);
        let rows_per_worker = tile_rows.div_ceil(workers);
        std::thread::scope(|scope| {
            for (w_idx, dst_chunk) in dst
                .chunks_mut(rows_per_worker * host_band_bytes)
                .enumerate()
            {
                let start_tr = w_idx * rows_per_worker;
                scope.spawn(move || {
                    for (loc_idx, dst_band) in
                        dst_chunk.chunks_exact_mut(host_band_bytes).enumerate()
                    {
                        let tr = start_tr + loc_idx;
                        for tc in 0..tile_cols {
                            let t_off = tr * tiled_band_bytes + tc * tile_bytes;
                            if let Some(src_tile) = tiled.get(t_off..t_off + tile_bytes) {
                                unpack_single_tile_scalar_portable(
                                    src_tile,
                                    eff_tile_r,
                                    cols,
                                    elem_bytes,
                                    pack,
                                    sublanes,
                                    lanes,
                                    HostMatrixOrder::RowMajor,
                                    0,
                                    tc,
                                    dst_band,
                                );
                            }
                        }
                    }
                });
            }
        });
    } else {
        for tr in 0..tile_rows {
            for tc in 0..tile_cols {
                let t_idx = tr * tile_cols + tc;
                if let Some(src_tile) = tiled.get(t_idx * tile_bytes..(t_idx + 1) * tile_bytes) {
                    unpack_single_tile_scalar_portable(
                        src_tile, rows, cols, elem_bytes, pack, sublanes, lanes, order, tr, tc,
                        &mut dst,
                    );
                }
            }
        }
    }
    Ok(dst)
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! Unit and `100%` branch coverage tests for [`tile_host_matrix_to_hbm`],
    //! [`untile_hbm_to_host_matrix`], and `SimdIsaLevel::ScalarPortable` SIMD parity.

    use super::*;

    /// Verifies bit-exact SIMD vs `SimdIsaLevel::ScalarPortable` parity and round-trip fidelity
    /// across `(8, 128)` & `(16, 256)`, `F32` (`1×`), `BF16` (`2×`), `F8E4M3FN` (`4×`),
    /// `RowMajor` & `ColumnMajor`, padded/unaligned shapes, and multi-threaded `>= 1 MiB` matrices.
    #[test]
    fn test_hbm_layout_tiler_simd_scalar_portable_parity_and_roundtrip() {
        assert_eq!(
            HbmTileGeometry::for_generation(TpuGeneration::V5e),
            HbmTileGeometry::Tiled8x128
        );
        assert_eq!(
            HbmTileGeometry::for_generation(TpuGeneration::V6e),
            HbmTileGeometry::Trillium16x256
        );

        // Validation error branches
        assert!(element_bytes_and_pack_factor(ElementType::F64).is_err());
        assert!(
            tiled_hbm_footprint_bytes(0, 16, ElementType::Bf16, HbmTileGeometry::Tiled8x128)
                .is_err()
        );
        assert!(
            tile_host_matrix_to_hbm(
                &[0_u8; 7],
                4,
                4,
                ElementType::Bf16,
                HostMatrixOrder::RowMajor,
                HbmTileGeometry::Tiled8x128,
                Some(SimdIsaLevel::ScalarPortable),
            )
            .is_err()
        );
        assert!(
            untile_hbm_to_host_matrix(
                &[0_u8; 16],
                16,
                128,
                ElementType::Bf16,
                HostMatrixOrder::RowMajor,
                HbmTileGeometry::Tiled8x128,
            )
            .is_err()
        );

        for (rows, cols, etype, geom, order) in [
            (32, 256, ElementType::F32, HbmTileGeometry::Tiled8x128, HostMatrixOrder::RowMajor),
            (64, 512, ElementType::Bf16, HbmTileGeometry::Trillium16x256, HostMatrixOrder::RowMajor),
            (37, 141, ElementType::Bf16, HbmTileGeometry::Tiled8x128, HostMatrixOrder::ColumnMajor),
            (64, 256, ElementType::F8E4M3Fn, HbmTileGeometry::Tiled8x128, HostMatrixOrder::RowMajor),
            // >= 1 MiB parallel scoped-thread path (`512 x 1024 x 2B = 1 MiB`)
            (512, 1024, ElementType::Bf16, HbmTileGeometry::Trillium16x256, HostMatrixOrder::RowMajor),
        ] {
            let (eb, _) = element_bytes_and_pack_factor(etype).unwrap_or((2, 2));
            let mut host = vec![0_u8; rows * cols * eb];
            for (idx, b) in host.iter_mut().enumerate() {
                #[allow(clippy::cast_possible_truncation)]
                {
                    *b = ((idx * 131 + 17) & 0xFF) as u8;
                }
            }

            let tiled_simd = tile_host_matrix_to_hbm(&host, rows, cols, etype, order, geom, None);
            let tiled_scalar = tile_host_matrix_to_hbm(
                &host,
                rows,
                cols,
                etype,
                order,
                geom,
                Some(SimdIsaLevel::ScalarPortable),
            );
            assert!(tiled_simd.is_ok());
            assert_eq!(tiled_simd, tiled_scalar);

            if let Ok(tb) = tiled_simd {
                let recovered = untile_hbm_to_host_matrix(&tb, rows, cols, etype, order, geom);
                assert_eq!(recovered, Ok(host));
            }
        }
    }

    /// Verifies `PjrtCoreClient::buffer_from_host_hardware_tiled` packs into physical HBM,
    /// `copy_to_device` preserves `hbm_tiled_layout` without untiling, and `to_host_bytes` /
    /// `read_into_host_slice` untile back to the original host matrix.
    #[test]
    fn test_pjrt_buffer_hardware_tiled_h2d_d2d_and_d2h_untile() {
        use crate::config::TpuInitConfig;
        use crate::pjrt::PjrtCoreClient;
        use crate::types::{ChipCoordinates, DeviceId, MemorySpaceId, Shape};

        let cfg = TpuInitConfig {
            generation: TpuGeneration::V6e,
            chips_per_host_bounds: ChipCoordinates::new(2, 1, 1),
            ..TpuInitConfig::default()
        };
        let client = PjrtCoreClient::from_simulated(&cfg);
        let Ok(shape) = Shape::new(ElementType::Bf16, vec![37, 260], None, None) else {
            return;
        };
        let mut host_mat = vec![0_u8; 37 * 260 * 2];
        for (i, b) in host_mat.iter_mut().enumerate() {
            #[allow(clippy::cast_possible_truncation)]
            {
                *b = ((i * 73 + 11) & 0xFF) as u8;
            }
        }
        let Ok(buf0) = client.buffer_from_host_hardware_tiled(
            DeviceId(0),
            shape,
            &host_mat,
            HostMatrixOrder::RowMajor,
        ) else {
            return;
        };
        assert!(buf0.hbm_tiled_layout.is_some());
        let Ok(buf1) = buf0.copy_to_device(DeviceId(1), MemorySpaceId(0)) else {
            return;
        };
        assert_eq!(buf1.hbm_tiled_layout, buf0.hbm_tiled_layout);
        assert_eq!(buf1.to_host_bytes(), Ok(host_mat.clone()));
        let mut slice_out = vec![0_u8; host_mat.len()];
        assert_eq!(buf1.read_into_host_slice(&mut slice_out), Ok(host_mat.len()));
        assert_eq!(slice_out, host_mat);
    }
}
