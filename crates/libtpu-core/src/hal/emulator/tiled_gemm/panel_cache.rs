//! GotoBLAS/BLIS `A` and `B` panel packers, `PC` panel multiplication, and strided `B`-panel caching.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Streams an `mc_len x kc_len` LHS block directly from raw `&[u8]` HBM bytes (`F32`, `Bf16`, `F16`, `F8E4M3Fn`, `F8E5M2`,
///
/// `S8`) into contiguous `[ceil(mc_len / mr), kc_len, mr]` micro-panels.
///
/// # Arguments
///
/// * `elem_type` - Source [`ElementType`] of `raw`.
/// * `raw` - Raw little-endian HBM byte slice.
/// * `base_elem` - Starting element offset of this `(batch, m0, k0)` block inside `raw`.
/// * `row_stride` - Element stride between consecutive free rows of `A`.
/// * `col_stride` - Element stride between consecutive contracting columns of `A`.
/// * `mc_len` - Number of valid rows in this `MC` block.
/// * `kc_len` - Number of contracting `K` elements in this `KC` block.
/// * `mr` - Register micro-kernel row height (`4`, `6`, or `8`).
/// * `dst` - Reusable destination `f32` micro-panel buffer.
#[allow(clippy::too_many_arguments)]
pub fn pack_panel_a_bytes(
    elem_type: ElementType,
    raw: &[u8],
    base_elem: usize,
    row_stride: usize,
    col_stride: usize,
    mc_len: usize,
    kc_len: usize,
    mr: usize,
    dst: &mut Vec<f32>,
) {
    pack_panel_a_bytes_with_rounding(
        elem_type, raw, base_elem, row_stride, col_stride, mc_len, kc_len, mr, false, dst,
    );
}

/// Streams an `mc_len x kc_len` LHS block directly from raw `&[u8]` HBM bytes into contiguous `[ceil(mc_len / mr), kc_len, mr]` micro-panels with optional `F32 -> BF16`
///
/// RNE input rounding.
///
/// # Arguments
///
/// * `elem_type` - Source [`ElementType`] of `raw`.
/// * `raw` - Raw little-endian HBM byte slice.
/// * `base_elem` - Starting element offset of this `(batch, m0, k0)` block inside `raw`.
/// * `row_stride` - Element stride between consecutive free rows of `A`.
/// * `col_stride` - Element stride between consecutive contracting columns of `A`.
/// * `mc_len` - Number of valid rows in this `MC` block.
/// * `kc_len` - Number of contracting `K` elements in this `KC` block.
/// * `mr` - Register micro-kernel row height (`4`, `6`, or `8`).
/// * `round_f32_to_bf16` - When `true` and `elem_type == ElementType::F32`, applies [`round_f32_to_bf16_rne`].
/// * `dst` - Reusable destination `f32` micro-panel buffer.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(super) fn pack_panel_a_bytes_with_rounding(
    elem_type: ElementType,
    raw: &[u8],
    base_elem: usize,
    row_stride: usize,
    col_stride: usize,
    mc_len: usize,
    kc_len: usize,
    mr: usize,
    round_f32_to_bf16: bool,
    dst: &mut Vec<f32>,
) {
    let mr_safe = mr.max(1);
    let panels = mc_len.div_ceil(mr_safe);
    let panel_elems = kc_len * mr_safe;
    let total = panels * panel_elems;
    dst.clear();
    dst.resize(total, 0.0_f32);
    if panel_elems == 0 {
        return;
    }
    match elem_type {
        ElementType::F32 => {
            if col_stride == 1 {
                for (p, panel_dst) in dst.chunks_exact_mut(panel_elems).enumerate() {
                    let r_base = p * mr_safe;
                    let r_valid = (mc_len - r_base).min(mr_safe);
                    for r in 0..r_valid {
                        let byte_off = (base_elem + (r_base + r) * row_stride) * 4;
                        let byte_end = byte_off + kc_len * 4;
                        if let Some(src_bytes) = raw.get(byte_off..byte_end) {
                            for (dst_step, chunk) in panel_dst
                                .chunks_exact_mut(mr_safe)
                                .zip(src_bytes.chunks_exact(4))
                            {
                                let &[b0, b1, b2, b3] =
                                    chunk.first_chunk::<4>().unwrap_or(&[0_u8; 4]);
                                let v = f32::from_le_bytes([b0, b1, b2, b3]);
                                let out_v = if round_f32_to_bf16 {
                                    round_f32_to_bf16_rne(v)
                                } else {
                                    v
                                };
                                dst_step
                                    .get_mut(r)
                                    .into_iter()
                                    .for_each(|slot| *slot = out_v);
                            }
                        } else {
                            for (ki, dst_step) in panel_dst.chunks_exact_mut(mr_safe).enumerate() {
                                let off = byte_off + ki * 4;
                                if let Some(&[b0, b1, b2, b3]) =
                                    raw.get(off..).and_then(|s| s.first_chunk::<4>())
                                {
                                    let v = f32::from_le_bytes([b0, b1, b2, b3]);
                                    let out_v = if round_f32_to_bf16 {
                                        round_f32_to_bf16_rne(v)
                                    } else {
                                        v
                                    };
                                    dst_step
                                        .get_mut(r)
                                        .into_iter()
                                        .for_each(|slot| *slot = out_v);
                                }
                            }
                        }
                    }
                }
            } else {
                for (p, panel_dst) in dst.chunks_exact_mut(panel_elems).enumerate() {
                    let r_base = p * mr_safe;
                    let r_valid = (mc_len - r_base).min(mr_safe);
                    for (ki, dst_step) in panel_dst.chunks_exact_mut(mr_safe).enumerate() {
                        let k_off = ki * col_stride;
                        for (r, slot) in dst_step.iter_mut().take(r_valid).enumerate() {
                            let off = (base_elem + (r_base + r) * row_stride + k_off) * 4;
                            if let Some(&[b0, b1, b2, b3]) =
                                raw.get(off..).and_then(|s| s.first_chunk::<4>())
                            {
                                let v = f32::from_le_bytes([b0, b1, b2, b3]);
                                *slot = if round_f32_to_bf16 {
                                    round_f32_to_bf16_rne(v)
                                } else {
                                    v
                                };
                            }
                        }
                    }
                }
            }
        }
        ElementType::Bf16 => {
            if col_stride == 1 {
                let mut stack_tmp = [0.0_f32; GEMM_KC];
                let mut heap_tmp = Vec::new();
                let row_tmp: &mut [f32] = stack_tmp.get_mut(..kc_len).map_or_else(
                    || {
                        heap_tmp.resize(kc_len, 0.0_f32);
                        heap_tmp.as_mut_slice()
                    },
                    |sub| sub,
                );
                for (p, panel_dst) in dst.chunks_exact_mut(panel_elems).enumerate() {
                    let r_base = p * mr_safe;
                    let r_valid = (mc_len - r_base).min(mr_safe);
                    for r in 0..r_valid {
                        let byte_off = (base_elem + (r_base + r) * row_stride) * 2;
                        let byte_end = byte_off + kc_len * 2;
                        if let Some(src_bytes) = raw.get(byte_off..byte_end) {
                            let _ = unpack_bf16_bytes_to_f32(src_bytes, row_tmp);
                            for (dst_step, &val) in
                                panel_dst.chunks_exact_mut(mr_safe).zip(row_tmp.iter())
                            {
                                dst_step.get_mut(r).into_iter().for_each(|slot| *slot = val);
                            }
                        } else {
                            for (ki, dst_step) in panel_dst.chunks_exact_mut(mr_safe).enumerate() {
                                let off = byte_off + ki * 2;
                                if let Some(&[b0, b1]) =
                                    raw.get(off..).and_then(|s| s.first_chunk::<2>())
                                {
                                    let val = f32::from_bits(
                                        u32::from(u16::from_le_bytes([b0, b1])) << 16,
                                    );
                                    dst_step.get_mut(r).into_iter().for_each(|slot| *slot = val);
                                }
                            }
                        }
                    }
                }
            } else {
                for (p, panel_dst) in dst.chunks_exact_mut(panel_elems).enumerate() {
                    let r_base = p * mr_safe;
                    let r_valid = (mc_len - r_base).min(mr_safe);
                    for (ki, dst_step) in panel_dst.chunks_exact_mut(mr_safe).enumerate() {
                        let k_off = ki * col_stride;
                        for (r, slot) in dst_step.iter_mut().take(r_valid).enumerate() {
                            let off = (base_elem + (r_base + r) * row_stride + k_off) * 2;
                            if let Some(&[b0, b1]) =
                                raw.get(off..).and_then(|s| s.first_chunk::<2>())
                            {
                                *slot =
                                    f32::from_bits(u32::from(u16::from_le_bytes([b0, b1])) << 16);
                            }
                        }
                    }
                }
            }
        }
        ElementType::F8E4M3Fn => {
            if col_stride == 1 {
                let mut stack_tmp = [0.0_f32; GEMM_KC];
                let mut heap_tmp = Vec::new();
                let row_tmp: &mut [f32] = stack_tmp.get_mut(..kc_len).map_or_else(
                    || {
                        heap_tmp.resize(kc_len, 0.0_f32);
                        heap_tmp.as_mut_slice()
                    },
                    |sub| sub,
                );
                for (p, panel_dst) in dst.chunks_exact_mut(panel_elems).enumerate() {
                    let r_base = p * mr_safe;
                    let r_valid = (mc_len - r_base).min(mr_safe);
                    for r in 0..r_valid {
                        let elem_off = base_elem + (r_base + r) * row_stride;
                        if let Some(src_bytes) = raw.get(elem_off..elem_off + kc_len) {
                            let _ = unpack_f8e4m3fn_slice_to_f32(src_bytes, row_tmp);
                            for (dst_step, &val) in
                                panel_dst.chunks_exact_mut(mr_safe).zip(row_tmp.iter())
                            {
                                dst_step.get_mut(r).into_iter().for_each(|slot| *slot = val);
                            }
                        } else {
                            for (ki, dst_step) in panel_dst.chunks_exact_mut(mr_safe).enumerate() {
                                let val = raw
                                    .get(elem_off + ki)
                                    .copied()
                                    .map_or(0.0_f32, decode_f8e4m3fn_lut);
                                dst_step.get_mut(r).into_iter().for_each(|slot| *slot = val);
                            }
                        }
                    }
                }
            } else {
                for (p, panel_dst) in dst.chunks_exact_mut(panel_elems).enumerate() {
                    let r_base = p * mr_safe;
                    let r_valid = (mc_len - r_base).min(mr_safe);
                    for (ki, dst_step) in panel_dst.chunks_exact_mut(mr_safe).enumerate() {
                        let k_off = ki * col_stride;
                        for (r, slot) in dst_step.iter_mut().take(r_valid).enumerate() {
                            let elem_idx = base_elem + (r_base + r) * row_stride + k_off;
                            *slot = raw
                                .get(elem_idx)
                                .copied()
                                .map_or(0.0_f32, decode_f8e4m3fn_lut);
                        }
                    }
                }
            }
        }
        _ => {
            for (p, panel_dst) in dst.chunks_exact_mut(panel_elems).enumerate() {
                let r_base = p * mr_safe;
                let r_valid = (mc_len - r_base).min(mr_safe);
                for (ki, dst_step) in panel_dst.chunks_exact_mut(mr_safe).enumerate() {
                    let k_off = ki * col_stride;
                    for (r, slot) in dst_step.iter_mut().take(r_valid).enumerate() {
                        let elem_idx = base_elem + (r_base + r) * row_stride + k_off;
                        *slot = decode_raw_elem_to_f32(elem_type, raw, elem_idx);
                    }
                }
            }
        }
    }
}

/// Packs a `kc_len x nc_len` strided `f32` RHS block into contiguous `[ceil(nc_len / nr), kc_len, nr]` L2/L3-aligned micro-panels (`pack_panel_b`),
///
/// zero-padding partial trailing columns.
///
/// # Arguments
///
/// * `src` - Source `f32` slice starting at the block origin.
/// * `row_stride` - Element stride between consecutive contracting `K` rows of `B`.
/// * `col_stride` - Element stride between consecutive `N` columns of `B`.
/// * `kc_len` - Number of contracting `K` elements in this `KC` block.
/// * `nc_len` - Number of valid columns in this `NC` block.
/// * `nr` - Register micro-kernel column width (`8`, `12`, `16`, or `32`).
/// * `dst` - Reusable destination panel buffer resized to `nc_len.div_ceil(nr) * kc_len * nr`.
pub fn pack_panel_b(
    src: &[f32],
    row_stride: usize,
    col_stride: usize,
    kc_len: usize,
    nc_len: usize,
    nr: usize,
    dst: &mut Vec<f32>,
) {
    let nr_safe = nr.max(1);
    let panels = nc_len.div_ceil(nr_safe);
    let panel_elems = kc_len * nr_safe;
    let total = panels * panel_elems;
    dst.clear();
    dst.resize(total, 0.0_f32);
    if panel_elems == 0 {
        return;
    }
    for (p, panel_dst) in dst.chunks_exact_mut(panel_elems).enumerate() {
        let c_base = p * nr_safe;
        let c_valid = (nc_len - c_base).min(nr_safe);
        if col_stride == 1 {
            for (ki, dst_row) in panel_dst.chunks_exact_mut(nr_safe).enumerate() {
                let src_base = ki * row_stride + c_base;
                if let Some(src_slice) = src.get(src_base..src_base + c_valid) {
                    dst_row
                        .get_mut(..c_valid)
                        .into_iter()
                        .for_each(|sub| sub.copy_from_slice(src_slice));
                } else {
                    for (c, slot) in dst_row.iter_mut().take(c_valid).enumerate() {
                        *slot = src.get(src_base + c).copied().unwrap_or(0.0_f32);
                    }
                }
            }
        } else {
            for (ki, dst_row) in panel_dst.chunks_exact_mut(nr_safe).enumerate() {
                let r_off = ki * row_stride;
                for (c, slot) in dst_row.iter_mut().take(c_valid).enumerate() {
                    let idx = r_off + (c_base + c) * col_stride;
                    *slot = src.get(idx).copied().unwrap_or(0.0_f32);
                }
            }
        }
    }
}

/// Streams a `kc_len x nc_len` RHS block directly from raw `&[u8]` HBM bytes (`F32`, `Bf16`, `F16`, `F8E4M3Fn`, `F8E5M2`,
///
/// `S8`) into contiguous `[ceil(nc_len / nr), kc_len, nr]` micro-panels.
///
/// # Arguments
///
/// * `elem_type` - Source [`ElementType`] of `raw`.
/// * `raw` - Raw little-endian HBM byte slice.
/// * `base_elem` - Starting element offset of this `(batch, k0, n0)` block inside `raw`.
/// * `row_stride` - Element stride between consecutive contracting `K` rows of `B`.
/// * `col_stride` - Element stride between consecutive free `N` columns of `B`.
/// * `kc_len` - Number of contracting `K` elements in this `KC` block.
/// * `nc_len` - Number of valid columns in this `NC` block.
/// * `nr` - Register micro-kernel column width (`8`, `12`, `16`, or `32`).
/// * `dst` - Reusable destination `f32` micro-panel buffer.
#[allow(clippy::too_many_arguments)]
pub fn pack_panel_b_bytes(
    elem_type: ElementType,
    raw: &[u8],
    base_elem: usize,
    row_stride: usize,
    col_stride: usize,
    kc_len: usize,
    nc_len: usize,
    nr: usize,
    dst: &mut Vec<f32>,
) {
    pack_panel_b_bytes_with_rounding(
        elem_type, raw, base_elem, row_stride, col_stride, kc_len, nc_len, nr, false, dst,
    );
}

/// Streams a `kc_len x nc_len` RHS block directly from raw `&[u8]` HBM bytes into contiguous `[ceil(nc_len / nr), kc_len, nr]` micro-panels with optional `F32 -> BF16` RNE
///
/// input rounding.
///
/// # Arguments
///
/// * `elem_type` - Source [`ElementType`] of `raw`.
/// * `raw` - Raw little-endian HBM byte slice.
/// * `base_elem` - Starting element offset of this `(batch, k0, n0)` block inside `raw`.
/// * `row_stride` - Element stride between consecutive contracting `K` rows of `B`.
/// * `col_stride` - Element stride between consecutive free `N` columns of `B`.
/// * `kc_len` - Number of contracting `K` elements in this `KC` block.
/// * `nc_len` - Number of valid columns in this `NC` block.
/// * `nr` - Register micro-kernel column width (`8`, `12`, `16`, or `32`).
/// * `round_f32_to_bf16` - When `true` and `elem_type == ElementType::F32`, applies [`round_f32_to_bf16_rne`].
/// * `dst` - Reusable destination `f32` micro-panel buffer.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(super) fn pack_panel_b_bytes_with_rounding(
    elem_type: ElementType,
    raw: &[u8],
    base_elem: usize,
    row_stride: usize,
    col_stride: usize,
    kc_len: usize,
    nc_len: usize,
    nr: usize,
    round_f32_to_bf16: bool,
    dst: &mut Vec<f32>,
) {
    let nr_safe = nr.max(1);
    let panels = nc_len.div_ceil(nr_safe);
    let panel_elems = kc_len * nr_safe;
    let total = panels * panel_elems;
    dst.clear();
    dst.resize(total, 0.0_f32);
    if panel_elems == 0 {
        return;
    }
    match elem_type {
        ElementType::F32 => {
            for (p, panel_dst) in dst.chunks_exact_mut(panel_elems).enumerate() {
                let c_base = p * nr_safe;
                let c_valid = (nc_len - c_base).min(nr_safe);
                if col_stride == 1 && !round_f32_to_bf16 {
                    for (ki, dst_row) in panel_dst.chunks_exact_mut(nr_safe).enumerate() {
                        let byte_off = (base_elem + ki * row_stride + c_base) * 4;
                        let byte_end = byte_off + c_valid * 4;
                        if let (Some(src_b), Some(dst_sub)) =
                            (raw.get(byte_off..byte_end), dst_row.get_mut(..c_valid))
                        {
                            bytemuck::cast_slice_mut::<f32, u8>(dst_sub).copy_from_slice(src_b);
                        } else {
                            for (c, slot) in dst_row.iter_mut().take(c_valid).enumerate() {
                                let off = byte_off + c * 4;
                                if let Some(&[b0, b1, b2, b3]) =
                                    raw.get(off..).and_then(|s| s.first_chunk::<4>())
                                {
                                    *slot = f32::from_le_bytes([b0, b1, b2, b3]);
                                }
                            }
                        }
                    }
                } else {
                    for (ki, dst_row) in panel_dst.chunks_exact_mut(nr_safe).enumerate() {
                        let r_off = base_elem + ki * row_stride;
                        for (c, slot) in dst_row.iter_mut().take(c_valid).enumerate() {
                            let off = (r_off + (c_base + c) * col_stride) * 4;
                            if let Some(&[b0, b1, b2, b3]) =
                                raw.get(off..).and_then(|s| s.first_chunk::<4>())
                            {
                                let v = f32::from_le_bytes([b0, b1, b2, b3]);
                                *slot = if round_f32_to_bf16 {
                                    round_f32_to_bf16_rne(v)
                                } else {
                                    v
                                };
                            }
                        }
                    }
                }
            }
        }
        ElementType::Bf16 => {
            for (p, panel_dst) in dst.chunks_exact_mut(panel_elems).enumerate() {
                let c_base = p * nr_safe;
                let c_valid = (nc_len - c_base).min(nr_safe);
                if col_stride == 1 {
                    for (ki, dst_row) in panel_dst.chunks_exact_mut(nr_safe).enumerate() {
                        let byte_off = (base_elem + ki * row_stride + c_base) * 2;
                        let byte_end = byte_off + c_valid * 2;
                        if let (Some(src_b), Some(dst_sub)) =
                            (raw.get(byte_off..byte_end), dst_row.get_mut(..c_valid))
                        {
                            let _ = unpack_bf16_bytes_to_f32(src_b, dst_sub);
                        } else {
                            for (c, slot) in dst_row.iter_mut().take(c_valid).enumerate() {
                                let off = byte_off + c * 2;
                                if let Some(&[b0, b1]) =
                                    raw.get(off..).and_then(|s| s.first_chunk::<2>())
                                {
                                    *slot = f32::from_bits(
                                        u32::from(u16::from_le_bytes([b0, b1])) << 16,
                                    );
                                }
                            }
                        }
                    }
                } else {
                    for (ki, dst_row) in panel_dst.chunks_exact_mut(nr_safe).enumerate() {
                        let r_off = base_elem + ki * row_stride;
                        for (c, slot) in dst_row.iter_mut().take(c_valid).enumerate() {
                            let off = (r_off + (c_base + c) * col_stride) * 2;
                            if let Some(&[b0, b1]) =
                                raw.get(off..).and_then(|s| s.first_chunk::<2>())
                            {
                                *slot =
                                    f32::from_bits(u32::from(u16::from_le_bytes([b0, b1])) << 16);
                            }
                        }
                    }
                }
            }
        }
        ElementType::F8E4M3Fn => {
            for (p, panel_dst) in dst.chunks_exact_mut(panel_elems).enumerate() {
                let c_base = p * nr_safe;
                let c_valid = (nc_len - c_base).min(nr_safe);
                if col_stride == 1 {
                    for (ki, dst_row) in panel_dst.chunks_exact_mut(nr_safe).enumerate() {
                        let elem_off = base_elem + ki * row_stride + c_base;
                        if let (Some(src_b), Some(dst_sub)) = (
                            raw.get(elem_off..elem_off + c_valid),
                            dst_row.get_mut(..c_valid),
                        ) {
                            let _ = unpack_f8e4m3fn_slice_to_f32(src_b, dst_sub);
                        } else {
                            for (c, slot) in dst_row.iter_mut().take(c_valid).enumerate() {
                                *slot = raw
                                    .get(elem_off + c)
                                    .copied()
                                    .map_or(0.0_f32, decode_f8e4m3fn_lut);
                            }
                        }
                    }
                } else {
                    for (ki, dst_row) in panel_dst.chunks_exact_mut(nr_safe).enumerate() {
                        let r_off = base_elem + ki * row_stride;
                        for (c, slot) in dst_row.iter_mut().take(c_valid).enumerate() {
                            let elem_idx = r_off + (c_base + c) * col_stride;
                            *slot = raw
                                .get(elem_idx)
                                .copied()
                                .map_or(0.0_f32, decode_f8e4m3fn_lut);
                        }
                    }
                }
            }
        }
        _ => {
            for (p, panel_dst) in dst.chunks_exact_mut(panel_elems).enumerate() {
                let c_base = p * nr_safe;
                let c_valid = (nc_len - c_base).min(nr_safe);
                for (ki, dst_row) in panel_dst.chunks_exact_mut(nr_safe).enumerate() {
                    let r_off = base_elem + ki * row_stride;
                    for (c, slot) in dst_row.iter_mut().take(c_valid).enumerate() {
                        let elem_idx = r_off + (c_base + c) * col_stride;
                        *slot = decode_raw_elem_to_f32(elem_type, raw, elem_idx);
                    }
                }
            }
        }
    }
}

/// Multiplies pre-packed `MC x KC` `pack_a` against pre-packed `KC x NC` `pack_b` and writes or
/// accumulates into `out_slice` starting at `(local_row_base, n0)`.
///
/// # Arguments
///
/// * `pack_a` - Pre-packed `mc_len x kc_len` left-hand block buffer.
/// * `pack_b` - Pre-packed `kc_len x nc_len` right-hand block buffer.
/// * `mc_len` - Valid row count in `pack_a`.
/// * `kc_len` - Contraction depth of `pack_a` and `pack_b`.
/// * `nc_len` - Valid column count in `pack_b`.
/// * `n_total` - Row stride of `out_slice` (full matrix column count `N`).
/// * `local_row_base` - Starting local row offset inside `out_slice`.
/// * `n0` - Starting column offset inside `out_slice`.
/// * `isa` - Selected [`SimdIsaLevel`] micro-kernel variant.
/// * `overwrite_c` - When `true` (`pc == 0`), overwrites destination cells; when `false`, adds onto `out_slice`.
/// * `out_slice` - Mutable output matrix row-shard slice.
#[allow(clippy::too_many_arguments)]
pub(super) fn multiply_packed_panels_into_c(
    pack_a: &[f32],
    pack_b: &[f32],
    mc_len: usize,
    kc_len: usize,
    nc_len: usize,
    n_total: usize,
    local_row_base: usize,
    n0: usize,
    isa: SimdIsaLevel,
    overwrite_c: bool,
    out_slice: &mut [f32],
) {
    let (mr, nr) = isa.microkernel_tile_mr_nr();
    if kc_len == 0 {
        return;
    }
    let a_panel_len = kc_len * mr;
    let b_panel_len = kc_len * nr;
    let m_panels = mc_len.div_ceil(mr);
    let n_panels = nc_len.div_ceil(nr);
    let mut c_tile = [0.0_f32; 384];

    for (jp, rhs_micro) in pack_b.chunks_exact(b_panel_len).take(n_panels).enumerate() {
        let jr = jp * nr;
        let cols_valid = (nc_len - jr).min(nr);
        for (ip, lhs_micro) in pack_a.chunks_exact(a_panel_len).take(m_panels).enumerate() {
            let ir = ip * mr;
            let rows_valid = (mc_len - ir).min(mr);

            let _ = accumulate_f32_block_microkernel_checked(
                isa,
                lhs_micro,
                rhs_micro,
                kc_len,
                true,
                &mut c_tile,
            );

            for (r, tile_row) in c_tile.chunks_exact(nr).take(rows_valid).enumerate() {
                let c_row_off = (local_row_base + ir + r) * n_total + (n0 + jr);
                if overwrite_c {
                    out_slice
                        .get_mut(c_row_off..c_row_off + cols_valid)
                        .zip(tile_row.get(..cols_valid))
                        .into_iter()
                        .for_each(|(dst_row, src_row)| dst_row.copy_from_slice(src_row));
                } else {
                    for (dst_elem, &tile_sum) in out_slice
                        .iter_mut()
                        .skip(c_row_off)
                        .take(cols_valid)
                        .zip(tile_row.iter())
                    {
                        *dst_elem += tile_sum;
                    }
                }
            }
        }
    }
}

/// Multiplies all `num_pc` `K`-blocks of pre-packed `MC x K` `pack_a_all` against pre-packed `K x nc_strip_len` `packed_b_strip`,
///
/// accumulating across `pc_blk = 0..num_pc` inside an L1-resident micro-tile before writing `out_slice` once.
///
/// Preserves the exact [`crate::types::AccumulationTreeOrder::SystolicTile128`] IEEE-754 `f32`
/// reduction order (`(((0.0 + s_0) + s_1) + ...)`) while cutting output-matrix cache traffic by `num_pc`x.
///
/// # Arguments
///
/// * `pack_a_all` - Pre-packed `[num_pc, m_panels, GEMM_KC * mr]` LHS blocks for `mc_len` rows.
/// * `packed_b_strip` - Pre-packed `[num_pc, n_panels, GEMM_KC * nr]` shared RHS strip.
/// * `mc_len` - Valid row count in `pack_a_all`.
/// * `k` - Total contraction depth `K`.
/// * `nc_strip_len` - Valid column count in `packed_b_strip`.
/// * `n_total` - Row stride of `out_slice` (full matrix column count `N`).
/// * `local_row_base` - Starting local row offset inside `out_slice`.
/// * `jc_offset` - Starting column offset inside `out_slice`.
/// * `isa` - Active [`SimdIsaLevel`] micro-kernel variant.
/// * `out_slice` - Mutable `[row_count, n_total]` output slice owned by this worker shard.
#[allow(clippy::too_many_arguments)]
pub(super) fn multiply_all_pc_panels_into_c(
    pack_a_all: &[f32],
    packed_b_strip: &[f32],
    mc_len: usize,
    k: usize,
    nc_strip_len: usize,
    n_total: usize,
    local_row_base: usize,
    jc_offset: usize,
    isa: SimdIsaLevel,
    out_slice: &mut [f32],
) {
    let (mr, nr) = isa.microkernel_tile_mr_nr();
    if k == 0 {
        return;
    }
    let m_panels = mc_len.div_ceil(mr);
    let n_panels = nc_strip_len.div_ceil(nr);
    let num_pc = k.div_ceil(GEMM_KC);
    let a_block_stride = m_panels * GEMM_KC * mr;
    let b_block_stride = n_panels * GEMM_KC * nr;
    let mut acc_tile = [0.0_f32; 384];

    for jp in 0..n_panels {
        let jr = jp * nr;
        let cols_valid = (nc_strip_len - jr).min(nr);
        for ip in 0..m_panels {
            let ir = ip * mr;
            let rows_valid = (mc_len - ir).min(mr);
            for pc_blk in 0..num_pc {
                let pc = pc_blk * GEMM_KC;
                let kc_len = (k - pc).min(GEMM_KC);
                let a_panel_len = kc_len * mr;
                let b_panel_len = kc_len * nr;
                let a_off = pc_blk * a_block_stride + ip * a_panel_len;
                let b_off = pc_blk * b_block_stride + jp * b_panel_len;
                if pc_blk + 1 < num_pc {
                    pack_a_all
                        .get(a_off + a_block_stride)
                        .into_iter()
                        .for_each(|next_a| {
                            simd_microkernels::prefetch_read_l1(
                                std::ptr::from_ref(next_a).cast::<u8>(),
                            );
                        });
                    packed_b_strip
                        .get(b_off + b_block_stride)
                        .into_iter()
                        .for_each(|next_b| {
                            simd_microkernels::prefetch_read_l1(
                                std::ptr::from_ref(next_b).cast::<u8>(),
                            );
                        });
                }
                let lhs_micro = pack_a_all.get(a_off..a_off + a_panel_len).unwrap_or(&[]);
                let rhs_micro = packed_b_strip
                    .get(b_off..b_off + b_panel_len)
                    .unwrap_or(&[]);
                let _ = accumulate_f32_block_microkernel_checked(
                    isa,
                    lhs_micro,
                    rhs_micro,
                    kc_len,
                    pc_blk == 0,
                    &mut acc_tile,
                );
            }
            for (r, tile_row) in acc_tile.chunks_exact(nr).take(rows_valid).enumerate() {
                let c_row_off = (local_row_base + ir + r) * n_total + (jc_offset + jr);
                out_slice
                    .get_mut(c_row_off..c_row_off + cols_valid)
                    .zip(tile_row.get(..cols_valid))
                    .into_iter()
                    .for_each(|(dst_row, src_row)| dst_row.copy_from_slice(src_row));
            }
        }
    }
}

/// Returns `true` when `num_pc` `KC = 128` blocks (`<= 16`, i.e., `K <= 2048`) fit inside a
/// worker core's private L2 cache (`<= 1 MiB`) for single-write output tile accumulation.
///
/// # Arguments
///
/// * `num_pc` - Number of `GEMM_KC` blocks along `K`.
#[inline]
pub(super) const fn in_l2_window(num_pc: usize) -> bool {
    num_pc > 0 && num_pc <= 16
}

/// Multiplies a single-batch raw-byte strided `A` row shard against a shared L3-resident
/// pre-packed `B` column strip (`[num_pc_blocks, n_panels, kc * nr]`).
///
/// # Arguments
///
/// * `in_elem_type` - Source [`ElementType`] of `lhs_bytes`.
/// * `lhs_bytes` - Raw little-endian left-hand tensor bytes.
/// * `packed_b_strip` - Pre-packed shared `B` column strip across all `pc` blocks.
/// * `k` - Contraction dimension `K`.
/// * `n` - Output column dimension `N`.
/// * `jc_offset` - Starting output column of this `B` strip.
/// * `nc_strip_len` - Column width of this `B` strip.
/// * `lhs_row_stride` - Element stride along `M` in `lhs_bytes`.
/// * `lhs_col_stride` - Element stride along `K` in `lhs_bytes`.
/// * `start_row` - Global starting row index in `lhs_bytes` for this worker shard.
/// * `isa` - Active [`SimdIsaLevel`] micro-kernel variant.
/// * `round_f32_to_bf16` - Whether `F32` inputs must undergo XLA-TPU `DefaultBf16` RNE rounding.
/// * `out_slice` - Mutable `[row_count, n]` output slice owned by this worker shard.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(super) fn compute_byte_rows_against_shared_packed_b_f32(
    in_elem_type: ElementType,
    lhs_bytes: &[u8],
    packed_b_strip: &[f32],
    k: usize,
    n: usize,
    jc_offset: usize,
    nc_strip_len: usize,
    lhs_row_stride: usize,
    lhs_col_stride: usize,
    start_row: usize,
    isa: SimdIsaLevel,
    round_f32_to_bf16: bool,
    out_slice: &mut [f32],
) {
    let (mr, nr) = isa.microkernel_tile_mr_nr();
    let mc_step = (GEMM_MC / mr).max(1) * mr;
    let row_count = out_slice.len() / n.max(1);
    let n_panels = nc_strip_len.div_ceil(nr);
    let b_block_stride = n_panels * GEMM_KC * nr;
    let num_pc = k.div_ceil(GEMM_KC);

    if in_l2_window(num_pc) {
        let eff_mc = row_count.min(mc_step);
        let max_m_panels = eff_mc.div_ceil(mr);
        let a_max_stride = max_m_panels * GEMM_KC * mr;
        let needed_a = num_pc * a_max_stride;
        let (mut pack_a_all, mut pack_a_tmp) = SHARED_B_PACK_A_SCRATCH.with(std::cell::Cell::take);
        if pack_a_all.len() < needed_a {
            pack_a_all.resize(needed_a, 0.0_f32);
        }
        let mut ic = 0_usize;
        while ic < row_count {
            let mc_len = (row_count - ic).min(mc_step);
            let m_panels = mc_len.div_ceil(mr);
            let a_block_stride = m_panels * GEMM_KC * mr;
            for pc_blk in 0..num_pc {
                let pc = pc_blk * GEMM_KC;
                let kc_len = (k - pc).min(GEMM_KC);
                let lhs_base = (start_row + ic) * lhs_row_stride + pc * lhs_col_stride;
                pack_panel_a_bytes_with_rounding(
                    in_elem_type,
                    lhs_bytes,
                    lhs_base,
                    lhs_row_stride,
                    lhs_col_stride,
                    mc_len,
                    kc_len,
                    mr,
                    round_f32_to_bf16,
                    &mut pack_a_tmp,
                );
                let dst_off = pc_blk * a_block_stride;
                pack_a_all
                    .get_mut(dst_off..dst_off + pack_a_tmp.len())
                    .into_iter()
                    .for_each(|dst_sub| dst_sub.copy_from_slice(&pack_a_tmp));
            }
            multiply_all_pc_panels_into_c(
                &pack_a_all,
                packed_b_strip,
                mc_len,
                k,
                nc_strip_len,
                n,
                ic,
                jc_offset,
                isa,
                out_slice,
            );
            ic += mc_len;
        }
        SHARED_B_PACK_A_SCRATCH.with(|cell| cell.set((pack_a_all, pack_a_tmp)));
        return;
    }

    let mut pack_a =
        Vec::with_capacity(row_count.min(mc_step).div_ceil(mr) * k.clamp(1, GEMM_KC) * mr);
    let mut ic = 0_usize;
    while ic < row_count {
        let mc_len = (row_count - ic).min(mc_step);
        let mut pc = 0_usize;
        let mut pc_blk = 0_usize;
        while pc < k {
            let kc_len = (k - pc).min(GEMM_KC);
            let lhs_base = (start_row + ic) * lhs_row_stride + pc * lhs_col_stride;
            pack_panel_a_bytes_with_rounding(
                in_elem_type,
                lhs_bytes,
                lhs_base,
                lhs_row_stride,
                lhs_col_stride,
                mc_len,
                kc_len,
                mr,
                round_f32_to_bf16,
                &mut pack_a,
            );
            let b_off = pc_blk * b_block_stride;
            let b_len = n_panels * kc_len * nr;
            let b_panel = packed_b_strip.get(b_off..b_off + b_len).unwrap_or(&[]);
            multiply_packed_panels_into_c(
                &pack_a,
                b_panel,
                mc_len,
                kc_len,
                nc_strip_len,
                n,
                ic,
                jc_offset,
                isa,
                pc_blk == 0,
                out_slice,
            );
            pc += kc_len;
            pc_blk += 1;
        }
        ic += mc_len;
    }
}

/// GotoBLAS/BLIS 5-loop packed SIMD GEMM driver over contiguous `[batch, m, k] x [batch, k, n]` `f32` slices.
///
/// # Arguments
///
/// * `lhs` - Contiguous left-hand `[batch, m, k]` `f32` buffer.
/// * `rhs` - Contiguous right-hand `[batch, k, n]` `f32` buffer.
/// * `m` - Rows per batch matrix (`M`).
/// * `k` - Shared contraction dimension (`K`).
/// * `n` - Columns per batch matrix (`N`).
/// * `start_bm` - Flattened `(batch * m + row)` starting index for this shard.
/// * `isa` - Selected [`SimdIsaLevel`] micro-kernel variant.
/// * `out_slice` - Mutable output `f32` row-shard slice.
#[allow(clippy::too_many_arguments)]
pub(super) fn compute_packed_gemm_rows_f32(
    lhs: &[f32],
    rhs: &[f32],
    m: usize,
    k: usize,
    n: usize,
    start_bm: usize,
    isa: SimdIsaLevel,
    out_slice: &mut [f32],
) {
    let (mr, nr) = isa.microkernel_tile_mr_nr();
    let nc_step = (GEMM_NC / nr).max(1) * nr;
    let mc_step = (GEMM_MC / mr).max(1) * mr;
    let row_count = out_slice.len() / n.max(1);
    let kc_panel_cap = k.clamp(1, GEMM_KC);
    let mut pack_a = Vec::with_capacity(row_count.min(mc_step).div_ceil(mr) * kc_panel_cap * mr);
    let mut pack_b = Vec::with_capacity(kc_panel_cap * n.min(nc_step).div_ceil(nr) * nr);

    let mut local_row = 0_usize;
    while local_row < row_count {
        let (b_idx, m_in_batch) = ((start_bm + local_row) / m, (start_bm + local_row) % m);
        let batch_rows = (m - m_in_batch).min(row_count - local_row);
        let lhs_batch_base = b_idx * m * k;
        let rhs_batch_base = b_idx * k * n;

        let mut jc = 0_usize;
        while jc < n {
            let nc_len = (n - jc).min(nc_step);
            let mut pc = 0_usize;
            while pc < k {
                let kc_len = (k - pc).min(GEMM_KC);
                let rhs_origin = rhs_batch_base + pc * n + jc;
                let rhs_view = rhs.get(rhs_origin..).unwrap_or(&[]);
                pack_panel_b(rhs_view, n, 1, kc_len, nc_len, nr, &mut pack_b);

                let mut ic = 0_usize;
                while ic < batch_rows {
                    let mc_len = (batch_rows - ic).min(mc_step);
                    let lhs_origin = lhs_batch_base + (m_in_batch + ic) * k + pc;
                    let lhs_view = lhs.get(lhs_origin..).unwrap_or(&[]);
                    pack_panel_a(lhs_view, k, 1, mc_len, kc_len, mr, &mut pack_a);
                    multiply_packed_panels_into_c(
                        &pack_a,
                        &pack_b,
                        mc_len,
                        kc_len,
                        nc_len,
                        n,
                        local_row + ic,
                        jc,
                        isa,
                        pc == 0,
                        out_slice,
                    );
                    ic += mc_len;
                }
                pc += kc_len;
            }
            jc += nc_len;
        }
        local_row += batch_rows;
    }
}

/// Looks up or populates an immutable [`PackedPanelCache`] entry for a single `(jc, pc)` `B` block.
///
/// # Arguments
///
/// * `slab_token` - Monotonic immutable HBM slab token for `rhs_bytes`.
/// * `in_elem_type` - Source element data type (`F32`, `Bf16`, `F16`, `F8*`, `S8`, etc.).
/// * `rhs_bytes` - Raw right-hand HBM byte buffer.
/// * `rhs_base` - Starting element offset of the `(jc, pc)` panel inside `rhs_bytes`.
/// * `rhs_row_stride` - Element stride between `K` rows in `rhs_bytes`.
/// * `rhs_col_stride` - Element stride between `N` columns in `rhs_bytes`.
/// * `k` - Total shared contraction dimension (`K`).
/// * `n` - Total output columns per batch matrix (`N`).
/// * `jc` - Column block offset along `N`.
/// * `pc` - Depth block offset along `K`.
/// * `kc_len` - Active panel depth (`<= GEMM_KC`).
/// * `nc_len` - Active panel column count (`<= nc_step`).
/// * `nc_step` - Maximum column block capacity.
/// * `nr` - Register micro-tile column width.
/// * `round_f32_to_bf16` - Whether `F32` inputs round to `BF16` RNE during packing.
/// * `isa` - Selected [`SimdIsaLevel`] micro-kernel variant.
#[allow(clippy::too_many_arguments)]
pub(super) fn lookup_or_cache_strided_b_panel(
    slab_token: u64,
    in_elem_type: ElementType,
    rhs_bytes: &[u8],
    rhs_base: usize,
    rhs_row_stride: usize,
    rhs_col_stride: usize,
    k: usize,
    n: usize,
    jc: usize,
    pc: usize,
    kc_len: usize,
    nc_len: usize,
    nc_step: usize,
    nr: usize,
    round_f32_to_bf16: bool,
    isa: SimdIsaLevel,
) -> Arc<Vec<f32>> {
    let cache_key = PackedPanelCacheKey {
        immutable_token: slab_token,
        k,
        n,
        jc_offset: jc.wrapping_add(pc.rotate_left(usize::BITS / 2)),
        nc_len,
        rhs_row_stride,
        rhs_col_stride,
        in_elem_type_raw: in_elem_type.as_raw(),
        cast_fold_kind: crate::types::DotOperandCastFoldKind::NoCastFold,
        round_f32_to_bf16,
        isa_raw: isa.as_raw(),
    };
    let hit = global_packed_panel_cache().lock().get(&cache_key);
    hit.unwrap_or_else(|| {
        let mut fresh_panel = Vec::with_capacity(GEMM_KC * nc_step);
        pack_panel_b_bytes_with_rounding(
            in_elem_type,
            rhs_bytes,
            rhs_base,
            rhs_row_stride,
            rhs_col_stride,
            kc_len,
            nc_len,
            nr,
            round_f32_to_bf16,
            &mut fresh_panel,
        );
        let arc = Arc::new(fresh_panel);
        global_packed_panel_cache()
            .lock()
            .insert(cache_key, Arc::clone(&arc));
        arc
    })
}

/// GotoBLAS/BLIS 5-loop packed SIMD GEMM driver streaming directly from raw `&[u8]` HBM slices.
///
/// # Arguments
///
/// * `in_elem_type` - Source element data type (`F32`, `Bf16`, `F16`, `F8*`, `S8`, etc.).
/// * `lhs_bytes` - Raw left-hand HBM byte buffer.
/// * `rhs_bytes` - Raw right-hand HBM byte buffer.
/// * `m` - Rows per batch matrix (`M`).
/// * `k` - Shared contraction dimension (`K`).
/// * `n` - Columns per batch matrix (`N`).
/// * `lhs_batch_stride` - Element stride between batches in `lhs_bytes`.
/// * `lhs_row_stride` - Element stride between `M` rows in `lhs_bytes`.
/// * `lhs_col_stride` - Element stride between `K` columns in `lhs_bytes`.
/// * `rhs_batch_stride` - Element stride between batches in `rhs_bytes`.
/// * `rhs_row_stride` - Element stride between `K` rows in `rhs_bytes`.
/// * `rhs_col_stride` - Element stride between `N` columns in `rhs_bytes`.
/// * `start_bm` - Flattened `(batch * m + row)` starting index for this shard.
/// * `isa` - Selected [`SimdIsaLevel`] micro-kernel variant.
/// * `round_f32_to_bf16` - Whether `F32` inputs should be rounded to `BF16` RNE during panel packing.
/// * `out_slice` - Mutable output `f32` row-shard slice.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_lines)]
pub(super) fn compute_strided_bytes_gemm_rows_f32(
    in_elem_type: ElementType,
    lhs_bytes: &[u8],
    rhs_bytes: &[u8],
    m: usize,
    k: usize,
    n: usize,
    lhs_batch_stride: usize,
    lhs_row_stride: usize,
    lhs_col_stride: usize,
    rhs_batch_stride: usize,
    rhs_row_stride: usize,
    rhs_col_stride: usize,
    start_bm: usize,
    isa: SimdIsaLevel,
    round_f32_to_bf16: bool,
    out_slice: &mut [f32],
) {
    let (mr, nr) = isa.microkernel_tile_mr_nr();
    let nc_step = (GEMM_NC / nr).max(1) * nr;
    let mc_step = (GEMM_MC / mr).max(1) * mr;
    let row_count = out_slice.len() / n.max(1);
    let mut pack_a =
        Vec::with_capacity(row_count.min(mc_step).div_ceil(mr) * k.clamp(1, GEMM_KC) * mr);
    let mut pack_b = Vec::new();

    let mut local_row = 0_usize;
    while local_row < row_count {
        let (b_idx, m_in_batch) = ((start_bm + local_row) / m, (start_bm + local_row) % m);
        let batch_rows = (m - m_in_batch).min(row_count - local_row);
        let lhs_b_base = b_idx * lhs_batch_stride;
        let rhs_b_base = b_idx * rhs_batch_stride;
        let slab_token = (b_idx == 0)
            .then(|| lookup_immutable_hbm_slab_token(rhs_bytes))
            .flatten();

        let mut jc = 0_usize;
        while jc < n {
            let nc_len = (n - jc).min(nc_step);
            let mut pc = 0_usize;
            while pc < k {
                let kc_len = (k - pc).min(GEMM_KC);
                let rhs_base = rhs_b_base + pc * rhs_row_stride + jc * rhs_col_stride;
                let cached_panel = slab_token.map(|tok| {
                    lookup_or_cache_strided_b_panel(
                        tok,
                        in_elem_type,
                        rhs_bytes,
                        rhs_base,
                        rhs_row_stride,
                        rhs_col_stride,
                        k,
                        n,
                        jc,
                        pc,
                        kc_len,
                        nc_len,
                        nc_step,
                        nr,
                        round_f32_to_bf16,
                        isa,
                    )
                });
                let active_pack_b: &[f32] = cached_panel.as_ref().map_or_else(
                    || {
                        pack_panel_b_bytes_with_rounding(
                            in_elem_type,
                            rhs_bytes,
                            rhs_base,
                            rhs_row_stride,
                            rhs_col_stride,
                            kc_len,
                            nc_len,
                            nr,
                            round_f32_to_bf16,
                            &mut pack_b,
                        );
                        pack_b.as_slice()
                    },
                    |arc| arc.as_slice(),
                );

                let mut ic = 0_usize;
                while ic < batch_rows {
                    let mc_len = (batch_rows - ic).min(mc_step);
                    let lhs_base =
                        lhs_b_base + (m_in_batch + ic) * lhs_row_stride + pc * lhs_col_stride;
                    pack_panel_a_bytes_with_rounding(
                        in_elem_type,
                        lhs_bytes,
                        lhs_base,
                        lhs_row_stride,
                        lhs_col_stride,
                        mc_len,
                        kc_len,
                        mr,
                        round_f32_to_bf16,
                        &mut pack_a,
                    );
                    multiply_packed_panels_into_c(
                        &pack_a,
                        active_pack_b,
                        mc_len,
                        kc_len,
                        nc_len,
                        n,
                        local_row + ic,
                        jc,
                        isa,
                        pc == 0,
                        out_slice,
                    );
                    ic += mc_len;
                }
                pc += kc_len;
            }
            jc += nc_len;
        }
        local_row += batch_rows;
    }
}

/// Unpacks raw little-endian tensor bytes directly into `f32` lanes.
///
/// Handles `F32`, `BF16`, `F8E4M3FN`, and `F8E5M2` natively and delegates remaining types to
/// [`ElementType::unpack_to_f64_vec`].
///
/// # Arguments
///
/// * `elem_type` - Source [`ElementType`] of `bytes`.
/// * `bytes` - Raw little-endian tensor payload bytes.
#[must_use]
pub fn unpack_bytes_to_f32(elem_type: ElementType, bytes: &[u8]) -> Vec<f32> {
    match elem_type {
        ElementType::F32 => bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(*c.first_chunk::<4>().unwrap_or(&[0_u8; 4])))
            .collect(),
        ElementType::Bf16 => {
            let elems = bytes.len() / 2;
            let mut out = vec![0.0_f32; elems];
            if elems >= 262_144 {
                let isa = SimdIsaLevel::detect_host();
                let out_addr = out.as_mut_ptr() as usize;
                active_gemm_worker_pool().execute_parallel_items(elems, 65_536, |start, cnt| {
                    let len = cnt.min(elems.saturating_sub(start));
                    let src_sub = bytes.get(start * 2..(start + len) * 2).unwrap_or(&[]);
                    // SAFETY: Each parallel shard writes to a strictly disjoint `[start .. start + len)` slice of `out`.
                    let dst_sub = unsafe {
                        std::slice::from_raw_parts_mut((out_addr as *mut f32).add(start), len)
                    };
                    let _ = unpack_bf16_bytes_to_f32_with_isa(src_sub, dst_sub, isa);
                });
            } else {
                let _ = unpack_bf16_bytes_to_f32(bytes, &mut out);
            }
            out
        }
        ElementType::F8E4M3Fn => bytes.iter().copied().map(decode_f8e4m3fn_lut).collect(),
        ElementType::F8E5M2 => bytes.iter().copied().map(decode_f8e5m2_lut).collect(),
        #[allow(clippy::cast_possible_truncation)]
        _ => elem_type
            .unpack_to_f64_vec(bytes)
            .into_iter()
            .map(|v| v as f32)
            .collect(),
    }
}

/// Transposes a row-major `rows x cols` `f32` matrix into `cols x rows` `dst` using `32 x 32` L1-cache-blocked tiles (parallelized across [`global_gemm_worker_pool`] when
///
/// `rows * cols >= 65_536`).
///
/// # Arguments
///
/// * `src` - Row-major `rows x cols` source `f32` slice.
/// * `rows` - Source row count (`>= 0`).
/// * `cols` - Source column count (`>= 0`).
/// * `dst` - Destination `cols x rows` mutable `f32` slice (`dst.len() >= rows * cols`).
pub fn transpose_2d_f32_into(src: &[f32], rows: usize, cols: usize, dst: &mut [f32]) {
    const TILE: usize = 32;
    let total = rows.saturating_mul(cols);
    if total == 0 || src.len() < total || dst.len() < total {
        return;
    }
    let dst_row_tiles = cols.div_ceil(TILE);
    let dst_addr = dst.as_mut_ptr() as usize;
    let transpose_tile_rows = |tile_start: usize, tile_cnt: usize| {
        let c_tile_end = (tile_start + tile_cnt).min(dst_row_tiles);
        for ct in tile_start..c_tile_end {
            let c0 = ct * TILE;
            let c_end = (c0 + TILE).min(cols);
            let mut r0 = 0_usize;
            while r0 < rows {
                let r_end = (r0 + TILE).min(rows);
                for r in r0..r_end {
                    let src_row_off = r * cols;
                    for c in c0..c_end {
                        let val = src.get(src_row_off + c).copied().unwrap_or(0.0_f32);
                        // SAFETY: Each parallel shard owns disjoint output rows `c in [c0 .. c_end)`,
                        // so `c * rows + r < total <= dst.len()` is strictly disjoint across workers.
                        unsafe {
                            *(dst_addr as *mut f32).add(c * rows + r) = val;
                        }
                    }
                }
                r0 += TILE;
            }
        }
    };
    if total >= 65_536 && dst_row_tiles >= 2 {
        active_gemm_worker_pool().execute_parallel_items(dst_row_tiles, 1, transpose_tile_rows);
    } else {
        transpose_tile_rows(0, dst_row_tiles);
    }
}
