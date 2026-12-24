//! Intel `AMX-BF16` `32x16p` panel packers and `32x32` outer-product tiled GEMM driver.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Packs up to `32` rows x `kc_len` columns directly into AMX `16x16` `u32` (`[num_k32, 2_row_halves, 16_rows, 16_pairs]`) layout (`tmm4`,
///
/// `tmm5`) using safe `.chunks_exact_mut(16)` slice iterators with zero inner-loop transpose.
///
/// # Arguments
///
/// * `elem_type` - Source element type (`Bf16`, `F16`, `F8E4M3Fn`, `F8E5M2`, or `F32`).
/// * `raw` - Source tensor payload bytes.
/// * `base_elem` - Base scalar element offset into `raw`.
/// * `row_stride` - Element stride between adjacent LHS rows.
/// * `col_stride` - Element stride between adjacent LHS `K` columns.
/// * `rows_valid` - Valid row count in this `M` tile (`<= 32`).
/// * `kc_len` - Valid contraction depth in this `KC` panel.
/// * `isa` - Active [`SimdIsaLevel`] for `FP8`/`BF16` unpacking.
/// * `dst_k32` - Destination `AMX` `32x16p` packed `u32` buffer.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(super) fn pack_panel_a_amx_32x16p_into_slice(
    elem_type: ElementType,
    raw: &[u8],
    base_elem: usize,
    row_stride: usize,
    col_stride: usize,
    rows_valid: usize,
    kc_len: usize,
    isa: SimdIsaLevel,
    dst_k32: &mut [u32],
) {
    let kc_clamped = kc_len.min(GEMM_KC);
    let num_k32 = kc_clamped.div_ceil(32);
    if num_k32 == 0 {
        return;
    }
    dst_k32
        .get_mut(..num_k32 * 512)
        .into_iter()
        .for_each(|s| s.fill(0_u32));
    let mut row_pairs = [0_u32; GEMM_KC / 2];
    let mut row_u16 = [0_u16; GEMM_KC];
    let r_cap = rows_valid.min(32);
    for r in 0..r_cap {
        row_pairs
            .get_mut(..num_k32 * 16)
            .into_iter()
            .for_each(|s| s.fill(0_u32));
        let r_elem = base_elem + r * row_stride;
        let mut packed_fast = false;
        if col_stride == 1 && elem_type == ElementType::Bf16 {
            let even_k = kc_clamped & !1_usize;
            let pair_cnt = even_k / 2;
            let b_off = r_elem * 2;
            if let (Some(src_b), Some(dst_p)) = (
                raw.get(b_off..b_off + kc_clamped * 2),
                row_pairs.get_mut(..pair_cnt),
            ) {
                let even_b = src_b.get(..even_k * 2).unwrap_or(&[]);
                bytemuck::cast_slice_mut::<u32, u8>(dst_p).copy_from_slice(even_b);
                if (kc_clamped & 1) != 0 {
                    let &[lo_b, hi_b] = src_b
                        .get(even_k * 2..even_k * 2 + 2)
                        .and_then(|s| s.first_chunk::<2>())
                        .unwrap_or(&[0_u8; 2]);
                    let mut fallback1 = 0_u32;
                    *row_pairs.get_mut(pair_cnt).unwrap_or(&mut fallback1) =
                        u32::from(u16::from_le_bytes([lo_b, hi_b]));
                }
                packed_fast = true;
            }
        }
        if !packed_fast {
            row_u16
                .get_mut(..num_k32 * 32)
                .into_iter()
                .for_each(|s| s.fill(0_u16));
            if col_stride == 1
                && elem_type == ElementType::F32
                && let Some(src_b) = raw.get(r_elem * 4..(r_elem + kc_clamped) * 4)
            {
                let dst_sub = row_u16.get_mut(..kc_clamped).unwrap_or(&mut []);
                quantize_f32_raw_bytes_into_bf16_slice(
                    src_b,
                    bytemuck::cast_slice_mut::<u16, u8>(dst_sub),
                    isa,
                );
            } else if col_stride == 1
                && matches!(elem_type, ElementType::F8E4M3Fn | ElementType::F8E5M2)
                && let (Some(src_b), Some(dst_sub)) = (
                    raw.get(r_elem..r_elem + kc_clamped),
                    row_u16.get_mut(..kc_clamped),
                )
            {
                unpack_fp8_to_bf16_u16_with_isa(
                    src_b,
                    elem_type == ElementType::F8E5M2,
                    dst_sub,
                    isa,
                );
            } else {
                for (ki, slot16) in row_u16.iter_mut().take(kc_clamped).enumerate() {
                    *slot16 =
                        decode_raw_elem_to_bf16_bits(elem_type, raw, r_elem + ki * col_stride);
                }
            }
            for (pair_chunk, dst_word) in row_u16
                .chunks_exact(2)
                .take(num_k32 * 16)
                .zip(row_pairs.iter_mut())
            {
                let &[lo16, hi16] = pair_chunk.first_chunk::<2>().unwrap_or(&[0_u16; 2]);
                *dst_word = u32::from(lo16) | (u32::from(hi16) << 16);
            }
        }
        let half_idx = r / 16;
        let r_in_half = r % 16;
        for (blk, (dst_blk, src_16)) in dst_k32
            .chunks_exact_mut(512)
            .take(num_k32)
            .zip(row_pairs.chunks_exact(16))
            .enumerate()
        {
            let _ = blk;
            let row_off = half_idx * 256 + r_in_half * 16;
            let mut fallback16 = [0_u32; 16];
            dst_blk
                .split_at_mut(row_off)
                .1
                .first_chunk_mut::<16>()
                .unwrap_or(&mut fallback16)
                .copy_from_slice(src_16);
        }
    }
}

/// Packs a `kc_len x nc_len` RHS block directly into AMX `16x16` VNNI `u32`
/// (`[n_panels_32, num_k32, 2_col_halves, 16_pairs, 16_cols]`) layout (`tmm6`, `tmm7`).
///
/// # Arguments
///
/// * `elem_type` - Source element type (`Bf16`, `F16`, `F8E4M3Fn`, `F8E5M2`, or `F32`).
/// * `raw` - Source RHS tensor payload bytes.
/// * `base_elem` - Base scalar element offset into `raw`.
/// * `row_stride` - Element stride between adjacent RHS `K` rows.
/// * `col_stride` - Element stride between adjacent RHS `N` columns.
/// * `kc_len` - Valid contraction depth in this `KC` panel.
/// * `nc_len` - Valid output column width in this `NC` panel.
/// * `isa` - Active [`SimdIsaLevel`] for `FP8`/`BF16` unpacking.
/// * `dst_slice` - Destination `AMX` `16px32` VNNI packed `u32` buffer.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(super) fn pack_panel_b_amx_16px32_into_slice(
    elem_type: ElementType,
    raw: &[u8],
    base_elem: usize,
    row_stride: usize,
    col_stride: usize,
    kc_len: usize,
    nc_len: usize,
    isa: SimdIsaLevel,
    dst_slice: &mut [u32],
) {
    let n_panels = nc_len.div_ceil(32);
    let num_k32 = kc_len.div_ceil(32);
    let panel_words = num_k32 * 512;
    if panel_words == 0 {
        return;
    }
    let mut row_even = [0_u16; 32];
    let mut row_odd = [0_u16; 32];
    for (p, panel_dst) in dst_slice
        .chunks_exact_mut(panel_words)
        .take(n_panels)
        .enumerate()
    {
        let c_base = p * 32;
        let c_valid = (nc_len - c_base).min(32);
        for (blk, blk_dst) in panel_dst.chunks_exact_mut(512).take(num_k32).enumerate() {
            blk_dst.fill(0_u32);
            let kp_base = blk * 16;
            for kp_local in 0..16_usize {
                let k_even = (kp_base + kp_local) * 2;
                let k_odd = k_even + 1;
                for (k_idx, row_buf) in [(k_even, &mut row_even), (k_odd, &mut row_odd)] {
                    row_buf.fill(0_u16);
                    if k_idx >= kc_len {
                        continue;
                    }
                    let r_off = base_elem + k_idx * row_stride;
                    if col_stride == 1 && elem_type == ElementType::Bf16 {
                        let b_off = (r_off + c_base) * 2;
                        if let (Some(src_b), Some(dst_sub)) = (
                            raw.get(b_off..b_off + c_valid * 2),
                            row_buf.get_mut(..c_valid),
                        ) {
                            bytemuck::cast_slice_mut::<u16, u8>(dst_sub).copy_from_slice(src_b);
                            continue;
                        }
                    }
                    if col_stride == 1
                        && matches!(elem_type, ElementType::F8E4M3Fn | ElementType::F8E5M2)
                        && let (Some(src_b), Some(dst_sub)) = (
                            raw.get(r_off + c_base..r_off + c_base + c_valid),
                            row_buf.get_mut(..c_valid),
                        )
                    {
                        unpack_fp8_to_bf16_u16_with_isa(
                            src_b,
                            elem_type == ElementType::F8E5M2,
                            dst_sub,
                            isa,
                        );
                    } else {
                        for (c, slot16) in row_buf.iter_mut().take(c_valid).enumerate() {
                            *slot16 = decode_raw_elem_to_bf16_bits(
                                elem_type,
                                raw,
                                r_off + (c_base + c) * col_stride,
                            );
                        }
                    }
                }
                let (left_half, right_half) = blk_dst.split_at_mut(256);
                let kp_off = kp_local * 16;
                let mut fb_l = [0_u32; 16];
                let left_row = left_half
                    .split_at_mut(kp_off)
                    .1
                    .first_chunk_mut::<16>()
                    .unwrap_or(&mut fb_l);
                for ((slot, &e16), &o16) in left_row
                    .iter_mut()
                    .zip(row_even.iter().take(16))
                    .zip(row_odd.iter().take(16))
                {
                    *slot = u32::from(e16) | (u32::from(o16) << 16);
                }
                let mut fb_r = [0_u32; 16];
                let right_row = right_half
                    .split_at_mut(kp_off)
                    .1
                    .first_chunk_mut::<16>()
                    .unwrap_or(&mut fb_r);
                for ((slot, &e16), &o16) in right_row
                    .iter_mut()
                    .zip(row_even.iter().skip(16))
                    .zip(row_odd.iter().skip(16))
                {
                    *slot = u32::from(e16) | (u32::from(o16) << 16);
                }
            }
        }
    }
}

/// Zero-transpose outer-session `32x32x32` Intel `AMX-BF16` (`tdpbf16ps`) GEMM core hoisting [`ScopedAmxTileSession::enter`] (`ldtilecfg`/`tilerelease`) to the outer
///
/// per-worker-thread slice.
///
/// # Arguments
///
/// * `types` - Per-operand [`Bf16PairGemmTypes`] element types and folded cast provenance.
/// * `lhs_bytes` - Raw little-endian LHS tensor bytes.
/// * `rhs_bytes` - Raw little-endian RHS tensor bytes.
/// * `batch` - Batch dimension count (`B`).
/// * `m` - LHS row count (`M`).
/// * `k` - Shared contraction depth (`K`).
/// * `n` - RHS column count (`N`).
/// * `lhs_strides` - 3D `[batch_stride, m_stride, k_stride]` element strides for LHS.
/// * `rhs_strides` - 3D `[batch_stride, k_stride, n_stride]` element strides for RHS.
/// * `out_addr` - Base host virtual address of the output tensor slab.
/// * `is_bf16_out` - `true` when writing `BF16` (`u16`) outputs, `false` when writing `F32`.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(super) fn batched_amx_32x32_gemm_bytes_core(
    types: Bf16PairGemmTypes,
    lhs_bytes: &[u8],
    rhs_bytes: &[u8],
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
    lhs_strides: [usize; 3],
    rhs_strides: [usize; 3],
    out_addr: usize,
    is_bf16_out: bool,
) {
    let [lbs, lrs, lcs] = lhs_strides;
    let [rbs, rrs, rcs] = rhs_strides;
    let mr = 32_usize;
    let nr = 32_usize;
    let k32_per_kc = GEMM_KC / 32;
    let a_single_stride = k32_per_kc * 512;
    let b_panel_max = k32_per_kc * 512;
    let nc_strip_step = n.clamp(GEMM_SHARED_B_NC_STRIP, 2048).div_ceil(nr).max(1) * nr;
    let num_pc = k.div_ceil(GEMM_KC);
    let total_work = batch.saturating_mul(m).saturating_mul(n).saturating_mul(k);
    let pool = active_gemm_worker_pool();
    let single_panel_l2 = num_pc <= 128;
    let m_panels_total = m.div_ceil(mr);
    let isa = SimdIsaLevel::X86AmxBf16;

    let eval_amx_tile_range = |b_idx: usize,
                               jc: usize,
                               nc_len: usize,
                               n_panels: usize,
                               np_per_tile: usize,
                               n_tile_count: usize,
                               b_strip: &[u32],
                               tile_start: usize,
                               tile_cnt: usize| {
        let amx_cfg = AmxTileConfigPalette1::for_32x32_bf16();
        let session = ScopedAmxTileSession::enter(&amx_cfg, None);
        let out_batch_off = b_idx * m * n;
        let b_blk_stride = n_panels * b_panel_max;
        let mut stack_a = AlignedL1PackScratch::<4096> {
            words: [0_u32; 4096],
        };
        let mut heap_a = if single_panel_l2 && num_pc > 2 {
            vec![0_u32; num_pc * a_single_stride]
        } else if !single_panel_l2 {
            vec![0_u32; a_single_stride]
        } else {
            Vec::new()
        };
        let pack_a_all: &mut [u32] = if single_panel_l2 && num_pc <= 2 {
            stack_a
                .words
                .get_mut(..num_pc * a_single_stride)
                .unwrap_or(&mut [])
        } else {
            heap_a.as_mut_slice()
        };
        let mut stack_a1 = AlignedL1PackScratch::<4096> {
            words: [0_u32; 4096],
        };
        let mut heap_a1 = if single_panel_l2 && num_pc > 2 && tile_cnt >= 2 {
            vec![0_u32; num_pc * a_single_stride]
        } else {
            Vec::new()
        };
        let pack_bot_a: &mut [u32] = if single_panel_l2 && num_pc <= 2 {
            stack_a1
                .words
                .get_mut(..num_pc * a_single_stride)
                .unwrap_or(&mut [])
        } else {
            heap_a1.as_mut_slice()
        };
        let mut deep_bf16_acc = if !single_panel_l2 && is_bf16_out {
            vec![0.0_f32; mr * np_per_tile * nr]
        } else {
            Vec::new()
        };
        let mut acc_tile = [0.0_f32; 1024];
        let mut acc_tile_bot = [0.0_f32; 1024];
        let mut cached_mt: Option<usize> = None;

        let write_amx_tile_rows = |r_base: usize,
                                   r_valid: usize,
                                   jr_col: usize,
                                   c_valid: usize,
                                   tile: &[f32; 1024]| {
            for (r, tile_row) in tile.chunks_exact(nr).take(r_valid).enumerate() {
                let c_off = out_batch_off + (r_base + r) * n + (jc + jr_col);
                let src_r = tile_row.get(..c_valid).unwrap_or(&[]);
                if is_bf16_out {
                    // SAFETY: Disjoint `[c_off*2 .. (c_off+c_valid)*2)` output byte slice per `(mt, nt)`.
                    let dst_b = unsafe {
                        std::slice::from_raw_parts_mut(
                            (out_addr as *mut u8).add(c_off * 2),
                            c_valid * 2,
                        )
                    };
                    quantize_f32_slice_to_bf16_bytes_with_isa(src_r, dst_b, isa);
                } else {
                    // SAFETY: Disjoint `[c_off .. c_off+c_valid)` output float slice per `(mt, nt)`.
                    let dst_f = unsafe {
                        std::slice::from_raw_parts_mut((out_addr as *mut f32).add(c_off), c_valid)
                    };
                    dst_f.copy_from_slice(src_r);
                }
            }
        };

        let mut local_t = 0_usize;
        while local_t < tile_cnt {
            let t_idx = tile_start + local_t;
            let mt = t_idx / n_tile_count;
            let nt = t_idx % n_tile_count;
            let row_start = mt * mr;
            let rows_valid = (m - row_start).min(mr);
            let jp_start = nt * np_per_tile;
            let jp_end = (jp_start + np_per_tile).min(n_panels);

            if single_panel_l2 {
                let can_pair_64x32 = local_t + 1 < tile_cnt
                    && ((t_idx + 1) % n_tile_count) == nt
                    && ((t_idx + 1) / n_tile_count) == mt + 1;
                if can_pair_64x32 {
                    let _ = AmxOuterTileGeometry::Tile64x32x32SoftwarePipelined;
                    let row_start1 = (mt + 1) * mr;
                    let rows_valid1 = (m - row_start1).min(mr);
                    for pc_blk in 0..num_pc {
                        let pc = pc_blk * GEMM_KC;
                        let kc_len = (k - pc).min(GEMM_KC);
                        let num_k32 = kc_len.div_ceil(32);
                        let dst_off = pc_blk * a_single_stride;
                        let a0_sub = pack_a_all
                            .get_mut(dst_off..dst_off + num_k32 * 512)
                            .unwrap_or(&mut []);
                        pack_panel_a_amx_32x16p_into_slice(
                            types.lhs_elem_type,
                            lhs_bytes,
                            b_idx * lbs + row_start * lrs + pc * lcs,
                            lrs,
                            lcs,
                            rows_valid,
                            kc_len,
                            isa,
                            a0_sub,
                        );
                        let a1_sub = pack_bot_a
                            .get_mut(dst_off..dst_off + num_k32 * 512)
                            .unwrap_or(&mut []);
                        pack_panel_a_amx_32x16p_into_slice(
                            types.lhs_elem_type,
                            lhs_bytes,
                            b_idx * lbs + row_start1 * lrs + pc * lcs,
                            lrs,
                            lcs,
                            rows_valid1,
                            kc_len,
                            isa,
                            a1_sub,
                        );
                    }
                    cached_mt = None;
                    for jp in jp_start..jp_end {
                        let jr = jp * nr;
                        let cols_valid = (nc_len - jr).min(nr);
                        simd_microkernels::accumulate_amx_bf16_64x32_pc_chain_in_session(
                            &session,
                            isa,
                            pack_a_all,
                            pack_bot_a,
                            b_strip,
                            a_single_stride,
                            b_blk_stride,
                            jp,
                            num_pc,
                            k,
                            GEMM_KC,
                            &mut acc_tile,
                            &mut acc_tile_bot,
                        );
                        write_amx_tile_rows(row_start, rows_valid, jr, cols_valid, &acc_tile);
                        write_amx_tile_rows(row_start1, rows_valid1, jr, cols_valid, &acc_tile_bot);
                    }
                    local_t += 2;
                    continue;
                }
                if cached_mt != Some(mt) {
                    for pc_blk in 0..num_pc {
                        let pc = pc_blk * GEMM_KC;
                        let kc_len = (k - pc).min(GEMM_KC);
                        let num_k32 = kc_len.div_ceil(32);
                        let lhs_base = b_idx * lbs + row_start * lrs + pc * lcs;
                        let dst_off = pc_blk * a_single_stride;
                        let a_sub = pack_a_all
                            .get_mut(dst_off..dst_off + num_k32 * 512)
                            .unwrap_or(&mut []);
                        pack_panel_a_amx_32x16p_into_slice(
                            types.lhs_elem_type,
                            lhs_bytes,
                            lhs_base,
                            lrs,
                            lcs,
                            rows_valid,
                            kc_len,
                            isa,
                            a_sub,
                        );
                    }
                    cached_mt = Some(mt);
                }

                for jp in jp_start..jp_end {
                    let jr = jp * nr;
                    let cols_valid = (nc_len - jr).min(nr);
                    simd_microkernels::accumulate_amx_bf16_32x32_pc_chain_in_session(
                        &session,
                        isa,
                        pack_a_all,
                        b_strip,
                        a_single_stride,
                        b_blk_stride,
                        jp,
                        num_pc,
                        k,
                        GEMM_KC,
                        &mut acc_tile,
                    );
                    write_amx_tile_rows(row_start, rows_valid, jr, cols_valid, &acc_tile);
                }
            } else {
                let local_cols_stride = (jp_end - jp_start) * nr;
                for pc_blk in 0..num_pc {
                    let pc = pc_blk * GEMM_KC;
                    let kc_len = (k - pc).min(GEMM_KC);
                    let num_k32 = kc_len.div_ceil(32);
                    let p_len = num_k32 * 512;
                    let lhs_base = b_idx * lbs + row_start * lrs + pc * lcs;
                    let a_sub = pack_a_all.get_mut(..p_len).unwrap_or(&mut []);
                    pack_panel_a_amx_32x16p_into_slice(
                        types.lhs_elem_type,
                        lhs_bytes,
                        lhs_base,
                        lrs,
                        lcs,
                        rows_valid,
                        kc_len,
                        isa,
                        a_sub,
                    );
                    let lhs_m = pack_a_all.get(..p_len).unwrap_or(&[]);
                    for jp in jp_start..jp_end {
                        let jr = jp * nr;
                        let cols_valid = (nc_len - jr).min(nr);
                        let b_off = pc_blk * b_blk_stride + jp * p_len;
                        let rhs_m = b_strip.get(b_off..b_off + p_len).unwrap_or(&[]);
                        let _ = accumulate_amx_bf16_32x32_kstream_in_session(
                            &session,
                            isa,
                            lhs_m,
                            rhs_m,
                            num_k32,
                            true,
                            &mut acc_tile,
                        );
                        for (r, tile_row) in acc_tile.chunks_exact(nr).take(rows_valid).enumerate()
                        {
                            let src_r = tile_row.get(..cols_valid).unwrap_or(&[]);
                            if is_bf16_out {
                                let acc_off = r * local_cols_stride + (jp - jp_start) * nr;
                                let dst_acc = deep_bf16_acc
                                    .get_mut(acc_off..acc_off + cols_valid)
                                    .unwrap_or(&mut []);
                                if pc_blk == 0 {
                                    dst_acc.copy_from_slice(src_r);
                                } else {
                                    for (d, &s) in dst_acc.iter_mut().zip(src_r.iter()) {
                                        *d += s;
                                    }
                                }
                            } else {
                                let c_off = out_batch_off + (row_start + r) * n + (jc + jr);
                                // SAFETY: Disjoint `[c_off .. c_off+cols_valid)` output float slice per `(mt, nt)`.
                                let dst_f = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        (out_addr as *mut f32).add(c_off),
                                        cols_valid,
                                    )
                                };
                                if pc_blk == 0 {
                                    dst_f.copy_from_slice(src_r);
                                } else {
                                    for (d, &s) in dst_f.iter_mut().zip(src_r.iter()) {
                                        *d += s;
                                    }
                                }
                            }
                        }
                    }
                }
                if is_bf16_out {
                    let valid_cols = ((jp_end - jp_start) * nr).min(nc_len - jp_start * nr);
                    for r in 0..rows_valid {
                        let c_off = out_batch_off + (row_start + r) * n + (jc + jp_start * nr);
                        let src_r = deep_bf16_acc
                            .get(r * local_cols_stride..r * local_cols_stride + valid_cols)
                            .unwrap_or(&[]);
                        // SAFETY: Disjoint `[c_off*2 .. (c_off+valid_cols)*2)` output byte slice per `(mt, nt)`.
                        let dst_b = unsafe {
                            std::slice::from_raw_parts_mut(
                                (out_addr as *mut u8).add(c_off * 2),
                                valid_cols * 2,
                            )
                        };
                        quantize_f32_slice_to_bf16_bytes_with_isa(src_r, dst_b, isa);
                    }
                }
            }
            local_t += 1;
        }
    };

    for b_idx in 0..batch {
        let can_cache_rhs = b_idx == 0
            && num_pc * (nc_strip_step / nr) * b_panel_max <= MAX_CACHED_PACKED_STRIP_F32_LEN;
        let mut jc = 0_usize;
        while jc < n {
            let nc_len = (n - jc).min(nc_strip_step);
            let n_panels = nc_len.div_ceil(nr);
            let b_blk_stride = n_panels * b_panel_max;
            let strip_words = num_pc * b_blk_stride;
            let (cache_key, cached_arc) = if can_cache_rhs {
                lookup_cached_packed_panel_fast(
                    rhs_bytes,
                    k,
                    n,
                    jc,
                    nc_len,
                    rrs,
                    rcs,
                    types.rhs_elem_type.as_raw(),
                    types.rhs_cast_fold,
                    isa.as_raw() | 0xC0,
                )
            } else {
                (None, None)
            };
            let held_arc: Arc<Vec<f32>>;
            let local_b_vec: Vec<f32>;
            let mut l2_scratch_b: Vec<u32> = Vec::new();
            let use_l2_fast_path =
                cached_arc.is_none() && cache_key.is_none() && num_pc <= 2 && n_panels <= 8;
            let b_strip_u32: &[u32] = if let Some(arc_f32) = cached_arc {
                held_arc = arc_f32;
                bytemuck::cast_slice::<f32, u32>(held_arc.as_slice())
            } else if use_l2_fast_path {
                l2_scratch_b = L2_PACK_B_SCRATCH.with(std::cell::Cell::take);
                if l2_scratch_b.len() < strip_words {
                    l2_scratch_b.resize(strip_words, 0_u32);
                }
                for pc_blk in 0..num_pc {
                    let pc = pc_blk * GEMM_KC;
                    let kc_len = (k - pc).min(GEMM_KC);
                    let rhs_base = b_idx * rbs + pc * rrs + jc * rcs;
                    let dst_blk = l2_scratch_b
                        .get_mut(pc_blk * b_blk_stride..(pc_blk + 1) * b_blk_stride)
                        .unwrap_or(&mut []);
                    pack_panel_b_amx_16px32_into_slice(
                        types.rhs_elem_type,
                        rhs_bytes,
                        rhs_base,
                        rrs,
                        rcs,
                        kc_len,
                        nc_len,
                        isa,
                        dst_blk,
                    );
                }
                l2_scratch_b.get(..strip_words).unwrap_or(&[])
            } else {
                let mut packed_f32 = vec![0.0_f32; strip_words];
                let packed_addr = packed_f32.as_mut_ptr() as usize;
                let total_b_items = num_pc * n_panels;
                let min_b_per_shard =
                    if total_work >= effective_gemm_parallel_threshold() && total_b_items > 16 {
                        total_b_items
                            .div_ceil((pool.worker_count() + 1).max(1))
                            .max(4)
                    } else {
                        total_b_items.max(1)
                    };
                pool.execute_parallel_items(total_b_items, min_b_per_shard, |b_start, b_cnt| {
                    for local_bi in 0..b_cnt {
                        let bi = b_start + local_bi;
                        let pc_blk = bi / n_panels;
                        let p_idx = bi % n_panels;
                        let pc = pc_blk * GEMM_KC;
                        let kc_len = (k - pc).min(GEMM_KC);
                        let num_k32 = kc_len.div_ceil(32);
                        let p_words = num_k32 * 512;
                        let c_off = p_idx * nr;
                        let c_len = (nc_len - c_off).min(nr);
                        let rhs_base = b_idx * rbs + pc * rrs + (jc + c_off) * rcs;
                        // SAFETY: Disjoint `[pc_blk * b_blk_stride + p_idx * p_words .. + p_words)` panel per `(pc_blk, p_idx)`.
                        let dst_blk = unsafe {
                            std::slice::from_raw_parts_mut(
                                (packed_addr as *mut u32)
                                    .add(pc_blk * b_blk_stride + p_idx * p_words),
                                p_words,
                            )
                        };
                        pack_panel_b_amx_16px32_into_slice(
                            types.rhs_elem_type,
                            rhs_bytes,
                            rhs_base,
                            rrs,
                            rcs,
                            kc_len,
                            c_len,
                            isa,
                            dst_blk,
                        );
                    }
                });
                if let Some(ck) = cache_key {
                    let arc_f32 = Arc::new(packed_f32);
                    global_packed_panel_cache()
                        .lock()
                        .insert(ck, Arc::clone(&arc_f32));
                    held_arc = arc_f32;
                    bytemuck::cast_slice::<f32, u32>(held_arc.as_slice())
                } else {
                    local_b_vec = packed_f32;
                    bytemuck::cast_slice::<f32, u32>(local_b_vec.as_slice())
                }
            };

            let small_l2_contraction = total_work <= 256 * 256 * 256;
            let max_small_cap = 4_usize;
            let small_max_threads = (pool.worker_count() + 1)
                .min(total_work.div_ceil(4_194_304).max(2))
                .clamp(1, max_small_cap);
            let min_parallel_panels = if small_l2_contraction {
                small_max_threads
            } else {
                (pool.worker_count() + 1).saturating_mul(2).max(1)
            };
            let needed_n_tiles = if m_panels_total >= min_parallel_panels {
                1
            } else {
                min_parallel_panels
                    .div_ceil(m_panels_total.max(1))
                    .clamp(1, n_panels.max(1))
            };
            let np_per_tile = n_panels.div_ceil(needed_n_tiles).max(1);
            let n_tile_count = n_panels.div_ceil(np_per_tile).max(1);
            let total_2d_tiles = m_panels_total * n_tile_count;
            let target_chunks =
                (pool.worker_count() + 1).saturating_mul((total_work / 1_073_741_825) + 1);
            let min_tiles_per_worker: usize = if small_l2_contraction {
                total_2d_tiles.div_ceil(small_max_threads).max(1)
            } else {
                total_2d_tiles.div_ceil(target_chunks).max(1)
            };

            if total_work >= effective_gemm_parallel_threshold() && total_2d_tiles >= 2 {
                pool.execute_parallel_items(
                    total_2d_tiles,
                    min_tiles_per_worker,
                    |t_start, t_cnt| {
                        eval_amx_tile_range(
                            b_idx,
                            jc,
                            nc_len,
                            n_panels,
                            np_per_tile,
                            n_tile_count,
                            b_strip_u32,
                            t_start,
                            t_cnt,
                        );
                    },
                );
            } else {
                eval_amx_tile_range(
                    b_idx,
                    jc,
                    nc_len,
                    n_panels,
                    n_panels.max(1),
                    1,
                    b_strip_u32,
                    0,
                    m_panels_total,
                );
            }
            if !l2_scratch_b.is_empty() {
                L2_PACK_B_SCRATCH.with(|cell| cell.set(l2_scratch_b));
            }
            jc += nc_len;
        }
    }
}
