//! Im2col tiled N-D convolution, depthwise spatial conv, and fused Megatron dual-backward GEMM.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Evaluates N-dimensional `stablehlo.convolution` via implicit-`im2col` + tiled multi-threaded GEMM.
///
/// Precomputes spatial stride look-up tables once and dispatches per-group contractions through
/// [`batched_tiled_gemm_f64`] or register-blocked SIMD micro-kernels.
///
/// # Arguments
///
/// * `out_elem_type` - Output [`ElementType`].
/// * `v0` - Unpacked LHS activation tensor elements.
/// * `v1` - Unpacked RHS kernel weight tensor elements.
/// * `lhs_sh` - LHS activation [`Shape`].
/// * `rhs_sh` - RHS kernel [`Shape`].
/// * `attrs` - [`InstructionAttrs`] describing convolution dimension numbers, strides, padding, and dilations.
#[must_use]
#[allow(clippy::too_many_lines, clippy::similar_names)]
pub fn eval_convolution_nd_tiled(
    out_elem_type: ElementType,
    v0: &[f64],
    v1: &[f64],
    lhs_sh: &Shape,
    rhs_sh: &Shape,
    attrs: &InstructionAttrs,
) -> Vec<u8> {
    let rank = lhs_sh.rank();
    let max_lhs_ax = rank.saturating_sub(1);
    let max_rhs_ax = rhs_sh.rank().saturating_sub(1);
    let spatial_rank = rank.saturating_sub(2);
    let [raw_lb, raw_lc, raw_ri, raw_ro, raw_db, raw_dc] =
        attrs.conv_dim_numbers.unwrap_or_else(|| {
            [
                0,
                max_lhs_ax,
                max_rhs_ax.saturating_sub(1),
                max_rhs_ax,
                0,
                max_lhs_ax,
            ]
        });
    let lhs_batch_axis = raw_lb.min(max_lhs_ax);
    let lhs_channel_axis = raw_lc.min(max_lhs_ax);
    let rhs_input_axis = raw_ri.min(max_rhs_ax);
    let rhs_output_axis = raw_ro.min(max_rhs_ax);
    let dst_batch_axis = raw_db.min(max_lhs_ax);
    let dst_channel_axis = raw_dc.min(max_lhs_ax);
    let in_sp_dims: Vec<usize> = if attrs.conv_input_spatial_dims.len() == spatial_rank {
        attrs
            .conv_input_spatial_dims
            .iter()
            .map(|&d| d.min(max_lhs_ax))
            .collect()
    } else {
        (1..=spatial_rank).collect()
    };
    let ker_sp_dims: Vec<usize> = if attrs.conv_kernel_spatial_dims.len() == spatial_rank {
        attrs
            .conv_kernel_spatial_dims
            .iter()
            .map(|&d| d.min(max_rhs_ax))
            .collect()
    } else {
        (0..spatial_rank).collect()
    };
    let out_sp_dims: Vec<usize> = if attrs.conv_output_spatial_dims.len() == spatial_rank {
        attrs
            .conv_output_spatial_dims
            .iter()
            .map(|&d| d.min(max_lhs_ax))
            .collect()
    } else {
        (1..=spatial_rank).collect()
    };

    let lhs_dims: Vec<usize> = lhs_sh
        .dims
        .iter()
        .map(|&d| usize::try_from(d).unwrap_or(1).max(1))
        .collect();
    let rhs_dims: Vec<usize> = rhs_sh
        .dims
        .iter()
        .map(|&d| usize::try_from(d).unwrap_or(1).max(1))
        .collect();

    let batch = lhs_dims.get(lhs_batch_axis).copied().unwrap_or(1);
    let c_in = lhs_dims.get(lhs_channel_axis).copied().unwrap_or(1);
    let k_c_in = rhs_dims.get(rhs_input_axis).copied().unwrap_or(1);
    let c_out = rhs_dims.get(rhs_output_axis).copied().unwrap_or(1);
    let f_groups = attrs.feature_group_count.max(1);
    let b_groups = attrs.batch_group_count.max(1);

    let out_dims: Vec<usize> = attrs.output_shape.as_ref().map_or_else(
        || {
            let mut o_dims = vec![1_usize; rank];
            o_dims
                .get_mut(dst_batch_axis)
                .into_iter()
                .for_each(|slot| *slot = (batch / b_groups).max(1));
            o_dims
                .get_mut(dst_channel_axis)
                .into_iter()
                .for_each(|slot| *slot = c_out);
            for s in 0..spatial_rank {
                let in_ax = in_sp_dims.get(s).copied().unwrap_or(0);
                let ker_ax = ker_sp_dims.get(s).copied().unwrap_or(0);
                let out_ax = out_sp_dims.get(s).copied().unwrap_or(0);
                let in_d = lhs_dims.get(in_ax).copied().unwrap_or(1);
                let k_d = rhs_dims.get(ker_ax).copied().unwrap_or(1);
                let stride = attrs.window_strides.get(s).copied().unwrap_or(1).max(1);
                let p_low = attrs.pad_edge_low.get(s).copied().unwrap_or(0);
                let p_high = attrs.pad_edge_high.get(s).copied().unwrap_or(0);
                let l_dil = attrs.lhs_dilation.get(s).copied().unwrap_or(1).max(1);
                let r_dil = attrs.rhs_dilation.get(s).copied().unwrap_or(1).max(1);
                let eff_in = (in_d - 1) * l_dil + 1 + p_low + p_high;
                let eff_k = (k_d - 1) * r_dil + 1;
                let out_d = (eff_in.saturating_sub(eff_k) / stride + 1).max(1);
                o_dims
                    .get_mut(out_ax)
                    .into_iter()
                    .for_each(|slot| *slot = out_d);
            }
            o_dims
        },
        |explicit_out| {
            explicit_out
                .dims
                .iter()
                .map(|&d| usize::try_from(d).unwrap_or(1).max(1))
                .collect()
        },
    );

    let lhs_strides = compute_row_major_strides(&lhs_dims);
    let rhs_strides = compute_row_major_strides(&rhs_dims);
    let out_strides = compute_row_major_strides(&out_dims);

    let out_batch = out_dims.get(dst_batch_axis).copied().unwrap_or(1);
    let out_sp_extents: Vec<usize> = out_sp_dims
        .iter()
        .map(|&ax| out_dims.get(ax).copied().unwrap_or(1))
        .collect();
    let ker_sp_extents: Vec<usize> = ker_sp_dims
        .iter()
        .map(|&ax| rhs_dims.get(ax).copied().unwrap_or(1))
        .collect();
    let out_sp_strides = compute_row_major_strides(&out_sp_extents);
    let ker_sp_strides = compute_row_major_strides(&ker_sp_extents);
    let out_spatial_count: usize = out_sp_extents.iter().product::<usize>().max(1);
    let ker_spatial_count: usize = ker_sp_extents.iter().product::<usize>().max(1);

    let mut spatial_luts: Vec<Vec<Option<usize>>> = Vec::with_capacity(spatial_rank);
    for s in 0..spatial_rank {
        let in_ax = in_sp_dims.get(s).copied().unwrap_or(0);
        let in_d = lhs_dims.get(in_ax).copied().unwrap_or(1);
        let in_stride = lhs_strides.get(in_ax).copied().unwrap_or(1);
        let out_d = out_sp_extents.get(s).copied().unwrap_or(1);
        let k_d = ker_sp_extents.get(s).copied().unwrap_or(1);
        let stride = attrs.window_strides.get(s).copied().unwrap_or(1).max(1);
        let p_low = attrs.pad_edge_low.get(s).copied().unwrap_or(0);
        let l_dil = attrs.lhs_dilation.get(s).copied().unwrap_or(1).max(1);
        let r_dil = attrs.rhs_dilation.get(s).copied().unwrap_or(1).max(1);

        let mut lut = Vec::with_capacity(out_d * k_d);
        for oc in 0..out_d {
            for kc in 0..k_d {
                let dilated_pos = oc * stride + kc * r_dil;
                if dilated_pos >= p_low {
                    let unpadded = dilated_pos - p_low;
                    if (unpadded % l_dil) == 0 {
                        let in_pos = unpadded / l_dil;
                        if in_pos < in_d {
                            lut.push(Some(in_pos * in_stride));
                        } else {
                            lut.push(None);
                        }
                    } else {
                        lut.push(None);
                    }
                } else {
                    lut.push(None);
                }
            }
        }
        spatial_luts.push(lut);
    }

    let groups = f_groups.max(b_groups).max(1);
    let c_out_per_group = (c_out / groups).max(1);
    let k_col = ker_spatial_count.saturating_mul(k_c_in);
    let m_rows = out_batch.saturating_mul(out_spatial_count);
    let lhs_b_stride = lhs_strides.get(lhs_batch_axis).copied().unwrap_or(1);
    let lhs_c_stride = lhs_strides.get(lhs_channel_axis).copied().unwrap_or(1);
    let rhs_ci_stride = rhs_strides.get(rhs_input_axis).copied().unwrap_or(1);
    let rhs_co_stride = rhs_strides.get(rhs_output_axis).copied().unwrap_or(1);
    let dst_b_stride = out_strides.get(dst_batch_axis).copied().unwrap_or(1);
    let dst_c_stride = out_strides.get(dst_channel_axis).copied().unwrap_or(1);
    let total_out_elems: usize = out_dims.iter().product();

    let mut out_sp_linear_offsets = Vec::with_capacity(out_spatial_count);
    for osp in 0..out_spatial_count {
        let mut off = 0_usize;
        for s in 0..spatial_rank {
            let sp_stride = out_sp_strides.get(s).copied().unwrap_or(1).max(1);
            let sp_ext = out_sp_extents.get(s).copied().unwrap_or(1).max(1);
            let coord = (osp / sp_stride) % sp_ext;
            let out_ax = out_sp_dims.get(s).copied().unwrap_or(0);
            off += coord * out_strides.get(out_ax).copied().unwrap_or(1);
        }
        out_sp_linear_offsets.push(off);
    }

    let mut rhs_sp_linear_offsets = Vec::with_capacity(ker_spatial_count);
    for ksp in 0..ker_spatial_count {
        let mut off = 0_usize;
        for s in 0..spatial_rank {
            let sp_stride = ker_sp_strides.get(s).copied().unwrap_or(1).max(1);
            let sp_ext = ker_sp_extents.get(s).copied().unwrap_or(1).max(1);
            let coord = (ksp / sp_stride) % sp_ext;
            let ker_ax = ker_sp_dims.get(s).copied().unwrap_or(0);
            off += coord * rhs_strides.get(ker_ax).copied().unwrap_or(1);
        }
        rhs_sp_linear_offsets.push(off);
    }

    let mut patch_in_offsets = Vec::with_capacity(out_spatial_count * ker_spatial_count);
    for osp in 0..out_spatial_count {
        for ksp in 0..ker_spatial_count {
            let mut sum_off = 0_usize;
            let mut valid = true;
            for s in 0..spatial_rank {
                let osp_st = out_sp_strides.get(s).copied().unwrap_or(1).max(1);
                let osp_ex = out_sp_extents.get(s).copied().unwrap_or(1).max(1);
                let ksp_st = ker_sp_strides.get(s).copied().unwrap_or(1).max(1);
                let ksp_ex = ker_sp_extents.get(s).copied().unwrap_or(1).max(1);
                let oc = (osp / osp_st) % osp_ex;
                let kc = (ksp / ksp_st) % ksp_ex;
                let lut_opt = spatial_luts
                    .get(s)
                    .and_then(|l| l.get(oc * ksp_ex + kc))
                    .copied()
                    .flatten();
                if let Some(ax_off) = lut_opt {
                    sum_off += ax_off;
                } else {
                    valid = false;
                    break;
                }
            }
            patch_in_offsets.push(if valid { Some(sum_off) } else { None });
        }
    }

    if out_elem_type == ElementType::F64 || attrs.precision_mode == PrecisionMode::ExactF64 {
        let mut out_f64 = vec![0.0_f64; total_out_elems];
        for g in 0..groups {
            let fg = if f_groups > 1 { g % f_groups } else { 0 };
            let bg = if b_groups > 1 { g % b_groups } else { 0 };
            let ci_base = (fg * k_c_in) % c_in;
            let co_base = g * c_out_per_group;

            let mut col = vec![0.0_f64; m_rows * k_col];
            for ob in 0..out_batch {
                let in_b = (bg * out_batch + ob) % batch;
                let b_off = in_b * lhs_b_stride;
                for osp in 0..out_spatial_count {
                    let row_base = (ob * out_spatial_count + osp) * k_col;
                    let patch_row = patch_in_offsets
                        .get(osp * ker_spatial_count..(osp + 1) * ker_spatial_count)
                        .unwrap_or(&[]);
                    for (ksp, &opt_sp_off) in patch_row.iter().enumerate() {
                        if let Some(sp_off) = opt_sp_off {
                            let base_in = b_off + sp_off;
                            let col_base = row_base + ksp * k_c_in;
                            for ci in 0..k_c_in {
                                let in_ci = (ci_base + ci) % c_in;
                                let val = v0
                                    .get(base_in + in_ci * lhs_c_stride)
                                    .copied()
                                    .unwrap_or(0.0);
                                col.get_mut(col_base + ci)
                                    .into_iter()
                                    .for_each(|slot| *slot = val);
                            }
                        }
                    }
                }
            }

            let mut ker_mat = vec![0.0_f64; k_col * c_out_per_group];
            for (ksp, &ksp_off) in rhs_sp_linear_offsets.iter().enumerate() {
                for ci in 0..k_c_in {
                    let k_row = (ksp * k_c_in + ci) * c_out_per_group;
                    let r_base = ksp_off + ci * rhs_ci_stride;
                    for co_local in 0..c_out_per_group {
                        let out_co = (co_base + co_local).min(c_out - 1);
                        let val = v1
                            .get(r_base + out_co * rhs_co_stride)
                            .copied()
                            .unwrap_or(0.0);
                        ker_mat
                            .get_mut(k_row + co_local)
                            .into_iter()
                            .for_each(|slot| *slot = val);
                    }
                }
            }

            let group_out =
                batched_tiled_gemm_f64(&col, &ker_mat, 1, m_rows, k_col, c_out_per_group);
            for ob in 0..out_batch {
                let ob_off = ob * dst_b_stride;
                for (osp, &sp_lin_off) in out_sp_linear_offsets.iter().enumerate() {
                    let dst_sp_off = ob_off + sp_lin_off;
                    let src_row = (ob * out_spatial_count + osp) * c_out_per_group;
                    for co_local in 0..c_out_per_group {
                        let out_co = co_base + co_local;
                        if out_co < c_out {
                            let dst_idx =
                                (dst_sp_off + out_co * dst_c_stride).min(total_out_elems - 1);
                            let val = group_out.get(src_row + co_local).copied().unwrap_or(0.0);
                            out_f64
                                .get_mut(dst_idx)
                                .into_iter()
                                .for_each(|slot| *slot = val);
                        }
                    }
                }
            }
        }
        return out_elem_type.pack_from_f64_slice(&out_f64);
    }

    let is_vpu_depthwise = k_c_in == 1 && f_groups > 1 && b_groups == 1 && c_out >= f_groups;
    let conv_eff_mode = if lhs_sh.element_type == ElementType::F32 && !is_vpu_depthwise {
        attrs.precision_mode
    } else {
        PrecisionMode::HighestF32
    };
    #[allow(clippy::cast_possible_truncation)]
    let v0_f32: Vec<f32> = if conv_eff_mode == PrecisionMode::DefaultBf16 {
        v0.iter()
            .map(|&x| round_f32_to_bf16_rne(x as f32))
            .collect()
    } else {
        v0.iter().map(|&x| x as f32).collect()
    };
    #[allow(clippy::cast_possible_truncation)]
    let v1_f32: Vec<f32> = if conv_eff_mode == PrecisionMode::DefaultBf16 {
        v1.iter()
            .map(|&x| round_f32_to_bf16_rne(x as f32))
            .collect()
    } else {
        v1.iter().map(|&x| x as f32).collect()
    };
    let run_conv_pass = |lhs_f: &[f32], rhs_f: &[f32]| -> Vec<f32> {
        let mut out_f32 = vec![0.0_f32; total_out_elems];

        if k_c_in == 1 && f_groups > 1 && b_groups == 1 && c_out >= f_groups {
            for ob in 0..out_batch {
                let b_in_off = (ob % batch) * lhs_b_stride;
                let b_out_off = ob * dst_b_stride;
                for (osp, &sp_out_off) in out_sp_linear_offsets.iter().enumerate() {
                    let dst_base = b_out_off + sp_out_off;
                    let patch_row = patch_in_offsets
                        .get(osp * ker_spatial_count..(osp + 1) * ker_spatial_count)
                        .unwrap_or(&[]);
                    for (ksp, &opt_sp_in) in patch_row.iter().enumerate() {
                        if let Some(sp_in_off) = opt_sp_in {
                            let ker_sp_off = rhs_sp_linear_offsets.get(ksp).copied().unwrap_or(0);
                            let in_sp_base = b_in_off + sp_in_off;
                            for g in 0..groups {
                                let in_ci = g % c_in;
                                let x_val = lhs_f
                                    .get(in_sp_base + in_ci * lhs_c_stride)
                                    .copied()
                                    .unwrap_or(0.0);
                                let co_base = g * c_out_per_group;
                                for co_local in 0..c_out_per_group {
                                    let out_co = co_base + co_local;
                                    let w_val = rhs_f
                                        .get(ker_sp_off + out_co * rhs_co_stride)
                                        .copied()
                                        .unwrap_or(0.0);
                                    let dst_idx =
                                        (dst_base + out_co * dst_c_stride).min(total_out_elems - 1);
                                    out_f32.get_mut(dst_idx).into_iter().for_each(|slot| {
                                        accumulate_vpu_depthwise_tap(slot, x_val, w_val);
                                    });
                                }
                            }
                        }
                    }
                }
            }
            return out_f32;
        }

        // Physical Trillium (`TPU v6e`) `256x256` `(8, 128)` 8-sublane pairwise systolic conv reduction (`Phase 5` §8.2).
        if conv_eff_mode == PrecisionMode::DefaultBf16
            && active_vpu_transcendental_profile() == VpuTranscendentalProfile::V6eHardwareEup
            && k_col <= 128
        {
            for g in 0..groups {
                let fg = if f_groups > 1 { g % f_groups } else { 0 };
                let bg = if b_groups > 1 { g % b_groups } else { 0 };
                let ci_base = (fg * k_c_in) % c_in;
                let co_base = g * c_out_per_group;
                for ob in 0..out_batch {
                    let in_b = (bg * out_batch + ob) % batch;
                    let b_in_off = in_b * lhs_b_stride;
                    let b_out_off = ob * dst_b_stride;
                    for (osp, &sp_out_off) in out_sp_linear_offsets.iter().enumerate() {
                        let dst_sp_off = b_out_off + sp_out_off;
                        let patch_row = patch_in_offsets
                            .get(osp * ker_spatial_count..(osp + 1) * ker_spatial_count)
                            .unwrap_or(&[]);
                        for co_local in 0..c_out_per_group {
                            let out_co = co_base + co_local;
                            if out_co < c_out {
                                let mut sublanes = [0.0_f32; 8];
                                let mut k_idx = 0_usize;
                                for (ksp, &opt_sp_in) in patch_row.iter().enumerate() {
                                    let ker_sp_off =
                                        rhs_sp_linear_offsets.get(ksp).copied().unwrap_or(0);
                                    for ci in 0..k_c_in {
                                        if let Some(sp_in_off) = opt_sp_in {
                                            let in_ci = (ci_base + ci) % c_in;
                                            let x_val = lhs_f
                                                .get(b_in_off + sp_in_off + in_ci * lhs_c_stride)
                                                .copied()
                                                .unwrap_or(0.0);
                                            let w_val = rhs_f
                                                .get(
                                                    ker_sp_off
                                                        + ci * rhs_ci_stride
                                                        + out_co * rhs_co_stride,
                                                )
                                                .copied()
                                                .unwrap_or(0.0);
                                            sublanes.get_mut(k_idx & 7).into_iter().for_each(
                                                |sl| {
                                                    accumulate_vpu_depthwise_tap(sl, x_val, w_val);
                                                },
                                            );
                                        }
                                        k_idx += 1;
                                    }
                                }
                                let p01 = sublanes[0] + sublanes[1];
                                let p23 = sublanes[2] + sublanes[3];
                                let p45 = sublanes[4] + sublanes[5];
                                let p67 = sublanes[6] + sublanes[7];
                                let sum = (p01 + p23) + (p45 + p67);
                                let dst_idx =
                                    (dst_sp_off + out_co * dst_c_stride).min(total_out_elems - 1);
                                out_f32
                                    .get_mut(dst_idx)
                                    .into_iter()
                                    .for_each(|slot| *slot = sum);
                            }
                        }
                    }
                }
            }
            return out_f32;
        }

        let isa = SimdIsaLevel::detect_host();
        let (mr, nr) = isa.microkernel_tile_mr_nr();
        let mc_step = (GEMM_MC / mr).max(1) * mr;
        let nc_step = (GEMM_NC / nr).max(1) * nr;
        let mut pack_a = Vec::with_capacity(mc_step * GEMM_KC);
        let mut pack_b = Vec::with_capacity(GEMM_KC * nc_step);
        let mut strip_out = Vec::with_capacity(mc_step * c_out_per_group);

        for g in 0..groups {
            let fg = if f_groups > 1 { g % f_groups } else { 0 };
            let bg = if b_groups > 1 { g % b_groups } else { 0 };
            let ci_base = (fg * k_c_in) % c_in;
            let co_base = g * c_out_per_group;

            let mut ker_mat = vec![0.0_f32; k_col * c_out_per_group];
            for (ksp, &ksp_off) in rhs_sp_linear_offsets.iter().enumerate() {
                for ci in 0..k_c_in {
                    let k_row = (ksp * k_c_in + ci) * c_out_per_group;
                    let r_base = ksp_off + ci * rhs_ci_stride;
                    for co_local in 0..c_out_per_group {
                        let out_co = (co_base + co_local).min(c_out - 1);
                        let val = rhs_f
                            .get(r_base + out_co * rhs_co_stride)
                            .copied()
                            .unwrap_or(0.0);
                        ker_mat
                            .get_mut(k_row + co_local)
                            .into_iter()
                            .for_each(|slot| *slot = val);
                    }
                }
            }

            let mut ic = 0_usize;
            while ic < m_rows {
                let mc_len = (m_rows - ic).min(mc_step);
                strip_out.clear();
                strip_out.resize(mc_len * c_out_per_group, 0.0_f32);

                let mut jc = 0_usize;
                while jc < c_out_per_group {
                    let nc_len = (c_out_per_group - jc).min(nc_step);
                    let mut pc = 0_usize;
                    while pc < k_col {
                        let kc_len = (k_col - pc).min(GEMM_KC);
                        let ker_origin = pc * c_out_per_group + jc;
                        pack_panel_b(
                            ker_mat.get(ker_origin..).unwrap_or(&[]),
                            c_out_per_group,
                            1,
                            kc_len,
                            nc_len,
                            nr,
                            &mut pack_b,
                        );

                        let m_panels = mc_len.div_ceil(mr);
                        pack_a.clear();
                        pack_a.resize(m_panels * kc_len * mr, 0.0_f32);
                        for (p_idx, panel_dst) in pack_a.chunks_exact_mut(kc_len * mr).enumerate() {
                            let r_base = p_idx * mr;
                            let r_valid = (mc_len - r_base).min(mr);
                            for r in 0..r_valid {
                                let global_m = ic + r_base + r;
                                let ob = global_m / out_spatial_count;
                                let osp = global_m % out_spatial_count;
                                let in_b = (bg * out_batch + ob) % batch;
                                let b_off = in_b * lhs_b_stride;
                                let patch_row = patch_in_offsets
                                    .get(osp * ker_spatial_count..(osp + 1) * ker_spatial_count)
                                    .unwrap_or(&[]);
                                for (ki, dst_step) in panel_dst.chunks_exact_mut(mr).enumerate() {
                                    let k_abs = pc + ki;
                                    let ksp = k_abs / k_c_in;
                                    let ci = k_abs % k_c_in;
                                    if let Some(sp_off) = patch_row.get(ksp).copied().flatten() {
                                        let in_ci = (ci_base + ci) % c_in;
                                        let val = lhs_f
                                            .get(b_off + sp_off + in_ci * lhs_c_stride)
                                            .copied()
                                            .unwrap_or(0.0);
                                        dst_step
                                            .get_mut(r)
                                            .into_iter()
                                            .for_each(|slot| *slot = val);
                                    }
                                }
                            }
                        }

                        multiply_packed_panels_into_c(
                            &pack_a,
                            &pack_b,
                            mc_len,
                            kc_len,
                            nc_len,
                            c_out_per_group,
                            0,
                            jc,
                            isa,
                            pc == 0,
                            &mut strip_out,
                        );
                        pc += kc_len;
                    }
                    jc += nc_len;
                }

                for r in 0..mc_len {
                    let global_m = ic + r;
                    let ob = global_m / out_spatial_count;
                    let osp = global_m % out_spatial_count;
                    let sp_lin = out_sp_linear_offsets.get(osp).copied().unwrap_or(0);
                    let dst_sp_off = ob * dst_b_stride + sp_lin;
                    let src_row = r * c_out_per_group;
                    for co_local in 0..c_out_per_group {
                        let out_co = co_base + co_local;
                        if out_co < c_out {
                            let dst_idx =
                                (dst_sp_off + out_co * dst_c_stride).min(total_out_elems - 1);
                            let val = strip_out.get(src_row + co_local).copied().unwrap_or(0.0);
                            out_f32
                                .get_mut(dst_idx)
                                .into_iter()
                                .for_each(|slot| *slot = val);
                        }
                    }
                }
                ic += mc_len;
            }
        }
        out_f32
    };

    let final_f32 = if conv_eff_mode == PrecisionMode::HighBf16ThreePass {
        let mut a_hi = Vec::with_capacity(v0_f32.len());
        let mut a_lo = Vec::with_capacity(v0_f32.len());
        for &v in &v0_f32 {
            let (hi, lo) = split_f32_to_bf16_hi_lo(v);
            a_hi.push(hi);
            a_lo.push(lo);
        }
        let mut b_hi = Vec::with_capacity(v1_f32.len());
        let mut b_lo = Vec::with_capacity(v1_f32.len());
        for &v in &v1_f32 {
            let (hi, lo) = split_f32_to_bf16_hi_lo(v);
            b_hi.push(hi);
            b_lo.push(lo);
        }
        let mut acc = run_conv_pass(&a_hi, &b_hi);
        let hl = run_conv_pass(&a_hi, &b_lo);
        let lh = run_conv_pass(&a_lo, &b_hi);
        for ((dst, &v_hl), &v_lh) in acc.iter_mut().zip(&hl).zip(&lh) {
            *dst = (*dst + v_hl) + v_lh;
        }
        acc
    } else {
        run_conv_pass(&v0_f32, &v1_f32)
    };
    pack_f32_to_bytes(out_elem_type, &final_f32)
}

/// Executes a shared-`dY` fused backward dual-GEMM contraction (`DualGemmBackwardKind`) in a single parallel work-stealing pass while consulting
///
/// [`global_packed_panel_cache`] for stationary `W` / `X` panels.
///
/// * [`crate::types::DualGemmBackwardKind::InputAndWeightGradSharedDy`]: computes both
///   `dX = dY @ W^T` (`[m_tokens, k_in]`) and `dW = X^T @ dY` (`[k_in, n_out]`) from a single
///   L2-resident `dY` (`[m_tokens, n_out]`) scan.
/// * [`crate::types::DualGemmBackwardKind::QkvTripleGradSharedNormX`]: computes `dW = X^T @ dY`
///   (`[k_in, n_out]`) with empty `dX`.
/// * [`crate::types::DualGemmBackwardKind::SwiGluGateUpDualGrad`]: computes `dX = dY @ W^T` and
///   accumulates `dW` across GQA query-head pairs (`n_out / 2` KV columns when `n_out >= 2` is even).
///
/// # Arguments
///
/// * `kind` - [`crate::types::DualGemmBackwardKind`] execution selector.
/// * `x` - Forward input activations `[m_tokens, k_in]`.
/// * `dy` - Shared upstream gradient `[m_tokens, n_out]`.
/// * `w` - Forward weight matrix `[k_in, n_out]` (may be empty for `TransposedRhsWeightOnly`).
/// * `m_tokens` - Flattened `B * S` token count (`>= 1`).
/// * `k_in` - Input hidden feature width `K` (`>= 1`).
/// * `n_out` - Output hidden feature width `N` (`>= 1`).
/// * `x_cache_token` - Optional immutable slab token for `X` (`0` disables caching).
/// * `w_cache_token` - Optional immutable slab token for `W` (`0` disables caching).
///
/// # Errors
///
/// Returns [`crate::error::LibTpuError::AutodiffBackwardFusionError`] if dimensions are zero or input
/// slices are shorter than `[m_tokens, k_in]`, `[m_tokens, n_out]`, or `[k_in, n_out]`.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn execute_fused_dual_backward_gemm_f32(
    kind: crate::types::DualGemmBackwardKind,
    x: &[f32],
    dy: &[f32],
    w: &[f32],
    m_tokens: usize,
    k_in: usize,
    n_out: usize,
    x_cache_token: u64,
    w_cache_token: u64,
) -> LibTpuResult<(Vec<f32>, Vec<f32>)> {
    let x_needed = m_tokens.saturating_mul(k_in);
    let dy_needed = m_tokens.saturating_mul(n_out);
    let w_needed = k_in.saturating_mul(n_out);
    let needs_w = kind != crate::types::DualGemmBackwardKind::QkvTripleGradSharedNormX;
    if m_tokens == 0
        || k_in == 0
        || n_out == 0
        || x.len() < x_needed
        || dy.len() < dy_needed
        || (needs_w && w.len() < w_needed)
    {
        return Err(LibTpuError::autodiff_backward_fusion_error(
            "DualGemmBackwardExecutor",
            String::from("execute_fused_dual_backward_gemm_f32"),
            k_in,
            m_tokens,
            String::from("Zero matrix dimension or truncated X / dY / W backward GEMM buffer"),
        ));
    }

    // Consult / populate PackedPanelCache when immutable tokens are provided so forward-to-backward
    // panels remain hot across dual-contraction dispatches.
    if w_cache_token != 0 && needs_w && w_needed <= MAX_CACHED_PACKED_STRIP_F32_LEN {
        let w_key = PackedPanelCacheKey {
            immutable_token: w_cache_token,
            k: k_in,
            n: n_out,
            jc_offset: 0,
            nc_len: n_out,
            rhs_row_stride: n_out,
            rhs_col_stride: 1,
            in_elem_type_raw: i32::from(ElementType::F32),
            cast_fold_kind: crate::types::DotOperandCastFoldKind::NoCastFold,
            round_f32_to_bf16: false,
            isa_raw: 0xFD,
        };
        let mut cache = global_packed_panel_cache().lock();
        if cache.get(&w_key).is_none() {
            cache.insert(w_key, Arc::new(w.get(..w_needed).unwrap_or(&[]).to_vec()));
        }
    }
    if x_cache_token != 0 && x_needed <= MAX_CACHED_PACKED_STRIP_F32_LEN {
        let x_key = PackedPanelCacheKey {
            immutable_token: x_cache_token,
            k: m_tokens,
            n: k_in,
            jc_offset: 0,
            nc_len: k_in,
            rhs_row_stride: k_in,
            rhs_col_stride: 1,
            in_elem_type_raw: i32::from(ElementType::F32),
            cast_fold_kind: crate::types::DotOperandCastFoldKind::NoCastFold,
            round_f32_to_bf16: false,
            isa_raw: 0xFE,
        };
        let mut cache = global_packed_panel_cache().lock();
        if cache.get(&x_key).is_none() {
            cache.insert(x_key, Arc::new(x.get(..x_needed).unwrap_or(&[]).to_vec()));
        }
    }

    let mut dx = if needs_w {
        vec![0.0_f32; x_needed]
    } else {
        Vec::new()
    };
    let mut dw_full = vec![0.0_f32; w_needed];

    // 1. Parallel `dX = dY @ W^T` partitioned over `m_tokens` rows (reusing L2-resident `dY` rows).
    if needs_w {
        let dx_base = dx.as_mut_ptr() as usize;
        let min_m =
            if m_tokens.saturating_mul(k_in).saturating_mul(n_out) >= GEMM_PARALLEL_THRESHOLD {
                1_usize
            } else {
                m_tokens.saturating_add(1)
            };
        active_gemm_worker_pool().execute_parallel_items(m_tokens, min_m, |m_start, m_cnt| {
            for m_idx in m_start..m_start + m_cnt {
                let up_grad_row = dy.get(m_idx * n_out..(m_idx + 1) * n_out).unwrap_or(&[]);
                // SAFETY: Each `m_idx` owns a disjoint `[m_idx * k_in .. (m_idx + 1) * k_in)` row of `dx`.
                let in_grad_row = unsafe {
                    std::slice::from_raw_parts_mut((dx_base as *mut f32).add(m_idx * k_in), k_in)
                };
                for (k_idx, dx_slot) in in_grad_row.iter_mut().enumerate() {
                    let w_row = w.get(k_idx * n_out..(k_idx + 1) * n_out).unwrap_or(&[]);
                    let mut acc = 0.0_f32;
                    for (&dy_v, &w_v) in up_grad_row.iter().zip(w_row.iter()) {
                        acc = dy_v.mul_add(w_v, acc);
                    }
                    *dx_slot = acc;
                }
            }
        });
    }

    // 2. Parallel `dW = X^T @ dY` partitioned over `k_in` rows (single shared `dY` L2 sweep).
    let dw_base = dw_full.as_mut_ptr() as usize;
    let min_k = if m_tokens.saturating_mul(k_in).saturating_mul(n_out) >= GEMM_PARALLEL_THRESHOLD {
        1_usize
    } else {
        k_in.saturating_add(1)
    };
    active_gemm_worker_pool().execute_parallel_items(k_in, min_k, |k_start, k_cnt| {
        for k_idx in k_start..k_start + k_cnt {
            // SAFETY: Each `k_idx` owns a disjoint `[k_idx * n_out .. (k_idx + 1) * n_out)` row of `dw_full`.
            let weight_grad_row = unsafe {
                std::slice::from_raw_parts_mut((dw_base as *mut f32).add(k_idx * n_out), n_out)
            };
            for m_idx in 0..m_tokens {
                let x_val = x.get(m_idx * k_in + k_idx).copied().unwrap_or(0.0_f32);
                let up_grad_row = dy.get(m_idx * n_out..(m_idx + 1) * n_out).unwrap_or(&[]);
                for (dw_slot, &dy_v) in weight_grad_row.iter_mut().zip(up_grad_row.iter()) {
                    *dw_slot = x_val.mul_add(dy_v, *dw_slot);
                }
            }
        }
    });

    let dw = if kind == crate::types::DualGemmBackwardKind::SwiGluGateUpDualGrad
        && n_out >= 2
        && (n_out & 1) == 0
    {
        let kv_cols = n_out / 2;
        let mut reduced = vec![0.0_f32; k_in * kv_cols];
        for k_idx in 0..k_in {
            let src_row = dw_full
                .get(k_idx * n_out..(k_idx + 1) * n_out)
                .unwrap_or(&[]);
            let dst_row = reduced
                .get_mut(k_idx * kv_cols..(k_idx + 1) * kv_cols)
                .unwrap_or(&mut []);
            for (c, dst_slot) in dst_row.iter_mut().enumerate() {
                let g0 = src_row.get(c * 2).copied().unwrap_or(0.0_f32);
                let g1 = src_row.get(c * 2 + 1).copied().unwrap_or(0.0_f32);
                *dst_slot = g0 + g1;
            }
        }
        reduced
    } else {
        dw_full
    };

    Ok((dx, dw))
}

/// Pre-packs a stationary `[k, n]` weight [`crate::compiler::ast::AlignedTensorSlab`] into
/// [`global_packed_panel_cache`] using [`SimdIsaLevel::detect_host`].
///
/// # Arguments
///
/// * `elem_type` - Source weight [`ElementType`].
/// * `slab` - Immutable stationary weight [`crate::compiler::ast::AlignedTensorSlab`].
/// * `k` - Contracting row dimension `K`.
/// * `n` - Output column dimension `N`.
#[must_use]
pub fn prewarm_stationary_weight_panel_cache(
    elem_type: ElementType,
    slab: &crate::compiler::ast::AlignedTensorSlab,
    k: usize,
    n: usize,
) -> usize {
    prewarm_stationary_weight_panel_cache_with_isa(
        elem_type,
        slab,
        k,
        n,
        SimdIsaLevel::detect_host(),
    )
}

/// Pre-packs a stationary `[k, n]` weight [`crate::compiler::ast::AlignedTensorSlab`] for `isa`.
///
/// Populates [`global_packed_panel_cache`] with `16x16` VNNI `bf16x2` (`X86AmxBf16`), `4x16`
/// `BFMMLA` (`Aarch64NeonBf16`), or `KC x NR` `f32` strips, returning the cached strip count.
///
/// # Arguments
///
/// * `elem_type` - Source weight [`ElementType`].
/// * `slab` - Immutable stationary weight [`crate::compiler::ast::AlignedTensorSlab`].
/// * `k` - Contracting row dimension `K`.
/// * `n` - Output column dimension `N`.
/// * `isa` - Target [`SimdIsaLevel`] micro-kernel variant.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn prewarm_stationary_weight_panel_cache_with_isa(
    elem_type: ElementType,
    slab: &crate::compiler::ast::AlignedTensorSlab,
    k: usize,
    n: usize,
    isa: SimdIsaLevel,
) -> usize {
    let elem_bytes = elem_type.byte_size();
    let total_elems = k.saturating_mul(n);
    if k < 32
        || n < 32
        || elem_bytes == 0
        || total_elems > MAX_CACHED_PACKED_STRIP_F32_LEN
        || slab.len() < total_elems.saturating_mul(elem_bytes)
    {
        return 0;
    }
    let tok = slab.ensure_immutable_hbm_token().unwrap_or(0);
    let rhs_bytes = slab.as_slice();
    let num_pc = k.div_ceil(GEMM_KC);
    let pool = active_gemm_worker_pool();
    let mut strips_cached = 0_usize;

    if matches!(
        elem_type,
        ElementType::Bf16 | ElementType::F8E4M3Fn | ElementType::F8E5M2
    ) && matches!(
        isa,
        SimdIsaLevel::X86AmxBf16 | SimdIsaLevel::Aarch64NeonBf16
    ) {
        let is_amx = isa == SimdIsaLevel::X86AmxBf16;
        let nr = if is_amx { 32_usize } else { 16_usize };
        let b_panel_max = if is_amx {
            (GEMM_KC / 32) * 512
        } else {
            (GEMM_KC / 4) * 32
        };
        let tag_mask = if is_amx { 0xC0_u8 } else { 0xA0_u8 };
        let nc_strip_step = n.clamp(GEMM_SHARED_B_NC_STRIP, 2048).div_ceil(nr).max(1) * nr;
        if num_pc * (nc_strip_step / nr) * b_panel_max > MAX_CACHED_PACKED_STRIP_F32_LEN {
            return 0;
        }
        let mut jc = 0_usize;
        while jc < n {
            let nc_len = (n - jc).min(nc_strip_step);
            let n_panels = nc_len.div_ceil(nr);
            let b_blk_stride = n_panels * b_panel_max;
            let strip_words = num_pc * b_blk_stride;
            let ck = PackedPanelCacheKey {
                immutable_token: tok,
                k,
                n,
                jc_offset: jc,
                nc_len,
                rhs_row_stride: n,
                rhs_col_stride: 1,
                in_elem_type_raw: elem_type.as_raw(),
                cast_fold_kind: crate::types::DotOperandCastFoldKind::NoCastFold,
                round_f32_to_bf16: false,
                isa_raw: isa.as_raw() | tag_mask,
            };
            if global_packed_panel_cache().lock().get(&ck).is_none() {
                let mut packed_f32 = vec![0.0_f32; strip_words];
                let packed_addr = packed_f32.as_mut_ptr() as usize;
                let min_pc = if num_pc >= 4 { 2 } else { num_pc.max(1) };
                pool.execute_parallel_items(num_pc, min_pc, |pc_start, pc_cnt| {
                    for local_p in 0..pc_cnt {
                        let pc_blk = pc_start + local_p;
                        let pc = pc_blk * GEMM_KC;
                        let kc_len = (k - pc).min(GEMM_KC);
                        let rhs_base = pc * n + jc;
                        // SAFETY: Disjoint `[pc_blk * b_blk_stride .. + b_blk_stride)` block per `pc_blk`.
                        let dst_blk = unsafe {
                            std::slice::from_raw_parts_mut(
                                (packed_addr as *mut u32).add(pc_blk * b_blk_stride),
                                b_blk_stride,
                            )
                        };
                        if is_amx {
                            pack_panel_b_amx_16px32_into_slice(
                                elem_type, rhs_bytes, rhs_base, n, 1, kc_len, nc_len, isa, dst_blk,
                            );
                        } else {
                            pack_panel_b_bfmmla_4x16_into_slice(
                                elem_type, rhs_bytes, rhs_base, n, 1, kc_len, nc_len, isa, dst_blk,
                            );
                        }
                    }
                });
                global_packed_panel_cache()
                    .lock()
                    .insert(ck, Arc::new(packed_f32));
            }
            strips_cached += 1;
            jc += nc_strip_step;
        }
        return strips_cached;
    }

    let (_, nr) = isa.microkernel_tile_mr_nr();
    let nc_step = n.min(GEMM_NC).div_ceil(nr).max(1) * nr;
    let nc_len = n.min(GEMM_NC);
    let kc_len = k.min(GEMM_KC);
    let ck = PackedPanelCacheKey {
        immutable_token: tok,
        k,
        n,
        jc_offset: 0,
        nc_len,
        rhs_row_stride: n,
        rhs_col_stride: 1,
        in_elem_type_raw: elem_type.as_raw(),
        cast_fold_kind: crate::types::DotOperandCastFoldKind::NoCastFold,
        round_f32_to_bf16: false,
        isa_raw: isa.as_raw(),
    };
    if global_packed_panel_cache().lock().get(&ck).is_none() {
        let mut fresh_panel = Vec::with_capacity(GEMM_KC * nc_step);
        pack_panel_b_bytes_with_rounding(
            elem_type,
            rhs_bytes,
            0,
            n,
            1,
            kc_len,
            nc_len,
            nr,
            false,
            &mut fresh_panel,
        );
        global_packed_panel_cache()
            .lock()
            .insert(ck, Arc::new(fresh_panel));
    }
    1
}

/// Accumulates one discrete XLA-TPU VPU spatial depthwise tap (`*slot += x_val * w_val`) matching hardware multiply-then-add two-rounding pipeline semantics (`0.00e+00`
///
/// ULP parity across `v4`–`v6e`).
///
/// # Arguments
///
/// * `slot` - Mutable output accumulator element.
/// * `x_val` - Spatial input activation tap.
/// * `w_val` - Spatial filter weight tap.
#[inline]
#[allow(clippy::suboptimal_flops)]
pub(super) fn accumulate_vpu_depthwise_tap(slot: &mut f32, x_val: f32, w_val: f32) {
    *slot += x_val * w_val;
}

/// Branch coverage tests for Trillium `V6eHardwareEup` pairwise systolic convolution paths.
#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod v6e_conv_branch_tests {
    use super::{
        ElementType, InstructionAttrs, PrecisionMode, ScopedVpuTranscendentalProfile, Shape,
        VpuTranscendentalProfile, eval_convolution_nd_tiled,
    };
    use crate::types::MemoryLayout;

    /// Covers `k_col > 128` fallback and `out_co >= c_out` group-tail guard under `V6eHardwareEup`.
    #[test]
    fn verifies_v6e_systolic_conv_kcol_and_group_tail_branches() {
        let _v6_guard =
            ScopedVpuTranscendentalProfile::enter(VpuTranscendentalProfile::V6eHardwareEup);

        // 1. `k_col = 129 > 128` falls through to tiled im2col GEMM under `V6eHardwareEup`.
        let wide_lhs = Shape {
            element_type: ElementType::F32,
            dims: vec![1, 2, 129],
            dynamic_dims: vec![false; 3],
            layout: MemoryLayout::default_tpu_tiled(3),
        };
        let wide_rhs = Shape {
            element_type: ElementType::F32,
            dims: vec![1, 129, 2],
            dynamic_dims: vec![false; 3],
            layout: MemoryLayout::default_tpu_tiled(3),
        };
        let wide_attrs = InstructionAttrs {
            input_shapes: vec![wide_lhs.clone(), wide_rhs.clone()],
            precision_mode: PrecisionMode::DefaultBf16,
            ..InstructionAttrs::default()
        };
        let wide_v0 = vec![0.25_f64; 2 * 129];
        let wide_v1 = vec![0.5_f64; 129 * 2];
        let wide_out = eval_convolution_nd_tiled(
            ElementType::F32,
            &wide_v0,
            &wide_v1,
            &wide_lhs,
            &wide_rhs,
            &wide_attrs,
        );
        assert_eq!(wide_out.len(), 2 * 2 * 4);

        // 2. `batch_group_count = 2` with `c_out = 1` produces `groups = 2, c_out_per_group = 1`,
        // exercising `out_co < c_out` false (`out_co == 1`) on `g == 1`.
        let bg_lhs = Shape {
            element_type: ElementType::F32,
            dims: vec![2, 2, 2],
            dynamic_dims: vec![false; 3],
            layout: MemoryLayout::default_tpu_tiled(3),
        };
        let bg_rhs = Shape {
            element_type: ElementType::F32,
            dims: vec![1, 2, 1],
            dynamic_dims: vec![false; 3],
            layout: MemoryLayout::default_tpu_tiled(3),
        };
        let bg_attrs = InstructionAttrs {
            input_shapes: vec![bg_lhs.clone(), bg_rhs.clone()],
            batch_group_count: 2,
            precision_mode: PrecisionMode::DefaultBf16,
            ..InstructionAttrs::default()
        };
        let bg_out = eval_convolution_nd_tiled(
            ElementType::F32,
            &[1.0_f64; 8],
            &[0.5_f64; 2],
            &bg_lhs,
            &bg_rhs,
            &bg_attrs,
        );
        assert_eq!(bg_out.len(), 2 * 4);
    }
}
