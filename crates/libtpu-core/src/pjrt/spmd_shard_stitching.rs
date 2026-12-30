//! SPMD shard stitching/extraction and `execute_all_devices_with_options` entry router.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use crate::proto::{CompileOptionsProtoExt as _, ProtoSchemaMessage as _};

impl PjrtCoreLoadedExecutable {
    /// Reconstructs a global tensor byte buffer from per-device shard byte buffers according to
    /// `sharding` (`xla.OpSharding`).
    ///
    /// # Arguments
    ///
    /// * `global_shape` - Unpartitioned global tensor [`Shape`].
    /// * `sharding` - Parameter [`crate::proto::OpShardingProto`].
    /// * `per_dev_bytes` - Per-device raw shard buffers indexed by addressable partition `0..N`.
    #[allow(clippy::too_many_lines)]
    pub(super) fn stitch_global_input_from_shards(
        global_shape: &Shape,
        sharding: &crate::proto::OpShardingProto,
        per_dev_bytes: &[Vec<u8>],
    ) -> Vec<u8> {
        if sharding.r#type != 3 || sharding.tile_assignment_dimensions.is_empty() {
            return per_dev_bytes.first().cloned().unwrap_or_default();
        }
        let rank = global_shape.rank();
        let data_tile_dims: Vec<i64> = (0..rank)
            .map(|ax| {
                sharding
                    .tile_assignment_dimensions
                    .get(ax)
                    .copied()
                    .unwrap_or(1)
                    .max(1)
            })
            .collect();
        let rep_factor = if sharding.replicate_on_last_tile_dim {
            usize::try_from(
                sharding
                    .tile_assignment_dimensions
                    .last()
                    .copied()
                    .unwrap_or(1)
                    .max(1),
            )
            .unwrap_or(1)
        } else {
            1
        };
        let shard_dims: smallvec::SmallVec<[usize; 8]> = (0..rank)
            .map(|ax| {
                let g = global_shape.dims.get(ax).copied().unwrap_or(1).max(1);
                let t = data_tile_dims.get(ax).copied().unwrap_or(1).max(1);
                usize::try_from((g + t - 1) / t).unwrap_or(1).max(1)
            })
            .collect();
        let glob_dims: smallvec::SmallVec<[usize; 8]> = (0..rank)
            .map(|ax| {
                usize::try_from(global_shape.dims.get(ax).copied().unwrap_or(1))
                    .unwrap_or(1)
                    .max(1)
            })
            .collect();
        let mut glob_strides = smallvec::SmallVec::<[usize; 8]>::from_elem(1_usize, rank);
        for ax in (0..rank.saturating_sub(1)).rev() {
            let next_s = glob_strides.get(ax + 1).copied().unwrap_or(1);
            let next_d = glob_dims.get(ax + 1).copied().unwrap_or(1);
            glob_strides
                .get_mut(ax)
                .into_iter()
                .for_each(|slot| *slot = next_s.saturating_mul(next_d));
        }
        let tile_sh = Shape {
            element_type: ElementType::S32,
            dims: data_tile_dims,
            dynamic_dims: vec![false; rank],
            layout: crate::types::MemoryLayout::default_tpu_tiled(rank),
        };
        let et = global_shape.element_type;
        let elem_bits = et.bit_size();
        if rank > 0 && elem_bits >= 8 {
            let elem_bytes = elem_bits / 8;
            let mut global_out =
                vec![0_u8; global_shape.element_count().saturating_mul(elem_bytes)];
            let shard_inner_width = shard_dims.last().copied().unwrap_or(1);
            let global_inner_width = glob_dims.last().copied().unwrap_or(1);
            let outer_rows: usize = shard_dims
                .get(..rank - 1)
                .unwrap_or(&[])
                .iter()
                .fold(1_usize, |a, &b| a.saturating_mul(b));

            for tile_lin in 0..tile_sh.element_count() {
                let t_coords = tile_sh.linear_to_coords(tile_lin);
                let dev_slot = tile_lin.saturating_mul(rep_factor);
                let dev_idx = sharding
                    .tile_assignment_devices
                    .get(dev_slot)
                    .and_then(|&d| usize::try_from(d).ok())
                    .unwrap_or(tile_lin);
                let shard_raw = per_dev_bytes.get(dev_idx).map_or(&[][..], Vec::as_slice);
                let inner_t_off = t_coords
                    .last()
                    .copied()
                    .unwrap_or(0)
                    .saturating_mul(shard_inner_width);
                if inner_t_off >= global_inner_width {
                    continue;
                }
                let valid_inner = shard_inner_width.min(global_inner_width - inner_t_off);
                let copy_bytes = valid_inner.saturating_mul(elem_bytes);

                for outer_lin in 0..outer_rows {
                    let mut rem = outer_lin;
                    let mut g_outer_base = 0_usize;
                    let mut row_valid = true;
                    for ax in (0..rank - 1).rev() {
                        let s_ext = shard_dims.get(ax).copied().unwrap_or(1);
                        let g_ext = glob_dims.get(ax).copied().unwrap_or(1);
                        let s_c = rem % s_ext;
                        rem /= s_ext;
                        let gc = t_coords.get(ax).copied().unwrap_or(0).saturating_mul(s_ext) + s_c;
                        if gc >= g_ext {
                            row_valid = false;
                            break;
                        }
                        g_outer_base = g_outer_base.saturating_add(
                            gc.saturating_mul(glob_strides.get(ax).copied().unwrap_or(1)),
                        );
                    }
                    if !row_valid {
                        continue;
                    }
                    let src_byte_off = outer_lin
                        .saturating_mul(shard_inner_width)
                        .saturating_mul(elem_bytes);
                    let dst_byte_off = (g_outer_base + inner_t_off).saturating_mul(elem_bytes);
                    let avail = shard_raw.len().saturating_sub(src_byte_off).min(copy_bytes);
                    if let (Some(src_sub), Some(dst_sub)) = (
                        shard_raw.get(src_byte_off..src_byte_off + avail),
                        global_out.get_mut(dst_byte_off..dst_byte_off + avail),
                    ) {
                        dst_sub.copy_from_slice(src_sub);
                    }
                }
            }
            return global_out;
        }

        let shard_elems: usize = shard_dims.iter().fold(1_usize, |a, &b| a.saturating_mul(b));
        let mut global_f64 = vec![0.0_f64; global_shape.element_count()];
        for tile_lin in 0..tile_sh.element_count() {
            let t_coords = tile_sh.linear_to_coords(tile_lin);
            let dev_slot = tile_lin.saturating_mul(rep_factor);
            let dev_idx = sharding
                .tile_assignment_devices
                .get(dev_slot)
                .and_then(|&d| usize::try_from(d).ok())
                .unwrap_or(tile_lin);
            let shard_vals = per_dev_bytes
                .get(dev_idx)
                .map(|b| et.unpack_to_f64_vec(b))
                .unwrap_or_default();
            for s_lin in 0..shard_elems {
                let mut rem = s_lin;
                let mut g_lin = 0_usize;
                let mut valid = true;
                for ax in (0..rank).rev() {
                    let s_ext = shard_dims.get(ax).copied().unwrap_or(1);
                    let g_ext = glob_dims.get(ax).copied().unwrap_or(1);
                    let s_c = rem % s_ext;
                    rem /= s_ext;
                    let gc = t_coords.get(ax).copied().unwrap_or(0) * s_ext + s_c;
                    if gc >= g_ext {
                        valid = false;
                        break;
                    }
                    g_lin += gc * glob_strides.get(ax).copied().unwrap_or(1);
                }
                if valid {
                    global_f64.get_mut(g_lin).into_iter().for_each(|dst_slot| {
                        *dst_slot = shard_vals.get(s_lin).copied().unwrap_or(0.0);
                    });
                }
            }
        }
        et.pack_from_f64_slice(&global_f64)
    }

    /// Extracts device `dev_idx`'s local shard byte buffer from `global_bytes` according to `sharding`.
    ///
    /// # Arguments
    ///
    /// * `global_shape` - Unpartitioned global output [`Shape`].
    /// * `local_shape` - Per-partition local output [`Shape`].
    /// * `sharding` - Output [`crate::proto::OpShardingProto`].
    /// * `global_bytes` - Global output tensor byte buffer.
    /// * `dev_idx` - Partition index (`0..num_partitions`).
    #[allow(clippy::too_many_lines)]
    pub(super) fn extract_device_shard_from_global(
        global_shape: &Shape,
        local_shape: &Shape,
        sharding: &crate::proto::OpShardingProto,
        global_bytes: &[u8],
        dev_idx: usize,
    ) -> Vec<u8> {
        if sharding.r#type != 3 || sharding.tile_assignment_dimensions.is_empty() {
            return global_bytes.to_vec();
        }
        let rank = global_shape.rank();
        let data_tile_dims: Vec<i64> = (0..rank)
            .map(|ax| {
                sharding
                    .tile_assignment_dimensions
                    .get(ax)
                    .copied()
                    .unwrap_or(1)
                    .max(1)
            })
            .collect();
        let rep_factor = if sharding.replicate_on_last_tile_dim {
            usize::try_from(
                sharding
                    .tile_assignment_dimensions
                    .last()
                    .copied()
                    .unwrap_or(1)
                    .max(1),
            )
            .unwrap_or(1)
        } else {
            1
        };
        let tile_sh = Shape {
            element_type: ElementType::S32,
            dims: data_tile_dims,
            dynamic_dims: vec![false; rank],
            layout: crate::types::MemoryLayout::default_tpu_tiled(rank),
        };
        let dev_i64 = i64::try_from(dev_idx).unwrap_or(0);
        let flat_pos = sharding
            .tile_assignment_devices
            .iter()
            .position(|&d| d == dev_i64)
            .unwrap_or(dev_idx);
        let tile_lin = flat_pos / rep_factor.max(1);
        let t_coords = tile_sh.linear_to_coords(tile_lin);
        let loc_dims: smallvec::SmallVec<[usize; 8]> = (0..rank)
            .map(|ax| {
                usize::try_from(local_shape.dims.get(ax).copied().unwrap_or(1))
                    .unwrap_or(1)
                    .max(1)
            })
            .collect();
        let glob_dims: smallvec::SmallVec<[usize; 8]> = (0..rank)
            .map(|ax| {
                usize::try_from(global_shape.dims.get(ax).copied().unwrap_or(1))
                    .unwrap_or(1)
                    .max(1)
            })
            .collect();
        let mut glob_strides = smallvec::SmallVec::<[usize; 8]>::from_elem(1_usize, rank);
        for ax in (0..rank.saturating_sub(1)).rev() {
            let next_s = glob_strides.get(ax + 1).copied().unwrap_or(1);
            let next_d = glob_dims.get(ax + 1).copied().unwrap_or(1);
            glob_strides
                .get_mut(ax)
                .into_iter()
                .for_each(|slot| *slot = next_s.saturating_mul(next_d));
        }
        let et = global_shape.element_type;
        let elem_bits = et.bit_size();
        if rank > 0 && elem_bits >= 8 {
            let elem_bytes = elem_bits / 8;
            let mut local_out = vec![0_u8; local_shape.element_count().saturating_mul(elem_bytes)];
            let local_inner_width = loc_dims.last().copied().unwrap_or(1);
            let global_inner_width = glob_dims.last().copied().unwrap_or(1);
            let inner_t_base = t_coords
                .last()
                .copied()
                .unwrap_or(0)
                .saturating_mul(local_inner_width);
            let outer_rows: usize = loc_dims
                .get(..rank - 1)
                .unwrap_or(&[])
                .iter()
                .fold(1_usize, |a, &b| a.saturating_mul(b));

            for outer_lin in 0..outer_rows {
                let mut rem = outer_lin;
                let mut g_outer_base = 0_usize;
                for ax in (0..rank - 1).rev() {
                    let l_ext = loc_dims.get(ax).copied().unwrap_or(1);
                    let g_ext = glob_dims.get(ax).copied().unwrap_or(1);
                    let s_c = rem % l_ext;
                    rem /= l_ext;
                    let gc = (t_coords.get(ax).copied().unwrap_or(0) * l_ext + s_c)
                        .min(g_ext.saturating_sub(1));
                    g_outer_base = g_outer_base.saturating_add(
                        gc.saturating_mul(glob_strides.get(ax).copied().unwrap_or(1)),
                    );
                }
                let dst_row_byte_off = outer_lin
                    .saturating_mul(local_inner_width)
                    .saturating_mul(elem_bytes);
                if inner_t_base + local_inner_width <= global_inner_width {
                    let src_byte_off = (g_outer_base + inner_t_base).saturating_mul(elem_bytes);
                    let copy_len = local_inner_width.saturating_mul(elem_bytes);
                    let avail = global_bytes
                        .len()
                        .saturating_sub(src_byte_off)
                        .min(copy_len);
                    if let (Some(src_sub), Some(dst_sub)) = (
                        global_bytes.get(src_byte_off..src_byte_off + avail),
                        local_out.get_mut(dst_row_byte_off..dst_row_byte_off + avail),
                    ) {
                        dst_sub.copy_from_slice(src_sub);
                    }
                } else {
                    for ic in 0..local_inner_width {
                        let gc_in = (inner_t_base + ic).min(global_inner_width.saturating_sub(1));
                        let src_off = (g_outer_base + gc_in).saturating_mul(elem_bytes);
                        let dst_off = dst_row_byte_off + ic.saturating_mul(elem_bytes);
                        global_bytes
                            .get(src_off..src_off + elem_bytes)
                            .zip(local_out.get_mut(dst_off..dst_off + elem_bytes))
                            .into_iter()
                            .for_each(|(s_el, d_el)| d_el.copy_from_slice(s_el));
                    }
                }
            }
            return local_out;
        }

        let global_vals = et.unpack_to_f64_vec(global_bytes);
        let mut local_vals = vec![0.0_f64; local_shape.element_count()];
        for (s_lin, dst_val) in local_vals.iter_mut().enumerate() {
            let mut rem = s_lin;
            let mut g_lin = 0_usize;
            for ax in (0..rank).rev() {
                let l_ext = loc_dims.get(ax).copied().unwrap_or(1);
                let g_ext = glob_dims.get(ax).copied().unwrap_or(1);
                let s_c = rem % l_ext;
                rem /= l_ext;
                let gc = (t_coords.get(ax).copied().unwrap_or(0) * l_ext + s_c)
                    .min(g_ext.saturating_sub(1));
                g_lin += gc * glob_strides.get(ax).copied().unwrap_or(1);
            }
            *dst_val = global_vals.get(g_lin).copied().unwrap_or(0.0);
        }
        et.pack_from_f64_slice(&local_vals)
    }

    /// Resolves an [`crate::proto::OpShardingProto`] for an in-graph `SPMDFullToShardShape` or `SPMDShardToFullShape` transition,
    ///
    /// inferring tile factors from `(global_shape, local_shape)` when `sharding_spec` is `{manual}` or unannotated.
    ///
    /// # Arguments
    ///
    /// * `sharding_spec` - Raw `mhlo.sharding` / `sdy.sharding` attribute string.
    /// * `global_shape` - Full unpartitioned tensor [`Shape`].
    /// * `local_shape` - Per-partition shard [`Shape`].
    /// * `num_devs` - Number of participating addressable devices.
    #[must_use]
    pub(super) fn resolve_spmd_manual_sharding_proto(
        sharding_spec: &str,
        global_shape: &Shape,
        local_shape: &Shape,
        num_devs: usize,
    ) -> crate::proto::OpShardingProto {
        let mut proto =
            crate::compiler::ParsedShardingSpec::from_str_with_partitions(sharding_spec, num_devs)
                .to_op_sharding_proto();
        if proto.r#type != 3 && global_shape.rank() == local_shape.rank() && global_shape.rank() > 0
        {
            let mut factors = Vec::with_capacity(global_shape.rank() + 1);
            let mut prod = 1_i64;
            for (&g_d, &l_d) in global_shape.dims.iter().zip(&local_shape.dims) {
                let f = if l_d > 0 && g_d > l_d {
                    (g_d + l_d - 1) / l_d
                } else {
                    1
                };
                factors.push(f);
                prod = prod.saturating_mul(f);
            }
            if prod > 1 {
                let n_i64 = i64::try_from(num_devs).unwrap_or(prod).max(prod);
                let replicate_last = if n_i64 > prod && (n_i64 % prod) == 0 {
                    factors.push(n_i64 / prod);
                    true
                } else {
                    false
                };
                let total = factors.iter().fold(1_i64, |a, &b| a.saturating_mul(b));
                proto.r#type = 3;
                proto.tile_assignment_dimensions = factors;
                proto.tile_assignment_devices = (0..total).collect();
                proto.replicate_on_last_tile_dim = replicate_last;
            }
        }
        proto
    }

    /// Estimates the per-shard arithmetic work (output elements scaled by contraction `K`)
    /// executed across a contiguous [`crate::compiler::TpuInstructionBundle`] span.
    ///
    /// # Arguments
    ///
    /// * `bundles` - Contiguous [`crate::compiler::TpuInstructionBundle`] span without cross-shard barriers.
    #[must_use]
    pub(super) fn estimate_spmd_span_work(
        bundles: &[crate::compiler::TpuInstructionBundle],
    ) -> usize {
        let mut total_work = 0_usize;
        for b in bundles {
            let out_elems = b
                .attrs
                .output_shape
                .as_ref()
                .map_or(0, Shape::element_count);
            let in_elems = b.attrs.input_shapes.first().map_or(0, Shape::element_count);
            let span_elems = out_elems.max(in_elems);
            let k_mult = if b.opcode == crate::compiler::TpuOpCode::DotGeneralF32 {
                let raw_k = b
                    .attrs
                    .input_shapes
                    .first()
                    .and_then(|s| s.dims.last().copied())
                    .and_then(|d| usize::try_from(d).ok())
                    .unwrap_or(1);
                let is_narrow = b
                    .attrs
                    .input_shapes
                    .first()
                    .is_some_and(|s| s.element_type.byte_size() <= 2);
                if is_narrow { (raw_k / 2).max(1) } else { raw_k }
            } else {
                1
            };
            total_work = total_work.saturating_add(span_elems.saturating_mul(k_mult));
        }
        total_work
    }

    /// Returns `true` when `groups` specifies a single full-world `expected_replicas` reduction
    /// (either implicit `[]` or a single `expected_replicas`-device group).
    ///
    /// # Arguments
    ///
    /// * `groups` - `replica_groups` matrix on a collective [`crate::compiler::TpuInstructionBundle`].
    /// * `expected_replicas` - Active world size (`>= 1`).
    #[must_use]
    pub(super) fn is_full_world_n_replica_sum_groups(
        groups: &[Vec<usize>],
        expected_replicas: usize,
    ) -> bool {
        match groups {
            [] => true,
            [single] => single.len() == expected_replicas,
            _ => false,
        }
    }

    /// Returns `true` when `groups` specifies a single full-world 4-replica reduction
    /// (either implicit `[]` or a single 4-device group `[[..; 4]]`).
    ///
    /// # Arguments
    ///
    /// * `groups` - `replica_groups` matrix on a collective [`crate::compiler::TpuInstructionBundle`].
    #[cfg(test)]
    #[must_use]
    pub(super) fn is_full_world_4_replica_sum_groups(groups: &[Vec<usize>]) -> bool {
        Self::is_full_world_n_replica_sum_groups(groups, 4)
    }

    /// Returns `true` when `bundles` performs sub-`64K` per-shard work (`< 65_536` estimated MACs/elements),
    ///
    /// making single-thread inline shard stepping faster than parallel worker dispatch.
    ///
    /// # Arguments
    ///
    /// * `bundles` - Contiguous [`crate::compiler::TpuInstructionBundle`] span without cross-shard barriers.
    #[must_use]
    pub(super) fn is_lightweight_spmd_span(
        bundles: &[crate::compiler::TpuInstructionBundle],
    ) -> bool {
        Self::estimate_spmd_span_work(bundles) < 65_536
    }

    /// Returns `true` when `bundles` contains an in-graph `SPMDFullToShardShape` or `SPMDShardToFullShape` transition whose runtime device shard byte size differs from its
    ///
    /// output byte size (requiring cross-device host slicing or stitching).
    ///
    /// # Arguments
    ///
    /// * `bundles` - Top-level instruction sequence of the compiled program.
    /// * `first_shard_registers` - Initial per-slot register buffers on device shard `0`.
    pub(super) fn needs_manual_spmd_reshard(
        bundles: &[crate::compiler::TpuInstructionBundle],
        first_shard_registers: &[Vec<u8>],
    ) -> bool {
        let mut slot_lens: Vec<usize> = first_shard_registers.iter().map(Vec::len).collect();
        for b in bundles {
            let src_len = b
                .operand_slots
                .first()
                .and_then(|&s| slot_lens.get(s).copied())
                .unwrap_or(0);
            let target = b.attrs.custom_call_target.as_str();
            let is_sharding_alias = matches!(
                target,
                "Sharding" | "xla.sdy.GlobalToLocalShape" | "xla.sdy.LocalToGlobalShape"
            );
            let out_bytes = if is_sharding_alias && src_len > 0 {
                src_len
            } else {
                b.attrs
                    .output_shape
                    .as_ref()
                    .map_or(src_len, |sh| sh.unpadded_byte_size().0)
            };
            if (target == "SPMDFullToShardShape" && out_bytes > 0 && src_len > out_bytes)
                || (target == "SPMDShardToFullShape" && src_len > 0 && out_bytes > src_len)
            {
                return true;
            }
            if let Some(cell) = slot_lens.get_mut(b.output_slot) {
                *cell = out_bytes;
            }
        }
        false
    }

    /// Pre-extracts stationary parameter `SPMDFullToShardShape` (`src_len > out_bytes`) device
    /// shards across `shard_states`, returning `true` when no non-stationary or cross-device
    /// `SPMDShardToFullShape` reshard remains so single-launch `HardwareAsyncDmaRing` can run.
    ///
    /// # Arguments
    ///
    /// * `bundles` - Top-level instruction bundles of the compiled SPMD program.
    /// * `num_devs` - Number of concurrent SPMD devices (`>= 4`).
    /// * `shard_states` - Mutable per-device [`AlignedSpmdDeviceShardState`] bank.
    pub(super) fn preextract_stationary_spmd_param_shards(
        bundles: &[crate::compiler::TpuInstructionBundle],
        num_devs: usize,
        shard_states: &mut [Mutex<AlignedSpmdDeviceShardState>],
    ) -> bool {
        let mut slot_lens: Vec<usize> = shard_states.first_mut().map_or_else(Vec::new, |m| {
            m.get_mut().registers.iter().map(Vec::len).collect()
        });
        let mut aliases: smallvec::SmallVec<[(usize, usize); 8]> = smallvec::SmallVec::new();
        let mut written: smallvec::SmallVec<[usize; 32]> = smallvec::SmallVec::new();
        let mut pre_extracted: smallvec::SmallVec<
            [(&crate::compiler::TpuInstructionBundle, &Shape, usize, usize); 8],
        > = smallvec::SmallVec::new();
        for (b_pos, b) in bundles.iter().enumerate() {
            let raw_src = b.operand_slots.first().copied().unwrap_or(0);
            let src_s = aliases
                .iter()
                .rev()
                .find(|&&(f, _)| f == raw_src)
                .map_or(raw_src, |&(_, t)| t);
            let target = b.attrs.custom_call_target.as_str();
            let first_src_len = slot_lens.get(src_s).copied().unwrap_or(0);
            let is_sharding_alias = matches!(
                target,
                "Sharding" | "xla.sdy.GlobalToLocalShape" | "xla.sdy.LocalToGlobalShape"
            );
            let out_bytes = if is_sharding_alias && first_src_len > 0 {
                first_src_len
            } else {
                b.attrs
                    .output_shape
                    .as_ref()
                    .map_or(first_src_len, |sh| sh.unpadded_byte_size().0)
            };
            let stationary_src = !written.contains(&src_s)
                && !bundles.iter().skip(b_pos + 1).any(|later| {
                    (0..=later.attrs.extra_output_shapes.len())
                        .any(|off| later.output_slot.saturating_add(off) == b.output_slot)
                })
                && shard_states.iter_mut().all(|m| {
                    m.get_mut()
                        .register_buf_ids
                        .get(src_s)
                        .copied()
                        .unwrap_or(0)
                        != 0
                });
            if is_sharding_alias && stationary_src && b.output_slot != src_s {
                slot_lens
                    .get_mut(b.output_slot)
                    .into_iter()
                    .for_each(|cell| *cell = out_bytes);
                aliases.push((b.output_slot, src_s));
                continue;
            }
            if target == "SPMDShardToFullShape" && first_src_len > 0 && out_bytes > first_src_len {
                return false;
            }
            if target == "SPMDFullToShardShape"
                && let Some(out_sh) = b.attrs.output_shape.as_ref()
                && out_bytes > 0
                && first_src_len > out_bytes
            {
                if !stationary_src {
                    return false;
                }
                slot_lens
                    .get_mut(b.output_slot)
                    .into_iter()
                    .for_each(|cell| *cell = out_bytes);
                pre_extracted.push((b, out_sh, src_s, out_bytes));
                written.push(b.output_slot);
                continue;
            }
            slot_lens
                .get_mut(b.output_slot)
                .into_iter()
                .for_each(|cell| *cell = out_bytes);
            written.push(b.output_slot);
        }
        for (b, out_sh, src_s, out_bytes) in pre_extracted {
            for (dev_idx, shard_mtx) in shard_states.iter_mut().enumerate() {
                let st = shard_mtx.get_mut();
                let s_bid = st.register_buf_ids.get(src_s).copied().unwrap_or(0);
                let shard_bid = ((s_bid
                    ^ u64::from(b.pc_offset)
                        .wrapping_add(1)
                        .wrapping_mul(0x9E37_79B9_7F4A_7C15))
                    ^ ((dev_idx as u64)
                        .wrapping_add(1)
                        .wrapping_mul(0x517C_C1B7_2722_0A95)))
                    | 1;
                if st.register_buf_ids.get(b.output_slot).copied() == Some(shard_bid)
                    && st.registers.get(b.output_slot).map_or(0, Vec::len) == out_bytes
                {
                    continue;
                }
                st.clear_slot_token(b.output_slot);
                let mut extracted = {
                    let src_bytes = st.registers.get(src_s).map_or(&[][..], Vec::as_slice);
                    let inferred_global = b
                        .attrs
                        .input_shapes
                        .first()
                        .filter(|s| s.unpadded_byte_size().0 == src_bytes.len())
                        .cloned()
                        .unwrap_or_else(|| {
                            let mut g = out_sh.clone();
                            let factor =
                                i64::try_from((src_bytes.len() / out_bytes).max(1)).unwrap_or(1);
                            if let Some(d0) = g.dims.first_mut() {
                                *d0 = d0.saturating_mul(factor);
                            }
                            g
                        });
                    let sh_proto = Self::resolve_spmd_manual_sharding_proto(
                        &b.attrs.sharding_spec,
                        &inferred_global,
                        out_sh,
                        num_devs,
                    );
                    Self::extract_device_shard_from_global(
                        &inferred_global,
                        out_sh,
                        &sh_proto,
                        src_bytes,
                        dev_idx,
                    )
                };
                extracted.resize(out_bytes, 0);
                Self::write_register_slot(&mut st.registers, b.output_slot, extracted);
                st.record_slot_token(b.output_slot, shard_bid);
            }
        }
        true
    }

    /// Executes the loaded program across all `addressable_devices` (`PJRT_LoadedExecutable_Execute`), returning one `Vec<PjrtCoreBuffer>` output list per addressable device,
    ///
    /// and synchronizing cross-replica collective operations (`AllReduce`, `AllGather`, `ReduceScatter`, `AllToAll`, `CollectivePermute`) via [`crate::hal::SpmdCollectiveRendezvousEngine`] and [`SpmdDeviceWorkerPool`].
    ///
    /// # Arguments
    ///
    /// * `memory_id` - Default output memory space ID.
    /// * `per_device_inputs` - Slice of input buffer slices, one per addressable device.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the executable or any input buffer is deleted or if execution fails.
    pub fn execute_all_devices(
        &self,
        memory_id: MemorySpaceId,
        per_device_inputs: &[&[&PjrtCoreBuffer]],
    ) -> LibTpuResult<Vec<Vec<PjrtCoreBuffer>>> {
        self.execute_all_devices_with_options(memory_id, per_device_inputs, &[])
    }

    /// Executes the loaded program across all `addressable_devices` honoring `non_donatable_input_indices`,
    ///
    /// dispatching contiguous per-device compute spans in parallel on [`SpmdDeviceWorkerPool`] synchronized by cache-line-aligned [`crate::types::CollectiveBarrierEpoch`] barriers.
    ///
    /// # Arguments
    ///
    /// * `memory_id` - Default output memory space ID.
    /// * `per_device_inputs` - Slice of input buffer slices, one per addressable device.
    /// * `non_donatable_input_indices` - Parameter indices excluded from zero-copy buffer donation.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the executable or any non-donated input buffer is deleted,
    /// [`LibTpuError::BufferDonationAliasConflict`] on donation conflicts, or if execution fails.
    #[allow(clippy::too_many_lines)]
    pub fn execute_all_devices_with_options(
        &self,
        memory_id: MemorySpaceId,
        per_device_inputs: &[&[&PjrtCoreBuffer]],
        non_donatable_input_indices: &[usize],
    ) -> LibTpuResult<Vec<Vec<PjrtCoreBuffer>>> {
        if self.is_deleted() {
            return Err(LibTpuError::ExecutableDeleted {
                executable_id: self.executable.id.0,
            });
        }
        for &dev_id in &self.addressable_devices {
            self.ensure_strict_hardware_compute_available(dev_id)?;
        }
        let vpu_profile = self.hal.hardware_vpu_transcendental_profile();
        let _vpu_profile_guard = crate::hal::ScopedVpuTranscendentalProfile::enter(vpu_profile);
        let prog = &self.executable.program;
        let num_devs = self.addressable_devices.len();
        let mut has_manual_spmd_body = false;
        for b in &prog.instruction_bundles {
            if b.attrs.custom_call_target == "SPMDFullToShardShape"
                || b.attrs.custom_call_target == "SPMDShardToFullShape"
            {
                has_manual_spmd_body = true;
                break;
            }
        }
        let first_dev = self
            .addressable_devices
            .first()
            .copied()
            .unwrap_or(DeviceId(0));
        let bypass_host_spmd_for_physical_ici = self.hal.uses_bare_metal_physical_ici(first_dev);
        if !bypass_host_spmd_for_physical_ici
            && prog.num_partitions > 1
            && num_devs > 1
            && (!prog.explicit_parameter_shardings.is_empty()
                || !prog.explicit_output_shardings.is_empty())
            && !has_manual_spmd_body
        {
            let mut per_dev_donations = Vec::with_capacity(num_devs);
            for (dev_idx, &dev_id) in self.addressable_devices.iter().enumerate() {
                let dev_in = per_device_inputs.get(dev_idx).copied().unwrap_or(&[]);
                let plan =
                    self.resolve_device_donation_plan(dev_id, dev_in, non_donatable_input_indices);
                per_dev_donations.push(plan?);
            }
            for dev_idx in 0..num_devs {
                let dev_in = per_device_inputs.get(dev_idx).copied().unwrap_or(&[]);
                for p_idx in 0..prog.global_parameter_shapes.len() {
                    if let Some(&buf) = dev_in.get(p_idx)
                        && buf.is_deleted()
                    {
                        return Err(LibTpuError::BufferDeleted {
                            buffer_id: buf.id.0,
                        });
                    }
                }
            }
            let auto_spmd_memo_key = if self.pure_small_spmd_eligible {
                Self::build_spmd_pure_lineage_key(
                    num_devs,
                    prog.global_parameter_shapes.len(),
                    per_device_inputs,
                    &per_dev_donations,
                )
            } else {
                None
            };
            if let Some(ref key) = auto_spmd_memo_key {
                let cur_ep = crate::runtime_state::current_hal_hbm_write_epoch();
                if let Some(hit) = self.try_hit_pure_small_spmd_cache(memory_id, cur_ep, key, false)
                {
                    return Ok(hit);
                }
            }
            let mut global_param_arcs: Vec<Arc<CachedStitchedGlobalParam>> =
                Vec::with_capacity(prog.global_parameter_shapes.len());
            for (p_idx, glob_sh) in prog.global_parameter_shapes.iter().enumerate() {
                let param_buf_ids: smallvec::SmallVec<[u64; 8]> = (0..num_devs)
                    .map(|dev_idx| {
                        per_device_inputs
                            .get(dev_idx)
                            .and_then(|s| s.get(p_idx))
                            .map_or(0, |b| b.id.0)
                    })
                    .collect();
                let cached_hit = self
                    .stitched_param_cache
                    .lock()
                    .get(p_idx)
                    .and_then(Option::as_ref)
                    .filter(|(ids, _)| *ids == param_buf_ids)
                    .map(|(_, arc_p)| Arc::clone(arc_p));
                let param_arc = if let Some(hit) = cached_hit {
                    hit
                } else {
                    let mut shards = Vec::with_capacity(num_devs);
                    for dev_idx in 0..num_devs {
                        let dev_in = per_device_inputs.get(dev_idx).copied().unwrap_or(&[]);
                        if let Some(&buf) = dev_in.get(p_idx) {
                            shards.push(buf.to_host_bytes()?);
                        } else {
                            shards.push(Vec::new());
                        }
                    }
                    let default_sharding = crate::proto::OpShardingProto::default();
                    let sh_proto = prog
                        .parameter_shardings
                        .get(p_idx)
                        .unwrap_or(&default_sharding);
                    let stitched = Arc::new(CachedStitchedGlobalParam::new(
                        Self::stitch_global_input_from_shards(glob_sh, sh_proto, &shards),
                    ));
                    let mut cache_guard = self.stitched_param_cache.lock();
                    if cache_guard.len() <= p_idx {
                        cache_guard.resize_with(p_idx + 1, || None);
                    }
                    cache_guard.get_mut(p_idx).into_iter().for_each(|slot| {
                        *slot = Some((param_buf_ids.clone(), Arc::clone(&stitched)));
                    });
                    stitched
                };
                global_param_arcs.push(param_arc);
            }
            let mut vm = crate::hal::TpuCoreVmState::new();
            let global_outs =
                if crate::hal::TpuCoreVmState::can_execute_program_with_borrowed_slices(prog) {
                    let slice_refs: Vec<&[u8]> =
                        global_param_arcs.iter().map(|a| a.0.as_slice()).collect();
                    vm.execute_compiled_program_borrowed_slices(
                        prog,
                        &slice_refs,
                        prog.output_shapes.len(),
                    )
                    .unwrap_or_default()
                } else {
                    let global_inputs: Vec<Vec<u8>> =
                        global_param_arcs.iter().map(|a| a.0.clone()).collect();
                    vm.execute_compiled_program(prog, global_inputs, prog.output_shapes.len())
                };
            let mut staged_dev_outputs = Vec::with_capacity(num_devs);
            let cur_epoch = crate::runtime_state::current_hal_hbm_write_epoch();
            for (dev_idx, &dev_id) in self.addressable_devices.iter().enumerate() {
                let out_to_donor = per_dev_donations.get(dev_idx);
                let mut dev_out_bufs = Vec::with_capacity(prog.output_shapes.len());
                for (out_idx, local_sh) in prog.output_shapes.iter().enumerate() {
                    let glob_sh = prog.global_output_shapes.get(out_idx).unwrap_or(local_sh);
                    let default_sharding = crate::proto::OpShardingProto::default();
                    let out_sh_proto = prog
                        .output_shardings
                        .get(out_idx)
                        .unwrap_or(&default_sharding);
                    let glob_bytes = global_outs.get(out_idx).map_or(&[][..], Vec::as_slice);
                    let mut shard_bytes = Self::extract_device_shard_from_global(
                        glob_sh,
                        local_sh,
                        out_sh_proto,
                        glob_bytes,
                        dev_idx,
                    );
                    let unpadded = local_sh.unpadded_byte_size().0;
                    shard_bytes.resize(unpadded, 0);
                    let staged = self.stage_spmd_output_slot(
                        dev_id,
                        memory_id,
                        local_sh,
                        out_to_donor.and_then(|plan| plan.get(out_idx).copied().flatten()),
                        &prog.name,
                        out_idx,
                        shard_bytes,
                        None,
                        cur_epoch,
                    )?;
                    dev_out_bufs.push(staged);
                }
                staged_dev_outputs.push(dev_out_bufs);
            }
            let finalized = Self::finalize_staged_spmd_outputs(staged_dev_outputs);
            if let Some(key) = auto_spmd_memo_key {
                self.store_pure_small_spmd_cache(memory_id, key, &finalized);
            }
            return Ok(finalized);
        }

        let is_hardware_collective_barrier = |b: &crate::compiler::TpuInstructionBundle| -> bool {
            matches!(
                b.opcode,
                crate::compiler::TpuOpCode::AllReduceSumF32
                    | crate::compiler::TpuOpCode::AllGather
                    | crate::compiler::TpuOpCode::ReduceScatter
                    | crate::compiler::TpuOpCode::AllToAll
                    | crate::compiler::TpuOpCode::CollectivePermute
                    | crate::compiler::TpuOpCode::ReplicaId
                    | crate::compiler::TpuOpCode::PartitionId
            )
        };
        let has_collective = has_manual_spmd_body
            || prog
                .instruction_bundles
                .iter()
                .any(is_hardware_collective_barrier);
        if bypass_host_spmd_for_physical_ici && has_collective && num_devs > 1 {
            crate::runtime_state::global_shared_runtime_state()
                .record_hardware_ici_ring_collective(u16::try_from(num_devs).unwrap_or(4));
        }
        if !has_collective || num_devs <= 1 || bypass_host_spmd_for_physical_ici {
            if !bypass_host_spmd_for_physical_ici
                && (num_devs <= 1
                    || Self::estimate_spmd_span_work(&prog.instruction_bundles) < 65_536)
            {
                let mut all_outputs = Vec::with_capacity(num_devs);
                for (idx, &dev_id) in self.addressable_devices.iter().enumerate() {
                    let dev_inputs = per_device_inputs.get(idx).copied().unwrap_or(&[]);
                    let dev_outs = self.execute_on_device_with_options(
                        dev_id,
                        memory_id,
                        dev_inputs,
                        non_donatable_input_indices,
                    );
                    all_outputs.push(dev_outs?);
                }
                return Ok(all_outputs);
            }
            let result_slots: Vec<Mutex<Option<LibTpuResult<Vec<PjrtCoreBuffer>>>>> =
                (0..num_devs).map(|_| Mutex::new(None)).collect();
            global_spmd_device_worker_pool().execute_device_shards(num_devs, |idx| {
                let _subteam_scope = crate::hal::SpmdWorkerSubteamScope::enter(idx, num_devs);
                for (&dev_id, slot) in self
                    .addressable_devices
                    .iter()
                    .zip(&result_slots)
                    .skip(idx)
                    .take(1)
                {
                    let dev_inputs = per_device_inputs.get(idx).copied().unwrap_or(&[]);
                    let res = self.execute_on_device_with_options(
                        dev_id,
                        memory_id,
                        dev_inputs,
                        non_donatable_input_indices,
                    );
                    *slot.lock() = Some(res);
                }
            });
            let mut all_outputs = Vec::with_capacity(num_devs);
            for res in result_slots.into_iter().filter_map(Mutex::into_inner) {
                all_outputs.push(res?);
            }
            return Ok(all_outputs);
        }
        self.execute_host_spmd_collective_ring(
            memory_id,
            per_device_inputs,
            non_donatable_input_indices,
            has_manual_spmd_body,
            vpu_profile,
        )
    }
}
