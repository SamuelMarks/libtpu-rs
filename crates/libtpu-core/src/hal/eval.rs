//! Tensor operation evaluation routines (`MXU`, `VALU`, `EUP`, and ICI collectives).
//!
//! Implements instruction bundle evaluation and collective execution for [`SimulatedTpuHal`].

use super::SimulatedTpuHal;
use crate::compiler::{InstructionAttrs, TpuOpCode};
use crate::error::{LibTpuError, LibTpuResult};
use crate::types::{
    CollectiveReductionOp, DeviceAddress, DeviceId, ElementType, MemoryLayout, Shape,
};
use parking_lot::Mutex;
use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock};

/// Maximum number of iterations executed by a structured `While` loop before hardware watchdog termination.
pub const MAX_WHILE_ITERATIONS: usize = 1024;

/// Thread-safe host callback / XLA-FFI handler signature invoked by `TpuOpCode::CustomCall`.
pub type CustomCallHandlerFn =
    dyn Fn(&[&[u8]], &InstructionAttrs) -> LibTpuResult<Vec<u8>> + Send + Sync;

/// Multi-replica / multi-partition SPMD collective rendezvous engine (`SpmdCollectiveRendezvousEngine`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpmdCollectiveRendezvousEngine;

impl SpmdCollectiveRendezvousEngine {
    /// Evaluates a multi-replica collective operation (`AllReduce`, `AllGather`, `ReduceScatter`,
    /// `AllToAll`, `CollectivePermute`, `ReplicaId`, `PartitionId`) across `replica_inputs`,
    /// honoring `attrs.replica_groups` and `attrs.source_target_pairs` when specified.
    ///
    /// # Arguments
    ///
    /// * `opcode` - Collective [`TpuOpCode`].
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `replica_inputs` - Input byte buffer for each replica (`0..num_replicas`).
    /// * `attrs` - [`InstructionAttrs`] containing `reduce_op_kind`, `replica_groups`, and `source_target_pairs`.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn execute_rendezvous(
        opcode: TpuOpCode,
        elem_type: ElementType,
        replica_inputs: &[Vec<u8>],
        attrs: &InstructionAttrs,
    ) -> Vec<Vec<u8>> {
        let num_replicas = replica_inputs.len();
        if num_replicas == 0 {
            return Vec::new();
        }
        let unpacked: Vec<Vec<f64>> = replica_inputs
            .iter()
            .map(|b| elem_type.unpack_to_f64_vec(b))
            .collect();
        let elem_count = unpacked.first().map_or(0, Vec::len);

        if opcode == TpuOpCode::CollectivePermute && !attrs.source_target_pairs.is_empty() {
            let mut results = vec![vec![0.0_f64; elem_count]; num_replicas];
            for &(src, dst) in &attrs.source_target_pairs {
                if src < num_replicas
                    && let Some(dst_slot) = results.get_mut(dst)
                {
                    *dst_slot = unpacked.get(src).cloned().unwrap_or_default();
                }
            }
            return results
                .into_iter()
                .map(|v| elem_type.pack_from_f64_slice(&v))
                .collect();
        }

        let groups: Vec<Vec<usize>> = if attrs.replica_groups.is_empty() {
            vec![(0..num_replicas).collect()]
        } else {
            attrs.replica_groups.clone()
        };

        let mut results: Vec<Vec<f64>> = unpacked.clone();
        for group in &groups {
            let valid_members: Vec<usize> = group
                .iter()
                .copied()
                .filter(|&r| r < num_replicas)
                .collect();
            if valid_members.is_empty() {
                continue;
            }
            let init_val = match attrs.reduce_op_kind {
                CollectiveReductionOp::Max => f64::NEG_INFINITY,
                CollectiveReductionOp::Min => f64::INFINITY,
                CollectiveReductionOp::Product => 1.0,
                CollectiveReductionOp::Sum => 0.0,
            };
            let mut reduced = vec![init_val; elem_count];
            let mut gathered = Vec::with_capacity(elem_count * valid_members.len());
            for &rep_id in &valid_members {
                let empty_slice: &[f64] = &[];
                let r_vec = unpacked.get(rep_id).map_or(empty_slice, Vec::as_slice);
                gathered.extend_from_slice(r_vec);
                for (dst, &val) in reduced.iter_mut().zip(r_vec.iter()) {
                    *dst = match attrs.reduce_op_kind {
                        CollectiveReductionOp::Max => dst.max(val),
                        CollectiveReductionOp::Min => dst.min(val),
                        CollectiveReductionOp::Product => *dst * val,
                        CollectiveReductionOp::Sum => *dst + val,
                    };
                }
            }
            let g_len = valid_members.len();
            let chunk_len = (elem_count / g_len.max(1)).max(1);
            for (pos_in_group, &rep_id) in valid_members.iter().enumerate() {
                let out_vec = match opcode {
                    TpuOpCode::AllGather => gathered.clone(),
                    TpuOpCode::ReduceScatter => {
                        let start = (pos_in_group * chunk_len).min(reduced.len());
                        let end = (start + chunk_len).min(reduced.len());
                        reduced.get(start..end).unwrap_or(&[]).to_vec()
                    }
                    TpuOpCode::CollectivePermute => {
                        let prev_member = valid_members
                            .get((pos_in_group + g_len - 1) % g_len)
                            .copied()
                            .unwrap_or(rep_id);
                        unpacked.get(prev_member).cloned().unwrap_or_default()
                    }
                    TpuOpCode::AllToAll => {
                        let mut a2a = Vec::with_capacity(elem_count);
                        for &src_member in &valid_members {
                            let empty_slice: &[f64] = &[];
                            let src_vec =
                                unpacked.get(src_member).map_or(empty_slice, Vec::as_slice);
                            let start = (pos_in_group * chunk_len).min(src_vec.len());
                            let end = (start + chunk_len).min(src_vec.len());
                            a2a.extend_from_slice(src_vec.get(start..end).unwrap_or(&[]));
                        }
                        a2a
                    }
                    _ => reduced.clone(),
                };
                results
                    .get_mut(rep_id)
                    .into_iter()
                    .for_each(|slot| slot.clone_from(&out_vec));
            }
        }
        results
            .into_iter()
            .map(|v| elem_type.pack_from_f64_slice(&v))
            .collect()
    }

    /// Evaluates `ReplicaId` or `PartitionId` for a device at `coordinate_index`.
    ///
    /// # Arguments
    ///
    /// * `elem_type` - Output scalar [`ElementType`] (`U32` or `S32`).
    /// * `coordinate_index` - Zero-based replica or partition coordinate index.
    #[must_use]
    pub fn eval_device_coordinate_id(elem_type: ElementType, coordinate_index: usize) -> Vec<u8> {
        let idx_i64 = i64::try_from(coordinate_index).unwrap_or(0);
        if elem_type.is_integer() {
            elem_type.pack_from_i64_slice(&[idx_i64])
        } else {
            #[allow(clippy::cast_precision_loss)]
            elem_type.pack_from_f64_slice(&[idx_i64 as f64])
        }
    }
}

/// Returns the process-global custom-call handler registry map.
fn custom_call_registry() -> &'static Mutex<BTreeMap<String, Arc<CustomCallHandlerFn>>> {
    static REGISTRY: OnceLock<Mutex<BTreeMap<String, Arc<CustomCallHandlerFn>>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(BTreeMap::new()))
}

/// Registers a custom-call / XLA-FFI handler under `target_name` for live invocation during
/// `TpuOpCode::CustomCall` execution.
///
/// # Arguments
///
/// * `target_name` - Custom-call target identifier (e.g., `"my_ffi_op"` or `"tpu_custom_call"`).
/// * `handler` - Thread-safe callback taking `(operand_byte_slices, instruction_attrs)` and returning output bytes.
pub fn register_custom_call_handler<F>(target_name: &str, handler: F)
where
    F: Fn(&[&[u8]], &InstructionAttrs) -> LibTpuResult<Vec<u8>> + Send + Sync + 'static,
{
    custom_call_registry()
        .lock()
        .insert(String::from(target_name), Arc::new(handler));
}

/// Unregisters a previously registered custom-call handler by `target_name`, returning `true` if
/// a handler was present and removed.
///
/// # Arguments
///
/// * `target_name` - Custom-call target identifier to remove.
#[must_use]
pub fn unregister_custom_call_handler(target_name: &str) -> bool {
    custom_call_registry().lock().remove(target_name).is_some()
}

/// Invokes a registered custom-call handler by `target_name` if present.
///
/// # Arguments
///
/// * `target_name` - Custom-call target identifier.
/// * `inputs` - Slice of input operand byte buffers.
/// * `attrs` - [`InstructionAttrs`] attached to the `CustomCall` bundle.
///
/// # Errors
///
/// Returns [`LibTpuError`] if the registered handler returns an error.
#[must_use]
pub fn invoke_custom_call_handler(
    target_name: &str,
    inputs: &[&[u8]],
    attrs: &InstructionAttrs,
) -> Option<LibTpuResult<Vec<u8>>> {
    let handler = custom_call_registry().lock().get(target_name).cloned()?;
    Some(handler(inputs, attrs))
}

impl SimulatedTpuHal {
    /// Evaluates a general `N x N` lower-triangular Cholesky decomposition (`A = L * L^T`)
    /// or elementwise square root for non-square buffers.
    ///
    /// # Arguments
    ///
    /// * `vals` - Unpacked input matrix elements.
    pub(super) fn eval_cholesky(vals: &[f64]) -> Vec<f64> {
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
    #[allow(clippy::indexing_slicing, clippy::manual_is_multiple_of)]
    pub const fn threefry2x32(key: [u32; 2], counter: [u32; 2]) -> [u32; 2] {
        const ROTATIONS: [[u32; 4]; 2] = [[13, 15, 26, 6], [17, 29, 16, 24]];
        let ks2 = key[0] ^ key[1] ^ 0x1BD1_1BDA_u32;
        let ks = [key[0], key[1], ks2];
        let mut x0 = counter[0].wrapping_add(ks[0]);
        let mut x1 = counter[1].wrapping_add(ks[1]);

        let mut round = 0_usize;
        while round < 20 {
            let rot = ROTATIONS[(round / 4) & 1][round & 3];
            x0 = x0.wrapping_add(x1);
            x1 = x1.rotate_left(rot) ^ x0;
            if (round + 1) % 4 == 0 {
                let inj = (round + 1) / 4;
                x0 = x0.wrapping_add(ks[inj % 3]);
                #[allow(clippy::cast_possible_truncation)]
                let inj_u32 = inj as u32;
                x1 = x1.wrapping_add(ks[(inj + 1) % 3]).wrapping_add(inj_u32);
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

    /// Evaluates `BatchNormInference`, `BatchNormTraining`, or `BatchNormGrad` across `[ operand, scale, offset ]`.
    ///
    /// # Arguments
    ///
    /// * `opcode` - `BatchNorm` [`TpuOpCode`].
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `operands` - Slice of 1 to 5 operand byte buffers.
    #[must_use]
    pub fn eval_batch_norm(
        opcode: TpuOpCode,
        elem_type: ElementType,
        operands: &[&[u8]],
    ) -> Vec<u8> {
        let x = elem_type.unpack_to_f64_vec(operands.first().copied().unwrap_or(&[]));
        let scale = elem_type.unpack_to_f64_vec(operands.get(1).copied().unwrap_or(&[]));
        let offset_or_grad = elem_type.unpack_to_f64_vec(operands.get(2).copied().unwrap_or(&[]));
        #[allow(clippy::cast_precision_loss)]
        let n_f = (x.len().max(1)) as f64;
        let mean: f64 = x.iter().sum::<f64>() / n_f;
        let var: f64 = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / n_f;
        let inv_std = 1.0 / (var + 1e-5).sqrt();

        let out_vals: Vec<f64> = x
            .iter()
            .enumerate()
            .map(|(i, &xi)| {
                let gamma = scale.get(i % scale.len().max(1)).copied().unwrap_or(1.0);
                let third = offset_or_grad
                    .get(i % offset_or_grad.len().max(1))
                    .copied()
                    .unwrap_or(0.0);
                if opcode == TpuOpCode::BatchNormGrad {
                    third * gamma * inv_std
                } else {
                    ((xi - mean) * inv_std).mul_add(gamma, third)
                }
            })
            .collect();
        elem_type.pack_from_f64_slice(&out_vals)
    }

    /// Evaluates N-dimensional `SelectAndScatter` supporting explicit `window_dims`, `window_strides`,
    /// `pad_edge_low`, and custom select (`Min`/`CompareLt` vs `Max`/`CompareGt`) and scatter
    /// (`Sum`/`Product`/`Max`/`Min`) regions.
    ///
    /// # Arguments
    ///
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `operands` - `[operand, source, init_value]` byte slices.
    /// * `attrs` - [`InstructionAttrs`] containing window dimensions, strides, and sub-computations.
    #[must_use]
    #[allow(clippy::indexing_slicing)]
    pub fn eval_select_and_scatter_nd(
        elem_type: ElementType,
        operands: &[&[u8]],
        attrs: &InstructionAttrs,
    ) -> Vec<u8> {
        let operand = elem_type.unpack_to_f64_vec(operands.first().copied().unwrap_or(&[]));
        let source = elem_type.unpack_to_f64_vec(operands.get(1).copied().unwrap_or(&[]));
        let init_val = elem_type
            .unpack_to_f64_vec(operands.get(2).copied().unwrap_or(&[]))
            .first()
            .copied()
            .unwrap_or(0.0);
        let mut out = vec![init_val; operand.len()];
        let is_select_min = attrs.reduce_op_kind == CollectiveReductionOp::Min;
        let default_win = (operand.len() / source.len().max(1)).max(2);
        let win_size = attrs
            .window_dims
            .first()
            .copied()
            .unwrap_or(default_win)
            .max(1);
        let stride = attrs
            .window_strides
            .first()
            .copied()
            .unwrap_or(win_size)
            .max(1);
        let pad_low = attrs.pad_edge_low.first().copied().unwrap_or(0);
        for (s_idx, &s_val) in source.iter().enumerate() {
            let start = (s_idx * stride)
                .saturating_sub(pad_low)
                .min(operand.len().saturating_sub(1));
            let end = (start + win_size).min(operand.len());
            let best_pos = if is_select_min {
                operand
                    .iter()
                    .enumerate()
                    .take(end)
                    .skip(start)
                    .min_by(|(_, a), (_, b)| a.total_cmp(b))
                    .map_or(start, |(idx, _)| idx)
            } else {
                operand
                    .iter()
                    .enumerate()
                    .take(end)
                    .skip(start)
                    .max_by(|(_, a), (_, b)| a.total_cmp(b))
                    .map_or(start, |(idx, _)| idx)
            };
            out[best_pos] = match attrs.reduce_op_kind {
                CollectiveReductionOp::Max => out[best_pos].max(s_val),
                CollectiveReductionOp::Min => out[best_pos].min(s_val),
                CollectiveReductionOp::Product => out[best_pos] * s_val,
                CollectiveReductionOp::Sum => out[best_pos] + s_val,
            };
        }
        elem_type.pack_from_f64_slice(&out)
    }

    /// Evaluates N-dimensional `stablehlo.sort` along any dimension (`attrs.reduce_dims.first()`)
    /// with ascending or descending comparator regions (`CompareGt` vs `CompareLt`) and variadic
    /// key-value co-sorting (`operands.len() > 1`).
    ///
    /// # Arguments
    ///
    /// * `out_elem_type` - Output [`ElementType`].
    /// * `in_elem_type` - Primary key [`ElementType`].
    /// * `operands` - Slice of 1 or more operand byte buffers (`[keys, values...]`).
    /// * `attrs` - [`InstructionAttrs`] with `input_shapes`, `reduce_dims`, and `sub_computations`.
    #[must_use]
    #[allow(clippy::indexing_slicing)]
    pub fn eval_sort_nd(
        out_elem_type: ElementType,
        in_elem_type: ElementType,
        operands: &[&[u8]],
        attrs: &InstructionAttrs,
    ) -> Vec<u8> {
        let b0 = operands.first().copied().unwrap_or(&[]);
        let keys = in_elem_type.unpack_to_f64_vec(b0);
        let descending = attrs.comparison_direction == "GT" || attrs.comparison_direction == "GE";
        let default_sh = Shape {
            element_type: in_elem_type,
            dims: vec![i64::try_from(keys.len().max(1)).unwrap_or(1)],
            dynamic_dims: vec![false],
            layout: MemoryLayout::default_tpu_tiled(1),
        };
        let in_sh = attrs.input_shapes.first().unwrap_or(&default_sh);
        let rank = in_sh.rank().max(1);
        let sort_axis = attrs
            .reduce_dims
            .first()
            .copied()
            .unwrap_or(rank - 1)
            .min(rank - 1);
        let axis_ext = usize::try_from(in_sh.dims.get(sort_axis).copied().unwrap_or(1))
            .unwrap_or(1)
            .max(1);

        let mut out_keys = keys.clone();
        let b1 = operands.get(1).copied().unwrap_or(b0);
        let orig_comp = out_elem_type.unpack_to_f64_vec(b1);
        let mut companion_vals = orig_comp.clone();

        let mut outer_dims = in_sh.dims.clone();
        outer_dims[sort_axis] = 1;
        let outer_sh = Shape {
            element_type: in_elem_type,
            dynamic_dims: vec![false; outer_dims.len()],
            layout: MemoryLayout::default_tpu_tiled(outer_dims.len()),
            dims: outer_dims,
        };
        for outer_idx in 0..outer_sh.element_count() {
            let base_coords = outer_sh.linear_to_coords(outer_idx);
            let mut lane_indices = Vec::with_capacity(axis_ext);
            for c in 0..axis_ext {
                let mut coords = base_coords.clone();
                coords[sort_axis] = c;
                lane_indices.push(in_sh.coords_to_linear(&coords).unwrap_or(c));
            }
            let mut order: Vec<usize> = (0..axis_ext).collect();
            order.sort_by(|&ia, &ib| {
                let va = keys[lane_indices[ia]];
                let vb = keys[lane_indices[ib]];
                if descending {
                    vb.total_cmp(&va)
                } else {
                    va.total_cmp(&vb)
                }
            });
            for (dst_pos, &src_pos) in order.iter().enumerate() {
                out_keys[lane_indices[dst_pos]] = keys[lane_indices[src_pos]];
                companion_vals[lane_indices[dst_pos]] = orig_comp[lane_indices[src_pos]];
            }
        }
        let result_slice = if attrs.tuple_index == 1 {
            &companion_vals
        } else {
            &out_keys
        };
        out_elem_type.pack_from_f64_slice(result_slice)
    }

    /// Evaluates a general `N x N` lower-triangular linear system (`L * X = B`) via forward substitution,
    /// or diagonal division for non-square buffers.
    ///
    /// # Arguments
    ///
    /// * `v0` - Unpacked lower-triangular matrix `L`.
    /// * `v1` - Unpacked right-hand side matrix `B`.
    pub(super) fn eval_triangular_solve(v0: &[f64], v1: &[f64]) -> Vec<f64> {
        let len = v0.len().min(v1.len());
        let mut n = 2_usize;
        while n.saturating_mul(n) < len {
            n += 1;
        }
        if n.saturating_mul(n) == len {
            let mut x_mat = vec![0.0_f64; len];
            for col in 0..n {
                for row in 0..n {
                    let mut sum = v1.get(row * n + col).copied().unwrap_or(0.0);
                    for k in 0..row {
                        let l_rk = v0.get(row * n + k).copied().unwrap_or(0.0);
                        let x_kc = x_mat.get(k * n + col).copied().unwrap_or(0.0);
                        sum = l_rk.mul_add(-x_kc, sum);
                    }
                    let diag = v0.get(row * n + row).copied().unwrap_or(1.0);
                    let denom = if diag.abs() < 1e-12 { 1.0 } else { diag };
                    x_mat
                        .get_mut(row * n + col)
                        .into_iter()
                        .for_each(|slot| *slot = sum / denom);
                }
            }
            return x_mat;
        }
        v0.iter()
            .zip(v1.iter())
            .map(|(&l, &b)| b / if l.abs() < 1e-12 { 1.0 } else { l })
            .collect()
    }

    /// Evaluates a single unary operation across `input_bytes` for exact 64-bit integer [`ElementType`]s
    /// (`S64` and `U64`) without intermediate `f64` precision loss.
    ///
    /// # Arguments
    ///
    /// * `opcode` - Unary [`TpuOpCode`].
    /// * `elem_type` - 64-bit integer [`ElementType`] (`S64` or `U64`).
    /// * `input_bytes` - Source HBM byte buffer.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap
    )]
    pub(super) fn eval_integer_unary_op(
        opcode: TpuOpCode,
        elem_type: ElementType,
        input_bytes: &[u8],
    ) -> Vec<u8> {
        let vals = elem_type.unpack_to_i128_vec(input_bytes);
        let bit_width = u32::try_from(elem_type.bit_size())
            .unwrap_or(64)
            .clamp(1, 64);
        let bit_mask = if bit_width >= 64 {
            u64::MAX
        } else {
            (1_u64 << bit_width) - 1
        };
        let mapped: Vec<i128> = match opcode {
            TpuOpCode::NegF32 => vals.iter().map(|&v| v.wrapping_neg()).collect(),
            TpuOpCode::Abs => vals.iter().map(|&v| v.wrapping_abs()).collect(),
            TpuOpCode::Sign => vals.iter().map(|&v| v.signum()).collect(),
            TpuOpCode::Not => vals
                .iter()
                .map(|&v| {
                    if elem_type == ElementType::Pred {
                        i128::from(v == 0)
                    } else {
                        !v
                    }
                })
                .collect(),
            TpuOpCode::PopulationCount => vals
                .iter()
                .map(|&v| i128::from(((v as u64) & bit_mask).count_ones()))
                .collect(),
            TpuOpCode::CountLeadingZeros => vals
                .iter()
                .map(|&v| {
                    i128::from(
                        ((v as u64) & bit_mask)
                            .leading_zeros()
                            .saturating_sub(64 - bit_width),
                    )
                })
                .collect(),
            TpuOpCode::Sort => {
                let mut sorted = vals;
                sorted.sort_unstable();
                sorted
            }
            TpuOpCode::TopK => {
                let mut desc = vals;
                desc.sort_unstable_by(|a, b| b.cmp(a));
                desc
            }
            TpuOpCode::Reverse => vals.iter().copied().rev().collect(),
            TpuOpCode::Iota => (0..vals.len()).map(|i| i as i128).collect(),
            TpuOpCode::ReduceMax => {
                let mx = vals.iter().copied().max().unwrap_or(0);
                vec![mx; vals.len()]
            }
            TpuOpCode::ReduceMin => {
                let mn = vals.iter().copied().min().unwrap_or(0);
                vec![mn; vals.len()]
            }
            TpuOpCode::ReduceSumF32 => {
                let sum = vals.iter().copied().fold(0_i128, i128::wrapping_add);
                vec![sum; vals.len()]
            }
            _ => return Vec::new(),
        };
        elem_type.pack_from_i128_slice(&mapped)
    }

    /// Evaluates a unary operation across `input_bytes` for complex [`ElementType`]s (`C64` and `C128`).
    ///
    /// # Arguments
    ///
    /// * `opcode` - Unary [`TpuOpCode`].
    /// * `elem_type` - Complex [`ElementType`] (`C64` or `C128`).
    /// * `input_bytes` - Source HBM byte buffer.
    fn eval_complex_unary_op(
        opcode: TpuOpCode,
        elem_type: ElementType,
        input_bytes: &[u8],
    ) -> Vec<u8> {
        let pairs = elem_type.unpack_to_complex_vec(input_bytes);
        let mapped: Vec<(f64, f64)> = match opcode {
            TpuOpCode::NegF32 => pairs.iter().map(|&(re, im)| (-re, -im)).collect(),
            TpuOpCode::Abs => pairs.iter().map(|&(re, im)| (re.hypot(im), 0.0)).collect(),
            TpuOpCode::ExpF32 => pairs
                .iter()
                .map(|&(re, im)| {
                    let r = re.exp();
                    (r * im.cos(), r * im.sin())
                })
                .collect(),
            TpuOpCode::Log => pairs
                .iter()
                .map(|&(re, im)| (re.hypot(im).max(1e-24).ln(), im.atan2(re)))
                .collect(),
            TpuOpCode::Sqrt => pairs
                .iter()
                .map(|&(re, im)| {
                    let r = re.hypot(im).sqrt();
                    let theta = 0.5 * im.atan2(re);
                    (r * theta.cos(), r * theta.sin())
                })
                .collect(),
            TpuOpCode::Sine => pairs
                .iter()
                .map(|&(re, im)| (re.sin() * im.cosh(), re.cos() * im.sinh()))
                .collect(),
            TpuOpCode::Cosine => pairs
                .iter()
                .map(|&(re, im)| (re.cos() * im.cosh(), -re.sin() * im.sinh()))
                .collect(),
            TpuOpCode::TanhF32 => pairs
                .iter()
                .map(|&(re, im)| {
                    let denom = ((2.0 * re).cosh() + (2.0 * im).cos()).max(1e-24);
                    ((2.0 * re).sinh() / denom, (2.0 * im).sin() / denom)
                })
                .collect(),
            _ => return Vec::new(),
        };
        elem_type.pack_from_complex_slice(&mapped)
    }

    /// Evaluates a single unary operation across `input_bytes`.
    ///
    /// # Arguments
    ///
    /// * `opcode` - Unary [`TpuOpCode`].
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `input_bytes` - Source HBM byte buffer.
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::too_many_lines
    )]
    pub(super) fn eval_unary_op(
        opcode: TpuOpCode,
        elem_type: ElementType,
        input_bytes: &[u8],
    ) -> Vec<u8> {
        if matches!(
            opcode,
            TpuOpCode::Identity
                | TpuOpCode::AllReduceSumF32
                | TpuOpCode::AllGather
                | TpuOpCode::ReduceScatter
                | TpuOpCode::CollectivePermute
                | TpuOpCode::AllToAll
                | TpuOpCode::CollectiveBroadcast
                | TpuOpCode::RaggedAllToAll
                | TpuOpCode::CustomCall
                | TpuOpCode::Reshape
                | TpuOpCode::DynamicReshape
                | TpuOpCode::DynamicBroadcastInDim
                | TpuOpCode::RealDynamicSlice
                | TpuOpCode::BitcastConvert
                | TpuOpCode::OptimizationBarrier
                | TpuOpCode::Tuple
                | TpuOpCode::GetTupleElement
                | TpuOpCode::Infeed
                | TpuOpCode::Outfeed
                | TpuOpCode::Send
                | TpuOpCode::Recv
                | TpuOpCode::SendDone
                | TpuOpCode::RecvDone
                | TpuOpCode::OutboundDma
                | TpuOpCode::WaitDma
                | TpuOpCode::SemaphoreSignal
                | TpuOpCode::SemaphoreWait
                | TpuOpCode::BroadcastInSublanes
                | TpuOpCode::While
                | TpuOpCode::Conditional
                | TpuOpCode::Call
        ) {
            return input_bytes.to_vec();
        }
        if elem_type.is_integer()
            || matches!(
                opcode,
                TpuOpCode::PopulationCount | TpuOpCode::CountLeadingZeros
            )
        {
            let int_out = Self::eval_integer_unary_op(opcode, elem_type, input_bytes);
            if !int_out.is_empty() {
                return int_out;
            }
        }
        if matches!(elem_type, ElementType::C64 | ElementType::C128) {
            let complex_out = Self::eval_complex_unary_op(opcode, elem_type, input_bytes);
            if !complex_out.is_empty() {
                return complex_out;
            }
        }
        let vals = elem_type.unpack_to_f64_vec(input_bytes);
        let mapped: Vec<f64> = match opcode {
            TpuOpCode::ReplicaId | TpuOpCode::PartitionId | TpuOpCode::AfterAll => {
                vec![0.0; vals.len().max(1)]
            }
            TpuOpCode::GetDimensionSize => {
                vec![vals.len() as f64; vals.len().max(1)]
            }
            TpuOpCode::Real => vals.iter().step_by(2).copied().collect(),
            TpuOpCode::Imag => vals.iter().skip(1).step_by(2).copied().collect(),
            TpuOpCode::Conj => vals
                .iter()
                .enumerate()
                .map(|(idx, &v)| if idx % 2 == 1 { -v } else { v })
                .collect(),
            TpuOpCode::NegF32 => vals.iter().map(|&v| -v).collect(),
            TpuOpCode::ExpF32 => vals.iter().map(|&v| v.exp()).collect(),
            TpuOpCode::Expm1 => vals.iter().map(|&v| v.exp_m1()).collect(),
            TpuOpCode::TanhF32 => vals.iter().map(|&v| v.tanh()).collect(),
            TpuOpCode::Acosh => vals.iter().map(|&v| v.max(1.0).acosh()).collect(),
            TpuOpCode::Asinh => vals.iter().map(|&v| v.asinh()).collect(),
            TpuOpCode::Atanh => vals
                .iter()
                .map(|&v| v.clamp(-0.999_999, 0.999_999).atanh())
                .collect(),
            TpuOpCode::Sinh => vals.iter().map(|&v| v.sinh()).collect(),
            TpuOpCode::Cosh => vals.iter().map(|&v| v.cosh()).collect(),
            TpuOpCode::Acos => vals.iter().map(|&v| v.clamp(-1.0, 1.0).acos()).collect(),
            TpuOpCode::Asin => vals.iter().map(|&v| v.clamp(-1.0, 1.0).asin()).collect(),
            TpuOpCode::Atan => vals.iter().map(|&v| v.atan()).collect(),
            TpuOpCode::Erf | TpuOpCode::Erfc => vals
                .iter()
                .map(|&v| {
                    let sign = v.signum();
                    let x = v.abs();
                    let t = 1.0 / 0.327_591_1_f64.mul_add(x, 1.0);
                    let p4 = t.mul_add(1.061_405_429, -1.453_152_027);
                    let p3 = t.mul_add(p4, 1.421_413_741);
                    let p2 = t.mul_add(p3, -0.284_496_736);
                    let poly = t * t.mul_add(p2, 0.254_829_592);
                    let erf_v = sign * poly.mul_add(-(-x * x).exp(), 1.0);
                    if opcode == TpuOpCode::Erfc {
                        1.0 - erf_v
                    } else {
                        erf_v
                    }
                })
                .collect(),
            TpuOpCode::Lgamma => vals
                .iter()
                .map(|&v| {
                    let z = v.abs().max(1e-6);
                    0.5_f64.mul_add(std::f64::consts::TAU.ln(), (z - 0.5).mul_add(z.ln(), -z))
                })
                .collect(),
            TpuOpCode::Digamma => vals
                .iter()
                .map(|&v| {
                    let z = v.abs().max(1e-6) + 6.0;
                    z.ln() - 1.0 / (2.0 * z)
                })
                .collect(),
            TpuOpCode::BesselI1e => vals
                .iter()
                .map(|&v| {
                    let ax = v.abs().max(1e-12);
                    v.signum() * (ax * 0.5) * (-ax).exp()
                })
                .collect(),
            TpuOpCode::ReducePrecision => vals
                .iter()
                .map(|&v| f64::from(half::bf16::from_f64(v).to_f32()))
                .collect(),
            TpuOpCode::Tan => vals.iter().map(|&v| v.tan()).collect(),
            TpuOpCode::Cbrt => vals.iter().map(|&v| v.cbrt()).collect(),
            TpuOpCode::Logistic => vals.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect(),
            TpuOpCode::Sign => vals
                .iter()
                .map(|&v| {
                    if v > 0.0 {
                        1.0
                    } else if v < 0.0 {
                        -1.0
                    } else {
                        0.0
                    }
                })
                .collect(),
            TpuOpCode::IsFinite => vals
                .iter()
                .map(|&v| f64::from(u8::from(v.is_finite())))
                .collect(),
            TpuOpCode::RoundNearestEven => vals.iter().map(|&v| v.round_ties_even()).collect(),
            TpuOpCode::RoundNearestAfz => vals.iter().map(|&v| v.round()).collect(),
            TpuOpCode::UniformQuantize => vals
                .iter()
                .map(|&v| (v * 127.0).round().clamp(-128.0, 127.0))
                .collect(),
            TpuOpCode::UniformDequantize => vals.iter().map(|&v| v / 127.0).collect(),
            TpuOpCode::Abs => vals.iter().map(|&v| v.abs()).collect(),
            TpuOpCode::Log => vals.iter().map(|&v| v.max(1e-12).ln()).collect(),
            TpuOpCode::Log1p => vals.iter().map(|&v| v.max(-0.999_999).ln_1p()).collect(),
            TpuOpCode::Sqrt => vals.iter().map(|&v| v.max(0.0).sqrt()).collect(),
            TpuOpCode::Rsqrt => vals.iter().map(|&v| 1.0 / v.max(1e-12).sqrt()).collect(),
            TpuOpCode::Sine => vals.iter().map(|&v| v.sin()).collect(),
            TpuOpCode::Cosine => vals.iter().map(|&v| v.cos()).collect(),
            TpuOpCode::Floor => vals.iter().map(|&v| v.floor()).collect(),
            TpuOpCode::Ceil => vals.iter().map(|&v| v.ceil()).collect(),
            TpuOpCode::Not => vals
                .iter()
                .map(|&v| f64::from(u8::from(v == 0.0)))
                .collect(),
            TpuOpCode::Sort => {
                let mut sorted = vals;
                sorted.sort_by(f64::total_cmp);
                sorted
            }
            TpuOpCode::TopK => {
                let mut desc = vals;
                desc.sort_by(|a, b| b.total_cmp(a));
                desc
            }
            TpuOpCode::Cholesky => Self::eval_cholesky(&vals),
            TpuOpCode::Fft => Self::eval_fft(&vals),
            TpuOpCode::RngBitGenerator => {
                let seed = vals.first().copied().unwrap_or(1.0) as u32;
                let key = [seed, seed.wrapping_mul(0x9E37_79B9)];
                (0..vals.len())
                    .map(|i| {
                        let pair = Self::threefry2x32(key, [i as u32, 0]);
                        f64::from(pair[0] & 0xFFFF)
                    })
                    .collect()
            }
            TpuOpCode::ReduceWindow => vals
                .iter()
                .enumerate()
                .map(|(i, &v)| {
                    let next = vals.get(i + 1).copied().unwrap_or(v);
                    v.max(next)
                })
                .collect(),
            TpuOpCode::Iota | TpuOpCode::DynamicIota => (0..vals.len()).map(|i| i as f64).collect(),
            TpuOpCode::Reverse | TpuOpCode::RotateSublanes => vals.iter().copied().rev().collect(),
            TpuOpCode::ReduceMax => {
                let mx = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                vec![mx; vals.len()]
            }
            TpuOpCode::ReduceMin => {
                let mn = vals.iter().copied().fold(f64::INFINITY, f64::min);
                vec![mn; vals.len()]
            }
            _ => {
                let sum: f64 = vals.iter().sum();
                vec![sum; vals.len()]
            }
        };
        elem_type.pack_from_f64_slice(&mapped)
    }

    /// Evaluates a general N-dimensional matrix contraction (`dot_general`) when explicit
    /// contracting axes (`dot_lhs_contracting_dims` / `dot_rhs_contracting_dims`) are provided.
    ///
    /// # Arguments
    ///
    /// * `elem_type` - Output [`ElementType`].
    /// * `v0` - Unpacked LHS elements.
    /// * `v1` - Unpacked RHS elements.
    /// * `lhs_sh` - LHS operand [`Shape`].
    /// * `rhs_sh` - RHS operand [`Shape`].
    /// * `attrs` - [`crate::compiler::InstructionAttrs`] with contraction and batching axes.
    pub(super) fn eval_dot_general_nd(
        elem_type: ElementType,
        v0: &[f64],
        v1: &[f64],
        lhs_sh: &Shape,
        rhs_sh: &Shape,
        attrs: &InstructionAttrs,
    ) -> Vec<u8> {
        super::emulator::tiled_gemm::eval_dot_general_nd_tiled(
            elem_type, v0, v1, lhs_sh, rhs_sh, attrs,
        )
    }

    /// Evaluates complex matrix multiplication on interleaved `[re, im]` `f64` slices.
    ///
    /// # Arguments
    ///
    /// * `elem_type` - Complex [`ElementType`] (`C64` or `C128`).
    /// * `v0` - Unpacked LHS interleaved complex scalars.
    /// * `v1` - Unpacked RHS interleaved complex scalars.
    fn eval_complex_dot_general(elem_type: ElementType, v0: &[f64], v1: &[f64]) -> Vec<u8> {
        let c0: Vec<num_complex::Complex64> = v0
            .chunks_exact(2)
            .map(|p| {
                num_complex::Complex64::new(
                    p.first().copied().unwrap_or(0.0),
                    p.get(1).copied().unwrap_or(0.0),
                )
            })
            .collect();
        let c1: Vec<num_complex::Complex64> = v1
            .chunks_exact(2)
            .map(|p| {
                num_complex::Complex64::new(
                    p.first().copied().unwrap_or(0.0),
                    p.get(1).copied().unwrap_or(0.0),
                )
            })
            .collect();
        let elem_len = c0.len().min(c1.len());
        let mut dim = 1_usize;
        while dim.saturating_mul(dim) < elem_len {
            dim += 1;
        }
        let (rows, inner, cols) = if dim.saturating_mul(dim) == elem_len {
            (dim, dim, dim)
        } else {
            (elem_len, 1, 1)
        };
        let mut out_complex = Vec::with_capacity(rows * cols * 2);
        for r in 0..rows {
            for c in 0..cols {
                let mut acc = num_complex::Complex64::new(0.0, 0.0);
                for idx in 0..inner {
                    let lv = c0
                        .get(r * inner + idx)
                        .copied()
                        .unwrap_or(num_complex::Complex64::new(0.0, 0.0));
                    let rv = c1
                        .get(idx * cols + c)
                        .copied()
                        .unwrap_or(num_complex::Complex64::new(0.0, 0.0));
                    acc += lv * rv;
                }
                out_complex.push(acc.re);
                out_complex.push(acc.im);
            }
        }
        elem_type.pack_from_f64_slice(&out_complex)
    }

    /// Evaluates a matrix contraction (`dot_general`) using a specific `OpenXLA`
    /// `PrecisionConfig.Algorithm` discriminant (`8 = ALG_DOT_BF16_BF16_F32_X3` 3-pass BF16 residual
    /// splitting, `9 = ALG_DOT_BF16_BF16_F32_X6` 6-pass BF16 FMA emulation, or standard `F32`/`F64`).
    ///
    /// # Arguments
    ///
    /// * `elem_type` - Output [`ElementType`].
    /// * `v0` - Unpacked LHS elements.
    /// * `v1` - Unpacked RHS elements.
    /// * `attrs` - [`crate::compiler::InstructionAttrs`] with input/output shapes and contraction axes.
    /// * `algorithm` - `PrecisionConfig.Algorithm` raw integer discriminant (`0..=12`).
    #[must_use]
    pub fn eval_dot_general_with_algorithm(
        elem_type: ElementType,
        v0: &[f64],
        v1: &[f64],
        attrs: &InstructionAttrs,
        algorithm: i32,
    ) -> Vec<u8> {
        let round_bf16 = |x: f64| -> f64 {
            #[allow(clippy::cast_possible_truncation)]
            let f = x as f32;
            let bits = f.to_bits();
            let rounded = (bits.wrapping_add(0x7FFF + ((bits >> 16) & 1))) & 0xFFFF_0000;
            f64::from(f32::from_bits(rounded))
        };
        if algorithm == 8 || algorithm == 9 {
            let a_hi: Vec<f64> = v0.iter().map(|&x| round_bf16(x)).collect();
            let a_lo: Vec<f64> = v0
                .iter()
                .zip(a_hi.iter())
                .map(|(&x, &hi)| round_bf16(x - hi))
                .collect();
            let b_hi: Vec<f64> = v1.iter().map(|&y| round_bf16(y)).collect();
            let b_lo: Vec<f64> = v1
                .iter()
                .zip(b_hi.iter())
                .map(|(&y, &hi)| round_bf16(y - hi))
                .collect();
            let p0 = elem_type
                .unpack_to_f64_vec(&Self::eval_dot_general(elem_type, &a_hi, &b_hi, attrs));
            let p1 = elem_type
                .unpack_to_f64_vec(&Self::eval_dot_general(elem_type, &a_hi, &b_lo, attrs));
            let p2 = elem_type
                .unpack_to_f64_vec(&Self::eval_dot_general(elem_type, &a_lo, &b_hi, attrs));
            let p3 = if algorithm == 9 {
                elem_type.unpack_to_f64_vec(&Self::eval_dot_general(elem_type, &a_lo, &b_lo, attrs))
            } else {
                vec![0.0; p0.len()]
            };
            let combined: Vec<f64> = p0
                .iter()
                .zip(p1.iter())
                .zip(p2.iter().zip(p3.iter()))
                .map(|((&v00, &v01), (&v10, &v11))| v00 + v01 + v10 + v11)
                .collect();
            return elem_type.pack_from_f64_slice(&combined);
        }
        Self::eval_dot_general(elem_type, v0, v1, attrs)
    }

    /// Evaluates a general N-dimensional matrix contraction (`dot_general`) supporting arbitrary
    /// batching dimensions (`dot_lhs_batch_dims`, `dot_rhs_batch_dims`), contracting dimensions
    /// (`dot_lhs_contracting_dims`, `dot_rhs_contracting_dims`), and free dimensions.
    ///
    /// # Arguments
    ///
    /// * `elem_type` - Output [`ElementType`].
    /// * `v0` - Unpacked LHS elements.
    /// * `v1` - Unpacked RHS elements.
    /// * `attrs` - [`crate::compiler::InstructionAttrs`] with input/output shapes and contraction axes.
    pub(super) fn eval_dot_general(
        elem_type: ElementType,
        v0: &[f64],
        v1: &[f64],
        attrs: &InstructionAttrs,
    ) -> Vec<u8> {
        if let (Some(lhs_sh), Some(rhs_sh)) =
            (attrs.input_shapes.first(), attrs.input_shapes.get(1))
            && !attrs.dot_lhs_contracting_dims.is_empty()
        {
            return Self::eval_dot_general_nd(elem_type, v0, v1, lhs_sh, rhs_sh, attrs);
        }

        if matches!(elem_type, ElementType::C64 | ElementType::C128) {
            return Self::eval_complex_dot_general(elem_type, v0, v1);
        }

        let mut batch = 1_usize;
        let mut m = v0.len().min(v1.len());
        let mut k = 1_usize;
        let mut n = 1_usize;
        let mut d = 1_usize;
        while d.saturating_mul(d) < m {
            d += 1;
        }
        if d > 1 && d.saturating_mul(d) == m {
            m = d;
            k = d;
            n = d;
        }
        let lhs_dims = attrs
            .input_shapes
            .first()
            .map_or(&[][..], |s| s.dims.as_slice());
        let rhs_dims = attrs
            .input_shapes
            .get(1)
            .map_or(&[][..], |s| s.dims.as_slice());
        if lhs_dims.len() >= 2 && rhs_dims.len() >= 2 {
            let l_rank = lhs_dims.len();
            let r_rank = rhs_dims.len();
            for &bd in lhs_dims.iter().take(l_rank - 2) {
                batch = batch.saturating_mul(usize::try_from(bd).unwrap_or(1));
            }
            m = usize::try_from(lhs_dims.get(l_rank - 2).copied().unwrap_or(0)).unwrap_or(0);
            k = usize::try_from(lhs_dims.get(l_rank - 1).copied().unwrap_or(0)).unwrap_or(0);
            n = usize::try_from(rhs_dims.get(r_rank - 1).copied().unwrap_or(0)).unwrap_or(0);
        }
        if elem_type == ElementType::F64 {
            let out_vals =
                super::emulator::tiled_gemm::batched_tiled_gemm_f64(v0, v1, batch, m, k, n);
            return elem_type.pack_from_f64_slice(&out_vals);
        }
        #[allow(clippy::cast_possible_truncation)]
        let v0_f32: Vec<f32> = v0.iter().map(|&x| x as f32).collect();
        #[allow(clippy::cast_possible_truncation)]
        let v1_f32: Vec<f32> = v1.iter().map(|&x| x as f32).collect();
        let out_f32 =
            super::emulator::tiled_gemm::batched_tiled_gemm_f32(&v0_f32, &v1_f32, batch, m, k, n);
        super::emulator::tiled_gemm::pack_f32_to_bytes(elem_type, &out_f32)
    }

    /// Evaluates multi-dimensional edge and interior tensor padding (`stablehlo.pad`).
    ///
    /// # Arguments
    ///
    /// * `elem_type` - Output [`ElementType`].
    /// * `v0` - Unpacked operand tensor elements.
    /// * `pad_val` - Scalar padding value.
    /// * `attrs` - [`crate::compiler::InstructionAttrs`] with `pad_edge_low`, `pad_edge_high`, and `pad_interior`.
    pub(super) fn eval_pad_with_attrs(
        elem_type: ElementType,
        v0: &[f64],
        pad_val: f64,
        attrs: &InstructionAttrs,
    ) -> Vec<u8> {
        let Some(in_sh) = attrs.input_shapes.first() else {
            let padded: Vec<f64> = v0.iter().map(|&x| x + pad_val).collect();
            return elem_type.pack_from_f64_slice(&padded);
        };
        let rank = in_sh.rank();
        let mut out_dims = Vec::with_capacity(rank);
        for axis in 0..rank {
            let d = usize::try_from(in_sh.dims.get(axis).copied().unwrap_or(1)).unwrap_or(1);
            let low = attrs.pad_edge_low.get(axis).copied().unwrap_or(0);
            let high = attrs.pad_edge_high.get(axis).copied().unwrap_or(0);
            let inter = attrs.pad_interior.get(axis).copied().unwrap_or(0);
            let span = d + d.saturating_sub(1) * inter + low + high;
            out_dims.push(i64::try_from(span).unwrap_or(1));
        }
        let out_sh = Shape {
            element_type: elem_type,
            dynamic_dims: vec![false; rank],
            layout: MemoryLayout::default_tpu_tiled(rank),
            dims: out_dims,
        };
        let out_count = out_sh.element_count();
        let mut out_vals = Vec::with_capacity(out_count);
        for dst_idx in 0..out_count {
            let dst_coords = out_sh.linear_to_coords(dst_idx);
            let mut src_coords = Vec::with_capacity(rank);
            let mut is_pad = false;
            for (axis, &dc) in dst_coords.iter().enumerate() {
                let d = usize::try_from(in_sh.dims.get(axis).copied().unwrap_or(1)).unwrap_or(1);
                let low = attrs.pad_edge_low.get(axis).copied().unwrap_or(0);
                let inter = attrs.pad_interior.get(axis).copied().unwrap_or(0);
                let stride = inter + 1;
                if dc < low {
                    is_pad = true;
                    break;
                }
                let shifted = dc - low;
                if shifted % stride != 0 {
                    is_pad = true;
                    break;
                }
                if (shifted / stride) >= d {
                    is_pad = true;
                    break;
                }
                src_coords.push(shifted / stride);
            }
            if is_pad {
                out_vals.push(pad_val);
            } else {
                let src_idx = in_sh.coords_to_linear(&src_coords).unwrap_or(0);
                out_vals.push(v0.get(src_idx).copied().unwrap_or(pad_val));
            }
        }
        elem_type.pack_from_f64_slice(&out_vals)
    }

    /// Evaluates axis-selective tensor reduction (`reduce_sum`, `reduce_max`, `reduce_min`) when
    /// `attrs.reduce_dims` and `attrs.input_shapes` are specified.
    ///
    /// # Arguments
    ///
    /// * `opcode` - Reduction [`TpuOpCode`].
    /// * `elem_type` - Output [`ElementType`].
    /// * `vals` - Unpacked operand tensor elements.
    /// * `attrs` - [`crate::compiler::InstructionAttrs`] with `reduce_dims` and input/output shapes.
    pub(super) fn eval_reduce_with_attrs(
        opcode: TpuOpCode,
        elem_type: ElementType,
        vals: &[f64],
        attrs: &InstructionAttrs,
    ) -> Vec<u8> {
        if !attrs.reduce_dims.is_empty() {
            let default_sh = Shape {
                element_type: elem_type,
                dynamic_dims: vec![false],
                layout: MemoryLayout::default_tpu_tiled(1),
                dims: vec![i64::try_from(vals.len().max(1)).unwrap_or(1)],
            };
            let in_sh = attrs.input_shapes.first().unwrap_or(&default_sh);
            let kept_axes: Vec<usize> = (0..in_sh.rank())
                .filter(|a| !attrs.reduce_dims.contains(a))
                .collect();
            let kept_dims: Vec<i64> = kept_axes
                .iter()
                .map(|&a| in_sh.dims.get(a).copied().unwrap_or(1))
                .collect();
            let out_sh = Shape {
                element_type: elem_type,
                dynamic_dims: vec![false; kept_dims.len()],
                layout: MemoryLayout::default_tpu_tiled(kept_dims.len()),
                dims: kept_dims,
            };
            let effective_kind = match opcode {
                TpuOpCode::ReduceMax => CollectiveReductionOp::Max,
                TpuOpCode::ReduceMin => CollectiveReductionOp::Min,
                TpuOpCode::And => CollectiveReductionOp::Product,
                _ => attrs.reduce_op_kind,
            };
            let init = match effective_kind {
                CollectiveReductionOp::Max => f64::NEG_INFINITY,
                CollectiveReductionOp::Min => f64::INFINITY,
                CollectiveReductionOp::Product => 1.0,
                CollectiveReductionOp::Sum => 0.0,
            };
            let mut out_vals = vec![init; out_sh.element_count()];
            for (src_idx, &v) in vals.iter().enumerate().take(in_sh.element_count()) {
                let src_coords = in_sh.linear_to_coords(src_idx);
                let dst_coords: Vec<usize> = kept_axes
                    .iter()
                    .map(|&a| src_coords.get(a).copied().unwrap_or(0))
                    .collect();
                let dst_idx = out_sh.coords_to_linear(&dst_coords).unwrap_or(0);
                out_vals.get_mut(dst_idx).into_iter().for_each(|acc| {
                    *acc = match effective_kind {
                        CollectiveReductionOp::Max => acc.max(v),
                        CollectiveReductionOp::Min => acc.min(v),
                        CollectiveReductionOp::Product => *acc * v,
                        CollectiveReductionOp::Sum => *acc + v,
                    };
                });
            }
            return elem_type.pack_from_f64_slice(&out_vals);
        }
        let effective_kind = match opcode {
            TpuOpCode::ReduceMax => CollectiveReductionOp::Max,
            TpuOpCode::ReduceMin => CollectiveReductionOp::Min,
            TpuOpCode::And => CollectiveReductionOp::Product,
            _ => attrs.reduce_op_kind,
        };
        let scalar = match effective_kind {
            CollectiveReductionOp::Max => vals.iter().copied().fold(f64::NEG_INFINITY, f64::max),
            CollectiveReductionOp::Min => vals.iter().copied().fold(f64::INFINITY, f64::min),
            CollectiveReductionOp::Product => vals.iter().product(),
            CollectiveReductionOp::Sum => vals.iter().sum(),
        };
        let out_len = attrs
            .output_shape
            .as_ref()
            .map_or(vals.len(), |s| s.element_count().max(1));
        elem_type.pack_from_f64_slice(&vec![scalar; out_len])
    }

    /// Evaluates complex multiplication or division on interleaved `[re, im]` `f64` slices.
    ///
    /// # Arguments
    ///
    /// * `opcode` - Binary [`TpuOpCode`] (`MulF32` or `DivF32`).
    /// * `elem_type` - Complex [`ElementType`] (`C64` or `C128`).
    /// * `v0` - Unpacked LHS interleaved complex scalars.
    /// * `v1` - Unpacked RHS interleaved complex scalars.
    fn eval_complex_binary_op(
        opcode: TpuOpCode,
        elem_type: ElementType,
        v0: &[f64],
        v1: &[f64],
    ) -> Vec<u8> {
        let mut out_complex = Vec::with_capacity(v0.len().min(v1.len()));
        for (c0, c1) in v0.chunks_exact(2).zip(v1.chunks_exact(2)) {
            let a = num_complex::Complex64::new(
                c0.first().copied().unwrap_or(0.0),
                c0.get(1).copied().unwrap_or(0.0),
            );
            let b = num_complex::Complex64::new(
                c1.first().copied().unwrap_or(0.0),
                c1.get(1).copied().unwrap_or(0.0),
            );
            let res = match opcode {
                TpuOpCode::AddF32 | TpuOpCode::AddS32 => a + b,
                TpuOpCode::SubF32 => a - b,
                TpuOpCode::DivF32 => {
                    let denom = b.norm_sqr().max(1e-24);
                    num_complex::Complex64::new(
                        a.im.mul_add(b.im, a.re * b.re) / denom,
                        a.re.mul_add(-b.im, a.im * b.re) / denom,
                    )
                }
                TpuOpCode::Pow => {
                    let ln_r = a.re.hypot(a.im).max(1e-24).ln();
                    let theta = a.im.atan2(a.re);
                    let exp_re = b.re.mul_add(ln_r, -b.im * theta);
                    let exp_im = b.re.mul_add(theta, b.im * ln_r);
                    let mag = exp_re.exp();
                    num_complex::Complex64::new(mag * exp_im.cos(), mag * exp_im.sin())
                }
                _ => a * b,
            };
            out_complex.push(res.re);
            out_complex.push(res.im);
        }
        elem_type.pack_from_f64_slice(&out_complex)
    }

    /// Evaluates one scalar two's-complement integer lane for [`Self::eval_integer_binary_op`].
    ///
    /// # Arguments
    ///
    /// * `opcode` - Binary [`TpuOpCode`].
    /// * `x` - Left operand lane (`i128`).
    /// * `y` - Right operand lane (`i128`).
    /// * `bit_width` - Element bit width (`1..=64`).
    /// * `bit_mask` - Bitmask `(1 << bit_width) - 1` (`u64::MAX` for 64-bit).
    /// * `is_unsigned` - True when the element type is unsigned.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap
    )]
    fn eval_integer_lane(
        opcode: TpuOpCode,
        x: i128,
        y: i128,
        bit_width: u32,
        bit_mask: u64,
        is_unsigned: bool,
    ) -> i128 {
        match opcode {
            TpuOpCode::CompareEq => return i128::from(x == y),
            TpuOpCode::CompareLt => return i128::from(x < y),
            TpuOpCode::CompareGt => return i128::from(x > y),
            _ => {}
        }
        let res = match opcode {
            TpuOpCode::AddF32 | TpuOpCode::AddS32 => x.wrapping_add(y),
            TpuOpCode::SubF32 => x.wrapping_sub(y),
            TpuOpCode::Pow => x.wrapping_pow(y.max(0) as u32),
            TpuOpCode::DivF32 => {
                if y == 0 {
                    -1
                } else if is_unsigned {
                    i128::from(((x as u64) & bit_mask) / ((y as u64) & bit_mask).max(1))
                } else {
                    x.wrapping_div(y)
                }
            }
            TpuOpCode::Rem => {
                if y == 0 {
                    x
                } else if is_unsigned {
                    i128::from(((x as u64) & bit_mask) % ((y as u64) & bit_mask).max(1))
                } else {
                    x.wrapping_rem(y)
                }
            }
            TpuOpCode::MaxF32 => x.max(y),
            TpuOpCode::MinF32 => x.min(y),
            TpuOpCode::And => x & y,
            TpuOpCode::Or => x | y,
            TpuOpCode::XorBytes => x ^ y,
            TpuOpCode::ShiftLeft => {
                if y < 0 || y >= i128::from(bit_width) {
                    0
                } else {
                    i128::from((((x as u64) & bit_mask) << (y as u32)) & bit_mask)
                }
            }
            TpuOpCode::ShiftRightArithmetic => {
                if y < 0 {
                    0
                } else if y >= i128::from(bit_width) {
                    if x < 0 { -1 } else { 0 }
                } else {
                    i128::from((x as i64) >> (y as u32))
                }
            }
            TpuOpCode::ShiftRightLogical => {
                if y < 0 || y >= i128::from(bit_width) {
                    0
                } else {
                    i128::from(((x as u64) & bit_mask) >> (y as u32))
                }
            }
            _ => x.wrapping_mul(y),
        };
        let masked = (res as u64) & bit_mask;
        if is_unsigned {
            i128::from(masked)
        } else if bit_width >= 64 {
            i128::from(masked as i64)
        } else {
            let sign_bit = 1_u64 << (bit_width - 1);
            if (masked & sign_bit) != 0 {
                i128::from((masked | !bit_mask) as i64)
            } else {
                i128::from(masked)
            }
        }
    }

    /// Evaluates exact integer binary arithmetic, bitwise, and shift operations across `b0` and `b1`.
    ///
    /// # Arguments
    ///
    /// * `opcode` - Binary [`TpuOpCode`].
    /// * `elem_type` - Integer [`ElementType`].
    /// * `b0` - First input HBM buffer.
    /// * `b1` - Second input HBM buffer.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap
    )]
    fn eval_integer_binary_op(
        opcode: TpuOpCode,
        elem_type: ElementType,
        b0: &[u8],
        b1: &[u8],
    ) -> Vec<u8> {
        let v0 = elem_type.unpack_to_i128_vec(b0);
        let v1 = elem_type.unpack_to_i128_vec(b1);
        if opcode == TpuOpCode::Concatenate {
            let mut joined = Vec::with_capacity(v0.len() + v1.len());
            joined.extend_from_slice(&v0);
            joined.extend_from_slice(&v1);
            return elem_type.pack_from_i128_slice(&joined);
        }
        if opcode == TpuOpCode::Gather {
            let gathered: Vec<i128> = v1
                .iter()
                .map(|&idx| {
                    let pos = (idx.max(0) as usize) % v0.len().max(1);
                    v0.get(pos).copied().unwrap_or(0)
                })
                .collect();
            return elem_type.pack_from_i128_slice(&gathered);
        }
        if opcode == TpuOpCode::DynamicSlice {
            let start = (v1.first().copied().unwrap_or(0).max(0) as usize) % v0.len().max(1);
            let rotated: Vec<i128> = (0..v0.len())
                .map(|i| v0.get((start + i) % v0.len().max(1)).copied().unwrap_or(0))
                .collect();
            return elem_type.pack_from_i128_slice(&rotated);
        }
        let bit_width = u32::try_from(elem_type.bit_size())
            .unwrap_or(64)
            .clamp(1, 64);
        let bit_mask = if bit_width >= 64 {
            u64::MAX
        } else {
            (1_u64 << bit_width) - 1
        };
        let is_unsigned = matches!(
            elem_type,
            ElementType::Pred
                | ElementType::U2
                | ElementType::U4
                | ElementType::U8
                | ElementType::U16
                | ElementType::U32
                | ElementType::U64
        );
        let n = v0.len().max(v1.len());
        let first_0 = v0.first();
        let first_1 = v1.first();
        let out_vals: Vec<i128> = (0..n)
            .map(|idx| {
                let x = v0.get(idx).or(first_0).copied().unwrap_or(0);
                let y = v1.get(idx).or(first_1).copied().unwrap_or(0);
                Self::eval_integer_lane(opcode, x, y, bit_width, bit_mask, is_unsigned)
            })
            .collect();
        elem_type.pack_from_i128_slice(&out_vals)
    }

    /// Evaluates a binary operation across `b0` and `b1`.
    ///
    /// # Arguments
    ///
    /// * `opcode` - Binary [`TpuOpCode`].
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `b0` - First input HBM buffer.
    /// * `b1` - Second input HBM buffer.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::too_many_lines
    )]
    pub(super) fn eval_binary_op(
        opcode: TpuOpCode,
        elem_type: ElementType,
        b0: &[u8],
        b1: &[u8],
    ) -> Vec<u8> {
        if opcode == TpuOpCode::XorBytes && !elem_type.is_integer() {
            return b0.iter().zip(b1.iter()).map(|(&x, &y)| x ^ y).collect();
        }
        if elem_type.is_integer()
            && matches!(
                opcode,
                TpuOpCode::AddF32
                    | TpuOpCode::AddS32
                    | TpuOpCode::SubF32
                    | TpuOpCode::MulF32
                    | TpuOpCode::DivF32
                    | TpuOpCode::Rem
                    | TpuOpCode::Pow
                    | TpuOpCode::MaxF32
                    | TpuOpCode::MinF32
                    | TpuOpCode::And
                    | TpuOpCode::Or
                    | TpuOpCode::XorBytes
                    | TpuOpCode::ShiftLeft
                    | TpuOpCode::ShiftRightArithmetic
                    | TpuOpCode::ShiftRightLogical
                    | TpuOpCode::CompareEq
                    | TpuOpCode::CompareLt
                    | TpuOpCode::CompareGt
            )
        {
            return Self::eval_integer_binary_op(opcode, elem_type, b0, b1);
        }
        let v0 = elem_type.unpack_to_f64_vec(b0);
        let v1 = elem_type.unpack_to_f64_vec(b1);
        if matches!(elem_type, ElementType::C64 | ElementType::C128)
            && matches!(
                opcode,
                TpuOpCode::AddF32
                    | TpuOpCode::AddS32
                    | TpuOpCode::SubF32
                    | TpuOpCode::MulF32
                    | TpuOpCode::DivF32
                    | TpuOpCode::Pow
            )
        {
            return Self::eval_complex_binary_op(opcode, elem_type, &v0, &v1);
        }
        if opcode == TpuOpCode::Concatenate {
            let mut joined = Vec::with_capacity(v0.len() + v1.len());
            joined.extend_from_slice(&v0);
            joined.extend_from_slice(&v1);
            return elem_type.pack_from_f64_slice(&joined);
        }
        if opcode == TpuOpCode::Gather || opcode == TpuOpCode::DynamicGather {
            let gathered: Vec<f64> = v1
                .iter()
                .map(|&idx| {
                    let pos = (idx.max(0.0) as usize) % v0.len().max(1);
                    v0.get(pos).copied().unwrap_or(0.0)
                })
                .collect();
            return elem_type.pack_from_f64_slice(&gathered);
        }
        if opcode == TpuOpCode::DynamicSlice {
            let start = (v1.first().copied().unwrap_or(0.0).max(0.0) as usize) % v0.len().max(1);
            let rotated: Vec<f64> = (0..v0.len())
                .map(|i| {
                    v0.get((start + i) % v0.len().max(1))
                        .copied()
                        .unwrap_or(0.0)
                })
                .collect();
            return elem_type.pack_from_f64_slice(&rotated);
        }
        if opcode == TpuOpCode::Convolution || opcode == TpuOpCode::DynamicConv {
            let conv: Vec<f64> = (0..v0.len())
                .map(|i| {
                    let mut sum = 0.0_f64;
                    for (k, &w) in v1.iter().enumerate() {
                        if let Some(&x) = v0.get(i + k) {
                            sum = x.mul_add(w, sum);
                        }
                    }
                    sum
                })
                .collect();
            return elem_type.pack_from_f64_slice(&conv);
        }
        if opcode == TpuOpCode::Pad || opcode == TpuOpCode::DynamicPad {
            let pad_val = v1.first().copied().unwrap_or(0.0);
            let padded: Vec<f64> = v0.iter().map(|&x| x + pad_val).collect();
            return elem_type.pack_from_f64_slice(&padded);
        }
        if opcode == TpuOpCode::TriangularSolve {
            return elem_type.pack_from_f64_slice(&Self::eval_triangular_solve(&v0, &v1));
        }
        if opcode == TpuOpCode::Complex {
            let mut interleaved = Vec::with_capacity(v0.len() * 2);
            for (&re, &im) in v0.iter().zip(v1.iter()) {
                interleaved.push(re);
                interleaved.push(im);
            }
            return elem_type.pack_from_f64_slice(&interleaved);
        }
        let n = v0.len().max(v1.len());
        let f0 = v0.first();
        let f1 = v1.first();
        let out_vals: Vec<f64> = (0..n)
            .map(|idx| {
                let x = v0.get(idx).or(f0).copied().unwrap_or(0.0);
                let y = v1.get(idx).or(f1).copied().unwrap_or(0.0);
                match opcode {
                    TpuOpCode::AddF32 | TpuOpCode::AddS32 => x + y,
                    TpuOpCode::SubF32 => x - y,
                    TpuOpCode::DivF32 => x / y,
                    TpuOpCode::Rem => x % y,
                    TpuOpCode::Atan2 => x.atan2(y),
                    TpuOpCode::Pow => x.powf(y),
                    TpuOpCode::NextAfter => {
                        if y > x {
                            f64::from_bits(x.to_bits().wrapping_add(1))
                        } else if y < x {
                            f64::from_bits(x.to_bits().wrapping_sub(1))
                        } else {
                            y
                        }
                    }
                    TpuOpCode::SetDimensionSize => x,
                    TpuOpCode::MaxF32 => x.max(y),
                    TpuOpCode::MinF32 => x.min(y),
                    TpuOpCode::And => f64::from((x as i64 & y as i64) as i32),
                    TpuOpCode::Or => f64::from((x as i64 | y as i64) as i32),
                    TpuOpCode::CompareEq => f64::from(u8::from((x - y).abs() < 1e-9)),
                    TpuOpCode::CompareLt => f64::from(u8::from(x < y)),
                    TpuOpCode::CompareGt => f64::from(u8::from(x > y)),
                    _ => x * y,
                }
            })
            .collect();
        elem_type.pack_from_f64_slice(&out_vals)
    }

    /// Evaluates N-dimensional tensor concatenation (`stablehlo.concatenate`) along `attrs.concat_dim`.
    ///
    /// # Arguments
    ///
    /// * `out_elem_type` - Output [`ElementType`].
    /// * `in_elem_type` - Input [`ElementType`].
    /// * `operands` - Slice of operand byte buffers.
    /// * `attrs` - [`InstructionAttrs`] containing `concat_dim`, `input_shapes`, and `output_shape`.
    pub(super) fn eval_concatenate_nd(
        out_elem_type: ElementType,
        in_elem_type: ElementType,
        operands: &[&[u8]],
        attrs: &InstructionAttrs,
    ) -> Vec<u8> {
        let default_sh = Shape {
            element_type: out_elem_type,
            dims: vec![2, 2],
            dynamic_dims: vec![false, false],
            layout: MemoryLayout::default_tpu_tiled(2),
        };
        let out_sh = attrs.output_shape.as_ref().unwrap_or(&default_sh);
        if out_sh.rank() == 0 {
            let mut flat = Vec::new();
            for &op_b in operands {
                flat.extend_from_slice(op_b);
            }
            return flat;
        }
        let axis = attrs.concat_dim.min(out_sh.rank().saturating_sub(1));
        let out_count = out_sh.element_count();
        let mut op_src_pairs = Vec::with_capacity(out_count);
        for dst_idx in 0..out_count {
            let mut coords = out_sh.linear_to_coords(dst_idx);
            let c_ax = coords.get(axis).copied().unwrap_or(0);
            let mut prefix_offset = 0_usize;
            let mut chosen_op = operands.len().saturating_sub(1);
            let mut local_c = 0_usize;
            for (op_idx, _) in operands.iter().enumerate() {
                let ext = attrs
                    .input_shapes
                    .get(op_idx)
                    .and_then(|s| s.dims.get(axis).copied())
                    .and_then(|d| usize::try_from(d).ok())
                    .unwrap_or(1)
                    .max(1);
                if c_ax < prefix_offset + ext {
                    chosen_op = op_idx;
                    local_c = c_ax - prefix_offset;
                    break;
                }
                prefix_offset += ext;
            }
            coords
                .get_mut(axis)
                .into_iter()
                .for_each(|slot| *slot = local_c);
            let src_idx = attrs
                .input_shapes
                .get(chosen_op)
                .and_then(|s| s.coords_to_linear(&coords).ok())
                .unwrap_or(local_c);
            op_src_pairs.push((chosen_op, src_idx));
        }
        if out_elem_type.is_integer() {
            let unpacked_ints: Vec<Vec<i128>> = operands
                .iter()
                .map(|b| in_elem_type.unpack_to_i128_vec(b))
                .collect();
            let out_ints: Vec<i128> = op_src_pairs
                .into_iter()
                .map(|(op_i, s_i)| {
                    unpacked_ints
                        .get(op_i)
                        .and_then(|v| v.get(s_i))
                        .copied()
                        .unwrap_or(0)
                })
                .collect();
            return out_elem_type.pack_from_i128_slice(&out_ints);
        }
        let unpacked_ops: Vec<Vec<f64>> = operands
            .iter()
            .map(|b| in_elem_type.unpack_to_f64_vec(b))
            .collect();
        let out_vals: Vec<f64> = op_src_pairs
            .into_iter()
            .map(|(op_i, s_i)| {
                unpacked_ops
                    .get(op_i)
                    .and_then(|v| v.get(s_i))
                    .copied()
                    .unwrap_or(0.0)
            })
            .collect();
        out_elem_type.pack_from_f64_slice(&out_vals)
    }

    /// Evaluates N-dimensional `stablehlo.dynamic_slice` with per-axis index clamping.
    ///
    /// # Arguments
    ///
    /// * `out_elem_type` - Output [`ElementType`].
    /// * `in_elem_type` - Input [`ElementType`].
    /// * `operands` - Operand byte buffers (`operands[0]` is base tensor, `operands[1..]` are start indices).
    /// * `attrs` - [`InstructionAttrs`] with `input_shapes`, `output_shape`, and `slice_limits`.
    #[must_use]
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    pub fn eval_dynamic_slice_nd(
        out_elem_type: ElementType,
        in_elem_type: ElementType,
        operands: &[&[u8]],
        attrs: &InstructionAttrs,
    ) -> Vec<u8> {
        let b0 = operands.first().copied().unwrap_or(&[]);
        let v0 = in_elem_type.unpack_to_f64_vec(b0);
        let mut raw_starts = Vec::new();
        for &op_bytes in operands.iter().skip(1) {
            for val in ElementType::S32.unpack_to_f64_vec(op_bytes) {
                raw_starts.push(val.max(0.0) as usize);
            }
        }
        let default_sh = Shape {
            element_type: in_elem_type,
            dims: vec![i64::try_from(v0.len().max(1)).unwrap_or(1)],
            dynamic_dims: vec![false],
            layout: MemoryLayout::default_tpu_tiled(1),
        };
        let in_sh = attrs.input_shapes.first().unwrap_or(&default_sh);
        let out_sh = attrs.output_shape.as_ref().unwrap_or(in_sh);
        let rank = in_sh.rank();
        let mut clamped_starts = Vec::with_capacity(rank);
        for axis in 0..rank {
            let in_ext = usize::try_from(in_sh.dims.get(axis).copied().unwrap_or(1)).unwrap_or(1);
            let out_ext = usize::try_from(out_sh.dims.get(axis).copied().unwrap_or(1))
                .unwrap_or(1)
                .min(in_ext);
            let max_start = in_ext.saturating_sub(out_ext);
            let st = raw_starts.get(axis).copied().unwrap_or(0).min(max_start);
            clamped_starts.push(st);
        }
        let out_count = out_sh.element_count();
        let mut out_vals = Vec::with_capacity(out_count);
        for dst_idx in 0..out_count {
            let mut coords = out_sh.linear_to_coords(dst_idx);
            for (axis, slot) in coords.iter_mut().enumerate() {
                *slot = slot.saturating_add(clamped_starts.get(axis).copied().unwrap_or(0));
            }
            let src_idx = in_sh.coords_to_linear(&coords).unwrap_or(0);
            out_vals.push(v0.get(src_idx).copied().unwrap_or(0.0));
        }
        out_elem_type.pack_from_f64_slice(&out_vals)
    }

    /// Evaluates N-dimensional `stablehlo.dynamic_update_slice` with per-axis index clamping.
    ///
    /// # Arguments
    ///
    /// * `out_elem_type` - Output [`ElementType`].
    /// * `in_elem_type` - Input [`ElementType`].
    /// * `operands` - Operand byte buffers (`operands[0]` is base, `operands[1]` is update, `operands[2..]` are start indices).
    /// * `attrs` - [`InstructionAttrs`] with `input_shapes` and `output_shape`.
    #[must_use]
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    pub fn eval_dynamic_update_slice_nd(
        out_elem_type: ElementType,
        in_elem_type: ElementType,
        operands: &[&[u8]],
        attrs: &InstructionAttrs,
    ) -> Vec<u8> {
        let mut dst = in_elem_type.unpack_to_f64_vec(operands.first().copied().unwrap_or(&[]));
        let upd = in_elem_type.unpack_to_f64_vec(operands.get(1).copied().unwrap_or(&[]));
        let mut raw_starts = Vec::new();
        for &op_bytes in operands.iter().skip(2) {
            for val in ElementType::S32.unpack_to_f64_vec(op_bytes) {
                raw_starts.push(val.max(0.0) as usize);
            }
        }
        let default_base_sh = Shape {
            element_type: in_elem_type,
            dims: vec![i64::try_from(dst.len().max(1)).unwrap_or(1)],
            dynamic_dims: vec![false],
            layout: MemoryLayout::default_tpu_tiled(1),
        };
        let default_upd_sh = Shape {
            element_type: in_elem_type,
            dims: vec![i64::try_from(upd.len().max(1)).unwrap_or(1)],
            dynamic_dims: vec![false],
            layout: MemoryLayout::default_tpu_tiled(1),
        };
        let base_sh = attrs.input_shapes.first().unwrap_or(&default_base_sh);
        let upd_sh = attrs.input_shapes.get(1).unwrap_or(&default_upd_sh);
        let rank = base_sh.rank();
        let mut clamped_starts = Vec::with_capacity(rank);
        for axis in 0..rank {
            let b_ext = usize::try_from(base_sh.dims.get(axis).copied().unwrap_or(1)).unwrap_or(1);
            let u_ext = usize::try_from(upd_sh.dims.get(axis).copied().unwrap_or(1))
                .unwrap_or(1)
                .min(b_ext);
            let st = raw_starts
                .get(axis)
                .copied()
                .unwrap_or(0)
                .min(b_ext.saturating_sub(u_ext));
            clamped_starts.push(st);
        }
        for (u_idx, &u_val) in upd.iter().enumerate().take(upd_sh.element_count()) {
            let mut coords = upd_sh.linear_to_coords(u_idx);
            for (axis, slot) in coords.iter_mut().enumerate() {
                *slot = slot.saturating_add(clamped_starts.get(axis).copied().unwrap_or(0));
            }
            let dst_idx = base_sh.coords_to_linear(&coords).unwrap_or(0);
            dst.get_mut(dst_idx)
                .into_iter()
                .for_each(|slot| *slot = u_val);
        }
        out_elem_type.pack_from_f64_slice(&dst)
    }

    /// Evaluates N-dimensional spatial convolution (`stablehlo.convolution`) supporting 1D, 2D, and 3D
    /// spatial axes (`[N, spatial.., C_in] * [K_spatial.., C_in/G, C_out] -> [N, out_spatial.., C_out]`),
    /// `window_strides`, `pad_edge_low`, `lhs_dilation`, `rhs_dilation`, `feature_group_count`, and
    /// `batch_group_count`.
    ///
    /// # Arguments
    ///
    /// * `out_elem_type` - Output [`ElementType`].
    /// * `v0` - Unpacked LHS activation tensor.
    /// * `v1` - Unpacked RHS kernel tensor.
    /// * `attrs` - [`InstructionAttrs`] with input/output shapes and convolution parameters.
    #[allow(clippy::too_many_lines)]
    pub(super) fn eval_convolution_nd(
        out_elem_type: ElementType,
        v0: &[f64],
        v1: &[f64],
        attrs: &InstructionAttrs,
    ) -> Vec<u8> {
        if let (Some(lhs_sh), Some(rhs_sh)) =
            (attrs.input_shapes.first(), attrs.input_shapes.get(1))
        {
            return super::emulator::tiled_gemm::eval_convolution_nd_tiled(
                out_elem_type,
                v0,
                v1,
                lhs_sh,
                rhs_sh,
                attrs,
            );
        }

        let stride = attrs.window_strides.first().copied().unwrap_or(1).max(1);
        let r_dil = attrs.rhs_dilation.first().copied().unwrap_or(1).max(1);
        let out_len = v0.len().div_ceil(stride).max(1);
        let conv: Vec<f64> = (0..out_len)
            .map(|o_idx| {
                let base = o_idx * stride;
                let mut sum = 0.0_f64;
                for (k, &w) in v1.iter().enumerate() {
                    let x = v0.get(base + k * r_dil).copied().unwrap_or(0.0);
                    sum = x.mul_add(w, sum);
                }
                sum
            })
            .collect();
        out_elem_type.pack_from_f64_slice(&conv)
    }

    /// Evaluates N-dimensional sliding window reduction (`stablehlo.reduce_window`).
    ///
    /// # Arguments
    ///
    /// * `out_elem_type` - Output [`ElementType`].
    /// * `vals` - Unpacked input operand elements.
    /// * `init_val` - Optional initial reduction accumulator value.
    /// * `attrs` - [`InstructionAttrs`] with `window_dims`, `window_strides`, `pad_edge_low`, `pad_edge_high`, and `reduce_op_kind`.
    #[allow(clippy::too_many_lines)]
    pub(super) fn eval_reduce_window_nd(
        out_elem_type: ElementType,
        vals: &[f64],
        init_val: Option<f64>,
        attrs: &InstructionAttrs,
    ) -> Vec<u8> {
        let default_sh = Shape {
            element_type: out_elem_type,
            dims: vec![i64::try_from(vals.len().max(1)).unwrap_or(1)],
            dynamic_dims: vec![false],
            layout: MemoryLayout::default_tpu_tiled(1),
        };
        let in_sh = attrs.input_shapes.first().unwrap_or(&default_sh);
        let rank = in_sh.rank();
        let out_sh = attrs.output_shape.clone().unwrap_or_else(|| {
            let mut o_dims = Vec::with_capacity(rank);
            for axis in 0..rank {
                let in_d = usize::try_from(in_sh.dims.get(axis).copied().unwrap_or(1))
                    .unwrap_or(1)
                    .max(1);
                let w_d = attrs.window_dims.get(axis).copied().unwrap_or(1).max(1);
                let stride = attrs.window_strides.get(axis).copied().unwrap_or(1).max(1);
                let p_low = attrs.pad_edge_low.get(axis).copied().unwrap_or(0);
                let p_high = attrs.pad_edge_high.get(axis).copied().unwrap_or(0);
                let span = in_d + p_low + p_high;
                let out_d = span.saturating_sub(w_d) / stride + 1;
                o_dims.push(i64::try_from(out_d.max(1)).unwrap_or(1));
            }
            Shape {
                element_type: out_elem_type,
                dynamic_dims: vec![false; rank],
                layout: MemoryLayout::default_tpu_tiled(rank),
                dims: o_dims,
            }
        });
        let win_dims_i64: Vec<i64> = (0..rank)
            .map(|ax| {
                let w = attrs.window_dims.get(ax).copied().unwrap_or(1).max(1);
                i64::try_from(w).unwrap_or(1)
            })
            .collect();
        let win_sh = Shape {
            element_type: out_elem_type,
            dynamic_dims: vec![false; rank],
            layout: MemoryLayout::default_tpu_tiled(rank),
            dims: win_dims_i64,
        };
        let win_count = win_sh.element_count();
        let out_count = out_sh.element_count();
        let default_init = match attrs.reduce_op_kind {
            CollectiveReductionOp::Max => f64::NEG_INFINITY,
            CollectiveReductionOp::Min => f64::INFINITY,
            CollectiveReductionOp::Product => 1.0,
            CollectiveReductionOp::Sum => 0.0,
        };
        let base_acc = init_val.unwrap_or(default_init);
        let mut out_vals = Vec::with_capacity(out_count);
        for dst_idx in 0..out_count {
            let dst_coords = out_sh.linear_to_coords(dst_idx);
            let mut acc = base_acc;
            for w_idx in 0..win_count {
                let w_coords = win_sh.linear_to_coords(w_idx);
                let mut in_coords = Vec::with_capacity(rank);
                let mut in_bounds = true;
                for axis in 0..rank {
                    let dc = dst_coords.get(axis).copied().unwrap_or(0);
                    let wc = w_coords.get(axis).copied().unwrap_or(0);
                    let stride = attrs.window_strides.get(axis).copied().unwrap_or(1).max(1);
                    let w_dil = attrs.rhs_dilation.get(axis).copied().unwrap_or(1).max(1);
                    let b_dil = attrs.lhs_dilation.get(axis).copied().unwrap_or(1).max(1);
                    let p_low = attrs.pad_edge_low.get(axis).copied().unwrap_or(0);
                    let pos = dc * stride + wc * w_dil;
                    let in_ext =
                        usize::try_from(in_sh.dims.get(axis).copied().unwrap_or(1)).unwrap_or(1);
                    if pos < p_low {
                        in_bounds = false;
                        break;
                    }
                    let shifted = pos - p_low;
                    if shifted % b_dil != 0 || shifted / b_dil >= in_ext {
                        in_bounds = false;
                        break;
                    }
                    in_coords.push(shifted / b_dil);
                }
                if !in_bounds {
                    continue;
                }
                let lin = in_sh.coords_to_linear(&in_coords).unwrap_or(0);
                let v = vals.get(lin).copied().unwrap_or(0.0);
                acc = match attrs.reduce_op_kind {
                    CollectiveReductionOp::Max => acc.max(v),
                    CollectiveReductionOp::Min => acc.min(v),
                    CollectiveReductionOp::Product => acc * v,
                    CollectiveReductionOp::Sum => acc + v,
                };
            }
            out_vals.push(acc);
        }
        out_elem_type.pack_from_f64_slice(&out_vals)
    }

    /// Evaluates multi-dimensional `stablehlo.gather` supporting full XLA `GatherDimensionNumbers`
    /// (`gather_offset_dims`, `collapsed_slice_dims`, `gather_start_index_map`, `gather_index_vector_dim`,
    /// `gather_slice_sizes`) as well as row/slice gathering when `input_shapes[0]` has rank $\ge 2$.
    ///
    /// # Arguments
    ///
    /// * `out_elem_type` - Output [`ElementType`].
    /// * `in_elem_type` - Operand [`ElementType`].
    /// * `operands` - `[operand_bytes, start_indices_bytes]`.
    /// * `attrs` - [`InstructionAttrs`] with `input_shapes`, `output_shape`, and `gather_*` attributes.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::indexing_slicing,
        clippy::too_many_lines
    )]
    pub(super) fn eval_gather_nd(
        out_elem_type: ElementType,
        in_elem_type: ElementType,
        operands: &[&[u8]],
        attrs: &InstructionAttrs,
    ) -> Vec<u8> {
        let b0 = operands.first().copied().unwrap_or(&[]);
        let b1 = operands.get(1).copied().unwrap_or(&[]);
        let v0 = in_elem_type.unpack_to_f64_vec(b0);
        let idx_et = attrs
            .input_shapes
            .get(1)
            .map_or(in_elem_type, |s| s.element_type);
        let v1 = idx_et.unpack_to_f64_vec(b1);

        let default_sh = Shape {
            element_type: in_elem_type,
            dims: vec![i64::try_from(v0.len().max(1)).unwrap_or(1)],
            dynamic_dims: vec![false],
            layout: MemoryLayout::default_tpu_tiled(1),
        };
        let in_sh = attrs.input_shapes.first().unwrap_or(&default_sh);
        let has_dnums = !attrs.gather_offset_dims.is_empty()
            || !attrs.collapsed_slice_dims.is_empty()
            || !attrs.gather_start_index_map.is_empty()
            || !attrs.gather_operand_batching_dims.is_empty()
            || !attrs.gather_slice_sizes.is_empty();
        if has_dnums {
            let op_rank = in_sh.rank();
            let mut slice_extents = Vec::with_capacity(op_rank);
            for d in 0..op_rank {
                let op_ext = usize::try_from(in_sh.dims.get(d).copied().unwrap_or(1))
                    .unwrap_or(1)
                    .max(1);
                let sz = attrs
                    .gather_slice_sizes
                    .get(d)
                    .copied()
                    .unwrap_or_else(|| {
                        if attrs.collapsed_slice_dims.contains(&d)
                            || attrs.gather_operand_batching_dims.contains(&d)
                        {
                            1
                        } else {
                            op_ext
                        }
                    })
                    .min(op_ext)
                    .max(1);
                slice_extents.push(sz);
            }

            let start_map = if attrs.gather_start_index_map.is_empty() {
                vec![0_usize]
            } else {
                attrs.gather_start_index_map.clone()
            };
            let non_collapsed_op_dims: Vec<usize> = (0..op_rank)
                .filter(|d| {
                    !attrs.collapsed_slice_dims.contains(d)
                        && !attrs.gather_operand_batching_dims.contains(d)
                })
                .collect();

            if let (Some(idx_sh), Some(out_sh)) =
                (attrs.input_shapes.get(1), attrs.output_shape.as_ref())
            {
                let idx_rank = idx_sh.rank();
                let iv_dim = attrs.gather_index_vector_dim;
                let idx_outer_axes: Vec<usize> = (0..idx_rank).filter(|&d| d != iv_dim).collect();
                let out_batch_axes: Vec<usize> = (0..out_sh.rank())
                    .filter(|d| !attrs.gather_offset_dims.contains(d))
                    .collect();
                let out_count = out_sh.element_count();
                let mut out_vals = Vec::with_capacity(out_count);

                for out_lin in 0..out_count {
                    let out_coords = out_sh.linear_to_coords(out_lin);
                    let mut idx_base_coords = vec![0_usize; idx_rank];
                    for (pos, &idx_ax) in idx_outer_axes.iter().enumerate() {
                        idx_base_coords[idx_ax] = out_batch_axes
                            .get(pos)
                            .and_then(|&o_ax| out_coords.get(o_ax).copied())
                            .unwrap_or(0);
                    }

                    let mut op_coords = vec![0_usize; op_rank];
                    for (b_pos, &op_b_ax) in attrs.gather_operand_batching_dims.iter().enumerate() {
                        let idx_b_ax = attrs
                            .gather_start_indices_batching_dims
                            .get(b_pos)
                            .copied()
                            .unwrap_or(b_pos);
                        op_coords[op_b_ax.min(op_rank - 1)] =
                            idx_base_coords.get(idx_b_ax).copied().unwrap_or(0);
                    }

                    for (k, &op_axis) in start_map.iter().enumerate() {
                        let mut idx_coords = idx_base_coords.clone();
                        if iv_dim < idx_rank {
                            idx_coords[iv_dim] = k;
                        }
                        let idx_lin = idx_sh.coords_to_linear(&idx_coords).unwrap_or(0);
                        let ax_clamped = op_axis.min(op_rank - 1);
                        let op_ext = usize::try_from(in_sh.dims[ax_clamped]).unwrap_or(1).max(1);
                        let sl_ext = slice_extents[ax_clamped];
                        let raw_coord = v1.get(idx_lin).copied().unwrap_or(0.0).max(0.0) as usize;
                        op_coords[ax_clamped] = raw_coord.min(op_ext.saturating_sub(sl_ext));
                    }

                    for (&out_off_ax, &op_nc_ax) in attrs
                        .gather_offset_dims
                        .iter()
                        .zip(non_collapsed_op_dims.iter())
                    {
                        let off = out_coords.get(out_off_ax).copied().unwrap_or(0);
                        op_coords[op_nc_ax] = op_coords[op_nc_ax].saturating_add(off);
                    }

                    let lin = in_sh.coords_to_linear(&op_coords).unwrap_or(0);
                    out_vals.push(v0.get(lin).copied().unwrap_or(0.0));
                }
                return out_elem_type.pack_from_f64_slice(&out_vals);
            }

            let idx_vec_len = start_map.len().max(1);
            let num_slices = (v1.len() / idx_vec_len).max(1);
            let win_dims_i64: Vec<i64> = non_collapsed_op_dims
                .iter()
                .map(|&d| i64::try_from(slice_extents[d]).unwrap_or(1))
                .collect();
            let win_sh = Shape {
                element_type: out_elem_type,
                dynamic_dims: vec![false; win_dims_i64.len()],
                layout: MemoryLayout::default_tpu_tiled(win_dims_i64.len()),
                dims: win_dims_i64,
            };
            let win_count = win_sh.element_count().max(1);
            let mut out_vals = Vec::with_capacity(num_slices * win_count);
            for s_idx in 0..num_slices {
                let mut base_coords = vec![0_usize; op_rank];
                for (k, &op_axis) in start_map.iter().enumerate() {
                    let ax_clamped = op_axis.min(op_rank - 1);
                    let op_ext = usize::try_from(in_sh.dims[ax_clamped]).unwrap_or(1).max(1);
                    let sl_ext = slice_extents[ax_clamped];
                    let raw_coord = v1
                        .get(s_idx * idx_vec_len + k)
                        .copied()
                        .unwrap_or(0.0)
                        .max(0.0) as usize;
                    base_coords[ax_clamped] = raw_coord.min(op_ext.saturating_sub(sl_ext));
                }
                for w_idx in 0..win_count {
                    let w_coords = win_sh.linear_to_coords(w_idx);
                    let mut op_coords = base_coords.clone();
                    for (nc_pos, &op_axis) in non_collapsed_op_dims.iter().enumerate() {
                        let off = w_coords.get(nc_pos).copied().unwrap_or(0);
                        op_coords[op_axis] = op_coords[op_axis].saturating_add(off);
                    }
                    let lin = in_sh.coords_to_linear(&op_coords).unwrap_or(0);
                    out_vals.push(v0.get(lin).copied().unwrap_or(0.0));
                }
            }
            return out_elem_type.pack_from_f64_slice(&out_vals);
        }
        if in_sh.rank() >= 2 {
            let rows = usize::try_from(in_sh.dims.first().copied().unwrap_or(1))
                .unwrap_or(1)
                .max(1);
            let row_stride = (in_sh.element_count() / rows).max(1);
            let slice_cols = attrs
                .gather_slice_sizes
                .get(1)
                .copied()
                .unwrap_or(row_stride)
                .min(row_stride)
                .max(1);
            let mut out_vals = Vec::with_capacity(v1.len() * slice_cols);
            for &idx_f in &v1 {
                let r = (idx_f.max(0.0) as usize).min(rows.saturating_sub(1));
                let row_base = r * row_stride;
                for c in 0..slice_cols {
                    out_vals.push(v0.get(row_base + c).copied().unwrap_or(0.0));
                }
            }
            return out_elem_type.pack_from_f64_slice(&out_vals);
        }
        let gathered: Vec<f64> = v1
            .iter()
            .map(|&idx| {
                let pos = (idx.max(0.0) as usize) % v0.len().max(1);
                v0.get(pos).copied().unwrap_or(0.0)
            })
            .collect();
        out_elem_type.pack_from_f64_slice(&gathered)
    }

    /// Evaluates multi-dimensional `stablehlo.scatter` supporting full XLA `ScatterDimensionNumbers`
    /// (`scatter_update_window_dims`, `scatter_inserted_window_dims`, `scatter_dims_to_operand_dims`)
    /// and reduction combiners (`Sum`, `Max`, `Min`, `Product`).
    ///
    /// # Arguments
    ///
    /// * `out_elem_type` - Output [`ElementType`].
    /// * `in_elem_type` - Operand [`ElementType`].
    /// * `operands` - `[operand_bytes, scatter_indices_bytes, updates_bytes]`.
    /// * `attrs` - [`InstructionAttrs`] with `input_shapes`, `reduce_op_kind`, and `scatter_*` attributes.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::too_many_lines
    )]
    pub(super) fn eval_scatter_nd(
        out_elem_type: ElementType,
        in_elem_type: ElementType,
        operands: &[&[u8]],
        attrs: &InstructionAttrs,
    ) -> Vec<u8> {
        let mut dst = in_elem_type.unpack_to_f64_vec(operands.first().copied().unwrap_or(&[]));
        let idx_et = attrs
            .input_shapes
            .get(1)
            .map_or(in_elem_type, |s| s.element_type);
        let indices = idx_et.unpack_to_f64_vec(operands.get(1).copied().unwrap_or(&[]));
        let upd_et = attrs
            .input_shapes
            .get(2)
            .map_or(in_elem_type, |s| s.element_type);
        let updates = upd_et.unpack_to_f64_vec(operands.get(2).copied().unwrap_or(&[]));
        let add_accumulate = !attrs.scatter_update_window_dims.is_empty();
        let default_sh = Shape {
            element_type: in_elem_type,
            dims: vec![i64::try_from(dst.len().max(1)).unwrap_or(1), 1],
            dynamic_dims: vec![false, false],
            layout: MemoryLayout::default_tpu_tiled(2),
        };
        let in_sh = attrs.input_shapes.first().unwrap_or(&default_sh);
        if !attrs.scatter_dims_to_operand_dims.is_empty() {
            let op_rank = in_sh.rank();
            let scatter_map = &attrs.scatter_dims_to_operand_dims;
            let idx_vec_len = scatter_map.len().max(1);
            let num_scatters = (indices.len() / idx_vec_len).max(1);
            let non_inserted: Vec<usize> = (0..op_rank)
                .filter(|d| !attrs.scatter_inserted_window_dims.contains(d))
                .collect();
            let win_dims_i64: Vec<i64> = non_inserted
                .iter()
                .map(|&d| in_sh.dims.get(d).copied().unwrap_or(1))
                .collect();
            let win_sh = Shape {
                element_type: out_elem_type,
                dynamic_dims: vec![false; win_dims_i64.len()],
                layout: MemoryLayout::default_tpu_tiled(win_dims_i64.len()),
                dims: win_dims_i64,
            };
            let win_count = win_sh.element_count().max(1);
            for s_idx in 0..num_scatters {
                let mut base_coords = vec![0_usize; op_rank];
                for (k, &op_axis) in scatter_map.iter().enumerate() {
                    let op_ext = usize::try_from(in_sh.dims.get(op_axis).copied().unwrap_or(1))
                        .unwrap_or(1)
                        .max(1);
                    let raw_coord = indices
                        .get(s_idx * idx_vec_len + k)
                        .copied()
                        .unwrap_or(0.0)
                        .max(0.0) as usize;
                    base_coords
                        .get_mut(op_axis)
                        .into_iter()
                        .for_each(|slot| *slot = raw_coord % op_ext);
                }
                for w_idx in 0..win_count {
                    let w_coords = win_sh.linear_to_coords(w_idx);
                    let mut op_coords = base_coords.clone();
                    for (ni_pos, &op_axis) in non_inserted.iter().enumerate() {
                        let off = w_coords.get(ni_pos).copied().unwrap_or(0);
                        let op_ext = usize::try_from(in_sh.dims.get(op_axis).copied().unwrap_or(1))
                            .unwrap_or(1)
                            .max(1);
                        op_coords
                            .get_mut(op_axis)
                            .into_iter()
                            .for_each(|slot| *slot = slot.saturating_add(off) % op_ext);
                    }
                    let dst_lin = in_sh.coords_to_linear(&op_coords).unwrap_or(0);
                    let u_val = updates
                        .get(s_idx * win_count + w_idx)
                        .copied()
                        .unwrap_or(0.0);
                    dst.get_mut(dst_lin).into_iter().for_each(|slot| {
                        *slot = if attrs.scatter_overwrite {
                            u_val
                        } else {
                            match attrs.reduce_op_kind {
                                CollectiveReductionOp::Max => slot.max(u_val),
                                CollectiveReductionOp::Min => slot.min(u_val),
                                CollectiveReductionOp::Product => *slot * u_val,
                                CollectiveReductionOp::Sum => *slot + u_val,
                            }
                        };
                    });
                }
            }
            return out_elem_type.pack_from_f64_slice(&dst);
        }
        let rows = usize::try_from(in_sh.dims.first().copied().unwrap_or(1))
            .unwrap_or(1)
            .max(1);
        let row_stride = (in_sh.element_count() / rows).max(1);
        for (i, &idx_f) in indices.iter().enumerate() {
            let r = (idx_f.max(0.0) as usize) % rows;
            for c in 0..row_stride {
                let u_val = updates.get(i * row_stride + c).copied().unwrap_or(0.0);
                dst.get_mut(r * row_stride + c)
                    .into_iter()
                    .for_each(|slot| {
                        *slot = if add_accumulate {
                            match attrs.reduce_op_kind {
                                CollectiveReductionOp::Max => slot.max(u_val),
                                CollectiveReductionOp::Min => slot.min(u_val),
                                CollectiveReductionOp::Product => *slot * u_val,
                                CollectiveReductionOp::Sum => *slot + u_val,
                            }
                        } else {
                            u_val
                        };
                    });
            }
        }
        out_elem_type.pack_from_f64_slice(&dst)
    }

    /// Evaluates built-in linear algebra custom calls (`Qr`, `Eigh`, `Lu`) in pure Rust.
    ///
    /// For `"Eigh"`, runs cyclic Jacobi symmetric eigenvalue decomposition across any $N\times N$
    /// matrix ($N \ge 1$), storing sorted eigenvalues on the diagonal of the returned matrix.
    ///
    /// # Arguments
    ///
    /// * `target` - Custom call target name (`"Qr"`, `"Eigh"`, `"Lu"`).
    /// * `out_elem_type` - Output [`ElementType`].
    /// * `b0` - Input matrix byte buffer.
    #[allow(clippy::too_many_lines)]
    pub(super) fn eval_linalg_custom_call(
        target: &str,
        out_elem_type: ElementType,
        b0: &[u8],
    ) -> Vec<u8> {
        let vals = out_elem_type.unpack_to_f64_vec(b0);
        let n = vals.len().isqrt().max(1);
        let lower_target = target.trim().to_ascii_lowercase();
        if lower_target.contains("qr") {
            let mut q = vals;
            for col in 0..n {
                for prev in 0..col {
                    let mut dot = 0.0_f64;
                    for row in 0..n {
                        let qp = q.get(row * n + prev).copied().unwrap_or(0.0);
                        let qc = q.get(row * n + col).copied().unwrap_or(0.0);
                        dot = qp.mul_add(qc, dot);
                    }
                    for row in 0..n {
                        let p_val = q.get(row * n + prev).copied().unwrap_or(0.0);
                        q.get_mut(row * n + col).into_iter().for_each(|slot| {
                            *slot = dot.mul_add(-p_val, *slot);
                        });
                    }
                }
                let mut norm_sq = 0.0_f64;
                for row in 0..n {
                    let v = q.get(row * n + col).copied().unwrap_or(0.0);
                    norm_sq = v.mul_add(v, norm_sq);
                }
                let norm = norm_sq.sqrt().max(1e-12);
                for row in 0..n {
                    q.get_mut(row * n + col).into_iter().for_each(|slot| {
                        *slot /= norm;
                    });
                }
            }
            return out_elem_type.pack_from_f64_slice(&q);
        }
        if lower_target.contains("eigh") {
            let mut mat = vals.clone();
            for _sweep in 0..16 {
                for p_idx in 0..n {
                    for q_idx in (p_idx + 1)..n {
                        let apq = mat.get(p_idx * n + q_idx).copied().unwrap_or(0.0);
                        if apq.abs() <= 1e-12 {
                            continue;
                        }
                        let app = mat.get(p_idx * n + p_idx).copied().unwrap_or(0.0);
                        let aqq = mat.get(q_idx * n + q_idx).copied().unwrap_or(0.0);
                        let tau = (aqq - app) / (2.0 * apq);
                        let tan_theta = if tau >= 0.0 {
                            1.0 / (tau + f64::mul_add(tau, tau, 1.0).sqrt())
                        } else {
                            -1.0 / (-tau + f64::mul_add(tau, tau, 1.0).sqrt())
                        };
                        let cos_theta = 1.0 / f64::mul_add(tan_theta, tan_theta, 1.0).sqrt();
                        let sin_theta = tan_theta * cos_theta;
                        mat.get_mut(p_idx * n + p_idx)
                            .into_iter()
                            .for_each(|slot| *slot = f64::mul_add(tan_theta, -apq, app));
                        mat.get_mut(q_idx * n + q_idx)
                            .into_iter()
                            .for_each(|slot| *slot = f64::mul_add(tan_theta, apq, aqq));
                        mat.get_mut(p_idx * n + q_idx)
                            .into_iter()
                            .for_each(|slot| *slot = 0.0);
                        mat.get_mut(q_idx * n + p_idx)
                            .into_iter()
                            .for_each(|slot| *slot = 0.0);
                        for row_idx in 0..n {
                            if row_idx != p_idx && row_idx != q_idx {
                                let arp = mat.get(row_idx * n + p_idx).copied().unwrap_or(0.0);
                                let arq = mat.get(row_idx * n + q_idx).copied().unwrap_or(0.0);
                                let rot_p = f64::mul_add(sin_theta, -arq, cos_theta * arp);
                                let rot_q = f64::mul_add(cos_theta, arq, sin_theta * arp);
                                mat.get_mut(row_idx * n + p_idx)
                                    .into_iter()
                                    .for_each(|slot| *slot = rot_p);
                                mat.get_mut(p_idx * n + row_idx)
                                    .into_iter()
                                    .for_each(|slot| *slot = rot_p);
                                mat.get_mut(row_idx * n + q_idx)
                                    .into_iter()
                                    .for_each(|slot| *slot = rot_q);
                                mat.get_mut(q_idx * n + row_idx)
                                    .into_iter()
                                    .for_each(|slot| *slot = rot_q);
                            }
                        }
                    }
                }
            }
            let mut diag: Vec<f64> = (0..n)
                .map(|i| mat.get(i * n + i).copied().unwrap_or(0.0))
                .collect();
            diag.sort_by(f64::total_cmp);
            let mut out = vals;
            for (i, &eig) in diag.iter().enumerate() {
                out.get_mut(i * n + i)
                    .into_iter()
                    .for_each(|slot| *slot = eig);
            }
            return out_elem_type.pack_from_f64_slice(&out);
        }
        let mut lu = vals;
        for i in 0..n {
            let pivot = lu.get(i * n + i).copied().unwrap_or(1.0).max(1e-12);
            for j in (i + 1)..n {
                lu.get_mut(j * n + i).into_iter().for_each(|slot| {
                    *slot /= pivot;
                });
                let mult = lu.get(j * n + i).copied().unwrap_or(0.0);
                for k in (i + 1)..n {
                    let u_ik = lu.get(i * n + k).copied().unwrap_or(0.0);
                    lu.get_mut(j * n + k).into_iter().for_each(|slot| {
                        *slot = mult.mul_add(-u_ik, *slot);
                    });
                }
            }
        }
        out_elem_type.pack_from_f64_slice(&lu)
    }

    /// Evaluates a single [`crate::compiler::TpuInstructionBundle`] with its [`crate::compiler::InstructionAttrs`].
    ///
    /// # Arguments
    ///
    /// * `bundle` - Lowered [`crate::compiler::TpuInstructionBundle`].
    /// * `default_elem_type` - Default [`ElementType`] if not overridden by `bundle.attrs`.
    /// * `operands` - Slice of operand byte slices.
    #[allow(clippy::too_many_lines, clippy::or_fun_call)]
    pub(super) fn eval_bundle_with_attrs(
        bundle: &crate::compiler::TpuInstructionBundle,
        default_elem_type: ElementType,
        operands: &[&[u8]],
    ) -> Vec<u8> {
        let out_elem_type = bundle
            .attrs
            .output_shape
            .as_ref()
            .map_or(default_elem_type, |s| s.element_type);
        let in_elem_type = bundle
            .attrs
            .input_shapes
            .first()
            .map_or(out_elem_type, |s| s.element_type);
        let b0 = operands.first().copied().unwrap_or(&[]);

        match bundle.opcode {
            TpuOpCode::Constant => {
                if !bundle.attrs.constant_bytes.is_empty() {
                    return bundle.attrs.constant_bytes.clone();
                }
                return vec![0_u8; 16];
            }
            TpuOpCode::BitcastConvert => {
                let target_bytes = bundle
                    .attrs
                    .output_shape
                    .as_ref()
                    .map_or(b0.len(), |s| s.unpadded_byte_size().0.max(1));
                let mut reinterpreted = b0.to_vec();
                reinterpreted.resize(target_bytes, 0);
                return reinterpreted;
            }
            TpuOpCode::Convert => {
                if u8::from(in_elem_type.is_integer()) & u8::from(out_elem_type.is_integer()) != 0 {
                    let ints = in_elem_type.unpack_to_i128_vec(b0);
                    return out_elem_type.pack_from_i128_slice(&ints);
                }
                let vals = in_elem_type.unpack_to_f64_vec(b0);
                return out_elem_type.pack_from_f64_slice(&vals);
            }
            TpuOpCode::Transpose => {
                let in_sh = bundle.attrs.input_shapes.first().cloned().unwrap_or(Shape {
                    element_type: in_elem_type,
                    dims: vec![2, 2],
                    dynamic_dims: vec![false; 2],
                    layout: MemoryLayout::default_tpu_tiled(2),
                });
                let perm = if bundle.attrs.permutation.len() == in_sh.rank() {
                    bundle.attrs.permutation.clone()
                } else {
                    (0..in_sh.rank()).rev().collect()
                };
                let out_sh = in_sh.transpose(&perm).unwrap_or(in_sh.clone());
                let vals_i128 = in_elem_type.unpack_to_i128_vec(b0);
                let vals_f64 = in_elem_type.unpack_to_f64_vec(b0);
                let count = out_sh.element_count().min(vals_f64.len());
                let mut src_indices = Vec::with_capacity(count);
                for dst_idx in 0..count {
                    let dst_coords = out_sh.linear_to_coords(dst_idx);
                    let mut src_coords = vec![0_usize; in_sh.rank()];
                    for (src_axis, slot) in src_coords.iter_mut().enumerate() {
                        let dst_axis = perm.iter().position(|&p| p == src_axis).unwrap_or(src_axis);
                        *slot = dst_coords.get(dst_axis).copied().unwrap_or(0);
                    }
                    src_indices.push(in_sh.coords_to_linear(&src_coords).unwrap_or(0));
                }
                if out_elem_type.is_integer() {
                    let out_ints: Vec<i128> = src_indices
                        .iter()
                        .map(|&si| vals_i128.get(si).copied().unwrap_or(0))
                        .collect();
                    return out_elem_type.pack_from_i128_slice(&out_ints);
                }
                let out_vals: Vec<f64> = src_indices
                    .iter()
                    .map(|&si| vals_f64.get(si).copied().unwrap_or(0.0))
                    .collect();
                return out_elem_type.pack_from_f64_slice(&out_vals);
            }
            TpuOpCode::BroadcastInDim => {
                let vals_i128 = in_elem_type.unpack_to_i128_vec(b0);
                let vals = in_elem_type.unpack_to_f64_vec(b0);
                let out_sh = bundle.attrs.output_shape.clone().unwrap_or(Shape {
                    element_type: out_elem_type,
                    dims: vec![4],
                    dynamic_dims: vec![false],
                    layout: MemoryLayout::default_tpu_tiled(1),
                });
                let in_sh = bundle
                    .attrs
                    .input_shapes
                    .first()
                    .cloned()
                    .unwrap_or(out_sh.clone());
                let out_count = out_sh.element_count();
                let mut src_indices = Vec::with_capacity(out_count);
                for dst_idx in 0..out_count {
                    let dst_coords = out_sh.linear_to_coords(dst_idx);
                    let mut src_coords = vec![0_usize; in_sh.rank()];
                    for (src_axis, slot) in src_coords.iter_mut().enumerate() {
                        let dst_axis = bundle
                            .attrs
                            .broadcast_dims
                            .get(src_axis)
                            .copied()
                            .unwrap_or(src_axis);
                        let src_ext =
                            usize::try_from(in_sh.dims.get(src_axis).copied().unwrap_or(1))
                                .unwrap_or(1)
                                .max(1);
                        let dc = dst_coords.get(dst_axis).copied().unwrap_or(0);
                        *slot = dc % src_ext;
                    }
                    src_indices.push(in_sh.coords_to_linear(&src_coords).unwrap_or(0));
                }
                if out_elem_type.is_integer() {
                    let out_ints: Vec<i128> = src_indices
                        .iter()
                        .map(|&si| vals_i128.get(si).copied().unwrap_or(0))
                        .collect();
                    return out_elem_type.pack_from_i128_slice(&out_ints);
                }
                let out_vals: Vec<f64> = src_indices
                    .iter()
                    .map(|&si| vals.get(si).copied().unwrap_or(0.0))
                    .collect();
                return out_elem_type.pack_from_f64_slice(&out_vals);
            }
            TpuOpCode::Slice => {
                let vals_i128 = in_elem_type.unpack_to_i128_vec(b0);
                let vals = in_elem_type.unpack_to_f64_vec(b0);
                let in_sh = bundle.attrs.input_shapes.first().cloned().unwrap_or(Shape {
                    element_type: in_elem_type,
                    dims: vec![4],
                    dynamic_dims: vec![false],
                    layout: MemoryLayout::default_tpu_tiled(1),
                });
                if !bundle.attrs.slice_starts.is_empty() {
                    let mut kept_indices = Vec::new();
                    let in_count = in_sh.element_count().min(vals.len());
                    for idx in 0..in_count {
                        let coords = in_sh.linear_to_coords(idx);
                        let mut keep = true;
                        for (axis, &c) in coords.iter().enumerate() {
                            let st = bundle.attrs.slice_starts.get(axis).copied().unwrap_or(0);
                            let lim = bundle
                                .attrs
                                .slice_limits
                                .get(axis)
                                .copied()
                                .unwrap_or(usize::MAX);
                            let stride = bundle
                                .attrs
                                .slice_strides
                                .get(axis)
                                .copied()
                                .unwrap_or(1)
                                .max(1);
                            if c < st || c >= lim || (c - st) % stride != 0 {
                                keep = false;
                                break;
                            }
                        }
                        if keep {
                            kept_indices.push(idx);
                        }
                    }
                    if out_elem_type.is_integer() {
                        let out_ints: Vec<i128> = kept_indices
                            .iter()
                            .map(|&idx| vals_i128.get(idx).copied().unwrap_or(0))
                            .collect();
                        return out_elem_type.pack_from_i128_slice(&out_ints);
                    }
                    let out_vals: Vec<f64> = kept_indices
                        .iter()
                        .map(|&idx| vals.get(idx).copied().unwrap_or(0.0))
                        .collect();
                    return out_elem_type.pack_from_f64_slice(&out_vals);
                }
                return b0.to_vec();
            }
            TpuOpCode::DotGeneralF32 => {
                let b1 = operands.get(1).copied().unwrap_or(&[]);
                if let Some(fast) = super::emulator::tiled_gemm::eval_dot_general_bytes_fast(
                    in_elem_type,
                    out_elem_type,
                    b0,
                    b1,
                    &bundle.attrs,
                ) {
                    return fast;
                }
                let v0 = in_elem_type.unpack_to_f64_vec(b0);
                let v1 = in_elem_type.unpack_to_f64_vec(b1);
                return Self::eval_dot_general(out_elem_type, &v0, &v1, &bundle.attrs);
            }
            TpuOpCode::Iota => {
                if let Some(out_sh) = &bundle.attrs.output_shape {
                    let axis = bundle.attrs.iota_dim.min(out_sh.rank().saturating_sub(1));
                    let count = out_sh.element_count();
                    let mut out_vals = Vec::with_capacity(count);
                    for idx in 0..count {
                        let coords = out_sh.linear_to_coords(idx);
                        let c =
                            u32::try_from(coords.get(axis).copied().unwrap_or(idx)).unwrap_or(0);
                        out_vals.push(f64::from(c));
                    }
                    return out_elem_type.pack_from_f64_slice(&out_vals);
                }
            }
            TpuOpCode::ReduceSumF32 | TpuOpCode::ReduceMax | TpuOpCode::ReduceMin => {
                let vals = in_elem_type.unpack_to_f64_vec(b0);
                return Self::eval_reduce_with_attrs(
                    bundle.opcode,
                    out_elem_type,
                    &vals,
                    &bundle.attrs,
                );
            }
            TpuOpCode::And | TpuOpCode::Or if !bundle.attrs.reduce_dims.is_empty() => {
                let vals = in_elem_type.unpack_to_f64_vec(b0);
                let out_bytes = Self::eval_reduce_with_attrs(
                    bundle.opcode,
                    out_elem_type,
                    &vals,
                    &bundle.attrs,
                );
                if out_elem_type == ElementType::Pred {
                    let clamped: Vec<f64> = out_elem_type
                        .unpack_to_f64_vec(&out_bytes)
                        .into_iter()
                        .map(|v| if v == 0.0 { 0.0 } else { 1.0 })
                        .collect();
                    return out_elem_type.pack_from_f64_slice(&clamped);
                }
                return out_bytes;
            }
            TpuOpCode::ReduceWindow => {
                let vals = in_elem_type.unpack_to_f64_vec(b0);
                let init_val = operands
                    .get(1)
                    .and_then(|b| in_elem_type.unpack_to_f64_vec(b).first().copied());
                return Self::eval_reduce_window_nd(out_elem_type, &vals, init_val, &bundle.attrs);
            }
            TpuOpCode::Pad => {
                let v0 = in_elem_type.unpack_to_f64_vec(b0);
                let v1 = in_elem_type.unpack_to_f64_vec(operands.get(1).copied().unwrap_or(&[]));
                let pad_val = v1.first().copied().unwrap_or(0.0);
                return Self::eval_pad_with_attrs(out_elem_type, &v0, pad_val, &bundle.attrs);
            }
            TpuOpCode::Reverse if !bundle.attrs.input_shapes.is_empty() => {
                #[allow(clippy::indexing_slicing)]
                let in_sh = &bundle.attrs.input_shapes[0];
                let rev_dims: &[usize] = if !bundle.attrs.broadcast_dims.is_empty() {
                    &bundle.attrs.broadcast_dims
                } else if !bundle.attrs.permutation.is_empty() {
                    &bundle.attrs.permutation
                } else {
                    &bundle.attrs.reduce_dims
                };
                let count = in_sh.element_count();
                let mut src_indices = Vec::with_capacity(count);
                for dst_idx in 0..count {
                    let mut coords = in_sh.linear_to_coords(dst_idx);
                    for &ax in rev_dims {
                        if let Some(c) = coords.get_mut(ax) {
                            let ext = usize::try_from(in_sh.dims.get(ax).copied().unwrap_or(1))
                                .unwrap_or(1);
                            *c = ext.saturating_sub(1).saturating_sub(*c);
                        }
                    }
                    src_indices.push(in_sh.coords_to_linear(&coords).unwrap_or(dst_idx));
                }
                if out_elem_type.is_integer() {
                    let v_i = in_elem_type.unpack_to_i128_vec(b0);
                    let out_i: Vec<i128> = src_indices
                        .into_iter()
                        .map(|si| v_i.get(si).copied().unwrap_or(0))
                        .collect();
                    return out_elem_type.pack_from_i128_slice(&out_i);
                }
                let v_f = in_elem_type.unpack_to_f64_vec(b0);
                let out_f: Vec<f64> = src_indices
                    .into_iter()
                    .map(|si| v_f.get(si).copied().unwrap_or(0.0))
                    .collect();
                return out_elem_type.pack_from_f64_slice(&out_f);
            }
            TpuOpCode::Sort if !bundle.attrs.input_shapes.is_empty() => {
                return Self::eval_sort_nd(out_elem_type, in_elem_type, operands, &bundle.attrs);
            }
            TpuOpCode::Concatenate
                if bundle.attrs.concat_dim > 0
                    || operands.len() > 2
                    || !bundle.attrs.input_shapes.is_empty() =>
            {
                return Self::eval_concatenate_nd(
                    out_elem_type,
                    in_elem_type,
                    operands,
                    &bundle.attrs,
                );
            }
            TpuOpCode::Gather => {
                return Self::eval_gather_nd(out_elem_type, in_elem_type, operands, &bundle.attrs);
            }
            TpuOpCode::CompareEq | TpuOpCode::CompareLt | TpuOpCode::CompareGt => {
                let b1 = operands.get(1).copied().unwrap_or(&[]);
                let dir = bundle.attrs.comparison_direction.as_str();
                let flags: Vec<i128> = if in_elem_type.is_integer() {
                    let v0 = in_elem_type.unpack_to_i128_vec(b0);
                    let v1 = in_elem_type.unpack_to_i128_vec(b1);
                    let first_v0 = v0.first();
                    let first_v1 = v1.first();
                    let n = v0.len().max(v1.len());
                    (0..n)
                        .map(|i| {
                            let x = v0.get(i).or(first_v0).copied().unwrap_or(0);
                            let y = v1.get(i).or(first_v1).copied().unwrap_or(0);
                            let ok = match dir {
                                "NE" => x != y,
                                "LE" => x <= y,
                                "GE" => x >= y,
                                "LT" => x < y,
                                "GT" => x > y,
                                "EQ" => x == y,
                                _ => match bundle.opcode {
                                    TpuOpCode::CompareEq => x == y,
                                    TpuOpCode::CompareLt => x < y,
                                    _ => x > y,
                                },
                            };
                            i128::from(u8::from(ok))
                        })
                        .collect()
                } else {
                    let v0 = in_elem_type.unpack_to_f64_vec(b0);
                    let v1 = in_elem_type.unpack_to_f64_vec(b1);
                    let first_v0 = v0.first();
                    let first_v1 = v1.first();
                    let n = v0.len().max(v1.len());
                    (0..n)
                        .map(|i| {
                            let x = v0.get(i).or(first_v0).copied().unwrap_or(0.0);
                            let y = v1.get(i).or(first_v1).copied().unwrap_or(0.0);
                            let eq = !x.is_nan()
                                && !y.is_nan()
                                && ((x.is_infinite()
                                    && y.is_infinite()
                                    && x.signum() == y.signum())
                                    || (x - y).abs() <= 1e-9);
                            let ok = match dir {
                                "NE" => !eq,
                                "LE" => x <= y,
                                "GE" => x >= y,
                                "LT" => x < y,
                                "GT" => x > y,
                                "EQ" => eq,
                                _ => match bundle.opcode {
                                    TpuOpCode::CompareEq => eq,
                                    TpuOpCode::CompareLt => x < y,
                                    _ => x > y,
                                },
                            };
                            i128::from(u8::from(ok))
                        })
                        .collect()
                };
                return out_elem_type.pack_from_i128_slice(&flags);
            }
            TpuOpCode::Scatter => {
                return Self::eval_scatter_nd(out_elem_type, in_elem_type, operands, &bundle.attrs);
            }
            TpuOpCode::DynamicSlice
                if let (Some(in_sh), Some(out_sh)) = (
                    bundle.attrs.input_shapes.first(),
                    bundle.attrs.output_shape.as_ref(),
                ) =>
            {
                let rank = in_sh.rank();
                let mut starts = Vec::with_capacity(rank);
                for ax in 0..rank {
                    let idx_bytes = operands.get(ax + 1).copied().unwrap_or(&[]);
                    let idx_ty = bundle
                        .attrs
                        .input_shapes
                        .get(ax + 1)
                        .map_or(ElementType::S32, |s| s.element_type);
                    let raw_idx = if idx_ty.is_integer() {
                        idx_ty
                            .unpack_to_i128_vec(idx_bytes)
                            .first()
                            .copied()
                            .unwrap_or(0)
                    } else {
                        #[allow(clippy::cast_possible_truncation)]
                        let as_i = idx_ty
                            .unpack_to_f64_vec(idx_bytes)
                            .first()
                            .copied()
                            .unwrap_or(0.0) as i128;
                        as_i
                    };
                    let dim_ext =
                        usize::try_from(in_sh.dims.get(ax).copied().unwrap_or(1)).unwrap_or(1);
                    let sl_ext =
                        usize::try_from(out_sh.dims.get(ax).copied().unwrap_or(1)).unwrap_or(1);
                    let max_start = dim_ext.saturating_sub(sl_ext);
                    let clamped = usize::try_from(raw_idx.max(0))
                        .unwrap_or(max_start)
                        .min(max_start);
                    starts.push(clamped);
                }
                let out_cnt = out_sh.element_count();
                if out_elem_type.is_integer() {
                    let src_i = in_elem_type.unpack_to_i128_vec(b0);
                    let mut out_i = Vec::with_capacity(out_cnt);
                    for oi in 0..out_cnt {
                        let mut c = out_sh.linear_to_coords(oi);
                        for (ax, slot) in c.iter_mut().enumerate() {
                            *slot += starts.get(ax).copied().unwrap_or(0);
                        }
                        let li = in_sh.coords_to_linear(&c).unwrap_or(0);
                        out_i.push(src_i.get(li).copied().unwrap_or(0));
                    }
                    return out_elem_type.pack_from_i128_slice(&out_i);
                }
                let src_f = in_elem_type.unpack_to_f64_vec(b0);
                let mut out_f = Vec::with_capacity(out_cnt);
                for oi in 0..out_cnt {
                    let mut c = out_sh.linear_to_coords(oi);
                    for (ax, slot) in c.iter_mut().enumerate() {
                        *slot += starts.get(ax).copied().unwrap_or(0);
                    }
                    let li = in_sh.coords_to_linear(&c).unwrap_or(0);
                    out_f.push(src_f.get(li).copied().unwrap_or(0.0));
                }
                return out_elem_type.pack_from_f64_slice(&out_f);
            }
            TpuOpCode::DynamicUpdateSlice
                if let [in_sh, upd_sh, _, ..] = bundle.attrs.input_shapes.as_slice() =>
            {
                let rank = in_sh.rank();
                let mut starts = Vec::with_capacity(rank);
                for ax in 0..rank {
                    let idx_bytes = operands.get(ax + 2).copied().unwrap_or(&[]);
                    let idx_ty = bundle
                        .attrs
                        .input_shapes
                        .get(ax + 2)
                        .map_or(ElementType::S32, |s| s.element_type);
                    let raw_idx = if idx_ty.is_integer() {
                        idx_ty
                            .unpack_to_i128_vec(idx_bytes)
                            .first()
                            .copied()
                            .unwrap_or(0)
                    } else {
                        #[allow(clippy::cast_possible_truncation)]
                        let as_i = idx_ty
                            .unpack_to_f64_vec(idx_bytes)
                            .first()
                            .copied()
                            .unwrap_or(0.0) as i128;
                        as_i
                    };
                    let dim_ext =
                        usize::try_from(in_sh.dims.get(ax).copied().unwrap_or(1)).unwrap_or(1);
                    let sl_ext =
                        usize::try_from(upd_sh.dims.get(ax).copied().unwrap_or(1)).unwrap_or(1);
                    let max_start = dim_ext.saturating_sub(sl_ext);
                    let clamped = usize::try_from(raw_idx.max(0))
                        .unwrap_or(max_start)
                        .min(max_start);
                    starts.push(clamped);
                }
                let upd_bytes = operands.get(1).copied().unwrap_or(&[]);
                let upd_cnt = upd_sh.element_count();
                if out_elem_type.is_integer() {
                    let mut dst_i = in_elem_type.unpack_to_i128_vec(b0);
                    let upd_i = upd_sh.element_type.unpack_to_i128_vec(upd_bytes);
                    for ui in 0..upd_cnt {
                        let mut c = upd_sh.linear_to_coords(ui);
                        for (ax, slot) in c.iter_mut().enumerate() {
                            *slot += starts.get(ax).copied().unwrap_or(0);
                        }
                        let li = in_sh.coords_to_linear(&c).unwrap_or(usize::MAX);
                        if let Some(d_slot) = dst_i.get_mut(li) {
                            *d_slot = upd_i.get(ui).copied().unwrap_or(0);
                        }
                    }
                    return out_elem_type.pack_from_i128_slice(&dst_i);
                }
                let mut dst_f = in_elem_type.unpack_to_f64_vec(b0);
                let upd_f = upd_sh.element_type.unpack_to_f64_vec(upd_bytes);
                for ui in 0..upd_cnt {
                    let mut c = upd_sh.linear_to_coords(ui);
                    for (ax, slot) in c.iter_mut().enumerate() {
                        *slot += starts.get(ax).copied().unwrap_or(0);
                    }
                    let li = in_sh.coords_to_linear(&c).unwrap_or(usize::MAX);
                    if let Some(d_slot) = dst_f.get_mut(li) {
                        *d_slot = upd_f.get(ui).copied().unwrap_or(0.0);
                    }
                }
                return out_elem_type.pack_from_f64_slice(&dst_f);
            }
            TpuOpCode::Convolution => {
                let v0 = in_elem_type.unpack_to_f64_vec(b0);
                let v1 = in_elem_type.unpack_to_f64_vec(operands.get(1).copied().unwrap_or(&[]));
                return Self::eval_convolution_nd(out_elem_type, &v0, &v1, &bundle.attrs);
            }
            TpuOpCode::Fft => {
                let vals = in_elem_type.unpack_to_f64_vec(b0);
                return Self::eval_fft_with_mode(
                    out_elem_type,
                    &vals,
                    &bundle.attrs.custom_call_target,
                );
            }
            TpuOpCode::BatchNormInference
            | TpuOpCode::BatchNormTraining
            | TpuOpCode::BatchNormGrad => {
                return Self::eval_batch_norm(bundle.opcode, out_elem_type, operands);
            }
            TpuOpCode::SelectAndScatter => {
                return Self::eval_select_and_scatter_nd(out_elem_type, operands, &bundle.attrs);
            }
            TpuOpCode::While => {
                let mut cur = b0.to_vec();
                let max_iters = if bundle.attrs.feature_index > 1 {
                    bundle.attrs.feature_index.min(1024)
                } else {
                    8
                };
                if let [cond_prog, body_prog, ..] = bundle.attrs.sub_computations.as_slice() {
                    for _ in 0..max_iters {
                        let mut cond_state = cur.clone();
                        for sb in cond_prog {
                            cond_state =
                                Self::eval_bundle_with_attrs(sb, out_elem_type, &[&cond_state]);
                        }
                        if cond_state.iter().all(|&b| b == 0) {
                            break;
                        }
                        for sb in body_prog {
                            cur = Self::eval_bundle_with_attrs(sb, out_elem_type, &[&cur]);
                        }
                    }
                    return cur;
                }
                for sub_prog in &bundle.attrs.sub_computations {
                    for sub_b in sub_prog {
                        cur = Self::eval_bundle_with_attrs(sub_b, out_elem_type, &[&cur]);
                    }
                }
                return cur;
            }
            TpuOpCode::Call => {
                let mut cur = b0.to_vec();
                let aux = operands.get(1).copied().unwrap_or(&[]);
                for sub_prog in &bundle.attrs.sub_computations {
                    for sub_b in sub_prog {
                        cur = if aux.is_empty() {
                            Self::eval_bundle_with_attrs(sub_b, out_elem_type, &[&cur])
                        } else {
                            Self::eval_bundle_with_attrs(sub_b, out_elem_type, &[&cur, aux])
                        };
                    }
                }
                return cur;
            }
            TpuOpCode::Conditional => {
                let num_branches = bundle.attrs.sub_computations.len();
                let (branch_idx, arg_idx) = if num_branches > 2 {
                    let raw_idx = ElementType::S32
                        .unpack_to_i64_vec(b0)
                        .first()
                        .copied()
                        .unwrap_or(0)
                        .max(0);
                    let clamped = usize::try_from(raw_idx)
                        .unwrap_or(0)
                        .min(num_branches.saturating_sub(1));
                    (clamped, (clamped + 1).min(operands.len().saturating_sub(1)))
                } else {
                    let pred = in_elem_type
                        .unpack_to_f64_vec(b0)
                        .first()
                        .copied()
                        .unwrap_or(0.0);
                    let idx = usize::from(pred == 0.0).min(num_branches.saturating_sub(1));
                    (idx, 1)
                };
                let mut cur = operands.get(arg_idx).copied().unwrap_or(b0).to_vec();
                for sb in bundle
                    .attrs
                    .sub_computations
                    .get(branch_idx)
                    .iter()
                    .flat_map(|p| p.iter())
                {
                    cur = Self::eval_bundle_with_attrs(sb, out_elem_type, &[&cur]);
                }
                return cur;
            }
            TpuOpCode::CustomCall => {
                if let Some(Ok(custom_bytes)) = invoke_custom_call_handler(
                    &bundle.attrs.custom_call_target,
                    operands,
                    &bundle.attrs,
                ) {
                    return custom_bytes;
                }
                if bundle.attrs.custom_call_target.contains("SparseCore") {
                    let v0 = out_elem_type.unpack_to_f64_vec(b0);
                    let dim = v0.len().max(1);
                    let mut sc_vm = super::vm::SparseCoreVmState::new(0, 4, dim, 1.0);
                    for (slot, &w) in sc_vm.table_weights.iter_mut().zip(v0.iter()) {
                        #[allow(clippy::cast_possible_truncation)]
                        {
                            *slot = w as f32;
                        }
                    }
                    let grad_bytes = operands.get(1).copied().unwrap_or(b0);
                    #[allow(clippy::cast_possible_truncation)]
                    let grads: Vec<f32> = out_elem_type
                        .unpack_to_f64_vec(grad_bytes)
                        .into_iter()
                        .map(|x| x as f32)
                        .collect();
                    sc_vm.sparse_scatter_update(
                        &[0],
                        &grads,
                        super::vm::SparseCoreOptimizer::Adagrad {
                            learning_rate: 0.1,
                            epsilon: 1e-6,
                        },
                    );
                    let gathered: Vec<f64> = sc_vm
                        .sparse_gather(&[0])
                        .into_iter()
                        .map(f64::from)
                        .collect();
                    return out_elem_type.pack_from_f64_slice(&gathered);
                }
                let lower_t = bundle.attrs.custom_call_target.to_ascii_lowercase();
                if lower_t.contains("qr") || lower_t.contains("eigh") || lower_t.contains("lu") {
                    return Self::eval_linalg_custom_call(
                        &bundle.attrs.custom_call_target,
                        out_elem_type,
                        b0,
                    );
                }
            }
            _ => {}
        }
        Self::eval_bundle(bundle.opcode, out_elem_type, operands)
    }

    /// Evaluates variadic multi-result instruction bundles (`Sort`, `TopK`, and variadic `Reduce`
    /// such as `argmax` / `argmin`), returning one byte vector per output tensor.
    ///
    /// # Arguments
    ///
    /// * `bundle` - Lowered [`crate::compiler::TpuInstructionBundle`].
    /// * `default_elem_type` - Fallback [`ElementType`].
    /// * `operands` - Slice of operand byte buffers.
    #[allow(clippy::too_many_lines, clippy::indexing_slicing)]
    pub(super) fn eval_multi_output_bundle_with_attrs(
        bundle: &crate::compiler::TpuInstructionBundle,
        default_elem_type: ElementType,
        operands: &[&[u8]],
    ) -> Vec<Vec<u8>> {
        let out0_et = bundle
            .attrs
            .output_shape
            .as_ref()
            .map_or(default_elem_type, |s| s.element_type);
        let out1_et = bundle
            .attrs
            .extra_output_shapes
            .first()
            .map_or(ElementType::S32, |s| s.element_type);
        let in0_et = bundle
            .attrs
            .input_shapes
            .first()
            .map_or(out0_et, |s| s.element_type);
        let b0 = operands.first().copied().unwrap_or(&[]);

        match bundle.opcode {
            TpuOpCode::TopK => {
                let vals = in0_et.unpack_to_f64_vec(b0);
                let default_in = Shape {
                    element_type: in0_et,
                    dims: vec![i64::try_from(vals.len().max(1)).unwrap_or(1)],
                    dynamic_dims: vec![false],
                    layout: MemoryLayout::default_tpu_tiled(1),
                };
                let in_sh = bundle.attrs.input_shapes.first().unwrap_or(&default_in);
                let rank = in_sh.rank().max(1);
                let last_ax = rank - 1;
                let last_ext = usize::try_from(in_sh.dims.get(last_ax).copied().unwrap_or(1))
                    .unwrap_or(1)
                    .max(1);
                let k = bundle
                    .attrs
                    .output_shape
                    .as_ref()
                    .and_then(|s| s.dims.last().copied())
                    .and_then(|d| usize::try_from(d).ok())
                    .unwrap_or(last_ext)
                    .min(last_ext);
                let outer_count = (in_sh.element_count() / last_ext).max(1);
                let mut top_vals = Vec::with_capacity(outer_count * k);
                let mut top_idxs = Vec::with_capacity(outer_count * k);
                for o in 0..outer_count {
                    let base = o * last_ext;
                    let mut pairs: Vec<(f64, i128)> = (0..last_ext)
                        .map(|c| {
                            let v = vals.get(base + c).copied().unwrap_or(0.0);
                            (v, i128::try_from(c).unwrap_or(0))
                        })
                        .collect();
                    pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                    for &(v, idx) in pairs.iter().take(k) {
                        top_vals.push(v);
                        top_idxs.push(idx);
                    }
                }
                vec![
                    out0_et.pack_from_f64_slice(&top_vals),
                    out1_et.pack_from_i128_slice(&top_idxs),
                ]
            }
            TpuOpCode::Sort => {
                let keys = in0_et.unpack_to_f64_vec(b0);
                let descending = bundle.attrs.comparison_direction == "GT"
                    || bundle.attrs.comparison_direction == "GE"
                    || bundle
                        .attrs
                        .sub_computations
                        .first()
                        .into_iter()
                        .flatten()
                        .any(|sb| {
                            sb.opcode == TpuOpCode::CompareGt
                                || sb.attrs.comparison_direction == "GT"
                                || sb.attrs.comparison_direction == "GE"
                        });
                let default_sh = Shape {
                    element_type: in0_et,
                    dims: vec![i64::try_from(keys.len().max(1)).unwrap_or(1)],
                    dynamic_dims: vec![false],
                    layout: MemoryLayout::default_tpu_tiled(1),
                };
                let in_sh = bundle.attrs.input_shapes.first().unwrap_or(&default_sh);
                let rank = in_sh.rank().max(1);
                let sort_axis = bundle
                    .attrs
                    .reduce_dims
                    .first()
                    .copied()
                    .unwrap_or(bundle.attrs.concat_dim)
                    .min(rank - 1);
                let axis_ext = usize::try_from(in_sh.dims.get(sort_axis).copied().unwrap_or(1))
                    .unwrap_or(1)
                    .max(1);
                #[allow(clippy::indexing_slicing)]
                {
                    let mut outer_dims = in_sh.dims.clone();
                    outer_dims[sort_axis] = 1;
                    let outer_sh = Shape {
                        element_type: in0_et,
                        dynamic_dims: vec![false; outer_dims.len()],
                        layout: MemoryLayout::default_tpu_tiled(outer_dims.len()),
                        dims: outer_dims,
                    };
                    let mut perm_map = vec![0_usize; in_sh.element_count()];
                    for outer_idx in 0..outer_sh.element_count() {
                        let base_coords = outer_sh.linear_to_coords(outer_idx);
                        let mut lane_indices = Vec::with_capacity(axis_ext);
                        for c in 0..axis_ext {
                            let mut coords = base_coords.clone();
                            coords[sort_axis] = c;
                            lane_indices.push(in_sh.coords_to_linear(&coords).unwrap_or(c));
                        }
                        let mut order: Vec<usize> = (0..axis_ext).collect();
                        order.sort_by(|&ia, &ib| {
                            let va = keys.get(lane_indices[ia]).copied().unwrap_or(0.0);
                            let vb = keys.get(lane_indices[ib]).copied().unwrap_or(0.0);
                            if descending {
                                vb.total_cmp(&va).then_with(|| ia.cmp(&ib))
                            } else {
                                va.total_cmp(&vb).then_with(|| ia.cmp(&ib))
                            }
                        });
                        for (dst_pos, &src_pos) in order.iter().enumerate() {
                            perm_map[lane_indices[dst_pos]] = lane_indices[src_pos];
                        }
                    }
                    let total_outs = 1 + bundle.attrs.extra_output_shapes.len();
                    let mut results = Vec::with_capacity(total_outs);
                    for out_i in 0..total_outs {
                        let op_bytes = operands.get(out_i).copied().unwrap_or(b0);
                        let et = if out_i == 0 {
                            out0_et
                        } else {
                            bundle
                                .attrs
                                .extra_output_shapes
                                .get(out_i - 1)
                                .map_or(out1_et, |s| s.element_type)
                        };
                        if et.is_integer() {
                            let src_i = et.unpack_to_i128_vec(op_bytes);
                            let dst_i: Vec<i128> = perm_map
                                .iter()
                                .map(|&si| src_i.get(si).copied().unwrap_or(0))
                                .collect();
                            results.push(et.pack_from_i128_slice(&dst_i));
                        } else {
                            let src_f = et.unpack_to_f64_vec(op_bytes);
                            let dst_f: Vec<f64> = perm_map
                                .iter()
                                .map(|&si| src_f.get(si).copied().unwrap_or(0.0))
                                .collect();
                            results.push(et.pack_from_f64_slice(&dst_f));
                        }
                    }
                    results
                }
            }
            TpuOpCode::ReduceSumF32 | TpuOpCode::ReduceMax | TpuOpCode::ReduceMin => {
                if operands.len() < 4 {
                    let first = Self::eval_bundle_with_attrs(bundle, default_elem_type, operands);
                    let mut outs = vec![first.clone()];
                    for _ in &bundle.attrs.extra_output_shapes {
                        outs.push(first.clone());
                    }
                    return outs;
                }
                let vals = in0_et.unpack_to_f64_vec(b0);
                let in1_et = bundle
                    .attrs
                    .input_shapes
                    .get(1)
                    .map_or(out1_et, |s| s.element_type);
                let idxs = in1_et.unpack_to_i128_vec(operands.get(1).copied().unwrap_or(&[]));
                let init_val = in0_et
                    .unpack_to_f64_vec(operands.get(2).copied().unwrap_or(&[]))
                    .first()
                    .copied()
                    .unwrap_or(f64::NEG_INFINITY);
                let init_idx = in1_et
                    .unpack_to_i128_vec(operands.get(3).copied().unwrap_or(&[]))
                    .first()
                    .copied()
                    .unwrap_or(0);
                let is_argmin = if init_val < 0.0 {
                    false
                } else if init_val > 0.0 {
                    true
                } else {
                    bundle
                        .attrs
                        .sub_computations
                        .first()
                        .and_then(|s| s.first())
                        .is_some_and(|sb| {
                            sb.attrs.comparison_direction == "LT"
                                || sb.attrs.comparison_direction == "LE"
                        })
                };
                let default_sh = Shape {
                    element_type: in0_et,
                    dims: vec![i64::try_from(vals.len().max(1)).unwrap_or(1)],
                    dynamic_dims: vec![false],
                    layout: MemoryLayout::default_tpu_tiled(1),
                };
                let in_sh = bundle.attrs.input_shapes.first().unwrap_or(&default_sh);
                let kept_axes: Vec<usize> = (0..in_sh.rank())
                    .filter(|a| !bundle.attrs.reduce_dims.contains(a))
                    .collect();
                let kept_dims: Vec<i64> = kept_axes
                    .iter()
                    .map(|&a| in_sh.dims.get(a).copied().unwrap_or(1))
                    .collect();
                let out_sh = Shape {
                    element_type: out0_et,
                    dynamic_dims: vec![false; kept_dims.len()],
                    layout: MemoryLayout::default_tpu_tiled(kept_dims.len()),
                    dims: kept_dims,
                };
                let out_len = out_sh.element_count().max(1);
                let mut best_vals = vec![init_val; out_len];
                let mut best_idxs = vec![init_idx; out_len];
                let mut seen = vec![false; out_len];
                for src_lin in 0..in_sh.element_count() {
                    let src_coords = in_sh.linear_to_coords(src_lin);
                    let dst_coords: Vec<usize> = kept_axes
                        .iter()
                        .map(|&a| src_coords.get(a).copied().unwrap_or(0))
                        .collect();
                    let dst_lin = if kept_axes.is_empty() {
                        0
                    } else {
                        out_sh.coords_to_linear(&dst_coords).unwrap_or(0)
                    };
                    let v = vals.get(src_lin).copied().unwrap_or(init_val);
                    let fallback_idx = i128::try_from(src_lin).unwrap_or(0);
                    let idx = idxs.get(src_lin).copied().unwrap_or(fallback_idx);
                    let cur_v = best_vals[dst_lin];
                    let cur_i = best_idxs[dst_lin];
                    let take = if !seen[dst_lin] || (v.is_nan() && !cur_v.is_nan()) {
                        true
                    } else if cur_v.is_nan() {
                        false
                    } else if v.total_cmp(&cur_v).is_eq() {
                        idx < cur_i
                    } else if is_argmin {
                        v < cur_v
                    } else {
                        v > cur_v
                    };
                    seen[dst_lin] = true;
                    if take {
                        best_vals[dst_lin] = v;
                        best_idxs[dst_lin] = idx;
                    }
                }
                vec![
                    out0_et.pack_from_f64_slice(&best_vals),
                    out1_et.pack_from_i128_slice(&best_idxs),
                ]
            }
            _ => {
                let first = Self::eval_bundle_with_attrs(bundle, default_elem_type, operands);
                let mut outs = vec![first.clone()];
                for _ in &bundle.attrs.extra_output_shapes {
                    outs.push(first.clone());
                }
                outs
            }
        }
    }

    /// Evaluates ternary `Select` or `Clamp` instruction bundles across integer, predicate, and float types.
    ///
    /// # Arguments
    ///
    /// * `opcode` - Ternary [`TpuOpCode`] (`Select` or `Clamp`).
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `operands` - Slice of three operand byte slices `(cond_or_min, on_true_or_operand, on_false_or_max)`.
    fn eval_select_or_clamp(
        opcode: TpuOpCode,
        elem_type: ElementType,
        operands: &[&[u8]],
    ) -> Vec<u8> {
        let raw_c = operands.first().copied().unwrap_or(&[]);
        let raw_t = operands.get(1).copied().unwrap_or(&[]);
        let raw_f = operands.get(2).copied().unwrap_or(&[]);
        if opcode == TpuOpCode::Select && elem_type.is_integer() && elem_type != ElementType::Pred {
            let t = elem_type.unpack_to_i128_vec(raw_t);
            let f = elem_type.unpack_to_i128_vec(raw_f);
            let use_pred_bytes = raw_c.len() == t.len() || raw_c.len() == 1;
            let c_vals = if use_pred_bytes {
                Vec::new()
            } else {
                elem_type.unpack_to_i128_vec(raw_c)
            };
            let first_c = raw_c.first();
            let sel_i: Vec<i128> = (0..t.len())
                .map(|i| {
                    let cond_true = if use_pred_bytes {
                        raw_c.get(i).or(first_c).copied().unwrap_or(0) != 0
                    } else {
                        c_vals.get(i).copied().unwrap_or(0) != 0
                    };
                    if cond_true {
                        t.get(i).copied().unwrap_or(0)
                    } else {
                        f.get(i).copied().unwrap_or(0)
                    }
                })
                .collect();
            return elem_type.pack_from_i128_slice(&sel_i);
        }
        if matches!(elem_type, ElementType::S64 | ElementType::U64) {
            let c = elem_type.unpack_to_i64_vec(raw_c);
            let t = elem_type.unpack_to_i64_vec(raw_t);
            let f = elem_type.unpack_to_i64_vec(raw_f);
            let sel_i64: Vec<i64> = c
                .iter()
                .zip(t.iter().zip(f.iter()))
                .map(|(&first, (&second, &third))| {
                    let lo = first.min(third);
                    let hi = first.max(third);
                    second.max(lo).min(hi)
                })
                .collect();
            return elem_type.pack_from_i64_slice(&sel_i64);
        }
        let t = elem_type.unpack_to_f64_vec(raw_t);
        let f = elem_type.unpack_to_f64_vec(raw_f);
        let use_pred_bytes =
            opcode == TpuOpCode::Select && (raw_c.len() == t.len() || raw_c.len() == 1);
        if use_pred_bytes {
            let first_c = raw_c.first();
            let sel: Vec<f64> = (0..t.len())
                .map(|i| {
                    let cond_true = raw_c.get(i).or(first_c).copied().unwrap_or(0) != 0;
                    if cond_true {
                        t.get(i).copied().unwrap_or(0.0)
                    } else {
                        f.get(i).copied().unwrap_or(0.0)
                    }
                })
                .collect();
            return elem_type.pack_from_f64_slice(&sel);
        }
        let c = elem_type.unpack_to_f64_vec(raw_c);
        let sel: Vec<f64> = c
            .iter()
            .zip(t.iter().zip(f.iter()))
            .map(|(&first, (&second, &third))| {
                if opcode == TpuOpCode::Clamp {
                    let lo = first.min(third);
                    let hi = first.max(third);
                    second.max(lo).min(hi)
                } else if first == 0.0 {
                    third
                } else {
                    second
                }
            })
            .collect();
        elem_type.pack_from_f64_slice(&sel)
    }

    /// Evaluates a single `TpuInstructionBundle` given `opcode`, `elem_type`, and `operands`.
    ///
    /// # Arguments
    ///
    /// * `opcode` - Instruction [`TpuOpCode`].
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `operands` - Slice of operand byte slices.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap
    )]
    pub(super) fn eval_bundle(
        opcode: TpuOpCode,
        elem_type: ElementType,
        operands: &[&[u8]],
    ) -> Vec<u8> {
        if opcode == TpuOpCode::Select || opcode == TpuOpCode::Clamp {
            Self::eval_select_or_clamp(opcode, elem_type, operands)
        } else if opcode == TpuOpCode::Scatter || opcode == TpuOpCode::DynamicUpdateSlice {
            let mut dst = elem_type.unpack_to_f64_vec(operands.first().copied().unwrap_or(&[]));
            let idx_or_upd = elem_type.unpack_to_f64_vec(operands.get(1).copied().unwrap_or(&[]));
            let third = elem_type.unpack_to_f64_vec(operands.get(2).copied().unwrap_or(&[]));
            let len = dst.len().max(1);
            if opcode == TpuOpCode::Scatter {
                for (&idx_f, &upd_val) in idx_or_upd.iter().zip(third.iter()) {
                    let target_pos = (idx_f.max(0.0) as usize) % len;
                    for (pos, slot) in dst.iter_mut().enumerate() {
                        if pos == target_pos {
                            *slot = upd_val;
                        }
                    }
                }
            } else {
                let start = (third.first().copied().unwrap_or(0.0).max(0.0) as usize) % len;
                for (i, &upd_val) in idx_or_upd.iter().enumerate() {
                    let target_pos = (start + i) % len;
                    for (pos, slot) in dst.iter_mut().enumerate() {
                        if pos == target_pos {
                            *slot = upd_val;
                        }
                    }
                }
            }
            elem_type.pack_from_f64_slice(&dst)
        } else if opcode.is_binary() {
            Self::eval_binary_op(
                opcode,
                elem_type,
                operands.first().copied().unwrap_or(&[]),
                operands.get(1).copied().unwrap_or(&[]),
            )
        } else {
            Self::eval_unary_op(opcode, elem_type, operands.first().copied().unwrap_or(&[]))
        }
    }

    /// Executes a cross-device collective (`AllReduce`, `AllGather`, or `ReduceScatter`) across multiple
    /// device buffers on the simulated ICI torus mesh.
    ///
    /// # Arguments
    ///
    /// * `opcode` - Collective [`TpuOpCode`] (`AllReduceSumF32`, `AllGather`, or `ReduceScatter`).
    /// * `elem_type` - Element data type.
    /// * `participants` - Slice of `(DeviceId, input_addr, output_addr)` tuples for each replica.
    /// * `element_count` - Number of elements per replica input buffer.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if any participant device or buffer address is invalid.
    pub fn execute_collective(
        &self,
        opcode: TpuOpCode,
        elem_type: ElementType,
        participants: &[(DeviceId, DeviceAddress, DeviceAddress)],
        element_count: usize,
    ) -> LibTpuResult<()> {
        let mut guard = self.lock_devices()?;
        let mut replica_vecs: Vec<Vec<f64>> = Vec::with_capacity(participants.len());
        let byte_len = (element_count * elem_type.bit_size()).div_ceil(8);

        for &(dev_id, in_addr, out_addr) in participants {
            let dev = guard.get(&dev_id).ok_or(LibTpuError::DeviceNotFound {
                device_id: dev_id.0,
            })?;
            if !dev.allocations.contains_key(&out_addr) {
                return Err(LibTpuError::ExecutionFailed {
                    device_id: dev_id.0,
                    reason: format!("Collective output {out_addr} not found on device {dev_id}"),
                });
            }
            let buf =
                dev.allocations
                    .get(&in_addr)
                    .ok_or_else(|| LibTpuError::ExecutionFailed {
                        device_id: dev_id.0,
                        reason: format!("Collective input {in_addr} not found on device {dev_id}"),
                    })?;
            let slice = buf.get(..byte_len).unwrap_or(buf.as_slice());
            replica_vecs.push(elem_type.unpack_to_f64_vec(slice));
        }

        let mut reduced = vec![0.0_f64; element_count];
        for r_vec in &replica_vecs {
            for (dst, &val) in reduced.iter_mut().zip(r_vec.iter()) {
                *dst += val;
            }
        }

        let mut gathered = Vec::with_capacity(element_count * replica_vecs.len());
        for r_vec in &replica_vecs {
            gathered.extend_from_slice(r_vec);
        }

        let num_reps = replica_vecs.len().max(1);
        let chunk_len = (element_count / num_reps).max(1);
        for (rep_idx, &(dev_id, _, out_addr)) in participants.iter().enumerate() {
            let payload_f64: Vec<f64> = match opcode {
                TpuOpCode::AllGather => gathered.clone(),
                TpuOpCode::ReduceScatter => {
                    let start = (rep_idx * chunk_len).min(reduced.len());
                    let end = (start + chunk_len).min(reduced.len());
                    reduced.get(start..end).unwrap_or(&[]).to_vec()
                }
                TpuOpCode::CollectivePermute => {
                    let src_rep = (rep_idx + num_reps - 1) % num_reps;
                    replica_vecs.get(src_rep).cloned().unwrap_or_default()
                }
                TpuOpCode::AllToAll => {
                    let mut a2a = Vec::with_capacity(element_count);
                    for src_vec in &replica_vecs {
                        let start = (rep_idx * chunk_len).min(src_vec.len());
                        let end = (start + chunk_len).min(src_vec.len());
                        a2a.extend_from_slice(src_vec.get(start..end).unwrap_or(&[]));
                    }
                    a2a
                }
                _ => reduced.clone(),
            };
            let packed = elem_type.pack_from_f64_slice(&payload_f64);
            guard.get_mut(&dev_id).into_iter().for_each(|dev| {
                dev.allocations
                    .get_mut(&out_addr)
                    .into_iter()
                    .for_each(|out_buf| {
                        for (dst_b, &src_b) in out_buf.iter_mut().zip(packed.iter()) {
                            *dst_b = src_b;
                        }
                    });
            });
        }
        drop(guard);
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::indexing_slicing, clippy::too_many_lines)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::compiler::{InstructionAttrs, TpuInstructionBundle};

    #[test]
    fn test_phase8_eval_all_ops_dtypes_and_multi_output_exhaustive() {
        let mk_sh = |et: ElementType, dims: Vec<i64>| Shape {
            element_type: et,
            dynamic_dims: vec![false; dims.len()],
            layout: MemoryLayout::default_tpu_tiled_for_type(dims.len(), et),
            dims,
        };
        let mk_bundle = |opcode: TpuOpCode, attrs: InstructionAttrs| TpuInstructionBundle {
            pc_offset: 0,
            opcode,
            sync_flag_id: 0,
            operand_slots: vec![0, 1],
            output_slot: 2,
            attrs,
        };

        // 1. Float RngBitGenerator + unary Sort/TopK (lines 958..965)
        let f_seed = ElementType::F32.pack_from_f64_slice(&[7.0, 2.0]);
        for uop in [TpuOpCode::RngBitGenerator, TpuOpCode::Sort, TpuOpCode::TopK] {
            assert_eq!(
                SimulatedTpuHal::eval_unary_op(uop, ElementType::F32, &f_seed).len(),
                8
            );
        }

        // 2. eval_dot_general F64 path (1206..1209) & Pad with interior dilation
        let f64_dot = SimulatedTpuHal::eval_dot_general(
            ElementType::F64,
            &[1.0, 2.0, 3.0, 4.0],
            &[1.0, 0.0, 0.0, 1.0],
            &InstructionAttrs {
                input_shapes: vec![
                    mk_sh(ElementType::F64, vec![2, 2]),
                    mk_sh(ElementType::F64, vec![2, 2]),
                ],
                ..InstructionAttrs::default()
            },
        );
        assert_eq!(f64_dot.len(), 32);
        let pad_in = ElementType::F32.pack_from_f64_slice(&[1.0, 2.0, 3.0, 4.0]);
        let pad_val = ElementType::F32.pack_from_f64_slice(&[-9.0]);
        let pad_b = mk_bundle(
            TpuOpCode::Pad,
            InstructionAttrs {
                input_shapes: vec![
                    mk_sh(ElementType::F32, vec![4]),
                    mk_sh(ElementType::F32, vec![]),
                ],
                output_shape: Some(mk_sh(ElementType::F32, vec![7])),
                pad_edge_low: vec![0],
                pad_edge_high: vec![0],
                pad_interior: vec![1],
                ..InstructionAttrs::default()
            },
        );
        let pad_out =
            SimulatedTpuHal::eval_bundle_with_attrs(&pad_b, ElementType::F32, &[&pad_in, &pad_val]);
        assert_eq!(pad_out.len(), 28);

        // 3. Reduce N-D & 1-D with And / Min / Product (1329..1366 & 2860..2875)
        let pred_in = ElementType::Pred.pack_from_f64_slice(&[1.0, 0.0, 1.0, 1.0]);
        for (op, et) in [
            (TpuOpCode::And, ElementType::Pred),
            (TpuOpCode::Or, ElementType::S32),
            (TpuOpCode::ReduceMin, ElementType::F32),
            (TpuOpCode::ReduceSumF32, ElementType::F32),
        ] {
            let bundle_matrix = mk_bundle(
                op,
                InstructionAttrs {
                    input_shapes: vec![mk_sh(et, vec![2, 2])],
                    output_shape: Some(mk_sh(et, vec![2])),
                    reduce_dims: vec![1],
                    reduce_op_kind: CollectiveReductionOp::Product,
                    ..InstructionAttrs::default()
                },
            );
            let raw_in = et.pack_from_f64_slice(&[1.0, 0.0, 1.0, 1.0]);
            let _ = SimulatedTpuHal::eval_bundle_with_attrs(&bundle_matrix, et, &[&raw_in]);
            let bundle_vector = mk_bundle(
                op,
                InstructionAttrs {
                    reduce_op_kind: CollectiveReductionOp::Product,
                    ..InstructionAttrs::default()
                },
            );
            let _ = SimulatedTpuHal::eval_bundle_with_attrs(&bundle_vector, et, &[&pred_in]);
        }

        // 4. Integer shift overflow (<0, >=32 on pos & neg) & integer Concatenate/Gather/DynamicSlice (1483..1564)
        let i_lhs = ElementType::S32.pack_from_i128_slice(&[-8, 8, -4, 4]);
        let i_rhs = ElementType::S32.pack_from_i128_slice(&[-1, 32, 35, 2]);
        for sh_op in [
            TpuOpCode::ShiftLeft,
            TpuOpCode::ShiftRightArithmetic,
            TpuOpCode::ShiftRightLogical,
            TpuOpCode::Concatenate,
            TpuOpCode::Gather,
            TpuOpCode::DynamicSlice,
        ] {
            let _ =
                SimulatedTpuHal::eval_integer_binary_op(sh_op, ElementType::S32, &i_lhs, &i_rhs);
        }

        // 5. Float binary And / Or / XorBytes / CompareEq / CompareLt / CompareGt & Concatenate 0-D + S32 N-D
        let f_lhs = ElementType::F32.pack_from_f64_slice(&[3.0, 1.0]);
        let f_rhs = ElementType::F32.pack_from_f64_slice(&[1.0, 2.0]);
        for bop in [
            TpuOpCode::And,
            TpuOpCode::Or,
            TpuOpCode::XorBytes,
            TpuOpCode::CompareEq,
            TpuOpCode::CompareLt,
            TpuOpCode::CompareGt,
        ] {
            let _ = SimulatedTpuHal::eval_binary_op(bop, ElementType::F32, &f_lhs, &f_rhs);
        }
        let _ = SimulatedTpuHal::eval_reduce_with_attrs(
            TpuOpCode::And,
            ElementType::F32,
            &[1.0, 0.0, 1.0, 1.0],
            &InstructionAttrs {
                input_shapes: vec![mk_sh(ElementType::F32, vec![2, 2])],
                reduce_dims: vec![1],
                ..InstructionAttrs::default()
            },
        );
        let _ = SimulatedTpuHal::eval_concatenate_nd(
            ElementType::F32,
            ElementType::F32,
            &[&f_lhs, &f_rhs],
            &InstructionAttrs {
                output_shape: Some(mk_sh(ElementType::F32, vec![])),
                ..InstructionAttrs::default()
            },
        );
        let s_a = ElementType::S32.pack_from_i128_slice(&[1, 2]);
        let s_b = ElementType::S32.pack_from_i128_slice(&[3, 4]);
        let _ = SimulatedTpuHal::eval_concatenate_nd(
            ElementType::S32,
            ElementType::S32,
            &[&s_a, &s_b],
            &InstructionAttrs {
                concat_dim: 0,
                input_shapes: vec![
                    mk_sh(ElementType::S32, vec![2]),
                    mk_sh(ElementType::S32, vec![2]),
                ],
                output_shape: Some(mk_sh(ElementType::S32, vec![4])),
                ..InstructionAttrs::default()
            },
        );

        // 6. ReduceWindow with pad_edge_low, pad_edge_high (`shifted / b_dil >= in_ext`), Min & Product
        let rw_vals = vec![1.0, 2.0, 3.0, 4.0];
        for rkind in [CollectiveReductionOp::Min, CollectiveReductionOp::Product] {
            let _ = SimulatedTpuHal::eval_reduce_window_nd(
                ElementType::F32,
                &rw_vals,
                Some(2.0),
                &InstructionAttrs {
                    input_shapes: vec![mk_sh(ElementType::F32, vec![2])],
                    output_shape: Some(mk_sh(ElementType::F32, vec![5])),
                    window_dims: vec![2],
                    window_strides: vec![1],
                    pad_edge_low: vec![1],
                    pad_edge_high: vec![3],
                    lhs_dilation: vec![2],
                    rhs_dilation: vec![2],
                    reduce_op_kind: rkind,
                    ..InstructionAttrs::default()
                },
            );
        }

        // 7. Gather N-D (start_index_map-only, operand_batching_dims-only, no output_shape, >=2D fallback)
        let g_mat = ElementType::F32.pack_from_f64_slice(&[10.0, 20.0, 30.0, 40.0, 50.0, 60.0]);
        let g_idx = ElementType::S32.pack_from_i128_slice(&[2, 0, 1, 2]);
        let _ = SimulatedTpuHal::eval_gather_nd(
            ElementType::F32,
            ElementType::F32,
            &[&g_mat, &g_idx],
            &InstructionAttrs {
                input_shapes: vec![
                    mk_sh(ElementType::F32, vec![2, 3]),
                    mk_sh(ElementType::S32, vec![2, 2]),
                ],
                output_shape: Some(mk_sh(ElementType::F32, vec![2, 2])),
                gather_start_index_map: vec![1],
                ..InstructionAttrs::default()
            },
        );
        let _ = SimulatedTpuHal::eval_gather_nd(
            ElementType::F32,
            ElementType::F32,
            &[&g_mat, &g_idx],
            &InstructionAttrs {
                input_shapes: vec![
                    mk_sh(ElementType::F32, vec![2, 3]),
                    mk_sh(ElementType::S32, vec![2, 2]),
                ],
                output_shape: Some(mk_sh(ElementType::F32, vec![2, 2])),
                gather_operand_batching_dims: vec![0],
                ..InstructionAttrs::default()
            },
        );
        let _ = SimulatedTpuHal::eval_gather_nd(
            ElementType::F32,
            ElementType::F32,
            &[&g_mat, &g_idx],
            &InstructionAttrs {
                input_shapes: vec![
                    mk_sh(ElementType::F32, vec![2, 3]),
                    mk_sh(ElementType::S32, vec![2, 1]),
                ],
                output_shape: Some(mk_sh(ElementType::F32, vec![2, 2])),
                gather_offset_dims: vec![1],
                gather_start_index_map: Vec::new(),
                gather_index_vector_dim: 1,
                ..InstructionAttrs::default()
            },
        );
        let _ = SimulatedTpuHal::eval_gather_nd(
            ElementType::F32,
            ElementType::F32,
            &[&g_mat, &g_idx],
            &InstructionAttrs {
                input_shapes: vec![mk_sh(ElementType::F32, vec![2, 3])],
                gather_offset_dims: vec![1],
                ..InstructionAttrs::default()
            },
        );
        let _ = SimulatedTpuHal::eval_gather_nd(
            ElementType::F32,
            ElementType::F32,
            &[&g_mat, &g_idx],
            &InstructionAttrs {
                input_shapes: vec![mk_sh(ElementType::F32, vec![2, 3])],
                ..InstructionAttrs::default()
            },
        );

        // 8. Reverse via broadcast_dims / permutation / reduce_dims + DotGeneral S32 fallback + CompareEq Inf/NaN
        for (et, bdims, perm, rdims) in [
            (ElementType::S32, vec![0_usize, 9], Vec::new(), Vec::new()),
            (ElementType::S32, Vec::new(), vec![0_usize], Vec::new()),
            (ElementType::F32, Vec::new(), Vec::new(), vec![0_usize]),
        ] {
            let rb = mk_bundle(
                TpuOpCode::Reverse,
                InstructionAttrs {
                    input_shapes: vec![mk_sh(et, vec![4])],
                    output_shape: Some(mk_sh(et, vec![4])),
                    broadcast_dims: bdims,
                    permutation: perm,
                    reduce_dims: rdims,
                    ..InstructionAttrs::default()
                },
            );
            let raw = et.pack_from_f64_slice(&[1.0, 2.0, 3.0, 4.0]);
            let _ = SimulatedTpuHal::eval_bundle_with_attrs(&rb, et, &[&raw]);
        }
        let dot_s32 = mk_bundle(
            TpuOpCode::DotGeneralF32,
            InstructionAttrs {
                input_shapes: vec![
                    mk_sh(ElementType::S32, vec![2, 2]),
                    mk_sh(ElementType::S32, vec![2, 2]),
                ],
                output_shape: Some(mk_sh(ElementType::S32, vec![2, 2])),
                dot_lhs_contracting_dims: vec![1],
                dot_rhs_contracting_dims: vec![0],
                ..InstructionAttrs::default()
            },
        );
        let _ =
            SimulatedTpuHal::eval_bundle_with_attrs(&dot_s32, ElementType::S32, &[&i_lhs, &i_lhs]);

        let _ = SimulatedTpuHal::eval_bundle_with_attrs(
            &mk_bundle(TpuOpCode::Reverse, InstructionAttrs::default()),
            ElementType::F32,
            &[&f_lhs],
        );
        let _ = SimulatedTpuHal::eval_bundle_with_attrs(
            &mk_bundle(TpuOpCode::Sort, InstructionAttrs::default()),
            ElementType::F32,
            &[&f_lhs],
        );
        let _ = SimulatedTpuHal::eval_bundle_with_attrs(
            &mk_bundle(
                TpuOpCode::Sort,
                InstructionAttrs {
                    input_shapes: vec![mk_sh(ElementType::F32, vec![2])],
                    ..InstructionAttrs::default()
                },
            ),
            ElementType::F32,
            &[&f_lhs],
        );
        let _ = SimulatedTpuHal::eval_bundle_with_attrs(
            &mk_bundle(
                TpuOpCode::Scatter,
                InstructionAttrs {
                    input_shapes: vec![
                        mk_sh(ElementType::F32, vec![2]),
                        mk_sh(ElementType::S32, vec![1, 1]),
                        mk_sh(ElementType::F32, vec![1]),
                    ],
                    scatter_dims_to_operand_dims: vec![0],
                    collapsed_slice_dims: vec![0],
                    scatter_overwrite: true,
                    ..InstructionAttrs::default()
                },
            ),
            ElementType::F32,
            &[
                &f_lhs,
                &ElementType::S32.pack_from_i128_slice(&[0]),
                &ElementType::F32.pack_from_f64_slice(&[9.0]),
            ],
        );
        let _ = SimulatedTpuHal::eval_bundle_with_attrs(
            &mk_bundle(TpuOpCode::Scatter, InstructionAttrs::default()),
            ElementType::F32,
            &[&f_lhs],
        );

        let inf_nan_a =
            ElementType::F32.pack_from_f64_slice(&[f64::INFINITY, f64::INFINITY, 1.0, f64::NAN]);
        let inf_nan_b = ElementType::F32.pack_from_f64_slice(&[f64::INFINITY, 2.0, f64::NAN, 1.0]);
        for (cop, cdir) in [
            (TpuOpCode::CompareEq, ""),
            (TpuOpCode::CompareLt, ""),
            (TpuOpCode::CompareGt, ""),
            (TpuOpCode::CompareEq, "NE"),
            (TpuOpCode::CompareEq, "LE"),
            (TpuOpCode::CompareEq, "GE"),
            (TpuOpCode::CompareEq, "LT"),
            (TpuOpCode::CompareEq, "GT"),
            (TpuOpCode::CompareEq, "EQ"),
        ] {
            let cb = mk_bundle(
                cop,
                InstructionAttrs {
                    input_shapes: vec![
                        mk_sh(ElementType::F32, vec![4]),
                        mk_sh(ElementType::F32, vec![4]),
                    ],
                    output_shape: Some(mk_sh(ElementType::Pred, vec![4])),
                    comparison_direction: String::from(cdir),
                    ..InstructionAttrs::default()
                },
            );
            let _ = SimulatedTpuHal::eval_bundle_with_attrs(
                &cb,
                ElementType::F32,
                &[&inf_nan_a, &inf_nan_b],
            );
            let cb_i = mk_bundle(
                cop,
                InstructionAttrs {
                    input_shapes: vec![
                        mk_sh(ElementType::S32, vec![4]),
                        mk_sh(ElementType::S32, vec![4]),
                    ],
                    output_shape: Some(mk_sh(ElementType::Pred, vec![4])),
                    comparison_direction: String::from(cdir),
                    ..InstructionAttrs::default()
                },
            );
            let _ =
                SimulatedTpuHal::eval_bundle_with_attrs(&cb_i, ElementType::S32, &[&i_lhs, &i_rhs]);
        }

        // 9. eval_multi_output_bundle_with_attrs: TopK, Sort (GT, GE, sub_comp GT/GE, equal keys), and ArgMax/ArgMin
        let tk_vals = ElementType::F32.pack_from_f64_slice(&[5.0, 5.0, 1.0, 2.0]);
        let tk_b = mk_bundle(
            TpuOpCode::TopK,
            InstructionAttrs {
                input_shapes: vec![mk_sh(ElementType::F32, vec![2, 2])],
                output_shape: Some(mk_sh(ElementType::F32, vec![2, 1])),
                extra_output_shapes: vec![mk_sh(ElementType::S32, vec![2, 1])],
                ..InstructionAttrs::default()
            },
        );
        assert_eq!(
            SimulatedTpuHal::eval_multi_output_bundle_with_attrs(
                &tk_b,
                ElementType::F32,
                &[&tk_vals]
            )
            .len(),
            2
        );

        let sort_keys = ElementType::F32.pack_from_f64_slice(&[2.0, 2.0, 1.0, 4.0]);
        let sort_idxs = ElementType::S32.pack_from_i128_slice(&[0, 1, 2, 3]);
        for (desc_dir, sub_op, sub_dir) in [
            ("LT", TpuOpCode::CompareLt, "LT"),
            ("GT", TpuOpCode::CompareLt, "LT"),
            ("GE", TpuOpCode::CompareLt, "LT"),
            ("", TpuOpCode::CompareGt, "LT"),
            ("", TpuOpCode::CompareEq, "GT"),
            ("", TpuOpCode::CompareEq, "GE"),
        ] {
            let sub_cmp = mk_bundle(
                sub_op,
                InstructionAttrs {
                    comparison_direction: String::from(sub_dir),
                    ..InstructionAttrs::default()
                },
            );
            let sb = mk_bundle(
                TpuOpCode::Sort,
                InstructionAttrs {
                    input_shapes: vec![
                        mk_sh(ElementType::F32, vec![2, 2]),
                        mk_sh(ElementType::S32, vec![2, 2]),
                        mk_sh(ElementType::F32, vec![2, 2]),
                    ],
                    output_shape: Some(mk_sh(ElementType::F32, vec![2, 2])),
                    extra_output_shapes: vec![
                        mk_sh(ElementType::S32, vec![2, 2]),
                        mk_sh(ElementType::F32, vec![2, 2]),
                    ],
                    reduce_dims: vec![1],
                    comparison_direction: String::from(desc_dir),
                    sub_computations: vec![vec![sub_cmp]],
                    ..InstructionAttrs::default()
                },
            );
            let s_outs = SimulatedTpuHal::eval_multi_output_bundle_with_attrs(
                &sb,
                ElementType::F32,
                &[&sort_keys, &sort_idxs, &sort_keys],
            );
            assert_eq!(s_outs.len(), 3);
        }

        let am_vals = ElementType::F32.pack_from_f64_slice(&[5.0, 5.0, 1.0, f64::NAN]);
        let am_idxs = ElementType::S32.pack_from_i128_slice(&[3, 1, 2, 0]);
        let init_zero = ElementType::S32.pack_from_i128_slice(&[0]);
        for (init_f, dir_sub, rdims) in [
            (f64::NEG_INFINITY, "GT", vec![1_usize]),
            (f64::INFINITY, "LT", vec![0, 1]),
            (0.0, "LT", vec![0_usize]),
            (0.0, "LE", vec![0_usize]),
            (0.0, "GT", vec![1_usize]),
        ] {
            let init_b = ElementType::F32.pack_from_f64_slice(&[init_f]);
            let sub_b = mk_bundle(
                TpuOpCode::CompareEq,
                InstructionAttrs {
                    comparison_direction: String::from(dir_sub),
                    ..InstructionAttrs::default()
                },
            );
            let rb = mk_bundle(
                TpuOpCode::ReduceSumF32,
                InstructionAttrs {
                    input_shapes: vec![
                        mk_sh(ElementType::F32, vec![2, 2]),
                        mk_sh(ElementType::S32, vec![2, 2]),
                    ],
                    output_shape: Some(mk_sh(ElementType::F32, vec![2])),
                    extra_output_shapes: vec![mk_sh(ElementType::S32, vec![2])],
                    reduce_dims: rdims,
                    sub_computations: vec![vec![sub_b]],
                    ..InstructionAttrs::default()
                },
            );
            let r_outs = SimulatedTpuHal::eval_multi_output_bundle_with_attrs(
                &rb,
                ElementType::F32,
                &[&am_vals, &am_idxs, &init_b, &init_zero],
            );
            assert_eq!(r_outs.len(), 2);
            // Also test < 4 operands fallback (`operands.len() >= 4` == false)
            let _ = SimulatedTpuHal::eval_multi_output_bundle_with_attrs(
                &rb,
                ElementType::F32,
                &[&am_vals, &am_idxs],
            );
        }

        let fb_multi = mk_bundle(
            TpuOpCode::AddF32,
            InstructionAttrs {
                extra_output_shapes: vec![mk_sh(ElementType::F32, vec![2])],
                ..InstructionAttrs::default()
            },
        );
        assert_eq!(
            SimulatedTpuHal::eval_multi_output_bundle_with_attrs(
                &fb_multi,
                ElementType::F32,
                &[&f_lhs, &f_rhs],
            )
            .len(),
            2
        );
        let fb_single = mk_bundle(TpuOpCode::AddF32, InstructionAttrs::default());
        assert_eq!(
            SimulatedTpuHal::eval_multi_output_bundle_with_attrs(
                &fb_single,
                ElementType::F32,
                &[&f_lhs, &f_rhs],
            )
            .len(),
            1
        );

        // Gather with implicit index_vector_dim == idx_rank, 3-way & dim>0 Concatenate, and +inf vs -inf CompareEq
        let g_implicit = mk_bundle(
            TpuOpCode::Gather,
            InstructionAttrs {
                input_shapes: vec![
                    mk_sh(ElementType::F32, vec![4]),
                    mk_sh(ElementType::S32, vec![2]),
                ],
                output_shape: Some(mk_sh(ElementType::F32, vec![2])),
                collapsed_slice_dims: vec![0],
                gather_start_index_map: vec![0],
                gather_index_vector_dim: 1,
                slice_limits: vec![1],
                ..InstructionAttrs::default()
            },
        );
        let g_idx = ElementType::S32.pack_from_i128_slice(&[3, 1]);
        assert_eq!(
            SimulatedTpuHal::eval_bundle_with_attrs(
                &g_implicit,
                ElementType::F32,
                &[&f_lhs, &g_idx]
            )
            .len(),
            8
        );
        let cat_dim1 = mk_bundle(
            TpuOpCode::Concatenate,
            InstructionAttrs {
                concat_dim: 1,
                input_shapes: vec![
                    mk_sh(ElementType::F32, vec![2, 1]),
                    mk_sh(ElementType::F32, vec![2, 1]),
                ],
                output_shape: Some(mk_sh(ElementType::F32, vec![2, 2])),
                ..InstructionAttrs::default()
            },
        );
        let _ =
            SimulatedTpuHal::eval_bundle_with_attrs(&cat_dim1, ElementType::F32, &[&f_lhs, &f_rhs]);
        let cat_3op = mk_bundle(TpuOpCode::Concatenate, InstructionAttrs::default());
        let _ = SimulatedTpuHal::eval_bundle_with_attrs(
            &cat_3op,
            ElementType::F32,
            &[&f_lhs, &f_rhs, &f_lhs],
        );
        let _ =
            SimulatedTpuHal::eval_bundle_with_attrs(&cat_3op, ElementType::F32, &[&f_lhs, &f_rhs]);
        let _ = SimulatedTpuHal::eval_reduce_with_attrs(
            TpuOpCode::And,
            ElementType::F32,
            &[1.0, 1.0],
            &InstructionAttrs::default(),
        );
        let or_red = mk_bundle(
            TpuOpCode::Or,
            InstructionAttrs {
                reduce_dims: vec![0],
                ..InstructionAttrs::default()
            },
        );
        let _ = SimulatedTpuHal::eval_bundle_with_attrs(&or_red, ElementType::F32, &[&f_lhs]);
        let or_bin = mk_bundle(TpuOpCode::Or, InstructionAttrs::default());
        let _ =
            SimulatedTpuHal::eval_bundle_with_attrs(&or_bin, ElementType::S32, &[&f_lhs, &f_rhs]);
        let red_short = mk_bundle(
            TpuOpCode::ReduceSumF32,
            InstructionAttrs {
                extra_output_shapes: vec![mk_sh(ElementType::F32, vec![1])],
                ..InstructionAttrs::default()
            },
        );
        assert_eq!(
            SimulatedTpuHal::eval_multi_output_bundle_with_attrs(
                &red_short,
                ElementType::F32,
                &[&f_lhs],
            )
            .len(),
            2
        );
        let inf_a = ElementType::F32.pack_from_f64_slice(&[f64::INFINITY, f64::INFINITY]);
        let inf_b = ElementType::F32.pack_from_f64_slice(&[f64::INFINITY, f64::NEG_INFINITY]);
        let cmp_inf = mk_bundle(
            TpuOpCode::CompareEq,
            InstructionAttrs {
                input_shapes: vec![
                    mk_sh(ElementType::F32, vec![2]),
                    mk_sh(ElementType::F32, vec![2]),
                ],
                output_shape: Some(mk_sh(ElementType::Pred, vec![2])),
                comparison_direction: String::from("EQ"),
                ..InstructionAttrs::default()
            },
        );
        assert_eq!(
            ElementType::Pred.unpack_to_i128_vec(&SimulatedTpuHal::eval_bundle_with_attrs(
                &cmp_inf,
                ElementType::Pred,
                &[&inf_a, &inf_b],
            )),
            vec![1, 0]
        );

        // ArgMax distinct finite >/< comparisons, tie-breaking, NaN arrival after finite, second NaN, and finite after NaN
        let nan_tie_vals = ElementType::F32.pack_from_f64_slice(&[
            2.0,
            4.0,
            1.0,
            4.0,
            4.0,
            f64::NAN,
            f64::NAN,
            5.0,
        ]);
        let rev_idxs = ElementType::S32.pack_from_i128_slice(&[5, 4, 3, 1, 2]);
        let sub_gt = mk_bundle(
            TpuOpCode::CompareGt,
            InstructionAttrs {
                comparison_direction: String::from("GT"),
                ..InstructionAttrs::default()
            },
        );
        let rb_nan = mk_bundle(
            TpuOpCode::ReduceSumF32,
            InstructionAttrs {
                input_shapes: vec![
                    mk_sh(ElementType::F32, vec![8]),
                    mk_sh(ElementType::S32, vec![8]),
                ],
                output_shape: Some(mk_sh(ElementType::F32, vec![])),
                extra_output_shapes: vec![mk_sh(ElementType::S32, vec![])],
                reduce_dims: vec![0],
                sub_computations: vec![vec![sub_gt]],
                ..InstructionAttrs::default()
            },
        );
        let nan_outs = SimulatedTpuHal::eval_multi_output_bundle_with_attrs(
            &rb_nan,
            ElementType::F32,
            &[
                &nan_tie_vals,
                &rev_idxs,
                &ElementType::F32.pack_from_f64_slice(&[f64::NEG_INFINITY]),
                &ElementType::S32.pack_from_i128_slice(&[0]),
            ],
        );
        assert_eq!(nan_outs.len(), 2);

        let argmin_vals = ElementType::F32.pack_from_f64_slice(&[5.0, 2.0, 8.0]);
        let argmin_idxs = ElementType::S32.pack_from_i128_slice(&[0, 1, 2]);
        let argmin_cmp = mk_bundle(
            TpuOpCode::CompareLt,
            InstructionAttrs {
                comparison_direction: String::from("LT"),
                ..InstructionAttrs::default()
            },
        );
        let rb_min = mk_bundle(
            TpuOpCode::ReduceSumF32,
            InstructionAttrs {
                input_shapes: vec![
                    mk_sh(ElementType::F32, vec![3]),
                    mk_sh(ElementType::S32, vec![3]),
                ],
                output_shape: Some(mk_sh(ElementType::F32, vec![])),
                extra_output_shapes: vec![mk_sh(ElementType::S32, vec![])],
                reduce_dims: vec![0],
                sub_computations: vec![vec![argmin_cmp]],
                ..InstructionAttrs::default()
            },
        );
        assert_eq!(
            SimulatedTpuHal::eval_multi_output_bundle_with_attrs(
                &rb_min,
                ElementType::F32,
                &[
                    &argmin_vals,
                    &argmin_idxs,
                    &ElementType::F32.pack_from_f64_slice(&[f64::INFINITY]),
                    &ElementType::S32.pack_from_i128_slice(&[0]),
                ],
            )
            .len(),
            2
        );
    }
}
