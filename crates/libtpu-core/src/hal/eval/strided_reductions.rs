//! [`StridedReductionPlan`], [`SpmdCollectiveRendezvousEngine`], and custom-call registry.
#![allow(variant_size_differences)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Canonical axis-coalesced memory-access schedule for N-dimensional tensor reductions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StridedReductionKind {
    /// Whole-buffer scalar reduction repeated across `repeat_len` output slots (`reduce_dims` empty).
    FullScalar {
        /// Number of elements available in the input buffer.
        in_elems: usize,
        /// Number of copies of the reduced scalar written to the output buffer.
        repeat_len: usize,
    },
    /// Case A: Inner-contiguous reduction `[outer, reduce_len]` (`8`-lane horizontal SIMD reduction).
    InnerContiguous {
        /// Product of leading kept dimensions (`>= 1`).
        outer: usize,
        /// Product of trailing reduced dimensions (`>= 1`).
        reduce_len: usize,
    },
    /// Case B: Outer or middle contiguous reduction `[outer, reduce_len, inner]`
    /// (cache-friendly contiguous row streaming `acc[0..inner] += row[0..inner]`).
    MiddleContiguous {
        /// Product of leading kept dimensions (`1` when outer-most axes are reduced).
        outer: usize,
        /// Product of contiguous middle/outer reduced dimensions (`>= 2`).
        reduce_len: usize,
        /// Product of trailing kept dimensions (`>= 2`).
        inner: usize,
    },
    /// Case C: General alternating multi-axis reduction using a stack-allocated `[usize; 8]`
    /// odometer counter advancing strides with `O(1)` amortized integer addition.
    GeneralMultiAxis {
        /// Coalesced extent per alternating kept/reduced axis group.
        extents: SmallVec<[usize; 8]>,
        /// Output linear stride per group (`0` for reduced groups).
        out_strides: SmallVec<[usize; 8]>,
        /// Total logical input element count.
        total_in_elems: usize,
        /// Total logical output element count.
        total_out_elems: usize,
    },
}

/// Zero-allocation axis-coalesced strided reduction planner and executor (`StridedReductionPlan`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StridedReductionPlan {
    /// Selected coalesced reduction pattern (`FullScalar`, `InnerContiguous`, `MiddleContiguous`, or `GeneralMultiAxis`).
    pub kind: StridedReductionKind,
}

impl StridedReductionPlan {
    /// Builds a canonical [`StridedReductionPlan`] by coalescing adjacent kept and adjacent reduced
    /// axes from `attrs.input_shapes` and `attrs.reduce_dims`.
    ///
    /// # Arguments
    ///
    /// * `available_elems` - Number of elements decoded from the raw operand slice.
    /// * `attrs` - [`InstructionAttrs`] carrying `input_shapes`, `output_shape`, and `reduce_dims`.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn from_attrs(available_elems: usize, attrs: &InstructionAttrs) -> Self {
        if attrs.reduce_dims.is_empty() {
            let repeat_len = attrs
                .output_shape
                .as_ref()
                .map_or(available_elems, |s| s.element_count().max(1));
            return Self {
                kind: StridedReductionKind::FullScalar {
                    in_elems: available_elems,
                    repeat_len,
                },
            };
        }

        let fallback_dim = [i64::try_from(available_elems.max(1)).unwrap_or(1)];
        let raw_dims: &[i64] = attrs
            .input_shapes
            .first()
            .filter(|s| !s.dims.is_empty())
            .map_or(&fallback_dim, |s| s.dims.as_slice());

        let mut runs: SmallVec<[(usize, bool); 8]> = SmallVec::new();
        let mut total_in_elems = 1_usize;
        let mut total_out_elems = 1_usize;
        for (axis, &d) in raw_dims.iter().enumerate() {
            let ext = usize::try_from(d.max(1)).unwrap_or(1);
            let is_red = attrs.reduce_dims.contains(&axis);
            total_in_elems = total_in_elems.saturating_mul(ext);
            if !is_red {
                total_out_elems = total_out_elems.saturating_mul(ext);
            }
            if ext > 1 {
                if let Some(last) = runs.last_mut()
                    && last.1 == is_red
                {
                    last.0 = last.0.saturating_mul(ext);
                } else {
                    runs.push((ext, is_red));
                }
            }
        }

        let kind = match runs.as_slice() {
            [] => StridedReductionKind::InnerContiguous {
                outer: 1,
                reduce_len: 1,
            },
            &[(e0, true)] => StridedReductionKind::InnerContiguous {
                outer: 1,
                reduce_len: e0,
            },
            &[(e0, false)] => StridedReductionKind::InnerContiguous {
                outer: e0,
                reduce_len: 1,
            },
            &[(e0, false), (e1, _)] => StridedReductionKind::InnerContiguous {
                outer: e0,
                reduce_len: e1,
            },
            &[(e0, true), (e1, _)] => StridedReductionKind::MiddleContiguous {
                outer: 1,
                reduce_len: e0,
                inner: e1,
            },
            &[(e0, false), (e1, true), (e2, false)] => StridedReductionKind::MiddleContiguous {
                outer: e0,
                reduce_len: e1,
                inner: e2,
            },
            general_runs => {
                let mut extents: SmallVec<[usize; 8]> = SmallVec::with_capacity(general_runs.len());
                let mut out_strides: SmallVec<[usize; 8]> =
                    smallvec::smallvec![0_usize; general_runs.len()];
                for &(ext, _) in general_runs {
                    extents.push(ext);
                }
                let mut running_stride = 1_usize;
                for (&(ext, is_red), slot) in general_runs.iter().zip(out_strides.iter_mut()).rev()
                {
                    if !is_red {
                        *slot = running_stride;
                        running_stride = running_stride.saturating_mul(ext);
                    }
                }
                StridedReductionKind::GeneralMultiAxis {
                    extents,
                    out_strides,
                    total_in_elems,
                    total_out_elems,
                }
            }
        };
        Self { kind }
    }

    /// Reduces a contiguous range `[base .. base + len]` using an `8`-lane unrolled vector accumulator.
    ///
    /// # Arguments
    ///
    /// * `base` - Starting linear index in the input buffer.
    /// * `len` - Number of contiguous elements to reduce.
    /// * `init` - Monoid identity element (`0`, `1`, `-inf`/`MIN`, or `+inf`/`MAX`).
    /// * `read_at` - Inline reader closure returning element at linear index.
    /// * `combine` - Associative binary reduction operator.
    #[inline]
    pub(super) fn reduce_contiguous_8lane<T: Copy, FRead: Fn(usize) -> T, FComb: Fn(T, T) -> T>(
        base: usize,
        len: usize,
        init: T,
        read_at: &FRead,
        combine: &FComb,
    ) -> T {
        let mut acc0 = init;
        let mut acc1 = init;
        let mut acc2 = init;
        let mut acc3 = init;
        let mut acc4 = init;
        let mut acc5 = init;
        let mut acc6 = init;
        let mut acc7 = init;
        let mut k = 0_usize;
        while k + 8 <= len {
            let idx = base + k;
            acc0 = combine(acc0, read_at(idx));
            acc1 = combine(acc1, read_at(idx + 1));
            acc2 = combine(acc2, read_at(idx + 2));
            acc3 = combine(acc3, read_at(idx + 3));
            acc4 = combine(acc4, read_at(idx + 4));
            acc5 = combine(acc5, read_at(idx + 5));
            acc6 = combine(acc6, read_at(idx + 6));
            acc7 = combine(acc7, read_at(idx + 7));
            k += 8;
        }
        let pair01 = combine(combine(acc0, acc4), combine(acc1, acc5));
        let pair23 = combine(combine(acc2, acc6), combine(acc3, acc7));
        let mut total = combine(pair01, pair23);
        while k < len {
            total = combine(total, read_at(base + k));
            k += 1;
        }
        total
    }

    /// Executes this [`StridedReductionPlan`] with zero coordinate heap allocations.
    ///
    /// # Arguments
    ///
    /// * `available_elems` - Number of readable elements in the backing buffer.
    /// * `init` - Identity scalar for the reduction monoid.
    /// * `read_at` - Direct indexed reader over the raw byte or typed slice.
    /// * `combine` - Binary reduction combiner (`Sum`, `Product`, `Min`, or `Max`).
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn execute<T: Copy, FRead: Fn(usize) -> T, FComb: Fn(T, T) -> T>(
        &self,
        available_elems: usize,
        init: T,
        read_at: FRead,
        combine: FComb,
    ) -> Vec<T> {
        match &self.kind {
            StridedReductionKind::FullScalar {
                in_elems,
                repeat_len,
            } => {
                let scalar = Self::reduce_contiguous_8lane(0, *in_elems, init, &read_at, &combine);
                vec![scalar; *repeat_len]
            }
            StridedReductionKind::InnerContiguous { outer, reduce_len } => {
                let mut out = vec![init; *outer];
                let full_elems = outer.saturating_mul(*reduce_len);
                if available_elems >= full_elems {
                    for (o, slot) in out.iter_mut().enumerate() {
                        *slot = Self::reduce_contiguous_8lane(
                            o * (*reduce_len),
                            *reduce_len,
                            init,
                            &read_at,
                            &combine,
                        );
                    }
                } else {
                    for idx in 0..available_elems {
                        out.get_mut(idx / (*reduce_len))
                            .into_iter()
                            .for_each(|slot| *slot = combine(*slot, read_at(idx)));
                    }
                }
                out
            }
            StridedReductionKind::MiddleContiguous {
                outer,
                reduce_len,
                inner,
            } => {
                let mut out = vec![init; outer.saturating_mul(*inner)];
                let slab = reduce_len.saturating_mul(*inner);
                let full_elems = outer.saturating_mul(slab);
                if available_elems >= full_elems {
                    for o in 0..*outer {
                        let out_base = o * (*inner);
                        let in_outer = o * slab;
                        out.get_mut(out_base..out_base + *inner)
                            .into_iter()
                            .for_each(|out_row| {
                                for r in 0..*reduce_len {
                                    let row_base = in_outer + r * (*inner);
                                    for (j, slot) in out_row.iter_mut().enumerate() {
                                        *slot = combine(*slot, read_at(row_base + j));
                                    }
                                }
                            });
                    }
                } else {
                    for idx in 0..available_elems {
                        let dst = (idx / slab) * (*inner) + (idx % (*inner));
                        out.get_mut(dst)
                            .into_iter()
                            .for_each(|slot| *slot = combine(*slot, read_at(idx)));
                    }
                }
                out
            }
            StridedReductionKind::GeneralMultiAxis {
                extents,
                out_strides,
                total_in_elems,
                total_out_elems,
            } => {
                let mut out = vec![init; *total_out_elems];
                let num_runs = extents.len();
                let mut coords: SmallVec<[usize; 8]> = smallvec::smallvec![0_usize; num_runs];
                let mut dst_idx = 0_usize;
                let limit = available_elems.min(*total_in_elems);
                for src_idx in 0..limit {
                    out.get_mut(dst_idx)
                        .into_iter()
                        .for_each(|slot| *slot = combine(*slot, read_at(src_idx)));
                    for d in (0..num_runs).rev() {
                        let next_c = coords.get(d).copied().unwrap_or(0) + 1;
                        let stride_d = out_strides.get(d).copied().unwrap_or(0);
                        let ext_d = extents.get(d).copied().unwrap_or(1);
                        dst_idx += stride_d;
                        if next_c < ext_d {
                            coords.get_mut(d).into_iter().for_each(|c_mut| {
                                *c_mut = next_c;
                            });
                            break;
                        }
                        coords.get_mut(d).into_iter().for_each(|c_mut| {
                            *c_mut = 0;
                        });
                        dst_idx -= ext_d * stride_d;
                    }
                }
                out
            }
        }
    }
}

/// Resolves the effective [`CollectiveReductionOp`] for a reduction [`TpuOpCode`] and `attrs.reduce_op_kind`.
///
/// # Arguments
///
/// * `opcode` - Instruction [`TpuOpCode`].
/// * `attr_kind` - Attribute-specified [`CollectiveReductionOp`].
#[must_use]
pub(super) const fn resolve_effective_reduction_op(
    opcode: TpuOpCode,
    attr_kind: CollectiveReductionOp,
) -> CollectiveReductionOp {
    match opcode {
        TpuOpCode::ReduceMax => CollectiveReductionOp::Max,
        TpuOpCode::ReduceMin => CollectiveReductionOp::Min,
        TpuOpCode::And => CollectiveReductionOp::Product,
        _ => attr_kind,
    }
}

/// Maximum number of iterations executed by a structured `While` loop before hardware watchdog termination.
pub const MAX_WHILE_ITERATIONS: usize = 1024;

/// Thread-safe host callback / XLA-FFI handler signature invoked by `TpuOpCode::CustomCall`.
pub type CustomCallHandlerFn =
    dyn Fn(&[&[u8]], &InstructionAttrs) -> LibTpuResult<Vec<u8>> + Send + Sync;

/// Multi-replica / multi-partition SPMD collective rendezvous engine (`SpmdCollectiveRendezvousEngine`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpmdCollectiveRendezvousEngine;

impl SpmdCollectiveRendezvousEngine {
    /// Pairwise intra-replica VPU reduction-tree accumulator (`((s0 + s1) + (s2 + s3))`) matching XLA-TPU's 2D torus + VPU lane reduction tree and enforcing `flush_mode`
    ///
    /// FTZ/DAZ semantics.
    ///
    /// # Arguments
    ///
    /// * `replica_inputs` - Full slice of per-replica raw byte buffers.
    /// * `valid_members` - Participating replica indices in the current reduction tree sub-span.
    /// * `elem_count` - Number of scalar elements per shard.
    /// * `is_bf16` - `true` when unpacking `2`-byte `BF16` shards into `f32` accumulators.
    /// * `flush_mode` - Architectural [`crate::types::VpuDenormalFlushMode`] applied per VPU tree stage.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn reduce_sum_intra_replica_vpu_tree_f32(
        replica_inputs: &[&[u8]],
        valid_members: &[usize],
        elem_count: usize,
        is_bf16: bool,
        flush_mode: crate::types::VpuDenormalFlushMode,
    ) -> Vec<f32> {
        match valid_members {
            [] => vec![0.0_f32; elem_count],
            [rep_id] => {
                let raw = replica_inputs.get(*rep_id).copied().unwrap_or(&[]);
                let mut out = vec![0.0_f32; elem_count];
                if is_bf16 {
                    for (dst, chunk) in out.iter_mut().zip(raw.chunks_exact(2)) {
                        let mut b = [0_u8; 2];
                        b.copy_from_slice(chunk);
                        let flushed =
                            flush_vpu_subnormal_bf16(flush_mode, half::bf16::from_le_bytes(b));
                        *dst = flush_mode.apply_f32(flushed.to_f32());
                    }
                } else {
                    for (dst, chunk) in out.iter_mut().zip(raw.chunks_exact(4)) {
                        let mut b = [0_u8; 4];
                        b.copy_from_slice(chunk);
                        *dst = flush_mode.apply_f32(f32::from_le_bytes(b));
                    }
                }
                out
            }
            [m0, m1] => {
                let r0 = replica_inputs.get(*m0).copied().unwrap_or(&[]);
                let r1 = replica_inputs.get(*m1).copied().unwrap_or(&[]);
                let mut out = vec![0.0_f32; elem_count];
                let step_b = if is_bf16 { 2_usize } else { 4_usize };
                let reduce_range = |start: usize, len: usize, dst_sub: &mut [f32]| {
                    let s0 = r0
                        .get(start * step_b..(start + len) * step_b)
                        .unwrap_or(&[]);
                    let s1 = r1
                        .get(start * step_b..(start + len) * step_b)
                        .unwrap_or(&[]);
                    if is_bf16 {
                        for ((dst, c0), c1) in dst_sub
                            .iter_mut()
                            .zip(s0.chunks_exact(2))
                            .zip(s1.chunks_exact(2))
                        {
                            let mut b0 = [0_u8; 2];
                            let mut b1 = [0_u8; 2];
                            b0.copy_from_slice(c0);
                            b1.copy_from_slice(c1);
                            let v0 = flush_mode.apply_f32(
                                flush_vpu_subnormal_bf16(flush_mode, half::bf16::from_le_bytes(b0))
                                    .to_f32(),
                            );
                            let v1 = flush_mode.apply_f32(
                                flush_vpu_subnormal_bf16(flush_mode, half::bf16::from_le_bytes(b1))
                                    .to_f32(),
                            );
                            *dst = flush_mode.apply_f32(v0 + v1);
                        }
                    } else {
                        for ((dst, c0), c1) in dst_sub
                            .iter_mut()
                            .zip(s0.chunks_exact(4))
                            .zip(s1.chunks_exact(4))
                        {
                            let mut b0 = [0_u8; 4];
                            let mut b1 = [0_u8; 4];
                            b0.copy_from_slice(c0);
                            b1.copy_from_slice(c1);
                            let v0 = flush_mode.apply_f32(f32::from_le_bytes(b0));
                            let v1 = flush_mode.apply_f32(f32::from_le_bytes(b1));
                            *dst = flush_mode.apply_f32(v0 + v1);
                        }
                    }
                };
                if elem_count >= 262_144 {
                    let out_addr = out.as_mut_ptr() as usize;
                    global_gemm_worker_pool().execute_parallel_items(
                        elem_count,
                        65_536,
                        |start, cnt| {
                            let len = cnt.min(elem_count.saturating_sub(start));
                            // SAFETY: Each parallel shard writes to a strictly disjoint `[start .. start + len)` slice.
                            let dst_sub = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (out_addr as *mut f32).add(start),
                                    len,
                                )
                            };
                            reduce_range(start, len, dst_sub);
                        },
                    );
                } else {
                    reduce_range(0, elem_count, &mut out);
                }
                out
            }
            [m0, m1, m2, m3] => {
                let r0 = replica_inputs.get(*m0).copied().unwrap_or(&[]);
                let r1 = replica_inputs.get(*m1).copied().unwrap_or(&[]);
                let r2 = replica_inputs.get(*m2).copied().unwrap_or(&[]);
                let r3 = replica_inputs.get(*m3).copied().unwrap_or(&[]);
                let mut out = vec![0.0_f32; elem_count];
                let step_b = if is_bf16 { 2_usize } else { 4_usize };
                let reduce_range = |start: usize, len: usize, dst_sub: &mut [f32]| {
                    let s0 = r0
                        .get(start * step_b..(start + len) * step_b)
                        .unwrap_or(&[]);
                    let s1 = r1
                        .get(start * step_b..(start + len) * step_b)
                        .unwrap_or(&[]);
                    let s2 = r2
                        .get(start * step_b..(start + len) * step_b)
                        .unwrap_or(&[]);
                    let s3 = r3
                        .get(start * step_b..(start + len) * step_b)
                        .unwrap_or(&[]);
                    if is_bf16 {
                        for ((((dst, c0), c1), c2), c3) in dst_sub
                            .iter_mut()
                            .zip(s0.chunks_exact(2))
                            .zip(s1.chunks_exact(2))
                            .zip(s2.chunks_exact(2))
                            .zip(s3.chunks_exact(2))
                        {
                            let mut b0 = [0_u8; 2];
                            let mut b1 = [0_u8; 2];
                            let mut b2 = [0_u8; 2];
                            let mut b3 = [0_u8; 2];
                            b0.copy_from_slice(c0);
                            b1.copy_from_slice(c1);
                            b2.copy_from_slice(c2);
                            b3.copy_from_slice(c3);
                            let v0 = flush_mode.apply_f32(
                                flush_vpu_subnormal_bf16(flush_mode, half::bf16::from_le_bytes(b0))
                                    .to_f32(),
                            );
                            let v1 = flush_mode.apply_f32(
                                flush_vpu_subnormal_bf16(flush_mode, half::bf16::from_le_bytes(b1))
                                    .to_f32(),
                            );
                            let v2 = flush_mode.apply_f32(
                                flush_vpu_subnormal_bf16(flush_mode, half::bf16::from_le_bytes(b2))
                                    .to_f32(),
                            );
                            let v3 = flush_mode.apply_f32(
                                flush_vpu_subnormal_bf16(flush_mode, half::bf16::from_le_bytes(b3))
                                    .to_f32(),
                            );
                            let s01 = flush_mode.apply_f32(v0 + v1);
                            let s23 = flush_mode.apply_f32(v2 + v3);
                            *dst = flush_mode.apply_f32(s01 + s23);
                        }
                    } else {
                        for ((((dst, c0), c1), c2), c3) in dst_sub
                            .iter_mut()
                            .zip(s0.chunks_exact(4))
                            .zip(s1.chunks_exact(4))
                            .zip(s2.chunks_exact(4))
                            .zip(s3.chunks_exact(4))
                        {
                            let mut b0 = [0_u8; 4];
                            let mut b1 = [0_u8; 4];
                            let mut b2 = [0_u8; 4];
                            let mut b3 = [0_u8; 4];
                            b0.copy_from_slice(c0);
                            b1.copy_from_slice(c1);
                            b2.copy_from_slice(c2);
                            b3.copy_from_slice(c3);
                            let s01 = flush_mode.apply_f32(
                                flush_mode.apply_f32(f32::from_le_bytes(b0))
                                    + flush_mode.apply_f32(f32::from_le_bytes(b1)),
                            );
                            let s23 = flush_mode.apply_f32(
                                flush_mode.apply_f32(f32::from_le_bytes(b2))
                                    + flush_mode.apply_f32(f32::from_le_bytes(b3)),
                            );
                            *dst = flush_mode.apply_f32(s01 + s23);
                        }
                    }
                };
                if elem_count >= 262_144 {
                    let out_addr = out.as_mut_ptr() as usize;
                    global_gemm_worker_pool().execute_parallel_items(
                        elem_count,
                        65_536,
                        |start, cnt| {
                            let len = cnt.min(elem_count.saturating_sub(start));
                            // SAFETY: Each parallel shard writes to a strictly disjoint `[start .. start + len)` slice.
                            let dst_sub = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (out_addr as *mut f32).add(start),
                                    len,
                                )
                            };
                            reduce_range(start, len, dst_sub);
                        },
                    );
                } else {
                    reduce_range(0, elem_count, &mut out);
                }
                out
            }
            members => {
                let mid = members.len() / 2;
                let (left_m, right_m) = members.split_at(mid);
                let mut left_acc = Self::reduce_sum_intra_replica_vpu_tree_f32(
                    replica_inputs,
                    left_m,
                    elem_count,
                    is_bf16,
                    flush_mode,
                );
                let right_acc = Self::reduce_sum_intra_replica_vpu_tree_f32(
                    replica_inputs,
                    right_m,
                    elem_count,
                    is_bf16,
                    flush_mode,
                );
                for (l_val, &r_val) in left_acc.iter_mut().zip(right_acc.iter()) {
                    *l_val = flush_mode.apply_f32(*l_val + r_val);
                }
                left_acc
            }
        }
    }

    /// Pairwise binary-tree shard accumulator (`((s0 + s1) + (s2 + s3))`) matching XLA-TPU 2D
    /// torus binary ring reduction order for `F32` and `BF16 -> F32` gradient reductions.
    ///
    /// # Arguments
    ///
    /// * `replica_inputs` - Full slice of per-replica raw byte buffers.
    /// * `valid_members` - Participating replica indices in the current reduction tree sub-span.
    /// * `elem_count` - Number of scalar elements per shard.
    /// * `is_bf16` - `true` when unpacking `2`-byte `BF16` shards into `f32` accumulators.
    #[must_use]
    pub(super) fn reduce_sum_binary_tree_f32(
        replica_inputs: &[&[u8]],
        valid_members: &[usize],
        elem_count: usize,
        is_bf16: bool,
    ) -> Vec<f32> {
        Self::reduce_sum_intra_replica_vpu_tree_f32(
            replica_inputs,
            valid_members,
            elem_count,
            is_bf16,
            active_vpu_denormal_flush_mode(),
        )
    }

    /// Reduces `valid_members` byte buffers in `replica_inputs` natively for `F32`, `Bf16`,
    ///
    /// or `S32` without intermediate `Vec<f64>` round-trips (using XLA-TPU pairwise binary-tree ring order for `CollectiveReductionOp::Sum`).
    ///
    /// # Arguments
    ///
    /// * `elem_type` - Native [`ElementType`] (`F32`, `Bf16`, or `S32`).
    /// * `reduce_op` - [`CollectiveReductionOp`] combiner (`Sum`, `Product`, `Min`, `Max`).
    /// * `replica_inputs` - Full slice of per-replica raw byte buffers.
    /// * `valid_members` - Participating replica indices in the current group.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub(super) fn reduce_group_native_bytes(
        elem_type: ElementType,
        reduce_op: CollectiveReductionOp,
        replica_inputs: &[&[u8]],
        valid_members: &[usize],
    ) -> Option<Vec<u8>> {
        let first_bytes = valid_members
            .first()
            .and_then(|&r| replica_inputs.get(r))
            .copied()
            .unwrap_or(&[]);
        let byte_len = first_bytes.len();
        match elem_type {
            ElementType::F32 if (byte_len % 4) == 0 => {
                let elem_count = byte_len / 4;
                if reduce_op == CollectiveReductionOp::Sum {
                    let acc = Self::reduce_sum_binary_tree_f32(
                        replica_inputs,
                        valid_members,
                        elem_count,
                        false,
                    );
                    return Some(bytemuck::cast_slice::<f32, u8>(&acc).to_vec());
                }
                let init = match reduce_op {
                    CollectiveReductionOp::Max => f32::NEG_INFINITY,
                    CollectiveReductionOp::Min => f32::INFINITY,
                    CollectiveReductionOp::Product | CollectiveReductionOp::Sum => 1.0_f32,
                };
                let mut acc = vec![init; elem_count];
                for &rep_id in valid_members {
                    let raw = replica_inputs.get(rep_id).copied().unwrap_or(&[]);
                    for (dst, chunk) in acc.iter_mut().zip(raw.chunks_exact(4)) {
                        let mut b = [0_u8; 4];
                        b.copy_from_slice(chunk);
                        let val = f32::from_le_bytes(b);
                        *dst = match reduce_op {
                            CollectiveReductionOp::Max => dst.max(val),
                            CollectiveReductionOp::Min => dst.min(val),
                            CollectiveReductionOp::Product | CollectiveReductionOp::Sum => {
                                *dst * val
                            }
                        };
                    }
                }
                Some(bytemuck::cast_slice::<f32, u8>(&acc).to_vec())
            }
            ElementType::Bf16 if (byte_len % 2) == 0 => {
                let elem_count = byte_len / 2;
                let acc = if reduce_op == CollectiveReductionOp::Sum {
                    Self::reduce_sum_binary_tree_f32(
                        replica_inputs,
                        valid_members,
                        elem_count,
                        true,
                    )
                } else {
                    let init = match reduce_op {
                        CollectiveReductionOp::Max => f32::NEG_INFINITY,
                        CollectiveReductionOp::Min => f32::INFINITY,
                        CollectiveReductionOp::Product | CollectiveReductionOp::Sum => 1.0_f32,
                    };
                    let mut tmp = vec![init; elem_count];
                    for &rep_id in valid_members {
                        let raw = replica_inputs.get(rep_id).copied().unwrap_or(&[]);
                        for (dst, chunk) in tmp.iter_mut().zip(raw.chunks_exact(2)) {
                            let mut b = [0_u8; 2];
                            b.copy_from_slice(chunk);
                            let val = half::bf16::from_le_bytes(b).to_f32();
                            *dst = match reduce_op {
                                CollectiveReductionOp::Max => dst.max(val),
                                CollectiveReductionOp::Min => dst.min(val),
                                CollectiveReductionOp::Product | CollectiveReductionOp::Sum => {
                                    *dst * val
                                }
                            };
                        }
                    }
                    tmp
                };
                Some(emulator::pack_f32_to_bytes(ElementType::Bf16, &acc))
            }
            ElementType::S32 if (byte_len % 4) == 0 => {
                let elem_count = byte_len / 4;
                let init = match reduce_op {
                    CollectiveReductionOp::Max => i32::MIN,
                    CollectiveReductionOp::Min => i32::MAX,
                    CollectiveReductionOp::Product => 1_i32,
                    CollectiveReductionOp::Sum => 0_i32,
                };
                let mut acc = vec![init; elem_count];
                for &rep_id in valid_members {
                    let raw = replica_inputs.get(rep_id).copied().unwrap_or(&[]);
                    for (dst, chunk) in acc.iter_mut().zip(raw.chunks_exact(4)) {
                        let mut b = [0_u8; 4];
                        b.copy_from_slice(chunk);
                        let val = i32::from_le_bytes(b);
                        *dst = match reduce_op {
                            CollectiveReductionOp::Max => (*dst).max(val),
                            CollectiveReductionOp::Min => (*dst).min(val),
                            CollectiveReductionOp::Product => dst.wrapping_mul(val),
                            CollectiveReductionOp::Sum => dst.wrapping_add(val),
                        };
                    }
                }
                Some(bytemuck::cast_slice::<i32, u8>(&acc).to_vec())
            }
            _ => None,
        }
    }

    /// Computes the outer leading-dimension element product prior to `axis` for row-major
    /// non-zero-axis `AllGather` and `ReduceScatter` interleaving.
    ///
    /// # Arguments
    ///
    /// * `input_shape` - Optional operand [`Shape`].
    /// * `axis` - Target `all_gather_dim` or `scatter_dimension`.
    #[must_use]
    pub(super) fn collective_outer_count(input_shape: Option<&Shape>, axis: usize) -> usize {
        let Some(sh) = input_shape else {
            return 1;
        };
        if axis == 0 || axis >= sh.rank() {
            return 1;
        }
        sh.dims
            .get(..axis)
            .unwrap_or(&[])
            .iter()
            .fold(1_usize, |acc, &d| {
                acc.saturating_mul(usize::try_from(d.max(1)).unwrap_or(1))
            })
    }

    /// Concatenates `valid_members` slices from `inputs` along `axis` in row-major order.
    ///
    /// # Arguments
    ///
    /// * `inputs` - Per-replica vectors (`u8` bytes or `f64` elements).
    /// * `valid_members` - Ordered group member replica indices.
    /// * `outer_count` - Product of dimensions preceding `axis`.
    #[must_use]
    pub(super) fn gather_group_along_dim<T: Copy, S: AsRef<[T]>>(
        inputs: &[S],
        valid_members: &[usize],
        outer_count: usize,
    ) -> Vec<T> {
        let first_len = valid_members
            .first()
            .and_then(|&r| inputs.get(r))
            .map_or(0, |s| s.as_ref().len());
        let mut out = Vec::with_capacity(first_len.saturating_mul(valid_members.len()));
        if outer_count <= 1 || first_len == 0 || (first_len % outer_count) != 0 {
            for &rep_id in valid_members {
                out.extend_from_slice(inputs.get(rep_id).map_or(&[][..], AsRef::as_ref));
            }
            return out;
        }
        let inner_len = first_len / outer_count;
        for outer_idx in 0..outer_count {
            let start = outer_idx.saturating_mul(inner_len);
            let end = start.saturating_add(inner_len);
            for &rep_id in valid_members {
                out.extend_from_slice(
                    inputs
                        .get(rep_id)
                        .and_then(|v| v.as_ref().get(start..end))
                        .unwrap_or(&[]),
                );
            }
        }
        out
    }

    /// Extracts member `pos_in_group`'s shard along `axis` from `reduced` in row-major order.
    ///
    /// # Arguments
    ///
    /// * `reduced` - Group-reduced vector (`u8` bytes or `f64` elements).
    /// * `pos_in_group` - Zero-based position of the target member in its `replica_groups` row.
    /// * `g_len` - Number of valid members in the group.
    /// * `chunk_fallback` - Linear chunk width when `outer_count <= 1`.
    /// * `outer_count` - Product of dimensions preceding `axis`.
    #[must_use]
    pub(super) fn scatter_group_along_dim<T: Copy>(
        reduced: &[T],
        pos_in_group: usize,
        g_len: usize,
        chunk_fallback: usize,
        outer_count: usize,
    ) -> Vec<T> {
        let denom = outer_count.saturating_mul(g_len.max(1));
        if outer_count <= 1 || reduced.is_empty() || (reduced.len() % denom) != 0 {
            let start = pos_in_group
                .saturating_mul(chunk_fallback)
                .min(reduced.len());
            let end = start.saturating_add(chunk_fallback).min(reduced.len());
            return reduced.get(start..end).unwrap_or(&[]).to_vec();
        }
        let in_row_len = reduced.len() / outer_count;
        let shard_inner_len = in_row_len / g_len.max(1);
        let mut out = Vec::with_capacity(shard_inner_len.saturating_mul(outer_count));
        for outer_idx in 0..outer_count {
            let start = outer_idx
                .saturating_mul(in_row_len)
                .saturating_add(pos_in_group.saturating_mul(shard_inner_len));
            let end = start.saturating_add(shard_inner_len);
            out.extend_from_slice(reduced.get(start..end).unwrap_or(&[]));
        }
        out
    }

    /// Evaluates a multi-replica collective operation (`AllReduce`, `AllGather`, `ReduceScatter`, `AllToAll`, `CollectivePermute`, `ReplicaId`,
    ///
    /// `PartitionId`) across `replica_inputs`, honoring `attrs.replica_groups` and `attrs.source_target_pairs` when specified.
    ///
    /// # Arguments
    ///
    /// * `opcode` - Collective [`TpuOpCode`].
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `replica_inputs` - Input byte buffer for each replica (`0..num_replicas`).
    /// * `attrs` - [`InstructionAttrs`] containing `reduce_op_kind`, `replica_groups`, and `source_target_pairs`.
    #[must_use]
    pub fn execute_rendezvous(
        opcode: TpuOpCode,
        elem_type: ElementType,
        replica_inputs: &[Vec<u8>],
        attrs: &InstructionAttrs,
    ) -> Vec<Vec<u8>> {
        let views: SmallVec<[&[u8]; 8]> = replica_inputs.iter().map(Vec::as_slice).collect();
        Self::execute_rendezvous_slices(opcode, elem_type, &views, attrs)
    }

    /// Evaluates a multi-replica collective operation (`AllReduce`, `AllGather`, `ReduceScatter`, `AllToAll`, `CollectivePermute`, `ReplicaId`,
    ///
    /// `PartitionId`) directly over zero-copy shared read-only shard slices (`replica_inputs`), eliminating intermediate staging `Vec<u8>` clones.
    ///
    /// # Arguments
    ///
    /// * `opcode` - Collective [`TpuOpCode`].
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `replica_inputs` - Borrowed read-only byte slice for each replica (`0..num_replicas`).
    /// * `attrs` - [`InstructionAttrs`] containing `reduce_op_kind`, `replica_groups`, and `source_target_pairs`.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn execute_rendezvous_slices(
        opcode: TpuOpCode,
        elem_type: ElementType,
        replica_inputs: &[&[u8]],
        attrs: &InstructionAttrs,
    ) -> Vec<Vec<u8>> {
        let num_replicas = replica_inputs.len();
        if num_replicas == 0 {
            return Vec::new();
        }
        if matches!(opcode, TpuOpCode::ReplicaId | TpuOpCode::PartitionId) {
            return (0..num_replicas)
                .map(|coord| Self::eval_device_coordinate_id(elem_type, coord))
                .collect();
        }
        let outer_count =
            Self::collective_outer_count(attrs.input_shapes.first(), attrs.concat_dim);
        let is_sub_byte = matches!(
            elem_type,
            ElementType::S2
                | ElementType::U2
                | ElementType::S4
                | ElementType::U4
                | ElementType::F4E2M1Fn
        );
        let first_byte_len = replica_inputs.first().map_or(0, |s| s.len());

        if !is_sub_byte
            && opcode == TpuOpCode::CollectivePermute
            && !attrs.source_target_pairs.is_empty()
        {
            let mut raw_results = vec![vec![0_u8; first_byte_len]; num_replicas];
            for &(src, dst) in &attrs.source_target_pairs {
                if let (Some(&src_buf), Some(dst_slot)) =
                    (replica_inputs.get(src), raw_results.get_mut(dst))
                {
                    dst_slot.clear();
                    dst_slot.extend_from_slice(src_buf);
                }
            }
            return raw_results;
        }

        let groups: Vec<Vec<usize>> = if attrs.replica_groups.is_empty() {
            vec![(0..num_replicas).collect()]
        } else {
            attrs.replica_groups.clone()
        };

        let is_pure_byte_shuffle = !is_sub_byte
            && matches!(
                opcode,
                TpuOpCode::AllGather | TpuOpCode::AllToAll | TpuOpCode::CollectivePermute
            )
            && elem_type.byte_size() > 0;
        if is_pure_byte_shuffle
            || matches!(
                elem_type,
                ElementType::F32 | ElementType::Bf16 | ElementType::S32
            )
        {
            let elem_bytes = elem_type.byte_size().max(1);
            if replica_inputs.iter().all(|b| (b.len() % elem_bytes) == 0) {
                let elem_count = first_byte_len / elem_bytes;
                let mut raw_results: Vec<Option<Vec<u8>>> = vec![None; num_replicas];
                for group in &groups {
                    let valid_members: Vec<usize> = group
                        .iter()
                        .copied()
                        .filter(|&r| r < num_replicas)
                        .collect();
                    if valid_members.is_empty() {
                        continue;
                    }
                    let reduced_bytes = if is_pure_byte_shuffle {
                        Vec::new()
                    } else {
                        Self::reduce_group_native_bytes(
                            elem_type,
                            attrs.reduce_op_kind,
                            replica_inputs,
                            &valid_members,
                        )
                        .unwrap_or_default()
                    };
                    let g_len = valid_members.len();
                    let chunk_bytes = ((elem_count / g_len.max(1)).max(1)) * elem_bytes;
                    let gathered_bytes = if opcode == TpuOpCode::AllGather {
                        Self::gather_group_along_dim(replica_inputs, &valid_members, outer_count)
                    } else {
                        Vec::new()
                    };
                    for (pos_in_group, &rep_id) in valid_members.iter().enumerate() {
                        let out_bytes = match opcode {
                            TpuOpCode::AllGather => gathered_bytes.clone(),
                            TpuOpCode::ReduceScatter => Self::scatter_group_along_dim(
                                &reduced_bytes,
                                pos_in_group,
                                g_len,
                                chunk_bytes,
                                outer_count,
                            ),
                            TpuOpCode::CollectivePermute => {
                                let prev_member = valid_members
                                    .get((pos_in_group + g_len - 1) % g_len)
                                    .copied()
                                    .unwrap_or(rep_id);
                                replica_inputs
                                    .get(prev_member)
                                    .map_or_else(Vec::new, |s| s.to_vec())
                            }
                            TpuOpCode::AllToAll => {
                                let mut a2a = Vec::with_capacity(first_byte_len);
                                for &src_member in &valid_members {
                                    let src_b =
                                        replica_inputs.get(src_member).copied().unwrap_or(&[]);
                                    let start = (pos_in_group * chunk_bytes).min(src_b.len());
                                    let end = (start + chunk_bytes).min(src_b.len());
                                    a2a.extend_from_slice(src_b.get(start..end).unwrap_or(&[]));
                                }
                                a2a
                            }
                            _ => reduced_bytes.clone(),
                        };
                        let _ = raw_results
                            .get_mut(rep_id)
                            .map(|slot| *slot = Some(out_bytes));
                    }
                }
                return raw_results
                    .into_iter()
                    .enumerate()
                    .map(|(idx, opt)| {
                        opt.unwrap_or_else(|| {
                            replica_inputs
                                .get(idx)
                                .map_or_else(Vec::new, |s| s.to_vec())
                        })
                    })
                    .collect();
            }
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
            for &rep_id in &valid_members {
                let empty_slice: &[f64] = &[];
                let r_vec = unpacked.get(rep_id).map_or(empty_slice, Vec::as_slice);
                for (dst, &val) in reduced.iter_mut().zip(r_vec.iter()) {
                    *dst = match attrs.reduce_op_kind {
                        CollectiveReductionOp::Max => dst.max(val),
                        CollectiveReductionOp::Min => dst.min(val),
                        CollectiveReductionOp::Product => *dst * val,
                        CollectiveReductionOp::Sum => *dst + val,
                    };
                }
            }
            let gathered = if opcode == TpuOpCode::AllGather {
                Self::gather_group_along_dim(&unpacked, &valid_members, outer_count)
            } else {
                Vec::new()
            };
            let g_len = valid_members.len();
            let chunk_len = (elem_count / g_len.max(1)).max(1);
            for (pos_in_group, &rep_id) in valid_members.iter().enumerate() {
                let out_vec = match opcode {
                    TpuOpCode::AllGather => gathered.clone(),
                    TpuOpCode::ReduceScatter => Self::scatter_group_along_dim(
                        &reduced,
                        pos_in_group,
                        g_len,
                        chunk_len,
                        outer_count,
                    ),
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
pub(super) fn custom_call_registry() -> &'static Mutex<BTreeMap<String, Arc<CustomCallHandlerFn>>> {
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

/// Borrowed typed view over an external input feeding [`SimulatedTpuHal::eval_fused_elementwise_dag_f32`].
#[derive(Debug, Clone, Copy)]
pub enum FusedExtInputView<'a> {
    /// Native 32-bit IEEE-754 floating-point slice (`&[f32]`).
    F32(&'a [f32]),
    /// Little-endian 16-bit IEEE `bfloat16` byte slice (`&[u8]`, `2` bytes per element).
    Bf16Bytes(&'a [u8]),
    /// Boolean predicate byte slice (`&[u8]`, where `!= 0` maps to `1.0_f32` and `0` maps to `0.0_f32`).
    PredBytes(&'a [u8]),
}

/// L1-cache strip-mine tile size (`4096` `f32` elements = `16 KiB` per local register).
pub const FUSED_DAG_STRIP_ELEMS: usize = 4096;

impl FusedExtInputView<'_> {
    /// Reads element `global_idx` from this external input view using `stride`.
    ///
    /// # Arguments
    ///
    /// * `global_idx` - Linear output index (`0..output_elems`).
    /// * `stride` - Broadcast stride descriptor `(repeat_inner, mod_len)`.
    #[inline]
    #[must_use]
    pub fn read_strided(
        self,
        global_idx: usize,
        stride: crate::compiler::FusedExternalInputStride,
    ) -> f32 {
        let rep = stride.repeat_inner.max(1);
        let mlen = stride.mod_len.max(1);
        let src_idx = (global_idx / rep) % mlen;
        match self {
            Self::F32(s) => s
                .get(src_idx)
                .or_else(|| s.first())
                .copied()
                .unwrap_or(0.0_f32),
            Self::Bf16Bytes(b) => {
                let off = src_idx.saturating_mul(2);
                let pair = b
                    .get(off..)
                    .and_then(|s| s.first_chunk::<2>())
                    .or_else(|| b.first_chunk::<2>())
                    .copied()
                    .unwrap_or([0_u8; 2]);
                f32::from_bits(u32::from(u16::from_le_bytes(pair)) << 16)
            }
            Self::PredBytes(b) => {
                let bit = b.get(src_idx).or_else(|| b.first()).copied().unwrap_or(0);
                if bit != 0 { 1.0_f32 } else { 0.0_f32 }
            }
        }
    }
}
