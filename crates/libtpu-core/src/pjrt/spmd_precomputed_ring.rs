//! Compile-time precomputed `2x2` / `1xN` SPMD replica-group schedules and coalesced dual-`pmap`
//! collective reductions (`#61` `psum`+`pmean`, `#62` `pmax`+`pmin`, `#65`–`#67`, `#107`).

use smallvec::SmallVec;

use crate::compiler::{CompiledProgram, TpuOpCode};
use crate::error::{LibTpuError, LibTpuResult};
use crate::types::CollectiveReductionOp;

/// Boxed payload for [`PrecomputedReplicaGroupTopology::SubgroupMesh2D`] keeping enum variants uniform in size.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubgroupMesh2DTopology {
    /// Number of disjoint replica subgroups.
    pub num_groups: usize,
    /// Replicas per subgroup.
    pub group_size: usize,
    /// Flattened validated replica indices (`len == num_groups * group_size`).
    pub flattened_members: SmallVec<[usize; 8]>,
}

/// Stationary compile-time replica-group partition geometry (`PrecomputedReplicaGroupTopology`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PrecomputedReplicaGroupTopology {
    /// Full-world reduction across all `0..world_size` replicas (`1x4`, `1x8`, etc.).
    FullWorldRing {
        /// Participating world size.
        world_size: usize,
    },
    /// Stationary 2D mesh subgroup partition (e.g., `2x2` tensor-parallel rows `[[0,1],[2,3]]` or data-parallel cols `[[0,2],[1,3]]`).
    SubgroupMesh2D(Box<SubgroupMesh2DTopology>),
}

/// Compile-time precomputed collective schedule attached to [`super::PjrtCoreLoadedExecutable`]
/// (`PrecomputedMeshReplicaSchedule`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrecomputedMeshReplicaSchedule {
    /// Pre-classified per-collective [`PrecomputedReplicaGroupTopology`] entries in program order.
    pub collective_topologies: SmallVec<[PrecomputedReplicaGroupTopology; 4]>,
    /// Optional coalesced dual-collective `pmap` pair `(bundle_idx_a, op_a, bundle_idx_b, op_b)`.
    pub coalesced_dual_pmap_pair:
        Option<(usize, CollectiveReductionOp, usize, CollectiveReductionOp)>,
}

impl PrecomputedMeshReplicaSchedule {
    /// Pre-analyzes `program.instruction_bundles` at `PJRT_Client_Compile` / load time for
    /// `world_size` addressable devices so warm steps perform zero replica-group hash lookups.
    ///
    /// # Arguments
    ///
    /// * `program` - Compiled [`CompiledProgram`] being loaded.
    /// * `world_size` - Addressable replica/partition count (`>= 1`).
    #[must_use]
    pub fn compile_for_program(program: &CompiledProgram, world_size: usize) -> Self {
        let eff_world = world_size.max(1);
        let mut collective_topologies = SmallVec::new();
        let mut ar_ops: SmallVec<[(usize, CollectiveReductionOp); 4]> = SmallVec::new();

        for (b_idx, b) in program.instruction_bundles.iter().enumerate() {
            let is_coll = matches!(
                b.opcode,
                TpuOpCode::AllReduceSumF32
                    | TpuOpCode::AllGather
                    | TpuOpCode::ReduceScatter
                    | TpuOpCode::AllToAll
            );
            if !is_coll {
                continue;
            }
            let topo = Self::classify_replica_groups(&b.attrs.replica_groups, eff_world);
            if b.opcode == TpuOpCode::AllReduceSumF32
                && matches!(topo, PrecomputedReplicaGroupTopology::FullWorldRing { .. })
            {
                ar_ops.push((b_idx, b.attrs.reduce_op_kind));
            }
            collective_topologies.push(topo);
        }

        let coalesced_dual_pmap_pair = if let [(idx_a, op_a), (idx_b, op_b)] = ar_ops.as_slice() {
            Some((*idx_a, *op_a, *idx_b, *op_b))
        } else {
            None
        };

        Self {
            collective_topologies,
            coalesced_dual_pmap_pair,
        }
    }

    /// Classifies a `replica_groups` matrix against `world_size` into [`PrecomputedReplicaGroupTopology`].
    ///
    /// # Arguments
    ///
    /// * `groups` - `replica_groups` matrix from [`crate::compiler::InstructionAttrs`].
    /// * `world_size` - Participating device count (`>= 1`).
    #[must_use]
    pub fn classify_replica_groups(
        groups: &[Vec<usize>],
        world_size: usize,
    ) -> PrecomputedReplicaGroupTopology {
        match groups {
            [] => PrecomputedReplicaGroupTopology::FullWorldRing { world_size },
            [single] if single.len() == world_size => {
                PrecomputedReplicaGroupTopology::FullWorldRing { world_size }
            }
            multi => {
                let g_size = multi.first().map_or(0, Vec::len);
                if g_size > 0 && multi.iter().all(|g| g.len() == g_size) {
                    let mut flat = SmallVec::with_capacity(multi.len() * g_size);
                    for g in multi {
                        for &m in g {
                            flat.push(m);
                        }
                    }
                    PrecomputedReplicaGroupTopology::SubgroupMesh2D(Box::new(
                        SubgroupMesh2DTopology {
                            num_groups: multi.len(),
                            group_size: g_size,
                            flattened_members: flat,
                        },
                    ))
                } else {
                    PrecomputedReplicaGroupTopology::FullWorldRing { world_size }
                }
            }
        }
    }
}

/// Evaluates a coalesced dual-collective `pmap` reduction (`psum` + `pmean` in `#61`, or
/// `pmax` + `pmin` in `#62`) across `replica_shards` in a **single** sense-reversing memory pass.
///
/// # Arguments
///
/// * `replica_shards` - Per-replica `F32` input slices (`len >= 1`, equal element counts).
/// * `first_op` - First [`CollectiveReductionOp`] (`Sum`, `Max`, `Min`, or `Product`).
/// * `first_mean_scale` - When `true`, divides `first_op` output by `replica_shards.len()` (`pmean`).
/// * `second_op` - Second [`CollectiveReductionOp`].
/// * `second_mean_scale` - When `true`, divides `second_op` output by `replica_shards.len()` (`pmean`).
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if `replica_shards` is empty or shard lengths mismatch.
pub fn coalesce_dual_pmap_collectives_f32(
    replica_shards: &[&[f32]],
    first_op: CollectiveReductionOp,
    first_mean_scale: bool,
    second_op: CollectiveReductionOp,
    second_mean_scale: bool,
) -> LibTpuResult<(Vec<f32>, Vec<f32>)> {
    let Some(&head) = replica_shards.first() else {
        return Err(LibTpuError::InvalidArgument {
            parameter: "replica_shards",
            reason: String::from("coalesce_dual_pmap_collectives_f32 requires >= 1 replica shard"),
        });
    };
    let elem_len = head.len();
    if replica_shards.iter().any(|s| s.len() != elem_len) {
        return Err(LibTpuError::InvalidArgument {
            parameter: "replica_shards",
            reason: String::from("Mismatched per-replica shard lengths in dual-pmap collective"),
        });
    }
    let mut out_a = head.to_vec();
    let mut out_b = head.to_vec();
    for &shard in replica_shards.iter().skip(1) {
        for ((a_slot, b_slot), &v) in out_a.iter_mut().zip(out_b.iter_mut()).zip(shard.iter()) {
            *a_slot = apply_scalar_reduction(first_op, *a_slot, v);
            *b_slot = apply_scalar_reduction(second_op, *b_slot, v);
        }
    }
    #[allow(clippy::cast_precision_loss)]
    let inv_n = 1.0_f32 / (replica_shards.len() as f32);
    if first_mean_scale {
        for a_slot in &mut out_a {
            *a_slot *= inv_n;
        }
    }
    if second_mean_scale {
        for b_slot in &mut out_b {
            *b_slot *= inv_n;
        }
    }
    Ok((out_a, out_b))
}

/// Applies a single lane of [`CollectiveReductionOp`] over `(acc, val)`.
///
/// # Arguments
///
/// * `op` - [`CollectiveReductionOp`] discriminant.
/// * `acc` - Running accumulator scalar.
/// * `val` - Incoming replica scalar.
#[inline]
const fn apply_scalar_reduction(op: CollectiveReductionOp, acc: f32, val: f32) -> f32 {
    match op {
        CollectiveReductionOp::Sum => acc + val,
        CollectiveReductionOp::Product => acc * val,
        CollectiveReductionOp::Min => acc.min(val),
        CollectiveReductionOp::Max => acc.max(val),
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! Unit tests for `PrecomputedMeshReplicaSchedule` replica-group classification edge cases.

    use super::*;

    /// Verifies `classify_replica_groups` falls back to `FullWorldRing` when the leading subgroup is empty.
    #[test]
    fn test_classify_replica_groups_empty_leading_subgroup() {
        let empty_leading = [Vec::new(), vec![0_usize, 1]];
        let topo = PrecomputedMeshReplicaSchedule::classify_replica_groups(&empty_leading, 4);
        assert_eq!(
            topo,
            PrecomputedReplicaGroupTopology::FullWorldRing { world_size: 4 }
        );
    }
}
