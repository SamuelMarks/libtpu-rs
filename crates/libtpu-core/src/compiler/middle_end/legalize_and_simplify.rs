//! HLO dot/convolution legalization, algebraic/constant/graph simplifiers, LICM, CSE, DCE,
//! async collective Start/Done conversion, and latency-hiding overlap scheduling.
#![allow(unused_imports)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

use crate::compiler::ast::OPAQUE_WEIGHT_FOLD_SKIP_BYTES;
use crate::compiler::opcode::TpuInstructionBundle;
use crate::error::{LibTpuError, LibTpuResult};
use crate::proto::{
    AlgebraicSimplifierOptionsProto, ConvolutionDimensionNumbers, DotDimensionNumbers,
    HloComputationProto, HloInstructionProto, HloInstructionSequenceProto, HloModuleProto,
    HloScheduleProto, LiteralProto, PaddingConfig, PaddingConfigDimension, PrimitiveType,
    ShapeProto, SourceTarget,
};
use crate::types::SsaValueId;
use std::collections::{BTreeMap, BTreeSet};

/// Maximum dense SSA / HLO instruction ID (`65,536`) backed by flat `O(1)` CSR arrays before
/// spilling sparse high-ID outliers into a compact fallback map.
pub(super) const MAX_DENSE_CSR_SSA_ID: usize = 65_536;

/// Flat `O(N)` [`SsaValueId`]-indexed definition-and-use Compressed Sparse Row (`CSR`) table over
/// lowered [`TpuInstructionBundle`] streams (`SsaSlotDefUseCsr`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SsaSlotDefUseCsr {
    /// Direct `slot -> defining_bundle_idx` lookup table (`u32::MAX` when undefined).
    pub(super) def_bundle_by_slot: Vec<u32>,
    /// CSR row-pointer array of length `def_bundle_by_slot.len() + 1`.
    pub(super) use_offsets: Vec<u32>,
    /// Contiguous flat array of consumer bundle indices partitioned by `use_offsets`.
    pub(super) use_flat_bundles: Vec<u32>,
}

impl SsaSlotDefUseCsr {
    /// Builds a flat `O(N)` [`SsaSlotDefUseCsr`] in two linear sweeps over `bundles`.
    ///
    /// # Arguments
    ///
    /// * `bundles` - Lowered [`TpuInstructionBundle`] stream to index.
    #[must_use]
    pub fn from_bundles(bundles: &[TpuInstructionBundle]) -> Self {
        let mut max_slot = 0_usize;
        let mut total_uses = 0_usize;
        for b in bundles {
            max_slot = max_slot.max(b.output_slot);
            for &st in &b.attrs.while_state_slots {
                max_slot = max_slot.max(st);
            }
            for &op_s in &b.operand_slots {
                max_slot = max_slot.max(op_s);
            }
            total_uses = total_uses.saturating_add(b.operand_slots.len());
        }
        let num_slots = max_slot.saturating_add(1).min(MAX_DENSE_CSR_SSA_ID);
        let mut def_bundle_by_slot = vec![u32::MAX; num_slots];
        let mut counts = vec![0_u32; num_slots];

        for (b_idx, b) in bundles.iter().enumerate() {
            let b_u32 = u32::try_from(b_idx).unwrap_or(u32::MAX);
            if let Some(slot_ref) = def_bundle_by_slot.get_mut(b.output_slot) {
                *slot_ref = b_u32;
            }
            for &st in &b.attrs.while_state_slots {
                if let Some(st_ref) = def_bundle_by_slot.get_mut(st) {
                    *st_ref = b_u32;
                }
            }
            for &op_s in &b.operand_slots {
                if let Some(c_ref) = counts.get_mut(op_s) {
                    *c_ref = c_ref.saturating_add(1);
                }
            }
        }

        let mut use_offsets = Vec::with_capacity(num_slots + 1);
        let mut running = 0_u32;
        use_offsets.push(0);
        for &c in &counts {
            running = running.saturating_add(c);
            use_offsets.push(running);
        }
        let mut cursors = use_offsets.clone();
        let mut use_flat_bundles = vec![0_u32; total_uses.min(running as usize)];
        for (b_idx, b) in bundles.iter().enumerate() {
            let b_u32 = u32::try_from(b_idx).unwrap_or(0);
            for &op_s in &b.operand_slots {
                if let Some(cur) = cursors.get_mut(op_s) {
                    use_flat_bundles
                        .get_mut(*cur as usize)
                        .into_iter()
                        .for_each(|dst| *dst = b_u32);
                    *cur = cur.saturating_add(1);
                }
            }
        }

        Self {
            def_bundle_by_slot,
            use_offsets,
            use_flat_bundles,
        }
    }

    /// Returns the defining bundle index for `ssa_id` in `O(1)` time.
    ///
    /// # Arguments
    ///
    /// * `ssa_id` - Strongly-typed [`SsaValueId`] register slot.
    #[inline]
    #[must_use]
    pub fn def_bundle_index(&self, ssa_id: SsaValueId) -> Option<usize> {
        let raw = *self.def_bundle_by_slot.get(ssa_id.0 as usize)?;
        (raw != u32::MAX).then_some(raw as usize)
    }

    /// Returns the defining bundle index for raw `slot` in `O(1)` time.
    ///
    /// # Arguments
    ///
    /// * `slot` - Raw register slot index reference.
    #[inline]
    #[must_use]
    pub fn get_def(&self, slot: usize) -> Option<usize> {
        let raw = *self.def_bundle_by_slot.get(slot)?;
        (raw != u32::MAX).then_some(raw as usize)
    }

    /// Returns the contiguous slice of consumer bundle indices reading `ssa_id` in `O(1)` time.
    ///
    /// # Arguments
    ///
    /// * `ssa_id` - Strongly-typed [`SsaValueId`] register slot.
    #[inline]
    #[must_use]
    pub fn consumers_of(&self, ssa_id: SsaValueId) -> &[u32] {
        let idx = ssa_id.0 as usize;
        let start = self.use_offsets.get(idx).copied().unwrap_or(0) as usize;
        let end = self.use_offsets.get(idx + 1).copied().unwrap_or(0) as usize;
        self.use_flat_bundles.get(start..end).unwrap_or(&[])
    }
}

/// Flat `O(N)` [`SsaValueId`]-indexed instruction definition-and-use CSR table for an [`HloComputationProto`],
///
/// eliminating `BTreeMap<i64, HloInstructionProto>` deep instruction clones.
#[derive(Debug, Clone)]
pub struct HloDefUseCsrTable {
    /// Dense `instruction_id -> instruction_index` table (`u32::MAX` when absent).
    pub(super) dense_inst_idx: Vec<u32>,
    /// Sparse fallback map for negative or `>= MAX_DENSE_CSR_SSA_ID` instruction IDs.
    pub(super) sparse_inst_idx: BTreeMap<i64, usize>,
    /// CSR row-pointer array over dense `0..dense_inst_idx.len()` IDs.
    pub(super) use_offsets: Vec<u32>,
    /// Contiguous flat array of consumer instruction indices.
    pub(super) use_flat_insts: Vec<u32>,
}

impl HloDefUseCsrTable {
    /// Builds an [`HloDefUseCsrTable`] in `O(N)` time over `instructions` without cloning instructions.
    ///
    /// # Arguments
    ///
    /// * `instructions` - Computation instruction slice to index.
    #[must_use]
    pub fn from_instructions(instructions: &[HloInstructionProto]) -> Self {
        let mut max_dense_id = 0_usize;
        let mut total_dense_uses = 0_usize;
        for inst in instructions {
            if let Ok(uid) = usize::try_from(inst.id)
                && uid < MAX_DENSE_CSR_SSA_ID
            {
                max_dense_id = max_dense_id.max(uid);
            }
            for &op_id in &inst.operand_ids {
                if let Ok(uid) = usize::try_from(op_id)
                    && uid < MAX_DENSE_CSR_SSA_ID
                {
                    max_dense_id = max_dense_id.max(uid);
                    total_dense_uses = total_dense_uses.saturating_add(1);
                }
            }
        }
        let dense_len = if instructions.is_empty() {
            0
        } else {
            max_dense_id.saturating_add(1)
        };
        let mut dense_inst_idx = vec![u32::MAX; dense_len];
        let mut sparse_inst_idx = BTreeMap::new();
        let mut counts = vec![0_u32; dense_len];

        for (idx, inst) in instructions.iter().enumerate() {
            if let Ok(uid) = usize::try_from(inst.id)
                && let Some(slot) = dense_inst_idx.get_mut(uid)
            {
                *slot = u32::try_from(idx).unwrap_or(u32::MAX);
            } else {
                sparse_inst_idx.insert(inst.id, idx);
            }
            for &op_id in &inst.operand_ids {
                if let Ok(uid) = usize::try_from(op_id)
                    && let Some(c_ref) = counts.get_mut(uid)
                {
                    *c_ref = c_ref.saturating_add(1);
                }
            }
        }

        let mut use_offsets = Vec::with_capacity(dense_len + 1);
        let mut running = 0_u32;
        use_offsets.push(0);
        for &c in &counts {
            running = running.saturating_add(c);
            use_offsets.push(running);
        }
        let mut cursors = use_offsets.clone();
        let mut use_flat_insts = vec![0_u32; total_dense_uses.min(running as usize)];
        for (idx, inst) in instructions.iter().enumerate() {
            let idx_u32 = u32::try_from(idx).unwrap_or(0);
            for &op_id in &inst.operand_ids {
                if let Ok(uid) = usize::try_from(op_id)
                    && let Some(cur) = cursors.get_mut(uid)
                {
                    use_flat_insts
                        .get_mut(*cur as usize)
                        .into_iter()
                        .for_each(|dst| *dst = idx_u32);
                    *cur = cur.saturating_add(1);
                }
            }
        }

        Self {
            dense_inst_idx,
            sparse_inst_idx,
            use_offsets,
            use_flat_insts,
        }
    }

    /// Resolves an HLO instruction `id` to its 0-based index in `instructions` in `O(1)` time.
    ///
    /// # Arguments
    ///
    /// * `id` - HLO instruction identifier.
    #[inline]
    #[must_use]
    pub fn instruction_index(&self, id: i64) -> Option<usize> {
        if let Ok(uid) = usize::try_from(id)
            && let Some(&raw) = self.dense_inst_idx.get(uid)
        {
            return (raw != u32::MAX).then_some(raw as usize);
        }
        self.sparse_inst_idx.get(&id).copied()
    }

    /// Returns the contiguous slice of consumer instruction indices reading `ssa_id` in `O(1)` time.
    ///
    /// # Arguments
    ///
    /// * `ssa_id` - Strongly-typed [`SsaValueId`] corresponding to a non-negative HLO instruction ID.
    #[inline]
    #[must_use]
    pub fn consumers_of(&self, ssa_id: SsaValueId) -> &[u32] {
        let idx = ssa_id.0 as usize;
        let start = self.use_offsets.get(idx).copied().unwrap_or(0) as usize;
        let end = self.use_offsets.get(idx + 1).copied().unwrap_or(0) as usize;
        self.use_flat_insts.get(start..end).unwrap_or(&[])
    }
}

/// Canonicalization summary produced by [`DotDecomposerPass`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DotDecomposerReport {
    /// Number of general `dot` instructions decomposed into canonical `[B, M, K] x [B, K, N]` contractions.
    pub decomposed_dots: usize,
    /// Number of auxiliary `transpose` / `reshape` wrapper ops inserted.
    pub inserted_wrappers: usize,
}

/// Canonicalizes arbitrary-rank `dot` / `dot_general` instructions into MXU-ready rank-2 (`[M, K] x [K, N]`) or rank-3 (`[B, M, K] x [B, K, N]`) contractions
///
/// (`DotDecomposerPass`).
#[derive(Debug, Clone, Copy, Default)]
pub struct DotDecomposerPass;

impl DotDecomposerPass {
    /// Runs canonical `dot` decomposition across all computations in `module`.
    ///
    /// # Arguments
    ///
    /// * `module` - Mutable [`HloModuleProto`] whose `dot` instructions are canonicalized.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::CompilationFailed`] if any `DotDimensionNumbers` index is out of bounds.
    pub fn run(&self, module: &mut HloModuleProto) -> LibTpuResult<DotDecomposerReport> {
        let mut report = DotDecomposerReport::default();
        for comp in &mut module.computations {
            decompose_dots_in_computation(comp, &mut report)?;
        }
        Ok(report)
    }
}

/// Decomposes non-canonical `dot` operations inside `comp`.
///
/// # Arguments
///
/// * `comp` - Mutable computation to transform.
/// * `report` - Summary counter accumulator.
#[allow(clippy::too_many_lines)]
pub(super) fn decompose_dots_in_computation(
    comp: &mut HloComputationProto,
    report: &mut DotDecomposerReport,
) -> LibTpuResult<()> {
    let mut next_id = max_instruction_id(comp).saturating_add(1);
    let mut shape_map: BTreeMap<i64, ShapeProto> = comp
        .instructions
        .iter()
        .filter_map(|i| i.shape.as_ref().map(|s| (i.id, s.clone())))
        .collect();
    let original = std::mem::take(&mut comp.instructions);
    let mut out = Vec::with_capacity(original.len() * 2);
    let mut remap: BTreeMap<i64, i64> = BTreeMap::new();

    for mut inst in original {
        rewrite_operands(&mut inst, &remap);
        if inst.opcode != "dot" || inst.operand_ids.len() < 2 {
            out.push(inst);
            continue;
        }
        let lhs_id = inst.operand_ids.first().copied().unwrap_or(0);
        let rhs_id = inst.operand_ids.get(1).copied().unwrap_or(0);
        let lhs_shape = shape_map.get(&lhs_id).cloned().unwrap_or_default();
        let rhs_shape = shape_map.get(&rhs_id).cloned().unwrap_or_default();
        let dnums = inst
            .dot_dimension_numbers
            .clone()
            .unwrap_or_else(|| DotDimensionNumbers {
                lhs_contracting_dimensions: vec![1],
                rhs_contracting_dimensions: vec![0],
                lhs_batch_dimensions: Vec::new(),
                rhs_batch_dimensions: Vec::new(),
            });
        validate_dot_dims(
            &dnums,
            lhs_shape.dimensions.len(),
            rhs_shape.dimensions.len(),
        )?;

        if is_canonical_dot(&dnums, &lhs_shape, &rhs_shape) {
            if inst.dot_dimension_numbers.is_none() {
                inst.dot_dimension_numbers = Some(dnums);
            }
            out.push(inst);
            continue;
        }

        let elem_ty = inst
            .shape
            .as_ref()
            .map_or(lhs_shape.element_type, |s| s.element_type);
        let orig_out_shape = inst.shape.clone().unwrap_or_default();

        let (left_canon_id, batch_ext, m_ext, k_ext, lhs_wraps) = canonicalize_dot_operand(
            lhs_id,
            &lhs_shape,
            &dnums.lhs_batch_dimensions,
            &dnums.lhs_contracting_dimensions,
            true,
            &mut next_id,
            &mut out,
        );
        let (right_canon_id, _, n_ext, _, rhs_wraps) = canonicalize_dot_operand(
            rhs_id,
            &rhs_shape,
            &dnums.rhs_batch_dimensions,
            &dnums.rhs_contracting_dimensions,
            false,
            &mut next_id,
            &mut out,
        );
        report.inserted_wrappers = report
            .inserted_wrappers
            .saturating_add(lhs_wraps + rhs_wraps);

        let (dot_dims, canon_dnums) = if dnums.lhs_batch_dimensions.is_empty() {
            let _ = k_ext;
            (
                vec![m_ext, n_ext],
                DotDimensionNumbers {
                    lhs_batch_dimensions: Vec::new(),
                    rhs_batch_dimensions: Vec::new(),
                    lhs_contracting_dimensions: vec![1],
                    rhs_contracting_dimensions: vec![0],
                },
            )
        } else {
            (
                vec![batch_ext, m_ext, n_ext],
                DotDimensionNumbers {
                    lhs_batch_dimensions: vec![0],
                    rhs_batch_dimensions: vec![0],
                    lhs_contracting_dimensions: vec![2],
                    rhs_contracting_dimensions: vec![1],
                },
            )
        };

        let dot_id = alloc_id(&mut next_id);
        let dot_shape = make_tensor_shape(elem_ty, dot_dims.clone());
        let orig_id = inst.id;
        inst.id = dot_id;
        inst.name = format!("{}_canon_dot", inst.name);
        inst.operand_ids = vec![left_canon_id, right_canon_id];
        inst.dot_dimension_numbers = Some(canon_dnums);
        inst.shape = Some(dot_shape.clone());
        shape_map.insert(dot_id, dot_shape);
        out.push(inst);

        report.decomposed_dots = report.decomposed_dots.saturating_add(1);
        let needs_out_reshape =
            !orig_out_shape.dimensions.is_empty() && orig_out_shape.dimensions != dot_dims;
        let final_id = if needs_out_reshape {
            let reshape_id = alloc_id(&mut next_id);
            shape_map.insert(reshape_id, orig_out_shape.clone());
            out.push(HloInstructionProto {
                id: reshape_id,
                name: format!("dot_out_reshape_{reshape_id}"),
                opcode: String::from("reshape"),
                shape: Some(orig_out_shape),
                operand_ids: vec![dot_id],
                ..HloInstructionProto::default()
            });
            report.inserted_wrappers = report.inserted_wrappers.saturating_add(1);
            reshape_id
        } else {
            dot_id
        };
        remap.insert(orig_id, final_id);
        if comp.root_id == orig_id {
            comp.root_id = final_id;
        }
    }

    comp.instructions = out;
    Ok(())
}

/// Checks whether a `dot` operand pair is already in canonical rank-2 `[M, K] x [K, N]` or rank-3 `[B, M, K] x [B, K, N]` form.
///
/// # Arguments
///
/// * `dnums` - Dot dimension numbers.
/// * `lhs` - LHS operand shape.
/// * `rhs` - RHS operand shape.
pub(super) fn is_canonical_dot(
    dnums: &DotDimensionNumbers,
    lhs: &ShapeProto,
    rhs: &ShapeProto,
) -> bool {
    if dnums.lhs_batch_dimensions.is_empty() {
        let ranks_ok = lhs.dimensions.len() == 2 && rhs.dimensions.len() == 2;
        ranks_ok
            && dnums.lhs_contracting_dimensions == [1]
            && dnums.rhs_contracting_dimensions == [0]
    } else {
        let ranks_ok = lhs.dimensions.len() == 3 && rhs.dimensions.len() == 3;
        let batch_ok = dnums.lhs_batch_dimensions == [0] && dnums.rhs_batch_dimensions == [0];
        let contract_ok =
            dnums.lhs_contracting_dimensions == [2] && dnums.rhs_contracting_dimensions == [1];
        ranks_ok && batch_ok && contract_ok
    }
}

/// Validates that all batch and contracting dimension indices in `dnums` lie within operand ranks.
///
/// # Arguments
///
/// * `dnums` - Dot dimension numbers to check.
/// * `lhs_rank` - Rank of LHS operand.
/// * `rhs_rank` - Rank of RHS operand.
pub(super) fn validate_dot_dims(
    dnums: &DotDimensionNumbers,
    lhs_rank: usize,
    rhs_rank: usize,
) -> LibTpuResult<()> {
    let lr = i64::try_from(lhs_rank).unwrap_or(0);
    let rr = i64::try_from(rhs_rank).unwrap_or(0);
    let lhs_invalid = dnums
        .lhs_batch_dimensions
        .iter()
        .chain(dnums.lhs_contracting_dimensions.iter())
        .any(|&d| !(0..lr).contains(&d));
    let rhs_invalid = dnums
        .rhs_batch_dimensions
        .iter()
        .chain(dnums.rhs_contracting_dimensions.iter())
        .any(|&d| !(0..rr).contains(&d));
    if lhs_invalid || rhs_invalid {
        return Err(LibTpuError::CompilationFailed {
            reason: format!("Out-of-bounds DotDimensionNumbers for ranks ({lhs_rank}, {rhs_rank})"),
        });
    }
    Ok(())
}

/// Permutes and collapses `op_id` into `[B, Free, Contract]` (LHS) or `[B, Contract, Free]` (RHS).
///
/// # Arguments
///
/// * `op_id` - Input operand instruction ID.
/// * `shape` - Input operand shape.
/// * `batch_dims` - Batch dimension indices.
/// * `contract_dims` - Contracting dimension indices.
/// * `is_lhs` - True for LHS (`[B, M, K]`), false for RHS (`[B, K, N]`).
/// * `next_id` - Instruction ID counter.
/// * `out` - Output instruction buffer.
#[allow(clippy::too_many_lines)]
pub(super) fn canonicalize_dot_operand(
    op_id: i64,
    shape: &ShapeProto,
    batch_dims: &[i64],
    contract_dims: &[i64],
    is_lhs: bool,
    next_id: &mut i64,
    out: &mut Vec<HloInstructionProto>,
) -> (i64, i64, i64, i64, usize) {
    let rank = shape.dimensions.len();
    let free_dims: Vec<i64> = (0..rank)
        .filter_map(|d| {
            let di = i64::try_from(d).unwrap_or(0);
            (!batch_dims.contains(&di) && !contract_dims.contains(&di)).then_some(di)
        })
        .collect();

    let mut perm = Vec::with_capacity(rank);
    perm.extend_from_slice(batch_dims);
    if is_lhs {
        perm.extend_from_slice(&free_dims);
        perm.extend_from_slice(contract_dims);
    } else {
        perm.extend_from_slice(contract_dims);
        perm.extend_from_slice(&free_dims);
    }

    let dim_product = |indices: &[i64]| -> i64 {
        indices.iter().fold(1_i64, |acc, &idx| {
            let ext = usize::try_from(idx)
                .ok()
                .and_then(|u| shape.dimensions.get(u).copied())
                .unwrap_or(1)
                .max(1);
            acc.saturating_mul(ext)
        })
    };
    let batch_ext = dim_product(batch_dims);
    let free_ext = dim_product(&free_dims);
    let contract_ext = dim_product(contract_dims);

    let mut cur_id = op_id;
    let mut wraps = 0_usize;
    let is_identity_perm = perm
        .iter()
        .enumerate()
        .all(|(i, &p)| usize::try_from(p).ok() == Some(i));
    if !is_identity_perm {
        let tr_dims: Vec<i64> = perm
            .iter()
            .map(|&p| {
                usize::try_from(p)
                    .ok()
                    .and_then(|u| shape.dimensions.get(u).copied())
                    .unwrap_or(1)
            })
            .collect();
        let tr_id = alloc_id(next_id);
        out.push(HloInstructionProto {
            id: tr_id,
            name: format!("dot_op_transpose_{tr_id}"),
            opcode: String::from("transpose"),
            shape: Some(make_tensor_shape(shape.element_type, tr_dims)),
            operand_ids: vec![cur_id],
            dimensions: perm,
            ..HloInstructionProto::default()
        });
        cur_id = tr_id;
        wraps = wraps.saturating_add(1);
    }

    let target_dims = if batch_dims.is_empty() {
        if is_lhs {
            vec![free_ext, contract_ext]
        } else {
            vec![contract_ext, free_ext]
        }
    } else if is_lhs {
        vec![batch_ext, free_ext, contract_ext]
    } else {
        vec![batch_ext, contract_ext, free_ext]
    };

    let rs_id = alloc_id(next_id);
    out.push(HloInstructionProto {
        id: rs_id,
        name: format!("dot_op_reshape_{rs_id}"),
        opcode: String::from("reshape"),
        shape: Some(make_tensor_shape(shape.element_type, target_dims)),
        operand_ids: vec![cur_id],
        ..HloInstructionProto::default()
    });
    wraps = wraps.saturating_add(1);
    (rs_id, batch_ext, free_ext, contract_ext, wraps)
}

/// Summary report emitted by [`ConvolutionLegalizerPass`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ConvolutionLegalizerReport {
    /// Number of `convolution` instructions lowered into `pad` + `im2col` + MXU `dot`.
    pub legalized_convolutions: usize,
    /// Number of spatial `pad` ops inserted before `im2col`.
    pub inserted_pads: usize,
    /// Number of spatial halo `collective-permute` ops inserted for sharded convolutions.
    pub inserted_halo_exchanges: usize,
}

/// Lowers general `convolution` (`conv_general_dilated`) ops into MXU `dot` contractions.
///
/// Synthesizes VMEM `pad`, optional spatial halo `collective-permute`, and `im2col` `reshape`s.
#[derive(Debug, Clone, Copy, Default)]
pub struct ConvolutionLegalizerPass {
    /// Number of spatial SPMD partitions used to determine whether halo exchange is synthesized.
    pub num_partitions: usize,
}

impl ConvolutionLegalizerPass {
    /// Constructs a [`ConvolutionLegalizerPass`] for `num_partitions` devices.
    ///
    /// # Arguments
    ///
    /// * `num_partitions` - Number of SPMD partitions (`> 1` enables spatial halo exchange when sharded).
    #[must_use]
    pub const fn new(num_partitions: usize) -> Self {
        Self { num_partitions }
    }

    /// Lowers `convolution` instructions across all computations in `module`.
    ///
    /// # Arguments
    ///
    /// * `module` - Mutable [`HloModuleProto`] to legalize in-place.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::CompilationFailed`] if a `convolution` has fewer than 2 operands.
    pub fn run(&self, module: &mut HloModuleProto) -> LibTpuResult<ConvolutionLegalizerReport> {
        let mut report = ConvolutionLegalizerReport::default();
        for comp in &mut module.computations {
            self.legalize_in_computation(comp, &mut report)?;
        }
        Ok(report)
    }

    /// Lowers `convolution` ops within a single [`HloComputationProto`].
    ///
    /// # Arguments
    ///
    /// * `comp` - Mutable computation to transform.
    /// * `report` - Summary counter accumulator.
    #[allow(clippy::too_many_lines)]
    pub(super) fn legalize_in_computation(
        self,
        comp: &mut HloComputationProto,
        report: &mut ConvolutionLegalizerReport,
    ) -> LibTpuResult<()> {
        let mut next_id = max_instruction_id(comp).saturating_add(1);
        let shape_map: BTreeMap<i64, ShapeProto> = comp
            .instructions
            .iter()
            .filter_map(|i| i.shape.as_ref().map(|s| (i.id, s.clone())))
            .collect();
        let original = std::mem::take(&mut comp.instructions);
        let mut out = Vec::with_capacity(original.len() * 3);
        let mut remap: BTreeMap<i64, i64> = BTreeMap::new();

        for mut inst in original {
            rewrite_operands(&mut inst, &remap);
            if inst.opcode != "convolution" {
                out.push(inst);
                continue;
            }
            if inst.operand_ids.len() < 2 {
                return Err(LibTpuError::CompilationFailed {
                    reason: format!("Convolution '{}' requires 2 operands", inst.name),
                });
            }
            let lhs_id = inst.operand_ids.first().copied().unwrap_or(0);
            let rhs_id = inst.operand_ids.get(1).copied().unwrap_or(0);
            let lhs_shape = shape_map.get(&lhs_id).cloned().unwrap_or_default();
            let rhs_shape = shape_map.get(&rhs_id).cloned().unwrap_or_default();
            let out_shape = inst.shape.clone().unwrap_or_else(|| lhs_shape.clone());
            let elem_ty = out_shape.element_type;

            let cdims = inst
                .convolution_dimension_numbers
                .clone()
                .unwrap_or_else(|| default_conv_dnums(lhs_shape.dimensions.len()));
            let mut cur_lhs_id = lhs_id;
            let mut cur_lhs_dims = lhs_shape.dimensions;

            let spatially_sharded = self.num_partitions > 1
                && inst.sharding.as_ref().is_some_and(|sh| {
                    cdims.input_spatial_dimensions.iter().any(|&sd| {
                        usize::try_from(sd)
                            .ok()
                            .and_then(|u| sh.tile_assignment_dimensions.get(u).copied())
                            .unwrap_or(1)
                            > 1
                    })
                });
            if spatially_sharded {
                let n = i64::try_from(self.num_partitions).unwrap_or(1);
                let halo_id = alloc_id(&mut next_id);
                out.push(HloInstructionProto {
                    id: halo_id,
                    name: format!("{}_halo_exchange", inst.name),
                    opcode: String::from("collective-permute"),
                    shape: Some(make_tensor_shape(elem_ty, cur_lhs_dims.clone())),
                    operand_ids: vec![cur_lhs_id],
                    source_target_pairs: (0..n)
                        .map(|s| SourceTarget {
                            source: s,
                            target: (s + 1).rem_euclid(n),
                        })
                        .collect(),
                    channel_id: halo_id,
                    ..HloInstructionProto::default()
                });
                cur_lhs_id = halo_id;
                report.inserted_halo_exchanges = report.inserted_halo_exchanges.saturating_add(1);
            }

            if let Some(win) = inst.window.as_ref().filter(|w| {
                w.dimensions.iter().any(|wd| {
                    (wd.padding_low.abs() + wd.padding_high.abs()) > 0 || wd.base_dilation > 1
                })
            }) {
                let zero_id = alloc_id(&mut next_id);
                out.push(HloInstructionProto {
                    id: zero_id,
                    name: format!("{}_pad_zero", inst.name),
                    opcode: String::from("constant"),
                    shape: Some(make_tensor_shape(elem_ty, Vec::new())),
                    literal: Some(LiteralProto {
                        shape: Some(make_tensor_shape(elem_ty, Vec::new())),
                        f32s: vec![0.0],
                        ..LiteralProto::default()
                    }),
                    ..HloInstructionProto::default()
                });
                let mut pad_dims = vec![
                    PaddingConfigDimension {
                        edge_padding_low: 0,
                        edge_padding_high: 0,
                        interior_padding: 0,
                    };
                    cur_lhs_dims.len()
                ];
                for (w_idx, &sp_dim) in cdims.input_spatial_dimensions.iter().enumerate() {
                    let u_opt = usize::try_from(sp_dim).ok();
                    if let (Some(u_dim), Some(wd)) = (u_opt, win.dimensions.get(w_idx)) {
                        let interior = (wd.base_dilation - 1).max(0);
                        pad_dims.get_mut(u_dim).into_iter().for_each(|pd| {
                            pd.edge_padding_low = wd.padding_low;
                            pd.edge_padding_high = wd.padding_high;
                            pd.interior_padding = interior;
                        });
                        cur_lhs_dims.get_mut(u_dim).into_iter().for_each(|d_mut| {
                            let gaps = (*d_mut - 1).max(0).saturating_mul(interior);
                            *d_mut = (*d_mut)
                                .saturating_add(wd.padding_low)
                                .saturating_add(wd.padding_high)
                                .saturating_add(gaps);
                        });
                    }
                }
                let pad_id = alloc_id(&mut next_id);
                out.push(HloInstructionProto {
                    id: pad_id,
                    name: format!("{}_vmem_pad", inst.name),
                    opcode: String::from("pad"),
                    shape: Some(make_tensor_shape(elem_ty, cur_lhs_dims.clone())),
                    operand_ids: vec![cur_lhs_id, zero_id],
                    padding_config: Some(PaddingConfig {
                        dimensions: pad_dims,
                    }),
                    ..HloInstructionProto::default()
                });
                cur_lhs_id = pad_id;
                report.inserted_pads = report.inserted_pads.saturating_add(1);
            }

            let cout_dim = usize::try_from(cdims.output_feature_dimension).unwrap_or(0);
            let n_cols = out_shape
                .dimensions
                .get(cout_dim)
                .copied()
                .unwrap_or(1)
                .max(1);
            let total_out_elems = out_shape
                .dimensions
                .iter()
                .fold(1_i64, |acc, &d| acc.saturating_mul(d.max(1)));
            let m_rows = (total_out_elems / n_cols).max(1);
            let total_rhs_elems = rhs_shape
                .dimensions
                .iter()
                .fold(1_i64, |acc, &d| acc.saturating_mul(d.max(1)));
            let k_contract = (total_rhs_elems / n_cols).max(1);

            let im2col_id = alloc_id(&mut next_id);
            out.push(HloInstructionProto {
                id: im2col_id,
                name: format!("{}_im2col", inst.name),
                opcode: String::from("reshape"),
                shape: Some(make_tensor_shape(elem_ty, vec![m_rows, k_contract])),
                operand_ids: vec![cur_lhs_id],
                ..HloInstructionProto::default()
            });

            let kern_id = alloc_id(&mut next_id);
            out.push(HloInstructionProto {
                id: kern_id,
                name: format!("{}_kernel_2d", inst.name),
                opcode: String::from("reshape"),
                shape: Some(make_tensor_shape(elem_ty, vec![k_contract, n_cols])),
                operand_ids: vec![rhs_id],
                ..HloInstructionProto::default()
            });

            let dot_id = alloc_id(&mut next_id);
            out.push(HloInstructionProto {
                id: dot_id,
                name: format!("{}_mxu_dot", inst.name),
                opcode: String::from("dot"),
                shape: Some(make_tensor_shape(elem_ty, vec![m_rows, n_cols])),
                operand_ids: vec![im2col_id, kern_id],
                dot_dimension_numbers: Some(DotDimensionNumbers {
                    lhs_contracting_dimensions: vec![1],
                    rhs_contracting_dimensions: vec![0],
                    lhs_batch_dimensions: Vec::new(),
                    rhs_batch_dimensions: Vec::new(),
                }),
                precision_config: inst.precision_config.clone(),
                ..HloInstructionProto::default()
            });

            let reshape_out_id = alloc_id(&mut next_id);
            let orig_id = inst.id;
            out.push(HloInstructionProto {
                id: reshape_out_id,
                name: format!("{}_out_reshape", inst.name),
                opcode: String::from("reshape"),
                shape: Some(out_shape),
                operand_ids: vec![dot_id],
                ..HloInstructionProto::default()
            });

            remap.insert(orig_id, reshape_out_id);
            if comp.root_id == orig_id {
                comp.root_id = reshape_out_id;
            }
            report.legalized_convolutions = report.legalized_convolutions.saturating_add(1);
        }

        comp.instructions = out;
        Ok(())
    }
}

/// Constructs NHWC-style default [`ConvolutionDimensionNumbers`] for a given tensor `rank`.
///
/// # Arguments
///
/// * `rank` - Rank of the convolution input tensor.
pub(super) fn default_conv_dnums(rank: usize) -> ConvolutionDimensionNumbers {
    let sp_count = rank.saturating_sub(2);
    let spatial: Vec<i64> = (1..=sp_count)
        .map(|i| i64::try_from(i).unwrap_or(1))
        .collect();
    let feat = i64::try_from(rank.saturating_sub(1)).unwrap_or(1);
    ConvolutionDimensionNumbers {
        input_batch_dimension: 0,
        input_feature_dimension: feat,
        input_spatial_dimensions: spatial.clone(),
        kernel_input_feature_dimension: i64::try_from(sp_count).unwrap_or(0),
        kernel_output_feature_dimension: feat,
        kernel_spatial_dimensions: (0..sp_count)
            .map(|i| i64::try_from(i).unwrap_or(0))
            .collect(),
        output_batch_dimension: 0,
        output_feature_dimension: feat,
        output_spatial_dimensions: spatial,
    }
}

/// `AlgebraicSimplifierPass`, `ConstantFoldingPass`, and broadcast/reshape/transpose/tuple passes.
///
mod algebraic_const_simplifier;
pub use self::algebraic_const_simplifier::*;
/// Loop-invariant code motion, `HloCsePass`, `HloDcePass`, async collectives, and latency hiding.
///
mod licm_cse_dce_async;
pub use self::licm_cse_dce_async::*;
/// `SlicedDiagonalDotPass`, `BitVectorSlotLiveness`, dead-bundle DCE, and `IrFunction`.
///
mod diagonal_bitvec_ir;
pub use self::diagonal_bitvec_ir::*;

/// Unit tests for HLO legalization, algebraic/constant simplifiers, CSE, DCE, and CSR tables.
///
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
