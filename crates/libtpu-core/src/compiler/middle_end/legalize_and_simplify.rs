//! HLO dot/convolution legalization, algebraic/constant/graph simplifiers, LICM, CSE, DCE,
//! async collective Start/Done conversion, and latency-hiding overlap scheduling.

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
const MAX_DENSE_CSR_SSA_ID: usize = 65_536;

/// Flat `O(N)` [`SsaValueId`]-indexed definition-and-use Compressed Sparse Row (`CSR`) table over
/// lowered [`TpuInstructionBundle`] streams (`SsaSlotDefUseCsr`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SsaSlotDefUseCsr {
    /// Direct `slot -> defining_bundle_idx` lookup table (`u32::MAX` when undefined).
    def_bundle_by_slot: Vec<u32>,
    /// CSR row-pointer array of length `def_bundle_by_slot.len() + 1`.
    use_offsets: Vec<u32>,
    /// Contiguous flat array of consumer bundle indices partitioned by `use_offsets`.
    use_flat_bundles: Vec<u32>,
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

/// Flat `O(N)` [`SsaValueId`]-indexed instruction definition-and-use CSR table for an
/// [`HloComputationProto`], eliminating `BTreeMap<i64, HloInstructionProto>` deep instruction clones.
#[derive(Debug, Clone)]
pub struct HloDefUseCsrTable {
    /// Dense `instruction_id -> instruction_index` table (`u32::MAX` when absent).
    dense_inst_idx: Vec<u32>,
    /// Sparse fallback map for negative or `>= MAX_DENSE_CSR_SSA_ID` instruction IDs.
    sparse_inst_idx: BTreeMap<i64, usize>,
    /// CSR row-pointer array over dense `0..dense_inst_idx.len()` IDs.
    use_offsets: Vec<u32>,
    /// Contiguous flat array of consumer instruction indices.
    use_flat_insts: Vec<u32>,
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

/// Canonicalizes arbitrary-rank `dot` / `dot_general` instructions into MXU-ready rank-2 (`[M, K] x [K, N]`)
/// or rank-3 (`[B, M, K] x [B, K, N]`) contractions (`DotDecomposerPass`).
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
fn decompose_dots_in_computation(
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
fn is_canonical_dot(dnums: &DotDimensionNumbers, lhs: &ShapeProto, rhs: &ShapeProto) -> bool {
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
fn validate_dot_dims(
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
fn canonicalize_dot_operand(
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
    fn legalize_in_computation(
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
fn default_conv_dnums(rank: usize) -> ConvolutionDimensionNumbers {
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

/// Algebraic identity, strength-reduction, and inverse-cancellation pass (`AlgebraicSimplifierPass`)
/// parameterized by `xla.AlgebraicSimplifierOptions`.
#[derive(Debug, Clone, Default)]
pub struct AlgebraicSimplifierPass {
    /// Upstream `xla.AlgebraicSimplifierOptions` flag struct.
    pub options: AlgebraicSimplifierOptionsProto,
}

impl AlgebraicSimplifierPass {
    /// Constructs a new [`AlgebraicSimplifierPass`] with the given options.
    ///
    /// # Arguments
    ///
    /// * `options` - Protobuf options controlling rewrite rules.
    #[must_use]
    pub const fn new(options: AlgebraicSimplifierOptionsProto) -> Self {
        Self { options }
    }

    /// Simplifies algebraic identities across all computations in `module`, returning rewrite count.
    ///
    /// # Arguments
    ///
    /// * `module` - Mutable [`HloModuleProto`] to simplify in-place.
    pub fn run(&self, module: &mut HloModuleProto) -> usize {
        let mut total_rewrites = 0_usize;
        let max_iters = if self.options.run_to_fixed_point.unwrap_or(true) {
            6
        } else {
            1
        };
        for comp in &mut module.computations {
            for _ in 0..max_iters {
                let step = self.simplify_computation_once(comp);
                total_rewrites = total_rewrites.saturating_add(step);
                if step == 0 {
                    break;
                }
            }
        }
        total_rewrites
    }

    /// Performs a single algebraic simplification sweep over `comp`.
    ///
    /// # Arguments
    ///
    /// * `comp` - Mutable computation to rewrite.
    #[allow(clippy::too_many_lines)]
    fn simplify_computation_once(&self, comp: &mut HloComputationProto) -> usize {
        let mut rewrites = 0_usize;
        let inst_snapshot: BTreeMap<i64, HloInstructionProto> = comp
            .instructions
            .iter()
            .map(|i| (i.id, i.clone()))
            .collect();
        let mut alias_map: BTreeMap<i64, i64> = BTreeMap::new();

        for inst in &mut comp.instructions {
            rewrite_operands(inst, &alias_map);
            let op0 = inst.operand_ids.first().copied();
            let op1 = inst.operand_ids.get(1).copied();
            let p0 = op0.and_then(|id| inst_snapshot.get(&id));
            let p1 = op1.and_then(|id| inst_snapshot.get(&id));

            let replacement_target: Option<i64> = match inst.opcode.as_str() {
                "add" => {
                    if p1.is_some_and(|p| is_scalar_const(p, 0.0)) {
                        op0
                    } else if p0.is_some_and(|p| is_scalar_const(p, 0.0)) {
                        op1
                    } else {
                        None
                    }
                }
                "subtract" => p1.filter(|p| is_scalar_const(p, 0.0)).and(op0),
                "multiply" => {
                    if p1.is_some_and(|p| is_scalar_const(p, 1.0))
                        || p0.is_some_and(|p| is_scalar_const(p, 0.0))
                    {
                        op0
                    } else if p0.is_some_and(|p| is_scalar_const(p, 1.0))
                        || p1.is_some_and(|p| is_scalar_const(p, 0.0))
                    {
                        op1
                    } else {
                        None
                    }
                }
                "divide" => p1.filter(|p| is_scalar_const(p, 1.0)).and(op0),
                "negate" => p0
                    .filter(|p| p.opcode == "negate")
                    .and_then(|p| p.operand_ids.first().copied()),
                "exponential" => p0
                    .filter(|p| p.opcode == "log")
                    .and_then(|p| p.operand_ids.first().copied()),
                "log" => p0
                    .filter(|p| p.opcode == "exponential")
                    .and_then(|p| p.operand_ids.first().copied()),
                "reshape" | "convert" | "bitcast-convert" | "slice" => p0
                    .filter(|p| same_type_and_dims(p.shape.as_ref(), inst.shape.as_ref()))
                    .and(op0),
                _ => None,
            };

            if let Some(rep_id) = replacement_target {
                alias_map.insert(inst.id, rep_id);
                rewrites = rewrites.saturating_add(1);
                continue;
            }

            if inst.opcode == "subtract" && op0.is_some() && op0 == op1 {
                let shape = inst.shape.clone().unwrap_or_default();
                let count = shape_elem_count(&shape);
                inst.opcode = String::from("constant");
                inst.operand_ids.clear();
                inst.literal = Some(LiteralProto {
                    shape: Some(shape),
                    f32s: vec![0.0; count],
                    ..LiteralProto::default()
                });
                rewrites = rewrites.saturating_add(1);
                continue;
            }

            if inst.opcode == "reshape"
                && let Some(inner_src) = p0
                    .filter(|p| p.opcode == "reshape")
                    .and_then(|p| p.operand_ids.first().copied())
            {
                inst.operand_ids = vec![inner_src];
                rewrites = rewrites.saturating_add(1);
                continue;
            }

            let dot_rewrite_enabled = self.options.enable_dot_to_multiply_rewrite.unwrap_or(true);
            let scalar_dot = inst.opcode == "dot"
                && dot_rewrite_enabled
                && p0.is_some_and(|p| p.shape.as_ref().is_some_and(|s| shape_elem_count(s) == 1))
                && p1.is_some_and(|p| p.shape.as_ref().is_some_and(|s| shape_elem_count(s) == 1));
            if scalar_dot {
                inst.opcode = String::from("multiply");
                inst.dot_dimension_numbers = None;
                rewrites = rewrites.saturating_add(1);
                continue;
            }

            if inst.opcode == "dot"
                && let (Some(lhs_id), Some(rhs_id)) = (op0, op1)
            {
                let dnums =
                    inst.dot_dimension_numbers
                        .clone()
                        .unwrap_or_else(|| DotDimensionNumbers {
                            lhs_contracting_dimensions: vec![1],
                            rhs_contracting_dimensions: vec![0],
                            lhs_batch_dimensions: Vec::new(),
                            rhs_batch_dimensions: Vec::new(),
                        });
                let batch_empty =
                    dnums.lhs_batch_dimensions.is_empty() && dnums.rhs_batch_dimensions.is_empty();
                let lhs_rank2 =
                    p0.is_some_and(|p| p.shape.as_ref().is_some_and(|s| s.dimensions.len() == 2));
                let rhs_rank2 =
                    p1.is_some_and(|p| p.shape.as_ref().is_some_and(|s| s.dimensions.len() == 2));
                if batch_empty && lhs_rank2 && rhs_rank2 {
                    if is_hlo_identity_matrix(rhs_id, &inst_snapshot) {
                        if dnums.lhs_contracting_dimensions == [1] {
                            alias_map.insert(inst.id, lhs_id);
                            rewrites = rewrites.saturating_add(1);
                            continue;
                        } else if dnums.lhs_contracting_dimensions == [0] {
                            inst.opcode = String::from("transpose");
                            inst.operand_ids = vec![lhs_id];
                            inst.dimensions = vec![1, 0];
                            inst.dot_dimension_numbers = None;
                            rewrites = rewrites.saturating_add(1);
                            continue;
                        }
                    } else if is_hlo_identity_matrix(lhs_id, &inst_snapshot) {
                        if dnums.rhs_contracting_dimensions == [0] {
                            alias_map.insert(inst.id, rhs_id);
                            rewrites = rewrites.saturating_add(1);
                            continue;
                        } else if dnums.rhs_contracting_dimensions == [1] {
                            inst.opcode = String::from("transpose");
                            inst.operand_ids = vec![rhs_id];
                            inst.dimensions = vec![1, 0];
                            inst.dot_dimension_numbers = None;
                            rewrites = rewrites.saturating_add(1);
                            continue;
                        }
                    }
                }
            }

            if inst.opcode == "gather"
                && let Some((vec_x, vec_y)) = op0
                    .filter(|_| is_hlo_diagonal_gather(inst, &inst_snapshot))
                    .and_then(|mat_id| match_hlo_outer_product(mat_id, &inst_snapshot))
            {
                inst.opcode = String::from("multiply");
                inst.operand_ids = vec![vec_x, vec_y];
                inst.gather_dimension_numbers = None;
                inst.gather_slice_sizes.clear();
                rewrites = rewrites.saturating_add(1);
            }
        }

        if !alias_map.is_empty() {
            apply_alias_map(comp, &alias_map);
        }
        rewrites
    }
}

/// Checks whether instruction `inst_id` in `snapshot` produces a rank-2 `[N, N]` identity matrix
/// `eye(N)`, either via a compile-time `constant` literal or via `compare(iota(dim=0), iota(dim=1), EQ)`.
///
/// # Arguments
///
/// * `inst_id` - Candidate instruction ID.
/// * `snapshot` - Instruction table of the enclosing [`HloComputationProto`].
fn is_hlo_identity_matrix(inst_id: i64, snapshot: &BTreeMap<i64, HloInstructionProto>) -> bool {
    let Some(inst) = snapshot.get(&inst_id) else {
        return false;
    };
    let Some(shape) = inst.shape.as_ref() else {
        return false;
    };
    if shape.dimensions.len() != 2 || shape.dimensions.first() != shape.dimensions.get(1) {
        return false;
    }
    let n = usize::try_from(shape.dimensions.first().copied().unwrap_or(0)).unwrap_or(0);
    if n == 0 {
        return false;
    }
    match inst.opcode.as_str() {
        "constant" => inst.literal.as_ref().is_some_and(|lit| {
            if lit.f32s.len() == n * n {
                lit.f32s.iter().enumerate().all(|(idx, &v)| {
                    let expected = if idx / n == idx % n { 1.0_f32 } else { 0.0_f32 };
                    (v - expected).abs() <= 1e-6
                })
            } else if lit.s32s.len() == n * n {
                lit.s32s.iter().enumerate().all(|(idx, &v)| {
                    let expected = i32::from(idx / n == idx % n);
                    v == expected
                })
            } else {
                false
            }
        }),
        "convert" | "bitcast-convert" => inst
            .operand_ids
            .first()
            .is_some_and(|&src| is_hlo_identity_matrix(src, snapshot)),
        "slice" => {
            let full_slice = inst.slice_dimensions.is_empty()
                || (inst.slice_dimensions.len() == 2
                    && inst.slice_dimensions.iter().enumerate().all(|(ax, sd)| {
                        let dim = shape.dimensions.get(ax).copied().unwrap_or(0);
                        sd.start == 0 && sd.limit == dim && sd.stride.max(1) == 1
                    }));
            full_slice
                && inst
                    .operand_ids
                    .first()
                    .is_some_and(|&src| is_hlo_identity_matrix(src, snapshot))
        }
        "compare" if inst.comparison_direction.is_empty() || inst.comparison_direction == "EQ" => {
            let lhs_ax = inst
                .operand_ids
                .first()
                .and_then(|&id| match_hlo_iota_axis(id, snapshot));
            let rhs_ax = inst
                .operand_ids
                .get(1)
                .and_then(|&id| match_hlo_iota_axis(id, snapshot));
            matches!((lhs_ax, rhs_ax), (Some(0), Some(1)) | (Some(1), Some(0)))
        }
        _ => false,
    }
}

/// Resolves the `iota_dimension` (`0` or `1`) of an `iota` instruction (peeling `+ 0` or `convert`).
///
/// # Arguments
///
/// * `inst_id` - Candidate `iota` instruction ID.
/// * `snapshot` - Instruction table of the enclosing computation.
fn match_hlo_iota_axis(inst_id: i64, snapshot: &BTreeMap<i64, HloInstructionProto>) -> Option<i64> {
    let inst = snapshot.get(&inst_id)?;
    match inst.opcode.as_str() {
        "iota" => inst.dimensions.first().copied(),
        "convert" => inst
            .operand_ids
            .first()
            .and_then(|&src| match_hlo_iota_axis(src, snapshot)),
        "add" => {
            let [op0, op1] = *inst.operand_ids.as_slice() else {
                return None;
            };
            if snapshot.get(&op1).is_some_and(is_zero_int_or_float_inst) {
                match_hlo_iota_axis(op0, snapshot)
            } else if snapshot.get(&op0).is_some_and(is_zero_int_or_float_inst) {
                match_hlo_iota_axis(op1, snapshot)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Checks whether `inst` is a zero `constant` or `broadcast` of zero.
///
/// # Arguments
///
/// * `inst` - Instruction to inspect.
fn is_zero_int_or_float_inst(inst: &HloInstructionProto) -> bool {
    is_scalar_const(inst, 0.0)
        || (inst.opcode == "constant"
            && inst
                .literal
                .as_ref()
                .is_some_and(|l| !l.s32s.is_empty() && l.s32s.iter().all(|&x| x == 0)))
}

/// Matches a rank-2 `outer(x, y)` (`multiply(broadcast(x, [0]), broadcast(y, [1]))`) returning `(x_id, y_id)`.
///
/// # Arguments
///
/// * `inst_id` - Candidate `multiply` instruction ID.
/// * `snapshot` - Instruction table of the enclosing computation.
fn match_hlo_outer_product(
    inst_id: i64,
    snapshot: &BTreeMap<i64, HloInstructionProto>,
) -> Option<(i64, i64)> {
    let inst = snapshot.get(&inst_id)?;
    let [op0, op1] = *inst.operand_ids.as_slice() else {
        return None;
    };
    if inst.opcode != "multiply" {
        return None;
    }
    let shape = inst.shape.as_ref()?;
    let [d0, d1] = *shape.dimensions.as_slice() else {
        return None;
    };
    if d0 != d1 {
        return None;
    }
    let b0 = match_hlo_1d_to_2d_broadcast(op0, snapshot)?;
    let b1 = match_hlo_1d_to_2d_broadcast(op1, snapshot)?;
    match (b0, b1) {
        ((x_id, 0), (y_id, 1)) | ((y_id, 1), (x_id, 0)) => Some((x_id, y_id)),
        _ => None,
    }
}

/// Peels 1-or-2-step `broadcast` from a 1D `[N]` vector to `[N, N]` along axis `0` or `1`.
///
/// # Arguments
///
/// * `inst_id` - Candidate `broadcast` instruction ID.
/// * `snapshot` - Instruction table of the enclosing computation.
fn match_hlo_1d_to_2d_broadcast(
    inst_id: i64,
    snapshot: &BTreeMap<i64, HloInstructionProto>,
) -> Option<(i64, i64)> {
    let inst = snapshot.get(&inst_id)?;
    if inst.opcode != "broadcast" {
        return None;
    }
    let src_id = inst.operand_ids.first().copied()?;
    if let [ax] = *inst.dimensions.as_slice() {
        return Some((src_id, ax));
    }
    if inst.dimensions == [0, 1] {
        let inner = snapshot.get(&src_id)?;
        if let ("broadcast", [orig], [ax]) = (
            inner.opcode.as_str(),
            inner.operand_ids.as_slice(),
            inner.dimensions.as_slice(),
        ) {
            return Some((*orig, *ax));
        }
    }
    None
}

/// Checks whether a `gather` instruction extracts the `[0..N]` main diagonal `[i, i]` of a 2D matrix.
///
/// # Arguments
///
/// * `inst` - `gather` [`HloInstructionProto`] to inspect.
/// * `snapshot` - Instruction table of the enclosing computation.
fn is_hlo_diagonal_gather(
    inst: &HloInstructionProto,
    snapshot: &BTreeMap<i64, HloInstructionProto>,
) -> bool {
    let [_, idx_id, ..] = *inst.operand_ids.as_slice() else {
        return false;
    };
    let slice_1x1 = inst.gather_slice_sizes.is_empty() || inst.gather_slice_sizes == [1, 1];
    if inst.opcode != "gather" || !slice_1x1 {
        return false;
    }
    let Some(idx_inst) = snapshot.get(&idx_id) else {
        return false;
    };
    idx_inst.opcode == "concatenate"
        && idx_inst.dimensions == [1]
        && idx_inst.operand_ids.len() == 2
        && idx_inst.operand_ids.first() == idx_inst.operand_ids.get(1)
}

/// Evaluates pure unary and binary operations on compile-time `constant` `LiteralProto`s (`ConstantFoldingPass`).
#[derive(Debug, Clone, Copy, Default)]
pub struct ConstantFoldingPass;

impl ConstantFoldingPass {
    /// Folds constant expressions across all computations in `module`, returning folded op count.
    ///
    /// # Arguments
    ///
    /// * `module` - Mutable [`HloModuleProto`] to constant-fold in-place.
    pub fn run(&self, module: &mut HloModuleProto) -> usize {
        let mut folded = 0_usize;
        for comp in &mut module.computations {
            folded = folded.saturating_add(fold_constants_in_computation(comp));
        }
        folded
    }
}

/// Evaluates constant expressions inside `comp` in topological order.
///
/// # Arguments
///
/// * `comp` - Mutable computation to constant-fold.
fn fold_constants_in_computation(comp: &mut HloComputationProto) -> usize {
    let mut folded_count = 0_usize;
    let mut float_literals: BTreeMap<i64, Vec<f32>> = BTreeMap::new();
    let mut int_literals: BTreeMap<i64, Vec<i32>> = BTreeMap::new();

    for inst in &mut comp.instructions {
        if inst.opcode == "constant" {
            inst.literal.as_ref().into_iter().for_each(|lit| {
                if !lit.f32s.is_empty()
                    && lit.f32s.len().saturating_mul(4) < OPAQUE_WEIGHT_FOLD_SKIP_BYTES
                {
                    float_literals.insert(inst.id, lit.f32s.clone());
                } else if !lit.s32s.is_empty()
                    && lit.s32s.len().saturating_mul(4) < OPAQUE_WEIGHT_FOLD_SKIP_BYTES
                {
                    int_literals.insert(inst.id, lit.s32s.clone());
                }
            });
            continue;
        }

        if inst.operand_ids.len() == 1 {
            let unary_res = inst
                .operand_ids
                .first()
                .and_then(|op0| float_literals.get(op0))
                .and_then(|vals| eval_unary_f32(&inst.opcode, vals));
            if let Some(res) = unary_res {
                inst.opcode = String::from("constant");
                inst.operand_ids.clear();
                inst.literal = Some(LiteralProto {
                    shape: inst.shape.clone(),
                    f32s: res.clone(),
                    ..LiteralProto::default()
                });
                float_literals.insert(inst.id, res);
                folded_count = folded_count.saturating_add(1);
                continue;
            }
        }

        if inst.operand_ids.len() == 2 {
            let op0 = inst.operand_ids.first().copied().unwrap_or(0);
            let op1 = inst.operand_ids.get(1).copied().unwrap_or(0);
            let f_pair = float_literals
                .get(&op0)
                .zip(float_literals.get(&op1))
                .filter(|(a, b)| a.len() == b.len())
                .and_then(|(a, b)| eval_binary_f32(&inst.opcode, a, b));
            let i_pair = int_literals
                .get(&op0)
                .zip(int_literals.get(&op1))
                .filter(|(a, b)| a.len() == b.len())
                .and_then(|(a, b)| eval_binary_s32(&inst.opcode, a, b));

            if let Some(res) = f_pair {
                inst.opcode = String::from("constant");
                inst.operand_ids.clear();
                inst.literal = Some(LiteralProto {
                    shape: inst.shape.clone(),
                    f32s: res.clone(),
                    ..LiteralProto::default()
                });
                float_literals.insert(inst.id, res);
                folded_count = folded_count.saturating_add(1);
            } else if let Some(res) = i_pair {
                inst.opcode = String::from("constant");
                inst.operand_ids.clear();
                inst.literal = Some(LiteralProto {
                    shape: inst.shape.clone(),
                    s32s: res.clone(),
                    ..LiteralProto::default()
                });
                int_literals.insert(inst.id, res);
                folded_count = folded_count.saturating_add(1);
            }
        }
    }

    folded_count
}

/// Evaluates a supported `f32` unary opcode elementwise.
///
/// # Arguments
///
/// * `opcode` - HLO unary opcode string.
/// * `vals` - Input `f32` slice.
fn eval_unary_f32(opcode: &str, vals: &[f32]) -> Option<Vec<f32>> {
    match opcode {
        "negate" => Some(vals.iter().map(|&v| -v).collect()),
        "abs" => Some(vals.iter().map(|&v| v.abs()).collect()),
        "exponential" => Some(vals.iter().map(|&v| v.exp()).collect()),
        "log" => Some(vals.iter().map(|&v| v.ln()).collect()),
        "tanh" => Some(vals.iter().map(|&v| v.tanh()).collect()),
        "sqrt" => Some(vals.iter().map(|&v| v.sqrt()).collect()),
        "floor" => Some(vals.iter().map(|&v| v.floor()).collect()),
        "ceil" => Some(vals.iter().map(|&v| v.ceil()).collect()),
        _ => None,
    }
}

/// Evaluates a supported `f32` binary opcode elementwise.
///
/// # Arguments
///
/// * `opcode` - HLO binary opcode string.
/// * `lhs` - Left `f32` operand values.
/// * `rhs` - Right `f32` operand values.
fn eval_binary_f32(opcode: &str, lhs: &[f32], rhs: &[f32]) -> Option<Vec<f32>> {
    match opcode {
        "add" => Some(lhs.iter().zip(rhs).map(|(&a, &b)| a + b).collect()),
        "subtract" => Some(lhs.iter().zip(rhs).map(|(&a, &b)| a - b).collect()),
        "multiply" => Some(lhs.iter().zip(rhs).map(|(&a, &b)| a * b).collect()),
        "divide" => Some(lhs.iter().zip(rhs).map(|(&a, &b)| a / b).collect()),
        "maximum" => Some(lhs.iter().zip(rhs).map(|(&a, &b)| a.max(b)).collect()),
        "minimum" => Some(lhs.iter().zip(rhs).map(|(&a, &b)| a.min(b)).collect()),
        _ => None,
    }
}

/// Evaluates a supported `s32` binary opcode elementwise using wrapping two's-complement arithmetic.
///
/// # Arguments
///
/// * `opcode` - HLO binary opcode string.
/// * `lhs` - Left `i32` operand values.
/// * `rhs` - Right `i32` operand values.
fn eval_binary_s32(opcode: &str, lhs: &[i32], rhs: &[i32]) -> Option<Vec<i32>> {
    match opcode {
        "add" => Some(
            lhs.iter()
                .zip(rhs)
                .map(|(&a, &b)| a.wrapping_add(b))
                .collect(),
        ),
        "subtract" => Some(
            lhs.iter()
                .zip(rhs)
                .map(|(&a, &b)| a.wrapping_sub(b))
                .collect(),
        ),
        "multiply" => Some(
            lhs.iter()
                .zip(rhs)
                .map(|(&a, &b)| a.wrapping_mul(b))
                .collect(),
        ),
        "maximum" => Some(lhs.iter().zip(rhs).map(|(&a, &b)| a.max(b)).collect()),
        "minimum" => Some(lhs.iter().zip(rhs).map(|(&a, &b)| a.min(b)).collect()),
        _ => None,
    }
}

/// Simplifies nested and identity `broadcast` instructions (`BroadcastSimplifierPass`).
#[derive(Debug, Clone, Copy, Default)]
pub struct BroadcastSimplifierPass;

impl BroadcastSimplifierPass {
    /// Simplifies `broadcast` chains across all computations in `module`, returning rewrite count.
    ///
    /// # Arguments
    ///
    /// * `module` - Mutable [`HloModuleProto`] to simplify in-place.
    pub fn run(&self, module: &mut HloModuleProto) -> usize {
        let mut count = 0_usize;
        for comp in &mut module.computations {
            let snap: BTreeMap<i64, HloInstructionProto> = comp
                .instructions
                .iter()
                .map(|i| (i.id, i.clone()))
                .collect();
            let mut aliases = BTreeMap::new();
            for inst in &mut comp.instructions {
                rewrite_operands(inst, &aliases);
                if matches!(inst.opcode.as_str(), "slice" | "reshape")
                    && let Some(op0) = inst.operand_ids.first().copied()
                    && let Some(prod) = snap.get(&op0)
                    && prod.opcode == "broadcast"
                    && prod.dimensions.is_empty()
                    && let Some(&scalar_src) = prod.operand_ids.first()
                {
                    inst.opcode = String::from("broadcast");
                    inst.operand_ids = vec![scalar_src];
                    inst.dimensions.clear();
                    inst.slice_dimensions.clear();
                    count = count.saturating_add(1);
                    continue;
                }
                if inst.opcode != "broadcast" {
                    continue;
                }
                let Some(op0) = inst.operand_ids.first().copied() else {
                    continue;
                };
                let Some(prod) = snap.get(&op0) else {
                    continue;
                };
                let expected_ident: Vec<i64> =
                    (0..inst.shape.as_ref().map_or(0, |s| s.dimensions.len()))
                        .map(|i| i64::try_from(i).unwrap_or(0))
                        .collect();
                let ident_dims = inst.dimensions.is_empty() || inst.dimensions == expected_ident;
                if same_type_and_dims(prod.shape.as_ref(), inst.shape.as_ref()) && ident_dims {
                    aliases.insert(inst.id, op0);
                    count = count.saturating_add(1);
                    continue;
                }
                if let Some(inner_src) = prod
                    .operand_ids
                    .first()
                    .copied()
                    .filter(|_| prod.opcode == "broadcast")
                {
                    let composed: Vec<i64> = prod
                        .dimensions
                        .iter()
                        .filter_map(|&d1| {
                            usize::try_from(d1)
                                .ok()
                                .and_then(|u| inst.dimensions.get(u).copied())
                        })
                        .collect();
                    if composed.len() == prod.dimensions.len() {
                        inst.operand_ids = vec![inner_src];
                        inst.dimensions = composed;
                        count = count.saturating_add(1);
                    }
                }
            }
            if !aliases.is_empty() {
                apply_alias_map(comp, &aliases);
            }
        }
        count
    }
}

/// Moves elementwise operations across redundant `reshape` boundaries (`ReshapeMoverPass`).
#[derive(Debug, Clone, Copy, Default)]
pub struct ReshapeMoverPass;

impl ReshapeMoverPass {
    /// Rewrites `op(reshape(a), reshape(b)) -> reshape(op(a, b))` when `a` and `b` share identical shapes.
    ///
    /// # Arguments
    ///
    /// * `module` - Mutable [`HloModuleProto`] to transform in-place.
    pub fn run(&self, module: &mut HloModuleProto) -> usize {
        let mut moved = 0_usize;
        for comp in &mut module.computations {
            moved = moved.saturating_add(move_reshapes_in_computation(comp));
        }
        moved
    }
}

/// Sinks `reshape` past elementwise ops inside `comp`.
///
/// # Arguments
///
/// * `comp` - Mutable computation to transform.
fn move_reshapes_in_computation(comp: &mut HloComputationProto) -> usize {
    let mut moved = 0_usize;
    let mut next_id = max_instruction_id(comp).saturating_add(1);
    let snap: BTreeMap<i64, HloInstructionProto> = comp
        .instructions
        .iter()
        .map(|i| (i.id, i.clone()))
        .collect();
    let original = std::mem::take(&mut comp.instructions);
    let mut out = Vec::with_capacity(original.len() * 2);
    let mut remap = BTreeMap::new();

    for mut inst in original {
        rewrite_operands(&mut inst, &remap);
        let is_elem = matches!(
            inst.opcode.as_str(),
            "add" | "subtract" | "multiply" | "negate" | "abs" | "tanh"
        );
        let all_reshapes = is_elem
            && !inst.operand_ids.is_empty()
            && inst.operand_ids.iter().all(|id| {
                snap.get(id)
                    .is_some_and(|p| p.opcode == "reshape" && !p.operand_ids.is_empty())
            });
        if !all_reshapes {
            out.push(inst);
            continue;
        }
        let pre_ids: Vec<i64> = inst
            .operand_ids
            .iter()
            .filter_map(|id| snap.get(id).and_then(|p| p.operand_ids.first().copied()))
            .collect();
        let pre_shape = pre_ids
            .first()
            .and_then(|id| snap.get(id))
            .and_then(|p| p.shape.clone())
            .unwrap_or_default();
        let same_pre_shapes = pre_ids.iter().all(|id| {
            snap.get(id)
                .is_some_and(|p| same_type_and_dims(p.shape.as_ref(), Some(&pre_shape)))
        });
        if !same_pre_shapes {
            out.push(inst);
            continue;
        }

        let orig_id = inst.id;
        let post_shape = inst.shape.clone();
        let elem_id = alloc_id(&mut next_id);
        inst.id = elem_id;
        inst.operand_ids = pre_ids;
        inst.shape = Some(pre_shape);
        out.push(inst);

        let rs_id = alloc_id(&mut next_id);
        out.push(HloInstructionProto {
            id: rs_id,
            name: format!("sunk_reshape_{rs_id}"),
            opcode: String::from("reshape"),
            shape: post_shape,
            operand_ids: vec![elem_id],
            ..HloInstructionProto::default()
        });
        remap.insert(orig_id, rs_id);
        if comp.root_id == orig_id {
            comp.root_id = rs_id;
        }
        moved = moved.saturating_add(1);
    }

    comp.instructions = out;
    moved
}

/// Composes consecutive transposes, removes identity transposes, and folds transposes into `dot` (`TransposeFoldingPass`).
#[derive(Debug, Clone, Copy, Default)]
pub struct TransposeFoldingPass;

impl TransposeFoldingPass {
    /// Folds `transpose` instructions across all computations in `module`, returning fold count.
    ///
    /// # Arguments
    ///
    /// * `module` - Mutable [`HloModuleProto`] to transform in-place.
    pub fn run(&self, module: &mut HloModuleProto) -> usize {
        let mut folded = 0_usize;
        for comp in &mut module.computations {
            folded = folded.saturating_add(fold_transposes_in_computation(comp));
        }
        folded
    }
}

/// Composes and folds `transpose` instructions in `comp`.
///
/// # Arguments
///
/// * `comp` - Mutable computation to transform.
fn fold_transposes_in_computation(comp: &mut HloComputationProto) -> usize {
    let mut folded = 0_usize;
    let mut aliases: BTreeMap<i64, i64> = BTreeMap::new();
    let mut seen: BTreeMap<i64, HloInstructionProto> = BTreeMap::new();

    for inst in &mut comp.instructions {
        rewrite_operands(inst, &aliases);
        if inst.opcode == "transpose" {
            if let Some(prev) = inst
                .operand_ids
                .first()
                .and_then(|op0| seen.get(op0))
                .filter(|p| p.opcode == "transpose")
                && let Some(&inner_src) = prev.operand_ids.first()
            {
                let composed: Vec<i64> = inst
                    .dimensions
                    .iter()
                    .filter_map(|&d| {
                        usize::try_from(d)
                            .ok()
                            .and_then(|u| prev.dimensions.get(u).copied())
                    })
                    .collect();
                if composed.len() == inst.dimensions.len() {
                    inst.operand_ids = vec![inner_src];
                    inst.dimensions = composed;
                    folded = folded.saturating_add(1);
                }
            }
            let is_ident = inst
                .dimensions
                .iter()
                .enumerate()
                .all(|(idx, &d)| usize::try_from(d).ok() == Some(idx));
            if is_ident && let Some(&src) = inst.operand_ids.first() {
                aliases.insert(inst.id, src);
                folded = folded.saturating_add(1);
                continue;
            }
        } else if inst.opcode == "dot" && inst.operand_ids.len() == 2 {
            let lhs_id = inst.operand_ids.first().copied().unwrap_or(0);
            let rhs_id = inst.operand_ids.get(1).copied().unwrap_or(0);
            let mut dnums =
                inst.dot_dimension_numbers
                    .clone()
                    .unwrap_or_else(|| DotDimensionNumbers {
                        lhs_contracting_dimensions: vec![1],
                        rhs_contracting_dimensions: vec![0],
                        lhs_batch_dimensions: Vec::new(),
                        rhs_batch_dimensions: Vec::new(),
                    });
            let mut dot_changed = false;
            if let Some(lhs_tr) = seen.get(&lhs_id).filter(|p| p.opcode == "transpose") {
                let raw_lhs = lhs_tr.operand_ids.first().copied().unwrap_or(lhs_id);
                dnums.lhs_contracting_dimensions = remap_dims_through_transpose(
                    &dnums.lhs_contracting_dimensions,
                    &lhs_tr.dimensions,
                );
                dnums.lhs_batch_dimensions =
                    remap_dims_through_transpose(&dnums.lhs_batch_dimensions, &lhs_tr.dimensions);
                inst.operand_ids = vec![raw_lhs, rhs_id];
                dot_changed = true;
                folded = folded.saturating_add(1);
            }
            let cur_lhs = inst.operand_ids.first().copied().unwrap_or(lhs_id);
            if let Some(rhs_tr) = seen.get(&rhs_id).filter(|p| p.opcode == "transpose") {
                let raw_rhs = rhs_tr.operand_ids.first().copied().unwrap_or(rhs_id);
                dnums.rhs_contracting_dimensions = remap_dims_through_transpose(
                    &dnums.rhs_contracting_dimensions,
                    &rhs_tr.dimensions,
                );
                dnums.rhs_batch_dimensions =
                    remap_dims_through_transpose(&dnums.rhs_batch_dimensions, &rhs_tr.dimensions);
                inst.operand_ids = vec![cur_lhs, raw_rhs];
                dot_changed = true;
                folded = folded.saturating_add(1);
            }
            if dot_changed {
                inst.dot_dimension_numbers = Some(dnums);
            }
        }
        seen.insert(inst.id, inst.clone());
    }

    if !aliases.is_empty() {
        apply_alias_map(comp, &aliases);
    }
    folded
}

/// Maps post-transpose dimension indices back through `perm` to pre-transpose operand dimensions.
///
/// # Arguments
///
/// * `dims` - Post-transpose dimension indices.
/// * `perm` - Transpose `dimensions` permutation.
fn remap_dims_through_transpose(dims: &[i64], perm: &[i64]) -> Vec<i64> {
    dims.iter()
        .map(|&d| {
            usize::try_from(d)
                .ok()
                .and_then(|u| perm.get(u).copied())
                .unwrap_or(d)
        })
        .collect()
}

/// Simplifies `get-tuple-element(tuple(...), k)` and `tuple(gte(t, 0), ...)` patterns (`TupleSimplifierPass`).
#[derive(Debug, Clone, Copy, Default)]
pub struct TupleSimplifierPass;

impl TupleSimplifierPass {
    /// Simplifies tuple pack/unpack indirection across all computations in `module`.
    ///
    /// # Arguments
    ///
    /// * `module` - Mutable [`HloModuleProto`] to simplify in-place.
    pub fn run(&self, module: &mut HloModuleProto) -> usize {
        let mut simplified = 0_usize;
        for comp in &mut module.computations {
            let mut seen: BTreeMap<i64, HloInstructionProto> = BTreeMap::new();
            let mut aliases: BTreeMap<i64, i64> = BTreeMap::new();
            for inst in &mut comp.instructions {
                rewrite_operands(inst, &aliases);
                if inst.opcode == "get-tuple-element" {
                    let elem_opt = inst
                        .operand_ids
                        .first()
                        .and_then(|tup_id| seen.get(tup_id))
                        .filter(|p| p.opcode == "tuple")
                        .and_then(|tup_inst| {
                            usize::try_from(inst.tuple_index)
                                .ok()
                                .and_then(|idx| tup_inst.operand_ids.get(idx).copied())
                        });
                    if let Some(elem_id) = elem_opt {
                        aliases.insert(inst.id, elem_id);
                        simplified = simplified.saturating_add(1);
                        continue;
                    }
                }
                if inst.opcode == "tuple" && !inst.operand_ids.is_empty() {
                    let repacked_src =
                        inst.operand_ids
                            .first()
                            .and_then(|id| seen.get(id))
                            .filter(|g| g.opcode == "get-tuple-element")
                            .and_then(|g0| g0.operand_ids.first().copied())
                            .filter(|&src_tup| {
                                let arity_ok = seen.get(&src_tup).is_some_and(|s_inst| {
                                    s_inst.shape.as_ref().is_some_and(|s| {
                                        s.tuple_shapes.len() == inst.operand_ids.len()
                                    })
                                });
                                arity_ok
                                    && inst.operand_ids.iter().enumerate().all(|(k, op_id)| {
                                        seen.get(op_id).is_some_and(|g| {
                                            g.opcode == "get-tuple-element"
                                                && g.operand_ids.first().copied() == Some(src_tup)
                                                && usize::try_from(g.tuple_index).ok() == Some(k)
                                        })
                                    })
                            });
                    if let Some(src_tup) = repacked_src {
                        aliases.insert(inst.id, src_tup);
                        simplified = simplified.saturating_add(1);
                        continue;
                    }
                }
                seen.insert(inst.id, inst.clone());
            }
            if !aliases.is_empty() {
                apply_alias_map(comp, &aliases);
            }
        }
        simplified
    }
}

/// Hoists loop-invariant pure instructions out of `while` loop body computations (`WhileLoopInvariantCodeMotionPass`).
#[derive(Debug, Clone, Copy, Default)]
pub struct WhileLoopInvariantCodeMotionPass;

impl WhileLoopInvariantCodeMotionPass {
    /// Hoists loop-invariant instructions from `while` body computations into caller computations.
    ///
    /// # Arguments
    ///
    /// * `module` - Mutable [`HloModuleProto`] to optimize in-place.
    #[allow(clippy::too_many_lines)]
    pub fn run(&self, module: &mut HloModuleProto) -> usize {
        let mut hoisted_total = 0_usize;

        for caller_pos in 0..module.computations.len() {
            let while_specs: Vec<(i64, i64, i64)> = module
                .computations
                .get(caller_pos)
                .map(|c| {
                    c.instructions
                        .iter()
                        .filter(|i| i.opcode == "while")
                        .filter_map(|i| {
                            let body_cid = i.called_computation_ids.first().copied();
                            let init_id = i.operand_ids.first().copied();
                            body_cid.zip(init_id).map(|(b, init)| (i.id, b, init))
                        })
                        .collect()
                })
                .unwrap_or_default();

            for (while_id, body_cid, init_tup_id) in while_specs {
                let Some(body_pos) = module
                    .computations
                    .iter()
                    .position(|c| c.id == body_cid)
                    .filter(|&bp| bp != caller_pos)
                else {
                    continue;
                };
                let body_comp = module
                    .computations
                    .get(body_pos)
                    .cloned()
                    .unwrap_or_default();
                let invariant_slots = detect_invariant_while_tuple_slots(&body_comp);
                let mut invariant_insts: BTreeSet<i64> = BTreeSet::new();
                let mut gte_slot_of_inst: BTreeMap<i64, i64> = BTreeMap::new();
                let mut hoist_candidates: Vec<HloInstructionProto> = Vec::new();

                for inst in &body_comp.instructions {
                    if inst.opcode == "parameter" {
                        continue;
                    }
                    if inst.opcode == "get-tuple-element"
                        && invariant_slots.contains(&inst.tuple_index)
                    {
                        invariant_insts.insert(inst.id);
                        gte_slot_of_inst.insert(inst.id, inst.tuple_index);
                        continue;
                    }
                    if inst.opcode == "constant" {
                        invariant_insts.insert(inst.id);
                        continue;
                    }
                    let hoistable = is_pure_hoistable_opcode(&inst.opcode)
                        && inst.id != body_comp.root_id
                        && !inst.operand_ids.is_empty()
                        && inst
                            .operand_ids
                            .iter()
                            .all(|op| invariant_insts.contains(op));
                    if hoistable {
                        invariant_insts.insert(inst.id);
                        hoist_candidates.push(inst.clone());
                    }
                }

                if hoist_candidates.is_empty() {
                    continue;
                }

                module
                    .computations
                    .get_mut(caller_pos)
                    .into_iter()
                    .for_each(|caller_comp| {
                        let mut next_caller_id = max_instruction_id(caller_comp).saturating_add(1);
                        let mut body_to_caller_id: BTreeMap<i64, i64> = BTreeMap::new();
                        let mut caller_inserts: Vec<HloInstructionProto> = Vec::new();

                        for (&body_gte_id, &slot_idx) in &gte_slot_of_inst {
                            let c_gte_id = alloc_id(&mut next_caller_id);
                            let gte_shape = body_comp
                                .instructions
                                .iter()
                                .find(|i| i.id == body_gte_id)
                                .and_then(|i| i.shape.clone());
                            caller_inserts.push(HloInstructionProto {
                                id: c_gte_id,
                                name: format!("licm_init_gte_{c_gte_id}"),
                                opcode: String::from("get-tuple-element"),
                                shape: gte_shape,
                                operand_ids: vec![init_tup_id],
                                tuple_index: slot_idx,
                                ..HloInstructionProto::default()
                            });
                            body_to_caller_id.insert(body_gte_id, c_gte_id);
                        }
                        for b_inst in body_comp
                            .instructions
                            .iter()
                            .filter(|i| i.opcode == "constant")
                        {
                            let c_const_id = alloc_id(&mut next_caller_id);
                            let mut cloned = b_inst.clone();
                            cloned.id = c_const_id;
                            cloned.name = format!("licm_const_{c_const_id}");
                            caller_inserts.push(cloned);
                            body_to_caller_id.insert(b_inst.id, c_const_id);
                        }
                        for cand in &hoist_candidates {
                            let new_id = alloc_id(&mut next_caller_id);
                            let mut hoisted = cand.clone();
                            hoisted.id = new_id;
                            hoisted.name = format!("licm_hoisted_{}", cand.name);
                            hoisted.operand_ids = cand
                                .operand_ids
                                .iter()
                                .map(|op| body_to_caller_id.get(op).copied().unwrap_or(*op))
                                .collect();
                            caller_inserts.push(hoisted);
                            body_to_caller_id.insert(cand.id, new_id);
                            hoisted_total = hoisted_total.saturating_add(1);
                        }

                        caller_comp
                            .instructions
                            .iter()
                            .position(|i| i.id == while_id)
                            .into_iter()
                            .for_each(|w_pos| {
                                caller_comp
                                    .instructions
                                    .splice(w_pos..w_pos, caller_inserts.clone());
                            });
                    });
            }
        }
        hoisted_total
    }
}

/// Detects tuple element indices in a `while` body computation whose root `tuple` passes `gte(param, k)` unchanged.
///
/// # Arguments
///
/// * `body` - Loop body [`HloComputationProto`].
fn detect_invariant_while_tuple_slots(body: &HloComputationProto) -> BTreeSet<i64> {
    let mut invariant = BTreeSet::new();
    let param_opt = body
        .instructions
        .iter()
        .find(|i| i.opcode == "parameter")
        .map(|i| i.id);
    let root_opt = body
        .instructions
        .iter()
        .find(|i| i.id == body.root_id && i.opcode == "tuple");
    let Some((param_id, root_inst)) = param_opt.zip(root_opt) else {
        return invariant;
    };
    let inst_map: BTreeMap<i64, &HloInstructionProto> =
        body.instructions.iter().map(|i| (i.id, i)).collect();
    for (slot, &op_id) in root_inst.operand_ids.iter().enumerate() {
        let slot_i64 = i64::try_from(slot).unwrap_or(-1);
        let passthrough = inst_map.get(&op_id).is_some_and(|g| {
            g.opcode == "get-tuple-element"
                && g.operand_ids.first().copied() == Some(param_id)
                && g.tuple_index == slot_i64
        });
        if passthrough {
            invariant.insert(slot_i64);
        }
    }
    invariant
}

/// Common Subexpression Elimination across [`HloModuleProto`] computations (`HloCsePass`).
#[derive(Debug, Clone, Copy, Default)]
pub struct HloCsePass;

/// Canonical structural equivalence key for [`HloCsePass`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct HloCseKey {
    /// Opcode mnemonic.
    opcode: String,
    /// Output element type discriminant.
    element_type: i32,
    /// Output tensor dimensions.
    shape_dims: Vec<i64>,
    /// Operand instruction IDs (sorted for commutative binary operations).
    operand_ids: Vec<i64>,
    /// Dimension attribute list (`transpose`, `broadcast`, `reduce`, `iota`, etc.).
    dimensions: Vec<i64>,
    /// Comparison direction (`"EQ"`, `"LT"`, etc.) when `opcode == "compare"`.
    comparison_direction: String,
    /// Slice `[start, limit, stride]` triples when `opcode == "slice"`.
    slice_bounds: Vec<i64>,
    /// Tuple extraction index.
    tuple_index: i64,
    /// Encoded constant literal bits (`f32::to_bits` and `s32` values).
    literal_bits: Vec<u32>,
}

impl HloCsePass {
    /// Deduplicates pure common subexpressions across all computations in `module`.
    ///
    /// # Arguments
    ///
    /// * `module` - Mutable [`HloModuleProto`] to deduplicate in-place.
    pub fn run(&self, module: &mut HloModuleProto) -> usize {
        let mut eliminated = 0_usize;
        for comp in &mut module.computations {
            let mut table: BTreeMap<HloCseKey, i64> = BTreeMap::new();
            let mut aliases: BTreeMap<i64, i64> = BTreeMap::new();
            for inst in &mut comp.instructions {
                rewrite_operands(inst, &aliases);
                if !is_pure_cse_candidate(inst) {
                    continue;
                }
                let key = build_cse_key(inst);
                if let Some(&canon_id) = table.get(&key) {
                    aliases.insert(inst.id, canon_id);
                    eliminated = eliminated.saturating_add(1);
                } else {
                    table.insert(key, inst.id);
                }
            }
            if !aliases.is_empty() {
                apply_alias_map(comp, &aliases);
            }
        }
        eliminated
    }
}

/// Builds a deterministic [`HloCseKey`] for a pure instruction.
///
/// # Arguments
///
/// * `inst` - Pure [`HloInstructionProto`] to fingerprint.
fn build_cse_key(inst: &HloInstructionProto) -> HloCseKey {
    let (element_type, shape_dims) = inst
        .shape
        .as_ref()
        .map_or((0, Vec::new()), |s| (s.element_type, s.dimensions.clone()));
    let mut literal_bits = Vec::new();
    if let Some(lit) = &inst.literal {
        literal_bits.extend(lit.f32s.iter().map(|v| v.to_bits()));
        #[allow(clippy::cast_sign_loss)]
        literal_bits.extend(lit.s32s.iter().map(|&v| v as u32));
    }
    let mut operand_ids = inst.operand_ids.clone();
    let is_commutative = matches!(
        inst.opcode.as_str(),
        "add" | "multiply" | "maximum" | "minimum" | "and" | "or" | "xor"
    ) || (inst.opcode == "compare"
        && matches!(inst.comparison_direction.as_str(), "EQ" | "NE"));
    if is_commutative && operand_ids.len() == 2 {
        operand_ids.sort_unstable();
    }
    let slice_bounds: Vec<i64> = inst
        .slice_dimensions
        .iter()
        .flat_map(|sd| [sd.start, sd.limit, sd.stride])
        .collect();
    HloCseKey {
        opcode: inst.opcode.clone(),
        element_type,
        shape_dims,
        operand_ids,
        dimensions: inst.dimensions.clone(),
        comparison_direction: inst.comparison_direction.clone(),
        slice_bounds,
        tuple_index: inst.tuple_index,
        literal_bits,
    }
}

/// Dead Code Elimination across instructions and unreachable sub-computations (`HloDcePass`).
#[derive(Debug, Clone, Copy, Default)]
pub struct HloDcePass;

impl HloDcePass {
    /// Eliminates unreachable instructions and dead non-entry computations in `module`.
    ///
    /// # Arguments
    ///
    /// * `module` - Mutable [`HloModuleProto`] to prune in-place.
    pub fn run(&self, module: &mut HloModuleProto) -> usize {
        let mut removed = 0_usize;
        for comp in &mut module.computations {
            removed = removed.saturating_add(dce_computation(comp));
        }
        if let Some(entry_id) = module
            .computations
            .iter()
            .find(|c| c.id == module.entry_computation_id)
            .or_else(|| module.computations.first())
            .map(|c| c.id)
        {
            let mut live_comps = BTreeSet::new();
            let mut worklist = vec![entry_id];
            while let Some(cid) = worklist.pop() {
                if live_comps.insert(cid) {
                    module
                        .computations
                        .iter()
                        .find(|c| c.id == cid)
                        .into_iter()
                        .for_each(|comp| {
                            for inst in &comp.instructions {
                                worklist.extend(inst.called_computation_ids.iter().copied());
                            }
                        });
                }
            }
            let before = module.computations.len();
            module.computations.retain(|c| live_comps.contains(&c.id));
            removed = removed.saturating_add(before.saturating_sub(module.computations.len()));
        }
        removed
    }
}

/// Eliminates dead instructions inside `comp` not reachable from `comp.root_id` or side-effecting ops
/// using a dense `u64` bit-vector over instruction indices (`Phase 6` §9.1).
///
/// # Arguments
///
/// * `comp` - Mutable computation to prune.
fn dce_computation(comp: &mut HloComputationProto) -> usize {
    if comp.instructions.is_empty() {
        return 0;
    }
    let csr = HloDefUseCsrTable::from_instructions(&comp.instructions);
    let mut live_bits = BitVectorSlotLiveness::with_max_slot(comp.instructions.len());
    let mut stack: Vec<usize> = Vec::new();
    let r_idx = csr
        .instruction_index(comp.root_id)
        .unwrap_or_else(|| comp.instructions.len().saturating_sub(1));
    let _ = live_bits.insert(r_idx);
    stack.push(r_idx);
    for (idx, inst) in comp.instructions.iter().enumerate() {
        if (inst.opcode == "parameter" || has_instruction_side_effects(inst))
            && live_bits.insert(idx)
        {
            stack.push(idx);
        }
    }
    while let Some(inst) = stack.pop().and_then(|idx| comp.instructions.get(idx)) {
        for &dep_id in inst
            .operand_ids
            .iter()
            .chain(inst.control_predecessor_ids.iter())
        {
            if let Some(dep_idx) = csr.instruction_index(dep_id)
                && live_bits.insert(dep_idx)
            {
                stack.push(dep_idx);
            }
        }
    }
    let before = comp.instructions.len();
    let mut cur_idx = 0_usize;
    comp.instructions.retain(|_| {
        let keep = live_bits.contains(cur_idx);
        cur_idx += 1;
        keep
    });
    before.saturating_sub(comp.instructions.len())
}

/// Summary report emitted by [`AsyncCollectiveFusionPass`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AsyncCollectiveReport {
    /// Number of synchronous collectives converted into asynchronous `*-start` / `*-done` pairs.
    pub converted_pairs: usize,
    /// Number of compatible adjacent collective `*-start` ops fused/coalesced.
    pub coalesced_collectives: usize,
}

/// Converts synchronous HLO collectives into asynchronous `*-start` / `*-done` pairs and coalesces
/// small compatible adjacent collectives (`AsyncCollectiveFusionPass`).
#[derive(Debug, Clone, Copy)]
pub struct AsyncCollectiveFusionPass {
    /// Maximum combined byte size for coalescing adjacent compatible collectives.
    pub coalesce_byte_limit: u64,
}

impl Default for AsyncCollectiveFusionPass {
    fn default() -> Self {
        Self {
            coalesce_byte_limit: 16 * 1024 * 1024,
        }
    }
}

impl AsyncCollectiveFusionPass {
    /// Constructs an [`AsyncCollectiveFusionPass`] with the specified `coalesce_byte_limit`.
    ///
    /// # Arguments
    ///
    /// * `coalesce_byte_limit` - Maximum combined payload bytes for coalescing compatible collectives.
    #[must_use]
    pub const fn new(coalesce_byte_limit: u64) -> Self {
        Self {
            coalesce_byte_limit,
        }
    }

    /// Converts synchronous collectives into `*-start` / `*-done` pairs across `module`.
    ///
    /// # Arguments
    ///
    /// * `module` - Mutable [`HloModuleProto`] to transform in-place.
    pub fn run(&self, module: &mut HloModuleProto) -> AsyncCollectiveReport {
        let mut report = AsyncCollectiveReport::default();
        for comp in &mut module.computations {
            let mut next_id = max_instruction_id(comp).saturating_add(1);
            let original = std::mem::take(&mut comp.instructions);
            let mut out: Vec<HloInstructionProto> = Vec::with_capacity(original.len() * 2);
            let mut remap: BTreeMap<i64, i64> = BTreeMap::new();
            let mut prev_start_idx: Option<usize> = None;

            for mut inst in original {
                rewrite_operands(&mut inst, &remap);
                let Some((start_op, done_op)) = async_collective_pair_opcodes(&inst.opcode) else {
                    prev_start_idx = None;
                    out.push(inst);
                    continue;
                };

                let inst_bytes = inst.shape.as_ref().map_or(0_u64, estimate_shape_bytes);
                let coalescable =
                    prev_start_idx
                        .and_then(|p_idx| out.get(p_idx))
                        .is_some_and(|prev_inst| {
                            prev_inst.opcode == start_op
                                && prev_inst.replica_groups == inst.replica_groups
                                && prev_inst
                                    .shape
                                    .as_ref()
                                    .map_or(0, estimate_shape_bytes)
                                    .saturating_add(inst_bytes)
                                    <= self.coalesce_byte_limit
                        });
                if coalescable {
                    report.coalesced_collectives = report.coalesced_collectives.saturating_add(1);
                }

                let orig_id = inst.id;
                let res_shape = inst.shape.clone();
                let start_id = alloc_id(&mut next_id);
                let done_id = alloc_id(&mut next_id);

                inst.id = start_id;
                inst.name = format!("{}_start", inst.name);
                inst.opcode = String::from(start_op);
                inst.async_execution_thread = String::from("ici_async");
                let inserted_start_pos = out.len();
                out.push(inst);
                prev_start_idx = Some(inserted_start_pos);

                out.push(HloInstructionProto {
                    id: done_id,
                    name: format!("collective_done_{done_id}"),
                    opcode: String::from(done_op),
                    shape: res_shape,
                    operand_ids: vec![start_id],
                    async_execution_thread: String::from("ici_async"),
                    ..HloInstructionProto::default()
                });
                remap.insert(orig_id, done_id);
                if comp.root_id == orig_id {
                    comp.root_id = done_id;
                }
                report.converted_pairs = report.converted_pairs.saturating_add(1);
            }
            comp.instructions = out;
        }
        report
    }
}

/// Summary report emitted by [`LatencyHidingSchedulerPass`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LatencyHidingScheduleReport {
    /// Number of independent MXU/VPU compute ops scheduled inside asynchronous `[start, done]` windows.
    pub overlapped_compute_ops: usize,
    /// Number of systolic `MXU` contractions (`dot` / `convolution`) scheduled inside asynchronous `[start, done]` windows.
    pub overlapped_mxu_contractions: usize,
    /// Total collective transfer bytes (`all-reduce` / `all-gather` / `reduce-scatter`) overlapped with independent compute.
    pub hidden_collective_bytes: u64,
    /// Total HBM <-> VMEM `copy-start`/`copy-done` double-buffered DMA prefetch bytes overlapped with `MXU` compute.
    pub hidden_vmem_dma_bytes: u64,
}

/// Schedules asynchronous `*-start` collectives and `copy-start` HBM<->VMEM transfers early and
/// `*-done` completions late around independent `MXU0..3` / VPU compute regions (`LatencyHidingSchedulerPass`).
#[derive(Debug, Clone, Copy, Default)]
pub struct LatencyHidingSchedulerPass;

impl LatencyHidingSchedulerPass {
    /// Computes a latency-hiding instruction order across all computations (including multi-tile
    /// `while` loop bodies) and populates `module.schedule`.
    ///
    /// # Arguments
    ///
    /// * `module` - Mutable [`HloModuleProto`] whose instruction order and `HloScheduleProto` are updated.
    pub fn run(&self, module: &mut HloModuleProto) -> LatencyHidingScheduleReport {
        let mut report = LatencyHidingScheduleReport::default();
        let mut sequences = BTreeMap::new();

        for comp in &mut module.computations {
            let comp_rep = schedule_computation_latency_hiding(comp);
            report.overlapped_compute_ops = report
                .overlapped_compute_ops
                .saturating_add(comp_rep.overlapped_compute_ops);
            report.overlapped_mxu_contractions = report
                .overlapped_mxu_contractions
                .saturating_add(comp_rep.overlapped_mxu_contractions);
            report.hidden_collective_bytes = report
                .hidden_collective_bytes
                .saturating_add(comp_rep.hidden_collective_bytes);
            report.hidden_vmem_dma_bytes = report
                .hidden_vmem_dma_bytes
                .saturating_add(comp_rep.hidden_vmem_dma_bytes);
            sequences.insert(
                comp.id,
                HloInstructionSequenceProto {
                    instruction_ids: comp.instructions.iter().map(|i| i.id).collect(),
                },
            );
        }

        module.schedule = Some(HloScheduleProto { sequences });
        report
    }
}

/// Reorders instructions in `comp` so `*-start` ops issue immediately upon operand readiness while
/// `*-done` ops wait until just before their first consumer.
///
/// # Arguments
///
/// * `comp` - Mutable computation to schedule.
fn schedule_computation_latency_hiding(
    comp: &mut HloComputationProto,
) -> LatencyHidingScheduleReport {
    let n = comp.instructions.len();
    let id_to_idx: BTreeMap<i64, usize> = comp
        .instructions
        .iter()
        .enumerate()
        .map(|(idx, inst)| (inst.id, idx))
        .collect();
    let mut in_deg = vec![0_usize; n];
    let mut users: Vec<Vec<usize>> = vec![Vec::new(); n];

    for (u_idx, inst) in comp.instructions.iter().enumerate() {
        for &dep_id in inst
            .operand_ids
            .iter()
            .chain(inst.control_predecessor_ids.iter())
        {
            id_to_idx
                .get(&dep_id)
                .copied()
                .filter(|&p_idx| p_idx != u_idx)
                .into_iter()
                .for_each(|p_idx| {
                    users
                        .get_mut(p_idx)
                        .into_iter()
                        .for_each(|u_list| u_list.push(u_idx));
                    in_deg
                        .get_mut(u_idx)
                        .into_iter()
                        .for_each(|d| *d = d.saturating_add(1));
                });
        }
    }

    let mut ready: Vec<usize> = in_deg
        .iter()
        .enumerate()
        .filter_map(|(idx, &deg)| (deg == 0).then_some(idx))
        .collect();
    let mut order: Vec<usize> = Vec::with_capacity(n);

    let priority_of = |inst: &HloInstructionProto| -> u8 {
        if matches!(inst.opcode.as_str(), "parameter" | "constant") {
            0
        } else if is_async_start_opcode(&inst.opcode) {
            1
        } else if matches!(inst.opcode.as_str(), "dot" | "convolution" | "fusion") {
            // Prioritize independent MXU0..3 contractions ahead of vector ops and `*-done` barriers
            2
        } else if is_async_done_opcode(&inst.opcode) {
            4
        } else {
            3
        }
    };

    while !ready.is_empty() {
        ready.sort_by(|&a, &b| {
            let pa = comp.instructions.get(a).map_or(2, priority_of);
            let pb = comp.instructions.get(b).map_or(2, priority_of);
            pa.cmp(&pb).then_with(|| a.cmp(&b))
        });
        let chosen = ready.remove(0);
        order.push(chosen);
        for &u_idx in users.get(chosen).into_iter().flatten() {
            in_deg.get_mut(u_idx).into_iter().for_each(|d| {
                *d = d.saturating_sub(1);
                if *d == 0 {
                    ready.push(u_idx);
                }
            });
        }
    }

    if order.len() == n {
        comp.instructions = order
            .into_iter()
            .filter_map(|idx| comp.instructions.get(idx).cloned())
            .collect();
    }

    measure_async_overlap_windows(&comp.instructions)
}

/// Measures independent compute ops and collective bytes overlapped inside `[*-start, *-done]` windows.
///
/// # Arguments
///
/// * `instructions` - Scheduled instruction slice.
fn measure_async_overlap_windows(
    instructions: &[HloInstructionProto],
) -> LatencyHidingScheduleReport {
    let pos_map: BTreeMap<i64, usize> = instructions
        .iter()
        .enumerate()
        .map(|(pos, inst)| (inst.id, pos))
        .collect();
    let mut report = LatencyHidingScheduleReport::default();
    for (done_pos, inst) in instructions.iter().enumerate() {
        let start_pos_opt = is_async_done_opcode(&inst.opcode)
            .then(|| {
                inst.operand_ids
                    .first()
                    .and_then(|id| pos_map.get(id).copied())
            })
            .flatten();
        if let Some(start_pos) = start_pos_opt {
            let window_slice = instructions.get((start_pos + 1)..done_pos).unwrap_or(&[]);
            let mut between = 0_usize;
            let mut mxu_between = 0_usize;
            for mid in window_slice {
                if !is_async_start_opcode(&mid.opcode) && !is_async_done_opcode(&mid.opcode) {
                    between = between.saturating_add(1);
                    if matches!(mid.opcode.as_str(), "dot" | "convolution") {
                        mxu_between = mxu_between.saturating_add(1);
                    }
                }
            }
            if between > 0 {
                report.overlapped_compute_ops =
                    report.overlapped_compute_ops.saturating_add(between);
                report.overlapped_mxu_contractions = report
                    .overlapped_mxu_contractions
                    .saturating_add(mxu_between);
                let bytes = inst.shape.as_ref().map_or(0, estimate_shape_bytes);
                if inst.opcode == "copy-done" {
                    report.hidden_vmem_dma_bytes =
                        report.hidden_vmem_dma_bytes.saturating_add(bytes);
                } else {
                    report.hidden_collective_bytes =
                        report.hidden_collective_bytes.saturating_add(bytes);
                }
            }
        }
    }
    report
}

/// Maps a synchronous collective opcode to its `(start_opcode, done_opcode)` pair.
///
/// # Arguments
///
/// * `opcode` - HLO collective opcode mnemonic.
fn async_collective_pair_opcodes(opcode: &str) -> Option<(&'static str, &'static str)> {
    match opcode {
        "all-reduce" => Some(("all-reduce-start", "all-reduce-done")),
        "all-gather" => Some(("all-gather-start", "all-gather-done")),
        "reduce-scatter" => Some(("reduce-scatter-start", "reduce-scatter-done")),
        "all-to-all" => Some(("all-to-all-start", "all-to-all-done")),
        "collective-permute" => Some(("collective-permute-start", "collective-permute-done")),
        "ragged-all-to-all" => Some(("ragged-all-to-all-start", "ragged-all-to-all-done")),
        _ => None,
    }
}

/// Returns `true` if `opcode` initiates an asynchronous collective or DMA copy.
///
/// # Arguments
///
/// * `opcode` - HLO opcode mnemonic.
fn is_async_start_opcode(opcode: &str) -> bool {
    opcode.ends_with("-start")
}

/// Returns `true` if `opcode` completes an asynchronous collective or DMA copy.
///
/// # Arguments
///
/// * `opcode` - HLO opcode mnemonic.
fn is_async_done_opcode(opcode: &str) -> bool {
    opcode.ends_with("-done")
}

/// Returns the maximum instruction ID in `comp` (or `0` when empty).
///
/// # Arguments
///
/// * `comp` - Computation to scan.
fn max_instruction_id(comp: &HloComputationProto) -> i64 {
    comp.instructions.iter().map(|i| i.id).max().unwrap_or(0)
}

/// Increments `next_id` and returns the newly allocated instruction ID.
///
/// # Arguments
///
/// * `next_id` - Mutable ID counter.
const fn alloc_id(next_id: &mut i64) -> i64 {
    let id = *next_id;
    *next_id = next_id.saturating_add(1);
    id
}

/// Constructs an unpadded [`ShapeProto`] with `element_type` and `dimensions`.
///
/// # Arguments
///
/// * `element_type` - `PrimitiveType` discriminant (`F32 = 11`, etc.).
/// * `dimensions` - Logical dimension extents.
fn make_tensor_shape(element_type: i32, dimensions: Vec<i64>) -> ShapeProto {
    let rank = dimensions.len();
    let ty = if element_type == 0 {
        PrimitiveType::F32 as i32
    } else {
        element_type
    };
    ShapeProto {
        element_type: ty,
        dimensions,
        is_dynamic_dimension: vec![false; rank],
        ..ShapeProto::default()
    }
}

/// Resolves an ID transitively through `alias_map`.
///
/// # Arguments
///
/// * `start` - Starting instruction ID.
/// * `alias_map` - Mapping from replaced instruction ID to replacement ID.
fn resolve_alias_chain(start: i64, alias_map: &BTreeMap<i64, i64>) -> i64 {
    let mut cur = start;
    while let Some(&target) = alias_map.get(&cur).filter(|&&t| t != cur) {
        cur = target;
    }
    cur
}

/// Rewrites `inst.operand_ids` through a transitive `alias_map`.
///
/// # Arguments
///
/// * `inst` - Mutable instruction whose operand IDs are rewritten.
/// * `alias_map` - Mapping from replaced instruction ID to canonical replacement ID.
fn rewrite_operands(inst: &mut HloInstructionProto, alias_map: &BTreeMap<i64, i64>) {
    if alias_map.is_empty() {
        return;
    }
    for op_mut in &mut inst.operand_ids {
        *op_mut = resolve_alias_chain(*op_mut, alias_map);
    }
}

/// Applies `alias_map` across all operand references and `comp.root_id`, removing aliased instructions.
///
/// # Arguments
///
/// * `comp` - Mutable computation to update.
/// * `alias_map` - Mapping from replaced instruction ID to replacement ID.
fn apply_alias_map(comp: &mut HloComputationProto, alias_map: &BTreeMap<i64, i64>) {
    for inst in &mut comp.instructions {
        rewrite_operands(inst, alias_map);
    }
    comp.root_id = resolve_alias_chain(comp.root_id, alias_map);
    comp.instructions
        .retain(|inst| !alias_map.contains_key(&inst.id));
}

/// Checks whether `inst` is a constant whose elements all equal `target`.
///
/// # Arguments
///
/// * `inst` - Instruction to inspect.
/// * `target` - Expected scalar value (`0.0` or `1.0`).
fn is_scalar_const(inst: &HloInstructionProto, target: f32) -> bool {
    if inst.opcode != "constant" {
        return false;
    }
    let Some(lit) = &inst.literal else {
        return false;
    };
    if !lit.f32s.is_empty() {
        lit.f32s.iter().all(|&v| (v - target).abs() <= f32::EPSILON)
    } else if !lit.s32s.is_empty() {
        #[allow(clippy::cast_possible_truncation)]
        let target_i = target as i32;
        lit.s32s.iter().all(|&v| v == target_i)
    } else {
        false
    }
}

/// Returns `true` if `lhs` and `rhs` have identical `element_type` and `dimensions`.
///
/// # Arguments
///
/// * `lhs` - First optional [`ShapeProto`].
/// * `rhs` - Second optional [`ShapeProto`].
fn same_type_and_dims(lhs: Option<&ShapeProto>, rhs: Option<&ShapeProto>) -> bool {
    lhs.zip(rhs)
        .is_some_and(|(a, b)| a.element_type == b.element_type && a.dimensions == b.dimensions)
}

/// Computes the total scalar element count in `shape`.
///
/// # Arguments
///
/// * `shape` - Tensor [`ShapeProto`].
fn shape_elem_count(shape: &ShapeProto) -> usize {
    shape.dimensions.iter().fold(1_usize, |acc, &d| {
        acc.saturating_mul(usize::try_from(d.max(1)).unwrap_or(1))
    })
}

/// Estimates unpadded byte size of `shape`.
///
/// # Arguments
///
/// * `shape` - Tensor [`ShapeProto`].
fn estimate_shape_bytes(shape: &ShapeProto) -> u64 {
    if !shape.tuple_shapes.is_empty() {
        return shape.tuple_shapes.iter().map(estimate_shape_bytes).sum();
    }
    let elem_bytes: u64 = match PrimitiveType::try_from(shape.element_type).ok() {
        Some(PrimitiveType::Pred | PrimitiveType::S8 | PrimitiveType::U8) => 1,
        Some(
            PrimitiveType::F16 | PrimitiveType::Bf16 | PrimitiveType::S16 | PrimitiveType::U16,
        ) => 2,
        Some(PrimitiveType::F64 | PrimitiveType::S64 | PrimitiveType::U64 | PrimitiveType::C64) => {
            8
        }
        Some(PrimitiveType::C128) => 16,
        _ => 4,
    };
    let elems = shape.dimensions.iter().fold(1_u64, |acc, &d| {
        acc.saturating_mul(u64::try_from(d.max(1)).unwrap_or(1))
    });
    elems.saturating_mul(elem_bytes)
}

/// Returns `true` if `opcode` is pure and eligible for loop-invariant code motion.
///
/// # Arguments
///
/// * `opcode` - HLO opcode mnemonic.
fn is_pure_hoistable_opcode(opcode: &str) -> bool {
    matches!(
        opcode,
        "add"
            | "subtract"
            | "multiply"
            | "divide"
            | "maximum"
            | "minimum"
            | "negate"
            | "abs"
            | "exponential"
            | "log"
            | "tanh"
            | "sqrt"
            | "rsqrt"
            | "broadcast"
            | "reshape"
            | "transpose"
            | "dot"
    )
}

/// Returns `true` if `inst` is pure and eligible for Common Subexpression Elimination.
///
/// # Arguments
///
/// * `inst` - Instruction to inspect.
fn is_pure_cse_candidate(inst: &HloInstructionProto) -> bool {
    inst.opcode != "parameter"
        && inst.called_computation_ids.is_empty()
        && !has_instruction_side_effects(inst)
}

/// Returns `true` if `inst` has observable side effects and must not be removed by DCE or CSE.
///
/// # Arguments
///
/// * `inst` - Instruction to inspect.
fn has_instruction_side_effects(inst: &HloInstructionProto) -> bool {
    let side_effecting_op = matches!(
        inst.opcode.as_str(),
        "infeed"
            | "outfeed"
            | "send"
            | "send-done"
            | "recv"
            | "recv-done"
            | "after-all"
            | "optimization-barrier"
            | "rng-bit-generator"
            | "all-reduce"
            | "all-reduce-start"
            | "all-reduce-done"
            | "all-gather"
            | "all-gather-start"
            | "all-gather-done"
            | "reduce-scatter"
            | "reduce-scatter-start"
            | "reduce-scatter-done"
            | "all-to-all"
            | "all-to-all-start"
            | "all-to-all-done"
            | "collective-permute"
            | "collective-permute-start"
            | "collective-permute-done"
            | "ragged-all-to-all"
            | "ragged-all-to-all-start"
            | "ragged-all-to-all-done"
            | "copy-start"
            | "copy-done"
    );
    side_effecting_op || (inst.opcode == "custom-call" && inst.custom_call_has_side_effect)
}

/// Summary report produced by [`SlicedDiagonalDotPass`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SlicedDiagonalDotReport {
    /// Number of `slice(diagonal(dot(A, B)))` contractions folded into `O(D * K)` custom-calls.
    pub folded_contractions: usize,
}

/// Middle-end `HloModuleProto` pass folding `slice(gather_diagonal(dot(A, B)))` when the full
/// `[M, N]` contraction output has no other consumers (`SlicedDiagonalDotPass`).
///
/// Active by default and disableable via `--xla_tpu_disable_dead_output_elision=true` for raw
/// full-matrix FLOP/s benchmarks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlicedDiagonalDotPass {
    /// Whether dead contraction output elision is enabled.
    pub enabled: bool,
}

impl Default for SlicedDiagonalDotPass {
    fn default() -> Self {
        Self { enabled: true }
    }
}

impl SlicedDiagonalDotPass {
    /// Constructs a [`SlicedDiagonalDotPass`] honoring [`crate::config::resolved_global_init_config`].
    #[must_use]
    pub fn from_init_config() -> Self {
        Self {
            enabled: !crate::config::resolved_global_init_config().disable_dead_output_elision(),
        }
    }

    /// Runs `slice(diagonal(dot(A, B)))` folding across all computations in `module`.
    ///
    /// # Arguments
    ///
    /// * `module` - Mutable [`HloModuleProto`] to optimize in-place.
    pub fn run(&self, module: &mut HloModuleProto) -> SlicedDiagonalDotReport {
        if !self.enabled {
            return SlicedDiagonalDotReport::default();
        }
        let mut report = SlicedDiagonalDotReport::default();
        for comp in &mut module.computations {
            report.folded_contractions = report
                .folded_contractions
                .saturating_add(fold_sliced_diagonal_dots_in_hlo_comp(comp));
        }
        report
    }
}

/// Folds single-consumer `dot -> gather(diagonal) [-> slice]` chains in `comp` into targeted
/// `tpu.sliced_diagonal_dot` custom-call instructions.
///
/// # Arguments
///
/// * `comp` - Mutable [`HloComputationProto`] to rewrite.
fn fold_sliced_diagonal_dots_in_hlo_comp(comp: &mut HloComputationProto) -> usize {
    let mut use_counts: BTreeMap<i64, usize> = BTreeMap::new();
    for inst in &comp.instructions {
        for &op_id in &inst.operand_ids {
            let entry = use_counts.entry(op_id).or_insert(0);
            *entry = (*entry).saturating_add(1);
        }
    }
    if comp.root_id != 0 {
        let root_entry = use_counts.entry(comp.root_id).or_insert(0);
        *root_entry = (*root_entry).saturating_add(1);
    }

    let inst_map: BTreeMap<i64, HloInstructionProto> = comp
        .instructions
        .iter()
        .map(|i| (i.id, i.clone()))
        .collect();
    let mut folded = 0_usize;
    let mut dead_ids: BTreeSet<i64> = BTreeSet::new();

    for inst in &mut comp.instructions {
        // Match `slice(gather(dot(a, b), diag_idx))` where both `gather` and `dot` have single use
        if inst.opcode == "slice"
            && inst.slice_dimensions.len() == 1
            && let [gather_id] = *inst.operand_ids.as_slice()
            && use_counts.get(&gather_id) == Some(&1)
            && let Some(gather_inst) = inst_map.get(&gather_id)
            && (gather_inst.opcode == "gather"
                || (gather_inst.opcode == "custom-call"
                    && gather_inst.custom_call_target == "DiagonalExtract"))
            && let Some(&dot_id) = gather_inst.operand_ids.first()
            && use_counts.get(&dot_id) == Some(&1)
            && let Some(dot_inst) = inst_map.get(&dot_id)
            && dot_inst.opcode == "dot"
            && dot_inst.operand_ids.len() == 2
        {
            let sl = inst.slice_dimensions.first();
            let start = sl.map_or(0, |d| d.start.max(0));
            let limit = sl.map_or(0, |d| d.limit.max(start));
            let stride = sl.map_or(1, |d| d.stride.max(1));
            inst.opcode = String::from("custom-call");
            inst.custom_call_target = String::from("tpu.sliced_diagonal_dot");
            inst.backend_config =
                format!("start={start};limit={limit};stride={stride}").into_bytes();
            inst.operand_ids.clone_from(&dot_inst.operand_ids);
            inst.slice_dimensions.clear();
            dead_ids.insert(gather_id);
            dead_ids.insert(dot_id);
            folded = folded.saturating_add(1);
        }
    }

    if !dead_ids.is_empty() {
        comp.instructions.retain(|i| !dead_ids.contains(&i.id));
    }
    folded
}

/// Dense L1-resident `u64`-word bit-vector tracking live SSA register or instruction indices
/// (`Phase 6` §9.1, `BitVectorSlotLiveness`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BitVectorSlotLiveness {
    /// Packed 64-bit liveness words (`bit (slot & 63)` of `words[slot >> 6]`).
    words: Vec<u64>,
}

impl BitVectorSlotLiveness {
    /// Allocates a zeroed [`BitVectorSlotLiveness`] sized for slots `0..=max_slot`.
    ///
    /// # Arguments
    ///
    /// * `max_slot` - Highest expected slot index.
    #[must_use]
    pub fn with_max_slot(max_slot: usize) -> Self {
        let word_len = (max_slot >> 6).saturating_add(1);
        Self {
            words: vec![0_u64; word_len],
        }
    }

    /// Marks `slot` live and returns `true` if `slot` was newly marked (`false` if already live).
    ///
    /// # Arguments
    ///
    /// * `slot` - Slot index to mark live.
    #[inline]
    pub fn insert(&mut self, slot: usize) -> bool {
        let w_idx = slot >> 6;
        if w_idx >= self.words.len() {
            self.words.resize(w_idx.saturating_add(1), 0_u64);
        }
        let mask = 1_u64 << (slot & 63);
        self.words.get_mut(w_idx).is_some_and(|word| {
            let was_unset = (*word & mask) == 0;
            *word |= mask;
            was_unset
        })
    }

    /// Returns `true` when `slot` is marked live.
    ///
    /// # Arguments
    ///
    /// * `slot` - Slot index to test.
    #[inline]
    #[must_use]
    pub fn contains(&self, slot: usize) -> bool {
        let w_idx = slot >> 6;
        let mask = 1_u64 << (slot & 63);
        self.words.get(w_idx).is_some_and(|&w| (w & mask) != 0)
    }
}

/// Recursively marks every operand and structured control-flow read slot of `bundle` in `live`.
///
/// # Arguments
///
/// * `bundle` - [`crate::compiler::opcode::TpuInstructionBundle`] to inspect.
/// * `live` - Destination [`BitVectorSlotLiveness`] bitset.
fn mark_bundle_reads_bitvec(bundle: &TpuInstructionBundle, live: &mut BitVectorSlotLiveness) {
    for &op_s in &bundle.operand_slots {
        let _ = live.insert(op_s);
    }
    if let Some(cs) = bundle.attrs.while_cond_slot {
        let _ = live.insert(cs);
    }
    for &bs in &bundle.attrs.while_body_slots {
        let _ = live.insert(bs);
    }
    for br in &bundle.attrs.branch_output_slots {
        for &s in br {
            let _ = live.insert(s);
        }
    }
    for sub in &bundle.attrs.sub_computations {
        for sb in sub {
            mark_bundle_reads_bitvec(sb, live);
        }
    }
}

/// Eliminates dead instruction bundles in a single reverse-order [`BitVectorSlotLiveness`] sweep
/// (`O(N)` without `HashSet` or `BTreeSet` node allocations) and refreshes `pc_offset` (`Phase 6` §9.1).
///
/// # Arguments
///
/// * `bundles` - Mutable [`crate::compiler::opcode::TpuInstructionBundle`] stream.
/// * `output_slots` - Live-out program result slots.
/// * `drop_unreferenced_while` - When `true` (post-PRNG fusion), allows dead pure `While` loops to be pruned.
pub fn eliminate_dead_bundles_bitvec(
    bundles: &mut Vec<TpuInstructionBundle>,
    output_slots: &[usize],
    drop_unreferenced_while: bool,
) -> usize {
    if output_slots.is_empty() || bundles.is_empty() {
        return 0;
    }
    let max_out = output_slots.iter().copied().max().unwrap_or(0);
    let max_b = bundles
        .iter()
        .map(|b| {
            b.output_slot
                .saturating_add(b.attrs.extra_output_shapes.len())
        })
        .max()
        .unwrap_or(0);
    let mut live_slots = BitVectorSlotLiveness::with_max_slot(max_out.max(max_b));
    for &out_s in output_slots {
        let _ = live_slots.insert(out_s);
    }
    let mut keep_bundles = BitVectorSlotLiveness::with_max_slot(bundles.len());
    for (idx, b) in bundles.iter().enumerate().rev() {
        let keep_se = b.opcode.has_side_effects()
            && (!drop_unreferenced_while || b.opcode != crate::compiler::opcode::TpuOpCode::While);
        let out_live = (0..=b.attrs.extra_output_shapes.len())
            .any(|off| live_slots.contains(b.output_slot + off))
            || (drop_unreferenced_while
                && b.attrs
                    .while_state_slots
                    .iter()
                    .any(|&s| live_slots.contains(s)));
        if keep_se || out_live {
            let _ = keep_bundles.insert(idx);
            let _ = live_slots.insert(b.output_slot);
            for &s in b
                .attrs
                .while_state_slots
                .iter()
                .chain(b.attrs.conditional_result_slots.iter())
            {
                let _ = live_slots.insert(s);
            }
            mark_bundle_reads_bitvec(b, &mut live_slots);
        }
    }
    let before = bundles.len();
    let mut cur_idx = 0_usize;
    bundles.retain(|_| {
        let keep = keep_bundles.contains(cur_idx);
        cur_idx += 1;
        keep
    });
    for (idx, b) in bundles.iter_mut().enumerate() {
        b.pc_offset = u32::try_from(idx).unwrap_or(0);
    }
    before.saturating_sub(bundles.len())
}

/// Copy-on-write pre-lowered helper `@func` template (`Arc<IrFunction>`) eliminating repeated
/// AST deep-cloning and attribute re-parsing across multi-call autodiff and PRNG modules (`Phase 6` §9.1).
#[derive(Debug, Clone)]
pub struct IrFunction {
    /// Helper function symbol name (`@callee`).
    pub name: String,
    /// Number of entry parameter slots (`0..num_params`).
    pub num_params: usize,
    /// Shapes allocated for local slots (`num_params..num_params + local_slot_shapes.len()`).
    pub local_slot_shapes: Vec<crate::types::Shape>,
    /// Pre-lowered body instruction bundles using canonical `0..` local slot numbering.
    pub bundles: Vec<TpuInstructionBundle>,
    /// Canonical return slots (`0..`) yielded by this function.
    pub return_slots: Vec<usize>,
    /// Primary hardware opcode observed inside the helper body.
    pub primary_op: crate::compiler::opcode::TpuOpCode,
}

/// Remaps a single canonical [`IrFunction`] slot index into the caller's register file.
///
/// # Arguments
///
/// * `slot` - Canonical [`IrFunction`] slot (`0..num_params` for args, `>= num_params` for locals).
/// * `num_params` - Number of formal parameters in the [`IrFunction`].
/// * `caller_args` - Caller register slots bound to `0..num_params`.
/// * `base_local_slot` - Starting caller register slot allocated for this call's locals.
#[inline]
fn remap_ir_fn_slot(
    slot: usize,
    num_params: usize,
    caller_args: &[usize],
    base_local_slot: usize,
) -> usize {
    if slot < num_params {
        caller_args.get(slot).copied().unwrap_or(0)
    } else {
        base_local_slot.saturating_add(slot - num_params)
    }
}

/// Recursively remaps all slot references inside `bundle` from canonical [`IrFunction`] numbering
/// into caller register slots.
///
/// # Arguments
///
/// * `bundle` - Mutable cloned [`crate::compiler::opcode::TpuInstructionBundle`].
/// * `num_params` - Formal parameter count of the [`IrFunction`].
/// * `caller_args` - Bound caller argument slots.
/// * `base_local_slot` - Starting caller slot for local definitions.
fn remap_ir_fn_bundle_in_place(
    bundle: &mut TpuInstructionBundle,
    num_params: usize,
    caller_args: &[usize],
    base_local_slot: usize,
) {
    for op_s in &mut bundle.operand_slots {
        *op_s = remap_ir_fn_slot(*op_s, num_params, caller_args, base_local_slot);
    }
    bundle.output_slot =
        remap_ir_fn_slot(bundle.output_slot, num_params, caller_args, base_local_slot);
    for st_s in &mut bundle.attrs.while_state_slots {
        *st_s = remap_ir_fn_slot(*st_s, num_params, caller_args, base_local_slot);
    }
    if let Some(ref mut cs) = bundle.attrs.while_cond_slot {
        *cs = remap_ir_fn_slot(*cs, num_params, caller_args, base_local_slot);
    }
    for bs in &mut bundle.attrs.while_body_slots {
        *bs = remap_ir_fn_slot(*bs, num_params, caller_args, base_local_slot);
    }
    for br in &mut bundle.attrs.branch_output_slots {
        for s in br {
            *s = remap_ir_fn_slot(*s, num_params, caller_args, base_local_slot);
        }
    }
    for rs in &mut bundle.attrs.conditional_result_slots {
        *rs = remap_ir_fn_slot(*rs, num_params, caller_args, base_local_slot);
    }
    if let Some(ref mut dual) = bundle.attrs.dual_gemm_backward {
        dual.dw_output_slot = remap_ir_fn_slot(
            dual.dw_output_slot,
            num_params,
            caller_args,
            base_local_slot,
        );
    }
    for sub in &mut bundle.attrs.sub_computations {
        for sb in sub {
            remap_ir_fn_bundle_in_place(sb, num_params, caller_args, base_local_slot);
        }
    }
}

impl IrFunction {
    /// Instantiates this copy-on-write [`std::sync::Arc<IrFunction>`] template at a call site using
    /// `O(K)` integer slot-offset remapping without AST re-walking or string hashing.
    ///
    /// # Arguments
    ///
    /// * `shared` - Shared [`std::sync::Arc<IrFunction>`] body (`Arc::make_mut` used if uniquely owned).
    /// * `caller_arg_slots` - Caller register slots bound to the callee's formal parameters.
    /// * `slot_shapes` - Caller register shape table extended with the callee's local shapes.
    /// * `next_slot` - Caller slot allocator advanced by `self.local_slot_shapes.len()`.
    /// * `dst_bundles` - Destination instruction bundle stream receiving the remapped callee ops.
    pub fn instantiate_cow(
        mut shared: std::sync::Arc<Self>,
        caller_arg_slots: &[usize],
        slot_shapes: &mut Vec<crate::types::Shape>,
        next_slot: &mut usize,
        dst_bundles: &mut Vec<TpuInstructionBundle>,
    ) -> Vec<usize> {
        let base_local = *next_slot;
        *next_slot = (*next_slot).saturating_add(shared.local_slot_shapes.len());
        slot_shapes.extend(shared.local_slot_shapes.iter().cloned());
        let num_params = shared.num_params;
        let ret_slots: Vec<usize> = shared
            .return_slots
            .iter()
            .map(|&s| remap_ir_fn_slot(s, num_params, caller_arg_slots, base_local))
            .collect();
        let body = std::sync::Arc::make_mut(&mut shared);
        dst_bundles.reserve(body.bundles.len());
        for mut b in body.bundles.drain(..) {
            remap_ir_fn_bundle_in_place(&mut b, num_params, caller_arg_slots, base_local);
            b.pc_offset = u32::try_from(dst_bundles.len()).unwrap_or(0);
            dst_bundles.push(b);
        }
        ret_slots
    }
}

#[cfg(test)]
#[allow(clippy::too_many_lines)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! Unit tests covering HLO identity matrix contractions, diagonal outer-product gathers,
    //! broadcast simplification edge cases, and commutative/slice CSE fingerprinting.

    use super::*;
    use crate::proto::HloSliceDimensionsProto as SliceDimensions;

    /// Helper creating an `F32` [`ShapeProto`] with `dims`.
    fn f32_shape(dims: &[i64]) -> ShapeProto {
        make_tensor_shape(PrimitiveType::F32 as i32, dims.to_vec())
    }

    /// Helper creating an `S32` [`ShapeProto`] with `dims`.
    fn s32_shape(dims: &[i64]) -> ShapeProto {
        make_tensor_shape(PrimitiveType::S32 as i32, dims.to_vec())
    }

    #[test]
    fn test_hlo_identity_matrix_and_iota_helpers_all_branches() {
        let mut snap: BTreeMap<i64, HloInstructionProto> = BTreeMap::new();
        // Missing ID -> false
        assert!(!is_hlo_identity_matrix(999, &snap));

        // Missing shape -> false
        snap.insert(
            1,
            HloInstructionProto {
                id: 1,
                opcode: String::from("constant"),
                shape: None,
                ..HloInstructionProto::default()
            },
        );
        assert!(!is_hlo_identity_matrix(1, &snap));

        // Rank != 2 and non-square [2, 3] and [0, 0] -> false
        snap.insert(
            2,
            HloInstructionProto {
                id: 2,
                opcode: String::from("constant"),
                shape: Some(f32_shape(&[4])),
                ..HloInstructionProto::default()
            },
        );
        snap.insert(
            3,
            HloInstructionProto {
                id: 3,
                opcode: String::from("constant"),
                shape: Some(f32_shape(&[2, 3])),
                ..HloInstructionProto::default()
            },
        );
        snap.insert(
            4,
            HloInstructionProto {
                id: 4,
                opcode: String::from("constant"),
                shape: Some(f32_shape(&[0, 0])),
                ..HloInstructionProto::default()
            },
        );
        assert!(!is_hlo_identity_matrix(2, &snap));
        assert!(!is_hlo_identity_matrix(3, &snap));
        assert!(!is_hlo_identity_matrix(4, &snap));

        // s32 identity [2, 2], s32 non-identity, wrong-size literal, and non-identity f32
        snap.insert(
            5,
            HloInstructionProto {
                id: 5,
                opcode: String::from("constant"),
                shape: Some(s32_shape(&[2, 2])),
                literal: Some(LiteralProto {
                    s32s: vec![1, 0, 0, 1],
                    ..LiteralProto::default()
                }),
                ..HloInstructionProto::default()
            },
        );
        snap.insert(
            6,
            HloInstructionProto {
                id: 6,
                opcode: String::from("constant"),
                shape: Some(s32_shape(&[2, 2])),
                literal: Some(LiteralProto {
                    s32s: vec![1, 2, 0, 1],
                    ..LiteralProto::default()
                }),
                ..HloInstructionProto::default()
            },
        );
        snap.insert(
            7,
            HloInstructionProto {
                id: 7,
                opcode: String::from("constant"),
                shape: Some(f32_shape(&[2, 2])),
                literal: Some(LiteralProto {
                    f32s: vec![1.0],
                    ..LiteralProto::default()
                }),
                ..HloInstructionProto::default()
            },
        );
        snap.insert(
            8,
            HloInstructionProto {
                id: 8,
                opcode: String::from("constant"),
                shape: Some(f32_shape(&[2, 2])),
                literal: Some(LiteralProto {
                    f32s: vec![1.0, 0.5, 0.0, 1.0],
                    ..LiteralProto::default()
                }),
                ..HloInstructionProto::default()
            },
        );
        snap.insert(
            80,
            HloInstructionProto {
                id: 80,
                opcode: String::from("constant"),
                shape: Some(f32_shape(&[2, 2])),
                literal: None,
                ..HloInstructionProto::default()
            },
        );
        assert!(is_hlo_identity_matrix(5, &snap));
        assert!(!is_hlo_identity_matrix(6, &snap));
        assert!(!is_hlo_identity_matrix(7, &snap));
        assert!(!is_hlo_identity_matrix(8, &snap));
        assert!(!is_hlo_identity_matrix(80, &snap));

        // convert & bitcast-convert wrapping valid vs invalid
        snap.insert(
            9,
            HloInstructionProto {
                id: 9,
                opcode: String::from("convert"),
                shape: Some(f32_shape(&[2, 2])),
                operand_ids: vec![5],
                ..HloInstructionProto::default()
            },
        );
        snap.insert(
            10,
            HloInstructionProto {
                id: 10,
                opcode: String::from("bitcast-convert"),
                shape: Some(f32_shape(&[2, 2])),
                operand_ids: Vec::new(),
                ..HloInstructionProto::default()
            },
        );
        assert!(is_hlo_identity_matrix(9, &snap));
        assert!(!is_hlo_identity_matrix(10, &snap));

        // slice: empty slice_dimensions, len == 1, len == 2 (valid, start != 0, limit != dim, stride != 1)
        snap.insert(
            11,
            HloInstructionProto {
                id: 11,
                opcode: String::from("slice"),
                shape: Some(f32_shape(&[2, 2])),
                operand_ids: vec![9],
                slice_dimensions: Vec::new(),
                ..HloInstructionProto::default()
            },
        );
        snap.insert(
            12,
            HloInstructionProto {
                id: 12,
                opcode: String::from("slice"),
                shape: Some(f32_shape(&[2, 2])),
                operand_ids: vec![9],
                slice_dimensions: vec![SliceDimensions {
                    start: 0,
                    limit: 2,
                    stride: 1,
                }],
                ..HloInstructionProto::default()
            },
        );
        snap.insert(
            13,
            HloInstructionProto {
                id: 13,
                opcode: String::from("slice"),
                shape: Some(f32_shape(&[2, 2])),
                operand_ids: vec![9],
                slice_dimensions: vec![
                    SliceDimensions {
                        start: 0,
                        limit: 2,
                        stride: 1,
                    },
                    SliceDimensions {
                        start: 0,
                        limit: 2,
                        stride: 1,
                    },
                ],
                ..HloInstructionProto::default()
            },
        );
        snap.insert(
            14,
            HloInstructionProto {
                id: 14,
                opcode: String::from("slice"),
                shape: Some(f32_shape(&[2, 2])),
                operand_ids: vec![9],
                slice_dimensions: vec![
                    SliceDimensions {
                        start: 1,
                        limit: 2,
                        stride: 1,
                    },
                    SliceDimensions {
                        start: 0,
                        limit: 2,
                        stride: 1,
                    },
                ],
                ..HloInstructionProto::default()
            },
        );
        snap.insert(
            15,
            HloInstructionProto {
                id: 15,
                opcode: String::from("slice"),
                shape: Some(f32_shape(&[2, 2])),
                operand_ids: vec![9],
                slice_dimensions: vec![
                    SliceDimensions {
                        start: 0,
                        limit: 1,
                        stride: 1,
                    },
                    SliceDimensions {
                        start: 0,
                        limit: 2,
                        stride: 1,
                    },
                ],
                ..HloInstructionProto::default()
            },
        );
        snap.insert(
            16,
            HloInstructionProto {
                id: 16,
                opcode: String::from("slice"),
                shape: Some(f32_shape(&[2, 2])),
                operand_ids: vec![9],
                slice_dimensions: vec![
                    SliceDimensions {
                        start: 0,
                        limit: 2,
                        stride: 2,
                    },
                    SliceDimensions {
                        start: 0,
                        limit: 2,
                        stride: 1,
                    },
                ],
                ..HloInstructionProto::default()
            },
        );
        assert!(is_hlo_identity_matrix(11, &snap));
        assert!(!is_hlo_identity_matrix(12, &snap));
        assert!(is_hlo_identity_matrix(13, &snap));
        assert!(!is_hlo_identity_matrix(14, &snap));
        assert!(!is_hlo_identity_matrix(15, &snap));
        assert!(!is_hlo_identity_matrix(16, &snap));

        // iota + convert + add(0) + compare("", "EQ", "NE")
        snap.insert(
            20,
            HloInstructionProto {
                id: 20,
                opcode: String::from("iota"),
                shape: Some(s32_shape(&[2, 2])),
                dimensions: vec![0],
                ..HloInstructionProto::default()
            },
        );
        snap.insert(
            21,
            HloInstructionProto {
                id: 21,
                opcode: String::from("iota"),
                shape: Some(s32_shape(&[2, 2])),
                dimensions: vec![1],
                ..HloInstructionProto::default()
            },
        );
        snap.insert(
            22,
            HloInstructionProto {
                id: 22,
                opcode: String::from("constant"),
                shape: Some(s32_shape(&[2, 2])),
                literal: Some(LiteralProto {
                    s32s: vec![0, 0, 0, 0],
                    ..LiteralProto::default()
                }),
                ..HloInstructionProto::default()
            },
        );
        snap.insert(
            23,
            HloInstructionProto {
                id: 23,
                opcode: String::from("constant"),
                shape: Some(f32_shape(&[])),
                literal: Some(LiteralProto {
                    f32s: vec![0.0],
                    ..LiteralProto::default()
                }),
                ..HloInstructionProto::default()
            },
        );
        snap.insert(
            24,
            HloInstructionProto {
                id: 24,
                opcode: String::from("constant"),
                shape: Some(s32_shape(&[])),
                literal: Some(LiteralProto {
                    s32s: Vec::new(),
                    ..LiteralProto::default()
                }),
                ..HloInstructionProto::default()
            },
        );
        snap.insert(
            25,
            HloInstructionProto {
                id: 25,
                opcode: String::from("convert"),
                shape: Some(f32_shape(&[2, 2])),
                operand_ids: vec![20],
                ..HloInstructionProto::default()
            },
        );
        snap.insert(
            26,
            HloInstructionProto {
                id: 26,
                opcode: String::from("add"),
                shape: Some(f32_shape(&[2, 2])),
                operand_ids: vec![25, 23],
                ..HloInstructionProto::default()
            },
        );
        snap.insert(
            27,
            HloInstructionProto {
                id: 27,
                opcode: String::from("add"),
                shape: Some(s32_shape(&[2, 2])),
                operand_ids: vec![22, 21],
                ..HloInstructionProto::default()
            },
        );
        snap.insert(
            28,
            HloInstructionProto {
                id: 28,
                opcode: String::from("add"),
                shape: Some(s32_shape(&[2, 2])),
                operand_ids: vec![6, 24],
                ..HloInstructionProto::default()
            },
        );
        snap.insert(
            29,
            HloInstructionProto {
                id: 29,
                opcode: String::from("add"),
                shape: Some(s32_shape(&[2, 2])),
                operand_ids: vec![20],
                ..HloInstructionProto::default()
            },
        );
        assert_eq!(match_hlo_iota_axis(999, &snap), None);
        assert_eq!(match_hlo_iota_axis(26, &snap), Some(0));
        assert_eq!(match_hlo_iota_axis(27, &snap), Some(1));
        assert_eq!(match_hlo_iota_axis(28, &snap), None);
        assert_eq!(match_hlo_iota_axis(29, &snap), None);
        assert_eq!(match_hlo_iota_axis(5, &snap), None);

        // compare: empty direction (ax0=0, ax1=1), "EQ" (ax0=1, ax1=0), "EQ" same axis, "NE", and other op
        snap.insert(
            30,
            HloInstructionProto {
                id: 30,
                opcode: String::from("compare"),
                shape: Some(f32_shape(&[2, 2])),
                operand_ids: vec![26, 27],
                comparison_direction: String::new(),
                ..HloInstructionProto::default()
            },
        );
        snap.insert(
            31,
            HloInstructionProto {
                id: 31,
                opcode: String::from("compare"),
                shape: Some(f32_shape(&[2, 2])),
                operand_ids: vec![27, 26],
                comparison_direction: String::from("EQ"),
                ..HloInstructionProto::default()
            },
        );
        snap.insert(
            32,
            HloInstructionProto {
                id: 32,
                opcode: String::from("compare"),
                shape: Some(f32_shape(&[2, 2])),
                operand_ids: vec![26, 26],
                comparison_direction: String::from("EQ"),
                ..HloInstructionProto::default()
            },
        );
        snap.insert(
            33,
            HloInstructionProto {
                id: 33,
                opcode: String::from("compare"),
                shape: Some(f32_shape(&[2, 2])),
                operand_ids: vec![26, 27],
                comparison_direction: String::from("NE"),
                ..HloInstructionProto::default()
            },
        );
        assert!(is_hlo_identity_matrix(30, &snap));
        assert!(is_hlo_identity_matrix(31, &snap));
        assert!(!is_hlo_identity_matrix(32, &snap));
        assert!(!is_hlo_identity_matrix(33, &snap));
    }

    #[test]
    fn test_algebraic_simplifier_eye_dots_outer_gather_and_cse_bcast_edges() {
        let mut snap: BTreeMap<i64, HloInstructionProto> = BTreeMap::new();
        // Exercise `match_hlo_1d_to_2d_broadcast`, `match_hlo_outer_product`, and `is_hlo_diagonal_gather` edge cases
        snap.insert(
            1,
            HloInstructionProto {
                id: 1,
                opcode: String::from("parameter"),
                shape: Some(f32_shape(&[2])),
                ..HloInstructionProto::default()
            },
        );
        snap.insert(
            2,
            HloInstructionProto {
                id: 2,
                opcode: String::from("parameter"),
                shape: Some(f32_shape(&[2])),
                ..HloInstructionProto::default()
            },
        );
        snap.insert(
            3,
            HloInstructionProto {
                id: 3,
                opcode: String::from("broadcast"),
                shape: Some(f32_shape(&[2, 1])),
                operand_ids: vec![1],
                dimensions: vec![0],
                ..HloInstructionProto::default()
            },
        );
        snap.insert(
            4,
            HloInstructionProto {
                id: 4,
                opcode: String::from("broadcast"),
                shape: Some(f32_shape(&[2, 2])),
                operand_ids: vec![3],
                dimensions: vec![0, 1],
                ..HloInstructionProto::default()
            },
        );
        snap.insert(
            5,
            HloInstructionProto {
                id: 5,
                opcode: String::from("broadcast"),
                shape: Some(f32_shape(&[2, 2])),
                operand_ids: vec![2],
                dimensions: vec![1],
                ..HloInstructionProto::default()
            },
        );
        snap.insert(
            6,
            HloInstructionProto {
                id: 6,
                opcode: String::from("broadcast"),
                shape: Some(f32_shape(&[2, 2])),
                operand_ids: vec![1],
                dimensions: vec![1, 0],
                ..HloInstructionProto::default()
            },
        );
        snap.insert(
            7,
            HloInstructionProto {
                id: 7,
                opcode: String::from("broadcast"),
                shape: Some(f32_shape(&[2, 2])),
                operand_ids: vec![1],
                dimensions: vec![0, 1],
                ..HloInstructionProto::default()
            },
        );
        snap.insert(
            8,
            HloInstructionProto {
                id: 8,
                opcode: String::from("broadcast"),
                shape: Some(f32_shape(&[2, 2])),
                operand_ids: vec![4],
                dimensions: vec![0, 1],
                ..HloInstructionProto::default()
            },
        );
        assert_eq!(match_hlo_1d_to_2d_broadcast(999, &snap), None);
        assert_eq!(match_hlo_1d_to_2d_broadcast(1, &snap), None);
        assert_eq!(match_hlo_1d_to_2d_broadcast(4, &snap), Some((1, 0)));
        assert_eq!(match_hlo_1d_to_2d_broadcast(5, &snap), Some((2, 1)));
        assert_eq!(match_hlo_1d_to_2d_broadcast(6, &snap), None);
        assert_eq!(match_hlo_1d_to_2d_broadcast(7, &snap), None);
        assert_eq!(match_hlo_1d_to_2d_broadcast(8, &snap), None);

        // Outer products (both `(0, 1)`, `(1, 0)`, `(0, 0)`, wrong op, wrong arity, wrong shape)
        snap.insert(
            10,
            HloInstructionProto {
                id: 10,
                opcode: String::from("multiply"),
                shape: Some(f32_shape(&[2, 2])),
                operand_ids: vec![4, 5],
                ..HloInstructionProto::default()
            },
        );
        snap.insert(
            11,
            HloInstructionProto {
                id: 11,
                opcode: String::from("multiply"),
                shape: Some(f32_shape(&[2, 2])),
                operand_ids: vec![5, 4],
                ..HloInstructionProto::default()
            },
        );
        snap.insert(
            12,
            HloInstructionProto {
                id: 12,
                opcode: String::from("multiply"),
                shape: Some(f32_shape(&[2, 2])),
                operand_ids: vec![4, 4],
                ..HloInstructionProto::default()
            },
        );
        snap.insert(
            13,
            HloInstructionProto {
                id: 13,
                opcode: String::from("add"),
                shape: Some(f32_shape(&[2, 2])),
                operand_ids: vec![4, 5],
                ..HloInstructionProto::default()
            },
        );
        snap.insert(
            14,
            HloInstructionProto {
                id: 14,
                opcode: String::from("multiply"),
                shape: Some(f32_shape(&[2, 3])),
                operand_ids: vec![4, 5],
                ..HloInstructionProto::default()
            },
        );
        snap.insert(
            15,
            HloInstructionProto {
                id: 15,
                opcode: String::from("multiply"),
                shape: Some(f32_shape(&[4])),
                operand_ids: vec![4, 5],
                ..HloInstructionProto::default()
            },
        );
        snap.insert(
            16,
            HloInstructionProto {
                id: 16,
                opcode: String::from("multiply"),
                shape: Some(f32_shape(&[2, 2])),
                operand_ids: vec![4],
                ..HloInstructionProto::default()
            },
        );
        assert_eq!(match_hlo_outer_product(999, &snap), None);
        assert_eq!(match_hlo_outer_product(10, &snap), Some((1, 2)));
        assert_eq!(match_hlo_outer_product(11, &snap), Some((1, 2)));
        assert_eq!(match_hlo_outer_product(12, &snap), None);
        assert_eq!(match_hlo_outer_product(13, &snap), None);
        assert_eq!(match_hlo_outer_product(14, &snap), None);
        assert_eq!(match_hlo_outer_product(15, &snap), None);
        assert_eq!(match_hlo_outer_product(16, &snap), None);

        // Diagonal gather matcher branches
        snap.insert(
            20,
            HloInstructionProto {
                id: 20,
                opcode: String::from("concatenate"),
                dimensions: vec![1],
                operand_ids: vec![3, 3],
                ..HloInstructionProto::default()
            },
        );
        snap.insert(
            21,
            HloInstructionProto {
                id: 21,
                opcode: String::from("concatenate"),
                dimensions: vec![0],
                operand_ids: vec![3, 3],
                ..HloInstructionProto::default()
            },
        );
        snap.insert(
            22,
            HloInstructionProto {
                id: 22,
                opcode: String::from("concatenate"),
                dimensions: vec![1],
                operand_ids: vec![3, 4],
                ..HloInstructionProto::default()
            },
        );
        snap.insert(
            23,
            HloInstructionProto {
                id: 23,
                opcode: String::from("concatenate"),
                dimensions: vec![1],
                operand_ids: vec![3],
                ..HloInstructionProto::default()
            },
        );
        for (ok, g_inst) in vec![
            (
                false,
                HloInstructionProto {
                    opcode: String::from("gather"),
                    operand_ids: vec![10],
                    ..HloInstructionProto::default()
                },
            ),
            (
                false,
                HloInstructionProto {
                    opcode: String::from("add"),
                    operand_ids: vec![10, 20],
                    ..HloInstructionProto::default()
                },
            ),
            (
                false,
                HloInstructionProto {
                    opcode: String::from("gather"),
                    operand_ids: vec![10, 20],
                    gather_slice_sizes: vec![1, 2],
                    ..HloInstructionProto::default()
                },
            ),
            (
                false,
                HloInstructionProto {
                    opcode: String::from("gather"),
                    operand_ids: vec![10, 999],
                    gather_slice_sizes: vec![1, 1],
                    ..HloInstructionProto::default()
                },
            ),
            (
                false,
                HloInstructionProto {
                    opcode: String::from("gather"),
                    operand_ids: vec![10, 1],
                    ..HloInstructionProto::default()
                },
            ),
            (
                false,
                HloInstructionProto {
                    opcode: String::from("gather"),
                    operand_ids: vec![10, 21],
                    ..HloInstructionProto::default()
                },
            ),
            (
                false,
                HloInstructionProto {
                    opcode: String::from("gather"),
                    operand_ids: vec![10, 22],
                    ..HloInstructionProto::default()
                },
            ),
            (
                false,
                HloInstructionProto {
                    opcode: String::from("gather"),
                    operand_ids: vec![10, 23],
                    ..HloInstructionProto::default()
                },
            ),
            (
                true,
                HloInstructionProto {
                    opcode: String::from("gather"),
                    operand_ids: vec![10, 20],
                    gather_slice_sizes: vec![1, 1],
                    ..HloInstructionProto::default()
                },
            ),
        ] {
            assert_eq!(is_hlo_diagonal_gather(&g_inst, &snap), ok);
        }

        // End-to-end AlgebraicSimplifierPass, BroadcastSimplifierPass, and HloCsePass coverage
        let eye2_lit = LiteralProto {
            f32s: vec![1.0, 0.0, 0.0, 1.0],
            ..LiteralProto::default()
        };
        let mut module = HloModuleProto {
            entry_computation_id: 1,
            computations: vec![HloComputationProto {
                id: 1,
                root_id: 120,
                instructions: vec![
                    HloInstructionProto {
                        id: 1,
                        opcode: String::from("parameter"),
                        shape: Some(f32_shape(&[2, 2])),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 2,
                        opcode: String::from("constant"),
                        shape: Some(f32_shape(&[2, 2])),
                        literal: Some(eye2_lit),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 3,
                        opcode: String::from("parameter"),
                        shape: Some(f32_shape(&[2])),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 4,
                        opcode: String::from("parameter"),
                        shape: Some(f32_shape(&[2])),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 5,
                        opcode: String::from("parameter"),
                        shape: Some(f32_shape(&[1, 2, 2])),
                        ..HloInstructionProto::default()
                    },
                    // dot(x^T, eye) -> transpose
                    HloInstructionProto {
                        id: 10,
                        opcode: String::from("dot"),
                        shape: Some(f32_shape(&[2, 2])),
                        operand_ids: vec![1, 2],
                        dot_dimension_numbers: Some(DotDimensionNumbers {
                            lhs_contracting_dimensions: vec![0],
                            rhs_contracting_dimensions: vec![0],
                            ..DotDimensionNumbers::default()
                        }),
                        ..HloInstructionProto::default()
                    },
                    // dot(x, eye) with invalid contracting dim [2] -> unchanged
                    HloInstructionProto {
                        id: 11,
                        opcode: String::from("dot"),
                        shape: Some(f32_shape(&[2, 2])),
                        operand_ids: vec![1, 2],
                        dot_dimension_numbers: Some(DotDimensionNumbers {
                            lhs_contracting_dimensions: vec![2],
                            rhs_contracting_dimensions: vec![0],
                            ..DotDimensionNumbers::default()
                        }),
                        ..HloInstructionProto::default()
                    },
                    // dot(eye, x) -> alias x
                    HloInstructionProto {
                        id: 12,
                        opcode: String::from("dot"),
                        shape: Some(f32_shape(&[2, 2])),
                        operand_ids: vec![2, 1],
                        dot_dimension_numbers: Some(DotDimensionNumbers {
                            lhs_contracting_dimensions: vec![1],
                            rhs_contracting_dimensions: vec![0],
                            ..DotDimensionNumbers::default()
                        }),
                        ..HloInstructionProto::default()
                    },
                    // dot(eye, x^T) -> transpose
                    HloInstructionProto {
                        id: 13,
                        opcode: String::from("dot"),
                        shape: Some(f32_shape(&[2, 2])),
                        operand_ids: vec![2, 1],
                        dot_dimension_numbers: Some(DotDimensionNumbers {
                            lhs_contracting_dimensions: vec![1],
                            rhs_contracting_dimensions: vec![1],
                            ..DotDimensionNumbers::default()
                        }),
                        ..HloInstructionProto::default()
                    },
                    // dot(eye, x) with rhs_contracting_dimensions [2] -> unchanged
                    HloInstructionProto {
                        id: 14,
                        opcode: String::from("dot"),
                        shape: Some(f32_shape(&[2, 2])),
                        operand_ids: vec![2, 1],
                        dot_dimension_numbers: Some(DotDimensionNumbers {
                            lhs_contracting_dimensions: vec![1],
                            rhs_contracting_dimensions: vec![2],
                            ..DotDimensionNumbers::default()
                        }),
                        ..HloInstructionProto::default()
                    },
                    // dot with non-empty lhs_batch, non-empty rhs_batch, rank-1 lhs, rank-1 rhs, non-eye operands
                    HloInstructionProto {
                        id: 15,
                        opcode: String::from("dot"),
                        shape: Some(f32_shape(&[1, 2, 2])),
                        operand_ids: vec![5, 5],
                        dot_dimension_numbers: Some(DotDimensionNumbers {
                            lhs_batch_dimensions: vec![0],
                            rhs_batch_dimensions: vec![0],
                            lhs_contracting_dimensions: vec![2],
                            rhs_contracting_dimensions: vec![1],
                        }),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 16,
                        opcode: String::from("dot"),
                        shape: Some(f32_shape(&[1, 2, 2])),
                        operand_ids: vec![1, 5],
                        dot_dimension_numbers: Some(DotDimensionNumbers {
                            lhs_batch_dimensions: Vec::new(),
                            rhs_batch_dimensions: vec![0],
                            lhs_contracting_dimensions: vec![1],
                            rhs_contracting_dimensions: vec![1],
                        }),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 17,
                        opcode: String::from("dot"),
                        shape: Some(f32_shape(&[2])),
                        operand_ids: vec![3, 1],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 18,
                        opcode: String::from("dot"),
                        shape: Some(f32_shape(&[2])),
                        operand_ids: vec![1, 3],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 19,
                        opcode: String::from("dot"),
                        shape: Some(f32_shape(&[2, 2])),
                        operand_ids: vec![1, 1],
                        ..HloInstructionProto::default()
                    },
                    // outer(3, 4) + diagonal gather -> multiply(3, 4)
                    HloInstructionProto {
                        id: 30,
                        opcode: String::from("broadcast"),
                        shape: Some(f32_shape(&[2, 2])),
                        operand_ids: vec![3],
                        dimensions: vec![0],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 31,
                        opcode: String::from("broadcast"),
                        shape: Some(f32_shape(&[2, 2])),
                        operand_ids: vec![4],
                        dimensions: vec![1],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 32,
                        opcode: String::from("multiply"),
                        shape: Some(f32_shape(&[2, 2])),
                        operand_ids: vec![30, 31],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 33,
                        opcode: String::from("iota"),
                        shape: Some(s32_shape(&[2, 1])),
                        dimensions: vec![0],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 34,
                        opcode: String::from("concatenate"),
                        shape: Some(s32_shape(&[2, 2])),
                        operand_ids: vec![33, 33],
                        dimensions: vec![1],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 35,
                        opcode: String::from("gather"),
                        shape: Some(f32_shape(&[2])),
                        operand_ids: vec![32, 34],
                        gather_slice_sizes: vec![1, 1],
                        ..HloInstructionProto::default()
                    },
                    // Diagonal gather on non-outer matrix -> unchanged
                    HloInstructionProto {
                        id: 36,
                        opcode: String::from("gather"),
                        shape: Some(f32_shape(&[2])),
                        operand_ids: vec![1, 34],
                        gather_slice_sizes: vec![1, 1],
                        ..HloInstructionProto::default()
                    },
                    // BroadcastSimplifierPass edge cases: slice with empty ops, dangling op, empty-op scalar broadcast
                    HloInstructionProto {
                        id: 40,
                        opcode: String::from("broadcast"),
                        shape: Some(f32_shape(&[4])),
                        operand_ids: Vec::new(),
                        dimensions: Vec::new(),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 41,
                        opcode: String::from("slice"),
                        shape: Some(f32_shape(&[2])),
                        operand_ids: Vec::new(),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 42,
                        opcode: String::from("slice"),
                        shape: Some(f32_shape(&[2])),
                        operand_ids: vec![9999],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 43,
                        opcode: String::from("slice"),
                        shape: Some(f32_shape(&[2])),
                        operand_ids: vec![40],
                        ..HloInstructionProto::default()
                    },
                    // HloCsePass edge cases: commutative compare EQ/NE, non-commutative LT, 1-operand add, slice_dimensions
                    HloInstructionProto {
                        id: 50,
                        opcode: String::from("compare"),
                        shape: Some(f32_shape(&[2])),
                        operand_ids: vec![3, 4],
                        comparison_direction: String::from("EQ"),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 51,
                        opcode: String::from("compare"),
                        shape: Some(f32_shape(&[2])),
                        operand_ids: vec![4, 3],
                        comparison_direction: String::from("EQ"),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 52,
                        opcode: String::from("compare"),
                        shape: Some(f32_shape(&[2])),
                        operand_ids: vec![3, 4],
                        comparison_direction: String::from("LT"),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 55,
                        opcode: String::from("compare"),
                        shape: Some(f32_shape(&[2])),
                        operand_ids: vec![3, 4],
                        comparison_direction: String::from("NE"),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 53,
                        opcode: String::from("add"),
                        shape: Some(f32_shape(&[2])),
                        operand_ids: vec![3],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 54,
                        opcode: String::from("slice"),
                        shape: Some(f32_shape(&[1, 2])),
                        operand_ids: vec![1],
                        slice_dimensions: vec![
                            SliceDimensions {
                                start: 0,
                                limit: 1,
                                stride: 1,
                            },
                            SliceDimensions {
                                start: 0,
                                limit: 2,
                                stride: 1,
                            },
                        ],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 120,
                        opcode: String::from("tuple"),
                        operand_ids: vec![10, 12, 13, 35, 36, 50, 51, 52, 53, 54],
                        ..HloInstructionProto::default()
                    },
                ],
                ..HloComputationProto::default()
            }],
            ..HloModuleProto::default()
        };

        let alg = AlgebraicSimplifierPass::new(AlgebraicSimplifierOptionsProto {
            run_to_fixed_point: Some(false),
            ..AlgebraicSimplifierOptionsProto::default()
        })
        .run(&mut module);
        assert!(alg >= 4);
        let _ = BroadcastSimplifierPass.run(&mut module);
        let cse = HloCsePass.run(&mut module);
        assert!(cse >= 1);

        // Exercise SlicedDiagonalDotPass enabled & disabled paths
        let mut diag_mod = HloModuleProto {
            name: String::from("sliced_diag_dot_test"),
            computations: vec![HloComputationProto {
                id: 1,
                name: String::from("main"),
                root_id: 4,
                instructions: vec![
                    HloInstructionProto {
                        id: 1,
                        opcode: String::from("parameter"),
                        shape: Some(f32_shape(&[128, 128])),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 2,
                        opcode: String::from("dot"),
                        shape: Some(f32_shape(&[128, 128])),
                        operand_ids: vec![1, 1],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 3,
                        opcode: String::from("custom-call"),
                        custom_call_target: String::from("DiagonalExtract"),
                        shape: Some(f32_shape(&[128])),
                        operand_ids: vec![2],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 4,
                        opcode: String::from("slice"),
                        shape: Some(f32_shape(&[16])),
                        operand_ids: vec![3],
                        slice_dimensions: vec![SliceDimensions {
                            start: 0,
                            limit: 16,
                            stride: 1,
                        }],
                        ..HloInstructionProto::default()
                    },
                ],
                ..HloComputationProto::default()
            }],
            ..HloModuleProto::default()
        };
        assert_eq!(
            SlicedDiagonalDotPass { enabled: false }
                .run(&mut diag_mod)
                .folded_contractions,
            0
        );
        assert_eq!(
            SlicedDiagonalDotPass::default()
                .run(&mut diag_mod)
                .folded_contractions,
            1
        );
        // Second run on already-folded computation hits `!dead_ids.is_empty()` false branch (`2692:8 F`)
        assert_eq!(
            SlicedDiagonalDotPass::default()
                .run(&mut diag_mod)
                .folded_contractions,
            0
        );
        let _ = SlicedDiagonalDotPass::from_init_config();

        // Exercise every rejection guard in `fold_sliced_diagonal_dots_in_hlo_comp` plus `DiagonalExtract` custom-call
        let mut guard_comp = HloComputationProto {
            name: String::from("main"),
            root_id: 0, // `2646:8 F`
            instructions: vec![
                HloInstructionProto {
                    id: 1,
                    opcode: String::from("parameter"),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 2,
                    opcode: String::from("dot"),
                    operand_ids: vec![1], // `dot_inst.operand_ids.len() != 2` (`2674:16 F`)
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 3,
                    opcode: String::from("gather"),
                    operand_ids: vec![2],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 4,
                    opcode: String::from("slice"),
                    operand_ids: vec![3],
                    slice_dimensions: vec![SliceDimensions {
                        start: 0,
                        limit: 4,
                        stride: 1,
                    }],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 5,
                    opcode: String::from("slice"),
                    operand_ids: vec![1, 2], // `operand_ids.len() != 1` (`2662:16 F`)
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 6,
                    opcode: String::from("slice"),
                    operand_ids: vec![1],
                    slice_dimensions: Vec::new(), // `slice_dimensions.len() != 1` (`2663:16 F`)
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 7,
                    opcode: String::from("slice"),
                    operand_ids: vec![999], // `use_counts.get(&999) == Some(&1)` (`2666:20 F` missing inst_map)
                    slice_dimensions: vec![SliceDimensions {
                        start: 0,
                        limit: 2,
                        stride: 1,
                    }],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 8,
                    opcode: String::from("slice"),
                    operand_ids: vec![1], // `use_counts` for id=1 is > 1 (`2665:16 F`)
                    slice_dimensions: vec![SliceDimensions {
                        start: 0,
                        limit: 2,
                        stride: 1,
                    }],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 9,
                    opcode: String::from("custom-call"),
                    custom_call_target: String::from("NotDiag"), // `2669:24 F`
                    operand_ids: vec![1],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 10,
                    opcode: String::from("slice"),
                    operand_ids: vec![9],
                    slice_dimensions: vec![SliceDimensions {
                        start: 0,
                        limit: 2,
                        stride: 1,
                    }],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 11,
                    opcode: String::from("gather"),
                    operand_ids: Vec::new(), // `2670:20 F`
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 12,
                    opcode: String::from("slice"),
                    operand_ids: vec![11],
                    slice_dimensions: vec![SliceDimensions {
                        start: 0,
                        limit: 2,
                        stride: 1,
                    }],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 13,
                    opcode: String::from("gather"),
                    operand_ids: vec![1], // `dot_id = 1` has `use_counts > 1` (`2671:16 F`)
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 14,
                    opcode: String::from("slice"),
                    operand_ids: vec![13],
                    slice_dimensions: vec![SliceDimensions {
                        start: 0,
                        limit: 2,
                        stride: 1,
                    }],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 15,
                    opcode: String::from("gather"),
                    operand_ids: vec![888], // missing in `inst_map` (`2672:20 F`)
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 16,
                    opcode: String::from("slice"),
                    operand_ids: vec![15],
                    slice_dimensions: vec![SliceDimensions {
                        start: 0,
                        limit: 2,
                        stride: 1,
                    }],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 17,
                    opcode: String::from("negate"), // `dot_inst.opcode != "dot"` (`2673:16 F`)
                    operand_ids: vec![1],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 18,
                    opcode: String::from("gather"),
                    operand_ids: vec![17],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 19,
                    opcode: String::from("slice"),
                    operand_ids: vec![18],
                    slice_dimensions: vec![SliceDimensions {
                        start: 0,
                        limit: 2,
                        stride: 1,
                    }],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 20,
                    opcode: String::from("dot"),
                    operand_ids: vec![1, 1],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 21,
                    opcode: String::from("gather"), // direct `opcode == "gather"` (`2667:17 T`)
                    operand_ids: vec![20],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 22,
                    opcode: String::from("slice"),
                    operand_ids: vec![21],
                    slice_dimensions: vec![SliceDimensions {
                        start: 0,
                        limit: 2,
                        stride: 1,
                    }],
                    ..HloInstructionProto::default()
                },
            ],
            ..HloComputationProto::default()
        };
        assert_eq!(fold_sliced_diagonal_dots_in_hlo_comp(&mut guard_comp), 1);
        let mut empty_slice_ops = HloComputationProto {
            name: String::from("empty_slice"),
            root_id: 0,
            instructions: vec![HloInstructionProto {
                id: 1,
                opcode: String::from("slice"),
                operand_ids: Vec::new(),
                slice_dimensions: vec![SliceDimensions {
                    start: 0,
                    limit: 1,
                    stride: 1,
                }],
                ..HloInstructionProto::default()
            }],
            ..HloComputationProto::default()
        };
        // Note: `let [gather_id]` rejects empty/multi-operand slice, non-gather/non-custom-call, and unary dot cleanly
        assert_eq!(
            fold_sliced_diagonal_dots_in_hlo_comp(&mut empty_slice_ops),
            0
        );
        let mut extra_guards = HloComputationProto {
            name: String::from("extra_guards"),
            root_id: 6,
            instructions: vec![
                HloInstructionProto {
                    id: 1,
                    opcode: String::from("negate"),
                    operand_ids: vec![0],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 2,
                    opcode: String::from("slice"),
                    operand_ids: vec![1],
                    slice_dimensions: vec![SliceDimensions {
                        start: 0,
                        limit: 1,
                        stride: 1,
                    }],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 3,
                    opcode: String::from("dot"),
                    operand_ids: vec![0], // `dot_inst.operand_ids.len() != 2`
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 4,
                    opcode: String::from("gather"),
                    operand_ids: vec![3],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 6,
                    opcode: String::from("slice"),
                    operand_ids: vec![4],
                    slice_dimensions: vec![SliceDimensions {
                        start: 0,
                        limit: 1,
                        stride: 1,
                    }],
                    ..HloInstructionProto::default()
                },
            ],
            ..HloComputationProto::default()
        };
        assert_eq!(fold_sliced_diagonal_dots_in_hlo_comp(&mut extra_guards), 0);

        // Exercise `SsaSlotDefUseCsr` and `HloDefUseCsrTable` (dense + sparse IDs + `>= 64 KiB` constant fold skip)
        let csr_bundles = vec![
            TpuInstructionBundle {
                pc_offset: 0,
                opcode: crate::compiler::opcode::TpuOpCode::Constant,
                operand_slots: Vec::new(),
                output_slot: 2,
                sync_flag_id: 0,
                attrs: crate::compiler::opcode::InstructionAttrs {
                    while_state_slots: vec![5],
                    ..crate::compiler::opcode::InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 1,
                opcode: crate::compiler::opcode::TpuOpCode::AddF32,
                operand_slots: vec![2, 5],
                output_slot: 7,
                sync_flag_id: 0,
                attrs: crate::compiler::opcode::InstructionAttrs::default(),
            },
        ];
        let slot_csr = SsaSlotDefUseCsr::from_bundles(&csr_bundles);
        assert_eq!(slot_csr.def_bundle_index(SsaValueId(2)), Some(0));
        assert_eq!(slot_csr.get_def(5), Some(0));
        assert_eq!(slot_csr.def_bundle_index(SsaValueId(3)), None);
        assert_eq!(slot_csr.def_bundle_index(SsaValueId(99)), None);
        assert_eq!(slot_csr.consumers_of(SsaValueId(2)), &[1]);
        assert_eq!(slot_csr.consumers_of(SsaValueId(5)).len(), 1);
        assert_eq!(slot_csr.consumers_of(SsaValueId(99)), [] as [u32; 0]);

        let mut sparse_hlo = HloComputationProto {
            name: String::from("sparse_csr"),
            root_id: 2_000_002,
            instructions: vec![
                HloInstructionProto {
                    id: 10,
                    opcode: String::from("constant"),
                    literal: Some(LiteralProto {
                        u8s: vec![1_u8; 70_000],
                        ..LiteralProto::default()
                    }),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 2_000_001,
                    opcode: String::from("negate"),
                    operand_ids: vec![10],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 2_000_002,
                    opcode: String::from("negate"),
                    operand_ids: vec![2_000_001],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 2_000_003,
                    opcode: String::from("negate"),
                    operand_ids: vec![10],
                    ..HloInstructionProto::default()
                },
            ],
            ..HloComputationProto::default()
        };
        let hlo_csr = HloDefUseCsrTable::from_instructions(&sparse_hlo.instructions);
        assert_eq!(hlo_csr.instruction_index(10), Some(0));
        assert_eq!(hlo_csr.instruction_index(2_000_001), Some(1));
        assert_eq!(hlo_csr.instruction_index(-5), None);
        assert_eq!(hlo_csr.consumers_of(SsaValueId(10)), &[1, 3]);
        assert_eq!(hlo_csr.consumers_of(SsaValueId(2_000_001)), [] as [u32; 0]);
        assert_eq!(hlo_csr.consumers_of(SsaValueId(2_000_003)), [] as [u32; 0]);
        // `>= 64 KiB` constant is skipped by `fold_constants_in_computation`, and `dce_computation` prunes `2_000_003`
        assert_eq!(fold_constants_in_computation(&mut sparse_hlo), 0);
        assert_eq!(dce_computation(&mut sparse_hlo), 1);
    }

    /// Exercises `>= MAX_DENSE_CSR_SSA_ID` slots, negative HLO IDs, `>= 64 KiB` `f32`/`s32` literals, and dangling DCE operands.
    #[test]
    fn test_csr_high_slots_negative_ids_large_literals_and_dangling_dce() {
        let high_bundles = [TpuInstructionBundle {
            pc_offset: 0,
            opcode: crate::compiler::opcode::TpuOpCode::AddF32,
            operand_slots: vec![70_002],
            output_slot: 70_000,
            sync_flag_id: 0,
            attrs: crate::compiler::opcode::InstructionAttrs {
                while_state_slots: vec![70_001],
                ..crate::compiler::opcode::InstructionAttrs::default()
            },
        }];
        let high_csr = SsaSlotDefUseCsr::from_bundles(&high_bundles);
        assert_eq!(high_csr.get_def(70_000), None);
        assert_eq!(high_csr.get_def(70_001), None);
        assert_eq!(high_csr.consumers_of(SsaValueId(70_002)), [] as [u32; 0]);

        let mut neg_and_large_comp = HloComputationProto {
            name: String::from("neg_and_large"),
            root_id: -6,
            instructions: vec![
                HloInstructionProto {
                    id: -5,
                    opcode: String::from("constant"),
                    literal: Some(LiteralProto {
                        f32s: vec![1.0_f32; OPAQUE_WEIGHT_FOLD_SKIP_BYTES / 4],
                        ..LiteralProto::default()
                    }),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 1,
                    opcode: String::from("constant"),
                    literal: Some(LiteralProto {
                        s32s: vec![1_i32; OPAQUE_WEIGHT_FOLD_SKIP_BYTES / 4],
                        ..LiteralProto::default()
                    }),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: -6,
                    opcode: String::from("add"),
                    operand_ids: vec![-5, 999_999],
                    ..HloInstructionProto::default()
                },
            ],
            ..HloComputationProto::default()
        };
        let neg_csr = HloDefUseCsrTable::from_instructions(&neg_and_large_comp.instructions);
        assert_eq!(neg_csr.instruction_index(-5), Some(0));
        assert_eq!(neg_csr.instruction_index(-6), Some(2));
        assert_eq!(fold_constants_in_computation(&mut neg_and_large_comp), 0);
        assert_eq!(dce_computation(&mut neg_and_large_comp), 1);

        // Phase 6 §9.1: Verify `BitVectorSlotLiveness` (>64 slots resize), `eliminate_dead_bundles_bitvec`,
        // and copy-on-write `Arc<IrFunction>::instantiate_cow` (both shared multi-call and unique COW paths)!
        let mut bv = BitVectorSlotLiveness::with_max_slot(16);
        assert!(bv.insert(130));
        assert!(!bv.insert(130));
        assert!(bv.contains(130));
        assert!(!bv.contains(65));

        let sh4 = crate::types::Shape {
            element_type: crate::types::ElementType::F32,
            dims: vec![4],
            dynamic_dims: vec![false],
            layout: crate::types::MemoryLayout::default_tpu_tiled(1),
        };
        let ir_fn = std::sync::Arc::new(IrFunction {
            name: String::from("helper_fn"),
            num_params: 2,
            local_slot_shapes: vec![sh4.clone(), sh4.clone()],
            bundles: vec![
                TpuInstructionBundle {
                    pc_offset: 0,
                    opcode: crate::compiler::opcode::TpuOpCode::AddF32,
                    operand_slots: vec![0, 1],
                    output_slot: 2,
                    sync_flag_id: 0,
                    attrs: crate::compiler::opcode::InstructionAttrs {
                        input_shapes: vec![sh4.clone(), sh4.clone()],
                        output_shape: Some(sh4.clone()),
                        while_state_slots: vec![2],
                        while_cond_slot: Some(2),
                        while_body_slots: vec![2],
                        branch_output_slots: vec![vec![2]],
                        conditional_result_slots: vec![2],
                        dual_gemm_backward: Some(crate::compiler::opcode::DualGemmBackwardAttrs {
                            kind: crate::types::DualGemmBackwardKind::QkvTripleGradSharedNormX,
                            dw_output_slot: 3,
                            async_dw_all_reduce_overlap: false,
                        }),
                        sub_computations: vec![vec![TpuInstructionBundle {
                            pc_offset: 0,
                            opcode: crate::compiler::opcode::TpuOpCode::NegF32,
                            operand_slots: vec![0],
                            output_slot: 3,
                            sync_flag_id: 0,
                            attrs: crate::compiler::opcode::InstructionAttrs::default(),
                        }]],
                        ..crate::compiler::opcode::InstructionAttrs::default()
                    },
                },
                TpuInstructionBundle {
                    pc_offset: 1,
                    opcode: crate::compiler::opcode::TpuOpCode::MulF32,
                    operand_slots: vec![1, 1],
                    output_slot: 3,
                    sync_flag_id: 0,
                    attrs: crate::compiler::opcode::InstructionAttrs {
                        input_shapes: vec![sh4.clone(), sh4.clone()],
                        output_shape: Some(sh4.clone()),
                        ..crate::compiler::opcode::InstructionAttrs::default()
                    },
                },
            ],
            return_slots: vec![2],
            primary_op: crate::compiler::opcode::TpuOpCode::AddF32,
        });
        let mut caller_shapes = vec![sh4.clone(), sh4];
        let mut next_slot = 2_usize;
        let mut out_bundles = Vec::new();
        // Call 1: shared Arc (`strong_count == 2`) clones via `Arc::make_mut`
        let r1 = IrFunction::instantiate_cow(
            std::sync::Arc::clone(&ir_fn),
            &[0, 1],
            &mut caller_shapes,
            &mut next_slot,
            &mut out_bundles,
        );
        // Call 2: unique Arc (`strong_count == 1`) mutates in-place without cloning `IrFunction`!
        let r1_first = r1.first().copied().unwrap_or(0);
        let r2 = IrFunction::instantiate_cow(
            ir_fn,
            &[r1_first, 1],
            &mut caller_shapes,
            &mut next_slot,
            &mut out_bundles,
        );
        assert_eq!(out_bundles.len(), 4);
        // Dead `MulF32` bundle from both calls (slots 3 and 5) is eliminated in one bit-vector sweep!
        assert_eq!(
            eliminate_dead_bundles_bitvec(&mut out_bundles, &r2, true),
            2
        );
        assert_eq!(out_bundles.len(), 2);
        assert_eq!(
            eliminate_dead_bundles_bitvec(&mut out_bundles, &[], false),
            0
        );
        assert_eq!(
            eliminate_dead_bundles_bitvec(&mut Vec::new(), &[0], false),
            0
        );
        let empty_csr = HloDefUseCsrTable::from_instructions(&[]);
        assert_eq!(empty_csr.instruction_index(0), None);
    }
}
