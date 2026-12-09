//! `SparseCore` large-table (`rows >= 4,096`) embedding scatter-update + probed-gather fusion pass.
//!
//! Matches `SparseCore` embedding optimizer scatter-update subgraphs (`gather(table, ids)` /
//! `gather(accum, ids)` -> optimizer step [`SGD`, `Adagrad`, `Adam`, `AdamW`, `Lion`, `FTRL`, etc.]
//! -> `scatter_add`/`scatter_set(table, ids, step)` -> optional `gather(table_next, probe_ids)` and
//! column `slice`), collapsing the scatter-update chain into [`TpuOpCode::SparseCoreEmbeddingUpdateFused`].
//!
//! When `table_next` is consumed solely by a downstream `gather` (+ optional column `slice`, as in
//! `#106` `llm_sparsecore_1m_embedding_adagrad`), elides the `64 MiB` full-table clone by computing
//! deduplicated L2-resident scatter deltas only over the active `ids` / `probe_ids`.

use std::collections::BTreeMap;

use super::flash_attention_fusion::prune_dead_pure_bundles;
use crate::compiler::opcode::{SparseCoreEmbeddingUpdateAttr, TpuInstructionBundle, TpuOpCode};

/// Minimum vocabulary row count (`4,096`) qualifying an embedding table for `SparseCore` fusion.
pub const MIN_SPARSECORE_FUSION_TABLE_ROWS: usize = 4_096;

/// Pass report emitted by [`SparseCoreEmbeddingUpdateFusionPass`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SparseCoreFusionReport {
    /// Total embedding scatter-update subgraphs collapsed into [`TpuOpCode::SparseCoreEmbeddingUpdateFused`].
    pub fused_updates: usize,
    /// Subset of `fused_updates` where `table_next` full-table cloning was elided via probed-row fusion.
    pub probed_table_clones_elided: usize,
}

/// Compiler pass fusing large-table (`rows >= 4,096`) embedding scatter-update and probed-gather chains.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SparseCoreEmbeddingUpdateFusionPass;

impl SparseCoreEmbeddingUpdateFusionPass {
    /// Scans `bundles` for large 2D embedding `Scatter` updates (`rows >= 4,096`) and fuses them
    /// (along with any single-consumer downstream `Gather` + column `Slice` when `table_next` is not
    /// live-out) into [`TpuOpCode::SparseCoreEmbeddingUpdateFused`].
    ///
    /// # Arguments
    ///
    /// * `bundles` - Mutable instruction bundle sequence of a [`crate::compiler::CompiledProgram`].
    /// * `program_output_slots` - Live-out register slots of the program.
    pub fn fuse_instruction_bundles(
        self,
        bundles: &mut Vec<TpuInstructionBundle>,
        program_output_slots: &[usize],
    ) -> SparseCoreFusionReport {
        if bundles.is_empty() {
            return SparseCoreFusionReport::default();
        }
        let mut consumer_map: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (idx, b) in bundles.iter().enumerate() {
            for &op_slot in &b.operand_slots {
                consumer_map.entry(op_slot).or_default().push(idx);
            }
        }

        let mut report = SparseCoreFusionReport::default();
        let bundle_len = bundles.len();
        let mut skip_indices = vec![false; bundle_len];

        for sc_idx in 0..bundle_len {
            if skip_indices.get(sc_idx).copied().unwrap_or(false) {
                continue;
            }
            let Some(cand) =
                Self::match_scatter_candidate(bundles, sc_idx, program_output_slots, &consumer_map)
            else {
                continue;
            };
            if let Some(target_bundle) = bundles.get_mut(cand.target_bundle_idx) {
                target_bundle.opcode = TpuOpCode::SparseCoreEmbeddingUpdateFused;
                target_bundle.operand_slots = cand.new_operands;
                target_bundle.attrs.input_shapes = cand.new_input_shapes;
                target_bundle.attrs.reduce_op_kind = cand.reduce_op_kind;
                target_bundle.attrs.scatter_overwrite = cand.attr.scatter_overwrite;
                target_bundle.attrs.sparsecore_embedding_update = Some(Box::new(cand.attr));
                report.fused_updates += 1;
                if cand.elided_clone {
                    report.probed_table_clones_elided += 1;
                }
                for dead_idx in cand.subsumed_indices {
                    if let Some(flag) = skip_indices.get_mut(dead_idx) {
                        *flag = true;
                    }
                }
            }
        }

        if report.fused_updates > 0 {
            prune_dead_pure_bundles(bundles, program_output_slots);
        }
        report
    }

    /// Attempts to match a `Scatter` bundle at `sc_idx` (and optional single-consumer `Gather` +
    /// column `Slice`) as a [`MatchedSparseCoreUpdate`].
    ///
    /// # Arguments
    ///
    /// * `bundles` - Instruction bundle slice.
    /// * `sc_idx` - Candidate `Scatter` bundle index.
    /// * `program_output_slots` - Program live-out register slots.
    /// * `consumer_map` - Map from register slot to consuming bundle indices.
    fn match_scatter_candidate(
        bundles: &[TpuInstructionBundle],
        sc_idx: usize,
        program_output_slots: &[usize],
        consumer_map: &BTreeMap<usize, Vec<usize>>,
    ) -> Option<MatchedSparseCoreUpdate> {
        let sc = bundles.get(sc_idx)?;
        if sc.opcode != TpuOpCode::Scatter || sc.operand_slots.len() < 3 {
            return None;
        }
        let d_map = &sc.attrs.scatter_dims_to_operand_dims;
        let ins_dims = &sc.attrs.scatter_inserted_window_dims;
        if (!d_map.is_empty() && d_map.as_slice() != [0])
            || (!ins_dims.is_empty() && ins_dims.as_slice() != [0])
            || !sc.attrs.scatter_input_batching_dims.is_empty()
        {
            return None;
        }
        let tbl_sh = sc
            .attrs
            .input_shapes
            .first()
            .or(sc.attrs.output_shape.as_ref())?;
        if tbl_sh.rank() != 2 {
            return None;
        }
        let table_rows = usize::try_from(*tbl_sh.dims.first()?).ok()?;
        let feature_width = usize::try_from(*tbl_sh.dims.get(1)?).ok()?;
        if table_rows < MIN_SPARSECORE_FUSION_TABLE_ROWS || feature_width == 0 {
            return None;
        }

        let table_slot = *sc.operand_slots.first()?;
        let ids_slot = *sc.operand_slots.get(1)?;
        let step_slot = *sc.operand_slots.get(2)?;
        let ids_sh = sc
            .attrs
            .input_shapes
            .get(1)
            .cloned()
            .unwrap_or_else(|| tbl_sh.clone());
        let step_sh = sc
            .attrs
            .input_shapes
            .get(2)
            .cloned()
            .unwrap_or_else(|| tbl_sh.clone());
        let ctx = ScatterBaseContext {
            sc_idx,
            table_rows,
            feature_width,
            table_slot,
            ids_slot,
            step_slot,
            table_next_slot: sc.output_slot,
            scatter_overwrite: sc.attrs.scatter_overwrite,
            reduce_op_kind: sc.attrs.reduce_op_kind,
            tbl_sh: tbl_sh.clone(),
            ids_sh,
            step_sh,
        };
        if let Some(probed) = Self::try_match_probed_gather_epilogue(
            bundles,
            program_output_slots,
            consumer_map,
            &ctx,
        ) {
            return Some(probed);
        }

        Some(MatchedSparseCoreUpdate {
            target_bundle_idx: ctx.sc_idx,
            subsumed_indices: Vec::new(),
            new_operands: vec![ctx.table_slot, ctx.ids_slot, ctx.step_slot],
            new_input_shapes: vec![ctx.tbl_sh, ctx.ids_sh, ctx.step_sh],
            reduce_op_kind: ctx.reduce_op_kind,
            elided_clone: false,
            attr: SparseCoreEmbeddingUpdateAttr {
                table_rows: ctx.table_rows,
                feature_width: ctx.feature_width,
                scatter_overwrite: ctx.scatter_overwrite,
                has_probe_gather: false,
                probe_col_start: 0,
                probe_col_limit: ctx.feature_width,
                probe_col_stride: 1,
            },
        })
    }

    /// Attempts to fold a single-consumer `Gather` (+ optional column `Slice`) over `ctx.table_next_slot`
    /// when `table_next_slot` is not live-out, eliding the full-table clone.
    ///
    /// # Arguments
    ///
    /// * `bundles` - Instruction bundle slice.
    /// * `program_output_slots` - Program live-out register slots.
    /// * `consumer_map` - Map from register slot to consuming bundle indices.
    /// * `ctx` - Validated base [`ScatterBaseContext`].
    fn try_match_probed_gather_epilogue(
        bundles: &[TpuInstructionBundle],
        program_output_slots: &[usize],
        consumer_map: &BTreeMap<usize, Vec<usize>>,
        ctx: &ScatterBaseContext,
    ) -> Option<MatchedSparseCoreUpdate> {
        if program_output_slots.contains(&ctx.table_next_slot) {
            return None;
        }
        let [gather_idx] = consumer_map.get(&ctx.table_next_slot)?.as_slice() else {
            return None;
        };
        if *gather_idx <= ctx.sc_idx {
            return None;
        }
        let gb = bundles.get(*gather_idx)?;
        if gb.opcode != TpuOpCode::Gather
            || gb.operand_slots.len() < 2
            || gb.operand_slots.first().copied() != Some(ctx.table_next_slot)
        {
            return None;
        }
        let (probe_ids_slot, probe_ids_sh, base_col_start, gather_cols) =
            Self::resolve_probed_row_gather(bundles, gb, ctx)?;

        let gather_out_slot = gb.output_slot;
        if !program_output_slots.contains(&gather_out_slot)
            && let Some(g_consumers) = consumer_map.get(&gather_out_slot)
            && let [slice_idx] = g_consumers.as_slice()
            && *slice_idx > *gather_idx
            && let Some(sb) = bundles.get(*slice_idx)
            && let Some((col_start, col_limit, col_stride)) =
                Self::match_full_row_column_slice(sb, gb, gather_cols)
        {
            return Some(MatchedSparseCoreUpdate {
                target_bundle_idx: *slice_idx,
                subsumed_indices: vec![ctx.sc_idx, *gather_idx],
                new_operands: vec![ctx.table_slot, ctx.ids_slot, ctx.step_slot, probe_ids_slot],
                new_input_shapes: vec![
                    ctx.tbl_sh.clone(),
                    ctx.ids_sh.clone(),
                    ctx.step_sh.clone(),
                    probe_ids_sh,
                ],
                reduce_op_kind: ctx.reduce_op_kind,
                elided_clone: true,
                attr: SparseCoreEmbeddingUpdateAttr {
                    table_rows: ctx.table_rows,
                    feature_width: ctx.feature_width,
                    scatter_overwrite: ctx.scatter_overwrite,
                    has_probe_gather: true,
                    probe_col_start: base_col_start + col_start,
                    probe_col_limit: (base_col_start + col_limit).min(ctx.feature_width),
                    probe_col_stride: col_stride,
                },
            });
        }

        Some(MatchedSparseCoreUpdate {
            target_bundle_idx: *gather_idx,
            subsumed_indices: vec![ctx.sc_idx],
            new_operands: vec![ctx.table_slot, ctx.ids_slot, ctx.step_slot, probe_ids_slot],
            new_input_shapes: vec![
                ctx.tbl_sh.clone(),
                ctx.ids_sh.clone(),
                ctx.step_sh.clone(),
                probe_ids_sh,
            ],
            reduce_op_kind: ctx.reduce_op_kind,
            elided_clone: true,
            attr: SparseCoreEmbeddingUpdateAttr {
                table_rows: ctx.table_rows,
                feature_width: ctx.feature_width,
                scatter_overwrite: ctx.scatter_overwrite,
                has_probe_gather: true,
                probe_col_start: base_col_start,
                probe_col_limit: (base_col_start + gather_cols).min(ctx.feature_width),
                probe_col_stride: 1,
            },
        })
    }

    /// Resolves `(probe_ids_slot, probe_ids_shape, base_col_start, gather_cols)` for a rank-2 row
    /// `Gather` (`table[probe_ids]` with `start_index_map = [0]`, or JAX `0.12` `table[probe_ids, c:c+K]`
    /// with `start_index_map = [0, 1]` over `Concatenate(probe_ids, const_col_start)`).
    ///
    /// # Arguments
    ///
    /// * `bundles` - Full instruction bundle slice for producer lookup.
    /// * `gb` - Candidate `Gather` instruction bundle.
    /// * `ctx` - Base [`ScatterBaseContext`].
    fn resolve_probed_row_gather(
        bundles: &[TpuInstructionBundle],
        gb: &TpuInstructionBundle,
        ctx: &ScatterBaseContext,
    ) -> Option<(usize, crate::types::Shape, usize, usize)> {
        if !gb.attrs.gather_operand_batching_dims.is_empty() {
            return None;
        }
        let c_dims = &gb.attrs.collapsed_slice_dims;
        if !c_dims.is_empty() && c_dims.as_slice() != [0] {
            return None;
        }
        if let Some(&sl_r) = gb.attrs.gather_slice_sizes.first()
            && sl_r != 1
        {
            return None;
        }
        if let Some(&sl_c) = gb.attrs.gather_slice_sizes.get(1)
            && (sl_c == 0 || sl_c > ctx.feature_width)
        {
            return None;
        }
        let out_sh = gb.attrs.output_shape.as_ref()?;
        if out_sh.rank() != 2 {
            return None;
        }
        let gather_cols = out_sh
            .dims
            .get(1)
            .copied()
            .and_then(|c| usize::try_from(c).ok())
            .unwrap_or(ctx.feature_width)
            .min(ctx.feature_width);
        let raw_idx_slot = *gb.operand_slots.get(1)?;
        let s_map = gb.attrs.gather_start_index_map.as_slice();
        if s_map.is_empty() || s_map == [0] {
            let probe_ids_sh = gb
                .attrs
                .input_shapes
                .get(1)
                .cloned()
                .unwrap_or_else(|| ctx.ids_sh.clone());
            return Some((raw_idx_slot, probe_ids_sh, 0, gather_cols));
        }
        if s_map == [0, 1] {
            let cat_b = bundles.iter().rfind(|b| b.output_slot == raw_idx_slot)?;
            if cat_b.opcode != TpuOpCode::Concatenate
                || cat_b.attrs.concat_dim != 1
                || cat_b.operand_slots.len() != 2
            {
                return None;
            }
            let row_ids_slot = *cat_b.operand_slots.first()?;
            let col_start_slot = *cat_b.operand_slots.get(1)?;
            let col_start = Self::resolve_splat_nonneg_int_const(bundles, col_start_slot)?;
            if col_start.saturating_add(gather_cols) > ctx.feature_width {
                return None;
            }
            let row_ids_sh = cat_b
                .attrs
                .input_shapes
                .first()
                .cloned()
                .unwrap_or_else(|| ctx.ids_sh.clone());
            return Some((row_ids_slot, row_ids_sh, col_start, gather_cols));
        }
        None
    }

    /// Resolves `slot` (peeling `Identity`, `BroadcastInDim`, and `Reshape`) to a uniform non-negative
    /// integer scalar constant if statically known.
    ///
    /// # Arguments
    ///
    /// * `bundles` - Instruction bundle slice for producer lookup.
    /// * `slot` - Candidate constant/broadcast SSA register slot.
    fn resolve_splat_nonneg_int_const(
        bundles: &[TpuInstructionBundle],
        mut slot: usize,
    ) -> Option<usize> {
        for _ in 0..6_usize {
            let b = bundles.iter().rfind(|cand| cand.output_slot == slot)?;
            match b.opcode {
                TpuOpCode::Identity | TpuOpCode::BroadcastInDim | TpuOpCode::Reshape => {
                    slot = *b.operand_slots.first()?;
                }
                TpuOpCode::Constant if !b.attrs.constant_bytes.is_empty() => {
                    let et = b
                        .attrs
                        .output_shape
                        .as_ref()
                        .map_or(crate::types::ElementType::S32, |s| s.element_type);
                    let ints = et.unpack_to_i128_vec(&b.attrs.constant_bytes);
                    let &first = ints.first()?;
                    if first >= 0 && ints.iter().all(|&v| v == first) {
                        return usize::try_from(first).ok();
                    }
                    return None;
                }
                _ => return None,
            }
        }
        None
    }

    /// Checks whether `sb` is a column-only `Slice` (`[0..probe_rows:1, col_start..col_limit:col_stride]`)
    /// over `gb`'s gathered `[probe_rows, gather_cols]` matrix.
    ///
    /// # Arguments
    ///
    /// * `sb` - Candidate `Slice` bundle consuming `gb`.
    /// * `gb` - Producer `Gather` bundle.
    /// * `gather_cols` - Column extent of `gb`'s output.
    fn match_full_row_column_slice(
        sb: &TpuInstructionBundle,
        gb: &TpuInstructionBundle,
        gather_cols: usize,
    ) -> Option<(usize, usize, usize)> {
        if sb.opcode != TpuOpCode::Slice || sb.operand_slots.as_slice() != [gb.output_slot] {
            return None;
        }
        let g_rows = usize::try_from(*gb.attrs.output_shape.as_ref()?.dims.first()?).ok()?;
        if sb.attrs.slice_starts.len() != 2 || sb.attrs.slice_limits.len() != 2 {
            return None;
        }
        let r_start = *sb.attrs.slice_starts.first()?;
        let r_limit = *sb.attrs.slice_limits.first()?;
        let r_stride = sb.attrs.slice_strides.first().copied().unwrap_or(1);
        if r_start != 0 || r_limit != g_rows || r_stride != 1 {
            return None;
        }
        let c_start = *sb.attrs.slice_starts.get(1)?;
        let c_limit = (*sb.attrs.slice_limits.get(1)?).min(gather_cols);
        let c_stride = sb.attrs.slice_strides.get(1).copied().unwrap_or(1).max(1);
        (c_start < c_limit && c_limit <= gather_cols).then_some((c_start, c_limit, c_stride))
    }
}

/// Validated base `Scatter` operand context passed into [`SparseCoreEmbeddingUpdateFusionPass::try_match_probed_gather_epilogue`].
struct ScatterBaseContext {
    /// Index of the base `Scatter` bundle.
    sc_idx: usize,
    /// Vocabulary row count (`>= 4,096`).
    table_rows: usize,
    /// Feature width per row (`>= 1`).
    feature_width: usize,
    /// Input embedding table register slot.
    table_slot: usize,
    /// Scatter row-ID tensor register slot.
    ids_slot: usize,
    /// Scatter row-delta tensor register slot.
    step_slot: usize,
    /// Output register slot of the base `Scatter` bundle.
    table_next_slot: usize,
    /// Whether updates overwrite rather than combine.
    scatter_overwrite: bool,
    /// Combiner reduction operation (`Sum`, `Max`, `Min`, `Product`).
    reduce_op_kind: crate::types::CollectiveReductionOp,
    /// Embedding table [`crate::types::Shape`].
    tbl_sh: crate::types::Shape,
    /// Scatter IDs [`crate::types::Shape`].
    ids_sh: crate::types::Shape,
    /// Scatter step [`crate::types::Shape`].
    step_sh: crate::types::Shape,
}

/// Internal candidate descriptor produced by [`SparseCoreEmbeddingUpdateFusionPass::match_scatter_candidate`].
struct MatchedSparseCoreUpdate {
    /// Bundle index rewritten into [`TpuOpCode::SparseCoreEmbeddingUpdateFused`].
    target_bundle_idx: usize,
    /// Intermediate bundle indices subsumed by the fusion.
    subsumed_indices: Vec<usize>,
    /// Rewritten `operand_slots` list (`[table, ids, step]` or `[table, ids, step, probe_ids]`).
    new_operands: Vec<usize>,
    /// Rewritten `input_shapes` list matching `new_operands`.
    new_input_shapes: Vec<crate::types::Shape>,
    /// Scatter combiner reduction op (`Sum`, `Max`, `Min`, `Product`).
    reduce_op_kind: crate::types::CollectiveReductionOp,
    /// Whether full-table cloning was elided via probed-row fusion.
    elided_clone: bool,
    /// Fused `SparseCore` update attribute payload.
    attr: SparseCoreEmbeddingUpdateAttr,
}

#[cfg(test)]
mod tests {
    //! Unit tests covering every branch of [`SparseCoreEmbeddingUpdateFusionPass`].

    use super::*;
    use crate::compiler::opcode::InstructionAttrs;
    use crate::error::LibTpuResult;
    use crate::types::{CollectiveReductionOp, ElementType, Shape};

    /// Builds a simple test [`TpuInstructionBundle`].
    ///
    /// # Arguments
    ///
    /// * `opcode` - Bundle [`TpuOpCode`].
    /// * `operands` - Input register slots.
    /// * `out_slot` - Output register slot.
    /// * `attrs` - [`InstructionAttrs`].
    const fn mk_bundle(
        opcode: TpuOpCode,
        operands: Vec<usize>,
        out_slot: usize,
        attrs: InstructionAttrs,
    ) -> TpuInstructionBundle {
        TpuInstructionBundle {
            pc_offset: 0,
            opcode,
            operand_slots: operands,
            output_slot: out_slot,
            sync_flag_id: 0,
            attrs,
        }
    }

    #[test]
    fn test_sparsecore_fusion_skips_empty_small_and_non_row() -> LibTpuResult<()> {
        let pass = SparseCoreEmbeddingUpdateFusionPass;
        let mut empty: Vec<TpuInstructionBundle> = Vec::new();
        assert_eq!(
            pass.fuse_instruction_bundles(&mut empty, &[]),
            SparseCoreFusionReport::default()
        );

        let small_tbl = Shape::new(ElementType::F32, vec![128, 8], None, None)?;
        let big_tbl = Shape::new(ElementType::F32, vec![4096, 8], None, None)?;
        let ids_sh = Shape::new(ElementType::S32, vec![16, 1], None, None)?;
        let step_sh = Shape::new(ElementType::F32, vec![16, 8], None, None)?;

        let mut small_bundles = vec![
            mk_bundle(
                TpuOpCode::Scatter,
                vec![0, 1, 2],
                3,
                InstructionAttrs {
                    input_shapes: vec![small_tbl, ids_sh.clone(), step_sh.clone()],
                    scatter_dims_to_operand_dims: vec![0],
                    scatter_inserted_window_dims: vec![0],
                    ..InstructionAttrs::default()
                },
            ),
            mk_bundle(
                TpuOpCode::Scatter,
                vec![0, 1, 2],
                4,
                InstructionAttrs {
                    input_shapes: vec![big_tbl, ids_sh, step_sh],
                    scatter_dims_to_operand_dims: vec![1],
                    ..InstructionAttrs::default()
                },
            ),
        ];
        assert_eq!(
            pass.fuse_instruction_bundles(&mut small_bundles, &[3, 4]),
            SparseCoreFusionReport::default()
        );
        Ok(())
    }

    #[test]
    fn test_sparsecore_fusion_liveout_and_probed_gather() -> LibTpuResult<()> {
        let pass = SparseCoreEmbeddingUpdateFusionPass;
        let big_tbl = Shape::new(ElementType::F32, vec![4096, 8], None, None)?;
        let ids_sh = Shape::new(ElementType::S32, vec![16, 1], None, None)?;
        let step_sh = Shape::new(ElementType::F32, vec![16, 8], None, None)?;
        let probe_ids_sh = Shape::new(ElementType::S32, vec![4, 1], None, None)?;
        let gather_out_sh = Shape::new(ElementType::F32, vec![4, 8], None, None)?;

        // Live-out full table (`has_probe_gather == false`)
        let mut liveout_bundles = vec![mk_bundle(
            TpuOpCode::Scatter,
            vec![0, 1, 2],
            3,
            InstructionAttrs {
                input_shapes: vec![big_tbl.clone(), ids_sh.clone(), step_sh.clone()],
                output_shape: Some(big_tbl.clone()),
                scatter_dims_to_operand_dims: vec![0],
                scatter_inserted_window_dims: vec![0],
                reduce_op_kind: CollectiveReductionOp::Sum,
                ..InstructionAttrs::default()
            },
        )];
        let rep_live = pass.fuse_instruction_bundles(&mut liveout_bundles, &[3]);
        assert_eq!(
            rep_live,
            SparseCoreFusionReport {
                fused_updates: 1,
                probed_table_clones_elided: 0,
            }
        );

        // Probed gather without column slice (row slice `[0..2, 0..4]` rejected as full-row column slice)
        let mut probed_no_col_slice = vec![
            mk_bundle(
                TpuOpCode::Scatter,
                vec![0, 1, 2],
                4,
                InstructionAttrs {
                    input_shapes: vec![big_tbl, ids_sh, step_sh],
                    scatter_dims_to_operand_dims: vec![0],
                    scatter_inserted_window_dims: vec![0],
                    ..InstructionAttrs::default()
                },
            ),
            mk_bundle(
                TpuOpCode::Gather,
                vec![4, 3],
                5,
                InstructionAttrs {
                    input_shapes: vec![gather_out_sh.clone(), probe_ids_sh],
                    output_shape: Some(gather_out_sh),
                    collapsed_slice_dims: vec![0],
                    gather_start_index_map: vec![0],
                    gather_slice_sizes: vec![1, 8],
                    ..InstructionAttrs::default()
                },
            ),
            mk_bundle(
                TpuOpCode::Slice,
                vec![5],
                6,
                InstructionAttrs {
                    slice_starts: vec![0, 0],
                    slice_limits: vec![2, 4],
                    slice_strides: vec![1, 1],
                    ..InstructionAttrs::default()
                },
            ),
        ];
        let rep_probed = pass.fuse_instruction_bundles(&mut probed_no_col_slice, &[6]);
        assert_eq!(
            rep_probed,
            SparseCoreFusionReport {
                fused_updates: 1,
                probed_table_clones_elided: 1,
            }
        );
        Ok(())
    }

    /// Verifies JAX `0.12` 2D `start_index_map = [0, 1]` probed gather (`Concatenate(row_ids, BroadcastInDim(Constant))`)
    /// elides the full-table clone into [`TpuOpCode::SparseCoreEmbeddingUpdateFused`].
    #[test]
    fn test_sparsecore_fusion_jax12_2d_start_index_map_probed_gather() -> LibTpuResult<()> {
        let pass = SparseCoreEmbeddingUpdateFusionPass;
        // JAX 0.12 2D `start_index_map = [0, 1]` probed gather over `Concatenate(row_ids, BroadcastInDim(Constant(2)))`
        let tbl_16 = Shape::new(ElementType::F32, vec![4096, 16], None, None)?;
        let ids_4 = Shape::new(ElementType::S32, vec![4, 1], None, None)?;
        let step_4x16 = Shape::new(ElementType::F32, vec![4, 16], None, None)?;
        let cat_4x2 = Shape::new(ElementType::S32, vec![4, 2], None, None)?;
        let probe_4x4 = Shape::new(ElementType::F32, vec![4, 4], None, None)?;
        let scalar_s32 = Shape::new(ElementType::S32, vec![], None, None)?;
        let mut jax12_probed = vec![
            mk_bundle(
                TpuOpCode::Scatter,
                vec![0, 1, 2],
                4,
                InstructionAttrs {
                    input_shapes: vec![tbl_16.clone(), ids_4.clone(), step_4x16],
                    scatter_dims_to_operand_dims: vec![0],
                    scatter_inserted_window_dims: vec![0],
                    ..InstructionAttrs::default()
                },
            ),
            mk_bundle(
                TpuOpCode::Constant,
                vec![],
                5,
                InstructionAttrs {
                    output_shape: Some(scalar_s32.clone()),
                    constant_bytes: 2_i32.to_le_bytes().to_vec(),
                    ..InstructionAttrs::default()
                },
            ),
            mk_bundle(
                TpuOpCode::BroadcastInDim,
                vec![5],
                6,
                InstructionAttrs {
                    input_shapes: vec![scalar_s32],
                    output_shape: Some(ids_4.clone()),
                    ..InstructionAttrs::default()
                },
            ),
            mk_bundle(
                TpuOpCode::Concatenate,
                vec![3, 6],
                7,
                InstructionAttrs {
                    input_shapes: vec![ids_4.clone(), ids_4],
                    output_shape: Some(cat_4x2.clone()),
                    concat_dim: 1,
                    ..InstructionAttrs::default()
                },
            ),
            mk_bundle(
                TpuOpCode::Gather,
                vec![4, 7],
                8,
                InstructionAttrs {
                    input_shapes: vec![tbl_16, cat_4x2],
                    output_shape: Some(probe_4x4),
                    collapsed_slice_dims: vec![0],
                    gather_start_index_map: vec![0, 1],
                    gather_slice_sizes: vec![1, 4],
                    ..InstructionAttrs::default()
                },
            ),
        ];
        let rep_jax12 = pass.fuse_instruction_bundles(&mut jax12_probed, &[8]);
        assert_eq!(
            rep_jax12,
            SparseCoreFusionReport {
                fused_updates: 1,
                probed_table_clones_elided: 1,
            }
        );
        Ok(())
    }
}
