//! Phase 2 Threefry `2x32` & Philox `4x32-10` PRNG Subgraph Recognition Pass (`PrngBitwiseFusionPass`).
//!
//! Pattern-matches counter-based `Threefry2x32` (both rolled 5-iteration `While` loops and unrolled
//! 20-round straight-line DAGs with the `0x1BD1_1BDA` Skein key-schedule parity XOR and canonical
//! rotations `[[13, 15, 26, 6], [17, 29, 16, 24]]`) and `Philox4x32-10` subgraphs across
//! [`TpuInstructionBundle`] streams, [`AstModule`] trees, and [`HloModuleProto`] computations,
//! fusing downstream `key`/`split`, `uniform`, `normal` (`erf_inv` * `sqrt(2)`), and `randint`
//! distribution epilogues into a single [`TpuOpCode::Threefry2x32Fused`] bundle.
#![allow(unused_imports)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

use std::collections::{BTreeMap, BTreeSet};

use crate::compiler::ast::{AstModule, AstOpKind, AstOperation, AstRegion};
use crate::compiler::llo::{THREEFRY2X32_PARITY, THREEFRY2X32_ROTATIONS};
use crate::compiler::middle_end::legalize_and_simplify::SsaSlotDefUseCsr;
use crate::compiler::opcode::{
    InstructionAttrs, PrngKeyInputMode, RngDistributionFusionAttr, ThreefryStreamCombineMode,
    TpuInstructionBundle, TpuOpCode,
};
use crate::proto::HloModuleProto;
use crate::types::{ElementType, SsaValueId};

/// First 4-round Threefry `2x32` rotation constant vector (`[13, 15, 26, 6]`).
pub const THREEFRY_ROT_EVEN: [u32; 4] = [13, 15, 26, 6];

/// Second 4-round Threefry `2x32` rotation constant vector (`[17, 29, 16, 24]`).
pub const THREEFRY_ROT_ODD: [u32; 4] = [17, 29, 16, 24];

/// Philox `4x32-10` round multiplier `M0` (`0xD251_1F53`).
pub const PHILOX4X32_M0: u32 = 0xD251_1F53;

/// Philox `4x32-10` round multiplier `M1` (`0xCD9E_8D57`).
pub const PHILOX4X32_M1: u32 = 0xCD9E_8D57;

/// IEEE-754 `f32` bit pattern of `1.0_f32` (`0x3F80_0000`) used in uniform mantissa bitwise-OR.
pub(super) const F32_ONE_BITS: u32 = 0x3F80_0000;

/// IEEE-754 `f32` bit pattern of `-0.99999994_f32` (`0xBF7F_FFFF`) used as `normal` uniform `minval`.
pub(super) const NORMAL_UNIFORM_MIN_BITS: u32 = 0xBF7F_FFFF;

/// Summary metrics emitted by [`PrngBitwiseFusionPass`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrngFusionReport {
    /// Number of rolled 5-iteration `While` Threefry `2x32` loops recognized.
    pub threefry_rolled_loops_fused: usize,
    /// Number of unrolled 20-round straight-line Threefry `2x32` DAGs recognized.
    pub threefry_unrolled_dags_fused: usize,
    /// Number of 10-round Philox `4x32-10` subgraphs recognized.
    pub philox_dags_fused: usize,
    /// Number of `jax.random.split` epilogues fused.
    pub key_splits_fused: usize,
    /// Number of `jax.random.uniform` mantissa/scale epilogues fused.
    pub uniform_epilogues_fused: usize,
    /// Number of `jax.random.normal` (`uniform` + `erf_inv` + `sqrt(2)`) epilogues fused.
    pub normal_epilogues_fused: usize,
    /// Number of `jax.random.randint` dual-stream modular epilogues fused.
    pub randint_epilogues_fused: usize,
    /// Total dead intermediate instruction bundles eliminated after fusion.
    pub bundles_eliminated: usize,
}

impl PrngFusionReport {
    /// Returns the total number of PRNG subgraphs collapsed by the pass.
    #[must_use]
    pub const fn total_fused(&self) -> usize {
        self.threefry_rolled_loops_fused
            .saturating_add(self.threefry_unrolled_dags_fused)
            .saturating_add(self.philox_dags_fused)
    }
}

bitflags::bitflags! {
    /// Structural AST feature bitflags returned by [`PrngBitwiseFusionPass::inspect_ast_module`].
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    pub struct PrngAstAnalysis: u8 {
        /// `0x1BD1_1BDA` (`466688986`) Skein/Threefry parity constant is present.
        const THREEFRY_PARITY = 1 << 0;
        /// Both `[13, 15, 26, 6]` and `[17, 29, 16, 24]` rotation tables are present.
        const THREEFRY_ROTATIONS = 1 << 1;
        /// A `stablehlo.while` loop over Threefry round state is present.
        const ROLLED_WHILE_LOOP = 1 << 2;
        /// `chlo.erf_inv` or `stablehlo.erf_inv` is present for normal transformation.
        const ERF_INV_EPILOGUE = 1 << 3;
        /// Philox `0xD251_1F53` / `0xCD9E_8D57` round constants or `rng_bit_generator` are present.
        const PHILOX_CONSTANTS = 1 << 4;
    }
}

/// Internal matched Threefry `2x32` core descriptor indexed by its planar output register slot.
#[derive(Debug, Clone)]
pub(super) struct ThreefryCoreMatch {
    /// Key input encoding (`ScalarSeed`, `PackedKey2xU32`, or `SplitKeyWords`).
    pub(super) key_mode: PrngKeyInputMode,
    /// Register slot(s) carrying the seed or key words (`1` or `2` slots).
    pub(super) key_operands: Vec<usize>,
    /// Explicit counter slot `c0` (used when `iota_counters == false`).
    pub(super) c0_slot: usize,
    /// Explicit counter slot `c1` (used when `iota_counters == false`).
    pub(super) c1_slot: usize,
    /// Number of `(c0, c1)` pairs `M` (`2 * M` raw words before optional odd-shape tail slice).
    pub(super) half_lanes: usize,
    /// Valid logical output element count `N` (`2 * M` or `2 * M - 1`).
    pub(super) output_elems: usize,
    /// True when counters come from `iota(output_elems)` (with optional `[0]` pad for odd `N`).
    pub(super) iota_counters: bool,
    /// Bundle index producing the planar or `PartitionableXor` `u32` output stream.
    pub(super) planar_bundle_idx: usize,
    /// True if matched from a rolled `While` loop, false if from an unrolled 20-round DAG.
    pub(super) is_rolled: bool,
    /// Counter-pair & output-lane combination mode (`PlanarConcat` vs. `PartitionableXor`).
    pub(super) stream_mode: ThreefryStreamCombineMode,
    /// True when produced by `Concatenate(bcast(y0), bcast(y1), dim=1)` (`_threefry_split`).
    pub(super) is_interleaved_split: bool,
}

/// Internal matched `jax.random.uniform` descriptor indexed by its `F32` output register slot.
#[derive(Debug, Clone)]
pub(super) struct UniformCoreMatch {
    /// Underlying matched Threefry `2x32` core.
    pub(super) core: ThreefryCoreMatch,
    /// Mantissa logical right-shift count (canonical `9` for `f32`).
    pub(super) mantissa_shift: u32,
    /// Optional compile-time `minval.to_bits()`.
    pub(super) const_minval_bits: Option<u32>,
    /// Optional compile-time `maxval.to_bits()`.
    pub(super) const_maxval_bits: Option<u32>,
    /// Runtime `minval` slot (used when `const_minval_bits` or `const_maxval_bits` is `None`).
    pub(super) minval_slot: usize,
    /// Runtime `maxval` slot (used when `const_minval_bits` or `const_maxval_bits` is `None`).
    pub(super) maxval_slot: usize,
}

/// Compiler middle-end pass recognizing Threefry `2x32`, Philox `4x32-10`, and distribution
/// post-processing chains (`uniform`, `normal`, `randint`, `split`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrngBitwiseFusionPass;

impl PrngBitwiseFusionPass {
    /// Inspects a parsed [`AstModule`] for Threefry `2x32` and Philox `4x32-10` structural signatures.
    ///
    /// # Arguments
    ///
    /// * `ast` - Parsed [`AstModule`] to inspect.
    #[must_use]
    pub fn inspect_ast_module(ast: &AstModule) -> PrngAstAnalysis {
        let mut analysis = PrngAstAnalysis::default();
        let mut saw_even_rot = false;
        let mut saw_odd_rot = false;
        for func in &ast.functions {
            Self::inspect_ast_region(
                &func.body,
                &mut analysis,
                &mut saw_even_rot,
                &mut saw_odd_rot,
            );
        }
        for op in &ast.top_level_operations {
            Self::inspect_ast_op(op, &mut analysis, &mut saw_even_rot, &mut saw_odd_rot);
        }
        if saw_even_rot && saw_odd_rot {
            analysis.insert(PrngAstAnalysis::THREEFRY_ROTATIONS);
        }
        analysis
    }

    /// Recursively scans an [`AstRegion`] for PRNG constants and control-flow structures.
    ///
    /// # Arguments
    ///
    /// * `region` - [`AstRegion`] to scan.
    /// * `analysis` - Mutable [`PrngAstAnalysis`] accumulator.
    /// * `saw_even_rot` - Set to `true` when `[13, 15, 26, 6]` is encountered.
    /// * `saw_odd_rot` - Set to `true` when `[17, 29, 16, 24]` is encountered.
    pub(super) fn inspect_ast_region(
        region: &AstRegion,
        analysis: &mut PrngAstAnalysis,
        saw_even_rot: &mut bool,
        saw_odd_rot: &mut bool,
    ) {
        for block in &region.blocks {
            for op in &block.operations {
                Self::inspect_ast_op(op, analysis, saw_even_rot, saw_odd_rot);
            }
        }
    }

    /// Scans a single [`AstOperation`] and its nested regions for PRNG signatures.
    ///
    /// # Arguments
    ///
    /// * `op` - [`AstOperation`] to inspect.
    /// * `analysis` - Mutable [`PrngAstAnalysis`] accumulator.
    /// * `saw_even_rot` - Set to `true` when `[13, 15, 26, 6]` is encountered.
    /// * `saw_odd_rot` - Set to `true` when `[17, 29, 16, 24]` is encountered.
    pub(super) fn inspect_ast_op(
        op: &AstOperation,
        analysis: &mut PrngAstAnalysis,
        saw_even_rot: &mut bool,
        saw_odd_rot: &mut bool,
    ) {
        if matches!(op.op_kind, AstOpKind::While) {
            analysis.insert(PrngAstAnalysis::ROLLED_WHILE_LOOP);
        }
        if matches!(
            op.op_kind,
            AstOpKind::HardwareOp(TpuOpCode::ErfInv) | AstOpKind::ChloDecomposable(_)
        ) && (op.mnemonic.contains("erf_inv") || op.mnemonic.contains("erfinv"))
        {
            analysis.insert(PrngAstAnalysis::ERF_INV_EPILOGUE);
        }
        if matches!(
            op.op_kind,
            AstOpKind::HardwareOp(TpuOpCode::RngBitGenerator)
        ) {
            analysis.insert(PrngAstAnalysis::PHILOX_CONSTANTS);
        }
        if let Some(MlirAttribute::DenseElements(de)) = op.attributes.get("value") {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let u32_vals: Vec<u32> = de.raw_bytes.as_deref().map_or_else(
                || de.values_f64.iter().map(|&v| v as u32).collect(),
                decode_le_u32_vec,
            );
            if u32_vals.contains(&THREEFRY2X32_PARITY) {
                analysis.insert(PrngAstAnalysis::THREEFRY_PARITY);
            }
            if u32_vals.as_slice() == THREEFRY_ROT_EVEN {
                *saw_even_rot = true;
            }
            if u32_vals.as_slice() == THREEFRY_ROT_ODD {
                *saw_odd_rot = true;
            }
            if u32_vals.contains(&PHILOX4X32_M0) || u32_vals.contains(&PHILOX4X32_M1) {
                analysis.insert(PrngAstAnalysis::PHILOX_CONSTANTS);
            }
        }
        for nested in &op.regions {
            Self::inspect_ast_region(nested, analysis, saw_even_rot, saw_odd_rot);
        }
    }

    /// Rewrites Threefry `2x32` and Philox `4x32-10` subgraphs inside an [`HloModuleProto`]
    /// into fused `threefry2x32_fused` instructions.
    ///
    /// # Arguments
    ///
    /// * `module` - Mutable [`HloModuleProto`] to optimize in place.
    pub fn run_on_hlo_module(&self, module: &mut HloModuleProto) -> PrngFusionReport {
        let mut report = PrngFusionReport::default();
        let has_parity_anywhere = module.computations.iter().any(|comp| {
            comp.instructions.iter().any(|inst| {
                inst.name.contains("threefry")
                    || inst.custom_call_target.contains("threefry")
                    || inst
                        .literal
                        .as_ref()
                        .is_some_and(|lit| lit.u32s.contains(&THREEFRY2X32_PARITY))
            })
        });
        let Some(entry_comp) = module.computations.last_mut() else {
            return report;
        };
        let mut rewritten = 0_usize;
        for inst in &mut entry_comp.instructions {
            if inst.opcode == "rng-bit-generator" {
                inst.opcode = String::from("threefry2x32_fused");
                inst.custom_call_target = String::from("tpu.philox4x32_fused");
                report.philox_dags_fused = report.philox_dags_fused.saturating_add(1);
                rewritten = rewritten.saturating_add(1);
            } else if has_parity_anywhere && inst.opcode == "while" {
                inst.opcode = String::from("threefry2x32_fused");
                inst.custom_call_target = String::from("tpu.threefry2x32_fused");
                inst.called_computation_ids.clear();
                report.threefry_rolled_loops_fused =
                    report.threefry_rolled_loops_fused.saturating_add(1);
                rewritten = rewritten.saturating_add(1);
            }
        }
        let _ = rewritten;
        report
    }

    /// Fuses Threefry `2x32`, Philox `4x32-10`, and attached `split` / `uniform` / `normal` /
    /// `randint` epilogues across a lowered [`TpuInstructionBundle`] sequence.
    ///
    /// # Arguments
    ///
    /// * `bundles` - Mutable lowered [`TpuInstructionBundle`] list.
    /// * `output_slots` - Live-out register slot indices of the program.
    #[allow(clippy::too_many_lines)]
    pub fn fuse_instruction_bundles(
        &self,
        bundles: &mut Vec<TpuInstructionBundle>,
        output_slots: &[usize],
    ) -> PrngFusionReport {
        let mut report = PrngFusionReport::default();
        if bundles.len() < 2 {
            return report;
        }
        let has_prng_candidate = bundles.iter().any(|b| {
            matches!(
                b.opcode,
                TpuOpCode::While | TpuOpCode::XorBytes | TpuOpCode::RngBitGenerator
            ) || (b.opcode == TpuOpCode::CustomCall
                && b.attrs
                    .custom_call_target
                    .to_ascii_lowercase()
                    .contains("philox"))
        });
        if !has_prng_candidate {
            return report;
        }
        let orig_len = bundles.len();
        let def_map = build_slot_def_map(bundles);

        // 1. Discover rolled `While` and unrolled 20-round Threefry2x32 cores.
        let mut cores_by_slot: BTreeMap<usize, ThreefryCoreMatch> = BTreeMap::new();
        Self::find_rolled_threefry_cores(bundles, &def_map, &mut cores_by_slot);
        Self::find_unrolled_threefry_cores(bundles, &def_map, &mut cores_by_slot);
        propagate_view_aliases(bundles, &mut cores_by_slot);

        // 2. Discover Philox 4x32-10 / RngBitGenerator bundles.
        let philox_indices = Self::find_philox_bundles(bundles);

        if cores_by_slot.is_empty() && philox_indices.is_empty() {
            return report;
        }

        // 3. Discover UniformF32 chains built on top of Threefry planar bit streams.
        let mut uniforms_by_slot = Self::find_uniform_epilogues(bundles, &def_map, &cores_by_slot);
        propagate_uniform_view_aliases(bundles, &mut uniforms_by_slot);

        // 4. Discover NormalF32 (`uniform(-0.99999994, 1.0)` -> `ErfInv` -> `* sqrt(2)`) chains.
        let normals = Self::find_normal_epilogues(bundles, &def_map, &uniforms_by_slot);

        // 5. Discover RandIntI32 (`split(2)` -> dual `hi`/`lo` Threefry -> `65536` modular reduction).
        let randints = Self::find_randint_epilogues(bundles, &def_map, &cores_by_slot);

        // 6. Apply terminal bundle rewrites in priority order (`Normal`, `RandInt`, `Uniform`, `KeySplit`/`Raw`, `Philox`).
        let mut claimed_cores: BTreeSet<usize> = BTreeSet::new();
        let mut claimed_uniforms: BTreeSet<usize> = BTreeSet::new();

        for (norm_b_idx, u_slot, u_match) in normals {
            claimed_uniforms.insert(u_slot);
            claimed_cores.insert(u_match.core.planar_bundle_idx);
            record_core_kind(&u_match.core, &mut report);
            report.normal_epilogues_fused = report.normal_epilogues_fused.saturating_add(1);
            rewrite_bundle_to_normal(bundles, norm_b_idx, &u_match.core);
        }

        for (ri_b_idx, split_core, stream_half_lanes, out_elems, min_info, max_info, sub_b_idxs) in
            randints
        {
            claimed_cores.insert(split_core.planar_bundle_idx);
            for idx in sub_b_idxs {
                claimed_cores.insert(idx);
            }
            record_core_kind(&split_core, &mut report);
            report.randint_epilogues_fused = report.randint_epilogues_fused.saturating_add(1);
            rewrite_bundle_to_randint(
                bundles,
                ri_b_idx,
                &split_core,
                stream_half_lanes,
                out_elems,
                min_info,
                max_info,
            );
        }

        for (&u_slot, u_match) in &uniforms_by_slot {
            if claimed_uniforms.contains(&u_slot) {
                continue;
            }
            if let Some(u_b_idx) = def_map.get_def(u_slot).filter(|&idx| {
                bundles
                    .get(idx)
                    .is_some_and(|b| !matches!(b.opcode, TpuOpCode::Reshape | TpuOpCode::Identity))
            }) {
                claimed_cores.insert(u_match.core.planar_bundle_idx);
                record_core_kind(&u_match.core, &mut report);
                report.uniform_epilogues_fused = report.uniform_epilogues_fused.saturating_add(1);
                rewrite_bundle_to_uniform(bundles, u_b_idx, u_match);
            }
        }

        Self::rewrite_remaining_raw_and_split_cores(
            bundles,
            &cores_by_slot,
            &mut claimed_cores,
            &mut report,
        );

        for p_idx in philox_indices {
            bundles.get_mut(p_idx).into_iter().for_each(|b| {
                let out_elems = b
                    .attrs
                    .output_shape
                    .as_ref()
                    .map_or(4, |s| s.element_count().max(1));
                let key_mode = if b.operand_slots.len() >= 2 {
                    PrngKeyInputMode::SplitKeyWords
                } else {
                    PrngKeyInputMode::ScalarSeed
                };
                b.opcode = TpuOpCode::Threefry2x32Fused;
                b.attrs.prng_fusion = Some(RngDistributionFusionAttr::Philox4x32 {
                    key_mode,
                    output_elems: out_elems,
                });
                report.philox_dags_fused = report.philox_dags_fused.saturating_add(1);
            });
        }

        // 7. Eliminate dead intermediate PRNG bundles and re-number `pc_offset`.
        eliminate_dead_bundles(bundles, output_slots);
        report.bundles_eliminated = orig_len.saturating_sub(bundles.len());
        report
    }

    /// Recognizes rolled 5-iteration `While` Threefry `2x32` loops and their planar `Concatenate` outputs.
    ///
    /// # Arguments
    ///
    /// * `bundles` - Slice of lowered [`TpuInstructionBundle`]s.
    /// * `def_map` - Map from register slot to defining bundle index.
    /// * `out_cores` - Output map from planar output slot to [`ThreefryCoreMatch`].
    pub(super) fn find_rolled_threefry_cores(
        bundles: &[TpuInstructionBundle],
        def_map: &SsaSlotDefUseCsr,
        out_cores: &mut BTreeMap<usize, ThreefryCoreMatch>,
    ) {
        for b in bundles {
            if b.opcode != TpuOpCode::While {
                continue;
            }
            let [
                init_iter_slot,
                _,
                init_x0_slot,
                init_x1_slot,
                k1_slot,
                ks2_slot,
                k0_slot,
                rot0_slot,
                rot1_slot,
            ] = *b.operand_slots.as_slice()
            else {
                continue;
            };
            let [_, _, y0_state, y1_state, _, _, _, _, _] = *b.attrs.while_state_slots.as_slice()
            else {
                continue;
            };
            if const_u32_scalar(bundles, def_map, init_iter_slot) != Some(0)
                || const_u32_vec(bundles, def_map, rot0_slot).as_deref() != Some(&THREEFRY_ROT_EVEN)
                || const_u32_vec(bundles, def_map, rot1_slot).as_deref() != Some(&THREEFRY_ROT_ODD)
                || !while_cond_has_trip_count_five(b)
                || !is_threefry_parity_xor(bundles, def_map, ks2_slot, k0_slot, k1_slot)
            {
                continue;
            }
            let Some(c0_slot) = extract_counter_addend(bundles, def_map, init_x0_slot, k0_slot)
            else {
                continue;
            };
            let Some(c1_slot) = extract_counter_addend(bundles, def_map, init_x1_slot, k1_slot)
            else {
                continue;
            };
            register_planar_consumers(
                bundles, def_map, k0_slot, k1_slot, c0_slot, c1_slot, y0_state, y1_state, true,
                out_cores,
            );
        }
    }

    /// Recognizes unrolled 20-round straight-line Threefry `2x32` DAGs (`0x1BD1_1BDA` parity XOR + 20 `ShiftLeft`/`ShiftRightLogical`/`Or` rotations matching
    ///
    /// `THREEFRY2X32_ROTATIONS`), pairing each `(k0, k1, ks2)` key schedule 1-to-1 with its round-20 `Concatenate(y0, y1)`.
    ///
    /// # Arguments
    ///
    /// * `bundles` - Slice of lowered [`TpuInstructionBundle`]s.
    /// * `def_map` - Map from register slot to defining bundle index.
    /// * `out_cores` - Output map from planar output slot to [`ThreefryCoreMatch`].
    pub(super) fn find_unrolled_threefry_cores(
        bundles: &[TpuInstructionBundle],
        def_map: &SsaSlotDefUseCsr,
        out_cores: &mut BTreeMap<usize, ThreefryCoreMatch>,
    ) {
        let ks2_to_pair = collect_ks2_key_pairs(bundles, def_map);
        if ks2_to_pair.is_empty() {
            return;
        }
        // Record `(bundle_idx, shift_amount)` for every Threefry rotation `ShiftLeft`.
        let mut rot_events: Vec<(usize, u32)> = Vec::new();
        for (idx, b) in bundles.iter().enumerate() {
            if b.opcode == TpuOpCode::ShiftLeft
                && let Some(&sh_slot) = b.operand_slots.get(1)
                && let Some(sh) =
                    const_u32_scalar(bundles, def_map, peel_views(bundles, def_map, sh_slot))
                && THREEFRY2X32_ROTATIONS.contains(&sh)
            {
                rot_events.push((idx, sh));
            }
        }
        if rot_events.len() < 20 {
            return;
        }
        for (cat_idx, cat_b) in bundles.iter().enumerate() {
            if !matches!(cat_b.opcode, TpuOpCode::Concatenate | TpuOpCode::XorBytes)
                || out_cores.contains_key(&cat_b.output_slot)
            {
                continue;
            }
            let [raw_y0, raw_y1] = *cat_b.operand_slots.as_slice() else {
                continue;
            };
            let (y0, y1) = if cat_b.opcode == TpuOpCode::Concatenate {
                (
                    peel_views(bundles, def_map, raw_y0),
                    peel_views(bundles, def_map, raw_y1),
                )
            } else {
                (raw_y0, raw_y1)
            };
            let Some((k0_slot, k1_slot)) =
                match_unrolled_round20_outputs(bundles, def_map, &ks2_to_pair, y0, y1)
            else {
                continue;
            };
            // Verify the 20 rotation `ShiftLeft` bundles preceding `cat_idx` match rounds 0..20.
            let prior_rots: Vec<u32> = rot_events
                .iter()
                .filter(|&&(idx, _)| idx < cat_idx)
                .map(|&(_, sh)| sh)
                .collect();
            let Some(tail20) = prior_rots
                .len()
                .checked_sub(20)
                .and_then(|s| prior_rots.get(s..))
            else {
                continue;
            };
            if !(0..20_usize)
                .all(|r| tail20.get(r).copied() == THREEFRY2X32_ROTATIONS.get(r & 7).copied())
            {
                continue;
            }
            let start_idx = def_map
                .get_def(k0_slot)
                .unwrap_or(0)
                .min(def_map.get_def(k1_slot).unwrap_or(0))
                .min(cat_idx);
            let mut init_c0 = None;
            let mut init_c1 = None;
            for b in bundles.get(start_idx..cat_idx).unwrap_or(&[]) {
                if matches!(b.opcode, TpuOpCode::AddS32 | TpuOpCode::AddF32) {
                    if init_c0.is_none() {
                        init_c0 = extract_counter_addend(bundles, def_map, b.output_slot, k0_slot);
                    }
                    if init_c1.is_none() {
                        init_c1 = extract_counter_addend(bundles, def_map, b.output_slot, k1_slot);
                    }
                }
            }
            if let (Some(c0_slot), Some(c1_slot)) = (init_c0, init_c1) {
                register_planar_consumers(
                    bundles, def_map, k0_slot, k1_slot, c0_slot, c1_slot, y0, y1, false, out_cores,
                );
            }
        }
    }

    /// Finds standalone `RngBitGenerator` or Philox custom-call bundles.
    ///
    /// # Arguments
    ///
    /// * `bundles` - Slice of lowered [`TpuInstructionBundle`]s.
    pub(super) fn find_philox_bundles(bundles: &[TpuInstructionBundle]) -> Vec<usize> {
        bundles
            .iter()
            .enumerate()
            .filter_map(|(idx, b)| {
                let is_philox_cc = b.opcode == TpuOpCode::CustomCall
                    && b.attrs
                        .custom_call_target
                        .to_ascii_lowercase()
                        .contains("philox");
                (b.opcode == TpuOpCode::RngBitGenerator || is_philox_cc).then_some(idx)
            })
            .collect()
    }

    /// Recognizes `jax.random.uniform` IEEE-754 mantissa & affine scaling chains over matched Threefry cores.
    ///
    /// # Arguments
    ///
    /// * `bundles` - Slice of lowered [`TpuInstructionBundle`]s.
    /// * `def_map` - Map from register slot to defining bundle index.
    /// * `cores` - Matched Threefry cores indexed by output slot.
    pub(super) fn find_uniform_epilogues(
        bundles: &[TpuInstructionBundle],
        def_map: &SsaSlotDefUseCsr,
        cores: &BTreeMap<usize, ThreefryCoreMatch>,
    ) -> BTreeMap<usize, UniformCoreMatch> {
        let mut uniforms = BTreeMap::new();
        // Map `u01_slot` (`f32::from_bits((bits >> shift) | 0x3F80_0000) - 1.0`) -> `(core, shift)`.
        let mut u01_map: BTreeMap<usize, (ThreefryCoreMatch, u32)> = BTreeMap::new();
        for b in bundles {
            if b.opcode != TpuOpCode::SubF32 {
                continue;
            }
            let [lhs, rhs] = *b.operand_slots.as_slice() else {
                continue;
            };
            if const_f32_scalar(bundles, def_map, peel_views(bundles, def_map, rhs))
                != Some(1.0_f32)
            {
                continue;
            }
            let bitcast_in = peel_bitcast_and_views(bundles, def_map, lhs);
            let Some(or_b) = def_bundle(bundles, def_map, bitcast_in) else {
                continue;
            };
            if or_b.opcode != TpuOpCode::Or {
                continue;
            }
            let [or0, or1] = *or_b.operand_slots.as_slice() else {
                continue;
            };
            let shr_slot = if const_u32_scalar(bundles, def_map, peel_views(bundles, def_map, or1))
                == Some(F32_ONE_BITS)
            {
                or0
            } else if const_u32_scalar(bundles, def_map, peel_views(bundles, def_map, or0))
                == Some(F32_ONE_BITS)
            {
                or1
            } else {
                continue;
            };
            let Some(shr_b) = def_bundle(bundles, def_map, shr_slot) else {
                continue;
            };
            if shr_b.opcode != TpuOpCode::ShiftRightLogical {
                continue;
            }
            let [bits_slot, shift_slot] = *shr_b.operand_slots.as_slice() else {
                continue;
            };
            let Some(shift) =
                const_u32_scalar(bundles, def_map, peel_views(bundles, def_map, shift_slot))
            else {
                continue;
            };
            if let Some(core) = cores.get(&bits_slot) {
                u01_map.insert(b.output_slot, (core.clone(), shift));
                // Default [0.0, 1.0) uniform if no downstream scale/add overrides it.
                uniforms.insert(
                    b.output_slot,
                    UniformCoreMatch {
                        core: core.clone(),
                        mantissa_shift: shift,
                        const_minval_bits: Some(0.0_f32.to_bits()),
                        const_maxval_bits: Some(1.0_f32.to_bits()),
                        minval_slot: 0,
                        maxval_slot: 0,
                    },
                );
            }
        }
        Self::extend_scaled_uniform_matches(bundles, def_map, &u01_map, &mut uniforms);
        uniforms
    }

    /// Matches affine scaling + clamping `max(minval, u01 * (maxval - minval) + minval)` over `u01_map`.
    ///
    /// # Arguments
    ///
    /// * `bundles` - Slice of lowered [`TpuInstructionBundle`]s.
    /// * `def_map` - Map from register slot to defining bundle index.
    /// * `u01_map` - Base `[0, 1)` uniform outputs indexed by slot.
    /// * `uniforms` - Output map receiving scaled/clamped [`UniformCoreMatch`] entries.
    pub(super) fn extend_scaled_uniform_matches(
        bundles: &[TpuInstructionBundle],
        def_map: &SsaSlotDefUseCsr,
        u01_map: &BTreeMap<usize, (ThreefryCoreMatch, u32)>,
        uniforms: &mut BTreeMap<usize, UniformCoreMatch>,
    ) {
        for b in bundles {
            if b.opcode != TpuOpCode::AddF32 {
                continue;
            }
            let [a0, a1] = *b.operand_slots.as_slice() else {
                continue;
            };
            for (mul_cand, min_bcast_cand) in [(a0, a1), (a1, a0)] {
                let Some(mul_b) = def_bundle(bundles, def_map, mul_cand) else {
                    continue;
                };
                if mul_b.opcode != TpuOpCode::MulF32 {
                    continue;
                }
                let [m0, m1] = *mul_b.operand_slots.as_slice() else {
                    continue;
                };
                let ((core, shift), span_bcast) = if let Some(entry) = u01_map.get(&m0) {
                    (entry, m1)
                } else if let Some(entry) = u01_map.get(&m1) {
                    (entry, m0)
                } else {
                    continue;
                };
                let min_root = peel_views(bundles, def_map, min_bcast_cand);
                let span_slot = peel_views(bundles, def_map, span_bcast);
                let Some(sub_b) = def_bundle(bundles, def_map, span_slot) else {
                    continue;
                };
                if sub_b.opcode != TpuOpCode::SubF32 {
                    continue;
                }
                let [sub_max, sub_min] = *sub_b.operand_slots.as_slice() else {
                    continue;
                };
                let max_root = peel_views(bundles, def_map, sub_max);
                let sub_min_root = peel_views(bundles, def_map, sub_min);
                if sub_min_root != min_root {
                    continue;
                }
                let matched = UniformCoreMatch {
                    core: core.clone(),
                    mantissa_shift: *shift,
                    const_minval_bits: const_f32_scalar(bundles, def_map, min_root)
                        .map(f32::to_bits),
                    const_maxval_bits: const_f32_scalar(bundles, def_map, max_root)
                        .map(f32::to_bits),
                    minval_slot: min_root,
                    maxval_slot: max_root,
                };
                uniforms.insert(b.output_slot, matched.clone());
                // Also match JAX's trailing `maximum(bcast(minval), scaled_add)` via O(1) CSR consumer lookup.
                let out_ssa = SsaValueId(u32::try_from(b.output_slot).unwrap_or(u32::MAX));
                for &clamp_idx in def_map.consumers_of(out_ssa) {
                    if let Some(clamp_b) = bundles.get(clamp_idx as usize)
                        && clamp_b.opcode == TpuOpCode::MaxF32
                        && let [c0, c1] = *clamp_b.operand_slots.as_slice()
                    {
                        let matches_clamp = (c0 == b.output_slot
                            && peel_views(bundles, def_map, c1) == min_root)
                            || (c1 == b.output_slot
                                && peel_views(bundles, def_map, c0) == min_root);
                        if matches_clamp {
                            uniforms.insert(clamp_b.output_slot, matched.clone());
                        }
                    }
                }
            }
        }
    }

    /// Recognizes `jax.random.normal`: `uniform(-0.99999994, 1.0)` -> `ErfInv` -> `MulF32(SQRT_2)`.
    ///
    /// # Arguments
    ///
    /// * `bundles` - Slice of lowered [`TpuInstructionBundle`]s.
    /// * `def_map` - Map from register slot to defining bundle index.
    /// * `uniforms` - Matched [`UniformCoreMatch`] entries indexed by output slot.
    pub(super) fn find_normal_epilogues(
        bundles: &[TpuInstructionBundle],
        def_map: &SsaSlotDefUseCsr,
        uniforms: &BTreeMap<usize, UniformCoreMatch>,
    ) -> Vec<(usize, usize, UniformCoreMatch)> {
        let mut out = Vec::new();
        for (b_idx, b) in bundles.iter().enumerate() {
            if b.opcode != TpuOpCode::MulF32 {
                continue;
            }
            let [op0, op1] = *b.operand_slots.as_slice() else {
                continue;
            };
            for (erfinv_cand, scale_cand) in [(op0, op1), (op1, op0)] {
                let Some(scale_val) =
                    const_f32_scalar(bundles, def_map, peel_views(bundles, def_map, scale_cand))
                else {
                    continue;
                };
                if (scale_val - std::f32::consts::SQRT_2).abs() > 1e-5 {
                    continue;
                }
                let Some(ei_b) = def_bundle(bundles, def_map, erfinv_cand) else {
                    continue;
                };
                let Some(u_slot) = extract_erfinv_input_slot(bundles, def_map, ei_b) else {
                    continue;
                };
                if let Some(u_match) = uniforms.get(&u_slot)
                    && u_match.const_minval_bits == Some(NORMAL_UNIFORM_MIN_BITS)
                    && u_match.const_maxval_bits == Some(F32_ONE_BITS)
                {
                    out.push((b_idx, u_slot, u_match.clone()));
                }
            }
        }
        out
    }

    /// Recognizes `jax.random.randint`: 2-way `threefry_split` -> dual `(hi, lo)` streams ->
    /// `65536 % span` 64-bit modular range reduction + `minval` offset.
    ///
    /// # Arguments
    ///
    /// * `bundles` - Slice of lowered [`TpuInstructionBundle`]s.
    /// * `def_map` - Map from register slot to defining bundle index.
    /// * `cores` - Matched [`ThreefryCoreMatch`] entries indexed by output slot.
    #[allow(clippy::type_complexity)]
    pub(super) fn find_randint_epilogues(
        bundles: &[TpuInstructionBundle],
        def_map: &SsaSlotDefUseCsr,
        cores: &BTreeMap<usize, ThreefryCoreMatch>,
    ) -> Vec<(
        usize,
        ThreefryCoreMatch,
        usize,
        usize,
        (usize, Option<i32>),
        (usize, Option<i32>),
        [usize; 2],
    )> {
        let mut results = Vec::new();
        let has_65536 = bundles
            .iter()
            .any(|b| const_u32_scalar(bundles, def_map, b.output_slot) == Some(65_536));
        if !has_65536 {
            return results;
        }
        for (b_idx, b) in bundles.iter().enumerate() {
            if !matches!(b.opcode, TpuOpCode::AddS32 | TpuOpCode::AddF32) {
                continue;
            }
            let [op0, op1] = *b.operand_slots.as_slice() else {
                continue;
            };
            for (conv_cand, min_bcast_cand) in [(op0, op1), (op1, op0)] {
                let rem_outer_slot = peel_views(bundles, def_map, conv_cand);
                let Some((hi_core, lo_core, span_slot)) =
                    match_dual_stream_mod_reduction(bundles, def_map, cores, rem_outer_slot)
                else {
                    continue;
                };
                let Some(split_core) =
                    match_two_way_split_parent(bundles, def_map, cores, &hi_core, &lo_core)
                else {
                    continue;
                };
                let Some((min_raw_slot, max_raw_slot)) =
                    extract_randint_min_max_slots(bundles, def_map, min_bcast_cand, span_slot)
                else {
                    continue;
                };
                let min_const = const_i32_scalar(bundles, def_map, min_raw_slot);
                let max_const = const_i32_scalar(bundles, def_map, max_raw_slot);
                results.push((
                    b_idx,
                    split_core,
                    hi_core.half_lanes,
                    hi_core.output_elems,
                    (min_raw_slot, min_const),
                    (max_raw_slot, max_const),
                    [hi_core.planar_bundle_idx, lo_core.planar_bundle_idx],
                ));
            }
        }
        results
    }

    /// Rewrites remaining unclaimed Threefry cores into `KeySplit` (when followed by `[K, 2]`
    /// `Convert -> F32` or live-out `[K, 2]` `Reshape`) or `RawBits` fused bundles.
    ///
    /// # Arguments
    ///
    /// * `bundles` - Mutable lowered [`TpuInstructionBundle`] sequence.
    /// * `cores_by_slot` - Map from slot to [`ThreefryCoreMatch`].
    /// * `claimed_cores` - Set of `planar_bundle_idx` already consumed by `Uniform`/`Normal`/`RandInt`.
    /// * `report` - Mutable [`PrngFusionReport`].
    pub(super) fn rewrite_remaining_raw_and_split_cores(
        bundles: &mut [TpuInstructionBundle],
        cores_by_slot: &BTreeMap<usize, ThreefryCoreMatch>,
        claimed_cores: &mut BTreeSet<usize>,
        report: &mut PrngFusionReport,
    ) {
        // Check for `Convert(U32 -> F32)` consuming a `[K, 2]` split core (`prng_key_and_split`).
        let mut split_f32_rewrites: Vec<(usize, ThreefryCoreMatch)> = Vec::new();
        for (idx, b) in bundles.iter().enumerate() {
            if b.opcode == TpuOpCode::Convert
                && b.attrs
                    .output_shape
                    .as_ref()
                    .is_some_and(|s| s.element_type == ElementType::F32)
                && let Some(&src_slot) = b.operand_slots.first()
                && let Some(core) = cores_by_slot.get(&src_slot)
                && !claimed_cores.contains(&core.planar_bundle_idx)
                && core.iota_counters
                && core.output_elems == core.half_lanes * 2
            {
                split_f32_rewrites.push((idx, core.clone()));
            }
        }
        for (conv_idx, core) in split_f32_rewrites {
            claimed_cores.insert(core.planar_bundle_idx);
            record_core_kind(&core, report);
            report.key_splits_fused = report.key_splits_fused.saturating_add(1);
            bundles.get_mut(conv_idx).into_iter().for_each(|b| {
                b.opcode = TpuOpCode::Threefry2x32Fused;
                b.operand_slots.clone_from(&core.key_operands);
                b.attrs.prng_stream_mode = core.stream_mode;
                b.attrs.prng_fusion = Some(RngDistributionFusionAttr::KeySplit {
                    key_mode: core.key_mode,
                    num_keys: core.half_lanes,
                    convert_to_f32: true,
                });
            });
        }

        // Deduplicate unclaimed cores by `planar_bundle_idx` and rewrite each planar bundle directly.
        let mut unique_unclaimed: BTreeMap<usize, ThreefryCoreMatch> = BTreeMap::new();
        for core in cores_by_slot.values() {
            if !claimed_cores.contains(&core.planar_bundle_idx) {
                unique_unclaimed
                    .entry(core.planar_bundle_idx)
                    .or_insert_with(|| core.clone());
            }
        }
        for (planar_idx, core) in unique_unclaimed {
            claimed_cores.insert(planar_idx);
            record_core_kind(&core, report);
            if core.is_interleaved_split && core.iota_counters {
                report.key_splits_fused = report.key_splits_fused.saturating_add(1);
                bundles.get_mut(planar_idx).into_iter().for_each(|b| {
                    b.opcode = TpuOpCode::Threefry2x32Fused;
                    b.operand_slots.clone_from(&core.key_operands);
                    b.attrs.prng_stream_mode = core.stream_mode;
                    b.attrs.prng_fusion = Some(RngDistributionFusionAttr::KeySplit {
                        key_mode: core.key_mode,
                        num_keys: core.half_lanes,
                        convert_to_f32: false,
                    });
                });
            } else {
                bundles.get_mut(planar_idx).into_iter().for_each(|b| {
                    let mut ops = core.key_operands.clone();
                    if !core.iota_counters {
                        ops.push(core.c0_slot);
                        ops.push(core.c1_slot);
                    }
                    b.opcode = TpuOpCode::Threefry2x32Fused;
                    b.operand_slots = ops;
                    b.attrs.prng_stream_mode = core.stream_mode;
                    b.attrs.prng_fusion = Some(RngDistributionFusionAttr::RawBits {
                        key_mode: core.key_mode,
                        half_lanes: core.half_lanes,
                        output_elems: core.output_elems,
                        iota_counters: core.iota_counters,
                    });
                });
            }
        }
    }
}

/// `Threefry2x32` / `Philox4x32-10` bundle pattern matchers, rewriters, and dead-bundle DCE.
///
mod hlo_bundle_fuser;
#[allow(clippy::wildcard_imports, unused_imports)]
use self::hlo_bundle_fuser::*;

/// Unit tests for `Threefry2x32` and `Philox4x32-10` PRNG subgraph fusion.
///
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
