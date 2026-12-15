//! Phase 2 Threefry `2x32` & Philox `4x32-10` PRNG Subgraph Recognition Pass (`PrngBitwiseFusionPass`).
//!
//! Pattern-matches counter-based `Threefry2x32` (both rolled 5-iteration `While` loops and unrolled
//! 20-round straight-line DAGs with the `0x1BD1_1BDA` Skein key-schedule parity XOR and canonical
//! rotations `[[13, 15, 26, 6], [17, 29, 16, 24]]`) and `Philox4x32-10` subgraphs across
//! [`TpuInstructionBundle`] streams, [`AstModule`] trees, and [`HloModuleProto`] computations,
//! fusing downstream `key`/`split`, `uniform`, `normal` (`erf_inv` * `sqrt(2)`), and `randint`
//! distribution epilogues into a single [`TpuOpCode::Threefry2x32Fused`] bundle.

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
const F32_ONE_BITS: u32 = 0x3F80_0000;

/// IEEE-754 `f32` bit pattern of `-0.99999994_f32` (`0xBF7F_FFFF`) used as `normal` uniform `minval`.
const NORMAL_UNIFORM_MIN_BITS: u32 = 0xBF7F_FFFF;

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
struct ThreefryCoreMatch {
    /// Key input encoding (`ScalarSeed`, `PackedKey2xU32`, or `SplitKeyWords`).
    key_mode: PrngKeyInputMode,
    /// Register slot(s) carrying the seed or key words (`1` or `2` slots).
    key_operands: Vec<usize>,
    /// Explicit counter slot `c0` (used when `iota_counters == false`).
    c0_slot: usize,
    /// Explicit counter slot `c1` (used when `iota_counters == false`).
    c1_slot: usize,
    /// Number of `(c0, c1)` pairs `M` (`2 * M` raw words before optional odd-shape tail slice).
    half_lanes: usize,
    /// Valid logical output element count `N` (`2 * M` or `2 * M - 1`).
    output_elems: usize,
    /// True when counters come from `iota(output_elems)` (with optional `[0]` pad for odd `N`).
    iota_counters: bool,
    /// Bundle index producing the planar or `PartitionableXor` `u32` output stream.
    planar_bundle_idx: usize,
    /// True if matched from a rolled `While` loop, false if from an unrolled 20-round DAG.
    is_rolled: bool,
    /// Counter-pair & output-lane combination mode (`PlanarConcat` vs. `PartitionableXor`).
    stream_mode: ThreefryStreamCombineMode,
    /// True when produced by `Concatenate(bcast(y0), bcast(y1), dim=1)` (`_threefry_split`).
    is_interleaved_split: bool,
}

/// Internal matched `jax.random.uniform` descriptor indexed by its `F32` output register slot.
#[derive(Debug, Clone)]
struct UniformCoreMatch {
    /// Underlying matched Threefry `2x32` core.
    core: ThreefryCoreMatch,
    /// Mantissa logical right-shift count (canonical `9` for `f32`).
    mantissa_shift: u32,
    /// Optional compile-time `minval.to_bits()`.
    const_minval_bits: Option<u32>,
    /// Optional compile-time `maxval.to_bits()`.
    const_maxval_bits: Option<u32>,
    /// Runtime `minval` slot (used when `const_minval_bits` or `const_maxval_bits` is `None`).
    minval_slot: usize,
    /// Runtime `maxval` slot (used when `const_minval_bits` or `const_maxval_bits` is `None`).
    maxval_slot: usize,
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
    fn inspect_ast_region(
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
    fn inspect_ast_op(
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
        if let Some(crate::compiler::ast::MlirAttribute::DenseElements(de)) =
            op.attributes.get("value")
        {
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
    fn find_rolled_threefry_cores(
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

    /// Recognizes unrolled 20-round straight-line Threefry `2x32` DAGs (`0x1BD1_1BDA` parity XOR +
    /// 20 `ShiftLeft`/`ShiftRightLogical`/`Or` rotations matching `THREEFRY2X32_ROTATIONS`),
    /// pairing each `(k0, k1, ks2)` key schedule 1-to-1 with its round-20 `Concatenate(y0, y1)`.
    ///
    /// # Arguments
    ///
    /// * `bundles` - Slice of lowered [`TpuInstructionBundle`]s.
    /// * `def_map` - Map from register slot to defining bundle index.
    /// * `out_cores` - Output map from planar output slot to [`ThreefryCoreMatch`].
    fn find_unrolled_threefry_cores(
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
    fn find_philox_bundles(bundles: &[TpuInstructionBundle]) -> Vec<usize> {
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
    fn find_uniform_epilogues(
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
    fn extend_scaled_uniform_matches(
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
    fn find_normal_epilogues(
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
    fn find_randint_epilogues(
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
    fn rewrite_remaining_raw_and_split_cores(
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

/// Builds a flat `O(N)` [`SsaSlotDefUseCsr`] table from defined and consumed register slots.
///
/// # Arguments
///
/// * `bundles` - Slice of [`TpuInstructionBundle`]s.
fn build_slot_def_map(bundles: &[TpuInstructionBundle]) -> SsaSlotDefUseCsr {
    SsaSlotDefUseCsr::from_bundles(bundles)
}

/// Looks up the defining [`TpuInstructionBundle`] for `slot` via `def_map` in `O(1)` time.
///
/// # Arguments
///
/// * `bundles` - Slice of [`TpuInstructionBundle`]s.
/// * `def_map` - Flat [`SsaSlotDefUseCsr`] def-use table.
/// * `slot` - Register slot index to resolve.
fn def_bundle<'a>(
    bundles: &'a [TpuInstructionBundle],
    def_map: &SsaSlotDefUseCsr,
    slot: usize,
) -> Option<&'a TpuInstructionBundle> {
    def_map.get_def(slot).and_then(|idx| bundles.get(idx))
}

/// Decodes a little-endian byte slice into 32-bit unsigned integers.
///
/// # Arguments
///
/// * `raw` - Raw little-endian bytes.
fn decode_le_u32_vec(raw: &[u8]) -> Vec<u32> {
    raw.chunks_exact(4)
        .map(|c| {
            let arr = <[u8; 4]>::try_from(c).unwrap_or([0; 4]);
            u32::from_le_bytes(arr)
        })
        .collect()
}

/// Extracts a `Vec<u32>` constant from `slot` if defined by a [`TpuOpCode::Constant`] bundle.
///
/// # Arguments
///
/// * `bundles` - Slice of [`TpuInstructionBundle`]s.
/// * `def_map` - Slot definition map.
/// * `slot` - Candidate constant slot.
fn const_u32_vec(
    bundles: &[TpuInstructionBundle],
    def_map: &SsaSlotDefUseCsr,
    slot: usize,
) -> Option<Vec<u32>> {
    let b = def_bundle(bundles, def_map, slot)?;
    if b.opcode != TpuOpCode::Constant || !b.attrs.has_constant_payload() {
        return None;
    }
    Some(decode_le_u32_vec(b.attrs.constant_payload()))
}

/// Extracts a uniform scalar `u32` constant from `slot` (supporting both 32-bit and 64-bit integer
/// constant literals) if all lanes match.
///
/// # Arguments
///
/// * `bundles` - Slice of [`TpuInstructionBundle`]s.
/// * `def_map` - Slot definition map.
/// * `slot` - Candidate constant slot.
fn const_u32_scalar(
    bundles: &[TpuInstructionBundle],
    def_map: &SsaSlotDefUseCsr,
    slot: usize,
) -> Option<u32> {
    let b = def_bundle(bundles, def_map, slot)?;
    if b.opcode != TpuOpCode::Constant || !b.attrs.has_constant_payload() {
        return None;
    }
    if b.attrs
        .output_shape
        .as_ref()
        .is_some_and(|s| matches!(s.element_type, ElementType::S64 | ElementType::U64))
    {
        let raw = b.attrs.constant_payload();
        let mut chunks = raw.chunks_exact(8).map(|c| {
            let arr = <[u8; 8]>::try_from(c).unwrap_or([0; 8]);
            u64::from_le_bytes(arr)
        });
        let first = chunks.next()?;
        return chunks
            .all(|v| v == first)
            .then(|| u32::try_from(first).ok())
            .flatten();
    }
    let vals = decode_le_u32_vec(b.attrs.constant_payload());
    let &first = vals.first()?;
    vals.iter().all(|&v| v == first).then_some(first)
}

/// Extracts a uniform scalar `i32` constant from `slot` if all lanes match.
///
/// # Arguments
///
/// * `bundles` - Slice of [`TpuInstructionBundle`]s.
/// * `def_map` - Slot definition map.
/// * `slot` - Candidate constant slot.
fn const_i32_scalar(
    bundles: &[TpuInstructionBundle],
    def_map: &SsaSlotDefUseCsr,
    slot: usize,
) -> Option<i32> {
    #[allow(clippy::cast_possible_wrap)]
    const_u32_scalar(bundles, def_map, slot).map(|u| u as i32)
}

/// Extracts a uniform scalar `f32` constant from `slot` if defined by a constant bundle.
///
/// # Arguments
///
/// * `bundles` - Slice of [`TpuInstructionBundle`]s.
/// * `def_map` - Slot definition map.
/// * `slot` - Candidate constant slot.
fn const_f32_scalar(
    bundles: &[TpuInstructionBundle],
    def_map: &SsaSlotDefUseCsr,
    slot: usize,
) -> Option<f32> {
    const_u32_scalar(bundles, def_map, slot).map(f32::from_bits)
}

/// Peels `Identity`, `Reshape`, `BroadcastInDim`, and same-width integer `Convert` bundles from `slot`.
///
/// # Arguments
///
/// * `bundles` - Slice of [`TpuInstructionBundle`]s.
/// * `def_map` - Slot definition map.
/// * `slot` - Starting register slot.
fn peel_views(
    bundles: &[TpuInstructionBundle],
    def_map: &SsaSlotDefUseCsr,
    mut slot: usize,
) -> usize {
    for _ in 0..16 {
        let Some(b) = def_bundle(bundles, def_map, slot) else {
            break;
        };
        let is_view = matches!(
            b.opcode,
            TpuOpCode::Identity | TpuOpCode::Reshape | TpuOpCode::BroadcastInDim
        ) || (b.opcode == TpuOpCode::Convert && is_same_kind_convert(b));
        if is_view && let Some(&src) = b.operand_slots.first() {
            slot = src;
        } else {
            break;
        }
    }
    slot
}

/// Peels `BitcastConvert` as well as view/reshape ops from `slot`.
///
/// # Arguments
///
/// * `bundles` - Slice of [`TpuInstructionBundle`]s.
/// * `def_map` - Slot definition map.
/// * `slot` - Starting register slot.
fn peel_bitcast_and_views(
    bundles: &[TpuInstructionBundle],
    def_map: &SsaSlotDefUseCsr,
    mut slot: usize,
) -> usize {
    for _ in 0..16 {
        slot = peel_views(bundles, def_map, slot);
        if let Some(b) = def_bundle(bundles, def_map, slot)
            && b.opcode == TpuOpCode::BitcastConvert
            && let Some(&src) = b.operand_slots.first()
        {
            slot = src;
        } else {
            break;
        }
    }
    slot
}

/// Returns `true` when `Convert` preserves integer-to-integer or float-to-float representation.
///
/// # Arguments
///
/// * `bundle` - `Convert` [`TpuInstructionBundle`] to check.
fn is_same_kind_convert(bundle: &TpuInstructionBundle) -> bool {
    let in_et = bundle.attrs.input_shapes.first().map(|s| s.element_type);
    let out_et = bundle.attrs.output_shape.as_ref().map(|s| s.element_type);
    match (in_et, out_et) {
        (Some(i), Some(o)) => i == o || (i.is_integer() && o.is_integer()),
        _ => true,
    }
}

/// Checks whether a `While` bundle's condition region compares the loop induction variable `< 5`.
///
/// # Arguments
///
/// * `while_bundle` - Candidate `While` [`TpuInstructionBundle`].
fn while_cond_has_trip_count_five(while_bundle: &TpuInstructionBundle) -> bool {
    let Some(cond_bundles) = while_bundle.attrs.sub_computations.first() else {
        return false;
    };
    let has_five = cond_bundles.iter().any(|b| {
        b.opcode == TpuOpCode::Constant
            && decode_le_u32_vec(b.attrs.constant_payload())
                .first()
                .copied()
                == Some(5)
    });
    let has_lt = cond_bundles
        .iter()
        .any(|b| b.opcode == TpuOpCode::CompareLt);
    has_five && has_lt
}

/// Verifies `ks2_slot = (k0_slot ^ k1_slot) ^ 0x1BD1_1BDA`.
///
/// # Arguments
///
/// * `bundles` - Slice of [`TpuInstructionBundle`]s.
/// * `def_map` - Slot definition map.
/// * `ks2_slot` - Candidate Skein parity word slot.
/// * `k0_slot` - First key word slot.
/// * `k1_slot` - Second key word slot.
fn is_threefry_parity_xor(
    bundles: &[TpuInstructionBundle],
    def_map: &SsaSlotDefUseCsr,
    ks2_slot: usize,
    k0_slot: usize,
    k1_slot: usize,
) -> bool {
    let Some(outer_b) = def_bundle(bundles, def_map, ks2_slot) else {
        return false;
    };
    let [op0, op1] = *outer_b.operand_slots.as_slice() else {
        return false;
    };
    if outer_b.opcode != TpuOpCode::XorBytes {
        return false;
    }
    let inner_slot = if const_u32_scalar(bundles, def_map, op1) == Some(THREEFRY2X32_PARITY) {
        op0
    } else if const_u32_scalar(bundles, def_map, op0) == Some(THREEFRY2X32_PARITY) {
        op1
    } else {
        return false;
    };
    let Some(inner_b) = def_bundle(bundles, def_map, inner_slot) else {
        return false;
    };
    let [in0, in1] = *inner_b.operand_slots.as_slice() else {
        return false;
    };
    if inner_b.opcode != TpuOpCode::XorBytes {
        return false;
    }
    let i0 = peel_views(bundles, def_map, in0);
    let i1 = peel_views(bundles, def_map, in1);
    let pk0 = peel_views(bundles, def_map, k0_slot);
    let pk1 = peel_views(bundles, def_map, k1_slot);
    (i0 == pk0 && i1 == pk1) || (i0 == pk1 && i1 == pk0)
}

/// Extracts `c_slot` from `init_x = Add(c_slot, bcast(k_slot))`.
///
/// # Arguments
///
/// * `bundles` - Slice of [`TpuInstructionBundle`]s.
/// * `def_map` - Slot definition map.
/// * `add_slot` - Output slot of the initial round-0 key-addition bundle.
/// * `k_slot` - Expected key word slot (`k0` or `k1`).
fn extract_counter_addend(
    bundles: &[TpuInstructionBundle],
    def_map: &SsaSlotDefUseCsr,
    add_slot: usize,
    k_slot: usize,
) -> Option<usize> {
    let b = def_bundle(bundles, def_map, add_slot)?;
    let [op0, op1] = *b.operand_slots.as_slice() else {
        return None;
    };
    if !matches!(b.opcode, TpuOpCode::AddS32 | TpuOpCode::AddF32) {
        return None;
    }
    let pk = peel_views(bundles, def_map, k_slot);
    if peel_views(bundles, def_map, op1) == pk {
        Some(op0)
    } else if peel_views(bundles, def_map, op0) == pk {
        Some(op1)
    } else {
        None
    }
}

/// Resolves `(k0_slot, k1_slot)` back to `ScalarSeed`, `PackedKey2xU32`, or `SplitKeyWords`.
///
/// # Arguments
///
/// * `bundles` - Slice of [`TpuInstructionBundle`]s.
/// * `def_map` - Slot definition map.
/// * `k0_slot` - First 32-bit key word slot.
/// * `k1_slot` - Second 32-bit key word slot.
fn resolve_key_source(
    bundles: &[TpuInstructionBundle],
    def_map: &SsaSlotDefUseCsr,
    k0_slot: usize,
    k1_slot: usize,
) -> (PrngKeyInputMode, Vec<usize>) {
    let s0_slot = peel_views(bundles, def_map, k0_slot);
    let s1_slot = peel_views(bundles, def_map, k1_slot);
    if let (Some(b0), Some(b1)) = (
        def_bundle(bundles, def_map, s0_slot),
        def_bundle(bundles, def_map, s1_slot),
    ) && b0.opcode == TpuOpCode::Slice
        && b1.opcode == TpuOpCode::Slice
        && b0.attrs.slice_starts.as_slice() == [0]
        && b0.attrs.slice_limits.as_slice() == [1]
        && b1.attrs.slice_starts.as_slice() == [1]
        && b1.attrs.slice_limits.as_slice() == [2]
        && let (Some(&src0), Some(&src1)) = (b0.operand_slots.first(), b1.operand_slots.first())
        && src0 == src1
    {
        if let Some(seed_slot) = match_prng_key_from_seed(bundles, def_map, src0) {
            return (PrngKeyInputMode::ScalarSeed, vec![seed_slot]);
        }
        return (PrngKeyInputMode::PackedKey2xU32, vec![src0]);
    }
    (PrngKeyInputMode::SplitKeyWords, vec![s0_slot, s1_slot])
}

/// Recognizes `jax.random.PRNGKey(seed)` (`[(seed >> 32) as u32, (seed & 0xFFFF_FFFF) as u32]`).
///
/// # Arguments
///
/// * `bundles` - Slice of [`TpuInstructionBundle`]s.
/// * `def_map` - Slot definition map.
/// * `key_vec_slot` - Candidate `tensor<2xui32>` slot.
fn match_prng_key_from_seed(
    bundles: &[TpuInstructionBundle],
    def_map: &SsaSlotDefUseCsr,
    key_vec_slot: usize,
) -> Option<usize> {
    let cat_b = def_bundle(bundles, def_map, key_vec_slot)?;
    let [cat0, cat1] = *cat_b.operand_slots.as_slice() else {
        return None;
    };
    if cat_b.opcode != TpuOpCode::Concatenate {
        return None;
    }
    let hi_slot = peel_views(bundles, def_map, cat0);
    let lo_slot = peel_views(bundles, def_map, cat1);
    let hi_b = def_bundle(bundles, def_map, hi_slot)?;
    let [hi0, hi1] = *hi_b.operand_slots.as_slice() else {
        return None;
    };
    if hi_b.opcode != TpuOpCode::ShiftRightLogical {
        return None;
    }
    let seed_hi = peel_views(bundles, def_map, hi0);
    let shift_32 = peel_views(bundles, def_map, hi1);
    if const_u32_scalar(bundles, def_map, shift_32) != Some(32) {
        return None;
    }
    // `lo_slot` is either `And(seed, 0xFFFF_FFFF)` or `seed` directly after `Convert`.
    let seed_lo = if let Some(lo_b) = def_bundle(bundles, def_map, lo_slot)
        && lo_b.opcode == TpuOpCode::And
        && let [and0, and1] = *lo_b.operand_slots.as_slice()
    {
        let a0 = peel_views(bundles, def_map, and0);
        let a1 = peel_views(bundles, def_map, and1);
        if const_u32_scalar(bundles, def_map, a1) == Some(u32::MAX) {
            a0
        } else if const_u32_scalar(bundles, def_map, a0) == Some(u32::MAX) {
            a1
        } else {
            return None;
        }
    } else {
        lo_slot
    };
    (seed_hi == seed_lo).then_some(seed_hi)
}

/// Resolves the input `uniform` slot feeding either a primitive [`TpuOpCode::ErfInv`] bundle or
/// JAX `0.12+`'s inlined rational-polynomial `erf_inv` (`Select(_, NaN, Select(_, Mul(u, +Inf), _))`).
///
/// # Arguments
///
/// * `bundles` - Slice of [`TpuInstructionBundle`]s.
/// * `def_map` - Slot definition map.
/// * `ei_b` - Candidate `ErfInv` or outer `Select` [`TpuInstructionBundle`].
fn extract_erfinv_input_slot(
    bundles: &[TpuInstructionBundle],
    def_map: &SsaSlotDefUseCsr,
    ei_b: &TpuInstructionBundle,
) -> Option<usize> {
    const F32_POS_INF_BITS: u32 = 0x7F80_0000;
    if ei_b.opcode == TpuOpCode::ErfInv {
        return ei_b.operand_slots.first().copied();
    }
    if ei_b.opcode != TpuOpCode::Select {
        return None;
    }
    let [_, nan_cand, inner_sel] = *ei_b.operand_slots.as_slice() else {
        return None;
    };
    if !const_f32_scalar(bundles, def_map, peel_views(bundles, def_map, nan_cand))
        .is_some_and(f32::is_nan)
    {
        return None;
    }
    let sel2 = def_bundle(bundles, def_map, inner_sel)?;
    let [_, mul_inf_slot, _] = *sel2.operand_slots.as_slice() else {
        return None;
    };
    if sel2.opcode != TpuOpCode::Select {
        return None;
    }
    let mul_b = def_bundle(bundles, def_map, mul_inf_slot)?;
    let [m0, m1] = *mul_b.operand_slots.as_slice() else {
        return None;
    };
    if mul_b.opcode != TpuOpCode::MulF32 {
        return None;
    }
    if const_u32_scalar(bundles, def_map, peel_views(bundles, def_map, m1))
        == Some(F32_POS_INF_BITS)
    {
        Some(m0)
    } else if const_u32_scalar(bundles, def_map, peel_views(bundles, def_map, m0))
        == Some(F32_POS_INF_BITS)
    {
        Some(m1)
    } else {
        None
    }
}

/// Peels views and optional `Mul(1, x)` / `Mul(x, 1)` wrappers back to an [`TpuOpCode::Iota`] bundle,
/// returning `(iota_output_slot, element_count)`.
///
/// # Arguments
///
/// * `bundles` - Slice of [`TpuInstructionBundle`]s.
/// * `def_map` - Slot definition map.
/// * `slot` - Candidate `Iota` or `1 * Iota` register slot.
fn peel_mul_one_iota(
    bundles: &[TpuInstructionBundle],
    def_map: &SsaSlotDefUseCsr,
    slot: usize,
) -> Option<(usize, usize)> {
    let mut cur = peel_views(bundles, def_map, slot);
    if let Some(mb) = def_bundle(bundles, def_map, cur)
        && mb.opcode == TpuOpCode::MulF32
        && let [m0, m1] = *mb.operand_slots.as_slice()
    {
        if const_u32_scalar(bundles, def_map, peel_views(bundles, def_map, m0)) == Some(1) {
            cur = peel_views(bundles, def_map, m1);
        } else if const_u32_scalar(bundles, def_map, peel_views(bundles, def_map, m1)) == Some(1) {
            cur = peel_views(bundles, def_map, m0);
        }
    }
    let ib = def_bundle(bundles, def_map, cur)?;
    if ib.opcode != TpuOpCode::Iota {
        return None;
    }
    let elems = ib
        .attrs
        .output_shape
        .as_ref()
        .map_or(1, |s| s.element_count().max(1));
    Some((ib.output_slot, elems))
}

/// Checks if `(c0_slot, c1_slot)` form JAX `0.12+`'s `jax_threefry_partitionable` 64-bit counter pair
/// `c0 = Convert((1 * iota_u64) >> 32)`, `c1 = Convert(1 * iota_u64)`.
///
/// # Arguments
///
/// * `bundles` - Slice of [`TpuInstructionBundle`]s.
/// * `def_map` - Slot definition map.
/// * `c0_slot` - High 32-bit counter vector slot.
/// * `c1_slot` - Low 32-bit counter vector slot.
fn recognize_iota_partitionable_counters(
    bundles: &[TpuInstructionBundle],
    def_map: &SsaSlotDefUseCsr,
    c0_slot: usize,
    c1_slot: usize,
) -> Option<usize> {
    let p0 = peel_views(bundles, def_map, c0_slot);
    let p1 = peel_views(bundles, def_map, c1_slot);
    let (iota1, elems) = peel_mul_one_iota(bundles, def_map, p1)?;
    let shr_b = def_bundle(bundles, def_map, p0)?;
    let [base0, sh0] = *shr_b.operand_slots.as_slice() else {
        return None;
    };
    if shr_b.opcode != TpuOpCode::ShiftRightLogical
        || const_u32_scalar(bundles, def_map, peel_views(bundles, def_map, sh0)) != Some(32)
    {
        return None;
    }
    let (iota0, _) = peel_mul_one_iota(bundles, def_map, base0)?;
    (iota0 == iota1).then_some(elems)
}

/// Checks if `(c0_slot, c1_slot)` are planar halves `[0..M]` and `[M..2*M]` of `iota(N)`
/// (including JAX's odd-length `concatenate(iota(2*M - 1), [0])` padding).
///
/// # Arguments
///
/// * `bundles` - Slice of [`TpuInstructionBundle`]s.
/// * `def_map` - Slot definition map.
/// * `c0_slot` - First counter vector slot.
/// * `c1_slot` - Second counter vector slot.
fn recognize_iota_planar_counters(
    bundles: &[TpuInstructionBundle],
    def_map: &SsaSlotDefUseCsr,
    c0_slot: usize,
    c1_slot: usize,
) -> Option<(usize, usize)> {
    let b0 = def_bundle(bundles, def_map, c0_slot)?;
    let b1 = def_bundle(bundles, def_map, c1_slot)?;
    if b0.opcode != TpuOpCode::Slice || b1.opcode != TpuOpCode::Slice {
        return None;
    }
    let &src0 = b0.operand_slots.first()?;
    let &src1 = b1.operand_slots.first()?;
    if src0 != src1 {
        return None;
    }
    let &m = b0.attrs.slice_limits.first()?;
    if m == 0
        || b0.attrs.slice_starts.as_slice() != [0]
        || b1.attrs.slice_starts.as_slice() != [m]
        || b1.attrs.slice_limits.as_slice() != [m * 2]
    {
        return None;
    }
    let src_b = def_bundle(bundles, def_map, src0)?;
    if src_b.opcode == TpuOpCode::Iota {
        return Some((m, m * 2));
    }
    if src_b.opcode == TpuOpCode::Concatenate
        && let [iota_s, pad_s] = *src_b.operand_slots.as_slice()
        && def_bundle(bundles, def_map, iota_s).is_some_and(|ib| ib.opcode == TpuOpCode::Iota)
        && const_u32_scalar(bundles, def_map, pad_s) == Some(0)
    {
        return Some((m, m * 2 - 1));
    }
    None
}

/// Collects `ks2_slot -> (cand_a, cand_b)` key-schedule parity pairs across `bundles`.
///
/// # Arguments
///
/// * `bundles` - Slice of [`TpuInstructionBundle`]s.
/// * `def_map` - Slot definition map.
fn collect_ks2_key_pairs(
    bundles: &[TpuInstructionBundle],
    def_map: &SsaSlotDefUseCsr,
) -> BTreeMap<usize, (usize, usize)> {
    let mut ks2_to_pair = BTreeMap::new();
    for b in bundles {
        if b.opcode == TpuOpCode::XorBytes
            && let [lhs, rhs] = *b.operand_slots.as_slice()
        {
            let inner_opt = if const_u32_scalar(bundles, def_map, peel_views(bundles, def_map, rhs))
                == Some(THREEFRY2X32_PARITY)
            {
                Some(lhs)
            } else if const_u32_scalar(bundles, def_map, peel_views(bundles, def_map, lhs))
                == Some(THREEFRY2X32_PARITY)
            {
                Some(rhs)
            } else {
                None
            };
            if let Some(inner_xor) = inner_opt
                && let Some(ix_b) = def_bundle(bundles, def_map, inner_xor)
                && ix_b.opcode == TpuOpCode::XorBytes
                && let [ka, kb] = *ix_b.operand_slots.as_slice()
            {
                ks2_to_pair.insert(b.output_slot, (ka, kb));
            }
        }
    }
    ks2_to_pair
}

/// Verifies that `(y0_slot, y1_slot)` match the round-20 Threefry key injection
/// `y0 = x0_r20 + bcast(ks2_slot)` and `y1 = (x1_r20 + bcast(k0_slot)) + bcast(5)`, returning
/// the disambiguated `(k0_slot, k1_slot)` pair.
///
/// # Arguments
///
/// * `bundles` - Slice of [`TpuInstructionBundle`]s.
/// * `def_map` - Slot definition map.
/// * `ks2_to_pair` - Map from `ks2_slot` to unordered `(ka, kb)` key word slots.
/// * `y0_slot` - First half operand of `Concatenate(y0, y1)`.
/// * `y1_slot` - Second half operand of `Concatenate(y0, y1)`.
fn match_unrolled_round20_outputs(
    bundles: &[TpuInstructionBundle],
    def_map: &SsaSlotDefUseCsr,
    ks2_to_pair: &BTreeMap<usize, (usize, usize)>,
    y0_slot: usize,
    y1_slot: usize,
) -> Option<(usize, usize)> {
    let y0_b = def_bundle(bundles, def_map, y0_slot)?;
    let [y0_0, y0_1] = *y0_b.operand_slots.as_slice() else {
        return None;
    };
    if !matches!(y0_b.opcode, TpuOpCode::AddS32 | TpuOpCode::AddF32) {
        return None;
    }
    let y0_a = peel_views(bundles, def_map, y0_0);
    let y0_c = peel_views(bundles, def_map, y0_1);
    let &(cand_a, cand_b) = ks2_to_pair.get(&y0_a).or_else(|| ks2_to_pair.get(&y0_c))?;

    let y1_b = def_bundle(bundles, def_map, y1_slot)?;
    let [op0, op1] = *y1_b.operand_slots.as_slice() else {
        return None;
    };
    if !matches!(y1_b.opcode, TpuOpCode::AddS32 | TpuOpCode::AddF32) {
        return None;
    }
    let inner_add =
        if const_u32_scalar(bundles, def_map, peel_views(bundles, def_map, op1)) == Some(5) {
            op0
        } else if const_u32_scalar(bundles, def_map, peel_views(bundles, def_map, op0)) == Some(5) {
            op1
        } else {
            return None;
        };
    if extract_counter_addend(bundles, def_map, inner_add, cand_a).is_some() {
        Some((cand_a, cand_b))
    } else if extract_counter_addend(bundles, def_map, inner_add, cand_b).is_some() {
        Some((cand_b, cand_a))
    } else {
        None
    }
}

/// Registers planar `Concatenate(y0, y1)` (and optional odd-shape tail `Slice [0:N]`) consumers of a Threefry core.
///
/// # Arguments
///
/// * `bundles` - Slice of [`TpuInstructionBundle`]s.
/// * `def_map` - Slot definition map.
/// * `k0_slot` - First key word slot.
/// * `k1_slot` - Second key word slot.
/// * `c0_slot` - First counter slot.
/// * `c1_slot` - Second counter slot.
/// * `y0_slot` - First Threefry output half slot.
/// * `y1_slot` - Second Threefry output half slot.
/// * `is_rolled` - True when matched from a rolled `While` loop.
/// * `out_cores` - Destination map of matched cores.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn register_planar_consumers(
    bundles: &[TpuInstructionBundle],
    def_map: &SsaSlotDefUseCsr,
    k0_slot: usize,
    k1_slot: usize,
    c0_slot: usize,
    c1_slot: usize,
    y0_slot: usize,
    y1_slot: usize,
    is_rolled: bool,
    out_cores: &mut BTreeMap<usize, ThreefryCoreMatch>,
) {
    let (key_mode, key_operands) = resolve_key_source(bundles, def_map, k0_slot, k1_slot);
    let iota_info = recognize_iota_planar_counters(bundles, def_map, c0_slot, c1_slot);
    let part_iota = recognize_iota_partitionable_counters(bundles, def_map, c0_slot, c1_slot);
    let y0_ssa = SsaValueId(u32::try_from(y0_slot).unwrap_or(u32::MAX));
    let mut candidate_indices: Vec<usize> = Vec::new();
    for &c_u32 in def_map.consumers_of(y0_ssa) {
        let c_idx = c_u32 as usize;
        candidate_indices.push(c_idx);
        if let Some(vb) = bundles.get(c_idx)
            && matches!(vb.opcode, TpuOpCode::BroadcastInDim | TpuOpCode::Reshape)
        {
            let v_ssa = SsaValueId(u32::try_from(vb.output_slot).unwrap_or(u32::MAX));
            for &sub_u32 in def_map.consumers_of(v_ssa) {
                candidate_indices.push(sub_u32 as usize);
            }
        }
    }
    for cat_idx in candidate_indices {
        let Some(cat_b) = bundles.get(cat_idx) else {
            continue;
        };
        if cat_b.opcode == TpuOpCode::XorBytes
            && (cat_b.operand_slots.as_slice() == [y0_slot, y1_slot]
                || cat_b.operand_slots.as_slice() == [y1_slot, y0_slot])
        {
            let xor_elems = cat_b
                .attrs
                .output_shape
                .as_ref()
                .map_or(1, |s| s.element_count().max(1));
            let (half_lanes, valid_elems, iota_counters) =
                part_iota.map_or((xor_elems, xor_elems, false), |n| (n, n, true));
            out_cores.insert(
                cat_b.output_slot,
                ThreefryCoreMatch {
                    key_mode,
                    key_operands: key_operands.clone(),
                    c0_slot,
                    c1_slot,
                    half_lanes,
                    output_elems: valid_elems,
                    iota_counters,
                    planar_bundle_idx: cat_idx,
                    is_rolled,
                    stream_mode: ThreefryStreamCombineMode::PartitionableXor,
                    is_interleaved_split: false,
                },
            );
            continue;
        }
        if cat_b.opcode == TpuOpCode::Concatenate
            && cat_b.attrs.concat_dim == 1
            && let [op0, op1] = *cat_b.operand_slots.as_slice()
            && peel_views(bundles, def_map, op0) == y0_slot
            && peel_views(bundles, def_map, op1) == y1_slot
        {
            let cat_elems = cat_b
                .attrs
                .output_shape
                .as_ref()
                .map_or(2, |s| s.element_count().max(2));
            let (half_lanes, valid_elems, iota_counters) =
                part_iota.map_or((cat_elems / 2, cat_elems, false), |k| (k, k * 2, true));
            out_cores.insert(
                cat_b.output_slot,
                ThreefryCoreMatch {
                    key_mode,
                    key_operands: key_operands.clone(),
                    c0_slot,
                    c1_slot,
                    half_lanes,
                    output_elems: valid_elems,
                    iota_counters,
                    planar_bundle_idx: cat_idx,
                    is_rolled,
                    stream_mode: ThreefryStreamCombineMode::PartitionableXor,
                    is_interleaved_split: true,
                },
            );
            continue;
        }
        if cat_b.opcode != TpuOpCode::Concatenate
            || cat_b.operand_slots.as_slice() != [y0_slot, y1_slot]
        {
            continue;
        }
        let cat_elems = cat_b
            .attrs
            .output_shape
            .as_ref()
            .map_or(2, |s| s.element_count().max(2));
        let (half_lanes, valid_elems, iota_counters) = iota_info
            .map_or((cat_elems / 2, cat_elems, false), |(m, valid)| {
                (m, valid, true)
            });
        let base_core = ThreefryCoreMatch {
            key_mode,
            key_operands: key_operands.clone(),
            c0_slot,
            c1_slot,
            half_lanes,
            output_elems: cat_elems,
            iota_counters,
            planar_bundle_idx: cat_idx,
            is_rolled,
            stream_mode: ThreefryStreamCombineMode::PlanarConcat,
            is_interleaved_split: false,
        };
        out_cores.insert(cat_b.output_slot, base_core.clone());

        // If JAX emitted an odd-shape tail slice `Slice [0:valid_elems](cat)`, register it via O(1) CSR lookup.
        if iota_counters && valid_elems < cat_elems {
            let cat_ssa = SsaValueId(u32::try_from(cat_b.output_slot).unwrap_or(u32::MAX));
            for &sl_u32 in def_map.consumers_of(cat_ssa) {
                let sl_idx = sl_u32 as usize;
                if let Some(sl_b) = bundles.get(sl_idx)
                    && sl_b.opcode == TpuOpCode::Slice
                    && sl_b.operand_slots.as_slice() == [cat_b.output_slot]
                    && sl_b.attrs.slice_starts.as_slice() == [0]
                    && sl_b.attrs.slice_limits.as_slice() == [valid_elems]
                {
                    let mut sliced_core = base_core.clone();
                    sliced_core.output_elems = valid_elems;
                    sliced_core.planar_bundle_idx = sl_idx;
                    out_cores.insert(sl_b.output_slot, sliced_core);
                }
            }
        }
    }
}

/// Propagates [`ThreefryCoreMatch`] entries across pure `Reshape` / `Identity` view bundles.
///
/// # Arguments
///
/// * `bundles` - Slice of [`TpuInstructionBundle`]s.
/// * `cores` - Mutable map from slot to [`ThreefryCoreMatch`].
fn propagate_view_aliases(
    bundles: &[TpuInstructionBundle],
    cores: &mut BTreeMap<usize, ThreefryCoreMatch>,
) {
    for b in bundles {
        if matches!(b.opcode, TpuOpCode::Reshape | TpuOpCode::Identity)
            && let Some(&src) = b.operand_slots.first()
            && let Some(existing) = cores.get(&src).cloned()
        {
            cores.insert(b.output_slot, existing);
        }
    }
}

/// Propagates [`UniformCoreMatch`] entries across pure `Reshape` / `Identity` view bundles.
///
/// # Arguments
///
/// * `bundles` - Slice of [`TpuInstructionBundle`]s.
/// * `uniforms` - Mutable map from slot to [`UniformCoreMatch`].
fn propagate_uniform_view_aliases(
    bundles: &[TpuInstructionBundle],
    uniforms: &mut BTreeMap<usize, UniformCoreMatch>,
) {
    for b in bundles {
        if matches!(b.opcode, TpuOpCode::Reshape | TpuOpCode::Identity)
            && let Some(&src) = b.operand_slots.first()
            && let Some(existing) = uniforms.get(&src).cloned()
        {
            uniforms.insert(b.output_slot, existing);
        }
    }
}

/// Matches `((hi_bits % span) * rem65536_sq + (lo_bits % span)) % span` in `jax.random.randint`.
///
/// # Arguments
///
/// * `bundles` - Slice of [`TpuInstructionBundle`]s.
/// * `def_map` - Slot definition map.
/// * `cores` - Matched [`ThreefryCoreMatch`] entries indexed by output slot.
/// * `rem_outer_slot` - Candidate outer `Rem` register slot.
fn match_dual_stream_mod_reduction(
    bundles: &[TpuInstructionBundle],
    def_map: &SsaSlotDefUseCsr,
    cores: &BTreeMap<usize, ThreefryCoreMatch>,
    rem_outer_slot: usize,
) -> Option<(ThreefryCoreMatch, ThreefryCoreMatch, usize)> {
    let rem_b = def_bundle(bundles, def_map, rem_outer_slot)?;
    let [add_slot, span_bcast_slot] = *rem_b.operand_slots.as_slice() else {
        return None;
    };
    if rem_b.opcode != TpuOpCode::Rem {
        return None;
    }
    let span_slot = peel_views(bundles, def_map, span_bcast_slot);

    let add_b = def_bundle(bundles, def_map, add_slot)?;
    let [a0, a1] = *add_b.operand_slots.as_slice() else {
        return None;
    };
    if !matches!(add_b.opcode, TpuOpCode::AddS32 | TpuOpCode::AddF32) {
        return None;
    }
    for (mul_cand, lo_rem_cand) in [(a0, a1), (a1, a0)] {
        let Some(mul_b) = def_bundle(bundles, def_map, mul_cand) else {
            continue;
        };
        let [m0, m1] = *mul_b.operand_slots.as_slice() else {
            continue;
        };
        if mul_b.opcode != TpuOpCode::MulF32 {
            continue;
        }
        let Some(lo_rem_b) = def_bundle(bundles, def_map, lo_rem_cand) else {
            continue;
        };
        let [lo_bits_slot, _] = *lo_rem_b.operand_slots.as_slice() else {
            continue;
        };
        if lo_rem_b.opcode != TpuOpCode::Rem {
            continue;
        }
        let Some(lo_core) = cores.get(&lo_bits_slot) else {
            continue;
        };
        for hi_rem_cand in [m0, m1] {
            if let Some(hi_rem_b) = def_bundle(bundles, def_map, hi_rem_cand)
                && hi_rem_b.opcode == TpuOpCode::Rem
                && let Some(&hi_bits_slot) = hi_rem_b.operand_slots.first()
                && let Some(hi_core) = cores.get(&hi_bits_slot)
                && hi_core.iota_counters
                && lo_core.iota_counters
                && hi_core.output_elems == lo_core.output_elems
            {
                return Some((hi_core.clone(), lo_core.clone(), span_slot));
            }
        }
    }
    None
}

/// Verifies `hi_core` and `lo_core` keys are `Slice [0:1, 0:2]` and `Slice [1:2, 0:2]` of a 2-key `split` core.
///
/// # Arguments
///
/// * `bundles` - Slice of [`TpuInstructionBundle`]s.
/// * `def_map` - Slot definition map.
/// * `cores` - Matched [`ThreefryCoreMatch`] entries.
/// * `hi_core` - High-32-bit stream Threefry core.
/// * `lo_core` - Low-32-bit stream Threefry core.
fn match_two_way_split_parent(
    bundles: &[TpuInstructionBundle],
    def_map: &SsaSlotDefUseCsr,
    cores: &BTreeMap<usize, ThreefryCoreMatch>,
    hi_core: &ThreefryCoreMatch,
    lo_core: &ThreefryCoreMatch,
) -> Option<ThreefryCoreMatch> {
    if hi_core.key_mode != PrngKeyInputMode::PackedKey2xU32
        || lo_core.key_mode != PrngKeyInputMode::PackedKey2xU32
    {
        return None;
    }
    let hi_k = peel_views(bundles, def_map, *hi_core.key_operands.first()?);
    let lo_k = peel_views(bundles, def_map, *lo_core.key_operands.first()?);
    let hi_sl = def_bundle(bundles, def_map, hi_k)?;
    let lo_sl = def_bundle(bundles, def_map, lo_k)?;
    if hi_sl.opcode != TpuOpCode::Slice || lo_sl.opcode != TpuOpCode::Slice {
        return None;
    }
    if hi_sl.attrs.slice_starts.first().copied() != Some(0)
        || lo_sl.attrs.slice_starts.first().copied() != Some(1)
    {
        return None;
    }
    let hi_parent = *hi_sl.operand_slots.first()?;
    let lo_parent = *lo_sl.operand_slots.first()?;
    if hi_parent != lo_parent {
        return None;
    }
    let split_core = cores.get(&hi_parent)?.clone();
    (split_core.iota_counters
        && split_core.half_lanes == 2
        && hi_core.stream_mode == split_core.stream_mode
        && lo_core.stream_mode == split_core.stream_mode)
        .then_some(split_core)
}

/// Peels `clip(x, i32::MIN, i32::MAX)` and broadcast/convert views back to the original `i32` bound slot.
///
/// # Arguments
///
/// * `bundles` - Slice of [`TpuInstructionBundle`]s.
/// * `def_map` - Slot definition map.
/// * `slot` - Clipped/broadcasted `i32` bound slot.
fn peel_i32_clip(
    bundles: &[TpuInstructionBundle],
    def_map: &SsaSlotDefUseCsr,
    mut slot: usize,
) -> usize {
    for _ in 0..8 {
        slot = peel_views(bundles, def_map, slot);
        let Some(b) = def_bundle(bundles, def_map, slot) else {
            break;
        };
        if b.opcode == TpuOpCode::MinF32
            && let [a0, a1] = *b.operand_slots.as_slice()
        {
            if const_i32_scalar(bundles, def_map, peel_views(bundles, def_map, a0))
                == Some(i32::MAX)
            {
                slot = a1;
                continue;
            }
            if const_i32_scalar(bundles, def_map, peel_views(bundles, def_map, a1))
                == Some(i32::MAX)
            {
                slot = a0;
                continue;
            }
        }
        if b.opcode == TpuOpCode::MaxF32
            && let [a0, a1] = *b.operand_slots.as_slice()
        {
            if const_i32_scalar(bundles, def_map, peel_views(bundles, def_map, a0))
                == Some(i32::MIN)
            {
                slot = a1;
                continue;
            }
            if const_i32_scalar(bundles, def_map, peel_views(bundles, def_map, a1))
                == Some(i32::MIN)
            {
                slot = a0;
                continue;
            }
        }
        break;
    }
    peel_views(bundles, def_map, slot)
}

/// Extracts `(minval_slot, maxval_slot)` from `randint`'s `min_bcast_cand` and `span_slot` (`Select` tree over `hi - lo`).
///
/// # Arguments
///
/// * `bundles` - Slice of [`TpuInstructionBundle`]s.
/// * `def_map` - Slot definition map.
/// * `min_bcast_cand` - Broadcasted `lo` slot added at the end of `randint`.
/// * `span_slot` - `Select` slot computing `span = max(1, hi - lo)`.
fn extract_randint_min_max_slots(
    bundles: &[TpuInstructionBundle],
    def_map: &SsaSlotDefUseCsr,
    min_bcast_cand: usize,
    span_slot: usize,
) -> Option<(usize, usize)> {
    let min_raw = peel_i32_clip(bundles, def_map, min_bcast_cand);
    // Walk up `Select` / `Convert` from `span_slot` to find `SubF32(hi_clipped, lo_clipped)`.
    let mut frontier = vec![span_slot];
    let mut visited = BTreeSet::new();
    while let Some(cur) = frontier.pop() {
        let peeled = peel_views(bundles, def_map, cur);
        if !visited.insert(peeled) {
            continue;
        }
        let Some(b) = def_bundle(bundles, def_map, peeled) else {
            continue;
        };
        if b.opcode == TpuOpCode::SubF32
            && let [sub0, sub1] = *b.operand_slots.as_slice()
        {
            let hi_cand = peel_i32_clip(bundles, def_map, sub0);
            let lo_cand = peel_i32_clip(bundles, def_map, sub1);
            if lo_cand == min_raw {
                return Some((min_raw, hi_cand));
            }
        }
        if matches!(
            b.opcode,
            TpuOpCode::Select | TpuOpCode::AddS32 | TpuOpCode::AddF32
        ) {
            for &op in &b.operand_slots {
                frontier.push(op);
            }
        }
    }
    None
}

/// Increments rolled vs. unrolled Threefry counter in `report`.
///
/// # Arguments
///
/// * `core` - Matched [`ThreefryCoreMatch`].
/// * `report` - Mutable [`PrngFusionReport`].
const fn record_core_kind(core: &ThreefryCoreMatch, report: &mut PrngFusionReport) {
    if core.is_rolled {
        report.threefry_rolled_loops_fused = report.threefry_rolled_loops_fused.saturating_add(1);
    } else {
        report.threefry_unrolled_dags_fused = report.threefry_unrolled_dags_fused.saturating_add(1);
    }
}

/// Rewrites `bundles[target_idx]` in place into a fused `NormalF32` bundle.
///
/// # Arguments
///
/// * `bundles` - Mutable [`TpuInstructionBundle`] slice.
/// * `target_idx` - Terminal bundle index (`MulF32(SQRT_2, ErfInv)`).
/// * `core` - Underlying [`ThreefryCoreMatch`].
fn rewrite_bundle_to_normal(
    bundles: &mut [TpuInstructionBundle],
    target_idx: usize,
    core: &ThreefryCoreMatch,
) {
    bundles.get_mut(target_idx).into_iter().for_each(|b| {
        let mut ops = core.key_operands.clone();
        if !core.iota_counters {
            ops.push(core.c0_slot);
            ops.push(core.c1_slot);
        }
        b.opcode = TpuOpCode::Threefry2x32Fused;
        b.operand_slots = ops;
        b.attrs = InstructionAttrs {
            output_shape: b.attrs.output_shape.clone(),
            sharding_spec: b.attrs.sharding_spec.clone(),
            prng_stream_mode: core.stream_mode,
            prng_fusion: Some(RngDistributionFusionAttr::NormalF32 {
                key_mode: core.key_mode,
                half_lanes: core.half_lanes,
                output_elems: core.output_elems,
                iota_counters: core.iota_counters,
            }),
            ..InstructionAttrs::default()
        };
    });
}

/// Rewrites `bundles[target_idx]` in place into a fused `UniformF32` bundle.
///
/// # Arguments
///
/// * `bundles` - Mutable [`TpuInstructionBundle`] slice.
/// * `target_idx` - Terminal uniform bundle index.
/// * `u_match` - Matched [`UniformCoreMatch`].
fn rewrite_bundle_to_uniform(
    bundles: &mut [TpuInstructionBundle],
    target_idx: usize,
    u_match: &UniformCoreMatch,
) {
    bundles.get_mut(target_idx).into_iter().for_each(|b| {
        let mut ops = u_match.core.key_operands.clone();
        if !u_match.core.iota_counters {
            ops.push(u_match.core.c0_slot);
            ops.push(u_match.core.c1_slot);
        }
        if u_match.const_minval_bits.is_none() || u_match.const_maxval_bits.is_none() {
            ops.push(u_match.minval_slot);
            ops.push(u_match.maxval_slot);
        }
        b.opcode = TpuOpCode::Threefry2x32Fused;
        b.operand_slots = ops;
        b.attrs = InstructionAttrs {
            output_shape: b.attrs.output_shape.clone(),
            sharding_spec: b.attrs.sharding_spec.clone(),
            prng_stream_mode: u_match.core.stream_mode,
            prng_fusion: Some(RngDistributionFusionAttr::UniformF32 {
                key_mode: u_match.core.key_mode,
                half_lanes: u_match.core.half_lanes,
                output_elems: u_match.core.output_elems,
                iota_counters: u_match.core.iota_counters,
                mantissa_shift: u_match.mantissa_shift,
                const_minval_bits: u_match.const_minval_bits,
                const_maxval_bits: u_match.const_maxval_bits,
            }),
            ..InstructionAttrs::default()
        };
    });
}

/// Rewrites `bundles[target_idx]` in place into a fused `RandIntI32` bundle.
///
/// # Arguments
///
/// * `bundles` - Mutable [`TpuInstructionBundle`] slice.
/// * `target_idx` - Terminal `randint` bundle index.
/// * `split_core` - Root 2-way split [`ThreefryCoreMatch`].
/// * `stream_half_lanes` - Number of `(c0, c1)` pairs per `hi`/`lo` stream.
/// * `output_elems` - Final `S32` output element count.
/// * `min_info` - `(minval_slot, const_minval)`.
/// * `max_info` - `(maxval_slot, const_maxval)`.
fn rewrite_bundle_to_randint(
    bundles: &mut [TpuInstructionBundle],
    target_idx: usize,
    split_core: &ThreefryCoreMatch,
    stream_half_lanes: usize,
    output_elems: usize,
    min_info: (usize, Option<i32>),
    max_info: (usize, Option<i32>),
) {
    bundles.get_mut(target_idx).into_iter().for_each(|b| {
        let mut ops = split_core.key_operands.clone();
        if min_info.1.is_none() || max_info.1.is_none() {
            ops.push(min_info.0);
            ops.push(max_info.0);
        }
        b.opcode = TpuOpCode::Threefry2x32Fused;
        b.operand_slots = ops;
        b.attrs = InstructionAttrs {
            output_shape: b.attrs.output_shape.clone(),
            sharding_spec: b.attrs.sharding_spec.clone(),
            prng_stream_mode: split_core.stream_mode,
            prng_fusion: Some(RngDistributionFusionAttr::RandIntI32 {
                key_mode: split_core.key_mode,
                half_lanes: stream_half_lanes,
                output_elems,
                const_minval: min_info.1,
                const_maxval: max_info.1,
            }),
            ..InstructionAttrs::default()
        };
    });
}

/// Eliminates dead intermediate bundles (including now-unreferenced `While` loops from fused
/// Threefry subgraphs!) in a single reverse-order bit-vector sweep from `output_slots`.
///
/// # Arguments
///
/// * `bundles` - Mutable [`TpuInstructionBundle`] vector.
/// * `output_slots` - Live-out register slots of the program.
fn eliminate_dead_bundles(bundles: &mut Vec<TpuInstructionBundle>, output_slots: &[usize]) {
    let _ = crate::compiler::middle_end::eliminate_dead_bundles_bitvec(bundles, output_slots, true);
}

#[cfg(test)]
#[allow(
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss
)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::compiler::CompiledProgram;
    use crate::compiler::llo::BitwiseElementwiseFusionKernels;
    use crate::compiler::llo::LloIr;
    use crate::hal::{SimulatedTpuHal, TpuCoreVmState, TypedRegisterSlot};
    use crate::proto::{HloComputationProto, HloInstructionProto, LiteralProto};
    use crate::types::{MemoryLayout, Shape, TpuGeneration};
    use std::fmt::Write as _;

    /// Builds a clean-room rolled `stablehlo.while` Threefry `2x32` MLIR helper function body.
    fn rolled_threefry_split_4_mlir() -> &'static str {
        r#"
module @rolled_split {
  func.func public @main(%arg0: tensor<i32> {mhlo.layout_mode = "default"}) -> tensor<4x2xf32> {
    %c32 = stablehlo.constant dense<32> : tensor<i32>
    %hi_i = stablehlo.shift_right_logical %arg0, %c32 : tensor<i32>
    %hi_u = stablehlo.convert %hi_i : (tensor<i32>) -> tensor<ui32>
    %hi_1 = stablehlo.broadcast_in_dim %hi_u, dims = [] : (tensor<ui32>) -> tensor<1xui32>
    %cmask_u = stablehlo.constant dense<4294967295> : tensor<ui32>
    %cmask_i = stablehlo.convert %cmask_u : (tensor<ui32>) -> tensor<i32>
    %lo_i = stablehlo.and %arg0, %cmask_i : tensor<i32>
    %lo_u = stablehlo.convert %lo_i : (tensor<i32>) -> tensor<ui32>
    %lo_1 = stablehlo.broadcast_in_dim %lo_u, dims = [] : (tensor<ui32>) -> tensor<1xui32>
    %key = stablehlo.concatenate %hi_1, %lo_1, dim = 0 : (tensor<1xui32>, tensor<1xui32>) -> tensor<2xui32>
    %iot = stablehlo.iota dim = 0 : tensor<8xui32>
    %k0_1 = stablehlo.slice %key [0:1] : (tensor<2xui32>) -> tensor<1xui32>
    %k0 = stablehlo.reshape %k0_1 : (tensor<1xui32>) -> tensor<ui32>
    %k1_1 = stablehlo.slice %key [1:2] : (tensor<2xui32>) -> tensor<1xui32>
    %k1 = stablehlo.reshape %k1_1 : (tensor<1xui32>) -> tensor<ui32>
    %c0 = stablehlo.slice %iot [0:4] : (tensor<8xui32>) -> tensor<4xui32>
    %c1 = stablehlo.slice %iot [4:8] : (tensor<8xui32>) -> tensor<4xui32>
    %re = stablehlo.constant dense<[13, 15, 26, 6]> : tensor<4xui32>
    %ro = stablehlo.constant dense<[17, 29, 16, 24]> : tensor<4xui32>
    %kx = stablehlo.xor %k0, %k1 : tensor<ui32>
    %cpar = stablehlo.constant dense<466688986> : tensor<ui32>
    %ks2 = stablehlo.xor %kx, %cpar : tensor<ui32>
    %bk0 = stablehlo.broadcast_in_dim %k0, dims = [] : (tensor<ui32>) -> tensor<4xui32>
    %x0_0 = stablehlo.add %c0, %bk0 : tensor<4xui32>
    %bk1 = stablehlo.broadcast_in_dim %k1, dims = [] : (tensor<ui32>) -> tensor<4xui32>
    %x1_0 = stablehlo.add %c1, %bk1 : tensor<4xui32>
    %cz0 = stablehlo.constant dense<0> : tensor<i32>
    %cz1 = stablehlo.constant dense<0> : tensor<i32>
    %w:9 = stablehlo.while(%it = %cz0, %st = %cz1, %wx0 = %x0_0, %wx1 = %x1_0, %wk1 = %k1, %wks2 = %ks2, %wk0 = %k0, %wre = %re, %wro = %ro) : tensor<i32>, tensor<i32>, tensor<4xui32>, tensor<4xui32>, tensor<ui32>, tensor<ui32>, tensor<ui32>, tensor<4xui32>, tensor<4xui32>
    cond {
      %c5 = stablehlo.constant dense<5> : tensor<i32>
      %ok = stablehlo.compare LT, %it, %c5, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
      stablehlo.return %ok : tensor<i1>
    } do {
      %c1i = stablehlo.constant dense<1> : tensor<i32>
      %nit = stablehlo.add %it, %c1i : tensor<i32>
      %nst = stablehlo.add %st, %c1i : tensor<i32>
      %nx0 = stablehlo.add %wx0, %wx1 : tensor<4xui32>
      %nx1 = stablehlo.xor %nx0, %wx1 : tensor<4xui32>
      stablehlo.return %nit, %nst, %nx0, %nx1, %wks2, %wk0, %wk1, %wro, %wre : tensor<i32>, tensor<i32>, tensor<4xui32>, tensor<4xui32>, tensor<ui32>, tensor<ui32>, tensor<ui32>, tensor<4xui32>, tensor<4xui32>
    }
    %cat = stablehlo.concatenate %w#2, %w#3, dim = 0 : (tensor<4xui32>, tensor<4xui32>) -> tensor<8xui32>
    %rsh = stablehlo.reshape %cat : (tensor<8xui32>) -> tensor<4x2xui32>
    %out = stablehlo.convert %rsh : (tensor<4x2xui32>) -> tensor<4x2xf32>
    return %out : tensor<4x2xf32>
  }
}
"#
    }

    /// Generates an unrolled 20-round Threefry `2x32` MLIR block producing `%cat : tensor<8xui32>`
    /// from `%k0 : tensor<ui32>`, `%k1 : tensor<ui32>`, `%c0 : tensor<4xui32>`, `%c1 : tensor<4xui32>`.
    fn emit_unrolled_20round_body(prefix: &str) -> String {
        let mut s = String::new();
        let _ = write!(
            s,
            "    %{prefix}_kx = stablehlo.xor %{prefix}_k0, %{prefix}_k1 : tensor<ui32>\n\
             \x20   %{prefix}_par = stablehlo.constant dense<466688986> : tensor<ui32>\n\
             \x20   %{prefix}_ks2 = stablehlo.xor %{prefix}_kx, %{prefix}_par : tensor<ui32>\n\
             \x20   %{prefix}_bk0_0 = stablehlo.broadcast_in_dim %{prefix}_k0, dims = [] : (tensor<ui32>) -> tensor<4xui32>\n\
             \x20   %{prefix}_x0_0 = stablehlo.add %{prefix}_c0, %{prefix}_bk0_0 : tensor<4xui32>\n\
             \x20   %{prefix}_bk1_0 = stablehlo.broadcast_in_dim %{prefix}_k1, dims = [] : (tensor<ui32>) -> tensor<4xui32>\n\
             \x20   %{prefix}_x1_0 = stablehlo.add %{prefix}_c1, %{prefix}_bk1_0 : tensor<4xui32>\n"
        );
        let mut x0 = format!("%{prefix}_x0_0");
        let mut x1 = format!("%{prefix}_x1_0");
        let keys = [
            format!("%{prefix}_k0"),
            format!("%{prefix}_k1"),
            format!("%{prefix}_ks2"),
        ];
        for r in 0..20_usize {
            let rot = THREEFRY2X32_ROTATIONS.get(r & 7).copied().unwrap_or(13);
            let right_shift = 32 - rot;
            let ax0 = format!("%{prefix}_ax0_{r}");
            let ax1 = format!("%{prefix}_ax1_{r}");
            let _ = write!(
                s,
                "    {ax0} = stablehlo.add {x0}, {x1} : tensor<4xui32>\n\
                 \x20   %{prefix}_sl_c_{r} = stablehlo.constant dense<{rot}> : tensor<ui32>\n\
                 \x20   %{prefix}_sl_b_{r} = stablehlo.broadcast_in_dim %{prefix}_sl_c_{r}, dims = [] : (tensor<ui32>) -> tensor<4xui32>\n\
                 \x20   %{prefix}_sl_{r} = stablehlo.shift_left {x1}, %{prefix}_sl_b_{r} : tensor<4xui32>\n\
                 \x20   %{prefix}_sr_c_{r} = stablehlo.constant dense<{right_shift}> : tensor<ui32>\n\
                 \x20   %{prefix}_sr_b_{r} = stablehlo.broadcast_in_dim %{prefix}_sr_c_{r}, dims = [] : (tensor<ui32>) -> tensor<4xui32>\n\
                 \x20   %{prefix}_sr_{r} = stablehlo.shift_right_logical {x1}, %{prefix}_sr_b_{r} : tensor<4xui32>\n\
                 \x20   %{prefix}_or_{r} = stablehlo.or %{prefix}_sl_{r}, %{prefix}_sr_{r} : tensor<4xui32>\n\
                 \x20   {ax1} = stablehlo.xor {ax0}, %{prefix}_or_{r} : tensor<4xui32>\n"
            );
            x0 = ax0;
            x1 = ax1;
            if (r + 1) % 4 == 0 {
                let inj = (r + 1) / 4;
                let ka = keys.get(inj % 3).cloned().unwrap_or_default();
                let kb = keys.get((inj + 1) % 3).cloned().unwrap_or_default();
                let nx0 = format!("%{prefix}_ix0_{inj}");
                let nx1 = format!("%{prefix}_ix1_{inj}");
                let _ = write!(
                    s,
                    "    %{prefix}_bka_{inj} = stablehlo.broadcast_in_dim {ka}, dims = [] : (tensor<ui32>) -> tensor<4xui32>\n\
                     \x20   {nx0} = stablehlo.add {x0}, %{prefix}_bka_{inj} : tensor<4xui32>\n\
                     \x20   %{prefix}_bkb_{inj} = stablehlo.broadcast_in_dim {kb}, dims = [] : (tensor<ui32>) -> tensor<4xui32>\n\
                     \x20   %{prefix}_t1_{inj} = stablehlo.add {x1}, %{prefix}_bkb_{inj} : tensor<4xui32>\n\
                     \x20   %{prefix}_ci_{inj} = stablehlo.constant dense<{inj}> : tensor<ui32>\n\
                     \x20   %{prefix}_bi_{inj} = stablehlo.broadcast_in_dim %{prefix}_ci_{inj}, dims = [] : (tensor<ui32>) -> tensor<4xui32>\n\
                     \x20   {nx1} = stablehlo.add %{prefix}_t1_{inj}, %{prefix}_bi_{inj} : tensor<4xui32>\n"
                );
                x0 = nx0;
                x1 = nx1;
            }
        }
        let _ = writeln!(
            s,
            "    %{prefix}_cat = stablehlo.concatenate {x0}, {x1}, dim = 0 : (tensor<4xui32>, tensor<4xui32>) -> tensor<8xui32>"
        );
        s
    }

    #[test]
    fn test_rolled_and_unrolled_threefry_fusion_and_jax_golden_parity() {
        // 1. Rolled Threefry split(PRNGKey(42), 4).astype(f32) -> 1 fused bundle matching JAX golden output.
        let compiled_split =
            CompiledProgram::compile("mlir", rolled_threefry_split_4_mlir().as_bytes(), b"");
        assert!(compiled_split.is_ok());
        if let Ok(prog) = compiled_split {
            assert_eq!(prog.instruction_bundles.len(), 1);
            let mut vm = TpuCoreVmState::new();
            let outs = vm.execute_compiled_program(&prog, vec![42_i32.to_le_bytes().to_vec()], 1);
            let floats: Vec<f32> = outs
                .first()
                .map(|b| {
                    b.chunks_exact(4)
                        .map(|c| f32::from_le_bytes(<[u8; 4]>::try_from(c).unwrap_or([0; 4])))
                        .collect()
                })
                .unwrap_or_default();
            let mut ref_words = [0_u32; 8];
            SimulatedTpuHal::eval_threefry2x32_iota_planar_u32([0, 42], 4, 8, &mut ref_words);
            let ref_floats: Vec<f32> = ref_words.iter().map(|&w| w as f32).collect();
            assert_eq!(floats, ref_floats);
        }

        // 2. Unrolled 20-round Threefry normal(key=[0, 7], shape=(8,)) -> 1 NormalF32 fused bundle.
        let body = emit_unrolled_20round_body("tf");
        let normal_mlir = format!(
            "module @unrolled_normal {{\n\
             \x20 func.func public @main(%k0_in: tensor<ui32>, %k1_in: tensor<ui32>) -> tensor<8xf32> {{\n\
             \x20   %tf_k0 = stablehlo.reshape %k0_in : (tensor<ui32>) -> tensor<ui32>\n\
             \x20   %tf_k1 = stablehlo.reshape %k1_in : (tensor<ui32>) -> tensor<ui32>\n\
             \x20   %iot = stablehlo.iota dim = 0 : tensor<8xui32>\n\
             \x20   %tf_c0 = stablehlo.slice %iot [0:4] : (tensor<8xui32>) -> tensor<4xui32>\n\
             \x20   %tf_c1 = stablehlo.slice %iot [4:8] : (tensor<8xui32>) -> tensor<4xui32>\n\
             {body}\
             \x20   %c9 = stablehlo.constant dense<9> : tensor<ui32>\n\
             \x20   %b9 = stablehlo.broadcast_in_dim %c9, dims = [] : (tensor<ui32>) -> tensor<8xui32>\n\
             \x20   %sh = stablehlo.shift_right_logical %tf_cat, %b9 : tensor<8xui32>\n\
             \x20   %cone_u = stablehlo.constant dense<1065353216> : tensor<ui32>\n\
             \x20   %bone_u = stablehlo.broadcast_in_dim %cone_u, dims = [] : (tensor<ui32>) -> tensor<8xui32>\n\
             \x20   %orb = stablehlo.or %sh, %bone_u : tensor<8xui32>\n\
             \x20   %bc = stablehlo.bitcast_convert %orb : (tensor<8xui32>) -> tensor<8xf32>\n\
             \x20   %c1f = stablehlo.constant dense<1.000000e+00> : tensor<f32>\n\
             \x20   %b1f = stablehlo.broadcast_in_dim %c1f, dims = [] : (tensor<f32>) -> tensor<8xf32>\n\
             \x20   %u01 = stablehlo.subtract %bc, %b1f : tensor<8xf32>\n\
             \x20   %clo = stablehlo.constant dense<-0.99999994> : tensor<f32>\n\
             \x20   %blo = stablehlo.broadcast_in_dim %clo, dims = [] : (tensor<f32>) -> tensor<8xf32>\n\
             \x20   %span = stablehlo.subtract %b1f, %blo : tensor<8xf32>\n\
             \x20   %sc = stablehlo.multiply %u01, %span : tensor<8xf32>\n\
             \x20   %shf = stablehlo.add %sc, %blo : tensor<8xf32>\n\
             \x20   %clm = stablehlo.maximum %blo, %shf : tensor<8xf32>\n\
             \x20   %ei = chlo.erf_inv %clm : tensor<8xf32> -> tensor<8xf32>\n\
             \x20   %csq2 = stablehlo.constant dense<1.41421354> : tensor<f32>\n\
             \x20   %bsq2 = stablehlo.broadcast_in_dim %csq2, dims = [] : (tensor<f32>) -> tensor<8xf32>\n\
             \x20   %nrm = stablehlo.multiply %ei, %bsq2 : tensor<8xf32>\n\
             \x20   return %nrm : tensor<8xf32>\n\
             \x20 }}\n\
             }}\n"
        );
        let ast_res = crate::compiler::parse_mlir_ast_module(&normal_mlir);
        assert!(ast_res.is_ok());
        if let Ok(ast) = &ast_res {
            let flags = PrngBitwiseFusionPass::inspect_ast_module(ast);
            assert!(flags.contains(PrngAstAnalysis::THREEFRY_PARITY));
            assert!(flags.contains(PrngAstAnalysis::ERF_INV_EPILOGUE));
        }
        let compiled_norm = CompiledProgram::compile("mlir", normal_mlir.as_bytes(), b"");
        assert!(compiled_norm.is_ok());
        if let Ok(prog) = compiled_norm {
            assert_eq!(prog.instruction_bundles.len(), 1);
            let mut vm = TpuCoreVmState::new();
            let outs = vm.execute_compiled_program(
                &prog,
                vec![0_u32.to_le_bytes().to_vec(), 7_u32.to_le_bytes().to_vec()],
                1,
            );
            assert_eq!(outs.first().map(Vec::len), Some(32));
        }
    }

    #[test]
    fn test_philox_hlo_proto_odd_shapes_explicit_counters_and_eval_kernels() {
        // 1. AST analysis & HloModuleProto fusion for Philox and rolled Threefry.
        let philox_mlir = r#"
module @philox_mod {
  func.func public @main(%k: tensor<2xui32>) -> tensor<8xui32> {
    %re = stablehlo.constant dense<[13, 15, 26, 6]> : tensor<4xui32>
    %ro = stablehlo.constant dense<[17, 29, 16, 24]> : tensor<4xui32>
    %pm = stablehlo.constant dense<3528531795> : tensor<ui32>
    %out = stablehlo.custom_call @philox(%k) {call_target_name = "philox"} : (tensor<2xui32>) -> tensor<8xui32>
    return %out : tensor<8xui32>
  }
}
"#;
        if let Ok(ast) = crate::compiler::parse_mlir_ast_module(philox_mlir) {
            let analysis = PrngBitwiseFusionPass::inspect_ast_module(&ast);
            assert!(analysis.contains(PrngAstAnalysis::THREEFRY_ROTATIONS));
            assert!(analysis.contains(PrngAstAnalysis::PHILOX_CONSTANTS));
        }
        let compiled_philox = CompiledProgram::compile("mlir", philox_mlir.as_bytes(), b"");
        assert!(compiled_philox.is_ok());
        if let Ok(prog) = compiled_philox {
            assert_eq!(prog.instruction_bundles.len(), 1);
            let mut vm = TpuCoreVmState::new();
            let outs = vm.execute_compiled_program(&prog, vec![vec![1, 0, 0, 0, 2, 0, 0, 0]], 1);
            assert_eq!(outs.first().map(Vec::len), Some(32));
        }

        let mut hlo_mod = HloModuleProto {
            computations: vec![HloComputationProto {
                instructions: vec![
                    HloInstructionProto {
                        name: String::from("par"),
                        opcode: String::from("constant"),
                        literal: Some(LiteralProto {
                            u32s: vec![THREEFRY2X32_PARITY],
                            ..LiteralProto::default()
                        }),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        name: String::from("rng"),
                        opcode: String::from("rng-bit-generator"),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        name: String::from("tf_loop"),
                        opcode: String::from("while"),
                        called_computation_ids: vec![1, 2],
                        ..HloInstructionProto::default()
                    },
                ],
                ..HloComputationProto::default()
            }],
            ..HloModuleProto::default()
        };
        let hlo_rep = PrngBitwiseFusionPass.run_on_hlo_module(&mut hlo_mod);
        assert_eq!(hlo_rep.total_fused(), 2);

        // 2. Direct evaluation of Threefry odd/even/tail/non-iota + CHLO EUP polynomials (`f32` & `f64`).
        let mut odd_u32 = vec![0_u32; 16];
        SimulatedTpuHal::eval_threefry2x32_iota_planar_u32([0, 7], 8, 15, &mut odd_u32);
        let mut small_u32 = vec![0_u32; 6];
        SimulatedTpuHal::eval_threefry2x32_iota_planar_u32([0, 7], 3, 5, &mut small_u32);
        let mut odd_uni = vec![0.0_f32; 19];
        SimulatedTpuHal::eval_threefry2x32_uniform_f32([0, 7], 10, 19, 9, -2.0, 3.0, &mut odd_uni);
        assert!(odd_uni.iter().all(|&v| (-2.0..=3.0).contains(&v)));
        let mut odd_norm = vec![0.0_f32; 19];
        SimulatedTpuHal::eval_threefry2x32_normal_f32([0, 7], 10, 19, &mut odd_norm);
        assert!(odd_norm.iter().all(|v| v.is_finite()));
        let mut odd_ri = vec![0_i32; 19];
        SimulatedTpuHal::eval_threefry2x32_randint_i32([0, 19], 10, 19, -50, 50, &mut odd_ri);
        assert!(odd_ri.iter().all(|&v| (-50..50).contains(&v)));
        let mut degen_ri = vec![0_i32; 4];
        SimulatedTpuHal::eval_threefry2x32_randint_i32([0, 1], 2, 4, 5, 5, &mut degen_ri);
        assert_eq!(degen_ri, vec![5, 5, 5, 5]);

        // Explicit non-iota `eval_threefry2x32_fused_bundle` variants + 64-bit ScalarSeed / PackedKey2xU32 / SplitKeyWords.
        let mk_sh = |et: ElementType, dims: Vec<i64>| Shape {
            element_type: et,
            dynamic_dims: vec![false; dims.len()],
            layout: MemoryLayout::default_tpu_tiled(dims.len()),
            dims,
        };
        let c0_bytes = bytemuck::cast_slice::<u32, u8>(&[0_u32, 1, 2, 3, 4, 5, 6, 7, 8]).to_vec();
        let c1_bytes =
            bytemuck::cast_slice::<u32, u8>(&[9_u32, 10, 11, 12, 13, 14, 15, 16, 17]).to_vec();
        let k64_bytes = 0x0000_0001_0000_0007_u64.to_le_bytes();
        for attr in [
            RngDistributionFusionAttr::RawBits {
                key_mode: PrngKeyInputMode::ScalarSeed,
                half_lanes: 9,
                output_elems: 18,
                iota_counters: false,
            },
            RngDistributionFusionAttr::KeySplit {
                key_mode: PrngKeyInputMode::PackedKey2xU32,
                num_keys: 3,
                convert_to_f32: false,
            },
            RngDistributionFusionAttr::UniformF32 {
                key_mode: PrngKeyInputMode::PackedKey2xU32,
                half_lanes: 9,
                output_elems: 18,
                iota_counters: false,
                mantissa_shift: 9,
                const_minval_bits: None,
                const_maxval_bits: None,
            },
            RngDistributionFusionAttr::NormalF32 {
                key_mode: PrngKeyInputMode::PackedKey2xU32,
                half_lanes: 9,
                output_elems: 18,
                iota_counters: false,
            },
            RngDistributionFusionAttr::RandIntI32 {
                key_mode: PrngKeyInputMode::SplitKeyWords,
                half_lanes: 4,
                output_elems: 8,
                const_minval: None,
                const_maxval: None,
            },
            RngDistributionFusionAttr::Philox4x32 {
                key_mode: PrngKeyInputMode::ScalarSeed,
                output_elems: 6,
            },
        ] {
            let bundle = TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::Threefry2x32Fused,
                operand_slots: vec![0, 1, 2, 3],
                output_slot: 4,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    output_shape: Some(mk_sh(ElementType::U32, vec![18])),
                    prng_fusion: Some(attr),
                    ..InstructionAttrs::default()
                },
            };
            let min_b = (-1.0_f32).to_le_bytes();
            let max_b = 2.0_f32.to_le_bytes();
            let out_b = SimulatedTpuHal::eval_threefry2x32_fused_bundle(
                &bundle,
                &[&k64_bytes, &c0_bytes, &c1_bytes, &min_b, &max_b],
            );
            assert_ne!(out_b.len(), 0);
        }

        // CHLO EUP slice evaluators across all intervals (tiny, mid, tail > 4, extreme >= 28, ±1, NaN, ±inf).
        let xs_f64 = [
            0.0,
            1.0e-11,
            -0.5,
            1.0,
            -1.0,
            2.0,
            -2.0,
            5.0,
            -5.0,
            30.0,
            -30.0,
            1.0e160,
            f64::INFINITY,
            f64::NAN,
        ];
        let xs_f32: Vec<f32> = xs_f64.iter().map(|&v| v as f32).collect();
        let mut dst32 = Vec::new();
        let mut dst64 = Vec::new();
        for op in [
            TpuOpCode::Erf,
            TpuOpCode::Erfc,
            TpuOpCode::ErfInv,
            TpuOpCode::Sinh,
            TpuOpCode::Cosh,
            TpuOpCode::Asinh,
            TpuOpCode::Acosh,
            TpuOpCode::Atanh,
        ] {
            SimulatedTpuHal::eval_chlo_eup_slice_f32(op, &xs_f32, &mut dst32);
            SimulatedTpuHal::eval_chlo_eup_slice_f64(op, &xs_f64, &mut dst64);
            assert_eq!(dst32.len(), xs_f32.len());
            assert_eq!(dst64.len(), xs_f64.len());
        }
        // Verify erfc(5.0) asymptotic tail accuracy (no `1 - erf(5)` cancellation!).
        let erfc5 = SimulatedTpuHal::eval_erfc_f64(5.0);
        assert!((erfc5 - 1.537_459_794_428_035e-12).abs() < 1.0e-24);

        // 3. BitwiseElementwiseFusionKernels VREG-resident chain emission.
        let selector = BitwiseElementwiseFusionKernels::new(TpuGeneration::V5p);
        let chain: Vec<TpuInstructionBundle> = [
            TpuOpCode::And,
            TpuOpCode::Or,
            TpuOpCode::XorBytes,
            TpuOpCode::Not,
            TpuOpCode::ShiftLeft,
            TpuOpCode::ShiftRightLogical,
            TpuOpCode::ShiftRightArithmetic,
            TpuOpCode::AddS32,
            TpuOpCode::SubF32,
            TpuOpCode::MulF32,
            TpuOpCode::BitcastConvert,
            TpuOpCode::PopulationCount,
            TpuOpCode::CountLeadingZeros,
        ]
        .into_iter()
        .enumerate()
        .map(|(i, op)| TpuInstructionBundle {
            pc_offset: u32::try_from(i).unwrap_or(0),
            opcode: op,
            operand_slots: vec![i, 0],
            output_slot: i + 1,
            sync_flag_id: if i == 12 { 7 } else { 0 },
            attrs: InstructionAttrs {
                output_shape: Some(mk_sh(ElementType::U32, vec![8])),
                ..InstructionAttrs::default()
            },
        })
        .collect();
        assert!(
            chain
                .iter()
                .all(BitwiseElementwiseFusionKernels::is_fusible_bitwise_or_int_bundle)
        );
        let mut ir = LloIr::new("bitwise_chain", TpuGeneration::V5p);
        let mut ops = Vec::new();
        let mut next_id = 0_u32;
        selector.emit_vreg_resident_chain(&mut ir, &mut ops, &mut next_id, &chain);
        assert!(ops.len() >= chain.len());

        // 4. Typed VM `While` (`trip_count <= 64`) & `Conditional` + integer bitwise/shift execution.
        let while_mlir = r"
module @typed_int_while {
  func.func public @main(%init: tensor<4xui32>) -> tensor<4xui32> {
    %c0 = stablehlo.constant dense<0> : tensor<i32>
    %w:2 = stablehlo.while(%i = %c0, %acc = %init) : tensor<i32>, tensor<4xui32>
    cond {
      %c8 = stablehlo.constant dense<8> : tensor<i32>
      %p = stablehlo.compare LT, %i, %c8, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
      stablehlo.return %p : tensor<i1>
    } do {
      %c1 = stablehlo.constant dense<1> : tensor<i32>
      %ni = stablehlo.add %i, %c1 : tensor<i32>
      %sh = stablehlo.constant dense<[1, 3, 5, 33]> : tensor<4xui32>
      %sl = stablehlo.shift_left %acc, %sh : tensor<4xui32>
      %nacc = stablehlo.xor %acc, %sl : tensor<4xui32>
      stablehlo.return %ni, %nacc : tensor<i32>, tensor<4xui32>
    }
    return %w#1 : tensor<4xui32>
  }
}
";
        let compiled_while = CompiledProgram::compile("mlir", while_mlir.as_bytes(), b"");
        assert!(compiled_while.is_ok());
        if let Ok(prog) = compiled_while {
            let mut vm = TpuCoreVmState::new();
            let res = vm.execute_compiled_program_typed_slots(
                &prog,
                vec![TypedRegisterSlot::U32(vec![11, 22, 33, 44])],
                1,
            );
            assert_eq!(res.first().map(Vec::len), Some(16));
        }
    }

    /// Creates a test [`Shape`] with element type `et` and dimensions `dims`.
    fn mk_test_shape(et: ElementType, dims: &[i64]) -> Shape {
        Shape {
            element_type: et,
            dims: dims.to_vec(),
            dynamic_dims: vec![false; dims.len()],
            layout: MemoryLayout::default_tpu_tiled(dims.len()),
        }
    }

    /// Creates a minimal [`TpuInstructionBundle`] with `opcode`, `ops`, `out`, and optional `output_shape`.
    fn mk_test_bundle(
        opcode: TpuOpCode,
        ops: Vec<usize>,
        out: usize,
        output_shape: Option<Shape>,
    ) -> TpuInstructionBundle {
        TpuInstructionBundle {
            pc_offset: 0,
            opcode,
            operand_slots: ops,
            output_slot: out,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                output_shape,
                ..InstructionAttrs::default()
            },
        }
    }

    /// Creates a scalar `u32` [`TpuOpCode::Constant`] bundle at `out`.
    fn mk_u32_const(val: u32, out: usize) -> TpuInstructionBundle {
        let mut b = mk_test_bundle(
            TpuOpCode::Constant,
            Vec::new(),
            out,
            Some(mk_test_shape(ElementType::U32, &[])),
        );
        b.attrs.constant_bytes = val.to_le_bytes().to_vec();
        b
    }

    /// Creates a vector `u32` [`TpuOpCode::Constant`] bundle at `out`.
    fn mk_u32_vec_const(vals: &[u32], out: usize) -> TpuInstructionBundle {
        let mut b = mk_test_bundle(
            TpuOpCode::Constant,
            Vec::new(),
            out,
            Some(mk_test_shape(
                ElementType::U32,
                &[i64::try_from(vals.len()).unwrap_or(0)],
            )),
        );
        b.attrs.constant_bytes = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        b
    }

    /// Allocates and increments `*next_slot`.
    fn alloc_slot(next_slot: &mut usize) -> usize {
        let s = *next_slot;
        *next_slot = next_slot.saturating_add(1);
        s
    }

    /// Appends a synthetic rolled 5-iteration `While` Threefry core to `bundles` and returns its planar `Concatenate` output slot.
    #[allow(clippy::too_many_arguments)]
    fn push_rolled_threefry_core(
        bundles: &mut Vec<TpuInstructionBundle>,
        next_slot: &mut usize,
        k0_slot: usize,
        k1_slot: usize,
        c0_slot: usize,
        c1_slot: usize,
        out_elems: i64,
    ) -> usize {
        let z_slot = alloc_slot(next_slot);
        bundles.push(mk_u32_const(0, z_slot));
        let rot_even_slot = alloc_slot(next_slot);
        bundles.push(mk_u32_vec_const(&THREEFRY_ROT_EVEN, rot_even_slot));
        let rot_odd_slot = alloc_slot(next_slot);
        bundles.push(mk_u32_vec_const(&THREEFRY_ROT_ODD, rot_odd_slot));
        let par_slot = alloc_slot(next_slot);
        bundles.push(mk_u32_const(THREEFRY2X32_PARITY, par_slot));
        let key_xor_slot = alloc_slot(next_slot);
        bundles.push(mk_test_bundle(
            TpuOpCode::XorBytes,
            vec![k0_slot, k1_slot],
            key_xor_slot,
            None,
        ));
        let ks2_slot = alloc_slot(next_slot);
        bundles.push(mk_test_bundle(
            TpuOpCode::XorBytes,
            vec![key_xor_slot, par_slot],
            ks2_slot,
            None,
        ));
        let x0_slot = alloc_slot(next_slot);
        bundles.push(mk_test_bundle(
            TpuOpCode::AddS32,
            vec![c0_slot, k0_slot],
            x0_slot,
            None,
        ));
        let x1_slot = alloc_slot(next_slot);
        bundles.push(mk_test_bundle(
            TpuOpCode::AddS32,
            vec![k1_slot, c1_slot],
            x1_slot,
            None,
        ));

        let st_base = *next_slot;
        *next_slot = next_slot.saturating_add(9);
        let state_slots: Vec<usize> = (st_base..(st_base + 9)).collect();
        let y0_state = state_slots.get(2).copied().unwrap_or(0);
        let y1_state = state_slots.get(3).copied().unwrap_or(0);
        let c5_slot = alloc_slot(next_slot);
        let lt_slot = alloc_slot(next_slot);
        let mut w = mk_test_bundle(
            TpuOpCode::While,
            vec![
                z_slot,
                z_slot,
                x0_slot,
                x1_slot,
                k1_slot,
                ks2_slot,
                k0_slot,
                rot_even_slot,
                rot_odd_slot,
            ],
            st_base,
            None,
        );
        w.attrs.while_state_slots = state_slots;
        w.attrs.sub_computations = vec![vec![
            mk_u32_const(5, c5_slot),
            mk_test_bundle(TpuOpCode::CompareLt, vec![z_slot, c5_slot], lt_slot, None),
        ]];
        bundles.push(w);

        let cat_slot = alloc_slot(next_slot);
        bundles.push(mk_test_bundle(
            TpuOpCode::Concatenate,
            vec![y0_state, y1_state],
            cat_slot,
            Some(mk_test_shape(ElementType::U32, &[out_elems])),
        ));
        cat_slot
    }

    #[test]
    fn test_ast_hlo_and_randint_raw_uniform_normal_bundle_fusion() {
        use crate::compiler::ast::MlirAttribute;

        // 1. AST analysis: top-level ops, While + nested region, erfinv vs non-erfinv CHLO, RngBitGenerator,
        //    raw_bytes DenseElements with PHILOX4X32_M1, and saw_even_rot WITHOUT saw_odd_rot!
        let ast_src = r#"
module @ast_prng_edge {
  func.func public @main(%s: tensor<2xui32>, %x: tensor<4xf32>) -> tensor<4xf32> {
    %re = stablehlo.constant dense<[13, 15, 26, 6]> : tensor<4xui32>
    %c0 = stablehlo.constant dense<0> : tensor<i32>
    %w:2 = stablehlo.while(%it = %c0, %acc = %x) : tensor<i32>, tensor<4xf32>
    cond {
      %c1 = stablehlo.constant dense<1> : tensor<i32>
      %ok = stablehlo.compare LT, %it, %c1 : (tensor<i32>, tensor<i32>) -> tensor<i1>
      stablehlo.return %ok : tensor<i1>
    } do {
      %t0 = chlo.tan %acc : tensor<4xf32> -> tensor<4xf32>
      %t1 = chlo.erfinv %t0 : tensor<4xf32> -> tensor<4xf32>
      %c1 = stablehlo.constant dense<1> : tensor<i32>
      %nit = stablehlo.add %it, %c1 : tensor<i32>
      stablehlo.return %nit, %t1 : tensor<i32>, tensor<4xf32>
    }
    %rng:2 = "stablehlo.rng_bit_generator"(%s) {rng_algorithm = 2 : i32} : (tensor<2xui32>) -> (tensor<2xui32>, tensor<4xui32>)
    return %w#1 : tensor<4xf32>
  }
}
"#;
        let parsed_res = crate::compiler::parse_mlir_ast_module(ast_src);
        assert!(parsed_res.is_ok());
        if let Ok(mut ast_mod) = parsed_res {
            // Attach a top-level operation whose DenseElements carries `raw_bytes: Some(PHILOX4X32_M1)`!
            if let Some(f0) = ast_mod.functions.first()
                && let Some(b0) = f0.body.blocks.first()
                && let Some(mut top_op) = b0.operations.first().cloned()
            {
                if let Some(MlirAttribute::DenseElements(de)) = top_op.attributes.get_mut("value") {
                    de.raw_bytes = Some(PHILOX4X32_M1.to_le_bytes().to_vec());
                }
                ast_mod.top_level_operations.push(top_op);
            }
            let ast_flags = PrngBitwiseFusionPass::inspect_ast_module(&ast_mod);
            assert!(ast_flags.contains(PrngAstAnalysis::ROLLED_WHILE_LOOP));
            assert!(ast_flags.contains(PrngAstAnalysis::ERF_INV_EPILOGUE));
            assert!(ast_flags.contains(PrngAstAnalysis::PHILOX_CONSTANTS));
            assert!(!ast_flags.contains(PrngAstAnalysis::THREEFRY_ROTATIONS));
        }

        // 2. HloModuleProto: empty computations, name containing "threefry", and custom_call_target containing "threefry"
        let mut empty_hlo = HloModuleProto::default();
        assert_eq!(
            PrngBitwiseFusionPass
                .run_on_hlo_module(&mut empty_hlo)
                .total_fused(),
            0
        );
        let mut hlo_by_name = HloModuleProto {
            computations: vec![HloComputationProto {
                instructions: vec![HloInstructionProto {
                    name: String::from("threefry_loop"),
                    opcode: String::from("while"),
                    ..HloInstructionProto::default()
                }],
                ..HloComputationProto::default()
            }],
            ..HloModuleProto::default()
        };
        assert_eq!(
            PrngBitwiseFusionPass
                .run_on_hlo_module(&mut hlo_by_name)
                .threefry_rolled_loops_fused,
            1
        );
        let mut hlo_by_target = HloModuleProto {
            computations: vec![HloComputationProto {
                instructions: vec![
                    HloInstructionProto {
                        name: String::from("cc"),
                        opcode: String::from("custom-call"),
                        custom_call_target: String::from("xla.threefry"),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        name: String::from("w"),
                        opcode: String::from("while"),
                        ..HloInstructionProto::default()
                    },
                ],
                ..HloComputationProto::default()
            }],
            ..HloModuleProto::default()
        };
        assert_eq!(
            PrngBitwiseFusionPass
                .run_on_hlo_module(&mut hlo_by_target)
                .threefry_rolled_loops_fused,
            1
        );

        // 3. `fuse_instruction_bundles`: < 2 bundles, no-PRNG bundles, 2-op Philox, RawBits (iota odd-shape + non-iota),
        //    Uniform (non-iota + runtime min/max + view alias), Normal (non-iota), and RandInt (const & runtime min/max)!
        let mut one_b = vec![mk_u32_const(1, 0)];
        assert_eq!(
            PrngBitwiseFusionPass
                .fuse_instruction_bundles(&mut one_b, &[0])
                .total_fused(),
            0
        );
        let mut no_prng = vec![mk_u32_const(1, 0), mk_u32_const(2, 1)];
        assert_eq!(
            PrngBitwiseFusionPass
                .fuse_instruction_bundles(&mut no_prng, &[1])
                .total_fused(),
            0
        );

        // Build a rich bundle program with:
        // (A) Odd-shape iota RawBits core (`Concatenate(Iota(3), Const(0))` -> `Slice[0:2]`, `Slice[2:4]` -> `Concatenate` -> tail `Slice[0:3]` + `Reshape` alias)
        // (B) Non-iota RawBits core
        // (C) Non-iota UniformF32 with runtime `minval` (slot 1) and const `maxval`, plus `Reshape` alias
        // (D) Non-iota UniformF32 with const `minval` and runtime `maxval` (slot 2)
        // (E) Non-iota NormalF32
        // (F) 2-operand `RngBitGenerator` (`SplitKeyWords` Philox with `output_shape: None`)
        let mut prog_bundles = Vec::new();
        let mut slot_gen = 10_usize;

        // Odd-shape iota counters: `iota3` + `0` -> `padded4` -> `c0_odd [0:2]`, `c1_odd [2:4]`
        let iota3 = alloc_slot(&mut slot_gen);
        prog_bundles.push(mk_test_bundle(
            TpuOpCode::Iota,
            Vec::new(),
            iota3,
            Some(mk_test_shape(ElementType::U32, &[3])),
        ));
        let pad0 = alloc_slot(&mut slot_gen);
        prog_bundles.push(mk_u32_const(0, pad0));
        let padded4 = alloc_slot(&mut slot_gen);
        prog_bundles.push(mk_test_bundle(
            TpuOpCode::Concatenate,
            vec![iota3, pad0],
            padded4,
            Some(mk_test_shape(ElementType::U32, &[4])),
        ));
        let c0_odd = alloc_slot(&mut slot_gen);
        let mut sl_c0 = mk_test_bundle(TpuOpCode::Slice, vec![padded4], c0_odd, None);
        sl_c0.attrs.slice_starts = vec![0];
        sl_c0.attrs.slice_limits = vec![2];
        prog_bundles.push(sl_c0);
        let c1_odd = alloc_slot(&mut slot_gen);
        let mut sl_c1 = mk_test_bundle(TpuOpCode::Slice, vec![padded4], c1_odd, None);
        sl_c1.attrs.slice_starts = vec![2];
        sl_c1.attrs.slice_limits = vec![4];
        prog_bundles.push(sl_c1);

        let cat_odd =
            push_rolled_threefry_core(&mut prog_bundles, &mut slot_gen, 0, 1, c0_odd, c1_odd, 4);
        // Add non-matching Slice siblings + matching odd tail Slice [0:3] + Reshape alias + Convert(odd)
        let bad_sl1 = alloc_slot(&mut slot_gen);
        let mut bsl1 = mk_test_bundle(TpuOpCode::Slice, vec![999], bad_sl1, None);
        bsl1.attrs.slice_starts = vec![0];
        bsl1.attrs.slice_limits = vec![3];
        prog_bundles.push(bsl1);
        let bad_sl2 = alloc_slot(&mut slot_gen);
        let mut bsl2 = mk_test_bundle(TpuOpCode::Slice, vec![cat_odd], bad_sl2, None);
        bsl2.attrs.slice_starts = vec![1];
        bsl2.attrs.slice_limits = vec![3];
        prog_bundles.push(bsl2);
        let bad_sl3 = alloc_slot(&mut slot_gen);
        let mut bsl3 = mk_test_bundle(TpuOpCode::Slice, vec![cat_odd], bad_sl3, None);
        bsl3.attrs.slice_starts = vec![0];
        bsl3.attrs.slice_limits = vec![2];
        prog_bundles.push(bsl3);

        let odd_tail = alloc_slot(&mut slot_gen);
        let mut tail_b = mk_test_bundle(
            TpuOpCode::Slice,
            vec![cat_odd],
            odd_tail,
            Some(mk_test_shape(ElementType::U32, &[3])),
        );
        tail_b.attrs.slice_starts = vec![0];
        tail_b.attrs.slice_limits = vec![3];
        prog_bundles.push(tail_b);
        let odd_rsh = alloc_slot(&mut slot_gen);
        prog_bundles.push(mk_test_bundle(
            TpuOpCode::Reshape,
            vec![odd_tail],
            odd_rsh,
            Some(mk_test_shape(ElementType::U32, &[3, 1])),
        ));
        // Convert(odd_tail -> F32): `output_elems (3) != half_lanes * 2 (4)` so NOT KeySplit, falls through to RawBits!
        let odd_conv_f32 = alloc_slot(&mut slot_gen);
        prog_bundles.push(mk_test_bundle(
            TpuOpCode::Convert,
            vec![odd_tail],
            odd_conv_f32,
            Some(mk_test_shape(ElementType::F32, &[3])),
        ));

        // (B) Non-iota RawBits core (explicit counters slots 2, 3) + Convert(F32) edge cases
        let raw_non_iota =
            push_rolled_threefry_core(&mut prog_bundles, &mut slot_gen, 0, 1, 2, 3, 4);
        let conv_empty = alloc_slot(&mut slot_gen);
        prog_bundles.push(mk_test_bundle(
            TpuOpCode::Convert,
            Vec::new(),
            conv_empty,
            Some(mk_test_shape(ElementType::F32, &[4])),
        ));
        let conv_non_core = alloc_slot(&mut slot_gen);
        prog_bundles.push(mk_test_bundle(
            TpuOpCode::Convert,
            vec![0],
            conv_non_core,
            Some(mk_test_shape(ElementType::F32, &[4])),
        ));
        let conv_non_iota = alloc_slot(&mut slot_gen);
        prog_bundles.push(mk_test_bundle(
            TpuOpCode::Convert,
            vec![raw_non_iota],
            conv_non_iota,
            Some(mk_test_shape(ElementType::F32, &[4])),
        ));

        // Helper appending `[0, 1)` mantissa chain on `bits_slot` (with `F32_ONE_BITS` in `or0`!)
        let push_u01 =
            |bundles: &mut Vec<TpuInstructionBundle>, sg: &mut usize, bits_slot: usize| -> usize {
                let c9 = alloc_slot(sg);
                bundles.push(mk_u32_const(9, c9));
                let shr = alloc_slot(sg);
                bundles.push(mk_test_bundle(
                    TpuOpCode::ShiftRightLogical,
                    vec![bits_slot, c9],
                    shr,
                    None,
                ));
                let f1_bits = alloc_slot(sg);
                bundles.push(mk_u32_const(F32_ONE_BITS, f1_bits));
                let orb = alloc_slot(sg);
                // Put `f1_bits` FIRST (`or0`) to cover the `else if` arm in `find_uniform_epilogues`!
                bundles.push(mk_test_bundle(TpuOpCode::Or, vec![f1_bits, shr], orb, None));
                let bc = alloc_slot(sg);
                bundles.push(mk_test_bundle(
                    TpuOpCode::BitcastConvert,
                    vec![orb],
                    bc,
                    None,
                ));
                let u01 = alloc_slot(sg);
                bundles.push(mk_test_bundle(
                    TpuOpCode::SubF32,
                    vec![bc, f1_bits],
                    u01,
                    Some(mk_test_shape(ElementType::F32, &[4])),
                ));
                u01
            };

        // (C) Non-iota UniformF32 with runtime `minval` (slot 4) and const `maxval` (`2.0`) + clamp (`c0 == add_out`) + Reshape alias
        let core_u_rt_min =
            push_rolled_threefry_core(&mut prog_bundles, &mut slot_gen, 0, 1, 2, 3, 4);
        let u01_a = push_u01(&mut prog_bundles, &mut slot_gen, core_u_rt_min);
        let c_max2 = alloc_slot(&mut slot_gen);
        prog_bundles.push(mk_u32_const(2.0_f32.to_bits(), c_max2));
        let span_a = alloc_slot(&mut slot_gen);
        prog_bundles.push(mk_test_bundle(
            TpuOpCode::SubF32,
            vec![c_max2, 4],
            span_a,
            None,
        ));
        let mul_a = alloc_slot(&mut slot_gen);
        // Put `span_a` FIRST (`m0`) and `u01_a` SECOND (`m1`) to cover `else if u01_map.get(&m1)`!
        prog_bundles.push(mk_test_bundle(
            TpuOpCode::MulF32,
            vec![span_a, u01_a],
            mul_a,
            None,
        ));
        let add_a = alloc_slot(&mut slot_gen);
        prog_bundles.push(mk_test_bundle(
            TpuOpCode::AddF32,
            vec![4, mul_a],
            add_a,
            Some(mk_test_shape(ElementType::F32, &[4])),
        ));
        let clamp_a = alloc_slot(&mut slot_gen);
        // Put `add_a` FIRST (`c0 == b.output_slot`) to cover the first disjunct in `matches_clamp`!
        prog_bundles.push(mk_test_bundle(
            TpuOpCode::MaxF32,
            vec![add_a, 4],
            clamp_a,
            Some(mk_test_shape(ElementType::F32, &[4])),
        ));
        let clamp_a_rsh = alloc_slot(&mut slot_gen);
        prog_bundles.push(mk_test_bundle(
            TpuOpCode::Reshape,
            vec![clamp_a],
            clamp_a_rsh,
            Some(mk_test_shape(ElementType::F32, &[2, 2])),
        ));

        // (D) Non-iota UniformF32 with const `minval` (`0.0`) and runtime `maxval` (slot 5)
        let core_u_rt_max =
            push_rolled_threefry_core(&mut prog_bundles, &mut slot_gen, 0, 1, 2, 3, 4);
        let u01_b = push_u01(&mut prog_bundles, &mut slot_gen, core_u_rt_max);
        let c_min0 = alloc_slot(&mut slot_gen);
        prog_bundles.push(mk_u32_const(0.0_f32.to_bits(), c_min0));
        let span_b = alloc_slot(&mut slot_gen);
        prog_bundles.push(mk_test_bundle(
            TpuOpCode::SubF32,
            vec![5, c_min0],
            span_b,
            None,
        ));
        let mul_b = alloc_slot(&mut slot_gen);
        prog_bundles.push(mk_test_bundle(
            TpuOpCode::MulF32,
            vec![u01_b, span_b],
            mul_b,
            None,
        ));
        let add_b = alloc_slot(&mut slot_gen);
        prog_bundles.push(mk_test_bundle(
            TpuOpCode::AddF32,
            vec![mul_b, c_min0],
            add_b,
            Some(mk_test_shape(ElementType::F32, &[4])),
        ));

        // (E) Non-iota NormalF32
        let core_norm_ni =
            push_rolled_threefry_core(&mut prog_bundles, &mut slot_gen, 0, 1, 2, 3, 4);
        let u01_n = push_u01(&mut prog_bundles, &mut slot_gen, core_norm_ni);
        let c_nmin = alloc_slot(&mut slot_gen);
        prog_bundles.push(mk_u32_const(NORMAL_UNIFORM_MIN_BITS, c_nmin));
        let c_nmax = alloc_slot(&mut slot_gen);
        prog_bundles.push(mk_u32_const(F32_ONE_BITS, c_nmax));
        let span_n = alloc_slot(&mut slot_gen);
        prog_bundles.push(mk_test_bundle(
            TpuOpCode::SubF32,
            vec![c_nmax, c_nmin],
            span_n,
            None,
        ));
        let mul_n = alloc_slot(&mut slot_gen);
        prog_bundles.push(mk_test_bundle(
            TpuOpCode::MulF32,
            vec![u01_n, span_n],
            mul_n,
            None,
        ));
        let add_n = alloc_slot(&mut slot_gen);
        prog_bundles.push(mk_test_bundle(
            TpuOpCode::AddF32,
            vec![mul_n, c_nmin],
            add_n,
            Some(mk_test_shape(ElementType::F32, &[4])),
        ));
        let ei_n = alloc_slot(&mut slot_gen);
        prog_bundles.push(mk_test_bundle(TpuOpCode::ErfInv, vec![add_n], ei_n, None));
        let c_sq2 = alloc_slot(&mut slot_gen);
        prog_bundles.push(mk_u32_const(std::f32::consts::SQRT_2.to_bits(), c_sq2));
        let norm_out = alloc_slot(&mut slot_gen);
        prog_bundles.push(mk_test_bundle(
            TpuOpCode::MulF32,
            vec![c_sq2, ei_n],
            norm_out,
            Some(mk_test_shape(ElementType::F32, &[4])),
        ));
        let conv_claimed = alloc_slot(&mut slot_gen);
        prog_bundles.push(mk_test_bundle(
            TpuOpCode::Convert,
            vec![core_norm_ni],
            conv_claimed,
            Some(mk_test_shape(ElementType::F32, &[4])),
        ));

        // (F) 2-op and 1-op Philox (`RngBitGenerator`)
        let philox_2op = alloc_slot(&mut slot_gen);
        prog_bundles.push(mk_test_bundle(
            TpuOpCode::RngBitGenerator,
            vec![0, 1],
            philox_2op,
            None,
        ));
        let philox_1op = alloc_slot(&mut slot_gen);
        prog_bundles.push(mk_test_bundle(
            TpuOpCode::RngBitGenerator,
            vec![0],
            philox_1op,
            Some(mk_test_shape(ElementType::U32, &[4])),
        ));

        let rep = PrngBitwiseFusionPass.fuse_instruction_bundles(
            &mut prog_bundles,
            &[
                odd_rsh,
                odd_conv_f32,
                raw_non_iota,
                conv_empty,
                conv_non_core,
                conv_non_iota,
                clamp_a_rsh,
                add_b,
                norm_out,
                conv_claimed,
                philox_2op,
                philox_1op,
            ],
        );
        assert!(rep.threefry_rolled_loops_fused >= 5);
        assert!(rep.uniform_epilogues_fused >= 2);
        assert_eq!(rep.normal_epilogues_fused, 1);
        assert_eq!(rep.philox_dags_fused, 2);

        // 4. End-to-end RandIntI32 fusion (both compile-time bounds AND runtime min/max bounds!)
        for (const_lo, const_hi) in [
            (Some(-5_i32), Some(15_i32)),
            (None, Some(15_i32)),
            (Some(0_i32), None),
        ] {
            let mut ri_bundles = Vec::new();
            let mut rslot = 10_usize;

            let c65536 = alloc_slot(&mut rslot);
            ri_bundles.push(mk_u32_const(65_536, c65536));

            // Iota(4) -> c0 [0:2], c1 [2:4] for 2-key split parent AND hi/lo streams
            let iot4 = alloc_slot(&mut rslot);
            ri_bundles.push(mk_test_bundle(
                TpuOpCode::Iota,
                Vec::new(),
                iot4,
                Some(mk_test_shape(ElementType::U32, &[4])),
            ));
            let sc0 = alloc_slot(&mut rslot);
            let mut b_sc0 = mk_test_bundle(TpuOpCode::Slice, vec![iot4], sc0, None);
            b_sc0.attrs.slice_starts = vec![0];
            b_sc0.attrs.slice_limits = vec![2];
            ri_bundles.push(b_sc0);
            let sc1 = alloc_slot(&mut rslot);
            let mut b_sc1 = mk_test_bundle(TpuOpCode::Slice, vec![iot4], sc1, None);
            b_sc1.attrs.slice_starts = vec![2];
            b_sc1.attrs.slice_limits = vec![4];
            ri_bundles.push(b_sc1);

            let split_cat =
                push_rolled_threefry_core(&mut ri_bundles, &mut rslot, 0, 1, sc0, sc1, 4);
            let split_2x2 = alloc_slot(&mut rslot);
            ri_bundles.push(mk_test_bundle(
                TpuOpCode::Reshape,
                vec![split_cat],
                split_2x2,
                Some(mk_test_shape(ElementType::U32, &[2, 2])),
            ));

            // Slice hi_key [0:1] and lo_key [1:2] from split_2x2, then slice word0 [0:1] and word1 [1:2]
            let slice_subkey = |bundles: &mut Vec<TpuInstructionBundle>,
                                rs: &mut usize,
                                start: usize|
             -> (usize, usize) {
                let sk = alloc_slot(rs);
                let mut b_sk = mk_test_bundle(TpuOpCode::Slice, vec![split_2x2], sk, None);
                b_sk.attrs.slice_starts = vec![start, 0];
                b_sk.attrs.slice_limits = vec![start + 1, 2];
                bundles.push(b_sk);
                let sk_1d = alloc_slot(rs);
                bundles.push(mk_test_bundle(TpuOpCode::Reshape, vec![sk], sk_1d, None));
                let w0 = alloc_slot(rs);
                let mut b_w0 = mk_test_bundle(TpuOpCode::Slice, vec![sk_1d], w0, None);
                b_w0.attrs.slice_starts = vec![0];
                b_w0.attrs.slice_limits = vec![1];
                bundles.push(b_w0);
                let w1 = alloc_slot(rs);
                let mut b_w1 = mk_test_bundle(TpuOpCode::Slice, vec![sk_1d], w1, None);
                b_w1.attrs.slice_starts = vec![1];
                b_w1.attrs.slice_limits = vec![2];
                bundles.push(b_w1);
                (w0, w1)
            };
            let (hk0, hk1) = slice_subkey(&mut ri_bundles, &mut rslot, 0);
            let (lk0, lk1) = slice_subkey(&mut ri_bundles, &mut rslot, 1);

            let hi_bits =
                push_rolled_threefry_core(&mut ri_bundles, &mut rslot, hk0, hk1, sc0, sc1, 4);
            let lo_bits =
                push_rolled_threefry_core(&mut ri_bundles, &mut rslot, lk0, lk1, sc0, sc1, 4);

            #[allow(clippy::cast_sign_loss)]
            let lo_raw = const_lo.map_or(2, |v| {
                let s = alloc_slot(&mut rslot);
                ri_bundles.push(mk_u32_const(v as u32, s));
                s
            });
            #[allow(clippy::cast_sign_loss)]
            let hi_raw = const_hi.map_or(3, |v| {
                let s = alloc_slot(&mut rslot);
                ri_bundles.push(mk_u32_const(v as u32, s));
                s
            });

            // Wrap bounds in i32::MIN / i32::MAX clip (`MinF32` / `MaxF32`) in both operand orders!
            let bound_max_i32 = alloc_slot(&mut rslot);
            #[allow(clippy::cast_sign_loss)]
            ri_bundles.push(mk_u32_const(i32::MAX as u32, bound_max_i32));
            let bound_min_i32 = alloc_slot(&mut rslot);
            #[allow(clippy::cast_sign_loss)]
            ri_bundles.push(mk_u32_const(i32::MIN as u32, bound_min_i32));

            let lo_cl1 = alloc_slot(&mut rslot);
            ri_bundles.push(mk_test_bundle(
                TpuOpCode::MinF32,
                vec![bound_max_i32, lo_raw],
                lo_cl1,
                None,
            ));
            let lo_cl2 = alloc_slot(&mut rslot);
            ri_bundles.push(mk_test_bundle(
                TpuOpCode::MaxF32,
                vec![bound_min_i32, lo_cl1],
                lo_cl2,
                None,
            ));

            let hi_cl1 = alloc_slot(&mut rslot);
            ri_bundles.push(mk_test_bundle(
                TpuOpCode::MinF32,
                vec![hi_raw, bound_max_i32],
                hi_cl1,
                None,
            ));
            let hi_cl2 = alloc_slot(&mut rslot);
            ri_bundles.push(mk_test_bundle(
                TpuOpCode::MaxF32,
                vec![hi_cl1, bound_min_i32],
                hi_cl2,
                None,
            ));

            let diff = alloc_slot(&mut rslot);
            ri_bundles.push(mk_test_bundle(
                TpuOpCode::SubF32,
                vec![hi_cl2, lo_cl2],
                diff,
                None,
            ));
            let span_sel = alloc_slot(&mut rslot);
            // Diamond Select `(cond, diff, diff)` exercises `!visited.insert(peeled)` too!
            ri_bundles.push(mk_test_bundle(
                TpuOpCode::Select,
                vec![c65536, c65536, diff],
                span_sel,
                None,
            ));

            let hi_rem = alloc_slot(&mut rslot);
            ri_bundles.push(mk_test_bundle(
                TpuOpCode::Rem,
                vec![hi_bits, span_sel],
                hi_rem,
                None,
            ));
            let lo_rem = alloc_slot(&mut rslot);
            ri_bundles.push(mk_test_bundle(
                TpuOpCode::Rem,
                vec![lo_bits, span_sel],
                lo_rem,
                None,
            ));
            let hi_mul = alloc_slot(&mut rslot);
            ri_bundles.push(mk_test_bundle(
                TpuOpCode::MulF32,
                vec![c65536, hi_rem],
                hi_mul,
                None,
            ));
            let comb_add = alloc_slot(&mut rslot);
            ri_bundles.push(mk_test_bundle(
                TpuOpCode::AddS32,
                vec![hi_mul, lo_rem],
                comb_add,
                None,
            ));
            let outer_rem = alloc_slot(&mut rslot);
            ri_bundles.push(mk_test_bundle(
                TpuOpCode::Rem,
                vec![comb_add, span_sel],
                outer_rem,
                None,
            ));
            let ri_out = alloc_slot(&mut rslot);
            ri_bundles.push(mk_test_bundle(
                TpuOpCode::AddS32,
                vec![outer_rem, lo_cl2],
                ri_out,
                Some(mk_test_shape(ElementType::S32, &[4])),
            ));

            let ri_rep = PrngBitwiseFusionPass.fuse_instruction_bundles(&mut ri_bundles, &[ri_out]);
            assert_eq!(ri_rep.randint_epilogues_fused, 1);
            let expected_len = if const_lo.is_some() && const_hi.is_some() {
                1
            } else {
                2
            };
            assert_eq!(ri_bundles.len(), expected_len);
        }
    }

    #[test]
    fn test_prng_internal_matchers_and_dce_all_defensive_branches() {
        // Direct unit tests for all defensive rejection arms across internal matchers & DCE.
        let u32_sh = mk_test_shape(ElementType::U32, &[4]);
        let s32_sh = mk_test_shape(ElementType::S32, &[4]);
        let f32_sh = mk_test_shape(ElementType::F32, &[4]);

        // 1. `const_u32_vec` (non-Constant & empty constant_bytes), `is_same_kind_convert`, `peel_views`, `peel_bitcast_and_views`
        let mut b_empty_c =
            mk_test_bundle(TpuOpCode::Constant, Vec::new(), 0, Some(u32_sh.clone()));
        b_empty_c.attrs.constant_bytes = Vec::new();
        let b_non_c = mk_test_bundle(TpuOpCode::NegF32, vec![99], 1, Some(f32_sh.clone()));
        let mut b_conv_same = mk_test_bundle(TpuOpCode::Convert, vec![0], 2, Some(u32_sh.clone()));
        b_conv_same.attrs.input_shapes = vec![u32_sh.clone()];
        let mut b_conv_int = mk_test_bundle(TpuOpCode::Convert, vec![0], 3, Some(u32_sh.clone()));
        b_conv_int.attrs.input_shapes = vec![s32_sh];
        let mut b_conv_f = mk_test_bundle(TpuOpCode::Convert, vec![0], 4, Some(f32_sh));
        b_conv_f.attrs.input_shapes = vec![u32_sh];
        let b_rsh_empty = mk_test_bundle(TpuOpCode::Reshape, Vec::new(), 5, None);
        let b_bc_empty = mk_test_bundle(TpuOpCode::BitcastConvert, Vec::new(), 6, None);
        let v_bundles = vec![
            b_empty_c,
            b_non_c,
            b_conv_same,
            b_conv_int,
            b_conv_f,
            b_rsh_empty,
            b_bc_empty,
        ];
        let v_def = build_slot_def_map(&v_bundles);
        assert_eq!(const_u32_vec(&v_bundles, &v_def, 0), None);
        assert_eq!(const_u32_vec(&v_bundles, &v_def, 1), None);
        assert_eq!(peel_views(&v_bundles, &v_def, 2), 0);
        assert_eq!(peel_views(&v_bundles, &v_def, 3), 0);
        assert_eq!(peel_views(&v_bundles, &v_def, 4), 4);
        assert_eq!(peel_views(&v_bundles, &v_def, 5), 5);
        assert_eq!(peel_bitcast_and_views(&v_bundles, &v_def, 6), 6);

        // 2. `while_cond_has_trip_count_five`
        let w_no_sub = mk_test_bundle(TpuOpCode::While, Vec::new(), 0, None);
        assert!(!while_cond_has_trip_count_five(&w_no_sub));
        let mut w_no_five = mk_test_bundle(TpuOpCode::While, Vec::new(), 0, None);
        w_no_five.attrs.sub_computations = vec![vec![mk_u32_const(4, 1)]];
        assert!(!while_cond_has_trip_count_five(&w_no_five));
        let mut w_no_lt = mk_test_bundle(TpuOpCode::While, Vec::new(), 0, None);
        w_no_lt.attrs.sub_computations = vec![vec![mk_u32_const(5, 1)]];
        assert!(!while_cond_has_trip_count_five(&w_no_lt));

        // 3. `is_threefry_parity_xor` & `extract_counter_addend` & `collect_ks2_key_pairs` & `match_unrolled_round20_outputs`
        let par_bundles = vec![
            mk_u32_const(THREEFRY2X32_PARITY, 1),                   // parity
            mk_u32_const(5, 2),                                     // round 5
            mk_u32_const(99, 3),                                    // non-parity
            mk_test_bundle(TpuOpCode::XorBytes, vec![10], 4, None), // 1-op xor
            mk_test_bundle(TpuOpCode::AddS32, vec![10, 1], 5, None), // non-xor outer
            mk_test_bundle(TpuOpCode::XorBytes, vec![10, 3], 6, None), // no parity
            mk_test_bundle(TpuOpCode::XorBytes, vec![1, 999], 7, None), // parity in op0, inner missing
            mk_test_bundle(TpuOpCode::XorBytes, vec![1, 4], 8, None),   // inner 1-op
            mk_test_bundle(TpuOpCode::XorBytes, vec![1, 5], 9, None),   // inner non-xor
            mk_test_bundle(TpuOpCode::XorBytes, vec![21, 20], 11, None), // reversed keys (k1 ^ k0)
            mk_test_bundle(TpuOpCode::XorBytes, vec![1, 11], 12, None), // parity ^ (k1 ^ k0)
            mk_test_bundle(TpuOpCode::AddS32, vec![30], 13, None),      // 1-op add
            mk_test_bundle(TpuOpCode::XorBytes, vec![30, 20], 14, None), // non-add
            mk_test_bundle(TpuOpCode::AddS32, vec![30, 31], 15, None),  // neither key matches
            // Round-20 outputs: y0 = x + ks2(12), y1 = 5(2) + (x + k1(21))
            mk_test_bundle(TpuOpCode::AddS32, vec![40, 12], 16, None),
            mk_test_bundle(TpuOpCode::AddS32, vec![41, 21], 17, None),
            mk_test_bundle(TpuOpCode::AddS32, vec![2, 17], 18, None), // 5 in op0, cand_b (20 vs 21)
            mk_test_bundle(TpuOpCode::AddS32, vec![3, 17], 19, None), // no 5
            mk_test_bundle(TpuOpCode::AddS32, vec![2, 15], 22, None), // inner add matches neither cand_a nor cand_b
        ];
        let p_def = build_slot_def_map(&par_bundles);
        assert!(!is_threefry_parity_xor(&par_bundles, &p_def, 999, 20, 21));
        assert!(!is_threefry_parity_xor(&par_bundles, &p_def, 4, 20, 21));
        assert!(!is_threefry_parity_xor(&par_bundles, &p_def, 5, 20, 21));
        assert!(!is_threefry_parity_xor(&par_bundles, &p_def, 6, 20, 21));
        assert!(!is_threefry_parity_xor(&par_bundles, &p_def, 7, 20, 21));
        assert!(!is_threefry_parity_xor(&par_bundles, &p_def, 8, 20, 21));
        assert!(!is_threefry_parity_xor(&par_bundles, &p_def, 9, 20, 21));
        assert!(is_threefry_parity_xor(&par_bundles, &p_def, 12, 20, 21));
        assert!(!is_threefry_parity_xor(&par_bundles, &p_def, 12, 20, 99));

        assert_eq!(extract_counter_addend(&par_bundles, &p_def, 13, 20), None);
        assert_eq!(extract_counter_addend(&par_bundles, &p_def, 14, 20), None);
        assert_eq!(extract_counter_addend(&par_bundles, &p_def, 15, 20), None);

        let ks2_pairs = collect_ks2_key_pairs(&par_bundles, &p_def);
        assert!(ks2_pairs.contains_key(&12));
        assert_eq!(
            match_unrolled_round20_outputs(&par_bundles, &p_def, &ks2_pairs, 13, 18),
            None
        );
        assert_eq!(
            match_unrolled_round20_outputs(&par_bundles, &p_def, &ks2_pairs, 4, 18),
            None
        );
        assert_eq!(
            match_unrolled_round20_outputs(&par_bundles, &p_def, &ks2_pairs, 16, 13),
            None
        );
        assert_eq!(
            match_unrolled_round20_outputs(&par_bundles, &p_def, &ks2_pairs, 16, 4),
            None
        );
        assert_eq!(
            match_unrolled_round20_outputs(&par_bundles, &p_def, &ks2_pairs, 16, 19),
            None
        );
        assert_eq!(
            match_unrolled_round20_outputs(&par_bundles, &p_def, &ks2_pairs, 16, 22),
            None
        );
        assert_eq!(
            match_unrolled_round20_outputs(&par_bundles, &p_def, &ks2_pairs, 16, 18),
            Some((21, 20))
        );
        // Also test cand_a matching first in `match_unrolled_round20_outputs`
        let mut ks2_swapped = BTreeMap::new();
        ks2_swapped.insert(12, (20, 21));
        assert_eq!(
            match_unrolled_round20_outputs(&par_bundles, &p_def, &ks2_swapped, 16, 18),
            Some((21, 20))
        );

        // 4. `match_prng_key_from_seed` & `resolve_key_source` & `recognize_iota_planar_counters`
        let mk_sl = |src: Vec<usize>, out: usize, st: usize, lim: usize| {
            let mut s = mk_test_bundle(TpuOpCode::Slice, src, out, None);
            s.attrs.slice_starts = vec![st];
            s.attrs.slice_limits = vec![lim];
            s
        };
        let key_bundles = vec![
            mk_u32_const(32, 1),
            mk_u32_const(16, 2),
            mk_u32_const(u32::MAX, 3),
            mk_test_bundle(TpuOpCode::ShiftRightLogical, vec![100, 1], 4, None), // valid hi
            mk_test_bundle(TpuOpCode::ShiftRightLogical, vec![100], 5, None),    // 1-op hi
            mk_test_bundle(TpuOpCode::AddS32, vec![100, 1], 6, None),            // non-shr hi
            mk_test_bundle(TpuOpCode::ShiftRightLogical, vec![100, 2], 7, None), // shift != 32
            mk_test_bundle(TpuOpCode::And, vec![3, 100], 8, None),               // mask in a0!
            mk_test_bundle(TpuOpCode::And, vec![2, 100], 9, None),               // bad mask
            mk_test_bundle(TpuOpCode::Concatenate, vec![4], 10, None),           // 1-op cat
            mk_test_bundle(TpuOpCode::AddS32, vec![4, 8], 11, None),             // non-cat
            mk_test_bundle(TpuOpCode::Concatenate, vec![5, 8], 12, None),
            mk_test_bundle(TpuOpCode::Concatenate, vec![6, 8], 13, None),
            mk_test_bundle(TpuOpCode::Concatenate, vec![7, 8], 14, None),
            mk_test_bundle(TpuOpCode::Concatenate, vec![4, 9], 15, None),
            mk_test_bundle(TpuOpCode::Concatenate, vec![4, 8], 16, None), // valid (mask in a0)
            mk_test_bundle(TpuOpCode::Concatenate, vec![4, 100], 17, None), // valid (direct lo_slot, no And!)
            // Slice variants for `resolve_key_source` & `recognize_iota_planar_counters`
            mk_sl(vec![16], 20, 0, 1),
            mk_sl(vec![16], 21, 1, 2),
            mk_sl(vec![17], 22, 0, 1),
            mk_sl(vec![16], 23, 0, 2),
            mk_sl(vec![16], 24, 0, 0),
            mk_sl(Vec::new(), 25, 0, 1),
            // Non-iota / bad Concatenate counter sources
            mk_test_bundle(TpuOpCode::Concatenate, vec![30], 31, None), // 1-op cat
            mk_test_bundle(TpuOpCode::Concatenate, vec![1, 2], 32, None), // first not iota
            mk_test_bundle(TpuOpCode::Iota, Vec::new(), 33, None),
            mk_test_bundle(TpuOpCode::Concatenate, vec![33, 2], 34, None), // pad != 0
            mk_sl(vec![31], 35, 0, 2),
            mk_sl(vec![31], 36, 2, 4),
            mk_sl(vec![32], 37, 0, 2),
            mk_sl(vec![32], 38, 2, 4),
            mk_sl(vec![34], 39, 0, 2),
            mk_sl(vec![34], 40, 2, 4),
            mk_sl(vec![1], 41, 0, 2),
            mk_sl(vec![1], 42, 2, 4),
        ];
        let k_def = build_slot_def_map(&key_bundles);
        assert_eq!(match_prng_key_from_seed(&key_bundles, &k_def, 10), None);
        assert_eq!(match_prng_key_from_seed(&key_bundles, &k_def, 11), None);
        assert_eq!(match_prng_key_from_seed(&key_bundles, &k_def, 12), None);
        assert_eq!(match_prng_key_from_seed(&key_bundles, &k_def, 13), None);
        assert_eq!(match_prng_key_from_seed(&key_bundles, &k_def, 14), None);
        assert_eq!(match_prng_key_from_seed(&key_bundles, &k_def, 15), None);
        assert_eq!(
            match_prng_key_from_seed(&key_bundles, &k_def, 16),
            Some(100)
        );
        assert_eq!(
            match_prng_key_from_seed(&key_bundles, &k_def, 17),
            Some(100)
        );

        assert_eq!(
            resolve_key_source(&key_bundles, &k_def, 20, 4).0,
            PrngKeyInputMode::SplitKeyWords
        );
        assert_eq!(
            resolve_key_source(&key_bundles, &k_def, 4, 21).0,
            PrngKeyInputMode::SplitKeyWords
        );
        assert_eq!(
            resolve_key_source(&key_bundles, &k_def, 21, 21).0,
            PrngKeyInputMode::SplitKeyWords
        );
        assert_eq!(
            resolve_key_source(&key_bundles, &k_def, 23, 21).0,
            PrngKeyInputMode::SplitKeyWords
        );
        assert_eq!(
            resolve_key_source(&key_bundles, &k_def, 20, 23).0,
            PrngKeyInputMode::SplitKeyWords
        );
        assert_eq!(
            resolve_key_source(&key_bundles, &k_def, 20, 22).0,
            PrngKeyInputMode::SplitKeyWords
        );
        assert_eq!(
            resolve_key_source(&key_bundles, &k_def, 25, 21).0,
            PrngKeyInputMode::SplitKeyWords
        );

        assert_eq!(
            recognize_iota_planar_counters(&key_bundles, &k_def, 4, 21),
            None
        );
        assert_eq!(
            recognize_iota_planar_counters(&key_bundles, &k_def, 20, 4),
            None
        );
        assert_eq!(
            recognize_iota_planar_counters(&key_bundles, &k_def, 20, 22),
            None
        );
        assert_eq!(
            recognize_iota_planar_counters(&key_bundles, &k_def, 24, 21),
            None
        );
        assert_eq!(
            recognize_iota_planar_counters(&key_bundles, &k_def, 21, 23),
            None
        );
        assert_eq!(
            recognize_iota_planar_counters(&key_bundles, &k_def, 20, 20),
            None
        );
        assert_eq!(
            recognize_iota_planar_counters(&key_bundles, &k_def, 20, 23),
            None
        );
        assert_eq!(
            recognize_iota_planar_counters(&key_bundles, &k_def, 35, 36),
            None
        );
        assert_eq!(
            recognize_iota_planar_counters(&key_bundles, &k_def, 37, 38),
            None
        );
        assert_eq!(
            recognize_iota_planar_counters(&key_bundles, &k_def, 39, 40),
            None
        );
        assert_eq!(
            recognize_iota_planar_counters(&key_bundles, &k_def, 41, 42),
            None
        );

        // 5. Rolled & unrolled core finder rejection branches
        let mut bad_w1 = mk_test_bundle(TpuOpCode::While, vec![0; 9], 50, None);
        bad_w1.attrs.while_state_slots = vec![0; 4]; // len != 9
        let mut bad_w2 =
            mk_test_bundle(TpuOpCode::While, vec![1, 0, 0, 0, 0, 0, 0, 2, 3], 51, None);
        bad_w2.attrs.while_state_slots = (51..60).collect();
        let mut rolled_rejs = vec![
            mk_u32_const(0, 0),
            mk_u32_const(1, 1),
            mk_u32_vec_const(&THREEFRY_ROT_EVEN, 2),
            mk_u32_vec_const(&THREEFRY_ROT_ODD, 3),
            mk_u32_const(THREEFRY2X32_PARITY, 4),
            mk_test_bundle(TpuOpCode::XorBytes, vec![10, 11], 5, None),
            mk_test_bundle(TpuOpCode::XorBytes, vec![5, 4], 6, None),
            mk_test_bundle(TpuOpCode::AddS32, vec![12, 10], 7, None),
            bad_w1,
            bad_w2, // init_iter != 0
        ];
        // Add variants failing rot0, rot1, trip_count_five, parity_xor, c0_slot, c1_slot
        for (ops, has_cond5) in [
            (vec![0, 0, 7, 7, 11, 6, 10, 3, 3], true),  // rot0 != EVEN
            (vec![0, 0, 7, 7, 11, 6, 10, 2, 2], true),  // rot1 != ODD
            (vec![0, 0, 7, 7, 11, 6, 10, 2, 3], false), // !trip_count_five
            (vec![0, 0, 7, 7, 11, 1, 10, 2, 3], true),  // !parity_xor
            (vec![0, 0, 1, 7, 11, 6, 10, 2, 3], true),  // c0_slot None
            (vec![0, 0, 7, 1, 11, 6, 10, 2, 3], true),  // c1_slot None
        ] {
            let mut w = mk_test_bundle(TpuOpCode::While, ops, 70, None);
            w.attrs.while_state_slots = (70..79).collect();
            if has_cond5 {
                w.attrs.sub_computations = vec![vec![
                    mk_u32_const(5, 80),
                    mk_test_bundle(TpuOpCode::CompareLt, vec![0, 80], 81, None),
                ]];
            }
            rolled_rejs.push(w);
        }
        let r_def = build_slot_def_map(&rolled_rejs);
        let mut r_cores = BTreeMap::new();
        PrngBitwiseFusionPass::find_rolled_threefry_cores(&rolled_rejs, &r_def, &mut r_cores);
        assert!(r_cores.is_empty());

        // Unrolled core finder rejection branches (<20 rots, bad ShiftLefts, 1-op Concatenate, already in out_cores,
        // <20 prior_rots before early Concatenate, wrong rotation order, and missing counter addend)
        let mut un_rejs = vec![
            mk_u32_const(THREEFRY2X32_PARITY, 1),
            mk_u32_const(5, 2),
            mk_u32_const(7, 3), // non-Threefry shift
            mk_test_bundle(TpuOpCode::XorBytes, vec![10, 11], 4, None),
            mk_test_bundle(TpuOpCode::XorBytes, vec![4, 1], 5, None),
            mk_test_bundle(TpuOpCode::AddS32, vec![50, 5], 6, None), // y0
            mk_test_bundle(TpuOpCode::AddS32, vec![51, 10], 7, None), // x1 + k0
            mk_test_bundle(TpuOpCode::AddS32, vec![7, 2], 8, None),  // y1
            mk_test_bundle(TpuOpCode::ShiftLeft, vec![50], 9, None), // 1-op ShiftLeft
            mk_test_bundle(TpuOpCode::ShiftLeft, vec![50, 99], 12, None), // non-const shift
            mk_test_bundle(TpuOpCode::ShiftLeft, vec![50, 3], 13, None), // shift 7 not in rotations
            // Early Concatenate before 20 rotations (`tail20` None) + 1-op Concatenate + non-matching Concatenate
            mk_test_bundle(TpuOpCode::Concatenate, vec![6], 14, None),
            mk_test_bundle(TpuOpCode::Concatenate, vec![1, 2], 15, None),
            mk_test_bundle(TpuOpCode::Concatenate, vec![6, 8], 16, None),
        ];
        // Push 20 valid shifts of `13` (wrong rotation pattern!) -> Concatenate -> then 20 canonical shifts -> Concatenate (no init_c0/c1!)
        let c13 = 200_usize;
        un_rejs.push(mk_u32_const(13, c13));
        for i in 0..20_usize {
            un_rejs.push(mk_test_bundle(
                TpuOpCode::ShiftLeft,
                vec![50, c13],
                201 + i,
                None,
            ));
        }
        un_rejs.push(mk_test_bundle(
            TpuOpCode::Concatenate,
            vec![6, 8],
            230,
            None,
        ));
        for (i, &rot) in
            (0..20_usize).filter_map(|r| THREEFRY2X32_ROTATIONS.get(r & 7).map(|v| (r, v)))
        {
            let cs = 300 + i * 2;
            un_rejs.push(mk_u32_const(rot, cs));
            un_rejs.push(mk_test_bundle(
                TpuOpCode::ShiftLeft,
                vec![50, cs],
                cs + 1,
                None,
            ));
        }
        un_rejs.push(mk_test_bundle(
            TpuOpCode::Concatenate,
            vec![6, 8],
            400,
            None,
        ));
        un_rejs.push(mk_test_bundle(
            TpuOpCode::Concatenate,
            vec![6, 8],
            401,
            None,
        ));
        let u_def = build_slot_def_map(&un_rejs);
        let mut u_cores = BTreeMap::new();
        let dummy_core = ThreefryCoreMatch {
            key_mode: PrngKeyInputMode::SplitKeyWords,
            key_operands: vec![10, 11],
            c0_slot: 12,
            c1_slot: 13,
            half_lanes: 2,
            output_elems: 4,
            iota_counters: true,
            planar_bundle_idx: 0,
            is_rolled: true,
            stream_mode: ThreefryStreamCombineMode::PlanarConcat,
            is_interleaved_split: false,
        };
        u_cores.insert(401, dummy_core.clone());
        PrngBitwiseFusionPass::find_unrolled_threefry_cores(&un_rejs, &u_def, &mut u_cores);
        assert_eq!(u_cores.len(), 1);

        // 6. Uniform / Normal / RandInt matcher rejection branches & DCE control-flow / side-effect preservation
        let mut ep_rejs = vec![
            mk_u32_const(F32_ONE_BITS, 1),
            mk_u32_const(9, 2),
            mk_u32_const(std::f32::consts::SQRT_2.to_bits(), 3),
            mk_u32_const(65_536, 4),
            // Uniform rejections: 1-op SubF32, missing bitcast_in, non-Or, 1-op Or, non-F32_ONE Or,
            // missing shr_slot, non-Shr, 1-op Shr, non-const shift, non-core bits_slot
            mk_test_bundle(TpuOpCode::SubF32, vec![10], 10, None),
            mk_test_bundle(TpuOpCode::SubF32, vec![999, 1], 11, None),
            mk_test_bundle(TpuOpCode::AddS32, vec![1, 1], 12, None),
            mk_test_bundle(TpuOpCode::SubF32, vec![12, 1], 13, None),
            mk_test_bundle(TpuOpCode::Or, vec![1], 14, None),
            mk_test_bundle(TpuOpCode::SubF32, vec![14, 1], 15, None),
            mk_test_bundle(TpuOpCode::Or, vec![2, 2], 16, None),
            mk_test_bundle(TpuOpCode::SubF32, vec![16, 1], 17, None),
            mk_test_bundle(TpuOpCode::Or, vec![998, 1], 18, None),
            mk_test_bundle(TpuOpCode::SubF32, vec![18, 1], 19, None),
            mk_test_bundle(TpuOpCode::Or, vec![12, 1], 20, None),
            mk_test_bundle(TpuOpCode::SubF32, vec![20, 1], 21, None),
            mk_test_bundle(TpuOpCode::ShiftRightLogical, vec![100], 22, None),
            mk_test_bundle(TpuOpCode::Or, vec![22, 1], 23, None),
            mk_test_bundle(TpuOpCode::SubF32, vec![23, 1], 24, None),
            mk_test_bundle(TpuOpCode::ShiftRightLogical, vec![100, 997], 25, None),
            mk_test_bundle(TpuOpCode::Or, vec![25, 1], 26, None),
            mk_test_bundle(TpuOpCode::SubF32, vec![26, 1], 27, None),
            mk_test_bundle(TpuOpCode::ShiftRightLogical, vec![996, 2], 28, None),
            mk_test_bundle(TpuOpCode::Or, vec![28, 1], 29, None),
            mk_test_bundle(TpuOpCode::SubF32, vec![29, 1], 30, None),
            // Valid u01 on slot 500 -> slot 33
            mk_test_bundle(TpuOpCode::ShiftRightLogical, vec![500, 2], 31, None),
            mk_test_bundle(TpuOpCode::Or, vec![31, 1], 32, None),
            mk_test_bundle(TpuOpCode::SubF32, vec![32, 1], 33, None),
            // Scaled uniform rejections: 1-op AddF32, non-Mul, 1-op Mul, non-u01 Mul, missing span, non-Sub, 1-op Sub, sub_min != min, non-matching MaxF32
            mk_test_bundle(TpuOpCode::AddF32, vec![33], 34, None),
            mk_test_bundle(TpuOpCode::MulF32, vec![33], 35, None),
            mk_test_bundle(TpuOpCode::AddF32, vec![35, 1], 36, None),
            mk_test_bundle(TpuOpCode::MulF32, vec![1, 2], 37, None),
            mk_test_bundle(TpuOpCode::AddF32, vec![37, 1], 38, None),
            mk_test_bundle(TpuOpCode::MulF32, vec![33, 995], 39, None),
            mk_test_bundle(TpuOpCode::AddF32, vec![39, 1], 40, None),
            mk_test_bundle(TpuOpCode::MulF32, vec![33, 12], 41, None),
            mk_test_bundle(TpuOpCode::AddF32, vec![41, 1], 42, None),
            mk_test_bundle(TpuOpCode::MulF32, vec![33, 10], 43, None),
            mk_test_bundle(TpuOpCode::AddF32, vec![43, 1], 44, None),
            mk_test_bundle(TpuOpCode::SubF32, vec![3, 2], 45, None), // sub_min = 2
            mk_test_bundle(TpuOpCode::MulF32, vec![33, 45], 46, None),
            mk_test_bundle(TpuOpCode::AddF32, vec![46, 1], 47, None), // min = 1 != 2
            mk_test_bundle(TpuOpCode::AddF32, vec![46, 2], 48, None), // valid scaled uniform!
            mk_test_bundle(TpuOpCode::MaxF32, vec![48], 49, None),    // 1-op MaxF32
            mk_test_bundle(TpuOpCode::MaxF32, vec![48, 1], 50, None), // c0 == out, c1 != min
            mk_test_bundle(TpuOpCode::MaxF32, vec![1, 48], 51, None), // c1 == out, c0 != min
            // Normal rejections: 1-op MulF32, missing erfinv_cand, non-ErfInv, empty ErfInv, non-uniform u_slot, wrong min/max bits
            mk_test_bundle(TpuOpCode::MulF32, vec![3], 52, None),
            mk_test_bundle(TpuOpCode::MulF32, vec![994, 3], 53, None),
            mk_test_bundle(TpuOpCode::MulF32, vec![12, 3], 54, None),
            mk_test_bundle(TpuOpCode::ErfInv, Vec::new(), 55, None),
            mk_test_bundle(TpuOpCode::MulF32, vec![55, 3], 56, None),
            mk_test_bundle(TpuOpCode::ErfInv, vec![993], 57, None),
            mk_test_bundle(TpuOpCode::MulF32, vec![57, 3], 58, None),
            mk_test_bundle(TpuOpCode::ErfInv, vec![33], 59, None), // u01 has min=0 != -0.99999994
            mk_test_bundle(TpuOpCode::MulF32, vec![59, 3], 60, None),
        ];
        // Add uniform with NORMAL_UNIFORM_MIN_BITS and max != 1.0 to test `const_maxval_bits == Some(F32_ONE_BITS)` F!
        ep_rejs.push(mk_u32_const(NORMAL_UNIFORM_MIN_BITS, 61));
        ep_rejs.push(mk_test_bundle(TpuOpCode::SubF32, vec![3, 61], 62, None));
        ep_rejs.push(mk_test_bundle(TpuOpCode::MulF32, vec![33, 62], 63, None));
        ep_rejs.push(mk_test_bundle(TpuOpCode::AddF32, vec![63, 61], 64, None));
        ep_rejs.push(mk_test_bundle(TpuOpCode::ErfInv, vec![64], 65, None));
        ep_rejs.push(mk_test_bundle(TpuOpCode::MulF32, vec![65, 3], 66, None));

        let mut ep_cores = BTreeMap::new();
        ep_cores.insert(500, dummy_core.clone());
        let ep_def = build_slot_def_map(&ep_rejs);
        let mut ep_unifs =
            PrngBitwiseFusionPass::find_uniform_epilogues(&ep_rejs, &ep_def, &ep_cores);
        let empty_rsh = vec![mk_test_bundle(TpuOpCode::Reshape, Vec::new(), 70, None)];
        propagate_view_aliases(&empty_rsh, &mut ep_cores);
        propagate_uniform_view_aliases(&empty_rsh, &mut ep_unifs);
        let ep_norms = PrngBitwiseFusionPass::find_normal_epilogues(&ep_rejs, &ep_def, &ep_unifs);
        assert!(ep_norms.is_empty());

        // RandInt helper rejection branches (`match_dual_stream_mod_reduction`, `match_two_way_split_parent`,
        // `peel_i32_clip`, `extract_randint_min_max_slots`, `find_randint_epilogues`, `rewrite_remaining_raw_and_split_cores`)
        let ri_rej_bundles = vec![
            mk_u32_const(65_536, 1),
            mk_test_bundle(TpuOpCode::Rem, vec![10], 2, None), // 1-op Rem
            mk_test_bundle(TpuOpCode::AddS32, vec![10, 11], 3, None), // non-Rem outer
            mk_test_bundle(TpuOpCode::AddS32, vec![10], 4, None), // 1-op Add
            mk_test_bundle(TpuOpCode::Rem, vec![4, 1], 5, None),
            mk_test_bundle(TpuOpCode::XorBytes, vec![10, 11], 6, None), // non-Add inner
            mk_test_bundle(TpuOpCode::Rem, vec![6, 1], 7, None),
            mk_test_bundle(TpuOpCode::MulF32, vec![10], 8, None), // 1-op Mul
            mk_test_bundle(TpuOpCode::Rem, vec![500], 9, None),   // 1-op lo_rem
            mk_test_bundle(TpuOpCode::Rem, vec![999, 1], 10, None), // non-core lo_rem
            mk_test_bundle(TpuOpCode::Rem, vec![500, 1], 11, None), // valid core 500 rem
            mk_test_bundle(TpuOpCode::Rem, vec![501, 1], 12, None), // non-iota core 501 rem
            mk_test_bundle(TpuOpCode::Rem, vec![502, 1], 13, None), // diff len core 502 rem
            mk_test_bundle(TpuOpCode::MulF32, vec![1, 1], 14, None), // Mul without core rem
            mk_test_bundle(TpuOpCode::MulF32, vec![1, 12], 15, None), // Mul with non-iota hi
            mk_test_bundle(TpuOpCode::MulF32, vec![1, 13], 16, None), // Mul with diff len hi
            mk_test_bundle(TpuOpCode::MulF32, vec![1, 11], 17, None), // Mul with valid hi
            mk_test_bundle(TpuOpCode::Rem, Vec::new(), 46, None), // 0-op Rem
            mk_test_bundle(TpuOpCode::MulF32, vec![999, 10], 47, None), // missing hi_rem_cand & non-core hi
            mk_test_bundle(TpuOpCode::MulF32, vec![46, 1], 48, None),   // 0-op hi_rem_b
            mk_test_bundle(TpuOpCode::AddS32, vec![47, 11], 49, None),
            mk_test_bundle(TpuOpCode::Rem, vec![49, 1], 50, None),
            mk_test_bundle(TpuOpCode::AddS32, vec![48, 11], 51, None),
            mk_test_bundle(TpuOpCode::Rem, vec![51, 1], 52, None),
            mk_test_bundle(TpuOpCode::AddS32, vec![8, 9], 18, None),
            mk_test_bundle(TpuOpCode::Rem, vec![18, 1], 19, None),
            mk_test_bundle(TpuOpCode::AddS32, vec![14, 3], 20, None), // lo_rem non-Rem
            mk_test_bundle(TpuOpCode::Rem, vec![20, 1], 21, None),
            mk_test_bundle(TpuOpCode::AddS32, vec![14, 9], 22, None), // lo_rem 1-op
            mk_test_bundle(TpuOpCode::Rem, vec![22, 1], 23, None),
            mk_test_bundle(TpuOpCode::AddS32, vec![14, 10], 24, None), // lo_rem non-core
            mk_test_bundle(TpuOpCode::Rem, vec![24, 1], 25, None),
            mk_test_bundle(TpuOpCode::AddS32, vec![14, 11], 26, None), // hi not Rem
            mk_test_bundle(TpuOpCode::Rem, vec![26, 1], 27, None),
            mk_test_bundle(TpuOpCode::AddS32, vec![15, 11], 28, None), // hi non-iota
            mk_test_bundle(TpuOpCode::Rem, vec![28, 1], 29, None),
            mk_test_bundle(TpuOpCode::AddS32, vec![17, 12], 30, None), // lo non-iota
            mk_test_bundle(TpuOpCode::Rem, vec![30, 1], 31, None),
            mk_test_bundle(TpuOpCode::AddS32, vec![16, 11], 32, None), // output_elems mismatch
            mk_test_bundle(TpuOpCode::Rem, vec![32, 1], 33, None),
            mk_test_bundle(TpuOpCode::AddS32, vec![17, 11], 34, None), // valid mod reduction!
            mk_test_bundle(TpuOpCode::Rem, vec![34, 1], 35, None),
            mk_test_bundle(TpuOpCode::AddS32, vec![35, 1], 36, None), // fails split parent in find_randint!
            // `peel_i32_clip` & `extract_randint_min_max_slots` rejections
            mk_test_bundle(TpuOpCode::MinF32, vec![1, 1], 37, None),
            mk_test_bundle(TpuOpCode::MaxF32, vec![1, 1], 38, None),
            mk_test_bundle(TpuOpCode::SubF32, vec![1], 39, None),
            mk_test_bundle(TpuOpCode::SubF32, vec![1, 4], 40, None), // lo_cand != min_raw
            mk_test_bundle(TpuOpCode::Select, vec![999, 39, 40], 41, None),
            // Split parent slice rejections
            mk_sl(vec![600], 42, 0, 1),
            mk_sl(vec![600], 43, 1, 2),
            mk_sl(vec![601], 44, 1, 2), // different parent
            mk_sl(vec![600], 45, 2, 3), // wrong start
        ];
        let randint_def_map = build_slot_def_map(&ri_rej_bundles);
        let mut randint_cores = BTreeMap::new();
        let mut c_non_iota = dummy_core.clone();
        c_non_iota.iota_counters = false;
        let mut c_len8 = dummy_core.clone();
        c_len8.output_elems = 8;
        randint_cores.insert(500, dummy_core.clone());
        randint_cores.insert(501, c_non_iota.clone());
        randint_cores.insert(502, c_len8);
        for bad_rem in [2, 3, 5, 7, 19, 21, 23, 25, 27, 29, 31, 33, 50, 52] {
            assert!(
                match_dual_stream_mod_reduction(
                    &ri_rej_bundles,
                    &randint_def_map,
                    &randint_cores,
                    bad_rem
                )
                .is_none()
            );
        }
        assert!(
            match_dual_stream_mod_reduction(&ri_rej_bundles, &randint_def_map, &randint_cores, 35)
                .is_some()
        );
        assert!(
            PrngBitwiseFusionPass::find_randint_epilogues(
                &ri_rej_bundles,
                &randint_def_map,
                &randint_cores
            )
            .is_empty()
        );
        assert_eq!(peel_i32_clip(&ri_rej_bundles, &randint_def_map, 37), 37);
        assert_eq!(peel_i32_clip(&ri_rej_bundles, &randint_def_map, 38), 38);
        assert_eq!(
            extract_randint_min_max_slots(&ri_rej_bundles, &randint_def_map, 1, 41),
            None
        );

        // `match_two_way_split_parent` rejections
        let mk_packed = |k_slot: usize| ThreefryCoreMatch {
            key_mode: PrngKeyInputMode::PackedKey2xU32,
            key_operands: vec![k_slot],
            ..dummy_core.clone()
        };
        assert!(
            match_two_way_split_parent(
                &ri_rej_bundles,
                &randint_def_map,
                &randint_cores,
                &dummy_core,
                &mk_packed(43)
            )
            .is_none()
        );
        assert!(
            match_two_way_split_parent(
                &ri_rej_bundles,
                &randint_def_map,
                &randint_cores,
                &mk_packed(42),
                &dummy_core
            )
            .is_none()
        );
        assert!(
            match_two_way_split_parent(
                &ri_rej_bundles,
                &randint_def_map,
                &randint_cores,
                &mk_packed(1),
                &mk_packed(43)
            )
            .is_none()
        );
        assert!(
            match_two_way_split_parent(
                &ri_rej_bundles,
                &randint_def_map,
                &randint_cores,
                &mk_packed(42),
                &mk_packed(1)
            )
            .is_none()
        );
        assert!(
            match_two_way_split_parent(
                &ri_rej_bundles,
                &randint_def_map,
                &randint_cores,
                &mk_packed(43),
                &mk_packed(43)
            )
            .is_none()
        );
        assert!(
            match_two_way_split_parent(
                &ri_rej_bundles,
                &randint_def_map,
                &randint_cores,
                &mk_packed(42),
                &mk_packed(45)
            )
            .is_none()
        );
        assert!(
            match_two_way_split_parent(
                &ri_rej_bundles,
                &randint_def_map,
                &randint_cores,
                &mk_packed(42),
                &mk_packed(44)
            )
            .is_none()
        );
        randint_cores.insert(600, c_non_iota);
        assert!(
            match_two_way_split_parent(
                &ri_rej_bundles,
                &randint_def_map,
                &randint_cores,
                &mk_packed(42),
                &mk_packed(43)
            )
            .is_none()
        );
        let mut c_hl3 = dummy_core.clone();
        c_hl3.half_lanes = 3;
        randint_cores.insert(600, c_hl3);
        assert!(
            match_two_way_split_parent(
                &ri_rej_bundles,
                &randint_def_map,
                &randint_cores,
                &mk_packed(42),
                &mk_packed(43)
            )
            .is_none()
        );

        // 7. `eliminate_dead_bundles` & `collect_read_slots_recursive`:
        //    empty `output_slots`, side-effecting `Outfeed`, live `While` (`while_cond_slot`, `while_body_slots`, `sub_computations`),
        //    and live `Case` (`conditional_result_slots`, `branch_output_slots`).
        let mut dce_vec = vec![mk_u32_const(1, 0), mk_u32_const(2, 1)];
        eliminate_dead_bundles(&mut dce_vec, &[]);
        assert_eq!(dce_vec.len(), 2);

        let mut live_w = mk_test_bundle(TpuOpCode::While, vec![0], 10, None);
        live_w.attrs.while_state_slots = vec![10, 11];
        live_w.attrs.while_cond_slot = Some(1);
        live_w.attrs.while_body_slots = vec![2];
        live_w.attrs.sub_computations =
            vec![vec![mk_test_bundle(TpuOpCode::NegF32, vec![3], 12, None)]];

        let mut live_case = mk_test_bundle(TpuOpCode::Conditional, vec![0], 20, None);
        live_case.attrs.conditional_result_slots = vec![20, 21];
        live_case.attrs.branch_output_slots = vec![vec![4]];

        let side_eff = mk_test_bundle(TpuOpCode::Outfeed, vec![5], 30, None);
        let mut dce_cf = vec![
            mk_u32_const(10, 0),
            mk_u32_const(20, 1),
            mk_u32_const(30, 2),
            mk_u32_const(40, 3),
            mk_u32_const(50, 4),
            mk_u32_const(60, 5),
            mk_u32_const(99, 6), // dead!
            live_w,
            live_case,
            side_eff,
        ];
        eliminate_dead_bundles(&mut dce_cf, &[11, 21]);
        assert_eq!(dce_cf.len(), 9);
        assert!(!dce_cf.iter().any(|b| b.output_slot == 6));

        // 8. Final 100% line & branch closure across AST inspection, rolled While rejections,
        //    is_same_kind_convert, key/counter/round20/randint helpers, and visited diamond Select
        let make_ast_op = |op_kind: AstOpKind, mnemonic: &str| AstOperation {
            results: Vec::new(),
            dialect: crate::compiler::ast::DialectKind::Chlo,
            mnemonic: String::from(mnemonic),
            op_kind,
            operands: Vec::new(),
            attributes: BTreeMap::new(),
            regions: Vec::new(),
            successors: Vec::new(),
            signature: crate::compiler::ast::AstFunctionType {
                inputs: Vec::new(),
                results: Vec::new(),
            },
            location: None,
            span: crate::compiler::lexer::TokenSpan::default(),
        };
        let ast_mod = AstModule {
            top_level_operations: vec![
                make_ast_op(AstOpKind::HardwareOp(TpuOpCode::ErfInv), "erf_inv"),
                make_ast_op(AstOpKind::HardwareOp(TpuOpCode::ErfInv), "erfinv"),
                make_ast_op(AstOpKind::ChloDecomposable(String::from("erfc")), "erfc"),
            ],
            ..AstModule::default()
        };
        let ast_rep = PrngBitwiseFusionPass::inspect_ast_module(&ast_mod);
        assert!(ast_rep.contains(PrngAstAnalysis::ERF_INV_EPILOGUE));

        // `is_same_kind_convert` with `output_shape: None`, `S32 -> F32`, and `F32 -> S32`
        let conv_no_out = mk_test_bundle(TpuOpCode::Convert, vec![0], 1, None);
        assert!(is_same_kind_convert(&conv_no_out));
        let mut conv_int_to_f32 = mk_test_bundle(
            TpuOpCode::Convert,
            vec![0],
            1,
            Some(mk_test_shape(ElementType::F32, &[4])),
        );
        conv_int_to_f32.attrs.input_shapes = vec![mk_test_shape(ElementType::S32, &[4])];
        assert!(!is_same_kind_convert(&conv_int_to_f32));
        let mut conv_f32_to_int = mk_test_bundle(
            TpuOpCode::Convert,
            vec![0],
            1,
            Some(mk_test_shape(ElementType::S32, &[4])),
        );
        conv_f32_to_int.attrs.input_shapes = vec![mk_test_shape(ElementType::F32, &[4])];
        assert!(!is_same_kind_convert(&conv_f32_to_int));

        // `resolve_key_source`, `match_prng_key_from_seed`, `recognize_iota_planar_counters`
        let mut key_bundles = vec![
            mk_u32_const(32, 1),
            mk_test_bundle(TpuOpCode::Iota, Vec::new(), 2, None),
            mk_sl(vec![100], 10, 0, 1),
            mk_sl(vec![100], 11, 1, 3), // slice_limits != [2]
            mk_sl(vec![101], 12, 1, 2), // src0 != src1
            mk_test_bundle(TpuOpCode::ShiftRightLogical, vec![200, 1], 20, None),
            mk_test_bundle(TpuOpCode::SubF32, vec![200, 1], 21, None), // lo_b != And
            mk_test_bundle(TpuOpCode::Concatenate, vec![20, 21], 22, None),
            mk_test_bundle(TpuOpCode::And, vec![200], 23, None), // 1-op And
            mk_test_bundle(TpuOpCode::Concatenate, vec![20, 23], 24, None),
            mk_sl(vec![2], 30, 0, 2),
            mk_sl(vec![2], 31, 2, 5), // slice_limits != [m * 2]
        ];
        let key_def = build_slot_def_map(&key_bundles);
        assert_eq!(
            resolve_key_source(&key_bundles, &key_def, 10, 11).0,
            PrngKeyInputMode::SplitKeyWords
        );
        assert_eq!(
            resolve_key_source(&key_bundles, &key_def, 10, 12).0,
            PrngKeyInputMode::SplitKeyWords
        );
        assert_eq!(match_prng_key_from_seed(&key_bundles, &key_def, 22), None);
        assert_eq!(match_prng_key_from_seed(&key_bundles, &key_def, 24), None);
        assert_eq!(
            recognize_iota_planar_counters(&key_bundles, &key_def, 30, 31),
            None
        );

        // `match_unrolled_round20_outputs`: non-Add y0 and non-Add y1
        key_bundles.push(mk_test_bundle(TpuOpCode::SubF32, vec![1, 2], 40, None));
        key_bundles.push(mk_test_bundle(TpuOpCode::AddS32, vec![1, 50], 41, None));
        key_bundles.push(mk_test_bundle(TpuOpCode::SubF32, vec![1, 2], 42, None));
        let key_def2 = build_slot_def_map(&key_bundles);
        let mut ks2_map = BTreeMap::new();
        ks2_map.insert(50, (100, 101));
        assert_eq!(
            match_unrolled_round20_outputs(&key_bundles, &key_def2, &ks2_map, 40, 42),
            None
        );
        assert_eq!(
            match_unrolled_round20_outputs(&key_bundles, &key_def2, &ks2_map, 41, 42),
            None
        );

        // `match_dual_stream_mod_reduction`: undef mul_cand / lo_rem_cand (`L1581-1582`, `L1590-1591`)
        let mod_undef = vec![
            mk_u32_const(65_536, 1),
            mk_test_bundle(TpuOpCode::MulF32, vec![1, 1], 2, None),
            mk_test_bundle(TpuOpCode::AddS32, vec![999, 2], 3, None),
            mk_test_bundle(TpuOpCode::Rem, vec![3, 1], 4, None),
        ];
        let mod_def = build_slot_def_map(&mod_undef);
        assert!(match_dual_stream_mod_reduction(&mod_undef, &mod_def, &randint_cores, 4).is_none());

        // `peel_i32_clip` 1-op MinF32 / 1-op MaxF32 & `extract_randint_min_max_slots` diamond Select + `find_randint_epilogues` None min/max
        let clip_and_diamond = vec![
            mk_test_bundle(TpuOpCode::MinF32, vec![900], 10, None),
            mk_test_bundle(TpuOpCode::MaxF32, vec![900], 11, None),
            mk_test_bundle(TpuOpCode::SubF32, vec![901, 902], 12, None),
            mk_test_bundle(TpuOpCode::Select, vec![903, 12, 12], 13, None),
        ];
        let cd_def = build_slot_def_map(&clip_and_diamond);
        assert_eq!(peel_i32_clip(&clip_and_diamond, &cd_def, 10), 10);
        assert_eq!(peel_i32_clip(&clip_and_diamond, &cd_def, 11), 11);
        assert_eq!(
            extract_randint_min_max_slots(&clip_and_diamond, &cd_def, 900, 13),
            None
        );

        // Full `find_randint_epilogues` hitting `extract_randint_min_max_slots -> None` (`L830-833`)
        let mut ri_bad_minmax = vec![
            mk_u32_const(65_536, 1),
            mk_sl(vec![700], 2, 0, 1),
            mk_sl(vec![700], 3, 1, 2),
            mk_test_bundle(TpuOpCode::Rem, vec![701, 950], 4, None),
            mk_test_bundle(TpuOpCode::Rem, vec![702, 950], 5, None),
            mk_test_bundle(TpuOpCode::MulF32, vec![4, 1], 6, None),
            mk_test_bundle(TpuOpCode::AddS32, vec![6, 5], 7, None),
            mk_test_bundle(TpuOpCode::Rem, vec![7, 950], 8, None),
            mk_test_bundle(TpuOpCode::AddS32, vec![8, 960], 9, None),
        ];
        let ri_bm_def = build_slot_def_map(&ri_bad_minmax);
        let mut ri_bm_cores = BTreeMap::new();
        let mut split_p = dummy_core.clone();
        split_p.half_lanes = 2;
        split_p.iota_counters = true;
        let mut hi_c = dummy_core.clone();
        hi_c.key_mode = PrngKeyInputMode::PackedKey2xU32;
        hi_c.key_operands = vec![2];
        let mut lo_c = dummy_core.clone();
        lo_c.key_mode = PrngKeyInputMode::PackedKey2xU32;
        lo_c.key_operands = vec![3];
        ri_bm_cores.insert(700, split_p);
        ri_bm_cores.insert(701, hi_c);
        ri_bm_cores.insert(702, lo_c);
        assert!(
            PrngBitwiseFusionPass::find_randint_epilogues(&ri_bad_minmax, &ri_bm_def, &ri_bm_cores)
                .is_empty()
        );
        let _ = &mut ri_bad_minmax;

        // Rolled `While` rejections: rot0, rot1, trip_count!=5 (with non-Constant in cond), bad parity_xor (`L1174`), bad c0 (`L445`), bad c1 (`L449`)
        let mk_u32_vec_const = |vals: &[u32], out: usize| {
            let mut b = mk_test_bundle(TpuOpCode::Constant, Vec::new(), out, None);
            b.attrs.constant_bytes = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            b
        };
        let mut valid_cond = mk_test_bundle(TpuOpCode::While, Vec::new(), 99, None);
        valid_cond.attrs.while_state_slots = vec![0; 9];
        valid_cond.attrs.sub_computations = vec![vec![
            mk_test_bundle(TpuOpCode::CompareLt, vec![0, 1], 2, None),
            mk_u32_const(5, 1),
        ]];
        let mut bad_cond = valid_cond.clone();
        bad_cond.attrs.sub_computations = vec![vec![mk_test_bundle(
            TpuOpCode::CompareLt,
            vec![0, 1],
            2,
            None,
        )]];

        let base_rolled = vec![
            mk_u32_const(0, 1),                                            // init_iter = 0
            mk_u32_const(THREEFRY2X32_PARITY, 2),                          // parity const
            mk_u32_vec_const(&THREEFRY_ROT_EVEN, 3),                       // rot0
            mk_u32_vec_const(&THREEFRY_ROT_ODD, 4),                        // rot1
            mk_u32_vec_const(&[1, 2, 3, 4], 5),                            // wrong rot
            mk_test_bundle(TpuOpCode::XorBytes, vec![100, 101], 6, None),  // k0 ^ k1
            mk_test_bundle(TpuOpCode::XorBytes, vec![6, 2], 7, None),      // ks2 valid
            mk_test_bundle(TpuOpCode::XorBytes, vec![100, 102], 8, None),  // k0 ^ wrong_k
            mk_test_bundle(TpuOpCode::XorBytes, vec![8, 2], 9, None),      // ks2 wrong k1 (`L1174`)
            mk_test_bundle(TpuOpCode::AddS32, vec![200, 100], 10, None),   // init_x0 valid
            mk_test_bundle(TpuOpCode::AddS32, vec![201, 101], 11, None),   // init_x1 valid
            mk_test_bundle(TpuOpCode::SubF32, vec![200, 100], 12, None),   // bad init_x
            mk_test_bundle(TpuOpCode::XorBytes, vec![101, 102], 13, None), // k1 ^ wrong_k
            mk_test_bundle(TpuOpCode::XorBytes, vec![13, 2], 14, None),    // ks2 wrong k0 (`L1174`)
        ];
        for (r0, r1, ks2, x0, x1, use_bad_cond) in [
            (5, 4, 7, 10, 11, false),  // bad rot0 (`L436`)
            (3, 5, 7, 10, 11, false),  // bad rot1 (`L437`)
            (3, 4, 7, 10, 11, true),   // bad trip_count (`L438`, `L1120`)
            (3, 4, 9, 10, 11, false),  // bad parity_xor k1 (`L439`, `L1174:19`)
            (3, 4, 14, 10, 11, false), // bad parity_xor k0 (`L439`, `L1174:47`)
            (3, 4, 7, 12, 11, false),  // bad c0 (`L443-445`)
            (3, 4, 7, 10, 12, false),  // bad c1 (`L447-449`)
        ] {
            let mut seq = base_rolled.clone();
            let mut w = if use_bad_cond {
                bad_cond.clone()
            } else {
                valid_cond.clone()
            };
            w.operand_slots = vec![1, 90, x0, x1, 101, ks2, 100, r0, r1];
            seq.push(w);
            let r_def = build_slot_def_map(&seq);
            let mut r_cores = BTreeMap::new();
            PrngBitwiseFusionPass::find_rolled_threefry_cores(&seq, &r_def, &mut r_cores);
            assert!(r_cores.is_empty());
        }
    }

    /// Exercises non-`Concatenate`, mismatched-operand, non-`Slice`, and truncated-CSR consumer lookup guards.
    #[test]
    fn test_planar_consumer_and_uniform_clamp_csr_guard_branches() {
        let mk_slice = |ops: Vec<usize>, out: usize, start: usize, limit: usize| {
            let mut b = mk_test_bundle(TpuOpCode::Slice, ops, out, None);
            b.attrs.slice_starts = vec![start];
            b.attrs.slice_limits = vec![limit];
            b
        };
        let bundles = vec![
            mk_test_bundle(TpuOpCode::Iota, Vec::new(), 1, None),
            mk_u32_const(0, 2),
            mk_test_bundle(TpuOpCode::Concatenate, vec![1, 2], 3, None),
            mk_slice(vec![3], 4, 0, 2),
            mk_slice(vec![3], 5, 2, 4),
            mk_test_bundle(TpuOpCode::AddS32, vec![6, 7], 8, None),
            mk_test_bundle(TpuOpCode::Concatenate, vec![6, 99], 9, None),
            mk_test_bundle(
                TpuOpCode::Concatenate,
                vec![6, 7],
                10,
                Some(mk_test_shape(ElementType::U32, &[4])),
            ),
            mk_test_bundle(TpuOpCode::AddS32, vec![10, 1], 11, None),
            mk_slice(vec![10, 1], 12, 0, 3),
            mk_slice(vec![10], 13, 0, 3),
        ];
        let def_map = build_slot_def_map(&bundles);
        let mut cores = BTreeMap::new();
        register_planar_consumers(&bundles, &def_map, 20, 21, 4, 5, 6, 7, false, &mut cores);
        assert!(cores.contains_key(&10));
        assert!(cores.contains_key(&13));

        let mut truncated_cores = BTreeMap::new();
        register_planar_consumers(
            bundles.get(..10).unwrap_or(&[]),
            &def_map,
            20,
            21,
            4,
            5,
            6,
            7,
            false,
            &mut truncated_cores,
        );
        assert!(truncated_cores.contains_key(&10));
        assert!(!truncated_cores.contains_key(&13));

        let mut empty_cores = BTreeMap::new();
        register_planar_consumers(&[], &def_map, 20, 21, 4, 5, 6, 7, false, &mut empty_cores);
        assert!(empty_cores.is_empty());

        let base_core = ThreefryCoreMatch {
            key_mode: PrngKeyInputMode::SplitKeyWords,
            key_operands: vec![20, 21],
            c0_slot: 4,
            c1_slot: 5,
            half_lanes: 2,
            output_elems: 4,
            iota_counters: false,
            planar_bundle_idx: 0,
            is_rolled: false,
            stream_mode: ThreefryStreamCombineMode::PlanarConcat,
            is_interleaved_split: false,
        };
        let mut u01_map = BTreeMap::new();
        u01_map.insert(30, (base_core, 9_u32));
        let u_bundles = vec![
            mk_test_bundle(TpuOpCode::SubF32, vec![21, 20], 10, None),
            mk_test_bundle(TpuOpCode::MulF32, vec![30, 10], 11, None),
            mk_test_bundle(TpuOpCode::AddF32, vec![11, 20], 12, None),
            mk_test_bundle(TpuOpCode::MaxF32, vec![12, 20], 13, None),
        ];
        let u_def = build_slot_def_map(&u_bundles);
        let mut uniforms = BTreeMap::new();
        PrngBitwiseFusionPass::extend_scaled_uniform_matches(
            u_bundles.get(..3).unwrap_or(&[]),
            &u_def,
            &u01_map,
            &mut uniforms,
        );
        assert!(uniforms.contains_key(&12));
        assert!(!uniforms.contains_key(&13));
    }

    /// Exercises all branches of `const_u32_scalar` (`S64`/`U64`), `extract_erfinv_input_slot`,
    /// `peel_mul_one_iota`, `recognize_iota_partitionable_counters`, `XorBytes` / `dim=1` `Concatenate`
    /// consumers, and `match_two_way_split_parent` `stream_mode` checks.
    #[test]
    fn test_partitionable_xor_counters_inlined_erfinv_and_split_branches() {
        let mut c64_one = mk_test_bundle(
            TpuOpCode::Constant,
            Vec::new(),
            1,
            Some(mk_test_shape(ElementType::U64, &[2])),
        );
        c64_one.attrs.constant_bytes = [1_u64.to_le_bytes(), 1_u64.to_le_bytes()].concat();
        let mut c64_32 = mk_test_bundle(
            TpuOpCode::Constant,
            Vec::new(),
            2,
            Some(mk_test_shape(ElementType::S64, &[])),
        );
        c64_32.attrs.constant_bytes = 32_i64.to_le_bytes().to_vec();
        let mut c64_mixed = mk_test_bundle(
            TpuOpCode::Constant,
            Vec::new(),
            3,
            Some(mk_test_shape(ElementType::U64, &[2])),
        );
        c64_mixed.attrs.constant_bytes = [1_u64.to_le_bytes(), 2_u64.to_le_bytes()].concat();
        let mut c64_big = mk_test_bundle(
            TpuOpCode::Constant,
            Vec::new(),
            4,
            Some(mk_test_shape(ElementType::U64, &[])),
        );
        c64_big.attrs.constant_bytes = u64::MAX.to_le_bytes().to_vec();
        let mut c64_short = mk_test_bundle(
            TpuOpCode::Constant,
            Vec::new(),
            5,
            Some(mk_test_shape(ElementType::U64, &[])),
        );
        c64_short.attrs.constant_bytes = vec![1, 2, 3];

        let iota_a = mk_test_bundle(
            TpuOpCode::Iota,
            Vec::new(),
            6,
            Some(mk_test_shape(ElementType::U64, &[4])),
        );
        let iota_b = mk_test_bundle(TpuOpCode::Iota, Vec::new(), 7, None);
        let mul_1_left = mk_test_bundle(TpuOpCode::MulF32, vec![1, 6], 8, None);
        let mul_1_right = mk_test_bundle(TpuOpCode::MulF32, vec![6, 1], 9, None);
        let mul_non1 = mk_test_bundle(TpuOpCode::MulF32, vec![2, 6], 10, None);
        let shr_ok = mk_test_bundle(TpuOpCode::ShiftRightLogical, vec![8, 2], 11, None);
        let shr_bad_sh = mk_test_bundle(TpuOpCode::ShiftRightLogical, vec![8, 1], 12, None);
        let shr_1op = mk_test_bundle(TpuOpCode::ShiftRightLogical, vec![8], 13, None);
        let shr_other_iota = mk_test_bundle(TpuOpCode::ShiftRightLogical, vec![7, 2], 14, None);
        let shr_non_iota = mk_test_bundle(TpuOpCode::ShiftRightLogical, vec![10, 2], 15, None);

        let nan_c = mk_u32_const(0x7FC0_0000, 20);
        let inf_c = mk_u32_const(0x7F80_0000, 21);
        let one_f = mk_u32_const(F32_ONE_BITS, 22);
        let mul_inf_rhs = mk_test_bundle(TpuOpCode::MulF32, vec![50, 21], 23, None);
        let mul_inf_lhs = mk_test_bundle(TpuOpCode::MulF32, vec![21, 50], 24, None);
        let mul_no_inf = mk_test_bundle(TpuOpCode::MulF32, vec![50, 22], 25, None);
        let mul_1op = mk_test_bundle(TpuOpCode::MulF32, vec![50], 26, None);
        let sel_inner_rhs = mk_test_bundle(TpuOpCode::Select, vec![51, 23, 52], 27, None);
        let sel_inner_lhs = mk_test_bundle(TpuOpCode::Select, vec![51, 24, 52], 28, None);
        let sel_inner_noinf = mk_test_bundle(TpuOpCode::Select, vec![51, 25, 52], 29, None);
        let sel_inner_1opmul = mk_test_bundle(TpuOpCode::Select, vec![51, 26, 52], 30, None);
        let sel_inner_nonmul = mk_test_bundle(TpuOpCode::Select, vec![51, 6, 52], 31, None);
        let sel_inner_missing = mk_test_bundle(TpuOpCode::Select, vec![51, 99, 52], 32, None);
        let sel_inner_2op = mk_test_bundle(TpuOpCode::Select, vec![51, 23], 33, None);
        let sel_outer_rhs = mk_test_bundle(TpuOpCode::Select, vec![51, 20, 27], 34, None);
        let sel_outer_lhs = mk_test_bundle(TpuOpCode::Select, vec![51, 20, 28], 35, None);
        let sel_outer_noinf = mk_test_bundle(TpuOpCode::Select, vec![51, 20, 29], 36, None);
        let sel_outer_1opmul = mk_test_bundle(TpuOpCode::Select, vec![51, 20, 30], 37, None);
        let sel_outer_nonmul = mk_test_bundle(TpuOpCode::Select, vec![51, 20, 31], 38, None);
        let sel_outer_missmul = mk_test_bundle(TpuOpCode::Select, vec![51, 20, 32], 39, None);
        let sel_outer_2op_in = mk_test_bundle(TpuOpCode::Select, vec![51, 20, 33], 40, None);
        let sel_outer_nonsel_in = mk_test_bundle(TpuOpCode::Select, vec![51, 20, 6], 41, None);
        let sel_outer_miss_in = mk_test_bundle(TpuOpCode::Select, vec![51, 20, 99], 42, None);
        let sel_outer_not_nan = mk_test_bundle(TpuOpCode::Select, vec![51, 22, 27], 43, None);
        let sel_outer_2op = mk_test_bundle(TpuOpCode::Select, vec![51, 20], 44, None);
        let erfinv_empty = mk_test_bundle(TpuOpCode::ErfInv, Vec::new(), 45, None);
        let erfinv_ok = mk_test_bundle(TpuOpCode::ErfInv, vec![50], 46, None);

        // Consumers of `(y0=60, y1=61)`: `XorBytes([60,61])`, `XorBytes([61,60])` (via `y0` direct),
        // `BroadcastInDim(60)->62`, `BroadcastInDim(61)->63`, `Concatenate([62,63], dim=1)->64`,
        // `Concatenate([62,50], dim=1)->65` (mismatch y1), `Concatenate([62], dim=1)->66` (1-op)
        let bcast_y0 = mk_test_bundle(TpuOpCode::BroadcastInDim, vec![60], 62, None);
        let bcast_y1 = mk_test_bundle(TpuOpCode::BroadcastInDim, vec![61], 63, None);
        let mut cat_split = mk_test_bundle(
            TpuOpCode::Concatenate,
            vec![62, 63],
            64,
            Some(mk_test_shape(ElementType::U32, &[4, 2])),
        );
        cat_split.attrs.concat_dim = 1;
        let mut cat_split_no_shape = mk_test_bundle(TpuOpCode::Concatenate, vec![62, 63], 65, None);
        cat_split_no_shape.attrs.concat_dim = 1;
        let mut cat_split_bady1 = mk_test_bundle(TpuOpCode::Concatenate, vec![62, 50], 66, None);
        cat_split_bady1.attrs.concat_dim = 1;
        let mut cat_split_1op = mk_test_bundle(TpuOpCode::Concatenate, vec![62], 67, None);
        cat_split_1op.attrs.concat_dim = 1;
        let xor_01 = mk_test_bundle(
            TpuOpCode::XorBytes,
            vec![60, 61],
            68,
            Some(mk_test_shape(ElementType::U32, &[4])),
        );
        let xor_10 = mk_test_bundle(TpuOpCode::XorBytes, vec![61, 60], 69, None);
        let xor_bad = mk_test_bundle(TpuOpCode::XorBytes, vec![60, 50], 70, None);

        let mut bundles = vec![
            c64_one,
            c64_32,
            c64_mixed,
            c64_big,
            c64_short,
            iota_a,
            iota_b,
            mul_1_left,
            mul_1_right,
            mul_non1,
            shr_ok,
            shr_bad_sh,
            shr_1op,
            shr_other_iota,
            shr_non_iota,
            nan_c,
            inf_c,
            one_f,
            mul_inf_rhs,
            mul_inf_lhs,
            mul_no_inf,
            mul_1op,
            sel_inner_rhs,
            sel_inner_lhs,
            sel_inner_noinf,
            sel_inner_1opmul,
            sel_inner_nonmul,
            sel_inner_missing,
            sel_inner_2op,
            sel_outer_rhs,
            sel_outer_lhs,
            sel_outer_noinf,
            sel_outer_1opmul,
            sel_outer_nonmul,
            sel_outer_missmul,
            sel_outer_2op_in,
            sel_outer_nonsel_in,
            sel_outer_miss_in,
            sel_outer_not_nan,
            sel_outer_2op,
            erfinv_empty,
            erfinv_ok,
            bcast_y0,
            bcast_y1,
            cat_split,
            cat_split_no_shape,
            cat_split_bady1,
            cat_split_1op,
            xor_01,
            xor_10,
            xor_bad,
        ];
        let def_map = build_slot_def_map(&bundles);

        assert_eq!(const_u32_scalar(&bundles, &def_map, 1), Some(1));
        assert_eq!(const_u32_scalar(&bundles, &def_map, 2), Some(32));
        assert_eq!(const_u32_scalar(&bundles, &def_map, 3), None);
        assert_eq!(const_u32_scalar(&bundles, &def_map, 4), None);
        assert_eq!(const_u32_scalar(&bundles, &def_map, 5), None);
        assert_eq!(const_u32_scalar(&bundles, &def_map, 6), None);
        assert_eq!(const_u32_scalar(&bundles, &def_map, 999), None);

        assert_eq!(peel_mul_one_iota(&bundles, &def_map, 8), Some((6, 4)));
        assert_eq!(peel_mul_one_iota(&bundles, &def_map, 9), Some((6, 4)));
        assert_eq!(peel_mul_one_iota(&bundles, &def_map, 7), Some((7, 1)));
        assert_eq!(peel_mul_one_iota(&bundles, &def_map, 10), None);
        assert_eq!(peel_mul_one_iota(&bundles, &def_map, 999), None);

        assert_eq!(
            recognize_iota_partitionable_counters(&bundles, &def_map, 11, 9),
            Some(4)
        );
        assert_eq!(
            recognize_iota_partitionable_counters(&bundles, &def_map, 12, 9),
            None
        );
        assert_eq!(
            recognize_iota_partitionable_counters(&bundles, &def_map, 13, 9),
            None
        );
        assert_eq!(
            recognize_iota_partitionable_counters(&bundles, &def_map, 14, 9),
            None
        );
        assert_eq!(
            recognize_iota_partitionable_counters(&bundles, &def_map, 15, 9),
            None
        );
        assert_eq!(
            recognize_iota_partitionable_counters(&bundles, &def_map, 6, 9),
            None
        );
        assert_eq!(
            recognize_iota_partitionable_counters(&bundles, &def_map, 999, 9),
            None
        );
        assert_eq!(
            recognize_iota_partitionable_counters(&bundles, &def_map, 11, 10),
            None
        );

        for (slot, expected) in [
            (34, Some(50)),
            (35, Some(50)),
            (36, None),
            (37, None),
            (38, None),
            (39, None),
            (40, None),
            (41, None),
            (42, None),
            (43, None),
            (44, None),
            (45, None),
            (46, Some(50)),
            (6, None),
        ] {
            let b = def_bundle(&bundles, &def_map, slot);
            assert!(b.is_some());
            if let Some(eb) = b {
                assert_eq!(extract_erfinv_input_slot(&bundles, &def_map, eb), expected);
            }
        }

        let mut cores_iota = BTreeMap::new();
        register_planar_consumers(
            &bundles,
            &def_map,
            80,
            81,
            11,
            9,
            60,
            61,
            false,
            &mut cores_iota,
        );
        assert!(cores_iota.contains_key(&64));
        assert!(cores_iota.contains_key(&65));
        assert!(cores_iota.contains_key(&68));
        assert!(cores_iota.contains_key(&69));
        assert!(!cores_iota.contains_key(&66));
        assert!(!cores_iota.contains_key(&67));
        assert!(!cores_iota.contains_key(&70));

        let mut cores_explicit = BTreeMap::new();
        register_planar_consumers(
            &bundles,
            &def_map,
            80,
            81,
            90,
            91,
            60,
            61,
            false,
            &mut cores_explicit,
        );
        assert!(cores_explicit.contains_key(&64));
        assert!(cores_explicit.contains_key(&68));

        let mut claimed = BTreeSet::new();
        let mut rep = PrngFusionReport::default();
        PrngBitwiseFusionPass::rewrite_remaining_raw_and_split_cores(
            &mut bundles,
            &cores_iota,
            &mut claimed,
            &mut rep,
        );
        assert!(rep.key_splits_fused >= 1);
        let mut claimed_exp = BTreeSet::new();
        PrngBitwiseFusionPass::rewrite_remaining_raw_and_split_cores(
            &mut bundles,
            &cores_explicit,
            &mut claimed_exp,
            &mut rep,
        );

        // `match_two_way_split_parent` stream_mode mismatch checks
        let mut sl0 = mk_test_bundle(TpuOpCode::Slice, vec![100], 101, None);
        sl0.attrs.slice_starts = vec![0, 0];
        let mut sl1 = mk_test_bundle(TpuOpCode::Slice, vec![100], 102, None);
        sl1.attrs.slice_starts = vec![1, 0];
        let sm_bundles = vec![sl0, sl1];
        let sm_def = build_slot_def_map(&sm_bundles);
        let parent_core = ThreefryCoreMatch {
            key_mode: PrngKeyInputMode::ScalarSeed,
            key_operands: vec![99],
            c0_slot: 0,
            c1_slot: 0,
            half_lanes: 2,
            output_elems: 4,
            iota_counters: true,
            planar_bundle_idx: 0,
            is_rolled: false,
            stream_mode: ThreefryStreamCombineMode::PartitionableXor,
            is_interleaved_split: true,
        };
        let mut sm_cores = BTreeMap::new();
        sm_cores.insert(100, parent_core.clone());
        let hi_px = ThreefryCoreMatch {
            key_mode: PrngKeyInputMode::PackedKey2xU32,
            key_operands: vec![101],
            ..parent_core
        };
        let lo_px = ThreefryCoreMatch {
            key_mode: PrngKeyInputMode::PackedKey2xU32,
            key_operands: vec![102],
            ..parent_core
        };
        let mut hi_planar = hi_px.clone();
        hi_planar.stream_mode = ThreefryStreamCombineMode::PlanarConcat;
        let mut lo_planar = lo_px.clone();
        lo_planar.stream_mode = ThreefryStreamCombineMode::PlanarConcat;
        assert!(
            match_two_way_split_parent(&sm_bundles, &sm_def, &sm_cores, &hi_px, &lo_px).is_some()
        );
        assert!(
            match_two_way_split_parent(&sm_bundles, &sm_def, &sm_cores, &hi_planar, &lo_px)
                .is_none()
        );
        assert!(
            match_two_way_split_parent(&sm_bundles, &sm_def, &sm_cores, &hi_px, &lo_planar)
                .is_none()
        );

        // Cover remaining defensive guard branches in `const_u32_scalar`,
        // `extract_erfinv_input_slot`, `peel_mul_one_iota`,
        // `recognize_iota_partitionable_counters`, and `register_planar_consumers`.
        let mut nan_const = mk_test_bundle(TpuOpCode::Constant, Vec::new(), 1, None);
        nan_const.attrs.constant_bytes = f32::NAN.to_le_bytes().to_vec();
        let empty_const = mk_test_bundle(TpuOpCode::Constant, Vec::new(), 0, None);
        let non_sel_inner = mk_test_bundle(TpuOpCode::Clamp, vec![0, 0, 0], 2, None);
        let outer_bad_inner = mk_test_bundle(TpuOpCode::Select, vec![0, 1, 2], 3, None);
        let non_mul = mk_test_bundle(TpuOpCode::AddF32, vec![0, 0], 4, None);
        let sel_bad_mul = mk_test_bundle(TpuOpCode::Select, vec![0, 4, 0], 5, None);
        let outer_bad_mul = mk_test_bundle(TpuOpCode::Select, vec![0, 1, 5], 6, None);
        let unary_mul = mk_test_bundle(TpuOpCode::MulF32, vec![0], 7, None);
        let iota_b = mk_test_bundle(
            TpuOpCode::Iota,
            Vec::new(),
            8,
            Some(mk_test_shape(ElementType::U64, &[4])),
        );
        let non_shr_b = mk_test_bundle(TpuOpCode::AddS32, vec![8, 0], 9, None);
        let y0_b = mk_test_bundle(TpuOpCode::Identity, vec![8], 10, None);
        let y1_b = mk_test_bundle(TpuOpCode::Identity, vec![8], 11, None);
        let mut rev_cat_dim1 = mk_test_bundle(
            TpuOpCode::Concatenate,
            vec![11, 10],
            12,
            Some(mk_test_shape(ElementType::U32, &[4, 2])),
        );
        rev_cat_dim1.attrs.concat_dim = 1;
        let guard_bs = vec![
            empty_const,
            nan_const,
            non_sel_inner,
            outer_bad_inner.clone(),
            non_mul,
            sel_bad_mul,
            outer_bad_mul.clone(),
            unary_mul,
            iota_b,
            non_shr_b,
            y0_b,
            y1_b,
            rev_cat_dim1,
        ];
        let guard_def = build_slot_def_map(&guard_bs);
        assert_eq!(const_u32_scalar(&guard_bs, &guard_def, 0), None);
        assert_eq!(
            extract_erfinv_input_slot(&guard_bs, &guard_def, &outer_bad_inner),
            None
        );
        assert_eq!(
            extract_erfinv_input_slot(&guard_bs, &guard_def, &outer_bad_mul),
            None
        );
        assert_eq!(peel_mul_one_iota(&guard_bs, &guard_def, 7), None);
        assert_eq!(
            recognize_iota_partitionable_counters(&guard_bs, &guard_def, 9, 8),
            None
        );
        let mut rev_cores = BTreeMap::new();
        register_planar_consumers(
            &guard_bs,
            &guard_def,
            0,
            0,
            8,
            8,
            10,
            11,
            false,
            &mut rev_cores,
        );
        assert!(rev_cores.is_empty());
    }
}
