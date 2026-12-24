//! `Threefry2x32` / `Philox4x32-10` bundle pattern matchers, rewriters, and dead-bundle DCE.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Builds a flat `O(N)` [`SsaSlotDefUseCsr`] table from defined and consumed register slots.
///
/// # Arguments
///
/// * `bundles` - Slice of [`TpuInstructionBundle`]s.
pub(super) fn build_slot_def_map(bundles: &[TpuInstructionBundle]) -> SsaSlotDefUseCsr {
    SsaSlotDefUseCsr::from_bundles(bundles)
}

/// Looks up the defining [`TpuInstructionBundle`] for `slot` via `def_map` in `O(1)` time.
///
/// # Arguments
///
/// * `bundles` - Slice of [`TpuInstructionBundle`]s.
/// * `def_map` - Flat [`SsaSlotDefUseCsr`] def-use table.
/// * `slot` - Register slot index to resolve.
pub(super) fn def_bundle<'a>(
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
pub(super) fn decode_le_u32_vec(raw: &[u8]) -> Vec<u32> {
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
pub(super) fn const_u32_vec(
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
pub(super) fn const_u32_scalar(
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
pub(super) fn const_i32_scalar(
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
pub(super) fn const_f32_scalar(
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
pub(super) fn peel_views(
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
pub(super) fn peel_bitcast_and_views(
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
pub(super) fn is_same_kind_convert(bundle: &TpuInstructionBundle) -> bool {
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
pub(super) fn while_cond_has_trip_count_five(while_bundle: &TpuInstructionBundle) -> bool {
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
pub(super) fn is_threefry_parity_xor(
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
pub(super) fn extract_counter_addend(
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
pub(super) fn resolve_key_source(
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
pub(super) fn match_prng_key_from_seed(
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

/// Resolves the input `uniform` slot feeding either a primitive [`TpuOpCode::ErfInv`] bundle or JAX `0.12+`'s inlined rational-polynomial `erf_inv`
///
/// (`Select(_, NaN, Select(_, Mul(u, +Inf), _))`).
///
/// # Arguments
///
/// * `bundles` - Slice of [`TpuInstructionBundle`]s.
/// * `def_map` - Slot definition map.
/// * `ei_b` - Candidate `ErfInv` or outer `Select` [`TpuInstructionBundle`].
pub(super) fn extract_erfinv_input_slot(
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
pub(super) fn peel_mul_one_iota(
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
pub(super) fn recognize_iota_partitionable_counters(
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
pub(super) fn recognize_iota_planar_counters(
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
pub(super) fn collect_ks2_key_pairs(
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

/// Verifies that `(y0_slot, y1_slot)` match the round-20 Threefry key injection `y0 = x0_r20 + bcast(ks2_slot)` and `y1 = (x1_r20 + bcast(k0_slot)) + bcast(5)`,
///
/// returning the disambiguated `(k0_slot, k1_slot)` pair.
///
/// # Arguments
///
/// * `bundles` - Slice of [`TpuInstructionBundle`]s.
/// * `def_map` - Slot definition map.
/// * `ks2_to_pair` - Map from `ks2_slot` to unordered `(ka, kb)` key word slots.
/// * `y0_slot` - First half operand of `Concatenate(y0, y1)`.
/// * `y1_slot` - Second half operand of `Concatenate(y0, y1)`.
pub(super) fn match_unrolled_round20_outputs(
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
pub(super) fn register_planar_consumers(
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
pub(super) fn propagate_view_aliases(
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
pub(super) fn propagate_uniform_view_aliases(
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
pub(super) fn match_dual_stream_mod_reduction(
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
pub(super) fn match_two_way_split_parent(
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
pub(super) fn peel_i32_clip(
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
pub(super) fn extract_randint_min_max_slots(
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
pub(super) const fn record_core_kind(core: &ThreefryCoreMatch, report: &mut PrngFusionReport) {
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
pub(super) fn rewrite_bundle_to_normal(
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
pub(super) fn rewrite_bundle_to_uniform(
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
pub(super) fn rewrite_bundle_to_randint(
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
pub(super) fn eliminate_dead_bundles(
    bundles: &mut Vec<TpuInstructionBundle>,
    output_slots: &[usize],
) {
    let _ = eliminate_dead_bundles_bitvec(bundles, output_slots, true);
}
