//! Contraction, convolution, window-reduction, gather, scatter, FFT, and `ragged_dot` MLIR Bytecode v6 emitters.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use crate::types::DotGeneralBytecodeLayout;
use std::fmt::Write as _;

/// Resolves a Section-8 property varint `pv` to candidate attribute indices (direct `pv` and
/// optional `pv >> 1` when `(pv & 1) != 0`).
///
/// # Arguments
///
/// * `pv` - Raw Section-8 property varint.
fn prop_attr_candidates(pv: u64) -> [Option<usize>; 2] {
    let direct = usize::try_from(pv).ok();
    let shifted = ((pv & 1) != 0)
        .then(|| usize::try_from(pv >> 1).ok())
        .flatten();
    [direct, shifted]
}

/// Decoded contraction layout, `(lhs_batch, rhs_batch, lhs_contracting, rhs_contracting)` axes, and precision tokens.
type DecodedDotGeneralV6<'a> = (
    DotGeneralBytecodeLayout,
    Vec<i64>,
    Vec<i64>,
    Vec<i64>,
    Vec<i64>,
    Vec<&'a str>,
);

/// Optional property slot index and `(lhs_batch, rhs_batch, lhs_contracting, rhs_contracting)` axes.
type FoundDotDimsSlots = (Option<usize>, Vec<i64>, Vec<i64>, Vec<i64>, Vec<i64>);

/// Decoded `(offset_dims, collapsed_slice_dims, operand_batching_dims, start_indices_batching_dims, start_index_map, index_vector_dim)` tuple.
type DecodedGatherDimsV6 = (Vec<i64>, Vec<i64>, Vec<i64>, Vec<i64>, Vec<i64>, i64);

/// Looks up `key` inside `tables`'s Section-2 dictionary attribute at `dict_idx`, returning the resolved [`RawV6Attr`].
///
/// # Arguments
///
/// * `tables` - Decoded [`V6Tables`].
/// * `dict_idx` - Optional Section-2 dictionary attribute index on the operation.
/// * `key` - Attribute dictionary key name.
fn lookup_dict_attr<'a>(
    tables: &'a V6Tables,
    dict_idx: Option<usize>,
    key: &str,
) -> Option<&'a RawV6Attr> {
    let vi = tables.dict_get(dict_idx?, key)?;
    tables.attrs.get(vi)
}

/// Decodes and classifies [`DotGeneralBytecodeLayout`] for `stablehlo.dot_general` and `vhlo.dot_general_v1..v3`,
/// always checking structured [`RawV6Attr::DotDims`] **before** checking `prop_vals.len()`.
///
/// # Arguments
///
/// * `op` - Parsed [`V6OpNode`].
/// * `prop_vals` - Raw Section-8 property varint slice.
/// * `tables` - Decoded [`V6Tables`].
pub(in super::super) fn classify_and_decode_dot_general_v6<'a>(
    op: &V6OpNode,
    prop_vals: &[u64],
    tables: &'a V6Tables,
) -> DecodedDotGeneralV6<'a> {
    // 1. Structured `#stablehlo.dot<...>` (`RawV6Attr::DotDims`) check MUST run first regardless
    //    of `prop_vals.len()` (resolving JAX 0.12.2's 5-property `stablehlo.dot_general`).
    let mut found_dot_dims: Option<FoundDotDimsSlots> = None;
    for (slot_idx, &pv) in prop_vals.iter().enumerate() {
        for cand in prop_attr_candidates(pv).into_iter().flatten() {
            if let Some(RawV6Attr::DotDims(lb, rb, lc, rc)) = tables.attrs.get(cand) {
                found_dot_dims = Some((
                    Some(slot_idx),
                    lb.clone(),
                    rb.clone(),
                    lc.clone(),
                    rc.clone(),
                ));
                break;
            }
        }
        if found_dot_dims.is_some() {
            break;
        }
    }
    if found_dot_dims.is_none()
        && let Some(RawV6Attr::DotDims(lb, rb, lc, rc)) =
            lookup_dict_attr(tables, op.dict_attr_idx, "dot_dimension_numbers")
    {
        found_dot_dims = Some((None, lb.clone(), rb.clone(), lc.clone(), rc.clone()));
    }

    if let Some((dot_slot_opt, lb, rb, lc, rc)) = found_dot_dims {
        let non_dot_slots: Vec<usize> = (0..prop_vals.len())
            .filter(|&i| Some(i) != dot_slot_opt)
            .collect();
        let precs = tables.extract_precision_config(
            prop_vals,
            &non_dot_slots,
            &non_dot_slots,
            op.dict_attr_idx,
        );
        return (
            DotGeneralBytecodeLayout::StableHloStructuredDotDims,
            lb,
            rb,
            lc,
            rc,
            precs,
        );
    }

    // 2. Pure `vhlo` positional properties (`RawV6Attr::DotDims` absent):
    let fetch_slot_vec = |slot: usize| -> Vec<i64> {
        prop_vals
            .get(slot)
            .map_or_else(Vec::new, |&pv| tables.prop_i64_vec(pv))
    };

    if prop_vals.len() >= 15 {
        // `vhlo.dot_general_v3` with `AttrSizedOperandSegments` (`operandSegmentSizes`):
        // Locate `DenseArray` of non-negative segment counts summing to `op.operands.len()` (canonical alphabetical slot 8).
        let expected_operands = i64::try_from(op.operands.len()).unwrap_or(-1);
        let seg_slot = prop_vals
            .iter()
            .enumerate()
            .find_map(|(idx, &pv)| {
                let a_idx = usize::try_from(pv).ok()?;
                let RawV6Attr::DenseArray(cnt, _) = tables.attrs.get(a_idx)? else {
                    return None;
                };
                if *cnt < 2 {
                    return None;
                }
                let segs = tables.attr_as_i64_vec(a_idx);
                ((segs.len() == *cnt)
                    & segs.iter().all(|&x| x >= 0)
                    & (segs.iter().copied().sum::<i64>() == expected_operands))
                    .then_some(idx)
            })
            .unwrap_or(8);
        let shift = |v3_pos: usize| {
            if v3_pos >= seg_slot {
                v3_pos + 1
            } else {
                v3_pos
            }
        };
        let prec_slot = shift(8);
        let precs = tables.extract_precision_config(
            prop_vals,
            &[prec_slot],
            &[prec_slot],
            op.dict_attr_idx,
        );
        return (
            DotGeneralBytecodeLayout::VhloV3FifteenPropsSegmented,
            fetch_slot_vec(shift(3)),
            fetch_slot_vec(shift(9)),
            fetch_slot_vec(shift(5)),
            fetch_slot_vec(shift(11)),
            precs,
        );
    }

    if prop_vals.len() == 14 {
        // `vhlo.dot_general_v3` (14 alphabetical ODS properties): [lhs_batch=3, lhs_contract=5, precision=8, rhs_batch=9, rhs_contract=11]
        let precs = tables.extract_precision_config(prop_vals, &[8], &[8], op.dict_attr_idx);
        return (
            DotGeneralBytecodeLayout::VhloV3FourteenProps,
            fetch_slot_vec(3),
            fetch_slot_vec(9),
            fetch_slot_vec(5),
            fetch_slot_vec(11),
            precs,
        );
    }

    if prop_vals.len() >= 12 {
        // `vhlo.dot_general_v2` (12 alphabetical ODS properties): [lhs_batch=2, lhs_contract=4, precision=7, rhs_batch=8, rhs_contract=10]
        let precs = tables.extract_precision_config(prop_vals, &[7], &[7], op.dict_attr_idx);
        return (
            DotGeneralBytecodeLayout::VhloV2TwelveProps,
            fetch_slot_vec(2),
            fetch_slot_vec(8),
            fetch_slot_vec(4),
            fetch_slot_vec(10),
            precs,
        );
    }

    if prop_vals.len() >= 5 {
        // `vhlo.dot_general_v1` (5 alphabetical ODS properties): [lhs_batch=0, lhs_contract=1, precision=2, rhs_batch=3, rhs_contract=4]
        let precs = tables.extract_precision_config(prop_vals, &[2], &[2], op.dict_attr_idx);
        return (
            DotGeneralBytecodeLayout::VhloV1FiveProps,
            fetch_slot_vec(0),
            fetch_slot_vec(3),
            fetch_slot_vec(1),
            fetch_slot_vec(4),
            precs,
        );
    }

    let all_slots: Vec<usize> = (0..prop_vals.len()).collect();
    let precs =
        tables.extract_precision_config(prop_vals, &all_slots, &all_slots, op.dict_attr_idx);
    (
        DotGeneralBytecodeLayout::StableHloStructuredDotDims,
        Vec::new(),
        Vec::new(),
        vec![1],
        vec![0],
        precs,
    )
}

/// Emits `"stablehlo.dot_general"` (and `vhlo.dot_general_v1..v3`, including trailing `ext_operands`) into canonical `StableHLO` text.
///
/// # Arguments
///
/// * `op` - Parsed [`V6OpNode`].
/// * `pad` - Leading indentation string.
/// * `res_lhs` - Pre-assigned SSA result prefix.
/// * `opnd_strs` - Formatted operand SSA names.
/// * `prop_vals` - Raw Section-5 property values slice.
/// * `res_tys` - Formatted result type strings.
/// * `tables` - Decoded [`V6Tables`].
/// * `out` - Output MLIR text buffer.
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn emit_dot_general_v6(
    op: &V6OpNode,
    pad: &str,
    res_lhs: &str,
    opnd_strs: &[String],
    prop_vals: &[u64],
    res_tys: &[String],
    tables: &V6Tables,
    out: &mut String,
) {
    let (_layout, lb, rb, lc, rc, precs) =
        classify_and_decode_dot_general_v6(op, prop_vals, tables);
    let prec_suffix = if precs.iter().any(|&p| p != "DEFAULT") {
        format!(", precision = [{}]", precs.join(", "))
    } else {
        String::new()
    };
    let fmt_list = |v: &[i64]| v.iter().map(i64::to_string).collect::<Vec<_>>().join(", ");
    let rty = res_tys.first().map_or("tensor<f32>", String::as_str);
    let operands_joined = if opnd_strs.len() >= 2 {
        opnd_strs.join(", ")
    } else {
        format!(
            "{}, {}",
            opnd_strs.first().map_or("%arg0", String::as_str),
            opnd_strs.get(1).map_or("%arg1", String::as_str),
        )
    };
    let _ = writeln!(
        out,
        "{pad}{res_lhs}stablehlo.dot_general {operands_joined}, #stablehlo.dot<lhs_batching_dimensions = [{}], rhs_batching_dimensions = [{}], lhs_contracting_dimensions = [{}], rhs_contracting_dimensions = [{}]>{prec_suffix} : () -> {rty}",
        fmt_list(&lb),
        fmt_list(&rb),
        fmt_list(&lc),
        fmt_list(&rc),
    );
}

/// Emits `"stablehlo.ragged_dot"` preserving structured dot dimension numbers and precision configs.
///
/// # Arguments
///
/// * `op` - Parsed [`V6OpNode`].
/// * `pad` - Leading indentation string.
/// * `res_lhs` - Pre-assigned SSA result prefix.
/// * `opnd_strs` - Formatted operand SSA names.
/// * `prop_vals` - Raw Section-8 property values slice.
/// * `res_tys` - Formatted result type strings.
/// * `tables` - Decoded [`V6Tables`].
/// * `out` - Output MLIR text buffer.
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn emit_ragged_dot_v6(
    op: &V6OpNode,
    pad: &str,
    res_lhs: &str,
    opnd_strs: &[String],
    prop_vals: &[u64],
    res_tys: &[String],
    tables: &V6Tables,
    out: &mut String,
) {
    let (_layout, lb, rb, lc, rc, precs) =
        classify_and_decode_dot_general_v6(op, prop_vals, tables);
    let fmt_list = |v: &[i64]| v.iter().map(i64::to_string).collect::<Vec<_>>().join(", ");
    let prec_suffix = if precs.iter().any(|&p| p != "DEFAULT") {
        let items: Vec<String> = precs
            .iter()
            .map(|p| format!("#stablehlo<precision {p}>"))
            .collect();
        format!(", precision_config = [{}]", items.join(", "))
    } else {
        String::new()
    };
    let rty = res_tys.first().map_or("tensor<f32>", String::as_str);
    let _ = writeln!(
        out,
        r#"{pad}{res_lhs}"stablehlo.ragged_dot"({}) {{lhs_batching_dimensions = array<i64: {}>, rhs_batching_dimensions = array<i64: {}>, lhs_contracting_dimensions = array<i64: {}>, rhs_contracting_dimensions = array<i64: {}>{prec_suffix}}} : () -> {rty}"#,
        opnd_strs.join(", "),
        fmt_list(&lb),
        fmt_list(&rb),
        fmt_list(&lc),
        fmt_list(&rc),
    );
}

/// Emits `"stablehlo.fft"` checking structured [`RawV6Attr::FftType`] (direct, optional, and dict) first.
///
/// # Arguments
///
/// * `op` - Parsed [`V6OpNode`].
/// * `pad` - Leading indentation string.
/// * `res_lhs` - Pre-assigned SSA result prefix.
/// * `opnd_strs` - Formatted operand SSA names.
/// * `prop_vals` - Raw Section-8 property values slice.
/// * `res_tys` - Formatted result type strings.
/// * `tables` - Decoded [`V6Tables`].
/// * `out` - Output MLIR text buffer.
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn emit_fft_v6(
    op: &V6OpNode,
    pad: &str,
    res_lhs: &str,
    opnd_strs: &[String],
    prop_vals: &[u64],
    res_tys: &[String],
    tables: &V6Tables,
    out: &mut String,
) {
    let mut fft_kind = None;
    let mut fft_len = Vec::new();
    for &pv in prop_vals {
        for cand in prop_attr_candidates(pv).into_iter().flatten() {
            match tables.attrs.get(cand) {
                Some(RawV6Attr::FftType(k)) if fft_kind.is_none() => fft_kind = Some(*k),
                Some(RawV6Attr::DenseArray(..) | RawV6Attr::DenseElements(..))
                    if fft_len.is_empty() =>
                {
                    fft_len = tables.attr_as_i64_vec(cand);
                }
                _ => {}
            }
        }
    }
    if fft_kind.is_none()
        && let Some(RawV6Attr::FftType(k)) = lookup_dict_attr(tables, op.dict_attr_idx, "fft_type")
    {
        fft_kind = Some(*k);
    }
    if fft_len.is_empty()
        && let Some(vi) = op
            .dict_attr_idx
            .and_then(|di| tables.dict_get(di, "fft_length"))
    {
        fft_len = tables.attr_as_i64_vec(vi);
    }
    let kind_str = fft_kind.unwrap_or("FFT");
    let len_str = fft_len
        .iter()
        .map(i64::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    let rty = res_tys
        .first()
        .map_or("tensor<complex<f32>>", String::as_str);
    let _ = writeln!(
        out,
        "{pad}{res_lhs}stablehlo.fft {}, type = {kind_str}, length = [{len_str}] : () -> {rty}",
        opnd_strs.first().map_or("%arg0", String::as_str),
    );
}

/// Emits `"stablehlo.reduce_window"` or `"stablehlo.select_and_scatter"` into canonical `StableHLO` text.
///
/// # Arguments
///
/// * `op` - Parsed [`V6OpNode`].
/// * `pad` - Leading indentation string.
/// * `res_lhs` - Pre-assigned SSA result prefix.
/// * `opnd_strs` - Formatted operand SSA names.
/// * `prop_vals` - Raw Section-5 property values slice.
/// * `res_tys` - Formatted result type strings.
/// * `tables` - Decoded [`V6Tables`].
/// * `ssa_names` - Enclosing block SSA value names.
/// * `next_tmp` - Mutable temporary SSA ID counter.
/// * `indent` - Current indentation spaces.
/// * `out` - Output MLIR text buffer.
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn emit_reduce_window_v6(
    op: &V6OpNode,
    pad: &str,
    res_lhs: &str,
    opnd_strs: &[String],
    prop_vals: &[u64],
    res_tys: &[String],
    tables: &V6Tables,
    ssa_names: &[String],
    next_tmp: &mut usize,
    indent: usize,
    out: &mut String,
) {
    let fmt_v = |v: &[i64]| v.iter().map(i64::to_string).collect::<Vec<_>>().join(", ");
    let is_sas = op.name == "stablehlo.select_and_scatter";
    // `select_and_scatter` ODS alphabetical order: [padding(opt), window_dimensions(opt), window_strides(opt)]
    // `reduce_window` ODS alphabetical order: [base_dilations(opt), padding(opt), window_dilations(opt), window_dimensions, window_strides(opt)]
    let (b_dil, pad_flat, w_dil, w_dims, w_strides) = if is_sas {
        (
            Vec::new(),
            prop_vals
                .first()
                .map_or_else(Vec::new, |&pv| tables.prop_i64_vec(pv)),
            Vec::new(),
            prop_vals
                .get(1)
                .map_or_else(Vec::new, |&pv| tables.prop_i64_vec(pv)),
            prop_vals
                .get(2)
                .map_or_else(Vec::new, |&pv| tables.prop_i64_vec(pv)),
        )
    } else {
        (
            prop_vals
                .first()
                .map_or_else(Vec::new, |&pv| tables.prop_i64_vec(pv)),
            prop_vals
                .get(1)
                .map_or_else(Vec::new, |&pv| tables.prop_i64_vec(pv)),
            prop_vals
                .get(2)
                .map_or_else(Vec::new, |&pv| tables.prop_i64_vec(pv)),
            prop_vals
                .get(3)
                .map_or_else(Vec::new, |&pv| tables.prop_i64_vec(pv)),
            prop_vals
                .get(4)
                .map_or_else(Vec::new, |&pv| tables.prop_i64_vec(pv)),
        )
    };
    let rty = if res_tys.len() <= 1 {
        String::from(res_tys.first().map_or("tensor<f32>", String::as_str))
    } else {
        format!("({})", res_tys.join(", "))
    };
    let mut attr_parts = Vec::new();
    if !w_dims.is_empty() {
        attr_parts.push(format!(
            "window_dimensions = array<i64: {}>",
            fmt_v(&w_dims)
        ));
    }
    if !w_strides.is_empty() {
        attr_parts.push(format!(
            "window_strides = array<i64: {}>",
            fmt_v(&w_strides)
        ));
    }
    if !pad_flat.is_empty() {
        attr_parts.push(format!("padding = array<i64: {}>", fmt_v(&pad_flat)));
    }
    if !b_dil.is_empty() {
        attr_parts.push(format!("lhs_dilation = array<i64: {}>", fmt_v(&b_dil)));
    }
    if !w_dil.is_empty() {
        attr_parts.push(format!("rhs_dilation = array<i64: {}>", fmt_v(&w_dil)));
    }
    let attr_str = if attr_parts.is_empty() {
        String::new()
    } else {
        format!(" {{{}}}", attr_parts.join(", "))
    };
    let _ = writeln!(
        out,
        r#"{pad}{res_lhs}"{}"({}) ({{"#,
        op.name,
        opnd_strs.join(", ")
    );
    if let Some(reg0) = op.regions.first() {
        emit_v6_region_body(reg0, tables, ssa_names, next_tmp, indent + 2, out);
    }
    if is_sas && let Some(reg1) = op.regions.get(1) {
        let _ = writeln!(out, "{pad}}}, {{");
        emit_v6_region_body(reg1, tables, ssa_names, next_tmp, indent + 2, out);
    }
    let _ = writeln!(out, "{pad}}}){attr_str} : () -> {rty}");
}

/// Emits `"stablehlo.scatter"` checking structured [`RawV6Attr::ScatterDims`] (direct, optional, and dict) first.
///
/// # Arguments
///
/// * `op` - Parsed [`V6OpNode`].
/// * `pad` - Leading indentation string.
/// * `res_lhs` - Pre-assigned SSA result prefix.
/// * `opnd_strs` - Formatted operand SSA names.
/// * `prop_vals` - Raw Section-5 property values slice.
/// * `res_tys` - Formatted result type strings.
/// * `tables` - Decoded [`V6Tables`].
/// * `ssa_names` - Enclosing block SSA value names.
/// * `next_tmp` - Mutable temporary SSA ID counter.
/// * `indent` - Current indentation spaces.
/// * `out` - Output MLIR text buffer.
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn emit_scatter_v6(
    op: &V6OpNode,
    pad: &str,
    res_lhs: &str,
    opnd_strs: &[String],
    prop_vals: &[u64],
    res_tys: &[String],
    tables: &V6Tables,
    ssa_names: &[String],
    next_tmp: &mut usize,
    indent: usize,
    out: &mut String,
) {
    let fmt_v = |v: &[i64]| v.iter().map(i64::to_string).collect::<Vec<_>>().join(", ");
    let mut sdn_opt = None;
    for &pv in prop_vals {
        for cand in prop_attr_candidates(pv).into_iter().flatten() {
            if let Some(RawV6Attr::ScatterDims(uwd, iwd, ib, sib, sd2o, ivd)) =
                tables.attrs.get(cand)
            {
                sdn_opt = Some((
                    uwd.clone(),
                    iwd.clone(),
                    ib.clone(),
                    sib.clone(),
                    sd2o.clone(),
                    *ivd,
                ));
                break;
            }
        }
        if sdn_opt.is_some() {
            break;
        }
    }
    if sdn_opt.is_none()
        && let Some(RawV6Attr::ScatterDims(uwd, iwd, ib, sib, sd2o, ivd)) =
            lookup_dict_attr(tables, op.dict_attr_idx, "scatter_dimension_numbers")
    {
        sdn_opt = Some((
            uwd.clone(),
            iwd.clone(),
            ib.clone(),
            sib.clone(),
            sd2o.clone(),
            *ivd,
        ));
    }
    if sdn_opt.is_none() && prop_vals.len() >= 8 {
        // VHLO `scatter_v1` / `scatter_v2` 8 flattened properties:
        // [0]=index_vector_dim, [1]=indices_are_sorted, [2]=input_batching_dims,
        // [3]=inserted_window_dims, [4]=scatter_dims_to_operand_dims,
        // [5]=scatter_indices_batching_dims, [6]=unique_indices, [7]=update_window_dims
        let ivd = prop_vals
            .first()
            .and_then(|&v| tables.prop_i64(v))
            .unwrap_or(0);
        let ib = prop_vals
            .get(2)
            .map_or_else(Vec::new, |&v| tables.prop_i64_vec(v));
        let iwd = prop_vals
            .get(3)
            .map_or_else(Vec::new, |&v| tables.prop_i64_vec(v));
        let sd2o = prop_vals
            .get(4)
            .map_or_else(Vec::new, |&v| tables.prop_i64_vec(v));
        let sib = prop_vals
            .get(5)
            .map_or_else(Vec::new, |&v| tables.prop_i64_vec(v));
        let uwd = prop_vals
            .get(7)
            .map_or_else(Vec::new, |&v| tables.prop_i64_vec(v));
        sdn_opt = Some((uwd, iwd, ib, sib, sd2o, ivd));
    }
    let attr_str = if let Some((uwd, iwd, ib, sib, sd2o, ivd)) = sdn_opt {
        format!(
            " {{update_window_dims = array<i64: {}>, inserted_window_dims = array<i64: {}>, input_batching_dims = array<i64: {}>, scatter_indices_batching_dims = array<i64: {}>, scatter_dims_to_operand_dims = array<i64: {}>, index_vector_dim = {ivd} : i64}}",
            fmt_v(&uwd),
            fmt_v(&iwd),
            fmt_v(&ib),
            fmt_v(&sib),
            fmt_v(&sd2o),
        )
    } else {
        String::new()
    };
    let rty = if res_tys.len() <= 1 {
        String::from(res_tys.first().map_or("tensor<f32>", String::as_str))
    } else {
        format!("({})", res_tys.join(", "))
    };
    let _ = writeln!(
        out,
        r#"{pad}{res_lhs}"stablehlo.scatter"({}) ({{"#,
        opnd_strs.join(", ")
    );
    if let Some(reg) = op.regions.first() {
        emit_v6_region_body(reg, tables, ssa_names, next_tmp, indent + 2, out);
    }
    let _ = writeln!(out, "{pad}}}){attr_str} : () -> {rty}");
}

/// Decodes positional `vhlo.gather_v1..v2` and `vhlo.dynamic_gather_v1..v2` dimension properties.
///
/// # Arguments
///
/// * `is_dynamic` - `true` for `dynamic_gather`, `false` for static `gather`.
/// * `prop_vals` - Raw Section-5 property varint slice.
/// * `tables` - Decoded [`V6Tables`].
/// * `slice_sizes` - Mutable static `slice_sizes` output vector.
fn decode_vhlo_positional_gather_dims(
    is_dynamic: bool,
    prop_vals: &[u64],
    tables: &V6Tables,
    slice_sizes: &mut Vec<i64>,
) -> Option<DecodedGatherDimsV6> {
    if !is_dynamic && prop_vals.len() >= 8 {
        let col = prop_vals
            .first()
            .map_or_else(Vec::new, |&v| tables.prop_i64_vec(v));
        let ivd = prop_vals
            .get(1)
            .and_then(|&v| tables.prop_i64(v))
            .unwrap_or(0);
        let off = prop_vals
            .get(3)
            .map_or_else(Vec::new, |&v| tables.prop_i64_vec(v));
        let ob = prop_vals
            .get(4)
            .map_or_else(Vec::new, |&v| tables.prop_i64_vec(v));
        *slice_sizes = prop_vals
            .get(5)
            .map_or_else(Vec::new, |&v| tables.prop_i64_vec(v));
        let sim = prop_vals
            .get(6)
            .map_or_else(Vec::new, |&v| tables.prop_i64_vec(v));
        let sib = prop_vals
            .get(7)
            .map_or_else(Vec::new, |&v| tables.prop_i64_vec(v));
        Some((off, col, ob, sib, sim, ivd))
    } else if is_dynamic && prop_vals.len() >= 7 {
        let col = prop_vals
            .first()
            .map_or_else(Vec::new, |&v| tables.prop_i64_vec(v));
        let ivd = prop_vals
            .get(1)
            .and_then(|&v| tables.prop_i64(v))
            .unwrap_or(0);
        let off = prop_vals
            .get(3)
            .map_or_else(Vec::new, |&v| tables.prop_i64_vec(v));
        let ob = prop_vals
            .get(4)
            .map_or_else(Vec::new, |&v| tables.prop_i64_vec(v));
        let sim = prop_vals
            .get(5)
            .map_or_else(Vec::new, |&v| tables.prop_i64_vec(v));
        let sib = prop_vals
            .get(6)
            .map_or_else(Vec::new, |&v| tables.prop_i64_vec(v));
        Some((off, col, ob, sib, sim, ivd))
    } else if !is_dynamic && prop_vals.len() >= 6 {
        let col = prop_vals
            .first()
            .map_or_else(Vec::new, |&v| tables.prop_i64_vec(v));
        let ivd = prop_vals
            .get(1)
            .and_then(|&v| tables.prop_i64(v))
            .unwrap_or(0);
        let off = prop_vals
            .get(3)
            .map_or_else(Vec::new, |&v| tables.prop_i64_vec(v));
        *slice_sizes = prop_vals
            .get(4)
            .map_or_else(Vec::new, |&v| tables.prop_i64_vec(v));
        let sim = prop_vals
            .get(5)
            .map_or_else(Vec::new, |&v| tables.prop_i64_vec(v));
        Some((off, col, Vec::new(), Vec::new(), sim, ivd))
    } else if is_dynamic && prop_vals.len() >= 5 {
        let col = prop_vals
            .first()
            .map_or_else(Vec::new, |&v| tables.prop_i64_vec(v));
        let ivd = prop_vals
            .get(1)
            .and_then(|&v| tables.prop_i64(v))
            .unwrap_or(0);
        let off = prop_vals
            .get(3)
            .map_or_else(Vec::new, |&v| tables.prop_i64_vec(v));
        let sim = prop_vals
            .get(4)
            .map_or_else(Vec::new, |&v| tables.prop_i64_vec(v));
        Some((off, col, Vec::new(), Vec::new(), sim, ivd))
    } else {
        None
    }
}

/// Emits `"stablehlo.gather"` and `"stablehlo.dynamic_gather"` checking structured [`RawV6Attr::GatherDims`]
/// (direct, optional, and dict) before `vhlo.gather_v1/v2` or `vhlo.dynamic_gather_v1/v2` positional layouts.
///
/// # Arguments
///
/// * `op` - Parsed [`V6OpNode`].
/// * `pad` - Leading indentation string.
/// * `res_lhs` - Pre-assigned SSA result prefix.
/// * `opnd_strs` - Formatted operand SSA names.
/// * `prop_vals` - Raw Section-5 property values slice.
/// * `res_tys` - Formatted result type strings.
/// * `tables` - Decoded [`V6Tables`].
/// * `out` - Output MLIR text buffer.
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn emit_gather_v6(
    op: &V6OpNode,
    pad: &str,
    res_lhs: &str,
    opnd_strs: &[String],
    prop_vals: &[u64],
    res_tys: &[String],
    tables: &V6Tables,
    out: &mut String,
) {
    let is_dynamic = op.name == "stablehlo.dynamic_gather";
    let fmt_v = |v: &[i64]| v.iter().map(i64::to_string).collect::<Vec<_>>().join(", ");
    let mut gdn_opt = None;
    let mut slice_sizes = Vec::new();
    for &pv in prop_vals {
        for cand in prop_attr_candidates(pv).into_iter().flatten() {
            match tables.attrs.get(cand) {
                Some(RawV6Attr::GatherDims(off, col, ob, sib, sim, ivd)) if gdn_opt.is_none() => {
                    gdn_opt = Some((
                        off.clone(),
                        col.clone(),
                        ob.clone(),
                        sib.clone(),
                        sim.clone(),
                        *ivd,
                    ));
                }
                Some(RawV6Attr::DenseArray(..) | RawV6Attr::DenseElements(..))
                    if !is_dynamic && slice_sizes.is_empty() =>
                {
                    slice_sizes = tables.attr_as_i64_vec(cand);
                }
                _ => {}
            }
        }
    }
    if gdn_opt.is_none()
        && let Some(RawV6Attr::GatherDims(off, col, ob, sib, sim, ivd)) =
            lookup_dict_attr(tables, op.dict_attr_idx, "dimension_numbers")
    {
        gdn_opt = Some((
            off.clone(),
            col.clone(),
            ob.clone(),
            sib.clone(),
            sim.clone(),
            *ivd,
        ));
    }
    if (!is_dynamic & slice_sizes.is_empty())
        && let Some(vi) = op
            .dict_attr_idx
            .and_then(|di| tables.dict_get(di, "slice_sizes"))
    {
        slice_sizes = tables.attr_as_i64_vec(vi);
    }

    if gdn_opt.is_none() {
        gdn_opt =
            decode_vhlo_positional_gather_dims(is_dynamic, prop_vals, tables, &mut slice_sizes);
    }

    let rty = res_tys.first().map_or("tensor<f32>", String::as_str);
    if let Some((off, col, ob, sib, sim, ivd)) = gdn_opt {
        let slice_attr = if is_dynamic {
            String::new()
        } else {
            format!(", slice_sizes = array<i64: {}>", fmt_v(&slice_sizes))
        };
        let _ = writeln!(
            out,
            r#"{pad}{res_lhs}"{}"({}) {{offset_dims = array<i64: {}>, collapsed_slice_dims = array<i64: {}>, operand_batching_dims = array<i64: {}>, start_indices_batching_dims = array<i64: {}>, start_index_map = array<i64: {}>, index_vector_dim = {ivd} : i64{slice_attr}}} : () -> {rty}"#,
            op.name,
            opnd_strs.join(", "),
            fmt_v(&off),
            fmt_v(&col),
            fmt_v(&ob),
            fmt_v(&sib),
            fmt_v(&sim),
        );
    } else {
        let _ = writeln!(
            out,
            "{pad}{res_lhs}{} {} : () -> {rty}",
            op.name,
            opnd_strs.join(", ")
        );
    }
}

/// Emits `"stablehlo.convolution"` checking structured [`RawV6Attr::ConvDims`] **before** `prop_vals.len() >= 17`.
///
/// # Arguments
///
/// * `op` - Parsed [`V6OpNode`].
/// * `pad` - Leading indentation string.
/// * `res_lhs` - Pre-assigned SSA result prefix.
/// * `opnd_strs` - Formatted operand SSA names.
/// * `prop_vals` - Raw Section-5 property values slice.
/// * `res_tys` - Formatted result type strings.
/// * `tables` - Decoded [`V6Tables`].
/// * `out` - Output MLIR text buffer.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(in super::super) fn emit_convolution_v6(
    op: &V6OpNode,
    pad: &str,
    res_lhs: &str,
    opnd_strs: &[String],
    prop_vals: &[u64],
    res_tys: &[String],
    tables: &V6Tables,
    out: &mut String,
) {
    let fmt_i64s = |v: &[i64]| v.iter().map(i64::to_string).collect::<Vec<_>>().join(", ");
    let rty = res_tys.first().map_or("tensor<f32>", String::as_str);

    // 1. Check structured `RawV6Attr::ConvDims` in `prop_vals` (direct + optional) and `dict_attr_idx` FIRST:
    let mut conv_attr_found: Option<(Option<usize>, &RawV6Attr)> = None;
    for (slot_idx, &pv) in prop_vals.iter().enumerate() {
        for cand in prop_attr_candidates(pv).into_iter().flatten() {
            if let Some(attr @ RawV6Attr::ConvDims { .. }) = tables.attrs.get(cand) {
                conv_attr_found = Some((Some(slot_idx), attr));
                break;
            }
        }
        if conv_attr_found.is_some() {
            break;
        }
    }
    if conv_attr_found.is_none()
        && let Some(attr @ RawV6Attr::ConvDims { .. }) =
            lookup_dict_attr(tables, op.dict_attr_idx, "dimension_numbers")
    {
        conv_attr_found = Some((None, attr));
    }

    if let Some((
        conv_slot,
        RawV6Attr::ConvDims {
            in_batch,
            in_feature,
            in_spatial,
            ker_in_feature,
            ker_out_feature,
            ker_spatial,
            out_batch,
            out_feature,
            out_spatial,
        },
    )) = conv_attr_found
    {
        let non_conv_slots: Vec<usize> = (0..prop_vals.len())
            .filter(|&i| Some(i) != conv_slot)
            .collect();
        let precs = tables.extract_precision_config(
            prop_vals,
            &non_conv_slots,
            &non_conv_slots,
            op.dict_attr_idx,
        );
        let prec_suffix = if precs.iter().any(|&p| p != "DEFAULT") {
            let items: Vec<String> = precs
                .iter()
                .map(|p| format!("#stablehlo<precision {p}>"))
                .collect();
            format!(", precision_config = [{}]", items.join(", "))
        } else {
            String::new()
        };
        // `StableHLO_ConvolutionOp` alphabetical ODS properties (9 props):
        // [0: batch_group_count, 1: dimension_numbers, 2: feature_group_count, 3: lhs_dilation(opt),
        //  4: padding(opt), 5: precision_config(opt), 6: rhs_dilation(opt), 7: window_reversal(opt), 8: window_strides(opt)]
        let bg = prop_vals
            .first()
            .and_then(|&pv| tables.prop_i64(pv))
            .unwrap_or(1);
        let fg = prop_vals
            .get(2)
            .and_then(|&pv| tables.prop_i64(pv))
            .unwrap_or(1);
        let lhs_dil = prop_vals
            .get(3)
            .map_or_else(Vec::new, |&pv| tables.prop_i64_vec(pv));
        let pad_flat = prop_vals
            .get(4)
            .map_or_else(Vec::new, |&pv| tables.prop_i64_vec(pv));
        let rhs_dil = prop_vals
            .get(6)
            .map_or_else(Vec::new, |&pv| tables.prop_i64_vec(pv));
        let mut strides = prop_vals
            .get(8)
            .map_or_else(Vec::new, |&pv| tables.prop_i64_vec(pv));
        if strides.is_empty() {
            strides = vec![1; in_spatial.len().max(1)];
        }
        let cdims = [
            *in_batch,
            *in_feature,
            *ker_in_feature,
            *ker_out_feature,
            *out_batch,
            *out_feature,
        ];
        let _ = writeln!(
            out,
            r#"{pad}{res_lhs}"stablehlo.convolution"({}) {{window_strides = array<i64: {}>, conv_dims = array<i64: {}>, input_spatial_dims = array<i64: {}>, kernel_spatial_dims = array<i64: {}>, output_spatial_dims = array<i64: {}>, padding_flat = array<i64: {}>, lhs_dilation = array<i64: {}>, rhs_dilation = array<i64: {}>, feature_group_count = {fg} : i64, batch_group_count = {bg} : i64{prec_suffix}}} : () -> {rty}"#,
            opnd_strs.join(", "),
            fmt_i64s(&strides),
            fmt_i64s(&cdims),
            fmt_i64s(in_spatial),
            fmt_i64s(ker_spatial),
            fmt_i64s(out_spatial),
            fmt_i64s(&pad_flat),
            fmt_i64s(&lhs_dil),
            fmt_i64s(&rhs_dil),
        );
        return;
    }

    // 2. VHLO 17-property `vhlo.convolution_v1` or compact fallback:
    let all_slots: Vec<usize> = (0..prop_vals.len()).collect();
    let precs = if prop_vals.len() >= 17 {
        tables.extract_precision_config(prop_vals, &[13], &[13], op.dict_attr_idx)
    } else {
        tables.extract_precision_config(prop_vals, &all_slots, &all_slots, op.dict_attr_idx)
    };
    let prec_suffix = if precs.iter().any(|&p| p != "DEFAULT") {
        let items: Vec<String> = precs
            .iter()
            .map(|p| format!("#stablehlo<precision {p}>"))
            .collect();
        format!(", precision_config = [{}]", items.join(", "))
    } else {
        String::new()
    };
    if prop_vals.len() >= 17 {
        let get_i = |slot: usize, def: i64| {
            prop_vals
                .get(slot)
                .and_then(|&pv| tables.prop_i64(pv))
                .unwrap_or(def)
        };
        let get_v = |slot: usize| {
            prop_vals
                .get(slot)
                .map_or_else(Vec::new, |&pv| tables.prop_i64_vec(pv))
        };
        let bg = get_i(0, 1);
        let fg = get_i(1, 1);
        let cdims = [
            get_i(2, 0),
            get_i(3, 1),
            get_i(5, 1),
            get_i(6, 0),
            get_i(9, 0),
            get_i(10, 1),
        ];
        let in_sp = get_v(4);
        let ker_sp = get_v(7);
        let lhs_dil = get_v(8);
        let out_sp = get_v(11);
        let pad_flat = get_v(12);
        let rhs_dil = get_v(14);
        let strides = get_v(16);
        let _ = writeln!(
            out,
            r#"{pad}{res_lhs}"stablehlo.convolution"({}) {{window_strides = array<i64: {}>, conv_dims = array<i64: {}>, input_spatial_dims = array<i64: {}>, kernel_spatial_dims = array<i64: {}>, output_spatial_dims = array<i64: {}>, padding_flat = array<i64: {}>, lhs_dilation = array<i64: {}>, rhs_dilation = array<i64: {}>, feature_group_count = {fg} : i64, batch_group_count = {bg} : i64{prec_suffix}}} : () -> {rty}"#,
            opnd_strs.join(", "),
            fmt_i64s(&strides),
            fmt_i64s(&cdims),
            fmt_i64s(&in_sp),
            fmt_i64s(&ker_sp),
            fmt_i64s(&out_sp),
            fmt_i64s(&pad_flat),
            fmt_i64s(&lhs_dil),
            fmt_i64s(&rhs_dil),
        );
    } else {
        let stride_s = prop_vals
            .first()
            .map(|&v| tables.prop_i64_vec(v))
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| vec![1, 1]);
        let _ = writeln!(
            out,
            r#"{pad}{res_lhs}"stablehlo.convolution"({}) {{window_strides = array<i64: {}>, feature_group_count = 1 : i64, batch_group_count = 1 : i64{prec_suffix}}} : () -> {rty}"#,
            opnd_strs.join(", "),
            fmt_i64s(&stride_s),
        );
    }
}
