//! Section 4 (`kIR`) operation/region stream decoder and canonical `StableHLO` op emitter.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use std::fmt::Write as _;

/// Skips an upstream LLVM MLIR `ver >= 3` `UseListOrders` payload for `num_values` SSA definitions.
///
/// # Arguments
///
/// * `cur` - Mutable byte slice cursor inside Section `4` (`kIR`).
/// * `num_values` - Number of results or block arguments defined at this site.
pub(super) fn skip_use_list_orders(cur: &mut &[u8], num_values: usize) -> Option<()> {
    if num_values == 0 {
        return Some(());
    }
    let num_entries = if num_values > 1 {
        usize::try_from(decode_mlir_prefix_varint(cur).ok()?).ok()?
    } else {
        1
    };
    for _ in 0..num_entries {
        if num_values > 1 {
            let _val_idx = decode_mlir_prefix_varint(cur).ok()?;
        }
        let desc = decode_mlir_prefix_varint(cur).ok()?;
        let count = usize::try_from(desc >> 1).ok()?;
        for _ in 0..count {
            let _ = decode_mlir_prefix_varint(cur).ok()?;
        }
    }
    Some(())
}

/// Parses an operation node from `buf` at `pos` inside Section `4` (`kIR`).
///
/// # Arguments
///
/// * `buf` - Section-4 byte buffer.
/// * `pos` - Current byte offset in `buf`.
/// * `ops` - Registered operation table from Section `1`.
/// * `ver` - MLIR bytecode container version (`0..=6`).
#[allow(clippy::too_many_lines)]
pub(super) fn parse_ir_op(
    buf: &[u8],
    mut pos: usize,
    ops: &[String],
    ver: u64,
) -> Option<(usize, V6OpNode)> {
    let mut cur = buf.get(pos..)?;
    let op_id = usize::try_from(decode_mlir_prefix_varint(&mut cur).ok()?).ok()?;
    let (&mask, rest) = cur.split_first()?;
    cur = rest;
    let _loc_idx = decode_mlir_prefix_varint(&mut cur).ok()?;
    let dict_attr_idx = if (mask & 0x01) != 0 {
        Some(usize::try_from(decode_mlir_prefix_varint(&mut cur).ok()?).ok()?)
    } else {
        None
    };
    let prop_idx = if ver >= 5 && (mask & 0x40) != 0 {
        Some(usize::try_from(decode_mlir_prefix_varint(&mut cur).ok()?).ok()?)
    } else {
        None
    };
    let result_types = if (mask & 0x02) != 0 {
        let nr = usize::try_from(decode_mlir_prefix_varint(&mut cur).ok()?).ok()?;
        let mut rts = Vec::with_capacity(nr.min(32));
        for _ in 0..nr {
            rts.push(usize::try_from(decode_mlir_prefix_varint(&mut cur).ok()?).ok()?);
        }
        rts
    } else {
        Vec::new()
    };
    let operands = if (mask & 0x04) != 0 {
        let no = usize::try_from(decode_mlir_prefix_varint(&mut cur).ok()?).ok()?;
        let mut ops_in = Vec::with_capacity(no.min(32));
        for _ in 0..no {
            ops_in.push(usize::try_from(decode_mlir_prefix_varint(&mut cur).ok()?).ok()?);
        }
        ops_in
    } else {
        Vec::new()
    };
    if (mask & 0x08) != 0 {
        let ns = usize::try_from(decode_mlir_prefix_varint(&mut cur).ok()?).ok()?;
        for _ in 0..ns {
            let _ = decode_mlir_prefix_varint(&mut cur).ok()?;
        }
    }
    if ver >= 3 && (mask & 0x20) != 0 {
        skip_use_list_orders(&mut cur, result_types.len())?;
    }
    pos = buf.len().saturating_sub(cur.len());
    let mut regions = Vec::new();
    if (mask & 0x10) != 0 {
        let mut rcur = buf.get(pos..)?;
        let nri = decode_mlir_prefix_varint(&mut rcur).ok()?;
        let n_reg = usize::try_from(nri >> 1).ok()?;
        let is_iso = (nri & 1) != 0;
        pos = buf.len().saturating_sub(rcur.len());
        if ver >= 5 && is_iso && buf.get(pos) == Some(&4) {
            let mut sub_cur = buf.get(pos + 1..)?;
            let rlen = usize::try_from(decode_mlir_prefix_varint(&mut sub_cur).ok()?).ok()?;
            let sub_start = buf.len().saturating_sub(sub_cur.len());
            let sub_slice = buf.get(sub_start..sub_start.saturating_add(rlen))?;
            pos = sub_start.saturating_add(rlen);
            let mut rp = 0_usize;
            for _ in 0..n_reg {
                let (next_rp, reg) = parse_ir_region(sub_slice, rp, ops, ver, is_iso)?;
                rp = next_rp;
                regions.push(reg);
            }
        } else {
            for _ in 0..n_reg {
                let (next_p, reg) = parse_ir_region(buf, pos, ops, ver, is_iso)?;
                pos = next_p;
                regions.push(reg);
            }
        }
    }
    let name = ops
        .get(op_id)
        .cloned()
        .unwrap_or_else(|| String::from("stablehlo.identity"));
    Some((
        pos,
        V6OpNode {
            name,
            dict_attr_idx,
            prop_idx,
            result_types,
            operands,
            regions,
        },
    ))
}

/// Parses a region (`num_blocks`, `num_values`, block arguments, and block ops) from `buf` at `pos`.
///
/// # Arguments
///
/// * `buf` - Byte slice containing the region stream.
/// * `pos` - Current byte offset in `buf`.
/// * `ops` - Registered operation table from Section `1`.
/// * `ver` - MLIR bytecode container version (`0..=6`).
/// * `is_isolated` - Whether the enclosing operation marked this region `IsolatedFromAbove`.
pub(super) fn parse_ir_region(
    buf: &[u8],
    mut pos: usize,
    ops: &[String],
    ver: u64,
    is_isolated: bool,
) -> Option<(usize, V6Region)> {
    let mut cur = buf.get(pos..)?;
    let nb = usize::try_from(decode_mlir_prefix_varint(&mut cur).ok()?).ok()?;
    if nb == 0 {
        return Some((
            buf.len().saturating_sub(cur.len()),
            V6Region {
                is_isolated,
                arg_types: Vec::new(),
                ops: Vec::new(),
            },
        ));
    }
    let _nv = decode_mlir_prefix_varint(&mut cur).ok()?;
    pos = buf.len().saturating_sub(cur.len());
    let mut arg_types = Vec::new();
    let mut block_ops = Vec::new();
    for b_idx in 0..nb {
        let mut bcur = buf.get(pos..)?;
        let oh = decode_mlir_prefix_varint(&mut bcur).ok()?;
        let nops = usize::try_from(oh >> 1).ok()?;
        let has_args = (oh & 1) != 0;
        if has_args {
            let na = usize::try_from(decode_mlir_prefix_varint(&mut bcur).ok()?).ok()?;
            for _ in 0..na {
                if ver >= 3 {
                    let tl = decode_mlir_prefix_varint(&mut bcur).ok()?;
                    if b_idx == 0 {
                        arg_types.push(usize::try_from(tl >> 1).unwrap_or(0));
                    }
                    if (tl & 1) != 0 {
                        let _ = decode_mlir_prefix_varint(&mut bcur).ok()?;
                    }
                } else {
                    let ty = decode_mlir_prefix_varint(&mut bcur).ok()?;
                    let _loc = decode_mlir_prefix_varint(&mut bcur).ok()?;
                    if b_idx == 0 {
                        arg_types.push(usize::try_from(ty).unwrap_or(0));
                    }
                }
            }
            if ver >= 3 {
                let (&u_flag, after_u) = bcur.split_first()?;
                bcur = after_u;
                if u_flag != 0 {
                    skip_use_list_orders(&mut bcur, na)?;
                }
            }
        }
        pos = buf.len().saturating_sub(bcur.len());
        for _ in 0..nops {
            let (next_p, op_node) = parse_ir_op(buf, pos, ops, ver)?;
            pos = next_p;
            if b_idx == 0 {
                block_ops.push(op_node);
            }
        }
    }
    Some((
        pos,
        V6Region {
            is_isolated,
            arg_types,
            ops: block_ops,
        },
    ))
}

/// Formats an operation inside a function or nested region into canonical `StableHLO` MLIR text.
///
/// # Arguments
///
/// * `op` - Parsed [`V6OpNode`].
/// * `res_lhs` - Pre-assigned SSA result prefix (`""`, `"%r0 = "`, or `"%r0:4 = "`).
/// * `tables` - Decoded [`V6Tables`].
/// * `ssa_names` - Complete SSA value ID -> textual name table for the enclosing block.
/// * `next_tmp` - Mutable counter generating unique SSA result names.
/// * `indent` - Leading indentation spaces.
/// * `out` - Output MLIR text buffer.
#[allow(clippy::too_many_lines)]
#[cfg(test)]
pub(super) fn emit_v6_op(
    op: &V6OpNode,
    res_lhs: &str,
    tables: &V6Tables,
    ssa_names: &[String],
    next_tmp: &mut usize,
    indent: usize,
    out: &mut String,
) {
    let empty_consumed = std::collections::BTreeSet::new();
    emit_v6_op_with_consumers(
        op,
        res_lhs,
        tables,
        ssa_names,
        &empty_consumed,
        next_tmp,
        indent,
        out,
    );
}

/// Emits a single [`V6OpNode`] as textual `StableHLO` / `func` / `sdy` MLIR, tracking which
/// enclosing-block SSA names are consumed by subsequent in-graph operations.
///
/// # Arguments
///
/// * `op` - Parsed [`V6OpNode`].
/// * `res_lhs` - Pre-assigned SSA result prefix (`""`, `"%r0 = "`, `"%r0:4 = "`, or `"%mc_out0"`).
/// * `tables` - Decoded [`V6Tables`].
/// * `ssa_names` - Complete SSA value ID -> textual name table for the enclosing block.
/// * `in_graph_consumed` - Set of SSA names consumed by non-return, non-cast operations in the enclosing block.
/// * `next_tmp` - Mutable counter generating unique SSA result names.
/// * `indent` - Leading indentation spaces.
/// * `out` - Output MLIR text buffer.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(super) fn emit_v6_op_with_consumers(
    op: &V6OpNode,
    res_lhs: &str,
    tables: &V6Tables,
    ssa_names: &[String],
    in_graph_consumed: &std::collections::BTreeSet<&str>,
    next_tmp: &mut usize,
    indent: usize,
    out: &mut String,
) {
    let pad = " ".repeat(indent);
    let opnd_strs: Vec<String> = op
        .operands
        .iter()
        .map(|&id| {
            ssa_names
                .get(id)
                .cloned()
                .unwrap_or_else(|| format!("%v{id}"))
        })
        .collect();
    let prop_vals: &[u64] = op
        .prop_idx
        .and_then(|pi| tables.props.get(pi))
        .map_or(&[], Vec::as_slice);
    let res_tys: Vec<String> = op
        .result_types
        .iter()
        .map(|&ti| tables.fmt_type(ti, 0))
        .collect();

    match op.name.as_str() {
        "func.return" | "stablehlo.return" => {
            if opnd_strs.is_empty() {
                let _ = writeln!(out, "{pad}{}", op.name);
            } else {
                let _ = writeln!(out, "{pad}{} {}", op.name, opnd_strs.join(", "));
            }
        }
        "stablehlo.constant" => {
            let aidx = usize::try_from(prop_vals.first().copied().unwrap_or(0)).unwrap_or(0);
            let (dense_s, ty_s) = tables.fmt_dense_elements(aidx).unwrap_or_else(|| {
                (
                    String::from("dense<0.0>"),
                    res_tys
                        .first()
                        .cloned()
                        .unwrap_or_else(|| String::from("tensor<f32>")),
                )
            });
            let _ = writeln!(out, "{pad}{res_lhs}stablehlo.constant {dense_s} : {ty_s}");
        }
        "stablehlo.dot_general" => {
            let (lb, rb, lc, rc) = if prop_vals.len() >= 5 {
                // VHLO `dot_general_v2` (12 alphabetical ODS properties): [2, 4, 8, 10]
                // VHLO `dot_general_v1` (5 alphabetical ODS properties):  [0, 1, 3, 4]
                let slots = if prop_vals.len() >= 12 {
                    [2_usize, 4, 8, 10]
                } else {
                    [0_usize, 1, 3, 4]
                };
                let fetch_dims = |pos: usize| -> Vec<i64> {
                    let s_idx = slots.get(pos).copied().unwrap_or(0);
                    let a_idx =
                        usize::try_from(prop_vals.get(s_idx).copied().unwrap_or(0)).unwrap_or(0);
                    tables.attr_as_i64_vec(a_idx)
                };
                (fetch_dims(0), fetch_dims(2), fetch_dims(1), fetch_dims(3))
            } else {
                prop_vals
                    .iter()
                    .find_map(|&pv| {
                        let d_idx = usize::try_from(pv).unwrap_or(usize::MAX);
                        match tables.attrs.get(d_idx) {
                            Some(RawV6Attr::DotDims(a, b, c, d)) => {
                                Some((a.clone(), b.clone(), c.clone(), d.clone()))
                            }
                            _ => None,
                        }
                    })
                    .unwrap_or_else(|| (Vec::new(), Vec::new(), vec![1], vec![0]))
            };
            let precs = if prop_vals.len() >= 12 {
                tables.extract_precision_config(prop_vals, &[], &[7], op.dict_attr_idx)
            } else if prop_vals.len() >= 5 {
                tables.extract_precision_config(prop_vals, &[], &[2], op.dict_attr_idx)
            } else {
                tables.extract_precision_config(prop_vals, &[1, 2], &[1, 2], op.dict_attr_idx)
            };
            let prec_suffix = if precs.iter().any(|&p| p != "DEFAULT") {
                format!(", precision = [{}]", precs.join(", "))
            } else {
                String::new()
            };
            let fmt_list = |v: &[i64]| v.iter().map(i64::to_string).collect::<Vec<_>>().join(", ");
            let rty = res_tys.first().map_or("tensor<f32>", String::as_str);
            let _ = writeln!(
                out,
                "{pad}{res_lhs}stablehlo.dot_general {}, {}, #stablehlo.dot<lhs_batching_dimensions = [{}], rhs_batching_dimensions = [{}], lhs_contracting_dimensions = [{}], rhs_contracting_dimensions = [{}]>{prec_suffix} : () -> {rty}",
                opnd_strs.first().map_or("%arg0", String::as_str),
                opnd_strs.get(1).map_or("%arg1", String::as_str),
                fmt_list(&lb),
                fmt_list(&rb),
                fmt_list(&lc),
                fmt_list(&rc),
            );
        }
        "stablehlo.broadcast" => {
            let aidx = usize::try_from(prop_vals.first().copied().unwrap_or(0)).unwrap_or(0);
            let lead_count = tables.attr_as_i64_vec(aidx).len();
            let out_rank = op
                .result_types
                .first()
                .and_then(|&ti| match tables.types.get(ti) {
                    Some(RawV6Type::Tensor(d, _)) => Some(d.len()),
                    _ => None,
                })
                .unwrap_or(lead_count);
            let ds = (lead_count..out_rank)
                .map(|idx| idx.to_string())
                .collect::<Vec<_>>()
                .join(", ");
            let rty = res_tys.first().map_or("tensor<f32>", String::as_str);
            let _ = writeln!(
                out,
                "{pad}{res_lhs}stablehlo.broadcast_in_dim {}, dims = [{ds}] : () -> {rty}",
                opnd_strs.first().map_or("%arg0", String::as_str),
            );
        }
        "stablehlo.broadcast_in_dim" => {
            let aidx = usize::try_from(prop_vals.first().copied().unwrap_or(0)).unwrap_or(0);
            let dims = tables.attr_as_i64_vec(aidx);
            let ds = dims
                .iter()
                .map(i64::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            let rty = res_tys.first().map_or("tensor<f32>", String::as_str);
            let _ = writeln!(
                out,
                "{pad}{res_lhs}stablehlo.broadcast_in_dim {}, dims = [{ds}] : () -> {rty}",
                opnd_strs.first().map_or("%arg0", String::as_str),
            );
        }
        "stablehlo.transpose" => {
            let aidx = usize::try_from(prop_vals.first().copied().unwrap_or(0)).unwrap_or(0);
            let perm = tables.attr_as_i64_vec(aidx);
            let ps = perm
                .iter()
                .map(i64::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            let rty = res_tys.first().map_or("tensor<f32>", String::as_str);
            let _ = writeln!(
                out,
                "{pad}{res_lhs}stablehlo.transpose {}, dims = [{ps}] : () -> {rty}",
                opnd_strs.first().map_or("%arg0", String::as_str),
            );
        }
        "stablehlo.slice" => {
            // MLIR ODS alphabetical property order: [limit_indices, start_indices, strides].
            let limit_attr_idx =
                usize::try_from(prop_vals.first().copied().unwrap_or(0)).unwrap_or(0);
            let start_attr_idx =
                usize::try_from(prop_vals.get(1).copied().unwrap_or(0)).unwrap_or(0);
            let stride_attr_idx =
                usize::try_from(prop_vals.get(2).copied().unwrap_or(0)).unwrap_or(0);
            let starts = tables.attr_as_i64_vec(start_attr_idx);
            let limits = tables.attr_as_i64_vec(limit_attr_idx);
            let strides = tables.attr_as_i64_vec(stride_attr_idx);
            let specs: Vec<String> = (0..starts.len())
                .map(|i| {
                    let a = starts.get(i).copied().unwrap_or(0);
                    let b = limits.get(i).copied().unwrap_or(1);
                    let c = strides.get(i).copied().unwrap_or(1);
                    format!("{a}:{b}:{c}")
                })
                .collect();
            let rty = res_tys.first().map_or("tensor<f32>", String::as_str);
            let _ = writeln!(
                out,
                "{pad}{res_lhs}stablehlo.slice {} [{}] : () -> {rty}",
                opnd_strs.first().map_or("%arg0", String::as_str),
                specs.join(", "),
            );
        }
        "stablehlo.dynamic_slice" => {
            let sz_idx = usize::try_from(prop_vals.first().copied().unwrap_or(0)).unwrap_or(0);
            let sizes = tables.attr_as_i64_vec(sz_idx);
            let ss = sizes
                .iter()
                .map(i64::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            let rty = res_tys.first().map_or("tensor<f32>", String::as_str);
            let _ = writeln!(
                out,
                "{pad}{res_lhs}stablehlo.dynamic_slice {}, sizes = [{ss}] : () -> {rty}",
                opnd_strs.join(", "),
            );
        }
        "stablehlo.compare" => {
            // ODS props = [compare_type(optional), comparison_direction]: scan for `CmpDir`.
            let dir = prop_vals
                .iter()
                .find_map(|&pv| {
                    let direct = usize::try_from(pv).ok().and_then(|i| tables.attrs.get(i));
                    let shifted = if (pv & 1) != 0 {
                        usize::try_from(pv >> 1)
                            .ok()
                            .and_then(|i| tables.attrs.get(i))
                    } else {
                        None
                    };
                    match direct.or(shifted) {
                        Some(RawV6Attr::CmpDir(d)) => Some(*d),
                        _ => None,
                    }
                })
                .unwrap_or("EQ");
            let rty = res_tys.first().map_or("tensor<i1>", String::as_str);
            let _ = writeln!(
                out,
                "{pad}{res_lhs}stablehlo.compare {dir}, {}, {} : () -> {rty}",
                opnd_strs.first().map_or("%arg0", String::as_str),
                opnd_strs.get(1).map_or("%arg0", String::as_str),
            );
        }
        "stablehlo.iota" => {
            let dim = prop_vals
                .first()
                .and_then(|&pv| tables.prop_i64(pv))
                .unwrap_or(0);
            let rty = res_tys.first().map_or("tensor<f32>", String::as_str);
            let _ = writeln!(
                out,
                r#"{pad}{res_lhs}"stablehlo.iota"() {{iota_dimension = {dim} : i64}} : () -> {rty}"#,
            );
        }
        "stablehlo.concatenate" => {
            let dim = prop_vals
                .first()
                .and_then(|&pv| tables.prop_i64(pv))
                .unwrap_or(0);
            let rty = res_tys.first().map_or("tensor<f32>", String::as_str);
            let _ = writeln!(
                out,
                r#"{pad}{res_lhs}"stablehlo.concatenate"({}) {{dimension = {dim} : i64}} : () -> {rty}"#,
                opnd_strs.join(", "),
            );
        }
        "stablehlo.pad" => {
            // ODS alphabetical order: [edge_padding_high, edge_padding_low, interior_padding]
            let high = prop_vals
                .first()
                .map_or_else(Vec::new, |&pv| tables.prop_i64_vec(pv));
            let low = prop_vals
                .get(1)
                .map_or_else(Vec::new, |&pv| tables.prop_i64_vec(pv));
            let inter = prop_vals
                .get(2)
                .map_or_else(Vec::new, |&pv| tables.prop_i64_vec(pv));
            let fmt_v = |v: &[i64]| v.iter().map(i64::to_string).collect::<Vec<_>>().join(", ");
            let rty = res_tys.first().map_or("tensor<f32>", String::as_str);
            let _ = writeln!(
                out,
                r#"{pad}{res_lhs}"stablehlo.pad"({}, {}) {{edge_padding_low = array<i64: {}>, edge_padding_high = array<i64: {}>, interior_padding = array<i64: {}>}} : () -> {rty}"#,
                opnd_strs.first().map_or("%arg0", String::as_str),
                opnd_strs.get(1).map_or("%arg0", String::as_str),
                fmt_v(&low),
                fmt_v(&high),
                fmt_v(&inter),
            );
        }
        "stablehlo.reverse" => {
            let dims = prop_vals
                .first()
                .map_or_else(Vec::new, |&pv| tables.prop_i64_vec(pv));
            let ds = dims
                .iter()
                .map(i64::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            let rty = res_tys.first().map_or("tensor<f32>", String::as_str);
            let _ = writeln!(
                out,
                r#"{pad}{res_lhs}"stablehlo.reverse"({}) {{dimensions = array<i64: {ds}>}} : () -> {rty}"#,
                opnd_strs.first().map_or("%arg0", String::as_str),
            );
        }
        "stablehlo.reduce_window" => {
            // ODS alphabetical order: [base_dilations(opt), padding(opt), window_dilations(opt), window_dimensions, window_strides(opt)]
            let fmt_v = |v: &[i64]| v.iter().map(i64::to_string).collect::<Vec<_>>().join(", ");
            let b_dil = prop_vals
                .first()
                .map_or_else(Vec::new, |&pv| tables.prop_i64_vec(pv));
            let pad_flat = prop_vals
                .get(1)
                .map_or_else(Vec::new, |&pv| tables.prop_i64_vec(pv));
            let w_dil = prop_vals
                .get(2)
                .map_or_else(Vec::new, |&pv| tables.prop_i64_vec(pv));
            let w_dims = prop_vals
                .get(3)
                .map_or_else(Vec::new, |&pv| tables.prop_i64_vec(pv));
            let w_strides = prop_vals
                .get(4)
                .map_or_else(Vec::new, |&pv| tables.prop_i64_vec(pv));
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
                r#"{pad}{res_lhs}"stablehlo.reduce_window"({}) ({{"#,
                opnd_strs.join(", ")
            );
            if let Some(reg) = op.regions.first() {
                emit_v6_region_body(reg, tables, ssa_names, next_tmp, indent + 2, out);
            }
            let _ = writeln!(out, "{pad}}}){attr_str} : () -> {rty}");
        }
        "stablehlo.scatter" => {
            let fmt_v = |v: &[i64]| v.iter().map(i64::to_string).collect::<Vec<_>>().join(", ");
            let mut sdn_opt = None;
            for &pv in prop_vals {
                let idx = usize::try_from(pv).unwrap_or(usize::MAX);
                if let Some(RawV6Attr::ScatterDims(uwd, iwd, ib, sib, sd2o, ivd)) =
                    tables.attrs.get(idx)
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
        "stablehlo.gather" => {
            let fmt_v = |v: &[i64]| v.iter().map(i64::to_string).collect::<Vec<_>>().join(", ");
            let mut gdn_opt = None;
            let mut slice_sizes = Vec::new();
            for &pv in prop_vals {
                let idx = usize::try_from(pv).unwrap_or(usize::MAX);
                match tables.attrs.get(idx) {
                    Some(RawV6Attr::GatherDims(off, col, ob, sib, sim, ivd)) => {
                        gdn_opt = Some((
                            off.clone(),
                            col.clone(),
                            ob.clone(),
                            sib.clone(),
                            sim.clone(),
                            *ivd,
                        ));
                    }
                    Some(RawV6Attr::DenseArray(..) | RawV6Attr::DenseElements(..)) => {
                        slice_sizes = tables.attr_as_i64_vec(idx);
                    }
                    _ => {}
                }
            }
            if gdn_opt.is_none() && prop_vals.len() >= 8 {
                let p_idx =
                    |i: usize| usize::try_from(prop_vals.get(i).copied().unwrap_or(0)).unwrap_or(0);
                let col = tables.attr_as_i64_vec(p_idx(0));
                let ivd = tables.attr_as_i64(p_idx(1)).unwrap_or(0);
                let off = tables.attr_as_i64_vec(p_idx(3));
                let ob = tables.attr_as_i64_vec(p_idx(4));
                slice_sizes = tables.attr_as_i64_vec(p_idx(5));
                let sim = tables.attr_as_i64_vec(p_idx(6));
                let sib = tables.attr_as_i64_vec(p_idx(7));
                gdn_opt = Some((off, col, ob, sib, sim, ivd));
            } else if gdn_opt.is_none() && prop_vals.len() >= 6 {
                let p_idx =
                    |i: usize| usize::try_from(prop_vals.get(i).copied().unwrap_or(0)).unwrap_or(0);
                let col = tables.attr_as_i64_vec(p_idx(0));
                let ivd = tables.attr_as_i64(p_idx(1)).unwrap_or(0);
                let off = tables.attr_as_i64_vec(p_idx(3));
                slice_sizes = tables.attr_as_i64_vec(p_idx(4));
                let sim = tables.attr_as_i64_vec(p_idx(5));
                gdn_opt = Some((off, col, Vec::new(), Vec::new(), sim, ivd));
            }
            let rty = res_tys.first().map_or("tensor<f32>", String::as_str);
            if let Some((off, col, ob, sib, sim, ivd)) = gdn_opt {
                let _ = writeln!(
                    out,
                    r#"{pad}{res_lhs}"stablehlo.gather"({}) {{offset_dims = array<i64: {}>, collapsed_slice_dims = array<i64: {}>, operand_batching_dims = array<i64: {}>, start_indices_batching_dims = array<i64: {}>, start_index_map = array<i64: {}>, index_vector_dim = {ivd} : i64, slice_sizes = array<i64: {}>}} : () -> {rty}"#,
                    opnd_strs.join(", "),
                    fmt_v(&off),
                    fmt_v(&col),
                    fmt_v(&ob),
                    fmt_v(&sib),
                    fmt_v(&sim),
                    fmt_v(&slice_sizes),
                );
            } else {
                let _ = writeln!(
                    out,
                    "{pad}{res_lhs}stablehlo.gather {} : () -> {rty}",
                    opnd_strs.join(", ")
                );
            }
        }
        "stablehlo.sort" => {
            let dim = prop_vals
                .first()
                .and_then(|&pv| tables.prop_i64(pv))
                .unwrap_or(-1);
            let rty = if res_tys.len() <= 1 {
                String::from(res_tys.first().map_or("tensor<f32>", String::as_str))
            } else {
                format!("({})", res_tys.join(", "))
            };
            let _ = writeln!(
                out,
                r#"{pad}{res_lhs}"stablehlo.sort"({}) ({{"#,
                opnd_strs.join(", ")
            );
            if let Some(reg) = op.regions.first() {
                let fast_cmp_dir = (reg.ops.len() > 3 && reg.arg_types.len() >= 2)
                    .then(|| {
                        reg.ops
                            .iter()
                            .filter(|so| so.name == "stablehlo.compare")
                            .find_map(|so| {
                                let sp = so
                                    .prop_idx
                                    .and_then(|pi| tables.props.get(pi))
                                    .map_or(&[][..], Vec::as_slice);
                                sp.iter().find_map(|&pv| {
                                    let direct =
                                        usize::try_from(pv).ok().and_then(|i| tables.attrs.get(i));
                                    let shifted = ((pv & 1) != 0)
                                        .then(|| {
                                            usize::try_from(pv >> 1)
                                                .ok()
                                                .and_then(|i| tables.attrs.get(i))
                                        })
                                        .flatten();
                                    match direct.or(shifted) {
                                        Some(RawV6Attr::CmpDir(d))
                                            if matches!(*d, "LT" | "LE" | "GT" | "GE") =>
                                        {
                                            Some(*d)
                                        }
                                        _ => None,
                                    }
                                })
                            })
                    })
                    .flatten();
                if let Some(dir) = fast_cmp_dir {
                    let bpad = " ".repeat(indent + 2);
                    let a0_ty = tables.fmt_type(reg.arg_types.first().copied().unwrap_or(0), 0);
                    let _ = writeln!(
                        out,
                        "{bpad}^bb0(%sc_lhs: {a0_ty}, %sc_rhs: {a0_ty}):\n{bpad}%sc_cmp = stablehlo.compare {dir}, %sc_lhs, %sc_rhs : () -> tensor<i1>\n{bpad}stablehlo.return %sc_cmp"
                    );
                } else {
                    emit_v6_region_body(reg, tables, ssa_names, next_tmp, indent + 2, out);
                }
            }
            let _ = writeln!(out, "{pad}}}) {{dimension = {dim} : i64}} : () -> {rty}");
        }
        "chlo.top_k" => {
            let k_val = prop_vals
                .first()
                .and_then(|&pv| tables.prop_i64(pv))
                .unwrap_or(1);
            let rty = if res_tys.len() <= 1 {
                String::from(res_tys.first().map_or("tensor<f32>", String::as_str))
            } else {
                format!("({})", res_tys.join(", "))
            };
            let _ = writeln!(
                out,
                r#"{pad}{res_lhs}"stablehlo.top_k"({}) {{k = {k_val} : i64}} : () -> {rty}"#,
                opnd_strs.join(", ")
            );
        }
        "stablehlo.get_tuple_element" => {
            let raw_idx = prop_vals.first().copied().unwrap_or(0);
            let elem_i = match tables.attrs.get(usize::try_from(raw_idx).unwrap_or(0)) {
                Some(RawV6Attr::Int(v)) => *v,
                _ => 0,
            };
            let rty = res_tys.first().map_or("tensor<f32>", String::as_str);
            let _ = writeln!(
                out,
                "{pad}{res_lhs}stablehlo.get_tuple_element {}[{elem_i}] : () -> {rty}",
                opnd_strs.first().map_or("%arg0", String::as_str),
            );
        }
        "stablehlo.reduce" => {
            let dim_idx = usize::try_from(prop_vals.first().copied().unwrap_or(0)).unwrap_or(0);
            let dims = tables.attr_as_i64_vec(dim_idx);
            let ds = dims
                .iter()
                .map(i64::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            let rty = if res_tys.len() <= 1 {
                String::from(res_tys.first().map_or("tensor<f32>", String::as_str))
            } else {
                format!("({})", res_tys.join(", "))
            };
            let _ = writeln!(
                out,
                r#"{pad}{res_lhs}"stablehlo.reduce"({}) ({{"#,
                opnd_strs.join(", "),
            );
            if let Some(reg) = op.regions.first() {
                emit_v6_region_body(reg, tables, ssa_names, next_tmp, indent + 2, out);
            }
            let _ = writeln!(
                out,
                "{pad}}}) {{dimensions = array<i64: {ds}>}} : () -> {rty}"
            );
        }
        "stablehlo.while" => {
            let rty = if res_tys.len() == 1 {
                res_tys.first().cloned().unwrap_or_default()
            } else {
                format!("({})", res_tys.join(", "))
            };
            let _ = writeln!(
                out,
                r#"{pad}{res_lhs}"stablehlo.while"({}) ({{"#,
                opnd_strs.join(", ")
            );
            if let Some(cond_reg) = op.regions.first() {
                emit_v6_region_body(cond_reg, tables, ssa_names, next_tmp, indent + 2, out);
            }
            let _ = writeln!(out, "{pad}}}, {{");
            if let Some(do_reg) = op.regions.get(1) {
                emit_v6_region_body(do_reg, tables, ssa_names, next_tmp, indent + 2, out);
            }
            let _ = writeln!(out, "{pad}}}) : () -> {rty}");
        }
        "stablehlo.case" => {
            let rty = if res_tys.len() == 1 {
                res_tys.first().cloned().unwrap_or_default()
            } else {
                format!("({})", res_tys.join(", "))
            };
            let idx_opnd = opnd_strs.first().map_or("%arg0", String::as_str);
            let _ = write!(out, r#"{pad}{res_lhs}"stablehlo.case"({idx_opnd}) ("#);
            for (r_i, reg) in op.regions.iter().enumerate() {
                if r_i > 0 {
                    let _ = write!(out, ", ");
                }
                let _ = writeln!(out, "{{");
                let mut branch_ssa = if reg.is_isolated {
                    Vec::new()
                } else {
                    ssa_names.to_vec()
                };
                emit_v6_ops(&reg.ops, tables, &mut branch_ssa, next_tmp, indent + 2, out);
                let _ = write!(out, "{pad}}}");
            }
            let _ = writeln!(out, ") : () -> {rty}");
        }
        "func.call" => {
            let callee = prop_vals
                .iter()
                .find_map(|&pv| {
                    let idx = usize::try_from(pv).ok()?;
                    let s = match tables.attrs.get(idx) {
                        Some(RawV6Attr::SymRef(s) | RawV6Attr::Str(s)) => s.as_str(),
                        _ => "",
                    };
                    (!s.is_empty()).then_some(s)
                })
                .or_else(|| {
                    let di = op.dict_attr_idx?;
                    if let Some(RawV6Attr::Dict(pairs)) = tables.attrs.get(di) {
                        for &(_k, v_i) in pairs {
                            if let Some(RawV6Attr::SymRef(s) | RawV6Attr::Str(s)) =
                                tables.attrs.get(v_i)
                                && !s.is_empty()
                            {
                                return Some(s.as_str());
                            }
                        }
                    }
                    None
                })
                .unwrap_or("helper");
            let rty = if res_tys.len() == 1 {
                res_tys.first().cloned().unwrap_or_default()
            } else {
                format!("({})", res_tys.join(", "))
            };
            let _ = writeln!(
                out,
                "{pad}{res_lhs}func.call @{callee}({}) : () -> {rty}",
                opnd_strs.join(", ")
            );
        }
        "stablehlo.composite" => {
            let find_decomp = |require_impl: bool| -> Option<&str> {
                for &pv in prop_vals {
                    for cand in [pv, pv >> 1] {
                        let idx = usize::try_from(cand).unwrap_or(usize::MAX);
                        if let Some(RawV6Attr::SymRef(s) | RawV6Attr::Str(s)) =
                            tables.attrs.get(idx)
                            && !s.is_empty()
                            && (!require_impl || s.contains(".impl"))
                        {
                            return Some(s.as_str());
                        }
                    }
                }
                if let Some(di) = op.dict_attr_idx
                    && let Some(vi) = tables.dict_get(di, "decomposition")
                    && let Some(RawV6Attr::SymRef(s) | RawV6Attr::Str(s)) = tables.attrs.get(vi)
                    && !s.is_empty()
                {
                    return Some(s.as_str());
                }
                None
            };
            let callee = find_decomp(true)
                .or_else(|| find_decomp(false))
                .unwrap_or("helper");
            let rty = if res_tys.len() == 1 {
                res_tys.first().cloned().unwrap_or_default()
            } else {
                format!("({})", res_tys.join(", "))
            };
            let _ = writeln!(
                out,
                "{pad}{res_lhs}func.call @{callee}({}) : () -> {rty}",
                opnd_strs.join(", ")
            );
        }
        "stablehlo.custom_call" => {
            let bc_str = prop_vals
                .get(1)
                .and_then(|&pv| tables.attrs.get(usize::try_from(pv).ok()?))
                .and_then(|a| match a {
                    RawV6Attr::Str(s) if s.contains("\"body\":") => Some(s.clone()),
                    _ => None,
                })
                .or_else(|| {
                    for &pv in prop_vals {
                        for cand in [pv, pv >> 1] {
                            let idx = usize::try_from(cand).unwrap_or(usize::MAX);
                            if let Some(RawV6Attr::Str(s)) = tables.attrs.get(idx)
                                && s.contains("\"body\":")
                            {
                                return Some(s.clone());
                            }
                        }
                    }
                    if let Some(di) = op.dict_attr_idx
                        && let Some(RawV6Attr::Dict(pairs)) = tables.attrs.get(di)
                    {
                        for &(_k, v_i) in pairs {
                            if let Some(RawV6Attr::Str(s)) = tables.attrs.get(v_i)
                                && s.contains("\"body\":")
                            {
                                return Some(s.clone());
                            }
                        }
                    }
                    None
                })
                .unwrap_or_default();
            let target = prop_vals
                .iter()
                .find_map(|&pv| {
                    let raw = if (pv & 1) != 0
                        && usize::try_from(pv).unwrap_or(usize::MAX) >= tables.attrs.len()
                    {
                        pv >> 1
                    } else {
                        pv
                    };
                    let idx = usize::try_from(raw).unwrap_or(usize::MAX);
                    match tables.attrs.get(idx) {
                        Some(RawV6Attr::Str(s))
                            if s.starts_with("mhlo.")
                                || s.starts_with("chlo.")
                                || s.starts_with("tpu_")
                                || s.starts_with("SPMD")
                                || matches!(
                                    s.as_str(),
                                    "Sharding" | "Eigh" | "Qr" | "Lu" | "TopK"
                                ) =>
                        {
                            Some(s.clone())
                        }
                        _ => None,
                    }
                })
                .or_else(|| {
                    prop_vals
                        .get(2)
                        .and_then(|&pv| tables.attrs.get(usize::try_from(pv).unwrap_or(usize::MAX)))
                        .and_then(|a| match a {
                            RawV6Attr::Str(s) if !s.is_empty() => Some(s.clone()),
                            _ => None,
                        })
                })
                .unwrap_or_else(|| {
                    for &pv in prop_vals {
                        let idx = usize::try_from(
                            if (pv & 1) != 0
                                && usize::try_from(pv).unwrap_or(usize::MAX) >= tables.attrs.len()
                            {
                                pv >> 1
                            } else {
                                pv
                            },
                        )
                        .unwrap_or(0);
                        if let Some(RawV6Attr::Str(s)) = tables.attrs.get(idx)
                            && !s.is_empty()
                            && !s.starts_with('{')
                            && !s.chars().all(|c| c.is_ascii_digit())
                        {
                            return s.clone();
                        }
                    }
                    String::from("custom_target")
                });
            let rty_multi = if res_tys.len() <= 1 {
                String::from(res_tys.first().map_or("tensor<f32>", String::as_str))
            } else {
                format!("({})", res_tys.join(", "))
            };
            let rty = res_tys.first().map_or("tensor<f32>", String::as_str);
            if let Some(stem) = target
                .strip_prefix("mhlo.")
                .or_else(|| target.strip_prefix("chlo."))
            {
                if matches!(stem, "topk" | "top_k") {
                    if let [tup_ti] = op.result_types.as_slice()
                        && let Some(RawV6Type::Tuple(elem_tys)) = tables.types.get(*tup_ti)
                        && elem_tys.len() >= 2
                    {
                        let tk_tmp = format!("%tk{}", *next_tmp);
                        *next_tmp += 1;
                        let elem_strs: Vec<String> =
                            elem_tys.iter().map(|&t| tables.fmt_type(t, 0)).collect();
                        let _ = writeln!(
                            out,
                            r#"{pad}{tk_tmp}:{} = "stablehlo.top_k"({}) : () -> ({})"#,
                            elem_tys.len(),
                            opnd_strs.join(", "),
                            elem_strs.join(", ")
                        );
                        let refs: Vec<String> = (0..elem_tys.len())
                            .map(|i| format!("{tk_tmp}#{i}"))
                            .collect();
                        let _ = writeln!(
                            out,
                            "{pad}{res_lhs}stablehlo.tuple {} : () -> {rty}",
                            refs.join(", ")
                        );
                        return;
                    }
                    let _ = writeln!(
                        out,
                        r#"{pad}{res_lhs}"stablehlo.top_k"({}) : () -> {rty_multi}"#,
                        opnd_strs.join(", ")
                    );
                    return;
                }
                let _ = writeln!(
                    out,
                    r#"{pad}{res_lhs}"chlo.{stem}"({}) : () -> {rty_multi}"#,
                    opnd_strs.join(", ")
                );
                return;
            }
            let mosaic_done = matches!(target.as_str(), "tpu_custom_call" | "mosaic_custom_call")
                && try_emit_mosaic_custom_call(
                    &bc_str, &opnd_strs, res_lhs, rty, &pad, next_tmp, out,
                )
                .unwrap_or(false);
            if !mosaic_done {
                let sharding_val = op.dict_attr_idx.and_then(|di| match tables.attrs.get(di) {
                    Some(RawV6Attr::Dict(pairs)) => {
                        for &(k_i, v_i) in pairs {
                            if let Some(RawV6Attr::Str(vs)) = tables.attrs.get(v_i)
                                && (vs.starts_with("{devices=")
                                    || vs.starts_with("{replicated")
                                    || vs.starts_with("{maximal")
                                    || vs.starts_with("{manual")
                                    || matches!(
                                        tables.attrs.get(k_i),
                                        Some(RawV6Attr::Str(ks)) if ks.contains("sharding")
                                    ))
                            {
                                return Some(vs.clone());
                            }
                        }
                        None
                    }
                    _ => None,
                });
                let extra_sh = sharding_val
                    .map(|s| format!(", mhlo.sharding = \"{s}\""))
                    .unwrap_or_default();
                let _ = writeln!(
                    out,
                    r#"{pad}{res_lhs}"stablehlo.custom_call"({}) {{call_target_name = "{target}"{extra_sh}}} : () -> {rty_multi}"#,
                    opnd_strs.join(", ")
                );
            }
        }
        "stablehlo.send" => {
            let cid = prop_vals
                .first()
                .and_then(|&pv| tables.attr_as_i64(usize::try_from(pv).ok()?))
                .unwrap_or(1);
            let rty = res_tys.first().map_or("!stablehlo.token", String::as_str);
            let _ = writeln!(
                out,
                r#"{pad}{res_lhs}"stablehlo.send"({}) {{channel_id = {cid} : i64}} : () -> {rty}"#,
                opnd_strs.join(", ")
            );
        }
        "stablehlo.recv" => {
            let cid = prop_vals
                .first()
                .and_then(|&pv| tables.attr_as_i64(usize::try_from(pv).ok()?))
                .unwrap_or(2);
            let rty = format!("({})", res_tys.join(", "));
            let _ = writeln!(
                out,
                r#"{pad}{res_lhs}"stablehlo.recv"({}) {{channel_id = {cid} : i64}} : () -> {rty}"#,
                opnd_strs.join(", ")
            );
        }
        "stablehlo.all_reduce" | "stablehlo.reduce_scatter"
            if let Some(reg) = op.regions.first() =>
        {
            let rty = res_tys.first().map_or("tensor<f32>", String::as_str);
            let mut attr_parts = Vec::new();
            if op.name == "stablehlo.reduce_scatter" {
                let sdim = prop_vals
                    .get(2)
                    .and_then(|&pv| tables.attr_as_i64(usize::try_from(pv).ok()?))
                    .unwrap_or(0);
                attr_parts.push(format!("scatter_dimension = {sdim} : i64"));
            }
            if let Some(rg_attr) =
                tables.extract_collective_replica_groups_attr(prop_vals, op.dict_attr_idx)
            {
                attr_parts.push(rg_attr);
            }
            let extra = if attr_parts.is_empty() {
                String::new()
            } else {
                format!(" {{{}}}", attr_parts.join(", "))
            };
            let qname = format!("\"{}\"", op.name);
            let _ = writeln!(out, "{pad}{res_lhs}{qname}({}) ({{", opnd_strs.join(", "));
            emit_v6_region_body(reg, tables, ssa_names, next_tmp, indent + 2, out);
            let _ = writeln!(out, "{pad}}}){extra} : () -> {rty}");
        }
        "stablehlo.all_gather" => {
            let ag_dim = prop_vals
                .first()
                .and_then(|&pv| tables.attr_as_i64(usize::try_from(pv).ok()?))
                .unwrap_or(0);
            let rg_suffix = tables
                .extract_collective_replica_groups_attr(prop_vals, op.dict_attr_idx)
                .map(|s| format!(", {s}"))
                .unwrap_or_default();
            let rty = res_tys.first().map_or("tensor<f32>", String::as_str);
            let _ = writeln!(
                out,
                r#"{pad}{res_lhs}"stablehlo.all_gather"({}) {{all_gather_dim = {ag_dim} : i64{rg_suffix}}} : () -> {rty}"#,
                opnd_strs.join(", ")
            );
        }
        "stablehlo.all_to_all" => {
            let concat_dim = prop_vals
                .get(1)
                .and_then(|&pv| tables.attr_as_i64(usize::try_from(pv).ok()?))
                .unwrap_or(0);
            let split_dim = prop_vals
                .get(4)
                .and_then(|&pv| tables.attr_as_i64(usize::try_from(pv).ok()?))
                .unwrap_or(0);
            let rg_suffix = tables
                .extract_collective_replica_groups_attr(prop_vals, op.dict_attr_idx)
                .map(|s| format!(", {s}"))
                .unwrap_or_default();
            let rty = res_tys.first().map_or("tensor<f32>", String::as_str);
            let _ = writeln!(
                out,
                r#"{pad}{res_lhs}"stablehlo.all_to_all"({}) {{split_dimension = {split_dim} : i64, concat_dimension = {concat_dim} : i64{rg_suffix}}} : () -> {rty}"#,
                opnd_strs.join(", ")
            );
        }
        "stablehlo.convolution" => {
            let fmt_i64s = |v: &[i64]| v.iter().map(i64::to_string).collect::<Vec<_>>().join(", ");
            let rty = res_tys.first().map_or("tensor<f32>", String::as_str);
            let precs = if prop_vals.len() >= 17 {
                tables.extract_precision_config(prop_vals, &[], &[13], op.dict_attr_idx)
            } else {
                tables.extract_precision_config(prop_vals, &[5], &[5], op.dict_attr_idx)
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
                        .and_then(|&pv| tables.attr_as_i64(usize::try_from(pv).ok()?))
                        .unwrap_or(def)
                };
                let get_v = |slot: usize| {
                    prop_vals
                        .get(slot)
                        .and_then(|&pv| usize::try_from(pv).ok())
                        .map(|idx| tables.attr_as_i64_vec(idx))
                        .unwrap_or_default()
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
                let stride_s = prop_vals.first().filter(|&&v| (v & 1) != 0).map_or_else(
                    || vec![1, 1],
                    |&v| tables.attr_as_i64_vec(usize::try_from(v >> 1).unwrap_or(0)),
                );
                let _ = writeln!(
                    out,
                    r#"{pad}{res_lhs}"stablehlo.convolution"({}) {{window_strides = array<i64: {}>, feature_group_count = 1 : i64, batch_group_count = 1 : i64{prec_suffix}}} : () -> {rty}"#,
                    opnd_strs.join(", "),
                    fmt_i64s(&stride_s),
                );
            }
        }
        "sdy.manual_computation" if let Some(reg) = op.regions.first() => {
            let in_sh_list = prop_vals
                .first()
                .and_then(|&pv| usize::try_from(pv).ok())
                .map(|idx| tables.sdy_per_value_op_shardings(idx))
                .unwrap_or_default();
            let out_sh_list = prop_vals
                .get(2)
                .and_then(|&pv| usize::try_from(pv).ok())
                .map(|idx| tables.sdy_per_value_op_shardings(idx))
                .unwrap_or_default();
            let mut local_ssa = if reg.is_isolated {
                Vec::new()
            } else {
                ssa_names.to_vec()
            };
            let base = *next_tmp;
            *next_tmp += 1;
            for (i, &ty_i) in reg.arg_types.iter().enumerate() {
                let outer_opnd = opnd_strs.get(i).map_or("%arg0", String::as_str);
                let in_sh = in_sh_list.get(i).map_or("{replicated}", String::as_str);
                let local_ty = tables.fmt_type(ty_i, 0);
                let shard_ssa = format!("%mc_in{base}_{i}");
                let _ = writeln!(
                    out,
                    r#"{pad}{shard_ssa} = stablehlo.custom_call @SPMDFullToShardShape({outer_opnd}) {{call_target_name = "SPMDFullToShardShape", mhlo.sharding = "{in_sh}"}} : () -> {local_ty}"#,
                );
                local_ssa.push(shard_ssa);
            }
            let body_end = reg
                .ops
                .iter()
                .position(|sub| sub.name == "sdy.return")
                .unwrap_or(reg.ops.len());
            let body_slice = reg.ops.get(..body_end).unwrap_or(&[]);
            let local_ssa_types = collect_region_ssa_types(reg, ssa_names.len(), body_slice);
            emit_v6_ops(body_slice, tables, &mut local_ssa, next_tmp, indent, out);
            let ret_op = reg.ops.get(body_end);
            let num_mc_results = op.result_types.len().max(1);
            for r_idx in 0..num_mc_results {
                let ret_val_idx = ret_op
                    .and_then(|ro| ro.operands.get(r_idx).copied())
                    .unwrap_or(0);
                let ret_ssa = local_ssa.get(ret_val_idx).map_or("%arg0", String::as_str);
                let local_out_ty = local_ssa_types
                    .get(ret_val_idx)
                    .and_then(|&opt_ti| opt_ti)
                    .or_else(|| {
                        body_slice
                            .iter()
                            .rev()
                            .find(|lo| lo.name != "builtin.unrealized_conversion_cast")
                            .and_then(|lo| lo.result_types.first().copied())
                    })
                    .or_else(|| reg.arg_types.first().copied())
                    .map(|ti| tables.fmt_type(ti, 0))
                    .or_else(|| res_tys.get(r_idx).cloned())
                    .unwrap_or_else(|| String::from("tensor<f32>"));
                let out_sh = out_sh_list
                    .get(r_idx)
                    .map_or("{replicated}", String::as_str);
                let (out_ssa_key, out_lhs) = if op.result_types.len() > 1 {
                    let key = format!("{res_lhs}_{r_idx}");
                    let lhs = format!("{key} = ");
                    (key, lhs)
                } else {
                    (
                        String::from(res_lhs.trim_end_matches(" = ")),
                        String::from(res_lhs),
                    )
                };
                let emitted_out_ty = if in_graph_consumed.contains(out_ssa_key.as_str()) {
                    res_tys.get(r_idx).cloned().unwrap_or(local_out_ty)
                } else {
                    local_out_ty
                };
                let _ = writeln!(
                    out,
                    r#"{pad}{out_lhs}stablehlo.custom_call @SPMDShardToFullShape({ret_ssa}) {{call_target_name = "SPMDShardToFullShape", mhlo.sharding = "{out_sh}"}} : () -> {emitted_out_ty}"#,
                );
            }
        }
        "builtin.unrealized_conversion_cast" => {}
        _ => {
            let rty = if res_tys.len() <= 1 {
                String::from(res_tys.first().map_or("tensor<f32>", String::as_str))
            } else {
                format!("({})", res_tys.join(", "))
            };
            let _ = writeln!(
                out,
                "{pad}{res_lhs}{} {} : () -> {rty}",
                op.name,
                opnd_strs.join(", ")
            );
        }
    }
}
