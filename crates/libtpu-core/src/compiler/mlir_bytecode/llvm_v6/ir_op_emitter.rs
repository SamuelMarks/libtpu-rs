//! Section 4 (`kIR`) operation/region stream decoder and canonical `StableHLO` op emitter.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use std::fmt::Write as _;

/// Control-flow, function/composite/custom calls, SPMD collectives, and Shardy (`sdy`) emitters.
///
mod collectives_control_flow;
/// Contraction, convolution, window-reduction, gather, and scatter emitters.
///
mod dot_conv_gather_scatter;

pub(super) use self::collectives_control_flow::{
    emit_call_or_composite_v6, emit_collective_or_channel_v6, emit_control_flow_v6,
    emit_custom_call_v6, emit_sdy_manual_computation_v6,
};
pub(super) use self::dot_conv_gather_scatter::{
    classify_and_decode_dot_general_v6, emit_convolution_v6, emit_dot_general_v6, emit_fft_v6,
    emit_gather_v6, emit_ragged_dot_v6, emit_reduce_window_v6, emit_scatter_v6,
};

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
            emit_dot_general_v6(
                op, &pad, res_lhs, &opnd_strs, prop_vals, &res_tys, tables, out,
            );
        }
        "stablehlo.ragged_dot" => {
            emit_ragged_dot_v6(
                op, &pad, res_lhs, &opnd_strs, prop_vals, &res_tys, tables, out,
            );
        }
        "stablehlo.fft" => {
            emit_fft_v6(
                op, &pad, res_lhs, &opnd_strs, prop_vals, &res_tys, tables, out,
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
        "stablehlo.reduce_window" | "stablehlo.select_and_scatter" => {
            emit_reduce_window_v6(
                op, &pad, res_lhs, &opnd_strs, prop_vals, &res_tys, tables, ssa_names, next_tmp,
                indent, out,
            );
        }
        "stablehlo.scatter" => {
            emit_scatter_v6(
                op, &pad, res_lhs, &opnd_strs, prop_vals, &res_tys, tables, ssa_names, next_tmp,
                indent, out,
            );
        }
        "stablehlo.gather" | "stablehlo.dynamic_gather" => {
            emit_gather_v6(
                op, &pad, res_lhs, &opnd_strs, prop_vals, &res_tys, tables, out,
            );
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
        "stablehlo.while" | "stablehlo.case" => {
            emit_control_flow_v6(
                op, &pad, res_lhs, &opnd_strs, &res_tys, tables, ssa_names, next_tmp, indent, out,
            );
        }
        "func.call" | "stablehlo.composite" => {
            emit_call_or_composite_v6(
                op, &pad, res_lhs, &opnd_strs, prop_vals, &res_tys, tables, out,
            );
        }
        "stablehlo.custom_call" => {
            emit_custom_call_v6(
                op, &pad, res_lhs, &opnd_strs, prop_vals, &res_tys, tables, next_tmp, out,
            );
        }
        "stablehlo.send"
        | "stablehlo.recv"
        | "stablehlo.all_reduce"
        | "stablehlo.reduce_scatter"
        | "stablehlo.all_gather"
        | "stablehlo.all_to_all" => {
            emit_collective_or_channel_v6(
                op, &pad, res_lhs, &opnd_strs, prop_vals, &res_tys, tables, ssa_names, next_tmp,
                indent, out,
            );
        }
        "stablehlo.convolution" => {
            emit_convolution_v6(
                op, &pad, res_lhs, &opnd_strs, prop_vals, &res_tys, tables, out,
            );
        }
        "sdy.manual_computation" if let Some(reg) = op.regions.first() => {
            emit_sdy_manual_computation_v6(
                op,
                reg,
                &pad,
                res_lhs,
                &opnd_strs,
                prop_vals,
                &res_tys,
                tables,
                ssa_names,
                in_graph_consumed,
                next_tmp,
                indent,
                out,
            );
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
