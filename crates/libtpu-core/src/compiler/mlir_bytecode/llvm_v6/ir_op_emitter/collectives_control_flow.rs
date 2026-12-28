//! Control-flow, function/composite/custom calls, SPMD collectives, and Shardy (`sdy`) MLIR Bytecode v6 emitters.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use std::fmt::Write as _;

/// Emits `"stablehlo.while"` or `"stablehlo.case"` structured control-flow operations.
///
/// # Arguments
///
/// * `op` - Parsed [`V6OpNode`].
/// * `pad` - Leading indentation string.
/// * `res_lhs` - Pre-assigned SSA result prefix.
/// * `opnd_strs` - Formatted operand SSA names.
/// * `res_tys` - Formatted result type strings.
/// * `tables` - Decoded [`V6Tables`].
/// * `ssa_names` - Enclosing block SSA value names.
/// * `next_tmp` - Mutable temporary SSA ID counter.
/// * `indent` - Current indentation spaces.
/// * `out` - Output MLIR text buffer.
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn emit_control_flow_v6(
    op: &V6OpNode,
    pad: &str,
    res_lhs: &str,
    opnd_strs: &[String],
    res_tys: &[String],
    tables: &V6Tables,
    ssa_names: &[String],
    next_tmp: &mut usize,
    indent: usize,
    out: &mut String,
) {
    let rty = if res_tys.len() == 1 {
        res_tys.first().cloned().unwrap_or_default()
    } else {
        format!("({})", res_tys.join(", "))
    };
    if op.name == "stablehlo.while" {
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
    } else {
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
}

/// Emits `"func.call"` or `"stablehlo.composite"` call operations.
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
pub(in super::super) fn emit_call_or_composite_v6(
    op: &V6OpNode,
    pad: &str,
    res_lhs: &str,
    opnd_strs: &[String],
    prop_vals: &[u64],
    res_tys: &[String],
    tables: &V6Tables,
    out: &mut String,
) {
    let callee = if op.name == "func.call" {
        prop_vals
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
            .unwrap_or("helper")
    } else {
        let find_decomp = |require_impl: bool| -> Option<&str> {
            for &pv in prop_vals {
                for cand in [pv, pv >> 1] {
                    let idx = usize::try_from(cand).unwrap_or(usize::MAX);
                    if let Some(RawV6Attr::SymRef(s) | RawV6Attr::Str(s)) = tables.attrs.get(idx)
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
        find_decomp(true)
            .or_else(|| find_decomp(false))
            .unwrap_or("helper")
    };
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

/// Emits `"stablehlo.custom_call"` (including `chlo.*`, `top_k`, and Mosaic/Pallas lowering).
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
/// * `next_tmp` - Mutable temporary SSA ID counter.
/// * `out` - Output MLIR text buffer.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(in super::super) fn emit_custom_call_v6(
    op: &V6OpNode,
    pad: &str,
    res_lhs: &str,
    opnd_strs: &[String],
    prop_vals: &[u64],
    res_tys: &[String],
    tables: &V6Tables,
    next_tmp: &mut usize,
    out: &mut String,
) {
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
                        || matches!(s.as_str(), "Sharding" | "Eigh" | "Qr" | "Lu" | "TopK") =>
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
        && try_emit_mosaic_custom_call(&bc_str, opnd_strs, res_lhs, rty, pad, next_tmp, out)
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

/// Emits channel (`send`/`recv`) and SPMD collective (`all_reduce`, `reduce_scatter`, `all_gather`, `all_to_all`) ops.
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
pub(in super::super) fn emit_collective_or_channel_v6(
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
    let dict_i64 = |key: &str| -> Option<i64> {
        let di = op.dict_attr_idx?;
        let vi = tables.dict_get(di, key)?;
        tables.attr_as_i64(vi)
    };
    match op.name.as_str() {
        "stablehlo.send" => {
            let cid = prop_vals
                .iter()
                .find_map(|&pv| tables.prop_i64(pv))
                .or_else(|| dict_i64("channel_id"))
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
                .iter()
                .find_map(|&pv| tables.prop_i64(pv))
                .or_else(|| dict_i64("channel_id"))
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
                let sdim = dict_i64("scatter_dimension")
                    .or_else(|| prop_vals.get(2).and_then(|&pv| tables.prop_i64(pv)))
                    .or_else(|| prop_vals.first().and_then(|&pv| tables.prop_i64(pv)))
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
            let ag_dim = dict_i64("all_gather_dim")
                .or_else(|| prop_vals.first().and_then(|&pv| tables.prop_i64(pv)))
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
            let concat_dim = dict_i64("concat_dimension")
                .or_else(|| prop_vals.get(1).and_then(|&pv| tables.prop_i64(pv)))
                .unwrap_or(0);
            let split_dim = dict_i64("split_dimension")
                .or_else(|| prop_vals.get(4).and_then(|&pv| tables.prop_i64(pv)))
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

/// Emits `"sdy.manual_computation"` Shardy SPMD regions into `SPMDFullToShardShape` / `SPMDShardToFullShape` wrappers.
///
/// # Arguments
///
/// * `op` - Parsed [`V6OpNode`].
/// * `reg` - First [`V6Region`] of `op`.
/// * `pad` - Leading indentation string.
/// * `res_lhs` - Pre-assigned SSA result prefix.
/// * `opnd_strs` - Formatted operand SSA names.
/// * `prop_vals` - Raw Section-5 property values slice.
/// * `res_tys` - Formatted result type strings.
/// * `tables` - Decoded [`V6Tables`].
/// * `ssa_names` - Enclosing block SSA value names.
/// * `in_graph_consumed` - Set of SSA names consumed by non-return operations in the enclosing block.
/// * `next_tmp` - Mutable temporary SSA ID counter.
/// * `indent` - Current indentation spaces.
/// * `out` - Output MLIR text buffer.
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn emit_sdy_manual_computation_v6(
    op: &V6OpNode,
    reg: &V6Region,
    pad: &str,
    res_lhs: &str,
    opnd_strs: &[String],
    prop_vals: &[u64],
    res_tys: &[String],
    tables: &V6Tables,
    ssa_names: &[String],
    in_graph_consumed: &std::collections::BTreeSet<&str>,
    next_tmp: &mut usize,
    indent: usize,
    out: &mut String,
) {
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
