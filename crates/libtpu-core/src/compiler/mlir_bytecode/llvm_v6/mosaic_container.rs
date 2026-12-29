//! Mosaic/Pallas custom-call lowering, `ML\xefR` v5/v6 container parser, and module renderer.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use std::fmt::Write as _;

/// Builds the SSA-index-to-type-index table for an `sdy.manual_computation` region body.
///
/// # Arguments
///
/// * `reg` - Parsed [`V6Region`] of the `sdy.manual_computation`.
/// * `enclosing_len` - Number of enclosing block SSA values prior to descending into `reg`.
/// * `body_ops` - Region operations preceding `sdy.return`.
pub(super) fn collect_region_ssa_types(
    reg: &V6Region,
    enclosing_len: usize,
    body_ops: &[V6OpNode],
) -> Vec<Option<usize>> {
    let mut tys = if reg.is_isolated {
        Vec::new()
    } else {
        vec![None; enclosing_len]
    };
    for &ty_i in &reg.arg_types {
        tys.push(Some(ty_i));
    }
    for sub_op in body_ops {
        if sub_op.name == "builtin.unrealized_conversion_cast" {
            for (idx, &rt) in sub_op.result_types.iter().enumerate() {
                let src_ty = sub_op
                    .operands
                    .get(idx)
                    .and_then(|&id| tys.get(id))
                    .copied()
                    .flatten()
                    .or(Some(rt));
                tys.push(src_ty);
            }
        } else {
            for &rt in &sub_op.result_types {
                tys.push(Some(rt));
            }
        }
    }
    tys
}

/// Recursively collects enclosing-block SSA value indices referenced by `op` and any non-isolated
/// child regions of `op`.
///
/// # Arguments
///
/// * `op` - Operation node to inspect.
/// * `enclosing_ssa_limit` - Upper bound (`ssa_names.len()`) of enclosing-block SSA indices.
/// * `out_ids` - Destination list of referenced enclosing-block SSA indices.
pub(super) fn collect_enclosing_operand_ids(
    op: &V6OpNode,
    enclosing_ssa_limit: usize,
    out_ids: &mut Vec<usize>,
) {
    for &id in &op.operands {
        if id < enclosing_ssa_limit {
            out_ids.push(id);
        }
    }
    for reg in &op.regions {
        if !reg.is_isolated {
            for sub in &reg.ops {
                collect_enclosing_operand_ids(sub, enclosing_ssa_limit, out_ids);
            }
        }
    }
}

/// Emits a sequence of operations in a block using MLIR's two-pass breadth-first block SSA numbering
/// (all block op results are numbered before descending into child regions).
///
/// # Arguments
///
/// * `ops` - Slice of [`V6OpNode`]s.
/// * `tables` - Decoded [`V6Tables`].
/// * `ssa_names` - Mutable SSA value list.
/// * `next_tmp` - Mutable temporary SSA ID counter.
/// * `indent` - Indentation width.
/// * `out` - Output MLIR text buffer.
pub(super) fn emit_v6_ops(
    ops: &[V6OpNode],
    tables: &V6Tables,
    ssa_names: &mut Vec<String>,
    next_tmp: &mut usize,
    indent: usize,
    out: &mut String,
) {
    let mut lhs_list = Vec::with_capacity(ops.len());
    for op in ops {
        if op.name == "builtin.unrealized_conversion_cast" {
            for (idx, _) in op.result_types.iter().enumerate() {
                let aliased = op
                    .operands
                    .get(idx)
                    .and_then(|&id| ssa_names.get(id))
                    .map_or("%arg0", String::as_str);
                ssa_names.push(String::from(aliased));
            }
            lhs_list.push(String::new());
            continue;
        }
        if op.name == "sdy.manual_computation" && op.result_types.len() > 1 {
            let base = format!("%mc_out{}", *next_tmp);
            *next_tmp += 1;
            for idx in 0..op.result_types.len() {
                ssa_names.push(format!("{base}_{idx}"));
            }
            lhs_list.push(base);
            continue;
        }
        let n_res = op.result_types.len();
        if n_res == 0 {
            lhs_list.push(String::new());
        } else if n_res == 1 {
            let nm = format!("%r{}", *next_tmp);
            *next_tmp += 1;
            ssa_names.push(nm.clone());
            lhs_list.push(format!("{nm} = "));
        } else {
            let base = format!("%r{}", *next_tmp);
            *next_tmp += 1;
            for idx in 0..n_res {
                ssa_names.push(format!("{base}#{idx}"));
            }
            lhs_list.push(format!("{base}:{n_res} = "));
        }
    }
    let ssa_snapshot = ssa_names.clone();
    let mut referenced_ids = Vec::new();
    for op in ops {
        if !matches!(
            op.name.as_str(),
            "func.return"
                | "stablehlo.return"
                | "sdy.return"
                | "builtin.unrealized_conversion_cast"
        ) {
            collect_enclosing_operand_ids(op, ssa_snapshot.len(), &mut referenced_ids);
        }
    }
    let in_graph_consumed: std::collections::BTreeSet<&str> = referenced_ids
        .into_iter()
        .filter_map(|id| ssa_snapshot.get(id).map(String::as_str))
        .collect();
    for (op, res_lhs) in ops.iter().zip(&lhs_list) {
        emit_v6_op_with_consumers(
            op,
            res_lhs,
            tables,
            &ssa_snapshot,
            &in_graph_consumed,
            next_tmp,
            indent,
            out,
        );
    }
}

/// Emits a region body with an explicit `^bb0(...)` header when block arguments are present.
///
/// # Arguments
///
/// * `reg` - Parsed [`V6Region`].
/// * `tables` - Decoded [`V6Tables`].
/// * `enclosing_ssa` - Enclosing SSA value table.
/// * `next_tmp` - Mutable temporary SSA ID counter.
/// * `indent` - Indentation width.
/// * `out` - Output MLIR text buffer.
pub(super) fn emit_v6_region_body(
    reg: &V6Region,
    tables: &V6Tables,
    enclosing_ssa: &[String],
    next_tmp: &mut usize,
    indent: usize,
    out: &mut String,
) {
    let mut local_ssa = if reg.is_isolated {
        Vec::new()
    } else {
        enclosing_ssa.to_vec()
    };
    let base = *next_tmp;
    *next_tmp += 1;
    let mut arg_decls = Vec::with_capacity(reg.arg_types.len());
    for (i, &ty_i) in reg.arg_types.iter().enumerate() {
        let anm = format!("%b{base}_{i}");
        arg_decls.push(format!("{anm}: {}", tables.fmt_type(ty_i, 0)));
        local_ssa.push(anm);
    }
    if !arg_decls.is_empty() {
        let pad = " ".repeat(indent);
        let _ = writeln!(out, "{pad}^bb0({}):", arg_decls.join(", "));
    }
    emit_v6_ops(&reg.ops, tables, &mut local_ssa, next_tmp, indent, out);
}

/// Decodes an RFC-4648 base64 string into raw bytes.
///
/// # Arguments
///
/// * `input` - Base64-encoded ASCII slice.
pub(super) fn decode_base64_bytes(input: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity((input.len() * 3) / 4);
    let mut buf = 0_u32;
    let mut bits = 0_u32;
    for b in input.bytes() {
        let val = match b {
            b'A'..=b'Z' => u32::from(b - b'A'),
            b'a'..=b'z' => u32::from(b - b'a' + 26),
            b'0'..=b'9' => u32::from(b - b'0' + 52),
            b'+' => 62,
            b'/' => 63,
            b'=' | b' ' | b'\n' | b'\r' => continue,
            _ => return None,
        };
        buf = (buf << 6) | val;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            #[allow(clippy::cast_possible_truncation)]
            out.push((buf >> bits) as u8);
            buf &= (1_u32 << bits) - 1;
        }
    }
    Some(out)
}

/// Formats an `arith.constant` inside a Mosaic kernel into `(literal_text, tensor_type_text)`.
///
/// # Arguments
///
/// * `mop` - Parsed Mosaic `arith.constant` [`V6OpNode`].
/// * `tables` - Decoded Mosaic bytecode tables.
pub(super) fn format_mosaic_arith_constant(mop: &V6OpNode, tables: &V6Tables) -> (String, String) {
    let attr_idx = mop
        .prop_idx
        .and_then(|pi| tables.props.get(pi))
        .and_then(|pv| pv.first().copied())
        .and_then(|v| usize::try_from(v).ok())
        .or_else(|| {
            mop.dict_attr_idx.and_then(|di| match tables.attrs.get(di) {
                Some(RawV6Attr::Dict(pairs)) => pairs.first().map(|p| p.1),
                _ => None,
            })
        });
    match attr_idx.and_then(|ai| tables.attrs.get(ai)) {
        Some(RawV6Attr::FloatBits(ti, bits)) => {
            let f_val = match tables.types.get(*ti) {
                Some(RawV6Type::Float("f64")) => f64::from_bits(*bits),
                Some(RawV6Type::Float("bf16")) => {
                    #[allow(clippy::cast_possible_truncation)]
                    let u = u32::from(*bits as u16);
                    f64::from(f32::from_bits(u << 16))
                }
                _ => {
                    #[allow(clippy::cast_possible_truncation)]
                    let v = f32::from_bits(*bits as u32);
                    f64::from(v)
                }
            };
            let elem = tables.fmt_type(*ti, 0);
            (format!("{f_val:.8e}"), format!("tensor<{elem}>"))
        }
        Some(RawV6Attr::DenseElements(ti, raw)) => tables.fmt_dense_payload(*ti, raw),
        Some(RawV6Attr::DenseSlab(ti, slab)) => tables.fmt_dense_payload(*ti, slab.as_slice()),
        Some(RawV6Attr::Int(v)) => {
            let raw_ty = mop
                .result_types
                .first()
                .map_or_else(|| String::from("i32"), |&ti| tables.fmt_type(ti, 0));
            let wrapped = if raw_ty.starts_with("tensor<") {
                raw_ty
            } else if raw_ty == "index" {
                String::from("tensor<i32>")
            } else {
                format!("tensor<{raw_ty}>")
            };
            (v.to_string(), wrapped)
        }
        _ => (String::from("0"), String::from("tensor<i32>")),
    }
}

/// Promotes a Mosaic per-tile ranked tensor type (such as `"tensor<128x128xf32>"`) to the
/// enclosing `tpu_custom_call` result tensor type (`full_rty`, such as `"tensor<1024x1024xf32>"`)
/// when both are ranked tensors sharing the same element suffix.
///
/// # Arguments
///
/// * `tile_ty` - Tile-level formatted MLIR type string.
/// * `full_rty` - Enclosing `custom_call` result tensor type string.
pub(super) fn promote_mosaic_tile_type(tile_ty: &str, full_rty: &str) -> String {
    if tile_ty.rsplit('x').next() == full_rty.rsplit('x').next() {
        String::from(full_rty)
    } else {
        String::from(tile_ty)
    }
}

/// Emits a `stablehlo.broadcast_in_dim` line for a Mosaic `vector.broadcast` / `tpu.broadcast` / `tpu.repeat` op.
///
/// # Arguments
///
/// * `mop` - Mosaic operation node.
/// * `tables` - Decoded MLIR bytecode tables.
/// * `src` - Source SSA value string.
/// * `rty` - Fallback result tensor type string.
/// * `pad` - Indentation prefix.
/// * `next_tmp` - Mutable temporary SSA ID counter.
/// * `out` - Output MLIR text buffer.
pub(super) fn emit_mosaic_broadcast_op(
    mop: &V6OpNode,
    tables: &V6Tables,
    src: &str,
    rty: &str,
    pad: &str,
    next_tmp: &mut usize,
    out: &mut String,
) -> String {
    let nm = format!("%mb{}", *next_tmp);
    *next_tmp += 1;
    let raw_dst_ty = mop
        .result_types
        .first()
        .map_or_else(|| String::from(rty), |&ti| tables.fmt_type(ti, 0));
    let dst_ty = promote_mosaic_tile_type(&raw_dst_ty, rty);
    let elem_s = dst_ty
        .rsplit('x')
        .next()
        .and_then(|s| s.strip_suffix('>'))
        .unwrap_or("f32");
    let src_ty = format!("tensor<{elem_s}>");
    let _ = writeln!(
        out,
        "{pad}{nm} = stablehlo.broadcast_in_dim {src}, dims = [] : ({src_ty}) -> {dst_ty}"
    );
    nm
}

/// Emits a single Mosaic/Pallas kernel body operation as `StableHLO` text.
///
/// # Arguments
///
/// * `mop` - Parsed Mosaic [`V6OpNode`].
/// * `tables` - Decoded Mosaic bytecode tables.
/// * `m_ssa` - Mutable SSA value name table for the Mosaic kernel block.
/// * `stored_out` - Mutable slot recording the most recent `vector.store` source SSA value.
/// * `rty` - Enclosing `custom_call` result tensor type string.
/// * `pad` - Indentation prefix.
/// * `next_tmp` - Mutable temporary SSA ID counter.
/// * `out` - Output MLIR text buffer.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_lines)]
pub(super) fn emit_mosaic_kernel_op(
    mop: &V6OpNode,
    tables: &V6Tables,
    m_ssa: &mut Vec<String>,
    stored_out: &mut Option<String>,
    rty: &str,
    pad: &str,
    next_tmp: &mut usize,
    out: &mut String,
) {
    let mapped: Vec<String> = mop
        .operands
        .iter()
        .map(|&id| m_ssa.get(id).cloned().unwrap_or_else(|| format!("%mv{id}")))
        .collect();
    match mop.name.as_str() {
        "vector.load" | "tpu.vector_load" | "tpu.load" | "tpu.strided_load" => {
            let src = mapped
                .first()
                .cloned()
                .unwrap_or_else(|| String::from("%arg0"));
            m_ssa.push(src);
        }
        "vector.store" | "tpu.vector_store" | "tpu.store" | "tpu.strided_store" => {
            if let Some(val_s) = mapped.first() {
                *stored_out = Some(val_s.clone());
            }
        }
        "tpu.region" => {
            for reg in &mop.regions {
                for sub_op in &reg.ops {
                    emit_mosaic_kernel_op(
                        sub_op, tables, m_ssa, stored_out, rty, pad, next_tmp, out,
                    );
                }
            }
        }
        "arith.constant" => {
            let c_nm = format!("%mc{}", *next_tmp);
            *next_tmp += 1;
            let (lit_s, raw_ty_s) = format_mosaic_arith_constant(mop, tables);
            let ty_s = if lit_s.starts_with('[') {
                raw_ty_s
            } else {
                promote_mosaic_tile_type(&raw_ty_s, rty)
            };
            let _ = writeln!(
                out,
                "{pad}{c_nm} = stablehlo.constant dense<{lit_s}> : {ty_s}"
            );
            m_ssa.push(c_nm);
        }
        "vector.broadcast" | "tpu.broadcast" | "tpu.repeat" => {
            let src = mapped.first().map_or("%arg0", String::as_str);
            m_ssa.push(emit_mosaic_broadcast_op(
                mop, tables, src, rty, pad, next_tmp, out,
            ));
        }
        "arith.addf" | "arith.addi" | "arith.subf" | "arith.mulf" | "arith.divf" => {
            let shlo = match mop.name.as_str() {
                "arith.subf" => "stablehlo.subtract",
                "arith.mulf" => "stablehlo.multiply",
                "arith.divf" => "stablehlo.divide",
                _ => "stablehlo.add",
            };
            let nm = format!("%mk{}", *next_tmp);
            *next_tmp += 1;
            let raw_op_ty = mop
                .result_types
                .first()
                .map_or_else(|| String::from(rty), |&ti| tables.fmt_type(ti, 0));
            let op_ty = promote_mosaic_tile_type(&raw_op_ty, rty);
            let _ = writeln!(
                out,
                "{pad}{nm} = {shlo} {}, {} : {op_ty}",
                mapped.first().map_or("%arg0", String::as_str),
                mapped.get(1).map_or("%arg0", String::as_str),
            );
            m_ssa.push(nm);
        }
        "tpu.matmul" => {
            let nm = format!("%mk{}", *next_tmp);
            *next_tmp += 1;
            let op_ty = mop
                .result_types
                .first()
                .map_or_else(|| String::from(rty), |&ti| tables.fmt_type(ti, 0));
            let _ = writeln!(
                out,
                "{pad}{nm} = stablehlo.dot_general {}, {}, contracting_dims = [1] x [0] : () -> {op_ty}",
                mapped.first().map_or("%arg0", String::as_str),
                mapped.get(1).map_or("%arg0", String::as_str),
            );
            m_ssa.push(nm);
        }
        "func.return" => {}
        _ => {
            for _ in 0..mop.result_types.len() {
                m_ssa.push(
                    mapped
                        .first()
                        .cloned()
                        .unwrap_or_else(|| String::from("%arg0")),
                );
            }
        }
    }
}

/// Attempts to decode a Mosaic/Pallas `tpu_custom_call` JSON `backend_config` (containing a Base64-encoded `MLIR` v0/v5/v6 kernel module under `"body"`) into inline
///
/// `StableHLO` ops.
///
/// # Arguments
///
/// * `backend_config` - Raw `backend_config` JSON string on `stablehlo.custom_call`.
/// * `opnd_strs` - Outer `custom_call` operand SSA strings.
/// * `res_lhs` - Result assignment prefix (`"%r0 = "`).
/// * `rty` - Formatted result tensor type string.
/// * `pad` - Indentation prefix.
/// * `next_tmp` - Mutable temporary SSA ID counter.
/// * `out` - Output MLIR text buffer.
pub(super) fn try_emit_mosaic_custom_call(
    backend_config: &str,
    opnd_strs: &[String],
    res_lhs: &str,
    rty: &str,
    pad: &str,
    next_tmp: &mut usize,
    out: &mut String,
) -> Option<bool> {
    let _ = crate::compiler::v055_lowering::validate_mosaic_backend_config_version(backend_config)
        .ok()?;
    let (_, after_body) = backend_config.split_once("\"body\":")?;
    let quote_start = after_body.find('"')?;
    let tail = after_body.get(quote_start + 1..)?;
    let quote_end = tail.find('"')?;
    let b64 = tail.get(..quote_end)?;
    let raw_bc = decode_base64_bytes(b64)?;
    let (_ver, tables, root_op) = parse_mlir_bytecode_container(&raw_bc, true)?;
    let mod_reg = root_op.regions.first()?;
    let fn_op = mod_reg.ops.iter().find(|o| o.name == "func.func")?;
    let fn_reg = fn_op.regions.first()?;
    let num_memref_args = fn_reg.arg_types.len();
    if num_memref_args == 0 {
        return None;
    }
    let leading_scalar_args = fn_reg
        .arg_types
        .iter()
        .take_while(|&&ti| !tables.fmt_type(ti, 0).starts_with("tensor<"))
        .count();
    let mut m_ssa: Vec<String> = (0..num_memref_args)
        .map(|idx| {
            idx.checked_sub(leading_scalar_args)
                .and_then(|rel| opnd_strs.get(rel).cloned())
                .unwrap_or_else(|| format!("%mout_{idx}"))
        })
        .collect();
    let mut stored_out: Option<String> = None;
    for mop in &fn_reg.ops {
        emit_mosaic_kernel_op(
            mop,
            &tables,
            &mut m_ssa,
            &mut stored_out,
            rty,
            pad,
            next_tmp,
            out,
        );
    }
    let final_src = stored_out
        .or_else(|| opnd_strs.first().cloned())
        .unwrap_or_else(|| String::from("%arg0"));
    let _ = writeln!(
        out,
        "{pad}{res_lhs}stablehlo.reshape {final_src} : ({rty}) -> {rty}"
    );
    Some(true)
}

/// Decodes Section `5` (`kResource`) `asm_resource_blob` entries starting at each
/// [`DenseResourceBlobOffset`] into ref-counted [`AlignedTensorSlab`] payloads.
///
/// # Arguments
///
/// * `s5_raw` - Raw Section-5 (`kResource`) byte slice.
/// * `strings` - Decoded Section-0 string table.
///
/// # Errors
///
/// Returns [`LibTpuError::MlirDenseResourceBorrowError`] if an `asm_resource_blob` header declares
/// a byte length exceeding the remaining bytes in Section `5`.
#[cfg(test)]
pub(super) fn decode_v6_resource_section_blobs(
    s5_raw: &[u8],
    strings: &[String],
) -> LibTpuResult<Vec<AlignedTensorSlab>> {
    decode_v6_resource_section_blobs_with_container(s5_raw, strings, None)
}

/// Decodes Section `5` (`kResource`) `asm_resource_blob` entries into [`AlignedTensorSlab`]s,
/// carving zero-copy sub-views from `container` when available.
///
/// # Arguments
///
/// * `s5_raw` - Raw Section-5 byte slice.
/// * `strings` - Decoded Section-0 string table.
/// * `container` - Optional `(base_addr, root_slab)` for zero-copy sub-slicing.
///
/// # Errors
///
/// Returns [`LibTpuError::MlirDenseResourceBorrowError`] if an `asm_resource_blob` header declares
/// a byte length exceeding the remaining bytes in Section `5`.
pub(super) fn decode_v6_resource_section_blobs_with_container(
    s5_raw: &[u8],
    strings: &[String],
    container: Option<(usize, &AlignedTensorSlab)>,
) -> LibTpuResult<Vec<AlignedTensorSlab>> {
    let mut cur = s5_raw;
    let mut blobs = Vec::new();
    while !cur.is_empty() {
        while cur.first() == Some(&MLIR_ALIGNMENT_BYTE) {
            cur = cur.get(1..).unwrap_or(&[]);
        }
        if cur.is_empty() {
            break;
        }
        let Ok(key_sidx_u64) = decode_mlir_prefix_varint(&mut cur) else {
            break;
        };
        let key_sidx = usize::try_from(key_sidx_u64).unwrap_or(0);
        let key_name = strings
            .get(key_sidx)
            .cloned()
            .unwrap_or_else(|| format!("resource_{}", blobs.len()));
        let Some((&kind_byte, after_kind)) = cur.split_first() else {
            break;
        };
        cur = after_kind;
        match kind_byte {
            0 => {
                let Ok(blob_len_u64) = decode_mlir_prefix_varint(&mut cur) else {
                    break;
                };
                let blob_len = usize::try_from(blob_len_u64).unwrap_or(0);
                let align_u64 = decode_mlir_prefix_varint(&mut cur).unwrap_or(1);
                let align = usize::try_from(align_u64).unwrap_or(1);
                if align > 1 && align.is_power_of_two() {
                    while (s5_raw.len().saturating_sub(cur.len()) & (align - 1)) != 0
                        && cur.first() == Some(&MLIR_ALIGNMENT_BYTE)
                    {
                        cur = cur.get(1..).unwrap_or(&[]);
                    }
                }
                let blob_offset = DenseResourceBlobOffset(s5_raw.len().saturating_sub(cur.len()));
                if cur.len() < blob_len {
                    return Err(LibTpuError::mlir_dense_resource_borrow_error(
                        key_name,
                        blob_len,
                        cur.len(),
                        align,
                        format!(
                            "Truncated MLIR Section 5 asm_resource_blob payload at offset {blob_offset}"
                        ),
                    ));
                }
                let (payload, rest) = cur.split_at(blob_len);
                cur = rest;
                blobs.push(slice_to_zero_copy_slab(payload, container));
            }
            1 => {
                cur = cur.get(1..).unwrap_or(&[]);
            }
            2 => {
                let _ = decode_mlir_prefix_varint(&mut cur);
            }
            _ => break,
        }
    }
    Ok(blobs)
}

/// Parses an LLVM MLIR bytecode container (`v0` Mosaic or `v5`/`v6` `StableHLO`/`VHLO`) into `(version, V6Tables, root_op)`.
///
/// # Arguments
///
/// * `bytes` - Raw `ML\xefR` bytecode slice.
/// * `allow_v0_mosaic` - If `true`, accepts `ver == 0` when producer starts with `"MLIR"`.
#[allow(clippy::too_many_lines)]
pub(super) fn parse_mlir_bytecode_container(
    bytes: &[u8],
    allow_v0_mosaic: bool,
) -> Option<(u64, V6Tables, V6OpNode)> {
    parse_mlir_bytecode_container_checked(bytes, allow_v0_mosaic, None)
        .ok()
        .flatten()
}

/// Strictly parses an LLVM MLIR bytecode container (`v0` Mosaic or `v5`/`v6` `StableHLO`/`VHLO`),
///
/// propagating [`LibTpuError::MlirDenseResourceBorrowError`] on truncated `DenseElementsAttr` or `DenseResourceElementsAttr` (`asm_resource_blob`) constant slabs.
///
/// # Arguments
///
/// * `bytes` - Raw `ML\xefR` bytecode slice.
/// * `allow_v0_mosaic` - If `true`, accepts `ver == 0` when producer starts with `"MLIR"`.
/// * `container_slab` - Optional shared [`AlignedTensorSlab`] backing `bytes` for zero-copy views.
///
/// # Errors
///
/// Returns [`LibTpuError::MlirDenseResourceBorrowError`] if a `>= 4 KiB` dense constant or Section-5
/// `asm_resource_blob` payload is truncated.
#[allow(clippy::too_many_lines)]
pub(super) fn parse_mlir_bytecode_container_checked(
    bytes: &[u8],
    allow_v0_mosaic: bool,
    container_slab: Option<&AlignedTensorSlab>,
) -> LibTpuResult<Option<(u64, V6Tables, V6OpNode)>> {
    let Some(mut cur) = bytes.strip_prefix(MLIR_BYTECODE_MAGIC) else {
        return Ok(None);
    };
    let Ok(ver) = decode_mlir_prefix_varint(&mut cur) else {
        return Ok(None);
    };
    let Some(nul) = cur.iter().position(|&b| b == 0) else {
        return Ok(None);
    };
    let Some(prod) = cur.get(..nul).and_then(|s| std::str::from_utf8(s).ok()) else {
        return Ok(None);
    };
    if ver < 5 && !(allow_v0_mosaic && (prod.starts_with("MLIR19") || prod.starts_with("MLIR2"))) {
        return Ok(None);
    }
    if !prod.starts_with("StableHLO")
        && !prod.starts_with("MLIR19")
        && !prod.starts_with("MLIR2")
        && !prod.starts_with("LLVM")
    {
        return Ok(None);
    }
    cur = cur.get(nul + 1..).unwrap_or(&[]);

    let mut secs: BTreeMap<u8, &[u8]> = BTreeMap::new();
    while let Some((&id_b, rest)) = cur.split_first() {
        cur = rest;
        let sid = id_b & 0x7F;
        let has_align = (id_b & 0x80) != 0;
        let Ok(slen_u64) = decode_mlir_prefix_varint(&mut cur) else {
            return Ok(None);
        };
        let slen = usize::try_from(slen_u64).unwrap_or(usize::MAX);
        if has_align {
            let Ok(align_u64) = decode_mlir_prefix_varint(&mut cur) else {
                return Ok(None);
            };
            let align = usize::try_from(align_u64).unwrap_or(usize::MAX);
            if align > 1 && align.is_power_of_two() {
                while ((bytes.len().saturating_sub(cur.len())) & (align - 1)) != 0
                    && cur.first() == Some(&MLIR_ALIGNMENT_BYTE)
                {
                    cur = cur.get(1..).unwrap_or(&[]);
                }
            }
        }
        if sid == 5 && cur.len() < slen {
            return Err(LibTpuError::mlir_dense_resource_borrow_error(
                String::from("kResource"),
                slen,
                cur.len(),
                1,
                String::from("Truncated MLIR Section 5 kResource container section"),
            ));
        }
        let Some((sdata, after)) = cur.split_at_checked(slen) else {
            return Ok(None);
        };
        cur = after;
        secs.insert(sid, sdata);
    }

    // 1. Section 0: Strings
    let Some(&s0_init) = secs.get(&0) else {
        return Ok(None);
    };
    let mut s0 = s0_init;
    let Ok(n_str_u64) = decode_mlir_prefix_varint(&mut s0) else {
        return Ok(None);
    };
    let n_str = usize::try_from(n_str_u64).unwrap_or(usize::MAX);
    let mut rev_lens = Vec::with_capacity(n_str.min(4096));
    for _ in 0..n_str {
        let Ok(rl_u64) = decode_mlir_prefix_varint(&mut s0) else {
            return Ok(None);
        };
        rev_lens.push(usize::try_from(rl_u64).unwrap_or(usize::MAX));
    }
    let mut strings = Vec::with_capacity(n_str.min(4096));
    for &ln in rev_lens.iter().rev() {
        let Some((chunk, next_s0)) = s0.split_at_checked(ln) else {
            return Ok(None);
        };
        s0 = next_s0;
        let trimmed = chunk.strip_suffix(&[0]).unwrap_or(chunk);
        strings.push(String::from_utf8_lossy(trimmed).into_owned());
    }

    let container_view = container_slab
        .filter(|slab| slab.len() == bytes.len())
        .map(|slab| (bytes.as_ptr() as usize, slab));
    let resource_blobs = match secs.get(&5) {
        Some(&s5) => decode_v6_resource_section_blobs_with_container(s5, &strings, container_view)?,
        None => Vec::new(),
    };

    // 2. Section 1: Dialects & Registered Operations
    let Some(&s1_init) = secs.get(&1) else {
        return Ok(None);
    };
    let mut s1 = s1_init;
    let Ok(n_dial_u64) = decode_mlir_prefix_varint(&mut s1) else {
        return Ok(None);
    };
    let n_dial = usize::try_from(n_dial_u64).unwrap_or(usize::MAX);
    let mut raw_dialects = Vec::with_capacity(n_dial.min(64));
    for _ in 0..n_dial {
        let Ok(dv) = decode_mlir_prefix_varint(&mut s1) else {
            return Ok(None);
        };
        let sidx = if ver >= 1 {
            usize::try_from(dv >> 1).unwrap_or(usize::MAX)
        } else {
            usize::try_from(dv).unwrap_or(usize::MAX)
        };
        let Some(raw_d) = strings.get(sidx).cloned() else {
            return Ok(None);
        };
        if ver >= 1 && (dv & 1) != 0 {
            let Ok(vlen_u64) = decode_mlir_prefix_varint(&mut s1) else {
                return Ok(None);
            };
            let vlen = usize::try_from(vlen_u64).unwrap_or(usize::MAX);
            let Some((ver_blob, next_s1)) = s1.split_at_checked(vlen) else {
                return Ok(None);
            };
            if raw_d == "tpu" {
                let _ =
                    crate::compiler::v055_lowering::validate_mosaic_dialect_version_blob(ver_blob)?;
            }
            s1 = next_s1;
        }
        raw_dialects.push(raw_d);
    }
    let n_ops = if ver >= 1 {
        let Ok(n_u64) = decode_mlir_prefix_varint(&mut s1) else {
            return Ok(None);
        };
        usize::try_from(n_u64).unwrap_or(usize::MAX)
    } else {
        usize::MAX
    };
    let mut ops = Vec::with_capacity(n_ops.min(1024));
    while ops.len() < n_ops && !s1.is_empty() {
        let Ok(did_u64) = decode_mlir_prefix_varint(&mut s1) else {
            return Ok(None);
        };
        let Ok(cnt_u64) = decode_mlir_prefix_varint(&mut s1) else {
            return Ok(None);
        };
        let did = usize::try_from(did_u64).unwrap_or(usize::MAX);
        let cnt = usize::try_from(cnt_u64).unwrap_or(usize::MAX);
        let Some(raw_d) = raw_dialects.get(did).map(String::as_str) else {
            return Ok(None);
        };
        for _ in 0..cnt {
            let Ok(ov) = decode_mlir_prefix_varint(&mut s1) else {
                return Ok(None);
            };
            let oidx = if ver >= 2 {
                usize::try_from(ov >> 1).unwrap_or(usize::MAX)
            } else {
                usize::try_from(ov).unwrap_or(usize::MAX)
            };
            let Some(oname) = strings.get(oidx).map(String::as_str) else {
                return Ok(None);
            };
            let stem = oname
                .rsplit_once("_v")
                .filter(|(_, ver_s)| ver_s.bytes().all(|b| b.is_ascii_digit()))
                .map_or(oname, |(st, _)| st);
            let full = match (raw_d, stem) {
                ("vhlo", "func") => String::from("func.func"),
                ("vhlo", "call") => String::from("func.call"),
                ("vhlo", other) => format!("stablehlo.{other}"),
                (_, other) if other.contains('.') => String::from(other),
                (d, other) => format!("{d}.{other}"),
            };
            ops.push(full);
        }
    }

    // 3. Section 3 & 2: AttrTypeOffsets & AttrType payloads
    let Some(&s3_init) = secs.get(&3) else {
        return Ok(None);
    };
    let Some(&s2) = secs.get(&2) else {
        return Ok(None);
    };
    let mut s3 = s3_init;
    let Ok(attr_count_u64) = decode_mlir_prefix_varint(&mut s3) else {
        return Ok(None);
    };
    let Ok(type_count_u64) = decode_mlir_prefix_varint(&mut s3) else {
        return Ok(None);
    };
    let n_attr = usize::try_from(attr_count_u64).unwrap_or(usize::MAX);
    let n_ty = usize::try_from(type_count_u64).unwrap_or(usize::MAX);
    let total_items = n_attr.saturating_add(n_ty);
    let mut items = Vec::with_capacity(total_items.min(8192));
    while items.len() < total_items && !s3.is_empty() {
        let Ok(did_u64) = decode_mlir_prefix_varint(&mut s3) else {
            return Ok(None);
        };
        let Ok(cnt_u64) = decode_mlir_prefix_varint(&mut s3) else {
            return Ok(None);
        };
        let did = usize::try_from(did_u64).unwrap_or(usize::MAX);
        let cnt = usize::try_from(cnt_u64).unwrap_or(usize::MAX);
        for _ in 0..cnt {
            let Ok(sz_f) = decode_mlir_prefix_varint(&mut s3) else {
                return Ok(None);
            };
            let sz = usize::try_from(sz_f >> 1).unwrap_or(usize::MAX);
            items.push((did, sz, (sz_f & 1) != 0));
        }
    }
    let Some((attr_items, type_items)) = items.split_at_checked(n_attr) else {
        return Ok(None);
    };
    let mut off = 0_usize;
    let mut attrs = Vec::with_capacity(n_attr);
    for &(did, sz, is_cust) in attr_items {
        let Some(slice) = s2.get(off..off.saturating_add(sz)) else {
            return Ok(None);
        };
        off = off.saturating_add(sz);
        let dname = raw_dialects.get(did).map_or("builtin", String::as_str);
        if is_cust {
            attrs.push(decode_v6_attr_with_container(
                dname,
                slice,
                &strings,
                container_view,
            )?);
        } else {
            attrs.push(RawV6Attr::Opaque);
        }
    }
    let mut resolved_attrs = Vec::with_capacity(attrs.len());
    for attr in &attrs {
        match attr {
            RawV6Attr::SymRefAttrIdx(target_idx) => {
                let sym = match attrs.get(*target_idx) {
                    Some(RawV6Attr::Str(s)) => s.clone(),
                    _ => strings.get(*target_idx).cloned().unwrap_or_default(),
                };
                resolved_attrs.push(RawV6Attr::SymRef(sym));
            }
            RawV6Attr::DenseResourceRef(ty_idx, res_idx) => {
                let Some(slab) = resource_blobs.get(*res_idx) else {
                    return Err(LibTpuError::mlir_dense_resource_borrow_error(
                        format!("resource_handle_{res_idx}"),
                        0,
                        1,
                        0,
                        format!(
                            "DenseResourceElementsAttr references missing Section 5 resource index {res_idx} (available={})",
                            resource_blobs.len()
                        ),
                    ));
                };
                if slab.len() >= ZERO_COPY_DENSE_SLAB_MIN_BYTES {
                    resolved_attrs.push(RawV6Attr::DenseSlab(*ty_idx, slab.clone()));
                } else {
                    resolved_attrs
                        .push(RawV6Attr::DenseElements(*ty_idx, slab.as_slice().to_vec()));
                }
            }
            other => resolved_attrs.push(other.clone()),
        }
    }
    let attrs = resolved_attrs;
    let mut types = Vec::with_capacity(n_ty);
    for &(did, sz, is_cust) in type_items {
        let Some(slice) = s2.get(off..off.saturating_add(sz)) else {
            return Ok(None);
        };
        off = off.saturating_add(sz);
        if is_cust {
            let dname = raw_dialects.get(did).map_or("builtin", String::as_str);
            types.push(decode_v6_type(dname, slice));
        } else {
            types.push(decode_v6_asm_type_fallback(slice));
        }
    }

    // 4. Section 8: Properties
    let mut props = Vec::new();
    if let Some(&s8_raw) = secs.get(&8) {
        let mut s8 = s8_raw;
        if let Ok(np) = decode_mlir_prefix_varint(&mut s8) {
            let count = usize::try_from(np).unwrap_or(0);
            for _ in 0..count {
                let Ok(plen_u64) = decode_mlir_prefix_varint(&mut s8) else {
                    break;
                };
                let plen = usize::try_from(plen_u64).unwrap_or(0);
                let Some((pbytes, after_p)) = s8.split_at_checked(plen) else {
                    break;
                };
                s8 = after_p;
                let mut pc = pbytes;
                let mut pvec = Vec::new();
                while let Ok(v) = decode_mlir_prefix_varint(&mut pc) {
                    pvec.push(v);
                }
                props.push(pvec);
            }
        }
    }

    // 5. Section 4: Top-level builtin.module IR walk
    let Some(&s4) = secs.get(&4) else {
        return Ok(None);
    };
    let mut s4_hdr = s4;
    if decode_mlir_prefix_varint(&mut s4_hdr).is_err() {
        return Ok(None);
    }
    let start_pos = s4.len().saturating_sub(s4_hdr.len());
    let Some((_, root_op)) = parse_ir_op(s4, start_pos, &ops, ver) else {
        return Ok(None);
    };
    Ok(Some((
        ver,
        V6Tables {
            attrs,
            types,
            props,
        },
        root_op,
    )))
}

/// Disassembles an upstream LLVM `ML\xefR` v5/v6 (`MLIR19`+) binary container into canonical
/// textual `StableHLO` MLIR accepted by [`crate::compiler::parse_mlir_ast_module`].
///
/// Returns `None` if `bytes` is not an upstream LLVM `MLIR*` v5/v6 container (e.g., synthetic v1–v4
/// test containers), allowing callers to fall through to existing decoders unchanged.
///
/// # Arguments
///
/// * `bytes` - Raw `ML\xefR` bytecode slice.
#[must_use]
pub fn decode_llvm_mlir_v6_to_text(bytes: &[u8]) -> Option<String> {
    let (_ver, tables, root_op) = parse_mlir_bytecode_container(bytes, false)?;
    Some(render_v6_module_text(&tables, &root_op))
}

/// Disassembles an LLVM `ML\xefR` v5/v6 container into textual `StableHLO` plus zero-copy slabs.
///
/// Emits canonical MLIR paired with a `BTreeMap<String, AlignedTensorSlab>` table for every
/// non-splat `>= 4 KiB` `DenseElementsAttr` and Section-5 `DenseResourceElementsAttr`.
///
/// # Arguments
///
/// * `bytes` - Raw `ML\xefR` bytecode slice.
///
/// # Errors
///
/// Returns [`LibTpuError::MlirDenseResourceBorrowError`] if a `>= 4 KiB` dense constant or
/// Section-5 `asm_resource_blob` payload is truncated or references a missing resource index.
pub fn decode_llvm_mlir_v6_with_slabs(
    bytes: &[u8],
) -> LibTpuResult<Option<(String, BTreeMap<String, AlignedTensorSlab>)>> {
    let owned_container = (bytes.len() >= ZERO_COPY_DENSE_SLAB_MIN_BYTES)
        .then(|| AlignedTensorSlab::from_slice(bytes));
    decode_llvm_mlir_v6_with_container_slab(bytes, owned_container.as_ref())
}

/// Disassembles an LLVM `ML\xefR` v5/v6 container into textual `StableHLO` plus zero-copy
/// [`AlignedTensorSlab`] sub-views sharing `container_slab` (`Arc<Vec<u8>>`) when provided.
///
/// # Arguments
///
/// * `bytes` - Raw `ML\xefR` bytecode slice.
/// * `container_slab` - Optional pre-allocated [`AlignedTensorSlab`] containing `bytes`.
///
/// # Errors
///
/// Returns [`LibTpuError::MlirDenseResourceBorrowError`] if a `>= 4 KiB` dense constant or
/// Section-5 `asm_resource_blob` payload is truncated or references a missing resource index.
pub fn decode_llvm_mlir_v6_with_container_slab(
    bytes: &[u8],
    container_slab: Option<&AlignedTensorSlab>,
) -> LibTpuResult<Option<(String, BTreeMap<String, AlignedTensorSlab>)>> {
    let Some((_ver, tables, root_op)) =
        parse_mlir_bytecode_container_checked(bytes, false, container_slab)?
    else {
        return Ok(None);
    };
    let mut slabs = BTreeMap::new();
    for (idx, attr) in tables.attrs.iter().enumerate() {
        if let RawV6Attr::DenseSlab(ty_idx, slab) = attr {
            let num_elems = match tables.types.get(*ty_idx) {
                Some(RawV6Type::Tensor(d, _)) => d.iter().fold(1_usize, |acc, &x| {
                    acc.saturating_mul(usize::try_from(x.max(1)).unwrap_or(1))
                }),
                _ => 1,
            };
            if num_elems > 1 {
                slabs.insert(format!("__libtpu_slab_{idx}"), slab.clone());
            }
        }
    }
    let text = render_v6_module_text(&tables, &root_op);
    Ok(Some((text, slabs)))
}

/// Renders a decoded [`V6OpNode`] `builtin.module` and [`V6Tables`] into canonical textual MLIR.
///
/// # Arguments
///
/// * `tables` - Decoded Section-2 and Section-8 tables.
/// * `root_op` - Decoded root `builtin.module` [`V6OpNode`].
#[allow(clippy::too_many_lines)]
pub(super) fn render_v6_module_text(tables: &V6Tables, root_op: &V6OpNode) -> String {
    // Extract module name & functions
    let mod_name = root_op
        .prop_idx
        .and_then(|pi| tables.props.get(pi))
        .and_then(|pv| pv.first().copied())
        .filter(|&v| (v & 1) != 0)
        .and_then(|v| match tables.attrs.get(usize::try_from(v >> 1).ok()?) {
            Some(RawV6Attr::Str(s)) if !s.is_empty() => Some(s.clone()),
            _ => None,
        })
        .unwrap_or_else(|| String::from("jax_module"));
    let mut mod_attrs = Vec::new();
    if let Some(di) = root_op.dict_attr_idx {
        if let Some(np) = tables
            .dict_get(di, "mhlo.num_partitions")
            .and_then(|vi| tables.attr_as_i64(vi))
        {
            mod_attrs.push(format!("mhlo.num_partitions = {np} : i32"));
        }
        if let Some(nr) = tables
            .dict_get(di, "mhlo.num_replicas")
            .and_then(|vi| tables.attr_as_i64(vi))
        {
            mod_attrs.push(format!("mhlo.num_replicas = {nr} : i32"));
        }
    }
    if let Some(mod_reg) = root_op.regions.first() {
        for fn_op in &mod_reg.ops {
            if fn_op.name != "func.func" {
                continue;
            }
            let fp = fn_op
                .prop_idx
                .and_then(|pi| tables.props.get(pi))
                .map_or(&[][..], Vec::as_slice);
            let res_slot = if fp.len() >= 6 { 3 } else { 2 };
            let has_manual_comp = fn_op
                .regions
                .first()
                .is_some_and(|r| r.ops.iter().any(|o| o.name == "sdy.manual_computation"));
            for slot in [0, res_slot] {
                if let Some(&ra_raw) = fp.get(slot) {
                    let raw_adj = if (ra_raw & 1) != 0
                        && usize::try_from(ra_raw).unwrap_or(usize::MAX) >= tables.attrs.len()
                    {
                        ra_raw >> 1
                    } else {
                        ra_raw
                    };
                    let ra_idx = usize::try_from(raw_adj).unwrap_or(usize::MAX);
                    if let Some(RawV6Attr::Array(dicts)) = tables.attrs.get(ra_idx) {
                        for &d_idx in dicts {
                            if let Some(RawV6Attr::Dict(pairs)) = tables.attrs.get(d_idx) {
                                for &(k_i, v_i) in pairs {
                                    if let Some(RawV6Attr::Str(ks)) = tables.attrs.get(k_i)
                                        && ks.contains("sharding")
                                    {
                                        match tables.attrs.get(v_i) {
                                            Some(RawV6Attr::Str(vs))
                                                if !vs.is_empty()
                                                    && !vs.contains("manual")
                                                    && !vs.contains("replicated") =>
                                            {
                                                let entry = format!("mhlo.sharding = \"{vs}\"");
                                                if !mod_attrs.contains(&entry) {
                                                    mod_attrs.push(entry);
                                                }
                                            }
                                            Some(RawV6Attr::SdyTensorSharding(_, _))
                                                if !has_manual_comp =>
                                            {
                                                let s = tables
                                                    .fmt_sdy_tensor_sharding_as_op_sharding(v_i);
                                                let entry = format!("mhlo.sharding = \"{s}\"");
                                                if !mod_attrs.contains(&entry) {
                                                    mod_attrs.push(entry);
                                                }
                                            }
                                            _ => {}
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    let module_header_suffix = if mod_attrs.is_empty() {
        String::new()
    } else {
        format!(" attributes {{{}}}", mod_attrs.join(", "))
    };

    let mut out = String::new();
    let _ = writeln!(out, "module @{mod_name}{module_header_suffix} {{");
    let mut next_tmp = 0_usize;
    let mut has_sdy_mesh = false;
    if let Some(mod_reg) = root_op.regions.first() {
        for top_op in &mod_reg.ops {
            if top_op.name == "sdy.mesh" {
                has_sdy_mesh = true;
                let mp = top_op
                    .prop_idx
                    .and_then(|pi| tables.props.get(pi))
                    .map_or(&[][..], Vec::as_slice);
                let mut m_name = "mesh";
                let mut axes_parts = Vec::new();
                for &pv in mp {
                    let idx = usize::try_from(
                        if (pv & 1) != 0
                            && usize::try_from(pv).unwrap_or(usize::MAX) >= tables.attrs.len()
                        {
                            pv >> 1
                        } else {
                            pv
                        },
                    )
                    .unwrap_or(usize::MAX);
                    match tables.attrs.get(idx) {
                        Some(RawV6Attr::Str(s)) if !s.is_empty() => m_name = s.as_str(),
                        Some(RawV6Attr::SdyMesh(axis_idxs)) => {
                            for &ai in axis_idxs {
                                if let Some(RawV6Attr::SdyMeshAxis(anm, asz)) = tables.attrs.get(ai)
                                {
                                    axes_parts.push(format!("\"{anm}\"={asz}"));
                                }
                            }
                        }
                        _ => {}
                    }
                }
                if !axes_parts.is_empty() {
                    let _ = writeln!(out, "  sdy.mesh @{m_name} = <[{}]>", axes_parts.join(", "));
                }
            }
        }
        for fn_op in &mod_reg.ops {
            if fn_op.name != "func.func" {
                continue;
            }
            let fp = fn_op
                .prop_idx
                .and_then(|pi| tables.props.get(pi))
                .map_or(&[][..], Vec::as_slice);
            let decode_opt_array = |raw_v: u64| -> Option<&[usize]> {
                if raw_v == 0 {
                    return None;
                }
                let sh_i = usize::try_from(raw_v >> 1).unwrap_or(usize::MAX);
                if (raw_v & 1) != 0
                    && let Some(RawV6Attr::Array(arr)) = tables.attrs.get(sh_i)
                {
                    return Some(arr.as_slice());
                }
                let dir_i = usize::try_from(raw_v).unwrap_or(usize::MAX);
                match tables.attrs.get(dir_i) {
                    Some(RawV6Attr::Array(arr)) => Some(arr.as_slice()),
                    _ => None,
                }
            };
            let fn_ty_opt = fp.iter().find_map(|&pv| {
                let i = usize::try_from(pv).unwrap_or(usize::MAX);
                match tables.attrs.get(i) {
                    Some(RawV6Attr::TypeRef(ti)) => match tables.types.get(*ti) {
                        Some(RawV6Type::Func(ins, outs)) => Some((ins.clone(), outs.clone())),
                        _ => None,
                    },
                    _ => None,
                }
            });
            let decode_vis_str = |raw_v: u64| -> Option<&str> {
                if raw_v == 0 {
                    return None;
                }
                if (raw_v & 1) != 0
                    && let Some(RawV6Attr::Str(s)) = tables
                        .attrs
                        .get(usize::try_from(raw_v >> 1).unwrap_or(usize::MAX))
                    && matches!(s.as_str(), "private" | "public" | "nested")
                {
                    return Some(s.as_str());
                }
                match tables
                    .attrs
                    .get(usize::try_from(raw_v).unwrap_or(usize::MAX))
                {
                    Some(RawV6Attr::Str(s))
                        if matches!(s.as_str(), "private" | "public" | "nested") =>
                    {
                        Some(s.as_str())
                    }
                    _ => None,
                }
            };
            let (name_slot, vis) = if fp.len() <= 4 {
                (fp.len().saturating_sub(1), "public ")
            } else {
                let vis_start = if fp.len() >= 6 { 5 } else { 4 };
                let vis_opt = fp.iter().skip(vis_start).copied().find_map(decode_vis_str);
                let vis_s = if vis_opt == Some("private") {
                    "private "
                } else {
                    "public "
                };
                let slot = if fp.len() >= 6 {
                    4
                } else if fp.get(3).copied() == Some(1) && vis_opt.is_some() {
                    2
                } else {
                    3
                };
                (slot, vis_s)
            };
            let fn_name = if let Some(&nv) = fp.get(name_slot)
                && let Some(RawV6Attr::Str(s)) =
                    tables.attrs.get(usize::try_from(nv).unwrap_or(usize::MAX))
                && !s.is_empty()
            {
                s.as_str()
            } else {
                "main"
            };
            let (in_tys, out_tys) = fn_ty_opt.unwrap_or_default();
            let extract_sharding_from_dict = |d_idx: usize| -> Option<String> {
                let RawV6Attr::Dict(pairs) = tables.attrs.get(d_idx)? else {
                    return None;
                };
                for &(k_i, v_i) in pairs {
                    if let Some(RawV6Attr::Str(ks)) = tables.attrs.get(k_i)
                        && ks.contains("sharding")
                    {
                        match tables.attrs.get(v_i) {
                            Some(RawV6Attr::Str(vs)) if !vs.is_empty() => return Some(vs.clone()),
                            Some(RawV6Attr::SdyTensorSharding(_, _)) => {
                                return Some(tables.fmt_sdy_tensor_sharding_as_op_sharding(v_i));
                            }
                            _ => {}
                        }
                    }
                }
                None
            };
            let arg_dict_slice = fp.first().copied().and_then(decode_opt_array).or_else(|| {
                fn_op
                    .dict_attr_idx
                    .and_then(|di| tables.dict_get(di, "arg_attrs"))
                    .and_then(|ai| match tables.attrs.get(ai) {
                        Some(RawV6Attr::Array(arr)) => Some(arr.as_slice()),
                        _ => None,
                    })
            });
            let res_prop_slot = if name_slot >= 4 { 3 } else { 2 };
            let res_dict_slice = fp.get(res_prop_slot).copied().and_then(decode_opt_array);
            let should_emit_func_sharding = |sh: &str| -> bool {
                has_sdy_mesh
                    || in_tys.len() >= 2
                    || sh.contains("replicated")
                    || sh.contains("last_tile_dim")
            };
            let mut ssa_names = Vec::with_capacity(in_tys.len() + 16);
            let mut arg_decls = Vec::with_capacity(in_tys.len());
            for (idx, &ti) in in_tys.iter().enumerate() {
                let anm = format!("%arg{idx}");
                let mut arg_attr_parts: Vec<String> = Vec::new();
                if let Some(d_idx) = arg_dict_slice.and_then(|arr| arr.get(idx).copied()) {
                    if let Some(sh) = extract_sharding_from_dict(d_idx)
                        && should_emit_func_sharding(&sh)
                    {
                        arg_attr_parts.push(format!("mhlo.sharding = \"{sh}\""));
                    }
                    tables.append_arg_donation_attrs(d_idx, &mut arg_attr_parts);
                }
                let attr_suffix = if arg_attr_parts.is_empty() {
                    String::new()
                } else {
                    format!(" {{{}}}", arg_attr_parts.join(", "))
                };
                arg_decls.push(format!("{anm}: {}{attr_suffix}", tables.fmt_type(ti, 0)));
                ssa_names.push(anm);
            }
            let mut ret_strs = Vec::with_capacity(out_tys.len());
            for (idx, &ti) in out_tys.iter().enumerate() {
                let sh_suffix = if let Some(sh) = res_dict_slice
                    .and_then(|arr| arr.get(idx).copied())
                    .and_then(extract_sharding_from_dict)
                    && should_emit_func_sharding(&sh)
                {
                    format!(" {{mhlo.sharding = \"{sh}\"}}")
                } else {
                    String::new()
                };
                ret_strs.push(format!("{}{sh_suffix}", tables.fmt_type(ti, 0)));
            }
            let ret_sig = if ret_strs.is_empty() {
                String::from("()")
            } else if let [single_ret] = ret_strs.as_slice()
                && !single_ret.contains('{')
            {
                single_ret.clone()
            } else {
                format!("({})", ret_strs.join(", "))
            };
            let _ = writeln!(
                out,
                "  func.func {vis}@{fn_name}({}) -> {ret_sig} {{",
                arg_decls.join(", ")
            );
            let direct_chlo_op = if vis == "private " && in_tys.len() == 1 && out_tys == in_tys {
                [
                    ("chlo.erf.impl", "chlo.erf"),
                    ("chlo.erfc.impl", "chlo.erfc"),
                    ("chlo.sinh.impl", "chlo.sinh"),
                    ("chlo.cosh.impl", "chlo.cosh"),
                    ("chlo.asin.impl", "chlo.asin"),
                    ("chlo.acos.impl", "chlo.acos"),
                    ("chlo.atan.impl", "chlo.atan"),
                ]
                .into_iter()
                .find_map(|(prefix, op)| fn_name.starts_with(prefix).then_some(op))
            } else {
                None
            };
            if let Some(chlo_mnemonic) = direct_chlo_op {
                let _ = writeln!(
                    out,
                    "    %0 = {chlo_mnemonic} %arg0 : {ret_sig} -> {ret_sig}"
                );
                let _ = writeln!(out, "    return %0 : {ret_sig}");
            } else if let Some(fn_reg) = fn_op.regions.first() {
                emit_v6_ops(
                    &fn_reg.ops,
                    tables,
                    &mut ssa_names,
                    &mut next_tmp,
                    4,
                    &mut out,
                );
            }
            let _ = writeln!(out, "  }}");
        }
    }
    let _ = writeln!(out, "}}");
    out
}

/// Unit tests covering private non-`chlo` single-argument function rendering in [`render_v6_module_text`].
#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod mosaic_container_cov_tests {
    #[allow(clippy::wildcard_imports)]
    use super::*;

    /// Verifies `render_v6_module_text` renders the body of a `private` 1-input function
    /// whose result type differs from its input type (`out_tys != in_tys`).
    #[test]
    fn test_render_private_single_arg_mismatched_return_type() {
        let tables = V6Tables {
            attrs: vec![
                RawV6Attr::Unit,
                RawV6Attr::TypeRef(0),
                RawV6Attr::Str(String::from("helper_cast")),
                RawV6Attr::Str(String::from("private")),
            ],
            types: vec![
                RawV6Type::Func(vec![1], vec![2]),
                RawV6Type::Float("f32"),
                RawV6Type::Int(32, 0),
            ],
            props: vec![vec![0, 1, 0, 2, 3]],
        };
        let fn_op = V6OpNode {
            name: String::from("func.func"),
            dict_attr_idx: None,
            prop_idx: Some(0),
            result_types: Vec::new(),
            operands: Vec::new(),
            regions: vec![V6Region {
                is_isolated: true,
                arg_types: vec![1],
                ops: Vec::new(),
            }],
        };
        let root_op = V6OpNode {
            name: String::from("builtin.module"),
            dict_attr_idx: None,
            prop_idx: None,
            result_types: Vec::new(),
            operands: Vec::new(),
            regions: vec![V6Region {
                is_isolated: true,
                arg_types: Vec::new(),
                ops: vec![fn_op],
            }],
        };
        let rendered = render_v6_module_text(&tables, &root_op);
        assert!(rendered.contains("func.func private @helper_cast(%arg0: f32) -> i32"));
    }

    /// Verifies Section-1 `"tpu"` Mosaic dialect version checking (`v23` accepted, `v25` rejected).
    #[test]
    fn test_section1_tpu_mosaic_dialect_version_validation() -> LibTpuResult<()> {
        let build_container = |mosaic_ver: u8| -> Vec<u8> {
            let mut blob = Vec::new();
            blob.extend_from_slice(MLIR_BYTECODE_MAGIC);
            blob.push((6_u8 << 1) | 1);
            blob.extend_from_slice(b"MLIR20\0");
            // Section 0 (`id = 0`, `len = 5`): 1 string `"tpu"` (`len = 3`)
            blob.extend_from_slice(&[0_u8, (5_u8 << 1) | 1, (1_u8 << 1) | 1, (3_u8 << 1) | 1]);
            blob.extend_from_slice(b"tpu");
            // Section 1 (`id = 1`, `len = 5`): 1 dialect (`dv = 1` -> `sidx = 0, has_ver = 1`), `vlen = 1`, `ver`, `n_ops = 0`
            blob.extend_from_slice(&[
                1_u8,
                (5_u8 << 1) | 1,
                (1_u8 << 1) | 1,
                (1_u8 << 1) | 1,
                (1_u8 << 1) | 1,
                (mosaic_ver << 1) | 1,
                1_u8,
            ]);
            blob
        };
        assert!(parse_mlir_bytecode_container_checked(&build_container(23), true, None)?.is_none());
        assert!(matches!(
            parse_mlir_bytecode_container_checked(&build_container(25), true, None),
            Err(LibTpuError::MosaicDialectVersionUnsupported(_))
        ));
        Ok(())
    }
}
