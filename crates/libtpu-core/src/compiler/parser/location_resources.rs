//! Float literal parser, `#loc` alias resolver, `dense_resource` linker, and entrypoints.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Parses a floating-point literal string supporting scientific notation (`1.0e-5`), hex float (`0x1.8p+1`), hex integer IEEE-754 bit patterns (`0x7FC00000`),
///
/// and special values (`nan`, `inf`, `-inf`).
///
/// # Arguments
///
/// * `raw` - Numeric token string.
#[must_use]
pub fn parse_float_literal(raw: &str) -> f64 {
    let trimmed = raw.trim();
    match trimmed.to_ascii_lowercase().as_str() {
        "nan" | "+nan" | "-nan" => return f64::NAN,
        "inf" | "+inf" | "infinity" => return f64::INFINITY,
        "-inf" | "-infinity" => return f64::NEG_INFINITY,
        "true" => return 1.0,
        "false" => return 0.0,
        _ => {}
    }
    if let Some(hex_body) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
    {
        if let Some((mant_str, exp_str)) = hex_body.split_once(['p', 'P']) {
            let (int_part, frac_part) = mant_str.split_once('.').unwrap_or((mant_str, ""));
            let int_val = u64::from_str_radix(int_part, 16).unwrap_or(0);
            let frac_bits = u64::from_str_radix(frac_part, 16).unwrap_or(0);
            let scale = 16.0_f64.powi(i32::try_from(frac_part.len()).unwrap_or(1));
            #[allow(clippy::cast_precision_loss)]
            let mant = (int_val as f64) + (frac_bits as f64) / scale;
            let exp = exp_str.parse::<i32>().unwrap_or(0);
            return mant * 2.0_f64.powi(exp);
        }
        if hex_body.len() <= 8 {
            return f64::from(f32::from_bits(
                u32::from_str_radix(hex_body, 16).unwrap_or(0),
            ));
        }
        return f64::from_bits(u64::from_str_radix(hex_body, 16).unwrap_or(0));
    }
    trimmed.parse::<f64>().unwrap_or(0.0)
}

/// Splits `s` at the first top-level `,` (ignoring commas nested inside `<...>`, `[...]`, or `(...)`).
///
/// # Arguments
///
/// * `s` - Input string slice to split.
#[must_use]
pub(super) fn split_top_level_comma(s: &str) -> (&str, Option<&str>) {
    let mut depth = 0_i32;
    let bytes = s.as_bytes();
    for (idx, ch) in s.char_indices() {
        if matches!(ch, '[' | '(' | '{') || (ch == '<' && bytes.get(idx + 1) != Some(&b'=')) {
            depth += 1;
        } else if matches!(ch, '>' | ']' | ')' | '}') {
            depth -= 1;
        } else if ch == ',' && depth == 0 {
            let left = s.get(..idx).unwrap_or(s);
            let right = s.get(idx + 1..).unwrap_or("");
            return (left, Some(right));
        }
    }
    (s, None)
}

/// Extracts a `key = {s0, s1, ...}` list of axis strings from a raw attribute string.
///
/// # Arguments
///
/// * `body` - Raw attribute body string.
/// * `key` - Attribute key name to search for.
#[must_use]
pub(super) fn extract_braced_string_list(body: &str, key: &str) -> Vec<String> {
    body.split_once(key)
        .and_then(|(_, after_key)| after_key.split_once('{'))
        .and_then(|(_, after_open)| after_open.split_once('}'))
        .map_or_else(Vec::new, |(inner, _)| {
            inner
                .split(',')
                .map(|item| item.trim().trim_matches('"'))
                .filter(|item| !item.is_empty())
                .map(String::from)
                .collect()
        })
}

/// Extracts a `key = [n0, n1, ...]` list of `usize`s from a raw attribute string.
///
/// # Arguments
///
/// * `body` - Raw attribute body string.
/// * `key` - Attribute key name to search for.
#[must_use]
pub(super) fn extract_bracketed_usize_list(body: &str, key: &str) -> Vec<usize> {
    body.split_once(key)
        .and_then(|(_, after_key)| after_key.split_once('['))
        .and_then(|(_, after_open)| after_open.split_once(']'))
        .map_or_else(Vec::new, |(inner, _)| {
            inner
                .split(',')
                .filter_map(|item| item.trim().parse::<usize>().ok())
                .collect()
        })
}

/// Extracts a `key = N` single `usize` from a raw attribute string.
///
/// # Arguments
///
/// * `body` - Raw attribute body string.
/// * `key` - Attribute key name to search for.
#[must_use]
pub(super) fn extract_named_usize(body: &str, key: &str) -> Option<usize> {
    let (_, after_key) = body.split_once(key)?;
    let (_, after_eq) = after_key.split_once('=')?;
    let digits: String = after_eq
        .trim_start()
        .chars()
        .take_while(char::is_ascii_digit)
        .collect();
    digits.parse::<usize>().ok()
}

/// Recursively resolves `#loc` aliases against `loc_table` up to a bounded depth.
///
/// # Arguments
///
/// * `loc` - Source [`MlirLocation`] to resolve.
/// * `loc_table` - Top-level `#loc` alias definitions.
/// * `depth` - Remaining recursion budget.
pub(super) fn resolve_single_location(
    loc: &MlirLocation,
    loc_table: &BTreeMap<String, MlirLocation>,
    depth: usize,
) -> MlirLocation {
    if depth == 0 {
        return loc.clone();
    }
    match loc {
        MlirLocation::Alias(alias) => loc_table.get(alias).map_or_else(
            || loc.clone(),
            |target| resolve_single_location(target, loc_table, depth - 1),
        ),
        MlirLocation::Fused(items) => MlirLocation::Fused(
            items
                .iter()
                .map(|i| resolve_single_location(i, loc_table, depth - 1))
                .collect(),
        ),
        MlirLocation::CallSite { callee, caller } => MlirLocation::CallSite {
            callee: Box::new(resolve_single_location(callee, loc_table, depth - 1)),
            caller: Box::new(resolve_single_location(caller, loc_table, depth - 1)),
        },
        MlirLocation::Named { name, child } => MlirLocation::Named {
            name: name.clone(),
            child: child
                .as_ref()
                .map(|c| Box::new(resolve_single_location(c, loc_table, depth - 1))),
        },
        other => other.clone(),
    }
}

/// Resolves location aliases and hydrates `dense_resource<key>` attributes inside an [`AstRegion`].
///
/// # Arguments
///
/// * `region` - Mutable [`AstRegion`] to update.
/// * `loc_table` - Top-level `#loc` alias definitions.
/// * `resources` - Decoded binary resource map from `{-# dialect_resources #-}`.
/// * `borrowed_slabs` - Zero-copy ref-counted [`crate::compiler::ast::AlignedTensorSlab`] table from MLIR bytecode.
///
/// # Errors
///
/// Returns [`LibTpuError::MlirDenseResourceBorrowError`] if a `dialect_resources` blob is smaller
/// than the static tensor byte footprint required by its [`RankedTensorType`].
#[allow(clippy::too_many_lines)]
pub(super) fn resolve_region_locations_and_resources(
    region: &mut AstRegion,
    loc_table: &BTreeMap<String, MlirLocation>,
    resources: &BTreeMap<String, crate::compiler::ast::AlignedTensorSlab>,
    borrowed_slabs: &BTreeMap<String, crate::compiler::ast::AlignedTensorSlab>,
) -> LibTpuResult<()> {
    for block in &mut region.blocks {
        for arg in &mut block.arguments {
            if let Some(loc) = &arg.location {
                arg.location = Some(resolve_single_location(loc, loc_table, 8));
            }
        }
        for op in &mut block.operations {
            if let Some(loc) = &op.location {
                op.location = Some(resolve_single_location(loc, loc_table, 8));
            }
            if let Some(MlirAttribute::DenseResource(handle)) = op.attributes.get("value").cloned()
            {
                let ranked = match op.signature.results.first() {
                    Some(MlirType::RankedTensor(rt)) => Some(rt.clone()),
                    _ => None,
                };
                if let Some(slab) = borrowed_slabs.get(&handle) {
                    if let Some(ref rt) = ranked {
                        let sh = rt.to_shape();
                        let needed = sh.unpadded_byte_size().0;
                        if sh.element_count() > 1 && slab.len() < needed {
                            return Err(LibTpuError::mlir_dense_resource_borrow_error(
                                handle,
                                needed,
                                slab.len(),
                                1,
                                String::from(
                                    "Borrowed MLIR DenseResource slab is smaller than static tensor byte size",
                                ),
                            ));
                        }
                    }
                    op.attributes.insert(
                        String::from("value"),
                        MlirAttribute::BorrowedDenseSlab {
                            slab: slab.clone(),
                            tensor_type: ranked,
                        },
                    );
                } else if let Some(raw_slab) = resources.get(&handle) {
                    if let Some(ref rt) = ranked {
                        let sh = rt.to_shape();
                        let needed = sh.unpadded_byte_size().0;
                        if sh.element_count() > 1 && raw_slab.len() < needed {
                            return Err(LibTpuError::mlir_dense_resource_borrow_error(
                                handle,
                                needed,
                                raw_slab.len(),
                                1,
                                String::from(
                                    "Truncated dialect_resources DenseResourceElementsAttr blob",
                                ),
                            ));
                        }
                    }
                    if raw_slab.len() >= crate::compiler::ast::ZERO_COPY_DENSE_SLAB_MIN_BYTES {
                        op.attributes.insert(
                            String::from("value"),
                            MlirAttribute::BorrowedDenseSlab {
                                slab: raw_slab.clone(),
                                tensor_type: ranked,
                            },
                        );
                    } else {
                        let elem_ty = ranked
                            .as_ref()
                            .map_or(ElementType::F32, |rt| rt.element_type);
                        let values_f64 = elem_ty.unpack_to_f64_vec(raw_slab);
                        op.attributes.insert(
                            String::from("value"),
                            MlirAttribute::DenseElements(DenseElementsAttr {
                                values_f64,
                                raw_bytes: Some(raw_slab.to_vec()),
                                is_splat: false,
                                tensor_type: ranked,
                            }),
                        );
                    }
                } else if handle.starts_with("__libtpu_slab_") {
                    return Err(LibTpuError::mlir_dense_resource_borrow_error(
                        handle,
                        0,
                        0,
                        1,
                        String::from("Missing borrowed zero-copy MLIR constant slab"),
                    ));
                }
            }
            for nested in &mut op.regions {
                resolve_region_locations_and_resources(
                    nested,
                    loc_table,
                    resources,
                    borrowed_slabs,
                )?;
            }
        }
    }
    Ok(())
}

/// Resolves bottom-of-file `#loc` aliases, `{-# dialect_resources #-}` handles, and zero-copy
/// `borrowed_slabs` across `module`.
///
/// # Arguments
///
/// * `module` - Mutable [`AstModule`] to resolve in place.
/// * `borrowed_slabs` - Zero-copy ref-counted [`crate::compiler::ast::AlignedTensorSlab`] table.
///
/// # Errors
///
/// Returns [`LibTpuError::MlirDenseResourceBorrowError`] if any `DenseResourceElementsAttr` blob is truncated.
pub fn resolve_module_locations_and_resources(
    module: &mut AstModule,
    borrowed_slabs: &BTreeMap<String, crate::compiler::ast::AlignedTensorSlab>,
) -> LibTpuResult<()> {
    let has_slab_ref = module.functions.iter().any(|f| {
        f.body.blocks.iter().any(|b| {
            b.operations.iter().any(|op| {
                matches!(
                    op.attributes.get("value"),
                    Some(MlirAttribute::DenseResource(h)) if h.starts_with("__libtpu_slab_")
                )
            })
        })
    });
    if module.locations.is_empty()
        && module.dialect_resources.is_empty()
        && borrowed_slabs.is_empty()
        && !has_slab_ref
    {
        return Ok(());
    }
    let loc_table = module.locations.clone();
    let resources = module.dialect_resources.clone();
    for func in &mut module.functions {
        for arg in &mut func.arguments {
            if let Some(loc) = &arg.location {
                arg.location = Some(resolve_single_location(loc, &loc_table, 8));
            }
        }
        resolve_region_locations_and_resources(
            &mut func.body,
            &loc_table,
            &resources,
            borrowed_slabs,
        )?;
    }
    for op in &mut module.top_level_operations {
        if let Some(loc) = &op.location {
            op.location = Some(resolve_single_location(loc, &loc_table, 8));
        }
        for nested in &mut op.regions {
            resolve_region_locations_and_resources(nested, &loc_table, &resources, borrowed_slabs)?;
        }
    }
    Ok(())
}

/// Legalizes `chlo.*` operations in `module` for runtime execution.
///
/// Lowers transcendental `chlo` ops directly to single hardware `ExtendedUnarySlot` (`EUP`)
/// [`TpuOpCode`]s and decomposes implicit-broadcast `chlo.broadcast_*` ops into explicit
/// `stablehlo.broadcast_in_dim` sequences.
///
/// # Arguments
///
/// * `module` - Mutable [`AstModule`] to legalize in-place.
pub fn legalize_chlo_in_ast_module(module: &mut AstModule) {
    crate::compiler::chlo::decompose_chlo_module_with_mode(module, true);
}

/// Parses a pre-lexed [`SpannedToken`] slice into a verified, VHLO-upgraded, CHLO-legalized [`AstModule`],
///
/// binding any zero-copy `borrowed_slabs` handles without copying payload bytes.
///
/// # Arguments
///
/// * `spanned` - Pre-tokenized [`SpannedToken`] stream.
/// * `borrowed_slabs` - Zero-copy ref-counted [`crate::compiler::ast::AlignedTensorSlab`] table.
///
/// # Errors
///
/// Returns [`LibTpuError`] if recursive-descent parsing, dense-resource validation, or VHLO upgrade fails.
pub fn parse_mlir_ast_from_spanned_with_slabs(
    spanned: &[SpannedToken],
    borrowed_slabs: &BTreeMap<String, crate::compiler::ast::AlignedTensorSlab>,
) -> LibTpuResult<AstModule> {
    let mut parser = MlirModuleParser::new(spanned);
    let mut module = parser.parse_module_with_slabs(borrowed_slabs)?;
    crate::compiler::mlir_bytecode::upgrade_vhlo_to_stablehlo(&mut module)?;
    legalize_chlo_in_ast_module(&mut module);
    Ok(module)
}

/// Parses a pre-lexed [`SpannedToken`] slice into a verified, VHLO-upgraded, CHLO-legalized [`AstModule`].
///
/// # Arguments
///
/// * `spanned` - Pre-tokenized [`SpannedToken`] stream.
///
/// # Errors
///
/// Returns [`LibTpuError`] if recursive-descent parsing or VHLO version upgrade fails.
pub fn parse_mlir_ast_from_spanned(spanned: &[SpannedToken]) -> LibTpuResult<AstModule> {
    parse_mlir_ast_from_spanned_with_slabs(spanned, &BTreeMap::new())
}

/// Parses an MLIR source string into a verified, VHLO-upgraded, CHLO-legalized [`AstModule`].
///
/// # Arguments
///
/// * `src` - Source MLIR program text.
///
/// # Errors
///
/// Returns [`LibTpuError`] if lexing, recursive-descent parsing, or VHLO version upgrade fails.
pub fn parse_mlir_ast_module(src: &str) -> LibTpuResult<AstModule> {
    HloLexer::validate_syntax(src)?;
    let spanned = HloLexer::tokenize_spanned(src);
    parse_mlir_ast_from_spanned(&spanned)
}
