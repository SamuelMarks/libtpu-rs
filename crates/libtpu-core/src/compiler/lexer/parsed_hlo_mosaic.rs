//! `HloParser`, `ParsedHloModule`, `MosaicTargetMetadata`, and shape/list attribute parsers.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Recursive-descent parser for `StableHLO` MLIR and XLA HLO modules.
#[derive(Debug, Clone, Default)]
pub struct HloParser;

/// Structured representation of a parsed textual HLO or `StableHLO` MLIR module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedHloModule {
    /// Primary lowered TPU operation opcode.
    pub primary_op: TpuOpCode,
    /// Input parameter tensor shapes.
    pub parameter_shapes: Vec<Shape>,
    /// Output tensor shapes.
    pub output_shapes: Vec<Shape>,
    /// Lowered VLIW instruction bundle sequence.
    pub bundles: Vec<TpuInstructionBundle>,
    /// Register slot indices corresponding to each output tensor.
    pub output_slots: Vec<usize>,
}

/// Alias for [`ParsedHloModule`] representing the parsed HLO/StableHLO AST module.
pub type HloAstModule = ParsedHloModule;

impl HloParser {
    /// Strictly validates and parses a textual HLO or `StableHLO` MLIR module into a [`ParsedHloModule`].
    ///
    /// # Arguments
    ///
    /// * `text` - UTF-8 program text to validate and parse.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HloLexerError`] or [`LibTpuError::HloParseError`] if `text` is empty,
    /// has unbalanced braces/parentheses/brackets, or contains an explicit `SYNTAX_ERROR` / `INVALID_HLO` token.
    pub fn parse_module(text: &str) -> LibTpuResult<ParsedHloModule> {
        let _checked = HloLexer::tokenize_checked(text)?;
        let spanned = HloLexer::tokenize_spanned(text);
        let mut depth = 0_i32;
        let mut last_line = 1_usize;
        let mut last_col = 1_usize;
        for st in &spanned {
            last_line = st.span.line;
            last_col = st.span.column;
            match &st.token {
                HloToken::Ident(id) if matches!(id.as_str(), "SYNTAX_ERROR" | "INVALID_HLO") => {
                    depth = -1;
                }
                HloToken::Punct('{' | '(' | '[') => depth += 1,
                HloToken::Punct('}' | ')' | ']') => depth -= 1,
                _ => {}
            }
            if depth < 0 {
                return Err(LibTpuError::HloParseError {
                    line: st.span.line,
                    column: st.span.column,
                    reason: String::from("Invalid or unbalanced HLO/StableHLO module syntax"),
                });
            }
        }
        if depth != 0 {
            return Err(LibTpuError::HloParseError {
                line: last_line,
                column: last_col,
                reason: String::from("Unclosed delimiter in HLO/StableHLO module"),
            });
        }
        Ok(CompiledProgram::parse_textual_program(text.trim()))
    }

    /// Parses a textual MLIR (`stablehlo`, `mhlo`, `chlo`, `sdy`, `tpu` Mosaic) or XLA HLO module
    /// into a strongly-typed hierarchical [`crate::compiler::ast::AstModule`].
    ///
    /// # Arguments
    ///
    /// * `text` - UTF-8 program text to parse.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if lexing or recursive-descent parsing fails.
    pub fn parse_ast_module(text: &str) -> LibTpuResult<crate::compiler::ast::AstModule> {
        crate::compiler::hlo_parser::parse_unified_ast_module(text)
    }

    /// Parses and semantically verifies a textual MLIR or XLA HLO module into an [`crate::compiler::ast::AstModule`].
    ///
    /// # Arguments
    ///
    /// * `text` - UTF-8 program text to parse and verify.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if lexing, recursive-descent parsing, SSA resolution, or shape/arity verification fails.
    pub fn parse_verified_ast_module(text: &str) -> LibTpuResult<crate::compiler::ast::AstModule> {
        let ast = crate::compiler::hlo_parser::parse_unified_ast_module(text)?;
        crate::compiler::hlo_parser::verify_ast_module_semantics(&ast)?;
        Ok(ast)
    }

    /// Extracts the module name from a token stream (`@name` or `HloModule name`).
    ///
    /// # Arguments
    ///
    /// * `tokens` - Tokenized module slice.
    #[must_use]
    pub fn parse_module_name(tokens: &[HloToken]) -> String {
        for (idx, tok) in tokens.iter().enumerate() {
            if let HloToken::Symbol(sym) = tok {
                if !sym.is_empty() {
                    return sym.clone();
                }
            }
            if let HloToken::Ident(kw) = tok {
                if kw == "HloModule" {
                    if let Some(HloToken::Ident(name)) = tokens.get(idx + 1) {
                        return name.clone();
                    }
                }
            }
        }
        String::from("tpu_module")
    }
}

/// Extracted JAX Mosaic TPU and MHLO target attributes from a textual MLIR module.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct MosaicTargetMetadata {
    /// Target TPU generation string (`tpu.compilation_target`, e.g., `"tpu_v5p"`).
    pub compilation_target: String,
    /// Target TPU core type (`tpu.core_type`, e.g., `"tensor_core"` or `"sparse_core"`).
    pub core_type: String,
    /// Layout mode annotation (`mhlo.layout_mode`, e.g., `"default"` or `"{1,0}"`).
    pub layout_mode: String,
    /// Sharding annotation (`mhlo.sharding`, e.g., `"{replicated}"`).
    pub sharding: String,
    /// Grid dimension semantics (`dimension_semantics`, e.g., `["parallel", "arbitrary"]`).
    pub dimension_semantics: Vec<String>,
    /// Explicit VMEM scratchpad allocation size in bytes (`scratch_vmem_bytes`).
    pub scratch_vmem_bytes: usize,
    /// Whether any Mosaic `tpu.*` dialect operations were detected.
    pub has_mosaic_ops: bool,
}

impl CompiledProgram {
    /// Extracts JAX Mosaic TPU (`tpu.*`) and `mhlo.*` target attributes from an MLIR module string.
    ///
    /// # Arguments
    ///
    /// * `text` - Source MLIR module text.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn parse_mosaic_metadata(text: &str) -> MosaicTargetMetadata {
        let head = text.split_once("{-#").map_or(text, |(ir_part, _)| ir_part);
        if !["tpu.", "mhlo.", "scratch_vmem_bytes", "dimension_semantics"]
            .iter()
            .any(|kw| head.contains(kw))
        {
            return MosaicTargetMetadata::default();
        }
        let filtered_buf: String;
        let scan_text = if head.len() > PARALLEL_HEX_DECODE_MIN_BYTES && head.contains("\"0x") {
            filtered_buf = head
                .lines()
                .filter(|line| {
                    line.len() <= PARALLEL_HEX_DECODE_MIN_BYTES || !line.contains("\"0x")
                })
                .collect::<Vec<_>>()
                .join("\n");
            filtered_buf.as_str()
        } else {
            head
        };
        let mut meta = MosaicTargetMetadata {
            has_mosaic_ops: scan_text.contains("tpu."),
            scratch_vmem_bytes: Self::parse_single_usize_attr(scan_text, "scratch_vmem_bytes")
                .unwrap_or(0),
            ..MosaicTargetMetadata::default()
        };
        for (key, dst) in [
            ("tpu.compilation_target", &mut meta.compilation_target),
            ("tpu.core_type", &mut meta.core_type),
            ("mhlo.layout_mode", &mut meta.layout_mode),
            ("mhlo.sharding", &mut meta.sharding),
        ] {
            if let Some(val) = scan_text
                .split_once(key)
                .and_then(|(_, after)| after.split_once('"'))
                .and_then(|(_, quoted)| quoted.split_once('"'))
                .map(|(v, _)| v)
            {
                *dst = String::from(val);
            }
        }
        if let Some(list_str) = scan_text
            .split_once("dimension_semantics")
            .and_then(|(_, after)| after.split_once('['))
            .and_then(|(_, inner)| inner.split_once(']'))
            .map(|(s, _)| s)
        {
            meta.dimension_semantics = list_str
                .split(',')
                .map(|item| String::from(item.trim().trim_matches('"').trim_start_matches("#tpu.")))
                .collect();
        }
        meta
    }

    /// Parses a `tensor<...>` or HLO shape token (e.g., `tensor<2x4xf32>`, `tensor<8xs32>`) into a [`Shape`] using `winnow`.
    ///
    /// # Arguments
    ///
    /// * `token` - Tensor type specification substring.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidShape`] if `token` is not a valid `tensor<...>` specification.
    pub fn parse_tensor_type(token: &str) -> LibTpuResult<Shape> {
        let trimmed =
            winnow_extract_tensor_body
                .parse(token)
                .map_err(|_| LibTpuError::InvalidShape {
                    reason: format!("Invalid MLIR tensor type syntax: '{token}'"),
                })?;
        let (dims_part, dtype_str) = match trimmed.rsplit_once('x') {
            Some((d, dt)) => (Some(d), dt),
            None => (None, trimmed),
        };
        let elem_type = match dtype_str {
            "f32" => ElementType::F32,
            "f64" => ElementType::F64,
            "bf16" => ElementType::Bf16,
            "f16" => ElementType::F16,
            "s32" | "i32" => ElementType::S32,
            "s64" | "i64" => ElementType::S64,
            "s16" | "i16" => ElementType::S16,
            "s8" | "i8" => ElementType::S8,
            "u32" | "ui32" => ElementType::U32,
            "u64" | "ui64" => ElementType::U64,
            "u16" | "ui16" => ElementType::U16,
            "u8" | "ui8" => ElementType::U8,
            "i1" | "pred" => ElementType::Pred,
            "c64" | "complex<f32>" => ElementType::C64,
            "c128" | "complex<f64>" => ElementType::C128,
            "f8e5m2" => ElementType::F8E5M2,
            "f8e4m3fn" => ElementType::F8E4M3Fn,
            "f8e4m3b11fnuz" => ElementType::F8E4M3B11Fnuz,
            "s4" | "i4" => ElementType::S4,
            "u4" | "ui4" => ElementType::U4,
            "s2" | "i2" => ElementType::S2,
            "u2" | "ui2" => ElementType::U2,
            _ => {
                return Err(LibTpuError::InvalidShape {
                    reason: format!("Unknown MLIR element type '{dtype_str}' in '{token}'"),
                });
            }
        };
        let mut dims = Vec::new();
        if let Some(dp) = dims_part {
            for ds in dp.split('x') {
                let parsed = ds.parse::<i64>().map_err(|_| LibTpuError::InvalidShape {
                    reason: format!("Invalid dimension '{ds}' in '{token}'"),
                })?;
                dims.push(parsed);
            }
        }
        Shape::new(elem_type, dims, None, None)
    }

    /// Lowers a decoded binary [`HloModuleProto`] into module name, [`TpuOpCode`], parameter shapes,
    /// output shapes, VLIW instruction bundles, and output register slots.
    ///
    /// # Arguments
    ///
    /// * `proto` - Decoded binary `HloModuleProto`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::LibTpuError`] if an instruction shape specifies an unsupported [`ElementType`].
    #[allow(clippy::too_many_lines)]
    pub(crate) fn lower_from_hlo_proto(proto: &HloModuleProto) -> LibTpuResult<LoweredModuleTuple> {
        let mut param_shapes = Vec::new();
        let mut slot_shapes = Vec::new();
        let mut root_op = TpuOpCode::Identity;
        let mut elem_type = ElementType::F32;
        let mut dims = vec![4_i64];
        let mut bundles = Vec::new();
        let mut id_to_slot = std::collections::BTreeMap::new();
        let mut next_slot: usize = 0;
        let mut pc: u32 = 0;

        let comp_by_id: std::collections::BTreeMap<i64, &crate::proto::HloComputationProto> =
            proto.computations.iter().map(|c| (c.id, c)).collect();

        for comp in proto.computations.iter().rev().take(1) {
            for inst in &comp.instructions {
                if let Some(shape) = &inst.shape {
                    if shape.element_type != 0 {
                        elem_type = ElementType::from_raw(shape.element_type)?;
                    }
                    if !shape.dimensions.is_empty() {
                        dims.clone_from(&shape.dimensions);
                    }
                }
                let inst_shape = Shape {
                    element_type: elem_type,
                    dynamic_dims: vec![false; dims.len()],
                    layout: MemoryLayout::default_tpu_tiled(dims.len()),
                    dims: dims.clone(),
                };
                if inst.opcode == "parameter" {
                    id_to_slot.insert(inst.id, next_slot);
                    next_slot += 1;
                    slot_shapes.push(inst_shape.clone());
                    param_shapes.push(inst_shape);
                } else {
                    let (mut op, et, _, _) = Self::parse_opcode_mnemonic(&inst.opcode);
                    elem_type = et;
                    let op_slots: Vec<usize> = if inst.operand_ids.is_empty() {
                        (0..op.arity()).collect()
                    } else {
                        inst.operand_ids
                            .iter()
                            .enumerate()
                            .map(|(idx, id)| id_to_slot.get(id).copied().unwrap_or(idx))
                            .collect()
                    };

                    let mut reduce_op_kind = crate::types::CollectiveReductionOp::Sum;
                    let mut sub_computations = Vec::new();
                    for &cid in &inst.called_computation_ids {
                        if let Some(&sub_comp) = comp_by_id.get(&cid) {
                            let mut sub_id_to_slot = std::collections::BTreeMap::new();
                            let mut sub_bundles = Vec::new();
                            for sub_inst in &sub_comp.instructions {
                                if sub_inst.opcode == "parameter" {
                                    let p_idx = usize::try_from(sub_inst.parameter_number.max(0))
                                        .unwrap_or(0);
                                    let mapped = op_slots.get(p_idx).copied().unwrap_or(0);
                                    sub_id_to_slot.insert(sub_inst.id, mapped);
                                } else {
                                    match sub_inst.opcode.as_str() {
                                        "maximum" => {
                                            reduce_op_kind =
                                                crate::types::CollectiveReductionOp::Max;
                                            op = TpuOpCode::ReduceMax;
                                        }
                                        "minimum" => {
                                            reduce_op_kind =
                                                crate::types::CollectiveReductionOp::Min;
                                            op = TpuOpCode::ReduceMin;
                                        }
                                        "multiply" => {
                                            reduce_op_kind =
                                                crate::types::CollectiveReductionOp::Product;
                                        }
                                        "and" => {
                                            op = TpuOpCode::And;
                                        }
                                        "or" => {
                                            op = TpuOpCode::Or;
                                        }
                                        "xor" => {
                                            op = TpuOpCode::XorBytes;
                                        }
                                        _ => {}
                                    }
                                    let (sub_op, _, _, _) =
                                        Self::parse_opcode_mnemonic(&sub_inst.opcode);
                                    let sub_op_slots: Vec<usize> = sub_inst
                                        .operand_ids
                                        .iter()
                                        .enumerate()
                                        .map(|(i, id)| sub_id_to_slot.get(id).copied().unwrap_or(i))
                                        .collect();
                                    let sub_out_slot = next_slot;
                                    next_slot += 1;
                                    slot_shapes.push(inst_shape.clone());
                                    sub_id_to_slot.insert(sub_inst.id, sub_out_slot);
                                    let sub_pc = u32::try_from(sub_bundles.len()).unwrap_or(0);
                                    sub_bundles.push(TpuInstructionBundle {
                                        pc_offset: sub_pc,
                                        opcode: sub_op,
                                        operand_slots: sub_op_slots,
                                        output_slot: sub_out_slot,
                                        sync_flag_id: sub_pc + 1,
                                        attrs: InstructionAttrs {
                                            input_shapes: vec![inst_shape.clone()],
                                            output_shape: Some(inst_shape.clone()),
                                            precision_mode: sub_inst
                                                .precision_config
                                                .as_ref()
                                                .map_or_else(
                                                    || {
                                                        crate::types::PrecisionMode::from_xla_precision_proto(
                                                            0,
                                                            inst_shape.element_type,
                                                        )
                                                    },
                                                    |pc| {
                                                        crate::types::PrecisionMode::from_xla_precision_config(
                                                            &pc.operand_precision,
                                                            pc.algorithm,
                                                            inst_shape.element_type,
                                                        )
                                                    },
                                                ),
                                            ..InstructionAttrs::default()
                                        },
                                    });
                                    if matches!(inst.opcode.as_str(), "fusion" | "call") {
                                        op = sub_op;
                                    }
                                }
                            }
                            sub_computations.push(sub_bundles);
                        }
                    }

                    root_op = op;
                    let in_shapes: Vec<Shape> = op_slots
                        .iter()
                        .filter_map(|&s| slot_shapes.get(s).cloned())
                        .collect();
                    let out_slot = next_slot;
                    id_to_slot.insert(inst.id, out_slot);
                    next_slot += 1;
                    slot_shapes.push(inst_shape.clone());
                    let inst_dims: Vec<usize> = inst
                        .dimensions
                        .iter()
                        .filter_map(|&d| usize::try_from(d).ok())
                        .collect();
                    let mut replica_groups = Vec::new();
                    for rg in &inst.replica_groups {
                        let mut grp = Vec::new();
                        for &r in &rg.replica_ids {
                            grp.push(usize::try_from(r.max(0)).unwrap_or(0));
                        }
                        replica_groups.push(grp);
                    }
                    let proto_in_et = in_shapes
                        .first()
                        .map_or(inst_shape.element_type, |s| s.element_type);
                    let proto_prec_mode = inst.precision_config.as_ref().map_or_else(
                        || crate::types::PrecisionMode::from_xla_precision_proto(0, proto_in_et),
                        |pc| {
                            crate::types::PrecisionMode::from_xla_precision_config(
                                &pc.operand_precision,
                                pc.algorithm,
                                proto_in_et,
                            )
                        },
                    );
                    bundles.push(TpuInstructionBundle {
                        pc_offset: pc,
                        opcode: op,
                        operand_slots: op_slots,
                        output_slot: out_slot,
                        sync_flag_id: pc + 1,
                        attrs: InstructionAttrs {
                            input_shapes: in_shapes,
                            output_shape: Some(inst_shape),
                            custom_call_target: inst.custom_call_target.clone(),
                            reduce_dims: inst_dims.clone(),
                            permutation: inst_dims.clone(),
                            broadcast_dims: inst_dims,
                            reduce_op_kind,
                            replica_groups,
                            sub_computations,
                            precision_mode: proto_prec_mode,
                            ..InstructionAttrs::default()
                        },
                    });
                    pc += 1;
                }
            }
        }

        if param_shapes.is_empty() && bundles.is_empty() && proto.host_program_shape.is_none() {
            let arity = root_op.arity();
            for _ in 0..arity {
                param_shapes.push(Shape {
                    element_type: elem_type,
                    dynamic_dims: vec![false; dims.len()],
                    layout: MemoryLayout::default_tpu_tiled(dims.len()),
                    dims: dims.clone(),
                });
            }
        }
        let out_shape = Shape {
            element_type: elem_type,
            dynamic_dims: vec![false; dims.len()],
            layout: MemoryLayout::default_tpu_tiled(dims.len()),
            dims,
        };
        if bundles.is_empty() {
            bundles.push(TpuInstructionBundle {
                pc_offset: 0,
                opcode: root_op,
                operand_slots: (0..param_shapes.len()).collect(),
                output_slot: param_shapes.len(),
                sync_flag_id: 1,
                attrs: InstructionAttrs {
                    input_shapes: param_shapes.clone(),
                    output_shape: Some(out_shape.clone()),
                    ..InstructionAttrs::default()
                },
            });
        }
        let last_slot = bundles.last().map_or(param_shapes.len(), |b| b.output_slot);
        Ok((
            proto.name.clone(),
            root_op,
            param_shapes,
            vec![out_shape],
            bundles,
            vec![last_slot],
        ))
    }

    /// Extracts a module name from textual MLIR/HLO (`module @foo` or `HloModule foo`) or returns `"tpu_module"`.
    ///
    /// # Arguments
    ///
    /// * `text` - UTF-8 lossy program text.
    pub(crate) fn extract_module_name(text: &str) -> String {
        let raw_end = text.find("\"0x").unwrap_or(text.len()).min(8192);
        let safe_end = floor_utf8_char_boundary(text, raw_end);
        let header_slice = text.get(..safe_end).unwrap_or(text);
        let tokens = HloLexer::tokenize(header_slice);
        HloParser::parse_module_name(&tokens)
    }

    /// Strictly parses a comma-separated list of `usize` integers following `key` inside `line`.
    ///
    /// # Arguments
    ///
    /// * `line` - Instruction source line.
    /// * `key` - Attribute key identifier to search for.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HloParseError`] if `key` is present with malformed numeric tokens.
    pub fn parse_usize_list_attr_checked(line: &str, key: &str) -> LibTpuResult<Vec<usize>> {
        let tokens = HloLexer::tokenize(line);
        let Some(key_pos) = tokens
            .iter()
            .position(|t| matches!(t, HloToken::Ident(id) if id.contains(key)))
        else {
            return Ok(Vec::new());
        };
        let tail = tokens.get(key_pos + 1..).unwrap_or(&[]);
        let op = tail
            .iter()
            .position(|t| matches!(t, HloToken::Punct('[' | '{' | '<')))
            .unwrap_or(0);
        let cl = tail
            .iter()
            .position(|t| matches!(t, HloToken::Punct(']' | '}' | '>')))
            .unwrap_or(0);
        let Some(inner) = tail.get(op + 1..cl) else {
            return Err(LibTpuError::HloParseError {
                line: 1,
                column: 1,
                reason: format!("Malformed delimiter list for attribute '{key}'"),
            });
        };
        let start = inner
            .iter()
            .rposition(|t| matches!(t, HloToken::Punct(':')))
            .map_or(0, |p| p + 1);
        let mut out = Vec::new();
        for tok in inner.get(start..).unwrap_or(inner) {
            if let HloToken::Number(n) = tok {
                let parsed = n.parse::<usize>().map_err(|_| LibTpuError::HloParseError {
                    line: 1,
                    column: 1,
                    reason: format!("Invalid usize literal '{n}' in attribute '{key}'"),
                })?;
                out.push(parsed);
            }
        }
        Ok(out)
    }

    /// Parses a comma-separated list of `usize` integers following `key` inside `line` (e.g., `permutation = [1, 0]`).
    ///
    /// # Arguments
    ///
    /// * `line` - Instruction source line.
    /// * `key` - Attribute key substring to search for.
    #[must_use]
    pub fn parse_usize_list_attr(line: &str, key: &str) -> Vec<usize> {
        Self::parse_usize_list_attr_checked(line, key).unwrap_or_default()
    }

    /// Parses a single `usize` integer attribute following `key` inside `line` (e.g., `dimension = 1`).
    ///
    /// # Arguments
    ///
    /// * `line` - Instruction source line.
    /// * `key` - Attribute key substring to search for.
    #[must_use]
    pub fn parse_single_usize_attr(line: &str, key: &str) -> Option<usize> {
        let byte_pos = line.find(key)?;
        let win_slice = if line.len() > 256 {
            let start = floor_utf8_char_boundary(line, byte_pos);
            let end = floor_utf8_char_boundary(
                line,
                byte_pos
                    .saturating_add(key.len())
                    .saturating_add(128)
                    .min(line.len()),
            );
            line.get(start..end).unwrap_or(line)
        } else {
            line
        };
        let tokens = HloLexer::tokenize(win_slice);
        let key_pos = tokens
            .iter()
            .position(|t| matches!(t, HloToken::Ident(id) if id == key))?;
        if tokens.get(key_pos + 1) != Some(&HloToken::Punct('=')) {
            return None;
        }
        match tokens.get(key_pos + 2) {
            Some(HloToken::Number(n)) => n.parse::<usize>().ok(),
            _ => None,
        }
    }

    /// Parses a textual XLA HLO shape token (e.g., `f32[2,3]{1,0}` or `s32[4]`) into a [`Shape`] using `winnow`.
    ///
    /// # Arguments
    ///
    /// * `token` - HLO shape token.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidShape`] if `token` is not a valid `<dtype>[<dims>]` specification.
    pub fn parse_hlo_shape_token(token: &str) -> LibTpuResult<Shape> {
        let (dtype_str, dims) =
            winnow_parse_hlo_shape_parts
                .parse(token)
                .map_err(|_| LibTpuError::InvalidShape {
                    reason: format!("Invalid HLO shape token syntax: '{token}'"),
                })?;
        let elem_type = match dtype_str {
            "f32" => ElementType::F32,
            "f64" => ElementType::F64,
            "bf16" => ElementType::Bf16,
            "f16" => ElementType::F16,
            "s32" => ElementType::S32,
            "s64" => ElementType::S64,
            "s16" => ElementType::S16,
            "s8" => ElementType::S8,
            "u32" => ElementType::U32,
            "u64" => ElementType::U64,
            "u16" => ElementType::U16,
            "u8" => ElementType::U8,
            "pred" | "i1" => ElementType::Pred,
            "c64" => ElementType::C64,
            "c128" => ElementType::C128,
            _ => {
                return Err(LibTpuError::InvalidShape {
                    reason: format!("Unknown HLO element type '{dtype_str}' in '{token}'"),
                });
            }
        };
        Shape::new(elem_type, dims, None, None)
    }
}

/// Unit tests covering large MLIR header filtering in [`CompiledProgram::parse_mosaic_metadata`].
#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod parsed_hlo_mosaic_cov_tests {
    #[allow(clippy::wildcard_imports)]
    use super::*;

    /// Verifies `parse_mosaic_metadata` across large headers (`> PARALLEL_HEX_DECODE_MIN_BYTES`)
    /// both without hex blobs and with mixed short, long non-hex, and long `"0x` hex-blob lines.
    #[test]
    fn test_parse_mosaic_metadata_large_header_hex_line_filtering() {
        let pad_comment = format!("// {}", "x".repeat(PARALLEL_HEX_DECODE_MIN_BYTES + 32));
        let large_no_hex = format!(
            "module attributes {{tpu.compilation_target = \"tpu_v5p\"}} {{\n{pad_comment}\n}}"
        );
        let meta_no_hex = CompiledProgram::parse_mosaic_metadata(&large_no_hex);
        assert!(meta_no_hex.has_mosaic_ops);
        assert_eq!(meta_no_hex.compilation_target, "tpu_v5p");

        let short_hex_line = "  %c = stablehlo.constant dense<\"0x0000803F\"> : tensor<1xf32>";
        let long_hex_line = format!(
            "  %w = stablehlo.constant dense<\"0x{}\"> : tensor<4096xf32>",
            "00".repeat(PARALLEL_HEX_DECODE_MIN_BYTES)
        );
        let large_with_hex = format!(
            "module attributes {{tpu.compilation_target = \"tpu_v6e\", scratch_vmem_bytes = 4096}} {{\n\
             {short_hex_line}\n\
             {pad_comment}\n\
             {long_hex_line}\n\
             }}"
        );
        let meta_hex = CompiledProgram::parse_mosaic_metadata(&large_with_hex);
        assert!(meta_hex.has_mosaic_ops);
        assert_eq!(meta_hex.compilation_target, "tpu_v6e");
        assert_eq!(meta_hex.scratch_vmem_bytes, 4096);
    }
}
