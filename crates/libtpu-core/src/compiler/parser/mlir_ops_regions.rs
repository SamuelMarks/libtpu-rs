//! `MlirModuleParser` recursive-descent module, mesh, function, region, and operation parser.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Stateful recursive-descent parser for textual MLIR modules (`stablehlo`, `mhlo`, `chlo`, `sdy`, `tpu` Mosaic).
#[derive(Debug)]
pub struct MlirModuleParser<'a> {
    /// Token stream cursor.
    pub(super) cursor: TokenCursor<'a>,
    /// Top-level `!alias = type` symbol table.
    pub(super) type_aliases: BTreeMap<String, MlirType>,
    /// Top-level `#alias = attr` symbol table.
    pub(super) attr_aliases: BTreeMap<String, MlirAttribute>,
    /// Top-level `#loc = loc(...)` symbol table.
    pub(super) locations: BTreeMap<String, MlirLocation>,
    /// Top-level `sdy.mesh @mesh = <...>` symbol table.
    pub(super) sdy_meshes: BTreeMap<String, SdyMeshAttr>,
}

impl<'a> MlirModuleParser<'a> {
    /// Creates a new [`MlirModuleParser`] over a slice of [`SpannedToken`]s.
    ///
    /// # Arguments
    ///
    /// * `tokens` - Lexed token slice.
    #[must_use]
    pub fn new(tokens: &'a [SpannedToken]) -> Self {
        Self {
            cursor: TokenCursor::new(tokens),
            type_aliases: BTreeMap::new(),
            attr_aliases: BTreeMap::new(),
            locations: BTreeMap::new(),
            sdy_meshes: BTreeMap::new(),
        }
    }

    /// Parses a complete MLIR [`AstModule`] from the token stream.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if lexical, syntactic, or alias verification fails.
    pub fn parse_module(&mut self) -> LibTpuResult<AstModule> {
        self.parse_module_with_slabs(&BTreeMap::new())
    }

    /// Parses a complete MLIR [`AstModule`] from the token stream while binding zero-copy `borrowed_slabs`.
    ///
    /// # Arguments
    ///
    /// * `borrowed_slabs` - Zero-copy ref-counted [`crate::compiler::ast::AlignedTensorSlab`] table.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if lexical, syntactic, alias, or dense-resource verification fails.
    #[allow(clippy::too_many_lines)]
    pub fn parse_module_with_slabs(
        &mut self,
        borrowed_slabs: &BTreeMap<String, crate::compiler::ast::AlignedTensorSlab>,
    ) -> LibTpuResult<AstModule> {
        let start_span = self.cursor.current_span();
        let mut module = AstModule {
            span: start_span,
            ..AstModule::default()
        };

        while !self.cursor.is_eof() {
            // Check for top-level `#alias = ...`
            if let Some((alias_name, _)) = self.cursor.consume_attr_alias_spanned() {
                let _ = self.cursor.consume_punct('=');
                if self.cursor.peek_token() == Some(&HloToken::Ident(String::from("loc"))) {
                    let loc = self.parse_location();
                    self.locations.insert(alias_name.clone(), loc.clone());
                    module
                        .attr_aliases
                        .insert(alias_name, MlirAttribute::Location(loc));
                } else {
                    let attr = self.parse_attribute()?;
                    self.attr_aliases.insert(alias_name.clone(), attr.clone());
                    module.attr_aliases.insert(alias_name, attr);
                }
                continue;
            }
            // Check for top-level `!alias = ...`
            if let Some((alias_name, _)) = self.cursor.consume_type_alias_spanned() {
                let _ = self.cursor.consume_punct('=');
                let ty = self.parse_type()?;
                self.type_aliases.insert(alias_name.clone(), ty.clone());
                module.type_aliases.insert(alias_name, ty);
                continue;
            }
            // Check for file-level metadata `{-# dialect_resources: { ... } #-}`
            if self.cursor.peek_token() == Some(&HloToken::Punct('{'))
                && self.cursor.peek_n(1) == Some(&HloToken::Punct('-'))
                && self.cursor.peek_n(2) == Some(&HloToken::Punct('#'))
            {
                self.parse_file_metadata_resources(&mut module);
                continue;
            }
            // Check for `module @name attributes { ... } { ... }`
            if self.cursor.consume_ident("module") || self.cursor.consume_ident("builtin.module") {
                module.name = self.cursor.consume_symbol_str();
                if self.cursor.consume_ident("attributes") {
                    module.attributes = self.parse_attribute_dict()?;
                }
                if self.cursor.consume_punct('{') {
                    self.parse_module_body(&mut module)?;
                }
                let _ = self.parse_optional_location();
                continue;
            }
            // Check for bare `func.func`, `vhlo.func_v1`, or `sdy.mesh` or top-level op
            if matches!(
                self.cursor.peek_token(),
                Some(HloToken::Ident(id)) if id == "func.func" || id == "vhlo.func_v1"
            ) {
                let func = self.parse_function()?;
                module.functions.push(func);
                continue;
            }
            if self.cursor.peek_token() == Some(&HloToken::Ident(String::from("sdy.mesh"))) {
                let mesh = self.parse_sdy_mesh_op();
                self.sdy_meshes.insert(mesh.name.clone(), mesh.clone());
                module.sdy_meshes.insert(mesh.name.clone(), mesh);
                continue;
            }
            if self.cursor.consume_punct('}') {
                continue;
            }
            if let Ok(op) = self.parse_operation() {
                module.top_level_operations.push(op);
            } else {
                // Advance one token to guarantee termination on partial snippets
                self.cursor.next_token();
            }
        }

        module.locations.clone_from(&self.locations);
        resolve_module_locations_and_resources(&mut module, borrowed_slabs)?;
        Ok(module)
    }

    /// Parses a `{-# dialect_resources: { builtin: { key: "0x..." } } #-}` metadata block into `module.dialect_resources`.
    ///
    /// # Arguments
    ///
    /// * `module` - Mutable [`AstModule`] receiving decoded resource blobs.
    fn parse_file_metadata_resources(&mut self, module: &mut AstModule) {
        self.cursor.next_token(); // '{'
        self.cursor.next_token(); // '-'
        self.cursor.next_token(); // '#'
        while !self.cursor.is_eof() {
            if self.cursor.peek_token() == Some(&HloToken::AttrAlias(String::from("#-")))
                && self.cursor.peek_n(1) == Some(&HloToken::Punct('}'))
            {
                self.cursor.next_token();
                self.cursor.next_token();
                break;
            }
            if let Some(HloToken::Ident(key) | HloToken::StringLiteral(key)) =
                self.cursor.peek_token().cloned()
                && self.cursor.peek_n(1) == Some(&HloToken::Punct(':'))
                && let Some(HloToken::HexBlob(raw_blob)) = self.cursor.peek_n(2).cloned()
            {
                self.cursor.next_token();
                self.cursor.next_token();
                self.cursor.next_token();
                let payload = if raw_blob.len() > 4 {
                    let mut align_le = [0_u8; 4];
                    align_le.copy_from_slice(raw_blob.get(..4).unwrap_or(&[0; 4]));
                    let align = u32::from_le_bytes(align_le);
                    if align.is_power_of_two() && align <= 4096 {
                        raw_blob.subslice(4, raw_blob.len() - 4).unwrap_or(raw_blob)
                    } else {
                        raw_blob
                    }
                } else {
                    raw_blob
                };
                module.dialect_resources.insert(key, payload);
                let _ = self.cursor.consume_punct(',');
                continue;
            }
            self.cursor.next_token();
        }
    }

    /// Parses the items inside a `module { ... }` block (`func.func`, `vhlo.func_v1`, `sdy.mesh`, aliases, or bare ops).
    ///
    /// # Arguments
    ///
    /// * `module` - Mutable [`AstModule`] being populated.
    pub(super) fn parse_module_body(&mut self, module: &mut AstModule) -> LibTpuResult<()> {
        while self.cursor.is_open('}') {
            if matches!(
                self.cursor.peek_token(),
                Some(HloToken::Ident(id)) if id == "func.func" || id == "vhlo.func_v1"
            ) {
                let func = self.parse_function()?;
                module.functions.push(func);
            } else if self.cursor.peek_token() == Some(&HloToken::Ident(String::from("sdy.mesh"))) {
                let mesh = self.parse_sdy_mesh_op();
                self.sdy_meshes.insert(mesh.name.clone(), mesh.clone());
                module.sdy_meshes.insert(mesh.name.clone(), mesh);
            } else {
                let op = self.parse_operation()?;
                module.top_level_operations.push(op);
            }
        }
        Ok(())
    }

    /// Parses an `sdy.mesh @mesh_name = <["x"=2, "y"=4], device_ids=[...]>` declaration.
    pub fn parse_sdy_mesh_op(&mut self) -> SdyMeshAttr {
        let _ = self.cursor.next_token();
        let mesh_name = self.cursor.consume_symbol_str().unwrap_or_default();
        let _ = self.cursor.consume_punct('=');
        let mut mesh = self.parse_sdy_mesh_body();
        mesh.name = mesh_name;
        let _ = self.parse_optional_location();
        mesh
    }

    /// Parses the `<["x"=2, "y"=4], device_ids=[...]>` body of an `sdy.mesh` or `#sdy.mesh<...>`.
    pub(super) fn parse_sdy_mesh_body(&mut self) -> SdyMeshAttr {
        let mut mesh = SdyMeshAttr::default();
        if self.cursor.peek_token() != Some(&HloToken::Punct('<')) {
            return mesh;
        }
        let body = self.consume_balanced_angle_brackets();
        mesh.device_ids = extract_bracketed_usize_list(&body, "device_ids");
        let axes_region = body.split("device_ids").next().unwrap_or(&body);
        if let Some((inner, _)) = axes_region
            .split_once('[')
            .and_then(|(_, after_open)| after_open.split_once(']'))
        {
            for (k, v) in inner.split(',').filter_map(|p| p.split_once('=')) {
                let axis_name = k.trim().trim_matches('"');
                let sz = v.trim().parse::<usize>().unwrap_or(1);
                mesh.axes.push((String::from(axis_name), sz));
            }
        }
        mesh
    }

    /// Parses a `func.func [visibility] @name(%args...) -> (results...) attributes { ... } { ... }` definition.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the function signature or body region is malformed.
    #[allow(clippy::too_many_lines)]
    pub fn parse_function(&mut self) -> LibTpuResult<AstFunction> {
        let start_span = self.cursor.current_span();
        let _ = self.cursor.next_token(); // "func.func"
        let visibility = if self.cursor.consume_ident("private") {
            Visibility::Private
        } else if self.cursor.consume_ident("nested") {
            Visibility::Nested
        } else {
            let _ = self.cursor.consume_ident("public");
            Visibility::Public
        };
        let name_opt = self
            .cursor
            .consume_symbol_str()
            .or_else(|| self.cursor.consume_any_ident_str());
        let name = String::from(name_opt.as_deref().unwrap_or("main"));

        let mut arguments = Vec::new();
        let _ = self.cursor.consume_punct('(');
        while self.cursor.is_open(')') {
            if let Some((ssa_name, _)) = self.cursor.consume_ssa_spanned() {
                let _ = self.cursor.consume_punct(':');
                let ty = self.parse_type()?;
                let attrs = if self.cursor.peek_token() == Some(&HloToken::Punct('{')) {
                    self.parse_attribute_dict()?
                } else {
                    BTreeMap::new()
                };
                let location = self.parse_optional_location();
                arguments.push(AstBlockArg {
                    ssa_name,
                    ty,
                    attrs,
                    location,
                });
            } else {
                // Anonymous parameter type in declaration
                let ty = self.parse_type()?;
                let attrs = if self.cursor.peek_token() == Some(&HloToken::Punct('{')) {
                    self.parse_attribute_dict()?
                } else {
                    BTreeMap::new()
                };
                arguments.push(AstBlockArg {
                    ssa_name: format!("%arg{}", arguments.len()),
                    ty,
                    attrs,
                    location: None,
                });
            }
            let _ = self.cursor.consume_punct(',');
        }

        let mut results = Vec::new();
        if self.cursor.consume_if(|t| *t == HloToken::Arrow).is_some() {
            if self.cursor.consume_punct('(') {
                while self.cursor.is_open(')') {
                    let ty = self.parse_type()?;
                    let attrs = if self.cursor.peek_token() == Some(&HloToken::Punct('{')) {
                        self.parse_attribute_dict()?
                    } else {
                        BTreeMap::new()
                    };
                    results.push(AstResultType { ty, attrs });
                    let _ = self.cursor.consume_punct(',');
                }
            } else {
                let ty = self.parse_type()?;
                results.push(AstResultType {
                    ty,
                    attrs: BTreeMap::new(),
                });
            }
        }

        let function_attrs = if self.cursor.consume_ident("attributes") {
            self.parse_attribute_dict()?
        } else {
            BTreeMap::new()
        };

        let body = if self.cursor.peek_token() == Some(&HloToken::Punct('{')) {
            self.parse_region()?
        } else {
            AstRegion::default()
        };
        let _ = self.parse_optional_location();

        Ok(AstFunction {
            name,
            visibility,
            arguments,
            results,
            function_attrs,
            body,
            span: start_span,
        })
    }

    /// Recursively parses an [`AstRegion`] enclosed in `{ ... }`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the region is not enclosed in `{ ... }`.
    pub fn parse_region(&mut self) -> LibTpuResult<AstRegion> {
        let span = self.cursor.current_span();
        let _ = self.cursor.consume_punct('{');
        let mut blocks = Vec::new();
        let mut current_block = AstBlock {
            span,
            ..AstBlock::default()
        };

        while self.cursor.is_open('}') {
            if let Some((caret_id, caret_span)) = self.cursor.consume_caret_spanned() {
                if !current_block.operations.is_empty() || current_block.label.is_some() {
                    blocks.push(current_block);
                }
                let mut block_args = Vec::new();
                if self.cursor.consume_punct('(') {
                    while self.cursor.is_open(')') {
                        let (ssa_name, _) = self.cursor.expect_ssa()?;
                        let _ = self.cursor.consume_punct(':');
                        let ty = self.parse_type()?;
                        let location = self.parse_optional_location();
                        block_args.push(AstBlockArg {
                            ssa_name,
                            ty,
                            attrs: BTreeMap::new(),
                            location,
                        });
                        let _ = self.cursor.consume_punct(',');
                    }
                }
                let _ = self.cursor.consume_punct(':');
                current_block = AstBlock {
                    label: Some(caret_id),
                    arguments: block_args,
                    operations: Vec::new(),
                    span: caret_span,
                };
                continue;
            }

            let op = self.parse_operation()?;
            current_block.operations.push(op);
        }

        blocks.push(current_block);

        Ok(AstRegion { blocks, span })
    }

    /// Parses a single MLIR [`AstOperation`] in either custom assembly format or generic `"dialect.op"(...)` format.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if no valid operation mnemonic or generic op string is present.
    #[allow(clippy::too_many_lines, clippy::cognitive_complexity)]
    pub fn parse_operation(&mut self) -> LibTpuResult<AstOperation> {
        let start_span = self.cursor.current_span();
        let mut results = Vec::new();

        // Parse optional `%res0, %res1 =` or `%res:2 =` bindings
        if matches!(self.cursor.peek_token(), Some(HloToken::SsaValue(_))) {
            let saved = self.cursor.position();
            let mut parsed_lhs = Vec::new();
            while let Some((raw_ssa, _)) = self.cursor.consume_ssa_spanned() {
                let (ssa_name, count) = if self.cursor.consume_punct(':') {
                    let c = self
                        .cursor
                        .consume_number_str()
                        .and_then(|s| s.parse::<usize>().ok())
                        .unwrap_or(1)
                        .max(1);
                    (raw_ssa, c)
                } else {
                    (raw_ssa, 1_usize)
                };
                parsed_lhs.push(AstOpResult {
                    name: ssa_name,
                    count,
                });
                let _ = self.cursor.consume_punct(',');
            }
            if self.cursor.consume_punct('=') {
                results = parsed_lhs;
            } else {
                self.cursor.restore(saved);
            }
        }

        // Parse operation name (either generic `"dialect.op"` StringLiteral or `dialect.op` Ident)
        let full_op_name = match self.cursor.next_token() {
            Some(st) => match &st.token {
                HloToken::StringLiteral(s) | HloToken::Ident(s) => {
                    MlirBytecodeHeader::legalize_vhlo_symbol(s)
                }
                other => {
                    return Err(LibTpuError::UnexpectedToken {
                        expected: String::from("operation mnemonic"),
                        found: format!("{other:?}"),
                        line: st.span.line,
                        column: st.span.column,
                    });
                }
            },
            None => {
                return Err(LibTpuError::UnexpectedEof {
                    expected: String::from("operation mnemonic"),
                    line: start_span.line,
                    column: start_span.column,
                });
            }
        };

        let (dialect, mnemonic) = match full_op_name.split_once('.') {
            Some((d_str, m_str)) => (DialectKind::from_prefix(d_str), String::from(m_str)),
            None => (DialectKind::StableHlo, full_op_name),
        };

        let mut operands = Vec::new();
        let mut regions = Vec::new();
        let mut successors = Vec::new();
        let mut attributes = BTreeMap::new();
        let mut signature = AstFunctionType::default();
        let mut pending_region_args: Vec<AstBlockArg> = Vec::new();

        // Special custom assembly handling for `stablehlo.compare LT, %a, %b, FLOAT`
        if mnemonic == "compare"
            && let Some(HloToken::Ident(dir_cand)) = self.cursor.peek_token()
            && let Some(dir) = ComparisonDirection::from_ident(dir_cand)
        {
            self.cursor.next_token();
            attributes.insert(
                String::from("comparison_direction"),
                MlirAttribute::ComparisonDirection(dir),
            );
            let _ = self.cursor.consume_punct(',');
        }

        // Special handling for `scf.for %iv = ...` induction variable binding
        if dialect == DialectKind::Scf
            && mnemonic == "for"
            && let Some((iv, _)) = self.cursor.consume_ssa_spanned()
        {
            let _ = self.cursor.consume_punct('=');
            pending_region_args.push(AstBlockArg {
                ssa_name: iv,
                ty: MlirType::Scalar(ElementType::S64),
                attrs: BTreeMap::new(),
                location: None,
            });
        }

        // Parse operands, inline attributes, generic `({ ^bb0: ... })` regions, and `: type` signature
        while !self.cursor.is_eof() {
            if self.is_at_operation_boundary()
                || self.cursor.peek_token() == Some(&HloToken::Ident(String::from("loc")))
            {
                break;
            }
            if self.cursor.consume_punct(':') {
                signature = self.parse_operation_signature()?;
                continue;
            }
            if self.cursor.consume_if(|t| *t == HloToken::Arrow).is_some() {
                if self.cursor.consume_punct('(') {
                    while self.cursor.is_open(')') {
                        signature.results.push(self.parse_type()?);
                        let _ = self.cursor.consume_punct(',');
                    }
                } else {
                    signature.results.push(self.parse_type()?);
                }
                continue;
            }
            // Generic or parenthesized operand list or region list: `(%a, %b)` or `({ ^bb0... })`
            if self.cursor.consume_punct('(') {
                while self.cursor.is_open(')') {
                    if self.cursor.peek_token() == Some(&HloToken::Punct('{')) {
                        let reg = self.parse_region()?;
                        regions.push(reg);
                    } else if matches!(self.cursor.peek_token(), Some(HloToken::SsaValue(_)))
                        && self.cursor.peek_n(1) == Some(&HloToken::Punct(':'))
                    {
                        // Inline block argument list in `sdy.manual_computation ... (%arg0: tensor<...>)`
                        let ssa_name = self
                            .cursor
                            .consume_ssa_spanned()
                            .map_or_else(String::new, |(s, _)| s);
                        let _ = self.cursor.consume_punct(':');
                        let ty = self
                            .parse_type()
                            .unwrap_or(MlirType::Scalar(ElementType::F32));
                        pending_region_args.push(AstBlockArg {
                            ssa_name,
                            ty,
                            attrs: BTreeMap::new(),
                            location: None,
                        });
                    } else if self.cursor.peek_n(1) == Some(&HloToken::Punct('=')) {
                        // `iter_args(%acc = %v0)` binding
                        let iter_ssa = self
                            .cursor
                            .consume_ssa_spanned()
                            .map_or_else(String::new, |(s, _)| s);
                        let _ = self.cursor.consume_punct('=');
                        pending_region_args.push(AstBlockArg {
                            ssa_name: iter_ssa,
                            ty: MlirType::Scalar(ElementType::F32),
                            attrs: BTreeMap::new(),
                            location: None,
                        });
                        operands.extend(self.try_parse_operand());
                    } else if let Some(opnd) = self.try_parse_operand() {
                        operands.push(opnd);
                    } else {
                        self.cursor.next_token();
                    }
                    let _ = self.cursor.consume_punct(',');
                }
                continue;
            }
            // Inline region `{ ^bb0(%a: T): ... }` vs attribute dictionary `{key = val}`
            if self.cursor.peek_token() == Some(&HloToken::Punct('{')) {
                if self.is_next_brace_attr_dict() {
                    let dict = self.parse_attribute_dict()?;
                    attributes.extend(dict);
                } else {
                    let mut reg = self.parse_region()?;
                    for first_blk in reg.blocks.iter_mut().take(1) {
                        if !pending_region_args.is_empty() {
                            first_blk.arguments = std::mem::take(&mut pending_region_args);
                        }
                    }
                    regions.push(reg);
                }
                continue;
            }
            // `dense<...>` or `dense_resource<...>` constant literal in custom assembly
            if self.cursor.peek_token() == Some(&HloToken::Ident(String::from("dense_resource"))) {
                self.cursor.next_token();
                let handle = self.consume_balanced_angle_brackets();
                attributes.insert(String::from("value"), MlirAttribute::DenseResource(handle));
                continue;
            }
            if self.cursor.peek_token() == Some(&HloToken::Ident(String::from("dense"))) {
                let attr = self.parse_attribute()?;
                if signature.results.is_empty() {
                    match &attr {
                        MlirAttribute::DenseElements(d) => {
                            if let Some(ref rt) = d.tensor_type {
                                signature.results.push(MlirType::RankedTensor(rt.clone()));
                            }
                        }
                        MlirAttribute::BorrowedDenseSlab {
                            tensor_type: Some(rt),
                            ..
                        } => {
                            signature.results.push(MlirType::RankedTensor(rt.clone()));
                        }
                        _ => {}
                    }
                }
                attributes.insert(String::from("value"), attr);
                continue;
            }
            // SSA operand `%a` or `%0#1`
            if let Some(opnd) = self.try_parse_operand() {
                operands.push(opnd);
                let _ = self.cursor.consume_punct(',');
                continue;
            }
            // Caret successor `^bb1`
            if let Some((cid, _)) = self.cursor.consume_caret_spanned() {
                successors.push(cid);
                let _ = self.cursor.consume_punct(',');
                continue;
            }
            // Symbol callee `@func` (in `func.call @callee(%a)` or `stablehlo.custom_call @Target(%a)`)
            if let Some(sym) = self.cursor.consume_symbol_str() {
                if mnemonic == "custom_call" {
                    attributes.insert(
                        String::from("call_target_name"),
                        MlirAttribute::String(String::from(sym.trim_start_matches('@'))),
                    );
                }
                attributes.insert(String::from("callee"), MlirAttribute::SymbolRef(vec![sym]));
                continue;
            }
            // Custom assembly `key = value` attribute (including `contracting_dims = [1] x [0]` and `batching_dims = [0] x [0]`)
            if let Some(HloToken::Ident(key)) = self.cursor.peek_token().cloned()
                && self.cursor.peek_n(1) == Some(&HloToken::Punct('='))
            {
                self.cursor.next_token();
                let _ = self.cursor.consume_punct('=');
                let val = self.parse_attribute()?;
                if matches!(key.as_str(), "contracting_dims" | "batching_dims")
                    && matches!(self.cursor.peek_token(), Some(HloToken::Ident(id)) if id == "x")
                {
                    self.cursor.next_token();
                    let rhs_val = self.parse_attribute()?;
                    if key == "contracting_dims" {
                        attributes.insert(String::from("lhs_contracting_dims"), val);
                        attributes.insert(String::from("rhs_contracting_dims"), rhs_val);
                    } else {
                        attributes.insert(String::from("lhs_batching_dims"), val);
                        attributes.insert(String::from("rhs_batching_dims"), rhs_val);
                    }
                } else {
                    attributes.insert(key, val);
                }
                let _ = self.cursor.consume_punct(',');
                continue;
            }
            // Custom assembly `applies <reducer_op>` in `stablehlo.reduce(%x init: %init) applies stablehlo.add across dimensions = [...]`
            if self.cursor.peek_token() == Some(&HloToken::Ident(String::from("applies"))) {
                self.cursor.next_token();
                if let Some(reducer_op) = self.cursor.consume_any_ident_str() {
                    attributes.insert(
                        String::from("applies_op"),
                        MlirAttribute::String(reducer_op),
                    );
                }
                continue;
            }
            // Custom assembly comparison type trailing identifier (`FLOAT`, `SIGNED`, `TOTALORDER`, `UNSIGNED`)
            if mnemonic == "compare"
                && let Some(HloToken::Ident(ct_cand)) = self.cursor.peek_token()
                && let Some(ct) = ComparisonType::from_ident(ct_cand)
            {
                self.cursor.next_token();
                attributes.insert(
                    String::from("comparison_type"),
                    MlirAttribute::ComparisonType(ct),
                );
                let _ = self.cursor.consume_punct(',');
                continue;
            }
            // Bare `#attr` dialect attribute on operation (e.g. `#stablehlo.dot<...>`)
            if matches!(self.cursor.peek_token(), Some(HloToken::AttrAlias(_))) {
                let attr = self.parse_attribute()?;
                let attr_key = match &attr {
                    MlirAttribute::DotDimensionNumbers(_) => "dot_dimension_numbers",
                    MlirAttribute::GatherDimensionNumbers(_) => "dimension_numbers",
                    MlirAttribute::ScatterDimensionNumbers(_) => "scatter_dimension_numbers",
                    MlirAttribute::SdyTensorSharding(_)
                    | MlirAttribute::SdyTensorShardingPerValue(_) => "sdy.sharding",
                    _ => "dialect_attr",
                };
                attributes.insert(String::from(attr_key), attr);
                let _ = self.cursor.consume_punct(',');
                continue;
            }
            // Custom assembly bracketed slice `[0:2:1, 0:4:2]` or index list `[%i, %j]`
            if self.cursor.peek_token() == Some(&HloToken::Punct('[')) {
                self.parse_bracketed_slice_or_indices(&mnemonic, &mut operands, &mut attributes);
                let _ = self.cursor.consume_punct(',');
                continue;
            }
            // Otherwise advance one token inside custom assembly syntax (e.g. `across`, `dims`, `into`, etc.)
            self.cursor.next_token();
        }

        let location = self.parse_optional_location();
        let elem_type = signature
            .results
            .iter()
            .chain(&signature.inputs)
            .next()
            .map_or(ElementType::F32, MlirType::element_type);
        let op_kind = classify_ast_operation(dialect, &mnemonic, elem_type, &attributes, &regions);

        Ok(AstOperation {
            results,
            dialect,
            mnemonic,
            op_kind,
            operands,
            regions,
            successors,
            attributes,
            signature,
            location,
            span: start_span,
        })
    }

    /// Returns `true` if the cursor is positioned at the start of the next operation or end of block.
    fn is_at_operation_boundary(&self) -> bool {
        if self.cursor.peek_token() == Some(&HloToken::Punct('}')) {
            return true;
        }
        if matches!(self.cursor.peek_token(), Some(HloToken::CaretId(_)))
            && matches!(self.cursor.peek_n(1), Some(HloToken::Punct(':' | '(')))
        {
            return true;
        }
        // Check `%next = ...` or `%next:2 = ...` or `%a, %b = ...`
        if matches!(self.cursor.peek_token(), Some(HloToken::SsaValue(_))) {
            let mut k = 1_usize;
            while let Some(tok) = self.cursor.peek_n(k) {
                match tok {
                    HloToken::Punct('=') => return true,
                    HloToken::Punct(',' | ':') | HloToken::Number(_) | HloToken::SsaValue(_) => {
                        k += 1;
                    }
                    _ => break,
                }
            }
        }
        // Check dialect-qualified operation (`func.return`, `"stablehlo.all_reduce"`, etc.) or `return`
        if let Some(HloToken::Ident(id) | HloToken::StringLiteral(id)) = self.cursor.peek_token()
            && (id.contains('.') || matches!(id.as_str(), "return" | "call"))
        {
            return true;
        }
        false
    }

    /// Parses custom-assembly `[start:limit(:stride), ...]` on `stablehlo.slice` or `[%idx0, %idx1]` on `memref`/`vector` ops.
    ///
    /// # Arguments
    ///
    /// * `mnemonic` - Unqualified operation mnemonic.
    /// * `operands` - Mutable operand list for index operands.
    /// * `attributes` - Mutable attribute map for slice attributes.
    fn parse_bracketed_slice_or_indices(
        &mut self,
        mnemonic: &str,
        operands: &mut Vec<AstOperand>,
        attributes: &mut BTreeMap<String, MlirAttribute>,
    ) {
        let _ = self.cursor.consume_punct('[');
        if mnemonic == "slice" {
            let mut starts = Vec::new();
            let mut limits = Vec::new();
            let mut strides = Vec::new();
            while self.cursor.is_open(']') {
                let s = self
                    .cursor
                    .consume_number_str()
                    .and_then(|v| v.parse::<i64>().ok())
                    .unwrap_or(0);
                let _ = self.cursor.consume_punct(':');
                let l = self
                    .cursor
                    .consume_number_str()
                    .and_then(|v| v.parse::<i64>().ok())
                    .unwrap_or(s);
                let st = if self.cursor.consume_punct(':') {
                    self.cursor
                        .consume_number_str()
                        .and_then(|v| v.parse::<i64>().ok())
                        .unwrap_or(1)
                } else {
                    1
                };
                starts.push(s);
                limits.push(l);
                strides.push(st);
                let _ = self.cursor.consume_punct(',');
            }
            attributes.insert(
                String::from("start_indices"),
                MlirAttribute::DenseI64Array(starts),
            );
            attributes.insert(
                String::from("limit_indices"),
                MlirAttribute::DenseI64Array(limits),
            );
            attributes.insert(
                String::from("strides"),
                MlirAttribute::DenseI64Array(strides),
            );
            return;
        }
        let mut depth = 1_usize;
        while depth > 0 && !self.cursor.is_eof() {
            if let Some(opnd) = self.try_parse_operand() {
                operands.push(opnd);
                continue;
            }
            match self.cursor.next_token().map(|st| &st.token) {
                Some(HloToken::Punct('[')) => depth += 1,
                Some(HloToken::Punct(']')) => depth -= 1,
                _ => {}
            }
        }
    }

    /// Returns `true` if the next `{` begins an attribute dictionary (`{key = val}` or `{}`) rather than a nested region.
    fn is_next_brace_attr_dict(&self) -> bool {
        if self.cursor.peek_n(1) == Some(&HloToken::Punct('}')) {
            return true;
        }
        if matches!(
            self.cursor.peek_n(1),
            Some(HloToken::CaretId(_) | HloToken::SsaValue(_))
        ) {
            return false;
        }
        matches!(
            (self.cursor.peek_n(1), self.cursor.peek_n(2)),
            (
                Some(HloToken::Ident(_) | HloToken::StringLiteral(_)),
                Some(HloToken::Punct('=' | ':' | ',' | '}'))
            )
        )
    }

    /// Attempts to consume an [`AstOperand`] (`%arg0` or `%0#1`).
    fn try_parse_operand(&mut self) -> Option<AstOperand> {
        let (raw, span) = self.cursor.consume_ssa_spanned()?;
        let (base, result_index) = match raw.split_once('#') {
            Some((b, idx_str)) => (String::from(b), idx_str.parse::<usize>().ok()),
            None => (raw, None),
        };
        Some(AstOperand {
            name: base,
            result_index,
            span,
        })
    }

    /// Parses an operation's type signature after `:` (`(T1, T2) -> (R1, R2)` or shorthand `T1, T2` / `T1 -> R1`).
    pub(super) fn parse_operation_signature(&mut self) -> LibTpuResult<AstFunctionType> {
        let mut sig = AstFunctionType::default();
        let is_paren_inputs = self.cursor.consume_punct('(');
        if is_paren_inputs {
            while self.cursor.is_open(')') {
                sig.inputs.push(self.parse_type()?);
                let _ = self.cursor.consume_punct(',');
            }
        } else {
            sig.inputs.push(self.parse_type()?);
            while self.cursor.consume_punct(',') {
                sig.inputs.push(self.parse_type()?);
            }
        }

        if self.cursor.consume_if(|t| *t == HloToken::Arrow).is_some() {
            if self.cursor.consume_punct('(') {
                while self.cursor.is_open(')') {
                    sig.results.push(self.parse_type()?);
                    let _ = self.cursor.consume_punct(',');
                }
            } else {
                sig.results.push(self.parse_type()?);
            }
        } else if !is_paren_inputs {
            // Functional shorthand: `%0 = stablehlo.add %arg0, %arg1 : tensor<4xf32>`
            sig.results.clone_from(&sig.inputs);
        }

        Ok(sig)
    }
}
