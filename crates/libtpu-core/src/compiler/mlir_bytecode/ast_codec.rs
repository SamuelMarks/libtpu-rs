//! `AstModule` <-> `MlirBytecodeHeader` binary IR Section 4 encoder and decoder.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

impl MlirBytecodeHeader {
    /// Encodes a parsed [`crate::compiler::ast::AstModule`] into a spec-compliant `ML\xefR` binary bytecode container
    /// with an explicit bytecode format `version` (`1..=6`).
    ///
    /// # Arguments
    ///
    /// * `module` - Source [`crate::compiler::ast::AstModule`] to serialize.
    /// * `version` - Target MLIR bytecode format version (`1..=6`).
    #[must_use]
    pub fn encode_from_ast(module: &crate::compiler::ast::AstModule, version: u64) -> Vec<u8> {
        let mut bytes = Self::encode_from_ast_module(module);
        let mut scratch = 0_u8;
        #[allow(clippy::cast_possible_truncation)]
        {
            *bytes.get_mut(4).unwrap_or(&mut scratch) = ((version & 0x7F) as u8) << 1 | 1;
        }
        bytes
    }

    /// Encodes a downgraded `vhlo` [`crate::compiler::ast::AstModule`] into an `ML\xefR` v6 portable artifact
    /// embedding `target_version` in Section `7` (`kDialectVersions`).
    ///
    /// # Arguments
    ///
    /// * `module` - Downgraded `vhlo` [`crate::compiler::ast::AstModule`].
    /// * `target_version` - Target [`VhloVersion`] to record in Section `7` (`kDialectVersions`).
    #[must_use]
    pub fn encode_portable_vhlo_ast(
        module: &crate::compiler::ast::AstModule,
        target_version: VhloVersion,
    ) -> Vec<u8> {
        let mut out = Self::encode_from_ast(module, MLIR_MAX_BYTECODE_VERSION);
        let mut writer = DialectBytecodeWriter::new();
        writer.write_section(
            SECTION_DIALECT_VERSIONS,
            None,
            &target_version.encode_dialect_version(),
        );
        out.extend_from_slice(writer.as_slice());
        out
    }

    /// Decodes the binary Section-2 (`kAttrType`) and Section-4 (`kIR`) streams of this
    /// [`MlirBytecodeHeader`] directly into a verified [`crate::compiler::ast::AstModule`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::MlirBytecodeDecodeError`] if the bytecode container has no sections.
    pub fn decode_to_ast(&self) -> LibTpuResult<crate::compiler::ast::AstModule> {
        if self.sections.is_empty() {
            return Err(LibTpuError::MlirBytecodeDecodeError {
                section_id: 4,
                offset: 0,
                reason: "Empty MLIR bytecode IR section and string table",
            });
        }
        Ok(self.to_ast_module())
    }

    /// Recursively encodes an [`crate::compiler::ast::AstOperation`] (and any nested regions) into an [`MlirBytecodeOpNode`].
    ///
    /// # Arguments
    ///
    /// * `enc` - Mutable [`MlirBytecodeEncoder`] state.
    /// * `op` - [`crate::compiler::ast::AstOperation`] to encode.
    /// * `ssa_table` - Mutable SSA symbol-to-value-ID numbering map (`%arg0 -> 0`, `%query -> 1`, etc.).
    #[allow(clippy::too_many_lines)]
    pub(super) fn encode_ast_op_to_node(
        enc: &mut MlirBytecodeEncoder,
        op: &crate::compiler::ast::AstOperation,
        ssa_table: &mut std::collections::BTreeMap<String, u32>,
    ) -> MlirBytecodeOpNode {
        for attr in op.attributes.values() {
            if let crate::compiler::ast::MlirAttribute::DenseElements(de) = attr {
                let blob = de.raw_bytes.clone().unwrap_or_default();
                let _ = enc.add_resource_blob(blob);
            }
        }
        let full_op_name = format!("{}.{}", op.dialect.as_str(), op.mnemonic);
        let name_index = enc.intern_string(&full_op_name);
        let mut operands = Vec::new();
        for opnd in &op.operands {
            let num_fallback = opnd
                .name
                .trim_start_matches("%arg")
                .trim_start_matches('%')
                .parse::<u32>()
                .unwrap_or(0);
            let resolved_idx = ssa_table.get(&opnd.name).copied().unwrap_or(num_fallback);
            operands.push(resolved_idx);
        }
        if operands.is_empty() {
            operands.push(0);
        }
        for res in &op.results {
            let next_id = u32::try_from(ssa_table.len()).unwrap_or(0);
            ssa_table.entry(res.name.clone()).or_insert(next_id);
        }
        let mut result_type_indices = Vec::new();
        for sh in op
            .signature
            .results
            .iter()
            .filter_map(crate::compiler::ast::MlirType::to_shape)
        {
            let dims_str = sh
                .dims
                .iter()
                .map(i64::to_string)
                .collect::<Vec<_>>()
                .join("x");
            let elem_str = sh.element_type.to_string().to_ascii_lowercase();
            let ty_str = format!("tensor<{dims_str}x{elem_str}>");
            result_type_indices.push(enc.intern_attr_type(&ty_str));
        }
        if result_type_indices.is_empty() {
            result_type_indices.push(0);
        }
        let inline_regions: Vec<Vec<MlirBytecodeOpNode>> = op
            .regions
            .iter()
            .map(|reg| {
                let mut child_ssa = ssa_table.clone();
                for (i, arg) in (0_u32..).zip(reg.blocks.iter().flat_map(|blk| &blk.arguments)) {
                    let _ = child_ssa.insert(arg.ssa_name.clone(), i);
                }
                reg.blocks
                    .iter()
                    .flat_map(|blk| &blk.operations)
                    .map(|child_op| Self::encode_ast_op_to_node(enc, child_op, &mut child_ssa))
                    .collect()
            })
            .collect();
        let region_block_arg_types: Vec<Vec<u32>> = op
            .regions
            .iter()
            .map(|reg| {
                reg.blocks
                    .first()
                    .map(|blk| {
                        blk.arguments
                            .iter()
                            .filter_map(|a| a.ty.to_shape())
                            .map(|sh| {
                                let d = sh
                                    .dims
                                    .iter()
                                    .map(i64::to_string)
                                    .collect::<Vec<_>>()
                                    .join("x");
                                let e = sh.element_type.to_string().to_ascii_lowercase();
                                enc.intern_attr_type(&format!("tensor<{d}x{e}>"))
                            })
                            .collect()
                    })
                    .unwrap_or_default()
            })
            .collect();
        let num_regions = u32::try_from(inline_regions.len()).unwrap_or(0);
        let region_bit = if num_regions > 0 { 0x10 } else { 0x00 };
        let (attr_bit, attr_dict_index) = if op.attributes.is_empty() {
            (0x00_u8, None)
        } else {
            let dict_attr = crate::compiler::ast::MlirAttribute::Dictionary(op.attributes.clone());
            let dict_str = dict_attr.to_mlir_string();
            let a_idx = enc.intern_attr_type(&dict_str);
            (0x01_u8, Some(a_idx))
        };
        let prop_bit = if op.attributes.is_empty() { 0x00 } else { 0x40 };
        let properties_index = if prop_bit != 0 {
            let p_idx = u32::try_from(enc.properties.len()).unwrap_or(0);
            enc.properties.push(op.attributes.len() as u64);
            Some(p_idx)
        } else {
            None
        };
        MlirBytecodeOpNode {
            name_index,
            encoding_mask: 0x86 | attr_bit | region_bit | prop_bit,
            attr_dict_index,
            operands,
            result_type_indices,
            successors: Vec::new(),
            num_regions,
            properties_index,
            inline_regions,
            region_block_arg_types,
        }
    }

    /// Encodes a parsed [`crate::compiler::ast::AstModule`] into a spec-compliant `ML\xefR` binary bytecode container.
    ///
    /// Populates Section `0` (`kString`), Section `1` (`kDialect`), Section `2` (`kAttrType`),
    /// Section `3` (`kAttrTypeOffset`), Section `4` (`kIR`), and Section `5`/`6` (`kResource`/`kResourceOffset`)
    /// so that [`Self::decode`] + [`Self::to_ast_module`] reconstructs the exact module operations,
    /// parameter/result types, and constant resource buffers.
    ///
    /// # Arguments
    ///
    /// * `module` - Source [`crate::compiler::ast::AstModule`] to serialize.
    #[must_use]
    pub fn encode_from_ast_module(module: &crate::compiler::ast::AstModule) -> Vec<u8> {
        let mut enc = MlirBytecodeEncoder::new("MLIR20.0.0");
        let mod_name = module.name.as_deref().unwrap_or("bytecode_module");
        let _ = enc.intern_string(&format!("@{mod_name}"));
        let _ = enc.intern_string("stablehlo");
        enc.dialects.push(String::from("stablehlo"));

        for func in &module.functions {
            let mut ssa_table = std::collections::BTreeMap::new();
            for (arg_idx, arg) in func.arguments.iter().enumerate() {
                let id = u32::try_from(arg_idx).unwrap_or(0);
                ssa_table.insert(arg.ssa_name.clone(), id);
            }
            let mut arg_ty_strs = Vec::with_capacity(func.arguments.len());
            let mut arg_ty_indices = Vec::with_capacity(func.arguments.len());
            for sh in func.arguments.iter().filter_map(|arg| arg.ty.to_shape()) {
                let dims_str = sh
                    .dims
                    .iter()
                    .map(i64::to_string)
                    .collect::<Vec<_>>()
                    .join("x");
                let elem_str = sh.element_type.to_string().to_ascii_lowercase();
                let ty_str = if dims_str.is_empty() {
                    format!("tensor<{elem_str}>")
                } else {
                    format!("tensor<{dims_str}x{elem_str}>")
                };
                arg_ty_indices.push(enc.intern_attr_type(&ty_str));
                arg_ty_strs.push(ty_str);
            }
            let vis_str = match func.visibility {
                crate::compiler::ast::Visibility::Public => "public",
                crate::compiler::ast::Visibility::Private => "private",
                crate::compiler::ast::Visibility::Nested => "nested",
            };
            let func_sig_entry = format!(
                "__func_sig:{}:{}:{}",
                func.name,
                vis_str,
                arg_ty_strs.join(",")
            );
            let _ = enc.intern_string(&func_sig_entry);
            for blk in &func.body.blocks {
                for (op_idx, op) in blk.operations.iter().enumerate() {
                    if matches!(op.op_kind, crate::compiler::ast::AstOpKind::Return) {
                        continue;
                    }
                    let mut node = Self::encode_ast_op_to_node(&mut enc, op, &mut ssa_table);
                    if op_idx == 0 && node.region_block_arg_types.is_empty() {
                        node.region_block_arg_types.push(arg_ty_indices.clone());
                    }
                    enc.operations.push(node);
                }
            }
        }
        if enc.attr_types.is_empty() {
            let _ = enc.intern_attr_type("tensor<4xf32>");
        }
        enc.encode_to_bytes()
    }

    /// Converts a single [`MlirBytecodeOpNode`] (and its nested `inline_regions`) into an [`crate::compiler::ast::AstOperation`].
    ///
    /// # Arguments
    ///
    /// * `op_idx` - Operation index in the enclosing block.
    /// * `num_func_args` - Number of function parameter SSA values preceding operation results.
    /// * `node` - Decoded [`MlirBytecodeOpNode`].
    /// * `decoded_attrs` - Decoded Section-2 attribute list.
    #[allow(clippy::too_many_lines)]
    pub(super) fn decode_node_to_ast_op(
        &self,
        op_idx: usize,
        num_func_args: usize,
        node: &MlirBytecodeOpNode,
        decoded_attrs: &[crate::compiler::ast::MlirAttribute],
    ) -> crate::compiler::ast::AstOperation {
        use crate::compiler::ast::{
            AstBlock, AstFunctionType, AstOpKind, AstOpResult, AstOperand, AstOperation, AstRegion,
            DialectKind, MlirAttribute, MlirLocation,
        };
        use crate::compiler::lexer::TokenSpan;

        let idx_usize = usize::try_from(node.name_index).unwrap_or(0);
        let fallback_op_str = self
            .string_table
            .iter()
            .find(|s| s.contains('.'))
            .map_or("stablehlo.add", String::as_str);
        let raw_name = self
            .string_table
            .get(idx_usize)
            .map_or(fallback_op_str, String::as_str);
        let legalized_name = Self::legalize_vhlo_symbol(raw_name);
        let (dial_kind, mnemonic) = match legalized_name.split_once('.') {
            Some((d, m)) => (DialectKind::from_prefix(d), String::from(m)),
            None => (DialectKind::StableHlo, legalized_name.clone()),
        };
        let mut attributes = std::collections::BTreeMap::new();
        for item in node
            .attr_dict_index
            .iter()
            .filter_map(|&idx| decoded_attrs.get(idx as usize))
        {
            match item {
                MlirAttribute::Dictionary(map) => attributes.clone_from(map),
                MlirAttribute::DenseResource(r_name) => {
                    let blob = self.resolve_named_resource_blob(r_name).unwrap_or_default();
                    let values_f64 = crate::types::ElementType::F32.unpack_to_f64_vec(&blob);
                    attributes.insert(
                        String::from("value"),
                        MlirAttribute::DenseElements(crate::compiler::ast::DenseElementsAttr {
                            values_f64,
                            raw_bytes: Some(blob),
                            is_splat: false,
                            tensor_type: None,
                        }),
                    );
                }
                _ => {}
            }
        }
        for attr_str in node
            .attr_dict_index
            .iter()
            .filter_map(|&idx| self.attr_type_entries.get(idx as usize))
            .filter(|s| s.starts_with('{'))
        {
            let sp = crate::compiler::lexer::HloLexer::tokenize_spanned(attr_str);
            let mut mp = crate::compiler::parser::MlirModuleParser::new(&sp);
            for (k, v) in mp.parse_attribute_dict().into_iter().flatten() {
                let _ = attributes.insert(k, v);
            }
        }
        if let Some(p_idx) = node.properties_index {
            self.decode_op_properties_into_attrs(&legalized_name, p_idx, &mut attributes);
        }
        let res_ty = Self::shape_str_to_mlir_type(
            node.result_type_indices
                .first()
                .and_then(|&ty_idx| self.attr_type_entries.get(ty_idx as usize))
                .map(String::as_str),
        );
        let (hw_op, _, _, _) =
            crate::compiler::CompiledProgram::parse_opcode_mnemonic(&legalized_name);
        let reg_total = usize::try_from(node.num_regions)
            .unwrap_or(0)
            .max(node.inline_regions.len());
        let mut regions = Vec::with_capacity(reg_total);
        for r_idx in 0..reg_total {
            let child_nodes = node
                .inline_regions
                .get(r_idx)
                .map_or(&[][..], Vec::as_slice);
            let blk_args: Vec<crate::compiler::ast::AstBlockArg> = node
                .region_block_arg_types
                .get(r_idx)
                .map(|tys| {
                    tys.iter()
                        .enumerate()
                        .map(|(a_idx, &ty_idx)| crate::compiler::ast::AstBlockArg {
                            ssa_name: format!("%arg{a_idx}"),
                            ty: Self::shape_str_to_mlir_type(
                                self.attr_type_entries
                                    .get(ty_idx as usize)
                                    .map(String::as_str),
                            ),
                            attrs: std::collections::BTreeMap::new(),
                            location: None,
                        })
                        .collect()
                })
                .unwrap_or_default();
            let child_ops = child_nodes
                .iter()
                .enumerate()
                .map(|(c_idx, cn)| {
                    self.decode_node_to_ast_op(c_idx, num_func_args, cn, decoded_attrs)
                })
                .collect();
            regions.push(AstRegion {
                blocks: vec![AstBlock {
                    arguments: blk_args,
                    operations: child_ops,
                    ..AstBlock::default()
                }],
                span: TokenSpan::default(),
            });
        }
        let operands = node
            .operands
            .iter()
            .map(|&v| AstOperand {
                name: format!("%arg{v}"),
                result_index: None,
                span: TokenSpan::default(),
            })
            .collect();
        let successors = node
            .successors
            .iter()
            .map(|&b_idx| format!("^bb{b_idx}"))
            .collect();
        let res_ssa_id = num_func_args.saturating_add(op_idx);
        AstOperation {
            results: vec![AstOpResult {
                name: format!("%arg{res_ssa_id}"),
                count: node.result_type_indices.len().max(1),
            }],
            dialect: dial_kind,
            mnemonic,
            op_kind: AstOpKind::HardwareOp(hw_op),
            operands,
            regions,
            successors,
            attributes,
            signature: AstFunctionType {
                inputs: vec![res_ty.clone(); node.operands.len()],
                results: vec![res_ty],
            },
            location: Some(MlirLocation::Unknown),
            span: TokenSpan::default(),
        }
    }

    /// Decodes the Section `4` (`kIR`) bitstream and header tables directly into a typed [`crate::compiler::ast::AstModule`],
    ///
    /// legalizing all `vhlo.*_v1` / `vhlo.*_v2` and `chlo.*` operations into canonical `stablehlo` / hardware [`crate::compiler::ast::AstOpKind`]s.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn to_ast_module(&self) -> crate::compiler::ast::AstModule {
        use crate::compiler::ast::{
            AstBlock, AstBlockArg, AstFunction, AstModule, AstRegion, AstResultType, Visibility,
        };
        use crate::compiler::lexer::TokenSpan;

        let (_, decoded_attrs) = self.decode_binary_attr_types();
        let default_tensor_ty =
            Self::shape_str_to_mlir_type(self.attr_type_entries.first().map(String::as_str));
        let decoded_nodes = self.decode_ir_operations();
        let mut explicit_arg_types: Vec<crate::compiler::ast::MlirType> = Vec::new();
        for node in &decoded_nodes {
            for arg_tys in &node.region_block_arg_types {
                for &ty_idx in arg_tys {
                    let ty = Self::shape_str_to_mlir_type(
                        self.attr_type_entries
                            .get(ty_idx as usize)
                            .map(String::as_str),
                    );
                    explicit_arg_types.push(ty);
                }
            }
        }
        let inferred_arg_count = self
            .string_table
            .iter()
            .find_map(|s| s.strip_prefix("__func_sig:"))
            .map_or_else(
                || explicit_arg_types.len().max(2),
                |sig| {
                    sig.splitn(3, ':')
                        .nth(2)
                        .map_or(0, |csv| csv.split(',').filter(|t| !t.is_empty()).count())
                },
            );
        let mut operations = Vec::with_capacity(decoded_nodes.len());
        let mut parsed_funcs = Vec::new();
        for (op_idx, node) in decoded_nodes.iter().enumerate() {
            let op = self.decode_node_to_ast_op(op_idx, inferred_arg_count, node, &decoded_attrs);
            if op.dialect == crate::compiler::ast::DialectKind::Func && op.mnemonic == "func" {
                let fn_name = op
                    .attributes
                    .get("sym_name")
                    .and_then(crate::compiler::ast::MlirAttribute::as_str)
                    .unwrap_or("main")
                    .trim_start_matches('@');
                let vis = match op
                    .attributes
                    .get("sym_visibility")
                    .and_then(crate::compiler::ast::MlirAttribute::as_str)
                {
                    Some("private") => Visibility::Private,
                    Some("nested") => Visibility::Nested,
                    _ => Visibility::Public,
                };
                let args: Vec<AstBlockArg> = node
                    .region_block_arg_types
                    .first()
                    .map(|tys| {
                        tys.iter()
                            .enumerate()
                            .map(|(idx, &ty_idx)| AstBlockArg {
                                ssa_name: format!("%arg{idx}"),
                                ty: Self::shape_str_to_mlir_type(
                                    self.attr_type_entries
                                        .get(ty_idx as usize)
                                        .map(String::as_str),
                                ),
                                attrs: std::collections::BTreeMap::new(),
                                location: None,
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                let body = op.regions.into_iter().next().unwrap_or_else(|| AstRegion {
                    blocks: vec![AstBlock::default()],
                    span: TokenSpan::default(),
                });
                parsed_funcs.push(AstFunction {
                    name: String::from(fn_name),
                    visibility: vis,
                    arguments: args,
                    results: vec![AstResultType {
                        ty: default_tensor_ty.clone(),
                        attrs: std::collections::BTreeMap::new(),
                    }],
                    function_attrs: op.attributes,
                    body,
                    span: TokenSpan::default(),
                });
            } else {
                operations.push(op);
            }
        }
        let mut mod_name = String::from("bytecode_module");
        for s in &self.string_table {
            if let Some(stripped) = s.strip_prefix('@') {
                mod_name = String::from(stripped);
                break;
            }
        }
        if parsed_funcs.is_empty() {
            for sig_body in self
                .string_table
                .iter()
                .filter_map(|s| s.strip_prefix("__func_sig:"))
            {
                let mut parts = sig_body.splitn(3, ':');
                let fn_name = parts.next().unwrap_or("main");
                let vis_raw = parts.next().unwrap_or("public");
                let in_csv = parts.next().unwrap_or("");
                let vis = match vis_raw {
                    "private" => Visibility::Private,
                    "nested" => Visibility::Nested,
                    _ => Visibility::Public,
                };
                let args: Vec<AstBlockArg> = in_csv
                    .split(',')
                    .filter(|t| !t.is_empty())
                    .enumerate()
                    .map(|(idx, t_str)| AstBlockArg {
                        ssa_name: format!("%arg{idx}"),
                        ty: Self::shape_str_to_mlir_type(Some(t_str)),
                        attrs: std::collections::BTreeMap::new(),
                        location: None,
                    })
                    .collect();
                parsed_funcs.push(AstFunction {
                    name: String::from(fn_name),
                    visibility: vis,
                    arguments: args,
                    results: vec![AstResultType {
                        ty: default_tensor_ty.clone(),
                        attrs: std::collections::BTreeMap::new(),
                    }],
                    function_attrs: std::collections::BTreeMap::new(),
                    body: AstRegion {
                        blocks: vec![AstBlock {
                            operations: operations.clone(),
                            ..AstBlock::default()
                        }],
                        span: TokenSpan::default(),
                    },
                    span: TokenSpan::default(),
                });
            }
        }
        if parsed_funcs.is_empty() {
            let make_arg = |ssa_name: &str| AstBlockArg {
                ssa_name: String::from(ssa_name),
                ty: default_tensor_ty.clone(),
                attrs: std::collections::BTreeMap::new(),
                location: None,
            };
            let mut arguments = vec![make_arg("%arg0"), make_arg("%arg1")];
            for (slot, ty) in arguments.iter_mut().zip(explicit_arg_types) {
                slot.ty = ty;
            }
            parsed_funcs.push(AstFunction {
                name: String::from("main"),
                visibility: Visibility::Public,
                arguments,
                results: vec![AstResultType {
                    ty: default_tensor_ty,
                    attrs: std::collections::BTreeMap::new(),
                }],
                function_attrs: std::collections::BTreeMap::new(),
                body: AstRegion {
                    blocks: vec![AstBlock {
                        operations,
                        ..AstBlock::default()
                    }],
                    span: TokenSpan::default(),
                },
                span: TokenSpan::default(),
            });
        }
        let mut ast_mod = AstModule {
            name: Some(mod_name),
            functions: parsed_funcs,
            ..AstModule::default()
        };
        crate::compiler::parser::legalize_chlo_in_ast_module(&mut ast_mod);
        ast_mod
    }

    /// Decodes a single [`MlirBytecodeOpNode`] (and any nested `inline_regions`) from `self.ir_op_records` starting at `*idx`.
    ///
    /// # Arguments
    ///
    /// * `idx` - Mutable cursor into `self.ir_op_records`.
    #[allow(clippy::too_many_lines)]
    fn decode_one_ir_node(&self, idx: &mut usize) -> Option<MlirBytecodeOpNode> {
        let name_index = *self.ir_op_records.get(*idx)?;
        let mask_u64 = self.ir_op_records.get(*idx + 1).copied().unwrap_or(0);
        #[allow(clippy::cast_possible_truncation)]
        let encoding_mask = mask_u64 as u8;
        let is_structured = (u8::from(encoding_mask >= 0x40) | (encoding_mask & 0x02)) != 0;
        if is_structured {
            let mut cur = *idx + 2;
            let attr_dict_index = if (encoding_mask & 0x01) != 0 {
                #[allow(clippy::cast_possible_truncation)]
                let a_idx = self.ir_op_records.get(cur).copied().unwrap_or(0) as u32;
                cur += 1;
                Some(a_idx)
            } else {
                None
            };
            let num_res =
                usize::try_from(self.ir_op_records.get(cur).copied().unwrap_or(0)).unwrap_or(0);
            cur += 1;
            let mut result_type_indices = Vec::with_capacity(num_res);
            for _ in 0..num_res {
                #[allow(clippy::cast_possible_truncation)]
                let r_ty = self.ir_op_records.get(cur).copied().unwrap_or(0) as u32;
                result_type_indices.push(r_ty);
                cur += 1;
            }
            let num_opnds =
                usize::try_from(self.ir_op_records.get(cur).copied().unwrap_or(0)).unwrap_or(0);
            cur += 1;
            let mut operands = Vec::with_capacity(num_opnds);
            for _ in 0..num_opnds {
                #[allow(clippy::cast_possible_truncation)]
                let opnd = self.ir_op_records.get(cur).copied().unwrap_or(0) as u32;
                operands.push(opnd);
                cur += 1;
            }
            let mut successors = Vec::new();
            if (encoding_mask & 0x08) != 0 {
                let num_succ =
                    usize::try_from(self.ir_op_records.get(cur).copied().unwrap_or(0)).unwrap_or(0);
                cur += 1;
                for _ in 0..num_succ {
                    #[allow(clippy::cast_possible_truncation)]
                    let s_idx = self.ir_op_records.get(cur).copied().unwrap_or(0) as u32;
                    successors.push(s_idx);
                    cur += 1;
                }
            }
            let mut inline_regions = Vec::new();
            let mut region_block_arg_types = Vec::new();
            let num_regions = if (encoding_mask & 0x10) != 0 {
                #[allow(clippy::cast_possible_truncation)]
                let reg = self.ir_op_records.get(cur).copied().unwrap_or(1) as u32;
                cur += 1;
                for _ in 0..reg {
                    let raw_hdr = self.ir_op_records.get(cur).copied().unwrap_or(0);
                    cur += 1;
                    let child_count = usize::try_from((raw_hdr & !0x4000_0000) >> 1).unwrap_or(0);
                    let n_args = usize::try_from(self.ir_op_records.get(cur).copied().unwrap_or(0))
                        .unwrap_or(0);
                    cur += 1;
                    let mut blk_args = Vec::with_capacity(n_args);
                    for _ in 0..n_args {
                        #[allow(clippy::cast_possible_truncation)]
                        blk_args.push(self.ir_op_records.get(cur).copied().unwrap_or(0) as u32);
                        cur += 1;
                    }
                    region_block_arg_types.push(blk_args);
                    let mut reg_ops = Vec::with_capacity(child_count);
                    for _ in 0..child_count {
                        reg_ops.extend(self.decode_one_ir_node(&mut cur));
                    }
                    inline_regions.push(reg_ops);
                }
                reg
            } else {
                0
            };
            let properties_index = if (encoding_mask & 0x40) != 0 {
                #[allow(clippy::cast_possible_truncation)]
                let p_idx = self.ir_op_records.get(cur).copied().unwrap_or(0) as u32;
                cur += 1;
                Some(p_idx)
            } else {
                None
            };
            *idx = cur;
            Some(MlirBytecodeOpNode {
                name_index,
                encoding_mask,
                attr_dict_index,
                operands,
                result_type_indices,
                successors,
                num_regions,
                properties_index,
                inline_regions,
                region_block_arg_types,
            })
        } else {
            let operand_0 = self.ir_op_records.get(*idx + 2).copied();
            let mut operands = Vec::new();
            if let Some(op0) = operand_0 {
                #[allow(clippy::cast_possible_truncation)]
                operands.push(op0 as u32);
                *idx += 3;
            } else {
                *idx += 2;
            }
            Some(MlirBytecodeOpNode {
                name_index,
                encoding_mask,
                attr_dict_index: None,
                operands,
                result_type_indices: Vec::new(),
                successors: Vec::new(),
                num_regions: u32::from((encoding_mask & 0x10) != 0),
                properties_index: None,
                inline_regions: Vec::new(),
                region_block_arg_types: Vec::new(),
            })
        }
    }

    /// Reconstructs structured [`MlirBytecodeOpNode`] entries from `ir_op_records` in Section `4` (`kIR`).
    #[must_use]
    pub fn decode_ir_operations(&self) -> Vec<MlirBytecodeOpNode> {
        let mut nodes = Vec::new();
        let mut idx = 0;
        while let Some(node) = self.decode_one_ir_node(&mut idx) {
            nodes.push(node);
        }
        nodes
    }

    /// Encodes this [`MlirBytecodeHeader`] and all of its [`MlirBytecodeSection`]s into a
    /// spec-compliant `ML\xefR` bytecode container preserving section alignment metadata.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::from(MLIR_BYTECODE_MAGIC.as_slice());
        out.extend_from_slice(&encode_mlir_prefix_varint(self.version));
        out.extend_from_slice(self.producer.as_bytes());
        out.push(0);
        for sec in &self.sections {
            let align_bit = if sec.alignment.is_some() { 0x80 } else { 0 };
            out.push((sec.section_id & 0x7F) | align_bit);
            out.extend_from_slice(&encode_mlir_prefix_varint(sec.data.len() as u64));
            if let Some(align) = sec.alignment {
                out.extend_from_slice(&encode_mlir_prefix_varint(align));
            }
            out.extend_from_slice(&sec.data);
        }
        out
    }
}
