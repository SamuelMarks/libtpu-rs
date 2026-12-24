//! `MlirModuleParser` recursive-descent MLIR type, attribute, Shardy, and location parser.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

impl MlirModuleParser<'_> {
    /// Parses an MLIR [`MlirType`] (`tensor<...>`, `memref<...>`, `vector<...>`, `tuple<...>`, `!tpu.semaphore`, `!quant.uniform<...>`, scalar).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the type syntax is invalid or references an undefined `!alias`.
    #[allow(clippy::too_many_lines)]
    pub fn parse_type(&mut self) -> LibTpuResult<MlirType> {
        // Dialect type or `!alias`
        if let Some((alias, alias_span)) = self.cursor.consume_type_alias_spanned() {
            if matches!(
                alias.as_str(),
                "!stablehlo.token" | "!mhlo.token" | "!vhlo.token_v1"
            ) {
                return Ok(MlirType::Token);
            }
            if alias == "!tpu.semaphore" {
                return Ok(MlirType::Semaphore(TpuSemaphoreKind::Regular));
            }
            if alias == "!tpu.dma_semaphore" {
                return Ok(MlirType::Semaphore(TpuSemaphoreKind::Dma));
            }
            if alias.starts_with("!quant.uniform") {
                return Ok(self.parse_quantized_type());
            }
            if self.cursor.peek_token() == Some(&HloToken::Punct('<')) {
                let _ = self.consume_balanced_angle_brackets();
            }
            if let Some(resolved) = self.type_aliases.get(&alias) {
                return Ok(resolved.clone());
            }
            return Err(LibTpuError::UndefinedAlias {
                alias,
                line: alias_span.line,
                column: alias_span.column,
            });
        }

        // Functional type `(T1, T2) -> R1`
        if self.cursor.peek_token() == Some(&HloToken::Punct('(')) {
            let sig = self.parse_operation_signature()?;
            return Ok(MlirType::Function(sig));
        }

        let (kw, kw_span) = self.cursor.expect_ident()?;
        match kw.as_str() {
            "tensor" => self.parse_tensor_mlir_type(),
            "memref" => self.parse_memref_mlir_type(),
            "vector" => self.parse_vector_mlir_type(),
            "tuple" => {
                let _ = self.cursor.consume_punct('<');
                let mut elems = Vec::new();
                while self.cursor.is_open('>') {
                    elems.push(self.parse_type()?);
                    let _ = self.cursor.consume_punct(',');
                }
                Ok(MlirType::Tuple(elems))
            }
            "token" => Ok(MlirType::Token),
            "complex" => {
                let _ = self.cursor.consume_punct('<');
                let inner = self.cursor.consume_any_ident_str().unwrap_or_default();
                let _ = self.cursor.consume_punct('>');
                let et = if inner == "f64" {
                    ElementType::C128
                } else {
                    ElementType::C64
                };
                Ok(MlirType::Scalar(et))
            }
            scalar_str => parse_mlir_element_type(scalar_str).map_or_else(
                || {
                    Err(LibTpuError::InvalidShape {
                        reason: format!(
                            "Unknown MLIR type '{scalar_str}' at line {}, column {}",
                            kw_span.line, kw_span.column
                        ),
                    })
                },
                |et| Ok(MlirType::Scalar(et)),
            ),
        }
    }

    /// Parses a `tensor<...>` [`MlirType`] (ranked, unranked, dynamic `?`, bounded `<=N`, quantized, or encoded).
    pub(super) fn parse_tensor_mlir_type(&mut self) -> LibTpuResult<MlirType> {
        let body = self.consume_balanced_angle_brackets();
        let (shape_part, encoding_part) = split_top_level_comma(&body);
        let (dims, is_unranked, dtype_str) = split_shaped_dims_and_dtype(shape_part)?;
        let elem_type = if dtype_str.starts_with("!quant.uniform") {
            if dtype_str.contains("i4") {
                ElementType::S4
            } else if dtype_str.contains("u8") {
                ElementType::U8
            } else {
                ElementType::S8
            }
        } else {
            parse_mlir_element_type(&dtype_str).ok_or_else(|| LibTpuError::InvalidShape {
                reason: format!(
                    "Unknown MLIR tensor element type '{dtype_str}' in 'tensor<{body}>'"
                ),
            })?
        };
        if is_unranked {
            return Ok(MlirType::UnrankedTensor(elem_type));
        }
        let mut dims = dims;
        let encoding = encoding_part.map(|enc_str| {
            let trimmed = enc_str.trim();
            let bounds_inner = trimmed
                .strip_prefix("#stablehlo.bounds<")
                .and_then(|s| s.strip_suffix('>'))
                .or_else(|| {
                    trimmed
                        .strip_prefix("#vhlo.type_extensions_v1<bounds = [")
                        .or_else(|| trimmed.strip_prefix("#vhlo.type_extensions_v1<bounds=["))
                        .and_then(|s| s.strip_suffix("]>"))
                });
            bounds_inner.map_or_else(
                || TensorEncodingAttr::Custom(String::from(trimmed)),
                |b_inner| {
                    let bounds: Vec<Option<i64>> = b_inner
                        .split(',')
                        .map(|item| {
                            let t = item.trim();
                            if t == "?" {
                                None
                            } else {
                                t.parse::<i64>().ok()
                            }
                        })
                        .collect();
                    for (slot, b_opt) in dims.iter_mut().zip(bounds.iter()) {
                        if *slot == DimensionSize::Dynamic
                            && let Some(bound_val) = b_opt
                            && *bound_val > 0
                        {
                            *slot = DimensionSize::Bounded(*bound_val);
                        }
                    }
                    TensorEncodingAttr::Bounds(bounds)
                },
            )
        });
        Ok(MlirType::RankedTensor(RankedTensorType {
            dims,
            element_type: elem_type,
            encoding,
            layout: None,
        }))
    }

    /// Parses a `memref<...>` [`MlirType`] including optional layout (`#tpu.tiled`, `strided`) and memory space (`#tpu.memory_space<vmem>`).
    pub(super) fn parse_memref_mlir_type(&mut self) -> LibTpuResult<MlirType> {
        let body = self.consume_balanced_angle_brackets();
        let (shape_part, rest_opt) = split_top_level_comma(&body);
        let (dims, _, dtype_str) = split_shaped_dims_and_dtype(shape_part)?;
        let element_type = if matches!(dtype_str.as_str(), "!tpu.semaphore" | "!tpu.dma_semaphore")
        {
            ElementType::U32
        } else {
            parse_mlir_element_type(&dtype_str).ok_or_else(|| LibTpuError::InvalidShape {
                reason: format!("Unknown memref element type '{dtype_str}' in 'memref<{body}>'"),
            })?
        };
        let mut layout = None;
        let mut memory_space = None;
        if let Some(rest) = rest_opt {
            if rest.contains("vmem") {
                memory_space = Some(TpuMemorySpace::Vmem);
            } else if rest.contains("smem") {
                memory_space = Some(TpuMemorySpace::Smem);
            } else if rest.contains("cmem") {
                memory_space = Some(TpuMemorySpace::Cmem);
            } else if rest.contains("semaphore_mem") {
                memory_space = Some(TpuMemorySpace::SemaphoreMem);
            } else if rest.contains("hbm") {
                memory_space = Some(TpuMemorySpace::Hbm);
            }
            if let Some(tiled_after) = rest.split_once("#tpu.tiled<").map(|(_, a)| a) {
                let tile_dims = tiled_after
                    .split(|c: char| !c.is_ascii_digit())
                    .filter(|s| !s.is_empty())
                    .map(|s| s.parse::<i64>().unwrap_or(1))
                    .collect();
                layout = Some(MemRefLayoutAttr::Tiled { tile_dims });
            } else if rest.contains("strided<") {
                layout = Some(MemRefLayoutAttr::Strided {
                    strides: vec![1],
                    offset: Some(0),
                });
            }
        }
        Ok(MlirType::MemRef(MemRefType {
            dims,
            element_type,
            layout,
            memory_space,
        }))
    }

    /// Parses a `vector<...>` [`MlirType`].
    pub(super) fn parse_vector_mlir_type(&mut self) -> LibTpuResult<MlirType> {
        let body = self.consume_balanced_angle_brackets();
        let scalable_each = body.contains('[');
        let (dims, _, dtype_str) = split_shaped_dims_and_dtype(&body)?;
        let element_type =
            parse_mlir_element_type(&dtype_str).ok_or_else(|| LibTpuError::InvalidShape {
                reason: format!("Unknown vector element type '{dtype_str}' in 'vector<{body}>'"),
            })?;
        let scalable_dims = vec![scalable_each; dims.len()];
        Ok(MlirType::Vector(VectorType {
            dims,
            scalable_dims,
            element_type,
        }))
    }

    /// Parses a `!quant.uniform<i8:f32, 0.05:10>` quantized type.
    pub(super) fn parse_quantized_type(&mut self) -> MlirType {
        let body = self.consume_balanced_angle_brackets();
        let (types_part, params_part) = body.split_once(',').unwrap_or((&body, "1.0:0"));
        let (st_str, ex_str) = types_part.split_once(':').unwrap_or(("i8", "f32"));
        let storage_type = parse_mlir_element_type(st_str.trim()).unwrap_or(ElementType::S8);
        let expressed_type = parse_mlir_element_type(ex_str.trim()).unwrap_or(ElementType::F32);
        let trimmed_params = params_part.trim();
        let (scale_str, zp_str) = trimmed_params
            .split_once(':')
            .unwrap_or((trimmed_params, "0"));
        let scale = scale_str.trim().parse::<f64>().unwrap_or(1.0);
        let zp = zp_str.trim().parse::<i64>().unwrap_or(0);
        MlirType::Quantized(QuantizedElementType {
            storage_type,
            expressed_type,
            scales: vec![scale],
            zero_points: vec![zp],
            quantized_dimension: None,
        })
    }

    /// Consumes a balanced `<...>` block from the token cursor and reconstructs its compact string representation.
    pub(super) fn consume_balanced_angle_brackets(&mut self) -> String {
        let _ = self.cursor.consume_punct('<');
        let mut depth = 1_i32;
        let mut out = String::new();
        while let Some(st) = self.cursor.next_token() {
            match &st.token {
                HloToken::Punct('<') => {
                    depth += 1;
                    out.push('<');
                }
                HloToken::Punct('>') => {
                    depth -= 1;
                    if depth == 0 {
                        return out;
                    }
                    out.push('>');
                }
                HloToken::Le => out.push_str("<="),
                HloToken::Arrow => out.push_str("->"),
                HloToken::DoubleColon => out.push_str("::"),
                HloToken::Ellipsis => out.push_str("..."),
                HloToken::Ident(s)
                | HloToken::Number(s)
                | HloToken::SsaValue(s)
                | HloToken::AttrAlias(s)
                | HloToken::TypeAlias(s)
                | HloToken::CaretId(s) => {
                    if !out.is_empty()
                        && out.as_bytes().last().is_some_and(u8::is_ascii_alphanumeric)
                    {
                        out.push(' ');
                    }
                    out.push_str(s);
                }
                HloToken::Symbol(s) => {
                    out.push('@');
                    out.push_str(s);
                }
                HloToken::StringLiteral(s) => {
                    out.push('"');
                    out.push_str(s);
                    out.push('"');
                }
                HloToken::Punct(c) => out.push(*c),
                HloToken::Ge | HloToken::EqEq | HloToken::NotEq | HloToken::HexBlob(_) => {
                    out.push(' ');
                }
            }
        }
        String::new()
    }

    /// Parses an attribute dictionary `{ key = value, flag_attr, ... }`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the dictionary contains malformed attributes.
    pub fn parse_attribute_dict(&mut self) -> LibTpuResult<BTreeMap<String, MlirAttribute>> {
        let _ = self.cursor.consume_punct('{');
        let mut dict = BTreeMap::new();
        while self.cursor.is_open('}') {
            let Some(key) = self
                .cursor
                .consume_any_ident_str()
                .or_else(|| self.cursor.consume_string_str())
            else {
                let span = self.cursor.current_span();
                return Err(LibTpuError::UnexpectedToken {
                    expected: String::from("attribute key"),
                    found: format!("{:?}", self.cursor.peek_token()),
                    line: span.line,
                    column: span.column,
                });
            };
            let val = if self.cursor.consume_punct('=') || self.cursor.consume_punct(':') {
                self.parse_attribute()?
            } else {
                // Unit attribute `{has_side_effect}` -> `Bool(true)`
                MlirAttribute::Bool(true)
            };
            dict.insert(key, val);
            let _ = self.cursor.consume_punct(',');
        }
        Ok(dict)
    }

    /// Parses a single [`MlirAttribute`] value.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the attribute syntax is malformed or references an undefined `#alias`.
    #[allow(clippy::too_many_lines, clippy::cognitive_complexity)]
    pub fn parse_attribute(&mut self) -> LibTpuResult<MlirAttribute> {
        let span = self.cursor.current_span();
        let Some(peek_tok) = self.cursor.peek_token().cloned() else {
            return Err(LibTpuError::UnexpectedEof {
                expected: String::from("attribute value"),
                line: span.line,
                column: span.column,
            });
        };

        match peek_tok {
            HloToken::StringLiteral(s) => {
                self.cursor.next_token();
                Ok(MlirAttribute::String(s))
            }
            HloToken::HexBlob(slab) => {
                self.cursor.next_token();
                if slab.len() >= crate::compiler::ast::ZERO_COPY_DENSE_SLAB_MIN_BYTES {
                    Ok(MlirAttribute::BorrowedDenseSlab {
                        slab,
                        tensor_type: None,
                    })
                } else {
                    Ok(MlirAttribute::DenseElements(DenseElementsAttr {
                        values_f64: ElementType::F32.unpack_to_f64_vec(&slab),
                        raw_bytes: Some(slab.to_vec()),
                        is_splat: false,
                        tensor_type: None,
                    }))
                }
            }
            HloToken::Symbol(sym) => {
                self.cursor.next_token();
                let mut chain = vec![sym];
                while self
                    .cursor
                    .consume_if(|t| *t == HloToken::DoubleColon)
                    .is_some()
                {
                    if let Some(sub_sym) = self.cursor.consume_symbol_str() {
                        chain.push(sub_sym);
                    }
                }
                Ok(MlirAttribute::SymbolRef(chain))
            }
            HloToken::Number(num_str) => {
                self.cursor.next_token();
                let opt_ty = if self.cursor.peek_token() == Some(&HloToken::Punct(':'))
                    && let Some(HloToken::Ident(ty_s)) = self.cursor.peek_n(1).cloned()
                    && !matches!(ty_s.as_str(), "tensor" | "memref" | "vector" | "tuple")
                    && self.cursor.peek_n(2) != Some(&HloToken::Punct('<'))
                {
                    self.cursor.next_token();
                    self.cursor.next_token();
                    parse_mlir_element_type(&ty_s)
                } else {
                    None
                };
                if let Some(hex_digits) = num_str
                    .strip_prefix("0x")
                    .or_else(|| num_str.strip_prefix("0X"))
                    && !num_str.contains(['.', 'p', 'P'])
                {
                    let val = i128::from_str_radix(hex_digits, 16).unwrap_or(0);
                    return Ok(MlirAttribute::Integer {
                        value: val,
                        ty: opt_ty,
                    });
                }
                if let Ok(val) = num_str.parse::<i128>() {
                    return Ok(MlirAttribute::Integer {
                        value: val,
                        ty: opt_ty,
                    });
                }
                let f_val = parse_float_literal(&num_str);
                Ok(MlirAttribute::Float {
                    value: f_val,
                    ty: opt_ty,
                })
            }
            HloToken::Punct('[') => {
                self.cursor.next_token();
                let mut items = Vec::new();
                while self.cursor.is_open(']') {
                    items.push(self.parse_attribute()?);
                    let _ = self.cursor.consume_punct(',');
                }
                Ok(MlirAttribute::Array(items))
            }
            HloToken::Punct('{') => {
                let dict = self.parse_attribute_dict()?;
                Ok(MlirAttribute::Dictionary(dict))
            }
            HloToken::AttrAlias(alias) => {
                self.cursor.next_token();
                self.parse_dialect_or_alias_attr(&alias, span)
            }
            HloToken::Ident(id) => match id.as_str() {
                "true" => {
                    self.cursor.next_token();
                    Ok(MlirAttribute::Bool(true))
                }
                "false" => {
                    self.cursor.next_token();
                    Ok(MlirAttribute::Bool(false))
                }
                "nan" | "inf" => {
                    self.cursor.next_token();
                    Ok(MlirAttribute::Float {
                        value: parse_float_literal(&id),
                        ty: None,
                    })
                }
                "array" => {
                    self.cursor.next_token();
                    Ok(self.parse_dense_array_attr())
                }
                "dense" => {
                    self.cursor.next_token();
                    Ok(self.parse_dense_elements_attr())
                }
                "dense_resource" => {
                    self.cursor.next_token();
                    let handle = self.consume_balanced_angle_brackets();
                    if self.cursor.consume_punct(':') {
                        let _ = self.parse_type();
                    }
                    Ok(MlirAttribute::DenseResource(handle))
                }
                "affine_map" => {
                    self.cursor.next_token();
                    let body = self.consume_balanced_angle_brackets();
                    Ok(MlirAttribute::AffineMap(AffineMapExpr {
                        dims: Vec::new(),
                        symbols: Vec::new(),
                        results: vec![body],
                    }))
                }
                "loc" => {
                    let loc = self.parse_location();
                    Ok(MlirAttribute::Location(loc))
                }
                "tensor" | "memref" | "vector" | "tuple" => {
                    let ty = self.parse_type()?;
                    Ok(MlirAttribute::Type(ty))
                }
                _ => {
                    self.cursor.next_token();
                    if let Some(dir) = ComparisonDirection::from_ident(&id) {
                        return Ok(MlirAttribute::ComparisonDirection(dir));
                    }
                    if let Some(ct) = ComparisonType::from_ident(&id) {
                        return Ok(MlirAttribute::ComparisonType(ct));
                    }
                    Ok(MlirAttribute::String(id))
                }
            },
            _ => {
                self.cursor.next_token();
                Ok(MlirAttribute::String(format!("{peek_tok:?}")))
            }
        }
    }

    /// Parses `array<i64: 1, 2, 3>` or `array<i1: true, false>`.
    fn parse_dense_array_attr(&mut self) -> MlirAttribute {
        let body = self.consume_balanced_angle_brackets();
        let (ty_part, vals_part) = body.split_once(':').unwrap_or(("i64", &body));
        if ty_part.trim() == "i1" {
            let bools = vals_part
                .split(',')
                .filter_map(|s| match s.trim() {
                    "true" | "1" => Some(true),
                    "false" | "0" => Some(false),
                    _ => None,
                })
                .collect();
            return MlirAttribute::DenseBoolArray(bools);
        }
        let ints = vals_part
            .split(',')
            .filter_map(|s| s.trim().parse::<i64>().ok())
            .collect();
        MlirAttribute::DenseI64Array(ints)
    }

    /// Parses `dense<...>` multi-dimensional array literals, splats, complex pairs, and hex strings `"0x..."`.
    fn parse_dense_elements_attr(&mut self) -> MlirAttribute {
        let _ = self.cursor.consume_punct('<');
        let mut raw_slab: Option<crate::compiler::ast::AlignedTensorSlab> = None;
        let mut values_f64 = Vec::new();
        let mut bracket_count = 0_usize;

        while self.cursor.is_open('>') {
            match self.cursor.next_token().map(|st| &st.token) {
                Some(HloToken::Punct('[')) => bracket_count += 1,
                Some(HloToken::HexBlob(slab)) => {
                    if slab.len() < crate::compiler::ast::ZERO_COPY_DENSE_SLAB_MIN_BYTES {
                        values_f64 = ElementType::F32.unpack_to_f64_vec(slab);
                    }
                    raw_slab = Some(slab.clone());
                }
                Some(HloToken::Number(s) | HloToken::Ident(s)) => {
                    values_f64.push(parse_float_literal(s));
                }
                _ => {}
            }
        }

        let tensor_type = if self.cursor.consume_punct(':')
            && let Ok(MlirType::RankedTensor(rt)) = self.parse_type()
        {
            Some(rt)
        } else {
            None
        };
        let is_splat = bracket_count == 0 && values_f64.len() == 1 && raw_slab.is_none();
        if let Some(slab) = raw_slab
            .as_ref()
            .filter(|s| s.len() >= crate::compiler::ast::ZERO_COPY_DENSE_SLAB_MIN_BYTES)
            .cloned()
        {
            return MlirAttribute::BorrowedDenseSlab { slab, tensor_type };
        }
        MlirAttribute::DenseElements(DenseElementsAttr {
            values_f64,
            raw_bytes: raw_slab.map(|s| s.to_vec()),
            is_splat,
            tensor_type,
        })
    }

    /// Parses a `#dialect<...>` or `#alias` attribute.
    ///
    /// # Arguments
    ///
    /// * `alias` - Dialect attribute prefix or alias identifier (e.g., `"#stablehlo.dot"`, `"#sdy.sharding"`).
    /// * `span` - Source [`TokenSpan`] of the `#alias` token.
    #[allow(clippy::too_many_lines)]
    fn parse_dialect_or_alias_attr(
        &mut self,
        alias: &str,
        span: TokenSpan,
    ) -> LibTpuResult<MlirAttribute> {
        if self.cursor.peek_token() != Some(&HloToken::Punct('<')) {
            if let Some(resolved) = self.attr_aliases.get(alias) {
                return Ok(resolved.clone());
            }
            if let Some(loc) = self.locations.get(alias) {
                return Ok(MlirAttribute::Location(loc.clone()));
            }
            return Err(LibTpuError::UndefinedAlias {
                alias: String::from(alias),
                line: span.line,
                column: span.column,
            });
        }

        if alias == "#sdy.sharding" {
            let sharding = self.parse_sdy_tensor_sharding();
            return Ok(MlirAttribute::SdyTensorSharding(sharding));
        }
        if alias == "#sdy.sharding_per_value" {
            let _ = self.cursor.consume_punct('<');
            let _ = self.cursor.consume_punct('[');
            let mut list = Vec::new();
            while self.cursor.is_open(']') {
                let _ = self.cursor.consume_attr_alias_spanned();
                list.push(self.parse_sdy_tensor_sharding());
                let _ = self.cursor.consume_punct(',');
            }
            let _ = self.cursor.consume_punct('>');
            return Ok(MlirAttribute::SdyTensorShardingPerValue(list));
        }
        if alias == "#sdy.mesh" {
            let mesh = self.parse_sdy_mesh_body();
            return Ok(MlirAttribute::SdyMesh(mesh));
        }

        let body = self.consume_balanced_angle_brackets();
        match alias {
            "#stablehlo.dot" | "#mhlo.dot" => {
                let dot = DotDimensionNumbersAttr {
                    lhs_batching_dimensions: extract_bracketed_usize_list(
                        &body,
                        "lhs_batching_dimensions",
                    ),
                    rhs_batching_dimensions: extract_bracketed_usize_list(
                        &body,
                        "rhs_batching_dimensions",
                    ),
                    lhs_contracting_dimensions: extract_bracketed_usize_list(
                        &body,
                        "lhs_contracting_dimensions",
                    ),
                    rhs_contracting_dimensions: extract_bracketed_usize_list(
                        &body,
                        "rhs_contracting_dimensions",
                    ),
                };
                Ok(MlirAttribute::DotDimensionNumbers(dot))
            }
            "#stablehlo.gather" | "#mhlo.gather" => {
                let gather = GatherDimensionNumbersAttr {
                    offset_dims: extract_bracketed_usize_list(&body, "offset_dims"),
                    collapsed_slice_dims: extract_bracketed_usize_list(
                        &body,
                        "collapsed_slice_dims",
                    ),
                    operand_batching_dims: extract_bracketed_usize_list(
                        &body,
                        "operand_batching_dims",
                    ),
                    start_indices_batching_dims: extract_bracketed_usize_list(
                        &body,
                        "start_indices_batching_dims",
                    ),
                    start_index_map: extract_bracketed_usize_list(&body, "start_index_map"),
                    index_vector_dim: extract_named_usize(&body, "index_vector_dim").unwrap_or(0),
                };
                Ok(MlirAttribute::GatherDimensionNumbers(gather))
            }
            "#stablehlo.scatter" | "#mhlo.scatter" => {
                let scatter = ScatterDimensionNumbersAttr {
                    update_window_dims: extract_bracketed_usize_list(&body, "update_window_dims"),
                    inserted_window_dims: extract_bracketed_usize_list(
                        &body,
                        "inserted_window_dims",
                    ),
                    input_batching_dims: extract_bracketed_usize_list(&body, "input_batching_dims"),
                    scatter_indices_batching_dims: extract_bracketed_usize_list(
                        &body,
                        "scatter_indices_batching_dims",
                    ),
                    scatter_dims_to_operand_dims: extract_bracketed_usize_list(
                        &body,
                        "scatter_dims_to_operand_dims",
                    ),
                    index_vector_dim: extract_named_usize(&body, "index_vector_dim").unwrap_or(0),
                };
                Ok(MlirAttribute::ScatterDimensionNumbers(scatter))
            }
            "#stablehlo.channel_handle" | "#mhlo.channel_handle" => {
                let handle = extract_named_usize(&body, "handle")
                    .and_then(|v| i64::try_from(v).ok())
                    .unwrap_or(0);
                let channel_type = extract_named_usize(&body, "type")
                    .and_then(|v| i64::try_from(v).ok())
                    .unwrap_or(0);
                Ok(MlirAttribute::ChannelHandle {
                    handle,
                    channel_type,
                })
            }
            "#stablehlo.precision" | "#mhlo.precision" | "#vhlo.precision_v1" => {
                let level = PrecisionLevel::from_ident(&body).unwrap_or(PrecisionLevel::Default);
                Ok(MlirAttribute::PrecisionConfig(vec![level]))
            }
            "#stablehlo" | "#mhlo" => {
                if let Some(dir_str) = body.strip_prefix("comparison_direction")
                    && let Some(dir) = ComparisonDirection::from_ident(dir_str)
                {
                    return Ok(MlirAttribute::ComparisonDirection(dir));
                }
                if let Some(ct_str) = body.strip_prefix("comparison_type")
                    && let Some(ct) = ComparisonType::from_ident(ct_str)
                {
                    return Ok(MlirAttribute::ComparisonType(ct));
                }
                if let Some(prec_str) = body.strip_prefix("precision") {
                    let level = match prec_str.trim().to_ascii_uppercase().as_str() {
                        "HIGH" => PrecisionLevel::High,
                        "HIGHEST" => PrecisionLevel::Highest,
                        _ => PrecisionLevel::Default,
                    };
                    return Ok(MlirAttribute::PrecisionConfig(vec![level]));
                }
                if let Some(fft_str) = body.strip_prefix("fft_type") {
                    let kind = match fft_str.trim().to_ascii_uppercase().as_str() {
                        "IFFT" => FftKind::Ifft,
                        "RFFT" => FftKind::Rfft,
                        "IRFFT" => FftKind::Irfft,
                        _ => FftKind::Fft,
                    };
                    return Ok(MlirAttribute::FftType(kind));
                }
                if let Some(rng_str) = body.strip_prefix("rng_algorithm") {
                    let alg = match rng_str.trim().to_ascii_uppercase().as_str() {
                        "THREE_FRY" => RngAlgorithmKind::ThreeFry,
                        "PHILOX" => RngAlgorithmKind::Philox,
                        _ => RngAlgorithmKind::Default,
                    };
                    return Ok(MlirAttribute::RngAlgorithm(alg));
                }
                if let Some(tr_str) = body.strip_prefix("transpose") {
                    let mode = match tr_str.trim().to_ascii_uppercase().as_str() {
                        "TRANSPOSE" => TransposeMode::Transpose,
                        "ADJOINT" => TransposeMode::Adjoint,
                        _ => TransposeMode::NoTranspose,
                    };
                    return Ok(MlirAttribute::TransposeKind(mode));
                }
                Ok(MlirAttribute::String(body))
            }
            "#tpu.dimension_semantics" => Ok(MlirAttribute::MosaicAttr(
                MosaicDialectAttr::DimensionSemantics(body),
            )),
            "#tpu.memory_space" => {
                let space = TpuMemorySpace::from_ident(&body).unwrap_or(TpuMemorySpace::Vmem);
                Ok(MlirAttribute::MosaicAttr(MosaicDialectAttr::MemorySpace(
                    space,
                )))
            }
            "#tpu.core_type" => Ok(MlirAttribute::MosaicAttr(MosaicDialectAttr::CoreType(body))),
            _ => Ok(MlirAttribute::String(format!("{alias}<{body}>"))),
        }
    }

    /// Parses `#sdy.sharding<@mesh, [{"x"}, {"y", ?}], replicated={"z"}, unreduced={"w"}>`.
    fn parse_sdy_tensor_sharding(&mut self) -> SdyTensorShardingAttr {
        let body = self.consume_balanced_angle_brackets();
        let (mesh_part, rest) = body.split_once(',').unwrap_or((&body, ""));
        let mut sharding = SdyTensorShardingAttr {
            mesh_name: String::from(mesh_part.trim().trim_start_matches('@')),
            dim_shardings: Vec::new(),
            replicated_axes: extract_braced_string_list(rest, "replicated"),
            unreduced_axes: extract_braced_string_list(rest, "unreduced"),
        };
        if let Some((dims_inner, _)) = rest
            .split_once('[')
            .and_then(|(_, after_open)| after_open.split_once(']'))
        {
            for seg in dims_inner.split('{').skip(1) {
                let (brace_inner, after_brace) = seg.split_once('}').unwrap_or((seg, ""));
                let mut dim_sh = SdyDimensionSharding::default();
                for clean in brace_inner
                    .split(',')
                    .map(|item| item.trim().trim_matches('"'))
                    .filter(|item| !item.is_empty())
                {
                    if clean == "?" {
                        dim_sh.is_open = true;
                    } else if let Some(p_str) = clean.strip_prefix('p')
                        && let Ok(prio) = p_str.parse::<i64>()
                    {
                        dim_sh.priority = Some(prio);
                    } else {
                        dim_sh.axes.push(String::from(clean));
                    }
                }
                if let Some(p_str) = after_brace.trim().strip_prefix('p') {
                    dim_sh.priority = p_str.trim_end_matches(',').parse::<i64>().ok();
                }
                sharding.dim_shardings.push(dim_sh);
            }
        }
        sharding
    }

    /// Parses an optional trailing `loc(...)` specification if the next token is `"loc"`.
    pub(super) fn parse_optional_location(&mut self) -> Option<MlirLocation> {
        if self.cursor.peek_token() == Some(&HloToken::Ident(String::from("loc"))) {
            Some(self.parse_location())
        } else {
            None
        }
    }

    /// Parses a `loc(...)` location specification (`loc(unknown)`, `loc(#loc0)`, `loc("file.py":10:4)`, `loc(callsite(...))`, `loc(fused[...])`).
    pub fn parse_location(&mut self) -> MlirLocation {
        let _ = self.cursor.next_token(); // "loc"
        let _ = self.cursor.consume_punct('(');
        let loc = self.parse_location_inner();
        let _ = self.cursor.consume_punct(')');
        loc
    }

    /// Parses the inner payload inside `loc(...)`.
    fn parse_location_inner(&mut self) -> MlirLocation {
        if self.cursor.consume_ident("unknown") {
            return MlirLocation::Unknown;
        }
        if self.cursor.consume_ident("callsite") {
            let _ = self.cursor.consume_punct('(');
            let inner_callee = self.parse_location_inner();
            let _ = self.cursor.consume_ident("at");
            let outer_caller = self.parse_location_inner();
            let _ = self.cursor.consume_punct(')');
            return MlirLocation::CallSite {
                callee: Box::new(inner_callee),
                caller: Box::new(outer_caller),
            };
        }
        if self.cursor.consume_ident("fused") {
            if self.cursor.peek_token() == Some(&HloToken::Punct('<')) {
                let _ = self.consume_balanced_angle_brackets();
            }
            let mut items = Vec::new();
            let _ = self.cursor.consume_punct('[');
            while self.cursor.is_open(']') {
                items.push(self.parse_location_inner());
                let _ = self.cursor.consume_punct(',');
            }
            return MlirLocation::Fused(items);
        }
        if let Some((alias, _)) = self.cursor.consume_attr_alias_spanned() {
            return MlirLocation::Alias(alias);
        }
        if let Some(file_or_name) = self.cursor.consume_string_str() {
            if self.cursor.consume_punct(':') {
                let line = self
                    .cursor
                    .consume_number_str()
                    .unwrap_or_default()
                    .parse::<usize>()
                    .unwrap_or(1);
                let _ = self.cursor.consume_punct(':');
                let column = self
                    .cursor
                    .consume_number_str()
                    .unwrap_or_default()
                    .parse::<usize>()
                    .unwrap_or(1);
                return MlirLocation::FileLineCol {
                    file: file_or_name,
                    line,
                    column,
                };
            }
            let child = if self.cursor.consume_punct('(') {
                let inner = self.parse_location_inner();
                let _ = self.cursor.consume_punct(')');
                Some(Box::new(inner))
            } else {
                None
            };
            return MlirLocation::Named {
                name: file_or_name,
                child,
            };
        }
        MlirLocation::Unknown
    }
}
