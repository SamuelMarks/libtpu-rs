//! Textual XLA HLO recursive-descent parser (`HloTextParser`), `HloModuleProto` converter,
//! and unified type-aware AST-to-`TpuInstructionBundle` lowerer.
#![allow(unused_imports)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

use super::ast::{
    AstFunction, AstModule, AstOpKind, AstOperation, AstRegion, ConvDimensionNumbersAttr,
    DialectKind, DimensionSize, DotDimensionNumbersAttr, HloComputationAst, HloInstructionAst,
    HloWindowSpec, MlirAttribute, MlirType, RankedTensorType,
};
use super::lexer::{HloLexer, HloToken, ParsedHloModule, SpannedToken, TokenSpan};
use super::opcode::{InstructionAttrs, TpuInstructionBundle, TpuOpCode};
use super::parser::{
    TokenCursor, classify_ast_operation, parse_float_literal, parse_mlir_element_type,
};
use crate::error::{LibTpuError, LibTpuResult};
use crate::proto::{
    ConvolutionDimensionNumbers, DotDimensionNumbers, HloComputationProto, HloInstructionProto,
    HloModuleProto, LayoutProto, PaddingConfig, PaddingConfigDimension, ReplicaGroup, ShapeProto,
    Window, WindowDimension,
};
use crate::types::{ElementType, MemoryLayout, Shape};
use std::collections::BTreeMap;

/// Recursive-descent parser for textual XLA HLO modules (`HloModule ... ENTRY %main { ... }`).
#[derive(Debug)]
pub struct HloTextParser<'a> {
    /// Underlying spanned token cursor.
    pub(super) cursor: TokenCursor<'a>,
}

impl<'a> HloTextParser<'a> {
    /// Creates a new [`HloTextParser`] over `tokens`.
    ///
    /// # Arguments
    ///
    /// * `tokens` - Lexed token stream from [`HloLexer::tokenize_spanned`].
    #[must_use]
    pub fn new(tokens: &'a [SpannedToken]) -> Self {
        Self {
            cursor: TokenCursor::new(tokens),
        }
    }

    /// Consumes the next token if it is an identifier, SSA value, symbol, or string literal,
    /// returning the string stripped of any leading `%`.
    pub(super) fn consume_hlo_name(&mut self) -> Option<String> {
        let out = match self.cursor.peek_token() {
            Some(
                HloToken::Ident(s)
                | HloToken::SsaValue(s)
                | HloToken::Symbol(s)
                | HloToken::StringLiteral(s),
            ) => String::from(s.trim_start_matches('%')),
            _ => return None,
        };
        self.cursor.next_token();
        Some(out)
    }

    /// Parses a complete textual XLA HLO module into an [`AstModule`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the `HloModule` header, computations, shapes, or instructions are malformed.
    pub fn parse_hlo_module(&mut self) -> LibTpuResult<AstModule> {
        let start_span = self.cursor.current_span();
        let mut module = AstModule {
            span: start_span,
            ..AstModule::default()
        };

        if self.cursor.consume_ident("HloModule") {
            module.name = self.consume_hlo_name();
            // Parse optional module-level attributes after `,`: `entry_computation_layout={...}`, `replica_count=2`, `num_partitions=4`, `allow_spmd_sharding_propagation_to_output={...}`
            while self.cursor.consume_punct(',') {
                if let Some(key) = self.cursor.consume_any_ident_str() {
                    let _ = self.cursor.consume_punct('=');
                    let attr_val = self.parse_hlo_header_attr_value();
                    module.attributes.insert(key, attr_val);
                }
            }
        }

        while !self.cursor.is_eof() {
            if self.is_at_computation_start() {
                let comp = self.parse_computation()?;
                module.hlo_computations.push(comp);
            } else {
                // Single bare HLO instruction without computation header
                let inst = self.parse_instruction()?;
                module.hlo_computations.push(HloComputationAst {
                    name: String::from("main"),
                    is_entry: true,
                    header_params: Vec::new(),
                    header_return_type: None,
                    instructions: vec![inst],
                    span: start_span,
                });
            }
        }

        // If no computation is explicitly marked `ENTRY`, mark the last computation as entry
        if !module.hlo_computations.iter().any(|c| c.is_entry)
            && let Some(last) = module.hlo_computations.last_mut()
        {
            last.is_entry = true;
        }

        Ok(module)
    }

    /// Parses a header attribute value in `HloModule name, key=val`.
    #[allow(clippy::too_many_lines)]
    pub(super) fn parse_hlo_header_attr_value(&mut self) -> MlirAttribute {
        if self.cursor.peek_token() == Some(&HloToken::Punct('{')) {
            return MlirAttribute::String(self.consume_balanced_braces_as_string());
        }
        if let Some(n) = self.cursor.consume_number_str() {
            return MlirAttribute::Integer {
                value: n.parse::<i128>().unwrap_or(0),
                ty: None,
            };
        }
        MlirAttribute::String(self.consume_hlo_name().unwrap_or_default())
    }

    /// Returns `true` if the cursor is at `[ENTRY] %comp_name (...) {` or `[ENTRY] %comp_name {`.
    fn is_at_computation_start(&self) -> bool {
        self.cursor.peek_token() == Some(&HloToken::Ident(String::from("ENTRY")))
            || matches!(
                (self.cursor.peek_token(), self.cursor.peek_n(1)),
                (
                    Some(HloToken::SsaValue(_) | HloToken::Ident(_)),
                    Some(HloToken::Punct('(' | '{'))
                )
            )
    }

    /// Parses a single [`HloComputationAst`] (`[ENTRY] %name (p0: f32[4]) -> f32[4] { ... }`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the computation header or instruction body is malformed.
    pub fn parse_computation(&mut self) -> LibTpuResult<HloComputationAst> {
        let span = self.cursor.current_span();
        let is_entry = self.cursor.consume_ident("ENTRY");
        let name = self
            .consume_hlo_name()
            .ok_or_else(|| LibTpuError::UnexpectedToken {
                expected: String::from("computation name"),
                found: format!("{:?}", self.cursor.peek_token()),
                line: span.line,
                column: span.column,
            })?;

        let mut header_params = Vec::new();
        if self.cursor.consume_punct('(') {
            while self.cursor.is_open(')') {
                let param_name = if self.cursor.peek_n(1) == Some(&HloToken::Punct(':')) {
                    let n = self.consume_hlo_name().unwrap_or_default();
                    let _ = self.cursor.consume_punct(':');
                    n
                } else {
                    format!("p{}", header_params.len())
                };
                let param_ty = self.parse_hlo_shape_type()?;
                header_params.push((param_name, param_ty));
                let _ = self.cursor.consume_punct(',');
            }
        }

        let header_return_type = if self.cursor.consume_if(|t| *t == HloToken::Arrow).is_some() {
            Some(self.parse_hlo_shape_type()?)
        } else {
            None
        };

        let _ = self.cursor.consume_punct('{');
        let mut instructions = Vec::new();
        while self.cursor.is_open('}') {
            instructions.push(self.parse_instruction()?);
        }

        Ok(HloComputationAst {
            name,
            is_entry,
            header_params,
            header_return_type,
            instructions,
            span,
        })
    }

    /// Parses a single XLA HLO [`HloInstructionAst`] (`[ROOT] %name = <Shape> <opcode>(<operands>), <attrs>`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the instruction name, `=`, shape, or opcode is malformed.
    #[allow(clippy::too_many_lines, clippy::cognitive_complexity)]
    pub fn parse_instruction(&mut self) -> LibTpuResult<HloInstructionAst> {
        let span = self.cursor.current_span();
        let is_root = self.cursor.consume_ident("ROOT");
        let name = self
            .consume_hlo_name()
            .ok_or_else(|| LibTpuError::UnexpectedToken {
                expected: String::from("HLO instruction name"),
                found: format!("{:?}", self.cursor.peek_token()),
                line: span.line,
                column: span.column,
            })?;

        let _ = self.cursor.consume_punct('=');
        let result_type = self.parse_hlo_shape_type()?;
        let opcode = self
            .consume_hlo_name()
            .ok_or_else(|| LibTpuError::UnexpectedToken {
                expected: format!("HLO opcode after shape for '{name}'"),
                found: format!("{:?}", self.cursor.peek_token()),
                line: span.line,
                column: span.column,
            })?;

        let mut operands = Vec::new();
        let mut parameter_index = None;
        let mut constant_values = Vec::new();

        let _ = self.cursor.consume_punct('(');
        if opcode == "parameter" {
            parameter_index = self
                .cursor
                .consume_number_str()
                .and_then(|s| s.parse::<usize>().ok());
            let _ = self.cursor.consume_punct(')');
        } else if opcode == "constant" {
            while self.cursor.is_open(')') {
                if let Some(n_str) = self.cursor.consume_number_str() {
                    constant_values.push(parse_float_literal(&n_str));
                } else {
                    self.cursor.next_token();
                }
            }
        } else {
            while self.cursor.is_open(')') {
                // Handle inline typed operand `f32[4] %arg0` or bare `%arg0` / `arg0`
                if self.is_at_hlo_inline_type() {
                    let _ = self.parse_hlo_shape_type()?;
                }
                if let Some(s) = self.consume_hlo_name() {
                    operands.push(s);
                } else {
                    self.cursor.next_token();
                }
                let _ = self.cursor.consume_punct(',');
            }
        }

        let mut tuple_index = None;
        let mut called_computations = BTreeMap::new();
        let mut window = None;
        let mut conv_dim_labels = None;
        let mut dot_dims = DotDimensionNumbersAttr::default();
        let mut dimensions = Vec::new();
        let mut slice_bounds = Vec::new();
        let mut padding_config = Vec::new();
        let mut sharding = None;
        let mut custom_call_target = None;
        let mut backend_config = None;
        let mut channel_id = None;
        let mut replica_groups = Vec::new();
        let mut control_predecessors = Vec::new();
        let mut extra_attrs = BTreeMap::new();

        if !constant_values.is_empty() {
            extra_attrs.insert(
                String::from("constant_values"),
                MlirAttribute::DenseElements(DenseElementsAttr {
                    values_f64: constant_values,
                    raw_bytes: None,
                    is_splat: false,
                    tensor_type: None,
                }),
            );
        }

        // Parse trailing `, key=value` attributes
        while self.cursor.consume_punct(',') {
            let Some(key) = self.consume_hlo_name() else {
                break;
            };
            let _ = self.cursor.consume_punct('=');
            match key.as_str() {
                "index" | "iota_dimension" => {
                    let idx = self
                        .cursor
                        .consume_number_str()
                        .and_then(|s| s.parse::<usize>().ok())
                        .unwrap_or(0);
                    if key == "index" {
                        tuple_index = Some(idx);
                    }
                    extra_attrs.insert(
                        key,
                        MlirAttribute::Integer {
                            value: i128::try_from(idx).unwrap_or(0),
                            ty: None,
                        },
                    );
                }
                "to_apply"
                | "calls"
                | "condition"
                | "body"
                | "scatter_computation"
                | "true_computation"
                | "false_computation"
                | "select"
                | "scatter" => {
                    called_computations.insert(key, self.consume_hlo_name().unwrap_or_default());
                }
                "dimensions" => {
                    dimensions = self.parse_hlo_brace_usize_list();
                }
                "lhs_contracting_dims" => {
                    dot_dims.lhs_contracting_dimensions = self.parse_hlo_brace_usize_list();
                }
                "rhs_contracting_dims" => {
                    dot_dims.rhs_contracting_dimensions = self.parse_hlo_brace_usize_list();
                }
                "lhs_batch_dims" => {
                    dot_dims.lhs_batching_dimensions = self.parse_hlo_brace_usize_list();
                }
                "rhs_batch_dims" => {
                    dot_dims.rhs_batching_dimensions = self.parse_hlo_brace_usize_list();
                }
                "window" => {
                    window = Some(self.parse_hlo_window_spec());
                }
                "dim_labels" => {
                    conv_dim_labels = Some(self.parse_hlo_conv_dim_labels());
                }
                "slice" => {
                    slice_bounds = self.parse_hlo_slice_bounds();
                }
                "padding" => {
                    padding_config = self.parse_hlo_padding_config();
                }
                "sharding" => {
                    sharding = Some(self.consume_balanced_braces_as_string());
                    while matches!(self.cursor.peek_token(), Some(HloToken::Number(_))) {
                        self.cursor.next_token();
                        let _ = self.cursor.consume_punct(',');
                    }
                }
                "custom_call_target" => {
                    custom_call_target = self.consume_hlo_name();
                }
                "backend_config" => {
                    backend_config = if self.cursor.peek_token() == Some(&HloToken::Punct('{')) {
                        Some(self.consume_balanced_braces_as_string())
                    } else {
                        self.consume_hlo_name()
                    };
                }
                "channel_id" => {
                    channel_id = self
                        .cursor
                        .consume_number_str()
                        .and_then(|s| s.parse::<i64>().ok());
                }
                "replica_groups" => {
                    replica_groups = self.parse_hlo_replica_groups();
                }
                "control-predecessors" => {
                    control_predecessors = self
                        .consume_balanced_braces_as_string()
                        .split(',')
                        .map(|s| s.trim().trim_start_matches('%'))
                        .filter(|s| !s.is_empty())
                        .map(String::from)
                        .collect();
                }
                "direction" => {
                    let dir_str = self.consume_hlo_name().unwrap_or_default();
                    extra_attrs.insert(
                        String::from("comparison_direction"),
                        MlirAttribute::String(dir_str),
                    );
                }
                other_key => {
                    let val = if self.cursor.peek_token() == Some(&HloToken::Punct('{')) {
                        MlirAttribute::String(self.consume_balanced_braces_as_string())
                    } else if let Some(n_str) = self.cursor.consume_number_str() {
                        MlirAttribute::Integer {
                            value: n_str.parse::<i128>().unwrap_or(0),
                            ty: None,
                        }
                    } else {
                        MlirAttribute::String(self.consume_hlo_name().unwrap_or_default())
                    };
                    extra_attrs.insert(String::from(other_key), val);
                }
            }
        }

        if let Some(p_idx) = parameter_index {
            extra_attrs.insert(
                String::from("parameter_number"),
                MlirAttribute::Integer {
                    value: i128::try_from(p_idx).unwrap_or(0),
                    ty: None,
                },
            );
        }
        if let Some(t_idx) = tuple_index {
            extra_attrs.insert(
                String::from("index"),
                MlirAttribute::Integer {
                    value: i128::try_from(t_idx).unwrap_or(0),
                    ty: None,
                },
            );
        }

        let elem_type = result_type.element_type();
        let op_kind =
            classify_ast_operation(DialectKind::XlaHlo, &opcode, elem_type, &extra_attrs, &[]);

        Ok(HloInstructionAst {
            name,
            is_root,
            result_type,
            opcode,
            op_kind,
            operands,
            parameter_index,
            tuple_index,
            called_computations,
            window,
            conv_dim_labels,
            dot_dims,
            dimensions,
            slice_bounds,
            padding_config,
            sharding,
            custom_call_target,
            backend_config,
            channel_id,
            replica_groups,
            control_predecessors,
            extra_attrs,
            span,
        })
    }

    /// Returns `true` if the cursor is positioned at the start of the next HLO instruction (`[ROOT] %inst = ...`).
    fn is_at_hlo_instruction_start(&self) -> bool {
        self.cursor.peek_token() == Some(&HloToken::Ident(String::from("ROOT")))
            || (matches!(self.cursor.peek_token(), Some(HloToken::SsaValue(_)))
                && self.cursor.peek_n(1) == Some(&HloToken::Punct('=')))
    }

    /// Returns `true` if the cursor is positioned at an inline HLO operand type like `f32[4] %arg0`.
    fn is_at_hlo_inline_type(&self) -> bool {
        self.cursor.peek_n(1) == Some(&HloToken::Punct('['))
    }

    /// Parses an XLA HLO shape (`f32[128,256]{1,0:T(8,128)S(1)}`, `f32[<=8, ?]`, `token[]`, or nested tuple `(f32[4], (s32[2], pred[]))`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the dtype or shape bracket syntax is invalid.
    pub fn parse_hlo_shape_type(&mut self) -> LibTpuResult<MlirType> {
        if self.cursor.consume_punct('(') {
            let mut elems = Vec::new();
            while self.cursor.is_open(')') {
                elems.push(self.parse_hlo_shape_type()?);
                let _ = self.cursor.consume_punct(',');
            }
            return Ok(MlirType::Tuple(elems));
        }

        let (dtype_str, span) = self.cursor.expect_ident()?;
        if dtype_str == "token" {
            let _ = self.cursor.consume_punct('[');
            let _ = self.cursor.consume_punct(']');
            return Ok(MlirType::Token);
        }

        let element_type =
            parse_mlir_element_type(&dtype_str).ok_or_else(|| LibTpuError::InvalidShape {
                reason: format!(
                    "Unknown XLA HLO element type '{dtype_str}' at line {}, column {}",
                    span.line, span.column
                ),
            })?;

        let mut dims = Vec::new();
        let _ = self.cursor.consume_punct('[');
        while self.cursor.is_open(']') {
            if self.cursor.consume_punct('?') {
                dims.push(DimensionSize::Dynamic);
            } else if self.cursor.consume_if(|t| *t == HloToken::Le).is_some() {
                let bound = self
                    .cursor
                    .consume_number_str()
                    .and_then(|s| s.parse::<i64>().ok())
                    .unwrap_or(1);
                dims.push(DimensionSize::Bounded(bound));
            } else if let Some(n_str) = self.cursor.consume_number_str() {
                dims.push(DimensionSize::Static(n_str.parse::<i64>().unwrap_or(1)));
            } else {
                self.cursor.next_token();
            }
            let _ = self.cursor.consume_punct(',');
        }

        let layout = if self.cursor.peek_token() == Some(&HloToken::Punct('{'))
            && self.is_next_brace_physical_layout()
        {
            Some(self.parse_hlo_physical_layout(dims.len()))
        } else {
            None
        };

        Ok(MlirType::RankedTensor(RankedTensorType {
            dims,
            element_type,
            encoding: None,
            layout,
        }))
    }

    /// Returns `true` if the next `{` begins a physical layout `{1,0...}` or `{:T(...)...}` rather than a computation body `{ %inst = ... }`.
    fn is_next_brace_physical_layout(&self) -> bool {
        matches!(
            self.cursor.peek_n(1),
            Some(HloToken::Number(_) | HloToken::Punct(':'))
        )
    }

    /// Parses an XLA HLO physical layout suffix `{1,0:T(8,128)(2,1)S(1)}`.
    ///
    /// # Arguments
    ///
    /// * `rank` - Tensor rank for default minor-to-major ordering fallback.
    fn parse_hlo_physical_layout(&mut self, rank: usize) -> MemoryLayout {
        let raw = self.consume_balanced_braces_as_string();
        let (order_part, tiles_part) = raw.split_once(':').unwrap_or((&raw, ""));
        let mut minor_to_major: Vec<i64> = order_part
            .split(',')
            .filter_map(|s| s.trim().parse::<i64>().ok())
            .collect();
        let mut tile_dims = Vec::new();
        let mut tile_dim_sizes = Vec::new();
        if let Some((_, after_t)) = tiles_part.split_once('T') {
            let t_section = after_t.split('S').next().unwrap_or(after_t);
            for group in t_section.split('(').skip(1) {
                let inside = group.split(')').next().unwrap_or(group);
                let dims: Vec<i64> = inside
                    .split(',')
                    .filter_map(|d| d.trim().parse::<i64>().ok())
                    .collect();
                tile_dim_sizes.push(dims.len());
                tile_dims.extend(dims);
            }
        }
        if minor_to_major.is_empty() {
            minor_to_major = (0..rank)
                .rev()
                .map(|idx| i64::try_from(idx).unwrap_or(0))
                .collect();
        }
        if tile_dims.is_empty() && rank >= 2 {
            tile_dims = vec![8, 128];
            tile_dim_sizes = vec![2];
        }
        MemoryLayout::Tiled {
            minor_to_major,
            tile_dims,
            tile_dim_sizes,
        }
    }

    /// Parses `{0, 1, 2}` into a `Vec<usize>`.
    fn parse_hlo_brace_usize_list(&mut self) -> Vec<usize> {
        self.consume_balanced_braces_as_string()
            .split(',')
            .filter_map(|s| s.trim().parse::<usize>().ok())
            .collect()
    }

    /// Parses `window={size=3x3 stride=1x1 pad=1_1x1_1 lhs_dilate=1x1 rhs_dilate=1x1}`.
    fn parse_hlo_window_spec(&mut self) -> HloWindowSpec {
        let raw = self.consume_balanced_braces_as_string();
        let mut spec = HloWindowSpec::default();
        for (k, v) in raw.split_whitespace().filter_map(|p| p.split_once('=')) {
            match k {
                "size" => {
                    spec.size = v
                        .split('x')
                        .filter_map(|s| s.parse::<usize>().ok())
                        .collect();
                }
                "stride" => {
                    spec.stride = v
                        .split('x')
                        .filter_map(|s| s.parse::<usize>().ok())
                        .collect();
                }
                "pad" => {
                    for (lo, hi) in v.split('x').filter_map(|d| d.split_once('_')) {
                        spec.pad_low.push(lo.parse::<usize>().unwrap_or(0));
                        spec.pad_high.push(hi.parse::<usize>().unwrap_or(0));
                    }
                }
                "lhs_dilate" => {
                    spec.lhs_dilate = v
                        .split('x')
                        .filter_map(|s| s.parse::<usize>().ok())
                        .collect();
                }
                _ => {
                    spec.rhs_dilate = v
                        .split('x')
                        .filter_map(|s| s.parse::<usize>().ok())
                        .collect();
                }
            }
        }
        spec
    }

    /// Parses `dim_labels=b01f_01io->b01f`.
    fn parse_hlo_conv_dim_labels(&mut self) -> ConvDimensionNumbersAttr {
        let label_str = self.consume_unquoted_attr_token_run();
        let mut attr = ConvDimensionNumbersAttr::default();
        let (lhs_rhs, out_part) = label_str.split_once("->").unwrap_or((&label_str, ""));
        let (in_part, kern_part) = lhs_rhs.split_once('_').unwrap_or((lhs_rhs, ""));
        for (idx, ch) in in_part.chars().enumerate() {
            match ch {
                'b' => attr.input_batch_dimension = idx,
                'f' => attr.input_feature_dimension = idx,
                _ => attr.input_spatial_dimensions.push(idx),
            }
        }
        for (idx, ch) in kern_part.chars().enumerate() {
            match ch {
                'i' => attr.kernel_input_feature_dimension = idx,
                'o' => attr.kernel_output_feature_dimension = idx,
                _ => attr.kernel_spatial_dimensions.push(idx),
            }
        }
        for (idx, ch) in out_part.chars().enumerate() {
            match ch {
                'b' => attr.output_batch_dimension = idx,
                'f' => attr.output_feature_dimension = idx,
                _ => attr.output_spatial_dimensions.push(idx),
            }
        }
        attr
    }

    /// Parses `slice={[0:2:1], [1:4:2]}` into `(start, limit, stride)` tuples.
    fn parse_hlo_slice_bounds(&mut self) -> Vec<(usize, usize, usize)> {
        let raw = self.consume_balanced_braces_as_string();
        let mut bounds = Vec::new();
        for seg in raw.split('[').skip(1) {
            let inner = seg.split(']').next().unwrap_or(seg);
            let nums: Vec<usize> = inner
                .split(':')
                .filter_map(|s| s.trim().parse::<usize>().ok())
                .collect();
            let start = nums.first().copied().unwrap_or(0);
            let limit = nums.get(1).copied().unwrap_or(start + 1);
            let stride = nums.get(2).copied().unwrap_or(1).max(1);
            bounds.push((start, limit, stride));
        }
        bounds
    }

    /// Parses `padding=1_1_0x2_2_0` into `(low, high, interior)` tuples.
    fn parse_hlo_padding_config(&mut self) -> Vec<(usize, usize, usize)> {
        let raw = self.consume_unquoted_attr_token_run();
        let mut out = Vec::new();
        for dim_str in raw.split('x') {
            let parts: Vec<usize> = dim_str
                .split('_')
                .filter_map(|p| p.parse::<usize>().ok())
                .collect();
            out.push((
                parts.first().copied().unwrap_or(0),
                parts.get(1).copied().unwrap_or(0),
                parts.get(2).copied().unwrap_or(0),
            ));
        }
        out
    }

    /// Consumes an unquoted attribute token run (such as `b01f_01io->b01f` or `1_1_0x1_1_0`) up to `,`, `}`, or the next instruction.
    fn consume_unquoted_attr_token_run(&mut self) -> String {
        let mut raw = String::new();
        while !self.is_at_hlo_instruction_start() {
            match self.cursor.peek_token() {
                Some(HloToken::Ident(s) | HloToken::Number(s)) => raw.push_str(s),
                Some(HloToken::Arrow) => raw.push_str("->"),
                _ => break,
            }
            self.cursor.next_token();
        }
        raw
    }

    /// Parses `replica_groups={{0,1},{2,3}}`.
    fn parse_hlo_replica_groups(&mut self) -> Vec<Vec<usize>> {
        let raw = self.consume_balanced_braces_as_string();
        raw.split('{')
            .filter(|seg| !seg.trim().is_empty())
            .map(|seg| {
                seg.split('}')
                    .next()
                    .unwrap_or(seg)
                    .split(',')
                    .filter_map(|s| s.trim().parse::<usize>().ok())
                    .collect()
            })
            .collect()
    }

    /// Consumes a balanced `{ ... }` block and returns its compact string content.
    fn consume_balanced_braces_as_string(&mut self) -> String {
        let _ = self.cursor.consume_punct('{');
        let mut depth = 1_i32;
        let mut out = String::new();
        while let Some(st) = self.cursor.next_token() {
            match &st.token {
                HloToken::Punct('{') => {
                    depth += 1;
                    out.push('{');
                }
                HloToken::Punct('}') => {
                    depth -= 1;
                    if depth == 0 {
                        return out;
                    }
                    out.push('}');
                }
                HloToken::Ident(s) | HloToken::Number(s) | HloToken::SsaValue(s) => {
                    let prev_alpha = out.as_bytes().last().is_some_and(u8::is_ascii_alphanumeric);
                    let cur_alpha = s.as_bytes().first().is_some_and(u8::is_ascii_alphanumeric);
                    let is_dim_sep = out.as_bytes().last().is_some_and(u8::is_ascii_digit)
                        && s.starts_with('x')
                        && s.as_bytes().get(1).is_some_and(u8::is_ascii_digit);
                    if prev_alpha && cur_alpha && !is_dim_sep {
                        out.push(' ');
                    }
                    out.push_str(s);
                }
                HloToken::StringLiteral(s) => {
                    out.push('"');
                    out.push_str(s);
                    out.push('"');
                }
                HloToken::Punct(c) => out.push(*c),
                HloToken::Arrow => out.push_str("->"),
                _ => {}
            }
        }
        out
    }
}

/// Bidirectional `AstModule` <-> `HloModuleProto` textual HLO AST conversion.
///
mod ast_proto_converter;
pub use self::ast_proto_converter::*;
/// Type-aware MLIR function, region, and single-op lowerer into `TpuInstructionBundle`s.
///
mod region_op_lowerer;
pub use self::region_op_lowerer::*;
/// `InstructionAttrs` extraction, sort comparator detection, HLO lowering, and AST verifier.
///
mod shape_sharding_attrs;
pub use self::shape_sharding_attrs::*;

/// Unit tests for canonical sort comparator detection, Shardy shapes, and constant slabs.
///
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod sort_comparator_tests;
