//! True recursive-descent grammar parser (`TokenCursor`, `MlirModuleParser`) for textual MLIR
//!
//! (`stablehlo`, `vhlo`, `mhlo`, `chlo`, `sdy`, `tpu` Mosaic, `func`, `arith`, `scf`, `vector`, `memref`).
#![allow(unused_imports)]

use super::ast::{
    AffineMapExpr, AstBlock, AstBlockArg, AstFunction, AstFunctionType, AstModule, AstOpKind,
    AstOpResult, AstOperand, AstOperation, AstRegion, AstResultType, ComparisonDirection,
    ComparisonType, DenseElementsAttr, DialectKind, DimensionSize, DotDimensionNumbersAttr,
    FftKind, GatherDimensionNumbersAttr, MemRefLayoutAttr, MemRefType, MlirAttribute, MlirLocation,
    MlirType, MosaicDialectAttr, PrecisionLevel, QuantizedElementType, RankedTensorType,
    RngAlgorithmKind, ScatterDimensionNumbersAttr, SdyDimensionSharding, SdyMeshAttr,
    SdyTensorShardingAttr, TensorEncodingAttr, TpuMemorySpace, TpuSemaphoreKind, TransposeMode,
    VectorType, Visibility,
};
use super::lexer::{HloLexer, HloToken, SpannedToken, TokenSpan};
use super::mlir_bytecode::MlirBytecodeHeader;
use super::opcode::TpuOpCode;
use crate::error::{LibTpuError, LibTpuResult};
use crate::types::ElementType;
use std::collections::BTreeMap;

/// Zero-copy cursor over a slice of [`SpannedToken`]s supporting `k`-token lookahead and structured diagnostics.
#[derive(Debug, Clone)]
pub struct TokenCursor<'a> {
    /// Underlying token slice.
    pub(super) tokens: &'a [SpannedToken],
    /// Current cursor index within `tokens`.
    pub(super) pos: usize,
    /// Span of the last token in `tokens` (used for EOF diagnostics).
    pub(super) eof_span: TokenSpan,
}

impl<'a> TokenCursor<'a> {
    /// Creates a new [`TokenCursor`] over `tokens`.
    ///
    /// # Arguments
    ///
    /// * `tokens` - Slice of spanned tokens produced by [`HloLexer::tokenize_spanned`].
    #[must_use]
    pub fn new(tokens: &'a [SpannedToken]) -> Self {
        let eof_span = tokens
            .last()
            .map_or(TokenSpan::new(1, 1, 0, 1, 1, 0), |st| {
                TokenSpan::new(
                    st.span.end_line,
                    st.span.end_column,
                    st.span.offset + st.span.length,
                    st.span.end_line,
                    st.span.end_column,
                    0,
                )
            });
        Self {
            tokens,
            pos: 0,
            eof_span,
        }
    }

    /// Returns `true` if all tokens have been consumed.
    #[must_use]
    pub const fn is_eof(&self) -> bool {
        self.pos >= self.tokens.len()
    }

    /// Returns the current cursor index.
    #[must_use]
    pub const fn position(&self) -> usize {
        self.pos
    }

    /// Resets the cursor position to a previously saved index.
    ///
    /// # Arguments
    ///
    /// * `saved` - Saved position from [`Self::position`].
    pub const fn restore(&mut self, saved: usize) {
        self.pos = saved;
    }

    /// Returns the [`TokenSpan`] of the next unconsumed token, or the EOF span if at the end.
    #[must_use]
    pub fn current_span(&self) -> TokenSpan {
        self.tokens
            .get(self.pos)
            .map_or(self.eof_span, |st| st.span)
    }

    /// Peeks at the next [`SpannedToken`] without advancing the cursor.
    #[must_use]
    pub fn peek(&self) -> Option<&'a SpannedToken> {
        self.tokens.get(self.pos)
    }

    /// Peeks at the next [`HloToken`] without advancing the cursor.
    #[must_use]
    pub fn peek_token(&self) -> Option<&'a HloToken> {
        self.tokens.get(self.pos).map(|st| &st.token)
    }

    /// Peeks `k` tokens ahead (`0` is equivalent to [`Self::peek_token`]).
    ///
    /// # Arguments
    ///
    /// * `k` - Lookahead offset.
    #[must_use]
    pub fn peek_n(&self, k: usize) -> Option<&'a HloToken> {
        self.tokens.get(self.pos + k).map(|st| &st.token)
    }

    /// Advances the cursor and returns the consumed [`SpannedToken`].
    pub fn next_token(&mut self) -> Option<&'a SpannedToken> {
        let tok = self.tokens.get(self.pos)?;
        self.pos += 1;
        Some(tok)
    }

    /// Consumes the next token if `predicate` returns `true`.
    ///
    /// # Arguments
    ///
    /// * `predicate` - Closure inspecting the next [`HloToken`].
    pub fn consume_if<F>(&mut self, predicate: F) -> Option<&'a SpannedToken>
    where
        F: FnOnce(&HloToken) -> bool,
    {
        let st = self.tokens.get(self.pos)?;
        if predicate(&st.token) {
            self.pos += 1;
            Some(st)
        } else {
            None
        }
    }

    /// Consumes the next token if it is `HloToken::Punct(ch)`.
    ///
    /// # Arguments
    ///
    /// * `ch` - Punctuation character to match.
    pub fn consume_punct(&mut self, ch: char) -> bool {
        self.consume_if(|t| *t == HloToken::Punct(ch)).is_some()
    }

    /// Consumes the next token if it is `HloToken::Ident(kw)`.
    ///
    /// # Arguments
    ///
    /// * `kw` - Identifier string to match.
    pub fn consume_ident(&mut self, kw: &str) -> bool {
        self.consume_if(|t| matches!(t, HloToken::Ident(s) if s == kw))
            .is_some()
    }

    /// Returns `true` if the cursor has not reached EOF and the next token is not `HloToken::Punct(close_punct)`
    /// (consuming `close_punct` when encountered).
    ///
    /// # Arguments
    ///
    /// * `close_punct` - Closing delimiter character (`')'`, `']'`, `'}'`, `'>'`).
    pub fn is_open(&mut self, close_punct: char) -> bool {
        !(self.is_eof() || self.consume_punct(close_punct))
    }

    /// Consumes the next token if it is [`HloToken::Symbol`] and returns the symbol string.
    pub fn consume_symbol_str(&mut self) -> Option<String> {
        let tok = self.tokens.get(self.pos)?;
        if let HloToken::Symbol(s) = &tok.token {
            self.pos += 1;
            Some(s.clone())
        } else {
            None
        }
    }

    /// Consumes the next token if it is [`HloToken::SsaValue`] and returns `(name, span)`.
    pub fn consume_ssa_spanned(&mut self) -> Option<(String, TokenSpan)> {
        let tok = self.tokens.get(self.pos)?;
        if let HloToken::SsaValue(s) = &tok.token {
            self.pos += 1;
            Some((s.clone(), tok.span))
        } else {
            None
        }
    }

    /// Consumes the next token if it is [`HloToken::CaretId`] and returns `(caret_id, span)`.
    pub fn consume_caret_spanned(&mut self) -> Option<(String, TokenSpan)> {
        let tok = self.tokens.get(self.pos)?;
        if let HloToken::CaretId(s) = &tok.token {
            self.pos += 1;
            Some((s.clone(), tok.span))
        } else {
            None
        }
    }

    /// Consumes the next token if it is [`HloToken::AttrAlias`] and returns `(alias, span)`.
    pub fn consume_attr_alias_spanned(&mut self) -> Option<(String, TokenSpan)> {
        let tok = self.tokens.get(self.pos)?;
        if let HloToken::AttrAlias(s) = &tok.token {
            self.pos += 1;
            Some((s.clone(), tok.span))
        } else {
            None
        }
    }

    /// Consumes the next token if it is [`HloToken::TypeAlias`] and returns `(alias, span)`.
    pub fn consume_type_alias_spanned(&mut self) -> Option<(String, TokenSpan)> {
        let tok = self.tokens.get(self.pos)?;
        if let HloToken::TypeAlias(s) = &tok.token {
            self.pos += 1;
            Some((s.clone(), tok.span))
        } else {
            None
        }
    }

    /// Consumes the next token if it is [`HloToken::StringLiteral`] and returns the string content.
    pub fn consume_string_str(&mut self) -> Option<String> {
        let tok = self.tokens.get(self.pos)?;
        if let HloToken::StringLiteral(s) = &tok.token {
            self.pos += 1;
            Some(s.clone())
        } else {
            None
        }
    }

    /// Consumes the next token if it is [`HloToken::Number`] and returns the numeric string.
    pub fn consume_number_str(&mut self) -> Option<String> {
        let tok = self.tokens.get(self.pos)?;
        if let HloToken::Number(s) = &tok.token {
            self.pos += 1;
            Some(s.clone())
        } else {
            None
        }
    }

    /// Consumes the next token if it is [`HloToken::Ident`] and returns the identifier string.
    pub fn consume_any_ident_str(&mut self) -> Option<String> {
        let tok = self.tokens.get(self.pos)?;
        if let HloToken::Ident(s) = &tok.token {
            self.pos += 1;
            Some(s.clone())
        } else {
            None
        }
    }

    /// Expects and consumes a specific punctuation character `ch`.
    ///
    /// # Arguments
    ///
    /// * `ch` - Expected punctuation character.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::UnexpectedEof`] or [`LibTpuError::UnexpectedToken`] on mismatch.
    pub fn expect_punct(&mut self, ch: char) -> LibTpuResult<TokenSpan> {
        let span = self.current_span();
        let Some(st) = self.next_token() else {
            return Err(LibTpuError::UnexpectedEof {
                expected: format!("'{ch}'"),
                line: span.line,
                column: span.column,
            });
        };
        if st.token == HloToken::Punct(ch) {
            Ok(st.span)
        } else {
            Err(LibTpuError::UnexpectedToken {
                expected: format!("'{ch}'"),
                found: format!("{:?}", st.token),
                line: st.span.line,
                column: st.span.column,
            })
        }
    }

    /// Expects and consumes any [`HloToken::Ident`] token.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::UnexpectedEof`] or [`LibTpuError::UnexpectedToken`] if the next token is not an identifier.
    pub fn expect_ident(&mut self) -> LibTpuResult<(String, TokenSpan)> {
        let span = self.current_span();
        let Some(st) = self.next_token() else {
            return Err(LibTpuError::UnexpectedEof {
                expected: String::from("identifier"),
                line: span.line,
                column: span.column,
            });
        };
        match &st.token {
            HloToken::Ident(id) => Ok((id.clone(), st.span)),
            other => Err(LibTpuError::UnexpectedToken {
                expected: String::from("identifier"),
                found: format!("{other:?}"),
                line: st.span.line,
                column: st.span.column,
            }),
        }
    }

    /// Expects and consumes any [`HloToken::SsaValue`] token.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::UnexpectedEof`] or [`LibTpuError::UnexpectedToken`] if the next token is not an SSA value.
    pub fn expect_ssa(&mut self) -> LibTpuResult<(String, TokenSpan)> {
        let span = self.current_span();
        let Some(st) = self.next_token() else {
            return Err(LibTpuError::UnexpectedEof {
                expected: String::from("SSA value (%...)"),
                line: span.line,
                column: span.column,
            });
        };
        match &st.token {
            HloToken::SsaValue(ssa) => Ok((ssa.clone(), st.span)),
            other => Err(LibTpuError::UnexpectedToken {
                expected: String::from("SSA value (%...)"),
                found: format!("{other:?}"),
                line: st.span.line,
                column: st.span.column,
            }),
        }
    }

    /// Expects and consumes any [`HloToken::Symbol`] token.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::UnexpectedEof`] or [`LibTpuError::UnexpectedToken`] if the next token is not a `@symbol`.
    pub fn expect_symbol(&mut self) -> LibTpuResult<(String, TokenSpan)> {
        let span = self.current_span();
        let Some(st) = self.next_token() else {
            return Err(LibTpuError::UnexpectedEof {
                expected: String::from("symbol (@...)"),
                line: span.line,
                column: span.column,
            });
        };
        match &st.token {
            HloToken::Symbol(sym) => Ok((sym.clone(), st.span)),
            other => Err(LibTpuError::UnexpectedToken {
                expected: String::from("symbol (@...)"),
                found: format!("{other:?}"),
                line: st.span.line,
                column: st.span.column,
            }),
        }
    }
}

/// Element-type parser, tensor dimension splitter, and `classify_ast_operation`.
///
mod op_classifier;
pub use self::op_classifier::*;
/// `MlirModuleParser` recursive-descent module, mesh, function, region, and operation parser.
///
mod mlir_ops_regions;
pub use self::mlir_ops_regions::*;
/// `MlirModuleParser` recursive-descent MLIR type, attribute, Shardy, and location parser.
///
mod mlir_types_attrs;
#[allow(clippy::wildcard_imports, unused_imports)]
use self::mlir_types_attrs::*;
/// Float literal parser, `#loc` alias resolver, `dense_resource` linker, and entrypoints.
///
mod location_resources;
pub use self::location_resources::*;

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! Unit tests for MLIR AST parser EOF and bracket edge cases.
    #[allow(clippy::wildcard_imports)]
    use super::*;

    /// Verifies graceful EOF termination when parsing an unclosed bracketed operand list via [`parse_mlir_ast_from_spanned`].
    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_unclosed_bracket_operand_list_eof_termination() {
        let spanned = HloLexer::tokenize_spanned(
            "module { func.func @main(%a: tensor<2xf32>) { %0 = custom.op[%a, [ }",
        );
        let _ = parse_mlir_ast_from_spanned(&spanned);
        let spanned_eof = HloLexer::tokenize_spanned(
            "module { func.func @main(%a: tensor<2xf32>) { %0 = custom.op %a[",
        );
        let _ = parse_mlir_ast_from_spanned(&spanned_eof);
    }

    /// Verifies untyped `dense<...>`, `>= 4 KiB` untyped hex slabs, attribute-dict `dense_resource<...> : type`, single-element `dense_resource`, untyped `dense_resource`,
    ///
    /// and `>= 4 KiB` `dialect_resources` blobs.
    #[test]
    fn test_untyped_dense_and_dense_resource_resolution_variants() -> LibTpuResult<()> {
        use crate::compiler::ast::{AlignedTensorSlab, ZERO_COPY_DENSE_SLAB_MIN_BYTES};

        let hex_4k = "00".repeat(ZERO_COPY_DENSE_SLAB_MIN_BYTES);
        let res_4k = format!("0x08000000{hex_4k}");
        let src = format!(
            "module @res_variants {{\n\
               func.func @main() -> tensor<1024xf32> {{\n\
                 %0 = stablehlo.constant dense<[1.0, 2.0]>\n\
                 %1 = stablehlo.constant dense<\"0x{hex_4k}\">\n\
                 %2 = \"stablehlo.constant\"() {{value = dense_resource<r_1elem> : tensor<1xf32>}} : () -> tensor<1xf32>\n\
                 %3 = stablehlo.constant dense_resource<b_untyped>\n\
                 %4 = stablehlo.constant dense_resource<r_untyped>\n\
                 %5 = stablehlo.constant dense_resource<b_1elem> : tensor<1xf32>\n\
                 %6 = stablehlo.constant dense_resource<r_4k> : tensor<1024xf32>\n\
                 return %6 : tensor<1024xf32>\n\
               }}\n\
             }}\n\
             {{-#\n\
               dialect_resources: {{\n\
                 builtin: {{\n\
                   r_1elem: \"0x080000000000803F\",\n\
                   r_untyped: \"0x080000000000803F\",\n\
                   r_4k: \"{res_4k}\"\n\
                 }}\n\
               }}\n\
             #-}}\n"
        );
        let mut borrowed = BTreeMap::new();
        borrowed.insert(
            String::from("b_untyped"),
            AlignedTensorSlab::from_slice(&[0_u8; 4]),
        );
        borrowed.insert(
            String::from("b_1elem"),
            AlignedTensorSlab::from_slice(&[0_u8; 4]),
        );
        let spanned = HloLexer::tokenize_spanned(&src);
        let ast = parse_mlir_ast_from_spanned_with_slabs(&spanned, &borrowed)?;
        let ops = ast
            .functions
            .first()
            .and_then(|f| f.body.blocks.first())
            .map_or(&[] as &[AstOperation], |b| b.operations.as_slice());
        assert_eq!(ops.len(), 8);
        assert!(matches!(
            ops.get(6).and_then(|o| o.attributes.get("value")),
            Some(MlirAttribute::BorrowedDenseSlab { .. })
        ));
        Ok(())
    }

    /// Verifies `>= 4 KiB` hex-blob dictionary attributes in [`MlirModuleParser::parse_attribute`]
    /// and `MlirDenseResourceBorrowError` propagation from nested operation regions.
    #[test]
    fn test_large_hex_blob_attribute_and_nested_region_resource_error() -> LibTpuResult<()> {
        let hex_4k = "00".repeat(crate::compiler::ast::ZERO_COPY_DENSE_SLAB_MIN_BYTES);
        let attr_src = format!(
            "module {{\n\
               func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {{\n\
                 %0 = \"custom.op\"(%x) {{raw_blob = \"0x{hex_4k}\"}} : (tensor<4xf32>) -> tensor<4xf32>\n\
                 return %0 : tensor<4xf32>\n\
               }}\n\
             }}\n"
        );
        let ast = parse_mlir_ast_module(&attr_src)?;
        let first_op = ast
            .functions
            .first()
            .and_then(|f| f.body.blocks.first())
            .and_then(|b| b.operations.first());
        assert!(matches!(
            first_op.and_then(|op| op.attributes.get("raw_blob")),
            Some(MlirAttribute::BorrowedDenseSlab { .. })
        ));

        let nested_bad_src = concat!(
            "module @nested_bad_res {\n",
            "  func.func @main(%x: tensor<4xf32>, %init: tensor<f32>) -> tensor<f32> {\n",
            "    %0 = \"stablehlo.reduce\"(%x, %init) ({\n",
            "    ^bb0(%a: tensor<f32>, %b: tensor<f32>):\n",
            "      %bad = stablehlo.constant dense_resource<r_bad> : tensor<16xf32>\n",
            "      %s = stablehlo.add %a, %b : tensor<f32>\n",
            "      stablehlo.return %s : tensor<f32>\n",
            "    }) {dimensions = array<i64: 0>} : (tensor<4xf32>, tensor<f32>) -> tensor<f32>\n",
            "    return %0 : tensor<f32>\n",
            "  }\n",
            "}\n",
            "{-#\n",
            "  dialect_resources: {\n",
            "    builtin: {\n",
            "      r_bad: \"0x080000000000803F\"\n",
            "    }\n",
            "  }\n",
            "#-}\n",
        );
        assert!(matches!(
            parse_mlir_ast_module(nested_bad_src),
            Err(LibTpuError::MlirDenseResourceBorrowError(_))
        ));
        Ok(())
    }
}
