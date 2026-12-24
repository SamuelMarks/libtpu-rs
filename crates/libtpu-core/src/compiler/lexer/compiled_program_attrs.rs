//! `CompiledProgram` textual HLO/MLIR instruction attribute and lowered-module extractors.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

impl CompiledProgram {
    /// Parses instruction attributes (`dot_general` dims, `permutation`, `broadcast_dimensions`, `slice` bounds, `reduce` dims, `dense<...>` constants,
    ///
    /// and result shape) from an instruction line.
    ///
    /// # Arguments
    ///
    /// * `line` - Instruction source line.
    /// * `input_shapes` - Shapes of the resolved input operands.
    /// * `default_elem_type` - Fallback element type for constant packing.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn parse_instruction_attrs(
        line: &str,
        input_shapes: &[Shape],
        default_elem_type: ElementType,
    ) -> InstructionAttrs {
        let mut attrs = InstructionAttrs {
            input_shapes: input_shapes.to_vec(),
            ..InstructionAttrs::default()
        };
        attrs.dot_lhs_contracting_dims = Self::parse_usize_list_attr(line, "lhs_contracting_dim");
        attrs.dot_rhs_contracting_dims = Self::parse_usize_list_attr(line, "rhs_contracting_dim");
        attrs.dot_lhs_batch_dims = Self::parse_usize_list_attr(line, "lhs_batching_dim");
        attrs.dot_rhs_batch_dims = Self::parse_usize_list_attr(line, "rhs_batching_dim");

        attrs.permutation = Self::parse_usize_list_attr(line, "permutation");
        if attrs.permutation.is_empty() {
            attrs.permutation = Self::parse_usize_list_attr(line, "dims");
        }
        attrs.broadcast_dims = Self::parse_usize_list_attr(line, "broadcast_dimensions");
        attrs.slice_starts = Self::parse_usize_list_attr(line, "start_indices");
        attrs.slice_limits = Self::parse_usize_list_attr(line, "limit_indices");
        attrs.slice_strides = Self::parse_usize_list_attr(line, "strides");
        attrs.pad_edge_low = Self::parse_usize_list_attr(line, "edge_padding_low");
        attrs.pad_edge_high = Self::parse_usize_list_attr(line, "edge_padding_high");
        attrs.pad_interior = Self::parse_usize_list_attr(line, "interior_padding");
        attrs.reduce_dims = Self::parse_usize_list_attr(line, "dimensions");
        attrs.window_dims = Self::parse_usize_list_attr(line, "window_dimensions");
        attrs.window_strides = Self::parse_usize_list_attr(line, "window_strides");
        if let Some(cd) = Self::parse_single_usize_attr(line, "dimension") {
            attrs.concat_dim = cd;
        }
        if let Some(id) = Self::parse_single_usize_attr(line, "iota_dimension") {
            attrs.iota_dim = id;
        }
        for dir_pat in [
            "comparison_direction = #stablehlo<comparison_direction ",
            "direction=",
        ] {
            if let Some((_, after_dir)) = line.split_once(dir_pat) {
                let token_dir = after_dir
                    .split(|c: char| !c.is_ascii_alphabetic())
                    .find(|s| !s.is_empty())
                    .unwrap_or("");
                attrs.comparison_direction = String::from(token_dir);
            }
        }
        if let Some(target) = line
            .split_once("call_target_name")
            .and_then(|(_, after_cc)| after_cc.split_once('"'))
            .and_then(|(_, quoted)| quoted.split_once('"'))
            .map(|(t, _)| t)
        {
            attrs.custom_call_target = String::from(target);
        }

        // Extract output shape from `-> tensor<...>` or `: tensor<...>` or HLO `<type>[<dims>]`
        if let Some((_, seg)) = line.rsplit_once("tensor<") {
            attrs.output_shape = Self::parse_tensor_type(&format!("tensor<{seg}")).ok();
        }
        if attrs.output_shape.is_none() {
            for tok in line.split_whitespace() {
                if let Ok(sh) = Self::parse_hlo_shape_token(tok) {
                    attrs.output_shape = Some(sh);
                    break;
                }
            }
        }

        let elem_type = attrs
            .output_shape
            .as_ref()
            .map_or(default_elem_type, |s| s.element_type);
        let in_elem_type = input_shapes.first().map_or(elem_type, |s| s.element_type);
        attrs.precision_mode = Self::parse_precision_mode_attr(line, in_elem_type);
        if let Some((_, after_dense)) = line.split_once("dense<") {
            let inner = after_dense.split('>').next().unwrap_or(after_dense);
            let cleaned: String = inner
                .chars()
                .map(|c| if c == '[' || c == ']' { ' ' } else { c })
                .collect();
            let vals: Vec<f64> = cleaned
                .split(',')
                .filter_map(|t| t.trim().parse::<f64>().ok())
                .collect();
            let count = attrs
                .output_shape
                .as_ref()
                .map_or(vals.len(), Shape::element_count)
                .max(vals.len());
            let expanded = if vals.len() == 1 && count > 1 {
                vec![vals.first().copied().unwrap_or(0.0); count]
            } else {
                vals
            };
            attrs.constant_bytes = elem_type.pack_from_f64_slice(&expanded);
        }
        attrs
    }

    /// Parses an XLA/StableHLO `precision_config` or `precision` attribute substring from `line`.
    ///
    /// # Arguments
    ///
    /// * `line` - Instruction source line.
    /// * `in_elem_type` - Primary input operand [`ElementType`].
    #[must_use]
    pub(super) fn parse_precision_mode_attr(
        line: &str,
        in_elem_type: ElementType,
    ) -> crate::types::PrecisionMode {
        if matches!(in_elem_type, ElementType::F64 | ElementType::C128) {
            return crate::types::PrecisionMode::ExactF64;
        }
        let upper = line.to_ascii_uppercase();
        if upper.contains("PRECISION") && upper.contains("HIGHEST") {
            crate::types::PrecisionMode::HighestF32
        } else if upper.contains("PRECISION") && upper.contains("HIGH") {
            crate::types::PrecisionMode::HighBf16ThreePass
        } else {
            crate::types::PrecisionMode::DefaultBf16
        }
    }

    /// Parses an instruction line or mnemonic token into `(TpuOpCode, ElementType, arity, default_dims)`.
    ///
    /// # Arguments
    ///
    /// * `token` - Instruction line or operation mnemonic.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn parse_opcode_mnemonic(token: &str) -> (TpuOpCode, ElementType, usize, Vec<i64>) {
        let lower = token.to_ascii_lowercase();
        let table: &[(&str, TpuOpCode, ElementType, usize, &[i64])] = &[
            ("s32_add", TpuOpCode::AddS32, ElementType::S32, 2, &[4]),
            ("mul_f32", TpuOpCode::MulF32, ElementType::F32, 2, &[4]),
            ("multiply", TpuOpCode::MulF32, ElementType::F32, 2, &[4]),
            ("sub_f32", TpuOpCode::SubF32, ElementType::F32, 2, &[4]),
            ("subtract", TpuOpCode::SubF32, ElementType::F32, 2, &[4]),
            ("div_f32", TpuOpCode::DivF32, ElementType::F32, 2, &[4]),
            ("divide", TpuOpCode::DivF32, ElementType::F32, 2, &[4]),
            ("max_f32", TpuOpCode::MaxF32, ElementType::F32, 2, &[4]),
            ("maximum", TpuOpCode::MaxF32, ElementType::F32, 2, &[4]),
            ("min_f32", TpuOpCode::MinF32, ElementType::F32, 2, &[4]),
            ("minimum", TpuOpCode::MinF32, ElementType::F32, 2, &[4]),
            (
                "dot_general",
                TpuOpCode::DotGeneralF32,
                ElementType::F32,
                2,
                &[2, 2],
            ),
            (
                "dotgeneralf32",
                TpuOpCode::DotGeneralF32,
                ElementType::F32,
                2,
                &[2, 2],
            ),
            (
                "tpu.matmul",
                TpuOpCode::DotGeneralF32,
                ElementType::F32,
                2,
                &[2, 2],
            ),
            (
                "tpu.matmul_push_rhs",
                TpuOpCode::DotGeneralF32,
                ElementType::F32,
                2,
                &[2, 2],
            ),
            (
                "tpu.matmul_acc",
                TpuOpCode::DotGeneralF32,
                ElementType::F32,
                2,
                &[2, 2],
            ),
            (
                "tpu.matmul_pop",
                TpuOpCode::DotGeneralF32,
                ElementType::F32,
                2,
                &[2, 2],
            ),
            (
                "tpu.enqueue_dma",
                TpuOpCode::CustomCall,
                ElementType::F32,
                1,
                &[4],
            ),
            (
                "tpu.wait_dma",
                TpuOpCode::CustomCall,
                ElementType::F32,
                1,
                &[4],
            ),
            (
                "tpu.dma_copy",
                TpuOpCode::CustomCall,
                ElementType::F32,
                1,
                &[4],
            ),
            (
                "tpu.dma_wait",
                TpuOpCode::CustomCall,
                ElementType::F32,
                1,
                &[4],
            ),
            (
                "tpu.semaphore_signal",
                TpuOpCode::CustomCall,
                ElementType::F32,
                1,
                &[4],
            ),
            (
                "tpu.semaphore_wait",
                TpuOpCode::CustomCall,
                ElementType::F32,
                1,
                &[4],
            ),
            (
                "tpu.semaphore_read",
                TpuOpCode::CustomCall,
                ElementType::S32,
                1,
                &[4],
            ),
            (
                "tpu.barrier",
                TpuOpCode::CustomCall,
                ElementType::F32,
                1,
                &[4],
            ),
            (
                "tpu.vector_load",
                TpuOpCode::Identity,
                ElementType::F32,
                1,
                &[4],
            ),
            (
                "tpu.vector_store",
                TpuOpCode::Identity,
                ElementType::F32,
                1,
                &[4],
            ),
            ("tpu.load", TpuOpCode::Identity, ElementType::F32, 1, &[4]),
            ("tpu.store", TpuOpCode::Identity, ElementType::F32, 1, &[4]),
            ("tpu.iota", TpuOpCode::Iota, ElementType::S32, 0, &[4]),
            (
                "tpu.repeat",
                TpuOpCode::BroadcastInDim,
                ElementType::F32,
                1,
                &[4],
            ),
            ("tpu.rotate", TpuOpCode::Reverse, ElementType::F32, 1, &[4]),
            (
                "tpu.pack_subelements",
                TpuOpCode::Reshape,
                ElementType::F32,
                1,
                &[4],
            ),
            (
                "tpu.unpack_subelements",
                TpuOpCode::Reshape,
                ElementType::F32,
                1,
                &[4],
            ),
            (
                "tpu.memref_squeeze",
                TpuOpCode::Reshape,
                ElementType::F32,
                1,
                &[4],
            ),
            (
                "tpu.memref_bitcast",
                TpuOpCode::Reshape,
                ElementType::F32,
                1,
                &[4],
            ),
            (
                "tpu.relabel",
                TpuOpCode::Identity,
                ElementType::F32,
                1,
                &[4],
            ),
            ("tpu.bitcast", TpuOpCode::Reshape, ElementType::F32, 1, &[4]),
            ("tpu.roll", TpuOpCode::Reverse, ElementType::F32, 1, &[4]),
            (
                "tpu.memref_slice",
                TpuOpCode::Slice,
                ElementType::F32,
                1,
                &[2],
            ),
            (
                "tpu.erase_memref_layout",
                TpuOpCode::Identity,
                ElementType::F32,
                1,
                &[4],
            ),
            (
                "tpu.region",
                TpuOpCode::CustomCall,
                ElementType::F32,
                1,
                &[4],
            ),
            (
                "collective_permute",
                TpuOpCode::CollectivePermute,
                ElementType::F32,
                1,
                &[4],
            ),
            ("all_to_all", TpuOpCode::AllToAll, ElementType::F32, 1, &[4]),
            (
                "exponential_minus_one",
                TpuOpCode::Expm1,
                ElementType::F32,
                1,
                &[4],
            ),
            ("expm1", TpuOpCode::Expm1, ElementType::F32, 1, &[4]),
            ("log_plus_one", TpuOpCode::Log1p, ElementType::F32, 1, &[4]),
            ("log1p", TpuOpCode::Log1p, ElementType::F32, 1, &[4]),
            ("logistic", TpuOpCode::Logistic, ElementType::F32, 1, &[4]),
            (
                "threefry2x32_fused",
                TpuOpCode::Threefry2x32Fused,
                ElementType::U32,
                2,
                &[4],
            ),
            ("erf_inv", TpuOpCode::ErfInv, ElementType::F32, 1, &[4]),
            ("erfinv", TpuOpCode::ErfInv, ElementType::F32, 1, &[4]),
            (
                "fused_elementwise",
                TpuOpCode::FusedElementwise,
                ElementType::F32,
                1,
                &[4],
            ),
            (
                "diagonal_extract",
                TpuOpCode::DiagonalExtract,
                ElementType::F32,
                1,
                &[4],
            ),
            ("trace_sum", TpuOpCode::TraceSum, ElementType::F32, 1, &[1]),
            (
                "outer_product_f32",
                TpuOpCode::OuterProductF32,
                ElementType::F32,
                2,
                &[4, 4],
            ),
            ("erfc", TpuOpCode::Erfc, ElementType::F32, 1, &[4]),
            ("erf", TpuOpCode::Erf, ElementType::F32, 1, &[4]),
            (
                "round_nearest_even",
                TpuOpCode::RoundNearestEven,
                ElementType::F32,
                1,
                &[4],
            ),
            (
                "round_nearest_afz",
                TpuOpCode::RoundNearestAfz,
                ElementType::F32,
                1,
                &[4],
            ),
            ("sign", TpuOpCode::Sign, ElementType::F32, 1, &[4]),
            ("is_finite", TpuOpCode::IsFinite, ElementType::Pred, 1, &[4]),
            ("cbrt", TpuOpCode::Cbrt, ElementType::F32, 1, &[4]),
            ("tanh_f32", TpuOpCode::TanhF32, ElementType::F32, 1, &[4]),
            ("tanh", TpuOpCode::TanhF32, ElementType::F32, 1, &[4]),
            ("atan2", TpuOpCode::Atan2, ElementType::F32, 2, &[4]),
            ("tan(", TpuOpCode::Tan, ElementType::F32, 1, &[4]),
            ("stablehlo.tan", TpuOpCode::Tan, ElementType::F32, 1, &[4]),
            ("power", TpuOpCode::Pow, ElementType::F32, 2, &[4]),
            ("clamp", TpuOpCode::Clamp, ElementType::F32, 3, &[4]),
            (
                "popcnt",
                TpuOpCode::PopulationCount,
                ElementType::S32,
                1,
                &[4],
            ),
            ("pad", TpuOpCode::Pad, ElementType::F32, 2, &[4]),
            (
                "select_and_scatter",
                TpuOpCode::Scatter,
                ElementType::F32,
                3,
                &[4],
            ),
            (
                "batch_norm_inference",
                TpuOpCode::MulF32,
                ElementType::F32,
                2,
                &[4],
            ),
            ("fft", TpuOpCode::Fft, ElementType::F32, 1, &[4]),
            (
                "cholesky",
                TpuOpCode::Cholesky,
                ElementType::F32,
                1,
                &[2, 2],
            ),
            (
                "triangular_solve",
                TpuOpCode::TriangularSolve,
                ElementType::F32,
                2,
                &[2, 2],
            ),
            ("top_k", TpuOpCode::TopK, ElementType::F32, 1, &[4]),
            (
                "uniform_quantize",
                TpuOpCode::UniformQuantize,
                ElementType::F32,
                1,
                &[4],
            ),
            (
                "uniform_dequantize",
                TpuOpCode::UniformDequantize,
                ElementType::F32,
                1,
                &[4],
            ),
            (
                "partition_id",
                TpuOpCode::Constant,
                ElementType::U32,
                0,
                &[1],
            ),
            ("replica_id", TpuOpCode::Constant, ElementType::U32, 0, &[1]),
            (
                "after_all",
                TpuOpCode::Identity,
                ElementType::Token,
                1,
                &[1],
            ),
            ("infeed", TpuOpCode::CustomCall, ElementType::F32, 1, &[4]),
            ("outfeed", TpuOpCode::CustomCall, ElementType::F32, 1, &[4]),
            ("send", TpuOpCode::CustomCall, ElementType::F32, 1, &[4]),
            ("recv", TpuOpCode::CustomCall, ElementType::F32, 1, &[4]),
            (
                "get_tuple_element",
                TpuOpCode::Identity,
                ElementType::F32,
                1,
                &[4],
            ),
            ("tuple", TpuOpCode::Identity, ElementType::Tuple, 1, &[4]),
            (
                " dot(",
                TpuOpCode::DotGeneralF32,
                ElementType::F32,
                2,
                &[2, 2],
            ),
            ("neg_f32", TpuOpCode::NegF32, ElementType::F32, 1, &[4]),
            ("negate", TpuOpCode::NegF32, ElementType::F32, 1, &[4]),
            ("exp_f32", TpuOpCode::ExpF32, ElementType::F32, 1, &[4]),
            ("exponential", TpuOpCode::ExpF32, ElementType::F32, 1, &[4]),
            ("tanh_f32", TpuOpCode::TanhF32, ElementType::F32, 1, &[4]),
            ("tanh", TpuOpCode::TanhF32, ElementType::F32, 1, &[4]),
            ("abs", TpuOpCode::Abs, ElementType::F32, 1, &[4]),
            ("log", TpuOpCode::Log, ElementType::F32, 1, &[4]),
            ("rsqrt", TpuOpCode::Rsqrt, ElementType::F32, 1, &[4]),
            ("sqrt", TpuOpCode::Sqrt, ElementType::F32, 1, &[4]),
            ("cosine", TpuOpCode::Cosine, ElementType::F32, 1, &[4]),
            ("sine", TpuOpCode::Sine, ElementType::F32, 1, &[4]),
            ("floor", TpuOpCode::Floor, ElementType::F32, 1, &[4]),
            ("ceil", TpuOpCode::Ceil, ElementType::F32, 1, &[4]),
            ("not", TpuOpCode::Not, ElementType::Pred, 1, &[4]),
            ("remainder", TpuOpCode::Rem, ElementType::F32, 2, &[4]),
            (
                "compare_lt",
                TpuOpCode::CompareLt,
                ElementType::F32,
                2,
                &[4],
            ),
            (
                "compare_gt",
                TpuOpCode::CompareGt,
                ElementType::F32,
                2,
                &[4],
            ),
            (
                "compare_eq",
                TpuOpCode::CompareEq,
                ElementType::F32,
                2,
                &[4],
            ),
            (
                "shift_left",
                TpuOpCode::ShiftLeft,
                ElementType::S32,
                2,
                &[4],
            ),
            (
                "shift_right_arithmetic",
                TpuOpCode::ShiftRightArithmetic,
                ElementType::S32,
                2,
                &[4],
            ),
            (
                "shift_right_logical",
                TpuOpCode::ShiftRightLogical,
                ElementType::U32,
                2,
                &[4],
            ),
            (
                "population_count",
                TpuOpCode::PopulationCount,
                ElementType::S32,
                1,
                &[4],
            ),
            (
                "count_leading_zeros",
                TpuOpCode::CountLeadingZeros,
                ElementType::S32,
                1,
                &[4],
            ),
            (
                "convolution",
                TpuOpCode::Convolution,
                ElementType::F32,
                2,
                &[4],
            ),
            ("gather", TpuOpCode::Gather, ElementType::F32, 2, &[4]),
            ("scatter", TpuOpCode::Scatter, ElementType::F32, 3, &[4]),
            (
                "dynamic_update_slice",
                TpuOpCode::DynamicUpdateSlice,
                ElementType::F32,
                3,
                &[4],
            ),
            (
                "dynamic_slice",
                TpuOpCode::DynamicSlice,
                ElementType::F32,
                2,
                &[2],
            ),
            (
                "reduce_window",
                TpuOpCode::ReduceWindow,
                ElementType::F32,
                1,
                &[4],
            ),
            ("sort", TpuOpCode::Sort, ElementType::F32, 1, &[4]),
            (
                "rng_bit_generator",
                TpuOpCode::RngBitGenerator,
                ElementType::U32,
                1,
                &[4],
            ),
            ("select", TpuOpCode::Select, ElementType::F32, 3, &[4]),
            ("iota", TpuOpCode::Iota, ElementType::F32, 1, &[4]),
            ("reverse", TpuOpCode::Reverse, ElementType::F32, 1, &[4]),
            (
                "reduce_max",
                TpuOpCode::ReduceMax,
                ElementType::F32,
                1,
                &[4],
            ),
            (
                "reduce_min",
                TpuOpCode::ReduceMin,
                ElementType::F32,
                1,
                &[4],
            ),
            (
                "reduce_sum",
                TpuOpCode::ReduceSumF32,
                ElementType::F32,
                1,
                &[4],
            ),
            ("reduce", TpuOpCode::ReduceSumF32, ElementType::F32, 1, &[4]),
            ("while", TpuOpCode::While, ElementType::F32, 1, &[4]),
            (
                "conditional",
                TpuOpCode::Conditional,
                ElementType::F32,
                2,
                &[4],
            ),
            (
                "reduce_scatter",
                TpuOpCode::ReduceScatter,
                ElementType::F32,
                1,
                &[4],
            ),
            (
                "all_gather",
                TpuOpCode::AllGather,
                ElementType::F32,
                1,
                &[4],
            ),
            (
                "all_reduce",
                TpuOpCode::AllReduceSumF32,
                ElementType::F32,
                1,
                &[4],
            ),
            (
                "custom_call",
                TpuOpCode::CustomCall,
                ElementType::F32,
                1,
                &[4],
            ),
            ("xor_u8", TpuOpCode::XorBytes, ElementType::U8, 2, &[16]),
            (
                "bitcast_convert",
                TpuOpCode::Reshape,
                ElementType::F32,
                1,
                &[4],
            ),
            ("convert", TpuOpCode::Convert, ElementType::F32, 1, &[4]),
            (
                "transpose",
                TpuOpCode::Transpose,
                ElementType::F32,
                1,
                &[2, 2],
            ),
            (
                "broadcast_in_dim",
                TpuOpCode::BroadcastInDim,
                ElementType::F32,
                1,
                &[4],
            ),
            ("slice", TpuOpCode::Slice, ElementType::F32, 1, &[2]),
            (
                "concatenate",
                TpuOpCode::Concatenate,
                ElementType::F32,
                2,
                &[4],
            ),
            ("constant", TpuOpCode::Constant, ElementType::F32, 0, &[4]),
            ("reshape", TpuOpCode::Reshape, ElementType::F32, 1, &[4]),
            ("and", TpuOpCode::And, ElementType::S32, 2, &[4]),
            ("or", TpuOpCode::Or, ElementType::S32, 2, &[4]),
            ("add", TpuOpCode::AddF32, ElementType::F32, 2, &[4]),
        ];
        let tokens = HloLexer::tokenize(&lower);
        let ident_tokens: Vec<&str> = tokens
            .iter()
            .filter_map(|t| match t {
                HloToken::Ident(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        for &(pat, op, et, arity, dims) in table {
            let clean_pat = pat.trim().trim_end_matches('(');
            let matched = ident_tokens.iter().any(|&id| {
                (id == clean_pat)
                    | (id.strip_prefix("stablehlo.") == Some(clean_pat))
                    | ((clean_pat.len() >= 4) & id.contains(clean_pat))
            });
            if matched {
                return (op, et, arity, dims.to_vec());
            }
        }
        (TpuOpCode::Identity, ElementType::F32, 1, vec![4])
    }

    /// Parses textual HLO or `StableHLO` MLIR into primary [`TpuOpCode`], parameter [`Shape`]s, output [`Shape`]s, topological [`TpuInstructionBundle`] SSA DAG,
    ///
    /// and output slot indices.
    ///
    /// # Arguments
    ///
    /// * `text` - UTF-8 lossy program text or HLO instruction opcode.
    #[allow(clippy::cognitive_complexity, clippy::too_many_lines)]
    pub(crate) fn parse_textual_program(text: &str) -> ParsedHloModule {
        if ["module @", "sdy.", "chlo.", "scf.for", "to_apply="]
            .iter()
            .any(|kw| text.contains(kw))
            && let Ok(lowered) = crate::compiler::hlo_parser::parse_unified_ast_module(text)
                .and_then(|ast_mod| {
                    if ast_mod.functions.is_empty() && ast_mod.hlo_computations.is_empty() {
                        Err(LibTpuError::HloParseError {
                            line: 1,
                            column: 1,
                            reason: String::from("Empty AST module"),
                        })
                    } else {
                        crate::compiler::hlo_parser::lower_ast_module_to_parsed_hlo(&ast_mod)
                    }
                })
        {
            return lowered;
        }
        let (mut primary_op, mut elem_type, default_inputs, mut dims) =
            Self::parse_opcode_mnemonic(text);

        let mut explicit_param_shapes = Vec::new();
        let mut explicit_output_shapes = Vec::new();
        let mut ssa_slots = std::collections::BTreeMap::new();
        let mut slot_shapes: Vec<Shape> = Vec::new();
        let mut next_slot = 0_usize;

        // Extract `func.func @main(...) -> ...` signature shapes and SSA parameter names when present
        let has_explicit_func_sig = text
            .split_once("func.func")
            .and_then(|(_, after_func)| after_func.split_once('('))
            .and_then(|(_, after_open)| after_open.split_once(')'))
            .map(|(params_str, after_params)| {
                for param_decl in params_str.split(',') {
                    let _ = param_decl.split_once(':').map(|(var_part, type_part)| {
                        let _ = Self::parse_tensor_type(type_part.trim()).map(|sh| {
                            elem_type = sh.element_type;
                            dims.clone_from(&sh.dims);
                            ssa_slots.insert(String::from(var_part.trim()), next_slot);
                            next_slot += 1;
                            slot_shapes.push(sh.clone());
                            explicit_param_shapes.push(sh);
                        });
                    });
                }
                let _ = after_params.split_once("->").map(|(_, after_arrow)| {
                    let ret_header = after_arrow.split('{').next().unwrap_or(after_arrow);
                    for segment in ret_header.split("tensor<").skip(1) {
                        let candidate = format!("tensor<{segment}");
                        let _ = Self::parse_tensor_type(&candidate).map(|sh| {
                            explicit_output_shapes.push(sh);
                        });
                    }
                });
            })
            .is_some();

        if explicit_param_shapes.is_empty() {
            for segment in text.split("tensor<").skip(1) {
                let candidate = format!("tensor<{segment}");
                if let Ok(sh) = Self::parse_tensor_type(&candidate) {
                    elem_type = sh.element_type;
                    dims = sh.dims;
                    break;
                }
            }
        }

        let mut bundles = Vec::new();
        let mut output_slots = Vec::new();
        for line in text.lines() {
            let trimmed_line = line.trim();
            if trimmed_line.starts_with("return ") || trimmed_line.starts_with("func.return ") {
                let before_colon = trimmed_line.split(':').next().unwrap_or(trimmed_line);
                for tok in before_colon.split(|c: char| c.is_whitespace() || c == ',') {
                    if let Some(&slot) = ssa_slots.get(tok.trim()) {
                        output_slots.push(slot);
                    }
                }
                continue;
            }
            if !trimmed_line.contains('=') || trimmed_line.starts_with("HloModule") {
                continue;
            }
            let (lhs, rhs) = trimmed_line.split_once('=').unwrap_or(("", trimmed_line));
            let lhs_var = String::from(lhs.split_whitespace().last().unwrap_or("").trim());
            if rhs.contains("parameter(") {
                for tok in rhs.split_whitespace() {
                    if let Ok(sh) = Self::parse_hlo_shape_token(tok) {
                        elem_type = sh.element_type;
                        dims.clone_from(&sh.dims);
                        ssa_slots.insert(lhs_var.clone(), next_slot);
                        next_slot += 1;
                        slot_shapes.push(sh.clone());
                        explicit_param_shapes.push(sh);
                    }
                }
                continue;
            }
            if let Some((_, after_tuple)) = rhs.split_once("tuple(") {
                let tuple_args = after_tuple.split(')').next().unwrap_or(after_tuple);
                output_slots.extend(
                    tuple_args
                        .split(|c: char| c.is_whitespace() || c == ',')
                        .filter_map(|tok| ssa_slots.get(tok.trim()).copied()),
                );
                explicit_output_shapes.extend(
                    output_slots
                        .iter()
                        .filter_map(|&slot| slot_shapes.get(slot).cloned()),
                );
                continue;
            }
            let (mut line_op, _, line_arity, _) = Self::parse_opcode_mnemonic(rhs);
            let mut op_slots = Vec::new();
            let rhs_before_colon = rhs.split(':').next().unwrap_or(rhs);
            for tok in rhs_before_colon
                .split(|c: char| c.is_whitespace() || c == ',' || c == '(' || c == ')')
            {
                let t = tok.trim();
                if !t.is_empty() {
                    if let Some(&slot) = ssa_slots.get(t) {
                        op_slots.push(slot);
                    }
                }
            }
            if op_slots.is_empty() {
                op_slots = (0..line_arity).collect();
            }
            let in_shapes: Vec<Shape> = op_slots
                .iter()
                .filter_map(|&s| slot_shapes.get(s).cloned())
                .collect();
            let attrs = Self::parse_instruction_attrs(rhs, &in_shapes, elem_type);
            let default_bundle_shape = Shape {
                element_type: elem_type,
                dynamic_dims: vec![false; dims.len()],
                layout: MemoryLayout::default_tpu_tiled(dims.len()),
                dims: dims.clone(),
            };
            let bundle_out_shape = attrs.output_shape.clone().unwrap_or(default_bundle_shape);
            if line_op == TpuOpCode::AddF32
                && matches!(
                    bundle_out_shape.element_type,
                    ElementType::S32
                        | ElementType::S64
                        | ElementType::S16
                        | ElementType::S8
                        | ElementType::U32
                        | ElementType::U64
                )
            {
                line_op = TpuOpCode::AddS32;
            }
            primary_op = line_op;
            let out_slot = next_slot;
            ssa_slots.insert(lhs_var, out_slot);
            next_slot += 1;
            slot_shapes.push(bundle_out_shape);
            let pc = u32::try_from(bundles.len()).unwrap_or(0);
            bundles.push(TpuInstructionBundle {
                pc_offset: pc,
                opcode: line_op,
                operand_slots: op_slots,
                output_slot: out_slot,
                sync_flag_id: pc + 1,
                attrs,
            });
        }

        if !has_explicit_func_sig && explicit_param_shapes.is_empty() {
            for _ in 0..default_inputs {
                explicit_param_shapes.push(Shape {
                    element_type: elem_type,
                    dynamic_dims: vec![false; dims.len()],
                    layout: MemoryLayout::default_tpu_tiled(dims.len()),
                    dims: dims.clone(),
                });
            }
        }
        if explicit_output_shapes.is_empty() {
            let fallback_out = Shape {
                element_type: elem_type,
                dynamic_dims: vec![false; dims.len()],
                layout: MemoryLayout::default_tpu_tiled(dims.len()),
                dims,
            };
            let inferred_out = bundles
                .last()
                .and_then(|b| b.attrs.output_shape.clone())
                .unwrap_or(fallback_out);
            explicit_output_shapes.push(inferred_out);
        }

        if bundles.is_empty() {
            let operand_slots: Vec<usize> = (0..explicit_param_shapes.len()).collect();
            let out_slot = explicit_param_shapes.len();
            bundles.push(TpuInstructionBundle {
                pc_offset: 0,
                opcode: primary_op,
                operand_slots,
                output_slot: out_slot,
                sync_flag_id: 1,
                attrs: InstructionAttrs {
                    input_shapes: explicit_param_shapes.clone(),
                    output_shape: explicit_output_shapes.first().cloned(),
                    ..InstructionAttrs::default()
                },
            });
        }
        if output_slots.is_empty() {
            let last_slot = bundles
                .last()
                .map_or(explicit_param_shapes.len(), |b| b.output_slot);
            output_slots.push(last_slot);
        }
        ParsedHloModule {
            primary_op,
            parameter_shapes: explicit_param_shapes,
            output_shapes: explicit_output_shapes,
            bundles,
            output_slots,
        }
    }
}
