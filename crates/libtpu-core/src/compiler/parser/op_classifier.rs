//! Element-type parser, tensor dimension splitter, and `classify_ast_operation`.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Parses an MLIR scalar [`ElementType`] identifier (`f32`, `bf16`, `i32`, `s32`, `ui8`, `index`, `complex<f32>`, etc.).
///
/// # Arguments
///
/// * `raw` - Element type name.
#[must_use]
pub fn parse_mlir_element_type(raw: &str) -> Option<ElementType> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "f32" | "float" => Some(ElementType::F32),
        "f64" | "double" => Some(ElementType::F64),
        "bf16" | "bfloat16" => Some(ElementType::Bf16),
        "f16" | "half" => Some(ElementType::F16),
        "s32" | "i32" | "si32" => Some(ElementType::S32),
        "s64" | "i64" | "si64" | "index" => Some(ElementType::S64),
        "s16" | "i16" | "si16" => Some(ElementType::S16),
        "s8" | "i8" | "si8" => Some(ElementType::S8),
        "u32" | "ui32" => Some(ElementType::U32),
        "u64" | "ui64" => Some(ElementType::U64),
        "u16" | "ui16" => Some(ElementType::U16),
        "u8" | "ui8" => Some(ElementType::U8),
        "i1" | "pred" | "bool" => Some(ElementType::Pred),
        "c64" | "complex<f32>" => Some(ElementType::C64),
        "c128" | "complex<f64>" => Some(ElementType::C128),
        "f8e5m2" => Some(ElementType::F8E5M2),
        "f8e5m2fnuz" => Some(ElementType::F8E5M2Fnuz),
        "f8e4m3fn" | "f8e4m3" => Some(ElementType::F8E4M3Fn),
        "f8e4m3fnuz" => Some(ElementType::F8E4M3Fnuz),
        "f8e4m3b11fnuz" => Some(ElementType::F8E4M3B11Fnuz),
        "f8e8m0fnu" => Some(ElementType::F8E8M0Fnu),
        "f4e2m1fn" | "f4" => Some(ElementType::F4E2M1Fn),
        "token" | "!stablehlo.token" | "!vhlo.token_v1" => Some(ElementType::Token),
        "s4" | "i4" | "si4" => Some(ElementType::S4),
        "u4" | "ui4" => Some(ElementType::U4),
        "s2" | "i2" | "si2" => Some(ElementType::S2),
        "u2" | "ui2" => Some(ElementType::U2),
        _ => None,
    }
}

/// Splits a shaped MLIR type body like `4x8xf32`, `?x128xbf16`, `<=8x16xf32`, or `*xf32` into
/// `(dims, is_unranked, element_type_str)`.
///
/// # Arguments
///
/// * `spec` - Inner shaped type string before any `,` encoding/layout suffix.
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidShape`] if a dimension token is negative or non-numeric.
pub fn split_shaped_dims_and_dtype(spec: &str) -> LibTpuResult<(Vec<DimensionSize>, bool, String)> {
    let trimmed = spec.trim();
    if let Some(rest) = trimmed.strip_prefix("*x") {
        return Ok((Vec::new(), true, String::from(rest.trim())));
    }
    let dtype_pos = trimmed
        .find("complex<")
        .or_else(|| trimmed.find("!quant."))
        .or_else(|| trimmed.rfind('x').map(|i| i + 1));
    match dtype_pos {
        Some(pos) => {
            let dims_prefix = trimmed
                .get(..pos)
                .unwrap_or("")
                .trim()
                .trim_end_matches('x');
            let dtype_part = trimmed.get(pos..).unwrap_or(trimmed).trim();
            let dims = parse_dim_list_tokens(dims_prefix)?;
            Ok((dims, false, String::from(dtype_part)))
        }
        None => Ok((Vec::new(), false, String::from(trimmed))),
    }
}

/// Parses an `x`-separated list of dimension tokens (`4`, `?`, `<=16`) into [`DimensionSize`]s.
///
/// # Arguments
///
/// * `dims_str` - Dimension prefix string (e.g., `"4x?x<=16"`).
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidShape`] if any dimension token is malformed or negative.
pub(super) fn parse_dim_list_tokens(dims_str: &str) -> LibTpuResult<Vec<DimensionSize>> {
    let mut dims = Vec::new();
    for p in dims_str
        .split('x')
        .map(|s| s.trim().trim_matches(['[', ']']))
        .filter(|s| !s.is_empty())
    {
        if p == "?" {
            dims.push(DimensionSize::Dynamic);
        } else if let Some(bound_str) = p.strip_prefix("<=") {
            let b = bound_str
                .trim()
                .parse::<u64>()
                .ok()
                .and_then(|v| i64::try_from(v).ok())
                .ok_or_else(|| LibTpuError::InvalidShape {
                    reason: format!("Invalid bounded dimension '{p}'"),
                })?;
            dims.push(DimensionSize::Bounded(b));
        } else {
            let d = p
                .parse::<u64>()
                .ok()
                .and_then(|v| i64::try_from(v).ok())
                .ok_or_else(|| LibTpuError::InvalidShape {
                    reason: format!("Invalid static tensor dimension '{p}'"),
                })?;
            dims.push(DimensionSize::Static(d));
        }
    }
    Ok(dims)
}

/// Classifies a `(DialectKind, mnemonic, ElementType)` triple into a strongly-typed [`AstOpKind`].
///
/// # Arguments
///
/// * `dialect` - Parsed [`DialectKind`].
/// * `mnemonic` - Unqualified operation name (with any `vhlo` `_v1` suffix stripped).
/// * `elem_type` - Primary operand/result [`ElementType`].
/// * `attrs` - Operation attributes dictionary (for comparison direction, reduction kind, etc.).
/// * `regions` - Nested operation regions (for `reduce`, `all_reduce`, `reduce_scatter`).
#[must_use]
#[allow(clippy::too_many_lines, clippy::cognitive_complexity)]
pub fn classify_ast_operation(
    dialect: DialectKind,
    mnemonic: &str,
    elem_type: ElementType,
    attrs: &BTreeMap<String, MlirAttribute>,
    regions: &[AstRegion],
) -> AstOpKind {
    let trimmed_mnemonic = mnemonic.trim();
    let clean_mnemonic = trimmed_mnemonic
        .strip_suffix("_v1")
        .or_else(|| trimmed_mnemonic.strip_suffix("_v2"))
        .unwrap_or(trimmed_mnemonic);

    match (dialect, clean_mnemonic) {
        (DialectKind::Func | DialectKind::Sdy, "return")
        | (DialectKind::Scf, "yield" | "condition") => return AstOpKind::Return,
        (DialectKind::Func | DialectKind::StableHlo, "call") => {
            let callee = attrs
                .get("callee")
                .and_then(MlirAttribute::as_str)
                .unwrap_or("callee");
            return AstOpKind::Call(String::from(callee));
        }
        (DialectKind::Sdy, "manual_computation") => return AstOpKind::SdyManualComputation,
        (DialectKind::Sdy, "sharding_constraint" | "reshard") => {
            return AstOpKind::SdyShardingConstraint;
        }
        (DialectKind::Sdy, "data_flow_edge" | "named_computation" | "sharding_group") => {
            return AstOpKind::SdyDataFlow;
        }
        (DialectKind::Sdy, "mesh") => return AstOpKind::BarrierOrToken,
        (DialectKind::Sdy, "all_slice")
        | (DialectKind::TpuMosaic, "memref_slice")
        | (DialectKind::Vector, "extract")
        | (DialectKind::MemRef, "subview") => return AstOpKind::HardwareOp(TpuOpCode::Slice),
        (DialectKind::Chlo, "top_k" | "topk") => return AstOpKind::HardwareOp(TpuOpCode::TopK),
        (DialectKind::Chlo, "erf") => return AstOpKind::HardwareOp(TpuOpCode::Erf),
        (DialectKind::Chlo, "erfc") => return AstOpKind::HardwareOp(TpuOpCode::Erfc),
        (DialectKind::Chlo, "erf_inv" | "erfinv") => {
            return AstOpKind::HardwareOp(TpuOpCode::ErfInv);
        }
        (DialectKind::Chlo, "sinh") => return AstOpKind::HardwareOp(TpuOpCode::Sinh),
        (DialectKind::Chlo, "cosh") => return AstOpKind::HardwareOp(TpuOpCode::Cosh),
        (DialectKind::Chlo, "asinh") => return AstOpKind::HardwareOp(TpuOpCode::Asinh),
        (DialectKind::Chlo, "acosh") => return AstOpKind::HardwareOp(TpuOpCode::Acosh),
        (DialectKind::Chlo, "atanh") => return AstOpKind::HardwareOp(TpuOpCode::Atanh),
        (DialectKind::Chlo, "asin") => return AstOpKind::HardwareOp(TpuOpCode::Asin),
        (DialectKind::Chlo, "acos") => return AstOpKind::HardwareOp(TpuOpCode::Acos),
        (DialectKind::Chlo, "atan") => return AstOpKind::HardwareOp(TpuOpCode::Atan),
        (DialectKind::Chlo, "tan") => return AstOpKind::HardwareOp(TpuOpCode::Tan),
        (DialectKind::Chlo, "ragged_dot")
        | (DialectKind::TpuMosaic, "matmul" | "matmul_push_rhs" | "matmul_acc" | "matmul_pop")
        | (DialectKind::Vector, "contract" | "fma") => {
            return AstOpKind::HardwareOp(TpuOpCode::DotGeneralF32);
        }
        (DialectKind::Chlo, "broadcast_add") => {
            let op = if matches!(
                elem_type,
                ElementType::S32 | ElementType::S64 | ElementType::S16 | ElementType::S8
            ) {
                TpuOpCode::AddS32
            } else {
                TpuOpCode::AddF32
            };
            return AstOpKind::HardwareOp(op);
        }
        (DialectKind::Chlo, "broadcast_sub") | (DialectKind::Arith, "subi" | "subf") => {
            return AstOpKind::HardwareOp(TpuOpCode::SubF32);
        }
        (DialectKind::Chlo, "broadcast_mul") | (DialectKind::Arith, "muli" | "mulf") => {
            return AstOpKind::HardwareOp(TpuOpCode::MulF32);
        }
        (DialectKind::Chlo, "broadcast_div") | (DialectKind::Arith, "divsi" | "divui" | "divf") => {
            return AstOpKind::HardwareOp(TpuOpCode::DivF32);
        }
        (DialectKind::Chlo, "broadcast_max")
        | (DialectKind::Arith, "maxsi" | "maxui" | "maximumf" | "maxnumf") => {
            return AstOpKind::HardwareOp(TpuOpCode::MaxF32);
        }
        (DialectKind::Chlo, "broadcast_min")
        | (DialectKind::Arith, "minsi" | "minui" | "minimumf" | "minnumf") => {
            return AstOpKind::HardwareOp(TpuOpCode::MinF32);
        }
        (DialectKind::Chlo, "broadcast_pow") => return AstOpKind::HardwareOp(TpuOpCode::Pow),
        (DialectKind::Chlo, "broadcast_atan2") => return AstOpKind::HardwareOp(TpuOpCode::Atan2),
        (DialectKind::Chlo, "broadcast_select") => return AstOpKind::HardwareOp(TpuOpCode::Select),
        (DialectKind::Chlo, "broadcast_compare") | (DialectKind::Arith, "cmpi" | "cmpf") => {
            return AstOpKind::HardwareOp(resolve_compare_opcode(attrs));
        }
        (DialectKind::Chlo, other) => return AstOpKind::ChloDecomposable(String::from(other)),
        (DialectKind::TpuMosaic, "enqueue_dma" | "dma_copy") => return AstOpKind::MosaicDmaStart,
        (DialectKind::TpuMosaic, "wait_dma" | "dma_wait") => return AstOpKind::MosaicDmaWait,
        (
            DialectKind::TpuMosaic,
            "semaphore_signal"
            | "semaphore_wait"
            | "semaphore_read"
            | "barrier"
            | "device_id"
            | "core_id"
            | "create_semaphore"
            | "get_barrier_semaphore"
            | "trace"
            | "trace_start"
            | "trace_stop",
        ) => {
            return AstOpKind::MosaicSemaphore(String::from(clean_mnemonic));
        }
        (DialectKind::TpuMosaic, "prng_random_bits" | "prng" | "rng_bit_generator") => {
            return AstOpKind::HardwareOp(TpuOpCode::RngBitGenerator);
        }
        (DialectKind::TpuMosaic, "stochastic_convert" | "fptosi" | "sitofp") => {
            return AstOpKind::HardwareOp(TpuOpCode::Convert);
        }
        (DialectKind::TpuMosaic, "dynamic_gather" | "gather") => {
            return AstOpKind::HardwareOp(TpuOpCode::Gather);
        }
        (DialectKind::TpuMosaic, "iota") => {
            return AstOpKind::HardwareOp(TpuOpCode::Iota);
        }
        (
            DialectKind::TpuMosaic,
            "vector_load" | "vector_store" | "load" | "store" | "strided_load" | "strided_store",
        ) => {
            return AstOpKind::MosaicMemoryOp(String::from(clean_mnemonic));
        }
        (DialectKind::TpuMosaic | DialectKind::Vector, "repeat" | "broadcast") => {
            return AstOpKind::HardwareOp(TpuOpCode::BroadcastInDim);
        }
        (DialectKind::TpuMosaic, "rotate" | "roll") => {
            return AstOpKind::HardwareOp(TpuOpCode::DynamicSlice);
        }
        (DialectKind::TpuMosaic, "concat") => return AstOpKind::HardwareOp(TpuOpCode::Concatenate),
        (
            DialectKind::TpuMosaic,
            "pack_subelements"
            | "unpack_subelements"
            | "pack_elementwise"
            | "unpack_elementwise"
            | "memref_squeeze"
            | "memref_bitcast"
            | "relabel"
            | "relayout"
            | "bitcast"
            | "erase_memref_layout"
            | "assume_multiple",
        )
        | (DialectKind::Arith, "bitcast")
        | (DialectKind::Vector, "shape_cast")
        | (DialectKind::MemRef, "reinterpret_cast" | "cast" | "collapse_shape" | "expand_shape") => {
            return AstOpKind::HardwareOp(TpuOpCode::Reshape);
        }
        (DialectKind::TpuMosaic, "region") | (DialectKind::Scf, "if" | "index_switch") => {
            return AstOpKind::Conditional;
        }
        (DialectKind::Scf, "for") => return AstOpKind::ScfFor,
        (DialectKind::Arith, "addi") => return AstOpKind::HardwareOp(TpuOpCode::AddS32),
        (DialectKind::Arith, "addf") => return AstOpKind::HardwareOp(TpuOpCode::AddF32),
        (DialectKind::Arith, "remsi" | "remui" | "remf") => {
            return AstOpKind::HardwareOp(TpuOpCode::Rem);
        }
        (DialectKind::Arith, "andi") => return AstOpKind::HardwareOp(TpuOpCode::And),
        (DialectKind::Arith, "ori") => return AstOpKind::HardwareOp(TpuOpCode::Or),
        (DialectKind::Arith, "xori") => return AstOpKind::HardwareOp(TpuOpCode::XorBytes),
        (DialectKind::Arith, "shli") => return AstOpKind::HardwareOp(TpuOpCode::ShiftLeft),
        (DialectKind::Arith, "shrsi") => {
            return AstOpKind::HardwareOp(TpuOpCode::ShiftRightArithmetic);
        }
        (DialectKind::Arith, "shrui") => {
            return AstOpKind::HardwareOp(TpuOpCode::ShiftRightLogical);
        }
        (DialectKind::Arith, "negf") => return AstOpKind::HardwareOp(TpuOpCode::NegF32),
        (
            DialectKind::Arith,
            "index_cast" | "extsi" | "extui" | "trunci" | "sitofp" | "uitofp" | "fptosi" | "fptoui"
            | "extf" | "truncf",
        ) => return AstOpKind::HardwareOp(TpuOpCode::Convert),
        (DialectKind::Vector, "insert") => {
            return AstOpKind::HardwareOp(TpuOpCode::DynamicUpdateSlice);
        }
        (DialectKind::Vector, "multi_reduction" | "reduction") => {
            return AstOpKind::HardwareOp(TpuOpCode::ReduceSumF32);
        }
        (DialectKind::Vector, "transfer_read" | "transfer_write" | "load" | "store") => {
            return AstOpKind::MosaicMemoryOp(format!("vector.{clean_mnemonic}"));
        }
        (DialectKind::MemRef, "load" | "store" | "alloc" | "alloca") => {
            return AstOpKind::MosaicMemoryOp(format!("memref.{clean_mnemonic}"));
        }
        _ => {}
    }

    // Unified StableHLO / MHLO / VHLO / XLA HLO classification
    match clean_mnemonic {
        "return" => AstOpKind::Return,
        "parameter" => {
            let idx = attrs
                .get("parameter_number")
                .and_then(MlirAttribute::as_usize)
                .unwrap_or(0);
            AstOpKind::Parameter { index: idx }
        }
        "tuple" => AstOpKind::Tuple,
        "get_tuple_element" | "get-tuple-element" => {
            let idx = attrs
                .get("index")
                .and_then(MlirAttribute::as_usize)
                .unwrap_or(0);
            AstOpKind::GetTupleElement { index: idx }
        }
        "reduce" => {
            let fallback = match attrs.get("applies_op").and_then(MlirAttribute::as_str) {
                Some(op_s) if op_s.ends_with("maximum") || op_s.ends_with("max") => {
                    TpuOpCode::ReduceMax
                }
                Some(op_s) if op_s.ends_with("minimum") || op_s.ends_with("min") => {
                    TpuOpCode::ReduceMin
                }
                Some(op_s) if op_s.rsplit('.').next() == Some("and") => TpuOpCode::And,
                Some(op_s) if op_s.rsplit('.').next() == Some("or") => TpuOpCode::Or,
                _ => TpuOpCode::ReduceSumF32,
            };
            let resolved = resolve_reduction_region_opcode(regions, fallback);
            AstOpKind::HardwareOp(resolved)
        }
        "all_reduce" | "all-reduce" | "cross-replica-sum" => {
            AstOpKind::HardwareOp(TpuOpCode::AllReduceSumF32)
        }
        "reduce_scatter" | "reduce-scatter" => AstOpKind::HardwareOp(TpuOpCode::ReduceScatter),
        "while" => AstOpKind::While,
        "if" | "case" | "conditional" => AstOpKind::Conditional,
        "add" | "add_f32" => {
            let is_int = matches!(
                elem_type,
                ElementType::S32
                    | ElementType::S64
                    | ElementType::S16
                    | ElementType::S8
                    | ElementType::S4
                    | ElementType::S2
                    | ElementType::U32
                    | ElementType::U64
                    | ElementType::U16
                    | ElementType::U8
                    | ElementType::U4
                    | ElementType::U2
            );
            AstOpKind::HardwareOp(if is_int {
                TpuOpCode::AddS32
            } else {
                TpuOpCode::AddF32
            })
        }
        "add_s32" | "s32_add" => AstOpKind::HardwareOp(TpuOpCode::AddS32),
        "subtract" | "sub" | "sub_f32" => AstOpKind::HardwareOp(TpuOpCode::SubF32),
        "multiply" | "mul" | "mul_f32" => AstOpKind::HardwareOp(TpuOpCode::MulF32),
        "divide" | "div" | "div_f32" => AstOpKind::HardwareOp(TpuOpCode::DivF32),
        "remainder" | "rem" => AstOpKind::HardwareOp(TpuOpCode::Rem),
        "maximum" | "max" | "max_f32" => AstOpKind::HardwareOp(TpuOpCode::MaxF32),
        "minimum" | "min" | "min_f32" => AstOpKind::HardwareOp(TpuOpCode::MinF32),
        "power" | "pow" => AstOpKind::HardwareOp(TpuOpCode::Pow),
        "atan2" => AstOpKind::HardwareOp(TpuOpCode::Atan2),
        "dot" | "dot_general" | "dot-general" | "dotgeneralf32" | "ragged_dot" | "sparse_dot" => {
            AstOpKind::HardwareOp(TpuOpCode::DotGeneralF32)
        }
        "convolution" | "dynamic_conv" | "DynamicConv" => {
            AstOpKind::HardwareOp(TpuOpCode::Convolution)
        }
        "negate" | "neg" | "neg_f32" => AstOpKind::HardwareOp(TpuOpCode::NegF32),
        "exponential" | "exp" | "exp_f32" => AstOpKind::HardwareOp(TpuOpCode::ExpF32),
        "exponential_minus_one" | "expm1" => AstOpKind::HardwareOp(TpuOpCode::Expm1),
        "log" => AstOpKind::HardwareOp(TpuOpCode::Log),
        "log_plus_one" | "log1p" => AstOpKind::HardwareOp(TpuOpCode::Log1p),
        "logistic" => AstOpKind::HardwareOp(TpuOpCode::Logistic),
        "tanh" | "tanh_f32" => AstOpKind::HardwareOp(TpuOpCode::TanhF32),
        "erf" => AstOpKind::HardwareOp(TpuOpCode::Erf),
        "tan" => AstOpKind::HardwareOp(TpuOpCode::Tan),
        "sine" | "sin" => AstOpKind::HardwareOp(TpuOpCode::Sine),
        "cosine" | "cos" => AstOpKind::HardwareOp(TpuOpCode::Cosine),
        "sqrt" => AstOpKind::HardwareOp(TpuOpCode::Sqrt),
        "rsqrt" => AstOpKind::HardwareOp(TpuOpCode::Rsqrt),
        "cbrt" => AstOpKind::HardwareOp(TpuOpCode::Cbrt),
        "abs" => AstOpKind::HardwareOp(TpuOpCode::Abs),
        "floor" => AstOpKind::HardwareOp(TpuOpCode::Floor),
        "ceil" => AstOpKind::HardwareOp(TpuOpCode::Ceil),
        "round_nearest_even" => AstOpKind::HardwareOp(TpuOpCode::RoundNearestEven),
        "round_nearest_afz" => AstOpKind::HardwareOp(TpuOpCode::RoundNearestAfz),
        "sign" => AstOpKind::HardwareOp(TpuOpCode::Sign),
        "is_finite" | "is-finite" => AstOpKind::HardwareOp(TpuOpCode::IsFinite),
        "not" => AstOpKind::HardwareOp(TpuOpCode::Not),
        "and" => AstOpKind::HardwareOp(TpuOpCode::And),
        "or" => AstOpKind::HardwareOp(TpuOpCode::Or),
        "xor" | "xor_u8" => AstOpKind::HardwareOp(TpuOpCode::XorBytes),
        "shift_left" | "shift-left" => AstOpKind::HardwareOp(TpuOpCode::ShiftLeft),
        "shift_right_arithmetic" | "shift-right-arithmetic" => {
            AstOpKind::HardwareOp(TpuOpCode::ShiftRightArithmetic)
        }
        "shift_right_logical" | "shift-right-logical" => {
            AstOpKind::HardwareOp(TpuOpCode::ShiftRightLogical)
        }
        "popcnt" | "population_count" | "population-count" => {
            AstOpKind::HardwareOp(TpuOpCode::PopulationCount)
        }
        "count_leading_zeros" | "count-leading-zeros" | "clz" => {
            AstOpKind::HardwareOp(TpuOpCode::CountLeadingZeros)
        }
        "compare" => AstOpKind::HardwareOp(resolve_compare_opcode(attrs)),
        "compare_eq" => AstOpKind::HardwareOp(TpuOpCode::CompareEq),
        "compare_lt" => AstOpKind::HardwareOp(TpuOpCode::CompareLt),
        "compare_gt" => AstOpKind::HardwareOp(TpuOpCode::CompareGt),
        "select" => AstOpKind::HardwareOp(TpuOpCode::Select),
        "clamp" => AstOpKind::HardwareOp(TpuOpCode::Clamp),
        "iota" | "dynamic_iota" => AstOpKind::HardwareOp(TpuOpCode::Iota),
        "reverse" => AstOpKind::HardwareOp(TpuOpCode::Reverse),
        "bitcast_convert" | "bitcast-convert" => AstOpKind::HardwareOp(TpuOpCode::BitcastConvert),
        "reshape" | "dynamic_reshape" | "bitcast" | "copy" => {
            AstOpKind::HardwareOp(TpuOpCode::Reshape)
        }
        "transpose" => AstOpKind::HardwareOp(TpuOpCode::Transpose),
        "broadcast_in_dim" | "broadcast-in-dim" | "broadcast" | "dynamic_broadcast_in_dim" => {
            AstOpKind::HardwareOp(TpuOpCode::BroadcastInDim)
        }
        "slice" | "real" | "imag" => AstOpKind::HardwareOp(TpuOpCode::Slice),
        "dynamic_slice" | "dynamic-slice" => AstOpKind::HardwareOp(TpuOpCode::DynamicSlice),
        "dynamic_update_slice" | "dynamic-update-slice" => {
            AstOpKind::HardwareOp(TpuOpCode::DynamicUpdateSlice)
        }
        "concatenate" | "complex" => AstOpKind::HardwareOp(TpuOpCode::Concatenate),
        "convert" | "batch_norm_inference" | "batch_norm_training" | "batch_norm_grad" => {
            AstOpKind::HardwareOp(TpuOpCode::Convert)
        }
        "constant" => AstOpKind::HardwareOp(TpuOpCode::Constant),
        "pad" | "dynamic_pad" => AstOpKind::HardwareOp(TpuOpCode::Pad),
        "gather" => AstOpKind::HardwareOp(TpuOpCode::Gather),
        "scatter" | "select_and_scatter" => AstOpKind::HardwareOp(TpuOpCode::Scatter),
        "reduce_window" | "reduce-window" => AstOpKind::HardwareOp(TpuOpCode::ReduceWindow),
        "sort" => AstOpKind::HardwareOp(TpuOpCode::Sort),
        "top_k" | "topk" => AstOpKind::HardwareOp(TpuOpCode::TopK),
        "rng_bit_generator" | "rng-bit-generator" | "rng" | "prng_random_bits" => {
            AstOpKind::HardwareOp(TpuOpCode::RngBitGenerator)
        }
        "cholesky" => AstOpKind::HardwareOp(TpuOpCode::Cholesky),
        "triangular_solve" | "triangular-solve" => {
            AstOpKind::HardwareOp(TpuOpCode::TriangularSolve)
        }
        "fft" => AstOpKind::HardwareOp(TpuOpCode::Fft),
        "uniform_quantize" => AstOpKind::HardwareOp(TpuOpCode::UniformQuantize),
        "uniform_dequantize" => AstOpKind::HardwareOp(TpuOpCode::UniformDequantize),
        "all_gather" | "all-gather" => AstOpKind::HardwareOp(TpuOpCode::AllGather),
        "all_to_all" | "all-to-all" => AstOpKind::HardwareOp(TpuOpCode::AllToAll),
        "collective_permute" | "collective-permute" | "collective_broadcast" => {
            AstOpKind::HardwareOp(TpuOpCode::CollectivePermute)
        }
        "send" => AstOpKind::HardwareOp(TpuOpCode::Send),
        "recv" => AstOpKind::HardwareOp(TpuOpCode::Recv),
        "custom_call" | "custom-call" | "infeed" | "outfeed" | "partition_id" | "replica_id"
        | "AsyncStart" | "AsyncUpdate" | "AsyncDone" => {
            AstOpKind::HardwareOp(TpuOpCode::CustomCall)
        }
        "reduce_max" => AstOpKind::HardwareOp(TpuOpCode::ReduceMax),
        "reduce_min" => AstOpKind::HardwareOp(TpuOpCode::ReduceMin),
        "reduce_sum" => AstOpKind::HardwareOp(TpuOpCode::ReduceSumF32),
        "next_after" | "next-after" => AstOpKind::HardwareOp(TpuOpCode::NextAfter),
        "dynamic_gather" | "dynamic-gather" => AstOpKind::HardwareOp(TpuOpCode::DynamicGather),
        "real_dynamic_slice" | "real-dynamic-slice" => {
            AstOpKind::HardwareOp(TpuOpCode::RealDynamicSlice)
        }
        "ragged_all_to_all" | "ragged-all-to-all" => {
            AstOpKind::HardwareOp(TpuOpCode::RaggedAllToAll)
        }
        "send_done" | "send-done" => AstOpKind::HardwareOp(TpuOpCode::SendDone),
        "recv_done" | "recv-done" => AstOpKind::HardwareOp(TpuOpCode::RecvDone),
        "conj" => AstOpKind::HardwareOp(TpuOpCode::Conj),
        "acosh" => AstOpKind::HardwareOp(TpuOpCode::Acosh),
        "asinh" => AstOpKind::HardwareOp(TpuOpCode::Asinh),
        "atanh" => AstOpKind::HardwareOp(TpuOpCode::Atanh),
        "sinh" => AstOpKind::HardwareOp(TpuOpCode::Sinh),
        "cosh" => AstOpKind::HardwareOp(TpuOpCode::Cosh),
        "acos" => AstOpKind::HardwareOp(TpuOpCode::Acos),
        "asin" => AstOpKind::HardwareOp(TpuOpCode::Asin),
        "atan" => AstOpKind::HardwareOp(TpuOpCode::Atan),
        "erfc" => AstOpKind::HardwareOp(TpuOpCode::Erfc),
        "erf_inv" | "erfinv" | "erf-inv" => AstOpKind::HardwareOp(TpuOpCode::ErfInv),
        "threefry2x32_fused" | "threefry-2x32-fused" => {
            AstOpKind::HardwareOp(TpuOpCode::Threefry2x32Fused)
        }
        "fused_elementwise" | "fused-elementwise" => {
            AstOpKind::HardwareOp(TpuOpCode::FusedElementwise)
        }
        "diagonal_extract" | "diagonal-extract" => {
            AstOpKind::HardwareOp(TpuOpCode::DiagonalExtract)
        }
        "trace_sum" | "trace-sum" => AstOpKind::HardwareOp(TpuOpCode::TraceSum),
        "outer_product_f32" | "outer-product-f32" => {
            AstOpKind::HardwareOp(TpuOpCode::OuterProductF32)
        }
        "lgamma" => AstOpKind::HardwareOp(TpuOpCode::Lgamma),
        "digamma" => AstOpKind::HardwareOp(TpuOpCode::Digamma),
        "bessel_i1e" | "bessel-i1e" => AstOpKind::HardwareOp(TpuOpCode::BesselI1e),
        "reduce_precision" | "reduce-precision" => {
            AstOpKind::HardwareOp(TpuOpCode::ReducePrecision)
        }
        "outbound_dma" => AstOpKind::HardwareOp(TpuOpCode::OutboundDma),
        "wait_dma_op" => AstOpKind::HardwareOp(TpuOpCode::WaitDma),
        "semaphore_signal_op" => AstOpKind::HardwareOp(TpuOpCode::SemaphoreSignal),
        "semaphore_wait_op" => AstOpKind::HardwareOp(TpuOpCode::SemaphoreWait),
        "broadcast_in_sublanes_op" => AstOpKind::HardwareOp(TpuOpCode::BroadcastInSublanes),
        "rotate_sublanes" => AstOpKind::HardwareOp(TpuOpCode::RotateSublanes),
        "optimization_barrier"
        | "after_all"
        | "create_token"
        | "domain"
        | "compute_reshape_shape"
        | "cstr_reshapable"
        | "get_dimension_size"
        | "set_dimension_size" => AstOpKind::BarrierOrToken,
        _ => AstOpKind::HardwareOp(TpuOpCode::Identity),
    }
}

/// Resolves the [`TpuOpCode`] for a `compare` operation from its parsed `comparison_direction` attribute.
///
/// # Arguments
///
/// * `attrs` - Parsed operation attribute map.
#[must_use]
pub(super) fn resolve_compare_opcode(attrs: &BTreeMap<String, MlirAttribute>) -> TpuOpCode {
    match attrs.get("comparison_direction") {
        Some(MlirAttribute::ComparisonDirection(
            ComparisonDirection::Lt | ComparisonDirection::Le,
        )) => TpuOpCode::CompareLt,
        Some(MlirAttribute::ComparisonDirection(
            ComparisonDirection::Gt | ComparisonDirection::Ge,
        )) => TpuOpCode::CompareGt,
        _ => TpuOpCode::CompareEq,
    }
}

/// Inspects the nested combiner region of a `reduce`, `all_reduce`, `reduce_window`, or `scatter`
/// operation to determine its [`crate::types::CollectiveReductionOp`].
///
/// # Arguments
///
/// * `regions` - Nested regions attached to the operation.
#[must_use]
pub fn extract_region_reduction_kind(
    regions: &[AstRegion],
) -> Option<crate::types::CollectiveReductionOp> {
    for region in regions {
        for block in &region.blocks {
            for op in &block.operations {
                match op.mnemonic.as_str() {
                    "maximum" | "max" | "max_f32" | "maxsi" | "maxnumf" => {
                        return Some(crate::types::CollectiveReductionOp::Max);
                    }
                    "minimum" | "min" | "min_f32" | "minsi" | "minnumf" => {
                        return Some(crate::types::CollectiveReductionOp::Min);
                    }
                    "multiply" | "mul" | "mul_f32" | "muli" | "mulf" | "and" | "andi" => {
                        return Some(crate::types::CollectiveReductionOp::Product);
                    }
                    "add" | "add_f32" | "addi" | "addf" | "or" | "ori" | "xor" => {
                        return Some(crate::types::CollectiveReductionOp::Sum);
                    }
                    _ => {}
                }
            }
        }
    }
    None
}

/// Returns `true` when `scatter`'s nested region returns the update operand directly without
/// combining (`add`/`mul`/`max`/`min`).
///
/// # Arguments
///
/// * `regions` - Nested regions attached to the `scatter` operation.
#[must_use]
pub fn region_is_scatter_overwrite(regions: &[AstRegion]) -> bool {
    !regions.is_empty() && extract_region_reduction_kind(regions).is_none()
}

/// Inspects the nested combiner region of a `reduce` operation to determine the hardware reduction opcode.
///
/// # Arguments
///
/// * `regions` - Nested regions attached to the reduction operation.
/// * `default_op` - Fallback reduction opcode when no combiner region is present.
#[must_use]
pub fn resolve_reduction_region_opcode(regions: &[AstRegion], default_op: TpuOpCode) -> TpuOpCode {
    for region in regions {
        for block in &region.blocks {
            for op in &block.operations {
                if matches!(op.mnemonic.as_str(), "select" | "compare") {
                    return default_op;
                }
            }
        }
    }
    for region in regions {
        for block in &region.blocks {
            for op in &block.operations {
                match op.mnemonic.as_str() {
                    "maximum" | "max" | "max_f32" | "maxsi" | "maxnumf" => {
                        return TpuOpCode::ReduceMax;
                    }
                    "minimum" | "min" | "min_f32" | "minsi" | "minnumf" => {
                        return TpuOpCode::ReduceMin;
                    }
                    "add" | "addi" | "addf" | "multiply" | "mul" | "mulf" | "muli" => {
                        return default_op;
                    }
                    "and" | "andi" => return TpuOpCode::And,
                    "or" | "ori" => return TpuOpCode::Or,
                    _ => {}
                }
            }
        }
    }
    default_op
}
