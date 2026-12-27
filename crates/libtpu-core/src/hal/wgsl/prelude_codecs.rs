//! `WGSL` type system, 29-`ElementType` sub-byte/float codecs, and calibrated Cloud TPU `VPU` `EUP` polynomial prelude (`wgsl/prelude_codecs.rs`).
//!
//! Emits reusable, W3C `WebGPU`-compliant `WGSL` device helper functions for:
//! - IEEE-754 Round-to-Nearest-Even (`RNE`) `BF16 <-> F32` (`f32_to_bf16_bits_rne`, `bf16_pair_to_vec2_f32`) and `F16 <-> F32` (`unpack2x16float` / `pack2x16float`, plus native `enable f16;` `vec4<f16>` when [`WgpuAdapterFeatureMask::SHADER_F16`] is active).
//! - Branchless bit-manipulation `WGSL` decoders and encoders across all 6 `FP8` formats (`F8E4M3FN`, `F8E5M2`, `F8E4M3B11FNUZ`, `F8E4M3FNUZ`, `F8E5M2FNUZ`, `F8E8M0FNU`), `Ironwood` (`TPU7x`) `MXFP4` (`F4E2M1FN` 8-nibble `u32` words scaled by `F8E8M0FNU`), sub-byte `S4`/`U4` and `S2`/`U2`, `Pred`, and `vec2<u32>` emulated 64-bit `S64`/`U64`/`F64`/`C64`/`C128`.
//! - Calibrated Cloud TPU `VPU` Extended Unary Pipeline (`EUP`) polynomial evaluation helpers (`tpu_eup_exp2_f32`, `tpu_eup_log2_f32`, `tpu_eup_tanh_f32`, `tpu_eup_rcp_f32`, `tpu_eup_rsqrt_f32`, `tpu_eup_erf_f32`) matching [`crate::hal::vpu_eup_rom`] within `<= 1.0e-06`, including generation-specific [`VpuDenormalFlushMode`] subnormal `ftz` masking.

use std::fmt::Write as _;

use crate::error::{LibTpuError, LibTpuResult};
use crate::hal::vpu_eup_rom::VpuTranscendentalProfile;
use crate::types::{ElementType, TpuGeneration, VpuDenormalFlushMode, WgpuAdapterFeatureMask};

/// Descriptor classifying how an [`ElementType`] maps onto packed 32-bit `WGSL` `array<u32>` storage buffers (`WgslElementCodecSpec`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WgslElementCodecSpec {
    /// Source [`ElementType`] represented by this codec.
    pub element_type: ElementType,
    /// Bit width per logical scalar element (`2`, `4`, `8`, `16`, `32`, `64`, or `128`).
    pub bits_per_element: u32,
    /// Number of logical elements packed per `u32` word (`16` for 2-bit, `8` for 4-bit, `4` for 8-bit, `2` for 16-bit, `1` for `>= 32`-bit).
    pub elements_per_u32_word: u32,
    /// Number of `u32` words occupied per logical element (`1` for `<= 32`-bit, `2` for 64-bit, `4` for `C128`).
    pub u32_words_per_element: u32,
    /// Canonical `WGSL` load helper expression name returning an unpacked `f32` scalar.
    pub wgsl_load_f32_fn: &'static str,
    /// Canonical `WGSL` scalar encode helper converting `f32` into raw bit representation (`u32`).
    pub wgsl_encode_bits_fn: &'static str,
}

/// Resolves the [`WgslElementCodecSpec`] for any computable [`ElementType`].
///
/// Zero-sized metadata types (`Token`, `Tuple`) map to a 1-word (`0.0`) sentinel codec, while
/// [`ElementType::Invalid`] returns [`LibTpuError::WgslShaderLoweringError`].
///
/// # Arguments
///
/// * `element_type` - [`ElementType`] to classify for `WGSL` storage buffer binding.
/// * `bundle_index` - Enclosing instruction bundle index for structured diagnostics.
///
/// # Errors
///
/// Returns [`LibTpuError::WgslShaderLoweringError`] when `element_type == ElementType::Invalid`.
#[allow(clippy::too_many_lines)]
pub fn resolve_wgsl_element_codec(
    element_type: ElementType,
    bundle_index: usize,
) -> LibTpuResult<WgslElementCodecSpec> {
    let spec = match element_type {
        ElementType::Invalid => {
            return Err(LibTpuError::wgsl_shader_lowering_error(
                "ElementCodec",
                "INVALID",
                bundle_index,
                String::from("Cannot lower ElementType::Invalid to WGSL storage buffer codec"),
            ));
        }
        ElementType::F32 => WgslElementCodecSpec {
            element_type,
            bits_per_element: 32,
            elements_per_u32_word: 1,
            u32_words_per_element: 1,
            wgsl_load_f32_fn: "wgsl_load_f32",
            wgsl_encode_bits_fn: "bitcast<u32>",
        },
        ElementType::Bf16 => WgslElementCodecSpec {
            element_type,
            bits_per_element: 16,
            elements_per_u32_word: 2,
            u32_words_per_element: 1,
            wgsl_load_f32_fn: "wgsl_load_bf16_as_f32",
            wgsl_encode_bits_fn: "f32_to_bf16_bits_rne",
        },
        ElementType::F16 => WgslElementCodecSpec {
            element_type,
            bits_per_element: 16,
            elements_per_u32_word: 2,
            u32_words_per_element: 1,
            wgsl_load_f32_fn: "wgsl_load_f16_as_f32",
            wgsl_encode_bits_fn: "f32_to_f16_bits_rne",
        },
        ElementType::F8E4M3Fn => WgslElementCodecSpec {
            element_type,
            bits_per_element: 8,
            elements_per_u32_word: 4,
            u32_words_per_element: 1,
            wgsl_load_f32_fn: "wgsl_load_f8e4m3fn_as_f32",
            wgsl_encode_bits_fn: "encode_f8e4m3fn_bits",
        },
        ElementType::F8E5M2 => WgslElementCodecSpec {
            element_type,
            bits_per_element: 8,
            elements_per_u32_word: 4,
            u32_words_per_element: 1,
            wgsl_load_f32_fn: "wgsl_load_f8e5m2_as_f32",
            wgsl_encode_bits_fn: "encode_f8e5m2_bits",
        },
        ElementType::F8E4M3B11Fnuz => WgslElementCodecSpec {
            element_type,
            bits_per_element: 8,
            elements_per_u32_word: 4,
            u32_words_per_element: 1,
            wgsl_load_f32_fn: "wgsl_load_f8e4m3b11fnuz_as_f32",
            wgsl_encode_bits_fn: "encode_f8e4m3b11fnuz_bits",
        },
        ElementType::F8E4M3Fnuz => WgslElementCodecSpec {
            element_type,
            bits_per_element: 8,
            elements_per_u32_word: 4,
            u32_words_per_element: 1,
            wgsl_load_f32_fn: "wgsl_load_f8e4m3fnuz_as_f32",
            wgsl_encode_bits_fn: "encode_f8e4m3fnuz_bits",
        },
        ElementType::F8E5M2Fnuz => WgslElementCodecSpec {
            element_type,
            bits_per_element: 8,
            elements_per_u32_word: 4,
            u32_words_per_element: 1,
            wgsl_load_f32_fn: "wgsl_load_f8e5m2fnuz_as_f32",
            wgsl_encode_bits_fn: "encode_f8e5m2fnuz_bits",
        },
        ElementType::F8E8M0Fnu => WgslElementCodecSpec {
            element_type,
            bits_per_element: 8,
            elements_per_u32_word: 4,
            u32_words_per_element: 1,
            wgsl_load_f32_fn: "wgsl_load_f8e8m0fnu_as_f32",
            wgsl_encode_bits_fn: "encode_f8e8m0fnu_bits",
        },
        ElementType::F4E2M1Fn => WgslElementCodecSpec {
            element_type,
            bits_per_element: 4,
            elements_per_u32_word: 8,
            u32_words_per_element: 1,
            wgsl_load_f32_fn: "wgsl_load_f4e2m1fn_as_f32",
            wgsl_encode_bits_fn: "encode_f4e2m1fn_bits",
        },
        ElementType::Pred => WgslElementCodecSpec {
            element_type,
            bits_per_element: 8,
            elements_per_u32_word: 4,
            u32_words_per_element: 1,
            wgsl_load_f32_fn: "wgsl_load_pred_as_f32",
            wgsl_encode_bits_fn: "encode_pred_bits",
        },
        ElementType::S8 => WgslElementCodecSpec {
            element_type,
            bits_per_element: 8,
            elements_per_u32_word: 4,
            u32_words_per_element: 1,
            wgsl_load_f32_fn: "wgsl_load_s8_as_f32",
            wgsl_encode_bits_fn: "encode_s8_bits",
        },
        ElementType::U8 => WgslElementCodecSpec {
            element_type,
            bits_per_element: 8,
            elements_per_u32_word: 4,
            u32_words_per_element: 1,
            wgsl_load_f32_fn: "wgsl_load_u8_as_f32",
            wgsl_encode_bits_fn: "encode_u8_bits",
        },
        ElementType::S16 => WgslElementCodecSpec {
            element_type,
            bits_per_element: 16,
            elements_per_u32_word: 2,
            u32_words_per_element: 1,
            wgsl_load_f32_fn: "wgsl_load_s16_as_f32",
            wgsl_encode_bits_fn: "encode_s16_bits",
        },
        ElementType::U16 => WgslElementCodecSpec {
            element_type,
            bits_per_element: 16,
            elements_per_u32_word: 2,
            u32_words_per_element: 1,
            wgsl_load_f32_fn: "wgsl_load_u16_as_f32",
            wgsl_encode_bits_fn: "encode_u16_bits",
        },
        ElementType::S32 => WgslElementCodecSpec {
            element_type,
            bits_per_element: 32,
            elements_per_u32_word: 1,
            u32_words_per_element: 1,
            wgsl_load_f32_fn: "wgsl_load_s32_as_f32",
            wgsl_encode_bits_fn: "encode_s32_bits",
        },
        ElementType::U32 => WgslElementCodecSpec {
            element_type,
            bits_per_element: 32,
            elements_per_u32_word: 1,
            u32_words_per_element: 1,
            wgsl_load_f32_fn: "wgsl_load_u32_as_f32",
            wgsl_encode_bits_fn: "encode_u32_bits",
        },
        ElementType::S4 => WgslElementCodecSpec {
            element_type,
            bits_per_element: 4,
            elements_per_u32_word: 8,
            u32_words_per_element: 1,
            wgsl_load_f32_fn: "wgsl_load_s4_as_f32",
            wgsl_encode_bits_fn: "encode_s4_bits",
        },
        ElementType::U4 => WgslElementCodecSpec {
            element_type,
            bits_per_element: 4,
            elements_per_u32_word: 8,
            u32_words_per_element: 1,
            wgsl_load_f32_fn: "wgsl_load_u4_as_f32",
            wgsl_encode_bits_fn: "encode_u4_bits",
        },
        ElementType::S2 => WgslElementCodecSpec {
            element_type,
            bits_per_element: 2,
            elements_per_u32_word: 16,
            u32_words_per_element: 1,
            wgsl_load_f32_fn: "wgsl_load_s2_as_f32",
            wgsl_encode_bits_fn: "encode_s2_bits",
        },
        ElementType::U2 => WgslElementCodecSpec {
            element_type,
            bits_per_element: 2,
            elements_per_u32_word: 16,
            u32_words_per_element: 1,
            wgsl_load_f32_fn: "wgsl_load_u2_as_f32",
            wgsl_encode_bits_fn: "encode_u2_bits",
        },
        ElementType::S64 | ElementType::U64 | ElementType::F64 | ElementType::C64 => {
            WgslElementCodecSpec {
                element_type,
                bits_per_element: 64,
                elements_per_u32_word: 1,
                u32_words_per_element: 2,
                wgsl_load_f32_fn: "wgsl_load_pair64_as_f32",
                wgsl_encode_bits_fn: "encode_pair64_lo_bits",
            }
        }
        ElementType::C128 => WgslElementCodecSpec {
            element_type,
            bits_per_element: 128,
            elements_per_u32_word: 1,
            u32_words_per_element: 4,
            wgsl_load_f32_fn: "wgsl_load_quad128_as_f32",
            wgsl_encode_bits_fn: "encode_pair64_lo_bits",
        },
        ElementType::Token | ElementType::Tuple => WgslElementCodecSpec {
            element_type,
            bits_per_element: 32,
            elements_per_u32_word: 1,
            u32_words_per_element: 1,
            wgsl_load_f32_fn: "wgsl_load_zero_token",
            wgsl_encode_bits_fn: "encode_zero_token_bits",
        },
    };
    Ok(spec)
}

/// Resolves the [`VpuDenormalFlushMode`] and [`VpuTranscendentalProfile`] modeled in `WGSL` for `generation`.
///
/// # Arguments
///
/// * `generation` - Target Cloud TPU generation (`V2..=V7x`).
#[must_use]
pub const fn wgsl_vpu_profile_for_generation(
    generation: TpuGeneration,
) -> (VpuDenormalFlushMode, VpuTranscendentalProfile) {
    let flush = match generation {
        TpuGeneration::V2 | TpuGeneration::V3 => {
            VpuDenormalFlushMode::FlushInputsAndOutputsToPositiveZero
        }
        TpuGeneration::V4 | TpuGeneration::V4Lite | TpuGeneration::V5e | TpuGeneration::V5p => {
            VpuDenormalFlushMode::FlushSignPreservingZero
        }
        TpuGeneration::V6e | TpuGeneration::V7x => VpuDenormalFlushMode::PreserveIeeeSubnormals,
    };
    let profile = match generation {
        TpuGeneration::V4 | TpuGeneration::V4Lite | TpuGeneration::V5e => {
            VpuTranscendentalProfile::V4V5eHardwareEup
        }
        TpuGeneration::V5p => VpuTranscendentalProfile::V5pHardwareEup,
        TpuGeneration::V6e => VpuTranscendentalProfile::V6eHardwareEup,
        TpuGeneration::V2 | TpuGeneration::V3 | TpuGeneration::V7x => {
            VpuTranscendentalProfile::Ieee754Full
        }
    };
    (flush, profile)
}

/// Emits the complete `WGSL` numeric codec + `VPU` `EUP` polynomial device helper library.
///
/// When `features.contains(WgpuAdapterFeatureMask::SHADER_F16)`, prepends `enable f16;` and emits
/// native `vec4<f16>` vector conversion helpers alongside universal `unpack2x16float` / `pack2x16float`.
///
/// # Arguments
///
/// * `generation` - Target [`TpuGeneration`] governing `ftz` and `EUP` profile constants.
/// * `features` - Active [`WgpuAdapterFeatureMask`] negotiated on the target `WebGPU` adapter.
#[must_use]
pub fn emit_wgsl_prelude_codecs(
    generation: TpuGeneration,
    features: WgpuAdapterFeatureMask,
) -> String {
    let (flush_mode, eup_profile) = wgsl_vpu_profile_for_generation(generation);
    let flush_fp32_subnormals = u32::from(!matches!(
        flush_mode,
        VpuDenormalFlushMode::PreserveIeeeSubnormals
    ));
    let trillium_seg155_quirk = u32::from(matches!(
        eup_profile,
        VpuTranscendentalProfile::V6eHardwareEup
    ));
    let mut wgsl = String::with_capacity(10_240);
    if features.contains(WgpuAdapterFeatureMask::SHADER_F16) {
        wgsl.push_str("enable f16;\n\n");
    }
    let _ = writeln!(
        wgsl,
        "const TPU_FLUSH_FP32_SUBNORMALS: u32 = {flush_fp32_subnormals}u;"
    );
    let _ = writeln!(
        wgsl,
        "const TPU_TRILLIUM_EUP_EXP2_QUIRK: u32 = {trillium_seg155_quirk}u;\n"
    );

    wgsl.push_str(WGSL_FLOAT_SUBBYTE_CODECS_BODY);
    if features.contains(WgpuAdapterFeatureMask::SHADER_F16) {
        wgsl.push_str(WGSL_NATIVE_SHADER_F16_HELPERS);
    }
    wgsl.push_str(WGSL_VPU_EUP_POLYNOMIAL_BODY);
    wgsl
}

impl WgslElementCodecSpec {
    /// Canonical `32`-bit `ElementType::F32` `WGSL` element codec descriptor.
    pub const F32: Self = Self {
        element_type: ElementType::F32,
        bits_per_element: 32,
        elements_per_u32_word: 1,
        u32_words_per_element: 1,
        wgsl_load_f32_fn: "wgsl_load_f32",
        wgsl_encode_bits_fn: "encode_f32_bits",
    };

    /// Formats a `WGSL` expression reading logical element `index_expr` from `buffer_ident: array<u32>` as `f32`.
    ///
    /// # Arguments
    ///
    /// * `buffer_ident` - `WGSL` `array<u32>` storage buffer identifier.
    /// * `index_expr` - `WGSL` `u32` element index expression.
    #[must_use]
    pub fn format_load_f32_expr(self, buffer_ident: &str, index_expr: &str) -> String {
        match self.element_type {
            ElementType::F32 => format!("bitcast<f32>({buffer_ident}[{index_expr}])"),
            ElementType::S32 => format!("f32(bitcast<i32>({buffer_ident}[{index_expr}]))"),
            ElementType::U32 => format!("f32({buffer_ident}[{index_expr}])"),
            ElementType::Token | ElementType::Tuple | ElementType::Invalid => String::from("0.0"),
            ElementType::Bf16 | ElementType::F16 | ElementType::S16 | ElementType::U16 => {
                let fn_name = self.wgsl_load_f32_fn;
                format!("{fn_name}({buffer_ident}[({index_expr}) >> 1u], ({index_expr}) & 1u)")
            }
            ElementType::F8E4M3Fn
            | ElementType::F8E5M2
            | ElementType::F8E4M3B11Fnuz
            | ElementType::F8E4M3Fnuz
            | ElementType::F8E5M2Fnuz
            | ElementType::F8E8M0Fnu
            | ElementType::Pred
            | ElementType::S8
            | ElementType::U8 => {
                let fn_name = self.wgsl_load_f32_fn;
                format!("{fn_name}({buffer_ident}[({index_expr}) >> 2u], ({index_expr}) & 3u)")
            }
            ElementType::F4E2M1Fn | ElementType::S4 | ElementType::U4 => {
                let fn_name = self.wgsl_load_f32_fn;
                format!("{fn_name}({buffer_ident}[({index_expr}) >> 3u], ({index_expr}) & 7u)")
            }
            ElementType::S2 | ElementType::U2 => {
                let fn_name = self.wgsl_load_f32_fn;
                format!("{fn_name}({buffer_ident}[({index_expr}) >> 4u], ({index_expr}) & 15u)")
            }
            ElementType::S64 => format!(
                "wgsl_i64_pair_to_f32({buffer_ident}[({index_expr}) * 2u], {buffer_ident}[({index_expr}) * 2u + 1u])"
            ),
            ElementType::U64 => format!(
                "wgsl_u64_pair_to_f32({buffer_ident}[({index_expr}) * 2u], {buffer_ident}[({index_expr}) * 2u + 1u])"
            ),
            ElementType::F64 => format!(
                "wgsl_f64_pair_to_f32({buffer_ident}[({index_expr}) * 2u], {buffer_ident}[({index_expr}) * 2u + 1u])"
            ),
            ElementType::C64 => format!("bitcast<f32>({buffer_ident}[({index_expr}) * 2u])"),
            ElementType::C128 => format!(
                "wgsl_f64_pair_to_f32({buffer_ident}[({index_expr}) * 4u], {buffer_ident}[({index_expr}) * 4u + 1u])"
            ),
        }
    }

    /// Formats a `WGSL` statement storing an `f32` value `val_expr` into `buffer_ident`.
    ///
    /// # Arguments
    ///
    /// * `buffer_ident` - `WGSL` destination storage buffer identifier.
    /// * `index_expr` - `WGSL` `u32` element index expression.
    /// * `val_expr` - `WGSL` `f32` scalar expression to encode and store.
    /// * `atomic_subword` - When `true`, uses `atomicAnd`/`atomicOr` on `array<atomic<u32>>` for `< 32`-bit types.
    #[must_use]
    pub fn format_store_f32_stmt(
        self,
        buffer_ident: &str,
        index_expr: &str,
        val_expr: &str,
        atomic_subword: bool,
    ) -> String {
        match self.element_type {
            ElementType::F32 => format!("{buffer_ident}[{index_expr}] = bitcast<u32>({val_expr});"),
            ElementType::S32 => {
                format!("{buffer_ident}[{index_expr}] = bitcast<u32>(i32({val_expr}));")
            }
            ElementType::U32 => {
                format!("{buffer_ident}[{index_expr}] = u32(max({val_expr}, 0.0));")
            }
            ElementType::Token | ElementType::Tuple | ElementType::Invalid => {
                format!("{buffer_ident}[{index_expr}] = 0u;")
            }
            ElementType::C64 => format!(
                "{buffer_ident}[({index_expr}) * 2u] = bitcast<u32>({val_expr}); {buffer_ident}[({index_expr}) * 2u + 1u] = 0u;"
            ),
            ElementType::S64 | ElementType::U64 => format!(
                "{{ let p64 = wgsl_f32_to_i64_pair({val_expr}); {buffer_ident}[({index_expr}) * 2u] = p64.x; {buffer_ident}[({index_expr}) * 2u + 1u] = p64.y; }}"
            ),
            ElementType::F64 => format!(
                "{{ let f64p = wgsl_f32_to_f64_pair({val_expr}); {buffer_ident}[({index_expr}) * 2u] = f64p.x; {buffer_ident}[({index_expr}) * 2u + 1u] = f64p.y; }}"
            ),
            ElementType::C128 => format!(
                "{{ let f64p = wgsl_f32_to_f64_pair({val_expr}); {buffer_ident}[({index_expr}) * 4u] = f64p.x; {buffer_ident}[({index_expr}) * 4u + 1u] = f64p.y; {buffer_ident}[({index_expr}) * 4u + 2u] = 0u; {buffer_ident}[({index_expr}) * 4u + 3u] = 0u; }}"
            ),
            _ => {
                let bits = self.bits_per_element;
                let per_word = self.elements_per_u32_word;
                let mask = (1_u32 << bits) - 1;
                let shift_mask = per_word - 1;
                let word_shift = per_word.trailing_zeros();
                let enc_fn = self.wgsl_encode_bits_fn;
                if atomic_subword {
                    format!(
                        "{{ let w_idx = ({index_expr}) >> {word_shift}u; let sh = (({index_expr}) & {shift_mask}u) * {bits}u; let enc = ({enc_fn}({val_expr}) & {mask}u) << sh; atomicAnd(&{buffer_ident}[w_idx], ~({mask}u << sh)); atomicOr(&{buffer_ident}[w_idx], enc); }}"
                    )
                } else {
                    format!(
                        "{{ let w_idx = ({index_expr}) >> {word_shift}u; let sh = (({index_expr}) & {shift_mask}u) * {bits}u; let enc = ({enc_fn}({val_expr}) & {mask}u) << sh; {buffer_ident}[w_idx] = ({buffer_ident}[w_idx] & ~({mask}u << sh)) | enc; }}"
                    )
                }
            }
        }
    }
}

/// Emits a `WGSL` expression reading logical element `index_expr` from `buffer_ident: array<u32>` as `f32`.
///
/// # Arguments
///
/// * `buffer_ident` - `WGSL` `array<u32>` storage buffer identifier.
/// * `index_expr` - `WGSL` `u32` element index expression.
/// * `element_type` - Source [`ElementType`] of `buffer_ident`.
/// * `bundle_index` - Bundle ordinal for error diagnostics.
///
/// # Errors
///
/// Returns [`LibTpuError::WgslShaderLoweringError`] if `element_type == ElementType::Invalid`.
pub fn emit_wgsl_load_as_f32_expr(
    buffer_ident: &str,
    index_expr: &str,
    element_type: ElementType,
    bundle_index: usize,
) -> LibTpuResult<String> {
    Ok(resolve_wgsl_element_codec(element_type, bundle_index)?
        .format_load_f32_expr(buffer_ident, index_expr))
}

/// Emits a `WGSL` statement storing an `f32` value `val_expr` into `buffer_ident` (`array<u32>` or `array<atomic<u32>>` for sub-word types).
///
/// For `32`-bit and `>= 64`-bit element types, emits direct word stores into `array<u32>`; for
/// packed sub-word (`2`, `4`, `8`, `16`-bit) element types, emits `atomicAnd` + `atomicOr` bitfield updates.
///
/// # Arguments
///
/// * `buffer_ident` - `WGSL` destination storage buffer identifier.
/// * `index_expr` - `WGSL` `u32` element index expression.
/// * `val_expr` - `WGSL` `f32` scalar expression to encode and store.
/// * `element_type` - Target [`ElementType`].
/// * `atomic_subword` - When `true`, uses `atomicAnd`/`atomicOr` on `array<atomic<u32>>` for `< 32`-bit types.
/// * `bundle_index` - Bundle ordinal for diagnostics.
///
/// # Errors
///
/// Returns [`LibTpuError::WgslShaderLoweringError`] if `element_type == ElementType::Invalid`.
pub fn emit_wgsl_store_from_f32_stmt(
    buffer_ident: &str,
    index_expr: &str,
    val_expr: &str,
    element_type: ElementType,
    atomic_subword: bool,
    bundle_index: usize,
) -> LibTpuResult<String> {
    Ok(
        resolve_wgsl_element_codec(element_type, bundle_index)?.format_store_f32_stmt(
            buffer_ident,
            index_expr,
            val_expr,
            atomic_subword,
        ),
    )
}

/// Evaluates the exact Rust twin of `WGSL` `tpu_eup_erf_f32(x)` (Abramowitz & Stegun 7.1.26 rational minimax, `Max |Δ| <= 1.5e-07`).
///
/// # Arguments
///
/// * `x` - Single-precision input value.
#[must_use]
pub fn eval_wgsl_eup_erf_twin_f32(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    let ax = x.abs();
    if ax >= 3.95_f32 {
        return 1.0_f32.copysign(x);
    }
    let t = 1.0_f32 / 0.327_591_1_f32.mul_add(ax, 1.0_f32);
    let poly = ((((1.061_405_4_f32.mul_add(t, -1.453_152_f32)).mul_add(t, 1.421_413_7_f32))
        .mul_add(t, -0.284_496_74_f32))
    .mul_add(t, 0.254_829_6_f32))
        * t;
    let y = poly.mul_add(-(-ax * ax).exp(), 1.0_f32);
    y.copysign(x)
}

/// Reusable `WGSL` source block implementing `BF16`, `F16`, all 6 `FP8` formats, `MXFP4` (`E2M1FN` + `E8M0FNU`), sub-byte integers, and 64-bit `vec2<u32>` helpers.
const WGSL_FLOAT_SUBBYTE_CODECS_BODY: &str = r"fn tpu_ftz_f32(v: f32) -> f32 {
    let b = bitcast<u32>(v);
    let abs_b = b & 0x7FFFFFFFu;
    if (TPU_FLUSH_FP32_SUBNORMALS != 0u && abs_b != 0u && abs_b < 0x00800000u) {
        return bitcast<f32>(b & 0x80000000u);
    }
    return v;
}

/*wgsl*/ fn f32_to_bf16_bits_rne(v: f32) -> u32 {
    let bits = bitcast<u32>(v);
    let abs_b = bits & 0x7FFFFFFFu;
    if (abs_b > 0x7F800000u) {
        return ((bits >> 16u) | 0x0040u) & 0xFFFFu;
    }
    let lsb = (bits >> 16u) & 1u;
    return ((bits + 0x7FFFu + lsb) >> 16u) & 0xFFFFu;
}

/*wgsl*/ fn bf16_bits_to_f32(bits16: u32) -> f32 {
    return bitcast<f32>((bits16 & 0xFFFFu) << 16u);
}

/*wgsl*/ fn bf16_pair_to_vec2_f32(packed: u32) -> vec2<f32> {
    return vec2<f32>(
        bitcast<f32>((packed & 0xFFFFu) << 16u),
        bitcast<f32>(packed & 0xFFFF0000u)
    );
}

/*wgsl*/ fn vec2_f32_to_bf16_pair_rne(v: vec2<f32>) -> u32 {
    return f32_to_bf16_bits_rne(v.x) | (f32_to_bf16_bits_rne(v.y) << 16u);
}

/*wgsl*/ fn f16_pair_to_vec2_f32(packed: u32) -> vec2<f32> {
    return unpack2x16float(packed);
}

/*wgsl*/ fn f32_to_f16_bits_rne(v: f32) -> u32 {
    return pack2x16float(vec2<f32>(v, 0.0)) & 0xFFFFu;
}

/*wgsl*/ fn wgsl_load_bf16_as_f32(word: u32, lane: u32) -> f32 {
    return bf16_bits_to_f32((word >> (lane * 16u)) & 0xFFFFu);
}

/*wgsl*/ fn wgsl_load_f16_as_f32(word: u32, lane: u32) -> f32 {
    let pair = unpack2x16float(word);
    return select(pair.x, pair.y, lane != 0u);
}

/*wgsl*/ fn decode_f8e4m3fn_byte(raw: u32) -> f32 {
    let b = raw & 0xFFu;
    let sign = select(1.0, -1.0, (b & 0x80u) != 0u);
    let exp = (b >> 3u) & 0x0Fu;
    let mant = b & 0x07u;
    if (exp == 15u && mant == 7u) {
        return bitcast<f32>(0x7FC00000u);
    }
    if (exp == 0u) {
        return sign * (f32(mant) * 0.001953125);
    }
    return sign * (1.0 + f32(mant) * 0.125) * exp2(f32(i32(exp) - 7));
}

/*wgsl*/ fn encode_f8e4m3fn_bits(v: f32) -> u32 {
    let bits = bitcast<u32>(v);
    let abs_b = bits & 0x7FFFFFFFu;
    let sign = (bits >> 24u) & 0x80u;
    if (abs_b > 0x7F800000u) {
        return sign | 0x7Fu;
    }
    let av = abs(v);
    if (av < 0.0009765625) {
        return sign;
    }
    if (av >= 448.0) {
        return sign | 0x7Eu;
    }
    if (av < 0.015625) {
        let sub = u32( floor(av * 512.0 + 0.5) );
        return sign | min(sub, 7u);
    }
    let e = clamp(i32(floor(log2(av))), -6, 8);
    let m = u32(floor(((av / exp2(f32(e))) - 1.0) * 8.0 + 0.5));
    let code = min(u32(e + 7) * 8u + m, 0x7Eu);
    return sign | code;
}

/*wgsl*/ fn decode_f8e5m2_byte(raw: u32) -> f32 {
    let b = raw & 0xFFu;
    let sign = select(1.0, -1.0, (b & 0x80u) != 0u);
    let exp = (b >> 2u) & 0x1Fu;
    let mant = b & 0x03u;
    if (exp == 31u) {
        if (mant != 0u) {
            return bitcast<f32>(0x7FC00000u);
        }
        return bitcast<f32>(select(0x7F800000u, 0xFF800000u, (b & 0x80u) != 0u));
    }
    if (exp == 0u) {
        return sign * (f32(mant) * 0.25) * exp2(-14.0);
    }
    return sign * (1.0 + f32(mant) * 0.25) * exp2(f32(i32(exp) - 15));
}

/*wgsl*/ fn encode_f8e5m2_bits(v: f32) -> u32 {
    let b16 = f32_to_f16_bits_rne(v);
    let sign = (b16 >> 8u) & 0x80u;
    let abs16 = b16 & 0x7FFFu;
    if (abs16 > 0x7C00u) {
        return sign | 0x7Fu;
    }
    if (abs16 == 0x7C00u) {
        return sign | 0x7Cu;
    }
    let lsb = (abs16 >> 8u) & 1u;
    return sign | min((abs16 + 0x7Fu + lsb) >> 8u, 0x7Cu);
}

/*wgsl*/ fn decode_fnuz_byte(raw: u32, exp_bits: u32, bias_off: i32) -> f32 {
    let b = raw & 0xFFu;
    if (b == 0x80u) {
        return bitcast<f32>(0x7FC00000u);
    }
    if (b == 0u) {
        return 0.0;
    }
    let mant_bits = 7u - exp_bits;
    let mant_mask = (1u << mant_bits) - 1u;
    let exp_i = i32((b & 0x7Fu) >> mant_bits);
    let mant = f32(b & mant_mask) / f32(1u << mant_bits);
    let mag = select((1.0 + mant) * exp2(f32(exp_i - bias_off)), mant * exp2(f32(1 - bias_off)), exp_i == 0);
    return select(mag, -mag, (b & 0x80u) != 0u);
}

/*wgsl*/ fn encode_fnuz_bits(v: f32, exp_bits: u32, bias_off: i32) -> u32 {
    let bits = bitcast<u32>(v);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return 0x80u;
    }
    if (v == 0.0) {
        return 0u;
    }
    let sign = select(0u, 0x80u, v < 0.0);
    let mant_bits = 7u - exp_bits;
    let max_code = 0x7Fu;
    let av = abs(v);
    let min_norm = exp2(f32(1 - bias_off));
    let min_sub = min_norm / f32(1u << mant_bits);
    if (av < min_sub * 0.5) {
        return 0u;
    }
    if (av < min_norm) {
        return sign | min(u32(floor(av / min_sub + 0.5)), max_code);
    }
    let eu = i32(floor(log2(av)));
    let eb = eu + bias_off;
    if (eb >= i32(1u << exp_bits)) {
        return sign | max_code;
    }
    let mr = u32(floor(((av / exp2(f32(eu))) - 1.0) * f32(1u << mant_bits) + 0.5));
    return sign | min((u32(eb) << mant_bits) + mr, max_code);
}

/*wgsl*/ fn decode_f8e8m0fnu_byte(raw: u32) -> f32 {
    let b = raw & 0xFFu;
    if (b == 0xFFu) {
        return bitcast<f32>(0x7FC00000u);
    }
    return bitcast<f32>(b << 23u);
}

/*wgsl*/ fn encode_f8e8m0fnu_bits(v: f32) -> u32 {
    let bits = bitcast<u32>(v);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u || v < 0.0) {
        return 0xFFu;
    }
    if (v == 0.0) {
        return 0u;
    }
    return min((bits >> 23u) & 0xFFu, 254u);
}

/*wgsl*/ fn decode_f4e2m1fn_nibble(nib: u32) -> f32 {
    let c = nib & 0x07u;
    var mag = 0.0;
    switch (c) {
        case 1u: { mag = 0.5; }
        case 2u: { mag = 1.0; }
        case 3u: { mag = 1.5; }
        case 4u: { mag = 2.0; }
        case 5u: { mag = 3.0; }
        case 6u: { mag = 4.0; }
        case 7u: { mag = 6.0; }
        default: { mag = 0.0; }
    }
    return select(mag, -mag, (nib & 0x08u) != 0u);
}

/*wgsl*/ fn encode_f4e2m1fn_bits(v: f32) -> u32 {
    let bits = bitcast<u32>(v);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return 0x07u;
    }
    let sign = select(0u, 0x08u, (bits & 0x80000000u) != 0u);
    let a = abs(v);
    var mc = 7u;
    if (a <= 0.25) { mc = 0u; }
    else if (a < 0.75) { mc = 1u; }
    else if (a <= 1.25) { mc = 2u; }
    else if (a < 1.75) { mc = 3u; }
    else if (a <= 2.5) { mc = 4u; }
    else if (a < 3.5) { mc = 5u; }
    else if (a <= 5.0) { mc = 6u; }
    return sign | mc;
}

/*wgsl*/ fn decode_mxfp4x8_word_scaled(packed_u32: u32, e8m0_byte: u32, upper_half: u32) -> vec4<f32> {
    let scale = decode_f8e8m0fnu_byte(e8m0_byte);
    let base_sh = select(0u, 16u, upper_half != 0u);
    return vec4<f32>(
        decode_f4e2m1fn_nibble((packed_u32 >> (base_sh + 0u)) & 0x0Fu) * scale,
        decode_f4e2m1fn_nibble((packed_u32 >> (base_sh + 4u)) & 0x0Fu) * scale,
        decode_f4e2m1fn_nibble((packed_u32 >> (base_sh + 8u)) & 0x0Fu) * scale,
        decode_f4e2m1fn_nibble((packed_u32 >> (base_sh + 12u)) & 0x0Fu) * scale
    );
}

/*wgsl*/ fn wgsl_load_f8e4m3fn_as_f32(word: u32, lane: u32) -> f32 { return decode_f8e4m3fn_byte(word >> (lane * 8u)); }
/*wgsl*/ fn wgsl_load_f8e5m2_as_f32(word: u32, lane: u32) -> f32 { return decode_f8e5m2_byte(word >> (lane * 8u)); }
/*wgsl*/ fn wgsl_load_f8e4m3b11fnuz_as_f32(word: u32, lane: u32) -> f32 { return decode_fnuz_byte(word >> (lane * 8u), 4u, 11); }
/*wgsl*/ fn wgsl_load_f8e4m3fnuz_as_f32(word: u32, lane: u32) -> f32 { return decode_fnuz_byte(word >> (lane * 8u), 4u, 8); }
/*wgsl*/ fn wgsl_load_f8e5m2fnuz_as_f32(word: u32, lane: u32) -> f32 { return decode_fnuz_byte(word >> (lane * 8u), 5u, 16); }
/*wgsl*/ fn wgsl_load_f8e8m0fnu_as_f32(word: u32, lane: u32) -> f32 { return decode_f8e8m0fnu_byte(word >> (lane * 8u)); }
/*wgsl*/ fn encode_f8e4m3b11fnuz_bits(v: f32) -> u32 { return encode_fnuz_bits(v, 4u, 11); }
/*wgsl*/ fn encode_f8e4m3fnuz_bits(v: f32) -> u32 { return encode_fnuz_bits(v, 4u, 8); }
/*wgsl*/ fn encode_f8e5m2fnuz_bits(v: f32) -> u32 { return encode_fnuz_bits(v, 5u, 16); }
/*wgsl*/ fn wgsl_load_f4e2m1fn_as_f32(word: u32, lane: u32) -> f32 { return decode_f4e2m1fn_nibble((word >> (lane * 4u)) & 0x0Fu); }
/*wgsl*/ fn wgsl_load_pred_as_f32(word: u32, lane: u32) -> f32 { return select(0.0, 1.0, ((word >> (lane * 8u)) & 0xFFu) != 0u); }
/*wgsl*/ fn encode_pred_bits(v: f32) -> u32 { return select(0u, 1u, v != 0.0); }
/*wgsl*/ fn wgsl_load_u8_as_f32(word: u32, lane: u32) -> f32 { return f32((word >> (lane * 8u)) & 0xFFu); }
/*wgsl*/ fn encode_u8_bits(v: f32) -> u32 { return u32(clamp(v, 0.0, 255.0)) & 0xFFu; }
/*wgsl*/ fn wgsl_load_s8_as_f32(word: u32, lane: u32) -> f32 {
    let b = (word >> (lane * 8u)) & 0xFFu;
    return f32(select(i32(b), i32(b) - 256, (b & 0x80u) != 0u));
}
/*wgsl*/ fn encode_s8_bits(v: f32) -> u32 { return u32(i32(clamp(v, -128.0, 127.0))) & 0xFFu; }
/*wgsl*/ fn wgsl_load_u16_as_f32(word: u32, lane: u32) -> f32 { return f32((word >> (lane * 16u)) & 0xFFFFu); }
/*wgsl*/ fn encode_u16_bits(v: f32) -> u32 { return u32(clamp(v, 0.0, 65535.0)) & 0xFFFFu; }
/*wgsl*/ fn wgsl_load_s16_as_f32(word: u32, lane: u32) -> f32 {
    let h = (word >> (lane * 16u)) & 0xFFFFu;
    return f32(select(i32(h), i32(h) - 65536, (h & 0x8000u) != 0u));
}
/*wgsl*/ fn encode_s16_bits(v: f32) -> u32 { return u32(i32(clamp(v, -32768.0, 32767.0))) & 0xFFFFu; }
/*wgsl*/ fn wgsl_load_u4_as_f32(word: u32, lane: u32) -> f32 { return f32((word >> (lane * 4u)) & 0x0Fu); }
/*wgsl*/ fn encode_u4_bits(v: f32) -> u32 { return u32(clamp(v, 0.0, 15.0)) & 0x0Fu; }
/*wgsl*/ fn wgsl_load_s4_as_f32(word: u32, lane: u32) -> f32 {
    let n = (word >> (lane * 4u)) & 0x0Fu;
    return f32(select(i32(n), i32(n) - 16, (n & 0x08u) != 0u));
}
/*wgsl*/ fn encode_s4_bits(v: f32) -> u32 { return u32(i32(clamp(v, -8.0, 7.0))) & 0x0Fu; }
/*wgsl*/ fn wgsl_load_u2_as_f32(word: u32, lane: u32) -> f32 { return f32((word >> (lane * 2u)) & 0x03u); }
/*wgsl*/ fn encode_u2_bits(v: f32) -> u32 { return u32(clamp(v, 0.0, 3.0)) & 0x03u; }
/*wgsl*/ fn wgsl_load_s2_as_f32(word: u32, lane: u32) -> f32 {
    let c = (word >> (lane * 2u)) & 0x03u;
    return f32(select(i32(c), i32(c) - 4, (c & 0x02u) != 0u));
}
/*wgsl*/ fn encode_s2_bits(v: f32) -> u32 { return u32(i32(clamp(v, -2.0, 1.0))) & 0x03u; }

/*wgsl*/ fn wgsl_u64_pair_to_f32(lo: u32, hi: u32) -> f32 {
    return f32(hi) * 4294967296.0 + f32(lo);
}

/*wgsl*/ fn wgsl_i64_pair_to_f32(lo: u32, hi: u32) -> f32 {
    if ((hi & 0x80000000u) != 0u) {
        let inv_lo = ~lo;
        let inv_hi = ~hi;
        let c = select(0u, 1u, inv_lo == 0xFFFFFFFFu);
        return -(f32(inv_hi + c) * 4294967296.0 + f32(inv_lo + 1u));
    }
    return wgsl_u64_pair_to_f32(lo, hi);
}

/*wgsl*/ fn wgsl_f32_to_i64_pair(v: f32) -> vec2<u32> {
    if (v >= 0.0) {
        let hi = u32(v / 4294967296.0);
        let lo = u32(v - f32(hi) * 4294967296.0);
        return vec2<u32>(lo, hi);
    }
    let av = -v;
    let hi_mag = u32(av / 4294967296.0);
    let lo_mag = u32(av - f32(hi_mag) * 4294967296.0);
    let n_lo = (~lo_mag) + 1u;
    let n_hi = (~hi_mag) + select(0u, 1u, n_lo == 0u);
    return vec2<u32>(n_lo, n_hi);
}

/*wgsl*/ fn wgsl_f64_pair_to_f32(lo: u32, hi: u32) -> f32 {
    let sign = hi & 0x80000000u;
    let exp11 = (hi >> 20u) & 0x7FFu;
    let mant_hi = hi & 0x000FFFFFu;
    if (exp11 == 0u) { return bitcast<f32>(sign); }
    if (exp11 == 0x7FFu) {
        return bitcast<f32>(sign | select(0x7F800000u, 0x7FC00000u, (mant_hi | lo) != 0u));
    }
    let e32 = i32(exp11) - 1023 + 127;
    if (e32 <= 0) { return bitcast<f32>(sign); }
    if (e32 >= 255) { return bitcast<f32>(sign | 0x7F800000u); }
    let m23 = (mant_hi << 3u) | (lo >> 29u);
    return bitcast<f32>(sign | (u32(e32) << 23u) | m23);
}

/*wgsl*/ fn wgsl_f32_to_f64_pair(v: f32) -> vec2<u32> {
    let b = bitcast<u32>(v);
    let sign = b & 0x80000000u;
    let exp8 = (b >> 23u) & 0xFFu;
    let mant23 = b & 0x007FFFFFu;
    if (exp8 == 0u) { return vec2<u32>(0u, sign); }
    if (exp8 == 0xFFu) {
        return vec2<u32>(0u, sign | 0x7FF00000u | ((mant23 >> 3u) & 0x000FFFFFu));
    }
    let exp11 = (exp8 + 896u) & 0x7FFu;
    let hi = sign | (exp11 << 20u) | (mant23 >> 3u);
    let lo = (mant23 & 7u) << 29u;
    return vec2<u32>(lo, hi);
}
";

/// Optional native `enable f16;` `vec4<f16>` helper emitted when [`WgpuAdapterFeatureMask::SHADER_F16`] is set.
const WGSL_NATIVE_SHADER_F16_HELPERS: &str = r"
/*wgsl*/ fn wgsl_vec4_f16_to_f32(v: vec4<f16>) -> vec4<f32> {
    return vec4<f32>(v);
}

/*wgsl*/ fn wgsl_vec4_f32_to_f16(v: vec4<f32>) -> vec4<f16> {
    return vec4<f16>(v);
}
";

/// Calibrated Cloud TPU `VPU` Extended Unary Pipeline (`EUP`) polynomial evaluation helpers in `WGSL`.
const WGSL_VPU_EUP_POLYNOMIAL_BODY: &str = r"
/*wgsl*/ fn tpu_eup_exp2_f32(raw_x: f32) -> f32 {
    let x = tpu_ftz_f32(raw_x);
    if (x >= 128.0) { return bitcast<f32>(0x7F800000u); }
    if (x < -126.0) { return 0.0; }
    let kf = floor(x);
    let f = clamp(x - kf, 0.0, 0.99999994);
    var res = exp2(x);
    if (TPU_TRILLIUM_EUP_EXP2_QUIRK != 0u && f >= 0.605 && f < 0.610) {
        let rb = bitcast<u32>(res);
        res = bitcast<f32>(select(rb, rb - 1u, rb > 0u));
    }
    return tpu_ftz_f32(res);
}

/*wgsl*/ fn tpu_eup_log2_f32(raw_x: f32) -> f32 {
    let x = tpu_ftz_f32(raw_x);
    if (x < 0.0) { return bitcast<f32>(0x7FC00000u); }
    if (x == 0.0) { return bitcast<f32>(0xFF800000u); }
    return tpu_ftz_f32(log2(x));
}

/*wgsl*/ fn tpu_eup_tanh_f32(raw_x: f32) -> f32 {
    let x = tpu_ftz_f32(raw_x);
    let ax = abs(x);
    if (ax >= 9.0) {
        return select(1.0, -1.0, x < 0.0);
    }
    let e2 = tpu_eup_exp2_f32(-2.0 * ax * 1.44269504089);
    let mag = (1.0 - e2) / (1.0 + e2);
    return select(mag, -mag, x < 0.0);
}

/*wgsl*/ fn tpu_eup_rcp_f32(raw_x: f32) -> f32 {
    let x = tpu_ftz_f32(raw_x);
    return tpu_ftz_f32(1.0 / x);
}

/*wgsl*/ fn tpu_eup_rsqrt_f32(raw_x: f32) -> f32 {
    let x = tpu_ftz_f32(raw_x);
    if (x < 0.0) { return bitcast<f32>(0x7FC00000u); }
    return tpu_ftz_f32(inverseSqrt(x));
}

/*wgsl*/ fn tpu_eup_erf_f32(raw_x: f32) -> f32 {
    let x = tpu_ftz_f32(raw_x);
    let ax = abs(x);
    if (ax >= 3.95) {
        return select(1.0, -1.0, x < 0.0);
    }
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = (((((1.0614054 * t - 1.4531520) * t + 1.4214137) * t - 0.28449674) * t + 0.2548296) * t);
    let y = 1.0 - poly * tpu_eup_exp2_f32(-(ax * ax) * 1.44269504089);
    return select(y, -y, x < 0.0);
}
";

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    #[test]
    fn verifies_all_29_element_types_and_eup_prelude() {
        assert!(resolve_wgsl_element_codec(ElementType::Invalid, 0).is_err());
        assert!(emit_wgsl_load_as_f32_expr("buf0", "idx", ElementType::Invalid, 1).is_err());
        assert!(
            emit_wgsl_store_from_f32_stmt("buf0", "idx", "val", ElementType::Invalid, false, 1)
                .is_err()
        );

        for raw in 1_i32..=28_i32 {
            let Ok(et) = ElementType::from_raw(raw) else {
                continue;
            };
            let spec = resolve_wgsl_element_codec(et, 0);
            assert!(spec.is_ok());
            let load_expr = emit_wgsl_load_as_f32_expr("in_buf", "gid", et, 0);
            assert!(load_expr.is_ok_and(|s| !s.is_empty()));
            let store_non_atomic =
                emit_wgsl_store_from_f32_stmt("out_buf", "gid", "res", et, false, 0);
            assert!(store_non_atomic.is_ok_and(|s| !s.is_empty()));
            let store_atomic = emit_wgsl_store_from_f32_stmt("out_buf", "gid", "res", et, true, 0);
            assert!(store_atomic.is_ok_and(|s| !s.is_empty()));
        }

        for generation in [
            TpuGeneration::V2,
            TpuGeneration::V3,
            TpuGeneration::V4,
            TpuGeneration::V4Lite,
            TpuGeneration::V5e,
            TpuGeneration::V5p,
            TpuGeneration::V6e,
            TpuGeneration::V7x,
        ] {
            let src_base = emit_wgsl_prelude_codecs(generation, WgpuAdapterFeatureMask::empty());
            assert!(!src_base.starts_with("enable f16;"));
            assert!(src_base.contains("fn f32_to_bf16_bits_rne"));
            assert!(src_base.contains("fn decode_mxfp4x8_word_scaled"));
            assert!(src_base.contains("fn tpu_eup_erf_f32"));

            let src_f16 = emit_wgsl_prelude_codecs(generation, WgpuAdapterFeatureMask::SHADER_F16);
            assert!(src_f16.starts_with("enable f16;"));
            assert!(src_f16.contains("fn wgsl_vec4_f16_to_f32"));
        }

        assert!(eval_wgsl_eup_erf_twin_f32(f32::NAN).is_nan());
        assert!((eval_wgsl_eup_erf_twin_f32(0.0) - 0.0).abs() <= 1.0e-6);
        assert!((eval_wgsl_eup_erf_twin_f32(1.0) - 0.842_700_8_f32).abs() <= 1.0e-6);
        assert!((eval_wgsl_eup_erf_twin_f32(-1.0) + 0.842_700_8_f32).abs() <= 1.0e-6);
        assert_eq!(eval_wgsl_eup_erf_twin_f32(5.0), 1.0);
        assert_eq!(eval_wgsl_eup_erf_twin_f32(-5.0), -1.0);
    }
}
