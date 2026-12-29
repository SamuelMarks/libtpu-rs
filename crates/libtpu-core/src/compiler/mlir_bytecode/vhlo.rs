//! Complete `OpenXLA` `vhlo` (`v0.9.0`–`v1.11.0+`) bytecode codecs and version passes.
//!
//! Implements all 41 `VhloTypeCode`s, 20 `VhloAttrCode`s, 140 versioned `VHLO_*OpV*` specs,
//! `vhlo -> stablehlo` upgrade, and `stablehlo -> vhlo` portable artifact serialization.
#![allow(unused_imports)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

use super::MlirBytecodeHeader;
use super::stream::{DialectBytecodeReader, DialectBytecodeWriter, MlirSectionId};
use crate::compiler::ast::{
    AstFunctionType, AstModule, AstOperation, AstRegion, ComparisonDirection, ComparisonType,
    DenseElementsAttr, DialectKind, DimensionSize, FftKind, MlirAttribute, MlirType,
    PrecisionLevel, QuantizedElementType, RankedTensorType, RngAlgorithmKind, TransposeMode,
};
use crate::compiler::parser::{classify_ast_operation, legalize_chlo_in_ast_module};
use crate::error::{LibTpuError, LibTpuResult};
use crate::types::ElementType;
use std::collections::BTreeMap;

/// Semantic version `(major, minor, patch)` of the `OpenXLA` `vhlo` portable dialect (`v0.9.0`–`v1.11.0+`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VhloVersion {
    /// Major version component (`0` or `1`).
    pub major: u32,
    /// Minor version component (`9` for `0.9.0`; `0..=11+` for `1.x.y`).
    pub minor: u32,
    /// Patch version component.
    pub patch: u32,
}

impl VhloVersion {
    /// Minimum supported portable artifact version (`v0.9.0`).
    pub const MIN_SUPPORTED: Self = Self::new(0, 9, 0);
    /// Canonical `v1.0.0` `StableHLO` 1.0 baseline.
    pub const V1_0_0: Self = Self::new(1, 0, 0);
    /// `v1.1.0` introducing `dynamic_gather_v2` and `all_to_all_v2` / `all_gather_v2` / `all_reduce_v2`.
    pub const V1_1_0: Self = Self::new(1, 1, 0);
    /// `v1.3.0` introducing `collective_permute_v2`, `reduce_scatter_v2`, and `custom_call_v2`.
    pub const V1_3_0: Self = Self::new(1, 3, 0);
    /// `v1.6.0` introducing `dot_general_v2` and `gather_v2`.
    pub const V1_6_0: Self = Self::new(1, 6, 0);
    /// `v1.9.0` introducing `result_accuracy_v1` transcendental `*_v2` ops (`exp_v2`, `log_v2`, `tanh_v2`, etc.).
    pub const V1_9_0: Self = Self::new(1, 9, 0);
    /// `v1.11.0` introducing `vhlo.dot_general_v3` (`block_scaling_config`, `sparsity_config`, `ext_operands`).
    pub const V1_11_0: Self = Self::new(1, 11, 0);
    /// Current target `vhlo` version (`v1.11.0`).
    pub const CURRENT: Self = Self::V1_11_0;
    /// Upstream `libtpu==0.0.54` (`PJRT_Api` `v0.119`) advertised `stablehlo_current_version` (`v1.27.1`).
    pub const V1_27_1: Self = Self::new(1, 27, 1);
    /// Upstream `libtpu==0.0.55` (`PJRT_Api` `v0.120`) advertised `stablehlo_current_version` (`v1.27.4`).
    pub const V1_27_4: Self = Self::new(1, 27, 4);

    /// Constructs a new [`VhloVersion`] from `(major, minor, patch)`.
    ///
    /// # Arguments
    ///
    /// * `major` - Major version number.
    /// * `minor` - Minor version number.
    /// * `patch` - Patch version number.
    #[must_use]
    pub const fn new(major: u32, minor: u32, patch: u32) -> Self {
        Self {
            major,
            minor,
            patch,
        }
    }

    /// Parses a `"major.minor.patch"` string (optionally prefixed with `'v'`) into a [`VhloVersion`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Version string such as `"0.9.0"`, `"v1.9.3"`, or `"1.11.0"`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::CompilationFailed`] if `raw` does not contain three numeric components.
    pub fn parse_str(raw: &str) -> LibTpuResult<Self> {
        let trimmed = raw.trim().trim_start_matches('v');
        let mut parts = trimmed.split('.');
        let parse_part = |opt: Option<&str>| -> Option<u32> { opt?.parse::<u32>().ok() };
        let (Some(major), Some(minor), Some(patch), None) = (
            parse_part(parts.next()),
            parse_part(parts.next()),
            parse_part(parts.next()),
            parts.next(),
        ) else {
            return Err(LibTpuError::CompilationFailed {
                reason: format!("Invalid VHLO version string '{raw}' (expected X.Y.Z)"),
            });
        };
        Ok(Self {
            major,
            minor,
            patch,
        })
    }

    /// Returns `true` if `self >= Self::MIN_SUPPORTED` (`v0.9.0`).
    #[must_use]
    pub fn is_supported(self) -> bool {
        self >= Self::MIN_SUPPORTED
    }

    /// Encodes this [`VhloVersion`] as a 3-varint `(major, minor, patch)` payload for MLIR Section `7` (`kDialectVersions`).
    #[must_use]
    pub fn encode_dialect_version(self) -> Vec<u8> {
        let mut writer = DialectBytecodeWriter::with_capacity(6);
        writer.write_varint(u64::from(self.major));
        writer.write_varint(u64::from(self.minor));
        writer.write_varint(u64::from(self.patch));
        writer.into_bytes()
    }

    /// Decodes a [`VhloVersion`] from a Section `7` (`kDialectVersions`) byte slice.
    ///
    /// # Arguments
    ///
    /// * `bytes` - Raw `VhloBytecodeVersion` payload (`major`, `minor`, `patch` varints).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::MlirBytecodeDecodeError`] if fewer than three varints are present.
    #[allow(clippy::cast_possible_truncation)]
    pub fn decode_dialect_version(bytes: &[u8]) -> LibTpuResult<Self> {
        let mut reader = DialectBytecodeReader::new(bytes, MlirSectionId::DialectVersions.as_u8());
        let major = reader.read_varint()? as u32;
        let minor = reader.read_varint()? as u32;
        let patch = reader.read_varint()? as u32;
        Ok(Self {
            major,
            minor,
            patch,
        })
    }
}

impl std::fmt::Display for VhloVersion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)
    }
}

/// Complete `vhlo_encoding::TypeCode` (`0..=40`) matching `openxla/stablehlo/dialect/VhloBytecode.cpp`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VhloTypeCode {
    /// `!vhlo.bool_v1` (`0`).
    BooleanV1 = 0,
    /// `!vhlo.complex_v1<elem>` (`1`).
    ComplexV1 = 1,
    /// `!vhlo.bf16_v1` (`2`).
    FloatBF16V1 = 2,
    /// `!vhlo.f16_v1` (`3`).
    FloatF16V1 = 3,
    /// `!vhlo.f32_v1` (`4`).
    FloatF32V1 = 4,
    /// `!vhlo.f64_v1` (`5`).
    FloatF64V1 = 5,
    /// `!vhlo.f8E4M3B11FNUZ_v1` (`6`).
    FloatF8E4M3B11FNUZV1 = 6,
    /// `!vhlo.f8E4M3FN_v1` (`7`).
    FloatF8E4M3FNV1 = 7,
    /// `!vhlo.f8E5M2_v1` (`8`).
    FloatF8E5M2V1 = 8,
    /// `!vhlo.func_v1` (`9`).
    FunctionV1 = 9,
    /// `!vhlo.index_v1` (`10`).
    IndexV1 = 10,
    /// `!vhlo.i4_v1` (`11`).
    IntegerSI4V1 = 11,
    /// `!vhlo.i8_v1` (`12`).
    IntegerSI8V1 = 12,
    /// `!vhlo.i16_v1` (`13`).
    IntegerSI16V1 = 13,
    /// `!vhlo.i32_v1` (`14`).
    IntegerSI32V1 = 14,
    /// `!vhlo.i64_v1` (`15`).
    IntegerSI64V1 = 15,
    /// `!vhlo.ui4_v1` (`16`).
    IntegerUI4V1 = 16,
    /// `!vhlo.ui8_v1` (`17`).
    IntegerUI8V1 = 17,
    /// `!vhlo.ui16_v1` (`18`).
    IntegerUI16V1 = 18,
    /// `!vhlo.ui32_v1` (`19`).
    IntegerUI32V1 = 19,
    /// `!vhlo.ui64_v1` (`20`).
    IntegerUI64V1 = 20,
    /// `!vhlo.tensor_v1` without encoding (`21`).
    RankedTensorV1 = 21,
    /// `!vhlo.tensor_v1` with `#vhlo.type_extensions_v1` encoding (`22`).
    RankedTensorV1WithEncoding = 22,
    /// `!vhlo.token_v1` (`23`).
    TokenV1 = 23,
    /// `!vhlo.tuple_v1` (`24`).
    TupleV1 = 24,
    /// `!vhlo.uniform_quantized_v1` (`25`).
    UniformQuantizedV1 = 25,
    /// `!vhlo.unranked_tensor_v1` (`26`).
    UnrankedTensorV1 = 26,
    /// `!vhlo.witness_v1` (`27`).
    WitnessV1 = 27,
    /// `!vhlo.f8E4M3FNUZ_v1` (`28`).
    FloatF8E4M3FNUZV1 = 28,
    /// `!vhlo.f8E5M2FNUZ_v1` (`29`).
    FloatF8E5M2FNUZV1 = 29,
    /// `!vhlo.uniform_quantized_per_axis_v1` (`30`).
    UniformQuantizedPerAxisV1 = 30,
    /// `!vhlo.tf32_v1` (`31`).
    FloatTF32V1 = 31,
    /// `!vhlo.i2_v1` (`32`).
    IntegerSI2V1 = 32,
    /// `!vhlo.ui2_v1` (`33`).
    IntegerUI2V1 = 33,
    /// `!vhlo.f4E2M1FN_v1` (`34`).
    FloatF4E2M1FNV1 = 34,
    /// `!vhlo.f6E2M3FN_v1` (`35`).
    FloatF6E2M3FNV1 = 35,
    /// `!vhlo.f6E3M2FN_v1` (`36`).
    FloatF6E3M2FNV1 = 36,
    /// `!vhlo.f8E3M4_v1` (`37`).
    FloatF8E3M4V1 = 37,
    /// `!vhlo.f8E4M3_v1` (`38`).
    FloatF8E4M3V1 = 38,
    /// `!vhlo.f8E8M0FNU_v1` (`39`).
    FloatF8E8M0FNUV1 = 39,
    /// `!vhlo.none_v1` (`40`).
    NoneV1 = 40,
}

impl VhloTypeCode {
    /// Converts a raw varint tag (`0..=40`) into a [`VhloTypeCode`].
    ///
    /// # Arguments
    ///
    /// * `tag` - Raw `PrefixVarInt` tag from Section `2` (`kAttrType`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::MlirBytecodeDecodeError`] if `tag > 40`.
    pub fn from_tag(tag: u64) -> LibTpuResult<Self> {
        const ALL: [VhloTypeCode; 41] = [
            VhloTypeCode::BooleanV1,
            VhloTypeCode::ComplexV1,
            VhloTypeCode::FloatBF16V1,
            VhloTypeCode::FloatF16V1,
            VhloTypeCode::FloatF32V1,
            VhloTypeCode::FloatF64V1,
            VhloTypeCode::FloatF8E4M3B11FNUZV1,
            VhloTypeCode::FloatF8E4M3FNV1,
            VhloTypeCode::FloatF8E5M2V1,
            VhloTypeCode::FunctionV1,
            VhloTypeCode::IndexV1,
            VhloTypeCode::IntegerSI4V1,
            VhloTypeCode::IntegerSI8V1,
            VhloTypeCode::IntegerSI16V1,
            VhloTypeCode::IntegerSI32V1,
            VhloTypeCode::IntegerSI64V1,
            VhloTypeCode::IntegerUI4V1,
            VhloTypeCode::IntegerUI8V1,
            VhloTypeCode::IntegerUI16V1,
            VhloTypeCode::IntegerUI32V1,
            VhloTypeCode::IntegerUI64V1,
            VhloTypeCode::RankedTensorV1,
            VhloTypeCode::RankedTensorV1WithEncoding,
            VhloTypeCode::TokenV1,
            VhloTypeCode::TupleV1,
            VhloTypeCode::UniformQuantizedV1,
            VhloTypeCode::UnrankedTensorV1,
            VhloTypeCode::WitnessV1,
            VhloTypeCode::FloatF8E4M3FNUZV1,
            VhloTypeCode::FloatF8E5M2FNUZV1,
            VhloTypeCode::UniformQuantizedPerAxisV1,
            VhloTypeCode::FloatTF32V1,
            VhloTypeCode::IntegerSI2V1,
            VhloTypeCode::IntegerUI2V1,
            VhloTypeCode::FloatF4E2M1FNV1,
            VhloTypeCode::FloatF6E2M3FNV1,
            VhloTypeCode::FloatF6E3M2FNV1,
            VhloTypeCode::FloatF8E3M4V1,
            VhloTypeCode::FloatF8E4M3V1,
            VhloTypeCode::FloatF8E8M0FNUV1,
            VhloTypeCode::NoneV1,
        ];
        usize::try_from(tag)
            .ok()
            .and_then(|idx| ALL.get(idx).copied())
            .ok_or(LibTpuError::MlirBytecodeDecodeError {
                section_id: MlirSectionId::AttrType.as_u8(),
                offset: 0,
                reason: "Unknown VHLO type tag (> 40)",
            })
    }

    /// Maps a scalar [`ElementType`] to its canonical [`VhloTypeCode`].
    ///
    /// # Arguments
    ///
    /// * `et` - Source [`ElementType`].
    #[must_use]
    pub const fn from_scalar_element_type(et: ElementType) -> Self {
        match et {
            ElementType::Pred => Self::BooleanV1,
            ElementType::S2 => Self::IntegerSI2V1,
            ElementType::U2 => Self::IntegerUI2V1,
            ElementType::S4 => Self::IntegerSI4V1,
            ElementType::U4 => Self::IntegerUI4V1,
            ElementType::S8 => Self::IntegerSI8V1,
            ElementType::U8 => Self::IntegerUI8V1,
            ElementType::S16 => Self::IntegerSI16V1,
            ElementType::U16 => Self::IntegerUI16V1,
            ElementType::S32 => Self::IntegerSI32V1,
            ElementType::U32 => Self::IntegerUI32V1,
            ElementType::S64 => Self::IntegerSI64V1,
            ElementType::U64 => Self::IntegerUI64V1,
            ElementType::Bf16 => Self::FloatBF16V1,
            ElementType::F16 => Self::FloatF16V1,
            ElementType::F32 => Self::FloatF32V1,
            ElementType::F64 => Self::FloatF64V1,
            ElementType::F4E2M1Fn => Self::FloatF4E2M1FNV1,
            ElementType::F8E4M3Fn => Self::FloatF8E4M3FNV1,
            ElementType::F8E5M2 => Self::FloatF8E5M2V1,
            ElementType::F8E4M3B11Fnuz => Self::FloatF8E4M3B11FNUZV1,
            ElementType::F8E4M3Fnuz => Self::FloatF8E4M3FNUZV1,
            ElementType::F8E5M2Fnuz => Self::FloatF8E5M2FNUZV1,
            ElementType::F8E8M0Fnu => Self::FloatF8E8M0FNUV1,
            ElementType::Token => Self::TokenV1,
            ElementType::Tuple => Self::TupleV1,
            ElementType::Invalid => Self::NoneV1,
            ElementType::C64 | ElementType::C128 => Self::ComplexV1,
        }
    }

    /// Maps a unit scalar [`VhloTypeCode`] back to [`ElementType`].
    #[must_use]
    pub const fn to_scalar_element_type(self) -> Option<ElementType> {
        match self {
            Self::BooleanV1 => Some(ElementType::Pred),
            Self::FloatBF16V1 => Some(ElementType::Bf16),
            Self::FloatF16V1 => Some(ElementType::F16),
            Self::FloatF32V1 | Self::FloatTF32V1 => Some(ElementType::F32),
            Self::FloatF64V1 => Some(ElementType::F64),
            Self::FloatF4E2M1FNV1 | Self::FloatF6E2M3FNV1 | Self::FloatF6E3M2FNV1 => {
                Some(ElementType::F4E2M1Fn)
            }
            Self::FloatF8E4M3B11FNUZV1 => Some(ElementType::F8E4M3B11Fnuz),
            Self::FloatF8E4M3FNV1 | Self::FloatF8E4M3V1 => Some(ElementType::F8E4M3Fn),
            Self::FloatF8E5M2V1 | Self::FloatF8E3M4V1 => Some(ElementType::F8E5M2),
            Self::FloatF8E4M3FNUZV1 => Some(ElementType::F8E4M3Fnuz),
            Self::FloatF8E5M2FNUZV1 => Some(ElementType::F8E5M2Fnuz),
            Self::FloatF8E8M0FNUV1 => Some(ElementType::F8E8M0Fnu),
            Self::IndexV1 | Self::IntegerSI64V1 => Some(ElementType::S64),
            Self::IntegerSI2V1 => Some(ElementType::S2),
            Self::IntegerUI2V1 => Some(ElementType::U2),
            Self::IntegerSI4V1 => Some(ElementType::S4),
            Self::IntegerUI4V1 => Some(ElementType::U4),
            Self::IntegerSI8V1 => Some(ElementType::S8),
            Self::IntegerUI8V1 => Some(ElementType::U8),
            Self::IntegerSI16V1 => Some(ElementType::S16),
            Self::IntegerUI16V1 => Some(ElementType::U16),
            Self::IntegerSI32V1 => Some(ElementType::S32),
            Self::IntegerUI32V1 => Some(ElementType::U32),
            Self::IntegerUI64V1 => Some(ElementType::U64),
            Self::TokenV1 | Self::WitnessV1 => Some(ElementType::Token),
            _ => None,
        }
    }
}

/// Decoded `vhlo` custom type record from Section `2` (`kAttrType`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VhloCustomType {
    /// Unit scalar, token, witness, or none type (`!vhlo.f32_v1`, `!vhlo.token_v1`, `!vhlo.none_v1`, etc.).
    Scalar(VhloTypeCode),
    /// `!vhlo.complex_v1<element_type_idx>`.
    ComplexV1 {
        /// Inner float type index.
        element_type_idx: u32,
    },
    /// `!vhlo.func_v1<(inputs...) -> (outputs...)>`.
    FunctionV1 {
        /// Input type indices.
        inputs: Vec<u32>,
        /// Output type indices.
        outputs: Vec<u32>,
    },
    /// `!vhlo.tensor_v1<shape, elem, encoding?>`.
    RankedTensorV1 {
        /// Optional `#vhlo.type_extensions_v1` attribute index.
        encoding_attr_idx: Option<u32>,
        /// Signed shape extents (`< 0` denotes dynamic `?`).
        shape: Vec<i64>,
        /// Element type index.
        element_type_idx: u32,
    },
    /// `!vhlo.unranked_tensor_v1<elem>`.
    UnrankedTensorV1 {
        /// Element type index.
        element_type_idx: u32,
    },
    /// `!vhlo.tuple_v1<T0, T1, ...>`.
    TupleV1 {
        /// Element type indices.
        elements: Vec<u32>,
    },
    /// `!vhlo.uniform_quantized_v1` or `!vhlo.uniform_quantized_per_axis_v1`.
    UniformQuantized {
        /// Quantization flags (`1` = signed).
        flags: u32,
        /// Storage integer type index.
        storage_type_idx: u32,
        /// Expressed float type index.
        expressed_type_idx: u32,
        /// Optional quantized axis (`None` for per-tensor).
        quantized_dimension: Option<i32>,
        /// Per-tensor or per-axis scale factors (`f64::to_bits()`).
        scale_bits: Vec<u64>,
        /// Per-tensor or per-axis zero points.
        zero_points: Vec<i64>,
        /// Minimum representable storage integer.
        storage_min: i64,
        /// Maximum representable storage integer.
        storage_max: i64,
    },
}

impl VhloCustomType {
    /// Encodes this [`VhloCustomType`] into `writer` following `VhloBytecode.cpp`.
    ///
    /// # Arguments
    ///
    /// * `writer` - Destination [`DialectBytecodeWriter`].
    pub fn encode(&self, writer: &mut DialectBytecodeWriter) {
        match self {
            Self::Scalar(code) => {
                writer.write_varint(*code as u64);
            }
            Self::ComplexV1 { element_type_idx } => {
                writer.write_varint(VhloTypeCode::ComplexV1 as u64);
                writer.write_varint(u64::from(*element_type_idx));
            }
            Self::FunctionV1 { inputs, outputs } => {
                writer.write_varint(VhloTypeCode::FunctionV1 as u64);
                writer.write_list(inputs, |w, &i| w.write_varint(u64::from(i)));
                writer.write_list(outputs, |w, &o| w.write_varint(u64::from(o)));
            }
            Self::RankedTensorV1 {
                encoding_attr_idx,
                shape,
                element_type_idx,
            } => {
                if let Some(enc) = encoding_attr_idx {
                    writer.write_varint(VhloTypeCode::RankedTensorV1WithEncoding as u64);
                    writer.write_varint(u64::from(*enc));
                } else {
                    writer.write_varint(VhloTypeCode::RankedTensorV1 as u64);
                }
                writer.write_varint(u64::from(*element_type_idx));
                writer.write_list(shape, |w, &d| w.write_signed_varint(d));
            }
            Self::UnrankedTensorV1 { element_type_idx } => {
                writer.write_varint(VhloTypeCode::UnrankedTensorV1 as u64);
                writer.write_varint(u64::from(*element_type_idx));
            }
            Self::TupleV1 { elements } => {
                writer.write_varint(VhloTypeCode::TupleV1 as u64);
                writer.write_list(elements, |w, &e| w.write_varint(u64::from(e)));
            }
            Self::UniformQuantized {
                flags,
                storage_type_idx,
                expressed_type_idx,
                quantized_dimension,
                scale_bits,
                zero_points,
                storage_min,
                storage_max,
            } => {
                if let Some(q_dim) = quantized_dimension {
                    writer.write_varint(VhloTypeCode::UniformQuantizedPerAxisV1 as u64);
                    writer.write_varint(u64::from(*flags));
                    writer.write_varint(u64::from(*storage_type_idx));
                    writer.write_varint(u64::from(*expressed_type_idx));
                    writer.write_signed_varint(i64::from(*q_dim));
                    writer.write_signed_varint(*storage_min);
                    writer.write_signed_varint(*storage_max);
                    writer.write_list(scale_bits, |w, &b| {
                        w.write_apfloat_f64_bits(ElementType::F64, b);
                    });
                    writer.write_list(zero_points, |w, &zp| w.write_signed_varint(zp));
                } else {
                    writer.write_varint(VhloTypeCode::UniformQuantizedV1 as u64);
                    writer.write_varint(u64::from(*flags));
                    writer.write_varint(u64::from(*storage_type_idx));
                    writer.write_varint(u64::from(*expressed_type_idx));
                    writer.write_apfloat_f64_bits(
                        ElementType::F64,
                        scale_bits.first().copied().unwrap_or(1.0_f64.to_bits()),
                    );
                    writer.write_signed_varint(zero_points.first().copied().unwrap_or(0));
                    writer.write_signed_varint(*storage_min);
                    writer.write_signed_varint(*storage_max);
                }
            }
        }
    }

    /// Decodes a [`VhloCustomType`] from `reader` following `VhloBytecode.cpp`.
    ///
    /// # Arguments
    ///
    /// * `reader` - Source [`DialectBytecodeReader`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::MlirBytecodeDecodeError`] if the tag is unknown or payload is truncated.
    #[allow(clippy::cast_possible_truncation)]
    pub fn decode(reader: &mut DialectBytecodeReader<'_>) -> LibTpuResult<Self> {
        let code = VhloTypeCode::from_tag(reader.read_varint()?)?;
        match code {
            VhloTypeCode::ComplexV1 => Ok(Self::ComplexV1 {
                element_type_idx: reader.read_varint()? as u32,
            }),
            VhloTypeCode::FunctionV1 => {
                let inputs = reader.read_list(|r| Ok(r.read_varint()? as u32))?;
                let outputs = reader.read_list(|r| Ok(r.read_varint()? as u32))?;
                Ok(Self::FunctionV1 { inputs, outputs })
            }
            VhloTypeCode::RankedTensorV1 | VhloTypeCode::RankedTensorV1WithEncoding => {
                let encoding_attr_idx = if code == VhloTypeCode::RankedTensorV1WithEncoding {
                    Some(reader.read_varint()? as u32)
                } else {
                    None
                };
                let element_type_idx = reader.read_varint()? as u32;
                let shape = reader.read_list(DialectBytecodeReader::read_signed_varint)?;
                Ok(Self::RankedTensorV1 {
                    encoding_attr_idx,
                    shape,
                    element_type_idx,
                })
            }
            VhloTypeCode::UnrankedTensorV1 => Ok(Self::UnrankedTensorV1 {
                element_type_idx: reader.read_varint()? as u32,
            }),
            VhloTypeCode::TupleV1 => {
                let elements = reader.read_list(|r| Ok(r.read_varint()? as u32))?;
                Ok(Self::TupleV1 { elements })
            }
            VhloTypeCode::UniformQuantizedV1 => {
                let flags = reader.read_varint()? as u32;
                let storage_type_idx = reader.read_varint()? as u32;
                let expressed_type_idx = reader.read_varint()? as u32;
                let scale = reader.read_apfloat_f64_bits(ElementType::F64)?;
                let zp = reader.read_signed_varint()?;
                let storage_min = reader.read_signed_varint()?;
                let storage_max = reader.read_signed_varint()?;
                Ok(Self::UniformQuantized {
                    flags,
                    storage_type_idx,
                    expressed_type_idx,
                    quantized_dimension: None,
                    scale_bits: vec![scale],
                    zero_points: vec![zp],
                    storage_min,
                    storage_max,
                })
            }
            VhloTypeCode::UniformQuantizedPerAxisV1 => {
                let flags = reader.read_varint()? as u32;
                let storage_type_idx = reader.read_varint()? as u32;
                let expressed_type_idx = reader.read_varint()? as u32;
                let q_dim = reader.read_signed_varint()? as i32;
                let storage_min = reader.read_signed_varint()?;
                let storage_max = reader.read_signed_varint()?;
                let scale_bits = reader.read_list(|r| r.read_apfloat_f64_bits(ElementType::F64))?;
                let zero_points = reader.read_list(DialectBytecodeReader::read_signed_varint)?;
                Ok(Self::UniformQuantized {
                    flags,
                    storage_type_idx,
                    expressed_type_idx,
                    quantized_dimension: Some(q_dim),
                    scale_bits,
                    zero_points,
                    storage_min,
                    storage_max,
                })
            }
            other => Ok(Self::Scalar(other)),
        }
    }

    /// Converts this [`VhloCustomType`] into an [`MlirType`] using resolved type and attribute tables.
    ///
    /// # Arguments
    ///
    /// * `resolved_types` - Previously-resolved [`MlirType`] table.
    /// * `resolved_attrs` - Previously-resolved [`MlirAttribute`] table.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn to_mlir_type(
        &self,
        resolved_types: &[MlirType],
        resolved_attrs: &[MlirAttribute],
    ) -> MlirType {
        let lookup_elem = |idx: u32| -> ElementType {
            resolved_types
                .get(idx as usize)
                .map_or(ElementType::F32, MlirType::element_type)
        };
        match self {
            Self::Scalar(VhloTypeCode::TokenV1 | VhloTypeCode::WitnessV1) => MlirType::Token,
            Self::Scalar(VhloTypeCode::NoneV1) => MlirType::Tuple(Vec::new()),
            Self::Scalar(code) => {
                MlirType::Scalar(code.to_scalar_element_type().unwrap_or(ElementType::F32))
            }
            Self::ComplexV1 { element_type_idx } => {
                let et = if lookup_elem(*element_type_idx) == ElementType::F64 {
                    ElementType::C128
                } else {
                    ElementType::C64
                };
                MlirType::Scalar(et)
            }
            Self::FunctionV1 { inputs, outputs } => MlirType::Function(AstFunctionType {
                inputs: inputs
                    .iter()
                    .filter_map(|&i| resolved_types.get(i as usize).cloned())
                    .collect(),
                results: outputs
                    .iter()
                    .filter_map(|&o| resolved_types.get(o as usize).cloned())
                    .collect(),
            }),
            Self::RankedTensorV1 {
                encoding_attr_idx,
                shape,
                element_type_idx,
            } => {
                let mut dims: Vec<DimensionSize> = shape
                    .iter()
                    .map(|&d| {
                        if d < 0 {
                            DimensionSize::Dynamic
                        } else {
                            DimensionSize::Static(d)
                        }
                    })
                    .collect();
                if let Some(enc_idx) = encoding_attr_idx
                    && let Some(MlirAttribute::DenseI64Array(bounds)) =
                        resolved_attrs.get(*enc_idx as usize)
                {
                    for (slot, &b) in dims.iter_mut().zip(bounds.iter()) {
                        if *slot == DimensionSize::Dynamic && b > 0 {
                            *slot = DimensionSize::Bounded(b);
                        }
                    }
                }
                MlirType::RankedTensor(RankedTensorType {
                    dims,
                    element_type: lookup_elem(*element_type_idx),
                    encoding: None,
                    layout: None,
                })
            }
            Self::UnrankedTensorV1 { element_type_idx } => {
                MlirType::UnrankedTensor(lookup_elem(*element_type_idx))
            }
            Self::TupleV1 { elements } => MlirType::Tuple(
                elements
                    .iter()
                    .filter_map(|&e| resolved_types.get(e as usize).cloned())
                    .collect(),
            ),
            Self::UniformQuantized {
                storage_type_idx,
                expressed_type_idx,
                quantized_dimension,
                scale_bits,
                zero_points,
                ..
            } => MlirType::Quantized(QuantizedElementType {
                storage_type: lookup_elem(*storage_type_idx),
                expressed_type: lookup_elem(*expressed_type_idx),
                scales: scale_bits.iter().map(|&b| f64::from_bits(b)).collect(),
                zero_points: zero_points.clone(),
                quantized_dimension: quantized_dimension.and_then(|d| usize::try_from(d).ok()),
            }),
        }
    }
}

/// `VhloAttrCode` and 20-variant `VhloCustomAttr` bytecode encoder, decoder, and converter.
///
mod attr_codec;
pub use self::attr_codec::*;
/// 141-op `VHLO_OP_SPECS` version registry, `vhlo <-> stablehlo` passes, and portable artifacts.
///
mod op_version_table;
pub use self::op_version_table::*;
