//! `VhloAttrCode` and 20-variant `VhloCustomAttr` bytecode encoder, decoder, and converter.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Complete `vhlo_encoding::AttributeCode` (`1..=20`) matching `openxla/stablehlo/dialect/VhloBytecode.cpp`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VhloAttrCode {
    /// `#vhlo.array_v1` (`1`).
    ArrayV1 = 1,
    /// `#vhlo.bool_v1` (`2`).
    BooleanV1 = 2,
    /// `#vhlo.comparison_direction_v1` (`3`).
    ComparisonDirectionV1 = 3,
    /// `#vhlo.comparison_type_v1` (`4`).
    ComparisonTypeV1 = 4,
    /// `#vhlo.api_version_v1` (`5`).
    CustomCallApiVersionV1 = 5,
    /// `#vhlo.dict_v1` (`6`).
    DictionaryV1 = 6,
    /// `#vhlo.fft_type_v1` (`7`).
    FftTypeV1 = 7,
    /// `#vhlo.float_v1` (`8`).
    FloatV1 = 8,
    /// `#vhlo.integer_v1` (`9`).
    IntegerV1 = 9,
    /// `#vhlo.output_operand_alias_v1` (`10`).
    OutputOperandAliasV1 = 10,
    /// `#vhlo.precision_v1` (`11`).
    PrecisionV1 = 11,
    /// `#vhlo.rng_algorithm_v1` (`12`).
    RngAlgorithmV1 = 12,
    /// `#vhlo.rng_distribution_v1` (`13`).
    RngDistributionV1 = 13,
    /// `#vhlo.string_v1` (`14`).
    StringV1 = 14,
    /// `#vhlo.tensor_v1` (`15`).
    TensorV1 = 15,
    /// `#vhlo.transpose_v1` (`16`).
    TransposeV1 = 16,
    /// `#vhlo.type_v1` (`17`).
    TypeV1 = 17,
    /// `#vhlo.type_extensions_v1<bounds = [...]>` (`18`).
    TypeExtensionsV1 = 18,
    /// `#vhlo.result_accuracy_mode_v1` (`19`).
    ResultAccuracyModeV1 = 19,
    /// `#vhlo.result_accuracy_v1` (`20`).
    ResultAccuracyV1 = 20,
}

impl VhloAttrCode {
    /// Converts a raw varint tag (`1..=20`) into a [`VhloAttrCode`].
    ///
    /// # Arguments
    ///
    /// * `tag` - Raw `PrefixVarInt` tag from Section `2` (`kAttrType`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::MlirBytecodeDecodeError`] if `tag == 0` or `tag > 20`.
    pub fn from_tag(tag: u64) -> LibTpuResult<Self> {
        const ALL: [VhloAttrCode; 20] = [
            VhloAttrCode::ArrayV1,
            VhloAttrCode::BooleanV1,
            VhloAttrCode::ComparisonDirectionV1,
            VhloAttrCode::ComparisonTypeV1,
            VhloAttrCode::CustomCallApiVersionV1,
            VhloAttrCode::DictionaryV1,
            VhloAttrCode::FftTypeV1,
            VhloAttrCode::FloatV1,
            VhloAttrCode::IntegerV1,
            VhloAttrCode::OutputOperandAliasV1,
            VhloAttrCode::PrecisionV1,
            VhloAttrCode::RngAlgorithmV1,
            VhloAttrCode::RngDistributionV1,
            VhloAttrCode::StringV1,
            VhloAttrCode::TensorV1,
            VhloAttrCode::TransposeV1,
            VhloAttrCode::TypeV1,
            VhloAttrCode::TypeExtensionsV1,
            VhloAttrCode::ResultAccuracyModeV1,
            VhloAttrCode::ResultAccuracyV1,
        ];
        tag.checked_sub(1)
            .and_then(|z| usize::try_from(z).ok())
            .and_then(|idx| ALL.get(idx).copied())
            .ok_or(LibTpuError::MlirBytecodeDecodeError {
                section_id: MlirSectionId::AttrType.as_u8(),
                offset: 0,
                reason: "Unknown VHLO attribute tag (expected 1..=20)",
            })
    }
}

/// Decoded `vhlo` custom attribute record from Section `2` (`kAttrType`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VhloCustomAttr {
    /// `#vhlo.array_v1<[attr0, attr1, ...]>`.
    ArrayV1(Vec<u32>),
    /// `#vhlo.bool_v1<true|false>`.
    BooleanV1(bool),
    /// `#vhlo.comparison_direction_v1<EQ|NE|GE|GT|LE|LT>`.
    ComparisonDirectionV1(ComparisonDirection),
    /// `#vhlo.comparison_type_v1<NOTYPE|FLOAT|TOTALORDER|SIGNED|UNSIGNED>`.
    ComparisonTypeV1(ComparisonType),
    /// `#vhlo.api_version_v1<version>`.
    CustomCallApiVersionV1(u32),
    /// `#vhlo.dict_v1<{ key_attr_idx = val_attr_idx }>`.
    DictionaryV1(Vec<(u32, u32)>),
    /// `#vhlo.fft_type_v1<FFT|IFFT|RFFT|IRFFT>`.
    FftTypeV1(FftKind),
    /// `#vhlo.float_v1<type_idx, element_type, f64_bits>`.
    FloatV1 {
        /// Scalar float type index.
        type_idx: u32,
        /// Floating-point [`ElementType`].
        element_type: ElementType,
        /// IEEE-754 `f64::to_bits()`.
        f64_bits: u64,
    },
    /// `#vhlo.integer_v1<type_idx, bit_width, value>`.
    IntegerV1 {
        /// Scalar integer type index.
        type_idx: u32,
        /// Integer bit width.
        bit_width: u32,
        /// Signed 128-bit integer value.
        value: i128,
    },
    /// `#vhlo.output_operand_alias_v1`.
    OutputOperandAliasV1 {
        /// Output tuple path indices.
        output_tuple_indices: Vec<i64>,
        /// Aliased operand index.
        operand_index: i64,
        /// Operand tuple path indices.
        operand_tuple_indices: Vec<i64>,
    },
    /// `#vhlo.precision_v1<DEFAULT|HIGH|HIGHEST>`.
    PrecisionV1(PrecisionLevel),
    /// `#vhlo.rng_algorithm_v1<DEFAULT|THREE_FRY|PHILOX>`.
    RngAlgorithmV1(RngAlgorithmKind),
    /// `#vhlo.rng_distribution_v1<1=UNIFORM, 2=NORMAL>`.
    RngDistributionV1(u8),
    /// `#vhlo.string_v1<"bytes">`.
    StringV1(Vec<u8>),
    /// `#vhlo.tensor_v1<type_idx, raw_bytes>`.
    TensorV1 {
        /// Ranked tensor type index.
        type_idx: u32,
        /// Raw little-endian tensor constant bytes.
        raw_bytes: Vec<u8>,
    },
    /// `#vhlo.transpose_v1<NO_TRANSPOSE|TRANSPOSE|ADJOINT>`.
    TransposeV1(TransposeMode),
    /// `#vhlo.type_v1<type_idx>`.
    TypeV1(u32),
    /// `#vhlo.type_extensions_v1<bounds = [...]>`.
    TypeExtensionsV1(Vec<i64>),
    /// `#vhlo.result_accuracy_mode_v1<mode>`.
    ResultAccuracyModeV1(u8),
    /// `#vhlo.result_accuracy_v1<atol_bits, rtol_bits, ulps, mode>`.
    ResultAccuracyV1 {
        /// Absolute tolerance (`f64::to_bits()`).
        atol_bits: u64,
        /// Relative tolerance (`f64::to_bits()`).
        rtol_bits: u64,
        /// Maximum ULPs error.
        ulps: i64,
        /// Accuracy mode code (`0=DEFAULT`, `1=HIGHEST`, `2=TOLERANCE`).
        mode: u8,
    },
}

impl VhloCustomAttr {
    /// Serializes this [`VhloCustomAttr`] into `writer` following `VhloBytecode.cpp`.
    ///
    /// # Arguments
    ///
    /// * `writer` - Destination [`DialectBytecodeWriter`].
    #[allow(clippy::too_many_lines)]
    pub fn encode(&self, writer: &mut DialectBytecodeWriter) {
        match self {
            Self::ArrayV1(items) => {
                writer.write_varint(VhloAttrCode::ArrayV1 as u64);
                writer.write_list(items, |w, &i| w.write_varint(u64::from(i)));
            }
            Self::BooleanV1(b) => {
                writer.write_varint(VhloAttrCode::BooleanV1 as u64);
                writer.write_bool(*b);
            }
            Self::ComparisonDirectionV1(dir) => {
                writer.write_varint(VhloAttrCode::ComparisonDirectionV1 as u64);
                let v = match dir {
                    ComparisonDirection::Eq => 0,
                    ComparisonDirection::Ne => 1,
                    ComparisonDirection::Ge => 2,
                    ComparisonDirection::Gt => 3,
                    ComparisonDirection::Le => 4,
                    ComparisonDirection::Lt => 5,
                };
                writer.write_varint(v);
            }
            Self::ComparisonTypeV1(ct) => {
                writer.write_varint(VhloAttrCode::ComparisonTypeV1 as u64);
                let v = match ct {
                    ComparisonType::Float => 1,
                    ComparisonType::TotalOrder => 2,
                    ComparisonType::Signed => 3,
                    ComparisonType::Unsigned => 4,
                };
                writer.write_varint(v);
            }
            Self::CustomCallApiVersionV1(ver) => {
                writer.write_varint(VhloAttrCode::CustomCallApiVersionV1 as u64);
                writer.write_varint(u64::from(*ver));
            }
            Self::DictionaryV1(entries) => {
                writer.write_varint(VhloAttrCode::DictionaryV1 as u64);
                writer.write_list(entries, |w, &(k, v)| {
                    w.write_varint(u64::from(k));
                    w.write_varint(u64::from(v));
                });
            }
            Self::FftTypeV1(fft) => {
                writer.write_varint(VhloAttrCode::FftTypeV1 as u64);
                let v = match fft {
                    FftKind::Fft => 0,
                    FftKind::Ifft => 1,
                    FftKind::Rfft => 2,
                    FftKind::Irfft => 3,
                };
                writer.write_varint(v);
            }
            Self::FloatV1 {
                type_idx,
                element_type,
                f64_bits,
            } => {
                writer.write_varint(VhloAttrCode::FloatV1 as u64);
                writer.write_varint(u64::from(*type_idx));
                writer.write_byte(VhloTypeCode::from_scalar_element_type(*element_type) as u8);
                writer.write_apfloat_f64_bits(*element_type, *f64_bits);
            }
            Self::IntegerV1 {
                type_idx,
                bit_width,
                value,
            } => {
                writer.write_varint(VhloAttrCode::IntegerV1 as u64);
                writer.write_varint(u64::from(*type_idx));
                writer.write_varint(u64::from(*bit_width));
                writer.write_apint(*bit_width, *value);
            }
            Self::OutputOperandAliasV1 {
                output_tuple_indices,
                operand_index,
                operand_tuple_indices,
            } => {
                writer.write_varint(VhloAttrCode::OutputOperandAliasV1 as u64);
                writer.write_list(output_tuple_indices, |w, &d| w.write_signed_varint(d));
                writer.write_signed_varint(*operand_index);
                writer.write_list(operand_tuple_indices, |w, &d| w.write_signed_varint(d));
            }
            Self::PrecisionV1(lvl) => {
                writer.write_varint(VhloAttrCode::PrecisionV1 as u64);
                let v = match lvl {
                    PrecisionLevel::Default => 0,
                    PrecisionLevel::High => 1,
                    PrecisionLevel::Highest => 2,
                };
                writer.write_varint(v);
            }
            Self::RngAlgorithmV1(alg) => {
                writer.write_varint(VhloAttrCode::RngAlgorithmV1 as u64);
                let v = match alg {
                    RngAlgorithmKind::Default => 0,
                    RngAlgorithmKind::ThreeFry => 1,
                    RngAlgorithmKind::Philox => 2,
                };
                writer.write_varint(v);
            }
            Self::RngDistributionV1(dist) => {
                writer.write_varint(VhloAttrCode::RngDistributionV1 as u64);
                writer.write_varint(u64::from(*dist));
            }
            Self::StringV1(bytes) => {
                writer.write_varint(VhloAttrCode::StringV1 as u64);
                writer.write_blob(bytes);
            }
            Self::TensorV1 {
                type_idx,
                raw_bytes,
            } => {
                writer.write_varint(VhloAttrCode::TensorV1 as u64);
                writer.write_varint(u64::from(*type_idx));
                writer.write_blob(raw_bytes);
            }
            Self::TransposeV1(mode) => {
                writer.write_varint(VhloAttrCode::TransposeV1 as u64);
                let v = match mode {
                    TransposeMode::NoTranspose => 1,
                    TransposeMode::Transpose => 2,
                    TransposeMode::Adjoint => 3,
                };
                writer.write_varint(v);
            }
            Self::TypeV1(ty_idx) => {
                writer.write_varint(VhloAttrCode::TypeV1 as u64);
                writer.write_varint(u64::from(*ty_idx));
            }
            Self::TypeExtensionsV1(bounds) => {
                writer.write_varint(VhloAttrCode::TypeExtensionsV1 as u64);
                writer.write_list(bounds, |w, &b| w.write_signed_varint(b));
            }
            Self::ResultAccuracyModeV1(mode) => {
                writer.write_varint(VhloAttrCode::ResultAccuracyModeV1 as u64);
                writer.write_varint(u64::from(*mode));
            }
            Self::ResultAccuracyV1 {
                atol_bits,
                rtol_bits,
                ulps,
                mode,
            } => {
                writer.write_varint(VhloAttrCode::ResultAccuracyV1 as u64);
                writer.write_apfloat_f64_bits(ElementType::F64, *atol_bits);
                writer.write_apfloat_f64_bits(ElementType::F64, *rtol_bits);
                writer.write_signed_varint(*ulps);
                writer.write_varint(u64::from(*mode));
            }
        }
    }

    /// Decodes a [`VhloCustomAttr`] from `reader` following `VhloBytecode.cpp`.
    ///
    /// # Arguments
    ///
    /// * `reader` - Source [`DialectBytecodeReader`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::MlirBytecodeDecodeError`] if the tag is invalid or payload is truncated.
    #[allow(clippy::cast_possible_truncation, clippy::too_many_lines)]
    pub fn decode(reader: &mut DialectBytecodeReader<'_>) -> LibTpuResult<Self> {
        let code = VhloAttrCode::from_tag(reader.read_varint()?)?;
        match code {
            VhloAttrCode::ArrayV1 => {
                let items = reader.read_list(|r| Ok(r.read_varint()? as u32))?;
                Ok(Self::ArrayV1(items))
            }
            VhloAttrCode::BooleanV1 => Ok(Self::BooleanV1(reader.read_bool()?)),
            VhloAttrCode::ComparisonDirectionV1 => {
                let dir = match reader.read_varint()? {
                    1 => ComparisonDirection::Ne,
                    2 => ComparisonDirection::Ge,
                    3 => ComparisonDirection::Gt,
                    4 => ComparisonDirection::Le,
                    5 => ComparisonDirection::Lt,
                    _ => ComparisonDirection::Eq,
                };
                Ok(Self::ComparisonDirectionV1(dir))
            }
            VhloAttrCode::ComparisonTypeV1 => {
                let ct = match reader.read_varint()? {
                    2 => ComparisonType::TotalOrder,
                    3 => ComparisonType::Signed,
                    4 => ComparisonType::Unsigned,
                    _ => ComparisonType::Float,
                };
                Ok(Self::ComparisonTypeV1(ct))
            }
            VhloAttrCode::CustomCallApiVersionV1 => {
                Ok(Self::CustomCallApiVersionV1(reader.read_varint()? as u32))
            }
            VhloAttrCode::DictionaryV1 => {
                let entries = reader.read_list(|r| {
                    let k = r.read_varint()? as u32;
                    let v = r.read_varint()? as u32;
                    Ok((k, v))
                })?;
                Ok(Self::DictionaryV1(entries))
            }
            VhloAttrCode::FftTypeV1 => {
                let fft = match reader.read_varint()? {
                    1 => FftKind::Ifft,
                    2 => FftKind::Rfft,
                    3 => FftKind::Irfft,
                    _ => FftKind::Fft,
                };
                Ok(Self::FftTypeV1(fft))
            }
            VhloAttrCode::FloatV1 => {
                let type_idx = reader.read_varint()? as u32;
                let tc = VhloTypeCode::from_tag(u64::from(reader.read_byte()?))?;
                let element_type = tc.to_scalar_element_type().unwrap_or(ElementType::F32);
                let f64_bits = reader.read_apfloat_f64_bits(element_type)?;
                Ok(Self::FloatV1 {
                    type_idx,
                    element_type,
                    f64_bits,
                })
            }
            VhloAttrCode::IntegerV1 => {
                let type_idx = reader.read_varint()? as u32;
                let bit_width = reader.read_varint()? as u32;
                let value = reader.read_apint(bit_width)?;
                Ok(Self::IntegerV1 {
                    type_idx,
                    bit_width,
                    value,
                })
            }
            VhloAttrCode::OutputOperandAliasV1 => {
                let output_tuple_indices =
                    reader.read_list(DialectBytecodeReader::read_signed_varint)?;
                let operand_index = reader.read_signed_varint()?;
                let operand_tuple_indices =
                    reader.read_list(DialectBytecodeReader::read_signed_varint)?;
                Ok(Self::OutputOperandAliasV1 {
                    output_tuple_indices,
                    operand_index,
                    operand_tuple_indices,
                })
            }
            VhloAttrCode::PrecisionV1 => {
                let lvl = match reader.read_varint()? {
                    1 => PrecisionLevel::High,
                    2 => PrecisionLevel::Highest,
                    _ => PrecisionLevel::Default,
                };
                Ok(Self::PrecisionV1(lvl))
            }
            VhloAttrCode::RngAlgorithmV1 => {
                let alg = match reader.read_varint()? {
                    1 => RngAlgorithmKind::ThreeFry,
                    2 => RngAlgorithmKind::Philox,
                    _ => RngAlgorithmKind::Default,
                };
                Ok(Self::RngAlgorithmV1(alg))
            }
            VhloAttrCode::RngDistributionV1 => {
                Ok(Self::RngDistributionV1(reader.read_varint()? as u8))
            }
            VhloAttrCode::StringV1 => Ok(Self::StringV1(reader.read_blob()?.to_vec())),
            VhloAttrCode::TensorV1 => {
                let type_idx = reader.read_varint()? as u32;
                let raw_bytes = reader.read_blob()?.to_vec();
                Ok(Self::TensorV1 {
                    type_idx,
                    raw_bytes,
                })
            }
            VhloAttrCode::TransposeV1 => {
                let mode = match reader.read_varint()? {
                    2 => TransposeMode::Transpose,
                    3 => TransposeMode::Adjoint,
                    _ => TransposeMode::NoTranspose,
                };
                Ok(Self::TransposeV1(mode))
            }
            VhloAttrCode::TypeV1 => Ok(Self::TypeV1(reader.read_varint()? as u32)),
            VhloAttrCode::TypeExtensionsV1 => {
                let bounds = reader.read_list(DialectBytecodeReader::read_signed_varint)?;
                Ok(Self::TypeExtensionsV1(bounds))
            }
            VhloAttrCode::ResultAccuracyModeV1 => {
                Ok(Self::ResultAccuracyModeV1(reader.read_varint()? as u8))
            }
            VhloAttrCode::ResultAccuracyV1 => {
                let atol_bits = reader.read_apfloat_f64_bits(ElementType::F64)?;
                let rtol_bits = reader.read_apfloat_f64_bits(ElementType::F64)?;
                let ulps = reader.read_signed_varint()?;
                let mode = reader.read_varint()? as u8;
                Ok(Self::ResultAccuracyV1 {
                    atol_bits,
                    rtol_bits,
                    ulps,
                    mode,
                })
            }
        }
    }

    /// Converts this [`VhloCustomAttr`] into a canonical [`MlirAttribute`] using resolved type and attribute tables.
    ///
    /// # Arguments
    ///
    /// * `resolved_types` - Previously-resolved [`MlirType`] table.
    /// * `resolved_attrs` - Previously-resolved [`MlirAttribute`] table.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn to_mlir_attribute(
        &self,
        resolved_types: &[MlirType],
        resolved_attrs: &[MlirAttribute],
    ) -> MlirAttribute {
        match self {
            Self::ArrayV1(indices) => {
                let items: Vec<MlirAttribute> = indices
                    .iter()
                    .filter_map(|&i| resolved_attrs.get(i as usize).cloned())
                    .collect();
                let precs: Vec<PrecisionLevel> = items
                    .iter()
                    .filter_map(|a| match a {
                        MlirAttribute::PrecisionConfig(v) => Some(v.as_slice()),
                        _ => None,
                    })
                    .flatten()
                    .copied()
                    .collect();
                if !items.is_empty() && precs.len() >= items.len() {
                    return MlirAttribute::PrecisionConfig(precs);
                }
                MlirAttribute::Array(items)
            }
            Self::BooleanV1(b) => MlirAttribute::Bool(*b),
            Self::ComparisonDirectionV1(dir) => MlirAttribute::ComparisonDirection(*dir),
            Self::ComparisonTypeV1(ct) => MlirAttribute::ComparisonType(*ct),
            Self::CustomCallApiVersionV1(ver) => MlirAttribute::Integer {
                value: i128::from(*ver),
                ty: Some(ElementType::S32),
            },
            Self::DictionaryV1(entries) => {
                let mut map = BTreeMap::new();
                for &(k_idx, v_idx) in entries {
                    if let (Some(k_str), Some(val)) = (
                        resolved_attrs
                            .get(k_idx as usize)
                            .and_then(MlirAttribute::as_str),
                        resolved_attrs.get(v_idx as usize),
                    ) {
                        map.insert(String::from(k_str), val.clone());
                    }
                }
                MlirAttribute::Dictionary(map)
            }
            Self::FftTypeV1(fft) => MlirAttribute::FftType(*fft),
            Self::FloatV1 {
                element_type,
                f64_bits,
                ..
            } => MlirAttribute::Float {
                value: f64::from_bits(*f64_bits),
                ty: Some(*element_type),
            },
            Self::IntegerV1 {
                type_idx,
                bit_width,
                value,
            } => {
                let et = resolved_types
                    .get(*type_idx as usize)
                    .map(MlirType::element_type);
                if *bit_width == 1 {
                    MlirAttribute::Bool(*value != 0)
                } else {
                    MlirAttribute::Integer {
                        value: *value,
                        ty: et,
                    }
                }
            }
            Self::OutputOperandAliasV1 {
                output_tuple_indices,
                operand_index,
                operand_tuple_indices,
            } => MlirAttribute::String(format!(
                "#vhlo.output_operand_alias_v1<output_tuple_indices = {output_tuple_indices:?}, operand_index = {operand_index}, operand_tuple_indices = {operand_tuple_indices:?}>"
            )),
            Self::PrecisionV1(lvl) => MlirAttribute::PrecisionConfig(vec![*lvl]),
            Self::RngAlgorithmV1(alg) => MlirAttribute::RngAlgorithm(*alg),
            Self::RngDistributionV1(dist) => MlirAttribute::Integer {
                value: i128::from(*dist),
                ty: Some(ElementType::S32),
            },
            Self::StringV1(bytes) => {
                MlirAttribute::String(String::from_utf8_lossy(bytes).into_owned())
            }
            Self::TensorV1 {
                type_idx,
                raw_bytes,
            } => {
                let ranked_ty = match resolved_types.get(*type_idx as usize) {
                    Some(MlirType::RankedTensor(rt)) => Some(rt.clone()),
                    _ => None,
                };
                let et = ranked_ty
                    .as_ref()
                    .map_or(ElementType::F32, |rt| rt.element_type);
                let unpacked = et.unpack_to_f64_vec(raw_bytes);
                MlirAttribute::DenseElements(DenseElementsAttr {
                    values_f64: if unpacked.is_empty() {
                        vec![0.0]
                    } else {
                        unpacked
                    },
                    raw_bytes: Some(raw_bytes.clone()),
                    is_splat: false,
                    tensor_type: ranked_ty,
                })
            }
            Self::TransposeV1(mode) => MlirAttribute::TransposeKind(*mode),
            Self::TypeV1(ty_idx) => resolved_types.get(*ty_idx as usize).map_or(
                MlirAttribute::Type(MlirType::Scalar(ElementType::F32)),
                |t| MlirAttribute::Type(t.clone()),
            ),
            Self::TypeExtensionsV1(bounds) => MlirAttribute::DenseI64Array(bounds.clone()),
            Self::ResultAccuracyModeV1(mode) => MlirAttribute::Integer {
                value: i128::from(*mode),
                ty: Some(ElementType::U8),
            },
            Self::ResultAccuracyV1 {
                atol_bits,
                rtol_bits,
                ulps,
                mode,
            } => {
                let mut dict = BTreeMap::new();
                dict.insert(
                    String::from("atol"),
                    MlirAttribute::Float {
                        value: f64::from_bits(*atol_bits),
                        ty: Some(ElementType::F64),
                    },
                );
                dict.insert(
                    String::from("rtol"),
                    MlirAttribute::Float {
                        value: f64::from_bits(*rtol_bits),
                        ty: Some(ElementType::F64),
                    },
                );
                dict.insert(
                    String::from("ulps"),
                    MlirAttribute::Integer {
                        value: i128::from(*ulps),
                        ty: Some(ElementType::S64),
                    },
                );
                dict.insert(
                    String::from("mode"),
                    MlirAttribute::Integer {
                        value: i128::from(*mode),
                        ty: Some(ElementType::U8),
                    },
                );
                MlirAttribute::Dictionary(dict)
            }
        }
    }
}
