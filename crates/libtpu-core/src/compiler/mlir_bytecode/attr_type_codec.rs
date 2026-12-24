//! Binary encoding, decoding, and canonical MLIR formatting for `BinaryAttrTypeEntry`.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

impl BinaryAttrTypeEntry {
    /// Encodes a signed `i64` into zigzag `PrefixVarInt` form (`0 -> 0`, `-1 -> 1`, `1 -> 2`).
    ///
    /// # Arguments
    ///
    /// * `val` - Signed 64-bit integer to encode.
    #[must_use]
    #[allow(clippy::cast_sign_loss)]
    pub const fn zigzag_encode(val: i64) -> u64 {
        ((val << 1) ^ (val >> 63)) as u64
    }

    /// Decodes a zigzag-encoded `u64` back into a signed `i64`.
    ///
    /// # Arguments
    ///
    /// * `raw` - Zigzag-encoded unsigned 64-bit integer.
    #[must_use]
    #[allow(clippy::cast_possible_wrap)]
    pub const fn zigzag_decode(raw: u64) -> i64 {
        ((raw >> 1) as i64) ^ -((raw & 1) as i64)
    }

    /// Serializes this [`BinaryAttrTypeEntry`] into a standard upstream MLIR/VHLO `PrefixVarInt`
    /// `kAttrType` payload.
    #[must_use]
    pub fn encode_standard_upstream(&self) -> Vec<u8> {
        self.encode_binary()
    }

    /// Alias for [`Self::encode_standard_upstream`] encoding this [`BinaryAttrTypeEntry`] as an upstream `kAttrType` entry.
    #[must_use]
    pub fn encode_upstream_unprefixed(&self) -> Vec<u8> {
        self.encode_binary()
    }

    /// Decodes a standard upstream [`BinaryAttrTypeEntry`] from `bytes`.
    ///
    /// # Arguments
    ///
    /// * `bytes` - Raw byte slice of a single `kAttrType` entry.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::MlirBytecodeDecodeError`] if `bytes` is empty, truncated, or invalid.
    pub fn decode_upstream_unprefixed(bytes: &[u8]) -> LibTpuResult<Self> {
        Self::decode_binary(bytes)
    }

    /// Serializes this [`BinaryAttrTypeEntry`] into an unprefixed dialect `PrefixVarInt` `kAttrType` payload.
    #[must_use]
    #[allow(clippy::too_many_lines, clippy::cast_sign_loss)]
    pub fn encode_binary(&self) -> Vec<u8> {
        let mut out = Vec::new();
        match self {
            Self::IntegerType { width, signedness } => {
                out.extend_from_slice(&encode_mlir_prefix_varint(1));
                let packed = (u64::from(*width) << 2) | u64::from(*signedness & 0x03);
                out.extend_from_slice(&encode_mlir_prefix_varint(packed));
            }
            Self::ScalarType(et) => {
                out.extend_from_slice(&encode_mlir_prefix_varint(2));
                out.extend_from_slice(&encode_mlir_prefix_varint(u64::from(et.as_raw() as u32)));
            }
            Self::RankedTensorType {
                dims,
                element_type,
                memory_space,
            } => {
                out.extend_from_slice(&encode_mlir_prefix_varint(3));
                out.extend_from_slice(&encode_mlir_prefix_varint(u64::from(
                    element_type.as_raw() as u32
                )));
                out.extend_from_slice(&encode_mlir_prefix_varint(u64::from(*memory_space)));
                out.extend_from_slice(&encode_mlir_prefix_varint(dims.len() as u64));
                for &d in dims {
                    out.extend_from_slice(&encode_mlir_prefix_varint(Self::zigzag_encode(d)));
                }
            }
            Self::FunctionType {
                input_type_indices,
                result_type_indices,
            } => {
                out.extend_from_slice(&encode_mlir_prefix_varint(4));
                out.extend_from_slice(&encode_mlir_prefix_varint(input_type_indices.len() as u64));
                for &idx in input_type_indices {
                    out.extend_from_slice(&encode_mlir_prefix_varint(u64::from(idx)));
                }
                out.extend_from_slice(&encode_mlir_prefix_varint(result_type_indices.len() as u64));
                for &idx in result_type_indices {
                    out.extend_from_slice(&encode_mlir_prefix_varint(u64::from(idx)));
                }
            }
            Self::IntegerAttr {
                value,
                element_type,
            } => {
                out.extend_from_slice(&encode_mlir_prefix_varint(5));
                out.extend_from_slice(&encode_mlir_prefix_varint(u64::from(
                    element_type.as_raw() as u32
                )));
                out.extend_from_slice(&encode_mlir_prefix_varint(Self::zigzag_encode(*value)));
            }
            Self::FloatAttr { bits, element_type } => {
                out.extend_from_slice(&encode_mlir_prefix_varint(6));
                out.extend_from_slice(&encode_mlir_prefix_varint(u64::from(
                    element_type.as_raw() as u32
                )));
                out.extend_from_slice(&bits.to_le_bytes());
            }
            Self::StringAttr { string_index } => {
                out.extend_from_slice(&encode_mlir_prefix_varint(7));
                out.extend_from_slice(&encode_mlir_prefix_varint(u64::from(*string_index)));
            }
            Self::DictionaryAttr { entries } => {
                out.extend_from_slice(&encode_mlir_prefix_varint(8));
                out.extend_from_slice(&encode_mlir_prefix_varint(entries.len() as u64));
                for &(k, v) in entries {
                    out.extend_from_slice(&encode_mlir_prefix_varint(u64::from(k)));
                    out.extend_from_slice(&encode_mlir_prefix_varint(u64::from(v)));
                }
            }
            Self::DenseElementsAttr {
                dims,
                element_type,
                is_splat,
                raw_bytes,
            } => {
                out.extend_from_slice(&encode_mlir_prefix_varint(9));
                out.extend_from_slice(&encode_mlir_prefix_varint(u64::from(
                    element_type.as_raw() as u32
                )));
                out.extend_from_slice(&encode_mlir_prefix_varint(u64::from(*is_splat)));
                out.extend_from_slice(&encode_mlir_prefix_varint(dims.len() as u64));
                for &d in dims {
                    out.extend_from_slice(&encode_mlir_prefix_varint(Self::zigzag_encode(d)));
                }
                out.extend_from_slice(&encode_mlir_prefix_varint(raw_bytes.len() as u64));
                out.extend_from_slice(raw_bytes);
            }
            Self::DenseResourceAttr {
                dims,
                element_type,
                resource_index,
            } => {
                out.extend_from_slice(&encode_mlir_prefix_varint(10));
                out.extend_from_slice(&encode_mlir_prefix_varint(u64::from(
                    element_type.as_raw() as u32
                )));
                out.extend_from_slice(&encode_mlir_prefix_varint(u64::from(*resource_index)));
                out.extend_from_slice(&encode_mlir_prefix_varint(dims.len() as u64));
                for &d in dims {
                    out.extend_from_slice(&encode_mlir_prefix_varint(Self::zigzag_encode(d)));
                }
            }
            Self::DotDimensionNumbersAttr {
                lhs_batching,
                rhs_batching,
                lhs_contracting,
                rhs_contracting,
            } => {
                out.extend_from_slice(&encode_mlir_prefix_varint(11));
                for list in [lhs_batching, rhs_batching, lhs_contracting, rhs_contracting] {
                    out.extend_from_slice(&encode_mlir_prefix_varint(list.len() as u64));
                    for &ax in list {
                        out.extend_from_slice(&encode_mlir_prefix_varint(ax as u64));
                    }
                }
            }
            Self::SdyMeshAttr { axes } => {
                out.extend_from_slice(&encode_mlir_prefix_varint(12));
                out.extend_from_slice(&encode_mlir_prefix_varint(axes.len() as u64));
                for &(name_idx, sz) in axes {
                    out.extend_from_slice(&encode_mlir_prefix_varint(u64::from(name_idx)));
                    out.extend_from_slice(&encode_mlir_prefix_varint(u64::from(sz)));
                }
            }
            Self::SdyShardingAttr {
                mesh_name_index,
                dim_axis_indices,
            } => {
                out.extend_from_slice(&encode_mlir_prefix_varint(13));
                out.extend_from_slice(&encode_mlir_prefix_varint(u64::from(*mesh_name_index)));
                out.extend_from_slice(&encode_mlir_prefix_varint(dim_axis_indices.len() as u64));
                for dim_axes in dim_axis_indices {
                    out.extend_from_slice(&encode_mlir_prefix_varint(dim_axes.len() as u64));
                    for &ax_idx in dim_axes {
                        out.extend_from_slice(&encode_mlir_prefix_varint(u64::from(ax_idx)));
                    }
                }
            }
            Self::TpuTiledLayoutAttr {
                tile_dims,
                memory_space,
            } => {
                out.extend_from_slice(&encode_mlir_prefix_varint(14));
                out.extend_from_slice(&encode_mlir_prefix_varint(u64::from(*memory_space)));
                out.extend_from_slice(&encode_mlir_prefix_varint(tile_dims.len() as u64));
                for &td in tile_dims {
                    out.extend_from_slice(&encode_mlir_prefix_varint(Self::zigzag_encode(td)));
                }
            }
            Self::UnknownLocAttr => {
                out.extend_from_slice(&encode_mlir_prefix_varint(15));
            }
            Self::FileLineColLocAttr {
                file_string_index,
                line,
                column,
            } => {
                out.extend_from_slice(&encode_mlir_prefix_varint(16));
                out.extend_from_slice(&encode_mlir_prefix_varint(u64::from(*file_string_index)));
                out.extend_from_slice(&encode_mlir_prefix_varint(u64::from(*line)));
                out.extend_from_slice(&encode_mlir_prefix_varint(u64::from(*column)));
            }
            Self::CallSiteLocAttr {
                callee_loc_index,
                caller_loc_index,
            } => {
                out.extend_from_slice(&encode_mlir_prefix_varint(17));
                out.extend_from_slice(&encode_mlir_prefix_varint(u64::from(*callee_loc_index)));
                out.extend_from_slice(&encode_mlir_prefix_varint(u64::from(*caller_loc_index)));
            }
            Self::FusedLocAttr { loc_indices } => {
                out.extend_from_slice(&encode_mlir_prefix_varint(18));
                out.extend_from_slice(&encode_mlir_prefix_varint(loc_indices.len() as u64));
                for &idx in loc_indices {
                    out.extend_from_slice(&encode_mlir_prefix_varint(u64::from(idx)));
                }
            }
            Self::NameLocAttr {
                name_string_index,
                child_loc_index,
            } => {
                out.extend_from_slice(&encode_mlir_prefix_varint(19));
                out.extend_from_slice(&encode_mlir_prefix_varint(u64::from(*name_string_index)));
                out.extend_from_slice(&encode_mlir_prefix_varint(u64::from(*child_loc_index)));
            }
            Self::VhloComparisonDirectionV1(dir) => {
                out.extend_from_slice(&encode_mlir_prefix_varint(20));
                let code = match dir {
                    crate::compiler::ast::ComparisonDirection::Eq => 0,
                    crate::compiler::ast::ComparisonDirection::Ne => 1,
                    crate::compiler::ast::ComparisonDirection::Ge => 2,
                    crate::compiler::ast::ComparisonDirection::Gt => 3,
                    crate::compiler::ast::ComparisonDirection::Le => 4,
                    crate::compiler::ast::ComparisonDirection::Lt => 5,
                };
                out.extend_from_slice(&encode_mlir_prefix_varint(code));
            }
            Self::VhloComparisonTypeV1(ct) => {
                out.extend_from_slice(&encode_mlir_prefix_varint(21));
                let code = match ct {
                    crate::compiler::ast::ComparisonType::Float => 0,
                    crate::compiler::ast::ComparisonType::TotalOrder => 1,
                    crate::compiler::ast::ComparisonType::Signed => 2,
                    crate::compiler::ast::ComparisonType::Unsigned => 3,
                };
                out.extend_from_slice(&encode_mlir_prefix_varint(code));
            }
            Self::VhloPrecisionConfigV1(levels) => {
                out.extend_from_slice(&encode_mlir_prefix_varint(22));
                out.extend_from_slice(&encode_mlir_prefix_varint(levels.len() as u64));
                for lvl in levels {
                    let code = match lvl {
                        crate::compiler::ast::PrecisionLevel::Default => 0,
                        crate::compiler::ast::PrecisionLevel::High => 1,
                        crate::compiler::ast::PrecisionLevel::Highest => 2,
                    };
                    out.extend_from_slice(&encode_mlir_prefix_varint(code));
                }
            }
            Self::VhloTransposeV1(mode) => {
                out.extend_from_slice(&encode_mlir_prefix_varint(23));
                let code = match mode {
                    crate::compiler::ast::TransposeMode::NoTranspose => 0,
                    crate::compiler::ast::TransposeMode::Transpose => 1,
                    crate::compiler::ast::TransposeMode::Adjoint => 2,
                };
                out.extend_from_slice(&encode_mlir_prefix_varint(code));
            }
            Self::VhloConvDimensionNumbersV1(conv) => {
                out.extend_from_slice(&encode_mlir_prefix_varint(24));
                for scalar in [
                    conv.input_batch_dimension,
                    conv.input_feature_dimension,
                    conv.kernel_input_feature_dimension,
                    conv.kernel_output_feature_dimension,
                    conv.output_batch_dimension,
                    conv.output_feature_dimension,
                ] {
                    out.extend_from_slice(&encode_mlir_prefix_varint(scalar as u64));
                }
                for list in [
                    &conv.input_spatial_dimensions,
                    &conv.kernel_spatial_dimensions,
                    &conv.output_spatial_dimensions,
                ] {
                    out.extend_from_slice(&encode_mlir_prefix_varint(list.len() as u64));
                    for &ax in list {
                        out.extend_from_slice(&encode_mlir_prefix_varint(ax as u64));
                    }
                }
            }
            Self::VhloGatherDimensionNumbersV1(g) => {
                out.extend_from_slice(&encode_mlir_prefix_varint(25));
                out.extend_from_slice(&encode_mlir_prefix_varint(g.index_vector_dim as u64));
                for list in [
                    &g.offset_dims,
                    &g.collapsed_slice_dims,
                    &g.operand_batching_dims,
                    &g.start_indices_batching_dims,
                    &g.start_index_map,
                ] {
                    out.extend_from_slice(&encode_mlir_prefix_varint(list.len() as u64));
                    for &ax in list {
                        out.extend_from_slice(&encode_mlir_prefix_varint(ax as u64));
                    }
                }
            }
            Self::VhloScatterDimensionNumbersV1(sc) => {
                out.extend_from_slice(&encode_mlir_prefix_varint(26));
                out.extend_from_slice(&encode_mlir_prefix_varint(sc.index_vector_dim as u64));
                for list in [
                    &sc.update_window_dims,
                    &sc.inserted_window_dims,
                    &sc.input_batching_dims,
                    &sc.scatter_indices_batching_dims,
                    &sc.scatter_dims_to_operand_dims,
                ] {
                    out.extend_from_slice(&encode_mlir_prefix_varint(list.len() as u64));
                    for &ax in list {
                        out.extend_from_slice(&encode_mlir_prefix_varint(ax as u64));
                    }
                }
            }
            Self::VhloChannelHandleV1 {
                handle,
                channel_type,
            } => {
                out.extend_from_slice(&encode_mlir_prefix_varint(27));
                out.extend_from_slice(&encode_mlir_prefix_varint(Self::zigzag_encode(*handle)));
                out.extend_from_slice(&encode_mlir_prefix_varint(Self::zigzag_encode(
                    *channel_type,
                )));
            }
            Self::VhloFftTypeV1(kind) => {
                out.extend_from_slice(&encode_mlir_prefix_varint(28));
                let code = match kind {
                    crate::compiler::ast::FftKind::Fft => 0,
                    crate::compiler::ast::FftKind::Ifft => 1,
                    crate::compiler::ast::FftKind::Rfft => 2,
                    crate::compiler::ast::FftKind::Irfft => 3,
                };
                out.extend_from_slice(&encode_mlir_prefix_varint(code));
            }
            Self::VhloCustomCallApiVersionV1(ver) => {
                out.extend_from_slice(&encode_mlir_prefix_varint(29));
                out.extend_from_slice(&encode_mlir_prefix_varint(Self::zigzag_encode(i64::from(
                    *ver,
                ))));
            }
            Self::VhloOutputOperandAliasV1 {
                output_tuple_indices,
                operand_index,
                operand_tuple_indices,
            } => {
                out.extend_from_slice(&encode_mlir_prefix_varint(30));
                out.extend_from_slice(&encode_mlir_prefix_varint(Self::zigzag_encode(
                    *operand_index,
                )));
                for list in [output_tuple_indices, operand_tuple_indices] {
                    out.extend_from_slice(&encode_mlir_prefix_varint(list.len() as u64));
                    for &idx in list {
                        out.extend_from_slice(&encode_mlir_prefix_varint(Self::zigzag_encode(idx)));
                    }
                }
            }
        }
        out
    }

    /// Decodes a binary custom-encoded `kAttrType` entry starting with a standard upstream dialect
    /// `PrefixVarInt` tag (`1..=30`).
    ///
    /// # Arguments
    ///
    /// * `bytes` - Raw byte slice of a single `kAttrType` entry.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::MlirBytecodeDecodeError`] if the entry is empty, truncated, or uses an unsupported tag.
    #[allow(clippy::too_many_lines)]
    pub fn decode_binary(bytes: &[u8]) -> LibTpuResult<Self> {
        use crate::types::ElementType;
        if bytes.is_empty() {
            return Err(LibTpuError::MlirBytecodeDecodeError {
                section_id: 2,
                offset: 0,
                reason: "Empty binary kAttrType entry",
            });
        }
        let mut cursor = bytes;
        let tag = decode_mlir_prefix_varint(&mut cursor).map_err(|_| {
            LibTpuError::MlirBytecodeDecodeError {
                section_id: 2,
                offset: 0,
                reason: "Truncated tag varint in binary kAttrType entry",
            }
        })?;
        let parse_et = |raw_u64: u64| -> ElementType {
            i32::try_from(raw_u64)
                .ok()
                .and_then(|r| ElementType::from_raw(r).ok())
                .unwrap_or(ElementType::F32)
        };
        match tag {
            1 => {
                let packed = decode_mlir_prefix_varint(&mut cursor)?;
                #[allow(clippy::cast_possible_truncation)]
                let signedness = (packed & 0x03) as u8;
                let width = u32::try_from(packed >> 2).unwrap_or(32);
                Ok(Self::IntegerType { width, signedness })
            }
            2 => {
                let et_raw = decode_mlir_prefix_varint(&mut cursor)?;
                Ok(Self::ScalarType(parse_et(et_raw)))
            }
            3 => {
                let et_raw = decode_mlir_prefix_varint(&mut cursor)?;
                #[allow(clippy::cast_possible_truncation)]
                let memory_space = decode_mlir_prefix_varint(&mut cursor)? as u8;
                let rank = usize::try_from(decode_mlir_prefix_varint(&mut cursor)?).unwrap_or(0);
                let mut dims = Vec::with_capacity(rank);
                for _ in 0..rank {
                    let zz = decode_mlir_prefix_varint(&mut cursor)?;
                    dims.push(Self::zigzag_decode(zz));
                }
                Ok(Self::RankedTensorType {
                    dims,
                    element_type: parse_et(et_raw),
                    memory_space,
                })
            }
            4 => {
                let n_in = usize::try_from(decode_mlir_prefix_varint(&mut cursor)?).unwrap_or(0);
                let mut input_type_indices = Vec::with_capacity(n_in);
                for _ in 0..n_in {
                    #[allow(clippy::cast_possible_truncation)]
                    input_type_indices.push(decode_mlir_prefix_varint(&mut cursor)? as u32);
                }
                let n_out = usize::try_from(decode_mlir_prefix_varint(&mut cursor)?).unwrap_or(0);
                let mut result_type_indices = Vec::with_capacity(n_out);
                for _ in 0..n_out {
                    #[allow(clippy::cast_possible_truncation)]
                    result_type_indices.push(decode_mlir_prefix_varint(&mut cursor)? as u32);
                }
                Ok(Self::FunctionType {
                    input_type_indices,
                    result_type_indices,
                })
            }
            5 => {
                let et_raw = decode_mlir_prefix_varint(&mut cursor)?;
                let zz = decode_mlir_prefix_varint(&mut cursor)?;
                Ok(Self::IntegerAttr {
                    value: Self::zigzag_decode(zz),
                    element_type: parse_et(et_raw),
                })
            }
            6 => {
                let et_raw = decode_mlir_prefix_varint(&mut cursor)?;
                let (head, _) =
                    cursor
                        .split_at_checked(8)
                        .ok_or(LibTpuError::MlirBytecodeDecodeError {
                            section_id: 2,
                            offset: 2,
                            reason: "Truncated FloatAttr 8-byte payload in kAttrType",
                        })?;
                let bits = u64::from_le(bytemuck::pod_read_unaligned(head));
                Ok(Self::FloatAttr {
                    bits,
                    element_type: parse_et(et_raw),
                })
            }
            7 => {
                #[allow(clippy::cast_possible_truncation)]
                let string_index = decode_mlir_prefix_varint(&mut cursor)? as u32;
                Ok(Self::StringAttr { string_index })
            }
            8 => {
                let count = usize::try_from(decode_mlir_prefix_varint(&mut cursor)?).unwrap_or(0);
                let mut entries = Vec::with_capacity(count);
                for _ in 0..count {
                    #[allow(clippy::cast_possible_truncation)]
                    let k = decode_mlir_prefix_varint(&mut cursor)? as u32;
                    #[allow(clippy::cast_possible_truncation)]
                    let v = decode_mlir_prefix_varint(&mut cursor)? as u32;
                    entries.push((k, v));
                }
                Ok(Self::DictionaryAttr { entries })
            }
            9 => {
                let et_raw = decode_mlir_prefix_varint(&mut cursor)?;
                let is_splat = decode_mlir_prefix_varint(&mut cursor)? != 0;
                let rank = usize::try_from(decode_mlir_prefix_varint(&mut cursor)?).unwrap_or(0);
                let mut dims = Vec::with_capacity(rank);
                for _ in 0..rank {
                    let zz = decode_mlir_prefix_varint(&mut cursor)?;
                    dims.push(Self::zigzag_decode(zz));
                }
                let byte_len =
                    usize::try_from(decode_mlir_prefix_varint(&mut cursor)?).unwrap_or(0);
                let raw_bytes = cursor
                    .get(..byte_len.min(cursor.len()))
                    .unwrap_or_default()
                    .to_vec();
                Ok(Self::DenseElementsAttr {
                    dims,
                    element_type: parse_et(et_raw),
                    is_splat,
                    raw_bytes,
                })
            }
            10 => {
                let et_raw = decode_mlir_prefix_varint(&mut cursor)?;
                #[allow(clippy::cast_possible_truncation)]
                let resource_index = decode_mlir_prefix_varint(&mut cursor)? as u32;
                let rank = usize::try_from(decode_mlir_prefix_varint(&mut cursor)?).unwrap_or(0);
                let mut dims = Vec::with_capacity(rank);
                for _ in 0..rank {
                    let zz = decode_mlir_prefix_varint(&mut cursor)?;
                    dims.push(Self::zigzag_decode(zz));
                }
                Ok(Self::DenseResourceAttr {
                    dims,
                    element_type: parse_et(et_raw),
                    resource_index,
                })
            }
            11 => {
                let mut lists: [Vec<usize>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
                for list in &mut lists {
                    let n = usize::try_from(decode_mlir_prefix_varint(&mut cursor)?).unwrap_or(0);
                    for _ in 0..n {
                        let ax =
                            usize::try_from(decode_mlir_prefix_varint(&mut cursor)?).unwrap_or(0);
                        list.push(ax);
                    }
                }
                let [lhs_batching, rhs_batching, lhs_contracting, rhs_contracting] = lists;
                Ok(Self::DotDimensionNumbersAttr {
                    lhs_batching,
                    rhs_batching,
                    lhs_contracting,
                    rhs_contracting,
                })
            }
            12 => {
                let n = usize::try_from(decode_mlir_prefix_varint(&mut cursor)?).unwrap_or(0);
                let mut axes = Vec::with_capacity(n);
                for _ in 0..n {
                    #[allow(clippy::cast_possible_truncation)]
                    let name_idx = decode_mlir_prefix_varint(&mut cursor)? as u32;
                    #[allow(clippy::cast_possible_truncation)]
                    let sz = decode_mlir_prefix_varint(&mut cursor)? as u32;
                    axes.push((name_idx, sz));
                }
                Ok(Self::SdyMeshAttr { axes })
            }
            13 => {
                #[allow(clippy::cast_possible_truncation)]
                let mesh_name_index = decode_mlir_prefix_varint(&mut cursor)? as u32;
                let n_dims = usize::try_from(decode_mlir_prefix_varint(&mut cursor)?).unwrap_or(0);
                let mut dim_axis_indices = Vec::with_capacity(n_dims);
                for _ in 0..n_dims {
                    let n_ax =
                        usize::try_from(decode_mlir_prefix_varint(&mut cursor)?).unwrap_or(0);
                    let mut axes = Vec::with_capacity(n_ax);
                    for _ in 0..n_ax {
                        #[allow(clippy::cast_possible_truncation)]
                        axes.push(decode_mlir_prefix_varint(&mut cursor)? as u32);
                    }
                    dim_axis_indices.push(axes);
                }
                Ok(Self::SdyShardingAttr {
                    mesh_name_index,
                    dim_axis_indices,
                })
            }
            14 => {
                #[allow(clippy::cast_possible_truncation)]
                let memory_space = decode_mlir_prefix_varint(&mut cursor)? as u8;
                let n = usize::try_from(decode_mlir_prefix_varint(&mut cursor)?).unwrap_or(0);
                let mut tile_dims = Vec::with_capacity(n);
                for _ in 0..n {
                    let zz = decode_mlir_prefix_varint(&mut cursor)?;
                    tile_dims.push(Self::zigzag_decode(zz));
                }
                Ok(Self::TpuTiledLayoutAttr {
                    tile_dims,
                    memory_space,
                })
            }
            15 => Ok(Self::UnknownLocAttr),
            16 => {
                #[allow(clippy::cast_possible_truncation)]
                let file_string_index = decode_mlir_prefix_varint(&mut cursor)? as u32;
                #[allow(clippy::cast_possible_truncation)]
                let line = decode_mlir_prefix_varint(&mut cursor)? as u32;
                #[allow(clippy::cast_possible_truncation)]
                let column = decode_mlir_prefix_varint(&mut cursor)? as u32;
                Ok(Self::FileLineColLocAttr {
                    file_string_index,
                    line,
                    column,
                })
            }
            17 => {
                #[allow(clippy::cast_possible_truncation)]
                let target_loc = decode_mlir_prefix_varint(&mut cursor)? as u32;
                #[allow(clippy::cast_possible_truncation)]
                let site_loc = decode_mlir_prefix_varint(&mut cursor)? as u32;
                Ok(Self::CallSiteLocAttr {
                    callee_loc_index: target_loc,
                    caller_loc_index: site_loc,
                })
            }
            18 => {
                let n = usize::try_from(decode_mlir_prefix_varint(&mut cursor)?).unwrap_or(0);
                let mut loc_indices = Vec::with_capacity(n);
                for _ in 0..n {
                    #[allow(clippy::cast_possible_truncation)]
                    loc_indices.push(decode_mlir_prefix_varint(&mut cursor)? as u32);
                }
                Ok(Self::FusedLocAttr { loc_indices })
            }
            19 => {
                #[allow(clippy::cast_possible_truncation)]
                let name_string_index = decode_mlir_prefix_varint(&mut cursor)? as u32;
                #[allow(clippy::cast_possible_truncation)]
                let child_loc_index = decode_mlir_prefix_varint(&mut cursor)? as u32;
                Ok(Self::NameLocAttr {
                    name_string_index,
                    child_loc_index,
                })
            }
            20 => {
                let code = decode_mlir_prefix_varint(&mut cursor)?;
                let dir = match code {
                    1 => crate::compiler::ast::ComparisonDirection::Ne,
                    2 => crate::compiler::ast::ComparisonDirection::Ge,
                    3 => crate::compiler::ast::ComparisonDirection::Gt,
                    4 => crate::compiler::ast::ComparisonDirection::Le,
                    5 => crate::compiler::ast::ComparisonDirection::Lt,
                    _ => crate::compiler::ast::ComparisonDirection::Eq,
                };
                Ok(Self::VhloComparisonDirectionV1(dir))
            }
            21 => {
                let code = decode_mlir_prefix_varint(&mut cursor)?;
                let ct = match code {
                    1 => crate::compiler::ast::ComparisonType::TotalOrder,
                    2 => crate::compiler::ast::ComparisonType::Signed,
                    3 => crate::compiler::ast::ComparisonType::Unsigned,
                    _ => crate::compiler::ast::ComparisonType::Float,
                };
                Ok(Self::VhloComparisonTypeV1(ct))
            }
            22 => {
                let n = usize::try_from(decode_mlir_prefix_varint(&mut cursor)?).unwrap_or(0);
                let mut levels = Vec::with_capacity(n);
                for _ in 0..n {
                    let code = decode_mlir_prefix_varint(&mut cursor)?;
                    let lvl = match code {
                        1 => crate::compiler::ast::PrecisionLevel::High,
                        2 => crate::compiler::ast::PrecisionLevel::Highest,
                        _ => crate::compiler::ast::PrecisionLevel::Default,
                    };
                    levels.push(lvl);
                }
                Ok(Self::VhloPrecisionConfigV1(levels))
            }
            23 => {
                let code = decode_mlir_prefix_varint(&mut cursor)?;
                let mode = match code {
                    1 => crate::compiler::ast::TransposeMode::Transpose,
                    2 => crate::compiler::ast::TransposeMode::Adjoint,
                    _ => crate::compiler::ast::TransposeMode::NoTranspose,
                };
                Ok(Self::VhloTransposeV1(mode))
            }
            24 => {
                let input_batch_dimension =
                    usize::try_from(decode_mlir_prefix_varint(&mut cursor)?).unwrap_or(0);
                let input_feature_dimension =
                    usize::try_from(decode_mlir_prefix_varint(&mut cursor)?).unwrap_or(0);
                let kernel_input_feature_dimension =
                    usize::try_from(decode_mlir_prefix_varint(&mut cursor)?).unwrap_or(0);
                let kernel_output_feature_dimension =
                    usize::try_from(decode_mlir_prefix_varint(&mut cursor)?).unwrap_or(0);
                let output_batch_dimension =
                    usize::try_from(decode_mlir_prefix_varint(&mut cursor)?).unwrap_or(0);
                let output_feature_dimension =
                    usize::try_from(decode_mlir_prefix_varint(&mut cursor)?).unwrap_or(0);
                let mut lists: [Vec<usize>; 3] = [Vec::new(), Vec::new(), Vec::new()];
                for list in &mut lists {
                    let n = usize::try_from(decode_mlir_prefix_varint(&mut cursor)?).unwrap_or(0);
                    for _ in 0..n {
                        list.push(
                            usize::try_from(decode_mlir_prefix_varint(&mut cursor)?).unwrap_or(0),
                        );
                    }
                }
                let [
                    input_spatial_dimensions,
                    kernel_spatial_dimensions,
                    output_spatial_dimensions,
                ] = lists;
                Ok(Self::VhloConvDimensionNumbersV1(
                    crate::compiler::ast::ConvDimensionNumbersAttr {
                        input_batch_dimension,
                        input_feature_dimension,
                        input_spatial_dimensions,
                        kernel_input_feature_dimension,
                        kernel_output_feature_dimension,
                        kernel_spatial_dimensions,
                        output_batch_dimension,
                        output_feature_dimension,
                        output_spatial_dimensions,
                    },
                ))
            }
            25 => {
                let index_vector_dim =
                    usize::try_from(decode_mlir_prefix_varint(&mut cursor)?).unwrap_or(0);
                let mut lists: [Vec<usize>; 5] =
                    [Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()];
                for list in &mut lists {
                    let n = usize::try_from(decode_mlir_prefix_varint(&mut cursor)?).unwrap_or(0);
                    for _ in 0..n {
                        list.push(
                            usize::try_from(decode_mlir_prefix_varint(&mut cursor)?).unwrap_or(0),
                        );
                    }
                }
                let [
                    offset_dims,
                    collapsed_slice_dims,
                    operand_batching_dims,
                    start_indices_batching_dims,
                    start_index_map,
                ] = lists;
                Ok(Self::VhloGatherDimensionNumbersV1(
                    crate::compiler::ast::GatherDimensionNumbersAttr {
                        offset_dims,
                        collapsed_slice_dims,
                        operand_batching_dims,
                        start_indices_batching_dims,
                        start_index_map,
                        index_vector_dim,
                    },
                ))
            }
            26 => {
                let index_vector_dim =
                    usize::try_from(decode_mlir_prefix_varint(&mut cursor)?).unwrap_or(0);
                let mut lists: [Vec<usize>; 5] =
                    [Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()];
                for list in &mut lists {
                    let n = usize::try_from(decode_mlir_prefix_varint(&mut cursor)?).unwrap_or(0);
                    for _ in 0..n {
                        list.push(
                            usize::try_from(decode_mlir_prefix_varint(&mut cursor)?).unwrap_or(0),
                        );
                    }
                }
                let [
                    update_window_dims,
                    inserted_window_dims,
                    input_batching_dims,
                    scatter_indices_batching_dims,
                    scatter_dims_to_operand_dims,
                ] = lists;
                Ok(Self::VhloScatterDimensionNumbersV1(
                    crate::compiler::ast::ScatterDimensionNumbersAttr {
                        update_window_dims,
                        inserted_window_dims,
                        input_batching_dims,
                        scatter_indices_batching_dims,
                        scatter_dims_to_operand_dims,
                        index_vector_dim,
                    },
                ))
            }
            27 => {
                let handle = Self::zigzag_decode(decode_mlir_prefix_varint(&mut cursor)?);
                let channel_type = Self::zigzag_decode(decode_mlir_prefix_varint(&mut cursor)?);
                Ok(Self::VhloChannelHandleV1 {
                    handle,
                    channel_type,
                })
            }
            28 => {
                let code = decode_mlir_prefix_varint(&mut cursor)?;
                let kind = match code {
                    1 => crate::compiler::ast::FftKind::Ifft,
                    2 => crate::compiler::ast::FftKind::Rfft,
                    3 => crate::compiler::ast::FftKind::Irfft,
                    _ => crate::compiler::ast::FftKind::Fft,
                };
                Ok(Self::VhloFftTypeV1(kind))
            }
            29 => {
                let ver_i64 = Self::zigzag_decode(decode_mlir_prefix_varint(&mut cursor)?);
                #[allow(clippy::cast_possible_truncation)]
                let ver = ver_i64 as i32;
                Ok(Self::VhloCustomCallApiVersionV1(ver))
            }
            30 => {
                let operand_index = Self::zigzag_decode(decode_mlir_prefix_varint(&mut cursor)?);
                let mut lists: [Vec<i64>; 2] = [Vec::new(), Vec::new()];
                for list in &mut lists {
                    let n = usize::try_from(decode_mlir_prefix_varint(&mut cursor)?).unwrap_or(0);
                    for _ in 0..n {
                        list.push(Self::zigzag_decode(decode_mlir_prefix_varint(&mut cursor)?));
                    }
                }
                let [output_tuple_indices, operand_tuple_indices] = lists;
                Ok(Self::VhloOutputOperandAliasV1 {
                    output_tuple_indices,
                    operand_index,
                    operand_tuple_indices,
                })
            }
            _ => Err(LibTpuError::MlirBytecodeDecodeError {
                section_id: 2,
                offset: 1,
                reason: "Unsupported binary kAttrType tag in custom dialect entry",
            }),
        }
    }

    /// Converts this [`BinaryAttrTypeEntry`] into its canonical textual MLIR representation
    /// using `string_table` to resolve string/symbol indices.
    ///
    /// # Arguments
    ///
    /// * `string_table` - Section `0` (`kString`) string table.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn to_canonical_mlir_string(&self, string_table: &[String]) -> String {
        use crate::types::ElementType;
        let fmt_et = |et: ElementType| -> &'static str {
            match et {
                ElementType::Pred => "i1",
                ElementType::S2 => "s2",
                ElementType::U2 => "u2",
                ElementType::S4 => "s4",
                ElementType::U4 => "u4",
                ElementType::S8 => "i8",
                ElementType::U8 => "ui8",
                ElementType::S16 => "i16",
                ElementType::U16 => "ui16",
                ElementType::S32 => "i32",
                ElementType::U32 => "ui32",
                ElementType::S64 => "i64",
                ElementType::U64 => "ui64",
                ElementType::F16 => "f16",
                ElementType::Bf16 => "bf16",
                ElementType::F64 => "f64",
                ElementType::F4E2M1Fn => "f4E2M1FN",
                ElementType::F8E4M3Fn => "f8E4M3FN",
                ElementType::F8E4M3Fnuz => "f8E4M3FNUZ",
                ElementType::F8E4M3B11Fnuz => "f8E4M3B11FNUZ",
                ElementType::F8E5M2 => "f8E5M2",
                ElementType::F8E5M2Fnuz => "f8E5M2FNUZ",
                ElementType::F8E8M0Fnu => "f8E8M0FNU",
                ElementType::C64 => "complex<f32>",
                ElementType::C128 => "complex<f64>",
                ElementType::Token => "!stablehlo.token",
                _ => "f32",
            }
        };
        match self {
            Self::IntegerType { width, signedness } => match signedness {
                2 => format!("ui{width}"),
                _ => format!("i{width}"),
            },
            Self::ScalarType(et) => String::from(fmt_et(*et)),
            Self::RankedTensorType {
                dims, element_type, ..
            } => {
                let et_s = fmt_et(*element_type);
                if dims.is_empty() {
                    format!("tensor<{et_s}>")
                } else {
                    let d_str = dims
                        .iter()
                        .map(|&d| {
                            if d < 0 {
                                String::from("?")
                            } else {
                                d.to_string()
                            }
                        })
                        .collect::<Vec<_>>()
                        .join("x");
                    format!("tensor<{d_str}x{et_s}>")
                }
            }
            Self::FunctionType {
                input_type_indices,
                result_type_indices,
            } => format!("func_type({input_type_indices:?} -> {result_type_indices:?})"),
            Self::IntegerAttr { value, .. } => value.to_string(),
            Self::FloatAttr { bits, .. } => format!("{:.6}", f64::from_bits(*bits)),
            Self::StringAttr { string_index } => string_table
                .get(*string_index as usize)
                .cloned()
                .unwrap_or_else(|| format!("str_{string_index}")),
            Self::DictionaryAttr { entries } => {
                let parts: Vec<String> = entries
                    .iter()
                    .map(|&(k, v)| {
                        let k_str = string_table.get(k as usize).map_or("attr", String::as_str);
                        format!("{k_str} = {v}")
                    })
                    .collect();
                format!("{{{}}}", parts.join(", "))
            }
            Self::DenseElementsAttr {
                dims,
                element_type,
                raw_bytes,
                ..
            } => {
                let et_s = fmt_et(*element_type);
                let mut hex = String::with_capacity(2 + raw_bytes.len() * 2);
                hex.push_str("0x");
                for &b in raw_bytes {
                    use std::fmt::Write as _;
                    let _ = write!(hex, "{b:02x}");
                }
                let d_str = dims
                    .iter()
                    .map(i64::to_string)
                    .collect::<Vec<_>>()
                    .join("x");
                if d_str.is_empty() {
                    format!("dense<\"{hex}\"> : tensor<{et_s}>")
                } else {
                    format!("dense<\"{hex}\"> : tensor<{d_str}x{et_s}>")
                }
            }
            Self::DenseResourceAttr { resource_index, .. } => {
                format!("dense_resource<res_{resource_index}>")
            }
            Self::DotDimensionNumbersAttr {
                lhs_batching,
                rhs_batching,
                lhs_contracting,
                rhs_contracting,
            } => format!(
                "#stablehlo.dot<lhs_batching_dimensions = {lhs_batching:?}, rhs_batching_dimensions = {rhs_batching:?}, lhs_contracting_dimensions = {lhs_contracting:?}, rhs_contracting_dimensions = {rhs_contracting:?}>"
            ),
            Self::SdyMeshAttr { axes } => {
                let ax_s: Vec<String> = axes
                    .iter()
                    .map(|&(idx, sz)| {
                        let nm = string_table.get(idx as usize).map_or("x", String::as_str);
                        format!("\"{nm}\"={sz}")
                    })
                    .collect();
                format!("#sdy.mesh<[{}]>", ax_s.join(", "))
            }
            Self::SdyShardingAttr {
                mesh_name_index,
                dim_axis_indices,
            } => {
                let mesh = string_table
                    .get(*mesh_name_index as usize)
                    .map_or("mesh", String::as_str);
                let dims_s: Vec<String> = dim_axis_indices
                    .iter()
                    .map(|ax_list| {
                        let names: Vec<String> = ax_list
                            .iter()
                            .map(|&i| {
                                let s = string_table.get(i as usize).map_or("x", String::as_str);
                                format!("\"{s}\"")
                            })
                            .collect();
                        format!("{{{}}}", names.join(", "))
                    })
                    .collect();
                format!("#sdy.sharding<@{mesh}, [{}]>", dims_s.join(", "))
            }
            Self::TpuTiledLayoutAttr {
                tile_dims,
                memory_space,
            } => {
                let t_s = tile_dims
                    .iter()
                    .map(i64::to_string)
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("#tpu.tiled<({t_s}), space={memory_space}>")
            }
            Self::UnknownLocAttr => String::from("loc(unknown)"),
            Self::FileLineColLocAttr {
                file_string_index,
                line,
                column,
            } => {
                let f_str = string_table
                    .get(*file_string_index as usize)
                    .map_or("module.mlir", String::as_str);
                format!("loc(\"{f_str}\":{line}:{column})")
            }
            Self::CallSiteLocAttr {
                callee_loc_index,
                caller_loc_index,
            } => {
                format!("loc(callsite(#loc{callee_loc_index} at #loc{caller_loc_index}))")
            }
            Self::FusedLocAttr { loc_indices } => {
                let refs: Vec<String> = loc_indices.iter().map(|i| format!("#loc{i}")).collect();
                format!("loc(fused[{}])", refs.join(", "))
            }
            Self::NameLocAttr {
                name_string_index,
                child_loc_index,
            } => {
                let nm = string_table
                    .get(*name_string_index as usize)
                    .map_or("op", String::as_str);
                format!("loc(\"{nm}\"(#loc{child_loc_index}))")
            }
            Self::VhloComparisonDirectionV1(dir) => {
                format!("#stablehlo<comparison_direction {}>", dir.as_str())
            }
            Self::VhloComparisonTypeV1(ct) => {
                let s = match ct {
                    crate::compiler::ast::ComparisonType::Float => "FLOAT",
                    crate::compiler::ast::ComparisonType::TotalOrder => "TOTALORDER",
                    crate::compiler::ast::ComparisonType::Signed => "SIGNED",
                    crate::compiler::ast::ComparisonType::Unsigned => "UNSIGNED",
                };
                format!("#stablehlo<comparison_type {s}>")
            }
            Self::VhloPrecisionConfigV1(levels) => {
                let parts: Vec<&str> = levels
                    .iter()
                    .map(|l| match l {
                        crate::compiler::ast::PrecisionLevel::Default => {
                            "#stablehlo<precision DEFAULT>"
                        }
                        crate::compiler::ast::PrecisionLevel::High => "#stablehlo<precision HIGH>",
                        crate::compiler::ast::PrecisionLevel::Highest => {
                            "#stablehlo<precision HIGHEST>"
                        }
                    })
                    .collect();
                format!("[{}]", parts.join(", "))
            }
            Self::VhloTransposeV1(mode) => {
                let s = match mode {
                    crate::compiler::ast::TransposeMode::NoTranspose => "NO_TRANSPOSE",
                    crate::compiler::ast::TransposeMode::Transpose => "TRANSPOSE",
                    crate::compiler::ast::TransposeMode::Adjoint => "ADJOINT",
                };
                format!("#stablehlo<transpose {s}>")
            }
            Self::VhloConvDimensionNumbersV1(c) => format!(
                "#stablehlo.conv<input_batch_dimension = {}, input_feature_dimension = {}, input_spatial_dimensions = {:?}, kernel_input_feature_dimension = {}, kernel_output_feature_dimension = {}, kernel_spatial_dimensions = {:?}, output_batch_dimension = {}, output_feature_dimension = {}, output_spatial_dimensions = {:?}>",
                c.input_batch_dimension,
                c.input_feature_dimension,
                c.input_spatial_dimensions,
                c.kernel_input_feature_dimension,
                c.kernel_output_feature_dimension,
                c.kernel_spatial_dimensions,
                c.output_batch_dimension,
                c.output_feature_dimension,
                c.output_spatial_dimensions
            ),
            Self::VhloGatherDimensionNumbersV1(g) => format!(
                "#stablehlo.gather<offset_dims = {:?}, collapsed_slice_dims = {:?}, operand_batching_dims = {:?}, start_indices_batching_dims = {:?}, start_index_map = {:?}, index_vector_dim = {}>",
                g.offset_dims,
                g.collapsed_slice_dims,
                g.operand_batching_dims,
                g.start_indices_batching_dims,
                g.start_index_map,
                g.index_vector_dim
            ),
            Self::VhloScatterDimensionNumbersV1(sc) => format!(
                "#stablehlo.scatter<update_window_dims = {:?}, inserted_window_dims = {:?}, input_batching_dims = {:?}, scatter_indices_batching_dims = {:?}, scatter_dims_to_operand_dims = {:?}, index_vector_dim = {}>",
                sc.update_window_dims,
                sc.inserted_window_dims,
                sc.input_batching_dims,
                sc.scatter_indices_batching_dims,
                sc.scatter_dims_to_operand_dims,
                sc.index_vector_dim
            ),
            Self::VhloChannelHandleV1 {
                handle,
                channel_type,
            } => format!("#stablehlo.channel_handle<handle = {handle}, type = {channel_type}>"),
            Self::VhloFftTypeV1(kind) => {
                let s = match kind {
                    crate::compiler::ast::FftKind::Fft => "FFT",
                    crate::compiler::ast::FftKind::Ifft => "IFFT",
                    crate::compiler::ast::FftKind::Rfft => "RFFT",
                    crate::compiler::ast::FftKind::Irfft => "IRFFT",
                };
                format!("#stablehlo<fft_type {s}>")
            }
            Self::VhloCustomCallApiVersionV1(ver) => ver.to_string(),
            Self::VhloOutputOperandAliasV1 {
                output_tuple_indices,
                operand_index,
                operand_tuple_indices,
            } => format!(
                "#vhlo.output_operand_alias_v1<output_tuple_indices = {output_tuple_indices:?}, operand_index = {operand_index}, operand_tuple_indices = {operand_tuple_indices:?}>"
            ),
        }
    }
}
