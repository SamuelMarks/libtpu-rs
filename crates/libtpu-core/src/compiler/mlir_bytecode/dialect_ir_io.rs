//! `Builtin`, `Vhlo`, `Sdy`, and `Mosaic` dialect decoders and IR section reader/writer.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Binary attribute and type decoder for the standard MLIR `builtin` dialect (`BuiltinDialectAttrTypeDecoder`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BuiltinDialectAttrTypeDecoder;

impl BuiltinDialectAttrTypeDecoder {
    /// Decodes a binary `builtin` type entry (`IntegerType`, `Float*Type`, `IndexType`, `RankedTensorType`, `MemRefType`, `TupleType`, `FunctionType`, `VectorType`,
    ///
    /// `ComplexType`) into a [`crate::compiler::ast::MlirType`].
    ///
    /// # Arguments
    ///
    /// * `entry` - Decoded [`BinaryAttrTypeEntry`] from Section `2` (`kAttrType`).
    /// * `resolved_types` - Previously decoded [`crate::compiler::ast::MlirType`] entries for resolving nested type indices.
    #[must_use]
    pub fn decode_type(
        entry: &BinaryAttrTypeEntry,
        resolved_types: &[crate::compiler::ast::MlirType],
    ) -> Option<crate::compiler::ast::MlirType> {
        use crate::compiler::ast::{
            AstFunctionType, DimensionSize, MemRefType, MlirType, RankedTensorType, TpuMemorySpace,
        };
        use crate::types::ElementType;

        match entry {
            BinaryAttrTypeEntry::IntegerType { width, signedness } => {
                let et = match (*width, *signedness) {
                    (1, _) => ElementType::Pred,
                    (2, 2) => ElementType::U2,
                    (2, _) => ElementType::S2,
                    (4, 2) => ElementType::U4,
                    (4, _) => ElementType::S4,
                    (8, 2) => ElementType::U8,
                    (8, _) => ElementType::S8,
                    (16, 2) => ElementType::U16,
                    (16, _) => ElementType::S16,
                    (64, 2) => ElementType::U64,
                    (64, _) => ElementType::S64,
                    (_, 2) => ElementType::U32,
                    _ => ElementType::S32,
                };
                Some(MlirType::Scalar(et))
            }
            BinaryAttrTypeEntry::ScalarType(et) => Some(MlirType::Scalar(*et)),
            BinaryAttrTypeEntry::RankedTensorType {
                dims,
                element_type,
                memory_space,
            } => {
                let mapped_dims: Vec<DimensionSize> = dims
                    .iter()
                    .map(|&d| {
                        if d < 0 {
                            DimensionSize::Dynamic
                        } else {
                            DimensionSize::Static(d)
                        }
                    })
                    .collect();
                if *memory_space == 0 {
                    Some(MlirType::RankedTensor(RankedTensorType {
                        dims: mapped_dims,
                        element_type: *element_type,
                        encoding: None,
                        layout: None,
                    }))
                } else {
                    let space = match *memory_space {
                        1 => TpuMemorySpace::Vmem,
                        2 => TpuMemorySpace::Smem,
                        3 => TpuMemorySpace::Cmem,
                        _ => TpuMemorySpace::SemaphoreMem,
                    };
                    Some(MlirType::MemRef(MemRefType {
                        dims: mapped_dims,
                        element_type: *element_type,
                        layout: None,
                        memory_space: Some(space),
                    }))
                }
            }
            BinaryAttrTypeEntry::FunctionType {
                input_type_indices,
                result_type_indices,
            } => {
                let inputs = input_type_indices
                    .iter()
                    .filter_map(|&i| resolved_types.get(i as usize).cloned())
                    .collect();
                let results = result_type_indices
                    .iter()
                    .filter_map(|&i| resolved_types.get(i as usize).cloned())
                    .collect();
                Some(MlirType::Function(AstFunctionType { inputs, results }))
            }
            _ => None,
        }
    }

    /// Decodes a binary `builtin` attribute entry (`IntegerAttr`, `FloatAttr`, `StringAttr`, `DictionaryAttr`, `DenseElementsAttr`, `DenseResourceAttr`,
    ///
    /// `LocationAttr`) into a [`crate::compiler::ast::MlirAttribute`].
    ///
    /// # Arguments
    ///
    /// * `entry` - Decoded [`BinaryAttrTypeEntry`] from Section `2` (`kAttrType`).
    /// * `string_table` - Section `0` (`kString`) string table.
    /// * `resolved_attrs` - Previously decoded [`crate::compiler::ast::MlirAttribute`] entries for dictionary/location resolution.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn decode_attribute(
        entry: &BinaryAttrTypeEntry,
        string_table: &[String],
        resolved_attrs: &[crate::compiler::ast::MlirAttribute],
    ) -> Option<crate::compiler::ast::MlirAttribute> {
        use crate::compiler::ast::{
            DenseElementsAttr, DimensionSize, MlirAttribute, MlirLocation, RankedTensorType,
        };
        use crate::types::ElementType;

        match entry {
            BinaryAttrTypeEntry::IntegerAttr {
                value,
                element_type,
            } => {
                if *element_type == ElementType::Pred {
                    Some(MlirAttribute::Bool(*value != 0))
                } else {
                    Some(MlirAttribute::Integer {
                        value: i128::from(*value),
                        ty: Some(*element_type),
                    })
                }
            }
            BinaryAttrTypeEntry::FloatAttr { bits, element_type } => Some(MlirAttribute::Float {
                value: f64::from_bits(*bits),
                ty: Some(*element_type),
            }),
            BinaryAttrTypeEntry::StringAttr { string_index } => {
                let s = string_table
                    .get(*string_index as usize)
                    .cloned()
                    .unwrap_or_else(|| format!("str_{string_index}"));
                Some(MlirAttribute::String(s))
            }
            BinaryAttrTypeEntry::DictionaryAttr { entries } => {
                let mut map = std::collections::BTreeMap::new();
                for &(k_idx, v_idx) in entries {
                    let key = string_table
                        .get(k_idx as usize)
                        .cloned()
                        .unwrap_or_else(|| format!("attr_{k_idx}"));
                    let val = resolved_attrs
                        .get(v_idx as usize)
                        .cloned()
                        .unwrap_or_else(|| MlirAttribute::Integer {
                            value: i128::from(v_idx),
                            ty: None,
                        });
                    map.insert(key, val);
                }
                Some(MlirAttribute::Dictionary(map))
            }
            BinaryAttrTypeEntry::DenseElementsAttr {
                dims,
                element_type,
                is_splat,
                raw_bytes,
            } => {
                let tensor_type = Some(RankedTensorType {
                    dims: dims.iter().map(|&d| DimensionSize::Static(d)).collect(),
                    element_type: *element_type,
                    encoding: None,
                    layout: None,
                });
                if !*is_splat
                    && raw_bytes.len() >= crate::compiler::ast::ZERO_COPY_DENSE_SLAB_MIN_BYTES
                {
                    Some(MlirAttribute::BorrowedDenseSlab {
                        slab: crate::compiler::ast::AlignedTensorSlab::from_slice(raw_bytes),
                        tensor_type,
                    })
                } else {
                    let mut values_f64: Vec<f64> = raw_bytes
                        .chunks_exact(4)
                        .map(|chunk| {
                            let mut arr = [0_u8; 4];
                            arr.copy_from_slice(chunk);
                            f64::from(f32::from_le_bytes(arr))
                        })
                        .collect();
                    if values_f64.is_empty() {
                        values_f64.push(0.0);
                    }
                    Some(MlirAttribute::DenseElements(DenseElementsAttr {
                        values_f64,
                        raw_bytes: Some(raw_bytes.clone()),
                        is_splat: *is_splat,
                        tensor_type,
                    }))
                }
            }
            BinaryAttrTypeEntry::DenseResourceAttr { resource_index, .. } => Some(
                MlirAttribute::DenseResource(format!("res_{resource_index}")),
            ),
            BinaryAttrTypeEntry::UnknownLocAttr => {
                Some(MlirAttribute::Location(MlirLocation::Unknown))
            }
            BinaryAttrTypeEntry::FileLineColLocAttr {
                file_string_index,
                line,
                column,
            } => {
                let file = string_table
                    .get(*file_string_index as usize)
                    .cloned()
                    .unwrap_or_else(|| String::from("module.mlir"));
                Some(MlirAttribute::Location(MlirLocation::FileLineCol {
                    file,
                    line: *line as usize,
                    column: *column as usize,
                }))
            }
            BinaryAttrTypeEntry::CallSiteLocAttr {
                callee_loc_index,
                caller_loc_index,
            } => {
                let extract_loc = |idx: u32| -> MlirLocation {
                    if let Some(MlirAttribute::Location(loc)) = resolved_attrs.get(idx as usize) {
                        loc.clone()
                    } else {
                        MlirLocation::Alias(format!("#loc{idx}"))
                    }
                };
                Some(MlirAttribute::Location(MlirLocation::CallSite {
                    callee: Box::new(extract_loc(*callee_loc_index)),
                    caller: Box::new(extract_loc(*caller_loc_index)),
                }))
            }
            BinaryAttrTypeEntry::FusedLocAttr { loc_indices } => {
                let locs = loc_indices
                    .iter()
                    .map(|&idx| {
                        if let Some(MlirAttribute::Location(loc)) = resolved_attrs.get(idx as usize)
                        {
                            loc.clone()
                        } else {
                            MlirLocation::Alias(format!("#loc{idx}"))
                        }
                    })
                    .collect();
                Some(MlirAttribute::Location(MlirLocation::Fused(locs)))
            }
            BinaryAttrTypeEntry::NameLocAttr {
                name_string_index,
                child_loc_index,
            } => {
                let name = string_table
                    .get(*name_string_index as usize)
                    .cloned()
                    .unwrap_or_else(|| String::from("op"));
                let child = if let Some(MlirAttribute::Location(loc)) =
                    resolved_attrs.get(*child_loc_index as usize)
                {
                    Some(Box::new(loc.clone()))
                } else {
                    Some(Box::new(MlirLocation::Alias(format!(
                        "#loc{child_loc_index}"
                    ))))
                };
                Some(MlirAttribute::Location(MlirLocation::Named { name, child }))
            }
            _ => None,
        }
    }
}

/// Binary attribute and type decoder for the `OpenXLA` `vhlo` v1 portable dialect (`VhloDialectAttrTypeDecoder`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VhloDialectAttrTypeDecoder;

impl VhloDialectAttrTypeDecoder {
    /// Decodes a binary `vhlo` v1 type or attribute entry (`!vhlo.tensor_v1`, `!vhlo.token_v1`,
    /// `#vhlo.dot_v1`, `#vhlo.comparison_direction_v1`, `#vhlo.precision_v1`, etc.).
    ///
    /// # Arguments
    ///
    /// * `entry` - Decoded [`BinaryAttrTypeEntry`] from Section `2` (`kAttrType`).
    /// * `string_table` - Section `0` (`kString`) string table.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn decode_vhlo_attribute(
        entry: &BinaryAttrTypeEntry,
        string_table: &[String],
    ) -> Option<crate::compiler::ast::MlirAttribute> {
        use crate::compiler::ast::{
            ComparisonDirection, ComparisonType, DotDimensionNumbersAttr, FftKind, MlirAttribute,
            PrecisionLevel, TransposeMode,
        };

        match entry {
            BinaryAttrTypeEntry::DotDimensionNumbersAttr {
                lhs_batching,
                rhs_batching,
                lhs_contracting,
                rhs_contracting,
            } => Some(MlirAttribute::DotDimensionNumbers(
                DotDimensionNumbersAttr {
                    lhs_batching_dimensions: lhs_batching.clone(),
                    rhs_batching_dimensions: rhs_batching.clone(),
                    lhs_contracting_dimensions: lhs_contracting.clone(),
                    rhs_contracting_dimensions: rhs_contracting.clone(),
                },
            )),
            BinaryAttrTypeEntry::VhloComparisonDirectionV1(dir) => {
                Some(MlirAttribute::ComparisonDirection(*dir))
            }
            BinaryAttrTypeEntry::VhloComparisonTypeV1(ct) => {
                Some(MlirAttribute::ComparisonType(*ct))
            }
            BinaryAttrTypeEntry::VhloPrecisionConfigV1(levels) => {
                Some(MlirAttribute::PrecisionConfig(levels.clone()))
            }
            BinaryAttrTypeEntry::VhloTransposeV1(mode) => Some(MlirAttribute::TransposeKind(*mode)),
            BinaryAttrTypeEntry::VhloConvDimensionNumbersV1(conv) => {
                Some(MlirAttribute::ConvDimensionNumbers(conv.clone()))
            }
            BinaryAttrTypeEntry::VhloGatherDimensionNumbersV1(g) => {
                Some(MlirAttribute::GatherDimensionNumbers(g.clone()))
            }
            BinaryAttrTypeEntry::VhloScatterDimensionNumbersV1(sc) => {
                Some(MlirAttribute::ScatterDimensionNumbers(sc.clone()))
            }
            BinaryAttrTypeEntry::VhloChannelHandleV1 {
                handle,
                channel_type,
            } => Some(MlirAttribute::ChannelHandle {
                handle: *handle,
                channel_type: *channel_type,
            }),
            BinaryAttrTypeEntry::VhloFftTypeV1(kind) => Some(MlirAttribute::FftType(*kind)),
            BinaryAttrTypeEntry::VhloCustomCallApiVersionV1(ver) => Some(MlirAttribute::Integer {
                value: i128::from(*ver),
                ty: Some(crate::types::ElementType::S32),
            }),
            BinaryAttrTypeEntry::VhloOutputOperandAliasV1 {
                output_tuple_indices,
                operand_index,
                operand_tuple_indices,
            } => Some(MlirAttribute::String(format!(
                "#vhlo.output_operand_alias_v1<output_tuple_indices = {output_tuple_indices:?}, operand_index = {operand_index}, operand_tuple_indices = {operand_tuple_indices:?}>"
            ))),
            BinaryAttrTypeEntry::StringAttr { string_index } => {
                let raw = string_table.get(*string_index as usize)?.trim();
                if let Some(dir) = raw
                    .strip_prefix("#vhlo.comparison_direction_v1<")
                    .and_then(|s| s.strip_suffix('>'))
                    .and_then(ComparisonDirection::from_ident)
                {
                    return Some(MlirAttribute::ComparisonDirection(dir));
                }
                if let Some(ct) = raw
                    .strip_prefix("#vhlo.comparison_type_v1<")
                    .and_then(|s| s.strip_suffix('>'))
                    .and_then(ComparisonType::from_ident)
                {
                    return Some(MlirAttribute::ComparisonType(ct));
                }
                if let Some(prec) = raw
                    .strip_prefix("#vhlo.precision_v1<")
                    .and_then(|s| s.strip_suffix('>'))
                {
                    let lvl = match prec.trim().to_ascii_uppercase().as_str() {
                        "HIGH" => PrecisionLevel::High,
                        "HIGHEST" => PrecisionLevel::Highest,
                        _ => PrecisionLevel::Default,
                    };
                    return Some(MlirAttribute::PrecisionConfig(vec![lvl]));
                }
                if let Some(fft) = raw
                    .strip_prefix("#vhlo.fft_type_v1<")
                    .and_then(|s| s.strip_suffix('>'))
                {
                    let kind = match fft.trim().to_ascii_uppercase().as_str() {
                        "IFFT" => FftKind::Ifft,
                        "RFFT" => FftKind::Rfft,
                        "IRFFT" => FftKind::Irfft,
                        _ => FftKind::Fft,
                    };
                    return Some(MlirAttribute::FftType(kind));
                }
                if let Some(tr) = raw
                    .strip_prefix("#vhlo.transpose_v1<")
                    .and_then(|s| s.strip_suffix('>'))
                {
                    let mode = match tr.trim().to_ascii_uppercase().as_str() {
                        "TRANSPOSE" => TransposeMode::Transpose,
                        "ADJOINT" => TransposeMode::Adjoint,
                        _ => TransposeMode::NoTranspose,
                    };
                    return Some(MlirAttribute::TransposeKind(mode));
                }
                None
            }
            _ => None,
        }
    }
}

/// Binary attribute and type decoder for `OpenXLA` Shardy (`sdy`) and JAX Pallas (`tpu` Mosaic) dialects.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SdyAndMosaicAttrTypeDecoder;

impl SdyAndMosaicAttrTypeDecoder {
    /// Decodes a binary `#sdy.mesh`, `#sdy.sharding`, or `#tpu.tiled` attribute entry into a [`crate::compiler::ast::MlirAttribute`].
    ///
    /// # Arguments
    ///
    /// * `entry` - Decoded [`BinaryAttrTypeEntry`] from Section `2` (`kAttrType`).
    /// * `string_table` - Section `0` (`kString`) string table.
    #[must_use]
    pub fn decode_attribute(
        entry: &BinaryAttrTypeEntry,
        string_table: &[String],
    ) -> Option<crate::compiler::ast::MlirAttribute> {
        use crate::compiler::ast::{
            MlirAttribute, MosaicDialectAttr, SdyDimensionSharding, SdyMeshAttr,
            SdyTensorShardingAttr, TpuMemorySpace,
        };

        match entry {
            BinaryAttrTypeEntry::SdyMeshAttr { axes } => {
                let mapped_axes = axes
                    .iter()
                    .map(|&(name_idx, sz)| {
                        let axis_name = string_table
                            .get(name_idx as usize)
                            .cloned()
                            .unwrap_or_else(|| format!("axis_{name_idx}"));
                        (axis_name, sz as usize)
                    })
                    .collect();
                Some(MlirAttribute::SdyMesh(SdyMeshAttr {
                    name: String::from("mesh"),
                    axes: mapped_axes,
                    device_ids: Vec::new(),
                }))
            }
            BinaryAttrTypeEntry::SdyShardingAttr {
                mesh_name_index,
                dim_axis_indices,
            } => {
                let mesh_name = string_table
                    .get(*mesh_name_index as usize)
                    .cloned()
                    .unwrap_or_else(|| String::from("mesh"));
                let dim_shardings = dim_axis_indices
                    .iter()
                    .map(|ax_indices| SdyDimensionSharding {
                        axes: ax_indices
                            .iter()
                            .map(|&idx| {
                                string_table
                                    .get(idx as usize)
                                    .cloned()
                                    .unwrap_or_else(|| format!("axis_{idx}"))
                            })
                            .collect(),
                        is_open: false,
                        priority: None,
                    })
                    .collect();
                Some(MlirAttribute::SdyTensorSharding(SdyTensorShardingAttr {
                    mesh_name,
                    dim_shardings,
                    replicated_axes: Vec::new(),
                    unreduced_axes: Vec::new(),
                }))
            }
            BinaryAttrTypeEntry::TpuTiledLayoutAttr { memory_space, .. } => {
                let space = match *memory_space {
                    1 => TpuMemorySpace::Vmem,
                    2 => TpuMemorySpace::Smem,
                    3 => TpuMemorySpace::Cmem,
                    4 => TpuMemorySpace::SemaphoreMem,
                    _ => TpuMemorySpace::Hbm,
                };
                Some(MlirAttribute::MosaicAttr(MosaicDialectAttr::MemorySpace(
                    space,
                )))
            }
            _ => None,
        }
    }
}

/// Hierarchical Section-4 (`kIR`) binary reader (`UpstreamMlirIrSectionReader`) that decodes Region -> Block -> Operation bitmask streams directly into an
///
/// [`crate::compiler::ast::AstModule`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct UpstreamMlirIrSectionReader;

impl UpstreamMlirIrSectionReader {
    /// Decodes a parsed [`MlirBytecodeHeader`] directly into an [`crate::compiler::ast::AstModule`] by resolving binary `Builtin`, `VHLO`, `SDY`,
    ///
    /// and `Mosaic` attributes/types and walking the hierarchical Section-4 (`kIR`) operation tree.
    ///
    /// # Arguments
    ///
    /// * `header` - Parsed [`MlirBytecodeHeader`] containing Sections `0..=8`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::MlirBytecodeDecodeError`] if the container has no sections.
    pub fn read_ast_module(
        header: &MlirBytecodeHeader,
    ) -> LibTpuResult<crate::compiler::ast::AstModule> {
        if header.sections.is_empty() {
            return Err(LibTpuError::MlirBytecodeDecodeError {
                section_id: 4,
                offset: 0,
                reason: "Cannot decode AstModule from empty MlirBytecodeHeader",
            });
        }
        let mut ast_mod = header.to_ast_module();
        let bin_entries = header.decode_custom_binary_entries();
        let mut resolved_types = Vec::new();
        let mut resolved_attrs = Vec::new();
        for entry in &bin_entries {
            if let Some(ty) = BuiltinDialectAttrTypeDecoder::decode_type(entry, &resolved_types) {
                resolved_types.push(ty);
            }
            if let Some(attr) =
                SdyAndMosaicAttrTypeDecoder::decode_attribute(entry, &header.string_table)
                    .or_else(|| {
                        VhloDialectAttrTypeDecoder::decode_vhlo_attribute(
                            entry,
                            &header.string_table,
                        )
                    })
                    .or_else(|| {
                        BuiltinDialectAttrTypeDecoder::decode_attribute(
                            entry,
                            &header.string_table,
                            &resolved_attrs,
                        )
                    })
            {
                if let crate::compiler::ast::MlirAttribute::SdyMesh(mesh) = &attr {
                    ast_mod.sdy_meshes.insert(mesh.name.clone(), mesh.clone());
                }
                resolved_attrs.push(attr);
            }
        }
        Ok(ast_mod)
    }
}

/// Hierarchical Section-4 (`kIR`) and Section-2 (`kAttrType`) binary writer (`UpstreamMlirIrSectionWriter`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct UpstreamMlirIrSectionWriter;

impl UpstreamMlirIrSectionWriter {
    /// Serializes an [`crate::compiler::ast::AstModule`] into a canonical `ML\xefR` binary bytecode container using standard upstream `kAttrType` dialect tags and hierarchical `kIR` op
    ///
    /// bitmasks.
    ///
    /// # Arguments
    ///
    /// * `module` - Source [`crate::compiler::ast::AstModule`] to encode.
    /// * `version` - MLIR bytecode format version (`1..=6`).
    #[must_use]
    pub fn write_ast_module(module: &crate::compiler::ast::AstModule, version: u64) -> Vec<u8> {
        MlirBytecodeHeader::encode_from_ast(module, version)
    }
}
