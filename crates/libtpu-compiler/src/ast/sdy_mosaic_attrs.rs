//! Shardy (`sdy`), Mosaic TPU dialect, `AffineMapExpr`, `MlirLocation`, and `MlirAttribute` AST nodes.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Shardy (`sdy`) device mesh declaration (`sdy.mesh @mesh = <["x"=2, "y"=4], device_ids=[...]>`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SdyMeshAttr {
    /// Symbolic mesh name (without `@`).
    pub name: String,
    /// Ordered `(axis_name, axis_size)` pairs.
    pub axes: Vec<(String, usize)>,
    /// Optional explicit logical device ID permutation list.
    pub device_ids: Vec<usize>,
}

impl SdyMeshAttr {
    /// Computes the total number of devices in the mesh (`product(axis_size)`).
    #[must_use]
    pub fn total_devices(&self) -> usize {
        if self.axes.is_empty() {
            return self.device_ids.len().max(1);
        }
        self.axes
            .iter()
            .fold(1_usize, |acc, &(_, sz)| acc.saturating_mul(sz.max(1)))
    }
}

/// Expands a list of collective `target_axes` against `mesh` into 2D `replica_groups`.
///
/// # Arguments
///
/// * `mesh` - Logical [`SdyMeshAttr`] defining ordered `(axis_name, axis_size)` dimensions.
/// * `target_axes` - Ordered mesh axis names along which the collective operates.
#[must_use]
pub fn expand_mesh_axes_to_replica_groups(
    mesh: &SdyMeshAttr,
    target_axes: &[String],
) -> Vec<Vec<usize>> {
    if mesh.axes.is_empty() {
        return if mesh.device_ids.is_empty() {
            Vec::new()
        } else {
            vec![mesh.device_ids.clone()]
        };
    }
    let sizes: Vec<usize> = mesh.axes.iter().map(|&(_, sz)| sz.max(1)).collect();
    let mut rev_strides = Vec::with_capacity(sizes.len());
    let mut running = 1_usize;
    for &sz in sizes.iter().rev() {
        rev_strides.push(running);
        running = running.saturating_mul(sz);
    }
    rev_strides.reverse();
    let strides = rev_strides;
    let devices: Vec<usize> = if mesh.device_ids.len() == running {
        mesh.device_ids.clone()
    } else {
        (0..running).collect()
    };
    let mut target_positions = Vec::with_capacity(target_axes.len());
    for target_name in target_axes {
        if let Some(pos) = mesh.axes.iter().position(|(nm, _)| nm == target_name)
            && !target_positions.contains(&pos)
        {
            target_positions.push(pos);
        }
    }
    if target_positions.is_empty() && !target_axes.is_empty() {
        return Vec::new();
    }
    let outer_positions: Vec<usize> = (0..mesh.axes.len())
        .filter(|pos| !target_positions.contains(pos))
        .collect();
    let outer_count = outer_positions.iter().fold(1_usize, |acc, &pos| {
        acc.saturating_mul(sizes.get(pos).copied().unwrap_or(1))
    });
    let inner_count = target_positions.iter().fold(1_usize, |acc, &pos| {
        acc.saturating_mul(sizes.get(pos).copied().unwrap_or(1))
    });
    let mut groups = Vec::with_capacity(outer_count);
    for outer_idx in 0..outer_count {
        let mut rem_outer = outer_idx;
        let mut outer_base = 0_usize;
        for &pos in outer_positions.iter().rev() {
            let sz = sizes.get(pos).copied().unwrap_or(1);
            let coord = rem_outer % sz;
            rem_outer /= sz;
            outer_base = outer_base
                .saturating_add(coord.saturating_mul(strides.get(pos).copied().unwrap_or(1)));
        }
        let mut group = Vec::with_capacity(inner_count);
        for inner_idx in 0..inner_count {
            let mut rem_inner = inner_idx;
            let mut linear = outer_base;
            for &pos in target_positions.iter().rev() {
                let sz = sizes.get(pos).copied().unwrap_or(1);
                let coord = rem_inner % sz;
                rem_inner /= sz;
                linear = linear
                    .saturating_add(coord.saturating_mul(strides.get(pos).copied().unwrap_or(1)));
            }
            group.extend(devices.get(linear).copied());
        }
        groups.push(group);
    }
    groups
}

/// Parses textual `#stablehlo.replica_group_mesh_axes<mesh = @m, axes = [...]>` into `(mesh_name, axis_names)`.
///
/// # Arguments
///
/// * `raw` - Attribute string representation.
#[must_use]
pub fn parse_replica_group_mesh_axes_text(raw: &str) -> Option<(String, Vec<String>)> {
    if !raw.contains("replica_group_mesh_axes") {
        return None;
    }
    let (_, after_at) = raw.split_once('@')?;
    let mesh_name: String = after_at
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '.')
        .collect();
    if mesh_name.is_empty() {
        return None;
    }
    let axes_tail = raw.split_once("axes").map_or(after_at, |(_, t)| t);
    let mut axes = Vec::new();
    let mut rest = axes_tail;
    while let Some((_, after_open_quote)) = rest.split_once('"') {
        let Some((axis_name, after_close_quote)) = after_open_quote.split_once('"') else {
            break;
        };
        if !axis_name.is_empty() {
            axes.push(String::from(axis_name));
        }
        rest = after_close_quote;
    }
    Some((mesh_name, axes))
}

/// Per-dimension axis sharding specification inside an [`SdyTensorShardingAttr`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SdyDimensionSharding {
    /// Ordered mesh axis names partitioning this tensor dimension (e.g., `["x", "y"]`).
    pub axes: Vec<String>,
    /// Whether this dimension is open (`?`) to further Shardy propagation.
    pub is_open: bool,
    /// Optional sharding priority (`p0`, `p1`, etc.).
    pub priority: Option<i64>,
}

/// Shardy (`#sdy.sharding<@mesh, [...], replicated={...}, unreduced={...}>`) attribute.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SdyTensorShardingAttr {
    /// Referenced mesh symbol name (e.g., `"mesh"`) or inline mesh definition.
    pub mesh_name: String,
    /// Per-tensor-dimension sharding specifiers.
    pub dim_shardings: Vec<SdyDimensionSharding>,
    /// Explicitly replicated mesh axes.
    pub replicated_axes: Vec<String>,
    /// Explicitly unreduced mesh axes.
    pub unreduced_axes: Vec<String>,
}

/// TPU Mosaic (`#tpu.*`) dialect-specific attribute value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MosaicDialectAttr {
    /// Grid iteration dimension semantics (`#tpu.dimension_semantics<parallel>` or `arbitrary`).
    DimensionSemantics(String),
    /// Memory space attribute (`#tpu.memory_space<vmem>`).
    MemorySpace(TpuMemorySpace),
    /// Core type attribute (`#tpu.core_type<tensor_core>`).
    CoreType(String),
    /// Tiled physical layout attribute (`#tpu.tiled<(8, 128), [1, 1]>`).
    TiledLayout {
        /// Nested tile dimension extents (e.g., `[[8, 128]]`).
        tiles: Vec<Vec<i64>>,
        /// Tile strides along physical dimensions.
        tile_strides: Vec<i64>,
    },
    /// Pipeline schedule / window parameters dictionary.
    WindowParams(BTreeMap<String, MlirAttribute>),
}

/// Affine map expression (`affine_map<(d0, d1)[s0] -> (d0 + s0, d1)>`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct AffineMapExpr {
    /// Dimension parameter identifiers (`d0`, `d1`, ...).
    pub dims: Vec<String>,
    /// Symbol parameter identifiers (`s0`, `s1`, ...).
    pub symbols: Vec<String>,
    /// Result expression strings.
    pub results: Vec<String>,
}

/// Source location metadata (`loc(...)`) attached to an MLIR operation or block argument.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MlirLocation {
    /// Unknown location (`loc(unknown)`).
    Unknown,
    /// File/line/column location (`loc("file.py":10:4)`).
    FileLineCol {
        /// Source file path.
        file: String,
        /// 1-based line number.
        line: usize,
        /// 1-based column number.
        column: usize,
    },
    /// Reference to a location alias (`loc(#loc0)`).
    Alias(String),
    /// Named location (`loc("op_name"(#loc0))`).
    Named {
        /// Location label.
        name: String,
        /// Optional child location.
        child: Option<Box<Self>>,
    },
    /// Callsite location (`loc(callsite(#callee at #caller))`).
    CallSite {
        /// Callee location.
        callee: Box<Self>,
        /// Caller location.
        caller: Box<Self>,
    },
    /// Fused location (`loc(fused[#loc1, #loc2])`).
    Fused(Vec<Self>),
}

/// Strongly-typed MLIR attribute hierarchy (`MlirAttribute`).
#[derive(Debug, Clone, PartialEq)]
pub enum MlirAttribute {
    /// Boolean literal (`true` or `false`).
    Bool(bool),
    /// Signed or unsigned integer literal (`42 : i64`).
    Integer {
        /// Numeric integer value.
        value: i128,
        /// Optional integer type annotation.
        ty: Option<ElementType>,
    },
    /// Floating-point literal (`3.14 : f32`).
    Float {
        /// Numeric float value.
        value: f64,
        /// Optional float type annotation.
        ty: Option<ElementType>,
    },
    /// Decoded string literal (`"tpu_v5p"`).
    String(String),
    /// Type value attribute (`tensor<4xf32>`).
    Type(MlirType),
    /// Flat or nested symbol reference (`@main`, `@mesh::@x`).
    SymbolRef(Vec<String>),
    /// Homogeneous or heterogeneous attribute array (`[...]`).
    Array(Vec<Self>),
    /// Dense 64-bit integer array (`array<i64: 0, 1, 2>`).
    DenseI64Array(Vec<i64>),
    /// Dense boolean array (`array<i1: true, false>`).
    DenseBoolArray(Vec<bool>),
    /// Dense multi-dimensional tensor literal (`dense<...>`).
    DenseElements(DenseElementsAttr),
    /// Zero-copy ref-counted constant slab (`>= 4 KiB`) borrowed from MLIR bytecode or `asm_resource_blob`.
    BorrowedDenseSlab {
        /// Shared immutable little-endian tensor byte slab with lazy `Blake3` content digest.
        slab: AlignedTensorSlab,
        /// Optional ranked tensor type attached to the constant attribute.
        tensor_type: Option<RankedTensorType>,
    },
    /// External dense resource handle (`dense_resource<__elided__>`).
    DenseResource(String),
    /// Nested attribute dictionary (`{key = val, ...}`).
    Dictionary(BTreeMap<String, Self>),
    /// `stablehlo.dot_general` contraction dimension numbers (`#stablehlo.dot<...>`).
    DotDimensionNumbers(DotDimensionNumbersAttr),
    /// `stablehlo.convolution` spatial dimension numbers (`#stablehlo.conv<...>`).
    ConvDimensionNumbers(ConvDimensionNumbersAttr),
    /// `stablehlo.gather` dimension numbers (`#stablehlo.gather<...>`).
    GatherDimensionNumbers(GatherDimensionNumbersAttr),
    /// `stablehlo.scatter` dimension numbers (`#stablehlo.scatter<...>`).
    ScatterDimensionNumbers(ScatterDimensionNumbersAttr),
    /// Comparison direction (`#stablehlo<comparison_direction LT>`).
    ComparisonDirection(ComparisonDirection),
    /// Comparison type (`#stablehlo<comparison_type FLOAT>`).
    ComparisonType(ComparisonType),
    /// MXU precision configuration (`[#stablehlo<precision HIGH>, ...]`).
    PrecisionConfig(Vec<PrecisionLevel>),
    /// FFT kind (`#stablehlo<fft_type FFT>`).
    FftType(FftKind),
    /// PRNG algorithm (`#stablehlo<rng_algorithm THREE_FRY>`).
    RngAlgorithm(RngAlgorithmKind),
    /// Triangular solve transpose mode (`#stablehlo<transpose NO_TRANSPOSE>`).
    TransposeKind(TransposeMode),
    /// Cross-device communication channel handle (`#stablehlo.channel_handle<handle = 1, type = 2>`).
    ChannelHandle {
        /// Channel identifier.
        handle: i64,
        /// Channel type.
        channel_type: i64,
    },
    /// Shardy mesh definition (`#sdy.mesh<...>`).
    SdyMesh(SdyMeshAttr),
    /// Shardy tensor sharding (`#sdy.sharding<...>`).
    SdyTensorSharding(SdyTensorShardingAttr),
    /// Shardy per-value tensor sharding list (`#sdy.sharding_per_value<[...]>`).
    SdyTensorShardingPerValue(Vec<SdyTensorShardingAttr>),
    /// TPU Mosaic dialect attribute (`#tpu.*`).
    MosaicAttr(MosaicDialectAttr),
    /// Affine map attribute (`affine_map<...>`).
    AffineMap(AffineMapExpr),
    /// Source location attribute (`loc(...)`).
    Location(MlirLocation),
}

impl Eq for MlirAttribute {}

impl MlirAttribute {
    /// Extracts a `Vec<usize>` from an integer [`Self::Array`], [`Self::DenseI64Array`], or [`Self::DenseElements`].
    #[must_use]
    pub fn as_usize_vec(&self) -> Vec<usize> {
        match self {
            Self::DenseI64Array(vals) => vals
                .iter()
                .filter_map(|&v| usize::try_from(v).ok())
                .collect(),
            Self::Array(items) => items
                .iter()
                .filter_map(|item| match item {
                    Self::Integer { value, .. } => usize::try_from(*value).ok(),
                    _ => None,
                })
                .collect(),
            Self::DenseElements(de) => {
                if let Some(raw) = &de.raw_bytes
                    && de.values_f64.is_empty()
                {
                    let elem_ty = de
                        .tensor_type
                        .as_ref()
                        .map_or(ElementType::S64, |rt| rt.element_type);
                    return elem_ty
                        .unpack_to_i128_vec(raw)
                        .into_iter()
                        .filter_map(|v| usize::try_from(v).ok())
                        .collect();
                }
                de.values_f64
                    .iter()
                    .filter_map(|&v| {
                        if v >= 0.0 {
                            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                            Some(v as usize)
                        } else {
                            None
                        }
                    })
                    .collect()
            }
            _ => Vec::new(),
        }
    }

    /// Resolves a `replica_groups` attribute (`Array`, 2D `DenseElements`, `DenseI64Array`,
    ///
    /// or `#stablehlo.replica_group_mesh_axes<mesh = @..., axes = [...]>`) into 2D `Vec<Vec<usize>>` groups.
    ///
    /// # Arguments
    ///
    /// * `sdy_meshes` - Module-level [`SdyMeshAttr`] table indexed by mesh symbol name.
    #[must_use]
    pub fn to_replica_groups(&self, sdy_meshes: &BTreeMap<String, SdyMeshAttr>) -> Vec<Vec<usize>> {
        match self {
            Self::Array(groups) => groups
                .iter()
                .map(Self::as_usize_vec)
                .filter(|g| !g.is_empty())
                .collect(),
            Self::DenseI64Array(_) => {
                let row = self.as_usize_vec();
                if row.is_empty() {
                    Vec::new()
                } else {
                    vec![row]
                }
            }
            Self::DenseElements(de) => {
                let flat = self.as_usize_vec();
                if flat.is_empty() {
                    return Vec::new();
                }
                let group_width = de
                    .tensor_type
                    .as_ref()
                    .and_then(|rt| rt.dims.get(1))
                    .and_then(|d| usize::try_from(d.concrete_extent()).ok())
                    .unwrap_or(0);
                if group_width > 0 && flat.len() % group_width == 0 {
                    flat.chunks_exact(group_width)
                        .map(<[usize]>::to_vec)
                        .collect()
                } else {
                    vec![flat]
                }
            }
            Self::String(raw) => {
                let Some((mesh_name, target_axes)) = parse_replica_group_mesh_axes_text(raw) else {
                    return Vec::new();
                };
                let Some(mesh) = sdy_meshes
                    .get(&mesh_name)
                    .or_else(|| sdy_meshes.values().next())
                else {
                    return Vec::new();
                };
                expand_mesh_axes_to_replica_groups(mesh, &target_axes)
            }
            _ => Vec::new(),
        }
    }

    /// Extracts a single `usize` from an [`Self::Integer`] attribute.
    #[must_use]
    pub fn as_usize(&self) -> Option<usize> {
        match self {
            Self::Integer { value, .. } => usize::try_from(*value).ok(),
            _ => None,
        }
    }

    /// Extracts a single signed `i64` from an [`Self::Integer`] attribute.
    #[must_use]
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Integer { value, .. } => i64::try_from(*value).ok(),
            _ => None,
        }
    }

    /// Extracts a string slice from a [`Self::String`] or [`Self::SymbolRef`] attribute.
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            Self::SymbolRef(parts) => parts.last().map(String::as_str),
            _ => None,
        }
    }

    /// Extracts a slice-flattened list of [`PrecisionLevel`] values from [`Self::PrecisionConfig`],
    /// [`Self::Array`], or comma-delimited [`Self::String`] attributes.
    #[must_use]
    pub fn as_precision_levels(&self) -> Vec<PrecisionLevel> {
        match self {
            Self::PrecisionConfig(levels) => levels.clone(),
            Self::Array(items) => items.iter().flat_map(Self::as_precision_levels).collect(),
            Self::String(s) => s
                .split(',')
                .filter_map(PrecisionLevel::from_ident)
                .collect(),
            _ => Vec::new(),
        }
    }

    /// Formats this [`MlirAttribute`] into canonical MLIR attribute syntax for Section `2` (`kAttrType`) serialization.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn to_mlir_string(&self) -> String {
        match self {
            Self::Bool(b) => b.to_string(),
            Self::Integer { value, .. } => value.to_string(),
            Self::Float { value, .. } => format!("{value}"),
            Self::String(s) => format!("\"{s}\""),
            Self::SymbolRef(parts) => format!("@{}", parts.join("::@")),
            Self::Array(items) => {
                let joined = items
                    .iter()
                    .map(Self::to_mlir_string)
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("[{joined}]")
            }
            Self::DenseI64Array(vals) => {
                let joined = vals
                    .iter()
                    .map(i64::to_string)
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("array<i64: {joined}>")
            }
            Self::DenseBoolArray(vals) => {
                let joined = vals
                    .iter()
                    .map(bool::to_string)
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("array<i1: {joined}>")
            }
            Self::DenseElements(de) => {
                if de.values_f64.len() == 1 {
                    format!("dense<{}>", de.values_f64.first().copied().unwrap_or(0.0))
                } else {
                    let joined = de
                        .values_f64
                        .iter()
                        .map(f64::to_string)
                        .collect::<Vec<_>>()
                        .join(", ");
                    format!("dense<[{joined}]>")
                }
            }
            Self::BorrowedDenseSlab { slab, .. } => {
                format!("dense_resource<__libtpu_slab_len_{}>", slab.len())
            }
            Self::Dictionary(map) => {
                let entries = map
                    .iter()
                    .map(|(k, v)| format!("{k} = {}", v.to_mlir_string()))
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("{{{entries}}}")
            }
            Self::ComparisonDirection(dir) => {
                format!("#stablehlo<comparison_direction {}>", dir.as_str())
            }
            Self::DotDimensionNumbers(d) => {
                let lb = d
                    .lhs_batching_dimensions
                    .iter()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join(", ");
                let rb = d
                    .rhs_batching_dimensions
                    .iter()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join(", ");
                let lc = d
                    .lhs_contracting_dimensions
                    .iter()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join(", ");
                let rc = d
                    .rhs_contracting_dimensions
                    .iter()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join(", ");
                format!(
                    "#stablehlo.dot<lhs_batching_dimensions = [{lb}], rhs_batching_dimensions = [{rb}], lhs_contracting_dimensions = [{lc}], rhs_contracting_dimensions = [{rc}]>"
                )
            }
            Self::SdyTensorSharding(sh) => {
                let dims = sh
                    .dim_shardings
                    .iter()
                    .map(|ds| {
                        let axes = ds
                            .axes
                            .iter()
                            .map(|a| format!("\"{a}\""))
                            .collect::<Vec<_>>()
                            .join(", ");
                        format!("{{{axes}}}")
                    })
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("#sdy.sharding<@{}, [{dims}]>", sh.mesh_name)
            }
            _ => String::from("\"attr\""),
        }
    }
}

/// Strongly-typed operation classification across all supported dialects.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AstOpKind {
    /// Direct hardware/evaluator [`TpuOpCode`] operation.
    HardwareOp(TpuOpCode),
    /// Function return or region terminator (`func.return`, `stablehlo.return`, `sdy.return`, `scf.yield`).
    Return,
    /// Tuple construction (`stablehlo.tuple`, `mhlo.tuple`, HLO `tuple`).
    Tuple,
    /// Tuple element extraction (`stablehlo.get_tuple_element`, HLO `get-tuple-element`).
    GetTupleElement {
        /// Zero-based tuple element index.
        index: usize,
    },
    /// Parameter input instruction in XLA HLO (`parameter(k)`).
    Parameter {
        /// Zero-based parameter index.
        index: usize,
    },
    /// Reduction operation with nested combiner region (`stablehlo.reduce`, `mhlo.reduce`, HLO `reduce`).
    Reduce,
    /// `AllReduce` collective with nested combiner region (`stablehlo.all_reduce`).
    AllReduce,
    /// `ReduceScatter` collective with nested combiner region (`stablehlo.reduce_scatter`).
    ReduceScatter,
    /// Structured `while` loop with condition and body regions (`stablehlo.while`, `scf.while`, HLO `while`).
    While,
    /// Conditional `if` / `case` branch operation with nested regions (`stablehlo.if`, `stablehlo.case`, `scf.if`).
    Conditional,
    /// Shardy SPMD `sdy.manual_computation` region wrapper.
    SdyManualComputation,
    /// Shardy `sdy.sharding_constraint` or `sdy.reshard` annotation op.
    SdyShardingConstraint,
    /// Shardy `sdy.named_computation` or `sdy.data_flow_edge`.
    SdyDataFlow,
    /// Client HLO (`chlo.broadcast_*`, `chlo.erf`, `chlo.lgamma`, etc.) op requiring decomposition.
    ChloDecomposable(String),
    /// TPU Mosaic asynchronous DMA initiation (`tpu.enqueue_dma`, `tpu.dma_copy`).
    MosaicDmaStart,
    /// TPU Mosaic asynchronous DMA wait (`tpu.wait_dma`, `tpu.dma_wait`).
    MosaicDmaWait,
    /// TPU Mosaic hardware semaphore operation (`tpu.semaphore_signal`, `tpu.semaphore_wait`, `tpu.semaphore_read`, `tpu.barrier`).
    MosaicSemaphore(String),
    /// TPU Mosaic VMEM/SMEM load or store (`tpu.vector_load`, `tpu.vector_store`, `tpu.load`, `tpu.store`, `memref.load`, `memref.store`).
    MosaicMemoryOp(String),
    /// Structured `scf.for` loop inside a Mosaic kernel.
    ScfFor,
    /// Call to another function or HLO computation (`func.call`, HLO `call`).
    Call(String),
    /// Metadata-only or no-op barrier (`optimization_barrier`, `after_all`, `create_token`, `sdy.mesh`).
    BarrierOrToken,
}

/// SSA result defined on the left-hand side of an [`AstOperation`] (`%0`, `%res:2`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AstOpResult {
    /// Base SSA value name including `%` (e.g., `"%0"`, `"%res"`).
    pub name: String,
    /// Number of packed results in this binding (`1` for `%0`, `2` for `%res:2`).
    pub count: usize,
}

/// SSA operand referenced by an [`AstOperation`] (`%arg0`, `%0#1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AstOperand {
    /// Base SSA value name including `%` (e.g., `"%arg0"`, `"%0"`).
    pub name: String,
    /// Optional multi-result index (`Some(1)` for `%0#1`, `None` for `%0`).
    pub result_index: Option<usize>,
    /// Source span of the operand reference.
    pub span: TokenSpan,
}

/// Block or function argument declaration (`%arg0: tensor<4xf32> {sdy.sharding = ...} loc(...)`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AstBlockArg {
    /// SSA variable name including `%` (e.g., `"%arg0"`).
    pub ssa_name: String,
    /// Argument type.
    pub ty: MlirType,
    /// Optional per-argument attribute dictionary.
    pub attrs: BTreeMap<String, MlirAttribute>,
    /// Optional source location.
    pub location: Option<MlirLocation>,
}

/// Function return type entry (`tensor<4xf32> {sdy.sharding = ...}`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AstResultType {
    /// Result type.
    pub ty: MlirType,
    /// Optional per-result attribute dictionary.
    pub attrs: BTreeMap<String, MlirAttribute>,
}

/// Single operation node inside an [`AstBlock`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AstOperation {
    /// Defined SSA output bindings on the LHS of `=`.
    pub results: Vec<AstOpResult>,
    /// Dialect classification (`StableHlo`, `Mhlo`, `Chlo`, `Sdy`, `TpuMosaic`, etc.).
    pub dialect: DialectKind,
    /// Unqualified operation mnemonic (e.g., `"add"`, `"dot_general"`, `"manual_computation"`).
    pub mnemonic: String,
    /// Strongly-typed operation classification.
    pub op_kind: AstOpKind,
    /// Input SSA operands.
    pub operands: Vec<AstOperand>,
    /// Nested regions attached to this operation (`reduce`, `while`, `if`, `sdy.manual_computation`, `scf.for`).
    pub regions: Vec<AstRegion>,
    /// Successor block labels (`^bb1`, `^bb2`).
    pub successors: Vec<String>,
    /// Named attributes attached to this operation.
    pub attributes: BTreeMap<String, MlirAttribute>,
    /// Functional type signature `(operand_types) -> (result_types)`.
    pub signature: AstFunctionType,
    /// Optional trailing `loc(...)` annotation.
    pub location: Option<MlirLocation>,
    /// Source span of the operation.
    pub span: TokenSpan,
}

/// Basic block (`^bb0(%arg0: T): ...`) inside an [`AstRegion`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct AstBlock {
    /// Optional caret label (e.g., `Some("^bb0")`, `None` for implicit entry block).
    pub label: Option<String>,
    /// Block header SSA arguments.
    pub arguments: Vec<AstBlockArg>,
    /// Sequence of operations inside the block.
    pub operations: Vec<AstOperation>,
    /// Source span of the block.
    pub span: TokenSpan,
}

/// Lexical region (`{ ^bb0(...): ... }`) attached to an [`AstFunction`] or [`AstOperation`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct AstRegion {
    /// Ordered basic blocks inside the region.
    pub blocks: Vec<AstBlock>,
    /// Source span of the region.
    pub span: TokenSpan,
}

/// Parsed MLIR `func.func` declaration or definition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AstFunction {
    /// Function symbol name (without `@`, e.g., `"main"`).
    pub name: String,
    /// Function visibility (`Public`, `Private`, `Nested`).
    pub visibility: Visibility,
    /// Function input arguments.
    pub arguments: Vec<AstBlockArg>,
    /// Function output result types and attributes.
    pub results: Vec<AstResultType>,
    /// Function-level attributes (`attributes { ... }`).
    pub function_attrs: BTreeMap<String, MlirAttribute>,
    /// Function body region.
    pub body: AstRegion,
    /// Source span of the function.
    pub span: TokenSpan,
}

/// Window dimension descriptor in textual XLA HLO (`window={size=3x3 stride=1x1 pad=1_1x1_1}`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct HloWindowSpec {
    /// Window kernel dimensions (`size=3x3`).
    pub size: Vec<usize>,
    /// Window step strides (`stride=1x1`).
    pub stride: Vec<usize>,
    /// Low-edge padding per spatial dimension (`pad=1_1x1_1`).
    pub pad_low: Vec<usize>,
    /// High-edge padding per spatial dimension (`pad=1_1x1_1`).
    pub pad_high: Vec<usize>,
    /// Base operand dilation per spatial dimension (`lhs_dilate=1x1`).
    pub lhs_dilate: Vec<usize>,
    /// Window kernel dilation per spatial dimension (`rhs_dilate=1x1`).
    pub rhs_dilate: Vec<usize>,
}

/// Single instruction inside a textual XLA HLO computation (`[ROOT] %name = f32[4] add(%a, %b), ...`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HloInstructionAst {
    /// Instruction name (normalized without leading `%`, e.g., `"add.1"`).
    pub name: String,
    /// Whether this instruction is marked with the `ROOT` keyword.
    pub is_root: bool,
    /// Parsed instruction output type (`RankedTensor`, `Tuple`, or `Token`).
    pub result_type: MlirType,
    /// XLA HLO opcode string (e.g., `"parameter"`, `"add"`, `"dot"`, `"reduce"`, `"tuple"`).
    pub opcode: String,
    /// Strongly-typed operation kind.
    pub op_kind: AstOpKind,
    /// Operand instruction names (normalized without leading `%`).
    pub operands: Vec<String>,
    /// Parameter index for `parameter(k)` instructions.
    pub parameter_index: Option<usize>,
    /// Tuple element index for `get-tuple-element(%t), index=k`.
    pub tuple_index: Option<usize>,
    /// Referenced sub-computations (`to_apply=%reducer`, `calls=%sub`, `condition=%cond`, `body=%body`).
    pub called_computations: BTreeMap<String, String>,
    /// Parsed `window={...}` specification for `convolution` and `reduce-window`.
    pub window: Option<HloWindowSpec>,
    /// Parsed `dim_labels=b01f_01io->b01f` for `convolution`.
    pub conv_dim_labels: Option<ConvDimensionNumbersAttr>,
    /// Parsed dot contraction and batch dimensions (`lhs_contracting_dims={...}`, etc.).
    pub dot_dims: DotDimensionNumbersAttr,
    /// Parsed dimension list (`dimensions={1,0}`).
    pub dimensions: Vec<usize>,
    /// Parsed slice bounds (`slice={[0:2:1], [1:4:2]}`).
    pub slice_bounds: Vec<(usize, usize, usize)>,
    /// Parsed padding config (`padding=1_1_0x2_2_0`).
    pub padding_config: Vec<(usize, usize, usize)>,
    /// Parsed HLO sharding string (`sharding={devices=[2,2]0,1,2,3}`).
    pub sharding: Option<String>,
    /// Parsed `custom_call_target="..."`.
    pub custom_call_target: Option<String>,
    /// Parsed `backend_config="..."`.
    pub backend_config: Option<String>,
    /// Parsed `channel_id=k`.
    pub channel_id: Option<i64>,
    /// Parsed `replica_groups={{0,1},{2,3}}`.
    pub replica_groups: Vec<Vec<usize>>,
    /// Control predecessor instruction names (`control-predecessors={%a, %b}`).
    pub control_predecessors: Vec<String>,
    /// Additional key-value attributes (`iota_dimension=0`, `direction=LT`, etc.).
    pub extra_attrs: BTreeMap<String, MlirAttribute>,
    /// Source span of the instruction.
    pub span: TokenSpan,
}

/// Parsed textual XLA HLO computation (`[ENTRY] %main (p0: f32[4]) -> f32[4] { ... }`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HloComputationAst {
    /// Computation name (normalized without leading `%`).
    pub name: String,
    /// Whether this computation is prefixed with `ENTRY`.
    pub is_entry: bool,
    /// Optional explicit parameter `(name, MlirType)` declarations in the computation header.
    pub header_params: Vec<(String, MlirType)>,
    /// Optional explicit return type in the computation header.
    pub header_return_type: Option<MlirType>,
    /// Instructions in lexical order.
    pub instructions: Vec<HloInstructionAst>,
    /// Source span of the computation.
    pub span: TokenSpan,
}

/// Top-level unified AST for a parsed MLIR (`stablehlo`, `mhlo`, `chlo`, `sdy`, `tpu` Mosaic) or XLA HLO module.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct AstModule {
    /// Optional module symbol name (e.g., `Some("jit_step")` from `module @jit_step` or `HloModule jit_step`).
    pub name: Option<String>,
    /// Module-level attribute dictionary (`module @m attributes { ... }`).
    pub attributes: BTreeMap<String, MlirAttribute>,
    /// Top-level `!alias = type` definitions.
    pub type_aliases: BTreeMap<String, MlirType>,
    /// Top-level `#alias = attr` definitions.
    pub attr_aliases: BTreeMap<String, MlirAttribute>,
    /// Top-level Shardy `sdy.mesh @name = <...>` declarations.
    pub sdy_meshes: BTreeMap<String, SdyMeshAttr>,
    /// Top-level `#loc = loc(...)` location alias definitions.
    pub locations: BTreeMap<String, MlirLocation>,
    /// Named zero-copy binary resource slabs parsed from `{-# dialect_resources: { ... } #-}` or `kResource`.
    pub dialect_resources: BTreeMap<String, AlignedTensorSlab>,
    /// Parsed MLIR functions (`func.func`).
    pub functions: Vec<AstFunction>,
    /// Top-level module body operations outside of `func.func` (for bare MLIR snippets).
    pub top_level_operations: Vec<AstOperation>,
    /// Parsed textual XLA HLO computations (`ENTRY %main { ... }`, `%reducer { ... }`).
    pub hlo_computations: Vec<HloComputationAst>,
    /// Source span of the module.
    pub span: TokenSpan,
}
