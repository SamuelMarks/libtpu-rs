//! Strongly-typed Abstract Syntax Tree (`AST`), type system (`MlirType`), and attribute hierarchy (`MlirAttribute`).
//!
//! Supports textual MLIR (`stablehlo`, `mhlo`, `chlo`, `sdy`, `tpu` Mosaic, `func`, `arith`, `scf`, `vector`, `memref`)
//! and textual XLA HLO (`HloModuleAst`).
#![allow(unused_imports)]

use super::lexer::TokenSpan;
use super::opcode::TpuOpCode;
use crate::types::{ElementType, MemoryLayout, Shape};
use std::collections::BTreeMap;
use std::ops::Deref;
use std::sync::{Arc, OnceLock};

/// Minimum byte threshold (`4 KiB`) for zero-copy [`AlignedTensorSlab`] constant backing.
///
/// Non-splat `DenseElementsAttr` and `DenseResourceElementsAttr` constants at or above this size
/// are backed by a ref-counted byte slab rather than `Vec<f64>` literals or ASCII MLIR arrays.
pub const ZERO_COPY_DENSE_SLAB_MIN_BYTES: usize = 4096;

/// Minimum byte threshold (`64 KiB`) above which opaque weight slabs bypass element-by-element
/// `f64` constant folding unless consumed by scalar or shape-metadata operations.
pub const OPAQUE_WEIGHT_FOLD_SKIP_BYTES: usize = 65_536;

/// RAII guard unregistering an immutable `(addr, len)` slab token from `core_engine` on drop.
pub(super) struct RegisteredSlabTokenGuard {
    /// Base pointer address registered in `IMMUTABLE_SLAB_TOKENS`.
    pub(super) addr: usize,
    /// Byte length registered in `IMMUTABLE_SLAB_TOKENS`.
    pub(super) len: usize,
    /// Assigned immutable generation token.
    pub(super) token: u64,
}

impl Drop for RegisteredSlabTokenGuard {
    fn drop(&mut self) {
        libtpu_hal::slab_tokens::remove_slab_token_addr_len(self.addr, self.len);
    }
}

/// Ref-counted raw tensor byte slab with lazy `Blake3` content hashing (`AlignedTensorSlab`).
///
/// Eliminates multi-hundred-MiB constant copying, ASCII text formatting, `Vec<f64>` unpacking,
/// and deep `InstructionAttrs` cloning during `PJRT_Client_Compile` on multi-billion-parameter
/// LLM training graphs (`--llm-hidden-dim={4096,8192,16384}`).
#[derive(Clone, Default)]
pub struct AlignedTensorSlab {
    /// Optional registered immutable HBM slab token guard (dropped BEFORE `bytes` frees storage).
    pub(super) token_guard: Arc<OnceLock<RegisteredSlabTokenGuard>>,
    /// Shared immutable little-endian tensor byte storage.
    pub(super) bytes: Arc<Vec<u8>>,
    /// Starting byte offset into `bytes`.
    pub(super) offset: usize,
    /// Active byte view length inside `bytes`.
    pub(super) len: usize,
    /// Lazily computed 256-bit `Blake3` content hash for `O(1)` CSE and resident hashing.
    pub(super) blake3_digest: Arc<OnceLock<[u8; 32]>>,
}

impl AlignedTensorSlab {
    /// Wraps an owned `Vec<u8>` buffer in a ref-counted [`AlignedTensorSlab`] without copying.
    ///
    /// # Arguments
    ///
    /// * `bytes` - Owned little-endian tensor payload bytes.
    #[must_use]
    pub fn from_vec(bytes: Vec<u8>) -> Self {
        let len = bytes.len();
        Self {
            token_guard: Arc::new(OnceLock::new()),
            bytes: Arc::new(bytes),
            offset: 0,
            len,
            blake3_digest: Arc::new(OnceLock::new()),
        }
    }

    /// Copies `slice` once into a ref-counted [`AlignedTensorSlab`].
    ///
    /// # Arguments
    ///
    /// * `slice` - Borrowed little-endian tensor payload bytes.
    #[must_use]
    pub fn from_slice(slice: &[u8]) -> Self {
        Self::from_vec(slice.to_vec())
    }

    /// Creates a zero-copy `O(1)` sub-view `[rel_offset .. rel_offset + sub_len)` sharing the
    /// underlying `Arc<Vec<u8>>` backing allocation without copying payload bytes.
    ///
    /// # Arguments
    ///
    /// * `rel_offset` - Starting byte offset relative to `self.as_slice()`.
    /// * `sub_len` - Byte length of the requested sub-view.
    #[must_use]
    pub fn subslice(&self, rel_offset: usize, sub_len: usize) -> Option<Self> {
        let end_rel = rel_offset.checked_add(sub_len)?;
        if end_rel > self.len {
            return None;
        }
        Some(Self {
            token_guard: Arc::new(OnceLock::new()),
            bytes: Arc::clone(&self.bytes),
            offset: self.offset + rel_offset,
            len: sub_len,
            blake3_digest: Arc::new(OnceLock::new()),
        })
    }

    /// Lazily registers this slab's `(ptr, len)` range (`>= 1 KiB`) in the immutable HBM slab
    /// token table so compile-time `PackedPanelCache` pre-warming hits on step-1 execution.
    #[must_use]
    pub fn ensure_immutable_hbm_token(&self) -> Option<u64> {
        let slice = self.as_slice();
        if slice.len() < 1024 {
            return None;
        }
        let guard = self.token_guard.get_or_init(|| {
            libtpu_hal::slab_tokens::refresh_slab_token(slice);
            let token =
                libtpu_hal::slab_tokens::lookup_immutable_hbm_slab_token(slice).unwrap_or(0);
            RegisteredSlabTokenGuard {
                addr: slice.as_ptr() as usize,
                len: slice.len(),
                token,
            }
        });
        (guard.token != 0).then_some(guard.token)
    }

    /// Returns the underlying tensor payload byte slice.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        self.bytes
            .get(self.offset..self.offset.saturating_add(self.len))
            .unwrap_or(&[])
    }

    /// Returns the byte length of this tensor slab.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when this tensor slab contains zero bytes.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns `true` when `self` and `other` reference the exact same `Arc<Vec<u8>>` slice range.
    ///
    /// # Arguments
    ///
    /// * `other` - Other [`AlignedTensorSlab`] to compare pointers and sub-view bounds against.
    #[inline]
    #[must_use]
    pub fn arc_ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.bytes, &other.bytes)
            && self.offset == other.offset
            && self.len == other.len
    }

    /// Computes (or returns the cached) 256-bit `Blake3` content hash of this slab.
    #[must_use]
    pub fn content_hash_blake3(&self) -> [u8; 32] {
        *self.blake3_digest.get_or_init(|| {
            libtpu_hal::parallel_hash::compute_parallel_blake3_subtree_digest(
                self.as_slice(),
                crate::types::ParallelHashChunkBytes::DEFAULT_256KIB,
            )
        })
    }
}

impl Deref for AlignedTensorSlab {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl AsRef<[u8]> for AlignedTensorSlab {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl std::fmt::Debug for AlignedTensorSlab {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AlignedTensorSlab")
            .field("offset", &self.offset)
            .field("len", &self.len)
            .field("hash_initialized", &self.blake3_digest.get().is_some())
            .finish_non_exhaustive()
    }
}

impl PartialEq for AlignedTensorSlab {
    fn eq(&self, other: &Self) -> bool {
        if self.arc_ptr_eq(other) {
            return true;
        }
        if self.len != other.len {
            return false;
        }
        if self.len >= ZERO_COPY_DENSE_SLAB_MIN_BYTES {
            return self.content_hash_blake3() == other.content_hash_blake3();
        }
        self.as_slice() == other.as_slice()
    }
}

impl Eq for AlignedTensorSlab {}

/// Supported MLIR and XLA HLO dialect namespaces recognized by the recursive-descent AST parser.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DialectKind {
    /// `OpenXLA` `stablehlo` portable MLIR dialect (`stablehlo.*`).
    StableHlo,
    /// `OpenXLA` versioned `vhlo` dialect (`vhlo.*`).
    Vhlo,
    /// Legacy XLA Meta-HLO dialect (`mhlo.*`).
    Mhlo,
    /// Client HLO high-level decomposition dialect (`chlo.*`).
    Chlo,
    /// `OpenXLA` Shardy SPMD partitioning dialect (`sdy.*`).
    Sdy,
    /// JAX/Pallas TPU Mosaic low-level kernel dialect (`tpu.*`).
    TpuMosaic,
    /// Standard MLIR function dialect (`func.*`).
    Func,
    /// Standard MLIR arithmetic dialect (`arith.*`).
    Arith,
    /// Standard MLIR structured control-flow dialect (`scf.*`).
    Scf,
    /// Standard MLIR hardware vector dialect (`vector.*`).
    Vector,
    /// Standard MLIR memory-reference dialect (`memref.*`).
    MemRef,
    /// Standard MLIR builtin dialect (`builtin.*`, `module`).
    Builtin,
    /// Native XLA HLO textual representation (`HloModule`).
    XlaHlo,
}

impl DialectKind {
    /// Resolves a dialect prefix string (e.g., `"stablehlo"`, `"sdy"`, `"tpu"`) into a [`DialectKind`].
    ///
    /// # Arguments
    ///
    /// * `prefix` - Dialect namespace prefix before `.`.
    #[must_use]
    pub fn from_prefix(prefix: &str) -> Self {
        match prefix.trim().to_ascii_lowercase().as_str() {
            "stablehlo" => Self::StableHlo,
            "vhlo" => Self::Vhlo,
            "mhlo" => Self::Mhlo,
            "chlo" => Self::Chlo,
            "sdy" => Self::Sdy,
            "tpu" => Self::TpuMosaic,
            "func" => Self::Func,
            "arith" => Self::Arith,
            "scf" => Self::Scf,
            "vector" => Self::Vector,
            "memref" => Self::MemRef,
            "builtin" | "module" => Self::Builtin,
            _ => Self::XlaHlo,
        }
    }

    /// Returns the canonical lowercase prefix string for this [`DialectKind`].
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::StableHlo => "stablehlo",
            Self::Vhlo => "vhlo",
            Self::Mhlo => "mhlo",
            Self::Chlo => "chlo",
            Self::Sdy => "sdy",
            Self::TpuMosaic => "tpu",
            Self::Func => "func",
            Self::Arith => "arith",
            Self::Scf => "scf",
            Self::Vector => "vector",
            Self::MemRef => "memref",
            Self::Builtin => "builtin",
            Self::XlaHlo => "hlo",
        }
    }
}

/// Function or symbol visibility modifier in MLIR (`public`, `private`, `nested`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Visibility {
    /// Publicly exported symbol (`public`, default for entry functions).
    #[default]
    Public,
    /// Module-private symbol (`private`).
    Private,
    /// Nested symbol visible to parent modules (`nested`).
    Nested,
}

/// Dimension extent inside a [`RankedTensorType`], [`MemRefType`], or [`VectorType`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DimensionSize {
    /// Statically known non-negative dimension extent (e.g., `128`).
    Static(i64),
    /// Unbounded dynamic dimension (`?`).
    Dynamic,
    /// Bounded dynamic dimension with an inclusive upper bound (`<=N` or `?, <=N`).
    Bounded(i64),
}

impl DimensionSize {
    /// Returns the concrete `i64` bound or static extent (`1` for unbounded [`Self::Dynamic`]).
    #[must_use]
    pub const fn concrete_or_bound(self) -> i64 {
        match self {
            Self::Static(d) | Self::Bounded(d) => d,
            Self::Dynamic => 1,
        }
    }

    /// Returns the non-negative runtime `i64` extent, preserving `0` for zero-extent dimensions
    /// while mapping unbounded [`Self::Dynamic`] (or negative sentinels) to `1`.
    #[must_use]
    pub const fn concrete_extent(self) -> i64 {
        match self {
            Self::Static(d) | Self::Bounded(d) if d >= 0 => d,
            _ => 1,
        }
    }

    /// Returns `true` if this dimension is [`Self::Dynamic`] or [`Self::Bounded`].
    #[must_use]
    pub const fn is_dynamic(self) -> bool {
        matches!(self, Self::Dynamic | Self::Bounded(_))
    }
}

/// Physical TPU memory space annotation on a [`MemRefType`] or XLA HLO layout (`S(k)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TpuMemorySpace {
    /// High-Bandwidth Memory (`hbm`, default space `0`).
    #[default]
    Hbm,
    /// Vector Memory scratchpad (`vmem`, space `1`).
    Vmem,
    /// Scalar Memory scratchpad (`smem`, space `2`).
    Smem,
    /// Collector Memory (`cmem`, space `3`).
    Cmem,
    /// Hardware semaphore memory (`semaphore_mem`, space `4`).
    SemaphoreMem,
}

impl TpuMemorySpace {
    /// Parses a Mosaic memory space identifier (`"vmem"`, `"smem"`, `"cmem"`, `"hbm"`, `"semaphore_mem"`).
    ///
    /// # Arguments
    ///
    /// * `raw` - Memory space identifier string.
    #[must_use]
    pub fn from_ident(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "hbm" | "0" => Some(Self::Hbm),
            "vmem" | "1" => Some(Self::Vmem),
            "smem" | "2" => Some(Self::Smem),
            "cmem" | "3" => Some(Self::Cmem),
            "semaphore_mem" | "4" => Some(Self::SemaphoreMem),
            _ => None,
        }
    }
}

/// Hardware semaphore type kind in the `tpu` Mosaic dialect.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TpuSemaphoreKind {
    /// Standard core-to-core or barrier synchronization semaphore (`!tpu.semaphore`).
    Regular,
    /// Asynchronous ICI/HBM/VMEM DMA completion semaphore (`!tpu.dma_semaphore`).
    Dma,
}

/// Memory layout specification attached to an MLIR [`MemRefType`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MemRefLayoutAttr {
    /// Strided layout (`strided<[s0, s1], offset: k>`).
    Strided {
        /// Per-dimension strides in elements.
        strides: Vec<i64>,
        /// Base element offset (`None` if dynamic `?`).
        offset: Option<i64>,
    },
    /// Affine map layout (`affine_map<(d0, d1) -> (d0 * 128 + d1)>`).
    AffineMap(AffineMapExpr),
    /// TPU Mosaic tiled layout (`#tpu.tiled<(8, 128), ...>`).
    Tiled {
        /// Tile dimensions (e.g., `[8, 128]`).
        tile_dims: Vec<i64>,
    },
}

/// Optional encoding attribute attached to a [`RankedTensorType`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TensorEncodingAttr {
    /// Bounded dynamic dimension sizes (`#stablehlo.bounds<16, ?>`).
    Bounds(Vec<Option<i64>>),
    /// Shardy tensor sharding annotation (`#sdy.sharding<...>`).
    SdySharding(SdyTensorShardingAttr),
    /// Raw or custom dialect encoding string.
    Custom(String),
}

/// Ranked tensor type (`tensor<d0xd1xElementType, encoding>`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RankedTensorType {
    /// Per-axis dimension extents (`Static`, `Dynamic`, or `Bounded`).
    pub dims: Vec<DimensionSize>,
    /// Scalar element type.
    pub element_type: ElementType,
    /// Optional tensor encoding attribute (bounds, sharding, etc.).
    pub encoding: Option<TensorEncodingAttr>,
    /// Optional physical layout (when parsed from XLA HLO `f32[8,128]{1,0:T(8,128)}`).
    pub layout: Option<MemoryLayout>,
}

impl RankedTensorType {
    /// Converts this [`RankedTensorType`] into a runtime [`Shape`].
    #[must_use]
    pub fn to_shape(&self) -> Shape {
        let dims: Vec<i64> = self.dims.iter().map(|d| d.concrete_extent()).collect();
        let mut dynamic_dims: Vec<bool> = self.dims.iter().map(|d| d.is_dynamic()).collect();
        if let Some(TensorEncodingAttr::Bounds(bounds)) = &self.encoding {
            for (slot, b) in dynamic_dims.iter_mut().zip(bounds.iter()) {
                *slot = *slot || b.is_some();
            }
        }
        let layout = self.layout.clone().unwrap_or_else(|| {
            MemoryLayout::default_tpu_tiled_for_type(dims.len(), self.element_type)
        });
        Shape {
            element_type: self.element_type,
            dims,
            dynamic_dims,
            layout,
        }
    }
}

/// MLIR `memref<...>` buffer type used in `tpu` Mosaic and `memref` dialects.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemRefType {
    /// Per-axis dimension extents.
    pub dims: Vec<DimensionSize>,
    /// Scalar element type.
    pub element_type: ElementType,
    /// Optional strided, affine, or tiled layout attribute.
    pub layout: Option<MemRefLayoutAttr>,
    /// Optional target TPU memory space (`Vmem`, `Smem`, `Hbm`, `Cmem`, `SemaphoreMem`).
    pub memory_space: Option<TpuMemorySpace>,
}

impl MemRefType {
    /// Converts this [`MemRefType`] into a runtime [`Shape`].
    #[must_use]
    pub fn to_shape(&self) -> Shape {
        let dims: Vec<i64> = self.dims.iter().map(|d| d.concrete_extent()).collect();
        let dynamic_dims: Vec<bool> = self.dims.iter().map(|d| d.is_dynamic()).collect();
        Shape {
            element_type: self.element_type,
            layout: MemoryLayout::default_tpu_tiled(dims.len()),
            dims,
            dynamic_dims,
        }
    }
}

/// MLIR hardware `vector<...>` register type used in `tpu` Mosaic and `vector` dialects.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VectorType {
    /// Per-axis vector lane extents.
    pub dims: Vec<DimensionSize>,
    /// Flags indicating which dimensions are scalable (`[8]x128`).
    pub scalable_dims: Vec<bool>,
    /// Scalar element type.
    pub element_type: ElementType,
}

impl VectorType {
    /// Converts this [`VectorType`] into a runtime [`Shape`].
    #[must_use]
    pub fn to_shape(&self) -> Shape {
        let dims: Vec<i64> = self.dims.iter().map(|d| d.concrete_extent()).collect();
        let dynamic_dims: Vec<bool> = self.dims.iter().map(|d| d.is_dynamic()).collect();
        Shape {
            element_type: self.element_type,
            layout: MemoryLayout::default_tpu_tiled(dims.len()),
            dims,
            dynamic_dims,
        }
    }
}

/// Uniform affine quantized element type (`!quant.uniform<StorageType:ExpressedType, scale:zero_point>`).
#[derive(Debug, Clone, PartialEq)]
pub struct QuantizedElementType {
    /// Underlying integer storage type (e.g., `S8`, `U8`, `S4`).
    pub storage_type: ElementType,
    /// Expressed floating-point type (e.g., `F32`, `Bf16`).
    pub expressed_type: ElementType,
    /// Per-tensor or per-channel quantization scales.
    pub scales: Vec<f64>,
    /// Per-tensor or per-channel quantization zero points.
    pub zero_points: Vec<i64>,
    /// Optional quantized axis index for per-channel quantization.
    pub quantized_dimension: Option<usize>,
}

impl Eq for QuantizedElementType {}

/// Function or operation type signature `(inputs...) -> (outputs...)`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct AstFunctionType {
    /// Ordered input parameter or operand types.
    pub inputs: Vec<MlirType>,
    /// Ordered output result types.
    pub results: Vec<MlirType>,
}

/// Complete strongly-typed MLIR and XLA HLO type hierarchy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MlirType {
    /// Ranked tensor (`tensor<4x8xf32>`).
    RankedTensor(RankedTensorType),
    /// Unranked tensor (`tensor<*xf32>`).
    UnrankedTensor(ElementType),
    /// Memory reference buffer (`memref<8x128xbf16, #tpu.memory_space<vmem>>`).
    MemRef(MemRefType),
    /// Hardware vector register (`vector<8x128xf32>`).
    Vector(VectorType),
    /// Heterogeneous tuple of types (`tuple<tensor<4xf32>, tensor<4xs32>>`).
    Tuple(Vec<Self>),
    /// Ordering token (`!stablehlo.token`, `!mhlo.token`, HLO `token[]`).
    Token,
    /// Uniform quantized element or tensor type (`!quant.uniform<...>`).
    Quantized(QuantizedElementType),
    /// TPU Mosaic hardware semaphore (`!tpu.semaphore` or `!tpu.dma_semaphore`).
    Semaphore(TpuSemaphoreKind),
    /// Bare scalar or index type (`i32`, `f32`, `index`, `i1`).
    Scalar(ElementType),
    /// Functional mapping type (`(T1, T2) -> R1`).
    Function(AstFunctionType),
}

impl MlirType {
    /// Extracts the primary [`ElementType`] of this [`MlirType`].
    #[must_use]
    pub fn element_type(&self) -> ElementType {
        match self {
            Self::RankedTensor(rt) => rt.element_type,
            Self::UnrankedTensor(et) | Self::Scalar(et) => *et,
            Self::MemRef(mr) => mr.element_type,
            Self::Vector(vt) => vt.element_type,
            Self::Quantized(qt) => qt.storage_type,
            Self::Tuple(elems) => elems.first().map_or(ElementType::F32, Self::element_type),
            Self::Token | Self::Semaphore(_) => ElementType::U32,
            Self::Function(ft) => ft
                .results
                .iter()
                .chain(&ft.inputs)
                .next()
                .map_or(ElementType::F32, Self::element_type),
        }
    }

    /// Converts this [`MlirType`] into a runtime [`Shape`] if applicable.
    #[must_use]
    pub fn to_shape(&self) -> Option<Shape> {
        match self {
            Self::RankedTensor(rt) => Some(rt.to_shape()),
            Self::UnrankedTensor(et) | Self::Scalar(et) => Some(Shape {
                element_type: *et,
                dims: vec![1],
                dynamic_dims: vec![false],
                layout: MemoryLayout::default_tpu_tiled(1),
            }),
            Self::MemRef(mr) => Some(mr.to_shape()),
            Self::Vector(vt) => Some(vt.to_shape()),
            Self::Quantized(qt) => Some(Shape {
                element_type: qt.storage_type,
                dims: vec![1],
                dynamic_dims: vec![false],
                layout: MemoryLayout::default_tpu_tiled(1),
            }),
            Self::Token | Self::Semaphore(_) => Some(Shape {
                element_type: ElementType::U32,
                dims: vec![1],
                dynamic_dims: vec![false],
                layout: MemoryLayout::default_tpu_tiled(1),
            }),
            Self::Tuple(items) => items.first().and_then(Self::to_shape),
            Self::Function(ft) => ft
                .results
                .iter()
                .chain(&ft.inputs)
                .next()
                .and_then(Self::to_shape),
        }
    }

    /// Flattens a [`Self::Tuple`] into its leaf [`Shape`]s, or returns a single-element vector for non-tuples.
    #[must_use]
    pub fn flatten_shapes(&self) -> Vec<Shape> {
        match self {
            Self::Tuple(items) => items.iter().flat_map(Self::flatten_shapes).collect(),
            other => other.to_shape().into_iter().collect(),
        }
    }
}

/// Comparison direction predicate (`EQ`, `NE`, `GE`, `GT`, `LE`, `LT`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComparisonDirection {
    /// Equal (`EQ`).
    Eq,
    /// Not equal (`NE`).
    Ne,
    /// Greater than or equal (`GE`).
    Ge,
    /// Greater than (`GT`).
    Gt,
    /// Less than or equal (`LE`).
    Le,
    /// Less than (`LT`).
    Lt,
}

impl ComparisonDirection {
    /// Parses a comparison direction identifier (`"EQ"`, `"NE"`, `"GE"`, `"GT"`, `"LE"`, `"LT"`).
    ///
    /// # Arguments
    ///
    /// * `raw` - Direction string.
    #[must_use]
    pub fn from_ident(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_uppercase().as_str() {
            "EQ" => Some(Self::Eq),
            "NE" => Some(Self::Ne),
            "GE" => Some(Self::Ge),
            "GT" => Some(Self::Gt),
            "LE" => Some(Self::Le),
            "LT" => Some(Self::Lt),
            _ => None,
        }
    }

    /// Returns the canonical uppercase string representation (`"EQ"`, `"LT"`, etc.).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Eq => "EQ",
            Self::Ne => "NE",
            Self::Ge => "GE",
            Self::Gt => "GT",
            Self::Le => "LE",
            Self::Lt => "LT",
        }
    }
}

/// Comparison semantics category (`FLOAT`, `TOTALORDER`, `SIGNED`, `UNSIGNED`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComparisonType {
    /// IEEE-754 floating-point comparison (`FLOAT`).
    Float,
    /// IEEE-754 totalOrder comparison (`TOTALORDER`).
    TotalOrder,
    /// Two's-complement signed integer comparison (`SIGNED`).
    Signed,
    /// Unsigned integer comparison (`UNSIGNED`).
    Unsigned,
}

impl ComparisonType {
    /// Parses a comparison type identifier (`"FLOAT"`, `"TOTALORDER"`, `"SIGNED"`, `"UNSIGNED"`).
    ///
    /// # Arguments
    ///
    /// * `raw` - Comparison type string.
    #[must_use]
    pub fn from_ident(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_uppercase().as_str() {
            "FLOAT" => Some(Self::Float),
            "TOTALORDER" => Some(Self::TotalOrder),
            "SIGNED" => Some(Self::Signed),
            "UNSIGNED" => Some(Self::Unsigned),
            _ => None,
        }
    }
}

/// MXU systolic array operand precision level (`DEFAULT`, `HIGH`, `HIGHEST`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrecisionLevel {
    /// Default (`bf16` pass on TPU MXU).
    Default,
    /// High (`3x bf16` pass on TPU MXU).
    High,
    /// Highest (`6x bf16` / `f32` accumulation pass on TPU MXU).
    Highest,
}

impl PrecisionLevel {
    /// Parses a single case-insensitive precision token (`"DEFAULT"`, `"HIGH"`, `"HIGHEST"`).
    ///
    /// # Arguments
    ///
    /// * `token` - Candidate precision identifier string.
    #[must_use]
    pub fn from_ident(token: &str) -> Option<Self> {
        match token.trim().to_ascii_uppercase().as_str() {
            "DEFAULT" => Some(Self::Default),
            "HIGH" => Some(Self::High),
            "HIGHEST" => Some(Self::Highest),
            _ => None,
        }
    }

    /// Converts this [`PrecisionLevel`] into its `OpenXLA` `PrecisionConfig::Precision` integer (`0..=2`).
    #[must_use]
    pub const fn to_xla_proto_i32(self) -> i32 {
        match self {
            Self::Default => 0,
            Self::High => 1,
            Self::Highest => 2,
        }
    }

    /// Resolves a slice of operand [`PrecisionLevel`]s and operand [`ElementType`] into [`crate::types::PrecisionMode`].
    ///
    /// # Arguments
    ///
    /// * `levels` - Parsed per-operand [`PrecisionLevel`] list (empty defaults to [`crate::types::PrecisionMode::DefaultBf16`]).
    /// * `elem_type` - Input operand [`ElementType`] (`F64` / `C128` promotes to [`crate::types::PrecisionMode::ExactF64`]).
    #[must_use]
    pub fn to_precision_mode(
        levels: &[Self],
        elem_type: ElementType,
    ) -> crate::types::PrecisionMode {
        if matches!(elem_type, ElementType::F64 | ElementType::C128) {
            return crate::types::PrecisionMode::ExactF64;
        }
        if levels.contains(&Self::Highest) {
            crate::types::PrecisionMode::HighestF32
        } else if levels.contains(&Self::High) {
            crate::types::PrecisionMode::HighBf16ThreePass
        } else {
            crate::types::PrecisionMode::DefaultBf16
        }
    }
}

/// Fast Fourier Transform operation kind (`FFT`, `IFFT`, `RFFT`, `IRFFT`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FftKind {
    /// Forward complex-to-complex FFT (`FFT`).
    Fft,
    /// Inverse complex-to-complex FFT (`IFFT`).
    Ifft,
    /// Real-to-complex forward FFT (`RFFT`).
    Rfft,
    /// Complex-to-real inverse FFT (`IRFFT`).
    Irfft,
}

/// Pseudo-random number generator algorithm (`DEFAULT`, `THREE_FRY`, `PHILOX`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RngAlgorithmKind {
    /// Backend default PRNG (`DEFAULT`).
    Default,
    /// Counter-based `ThreeFry` PRNG (`THREE_FRY`).
    ThreeFry,
    /// Counter-based Philox PRNG (`PHILOX`).
    Philox,
}

/// Triangular solve matrix transpose mode (`NO_TRANSPOSE`, `TRANSPOSE`, `ADJOINT`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransposeMode {
    /// Do not transpose (`NO_TRANSPOSE`).
    NoTranspose,
    /// Transpose matrix (`TRANSPOSE`).
    Transpose,
    /// Conjugate transpose matrix (`ADJOINT`).
    Adjoint,
}

/// Contraction and batching dimensions for `stablehlo.dot_general` (`#stablehlo.dot<...>`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DotDimensionNumbersAttr {
    /// Left-hand side batching axes.
    pub lhs_batching_dimensions: Vec<usize>,
    /// Right-hand side batching axes.
    pub rhs_batching_dimensions: Vec<usize>,
    /// Left-hand side contracting axes.
    pub lhs_contracting_dimensions: Vec<usize>,
    /// Right-hand side contracting axes.
    pub rhs_contracting_dimensions: Vec<usize>,
}

/// Spatial dimension numbers for `stablehlo.convolution` (`[b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f]`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ConvDimensionNumbersAttr {
    /// Input batch axis index.
    pub input_batch_dimension: usize,
    /// Input feature axis index.
    pub input_feature_dimension: usize,
    /// Input spatial axis indices.
    pub input_spatial_dimensions: Vec<usize>,
    /// Kernel input feature axis index.
    pub kernel_input_feature_dimension: usize,
    /// Kernel output feature axis index.
    pub kernel_output_feature_dimension: usize,
    /// Kernel spatial axis indices.
    pub kernel_spatial_dimensions: Vec<usize>,
    /// Output batch axis index.
    pub output_batch_dimension: usize,
    /// Output feature axis index.
    pub output_feature_dimension: usize,
    /// Output spatial axis indices.
    pub output_spatial_dimensions: Vec<usize>,
}

/// Dimension numbers for `stablehlo.gather` (`#stablehlo.gather<...>`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct GatherDimensionNumbersAttr {
    /// Axes in the output tensor that correspond to slice dimensions.
    pub offset_dims: Vec<usize>,
    /// Axes in the operand tensor that are collapsed out of the slice.
    pub collapsed_slice_dims: Vec<usize>,
    /// Batching axes in the operand tensor.
    pub operand_batching_dims: Vec<usize>,
    /// Batching axes in the `start_indices` tensor.
    pub start_indices_batching_dims: Vec<usize>,
    /// Map from index vector component to operand axis.
    pub start_index_map: Vec<usize>,
    /// Axis of `start_indices` containing the coordinate vector.
    pub index_vector_dim: usize,
}

/// Dimension numbers for `stablehlo.scatter` (`#stablehlo.scatter<...>`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ScatterDimensionNumbersAttr {
    /// Axes in the `updates` tensor that correspond to window dimensions.
    pub update_window_dims: Vec<usize>,
    /// Axes in the operand tensor where scalar updates are inserted.
    pub inserted_window_dims: Vec<usize>,
    /// Batching axes in the operand tensor.
    pub input_batching_dims: Vec<usize>,
    /// Batching axes in the `scatter_indices` tensor.
    pub scatter_indices_batching_dims: Vec<usize>,
    /// Map from scatter index vector component to operand axis.
    pub scatter_dims_to_operand_dims: Vec<usize>,
    /// Axis of `scatter_indices` containing the coordinate vector.
    pub index_vector_dim: usize,
}

/// Dense multi-dimensional literal payload (`dense<...>`).
#[derive(Debug, Clone, PartialEq)]
pub struct DenseElementsAttr {
    /// Flattened `f64` scalar values (complex numbers stored as interleaved `[re, im]`).
    pub values_f64: Vec<f64>,
    /// Optional raw hex-decoded byte payload (`dense<"0x...">`).
    pub raw_bytes: Option<Vec<u8>>,
    /// Whether the literal was written as a single scalar splat (`dense<2.5>`).
    pub is_splat: bool,
    /// Optional tensor type attached to the dense attribute.
    pub tensor_type: Option<RankedTensorType>,
}

impl Eq for DenseElementsAttr {}

/// Shardy (`sdy`), Mosaic TPU dialect, `AffineMapExpr`, `MlirLocation`, and `MlirAttribute` AST nodes.
///
mod sdy_mosaic_attrs;
pub use self::sdy_mosaic_attrs::*;

/// Unit tests for MLIR/StableHLO AST types, Shardy mesh axes, and attribute displays.
///
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
