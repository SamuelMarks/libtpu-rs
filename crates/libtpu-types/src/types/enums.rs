//! Runtime, PJRT, DMA, collective, routing, compilation, and memory space enumerations.
//!
//! Defines strongly-typed enumerations for host commands ([`HostCommandOpcode`]), DMA directions
//! ([`DmaDirection`]), tiling specs ([`TilingKind`]), collective reductions and operations
//! ([`CollectiveReductionOp`], [`CollectiveOpKind`]), ICI routing ([`RoutingStrategy`]),
//! Megascale transports ([`MegascaleTransportType`]), compilation stages ([`CompilationPhase`]),
//! PJRT extensions/values/semantics ([`PjrtExtensionType`], [`PjrtValueType`], [`HostBufferSemantics`]),
//! lifecycle states ([`BufferState`], [`ExecutableState`], [`ProfilerState`], [`EmbeddingEnginePhase`]),
//! and device memory spaces ([`MemoryKind`]).

/// Host command, DMA, tiling, collective, routing, and PJRT lifecycle enumerations.
///
mod dma_layout;
/// `SwiGLU`, exported symbol categories, collective overlap, and optimizer enumerations.
///
mod generation_caps;
/// Memory space colors, scalar ALU/coordination opcodes, precision/fusion, and debug events.
///
mod pjrt_abi;

pub use self::dma_layout::*;
pub use self::generation_caps::*;
pub use self::pjrt_abi::*;

/// Unit tests for runtime and compiler enumerations.
///
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[allow(clippy::cognitive_complexity, clippy::too_many_lines)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
