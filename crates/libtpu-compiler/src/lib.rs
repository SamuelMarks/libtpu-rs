//! Foundational Cloud TPU MLIR/`StableHLO`/HLO compiler AST, lexer, opcodes, and transform registry (`libtpu-compiler`).

#![cfg_attr(all(test, coverage_nightly), feature(coverage_attribute))]

/// Unified error types re-exported from `libtpu-types` and `libtpu-proto`.
pub mod error {
    pub use libtpu_proto::LibTpuErrorStatusProtoExt;
    pub use libtpu_types::error::*;
}
/// Foundational HAL utilities re-exported from `libtpu-hal`.
pub mod hal {
    pub use libtpu_hal::*;
}
/// Compiled protobuf schemas re-exported from `libtpu-proto`.
pub mod proto {
    pub use libtpu_proto::*;
}
/// Foundational hardware domain types re-exported from `libtpu-types`.
pub mod types {
    pub use libtpu_types::types::*;
}

/// Strongly-typed MLIR/`StableHLO`/XLA HLO Abstract Syntax Tree (`AST`) and zero-copy tensor slabs.
///
pub mod ast;
/// `winnow`-backed MLIR and XLA HLO token scanner and parallel hex-blob decoder.
///
pub mod lexer;
/// TPU VLIW instruction opcode catalog and strongly-typed instruction attributes.
///
pub mod opcode;
/// Deterministic pre/post-optimization XLA IR transform hook registry.
///
pub mod transform_registry;

pub use self::ast::*;
pub use self::lexer::{HloLexer, HloToken, SpannedToken, TokenSpan};
pub use self::opcode::*;
pub use self::transform_registry::*;
