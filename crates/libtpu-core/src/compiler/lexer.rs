//! MLIR/HLO lexer re-exported from [`libtpu_compiler::lexer`] plus HLO/Mosaic module parsers.
#![allow(unused_imports)]

use super::CompiledProgram;
use super::opcode::{InstructionAttrs, TpuInstructionBundle, TpuOpCode};
use crate::error::{LibTpuError, LibTpuResult};
use crate::proto::HloModuleProto;
use crate::types::{ElementType, MemoryLayout, Shape};
use winnow::Parser;
use winnow::ascii::{digit1, multispace0};
use winnow::combinator::{alt, delimited, opt, preceded, repeat};
use winnow::error::ContextError;
use winnow::token::{any, take_till, take_while};

pub use libtpu_compiler::lexer::*;

/// `HloParser`, `ParsedHloModule`, `MosaicTargetMetadata`, and shape/list attribute parsers.
///
mod parsed_hlo_mosaic;
pub use self::parsed_hlo_mosaic::*;
/// `CompiledProgram` textual HLO/MLIR instruction attribute and lowered-module extractors.
///
mod compiled_program_attrs;
#[allow(clippy::wildcard_imports, unused_imports)]
use self::compiled_program_attrs::*;

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    #[allow(clippy::wildcard_imports)]
    use super::*;

    #[test]
    fn test_large_non_hex_mosaic_header_scan() {
        let large_non_hex_head = " ".repeat(PARALLEL_HEX_DECODE_MIN_BYTES + 32);
        let meta = CompiledProgram::parse_mosaic_metadata(&large_non_hex_head);
        assert!(!meta.has_mosaic_ops);
    }
}
