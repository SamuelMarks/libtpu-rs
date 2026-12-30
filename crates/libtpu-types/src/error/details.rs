//! External crate error wrappers and domain-partitioned boxed `*Detail` payload structs.

use super::LibTpuError;
use derive_more::{Display, Error, From};

/// Compiler, MLIR, HLO, LLO, ISA, and `SparseCore` boxed diagnostic payloads.
///
pub mod compiler_details;
/// Distributed ICI, MegaScale, OCS, PTP, PJRT, checkpoint, and ELF boxed diagnostic payloads.
///
pub mod distributed_pjrt_details;
/// Hardware Abstraction Layer, VFIO/Gasket, PCIe, BAR2, DMA, and PMU boxed diagnostic payloads.
///
pub mod hal_details;
/// Post-`v0.0.54` bare-metal graduation, multi-rack optical OCS, `TPU7x`, and zero-copy host payloads.
///
pub mod post_v054_details;
/// Strict physical-silicon availability, `dot_general` contract, and 6-proof anti-emulation payloads.
///
pub mod provenance_audit_details;
/// `libtpu==0.0.55` (`PJRT_Api` `v0.120`) `StridedGatherProto`, Mosaic dialect version, and linker fixup payloads.
///
pub mod v055_details;
/// SR-IOV VF `FirmwareQueue`, `ContinuationQueue`, and `v4` BAR2 `UHI` physical silicon diagnostic payloads.
///
pub mod vf_continuation_details;
/// `WebGPU`, `WGSL` shader lowering, in-WGSL VLIW VM trap, and `WebAssembly` runtime diagnostic payloads.
///
pub mod web_wgsl_details;

pub use compiler_details::*;
pub use distributed_pjrt_details::*;
pub use hal_details::*;
pub use post_v054_details::*;
pub use provenance_audit_details::*;
pub use v055_details::*;
pub use vf_continuation_details::*;
pub use web_wgsl_details::*;

/// Wrapper struct for `std::str::Utf8Error` UTF-8 validation errors to enable `From` conversion into [`LibTpuError`].
#[derive(Debug, Clone, PartialEq, Eq, Display, Error, From)]
#[display("UTF-8 conversion failed: {_0}")]
pub struct Utf8ErrorWrapper(#[error(not(source))] pub std::str::Utf8Error);

/// Wrapper struct for `prost` protobuf wire decode errors to enable `From` conversion into [`LibTpuError`].
#[derive(Debug, Clone, PartialEq, Eq, Display, Error, From)]
#[display("Prost decode error: {_0}")]
pub struct ProstDecodeErrorWrapper(#[error(not(source))] pub prost::DecodeError);

/// Wrapper struct for `prost` protobuf wire encode errors to enable `From` conversion into [`LibTpuError`].
#[derive(Debug, Clone, PartialEq, Eq, Display, Error, From)]
#[display("Prost encode error: {_0}")]
pub struct ProstEncodeErrorWrapper(#[error(not(source))] pub prost::EncodeError);

/// Wrapper struct for `prost_reflect::DescriptorError` reflection errors to enable `From` conversion into [`LibTpuError`].
#[derive(Debug, Clone, PartialEq, Eq, Display, Error)]
#[display("Prost reflect descriptor error: {_0}")]
pub struct ProstReflectErrorWrapper(#[error(not(source))] pub String);

impl From<prost_reflect::DescriptorError> for ProstReflectErrorWrapper {
    fn from(err: prost_reflect::DescriptorError) -> Self {
        Self(err.to_string())
    }
}

/// Wrapper struct for `goblin` binary object parsing errors to enable `From` conversion into [`LibTpuError`].
#[derive(Debug, Clone, PartialEq, Eq, Display, Error)]
#[display("Goblin binary parse error: {_0}")]
pub struct GoblinErrorWrapper(#[error(not(source))] pub String);

impl From<goblin::error::Error> for GoblinErrorWrapper {
    fn from(err: goblin::error::Error) -> Self {
        Self(err.to_string())
    }
}

/// Wrapper struct for `lexopt` CLI flag parsing errors to enable `From` conversion into [`LibTpuError`].
#[derive(Debug, Clone, PartialEq, Eq, Display, Error)]
#[display("CLI flag parse error: {_0}")]
pub struct LexoptErrorWrapper(#[error(not(source))] pub String);

impl From<lexopt::Error> for LexoptErrorWrapper {
    fn from(err: lexopt::Error) -> Self {
        Self(err.to_string())
    }
}

/// Wrapper struct for `object::read::Error` binary parsing errors to enable `From` conversion into [`LibTpuError`].
#[derive(Debug, Clone, PartialEq, Eq, Display, Error)]
#[display("Object binary parse error: {_0}")]
pub struct ObjectErrorWrapper(#[error(not(source))] pub String);

impl From<object::read::Error> for ObjectErrorWrapper {
    fn from(err: object::read::Error) -> Self {
        Self(err.to_string())
    }
}

/// Wrapper struct for `gimli::Error` DWARF `.eh_frame` parsing errors to enable `From` conversion into [`LibTpuError`].
#[derive(Debug, Clone, PartialEq, Eq, Display, Error, From)]
#[display("Gimli DWARF parse error: {_0}")]
pub struct GimliErrorWrapper(#[error(not(source))] pub gimli::Error);

/// Wrapper struct for `cpp_demangle::error::Error` C++ symbol demangling errors to enable `From` conversion into [`LibTpuError`].
#[derive(Debug, Clone, PartialEq, Eq, Display, Error, From)]
#[display("C++ symbol demangle error: {_0}")]
pub struct CppDemangleErrorWrapper(#[error(not(source))] pub cpp_demangle::error::Error);

/// Wrapper struct for `std::io::Error` I/O errors to enable `From` conversion into [`LibTpuError`].
#[derive(Debug, Clone, PartialEq, Eq, Display, Error)]
#[display("I/O error (errno={errno:?}): {message}")]
pub struct IoErrorWrapper {
    /// Optional OS error code (`errno`).
    pub errno: Option<i32>,
    /// Human-readable I/O error message.
    pub message: String,
}

impl From<std::io::Error> for IoErrorWrapper {
    fn from(err: std::io::Error) -> Self {
        Self {
            errno: err.raw_os_error(),
            message: err.to_string(),
        }
    }
}

/// Wrapper struct for `winnow::error::ContextError` combinator parse errors to enable `From` conversion into [`LibTpuError`].
#[derive(Debug, Clone, PartialEq, Eq, Display, Error)]
#[display("Winnow parser error: {_0}")]
pub struct WinnowErrorWrapper(#[error(not(source))] pub String);

impl From<winnow::error::ContextError> for WinnowErrorWrapper {
    fn from(err: winnow::error::ContextError) -> Self {
        Self(err.to_string())
    }
}

/// Wrapper struct for `serde_json::Error` JSON serialization/deserialization errors to enable `From` conversion into [`LibTpuError`].
#[derive(Debug, Clone, PartialEq, Eq, Display, Error)]
#[display("JSON serialization error: {_0}")]
pub struct SerdeJsonErrorWrapper(#[error(not(source))] pub String);

impl From<serde_json::Error> for SerdeJsonErrorWrapper {
    fn from(err: serde_json::Error) -> Self {
        Self(err.to_string())
    }
}

impl From<serde_json::Error> for LibTpuError {
    fn from(err: serde_json::Error) -> Self {
        Self::JsonSerializationFailed(SerdeJsonErrorWrapper::from(err))
    }
}

impl From<winnow::error::ContextError> for LibTpuError {
    fn from(err: winnow::error::ContextError) -> Self {
        Self::WinnowParseFailed(WinnowErrorWrapper::from(err))
    }
}

impl From<prost::DecodeError> for LibTpuError {
    fn from(err: prost::DecodeError) -> Self {
        Self::ProstDecodeFailed(ProstDecodeErrorWrapper::from(err))
    }
}

impl From<prost::EncodeError> for LibTpuError {
    fn from(err: prost::EncodeError) -> Self {
        Self::ProstEncodeFailed(ProstEncodeErrorWrapper::from(err))
    }
}

impl From<prost_reflect::DescriptorError> for LibTpuError {
    fn from(err: prost_reflect::DescriptorError) -> Self {
        Self::ProstReflectDescriptorFailed(ProstReflectErrorWrapper::from(err))
    }
}

impl From<goblin::error::Error> for LibTpuError {
    fn from(err: goblin::error::Error) -> Self {
        Self::GoblinParseFailed(GoblinErrorWrapper::from(err))
    }
}

impl From<lexopt::Error> for LibTpuError {
    fn from(err: lexopt::Error) -> Self {
        Self::LexoptParseFailed(LexoptErrorWrapper::from(err))
    }
}

impl From<object::read::Error> for LibTpuError {
    fn from(err: object::read::Error) -> Self {
        Self::ObjectParseFailed(ObjectErrorWrapper::from(err))
    }
}

impl From<gimli::Error> for LibTpuError {
    fn from(err: gimli::Error) -> Self {
        Self::GimliParseFailed(GimliErrorWrapper::from(err))
    }
}

impl From<cpp_demangle::error::Error> for LibTpuError {
    fn from(err: cpp_demangle::error::Error) -> Self {
        Self::CppDemangleFailed(CppDemangleErrorWrapper::from(err))
    }
}

impl From<std::io::Error> for LibTpuError {
    fn from(err: std::io::Error) -> Self {
        Self::IoFailed(IoErrorWrapper::from(err))
    }
}
