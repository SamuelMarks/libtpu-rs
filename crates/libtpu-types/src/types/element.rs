//! Tensor element data types (`PJRT_Buffer_Type`) and low-precision scalar codecs.
//!
//! Defines [`ElementType`] (`Pred`, `S2`..`S64`, `U2`..`U64`, `F16`, `Bf16`, `F32`, `F64`,
//! `F8E5M2`, `F8E4M3FN`, `F4E2M1FN`, `C64`, `C128`, `Token`, `Tuple`) along with bit/byte
//! sizing and hardware-accurate conversion, packing, and unpacking routines.

use crate::error::{LibTpuError, LibTpuResult};
use derive_more::Display;
use num_enum::{IntoPrimitive, TryFromPrimitive};

/// OCP Microscaling (`MX` v1.0) & `TPU7x` (`Ironwood`) block-scaled `FP4`/`MXFP8` codecs.
///
mod ironwood_mx_scale;
/// Bulk little-endian `f64`, `i64`, `i128`, and complex tensor pack/unpack codecs.
///
mod primitive_codecs;
/// Low-precision `BF16`, `F16`, `FP8`, `MXFP4`, stochastic rounding, and sub-byte codecs.
///
mod subbyte_fp8_fp4;

pub use self::ironwood_mx_scale::*;

/// IEEE 754 16-bit half-precision floating-point scalar type (`f16`) re-exported from `half`.
pub type F16Scalar = half::f16;

/// 16-bit Brain Floating-Point scalar type (`bf16`) re-exported from `half`.
pub type Bf16Scalar = half::bf16;

/// Tensor element data type matching `PJRT_Buffer_Type`.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Display, TryFromPrimitive, IntoPrimitive)]
pub enum ElementType {
    /// Invalid or unspecified element type (`0`).
    #[display("INVALID")]
    Invalid = 0,
    /// Boolean predicate (`1`).
    #[display("PRED")]
    Pred = 1,
    /// 8-bit signed integer (`2`).
    #[display("S8")]
    S8 = 2,
    /// 16-bit signed integer (`3`).
    #[display("S16")]
    S16 = 3,
    /// 32-bit signed integer (`4`).
    #[display("S32")]
    S32 = 4,
    /// 64-bit signed integer (`5`).
    #[display("S64")]
    S64 = 5,
    /// 8-bit unsigned integer (`6`).
    #[display("U8")]
    U8 = 6,
    /// 16-bit unsigned integer (`7`).
    #[display("U16")]
    U16 = 7,
    /// 32-bit unsigned integer (`8`).
    #[display("U32")]
    U32 = 8,
    /// 64-bit unsigned integer (`9`).
    #[display("U64")]
    U64 = 9,
    /// IEEE 16-bit floating-point (`10`).
    #[display("F16")]
    F16 = 10,
    /// IEEE 32-bit floating-point (`11`).
    #[display("F32")]
    F32 = 11,
    /// IEEE 64-bit floating-point (`12`).
    #[display("F64")]
    F64 = 12,
    /// Brain floating-point 16-bit (`13`).
    #[display("BF16")]
    Bf16 = 13,
    /// 64-bit complex floating-point (`14`).
    #[display("C64")]
    C64 = 14,
    /// 128-bit complex floating-point (`15`).
    #[display("C128")]
    C128 = 15,
    /// 8-bit floating-point E5M2 (`16`).
    #[display("F8E5M2")]
    F8E5M2 = 16,
    /// 8-bit floating-point E4M3FN (`17`).
    #[display("F8E4M3FN")]
    F8E4M3Fn = 17,
    /// 8-bit floating-point E4M3B11FNUZ (`18`).
    #[display("F8E4M3B11FNUZ")]
    F8E4M3B11Fnuz = 18,
    /// 8-bit floating-point E5M2FNUZ (`19`).
    #[display("F8E5M2FNUZ")]
    F8E5M2Fnuz = 19,
    /// 8-bit floating-point E4M3FNUZ (`20`).
    #[display("F8E4M3FNUZ")]
    F8E4M3Fnuz = 20,
    /// 4-bit signed integer (`21`).
    #[display("S4")]
    S4 = 21,
    /// 4-bit unsigned integer (`22`).
    #[display("U4")]
    U4 = 22,
    /// XLA ordering token (`23`).
    #[display("TOKEN")]
    Token = 23,
    /// 2-bit signed integer (`24`).
    #[display("S2")]
    S2 = 24,
    /// 2-bit unsigned integer (`25`).
    #[display("U2")]
    U2 = 25,
    /// 4-bit floating-point E2M1FN (`26`).
    #[display("F4E2M1FN")]
    F4E2M1Fn = 26,
    /// 8-bit block scaling exponent E8M0FNU (`27`).
    #[display("F8E8M0FNU")]
    F8E8M0Fnu = 27,
    /// XLA tuple composite type (`28`).
    #[display("TUPLE")]
    Tuple = 28,
}

impl ElementType {
    /// Converts a raw `PJRT_Buffer_Type` integer into an [`ElementType`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw integer code from C FFI.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::UnsupportedElementType`] if `raw` is outside `0..=28`.
    pub const fn from_raw(raw: i32) -> LibTpuResult<Self> {
        match raw {
            0 => Ok(Self::Invalid),
            1 => Ok(Self::Pred),
            2 => Ok(Self::S8),
            3 => Ok(Self::S16),
            4 => Ok(Self::S32),
            5 => Ok(Self::S64),
            6 => Ok(Self::U8),
            7 => Ok(Self::U16),
            8 => Ok(Self::U32),
            9 => Ok(Self::U64),
            10 => Ok(Self::F16),
            11 => Ok(Self::F32),
            12 => Ok(Self::F64),
            13 => Ok(Self::Bf16),
            14 => Ok(Self::C64),
            15 => Ok(Self::C128),
            16 => Ok(Self::F8E5M2),
            17 => Ok(Self::F8E4M3Fn),
            18 => Ok(Self::F8E4M3B11Fnuz),
            19 => Ok(Self::F8E5M2Fnuz),
            20 => Ok(Self::F8E4M3Fnuz),
            21 => Ok(Self::S4),
            22 => Ok(Self::U4),
            23 => Ok(Self::Token),
            24 => Ok(Self::S2),
            25 => Ok(Self::U2),
            26 => Ok(Self::F4E2M1Fn),
            27 => Ok(Self::F8E8M0Fnu),
            28 => Ok(Self::Tuple),
            _ => Err(LibTpuError::UnsupportedElementType { raw_type: raw }),
        }
    }

    /// Returns the raw integer code matching `PJRT_Buffer_Type`.
    #[must_use]
    pub const fn as_raw(self) -> i32 {
        self as i32
    }

    /// Returns the `OpenXLA` `xla_data.proto` `proto::PrimitiveType` discriminant
    /// corresponding to this [`ElementType`].
    #[must_use]
    pub const fn to_xla_primitive_type(self) -> i32 {
        use libtpu_proto_s4::xla::PrimitiveType;
        match self {
            Self::Invalid => PrimitiveType::Invalid as i32,
            Self::Pred => PrimitiveType::Pred as i32,
            Self::S8 => PrimitiveType::S8 as i32,
            Self::S16 => PrimitiveType::S16 as i32,
            Self::S32 => PrimitiveType::S32 as i32,
            Self::S64 => PrimitiveType::S64 as i32,
            Self::U8 => PrimitiveType::U8 as i32,
            Self::U16 => PrimitiveType::U16 as i32,
            Self::U32 => PrimitiveType::U32 as i32,
            Self::U64 => PrimitiveType::U64 as i32,
            Self::F16 => PrimitiveType::F16 as i32,
            Self::F32 => PrimitiveType::F32 as i32,
            Self::F64 => PrimitiveType::F64 as i32,
            Self::Bf16 => PrimitiveType::Bf16 as i32,
            Self::C64 => PrimitiveType::C64 as i32,
            Self::C128 => PrimitiveType::C128 as i32,
            Self::F8E5M2 => PrimitiveType::F8e5m2 as i32,
            Self::F8E4M3Fn => PrimitiveType::F8e4m3fn as i32,
            Self::F8E4M3B11Fnuz => PrimitiveType::F8e4m3b11fnuz as i32,
            Self::F8E5M2Fnuz => PrimitiveType::F8e5m2fnuz as i32,
            Self::F8E4M3Fnuz => PrimitiveType::F8e4m3fnuz as i32,
            Self::S4 => PrimitiveType::S4 as i32,
            Self::U4 => PrimitiveType::U4 as i32,
            Self::Token => PrimitiveType::Token as i32,
            Self::S2 => PrimitiveType::S2 as i32,
            Self::U2 => PrimitiveType::U2 as i32,
            Self::F4E2M1Fn => PrimitiveType::F4e2m1fn as i32,
            Self::F8E8M0Fnu => PrimitiveType::F8e8m0fnu as i32,
            Self::Tuple => PrimitiveType::Tuple as i32,
        }
    }

    /// Returns the size in bits of a single element of this type.
    #[must_use]
    pub const fn bit_size(self) -> usize {
        match self {
            Self::Invalid | Self::Token | Self::Tuple => 0,
            Self::S2 | Self::U2 => 2,
            Self::S4 | Self::U4 | Self::F4E2M1Fn => 4,
            Self::Pred
            | Self::S8
            | Self::U8
            | Self::F8E5M2
            | Self::F8E4M3Fn
            | Self::F8E4M3B11Fnuz
            | Self::F8E5M2Fnuz
            | Self::F8E4M3Fnuz
            | Self::F8E8M0Fnu => 8,
            Self::S16 | Self::U16 | Self::F16 | Self::Bf16 => 16,
            Self::S32 | Self::U32 | Self::F32 => 32,
            Self::S64 | Self::U64 | Self::F64 | Self::C64 => 64,
            Self::C128 => 128,
        }
    }

    /// Returns the size in bytes of a single element (rounded up to at least 1 byte for non-empty types).
    #[must_use]
    pub const fn byte_size(self) -> usize {
        self.bit_size().div_ceil(8)
    }
}

/// Unit tests for `ElementType` codecs and `Ironwood` microscaling.
#[cfg(test)]
#[allow(
    clippy::cognitive_complexity,
    clippy::too_many_lines,
    clippy::float_cmp
)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
