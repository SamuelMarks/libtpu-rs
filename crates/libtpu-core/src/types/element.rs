//! Tensor element data types (`PJRT_Buffer_Type`) and low-precision scalar codecs.
//!
//! Defines [`ElementType`] (`Pred`, `S2`..`S64`, `U2`..`U64`, `F16`, `Bf16`, `F32`, `F64`,
//! `F8E5M2`, `F8E4M3FN`, `F4E2M1FN`, `C64`, `C128`, `Token`, `Tuple`) along with bit/byte
//! sizing and hardware-accurate conversion, packing, and unpacking routines.

use crate::error::{LibTpuError, LibTpuResult};
use derive_more::{Display, From, Into};
use num_enum::{IntoPrimitive, TryFromPrimitive};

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

    /// Returns the `OpenXLA` `xla_data.proto` [`crate::proto::PrimitiveType`] discriminant
    /// corresponding to this [`ElementType`].
    #[must_use]
    pub const fn to_xla_primitive_type(self) -> i32 {
        use crate::proto::PrimitiveType;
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

    /// Converts an IEEE-754 `f32` to 16-bit `bf16` bits using `half::bf16` round-to-nearest-even.
    ///
    /// # Arguments
    ///
    /// * `val` - 32-bit float value.
    #[must_use]
    pub fn f32_to_bf16_bits(val: f32) -> u16 {
        half::bf16::from_f32(val).to_bits()
    }

    /// Converts 16-bit `bf16` bits to an IEEE-754 `f32` using `half::bf16`.
    ///
    /// # Arguments
    ///
    /// * `bits` - 16-bit `bf16` bit pattern.
    #[must_use]
    pub fn bf16_bits_to_f32(bits: u16) -> f32 {
        half::bf16::from_bits(bits).to_f32()
    }

    /// Converts an IEEE-754 `f32` to 16-bit `f16` bits using `half::f16` round-to-nearest-even.
    ///
    /// # Arguments
    ///
    /// * `val` - 32-bit float value.
    #[must_use]
    pub fn f32_to_f16_bits(val: f32) -> u16 {
        half::f16::from_f32(val).to_bits()
    }

    /// Converts 16-bit `f16` bits to an IEEE-754 `f32` using `half::f16`.
    ///
    /// # Arguments
    ///
    /// * `bits` - 16-bit `f16` bit pattern.
    #[must_use]
    pub fn f16_bits_to_f32(bits: u16) -> f32 {
        half::f16::from_bits(bits).to_f32()
    }

    /// Converts an IEEE-754 `f32` to 8-bit `F8E4M3FN` bits using `float8::F8E4M3`.
    ///
    /// # Arguments
    ///
    /// * `val` - 32-bit float value.
    #[must_use]
    pub const fn f32_to_f8e4m3_bits(val: f32) -> u8 {
        float8::F8E4M3::from_f32(val).to_bits()
    }

    /// Converts 8-bit `F8E4M3FN` bits to an IEEE-754 `f32` using `float8::F8E4M3`.
    ///
    /// # Arguments
    ///
    /// * `bits` - 8-bit `F8E4M3FN` bit pattern.
    #[must_use]
    pub const fn f8e4m3_bits_to_f32(bits: u8) -> f32 {
        float8::F8E4M3::from_bits(bits).to_f32()
    }

    /// Converts an IEEE-754 `f32` to 8-bit `F8E5M2` bits using `float8::F8E5M2`.
    ///
    /// # Arguments
    ///
    /// * `val` - 32-bit float value.
    #[must_use]
    pub const fn f32_to_f8e5m2_bits(val: f32) -> u8 {
        float8::F8E5M2::from_f32(val).to_bits()
    }

    /// Converts 8-bit `F8E5M2` bits to an IEEE-754 `f32` using `float8::F8E5M2`.
    ///
    /// # Arguments
    ///
    /// * `bits` - 8-bit `F8E5M2` bit pattern.
    #[must_use]
    pub const fn f8e5m2_bits_to_f32(bits: u8) -> f32 {
        float8::F8E5M2::from_bits(bits).to_f32()
    }

    /// Converts an IEEE-754 `f32` to 4-bit OCP MXFP4 `E2M1FN` bits (`0x00..=0x0F`).
    ///
    /// # Arguments
    ///
    /// * `val` - 32-bit float value.
    #[must_use]
    pub fn f32_to_f4e2m1fn_bits(val: f32) -> u8 {
        if val.is_nan() {
            return 0x07;
        }
        let sign = if val.is_sign_negative() {
            0x08_u8
        } else {
            0_u8
        };
        let a = val.abs();
        let mag_code = if a <= 0.25 {
            0
        } else if a < 0.75 {
            1
        } else if a <= 1.25 {
            2
        } else if a < 1.75 {
            3
        } else if a <= 2.5 {
            4
        } else if a < 3.5 {
            5
        } else if a <= 5.0 {
            6
        } else {
            7
        };
        sign | mag_code
    }

    /// Converts 4-bit OCP MXFP4 `E2M1FN` bits (`0x00..=0x0F`) to an IEEE-754 `f32`.
    ///
    /// # Arguments
    ///
    /// * `bits` - 4-bit `E2M1FN` nibble in the low 4 bits.
    #[must_use]
    pub fn f4e2m1fn_bits_to_f32(bits: u8) -> f32 {
        const TABLE: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        let mag = TABLE.get(usize::from(bits & 0x07)).copied().unwrap_or(0.0);
        if (bits & 0x08) != 0 { -mag } else { mag }
    }

    /// Converts an IEEE-754 `f32` to 8-bit OCP microscaling `E8M0FNU` scale bits (`0xFF` = `NaN`).
    ///
    /// # Arguments
    ///
    /// * `val` - Positive power-of-two scale factor.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn f32_to_f8e8m0fnu_bits(val: f32) -> u8 {
        if val.is_nan() || val < 0.0 {
            return 0xFF;
        }
        if val == 0.0 {
            return 0;
        }
        if val.is_infinite() {
            return 254;
        }
        let raw_exp = ((val.to_bits() >> 23) & 0xFF) as u8;
        raw_exp.min(254)
    }

    /// Converts 8-bit OCP microscaling `E8M0FNU` bits to an IEEE-754 `f32` (`0xFF` -> `NaN`).
    ///
    /// # Arguments
    ///
    /// * `bits` - 8-bit `E8M0FNU` exponent code.
    #[must_use]
    pub fn f8e8m0fnu_bits_to_f32(bits: u8) -> f32 {
        if bits == 0xFF {
            return f32::NAN;
        }
        2.0_f32.powi(i32::from(bits) - 127)
    }

    /// Encodes an `f32` into an 8-bit `*FNUZ` (`0x80` = `NaN`, unsigned zero) floating-point byte.
    ///
    /// # Arguments
    ///
    /// * `val` - Input 32-bit float.
    /// * `exp_bits` - Number of exponent bits (`4` or `5`).
    /// * `bias_offset` - Exponent bias (`8`, `11`, or `16`).
    #[must_use]
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    fn encode_fnuz_f8(val: f32, exp_bits: u32, bias_offset: i32) -> u8 {
        if val.is_nan() {
            return 0x80;
        }
        if val == 0.0 {
            return 0x00;
        }
        let sign = if val.is_sign_negative() {
            0x80_u8
        } else {
            0x00_u8
        };
        let mant_bits = 7_u32.saturating_sub(exp_bits);
        let mant_bits_i32 = i32::try_from(mant_bits).unwrap_or(0);
        let max_exp = (1_i32 << exp_bits) - 1;
        let max_mant = (1_u32 << mant_bits) - 1;
        let max_code = ((max_exp as u8) << mant_bits) | (max_mant as u8);
        if val.is_infinite() {
            return sign | max_code;
        }
        let a = val.abs();
        let min_subnormal = 2.0_f32.powi(1 - bias_offset - mant_bits_i32);
        if a < min_subnormal * 0.5 {
            return 0x00;
        }
        let min_normal = 2.0_f32.powi(1 - bias_offset);
        if a < min_normal {
            let sub = (a / min_subnormal).round() as u32;
            let code = sub.min(u32::from(max_code)) as u8;
            return sign | code;
        }
        let exp_unbiased = a.log2().floor() as i32;
        let biased = exp_unbiased + bias_offset;
        if biased > max_exp {
            return sign | max_code;
        }
        let scale = 2.0_f32.powi(exp_unbiased);
        let frac = ((a / scale) - 1.0) * f32::from(1_u8 << mant_bits);
        let mant_rounded = frac.round() as u32;
        let combined = ((biased as u32) << mant_bits).saturating_add(mant_rounded);
        let clamped = combined.min(u32::from(max_code)) as u8;
        sign | clamped
    }

    /// Decodes an 8-bit `*FNUZ` (`0x80` = `NaN`, unsigned zero) floating-point byte into `f32`.
    ///
    /// # Arguments
    ///
    /// * `bits` - Raw 8-bit `*FNUZ` byte.
    /// * `exp_bits` - Number of exponent bits (`4` or `5`).
    /// * `bias_offset` - Exponent bias (`8`, `11`, or `16`).
    #[must_use]
    fn decode_fnuz_f8(bits: u8, exp_bits: u32, bias_offset: i32) -> f32 {
        if bits == 0x80 {
            return f32::NAN;
        }
        if bits == 0x00 {
            return 0.0;
        }
        let mant_bits = 7_u32.saturating_sub(exp_bits);
        let mant_mask = (1_u8 << mant_bits) - 1;
        let exp = i32::from((bits & 0x7F) >> mant_bits);
        let mant = f32::from(bits & mant_mask) / f32::from(1_u8 << mant_bits);
        let mag = if exp == 0 {
            mant * 2.0_f32.powi(1 - bias_offset)
        } else {
            (1.0 + mant) * 2.0_f32.powi(exp - bias_offset)
        };
        if (bits & 0x80) != 0 { -mag } else { mag }
    }

    /// Converts an `f32` to 8-bit `F8E4M3FNUZ` bits (bias `8`, `0x80` = `NaN`).
    ///
    /// # Arguments
    ///
    /// * `val` - 32-bit float value.
    #[must_use]
    pub fn f32_to_f8e4m3fnuz_bits(val: f32) -> u8 {
        Self::encode_fnuz_f8(val, 4, 8)
    }

    /// Converts 8-bit `F8E4M3FNUZ` bits to an `f32`.
    ///
    /// # Arguments
    ///
    /// * `bits` - 8-bit `F8E4M3FNUZ` value.
    #[must_use]
    pub fn f8e4m3fnuz_bits_to_f32(bits: u8) -> f32 {
        Self::decode_fnuz_f8(bits, 4, 8)
    }

    /// Converts an `f32` to 8-bit `F8E4M3B11FNUZ` bits (bias `11`, `0x80` = `NaN`).
    ///
    /// # Arguments
    ///
    /// * `val` - 32-bit float value.
    #[must_use]
    pub fn f32_to_f8e4m3b11fnuz_bits(val: f32) -> u8 {
        Self::encode_fnuz_f8(val, 4, 11)
    }

    /// Converts 8-bit `F8E4M3B11FNUZ` bits to an `f32`.
    ///
    /// # Arguments
    ///
    /// * `bits` - 8-bit `F8E4M3B11FNUZ` value.
    #[must_use]
    pub fn f8e4m3b11fnuz_bits_to_f32(bits: u8) -> f32 {
        Self::decode_fnuz_f8(bits, 4, 11)
    }

    /// Converts an `f32` to 8-bit `F8E5M2FNUZ` bits (bias `16`, `0x80` = `NaN`).
    ///
    /// # Arguments
    ///
    /// * `val` - 32-bit float value.
    #[must_use]
    pub fn f32_to_f8e5m2fnuz_bits(val: f32) -> u8 {
        Self::encode_fnuz_f8(val, 5, 16)
    }

    /// Converts 8-bit `F8E5M2FNUZ` bits to an `f32`.
    ///
    /// # Arguments
    ///
    /// * `bits` - 8-bit `F8E5M2FNUZ` value.
    #[must_use]
    pub fn f8e5m2fnuz_bits_to_f32(bits: u8) -> f32 {
        Self::decode_fnuz_f8(bits, 5, 16)
    }

    /// Converts an `f32` to 16-bit `BF16` bits using hardware-accurate 16-bit stochastic rounding.
    ///
    /// Preserves `NaN` and `±Inf` bit-exactly without overflowing finite values into `NaN`.
    ///
    /// # Arguments
    ///
    /// * `val` - 32-bit float value.
    /// * `random_bits` - Uniform 16-bit PRNG word added to the truncated mantissa bits.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn f32_to_bf16_stochastic(val: f32, random_bits: u16) -> u16 {
        if !val.is_finite() {
            return Self::f32_to_bf16_bits(val);
        }
        let raw = val.to_bits();
        let rounded = raw.wrapping_add(u32::from(random_bits));
        (rounded >> 16) as u16
    }

    /// Converts an `f32` to 16-bit `F16` bits using 13-bit mantissa stochastic rounding.
    ///
    /// # Arguments
    ///
    /// * `val` - 32-bit float value.
    /// * `random_bits` - Uniform PRNG word whose low 13 bits dither the truncated `f32` mantissa.
    #[must_use]
    pub fn f32_to_f16_stochastic(val: f32, random_bits: u16) -> u16 {
        if !val.is_finite() || val == 0.0 {
            return Self::f32_to_f16_bits(val);
        }
        let dithered = f32::from_bits(val.to_bits().wrapping_add(u32::from(random_bits & 0x1FFF)));
        Self::f32_to_f16_bits(dithered)
    }

    /// Packs a slice of `f64` values using deterministic `SplitMix64` stochastic rounding for
    /// low-precision floating-point types (`BF16`, `F16`, `FP8`, `FP4`).
    ///
    /// # Arguments
    ///
    /// * `values` - Input scalar values.
    /// * `seed` - 64-bit PRNG seed (e.g., from `ThreeFry2x32` / `VPU` stochastic rounding lane state).
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn pack_from_f64_slice_stochastic(self, values: &[f64], seed: u64) -> Vec<u8> {
        let next_rand = |state: &mut u64| -> u64 {
            *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = *state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        let mut rng = seed;
        match self {
            Self::Bf16 => {
                let mut out = Vec::with_capacity(values.len().saturating_mul(2));
                for &v in values {
                    let r16 = next_rand(&mut rng) as u16;
                    out.extend_from_slice(
                        &Self::f32_to_bf16_stochastic(v as f32, r16).to_le_bytes(),
                    );
                }
                out
            }
            Self::F16 => {
                let mut out = Vec::with_capacity(values.len().saturating_mul(2));
                for &v in values {
                    let r16 = next_rand(&mut rng) as u16;
                    out.extend_from_slice(
                        &Self::f32_to_f16_stochastic(v as f32, r16).to_le_bytes(),
                    );
                }
                out
            }
            Self::F8E4M3Fn
            | Self::F8E4M3Fnuz
            | Self::F8E4M3B11Fnuz
            | Self::F8E5M2
            | Self::F8E5M2Fnuz
            | Self::F4E2M1Fn => {
                let mut dithered = Vec::with_capacity(values.len());
                for &v in values {
                    let r16 = next_rand(&mut rng) as u16;
                    let bf = Self::bf16_bits_to_f32(Self::f32_to_bf16_stochastic(v as f32, r16));
                    dithered.push(f64::from(bf));
                }
                self.pack_from_f64_slice(&dithered)
            }
            _ => self.pack_from_f64_slice(values),
        }
    }

    /// Packs sub-byte elements (`S2`/`U2` at 4 per byte, `S4`/`U4`/`F4E2M1Fn` at 2 per byte) into
    /// bit-packed TPU lane bytes; delegates byte-aligned types to [`Self::pack_from_f64_slice`].
    ///
    /// # Arguments
    ///
    /// * `values` - Scalar values to bit-pack.
    #[must_use]
    pub fn pack_subbyte_dense(self, values: &[f64]) -> Vec<u8> {
        let unpacked = self.pack_from_f64_slice(values);
        match self {
            Self::S2 | Self::U2 => unpacked
                .chunks(4)
                .map(|chunk| {
                    let mut acc = 0_u8;
                    for (idx, &b) in chunk.iter().enumerate() {
                        acc |= (b & 0x03) << (idx * 2);
                    }
                    acc
                })
                .collect(),
            Self::S4 | Self::U4 | Self::F4E2M1Fn => unpacked
                .chunks(2)
                .map(|chunk| {
                    let lo = chunk.first().copied().unwrap_or(0) & 0x0F;
                    let hi = chunk.get(1).copied().unwrap_or(0) & 0x0F;
                    lo | (hi << 4)
                })
                .collect(),
            _ => unpacked,
        }
    }

    /// Unpacks bit-packed sub-byte TPU lane bytes (`S2`/`U2` 4 per byte, `S4`/`U4`/`F4E2M1Fn` 2 per byte)
    /// into `element_count` scalar `f64` values; delegates byte-aligned types to [`Self::unpack_to_f64_vec`].
    ///
    /// # Arguments
    ///
    /// * `bytes` - Bit-packed payload bytes.
    /// * `element_count` - Number of logical scalar elements to unpack.
    #[must_use]
    #[allow(clippy::cast_possible_wrap)]
    pub fn unpack_subbyte_dense(self, bytes: &[u8], element_count: usize) -> Vec<f64> {
        match self {
            Self::S2 | Self::U2 => {
                let mut raw_elems = Vec::with_capacity(bytes.len().saturating_mul(4));
                for &byte in bytes {
                    for shift in [0_u8, 2, 4, 6] {
                        let bits = (byte >> shift) & 0x03;
                        let expanded = if self == Self::S2 && (bits & 0x02) != 0 {
                            bits | 0xFC
                        } else {
                            bits
                        };
                        raw_elems.push(expanded);
                    }
                }
                raw_elems.truncate(element_count);
                self.unpack_to_f64_vec(&raw_elems)
            }
            Self::S4 | Self::U4 | Self::F4E2M1Fn => {
                let mut raw_elems = Vec::with_capacity(bytes.len().saturating_mul(2));
                for &byte in bytes {
                    for shift in [0_u8, 4] {
                        let bits = (byte >> shift) & 0x0F;
                        let expanded = if self == Self::S4 && (bits & 0x08) != 0 {
                            bits | 0xF0
                        } else {
                            bits
                        };
                        raw_elems.push(expanded);
                    }
                }
                raw_elems.truncate(element_count);
                self.unpack_to_f64_vec(&raw_elems)
            }
            _ => {
                let mut v = self.unpack_to_f64_vec(bytes);
                v.truncate(element_count);
                v
            }
        }
    }

    /// Packs a slice of `num_complex::Complex64` values into little-endian `C128` (`[f64; 2]`) bytes.
    ///
    /// # Arguments
    ///
    /// * `values` - Slice of complex double-precision numbers.
    #[must_use]
    pub fn pack_complex64_slice(values: &[num_complex::Complex64]) -> Vec<u8> {
        let mut out = Vec::with_capacity(values.len().saturating_mul(16));
        for c in values {
            out.extend_from_slice(&c.re.to_le_bytes());
            out.extend_from_slice(&c.im.to_le_bytes());
        }
        out
    }

    /// Unpacks little-endian `C128` (`[f64; 2]`) bytes into a vector of `num_complex::Complex64`.
    ///
    /// # Arguments
    ///
    /// * `bytes` - Raw little-endian `C128` byte payload.
    #[must_use]
    pub fn unpack_to_complex64_vec(bytes: &[u8]) -> Vec<num_complex::Complex64> {
        let scalars = Self::C128.unpack_to_f64_vec(bytes);
        scalars
            .chunks_exact(2)
            .map(|pair| {
                num_complex::Complex64::new(
                    pair.first().copied().unwrap_or(0.0),
                    pair.get(1).copied().unwrap_or(0.0),
                )
            })
            .collect()
    }

    /// Unpacks a raw little-endian byte buffer of this [`ElementType`] into `f64` scalar values
    /// (for `C64` and `C128`, unpacks interleaved `[re0, im0, re1, im1, ...]` scalars).
    ///
    /// # Arguments
    ///
    /// * `bytes` - Raw little-endian tensor payload.
    #[must_use]
    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    pub fn unpack_to_f64_vec(self, bytes: &[u8]) -> Vec<f64> {
        match self {
            Self::Pred | Self::U8 => bytes
                .iter()
                .map(|&b| {
                    if self == Self::Pred {
                        if b != 0 { 1.0 } else { 0.0 }
                    } else {
                        f64::from(b)
                    }
                })
                .collect(),
            Self::S8 | Self::S4 | Self::S2 => bytes
                .iter()
                .map(|&b| {
                    let raw = i8::from_le_bytes([b]);
                    let clamped = match self {
                        Self::S4 => raw.clamp(-8, 7),
                        Self::S2 => raw.clamp(-2, 1),
                        _ => raw,
                    };
                    f64::from(clamped)
                })
                .collect(),
            Self::U4 | Self::U2 => bytes
                .iter()
                .map(|&b| {
                    let masked = if self == Self::U4 { b & 0x0F } else { b & 0x03 };
                    f64::from(masked)
                })
                .collect(),
            Self::F8E4M3Fn => bytes
                .iter()
                .map(|&b| f64::from(Self::f8e4m3_bits_to_f32(b)))
                .collect(),
            Self::F8E4M3B11Fnuz => bytes
                .iter()
                .map(|&b| f64::from(Self::f8e4m3b11fnuz_bits_to_f32(b)))
                .collect(),
            Self::F8E4M3Fnuz => bytes
                .iter()
                .map(|&b| f64::from(Self::f8e4m3fnuz_bits_to_f32(b)))
                .collect(),
            Self::F8E5M2 => bytes
                .iter()
                .map(|&b| f64::from(Self::f8e5m2_bits_to_f32(b)))
                .collect(),
            Self::F8E5M2Fnuz => bytes
                .iter()
                .map(|&b| f64::from(Self::f8e5m2fnuz_bits_to_f32(b)))
                .collect(),
            Self::F4E2M1Fn => bytes
                .iter()
                .map(|&b| f64::from(Self::f4e2m1fn_bits_to_f32(b)))
                .collect(),
            Self::F8E8M0Fnu => bytes
                .iter()
                .map(|&b| f64::from(Self::f8e8m0fnu_bits_to_f32(b)))
                .collect(),
            Self::S16 => bytes
                .chunks_exact(2)
                .map(|c| f64::from(i16::from_le(bytemuck::pod_read_unaligned::<i16>(c))))
                .collect(),
            Self::U16 => bytes
                .chunks_exact(2)
                .map(|c| f64::from(u16::from_le(bytemuck::pod_read_unaligned::<u16>(c))))
                .collect(),
            Self::F16 => bytes
                .chunks_exact(2)
                .map(|c| {
                    let bits = u16::from_le(bytemuck::pod_read_unaligned::<u16>(c));
                    f64::from(F16Scalar::from_bits(bits).to_f32())
                })
                .collect(),
            Self::Bf16 => bytes
                .chunks_exact(2)
                .map(|c| {
                    let bits = u16::from_le(bytemuck::pod_read_unaligned::<u16>(c));
                    f64::from(Bf16Scalar::from_bits(bits).to_f32())
                })
                .collect(),
            Self::S32 => bytes
                .chunks_exact(4)
                .map(|c| f64::from(i32::from_le(bytemuck::pod_read_unaligned::<i32>(c))))
                .collect(),
            Self::U32 => bytes
                .chunks_exact(4)
                .map(|c| f64::from(u32::from_le(bytemuck::pod_read_unaligned::<u32>(c))))
                .collect(),
            Self::F32 | Self::C64 => bytes
                .chunks_exact(4)
                .map(|c| {
                    f64::from(f32::from_bits(u32::from_le(
                        bytemuck::pod_read_unaligned::<u32>(c),
                    )))
                })
                .collect(),
            Self::S64 => bytes
                .chunks_exact(8)
                .map(|c| i64::from_le(bytemuck::pod_read_unaligned::<i64>(c)) as f64)
                .collect(),
            Self::U64 => bytes
                .chunks_exact(8)
                .map(|c| u64::from_le(bytemuck::pod_read_unaligned::<u64>(c)) as f64)
                .collect(),
            Self::F64 | Self::C128 => bytes
                .chunks_exact(8)
                .map(|c| f64::from_bits(u64::from_le(bytemuck::pod_read_unaligned::<u64>(c))))
                .collect(),
            _ => bytes.iter().map(|&b| f64::from(b)).collect(),
        }
    }

    /// Appends the little-endian encoded representation of `val` into `out`.
    ///
    /// # Arguments
    ///
    /// * `val` - Scalar `f64` value to encode.
    /// * `out` - Destination byte buffer.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    fn push_packed_scalar(self, val: f64, out: &mut Vec<u8>) {
        match self {
            Self::Pred => out.push(u8::from(val != 0.0)),
            Self::S8 | Self::S4 | Self::S2 => {
                let raw = val as i8;
                let clamped = match self {
                    Self::S4 => raw.clamp(-8, 7),
                    Self::S2 => raw.clamp(-2, 1),
                    _ => raw,
                };
                out.extend_from_slice(&clamped.to_le_bytes());
            }
            Self::U4 | Self::U2 => {
                let raw = val as u8;
                out.push(if self == Self::U4 {
                    raw & 0x0F
                } else {
                    raw & 0x03
                });
            }
            Self::F8E4M3Fn => out.push(Self::f32_to_f8e4m3_bits(val as f32)),
            Self::F8E4M3B11Fnuz => out.push(Self::f32_to_f8e4m3b11fnuz_bits(val as f32)),
            Self::F8E4M3Fnuz => out.push(Self::f32_to_f8e4m3fnuz_bits(val as f32)),
            Self::F8E5M2 => out.push(Self::f32_to_f8e5m2_bits(val as f32)),
            Self::F8E5M2Fnuz => out.push(Self::f32_to_f8e5m2fnuz_bits(val as f32)),
            Self::F4E2M1Fn => out.push(Self::f32_to_f4e2m1fn_bits(val as f32)),
            Self::F8E8M0Fnu => out.push(Self::f32_to_f8e8m0fnu_bits(val as f32)),
            Self::S16 => out.extend_from_slice(&(val as i16).to_le_bytes()),
            Self::U16 => out.extend_from_slice(&(val as u16).to_le_bytes()),
            Self::F16 => out.extend_from_slice(&Self::f32_to_f16_bits(val as f32).to_le_bytes()),
            Self::Bf16 => out.extend_from_slice(&Self::f32_to_bf16_bits(val as f32).to_le_bytes()),
            Self::S32 => out.extend_from_slice(&(val as i32).to_le_bytes()),
            Self::U32 => out.extend_from_slice(&(val as u32).to_le_bytes()),
            Self::F32 | Self::C64 => out.extend_from_slice(&(val as f32).to_le_bytes()),
            Self::S64 => out.extend_from_slice(&(val as i64).to_le_bytes()),
            Self::U64 => out.extend_from_slice(&(val as u64).to_le_bytes()),
            Self::F64 | Self::C128 => out.extend_from_slice(&val.to_le_bytes()),
            _ => out.push(val as u8),
        }
    }

    /// Packs a slice of `f64` scalar values into a little-endian byte vector of this [`ElementType`].
    ///
    /// # Arguments
    ///
    /// * `values` - Scalar values to pack.
    #[must_use]
    pub fn pack_from_f64_slice(self, values: &[f64]) -> Vec<u8> {
        let mut out = Vec::with_capacity(values.len().saturating_mul(self.byte_size().max(1)));
        for &val in values {
            self.push_packed_scalar(val, &mut out);
        }
        out
    }

    /// Returns `true` if this [`ElementType`] is an exact integer or boolean predicate type
    /// (`Pred`, `S2`..`S64`, `U2`..`U64`).
    #[must_use]
    pub const fn is_integer(self) -> bool {
        matches!(
            self,
            Self::Pred
                | Self::S2
                | Self::U2
                | Self::S4
                | Self::U4
                | Self::S8
                | Self::U8
                | Self::S16
                | Self::U16
                | Self::S32
                | Self::U32
                | Self::S64
                | Self::U64
        )
    }

    /// Returns `true` if this [`ElementType`] is an unsigned integer or predicate (`Pred`, `U2`..`U64`).
    #[must_use]
    pub const fn is_unsigned_integer(self) -> bool {
        matches!(
            self,
            Self::Pred | Self::U2 | Self::U4 | Self::U8 | Self::U16 | Self::U32 | Self::U64
        )
    }

    /// Unpacks a raw little-endian byte buffer of this [`ElementType`] into exact 64-bit two's-complement
    /// `i64` values without any intermediate `f64` conversion (preserving all 64 bits for `S64` and `U64`).
    ///
    /// # Arguments
    ///
    /// * `bytes` - Raw little-endian tensor payload.
    #[must_use]
    #[allow(clippy::cast_possible_wrap)]
    pub fn unpack_to_i64_vec(self, bytes: &[u8]) -> Vec<i64> {
        match self {
            Self::Pred => bytes.iter().map(|&b| i64::from(b != 0)).collect(),
            Self::U8 => bytes.iter().map(|&b| i64::from(b)).collect(),
            Self::U4 => bytes.iter().map(|&b| i64::from(b & 0x0F)).collect(),
            Self::U2 => bytes.iter().map(|&b| i64::from(b & 0x03)).collect(),
            Self::S8 | Self::S4 | Self::S2 => bytes
                .iter()
                .map(|&b| {
                    let raw = i8::from_le_bytes([b]);
                    let clamped = match self {
                        Self::S4 => raw.clamp(-8, 7),
                        Self::S2 => raw.clamp(-2, 1),
                        _ => raw,
                    };
                    i64::from(clamped)
                })
                .collect(),
            Self::S16 => bytes
                .chunks_exact(2)
                .map(|c| i64::from(i16::from_le(bytemuck::pod_read_unaligned::<i16>(c))))
                .collect(),
            Self::U16 => bytes
                .chunks_exact(2)
                .map(|c| i64::from(u16::from_le(bytemuck::pod_read_unaligned::<u16>(c))))
                .collect(),
            Self::S32 => bytes
                .chunks_exact(4)
                .map(|c| i64::from(i32::from_le(bytemuck::pod_read_unaligned::<i32>(c))))
                .collect(),
            Self::U32 => bytes
                .chunks_exact(4)
                .map(|c| i64::from(u32::from_le(bytemuck::pod_read_unaligned::<u32>(c))))
                .collect(),
            Self::S64 => bytes
                .chunks_exact(8)
                .map(|c| i64::from_le(bytemuck::pod_read_unaligned::<i64>(c)))
                .collect(),
            Self::U64 => bytes
                .chunks_exact(8)
                .map(|c| u64::from_le(bytemuck::pod_read_unaligned::<u64>(c)) as i64)
                .collect(),
            _ => self
                .unpack_to_f64_vec(bytes)
                .into_iter()
                .map(|x| {
                    #[allow(clippy::cast_possible_truncation)]
                    {
                        x as i64
                    }
                })
                .collect(),
        }
    }

    /// Packs a slice of exact 64-bit two's-complement `i64` values into a little-endian byte vector
    /// of this [`ElementType`] without any intermediate `f64` conversion.
    ///
    /// # Arguments
    ///
    /// * `values` - Exact 64-bit integer values to pack.
    #[must_use]
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    pub fn pack_from_i64_slice(self, values: &[i64]) -> Vec<u8> {
        let mut out = Vec::with_capacity(values.len().saturating_mul(self.byte_size().max(1)));
        match self {
            Self::Pred => {
                for &v in values {
                    out.push(u8::from(v != 0));
                }
            }
            Self::U8 => {
                for &v in values {
                    out.push(v as u8);
                }
            }
            Self::U4 => {
                for &v in values {
                    out.push((v as u8) & 0x0F);
                }
            }
            Self::U2 => {
                for &v in values {
                    out.push((v as u8) & 0x03);
                }
            }
            Self::S8 | Self::S4 | Self::S2 => {
                for &v in values {
                    let raw = v as i8;
                    let clamped = match self {
                        Self::S4 => raw.clamp(-8, 7),
                        Self::S2 => raw.clamp(-2, 1),
                        _ => raw,
                    };
                    out.extend_from_slice(&clamped.to_le_bytes());
                }
            }
            Self::S16 => {
                for &v in values {
                    out.extend_from_slice(&(v as i16).to_le_bytes());
                }
            }
            Self::U16 => {
                for &v in values {
                    out.extend_from_slice(&(v as u16).to_le_bytes());
                }
            }
            Self::S32 => {
                for &v in values {
                    out.extend_from_slice(&(v as i32).to_le_bytes());
                }
            }
            Self::U32 => {
                for &v in values {
                    out.extend_from_slice(&(v as u32).to_le_bytes());
                }
            }
            Self::S64 => {
                for &v in values {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            Self::U64 => {
                for &v in values {
                    out.extend_from_slice(&(v as u64).to_le_bytes());
                }
            }
            _ => {
                let floats: Vec<f64> = values.iter().map(|&v| v as f64).collect();
                return self.pack_from_f64_slice(&floats);
            }
        }
        out
    }

    /// Unpacks a raw little-endian byte buffer of this [`ElementType`] into exact 128-bit signed
    /// `i128` values so both `S64` (`i64::MIN..=i64::MAX`) and `U64` (`0..=u64::MAX`) retain full
    /// signedness and 64-bit precision without overflow or `f64` precision loss.
    ///
    /// # Arguments
    ///
    /// * `bytes` - Raw little-endian tensor payload.
    #[must_use]
    pub fn unpack_to_i128_vec(self, bytes: &[u8]) -> Vec<i128> {
        if self == Self::U64 {
            return bytes
                .chunks_exact(8)
                .map(|c| i128::from(u64::from_le(bytemuck::pod_read_unaligned::<u64>(c))))
                .collect();
        }
        self.unpack_to_i64_vec(bytes)
            .into_iter()
            .map(i128::from)
            .collect()
    }

    /// Packs a slice of exact 128-bit `i128` values into a little-endian byte vector of this [`ElementType`].
    ///
    /// # Arguments
    ///
    /// * `values` - Exact 128-bit integer values to pack.
    #[must_use]
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    pub fn pack_from_i128_slice(self, values: &[i128]) -> Vec<u8> {
        if self == Self::U64 {
            let mut out = Vec::with_capacity(values.len().saturating_mul(8));
            for &v in values {
                out.extend_from_slice(&(v as u64).to_le_bytes());
            }
            return out;
        }
        let i64s: Vec<i64> = values.iter().map(|&v| v as i64).collect();
        self.pack_from_i64_slice(&i64s)
    }

    /// Unpacks a raw little-endian byte buffer of this [`ElementType`] into complex `(re, im)` pairs.
    ///
    /// For `C64` (`[f32; 2]`) and `C128` (`[f64; 2]`), pairs consecutive `[re, im]` components;
    /// for real scalar types, returns `(re, 0.0)` pairs.
    ///
    /// # Arguments
    ///
    /// * `bytes` - Raw little-endian tensor payload.
    #[must_use]
    pub fn unpack_to_complex_vec(self, bytes: &[u8]) -> Vec<(f64, f64)> {
        let scalars = self.unpack_to_f64_vec(bytes);
        if matches!(self, Self::C64 | Self::C128) {
            return scalars
                .chunks_exact(2)
                .map(|pair| {
                    (
                        pair.first().copied().unwrap_or(0.0),
                        pair.get(1).copied().unwrap_or(0.0),
                    )
                })
                .collect();
        }
        scalars.into_iter().map(|re| (re, 0.0)).collect()
    }

    /// Packs a slice of complex `(re, im)` pairs into a little-endian byte vector of this [`ElementType`].
    ///
    /// For `C64` (`[f32; 2]`) and `C128` (`[f64; 2]`), packs interleaved `[re, im]`;
    /// for real scalar types, packs the real component `re`.
    ///
    /// # Arguments
    ///
    /// * `values` - Complex `(re, im)` pairs to pack.
    #[must_use]
    pub fn pack_from_complex_slice(self, values: &[(f64, f64)]) -> Vec<u8> {
        if matches!(self, Self::C64 | Self::C128) {
            let mut interleaved = Vec::with_capacity(values.len().saturating_mul(2));
            for &(re, im) in values {
                interleaved.push(re);
                interleaved.push(im);
            }
            return self.pack_from_f64_slice(&interleaved);
        }
        let reals: Vec<f64> = values.iter().map(|&(re, _)| re).collect();
        self.pack_from_f64_slice(&reals)
    }
}

/// OCP Microscaling (`MX` v1.0) & `TPU7x` (`Ironwood`) unsigned 8-bit shared block exponent (`F8E8M0FNU`, `2^(e - 127)`) (`E8m0BlockExponent`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("e8m0({_0:#04x})")]
pub struct E8m0BlockExponent(pub u8);

impl E8m0BlockExponent {
    /// Neutral unit scale (`1.0 == 2^(127 - 127)` -> biased exponent `127`).
    pub const ONE: Self = Self(127);

    /// OCP MX `F8E8M0FNU` `NaN` code (`0xFF`).
    pub const NAN: Self = Self(0xFF);

    /// Converts this 8-bit shared exponent into its exact `f32` power-of-two multiplier (`2^(e - 127)`),
    /// mapping `0xFF` to quiet `NaN` and `0x00` to `2^-127` (`f32` subnormal `0x0040_0000`).
    #[must_use]
    pub fn to_f32_scale(self) -> f32 {
        ElementType::f8e8m0fnu_bits_to_f32(self.0)
    }

    /// Computes the OCP MX v1.0 shared [`E8m0BlockExponent`] for a block whose maximum absolute value is
    /// `max_abs` relative to the target payload format's maximum finite normal (`elem_max_normal`, e.g. `6.0` for `F4E2M1FN`, `448.0` for `F8E4M3FN`).
    ///
    /// # Arguments
    ///
    /// * `max_abs` - Maximum `|x|` across the 32- or 64-element microscaling block.
    /// * `elem_max_normal` - Maximum finite representable magnitude of the payload format (`> 0.0`).
    #[must_use]
    pub fn from_block_max_abs(max_abs: f32, elem_max_normal: f32) -> Self {
        if max_abs.is_nan() || max_abs.is_infinite() || elem_max_normal <= 0.0 {
            return Self::NAN;
        }
        if max_abs == 0.0 {
            return Self(0);
        }
        let ratio = max_abs / elem_max_normal;
        let bits = ratio.to_bits();
        let biased_exp = (bits >> 23) & 0xFF;
        let mantissa = bits & 0x007F_FFFF;
        // Round exponent up when mantissa > 0 so `max_abs / scale <= elem_max_normal`.
        let rounded_exp = if biased_exp == 0 {
            0_u32
        } else if mantissa != 0 {
            (biased_exp + 1).min(254)
        } else {
            biased_exp.min(254)
        };
        Self(u8::try_from(rounded_exp).unwrap_or(0xFE))
    }

    /// Returns the raw 8-bit `F8E8M0FNU` code.
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self.0
    }
}

/// Packed byte holding two 4-bit `F4E2M1FN` nibbles (`low = bits 0..4`, `high = bits 4..8`) for `TPU7x` (`Ironwood`) (`Fp4E2m1PairByte`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Display, From, Into)]
#[display("fp4x2({_0:#04x})")]
pub struct Fp4E2m1PairByte(pub u8);

impl Fp4E2m1PairByte {
    /// Quantizes and packs two `f32` scalars `(lo, hi)` into one [`Fp4E2m1PairByte`].
    ///
    /// # Arguments
    ///
    /// * `lo` - Even-index scalar stored in low nibble (`bits 0..4`).
    /// * `hi` - Odd-index scalar stored in high nibble (`bits 4..8`).
    #[must_use]
    pub fn from_f32_pair(lo: f32, hi: f32) -> Self {
        let lo_nib = ElementType::f32_to_f4e2m1fn_bits(lo) & 0x0F;
        let hi_nib = ElementType::f32_to_f4e2m1fn_bits(hi) & 0x0F;
        Self(lo_nib | (hi_nib << 4))
    }

    /// Unpacks the `(lo, hi)` `F4E2M1FN` nibbles into two exact `f32` values.
    #[must_use]
    pub fn to_f32_pair(self) -> (f32, f32) {
        (
            ElementType::f4e2m1fn_bits_to_f32(self.0 & 0x0F),
            ElementType::f4e2m1fn_bits_to_f32((self.0 >> 4) & 0x0F),
        )
    }

    /// Returns the raw packed byte.
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self.0
    }
}

/// Microscaling (`MX`) contraction block granularity supported by `TPU7x` (`Ironwood`) (`MxScalingBlockSize`).
#[repr(u16)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Display)]
pub enum MxScalingBlockSize {
    /// OCP Microscaling v1.0 standard `32`-element block per `F8E8M0FNU` shared exponent (`32`).
    #[default]
    #[display("mx_block_32")]
    Block32OcpMxV1 = 32,
    /// `TPU7x` (`Ironwood`) wide `64`-element systolic sublane block per shared exponent (`64`).
    #[display("mx_block_64")]
    Block64IronwoodWide = 64,
}

impl MxScalingBlockSize {
    /// Validates and converts a raw block size (`32` or `64`) into [`MxScalingBlockSize`].
    ///
    /// # Arguments
    ///
    /// * `block_size` - Requested microscaling block element count.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::IronwoodMxBlockScaleError`] if `block_size` is neither `32` nor `64`.
    pub fn from_block_len(block_size: usize) -> LibTpuResult<Self> {
        match block_size {
            32 => Ok(Self::Block32OcpMxV1),
            64 => Ok(Self::Block64IronwoodWide),
            other => Err(LibTpuError::ironwood_mx_block_scale_error(
                "mxfp",
                "f8e8m0fnu",
                u16::try_from(other).unwrap_or(u16::MAX),
                other,
                Vec::new(),
                format!("unsupported Ironwood MX block size {other} (expected 32 or 64)"),
            )),
        }
    }

    /// Returns the block element count as `usize` (`32` or `64`).
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self as usize
    }
}

/// Packed OCP Microscaling (`MX` v1.0) / `TPU7x` (`Ironwood`) block-quantized payload pairing
/// element bytes (`F4E2M1FN`, `F8E4M3FN`, or `F8E5M2`) with per-block [`E8m0BlockExponent`] scales
/// (`QuantizedMxTensorSlab`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuantizedMxTensorSlab {
    /// Quantized element type (`F4E2M1Fn`, `F8E4M3Fn`, or `F8E5M2`).
    pub element_type: ElementType,
    /// Microscaling block granularity (`32` or `64` elements per shared `E8M0` exponent).
    pub block_size: MxScalingBlockSize,
    /// Total logical scalar element count (`num_blocks * block_size`).
    pub element_count: usize,
    /// Dense quantized payload bytes (`element_count / 2` bytes for `F4E2M1Fn`, `element_count` bytes for `FP8`).
    pub packed_elements: Vec<u8>,
    /// Shared [`E8m0BlockExponent`] scale per block (`len == element_count / block_size`).
    pub block_exponents: Vec<E8m0BlockExponent>,
}

/// `TPU7x` (`Ironwood`) block-scaled `FP4` (`F4E2M1FN`) & microscaling `MXFP8` (`F8E8M0FNU`)
/// quantization and dequantization port (`Phase 5` §8.1, `IronwoodMxBlockScalePort`).
pub trait IronwoodMxBlockScalePort {
    /// Quantizes a contiguous `f32` slice into `32`- or `64`-element OCP MX blocks with shared
    /// [`E8m0BlockExponent`] (`F8E8M0FNU`) scales.
    ///
    /// # Arguments
    ///
    /// * `src_f32` - Contiguous `f32` input slice (length must be a positive multiple of `block_size`).
    /// * `target_dtype` - Quantized element type (`F4E2M1Fn`, `F8E4M3Fn`, or `F8E5M2`).
    /// * `block_size` - [`MxScalingBlockSize`] (`Block32OcpMxV1` or `Block64IronwoodWide`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::IronwoodMxBlockScaleError`] if `target_dtype` is unsupported or
    /// `src_f32.len()` is empty or not divisible by `block_size`.
    fn quantize_f32_to_mx_blocks(
        &self,
        src_f32: &[f32],
        target_dtype: ElementType,
        block_size: MxScalingBlockSize,
    ) -> LibTpuResult<QuantizedMxTensorSlab>;

    /// Dequantizes packed `F4E2M1Fn`, `F8E4M3Fn`, or `F8E5M2` blocks paired with shared
    /// [`E8m0BlockExponent`] (`F8E8M0FNU`) scales back into `f32` elements.
    ///
    /// # Arguments
    ///
    /// * `packed_elements` - Packed `FP4` (`2` nibbles/byte) or `FP8` (`1` byte/elem) slice.
    /// * `block_exponents` - Shared [`E8m0BlockExponent`] slice (`1` scale per `block_size` elements).
    /// * `source_dtype` - Quantized element type (`F4E2M1Fn`, `F8E4M3Fn`, or `F8E5M2`).
    /// * `block_size` - [`MxScalingBlockSize`] (`Block32OcpMxV1` or `Block64IronwoodWide`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::IronwoodMxBlockScaleError`] if `source_dtype` is unsupported or
    /// `packed_elements.len()` mismatches `block_exponents.len() * block_size`.
    fn dequantize_mx_blocks_to_f32(
        &self,
        packed_elements: &[u8],
        block_exponents: &[E8m0BlockExponent],
        source_dtype: ElementType,
        block_size: MxScalingBlockSize,
    ) -> LibTpuResult<Vec<f32>>;

    /// Verifies physical or emulated `TPU7x` (`Ironwood`, `0x1ae0:0x0076`) `FP4`/`MXFP8` output
    /// parity between `silicon_f32` and `reference_f32` within `allowed_max_diff`, returning the
    /// observed `Max |Δ|`.
    ///
    /// # Arguments
    ///
    /// * `workload_name` - Differential workload identifier.
    /// * `mx_dtype` - Block-scaled MX element type (`F4E2M1Fn`, `F8E4M3Fn`, or `F8E5M2`).
    /// * `block_size` - Active [`MxScalingBlockSize`].
    /// * `silicon_f32` - Flattened `f32` output produced by `Ironwood` VLIW silicon.
    /// * `reference_f32` - Flattened `f32` oracle reference output.
    /// * `allowed_max_diff` - Maximum permitted absolute elementwise error (`>= 0.0`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::IronwoodHardwareSiliconParityError`] if lengths mismatch, any element
    /// is non-finite where the reference is finite, or `observed_max_diff > allowed_max_diff`.
    fn verify_ironwood_silicon_parity(
        &self,
        workload_name: &str,
        mx_dtype: ElementType,
        block_size: MxScalingBlockSize,
        silicon_f32: &[f32],
        reference_f32: &[f32],
        allowed_max_diff: f64,
    ) -> LibTpuResult<f64> {
        let (mx_format, _) = DefaultIronwoodMxBlockScaler::mx_dtype_max_normal(
            mx_dtype,
            block_size,
            silicon_f32.len(),
        )?;
        let bsize_u16 = u16::try_from(block_size.as_usize()).unwrap_or(32);
        if silicon_f32.len() != reference_f32.len() {
            return Err(LibTpuError::ironwood_hardware_silicon_parity_error(
                String::from(workload_name),
                mx_format,
                bsize_u16,
                f64::INFINITY,
                allowed_max_diff,
                format!(
                    "Ironwood output length {} != reference length {} (or empty)",
                    silicon_f32.len(),
                    reference_f32.len()
                ),
            ));
        }
        let mut max_diff = 0.0_f64;
        for (&s, &r) in silicon_f32.iter().zip(reference_f32.iter()) {
            let d = (f64::from(s) - f64::from(r)).abs();
            if d.is_nan() || d > max_diff {
                max_diff = if d.is_nan() { f64::INFINITY } else { d };
            }
        }
        if max_diff > allowed_max_diff {
            return Err(LibTpuError::ironwood_hardware_silicon_parity_error(
                String::from(workload_name),
                mx_format,
                bsize_u16,
                max_diff,
                allowed_max_diff,
                String::from("Observed Ironwood MX silicon residual exceeded allowed_max_diff"),
            ));
        }
        Ok(max_diff)
    }
}

/// Default hardware-exact [`IronwoodMxBlockScalePort`] implementation (`DefaultIronwoodMxBlockScaler`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DefaultIronwoodMxBlockScaler;

impl DefaultIronwoodMxBlockScaler {
    /// Returns `(dtype_label, max_normal_f32)` for supported `Ironwood` microscaling element types.
    ///
    /// # Arguments
    ///
    /// * `dtype` - Candidate quantized [`ElementType`].
    /// * `block_size` - Active [`MxScalingBlockSize`] for error reporting.
    /// * `k_elems` - Contraction or element count for error reporting.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::IronwoodMxBlockScaleError`] if `dtype` is not `F4E2M1Fn`, `F8E4M3Fn`, or `F8E5M2`.
    pub fn mx_dtype_max_normal(
        dtype: ElementType,
        block_size: MxScalingBlockSize,
        k_elems: usize,
    ) -> LibTpuResult<(&'static str, f32)> {
        match dtype {
            ElementType::F4E2M1Fn => Ok(("f4e2m1fn", 6.0_f32)),
            ElementType::F8E4M3Fn => Ok(("f8e4m3fn", 448.0_f32)),
            ElementType::F8E5M2 => Ok(("f8e5m2", 57_344.0_f32)),
            _ => Err(LibTpuError::ironwood_mx_block_scale_error(
                "unsupported_dtype",
                "f8e8m0fnu",
                u16::try_from(block_size.as_usize()).unwrap_or(32),
                k_elems,
                Vec::new(),
                format!("Ironwood MX requires F4E2M1FN, F8E4M3FN, or F8E5M2, got {dtype}"),
            )),
        }
    }
}

impl IronwoodMxBlockScalePort for DefaultIronwoodMxBlockScaler {
    fn quantize_f32_to_mx_blocks(
        &self,
        src_f32: &[f32],
        target_dtype: ElementType,
        block_size: MxScalingBlockSize,
    ) -> LibTpuResult<QuantizedMxTensorSlab> {
        let bsize = block_size.as_usize();
        let (dtype_name, max_normal) =
            Self::mx_dtype_max_normal(target_dtype, block_size, src_f32.len())?;
        if src_f32.is_empty() || (src_f32.len() % bsize) != 0 {
            return Err(LibTpuError::ironwood_mx_block_scale_error(
                dtype_name,
                "f8e8m0fnu",
                u16::try_from(bsize).unwrap_or(32),
                src_f32.len(),
                vec![src_f32.len() / bsize],
                format!(
                    "MX input length {} must be a positive multiple of block_size {bsize}",
                    src_f32.len()
                ),
            ));
        }
        let num_blocks = src_f32.len() / bsize;
        let mut block_exponents = Vec::with_capacity(num_blocks);
        let packed_cap = if target_dtype == ElementType::F4E2M1Fn {
            src_f32.len() / 2
        } else {
            src_f32.len()
        };
        let mut packed_elements = Vec::with_capacity(packed_cap);

        for block in src_f32.chunks_exact(bsize) {
            let mut max_abs = 0.0_f32;
            let mut saw_nonfinite = false;
            for &v in block {
                if v.is_finite() {
                    max_abs = max_abs.max(v.abs());
                } else {
                    saw_nonfinite = true;
                }
            }
            let exp = if saw_nonfinite {
                E8m0BlockExponent::NAN
            } else {
                E8m0BlockExponent::from_block_max_abs(max_abs, max_normal)
            };
            block_exponents.push(exp);
            let scale = exp.to_f32_scale();
            let inv_scale = if scale.is_finite() {
                1.0_f32 / scale
            } else {
                0.0_f32
            };
            match target_dtype {
                ElementType::F4E2M1Fn => {
                    for pair in block.chunks_exact(2) {
                        let v0 = pair.first().copied().unwrap_or(0.0) * inv_scale;
                        let v1 = pair.get(1).copied().unwrap_or(0.0) * inv_scale;
                        packed_elements.push(Fp4E2m1PairByte::from_f32_pair(v0, v1).as_u8());
                    }
                }
                ElementType::F8E4M3Fn => {
                    for &v in block {
                        packed_elements.push(ElementType::f32_to_f8e4m3_bits(v * inv_scale));
                    }
                }
                _ => {
                    for &v in block {
                        packed_elements.push(ElementType::f32_to_f8e5m2_bits(v * inv_scale));
                    }
                }
            }
        }

        Ok(QuantizedMxTensorSlab {
            element_type: target_dtype,
            block_size,
            element_count: src_f32.len(),
            packed_elements,
            block_exponents,
        })
    }

    fn dequantize_mx_blocks_to_f32(
        &self,
        packed_elements: &[u8],
        block_exponents: &[E8m0BlockExponent],
        source_dtype: ElementType,
        block_size: MxScalingBlockSize,
    ) -> LibTpuResult<Vec<f32>> {
        let bsize = block_size.as_usize();
        let total_elems = block_exponents.len().saturating_mul(bsize);
        let (dtype_name, _) = Self::mx_dtype_max_normal(source_dtype, block_size, total_elems)?;
        let expected_packed_bytes = if source_dtype == ElementType::F4E2M1Fn {
            total_elems / 2
        } else {
            total_elems
        };
        if block_exponents.is_empty() || packed_elements.len() != expected_packed_bytes {
            return Err(LibTpuError::ironwood_mx_block_scale_error(
                dtype_name,
                "f8e8m0fnu",
                u16::try_from(bsize).unwrap_or(32),
                total_elems,
                vec![block_exponents.len()],
                format!(
                    "MX dequantize packed byte length {} mismatches expected {expected_packed_bytes} \
                     for {} blocks of {bsize}",
                    packed_elements.len(),
                    block_exponents.len()
                ),
            ));
        }

        let mut out = Vec::with_capacity(total_elems);
        let bytes_per_block = if source_dtype == ElementType::F4E2M1Fn {
            bsize / 2
        } else {
            bsize
        };
        for (b_bytes, &exp) in packed_elements
            .chunks_exact(bytes_per_block)
            .zip(block_exponents.iter())
        {
            let scale = exp.to_f32_scale();
            match source_dtype {
                ElementType::F4E2M1Fn => {
                    for &raw in b_bytes {
                        let (lo, hi) = Fp4E2m1PairByte(raw).to_f32_pair();
                        out.push(lo * scale);
                        out.push(hi * scale);
                    }
                }
                ElementType::F8E4M3Fn => {
                    for &raw in b_bytes {
                        out.push(ElementType::f8e4m3_bits_to_f32(raw) * scale);
                    }
                }
                _ => {
                    for &raw in b_bytes {
                        out.push(ElementType::f8e5m2_bits_to_f32(raw) * scale);
                    }
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
#[allow(
    clippy::cognitive_complexity,
    clippy::too_many_lines,
    clippy::float_cmp
)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    #[test]
    fn test_element_type_codecs() {
        for raw in 0..=28 {
            let et = ElementType::from_raw(raw);
            assert!(et.is_ok());
            if let Ok(t) = et {
                assert_eq!(t.as_raw(), raw);
                let _ = t.bit_size();
                let _ = t.byte_size();
                assert_ne!(t.to_string(), "");
                assert_ne!(format!("{t:?}"), "");
            }
        }
        assert!(ElementType::from_raw(99).is_err());
        assert_eq!(ElementType::try_from(11_i32).ok(), Some(ElementType::F32));
        assert_eq!(i32::from(ElementType::Bf16), 13);

        assert_eq!(ElementType::f16_bits_to_f32(0), 0.0);
        assert!(ElementType::f16_bits_to_f32(0x7c00).is_infinite());
        assert_eq!(ElementType::f32_to_f16_bits(0.0), 0);
        assert_eq!(ElementType::f32_to_f16_bits(100_000.0), 0x7c00);
        let f16_one = ElementType::f32_to_f16_bits(1.5);
        assert!((ElementType::f16_bits_to_f32(f16_one) - 1.5).abs() < 1e-3);
        let bf16_two = ElementType::f32_to_bf16_bits(2.5);
        assert!((ElementType::bf16_bits_to_f32(bf16_two) - 2.5).abs() < 1e-2);
        let f8e4m3_val = ElementType::f32_to_f8e4m3_bits(1.5);
        assert!((ElementType::f8e4m3_bits_to_f32(f8e4m3_val) - 1.5).abs() < 1e-1);
        let f8e5m2_val = ElementType::f32_to_f8e5m2_bits(2.0);
        assert!((ElementType::f8e5m2_bits_to_f32(f8e5m2_val) - 2.0).abs() < 1e-1);

        let c_vals = [
            num_complex::Complex64::new(1.5, -2.5),
            num_complex::Complex64::new(3.25, 4.75),
        ];
        let c_packed = ElementType::pack_complex64_slice(&c_vals);
        let c_unpacked = ElementType::unpack_to_complex64_vec(&c_packed);
        assert_eq!(c_unpacked, c_vals);

        for et in [
            ElementType::Pred,
            ElementType::S8,
            ElementType::U8,
            ElementType::S16,
            ElementType::U16,
            ElementType::F16,
            ElementType::Bf16,
            ElementType::S32,
            ElementType::U32,
            ElementType::F32,
            ElementType::C64,
            ElementType::S64,
            ElementType::U64,
            ElementType::F64,
            ElementType::C128,
            ElementType::F8E4M3Fn,
            ElementType::F8E4M3B11Fnuz,
            ElementType::F8E4M3Fnuz,
            ElementType::F8E5M2,
            ElementType::F8E5M2Fnuz,
            ElementType::S4,
            ElementType::U4,
            ElementType::S2,
            ElementType::U2,
            ElementType::F4E2M1Fn,
        ] {
            let packed = et.pack_from_f64_slice(&[0.0, 2.0, 3.0, 4.0]);
            let unpacked = et.unpack_to_f64_vec(&packed);
            assert_eq!(unpacked.len(), 4);
            assert_eq!(unpacked.first().copied(), Some(0.0));
            if matches!(
                et,
                ElementType::S8
                    | ElementType::U8
                    | ElementType::S16
                    | ElementType::U16
                    | ElementType::S32
                    | ElementType::U32
                    | ElementType::S64
                    | ElementType::U64
                    | ElementType::F16
                    | ElementType::Bf16
                    | ElementType::F32
                    | ElementType::F64
                    | ElementType::C64
                    | ElementType::C128
                    | ElementType::S4
                    | ElementType::U4
            ) {
                assert_eq!(unpacked, vec![0.0, 2.0, 3.0, 4.0]);
            }
        }

        for signed_et in [
            ElementType::S4,
            ElementType::S8,
            ElementType::S16,
            ElementType::S32,
            ElementType::S64,
            ElementType::F16,
            ElementType::Bf16,
            ElementType::F32,
            ElementType::F64,
        ] {
            let neg_packed = signed_et.pack_from_f64_slice(&[-2.0, -1.0, 0.0, 1.0]);
            let neg_unpacked = signed_et.unpack_to_f64_vec(&neg_packed);
            assert_eq!(neg_unpacked, vec![-2.0, -1.0, 0.0, 1.0]);
        }

        let f16_nan = F16Scalar::from_f32(f32::NAN);
        assert!(ElementType::f16_bits_to_f32(f16_nan.to_bits()).is_nan());
        let bf16_inf = Bf16Scalar::from_f32(f32::INFINITY);
        assert!(ElementType::bf16_bits_to_f32(bf16_inf.to_bits()).is_infinite());

        assert!(ElementType::S64.is_integer());
        assert!(!ElementType::S64.is_unsigned_integer());
        assert!(ElementType::U64.is_integer());
        assert!(ElementType::U64.is_unsigned_integer());
        assert!(!ElementType::F32.is_integer());
        assert!(!ElementType::F32.is_unsigned_integer());

        // Verify exact 64-bit integer round-trip above 2^53 where f64 loses precision
        let large_s64 = [
            0x7FFF_FFFF_FFFF_FFFE_i64,
            0x7FFF_FFFF_FFFF_FFFF_i64,
            -0x7FFF_FFFF_FFFF_FFFD_i64,
            0x0020_0000_0000_0001_i64,
        ];
        let packed_s64 = ElementType::S64.pack_from_i64_slice(&large_s64);
        assert_eq!(ElementType::S64.unpack_to_i64_vec(&packed_s64), large_s64);

        let unsigned_samples = [0x7FFF_FFFF_FFFF_FFFF_i64, -1_i64];
        let unsigned_bytes = ElementType::U64.pack_from_i64_slice(&unsigned_samples);
        assert_eq!(
            ElementType::U64.unpack_to_i64_vec(&unsigned_bytes),
            unsigned_samples
        );

        for int_et in [
            ElementType::Pred,
            ElementType::U2,
            ElementType::S2,
            ElementType::U4,
            ElementType::S4,
            ElementType::U8,
            ElementType::S8,
            ElementType::U16,
            ElementType::S16,
            ElementType::U32,
            ElementType::S32,
            ElementType::F32,
        ] {
            let b = int_et.pack_from_i64_slice(&[0, 1, 2, 1]);
            let u = int_et.unpack_to_i64_vec(&b);
            assert_eq!(u.len(), 4);
            assert_eq!(u.first().copied(), Some(0));
            assert_eq!(u.get(1).copied(), Some(1));
        }

        let unsigned_vals = [
            i128::from(u64::MAX),
            i128::from(u64::MAX - 1),
            0x0020_0000_0000_0003_i128,
        ];
        let unsigned_packed = ElementType::U64.pack_from_i128_slice(&unsigned_vals);
        assert_eq!(
            ElementType::U64.unpack_to_i128_vec(&unsigned_packed),
            unsigned_vals
        );

        let signed_vals = [
            i128::from(i64::MIN + 1),
            i128::from(i64::MAX),
            -0x0020_0000_0000_0005_i128,
        ];
        let signed_packed = ElementType::S64.pack_from_i128_slice(&signed_vals);
        assert_eq!(
            ElementType::S64.unpack_to_i128_vec(&signed_packed),
            signed_vals
        );

        let complex_pairs = [(1.25, -2.5), (3.5, 4.0)];
        for cet in [ElementType::C64, ElementType::C128] {
            let cb = cet.pack_from_complex_slice(&complex_pairs);
            assert_eq!(cet.unpack_to_complex_vec(&cb), complex_pairs);
        }
        let real_b = ElementType::F64.pack_from_complex_slice(&complex_pairs);
        assert_eq!(
            ElementType::F64.unpack_to_complex_vec(&real_b),
            vec![(1.25, 0.0), (3.5, 0.0)]
        );

        // FP4 E2M1FN exact table & rounding thresholds + NaN/negative
        assert_eq!(ElementType::f32_to_f4e2m1fn_bits(f32::NAN), 0x07);
        for (sample, expected_val) in [
            (0.0_f32, 0.0_f32),
            (0.5, 0.5),
            (1.0, 1.0),
            (1.5, 1.5),
            (2.0, 2.0),
            (3.0, 3.0),
            (4.0, 4.0),
            (6.0, 6.0),
            (99.0, 6.0),
            (-1.5, -1.5),
        ] {
            let b = ElementType::f32_to_f4e2m1fn_bits(sample);
            assert_eq!(ElementType::f4e2m1fn_bits_to_f32(b), expected_val);
        }

        // FP8 E8M0FNU exact powers of two & NaN/Inf/zero
        assert!(ElementType::f8e8m0fnu_bits_to_f32(0xFF).is_nan());
        assert_eq!(ElementType::f32_to_f8e8m0fnu_bits(f32::NAN), 0xFF);
        assert_eq!(ElementType::f32_to_f8e8m0fnu_bits(-1.0), 0xFF);
        assert_eq!(ElementType::f32_to_f8e8m0fnu_bits(0.0), 0);
        assert_eq!(ElementType::f32_to_f8e8m0fnu_bits(f32::INFINITY), 254);
        let e8m0_four = ElementType::f32_to_f8e8m0fnu_bits(4.0);
        assert_eq!(ElementType::f8e8m0fnu_bits_to_f32(e8m0_four), 4.0);
        let e8m0_vec = ElementType::F8E8M0Fnu.pack_from_f64_slice(&[1.0, 2.0, 4.0, 8.0]);
        assert_eq!(
            ElementType::F8E8M0Fnu.unpack_to_f64_vec(&e8m0_vec),
            vec![1.0, 2.0, 4.0, 8.0]
        );

        // FP8 *FNUZ (NaN = 0x80, zero = 0x00, subnormal, normal, overflow, Inf)
        for (enc_fn, dec_fn) in [
            (
                ElementType::f32_to_f8e4m3fnuz_bits as fn(f32) -> u8,
                ElementType::f8e4m3fnuz_bits_to_f32 as fn(u8) -> f32,
            ),
            (
                ElementType::f32_to_f8e4m3b11fnuz_bits,
                ElementType::f8e4m3b11fnuz_bits_to_f32,
            ),
            (
                ElementType::f32_to_f8e5m2fnuz_bits,
                ElementType::f8e5m2fnuz_bits_to_f32,
            ),
        ] {
            assert_eq!(enc_fn(f32::NAN), 0x80);
            assert!(dec_fn(0x80).is_nan());
            assert_eq!(enc_fn(0.0), 0x00);
            assert_eq!(dec_fn(0x00), 0.0);
            assert_eq!(enc_fn(1e-30), 0x00);
            let inf_code = enc_fn(f32::INFINITY);
            assert!(dec_fn(inf_code) > 0.0);
            let neg_inf_code = enc_fn(f32::NEG_INFINITY);
            assert!(dec_fn(neg_inf_code) < 0.0);
            let huge_code = enc_fn(1e20);
            assert_eq!(huge_code, inf_code);
            let one_code = enc_fn(1.5);
            assert!((dec_fn(one_code) - 1.5).abs() < 0.25);
        }
        // Subnormal FNUZ branch (both sub == 0 and sub > 0)
        let sub_b = ElementType::f32_to_f8e4m3fnuz_bits(0.002);
        assert!(ElementType::f8e4m3fnuz_bits_to_f32(sub_b) > 0.0);
        // Tiny subnormal rounding down to 0 inside `min_subnormal * 0.5 <= a < min_normal` if sub==0, or direct decode
        assert!(ElementType::f8e4m3fnuz_bits_to_f32(0x01) > 0.0);

        // Stochastic rounding (NaN/Inf preservation + finite dithering across all types)
        assert!(
            ElementType::bf16_bits_to_f32(ElementType::f32_to_bf16_stochastic(f32::NAN, 0xFFFF))
                .is_nan()
        );
        assert!(
            ElementType::f16_bits_to_f32(ElementType::f32_to_f16_stochastic(f32::NAN, 0xFFFF))
                .is_nan()
        );
        assert_eq!(ElementType::f32_to_f16_stochastic(0.0, 0x1234), 0);
        for st_et in [
            ElementType::Bf16,
            ElementType::F16,
            ElementType::F8E4M3Fn,
            ElementType::F8E4M3Fnuz,
            ElementType::F8E5M2,
            ElementType::F4E2M1Fn,
            ElementType::F32,
            ElementType::Invalid,
        ] {
            let sp = st_et.pack_from_f64_slice_stochastic(&[1.125, -2.25, 0.0], 42);
            let su = st_et.unpack_to_f64_vec(&sp);
            assert_eq!(su.len(), 3);
        }

        // Sub-byte dense packing & unpacking (2-bit 4/byte, 4-bit 2/byte, and byte-aligned fallback)
        let s2_vals = [-2.0, -1.0, 0.0, 1.0, -1.0];
        let s2_dense = ElementType::S2.pack_subbyte_dense(&s2_vals);
        assert_eq!(s2_dense.len(), 2);
        assert_eq!(ElementType::S2.unpack_subbyte_dense(&s2_dense, 5), s2_vals);

        let u2_vals = [0.0, 1.0, 2.0, 3.0];
        let u2_dense = ElementType::U2.pack_subbyte_dense(&u2_vals);
        assert_eq!(u2_dense.len(), 1);
        assert_eq!(ElementType::U2.unpack_subbyte_dense(&u2_dense, 4), u2_vals);

        let s4_vals = [-8.0, -1.0, 0.0, 7.0, 3.0];
        let s4_dense = ElementType::S4.pack_subbyte_dense(&s4_vals);
        assert_eq!(s4_dense.len(), 3);
        assert_eq!(ElementType::S4.unpack_subbyte_dense(&s4_dense, 5), s4_vals);

        let fp4_vals = [0.0, 0.5, -1.5, 6.0];
        let fp4_dense = ElementType::F4E2M1Fn.pack_subbyte_dense(&fp4_vals);
        assert_eq!(fp4_dense.len(), 2);
        assert_eq!(
            ElementType::F4E2M1Fn.unpack_subbyte_dense(&fp4_dense, 4),
            fp4_vals
        );

        let float32_packed = ElementType::F32.pack_subbyte_dense(&[1.0, 2.0]);
        assert_eq!(
            ElementType::F32.unpack_subbyte_dense(&float32_packed, 2),
            vec![1.0, 2.0]
        );

        assert_eq!(ElementType::Bf16.to_xla_primitive_type(), 16);
        assert_eq!(ElementType::Tuple.to_xla_primitive_type(), 13);
        assert_eq!(ElementType::Token.to_xla_primitive_type(), 17);
        for raw_code in 0..=28 {
            if let Ok(et) = ElementType::from_raw(raw_code) {
                let xla_pt = et.to_xla_primitive_type();
                assert_eq!(xla_pt == 0, et == ElementType::Invalid);
            }
        }

        assert_eq!(E8m0BlockExponent::ONE.to_f32_scale(), 1.0_f32);
        assert!(E8m0BlockExponent::NAN.to_f32_scale().is_nan());
        assert_eq!(E8m0BlockExponent::from_block_max_abs(0.0, 6.0).as_u8(), 0);
        assert_eq!(
            E8m0BlockExponent::from_block_max_abs(f32::NAN, 6.0),
            E8m0BlockExponent::NAN
        );
        assert_eq!(
            E8m0BlockExponent::from_block_max_abs(6.0, 0.0),
            E8m0BlockExponent::NAN
        );
        assert_eq!(
            E8m0BlockExponent::from_block_max_abs(6.0, 6.0),
            E8m0BlockExponent::ONE
        );
        let up_exp = E8m0BlockExponent::from_block_max_abs(9.0, 6.0);
        assert_eq!(up_exp.to_f32_scale(), 2.0_f32);
        let tiny_exp = E8m0BlockExponent::from_block_max_abs(1.0e-40_f32, 6.0);
        assert_eq!(tiny_exp.as_u8(), 0);
        assert_eq!(u8::from(E8m0BlockExponent::from(127_u8)), 127);
        assert_ne!(up_exp.to_string(), "");

        let fp4_pair = Fp4E2m1PairByte::from_f32_pair(1.5_f32, -3.0_f32);
        assert_eq!(fp4_pair.to_f32_pair(), (1.5_f32, -3.0_f32));
        assert_eq!(
            u8::from(Fp4E2m1PairByte::from(fp4_pair.as_u8())),
            fp4_pair.as_u8()
        );
        assert_ne!(fp4_pair.to_string(), "");

        assert_eq!(MxScalingBlockSize::default().as_usize(), 32);
        assert_eq!(
            MxScalingBlockSize::from_block_len(32),
            Ok(MxScalingBlockSize::Block32OcpMxV1)
        );
        assert_eq!(
            MxScalingBlockSize::from_block_len(64),
            Ok(MxScalingBlockSize::Block64IronwoodWide)
        );
        assert!(MxScalingBlockSize::from_block_len(16).is_err());
        assert_ne!(MxScalingBlockSize::Block64IronwoodWide.to_string(), "");

        // Phase 5 §8.1: `IronwoodMxBlockScalePort` (`Block32OcpMxV1` & `Block64IronwoodWide` across
        // `F4E2M1Fn`, `F8E4M3Fn`, `F8E5M2`, non-finite NaN scale, and validation error branches)
        let scaler = DefaultIronwoodMxBlockScaler;
        for bsz in [
            MxScalingBlockSize::Block32OcpMxV1,
            MxScalingBlockSize::Block64IronwoodWide,
        ] {
            let n = bsz.as_usize();
            let mut sample = Vec::with_capacity(n);
            for i in 0..n {
                sample.push(if (i & 1) == 0 { 1.5_f32 } else { -3.0_f32 });
            }
            for dt in [
                ElementType::F4E2M1Fn,
                ElementType::F8E4M3Fn,
                ElementType::F8E5M2,
            ] {
                let q = scaler
                    .quantize_f32_to_mx_blocks(&sample, dt, bsz)
                    .ok()
                    .unwrap_or_else(|| QuantizedMxTensorSlab {
                        element_type: dt,
                        block_size: bsz,
                        element_count: 0,
                        packed_elements: Vec::new(),
                        block_exponents: Vec::new(),
                    });
                assert_eq!(q.block_exponents.len(), 1);
                let dq = scaler
                    .dequantize_mx_blocks_to_f32(&q.packed_elements, &q.block_exponents, dt, bsz)
                    .unwrap_or_default();
                assert_eq!(dq, sample);
            }
        }
        let mut nan_blk = vec![1.0_f32; 32];
        if let Some(first_slot) = nan_blk.first_mut() {
            *first_slot = f32::NAN;
        }
        let nan_q = scaler.quantize_f32_to_mx_blocks(
            &nan_blk,
            ElementType::F4E2M1Fn,
            MxScalingBlockSize::Block32OcpMxV1,
        );
        assert!(nan_q.is_ok_and(|q| q.block_exponents == vec![E8m0BlockExponent::NAN]));
        assert!(
            scaler
                .quantize_f32_to_mx_blocks(
                    &[1.0_f32; 32],
                    ElementType::F32,
                    MxScalingBlockSize::Block32OcpMxV1,
                )
                .is_err()
        );
        assert!(
            scaler
                .quantize_f32_to_mx_blocks(
                    &[],
                    ElementType::F4E2M1Fn,
                    MxScalingBlockSize::Block32OcpMxV1,
                )
                .is_err()
        );
        assert!(
            scaler
                .quantize_f32_to_mx_blocks(
                    &[1.0_f32; 17],
                    ElementType::F4E2M1Fn,
                    MxScalingBlockSize::Block32OcpMxV1,
                )
                .is_err()
        );
        assert!(
            scaler
                .dequantize_mx_blocks_to_f32(
                    &[],
                    &[],
                    ElementType::F4E2M1Fn,
                    MxScalingBlockSize::Block32OcpMxV1,
                )
                .is_err()
        );
        assert!(
            scaler
                .dequantize_mx_blocks_to_f32(
                    &[0_u8; 7],
                    &[E8m0BlockExponent::ONE],
                    ElementType::F4E2M1Fn,
                    MxScalingBlockSize::Block32OcpMxV1,
                )
                .is_err()
        );
        assert!(
            scaler
                .dequantize_mx_blocks_to_f32(
                    &[0_u8; 32],
                    &[E8m0BlockExponent::ONE],
                    ElementType::F32,
                    MxScalingBlockSize::Block32OcpMxV1,
                )
                .is_err()
        );
        assert_eq!(
            E8m0BlockExponent::from_block_max_abs(f32::INFINITY, 6.0),
            E8m0BlockExponent::NAN
        );
        assert!(
            scaler
                .verify_ironwood_silicon_parity(
                    "ironwood_fp4_dot",
                    ElementType::F4E2M1Fn,
                    MxScalingBlockSize::Block32OcpMxV1,
                    &[1.0_f32, 2.0],
                    &[1.0_f32, 2.0],
                    1.0e-6,
                )
                .is_ok_and(|d| d == 0.0)
        );
        assert!(matches!(
            scaler.verify_ironwood_silicon_parity(
                "ironwood_fp4_dot",
                ElementType::F32,
                MxScalingBlockSize::Block32OcpMxV1,
                &[1.0_f32],
                &[1.0_f32],
                1.0e-6,
            ),
            Err(LibTpuError::IronwoodMxBlockScaleError(_))
        ));
        assert!(matches!(
            scaler.verify_ironwood_silicon_parity(
                "ironwood_fp4_dot",
                ElementType::F4E2M1Fn,
                MxScalingBlockSize::Block32OcpMxV1,
                &[1.0_f32],
                &[1.0_f32, 2.0],
                1.0e-6,
            ),
            Err(LibTpuError::IronwoodHardwareSiliconParityError(_))
        ));
        assert!(
            scaler
                .verify_ironwood_silicon_parity(
                    "ironwood_fp4_dot",
                    ElementType::F4E2M1Fn,
                    MxScalingBlockSize::Block32OcpMxV1,
                    &[1.0_f32, 2.0],
                    &[1.25_f32, 2.0],
                    0.5,
                )
                .is_ok_and(|d| (d - 0.25).abs() < 1.0e-6)
        );
        assert!(matches!(
            scaler.verify_ironwood_silicon_parity(
                "ironwood_mxfp8_dot",
                ElementType::F8E4M3Fn,
                MxScalingBlockSize::Block64IronwoodWide,
                &[1.0_f32, f32::NAN],
                &[1.0_f32, 2.0],
                1.0e-6,
            ),
            Err(LibTpuError::IronwoodHardwareSiliconParityError(_))
        ));
    }
}
