//! Bulk little-endian `f64`, exact `i64`/`i128`, and `Complex64`/`C128` tensor buffer pack/unpack codecs.

use super::{Bf16Scalar, ElementType, F16Scalar};

impl ElementType {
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

    /// Unpacks a raw little-endian byte buffer of this [`ElementType`] into exact 64-bit two's-complement `i64` values without any intermediate `f64` conversion (preserving
    ///
    /// all 64 bits for `S64` and `U64`).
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

    /// Unpacks a raw little-endian byte buffer of this [`ElementType`] into exact 128-bit signed `i128` values so both `S64` (`i64::MIN..=i64::MAX`) and `U64` (`0..=u64::MAX`)
    ///
    /// retain full signedness and 64-bit precision without overflow or `f64` precision loss.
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
