//! Low-precision `BF16`, `F16`, `FP8` (`E4M3`/`E5M2`/`FNUZ`), `MXFP4` (`E2M1FN`), `E8M0`, stochastic rounding, and sub-byte packing.

use super::ElementType;

impl ElementType {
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

    /// Packs sub-byte elements (`S2`/`U2` at 4 per byte, `S4`/`U4`/`F4E2M1Fn` at 2 per byte) into bit-packed TPU lane bytes;
    ///
    /// delegates byte-aligned types to [`Self::pack_from_f64_slice`].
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

    /// Unpacks bit-packed sub-byte TPU lane bytes (`S2`/`U2` 4 per byte, `S4`/`U4`/`F4E2M1Fn` 2 per byte) into `element_count` scalar `f64` values;
    ///
    /// delegates byte-aligned types to [`Self::unpack_to_f64_vec`].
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
}
