//! OCP Microscaling (`MX` v1.0) & `TPU7x` (`Ironwood`) block-scaled `FP4`/`MXFP8` (`F8E8M0FNU`) codecs.

use super::ElementType;
use crate::error::{LibTpuError, LibTpuResult};
use derive_more::{Display, From, Into};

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
    ///
    /// mapping `0xFF` to quiet `NaN` and `0x00` to `2^-127` (`f32` subnormal `0x0040_0000`).
    #[must_use]
    pub fn to_f32_scale(self) -> f32 {
        ElementType::f8e8m0fnu_bits_to_f32(self.0)
    }

    /// Computes the OCP MX v1.0 shared [`E8m0BlockExponent`] for a block whose maximum absolute value is `max_abs` relative to the target payload format's maximum finite
    ///
    /// normal (`elem_max_normal`, e.g. `6.0` for `F4E2M1FN`, `448.0` for `F8E4M3FN`).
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

/// Hardware rounding discipline for `TPU7x` (`Ironwood`, `PCIe 0x1ae0:0x0076`) OCP MX `FP4`/`MXFP8`
/// quantization (`IronwoodStochasticRoundingMode`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Display)]
pub enum IronwoodStochasticRoundingMode {
    /// Deterministic IEEE-754 round-to-nearest-even (`RNE`).
    #[default]
    #[display("rne")]
    RoundNearestEven,
    /// Hardware `ThreeFry`-seeded 16-bit PRNG stochastic rounding (`SR`) dither before MX quantization.
    #[display("sr_threefry32({seed:#010x})")]
    StochasticThreeFry32 {
        /// 32-bit hardware `VPU` `SR` PRNG seed word.
        seed: u32,
    },
}

impl IronwoodStochasticRoundingMode {
    /// Applies deterministic `SR` sub-ULP dither to a block-normalized `scaled_val` when
    /// [`Self::StochasticThreeFry32`] is active, or returns `scaled_val` unchanged under `RNE`.
    ///
    /// # Arguments
    ///
    /// * `self` - Active [`IronwoodStochasticRoundingMode`].
    /// * `scaled_val` - Block-normalized `f32` value (`src_val / e8m0_scale`).
    /// * `lane_index` - Logical element index mixing into the per-lane PRNG state.
    /// * `dither_quantum` - Format half-step quantum (`0.25` for `F4E2M1FN`, `1/16` for `F8E4M3FN`, `1/8` for `F8E5M2`).
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn apply_scaled_dither(
        self,
        scaled_val: f32,
        lane_index: usize,
        dither_quantum: f32,
    ) -> f32 {
        match self {
            Self::RoundNearestEven => scaled_val,
            Self::StochasticThreeFry32 { seed } => {
                if !scaled_val.is_finite() || scaled_val == 0.0_f32 {
                    return scaled_val;
                }
                let lane_u32 = u32::try_from(lane_index).unwrap_or(u32::MAX);
                let mut h = seed ^ lane_u32.wrapping_mul(0x9E37_79B9);
                h ^= h >> 16;
                h = h.wrapping_mul(0x85EB_CA6B);
                h ^= h >> 13;
                let u_centered =
                    f32::from((h & 0xFFFF) as u16).mul_add(1.0_f32 / 65_536.0_f32, -0.5_f32);
                u_centered.mul_add(dither_quantum, scaled_val)
            }
        }
    }
}

/// `TPU7x` (`Ironwood`) `SparseCore V3` (`24`-byte `SCS`/`TEC`) sort-and-deduplicate hardware
/// descriptor validated prior to `gfc`/`iwc` doorbell execution (`IronwoodSparseCoreV3SortDedupDescriptor`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct IronwoodSparseCoreV3SortDedupDescriptor {
    /// Logical Cloud TPU device ordinal (`0..N`).
    pub device_id: u32,
    /// Observed 16-bit `PCIe` Device ID (`0x0076` for physical `TPU7x` `Ironwood`).
    pub pcie_device_id: u16,
    /// Active `SparseCore V3` subcore count (`1..=4`).
    pub active_subcores: u8,
    /// Hardware VLIW `SCS`/`TEC` bundle byte width (`24` bytes on `SparseCore V3`).
    pub v3_bundle_bytes: u8,
    /// Vocabulary row capacity in physical `HBM3e` (`> 0`).
    pub vocabulary_rows: u64,
    /// Active COO token ID count routed through the hardware radix sort/dedup engine (`<= 65_536`).
    pub coo_input_ids: u32,
    /// Sampled 64-bit BAR2 `GFC_IWC_STATUS_CSR` register (`bit 0 = READY`, `0xDEAD_0000` = trap).
    pub gfc_iwc_status_csr: u64,
}

impl IronwoodSparseCoreV3SortDedupDescriptor {
    /// Canonical `PCIe` Device ID for physical Google Cloud `TPU7x` (`Ironwood`, `0x1ae0:0x0076`).
    pub const EXPECTED_IRONWOOD_PCIE_DEVICE_ID: u16 = 0x0076;
    /// Canonical `SparseCore V3` bundle width in bytes (`24`).
    pub const EXPECTED_SC_V3_BUNDLE_BYTES: u8 = 24;

    /// Validates this `SparseCore V3` sort/dedup descriptor against `TPU7x` (`0x0076`) hardware
    /// invariants and `GFC_IWC_STATUS_CSR` trap bits.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::IronwoodPhysicalSiliconBringUpError`] if `pcie_device_id != 0x0076`,
    /// `v3_bundle_bytes != 24`, `active_subcores` is outside `1..=4`, `vocabulary_rows == 0`,
    /// `coo_input_ids == 0` or `> 65_536`, or `gfc_iwc_status_csr` indicates a hardware trap or unready state.
    pub fn validate_for_ironwood_silicon(&self) -> LibTpuResult<()> {
        validate_ironwood_silicon_csr_status(
            self.device_id,
            self.pcie_device_id,
            "sparsecore_v3_sort_dedup",
            u16::from(self.v3_bundle_bytes),
            self.gfc_iwc_status_csr,
        )?;
        if self.v3_bundle_bytes != Self::EXPECTED_SC_V3_BUNDLE_BYTES
            || self.active_subcores == 0
            || self.active_subcores > 4
            || self.vocabulary_rows == 0
            || self.coo_input_ids == 0
            || self.coo_input_ids > 65_536
        {
            return Err(LibTpuError::ironwood_physical_silicon_bring_up_error(
                self.device_id,
                self.pcie_device_id,
                "sparsecore_v3_sort_dedup",
                u16::from(self.v3_bundle_bytes),
                self.gfc_iwc_status_csr,
                format!(
                    "Invalid Ironwood SparseCore V3 sort/dedup descriptor: bundle_bytes={} \
                     subcores={} vocab_rows={} coo_ids={}",
                    self.v3_bundle_bytes,
                    self.active_subcores,
                    self.vocabulary_rows,
                    self.coo_input_ids
                ),
            ));
        }
        Ok(())
    }
}

/// Validates physical `TPU7x` (`Ironwood`, `PCIe 0x1ae0:0x0076`) `PCIe` identity and `gfc`/`iwc`
/// BAR2 status CSR trap bits prior to OCP MX `E8M0` or `SparseCore V3` hardware VLIW launch.
///
/// # Arguments
///
/// * `device_id` - Target logical Cloud TPU device ordinal.
/// * `pcie_device_id` - Observed 16-bit `PCIe` Device ID (`0x0076` required).
/// * `mx_format` - Active microscaling / descriptor format tag (`"f4e2m1fn"`, `"f8e4m3fn"`, `"f8e5m2"`, etc.).
/// * `block_size` - Active microscaling block size (`32` or `64`) or V3 bundle byte width (`24`).
/// * `gfc_iwc_status_csr` - Sampled 64-bit `gfc`/`iwc` hardware status CSR (`bit 0 = READY`, `bits 31..16 = TRAP`).
///
/// # Errors
///
/// Returns [`LibTpuError::IronwoodPhysicalSiliconBringUpError`] if `pcie_device_id != 0x0076`,
/// `(gfc_iwc_status_csr & 0x1) == 0`, or any trap bit in `0xFFFF_0000` is asserted.
pub fn validate_ironwood_silicon_csr_status(
    device_id: u32,
    pcie_device_id: u16,
    mx_format: &'static str,
    block_size: u16,
    gfc_iwc_status_csr: u64,
) -> LibTpuResult<()> {
    if pcie_device_id != IronwoodSparseCoreV3SortDedupDescriptor::EXPECTED_IRONWOOD_PCIE_DEVICE_ID {
        return Err(LibTpuError::ironwood_physical_silicon_bring_up_error(
            device_id,
            pcie_device_id,
            mx_format,
            block_size,
            gfc_iwc_status_csr,
            format!(
                "Expected TPU7x Ironwood PCIe device ID 0x0076, observed {pcie_device_id:#06x}"
            ),
        ));
    }
    if (gfc_iwc_status_csr & 0xFFFF_0000) != 0 || (gfc_iwc_status_csr & 0x1) == 0 {
        return Err(LibTpuError::ironwood_physical_silicon_bring_up_error(
            device_id,
            pcie_device_id,
            mx_format,
            block_size,
            gfc_iwc_status_csr,
            format!(
                "Ironwood gfc/iwc hardware CSR trap or unready status: {gfc_iwc_status_csr:#018x}"
            ),
        ));
    }
    Ok(())
}

/// Packed OCP Microscaling (`MX` v1.0) / `TPU7x` (`Ironwood`) block-quantized payload pairing element bytes (`F4E2M1FN`, `F8E4M3FN`,
///
/// or `F8E5M2`) with per-block [`E8m0BlockExponent`] scales (`QuantizedMxTensorSlab`).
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

    /// Quantizes a contiguous `f32` slice into `32`- or `64`-element OCP MX blocks with shared
    /// [`E8m0BlockExponent`] (`F8E8M0FNU`) scales under an explicit [`IronwoodStochasticRoundingMode`].
    ///
    /// # Arguments
    ///
    /// * `src_f32` - Contiguous `f32` input slice (length must be a positive multiple of `block_size`).
    /// * `target_dtype` - Quantized element type (`F4E2M1Fn`, `F8E4M3Fn`, or `F8E5M2`).
    /// * `block_size` - [`MxScalingBlockSize`] (`Block32OcpMxV1` or `Block64IronwoodWide`).
    /// * `rounding_mode` - Deterministic `RNE` or hardware `ThreeFry` Stochastic Rounding (`SR`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::IronwoodMxBlockScaleError`] if `target_dtype` is unsupported or
    /// `src_f32.len()` is empty or not divisible by `block_size`.
    fn quantize_f32_to_mx_blocks_with_rounding(
        &self,
        src_f32: &[f32],
        target_dtype: ElementType,
        block_size: MxScalingBlockSize,
        rounding_mode: IronwoodStochasticRoundingMode,
    ) -> LibTpuResult<QuantizedMxTensorSlab> {
        if rounding_mode == IronwoodStochasticRoundingMode::RoundNearestEven {
            return self.quantize_f32_to_mx_blocks(src_f32, target_dtype, block_size);
        }
        let bsize = block_size.as_usize();
        let (dtype_name, max_normal) = DefaultIronwoodMxBlockScaler::mx_dtype_max_normal(
            target_dtype,
            block_size,
            src_f32.len(),
        )?;
        if src_f32.is_empty() || (src_f32.len() % bsize) != 0 {
            return Err(LibTpuError::ironwood_mx_block_scale_error(
                dtype_name,
                "f8e8m0fnu",
                u16::try_from(bsize).unwrap_or(32),
                src_f32.len(),
                vec![src_f32.len() / bsize],
                format!(
                    "MX SR input length {} must be a positive multiple of block_size {bsize}",
                    src_f32.len()
                ),
            ));
        }
        let quantum = match target_dtype {
            ElementType::F4E2M1Fn => 0.25_f32,
            ElementType::F8E4M3Fn => 0.0625_f32,
            _ => 0.125_f32,
        };
        let mut dithered = Vec::with_capacity(src_f32.len());
        for (blk_idx, block) in src_f32.chunks_exact(bsize).enumerate() {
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
            let scale = exp.to_f32_scale();
            if scale.is_finite() {
                let inv = 1.0_f32 / scale;
                for (lane, &v) in block.iter().enumerate() {
                    let d = rounding_mode
                        .apply_scaled_dither(v * inv, blk_idx * bsize + lane, quantum)
                        .clamp(-max_normal, max_normal);
                    dithered.push(d * scale);
                }
            } else {
                dithered.extend_from_slice(block);
            }
        }
        self.quantize_f32_to_mx_blocks(&dithered, target_dtype, block_size)
    }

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

    /// Verifies physical or emulated `TPU7x` (`Ironwood`, `0x1ae0:0x0076`) `FP4`/`MXFP8` output parity between `silicon_f32` and `reference_f32` within `allowed_max_diff`,
    ///
    /// returning the observed `Max |Δ|`.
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
