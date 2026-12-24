//! Host SIMD micro-kernel geometry (`AMX`, `AVX-512`, `BFMMLA`), NUMA topology, and telemetry anchors.

use super::{PhysicalCoreCount, PmuCycleCount, TpuGeneration};
use crate::error::{LibTpuError, LibTpuResult};
use derive_more::{Display, From, Into};

/// Maximum valid Intel `AMX` `LDTILECFG` palette identifier (`1`).
pub const MAX_AMX_TILE_PALETTE_ID: u8 = 1;

/// Maximum valid Intel `AMX` `tmm` register index (`7`, covering `tmm0..tmm7`).
pub const MAX_AMX_TILE_REG_INDEX: u8 = 7;

/// Maximum valid Intel `AMX` tile row count (`16` rows).
pub const MAX_AMX_TILE_ROWS: u8 = 16;

/// Maximum valid Intel `AMX` bytes per tile row (`64` bytes = `32` `BF16` elements).
pub const MAX_AMX_TILE_ROW_BYTES: u16 = 64;

/// Intel `AMX` `LDTILECFG` palette identifier (`AmxTilePaletteId`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("amx_palette_{_0}")]
pub struct AmxTilePaletteId(pub u8);

impl AmxTilePaletteId {
    /// Validates an Intel `AMX` palette identifier (`0..=1`).
    ///
    /// # Arguments
    ///
    /// * `palette_id` - Candidate AMX palette ID (`0` = cleared/released, `1` = standard 8-tile palette).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::AmxTileConfigurationError`] if `palette_id > MAX_AMX_TILE_PALETTE_ID`.
    pub fn new(palette_id: u8) -> LibTpuResult<Self> {
        if palette_id > MAX_AMX_TILE_PALETTE_ID {
            return Err(LibTpuError::amx_tile_configuration_error(
                0,
                palette_id,
                0,
                0,
                0,
                None,
                format!("AMX palette_id {palette_id} exceeds {MAX_AMX_TILE_PALETTE_ID}"),
            ));
        }
        Ok(Self(palette_id))
    }

    /// Returns the raw 8-bit palette identifier.
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self.0
    }
}

/// Checked Intel `AMX` tile row count (`1..=16`, `AmxTileRowCount`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("{_0}_rows")]
pub struct AmxTileRowCount(pub u8);

impl AmxTileRowCount {
    /// Validates an Intel `AMX` tile row count (`1..=16`).
    ///
    /// # Arguments
    ///
    /// * `rows` - Candidate tile row count.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::AmxTileConfigurationError`] if `rows == 0 || rows > MAX_AMX_TILE_ROWS`.
    pub fn new(rows: u8) -> LibTpuResult<Self> {
        if rows == 0 || rows > MAX_AMX_TILE_ROWS {
            return Err(LibTpuError::amx_tile_configuration_error(
                0,
                1,
                0,
                rows,
                0,
                None,
                format!("AMX tile rows {rows} outside 1..={MAX_AMX_TILE_ROWS}"),
            ));
        }
        Ok(Self(rows))
    }

    /// Returns the tile row count as `u8`.
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self.0
    }
}

/// Checked Intel `AMX` byte stride per tile row (`1..=64`, `AmxTileRowBytes`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("{_0}_row_bytes")]
pub struct AmxTileRowBytes(pub u16);

impl AmxTileRowBytes {
    /// Validates an Intel `AMX` tile row byte width (`1..=64`, multiple of `4` for `BF16` pairs / `F32`).
    ///
    /// # Arguments
    ///
    /// * `bytes_per_row` - Candidate byte count per tile row.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::AmxTileConfigurationError`] if `bytes_per_row == 0`, `> 64`, or not 4-byte aligned.
    pub fn new(bytes_per_row: u16) -> LibTpuResult<Self> {
        if bytes_per_row == 0 || bytes_per_row > MAX_AMX_TILE_ROW_BYTES || (bytes_per_row & 3) != 0
        {
            return Err(LibTpuError::amx_tile_configuration_error(
                0,
                1,
                0,
                16,
                bytes_per_row,
                None,
                format!(
                    "AMX bytes_per_row {bytes_per_row} must be a non-zero multiple of 4 <= {MAX_AMX_TILE_ROW_BYTES}"
                ),
            ));
        }
        Ok(Self(bytes_per_row))
    }

    /// Returns the tile row width in bytes as `u16`.
    #[must_use]
    pub const fn as_u16(self) -> u16 {
        self.0
    }
}

bitflags::bitflags! {
    /// Linux `XSAVE` / `arch_prctl(ARCH_REQ_XCOMP_PERM)` permission flags for Intel `AMX` (`XfeatureTilePermissionFlags`).
    #[repr(transparent)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct XfeatureTilePermissionFlags: u64 {
        /// `XFEATURE_XTILECFG` (`bit 17`, `64`-byte tile configuration state).
        const XTILECFG = 1_u64 << 17;
        /// `XFEATURE_XTILEDATA` (`bit 18`, `8 KiB` `tmm0..tmm7` matrix register state).
        const XTILEDATA = 1_u64 << 18;
        /// Combined `XTILECFG | XTILEDATA` state required for `_tile_dpbf16ps`.
        const AMX_FULL = Self::XTILECFG.bits() | Self::XTILEDATA.bits();
    }
}

/// Checked `SparseCore` `SPMEM` scratchpad byte offset (`SpmemByteOffset`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("spmem+{_0:#x}")]
pub struct SpmemByteOffset(pub u32);

impl SpmemByteOffset {
    /// Returns the raw 32-bit `SPMEM` scratchpad byte offset.
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self.0
    }

    /// Checked addition returning [`LibTpuError::NumericOverflow`] on overflow.
    ///
    /// # Arguments
    ///
    /// * `rhs` - Right-hand `SPMEM` byte offset to add.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::NumericOverflow`] if `self.0 + rhs.0` overflows `u32`.
    pub const fn checked_add(self, rhs: Self) -> LibTpuResult<Self> {
        match self.0.checked_add(rhs.0) {
            Some(v) => Ok(Self(v)),
            None => Err(LibTpuError::NumericOverflow {
                context: "SpmemByteOffset",
            }),
        }
    }

    /// Checked subtraction returning [`LibTpuError::NumericOverflow`] on underflow.
    ///
    /// # Arguments
    ///
    /// * `rhs` - Right-hand `SPMEM` byte offset to subtract.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::NumericOverflow`] if `self.0 - rhs.0` underflows.
    pub const fn checked_sub(self, rhs: Self) -> LibTpuResult<Self> {
        match self.0.checked_sub(rhs.0) {
            Some(v) => Ok(Self(v)),
            None => Err(LibTpuError::NumericOverflow {
                context: "SpmemByteOffset",
            }),
        }
    }
}

impl TryFrom<u64> for SpmemByteOffset {
    type Error = LibTpuError;

    fn try_from(value: u64) -> LibTpuResult<Self> {
        u32::try_from(value)
            .map(Self)
            .map_err(|_| LibTpuError::NumericOverflow {
                context: "SpmemByteOffset",
            })
    }
}

/// Optical Circuit Switch (`OCS`) unit identifier for 3D twisted-torus multi-host pods (`OcsCircuitSwitchId`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("ocs_{_0}")]
pub struct OcsCircuitSwitchId(pub u16);

impl OcsCircuitSwitchId {
    /// Returns the raw 16-bit `OCS` switch identifier.
    #[must_use]
    pub const fn as_u16(self) -> u16 {
        self.0
    }
}

/// Checked host count in a multi-host Cloud TPU pod slice (`PodHostCount`, `>= 1`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("{_0}_hosts")]
pub struct PodHostCount(pub u32);

impl PodHostCount {
    /// Validates a non-zero pod host count (`>= 1`).
    ///
    /// # Arguments
    ///
    /// * `hosts` - Number of worker hosts in the pod slice.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `hosts == 0`.
    pub fn new(hosts: u32) -> LibTpuResult<Self> {
        if hosts == 0 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "pod_host_count",
                reason: String::from("PodHostCount must be >= 1"),
            });
        }
        Ok(Self(hosts))
    }

    /// Returns the host count as `u32`.
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self.0
    }
}

/// Generation-specific `TensorCore` VPU subnormal / denormal-flush hardware behavior (`VpuDenormalFlushMode`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Display)]
pub enum VpuDenormalFlushMode {
    /// Preserve full IEEE-754 gradual underflow subnormals (`0`, default host/reference mode).
    #[default]
    #[display("preserve_ieee_subnormals")]
    PreserveIeeeSubnormals = 0,
    /// Flush subnormal `f32`/`bf16` inputs and outputs (`|x| < 2^-126`) to canonical `+0.0` (`1`).
    #[display("flush_to_positive_zero")]
    FlushInputsAndOutputsToPositiveZero = 1,
    /// Flush subnormal magnitudes (`|x| < 2^-126`) to sign-preserving `±0.0` (`2`, `FTZ`/`DAZ`).
    #[display("flush_sign_preserving_zero")]
    FlushSignPreservingZero = 2,
}

impl VpuDenormalFlushMode {
    /// Decodes a raw 8-bit mode discriminant into [`VpuDenormalFlushMode`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw 8-bit mode value (`0..=2`).
    #[must_use]
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            1 => Self::FlushInputsAndOutputsToPositiveZero,
            2 => Self::FlushSignPreservingZero,
            _ => Self::PreserveIeeeSubnormals,
        }
    }

    /// Returns the raw 8-bit discriminant.
    #[must_use]
    pub const fn as_raw(self) -> u8 {
        self as u8
    }

    /// Selects the hardware-characterized [`VpuDenormalFlushMode`] for custom Pallas VPU ops on `generation`.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`TpuGeneration`] (`V2`..`V7x`).
    #[must_use]
    pub const fn for_pallas_vpu_generation(generation: TpuGeneration) -> Self {
        match generation {
            TpuGeneration::V2 | TpuGeneration::V3 => Self::FlushInputsAndOutputsToPositiveZero,
            TpuGeneration::V4 | TpuGeneration::V4Lite | TpuGeneration::V5e | TpuGeneration::V5p => {
                Self::FlushSignPreservingZero
            }
            TpuGeneration::V6e | TpuGeneration::V7x => Self::PreserveIeeeSubnormals,
        }
    }

    /// Applies this subnormal flush policy to an IEEE-754 `f32` scalar value.
    ///
    /// # Arguments
    ///
    /// * `val` - Input `f32` scalar.
    #[must_use]
    #[inline]
    pub const fn apply_f32(self, val: f32) -> f32 {
        let bits = val.to_bits();
        let exp_bits = (bits >> 23) & 0xFF;
        let mant_bits = bits & 0x007F_FFFF;
        if exp_bits == 0 && mant_bits != 0 {
            match self {
                Self::PreserveIeeeSubnormals => val,
                Self::FlushInputsAndOutputsToPositiveZero => 0.0_f32,
                Self::FlushSignPreservingZero => f32::from_bits(bits & 0x8000_0000),
            }
        } else {
            val
        }
    }
}

/// Strongly-typed Units-in-the-Last-Place (`ULP`) numerical tolerance bound (`UlpErrorBound`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("{_0}_ulp")]
pub struct UlpErrorBound(pub u32);

impl UlpErrorBound {
    /// Returns the raw 32-bit ULP bound.
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self.0
    }
}

/// Hardware BAR0 `PMU` CSR ring watermark slot occupancy (`PmuRingWatermarkSlots`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("{_0}_ring_slots")]
pub struct PmuRingWatermarkSlots(pub u32);

impl PmuRingWatermarkSlots {
    /// Returns the raw 32-bit `PMU` ring slot watermark count.
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self.0
    }
}

/// Numerator of the rational BAR0 `PMU` cycle-to-picosecond calibration factor (`PmuClockScaleNumerator`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("{_0}_ps_num")]
pub struct PmuClockScaleNumerator(pub u64);

impl PmuClockScaleNumerator {
    /// Standard picoseconds-per-millisecond constant (`1_000_000_000` ps = `1` ms, paired with `PllFrequencyKhz`).
    pub const PICOS_PER_MILLISECOND: Self = Self(1_000_000_000);

    /// Returns the raw 64-bit numerator.
    #[must_use]
    pub const fn as_u64(self) -> u64 {
        self.0
    }
}

/// Non-zero denominator of the rational BAR0 `PMU` cycle-to-picosecond calibration factor (`PmuClockScaleDenominator`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, Into)]
#[display("{_0}_khz_den")]
pub struct PmuClockScaleDenominator(pub u64);

impl PmuClockScaleDenominator {
    /// Validates a non-zero `PMU` clock scale denominator (typically `PllFrequencyKhz`).
    ///
    /// # Arguments
    ///
    /// * `denominator` - Non-zero PLL frequency or clock divider value.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::PmuSiliconRingCalibrationError`] if `denominator == 0`.
    pub fn new(denominator: u64) -> LibTpuResult<Self> {
        if denominator == 0 {
            return Err(LibTpuError::pmu_silicon_ring_calibration_error(
                0,
                "clock_divider",
                0,
                0,
                0,
                String::from("PmuClockScaleDenominator must be non-zero"),
            ));
        }
        Ok(Self(denominator))
    }

    /// Converts raw hardware `cycles` to calibrated picoseconds (`cycles * num / den`) using checked `u128` integer math.
    ///
    /// # Arguments
    ///
    /// * `cycles` - Sampled hardware [`PmuCycleCount`].
    /// * `numerator` - Rational [`PmuClockScaleNumerator`] (e.g. `PICOS_PER_MILLISECOND`).
    #[must_use]
    pub const fn cycles_to_picoseconds(
        self,
        cycles: PmuCycleCount,
        numerator: PmuClockScaleNumerator,
    ) -> u64 {
        if self.0 == 0 {
            return 0;
        }
        let scaled = (cycles.0 as u128).saturating_mul(numerator.0 as u128) / (self.0 as u128);
        if scaled > (u64::MAX as u128) {
            u64::MAX
        } else {
            #[allow(clippy::cast_possible_truncation)]
            let res = scaled as u64;
            res
        }
    }

    /// Returns the raw 64-bit non-zero denominator.
    #[must_use]
    pub const fn as_u64(self) -> u64 {
        self.0
    }
}

impl TryFrom<u64> for PmuClockScaleDenominator {
    type Error = LibTpuError;

    fn try_from(value: u64) -> LibTpuResult<Self> {
        Self::new(value)
    }
}

/// Spatial output partitioning policy across dual-`TensorCore` (`TC0` + `TC1`) chips (`TensorCoreSpatialSplitMode`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Display)]
pub enum TensorCoreSpatialSplitMode {
    /// Execute the entire contraction on `TC0` (`v5e` / `v6e` single-core chips or small shapes) (`0`).
    #[default]
    #[display("single_core_full_matrix")]
    SingleCoreFullMatrix = 0,
    /// Partition rows `M` evenly across `TC0` (`0..M/2`) and `TC1` (`M/2..M`) (`1`).
    #[display("dual_core_split_m")]
    DualCoreSplitM = 1,
    /// Partition columns `N` evenly across `TC0` (`0..N/2`) and `TC1` (`N/2..N`) (`2`).
    #[display("dual_core_split_n")]
    DualCoreSplitN = 2,
}

impl TensorCoreSpatialSplitMode {
    /// Selects the optimal [`TensorCoreSpatialSplitMode`] for `generation` and contraction extents `(m, n)`.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`TpuGeneration`].
    /// * `m` - Contraction output row dimension.
    /// * `n` - Contraction output column dimension.
    #[must_use]
    pub const fn select_for_contraction(generation: TpuGeneration, m: usize, n: usize) -> Self {
        let cores = generation.tensor_cores_per_chip();
        if cores < 2 || (m < 256 && n < 256) {
            Self::SingleCoreFullMatrix
        } else if m >= n {
            Self::DualCoreSplitM
        } else {
            Self::DualCoreSplitN
        }
    }

    /// Decodes a raw 8-bit discriminant into [`TensorCoreSpatialSplitMode`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw spatial split mode (`0..=2`).
    #[must_use]
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            1 => Self::DualCoreSplitM,
            2 => Self::DualCoreSplitN,
            _ => Self::SingleCoreFullMatrix,
        }
    }

    /// Returns the raw 8-bit discriminant of this [`TensorCoreSpatialSplitMode`].
    #[must_use]
    pub const fn as_raw(self) -> u8 {
        self as u8
    }
}

/// Outer worker-session Intel `AMX-BF16` (`tdpbf16ps`) hardware tile geometry (`AmxOuterTileGeometry`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Display)]
pub enum AmxOuterTileGeometry {
    /// Full `32x32x32` quad-tile block (`4` `16x16` `f32` accumulators `tmm0..tmm3`, `2,048` FMAs/step) (`0`).
    #[default]
    #[display("amx_32x32x32_full_quad")]
    Tile32x32x32FullQuad = 0,
    /// Half-row `16x32x32` dual-tile block (`2` `16x16` `f32` accumulators `tmm0..tmm1`, `1,024` FMAs/step) (`1`).
    #[display("amx_16x32x32_half_m")]
    Tile16x32x32HalfM = 1,
    /// Half-column `32x16x32` dual-tile block (`2` `16x16` `f32` accumulators `tmm0,tmm2`, `1,024` FMAs/step) (`2`).
    #[display("amx_32x16x32_half_n")]
    Tile32x16x32HalfN = 2,
    /// Software-pipelined `64x32x32` dual-quad block (`2` vertical `32x32` `A` strips reusing stationary `B` tiles in `tmm6..tmm7`, `4,096` FMAs/B-load) (`3`).
    #[display("amx_64x32x32_software_pipelined")]
    Tile64x32x32SoftwarePipelined = 3,
}

impl AmxOuterTileGeometry {
    /// Returns the `(MR, NR, KC_BF16_ELEMS)` tile dimensions for this [`AmxOuterTileGeometry`].
    #[must_use]
    pub const fn tile_dims_m_n_k(self) -> (usize, usize, usize) {
        match self {
            Self::Tile32x32x32FullQuad => (32, 32, 32),
            Self::Tile16x32x32HalfM => (16, 32, 32),
            Self::Tile32x16x32HalfN => (32, 16, 32),
            Self::Tile64x32x32SoftwarePipelined => (64, 32, 32),
        }
    }
}

/// Zero-spill `AMD Zen 4` / `AVX-512_BF16` (`_mm512_dpbf16_ps`) `zmm0..zmm31` tile geometry (`Avx512Bf16Zen4TileShape`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Display)]
pub enum Avx512Bf16Zen4TileShape {
    /// Two-pass `16x32` zero-spill `zmm` register block (`16` rows x `32` columns across `zmm0..zmm31`) (`0`).
    #[default]
    #[display("avx512_bf16_16x32_zero_spill")]
    Tile16x32ZeroSpillZmm = 0,
    /// Skinny-row `8x32` block (`16` `zmm` accumulators in `zmm0..zmm15` for `m <= 8`) (`1`).
    #[display("avx512_bf16_8x32_skinny_m")]
    Tile8x32SkinnyM = 1,
}

impl Avx512Bf16Zen4TileShape {
    /// Returns the `(MR, NR)` micro-kernel dimensions for this [`Avx512Bf16Zen4TileShape`].
    #[must_use]
    pub const fn tile_mr_nr(self) -> (usize, usize) {
        match self {
            Self::Tile16x32ZeroSpillZmm => (16, 32),
            Self::Tile8x32SkinnyM => (8, 32),
        }
    }
}

/// Zero-spill `ARMv8.6-A` `FEAT_BF16` (`vbfmmlaq_f32` `BFMMLA` `2x4x2`) NEON register quad geometry (`BfmmlaRegisterQuadShape`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Display)]
pub enum BfmmlaRegisterQuadShape {
    /// `8x16` register-resident block (`16` `2x2` `float32x4_t` quadrants in `v0..v15`, `28/32` NEON regs, `0` stack spills) (`0`).
    #[default]
    #[display("bfmmla_8x16_zero_spill")]
    Tile8x16ZeroSpill = 0,
    /// Skinny-row `4x16` block (`8` `2x2` `float32x4_t` quadrants in `v0..v7` for `m <= 4`) (`1`).
    #[display("bfmmla_4x16_skinny_m")]
    Tile4x16SkinnyM = 1,
}

impl BfmmlaRegisterQuadShape {
    /// Returns the `(MR, NR)` micro-kernel output dimensions for this [`BfmmlaRegisterQuadShape`].
    #[must_use]
    pub const fn tile_mr_nr(self) -> (usize, usize) {
        match self {
            Self::Tile8x16ZeroSpill => (8, 16),
            Self::Tile4x16SkinnyM => (4, 16),
        }
    }
}

/// Measured IEEE-1588 PTP host-to-OCS clock offset in signed nanoseconds (`PtpClockOffsetNs`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into,
)]
#[display("{_0}ns_ptp")]
pub struct PtpClockOffsetNs(pub i64);

impl PtpClockOffsetNs {
    /// Returns the signed nanosecond offset relative to the pod OCS reference clock.
    #[must_use]
    pub const fn as_i64(self) -> i64 {
        self.0
    }

    /// Returns the absolute skew magnitude in unsigned nanoseconds.
    #[must_use]
    pub const fn abs_skew_ns(self) -> u64 {
        self.0.unsigned_abs()
    }
}

/// Maximum tolerated cross-host PTP/OCS `XSpace` clock skew budget in nanoseconds (`PtpMaxSkewBudgetNs`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("{_0}ns_skew_max")]
pub struct PtpMaxSkewBudgetNs(pub u64);

impl PtpMaxSkewBudgetNs {
    /// Default multi-slice optical pod `XSpace` clock correlation budget (`500` ns).
    pub const DEFAULT_POD_BUDGET: Self = Self(500);

    /// Validates that `offset` falls within this [`PtpMaxSkewBudgetNs`] budget.
    ///
    /// # Arguments
    ///
    /// * `slice_id` - Multi-host pod slice identifier.
    /// * `host_id` - Worker host ordinal.
    /// * `offset` - Sampled [`PtpClockOffsetNs`].
    /// * `ocs_epoch` - Active [`OcsGlobalSyncEpoch`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::MultiSlicePtpClockSyncError`] if `offset.abs_skew_ns() > self.0`.
    pub fn verify_offset(
        self,
        slice_id: u32,
        host_id: u32,
        offset: PtpClockOffsetNs,
        ocs_epoch: OcsGlobalSyncEpoch,
    ) -> LibTpuResult<()> {
        if offset.abs_skew_ns() > self.0 {
            return Err(LibTpuError::multi_slice_ptp_clock_sync_error(
                slice_id,
                host_id,
                offset.0,
                self.0,
                ocs_epoch.0,
                format!(
                    "PTP skew {}ns exceeds pod XSpace budget {}ns",
                    offset.abs_skew_ns(),
                    self.0
                ),
            ));
        }
        Ok(())
    }

    /// Returns the raw maximum skew budget in nanoseconds.
    #[must_use]
    pub const fn as_u64(self) -> u64 {
        self.0
    }
}

/// Optical Circuit Switch (`OCS`) global synchronization beacon epoch (`OcsGlobalSyncEpoch`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into,
)]
#[display("ocs_sync_{_0}")]
pub struct OcsGlobalSyncEpoch(pub u64);

impl OcsGlobalSyncEpoch {
    /// Returns the raw 64-bit OCS synchronization beacon epoch.
    #[must_use]
    pub const fn as_u64(self) -> u64 {
        self.0
    }
}

/// Validated pre-ungated `VFIO` container or `/dev/accel*` file descriptor inherited via `SCM_RIGHTS` (`VfioContainerLeaseFd`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("vfio_lease_fd_{_0}")]
pub struct VfioContainerLeaseFd(pub i32);

impl VfioContainerLeaseFd {
    /// Validates a non-negative `VFIO` / `/dev/accel*` container lease file descriptor.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical TPU device ordinal.
    /// * `raw_fd` - Raw POSIX file descriptor received over `LIBTPU_VFIO_LEASE_SOCKET`.
    /// * `socket_path` - Path to the Unix-domain lease socket.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::PreUngatedSiliconLeaseError`] if `raw_fd < 0`.
    pub fn new_checked(device_id: u32, raw_fd: i32, socket_path: &str) -> LibTpuResult<Self> {
        if raw_fd < 0 {
            return Err(LibTpuError::pre_ungated_silicon_lease_error(
                device_id,
                raw_fd,
                String::from(socket_path),
                "invalid_lease_fd",
                format!("VfioContainerLeaseFd {raw_fd} must be >= 0"),
            ));
        }
        Ok(Self(raw_fd))
    }

    /// Returns the raw POSIX file descriptor integer.
    #[must_use]
    pub const fn as_raw_fd(self) -> i32 {
        self.0
    }
}

/// Monotonically increasing pre-ungated silicon `VFIO` lease epoch (`SiliconLeaseEpoch`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into,
)]
#[display("silicon_lease_{_0}")]
pub struct SiliconLeaseEpoch(pub u64);

impl SiliconLeaseEpoch {
    /// Returns the raw 64-bit silicon lease epoch counter.
    #[must_use]
    pub const fn as_u64(self) -> u64 {
        self.0
    }
}

/// Bare-metal `PXC_CSRS` systolic clock-island acquisition and lease policy (`SiliconClockLeaseMode`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Display)]
pub enum SiliconClockLeaseMode {
    /// Open `/dev/vfio/*` or `/dev/accel*` directly in the current process (`0`).
    #[default]
    #[display("direct_kernel_open")]
    DirectKernelOpen = 0,
    /// Inherit a pre-ungated `VFIO` container descriptor over `SCM_RIGHTS` without `reset_on_open` FLR (`1`).
    #[display("inherited_vfio_daemon_lease")]
    InheritedVfioDaemonLease = 1,
    /// Cold-boot bare-metal clock islands using a vendor-signed X.509/Ed25519 HIB microcode image (`2`).
    #[display("vendor_signed_hib_cold_boot")]
    VendorSignedHibColdBoot = 2,
}

impl SiliconClockLeaseMode {
    /// Decodes a raw 8-bit discriminant into [`SiliconClockLeaseMode`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw mode discriminant (`0..=2`).
    #[must_use]
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            1 => Self::InheritedVfioDaemonLease,
            2 => Self::VendorSignedHibColdBoot,
            _ => Self::DirectKernelOpen,
        }
    }

    /// Returns the raw 8-bit discriminant of this [`SiliconClockLeaseMode`].
    #[must_use]
    pub const fn as_raw(self) -> u8 {
        self as u8
    }
}

/// Multi-host Optical Circuit Switch (`OCS`) pod topology class (`OcsTopologyClass`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Display)]
pub enum OcsTopologyClass {
    /// Single-host 4-chip board/tray sub-slice (`v4-8`, `v5litepod-4`, `v5p-8`, `v6e-4`) (`0`).
    #[default]
    #[display("single_host_subslice_4")]
    SingleHostSubSlice4 = 0,
    /// Multi-host 2D twisted-torus optical pod slice (`16`–`32` chips, e.g. `v5litepod-16`, `v6e-16`) (`1`).
    #[display("multihost_2d_twisted_torus_16")]
    MultiHost2DTwistedTorus16 = 1,
    /// Multi-host 3D OCS-reconfigurable twisted-torus pod (`16`–`8960` chips, e.g. `v4-16`..`v5p-8960`, `v6e-256`) (`2`).
    #[display("multihost_3d_twisted_torus_64plus")]
    MultiHost3DTwistedTorus64Plus = 2,
}

impl OcsTopologyClass {
    /// Classifies `(host_count, chip_count, generation)` into an [`OcsTopologyClass`].
    ///
    /// # Arguments
    ///
    /// * `host_count` - Participating worker host count in the slice.
    /// * `chip_count` - Total physical TPU chips in the slice.
    /// * `generation` - Target [`TpuGeneration`].
    #[must_use]
    pub const fn classify(host_count: u32, chip_count: u32, generation: TpuGeneration) -> Self {
        if host_count <= 1 && chip_count <= 8 {
            Self::SingleHostSubSlice4
        } else if matches!(generation, TpuGeneration::V5e | TpuGeneration::V6e) && chip_count < 64 {
            Self::MultiHost2DTwistedTorus16
        } else {
            Self::MultiHost3DTwistedTorus64Plus
        }
    }
}

/// Distributed `tensorflow.profiler.XSpace` global timeline anchor in signed nanoseconds (`XSpaceClockAlignmentAnchorNs`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into,
)]
#[display("xspace_anchor_{_0}ns")]
pub struct XSpaceClockAlignmentAnchorNs(pub i64);

impl XSpaceClockAlignmentAnchorNs {
    /// Returns the raw signed 64-bit nanosecond alignment anchor.
    #[must_use]
    pub const fn as_i64(self) -> i64 {
        self.0
    }
}

/// Maximum explicit worker thread budget per virtual SPMD TPU chip (`256`).
pub const MAX_VIRTUAL_CHIP_THREADS: u32 = 256;

/// Strongly-typed count of active virtual SPMD TPU chips executing concurrently on a single host (`VirtualSpmdShardCount`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("{_0}_virtual_shards")]
pub struct VirtualSpmdShardCount(pub u32);

impl VirtualSpmdShardCount {
    /// Validates a non-zero virtual SPMD shard count (`>= 1`).
    ///
    /// # Arguments
    ///
    /// * `count` - Number of concurrent virtual SPMD chips on the host (`>= 1`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `count == 0`.
    pub fn new(count: u32) -> LibTpuResult<Self> {
        if count == 0 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "virtual_spmd_shard_count",
                reason: String::from("VirtualSpmdShardCount must be >= 1"),
            });
        }
        Ok(Self(count))
    }

    /// Returns the virtual chip count as `u32`.
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self.0
    }

    /// Returns the virtual chip count widened to `usize`.
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }
}

/// Balanced worker sub-team thread budget assigned to each virtual SPMD TPU chip (`SubteamThreadsPerVirtualChip`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("{_0}_threads_per_virtual_chip")]
pub struct SubteamThreadsPerVirtualChip(pub u32);

impl SubteamThreadsPerVirtualChip {
    /// Computes the oversubscription-free default thread budget `max(1, physical_cores / virtual_chips)`.
    ///
    /// # Arguments
    ///
    /// * `physical_cores` - Detected physical CPU core count on the host.
    /// * `virtual_chips` - Number of active virtual SPMD TPU chips executing concurrently.
    #[must_use]
    pub const fn balanced_for_host(
        physical_cores: PhysicalCoreCount,
        virtual_chips: VirtualSpmdShardCount,
    ) -> Self {
        let cores = if physical_cores.0 == 0 {
            1
        } else {
            physical_cores.0 as u32
        };
        let chips = if virtual_chips.0 == 0 {
            1
        } else {
            virtual_chips.0
        };
        let per_chip = cores / chips;
        Self(if per_chip == 0 { 1 } else { per_chip })
    }

    /// Validates an explicit `--xla_tpu_virtual_chip_threads=<N>` override (`1..=MAX_VIRTUAL_CHIP_THREADS`).
    ///
    /// # Arguments
    ///
    /// * `requested_threads` - Explicit worker threads per virtual chip requested via CLI/env.
    /// * `physical_cores` - Detected physical CPU core count on the host.
    /// * `virtual_chips` - Active virtual SPMD TPU chip count.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::VirtualMeshThreadBudgetError`] if `requested_threads == 0` or
    /// `requested_threads > MAX_VIRTUAL_CHIP_THREADS`.
    pub fn from_explicit_override(
        requested_threads: u32,
        physical_cores: PhysicalCoreCount,
        virtual_chips: VirtualSpmdShardCount,
    ) -> LibTpuResult<Self> {
        let host_cores = u32::from(physical_cores.0).max(1);
        if requested_threads == 0 || requested_threads > MAX_VIRTUAL_CHIP_THREADS {
            return Err(LibTpuError::virtual_mesh_thread_budget_error(
                virtual_chips.0,
                requested_threads,
                host_cores,
                format!(
                    "expected --xla_tpu_virtual_chip_threads in 1..={MAX_VIRTUAL_CHIP_THREADS}, got {requested_threads}"
                ),
            ));
        }
        Ok(Self(requested_threads))
    }

    /// Returns `true` when `virtual_chips * self <= physical_cores` (zero thread oversubscription).
    ///
    /// # Arguments
    ///
    /// * `physical_cores` - Detected physical CPU core count on the host.
    /// * `virtual_chips` - Number of concurrent virtual SPMD chips.
    #[must_use]
    pub const fn fits_physical_cores_without_oversubscription(
        self,
        physical_cores: PhysicalCoreCount,
        virtual_chips: VirtualSpmdShardCount,
    ) -> bool {
        let total_requested = (self.0 as u64).saturating_mul(virtual_chips.0 as u64);
        let cores = if physical_cores.0 == 0 {
            1_u64
        } else {
            physical_cores.0 as u64
        };
        total_requested <= cores
    }

    /// Returns the sub-team thread count per virtual chip as `u32`.
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self.0
    }

    /// Returns the sub-team thread count per virtual chip widened to `usize`.
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }
}
