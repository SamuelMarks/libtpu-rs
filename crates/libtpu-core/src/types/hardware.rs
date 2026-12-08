//! TPU hardware generations, core classifications, and 3D torus mesh coordinates.
//!
//! Defines [`TpuGeneration`] (`v2` through `TPU7x` / `Ironwood`), [`TpuCoreTypeEnum`]
//! (`TensorCore`, `SparseCore`, `BarnaCore`), and [`ChipCoordinates`] 3D torus geometry.

use crate::error::{LibTpuError, LibTpuResult};
use crate::types::address::{ByteSize, PciDeviceId, PciVendorId};
use bytemuck::{Pod, Zeroable};
use derive_more::{Display, From, Into};
use num_enum::{IntoPrimitive, TryFromPrimitive};

/// Minimum valid ASIC PLL clock frequency in kilohertz (`100 MHz`).
pub const MIN_PLL_FREQUENCY_KHZ: u32 = 100_000;

/// Maximum valid ASIC PLL clock frequency in kilohertz (`5 GHz`).
pub const MAX_PLL_FREQUENCY_KHZ: u32 = 5_000_000;

/// Maximum number of `DeepSea` torus deadlock-avoidance virtual channels (`VC0..=VC3`).
pub const MAX_ICI_VIRTUAL_CHANNELS: u8 = 4;

/// Strongly-typed Host Interface Block (`HIB`) silicon revision identifier (`HibRevisionId`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("{_0:#010x}")]
pub struct HibRevisionId(pub u32);

impl HibRevisionId {
    /// Validates a raw BAR0 HIB revision register read, rejecting `0` and unmapped `PCIe`
    /// master-abort `0xFFFF_FFFF` completion reads.
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw 32-bit BAR0 HIB revision value.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `raw == 0` or `raw == u32::MAX`.
    pub fn new(raw: u32) -> LibTpuResult<Self> {
        if raw == 0 || raw == u32::MAX {
            return Err(LibTpuError::InvalidArgument {
                parameter: "hib_revision_id",
                reason: format!("invalid BAR0 HIB revision {raw:#010x}"),
            });
        }
        Ok(Self(raw))
    }

    /// Returns the raw 32-bit HIB revision word.
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self.0
    }
}

/// Strongly-typed ASIC PLL clock frequency in kilohertz (`PllFrequencyKhz`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("{_0} kHz")]
pub struct PllFrequencyKhz(pub u32);

impl PllFrequencyKhz {
    /// Constructs a validated [`PllFrequencyKhz`] within `[100_000, 5_000_000]` kHz (`100 MHz`..`5 GHz`).
    ///
    /// # Arguments
    ///
    /// * `khz` - Clock frequency in kilohertz.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `khz` is outside `[MIN_PLL_FREQUENCY_KHZ, MAX_PLL_FREQUENCY_KHZ]`.
    pub fn new(khz: u32) -> LibTpuResult<Self> {
        if !(MIN_PLL_FREQUENCY_KHZ..=MAX_PLL_FREQUENCY_KHZ).contains(&khz) {
            return Err(LibTpuError::InvalidArgument {
                parameter: "pll_frequency_khz",
                reason: format!(
                    "PLL frequency {khz} kHz outside [{MIN_PLL_FREQUENCY_KHZ}, {MAX_PLL_FREQUENCY_KHZ}]"
                ),
            });
        }
        Ok(Self(khz))
    }

    /// Returns the PLL frequency rounded down to whole megahertz (`MHz`).
    #[must_use]
    pub const fn to_mhz(self) -> u32 {
        self.0 / 1_000
    }
}

/// Strongly-typed bitmask of ASIC clock and power islands (`ClockIslandMask`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("{_0:#018x}")]
pub struct ClockIslandMask(pub u64);

impl ClockIslandMask {
    /// Constructs a non-empty [`ClockIslandMask`].
    ///
    /// # Arguments
    ///
    /// * `mask` - Non-zero 64-bit clock-island bitmask.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `mask == 0`.
    pub fn new(mask: u64) -> LibTpuResult<Self> {
        if mask == 0 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "clock_island_mask",
                reason: String::from("clock island mask must be non-zero"),
            });
        }
        Ok(Self(mask))
    }

    /// Returns `true` when every bit set in `required` is also set in `self`.
    ///
    /// # Arguments
    ///
    /// * `required` - Target [`ClockIslandMask`] whose bits must all be present.
    #[must_use]
    pub const fn contains_all(self, required: Self) -> bool {
        (self.0 & required.0) == required.0
    }

    /// Returns the bitwise union of `self` and `other`.
    ///
    /// # Arguments
    ///
    /// * `other` - Additional [`ClockIslandMask`] bits to merge.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// Strongly-typed HIB / BAR2 hardware DMA descriptor queue index (`DmaQueueIndex`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("{_0}")]
pub struct DmaQueueIndex(pub u16);

impl DmaQueueIndex {
    /// Constructs a bounds-checked [`DmaQueueIndex`] in `0..max_queues`.
    ///
    /// # Arguments
    ///
    /// * `index` - Zero-based hardware DMA queue ordinal.
    /// * `max_queues` - Number of hardware DMA queues exposed by the chip's HIB block.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `index >= max_queues`.
    pub fn new(index: u16, max_queues: u16) -> LibTpuResult<Self> {
        if index >= max_queues {
            return Err(LibTpuError::InvalidArgument {
                parameter: "dma_queue_index",
                reason: format!("DMA queue index {index} >= max_queues {max_queues}"),
            });
        }
        Ok(Self(index))
    }

    /// Returns the raw 16-bit DMA queue index.
    #[must_use]
    pub const fn as_u16(self) -> u16 {
        self.0
    }
}

/// Strongly-typed physical Inter-Chip Interconnect (`ICI`) optical/electrical port index (`IciPortId`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("{_0}")]
pub struct IciPortId(pub u8);

impl IciPortId {
    /// Constructs a generation-checked [`IciPortId`] (`0..4` for 2D torus SKUs, `0..6` for 3D torus SKUs).
    ///
    /// # Arguments
    ///
    /// * `port` - Zero-based ICI port index (`+X, -X, +Y, -Y[, +Z, -Z]`).
    /// * `generation` - Target [`TpuGeneration`] defining the physical link count.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `u32::from(port) >= generation.ici_link_count()`.
    pub fn new_for_generation(port: u8, generation: TpuGeneration) -> LibTpuResult<Self> {
        let max_links = generation.ici_link_count();
        if u32::from(port) >= max_links {
            return Err(LibTpuError::InvalidArgument {
                parameter: "ici_port_id",
                reason: format!("ICI port {port} exceeds {generation} link count {max_links}"),
            });
        }
        Ok(Self(port))
    }

    /// Returns the raw 8-bit port ordinal.
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self.0
    }
}

/// Strongly-typed `DeepSea` ICI torus deadlock-avoidance virtual channel identifier (`VirtualChannelId`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("VC{_0}")]
pub struct VirtualChannelId(pub u8);

impl VirtualChannelId {
    /// Constructs a validated [`VirtualChannelId`] within `0..MAX_ICI_VIRTUAL_CHANNELS` (`VC0..=VC3`).
    ///
    /// # Arguments
    ///
    /// * `vc` - Zero-based virtual channel index (`0` = pre-dateline, `1` = post-dateline, `2..=3` = control/collective).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `vc >= MAX_ICI_VIRTUAL_CHANNELS`.
    pub fn new(vc: u8) -> LibTpuResult<Self> {
        if vc >= MAX_ICI_VIRTUAL_CHANNELS {
            return Err(LibTpuError::InvalidArgument {
                parameter: "virtual_channel_id",
                reason: format!(
                    "virtual channel {vc} >= MAX_ICI_VIRTUAL_CHANNELS ({MAX_ICI_VIRTUAL_CHANNELS})"
                ),
            });
        }
        Ok(Self(vc))
    }

    /// Returns the raw 8-bit virtual channel ordinal.
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self.0
    }
}

/// Type alias representing a 2D TPU tile shape (`TileShape`).
pub type TileShape = (i64, i64);

/// TPU hardware core type classification (`TpuCoreTypeEnum`) matching `libtpu.so` topology queries.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Display, TryFromPrimitive, IntoPrimitive)]
pub enum TpuCoreTypeEnum {
    /// Primary dense matrix/vector `TensorCore` (`0`).
    #[display("TensorCore")]
    TensorCore = 0,
    /// Dedicated embedding `SparseCore` (`1`).
    #[display("SparseCore")]
    SparseCore = 1,
    /// Legacy v2/v3 `BarnaCore` embedding lookup engine (`2`).
    #[display("BarnaCore")]
    BarnaCore = 2,
}

/// Type alias for [`TpuCoreTypeEnum`] (`TpuCoreType`).
pub type TpuCoreType = TpuCoreTypeEnum;

/// Type alias for [`TpuCoreTypeEnum`] (`CoreType`).
pub type CoreType = TpuCoreTypeEnum;

impl TpuCoreTypeEnum {
    /// Converts a raw 32-bit integer into a [`TpuCoreTypeEnum`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw integer discriminant (`0` = `TensorCore`, `1` = `SparseCore`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `raw` is not `0`, `1`, or `2`.
    pub fn from_raw(raw: i32) -> LibTpuResult<Self> {
        Self::try_from(raw).map_err(|_| LibTpuError::InvalidArgument {
            parameter: "core_type",
            reason: format!("Unknown TpuCoreTypeEnum discriminant {raw}"),
        })
    }

    /// Returns the raw 32-bit integer discriminant of this [`TpuCoreTypeEnum`].
    #[must_use]
    pub const fn as_raw(self) -> i32 {
        self as i32
    }
}

/// 3D torus coordinates `(x, y, z)` of a TPU chip or host in a pod slice.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, Pod, Zeroable)]
#[display("({x}, {y}, {z})")]
pub struct ChipCoordinates {
    /// X coordinate in the torus mesh.
    pub x: u32,
    /// Y coordinate in the torus mesh.
    pub y: u32,
    /// Z coordinate in the torus mesh.
    pub z: u32,
}

impl ChipCoordinates {
    /// Creates a new [`ChipCoordinates`] triple.
    ///
    /// # Arguments
    ///
    /// * `x` - The X mesh coordinate.
    /// * `y` - The Y mesh coordinate.
    /// * `z` - The Z mesh coordinate.
    #[must_use]
    pub const fn new(x: u32, y: u32, z: u32) -> Self {
        Self { x, y, z }
    }

    /// Checks equality with another [`ChipCoordinates`] instance.
    ///
    /// # Arguments
    ///
    /// * `other` - The other coordinates to compare against.
    #[must_use]
    pub const fn matches(self, other: Self) -> bool {
        self.x == other.x && self.y == other.y && self.z == other.z
    }

    /// Computes the 3D Manhattan distance between `self` and `other`.
    ///
    /// # Arguments
    ///
    /// * `other` - Target 3D coordinates.
    #[must_use]
    pub const fn manhattan_distance(self, other: Self) -> u32 {
        self.x
            .abs_diff(other.x)
            .saturating_add(self.y.abs_diff(other.y))
            .saturating_add(self.z.abs_diff(other.z))
    }

    /// Computes the 3D torus distance between `self` and `other` given mesh `bounds` and `wrap` flags.
    ///
    /// # Arguments
    ///
    /// * `other` - Target 3D coordinates.
    /// * `bounds` - Mesh dimensions `(bx, by, bz)`.
    /// * `wrap` - Per-axis torus wrap flags `(wx, wy, wz)`.
    #[must_use]
    pub fn torus_distance(self, other: Self, bounds: Self, wrap: (bool, bool, bool)) -> u32 {
        let axis_dist = |a: u32, b: u32, bound: u32, wrapped: bool| -> u32 {
            let d = a.abs_diff(b);
            if wrapped {
                d.min(bound.saturating_sub(d))
            } else {
                d
            }
        };
        axis_dist(self.x, other.x, bounds.x, wrap.0)
            .saturating_add(axis_dist(self.y, other.y, bounds.y, wrap.1))
            .saturating_add(axis_dist(self.z, other.z, bounds.z, wrap.2))
    }

    /// Computes the row-major linear index of `self` within `bounds`.
    ///
    /// # Arguments
    ///
    /// * `bounds` - Mesh dimensions `(bx, by, bz)`.
    #[must_use]
    pub const fn row_major_index(self, bounds: Self) -> u32 {
        self.x
            .saturating_mul(bounds.y)
            .saturating_add(self.y)
            .saturating_mul(bounds.z)
            .saturating_add(self.z)
    }
}

/// Google Cloud TPU hardware architecture generation (`TpuVersionEnum`).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Display, TryFromPrimitive, IntoPrimitive)]
pub enum TpuGeneration {
    /// Cloud TPU v2 (`Jellyfish`, 2 `TensorCores`/chip, 8 GiB HBM/core).
    #[display("TPU v2")]
    V2 = 2,
    /// Cloud TPU v3 (`Dragonfish`, 2 `TensorCores`/chip, 16 GiB HBM/core).
    #[display("TPU v3")]
    V3 = 3,
    /// Cloud TPU v4 (`Pufferfish`, Megacore, 32 GiB HBM/chip, `SparseCore` v1).
    #[display("TPU v4")]
    V4 = 4,
    /// Cloud TPU v4 lite (`Pufferfish Lite`, 1 `TensorCore`/chip, 16 GiB HBM/chip).
    #[display("TPU v4 lite")]
    V4Lite = 9,
    /// Cloud TPU v5e / v5lite (`Viperfish Lite`, 1 `TensorCore`/chip, 16 GiB HBM/chip).
    #[display("TPU v5 lite")]
    V5e = 5,
    /// Cloud TPU v5p (`Viperfish Performance`, Megacore, 95 GiB HBM/chip, `SparseCore` v1).
    #[display("TPU v5p")]
    V5p = 6,
    /// Cloud TPU v6e / Trillium (`Ghostfish`, 1 `TensorCore`/chip, 32 GiB HBM/chip, 256x256 MXU).
    #[display("TPU v6 lite")]
    V6e = 7,
    /// Cloud `TPU7x` / Ironwood (`Ironwood`, 2 `TensorCores`/chip, 192 GiB HBM3e/chip, 256x256 MXU).
    #[display("TPU7x")]
    V7x = 8,
}

/// Type alias matching the `TpuVersionEnum` C symbol in `libtpu.so`.
pub type TpuVersionEnum = TpuGeneration;

impl TpuGeneration {
    /// Parses a TPU generation from an architecture or GCE accelerator SKU identifier
    /// (e.g., `"v4"`, `"tpu_v5e"`, `"v5litepod-4"`, `"v6e-4"`, `"ct6e-standard-4t"`, `"trillium"`, `"tpu7x"`).
    ///
    /// # Arguments
    ///
    /// * `name` - Case-insensitive architecture or accelerator SKU string.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if the generation string is unrecognized.
    pub fn from_name(name: &str) -> LibTpuResult<Self> {
        let lower = name
            .trim()
            .to_ascii_lowercase()
            .split_whitespace()
            .collect::<Vec<_>>()
            .join("_");
        let normalized = if let Some((prefix, suffix)) = lower.rsplit_once('-') {
            if !suffix.is_empty() && suffix.chars().all(|c| c.is_ascii_digit()) {
                prefix
            } else {
                lower.as_str()
            }
        } else {
            lower.as_str()
        };
        if normalized.starts_with("ct6e-") || normalized == "ct6e" {
            return Ok(Self::V6e);
        }
        if normalized.starts_with("ct5lp-") || normalized == "ct5lp" {
            return Ok(Self::V5e);
        }
        if normalized.starts_with("ct5p-") || normalized == "ct5p" {
            return Ok(Self::V5p);
        }
        if normalized.starts_with("ct4p-") || normalized == "ct4p" {
            return Ok(Self::V4);
        }
        if normalized.starts_with("ct3-") || normalized.starts_with("ct3p-") || normalized == "ct3"
        {
            return Ok(Self::V3);
        }
        if normalized.starts_with("ct7x-") || normalized == "ct7x" {
            return Ok(Self::V7x);
        }
        match normalized {
            "v2" | "tpu_v2" | "jellyfish" => Ok(Self::V2),
            "v3" | "tpu_v3" | "dragonfish" => Ok(Self::V3),
            "v4" | "tpu_v4" | "pufferfish" => Ok(Self::V4),
            "v4lite" | "tpu_v4lite" | "tpu_v4_lite" | "pufferfish_lite" => Ok(Self::V4Lite),
            "v5e" | "v5lite" | "v5litepod" | "tpu_v5e" | "tpu_v5lite" | "tpu_v5_lite"
            | "viperfish_lite" => Ok(Self::V5e),
            "v5p" | "tpu_v5p" | "viperfish" => Ok(Self::V5p),
            "v6e" | "v6lite" | "v6litepod" | "tpu_v6e" | "tpu_v6lite" | "tpu_v6_lite"
            | "trillium" | "ghostfish" => Ok(Self::V6e),
            "v7" | "v7x" | "tpu7x" | "tpu_v7x" | "ironwood" => Ok(Self::V7x),
            _ => Err(LibTpuError::InvalidArgument {
                parameter: "generation",
                reason: format!("Unknown TPU generation '{name}'"),
            }),
        }
    }

    /// Maps a single-host physical chip count (`1`, `2`, `4`, `8`, ...) to canonical 3D host mesh bounds.
    ///
    /// # Arguments
    ///
    /// * `chip_count` - Number of physical TPU chips attached to the host.
    #[must_use]
    pub const fn default_single_host_bounds_for_chips(chip_count: u32) -> ChipCoordinates {
        match chip_count {
            0 | 1 => ChipCoordinates::new(1, 1, 1),
            2 => ChipCoordinates::new(2, 1, 1),
            4 => ChipCoordinates::new(2, 2, 1),
            8 => ChipCoordinates::new(2, 4, 1),
            n => ChipCoordinates::new(n, 1, 1),
        }
    }

    /// Extracts the physical chip count encoded in a GCE accelerator SKU or machine type
    /// (e.g., `"v6e-4"` -> `Some(4)`, `"ct6e-standard-4t"` -> `Some(4)`, `"v3-8"` -> `Some(4)`).
    ///
    /// # Arguments
    ///
    /// * `name` - Accelerator SKU or GCE machine type string.
    #[must_use]
    pub fn parse_accelerator_slice_chips(name: &str) -> Option<u32> {
        let generation = Self::from_name(name).ok()?;
        let lower = name.trim().to_ascii_lowercase();
        let (_, tail) = lower.rsplit_once('-')?;
        let digits = tail.strip_suffix('t').unwrap_or(tail);
        let raw_units = digits.parse::<u32>().ok().filter(|&n| n > 0)?;
        if tail.ends_with('t') {
            return Some(raw_units);
        }
        let cores_per_chip = match generation {
            Self::V2 | Self::V3 | Self::V4 | Self::V5p | Self::V7x => 2,
            Self::V4Lite | Self::V5e | Self::V6e => 1,
        };
        Some((raw_units / cores_per_chip).max(1))
    }

    /// Returns the Google LLC `PCIe` Vendor ID (`0x1ae0`).
    #[must_use]
    pub const fn pcie_vendor_id(self) -> PciVendorId {
        let _ = self;
        PciVendorId(0x1ae0)
    }

    /// Returns the `PCIe` Device ID associated with this TPU generation under Google Vendor ID `0x1ae0`.
    #[must_use]
    pub const fn pcie_device_id(self) -> u16 {
        match self {
            Self::V2 | Self::V3 => 0x0027,
            Self::V4 => 0x005e,
            Self::V4Lite => 0x0056,
            Self::V5e => 0x0063,
            Self::V5p => 0x0062,
            Self::V6e => 0x006f,
            Self::V7x => 0x0076,
        }
    }

    /// Returns the strongly-typed [`PciDeviceId`] for this TPU generation.
    #[must_use]
    pub const fn typed_pcie_device_id(self) -> PciDeviceId {
        PciDeviceId(self.pcie_device_id())
    }

    /// Returns the HBM capacity per logical device in bytes for this TPU generation.
    #[must_use]
    pub const fn hbm_capacity_bytes(self) -> ByteSize {
        match self {
            Self::V2 => ByteSize(8 * 1024 * 1024 * 1024),
            Self::V3 | Self::V4Lite | Self::V5e => ByteSize(16 * 1024 * 1024 * 1024),
            Self::V4 | Self::V6e => ByteSize(32 * 1024 * 1024 * 1024),
            Self::V5p => ByteSize(95 * 1024 * 1024 * 1024),
            Self::V7x => ByteSize(192 * 1024 * 1024 * 1024),
        }
    }

    /// Returns the on-chip Vector Memory (VMEM) capacity per `TensorCore` in bytes.
    #[must_use]
    pub const fn vmem_capacity_bytes(self) -> ByteSize {
        match self {
            Self::V2 | Self::V3 | Self::V4Lite => ByteSize(16 * 1024 * 1024),
            Self::V4 | Self::V5e => ByteSize(32 * 1024 * 1024),
            Self::V5p | Self::V6e | Self::V7x => ByteSize(64 * 1024 * 1024),
        }
    }

    /// Returns the on-chip Scalar Memory (SMEM) capacity per `TensorCore` in bytes.
    #[must_use]
    pub const fn smem_capacity_bytes(self) -> ByteSize {
        match self {
            Self::V2 | Self::V3 | Self::V4 | Self::V4Lite | Self::V5e => ByteSize(1024 * 1024),
            Self::V5p | Self::V6e | Self::V7x => ByteSize(2 * 1024 * 1024),
        }
    }

    /// Returns the on-chip Collective Memory (CMEM) capacity per chip in bytes.
    #[must_use]
    pub const fn cmem_capacity_bytes(self) -> ByteSize {
        match self {
            Self::V4 | Self::V5p | Self::V7x => ByteSize(128 * 1024 * 1024),
            Self::V2 | Self::V3 | Self::V4Lite | Self::V5e | Self::V6e => ByteSize(0),
        }
    }

    /// Returns the Matrix Multiply Unit (MXU) systolic array dimension (`128` or `256`).
    #[must_use]
    pub const fn mxu_dimension(self) -> u32 {
        match self {
            Self::V2 | Self::V3 | Self::V4 | Self::V4Lite | Self::V5e | Self::V5p => 128,
            Self::V6e | Self::V7x => 256,
        }
    }

    /// Returns the HBM memory bandwidth in gigabytes per second (GB/s) per chip.
    #[must_use]
    pub const fn hbm_bandwidth_gbps(self) -> u32 {
        match self {
            Self::V2 => 600,
            Self::V3 | Self::V4Lite => 900,
            Self::V4 => 1200,
            Self::V5e => 820,
            Self::V5p => 2765,
            Self::V6e => 1640,
            Self::V7x => 3280,
        }
    }

    /// Returns the peak `BF16` compute throughput in TFLOPs per chip.
    #[must_use]
    pub const fn peak_bf16_tflops(self) -> u32 {
        match self {
            Self::V2 => 45,
            Self::V3 => 123,
            Self::V4Lite => 138,
            Self::V4 => 275,
            Self::V5e => 197,
            Self::V5p => 459,
            Self::V6e => 918,
            Self::V7x => 1836,
        }
    }

    /// Returns the number of Inter-Chip Interconnect (ICI) links per chip.
    #[must_use]
    pub const fn ici_link_count(self) -> u32 {
        match self {
            Self::V2 | Self::V3 | Self::V4Lite | Self::V5e | Self::V6e => 4,
            Self::V4 | Self::V5p | Self::V7x => 6,
        }
    }

    /// Returns the number of logical `TensorCore` devices per physical TPU chip.
    #[must_use]
    pub const fn logical_devices_per_chip(self) -> u32 {
        match self {
            Self::V2 | Self::V3 => 2,
            Self::V4 | Self::V4Lite | Self::V5e | Self::V5p | Self::V6e | Self::V7x => 1,
        }
    }

    /// Returns the number of `SparseCores` per logical device.
    #[must_use]
    pub const fn sparse_cores_per_device(self) -> u32 {
        match self {
            Self::V2 | Self::V3 | Self::V4Lite => 0,
            Self::V5e | Self::V6e => 2,
            Self::V4 | Self::V5p | Self::V7x => 4,
        }
    }

    /// Returns the XLA minor-dimension alignment pad size (128 or 256 elements).
    #[must_use]
    pub const fn xla_pad_size(self) -> i32 {
        match self {
            Self::V2 | Self::V3 | Self::V4 | Self::V4Lite | Self::V5e | Self::V5p => 128,
            Self::V6e | Self::V7x => 256,
        }
    }

    /// Returns the number of physical `TensorCores` per TPU chip.
    #[must_use]
    pub const fn tensor_cores_per_chip(self) -> u32 {
        match self {
            Self::V4Lite | Self::V5e | Self::V6e => 1,
            Self::V2 | Self::V3 | Self::V4 | Self::V5p | Self::V7x => 2,
        }
    }

    /// Returns the number of physical `SparseCores` per TPU chip.
    #[must_use]
    pub const fn sparse_cores_per_chip(self) -> u32 {
        self.sparse_cores_per_device()
    }

    /// Returns the number of Matrix Multiply Units (MXUs) per `TensorCore`.
    #[must_use]
    pub const fn mxu_count_per_core(self) -> u32 {
        match self {
            Self::V2 => 1,
            Self::V3 | Self::V4 | Self::V4Lite | Self::V6e => 2,
            Self::V5e | Self::V5p | Self::V7x => 4,
        }
    }

    /// Returns the 2D systolic array dimensions `(rows, cols)` of each MXU.
    #[must_use]
    pub const fn mxu_systolic_dim(self) -> (u32, u32) {
        let dim = self.mxu_dimension();
        (dim, dim)
    }

    /// Returns the Vector Processing Unit (VPU) `(lanes, sublanes)` geometry (`(128, 8)`).
    #[must_use]
    pub const fn vpu_lanes_and_sublanes(self) -> (u32, u32) {
        let _ = self;
        (128, 8)
    }

    /// Returns the total HBM capacity per physical TPU chip in bytes.
    #[must_use]
    pub const fn hbm_capacity_bytes_per_chip(self) -> ByteSize {
        match self {
            Self::V2 | Self::V4Lite | Self::V5e => ByteSize(16 * 1024 * 1024 * 1024),
            Self::V3 | Self::V4 | Self::V6e => ByteSize(32 * 1024 * 1024 * 1024),
            Self::V5p => ByteSize(95 * 1024 * 1024 * 1024),
            Self::V7x => ByteSize(192 * 1024 * 1024 * 1024),
        }
    }

    /// Returns the on-chip VMEM capacity per `TensorCore` in bytes.
    #[must_use]
    pub const fn vmem_capacity_bytes_per_core(self) -> ByteSize {
        self.vmem_capacity_bytes()
    }

    /// Returns the on-chip SMEM capacity per `TensorCore` in bytes.
    #[must_use]
    pub const fn smem_capacity_bytes_per_core(self) -> ByteSize {
        self.smem_capacity_bytes()
    }

    /// Returns the canonical lowercase architecture token (`"v2"` .. `"v7x"`), round-tripping with [`Self::from_name`].
    #[must_use]
    pub const fn short_name(self) -> &'static str {
        match self {
            Self::V2 => "v2",
            Self::V3 => "v3",
            Self::V4 => "v4",
            Self::V4Lite => "v4lite",
            Self::V5e => "v5e",
            Self::V5p => "v5p",
            Self::V6e => "v6e",
            Self::V7x => "v7x",
        }
    }

    /// Returns the default primary 2D minor-to-major tile shape `(second_minor, most_minor)` for this TPU generation.
    #[must_use]
    pub const fn default_minor_to_major_tile(self) -> TileShape {
        match self {
            Self::V2 | Self::V3 | Self::V4 | Self::V4Lite | Self::V5e | Self::V5p => (8, 128),
            Self::V6e | Self::V7x => (16, 256),
        }
    }
}

#[cfg(test)]
#[allow(clippy::cognitive_complexity, clippy::too_many_lines)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    #[test]
    fn test_core_type_and_coordinates() {
        assert_eq!(CoreType::TensorCore.as_raw(), 0);
        assert_eq!(TpuCoreType::TensorCore.as_raw(), 0);
        assert_eq!(
            TpuCoreTypeEnum::from_raw(0).ok(),
            Some(TpuCoreTypeEnum::TensorCore)
        );
        assert_eq!(
            TpuCoreTypeEnum::from_raw(1).ok(),
            Some(TpuCoreTypeEnum::SparseCore)
        );
        assert_eq!(
            TpuCoreTypeEnum::from_raw(2).ok(),
            Some(TpuCoreTypeEnum::BarnaCore)
        );
        assert!(TpuCoreTypeEnum::from_raw(3).is_err());
        assert_eq!(TpuCoreTypeEnum::TensorCore.as_raw(), 0);
        assert_eq!(TpuCoreTypeEnum::SparseCore.as_raw(), 1);
        assert_eq!(TpuCoreTypeEnum::BarnaCore.as_raw(), 2);
        assert_eq!(TpuCoreTypeEnum::TensorCore.to_string(), "TensorCore");
        assert_eq!(TpuCoreTypeEnum::SparseCore.to_string(), "SparseCore");
        assert_eq!(TpuCoreTypeEnum::BarnaCore.to_string(), "BarnaCore");
        assert_ne!(format!("{:?}", TpuCoreTypeEnum::TensorCore), "");
        assert_eq!(i32::from(TpuCoreTypeEnum::SparseCore), 1);

        let c1 = ChipCoordinates::new(1, 2, 3);
        let c2 = ChipCoordinates::new(1, 2, 3);
        let c3 = ChipCoordinates::new(1, 2, 4);
        let c4 = ChipCoordinates::new(1, 9, 3);
        let c5 = ChipCoordinates::new(9, 2, 3);
        assert!(c1.matches(c2));
        assert!(!c1.matches(c3));
        assert!(!c1.matches(c4));
        assert!(!c1.matches(c5));
        assert_eq!(c1.manhattan_distance(c3), 1);
        let bounds = ChipCoordinates::new(4, 4, 4);
        assert_eq!(c1.row_major_index(bounds), 27);
        let far = ChipCoordinates::new(3, 3, 3);
        let origin = ChipCoordinates::new(0, 0, 0);
        assert_eq!(origin.torus_distance(far, bounds, (true, true, true)), 3);
        assert_eq!(origin.torus_distance(c1, bounds, (true, true, true)), 4);
        assert_eq!(origin.torus_distance(far, bounds, (false, false, false)), 9);
        assert_eq!(c1.to_string(), "(1, 2, 3)");
        assert_ne!(format!("{c1:?}"), "");
        let coord_bytes = bytemuck::bytes_of(&c1);
        assert_eq!(coord_bytes.len(), 12);
    }

    #[test]
    fn test_tpu_generation_specs() {
        let gens = [
            (
                "v2",
                TpuGeneration::V2,
                8,
                2,
                0,
                128,
                0x0027,
                16,
                1,
                128,
                600,
                45,
                4,
            ),
            (
                "v3",
                TpuGeneration::V3,
                16,
                2,
                0,
                128,
                0x0027,
                16,
                1,
                128,
                900,
                123,
                4,
            ),
            (
                "v4",
                TpuGeneration::V4,
                32,
                1,
                4,
                128,
                0x005e,
                32,
                1,
                128,
                1200,
                275,
                6,
            ),
            (
                "v4lite",
                TpuGeneration::V4Lite,
                16,
                1,
                0,
                128,
                0x0056,
                16,
                1,
                128,
                900,
                138,
                4,
            ),
            (
                "v5e",
                TpuGeneration::V5e,
                16,
                1,
                2,
                128,
                0x0063,
                32,
                1,
                128,
                820,
                197,
                4,
            ),
            (
                "v5p",
                TpuGeneration::V5p,
                95,
                1,
                4,
                128,
                0x0062,
                64,
                2,
                128,
                2765,
                459,
                6,
            ),
            (
                "v6e",
                TpuGeneration::V6e,
                32,
                1,
                2,
                256,
                0x006f,
                64,
                2,
                256,
                1640,
                918,
                4,
            ),
            (
                "tpu7x",
                TpuGeneration::V7x,
                192,
                1,
                4,
                256,
                0x0076,
                64,
                2,
                256,
                3280,
                1836,
                6,
            ),
        ];
        for (name, expected, gib, devs, sc, pad, pci, vmem_mib, smem_mib, mxu, bw, tflops, ici) in
            gens
        {
            let parsed = TpuGeneration::from_name(name);
            assert!(parsed.is_ok());
            if let Ok(g) = parsed {
                assert_eq!(g, expected);
                assert_eq!(g.pcie_vendor_id(), PciVendorId(0x1ae0));
                assert_eq!(g.pcie_device_id(), pci);
                assert_eq!(g.typed_pcie_device_id(), PciDeviceId(pci));
                assert_eq!(g.hbm_capacity_bytes(), ByteSize(gib * 1024 * 1024 * 1024));
                assert_eq!(g.vmem_capacity_bytes(), ByteSize(vmem_mib * 1024 * 1024));
                assert_eq!(g.smem_capacity_bytes(), ByteSize(smem_mib * 1024 * 1024));
                let _ = g.cmem_capacity_bytes();
                assert_eq!(g.mxu_dimension(), mxu);
                assert_eq!(g.hbm_bandwidth_gbps(), bw);
                assert_eq!(g.peak_bf16_tflops(), tflops);
                assert_eq!(g.ici_link_count(), ici);
                assert_eq!(g.logical_devices_per_chip(), devs);
                assert_eq!(g.sparse_cores_per_device(), sc);
                assert_eq!(g.sparse_cores_per_chip(), sc);
                let _ = g.tensor_cores_per_chip();
                let _ = g.mxu_count_per_core();
                assert_eq!(g.mxu_systolic_dim(), (mxu, mxu));
                assert_eq!(g.vpu_lanes_and_sublanes(), (128, 8));
                let _ = g.hbm_capacity_bytes_per_chip();
                assert_eq!(g.vmem_capacity_bytes_per_core(), g.vmem_capacity_bytes());
                assert_eq!(g.smem_capacity_bytes_per_core(), g.smem_capacity_bytes());
                let _ = g.default_minor_to_major_tile();
                assert_eq!(g.xla_pad_size(), pad);
                assert_ne!(g.to_string(), "");
                assert_ne!(format!("{g:?}"), "");
            }
        }
        assert!(TpuGeneration::from_name("unknown_tpu").is_err());
        assert!(TpuGeneration::from_name("unknown-abc").is_err());
        assert!(TpuGeneration::from_name("v6e-").is_err());
        for (sku, expected_gen, expected_chips) in [
            ("v6e-4", TpuGeneration::V6e, Some(4)),
            ("v6litepod-8", TpuGeneration::V6e, Some(8)),
            ("ct6e-standard-4t", TpuGeneration::V6e, Some(4)),
            ("ct6e", TpuGeneration::V6e, None),
            ("v5litepod-4", TpuGeneration::V5e, Some(4)),
            ("ct5lp-hightpu-8t", TpuGeneration::V5e, Some(8)),
            ("ct5lp", TpuGeneration::V5e, None),
            ("v5p-8", TpuGeneration::V5p, Some(4)),
            ("ct5p-hightpu-4t", TpuGeneration::V5p, Some(4)),
            ("ct5p", TpuGeneration::V5p, None),
            ("v4-8", TpuGeneration::V4, Some(4)),
            ("ct4p-hightpu-4t", TpuGeneration::V4, Some(4)),
            ("ct4p", TpuGeneration::V4, None),
            ("v3-8", TpuGeneration::V3, Some(4)),
            ("ct3-hightpu-4t", TpuGeneration::V3, Some(4)),
            ("ct3p-hightpu-4t", TpuGeneration::V3, Some(4)),
            ("ct3", TpuGeneration::V3, None),
            ("tpu7x-8", TpuGeneration::V7x, Some(4)),
            ("ct7x-standard-4t", TpuGeneration::V7x, Some(4)),
            ("ct7x", TpuGeneration::V7x, None),
        ] {
            assert_eq!(TpuGeneration::from_name(sku).ok(), Some(expected_gen));
            assert_eq!(
                TpuGeneration::parse_accelerator_slice_chips(sku),
                expected_chips
            );
        }
        assert_eq!(
            TpuGeneration::parse_accelerator_slice_chips("ct6e-standard-0t"),
            None
        );
        assert_eq!(TpuGeneration::parse_accelerator_slice_chips("bogus"), None);
        assert_eq!(
            TpuGeneration::default_single_host_bounds_for_chips(0),
            ChipCoordinates::new(1, 1, 1)
        );
        assert_eq!(
            TpuGeneration::default_single_host_bounds_for_chips(1),
            ChipCoordinates::new(1, 1, 1)
        );
        assert_eq!(
            TpuGeneration::default_single_host_bounds_for_chips(2),
            ChipCoordinates::new(2, 1, 1)
        );
        assert_eq!(
            TpuGeneration::default_single_host_bounds_for_chips(4),
            ChipCoordinates::new(2, 2, 1)
        );
        assert_eq!(
            TpuGeneration::default_single_host_bounds_for_chips(8),
            ChipCoordinates::new(2, 4, 1)
        );
        assert_eq!(
            TpuGeneration::default_single_host_bounds_for_chips(6),
            ChipCoordinates::new(6, 1, 1)
        );
        assert_eq!(
            TpuVersionEnum::try_from(4_i32).ok(),
            Some(TpuGeneration::V4)
        );
        assert_eq!(i32::from(TpuGeneration::V7x), 8);
    }

    #[test]
    fn test_hardware_bringup_newtypes() {
        assert!(HibRevisionId::new(0).is_err());
        assert!(HibRevisionId::new(u32::MAX).is_err());
        let rev = HibRevisionId::new(0x005e_0102);
        assert!(rev.is_ok());
        if let Ok(r) = rev {
            assert_eq!(r.as_u32(), 0x005e_0102);
            assert_eq!(u32::from(r), 0x005e_0102);
            assert_eq!(HibRevisionId::from(0x005e_0102_u32), r);
            assert_eq!(r.to_string(), "0x005e0102");
            assert_ne!(format!("{r:?}"), "");
        }

        assert!(PllFrequencyKhz::new(50_000).is_err());
        assert!(PllFrequencyKhz::new(9_000_000).is_err());
        let pll = PllFrequencyKhz::new(1_050_000);
        assert!(pll.is_ok());
        if let Ok(p) = pll {
            assert_eq!(p.to_mhz(), 1_050);
            assert_eq!(u32::from(p), 1_050_000);
            assert_eq!(PllFrequencyKhz::from(1_050_000_u32), p);
            assert_eq!(p.to_string(), "1050000 kHz");
            assert_ne!(format!("{p:?}"), "");
        }

        assert!(ClockIslandMask::new(0).is_err());
        let m1 = ClockIslandMask::new(0b0011).unwrap_or(ClockIslandMask(0));
        let m2 = ClockIslandMask::new(0b0101).unwrap_or(ClockIslandMask(0));
        let merged = m1.union(m2);
        assert_eq!(u64::from(merged), 0b0111);
        assert_eq!(ClockIslandMask::from(0b0111_u64), merged);
        assert!(merged.contains_all(m1));
        assert!(!m1.contains_all(merged));
        assert_ne!(merged.to_string(), "");
        assert_ne!(format!("{merged:?}"), "");

        assert!(DmaQueueIndex::new(4, 4).is_err());
        let q = DmaQueueIndex::new(2, 4).unwrap_or(DmaQueueIndex(0));
        assert_eq!(q.as_u16(), 2);
        assert_eq!(u16::from(q), 2);
        assert_eq!(DmaQueueIndex::from(2_u16), q);
        assert_eq!(q.to_string(), "2");
        assert_ne!(format!("{q:?}"), "");

        assert!(IciPortId::new_for_generation(4, TpuGeneration::V6e).is_err());
        assert!(IciPortId::new_for_generation(6, TpuGeneration::V4).is_err());
        let port = IciPortId::new_for_generation(5, TpuGeneration::V4).unwrap_or(IciPortId(0));
        assert_eq!(port.as_u8(), 5);
        assert_eq!(u8::from(port), 5);
        assert_eq!(IciPortId::from(5_u8), port);
        assert_eq!(port.to_string(), "5");
        assert_ne!(format!("{port:?}"), "");

        assert!(VirtualChannelId::new(4).is_err());
        let vc = VirtualChannelId::new(1).unwrap_or(VirtualChannelId(0));
        assert_eq!(vc.as_u8(), 1);
        assert_eq!(u8::from(vc), 1);
        assert_eq!(VirtualChannelId::from(1_u8), vc);
        assert_eq!(vc.to_string(), "VC1");
        assert_ne!(format!("{vc:?}"), "");
    }
}
