//! Inter-Chip Interconnect (`ICI`) ports, virtual channels, and 3D torus mesh coordinates.

#[allow(clippy::wildcard_imports)]
use super::*;
use crate::error::{LibTpuError, LibTpuResult};
use crate::types::address::{ByteSize, PciDeviceId, PciVendorId};
use bytemuck::{Pod, Zeroable};
use derive_more::{Display, From, Into};
use num_enum::{IntoPrimitive, TryFromPrimitive};

/// Strongly-typed physical `SparseCore` COO/CSR hardware DMA queue identifier (`SparseCoreDmaQueueId`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("sc_dma_q{_0}")]
pub struct SparseCoreDmaQueueId(pub u8);

impl SparseCoreDmaQueueId {
    /// Constructs a bounds-checked [`SparseCoreDmaQueueId`] in `0..MAX_SPARSECORE_DMA_QUEUES`.
    ///
    /// # Arguments
    ///
    /// * `queue_id` - Zero-based `SparseCore` COO/CSR DMA queue index (`0..8`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `queue_id >= MAX_SPARSECORE_DMA_QUEUES`.
    pub fn new(queue_id: u8) -> LibTpuResult<Self> {
        if queue_id >= MAX_SPARSECORE_DMA_QUEUES {
            return Err(LibTpuError::InvalidArgument {
                parameter: "sparsecore_dma_queue_id",
                reason: format!(
                    "SparseCore DMA queue {queue_id} >= MAX_SPARSECORE_DMA_QUEUES ({MAX_SPARSECORE_DMA_QUEUES})"
                ),
            });
        }
        Ok(Self(queue_id))
    }

    /// Returns the raw 8-bit `SparseCore` DMA queue ordinal.
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self.0
    }
}

/// Strongly-typed power-of-two bucket count for hardware `SparseCore` COO/CSR key deduplication (`CooDedupBucketCount`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("{_0}_buckets")]
pub struct CooDedupBucketCount(pub u32);

impl CooDedupBucketCount {
    /// Constructs a power-of-two [`CooDedupBucketCount`] `>= MIN_COO_DEDUP_BUCKETS`.
    ///
    /// # Arguments
    ///
    /// * `buckets` - Power-of-two hash/radix deduplication bucket count (`>= 16`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `buckets < MIN_COO_DEDUP_BUCKETS` or is not a power of two.
    pub fn new(buckets: u32) -> LibTpuResult<Self> {
        if buckets < MIN_COO_DEDUP_BUCKETS || !buckets.is_power_of_two() {
            return Err(LibTpuError::InvalidArgument {
                parameter: "coo_dedup_bucket_count",
                reason: format!("COO dedup bucket count {buckets} must be a power of two >= 16"),
            });
        }
        Ok(Self(buckets))
    }

    /// Returns the bucket count widened to `usize`.
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }
}

/// Execution and memory-residency mode for `1M+`-row `SparseCore` embedding mutations (`EmbeddingMutationResidency`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Display)]
pub enum EmbeddingMutationResidency {
    /// Downstream `gather`/`slice` probe elides full-table `64 MiB+` clone (`ProbedDeltaElided`).
    #[default]
    #[display("probed_delta_elided")]
    ProbedDeltaElided = 0,
    /// Un-elided full table mutated zero-copy in-place via `BufferDonationPair` (`InPlaceDonatedHbm`).
    #[display("in_place_donated_hbm")]
    InPlaceDonatedHbm = 1,
    /// Un-elided full table mutated via physical `SC0..SC3` COO/CSR sort-and-dedup DMA queues (`PhysicalSparseCoreDma`).
    #[display("physical_sparsecore_dma")]
    PhysicalSparseCoreDma = 2,
}

impl EmbeddingMutationResidency {
    /// Converts a raw 8-bit discriminant into [`EmbeddingMutationResidency`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw residency discriminant (`0..=2`).
    #[must_use]
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            0 => Self::ProbedDeltaElided,
            1 => Self::InPlaceDonatedHbm,
            _ => Self::PhysicalSparseCoreDma,
        }
    }

    /// Returns the raw 8-bit discriminant of this [`EmbeddingMutationResidency`].
    #[must_use]
    pub const fn as_raw(self) -> u8 {
        self as u8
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
    /// Parses a TPU generation from an architecture or GCE accelerator SKU identifier (e.g., `"v4"`, `"tpu_v5e"`, `"v5litepod-4"`, `"v6e-4"`, `"ct6e-standard-4t"`,
    ///
    /// `"trillium"`, `"tpu7x"`).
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

    /// Returns the host-addressable HBM capacity per logical device in bytes (`ByteSize`).
    ///
    /// On 64-bit targets, equals [`Self::hbm_bytes_per_device`]. On 32-bit `wasm32` targets where
    /// `usize` cannot represent `>= 4 GiB`, clamps to the default `512 MiB` linear-memory cap
    /// (`WasmLinearMemoryHbmCapBytes::DEFAULT_32BIT_512_MIB`) while [`Self::hbm_bytes_per_device`]
    /// continues reporting the full 64-bit architectural HBM capacity.
    #[must_use]
    pub const fn hbm_capacity_bytes(self) -> ByteSize {
        #[cfg(target_pointer_width = "64")]
        {
            #[allow(clippy::cast_possible_truncation)]
            ByteSize(self.hbm_bytes_per_device() as usize)
        }
        #[cfg(target_pointer_width = "32")]
        {
            let _ = self;
            ByteSize(512 * 1024 * 1024)
        }
    }

    /// Returns the default linear-memory emulated HBM cap in bytes for `pointer_width_bits`
    /// (`512 MiB` when `pointer_width_bits <= 32`, or [`Self::hbm_bytes_per_device`] on 64-bit hosts).
    ///
    /// # Arguments
    ///
    /// * `pointer_width_bits` - Target pointer bit-width (`32` or `64`).
    #[must_use]
    pub const fn default_linear_memory_hbm_cap_bytes(self, pointer_width_bits: u32) -> u64 {
        if pointer_width_bits <= 32 {
            crate::types::web_wgsl::WasmLinearMemoryHbmCapBytes::DEFAULT_32BIT_512_MIB.0
        } else {
            self.hbm_bytes_per_device()
        }
    }

    /// Returns the 64-bit HBM capacity per logical device in bytes (`u64`), remaining exact on 32-bit and 64-bit hosts alike.
    #[must_use]
    pub const fn hbm_bytes_per_device(self) -> u64 {
        match self {
            Self::V2 => 8 * 1024 * 1024 * 1024,
            Self::V3 | Self::V4Lite | Self::V5e => 16 * 1024 * 1024 * 1024,
            Self::V4 | Self::V6e => 32 * 1024 * 1024 * 1024,
            Self::V5p => 95 * 1024 * 1024 * 1024,
            Self::V7x => 192 * 1024 * 1024 * 1024,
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

    /// Returns the 64-bit total HBM capacity per physical TPU chip in bytes (`u64`), remaining
    /// exact across 32-bit and 64-bit hosts.
    #[must_use]
    pub const fn hbm_bytes_per_chip(self) -> u64 {
        match self {
            Self::V2 | Self::V4Lite | Self::V5e => 16 * 1024 * 1024 * 1024,
            Self::V3 | Self::V4 | Self::V6e => 32 * 1024 * 1024 * 1024,
            Self::V5p => 95 * 1024 * 1024 * 1024,
            Self::V7x => 192 * 1024 * 1024 * 1024,
        }
    }

    /// Returns the host-addressable total HBM capacity per physical TPU chip in bytes (`ByteSize`).
    #[must_use]
    pub const fn hbm_capacity_bytes_per_chip(self) -> ByteSize {
        #[cfg(target_pointer_width = "64")]
        {
            #[allow(clippy::cast_possible_truncation)]
            ByteSize(self.hbm_bytes_per_chip() as usize)
        }
        #[cfg(target_pointer_width = "32")]
        {
            ByteSize((512 * 1024 * 1024) * (self.logical_devices_per_chip() as usize))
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

/// Maximum basis-points utilization (`10_000` = `100.00%`).
pub const MAX_BASIS_POINTS_UTILIZATION: u16 = 10_000;

/// Device `reset_on_open` preservation policy during `/dev/accel*` or `vfio-pci` attach (`ResetOnOpenPolicy`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Display)]
pub enum ResetOnOpenPolicy {
    /// Preserve pre-initialized ungated `PXC_CSRS` clock islands when already locked (`PreserveUngatedClockIslands`).
    #[default]
    #[display("preserve_ungated_clock_islands")]
    PreserveUngatedClockIslands = 0,
    /// Force a clean kernel FLR / `reset_on_open == 1` cycle before microcode upload (`TriggerKernelReset`).
    #[display("trigger_kernel_reset")]
    TriggerKernelReset = 1,
    /// Guest `sysfs` `reset_on_open` attribute is read-only or hypervisor-locked (`ReadOnlySysfsLocked`).
    #[display("read_only_sysfs_locked")]
    ReadOnlySysfsLocked = 2,
}

impl ResetOnOpenPolicy {
    /// Converts a raw 8-bit discriminant into [`ResetOnOpenPolicy`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw policy discriminant (`0..=2`).
    #[must_use]
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            0 => Self::PreserveUngatedClockIslands,
            1 => Self::TriggerKernelReset,
            _ => Self::ReadOnlySysfsLocked,
        }
    }

    /// Returns the raw 8-bit discriminant of this [`ResetOnOpenPolicy`].
    #[must_use]
    pub const fn as_raw(self) -> u8 {
        self as u8
    }
}

/// Provenance classification of the active BAR0/HIB microcode state (`FirmwareBlobSourceKind`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Display)]
pub enum FirmwareBlobSourceKind {
    /// Hardware clock islands were already ungated by host boot firmware (`PreUngatedHardware`).
    #[default]
    #[display("pre_ungated_hardware")]
    PreUngatedHardware = 0,
    /// Firmware image loaded from `/lib/firmware/google/` via Linux firmware class (`SysfsFirmwareClass`).
    #[display("sysfs_firmware_class")]
    SysfsFirmwareClass = 1,
    /// Firmware image resident in BAR0 HIB management-controller mailbox (`HibMailboxResident`).
    #[display("hib_mailbox_resident")]
    HibMailboxResident = 2,
    /// Deterministic test microcode image supplied via `MicrocodeUploadPort` (`InjectedTestImage`).
    #[display("injected_test_image")]
    InjectedTestImage = 3,
}

impl FirmwareBlobSourceKind {
    /// Converts a raw 8-bit discriminant into [`FirmwareBlobSourceKind`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw firmware provenance discriminant (`0..=3`).
    #[must_use]
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            0 => Self::PreUngatedHardware,
            1 => Self::SysfsFirmwareClass,
            2 => Self::HibMailboxResident,
            _ => Self::InjectedTestImage,
        }
    }

    /// Returns the raw 8-bit discriminant of this [`FirmwareBlobSourceKind`].
    #[must_use]
    pub const fn as_raw(self) -> u8 {
        self as u8
    }
}

/// Hardware performance-monitoring unit (`PMU`) counter plane classification (`PmuCounterDomain`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Display)]
pub enum PmuCounterDomain {
    /// `TensorCore` `MXU` systolic multiply-accumulate array (`MxuSystolicArray`).
    #[default]
    #[display("mxu_systolic_array")]
    MxuSystolicArray = 0,
    /// `TensorCore` `VPU` / `EUP` vector pipeline (`VpuVectorPipeline`).
    #[display("vpu_vector_pipeline")]
    VpuVectorPipeline = 1,
    /// On-package HBM2e/HBM3/HBM3e memory controller channels (`HbmMemoryController`).
    #[display("hbm_memory_controller")]
    HbmMemoryController = 2,
    /// Scoped `VMEM` scratchpad SRAM banks (`VmemScratchpadBanks`).
    #[display("vmem_scratchpad_banks")]
    VmemScratchpadBanks = 3,
    /// Physical `SparseCore` (`SC0..SC3`) COO/CSR sort-and-dedup queues (`SparseCoreSortDedup`).
    #[display("sparsecore_sort_dedup")]
    SparseCoreSortDedup = 4,
    /// Optical / electrical Inter-Chip Interconnect (`ICI`) router ports (`OpticalIciRouter`).
    #[display("optical_ici_router")]
    OpticalIciRouter = 5,
}

impl PmuCounterDomain {
    /// Ordered array of all six hardware `PMU` counter domains.
    pub const ALL: [Self; 6] = [
        Self::MxuSystolicArray,
        Self::VpuVectorPipeline,
        Self::HbmMemoryController,
        Self::VmemScratchpadBanks,
        Self::SparseCoreSortDedup,
        Self::OpticalIciRouter,
    ];

    /// Converts a raw 8-bit domain discriminant into [`PmuCounterDomain`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw `PMU` domain discriminant (`0..=5`).
    #[must_use]
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            0 => Self::MxuSystolicArray,
            1 => Self::VpuVectorPipeline,
            2 => Self::HbmMemoryController,
            3 => Self::VmemScratchpadBanks,
            4 => Self::SparseCoreSortDedup,
            _ => Self::OpticalIciRouter,
        }
    }

    /// Returns the raw 8-bit discriminant of this [`PmuCounterDomain`].
    #[must_use]
    pub const fn as_raw(self) -> u8 {
        self as u8
    }

    /// Returns the canonical `tensorflow.profiler.XStatMetadata` key prefix for this `PMU` domain.
    #[must_use]
    pub const fn xstat_prefix(self) -> &'static str {
        match self {
            Self::MxuSystolicArray => "pmu_mxu",
            Self::VpuVectorPipeline => "pmu_vpu",
            Self::HbmMemoryController => "pmu_hbm",
            Self::VmemScratchpadBanks => "pmu_vmem",
            Self::SparseCoreSortDedup => "pmu_sc",
            Self::OpticalIciRouter => "pmu_ici",
        }
    }
}

/// Hardware `PMU` elapsed or active clock cycle counter (`PmuCycleCount`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Display, From, Into,
)]
#[display("{_0}_cycles")]
pub struct PmuCycleCount(pub u64);

impl PmuCycleCount {
    /// Saturating cycle accumulation returning the summed [`PmuCycleCount`].
    ///
    /// # Arguments
    ///
    /// * `rhs` - Additional cycle count to accumulate.
    #[must_use]
    pub const fn saturating_add(self, rhs: Self) -> Self {
        Self(self.0.saturating_add(rhs.0))
    }

    /// Returns the raw 64-bit cycle count.
    #[must_use]
    pub const fn as_u64(self) -> u64 {
        self.0
    }
}

/// Exact integer basis-points utilization (`0..=10_000` = `0.00%..=100.00%`) (`BasisPointsUtilization`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Display, From, Into,
)]
#[display("{_0}_bps")]
pub struct BasisPointsUtilization(pub u16);

impl BasisPointsUtilization {
    /// Constructs a validated [`BasisPointsUtilization`] in `0..=MAX_BASIS_POINTS_UTILIZATION`.
    ///
    /// # Arguments
    ///
    /// * `bps` - Basis points value (`0..=10_000`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `bps > 10_000`.
    pub fn new(bps: u16) -> LibTpuResult<Self> {
        if bps > MAX_BASIS_POINTS_UTILIZATION {
            return Err(LibTpuError::InvalidArgument {
                parameter: "basis_points_utilization",
                reason: format!("Basis points {bps} exceeds 10000 (100.00%)"),
            });
        }
        Ok(Self(bps))
    }

    /// Computes clamped integer basis points (`0..=10_000`) from `(numerator, denominator)`.
    ///
    /// # Arguments
    ///
    /// * `numerator` - Active cycles or achieved bandwidth numerator.
    /// * `denominator` - Total elapsed cycles or peak bandwidth denominator.
    #[must_use]
    pub fn from_ratio(numerator: u64, denominator: u64) -> Self {
        if denominator == 0 {
            return Self(0);
        }
        let scaled = u128::from(numerator).saturating_mul(u128::from(MAX_BASIS_POINTS_UTILIZATION))
            / u128::from(denominator);
        let clamped = scaled.min(u128::from(MAX_BASIS_POINTS_UTILIZATION));
        Self(u16::try_from(clamped).unwrap_or(MAX_BASIS_POINTS_UTILIZATION))
    }

    /// Returns the basis-points value (`0..=10_000`).
    #[must_use]
    pub const fn as_u16(self) -> u16 {
        self.0
    }

    /// Converts basis points into a `[0.0, 100.0]` percentage `f64` for human-readable `XSpace` stats.
    #[must_use]
    pub fn as_percentage_f64(self) -> f64 {
        f64::from(self.0) / 100.0
    }
}

/// Hardware `VMEM` scratchpad SRAM bank-conflict stall cycle counter (`VmemBankConflictStalls`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Display, From, Into,
)]
#[display("{_0}_vmem_stalls")]
pub struct VmemBankConflictStalls(pub u64);

impl VmemBankConflictStalls {
    /// Returns the raw 64-bit `VMEM` bank-conflict stall cycle count.
    #[must_use]
    pub const fn as_u64(self) -> u64 {
        self.0
    }
}

/// Hardware optical/electrical `ICI` credit backpressure stall cycle counter (`IciCreditBackpressureCycles`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Display, From, Into,
)]
#[display("{_0}_ici_credit_stalls")]
pub struct IciCreditBackpressureCycles(pub u64);

impl IciCreditBackpressureCycles {
    /// Returns the raw 64-bit `ICI` credit backpressure stall cycle count.
    #[must_use]
    pub const fn as_u64(self) -> u64 {
        self.0
    }
}

/// 32-byte `Blake3` digest authenticating a signed bare-metal BAR0/HIB management-controller certificate (`SignedHibCertificateDigest`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, From, Into)]
pub struct SignedHibCertificateDigest(pub [u8; 32]);

impl SignedHibCertificateDigest {
    /// Computes the 32-byte `Blake3` [`SignedHibCertificateDigest`] over `certificate_bytes`.
    ///
    /// # Arguments
    ///
    /// * `certificate_bytes` - Raw signed HIB certificate header and microcode payload bytes.
    #[must_use]
    pub fn compute(certificate_bytes: &[u8]) -> Self {
        Self(*blake3::hash(certificate_bytes).as_bytes())
    }

    /// Returns the underlying 32-byte digest slice.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// Formats this digest as a 64-character lowercase hexadecimal string.
    #[must_use]
    pub fn to_lower_hex(&self) -> String {
        let mut hex = String::with_capacity(64);
        for &b in &self.0 {
            let hi = char::from_digit(u32::from(b >> 4), 16).unwrap_or('0');
            let lo = char::from_digit(u32::from(b & 0x0F), 16).unwrap_or('0');
            hex.push(hi);
            hex.push(lo);
        }
        hex
    }
}

impl std::fmt::Display for SignedHibCertificateDigest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.to_lower_hex())
    }
}

/// Classification of the TPU BAR0/HIB management-controller security & systolic clock-island state (`HibSiliconSecurityState`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Display)]
pub enum HibSiliconSecurityState {
    /// Multi-tenant Cloud TPU guest VM where BAR0 `PXC_CSRS` systolic clock islands are hypervisor-gated (`0`).
    #[default]
    #[display("hypervisor_gated_guest")]
    HypervisorGatedGuest = 0,
    /// Warm-attached device whose `PXC_CSRS` clock islands were pre-ungated prior to process attach (`1`).
    #[display("pre_ungated_warm_silicon")]
    PreUngatedWarmSilicon = 1,
    /// Bare-metal device unlocked via an authenticated signed HIB firmware mailbox upload (`2`).
    #[display("authenticated_bare_metal")]
    AuthenticatedBareMetal = 2,
}

impl HibSiliconSecurityState {
    /// Decodes a raw 8-bit discriminant into [`HibSiliconSecurityState`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw 8-bit discriminant (`0..=2`).
    #[must_use]
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            1 => Self::PreUngatedWarmSilicon,
            2 => Self::AuthenticatedBareMetal,
            _ => Self::HypervisorGatedGuest,
        }
    }

    /// Returns the raw 8-bit discriminant.
    #[must_use]
    pub const fn as_raw(self) -> u8 {
        self as u8
    }

    /// Returns `true` when physical `MXU0..3` and `SC0..SC3` silicon clock islands are active and unlocked.
    #[must_use]
    pub const fn is_silicon_ungated(self) -> bool {
        !matches!(self, Self::HypervisorGatedGuest)
    }
}
