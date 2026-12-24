//! Post-`v0.0.54` strongly-typed hardware, `PCIe` switch, `SparseCore` SG-DMA, multi-rack
//! optical OCS pod, `FlashAttentionGrad` tile, and zero-copy host-aliasing domain types.

use bitflags::bitflags;
use derive_more::{Display, From, Into};

use crate::error::{LibTpuError, LibTpuResult};

/// Inherited `SCM_RIGHTS` Unix-socket `VFIO` / `Gasket` daemon lease file descriptor (`VfioDaemonLeaseFd`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("vfio_lease_fd({_0})")]
pub struct VfioDaemonLeaseFd(pub i32);

impl VfioDaemonLeaseFd {
    /// Validates a non-negative POSIX file descriptor inherited from a VFIO lease daemon.
    ///
    /// # Arguments
    ///
    /// * `raw_fd` - Candidate POSIX file descriptor (`>= 0`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `raw_fd < 0`.
    pub fn new(raw_fd: i32) -> LibTpuResult<Self> {
        if raw_fd < 0 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "vfio_daemon_lease_fd",
                reason: format!("VFIO daemon lease fd must be >= 0, got {raw_fd}"),
            });
        }
        Ok(Self(raw_fd))
    }

    /// Returns the underlying raw POSIX file descriptor.
    #[must_use]
    pub const fn as_raw_fd(self) -> i32 {
        self.0
    }
}

/// `32`-byte `Blake3` digest over a vendor-signed bare-metal HIB management-controller microcode image (`HibMicrocodeImageDigest`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, From, Into)]
pub struct HibMicrocodeImageDigest(pub [u8; 32]);

impl HibMicrocodeImageDigest {
    /// Computes the `Blake3` [`HibMicrocodeImageDigest`] over `image_bytes`.
    ///
    /// # Arguments
    ///
    /// * `image_bytes` - Raw vendor-signed HIB microcode binary bytes.
    #[must_use]
    pub fn from_microcode_bytes(image_bytes: &[u8]) -> Self {
        Self(*blake3::hash(image_bytes).as_bytes())
    }

    /// Returns the 32-byte digest slice.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

bitflags! {
    /// Hardware `MXU0..MXU3` systolic array clock-island enable bitmask (`MxuSystolicIslandMask`).
    #[repr(transparent)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
    pub struct MxuSystolicIslandMask: u8 {
        /// Primary `TensorCore 0` systolic array `0` (`MXU0`).
        const MXU0 = 0b0001;
        /// Primary `TensorCore 0` systolic array `1` (`MXU1`).
        const MXU1 = 0b0010;
        /// Secondary / Megacore `TensorCore 1` systolic array `2` (`MXU2`).
        const MXU2 = 0b0100;
        /// Secondary / Megacore `TensorCore 1` systolic array `3` (`MXU3`).
        const MXU3 = 0b1000;
        /// Dual-`MXU` configuration (`MXU0 | MXU1`, `v5e` / single-core).
        const DUAL_MXU = Self::MXU0.bits() | Self::MXU1.bits();
        /// Quad-`MXU` configuration (`MXU0..MXU3`, `v4` / `v5p` / `v6e` / `v7x`).
        const QUAD_MXU = Self::MXU0.bits() | Self::MXU1.bits() | Self::MXU2.bits() | Self::MXU3.bits();
    }
}

impl MxuSystolicIslandMask {
    /// Returns the number of active systolic `MXU` islands in this mask (`0..=4`).
    #[must_use]
    pub const fn active_mxu_count(self) -> u32 {
        self.bits().count_ones()
    }
}

/// Negotiated `PCIe` link speed generation (`PCI_EXP_LNKSTA` bits `3:0`, `PcieLinkSpeedGen`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display)]
pub enum PcieLinkSpeedGen {
    /// `PCIe` Gen3 (`8.0 GT/s`, `~15.75 GB/s` x16).
    #[display("Gen3")]
    Gen3_8GT = 3,
    /// `PCIe` Gen4 (`16.0 GT/s`, `~31.51 GB/s` x16).
    #[display("Gen4")]
    Gen4_16GT = 4,
    /// `PCIe` Gen5 (`32.0 GT/s`, `~63.02 GB/s` x16).
    #[display("Gen5")]
    Gen5_32GT = 5,
    /// `PCIe` Gen6 (`64.0 GT/s`, `~121.0 GB/s` x16 PAM4).
    #[display("Gen6")]
    Gen6_64GT = 6,
}

impl PcieLinkSpeedGen {
    /// Parses a `PCI_EXP_LNKSTA` speed code (`3..=6`) into [`PcieLinkSpeedGen`].
    ///
    /// # Arguments
    ///
    /// * `lnksta_speed` - Raw 4-bit `PCIe` link speed code (`3..=6`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `lnksta_speed` is outside `3..=6`.
    pub fn from_lnksta_code(lnksta_speed: u8) -> LibTpuResult<Self> {
        match lnksta_speed {
            3 => Ok(Self::Gen3_8GT),
            4 => Ok(Self::Gen4_16GT),
            5 => Ok(Self::Gen5_32GT),
            6 => Ok(Self::Gen6_64GT),
            other => Err(LibTpuError::InvalidArgument {
                parameter: "pcie_link_speed_gen",
                reason: format!(
                    "Unsupported PCIe link speed generation code {other} (expected 3..=6)"
                ),
            }),
        }
    }

    /// Computes theoretical unidirectional payload bandwidth in `MB/s` for `lanes` (`1..=16`).
    ///
    /// # Arguments
    ///
    /// * `lanes` - Negotiated `PCIe` lane width (`1`, `2`, `4`, `8`, or `16`).
    #[must_use]
    pub const fn theoretical_x_bandwidth_mbs(self, lanes: u8) -> u64 {
        let per_lane_mbs: u64 = match self {
            Self::Gen3_8GT => 985,
            Self::Gen4_16GT => 1_969,
            Self::Gen5_32GT => 3_938,
            Self::Gen6_64GT => 7_563,
        };
        per_lane_mbs * (lanes as u64)
    }
}

/// Deduplicated physical-HBM `SparseCore` dirty vocabulary row index (`SparseCoreDirtyRowIndex`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("{_0}")]
pub struct SparseCoreDirtyRowIndex(pub u32);

impl SparseCoreDirtyRowIndex {
    /// Validates `row_index < table_rows` and constructs a [`SparseCoreDirtyRowIndex`].
    ///
    /// # Arguments
    ///
    /// * `row_index` - Candidate vocabulary row index.
    /// * `table_rows` - Total vocabulary row count.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `u64::from(row_index) >= table_rows`.
    pub fn new_checked(row_index: u32, table_rows: u64) -> LibTpuResult<Self> {
        if u64::from(row_index) >= table_rows {
            return Err(LibTpuError::InvalidArgument {
                parameter: "sparsecore_dirty_row_index",
                reason: format!("Row index {row_index} >= table_rows {table_rows}"),
            });
        }
        Ok(Self(row_index))
    }

    /// Computes the physical HBM byte offset of this row inside a table starting at `table_base_hbm`.
    ///
    /// # Arguments
    ///
    /// * `table_base_hbm` - Physical HBM base offset of row `0`.
    /// * `row_stride_bytes` - Byte width of one embedding row (`feature_width * elem_bytes`).
    #[must_use]
    pub const fn physical_hbm_row_offset(self, table_base_hbm: u64, row_stride_bytes: u64) -> u64 {
        table_base_hbm.saturating_add((self.0 as u64).saturating_mul(row_stride_bytes))
    }
}

/// Maximum coalesced dirty-row descriptors per `PhysicalHibDmaEngine` SG-DMA submission (`SparseCoreSgDmaBatchCap`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("{_0}")]
pub struct SparseCoreSgDmaBatchCap(pub u32);

impl SparseCoreSgDmaBatchCap {
    /// Default SG-DMA batch capacity (`4,096` rows per submission).
    pub const DEFAULT_4096: Self = Self(4_096);

    /// Validates `entries` in `1..=65_536`.
    ///
    /// # Arguments
    ///
    /// * `entries` - Candidate SG-DMA descriptor batch cap (`1..=65_536`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `entries == 0` or `entries > 65_536`.
    pub fn new(entries: u32) -> LibTpuResult<Self> {
        if entries == 0 || entries > 65_536 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "xla_tpu_sparse_sg_dma_batch",
                reason: format!("SparseCore SG-DMA batch cap {entries} must be in 1..=65536"),
            });
        }
        Ok(Self(entries))
    }

    /// Returns the batch capacity as `usize`.
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }
}

/// Double-buffered `256 MiB` `tpu_v4.ko` simple-ATT streaming aperture slot (`GasketAttWindowSlot`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Display)]
pub enum GasketAttWindowSlot {
    /// Lower half (`[0 .. 256 MiB)`) of `tpu_v4.ko` `512 MiB` simple ATT (`PingWindow0`).
    #[default]
    #[display("ping_window_0")]
    PingWindow0 = 0,
    /// Upper half (`[256 MiB .. 512 MiB)`) of `tpu_v4.ko` `512 MiB` simple ATT (`PongWindow1`).
    #[display("pong_window_1")]
    PongWindow1 = 1,
}

impl GasketAttWindowSlot {
    /// Toggles between [`Self::PingWindow0`] and [`Self::PongWindow1`].
    #[must_use]
    pub const fn toggled(self) -> Self {
        match self {
            Self::PingWindow0 => Self::PongWindow1,
            Self::PongWindow1 => Self::PingWindow0,
        }
    }

    /// Computes the byte base offset of this streaming slot given `window_bytes` (`256 MiB` on `v4`).
    ///
    /// # Arguments
    ///
    /// * `window_bytes` - Per-slot streaming aperture capacity in bytes.
    #[must_use]
    pub const fn iova_base_offset(self, window_bytes: u64) -> u64 {
        (self as u64).saturating_mul(window_bytes)
    }
}

/// Physical 3D rack/cube coordinate (`4x4x4` optical OCS superpod grid, `OcsRackCoordinate`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Display)]
#[display("rack({rack_x},{rack_y},{rack_z})")]
pub struct OcsRackCoordinate {
    /// Rack coordinate along optical torus X axis.
    pub rack_x: u16,
    /// Rack coordinate along optical torus Y axis.
    pub rack_y: u16,
    /// Rack coordinate along optical torus Z axis.
    pub rack_z: u16,
}

impl OcsRackCoordinate {
    /// Constructs a new [`OcsRackCoordinate`].
    ///
    /// # Arguments
    ///
    /// * `rack_x` - Optical torus X rack coordinate.
    /// * `rack_y` - Optical torus Y rack coordinate.
    /// * `rack_z` - Optical torus Z rack coordinate.
    #[must_use]
    pub const fn new(rack_x: u16, rack_y: u16, rack_z: u16) -> Self {
        Self {
            rack_x,
            rack_y,
            rack_z,
        }
    }

    /// Computes the Manhattan hop distance between two optical OCS racks.
    ///
    /// # Arguments
    ///
    /// * `other` - Target [`OcsRackCoordinate`].
    #[must_use]
    pub const fn manhattan_distance(self, other: Self) -> u32 {
        (self.rack_x.abs_diff(other.rack_x) as u32)
            + (self.rack_y.abs_diff(other.rack_y) as u32)
            + (self.rack_z.abs_diff(other.rack_z) as u32)
    }
}

/// Double-buffered optical ring chunk size (`256 KiB..=64 MiB`) for `>= 256 MiB` pod collectives (`PodCollectiveChunkSizeBytes`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("{_0}B")]
pub struct PodCollectiveChunkSizeBytes(pub u64);

impl PodCollectiveChunkSizeBytes {
    /// Default pipelined optical ring chunk size (`8 MiB`).
    pub const DEFAULT_8_MIB: Self = Self(8 * 1024 * 1024);

    /// Validates `mib` in `1..=64` MiB.
    ///
    /// # Arguments
    ///
    /// * `mib` - Requested optical ring chunk size in mebibytes (`1..=64`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `mib == 0` or `mib > 64`.
    pub fn from_mib(mib: u64) -> LibTpuResult<Self> {
        if mib == 0 || mib > 64 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "xla_tpu_pod_ring_chunk_mib",
                reason: format!("Pod collective ring chunk {mib} MiB must be in 1..=64 MiB"),
            });
        }
        Ok(Self(mib * 1024 * 1024))
    }

    /// Returns the chunk size in bytes.
    #[must_use]
    pub const fn as_bytes(self) -> u64 {
        self.0
    }
}

/// Multi-host / multi-rack collective ring topology hierarchy (`HierarchicalPodRingMode`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Display)]
pub enum HierarchicalPodRingMode {
    /// Single-host or `<= 8`-chip 1D bidirectional on-die `ICI` ring (`IntraSlice1DRing`).
    #[default]
    #[display("intra_slice_1d_ring")]
    IntraSlice1DRing = 0,
    /// `16`–`64`-chip 2D twisted-torus bidirectional `VC0`/`VC1` optical ring (`Twisted2DTorusBidirectional`).
    #[display("twisted_2d_torus_bidirectional")]
    Twisted2DTorusBidirectional = 1,
    /// `64`–`8,960`-chip 3-tier (`ICI` + `4x4x4` 3D optical OCS + `MegaScale` DCN) hybrid (`MultiRack3DOcsPlusDcnHybrid`).
    #[display("multi_rack_3d_ocs_dcn_hybrid")]
    MultiRack3DOcsPlusDcnHybrid = 2,
}

impl HierarchicalPodRingMode {
    /// Selects the optimal [`HierarchicalPodRingMode`] for `total_chips` across `rack_count` racks.
    ///
    /// # Arguments
    ///
    /// * `total_chips` - Total participating TPU chips.
    /// * `rack_count` - Number of participating physical TPU racks.
    #[must_use]
    pub const fn select_for_topology(total_chips: u32, rack_count: u32) -> Self {
        if total_chips >= 64 || rack_count > 1 {
            Self::MultiRack3DOcsPlusDcnHybrid
        } else if total_chips > 8 {
            Self::Twisted2DTorusBidirectional
        } else {
            Self::IntraSlice1DRing
        }
    }
}

/// Streaming SIMD backward `FlashAttentionGrad` tile geometry (`FlashAttentionBwdTileGeometry`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Display)]
#[display("bwd_tile(br_q={br_q},bc_kv={bc_kv},d_step={head_dim_step})")]
pub struct FlashAttentionBwdTileGeometry {
    /// Query row block size (`B_r`, e.g. `32` or `64`).
    pub br_q: u16,
    /// Key/value column block size (`B_c`, e.g. `32` or `64`).
    pub bc_kv: u16,
    /// Per-head embedding dimension step (`D`, e.g. `64` or `128`).
    pub head_dim_step: u16,
}

impl FlashAttentionBwdTileGeometry {
    /// Default L1-resident SIMD backward tile geometry (`32 x 32 x 64`).
    pub const DEFAULT_32X32X64: Self = Self {
        br_q: 32,
        bc_kv: 32,
        head_dim_step: 64,
    };

    /// Validates positive `(br_q, bc_kv, head_dim_step)` dimensions (`1..=256`).
    ///
    /// # Arguments
    ///
    /// * `br_q` - Query block rows (`1..=256`).
    /// * `bc_kv` - Key/value block rows (`1..=256`).
    /// * `head_dim_step` - Head dimension step (`1..=256`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if any tile dimension is `0` or `> 256`.
    pub fn new(br_q: u16, bc_kv: u16, head_dim_step: u16) -> LibTpuResult<Self> {
        if br_q == 0
            || br_q > 256
            || bc_kv == 0
            || bc_kv > 256
            || head_dim_step == 0
            || head_dim_step > 256
        {
            return Err(LibTpuError::InvalidArgument {
                parameter: "flash_attention_bwd_tile_geometry",
                reason: format!(
                    "Invalid FlashAttentionBwdTileGeometry ({br_q}, {bc_kv}, {head_dim_step}); expected 1..=256"
                ),
            });
        }
        Ok(Self {
            br_q,
            bc_kv,
            head_dim_step,
        })
    }
}

/// Host-pointer aliasing policy for CPU `donate_argnums` and `PrivateUse1` tensors (`DonatedHostAliasPolicy`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Display)]
pub enum DonatedHostAliasPolicy {
    /// Conservative staged copy into `SimulatedTpuHal` HBM (`CopyStagedFallback`).
    #[display("copy")]
    CopyStagedFallback = 0,
    /// Zero-staging in-place mutation over `64`-byte-aligned donated host buffers (`ZeroCopyMutableAligned64B`).
    #[default]
    #[display("zero_copy_donated")]
    ZeroCopyMutableAligned64B = 1,
    /// Direct zero-copy read-only forwarding of contiguous `PrivateUse1` / `DLPack` `F32` pointers (`DirectPrivateUse1ReadOnlyView`).
    #[display("direct_privateuse1_f32")]
    DirectPrivateUse1ReadOnlyView = 2,
}

impl DonatedHostAliasPolicy {
    /// Parses `--xla_tpu_zero_copy_donated_host` flag tokens into [`DonatedHostAliasPolicy`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Flag token (`"false"`/`"0"`/`"copy"`, `"true"`/`"1"`/`"zero_copy_donated"`, or `"direct_privateuse1_f32"`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `raw` is not a recognized policy token.
    pub fn from_flag_str(raw: &str) -> LibTpuResult<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "false" | "0" | "copy" => Ok(Self::CopyStagedFallback),
            "true" | "1" | "auto" | "zero_copy_donated" => Ok(Self::ZeroCopyMutableAligned64B),
            "direct_privateuse1_f32" | "privateuse1" => Ok(Self::DirectPrivateUse1ReadOnlyView),
            other => Err(LibTpuError::InvalidArgument {
                parameter: "xla_tpu_zero_copy_donated_host",
                reason: format!(
                    "Expected 'true', 'false', 'copy', 'zero_copy_donated', or 'direct_privateuse1_f32', got '{other}'"
                ),
            }),
        }
    }
}
