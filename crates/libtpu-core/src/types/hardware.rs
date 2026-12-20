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

/// Minimum valid L2 cache capacity per core in bytes (`32 KiB`).
pub const MIN_L2_CACHE_BYTES: u32 = 32 * 1024;

/// Minimum valid shared L3 cache capacity per NUMA socket/CCD in bytes (`256 KiB`).
pub const MIN_L3_CACHE_BYTES: u64 = 256 * 1024;

/// Strongly-typed Linux `sysfs` NUMA node identifier (`NumaNodeId`, `-1` = unspecified/uniform).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("numa_{_0}")]
pub struct NumaNodeId(pub i32);

impl NumaNodeId {
    /// Constructs a validated [`NumaNodeId`], allowing `-1` (uniform/single-socket) or `>= 0`.
    ///
    /// # Arguments
    ///
    /// * `raw` - Signed NUMA node index from `/sys/bus/pci/devices/<bdf>/numa_node`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::NumaWorkerTopologyError`] if `raw < -1`.
    pub fn new(raw: i32) -> LibTpuResult<Self> {
        if raw < -1 {
            return Err(LibTpuError::numa_worker_topology_error(
                raw,
                0,
                String::new(),
                format!("NUMA node index {raw} must be >= -1"),
            ));
        }
        Ok(Self(raw))
    }

    /// Returns `true` when this [`NumaNodeId`] names an explicit non-negative socket/node (`>= 0`).
    #[must_use]
    pub const fn is_specified(self) -> bool {
        self.0 >= 0
    }

    /// Returns the raw signed 32-bit NUMA node index.
    #[must_use]
    pub const fn as_i32(self) -> i32 {
        self.0
    }
}

/// Strongly-typed count of physical CPU cores on a host socket or NUMA domain (`PhysicalCoreCount`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("{_0} cores")]
pub struct PhysicalCoreCount(pub u16);

impl PhysicalCoreCount {
    /// Constructs a non-zero [`PhysicalCoreCount`].
    ///
    /// # Arguments
    ///
    /// * `cores` - Number of physical CPU cores (`>= 1`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::NumaWorkerTopologyError`] if `cores == 0`.
    pub fn new(cores: u16) -> LibTpuResult<Self> {
        if cores == 0 {
            return Err(LibTpuError::numa_worker_topology_error(
                -1,
                0,
                String::new(),
                String::from("physical core count must be >= 1"),
            ));
        }
        Ok(Self(cores))
    }

    /// Parses a Linux `sysfs` `local_cpulist` / `cpulist` string (e.g., `"0-55,112-167"` or `"0,2,4"`),
    /// estimating physical cores by taking the first contiguous sibling range or halving dual-SMT spans.
    ///
    /// # Arguments
    ///
    /// * `cpulist` - Comma-separated CPU index or `start-end` range list from Linux `sysfs`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::NumaWorkerTopologyError`] if `cpulist` is empty or contains malformed tokens.
    pub fn parse_linux_cpulist(cpulist: &str) -> LibTpuResult<Self> {
        let trimmed = cpulist.trim();
        if trimmed.is_empty() {
            return Err(LibTpuError::numa_worker_topology_error(
                -1,
                0,
                String::new(),
                String::from("cpulist string is empty"),
            ));
        }
        let mut total_logical = 0_u32;
        let mut range_spans = 0_u32;
        let mut first_span_len = 0_u32;
        for segment in trimmed.split(',') {
            let seg = segment.trim();
            if let Some((lo_s, hi_s)) = seg.split_once('-') {
                let (Ok(lo), Ok(hi)) = (lo_s.trim().parse::<u32>(), hi_s.trim().parse::<u32>())
                else {
                    return Err(LibTpuError::numa_worker_topology_error(
                        -1,
                        0,
                        String::from(trimmed),
                        format!("invalid CPU range '{seg}'"),
                    ));
                };
                if hi < lo {
                    return Err(LibTpuError::numa_worker_topology_error(
                        -1,
                        0,
                        String::from(trimmed),
                        format!("inverted CPU range '{seg}'"),
                    ));
                }
                let span = hi - lo + 1;
                if range_spans == 0 {
                    first_span_len = span;
                }
                range_spans += 1;
                total_logical = total_logical.saturating_add(span);
            } else {
                if seg.parse::<u32>().is_err() {
                    return Err(LibTpuError::numa_worker_topology_error(
                        -1,
                        0,
                        String::from(trimmed),
                        format!("invalid CPU index '{seg}'"),
                    ));
                }
                total_logical = total_logical.saturating_add(1);
            }
        }
        let physical = if range_spans == 2 && first_span_len * 2 == total_logical {
            first_span_len
        } else {
            total_logical
        };
        let clamped = u16::try_from(physical.clamp(1, u32::from(u16::MAX))).unwrap_or(1);
        Ok(Self(clamped))
    }

    /// Returns the physical core count widened to `usize`.
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }
}

/// Strongly-typed worker thread count for host parallel execution pools (`WorkerThreadCount`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("{_0} threads")]
pub struct WorkerThreadCount(pub u16);

impl WorkerThreadCount {
    /// Constructs a non-zero [`WorkerThreadCount`].
    ///
    /// # Arguments
    ///
    /// * `threads` - Number of active worker threads (`>= 1`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::NumaWorkerTopologyError`] if `threads == 0`.
    pub fn new(threads: u16) -> LibTpuResult<Self> {
        if threads == 0 {
            return Err(LibTpuError::numa_worker_topology_error(
                -1,
                0,
                String::new(),
                String::from("worker thread count must be >= 1"),
            ));
        }
        Ok(Self(threads))
    }

    /// Returns the thread count widened to `usize`.
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }
}

/// Strongly-typed per-core L2 data cache capacity in bytes (`L2CacheBytes`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("{_0} B")]
pub struct L2CacheBytes(pub u32);

impl L2CacheBytes {
    /// Constructs a validated [`L2CacheBytes`] (`>= 32 KiB`).
    ///
    /// # Arguments
    ///
    /// * `bytes` - Per-core L2 cache capacity in bytes.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `bytes < MIN_L2_CACHE_BYTES`.
    pub fn new(bytes: u32) -> LibTpuResult<Self> {
        if bytes < MIN_L2_CACHE_BYTES {
            return Err(LibTpuError::InvalidArgument {
                parameter: "l2_cache_bytes",
                reason: format!("L2 cache size {bytes} B < {MIN_L2_CACHE_BYTES} B"),
            });
        }
        Ok(Self(bytes))
    }

    /// Returns the L2 cache capacity as `usize`.
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }
}

/// Strongly-typed shared L3 cache capacity per NUMA domain in bytes (`L3CacheBytes`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("{_0} B")]
pub struct L3CacheBytes(pub u64);

impl L3CacheBytes {
    /// Constructs a validated [`L3CacheBytes`] (`>= 256 KiB`).
    ///
    /// # Arguments
    ///
    /// * `bytes` - Shared L3 cache capacity in bytes.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `bytes < MIN_L3_CACHE_BYTES`.
    pub fn new(bytes: u64) -> LibTpuResult<Self> {
        if bytes < MIN_L3_CACHE_BYTES {
            return Err(LibTpuError::InvalidArgument {
                parameter: "l3_cache_bytes",
                reason: format!("L3 cache size {bytes} B < {MIN_L3_CACHE_BYTES} B"),
            });
        }
        Ok(Self(bytes))
    }

    /// Returns the raw 64-bit L3 cache capacity in bytes.
    #[must_use]
    pub const fn as_u64(self) -> u64 {
        self.0
    }
}

/// Physical Inter-Chip Interconnect (`ICI`) optical/electrical `SerDes` lane signaling rate (`SerdesLaneRateGbps`).
#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display)]
pub enum SerdesLaneRateGbps {
    /// `50 Gbps` PAM4 electrical/optical lane rate (`v2`/`v3`).
    #[display("50Gbps")]
    Rate50 = 50,
    /// `100 Gbps` PAM4 optical lane rate (`v4`).
    #[display("100Gbps")]
    Rate100 = 100,
    /// `200 Gbps` PAM4 optical lane rate (`v5e`).
    #[display("200Gbps")]
    Rate200 = 200,
    /// `400 Gbps` optical ICI link rate (`v5p`/`v6e`).
    #[display("400Gbps")]
    Rate400 = 400,
    /// `800 Gbps` co-packaged optical ICI link rate (`v7x` Ironwood).
    #[display("800Gbps")]
    Rate800 = 800,
}

impl SerdesLaneRateGbps {
    /// Resolves a raw gigabits-per-second integer into [`SerdesLaneRateGbps`].
    ///
    /// # Arguments
    ///
    /// * `gbps` - Negotiated lane rate (`50`, `100`, `200`, `400`, or `800`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `gbps` is not a supported ICI `SerDes` rate.
    pub fn from_gbps(gbps: u16) -> LibTpuResult<Self> {
        match gbps {
            50 => Ok(Self::Rate50),
            100 => Ok(Self::Rate100),
            200 => Ok(Self::Rate200),
            400 => Ok(Self::Rate400),
            800 => Ok(Self::Rate800),
            _ => Err(LibTpuError::InvalidArgument {
                parameter: "serdes_lane_rate_gbps",
                reason: format!("unsupported ICI SerDes lane rate {gbps} Gbps"),
            }),
        }
    }

    /// Returns the integer lane rate in `Gbps`.
    #[must_use]
    pub const fn as_gbps(self) -> u16 {
        self as u16
    }
}

/// Observed `PCIe` Function-Level Reset (`FLR`) / `/sys/class/accel/*/device/reset_on_open` state (`VfioFlrResetState`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Display)]
pub enum VfioFlrResetState {
    /// Cold power-on state prior to any host open or FLR (`0`).
    #[default]
    #[display("clean_cold_boot")]
    CleanColdBoot = 0,
    /// Kernel driver triggered `reset_on_open == 1` or `VFIO_DEVICE_RESET`, requiring full BAR0/HIB replay (`1`).
    #[display("reset_on_open_triggered")]
    ResetOnOpenTriggered = 1,
    /// Clock islands and `TensorCore` sequencer were already initialized and idle-ready (`2`).
    #[display("pre_initialized_ready")]
    PreInitializedReady = 2,
}

impl VfioFlrResetState {
    /// Converts a raw 8-bit discriminant into [`VfioFlrResetState`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw state discriminant (`0..=2`).
    #[must_use]
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            0 => Self::CleanColdBoot,
            1 => Self::ResetOnOpenTriggered,
            _ => Self::PreInitializedReady,
        }
    }

    /// Returns the raw 8-bit discriminant of this [`VfioFlrResetState`].
    #[must_use]
    pub const fn as_raw(self) -> u8 {
        self as u8
    }
}

/// Bare-metal `TensorCore` / `SparseCore` hardware dispatch graduation policy (`SequencerGraduationPolicy`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Display)]
pub enum SequencerGraduationPolicy {
    /// Keep physical BAR2 doorbells disabled and execute via host packed SIMD (`0`).
    #[default]
    #[display("conservative_host_fallback")]
    ConservativeHostFallback = 0,
    /// Enable physical `MXU`/`SparseCore` doorbells automatically once BAR0/HIB trace predicates verify ready (`1`).
    #[display("verified_trace_auto")]
    VerifiedTraceAuto = 1,
    /// Unconditionally submit binary VLIW programs to physical ASIC doorbells (`2`).
    #[display("forced_silicon")]
    ForcedSilicon = 2,
}

impl SequencerGraduationPolicy {
    /// Converts a raw 8-bit discriminant into [`SequencerGraduationPolicy`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw policy discriminant (`0..=2`).
    #[must_use]
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            0 => Self::ConservativeHostFallback,
            1 => Self::VerifiedTraceAuto,
            _ => Self::ForcedSilicon,
        }
    }

    /// Returns the raw 8-bit discriminant of this [`SequencerGraduationPolicy`].
    #[must_use]
    pub const fn as_raw(self) -> u8 {
        self as u8
    }
}

/// Maximum number of BAR0/HIB management-controller firmware staging slots (`0..8`).
pub const MAX_HIB_FIRMWARE_SLOTS: u8 = 8;

/// Minimum valid `PCIe` completion timeout threshold in microseconds (`10 µs`).
pub const MIN_PCIE_COMPLETION_TIMEOUT_US: u32 = 10;

/// Maximum valid `PCIe` completion timeout threshold in microseconds (`5,000,000 µs` = `5 s`).
pub const MAX_PCIE_COMPLETION_TIMEOUT_US: u32 = 5_000_000;

/// Maximum parallel host-to-device (`H2D`) hugepage staging worker channels (`64`).
pub const MAX_H2D_CHANNEL_COUNT: u16 = 64;

/// Maximum hardware `SparseCore` COO/CSR DMA descriptor queues per chip (`8`).
pub const MAX_SPARSECORE_DMA_QUEUES: u8 = 8;

/// Minimum power-of-two hardware COO/CSR key-deduplication hash bucket count (`16`).
pub const MIN_COO_DEDUP_BUCKETS: u32 = 16;

/// Strongly-typed BAR0/HIB firmware upload slot identifier (`HibFirmwareSlotId`, `0..8`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("fw_slot_{_0}")]
pub struct HibFirmwareSlotId(pub u8);

impl HibFirmwareSlotId {
    /// Constructs a bounds-checked [`HibFirmwareSlotId`] in `0..MAX_HIB_FIRMWARE_SLOTS`.
    ///
    /// # Arguments
    ///
    /// * `slot` - Zero-based firmware mailbox/IMEM staging slot ordinal (`0..8`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `slot >= MAX_HIB_FIRMWARE_SLOTS`.
    pub fn new(slot: u8) -> LibTpuResult<Self> {
        if slot >= MAX_HIB_FIRMWARE_SLOTS {
            return Err(LibTpuError::InvalidArgument {
                parameter: "hib_firmware_slot_id",
                reason: format!(
                    "HIB firmware slot {slot} >= MAX_HIB_FIRMWARE_SLOTS ({MAX_HIB_FIRMWARE_SLOTS})"
                ),
            });
        }
        Ok(Self(slot))
    }

    /// Returns the raw 8-bit firmware slot index.
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self.0
    }
}

/// Strongly-typed post-FLR management-controller microcode image version (`MicrocodeImageVersion`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("ucode_v{_0:#010x}")]
pub struct MicrocodeImageVersion(pub u32);

impl MicrocodeImageVersion {
    /// Constructs a validated [`MicrocodeImageVersion`], rejecting `0` and `u32::MAX`.
    ///
    /// # Arguments
    ///
    /// * `raw` - 32-bit firmware microcode build/version word.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `raw == 0` or `raw == u32::MAX`.
    pub fn new(raw: u32) -> LibTpuResult<Self> {
        if raw == 0 || raw == u32::MAX {
            return Err(LibTpuError::InvalidArgument {
                parameter: "microcode_image_version",
                reason: format!("invalid microcode image version {raw:#010x}"),
            });
        }
        Ok(Self(raw))
    }

    /// Returns the raw 32-bit microcode version word.
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self.0
    }
}

/// Strongly-typed 256-bit `Blake3` cryptographic digest of a post-FLR microcode image (`MicrocodeDigestBlake3`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, From, Into)]
pub struct MicrocodeDigestBlake3(pub [u8; 32]);

impl MicrocodeDigestBlake3 {
    /// Computes the [`MicrocodeDigestBlake3`] of a raw microcode payload slice.
    ///
    /// # Arguments
    ///
    /// * `payload` - Raw firmware microcode image bytes.
    #[must_use]
    pub fn compute(payload: &[u8]) -> Self {
        Self(*blake3::hash(payload).as_bytes())
    }

    /// Returns the underlying 32-byte digest array reference.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// Formats the 32-byte `Blake3` digest as a 64-character lowercase hexadecimal string.
    #[must_use]
    pub fn to_lower_hex(&self) -> String {
        use std::fmt::Write as _;
        let mut out = String::with_capacity(64);
        for byte in &self.0 {
            let _ = write!(out, "{byte:02x}");
        }
        out
    }
}

impl std::fmt::Display for MicrocodeDigestBlake3 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.to_lower_hex())
    }
}

/// Strongly-typed `PXC_CSRS` (`0x0403_A000..`) post-FLR clock-island bitmask (`PxcClockIslandMask`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("pxc_{_0:#018x}")]
pub struct PxcClockIslandMask(pub u64);

impl PxcClockIslandMask {
    /// Constructs a non-zero [`PxcClockIslandMask`].
    ///
    /// # Arguments
    ///
    /// * `mask` - Non-zero 64-bit `PXC_CSRS` clock-island readiness bitmask.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `mask == 0`.
    pub fn new(mask: u64) -> LibTpuResult<Self> {
        if mask == 0 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "pxc_clock_island_mask",
                reason: String::from("PXC clock island mask must be non-zero"),
            });
        }
        Ok(Self(mask))
    }

    /// Returns `true` when all bits set in `required` are set in `self`.
    ///
    /// # Arguments
    ///
    /// * `required` - Target [`PxcClockIslandMask`] whose islands must all be ungated.
    #[must_use]
    pub const fn contains_all(self, required: Self) -> bool {
        (self.0 & required.0) == required.0
    }
}

/// Strongly-typed `PCIe` Device Control 2 completion timeout budget in microseconds (`PcieCompletionTimeoutUs`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("{_0}us")]
pub struct PcieCompletionTimeoutUs(pub u32);

impl PcieCompletionTimeoutUs {
    /// Constructs a validated [`PcieCompletionTimeoutUs`] within `[10, 5_000_000]` microseconds.
    ///
    /// # Arguments
    ///
    /// * `micros` - Completion timeout budget in microseconds.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `micros` is outside `[MIN_PCIE_COMPLETION_TIMEOUT_US, MAX_PCIE_COMPLETION_TIMEOUT_US]`.
    pub fn new(micros: u32) -> LibTpuResult<Self> {
        if !(MIN_PCIE_COMPLETION_TIMEOUT_US..=MAX_PCIE_COMPLETION_TIMEOUT_US).contains(&micros) {
            return Err(LibTpuError::InvalidArgument {
                parameter: "pcie_completion_timeout_us",
                reason: format!("PCIe completion timeout {micros} us out of valid range"),
            });
        }
        Ok(Self(micros))
    }

    /// Returns the timeout value in microseconds.
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self.0
    }
}

/// Strongly-typed parallel host-to-device (`H2D`) hugepage staging channel count (`H2dChannelCount`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("{_0}_ch")]
pub struct H2dChannelCount(pub u16);

impl H2dChannelCount {
    /// Constructs a validated [`H2dChannelCount`] in `1..=MAX_H2D_CHANNEL_COUNT`.
    ///
    /// # Arguments
    ///
    /// * `channels` - Parallel H2D worker channel count (`1..=64`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `channels == 0` or `channels > MAX_H2D_CHANNEL_COUNT`.
    pub fn new(channels: u16) -> LibTpuResult<Self> {
        if channels == 0 || channels > MAX_H2D_CHANNEL_COUNT {
            return Err(LibTpuError::InvalidArgument {
                parameter: "h2d_channel_count",
                reason: format!(
                    "H2D channel count {channels} must be in 1..={MAX_H2D_CHANNEL_COUNT}"
                ),
            });
        }
        Ok(Self(channels))
    }

    /// Returns the H2D channel count widened to `usize`.
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }
}

bitflags::bitflags! {
    /// Strongly-typed bitmask selecting active physical `SparseCore` subcores (`SC0..SC3`).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct SparseCoreSubcoreMask: u8 {
        /// Physical `SparseCore` subcore `SC0` (`1 << 0`).
        const SC0 = 1 << 0;
        /// Physical `SparseCore` subcore `SC1` (`1 << 1`).
        const SC1 = 1 << 1;
        /// Physical `SparseCore` subcore `SC2` (`1 << 2`).
        const SC2 = 1 << 2;
        /// Physical `SparseCore` subcore `SC3` (`1 << 3`).
        const SC3 = 1 << 3;
        /// All four physical `SparseCore` subcores (`SC0 | SC1 | SC2 | SC3`).
        const ALL_FOUR = Self::SC0.bits() | Self::SC1.bits() | Self::SC2.bits() | Self::SC3.bits();
    }
}

impl SparseCoreSubcoreMask {
    /// Returns the number of active `SparseCore` subcores enabled in this mask (`0..=4`).
    #[must_use]
    pub const fn active_subcore_count(self) -> u32 {
        self.bits().count_ones()
    }
}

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

        assert!(NumaNodeId::new(-2).is_err());
        let uniform_numa = NumaNodeId::new(-1).unwrap_or(NumaNodeId(0));
        assert!(!uniform_numa.is_specified());
        assert_eq!(uniform_numa.as_i32(), -1);
        let node0 = NumaNodeId::new(0).unwrap_or(NumaNodeId(-1));
        assert!(node0.is_specified());
        assert_eq!(i32::from(node0), 0);
        assert_eq!(NumaNodeId::from(0_i32), node0);
        assert_eq!(node0.to_string(), "numa_0");
        assert_ne!(format!("{node0:?}"), "");

        assert!(PhysicalCoreCount::new(0).is_err());
        let cores = PhysicalCoreCount::new(56).unwrap_or(PhysicalCoreCount(1));
        assert_eq!(cores.as_usize(), 56);
        assert_eq!(u16::from(cores), 56);
        assert_eq!(PhysicalCoreCount::from(56_u16), cores);
        assert_eq!(cores.to_string(), "56 cores");
        assert_eq!(
            PhysicalCoreCount::parse_linux_cpulist("0-55,112-167"),
            Ok(PhysicalCoreCount(56))
        );
        assert_eq!(
            PhysicalCoreCount::parse_linux_cpulist("0-7,8-11"),
            Ok(PhysicalCoreCount(12))
        );
        assert_eq!(
            PhysicalCoreCount::parse_linux_cpulist("0, 2, 4, 6"),
            Ok(PhysicalCoreCount(4))
        );
        assert!(PhysicalCoreCount::parse_linux_cpulist("   ").is_err());
        assert!(PhysicalCoreCount::parse_linux_cpulist("0-abc").is_err());
        assert!(PhysicalCoreCount::parse_linux_cpulist("10-4").is_err());
        assert!(PhysicalCoreCount::parse_linux_cpulist("0,xyz").is_err());

        assert!(WorkerThreadCount::new(0).is_err());
        let wt = WorkerThreadCount::new(16).unwrap_or(WorkerThreadCount(1));
        assert_eq!(wt.as_usize(), 16);
        assert_eq!(u16::from(wt), 16);
        assert_eq!(WorkerThreadCount::from(16_u16), wt);
        assert_eq!(wt.to_string(), "16 threads");

        assert!(L2CacheBytes::new(1024).is_err());
        let l2 = L2CacheBytes::new(1024 * 1024).unwrap_or(L2CacheBytes(MIN_L2_CACHE_BYTES));
        assert_eq!(l2.as_usize(), 1_048_576);
        assert_eq!(u32::from(l2), 1_048_576);
        assert_eq!(L2CacheBytes::from(1_048_576_u32), l2);
        assert_ne!(l2.to_string(), "");

        assert!(L3CacheBytes::new(4096).is_err());
        let l3 = L3CacheBytes::new(32 * 1024 * 1024).unwrap_or(L3CacheBytes(MIN_L3_CACHE_BYTES));
        assert_eq!(l3.as_u64(), 33_554_432);
        assert_eq!(u64::from(l3), 33_554_432);
        assert_eq!(L3CacheBytes::from(33_554_432_u64), l3);
        assert_ne!(l3.to_string(), "");

        for gbps in [50_u16, 100, 200, 400, 800] {
            let rate = SerdesLaneRateGbps::from_gbps(gbps);
            assert!(rate.is_ok());
            if let Ok(r) = rate {
                assert_eq!(r.as_gbps(), gbps);
                assert_ne!(r.to_string(), "");
                assert_ne!(format!("{r:?}"), "");
            }
        }
        assert!(SerdesLaneRateGbps::from_gbps(75).is_err());

        assert_eq!(
            VfioFlrResetState::default(),
            VfioFlrResetState::CleanColdBoot
        );
        for raw in 0_u8..=3 {
            let st = VfioFlrResetState::from_raw(raw);
            assert!(st.as_raw() <= 2);
            assert_ne!(st.to_string(), "");
            assert_ne!(format!("{st:?}"), "");
        }

        assert_eq!(
            SequencerGraduationPolicy::default(),
            SequencerGraduationPolicy::ConservativeHostFallback
        );
        for raw in 0_u8..=3 {
            let pol = SequencerGraduationPolicy::from_raw(raw);
            assert!(pol.as_raw() <= 2);
            assert_ne!(pol.to_string(), "");
            assert_ne!(format!("{pol:?}"), "");
        }

        assert!(HibFirmwareSlotId::new(8).is_err());
        let fw_slot = HibFirmwareSlotId::new(3).unwrap_or(HibFirmwareSlotId(0));
        assert_eq!(fw_slot.as_u8(), 3);
        assert_eq!(u8::from(fw_slot), 3);
        assert_eq!(HibFirmwareSlotId::from(3_u8), fw_slot);
        assert_eq!(fw_slot.to_string(), "fw_slot_3");

        assert!(MicrocodeImageVersion::new(0).is_err());
        assert!(MicrocodeImageVersion::new(u32::MAX).is_err());
        let uver = MicrocodeImageVersion::new(0x0054_0119).unwrap_or(MicrocodeImageVersion(1));
        assert_eq!(uver.as_u32(), 0x0054_0119);
        assert_eq!(u32::from(uver), 0x0054_0119);
        assert_eq!(MicrocodeImageVersion::from(0x0054_0119_u32), uver);
        assert_ne!(uver.to_string(), "");

        let digest = MicrocodeDigestBlake3::compute(b"viperfish_post_flr_ucode");
        assert_eq!(digest.as_bytes().len(), 32);
        assert_eq!(digest.to_lower_hex().len(), 64);
        assert_eq!(digest.to_string(), digest.to_lower_hex());
        let raw_bytes: [u8; 32] = digest.into();
        assert_eq!(MicrocodeDigestBlake3::from(raw_bytes), digest);
        assert_ne!(format!("{digest:?}"), "");

        assert!(PxcClockIslandMask::new(0).is_err());
        let pxc_all = PxcClockIslandMask::new(0b1111).unwrap_or(PxcClockIslandMask(1));
        let pxc_sub = PxcClockIslandMask::new(0b0011).unwrap_or(PxcClockIslandMask(1));
        assert!(pxc_all.contains_all(pxc_sub));
        assert!(!pxc_sub.contains_all(pxc_all));
        assert_eq!(u64::from(pxc_all), 0b1111);
        assert_eq!(PxcClockIslandMask::from(0b1111_u64), pxc_all);
        assert_ne!(pxc_all.to_string(), "");

        assert!(PcieCompletionTimeoutUs::new(5).is_err());
        assert!(PcieCompletionTimeoutUs::new(9_000_000).is_err());
        let cto = PcieCompletionTimeoutUs::new(50_000).unwrap_or(PcieCompletionTimeoutUs(10));
        assert_eq!(cto.as_u32(), 50_000);
        assert_eq!(u32::from(cto), 50_000);
        assert_eq!(PcieCompletionTimeoutUs::from(50_000_u32), cto);
        assert_eq!(cto.to_string(), "50000us");

        assert!(H2dChannelCount::new(0).is_err());
        assert!(H2dChannelCount::new(128).is_err());
        let h2d_ch = H2dChannelCount::new(8).unwrap_or(H2dChannelCount(1));
        assert_eq!(h2d_ch.as_usize(), 8);
        assert_eq!(u16::from(h2d_ch), 8);
        assert_eq!(H2dChannelCount::from(8_u16), h2d_ch);
        assert_eq!(h2d_ch.to_string(), "8_ch");

        assert_eq!(SparseCoreSubcoreMask::ALL_FOUR.active_subcore_count(), 4);
        assert_eq!(
            (SparseCoreSubcoreMask::SC0 | SparseCoreSubcoreMask::SC2).active_subcore_count(),
            2
        );

        assert!(SparseCoreDmaQueueId::new(8).is_err());
        let sc_q = SparseCoreDmaQueueId::new(3).unwrap_or(SparseCoreDmaQueueId(0));
        assert_eq!(sc_q.as_u8(), 3);
        assert_eq!(u8::from(sc_q), 3);
        assert_eq!(SparseCoreDmaQueueId::from(3_u8), sc_q);
        assert_eq!(sc_q.to_string(), "sc_dma_q3");

        assert!(CooDedupBucketCount::new(8).is_err());
        assert!(CooDedupBucketCount::new(24).is_err());
        let buckets = CooDedupBucketCount::new(1024).unwrap_or(CooDedupBucketCount(16));
        assert_eq!(buckets.as_usize(), 1024);
        assert_eq!(u32::from(buckets), 1024);
        assert_eq!(CooDedupBucketCount::from(1024_u32), buckets);
        assert_eq!(buckets.to_string(), "1024_buckets");

        assert_eq!(
            EmbeddingMutationResidency::default(),
            EmbeddingMutationResidency::ProbedDeltaElided
        );
        for raw_res in 0_u8..=3 {
            let res = EmbeddingMutationResidency::from_raw(raw_res);
            assert!(res.as_raw() <= 2);
            assert_ne!(res.to_string(), "");
            assert_ne!(format!("{res:?}"), "");
        }

        assert_eq!(
            ResetOnOpenPolicy::default(),
            ResetOnOpenPolicy::PreserveUngatedClockIslands
        );
        for raw_ro in 0_u8..=3 {
            let ro = ResetOnOpenPolicy::from_raw(raw_ro);
            assert!(ro.as_raw() <= 2);
            assert_ne!(ro.to_string(), "");
            assert_ne!(format!("{ro:?}"), "");
        }

        assert_eq!(
            FirmwareBlobSourceKind::default(),
            FirmwareBlobSourceKind::PreUngatedHardware
        );
        for raw_fb in 0_u8..=4 {
            let fb = FirmwareBlobSourceKind::from_raw(raw_fb);
            assert!(fb.as_raw() <= 3);
            assert_ne!(fb.to_string(), "");
            assert_ne!(format!("{fb:?}"), "");
        }

        assert_eq!(
            PmuCounterDomain::default(),
            PmuCounterDomain::MxuSystolicArray
        );
        assert_eq!(PmuCounterDomain::ALL.len(), 6);
        for raw_pmu in 0_u8..=6 {
            let dom = PmuCounterDomain::from_raw(raw_pmu);
            assert!(dom.as_raw() <= 5);
            assert!(dom.xstat_prefix().starts_with("pmu_"));
            assert_ne!(dom.to_string(), "");
            assert_ne!(format!("{dom:?}"), "");
        }

        let cyc = PmuCycleCount::from(100_u64).saturating_add(PmuCycleCount(250));
        assert_eq!(cyc.as_u64(), 350);
        assert_eq!(u64::from(cyc), 350);
        assert_eq!(cyc.to_string(), "350_cycles");

        assert!(BasisPointsUtilization::new(10_001).is_err());
        assert_eq!(BasisPointsUtilization::from_ratio(50, 0).as_u16(), 0);
        assert_eq!(
            BasisPointsUtilization::from_ratio(200, 100).as_u16(),
            10_000
        );
        let bps = BasisPointsUtilization::new(7_525).unwrap_or_default();
        assert_eq!(bps.as_u16(), 7_525);
        assert_eq!(u16::from(bps), 7_525);
        assert_eq!(BasisPointsUtilization::from_ratio(7_525, 10_000), bps);
        assert!((bps.as_percentage_f64() - 75.25).abs() < 1e-9);
        assert_eq!(bps.to_string(), "7525_bps");

        let vstalls = VmemBankConflictStalls::from(42_u64);
        assert_eq!(vstalls.as_u64(), 42);
        assert_eq!(u64::from(vstalls), 42);
        assert_eq!(vstalls.to_string(), "42_vmem_stalls");

        let istalls = IciCreditBackpressureCycles::from(19_u64);
        assert_eq!(istalls.as_u64(), 19);
        assert_eq!(u64::from(istalls), 19);
        assert_eq!(istalls.to_string(), "19_ici_credit_stalls");

        let cert = SignedHibCertificateDigest::compute(b"signed_hib_v5p_cert");
        assert_eq!(cert.as_bytes().len(), 32);
        assert_eq!(cert.to_lower_hex().len(), 64);
        assert_eq!(cert.to_string(), cert.to_lower_hex());
        let cert_arr: [u8; 32] = cert.into();
        assert_eq!(SignedHibCertificateDigest::from(cert_arr), cert);

        assert_eq!(
            HibSiliconSecurityState::default(),
            HibSiliconSecurityState::HypervisorGatedGuest
        );
        assert!(!HibSiliconSecurityState::HypervisorGatedGuest.is_silicon_ungated());
        assert!(HibSiliconSecurityState::PreUngatedWarmSilicon.is_silicon_ungated());
        assert!(HibSiliconSecurityState::AuthenticatedBareMetal.is_silicon_ungated());
        for raw_sec in 0_u8..=3 {
            let st = HibSiliconSecurityState::from_raw(raw_sec);
            assert!(st.as_raw() <= 2);
            assert_ne!(st.to_string(), "");
        }

        assert!(AmxTilePaletteId::new(2).is_err());
        let pal = AmxTilePaletteId::new(1).unwrap_or(AmxTilePaletteId(0));
        assert_eq!(pal.as_u8(), 1);
        assert_eq!(u8::from(pal), 1);
        assert_eq!(AmxTilePaletteId::from(1_u8), pal);
        assert_eq!(pal.to_string(), "amx_palette_1");

        assert!(AmxTileRowCount::new(0).is_err());
        assert!(AmxTileRowCount::new(17).is_err());
        let arows = AmxTileRowCount::new(16).unwrap_or(AmxTileRowCount(1));
        assert_eq!(arows.as_u8(), 16);
        assert_eq!(u8::from(arows), 16);
        assert_eq!(AmxTileRowCount::from(16_u8), arows);
        assert_eq!(arows.to_string(), "16_rows");

        assert!(AmxTileRowBytes::new(0).is_err());
        assert!(AmxTileRowBytes::new(63).is_err());
        assert!(AmxTileRowBytes::new(68).is_err());
        let abytes = AmxTileRowBytes::new(64).unwrap_or(AmxTileRowBytes(4));
        assert_eq!(abytes.as_u16(), 64);
        assert_eq!(u16::from(abytes), 64);
        assert_eq!(AmxTileRowBytes::from(64_u16), abytes);
        assert_eq!(abytes.to_string(), "64_row_bytes");

        let xfeat = XfeatureTilePermissionFlags::AMX_FULL;
        assert!(xfeat.contains(XfeatureTilePermissionFlags::XTILECFG));
        assert!(xfeat.contains(XfeatureTilePermissionFlags::XTILEDATA));

        let sp_off = SpmemByteOffset::from(0x4000_u32);
        assert_eq!(sp_off.as_u32(), 0x4000);
        assert_eq!(u32::from(sp_off), 0x4000);
        assert_eq!(sp_off.to_string(), "spmem+0x4000");
        assert_eq!(SpmemByteOffset::try_from(0x4000_u64), Ok(sp_off));
        assert!(SpmemByteOffset::try_from(u64::MAX).is_err());
        assert_eq!(
            sp_off
                .checked_add(SpmemByteOffset(0x100))
                .and_then(|x| x.checked_sub(SpmemByteOffset(0x100))),
            Ok(sp_off)
        );
        assert!(
            SpmemByteOffset(u32::MAX)
                .checked_add(SpmemByteOffset(1))
                .is_err()
        );
        assert!(SpmemByteOffset(0).checked_sub(SpmemByteOffset(1)).is_err());

        let ocs = OcsCircuitSwitchId::from(7_u16);
        assert_eq!(ocs.as_u16(), 7);
        assert_eq!(u16::from(ocs), 7);
        assert_eq!(ocs.to_string(), "ocs_7");

        assert!(PodHostCount::new(0).is_err());
        let phosts = PodHostCount::new(16).unwrap_or(PodHostCount(1));
        assert_eq!(phosts.as_u32(), 16);
        assert_eq!(u32::from(phosts), 16);
        assert_eq!(PodHostCount::from(16_u32), phosts);
        assert_eq!(phosts.to_string(), "16_hosts");

        assert_eq!(
            VpuDenormalFlushMode::default(),
            VpuDenormalFlushMode::PreserveIeeeSubnormals
        );
        for raw_df in 0_u8..=3 {
            let df = VpuDenormalFlushMode::from_raw(raw_df);
            assert!(df.as_raw() <= 2);
            assert_ne!(df.to_string(), "");
        }
        assert_eq!(
            VpuDenormalFlushMode::for_pallas_vpu_generation(TpuGeneration::V2),
            VpuDenormalFlushMode::FlushInputsAndOutputsToPositiveZero
        );
        assert_eq!(
            VpuDenormalFlushMode::for_pallas_vpu_generation(TpuGeneration::V5p),
            VpuDenormalFlushMode::FlushSignPreservingZero
        );
        assert_eq!(
            VpuDenormalFlushMode::for_pallas_vpu_generation(TpuGeneration::V6e),
            VpuDenormalFlushMode::PreserveIeeeSubnormals
        );
        let neg_sub = f32::from_bits(0x8000_0001);
        assert_eq!(
            VpuDenormalFlushMode::PreserveIeeeSubnormals
                .apply_f32(neg_sub)
                .to_bits(),
            0x8000_0001
        );
        assert_eq!(
            VpuDenormalFlushMode::FlushInputsAndOutputsToPositiveZero
                .apply_f32(neg_sub)
                .to_bits(),
            0x0000_0000
        );
        assert_eq!(
            VpuDenormalFlushMode::FlushSignPreservingZero
                .apply_f32(neg_sub)
                .to_bits(),
            0x8000_0000
        );
        assert_eq!(
            VpuDenormalFlushMode::FlushSignPreservingZero.apply_f32(1.5_f32),
            1.5_f32
        );
        assert_eq!(
            VpuDenormalFlushMode::FlushSignPreservingZero
                .apply_f32(-0.0_f32)
                .to_bits(),
            (-0.0_f32).to_bits()
        );

        let ulp = UlpErrorBound::from(1_u32);
        assert_eq!(ulp.as_u32(), 1);
        assert_eq!(u32::from(ulp), 1);
        assert_eq!(ulp.to_string(), "1_ulp");

        let wmark = PmuRingWatermarkSlots::from(512_u32);
        assert_eq!(wmark.as_u32(), 512);
        assert_eq!(u32::from(wmark), 512);
        assert_eq!(wmark.to_string(), "512_ring_slots");

        let pnum = PmuClockScaleNumerator::from(1_000_000_000_u64);
        assert_eq!(
            pnum.as_u64(),
            PmuClockScaleNumerator::PICOS_PER_MILLISECOND.as_u64()
        );
        assert_eq!(u64::from(pnum), 1_000_000_000);
        assert_ne!(pnum.to_string(), "");

        assert!(PmuClockScaleDenominator::try_from(0_u64).is_err());
        assert_eq!(
            PmuClockScaleDenominator(0).cycles_to_picoseconds(
                PmuCycleCount(10),
                PmuClockScaleNumerator::PICOS_PER_MILLISECOND
            ),
            0
        );
        let pden = PmuClockScaleDenominator::try_from(1_000_000_u64)
            .unwrap_or(PmuClockScaleDenominator(1));
        assert_eq!(pden.as_u64(), 1_000_000);
        assert_eq!(u64::from(pden), 1_000_000);
        assert_ne!(pden.to_string(), "");
        assert_eq!(
            pden.cycles_to_picoseconds(
                PmuCycleCount(950),
                PmuClockScaleNumerator::PICOS_PER_MILLISECOND
            ),
            950_000
        );
        assert_eq!(
            PmuClockScaleDenominator(1)
                .cycles_to_picoseconds(PmuCycleCount(u64::MAX), PmuClockScaleNumerator(u64::MAX)),
            u64::MAX
        );

        assert_eq!(
            TensorCoreSpatialSplitMode::default(),
            TensorCoreSpatialSplitMode::SingleCoreFullMatrix
        );
        assert_eq!(
            TensorCoreSpatialSplitMode::select_for_contraction(TpuGeneration::V6e, 4096, 4096),
            TensorCoreSpatialSplitMode::SingleCoreFullMatrix
        );
        assert_eq!(
            TensorCoreSpatialSplitMode::select_for_contraction(TpuGeneration::V5p, 128, 128),
            TensorCoreSpatialSplitMode::SingleCoreFullMatrix
        );
        assert_eq!(
            TensorCoreSpatialSplitMode::select_for_contraction(TpuGeneration::V5p, 4096, 2048),
            TensorCoreSpatialSplitMode::DualCoreSplitM
        );
        assert_eq!(
            TensorCoreSpatialSplitMode::select_for_contraction(TpuGeneration::V4, 2048, 4096),
            TensorCoreSpatialSplitMode::DualCoreSplitN
        );
        assert_eq!(
            TensorCoreSpatialSplitMode::select_for_contraction(TpuGeneration::V5p, 128, 512),
            TensorCoreSpatialSplitMode::DualCoreSplitN
        );
        for raw_sm in 0_u8..=3 {
            let sm = TensorCoreSpatialSplitMode::from_raw(raw_sm);
            assert!(sm.as_raw() <= 2);
            assert_ne!(sm.to_string(), "");
        }

        assert_eq!(
            AmxOuterTileGeometry::default().tile_dims_m_n_k(),
            (32, 32, 32)
        );
        assert_eq!(
            AmxOuterTileGeometry::Tile16x32x32HalfM.tile_dims_m_n_k(),
            (16, 32, 32)
        );
        assert_eq!(
            AmxOuterTileGeometry::Tile32x16x32HalfN.tile_dims_m_n_k(),
            (32, 16, 32)
        );
        assert_eq!(
            AmxOuterTileGeometry::Tile64x32x32SoftwarePipelined.tile_dims_m_n_k(),
            (64, 32, 32)
        );
        assert_ne!(AmxOuterTileGeometry::Tile32x32x32FullQuad.to_string(), "");
        assert_eq!(Avx512Bf16Zen4TileShape::default().tile_mr_nr(), (16, 32));
        assert_eq!(
            Avx512Bf16Zen4TileShape::Tile8x32SkinnyM.tile_mr_nr(),
            (8, 32)
        );
        assert_ne!(
            Avx512Bf16Zen4TileShape::Tile16x32ZeroSpillZmm.to_string(),
            ""
        );

        assert!(VfioContainerLeaseFd::new_checked(0, -1, "/tmp/lease.sock").is_err());
        let lfd = VfioContainerLeaseFd::new_checked(0, 11, "/tmp/lease.sock")
            .unwrap_or(VfioContainerLeaseFd(0));
        assert_eq!(lfd.as_raw_fd(), 11);
        assert_eq!(i32::from(lfd), 11);
        assert_eq!(VfioContainerLeaseFd::from(11_i32), lfd);
        assert_eq!(lfd.to_string(), "vfio_lease_fd_11");

        let slep = SiliconLeaseEpoch::from(7_u64);
        assert_eq!(slep.as_u64(), 7);
        assert_eq!(u64::from(slep), 7);
        assert_eq!(SiliconLeaseEpoch::default().as_u64(), 0);
        assert_eq!(slep.to_string(), "silicon_lease_7");

        assert_eq!(
            SiliconClockLeaseMode::default(),
            SiliconClockLeaseMode::DirectKernelOpen
        );
        for raw_lm in 0_u8..=3 {
            let lm = SiliconClockLeaseMode::from_raw(raw_lm);
            assert!(lm.as_raw() <= 2);
            assert_ne!(lm.to_string(), "");
        }

        assert_eq!(
            OcsTopologyClass::default(),
            OcsTopologyClass::SingleHostSubSlice4
        );
        assert_eq!(
            OcsTopologyClass::classify(1, 4, TpuGeneration::V6e),
            OcsTopologyClass::SingleHostSubSlice4
        );
        assert_eq!(
            OcsTopologyClass::classify(4, 16, TpuGeneration::V6e),
            OcsTopologyClass::MultiHost2DTwistedTorus16
        );
        assert_eq!(
            OcsTopologyClass::classify(16, 64, TpuGeneration::V6e),
            OcsTopologyClass::MultiHost3DTwistedTorus64Plus
        );
        assert_eq!(
            OcsTopologyClass::classify(1, 16, TpuGeneration::V5p),
            OcsTopologyClass::MultiHost3DTwistedTorus64Plus
        );
        assert_eq!(
            OcsTopologyClass::classify(4, 16, TpuGeneration::V5p),
            OcsTopologyClass::MultiHost3DTwistedTorus64Plus
        );
        assert_eq!(
            OcsTopologyClass::classify(1, 16, TpuGeneration::V5p),
            OcsTopologyClass::MultiHost3DTwistedTorus64Plus
        );
        assert_ne!(
            OcsTopologyClass::MultiHost3DTwistedTorus64Plus.to_string(),
            ""
        );

        let anchor = XSpaceClockAlignmentAnchorNs::from(1_500_000_i64);
        assert_eq!(anchor.as_i64(), 1_500_000);
        assert_eq!(i64::from(anchor), 1_500_000);
        assert_eq!(XSpaceClockAlignmentAnchorNs::default().as_i64(), 0);
        assert_eq!(anchor.to_string(), "xspace_anchor_1500000ns");

        assert_eq!(BfmmlaRegisterQuadShape::default().tile_mr_nr(), (8, 16));
        assert_eq!(
            BfmmlaRegisterQuadShape::Tile4x16SkinnyM.tile_mr_nr(),
            (4, 16)
        );
        assert_ne!(BfmmlaRegisterQuadShape::Tile8x16ZeroSpill.to_string(), "");

        let ptp_off = PtpClockOffsetNs::from(-120_i64);
        assert_eq!(ptp_off.as_i64(), -120);
        assert_eq!(ptp_off.abs_skew_ns(), 120);
        assert_eq!(i64::from(ptp_off), -120);
        assert_ne!(ptp_off.to_string(), "");
        let ocs_ep = OcsGlobalSyncEpoch::from(9_u64);
        assert_eq!(ocs_ep.as_u64(), 9);
        assert_eq!(u64::from(ocs_ep), 9);
        assert_eq!(ocs_ep.to_string(), "ocs_sync_9");
        let budget = PtpMaxSkewBudgetNs::DEFAULT_POD_BUDGET;
        assert_eq!(budget.as_u64(), 500);
        assert_eq!(u64::from(budget), 500);
        assert_eq!(PtpMaxSkewBudgetNs::from(500_u64), budget);
        assert_ne!(budget.to_string(), "");
        assert!(budget.verify_offset(0, 1, ptp_off, ocs_ep).is_ok());
        assert!(
            budget
                .verify_offset(0, 1, PtpClockOffsetNs(900), ocs_ep)
                .is_err()
        );
    }
}
