//! Host Interface Block (`HIB`), PLL clocks, `TpuGeneration`, core enums, and `SparseCore` masks.

use super::TpuGeneration;
use crate::error::{LibTpuError, LibTpuResult};
use derive_more::{Display, From, Into};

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
    ///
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
