//! `PjrtApiVersion`, `LibTpuReleaseVersion`, ICI ring epochs, AMX tile indices, and pod tokens.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use crate::types::ChipCoordinates;

/// Strongly-typed `OpenXLA` `PJRT_Api_Version` `(major, minor)` pair (`PjrtApiVersion`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display)]
#[display("{major}.{minor}")]
pub struct PjrtApiVersion {
    /// Major `PJRT_Api` version (`0` in `libtpu==0.0.55`).
    pub major: u32,
    /// Minor `PJRT_Api` version (`120` in `libtpu==0.0.55`, `119` in `0.0.54`).
    pub minor: u32,
}

impl PjrtApiVersion {
    /// Canonical `PJRT_Api` version exported by `OpenXLA` for JAX `0.12.0` (`0.116`).
    pub const V0_116: Self = Self {
        major: 0,
        minor: 116,
    };

    /// Canonical `PJRT_Api` version exported by Google `libtpu==0.0.53.1`–`0.0.53.3` (`0.117`).
    pub const V0_117: Self = Self {
        major: 0,
        minor: 117,
    };

    /// Canonical `PJRT_Api` version exported by Google `libtpu==0.0.54` (`0.119`).
    pub const V0_119: Self = Self {
        major: 0,
        minor: 119,
    };

    /// Canonical `PJRT_Api` version exported by Google `libtpu==0.0.55` (`0.120`).
    pub const V0_120: Self = Self {
        major: 0,
        minor: 120,
    };

    /// Current `PJRT_Api` version targeted by `libtpu-rs` (`0.120`).
    pub const CURRENT: Self = Self::V0_120;

    /// Creates a new [`PjrtApiVersion`] from `(major, minor)` components.
    ///
    /// # Arguments
    ///
    /// * `major` - Major `PJRT_Api` version number.
    /// * `minor` - Minor `PJRT_Api` version number.
    #[must_use]
    pub const fn new(major: u32, minor: u32) -> Self {
        Self { major, minor }
    }

    /// Parses a `"<major>.<minor>"` string (e.g., `"0.119"`) into a [`PjrtApiVersion`].
    ///
    /// # Arguments
    ///
    /// * `text` - Dotted two-component `PJRT_Api` version string.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `text` is not a valid `<u32>.<u32>` pair.
    pub fn parse(text: &str) -> LibTpuResult<Self> {
        let trimmed = text.trim();
        let Some((maj_s, min_s)) = trimmed.split_once('.') else {
            return Err(LibTpuError::InvalidArgument {
                parameter: "pjrt_api_version",
                reason: format!("expected '<major>.<minor>', got '{trimmed}'"),
            });
        };
        let major = maj_s
            .parse::<u32>()
            .map_err(|_| LibTpuError::InvalidArgument {
                parameter: "pjrt_api_version",
                reason: format!("invalid PJRT major version in '{trimmed}'"),
            })?;
        let minor = min_s
            .parse::<u32>()
            .map_err(|_| LibTpuError::InvalidArgument {
                parameter: "pjrt_api_version",
                reason: format!("invalid PJRT minor version in '{trimmed}'"),
            })?;
        Ok(Self { major, minor })
    }

    /// Checks whether a plugin exporting `self` can service a host framework requesting `requested`.
    ///
    /// # Arguments
    ///
    /// * `requested` - Host framework `PJRT_Api` version (`v0.54..=self.minor` when `major == 0`).
    #[must_use]
    pub const fn is_compatible_with_host(self, requested: Self) -> bool {
        self.major == requested.major && requested.minor >= 54 && requested.minor <= self.minor
    }
}

/// Strongly-typed `libtpu` semantic release version (`major.minor.patch[.subpatch]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LibTpuReleaseVersion {
    /// Major release component (`0`).
    pub major: u16,
    /// Minor release component (`0`).
    pub minor: u16,
    /// Patch release component (`54` for `0.0.54`).
    pub patch: u16,
    /// Optional 4th subpatch component (e.g., `Some(2)` for `0.0.53.2`, `None` for `0.0.54`).
    pub subpatch: Option<u16>,
}

impl std::fmt::Display for LibTpuReleaseVersion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if let Some(sub) = self.subpatch {
            write!(f, "{}.{}.{}.{sub}", self.major, self.minor, self.patch)
        } else {
            write!(f, "{}.{}.{}", self.major, self.minor, self.patch)
        }
    }
}

impl LibTpuReleaseVersion {
    /// Official Google `libtpu==0.0.53.1` release constant.
    pub const V0_0_53_1: Self = Self {
        major: 0,
        minor: 0,
        patch: 53,
        subpatch: Some(1),
    };

    /// Official Google `libtpu==0.0.53.2` release constant.
    pub const V0_0_53_2: Self = Self {
        major: 0,
        minor: 0,
        patch: 53,
        subpatch: Some(2),
    };

    /// Official Google `libtpu==0.0.53.3` release constant.
    pub const V0_0_53_3: Self = Self {
        major: 0,
        minor: 0,
        patch: 53,
        subpatch: Some(3),
    };

    /// Official Google `libtpu==0.0.54` release constant.
    pub const V0_0_54: Self = Self {
        major: 0,
        minor: 0,
        patch: 54,
        subpatch: None,
    };

    /// Official Google `libtpu==0.0.55` release constant.
    pub const V0_0_55: Self = Self {
        major: 0,
        minor: 0,
        patch: 55,
        subpatch: None,
    };

    /// Current upstream `libtpu` release targeted by `libtpu-rs` (`0.0.55`).
    pub const CURRENT: Self = Self::V0_0_55;

    /// Parses a 3-part (`"0.0.54"`) or 4-part (`"0.0.53.2"`) release string.
    ///
    /// # Arguments
    ///
    /// * `text` - Dotted 3- or 4-part numeric version string.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `text` does not contain 3 or 4 valid `u16` components.
    pub fn parse(text: &str) -> LibTpuResult<Self> {
        let trimmed = text.trim();
        let mut parts = trimmed.split('.');
        let parse_seg = |opt: Option<&str>| -> LibTpuResult<u16> {
            let Some(seg) = opt else {
                return Err(LibTpuError::InvalidArgument {
                    parameter: "libtpu_version",
                    reason: format!("expected 3 or 4 version segments, got '{trimmed}'"),
                });
            };
            seg.parse::<u16>()
                .map_err(|_| LibTpuError::InvalidArgument {
                    parameter: "libtpu_version",
                    reason: format!("invalid numeric segment '{seg}' in '{trimmed}'"),
                })
        };
        let major = parse_seg(parts.next())?;
        let minor = parse_seg(parts.next())?;
        let patch = parse_seg(parts.next())?;
        let subpatch = match parts.next() {
            Some(fourth) => Some(parse_seg(Some(fourth))?),
            None => None,
        };
        if parts.next().is_some() {
            return Err(LibTpuError::InvalidArgument {
                parameter: "libtpu_version",
                reason: format!("too many version segments in '{trimmed}'"),
            });
        }
        Ok(Self {
            major,
            minor,
            patch,
            subpatch,
        })
    }
}

/// Monotonic hardware Inter-Chip Interconnect (`ICI`) collective ring execution epoch (`IciRingEpochId`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("ici_epoch_{_0}")]
pub struct IciRingEpochId(pub u64);

impl IciRingEpochId {
    /// Checked increment returning the next sequential [`IciRingEpochId`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::NumericOverflow`] if `self.0 == u64::MAX`.
    pub const fn checked_next(self) -> LibTpuResult<Self> {
        match self.0.checked_add(1) {
            Some(next) => Ok(Self(next)),
            None => Err(LibTpuError::NumericOverflow {
                context: "IciRingEpochId",
            }),
        }
    }
}

/// Strongly-typed remote hardware `SyncFlag` increment target on an ICI peer chip (`RemoteSyncFlagTarget`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display)]
#[display("chip_{peer_chip}:sflag_{flag}")]
pub struct RemoteSyncFlagTarget {
    /// Target remote peer [`ChipId`] on the ICI torus ring.
    pub peer_chip: ChipId,
    /// Target architectural [`SyncFlagIndex`] incremented upon remote DMA arrival.
    pub flag: SyncFlagIndex,
}

impl RemoteSyncFlagTarget {
    /// Creates a new [`RemoteSyncFlagTarget`] addressing `flag` on `peer_chip`.
    ///
    /// # Arguments
    ///
    /// * `peer_chip` - Target remote peer [`ChipId`].
    /// * `flag` - Target architectural [`SyncFlagIndex`].
    #[must_use]
    pub const fn new(peer_chip: ChipId, flag: SyncFlagIndex) -> Self {
        Self { peer_chip, flag }
    }
}

/// 64-bit authentication session token returned by BAR0 HIB management-controller mailbox handshake (`HibMailboxAuthToken`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("hib_auth_{_0:#018x}")]
pub struct HibMailboxAuthToken(pub u64);

impl HibMailboxAuthToken {
    /// Returns the raw 64-bit HIB authentication token.
    #[must_use]
    pub const fn as_u64(self) -> u64 {
        self.0
    }
}

/// Checked Intel `AMX` matrix tile register index (`0..=7` for `tmm0..tmm7`, `AmxTileRegIndex`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("tmm{_0}")]
pub struct AmxTileRegIndex(pub u8);

impl AmxTileRegIndex {
    /// Validates an Intel `AMX` tile register index (`0..=7`).
    ///
    /// # Arguments
    ///
    /// * `reg` - Candidate `tmm` register index.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::AmxTileConfigurationError`] if `reg > 7`.
    pub fn new(reg: u8) -> LibTpuResult<Self> {
        if reg > 7 {
            return Err(LibTpuError::amx_tile_configuration_error(
                0,
                1,
                reg,
                16,
                64,
                None,
                format!("AMX tile register tmm{reg} exceeds tmm0..tmm7"),
            ));
        }
        Ok(Self(reg))
    }

    /// Returns the raw 8-bit `tmm` register index.
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self.0
    }
}

/// Hardware `SyncFlag` producer/consumer pair coordinating asynchronous `TC0`/`TC1` <-> `SC0..SC3` `SPMEM` overlap (`TcScOverlapSemaphorePair`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display)]
#[display("tc_ready={tc_ready_flag}->sc_done={sc_done_flag}")]
pub struct TcScOverlapSemaphorePair {
    /// `SyncFlag` signaled by `TensorCore` when input indices/gradients are staged in HBM/`SPMEM`.
    pub tc_ready_flag: SyncFlagIndex,
    /// `SyncFlag` signaled by `SparseCore` (`SC0..SC3`) when scatter-update writes retire.
    pub sc_done_flag: SyncFlagIndex,
}

impl TcScOverlapSemaphorePair {
    /// Validates a distinct `(tc_ready_flag, sc_done_flag)` hardware semaphore pair.
    ///
    /// # Arguments
    ///
    /// * `tc_ready_flag` - Producer `TensorCore` readiness [`SyncFlagIndex`].
    /// * `sc_done_flag` - Consumer `SparseCore` completion [`SyncFlagIndex`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::SparseCoreSpmemOverlapError`] if both endpoints alias the same `SyncFlagIndex`.
    pub fn new(tc_ready_flag: SyncFlagIndex, sc_done_flag: SyncFlagIndex) -> LibTpuResult<Self> {
        if tc_ready_flag == sc_done_flag {
            return Err(LibTpuError::sparse_core_spmem_overlap_error(
                0,
                0x0f,
                0,
                tc_ready_flag.0,
                sc_done_flag.0,
                0,
                format!(
                    "TC/SC overlap SyncFlags must be distinct (both were sflag_{})",
                    tc_ready_flag.0
                ),
            ));
        }
        Ok(Self {
            tc_ready_flag,
            sc_done_flag,
        })
    }
}

/// Full multi-host pod address tuple `(SliceId, HostId, ChipCoordinates)` for optical ICI & `MegaScale` (`MultiSlicePodCoordinate`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Display)]
#[display("slice_{slice_id}:host_{host_id}:{torus_xyz}")]
pub struct MultiSlicePodCoordinate {
    /// Logical `MegaScale` pod [`SliceId`].
    pub slice_id: SliceId,
    /// Worker [`HostId`] within the pod slice.
    pub host_id: HostId,
    /// Physical 3D torus [`ChipCoordinates`] `(x, y, z)`.
    pub torus_xyz: ChipCoordinates,
}

impl MultiSlicePodCoordinate {
    /// Constructs a new [`MultiSlicePodCoordinate`].
    ///
    /// # Arguments
    ///
    /// * `slice_id` - Logical `MegaScale` pod [`SliceId`].
    /// * `host_id` - Worker [`HostId`] within the slice.
    /// * `torus_xyz` - Physical 3D torus [`ChipCoordinates`].
    #[must_use]
    pub const fn new(slice_id: SliceId, host_id: HostId, torus_xyz: ChipCoordinates) -> Self {
        Self {
            slice_id,
            host_id,
            torus_xyz,
        }
    }
}

/// Bare-metal BAR0 HIB management-controller command-ring consumer head pointer (`HibCommandQueueHead`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("hib_head_{_0}")]
pub struct HibCommandQueueHead(pub u32);

impl HibCommandQueueHead {
    /// Returns the raw 32-bit BAR0 HIB command-ring head index.
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self.0
    }
}

/// Bare-metal BAR0 HIB management-controller command-ring producer tail pointer (`HibCommandQueueTail`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("hib_tail_{_0}")]
pub struct HibCommandQueueTail(pub u32);

impl HibCommandQueueTail {
    /// Returns the raw 32-bit BAR0 HIB command-ring tail index.
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self.0
    }
}

/// Monotonically increasing BAR0 HIB MSI-X completion doorbell epoch (`HibDoorbellEpoch`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("hib_epoch_{_0}")]
pub struct HibDoorbellEpoch(pub u64);

impl HibDoorbellEpoch {
    /// Returns the raw 64-bit HIB completion doorbell epoch.
    #[must_use]
    pub const fn as_u64(self) -> u64 {
        self.0
    }
}

/// Zero-based worker host rank within a multi-host optical OCS pod slice (`PodSliceHostRank`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("pod_host_rank_{_0}")]
pub struct PodSliceHostRank(pub u32);

impl PodSliceHostRank {
    /// Returns the raw zero-based 32-bit pod host rank.
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self.0
    }
}

/// Byte payload length of a multi-host optical OCS pod collective tensor (`PodCollectivePayloadBytes`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0}_pod_bytes")]
pub struct PodCollectivePayloadBytes(pub u64);

impl PodCollectivePayloadBytes {
    /// Returns the raw 64-bit collective payload length in bytes.
    #[must_use]
    pub const fn as_u64(self) -> u64 {
        self.0
    }
}
