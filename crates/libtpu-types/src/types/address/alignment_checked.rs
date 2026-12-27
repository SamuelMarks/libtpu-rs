//! `NVMe` `O_DIRECT`, `io_uring`, `PCIe` P2P/ACS, RDMA `ibverbs`, and Safetensors/Orbax `OCDBT` checkpoint primitives.

use crate::error::{LibTpuError, LibTpuResult};
use derive_more::{Add, Display, From, Into, Sub};

/// Minimum `O_DIRECT` / `NVMe` logical block alignment (`4096` bytes).
pub const NVME_DIRECT_BLOCK_ALIGN_BYTES: u64 = 4096;

/// `4 KiB`-aligned `NVMe` block byte offset for `io_uring` `O_DIRECT` BAR2 P2P checkpoint reads (`NvmeDirectBlockOffset`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("nvme_off_{_0:#014x}")]
pub struct NvmeDirectBlockOffset(pub u64);

impl NvmeDirectBlockOffset {
    /// Validates a `4 KiB`-block-aligned `NVMe` `O_DIRECT` file offset.
    ///
    /// # Arguments
    ///
    /// * `offset_bytes` - Candidate byte offset inside a Safetensors / Orbax checkpoint file.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::DmaAlignmentError`] if `offset_bytes` is not a multiple of `4096`.
    pub const fn new_block_aligned(offset_bytes: u64) -> LibTpuResult<Self> {
        if (offset_bytes & (NVME_DIRECT_BLOCK_ALIGN_BYTES - 1)) != 0 {
            return Err(LibTpuError::DmaAlignmentError {
                address: offset_bytes,
                required_alignment: 4096,
            });
        }
        Ok(Self(offset_bytes))
    }

    /// Returns the raw 64-bit byte offset.
    #[must_use]
    pub const fn as_u64(self) -> u64 {
        self.0
    }
}

/// Registered fixed-buffer ring slot index for Linux `io_uring` (`IORING_REGISTER_BUFFERS`, `IoUringFixedBufferSlot`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("uring_buf_{_0}")]
pub struct IoUringFixedBufferSlot(pub u16);

impl IoUringFixedBufferSlot {
    /// Returns the raw 16-bit `io_uring` fixed buffer slot index.
    #[must_use]
    pub const fn as_u16(self) -> u16 {
        self.0
    }
}

bitflags::bitflags! {
    /// Linux `dma-buf` peer-to-peer BAR2 export/import attachment capability flags (`DmaBufPeerAttachmentFlags`).
    #[repr(transparent)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct DmaBufPeerAttachmentFlags: u32 {
        /// Exported from a `VFIO_DEVICE_FEATURE_DMA_BUF` or `GASKET_IOCTL_MAP_DMABUF` BAR2 HBM slice.
        const BAR2_EXPORT = 1_u32 << 0;
        /// Eligible for direct `NVMe` `io_uring` `O_DIRECT` peer-to-BAR2 block read transfers.
        const NVME_P2P_READ = 1_u32 << 1;
        /// Registered as an RDMA NIC `ibv_reg_dmabuf_mr` peer memory region.
        const RDMA_NIC_MR = 1_u32 << 2;
        /// Backed by an IOMMU hardware-coherent `PCIe` root-complex mapping.
        const IOMMU_COHERENT = 1_u32 << 3;
    }
}

/// `PCIe` root-port and Access Control Services (`ACS`) peer-to-peer distance classification (`PcieP2pDistanceClass`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Display)]
pub enum PcieP2pDistanceClass {
    /// Source NVMe/NIC and target TPU share a `PCIe` switch with ACS P2P redirect cleared (`0`, direct line-rate P2P).
    #[display("SamePciSwitchAcsCleared")]
    SamePciSwitchAcsCleared = 0,
    /// Source and target share a NUMA socket `PCIe` root complex (`1`, root-complex P2P DMA).
    #[display("SameRootComplexPeer")]
    SameRootComplexPeer = 1,
    /// Cross-socket UPI / ACS-blocked topology requiring NUMA-pinned `HugepageStagingPool` bounce (`2`).
    #[default]
    #[display("CrossSocketHostBounceRequired")]
    CrossSocketHostBounceRequired = 2,
}

impl PcieP2pDistanceClass {
    /// Decodes a raw 8-bit topology distance code into [`PcieP2pDistanceClass`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw distance discriminant (`0..=2`).
    #[must_use]
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            0 => Self::SamePciSwitchAcsCleared,
            1 => Self::SameRootComplexPeer,
            _ => Self::CrossSocketHostBounceRequired,
        }
    }

    /// Returns the raw 8-bit discriminant.
    #[must_use]
    pub const fn as_raw(self) -> u8 {
        self as u8
    }

    /// Returns `true` when zero-CPU-copy direct BAR2 `dma-buf` peer-to-peer DMA is topologically permitted.
    #[must_use]
    pub const fn supports_direct_bar2_p2p(self) -> bool {
        !matches!(self, Self::CrossSocketHostBounceRequired)
    }
}

bitflags::bitflags! {
    /// `PCIe` Extended Capability `0x000D` (`PCI_EXT_CAP_ID_ACS`) Access Control Services control bits (`PcieAcsCapabilityFlags`).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct PcieAcsCapabilityFlags: u16 {
        /// ACS Source Validation (`V`, bit 0).
        const SOURCE_VALIDATION = 1 << 0;
        /// ACS Translation Blocking (`B`, bit 1).
        const TRANSLATION_BLOCKING = 1 << 1;
        /// ACS P2P Request Redirect (`R`, bit 2).
        const P2P_REQUEST_REDIRECT = 1 << 2;
        /// ACS P2P Completion Redirect (`C`, bit 3).
        const P2P_COMPLETION_REDIRECT = 1 << 3;
        /// ACS Upstream Forwarding (`U`, bit 4).
        const UPSTREAM_FORWARDING = 1 << 4;
        /// ACS P2P Egress Control (`E`, bit 5).
        const P2P_EGRESS_CONTROL = 1 << 5;
        /// ACS Direct Translated P2P (`T`, bit 6).
        const DIRECT_TRANSLATED_P2P = 1 << 6;
    }
}

impl PcieAcsCapabilityFlags {
    /// Returns `true` when this bridge's ACS control register permits direct peer-to-BAR2 switch routing (either redirect/blocking bits are cleared,
    ///
    /// or `DIRECT_TRANSLATED_P2P` is enabled).
    #[must_use]
    pub const fn permits_direct_switch_p2p(self) -> bool {
        let blocking_mask = Self::TRANSLATION_BLOCKING.bits()
            | Self::P2P_REQUEST_REDIRECT.bits()
            | Self::P2P_COMPLETION_REDIRECT.bits()
            | Self::UPSTREAM_FORWARDING.bits()
            | Self::P2P_EGRESS_CONTROL.bits();
        (self.bits() & blocking_mask) == 0
            || (self.bits() & Self::DIRECT_TRANSLATED_P2P.bits()) != 0
    }
}

/// Byte offset inside an `nvme-pci` Controller Memory Buffer (`CMB`) BAR for P2PDMA (`NvmeCmbBarOffset`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("nvme_cmb+{_0:#x}")]
pub struct NvmeCmbBarOffset(pub u64);

impl NvmeCmbBarOffset {
    /// Returns the raw 64-bit `NVMe` CMB BAR byte offset.
    #[must_use]
    pub const fn as_u64(self) -> u64 {
        self.0
    }
}

/// Validated power-of-two Linux `io_uring` submission queue depth (`1..=4096`) (`IoUringQueueDepth`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("uring_qd_{_0}")]
pub struct IoUringQueueDepth(pub u16);

impl IoUringQueueDepth {
    /// Validates a power-of-two `io_uring` submission queue depth in `1..=4096`.
    ///
    /// # Arguments
    ///
    /// * `depth` - Requested submission ring slot count.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `depth == 0`, `!depth.is_power_of_two()`, or `depth > 4096`.
    pub fn new(depth: u16) -> LibTpuResult<Self> {
        if depth == 0 || !depth.is_power_of_two() || depth > 4096 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "io_uring_queue_depth",
                reason: format!("IoUringQueueDepth {depth} must be a power of two in 1..=4096"),
            });
        }
        Ok(Self(depth))
    }

    /// Returns the validated queue depth as `u16`.
    #[must_use]
    pub const fn as_u16(self) -> u16 {
        self.0
    }
}

/// Linux `io_uring` kernel completion/submission polling mode (`IoUringPollMode`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Display)]
pub enum IoUringPollMode {
    /// Standard interrupt-driven `io_uring_enter` completions (`0`).
    #[default]
    #[display("interrupt_driven")]
    InterruptDriven = 0,
    /// Kernel submission-queue polling thread (`IORING_SETUP_SQPOLL`, `1`).
    #[display("kernel_sqpoll")]
    KernelSqPoll = 1,
    /// `NVMe` hardware completion-queue polling (`IORING_SETUP_IOPOLL`, `2`).
    #[display("nvme_iopoll")]
    NvmeIoPoll = 2,
}

impl IoUringPollMode {
    /// Decodes a raw 8-bit discriminant into [`IoUringPollMode`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw polling mode discriminant (`0..=2`).
    #[must_use]
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            1 => Self::KernelSqPoll,
            2 => Self::NvmeIoPoll,
            _ => Self::InterruptDriven,
        }
    }

    /// Returns the raw 8-bit discriminant of this [`IoUringPollMode`].
    #[must_use]
    pub const fn as_raw(self) -> u8 {
        self as u8
    }
}

/// 8-byte little-endian JSON header byte length prefix of a `.safetensors` checkpoint (`SafetensorsHeaderByteLen`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("safetensors_hdr_{_0}B")]
pub struct SafetensorsHeaderByteLen(pub u64);

impl SafetensorsHeaderByteLen {
    /// Maximum sanity-bounded `.safetensors` JSON header size (`64 MiB`).
    pub const MAX_HEADER_BYTES: u64 = 64 * 1024 * 1024;

    /// Validates a parsed `.safetensors` JSON header byte length (`1..=64 MiB`).
    ///
    /// # Arguments
    ///
    /// * `file_path` - Path of the `.safetensors` file for diagnostics.
    /// * `len` - Raw 64-bit little-endian header length.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::SafetensorsCheckpointFormatError`] if `len == 0` or `len > MAX_HEADER_BYTES`.
    pub fn new_checked(file_path: &str, len: u64) -> LibTpuResult<Self> {
        if len == 0 || len > Self::MAX_HEADER_BYTES {
            return Err(LibTpuError::safetensors_checkpoint_format_error(
                file_path.to_owned(),
                len,
                String::from("<header>"),
                Self::MAX_HEADER_BYTES,
                len,
                format!("Safetensors header length {len} must be in 1..=67108864"),
            ));
        }
        Ok(Self(len))
    }

    /// Returns the raw header byte length as `u64`.
    #[must_use]
    pub const fn as_u64(self) -> u64 {
        self.0
    }
}

/// Validated `[start, end)` relative payload byte span inside a `.safetensors` / `Orbax` shard (`CheckpointTensorByteSpan`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Display)]
#[display("[{start}..{end})")]
pub struct CheckpointTensorByteSpan {
    /// Relative start offset (in bytes) from the end of the `.safetensors` JSON header.
    pub start: u64,
    /// Exclusive relative end offset (in bytes) from the end of the `.safetensors` JSON header.
    pub end: u64,
}

impl CheckpointTensorByteSpan {
    /// Validates a `[start, end)` checkpoint tensor byte span against `payload_bytes`.
    ///
    /// # Arguments
    ///
    /// * `file_path` - Checkpoint path for error diagnostics.
    /// * `header_len` - Validated [`SafetensorsHeaderByteLen`].
    /// * `tensor_name` - Tensor identifier inside the JSON header.
    /// * `start` - Start byte offset relative to the data section.
    /// * `end` - Exclusive end byte offset relative to the data section.
    /// * `payload_bytes` - Total data-section byte length following the JSON header.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::SafetensorsCheckpointFormatError`] if `start > end` or `end > payload_bytes`.
    pub fn new_checked(
        file_path: &str,
        header_len: SafetensorsHeaderByteLen,
        tensor_name: &str,
        start: u64,
        end: u64,
        payload_bytes: u64,
    ) -> LibTpuResult<Self> {
        if start > end || end > payload_bytes {
            return Err(LibTpuError::safetensors_checkpoint_format_error(
                file_path.to_owned(),
                header_len.0,
                tensor_name.to_owned(),
                end.saturating_sub(start),
                payload_bytes,
                format!("invalid data_offsets [{start}, {end}) for payload of {payload_bytes}B"),
            ));
        }
        Ok(Self { start, end })
    }

    /// Returns the byte length (`end - start`) of this tensor span.
    #[must_use]
    pub const fn byte_len(self) -> u64 {
        self.end.saturating_sub(self.start)
    }
}

/// Multi-chip tensor placement policy when streaming a checkpoint tensor into BAR2 HBM (`CheckpointShardPlacementSpec`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Display)]
pub enum CheckpointShardPlacementSpec {
    /// Replicate the full tensor identically across all target chips (`0`).
    #[default]
    #[display("replicated_all_chips")]
    ReplicatedAllChips = 0,
    /// Partition contiguous outer rows (`axis = 0`) across `num_chips` (`1`).
    #[display("row_sharded_axis0")]
    RowShardedAxis0 = 1,
    /// Partition columns (`axis = 1`) across `num_chips` (`2`).
    #[display("column_sharded_axis1")]
    ColumnShardedAxis1 = 2,
}

impl CheckpointShardPlacementSpec {
    /// Decodes a raw 8-bit discriminant into [`CheckpointShardPlacementSpec`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw placement discriminant (`0..=2`).
    #[must_use]
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            1 => Self::RowShardedAxis0,
            2 => Self::ColumnShardedAxis1,
            _ => Self::ReplicatedAllChips,
        }
    }

    /// Returns the raw 8-bit discriminant of this [`CheckpointShardPlacementSpec`].
    #[must_use]
    pub const fn as_raw(self) -> u8 {
        self as u8
    }
}

/// `libibverbs` local protection-domain memory-region key (`IbverbsLkey`) returned by `ibv_reg_dmabuf_mr`.
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into,
)]
#[display("ibv_lkey_{_0:#010x}")]
pub struct IbverbsLkey(pub u32);

impl IbverbsLkey {
    /// Returns the raw 32-bit `ibverbs` `lkey`.
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self.0
    }
}

/// `libibverbs` remote RDMA memory-region key (`IbverbsRkey`) returned by `ibv_reg_dmabuf_mr`.
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into,
)]
#[display("ibv_rkey_{_0:#010x}")]
pub struct IbverbsRkey(pub u32);

impl IbverbsRkey {
    /// Returns the raw 32-bit `ibverbs` `rkey`.
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self.0
    }
}

bitflags::bitflags! {
    /// `libibverbs` `ibv_access_flags` bitset passed to `ibv_reg_dmabuf_mr` (`RdmaDmaBufAccessFlags`).
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    pub struct RdmaDmaBufAccessFlags: u32 {
        /// `IBV_ACCESS_LOCAL_WRITE` (`1 << 0`).
        const LOCAL_WRITE = 1 << 0;
        /// `IBV_ACCESS_REMOTE_WRITE` (`1 << 1`).
        const REMOTE_WRITE = 1 << 1;
        /// `IBV_ACCESS_REMOTE_READ` (`1 << 2`).
        const REMOTE_READ = 1 << 2;
        /// `IBV_ACCESS_RELAXED_ORDERING` (`1 << 20`) for `PCIe` Gen4/Gen5 P2P completions.
        const RELAXED_ORDERING = 1 << 20;
    }
}

/// Host-to-BAR2 write-combining burst strategy for un-compressible checkpoint streaming (`Bar2WriteCombineMode`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Display)]
pub enum Bar2WriteCombineMode {
    /// Standard cache-temporal memory stores (`0`).
    #[display("temporal_cached")]
    TemporalCached = 0,
    /// 64-byte cache-line-aligned non-temporal SIMD streaming stores (`_mm512_stream_si512` / `stnp`) (`1`).
    #[default]
    #[display("non_temporal_simd_stream_64b")]
    NonTemporalSimdStream64B = 1,
}

impl Bar2WriteCombineMode {
    /// Decodes a raw 8-bit discriminant into [`Bar2WriteCombineMode`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw mode discriminant (`0..=1`).
    #[must_use]
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            0 => Self::TemporalCached,
            _ => Self::NonTemporalSimdStream64B,
        }
    }

    /// Returns the raw 8-bit discriminant of this [`Bar2WriteCombineMode`].
    #[must_use]
    pub const fn as_raw(self) -> u8 {
        self as u8
    }
}

/// Byte offset of the root B-tree node inside an `Orbax` `manifest.ocdbt` file (`OcdbtBtreeRootOffset`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("ocdbt_root+{_0:#x}")]
pub struct OcdbtBtreeRootOffset(pub u64);

impl OcdbtBtreeRootOffset {
    /// Returns the raw 64-bit byte offset of the OCDBT root node.
    #[must_use]
    pub const fn as_u64(self) -> u64 {
        self.0
    }
}

/// Validated `[offset, offset + length)` byte extent of an uncompressed `Orbax` OCDBT array chunk (`OcdbtChunkByteSpan`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Display)]
#[display("ocdbt_chunk[{offset}..+{length})")]
pub struct OcdbtChunkByteSpan {
    /// Byte offset inside the backing OCDBT data file.
    pub offset: u64,
    /// Uncompressed chunk payload length in bytes.
    pub length: u64,
}

impl OcdbtChunkByteSpan {
    /// Validates that `[offset, offset + length)` fits inside `backing_file_len` without overflow.
    ///
    /// # Arguments
    ///
    /// * `manifest_path` - Path to the `Orbax` checkpoint directory or manifest.
    /// * `array_key` - Logical `Orbax` / Zarr v3 array key.
    /// * `chunk_index` - Zero-based chunk ordinal.
    /// * `offset` - Start byte offset inside the data file.
    /// * `length` - Chunk payload byte length.
    /// * `backing_file_len` - Total byte size of the backing OCDBT data file.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::OrbaxOcdbtCheckpointFormatError`] on zero length, integer overflow, or out-of-bounds span.
    pub fn new_checked(
        manifest_path: &str,
        array_key: &str,
        chunk_index: u32,
        offset: u64,
        length: u64,
        backing_file_len: u64,
    ) -> LibTpuResult<Self> {
        let Some(end) = offset.checked_add(length) else {
            return Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                String::from(manifest_path),
                String::from(array_key),
                chunk_index,
                length,
                backing_file_len,
                String::from("OcdbtChunkByteSpan offset + length overflowed u64"),
            ));
        };
        if length == 0 || end > backing_file_len {
            return Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                String::from(manifest_path),
                String::from(array_key),
                chunk_index,
                end,
                backing_file_len,
                format!(
                    "OcdbtChunkByteSpan [{offset}..{end}) invalid for backing file len {backing_file_len}"
                ),
            ));
        }
        Ok(Self { offset, length })
    }

    /// Returns the exclusive end byte offset (`offset + length`).
    #[must_use]
    pub const fn end_offset(self) -> u64 {
        self.offset.saturating_add(self.length)
    }
}

/// Validated 2D Zarr v3 chunk grid tile dimensions `(chunk_rows, chunk_cols)` (`ZarrV3ChunkGridShape`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Display)]
#[display("zarr_chunk({chunk_rows}x{chunk_cols})")]
pub struct ZarrV3ChunkGridShape {
    /// Number of rows per Zarr v3 shard chunk (`>= 1`).
    pub chunk_rows: usize,
    /// Number of columns per Zarr v3 shard chunk (`>= 1`).
    pub chunk_cols: usize,
}

impl ZarrV3ChunkGridShape {
    /// Validates non-zero Zarr v3 2D chunk dimensions.
    ///
    /// # Arguments
    ///
    /// * `manifest_path` - Path to the Zarr v3 / `Orbax` directory.
    /// * `array_key` - Logical parameter array key.
    /// * `chunk_rows` - Rows per Zarr v3 chunk.
    /// * `chunk_cols` - Columns per Zarr v3 chunk.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::OrbaxOcdbtCheckpointFormatError`] if either dimension is zero or overflows `usize`.
    pub fn new_checked(
        manifest_path: &str,
        array_key: &str,
        chunk_rows: usize,
        chunk_cols: usize,
    ) -> LibTpuResult<Self> {
        if chunk_rows == 0 || chunk_cols == 0 || chunk_rows.checked_mul(chunk_cols).is_none() {
            return Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                String::from(manifest_path),
                String::from(array_key),
                0,
                0,
                0,
                format!("ZarrV3ChunkGridShape ({chunk_rows}x{chunk_cols}) must be non-zero"),
            ));
        }
        Ok(Self {
            chunk_rows,
            chunk_cols,
        })
    }

    /// Returns the number of elements per chunk (`chunk_rows * chunk_cols`).
    #[must_use]
    pub const fn elements_per_chunk(self) -> usize {
        self.chunk_rows.saturating_mul(self.chunk_cols)
    }
}
