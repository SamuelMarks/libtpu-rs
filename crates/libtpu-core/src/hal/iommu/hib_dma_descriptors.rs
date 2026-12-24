//! `16x256` HIB DMA tiling, [`EncodedHibDmaHardwareDescriptor`], and [`HibDmaStagingConfig`].
#![allow(variant_size_differences)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Hardware DMA transfer direction executed by [`PhysicalHibDmaEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HibDmaTransferDirection {
    /// Host IOMMU IOVA -> Physical on-package TPU HBM (`PJRT_Client_BufferFromHostBuffer`, `CopyToDeviceStream`).
    HostToDevice,
    /// Physical on-package TPU HBM -> Host IOMMU IOVA (`PJRT_Buffer_ToHostBuffer`).
    DeviceToHost,
    /// Physical on-package TPU HBM -> Physical on-package TPU HBM (`PJRT_Buffer_CopyToDevice`).
    DeviceToDevice,
}

impl HibDmaTransferDirection {
    /// Returns the short canonical direction mnemonic (`"H2D"`, `"D2H"`, or `"D2D"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HostToDevice => "H2D",
            Self::DeviceToHost => "D2H",
            Self::DeviceToDevice => "D2D",
        }
    }
}

/// Host tensor layout tiling / untiling policy applied on-the-fly during [`PhysicalHibDmaEngine`]
/// `H2D` and `D2H` transfers (`REAL_TODO_PLAN.md` §7.2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HibDmaHostLayoutPolicy {
    /// Contiguous raw byte stream with zero host layout permutation.
    ContiguousRaw,
    /// Standard `DeepSea` `(8, 128)` + second-level sub-byte packing (`BF16`, `FP8`, `INT4`, `FP4`) via [`Shape`].
    RowMajorToTpuTiled8x128(Shape),
    /// Trillium (`v6e`) / Ironwood (`v7x`) `256x256` MXU `(16, 256)` 2D matrix tile permutation.
    RowMajorToTrilliumTiled16x256 {
        /// Logical matrix row count (`>= 1`).
        rows: usize,
        /// Logical matrix column count (`>= 1`).
        cols: usize,
        /// Element byte width (`1`, `2`, or `4`).
        elem_bytes: usize,
    },
}

/// Tiles a 2D row-major matrix `(rows, cols)` of `elem_bytes`-wide elements into `(16, 256)` hardware HBM tiles (`256`-byte aligned) for `v6e` Trillium and `v7x` Ironwood
///
/// `256x256` MXUs.
///
/// # Arguments
///
/// * `src` - Row-major source byte slice (`rows * cols * elem_bytes` bytes).
/// * `rows` - Logical row count (`>= 1`).
/// * `cols` - Logical column count (`>= 1`).
/// * `elem_bytes` - Bytes per scalar element (`1`, `2`, or `4`).
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if dimensions are zero or `src.len()` does not match `rows * cols * elem_bytes`.
pub fn tile_row_major_to_16x256(
    src: &[u8],
    rows: usize,
    cols: usize,
    elem_bytes: usize,
) -> LibTpuResult<Vec<u8>> {
    if rows == 0 || cols == 0 || !matches!(elem_bytes, 1 | 2 | 4) {
        return Err(LibTpuError::InvalidArgument {
            parameter: "tile_row_major_to_16x256",
            reason: format!(
                "Invalid 16x256 tile geometry rows={rows}, cols={cols}, elem_bytes={elem_bytes}"
            ),
        });
    }
    let expected = rows
        .checked_mul(cols)
        .and_then(|n| n.checked_mul(elem_bytes))
        .ok_or(LibTpuError::NumericOverflow {
            context: "tile_row_major_to_16x256",
        })?;
    if src.len() != expected {
        return Err(LibTpuError::InvalidArgument {
            parameter: "src",
            reason: format!(
                "Expected {expected} bytes for ({rows}x{cols}x{elem_bytes}B), got {}",
                src.len()
            ),
        });
    }
    let tile_rows = rows.div_ceil(16);
    let tile_cols = cols.div_ceil(256);
    let tile_elems = 16 * 256;
    let raw_tiled_bytes = tile_rows * tile_cols * tile_elems * elem_bytes;
    let aligned_bytes = raw_tiled_bytes.div_ceil(256) * 256;
    let mut dst = vec![0_u8; aligned_bytes];
    for tr in 0..tile_rows {
        for tc in 0..tile_cols {
            let tile_base_elem = (tr * tile_cols + tc) * tile_elems;
            for ir in 0..16 {
                let r = tr * 16 + ir;
                if r >= rows {
                    continue;
                }
                for ic in 0..256 {
                    let c = tc * 256 + ic;
                    if c >= cols {
                        continue;
                    }
                    let src_off = (r * cols + c) * elem_bytes;
                    let dst_off = (tile_base_elem + ir * 256 + ic) * elem_bytes;
                    dst.get_mut(dst_off..dst_off + elem_bytes)
                        .into_iter()
                        .zip(src.get(src_off..src_off + elem_bytes))
                        .for_each(|(d_slice, s_slice)| d_slice.copy_from_slice(s_slice));
                }
            }
        }
    }
    Ok(dst)
}

/// Untiles a `(16, 256)` hardware-tiled HBM byte slice back into an unpadded row-major `(rows, cols)` matrix.
///
/// # Arguments
///
/// * `tiled` - Hardware `(16, 256)` tiled byte slice.
/// * `rows` - Logical row count (`>= 1`).
/// * `cols` - Logical column count (`>= 1`).
/// * `elem_bytes` - Bytes per scalar element (`1`, `2`, or `4`).
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if dimensions are invalid or `tiled` is shorter than the tiled footprint.
pub fn untile_16x256_to_row_major(
    tiled: &[u8],
    rows: usize,
    cols: usize,
    elem_bytes: usize,
) -> LibTpuResult<Vec<u8>> {
    if rows == 0 || cols == 0 || !matches!(elem_bytes, 1 | 2 | 4) {
        return Err(LibTpuError::InvalidArgument {
            parameter: "untile_16x256_to_row_major",
            reason: format!(
                "Invalid 16x256 untile geometry rows={rows}, cols={cols}, elem_bytes={elem_bytes}"
            ),
        });
    }
    let tile_rows = rows.div_ceil(16);
    let tile_cols = cols.div_ceil(256);
    let tile_elems = 16 * 256;
    let min_tiled_bytes = tile_rows * tile_cols * tile_elems * elem_bytes;
    if tiled.len() < min_tiled_bytes {
        return Err(LibTpuError::InvalidArgument {
            parameter: "tiled",
            reason: format!(
                "Tiled buffer ({} B) smaller than required 16x256 footprint ({min_tiled_bytes} B)",
                tiled.len()
            ),
        });
    }
    let mut out = vec![0_u8; rows * cols * elem_bytes];
    for tr in 0..tile_rows {
        for tc in 0..tile_cols {
            let tile_base_elem = (tr * tile_cols + tc) * tile_elems;
            for ir in 0..16 {
                let r = tr * 16 + ir;
                if r >= rows {
                    continue;
                }
                for ic in 0..256 {
                    let c = tc * 256 + ic;
                    if c >= cols {
                        continue;
                    }
                    let src_off = (tile_base_elem + ir * 256 + ic) * elem_bytes;
                    let dst_off = (r * cols + c) * elem_bytes;
                    out.get_mut(dst_off..dst_off + elem_bytes)
                        .into_iter()
                        .zip(tiled.get(src_off..src_off + elem_bytes))
                        .for_each(|(d_slice, s_slice)| d_slice.copy_from_slice(s_slice));
                }
            }
        }
    }
    Ok(out)
}

/// Generation-authentic 64-byte (`8 x u64`) hardware HIB DMA submission ring entry.
///
/// Lowered directly from `asic_sw.deepsea.Dma`, `asic_sw.deepsea.jxc.DmaDescriptor`, and
/// `asic_sw.deepsea.{vxc,gxc,gxc.gfc}.Dma*` (`dma_encodings.proto`).
#[derive(Debug, Clone, PartialEq)]
pub struct EncodedHibDmaHardwareDescriptor {
    /// Transfer direction (`HostToDevice`, `DeviceToHost`, `DeviceToDevice`).
    pub direction: HibDmaTransferDirection,
    /// Target [` crate::types::TpuGeneration`].
    pub generation: crate::types::TpuGeneration,
    /// Source byte address (`HardwareIova` for `H2D`, `PhysicalHbmAddr` for `D2H`/`D2D`).
    pub source_addr: u64,
    /// Destination byte address (`PhysicalHbmAddr` for `H2D`/`D2D`, `HardwareIova` for `D2H`).
    pub dest_addr: u64,
    /// Transfer byte length (`> 0`, `4`-byte aligned).
    pub byte_len: u64,
    /// Monotonic `SyncFlag` completion threshold written by the DMA engine on completion.
    pub completion_sync_flag: u64,
    /// Generation-exact `DmaMemoryId` integer discriminant for the source endpoint.
    pub source_memory_id: i32,
    /// Generation-exact `DmaMemoryId` integer discriminant for the destination endpoint.
    pub dest_memory_id: i32,
    /// Generation-exact `DmaCoreId` integer discriminant (`DMA_CORE_ID_NON_CORE = 1` for HIB).
    pub core_id_encoding: i32,
    /// Generation-exact `DmaType` integer discriminant (`0` = local/host, `1` = remote unicast ICI).
    pub dma_type_encoding: i32,
    /// Canonical `prost`-generated `asic_sw.deepsea.Dma` message (`dma.proto`).
    pub deepsea_dma_proto: crate::proto::DeepseaDmaProto,
    /// Optional `prost`-generated `asic_sw.deepsea.jxc.DmaDescriptor` (`V2`/`V3` `jxc`).
    pub jxc_descriptor_proto: Option<crate::proto::JxcDmaDescriptorProto>,
    /// Packed `64`-byte (`8 x u64`) hardware HIB DMA submission ring packet.
    pub hardware_words: [u64; 8],
}

impl EncodedHibDmaHardwareDescriptor {
    /// Validates alignment and physical HBM partition bounds and encodes a generation-authentic
    /// [`EncodedHibDmaHardwareDescriptor`].
    ///
    /// # Arguments
    ///
    /// * `device_id` - Executing chip/device ordinal.
    /// * `queue_index` - Hardware HIB DMA queue index.
    /// * `generation` - Target [`crate::types::TpuGeneration`].
    /// * `direction` - [`HibDmaTransferDirection`].
    /// * `source_addr` - Source `HardwareIova` or `PhysicalHbmAddr` (`4`-byte aligned).
    /// * `dest_addr` - Destination `PhysicalHbmAddr` or `HardwareIova` (`4`-byte aligned).
    /// * `byte_len` - Positive `4`-byte-aligned byte count.
    /// * `completion_sync_flag` - Target completion `SyncFlag` sequence value.
    /// * `remote_target_chip_id` - Optional destination chip ID for cross-chip ICI `D2D`.
    /// * `hbm_partition` - Optional [`super::chip_config::PhysicalHbmCorePartition`] enforcing physical HBM bounds.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::PhysicalHbmDmaEngineError`] if `byte_len == 0`, addresses/length are
    /// not `4`-byte aligned, or any HBM endpoint falls outside `hbm_partition`.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn encode(
        device_id: DeviceId,
        queue_index: crate::types::HibQueueIndex,
        generation: crate::types::TpuGeneration,
        direction: HibDmaTransferDirection,
        source_addr: u64,
        dest_addr: u64,
        byte_len: u64,
        completion_sync_flag: u64,
        remote_target_chip_id: Option<i32>,
        hbm_partition: Option<&PhysicalHbmCorePartition>,
    ) -> LibTpuResult<Self> {
        use crate::proto::{
            DeepseaDmaCompletionProto, DeepseaDmaLocationProto, DeepseaDmaProto,
            DeepseaDmaStrideProto, DeepseaMemoryOrderingModelProto, DeepseaSyncFlagUpdateModeProto,
            GfcDmaCoreIdProto, GfcDmaDestOpcodeProto, GfcDmaMemoryIdProto, GfcDmaSourceOpcodeProto,
            GfcDmaTypeProto, GfcSyncModeProto, GxcDmaCoreIdProto, GxcDmaDestOpcodeProto,
            GxcDmaMemoryIdProto, GxcDmaSourceOpcodeProto, GxcDmaTypeProto, GxcSyncModeProto,
            JxcDmaDescriptorProto, VxcDmaCoreIdProto, VxcDmaDestOpcodeProto, VxcDmaMemoryIdProto,
            VxcDmaSourceOpcodeProto, VxcDmaTypeProto, VxcSyncModeProto,
        };
        use crate::types::{PhysicalHbmAddr, TpuGeneration};

        let (host_iova_diag, hbm_diag) = match direction {
            HibDmaTransferDirection::HostToDevice => (source_addr, dest_addr),
            HibDmaTransferDirection::DeviceToHost => (dest_addr, source_addr),
            HibDmaTransferDirection::DeviceToDevice => (0, dest_addr),
        };
        if byte_len == 0 || (byte_len & 3) != 0 || (source_addr & 3) != 0 || (dest_addr & 3) != 0 {
            return Err(LibTpuError::physical_hbm_dma_engine_error(
                device_id.0,
                u32::from(queue_index.0),
                String::from(direction.as_str()),
                host_iova_diag,
                hbm_diag,
                0x04,
                format!(
                    "Unaligned or empty HIB DMA descriptor (src={source_addr:#x}, dst={dest_addr:#x}, len={byte_len})"
                ),
            ));
        }

        if let Some(part) = hbm_partition {
            let part_span = PhysicalHbmRegionSpan {
                kind: PhysicalHbmRegionKind::UserTensorPool,
                start: part.physical_base,
                end: PhysicalHbmAddr(
                    part.physical_base
                        .0
                        .saturating_add(part.physical_capacity_bytes),
                ),
                byte_len: part.physical_capacity_bytes,
                alignment_bytes: 4,
            };
            let check_src_hbm = matches!(
                direction,
                HibDmaTransferDirection::DeviceToHost | HibDmaTransferDirection::DeviceToDevice
            );
            let check_dst_hbm = match direction {
                HibDmaTransferDirection::HostToDevice => true,
                HibDmaTransferDirection::DeviceToDevice => remote_target_chip_id.is_none(),
                HibDmaTransferDirection::DeviceToHost => false,
            };
            if check_src_hbm && !part_span.contains_range(PhysicalHbmAddr(source_addr), byte_len) {
                return Err(LibTpuError::physical_hbm_dma_engine_error(
                    device_id.0,
                    u32::from(queue_index.0),
                    String::from(direction.as_str()),
                    host_iova_diag,
                    source_addr,
                    0x02,
                    format!(
                        "Source HBM range [{source_addr:#x}, + {byte_len}) out of chip HBM partition bounds [{:#x}, +{:#x})",
                        part.physical_base.0, part.physical_capacity_bytes
                    ),
                ));
            }
            if check_dst_hbm && !part_span.contains_range(PhysicalHbmAddr(dest_addr), byte_len) {
                return Err(LibTpuError::physical_hbm_dma_engine_error(
                    device_id.0,
                    u32::from(queue_index.0),
                    String::from(direction.as_str()),
                    host_iova_diag,
                    dest_addr,
                    0x02,
                    format!(
                        "Destination HBM range [{dest_addr:#x}, + {byte_len}) out of chip HBM partition bounds [{:#x}, +{:#x})",
                        part.physical_base.0, part.physical_capacity_bytes
                    ),
                ));
            }
        }

        let is_remote = remote_target_chip_id.is_some();
        let (host_mem_id, hbm_mem_id, core_id_enc, src_op, dst_op, dma_type_enc, sync_mode_enc) =
            match generation {
                TpuGeneration::V7x => (
                    GfcDmaMemoryIdProto::Host as i32,
                    GfcDmaMemoryIdProto::SelfHbm as i32,
                    GfcDmaCoreIdProto::NonCore as i32,
                    GfcDmaSourceOpcodeProto::Read as u64,
                    GfcDmaDestOpcodeProto::Write as u64,
                    if is_remote {
                        GfcDmaTypeProto::RemoteUnicast as i32
                    } else {
                        GfcDmaTypeProto::LocalOrHost as i32
                    },
                    GfcSyncModeProto::Descriptor as u64,
                ),
                TpuGeneration::V6e => (
                    GxcDmaMemoryIdProto::Host as i32,
                    GxcDmaMemoryIdProto::Hbm as i32,
                    GxcDmaCoreIdProto::NonCore as i32,
                    GxcDmaSourceOpcodeProto::Read as u64,
                    GxcDmaDestOpcodeProto::Write as u64,
                    if is_remote {
                        GxcDmaTypeProto::RemoteUnicast as i32
                    } else {
                        GxcDmaTypeProto::LocalOrHost as i32
                    },
                    GxcSyncModeProto::Descriptor as u64,
                ),
                TpuGeneration::V2
                | TpuGeneration::V3
                | TpuGeneration::V4
                | TpuGeneration::V4Lite
                | TpuGeneration::V5e
                | TpuGeneration::V5p => (
                    VxcDmaMemoryIdProto::Host as i32,
                    VxcDmaMemoryIdProto::Hbm as i32,
                    VxcDmaCoreIdProto::NonCore as i32,
                    VxcDmaSourceOpcodeProto::Read as u64,
                    VxcDmaDestOpcodeProto::Write as u64,
                    if is_remote {
                        VxcDmaTypeProto::RemoteUnicast as i32
                    } else {
                        VxcDmaTypeProto::LocalOrHost as i32
                    },
                    VxcSyncModeProto::Descriptor as u64,
                ),
            };

        let (source_memory_id, dest_memory_id, src_loc, dst_loc) = match direction {
            HibDmaTransferDirection::HostToDevice => (
                host_mem_id,
                hbm_mem_id,
                DeepseaDmaLocationProto {
                    host_address: Some(source_addr),
                    ..DeepseaDmaLocationProto::default()
                },
                DeepseaDmaLocationProto {
                    byte_offset: Some(dest_addr),
                    ..DeepseaDmaLocationProto::default()
                },
            ),
            HibDmaTransferDirection::DeviceToHost => (
                hbm_mem_id,
                host_mem_id,
                DeepseaDmaLocationProto {
                    byte_offset: Some(source_addr),
                    ..DeepseaDmaLocationProto::default()
                },
                DeepseaDmaLocationProto {
                    host_address: Some(dest_addr),
                    ..DeepseaDmaLocationProto::default()
                },
            ),
            HibDmaTransferDirection::DeviceToDevice => (
                hbm_mem_id,
                hbm_mem_id,
                DeepseaDmaLocationProto {
                    byte_offset: Some(source_addr),
                    ..DeepseaDmaLocationProto::default()
                },
                DeepseaDmaLocationProto {
                    byte_offset: Some(dest_addr),
                    ..DeepseaDmaLocationProto::default()
                },
            ),
        };

        let target_chip_oneof = remote_target_chip_id.map(
            crate::proto::descriptor::generated_prost_schemas::asic_sw::deepsea::dma::TargetChipId::DestinationChipId,
        );
        let deepsea_dma_proto = DeepseaDmaProto {
            source: Some(src_loc),
            destination: Some(dst_loc),
            length_bytes: Some(byte_len),
            strides: vec![DeepseaDmaStrideProto {
                source_stride: Some(1),
                destination_stride: Some(1),
                next_steps_per_stride: Some(1),
            }],
            completion: Some(DeepseaDmaCompletionProto::DestinationComplete as i32),
            sync_flag_mode: Some(DeepseaSyncFlagUpdateModeProto::SyncFlagModeCountDones as i32),
            memory_ordering: Some(
                DeepseaMemoryOrderingModelProto::MemoryOrderingStrictCrossDmaThread as i32,
            ),
            thread_index: Some(u32::from(queue_index.0)),
            execution_order_required: Some(true),
            target_chip_id: target_chip_oneof,
            ..DeepseaDmaProto::default()
        };

        let jxc_descriptor_proto = matches!(generation, TpuGeneration::V2 | TpuGeneration::V3)
            .then(|| JxcDmaDescriptorProto {
                transfer_length: i64::try_from(byte_len).ok(),
                requestor: Some(2), // `DmaDescriptor.Requestor.HIB == 2`
                tag: i64::try_from(completion_sync_flag).ok(),
                ack_sync_flag_update: Some(true),
                ..JxcDmaDescriptorProto::default()
            });

        let src_mem_u64 = u64::try_from(source_memory_id.max(0)).unwrap_or(0);
        let dst_mem_u64 = u64::try_from(dest_memory_id.max(0)).unwrap_or(0);
        let core_u64 = u64::try_from(core_id_enc.max(0)).unwrap_or(0);
        let dtype_u64 = u64::try_from(dma_type_enc.max(0)).unwrap_or(0);
        let remote_chip_u64 = u64::try_from(remote_target_chip_id.unwrap_or(0).max(0)).unwrap_or(0);
        let header_word0 = 1_u64 // valid bit
            | (src_op << 1)
            | (dst_op << 4)
            | (src_mem_u64 << 8)
            | (dst_mem_u64 << 12)
            | (core_u64 << 16)
            | (dtype_u64 << 20)
            | (sync_mode_enc << 22)
            | (u64::from(queue_index.0) << 24)
            | (u64::from(generation as u8) << 32)
            | (remote_chip_u64 << 40);
        let hardware_words = [
            header_word0,
            source_addr,
            dest_addr,
            byte_len,
            completion_sync_flag,
            u64::from(device_id.0),
            1, // stride = 1 contiguous/tiled block
            header_word0 ^ source_addr ^ dest_addr ^ byte_len ^ completion_sync_flag,
        ];

        Ok(Self {
            direction,
            generation,
            source_addr,
            dest_addr,
            byte_len,
            completion_sync_flag,
            source_memory_id,
            dest_memory_id,
            core_id_encoding: core_id_enc,
            dma_type_encoding: dma_type_enc,
            deepsea_dma_proto,
            jxc_descriptor_proto,
            hardware_words,
        })
    }
}

/// Configuration for [`PhysicalHibDmaEngine`] honoring `TPU_PREMAPPED_BUFFER_SIZE`,
/// `TPU_PREMAPPED_BUFFER_PARTITION_COUNT`, and `TPU_PREMAPPED_BUFFER_TRANSFER_THRESHOLD_BYTES`.
#[derive(Debug, Clone)]
pub struct HibDmaStagingConfig {
    /// Owning logical [`DeviceId`].
    pub device_id: DeviceId,
    /// Target [`crate::types::TpuGeneration`].
    pub generation: crate::types::TpuGeneration,
    /// Active kernel driver family (`Vfio` or `Gasket`).
    pub driver_mode: KernelDriverMode,
    /// Open `VfioContainerFd` (`Vfio`) or `GasketDeviceFd` (`Gasket`) receiving IOMMU map/unmap `ioctl`s.
    pub iommu_fd: i32,
    /// Chip-local host NUMA socket index (`>= 0` binds staging pages via `MPOL_BIND`).
    pub numa_node: i32,
    /// Hardware HIB DMA submission queue index.
    pub queue_index: crate::types::HibQueueIndex,
    /// Total premapped hugepage staging pool capacity (`TPU_PREMAPPED_BUFFER_SIZE`).
    pub premapped_buffer_size: ByteSize,
    /// Number of equal staging partitions (`TPU_PREMAPPED_BUFFER_PARTITION_COUNT`).
    pub partition_count: u32,
    /// Byte threshold above which host buffers use dynamic zero-copy IOMMU pinning (`TPU_PREMAPPED_BUFFER_TRANSFER_THRESHOLD_BYTES`).
    pub transfer_threshold_bytes: ByteSize,
    /// Base `4 KiB`-aligned device IOVA for premapped staging partitions.
    pub base_staging_iova: crate::types::HardwareIova,
    /// Base `4 KiB`-aligned device IOVA for dynamic zero-copy host buffer pinnings.
    pub dynamic_zero_copy_base_iova: crate::types::HardwareIova,
    /// Base `4 KiB`-aligned device IOVA for the 64-byte HIB DMA submission descriptor ring.
    pub ring_base_iova: crate::types::HardwareIova,
    /// Power-of-two capacity of the HIB DMA submission descriptor ring (`>= 4`).
    pub ring_capacity_descriptors: u32,
    /// Whether physical BAR0 HIB doorbell CSR writes (`0x0001_0020`) are unmasked on this endpoint.
    pub ring_mmio_doorbell_enabled: bool,
    /// Optional read-end MSI-X [`crate::types::EventFdHandle`] awaited on completion.
    pub completion_eventfd: Option<crate::types::EventFdHandle>,
    /// Optional write-end [`crate::types::EventFdHandle`] signaled in SR-IOV VF warm-silicon / test loopback mode.
    pub loopback_signal_eventfd: Option<crate::types::EventFdHandle>,
    /// Bounded `poll()` wait deadline in milliseconds.
    pub completion_timeout_ms: i32,
}

impl HibDmaStagingConfig {
    /// Builds a [`HibDmaStagingConfig`] honoring `TPU_PREMAPPED_BUFFER_SIZE`, `TPU_PREMAPPED_BUFFER_PARTITION_COUNT`,
    ///
    /// and `TPU_PREMAPPED_BUFFER_TRANSFER_THRESHOLD_BYTES` from `init_config`.
    ///
    /// # Arguments
    ///
    /// * `init_config` - Parsed [`crate::config::TpuInitConfig`].
    /// * `device_id` - Target [`DeviceId`].
    /// * `driver_mode` - [`super::KernelDriverMode`] (`Vfio` or `Gasket`).
    /// * `iommu_fd` - Open VFIO container or Gasket `/dev/accel*` descriptor.
    /// * `numa_node` - Chip-local NUMA node (`-1` if unspecified).
    #[must_use]
    pub fn from_init_config(
        init_config: &crate::config::TpuInitConfig,
        device_id: DeviceId,
        driver_mode: KernelDriverMode,
        iommu_fd: i32,
        numa_node: i32,
    ) -> Self {
        let (ring_base_iova, base_staging_iova, dynamic_zero_copy_base_iova) =
            if driver_mode == KernelDriverMode::Gasket {
                // Keep all Gasket ATT IOVAs strictly below `2 GiB` (`0x8000_0000` = `524,288` x `4 KiB`
                // simple linear ATT pages on `TPU v4` `/dev/accel0..3`).
                (
                    crate::types::HardwareIova(0x0100_0000),
                    crate::types::HardwareIova(0x0200_0000),
                    crate::types::HardwareIova(0x2000_0000),
                )
            } else {
                // Placed at `4 GiB` (`0x0001_0000_0000`) strictly above the x86-64 `0xFE00_0000..0xFFFF_FFFF`
                // IOAPIC / MSI-X interrupt reserved IOVA hole enforced by Linux `vfio_iommu_type1`.
                (
                    crate::types::HardwareIova(0x1000_0000),
                    crate::types::HardwareIova(0x4000_0000),
                    crate::types::HardwareIova(0x0001_0000_0000),
                )
            };
        Self {
            device_id,
            generation: init_config.generation,
            driver_mode,
            iommu_fd,
            numa_node,
            queue_index: crate::types::HibQueueIndex(0),
            premapped_buffer_size: ByteSize(init_config.premapped_buffer_size.0.max(4096 * 4)),
            partition_count: init_config.premapped_buffer_partition_count(),
            transfer_threshold_bytes: init_config.premapped_buffer_transfer_threshold_bytes(),
            base_staging_iova,
            dynamic_zero_copy_base_iova,
            ring_base_iova,
            ring_capacity_descriptors: 64,
            ring_mmio_doorbell_enabled: true,
            completion_eventfd: None,
            loopback_signal_eventfd: None,
            completion_timeout_ms: 5_000,
        }
    }
}

/// Pre-allocated, NUMA-bound, IOMMU-pinned host hugepage staging partition managed by [`PhysicalHibDmaEngine`].
#[derive(Debug)]
pub struct HibPinnedStagingPartition {
    /// Zero-based staging partition ordinal (`0..partition_count`).
    pub partition_index: u32,
    /// Pinned device [`crate::types::HardwareIova`] mapped to `buffer.host_vaddr()`.
    pub iova: crate::types::HardwareIova,
    /// Mapped byte capacity of this partition (`4 KiB` / `2 MiB` aligned).
    pub mapped_bytes: ByteSize,
    /// Whether `SYS_mbind(MPOL_BIND)` succeeded on `numa_node`.
    pub numa_bound: bool,
    /// Backing `MAP_HUGETLB` / page-aligned [`PinnedDmaBuffer`].
    pub buffer: PinnedDmaBuffer,
}

/// Completion summary returned by [`PhysicalHibDmaEngine`] `H2D`, `D2H`, and `D2D` operations.
#[derive(Debug, Clone)]
pub struct PhysicalHibDmaTransferReport {
    /// Executed transfer direction.
    pub direction: HibDmaTransferDirection,
    /// Total on-device HBM payload bytes transferred.
    pub bytes_transferred: u64,
    /// Number of 64-byte hardware HIB DMA descriptors submitted.
    pub descriptors_submitted: u32,
    /// Whether dynamic zero-copy IOMMU pinning was used (`payload >= transfer_threshold_bytes`).
    pub used_zero_copy_dynamic_pin: bool,
    /// Updated producer [`crate::types::HibRingTail`] after submission.
    pub final_ring_tail: crate::types::HibRingTail,
    /// Completed `SyncFlag` threshold value.
    pub completion_sync_flag: u64,
    /// Resolved asynchronous [`crate::pjrt::PjrtCoreEvent`] handle (`is_ready() == true`).
    pub completion_event: std::sync::Arc<crate::pjrt::PjrtCoreEvent>,
}

/// Physical Host Interface Block (`HIB`) IOMMU & DMA descriptor ring engine (`PhysicalHibDmaEngine`,
/// `REAL_TODO_PLAN.md` §7.2).
///
/// Pre-allocates and IOMMU-pins NUMA-local (`MPOL_BIND`) hugepage staging partitions, supports
/// dynamic zero-copy `VFIO_IOMMU_MAP_DMA` / `GASKET_IOCTL_MAP_BUFFER` pinning for large host buffers,
/// encodes generation-authentic `DeepSea` DMA descriptors (`dma.proto` & `dma_encodings.proto`) with
/// on-the-fly `(8, 128)` / `(16, 256)` tiling & untiling, rings the BAR0 HIB DMA tail doorbell CSR,
/// awaits MSI-X `eventfd` completion without busy-spinning, and resolves `PJRT_Event_OnReady` callbacks.
#[derive(Debug)]
pub struct PhysicalHibDmaEngine {
    /// Underlying OS kernel syscall & IOMMU `ioctl` provider.
    pub(super) syscalls: std::sync::Arc<dyn SyscallProvider>,
    /// Physical BAR0/BAR2/BAR4 MMIO transport.
    pub(super) mmio_transport: std::sync::Arc<dyn SiliconMmioTransport>,
    /// Asynchronous MSI-X `eventfd` completion reactor resolving [`crate::pjrt::PjrtCoreEvent`] waiters.
    pub(super) reactor: std::sync::Arc<MsiXInterruptReactor>,
    /// Immutable staging & IOMMU configuration.
    pub config: HibDmaStagingConfig,
    /// Physical HBM partition bounds enforced on every `H2D`, `D2H`, and `D2D` descriptor.
    pub hbm_partition: PhysicalHbmCorePartition,
    /// IOMMU-pinned `64`-byte descriptor ring buffer mapped at `config.ring_base_iova`.
    pub(super) ring_buffer: PinnedDmaBuffer,
    /// Pre-allocated, NUMA-bound, IOMMU-pinned staging partitions.
    pub staging_partitions: Vec<HibPinnedStagingPartition>,
    /// Current consumer [`crate::types::HibRingHead`].
    pub ring_head: crate::types::HibRingHead,
    /// Current producer [`crate::types::HibRingTail`].
    pub ring_tail: crate::types::HibRingTail,
    /// Next rotating staging partition cursor.
    pub(super) next_partition_cursor: usize,
    /// Monotonic hardware `SyncFlag` sequence counter.
    pub(super) next_sync_flag: u64,
    /// Monotonic dynamic zero-copy IOVA bump cursor.
    pub(super) next_dynamic_iova: u64,
    /// Active dynamically pinned zero-copy `(HardwareIova -> ByteSize)` ranges.
    pub(super) active_zero_copy_pins: BTreeMap<crate::types::HardwareIova, ByteSize>,
    /// Optional direct `PCIe` BAR HBM/SRAM aperture (`BAR2` on `v4`, `BAR4` on `v5e`/`v5p`/`v6e`) for direct window transfers.
    pub(super) direct_bar_aperture: Option<MappedBarAperture>,
    /// Page-chunked (`64 KiB`) pinned physical DMA loopback pages keyed by `hbm_page_base` when `config.loopback_signal_eventfd.is_some()` (SR-IOV VF Phase 4 DMA round-trip
    ///
    /// verification without `TensorCore` kernel launch).
    pub(super) loopback_pages: BTreeMap<u64, Vec<u8>>,
    /// Tracks whether [`Self::teardown`] has already unmapped all IOMMU ranges.
    pub(super) torn_down: bool,
}
