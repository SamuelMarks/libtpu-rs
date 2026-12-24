//! Outlined `#[cold]` boxed diagnostic constructors for compiler, HAL, and pod [`LibTpuError`] variants.

use super::LibTpuError;
#[allow(clippy::wildcard_imports)]
use super::details::*;

impl LibTpuError {
    /// Constructs a [`LibTpuError::ExternalPjrtProxyLoadFailed`] with a boxed payload.
    ///
    /// # Arguments
    ///
    /// * `library_path` - Path configured in `PJRT_TPU_LIBRARY_PATH`.
    /// * `symbol_name` - Dynamic C symbol name being resolved.
    /// * `reason` - Human-readable `dlopen` / `dlsym` or loop-guard failure reason.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn external_pjrt_proxy_load_failed(
        library_path: String,
        symbol_name: &'static str,
        reason: String,
    ) -> Self {
        Self::ExternalPjrtProxyLoadFailed(Box::new(ExternalPjrtProxyLoadDetail {
            library_path,
            symbol_name,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::AbiVersionMismatch`] with a boxed payload.
    ///
    /// # Arguments
    ///
    /// * `component` - Static ABI subsystem identifier.
    /// * `expected_version` - Expected version string.
    /// * `observed_version` - Observed version string.
    /// * `reason` - Compatibility diagnostic explanation.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn abi_version_mismatch(
        component: &'static str,
        expected_version: String,
        observed_version: String,
        reason: String,
    ) -> Self {
        Self::AbiVersionMismatch(Box::new(AbiVersionMismatchDetail {
            component,
            expected_version,
            observed_version,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::FirmwareTraceReplayMismatch`] with a boxed payload.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Logical TPU device ordinal.
    /// * `generation` - Short TPU generation identifier (`"v4"`, `"v5e"`, `"v5p"`, `"v6e"`, `"v7x"`).
    /// * `step_index` - Zero-based firmware trace step index.
    /// * `mmio_offset` - BAR0/BAR2 MMIO byte offset probed.
    /// * `expected_mask` - Expected status bitmask.
    /// * `observed_value` - Observed 64-bit register value.
    /// * `reason` - Diagnostic divergence explanation.
    #[cold]
    #[inline(never)]
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn firmware_trace_replay_mismatch(
        device_id: u32,
        generation: &'static str,
        step_index: u32,
        mmio_offset: u64,
        expected_mask: u64,
        observed_value: u64,
        reason: String,
    ) -> Self {
        Self::FirmwareTraceReplayMismatch(Box::new(FirmwareTraceReplayMismatchDetail {
            device_id,
            generation,
            step_index,
            mmio_offset,
            expected_mask,
            observed_value,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::OpticalSerdesTrainingTimeout`] with a boxed payload.
    ///
    /// # Arguments
    ///
    /// * `chip_id` - Physical global chip identifier.
    /// * `port_id` - Physical ICI torus port index (`0..6`).
    /// * `pcs_status_csr` - Observed BAR0 PCS/PMA status CSR word.
    /// * `fec_uncorrectable_count` - Uncorrectable FEC symbol error counter.
    /// * `timeout_ms` - Training deadline in milliseconds.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn optical_serdes_training_timeout(
        chip_id: u32,
        port_id: u8,
        pcs_status_csr: u64,
        fec_uncorrectable_count: u32,
        timeout_ms: u64,
    ) -> Self {
        Self::OpticalSerdesTrainingTimeout(Box::new(OpticalSerdesTrainingDetail {
            chip_id,
            port_id,
            pcs_status_csr,
            fec_uncorrectable_count,
            timeout_ms,
        }))
    }

    /// Constructs a [`LibTpuError::BufferDonationAliasConflict`] with a boxed payload.
    ///
    /// # Arguments
    ///
    /// * `executable_name` - Compiled PJRT executable name.
    /// * `input_parameter_index` - Zero-based donated input parameter index.
    /// * `output_index` - Zero-based aliased output slot index.
    /// * `reason` - Conflict diagnostic message.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn buffer_donation_alias_conflict(
        executable_name: String,
        input_parameter_index: usize,
        output_index: usize,
        reason: String,
    ) -> Self {
        Self::BufferDonationAliasConflict(Box::new(BufferDonationConflictDetail {
            executable_name,
            input_parameter_index,
            output_index,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::FlashAttentionTilingError`] with a boxed payload.
    ///
    /// # Arguments
    ///
    /// * `computation_name` - MLIR / HLO computation name.
    /// * `num_q_heads` - Query head count.
    /// * `num_kv_heads` - Key/value head count.
    /// * `head_dim` - Per-head feature dimension.
    /// * `reason` - Tiling or VMEM scratchpad failure explanation.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn flash_attention_tiling_error(
        computation_name: String,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        reason: String,
    ) -> Self {
        Self::FlashAttentionTilingError(Box::new(FlashAttentionTilingDetail {
            computation_name,
            num_q_heads,
            num_kv_heads,
            head_dim,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::NumaWorkerTopologyError`] with a boxed payload.
    ///
    /// # Arguments
    ///
    /// * `numa_node` - Linux `sysfs` NUMA node index (`-1` when unspecified).
    /// * `requested_workers` - Requested worker thread count.
    /// * `cpulist_raw` - Raw CPU affinity list string.
    /// * `reason` - Topology diagnostic message.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn numa_worker_topology_error(
        numa_node: i32,
        requested_workers: usize,
        cpulist_raw: String,
        reason: String,
    ) -> Self {
        Self::NumaWorkerTopologyError(Box::new(NumaWorkerTopologyDetail {
            numa_node,
            requested_workers,
            cpulist_raw,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::EmbeddingScatterBoundsError`] with a boxed payload.
    ///
    /// # Arguments
    ///
    /// * `table_rows` - Vocabulary row count of the embedding table.
    /// * `feature_width` - Embedding vector width per row.
    /// * `offending_index` - Out-of-bounds row index encountered.
    /// * `reason` - Bounds failure explanation.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn embedding_scatter_bounds_error(
        table_rows: usize,
        feature_width: usize,
        offending_index: i64,
        reason: String,
    ) -> Self {
        Self::EmbeddingScatterBoundsError(Box::new(EmbeddingScatterBoundsDetail {
            table_rows,
            feature_width,
            offending_index,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::PostFlrMicrocodeHandshakeFailed`] with a boxed payload.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Logical or physical TPU device ordinal.
    /// * `generation` - Short TPU generation identifier (`"v4"`, `"v5e"`, `"v5p"`, `"v6e"`, `"v7x"`).
    /// * `flr_state` - Post-open / VFIO FLR reset classification string.
    /// * `hib_fw_status_csr` - Observed BAR0 HIB firmware status CSR word.
    /// * `pxc_clock_gate_csr` - Observed BAR0/BAR2 `PXC_CSRS` clock-gate CSR word.
    /// * `expected_digest_hex` - Expected lowercase hexadecimal `Blake3` microcode digest.
    /// * `reason` - Detailed post-FLR handshake failure explanation.
    #[cold]
    #[inline(never)]
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn post_flr_microcode_handshake_failed(
        device_id: u32,
        generation: &'static str,
        flr_state: &'static str,
        hib_fw_status_csr: u64,
        pxc_clock_gate_csr: u64,
        expected_digest_hex: String,
        reason: String,
    ) -> Self {
        Self::from(Box::new(PostFlrMicrocodeHandshakeDetail {
            device_id,
            generation,
            flr_state,
            hib_fw_status_csr,
            pxc_clock_gate_csr,
            expected_digest_hex,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::HugepageH2dStagingError`] with a boxed payload.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical TPU device ordinal.
    /// * `requested_bytes` - Total H2D staging byte size requested.
    /// * `channel_count` - Number of parallel H2D worker channels configured.
    /// * `alignment_bytes` - Required hugepage / DMA byte alignment.
    /// * `os_errno` - Optional OS `errno` value from `mmap` / `madvise` / `ioctl`.
    /// * `reason` - Detailed hugepage staging failure diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn hugepage_h2d_staging_error(
        device_id: u32,
        requested_bytes: usize,
        channel_count: u16,
        alignment_bytes: usize,
        os_errno: Option<i32>,
        reason: String,
    ) -> Self {
        Self::from(Box::new(HugepageH2dStagingDetail {
            device_id,
            requested_bytes,
            channel_count,
            alignment_bytes,
            os_errno,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::IciHardwareRingCollectiveError`] with a boxed payload.
    ///
    /// # Arguments
    ///
    /// * `collective_kind` - Hardware ICI collective name (`"AllReduce"`, `"ReduceScatter"`, etc.).
    /// * `ring_epoch` - Monotonic ICI ring execution epoch identifier.
    /// * `local_chip_id` - Local participating TPU chip ordinal.
    /// * `peer_chip_id` - Peer TPU chip ordinal on the ICI ring.
    /// * `sync_flag_index` - Hardware `SyncFlag` register index awaited.
    /// * `dma_status_csr` - Observed BAR0/BAR2 `AsyncDmaSlot` ring status CSR value.
    /// * `reason` - Detailed hardware collective ring failure diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn ici_hardware_ring_collective_error(
        collective_kind: &'static str,
        ring_epoch: u64,
        local_chip_id: u32,
        peer_chip_id: u32,
        sync_flag_index: u32,
        dma_status_csr: u64,
        reason: String,
    ) -> Self {
        Self::from(Box::new(IciHardwareRingCollectiveDetail {
            collective_kind,
            ring_epoch,
            local_chip_id,
            peer_chip_id,
            sync_flag_index,
            dma_status_csr,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::SparseCoreCooDmaQueueError`] with a boxed payload.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Logical TPU device ordinal.
    /// * `subcore_id` - Physical `SparseCore` subcore index (`0..4`).
    /// * `table_rows` - Vocabulary row count of the target embedding table.
    /// * `batch_nnz` - Active non-zero lookup/update IDs in the current batch tile.
    /// * `spmem_required_bytes` - Scratchpad `SPMEM` bytes required by the unsplit tile.
    /// * `spmem_capacity_bytes` - Available `SPMEM` byte capacity on the subcore.
    /// * `reason` - Detailed COO/CSR sort-and-dedup DMA failure explanation.
    #[cold]
    #[inline(never)]
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn sparse_core_coo_dma_queue_error(
        device_id: u32,
        subcore_id: u8,
        table_rows: usize,
        batch_nnz: usize,
        spmem_required_bytes: usize,
        spmem_capacity_bytes: usize,
        reason: String,
    ) -> Self {
        Self::from(Box::new(SparseCoreCooDmaQueueDetail {
            device_id,
            subcore_id,
            table_rows,
            batch_nnz,
            spmem_required_bytes,
            spmem_capacity_bytes,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::MegatronTpFusionError`] with a boxed payload.
    ///
    /// # Arguments
    ///
    /// * `computation_name` - Enclosing MLIR / HLO computation name.
    /// * `shard_degree` - Tensor-parallel mesh shard degree (`1..=256`).
    /// * `hidden_size` - Model hidden dimension (`D`).
    /// * `intermediate_size` - `SwiGLU` / FFN intermediate projection dimension (`D_ff`).
    /// * `reason` - Detailed Megatron block fusion validation diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn megatron_tp_fusion_error(
        computation_name: String,
        shard_degree: u16,
        hidden_size: usize,
        intermediate_size: usize,
        reason: String,
    ) -> Self {
        Self::from(Box::new(MegatronTpFusionDetail {
            computation_name,
            shard_degree,
            hidden_size,
            intermediate_size,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::SymbolExportManifestError`] with a boxed payload.
    ///
    /// # Arguments
    ///
    /// * `artifact_path` - Path or identifier of the inspected shared library artifact.
    /// * `unexpected_symbol_count` - Count of unsanctioned leaked global symbols detected.
    /// * `missing_required_symbol` - First missing required ABI-gated Google or C11 SDK symbol.
    /// * `reason` - Detailed dynamic linker export audit diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn symbol_export_manifest_error(
        artifact_path: String,
        unexpected_symbol_count: usize,
        missing_required_symbol: Option<String>,
        reason: String,
    ) -> Self {
        Self::from(Box::new(SymbolExportManifestDetail {
            artifact_path,
            unexpected_symbol_count,
            missing_required_symbol,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::VfioBar2P2pPinningError`] with a boxed payload.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Logical TPU device ordinal.
    /// * `iommu_group` - Linux IOMMU group identifier (`0` on `Gasket`).
    /// * `numa_node` - Target host NUMA socket node (`-1` when uniform).
    /// * `bar2_iova` - Target BAR2 / IOVA base address requested.
    /// * `length_bytes` - Byte length of the hugepage BAR2 aperture window.
    /// * `os_errno` - Optional OS error code (`errno`).
    /// * `reason` - Detailed BAR2 hugepage pinning failure diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn vfio_bar2_p2p_pinning_error(
        device_id: u32,
        iommu_group: u32,
        numa_node: i32,
        bar2_iova: u64,
        length_bytes: usize,
        os_errno: Option<i32>,
        reason: String,
    ) -> Self {
        Self::from(Box::new(VfioBar2P2pPinningDetail {
            device_id,
            iommu_group,
            numa_node,
            bar2_iova,
            length_bytes,
            os_errno,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::MicrocodeFirmwareDiscoveryError`] with a boxed payload.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Logical TPU device ordinal.
    /// * `generation` - Short TPU generation identifier (`"v4"`, `"v5e"`, `"v5p"`, `"v6e"`, `"v7x"`).
    /// * `searched_paths` - Host firmware search paths or mailbox slots inspected.
    /// * `hib_status_csr` - Observed BAR0 HIB firmware status CSR value.
    /// * `reason` - Detailed firmware discovery or authentication diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn microcode_firmware_discovery_error(
        device_id: u32,
        generation: &'static str,
        searched_paths: Vec<String>,
        hib_status_csr: u64,
        reason: String,
    ) -> Self {
        Self::from(Box::new(MicrocodeFirmwareDiscoveryDetail {
            device_id,
            generation,
            searched_paths,
            hib_status_csr,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::AutodiffBackwardFusionError`] with a boxed payload.
    ///
    /// # Arguments
    ///
    /// * `pass_name` - Compiler backward/optimizer pass name.
    /// * `computation_name` - Enclosing MLIR / HLO computation name.
    /// * `hidden_dim` - Model hidden or head dimension (`D`).
    /// * `sequence_len` - Attention or sequence token length (`S`).
    /// * `reason` - Detailed backward graph validation diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn autodiff_backward_fusion_error(
        pass_name: &'static str,
        computation_name: String,
        hidden_dim: usize,
        sequence_len: usize,
        reason: String,
    ) -> Self {
        Self::from(Box::new(AutodiffBackwardFusionDetail {
            pass_name,
            computation_name,
            hidden_dim,
            sequence_len,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::SparseCoreSiliconQueueTimeout`] with a boxed payload.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Logical TPU device ordinal.
    /// * `subcore_mask` - Active `SC0..SC3` subcore bitmask.
    /// * `queue_id` - Hardware `SparseCore` COO/CSR DMA queue index (`0..8`).
    /// * `run_control_csr` - Observed `BAR0_CSR_SPARSECORE_RUN_CONTROL` register word.
    /// * `sync_handshake_csr` - Observed `BAR0_CSR_SPARSECORE_SYNC_HANDSHAKE` register word.
    /// * `timeout_us` - Queue completion deadline in microseconds.
    /// * `reason` - Detailed `SparseCore` silicon queue timeout diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn sparse_core_silicon_queue_timeout(
        device_id: u32,
        subcore_mask: u8,
        queue_id: u8,
        run_control_csr: u64,
        sync_handshake_csr: u64,
        timeout_us: u64,
        reason: String,
    ) -> Self {
        Self::from(Box::new(SparseCoreSiliconQueueDetail {
            device_id,
            subcore_mask,
            queue_id,
            run_control_csr,
            sync_handshake_csr,
            timeout_us,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::OpticalRdmaPodCollectiveError`] with a boxed payload.
    ///
    /// # Arguments
    ///
    /// * `slice_id` - Multi-host pod slice identifier.
    /// * `host_id` - Participating worker host ordinal.
    /// * `port_index` - Physical optical ICI torus port index (`0..6`).
    /// * `pcs_lock_flags` - Observed BAR0 `OpticalPcsLockFlags` bitmask.
    /// * `vc_channel` - Active torus virtual channel (`0` or `1`).
    /// * `fallback_engaged` - Whether automatic multi-rail DCN fallback was engaged.
    /// * `reason` - Detailed optical RDMA pod collective diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn optical_rdma_pod_collective_error(
        slice_id: u32,
        host_id: u32,
        port_index: u8,
        pcs_lock_flags: u32,
        vc_channel: u8,
        fallback_engaged: bool,
        reason: String,
    ) -> Self {
        Self::from(Box::new(OpticalRdmaPodCollectiveDetail {
            slice_id,
            host_id,
            port_index,
            pcs_lock_flags,
            vc_channel,
            fallback_engaged,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::HardwarePmuTelemetryError`] with a boxed payload.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Logical TPU device ordinal.
    /// * `pmu_domain` - Hardware `PMU` counter domain name.
    /// * `csr_offset` - BAR0 CSR byte offset queried during `PMU` sampling.
    /// * `reason` - Detailed `PMU` sampling or `XSpace` serialization diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn hardware_pmu_telemetry_error(
        device_id: u32,
        pmu_domain: &'static str,
        csr_offset: u64,
        reason: String,
    ) -> Self {
        Self::from(Box::new(HardwarePmuTelemetryDetail {
            device_id,
            pmu_domain,
            csr_offset,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::AuthenticatedHibFirmwareError`] with an outlined boxed payload.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Logical TPU device ordinal.
    /// * `generation` - Short TPU generation identifier (`"v4"`, `"v5e"`, `"v5p"`, `"v6e"`, `"v7x"`).
    /// * `firmware_slot` - BAR0 HIB management-controller firmware slot ordinal (`0..8`).
    /// * `certificate_blake3` - Expected or observed 32-byte `Blake3` certificate digest.
    /// * `hib_auth_status_csr` - Observed BAR0 `HIB_AUTH_STATUS` CSR word.
    /// * `pxc_clock_mask` - Observed BAR0 `PXC_CSRS` systolic clock-island mask.
    /// * `reason` - Detailed signed HIB authentication or clock-ungating diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn authenticated_hib_firmware_error(
        device_id: u32,
        generation: &'static str,
        firmware_slot: u8,
        certificate_blake3: [u8; 32],
        hib_auth_status_csr: u64,
        pxc_clock_mask: u64,
        reason: String,
    ) -> Self {
        Self::from(Box::new(AuthenticatedHibFirmwareDetail {
            device_id,
            generation,
            firmware_slot,
            certificate_blake3,
            hib_auth_status_csr,
            pxc_clock_mask,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::AmxTileConfigurationError`] with an outlined boxed payload.
    ///
    /// # Arguments
    ///
    /// * `xfeature_mask` - Requested `XFEATURE` bitmask (`XTILECFG | XTILEDATA`).
    /// * `palette_id` - `LDTILECFG` palette identifier.
    /// * `tile_reg` - Offending `tmm0..tmm7` tile register index.
    /// * `rows` - Configured tile row count (`1..=16`).
    /// * `bytes_per_row` - Configured byte stride per tile row (`1..=64`).
    /// * `os_errno` - Optional OS `errno` from `arch_prctl`.
    /// * `reason` - Detailed AMX permission or palette validation diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn amx_tile_configuration_error(
        xfeature_mask: u64,
        palette_id: u8,
        tile_reg: u8,
        rows: u8,
        bytes_per_row: u16,
        os_errno: Option<i32>,
        reason: String,
    ) -> Self {
        Self::from(Box::new(AmxTileConfigurationDetail {
            xfeature_mask,
            palette_id,
            tile_reg,
            rows,
            bytes_per_row,
            os_errno,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::P2pDmaBufTransferError`] with an outlined boxed payload.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical TPU device ordinal.
    /// * `dmabuf_fd` - Exported or imported Linux `dma-buf` file descriptor.
    /// * `bar2_offset` - Target pinned BAR2 byte offset within the HBM aperture.
    /// * `transfer_bytes` - Requested peer-to-peer transfer size in bytes.
    /// * `p2p_distance_class` - Classified `PCIe` peer-to-peer topology distance class.
    /// * `os_errno` - Optional OS `errno`.
    /// * `reason` - Detailed peer-to-peer DMA failure diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn p2p_dmabuf_transfer_error(
        device_id: u32,
        dmabuf_fd: i32,
        bar2_offset: u64,
        transfer_bytes: usize,
        p2p_distance_class: &'static str,
        os_errno: Option<i32>,
        reason: String,
    ) -> Self {
        Self::from(Box::new(P2pDmaBufTransferDetail {
            device_id,
            dmabuf_fd,
            bar2_offset,
            transfer_bytes,
            p2p_distance_class,
            os_errno,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::MlirDenseResourceBorrowError`] with an outlined boxed payload.
    ///
    /// # Arguments
    ///
    /// * `resource_key` - MLIR `asm_resource_blob` or `DenseElementsAttr` identifier key.
    /// * `expected_bytes` - Expected tensor payload byte length.
    /// * `actual_bytes` - Actual byte slice length present in the MLIR resource section.
    /// * `alignment_bytes` - Requested slab alignment in bytes.
    /// * `reason` - Detailed zero-copy MLIR constant borrowing diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn mlir_dense_resource_borrow_error(
        resource_key: String,
        expected_bytes: usize,
        actual_bytes: usize,
        alignment_bytes: usize,
        reason: String,
    ) -> Self {
        Self::from(Box::new(MlirDenseResourceBorrowDetail {
            resource_key,
            expected_bytes,
            actual_bytes,
            alignment_bytes,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::SparseCoreSpmemOverlapError`] with an outlined boxed payload.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Logical TPU device ordinal.
    /// * `subcore_mask` - Active `SC0..SC3` subcore bitmask.
    /// * `spmem_offset` - Target `SPMEM` scratchpad byte offset.
    /// * `tc_sync_flag` - Producer `TensorCore` hardware `SyncFlag` index.
    /// * `sc_sync_flag` - Consumer `SparseCore` completion `SyncFlag` index.
    /// * `table_rows` - Total vocabulary row count of the target embedding table.
    /// * `reason` - Detailed `TC <-> SC` `SPMEM` overlap diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn sparse_core_spmem_overlap_error(
        device_id: u32,
        subcore_mask: u8,
        spmem_offset: u64,
        tc_sync_flag: u32,
        sc_sync_flag: u32,
        table_rows: usize,
        reason: String,
    ) -> Self {
        Self::from(Box::new(SparseCoreSpmemOverlapDetail {
            device_id,
            subcore_mask,
            spmem_offset,
            tc_sync_flag,
            sc_sync_flag,
            table_rows,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::OpticalOcsTopologyReconfigError`] with an outlined boxed payload.
    ///
    /// # Arguments
    ///
    /// * `slice_id` - Multi-host pod slice identifier.
    /// * `num_hosts` - Number of participating hosts in the pod slice.
    /// * `ocs_switch_id` - Optical Circuit Switch (`OCS`) unit identifier.
    /// * `broken_link_coords` - 3D torus `(x, y, z)` coordinates of the degraded wrap link.
    /// * `serdes_pcs_flags` - Observed BAR0 `SerDes` PCS lock status flags.
    /// * `reason` - Detailed OCS wrap-link rerouting or pod collective diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn optical_ocs_topology_reconfig_error(
        slice_id: u32,
        num_hosts: u32,
        ocs_switch_id: u16,
        broken_link_coords: [u16; 3],
        serdes_pcs_flags: u32,
        reason: String,
    ) -> Self {
        Self::from(Box::new(OpticalOcsTopologyReconfigDetail {
            slice_id,
            num_hosts,
            ocs_switch_id,
            broken_link_coords,
            serdes_pcs_flags,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::VpuSubnormalCharacterizationError`] with an outlined boxed payload.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target TPU generation short name (`"v2"`..`"v7x"`).
    /// * `opcode_name` - Custom Pallas / VPU intrinsic mnemonic.
    /// * `input_bits` - Raw IEEE-754 32-bit input pattern triggering drift.
    /// * `observed_ulp_delta` - Observed ULP error relative to hardware silicon characterization.
    /// * `max_allowed_ulp` - Maximum permitted ULP error bound (`0` or `1`).
    /// * `reason` - Detailed FTZ/DAZ or ROM segment boundary diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn vpu_subnormal_characterization_error(
        generation: &'static str,
        opcode_name: &'static str,
        input_bits: u32,
        observed_ulp_delta: u32,
        max_allowed_ulp: u32,
        reason: String,
    ) -> Self {
        Self::from(Box::new(VpuSubnormalCharacterizationDetail {
            generation,
            opcode_name,
            input_bits,
            observed_ulp_delta,
            max_allowed_ulp,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::EmulatedHbmQuotaExceededError`] with an outlined boxed payload.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Emulated TPU chip ordinal.
    /// * `generation` - Cloud TPU generation mnemonic (`"v2"`..`"v7x"`).
    /// * `requested_bytes` - Requested allocation size in bytes.
    /// * `allocated_bytes` - Currently allocated emulated HBM bytes on the device.
    /// * `emulated_hbm_limit_bytes` - Active emulated HBM quota ceiling in bytes.
    /// * `reason` - Detailed pre-quota HBM capacity overflow diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn emulated_hbm_quota_exceeded_error(
        device_id: u32,
        generation: &'static str,
        requested_bytes: u64,
        allocated_bytes: u64,
        emulated_hbm_limit_bytes: u64,
        reason: String,
    ) -> Self {
        Self::from(Box::new(EmulatedHbmQuotaExceededDetail {
            device_id,
            generation,
            requested_bytes,
            allocated_bytes,
            emulated_hbm_limit_bytes,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::VirtualMeshThreadBudgetError`] with an outlined boxed payload.
    ///
    /// # Arguments
    ///
    /// * `virtual_chips` - Number of active virtual SPMD TPU chips on the host.
    /// * `requested_threads_per_chip` - Requested worker threads per virtual TPU chip.
    /// * `host_physical_cores` - Detected physical CPU core count on the host.
    /// * `reason` - Detailed virtual SPMD sub-team thread budgeting diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn virtual_mesh_thread_budget_error(
        virtual_chips: u32,
        requested_threads_per_chip: u32,
        host_physical_cores: u32,
        reason: String,
    ) -> Self {
        Self::from(Box::new(VirtualMeshThreadBudgetDetail {
            virtual_chips,
            requested_threads_per_chip,
            host_physical_cores,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::PagedKvCacheBlockTableError`] with an outlined boxed payload.
    ///
    /// # Arguments
    ///
    /// * `batch_index` - Zero-based sequence index in the active continuous batch.
    /// * `logical_block` - Zero-based logical page index along the sequence context length.
    /// * `block_id` - Signed physical KV page block identifier from `block_tables`.
    /// * `num_physical_blocks` - Total number of allocated physical KV cache pages.
    /// * `page_block_tokens` - Number of tokens stored per physical KV cache page.
    /// * `reason` - Detailed Pallas Ragged Paged KV-Cache block-table bounds diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn paged_kv_cache_block_table_error(
        batch_index: usize,
        logical_block: usize,
        block_id: i32,
        num_physical_blocks: usize,
        page_block_tokens: usize,
        reason: String,
    ) -> Self {
        Self::from(Box::new(PagedKvCacheBlockTableDetail {
            batch_index,
            logical_block,
            block_id,
            num_physical_blocks,
            page_block_tokens,
            reason,
        }))
    }
}
