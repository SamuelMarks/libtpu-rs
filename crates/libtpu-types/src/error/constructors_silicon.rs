//! Outlined `#[cold]` boxed diagnostic constructors for real-silicon, P2P, and Ironwood [`LibTpuError`] variants.

use super::LibTpuError;
#[allow(clippy::wildcard_imports)]
use super::details::*;

impl LibTpuError {
    /// Constructs a [`LibTpuError::PmuSiliconRingCalibrationError`] with an outlined boxed payload.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Logical TPU device ordinal.
    /// * `pmu_domain` - Hardware `PMU` counter domain name.
    /// * `ring_csr_offset` - BAR0 PMU ring CSR byte offset.
    /// * `pll_frequency_khz` - Sampled PLL frequency in kilohertz.
    /// * `watermark_slots` - Observed PMU ring watermark slot occupancy.
    /// * `reason` - Detailed PLL divider or ring watermark calibration diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn pmu_silicon_ring_calibration_error(
        device_id: u32,
        pmu_domain: &'static str,
        ring_csr_offset: u64,
        pll_frequency_khz: u32,
        watermark_slots: u32,
        reason: String,
    ) -> Self {
        Self::from(Box::new(PmuSiliconRingCalibrationDetail {
            device_id,
            pmu_domain,
            ring_csr_offset,
            pll_frequency_khz,
            watermark_slots,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::HibCommandRingInterruptError`] with an outlined boxed payload.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Logical TPU device ordinal.
    /// * `core_id` - Physical `TensorCore` ordinal (`0` or `1`).
    /// * `ring_head` - Observed BAR0 HIB command-ring head pointer.
    /// * `ring_tail` - Observed BAR0 HIB command-ring tail pointer.
    /// * `eventfd_raw` - Raw Linux `eventfd` completion descriptor.
    /// * `pcie_devsta_bits` - Sampled `PCIe` Device Status (`DEVSTA`) register bits.
    /// * `reason` - Detailed MSI-X / BAR0 command-ring completion diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn hib_command_ring_interrupt_error(
        device_id: u32,
        core_id: u8,
        ring_head: u32,
        ring_tail: u32,
        eventfd_raw: i32,
        pcie_devsta_bits: u16,
        reason: String,
    ) -> Self {
        Self::from(Box::new(HibCommandRingInterruptDetail {
            device_id,
            core_id,
            ring_head,
            ring_tail,
            eventfd_raw,
            pcie_devsta_bits,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::PcieAcsP2pTopologyError`] with an outlined boxed payload.
    ///
    /// # Arguments
    ///
    /// * `source_bdf` - Source `NVMe` or RDMA NIC `PCIe` BDF address.
    /// * `target_tpu_bdf` - Target Cloud TPU `PCIe` BDF address.
    /// * `switch_bdf` - Common upstream `PCIe` switch BDF address, if any.
    /// * `acs_ctrl_reg` - Sampled `PCI_EXT_CAP_ID_ACS` (`0x000D`) control register bits.
    /// * `iommu_group` - Target `VFIO` IOMMU group identifier.
    /// * `reason` - Detailed ACS capability or `NVMe` CMB P2PDMA diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn pcie_acs_p2p_topology_error(
        source_bdf: String,
        target_tpu_bdf: String,
        switch_bdf: Option<String>,
        acs_ctrl_reg: u16,
        iommu_group: u32,
        reason: String,
    ) -> Self {
        Self::from(Box::new(PcieAcsP2pTopologyDetail {
            source_bdf,
            target_tpu_bdf,
            switch_bdf,
            acs_ctrl_reg,
            iommu_group,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::SafetensorsCheckpointFormatError`] with an outlined boxed payload.
    ///
    /// # Arguments
    ///
    /// * `file_path` - Path or identifier of the `.safetensors` / `Orbax` checkpoint file.
    /// * `header_len_bytes` - Parsed 8-byte little-endian header length in bytes.
    /// * `tensor_name` - Target tensor key.
    /// * `expected_bytes` - Expected tensor byte span length from shape and dtype.
    /// * `actual_bytes` - Actual byte span or remaining file payload length.
    /// * `reason` - Detailed Safetensors/Orbax header or shard alignment diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn safetensors_checkpoint_format_error(
        file_path: String,
        header_len_bytes: u64,
        tensor_name: String,
        expected_bytes: u64,
        actual_bytes: u64,
        reason: String,
    ) -> Self {
        Self::from(Box::new(SafetensorsCheckpointFormatDetail {
            file_path,
            header_len_bytes,
            tensor_name,
            expected_bytes,
            actual_bytes,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::StreamingMlirParameterIngestError`] with an outlined boxed payload.
    ///
    /// # Arguments
    ///
    /// * `resource_name` - MLIR `dense_resource` symbol or SSA constant identifier.
    /// * `chunk_index` - Parallel ingestion or `Blake3` subtree chunk index.
    /// * `byte_offset` - Byte offset within the MLIR module or resource section.
    /// * `total_bytes` - Total declared byte size of the MLIR resource or hex literal.
    /// * `reason` - Detailed parallel MLIR parameter ingestion diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn streaming_mlir_parameter_ingest_error(
        resource_name: String,
        chunk_index: u32,
        byte_offset: usize,
        total_bytes: usize,
        reason: String,
    ) -> Self {
        Self::from(Box::new(StreamingMlirParameterIngestDetail {
            resource_name,
            chunk_index,
            byte_offset,
            total_bytes,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::WholeStepTrainingDonationError`] with an outlined boxed payload.
    ///
    /// # Arguments
    ///
    /// * `framework` - Target ML framework identifier (`"jax"`, `"torchtpu"`, `"tensorflow"`).
    /// * `hidden_dim` - Model hidden dimension (`d_model`).
    /// * `param_slot` - Parameter input argument slot index.
    /// * `optimizer_state_slot` - Optimizer momentum/variance input slot index.
    /// * `reason` - Detailed whole-step `(fwd + bwd + AllReduce + AdamW)` donation alias diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn whole_step_training_donation_error(
        framework: &'static str,
        hidden_dim: u32,
        param_slot: u32,
        optimizer_state_slot: u32,
        reason: String,
    ) -> Self {
        Self::from(Box::new(WholeStepTrainingDonationDetail {
            framework,
            hidden_dim,
            param_slot,
            optimizer_state_slot,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::SparseCoreHardwareDoorbellError`] with an outlined boxed payload.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Logical TPU device ordinal.
    /// * `subcore_id` - Physical `SparseCore` subcore index (`0..=3`).
    /// * `descriptor_version` - Hardware descriptor ring format version (`2` or `3`).
    /// * `queue_depth` - Active hardware descriptor queue depth at submission.
    /// * `spmem_bank_mask` - Active 8-bank `SPMEM` ping-pong bank bitmask.
    /// * `reason` - Detailed BAR0 `SC0..SC3` descriptor doorbell diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn sparse_core_hardware_doorbell_error(
        device_id: u32,
        subcore_id: u8,
        descriptor_version: u8,
        queue_depth: u32,
        spmem_bank_mask: u8,
        reason: String,
    ) -> Self {
        Self::from(Box::new(SparseCoreHardwareDoorbellDetail {
            device_id,
            subcore_id,
            descriptor_version,
            queue_depth,
            spmem_bank_mask,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::IronwoodMxBlockScaleError`] with an outlined boxed payload.
    ///
    /// # Arguments
    ///
    /// * `element_dtype` - Low-precision payload element dtype (`"f4e2m1fn"`, `"f8e4m3fn"`, `"f8e5m2"`).
    /// * `scale_dtype` - Shared block-exponent scale dtype (`"f8e8m0fnu"`).
    /// * `block_size` - Microscaling block granularity (`32` or `64`).
    /// * `contraction_k` - Contraction dimension `K` being partitioned into scale blocks.
    /// * `scale_shape` - Observed scale tensor dimensions.
    /// * `reason` - Detailed `TPU7x` (`Ironwood`) `FP4`/`MXFP8` block-scale validation diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn ironwood_mx_block_scale_error(
        element_dtype: &'static str,
        scale_dtype: &'static str,
        block_size: u16,
        contraction_k: usize,
        scale_shape: Vec<usize>,
        reason: String,
    ) -> Self {
        Self::from(Box::new(IronwoodMxBlockScaleDetail {
            element_dtype,
            scale_dtype,
            block_size,
            contraction_k,
            scale_shape,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::MultiSlicePtpClockSyncError`] with an outlined boxed payload.
    ///
    /// # Arguments
    ///
    /// * `slice_id` - Multi-host pod slice identifier.
    /// * `host_id` - Worker host ordinal within the pod slice.
    /// * `ptp_offset_ns` - Measured IEEE-1588 PTP host-to-OCS clock offset in nanoseconds.
    /// * `max_allowed_skew_ns` - Maximum tolerated cross-host `XSpace` skew budget in nanoseconds.
    /// * `ocs_epoch` - Optical Circuit Switch (`OCS`) global sync beacon epoch.
    /// * `reason` - Detailed cross-host PTP/OCS BAR0 `PMU` clock correlation diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn multi_slice_ptp_clock_sync_error(
        slice_id: u32,
        host_id: u32,
        ptp_offset_ns: i64,
        max_allowed_skew_ns: u64,
        ocs_epoch: u64,
        reason: String,
    ) -> Self {
        Self::from(Box::new(MultiSlicePtpClockSyncDetail {
            slice_id,
            host_id,
            ptp_offset_ns,
            max_allowed_skew_ns,
            ocs_epoch,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::PreUngatedSiliconLeaseError`] with an outlined boxed payload.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Logical TPU device ordinal.
    /// * `vfio_container_fd` - Inherited `VFIO` container or `/dev/accel*` lease file descriptor.
    /// * `lease_socket_path` - Unix-domain `SCM_RIGHTS` lease socket path.
    /// * `observed_hib_state` - Observed BAR0 HIB silicon security posture mnemonic.
    /// * `reason` - Detailed pre-ungated silicon lease handoff diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn pre_ungated_silicon_lease_error(
        device_id: u32,
        vfio_container_fd: i32,
        lease_socket_path: String,
        observed_hib_state: &'static str,
        reason: String,
    ) -> Self {
        Self::from(Box::new(PreUngatedSiliconLeaseDetail {
            device_id,
            vfio_container_fd,
            lease_socket_path,
            observed_hib_state,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::RdmaNicDmaBufRegistrationError`] with an outlined boxed payload.
    ///
    /// # Arguments
    ///
    /// * `nic_device_name` - `libibverbs` RDMA NIC device name.
    /// * `tpu_bdf` - Target TPU `PCIe` `domain:bus:device.function` address.
    /// * `dmabuf_fd` - Exported BAR2 `dma-buf` file descriptor.
    /// * `bar2_offset` - Byte offset inside the pinned BAR2 HBM aperture.
    /// * `length_bytes` - Requested memory-region registration byte length.
    /// * `reason` - Detailed `ibv_reg_dmabuf_mr` registration diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn rdma_nic_dmabuf_registration_error(
        nic_device_name: String,
        tpu_bdf: String,
        dmabuf_fd: i32,
        bar2_offset: u64,
        length_bytes: u64,
        reason: String,
    ) -> Self {
        Self::from(Box::new(RdmaNicDmaBufRegistrationDetail {
            nic_device_name,
            tpu_bdf,
            dmabuf_fd,
            bar2_offset,
            length_bytes,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::OrbaxOcdbtCheckpointFormatError`] with an outlined boxed payload.
    ///
    /// # Arguments
    ///
    /// * `manifest_path` - Path to the `Orbax` `manifest.ocdbt` or Zarr v3 directory.
    /// * `array_key` - Logical Zarr v3 / `Orbax` parameter array key.
    /// * `chunk_index` - Zero-based chunk ordinal within the sharded array grid.
    /// * `expected_bytes` - Expected uncompressed byte span of the tensor chunk.
    /// * `actual_bytes` - Actual available byte span in the backing OCDBT data file.
    /// * `reason` - Detailed `Orbax` OCDBT / Zarr v3 zero-copy P2P validation diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn orbax_ocdbt_checkpoint_format_error(
        manifest_path: String,
        array_key: String,
        chunk_index: u32,
        expected_bytes: u64,
        actual_bytes: u64,
        reason: String,
    ) -> Self {
        Self::from(Box::new(OrbaxOcdbtCheckpointFormatDetail {
            manifest_path,
            array_key,
            chunk_index,
            expected_bytes,
            actual_bytes,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::FusedBackwardAdamWTileError`] with an outlined boxed payload.
    ///
    /// # Arguments
    ///
    /// * `schedule_kind` - Active fused backward+optimizer schedule mnemonic.
    /// * `batch_m` - Token/batch contraction dimension `M`.
    /// * `hidden_k` - Input hidden contraction dimension `K`.
    /// * `hidden_n` - Output projection dimension `N`.
    /// * `master_dtype` - Master weight element precision (`"f32"` or `"bf16"`).
    /// * `reason` - Detailed streaming skinny-`M` or outer-product-into-`AdamW` fusion diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn fused_backward_adamw_tile_error(
        schedule_kind: &'static str,
        batch_m: usize,
        hidden_k: usize,
        hidden_n: usize,
        master_dtype: &'static str,
        reason: String,
    ) -> Self {
        Self::from(Box::new(FusedBackwardAdamWTileDetail {
            schedule_kind,
            batch_m,
            hidden_k,
            hidden_n,
            master_dtype,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::SparseCoreAsyncOverlapSyncError`] with an outlined boxed payload.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Logical TPU device ordinal.
    /// * `subcore_mask` - Participating `SC0..SC3` subcore bitmask.
    /// * `tc_ready_flag` - Hardware `SyncFlag` signaled by `TC0`/`TC1`.
    /// * `sc_done_flag` - Hardware `SyncFlag` signaled by `SC0..SC3`.
    /// * `table_rows` - Total vocabulary row count of the donated HBM embedding table.
    /// * `reason` - Detailed `SC0..SC3 <-> TC0/TC1` asynchronous semaphore overlap diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn sparse_core_async_overlap_sync_error(
        device_id: u32,
        subcore_mask: u8,
        tc_ready_flag: u16,
        sc_done_flag: u16,
        table_rows: u64,
        reason: String,
    ) -> Self {
        Self::from(Box::new(SparseCoreAsyncOverlapSyncDetail {
            device_id,
            subcore_mask,
            tc_ready_flag,
            sc_done_flag,
            table_rows,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::MultiHostPodCollectiveRendezvousError`] with an outlined boxed payload.
    ///
    /// # Arguments
    ///
    /// * `slice_sku` - Pod slice accelerator SKU (e.g. `"v4-16"`, `"v5p-64"`).
    /// * `host_id` - Zero-based worker host rank within the pod slice.
    /// * `host_count` - Total participating hosts in the pod slice.
    /// * `chip_count` - Total participating TPU chips across all hosts.
    /// * `collective_op` - Collective operation mnemonic.
    /// * `reason` - Detailed optical OCS / `MegaScale` DCN multi-host rendezvous diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn multi_host_pod_collective_rendezvous_error(
        slice_sku: String,
        host_id: u32,
        host_count: u32,
        chip_count: u32,
        collective_op: &'static str,
        reason: String,
    ) -> Self {
        Self::from(Box::new(MultiHostPodCollectiveRendezvousDetail {
            slice_sku,
            host_id,
            host_count,
            chip_count,
            collective_op,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::IronwoodHardwareSiliconParityError`] with an outlined boxed payload.
    ///
    /// # Arguments
    ///
    /// * `workload_name` - Differential benchmark workload identifier.
    /// * `mx_format` - OCP Microscaling format mnemonic.
    /// * `block_size` - Shared `E8M0` exponent block width (`32` or `64`).
    /// * `observed_max_diff` - Observed maximum absolute numerical difference.
    /// * `allowed_max_diff` - Maximum permitted numerical tolerance ceiling.
    /// * `reason` - Detailed physical `TPU7x` (`Ironwood`) VLIW / VPU parity diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn ironwood_hardware_silicon_parity_error(
        workload_name: String,
        mx_format: &'static str,
        block_size: u16,
        observed_max_diff: f64,
        allowed_max_diff: f64,
        reason: String,
    ) -> Self {
        Self::from(Box::new(IronwoodHardwareSiliconParityDetail {
            workload_name,
            mx_format,
            block_size,
            observed_max_diff_repr: format!("{observed_max_diff:.3e}"),
            allowed_max_diff_repr: format!("{allowed_max_diff:.3e}"),
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::MultiHostXSpaceMergeError`] with an outlined boxed payload.
    ///
    /// # Arguments
    ///
    /// * `pod_slice_id` - Multi-host pod slice identifier.
    /// * `participating_hosts` - Number of host `XSpace` protobuf traces being merged.
    /// * `worst_skew_ns` - Worst observed inter-host PTP/OCS clock skew in nanoseconds.
    /// * `budget_skew_ns` - Configured maximum allowed `XSpace` alignment skew budget in nanoseconds.
    /// * `reason` - Detailed distributed `tensorflow.profiler.XSpace` timeline merge diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn multi_host_xspace_merge_error(
        pod_slice_id: u32,
        participating_hosts: u32,
        worst_skew_ns: u64,
        budget_skew_ns: u64,
        reason: String,
    ) -> Self {
        Self::from(Box::new(MultiHostXSpaceMergeDetail {
            pod_slice_id,
            participating_hosts,
            worst_skew_ns,
            budget_skew_ns,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::VfioContainerAttachError`] with a boxed payload.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Physical TPU chip ordinal.
    /// * `iommu_group` - Linux `/dev/vfio/<group>` IOMMU group number (`-1` if container failed).
    /// * `pci_bdf` - `PCIe` BDF address string.
    /// * `handshake_step` - Failing VFIO attachment step name.
    /// * `os_errno` - Optional OS `errno`.
    /// * `reason` - Detailed attachment diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn vfio_container_attach_error(
        device_id: u32,
        iommu_group: i32,
        pci_bdf: String,
        handshake_step: String,
        os_errno: Option<i32>,
        reason: String,
    ) -> Self {
        Self::from(Box::new(VfioContainerAttachDetail {
            device_id,
            iommu_group,
            pci_bdf,
            handshake_step,
            os_errno,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::VfioRegionMapError`] with a boxed payload.
    /// Constructs a [`LibTpuError::VfioContainerAttachError`] with a boxed payload.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Physical TPU chip ordinal.
    /// * `region_index` - `VFIO_PCI_*_REGION_INDEX` (`0`, `2`, `4`, `7`).
    /// * `region_offset` - Region byte offset cookie.
    /// * `region_size` - Region byte length.
    /// * `os_errno` - Optional OS `errno`.
    /// * `reason` - Detailed region mapping diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn vfio_region_map_error(
        device_id: u32,
        region_index: u32,
        region_offset: u64,
        region_size: u64,
        os_errno: Option<i32>,
        reason: String,
    ) -> Self {
        Self::from(Box::new(VfioRegionMapDetail {
            device_id,
            region_index,
            region_offset,
            region_size,
            os_errno,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::PhysicalHibBringUpError`] with a boxed payload.
    /// Constructs a [`LibTpuError::VfioContainerAttachError`] with a boxed payload.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Physical TPU chip ordinal.
    /// * `generation` - Cloud TPU generation string.
    /// * `bringup_stage` - Failing HIB/PLL/clock-island/GCSR bring-up stage.
    /// * `csr_offset` - Physical BAR0/BAR2/GCSR byte offset.
    /// * `expected_mask` - Expected lock/ready bitmask.
    /// * `observed_csr` - Observed hardware CSR word.
    /// * `reason` - Detailed bring-up diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn physical_hib_bring_up_error(
        device_id: u32,
        generation: String,
        bringup_stage: String,
        csr_offset: u64,
        expected_mask: u64,
        observed_csr: u64,
        reason: String,
    ) -> Self {
        Self::from(Box::new(PhysicalHibBringUpDetail {
            device_id,
            generation,
            bringup_stage,
            csr_offset,
            expected_mask,
            observed_csr,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::PhysicalHbmDmaEngineError`] with a boxed payload.
    /// Constructs a [`LibTpuError::VfioContainerAttachError`] with a boxed payload.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Physical TPU chip ordinal.
    /// * `queue_index` - Hardware DMA queue index.
    /// * `direction` - Transfer direction (`"H2D"`, `"D2H"`, `"D2D"`).
    /// * `host_iova` - Host IOMMU IOVA address.
    /// * `physical_hbm_addr` - Physical on-package HBM address.
    /// * `dma_status_csr` - Observed hardware DMA status CSR word.
    /// * `reason` - Detailed DMA engine fault diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn physical_hbm_dma_engine_error(
        device_id: u32,
        queue_index: u32,
        direction: String,
        host_iova: u64,
        physical_hbm_addr: u64,
        dma_status_csr: u64,
        reason: String,
    ) -> Self {
        Self::from(Box::new(PhysicalHbmDmaEngineDetail {
            device_id,
            queue_index,
            direction,
            host_iova,
            physical_hbm_addr,
            dma_status_csr,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::DeepseaHardwareIsaEncodeError`] with a boxed payload.
    ///
    /// # Arguments
    ///
    /// * `isa_family` - `DeepSea` ISA family (`"jfc"`, `"pfc"`, `"vfc"`, `"glc"`, `"gfc"`).
    /// * `bundle_pc` - Zero-based bundle PC.
    /// * `slot_name` - Functional unit slot name.
    /// * `field_name` - Bitfield or proto field name.
    /// * `offending_value` - Out-of-range value or bank index.
    /// * `reason` - Detailed encoding failure diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn deepsea_hardware_isa_encode_error(
        isa_family: String,
        bundle_pc: u64,
        slot_name: String,
        field_name: String,
        offending_value: u64,
        reason: String,
    ) -> Self {
        Self::from(Box::new(DeepseaHardwareIsaEncodeDetail {
            isa_family,
            bundle_pc,
            slot_name,
            field_name,
            offending_value,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::ExecutableRelocationSegmentError`] with a boxed payload.
    ///
    /// # Arguments
    ///
    /// * `segment_kind` - Segment type (`"CODE"`, `"DATA"`, `"NOBITS"`, `"ABI"`).
    /// * `observed_base_abi` - Observed `base_abi_version`.
    /// * `hbm_offset` - Target HBM or memory segment offset.
    /// * `segment_bytes` - Segment byte length.
    /// * `reason` - Detailed relocation or ABI diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn executable_relocation_segment_error(
        segment_kind: String,
        observed_base_abi: u32,
        hbm_offset: u64,
        segment_bytes: u64,
        reason: String,
    ) -> Self {
        Self::from(Box::new(ExecutableRelocationSegmentDetail {
            segment_kind,
            observed_base_abi,
            hbm_offset,
            segment_bytes,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::HardwareAsicTrapError`] with a boxed payload.
    /// Constructs a [`LibTpuError::VfioContainerAttachError`] with a boxed payload.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Physical TPU chip ordinal.
    /// * `core_label` - Faulting hardware core label (`"TC0"`, `"TC1"`, `"SC0"`, `"HBM_ECC"`).
    /// * `faulting_pc` - Faulting hardware `PC` CSR value.
    /// * `error_data_csr` - Raw hardware error CSR value.
    /// * `hlo_op_name` - Originating HLO/`StableHLO` op name from `CompilerMetadata`.
    /// * `reason` - Detailed hardware trap diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn hardware_asic_trap_error(
        device_id: u32,
        core_label: String,
        faulting_pc: u64,
        error_data_csr: u64,
        hlo_op_name: String,
        reason: String,
    ) -> Self {
        Self::from(Box::new(HardwareAsicTrapDetail {
            device_id,
            core_label,
            faulting_pc,
            error_data_csr,
            hlo_op_name,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::PhysicalIciFabricError`] with a boxed payload.
    ///
    /// # Arguments
    ///
    /// * `chip_id` - Local physical global chip ID.
    /// * `port_id` - Physical ICI torus port index (`0..6`).
    /// * `peer_chip_id` - Target remote physical chip ID.
    /// * `pcs_status_csr` - Observed optical `SerDes` PCS/PMA status CSR.
    /// * `uncorrectable_fec_errors` - Uncorrectable CRC/FEC error counter.
    /// * `reason` - Detailed optical ICI link or remote `SyncFlag` RDMA diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn physical_ici_fabric_error(
        chip_id: u32,
        port_id: u32,
        peer_chip_id: u32,
        pcs_status_csr: u64,
        uncorrectable_fec_errors: u64,
        reason: String,
    ) -> Self {
        Self::from(Box::new(PhysicalIciFabricDetail {
            chip_id,
            port_id,
            peer_chip_id,
            pcs_status_csr,
            uncorrectable_fec_errors,
            reason,
        }))
    }
}
