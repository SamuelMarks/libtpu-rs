//! Outlined `#[cold]` constructors and diagnostic payload / `SiliconErrorEnvelopeProto` wire
//! encoders for post-`v0.0.54` [`LibTpuError`] variants.

use super::{
    AuthenticatedHibMicrocodeGraduationDetail, BareMetalPcieSwitchP2pDetail,
    DeviceResidentWholeStepScheduleDetail, ErrorPayload, HierarchicalMultiRackOcsRoutingDetail,
    HostSimdPermissionActivationDetail, IndexedSparseCoreSgDmaDetail,
    IronwoodPhysicalSiliconBringUpDetail, LibTpuError, MultiRackPtpXSpaceMergeDetail,
    PipelinedLargeCollectiveChunkDetail, ZeroCopyDonatedHostAliasDetail,
};

impl LibTpuError {
    /// Constructs [`LibTpuError::AuthenticatedHibMicrocodeGraduationError`] in an outlined cold frame.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Physical TPU chip ordinal.
    /// * `generation` - Cloud TPU generation short name.
    /// * `observed_security_state` - Observed HIB security state mnemonic.
    /// * `pxc_clock_csr` - Raw BAR0 `PXC_CSRS` clock-island status word.
    /// * `reason` - Detailed failure diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn authenticated_hib_microcode_graduation_error(
        device_id: u32,
        generation: &'static str,
        observed_security_state: &'static str,
        pxc_clock_csr: u64,
        reason: String,
    ) -> Self {
        Self::AuthenticatedHibMicrocodeGraduationError(Box::new(
            AuthenticatedHibMicrocodeGraduationDetail {
                device_id,
                generation,
                observed_security_state,
                pxc_clock_csr,
                reason,
            },
        ))
    }

    /// Constructs [`LibTpuError::HostSimdPermissionActivationError`] in an outlined cold frame.
    ///
    /// # Arguments
    ///
    /// * `requested_isa` - Requested host SIMD ISA mnemonic.
    /// * `xcr0_mask` - Observed CPU `XCR0` bitmask.
    /// * `arch_prctl_code` - Linux `arch_prctl` request code.
    /// * `os_errno` - Raw OS `errno` value.
    /// * `reason` - Detailed failure diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn host_simd_permission_activation_error(
        requested_isa: &'static str,
        xcr0_mask: u64,
        arch_prctl_code: i32,
        os_errno: i32,
        reason: String,
    ) -> Self {
        Self::HostSimdPermissionActivationError(Box::new(HostSimdPermissionActivationDetail {
            requested_isa,
            xcr0_mask,
            arch_prctl_code,
            os_errno,
            reason,
        }))
    }

    /// Constructs [`LibTpuError::BareMetalPcieSwitchP2pError`] in an outlined cold frame.
    ///
    /// # Arguments
    ///
    /// * `peer_bdf` - Peer `NVMe`/NIC `PCIe` BDF string.
    /// * `tpu_bdf` - Target TPU `PCIe` BDF string.
    /// * `upstream_bridge_bdf` - Common upstream `PCIe` bridge BDF string.
    /// * `acs_ctrl_bits` - Observed `PCIe` `PCI_ACS_CTRL` bits.
    /// * `link_gen` - Negotiated `PCIe` generation (`4` or `5`).
    /// * `link_width` - Negotiated `PCIe` lane width (`16`).
    /// * `reason` - Detailed failure diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn bare_metal_pcie_switch_p2p_error(
        peer_bdf: String,
        tpu_bdf: String,
        upstream_bridge_bdf: String,
        acs_ctrl_bits: u16,
        link_gen: u8,
        link_width: u8,
        reason: String,
    ) -> Self {
        Self::BareMetalPcieSwitchP2pError(Box::new(BareMetalPcieSwitchP2pDetail {
            peer_bdf,
            tpu_bdf,
            upstream_bridge_bdf,
            acs_ctrl_bits,
            link_gen,
            link_width,
            reason,
        }))
    }

    /// Constructs [`LibTpuError::DeviceResidentWholeStepScheduleError`] in an outlined cold frame.
    ///
    /// # Arguments
    ///
    /// * `framework` - Originating ML framework mnemonic.
    /// * `hidden_dim` - Transformer hidden dimension `H`.
    /// * `num_layers` - Number of stacked Transformer layers.
    /// * `required_hbm_bytes` - Required physical HBM bytes.
    /// * `available_hbm_bytes` - Available physical HBM bytes.
    /// * `reason` - Detailed failure diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn device_resident_whole_step_schedule_error(
        framework: &'static str,
        hidden_dim: usize,
        num_layers: usize,
        required_hbm_bytes: u64,
        available_hbm_bytes: u64,
        reason: String,
    ) -> Self {
        Self::DeviceResidentWholeStepScheduleError(Box::new(
            DeviceResidentWholeStepScheduleDetail {
                framework,
                hidden_dim,
                num_layers,
                required_hbm_bytes,
                available_hbm_bytes,
                reason,
            },
        ))
    }

    /// Constructs [`LibTpuError::IndexedSparseCoreSgDmaError`] in an outlined cold frame.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Physical TPU chip ordinal.
    /// * `table_rows` - Total vocabulary row count.
    /// * `embedding_dim` - Feature width per row.
    /// * `active_unique_rows` - Count of deduplicated dirty rows in batch.
    /// * `max_sg_entries` - Scatter-gather descriptor ring capacity.
    /// * `reason` - Detailed failure diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn indexed_sparse_core_sg_dma_error(
        device_id: u32,
        table_rows: u64,
        embedding_dim: u32,
        active_unique_rows: u32,
        max_sg_entries: u32,
        reason: String,
    ) -> Self {
        Self::IndexedSparseCoreSgDmaError(Box::new(IndexedSparseCoreSgDmaDetail {
            device_id,
            table_rows,
            embedding_dim,
            active_unique_rows,
            max_sg_entries,
            reason,
        }))
    }

    /// Constructs [`LibTpuError::HierarchicalMultiRackOcsRoutingError`] in an outlined cold frame.
    ///
    /// # Arguments
    ///
    /// * `slice_sku` - Multi-rack pod slice SKU.
    /// * `rack_count` - Participating physical rack count.
    /// * `host_count` - Participating worker host count.
    /// * `chip_count` - Total participating TPU chip count.
    /// * `ocs_circuit_epoch` - Active optical OCS circuit epoch.
    /// * `reason` - Detailed failure diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn hierarchical_multi_rack_ocs_routing_error(
        slice_sku: String,
        rack_count: u32,
        host_count: u32,
        chip_count: u32,
        ocs_circuit_epoch: u64,
        reason: String,
    ) -> Self {
        Self::HierarchicalMultiRackOcsRoutingError(Box::new(
            HierarchicalMultiRackOcsRoutingDetail {
                slice_sku,
                rack_count,
                host_count,
                chip_count,
                ocs_circuit_epoch,
                reason,
            },
        ))
    }

    /// Constructs [`LibTpuError::PipelinedLargeCollectiveChunkError`] in an outlined cold frame.
    ///
    /// # Arguments
    ///
    /// * `collective_op` - Collective operation mnemonic.
    /// * `payload_bytes` - Total collective payload size in bytes.
    /// * `chunk_bytes` - Optical ring chunk size in bytes.
    /// * `ring_stages` - Number of pipeline ring stages.
    /// * `reason` - Detailed failure diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn pipelined_large_collective_chunk_error(
        collective_op: &'static str,
        payload_bytes: u64,
        chunk_bytes: u64,
        ring_stages: u32,
        reason: String,
    ) -> Self {
        Self::PipelinedLargeCollectiveChunkError(Box::new(PipelinedLargeCollectiveChunkDetail {
            collective_op,
            payload_bytes,
            chunk_bytes,
            ring_stages,
            reason,
        }))
    }

    /// Constructs [`LibTpuError::IronwoodPhysicalSiliconBringUpError`] in an outlined cold frame.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Physical `TPU7x` chip ordinal.
    /// * `pcie_device_id` - Observed `PCIe` device ID (`0x0076`).
    /// * `mx_format` - OCP MX format mnemonic.
    /// * `block_size` - Shared `E8M0` block width (`32` or `64`).
    /// * `gfc_iwc_status_csr` - Observed `gfc`/`iwc` status CSR word.
    /// * `reason` - Detailed failure diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn ironwood_physical_silicon_bring_up_error(
        device_id: u32,
        pcie_device_id: u16,
        mx_format: &'static str,
        block_size: u16,
        gfc_iwc_status_csr: u64,
        reason: String,
    ) -> Self {
        Self::IronwoodPhysicalSiliconBringUpError(Box::new(IronwoodPhysicalSiliconBringUpDetail {
            device_id,
            pcie_device_id,
            mx_format,
            block_size,
            gfc_iwc_status_csr,
            reason,
        }))
    }

    /// Constructs [`LibTpuError::MultiRackPtpXSpaceMergeError`] in an outlined cold frame.
    ///
    /// # Arguments
    ///
    /// * `rack_count` - Participating rack count.
    /// * `host_count` - Participating host count.
    /// * `observed_ptp_skew_ns` - Observed cross-rack PTP/OCS skew in nanoseconds.
    /// * `max_skew_budget_ns` - Maximum allowed skew budget in nanoseconds.
    /// * `reason` - Detailed failure diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn multi_rack_ptp_xspace_merge_error(
        rack_count: u32,
        host_count: u32,
        observed_ptp_skew_ns: u64,
        max_skew_budget_ns: u64,
        reason: String,
    ) -> Self {
        Self::MultiRackPtpXSpaceMergeError(Box::new(MultiRackPtpXSpaceMergeDetail {
            rack_count,
            host_count,
            observed_ptp_skew_ns,
            max_skew_budget_ns,
            reason,
        }))
    }

    /// Constructs [`LibTpuError::ZeroCopyDonatedHostAliasError`] in an outlined cold frame.
    ///
    /// # Arguments
    ///
    /// * `host_ptr_addr` - Raw host pointer address.
    /// * `required_alignment` - Required byte alignment.
    /// * `byte_len` - Buffer byte length.
    /// * `donation_semantics` - Host donation semantics label.
    /// * `reason` - Detailed failure diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn zero_copy_donated_host_alias_error(
        host_ptr_addr: usize,
        required_alignment: usize,
        byte_len: usize,
        donation_semantics: &'static str,
        reason: String,
    ) -> Self {
        Self::ZeroCopyDonatedHostAliasError(Box::new(ZeroCopyDonatedHostAliasDetail {
            host_ptr_addr,
            required_alignment,
            byte_len,
            donation_semantics,
            reason,
        }))
    }

    /// Appends structured `PJRT_Error_ForEachPayload` entries for post-`v0.0.54` variants.
    ///
    /// # Arguments
    ///
    /// * `out` - Destination [`ErrorPayload`] vector.
    #[cold]
    #[inline(never)]
    pub(super) fn append_post_v054_payload(&self, out: &mut Vec<ErrorPayload>) {
        let (key, body) = match self {
            Self::AuthenticatedHibMicrocodeGraduationError(d) => (
                "type.googleapis.com/xla.TpuAuthenticatedHibGraduationPayload",
                format!(
                    "device={},gen={},state={},pxc={:#x},reason={}",
                    d.device_id, d.generation, d.observed_security_state, d.pxc_clock_csr, d.reason
                ),
            ),
            Self::HostSimdPermissionActivationError(d) => (
                "type.googleapis.com/xla.TpuHostSimdPermissionPayload",
                format!(
                    "isa={},xcr0={:#x},prctl={:#x},errno={},reason={}",
                    d.requested_isa, d.xcr0_mask, d.arch_prctl_code, d.os_errno, d.reason
                ),
            ),
            Self::BareMetalPcieSwitchP2pError(d) => (
                "type.googleapis.com/xla.TpuBareMetalPcieSwitchP2pPayload",
                format!(
                    "peer={},tpu={},bridge={},acs={:#06x},gen={},width={},reason={}",
                    d.peer_bdf,
                    d.tpu_bdf,
                    d.upstream_bridge_bdf,
                    d.acs_ctrl_bits,
                    d.link_gen,
                    d.link_width,
                    d.reason
                ),
            ),
            Self::DeviceResidentWholeStepScheduleError(d) => (
                "type.googleapis.com/xla.TpuDeviceResidentWholeStepPayload",
                format!(
                    "fw={},hidden={},layers={},req={},avail={},reason={}",
                    d.framework,
                    d.hidden_dim,
                    d.num_layers,
                    d.required_hbm_bytes,
                    d.available_hbm_bytes,
                    d.reason
                ),
            ),
            Self::IndexedSparseCoreSgDmaError(d) => (
                "type.googleapis.com/xla.TpuIndexedSparseCoreSgDmaPayload",
                format!(
                    "device={},rows={},dim={},active={},max_sg={},reason={}",
                    d.device_id,
                    d.table_rows,
                    d.embedding_dim,
                    d.active_unique_rows,
                    d.max_sg_entries,
                    d.reason
                ),
            ),
            Self::HierarchicalMultiRackOcsRoutingError(d) => (
                "type.googleapis.com/xla.TpuHierarchicalMultiRackOcsPayload",
                format!(
                    "sku={},racks={},hosts={},chips={},epoch={},reason={}",
                    d.slice_sku,
                    d.rack_count,
                    d.host_count,
                    d.chip_count,
                    d.ocs_circuit_epoch,
                    d.reason
                ),
            ),
            Self::PipelinedLargeCollectiveChunkError(d) => (
                "type.googleapis.com/xla.TpuPipelinedCollectiveChunkPayload",
                format!(
                    "op={},payload={},chunk={},stages={},reason={}",
                    d.collective_op, d.payload_bytes, d.chunk_bytes, d.ring_stages, d.reason
                ),
            ),
            Self::IronwoodPhysicalSiliconBringUpError(d) => (
                "type.googleapis.com/xla.TpuIronwoodSiliconBringUpPayload",
                format!(
                    "device={},pcie={:#06x},mx={},block={},csr={:#x},reason={}",
                    d.device_id,
                    d.pcie_device_id,
                    d.mx_format,
                    d.block_size,
                    d.gfc_iwc_status_csr,
                    d.reason
                ),
            ),
            Self::MultiRackPtpXSpaceMergeError(d) => (
                "type.googleapis.com/xla.TpuMultiRackPtpXSpacePayload",
                format!(
                    "racks={},hosts={},skew_ns={},budget_ns={},reason={}",
                    d.rack_count,
                    d.host_count,
                    d.observed_ptp_skew_ns,
                    d.max_skew_budget_ns,
                    d.reason
                ),
            ),
            Self::ZeroCopyDonatedHostAliasError(d) => (
                "type.googleapis.com/xla.TpuZeroCopyDonatedHostAliasPayload",
                format!(
                    "ptr={:#x},align={},len={},sem={},reason={}",
                    d.host_ptr_addr,
                    d.required_alignment,
                    d.byte_len,
                    d.donation_semantics,
                    d.reason
                ),
            ),
            _ => return self.append_web_wgsl_payload(out),
        };
        out.push(ErrorPayload::new(String::from(key), body.into_bytes()));
    }

    /// Encodes post-`v0.0.54` variants into `SiliconErrorEnvelopeProto` `proto3` wire bytes.
    #[cold]
    #[inline(never)]
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub(super) fn encode_post_v054_silicon_envelope_wire_bytes(&self) -> Option<Vec<u8>> {
        let pjrt_code = self.error_code().as_raw();
        let variant_tag: &str;
        let mut device_or_chip_id: u32 = 0;
        let mut fd_or_group: i32 = 0;
        let mut region_or_port: u32 = 0;
        let mut primary_addr: u64 = 0;
        let mut secondary_addr: u64 = 0;
        let mut expected_or_mask: u64 = 0;
        let mut observed_or_csr: u64 = 0;
        let mut subsystem = "";
        let mut context_label = "";
        let mut hlo_op_name = "";
        let reason: &str;
        let mut os_errno: Option<i32> = None;

        match self {
            Self::AuthenticatedHibMicrocodeGraduationError(d) => {
                variant_tag = "AuthenticatedHibMicrocodeGraduationError";
                device_or_chip_id = d.device_id;
                observed_or_csr = d.pxc_clock_csr;
                subsystem = d.generation;
                context_label = d.observed_security_state;
                reason = &d.reason;
            }
            Self::HostSimdPermissionActivationError(d) => {
                variant_tag = "HostSimdPermissionActivationError";
                fd_or_group = d.arch_prctl_code;
                observed_or_csr = d.xcr0_mask;
                subsystem = d.requested_isa;
                os_errno = Some(d.os_errno);
                reason = &d.reason;
            }
            Self::BareMetalPcieSwitchP2pError(d) => {
                variant_tag = "BareMetalPcieSwitchP2pError";
                region_or_port = u32::from(d.acs_ctrl_bits);
                primary_addr = u64::from(d.link_gen);
                secondary_addr = u64::from(d.link_width);
                subsystem = &d.peer_bdf;
                context_label = &d.tpu_bdf;
                hlo_op_name = &d.upstream_bridge_bdf;
                reason = &d.reason;
            }
            Self::DeviceResidentWholeStepScheduleError(d) => {
                variant_tag = "DeviceResidentWholeStepScheduleError";
                primary_addr = d.hidden_dim as u64;
                secondary_addr = d.num_layers as u64;
                expected_or_mask = d.available_hbm_bytes;
                observed_or_csr = d.required_hbm_bytes;
                subsystem = d.framework;
                reason = &d.reason;
            }
            Self::IndexedSparseCoreSgDmaError(d) => {
                variant_tag = "IndexedSparseCoreSgDmaError";
                device_or_chip_id = d.device_id;
                region_or_port = d.embedding_dim;
                primary_addr = d.table_rows;
                secondary_addr = u64::from(d.active_unique_rows);
                expected_or_mask = u64::from(d.max_sg_entries);
                reason = &d.reason;
            }
            Self::HierarchicalMultiRackOcsRoutingError(d) => {
                variant_tag = "HierarchicalMultiRackOcsRoutingError";
                device_or_chip_id = d.rack_count;
                region_or_port = d.host_count;
                primary_addr = u64::from(d.chip_count);
                observed_or_csr = d.ocs_circuit_epoch;
                subsystem = &d.slice_sku;
                reason = &d.reason;
            }
            Self::PipelinedLargeCollectiveChunkError(d) => {
                variant_tag = "PipelinedLargeCollectiveChunkError";
                region_or_port = d.ring_stages;
                primary_addr = d.payload_bytes;
                secondary_addr = d.chunk_bytes;
                subsystem = d.collective_op;
                reason = &d.reason;
            }
            Self::IronwoodPhysicalSiliconBringUpError(d) => {
                variant_tag = "IronwoodPhysicalSiliconBringUpError";
                device_or_chip_id = d.device_id;
                region_or_port = u32::from(d.pcie_device_id);
                primary_addr = u64::from(d.block_size);
                observed_or_csr = d.gfc_iwc_status_csr;
                subsystem = d.mx_format;
                reason = &d.reason;
            }
            Self::MultiRackPtpXSpaceMergeError(d) => {
                variant_tag = "MultiRackPtpXSpaceMergeError";
                device_or_chip_id = d.rack_count;
                region_or_port = d.host_count;
                observed_or_csr = d.observed_ptp_skew_ns;
                expected_or_mask = d.max_skew_budget_ns;
                reason = &d.reason;
            }
            Self::ZeroCopyDonatedHostAliasError(d) => {
                variant_tag = "ZeroCopyDonatedHostAliasError";
                primary_addr = d.host_ptr_addr as u64;
                secondary_addr = d.required_alignment as u64;
                expected_or_mask = d.byte_len as u64;
                subsystem = d.donation_semantics;
                reason = &d.reason;
            }
            _ => return self.encode_web_wgsl_envelope_wire_bytes(),
        }

        let mut buf = Vec::with_capacity(128);
        prost::encoding::string::encode(1, &String::from(variant_tag), &mut buf);
        prost::encoding::int32::encode(2, &pjrt_code, &mut buf);
        if device_or_chip_id != 0 {
            prost::encoding::uint32::encode(3, &device_or_chip_id, &mut buf);
        }
        if fd_or_group != 0 {
            prost::encoding::int32::encode(4, &fd_or_group, &mut buf);
        }
        if region_or_port != 0 {
            prost::encoding::uint32::encode(5, &region_or_port, &mut buf);
        }
        if primary_addr != 0 {
            prost::encoding::uint64::encode(6, &primary_addr, &mut buf);
        }
        if secondary_addr != 0 {
            prost::encoding::uint64::encode(7, &secondary_addr, &mut buf);
        }
        if expected_or_mask != 0 {
            prost::encoding::uint64::encode(8, &expected_or_mask, &mut buf);
        }
        if observed_or_csr != 0 {
            prost::encoding::uint64::encode(9, &observed_or_csr, &mut buf);
        }
        if !subsystem.is_empty() {
            prost::encoding::string::encode(10, &String::from(subsystem), &mut buf);
        }
        if !context_label.is_empty() {
            prost::encoding::string::encode(11, &String::from(context_label), &mut buf);
        }
        if !hlo_op_name.is_empty() {
            prost::encoding::string::encode(12, &String::from(hlo_op_name), &mut buf);
        }
        if !reason.is_empty() {
            prost::encoding::string::encode(13, &String::from(reason), &mut buf);
        }
        if let Some(errno_val) = os_errno {
            if errno_val != 0 {
                prost::encoding::int32::encode(14, &errno_val, &mut buf);
            }
            prost::encoding::bool::encode(15, &true, &mut buf);
        }
        Some(buf)
    }
}
