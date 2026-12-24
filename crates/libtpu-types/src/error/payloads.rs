//! Structured `PJRT_Error_ForEachPayload` diagnostic key-value serialization for [`LibTpuError`].

use super::{ErrorPayload, LibTpuError};

impl LibTpuError {
    /// Returns structured diagnostic [`ErrorPayload`] entries for `PJRT_Error_ForEachPayload`.
    #[cold]
    #[inline(never)]
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn payloads(&self) -> Vec<ErrorPayload> {
        let mut out = vec![
            ErrorPayload::new(
                String::from("type.googleapis.com/xla.TpuErrorPayload"),
                self.to_string().into_bytes(),
            ),
            ErrorPayload::new(
                String::from("type.googleapis.com/xla.StatusCode"),
                self.error_code().to_string().into_bytes(),
            ),
        ];
        match self {
            Self::MegascaleBarrierTimeout {
                slice_id,
                barrier_id,
            } => {
                out.push(ErrorPayload::new(
                    String::from(
                        "type.googleapis.com/xla.megascale.runtime.external.MegaScaleRuntimeError",
                    ),
                    format!("slice_id={slice_id},barrier_id={barrier_id}").into_bytes(),
                ));
            }
            Self::CollectiveError {
                communicator_id,
                op_name,
                reason,
            } => {
                out.push(ErrorPayload::new(
                    String::from(
                        "type.googleapis.com/xla.megascale.runtime.external.MegaScaleRuntimeError",
                    ),
                    format!("communicator_id={communicator_id},op={op_name},reason={reason}")
                        .into_bytes(),
                ));
            }
            Self::CompilationFailed { reason }
            | Self::HloParseError { reason, .. }
            | Self::StableHloParseError { reason } => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/tensorflow.tpu.CompilationResultProto"),
                    reason.as_bytes().to_vec(),
                ));
            }
            Self::PhaseCompilationFailed { phase_name, reason } => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/tensorflow.tpu.CompilationResultProto"),
                    format!("phase={phase_name}:{reason}").into_bytes(),
                ));
            }
            Self::HloVerificationError {
                instruction_name,
                reason,
            } => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/tensorflow.tpu.CompilationResultProto"),
                    format!("instruction={instruction_name}:{reason}").into_bytes(),
                ));
            }
            Self::HardwareFault {
                device_id,
                status_csr,
                fault_description,
            } => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuHardwareFaultPayload"),
                    format!("device={device_id},csr={status_csr:#x},fault={fault_description}")
                        .into_bytes(),
                ));
            }
            Self::DmaAlignmentError {
                address,
                required_alignment,
            } => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuDmaErrorPayload"),
                    format!("address={address:#x},align={required_alignment}").into_bytes(),
                ));
            }
            Self::ProtoSchemaDriftError {
                message_type,
                field_name,
                reason,
            } => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.ProtoSchemaDriftPayload"),
                    format!("message={message_type},field={field_name},reason={reason}")
                        .into_bytes(),
                ));
            }
            Self::HibSequencerHandshakeFailed {
                device_id,
                generation,
                hib_status_csr,
                pll_lock_csr,
                reason,
            } => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuHardwareSequencerPayload"),
                    format!(
                        "device={device_id},gen={generation},hib={hib_status_csr:#x},pll={pll_lock_csr:#x},reason={reason}"
                    )
                    .into_bytes(),
                ));
            }
            Self::ClockIslandUngateTimeout {
                device_id,
                island_mask,
                observed_mask,
                timeout_ms,
            } => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuHardwareSequencerPayload"),
                    format!(
                        "device={device_id},expected={island_mask:#x},observed={observed_mask:#x},timeout_ms={timeout_ms}"
                    )
                    .into_bytes(),
                ));
            }
            Self::DmaRingSubmissionError {
                device_id,
                queue_index,
                head,
                tail,
                reason,
            } => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuDmaErrorPayload"),
                    format!(
                        "device={device_id},queue={queue_index},head={head},tail={tail},reason={reason}"
                    )
                    .into_bytes(),
                ));
            }
            Self::PatternFusionError {
                pass_name,
                computation_name,
                reason,
            } => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/tensorflow.tpu.CompilationResultProto"),
                    format!("pass={pass_name},comp={computation_name}:{reason}").into_bytes(),
                ));
            }
            Self::SimdKernelShapeMismatch {
                kernel_name,
                expected_bytes,
                actual_bytes,
            } => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuSimdKernelPayload"),
                    format!(
                        "kernel={kernel_name},expected_bytes={expected_bytes},actual_bytes={actual_bytes}"
                    )
                    .into_bytes(),
                ));
            }
            Self::IciOpticalLinkError {
                chip_id,
                port_index,
                link_status_csr,
                reason,
            } => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuIciLinkPayload"),
                    format!(
                        "chip={chip_id},port={port_index},csr={link_status_csr:#x},reason={reason}"
                    )
                    .into_bytes(),
                ));
            }
            Self::SparseCoreDispatchFailed {
                device_id,
                subcore_id,
                status_csr,
                reason,
            } => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuHardwareFaultPayload"),
                    format!(
                        "device={device_id},subcore={subcore_id},csr={status_csr:#x},reason={reason}"
                    )
                    .into_bytes(),
                ));
            }
            Self::AutotuneFailure {
                program_name,
                candidate_count,
                reason,
            } => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/tensorflow.tpu.CompilationResultProto"),
                    format!("autotune={program_name},candidates={candidate_count}:{reason}")
                        .into_bytes(),
                ));
            }
            Self::ExternalPjrtProxyLoadFailed(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.PjrtExternalProxyPayload"),
                    format!(
                        "library={},symbol={},reason={}",
                        detail.library_path, detail.symbol_name, detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::AbiVersionMismatch(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.PjrtAbiVersionPayload"),
                    format!(
                        "component={},expected={},observed={},reason={}",
                        detail.component,
                        detail.expected_version,
                        detail.observed_version,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::MegascaleDigestDecodeError {
                callback_id,
                reason,
            } => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/libtpu.sdk.debug.MegascaleErrorDigestEvent"),
                    format!("callback_id={callback_id},reason={reason}").into_bytes(),
                ));
            }
            Self::StepwatchConfigError { field, reason } => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.tools.stepwatch.StepwatchConfig"),
                    format!("field={field},reason={reason}").into_bytes(),
                ));
            }
            Self::FrameworkInteropError {
                framework,
                operation,
                reason,
            } => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.FrameworkInteropPayload"),
                    format!("framework={framework},op={operation},reason={reason}").into_bytes(),
                ));
            }
            Self::FirmwareTraceReplayMismatch(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuHardwareSequencerPayload"),
                    format!(
                        "device={},gen={},step={},mmio={:#x},expected={:#x},observed={:#x},reason={}",
                        detail.device_id,
                        detail.generation,
                        detail.step_index,
                        detail.mmio_offset,
                        detail.expected_mask,
                        detail.observed_value,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::OpticalSerdesTrainingTimeout(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuIciLinkPayload"),
                    format!(
                        "chip={},port={},pcs_csr={:#x},fec_uncorrectable={},timeout_ms={}",
                        detail.chip_id,
                        detail.port_id,
                        detail.pcs_status_csr,
                        detail.fec_uncorrectable_count,
                        detail.timeout_ms
                    )
                    .into_bytes(),
                ));
            }
            Self::BufferDonationAliasConflict(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.PjrtBufferDonationPayload"),
                    format!(
                        "executable={},param={},output={},reason={}",
                        detail.executable_name,
                        detail.input_parameter_index,
                        detail.output_index,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::FlashAttentionTilingError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/tensorflow.tpu.CompilationResultProto"),
                    format!(
                        "flash_attention={},q_heads={},kv_heads={},head_dim={},reason={}",
                        detail.computation_name,
                        detail.num_q_heads,
                        detail.num_kv_heads,
                        detail.head_dim,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::NumaWorkerTopologyError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuHostTopologyPayload"),
                    format!(
                        "numa_node={},requested_workers={},cpulist={},reason={}",
                        detail.numa_node,
                        detail.requested_workers,
                        detail.cpulist_raw,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::EmbeddingScatterBoundsError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuSparseCoreScatterPayload"),
                    format!(
                        "table_rows={},feature_width={},index={},reason={}",
                        detail.table_rows,
                        detail.feature_width,
                        detail.offending_index,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::PostFlrMicrocodeHandshakeFailed(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuHardwareSequencerPayload"),
                    format!(
                        "device={},gen={},flr={},hib_fw={:#x},pxc_gate={:#x},digest={},reason={}",
                        detail.device_id,
                        detail.generation,
                        detail.flr_state,
                        detail.hib_fw_status_csr,
                        detail.pxc_clock_gate_csr,
                        detail.expected_digest_hex,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::HugepageH2dStagingError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuDmaErrorPayload"),
                    format!(
                        "device={},bytes={},channels={},align={},errno={:?},reason={}",
                        detail.device_id,
                        detail.requested_bytes,
                        detail.channel_count,
                        detail.alignment_bytes,
                        detail.os_errno,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::IciHardwareRingCollectiveError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuIciLinkPayload"),
                    format!(
                        "collective={},epoch={},local_chip={},peer_chip={},sflag={},dma_csr={:#x},reason={}",
                        detail.collective_kind,
                        detail.ring_epoch,
                        detail.local_chip_id,
                        detail.peer_chip_id,
                        detail.sync_flag_index,
                        detail.dma_status_csr,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::SparseCoreCooDmaQueueError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuSparseCoreScatterPayload"),
                    format!(
                        "device={},subcore={},rows={},nnz={},spmem_req={},spmem_cap={},reason={}",
                        detail.device_id,
                        detail.subcore_id,
                        detail.table_rows,
                        detail.batch_nnz,
                        detail.spmem_required_bytes,
                        detail.spmem_capacity_bytes,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::MegatronTpFusionError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/tensorflow.tpu.CompilationResultProto"),
                    format!(
                        "megatron_tp={},degree={},hidden={},ffn={},reason={}",
                        detail.computation_name,
                        detail.shard_degree,
                        detail.hidden_size,
                        detail.intermediate_size,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::SymbolExportManifestError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.PjrtAbiVersionPayload"),
                    format!(
                        "artifact={},unexpected={},missing={:?},reason={}",
                        detail.artifact_path,
                        detail.unexpected_symbol_count,
                        detail.missing_required_symbol,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::VfioBar2P2pPinningError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuDmaErrorPayload"),
                    format!(
                        "device={},group={},numa={},iova={:#x},bytes={},errno={:?},reason={}",
                        detail.device_id,
                        detail.iommu_group,
                        detail.numa_node,
                        detail.bar2_iova,
                        detail.length_bytes,
                        detail.os_errno,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::MicrocodeFirmwareDiscoveryError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuHardwareSequencerPayload"),
                    format!(
                        "device={},gen={},hib={:#x},paths={:?},reason={}",
                        detail.device_id,
                        detail.generation,
                        detail.hib_status_csr,
                        detail.searched_paths,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::AutodiffBackwardFusionError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/tensorflow.tpu.CompilationResultProto"),
                    format!(
                        "pass={},comp={},hidden={},seq={},reason={}",
                        detail.pass_name,
                        detail.computation_name,
                        detail.hidden_dim,
                        detail.sequence_len,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::SparseCoreSiliconQueueTimeout(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuSparseCoreScatterPayload"),
                    format!(
                        "device={},subcores={:#x},queue={},run_ctrl={:#x},sync={:#x},timeout_us={},reason={}",
                        detail.device_id,
                        detail.subcore_mask,
                        detail.queue_id,
                        detail.run_control_csr,
                        detail.sync_handshake_csr,
                        detail.timeout_us,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::OpticalRdmaPodCollectiveError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuIciLinkPayload"),
                    format!(
                        "slice={},host={},port={},pcs={:#x},vc={},fallback={},reason={}",
                        detail.slice_id,
                        detail.host_id,
                        detail.port_index,
                        detail.pcs_lock_flags,
                        detail.vc_channel,
                        detail.fallback_engaged,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::HardwarePmuTelemetryError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuHardwarePmuPayload"),
                    format!(
                        "device={},domain={},csr={:#x},reason={}",
                        detail.device_id, detail.pmu_domain, detail.csr_offset, detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::AuthenticatedHibFirmwareError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuHardwareSequencerPayload"),
                    format!(
                        "device={},gen={},slot={},auth={:#x},pxc={:#x},reason={}",
                        detail.device_id,
                        detail.generation,
                        detail.firmware_slot,
                        detail.hib_auth_status_csr,
                        detail.pxc_clock_mask,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::AmxTileConfigurationError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuSimdKernelPayload"),
                    format!(
                        "xfeature={:#x},palette={},tmm{}={}x{}B,errno={:?},reason={}",
                        detail.xfeature_mask,
                        detail.palette_id,
                        detail.tile_reg,
                        detail.rows,
                        detail.bytes_per_row,
                        detail.os_errno,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::P2pDmaBufTransferError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuDmaErrorPayload"),
                    format!(
                        "device={},fd={},bar2={:#x},bytes={},p2p={},errno={:?},reason={}",
                        detail.device_id,
                        detail.dmabuf_fd,
                        detail.bar2_offset,
                        detail.transfer_bytes,
                        detail.p2p_distance_class,
                        detail.os_errno,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::MlirDenseResourceBorrowError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/tensorflow.tpu.CompilationResultProto"),
                    format!(
                        "resource={},expected={},actual={},align={},reason={}",
                        detail.resource_key,
                        detail.expected_bytes,
                        detail.actual_bytes,
                        detail.alignment_bytes,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::SparseCoreSpmemOverlapError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuSparseCoreScatterPayload"),
                    format!(
                        "device={},subcores={:#x},spmem={:#x},tc_sflag={},sc_sflag={},rows={},reason={}",
                        detail.device_id,
                        detail.subcore_mask,
                        detail.spmem_offset,
                        detail.tc_sync_flag,
                        detail.sc_sync_flag,
                        detail.table_rows,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::OpticalOcsTopologyReconfigError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuIciLinkPayload"),
                    format!(
                        "slice={},hosts={},ocs={},coords={:?},pcs={:#x},reason={}",
                        detail.slice_id,
                        detail.num_hosts,
                        detail.ocs_switch_id,
                        detail.broken_link_coords,
                        detail.serdes_pcs_flags,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::VpuSubnormalCharacterizationError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuVpuPrecisionPayload"),
                    format!(
                        "gen={},op={},bits={:#x},ulp={},max_ulp={},reason={}",
                        detail.generation,
                        detail.opcode_name,
                        detail.input_bits,
                        detail.observed_ulp_delta,
                        detail.max_allowed_ulp,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::PmuSiliconRingCalibrationError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuHardwarePmuPayload"),
                    format!(
                        "device={},domain={},csr={:#x},pll_khz={},watermark={},reason={}",
                        detail.device_id,
                        detail.pmu_domain,
                        detail.ring_csr_offset,
                        detail.pll_frequency_khz,
                        detail.watermark_slots,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::HibCommandRingInterruptError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuHardwareFaultPayload"),
                    format!(
                        "device={},core={},head={},tail={},efd={},devsta={:#x},reason={}",
                        detail.device_id,
                        detail.core_id,
                        detail.ring_head,
                        detail.ring_tail,
                        detail.eventfd_raw,
                        detail.pcie_devsta_bits,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::PcieAcsP2pTopologyError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuDmaErrorPayload"),
                    format!(
                        "src={},dst={},switch={:?},acs={:#x},iommu={},reason={}",
                        detail.source_bdf,
                        detail.target_tpu_bdf,
                        detail.switch_bdf,
                        detail.acs_ctrl_reg,
                        detail.iommu_group,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::SafetensorsCheckpointFormatError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuDmaErrorPayload"),
                    format!(
                        "file={},hdr={},tensor={},expected={},actual={},reason={}",
                        detail.file_path,
                        detail.header_len_bytes,
                        detail.tensor_name,
                        detail.expected_bytes,
                        detail.actual_bytes,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::StreamingMlirParameterIngestError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/tensorflow.tpu.CompilationResultProto"),
                    format!(
                        "resource={},chunk={},offset={},total={},reason={}",
                        detail.resource_name,
                        detail.chunk_index,
                        detail.byte_offset,
                        detail.total_bytes,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::WholeStepTrainingDonationError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuDonationPayload"),
                    format!(
                        "framework={},hidden_dim={},param={},opt={},reason={}",
                        detail.framework,
                        detail.hidden_dim,
                        detail.param_slot,
                        detail.optimizer_state_slot,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::SparseCoreHardwareDoorbellError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuSparseCorePayload"),
                    format!(
                        "device={},sc={},v={},depth={},banks={:#x},reason={}",
                        detail.device_id,
                        detail.subcore_id,
                        detail.descriptor_version,
                        detail.queue_depth,
                        detail.spmem_bank_mask,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::IronwoodMxBlockScaleError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuVpuPrecisionPayload"),
                    format!(
                        "elem={},scale={},block={},k={},shape={:?},reason={}",
                        detail.element_dtype,
                        detail.scale_dtype,
                        detail.block_size,
                        detail.contraction_k,
                        detail.scale_shape,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::MultiSlicePtpClockSyncError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuHardwarePmuPayload"),
                    format!(
                        "slice={},host={},offset_ns={},budget_ns={},ocs_epoch={},reason={}",
                        detail.slice_id,
                        detail.host_id,
                        detail.ptp_offset_ns,
                        detail.max_allowed_skew_ns,
                        detail.ocs_epoch,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::PreUngatedSiliconLeaseError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuHardwareSequencerPayload"),
                    format!(
                        "device={},vfio_fd={},socket={},hib_state={},reason={}",
                        detail.device_id,
                        detail.vfio_container_fd,
                        detail.lease_socket_path,
                        detail.observed_hib_state,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::RdmaNicDmaBufRegistrationError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuDmaErrorPayload"),
                    format!(
                        "nic={},tpu_bdf={},fd={},bar2={:#x},len={},reason={}",
                        detail.nic_device_name,
                        detail.tpu_bdf,
                        detail.dmabuf_fd,
                        detail.bar2_offset,
                        detail.length_bytes,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::OrbaxOcdbtCheckpointFormatError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuDmaErrorPayload"),
                    format!(
                        "manifest={},array={},chunk={},expected={},actual={},reason={}",
                        detail.manifest_path,
                        detail.array_key,
                        detail.chunk_index,
                        detail.expected_bytes,
                        detail.actual_bytes,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::FusedBackwardAdamWTileError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/tensorflow.tpu.CompilationResultProto"),
                    format!(
                        "schedule={},m={},k={},n={},master={},reason={}",
                        detail.schedule_kind,
                        detail.batch_m,
                        detail.hidden_k,
                        detail.hidden_n,
                        detail.master_dtype,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::SparseCoreAsyncOverlapSyncError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuSparseCorePayload"),
                    format!(
                        "device={},subcores={:#x},tc_ready={},sc_done={},rows={},reason={}",
                        detail.device_id,
                        detail.subcore_mask,
                        detail.tc_ready_flag,
                        detail.sc_done_flag,
                        detail.table_rows,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::MultiHostPodCollectiveRendezvousError(detail) => {
                out.push(ErrorPayload::new(
                    String::from(
                        "type.googleapis.com/xla.megascale.runtime.external.MegaScaleRuntimeError",
                    ),
                    format!(
                        "sku={},host={}/{},chips={},op={},reason={}",
                        detail.slice_sku,
                        detail.host_id,
                        detail.host_count,
                        detail.chip_count,
                        detail.collective_op,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::IronwoodHardwareSiliconParityError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuVpuPrecisionPayload"),
                    format!(
                        "workload={},mx={},block={},diff={},max={},reason={}",
                        detail.workload_name,
                        detail.mx_format,
                        detail.block_size,
                        detail.observed_max_diff_repr,
                        detail.allowed_max_diff_repr,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::MultiHostXSpaceMergeError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuHardwarePmuPayload"),
                    format!(
                        "slice={},hosts={},skew_ns={},budget_ns={},reason={}",
                        detail.pod_slice_id,
                        detail.participating_hosts,
                        detail.worst_skew_ns,
                        detail.budget_skew_ns,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::VfioContainerAttachError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuVfioAttachPayload"),
                    format!(
                        "device={},group={},bdf={},step={},errno={:?},reason={}",
                        detail.device_id,
                        detail.iommu_group,
                        detail.pci_bdf,
                        detail.handshake_step,
                        detail.os_errno,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::VfioRegionMapError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuVfioRegionPayload"),
                    format!(
                        "device={},region={},offset={:#x},size={:#x},errno={:?},reason={}",
                        detail.device_id,
                        detail.region_index,
                        detail.region_offset,
                        detail.region_size,
                        detail.os_errno,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::PhysicalHibBringUpError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuHardwareSequencerPayload"),
                    format!(
                        "device={},gen={},stage={},csr={:#x},expected={:#x},observed={:#x},reason={}",
                        detail.device_id,
                        detail.generation,
                        detail.bringup_stage,
                        detail.csr_offset,
                        detail.expected_mask,
                        detail.observed_csr,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::PhysicalHbmDmaEngineError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuDmaErrorPayload"),
                    format!(
                        "device={},queue={},dir={},iova={:#x},hbm={:#x},status={:#x},reason={}",
                        detail.device_id,
                        detail.queue_index,
                        detail.direction,
                        detail.host_iova,
                        detail.physical_hbm_addr,
                        detail.dma_status_csr,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::DeepseaHardwareIsaEncodeError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/tensorflow.tpu.CompilationResultProto"),
                    format!(
                        "isa={},pc={},slot={},field={},val={:#x},reason={}",
                        detail.isa_family,
                        detail.bundle_pc,
                        detail.slot_name,
                        detail.field_name,
                        detail.offending_value,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::ExecutableRelocationSegmentError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuExecutableRelocationPayload"),
                    format!(
                        "seg={},abi={},hbm={:#x},bytes={:#x},reason={}",
                        detail.segment_kind,
                        detail.observed_base_abi,
                        detail.hbm_offset,
                        detail.segment_bytes,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::HardwareAsicTrapError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuHardwareFaultPayload"),
                    format!(
                        "device={},core={},pc={:#x},csr={:#x},op={},reason={}",
                        detail.device_id,
                        detail.core_label,
                        detail.faulting_pc,
                        detail.error_data_csr,
                        detail.hlo_op_name,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::PhysicalIciFabricError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuIciLinkPayload"),
                    format!(
                        "chip={},port={},peer={},pcs={:#x},fec={},reason={}",
                        detail.chip_id,
                        detail.port_id,
                        detail.peer_chip_id,
                        detail.pcs_status_csr,
                        detail.uncorrectable_fec_errors,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::EmulatedHbmQuotaExceededError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuEmulatedHbmQuotaPayload"),
                    format!(
                        "device={},gen={},requested={},allocated={},limit={},reason={}",
                        detail.device_id,
                        detail.generation,
                        detail.requested_bytes,
                        detail.allocated_bytes,
                        detail.emulated_hbm_limit_bytes,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::VirtualMeshThreadBudgetError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuVirtualMeshThreadBudgetPayload"),
                    format!(
                        "virtual_chips={},requested_threads={},physical_cores={},reason={}",
                        detail.virtual_chips,
                        detail.requested_threads_per_chip,
                        detail.host_physical_cores,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::PagedKvCacheBlockTableError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuPagedKvBlockTablePayload"),
                    format!(
                        "batch={},logical_block={},block_id={},physical_blocks={},page_tokens={},reason={}",
                        detail.batch_index,
                        detail.logical_block,
                        detail.block_id,
                        detail.num_physical_blocks,
                        detail.page_block_tokens,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            _ => {
                self.append_post_v054_payload(&mut out);
            }
        }
        if let Some(wire_bytes) = self.encode_silicon_error_envelope_wire_bytes() {
            out.push(ErrorPayload::new(
                String::from("type.googleapis.com/libtpu.ext.deepsea.SiliconErrorEnvelopeProto"),
                wire_bytes,
            ));
        }
        out
    }

    /// Encodes real-silicon [`LibTpuError`] variants into canonical `proto3` wire bytes for
    /// `libtpu.ext.deepsea.SiliconErrorEnvelopeProto` (tags `1..=15`).
    #[cold]
    #[inline(never)]
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn encode_silicon_error_envelope_wire_bytes(&self) -> Option<Vec<u8>> {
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
            Self::VfioContainerAttachError(d) => {
                variant_tag = "VfioContainerAttachError";
                device_or_chip_id = d.device_id;
                fd_or_group = d.iommu_group;
                subsystem = &d.pci_bdf;
                context_label = &d.handshake_step;
                reason = &d.reason;
                os_errno = d.os_errno;
            }
            Self::VfioRegionMapError(d) => {
                variant_tag = "VfioRegionMapError";
                device_or_chip_id = d.device_id;
                region_or_port = d.region_index;
                primary_addr = d.region_offset;
                secondary_addr = d.region_size;
                reason = &d.reason;
                os_errno = d.os_errno;
            }
            Self::PhysicalHibBringUpError(d) => {
                variant_tag = "PhysicalHibBringUpError";
                device_or_chip_id = d.device_id;
                primary_addr = d.csr_offset;
                expected_or_mask = d.expected_mask;
                observed_or_csr = d.observed_csr;
                subsystem = &d.generation;
                context_label = &d.bringup_stage;
                reason = &d.reason;
            }
            Self::PhysicalHbmDmaEngineError(d) => {
                variant_tag = "PhysicalHbmDmaEngineError";
                device_or_chip_id = d.device_id;
                region_or_port = d.queue_index;
                primary_addr = d.host_iova;
                secondary_addr = d.physical_hbm_addr;
                observed_or_csr = d.dma_status_csr;
                context_label = &d.direction;
                reason = &d.reason;
            }
            Self::DeepseaHardwareIsaEncodeError(d) => {
                variant_tag = "DeepseaHardwareIsaEncodeError";
                primary_addr = d.bundle_pc;
                observed_or_csr = d.offending_value;
                subsystem = &d.isa_family;
                context_label = &d.slot_name;
                hlo_op_name = &d.field_name;
                reason = &d.reason;
            }
            Self::ExecutableRelocationSegmentError(d) => {
                variant_tag = "ExecutableRelocationSegmentError";
                region_or_port = d.observed_base_abi;
                primary_addr = d.hbm_offset;
                secondary_addr = d.segment_bytes;
                context_label = &d.segment_kind;
                reason = &d.reason;
            }
            Self::HardwareAsicTrapError(d) => {
                variant_tag = "HardwareAsicTrapError";
                device_or_chip_id = d.device_id;
                primary_addr = d.faulting_pc;
                observed_or_csr = d.error_data_csr;
                context_label = &d.core_label;
                hlo_op_name = &d.hlo_op_name;
                reason = &d.reason;
            }
            Self::PhysicalIciFabricError(d) => {
                variant_tag = "PhysicalIciFabricError";
                device_or_chip_id = d.chip_id;
                region_or_port = d.port_id;
                primary_addr = u64::from(d.peer_chip_id);
                expected_or_mask = d.uncorrectable_fec_errors;
                observed_or_csr = d.pcs_status_csr;
                reason = &d.reason;
            }
            Self::EmulatedHbmQuotaExceededError(d) => {
                variant_tag = "EmulatedHbmQuotaExceededError";
                device_or_chip_id = d.device_id;
                primary_addr = d.requested_bytes;
                secondary_addr = d.allocated_bytes;
                expected_or_mask = d.emulated_hbm_limit_bytes;
                subsystem = d.generation;
                reason = &d.reason;
            }
            Self::VirtualMeshThreadBudgetError(d) => {
                variant_tag = "VirtualMeshThreadBudgetError";
                device_or_chip_id = d.virtual_chips;
                region_or_port = d.requested_threads_per_chip;
                primary_addr = u64::from(d.host_physical_cores);
                reason = &d.reason;
            }
            Self::PagedKvCacheBlockTableError(d) => {
                variant_tag = "PagedKvCacheBlockTableError";
                fd_or_group = d.block_id;
                primary_addr = d.batch_index as u64;
                secondary_addr = d.logical_block as u64;
                expected_or_mask = d.num_physical_blocks as u64;
                observed_or_csr = d.page_block_tokens as u64;
                reason = &d.reason;
            }
            _ => return self.encode_post_v054_silicon_envelope_wire_bytes(),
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
