//! Bidirectional `tensorflow.StatusProto`, `MegaScaleRuntimeError`, and `SiliconErrorEnvelopeProto`
//! wire conversions for [`LibTpuError`].

use crate::error::LibTpuError;

/// Post-`v0.0.54` `SiliconErrorEnvelopeProto` bidirectional wire encoders and decoders.
///
mod post_v054_envelopes;
/// Strict hardware provenance, `dot_general`, and anti-emulation gate `SiliconErrorEnvelopeProto` wire codecs.
///
mod provenance_audit_envelopes;
/// `libtpu==0.0.55` (`PJRT_Api` `v0.120`) `SiliconErrorEnvelopeProto` bidirectional wire codecs.
///
mod v055_envelopes;
/// SR-IOV VF `FirmwareQueue`, `ContinuationQueue`, and BAR2 `UHI` `SiliconErrorEnvelopeProto` wire codecs.
///
mod vf_continuation_envelopes;
/// `WebGPU`, `WGSL`, and `WebAssembly` `SiliconErrorEnvelopeProto` bidirectional wire encoders and decoders.
///
mod web_wgsl_envelopes;

/// Extension trait providing lossless `StatusProto`, `SiliconErrorEnvelopeProto`, `MegaScaleRuntimeErrorProto`,
///
/// and `MegascaleErrorDigestEventProto` conversions on [`LibTpuError`].
pub trait LibTpuErrorStatusProtoExt: Sized {
    /// Converts this [`LibTpuError`] into a wire-compatible [`crate::MegaScaleRuntimeErrorProto`].
    #[must_use]
    fn to_megascale_runtime_error_proto(&self) -> crate::MegaScaleRuntimeErrorProto;

    /// Converts a [`crate::MegaScaleRuntimeErrorProto`] back into `Ok(())` or [`LibTpuError`].
    ///
    /// # Arguments
    ///
    /// * `proto` - Wire-decoded `MegaScaleRuntimeErrorProto`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::MegascaleRuntimeFault`] if `proto.error_type != 0`.
    fn from_megascale_runtime_error_proto(
        proto: &crate::MegaScaleRuntimeErrorProto,
    ) -> Result<(), Self>;

    /// Converts this [`LibTpuError`] into a lossless `tensorflow.StatusProto`.
    #[must_use]
    fn to_status_proto(&self) -> crate::StatusProto;

    /// Reconstructs `Ok(())` (`code == 0`) or [`LibTpuError`] from `tensorflow.StatusProto`.
    ///
    /// # Arguments
    ///
    /// * `status` - Wire-decoded `tensorflow.StatusProto`.
    ///
    /// # Errors
    ///
    /// Returns the reconstructed [`LibTpuError`] when `status.code != 0`.
    fn from_status_proto(status: &crate::StatusProto) -> Result<(), Self>;

    /// Encodes real-silicon [`LibTpuError`] variants losslessly into [`crate::SiliconErrorEnvelopeProto`].
    #[must_use]
    fn to_silicon_error_envelope_proto(&self) -> Option<crate::SiliconErrorEnvelopeProto>;

    /// Reconstructs a real-silicon [`LibTpuError`] variant losslessly from [`crate::SiliconErrorEnvelopeProto`].
    ///
    /// # Arguments
    ///
    /// * `env` - Decoded [`crate::SiliconErrorEnvelopeProto`] payload.
    #[must_use]
    fn from_silicon_error_envelope_proto(env: &crate::SiliconErrorEnvelopeProto) -> Option<Self>;

    /// Converts this [`LibTpuError`] into a `0.0.54` [`crate::MegascaleErrorDigestEventProto`].
    #[must_use]
    fn to_megascale_error_digest_event_proto(&self) -> crate::MegascaleErrorDigestEventProto;

    /// Reconstructs a [`LibTpuError`] bijectively from a `0.0.54` [`crate::MegascaleErrorDigestEventProto`].
    ///
    /// # Arguments
    ///
    /// * `event` - Wire-decoded [`crate::MegascaleErrorDigestEventProto`].
    ///
    /// # Errors
    ///
    /// Returns the reconstructed [`LibTpuError`] when `event` describes an error digest.
    fn from_megascale_error_digest_event_proto(
        event: &crate::MegascaleErrorDigestEventProto,
    ) -> Result<(), Self>;
}

impl LibTpuErrorStatusProtoExt for LibTpuError {
    /// Converts this [`LibTpuError`] into a wire-compatible [`crate::MegaScaleRuntimeErrorProto`].
    #[cold]
    #[inline(never)]
    fn to_megascale_runtime_error_proto(&self) -> crate::MegaScaleRuntimeErrorProto {
        let (slice_id, task_id, error_type, hang_type, msg) = match self {
            Self::MegascaleRuntimeFault {
                slice_id,
                task_id,
                error_type,
                hang_error_type,
                message,
            } => (
                *slice_id,
                *task_id,
                *error_type,
                *hang_error_type,
                message.clone(),
            ),
            Self::MegascaleBarrierTimeout { slice_id, .. } => {
                (*slice_id, 0, 1, 1, self.to_string())
            }
            _ => {
                let et = if self.megascale_error_type() == 1 {
                    1
                } else {
                    2
                };
                (0, 0, et, i32::from(et == 1), self.to_string())
            }
        };
        crate::MegaScaleRuntimeErrorProto {
            error_type,
            error_message: msg,
            estimated_start_time_ms: 0,
            runtime_state: None,
            triggering_launch_id: slice_id,
            hostname: format!("tpu-slice{slice_id}-worker{task_id}"),
            job_name: String::from("megascale_worker"),
            task_id,
            event_id: u64::try_from(task_id.max(0)).unwrap_or(0),
            unrecoverable_error_type: i32::from(error_type == 2),
            runtime_error_id: 1,
            hang_error_type: hang_type,
            ..crate::MegaScaleRuntimeErrorProto::default()
        }
    }

    /// Converts a [`crate::MegaScaleRuntimeErrorProto`] back into `Ok(())` (`error_type == 0`)
    /// or [`LibTpuError::MegascaleRuntimeFault`].
    ///
    /// # Arguments
    ///
    /// * `proto` - Wire-decoded `MegaScaleRuntimeErrorProto`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::MegascaleRuntimeFault`] if `proto.error_type != 0`.
    fn from_megascale_runtime_error_proto(
        proto: &crate::MegaScaleRuntimeErrorProto,
    ) -> Result<(), Self> {
        if proto.error_type == 0 {
            return Ok(());
        }
        Err(Self::MegascaleRuntimeFault {
            slice_id: proto.triggering_launch_id,
            task_id: proto.task_id,
            error_type: proto.error_type,
            hang_error_type: proto.hang_error_type,
            message: proto.error_message.clone(),
        })
    }

    /// Converts this [`LibTpuError`] into a lossless `tensorflow.StatusProto` carrying its
    /// status code, diagnostic message, and wire-encoded `PJRT_Error_ForEachPayload` dictionary.
    #[cold]
    #[inline(never)]
    fn to_status_proto(&self) -> crate::StatusProto {
        use crate::ProtoSchemaMessage as _;
        let mut payload_map = std::collections::BTreeMap::new();
        for p in self.payloads() {
            payload_map.insert(p.key, p.value);
        }
        if matches!(
            self,
            Self::MegascaleRuntimeFault { .. }
                | Self::MegascaleBarrierTimeout { .. }
                | Self::CollectiveError { .. }
        ) {
            payload_map.insert(
                String::from(
                    "type.googleapis.com/xla.megascale.runtime.external.MegaScaleRuntimeError",
                ),
                self.to_megascale_runtime_error_proto().encode_proto(),
            );
        }
        crate::StatusProto {
            code: self.tensorflow_error_code(),
            message: self.to_string(),
            payload: payload_map,
        }
    }

    /// Converts a `tensorflow.StatusProto` losslessly back into `Ok(())` (`code == 0`) or [`LibTpuError`].
    ///
    /// # Arguments
    ///
    /// * `status` - Wire-decoded `tensorflow.StatusProto`.
    ///
    /// # Errors
    ///
    /// Returns the reconstructed [`LibTpuError`] when `status.code != 0`.
    fn from_status_proto(status: &crate::StatusProto) -> Result<(), Self> {
        use crate::ProtoSchemaMessage as _;
        if status.code == 0 {
            return Ok(());
        }
        if let Some(sil_bytes) = status
            .payload
            .get("type.googleapis.com/libtpu.ext.deepsea.SiliconErrorEnvelopeProto")
            && let Ok(env_proto) = crate::SiliconErrorEnvelopeProto::decode_proto(sil_bytes)
            && let Some(reconstructed) = Self::from_silicon_error_envelope_proto(&env_proto)
        {
            return Err(reconstructed);
        }
        if let Some(ms_bytes) = status
            .payload
            .get("type.googleapis.com/xla.megascale.runtime.external.MegaScaleRuntimeError")
            && let Ok(ms_proto) = crate::MegaScaleRuntimeErrorProto::decode_proto(ms_bytes)
            && ms_proto.error_type != 0
        {
            return Self::from_megascale_runtime_error_proto(&ms_proto);
        }
        Err(Self::CoordinationServiceError {
            rpc_method: "StatusProto",
            task_id: 0,
            status_code: status.code,
            message: status.message.clone(),
        })
    }

    /// Encodes real-silicon [`LibTpuError`] variants losslessly into [`crate::SiliconErrorEnvelopeProto`].
    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_lines)]
    fn to_silicon_error_envelope_proto(&self) -> Option<crate::SiliconErrorEnvelopeProto> {
        let pjrt_code = self.error_code().as_raw();
        match self {
            Self::VfioContainerAttachError(d) => Some(crate::SiliconErrorEnvelopeProto {
                variant_tag: String::from("VfioContainerAttachError"),
                pjrt_code,
                device_or_chip_id: d.device_id,
                fd_or_group: d.iommu_group,
                subsystem: d.pci_bdf.clone(),
                context_label: d.handshake_step.clone(),
                reason: d.reason.clone(),
                os_errno: d.os_errno.unwrap_or(0),
                has_os_errno: d.os_errno.is_some(),
                ..crate::SiliconErrorEnvelopeProto::default()
            }),
            Self::VfioRegionMapError(d) => Some(crate::SiliconErrorEnvelopeProto {
                variant_tag: String::from("VfioRegionMapError"),
                pjrt_code,
                device_or_chip_id: d.device_id,
                region_or_port: d.region_index,
                primary_addr: d.region_offset,
                secondary_addr: d.region_size,
                reason: d.reason.clone(),
                os_errno: d.os_errno.unwrap_or(0),
                has_os_errno: d.os_errno.is_some(),
                ..crate::SiliconErrorEnvelopeProto::default()
            }),
            Self::PhysicalHibBringUpError(d) => Some(crate::SiliconErrorEnvelopeProto {
                variant_tag: String::from("PhysicalHibBringUpError"),
                pjrt_code,
                device_or_chip_id: d.device_id,
                primary_addr: d.csr_offset,
                expected_or_mask: d.expected_mask,
                observed_or_csr: d.observed_csr,
                subsystem: d.generation.clone(),
                context_label: d.bringup_stage.clone(),
                reason: d.reason.clone(),
                ..crate::SiliconErrorEnvelopeProto::default()
            }),
            Self::PhysicalHbmDmaEngineError(d) => Some(crate::SiliconErrorEnvelopeProto {
                variant_tag: String::from("PhysicalHbmDmaEngineError"),
                pjrt_code,
                device_or_chip_id: d.device_id,
                region_or_port: d.queue_index,
                primary_addr: d.host_iova,
                secondary_addr: d.physical_hbm_addr,
                observed_or_csr: d.dma_status_csr,
                context_label: d.direction.clone(),
                reason: d.reason.clone(),
                ..crate::SiliconErrorEnvelopeProto::default()
            }),
            Self::DeepseaHardwareIsaEncodeError(d) => Some(crate::SiliconErrorEnvelopeProto {
                variant_tag: String::from("DeepseaHardwareIsaEncodeError"),
                pjrt_code,
                primary_addr: d.bundle_pc,
                observed_or_csr: d.offending_value,
                subsystem: d.isa_family.clone(),
                context_label: d.slot_name.clone(),
                hlo_op_name: d.field_name.clone(),
                reason: d.reason.clone(),
                ..crate::SiliconErrorEnvelopeProto::default()
            }),
            Self::ExecutableRelocationSegmentError(d) => Some(crate::SiliconErrorEnvelopeProto {
                variant_tag: String::from("ExecutableRelocationSegmentError"),
                pjrt_code,
                region_or_port: d.observed_base_abi,
                primary_addr: d.hbm_offset,
                secondary_addr: d.segment_bytes,
                context_label: d.segment_kind.clone(),
                reason: d.reason.clone(),
                ..crate::SiliconErrorEnvelopeProto::default()
            }),
            Self::HardwareAsicTrapError(d) => Some(crate::SiliconErrorEnvelopeProto {
                variant_tag: String::from("HardwareAsicTrapError"),
                pjrt_code,
                device_or_chip_id: d.device_id,
                primary_addr: d.faulting_pc,
                observed_or_csr: d.error_data_csr,
                context_label: d.core_label.clone(),
                hlo_op_name: d.hlo_op_name.clone(),
                reason: d.reason.clone(),
                ..crate::SiliconErrorEnvelopeProto::default()
            }),
            Self::PhysicalIciFabricError(d) => Some(crate::SiliconErrorEnvelopeProto {
                variant_tag: String::from("PhysicalIciFabricError"),
                pjrt_code,
                device_or_chip_id: d.chip_id,
                region_or_port: d.port_id,
                primary_addr: u64::from(d.peer_chip_id),
                expected_or_mask: d.uncorrectable_fec_errors,
                observed_or_csr: d.pcs_status_csr,
                reason: d.reason.clone(),
                ..crate::SiliconErrorEnvelopeProto::default()
            }),
            Self::EmulatedHbmQuotaExceededError(d) => Some(crate::SiliconErrorEnvelopeProto {
                variant_tag: String::from("EmulatedHbmQuotaExceededError"),
                pjrt_code,
                device_or_chip_id: d.device_id,
                primary_addr: d.requested_bytes,
                secondary_addr: d.allocated_bytes,
                expected_or_mask: d.emulated_hbm_limit_bytes,
                subsystem: String::from(d.generation),
                reason: d.reason.clone(),
                ..crate::SiliconErrorEnvelopeProto::default()
            }),
            Self::VirtualMeshThreadBudgetError(d) => Some(crate::SiliconErrorEnvelopeProto {
                variant_tag: String::from("VirtualMeshThreadBudgetError"),
                pjrt_code,
                device_or_chip_id: d.virtual_chips,
                region_or_port: d.requested_threads_per_chip,
                primary_addr: u64::from(d.host_physical_cores),
                reason: d.reason.clone(),
                ..crate::SiliconErrorEnvelopeProto::default()
            }),
            Self::PagedKvCacheBlockTableError(d) => Some(crate::SiliconErrorEnvelopeProto {
                variant_tag: String::from("PagedKvCacheBlockTableError"),
                pjrt_code,
                fd_or_group: d.block_id,
                primary_addr: d.batch_index as u64,
                secondary_addr: d.logical_block as u64,
                expected_or_mask: d.num_physical_blocks as u64,
                observed_or_csr: d.page_block_tokens as u64,
                reason: d.reason.clone(),
                ..crate::SiliconErrorEnvelopeProto::default()
            }),
            _ => post_v054_envelopes::to_post_v054_silicon_envelope(self),
        }
    }

    /// Reconstructs a real-silicon [`LibTpuError`] variant losslessly from [`crate::SiliconErrorEnvelopeProto`].
    ///
    /// # Arguments
    ///
    /// * `env` - Decoded [`crate::SiliconErrorEnvelopeProto`] payload.
    #[cold]
    #[inline(never)]
    fn from_silicon_error_envelope_proto(env: &crate::SiliconErrorEnvelopeProto) -> Option<Self> {
        let opt_errno = env.has_os_errno.then_some(env.os_errno);
        match env.variant_tag.as_str() {
            "VfioContainerAttachError" => Some(Self::vfio_container_attach_error(
                env.device_or_chip_id,
                env.fd_or_group,
                env.subsystem.clone(),
                env.context_label.clone(),
                opt_errno,
                env.reason.clone(),
            )),
            "VfioRegionMapError" => Some(Self::vfio_region_map_error(
                env.device_or_chip_id,
                env.region_or_port,
                env.primary_addr,
                env.secondary_addr,
                opt_errno,
                env.reason.clone(),
            )),
            "PhysicalHibBringUpError" => Some(Self::physical_hib_bring_up_error(
                env.device_or_chip_id,
                env.subsystem.clone(),
                env.context_label.clone(),
                env.primary_addr,
                env.expected_or_mask,
                env.observed_or_csr,
                env.reason.clone(),
            )),
            "PhysicalHbmDmaEngineError" => Some(Self::physical_hbm_dma_engine_error(
                env.device_or_chip_id,
                env.region_or_port,
                env.context_label.clone(),
                env.primary_addr,
                env.secondary_addr,
                env.observed_or_csr,
                env.reason.clone(),
            )),
            "DeepseaHardwareIsaEncodeError" => Some(Self::deepsea_hardware_isa_encode_error(
                env.subsystem.clone(),
                env.primary_addr,
                env.context_label.clone(),
                env.hlo_op_name.clone(),
                env.observed_or_csr,
                env.reason.clone(),
            )),
            "ExecutableRelocationSegmentError" => Some(Self::executable_relocation_segment_error(
                env.context_label.clone(),
                env.region_or_port,
                env.primary_addr,
                env.secondary_addr,
                env.reason.clone(),
            )),
            "HardwareAsicTrapError" => Some(Self::hardware_asic_trap_error(
                env.device_or_chip_id,
                env.context_label.clone(),
                env.primary_addr,
                env.observed_or_csr,
                env.hlo_op_name.clone(),
                env.reason.clone(),
            )),
            "PhysicalIciFabricError" => Some(Self::physical_ici_fabric_error(
                env.device_or_chip_id,
                env.region_or_port,
                u32::try_from(env.primary_addr).unwrap_or(u32::MAX),
                env.observed_or_csr,
                env.expected_or_mask,
                env.reason.clone(),
            )),
            "EmulatedHbmQuotaExceededError" => Some(Self::emulated_hbm_quota_exceeded_error(
                env.device_or_chip_id,
                libtpu_types::types::TpuGeneration::from_name(&env.subsystem)
                    .map_or("v5e", libtpu_types::types::TpuGeneration::short_name),
                env.primary_addr,
                env.secondary_addr,
                env.expected_or_mask,
                env.reason.clone(),
            )),
            "VirtualMeshThreadBudgetError" => Some(Self::virtual_mesh_thread_budget_error(
                env.device_or_chip_id,
                env.region_or_port,
                u32::try_from(env.primary_addr).unwrap_or(u32::MAX),
                env.reason.clone(),
            )),
            "PagedKvCacheBlockTableError" => Some(Self::paged_kv_cache_block_table_error(
                usize::try_from(env.primary_addr).unwrap_or(usize::MAX),
                usize::try_from(env.secondary_addr).unwrap_or(usize::MAX),
                env.fd_or_group,
                usize::try_from(env.expected_or_mask).unwrap_or(usize::MAX),
                usize::try_from(env.observed_or_csr).unwrap_or(usize::MAX),
                env.reason.clone(),
            )),
            _ => post_v054_envelopes::from_post_v054_silicon_envelope(env),
        }
    }

    /// Converts this [`LibTpuError`] into a wire-compatible `0.0.54` [`crate::MegascaleErrorDigestEventProto`].
    #[cold]
    #[inline(never)]
    fn to_megascale_error_digest_event_proto(&self) -> crate::MegascaleErrorDigestEventProto {
        use crate::ProtoSchemaMessage as _;
        let potential_cause = self.to_silicon_error_envelope_proto().map_or_else(
            || {
                format!(
                    "pjrt_code:{}:{}",
                    self.error_code().as_raw(),
                    self.category()
                )
            },
            |sil_env| {
                let encoded = sil_env.encode_proto();
                let mut hex_buf = String::with_capacity(encoded.len() * 2 + 16);
                hex_buf.push_str("silicon_env:");
                for byte in encoded {
                    use std::fmt::Write as _;
                    let _ = write!(hex_buf, "{byte:02x}");
                }
                hex_buf
            },
        );
        crate::MegascaleErrorDigestEventProto {
            metadata: Some(crate::MegascaleErrorDigestEventMetadataProto {
                first_error_type: self.error_code().to_string(),
            }),
            payload: Some(crate::MegascaleErrorDigestEventPayloadProto {
                potential_cause,
                potential_culprit_workers: Vec::new(),
                faulty_network_links: Vec::new(),
                error_messages: Vec::new(),
                first_error_timestamp_ms: 0,
                formatted_digest: self.to_string(),
            }),
        }
    }

    /// Reconstructs a [`LibTpuError`] bijectively from a `0.0.54` [`crate::MegascaleErrorDigestEventProto`].
    ///
    /// # Arguments
    ///
    /// * `event` - Decoded `MegascaleErrorDigestEventProto` record.
    ///
    /// # Errors
    ///
    /// Returns the reconstructed [`LibTpuError`] when `event.payload` describes a fault, or `Ok(())` when empty.
    #[cold]
    #[inline(never)]
    fn from_megascale_error_digest_event_proto(
        event: &crate::MegascaleErrorDigestEventProto,
    ) -> Result<(), Self> {
        use crate::ProtoSchemaMessage as _;
        let Some(payload) = &event.payload else {
            return Ok(());
        };
        if let Some(hex_str) = payload.potential_cause.strip_prefix("silicon_env:") {
            let mut raw = Vec::with_capacity(hex_str.len() / 2);
            let bytes = hex_str.as_bytes();
            let mut idx = 0;
            let mut hex_ok = bytes.len() % 2 == 0;
            while hex_ok && idx + 1 < bytes.len() {
                let hi = (bytes.get(idx).copied().unwrap_or(b'z') as char).to_digit(16);
                let lo = (bytes.get(idx + 1).copied().unwrap_or(b'z') as char).to_digit(16);
                if let (Some(h), Some(l)) = (hi, lo) {
                    #[allow(clippy::cast_possible_truncation)]
                    raw.push(((h << 4) | l) as u8);
                } else {
                    hex_ok = false;
                }
                idx += 2;
            }
            if hex_ok
                && let Ok(env_pb) = crate::SiliconErrorEnvelopeProto::decode_proto(&raw)
                && let Some(err) = Self::from_silicon_error_envelope_proto(&env_pb)
            {
                return Err(err);
            }
        }
        let summary = if payload.formatted_digest.is_empty() {
            String::from("MegascaleErrorDigestEvent fault")
        } else {
            payload.formatted_digest.clone()
        };
        let first_err = event
            .metadata
            .as_ref()
            .map_or("", |m| m.first_error_type.as_str());
        let is_hang = first_err == "DEADLINE_EXCEEDED";
        let is_retryable = first_err == "RETRYABLE_ERROR" || first_err == "UNAVAILABLE";
        Err(Self::MegascaleRuntimeFault {
            slice_id: 0,
            task_id: 0,
            error_type: if is_hang {
                1
            } else if is_retryable {
                4 // 0.0.55 MegaScaleRuntimeError::ErrorType::RETRYABLE_ERROR
            } else {
                2
            },
            hang_error_type: i32::from(is_hang),
            message: summary,
        })
    }
}

/// Unit tests for `StatusProto`, `SiliconErrorEnvelopeProto`, and `MegascaleErrorDigestEventProto` roundtrips.
///
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;

/// Unit tests for post-`v0.0.54` `SiliconErrorEnvelopeProto` roundtrips.
///
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod post_v054_tests;

/// Unit tests for provenance, `dot_general`, and anti-emulation gate `SiliconErrorEnvelopeProto` roundtrips.
///
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod provenance_audit_tests;

/// Unit tests for `libtpu==0.0.55` (`PJRT_Api` `v0.120`) `SiliconErrorEnvelopeProto` roundtrips.
///
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod v055_tests;

/// Unit tests for SR-IOV VF `FirmwareQueue`, `ContinuationQueue`, and BAR2 `UHI` envelope roundtrips.
///
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod vf_continuation_tests;
