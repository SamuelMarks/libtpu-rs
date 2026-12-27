//! Lossless `SiliconErrorEnvelopeProto` bidirectional wire conversions for post-`v0.0.54`
//! [`LibTpuError`] variants.

use libtpu_types::error::LibTpuError;
use libtpu_types::types::TpuGeneration;

/// Encodes a post-`v0.0.54` [`LibTpuError`] variant into [`crate::SiliconErrorEnvelopeProto`].
///
/// # Arguments
///
/// * `err` - Candidate [`LibTpuError`] reference.
#[cold]
#[inline(never)]
#[must_use]
#[allow(clippy::too_many_lines)]
pub(super) fn to_post_v054_silicon_envelope(
    err: &LibTpuError,
) -> Option<crate::SiliconErrorEnvelopeProto> {
    let pjrt_code = err.error_code().as_raw();
    match err {
        LibTpuError::AuthenticatedHibMicrocodeGraduationError(d) => {
            Some(crate::SiliconErrorEnvelopeProto {
                variant_tag: String::from("AuthenticatedHibMicrocodeGraduationError"),
                pjrt_code,
                device_or_chip_id: d.device_id,
                observed_or_csr: d.pxc_clock_csr,
                subsystem: String::from(d.generation),
                context_label: String::from(d.observed_security_state),
                reason: d.reason.clone(),
                ..crate::SiliconErrorEnvelopeProto::default()
            })
        }
        LibTpuError::HostSimdPermissionActivationError(d) => {
            Some(crate::SiliconErrorEnvelopeProto {
                variant_tag: String::from("HostSimdPermissionActivationError"),
                pjrt_code,
                fd_or_group: d.arch_prctl_code,
                observed_or_csr: d.xcr0_mask,
                subsystem: String::from(d.requested_isa),
                os_errno: d.os_errno,
                has_os_errno: true,
                reason: d.reason.clone(),
                ..crate::SiliconErrorEnvelopeProto::default()
            })
        }
        LibTpuError::BareMetalPcieSwitchP2pError(d) => Some(crate::SiliconErrorEnvelopeProto {
            variant_tag: String::from("BareMetalPcieSwitchP2pError"),
            pjrt_code,
            region_or_port: u32::from(d.acs_ctrl_bits),
            primary_addr: u64::from(d.link_gen),
            secondary_addr: u64::from(d.link_width),
            subsystem: d.peer_bdf.clone(),
            context_label: d.tpu_bdf.clone(),
            hlo_op_name: d.upstream_bridge_bdf.clone(),
            reason: d.reason.clone(),
            ..crate::SiliconErrorEnvelopeProto::default()
        }),
        LibTpuError::DeviceResidentWholeStepScheduleError(d) => {
            Some(crate::SiliconErrorEnvelopeProto {
                variant_tag: String::from("DeviceResidentWholeStepScheduleError"),
                pjrt_code,
                primary_addr: d.hidden_dim as u64,
                secondary_addr: d.num_layers as u64,
                expected_or_mask: d.available_hbm_bytes,
                observed_or_csr: d.required_hbm_bytes,
                subsystem: String::from(d.framework),
                reason: d.reason.clone(),
                ..crate::SiliconErrorEnvelopeProto::default()
            })
        }
        LibTpuError::IndexedSparseCoreSgDmaError(d) => Some(crate::SiliconErrorEnvelopeProto {
            variant_tag: String::from("IndexedSparseCoreSgDmaError"),
            pjrt_code,
            device_or_chip_id: d.device_id,
            region_or_port: d.embedding_dim,
            primary_addr: d.table_rows,
            secondary_addr: u64::from(d.active_unique_rows),
            expected_or_mask: u64::from(d.max_sg_entries),
            reason: d.reason.clone(),
            ..crate::SiliconErrorEnvelopeProto::default()
        }),
        LibTpuError::HierarchicalMultiRackOcsRoutingError(d) => {
            Some(crate::SiliconErrorEnvelopeProto {
                variant_tag: String::from("HierarchicalMultiRackOcsRoutingError"),
                pjrt_code,
                device_or_chip_id: d.rack_count,
                region_or_port: d.host_count,
                primary_addr: u64::from(d.chip_count),
                observed_or_csr: d.ocs_circuit_epoch,
                subsystem: d.slice_sku.clone(),
                reason: d.reason.clone(),
                ..crate::SiliconErrorEnvelopeProto::default()
            })
        }
        LibTpuError::PipelinedLargeCollectiveChunkError(d) => {
            Some(crate::SiliconErrorEnvelopeProto {
                variant_tag: String::from("PipelinedLargeCollectiveChunkError"),
                pjrt_code,
                region_or_port: d.ring_stages,
                primary_addr: d.payload_bytes,
                secondary_addr: d.chunk_bytes,
                subsystem: String::from(d.collective_op),
                reason: d.reason.clone(),
                ..crate::SiliconErrorEnvelopeProto::default()
            })
        }
        LibTpuError::IronwoodPhysicalSiliconBringUpError(d) => {
            Some(crate::SiliconErrorEnvelopeProto {
                variant_tag: String::from("IronwoodPhysicalSiliconBringUpError"),
                pjrt_code,
                device_or_chip_id: d.device_id,
                region_or_port: u32::from(d.pcie_device_id),
                primary_addr: u64::from(d.block_size),
                observed_or_csr: d.gfc_iwc_status_csr,
                subsystem: String::from(d.mx_format),
                reason: d.reason.clone(),
                ..crate::SiliconErrorEnvelopeProto::default()
            })
        }
        LibTpuError::MultiRackPtpXSpaceMergeError(d) => Some(crate::SiliconErrorEnvelopeProto {
            variant_tag: String::from("MultiRackPtpXSpaceMergeError"),
            pjrt_code,
            device_or_chip_id: d.rack_count,
            region_or_port: d.host_count,
            observed_or_csr: d.observed_ptp_skew_ns,
            expected_or_mask: d.max_skew_budget_ns,
            reason: d.reason.clone(),
            ..crate::SiliconErrorEnvelopeProto::default()
        }),
        LibTpuError::ZeroCopyDonatedHostAliasError(d) => Some(crate::SiliconErrorEnvelopeProto {
            variant_tag: String::from("ZeroCopyDonatedHostAliasError"),
            pjrt_code,
            primary_addr: d.host_ptr_addr as u64,
            secondary_addr: d.required_alignment as u64,
            expected_or_mask: d.byte_len as u64,
            subsystem: String::from(d.donation_semantics),
            reason: d.reason.clone(),
            ..crate::SiliconErrorEnvelopeProto::default()
        }),
        _ => super::web_wgsl_envelopes::to_web_wgsl_silicon_envelope(err),
    }
}

/// Maps wire strings back to static HIB security state mnemonics.
///
/// # Arguments
///
/// * `raw` - Decoded security state label.
fn intern_security_state_label(raw: &str) -> &'static str {
    match raw {
        "authenticated_silicon" => "authenticated_silicon",
        "unverified" => "unverified",
        _ => "hypervisor_gated_guest_vm",
    }
}

/// Maps wire strings back to static host SIMD ISA mnemonics.
///
/// # Arguments
///
/// * `raw` - Decoded SIMD ISA label.
fn intern_simd_isa_label(raw: &str) -> &'static str {
    match raw {
        "x86_avx512_bf16" => "x86_avx512_bf16",
        "aarch64_neon_bf16" => "aarch64_neon_bf16",
        _ => "x86_amx_bf16",
    }
}

/// Maps wire strings back to static ML framework mnemonics.
///
/// # Arguments
///
/// * `raw` - Decoded framework label.
fn intern_framework_label(raw: &str) -> &'static str {
    match raw {
        "torchtpu" => "torchtpu",
        "tensorflow" => "tensorflow",
        _ => "jax",
    }
}

/// Maps wire strings back to static collective operation mnemonics.
///
/// # Arguments
///
/// * `raw` - Decoded collective operation label.
fn intern_collective_op_label(raw: &str) -> &'static str {
    match raw {
        "reduce_scatter" => "reduce_scatter",
        "all_gather" => "all_gather",
        "all_to_all" => "all_to_all",
        _ => "all_reduce",
    }
}

/// Maps wire strings back to static OCP MX format mnemonics.
///
/// # Arguments
///
/// * `raw` - Decoded MX format label.
fn intern_mx_format_label(raw: &str) -> &'static str {
    match raw {
        "mxfp8_e4m3_e8m0" => "mxfp8_e4m3_e8m0",
        _ => "fp4_e2m1_e8m0",
    }
}

/// Maps wire strings back to static host buffer donation semantics labels.
///
/// # Arguments
///
/// * `raw` - Decoded donation semantics label.
fn intern_donation_semantics_label(raw: &str) -> &'static str {
    match raw {
        "direct_privateuse1_f32" => "direct_privateuse1_f32",
        _ => "zero_copy_donated",
    }
}

/// Reconstructs a post-`v0.0.54` [`LibTpuError`] variant from [`crate::SiliconErrorEnvelopeProto`].
///
/// # Arguments
///
/// * `env` - Decoded [`crate::SiliconErrorEnvelopeProto`].
#[cold]
#[inline(never)]
#[must_use]
pub(super) fn from_post_v054_silicon_envelope(
    env: &crate::SiliconErrorEnvelopeProto,
) -> Option<LibTpuError> {
    match env.variant_tag.as_str() {
        "AuthenticatedHibMicrocodeGraduationError" => {
            let gen_short =
                TpuGeneration::from_name(&env.subsystem).map_or("v6e", TpuGeneration::short_name);
            Some(LibTpuError::authenticated_hib_microcode_graduation_error(
                env.device_or_chip_id,
                gen_short,
                intern_security_state_label(&env.context_label),
                env.observed_or_csr,
                env.reason.clone(),
            ))
        }
        "HostSimdPermissionActivationError" => {
            Some(LibTpuError::host_simd_permission_activation_error(
                intern_simd_isa_label(&env.subsystem),
                env.observed_or_csr,
                env.fd_or_group,
                env.os_errno,
                env.reason.clone(),
            ))
        }
        "BareMetalPcieSwitchP2pError" => Some(LibTpuError::bare_metal_pcie_switch_p2p_error(
            env.subsystem.clone(),
            env.context_label.clone(),
            env.hlo_op_name.clone(),
            u16::try_from(env.region_or_port).unwrap_or(u16::MAX),
            u8::try_from(env.primary_addr).unwrap_or(4),
            u8::try_from(env.secondary_addr).unwrap_or(16),
            env.reason.clone(),
        )),
        "DeviceResidentWholeStepScheduleError" => {
            Some(LibTpuError::device_resident_whole_step_schedule_error(
                intern_framework_label(&env.subsystem),
                usize::try_from(env.primary_addr).unwrap_or(usize::MAX),
                usize::try_from(env.secondary_addr).unwrap_or(usize::MAX),
                env.observed_or_csr,
                env.expected_or_mask,
                env.reason.clone(),
            ))
        }
        "IndexedSparseCoreSgDmaError" => Some(LibTpuError::indexed_sparse_core_sg_dma_error(
            env.device_or_chip_id,
            env.primary_addr,
            env.region_or_port,
            u32::try_from(env.secondary_addr).unwrap_or(u32::MAX),
            u32::try_from(env.expected_or_mask).unwrap_or(u32::MAX),
            env.reason.clone(),
        )),
        "HierarchicalMultiRackOcsRoutingError" => {
            Some(LibTpuError::hierarchical_multi_rack_ocs_routing_error(
                env.subsystem.clone(),
                env.device_or_chip_id,
                env.region_or_port,
                u32::try_from(env.primary_addr).unwrap_or(u32::MAX),
                env.observed_or_csr,
                env.reason.clone(),
            ))
        }
        "PipelinedLargeCollectiveChunkError" => {
            Some(LibTpuError::pipelined_large_collective_chunk_error(
                intern_collective_op_label(&env.subsystem),
                env.primary_addr,
                env.secondary_addr,
                env.region_or_port,
                env.reason.clone(),
            ))
        }
        "IronwoodPhysicalSiliconBringUpError" => {
            Some(LibTpuError::ironwood_physical_silicon_bring_up_error(
                env.device_or_chip_id,
                u16::try_from(env.region_or_port).unwrap_or(0x0076),
                intern_mx_format_label(&env.subsystem),
                u16::try_from(env.primary_addr).unwrap_or(32),
                env.observed_or_csr,
                env.reason.clone(),
            ))
        }
        "MultiRackPtpXSpaceMergeError" => Some(LibTpuError::multi_rack_ptp_xspace_merge_error(
            env.device_or_chip_id,
            env.region_or_port,
            env.observed_or_csr,
            env.expected_or_mask,
            env.reason.clone(),
        )),
        "ZeroCopyDonatedHostAliasError" => Some(LibTpuError::zero_copy_donated_host_alias_error(
            usize::try_from(env.primary_addr).unwrap_or(usize::MAX),
            usize::try_from(env.secondary_addr).unwrap_or(64),
            usize::try_from(env.expected_or_mask).unwrap_or(usize::MAX),
            intern_donation_semantics_label(&env.subsystem),
            env.reason.clone(),
        )),
        _ => super::web_wgsl_envelopes::from_web_wgsl_silicon_envelope(env),
    }
}
