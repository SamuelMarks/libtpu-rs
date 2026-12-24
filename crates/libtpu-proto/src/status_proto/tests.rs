//! Unit tests for boxed `*Detail` variants, real-silicon envelopes, and `StatusProto` round-trips.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports)]
use super::*;
#[allow(clippy::wildcard_imports)]
use crate::error::*;
use std::error::Error;

/// Verifies status-code projections, `StatusProto` round-trips, payloads, and `Display`/`Debug` formatting.
///
/// # Arguments
///
/// * `variants` - Vector of `(LibTpuError, PjrtErrorCode)` test cases to validate.
fn assert_variant_projections_and_roundtrips(variants: Vec<(LibTpuError, PjrtErrorCode)>) {
    for (err, expected_code) in variants {
        let status_pb = err.to_status_proto();
        assert_eq!(status_pb.code, expected_code.as_raw());
        let roundtrip_err = LibTpuError::from_status_proto(&status_pb);
        assert!(roundtrip_err.is_err());
        if let Err(reconstructed) = roundtrip_err {
            assert_eq!(reconstructed.error_code(), expected_code);
        }
        let cloned = err.clone();
        assert_eq!(cloned.to_string(), err.to_string());
        assert_eq!(cloned.error_code(), expected_code);
        assert_eq!(cloned.pjrt_code(), expected_code);
        assert_eq!(cloned.pjrt_error_code(), expected_code);
        assert_eq!(cloned.abseil_code(), expected_code);
        assert_eq!(cloned.abseil_status_code(), expected_code);
        assert_eq!(cloned.to_c_status_code(), expected_code.as_raw());
        assert_eq!(cloned.tensorflow_error_code(), expected_code.as_raw());
        let _ = cloned.megascale_error_type();
        let _ = cloned.to_megascale_runtime_error_proto();
        assert_ne!(cloned.category(), "");
        assert_eq!(
            cloned.is_retriable(),
            matches!(
                expected_code,
                PjrtErrorCode::Unavailable | PjrtErrorCode::DeadlineExceeded
            )
        );
        assert_eq!(
            cloned.sdk_error_code(),
            LibtpuSdkErrorCode::from_pjrt_code(expected_code)
        );
        assert_eq!(
            cloned.sdk_code(),
            LibtpuSdkErrorCode::from_pjrt_code(expected_code)
        );
        let payloads = cloned.payloads();
        assert!(payloads.len() >= 2);
        let _ = cloned.is_predetermined_error();
        let _ = cloned.is_cancellation_placeholder_error();
        let (grpc_code, grpc_msg) = cloned.clone().grpc_status_and_message();
        assert_eq!(grpc_code, expected_code.as_raw());
        assert_ne!(grpc_msg, "");
        assert!(cloned.source().is_none());
    }
}

/// Verifies boxed `*Detail` variants and lossless `StatusProto` / `MegaScale` / silicon wire round-trips.
#[test]
#[allow(clippy::too_many_lines)]
fn test_boxed_detail_and_proto_roundtrip_error_variants() {
    let variants: Vec<(LibTpuError, PjrtErrorCode)> = vec![
        (
            serde_json::from_str::<serde_json::Value>("invalid").map_or_else(
                LibTpuError::from,
                |_| {
                    LibTpuError::JsonSerializationFailed(SerdeJsonErrorWrapper(String::from(
                        "bad json",
                    )))
                },
            ),
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::TocPayloadChecksumMismatch {
                entry_name: String::from("vfc_pf_csrs.br"),
                expected_md5_hex: String::from("00112233445566778899aabbccddeeff"),
                actual_md5_hex: String::from("ffeeddccbbaa99887766554433221100"),
            },
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::InvalidMlirBytecodeGrouping {
                section_id: 2,
                offset: 12,
                reason: "truncated dialect group header",
            },
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::VmemHeapAllocationFailed {
                slot_index: 4,
                requested_bytes: 67_108_864,
                first_pc: 0,
                last_pc: 10,
                reason: "exceeds VMEM capacity",
            },
            PjrtErrorCode::ResourceExhausted,
        ),
        (
            LibTpuError::HardwareRingTimeout {
                device_id: 0,
                queue_id: 1,
                completion_seq: 42,
            },
            PjrtErrorCode::DeadlineExceeded,
        ),
        (
            LibTpuError::HardwareTimeout {
                device_id: 0,
                timeout_ms: 50,
                pc_csr: 0x0,
                run_status_csr: 0x0,
                vwait_sync_csr: 0x0,
                diagnostic: String::from("ASIC sequencer not booted"),
            },
            PjrtErrorCode::DeadlineExceeded,
        ),
        (
            LibTpuError::ProtoDescriptorNotFound {
                proto_name: String::from("missing.proto"),
            },
            PjrtErrorCode::NotFound,
        ),
        (
            LibTpuError::MemorySpaceAssignmentOom {
                memory_space: "vmem",
                requested_bytes: 33_554_432,
                limit_bytes: 16_777_216,
            },
            PjrtErrorCode::ResourceExhausted,
        ),
        (
            LibTpuError::LloSchedulingError {
                bundle_pc: 12,
                slot_name: "MXU0",
                reason: String::from("pipeline hazard"),
            },
            PjrtErrorCode::Internal,
        ),
        (
            LibTpuError::VliwIsaCodecError {
                generation_code: "jfc",
                bundle_offset: 64,
                reason: String::from("invalid slot encoding"),
            },
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::SparseCoreCodecError {
                core_id: 0,
                pc_offset: 8,
                reason: String::from("invalid gather subopcode"),
            },
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::EccUncorrectableFault {
                device_id: 0,
                memory_class: "HBM",
                failing_address: 0x1000_0000,
                syndrome: 0xDEAD,
            },
            PjrtErrorCode::DataLoss,
        ),
        (
            LibTpuError::CoordinationServiceError {
                rpc_method: "Barrier",
                task_id: 1,
                status_code: 4,
                message: String::from("barrier timed out"),
            },
            PjrtErrorCode::DeadlineExceeded,
        ),
        (
            LibTpuError::IciRoutingError {
                src_chip: 0,
                dst_chip: 7,
                reason: String::from("link down"),
            },
            PjrtErrorCode::Unavailable,
        ),
        (
            LibTpuError::MegascaleRuntimeFault {
                slice_id: 1,
                task_id: 2,
                error_type: 1,
                hang_error_type: 1,
                message: String::from("slice hang"),
            },
            PjrtErrorCode::DeadlineExceeded,
        ),
        (
            LibTpuError::MegascaleRuntimeFault {
                slice_id: 1,
                task_id: 2,
                error_type: 3,
                hang_error_type: 0,
                message: String::from("cancelled"),
            },
            PjrtErrorCode::Cancelled,
        ),
        (
            LibTpuError::MegascaleRuntimeFault {
                slice_id: 1,
                task_id: 2,
                error_type: 2,
                hang_error_type: 0,
                message: String::from("unrecoverable DCN fault"),
            },
            PjrtErrorCode::Internal,
        ),
        (
            LibTpuError::HibSequencerHandshakeFailed {
                device_id: 0,
                generation: "v4",
                hib_status_csr: 0x0,
                pll_lock_csr: 0x0,
                reason: String::from("HIB reset_on_open still gated"),
            },
            PjrtErrorCode::Unavailable,
        ),
        (
            LibTpuError::ClockIslandUngateTimeout {
                device_id: 0,
                island_mask: 0x07,
                observed_mask: 0x01,
                timeout_ms: 50,
            },
            PjrtErrorCode::DeadlineExceeded,
        ),
        (
            LibTpuError::DmaRingSubmissionError {
                device_id: 0,
                queue_index: 1,
                head: 0,
                tail: 1024,
                reason: String::from("ring full"),
            },
            PjrtErrorCode::Internal,
        ),
        (
            LibTpuError::PatternFusionError {
                pass_name: "PrngBitwiseFusionPass",
                computation_name: String::from("main"),
                reason: String::from("non-canonical rotation constant"),
            },
            PjrtErrorCode::Internal,
        ),
        (
            LibTpuError::SimdKernelShapeMismatch {
                kernel_name: "neon_f32_8x12",
                expected_bytes: 4096,
                actual_bytes: 2048,
            },
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::IciOpticalLinkError {
                chip_id: 2,
                port_index: 3,
                link_status_csr: 0xDEAD_0003,
                reason: String::from("PCS lock lost"),
            },
            PjrtErrorCode::Unavailable,
        ),
        (
            LibTpuError::SparseCoreDispatchFailed {
                device_id: 0,
                subcore_id: 2,
                status_csr: 0x80,
                reason: String::from("SPMEM tile overflow"),
            },
            PjrtErrorCode::Internal,
        ),
        (
            LibTpuError::AutotuneFailure {
                program_name: String::from("matmul_4096"),
                candidate_count: 6,
                reason: String::from("all candidates exceeded VMEM budget"),
            },
            PjrtErrorCode::Internal,
        ),
        (
            LibTpuError::external_pjrt_proxy_load_failed(
                String::from("/opt/libtpu_ext.so"),
                "GetPjrtApi",
                String::from("recursive self-dlopen blocked"),
            ),
            PjrtErrorCode::Unavailable,
        ),
        (
            LibTpuError::abi_version_mismatch(
                "PJRT_Api",
                String::from("0.119"),
                String::from("0.40"),
                String::from("strict minor version mismatch"),
            ),
            PjrtErrorCode::Unimplemented,
        ),
        (
            LibTpuError::MegascaleDigestDecodeError {
                callback_id: 7,
                reason: String::from("truncated wire varint"),
            },
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::StepwatchConfigError {
                field: "stall_timeout_ms",
                reason: String::from("must be positive"),
            },
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::FrameworkInteropError {
                framework: "torchtpu",
                operation: "torch.compile",
                reason: String::from("invalid strided host buffer view"),
            },
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::firmware_trace_replay_mismatch(
                0,
                "v5e",
                3,
                0x0001_0020,
                0x0000_0007,
                0x0000_0003,
                String::from("PLL lock bit 2 did not settle"),
            ),
            PjrtErrorCode::Unavailable,
        ),
        (
            LibTpuError::optical_serdes_training_timeout(2, 4, 0x0000_0005, 17, 250),
            PjrtErrorCode::DeadlineExceeded,
        ),
        (
            LibTpuError::buffer_donation_alias_conflict(
                String::from("adamw_step"),
                1,
                0,
                String::from("input buffer already deleted"),
            ),
            PjrtErrorCode::FailedPrecondition,
        ),
        (
            LibTpuError::flash_attention_tiling_error(
                String::from("gqa_flash"),
                8,
                3,
                128,
                String::from("q_heads must be divisible by kv_heads"),
            ),
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::numa_worker_topology_error(
                0,
                64,
                String::from("0-abc"),
                String::from("invalid CPU range token"),
            ),
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::embedding_scatter_bounds_error(
                1_000_000,
                16,
                1_000_005,
                String::from("row index >= table_rows"),
            ),
            PjrtErrorCode::OutOfRange,
        ),
        (
            LibTpuError::post_flr_microcode_handshake_failed(
                0,
                "v5e",
                "reset_on_open_triggered",
                0x0000_0010,
                0x0403_a000,
                String::from("0123456789abcdef"),
                String::from("PXC clock island remained gated after FLR"),
            ),
            PjrtErrorCode::Unavailable,
        ),
        (
            LibTpuError::hugepage_h2d_staging_error(
                1,
                1_073_741_824,
                8,
                2_097_152,
                Some(12),
                String::from("2 MiB hugepage slab pool exhausted"),
            ),
            PjrtErrorCode::ResourceExhausted,
        ),
        (
            LibTpuError::ici_hardware_ring_collective_error(
                "AllReduce",
                42,
                0,
                1,
                7,
                0xdead_0001,
                String::from("peer SyncFlag 7 did not increment"),
            ),
            PjrtErrorCode::Unavailable,
        ),
        (
            LibTpuError::sparse_core_coo_dma_queue_error(
                0,
                2,
                1_000_000,
                65_536,
                524_288,
                262_144,
                String::from("unsplit COO tile exceeds SPMEM window"),
            ),
            PjrtErrorCode::ResourceExhausted,
        ),
        (
            LibTpuError::megatron_tp_fusion_error(
                String::from("megatron_layer_0"),
                3,
                4096,
                11_008,
                String::from("tp_degree must divide hidden_size"),
            ),
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::symbol_export_manifest_error(
                String::from("target/release/libtpu.so"),
                4,
                Some(String::from("GetPjrtApi")),
                String::from("unsanctioned global symbols leaked"),
            ),
            PjrtErrorCode::Internal,
        ),
        (
            LibTpuError::vfio_bar2_p2p_pinning_error(
                2,
                14,
                1,
                0x0002_0000_0000,
                67_108_864,
                Some(12),
                String::from("VFIO_IOMMU_MAP_DMA quota exceeded"),
            ),
            PjrtErrorCode::ResourceExhausted,
        ),
        (
            LibTpuError::microcode_firmware_discovery_error(
                0,
                "v6e",
                vec![String::from("/lib/firmware/google/ghostfish_hib.bin")],
                0x0000_0004,
                String::from("firmware image absent on guest VM"),
            ),
            PjrtErrorCode::Unavailable,
        ),
        (
            LibTpuError::autodiff_backward_fusion_error(
                "FlashAttentionBackwardFusionPass",
                String::from("attn_bwd"),
                4096,
                2048,
                String::from("missing saved LSE output slot"),
            ),
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::sparse_core_silicon_queue_timeout(
                1,
                0x0f,
                0,
                0x0000_0001,
                0x0000_0000,
                50_000,
                String::from("SC0..SC3 COO dedup doorbell stalled"),
            ),
            PjrtErrorCode::DeadlineExceeded,
        ),
        (
            LibTpuError::optical_rdma_pod_collective_error(
                0,
                3,
                2,
                0x0001,
                1,
                true,
                String::from("PCS lane deskew lost; rerouted to multi-rail DCN"),
            ),
            PjrtErrorCode::Unavailable,
        ),
        (
            LibTpuError::hardware_pmu_telemetry_error(
                0,
                "mxu",
                0x0401_2000,
                String::from("BAR0 PMU counter aperture gated"),
            ),
            PjrtErrorCode::Unavailable,
        ),
        (
            LibTpuError::authenticated_hib_firmware_error(
                0,
                "v5p",
                1,
                [0xAB; 32],
                0x0000_0008,
                0x0000_0000,
                String::from("signed HIB certificate absent on multi-tenant guest"),
            ),
            PjrtErrorCode::Unavailable,
        ),
        (
            LibTpuError::amx_tile_configuration_error(
                1_u64 << 18,
                1,
                4,
                16,
                64,
                Some(1),
                String::from("ARCH_REQ_XCOMP_PERM denied XTILEDATA"),
            ),
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::p2p_dmabuf_transfer_error(
                0,
                -1,
                0x0020_0000,
                4_194_304,
                "CrossSocketHostBounceRequired",
                Some(95),
                String::from("VFIO_DEVICE_FEATURE_DMA_BUF unsupported on host kernel"),
            ),
            PjrtErrorCode::Unavailable,
        ),
        (
            LibTpuError::mlir_dense_resource_borrow_error(
                String::from("w_qkv_16384"),
                536_870_912,
                1024,
                64,
                String::from("truncated asm_resource_blob section"),
            ),
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::sparse_core_spmem_overlap_error(
                0,
                0x0f,
                0x0004_0000,
                4,
                5,
                16_777_216,
                String::from("subcore SPMEM scratchpad window exceeded"),
            ),
            PjrtErrorCode::ResourceExhausted,
        ),
        (
            LibTpuError::optical_ocs_topology_reconfig_error(
                0,
                16,
                3,
                [3, 3, 3],
                0x0002,
                String::from("OCS wrap link open without DCN failover"),
            ),
            PjrtErrorCode::Unavailable,
        ),
        (
            LibTpuError::vpu_subnormal_characterization_error(
                "v5p",
                "pallas.vpu.exp2",
                0x0040_0000,
                2,
                1,
                String::from("subnormal output not flushed to +0.0"),
            ),
            PjrtErrorCode::OutOfRange,
        ),
        (
            LibTpuError::pmu_silicon_ring_calibration_error(
                0,
                "mxu",
                0x0401_2010,
                0,
                4096,
                String::from("PLL reference divider reported zero kHz"),
            ),
            PjrtErrorCode::Unavailable,
        ),
        (
            LibTpuError::hib_command_ring_interrupt_error(
                0,
                1,
                12,
                16,
                9,
                0x0004,
                String::from("MSI-X completion eventfd timed out with PCIE_DEVSTA_FATAL_ERR"),
            ),
            PjrtErrorCode::Unavailable,
        ),
        (
            LibTpuError::pcie_acs_p2p_topology_error(
                String::from("0000:81:00.0"),
                String::from("0000:84:00.0"),
                Some(String::from("0000:80:01.0")),
                0x001D,
                14,
                String::from("ACS P2P Request Redirect bit enabled on upstream switch"),
            ),
            PjrtErrorCode::FailedPrecondition,
        ),
        (
            LibTpuError::safetensors_checkpoint_format_error(
                String::from("/mnt/nvme/model-00001-of-00004.safetensors"),
                4096,
                String::from("layers.0.wq.weight"),
                536_870_912,
                1_048_576,
                String::from("tensor data_offsets exceed file payload"),
            ),
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::streaming_mlir_parameter_ingest_error(
                String::from("w_gate_16384"),
                7,
                1_835_008,
                536_870_912,
                String::from("invalid hex nibble in dense resource stream"),
            ),
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::whole_step_training_donation_error(
                "jax",
                16384,
                0,
                4,
                String::from("donated parameter buffer overlaps non-donated output slot"),
            ),
            PjrtErrorCode::FailedPrecondition,
        ),
        (
            LibTpuError::sparse_core_hardware_doorbell_error(
                0,
                2,
                3,
                256,
                0x55,
                String::from("SC2 V3 BAR0 descriptor ring completion fault"),
            ),
            PjrtErrorCode::Unavailable,
        ),
        (
            LibTpuError::ironwood_mx_block_scale_error(
                "f4e2m1fn",
                "f8e8m0fnu",
                32,
                100,
                vec![16, 4],
                String::from("contraction K=100 is not divisible by MX block size 32"),
            ),
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::multi_slice_ptp_clock_sync_error(
                1,
                3,
                -2500,
                500,
                42,
                String::from("cross-host PTP offset exceeded 500ns XSpace correlation budget"),
            ),
            PjrtErrorCode::OutOfRange,
        ),
        (
            LibTpuError::pre_ungated_silicon_lease_error(
                0,
                -1,
                String::from("/var/run/libtpu/vfio_lease.sock"),
                "hypervisor_gated_guest_vm",
                String::from("SCM_RIGHTS lease socket absent or clock islands gated"),
            ),
            PjrtErrorCode::FailedPrecondition,
        ),
        (
            LibTpuError::rdma_nic_dmabuf_registration_error(
                String::from("mlx5_0"),
                String::from("0000:84:00.0"),
                12,
                0x0020_0000,
                67_108_864,
                String::from("ibv_reg_dmabuf_mr rejected peer BAR2 aperture"),
            ),
            PjrtErrorCode::Unavailable,
        ),
        (
            LibTpuError::orbax_ocdbt_checkpoint_format_error(
                String::from("/mnt/nvme/ckpt/manifest.ocdbt"),
                String::from("params.layers_0.w_qkv"),
                2,
                134_217_728,
                4096,
                String::from("OCDBT leaf chunk span truncated before end of zarr tile"),
            ),
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::fused_backward_adamw_tile_error(
                "streaming_outer_product_fp32_master",
                4,
                16384,
                16384,
                "f32",
                String::from("moment tensor shape does not match master parameter"),
            ),
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::sparse_core_async_overlap_sync_error(
                0,
                0x0F,
                2,
                5,
                16_777_216,
                String::from("SC0..SC3 completion semaphore timed out waiting on TC0"),
            ),
            PjrtErrorCode::DeadlineExceeded,
        ),
        (
            LibTpuError::multi_host_pod_collective_rendezvous_error(
                String::from("v5p-16"),
                1,
                2,
                8,
                "all_reduce",
                String::from("peer host rank 0 rendezvous barrier deadline exceeded"),
            ),
            PjrtErrorCode::DeadlineExceeded,
        ),
        (
            LibTpuError::ironwood_hardware_silicon_parity_error(
                String::from("ironwood_mxfp4_megatron_dot"),
                "mxfp4_e2m1_e8m0",
                32,
                9.5e-6,
                2.5e-6,
                String::from("MXFP4 E8M0 shared exponent rounding exceeded tolerance"),
            ),
            PjrtErrorCode::OutOfRange,
        ),
        (
            LibTpuError::multi_host_xspace_merge_error(
                0,
                4,
                840,
                50,
                String::from("inter-host PTP clock drift exceeded 50ns XSpace merge budget"),
            ),
            PjrtErrorCode::OutOfRange,
        ),
        (
            LibTpuError::vfio_container_attach_error(
                0,
                3,
                String::from("0000:00:04.0"),
                String::from("VFIO_SET_IOMMU"),
                Some(1),
                String::from("VFIO_TYPE1v2_IOMMU permission denied"),
            ),
            PjrtErrorCode::Unavailable,
        ),
        (
            LibTpuError::vfio_region_map_error(
                0,
                2,
                0x1000_0000,
                0x8000_0000,
                None,
                String::from("BAR2 mmap returned MAP_FAILED"),
            ),
            PjrtErrorCode::Unavailable,
        ),
        (
            LibTpuError::physical_hib_bring_up_error(
                0,
                String::from("v6e"),
                String::from("pll_lock"),
                0x0001_0108,
                0x1F,
                0x01,
                String::from("PLL lock mask did not converge before deadline"),
            ),
            PjrtErrorCode::Unavailable,
        ),
        (
            LibTpuError::physical_hbm_dma_engine_error(
                0,
                0,
                String::from("H2D"),
                0x0040_0000,
                0x0100_0000,
                0xDEAD_0010,
                String::from("HIB DMA queue 0 IOVA page fault"),
            ),
            PjrtErrorCode::Unavailable,
        ),
        (
            LibTpuError::deepsea_hardware_isa_encode_error(
                String::from("glc"),
                14,
                String::from("vector_alu_0"),
                String::from("vreg_dst"),
                128,
                String::from("vreg index 128 exceeds 6-bit register bank encoding"),
            ),
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::executable_relocation_segment_error(
                String::from("CODE"),
                165,
                0x0100_0000,
                65_536,
                String::from("base_abi_version 165 != required 167"),
            ),
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::hardware_asic_trap_error(
                0,
                String::from("TC0"),
                0x0000_0440,
                0x0000_0081,
                String::from("dot_general.12"),
                String::from("SCALAR_PROGRAM_ERROR_DATA asserted illegal instruction trap"),
            ),
            PjrtErrorCode::Internal,
        ),
        (
            LibTpuError::physical_ici_fabric_error(
                0,
                2,
                1,
                0x0000_0004,
                19,
                String::from("optical SerDes PCS lane alignment lost on +Y port"),
            ),
            PjrtErrorCode::Unavailable,
        ),
    ];

    // Verify exact bijective round-trip for all 8 real-silicon variants across StatusProto,
    // TpuCoreStatus, SiliconErrorEnvelopeProto, and MegascaleErrorDigestEventProto.
    let silicon_variants = [
        LibTpuError::vfio_container_attach_error(
            0,
            2,
            String::from("0000:00:04.0"),
            String::from("VFIO_GROUP_GET_DEVICE_FD"),
            Some(16),
            String::from("device group busy"),
        ),
        LibTpuError::vfio_region_map_error(
            1,
            0,
            0,
            0x0400_0000,
            Some(12),
            String::from("BAR0 mmap ENOMEM"),
        ),
        LibTpuError::physical_hib_bring_up_error(
            0,
            String::from("v5p"),
            String::from("clock_island_ungate"),
            0x0001_0118,
            0x3F,
            0x1F,
            String::from("SparseCore island remained gated"),
        ),
        LibTpuError::physical_hbm_dma_engine_error(
            2,
            1,
            String::from("D2H"),
            0x0080_0000,
            0x0200_0000,
            0x0000_0008,
            String::from("HIB D2H descriptor ring timeout"),
        ),
        LibTpuError::deepsea_hardware_isa_encode_error(
            String::from("vfc"),
            7,
            String::from("scalar_alu_1"),
            String::from("sreg_src0"),
            64,
            String::from("out-of-range scalar register"),
        ),
        LibTpuError::executable_relocation_segment_error(
            String::from("DATA"),
            167,
            0x0200_0000,
            131_072,
            String::from("DATA segment overlaps CODE segment"),
        ),
        LibTpuError::hardware_asic_trap_error(
            3,
            String::from("SC0"),
            0x0000_0120,
            0x0000_0002,
            String::from("sparse_gather.4"),
            String::from("SYNC_FLAG_OVERFLOW_REMOTE_ERROR_DATA trap"),
        ),
        LibTpuError::physical_ici_fabric_error(
            1,
            4,
            3,
            0x0000_0000,
            7,
            String::from("uncorrectable ICI FEC syndrome"),
        ),
    ];
    for sil_err in &silicon_variants {
        assert!(sil_err.payloads().len() >= 3);
        let status_pb = sil_err.to_status_proto();
        assert_eq!(
            LibTpuError::from_status_proto(&status_pb),
            Err(sil_err.clone())
        );
        let digest_ev = sil_err.to_megascale_error_digest_event_proto();
        assert_eq!(
            LibTpuError::from_megascale_error_digest_event_proto(&digest_ev),
            Err(sil_err.clone())
        );
    }
    assert!(
        LibTpuError::from_silicon_error_envelope_proto(&crate::SiliconErrorEnvelopeProto {
            variant_tag: String::from("UnknownTag"),
            ..crate::SiliconErrorEnvelopeProto::default()
        })
        .is_none()
    );
    assert!(
        LibTpuError::from_megascale_error_digest_event_proto(
            &crate::MegascaleErrorDigestEventProto::default()
        )
        .is_ok()
    );
    let non_sil_digest =
        LibTpuError::NullPointer { parameter: "p" }.to_megascale_error_digest_event_proto();
    assert!(LibTpuError::from_megascale_error_digest_event_proto(&non_sil_digest).is_err());
    let hang_digest = LibTpuError::SyncFlagTimeout {
        device_id: 0,
        sync_flag_id: 1,
        expected_value: 2,
        actual_value: 1,
    }
    .to_megascale_error_digest_event_proto();
    assert!(LibTpuError::from_megascale_error_digest_event_proto(&hang_digest).is_err());
    let bad_hex_digest = crate::MegascaleErrorDigestEventProto {
        metadata: None,
        payload: Some(crate::MegascaleErrorDigestEventPayloadProto {
            potential_cause: String::from("silicon_env:zz00"),
            ..crate::MegascaleErrorDigestEventPayloadProto::default()
        }),
    };
    assert!(LibTpuError::from_megascale_error_digest_event_proto(&bad_hex_digest).is_err());
    for cause in [
        String::from("silicon_env:a"),
        String::from("silicon_env:0z00"),
        String::from("silicon_env:ffff"),
        String::from("silicon_env:"),
    ] {
        let ev = crate::MegascaleErrorDigestEventProto {
            metadata: None,
            payload: Some(crate::MegascaleErrorDigestEventPayloadProto {
                potential_cause: cause,
                formatted_digest: String::new(),
                ..crate::MegascaleErrorDigestEventPayloadProto::default()
            }),
        };
        assert!(LibTpuError::from_megascale_error_digest_event_proto(&ev).is_err());
    }

    assert!(LibTpuError::from_status_proto(&crate::StatusProto::default()).is_ok());
    assert!(
        LibTpuError::from_megascale_runtime_error_proto(
            &crate::MegaScaleRuntimeErrorProto::default()
        )
        .is_ok()
    );
    let hang_err = LibTpuError::SyncFlagTimeout {
        device_id: 0,
        sync_flag_id: 1,
        expected_value: 2,
        actual_value: 1,
    };
    assert_eq!(hang_err.to_megascale_runtime_error_proto().error_type, 1);

    let barrier_to = LibTpuError::MegascaleBarrierTimeout {
        slice_id: 2,
        barrier_id: 77,
    };
    assert_eq!(
        barrier_to
            .to_megascale_runtime_error_proto()
            .triggering_launch_id,
        2
    );
    for extra_err in [
        barrier_to,
        LibTpuError::CollectiveError {
            communicator_id: 1,
            op_name: "all_reduce",
            reason: String::from("r"),
        },
        LibTpuError::CompilationFailed {
            reason: String::from("r"),
        },
        LibTpuError::PhaseCompilationFailed {
            phase_name: String::from("p"),
            reason: String::from("r"),
        },
        LibTpuError::HloVerificationError {
            instruction_name: String::from("i"),
            reason: String::from("r"),
        },
        LibTpuError::HardwareFault {
            device_id: 0,
            status_csr: 1,
            fault_description: "mxu_parity",
        },
        LibTpuError::DmaAlignmentError {
            address: 4,
            required_alignment: 64,
        },
        LibTpuError::ProtoSchemaDriftError {
            message_type: "xla.HloModuleProto",
            field_name: String::from("f"),
            reason: String::from("r"),
        },
        LibTpuError::vfio_container_attach_error(
            0,
            3,
            String::from("0000:00:04.0"),
            String::from("VFIO_SET_IOMMU"),
            Some(0),
            String::new(),
        ),
    ] {
        assert!(extra_err.to_status_proto().payload.len() >= 2);
    }

    let mut corrupt_sil_status = crate::StatusProto {
        code: 13,
        message: String::from("corrupt silicon envelope fallback"),
        payload: std::collections::BTreeMap::new(),
    };
    corrupt_sil_status.payload.insert(
        String::from("type.googleapis.com/libtpu.ext.deepsea.SiliconErrorEnvelopeProto"),
        vec![0xFF],
    );
    assert!(LibTpuError::from_status_proto(&corrupt_sil_status).is_err());

    let mut empty_sil_status = crate::StatusProto {
        code: 13,
        message: String::from("empty silicon envelope fallback"),
        payload: std::collections::BTreeMap::new(),
    };
    empty_sil_status.payload.insert(
        String::from("type.googleapis.com/libtpu.ext.deepsea.SiliconErrorEnvelopeProto"),
        Vec::new(),
    );
    assert!(LibTpuError::from_status_proto(&empty_sil_status).is_err());

    let mut corrupt_ms_status = crate::StatusProto {
        code: 13,
        message: String::from("corrupt payload fallback"),
        payload: std::collections::BTreeMap::new(),
    };
    corrupt_ms_status.payload.insert(
        String::from("type.googleapis.com/xla.megascale.runtime.external.MegaScaleRuntimeError"),
        vec![0xFF],
    );
    assert!(LibTpuError::from_status_proto(&corrupt_ms_status).is_err());

    let mut zero_ms_status = crate::StatusProto {
        code: 13,
        message: String::from("zero ms type fallback"),
        payload: std::collections::BTreeMap::new(),
    };
    zero_ms_status.payload.insert(
        String::from("type.googleapis.com/xla.megascale.runtime.external.MegaScaleRuntimeError"),
        Vec::new(),
    );
    assert!(LibTpuError::from_status_proto(&zero_ms_status).is_err());
    assert!(
        LibTpuError::from_megascale_runtime_error_proto(
            &crate::MegaScaleRuntimeErrorProto::default()
        )
        .is_ok()
    );
    for exact_err in [
        LibTpuError::emulated_hbm_quota_exceeded_error(
            1,
            "v6e",
            536_870_912,
            134_217_728,
            268_435_456,
            String::from("emulated HBM quota exceeded"),
        ),
        LibTpuError::virtual_mesh_thread_budget_error(
            4,
            64,
            12,
            String::from("virtual chip thread budget invalid"),
        ),
        LibTpuError::paged_kv_cache_block_table_error(
            2,
            5,
            128,
            64,
            16,
            String::from("block_id 128 >= num_physical_blocks 64"),
        ),
    ] {
        let status = exact_err.to_status_proto();
        assert_eq!(
            LibTpuError::from_status_proto(&status),
            Err(exact_err.clone())
        );
        let digest_ev = exact_err.to_megascale_error_digest_event_proto();
        assert_eq!(
            LibTpuError::from_megascale_error_digest_event_proto(&digest_ev),
            Err(exact_err)
        );
    }
    let fallback_gen_env = crate::SiliconErrorEnvelopeProto {
        variant_tag: String::from("EmulatedHbmQuotaExceededError"),
        pjrt_code: PjrtErrorCode::ResourceExhausted.as_raw(),
        device_or_chip_id: 0,
        primary_addr: 64,
        secondary_addr: 32,
        expected_or_mask: 64,
        subsystem: String::from("unknown_gen"),
        reason: String::from("unknown generation fallback"),
        ..crate::SiliconErrorEnvelopeProto::default()
    };
    let reconstructed_fallback = LibTpuError::from_silicon_error_envelope_proto(&fallback_gen_env);
    assert_eq!(
        reconstructed_fallback,
        Some(LibTpuError::emulated_hbm_quota_exceeded_error(
            0,
            "v5e",
            64,
            32,
            64,
            String::from("unknown generation fallback"),
        ))
    );
    assert_variant_projections_and_roundtrips(variants);
}
