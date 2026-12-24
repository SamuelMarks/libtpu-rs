//! Unit tests for external error wrappers, typed ID constructors, and core [`LibTpuError`] variants.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports)]
use super::*;
use num_enum::FromPrimitive as _;

/// Verifies wrapper conversions, strongly-typed constructors, and core variant status-code projections.
#[test]
#[allow(clippy::too_many_lines)]
fn test_core_libtpu_error_variants_display_and_codes() {
    let invalid_utf8 = vec![0xff_u8, 0xfe_u8];
    let utf8_res = std::str::from_utf8(invalid_utf8.as_slice());
    assert!(utf8_res.is_err());
    if let Err(utf8_err) = utf8_res {
        let wrapper = Utf8ErrorWrapper::from(utf8_err);
        assert!(wrapper.source().is_none());
        let cloned_wrapper = wrapper.clone();
        assert_ne!(format!("{cloned_wrapper:?}"), "");
        let err_from_utf8 = LibTpuError::from(wrapper.clone());
        assert_eq!(err_from_utf8.error_code(), PjrtErrorCode::InvalidArgument);
        let named_utf8 = LibTpuError::InvalidUtf8Argument {
            parameter: "program",
            source: wrapper,
        };
        assert_eq!(named_utf8.error_code(), PjrtErrorCode::InvalidArgument);
        assert_ne!(named_utf8.to_string(), "");
    }

    let prost_dec_res = <u64 as prost::Message>::decode(&[0x80_u8][..]);
    assert!(prost_dec_res.is_err());
    if let Err(prost_dec_err) = prost_dec_res {
        let err = LibTpuError::from(prost_dec_err);
        assert_eq!(err.error_code(), PjrtErrorCode::InvalidArgument);
        assert_ne!(err.to_string(), "");
    }

    let mut zero_buf = [0_u8; 0];
    let mut zero_slice: &mut [u8] = &mut zero_buf;
    let prost_enc_res = <u64 as prost::Message>::encode(&1_u64, &mut zero_slice);
    assert!(prost_enc_res.is_err());
    if let Err(prost_enc_err) = prost_enc_res {
        let err = LibTpuError::from(prost_enc_err);
        assert_eq!(err.error_code(), PjrtErrorCode::Internal);
        assert_ne!(err.to_string(), "");
    }

    assert_eq!(
        LibtpuSdkErrorCode::from_primitive(999),
        LibtpuSdkErrorCode::Internal
    );
    assert_eq!(i32::from(LibtpuSdkErrorCode::Ok), 0);
    assert_eq!(i32::from(PjrtErrorCode::Ok), 0);
    assert_eq!(
        LibTpuError::device_not_found(crate::types::DeviceId(7)),
        LibTpuError::DeviceNotFound { device_id: 7 }
    );
    assert_eq!(
        LibTpuError::memory_space_not_found(crate::types::MemorySpaceId(3)),
        LibTpuError::MemorySpaceNotFound { memory_id: 3 }
    );
    assert_eq!(
        LibTpuError::invalid_device_address(crate::types::DeviceAddress(0x1000)),
        LibTpuError::InvalidDeviceAddress { address: 0x1000 }
    );
    assert_eq!(
        LibTpuError::out_of_memory(crate::types::ByteSize(512), crate::types::ByteSize(256)),
        LibTpuError::OutOfMemory {
            requested_bytes: 512,
            available_bytes: 256
        }
    );
    assert_eq!(
        LibTpuError::buffer_deleted(crate::types::BufferId(11)),
        LibTpuError::BufferDeleted { buffer_id: 11 }
    );
    assert_eq!(
        LibTpuError::alias_already_fulfilled(crate::types::BufferId(12)),
        LibTpuError::AliasAlreadyFulfilled { buffer_id: 12 }
    );
    assert_eq!(
        LibTpuError::executable_deleted(crate::types::ExecutableId(13)),
        LibTpuError::ExecutableDeleted { executable_id: 13 }
    );
    assert_eq!(
        LibTpuError::host_not_found(crate::types::HostId(14)),
        LibTpuError::HostNotFound { host_id: 14 }
    );
    assert_eq!(
        LibTpuError::event_error(crate::types::EventId(15), String::from("ev_err")),
        LibTpuError::EventError {
            event_id: 15,
            reason: String::from("ev_err")
        }
    );
    assert_eq!(
        LibTpuError::callback_not_found(crate::types::CallbackId(16)),
        LibTpuError::CallbackNotFound { callback_id: 16 }
    );
    assert_eq!(
        LibTpuError::collective_error(
            crate::types::CommunicatorId(17),
            "AllReduce",
            String::from("comm_err")
        ),
        LibTpuError::CollectiveError {
            communicator_id: 17,
            op_name: "AllReduce",
            reason: String::from("comm_err")
        }
    );

    let variants: Vec<(LibTpuError, PjrtErrorCode)> = vec![
        (
            LibTpuError::NullPointer { parameter: "args" },
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::InvalidStructSize {
                struct_name: "PJRT_Client_Create_Args",
                expected_min: 32,
                actual: 8,
            },
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::StructSizeMismatch {
                struct_name: "PJRT_Client_Create_Args",
                expected: 72,
                actual: 8,
            },
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::InvalidArgument {
                parameter: "device_id",
                reason: String::from("negative"),
            },
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::InvalidElementType { raw_type: -1 },
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::InvalidDimension {
                index: 0,
                value: -1,
            },
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::InvalidMemoryKind {
                kind: String::from("bad_kind"),
            },
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::DmaAlignmentError {
                address: 0x1003,
                required_alignment: 4096,
            },
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::DmaMappingNotFound {
                host_address: 0x2000,
            },
            PjrtErrorCode::NotFound,
        ),
        (
            LibTpuError::AliasAlreadyFulfilled { buffer_id: 99 },
            PjrtErrorCode::FailedPrecondition,
        ),
        (
            LibTpuError::VfioIommuError {
                group_id: 1,
                reason: String::from("iommu fault"),
            },
            PjrtErrorCode::Unavailable,
        ),
        (
            LibTpuError::EnvironmentParseError {
                variable: String::from("TPU_HOST_BOUNDS"),
                value: String::from("bad"),
                reason: String::from("expected 3 ints"),
            },
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::CollectiveError {
                communicator_id: 1,
                op_name: "AllReduce",
                reason: String::from("timeout"),
            },
            PjrtErrorCode::Internal,
        ),
        (
            LibTpuError::MegascaleBarrierTimeout {
                slice_id: 0,
                barrier_id: 42,
            },
            PjrtErrorCode::DeadlineExceeded,
        ),
        (
            LibTpuError::ProfilerStateError {
                expected_state: "Active",
                actual_state: "Inactive",
            },
            PjrtErrorCode::FailedPrecondition,
        ),
        (
            LibTpuError::InternalError {
                context: String::from("invariant"),
            },
            PjrtErrorCode::Internal,
        ),
        (
            LibTpuError::NumericOverflow {
                context: "shape_multiply",
            },
            PjrtErrorCode::OutOfRange,
        ),
        (
            LibTpuError::UnsupportedApiVersion {
                requested_major: 1,
                requested_minor: 0,
                supported_major: 0,
                supported_minor: 116,
            },
            PjrtErrorCode::Unimplemented,
        ),
        (
            LibTpuError::DeviceNotFound { device_id: 42 },
            PjrtErrorCode::NotFound,
        ),
        (
            LibTpuError::DeviceNotAddressable {
                device_id: 7,
                process_index: 1,
            },
            PjrtErrorCode::FailedPrecondition,
        ),
        (
            LibTpuError::DevicePoisoned {
                device_id: 0,
                launch_id: 7,
                reason: String::from("poisoned"),
            },
            PjrtErrorCode::Internal,
        ),
        (
            LibTpuError::ChipNotFound { x: 1, y: 2, z: 3 },
            PjrtErrorCode::NotFound,
        ),
        (
            LibTpuError::HostNotFound { host_id: 2 },
            PjrtErrorCode::NotFound,
        ),
        (
            LibTpuError::MemorySpaceNotFound { memory_id: 99 },
            PjrtErrorCode::NotFound,
        ),
        (
            LibTpuError::OutOfMemory {
                requested_bytes: 1024,
                available_bytes: 512,
            },
            PjrtErrorCode::ResourceExhausted,
        ),
        (
            LibTpuError::DmaMappingFailed {
                host_address: 0x1000,
                size: 4096,
                reason: String::from("unaligned"),
            },
            PjrtErrorCode::ResourceExhausted,
        ),
        (
            LibTpuError::BufferDeleted { buffer_id: 10 },
            PjrtErrorCode::FailedPrecondition,
        ),
        (
            LibTpuError::ExecutableDeleted { executable_id: 20 },
            PjrtErrorCode::FailedPrecondition,
        ),
        (
            LibTpuError::InvalidShape {
                reason: String::from("bad rank"),
            },
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::UnsupportedElementType { raw_type: -1 },
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::ProtobufDecodeError {
                message_type: "HloModuleProto",
                reason: String::from("truncated varint"),
            },
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::ProtobufEncodeError {
                message_type: "XSpace",
                reason: String::from("size overflow"),
            },
            PjrtErrorCode::Internal,
        ),
        (
            LibTpuError::ProtoSchemaDriftError {
                message_type: "xla.TileProto",
                field_name: String::from("dimensions"),
                reason: String::from("tag mismatch"),
            },
            PjrtErrorCode::Internal,
        ),
        (
            LibTpuError::HloParseError {
                line: 1,
                column: 5,
                reason: String::from("missing ENTRY"),
            },
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::InvalidCompilationPhase {
                phase_name: String::from("bad_phase"),
            },
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::EventFdError {
                operation: "eventfd",
                errno: 24,
                message: String::from("EMFILE"),
            },
            PjrtErrorCode::Unavailable,
        ),
        (
            LibTpuError::IntegerOverflow {
                context: "cost_flops",
            },
            PjrtErrorCode::OutOfRange,
        ),
        (
            LibTpuError::StableHloParseError {
                reason: String::from("invalid mlir op"),
            },
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::CompilationFailed {
                reason: String::from("syntax error"),
            },
            PjrtErrorCode::Internal,
        ),
        (
            LibTpuError::PhaseCompilationFailed {
                phase_name: String::from("layout_assignment"),
                reason: String::from("incompatible tile"),
            },
            PjrtErrorCode::Internal,
        ),
        (
            LibTpuError::SerializationFailed {
                reason: String::from("io error"),
            },
            PjrtErrorCode::Internal,
        ),
        (
            LibTpuError::DeserializationFailed {
                reason: String::from("bad magic"),
            },
            PjrtErrorCode::Internal,
        ),
        (
            LibTpuError::InvalidExecutableFormat {
                reason: String::from("CRC mismatch"),
            },
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::ExecutionFailed {
                device_id: 0,
                reason: String::from("halt"),
            },
            PjrtErrorCode::Internal,
        ),
        (
            LibTpuError::TransferFailed {
                direction: "H2D",
                reason: String::from("dma timeout"),
            },
            PjrtErrorCode::Internal,
        ),
        (
            LibTpuError::StreamOverflow {
                attempted_bytes: 128,
                remaining_bytes: 64,
            },
            PjrtErrorCode::OutOfRange,
        ),
        (
            LibTpuError::AsyncTransferError {
                buffer_index: 2,
                reason: String::from("aborted"),
            },
            PjrtErrorCode::Internal,
        ),
        (
            LibTpuError::AliasBufferAlreadyFulfilled { buffer_id: 88 },
            PjrtErrorCode::FailedPrecondition,
        ),
        (
            LibTpuError::EventError {
                event_id: 5,
                reason: String::from("aborted"),
            },
            PjrtErrorCode::Internal,
        ),
        (
            LibTpuError::EventFailed {
                reason: String::from("failed"),
            },
            PjrtErrorCode::Internal,
        ),
        (
            LibTpuError::HardwareIoError {
                operation: "open",
                errno: 2,
                message: String::from("ENOENT"),
            },
            PjrtErrorCode::Unavailable,
        ),
        (
            LibTpuError::IoctlFailed {
                request: 0x4020_dc08,
                errno: 22,
                message: String::from("EINVAL"),
            },
            PjrtErrorCode::Unavailable,
        ),
        (
            LibTpuError::MmioOutOfBounds {
                bar_index: 0,
                offset: 0x10_0000,
                size: 8,
            },
            PjrtErrorCode::OutOfRange,
        ),
        (
            LibTpuError::ProfilerNotActive,
            PjrtErrorCode::FailedPrecondition,
        ),
        (
            LibTpuError::ProfilerAlreadyActive,
            PjrtErrorCode::AlreadyExists,
        ),
        (
            LibTpuError::EmbeddingEngineNotInitialized,
            PjrtErrorCode::FailedPrecondition,
        ),
        (
            LibTpuError::EmbeddingTableNotFound {
                table_name: String::from("vocab"),
            },
            PjrtErrorCode::NotFound,
        ),
        (
            LibTpuError::MetricNotFound {
                metric_name: String::from("bad_metric"),
            },
            PjrtErrorCode::NotFound,
        ),
        (
            LibTpuError::CallbackNotFound { callback_id: 404 },
            PjrtErrorCode::NotFound,
        ),
        (
            LibTpuError::TransformNotFound {
                transform_name: String::from("custom_pass"),
            },
            PjrtErrorCode::NotFound,
        ),
        (
            LibTpuError::ExtensionNotFound { extension_type: 99 },
            PjrtErrorCode::NotFound,
        ),
        (
            LibTpuError::LockPoisoned { resource: "client" },
            PjrtErrorCode::Internal,
        ),
        (
            LibTpuError::Utf8ConversionError {
                parameter: "metric_name",
            },
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::from(goblin::error::Error::Malformed(String::from("bad elf"))),
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::from(lexopt::Error::MissingValue {
                option: Some(String::from("--flag")),
            }),
            PjrtErrorCode::InvalidArgument,
        ),
        (
            object::File::parse(&b"bad"[..]).map_or_else(LibTpuError::from, |_| {
                LibTpuError::ObjectParseFailed(ObjectErrorWrapper(String::from("bad")))
            }),
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::from(gimli::Error::Io),
            PjrtErrorCode::InvalidArgument,
        ),
        (
            cpp_demangle::Symbol::new(&b"_Z"[..]).map_or_else(LibTpuError::from, |_| {
                LibTpuError::CppDemangleFailed(CppDemangleErrorWrapper(
                    cpp_demangle::error::Error::UnexpectedEnd,
                ))
            }),
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::from(std::io::Error::from_raw_os_error(2)),
            PjrtErrorCode::Unavailable,
        ),
        (
            LibTpuError::BinaryFormatError {
                reason: String::from("not an ELF64 binary"),
            },
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::UnimplementedOperation {
                operation: "custom",
            },
            PjrtErrorCode::Unimplemented,
        ),
        (
            LibTpuError::UnsupportedGeneration {
                raw_value: String::from("tpu_v99"),
            },
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::BufferShapeMismatch {
                expected_bytes: 256,
                actual_bytes: 128,
            },
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::OutOfDeviceMemory {
                requested: 1024,
                available: 512,
                memory_kind: "vmem",
            },
            PjrtErrorCode::ResourceExhausted,
        ),
        (
            LibTpuError::InvalidDeviceAddress {
                address: 0xDEAD_BEEF,
            },
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::SysfsDiscoveryFailed {
                path: String::from("/sys/class/accel"),
                reason: String::from("ENOENT"),
            },
            PjrtErrorCode::Unavailable,
        ),
        (
            LibTpuError::HardwareFault {
                device_id: 0,
                status_csr: 0x04,
                fault_description: "HBM_ECC_ERROR",
            },
            PjrtErrorCode::Internal,
        ),
        (
            LibTpuError::MlirParseError {
                line: 10,
                column: 4,
                reason: String::from("unexpected token"),
            },
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::MlirBytecodeDecodeError {
                offset: 64,
                section_id: 4,
                reason: "truncated section",
            },
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::HloVerificationError {
                instruction_name: String::from("dot.1"),
                reason: String::from("contracting dim mismatch"),
            },
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::LayoutAssignmentError {
                shape_summary: String::from("f32[8,128]"),
                reason: "invalid minor_to_major permutation",
            },
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::ElfInspectionError {
                reason: String::from("missing .dynsym"),
            },
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::DwarfCfiParseError {
                offset: 0x20,
                reason: "invalid CIE version",
            },
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::BrotliDecompressionError {
                resource_name: String::from("vfc_pf_csrs.br"),
                reason: String::from("corrupt stream"),
            },
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::IoError {
                operation: "mmap",
                reason: String::from("EPERM"),
            },
            PjrtErrorCode::Unavailable,
        ),
        (
            prost_reflect::DescriptorPool::decode(&b"\x80"[..]).map_or_else(
                LibTpuError::from,
                |_| {
                    LibTpuError::ProstReflectDescriptorFailed(ProstReflectErrorWrapper(
                        String::from("bad pool"),
                    ))
                },
            ),
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::SyncFlagTimeout {
                device_id: 0,
                sync_flag_id: 3,
                expected_value: 2,
                actual_value: 1,
            },
            PjrtErrorCode::DeadlineExceeded,
        ),
        (
            LibTpuError::HostCommandError {
                opcode: 3,
                continuation_id: 99,
                reason: String::from("callback failed"),
            },
            PjrtErrorCode::Internal,
        ),
        (
            LibTpuError::RegisterAllocationFailed {
                reg_class: "VREG",
                requested: 128,
                capacity: 64,
            },
            PjrtErrorCode::ResourceExhausted,
        ),
        (
            LibTpuError::FfiBoundaryPanic {
                symbol: "GetPjrtApi",
                detail: String::from("unexpected panic"),
            },
            PjrtErrorCode::Internal,
        ),
        (
            LibTpuError::RegisterIndexOverflow {
                slot_index: 300,
                max_registers: 255,
            },
            PjrtErrorCode::ResourceExhausted,
        ),
        (
            LibTpuError::InvalidDimensionCount {
                num_dims: 16,
                max_dims: 8,
            },
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::BufferSizeMismatch {
                expected_bytes: 64,
                actual_bytes: 16,
            },
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::UnknownCompilationPhase {
                phase_name: String::from("unknown_phase"),
            },
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::InvalidTransportType { transport_type: 99 },
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::InvalidCallbackId { callback_id: -1 },
            PjrtErrorCode::NotFound,
        ),
        (
            LibTpuError::from(winnow::error::ContextError::new()),
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::HloLexerError {
                offset: 4,
                snippet: String::from("@bad"),
                reason: String::from("unexpected token"),
            },
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::UnexpectedToken {
                expected: String::from("identifier"),
                found: String::from("}"),
                line: 3,
                column: 12,
            },
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::UnexpectedEof {
                expected: String::from("closing brace '}'"),
                line: 10,
                column: 1,
            },
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::UndefinedSsaValue {
                name: String::from("%missing"),
                line: 5,
                column: 8,
            },
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::UndefinedAlias {
                alias: String::from("#unknown_attr"),
                line: 2,
                column: 4,
            },
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::DialectVerificationError {
                dialect: String::from("sdy"),
                op: String::from("manual_computation"),
                reason: String::from("missing manual_axes"),
                line: 6,
                column: 10,
            },
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::ShapeInferenceError {
                op: String::from("stablehlo.add"),
                reason: String::from("operand shape mismatch"),
                line: 4,
                column: 15,
            },
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::InvalidOpcode { raw_opcode: 0xff },
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::InvalidReductionOp { raw_op: 99 },
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::JsonSerializationError {
                target: "DynamicMessage",
                reason: String::from("invalid json"),
            },
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::emulated_hbm_quota_exceeded_error(
                0,
                "v5e",
                512 * 1024 * 1024,
                128 * 1024 * 1024,
                256 * 1024 * 1024,
                String::from("exceeds --xla_tpu_emulated_hbm_limit_mib=256"),
            ),
            PjrtErrorCode::ResourceExhausted,
        ),
        (
            LibTpuError::virtual_mesh_thread_budget_error(
                4,
                0,
                12,
                String::from("requested_threads_per_chip must be >= 1"),
            ),
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::paged_kv_cache_block_table_error(
                1,
                3,
                -1,
                64,
                16,
                String::from("negative physical KV block_id"),
            ),
            PjrtErrorCode::OutOfRange,
        ),
    ];
    assert_variant_projections_and_roundtrips(variants);
}

/// Verifies silicon diagnostic envelope encoding for empty reason and zero/non-zero `os_errno`.
#[test]
fn test_silicon_envelope_empty_reason_and_zero_errno_payloads() {
    let err_zero_errno = LibTpuError::vfio_container_attach_error(
        0,
        0,
        String::new(),
        String::new(),
        Some(0),
        String::new(),
    );
    assert!(err_zero_errno.payloads().len() >= 2);
    let err_nonzero_errno = LibTpuError::vfio_container_attach_error(
        1,
        2,
        String::from("0000:00:04.0"),
        String::from("VFIO_SET_IOMMU"),
        Some(1),
        String::from("denied"),
    );
    assert!(err_nonzero_errno.payloads().len() >= 2);
}
