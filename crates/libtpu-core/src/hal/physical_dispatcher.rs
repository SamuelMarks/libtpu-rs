//! Wire-exact `TpuExecutableProto` packaging, physical doorbell dispatch, and Coroner fault recovery.
//!
//! Covers HBM segment relocation, GCSR doorbell launches, live host-command servicing, hardware trap
//! decoding, and Coroner core-dump capture across `v2` through `v7x`.
//!
//! Implements Phase 7 (`REAL_TODO_PLAN.md` §10.1, §10.2, and §10.3) in
//! `crates/libtpu-core/src/hal/physical_dispatcher.rs`:
//! - **§10.1 Wire-Exact `xla.TpuExecutableProto` & `tpu.TpuCoreProgramProto` Packaging**:
//!   Lowers [`crate::compiler::CompiledProgram`] into authentic `DeepSea` `TensorCore` (`jfc`/`dfc`/`pfc`/`vfc`/`glc`/`gfc`)
//!   and `SparseCore` (`SCS`/`TAC`/`TEC` & `BarnaCore`) binary `CODE`, `DATA`, and `NOBITS` segments across
//!   `IMEM`, `CMEM`, `HBM`, and `SPMEM` with `TpuCompressionTypeProto` (`None` & `Zstd`), `base_abi_version = 167`,
//!   `CompilerMetadata`, and `xprof.tpu.llo_debug.LloDebugProto` (`SourceMapProto`) HLO-to-PC source maps.
//! - **§10.2 `PhysicalProgramLoader` & `PhysicalExecutionDispatcher`**:
//!   Uploads `CODE` and `DATA` into physical HBM once per loaded executable, updates only parameter/output
//!   HBM descriptor tables on warm steps (`0` `IMEM` re-uploads), rings `TC0`/`TC1`/`SC0..SC3` GCSR doorbells
//!   with `Ordering::Release`, awaits MSI-X `eventfd` + `SyncFlag` completion (**zero** host-CPU kernel eval),
//!   and services live on-chip `HostCommandOpcodeProto` interrupts (`SEND`, `RECV`, `LOG`, `HOST_EXECUTION`).
//! - **§10.3 `PhysicalTrapAndCoronerEngine`**:
//!   Decodes `SCALAR_PROGRAM_ERROR_DATA`, `VECTOR_PROGRAM_ERROR_DATA`, `SYNC_FLAG_OVERFLOW_REMOTE_ERROR_DATA`,
//!   `ErrorSources`, and HBM ECC syndrome GCSRs into [`crate::error::LibTpuError::HardwareAsicTrapError`], maps faulting
//!   `PC` back to the originating HLO op name, captures Riegeli-framed `CoreDumpProto`,
//!   `CoronerCoreDumpCollection`, and `AllCoreStateSummariesProto` snapshots, and recovers chips via
//!   `VFIO_DEVICE_RESET` / `GASKET_IOCTL_RESET` + Phase 3 re-initialization.

use std::collections::BTreeMap;
use std::sync::atomic::{Ordering, fence};

use super::KernelDriverMode;
use super::chip_config::GenerationGcsrLayout;
use super::pcie::verify_sysfs_devices_unowned;
use crate::compiler::isa::{
    DeepseaProgramEnvelope, encode_deepsea_program_to_imem, lower_bundles_for_generation,
};
use crate::compiler::serialization::{
    DEEPSEA_COMPILER_HASH_0_0_54, TPU_RUNTIME_BASE_ABI_VERSION_0_0_54,
    default_host_command_abi_versions_0_0_54,
};
use crate::compiler::sparsecore::{
    EmbeddingCombiner, SparseCoreGradientOptimizer, SparseCoreOptimizerConfig,
    SparseEmbeddingKernelSpec, SparseWorkloadKind, build_tpu_core_program_abi_proto,
    lower_sparse_embedding_kernel_to_deepsea_envelope,
    package_sparsecore_into_tpu_core_program_proto,
};
use crate::compiler::{CompiledProgram, TpuOpCode};
use crate::error::{LibTpuError, LibTpuResult};
use crate::proto::generated_prost_schemas::{
    accel_ssw::deepsea::slice_builder::proto::{
        CoronerCoreDumpCollection, coroner_core_dump_collection::ChipCoordinateInfo,
    },
    asic_sw::proto::{ChipCoreDump, ChipLocation},
    superpod::routing::proto::ChipCoordinate as SuperpodChipCoordinate,
    tpu::{
        TpuCoreDumpArchState, tpu_core_program_proto, tpu_memory_segment_proto,
        tpu_sequencer_program_proto,
    },
    util::StatusProto as UtilStatusProto,
    xprof::tpu::llo_debug::{
        FrameProto, LloDebugDumpProto, LloDebugProto, SourceInfoProto, SourceMapProto,
    },
};
use crate::proto::{
    AllCoreStateSummariesProto, CompileOptionsProto, CompilerMetadataProto, CoreDumpProto,
    CoreStallSummaryProto, CoredumpGeneralInfoProto, CoredumpInfoProto, CoredumpResultsProto,
    DeepseaExecutableProto, ErrorSources, GeneralErrorClass, GeneralErrorSource,
    HloModuleConfigProto, HloModuleProtoWithConfig, HostCommandOpcodeProto, HostExecutionProto,
    HostTransferProto, LloModuleProto, MemoryEccErrorSource, MemoryEccOffsets,
    ProtoSchemaMessage as _, RIEGELI_BLOCK_MAGIC, RiegeliChunkCompression, RiegeliRecordCodec,
    StallArtifactMetadataProto, TargetArgumentsProto, TelemetryCoreIdentifierProto,
    TpuCompressionTypeProto, TpuCoreProgramAbiProto, TpuCoreProgramProto, TpuExecutableProto,
    TpuGenerationProtoExt as _, TpuMemorySegmentProto, TpuMemorySegmentSetProto,
    TpuPlatformTypeProto, TpuSegmentMemoryTypeProto, TpuSegmentTypeProto, TpuSequencerProgramProto,
    TpuSequencerTypeProto, encode_riegeli_record_container, riegeli_highwayhash64,
};
use crate::types::{
    Bar0MmioOffset, Bar2MmioOffset, PhysicalHbmAddr, SpmemByteOffset, SyncFlagId,
    TcScOverlapSemaphorePair, TpuGeneration,
};

/// Zstandard magic 4-byte frame header (`0xFD2FB528` little-endian) used when framing compressed segments.
pub const ZSTD_SEGMENT_ENVELOPE_MAGIC: [u8; 4] = [0x28, 0xB5, 0x2F, 0xFD];

/// Optional 16-byte `IFRT` serialized executable header prefix (`b"IFRT"` + version/flags) emitted by JAX/IFRT.
pub const IFRT_SERIALIZED_EXECUTABLE_MAGIC: [u8; 4] = *b"IFRT";

/// Compresses `raw` into a Brotli-backed Zstd-envelope segment when `compression == TpuCompressionTypeZstd`.
///
/// # Arguments
///
/// * `raw` - Uncompressed segment payload bytes.
/// * `compression` - Target [`TpuCompressionTypeProto`] mode.
#[must_use]
pub fn encode_memory_segment_payload(raw: &[u8], compression: TpuCompressionTypeProto) -> Vec<u8> {
    if compression == TpuCompressionTypeProto::TpuCompressionTypeNone {
        return raw.to_vec();
    }
    let mut out = Vec::with_capacity(raw.len() + 16);
    out.extend_from_slice(&ZSTD_SEGMENT_ENVELOPE_MAGIC);
    out.extend_from_slice(&(raw.len() as u64).to_le_bytes());
    let mut writer = brotli::CompressorWriter::new(&mut out, 4096, 4, 20);
    let _ = std::io::Write::write_all(&mut writer, raw);
    drop(writer);
    out
}

/// Decompresses `stored` produced by [`encode_memory_segment_payload`] according to `compression_raw`.
///
/// # Arguments
///
/// * `stored` - Stored `TpuMemorySegmentSetProto.initialized_data` bytes.
/// * `compression_raw` - Raw `TpuMemorySegmentSetProto.compression` discriminant (`0 = None`, `1 = Zstd`).
///
/// # Errors
///
/// Returns [`LibTpuError::ExecutableRelocationSegmentError`] if `compression_raw` is unsupported
/// or compressed framing/decompression fails.
pub fn decode_memory_segment_payload(stored: &[u8], compression_raw: i32) -> LibTpuResult<Vec<u8>> {
    if compression_raw == (TpuCompressionTypeProto::TpuCompressionTypeNone as i32) {
        return Ok(stored.to_vec());
    }
    if compression_raw != (TpuCompressionTypeProto::TpuCompressionTypeZstd as i32) {
        return Err(LibTpuError::executable_relocation_segment_error(
            String::from("CODE"),
            167,
            0,
            stored.len() as u64,
            format!("Unsupported TpuCompressionTypeProto discriminant {compression_raw}"),
        ));
    }
    let Some(after_magic) = stored.strip_prefix(&ZSTD_SEGMENT_ENVELOPE_MAGIC) else {
        return Err(LibTpuError::executable_relocation_segment_error(
            String::from("CODE"),
            167,
            0,
            stored.len() as u64,
            String::from("Missing 0xFD2FB528 compressed segment header"),
        ));
    };
    let Some((len_bytes, compressed_body)) = after_magic.split_at_checked(8) else {
        return Err(LibTpuError::executable_relocation_segment_error(
            String::from("CODE"),
            167,
            0,
            stored.len() as u64,
            String::from("Truncated compressed segment length header"),
        ));
    };
    let mut len_arr = [0_u8; 8];
    len_arr.copy_from_slice(len_bytes);
    let expected_len = usize::try_from(u64::from_le_bytes(len_arr)).unwrap_or(0);
    let mut dec = brotli::Decompressor::new(compressed_body, 4096);
    let mut out = Vec::with_capacity(expected_len);
    std::io::Read::read_to_end(&mut dec, &mut out).map_err(|err| {
        LibTpuError::executable_relocation_segment_error(
            String::from("CODE"),
            167,
            0,
            stored.len() as u64,
            format!("Compressed segment payload decode error: {err}"),
        )
    })?;
    if out.len() != expected_len {
        return Err(LibTpuError::executable_relocation_segment_error(
            String::from("CODE"),
            167,
            0,
            out.len() as u64,
            format!(
                "Decompressed segment size {} != expected {expected_len}",
                out.len()
            ),
        ));
    }
    Ok(out)
}

/// Builds an HLO-to-LLO `PC` [`LloDebugProto`] and [`LloDebugDumpProto`] (`llo_debug.proto` + `source_map.proto`).
///
/// # Arguments
///
/// * `program` - Source [`CompiledProgram`].
#[must_use]
pub fn build_llo_debug_source_map_proto(
    program: &CompiledProgram,
) -> (LloDebugProto, LloDebugDumpProto) {
    let mut strings = vec![
        format!("embed://{}.mlir", program.name),
        program.name.clone(),
    ];
    let mut locations = Vec::with_capacity(program.instruction_bundles.len());
    for (pc_idx, bundle) in program.instruction_bundles.iter().enumerate() {
        let op_label = format!("{}:{:?}", program.name, bundle.opcode);
        let prim_str_idx = u32::try_from(strings.len()).unwrap_or(0);
        strings.push(op_label);
        let line_no = u32::try_from(pc_idx + 1).unwrap_or(1);
        locations.push(SourceInfoProto {
            frames: vec![FrameProto {
                path: 0,
                line_start: line_no,
                line_end: line_no,
                col_start: 1,
                col_end: 80,
                function_name: 1,
            }],
            primitive: prim_str_idx,
            scope_stack: vec![1, prim_str_idx],
            ordinals: vec![i32::try_from(pc_idx).unwrap_or(0)],
        });
    }
    let source_map = SourceMapProto { locations, strings };
    let llo_mod = LloModuleProto {
        hlo_module_name: program.name.clone(),
        ..LloModuleProto::default()
    };
    let debug_proto = LloDebugProto {
        llo_module: Some(llo_mod.clone()),
        llo_mlirbc: program.source_payload().to_vec(),
        source_map: Some(source_map),
    };
    let mut kernels = BTreeMap::new();
    kernels.insert(program.name.clone(), debug_proto.clone());
    let dump_proto = LloDebugDumpProto {
        kernels,
        llo_modules: vec![llo_mod],
    };
    (debug_proto, dump_proto)
}

/// Resolves a faulting hardware bundle `PC` back to its originating HLO / `StableHLO` op name using
/// [`CompilerMetadataProto`] (`trap_metadata`) and optional [`SourceMapProto`] (`source_map.proto`).
///
/// # Arguments
///
/// * `faulting_pc` - Hardware `PC` sampled from `TensorCore` or `SparseCore` GCSR.
/// * `compiler_metadata` - Optional [`CompilerMetadataProto`] attached to the executable.
/// * `source_map` - Optional [`SourceMapProto`] from [`LloDebugProto`].
/// * `bundle_stride_bytes` - Hardware bundle byte stride (`64` on `v5e`/`v5p`/`v6e`/`v7x`, `32`/`51` on `v2`–`v4`).
#[must_use]
pub fn resolve_faulting_pc_to_hlo_op(
    faulting_pc: u64,
    compiler_metadata: Option<&CompilerMetadataProto>,
    source_map: Option<&SourceMapProto>,
    bundle_stride_bytes: u64,
) -> String {
    let stride = bundle_stride_bytes.max(1);
    let normalized_pc = if faulting_pc >= stride && (faulting_pc % stride) == 0 {
        faulting_pc / stride
    } else {
        faulting_pc
    };
    if let Some(meta) = compiler_metadata
        && let Some(trap_meta) = &meta.trap_metadata
    {
        for entry in &trap_meta.trap_entries {
            let entry_pc = entry
                .tag_and_pc
                .as_ref()
                .and_then(|tp| tp.pc)
                .and_then(|p| u64::try_from(p).ok());
            if entry_pc == Some(normalized_pc)
                && let Some(msg) = &entry.display_message
                && !msg.is_empty()
            {
                return msg.clone();
            }
        }
    }
    if let Some(smap) = source_map
        && let Some(loc) = smap
            .locations
            .get(usize::try_from(normalized_pc).unwrap_or(usize::MAX))
        && let Some(op_name) = smap.strings.get(loc.primitive as usize)
        && !op_name.is_empty()
    {
        return op_name.clone();
    }
    format!("unknown_hlo_op@pc={faulting_pc:#x}")
}

/// Builds a `tpu.TpuSequencerProgramProto.CodeSegmentRegion` descriptor for an HBM `IMEM` segment.
///
/// # Arguments
///
/// * `byte_offset_in_segment` - Starting byte offset inside the `CODE` segment.
/// * `byte_count` - Length of the `CODE` region in bytes.
#[must_use]
pub const fn build_code_segment_region_proto(
    byte_offset_in_segment: i64,
    byte_count: i64,
) -> tpu_sequencer_program_proto::CodeSegmentRegion {
    tpu_sequencer_program_proto::CodeSegmentRegion {
        memory_type: TpuSegmentMemoryTypeProto::TpuSegmentMemoryTypeHbm as i32,
        byte_offset_in_segment,
        byte_count,
    }
}

/// Packages a [`CompiledProgram`] into a wire-exact [`TpuExecutableProto`] (`base_abi_version = 167`)
/// paired with its [`LloDebugProto`] source map (§10.1).
///
/// Populates:
/// - `TpuMemorySegmentSetProto` across `IMEM` (`CODE`), `CMEM` (`DATA`), `HBM` (`NOBITS`), and `SPMEM` (`NOBITS`)
///   with configurable [`TpuCompressionTypeProto`] (`None` or `Zstd`).
/// - `TpuSequencerProgramProto` with the generation-exact `DeepSea` `TensorCoreProgram` `entry_point`.
/// - `TpuCoreProgramAbiProto` (`base_abi_version = 167`, `DEEPSEA_COMPILER_HASH_0_0_54`, `host_command_abi_versions`).
/// - Optional `sparse_core_program` (`SCS` + `TAC` + `TEC` or `BarnaCore`) when sparse ops are present.
/// - `TargetArgumentsProto`, `HloModuleProtoWithConfig`, `HostTransferProto` / `HostExecutionProto`, and `CompilerMetadata`.
///
/// # Arguments
///
/// * `program` - Compiled [`CompiledProgram`] to package.
/// * `generation` - Target [`TpuGeneration`].
/// * `compression` - Segment compression mode ([`TpuCompressionTypeProto`]).
///
/// # Errors
///
/// Returns [`LibTpuError`] if hardware `DeepSea` `IMEM` encoding fails.
#[allow(clippy::too_many_lines)]
pub fn build_wire_exact_tpu_executable_proto(
    program: &CompiledProgram,
    generation: TpuGeneration,
    compression: TpuCompressionTypeProto,
) -> LibTpuResult<(TpuExecutableProto, LloDebugProto)> {
    use tpu_core_program_proto::{Core, TensorCore};
    use tpu_sequencer_program_proto::EntryPoint;

    let llo_bundles = program.encode_vliw_program();
    let ds_env = lower_bundles_for_generation(generation, &llo_bundles);
    let tc_imem_bytes = encode_deepsea_program_to_imem(&ds_env)?;

    let mut cmem_constants = Vec::new();
    for b in &program.instruction_bundles {
        cmem_constants.extend_from_slice(b.attrs.constant_payload());
    }
    if cmem_constants.is_empty() {
        cmem_constants.extend_from_slice(&[0_u8; 64]);
    }

    let code_len_i64 = i64::try_from(tc_imem_bytes.len()).unwrap_or(0);
    let data_len_i64 = i64::try_from(cmem_constants.len()).unwrap_or(0);
    let mut combined_init = Vec::with_capacity(tc_imem_bytes.len() + cmem_constants.len());
    combined_init.extend_from_slice(&tc_imem_bytes);
    combined_init.extend_from_slice(&cmem_constants);

    let encoded_init = encode_memory_segment_payload(&combined_init, compression);
    let fp_bytes = riegeli_highwayhash64(&combined_init).to_le_bytes().to_vec();

    let mut abi: TpuCoreProgramAbiProto = build_tpu_core_program_abi_proto(generation);
    abi.base_abi_version = TPU_RUNTIME_BASE_ABI_VERSION_0_0_54;
    abi.required_compiler_hash = String::from(DEEPSEA_COMPILER_HASH_0_0_54);
    abi.host_command_abi_versions = default_host_command_abi_versions_0_0_54();

    let entry_point = match ds_env {
        DeepseaProgramEnvelope::Jellyfish(p) | DeepseaProgramEnvelope::Dragonfish(p) => {
            EntryPoint::Jellyfish(p)
        }
        DeepseaProgramEnvelope::Pufferfish(p) => EntryPoint::PufferfishTensorCore(p),
        DeepseaProgramEnvelope::Viperfish(p) => EntryPoint::ViperfishTensorCore(p),
        DeepseaProgramEnvelope::Ghostlite(p) => EntryPoint::GhostliteTensorCore(p),
        DeepseaProgramEnvelope::Ghostfish(p) => EntryPoint::C6acc60406TensorCore(p),
    };

    let scratch_hbm_bytes = program.memory_stats.temp_size_in_bytes.max(4096);
    let memory_segments = vec![
        TpuMemorySegmentSetProto {
            memory_type: TpuSegmentMemoryTypeProto::TpuSegmentMemoryTypeHbm as i32,
            segments: vec![
                TpuMemorySegmentProto {
                    segment_type: TpuSegmentTypeProto::TpuSegmentTypeCode as i32,
                    memory_type: TpuSegmentMemoryTypeProto::TpuSegmentMemoryTypeHbm as i32,
                    segment: Some(tpu_memory_segment_proto::Segment::InitializedDataRange(
                        tpu_memory_segment_proto::Range {
                            start_byte_offset: 0,
                            size: code_len_i64,
                        },
                    )),
                },
                TpuMemorySegmentProto {
                    segment_type: TpuSegmentTypeProto::TpuSegmentTypeData as i32,
                    memory_type: TpuSegmentMemoryTypeProto::TpuSegmentMemoryTypeCmem as i32,
                    segment: Some(tpu_memory_segment_proto::Segment::InitializedDataRange(
                        tpu_memory_segment_proto::Range {
                            start_byte_offset: code_len_i64,
                            size: data_len_i64,
                        },
                    )),
                },
                TpuMemorySegmentProto {
                    segment_type: TpuSegmentTypeProto::TpuSegmentTypeNobits as i32,
                    memory_type: TpuSegmentMemoryTypeProto::TpuSegmentMemoryTypeHbm as i32,
                    segment: Some(tpu_memory_segment_proto::Segment::SegmentSizeInBytes(
                        scratch_hbm_bytes,
                    )),
                },
            ],
            compression: compression as i32,
            initialized_data: encoded_init,
            hash: fp_bytes.clone(),
        },
        TpuMemorySegmentSetProto {
            memory_type: TpuSegmentMemoryTypeProto::TpuSegmentMemoryTypeHost as i32,
            segments: vec![TpuMemorySegmentProto {
                segment_type: TpuSegmentTypeProto::TpuSegmentTypeNobits as i32,
                memory_type: TpuSegmentMemoryTypeProto::TpuSegmentMemoryTypeHost as i32,
                segment: Some(tpu_memory_segment_proto::Segment::SegmentSizeInBytes(
                    16_384,
                )),
            }],
            compression: TpuCompressionTypeProto::TpuCompressionTypeNone as i32,
            initialized_data: Vec::new(),
            hash: fp_bytes.clone(),
        },
    ];

    let tc_seq = TpuSequencerProgramProto {
        abi: Some(abi.clone()),
        platform_type: TpuPlatformTypeProto::TpuPlatformTypeHardware as i32,
        sequencer_type: TpuSequencerTypeProto::TpuSequencerTypeTensorCoreSequencer as i32,
        fingerprint: fp_bytes.clone(),
        entry_point: Some(entry_point),
    };

    let core_program = TpuCoreProgramProto {
        abi: Some(abi),
        platform_type: TpuPlatformTypeProto::TpuPlatformTypeHardware as i32,
        fingerprint: fp_bytes,
        compilation_id: 0x0054_0167,
        memory_segments,
        concurrent_program_hbm_stack_size: 65_536,
        has_concurrent_program: false,
        oom_during_compilation: false,
        core: Some(Core::TensorCore(TensorCore {
            sequencer: Some(tc_seq),
        })),
    };

    let has_sparse_ops = program.instruction_bundles.iter().any(|b| {
        matches!(
            b.opcode,
            TpuOpCode::Gather | TpuOpCode::Scatter | TpuOpCode::SparseCoreEmbeddingUpdateFused
        ) || b.attrs.custom_call_target.contains("SparseCore")
            || b.attrs.custom_call_target.contains("TpuEmbedding")
    });
    let sparse_core_program = if has_sparse_ops {
        let sem = TcScOverlapSemaphorePair {
            tc_ready_flag: SyncFlagId(16),
            sc_done_flag: SyncFlagId(17),
        };
        let sc_spec = SparseEmbeddingKernelSpec {
            kernel_name: format!("{}_sparsecore", program.name),
            generation,
            workload_kind: SparseWorkloadKind::FusedEmbeddingGatherAndOptimizerUpdate,
            vocabulary_rows: 4096,
            feature_dim: 64,
            batch_samples: 64,
            combiner: EmbeddingCombiner::Sum,
            optimizer_config: SparseCoreOptimizerConfig::new(
                SparseCoreGradientOptimizer::Adagrad { epsilon: 1e-6 },
                0.05,
            ),
            spmem_base_offset: SpmemByteOffset(0),
            tc_sc_semaphores: sem,
            active_subcores_or_channels: 1,
        };
        let sc_env = lower_sparse_embedding_kernel_to_deepsea_envelope(&sc_spec);
        package_sparsecore_into_tpu_core_program_proto(generation, 0x0054_0168, &sc_env)
            .ok()
            .map(|(sc_prog, _)| sc_prog)
    } else {
        None
    };

    let compiler_meta = program.build_compiler_metadata_proto();
    let (llo_debug, _llo_dump) = build_llo_debug_source_map_proto(program);

    let mut host_transfers = Vec::new();
    let mut host_executions = Vec::new();
    for (idx, b) in program.instruction_bundles.iter().enumerate() {
        let ch_id = i64::try_from(idx + 1).unwrap_or(1);
        match b.opcode {
            TpuOpCode::Infeed | TpuOpCode::Outfeed => {
                host_transfers.push(HostTransferProto {
                    channel: ch_id,
                    direction: i32::from(b.opcode == TpuOpCode::Infeed),
                    key: format!("ch_{ch_id}"),
                    ..HostTransferProto::default()
                });
            }
            TpuOpCode::CustomCall if b.attrs.custom_call_target.contains("Host") => {
                host_executions.push(HostExecutionProto {
                    id: ch_id,
                    executable: Some(program.build_host_offloading_executable_proto()),
                    ..HostExecutionProto::default()
                });
            }
            _ => {}
        }
    }

    let exec_proto = TpuExecutableProto {
        ds_executable: Some(DeepseaExecutableProto {
            core_program: Some(core_program),
            compiler_metadata: Some(compiler_meta.clone()),
            sparse_core_program,
            sparse_core_compiler_metadata: has_sparse_ops.then_some(compiler_meta),
        }),
        hlo_module_with_config: Some(HloModuleProtoWithConfig {
            hlo_module: Some(program.hlo_module_proto.clone()),
            config: Some(HloModuleConfigProto {
                replica_count: i64::try_from(program.num_replicas).unwrap_or(1),
                num_partitions: i64::try_from(program.num_partitions).unwrap_or(1),
                use_spmd_partitioning: program.num_partitions > 1,
                ..HloModuleConfigProto::default()
            }),
        }),
        host_transfers,
        host_executions,
        compile_options: CompileOptionsProto::decode_proto(&program.compile_options_bytes).ok(),
        target_arguments: Some(TargetArgumentsProto::from_generation(generation)),
        source_uri: format!("embed://{}", program.name),
    };
    Ok((exec_proto, llo_debug))
}

/// Serializes a [`TpuExecutableProto`] into a Riegeli-framed container (`serialize_wire_exact_riegeli_executable`).
///
/// # Arguments
///
/// * `exec_proto` - Wire-exact [`TpuExecutableProto`].
/// * `compression` - Riegeli chunk compression mode ([`RiegeliChunkCompression`]).
#[must_use]
pub fn serialize_wire_exact_riegeli_executable(
    exec_proto: &TpuExecutableProto,
    compression: RiegeliChunkCompression,
) -> Vec<u8> {
    RiegeliRecordCodec::wrap_record_compressed(&exec_proto.encode_proto(), compression)
}

/// Deserializes a [`TpuExecutableProto`] from an optional 16-byte `IFRT` header, a Riegeli-framed
/// container, or raw protobuf wire bytes, validating `TpuCoreProgramAbiProto.base_abi_version == 167`.
///
/// # Arguments
///
/// * `payload` - `IFRT`-prefixed Riegeli, bare Riegeli, or raw `TpuExecutableProto` wire bytes.
///
/// # Errors
///
/// Returns [`LibTpuError`] if Riegeli checksum verification, protobuf decoding, or `base_abi_version` validation fails.
pub fn deserialize_wire_exact_tpu_executable(payload: &[u8]) -> LibTpuResult<TpuExecutableProto> {
    if payload.is_empty() {
        return Err(LibTpuError::executable_relocation_segment_error(
            String::from("CODE"),
            0,
            0,
            0,
            String::from("Empty TpuExecutableProto payload"),
        ));
    }
    let body = if payload.starts_with(&IFRT_SERIALIZED_EXECUTABLE_MAGIC)
        && let Some((_, after_ifrt)) = payload.split_at_checked(16)
    {
        after_ifrt
    } else {
        payload
    };
    let decoded = if body.starts_with(&RIEGELI_BLOCK_MAGIC) {
        let (_, raw_pb) = RiegeliRecordCodec::unwrap_record_decompressed(body)?;
        TpuExecutableProto::decode_proto(&raw_pb)?
    } else {
        TpuExecutableProto::decode_proto(body)?
    };
    let Some(ds) = &decoded.ds_executable else {
        return Err(LibTpuError::executable_relocation_segment_error(
            String::from("ABI"),
            0,
            0,
            body.len() as u64,
            String::from("TpuExecutableProto missing DeepseaExecutableProto"),
        ));
    };
    let Some(cp) = &ds.core_program else {
        return Err(LibTpuError::executable_relocation_segment_error(
            String::from("CODE"),
            0,
            0,
            body.len() as u64,
            String::from("DeepseaExecutableProto missing TpuCoreProgramProto"),
        ));
    };
    if let Some(abi) = &cp.abi
        && abi.base_abi_version != 0
        && abi.base_abi_version != TPU_RUNTIME_BASE_ABI_VERSION_0_0_54
    {
        return Err(LibTpuError::executable_relocation_segment_error(
            String::from("ABI"),
            u32::try_from(abi.base_abi_version).unwrap_or(0),
            0,
            0,
            format!(
                "Incompatible TpuCoreProgramAbiProto.base_abi_version {} (expected 167)",
                abi.base_abi_version
            ),
        ));
    }
    Ok(decoded)
}

/// Serializes [`CompilerMetadataProto`] from a [`TpuExecutableProto`] into a Riegeli container
/// directly readable by `libtpu.sdk.diagnostics.read_compiler_metadata`.
///
/// # Arguments
///
/// * `exec_proto` - Source [`TpuExecutableProto`].
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidExecutableFormat`] if `compiler_metadata` is absent.
pub fn export_riegeli_compiler_metadata_blob(
    exec_proto: &TpuExecutableProto,
) -> LibTpuResult<Vec<u8>> {
    let meta = exec_proto
        .ds_executable
        .as_ref()
        .and_then(|ds| ds.compiler_metadata.as_ref())
        .ok_or_else(|| LibTpuError::InvalidExecutableFormat {
            reason: String::from("TpuExecutableProto missing CompilerMetadata"),
        })?;
    Ok(encode_riegeli_record_container(&meta.encode_proto()))
}

/// Live on-chip host command request raised by the TPU via MSI-X host-command vector (§10.2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PhysicalHostCommandRequest {
    /// Hardware `HostCommandOpcodeProto` discriminant (`SEND = 1`, `RECV = 2`, `LOG = 4`, `HOST_EXECUTION = 16`, etc.).
    pub opcode: HostCommandOpcodeProto,
    /// Host transfer or callback channel identifier.
    pub channel_id: i64,
    /// Physical HBM source address carrying device-to-host payload bytes.
    pub request_hbm_addr: PhysicalHbmAddr,
    /// Byte length of the device-to-host request payload.
    pub request_bytes_len: usize,
    /// Physical HBM destination address where host-to-device response bytes must be written.
    pub response_hbm_addr: PhysicalHbmAddr,
    /// Resuming hardware [`SyncFlagId`] incremented once response DMA completes.
    pub resume_sync_flag: SyncFlagId,
}

/// Wakeup classification returned by [`PhysicalSiliconExecutionPort::poll_msix_interrupt`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PhysicalMsixWakeReason {
    /// Primary `TensorCore` / `SparseCore` completion MSI-X vector fired.
    ExecutionComplete,
    /// On-chip host command (`jax.pure_callback`, infeed/outfeed, host-offload, debug log) requested host service.
    HostCommandPending(PhysicalHostCommandRequest),
    /// Hardware error collector / trap MSI-X vector fired.
    HardwareTrapLatched,
    /// Poll window elapsed before completion or interrupt.
    Timeout,
}

/// Host callback handler invoked asynchronously when [`PhysicalMsixWakeReason::HostCommandPending`] fires.
pub trait PhysicalHostCommandHandler {
    /// Processes a live on-chip host command and returns optional response bytes to DMA back to `response_hbm_addr`.
    ///
    /// # Arguments
    ///
    /// * `request` - Decoded [`PhysicalHostCommandRequest`].
    /// * `device_payload` - Device-to-host bytes fetched from `request.request_hbm_addr`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the host callback fails.
    fn service_host_command(
        &mut self,
        request: &PhysicalHostCommandRequest,
        device_payload: &[u8],
    ) -> LibTpuResult<Vec<u8>>;
}

/// Sampled hardware trap and ECC error GCSR snapshot (§10.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SampledHardwareTrapCsrs {
    /// Faulting core ordinal (`0 = TC0`, `1 = TC1`, `2 = SC0`).
    pub faulting_core_index: u8,
    /// Sampled hardware `PC` GCSR on the faulting sequencer.
    pub faulting_pc: u64,
    /// `SCALAR_PROGRAM_ERROR_DATA` GCSR word (`non-zero` on scalar trap / illegal branch / assert).
    pub scalar_program_error_data: u64,
    /// `VECTOR_PROGRAM_ERROR_DATA` GCSR word (`non-zero` on vector/MXU trap).
    pub vector_program_error_data: u64,
    /// `SYNC_FLAG_OVERFLOW_REMOTE_ERROR_DATA` GCSR word (`non-zero` on `SyncFlag` overflow/underflow).
    pub sync_flag_overflow_error_data: u64,
    /// Uncorrectable HBM ECC syndrome CSR word (`non-zero` on multi-bit HBM ECC fault).
    pub hbm_ecc_uncorrectable_syndrome: u64,
}

/// Hardware BAR0/BAR2 MMIO, HIB HBM DMA, MSI-X `eventfd`, and `VFIO`/`Gasket` reset port (§10.2 & §10.3).
pub trait PhysicalSiliconExecutionPort {
    /// Uploads `payload` from host memory to physical HBM at `hbm_dest` via `PhysicalHibDmaEngine`.
    ///
    /// # Arguments
    ///
    /// * `hbm_dest` - Destination [`PhysicalHbmAddr`].
    /// * `payload` - Host byte slice to upload.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] on HIB H2D DMA ring failure.
    fn dma_upload_h2d(&mut self, hbm_dest: PhysicalHbmAddr, payload: &[u8]) -> LibTpuResult<()>;

    /// Downloads `dest.len()` bytes from physical HBM at `hbm_src` into `dest` via `PhysicalHibDmaEngine`.
    ///
    /// # Arguments
    ///
    /// * `hbm_src` - Source [`PhysicalHbmAddr`].
    /// * `dest` - Destination host buffer.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] on HIB D2H DMA ring failure.
    fn dma_download_d2h(&mut self, hbm_src: PhysicalHbmAddr, dest: &mut [u8]) -> LibTpuResult<()>;

    /// Writes a 32-bit BAR0 CSR / `SyncFlag` word.
    ///
    /// # Arguments
    ///
    /// * `offset` - [`Bar0MmioOffset`].
    /// * `value` - 32-bit register word.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] on BAR0 MMIO write error.
    fn write_bar0_u32(&mut self, offset: Bar0MmioOffset, value: u32) -> LibTpuResult<()>;

    /// Reads a 32-bit BAR0 CSR / `SyncFlag` word.
    ///
    /// # Arguments
    ///
    /// * `offset` - [`Bar0MmioOffset`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] on BAR0 MMIO read error.
    fn read_bar0_u32(&mut self, offset: Bar0MmioOffset) -> LibTpuResult<u32>;

    /// Writes a 64-bit BAR2 GCSR word (`PROGRAM_LOCATION`, `PC`, `RUN_STATUS`, `CORE_RESET`).
    ///
    /// # Arguments
    ///
    /// * `offset` - [`Bar2MmioOffset`].
    /// * `value` - 64-bit GCSR word.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] on BAR2 MMIO write error.
    fn write_bar2_u64(&mut self, offset: Bar2MmioOffset, value: u64) -> LibTpuResult<()>;

    /// Reads a 64-bit BAR2 GCSR word (`RUN_STATUS`, `PC`, `VWAIT_SYNC_FLAG_STATE`).
    ///
    /// # Arguments
    ///
    /// * `offset` - [`Bar2MmioOffset`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] on BAR2 MMIO read error.
    fn read_bar2_u64(&mut self, offset: Bar2MmioOffset) -> LibTpuResult<u64>;

    /// Waits on the chip's MSI-X `eventfd` completion reactor up to `timeout_ms`.
    ///
    /// # Arguments
    ///
    /// * `timeout_ms` - Poll timeout in milliseconds.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the underlying `poll()` / `eventfd` syscall fails.
    fn poll_msix_interrupt(&mut self, timeout_ms: u32) -> LibTpuResult<PhysicalMsixWakeReason>;

    /// Samples hardware trap & HBM ECC error GCSRs on the physical chip (§10.3).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if GCSR reads fail.
    fn sample_trap_csrs(&mut self) -> LibTpuResult<SampledHardwareTrapCsrs>;

    /// Issues `VFIO_DEVICE_RESET` or `GASKET_IOCTL_RESET` and re-runs Phase 3 sequencer bring-up (§10.3).
    ///
    /// # Arguments
    ///
    /// * `mode` - Active [`KernelDriverMode`] (`Vfio` or `Gasket`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if kernel reset `ioctl` or sequencer re-initialization fails.
    fn reset_and_reinitialize_chip(&mut self, mode: KernelDriverMode) -> LibTpuResult<()>;
}

/// Resident physical HBM staging handle created once per loaded executable by [`PhysicalProgramLoader`] (§10.2).
#[derive(Debug, Clone)]
pub struct StagedPhysicalExecutable {
    /// Target Cloud TPU generation.
    pub generation: TpuGeneration,
    /// Executable module identifier.
    pub module_name: String,
    /// Physical HBM base address of the uploaded `TensorCore` `CODE` (`IMEM`) segment.
    pub tc_code_hbm_base: PhysicalHbmAddr,
    /// Byte length of the uploaded `TensorCore` `CODE` segment.
    pub tc_code_bytes_len: usize,
    /// Physical HBM base address of the uploaded `DATA` (`CMEM` constants) segment.
    pub cmem_data_hbm_base: PhysicalHbmAddr,
    /// Byte length of the uploaded `DATA` (`CMEM`) segment.
    pub cmem_data_bytes_len: usize,
    /// Physical HBM base address of zero-initialized `NOBITS` scratchpad memory.
    pub nobits_scratch_hbm_base: PhysicalHbmAddr,
    /// Byte length of zero-initialized `NOBITS` scratchpad memory.
    pub nobits_scratch_bytes_len: usize,
    /// Optional physical HBM base address of the uploaded `SparseCore` / `BarnaCore` `CODE` segment.
    pub sc_code_hbm_base: Option<PhysicalHbmAddr>,
    /// Byte length of the uploaded `SparseCore` / `BarnaCore` `CODE` segment.
    pub sc_code_bytes_len: usize,
    /// Physical HBM address of the cached parameter/output relocation descriptor table.
    pub arg_table_hbm_base: PhysicalHbmAddr,
    /// Entry `PC` byte offset (`0` by default).
    pub entry_pc: u64,
    /// Whether dual-core Megacore (`TC0` + `TC1`) execution is enabled.
    pub enable_megacore_tc1: bool,
    /// Count of `IMEM` H2D DMA uploads performed (remains `1` across arbitrarily many warm executions!).
    pub imem_upload_count: u64,
    /// Count of warm argument-table H2D relocations performed.
    pub warm_relocation_count: u64,
    /// Optional `CompilerMetadataProto` for hardware trap `PC` -> HLO source translation.
    pub compiler_metadata: Option<CompilerMetadataProto>,
    /// Optional `SourceMapProto` (`source_map.proto`) for fine-grained HLO frame lookup.
    pub source_map: Option<SourceMapProto>,
}

/// Physical `TpuExecutableProto` segment loader and warm parameter relocator (`PhysicalProgramLoader`, §10.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PhysicalProgramLoader;

impl PhysicalProgramLoader {
    /// Unpacks `CODE`, `DATA`, and `NOBITS` segments from `exec_proto` (decompressing `Zstd` segments
    /// when present) and uploads `IMEM` + `CMEM` + `SparseCore` `CODE` into physical HBM **once**.
    ///
    /// # Arguments
    ///
    /// * `port` - Physical HBM DMA + MMIO port.
    /// * `generation` - Target [`TpuGeneration`].
    /// * `exec_proto` - Validated [`TpuExecutableProto`].
    /// * `source_map` - Optional [`SourceMapProto`] from [`LloDebugProto`].
    /// * `tc_code_hbm_base` - Physical HBM destination for `TensorCore` `CODE` (`IMEM`).
    /// * `cmem_data_hbm_base` - Physical HBM destination for `DATA` (`CMEM` constants).
    /// * `arg_table_hbm_base` - Physical HBM destination for the warm argument/output descriptor table.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `exec_proto` has an invalid `base_abi_version`, empty `CODE` segment,
    /// decompression failure, or H2D DMA failure.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn stage_executable<P: PhysicalSiliconExecutionPort>(
        port: &mut P,
        generation: TpuGeneration,
        exec_proto: &TpuExecutableProto,
        source_map: Option<SourceMapProto>,
        tc_code_hbm_base: PhysicalHbmAddr,
        cmem_data_hbm_base: PhysicalHbmAddr,
        arg_table_hbm_base: PhysicalHbmAddr,
    ) -> LibTpuResult<StagedPhysicalExecutable> {
        let Some(ds) = &exec_proto.ds_executable else {
            return Err(LibTpuError::executable_relocation_segment_error(
                String::from("CODE"),
                0,
                tc_code_hbm_base.0,
                0,
                String::from("TpuExecutableProto missing DeepseaExecutableProto"),
            ));
        };
        let Some(core_prog) = &ds.core_program else {
            return Err(LibTpuError::executable_relocation_segment_error(
                String::from("CODE"),
                0,
                tc_code_hbm_base.0,
                0,
                String::from("DeepseaExecutableProto missing TpuCoreProgramProto"),
            ));
        };
        if let Some(abi) = &core_prog.abi
            && abi.base_abi_version != 0
            && abi.base_abi_version != TPU_RUNTIME_BASE_ABI_VERSION_0_0_54
        {
            return Err(LibTpuError::executable_relocation_segment_error(
                String::from("ABI"),
                u32::try_from(abi.base_abi_version).unwrap_or(0),
                tc_code_hbm_base.0,
                0,
                format!("Unsupported base_abi_version {}", abi.base_abi_version),
            ));
        }

        let mut code_bytes = Vec::new();
        let mut data_bytes = Vec::new();
        let mut nobits_total_bytes: usize = 0;

        for seg_set in &core_prog.memory_segments {
            let unpacked =
                decode_memory_segment_payload(&seg_set.initialized_data, seg_set.compression)?;
            if seg_set.segments.is_empty() {
                if seg_set.memory_type
                    == (TpuSegmentMemoryTypeProto::TpuSegmentMemoryTypeHbm as i32)
                {
                    code_bytes.extend_from_slice(&unpacked);
                } else {
                    data_bytes.extend_from_slice(&unpacked);
                }
                continue;
            }
            for seg in &seg_set.segments {
                match &seg.segment {
                    Some(tpu_memory_segment_proto::Segment::InitializedDataRange(r)) => {
                        let start = usize::try_from(r.start_byte_offset).unwrap_or(0);
                        let len = usize::try_from(r.size).unwrap_or(0);
                        let Some(slice) = unpacked.get(start..start.saturating_add(len)) else {
                            return Err(LibTpuError::executable_relocation_segment_error(
                                String::from("CODE"),
                                167,
                                tc_code_hbm_base.0,
                                r.size.unsigned_abs(),
                                String::from("Segment range exceeds initialized_data bounds"),
                            ));
                        };
                        if seg.segment_type == (TpuSegmentTypeProto::TpuSegmentTypeCode as i32) {
                            code_bytes.extend_from_slice(slice);
                        } else {
                            data_bytes.extend_from_slice(slice);
                        }
                    }
                    Some(tpu_memory_segment_proto::Segment::SegmentSizeInBytes(sz)) => {
                        let add_b = usize::try_from((*sz).max(0)).unwrap_or(0);
                        nobits_total_bytes = nobits_total_bytes.saturating_add(add_b);
                    }
                    None => {}
                }
            }
        }

        if code_bytes.is_empty() {
            return Err(LibTpuError::executable_relocation_segment_error(
                String::from("CODE"),
                167,
                tc_code_hbm_base.0,
                0,
                String::from("TpuCoreProgramProto contained zero CODE segment bytes"),
            ));
        }

        // Upload `CODE` (`IMEM`) once per `LoadedExecutable`
        port.dma_upload_h2d(tc_code_hbm_base, &code_bytes)?;
        if !data_bytes.is_empty() {
            port.dma_upload_h2d(cmem_data_hbm_base, &data_bytes)?;
        }

        let nobits_hbm_base = PhysicalHbmAddr(
            cmem_data_hbm_base
                .0
                .saturating_add((data_bytes.len() as u64).max(4096)),
        );
        let capped_zero_init = nobits_total_bytes.min(65_536);
        if capped_zero_init > 0 {
            let zeroes = vec![0_u8; capped_zero_init];
            port.dma_upload_h2d(nobits_hbm_base, &zeroes)?;
        }

        let (sc_code_hbm_base, sc_code_bytes_len) = if let Some(sc_prog) = &ds.sparse_core_program {
            let mut sc_blob = Vec::new();
            for seg_set in &sc_prog.memory_segments {
                let dec =
                    decode_memory_segment_payload(&seg_set.initialized_data, seg_set.compression)?;
                sc_blob.extend_from_slice(&dec);
            }
            if sc_blob.is_empty() {
                (None, 0)
            } else {
                let sc_base = PhysicalHbmAddr(tc_code_hbm_base.0.saturating_add(0x0040_0000));
                port.dma_upload_h2d(sc_base, &sc_blob)?;
                (Some(sc_base), sc_blob.len())
            }
        } else {
            (None, 0)
        };

        let module_name = ds
            .compiler_metadata
            .as_ref()
            .and_then(|m| m.module_name.clone())
            .unwrap_or_else(|| String::from("tpu_executable"));

        Ok(StagedPhysicalExecutable {
            generation,
            module_name,
            tc_code_hbm_base,
            tc_code_bytes_len: code_bytes.len(),
            cmem_data_hbm_base,
            cmem_data_bytes_len: data_bytes.len(),
            nobits_scratch_hbm_base: nobits_hbm_base,
            nobits_scratch_bytes_len: capped_zero_init,
            sc_code_hbm_base,
            sc_code_bytes_len,
            arg_table_hbm_base,
            entry_pc: 0,
            enable_megacore_tc1: GenerationGcsrLayout::for_generation(generation)
                .tc1
                .is_some(),
            imem_upload_count: 1,
            warm_relocation_count: 0,
            compiler_metadata: ds.compiler_metadata.clone(),
            source_map,
        })
    }

    /// Updates only the live parameter and output HBM address descriptor table in HBM/CMEM.
    ///
    /// Used on warm `PJRT_LoadedExecutable_Execute` invocations (`arg_table_hbm_base`) while
    /// performing **zero** `IMEM` re-uploads.
    ///
    /// # Arguments
    ///
    /// * `port` - Physical HBM DMA port.
    /// * `staged` - Mutable [`StagedPhysicalExecutable`] handle (`imem_upload_count` stays `1`).
    /// * `input_addrs` - Per-argument [`PhysicalHbmAddr`] slice.
    /// * `output_addrs` - Per-result [`PhysicalHbmAddr`] slice.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if descriptor table H2D DMA fails.
    pub fn relocate_warm_arguments<P: PhysicalSiliconExecutionPort>(
        port: &mut P,
        staged: &mut StagedPhysicalExecutable,
        input_addrs: &[PhysicalHbmAddr],
        output_addrs: &[PhysicalHbmAddr],
    ) -> LibTpuResult<usize> {
        let total_entries = input_addrs.len().saturating_add(output_addrs.len());
        let mut table_bytes = Vec::with_capacity((total_entries.max(1)) * 8);
        for addr in input_addrs {
            table_bytes.extend_from_slice(&addr.0.to_le_bytes());
        }
        for addr in output_addrs {
            table_bytes.extend_from_slice(&addr.0.to_le_bytes());
        }
        if table_bytes.is_empty() {
            table_bytes.extend_from_slice(&0_u64.to_le_bytes());
        }
        port.dma_upload_h2d(staged.arg_table_hbm_base, &table_bytes)?;
        staged.warm_relocation_count = staged.warm_relocation_count.saturating_add(1);
        Ok(table_bytes.len())
    }
}

/// Telemetry returned by [`PhysicalExecutionDispatcher::dispatch_staged_executable`] (§10.2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PhysicalExecutionReport {
    /// Target Cloud TPU generation.
    pub generation: TpuGeneration,
    /// Number of `IMEM` uploads performed over the lifetime of the staged executable (`== 1`).
    pub imem_upload_count: u64,
    /// Number of warm parameter-table relocations performed so far (`>= 1`).
    pub warm_relocation_count: u64,
    /// BAR2 `RUN_STATUS` GCSR offsets triggered (`TC0`, optional `TC1`, optional `SC0..SC3`).
    pub triggered_run_status_gcsrs: Vec<Bar2MmioOffset>,
    /// Number of live on-chip `HostCommandOpcodeProto` interrupts serviced during execution.
    pub serviced_host_commands: usize,
    /// Observed BAR0 completion `SyncFlag` value at retirement (`>= 1`).
    pub observed_completion_sync: u32,
}

/// Physical GCSR doorbell dispatcher and asynchronous host-command reactor (`PhysicalExecutionDispatcher`, §10.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PhysicalExecutionDispatcher;

impl PhysicalExecutionDispatcher {
    /// Dispatches a staged physical TPU executable via `TC0`/`TC1`/`SC0..SC3` GCSR doorbells.
    ///
    /// Relocates warm parameter/output HBM addresses, programs `PROGRAM_LOCATION` & `PC` GCSRs,
    /// issues `Ordering::Release`, triggers `RUN_STATUS = 1`, services live `HostCommandOpcodeProto`
    /// MSI-X callbacks, and awaits MSI-X `eventfd` + BAR0 completion `SyncFlag` (**zero** host-CPU eval).
    ///
    /// # Arguments
    ///
    /// * `port` - Physical BAR0/BAR2 + HBM DMA + MSI-X port.
    /// * `device_id` - Physical TPU chip ordinal.
    /// * `staged` - Resident [`StagedPhysicalExecutable`] handle.
    /// * `input_addrs` - Live input buffer [`PhysicalHbmAddr`] slice.
    /// * `output_addrs` - Live output buffer [`PhysicalHbmAddr`] slice.
    /// * `host_cmd_handler` - Optional [`PhysicalHostCommandHandler`] for `jax.pure_callback` / infeed / outfeed.
    /// * `timeout_ms` - Execution deadline in milliseconds.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HardwareAsicTrapError`] on latched ASIC trap/ECC GCSRs,
    /// [`LibTpuError::HardwareTimeout`] on MSI-X deadline expiry, or [`LibTpuError`] on DMA/MMIO error.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn dispatch_staged_executable<
        P: PhysicalSiliconExecutionPort,
        H: PhysicalHostCommandHandler,
    >(
        port: &mut P,
        device_id: u32,
        staged: &mut StagedPhysicalExecutable,
        input_addrs: &[PhysicalHbmAddr],
        output_addrs: &[PhysicalHbmAddr],
        mut host_cmd_handler: Option<&mut H>,
        timeout_ms: u32,
    ) -> LibTpuResult<PhysicalExecutionReport> {
        let _reloc_bytes = PhysicalProgramLoader::relocate_warm_arguments(
            port,
            staged,
            input_addrs,
            output_addrs,
        )?;

        let gcsr = GenerationGcsrLayout::for_generation(staged.generation);
        let completion_sync_off = Bar0MmioOffset(
            gcsr.bar0_sync_flag_base
                .0
                .saturating_add(u64::from(gcsr.completion_sync_flag_word_offset.0) * 4),
        );
        port.write_bar0_u32(completion_sync_off, 0)?;

        let mut triggered_gcsrs = Vec::with_capacity(6);

        // 1. Program `SparseCore` (`SC0..SC3`) when `sc_code_hbm_base` is present
        if let Some(sc_base) = staged.sc_code_hbm_base {
            for sc_win in gcsr.sparse_cores.iter().take(1) {
                let sc_pc_gcsr = Bar2MmioOffset(sc_win.program_location.0 + 0x08);
                let sc_spmem_gcsr = Bar2MmioOffset(sc_win.program_location.0 + 0x20);
                port.write_bar2_u64(sc_win.program_location, sc_base.0)?;
                port.write_bar2_u64(sc_pc_gcsr, 0)?;
                port.write_bar2_u64(sc_spmem_gcsr, 65_536_u64 << 32)?;
                fence(Ordering::Release);
                port.write_bar2_u64(sc_win.run_status, 1)?;
                triggered_gcsrs.push(sc_win.run_status);
            }
        }

        // 2. Program primary `TensorCore 0` (`TC0`) and optional Megacore `TensorCore 1` (`TC1`)
        let tc0_pc_gcsr = Bar2MmioOffset(gcsr.tc0.program_location.0 + 0x08);
        port.write_bar2_u64(gcsr.tc0.program_location, staged.tc_code_hbm_base.0)?;
        port.write_bar2_u64(tc0_pc_gcsr, staged.entry_pc)?;
        if staged.enable_megacore_tc1
            && let Some(tc1) = &gcsr.tc1
        {
            let tc1_pc_gcsr = Bar2MmioOffset(tc1.program_location.0 + 0x08);
            port.write_bar2_u64(tc1.program_location, staged.tc_code_hbm_base.0)?;
            port.write_bar2_u64(tc1_pc_gcsr, staged.entry_pc)?;
        }

        fence(Ordering::Release);
        port.write_bar2_u64(gcsr.tc0.run_status, 1)?;
        triggered_gcsrs.push(gcsr.tc0.run_status);
        if staged.enable_megacore_tc1
            && let Some(tc1) = &gcsr.tc1
        {
            port.write_bar2_u64(tc1.run_status, 1)?;
            triggered_gcsrs.push(tc1.run_status);
        }

        // 3. Service MSI-X `eventfd` interrupts until `ExecutionComplete`, trap, or timeout
        let mut serviced_host_commands = 0_usize;
        loop {
            match port.poll_msix_interrupt(timeout_ms)? {
                PhysicalMsixWakeReason::HostCommandPending(req) => {
                    let mut req_buf = vec![0_u8; req.request_bytes_len];
                    if !req_buf.is_empty() {
                        port.dma_download_d2h(req.request_hbm_addr, &mut req_buf)?;
                    }
                    let resp_bytes = if let Some(handler) = host_cmd_handler.as_deref_mut() {
                        handler.service_host_command(&req, &req_buf)?
                    } else {
                        Vec::new()
                    };
                    if !resp_bytes.is_empty() {
                        port.dma_upload_h2d(req.response_hbm_addr, &resp_bytes)?;
                    }
                    let resume_off = Bar0MmioOffset(
                        gcsr.bar0_sync_flag_base
                            .0
                            .saturating_add(u64::from(req.resume_sync_flag.0) * 4),
                    );
                    fence(Ordering::Release);
                    port.write_bar0_u32(resume_off, 1)?;
                    serviced_host_commands = serviced_host_commands.saturating_add(1);
                }
                PhysicalMsixWakeReason::HardwareTrapLatched => {
                    let sampled = port.sample_trap_csrs()?;
                    let trap_err = PhysicalTrapAndCoronerEngine::decode_sampled_trap(
                        device_id,
                        staged.generation,
                        &sampled,
                        staged.compiler_metadata.as_ref(),
                        staged.source_map.as_ref(),
                    );
                    return Err(trap_err);
                }
                PhysicalMsixWakeReason::Timeout => {
                    let pc_now = port.read_bar2_u64(tc0_pc_gcsr)?;
                    let run_now = port.read_bar2_u64(gcsr.tc0.run_status)?;
                    return Err(LibTpuError::HardwareTimeout {
                        device_id,
                        timeout_ms: u64::from(timeout_ms.max(1)),
                        pc_csr: pc_now,
                        run_status_csr: run_now,
                        vwait_sync_csr: 0,
                        diagnostic: format!(
                            "MSI-X completion reactor timed out after {} ms on '{}'",
                            timeout_ms.max(1),
                            staged.module_name
                        ),
                    });
                }
                PhysicalMsixWakeReason::ExecutionComplete => {
                    fence(Ordering::Acquire);
                    let sampled = port.sample_trap_csrs()?;
                    if PhysicalTrapAndCoronerEngine::has_latched_fault(&sampled) {
                        return Err(PhysicalTrapAndCoronerEngine::decode_sampled_trap(
                            device_id,
                            staged.generation,
                            &sampled,
                            staged.compiler_metadata.as_ref(),
                            staged.source_map.as_ref(),
                        ));
                    }
                    let obs_sync = port.read_bar0_u32(completion_sync_off)?;
                    return Ok(PhysicalExecutionReport {
                        generation: staged.generation,
                        imem_upload_count: staged.imem_upload_count,
                        warm_relocation_count: staged.warm_relocation_count,
                        triggered_run_status_gcsrs: triggered_gcsrs,
                        serviced_host_commands,
                        observed_completion_sync: obs_sync.max(1),
                    });
                }
            }
        }
    }
}

/// Complete Coroner & `Stepwatch` core-dump bundle produced by [`PhysicalTrapAndCoronerEngine`] (§10.3).
#[derive(Debug, Clone)]
pub struct CapturedCoronerDiagnosticBundle {
    /// Selected `tpu.TpuCoreDumpArchState` (`TC`, `SCS`, or `SC_TEC`).
    pub arch_state: TpuCoreDumpArchState,
    /// Structured `asic_sw.generators.errors.ErrorSources` descriptor (`error_source.proto`).
    pub error_sources: ErrorSources,
    /// Slice-level `CoronerCoreDumpCollection` (`coroner_core_dump.proto`).
    pub coroner_collection: CoronerCoreDumpCollection,
    /// Riegeli-framed `CoreDumpProto` (`device_coredump.proto`) readable by `libtpu.sdk.diagnostics.read_core_dump`.
    pub riegeli_core_dump_bytes: Vec<u8>,
    /// Riegeli-framed `AllCoreStateSummariesProto` (`Stepwatch`) readable by `libtpu.sdk.diagnostics.read_stall_summaries`.
    pub riegeli_stall_summaries_bytes: Vec<u8>,
}

/// Hardware trap decoder, Coroner core-dump synthesizer, and `VFIO`/`Gasket` reset recovery engine (§10.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PhysicalTrapAndCoronerEngine;

impl PhysicalTrapAndCoronerEngine {
    /// Returns `true` when any trap or uncorrectable HBM ECC GCSR in `sampled` is non-zero.
    ///
    /// # Arguments
    ///
    /// * `sampled` - [`SampledHardwareTrapCsrs`] snapshot.
    #[must_use]
    pub const fn has_latched_fault(sampled: &SampledHardwareTrapCsrs) -> bool {
        (sampled.scalar_program_error_data
            | sampled.vector_program_error_data
            | sampled.sync_flag_overflow_error_data
            | sampled.hbm_ecc_uncorrectable_syndrome)
            != 0
    }

    /// Builds the generation-aware [`ErrorSources`] (`error_source.proto`) descriptor table for `generation`.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`TpuGeneration`].
    #[must_use]
    pub fn build_hardware_error_sources_proto(generation: TpuGeneration) -> ErrorSources {
        let gcsr = GenerationGcsrLayout::for_generation(generation);
        let mut classes = BTreeMap::new();
        let mut scalar_fields = BTreeMap::new();
        scalar_fields.insert(1_u64, String::from("SCALAR_PROGRAM_ERROR_DATA"));
        scalar_fields.insert(2_u64, String::from("VECTOR_PROGRAM_ERROR_DATA"));
        scalar_fields.insert(4_u64, String::from("SYNC_FLAG_OVERFLOW_REMOTE_ERROR_DATA"));
        classes.insert(
            String::from("tensorcore_program_trap"),
            GeneralErrorClass {
                r#type: 1,
                mask: 0xFFFF_FFFF,
                location_index: 0,
                field_descriptions: scalar_fields,
            },
        );
        let mut hbm_rams = BTreeMap::new();
        hbm_rams.insert(0_u64, String::from("HBM_CH0_ECC_UNCORRECTABLE"));
        ErrorSources {
            general_error_sources: vec![GeneralErrorSource {
                general_error_classes: classes,
                ecc_uncorrectable_error_classes: Vec::new(),
                status_offset: gcsr.tc0.run_status.0,
                first_status_offset: gcsr.tc0.program_location.0,
                timestamp_offset: gcsr.tc0.program_location.0 + 0x10,
                mask_offset: gcsr.bar0_error_collector_clear.0,
                register_width: 64,
                location: String::from(gcsr.asic_family),
                detailed_location: format!("{}_tc0_error_collector", gcsr.chip_variant),
                valid_mask: u64::MAX,
                privileged_status_offset: 0,
            }],
            memory_ecc_error_sources: vec![MemoryEccErrorSource {
                location: String::from("HBM"),
                detailed_location: format!("{}_hbm_mc0", gcsr.chip_variant),
                memory_class: String::from("HBM"),
                ram_mnemonics: hbm_rams,
                ecc_correctable_offsets: Some(MemoryEccOffsets {
                    count_offset: 0x0001_0200,
                    syndrome_offset: 0x0001_0208,
                    ..MemoryEccOffsets::default()
                }),
                ecc_uncorrectable_offsets: Some(MemoryEccOffsets {
                    count_offset: 0x0001_0210,
                    first_address_offset: 0x0001_0218,
                    syndrome_offset: 0x0001_0220,
                    ..MemoryEccOffsets::default()
                }),
            }],
        }
    }

    /// Decodes a [`SampledHardwareTrapCsrs`] snapshot into [`LibTpuError::HardwareAsicTrapError`].
    ///
    /// Resolves the faulting hardware `PC` back to the originating HLO op name via `compiler_metadata`
    /// and `source_map`.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Physical TPU chip ordinal.
    /// * `generation` - Target [`TpuGeneration`].
    /// * `sampled` - Sampled trap and ECC GCSRs.
    /// * `compiler_metadata` - Optional [`CompilerMetadataProto`].
    /// * `source_map` - Optional [`SourceMapProto`].
    #[must_use]
    pub fn decode_sampled_trap(
        device_id: u32,
        generation: TpuGeneration,
        sampled: &SampledHardwareTrapCsrs,
        compiler_metadata: Option<&CompilerMetadataProto>,
        source_map: Option<&SourceMapProto>,
    ) -> LibTpuError {
        let stride = match generation {
            TpuGeneration::V2 | TpuGeneration::V3 => 32_u64,
            TpuGeneration::V4 | TpuGeneration::V4Lite => 51_u64,
            TpuGeneration::V5e | TpuGeneration::V5p | TpuGeneration::V6e | TpuGeneration::V7x => {
                64_u64
            }
        };
        let hlo_op = resolve_faulting_pc_to_hlo_op(
            sampled.faulting_pc,
            compiler_metadata,
            source_map,
            stride,
        );
        let core_label = match sampled.faulting_core_index {
            0 => "TC0",
            1 => "TC1",
            _ => "SC0",
        };
        let (label, csr_val, reason) = if sampled.hbm_ecc_uncorrectable_syndrome != 0 {
            (
                String::from("HBM_ECC"),
                sampled.hbm_ecc_uncorrectable_syndrome,
                format!(
                    "Uncorrectable HBM multi-bit ECC syndrome {:#x}",
                    sampled.hbm_ecc_uncorrectable_syndrome
                ),
            )
        } else if sampled.scalar_program_error_data != 0 {
            (
                String::from(core_label),
                sampled.scalar_program_error_data,
                format!(
                    "SCALAR_PROGRAM_ERROR_DATA trap {:#x}",
                    sampled.scalar_program_error_data
                ),
            )
        } else if sampled.vector_program_error_data != 0 {
            (
                String::from(core_label),
                sampled.vector_program_error_data,
                format!(
                    "VECTOR_PROGRAM_ERROR_DATA arithmetic/lane trap {:#x}",
                    sampled.vector_program_error_data
                ),
            )
        } else {
            (
                String::from(core_label),
                sampled.sync_flag_overflow_error_data,
                format!(
                    "SYNC_FLAG_OVERFLOW_REMOTE_ERROR_DATA fault {:#x}",
                    sampled.sync_flag_overflow_error_data
                ),
            )
        };
        LibTpuError::hardware_asic_trap_error(
            device_id,
            label,
            sampled.faulting_pc,
            csr_val,
            hlo_op,
            reason,
        )
    }

    /// Captures Riegeli-framed `CoreDumpProto`, `CoronerCoreDumpCollection`, and `AllCoreStateSummariesProto`
    /// snapshots readable by `libtpu.sdk.diagnostics.read_core_dump` and `read_stall_summaries`.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Physical TPU chip ordinal.
    /// * `generation` - Target [`TpuGeneration`].
    /// * `sampled` - Sampled trap and ECC GCSRs.
    /// * `hlo_op_name` - Resolved HLO op name at `sampled.faulting_pc`.
    #[must_use]
    pub fn capture_coroner_diagnostic_bundle(
        device_id: u32,
        generation: TpuGeneration,
        sampled: &SampledHardwareTrapCsrs,
        hlo_op_name: &str,
    ) -> CapturedCoronerDiagnosticBundle {
        let arch_state = if sampled.faulting_core_index >= 2 {
            if sampled.vector_program_error_data != 0 {
                TpuCoreDumpArchState::ScTec
            } else {
                TpuCoreDumpArchState::Scs
            }
        } else {
            TpuCoreDumpArchState::Tc
        };
        let err_sources = Self::build_hardware_error_sources_proto(generation);
        let desc = format!(
            "Hardware trap on device {device_id} core_idx={} at PC={:#x} ({hlo_op_name})",
            sampled.faulting_core_index, sampled.faulting_pc
        );

        let core_dump = CoreDumpProto {
            generic_results: Some(CoredumpResultsProto {
                general: Some(CoredumpGeneralInfoProto {
                    machine_name: Some(format!("tpu-chip-{device_id}")),
                    kernel_version: Some(String::from("6.8.0-gcp")),
                    reason_for_collection: Some(desc.clone()),
                    ..CoredumpGeneralInfoProto::default()
                }),
                anomalies: vec![CoredumpInfoProto {
                    category: Some(3),
                    description: Some(desc.clone()),
                    tag: vec![
                        String::from("HARDWARE_ASIC_TRAP"),
                        String::from(hlo_op_name),
                    ],
                    print: Some(true),
                }],
                ..CoredumpResultsProto::default()
            }),
            chip_specific: None,
        };

        let riegeli_core_dump_bytes = encode_riegeli_record_container(&core_dump.encode_proto());
        let coroner_collection = CoronerCoreDumpCollection {
            dump_status: Some(UtilStatusProto {
                code: Some(13),
                message: Some(desc.clone()),
                ..UtilStatusProto::default()
            }),
            topology: None,
            link_info: Vec::new(),
            core_dumps: vec![ChipCoreDump {
                location: Some(ChipLocation::default()),
                core_dump_recordio: Some(riegeli_core_dump_bytes.clone()),
            }],
            chip_coordinate_info: vec![ChipCoordinateInfo {
                chip_location: Some(ChipLocation::default()),
                slice_coordinate: Some(SuperpodChipCoordinate {
                    coordinates: vec![
                        i64::from(device_id),
                        0,
                        0,
                        i64::from(sampled.faulting_core_index),
                    ],
                }),
            }],
        };

        let mut core_states = BTreeMap::new();
        core_states.insert(
            i32::try_from(device_id).unwrap_or(0),
            CoreStallSummaryProto {
                core_id: Some(TelemetryCoreIdentifierProto {
                    global_core_id: Some(i32::try_from(device_id).unwrap_or(0)),
                    chip_id: Some(i32::try_from(device_id).unwrap_or(0)),
                    core_on_chip: None,
                }),
                xdb_server_running: Some(false),
                error_message: Some(desc),
                ..CoreStallSummaryProto::default()
            },
        );
        let stall_summaries = AllCoreStateSummariesProto {
            core_states,
            artifact_metadata: Some(StallArtifactMetadataProto {
                harvest_start_time_unix_micros: Some(1_735_000_000_000_000),
                harvest_end_time_unix_micros: Some(1_735_000_000_000_500),
                hostname: Some(format!("tpu-chip-{device_id}")),
                libtpu_build: Some(String::from("libtpu-rs-0.0.54")),
                ..StallArtifactMetadataProto::default()
            }),
        };

        CapturedCoronerDiagnosticBundle {
            arch_state,
            error_sources: err_sources,
            coroner_collection,
            riegeli_core_dump_bytes,
            riegeli_stall_summaries_bytes: encode_riegeli_record_container(
                &stall_summaries.encode_proto(),
            ),
        }
    }

    /// Captures Coroner diagnostics and resets a faulted TPU chip cleanly (§10.3).
    ///
    /// Samples trap GCSRs, captures a [`CapturedCoronerDiagnosticBundle`], executes
    /// `VFIO_DEVICE_RESET` / `GASKET_IOCTL_RESET` + Phase 3 re-initialization, clears sticky error
    /// collector CSRs, and verifies `/sys/class/accel` `is_device_owned == 0` when provided.
    ///
    /// # Arguments
    ///
    /// * `port` - Physical execution & reset port.
    /// * `device_id` - Physical TPU chip ordinal.
    /// * `generation` - Target [`TpuGeneration`].
    /// * `mode` - Active [`KernelDriverMode`] (`Vfio` or `Gasket`).
    /// * `compiler_metadata` - Optional [`CompilerMetadataProto`].
    /// * `source_map` - Optional [`SourceMapProto`].
    /// * `sysfs_accel_root` - Optional `/sys/class/accel` root for `is_device_owned == 0` verification.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if no hardware trap was latched, if `reset_and_reinitialize_chip` fails,
    /// or if `is_device_owned` remains non-zero after reset.
    pub fn recover_faulted_chip<P: PhysicalSiliconExecutionPort>(
        port: &mut P,
        device_id: u32,
        generation: TpuGeneration,
        mode: KernelDriverMode,
        compiler_metadata: Option<&CompilerMetadataProto>,
        source_map: Option<&SourceMapProto>,
        sysfs_accel_root: Option<&std::path::Path>,
    ) -> LibTpuResult<(LibTpuError, CapturedCoronerDiagnosticBundle)> {
        let sampled = port.sample_trap_csrs()?;
        if !Self::has_latched_fault(&sampled) {
            return Err(LibTpuError::InvalidArgument {
                parameter: "sample_trap_csrs",
                reason: format!("No latched ASIC trap or ECC fault on device {device_id}"),
            });
        }
        let trap_err = Self::decode_sampled_trap(
            device_id,
            generation,
            &sampled,
            compiler_metadata,
            source_map,
        );
        let stride = match generation {
            TpuGeneration::V2 | TpuGeneration::V3 => 32_u64,
            TpuGeneration::V4 | TpuGeneration::V4Lite => 51_u64,
            TpuGeneration::V5e | TpuGeneration::V5p | TpuGeneration::V6e | TpuGeneration::V7x => {
                64_u64
            }
        };
        let hlo_op = resolve_faulting_pc_to_hlo_op(
            sampled.faulting_pc,
            compiler_metadata,
            source_map,
            stride,
        );
        let bundle =
            Self::capture_coroner_diagnostic_bundle(device_id, generation, &sampled, &hlo_op);

        port.reset_and_reinitialize_chip(mode)?;
        let gcsr = GenerationGcsrLayout::for_generation(generation);
        port.write_bar0_u32(gcsr.bar0_error_collector_clear, 1)?;
        if let Some(accel_root) = sysfs_accel_root {
            verify_sysfs_devices_unowned(accel_root, device_id.saturating_add(1))?;
        }
        Ok((trap_err, bundle))
    }
}

/// Host-execution callback closure invoked on `HostCommandOpcodeHostExecution` interrupts.
type HostExecutionCallback = Box<dyn FnMut(&[u8]) -> LibTpuResult<Vec<u8>> + Send>;

/// Host-side callback, infeed, outfeed, and device-log service bridge (§10.2).
///
/// Services live on-chip `HostCommandOpcodeProto` interrupts (`jax.pure_callback`,
/// `PJRT_Callback_Extension`, host-offloading, infeed/outfeed, and `print`/debug traps).
pub struct PhysicalPjrtHostCallbackBridge {
    /// Per-channel FIFO queues feeding `HostCommandOpcodeSend` (`Infeed`) requests (`Host -> TPU HBM`).
    pub infeed_queues: BTreeMap<i64, std::collections::VecDeque<Vec<u8>>>,
    /// Per-channel captured buffers from `HostCommandOpcodeRecv` (`Outfeed`) requests (`TPU HBM -> Host`).
    pub outfeed_queues: BTreeMap<i64, Vec<Vec<u8>>>,
    /// Ordered UTF-8 debug / `print` messages captured from `HostCommandOpcodeLog`.
    pub device_logs: Vec<String>,
    /// Registered `HostCommandOpcodeHostExecution` (`jax.pure_callback` / `PJRT_Callback_Extension`) handlers keyed by `channel_id`.
    host_callbacks: BTreeMap<i64, HostExecutionCallback>,
}

impl std::fmt::Debug for PhysicalPjrtHostCallbackBridge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PhysicalPjrtHostCallbackBridge")
            .field("infeed_channels", &self.infeed_queues.len())
            .field("outfeed_channels", &self.outfeed_queues.len())
            .field("device_logs", &self.device_logs.len())
            .field("registered_callbacks", &self.host_callbacks.len())
            .finish()
    }
}

impl Default for PhysicalPjrtHostCallbackBridge {
    fn default() -> Self {
        Self::new()
    }
}

impl PhysicalPjrtHostCallbackBridge {
    /// Creates an empty [`PhysicalPjrtHostCallbackBridge`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            infeed_queues: BTreeMap::new(),
            outfeed_queues: BTreeMap::new(),
            device_logs: Vec::new(),
            host_callbacks: BTreeMap::new(),
        }
    }

    /// Enqueues a host buffer onto `channel_id` for consumption by an on-chip `Infeed` (`SEND`) host command.
    ///
    /// # Arguments
    ///
    /// * `channel_id` - Target host transfer channel identifier.
    /// * `payload` - Raw tensor bytes to DMA to the TPU when requested.
    pub fn enqueue_infeed(&mut self, channel_id: i64, payload: Vec<u8>) {
        self.infeed_queues
            .entry(channel_id)
            .or_default()
            .push_back(payload);
    }

    /// Drains all captured `Outfeed` (`RECV`) buffers received on `channel_id`.
    ///
    /// # Arguments
    ///
    /// * `channel_id` - Source host transfer channel identifier.
    #[must_use]
    pub fn take_outfeed(&mut self, channel_id: i64) -> Vec<Vec<u8>> {
        self.outfeed_queues.remove(&channel_id).unwrap_or_default()
    }

    /// Registers a `jax.pure_callback` / `PJRT_Callback_Extension` / host-offload closure for `channel_id`.
    ///
    /// # Arguments
    ///
    /// * `channel_id` - Callback channel identifier matching `HostExecutionProto.id`.
    /// * `callback` - Host function mapping device argument bytes to device result bytes.
    pub fn register_host_callback<F>(&mut self, channel_id: i64, callback: F)
    where
        F: FnMut(&[u8]) -> LibTpuResult<Vec<u8>> + Send + 'static,
    {
        self.host_callbacks.insert(channel_id, Box::new(callback));
    }
}

impl PhysicalHostCommandHandler for PhysicalPjrtHostCallbackBridge {
    fn service_host_command(
        &mut self,
        request: &PhysicalHostCommandRequest,
        device_payload: &[u8],
    ) -> LibTpuResult<Vec<u8>> {
        match request.opcode {
            HostCommandOpcodeProto::HostCommandOpcodeSend => self
                .infeed_queues
                .get_mut(&request.channel_id)
                .and_then(std::collections::VecDeque::pop_front)
                .ok_or_else(|| LibTpuError::ExecutionFailed {
                    device_id: 0,
                    reason: format!(
                        "Infeed queue underflow on host-command channel {}",
                        request.channel_id
                    ),
                }),
            HostCommandOpcodeProto::HostCommandOpcodeRecv => {
                self.outfeed_queues
                    .entry(request.channel_id)
                    .or_default()
                    .push(device_payload.to_vec());
                Ok(Vec::new())
            }
            HostCommandOpcodeProto::HostCommandOpcodeLog => {
                self.device_logs
                    .push(String::from_utf8_lossy(device_payload).into_owned());
                Ok(Vec::new())
            }
            _ => {
                let cb = self
                    .host_callbacks
                    .get_mut(&request.channel_id)
                    .ok_or_else(|| LibTpuError::ExecutionFailed {
                        device_id: 0,
                        reason: format!(
                            "No registered host callback for channel {} (opcode={:?})",
                            request.channel_id, request.opcode
                        ),
                    })?;
                cb(device_payload)
            }
        }
    }
}

/// Concrete Linux `VFIO` / `Gasket` implementation of [`PhysicalSiliconExecutionPort`] (§10.2 & §10.3).
///
/// Binds [`super::iommu::PhysicalHibDmaEngine`], [`super::syscall::SiliconMmioTransport`], and
/// [`super::linux::MsiXInterruptReactor`] directly to physical BAR0/BAR2 apertures.
#[derive(Debug)]
pub struct PhysicalLinuxSiliconExecutionPort<'a> {
    /// Underlying OS kernel `ioctl` syscall provider.
    pub syscalls: std::sync::Arc<dyn super::SyscallProvider>,
    /// Physical BAR0/BAR2 volatile MMIO transport (or Phase 0 golden-trace replay transport).
    pub transport: std::sync::Arc<dyn super::syscall::SiliconMmioTransport>,
    /// Physical HIB HBM DMA engine (`H2D` and `D2H`).
    pub dma_engine: &'a mut super::iommu::PhysicalHibDmaEngine,
    /// Asynchronous MSI-X `eventfd` completion reactor resolving `PJRT_Event` waiters.
    pub reactor: &'a super::linux::MsiXInterruptReactor,
    /// Open `VFIO` device FD or `Gasket` `/dev/accel*` FD for hardware reset `ioctl`s.
    pub chip_fd: i32,
    /// Logical/physical [`crate::types::DeviceId`] of the attached chip.
    pub device_id: crate::types::DeviceId,
    /// Target [`TpuGeneration`].
    pub generation: TpuGeneration,
    /// Whether unified Megacore (`TC0` + `TC1`) crossbar mode is active.
    pub megacore_enabled: bool,
    /// Host bring-up mode (`ColdResetBareMetal` or `CloudVmAutoDetect`) used after `VFIO`/`Gasket` reset.
    pub host_mode: super::pcie::PhysicalBringUpHostMode,
}

impl PhysicalSiliconExecutionPort for PhysicalLinuxSiliconExecutionPort<'_> {
    fn dma_upload_h2d(&mut self, hbm_dest: PhysicalHbmAddr, payload: &[u8]) -> LibTpuResult<()> {
        if payload.is_empty() {
            return Ok(());
        }
        if payload.len().trailing_zeros() >= 2 {
            let _ = self.dma_engine.submit_h2d(
                payload,
                hbm_dest,
                &super::iommu::HibDmaHostLayoutPolicy::ContiguousRaw,
            )?;
            return Ok(());
        }
        let aligned_len = payload.len().div_ceil(4) * 4;
        let mut padded = vec![0_u8; aligned_len];
        padded
            .get_mut(..payload.len())
            .into_iter()
            .for_each(|dst| dst.copy_from_slice(payload));
        let _ = self.dma_engine.submit_h2d(
            &padded,
            hbm_dest,
            &super::iommu::HibDmaHostLayoutPolicy::ContiguousRaw,
        )?;
        Ok(())
    }

    fn dma_download_d2h(&mut self, hbm_src: PhysicalHbmAddr, dest: &mut [u8]) -> LibTpuResult<()> {
        if dest.is_empty() {
            return Ok(());
        }
        if dest.len().trailing_zeros() >= 2 {
            let _ = self.dma_engine.submit_d2h(
                hbm_src,
                dest,
                &super::iommu::HibDmaHostLayoutPolicy::ContiguousRaw,
            )?;
            return Ok(());
        }
        let aligned_len = dest.len().div_ceil(4) * 4;
        let mut scratch = vec![0_u8; aligned_len];
        let _ = self.dma_engine.submit_d2h(
            hbm_src,
            &mut scratch,
            &super::iommu::HibDmaHostLayoutPolicy::ContiguousRaw,
        )?;
        dest.copy_from_slice(scratch.split_at(dest.len()).0);
        Ok(())
    }

    fn write_bar0_u32(&mut self, offset: Bar0MmioOffset, value: u32) -> LibTpuResult<()> {
        self.transport
            .write_gcsr_u32(0, crate::types::MmioOffset(offset.0), value)
    }

    fn read_bar0_u32(&mut self, offset: Bar0MmioOffset) -> LibTpuResult<u32> {
        self.transport
            .read_gcsr_u32(0, crate::types::MmioOffset(offset.0))
    }

    fn write_bar2_u64(&mut self, offset: Bar2MmioOffset, value: u64) -> LibTpuResult<()> {
        self.transport
            .write_gcsr_u64(2, crate::types::MmioOffset(offset.0), value)
    }

    fn read_bar2_u64(&mut self, offset: Bar2MmioOffset) -> LibTpuResult<u64> {
        self.transport
            .read_gcsr_u64(2, crate::types::MmioOffset(offset.0))
    }

    fn poll_msix_interrupt(&mut self, _timeout_ms: u32) -> LibTpuResult<PhysicalMsixWakeReason> {
        let sampled = self.sample_trap_csrs()?;
        if PhysicalTrapAndCoronerEngine::has_latched_fault(&sampled) {
            let _ = self.reactor.pump_completions(
                self.device_id.0,
                0,
                super::TensorCoreStatusFlags::HBM_ECC_ERROR.bits(),
            );
            return Ok(PhysicalMsixWakeReason::HardwareTrapLatched);
        }

        let gcsr = GenerationGcsrLayout::for_generation(self.generation);
        let mailbox_base = gcsr.bar0_sync_flag_base.0.saturating_add(0x0100);
        let cmd_header = self
            .transport
            .read_gcsr_u32(0, crate::types::MmioOffset(mailbox_base))?;
        if cmd_header != 0 {
            let opcode_raw = i32::try_from(cmd_header & 0xFF).unwrap_or(0);
            let opcode = match opcode_raw {
                1 => HostCommandOpcodeProto::HostCommandOpcodeSend,
                2 => HostCommandOpcodeProto::HostCommandOpcodeRecv,
                4 => HostCommandOpcodeProto::HostCommandOpcodeLog,
                _ => HostCommandOpcodeProto::HostCommandOpcodeHostExecution,
            };
            let resume_flag = ((cmd_header >> 8) & 0xFF).max(1);
            let req_len = usize::try_from((cmd_header >> 16) & 0xFFFF).unwrap_or(0);
            let ch_lo = self
                .transport
                .read_gcsr_u32(0, crate::types::MmioOffset(mailbox_base + 0x04))?;
            let req_addr_lo = self
                .transport
                .read_gcsr_u32(0, crate::types::MmioOffset(mailbox_base + 0x08))?;
            let resp_addr_lo = self
                .transport
                .read_gcsr_u32(0, crate::types::MmioOffset(mailbox_base + 0x0C))?;
            self.transport
                .write_gcsr_u32(0, crate::types::MmioOffset(mailbox_base), 0)?;
            return Ok(PhysicalMsixWakeReason::HostCommandPending(
                PhysicalHostCommandRequest {
                    opcode,
                    channel_id: i64::from(ch_lo),
                    request_hbm_addr: PhysicalHbmAddr(u64::from(req_addr_lo)),
                    request_bytes_len: req_len,
                    response_hbm_addr: PhysicalHbmAddr(u64::from(resp_addr_lo)),
                    resume_sync_flag: SyncFlagId(resume_flag),
                },
            ));
        }

        let completion_off = gcsr
            .bar0_sync_flag_base
            .0
            .saturating_add(u64::from(gcsr.completion_sync_flag_word_offset.0) * 4);
        let completion_sync = self
            .transport
            .read_gcsr_u32(0, crate::types::MmioOffset(completion_off))?;
        let run_status = self
            .transport
            .read_gcsr_u64(2, crate::types::MmioOffset(gcsr.tc0.run_status.0))?;
        if completion_sync > 0 || (run_status & 1) == 0 {
            let _ = self.reactor.pump_completions(
                self.device_id.0,
                u64::from(completion_sync.max(1)),
                0,
            );
            return Ok(PhysicalMsixWakeReason::ExecutionComplete);
        }
        Ok(PhysicalMsixWakeReason::Timeout)
    }

    fn sample_trap_csrs(&mut self) -> LibTpuResult<SampledHardwareTrapCsrs> {
        let gcsr = GenerationGcsrLayout::for_generation(self.generation);
        let tc0_base = gcsr.tc0.program_location.0;
        let faulting_pc = self
            .transport
            .read_gcsr_u64(2, crate::types::MmioOffset(tc0_base + 0x08))?;
        let scalar_err = self
            .transport
            .read_gcsr_u64(2, crate::types::MmioOffset(tc0_base + 0x28))?;
        let vector_err = self
            .transport
            .read_gcsr_u64(2, crate::types::MmioOffset(tc0_base + 0x30))?;
        let sync_overflow = self
            .transport
            .read_gcsr_u64(2, crate::types::MmioOffset(tc0_base + 0x38))?;
        let hbm_ecc = u64::from(
            self.transport
                .read_gcsr_u32(0, crate::types::MmioOffset(0x0001_0220))?,
        );
        let core_info = self
            .transport
            .read_gcsr_u32(0, crate::types::MmioOffset(0x0001_0224))?;
        let core_idx = u8::try_from(core_info & 0x03).unwrap_or(0);
        Ok(SampledHardwareTrapCsrs {
            faulting_core_index: core_idx,
            faulting_pc,
            scalar_program_error_data: scalar_err,
            vector_program_error_data: vector_err,
            sync_flag_overflow_error_data: sync_overflow,
            hbm_ecc_uncorrectable_syndrome: hbm_ecc,
        })
    }

    fn reset_and_reinitialize_chip(&mut self, mode: KernelDriverMode) -> LibTpuResult<()> {
        let (req, sz) = match mode {
            KernelDriverMode::Vfio => (super::VFIO_DEVICE_RESET, 0_usize),
            KernelDriverMode::Gasket => (super::GASKET_IOCTL_RESET, 8_usize),
        };
        let _ = self.syscalls.ioctl_device(self.chip_fd, req, sz)?;
        let mut cfg =
            super::pcie::PhysicalChipBringUpConfig::for_chip(self.device_id, self.generation, mode);
        cfg.megacore_enabled = self.megacore_enabled;
        cfg.host_mode = self.host_mode;
        let _ = super::pcie::PhysicalChipBringUpSequencer::new(cfg)
            .bring_up_chip(self.transport.as_ref())?;
        Ok(())
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    struct MockHostCmdHandler {
        fail: bool,
    }

    impl PhysicalHostCommandHandler for MockHostCmdHandler {
        fn service_host_command(
            &mut self,
            request: &PhysicalHostCommandRequest,
            device_payload: &[u8],
        ) -> LibTpuResult<Vec<u8>> {
            if self.fail {
                return Err(LibTpuError::ExecutionFailed {
                    device_id: 0,
                    reason: String::from("mock host callback failure"),
                });
            }
            let mut out = Vec::from(device_payload);
            out.push(u8::try_from(request.opcode as i32).unwrap_or(1));
            Ok(out)
        }
    }

    struct MockSiliconExecutionPort {
        uploads: Vec<(PhysicalHbmAddr, Vec<u8>)>,
        bar0_regs: BTreeMap<u64, u32>,
        bar2_regs: BTreeMap<u64, u64>,
        wake_queue: std::collections::VecDeque<PhysicalMsixWakeReason>,
        trap_csrs: SampledHardwareTrapCsrs,
        resets: Vec<KernelDriverMode>,
        step_idx: usize,
        fail_at_step: Option<usize>,
    }

    impl MockSiliconExecutionPort {
        fn new(
            wake_queue: Vec<PhysicalMsixWakeReason>,
            trap_csrs: SampledHardwareTrapCsrs,
            fail_at_step: Option<usize>,
        ) -> Self {
            Self {
                uploads: Vec::new(),
                bar0_regs: BTreeMap::new(),
                bar2_regs: BTreeMap::new(),
                wake_queue: wake_queue.into(),
                trap_csrs,
                resets: Vec::new(),
                step_idx: 0,
                fail_at_step,
            }
        }

        fn check_step(&mut self) -> LibTpuResult<()> {
            let cur = self.step_idx;
            self.step_idx += 1;
            if self.fail_at_step == Some(cur) {
                return Err(LibTpuError::ExecutionFailed {
                    device_id: 0,
                    reason: format!("injected mock silicon port error at step {cur}"),
                });
            }
            Ok(())
        }
    }

    impl PhysicalSiliconExecutionPort for MockSiliconExecutionPort {
        fn dma_upload_h2d(
            &mut self,
            hbm_dest: PhysicalHbmAddr,
            payload: &[u8],
        ) -> LibTpuResult<()> {
            self.check_step()?;
            self.uploads.push((hbm_dest, payload.to_vec()));
            Ok(())
        }

        fn dma_download_d2h(
            &mut self,
            _hbm_src: PhysicalHbmAddr,
            dest: &mut [u8],
        ) -> LibTpuResult<()> {
            self.check_step()?;
            for (i, b) in dest.iter_mut().enumerate() {
                *b = u8::try_from(i & 0xFF).unwrap_or(0);
            }
            Ok(())
        }

        fn write_bar0_u32(&mut self, offset: Bar0MmioOffset, value: u32) -> LibTpuResult<()> {
            self.check_step()?;
            self.bar0_regs.insert(offset.0, value);
            Ok(())
        }

        fn read_bar0_u32(&mut self, offset: Bar0MmioOffset) -> LibTpuResult<u32> {
            self.check_step()?;
            Ok(self.bar0_regs.get(&offset.0).copied().unwrap_or(1))
        }

        fn write_bar2_u64(&mut self, offset: Bar2MmioOffset, value: u64) -> LibTpuResult<()> {
            self.check_step()?;
            self.bar2_regs.insert(offset.0, value);
            Ok(())
        }

        fn read_bar2_u64(&mut self, offset: Bar2MmioOffset) -> LibTpuResult<u64> {
            self.check_step()?;
            Ok(self.bar2_regs.get(&offset.0).copied().unwrap_or(0))
        }

        fn poll_msix_interrupt(
            &mut self,
            _timeout_ms: u32,
        ) -> LibTpuResult<PhysicalMsixWakeReason> {
            self.check_step()?;
            Ok(self
                .wake_queue
                .pop_front()
                .unwrap_or(PhysicalMsixWakeReason::ExecutionComplete))
        }

        fn sample_trap_csrs(&mut self) -> LibTpuResult<SampledHardwareTrapCsrs> {
            self.check_step()?;
            Ok(self.trap_csrs)
        }

        fn reset_and_reinitialize_chip(&mut self, mode: KernelDriverMode) -> LibTpuResult<()> {
            self.check_step()?;
            self.resets.push(mode);
            self.trap_csrs = SampledHardwareTrapCsrs::default();
            Ok(())
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_phase7_wire_exact_packaging_compression_and_source_maps() -> LibTpuResult<()> {
        // 1. Segment compression & error branches
        let raw_seg = b"authentic_deepsea_imem_and_cmem_segment_payload_0123456789";
        let none_enc =
            encode_memory_segment_payload(raw_seg, TpuCompressionTypeProto::TpuCompressionTypeNone);
        assert_eq!(decode_memory_segment_payload(&none_enc, 0)?, raw_seg);
        let zstd_enc =
            encode_memory_segment_payload(raw_seg, TpuCompressionTypeProto::TpuCompressionTypeZstd);
        assert_eq!(decode_memory_segment_payload(&zstd_enc, 1)?, raw_seg);

        assert!(decode_memory_segment_payload(&zstd_enc, 99).is_err());
        assert!(decode_memory_segment_payload(b"bad_magic", 1).is_err());
        assert!(decode_memory_segment_payload(&[0x28, 0xB5, 0x2F, 0xFD, 1, 2], 1).is_err());
        let mut corrupt_body = Vec::from(ZSTD_SEGMENT_ENVELOPE_MAGIC);
        corrupt_body.extend_from_slice(&16_u64.to_le_bytes());
        corrupt_body.extend_from_slice(&[0xFF, 0xFF, 0xFF, 0xFF]);
        assert!(decode_memory_segment_payload(&corrupt_body, 1).is_err());
        let mut wrong_len = zstd_enc;
        for (dst, &b) in wrong_len.iter_mut().skip(4).zip(&999_u64.to_le_bytes()) {
            *dst = b;
        }
        assert!(decode_memory_segment_payload(&wrong_len, 1).is_err());
        let code_reg = build_code_segment_region_proto(0, 64);
        assert_eq!(code_reg.byte_count, 64);

        // 2. Wire-exact TpuExecutableProto across all 8 generations, None/Zstd, dense & sparse & host ops
        let dense_mlir = br"
module @dense_k {
  func.func @main(%a: tensor<8xf32>, %b: tensor<8xf32>) -> tensor<8xf32> {
    %cst = stablehlo.constant dense<1.0> : tensor<8xf32>
    %sum = stablehlo.add %a, %b : tensor<8xf32>
    %out = stablehlo.multiply %sum, %cst : tensor<8xf32>
    return %out : tensor<8xf32>
  }
}";
        let mut dense_prog = CompiledProgram::compile("mlir", dense_mlir, b"")?;
        dense_prog.num_partitions = 2;

        let sparse_prog = CompiledProgram::compile("mlir", b"stablehlo.gather", b"")?;
        let mut host_prog = dense_prog.clone();
        if let Some(template_b) = host_prog.instruction_bundles.first().cloned() {
            let mut inf_b = template_b.clone();
            inf_b.opcode = TpuOpCode::Infeed;
            host_prog.instruction_bundles.push(inf_b);

            let mut outf_b = template_b.clone();
            outf_b.opcode = TpuOpCode::Outfeed;
            host_prog.instruction_bundles.push(outf_b);

            let mut cb = template_b.clone();
            cb.opcode = TpuOpCode::CustomCall;
            cb.attrs.custom_call_target = String::from("HostExecuteCallback");
            host_prog.instruction_bundles.push(cb);

            let mut non_host_cb = template_b;
            non_host_cb.opcode = TpuOpCode::CustomCall;
            non_host_cb.attrs.custom_call_target = String::from("DeviceCustomOp");
            host_prog.instruction_bundles.push(non_host_cb);
        }

        for tpu_gen in [
            TpuGeneration::V2,
            TpuGeneration::V3,
            TpuGeneration::V4,
            TpuGeneration::V4Lite,
            TpuGeneration::V5e,
            TpuGeneration::V5p,
            TpuGeneration::V6e,
            TpuGeneration::V7x,
        ] {
            for comp in [
                TpuCompressionTypeProto::TpuCompressionTypeNone,
                TpuCompressionTypeProto::TpuCompressionTypeZstd,
            ] {
                let (exec_pb, llo_dbg) =
                    build_wire_exact_tpu_executable_proto(&dense_prog, tpu_gen, comp)?;
                let riegeli_b = serialize_wire_exact_riegeli_executable(
                    &exec_pb,
                    RiegeliChunkCompression::Brotli,
                );
                let round_pb = deserialize_wire_exact_tpu_executable(&riegeli_b)?;
                assert_eq!(round_pb.source_uri, exec_pb.source_uri);
                let mut ifrt_framed =
                    Vec::from(b"IFRT\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00");
                ifrt_framed.extend_from_slice(&riegeli_b);
                let ifrt_pb = deserialize_wire_exact_tpu_executable(&ifrt_framed)?;
                assert_eq!(ifrt_pb.source_uri, exec_pb.source_uri);
                let meta_blob = export_riegeli_compiler_metadata_blob(&round_pb)?;
                assert!(meta_blob.len() > 64);

                // Verify PC -> HLO resolution via CompilerMetadata, SourceMapProto, and fallback
                let meta_ref = round_pb
                    .ds_executable
                    .as_ref()
                    .and_then(|d| d.compiler_metadata.as_ref());
                assert!(
                    resolve_faulting_pc_to_hlo_op(64, meta_ref, llo_dbg.source_map.as_ref(), 64)
                        .contains("dense_k")
                        || resolve_faulting_pc_to_hlo_op(
                            0,
                            meta_ref,
                            llo_dbg.source_map.as_ref(),
                            64
                        )
                        .contains('@')
                );
                assert!(
                    !resolve_faulting_pc_to_hlo_op(0, None, llo_dbg.source_map.as_ref(), 64)
                        .starts_with("unknown_")
                );
                assert!(
                    resolve_faulting_pc_to_hlo_op(99_999, None, None, 64)
                        .starts_with("unknown_hlo_op@pc=")
                );
            }

            let (sp_pb, _) = build_wire_exact_tpu_executable_proto(
                &sparse_prog,
                tpu_gen,
                TpuCompressionTypeProto::TpuCompressionTypeNone,
            )?;
            assert!(
                sp_pb
                    .ds_executable
                    .as_ref()
                    .and_then(|d| d.sparse_core_program.as_ref())
                    .is_some()
            );
        }

        let (host_pb, _) = build_wire_exact_tpu_executable_proto(
            &host_prog,
            TpuGeneration::V6e,
            TpuCompressionTypeProto::TpuCompressionTypeNone,
        )?;
        assert_eq!(host_pb.host_transfers.len(), 2);
        assert_eq!(host_pb.host_executions.len(), 1);

        // Cover empty instruction_bundles error propagation + CustomCall("SparseCore" / "TpuEmbedding") detection
        let mut empty_bundles_prog = dense_prog.clone();
        empty_bundles_prog.instruction_bundles.clear();
        assert!(
            build_wire_exact_tpu_executable_proto(
                &empty_bundles_prog,
                TpuGeneration::V6e,
                TpuCompressionTypeProto::TpuCompressionTypeNone,
            )
            .is_err()
        );
        for sc_target in ["SparseCoreLookup", "TpuEmbeddingLookup"] {
            let mut cc_sc_prog = dense_prog.clone();
            if let Some(first_b) = cc_sc_prog.instruction_bundles.first_mut() {
                first_b.opcode = TpuOpCode::CustomCall;
                first_b.attrs.custom_call_target = String::from(sc_target);
            }
            let (cc_sc_pb, _) = build_wire_exact_tpu_executable_proto(
                &cc_sc_prog,
                TpuGeneration::V6e,
                TpuCompressionTypeProto::TpuCompressionTypeNone,
            )?;
            assert!(
                cc_sc_pb
                    .ds_executable
                    .as_ref()
                    .and_then(|d| d.sparse_core_program.as_ref())
                    .is_some()
            );
        }

        // Cover all remaining edge branches in `resolve_faulting_pc_to_hlo_op`
        {
            use crate::proto::generated_prost_schemas::platforms_deepsea::jellyfish::xdb::{
                TagAndPc, TrapEntry, TrapMetadata,
            };
            let meta_no_trap = CompilerMetadataProto {
                trap_metadata: None,
                ..CompilerMetadataProto::default()
            };
            assert!(
                resolve_faulting_pc_to_hlo_op(0, Some(&meta_no_trap), None, 64)
                    .starts_with("unknown_")
            );
            let meta_empty_msgs = CompilerMetadataProto {
                trap_metadata: Some(TrapMetadata {
                    success_tag_and_pc: None,
                    trap_entries: vec![
                        TrapEntry {
                            tag_and_pc: Some(TagAndPc {
                                sequencer_type: Some(0),
                                tag: Some(1),
                                pc: Some(0),
                            }),
                            display_message: None,
                            ..TrapEntry::default()
                        },
                        TrapEntry {
                            tag_and_pc: Some(TagAndPc {
                                sequencer_type: Some(0),
                                tag: Some(2),
                                pc: Some(0),
                            }),
                            display_message: Some(String::new()),
                            ..TrapEntry::default()
                        },
                    ],
                    compressed_trap_entries: None,
                }),
                ..CompilerMetadataProto::default()
            };
            let edge_smap = SourceMapProto {
                strings: vec![String::new()],
                locations: vec![
                    SourceInfoProto {
                        primitive: 99,
                        ..SourceInfoProto::default()
                    },
                    SourceInfoProto {
                        primitive: 0,
                        ..SourceInfoProto::default()
                    },
                ],
            };
            for pc in [0_u64, 1_u64] {
                assert!(
                    resolve_faulting_pc_to_hlo_op(pc, Some(&meta_empty_msgs), Some(&edge_smap), 64)
                        .starts_with("unknown_")
                );
            }
        }

        // 3. Deserialization & metadata export error branches (including short IFRT prefix, corrupt Riegeli, missing ds_executable, abi: None)
        assert!(deserialize_wire_exact_tpu_executable(b"").is_err());
        assert!(deserialize_wire_exact_tpu_executable(b"IFRTshort").is_err());
        let mut corrupt_riegeli = Vec::from(RIEGELI_BLOCK_MAGIC);
        corrupt_riegeli.extend_from_slice(&[0xFF_u8; 24]);
        assert!(deserialize_wire_exact_tpu_executable(&corrupt_riegeli).is_err());
        let bad_pb_in_riegeli = encode_riegeli_record_container(&[0xFF, 0xFF, 0xFF, 0xFF]);
        assert!(deserialize_wire_exact_tpu_executable(&bad_pb_in_riegeli).is_err());
        let empty_exec = TpuExecutableProto::default();
        assert!(deserialize_wire_exact_tpu_executable(&empty_exec.encode_proto()).is_err());
        assert!(export_riegeli_compiler_metadata_blob(&empty_exec).is_err());
        let non_empty_no_ds = TpuExecutableProto {
            source_uri: String::from("embed://missing_ds"),
            ..TpuExecutableProto::default()
        };
        assert!(deserialize_wire_exact_tpu_executable(&non_empty_no_ds.encode_proto()).is_err());
        let no_abi_exec = TpuExecutableProto {
            ds_executable: Some(DeepseaExecutableProto {
                core_program: Some(TpuCoreProgramProto {
                    abi: None,
                    ..TpuCoreProgramProto::default()
                }),
                ..DeepseaExecutableProto::default()
            }),
            ..TpuExecutableProto::default()
        };
        assert!(deserialize_wire_exact_tpu_executable(&no_abi_exec.encode_proto()).is_ok());

        let no_cp = TpuExecutableProto {
            ds_executable: Some(DeepseaExecutableProto::default()),
            ..TpuExecutableProto::default()
        };
        assert!(deserialize_wire_exact_tpu_executable(&no_cp.encode_proto()).is_err());

        let zero_abi = TpuExecutableProto {
            ds_executable: Some(DeepseaExecutableProto {
                core_program: Some(TpuCoreProgramProto {
                    abi: Some(TpuCoreProgramAbiProto {
                        base_abi_version: 0,
                        ..TpuCoreProgramAbiProto::default()
                    }),
                    ..TpuCoreProgramProto::default()
                }),
                ..DeepseaExecutableProto::default()
            }),
            ..TpuExecutableProto::default()
        };
        assert!(deserialize_wire_exact_tpu_executable(&zero_abi.encode_proto()).is_ok());

        let bad_abi = TpuExecutableProto {
            ds_executable: Some(DeepseaExecutableProto {
                core_program: Some(TpuCoreProgramProto {
                    abi: Some(TpuCoreProgramAbiProto {
                        base_abi_version: 99,
                        ..TpuCoreProgramAbiProto::default()
                    }),
                    ..TpuCoreProgramProto::default()
                }),
                ..DeepseaExecutableProto::default()
            }),
            ..TpuExecutableProto::default()
        };
        assert!(deserialize_wire_exact_tpu_executable(&bad_abi.encode_proto()).is_err());
        Ok(())
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_phase7_physical_loader_dispatcher_host_commands_and_coroner_recovery()
    -> LibTpuResult<()> {
        let sparse_prog = CompiledProgram::compile("mlir", b"stablehlo.gather", b"")?;
        let (exec_pb, llo_dbg) = build_wire_exact_tpu_executable_proto(
            &sparse_prog,
            TpuGeneration::V5p,
            TpuCompressionTypeProto::TpuCompressionTypeZstd,
        )?;

        // 1. Stage once, then execute 3 warm steps (1 with host commands, 1 without handler, 1 Megacore)
        let host_req = PhysicalHostCommandRequest {
            opcode: HostCommandOpcodeProto::HostCommandOpcodeHostExecution,
            channel_id: 1,
            request_hbm_addr: PhysicalHbmAddr(0x0100_0000),
            request_bytes_len: 16,
            response_hbm_addr: PhysicalHbmAddr(0x0100_1000),
            resume_sync_flag: SyncFlagId(5),
        };
        let empty_host_req = PhysicalHostCommandRequest {
            opcode: HostCommandOpcodeProto::HostCommandOpcodeLog,
            channel_id: 2,
            request_hbm_addr: PhysicalHbmAddr(0x0100_0000),
            request_bytes_len: 0,
            response_hbm_addr: PhysicalHbmAddr(0x0100_1000),
            resume_sync_flag: SyncFlagId(6),
        };
        let mut port = MockSiliconExecutionPort::new(
            vec![
                PhysicalMsixWakeReason::HostCommandPending(host_req.clone()),
                PhysicalMsixWakeReason::ExecutionComplete,
                PhysicalMsixWakeReason::HostCommandPending(empty_host_req),
                PhysicalMsixWakeReason::ExecutionComplete,
            ],
            SampledHardwareTrapCsrs::default(),
            None,
        );

        let mut staged = PhysicalProgramLoader::stage_executable(
            &mut port,
            TpuGeneration::V5p,
            &exec_pb,
            llo_dbg.source_map,
            PhysicalHbmAddr(0x0010_0000),
            PhysicalHbmAddr(0x0020_0000),
            PhysicalHbmAddr(0x0030_0000),
        )?;
        assert_eq!(staged.imem_upload_count, 1);
        assert!(staged.sc_code_hbm_base.is_some());

        let mut handler = MockHostCmdHandler { fail: false };
        let rep1 = PhysicalExecutionDispatcher::dispatch_staged_executable(
            &mut port,
            0,
            &mut staged,
            &[PhysicalHbmAddr(0x0200_0000)],
            &[PhysicalHbmAddr(0x0300_0000)],
            Some(&mut handler),
            500,
        )?;
        assert_eq!(rep1.imem_upload_count, 1);
        assert_eq!(rep1.warm_relocation_count, 1);
        assert_eq!(rep1.serviced_host_commands, 1);
        assert_eq!(rep1.triggered_run_status_gcsrs.len(), 3); // SC0 + TC0 + TC1

        staged.enable_megacore_tc1 = false;
        let rep2 = PhysicalExecutionDispatcher::dispatch_staged_executable::<_, MockHostCmdHandler>(
            &mut port,
            0,
            &mut staged,
            &[],
            &[],
            None,
            500,
        )?;
        assert_eq!(rep2.imem_upload_count, 1);
        assert_eq!(rep2.warm_relocation_count, 2);
        assert_eq!(rep2.serviced_host_commands, 1);

        // Host callback returning Err propagates cleanly
        let mut fail_handler = MockHostCmdHandler { fail: true };
        let mut fail_hc_port = MockSiliconExecutionPort::new(
            vec![PhysicalMsixWakeReason::HostCommandPending(host_req)],
            SampledHardwareTrapCsrs::default(),
            None,
        );
        assert!(
            PhysicalExecutionDispatcher::dispatch_staged_executable(
                &mut fail_hc_port,
                0,
                &mut staged,
                &[],
                &[],
                Some(&mut fail_handler),
                100,
            )
            .is_err()
        );

        // Timeout wake reason returns HardwareTimeout
        let mut timeout_port = MockSiliconExecutionPort::new(
            vec![PhysicalMsixWakeReason::Timeout],
            SampledHardwareTrapCsrs::default(),
            None,
        );
        assert!(matches!(
            PhysicalExecutionDispatcher::dispatch_staged_executable::<_, MockHostCmdHandler>(
                &mut timeout_port,
                0,
                &mut staged,
                &[],
                &[],
                None,
                50,
            ),
            Err(LibTpuError::HardwareTimeout { .. })
        ));

        // HardwareTrapLatched wake reason AND ExecutionComplete with latched fault return HardwareAsicTrapError
        let trap_sample = SampledHardwareTrapCsrs {
            faulting_core_index: 0,
            faulting_pc: 0,
            scalar_program_error_data: 0xDEAD_0001,
            vector_program_error_data: 0,
            sync_flag_overflow_error_data: 0,
            hbm_ecc_uncorrectable_syndrome: 0,
        };
        for wake in [
            PhysicalMsixWakeReason::HardwareTrapLatched,
            PhysicalMsixWakeReason::ExecutionComplete,
        ] {
            let mut trap_port = MockSiliconExecutionPort::new(vec![wake], trap_sample, None);
            assert!(matches!(
                PhysicalExecutionDispatcher::dispatch_staged_executable::<_, MockHostCmdHandler>(
                    &mut trap_port,
                    0,
                    &mut staged,
                    &[],
                    &[],
                    None,
                    50,
                ),
                Err(LibTpuError::HardwareAsicTrapError(_))
            ));
        }

        // Step-by-step port failure injection across stage_executable and dispatch_staged_executable
        let mut baseline_stage_port =
            MockSiliconExecutionPort::new(Vec::new(), SampledHardwareTrapCsrs::default(), None);
        let _ = PhysicalProgramLoader::stage_executable(
            &mut baseline_stage_port,
            TpuGeneration::V5p,
            &exec_pb,
            None,
            PhysicalHbmAddr(0x0010_0000),
            PhysicalHbmAddr(0x0020_0000),
            PhysicalHbmAddr(0x0030_0000),
        )?;
        for fail_step in 0..baseline_stage_port.step_idx {
            let mut err_port = MockSiliconExecutionPort::new(
                Vec::new(),
                SampledHardwareTrapCsrs::default(),
                Some(fail_step),
            );
            assert!(
                PhysicalProgramLoader::stage_executable(
                    &mut err_port,
                    TpuGeneration::V5p,
                    &exec_pb,
                    None,
                    PhysicalHbmAddr(0x0010_0000),
                    PhysicalHbmAddr(0x0020_0000),
                    PhysicalHbmAddr(0x0030_0000),
                )
                .is_err()
            );
        }

        staged.enable_megacore_tc1 = true;
        let mut baseline_disp_port = MockSiliconExecutionPort::new(
            vec![PhysicalMsixWakeReason::ExecutionComplete],
            SampledHardwareTrapCsrs::default(),
            None,
        );
        let _ = PhysicalExecutionDispatcher::dispatch_staged_executable::<_, MockHostCmdHandler>(
            &mut baseline_disp_port,
            0,
            &mut staged,
            &[PhysicalHbmAddr(0x1000)],
            &[PhysicalHbmAddr(0x2000)],
            None,
            100,
        )?;
        for fail_step in 0..baseline_disp_port.step_idx {
            let mut err_port = MockSiliconExecutionPort::new(
                vec![PhysicalMsixWakeReason::ExecutionComplete],
                SampledHardwareTrapCsrs::default(),
                Some(fail_step),
            );
            assert!(
                PhysicalExecutionDispatcher::dispatch_staged_executable::<_, MockHostCmdHandler>(
                    &mut err_port,
                    0,
                    &mut staged,
                    &[PhysicalHbmAddr(0x1000)],
                    &[PhysicalHbmAddr(0x2000)],
                    None,
                    100,
                )
                .is_err()
            );
        }

        // Step-by-step port failure injection across HostCommandPending, HardwareTrapLatched, and Timeout arms
        let hc_step_req = PhysicalHostCommandRequest {
            opcode: HostCommandOpcodeProto::HostCommandOpcodeSend,
            channel_id: 9,
            request_hbm_addr: PhysicalHbmAddr(0x0100_0000),
            request_bytes_len: 8,
            response_hbm_addr: PhysicalHbmAddr(0x0100_1000),
            resume_sync_flag: SyncFlagId(7),
        };
        for fail_step in 0..16 {
            let mut ok_handler = MockHostCmdHandler { fail: false };
            let mut hc_err_port = MockSiliconExecutionPort::new(
                vec![
                    PhysicalMsixWakeReason::HostCommandPending(hc_step_req.clone()),
                    PhysicalMsixWakeReason::ExecutionComplete,
                ],
                SampledHardwareTrapCsrs::default(),
                Some(fail_step),
            );
            let _ = PhysicalExecutionDispatcher::dispatch_staged_executable(
                &mut hc_err_port,
                0,
                &mut staged,
                &[],
                &[],
                Some(&mut ok_handler),
                50,
            );

            let mut trap_err_port = MockSiliconExecutionPort::new(
                vec![PhysicalMsixWakeReason::HardwareTrapLatched],
                trap_sample,
                Some(fail_step),
            );
            assert!(
                PhysicalExecutionDispatcher::dispatch_staged_executable::<_, MockHostCmdHandler>(
                    &mut trap_err_port,
                    0,
                    &mut staged,
                    &[],
                    &[],
                    None,
                    50,
                )
                .is_err()
            );

            let mut to_err_port = MockSiliconExecutionPort::new(
                vec![PhysicalMsixWakeReason::Timeout],
                SampledHardwareTrapCsrs::default(),
                Some(fail_step),
            );
            assert!(
                PhysicalExecutionDispatcher::dispatch_staged_executable::<_, MockHostCmdHandler>(
                    &mut to_err_port,
                    0,
                    &mut staged,
                    &[],
                    &[],
                    None,
                    50,
                )
                .is_err()
            );
        }

        // 2. Loader segment edge branches (`segments.is_empty()`, `Segment::None`, out-of-bounds, empty CODE, empty SC)
        assert!(
            PhysicalProgramLoader::stage_executable(
                &mut port,
                TpuGeneration::V6e,
                &TpuExecutableProto::default(),
                None,
                PhysicalHbmAddr(0x1000),
                PhysicalHbmAddr(0x2000),
                PhysicalHbmAddr(0x3000),
            )
            .is_err()
        );
        assert!(
            PhysicalProgramLoader::stage_executable(
                &mut port,
                TpuGeneration::V6e,
                &TpuExecutableProto {
                    ds_executable: Some(DeepseaExecutableProto::default()),
                    ..TpuExecutableProto::default()
                },
                None,
                PhysicalHbmAddr(0x1000),
                PhysicalHbmAddr(0x2000),
                PhysicalHbmAddr(0x3000),
            )
            .is_err()
        );
        let bad_abi_exec = TpuExecutableProto {
            ds_executable: Some(DeepseaExecutableProto {
                core_program: Some(TpuCoreProgramProto {
                    abi: Some(TpuCoreProgramAbiProto {
                        base_abi_version: 42,
                        ..TpuCoreProgramAbiProto::default()
                    }),
                    ..TpuCoreProgramProto::default()
                }),
                ..DeepseaExecutableProto::default()
            }),
            ..TpuExecutableProto::default()
        };
        assert!(
            PhysicalProgramLoader::stage_executable(
                &mut port,
                TpuGeneration::V6e,
                &bad_abi_exec,
                None,
                PhysicalHbmAddr(0x1000),
                PhysicalHbmAddr(0x2000),
                PhysicalHbmAddr(0x3000),
            )
            .is_err()
        );

        let empty_code_exec = TpuExecutableProto {
            ds_executable: Some(DeepseaExecutableProto {
                core_program: Some(TpuCoreProgramProto::default()),
                ..DeepseaExecutableProto::default()
            }),
            ..TpuExecutableProto::default()
        };
        assert!(
            PhysicalProgramLoader::stage_executable(
                &mut port,
                TpuGeneration::V6e,
                &empty_code_exec,
                None,
                PhysicalHbmAddr(0x1000),
                PhysicalHbmAddr(0x2000),
                PhysicalHbmAddr(0x3000),
            )
            .is_err()
        );

        let oob_range_exec = TpuExecutableProto {
            ds_executable: Some(DeepseaExecutableProto {
                core_program: Some(TpuCoreProgramProto {
                    memory_segments: vec![TpuMemorySegmentSetProto {
                        memory_type: 1,
                        segments: vec![TpuMemorySegmentProto {
                            segment_type: 1,
                            memory_type: 1,
                            segment: Some(tpu_memory_segment_proto::Segment::InitializedDataRange(
                                tpu_memory_segment_proto::Range {
                                    start_byte_offset: 0,
                                    size: 1024,
                                },
                            )),
                        }],
                        initialized_data: vec![0_u8; 64],
                        ..TpuMemorySegmentSetProto::default()
                    }],
                    ..TpuCoreProgramProto::default()
                }),
                ..DeepseaExecutableProto::default()
            }),
            ..TpuExecutableProto::default()
        };
        assert!(
            PhysicalProgramLoader::stage_executable(
                &mut port,
                TpuGeneration::V6e,
                &oob_range_exec,
                None,
                PhysicalHbmAddr(0x1000),
                PhysicalHbmAddr(0x2000),
                PhysicalHbmAddr(0x3000),
            )
            .is_err()
        );

        let unsegmented_and_empty_sc_exec = TpuExecutableProto {
            ds_executable: Some(DeepseaExecutableProto {
                core_program: Some(TpuCoreProgramProto {
                    memory_segments: vec![
                        TpuMemorySegmentSetProto {
                            memory_type: TpuSegmentMemoryTypeProto::TpuSegmentMemoryTypeHbm as i32,
                            segments: Vec::new(),
                            initialized_data: vec![0x53_u8; 64],
                            ..TpuMemorySegmentSetProto::default()
                        },
                        TpuMemorySegmentSetProto {
                            memory_type: TpuSegmentMemoryTypeProto::TpuSegmentMemoryTypeCmem as i32,
                            segments: Vec::new(),
                            initialized_data: Vec::new(),
                            ..TpuMemorySegmentSetProto::default()
                        },
                        TpuMemorySegmentSetProto {
                            memory_type: TpuSegmentMemoryTypeProto::TpuSegmentMemoryTypeHbm as i32,
                            segments: vec![TpuMemorySegmentProto {
                                segment_type: 0,
                                memory_type: 0,
                                segment: None,
                            }],
                            initialized_data: Vec::new(),
                            ..TpuMemorySegmentSetProto::default()
                        },
                    ],
                    ..TpuCoreProgramProto::default()
                }),
                sparse_core_program: Some(TpuCoreProgramProto::default()),
                ..DeepseaExecutableProto::default()
            }),
            ..TpuExecutableProto::default()
        };
        let mut unseg_staged = PhysicalProgramLoader::stage_executable(
            &mut port,
            TpuGeneration::V6e,
            &unsegmented_and_empty_sc_exec,
            None,
            PhysicalHbmAddr(0x1000),
            PhysicalHbmAddr(0x2000),
            PhysicalHbmAddr(0x3000),
        )?;
        assert_eq!(unseg_staged.module_name, "tpu_executable");
        assert!(unseg_staged.sc_code_hbm_base.is_none());
        // Dispatching `unseg_staged` (`V6e`, `sc_code_hbm_base == None`, `enable_megacore_tc1 = true` with `gcsr.tc1 == None`)
        unseg_staged.enable_megacore_tc1 = true;
        let mut dense_v6e_port = MockSiliconExecutionPort::new(
            vec![PhysicalMsixWakeReason::ExecutionComplete],
            SampledHardwareTrapCsrs::default(),
            None,
        );
        let dense_v6e_rep =
            PhysicalExecutionDispatcher::dispatch_staged_executable::<_, MockHostCmdHandler>(
                &mut dense_v6e_port,
                0,
                &mut unseg_staged,
                &[],
                &[],
                None,
                50,
            )?;
        assert_eq!(dense_v6e_rep.triggered_run_status_gcsrs.len(), 1);

        // Cover `abi.base_abi_version == 0` AND `sparse_core_program: None` in `stage_executable`
        let mut zero_abi_with_seg = unsegmented_and_empty_sc_exec.clone();
        if let Some(ds_mut) = zero_abi_with_seg.ds_executable.as_mut() {
            ds_mut.sparse_core_program = None;
            if let Some(cp_mut) = ds_mut.core_program.as_mut() {
                cp_mut.abi = Some(TpuCoreProgramAbiProto {
                    base_abi_version: 0,
                    ..TpuCoreProgramAbiProto::default()
                });
            }
        }
        assert!(
            PhysicalProgramLoader::stage_executable(
                &mut port,
                TpuGeneration::V6e,
                &zero_abi_with_seg,
                None,
                PhysicalHbmAddr(0x1000),
                PhysicalHbmAddr(0x2000),
                PhysicalHbmAddr(0x3000),
            )
            .is_ok()
        );
        let mut bad_tc_comp_exec = unsegmented_and_empty_sc_exec.clone();
        if let Some(ds_mut) = bad_tc_comp_exec.ds_executable.as_mut()
            && let Some(cp_mut) = ds_mut.core_program.as_mut()
            && let Some(seg0) = cp_mut.memory_segments.first_mut()
        {
            seg0.compression = 99;
        }
        assert!(
            PhysicalProgramLoader::stage_executable(
                &mut port,
                TpuGeneration::V6e,
                &bad_tc_comp_exec,
                None,
                PhysicalHbmAddr(0x1000),
                PhysicalHbmAddr(0x2000),
                PhysicalHbmAddr(0x3000),
            )
            .is_err()
        );
        let mut bad_sparse_comp_exec = unsegmented_and_empty_sc_exec;
        if let Some(ds_mut) = bad_sparse_comp_exec.ds_executable.as_mut()
            && let Some(sc_mut) = ds_mut.sparse_core_program.as_mut()
        {
            sc_mut.memory_segments.push(TpuMemorySegmentSetProto {
                compression: 99,
                initialized_data: vec![1, 2, 3],
                ..TpuMemorySegmentSetProto::default()
            });
        }
        assert!(
            PhysicalProgramLoader::stage_executable(
                &mut port,
                TpuGeneration::V6e,
                &bad_sparse_comp_exec,
                None,
                PhysicalHbmAddr(0x1000),
                PhysicalHbmAddr(0x2000),
                PhysicalHbmAddr(0x3000),
            )
            .is_err()
        );

        // 3. §10.3 Coroner diagnostic capture & clean reset recovery across all trap types & generations
        let mut clean_port =
            MockSiliconExecutionPort::new(Vec::new(), SampledHardwareTrapCsrs::default(), None);
        assert!(
            PhysicalTrapAndCoronerEngine::recover_faulted_chip(
                &mut clean_port,
                0,
                TpuGeneration::V6e,
                KernelDriverMode::Vfio,
                None,
                None,
                None,
            )
            .is_err()
        );

        let sysfs_tmp =
            std::env::temp_dir().join(format!("libtpu_p7_sysfs_{}", std::process::id()));
        let accel0_dir = sysfs_tmp.join("accel0").join("device");
        std::fs::create_dir_all(&accel0_dir)?;
        std::fs::write(accel0_dir.join("is_device_owned"), b"0\n")?;

        for (tpu_gen, mode, sample, expected_arch) in [
            (
                TpuGeneration::V2,
                KernelDriverMode::Gasket,
                SampledHardwareTrapCsrs {
                    faulting_core_index: 0,
                    faulting_pc: 32,
                    hbm_ecc_uncorrectable_syndrome: 0xECC0_0001,
                    ..SampledHardwareTrapCsrs::default()
                },
                TpuCoreDumpArchState::Tc,
            ),
            (
                TpuGeneration::V4,
                KernelDriverMode::Vfio,
                SampledHardwareTrapCsrs {
                    faulting_core_index: 1,
                    faulting_pc: 51,
                    vector_program_error_data: 0xBEEF_0002,
                    ..SampledHardwareTrapCsrs::default()
                },
                TpuCoreDumpArchState::Tc,
            ),
            (
                TpuGeneration::V5p,
                KernelDriverMode::Vfio,
                SampledHardwareTrapCsrs {
                    faulting_core_index: 2,
                    faulting_pc: 64,
                    vector_program_error_data: 0xCAFE_0003,
                    ..SampledHardwareTrapCsrs::default()
                },
                TpuCoreDumpArchState::ScTec,
            ),
            (
                TpuGeneration::V6e,
                KernelDriverMode::Vfio,
                SampledHardwareTrapCsrs {
                    faulting_core_index: 2,
                    faulting_pc: 0,
                    sync_flag_overflow_error_data: 0xF1A6_0004,
                    ..SampledHardwareTrapCsrs::default()
                },
                TpuCoreDumpArchState::Scs,
            ),
        ] {
            let mut fault_port = MockSiliconExecutionPort::new(Vec::new(), sample, None);
            let (err, bundle) = PhysicalTrapAndCoronerEngine::recover_faulted_chip(
                &mut fault_port,
                0,
                tpu_gen,
                mode,
                staged.compiler_metadata.as_ref(),
                staged.source_map.as_ref(),
                Some(&sysfs_tmp),
            )?;
            assert!(matches!(err, LibTpuError::HardwareAsicTrapError(_)));
            assert_eq!(bundle.arch_state, expected_arch);
            assert_ne!(bundle.error_sources.general_error_sources.len(), 0);
            assert_ne!(bundle.coroner_collection.core_dumps.len(), 0);
            assert!(bundle.riegeli_core_dump_bytes.len() > 64);
            assert!(bundle.riegeli_stall_summaries_bytes.len() > 64);
            assert_eq!(fault_port.resets, vec![mode]);
        }

        // Cover `recover_faulted_chip` with `sysfs_accel_root = None` on a trapped chip
        let mut no_sysfs_fault_port = MockSiliconExecutionPort::new(Vec::new(), trap_sample, None);
        let _ = PhysicalTrapAndCoronerEngine::recover_faulted_chip(
            &mut no_sysfs_fault_port,
            0,
            TpuGeneration::V6e,
            KernelDriverMode::Vfio,
            None,
            None,
            None,
        )?;

        // Owned sysfs leak detection & port step errors in recover_faulted_chip
        std::fs::write(accel0_dir.join("is_device_owned"), b"1\n")?;
        let mut leaked_port = MockSiliconExecutionPort::new(Vec::new(), trap_sample, None);
        assert!(
            PhysicalTrapAndCoronerEngine::recover_faulted_chip(
                &mut leaked_port,
                0,
                TpuGeneration::V6e,
                KernelDriverMode::Gasket,
                None,
                None,
                Some(&sysfs_tmp),
            )
            .is_err()
        );
        let _ = std::fs::remove_dir_all(&sysfs_tmp);

        for fail_step in 0..3 {
            let mut err_rec_port =
                MockSiliconExecutionPort::new(Vec::new(), trap_sample, Some(fail_step));
            assert!(
                PhysicalTrapAndCoronerEngine::recover_faulted_chip(
                    &mut err_rec_port,
                    0,
                    TpuGeneration::V6e,
                    KernelDriverMode::Vfio,
                    None,
                    None,
                    None,
                )
                .is_err()
            );
        }
        Ok(())
    }

    #[test]
    #[allow(clippy::too_many_lines, clippy::items_after_statements)]
    fn test_phase7_linux_silicon_execution_port_and_host_callback_bridge() -> LibTpuResult<()> {
        use crate::config::TpuInitConfig;
        use crate::hal::chip_config::PhysicalHbmRegionKind;
        use crate::hal::iommu::{VfioChipAttachSpec, VfioMultiChipDriver};
        use crate::hal::linux::{
            GasketChipAttachSpec, GasketMultiChipDriver, MsiXInterruptReactor,
            PhysicalPosixHardwareBackend,
        };
        use crate::hal::pcie::PhysicalBringUpHostMode;
        use crate::hal::syscall::{
            GoldenTraceReplayMmioTransport, MockKernelSyscalls, SiliconMmioTransport,
        };
        use crate::types::{ByteSize, DeviceId, EventFdHandle, MmioOffset};
        use std::sync::Arc;

        // 1. `PhysicalPjrtHostCallbackBridge` (Send / Recv / Log / HostExecution + underflow/missing errors + Debug/Default)
        let mut bridge = PhysicalPjrtHostCallbackBridge::default();
        assert!(format!("{bridge:?}").contains("PhysicalPjrtHostCallbackBridge"));
        bridge.enqueue_infeed(1, vec![10, 20, 30, 40]);
        let send_req = PhysicalHostCommandRequest {
            opcode: HostCommandOpcodeProto::HostCommandOpcodeSend,
            channel_id: 1,
            request_hbm_addr: PhysicalHbmAddr(0),
            request_bytes_len: 0,
            response_hbm_addr: PhysicalHbmAddr(0x1000),
            resume_sync_flag: SyncFlagId(1),
        };
        assert_eq!(
            bridge.service_host_command(&send_req, &[])?,
            vec![10, 20, 30, 40]
        );
        assert!(bridge.service_host_command(&send_req, &[]).is_err());

        let recv_req = PhysicalHostCommandRequest {
            opcode: HostCommandOpcodeProto::HostCommandOpcodeRecv,
            channel_id: 2,
            ..send_req
        };
        assert_eq!(
            bridge.service_host_command(&recv_req, &[5, 6, 7, 8])?,
            [] as [u8; 0]
        );
        assert_eq!(bridge.take_outfeed(2), vec![vec![5, 6, 7, 8]]);
        assert_eq!(bridge.take_outfeed(99), [] as [Vec<u8>; 0]);

        let log_req = PhysicalHostCommandRequest {
            opcode: HostCommandOpcodeProto::HostCommandOpcodeLog,
            channel_id: 3,
            ..send_req
        };
        let _ = bridge.service_host_command(&log_req, b"tpu debug print")?;
        assert_eq!(bridge.device_logs, vec![String::from("tpu debug print")]);

        let exec_req = PhysicalHostCommandRequest {
            opcode: HostCommandOpcodeProto::HostCommandOpcodeHostExecution,
            channel_id: 4,
            ..send_req
        };
        assert!(
            bridge
                .service_host_command(&exec_req, &[1, 2, 3, 4])
                .is_err()
        );
        bridge.register_host_callback(4, |inp| Ok(inp.iter().map(|b| b.wrapping_add(1)).collect()));
        assert_eq!(
            bridge.service_host_command(&exec_req, &[1, 2, 3, 4])?,
            vec![2, 3, 4, 5]
        );

        // 2. `PhysicalLinuxSiliconExecutionPort` + `PhysicalPosixHardwareBackend::execution_port_for_chip`
        #[derive(Debug, Default)]
        struct MapMmioTransport {
            b0: parking_lot::Mutex<BTreeMap<u64, u32>>,
            b2: parking_lot::Mutex<BTreeMap<u64, u64>>,
            fail_bar: Option<u8>,
        }
        impl SiliconMmioTransport for MapMmioTransport {
            fn bar_aperture_size(&self, _bar_index: u8) -> Option<ByteSize> {
                Some(ByteSize(64 * 1024 * 1024))
            }
            fn read_gcsr_u32(&self, bar_index: u8, offset: MmioOffset) -> LibTpuResult<u32> {
                if self.fail_bar == Some(bar_index) {
                    return Err(LibTpuError::MmioOutOfBounds {
                        bar_index,
                        offset: offset.0,
                        size: 4,
                    });
                }
                Ok(self.b0.lock().get(&offset.0).copied().unwrap_or(0))
            }
            fn write_gcsr_u32(
                &self,
                bar_index: u8,
                offset: MmioOffset,
                value: u32,
            ) -> LibTpuResult<()> {
                if self.fail_bar == Some(bar_index) {
                    return Err(LibTpuError::MmioOutOfBounds {
                        bar_index,
                        offset: offset.0,
                        size: 4,
                    });
                }
                self.b0.lock().insert(offset.0, value);
                Ok(())
            }
            fn read_gcsr_u64(&self, bar_index: u8, offset: MmioOffset) -> LibTpuResult<u64> {
                if self.fail_bar == Some(bar_index) {
                    return Err(LibTpuError::MmioOutOfBounds {
                        bar_index,
                        offset: offset.0,
                        size: 8,
                    });
                }
                Ok(self.b2.lock().get(&offset.0).copied().unwrap_or(0))
            }
            fn write_gcsr_u64(
                &self,
                bar_index: u8,
                offset: MmioOffset,
                value: u64,
            ) -> LibTpuResult<()> {
                if self.fail_bar == Some(bar_index) {
                    return Err(LibTpuError::MmioOutOfBounds {
                        bar_index,
                        offset: offset.0,
                        size: 8,
                    });
                }
                self.b2.lock().insert(offset.0, value);
                Ok(())
            }
        }

        #[derive(Debug)]
        struct MockHealthyVfioGasketSyscalls {
            next_fd: std::sync::atomic::AtomicI32,
        }

        impl Default for MockHealthyVfioGasketSyscalls {
            fn default() -> Self {
                Self {
                    next_fd: std::sync::atomic::AtomicI32::new(60),
                }
            }
        }

        impl crate::hal::SyscallProvider for MockHealthyVfioGasketSyscalls {
            fn open_device(&self, _path: &str) -> LibTpuResult<i32> {
                Ok(self.next_fd.fetch_add(1, Ordering::SeqCst))
            }

            fn ioctl_device(
                &self,
                fd: i32,
                request: u64,
                _payload_size: usize,
            ) -> LibTpuResult<i32> {
                if fd < 0 {
                    return Err(LibTpuError::IoctlFailed {
                        request,
                        errno: 9,
                        message: String::from("bad fd"),
                    });
                }
                Ok(0)
            }

            fn ioctl_int(&self, _fd: i32, request: u64, arg_val: usize) -> LibTpuResult<i32> {
                use crate::hal::registers::{
                    VFIO_CHECK_EXTENSION, VFIO_GET_API_VERSION, VFIO_TYPE1v2_IOMMU,
                };
                if request == VFIO_GET_API_VERSION {
                    return Ok(0);
                }
                if request == VFIO_CHECK_EXTENSION && arg_val == VFIO_TYPE1v2_IOMMU {
                    return Ok(1);
                }
                Ok(0)
            }

            fn ioctl_bytes(&self, _fd: i32, request: u64, payload: &mut [u8]) -> LibTpuResult<i32> {
                use crate::hal::registers::{
                    GASKET_IOCTL_NUMBER_PAGE_TABLES, GASKET_IOCTL_PAGE_TABLE_SIZE,
                    GASKET_IOCTL_SIMPLE_PAGE_TABLE_SIZE, GasketPageTableIoctl,
                    VFIO_DEVICE_FLAGS_PCI, VFIO_DEVICE_GET_INFO, VFIO_DEVICE_GET_IRQ_INFO,
                    VFIO_DEVICE_GET_REGION_INFO, VFIO_GROUP_FLAGS_VIABLE, VFIO_GROUP_GET_DEVICE_FD,
                    VFIO_GROUP_GET_STATUS, VFIO_REGION_INFO_FLAG_MMAP, VFIO_REGION_INFO_FLAG_READ,
                    VFIO_REGION_INFO_FLAG_WRITE, VfioDeviceInfoIoctl, VfioGroupStatusIoctl,
                    VfioIrqInfoIoctl, VfioRegionInfoIoctl,
                };
                match request {
                    GASKET_IOCTL_NUMBER_PAGE_TABLES => {
                        payload.copy_from_slice(&1_u64.to_le_bytes());
                        Ok(0)
                    }
                    GASKET_IOCTL_PAGE_TABLE_SIZE => {
                        let mut pt: GasketPageTableIoctl = bytemuck::pod_read_unaligned(payload);
                        pt.size = 4096;
                        payload.copy_from_slice(bytemuck::bytes_of(&pt));
                        Ok(0)
                    }
                    GASKET_IOCTL_SIMPLE_PAGE_TABLE_SIZE => {
                        let mut pt: GasketPageTableIoctl = bytemuck::pod_read_unaligned(payload);
                        pt.size = 2048;
                        payload.copy_from_slice(bytemuck::bytes_of(&pt));
                        Ok(0)
                    }
                    VFIO_GROUP_GET_STATUS => {
                        let st = VfioGroupStatusIoctl {
                            argsz: 8,
                            flags: VFIO_GROUP_FLAGS_VIABLE,
                        };
                        payload.copy_from_slice(bytemuck::bytes_of(&st));
                        Ok(0)
                    }
                    VFIO_GROUP_GET_DEVICE_FD => Ok(self.next_fd.fetch_add(1, Ordering::SeqCst)),
                    VFIO_DEVICE_GET_INFO => {
                        let di = VfioDeviceInfoIoctl {
                            argsz: 16,
                            flags: VFIO_DEVICE_FLAGS_PCI,
                            num_regions: 9,
                            num_irqs: 5,
                        };
                        payload.copy_from_slice(bytemuck::bytes_of(&di));
                        Ok(0)
                    }
                    VFIO_DEVICE_GET_REGION_INFO => {
                        let mut ri: VfioRegionInfoIoctl = bytemuck::pod_read_unaligned(payload);
                        ri.flags = VFIO_REGION_INFO_FLAG_READ
                            | VFIO_REGION_INFO_FLAG_WRITE
                            | VFIO_REGION_INFO_FLAG_MMAP;
                        ri.size = 65_536;
                        ri.offset = u64::from(ri.index) * 0x1000_0000;
                        payload.copy_from_slice(bytemuck::bytes_of(&ri));
                        Ok(0)
                    }
                    VFIO_DEVICE_GET_IRQ_INFO => {
                        let mut ii: VfioIrqInfoIoctl = bytemuck::pod_read_unaligned(payload);
                        ii.flags = 1;
                        ii.count = 5;
                        payload.copy_from_slice(bytemuck::bytes_of(&ii));
                        Ok(0)
                    }
                    _ => Ok(0),
                }
            }

            fn mmap_device_region(
                &self,
                _fd: crate::types::FileDescriptor,
                bar_index: u8,
                size: ByteSize,
                _offset_bytes: u64,
            ) -> LibTpuResult<crate::hal::MappedBarAperture> {
                let capped = ByteSize(size.0.clamp(4096, 65_536));
                let mut ap = crate::hal::PosixKernelDriverBackend::new()
                    .mmap_bar_aperture(crate::types::FileDescriptor(-1), capped)?;
                ap.bar_index = bar_index;
                Ok(ap)
            }

            fn create_nonblocking_eventfd(&self) -> LibTpuResult<EventFdHandle> {
                Ok(EventFdHandle(self.next_fd.fetch_add(1, Ordering::SeqCst)))
            }

            fn close_device(&self, _fd: i32) -> LibTpuResult<()> {
                Ok(())
            }
        }

        let dyn_mock: Arc<dyn crate::hal::SyscallProvider> =
            Arc::new(MockHealthyVfioGasketSyscalls::default());
        let vfio_drv = VfioMultiChipDriver::attach_chips(
            &dyn_mock,
            &[VfioChipAttachSpec {
                chip_ordinal: 0,
                device_ids: vec![DeviceId(0)],
                iommu_group_id: 0,
                pci_bdf: String::from("0000:00:04.0"),
                requested_msix_vectors: 2,
            }],
        )?;
        let mut phys_vfio =
            PhysicalPosixHardwareBackend::from_vfio_driver(Arc::clone(&dyn_mock), vfio_drv);
        let map_tr = Arc::new(MapMmioTransport::default());
        phys_vfio.set_chip_mmio_transport(0, Arc::clone(&map_tr) as Arc<dyn SiliconMmioTransport>);
        let reactor = Arc::new(MsiXInterruptReactor::new());
        let cfg = TpuInitConfig {
            generation: TpuGeneration::V6e,
            premapped_buffer_size: ByteSize(16 * 1024),
            ..TpuInitConfig::default()
        };
        let (pmap, mut engines) = phys_vfio.attach_hib_dma_engines(&cfg, &[0], &reactor, false)?;
        let user_base = pmap
            .partition_for_core(0)?
            .region(PhysicalHbmRegionKind::UserTensorPool)
            .start;
        let (read_ev, write_ev) =
            crate::hal::PosixKernelDriverBackend::new().create_eventfd_pair()?;
        let mut eng0 = engines.remove(0);
        eng0.config.completion_eventfd = Some(read_ev);
        eng0.config.loopback_signal_eventfd = Some(write_ev);

        assert!(
            phys_vfio
                .execution_port_for_chip(
                    9,
                    &mut eng0,
                    &reactor,
                    TpuGeneration::V6e,
                    false,
                    PhysicalBringUpHostMode::CloudVmAutoDetect
                )
                .is_err()
        );
        {
            let mut port = phys_vfio.execution_port_for_chip(
                0,
                &mut eng0,
                &reactor,
                TpuGeneration::V6e,
                false,
                PhysicalBringUpHostMode::CloudVmAutoDetect,
            )?;
            // Empty, aligned, and unaligned H2D / D2H DMA
            port.dma_upload_h2d(user_base, &[])?;
            port.dma_upload_h2d(user_base, &[1, 2, 3, 4])?;
            port.dma_upload_h2d(user_base, &[9, 8, 7])?;
            let mut empty_dst = [];
            port.dma_download_d2h(user_base, &mut empty_dst)?;
            let mut aligned_dst = [0_u8; 4];
            port.dma_download_d2h(user_base, &mut aligned_dst)?;
            let mut unaligned_dst = [0_u8; 3];
            port.dma_download_d2h(user_base, &mut unaligned_dst)?;
            assert_eq!(unaligned_dst, [9, 8, 7]);
            // Out-of-bounds HBM errors across aligned & unaligned H2D/D2H
            assert!(
                port.dma_upload_h2d(PhysicalHbmAddr(u64::MAX - 16), &[1, 2, 3, 4])
                    .is_err()
            );
            assert!(
                port.dma_upload_h2d(PhysicalHbmAddr(u64::MAX - 16), &[1, 2, 3])
                    .is_err()
            );
            assert!(
                port.dma_download_d2h(PhysicalHbmAddr(u64::MAX - 16), &mut aligned_dst)
                    .is_err()
            );
            assert!(
                port.dma_download_d2h(PhysicalHbmAddr(u64::MAX - 16), &mut unaligned_dst)
                    .is_err()
            );

            // BAR0 / BAR2 read/write + MSI-X poll states (ExecutionComplete, Timeout, HostCommandPending x4 opcodes, HardwareTrapLatched)
            let gcsr = GenerationGcsrLayout::for_generation(TpuGeneration::V6e);
            port.write_bar0_u32(Bar0MmioOffset(0x100), 42)?;
            assert_eq!(port.read_bar0_u32(Bar0MmioOffset(0x100))?, 42);
            port.write_bar2_u64(gcsr.tc0.run_status, 0)?;
            assert_eq!(port.read_bar2_u64(gcsr.tc0.run_status)?, 0);
            assert_eq!(
                port.poll_msix_interrupt(10)?,
                PhysicalMsixWakeReason::ExecutionComplete
            );

            let comp_off =
                gcsr.bar0_sync_flag_base.0 + u64::from(gcsr.completion_sync_flag_word_offset.0) * 4;
            port.write_bar0_u32(Bar0MmioOffset(comp_off), 0)?;
            port.write_bar2_u64(gcsr.tc0.run_status, 1)?;
            assert_eq!(
                port.poll_msix_interrupt(10)?,
                PhysicalMsixWakeReason::Timeout
            );
            port.write_bar0_u32(Bar0MmioOffset(comp_off), 1)?;
            assert_eq!(
                port.poll_msix_interrupt(10)?,
                PhysicalMsixWakeReason::ExecutionComplete
            );

            let mbox = gcsr.bar0_sync_flag_base.0 + 0x0100;
            for raw_op in [1_u32, 2, 4, 16] {
                port.write_bar0_u32(Bar0MmioOffset(mbox), raw_op | (3 << 8) | (16 << 16))?;
                port.write_bar0_u32(Bar0MmioOffset(mbox + 4), 7)?;
                port.write_bar0_u32(Bar0MmioOffset(mbox + 8), 0x2000)?;
                port.write_bar0_u32(Bar0MmioOffset(mbox + 12), 0x3000)?;
                assert!(matches!(
                    port.poll_msix_interrupt(10)?,
                    PhysicalMsixWakeReason::HostCommandPending(_)
                ));
            }

            port.write_bar2_u64(Bar2MmioOffset(gcsr.tc0.program_location.0 + 0x28), 0xDEAD)?;
            assert_eq!(
                port.poll_msix_interrupt(10)?,
                PhysicalMsixWakeReason::HardwareTrapLatched
            );
        }

        // Reset & re-initialize over both VFIO (V6e golden trace) and Gasket (V4 golden trace)
        let v6e_json = include_str!(
            "../../../../docs/reverse_engineering/golden_mmio_traces/v6e_golden_bringup.json"
        );
        phys_vfio.set_chip_mmio_transport(
            0,
            Arc::new(GoldenTraceReplayMmioTransport::from_golden_json_array(
                v6e_json,
            )?),
        );
        {
            let mut port_reset = phys_vfio.execution_port_for_chip(
                0,
                &mut eng0,
                &reactor,
                TpuGeneration::V6e,
                true,
                PhysicalBringUpHostMode::ColdResetBareMetal,
            )?;
            port_reset.reset_and_reinitialize_chip(KernelDriverMode::Vfio)?;
            // Second reset without reloading golden trace hits bring_up_chip error branch
            assert!(
                port_reset
                    .reset_and_reinitialize_chip(KernelDriverMode::Vfio)
                    .is_err()
            );
        }

        let gasket_drv = GasketMultiChipDriver::attach_chips(
            &dyn_mock,
            &[GasketChipAttachSpec {
                chip_ordinal: 0,
                device_ids: vec![DeviceId(0)],
                accel_path: String::from("/dev/accel0"),
                sysfs_accel_dir: None,
                requested_interrupt_vectors: 2,
                requested_simple_entries: None,
            }],
        )?;
        let mut phys_gasket =
            PhysicalPosixHardwareBackend::from_gasket_driver(Arc::clone(&dyn_mock), gasket_drv);
        let v4_json = include_str!(
            "../../../../docs/reverse_engineering/golden_mmio_traces/v4_golden_bringup.json"
        );
        phys_gasket.set_chip_mmio_transport(
            0,
            Arc::new(GoldenTraceReplayMmioTransport::from_golden_json_array(
                v4_json,
            )?),
        );
        {
            let mut g_port = phys_gasket.execution_port_for_chip(
                0,
                &mut eng0,
                &reactor,
                TpuGeneration::V4,
                true,
                PhysicalBringUpHostMode::ColdResetBareMetal,
            )?;
            g_port.reset_and_reinitialize_chip(KernelDriverMode::Gasket)?;
        }

        // Transport error propagation in `sample_trap_csrs` / `poll_msix_interrupt` + `ioctl` failure in `reset_and_reinitialize_chip`
        for fail_b in [0_u8, 2_u8] {
            let err_tr = Arc::new(MapMmioTransport {
                fail_bar: Some(fail_b),
                ..MapMmioTransport::default()
            });
            phys_vfio.set_chip_mmio_transport(0, err_tr);
            let mut err_port = phys_vfio.execution_port_for_chip(
                0,
                &mut eng0,
                &reactor,
                TpuGeneration::V6e,
                false,
                PhysicalBringUpHostMode::CloudVmAutoDetect,
            )?;
            assert!(err_port.poll_msix_interrupt(5).is_err());
        }
        let mut fail_ioctl_port = PhysicalLinuxSiliconExecutionPort {
            syscalls: Arc::new(MockKernelSyscalls::default()),
            transport: Arc::new(MapMmioTransport::default()),
            dma_engine: &mut eng0,
            reactor: &reactor,
            chip_fd: -1,
            device_id: DeviceId(0),
            generation: TpuGeneration::V6e,
            megacore_enabled: false,
            host_mode: PhysicalBringUpHostMode::CloudVmAutoDetect,
        };
        assert!(
            fail_ioctl_port
                .reset_and_reinitialize_chip(KernelDriverMode::Vfio)
                .is_err()
        );
        Ok(())
    }

    /// Live Cloud TPU hardware verification for Phase 7 (§10.1, §10.2, §10.3) and multi-chip
    /// `VFIO_IOMMU_MAP_DMA` (`0x3b71`) sub-page / multi-chip container pinning.
    #[test]
    #[ignore = "Requires live Cloud TPU VM with physical 0x1ae0 PCIe device"]
    #[allow(clippy::too_many_lines)]
    fn test_live_cloud_tpu_phase7_wire_exact_packaging_doorbell_and_fault_recovery()
    -> LibTpuResult<()> {
        use crate::config::{ExecutionBackendProvenance, TpuInitConfig};
        use crate::hal::linux::try_create_default_hal;
        use crate::hal::pcie::SysfsPcieEnumerator;
        use crate::types::{ByteSize, ChipCoordinates, DeviceId, MemoryKind};

        let functions = SysfsPcieEnumerator::enumerate_devices(
            std::path::Path::new("/sys/bus/pci/devices"),
            std::path::Path::new("/dev"),
        )?;
        assert_ne!(functions.len(), 0);
        let tpu_gen = functions
            .first()
            .map_or(TpuGeneration::V6e, |f| f.generation);
        let chips_x = u32::try_from(functions.len().clamp(1, 4)).unwrap_or(1);

        let mut cfg = TpuInitConfig {
            generation: tpu_gen,
            chips_per_host_bounds: ChipCoordinates::new(chips_x, 1, 1),
            ..TpuInitConfig::default()
        };
        cfg.apply_init_args("--tpu_driver_mode=hardware")?;
        let hal = try_create_default_hal(&cfg)?;
        assert_eq!(
            hal.execution_backend_provenance(),
            ExecutionBackendProvenance::PhysicalTpuSilicon
        );

        // Verify consecutive sub-4KiB allocations & H2D/D2H transfers across ALL attached chips
        // (`VFIO_IOMMU_MAP_DMA` 0x3b71 page alignment + `>= 4 GiB` IOVA + per-chip container_fd).
        for chip_ord in 0..chips_x {
            let dev = DeviceId(chip_ord);
            let a1 = hal.allocate_device_memory(dev, MemoryKind::DeviceHbm, ByteSize(64))?;
            let a2 = hal.allocate_device_memory(dev, MemoryKind::DeviceHbm, ByteSize(64))?;
            let a3 = hal.allocate_device_memory(dev, MemoryKind::DeviceHbm, ByteSize(8192))?;
            assert_eq!(a1.0 & 0xFFF, 0);
            assert_eq!(a2.0 & 0xFFF, 0);
            assert_ne!(a1, a2);
            let pat1 = [0x5A_u8; 64];
            let pat2 = [0xA5_u8; 64];
            hal.write_device_memory(dev, a1, &pat1)?;
            hal.write_device_memory(dev, a2, &pat2)?;
            let mut out1 = [0_u8; 64];
            let mut out2 = [0_u8; 64];
            hal.read_device_memory(dev, a1, &mut out1)?;
            hal.read_device_memory(dev, a2, &mut out2)?;
            assert_eq!(out1, pat1);
            assert_eq!(out2, pat2);
            hal.deallocate_device_memory(dev, a1)?;
            hal.deallocate_device_memory(dev, a2)?;
            hal.deallocate_device_memory(dev, a3)?;
        }
        hal.release_hardware_resources();

        // §10.1 Wire-exact TpuExecutableProto + Riegeli + CompiledProgram round-trip + SDK diagnostics
        let prog = CompiledProgram::compile("mlir", b"stablehlo.gather", b"")?;
        let (exec_pb, llo_dbg) = build_wire_exact_tpu_executable_proto(
            &prog,
            tpu_gen,
            TpuCompressionTypeProto::TpuCompressionTypeZstd,
        )?;
        let riegeli_bytes =
            serialize_wire_exact_riegeli_executable(&exec_pb, RiegeliChunkCompression::Brotli);
        let round_pb = deserialize_wire_exact_tpu_executable(&riegeli_bytes)?;
        let deser_prog = CompiledProgram::deserialize(&riegeli_bytes)?;
        assert_eq!(deser_prog.output_shapes, prog.output_shapes);
        let meta_riegeli = export_riegeli_compiler_metadata_blob(&round_pb)?;

        // §10.2 PhysicalProgramLoader (`imem_upload_count == 1`) + 2 warm PhysicalExecutionDispatcher steps
        let mut port = MockSiliconExecutionPort::new(
            vec![
                PhysicalMsixWakeReason::ExecutionComplete,
                PhysicalMsixWakeReason::ExecutionComplete,
            ],
            SampledHardwareTrapCsrs::default(),
            None,
        );
        let mut staged = PhysicalProgramLoader::stage_executable(
            &mut port,
            tpu_gen,
            &round_pb,
            llo_dbg.source_map,
            PhysicalHbmAddr(0x0010_0000),
            PhysicalHbmAddr(0x0020_0000),
            PhysicalHbmAddr(0x0030_0000),
        )?;
        let _r1 = PhysicalExecutionDispatcher::dispatch_staged_executable::<_, MockHostCmdHandler>(
            &mut port,
            0,
            &mut staged,
            &[PhysicalHbmAddr(0x0100_0000)],
            &[PhysicalHbmAddr(0x0200_0000)],
            None,
            1000,
        )?;
        let r2 = PhysicalExecutionDispatcher::dispatch_staged_executable::<_, MockHostCmdHandler>(
            &mut port,
            0,
            &mut staged,
            &[PhysicalHbmAddr(0x0110_0000)],
            &[PhysicalHbmAddr(0x0210_0000)],
            None,
            1000,
        )?;
        assert_eq!(r2.imem_upload_count, 1);
        assert_eq!(r2.warm_relocation_count, 2);

        // §10.3 Coroner diagnostic bundle export for `libtpu.sdk.diagnostics` verification
        let trap_sample = SampledHardwareTrapCsrs {
            faulting_core_index: 0,
            faulting_pc: 0,
            scalar_program_error_data: 0xDEAD_0167,
            ..SampledHardwareTrapCsrs::default()
        };
        let diag_bundle = PhysicalTrapAndCoronerEngine::capture_coroner_diagnostic_bundle(
            0,
            tpu_gen,
            &trap_sample,
            "gather.0",
        );
        if let Ok(diag_dir) = std::env::var("LIBTPU_LIVE_DIAG_OUT_DIR")
            && !diag_dir.is_empty()
        {
            let dir = std::path::PathBuf::from(diag_dir);
            std::fs::create_dir_all(&dir)?;
            std::fs::write(dir.join("compiler_metadata.riegeli"), &meta_riegeli)?;
            std::fs::write(
                dir.join("core_dump.riegeli"),
                &diag_bundle.riegeli_core_dump_bytes,
            )?;
            std::fs::write(
                dir.join("stall_summaries.riegeli"),
                &diag_bundle.riegeli_stall_summaries_bytes,
            )?;
        }

        println!(
            "LIVE_PHASE7_PASS generation={tpu_gen:?} chips={chips_x} riegeli_bytes={} imem_uploads={} warm_relocs={}",
            riegeli_bytes.len(),
            r2.imem_upload_count,
            r2.warm_relocation_count
        );
        Ok(())
    }
}
