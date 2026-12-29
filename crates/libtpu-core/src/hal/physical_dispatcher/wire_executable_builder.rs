//! Wire-exact `xla.TpuExecutableProto`, `tpu.TpuCoreProgramProto`, Riegeli, and LLO debug source maps.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
#[allow(unused_imports)]
use crate::proto::{ProtoSchemaMessage as _, TpuGenerationProtoExt as _};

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

/// Resolves a faulting hardware bundle `PC` back to its originating HLO / `StableHLO` op name using [`CompilerMetadataProto`] (`trap_metadata`) and optional
///
/// [`SourceMapProto`] (`source_map.proto`).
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

/// Packages a [`CompiledProgram`] into a wire-exact [`TpuExecutableProto`] (`base_abi_version = 168`)
/// paired with its [`LloDebugProto`] source map (§10.1).
///
/// Populates:
/// - `TpuMemorySegmentSetProto` across `IMEM` (`CODE`), `CMEM` (`DATA`), `HBM` (`NOBITS`), and `SPMEM` (`NOBITS`)
///   with configurable [`TpuCompressionTypeProto`] (`None` or `Zstd`).
/// - `TpuSequencerProgramProto` with the generation-exact `DeepSea` `TensorCoreProgram` `entry_point`.
/// - `TpuCoreProgramAbiProto` (`base_abi_version = 168`, `DEEPSEA_COMPILER_HASH_0_0_55`, `host_command_abi_versions`).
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
    abi.base_abi_version = TPU_RUNTIME_BASE_ABI_VERSION_0_0_55;
    abi.required_compiler_hash = String::from(DEEPSEA_COMPILER_HASH_0_0_55);
    abi.host_command_abi_versions = default_host_command_abi_versions_0_0_55();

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
        compilation_id: 0x0055_0168,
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
            hlo_module: Some(program.resolved_hlo_module_proto()),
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

/// Deserializes a [`TpuExecutableProto`] from an optional 16-byte `IFRT` header, a Riegeli-framed container, or raw protobuf wire bytes,
///
/// validating `TpuCoreProgramAbiProto.base_abi_version` (`166..=168`).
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
        && !crate::types::TpuRuntimeBaseAbiVersion(abi.base_abi_version).is_backward_compatible()
    {
        return Err(LibTpuError::executable_relocation_segment_error(
            String::from("ABI"),
            u32::try_from(abi.base_abi_version).unwrap_or(0),
            0,
            0,
            format!(
                "Incompatible TpuCoreProgramAbiProto.base_abi_version {} (expected 166..=168)",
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
