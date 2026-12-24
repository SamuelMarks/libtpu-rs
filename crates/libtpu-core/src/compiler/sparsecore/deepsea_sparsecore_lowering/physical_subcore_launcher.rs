//! `TpuCoreProgramProto` packager and physical `SC0..SC3` GCSR sequencer launcher.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Formats a [`DeepseaSparseCoreProgramEnvelope`] into multi-line symbolic `SparseCore` / `BarnaCore` assembly.
///
/// # Arguments
///
/// * `envelope` - Lowered or decoded [`DeepseaSparseCoreProgramEnvelope`].
#[must_use]
pub fn disassemble_sparsecore_envelope(envelope: &DeepseaSparseCoreProgramEnvelope) -> String {
    let fam = envelope.family_code();
    let (scs_n, tile_access_n, tile_exec_n) = envelope.engine_bundle_counts();
    format!(
        "; DeepSea SparseCore/BarnaCore program isa={fam} scs_bundles={scs_n} tac_or_ch_bundles={tile_access_n} tile_exec_bundles={tile_exec_n}\n\
         [scs:0000 isa={fam}] SYNC.WAIT_AND_DISPATCH tiles={scs_n}\n\
         [tac:0000 isa={fam}] STREAM.INDIRECT_COO_DEDUP_DMA count={tile_access_n}\n\
         [tec:0000 isa={fam}] VEC.COMBINER_AND_OPTIMIZER_STEP count={tile_exec_n}"
    )
}

/// Builds a wire-authentic `tpu.TpuCoreProgramAbiProto` (`base_abi_version = 167`) for `generation`.
///
/// # Arguments
///
/// * `generation` - Target [`TpuGeneration`].
#[must_use]
pub fn build_tpu_core_program_abi_proto(generation: TpuGeneration) -> TpuCoreProgramAbiProto {
    let (ver, variant, hw_abi) = match generation {
        TpuGeneration::V2 => (
            TpuVersionProto::TpuVersionJellyfish,
            "jellyfish",
            0x10001_i64,
        ),
        TpuGeneration::V3 => (
            TpuVersionProto::TpuVersionDragonfish,
            "dragonfish",
            0x10001_i64,
        ),
        TpuGeneration::V4 => (
            TpuVersionProto::TpuVersionPufferfish,
            "pufferfish",
            0x10002_i64,
        ),
        TpuGeneration::V4Lite => (
            TpuVersionProto::TpuVersionPufferfish,
            "pufferfish_lite",
            0x10002_i64,
        ),
        TpuGeneration::V5e => (
            TpuVersionProto::TpuVersionViperfish,
            "viperfish_lite",
            0x10003_i64,
        ),
        TpuGeneration::V5p => (
            TpuVersionProto::TpuVersionViperfish,
            "viperfish",
            0x10003_i64,
        ),
        TpuGeneration::V6e => (
            TpuVersionProto::TpuVersionGhostlite,
            "ghostlite",
            0x10003_i64,
        ),
        TpuGeneration::V7x => (
            TpuVersionProto::TpuVersion6acc60406,
            "6acc60406",
            0x10004_i64,
        ),
    };
    TpuCoreProgramAbiProto {
        version: ver as i32,
        variant: String::from(variant),
        chip_config: String::from(variant),
        base_abi_version: 167,
        hardware_abi_version: hw_abi,
        required_compiler_hash: String::from("libtpu-rs-0.0.54"),
        options: Some(TpuCoreProgramAbiOptionsProto {
            use_continuations: false,
        }),
        host_command_abi_versions: Vec::new(),
    }
}

/// Packages a [`DeepseaSparseCoreProgramEnvelope`] and its binary `CODE` segments into a wire-exact `tpu.TpuCoreProgramProto` (`core::SparseCore` on `v5e`–`v7x`,
///
/// `core::BarnaCore` on `v2`–`v4`).
///
/// # Arguments
///
/// * `generation` - Target [`TpuGeneration`].
/// * `compilation_id` - Deterministic 64-bit compilation fingerprint ID.
/// * `envelope` - Lowered [`DeepseaSparseCoreProgramEnvelope`].
///
/// # Errors
///
/// Returns [`LibTpuError`] if `envelope` fails binary `CODE` segment encoding.
#[allow(clippy::too_many_lines)]
pub fn package_sparsecore_into_tpu_core_program_proto(
    generation: TpuGeneration,
    compilation_id: u64,
    envelope: &DeepseaSparseCoreProgramEnvelope,
) -> LibTpuResult<(TpuCoreProgramProto, EncodedSparseCoreCodeSegments)> {
    use tpu_core_program_proto::{BarnaCore, Core, SparseCore};
    use tpu_sequencer_program_proto::{CodeSegmentRegion, EntryPoint};

    let code_segs = encode_sparsecore_envelope_to_code_segments(envelope)?;
    let (
        hbm_blob,
        (scs_off, scs_len),
        (tile_access_off, tile_access_len),
        (tile_exec_off, tile_exec_len),
    ) = code_segs.pack_contiguous_hbm_code_blob();
    let fp = riegeli_highwayhash64(&hbm_blob).to_le_bytes().to_vec();
    let abi = build_tpu_core_program_abi_proto(generation);

    let mut seg_descriptors = vec![TpuMemorySegmentProto {
        segment_type: TpuSegmentTypeProto::TpuSegmentTypeCode as i32,
        memory_type: TpuSegmentMemoryTypeProto::TpuSegmentMemoryTypeHbm as i32,
        segment: Some(tpu_memory_segment_proto::Segment::InitializedDataRange(
            tpu_memory_segment_proto::Range {
                start_byte_offset: i64::try_from(scs_off).unwrap_or(0),
                size: i64::try_from(scs_len).unwrap_or(0),
            },
        )),
    }];
    if tile_access_len > 0 {
        seg_descriptors.push(TpuMemorySegmentProto {
            segment_type: TpuSegmentTypeProto::TpuSegmentTypeCode as i32,
            memory_type: TpuSegmentMemoryTypeProto::TpuSegmentMemoryTypeHbm as i32,
            segment: Some(tpu_memory_segment_proto::Segment::InitializedDataRange(
                tpu_memory_segment_proto::Range {
                    start_byte_offset: i64::try_from(tile_access_off).unwrap_or(0),
                    size: i64::try_from(tile_access_len).unwrap_or(0),
                },
            )),
        });
    }
    if tile_exec_len > 0 {
        seg_descriptors.push(TpuMemorySegmentProto {
            segment_type: TpuSegmentTypeProto::TpuSegmentTypeCode as i32,
            memory_type: TpuSegmentMemoryTypeProto::TpuSegmentMemoryTypeHbm as i32,
            segment: Some(tpu_memory_segment_proto::Segment::InitializedDataRange(
                tpu_memory_segment_proto::Range {
                    start_byte_offset: i64::try_from(tile_exec_off).unwrap_or(0),
                    size: i64::try_from(tile_exec_len).unwrap_or(0),
                },
            )),
        });
    }

    let core = match envelope {
        DeepseaSparseCoreProgramEnvelope::JellyfishBarnaCore {
            address_handlers, ..
        } => {
            let seq = TpuSequencerProgramProto {
                abi: Some(abi.clone()),
                platform_type: TpuPlatformTypeProto::TpuPlatformTypeHardware as i32,
                sequencer_type: TpuSequencerTypeProto::TpuSequencerTypeBarnaCoreSequencer as i32,
                fingerprint: fp.clone(),
                entry_point: Some(EntryPoint::CodeSegmentRegion(CodeSegmentRegion {
                    memory_type: TpuSegmentMemoryTypeProto::TpuSegmentMemoryTypeHbm as i32,
                    byte_offset_in_segment: i64::try_from(scs_off).unwrap_or(0),
                    byte_count: i64::try_from(scs_len).unwrap_or(0),
                })),
            };
            let handlers = address_handlers
                .iter()
                .cloned()
                .map(|ah| TpuSequencerProgramProto {
                    abi: Some(abi.clone()),
                    platform_type: TpuPlatformTypeProto::TpuPlatformTypeHardware as i32,
                    sequencer_type: TpuSequencerTypeProto::TpuSequencerTypeBarnaCoreAddressHandler
                        as i32,
                    fingerprint: fp.clone(),
                    entry_point: Some(EntryPoint::JellyfishBarnaCoreAddressHandler(ah)),
                })
                .collect();
            Core::BarnaCore(BarnaCore {
                sequencer: Some(seq),
                address_handlers: handlers,
            })
        }
        DeepseaSparseCoreProgramEnvelope::PufferfishBarnaCore {
            sequencer,
            channels,
        } => {
            let seq = TpuSequencerProgramProto {
                abi: Some(abi.clone()),
                platform_type: TpuPlatformTypeProto::TpuPlatformTypeHardware as i32,
                sequencer_type: TpuSequencerTypeProto::TpuSequencerTypeBarnaCoreSequencer as i32,
                fingerprint: fp.clone(),
                entry_point: Some(EntryPoint::PufferfishBarnaCoreSequencer(sequencer.clone())),
            };
            let handlers = channels
                .iter()
                .cloned()
                .map(|ch| TpuSequencerProgramProto {
                    abi: Some(abi.clone()),
                    platform_type: TpuPlatformTypeProto::TpuPlatformTypeHardware as i32,
                    sequencer_type: TpuSequencerTypeProto::TpuSequencerTypeBarnaCoreAddressHandler
                        as i32,
                    fingerprint: fp.clone(),
                    entry_point: Some(EntryPoint::PufferfishBarnaCoreAddressHandler(ch)),
                })
                .collect();
            Core::BarnaCore(BarnaCore {
                sequencer: Some(seq),
                address_handlers: handlers,
            })
        }
        DeepseaSparseCoreProgramEnvelope::ViperfishSparseCore { scs, tac, tec } => {
            Core::SparseCore(SparseCore {
                sequencer: Some(TpuSequencerProgramProto {
                    abi: Some(abi.clone()),
                    platform_type: TpuPlatformTypeProto::TpuPlatformTypeHardware as i32,
                    sequencer_type: TpuSequencerTypeProto::TpuSequencerTypeSparseCoreSequencer
                        as i32,
                    fingerprint: fp.clone(),
                    entry_point: Some(EntryPoint::ViperfishSparseCoreScs(scs.clone())),
                }),
                tile_access: Some(TpuSequencerProgramProto {
                    abi: Some(abi.clone()),
                    platform_type: TpuPlatformTypeProto::TpuPlatformTypeHardware as i32,
                    sequencer_type:
                        TpuSequencerTypeProto::TpuSequencerTypeSparseCoreTileAccessCoreSequencer
                            as i32,
                    fingerprint: fp.clone(),
                    entry_point: Some(EntryPoint::ViperfishSparseCoreTac(tac.clone())),
                }),
                tile_execute: Some(TpuSequencerProgramProto {
                    abi: Some(abi.clone()),
                    platform_type: TpuPlatformTypeProto::TpuPlatformTypeHardware as i32,
                    sequencer_type:
                        TpuSequencerTypeProto::TpuSequencerTypeSparseCoreTileExecuteCoreSequencer
                            as i32,
                    fingerprint: fp.clone(),
                    entry_point: Some(EntryPoint::ViperfishSparseCoreTec(tec.clone())),
                }),
            })
        }
        DeepseaSparseCoreProgramEnvelope::GhostliteSparseCore { scs, tac, tec } => {
            Core::SparseCore(SparseCore {
                sequencer: Some(TpuSequencerProgramProto {
                    abi: Some(abi.clone()),
                    platform_type: TpuPlatformTypeProto::TpuPlatformTypeHardware as i32,
                    sequencer_type: TpuSequencerTypeProto::TpuSequencerTypeSparseCoreSequencer
                        as i32,
                    fingerprint: fp.clone(),
                    entry_point: Some(EntryPoint::GhostliteSparseCoreScs(scs.clone())),
                }),
                tile_access: Some(TpuSequencerProgramProto {
                    abi: Some(abi.clone()),
                    platform_type: TpuPlatformTypeProto::TpuPlatformTypeHardware as i32,
                    sequencer_type:
                        TpuSequencerTypeProto::TpuSequencerTypeSparseCoreTileAccessCoreSequencer
                            as i32,
                    fingerprint: fp.clone(),
                    entry_point: Some(EntryPoint::GhostliteSparseCoreTac(tac.clone())),
                }),
                tile_execute: Some(TpuSequencerProgramProto {
                    abi: Some(abi.clone()),
                    platform_type: TpuPlatformTypeProto::TpuPlatformTypeHardware as i32,
                    sequencer_type:
                        TpuSequencerTypeProto::TpuSequencerTypeSparseCoreTileExecuteCoreSequencer
                            as i32,
                    fingerprint: fp.clone(),
                    entry_point: Some(EntryPoint::GhostliteSparseCoreTec(tec.clone())),
                }),
            })
        }
        DeepseaSparseCoreProgramEnvelope::IronwoodSparseCore { scs, tec } => {
            Core::SparseCore(SparseCore {
                sequencer: Some(TpuSequencerProgramProto {
                    abi: Some(abi.clone()),
                    platform_type: TpuPlatformTypeProto::TpuPlatformTypeHardware as i32,
                    sequencer_type: TpuSequencerTypeProto::TpuSequencerTypeSparseCoreSequencer
                        as i32,
                    fingerprint: fp.clone(),
                    entry_point: Some(EntryPoint::C6acc60406SparseCoreScs(scs.clone())),
                }),
                tile_access: Some(TpuSequencerProgramProto {
                    abi: Some(abi.clone()),
                    platform_type: TpuPlatformTypeProto::TpuPlatformTypeHardware as i32,
                    sequencer_type:
                        TpuSequencerTypeProto::TpuSequencerTypeSparseCoreTileAccessCoreSequencer
                            as i32,
                    fingerprint: fp.clone(),
                    entry_point: Some(EntryPoint::CodeSegmentRegion(CodeSegmentRegion {
                        memory_type: TpuSegmentMemoryTypeProto::TpuSegmentMemoryTypeHbm as i32,
                        byte_offset_in_segment: i64::try_from(scs_off).unwrap_or(0),
                        byte_count: i64::try_from(scs_len).unwrap_or(0),
                    })),
                }),
                tile_execute: Some(TpuSequencerProgramProto {
                    abi: Some(abi.clone()),
                    platform_type: TpuPlatformTypeProto::TpuPlatformTypeHardware as i32,
                    sequencer_type:
                        TpuSequencerTypeProto::TpuSequencerTypeSparseCoreTileExecuteCoreSequencer
                            as i32,
                    fingerprint: fp.clone(),
                    entry_point: Some(EntryPoint::C6acc60406SparseCoreTec(tec.clone())),
                }),
            })
        }
    };

    let core_prog = TpuCoreProgramProto {
        abi: Some(abi),
        platform_type: TpuPlatformTypeProto::TpuPlatformTypeHardware as i32,
        fingerprint: fp.clone(),
        compilation_id,
        memory_segments: vec![TpuMemorySegmentSetProto {
            memory_type: TpuSegmentMemoryTypeProto::TpuSegmentMemoryTypeHbm as i32,
            segments: seg_descriptors,
            compression: TpuCompressionTypeProto::TpuCompressionTypeNone as i32,
            initialized_data: hbm_blob,
            hash: fp,
        }],
        concurrent_program_hbm_stack_size: 65_536,
        has_concurrent_program: true,
        oom_during_compilation: false,
        core: Some(core),
    };
    Ok((core_prog, code_segs))
}

/// Hardware BAR0/BAR2 MMIO, HBM DMA, and MSI-X port for physical `SC0..SC3` subcore sequencer launch (§9.2).
pub trait PhysicalSparseCoreLaunchPort {
    /// Uploads `code_bytes` (`SCS` + `TAC` + `TEC` `CODE` segments) into physical HBM at `hbm_dest`.
    ///
    /// # Arguments
    ///
    /// * `hbm_dest` - Target [`PhysicalHbmAddr`] inside the chip's `IMEM` / `CODE` HBM partition.
    /// * `code_bytes` - Contiguous `64`-byte-aligned binary `CODE` segment payload.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the HIB `H2D` DMA transfer fails.
    fn upload_code_segment_h2d(
        &mut self,
        hbm_dest: PhysicalHbmAddr,
        code_bytes: &[u8],
    ) -> LibTpuResult<()>;

    /// Writes a 64-bit GCSR register word in BAR2 (`SC0..SC3` `PROGRAM_LOCATION`, `PC`, `SPMEM`, `RUN_STATUS`).
    ///
    /// # Arguments
    ///
    /// * `offset` - Physical [`Bar2MmioOffset`] (`0xD184_1018` `v5p`, `0xD284_1018` `v6e`, `0xA7F2_0118` `v7x`, etc.).
    /// * `value` - 64-bit GCSR word.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the BAR2 MMIO write fails.
    fn write_bar2_gcsr64(&mut self, offset: Bar2MmioOffset, value: u64) -> LibTpuResult<()>;

    /// Writes a 32-bit `SyncFlag` register word in BAR0 (`bar0_sync_flag_base + flag_id * 4`).
    ///
    /// # Arguments
    ///
    /// * `offset` - Physical [`Bar0MmioOffset`].
    /// * `value` - 32-bit `SyncFlag` counter value.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the BAR0 MMIO write fails.
    fn write_bar0_sync_flag32(&mut self, offset: Bar0MmioOffset, value: u32) -> LibTpuResult<()>;

    /// Reads a 32-bit `SyncFlag` register word in BAR0 and awaits MSI-X completion vector notification.
    ///
    /// # Arguments
    ///
    /// * `offset` - Physical [`Bar0MmioOffset`] of `sc_done_flag`.
    /// * `msix_vector` - MSI-X completion vector index (`1` for `SparseCore` completion).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] on `SyncFlag` timeout or MSI-X `eventfd` poll failure.
    fn await_sync_flag_and_msix(
        &mut self,
        offset: Bar0MmioOffset,
        msix_vector: u16,
    ) -> LibTpuResult<u32>;
}

/// Execution telemetry returned by [`PhysicalSparseCoreSubcoreLauncher::upload_and_launch`]
/// (`PhysicalSparseCoreLaunchReport`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PhysicalSparseCoreLaunchReport {
    /// Target Cloud TPU generation.
    pub generation: TpuGeneration,
    /// Base [`PhysicalHbmAddr`] where `[SCS | TAC | TEC]` `CODE` segments were uploaded.
    pub code_hbm_base: PhysicalHbmAddr,
    /// Total `CODE` bytes uploaded via H2D DMA.
    pub code_bytes_uploaded: usize,
    /// Exact BAR2 `RUN_STATUS` GCSR offsets triggered across active `SC0..SC3` subcores.
    pub launched_run_status_gcsrs: Vec<Bar2MmioOffset>,
    /// Observed completion value of `sc_done_flag` after MSI-X synchronization.
    pub final_sc_done_sync_value: u32,
}

/// Physical `SC0..SC3` (`v5e`, `v5p`, `v6e`, `v7x`) and `BarnaCore` (`v2`, `v3`, `v4`) GCSR launcher (§9.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PhysicalSparseCoreSubcoreLauncher;

impl PhysicalSparseCoreSubcoreLauncher {
    /// Uploads `SCS`, `TAC`, and `TEC` `CODE` segments into physical HBM at `code_hbm_base`, programs `SC0..SC3` GCSR `PROGRAM_LOCATION`, `PC`,
    ///
    /// and `SPMEM` window registers (`0xD184_1018` `v5e`/`v5p`, `0xD284_1018` `v6e`, `0xA7F2_0118` `v7x`), rings `RUN_STATUS`, and synchronizes `TC` <-> `SC` completion via hardware `SyncFlag`s and MSI-X vector `1`.
    ///
    /// # Arguments
    ///
    /// * `port` - Concrete [`PhysicalSparseCoreLaunchPort`] implementation (`VFIO`/`Gasket` or recorder).
    /// * `spec` - [`SparseEmbeddingKernelSpec`] specifying generation, `SPMEM` base, and `TC <-> SC` `SyncFlag`s.
    /// * `segments` - Encoded [`EncodedSparseCoreCodeSegments`] (`SCS`, `TAC`, `TEC`).
    /// * `code_hbm_base` - Physical HBM destination address in the chip's `IMEM` partition.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if H2D `CODE` upload, BAR0/BAR2 MMIO programming, or MSI-X completion fails.
    pub fn upload_and_launch<P: PhysicalSparseCoreLaunchPort>(
        port: &mut P,
        spec: &SparseEmbeddingKernelSpec,
        segments: &EncodedSparseCoreCodeSegments,
        code_hbm_base: PhysicalHbmAddr,
    ) -> LibTpuResult<PhysicalSparseCoreLaunchReport> {
        let (code_blob, (scs_off, _), (tile_access_off, _), (tile_exec_off, _)) =
            segments.pack_contiguous_hbm_code_blob();
        port.upload_code_segment_h2d(code_hbm_base, &code_blob)?;

        let gcsr = GenerationGcsrLayout::for_generation(spec.generation);
        let tc_ready_off = Bar0MmioOffset(
            gcsr.bar0_sync_flag_base
                .0
                .saturating_add(u64::from(spec.tc_sc_semaphores.tc_ready_flag.0) * 4),
        );
        let sc_done_off = Bar0MmioOffset(
            gcsr.bar0_sync_flag_base
                .0
                .saturating_add(u64::from(spec.tc_sc_semaphores.sc_done_flag.0) * 4),
        );

        // Reset `sc_done_flag <- 0` and signal `tc_ready_flag <- 1` so `SC0..SC3` can overlap with `TC0`/`TC1`
        port.write_bar0_sync_flag32(sc_done_off, 0)?;
        port.write_bar0_sync_flag32(tc_ready_off, 1)?;

        let mut launched_gcsrs = Vec::new();
        let sc_limit = usize::from(spec.active_subcores_or_channels.clamp(1, 4));
        if gcsr.sparse_cores.is_empty() {
            // `v2`/`v3`/`v4` `BarnaCore`: program BarnaCore channel offset relative to TC0 GCSR bank (`+0x8000`)
            let bc_prog_loc = Bar2MmioOffset(gcsr.tc0.program_location.0 + 0x8000);
            let bc_pc = Bar2MmioOffset(gcsr.tc0.program_location.0 + 0x8008);
            let bc_run = Bar2MmioOffset(gcsr.tc0.run_status.0 + 0x8000);
            port.write_bar2_gcsr64(bc_prog_loc, code_hbm_base.0 + (scs_off as u64))?;
            port.write_bar2_gcsr64(bc_pc, tile_access_off as u64)?;
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            port.write_bar2_gcsr64(bc_run, 1)?;
            launched_gcsrs.push(bc_run);
        } else {
            for sc_win in gcsr.sparse_cores.iter().take(sc_limit) {
                let pc_gcsr = Bar2MmioOffset(sc_win.program_location.0 + 0x08);
                let tile_access_loc_gcsr = Bar2MmioOffset(sc_win.program_location.0 + 0x10);
                let tile_exec_loc_gcsr = Bar2MmioOffset(sc_win.program_location.0 + 0x18);
                let spmem_win_gcsr = Bar2MmioOffset(sc_win.program_location.0 + 0x20);
                let tile_bytes = spec
                    .batch_samples
                    .saturating_mul(spec.feature_dim)
                    .saturating_mul(4)
                    .min(262_144);
                let spmem_word =
                    (u64::from(tile_bytes) << 32) | u64::from(spec.spmem_base_offset.0);

                port.write_bar2_gcsr64(sc_win.core_reset, 0)?;
                port.write_bar2_gcsr64(
                    sc_win.program_location,
                    code_hbm_base.0 + (scs_off as u64),
                )?;
                port.write_bar2_gcsr64(pc_gcsr, 0)?;
                port.write_bar2_gcsr64(
                    tile_access_loc_gcsr,
                    code_hbm_base.0 + (tile_access_off as u64),
                )?;
                port.write_bar2_gcsr64(
                    tile_exec_loc_gcsr,
                    code_hbm_base.0 + (tile_exec_off as u64),
                )?;
                port.write_bar2_gcsr64(spmem_win_gcsr, spmem_word)?;
                std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
                port.write_bar2_gcsr64(sc_win.run_status, 1)?;
                launched_gcsrs.push(sc_win.run_status);
            }
        }

        let done_val = port.await_sync_flag_and_msix(sc_done_off, 1)?;
        Ok(PhysicalSparseCoreLaunchReport {
            generation: spec.generation,
            code_hbm_base,
            code_bytes_uploaded: code_blob.len(),
            launched_run_status_gcsrs: launched_gcsrs,
            final_sc_done_sync_value: done_val,
        })
    }
}
