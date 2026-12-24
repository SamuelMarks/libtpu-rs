//! [`PhysicalTrapAndCoronerEngine`], [`PhysicalPjrtHostCallbackBridge`], and [`PhysicalLinuxSiliconExecutionPort`].

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
#[allow(unused_imports)]
use crate::proto::{ProtoSchemaMessage as _, TpuGenerationProtoExt as _};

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

    /// Captures Riegeli-framed `CoreDumpProto`, `CoronerCoreDumpCollection`,
    ///
    /// and `AllCoreStateSummariesProto` snapshots readable by `libtpu.sdk.diagnostics.read_core_dump` and `read_stall_summaries`.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Physical TPU chip ordinal.
    /// * `generation` - Target [`TpuGeneration`].
    /// * `sampled` - Sampled trap and ECC GCSRs.
    /// * `hlo_op_name` - Resolved HLO op name at `sampled.faulting_pc`.
    #[must_use]
    #[allow(clippy::too_many_lines)]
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
pub(super) type HostExecutionCallback = Box<dyn FnMut(&[u8]) -> LibTpuResult<Vec<u8>> + Send>;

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
    pub syscalls: std::sync::Arc<dyn SyscallProvider>,
    /// Physical BAR0/BAR2 volatile MMIO transport (or Phase 0 golden-trace replay transport).
    pub transport: std::sync::Arc<dyn SiliconMmioTransport>,
    /// Physical HIB HBM DMA engine (`H2D` and `D2H`).
    pub dma_engine: &'a mut PhysicalHibDmaEngine,
    /// Asynchronous MSI-X `eventfd` completion reactor resolving `PJRT_Event` waiters.
    pub reactor: &'a MsiXInterruptReactor,
    /// Open `VFIO` device FD or `Gasket` `/dev/accel*` FD for hardware reset `ioctl`s.
    pub chip_fd: i32,
    /// Logical/physical [`crate::types::DeviceId`] of the attached chip.
    pub device_id: DeviceId,
    /// Target [`TpuGeneration`].
    pub generation: TpuGeneration,
    /// Whether unified Megacore (`TC0` + `TC1`) crossbar mode is active.
    pub megacore_enabled: bool,
    /// Host bring-up mode (`ColdResetBareMetal` or `CloudVmAutoDetect`) used after `VFIO`/`Gasket` reset.
    pub host_mode: PhysicalBringUpHostMode,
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
                &HibDmaHostLayoutPolicy::ContiguousRaw,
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
            &HibDmaHostLayoutPolicy::ContiguousRaw,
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
                &HibDmaHostLayoutPolicy::ContiguousRaw,
            )?;
            return Ok(());
        }
        let aligned_len = dest.len().div_ceil(4) * 4;
        let mut scratch = vec![0_u8; aligned_len];
        let _ = self.dma_engine.submit_d2h(
            hbm_src,
            &mut scratch,
            &HibDmaHostLayoutPolicy::ContiguousRaw,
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
                TensorCoreStatusFlags::HBM_ECC_ERROR.bits(),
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
            KernelDriverMode::Vfio => (VFIO_DEVICE_RESET, 0_usize),
            KernelDriverMode::Gasket => (GASKET_IOCTL_RESET, 8_usize),
        };
        let _ = self.syscalls.ioctl_device(self.chip_fd, req, sz)?;
        let mut cfg = PhysicalChipBringUpConfig::for_chip(self.device_id, self.generation, mode);
        cfg.megacore_enabled = self.megacore_enabled;
        cfg.host_mode = self.host_mode;
        let _ = PhysicalChipBringUpSequencer::new(cfg).bring_up_chip(self.transport.as_ref())?;
        Ok(())
    }
}
