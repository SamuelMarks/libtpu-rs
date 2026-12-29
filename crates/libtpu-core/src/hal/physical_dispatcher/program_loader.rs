//! [`PhysicalSiliconExecutionPort`], [`PhysicalProgramLoader`], and [`PhysicalExecutionDispatcher`].

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
#[allow(unused_imports)]
use crate::proto::{ProtoSchemaMessage as _, TpuGenerationProtoExt as _};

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
    /// Unpacks `CODE`, `DATA`, and `NOBITS` segments from `exec_proto` (decompressing `Zstd` segments when present) and uploads `IMEM` + `CMEM` + `SparseCore` `CODE` into
    ///
    /// physical HBM **once**.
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
            && !crate::types::TpuRuntimeBaseAbiVersion(abi.base_abi_version)
                .is_backward_compatible()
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
