//! `WgpuTpuHal`: Cross-Platform `wgpu` & Browser `WebGPU` Implementation of [`TpuHal`] (`hal_adapter.rs`).
//!
//! Bridges `libtpu-core`'s [`TpuHal`] and async Browser `WebGPU` workflows over any [`WgpuRuntimePort`]
//! ([`crate::real_wgpu_backend::RealWgpuBackend`] or [`crate::software_wgsl_backend::DeterministicWgslSoftwareBackend`]):
//! - Reports [`ExecutionBackendProvenance::WebGpuWgsl`].
//! - Enforces [`libtpu_types::EmulatedHbmQuotaBytes`] / [`libtpu_types::WasmLinearMemoryHbmCapBytes`] with size-bucketed `GPUBuffer` recycling.
//! - Compiles and caches [`WgslExecutableBundleProto`] stages via [`WgslPipelineCache`], supporting both
//!   [`WgslDispatchMode::FusedStructuredKernels`] and [`WgslDispatchMode::RawVliwBitstreamVm`] (plus
//!   transparent [`WgslDispatchMode::WasmSimd128CpuFallback`]).
//! - Provides first-class `async` entrypoints (`execute_program_async`, `execute_raw_vliw_imem_async`,
//!   `read_device_memory_async`, `collect_xspace_async`) for browser UI threads where synchronous blocking is disallowed.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use libtpu_core::compiler::CompiledProgram;
use libtpu_core::config::{ExecutionBackendProvenance, TpuInitConfig};
use libtpu_core::hal::wgsl::vliw_vm::{
    WGSL_VLIW_VM_STATUS_WORDS, check_wgsl_vliw_vm_status, encode_cmem_attr_descriptors_words,
    generation_vliw_codec_params,
};
use libtpu_core::hal::wgsl::{
    encode_compiled_program_imem_stream, lower_compiled_program_to_wgsl_bundle,
    lower_raw_imem_to_wgsl_bundle,
};
use libtpu_core::hal::{
    CachedProgramOutputs, DeviceMemoryStats, DeviceSpec, HardwareTraceRingRecord,
    SharedTpuRuntimeState, SimulatedTpuHal, TopologySpec, TpuHal, global_shared_runtime_state,
};
use libtpu_proto::{
    WebGpuAdapterTelemetryProto, WgslExecutableBundleProto, WgslVliwVmExecutionSummaryProto,
    XSpaceProto,
};
use libtpu_types::{
    ByteSize, ChipCoordinates, ChipId, CoreId, DeviceAddress, DeviceId, HostId, LibTpuError,
    LibTpuResult, LocalHardwareId, MemoryKind, ProcessIndex, TpuGeneration, WgpuBufferHandleId,
    WgslDispatchMode, WgslPipelineDigest64,
};
use parking_lot::Mutex;

use crate::pipeline_cache::{WgslPipelineCache, WgslPipelineCacheStats};
use crate::runtime_port::{
    WgpuBatchWorkloadKind, WgpuCommandBatchSpec, WgpuDispatchPassSpec, WgpuRuntimePort,
};
use crate::xspace_harvester::{
    decode_wgsl_trace_ring_records, encode_xspace_protobuf_bytes, harvest_wgpu_execution_to_xspace,
};

/// Maximum aligned byte size (`65,536` B) eligible for size-bucketed `GPUBuffer` recycling on `deallocate_device_memory`.
const MAX_RECYCLED_GPU_BUFFER_BYTES: u64 = 65_536;

/// Maximum idle recycled `GPUBuffer` handles retained per power-of-two size class per device.
const MAX_RECYCLED_PER_SIZE_CLASS: usize = 16;

/// RAII guard destroying temporary `WgpuRuntimePort` storage buffers on scope exit (`TempBufferDestroyGuard`).
struct TempBufferDestroyGuard<'a> {
    /// Active `WgpuRuntimePort` owning `handles`.
    port: &'a dyn WgpuRuntimePort,
    /// Temporary buffer handles destroyed on `Drop`.
    handles: Vec<WgpuBufferHandleId>,
}

impl Drop for TempBufferDestroyGuard<'_> {
    fn drop(&mut self) {
        for &h in &self.handles {
            let _ = self.port.destroy_storage_buffer(h);
        }
    }
}

/// Input buffer source for [`WgpuTpuHal::prepare_raw_imem_batch`].
#[derive(Clone, Copy)]
enum RawImemInputStaging<'a> {
    /// Host byte payloads passed directly to `execute_raw_vliw_imem_async`.
    HostPayloads(&'a [Vec<u8>]),
    /// Pre-allocated GPU storage buffer records passed to `execute_program` / `execute_program_async`.
    DeviceRecords(&'a [WgpuAllocationRecord]),
}

/// Live GPU buffer allocation metadata tracked per [`DeviceAddress`] (`WgpuAllocationRecord`).
#[derive(Debug, Clone, Copy)]
struct WgpuAllocationRecord {
    /// Underlying [`WgpuRuntimePort`] buffer handle.
    handle: WgpuBufferHandleId,
    /// Logical requested byte size.
    logical_bytes: usize,
    /// Aligned GPU buffer capacity in bytes (power-of-two bucketed for `<= 64 KiB`).
    aligned_bytes: u64,
    /// Memory space kind (`DeviceHbm`, `PinnedHost`, etc.).
    memory_kind: MemoryKind,
}

/// Per-device HBM / VRAM allocation and poison tracker (`WgpuDeviceState`).
#[derive(Debug)]
struct WgpuDeviceState {
    /// Active allocations indexed by synthetic [`DeviceAddress`].
    allocations: BTreeMap<DeviceAddress, WgpuAllocationRecord>,
    /// Recycled small (`<= 64 KiB`) `GPUBuffer` handles keyed by aligned byte size.
    recycled_buckets: BTreeMap<u64, Vec<WgpuBufferHandleId>>,
    /// Currently allocated logical bytes.
    bytes_in_use: u64,
    /// High-water mark of simultaneously allocated logical bytes.
    peak_bytes_in_use: u64,
    /// Cumulative allocation count.
    num_allocs: i64,
    /// Largest single allocation in bytes.
    largest_alloc_bytes: u64,
    /// Enforced HBM / VRAM capacity ceiling in bytes.
    capacity_bytes: u64,
    /// Optional poison message set via [`TpuHal::poison_device`].
    poison_reason: Option<String>,
}

/// Cross-platform `wgpu` & Browser `WebGPU` Hardware Abstraction Layer (`WgpuTpuHal`).
#[derive(Debug)]
pub struct WgpuTpuHal {
    /// Dependency-injected GPU runtime port (`RealWgpuBackend` or `DeterministicWgslSoftwareBackend`).
    port: Arc<dyn WgpuRuntimePort>,
    /// Discovered virtual TPU mesh topology backed by WebGPU VRAM.
    topology: TopologySpec,
    /// Active `WGSL` dispatch policy (`Auto`, `FusedStructuredKernels`, `RawVliwBitstreamVm`, `WasmSimd128CpuFallback`).
    dispatch_mode: WgslDispatchMode,
    /// Configured execution target mode (`PhysicalSiliconStrict`, `PhysicalSiliconOrOfflineEmulator`, `PciAttachedHostCpu`, or `VirtualEmulatorOnly`).
    execution_target_mode: libtpu_core::config::TpuExecutionTargetMode,
    /// Configured pure-lineage output memoization policy (`Disabled` by default).
    output_memoization_policy: libtpu_types::OutputMemoizationPolicy,
    /// `Blake3`-keyed `WGSL` compute pipeline cache.
    pipeline_cache: WgslPipelineCache,
    /// Next synthetic 64-bit [`DeviceAddress`] (`0x2000_0000`, `0x2001_0000`, ...).
    next_iova: AtomicU64,
    /// Per-device VRAM allocation tables.
    devices: Mutex<BTreeMap<DeviceId, WgpuDeviceState>>,
    /// Fallback CPU `WasmSimd128` / host SIMD HAL used when `dispatch_mode == WgslDispatchMode::WasmSimd128CpuFallback`.
    cpu_fallback_hal: SimulatedTpuHal,
    /// Shared runtime telemetry & `XSpace` sink.
    runtime_state: Arc<SharedTpuRuntimeState>,
    /// Most recent harvested [`XSpaceProto`] snapshot.
    last_xspace: Mutex<Option<XSpaceProto>>,
}

impl WgpuTpuHal {
    /// Constructs a [`WgpuTpuHal`] from a [`TpuInitConfig`] and an initialized [`WgpuRuntimePort`].
    ///
    /// # Arguments
    ///
    /// * `config` - TPU initialization configuration (`generation`, mesh bounds, `--xla_tpu_wgsl_mode`, HBM quota).
    /// * `port` - Concrete [`WgpuRuntimePort`] (`Arc<RealWgpuBackend>` or `Arc<DeterministicWgslSoftwareBackend>`).
    #[must_use]
    pub fn new(config: &TpuInitConfig, port: Arc<dyn WgpuRuntimePort>) -> Self {
        Self::with_runtime_state(config, port, Arc::clone(global_shared_runtime_state()))
    }

    /// Constructs a [`WgpuTpuHal`] bound to an explicit [`SharedTpuRuntimeState`].
    ///
    /// # Arguments
    ///
    /// * `config` - TPU initialization configuration.
    /// * `port` - Concrete [`WgpuRuntimePort`].
    /// * `runtime_state` - Shared telemetry and `XSpace` profiler sink.
    #[must_use]
    pub fn with_runtime_state(
        config: &TpuInitConfig,
        port: Arc<dyn WgpuRuntimePort>,
        runtime_state: Arc<SharedTpuRuntimeState>,
    ) -> Self {
        let generation: TpuGeneration = config.generation;
        let devs_per_chip = generation.logical_devices_per_chip();
        let adapter_info = port.adapter_telemetry(0, config.wgsl_dispatch_mode().as_str());
        let quota_cap = config
            .emulated_hbm_quota_override()
            .map_or_else(|| generation.hbm_bytes_per_device(), |q| q.0)
            .min(adapter_info.max_buffer_bytes.max(16_777_216));

        let mut devices_spec = Vec::new();
        let mut dev_map = BTreeMap::new();
        let mut global_dev = 0_u32;
        let mut global_chip = 0_u32;
        let mut local_hw = 0_i32;

        for cz in 0..config.chips_per_host_bounds.z.max(1) {
            for cy in 0..config.chips_per_host_bounds.y.max(1) {
                for cx in 0..config.chips_per_host_bounds.x.max(1) {
                    for core in 0..devs_per_chip {
                        let dev_id = DeviceId(global_dev);
                        devices_spec.push(DeviceSpec {
                            device_id: dev_id,
                            chip_id: ChipId(global_chip),
                            core_on_chip: CoreId(core),
                            host_id: HostId(0),
                            process_index: ProcessIndex(0),
                            local_hardware_id: LocalHardwareId(local_hw),
                            chip_coords: ChipCoordinates::new(cx, cy, cz),
                            host_coords: ChipCoordinates::new(0, 0, 0),
                            is_addressable: true,
                            generation,
                        });
                        runtime_state.register_device_capacity(dev_id, quota_cap);
                        dev_map.insert(
                            dev_id,
                            WgpuDeviceState {
                                allocations: BTreeMap::new(),
                                recycled_buckets: BTreeMap::new(),
                                bytes_in_use: 0,
                                peak_bytes_in_use: 0,
                                num_allocs: 0,
                                largest_alloc_bytes: 0,
                                capacity_bytes: quota_cap,
                                poison_reason: None,
                            },
                        );
                        local_hw += 1;
                        global_dev += 1;
                    }
                    global_chip += 1;
                }
            }
        }

        let topology = TopologySpec {
            platform_name: String::from("tpu"),
            platform_version: format!(
                "PJRT C API\nlibtpu-rs {} ({generation} WebGPU/WGSL: {})\n",
                libtpu_core::LIBTPU_PYPI_VERSION,
                adapter_info.adapter_name
            ),
            generation,
            chip_bounds: config.chips_per_host_bounds,
            host_bounds: ChipCoordinates::new(1, 1, 1),
            chips_per_host: config.chips_per_host(),
            devices: devices_spec,
        };
        let cpu_fallback_hal =
            SimulatedTpuHal::with_runtime_state(config, Arc::clone(&runtime_state));

        Self {
            port,
            topology,
            dispatch_mode: config.wgsl_dispatch_mode(),
            execution_target_mode: config.execution_target_mode(),
            output_memoization_policy: config.output_memoization_policy(),
            pipeline_cache: WgslPipelineCache::new(),
            next_iova: AtomicU64::new(0x2000_0000),
            devices: Mutex::new(dev_map),
            cpu_fallback_hal,
            runtime_state,
            last_xspace: Mutex::new(None),
        }
    }

    /// Returns the active [`WgslDispatchMode`].
    #[must_use]
    pub const fn dispatch_mode(&self) -> WgslDispatchMode {
        self.dispatch_mode
    }

    /// Returns live [`WgslPipelineCacheStats`] (`resident_pipelines`, `cache_hits`, `cache_misses`).
    #[must_use]
    pub fn pipeline_cache_stats(&self) -> WgslPipelineCacheStats {
        self.pipeline_cache.stats()
    }

    /// Snapshots [`WebGpuAdapterTelemetryProto`] enriched with current `Blake3` pipeline cache occupancy.
    #[must_use]
    pub fn adapter_telemetry(&self) -> WebGpuAdapterTelemetryProto {
        self.port
            .adapter_telemetry(self.pipeline_cache.len(), self.dispatch_mode.as_str())
    }

    /// Compiles a [`CompiledProgram`] into its [`WgslExecutableBundleProto`] using this HAL's adapter features and dispatch mode.
    ///
    /// # Arguments
    ///
    /// * `program` - Source [`CompiledProgram`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `WGSL` shader lowering fails.
    pub fn lower_program_to_wgsl_bundle(
        &self,
        program: &CompiledProgram,
    ) -> LibTpuResult<WgslExecutableBundleProto> {
        let num_shards = u32::try_from(self.topology.devices.len().max(1)).unwrap_or(1);
        lower_compiled_program_to_wgsl_bundle(
            program,
            self.topology.generation,
            self.dispatch_mode,
            self.port.adapter_features(),
            num_shards,
            self.runtime_state.is_profiling_active(),
        )
    }

    /// Reads `len_bytes` from `address` on `device_id` asynchronously (`GPUBuffer.mapAsync`).
    ///
    /// # Arguments
    ///
    /// * `device_id` - Source logical TPU [`DeviceId`].
    /// * `address` - Allocated [`DeviceAddress`].
    /// * `len_bytes` - Byte length to read back.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `device_id` or `address` is unknown, out of bounds, or `mapAsync` fails.
    pub async fn read_device_memory_async(
        &self,
        device_id: DeviceId,
        address: DeviceAddress,
        len_bytes: usize,
    ) -> LibTpuResult<Vec<u8>> {
        if self.dispatch_mode == WgslDispatchMode::WasmSimd128CpuFallback {
            let mut out = vec![0_u8; len_bytes];
            self.cpu_fallback_hal
                .read_device_memory(device_id, address, &mut out)?;
            return Ok(out);
        }
        let rec = self.lookup_allocation(device_id, address)?;
        if len_bytes > rec.logical_bytes {
            return Err(LibTpuError::TransferFailed {
                direction: "D2H_WebGPU_Async",
                reason: format!(
                    "Requested {len_bytes} B exceeds allocation size {} B",
                    rec.logical_bytes
                ),
            });
        }
        self.port.read_buffer_async(rec.handle, 0, len_bytes).await
    }

    /// Executes `program` asynchronously on `device_id` over `WebGPU` (`GPUBuffer`s), suitable for browser UI threads.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical TPU [`DeviceId`].
    /// * `program` - Lowered [`CompiledProgram`].
    /// * `inputs` - Input [`DeviceAddress`] slice.
    /// * `outputs` - Output [`DeviceAddress`] slice.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `device_id` is poisoned, handles are invalid, or GPU execution fails.
    pub async fn execute_program_async(
        &self,
        device_id: DeviceId,
        program: Arc<CompiledProgram>,
        inputs: &[DeviceAddress],
        outputs: &[DeviceAddress],
    ) -> LibTpuResult<()> {
        if self.dispatch_mode == WgslDispatchMode::WasmSimd128CpuFallback {
            return self
                .cpu_fallback_hal
                .execute_program(device_id, &program, inputs, outputs);
        }
        let (batch, stage_names, raw_vm_handles) =
            self.prepare_program_command_batch(device_id, Arc::clone(&program), inputs, outputs)?;
        let metrics = self.port.submit_command_batch_async(&batch).await?;
        let mut trace_recs = Vec::new();
        if let Some((status_h, trace_h, hbm_h, out_slices, out_handles, temp_handles)) =
            raw_vm_handles
        {
            let _temp_guard = TempBufferDestroyGuard {
                port: self.port.as_ref(),
                handles: temp_handles,
            };
            let status_bytes = self
                .port
                .read_buffer_async(status_h, 0, WGSL_VLIW_VM_STATUS_WORDS * 4)
                .await?;
            let (isa_code, _, _, _) = generation_vliw_codec_params(self.topology.generation);
            let mut status_words = [0_u32; WGSL_VLIW_VM_STATUS_WORDS];
            for (dst, ch) in status_words.iter_mut().zip(status_bytes.chunks_exact(4)) {
                let mut b4 = [0_u8; 4];
                b4.copy_from_slice(ch);
                *dst = u32::from_le_bytes(b4);
            }
            let s = check_wgsl_vliw_vm_status(isa_code, device_id.0, &status_words)?;
            if s.trace_records_emitted > 0 {
                let ring_len = (usize::try_from(s.trace_records_emitted)
                    .unwrap_or(0)
                    .min(1024))
                    * 32;
                let ring_bytes = self.port.read_buffer_async(trace_h, 0, ring_len).await?;
                trace_recs = decode_wgsl_trace_ring_records(&ring_bytes, s.trace_records_emitted);
            }
            for (&(off, len), &dst_h) in out_slices.iter().zip(out_handles.iter()) {
                let _ = self
                    .port
                    .copy_buffer_to_buffer(hbm_h, off, dst_h, 0, len as u64);
            }
        }
        let xspace = harvest_wgpu_execution_to_xspace(
            &self.runtime_state,
            device_id,
            &program.name,
            &stage_names,
            &metrics,
            &trace_recs,
        );
        *self.last_xspace.lock() = Some(xspace);
        Ok(())
    }

    /// Executes a raw binary `jfc`–`iwc` `TensorCore` `IMEM` (+ optional `SparseCore` `V2`/`V3` `SC_IMEM`)
    /// bitstream directly inside the `@workgroup_size(128, 1, 1)` in-WGSL VM asynchronously.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`TpuGeneration`] (`V2`–`V7x`).
    /// * `imem_bytes` - Raw `TensorCore` VLIW `IMEM` bitstream.
    /// * `sc_imem_bytes` - Optional raw `SparseCore` `V2`/`V3` `IMEM` bitstream.
    /// * `input_payloads` - Host byte slices staged into GPU `HBM` input buffers.
    /// * `output_byte_lengths` - Expected byte lengths of each output buffer.
    /// * `profiler_active` - Whether `32`-byte `HardwareTraceRingRecord` capture is enabled.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::WgslVliwBitstreamTrap`] if in-WGSL magic, alignment, `HighwayHash64` tag,
    /// or `SparseCore` opcode verification traps on the GPU.
    pub async fn execute_raw_vliw_imem_async(
        &self,
        generation: TpuGeneration,
        imem_bytes: &[u8],
        sc_imem_bytes: &[u8],
        input_payloads: &[Vec<u8>],
        output_byte_lengths: &[usize],
        profiler_active: bool,
    ) -> LibTpuResult<(
        Vec<Vec<u8>>,
        WgslVliwVmExecutionSummaryProto,
        Vec<HardwareTraceRingRecord>,
    )> {
        let (batch, stage_names, hbm_h, trace_h, status_h, out_slices, temp_handles) = self
            .prepare_raw_imem_batch(
                generation,
                imem_bytes,
                sc_imem_bytes,
                &[0_u32],
                Vec::new(),
                RawImemInputStaging::HostPayloads(input_payloads),
                output_byte_lengths,
                profiler_active,
            )?;

        let submit_res = self.port.submit_command_batch_async(&batch).await;
        let status_res = self
            .port
            .read_buffer_async(status_h, 0, WGSL_VLIW_VM_STATUS_WORDS * 4)
            .await;
        let cleanup = |handles: &[WgpuBufferHandleId]| {
            for &h in handles {
                let _ = self.port.destroy_storage_buffer(h);
            }
        };
        let metrics = match submit_res {
            Ok(m) => m,
            Err(e) => {
                cleanup(&temp_handles);
                return Err(e);
            }
        };
        let status_bytes = match status_res {
            Ok(b) => b,
            Err(e) => {
                cleanup(&temp_handles);
                return Err(e);
            }
        };
        let mut status_words = [0_u32; WGSL_VLIW_VM_STATUS_WORDS];
        for (dst, ch) in status_words.iter_mut().zip(status_bytes.chunks_exact(4)) {
            let mut b4 = [0_u8; 4];
            b4.copy_from_slice(ch);
            *dst = u32::from_le_bytes(b4);
        }
        let (isa_code, _, _, _) = generation_vliw_codec_params(generation);
        let summary = match check_wgsl_vliw_vm_status(isa_code, 0, &status_words) {
            Ok(s) => s,
            Err(trap_err) => {
                cleanup(&temp_handles);
                return Err(trap_err);
            }
        };

        let mut outputs = Vec::with_capacity(out_slices.len());
        for &(off, len) in &out_slices {
            let bytes = self.port.read_buffer_async(hbm_h, off, len).await?;
            outputs.push(bytes);
        }
        let trace_records = if summary.trace_records_emitted > 0 {
            let ring_len = (usize::try_from(summary.trace_records_emitted)
                .unwrap_or(0)
                .min(1024))
                * 32;
            let ring_bytes = self.port.read_buffer_async(trace_h, 0, ring_len).await?;
            decode_wgsl_trace_ring_records(&ring_bytes, summary.trace_records_emitted)
        } else {
            Vec::new()
        };
        cleanup(&temp_handles);

        let xspace = harvest_wgpu_execution_to_xspace(
            &self.runtime_state,
            DeviceId(0),
            isa_code,
            &stage_names,
            &metrics,
            &trace_records,
        );
        *self.last_xspace.lock() = Some(xspace);
        Ok((outputs, summary, trace_records))
    }

    /// Synchronously executes a raw binary `jfc`–`iwc` + `SparseCore` `V2`/`V3` bitstream on native/software backends.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`TpuGeneration`].
    /// * `imem_bytes` - Raw `TensorCore` VLIW `IMEM` bitstream.
    /// * `sc_imem_bytes` - Optional raw `SparseCore` `V2`/`V3` `IMEM` bitstream.
    /// * `input_payloads` - Input byte buffers.
    /// * `output_byte_lengths` - Output byte buffer lengths.
    /// * `profiler_active` - Whether `32`-byte `HardwareTraceRingRecord` capture is active.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] on GPU bitstream traps or unsupported blocking map on browser `wasm32`.
    #[cfg(not(target_family = "wasm"))]
    pub fn execute_raw_vliw_imem_blocking(
        &self,
        generation: TpuGeneration,
        imem_bytes: &[u8],
        sc_imem_bytes: &[u8],
        input_payloads: &[Vec<u8>],
        output_byte_lengths: &[usize],
        profiler_active: bool,
    ) -> LibTpuResult<(
        Vec<Vec<u8>>,
        WgslVliwVmExecutionSummaryProto,
        Vec<HardwareTraceRingRecord>,
    )> {
        pollster::block_on(self.execute_raw_vliw_imem_async(
            generation,
            imem_bytes,
            sc_imem_bytes,
            input_payloads,
            output_byte_lengths,
            profiler_active,
        ))
    }

    /// Asynchronously exports the latest harvested `XSpace` timeline as wire-compatible protobuf bytes.
    pub fn collect_xspace_async(&self) -> std::future::Ready<Vec<u8>> {
        let xspace = self.last_xspace.lock().clone().unwrap_or_else(|| {
            harvest_wgpu_execution_to_xspace(
                &self.runtime_state,
                DeviceId(0),
                "idle",
                &[],
                &crate::runtime_port::WgpuBatchExecutionMetrics::default(),
                &[],
            )
        });
        std::future::ready(encode_xspace_protobuf_bytes(&xspace))
    }

    /// Looks up a validated [`WgpuAllocationRecord`] on `(device_id, address)` and checks poison status.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Owning logical TPU [`DeviceId`].
    /// * `address` - Target [`DeviceAddress`] handle.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `device_id` is unknown/poisoned or `address` is not live.
    fn lookup_allocation(
        &self,
        device_id: DeviceId,
        address: DeviceAddress,
    ) -> LibTpuResult<WgpuAllocationRecord> {
        let guard = self.devices.lock();
        let dev = guard.get(&device_id).ok_or(LibTpuError::DeviceNotFound {
            device_id: device_id.0,
        })?;
        if let Some(ref reason) = dev.poison_reason {
            return Err(LibTpuError::ExecutionFailed {
                device_id: device_id.0,
                reason: format!("Device {} is poisoned: {reason}", device_id.0),
            });
        }
        let found = dev.allocations.get(&address).copied();
        drop(guard);
        found.ok_or_else(|| LibTpuError::TransferFailed {
            direction: "WebGPU_HBM_Lookup",
            reason: format!("Invalid WebGPU HBM address {:#x}", address.0),
        })
    }

    /// Prepares a [`WgpuCommandBatchSpec`] for `program` in either structured fused mode or raw VLIW VM mode.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Executing logical TPU [`DeviceId`].
    /// * `program` - Lowered [`CompiledProgram`].
    /// * `inputs` - Input [`DeviceAddress`] slice.
    /// * `outputs` - Output [`DeviceAddress`] slice.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if buffer lookup, shader lowering, or pipeline compilation fails.
    #[allow(clippy::type_complexity, clippy::too_many_lines)]
    fn prepare_program_command_batch(
        &self,
        device_id: DeviceId,
        program: Arc<CompiledProgram>,
        inputs: &[DeviceAddress],
        outputs: &[DeviceAddress],
    ) -> LibTpuResult<(
        WgpuCommandBatchSpec,
        Vec<String>,
        Option<(
            WgpuBufferHandleId,
            WgpuBufferHandleId,
            WgpuBufferHandleId,
            Vec<(u64, usize)>,
            Vec<WgpuBufferHandleId>,
            Vec<WgpuBufferHandleId>,
        )>,
    )> {
        let poison_opt = {
            let guard = self.devices.lock();
            let dev = guard.get(&device_id).ok_or(LibTpuError::DeviceNotFound {
                device_id: device_id.0,
            })?;
            let reason = dev.poison_reason.clone();
            drop(guard);
            reason
        };
        if let Some(reason) = poison_opt {
            return Err(LibTpuError::ExecutionFailed {
                device_id: device_id.0,
                reason: format!("Device {} is poisoned: {reason}", device_id.0),
            });
        }
        let mut in_records = Vec::with_capacity(inputs.len());
        for &addr in inputs {
            in_records.push(self.lookup_allocation(device_id, addr)?);
        }
        let mut out_records = Vec::with_capacity(outputs.len());
        for &addr in outputs {
            out_records.push(self.lookup_allocation(device_id, addr)?);
        }

        let bundle = self.lower_program_to_wgsl_bundle(&program)?;
        if bundle.requires_raw_vliw_vm {
            let imem = encode_compiled_program_imem_stream(&program, self.topology.generation);
            let cmem_words = encode_cmem_attr_descriptors_words(&program);
            let cmem_rodata = program.serialize();
            libtpu_core::hal::emulator::core_engine::register_precompiled_cmem_rodata(
                &cmem_rodata,
                &program,
            );
            let out_lens: Vec<usize> = out_records.iter().map(|r| r.logical_bytes.max(4)).collect();
            let out_handles: Vec<WgpuBufferHandleId> =
                out_records.iter().map(|r| r.handle).collect();
            let (batch, names, hbm_h, trace_h, status_h, out_slices, temp_handles) = self
                .prepare_raw_imem_batch(
                    self.topology.generation,
                    &imem,
                    &[],
                    &cmem_words,
                    cmem_rodata,
                    RawImemInputStaging::DeviceRecords(&in_records),
                    &out_lens,
                    self.runtime_state.is_profiling_active(),
                )?;
            return Ok((
                batch,
                names,
                Some((
                    status_h,
                    trace_h,
                    hbm_h,
                    out_slices,
                    out_handles,
                    temp_handles,
                )),
            ));
        }

        let in_handles: Vec<WgpuBufferHandleId> = in_records.iter().map(|r| r.handle).collect();
        let out_handles: Vec<WgpuBufferHandleId> = out_records.iter().map(|r| r.handle).collect();
        let max_slot = bundle
            .stages
            .iter()
            .flat_map(|s| {
                s.input_buffer_slots
                    .iter()
                    .chain(s.output_buffer_slots.iter())
                    .copied()
            })
            .max()
            .unwrap_or(0) as usize;
        let mut slot_table: Vec<WgpuBufferHandleId> = Vec::with_capacity(max_slot + 2);
        let fallback_h = out_handles
            .first()
            .or_else(|| in_handles.first())
            .copied()
            .unwrap_or(WgpuBufferHandleId(0));
        for idx in 0..=max_slot {
            if let Some(&ih) = in_handles.get(idx) {
                slot_table.push(ih);
            } else if let Some(out_pos) = program.output_slots.iter().position(|&s| s == idx)
                && let Some(&oh) = out_handles.get(out_pos)
            {
                slot_table.push(oh);
            } else {
                slot_table.push(fallback_h);
            }
        }

        let mut passes = Vec::with_capacity(bundle.stages.len());
        let mut stage_names = Vec::with_capacity(bundle.stages.len());
        for stage in &bundle.stages {
            let pid = self
                .pipeline_cache
                .get_or_compile(self.port.as_ref(), stage)?;
            let mut bound = Vec::new();
            for &s in &stage.input_buffer_slots {
                bound.push(slot_table.get(s as usize).copied().unwrap_or(fallback_h));
            }
            for &s in &stage.output_buffer_slots {
                bound.push(slot_table.get(s as usize).copied().unwrap_or(fallback_h));
            }
            stage_names.push(stage.entry_point.clone());
            passes.push(WgpuDispatchPassSpec {
                pipeline_id: pid,
                pipeline_digest: WgslPipelineDigest64(stage.pipeline_blake3_tag64),
                stage: stage.clone(),
                bound_buffers: bound,
            });
        }

        Ok((
            WgpuCommandBatchSpec {
                label: format!("libtpu-wgsl-{}", program.name),
                passes,
                workload: WgpuBatchWorkloadKind::StructuredProgram {
                    generation: self.topology.generation,
                    program,
                    input_buffers: in_handles,
                    output_buffers: out_handles,
                },
                capture_timestamps: self.runtime_state.is_profiling_active(),
            },
            stage_names,
            None,
        ))
    }

    /// Allocates and stages the 8 GPU storage buffers (`@binding(0..=7)`) for an in-WGSL raw VLIW VM execution batch.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`TpuGeneration`].
    /// * `imem_bytes` - Raw `TensorCore` VLIW `IMEM` bitstream.
    /// * `sc_imem_bytes` - Optional raw `SparseCore` `V2`/`V3` bitstream.
    /// * `cmem_words` - Compact `CMEM` `.rodata` descriptor words.
    /// * `cmem_rodata_bytes` - Serialized `LTPUEXEC` `.rodata` payload (empty for standalone raw `IMEM`).
    /// * `input_staging` - Host byte slices or pre-allocated GPU buffer records.
    /// * `output_byte_lengths` - Expected output byte sizes.
    /// * `profiler_active` - Whether `32`-byte `HardwareTraceRingRecord` capture is active.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if temporary storage buffer creation, upload, or pipeline compilation fails.
    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::type_complexity
    )]
    fn prepare_raw_imem_batch(
        &self,
        generation: TpuGeneration,
        imem_bytes: &[u8],
        sc_imem_bytes: &[u8],
        cmem_words: &[u32],
        cmem_rodata_bytes: Vec<u8>,
        input_staging: RawImemInputStaging<'_>,
        output_byte_lengths: &[usize],
        profiler_active: bool,
    ) -> LibTpuResult<(
        WgpuCommandBatchSpec,
        Vec<String>,
        WgpuBufferHandleId,
        WgpuBufferHandleId,
        WgpuBufferHandleId,
        Vec<(u64, usize)>,
        Vec<WgpuBufferHandleId>,
    )> {
        let largest_input_bytes = match input_staging {
            RawImemInputStaging::HostPayloads(payloads) => {
                payloads.iter().map(Vec::len).max().unwrap_or(512)
            }
            RawImemInputStaging::DeviceRecords(records) => records
                .iter()
                .map(|r| usize::try_from(r.aligned_bytes).unwrap_or(r.logical_bytes))
                .max()
                .unwrap_or(512),
        };
        let max_io_bytes = output_byte_lengths
            .iter()
            .copied()
            .max()
            .unwrap_or(512)
            .max(largest_input_bytes)
            .max(512);
        let tile_elems = u32::try_from((max_io_bytes / 4).max(128)).unwrap_or(256);
        let num_shards = u32::try_from(self.topology.devices.len().max(1)).unwrap_or(1);
        let bundle = lower_raw_imem_to_wgsl_bundle(
            generation,
            imem_bytes,
            sc_imem_bytes,
            self.port.adapter_features(),
            num_shards,
            tile_elems,
            profiler_active,
        )?;

        let mut temp_handles = Vec::with_capacity(8);
        let alloc_temp = |sz: u64,
                          lbl: &str,
                          list: &mut Vec<WgpuBufferHandleId>|
         -> LibTpuResult<WgpuBufferHandleId> {
            let h = self.port.create_storage_buffer(sz.max(16), lbl)?;
            list.push(h);
            Ok(h)
        };

        let imem_h = alloc_temp(imem_bytes.len() as u64, "vm-imem", &mut temp_handles)?;
        self.port.write_buffer(imem_h, 0, imem_bytes)?;

        let sc_h = alloc_temp(sc_imem_bytes.len() as u64, "vm-sc-imem", &mut temp_handles)?;
        if !sc_imem_bytes.is_empty() {
            self.port.write_buffer(sc_h, 0, sc_imem_bytes)?;
        }

        let cmem_bytes: &[u8] = bytemuck::cast_slice(cmem_words);
        let cmem_h = alloc_temp(cmem_bytes.len() as u64, "vm-cmem-attrs", &mut temp_handles)?;
        self.port.write_buffer(cmem_h, 0, cmem_bytes)?;

        let mut hbm_cursor = 0_u64;
        let input_slices: Vec<(u64, usize)> = match input_staging {
            RawImemInputStaging::HostPayloads(payloads) => payloads
                .iter()
                .map(|inp| {
                    let off = hbm_cursor;
                    let len = inp.len();
                    hbm_cursor =
                        hbm_cursor.saturating_add((len as u64).max(16).next_multiple_of(16));
                    (off, len)
                })
                .collect(),
            RawImemInputStaging::DeviceRecords(records) => records
                .iter()
                .map(|rec| {
                    let off = hbm_cursor;
                    let slab_len = rec.logical_bytes;
                    hbm_cursor =
                        hbm_cursor.saturating_add(rec.aligned_bytes.max(256).next_multiple_of(64));
                    (off, slab_len)
                })
                .collect(),
        };
        let mut output_slices = Vec::with_capacity(output_byte_lengths.len());
        for &olen in output_byte_lengths {
            let off = hbm_cursor;
            output_slices.push((off, olen));
            hbm_cursor = hbm_cursor.saturating_add((olen as u64).max(16).next_multiple_of(16));
        }
        let hbm_h = alloc_temp(hbm_cursor.max(4096), "vm-hbm", &mut temp_handles)?;
        match input_staging {
            RawImemInputStaging::HostPayloads(payloads) => {
                for (&(off, _), inp) in input_slices.iter().zip(payloads.iter()) {
                    if !inp.is_empty() {
                        self.port.write_buffer(hbm_h, off, inp)?;
                    }
                }
            }
            RawImemInputStaging::DeviceRecords(records) => {
                for (&(off, _), rec) in input_slices.iter().zip(records.iter()) {
                    if rec.logical_bytes > 0 {
                        self.port.copy_buffer_to_buffer(
                            rec.handle,
                            0,
                            hbm_h,
                            off,
                            rec.logical_bytes as u64,
                        )?;
                    }
                }
            }
        }

        let vreg_bytes = u64::from(tile_elems) * 4 * 256;
        let vreg_h = alloc_temp(vreg_bytes, "vm-vreg-arena", &mut temp_handles)?;
        let vmem_h = alloc_temp(65_536, "vm-vmem-arena", &mut temp_handles)?;
        let trace_h = alloc_temp(1024 * 32, "vm-trace-ring", &mut temp_handles)?;
        let status_h = alloc_temp(
            (WGSL_VLIW_VM_STATUS_WORDS * 4) as u64,
            "vm-status",
            &mut temp_handles,
        )?;

        let vm_bindings = vec![
            imem_h, sc_h, cmem_h, hbm_h, vreg_h, vmem_h, trace_h, status_h,
        ];
        let mut passes = Vec::with_capacity(bundle.stages.len());
        let mut stage_names = Vec::with_capacity(bundle.stages.len());
        for stage in &bundle.stages {
            let pid = self
                .pipeline_cache
                .get_or_compile(self.port.as_ref(), stage)?;
            let bound = if stage.is_ici_collective_barrier {
                vec![vreg_h; (num_shards as usize) * 2]
            } else {
                vm_bindings.clone()
            };
            stage_names.push(stage.entry_point.clone());
            passes.push(WgpuDispatchPassSpec {
                pipeline_id: pid,
                pipeline_digest: WgslPipelineDigest64(stage.pipeline_blake3_tag64),
                stage: stage.clone(),
                bound_buffers: bound,
            });
        }

        let batch = WgpuCommandBatchSpec {
            label: String::from("libtpu-raw-vliw-vm"),
            passes,
            workload: WgpuBatchWorkloadKind::RawVliwBitstreamVm {
                generation,
                imem_buffer: imem_h,
                imem_byte_len: imem_bytes.len(),
                sc_imem_buffer: sc_h,
                sc_imem_byte_len: sc_imem_bytes.len(),
                cmem_attr_buffer: cmem_h,
                cmem_rodata_bytes,
                hbm_buffer: hbm_h,
                vreg_arena_buffer: vreg_h,
                vmem_arena_buffer: vmem_h,
                trace_ring_buffer: trace_h,
                vm_status_buffer: status_h,
                input_slices,
                output_slices: output_slices.clone(),
                profiler_active,
            },
            capture_timestamps: profiler_active,
        };
        Ok((
            batch,
            stage_names,
            hbm_h,
            trace_h,
            status_h,
            output_slices,
            temp_handles,
        ))
    }
}

impl TpuHal for WgpuTpuHal {
    fn discover_topology(&self) -> LibTpuResult<TopologySpec> {
        Ok(self.topology.clone())
    }

    fn allocate_device_memory(
        &self,
        device_id: DeviceId,
        memory_kind: MemoryKind,
        size: ByteSize,
    ) -> LibTpuResult<DeviceAddress> {
        if self.dispatch_mode == WgslDispatchMode::WasmSimd128CpuFallback {
            return self
                .cpu_fallback_hal
                .allocate_device_memory(device_id, memory_kind, size);
        }
        let req_u64 = size.0 as u64;
        let aligned = if req_u64 <= MAX_RECYCLED_GPU_BUFFER_BYTES {
            req_u64.max(256).next_power_of_two()
        } else {
            req_u64.next_multiple_of(256)
        };
        let recycled_opt = {
            let mut guard = self.devices.lock();
            let dev = guard
                .get_mut(&device_id)
                .ok_or(LibTpuError::DeviceNotFound {
                    device_id: device_id.0,
                })?;
            if dev.bytes_in_use.saturating_add(req_u64) > dev.capacity_bytes {
                return Err(LibTpuError::OutOfMemory {
                    requested_bytes: size.0,
                    available_bytes: usize::try_from(
                        dev.capacity_bytes.saturating_sub(dev.bytes_in_use),
                    )
                    .unwrap_or(0),
                });
            }
            let popped = dev.recycled_buckets.get_mut(&aligned).and_then(Vec::pop);
            drop(guard);
            popped
        };
        let handle = if let Some(h) = recycled_opt {
            h
        } else {
            self.port.create_storage_buffer(aligned, "libtpu-hbm-buf")?
        };
        let addr = DeviceAddress(self.next_iova.fetch_add(0x10_000, Ordering::Relaxed));
        let mut guard = self.devices.lock();
        let mut cap_u64 = 0_u64;
        for (&id, dev) in guard.iter_mut() {
            if id == device_id {
                cap_u64 = dev.capacity_bytes;
                dev.allocations.insert(
                    addr,
                    WgpuAllocationRecord {
                        handle,
                        logical_bytes: size.0,
                        aligned_bytes: aligned,
                        memory_kind,
                    },
                );
                dev.bytes_in_use = dev.bytes_in_use.saturating_add(req_u64);
                dev.peak_bytes_in_use = dev.peak_bytes_in_use.max(dev.bytes_in_use);
                dev.num_allocs = dev.num_allocs.saturating_add(1);
                dev.largest_alloc_bytes = dev.largest_alloc_bytes.max(req_u64);
            }
        }
        drop(guard);
        self.runtime_state
            .record_hbm_alloc(device_id, addr, req_u64, cap_u64);
        Ok(addr)
    }

    fn deallocate_device_memory(
        &self,
        device_id: DeviceId,
        address: DeviceAddress,
    ) -> LibTpuResult<()> {
        if self.dispatch_mode == WgslDispatchMode::WasmSimd128CpuFallback {
            return self
                .cpu_fallback_hal
                .deallocate_device_memory(device_id, address);
        }
        let (to_destroy, freed_u64) = {
            let mut guard = self.devices.lock();
            let dev = guard
                .get_mut(&device_id)
                .ok_or(LibTpuError::DeviceNotFound {
                    device_id: device_id.0,
                })?;
            let rec =
                dev.allocations
                    .remove(&address)
                    .ok_or_else(|| LibTpuError::TransferFailed {
                        direction: "WebGPU_Dealloc",
                        reason: format!("Unknown WebGPU HBM address {:#x}", address.0),
                    })?;
            let _ = rec.memory_kind;
            let freed = rec.logical_bytes as u64;
            dev.bytes_in_use = dev.bytes_in_use.saturating_sub(freed);
            let destroy_opt = if rec.aligned_bytes <= MAX_RECYCLED_GPU_BUFFER_BYTES {
                let list = dev.recycled_buckets.entry(rec.aligned_bytes).or_default();
                if list.len() < MAX_RECYCLED_PER_SIZE_CLASS {
                    list.push(rec.handle);
                    None
                } else {
                    Some(rec.handle)
                }
            } else {
                Some(rec.handle)
            };
            drop(guard);
            (destroy_opt, freed)
        };
        self.runtime_state
            .record_hbm_dealloc(device_id, address, freed_u64);
        if let Some(h) = to_destroy {
            self.port.destroy_storage_buffer(h)?;
        }
        Ok(())
    }

    fn write_device_memory(
        &self,
        device_id: DeviceId,
        address: DeviceAddress,
        data: &[u8],
    ) -> LibTpuResult<()> {
        if self.dispatch_mode == WgslDispatchMode::WasmSimd128CpuFallback {
            return self
                .cpu_fallback_hal
                .write_device_memory(device_id, address, data);
        }
        let rec = self.lookup_allocation(device_id, address)?;
        if data.len() > rec.logical_bytes {
            return Err(LibTpuError::TransferFailed {
                direction: "H2D_WebGPU",
                reason: format!(
                    "H2D payload ({} B) exceeds allocated buffer ({} B)",
                    data.len(),
                    rec.logical_bytes
                ),
            });
        }
        self.port.write_buffer(rec.handle, 0, data)
    }

    fn read_device_memory(
        &self,
        device_id: DeviceId,
        address: DeviceAddress,
        out: &mut [u8],
    ) -> LibTpuResult<()> {
        if self.dispatch_mode == WgslDispatchMode::WasmSimd128CpuFallback {
            return self
                .cpu_fallback_hal
                .read_device_memory(device_id, address, out);
        }
        let rec = self.lookup_allocation(device_id, address)?;
        if out.len() > rec.logical_bytes {
            return Err(LibTpuError::TransferFailed {
                direction: "D2H_WebGPU",
                reason: format!(
                    "D2H destination ({} B) exceeds allocated buffer ({} B)",
                    out.len(),
                    rec.logical_bytes
                ),
            });
        }
        let bytes = self.port.read_buffer_blocking(rec.handle, 0, out.len())?;
        out.copy_from_slice(&bytes);
        Ok(())
    }

    fn copy_device_to_device(
        &self,
        src_device: DeviceId,
        src_addr: DeviceAddress,
        dst_device: DeviceId,
        dst_addr: DeviceAddress,
        size: ByteSize,
    ) -> LibTpuResult<()> {
        if self.dispatch_mode == WgslDispatchMode::WasmSimd128CpuFallback {
            return self
                .cpu_fallback_hal
                .copy_device_to_device(src_device, src_addr, dst_device, dst_addr, size);
        }
        let src_rec = self.lookup_allocation(src_device, src_addr)?;
        let dst_rec = self.lookup_allocation(dst_device, dst_addr)?;
        if size.0 > src_rec.logical_bytes || size.0 > dst_rec.logical_bytes {
            return Err(LibTpuError::TransferFailed {
                direction: "D2D_WebGPU",
                reason: String::from("copy_device_to_device exceeds buffer bounds"),
            });
        }
        self.port
            .copy_buffer_to_buffer(src_rec.handle, 0, dst_rec.handle, 0, size.0 as u64)
    }

    fn execute_program(
        &self,
        device_id: DeviceId,
        program: &CompiledProgram,
        inputs: &[DeviceAddress],
        outputs: &[DeviceAddress],
    ) -> LibTpuResult<()> {
        if self.dispatch_mode == WgslDispatchMode::WasmSimd128CpuFallback {
            return self
                .cpu_fallback_hal
                .execute_program(device_id, program, inputs, outputs);
        }
        let (batch, stage_names, raw_vm_handles) = self.prepare_program_command_batch(
            device_id,
            Arc::new(program.clone()),
            inputs,
            outputs,
        )?;
        let metrics = self.port.submit_command_batch(&batch)?;
        let mut trace_recs = Vec::new();
        if let Some((status_h, trace_h, hbm_h, out_slices, out_handles, temp_handles)) =
            raw_vm_handles
        {
            let _temp_guard = TempBufferDestroyGuard {
                port: self.port.as_ref(),
                handles: temp_handles,
            };
            let status_bytes =
                self.port
                    .read_buffer_blocking(status_h, 0, WGSL_VLIW_VM_STATUS_WORDS * 4)?;
            let mut status_words = [0_u32; WGSL_VLIW_VM_STATUS_WORDS];
            for (dst, ch) in status_words.iter_mut().zip(status_bytes.chunks_exact(4)) {
                let mut b4 = [0_u8; 4];
                b4.copy_from_slice(ch);
                *dst = u32::from_le_bytes(b4);
            }
            let (isa_code, _, _, _) = generation_vliw_codec_params(self.topology.generation);
            let s = check_wgsl_vliw_vm_status(isa_code, device_id.0, &status_words)?;
            if s.trace_records_emitted > 0 {
                let ring_len = (usize::try_from(s.trace_records_emitted)
                    .unwrap_or(0)
                    .min(1024))
                    * 32;
                let ring_b = self.port.read_buffer_blocking(trace_h, 0, ring_len)?;
                trace_recs = decode_wgsl_trace_ring_records(&ring_b, s.trace_records_emitted);
            }
            for (&(off, len), &dst_h) in out_slices.iter().zip(out_handles.iter()) {
                let _ = self
                    .port
                    .copy_buffer_to_buffer(hbm_h, off, dst_h, 0, len as u64);
            }
        }
        let xspace = harvest_wgpu_execution_to_xspace(
            &self.runtime_state,
            device_id,
            &program.name,
            &stage_names,
            &metrics,
            &trace_recs,
        );
        *self.last_xspace.lock() = Some(xspace);
        Ok(())
    }

    fn execute_program_with_cached_outputs(
        &self,
        device_id: DeviceId,
        program: &CompiledProgram,
        inputs: &[DeviceAddress],
        outputs: &[DeviceAddress],
        max_cached_bytes: usize,
    ) -> LibTpuResult<Option<CachedProgramOutputs>> {
        self.execute_program(device_id, program, inputs, outputs)?;
        if max_cached_bytes == 0 {
            return Ok(None);
        }
        let mut cached = CachedProgramOutputs::with_capacity(outputs.len());
        let mut any = false;
        for &out_addr in outputs {
            let rec = self.lookup_allocation(device_id, out_addr)?;
            if rec.logical_bytes <= max_cached_bytes {
                let bytes = self
                    .port
                    .read_buffer_blocking(rec.handle, 0, rec.logical_bytes)?;
                cached.push(Some(bytes));
                any = true;
            } else {
                cached.push(None);
            }
        }
        Ok(any.then_some(cached))
    }

    fn memory_stats(&self, device_id: DeviceId) -> LibTpuResult<DeviceMemoryStats> {
        if self.dispatch_mode == WgslDispatchMode::WasmSimd128CpuFallback {
            return self.cpu_fallback_hal.memory_stats(device_id);
        }
        let (in_use, peak, limit, largest, num_allocs) = {
            let guard = self.devices.lock();
            let dev = guard.get(&device_id).ok_or(LibTpuError::DeviceNotFound {
                device_id: device_id.0,
            })?;
            let stats_tuple = (
                i64::try_from(dev.bytes_in_use).unwrap_or(0),
                i64::try_from(dev.peak_bytes_in_use).unwrap_or(0),
                i64::try_from(dev.capacity_bytes).unwrap_or(0),
                i64::try_from(dev.largest_alloc_bytes).unwrap_or(0),
                dev.num_allocs,
            );
            drop(guard);
            stats_tuple
        };
        let free = limit.saturating_sub(in_use);
        Ok(DeviceMemoryStats {
            bytes_in_use: in_use,
            peak_bytes_in_use: peak,
            num_allocs,
            largest_alloc_size: largest,
            bytes_limit: limit,
            bytes_reserved: in_use,
            peak_bytes_reserved: peak,
            bytes_reservable_limit: limit,
            largest_free_block_bytes: free,
            pool_bytes: in_use,
            peak_pool_bytes: peak,
        })
    }

    fn clear_memory_stats(&self, device_id: DeviceId) -> LibTpuResult<()> {
        if self.dispatch_mode == WgslDispatchMode::WasmSimd128CpuFallback {
            return self.cpu_fallback_hal.clear_memory_stats(device_id);
        }
        let mut guard = self.devices.lock();
        let dev = guard
            .get_mut(&device_id)
            .ok_or(LibTpuError::DeviceNotFound {
                device_id: device_id.0,
            })?;
        dev.peak_bytes_in_use = dev.bytes_in_use;
        dev.largest_alloc_bytes = 0;
        drop(guard);
        Ok(())
    }

    fn poison_device(&self, device_id: DeviceId, reason: String) -> LibTpuResult<()> {
        if self.dispatch_mode == WgslDispatchMode::WasmSimd128CpuFallback {
            return self.cpu_fallback_hal.poison_device(device_id, reason);
        }
        let mut guard = self.devices.lock();
        let dev = guard
            .get_mut(&device_id)
            .ok_or(LibTpuError::DeviceNotFound {
                device_id: device_id.0,
            })?;
        dev.poison_reason = Some(reason);
        drop(guard);
        Ok(())
    }

    fn release_hardware_resources(&self) {
        let mut handles_to_free = Vec::new();
        {
            let mut guard = self.devices.lock();
            for dev in guard.values_mut() {
                for (_, rec) in std::mem::take(&mut dev.allocations) {
                    handles_to_free.push(rec.handle);
                }
                for (_, list) in std::mem::take(&mut dev.recycled_buckets) {
                    handles_to_free.extend(list);
                }
                dev.bytes_in_use = 0;
            }
        }
        for h in handles_to_free {
            let _ = self.port.destroy_storage_buffer(h);
        }
        self.pipeline_cache.clear();
    }

    fn execution_backend_provenance(&self) -> ExecutionBackendProvenance {
        ExecutionBackendProvenance::WebGpuWgsl
    }

    fn pci_device_attachment(&self) -> libtpu_types::PciDeviceAttachmentKind {
        libtpu_types::PciDeviceAttachmentKind::OfflineUnattached
    }

    fn compute_execution_provenance(
        &self,
        _device_id: DeviceId,
    ) -> libtpu_types::ComputeExecutionProvenance {
        if self.dispatch_mode == WgslDispatchMode::WasmSimd128CpuFallback {
            libtpu_types::ComputeExecutionProvenance::HostCpuSimdRuntime
        } else {
            libtpu_types::ComputeExecutionProvenance::WgpuComputeShader
        }
    }

    fn execution_target_mode(&self) -> libtpu_core::config::TpuExecutionTargetMode {
        self.execution_target_mode
    }

    fn output_memoization_policy(&self) -> libtpu_types::OutputMemoizationPolicy {
        self.output_memoization_policy
    }
}
