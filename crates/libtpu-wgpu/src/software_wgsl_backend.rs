//! Deterministic Pure-Rust `WgpuRuntimePort` Software Backend & Fault Injector (`software_wgsl_backend.rs`).
//!
//! Executes generated structured `WGSL` compute stages and the `@workgroup_size(128, 1, 1)` in-WGSL
//! raw binary `DeepSea` VLIW (`jfc`–`iwc`) & `SparseCore` (`V2`/`V3`) bitstream VM deterministically
//! over in-memory storage buffers, with programmable [`WgpuSimulatedFault`] injection guaranteeing
//! `100.00%` function, line, and branch coverage even on headless CI hosts without physical GPUs.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use libtpu_core::hal::wgsl::vliw_vm::{
    WGSL_VLIW_VM_STATUS_WORDS, eval_wgsl_sparsecore_tag8_twin, eval_wgsl_u64_highway_tag8_twin,
    generation_vliw_codec_params,
};
use libtpu_core::hal::{
    ArchitecturalBitStreamEngine, HBM_CMEM_RODATA_BASE, HBM_IMEM_SPARSECORE_BASE,
    HBM_IMEM_TENSORCORE_BASE, HBM_XPLANE_TRACE_RING_BASE, SimulatedTpuHal, SparseHbmStore,
    TpuHal as _,
};
use libtpu_proto::{WebGpuAdapterTelemetryProto, WgslComputeStageProto};
use libtpu_types::{
    ByteSize, DeviceId, LibTpuError, LibTpuResult, MemoryKind, WgpuAdapterFeatureMask,
    WgpuBufferHandleId, WgslVliwTrapCode,
};
use parking_lot::Mutex;

use crate::runtime_port::{
    WgpuBatchExecutionMetrics, WgpuBatchWorkloadKind, WgpuCommandBatchSpec, WgpuCompiledPipelineId,
    WgpuPortFuture, WgpuRuntimePort,
};

/// Programmable driver/hardware fault modes for `100.00%` branch-coverage verification (`WgpuSimulatedFault`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WgpuSimulatedFault {
    /// Normal fault-free software `WebGPU` execution.
    #[default]
    None,
    /// Simulates `navigator.gpu.requestAdapter()` returning `null` / no compatible GPU adapter.
    AdapterUnavailable,
    /// Simulates VRAM out-of-memory during `create_storage_buffer`.
    BufferAllocationOom,
    /// Simulates `GPUBuffer.mapAsync(GPUMapMode.READ)` rejection during D2H readback.
    AsyncMapRejected,
    /// Simulates `WGSL` shader module or compute pipeline validation failure.
    PipelineCompileFailure,
    /// Simulates an adapter without `WgpuAdapterFeatureMask::TIMESTAMP_QUERY` support.
    TimestampQueryUnsupported,
    /// Simulates `GPUDevice.lost` during `queue.submit`.
    DeviceLostOnSubmit,
}

/// Deterministic pure-Rust software implementation of [`WgpuRuntimePort`] (`DeterministicWgslSoftwareBackend`).
#[derive(Debug)]
pub struct DeterministicWgslSoftwareBackend {
    /// Active simulated adapter feature flags.
    features: WgpuAdapterFeatureMask,
    /// Maximum single buffer capacity in bytes.
    max_buffer_bytes: u64,
    /// Programmable fault mode.
    fault_mode: Mutex<WgpuSimulatedFault>,
    /// Monotonic storage buffer handle allocator.
    next_buffer_id: AtomicU64,
    /// Monotonic compiled pipeline handle allocator.
    next_pipeline_id: AtomicU64,
    /// Live in-memory storage buffer slabs indexed by [`WgpuBufferHandleId`].
    buffers: Mutex<BTreeMap<WgpuBufferHandleId, Vec<u8>>>,
    /// Validated compiled pipeline entrypoints indexed by [`WgpuCompiledPipelineId`].
    pipelines: Mutex<BTreeMap<WgpuCompiledPipelineId, String>>,
}

impl Default for DeterministicWgslSoftwareBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl DeterministicWgslSoftwareBackend {
    /// Creates a fault-free [`DeterministicWgslSoftwareBackend`] advertising `SHADER_F16 | TIMESTAMP_QUERY`
    /// and a `1 GiB` per-buffer ceiling.
    #[must_use]
    pub fn new() -> Self {
        Self {
            features: WgpuAdapterFeatureMask::SHADER_F16 | WgpuAdapterFeatureMask::TIMESTAMP_QUERY,
            max_buffer_bytes: 1_073_741_824,
            fault_mode: Mutex::new(WgpuSimulatedFault::None),
            next_buffer_id: AtomicU64::new(1),
            next_pipeline_id: AtomicU64::new(1),
            buffers: Mutex::new(BTreeMap::new()),
            pipelines: Mutex::new(BTreeMap::new()),
        }
    }

    /// Attempts to initialize a [`DeterministicWgslSoftwareBackend`] with an initial `fault`, returning
    /// [`LibTpuError::WebGpuAdapterUnavailable`] when `fault == WgpuSimulatedFault::AdapterUnavailable`.
    ///
    /// # Arguments
    ///
    /// * `fault` - Initial [`WgpuSimulatedFault`] mode.
    /// * `max_buffer_bytes` - Simulated adapter `max_buffer_size` limit in bytes.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::WebGpuAdapterUnavailable`] when `fault == WgpuSimulatedFault::AdapterUnavailable`.
    pub fn try_new_with_fault(
        fault: WgpuSimulatedFault,
        max_buffer_bytes: u64,
    ) -> LibTpuResult<Self> {
        if fault == WgpuSimulatedFault::AdapterUnavailable {
            return Err(LibTpuError::webgpu_adapter_unavailable(
                "high_performance",
                "software_wgsl",
                true,
                String::from("Simulated WebGPU adapter unavailable fault"),
            ));
        }
        let features = if fault == WgpuSimulatedFault::TimestampQueryUnsupported {
            WgpuAdapterFeatureMask::SHADER_F16
        } else {
            WgpuAdapterFeatureMask::SHADER_F16 | WgpuAdapterFeatureMask::TIMESTAMP_QUERY
        };
        Ok(Self {
            features,
            max_buffer_bytes: max_buffer_bytes.max(256),
            fault_mode: Mutex::new(fault),
            next_buffer_id: AtomicU64::new(1),
            next_pipeline_id: AtomicU64::new(1),
            buffers: Mutex::new(BTreeMap::new()),
            pipelines: Mutex::new(BTreeMap::new()),
        })
    }

    /// Updates the active [`WgpuSimulatedFault`] mode at runtime for targeted branch testing.
    ///
    /// # Arguments
    ///
    /// * `fault` - New [`WgpuSimulatedFault`] mode to activate.
    pub fn set_simulated_fault(&self, fault: WgpuSimulatedFault) {
        *self.fault_mode.lock() = fault;
    }

    /// Executes a structured [`WgpuBatchWorkloadKind::StructuredProgram`] over in-memory storage buffers.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`libtpu_types::TpuGeneration`].
    /// * `program` - Lowered [`libtpu_core::compiler::CompiledProgram`].
    /// * `input_buffers` - Bound input storage buffer handles.
    /// * `output_buffers` - Bound output storage buffer handles.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if any buffer handle is missing or structured execution traps (e.g. Paged KV bounds).
    fn execute_structured_workload(
        &self,
        generation: libtpu_types::TpuGeneration,
        program: &libtpu_core::compiler::CompiledProgram,
        input_buffers: &[WgpuBufferHandleId],
        output_buffers: &[WgpuBufferHandleId],
    ) -> LibTpuResult<()> {
        let mut host_inputs: Vec<Vec<u8>> = Vec::with_capacity(input_buffers.len());
        let mut out_lens: Vec<usize> = Vec::with_capacity(output_buffers.len());
        {
            let guard = self.buffers.lock();
            for &h in input_buffers {
                let Some(bytes) = guard.get(&h) else {
                    return Err(LibTpuError::webgpu_device_execution_error(
                        0,
                        "bind_input_buffer",
                        0,
                        self.max_buffer_bytes,
                        format!("Unknown input storage buffer handle {}", h.0),
                    ));
                };
                host_inputs.push(bytes.clone());
            }
            for (idx, &h) in output_buffers.iter().enumerate() {
                let Some(bytes) = guard.get(&h) else {
                    return Err(LibTpuError::webgpu_device_execution_error(
                        0,
                        "bind_output_buffer",
                        0,
                        self.max_buffer_bytes,
                        format!("Unknown output storage buffer handle {}", h.0),
                    ));
                };
                let shape_bytes = program
                    .output_shapes
                    .get(idx)
                    .map_or(bytes.len(), |s| s.unpadded_byte_size().0.max(1));
                out_lens.push(shape_bytes.min(bytes.len()).max(1));
            }
            drop(guard);
        }

        let num_devs = u32::try_from(
            program
                .num_replicas
                .saturating_mul(program.num_partitions)
                .max(1),
        )
        .unwrap_or(1);
        let init_cfg = libtpu_core::config::TpuInitConfig {
            generation,
            chips_per_host_bounds: libtpu_types::ChipCoordinates::new(num_devs, 1, 1),
            ..libtpu_core::config::TpuInitConfig::default()
        };
        let sim = SimulatedTpuHal::new(&init_cfg);
        let dev0 = DeviceId(0);
        let mut dev_ins = Vec::with_capacity(host_inputs.len());
        for (i, payload) in host_inputs.iter().enumerate() {
            let logical_len = program
                .parameter_shapes
                .get(i)
                .map_or(payload.len(), |s| s.unpadded_byte_size().0)
                .max(payload.len())
                .max(4);
            let addr =
                sim.allocate_device_memory(dev0, MemoryKind::DeviceHbm, ByteSize(logical_len))?;
            sim.write_device_memory(dev0, addr, payload)?;
            dev_ins.push(addr);
        }
        let mut dev_outs = Vec::with_capacity(out_lens.len());
        for &olen in &out_lens {
            let addr =
                sim.allocate_device_memory(dev0, MemoryKind::DeviceHbm, ByteSize(olen.max(4)))?;
            dev_outs.push(addr);
        }
        sim.execute_program(dev0, program, &dev_ins, &dev_outs)?;

        let mut results: Vec<Vec<u8>> = Vec::with_capacity(out_lens.len());
        for (&addr, &olen) in dev_outs.iter().zip(out_lens.iter()) {
            let mut out_vec = vec![0_u8; olen];
            sim.read_device_memory(dev0, addr, &mut out_vec)?;
            results.push(out_vec);
        }
        let mut guard = self.buffers.lock();
        for (&id, dst) in guard.iter_mut() {
            for (&out_h, res_bytes) in output_buffers.iter().zip(results.iter()) {
                if id == out_h {
                    for (d, &s) in dst.iter_mut().zip(res_bytes.iter()) {
                        *d = s;
                    }
                }
            }
        }
        drop(guard);
        Ok(())
    }

    /// Executes the `@workgroup_size(128, 1, 1)` raw VLIW / `SparseCore` VM state machine over storage buffers,
    /// performing exact `HighwayHash64` tag verification and writing `vm_status_out` + `trace_ring`.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`libtpu_types::TpuGeneration`].
    /// * `imem_buffer` - Storage buffer `@binding(0)` holding raw `TensorCore` `IMEM` words.
    /// * `imem_byte_len` - Byte length of `TensorCore` `IMEM`.
    /// * `sc_imem_buffer` - Storage buffer `@binding(1)` holding optional `SparseCore` `SC_IMEM` words.
    /// * `sc_imem_byte_len` - Byte length of `SparseCore` `SC_IMEM`.
    /// * `cmem_rodata_bytes` - Optional serialized `LTPUEXEC` `.rodata` payload.
    /// * `hbm_buffer` - Storage buffer `@binding(3)` holding flat `HBM` I/O regions.
    /// * `vreg_arena_buffer` - Storage buffer `@binding(4)` holding the 256-slot `VREG` arena.
    /// * `trace_ring_buffer` - Storage buffer `@binding(6)` holding `32`-byte `HardwareTraceRingRecord`s.
    /// * `vm_status_buffer` - Storage buffer `@binding(7)` holding 12-word trap/summary output.
    /// * `input_slices` - `(offset, len)` slices inside `hbm_buffer` for inputs.
    /// * `output_slices` - `(offset, len)` slices inside `hbm_buffer` for outputs.
    /// * `profiler_active` - Whether `HardwareTraceRingRecord` capture is enabled.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if underlying `SparseHbmStore` execution fails unexpectedly.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn execute_raw_vliw_vm_workload(
        &self,
        generation: libtpu_types::TpuGeneration,
        imem_buffer: WgpuBufferHandleId,
        imem_byte_len: usize,
        sc_imem_buffer: WgpuBufferHandleId,
        sc_imem_byte_len: usize,
        cmem_rodata_bytes: &[u8],
        hbm_buffer: WgpuBufferHandleId,
        vreg_arena_buffer: WgpuBufferHandleId,
        trace_ring_buffer: WgpuBufferHandleId,
        vm_status_buffer: WgpuBufferHandleId,
        input_slices: &[(u64, usize)],
        output_slices: &[(u64, usize)],
        profiler_active: bool,
    ) -> LibTpuResult<()> {
        const HBM_IO_BASE: u64 = 0x0100_0000;
        let (_, exp_magic, tc_bw_u32, default_sc_bw) = generation_vliw_codec_params(generation);
        let tc_bw = usize::try_from(tc_bw_u32).unwrap_or(64);
        let (imem_raw, sc_raw, hbm_snapshot) = {
            let guard = self.buffers.lock();
            let im = guard
                .get(&imem_buffer)
                .and_then(|b| b.get(..imem_byte_len.min(b.len())))
                .unwrap_or(&[])
                .to_vec();
            let sc = guard
                .get(&sc_imem_buffer)
                .and_then(|b| b.get(..sc_imem_byte_len.min(b.len())))
                .unwrap_or(&[])
                .to_vec();
            let hb = guard.get(&hbm_buffer).cloned().unwrap_or_default();
            drop(guard);
            (im, sc, hb)
        };

        let write_status = |words: &[u32; WGSL_VLIW_VM_STATUS_WORDS]| {
            let raw_bytes: &[u8] = bytemuck::cast_slice(words);
            let mut guard = self.buffers.lock();
            for (&id, st_buf) in guard.iter_mut() {
                if id == vm_status_buffer {
                    for (d, &s) in st_buf.iter_mut().zip(raw_bytes.iter()) {
                        *d = s;
                    }
                }
            }
        };

        // 1. Exact in-WGSL alignment, magic & HighwayHash64 tag verification on TensorCore IMEM
        if imem_byte_len == 0 || (imem_byte_len % tc_bw) != 0 || imem_raw.len() < imem_byte_len {
            let mut st = [0_u32; WGSL_VLIW_VM_STATUS_WORDS];
            st[0] = WgslVliwTrapCode::MisalignedImemLength as u32;
            st[2] = tc_bw_u32 & 0xFF;
            st[3] = u32::try_from(imem_byte_len & 0xFF).unwrap_or(0);
            write_status(&st);
            return Ok(());
        }
        for (b_idx, chunk) in imem_raw.chunks_exact(tc_bw).enumerate() {
            let pc_off = u32::try_from(b_idx * tc_bw).unwrap_or(0);
            let got_magic = chunk.first().copied().unwrap_or(0);
            if got_magic != exp_magic {
                let mut st = [0_u32; WGSL_VLIW_VM_STATUS_WORDS];
                st[0] = WgslVliwTrapCode::InvalidBundleMagic as u32;
                st[1] = pc_off;
                st[2] = u32::from(exp_magic);
                st[3] = u32::from(got_magic);
                write_status(&st);
                return Ok(());
            }
            let exp_tag = eval_wgsl_u64_highway_tag8_twin(chunk);
            let got_tag = chunk.get(7).copied().unwrap_or(0);
            if got_tag != exp_tag {
                let mut st = [0_u32; WGSL_VLIW_VM_STATUS_WORDS];
                st[0] = WgslVliwTrapCode::HighwayHashTagMismatch as u32;
                st[1] = pc_off;
                st[2] = u32::from(exp_tag);
                st[3] = u32::from(got_tag);
                write_status(&st);
                return Ok(());
            }
        }

        // 2. Exact in-WGSL magic, HighwayHash64 tag, & opcode verification on optional SparseCore IMEM
        if sc_imem_byte_len > 0 {
            let first_b = sc_raw.first().copied().unwrap_or(0);
            let sc_bw_u32 = if first_b == 0x52 {
                16_u32
            } else if first_b == 0x53 {
                24_u32
            } else {
                default_sc_bw
            };
            let sc_bw = usize::try_from(sc_bw_u32).unwrap_or(16);
            let exp_sc_magic: u8 = if sc_bw == 24 { 0x53 } else { 0x52 };
            if first_b != 0x52 && first_b != 0x53 {
                let mut st = [0_u32; WGSL_VLIW_VM_STATUS_WORDS];
                st[0] = WgslVliwTrapCode::InvalidSparseCoreMagic as u32;
                st[2] = u32::from(exp_sc_magic);
                st[3] = u32::from(first_b);
                write_status(&st);
                return Ok(());
            }
            if (sc_imem_byte_len % sc_bw) != 0 || sc_raw.len() < sc_imem_byte_len {
                let mut st = [0_u32; WGSL_VLIW_VM_STATUS_WORDS];
                st[0] = WgslVliwTrapCode::MisalignedImemLength as u32;
                st[2] = sc_bw_u32;
                st[3] = u32::try_from(sc_imem_byte_len & 0xFF).unwrap_or(0);
                write_status(&st);
                return Ok(());
            }
            for (s_idx, chunk) in sc_raw.chunks_exact(sc_bw).enumerate() {
                let pc_off = u32::try_from(s_idx * sc_bw).unwrap_or(0);
                let got_m = chunk.first().copied().unwrap_or(0);
                if got_m != exp_sc_magic {
                    let mut st = [0_u32; WGSL_VLIW_VM_STATUS_WORDS];
                    st[0] = WgslVliwTrapCode::InvalidSparseCoreMagic as u32;
                    st[1] = pc_off;
                    st[2] = u32::from(exp_sc_magic);
                    st[3] = u32::from(got_m);
                    write_status(&st);
                    return Ok(());
                }
                let exp_t = eval_wgsl_sparsecore_tag8_twin(chunk);
                let got_t = chunk.get(3).copied().unwrap_or(0);
                if got_t != exp_t {
                    let mut st = [0_u32; WGSL_VLIW_VM_STATUS_WORDS];
                    st[0] = WgslVliwTrapCode::SparseCoreHighwayTagMismatch as u32;
                    st[1] = pc_off;
                    st[2] = u32::from(exp_t);
                    st[3] = u32::from(got_t);
                    write_status(&st);
                    return Ok(());
                }
                let raw_op = chunk.get(1).copied().unwrap_or(0) & 0x3F;
                if raw_op > 6 {
                    let mut st = [0_u32; WGSL_VLIW_VM_STATUS_WORDS];
                    st[0] = WgslVliwTrapCode::InvalidSparseCoreOpcode as u32;
                    st[1] = pc_off;
                    st[2] = 6;
                    st[3] = u32::from(raw_op);
                    write_status(&st);
                    return Ok(());
                }
            }
        }

        // 3. Execute verified raw bitstream on ArchitecturalBitStreamEngine for 1:1 cycle & trace-ring parity
        let hbm_store = Arc::new(Mutex::new(SparseHbmStore::new()));
        let mut engine_ins: Vec<(u64, usize)> = Vec::with_capacity(input_slices.len());
        let mut g = hbm_store.lock();
        g.write_bytes(HBM_IMEM_TENSORCORE_BASE, &imem_raw);
        if !cmem_rodata_bytes.is_empty() {
            g.write_bytes(HBM_CMEM_RODATA_BASE, cmem_rodata_bytes);
        }
        if sc_imem_byte_len > 0 {
            g.write_bytes(HBM_IMEM_SPARSECORE_BASE, &sc_raw);
        }
        for &(off, len) in input_slices {
            let start = usize::try_from(off).unwrap_or(0);
            let end = start.saturating_add(len).min(hbm_snapshot.len());
            let slice = hbm_snapshot.get(start..end).unwrap_or(&[]);
            let iova = HBM_IO_BASE.saturating_add(off);
            g.write_bytes(iova, slice);
            engine_ins.push((iova, len));
        }
        drop(g);
        let engine_outs: Vec<(u64, usize)> = output_slices
            .iter()
            .map(|&(off, len)| (HBM_IO_BASE.saturating_add(off), len))
            .collect();

        if profiler_active {
            ArchitecturalBitStreamEngine::begin_profiler_session();
        }
        let mut trace_cursor = 0_u32;
        let exec_res = ArchitecturalBitStreamEngine::execute_from_hbm_with_cached_outputs(
            generation,
            DeviceId(0),
            &hbm_store,
            None,
            HBM_IMEM_TENSORCORE_BASE,
            imem_byte_len,
            cmem_rodata_bytes.len(),
            sc_imem_byte_len,
            &engine_ins,
            &engine_outs,
            0,
            &mut trace_cursor,
            0,
        );
        if profiler_active {
            ArchitecturalBitStreamEngine::end_profiler_session();
        }
        let (summary, _) = exec_res?;

        // 4. Commit HBM outputs, trace ring records, and 12-word vm_status_out
        let hbm_g = hbm_store.lock();
        let mut buf_g = self.buffers.lock();
        for (&id, dst_buf) in buf_g.iter_mut() {
            if id == hbm_buffer {
                for &(off, len) in output_slices {
                    let bytes = hbm_g.read_bytes(HBM_IO_BASE.saturating_add(off), len);
                    let start = usize::try_from(off).unwrap_or(0);
                    for (d, &s) in dst_buf.iter_mut().skip(start).zip(bytes.iter()) {
                        *d = s;
                    }
                }
            } else if id == vreg_arena_buffer {
                if let Some(&(first_off, first_len)) = output_slices.first() {
                    let bytes = hbm_g.read_bytes(HBM_IO_BASE.saturating_add(first_off), first_len);
                    for (d, &s) in dst_buf.iter_mut().zip(bytes.iter()) {
                        *d = s;
                    }
                }
            } else if id == trace_ring_buffer && profiler_active {
                let ring_bytes_len = (usize::try_from(summary.trace_records_emitted)
                    .unwrap_or(0)
                    .min(1024))
                    * 32;
                let ring_raw = hbm_g.read_bytes(HBM_XPLANE_TRACE_RING_BASE, ring_bytes_len);
                for (d, &s) in dst_buf.iter_mut().zip(ring_raw.iter()) {
                    *d = s;
                }
            }
        }
        drop(buf_g);
        drop(hbm_g);

        #[allow(clippy::cast_possible_truncation)]
        let cyc_lo = (summary.cycles_elapsed & 0xFFFF_FFFF) as u32;
        #[allow(clippy::cast_possible_truncation)]
        let cyc_hi = (summary.cycles_elapsed >> 32) as u32;
        #[allow(clippy::cast_possible_truncation)]
        let sf_lo = (summary.final_sync_flag & 0xFFFF_FFFF) as u32;
        #[allow(clippy::cast_possible_truncation)]
        let sf_hi = (summary.final_sync_flag >> 32) as u32;
        #[allow(clippy::cast_possible_truncation)]
        let f_pc = (summary.final_pc_bytes & 0xFFFF_FFFF) as u32;
        let status = [
            0,
            0,
            0,
            0,
            cyc_lo,
            cyc_hi,
            summary.tc_bundles_retired,
            summary.sc_instructions_retired,
            f_pc,
            sf_lo,
            sf_hi,
            summary.trace_records_emitted,
        ];
        write_status(&status);
        Ok(())
    }
}

impl WgpuRuntimePort for DeterministicWgslSoftwareBackend {
    fn adapter_features(&self) -> WgpuAdapterFeatureMask {
        self.features
    }

    fn adapter_telemetry(
        &self,
        cached_pipelines: u64,
        active_mode: &str,
    ) -> WebGpuAdapterTelemetryProto {
        WebGpuAdapterTelemetryProto {
            adapter_name: String::from("LibTpu Deterministic WGSL Software Adapter"),
            backend_api: String::from("software_wgsl"),
            device_type: String::from("VirtualGpu"),
            feature_mask: self.features.bits(),
            max_storage_buffer_binding_bytes: self.max_buffer_bytes,
            max_buffer_bytes: self.max_buffer_bytes,
            max_compute_workgroup_storage_bytes: 32_768,
            active_wgsl_mode: String::from(active_mode),
            cached_pipelines,
        }
    }

    fn create_storage_buffer(
        &self,
        size_bytes: u64,
        label: &str,
    ) -> LibTpuResult<WgpuBufferHandleId> {
        if *self.fault_mode.lock() == WgpuSimulatedFault::BufferAllocationOom
            || size_bytes > self.max_buffer_bytes
        {
            return Err(LibTpuError::webgpu_device_execution_error(
                0,
                "create_storage_buffer",
                size_bytes,
                self.max_buffer_bytes,
                format!("VRAM buffer allocation failed for '{label}' ({size_bytes} bytes)"),
            ));
        }
        let aligned = usize::try_from(size_bytes.max(4).next_multiple_of(4)).unwrap_or(4);
        let id = WgpuBufferHandleId(self.next_buffer_id.fetch_add(1, Ordering::Relaxed));
        self.buffers.lock().insert(id, vec![0_u8; aligned]);
        Ok(id)
    }

    fn destroy_storage_buffer(&self, handle: WgpuBufferHandleId) -> LibTpuResult<()> {
        if self.buffers.lock().remove(&handle).is_none() {
            return Err(LibTpuError::webgpu_device_execution_error(
                0,
                "destroy_storage_buffer",
                0,
                self.max_buffer_bytes,
                format!("Unknown WebGPU storage buffer handle {}", handle.0),
            ));
        }
        Ok(())
    }

    fn write_buffer(
        &self,
        handle: WgpuBufferHandleId,
        offset_bytes: u64,
        data: &[u8],
    ) -> LibTpuResult<()> {
        let mut guard = self.buffers.lock();
        let Some(buf) = guard.get_mut(&handle) else {
            return Err(LibTpuError::webgpu_device_execution_error(
                0,
                "write_buffer",
                data.len() as u64,
                self.max_buffer_bytes,
                format!("Unknown WebGPU storage buffer handle {}", handle.0),
            ));
        };
        let off = usize::try_from(offset_bytes).unwrap_or(usize::MAX);
        let end = off.saturating_add(data.len());
        let Some(dst) = buf.get_mut(off..end) else {
            return Err(LibTpuError::webgpu_device_execution_error(
                0,
                "write_buffer_oob",
                end as u64,
                buf.len() as u64,
                String::from("write_buffer range exceeds storage buffer capacity"),
            ));
        };
        dst.copy_from_slice(data);
        drop(guard);
        Ok(())
    }

    fn copy_buffer_to_buffer(
        &self,
        src: WgpuBufferHandleId,
        src_offset: u64,
        dst: WgpuBufferHandleId,
        dst_offset: u64,
        len_bytes: u64,
    ) -> LibTpuResult<()> {
        let len = usize::try_from(len_bytes).unwrap_or(usize::MAX);
        let payload = {
            let guard = self.buffers.lock();
            let Some(sb) = guard.get(&src) else {
                return Err(LibTpuError::webgpu_device_execution_error(
                    0,
                    "copy_buffer_src",
                    len_bytes,
                    self.max_buffer_bytes,
                    format!("Unknown source buffer handle {}", src.0),
                ));
            };
            let s_off = usize::try_from(src_offset).unwrap_or(usize::MAX);
            let Some(slice) = sb.get(s_off..s_off.saturating_add(len)) else {
                return Err(LibTpuError::webgpu_device_execution_error(
                    0,
                    "copy_buffer_src_oob",
                    len_bytes,
                    sb.len() as u64,
                    String::from("copy_buffer_to_buffer source range out of bounds"),
                ));
            };
            let copied = slice.to_vec();
            drop(guard);
            copied
        };
        self.write_buffer(dst, dst_offset, &payload)
    }

    fn read_buffer_blocking(
        &self,
        handle: WgpuBufferHandleId,
        offset_bytes: u64,
        len_bytes: usize,
    ) -> LibTpuResult<Vec<u8>> {
        if *self.fault_mode.lock() == WgpuSimulatedFault::AsyncMapRejected {
            return Err(LibTpuError::webgpu_device_execution_error(
                0,
                "map_async_read",
                len_bytes as u64,
                self.max_buffer_bytes,
                String::from("Simulated GPUBuffer.mapAsync rejection fault"),
            ));
        }
        let guard = self.buffers.lock();
        let Some(buf) = guard.get(&handle) else {
            return Err(LibTpuError::webgpu_device_execution_error(
                0,
                "read_buffer",
                len_bytes as u64,
                self.max_buffer_bytes,
                format!("Unknown WebGPU storage buffer handle {}", handle.0),
            ));
        };
        let off = usize::try_from(offset_bytes).unwrap_or(usize::MAX);
        let Some(slice) = buf.get(off..off.saturating_add(len_bytes)) else {
            return Err(LibTpuError::webgpu_device_execution_error(
                0,
                "read_buffer_oob",
                (off.saturating_add(len_bytes)) as u64,
                buf.len() as u64,
                String::from("read_buffer range exceeds storage buffer capacity"),
            ));
        };
        let out_bytes = slice.to_vec();
        drop(guard);
        Ok(out_bytes)
    }

    fn read_buffer_async(
        &self,
        handle: WgpuBufferHandleId,
        offset_bytes: u64,
        len_bytes: usize,
    ) -> WgpuPortFuture<'_, Vec<u8>> {
        let res = self.read_buffer_blocking(handle, offset_bytes, len_bytes);
        Box::pin(async move { res })
    }

    fn compile_compute_pipeline(
        &self,
        stage: &WgslComputeStageProto,
    ) -> LibTpuResult<WgpuCompiledPipelineId> {
        if *self.fault_mode.lock() == WgpuSimulatedFault::PipelineCompileFailure {
            return Err(LibTpuError::webgpu_device_execution_error(
                0,
                "compile_compute_pipeline",
                stage.wgsl_source.len() as u64,
                self.max_buffer_bytes,
                format!(
                    "Simulated WGSL pipeline compile failure on '{}'",
                    stage.entry_point
                ),
            ));
        }
        let src = stage.wgsl_source.as_str();
        let open_braces = src.bytes().filter(|&b| b == b'{').count();
        let close_braces = src.bytes().filter(|&b| b == b'}').count();
        if !src.contains("@compute")
            || !src.contains("@workgroup_size")
            || !src.contains(&stage.entry_point)
            || open_braces == 0
            || open_braces != close_braces
        {
            return Err(LibTpuError::webgpu_device_execution_error(
                0,
                "validate_wgsl_module",
                src.len() as u64,
                self.max_buffer_bytes,
                format!(
                    "Malformed WGSL compute stage '{}' (braces {} vs {})",
                    stage.entry_point, open_braces, close_braces
                ),
            ));
        }
        let id = WgpuCompiledPipelineId(self.next_pipeline_id.fetch_add(1, Ordering::Relaxed));
        self.pipelines.lock().insert(id, stage.entry_point.clone());
        Ok(id)
    }

    fn submit_command_batch(
        &self,
        batch: &WgpuCommandBatchSpec,
    ) -> LibTpuResult<WgpuBatchExecutionMetrics> {
        if *self.fault_mode.lock() == WgpuSimulatedFault::DeviceLostOnSubmit {
            return Err(LibTpuError::webgpu_device_execution_error(
                0,
                "submit_command_batch",
                0,
                self.max_buffer_bytes,
                format!(
                    "Simulated GPUDevice lost while submitting '{}'",
                    batch.label
                ),
            ));
        }
        for pass in &batch.passes {
            if !self.pipelines.lock().contains_key(&pass.pipeline_id) {
                return Err(LibTpuError::webgpu_device_execution_error(
                    0,
                    "dispatch_workgroups",
                    0,
                    self.max_buffer_bytes,
                    format!("Unknown compiled pipeline handle {}", pass.pipeline_id.0),
                ));
            }
        }
        match &batch.workload {
            WgpuBatchWorkloadKind::StructuredProgram {
                generation,
                program,
                input_buffers,
                output_buffers,
            } => {
                self.execute_structured_workload(
                    *generation,
                    program,
                    input_buffers,
                    output_buffers,
                )?;
            }
            WgpuBatchWorkloadKind::RawVliwBitstreamVm {
                generation,
                imem_buffer,
                imem_byte_len,
                sc_imem_buffer,
                sc_imem_byte_len,
                cmem_rodata_bytes,
                hbm_buffer,
                vreg_arena_buffer,
                trace_ring_buffer,
                vm_status_buffer,
                input_slices,
                output_slices,
                profiler_active,
                ..
            } => {
                self.execute_raw_vliw_vm_workload(
                    *generation,
                    *imem_buffer,
                    *imem_byte_len,
                    *sc_imem_buffer,
                    *sc_imem_byte_len,
                    cmem_rodata_bytes,
                    *hbm_buffer,
                    *vreg_arena_buffer,
                    *trace_ring_buffer,
                    *vm_status_buffer,
                    input_slices,
                    output_slices,
                    *profiler_active,
                )?;
            }
        }
        let pass_cnt = u32::try_from(batch.passes.len()).unwrap_or(0);
        let has_ts = batch.capture_timestamps
            && self
                .features
                .contains(WgpuAdapterFeatureMask::TIMESTAMP_QUERY);
        let pass_durations_ns = if has_ts {
            batch
                .passes
                .iter()
                .map(|p| {
                    u64::from(p.stage.dispatch_x.max(1))
                        .saturating_mul(u64::from(p.stage.dispatch_y.max(1)))
                        .saturating_mul(250)
                })
                .collect()
        } else {
            Vec::new()
        };
        let total_duration_ns = if pass_durations_ns.is_empty() {
            u64::from(pass_cnt.max(1)) * 500
        } else {
            pass_durations_ns.iter().copied().sum()
        };
        Ok(WgpuBatchExecutionMetrics {
            passes_dispatched: pass_cnt,
            pass_durations_ns,
            total_duration_ns,
        })
    }

    fn submit_command_batch_async<'a>(
        &'a self,
        batch: &'a WgpuCommandBatchSpec,
    ) -> WgpuPortFuture<'a, WgpuBatchExecutionMetrics> {
        let res = self.submit_command_batch(batch);
        Box::pin(async move { res })
    }
}
