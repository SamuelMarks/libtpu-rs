//! `LibTpuWebClient`, `LibTpuWebExecutable`, & 29-Dtype `LibTpuWebBuffer` (`client.rs`).
//!
//! Exposes `libtpu-rs` to Browser JavaScript / TypeScript via `wasm-bindgen` while keeping every
//! compilation, 29-`ElementType` buffer transfer, structured `WGSL` dispatch, raw `jfc`–`iwc`
//! bitstream VM execution, and `XSpace` capture workflow directly testable on native hosts.

use std::sync::Arc;

use libtpu_core::compiler::isa::{
    DragonfishIsaCodec, GenerationIsaCodec as _, GhostfishIsaCodec, IronwoodIsaCodec,
    JellyfishIsaCodec, PufferfishIsaCodec, ViperfishIsaCodec,
};
use libtpu_core::compiler::{
    CompiledProgram, MLIR_BYTECODE_MAGIC, TpuInstructionBundleVliwExt as _, disassemble_llo_bundle,
};
use libtpu_core::config::TpuInitConfig;
use libtpu_core::hal::wgsl::{
    encode_compiled_program_imem_stream, lower_compiled_program_to_wgsl_bundle,
};
use libtpu_core::hal::{SimulatedTpuHal, TpuHal as _};
use libtpu_proto::{
    ProtoSchemaMessage as _, WebGpuAdapterTelemetryProto, WgslExecutableBundleProto,
    WgslVliwVmExecutionSummaryProto,
};
use libtpu_types::{
    ByteSize, ChipCoordinates, DeviceAddress, DeviceId, ElementType, LibTpuError, LibTpuResult,
    MemoryKind, TpuGeneration, WgpuAdapterFeatureMask, WgpuPowerPreferenceKind, WgslDispatchMode,
    register_wasm_monotonic_clock_fn,
};
use libtpu_wgpu::{RealWgpuBackend, WgpuRuntimePort, WgpuTpuHal};
use parking_lot::Mutex;
use serde::Deserialize;
#[cfg(target_family = "wasm")]
use wasm_bindgen::prelude::*;

#[cfg(target_family = "wasm")]
use crate::introspection::{
    emit_proto_schema_core, lib_tpu_error_to_js_value, lookup_csr_json_core,
};
use crate::introspection::{
    pack_f32_slice_for_web_dtype, parse_web_element_type, parse_web_tpu_generation,
    transcode_proto_json_core, unpack_web_dtype_bytes_to_f32,
};
use crate::worker_pool_sab::{SabWorkerEpochRing, probe_runtime_sab_isolation};

/// Installs the browser `performance.now()` nanosecond clock hook into `libtpu-types`'s `MonotonicClockPort`.
pub fn install_browser_performance_monotonic_clock() {
    register_wasm_monotonic_clock_fn(Some(sample_browser_performance_ns));
}

/// Samples `globalThis.performance.now()` in nanoseconds (returning `0` if `performance` is unavailable).
#[allow(clippy::missing_const_for_fn)]
fn sample_browser_performance_ns() -> u64 {
    #[cfg(target_family = "wasm")]
    {
        let global = js_sys::global();
        if let Ok(perf_val) = js_sys::Reflect::get(&global, &JsValue::from_str("performance"))
            && !perf_val.is_undefined()
            && !perf_val.is_null()
        {
            let perf: web_sys::Performance = perf_val.unchecked_into();
            let ms = perf.now();
            if ms.is_finite() && ms >= 0.0 {
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                return (ms * 1_000_000.0) as u64;
            }
        }
        0
    }
    #[cfg(not(target_family = "wasm"))]
    {
        0
    }
}

/// Strongly-typed parsed client creation options (`WebClientCreateOptions`).
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WebClientCreateOptions {
    /// Target Cloud TPU generation (`"v2"`..`"v7x"`, defaults to `"v6e"`).
    pub generation: Option<String>,
    /// Virtual 3D ICI torus mesh bounds `[x, y, z]` (defaults to `[1, 1, 1]`).
    pub chip_bounds: Option<[u32; 3]>,
    /// WGSL dispatch mode (`"auto"`, `"fused_kernels"`, `"raw_vliw_vm"`, `"wasm_simd128"`).
    pub wgsl_mode: Option<String>,
    /// WebGPU adapter power preference (`"high_performance"` or `"low_power"`).
    pub power_preference: Option<String>,
    /// Optional `SharedArrayBuffer` Web Worker thread count (`0` = zero-header single-thread).
    pub worker_threads: Option<u16>,
    /// Reject non-`crossOriginIsolated` worker requests instead of degrading to single-thread `WasmSimd128`.
    pub strict_worker_threads: Option<bool>,
}

impl Default for WebClientCreateOptions {
    fn default() -> Self {
        Self {
            generation: Some(String::from("v6e")),
            chip_bounds: Some([1, 1, 1]),
            wgsl_mode: Some(String::from("auto")),
            power_preference: Some(String::from("high_performance")),
            worker_threads: Some(0),
            strict_worker_threads: Some(false),
        }
    }
}

/// Parses a `wgslMode` string into a [`WgslDispatchMode`].
///
/// # Arguments
///
/// * `raw` - Mode string (`"auto"`, `"fused_kernels"`, `"raw_vliw_vm"`, `"wasm_simd128"`).
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if `raw` is not recognized.
pub fn parse_web_wgsl_mode(raw: &str) -> LibTpuResult<WgslDispatchMode> {
    WgslDispatchMode::from_flag_str(raw.trim())
}

/// Parses a `powerPreference` string into a [`WgpuPowerPreferenceKind`].
///
/// # Arguments
///
/// * `raw` - Power preference string (`"high_performance"` or `"low_power"`).
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if `raw` is not recognized.
pub fn parse_web_power_preference(raw: &str) -> LibTpuResult<WgpuPowerPreferenceKind> {
    WgpuPowerPreferenceKind::from_flag_str(raw.trim())
}

/// Active execution backend owned by a [`LibTpuWebClient`] (`WebExecutionBackend`).
#[derive(Debug)]
enum WebExecutionBackend {
    /// Hardware `WebGPU` + `WGSL` backend (`WgpuTpuHal`).
    WebGpu(Arc<WgpuTpuHal>),
    /// Zero-header `SimdIsaLevel::WasmSimd128` CPU virtual device fallback (`SimulatedTpuHal`).
    WasmSimd128Fallback(Arc<SimulatedTpuHal>),
}

/// Device-resident tensor handle backed by WebGPU `GPUBuffer` HBM or `WasmSimd128` virtual HBM (`LibTpuWebBuffer`).
#[cfg_attr(target_family = "wasm", wasm_bindgen)]
#[derive(Debug, Clone)]
pub struct LibTpuWebBuffer {
    /// Owning execution backend reference for async readback.
    backend: Arc<WebExecutionBackend>,
    /// Target logical TPU [`DeviceId`].
    device_id: DeviceId,
    /// Allocated device memory address (`GPUBuffer` handle mapping or virtual HBM IOVA).
    address: DeviceAddress,
    /// `OpenXLA` [`ElementType`].
    element_type: ElementType,
    /// Canonical uppercase dtype string (`"F32"`, `"BF16"`, `"F8E4M3FN"`, etc.).
    dtype_label: String,
    /// Tensor dimensions (`i32` extents for `Int32Array` JS interop).
    dims: Vec<i32>,
    /// Physical allocated byte length.
    byte_len: usize,
    /// True once donated in-place via `donateInputIndices`.
    donated: Arc<Mutex<bool>>,
}

#[cfg(target_family = "wasm")]
#[wasm_bindgen]
impl LibTpuWebBuffer {
    /// Returns the canonical `OpenXLA` `ElementType` string (e.g., `"BF16"`, `"F32"`, `"F8E4M3FN"`).
    #[wasm_bindgen(js_name = dtype)]
    #[must_use]
    pub fn dtype_js(&self) -> String {
        self.dtype()
    }

    /// Returns the tensor dimension extents as an `Int32Array`-compatible `Vec<i32>`.
    #[wasm_bindgen(js_name = dimensions)]
    #[must_use]
    pub fn dimensions_js(&self) -> Vec<i32> {
        self.dimensions()
    }

    /// Returns the physical byte footprint of this buffer.
    #[wasm_bindgen(js_name = byteLength)]
    #[must_use]
    #[allow(clippy::missing_const_for_fn)]
    pub fn byte_length_js(&self) -> usize {
        self.byte_length()
    }

    /// Returns the target logical TPU device ordinal (`0..N`).
    #[wasm_bindgen(js_name = deviceId)]
    #[must_use]
    #[allow(clippy::missing_const_for_fn)]
    pub fn device_id_js(&self) -> u32 {
        self.device_id()
    }

    /// Returns `true` if this buffer was consumed by buffer donation (`donateInputIndices`).
    #[wasm_bindgen(js_name = isDonated)]
    #[must_use]
    pub fn is_donated_js(&self) -> bool {
        self.is_donated()
    }

    /// Asynchronously reads the raw device bytes back to a JavaScript `Uint8Array`.
    ///
    /// # Errors
    ///
    /// Returns a structured `JsValue` error if the buffer was donated or `GPUBuffer.mapAsync` fails.
    #[wasm_bindgen(js_name = toUint8ArrayAsync)]
    pub async fn to_uint8_array_async(&self) -> Result<Vec<u8>, JsValue> {
        self.read_bytes_core_async()
            .await
            .map_err(|e| lib_tpu_error_to_js_value(&e))
    }

    /// Asynchronously unpacks any of the 29 `OpenXLA` `ElementType`s into an IEEE-754 `Float32Array`.
    ///
    /// # Errors
    ///
    /// Returns a structured `JsValue` error if the buffer was donated or `GPUBuffer.mapAsync` fails.
    #[wasm_bindgen(js_name = toFloat32ArrayAsync)]
    pub async fn to_float32_array_async(&self) -> Result<Vec<f32>, JsValue> {
        self.read_f32_core_async()
            .await
            .map_err(|e| lib_tpu_error_to_js_value(&e))
    }
}

impl LibTpuWebBuffer {
    /// Returns the canonical `OpenXLA` `ElementType` string (e.g., `"BF16"`, `"F32"`, `"F8E4M3FN"`).
    #[must_use]
    pub fn dtype(&self) -> String {
        self.dtype_label.clone()
    }

    /// Returns the tensor dimension extents as an `Int32Array`-compatible `Vec<i32>`.
    #[must_use]
    pub fn dimensions(&self) -> Vec<i32> {
        self.dims.clone()
    }

    /// Returns the physical byte footprint of this buffer.
    #[must_use]
    pub const fn byte_length(&self) -> usize {
        self.byte_len
    }

    /// Returns the target logical TPU device ordinal (`0..N`).
    #[must_use]
    pub const fn device_id(&self) -> u32 {
        self.device_id.0
    }

    /// Returns `true` if this buffer was consumed by buffer donation (`donateInputIndices`).
    #[must_use]
    pub fn is_donated(&self) -> bool {
        *self.donated.lock()
    }
    /// Native-testable async raw byte readout checking buffer-donation state.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the buffer has been donated or D2H transfer fails.
    pub async fn read_bytes_core_async(&self) -> LibTpuResult<Vec<u8>> {
        if *self.donated.lock() {
            return Err(LibTpuError::InvalidArgument {
                parameter: "buffer",
                reason: String::from("Cannot read from a donated LibTpuWebBuffer"),
            });
        }
        match self.backend.as_ref() {
            WebExecutionBackend::WebGpu(wgpu_hal) => {
                wgpu_hal
                    .read_device_memory_async(self.device_id, self.address, self.byte_len)
                    .await
            }
            WebExecutionBackend::WasmSimd128Fallback(sim_hal) => {
                let mut out = vec![0_u8; self.byte_len];
                sim_hal.read_device_memory(self.device_id, self.address, &mut out)?;
                Ok(out)
            }
        }
    }

    /// Native-testable async `f32` unpacking across all 29 `OpenXLA` [`ElementType`]s.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the buffer has been donated or D2H transfer fails.
    pub async fn read_f32_core_async(&self) -> LibTpuResult<Vec<f32>> {
        let raw = self.read_bytes_core_async().await?;
        let elem_count = self.dims.iter().fold(1_usize, |acc, &d| {
            acc.saturating_mul(usize::try_from(d.max(1)).unwrap_or(1))
        });
        Ok(unpack_web_dtype_bytes_to_f32(
            &raw,
            self.element_type,
            elem_count,
        ))
    }
}

/// Compiled `StableHLO` / `VHLO` / Shardy / Pallas Mosaic / XLA `HLO` executable (`LibTpuWebExecutable`).
#[cfg_attr(target_family = "wasm", wasm_bindgen)]
#[derive(Debug, Clone)]
pub struct LibTpuWebExecutable {
    /// Underlying lowered [`CompiledProgram`].
    pub(crate) program: Arc<CompiledProgram>,
    /// Negotiated WebGPU adapter features for `WGSL` stage specialization.
    adapter_features: WgpuAdapterFeatureMask,
}

#[cfg(target_family = "wasm")]
#[wasm_bindgen]
impl LibTpuWebExecutable {
    /// Formats the lowered Low-Level Optimizer (`LLO`) VLIW instruction schedule.
    #[wasm_bindgen(js_name = disassembleLlo)]
    #[must_use]
    pub fn disassemble_llo_js(&self) -> String {
        self.disassemble_llo()
    }

    /// Disassembles generation-encoded binary `DeepSea` `IMEM` bundles (`jfc`..`iwc`).
    ///
    /// # Arguments
    ///
    /// * `generation` - Cloud TPU generation (`"v2"`..`"v7x"`).
    ///
    /// # Errors
    ///
    /// Returns a structured `JsValue` error if `generation` is unrecognized.
    #[wasm_bindgen(js_name = disassembleDeepseaImem)]
    pub fn disassemble_deepsea_imem(&self, generation: &str) -> Result<String, JsValue> {
        self.disassemble_deepsea_imem_core(generation)
            .map_err(|e| lib_tpu_error_to_js_value(&e))
    }

    /// Encodes the executable into authentic `HighwayHash64`-tagged binary `DeepSea` `IMEM` bytes.
    ///
    /// # Arguments
    ///
    /// * `generation` - Cloud TPU generation (`"v2"`..`"v7x"`).
    ///
    /// # Errors
    ///
    /// Returns a structured `JsValue` error if `generation` is unrecognized.
    #[wasm_bindgen(js_name = encodeDeepseaImem)]
    pub fn encode_deepsea_imem(&self, generation: &str) -> Result<Vec<u8>, JsValue> {
        self.encode_deepsea_imem_core(generation)
            .map_err(|e| lib_tpu_error_to_js_value(&e))
    }

    /// Emits canonical `ProtoJSON` of `WgslExecutableBundleProto` including all `@compute` `WGSL` shader stages.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target Cloud TPU generation (`"v2"`..`"v7x"`).
    /// * `wgsl_mode` - Dispatch mode (`"auto"`, `"fused_kernels"`, `"raw_vliw_vm"`, `"wasm_simd128"`).
    ///
    /// # Errors
    ///
    /// Returns a structured `JsValue` error if `generation` or `wgsl_mode` is invalid.
    #[wasm_bindgen(js_name = compiledWgslStages)]
    pub fn compiled_wgsl_stages(
        &self,
        generation: &str,
        wgsl_mode: &str,
    ) -> Result<String, JsValue> {
        self.compiled_wgsl_stages_core(generation, wgsl_mode)
            .map_err(|e| lib_tpu_error_to_js_value(&e))
    }

    /// Returns compiled HBM / argument / output / alias / temp byte statistics as JSON.
    #[wasm_bindgen(js_name = memoryStats)]
    #[must_use]
    pub fn memory_stats_js(&self) -> String {
        self.memory_stats()
    }

    /// Serializes the executable into wire-compatible `LTPUEXEC` / `TpuSerializedExecutableProto` bytes.
    #[wasm_bindgen(js_name = serializeExecutable)]
    #[must_use]
    pub fn serialize_executable_js(&self) -> Vec<u8> {
        self.serialize_executable()
    }
}

impl LibTpuWebExecutable {
    /// Formats the lowered Low-Level Optimizer (`LLO`) VLIW instruction schedule.
    #[must_use]
    pub fn disassemble_llo(&self) -> String {
        let mut lines = Vec::with_capacity(self.program.instruction_bundles.len().max(1));
        for (pc, ir_b) in self.program.instruction_bundles.iter().enumerate() {
            let llo = ir_b.encode_architectural_bundle();
            lines.push(disassemble_llo_bundle(&llo, pc));
        }
        lines.join("\n")
    }

    /// Encodes the executable into authentic `HighwayHash64`-tagged binary `DeepSea` `IMEM` bytes.
    ///
    /// # Arguments
    ///
    /// * `generation` - Cloud TPU generation (`"v2"`..`"v7x"`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `generation` is unrecognized.
    pub fn encode_deepsea_imem_core(&self, generation: &str) -> LibTpuResult<Vec<u8>> {
        let g = parse_web_tpu_generation(generation)?;
        Ok(encode_compiled_program_imem_stream(&self.program, g))
    }

    /// Returns compiled HBM / argument / output / alias / temp byte statistics as JSON.
    #[must_use]
    pub fn memory_stats(&self) -> String {
        let st = &self.program.memory_stats;
        serde_json::json!({
            "generatedCodeSizeInBytes": st.generated_code_size_in_bytes,
            "argumentSizeInBytes": st.argument_size_in_bytes,
            "outputSizeInBytes": st.output_size_in_bytes,
            "aliasSizeInBytes": st.alias_size_in_bytes,
            "tempSizeInBytes": st.temp_size_in_bytes,
            "fingerprint": self.program.fingerprint,
        })
        .to_string()
    }

    /// Serializes the executable into wire-compatible `LTPUEXEC` / `TpuSerializedExecutableProto` bytes.
    #[must_use]
    pub fn serialize_executable(&self) -> Vec<u8> {
        self.program.serialize()
    }
    /// Native-testable `DeepSea` `IMEM` disassembler across all 6 binary VLIW ISA families.
    ///
    /// # Arguments
    ///
    /// * `generation` - Generation name (`"v2"`..`"v7x"`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `generation` is invalid or `IMEM` decoding fails.
    pub fn disassemble_deepsea_imem_core(&self, generation: &str) -> LibTpuResult<String> {
        let g = parse_web_tpu_generation(generation)?;
        let raw = encode_compiled_program_imem_stream(&self.program, g);
        match g {
            TpuGeneration::V2 => JellyfishIsaCodec::disassemble_stream(&raw),
            TpuGeneration::V3 => DragonfishIsaCodec::disassemble_stream(&raw),
            TpuGeneration::V4 | TpuGeneration::V4Lite => {
                PufferfishIsaCodec::disassemble_stream(&raw)
            }
            TpuGeneration::V5e | TpuGeneration::V5p => ViperfishIsaCodec::disassemble_stream(&raw),
            TpuGeneration::V6e => GhostfishIsaCodec::disassemble_stream(&raw),
            TpuGeneration::V7x => IronwoodIsaCodec::disassemble_stream(&raw),
        }
    }

    /// Native-testable `WgslExecutableBundleProto` JSON lowerer.
    ///
    /// # Arguments
    ///
    /// * `generation` - Generation name (`"v2"`..`"v7x"`).
    /// * `wgsl_mode` - Dispatch mode string.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] on invalid arguments or `WGSL` lowering failure.
    pub fn compiled_wgsl_stages_core(
        &self,
        generation: &str,
        wgsl_mode: &str,
    ) -> LibTpuResult<String> {
        let g = parse_web_tpu_generation(generation)?;
        let mode = parse_web_wgsl_mode(wgsl_mode)?;
        let num_shards = u32::try_from(
            self.program
                .num_replicas
                .saturating_mul(self.program.num_partitions)
                .max(1),
        )
        .unwrap_or(1);
        let bundle = lower_compiled_program_to_wgsl_bundle(
            &self.program,
            g,
            mode,
            self.adapter_features,
            num_shards,
            false,
        )?;
        transcode_proto_json_core(
            WgslExecutableBundleProto::full_name(),
            &bundle.encode_proto(),
        )
    }
}

/// Result envelope returned by `LibTpuWebClient.executeRawImemAsync` (`LibTpuRawImemExecutionResult`).
#[cfg_attr(target_family = "wasm", wasm_bindgen)]
#[derive(Debug, Clone)]
pub struct LibTpuRawImemExecutionResult {
    /// Output device buffer handles populated by the in-WGSL VLIW VM.
    output_buffers: Vec<LibTpuWebBuffer>,
    /// Canonical `ProtoJSON` of `WgslVliwVmExecutionSummaryProto`.
    summary_json_text: String,
}

#[cfg(target_family = "wasm")]
#[wasm_bindgen]
impl LibTpuRawImemExecutionResult {
    /// Returns output `LibTpuWebBuffer` handles as a JavaScript `Array`.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn outputs(&self) -> js_sys::Array {
        let arr = js_sys::Array::new();
        for buf in &self.output_buffers {
            arr.push(&JsValue::from(buf.clone()));
        }
        arr
    }

    /// Returns canonical `ProtoJSON` of `WgslVliwVmExecutionSummaryProto`.
    #[wasm_bindgen(getter, js_name = summaryJson)]
    #[must_use]
    pub fn summary_json_js(&self) -> String {
        self.summary_json()
    }
}

impl LibTpuRawImemExecutionResult {
    /// Returns the native slice of output [`LibTpuWebBuffer`] handles.
    #[must_use]
    pub fn output_buffers_core(&self) -> &[LibTpuWebBuffer] {
        &self.output_buffers
    }

    /// Returns canonical `ProtoJSON` of `WgslVliwVmExecutionSummaryProto`.
    #[must_use]
    pub fn summary_json(&self) -> String {
        self.summary_json_text.clone()
    }
}

/// Top-level Browser JS/TS SDK client (`LibTpuWebClient`).
#[cfg_attr(target_family = "wasm", wasm_bindgen)]
#[derive(Debug)]
pub struct LibTpuWebClient {
    /// Active GPU (`WgpuTpuHal`) or zero-header `WasmSimd128` CPU fallback backend.
    backend: Arc<WebExecutionBackend>,
    /// Configured Cloud TPU generation.
    generation: TpuGeneration,
    /// Configured [`WgslDispatchMode`].
    wgsl_mode: WgslDispatchMode,
    /// Negotiated `SharedArrayBuffer` Web Worker epoch ring.
    worker_ring: Arc<SabWorkerEpochRing>,
}

#[cfg(target_family = "wasm")]
#[wasm_bindgen]
impl LibTpuWebClient {
    /// Asynchronously creates a [`LibTpuWebClient`], installing the `performance.now()` monotonic clock,
    /// probing `navigator.gpu` (`WebGPU` + `WGSL`), and falling back seamlessly to `VirtualVfioGasketDevice`
    /// (`SimdIsaLevel::WasmSimd128`) when WebGPU is absent or disabled.
    ///
    /// # Arguments
    ///
    /// * `options` - Optional JS options object (`{ generation, chipBounds, wgslMode, powerPreference, workerThreads, strictWorkerThreads }`).
    ///
    /// # Errors
    ///
    /// Returns a structured `JsValue` error if options are malformed or `strictWorkerThreads: true` fails isolation checks.
    pub async fn create(options: Option<JsValue>) -> Result<Self, JsValue> {
        let parsed = parse_js_client_options(options).map_err(|e| lib_tpu_error_to_js_value(&e))?;
        Self::create_auto_core_async(parsed)
            .await
            .map_err(|e| lib_tpu_error_to_js_value(&e))
    }

    /// Compiles textual or binary MLIR Bytecode (`ML\xefR` `v1`–`v6`), portable `VHLO` (`v0.9.0`–`v1.27.1`),
    /// `StableHLO` / Shardy (`sdy`) / Pallas Mosaic (`tpu.*`), textual XLA `HLO`, or binary `HloModuleProto`.
    ///
    /// # Arguments
    ///
    /// * `mlir_or_hlo_bytes_or_text` - JavaScript `string` or `Uint8Array`.
    ///
    /// # Errors
    ///
    /// Returns a structured `JsValue` error if compilation or verification fails.
    pub fn compile(
        &self,
        mlir_or_hlo_bytes_or_text: JsValue,
    ) -> Result<LibTpuWebExecutable, JsValue> {
        let raw_bytes = if let Some(text) = mlir_or_hlo_bytes_or_text.as_string() {
            text.into_bytes()
        } else if mlir_or_hlo_bytes_or_text.is_instance_of::<js_sys::Uint8Array>() {
            let u8_arr: js_sys::Uint8Array = mlir_or_hlo_bytes_or_text.unchecked_into();
            u8_arr.to_vec()
        } else {
            return Err(lib_tpu_error_to_js_value(&LibTpuError::InvalidArgument {
                parameter: "source",
                reason: String::from("compile() expects a string or Uint8Array"),
            }));
        };
        self.compile_bytes_core(&raw_bytes)
            .map_err(|e| lib_tpu_error_to_js_value(&e))
    }

    /// Allocates and uploads a typed device buffer from `Float32Array` values (quantizing to `dtype`).
    ///
    /// # Arguments
    ///
    /// * `values` - Host `f32` values (`Float32Array`).
    /// * `dims` - Tensor dimensions (`Int32Array`).
    /// * `dtype` - Target `OpenXLA` `ElementType` (`"F32"`, `"BF16"`, `"F8E4M3FN"`, `"F4E2M1FN"`, etc.).
    /// * `device_id` - Target logical TPU device ordinal.
    ///
    /// # Errors
    ///
    /// Returns a structured `JsValue` error if `dtype`, `device_id`, or allocation fails.
    #[wasm_bindgen(js_name = bufferFromFloat32)]
    pub fn buffer_from_float32(
        &self,
        values: &[f32],
        dims: &[i32],
        dtype: &str,
        device_id: u32,
    ) -> Result<LibTpuWebBuffer, JsValue> {
        self.buffer_from_f32_core(values, dims, dtype, device_id)
            .map_err(|e| lib_tpu_error_to_js_value(&e))
    }

    /// Allocates and uploads raw packed bytes for any of the 29 `OpenXLA` `ElementType`s.
    ///
    /// # Arguments
    ///
    /// * `bytes` - Packed little-endian tensor bytes (`Uint8Array`).
    /// * `dims` - Tensor dimensions (`Int32Array`).
    /// * `dtype` - `OpenXLA` `ElementType` mnemonic.
    /// * `device_id` - Target logical TPU device ordinal.
    ///
    /// # Errors
    ///
    /// Returns a structured `JsValue` error if `dtype`, `device_id`, or allocation fails.
    #[wasm_bindgen(js_name = bufferFromBytes)]
    pub fn buffer_from_bytes(
        &self,
        bytes: &[u8],
        dims: &[i32],
        dtype: &str,
        device_id: u32,
    ) -> Result<LibTpuWebBuffer, JsValue> {
        self.buffer_from_bytes_core(bytes, dims, dtype, device_id)
            .map_err(|e| lib_tpu_error_to_js_value(&e))
    }

    /// Executes a compiled executable asynchronously on `WebGPU` + `WGSL` or `wasm32_simd128` fallback.
    ///
    /// # Arguments
    ///
    /// * `loaded_executable` - Compiled [`LibTpuWebExecutable`].
    /// * `inputs` - JavaScript `Array` of [`LibTpuWebBuffer`] handles.
    /// * `donate_input_indices` - Optional input indices (`Uint32Array`) donated for in-place reuse.
    ///
    /// # Errors
    ///
    /// Returns a structured `JsValue` error if execution or buffer validation fails.
    #[wasm_bindgen(js_name = executeAsync)]
    pub async fn execute_async(
        &self,
        loaded_executable: &LibTpuWebExecutable,
        inputs: Vec<LibTpuWebBuffer>,
        donate_input_indices: Option<Vec<u32>>,
    ) -> Result<js_sys::Array, JsValue> {
        let donate = donate_input_indices.unwrap_or_default();
        let outs = self
            .execute_core_async(loaded_executable, &inputs, &donate)
            .await
            .map_err(|e| lib_tpu_error_to_js_value(&e))?;
        let arr = js_sys::Array::new();
        for b in outs {
            arr.push(&JsValue::from(b));
        }
        Ok(arr)
    }

    /// Executes raw binary `jfc`–`iwc` `TensorCore` + `SparseCore` `V2`/`V3` bitstreams directly inside
    /// the `@workgroup_size(128, 1, 1)` WGSL VM and returns output buffers + `WgslVliwVmExecutionSummaryProto` JSON.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target Cloud TPU generation (`"v2"`..`"v7x"`).
    /// * `imem_bytes` - Raw `TensorCore` VLIW `IMEM` bitstream (`Uint8Array`).
    /// * `sc_imem_bytes` - Optional raw `SparseCore` `V2`/`V3` bitstream (`Uint8Array`).
    /// * `inputs` - Input [`LibTpuWebBuffer`] array.
    /// * `output_byte_lengths` - Expected output buffer byte lengths (`Uint32Array`).
    ///
    /// # Errors
    ///
    /// Returns a structured `JsValue` error on `HighwayHash64` / header bitstream traps or execution errors.
    #[wasm_bindgen(js_name = executeRawImemAsync)]
    pub async fn execute_raw_imem_async(
        &self,
        generation: &str,
        imem_bytes: &[u8],
        sc_imem_bytes: &[u8],
        inputs: Vec<LibTpuWebBuffer>,
        output_byte_lengths: &[u32],
    ) -> Result<LibTpuRawImemExecutionResult, JsValue> {
        self.execute_raw_imem_core_async(
            generation,
            imem_bytes,
            sc_imem_bytes,
            &inputs,
            output_byte_lengths,
        )
        .await
        .map_err(|e| lib_tpu_error_to_js_value(&e))
    }

    /// Queries the 194,929-entry Cloud TPU hardware CSR catalog by `generation` and substring `query`.
    ///
    /// # Arguments
    ///
    /// * `generation` - Cloud TPU generation (`"v2"`..`"v7x"`).
    /// * `query` - Substring filter (e.g., `"RUN_STATUS"`, `"SYNC_FLAG"`).
    ///
    /// # Errors
    ///
    /// Returns a structured `JsValue` error if `generation` is unknown.
    #[wasm_bindgen(js_name = lookupCsr)]
    pub fn lookup_csr(&self, generation: &str, query: &str) -> Result<String, JsValue> {
        lookup_csr_json_core(generation, query).map_err(|e| lib_tpu_error_to_js_value(&e))
    }

    /// Reconstructs `.proto` schema source from the embedded 741-file `DescriptorPool`.
    ///
    /// # Arguments
    ///
    /// * `full_message_name` - Fully-qualified protobuf message name.
    ///
    /// # Errors
    ///
    /// Returns a structured `JsValue` error if `full_message_name` is not found.
    #[wasm_bindgen(js_name = emitProtoSchema)]
    pub fn emit_proto_schema(&self, full_message_name: &str) -> Result<String, JsValue> {
        emit_proto_schema_core(full_message_name).map_err(|e| lib_tpu_error_to_js_value(&e))
    }

    /// Dynamically transcodes wire-encoded binary protobuf bytes into canonical `ProtoJSON`.
    ///
    /// # Arguments
    ///
    /// * `full_message_name` - Fully-qualified protobuf message name.
    /// * `binary_bytes` - Wire-encoded binary protobuf payload.
    ///
    /// # Errors
    ///
    /// Returns a structured `JsValue` error if `full_message_name` is unknown or decoding fails.
    #[wasm_bindgen(js_name = transcodeProtoJson)]
    pub fn transcode_proto_json(
        &self,
        full_message_name: &str,
        binary_bytes: &[u8],
    ) -> Result<String, JsValue> {
        transcode_proto_json_core(full_message_name, binary_bytes)
            .map_err(|e| lib_tpu_error_to_js_value(&e))
    }

    /// Returns canonical `ProtoJSON` of `WebGpuAdapterTelemetryProto` (or `wasm32_simd128` fallback telemetry).
    #[wasm_bindgen(js_name = adapterTelemetry)]
    #[must_use]
    pub fn adapter_telemetry_js(&self) -> String {
        self.adapter_telemetry()
    }

    /// Harvests `tensorflow.profiler.XSpace` binary protobuf bytes ready for `ui.perfetto.dev` or `TensorBoard`.
    #[wasm_bindgen(js_name = collectXSpaceProtobuf)]
    #[must_use]
    pub fn collect_xspace_protobuf_js(&self) -> Vec<u8> {
        self.collect_xspace_protobuf()
    }
}

impl LibTpuWebClient {
    /// Returns canonical `ProtoJSON` of `WebGpuAdapterTelemetryProto` (or `wasm32_simd128` fallback telemetry).
    #[must_use]
    pub fn adapter_telemetry(&self) -> String {
        let proto = self.adapter_telemetry_proto();
        transcode_proto_json_core(
            WebGpuAdapterTelemetryProto::full_name(),
            &proto.encode_proto(),
        )
        .unwrap_or_default()
    }

    /// Harvests `tensorflow.profiler.XSpace` binary protobuf bytes ready for `ui.perfetto.dev` or `TensorBoard`.
    #[must_use]
    pub fn collect_xspace_protobuf(&self) -> Vec<u8> {
        match self.backend.as_ref() {
            WebExecutionBackend::WebGpu(_) => {
                let xspace = libtpu_wgpu::harvest_wgpu_execution_to_xspace(
                    libtpu_core::hal::global_shared_runtime_state(),
                    DeviceId(0),
                    "libtpu-web",
                    &[],
                    &libtpu_wgpu::WgpuBatchExecutionMetrics::default(),
                    &[],
                );
                libtpu_wgpu::encode_xspace_protobuf_bytes(&xspace)
            }
            WebExecutionBackend::WasmSimd128Fallback(_) => {
                let xspace = libtpu_wgpu::harvest_wgpu_execution_to_xspace(
                    libtpu_core::hal::global_shared_runtime_state(),
                    DeviceId(0),
                    "wasm32_simd128_fallback",
                    &[String::from("wasm32_simd128_execute")],
                    &libtpu_wgpu::WgpuBatchExecutionMetrics {
                        passes_dispatched: 1,
                        pass_durations_ns: vec![1_000],
                        total_duration_ns: 1_000,
                    },
                    &[],
                );
                libtpu_wgpu::encode_xspace_protobuf_bytes(&xspace)
            }
        }
    }
    /// Native-testable constructor injecting an explicit `Option<Arc<dyn WgpuRuntimePort>>` (or `None` to exercise `WasmSimd128` CPU fallback) and explicit `SabIsolationCapabilities`.
    ///
    /// # Arguments
    ///
    /// * `opts` - Parsed [`WebClientCreateOptions`].
    /// * `injected_port` - Optional [`WgpuRuntimePort`] (`None` activates `VirtualVfioGasketDevice` CPU fallback).
    /// * `sab_caps` - Probed or simulated [`crate::worker_pool_sab::SabIsolationCapabilities`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if options are invalid or strict `SharedArrayBuffer` worker negotiation fails.
    pub fn create_with_port_core(
        opts: &WebClientCreateOptions,
        injected_port: Option<Arc<dyn WgpuRuntimePort>>,
        sab_caps: crate::worker_pool_sab::SabIsolationCapabilities,
    ) -> LibTpuResult<Self> {
        install_browser_performance_monotonic_clock();
        let generation = parse_web_tpu_generation(opts.generation.as_deref().unwrap_or("v6e"))?;
        let wgsl_mode = parse_web_wgsl_mode(opts.wgsl_mode.as_deref().unwrap_or("auto"))?;
        let power_pref = parse_web_power_preference(
            opts.power_preference
                .as_deref()
                .unwrap_or("high_performance"),
        )?;
        let req_workers = opts.worker_threads.unwrap_or(0);
        let strict_workers = opts.strict_worker_threads.unwrap_or(false);
        let worker_ring = SabWorkerEpochRing::negotiate(req_workers, strict_workers, sab_caps)?;

        let [bx, by, bz] = opts.chip_bounds.unwrap_or([1, 1, 1]);
        let mut cfg = TpuInitConfig {
            generation,
            chips_per_host_bounds: ChipCoordinates::new(bx.max(1), by.max(1), bz.max(1)),
            ..TpuInitConfig::default()
        };
        cfg.set_wgsl_dispatch_mode(wgsl_mode);
        cfg.set_wgpu_power_preference(power_pref);

        let backend = if wgsl_mode == WgslDispatchMode::WasmSimd128CpuFallback {
            WebExecutionBackend::WasmSimd128Fallback(Arc::new(SimulatedTpuHal::new(&cfg)))
        } else if let Some(port) = injected_port {
            WebExecutionBackend::WebGpu(Arc::new(WgpuTpuHal::new(&cfg, port)))
        } else {
            WebExecutionBackend::WasmSimd128Fallback(Arc::new(SimulatedTpuHal::new(&cfg)))
        };

        Ok(Self {
            backend: Arc::new(backend),
            generation,
            wgsl_mode,
            worker_ring,
        })
    }

    /// Asynchronously probes `RealWgpuBackend` and falls back to `SimulatedTpuHal` (`WasmSimd128`) if unavailable.
    ///
    /// # Arguments
    ///
    /// * `opts` - Parsed [`WebClientCreateOptions`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if options or strict worker checks fail.
    pub async fn create_auto_core_async(opts: WebClientCreateOptions) -> LibTpuResult<Self> {
        let wgsl_mode = parse_web_wgsl_mode(opts.wgsl_mode.as_deref().unwrap_or("auto"))?;
        let power_pref = parse_web_power_preference(
            opts.power_preference
                .as_deref()
                .unwrap_or("high_performance"),
        )?;
        let port_opt: Option<Arc<dyn WgpuRuntimePort>> =
            if wgsl_mode == WgslDispatchMode::WasmSimd128CpuFallback {
                None
            } else {
                RealWgpuBackend::new_async(power_pref)
                    .await
                    .ok()
                    .map(|b| Arc::new(b) as Arc<dyn WgpuRuntimePort>)
            };
        Self::create_with_port_core(&opts, port_opt, probe_runtime_sab_isolation())
    }

    /// Returns the negotiated `SharedArrayBuffer` [`SabWorkerEpochRing`].
    #[must_use]
    pub const fn worker_ring(&self) -> &Arc<SabWorkerEpochRing> {
        &self.worker_ring
    }

    /// Returns the active [`WebGpuAdapterTelemetryProto`].
    #[must_use]
    pub fn adapter_telemetry_proto(&self) -> WebGpuAdapterTelemetryProto {
        match self.backend.as_ref() {
            WebExecutionBackend::WebGpu(wgpu_hal) => wgpu_hal.adapter_telemetry(),
            WebExecutionBackend::WasmSimd128Fallback(_) => WebGpuAdapterTelemetryProto {
                adapter_name: String::from("VirtualVfioGasketDevice (wasm32_simd128)"),
                backend_api: String::from("wasm32_simd128"),
                device_type: String::from("Cpu"),
                feature_mask: 0,
                max_storage_buffer_binding_bytes: 536_870_912,
                max_buffer_bytes: 536_870_912,
                max_compute_workgroup_storage_bytes: 0,
                active_wgsl_mode: String::from(self.wgsl_mode.as_str()),
                cached_pipelines: 0,
            },
        }
    }

    /// Compiles raw MLIR Bytecode (`ML\xefR`), VHLO, StableHLO/Shardy/Mosaic text, XLA HLO text, or binary `HloModuleProto`.
    ///
    /// # Arguments
    ///
    /// * `raw_bytes` - Program source or binary payload.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if compilation fails.
    pub fn compile_bytes_core(&self, raw_bytes: &[u8]) -> LibTpuResult<LibTpuWebExecutable> {
        let is_mlir_bc = raw_bytes.starts_with(MLIR_BYTECODE_MAGIC);
        let text_opt = std::str::from_utf8(raw_bytes).ok();
        let format = if is_mlir_bc {
            "mlir"
        } else if let Some(txt) = text_opt {
            let trimmed = txt.trim_start();
            if trimmed.starts_with("HloModule ") || trimmed.contains("ENTRY ") {
                "hlo"
            } else {
                "mlir"
            }
        } else {
            "hlo"
        };
        let program = CompiledProgram::compile(format, raw_bytes, &[])?;
        let feat = match self.backend.as_ref() {
            WebExecutionBackend::WebGpu(hal) => {
                WgpuAdapterFeatureMask::from_bits_truncate(hal.adapter_telemetry().feature_mask)
            }
            WebExecutionBackend::WasmSimd128Fallback(_) => WgpuAdapterFeatureMask::empty(),
        };
        Ok(LibTpuWebExecutable {
            program: Arc::new(program),
            adapter_features: feat,
        })
    }

    /// Native-testable `bufferFromFloat32` core implementation across all 29 [`ElementType`]s.
    ///
    /// # Arguments
    ///
    /// * `values` - Host `f32` values.
    /// * `dims` - Tensor dimensions.
    /// * `dtype` - Target [`ElementType`] mnemonic.
    /// * `device_id` - Logical TPU device ordinal.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] on invalid `dtype` or device allocation failure.
    pub fn buffer_from_f32_core(
        &self,
        values: &[f32],
        dims: &[i32],
        dtype: &str,
        device_id: u32,
    ) -> LibTpuResult<LibTpuWebBuffer> {
        let et = parse_web_element_type(dtype)?;
        let packed = pack_f32_slice_for_web_dtype(values, et);
        self.buffer_from_bytes_core(&packed, dims, dtype, device_id)
    }

    /// Native-testable `bufferFromBytes` core implementation across all 29 [`ElementType`]s.
    ///
    /// # Arguments
    ///
    /// * `bytes` - Packed little-endian tensor bytes.
    /// * `dims` - Tensor dimensions.
    /// * `dtype` - Target [`ElementType`] mnemonic.
    /// * `device_id` - Logical TPU device ordinal.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] on invalid `dtype` or device allocation failure.
    pub fn buffer_from_bytes_core(
        &self,
        bytes: &[u8],
        dims: &[i32],
        dtype: &str,
        device_id: u32,
    ) -> LibTpuResult<LibTpuWebBuffer> {
        let et = parse_web_element_type(dtype)?;
        let dev = DeviceId(device_id);
        let alloc_len = bytes.len().max(4);
        let addr = match self.backend.as_ref() {
            WebExecutionBackend::WebGpu(hal) => {
                let a =
                    hal.allocate_device_memory(dev, MemoryKind::DeviceHbm, ByteSize(alloc_len))?;
                if !bytes.is_empty() {
                    hal.write_device_memory(dev, a, bytes)?;
                }
                a
            }
            WebExecutionBackend::WasmSimd128Fallback(sim) => {
                let a =
                    sim.allocate_device_memory(dev, MemoryKind::DeviceHbm, ByteSize(alloc_len))?;
                if !bytes.is_empty() {
                    sim.write_device_memory(dev, a, bytes)?;
                }
                a
            }
        };
        Ok(LibTpuWebBuffer {
            backend: Arc::clone(&self.backend),
            device_id: dev,
            address: addr,
            element_type: et,
            dtype_label: dtype.trim().to_ascii_uppercase(),
            dims: dims.to_vec(),
            byte_len: bytes.len(),
            donated: Arc::new(Mutex::new(false)),
        })
    }

    /// Native-testable async program execution supporting `donate_input_indices` buffer donation.
    ///
    /// # Arguments
    ///
    /// * `executable` - Compiled [`LibTpuWebExecutable`].
    /// * `inputs` - Input [`LibTpuWebBuffer`] slice.
    /// * `donate_input_indices` - Zero-based indices in `inputs` donated in-place.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if any input was already donated or execution fails.
    pub async fn execute_core_async(
        &self,
        executable: &LibTpuWebExecutable,
        inputs: &[LibTpuWebBuffer],
        donate_input_indices: &[u32],
    ) -> LibTpuResult<Vec<LibTpuWebBuffer>> {
        for inp in inputs {
            if inp.is_donated() {
                return Err(LibTpuError::InvalidArgument {
                    parameter: "inputs",
                    reason: String::from("Input LibTpuWebBuffer has already been donated"),
                });
            }
        }
        let dev0 = inputs.first().map_or(DeviceId(0), |b| b.device_id);
        let in_addrs: Vec<DeviceAddress> = inputs.iter().map(|b| b.address).collect();

        let mut out_buffers = Vec::with_capacity(executable.program.output_shapes.len());
        let mut out_addrs = Vec::with_capacity(executable.program.output_shapes.len());

        for (out_idx, out_sh) in executable.program.output_shapes.iter().enumerate() {
            let out_bytes = out_sh.unpadded_byte_size().0.max(4);
            let donated_match = donate_input_indices
                .get(out_idx)
                .and_then(|&in_i| inputs.get(in_i as usize))
                .filter(|inp| {
                    inp.byte_len == out_sh.unpadded_byte_size().0 && inp.device_id == dev0
                });

            let out_addr = if let Some(donor) = donated_match {
                *donor.donated.lock() = true;
                donor.address
            } else {
                match self.backend.as_ref() {
                    WebExecutionBackend::WebGpu(hal) => hal.allocate_device_memory(
                        dev0,
                        MemoryKind::DeviceHbm,
                        ByteSize(out_bytes),
                    )?,
                    WebExecutionBackend::WasmSimd128Fallback(sim) => sim.allocate_device_memory(
                        dev0,
                        MemoryKind::DeviceHbm,
                        ByteSize(out_bytes),
                    )?,
                }
            };
            out_addrs.push(out_addr);
            let dims_i32: Vec<i32> = out_sh
                .dims
                .iter()
                .map(|&d| i32::try_from(d).unwrap_or(1))
                .collect();
            out_buffers.push(LibTpuWebBuffer {
                backend: Arc::clone(&self.backend),
                device_id: dev0,
                address: out_addr,
                element_type: out_sh.element_type,
                dtype_label: format!("{:?}", out_sh.element_type).to_ascii_uppercase(),
                dims: dims_i32,
                byte_len: out_sh.unpadded_byte_size().0,
                donated: Arc::new(Mutex::new(false)),
            });
        }

        self.worker_ring.execute_epoch_shards(1, |_| {});
        match self.backend.as_ref() {
            WebExecutionBackend::WebGpu(hal) => {
                hal.execute_program_async(
                    dev0,
                    Arc::clone(&executable.program),
                    &in_addrs,
                    &out_addrs,
                )
                .await?;
            }
            WebExecutionBackend::WasmSimd128Fallback(sim) => {
                sim.execute_program(dev0, &executable.program, &in_addrs, &out_addrs)?;
            }
        }
        Ok(out_buffers)
    }

    /// Native-testable async raw `jfc`–`iwc` + `SparseCore` `V2`/`V3` bitstream execution.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target Cloud TPU generation (`"v2"`..`"v7x"`).
    /// * `imem_bytes` - Raw `TensorCore` VLIW `IMEM` bitstream.
    /// * `sc_imem_bytes` - Optional raw `SparseCore` `V2`/`V3` bitstream.
    /// * `inputs` - Input [`LibTpuWebBuffer`] slice.
    /// * `output_byte_lengths` - Output buffer byte lengths.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `HighwayHash64` / magic verification traps or execution fails.
    pub async fn execute_raw_imem_core_async(
        &self,
        generation: &str,
        imem_bytes: &[u8],
        sc_imem_bytes: &[u8],
        inputs: &[LibTpuWebBuffer],
        output_byte_lengths: &[u32],
    ) -> LibTpuResult<LibTpuRawImemExecutionResult> {
        let g = parse_web_tpu_generation(generation).unwrap_or(self.generation);
        let mut in_payloads = Vec::with_capacity(inputs.len());
        for inp in inputs {
            in_payloads.push(inp.read_bytes_core_async().await?);
        }
        let out_lens: Vec<usize> = output_byte_lengths
            .iter()
            .map(|&n| usize::try_from(n).unwrap_or(4).max(4))
            .collect();

        let (raw_outs, summary) = match self.backend.as_ref() {
            WebExecutionBackend::WebGpu(hal) => {
                let (outs, sum, _) = hal
                    .execute_raw_vliw_imem_async(
                        g,
                        imem_bytes,
                        sc_imem_bytes,
                        &in_payloads,
                        &out_lens,
                        true,
                    )
                    .await?;
                (outs, sum)
            }
            WebExecutionBackend::WasmSimd128Fallback(_) => {
                let sw = Arc::new(libtpu_wgpu::DeterministicWgslSoftwareBackend::new());
                let mut cfg = TpuInitConfig {
                    generation: g,
                    ..TpuInitConfig::default()
                };
                cfg.set_wgsl_dispatch_mode(WgslDispatchMode::RawVliwBitstreamVm);
                let tmp_hal = WgpuTpuHal::new(&cfg, sw);
                let (outs, sum, _) = tmp_hal
                    .execute_raw_vliw_imem_async(
                        g,
                        imem_bytes,
                        sc_imem_bytes,
                        &in_payloads,
                        &out_lens,
                        true,
                    )
                    .await?;
                (outs, sum)
            }
        };

        let mut output_buffers = Vec::with_capacity(raw_outs.len());
        for bytes in &raw_outs {
            let elems = i32::try_from((bytes.len() / 4).max(1)).unwrap_or(1);
            output_buffers.push(self.buffer_from_bytes_core(bytes, &[elems], "F32", 0)?);
        }
        let summary_json_text = transcode_proto_json_core(
            WgslVliwVmExecutionSummaryProto::full_name(),
            &summary.encode_proto(),
        )?;
        Ok(LibTpuRawImemExecutionResult {
            output_buffers,
            summary_json_text,
        })
    }
}

/// Deserializes a JSON string into [`WebClientCreateOptions`] (empty/whitespace defaults to [`WebClientCreateOptions::default`]).
///
/// # Arguments
///
/// * `json_str` - UTF-8 JSON object string.
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if `json_str` is malformed JSON.
pub fn parse_client_options_json(json_str: &str) -> LibTpuResult<WebClientCreateOptions> {
    let trimmed = json_str.trim();
    if trimmed.is_empty() {
        return Ok(WebClientCreateOptions::default());
    }
    serde_json::from_str(trimmed).map_err(|err| LibTpuError::InvalidArgument {
        parameter: "options",
        reason: format!("Invalid LibTpuWebClientOptions JSON: {err}"),
    })
}

/// Parses an optional JavaScript options object (`JsValue`) into [`WebClientCreateOptions`].
///
/// # Arguments
///
/// * `options` - Optional `JsValue` passed to `LibTpuWebClient.create(options)`.
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if `JSON.stringify(options)` cannot be deserialized.
#[cfg(target_family = "wasm")]
fn parse_js_client_options(options: Option<JsValue>) -> LibTpuResult<WebClientCreateOptions> {
    let Some(val) = options else {
        return Ok(WebClientCreateOptions::default());
    };
    if val.is_undefined() || val.is_null() {
        return Ok(WebClientCreateOptions::default());
    }
    let json_js = js_sys::JSON::stringify(&val).map_err(|_| LibTpuError::InvalidArgument {
        parameter: "options",
        reason: String::from("Failed to JSON.stringify LibTpuWebClient options"),
    })?;
    let json_str = json_js.as_string().unwrap_or_else(|| String::from("{}"));
    parse_client_options_json(&json_str)
}
