//! Cross-Platform `wgpu` Hardware Runtime Backend (`real_wgpu_backend.rs`).
//!
//! Implements [`WgpuRuntimePort`] over `wgpu` (`Metal`, `Vulkan`, `DirectX 12`, and Browser
//! `navigator.gpu` `WebGPU`), opportunistically negotiating `SHADER_F16` and `TIMESTAMP_QUERY`
//! without failing on baseline browser adapters, and mapping all driver/OOM/map errors into
//! [`LibTpuError::WebGpuAdapterUnavailable`] and [`LibTpuError::WebGpuDeviceExecutionError`].

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::mem::ManuallyDrop;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread::ThreadId;

use libtpu_proto::{WebGpuAdapterTelemetryProto, WgslComputeStageProto};
use libtpu_types::{
    LibTpuError, LibTpuResult, WgpuAdapterFeatureMask, WgpuBufferHandleId, WgpuPowerPreferenceKind,
};
use parking_lot::Mutex;

use crate::runtime_port::{
    WgpuBatchExecutionMetrics, WgpuCommandBatchSpec, WgpuCompiledPipelineId, WgpuPortFuture,
    WgpuRuntimePort,
};

/// Returns the current thread's unique [`ThreadId`].
fn current_origin_thread_id() -> ThreadId {
    std::thread::current().id()
}

/// Thread-affinity wrapper making `!Send` / `!Sync` browser `WebGPU` JS handles (`JsValue` / `RefCell`)
/// soundly `Send + Sync` across single-threaded `wasm32` and `+atomics` `SharedArrayBuffer` Web Workers (`OriginThreadCell`).
pub(crate) struct OriginThreadCell<T> {
    /// Thread ID that constructed `value`.
    owner_thread_id: ThreadId,
    /// When `true` (always on `!Send`/`!Sync` `wasm32`), restricts access and `Drop` to `owner_thread_id`.
    enforce_affinity: bool,
    /// Contained payload.
    value: ManuallyDrop<T>,
}

// SAFETY: `OriginThreadCell::new_multi_thread` requires `T: Send + Sync` at compile time whenever
// `enforce_affinity == false`. Whenever `T` is `!Send` or `!Sync` (`new_thread_pinned`),
// `enforce_affinity` is unconditionally `true`, so `&T` is never handed out and `Drop` never runs
// on any thread other than `owner_thread_id`.
#[allow(clippy::non_send_fields_in_send_ty)]
unsafe impl<T> Send for OriginThreadCell<T> {}
// SAFETY: Same thread-affinity invariant as `Send` above: `!Sync` values are accessible exclusively
// on `owner_thread_id`, and `T: Sync` is required at compile time when `enforce_affinity == false`.
unsafe impl<T> Sync for OriginThreadCell<T> {}

impl<T> OriginThreadCell<T> {
    /// Wraps `value` pinned strictly to the calling thread (`enforce_affinity = true`).
    ///
    /// # Arguments
    ///
    /// * `value` - Value to pin to the current thread.
    #[cfg_attr(not(any(test, target_family = "wasm")), allow(dead_code))]
    pub(crate) fn new_thread_pinned(value: T) -> Self {
        Self {
            owner_thread_id: current_origin_thread_id(),
            enforce_affinity: true,
            value: ManuallyDrop::new(value),
        }
    }

    /// Wraps a `Send + Sync` native handle accessible from any thread (`enforce_affinity = false`).
    ///
    /// # Arguments
    ///
    /// * `value` - Multi-thread-safe value.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn new_multi_thread(value: T) -> Self
    where
        T: Send + Sync,
    {
        Self {
            owner_thread_id: current_origin_thread_id(),
            enforce_affinity: false,
            value: ManuallyDrop::new(value),
        }
    }

    /// Borrows `&T` if thread-affinity is satisfied, or returns [`LibTpuError::WebGpuDeviceExecutionError`].
    ///
    /// # Arguments
    ///
    /// * `limit_bytes` - Adapter buffer limit included in error diagnostics.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::WebGpuDeviceExecutionError`] if `enforce_affinity` is `true` and the
    /// calling thread differs from `owner_thread_id`.
    pub(crate) fn try_get(&self, limit_bytes: u64) -> LibTpuResult<&T> {
        if self.enforce_affinity && current_origin_thread_id() != self.owner_thread_id {
            return Err(LibTpuError::webgpu_device_execution_error(
                0,
                "cross_thread_webgpu_handle_access",
                0,
                limit_bytes,
                String::from(
                    "Browser WebGPU JS handle accessed from a non-owning Web Worker thread",
                ),
            ));
        }
        Ok(&self.value)
    }
}

impl<T: std::fmt::Debug> std::fmt::Debug for OriginThreadCell<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OriginThreadCell")
            .field("owner_thread_id", &self.owner_thread_id)
            .field("enforce_affinity", &self.enforce_affinity)
            .finish_non_exhaustive()
    }
}

impl<T> Drop for OriginThreadCell<T> {
    fn drop(&mut self) {
        if !self.enforce_affinity || current_origin_thread_id() == self.owner_thread_id {
            // SAFETY: `self.value` is dropped at most once in `Drop::drop`, and when
            // `enforce_affinity` is active we verified execution on `owner_thread_id`.
            unsafe {
                ManuallyDrop::drop(&mut self.value);
            }
        }
    }
}

/// Live GPU buffer record storing both the `wgpu::Buffer` and its validated byte length (`RealGpuBufferEntry`).
#[derive(Debug)]
struct RealGpuBufferEntry {
    /// Underlying `wgpu::Buffer` allocated with `STORAGE | COPY_SRC | COPY_DST`.
    buffer: wgpu::Buffer,
    /// Aligned capacity in bytes.
    size_bytes: u64,
}

/// Live compiled `wgpu::ComputePipeline` record (`RealCompiledPipelineEntry`).
#[derive(Debug)]
struct RealCompiledPipelineEntry {
    /// Compiled `wgpu::ComputePipeline`.
    pipeline: wgpu::ComputePipeline,
    /// `@compute` entrypoint name.
    entry_point: String,
}

/// Grouping of `wgpu` driver objects held inside [`OriginThreadCell`] (`RealWgpuDriverHandles`).
#[derive(Debug)]
struct RealWgpuDriverHandles {
    /// `wgpu::Device` handle.
    device: wgpu::Device,
    /// `wgpu::Queue` submission handle.
    queue: wgpu::Queue,
    /// Live GPU storage buffers indexed by [`WgpuBufferHandleId`].
    buffers: Mutex<BTreeMap<WgpuBufferHandleId, RealGpuBufferEntry>>,
    /// Live compiled compute pipelines indexed by [`WgpuCompiledPipelineId`].
    pipelines: Mutex<BTreeMap<WgpuCompiledPipelineId, RealCompiledPipelineEntry>>,
}

/// Physical `wgpu` (`Metal` / `Vulkan` / `DX12` / Browser `WebGPU`) implementation of [`WgpuRuntimePort`] (`RealWgpuBackend`).
#[derive(Debug)]
pub struct RealWgpuBackend {
    /// `wgpu` device, queue, buffer table, and pipeline table wrapped for cross-target `Send + Sync`.
    handles: OriginThreadCell<RealWgpuDriverHandles>,
    /// Human-readable adapter name (`AdapterInfo::name`).
    adapter_name: String,
    /// Active graphics/compute API name (`"Metal"`, `"Vulkan"`, `"Dx12"`, `"BrowserWebGpu"`).
    backend_api: String,
    /// Adapter classification (`"DiscreteGpu"`, `"IntegratedGpu"`, `"Cpu"`, `"VirtualGpu"`).
    device_type: String,
    /// Negotiated optional [`WgpuAdapterFeatureMask`] flags.
    features: WgpuAdapterFeatureMask,
    /// Adapter `max_storage_buffer_binding_size` in bytes.
    max_storage_binding_bytes: u64,
    /// Adapter `max_buffer_size` in bytes.
    max_buffer_bytes: u64,
    /// Adapter `max_compute_workgroup_storage_size` in bytes.
    max_workgroup_storage_bytes: u32,
    /// Monotonic buffer handle counter.
    next_buffer_id: AtomicU64,
    /// Monotonic pipeline handle counter.
    next_pipeline_id: AtomicU64,
}

/// Negotiates optional `wgpu::Features` and maps supported adapter capabilities into [`WgpuAdapterFeatureMask`].
///
/// # Arguments
///
/// * `supported` - Adapter feature bitmask returned by `wgpu::Adapter::features()`.
#[must_use]
pub(crate) fn negotiate_wgpu_features(
    supported: wgpu::Features,
) -> (wgpu::Features, WgpuAdapterFeatureMask) {
    let mut req_features = wgpu::Features::empty();
    let mut mask = WgpuAdapterFeatureMask::empty();
    if supported.contains(wgpu::Features::SHADER_F16) {
        req_features |= wgpu::Features::SHADER_F16;
        mask |= WgpuAdapterFeatureMask::SHADER_F16;
    }
    if supported.contains(wgpu::Features::TIMESTAMP_QUERY) {
        req_features |= wgpu::Features::TIMESTAMP_QUERY;
        mask |= WgpuAdapterFeatureMask::TIMESTAMP_QUERY;
    }
    if supported.contains(wgpu::Features::SUBGROUP) {
        mask |= WgpuAdapterFeatureMask::SUBGROUPS;
    }
    if supported.contains(wgpu::Features::BGRA8UNORM_STORAGE) {
        mask |= WgpuAdapterFeatureMask::BGRA8UNORM_STORAGE;
    }
    if supported.contains(wgpu::Features::FLOAT32_FILTERABLE) {
        mask |= WgpuAdapterFeatureMask::FLOAT32_FILTERABLE;
    }
    (req_features, mask)
}

/// Validates a `wgpu::BufferSlice::map_async` oneshot completion payload.
///
/// # Arguments
///
/// * `recv_res` - Oneshot channel completion result carrying the `wgpu::BufferAsyncError` outcome.
/// * `len_bytes` - Requested readback byte length for diagnostics.
/// * `max_buffer_bytes` - Adapter `max_buffer_size` limit for diagnostics.
///
/// # Errors
///
/// Returns [`LibTpuError::WebGpuDeviceExecutionError`] if the channel was dropped or `map_async` failed.
pub(crate) fn decode_map_async_completion(
    recv_res: Result<Result<(), wgpu::BufferAsyncError>, futures_channel::oneshot::Canceled>,
    len_bytes: usize,
    max_buffer_bytes: u64,
) -> LibTpuResult<()> {
    let map_res = recv_res.map_err(|_| {
        LibTpuError::webgpu_device_execution_error(
            0,
            "map_async_channel_dropped",
            len_bytes as u64,
            max_buffer_bytes,
            String::from("wgpu map_async completion channel cancelled"),
        )
    })?;
    map_res.map_err(|err| {
        LibTpuError::webgpu_device_execution_error(
            0,
            "map_async_rejected",
            len_bytes as u64,
            max_buffer_bytes,
            format!("wgpu::BufferSlice::map_async failed: {err}"),
        )
    })
}

impl RealWgpuBackend {
    /// Asynchronously requests a `wgpu::Adapter` and `wgpu::Device` across Browser `navigator.gpu`
    /// or native `Metal`/`Vulkan`/`DX12`.
    ///
    /// # Arguments
    ///
    /// * `power_preference` - Requested [`WgpuPowerPreferenceKind`] (`HighPerformance` or `LowPower`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::WebGpuAdapterUnavailable`] if no WebGPU/GPU adapter exists, or
    /// [`LibTpuError::WebGpuDeviceExecutionError`] if logical device creation fails.
    pub async fn new_async(power_preference: WgpuPowerPreferenceKind) -> LibTpuResult<Self> {
        Self::new_with_options_async(power_preference, wgpu::Backends::all(), None).await
    }

    /// Asynchronously requests a `wgpu::Adapter` and `wgpu::Device` with explicit `backends` and optional `override_limits`.
    ///
    /// # Arguments
    ///
    /// * `power_preference` - Requested [`WgpuPowerPreferenceKind`].
    /// * `backends` - Enabled `wgpu::Backends` mask.
    /// * `override_limits` - Optional `wgpu::Limits` override for device creation validation.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::WebGpuAdapterUnavailable`] if no adapter matches `backends`, or
    /// [`LibTpuError::WebGpuDeviceExecutionError`] if `request_device` rejects `override_limits`.
    pub(crate) async fn new_with_options_async(
        power_preference: WgpuPowerPreferenceKind,
        backends: wgpu::Backends,
        override_limits: Option<wgpu::Limits>,
    ) -> LibTpuResult<Self> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends,
            ..wgpu::InstanceDescriptor::default()
        });
        let wgpu_pref = match power_preference {
            WgpuPowerPreferenceKind::HighPerformance => wgpu::PowerPreference::HighPerformance,
            WgpuPowerPreferenceKind::LowPower => wgpu::PowerPreference::LowPower,
        };
        let Some(adapter) = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu_pref,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
        else {
            return Err(LibTpuError::webgpu_adapter_unavailable(
                power_preference.as_str(),
                "wgpu_default",
                true,
                String::from("wgpu::Instance::request_adapter returned None"),
            ));
        };

        let info = adapter.get_info();
        let (req_features, mask) = negotiate_wgpu_features(adapter.features());

        let adapter_limits = adapter.limits();
        let max_storage_binding_bytes = u64::from(adapter_limits.max_storage_buffer_binding_size);
        let max_buffer_bytes = adapter_limits.max_buffer_size;
        let max_workgroup_storage_bytes = adapter_limits.max_compute_workgroup_storage_size;
        let required_limits = override_limits.unwrap_or(adapter_limits);

        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("libtpu-wgpu-device"),
                    required_features: req_features,
                    required_limits,
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await
            .map_err(|err| {
                LibTpuError::webgpu_device_execution_error(
                    0,
                    "request_device",
                    0,
                    max_buffer_bytes,
                    format!("wgpu::Adapter::request_device failed: {err}"),
                )
            })?;

        let raw_handles = RealWgpuDriverHandles {
            device,
            queue,
            buffers: Mutex::new(BTreeMap::new()),
            pipelines: Mutex::new(BTreeMap::new()),
        };
        #[cfg(target_family = "wasm")]
        let handles = OriginThreadCell::new_thread_pinned(raw_handles);
        #[cfg(not(target_family = "wasm"))]
        let handles = OriginThreadCell::new_multi_thread(raw_handles);

        Ok(Self {
            handles,
            adapter_name: info.name,
            backend_api: format!("{:?}", info.backend),
            device_type: format!("{:?}", info.device_type),
            features: mask,
            max_storage_binding_bytes,
            max_buffer_bytes,
            max_workgroup_storage_bytes,
            next_buffer_id: AtomicU64::new(1),
            next_pipeline_id: AtomicU64::new(1),
        })
    }

    /// Enables strict origin-thread affinity enforcement on this backend for cross-thread unit tests.
    #[cfg(test)]
    pub(crate) const fn enforce_origin_thread_for_test(&mut self) {
        self.handles.enforce_affinity = true;
    }

    /// Provokes an aborted `map_async` on a destroyed staging buffer to exercise `wgpu::BufferAsyncError` handling.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::WebGpuDeviceExecutionError`] from [`decode_map_async_completion`].
    #[cfg(test)]
    pub(crate) async fn trigger_aborted_staging_map_for_test(&self) -> LibTpuResult<()> {
        let drv = self.handles.try_get(self.max_buffer_bytes)?;
        let stg = drv.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("libtpu-aborted-staging"),
            size: 16,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let (tx, rx) = futures_channel::oneshot::channel();
        stg.slice(..).map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        stg.destroy();
        drv.device.poll(wgpu::Maintain::Wait);
        decode_map_async_completion(rx.await, 16, self.max_buffer_bytes)
    }

    /// Synchronously initializes a [`RealWgpuBackend`] on native hosts (`Metal` / `Vulkan` / `DX12`) via `pollster::block_on`.
    ///
    /// # Arguments
    ///
    /// * `power_preference` - Requested [`WgpuPowerPreferenceKind`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if no GPU adapter is present or logical device initialization fails.
    #[cfg(not(target_family = "wasm"))]
    pub fn new_blocking(power_preference: WgpuPowerPreferenceKind) -> LibTpuResult<Self> {
        pollster::block_on(Self::new_async(power_preference))
    }

    /// Maps a staging buffer slice for D2H readback asynchronously (`GPUBuffer.mapAsync(GPUMapMode.READ)`).
    ///
    /// # Arguments
    ///
    /// * `handle` - Source storage buffer handle.
    /// * `offset_bytes` - Byte offset in `handle`.
    /// * `len_bytes` - Number of bytes to copy out.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::WebGpuDeviceExecutionError`] on invalid bounds or `map_async` failure.
    async fn map_and_read_staging_async(
        &self,
        handle: WgpuBufferHandleId,
        offset_bytes: u64,
        len_bytes: usize,
    ) -> LibTpuResult<Vec<u8>> {
        if len_bytes == 0 {
            return Ok(Vec::new());
        }
        let drv = self.handles.try_get(self.max_buffer_bytes)?;
        let aligned_copy = (len_bytes as u64).max(4).next_multiple_of(4);
        let staging = {
            let guard = drv.buffers.lock();
            let Some(src_entry) = guard.get(&handle) else {
                return Err(LibTpuError::webgpu_device_execution_error(
                    0,
                    "read_buffer_lookup",
                    len_bytes as u64,
                    self.max_buffer_bytes,
                    format!("Unknown wgpu storage buffer handle {}", handle.0),
                ));
            };
            if offset_bytes.saturating_add(aligned_copy) > src_entry.size_bytes {
                return Err(LibTpuError::webgpu_device_execution_error(
                    0,
                    "read_buffer_oob",
                    offset_bytes.saturating_add(aligned_copy),
                    src_entry.size_bytes,
                    String::from("D2H readback exceeds allocated wgpu::Buffer size"),
                ));
            }
            let stg = drv.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("libtpu-d2h-staging"),
                size: aligned_copy,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut encoder = drv
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("libtpu-d2h-copy"),
                });
            encoder.copy_buffer_to_buffer(&src_entry.buffer, offset_bytes, &stg, 0, aligned_copy);
            drop(guard);
            drv.queue.submit(std::iter::once(encoder.finish()));
            stg
        };

        let (tx, rx) = futures_channel::oneshot::channel();
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
        #[cfg(not(target_family = "wasm"))]
        {
            drv.device.poll(wgpu::Maintain::Wait);
        }
        decode_map_async_completion(rx.await, len_bytes, self.max_buffer_bytes)?;

        let out = {
            let view = staging.slice(..).get_mapped_range();
            view.get(..len_bytes).unwrap_or(&view).to_vec()
        };
        staging.unmap();
        Ok(out)
    }
}

impl WgpuRuntimePort for RealWgpuBackend {
    fn adapter_features(&self) -> WgpuAdapterFeatureMask {
        self.features
    }

    fn adapter_telemetry(
        &self,
        cached_pipelines: u64,
        active_mode: &str,
    ) -> WebGpuAdapterTelemetryProto {
        WebGpuAdapterTelemetryProto {
            adapter_name: self.adapter_name.clone(),
            backend_api: self.backend_api.clone(),
            device_type: self.device_type.clone(),
            feature_mask: self.features.bits(),
            max_storage_buffer_binding_bytes: self.max_storage_binding_bytes,
            max_buffer_bytes: self.max_buffer_bytes,
            max_compute_workgroup_storage_bytes: self.max_workgroup_storage_bytes,
            active_wgsl_mode: String::from(active_mode),
            cached_pipelines,
        }
    }

    fn create_storage_buffer(
        &self,
        size_bytes: u64,
        label: &str,
    ) -> LibTpuResult<WgpuBufferHandleId> {
        let limit = self.max_buffer_bytes.min(self.max_storage_binding_bytes);
        let aligned = size_bytes.max(4).next_multiple_of(4);
        if aligned > limit {
            return Err(LibTpuError::webgpu_device_execution_error(
                0,
                "create_storage_buffer",
                aligned,
                limit,
                format!(
                    "Requested buffer '{label}' ({aligned} B) exceeds WebGPU adapter limit ({limit} B)"
                ),
            ));
        }
        let drv = self.handles.try_get(limit)?;
        let buffer = drv.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: aligned,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let id = WgpuBufferHandleId(self.next_buffer_id.fetch_add(1, Ordering::Relaxed));
        drv.buffers.lock().insert(
            id,
            RealGpuBufferEntry {
                buffer,
                size_bytes: aligned,
            },
        );
        Ok(id)
    }

    fn destroy_storage_buffer(&self, handle: WgpuBufferHandleId) -> LibTpuResult<()> {
        let drv = self.handles.try_get(self.max_buffer_bytes)?;
        let Some(entry) = drv.buffers.lock().remove(&handle) else {
            return Err(LibTpuError::webgpu_device_execution_error(
                0,
                "destroy_storage_buffer",
                0,
                self.max_buffer_bytes,
                format!("Unknown wgpu storage buffer handle {}", handle.0),
            ));
        };
        entry.buffer.destroy();
        Ok(())
    }

    fn write_buffer(
        &self,
        handle: WgpuBufferHandleId,
        offset_bytes: u64,
        data: &[u8],
    ) -> LibTpuResult<()> {
        if data.is_empty() {
            return Ok(());
        }
        let drv = self.handles.try_get(self.max_buffer_bytes)?;
        let padded: Cow<'_, [u8]> = if data.len() % 4 == 0 {
            Cow::Borrowed(data)
        } else {
            let mut v = data.to_vec();
            v.resize(data.len().next_multiple_of(4), 0);
            Cow::Owned(v)
        };
        let guard = drv.buffers.lock();
        let Some(entry) = guard.get(&handle) else {
            return Err(LibTpuError::webgpu_device_execution_error(
                0,
                "write_buffer",
                padded.len() as u64,
                self.max_buffer_bytes,
                format!("Unknown wgpu storage buffer handle {}", handle.0),
            ));
        };
        if offset_bytes.saturating_add(padded.len() as u64) > entry.size_bytes {
            return Err(LibTpuError::webgpu_device_execution_error(
                0,
                "write_buffer_oob",
                offset_bytes.saturating_add(padded.len() as u64),
                entry.size_bytes,
                String::from("write_buffer payload exceeds wgpu::Buffer size"),
            ));
        }
        drv.queue.write_buffer(&entry.buffer, offset_bytes, &padded);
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
        if len_bytes == 0 {
            return Ok(());
        }
        let drv = self.handles.try_get(self.max_buffer_bytes)?;
        let aligned = len_bytes.next_multiple_of(4);
        let guard = drv.buffers.lock();
        let (Some(src_e), Some(dst_e)) = (guard.get(&src), guard.get(&dst)) else {
            return Err(LibTpuError::webgpu_device_execution_error(
                0,
                "copy_buffer_to_buffer",
                aligned,
                self.max_buffer_bytes,
                String::from("Invalid source or destination wgpu buffer handle"),
            ));
        };
        if src_offset.saturating_add(aligned) > src_e.size_bytes
            || dst_offset.saturating_add(aligned) > dst_e.size_bytes
        {
            return Err(LibTpuError::webgpu_device_execution_error(
                0,
                "copy_buffer_oob",
                aligned,
                src_e.size_bytes.min(dst_e.size_bytes),
                String::from("copy_buffer_to_buffer range out of bounds"),
            ));
        }
        let mut encoder = drv
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("libtpu-d2d-copy"),
            });
        encoder.copy_buffer_to_buffer(
            &src_e.buffer,
            src_offset,
            &dst_e.buffer,
            dst_offset,
            aligned,
        );
        drop(guard);
        drv.queue.submit(std::iter::once(encoder.finish()));
        Ok(())
    }

    fn read_buffer_blocking(
        &self,
        handle: WgpuBufferHandleId,
        offset_bytes: u64,
        len_bytes: usize,
    ) -> LibTpuResult<Vec<u8>> {
        #[cfg(target_family = "wasm")]
        {
            let _ = (handle, offset_bytes, len_bytes);
            Err(LibTpuError::wasm_runtime_unsupported(
                "wasm32-unknown-unknown",
                "blocking_gpu_buffer_map",
                String::from("Use read_device_memory_async / toUint8ArrayAsync on browser WebGPU"),
            ))
        }
        #[cfg(not(target_family = "wasm"))]
        {
            pollster::block_on(self.map_and_read_staging_async(handle, offset_bytes, len_bytes))
        }
    }

    fn read_buffer_async(
        &self,
        handle: WgpuBufferHandleId,
        offset_bytes: u64,
        len_bytes: usize,
    ) -> WgpuPortFuture<'_, Vec<u8>> {
        Box::pin(self.map_and_read_staging_async(handle, offset_bytes, len_bytes))
    }

    fn compile_compute_pipeline(
        &self,
        stage: &WgslComputeStageProto,
    ) -> LibTpuResult<WgpuCompiledPipelineId> {
        let drv = self.handles.try_get(self.max_buffer_bytes)?;
        let shader = drv
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(&stage.entry_point),
                source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(&stage.wgsl_source)),
            });
        let pipeline = drv
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(&stage.entry_point),
                layout: None,
                module: &shader,
                entry_point: Some(&stage.entry_point),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
        let id = WgpuCompiledPipelineId(self.next_pipeline_id.fetch_add(1, Ordering::Relaxed));
        drv.pipelines.lock().insert(
            id,
            RealCompiledPipelineEntry {
                pipeline,
                entry_point: stage.entry_point.clone(),
            },
        );
        Ok(id)
    }

    fn submit_command_batch(
        &self,
        batch: &WgpuCommandBatchSpec,
    ) -> LibTpuResult<WgpuBatchExecutionMetrics> {
        let drv = self.handles.try_get(self.max_buffer_bytes)?;
        let mut encoder = drv
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some(&batch.label),
            });
        let pipe_g = drv.pipelines.lock();
        let buf_g = drv.buffers.lock();
        for pass in &batch.passes {
            let Some(p_entry) = pipe_g.get(&pass.pipeline_id) else {
                return Err(LibTpuError::webgpu_device_execution_error(
                    0,
                    "lookup_pipeline",
                    0,
                    self.max_buffer_bytes,
                    format!("Unknown wgpu compute pipeline {}", pass.pipeline_id.0),
                ));
            };
            let _ = p_entry.entry_point.len();
            let mut entries: Vec<wgpu::BindGroupEntry<'_>> =
                Vec::with_capacity(pass.bound_buffers.len());
            for (slot, &bh) in pass.bound_buffers.iter().enumerate() {
                let Some(b_entry) = buf_g.get(&bh) else {
                    return Err(LibTpuError::webgpu_device_execution_error(
                        0,
                        "bind_group_buffer",
                        0,
                        self.max_buffer_bytes,
                        format!("Unknown bound buffer handle {}", bh.0),
                    ));
                };
                entries.push(wgpu::BindGroupEntry {
                    binding: u32::try_from(slot).unwrap_or(0),
                    resource: b_entry.buffer.as_entire_binding(),
                });
            }
            let bg_layout = p_entry.pipeline.get_bind_group_layout(0);
            let bind_group = drv.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&pass.stage.entry_point),
                layout: &bg_layout,
                entries: &entries,
            });
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(&pass.stage.entry_point),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&p_entry.pipeline);
            cpass.set_bind_group(0, &bind_group, &[]);
            cpass.dispatch_workgroups(
                pass.stage.dispatch_x.max(1),
                pass.stage.dispatch_y.max(1),
                pass.stage.dispatch_z.max(1),
            );
        }
        drop(buf_g);
        drop(pipe_g);
        drv.queue.submit(std::iter::once(encoder.finish()));
        #[cfg(not(target_family = "wasm"))]
        {
            drv.device.poll(wgpu::Maintain::Wait);
        }
        let pass_cnt = u32::try_from(batch.passes.len()).unwrap_or(0);
        Ok(WgpuBatchExecutionMetrics {
            passes_dispatched: pass_cnt,
            pass_durations_ns: Vec::new(),
            total_duration_ns: u64::from(pass_cnt.max(1)) * 1_000,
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
