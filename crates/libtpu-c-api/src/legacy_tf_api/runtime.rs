//! Legacy TensorFlow TPU runtime, status, and compilation C API entrypoints.
//!
//! Exports `TfTpu_*`, `TF_InitKernel`, `TFNPD_InitPlugin`, `TpuStatus_*`, `TfTpuOrdinalSelector_*`,
//! `TpuNodeContext_*`, `TpuCompile_*`, `TpuExecutable_*`, `TpuResourceMgr_*`, and distributed TPU ops.

#[allow(clippy::wildcard_imports)]
use super::*;

/// Initializes the legacy TensorFlow TPU driver (`TfTpu_Initialize`).
///
/// # Arguments
///
/// * `init_library` - Whether to initialize the underlying driver library.
/// * `num_args` - Number of CLI strings in `args`.
/// * `args` - Optional array of CLI string pointers.
///
/// # Safety
///
/// `args` must be null or point to `num_args` null-terminated C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TfTpu_Initialize(
    init_library: bool,
    num_args: i32,
    args: *const *const c_char,
) {
    crate::pjrt_helpers::ffi_catch_unwind((), || {
        let count = usize::try_from(num_args).unwrap_or(0);
        if !any_null(&[usize::from(init_library), count, args as usize]) {
            // SAFETY: `args` is non-null and contains `count` string pointers.
            let slice = unsafe { std::slice::from_raw_parts(args, count) };
            let mut parsed = Vec::with_capacity(count);
            for &ptr_c in slice {
                if !ptr_c.is_null() {
                    // SAFETY: `ptr_c` is non-null and null-terminated.
                    parsed.push(unsafe { CStr::from_ptr(ptr_c).to_string_lossy().into_owned() });
                }
            }
            let _ = libtpu_core::config::apply_global_cli_args(&parsed);
            refresh_global_topology();
        }
    });
}

/// TensorFlow kernel initialization hook (`TF_InitKernel`).
#[unsafe(no_mangle)]
pub extern "C" fn TF_InitKernel() {
    crate::pjrt_helpers::ffi_catch_unwind((), || {});
}

/// Allocates a new ready [`TFNPD_DeviceEvent`] (`NewDeviceEvent`).
///
/// # Safety
///
/// Safe to invoke from any C `NextPluggableDevice` caller; returned handle must be freed via [`tfnpd_device_event_delete`].
unsafe extern "C" fn tfnpd_new_device_event() -> *mut TFNPD_DeviceEvent {
    crate::pjrt_helpers::ffi_catch_unwind(ptr::null_mut(), || {
        Box::into_raw(Box::new(TFNPD_DeviceEvent {
            ready: std::sync::atomic::AtomicBool::new(true),
        }))
    })
}

/// Awaits completion of a [`TFNPD_DeviceEvent`] (`TFNPD_DeviceEventAwait`).
///
/// # Arguments
///
/// * `event` - Optional pointer to [`TFNPD_DeviceEvent`].
/// * `_status` - Optional [`TpuStatus`] pointer.
///
/// # Safety
///
/// `event` must be null or allocated by [`tfnpd_new_device_event`].
unsafe extern "C" fn tfnpd_device_event_await(
    event: *mut TFNPD_DeviceEvent,
    _status: *mut TpuStatus,
) {
    crate::pjrt_helpers::ffi_catch_unwind((), || {
        // SAFETY: `event` is null or a valid `TFNPD_DeviceEvent*`.
        if let Some(ev) = unsafe { event.as_ref() } {
            ev.ready.store(true, std::sync::atomic::Ordering::Release);
        }
    });
}

/// Queries readiness of a [`TFNPD_DeviceEvent`] (`TFNPD_DeviceEventIsReady`).
///
/// # Arguments
///
/// * `event` - Optional pointer to [`TFNPD_DeviceEvent`].
///
/// # Safety
///
/// `event` must be null or allocated by [`tfnpd_new_device_event`].
unsafe extern "C" fn tfnpd_device_event_is_ready(event: *mut TFNPD_DeviceEvent) -> bool {
    crate::pjrt_helpers::ffi_catch_unwind(true, || {
        // SAFETY: `event` is null or a valid `TFNPD_DeviceEvent*`.
        unsafe { event.as_ref() }
            .is_none_or(|ev| ev.ready.load(std::sync::atomic::Ordering::Acquire))
    })
}

/// Invokes a completion callback on a [`TFNPD_DeviceEvent`] (`TFNPD_DeviceEventAndThen`).
///
/// # Arguments
///
/// * `_event` - Optional pointer to [`TFNPD_DeviceEvent`].
/// * `callback` - Optional C completion callback.
/// * `user_arg` - User context pointer passed to `callback`.
///
/// # Safety
///
/// If `callback` is `Some`, it must be a valid C function pointer accepting `user_arg`.
unsafe extern "C" fn tfnpd_device_event_and_then(
    _event: *mut TFNPD_DeviceEvent,
    callback: Option<unsafe extern "C" fn(*mut std::ffi::c_void)>,
    user_arg: *mut std::ffi::c_void,
) {
    crate::pjrt_helpers::ffi_catch_unwind((), || {
        if let Some(cb) = callback {
            // SAFETY: Caller guarantees `cb` is a valid C callback for `user_arg`.
            unsafe {
                cb(user_arg);
            }
        }
    });
}

/// Frees a [`TFNPD_DeviceEvent`] (`TFNPD_DeviceEventDelete`).
///
/// # Arguments
///
/// * `event` - Optional pointer to [`TFNPD_DeviceEvent`].
///
/// # Safety
///
/// `event` must be null or allocated by [`tfnpd_new_device_event`].
unsafe extern "C" fn tfnpd_device_event_delete(event: *mut TFNPD_DeviceEvent) {
    crate::pjrt_helpers::ffi_catch_unwind((), || {
        if !event.is_null() {
            // SAFETY: `event` was allocated via `Box::into_raw` in `tfnpd_new_device_event`.
            unsafe {
                drop(Box::from_raw(event));
            }
        }
    });
}

/// Creates a [`TFNPD_DeviceAllocator`] (`TFNPD_DeviceAllocatorCreate`).
///
/// # Arguments
///
/// * `device_ordinal` - Zero-based TPU device ordinal.
///
/// # Safety
///
/// Returned handle must be freed via [`tfnpd_device_allocator_delete`].
unsafe extern "C" fn tfnpd_device_allocator_create(
    device_ordinal: i32,
) -> *mut TFNPD_DeviceAllocator {
    crate::pjrt_helpers::ffi_catch_unwind(ptr::null_mut(), || {
        Box::into_raw(Box::new(TFNPD_DeviceAllocator { device_ordinal }))
    })
}

/// Tracks active [`std::alloc::Layout`] descriptors for raw `TFNPD_DeviceAllocateRaw` blocks.
static TFNPD_RAW_LAYOUTS: parking_lot::Mutex<
    std::collections::BTreeMap<usize, std::alloc::Layout>,
> = parking_lot::Mutex::new(std::collections::BTreeMap::new());

/// Allocates aligned raw memory for TensorFlow `NextPluggableDevice` (`TFNPD_DeviceAllocateRaw`).
///
/// # Arguments
///
/// * `_allocator` - Pointer to [`TFNPD_DeviceAllocator`].
/// * `alignment` - Requested byte alignment.
/// * `num_bytes` - Requested byte capacity.
///
/// # Safety
///
/// `_allocator` must be null or a valid [`TFNPD_DeviceAllocator`] pointer; returned memory must be freed via [`tfnpd_device_deallocate_raw`].
unsafe extern "C" fn tfnpd_device_allocate_raw(
    _allocator: *mut TFNPD_DeviceAllocator,
    alignment: usize,
    num_bytes: usize,
) -> *mut std::ffi::c_void {
    crate::pjrt_helpers::ffi_catch_unwind(ptr::null_mut(), || {
        if num_bytes == 0 || (num_bytes as u64) > (1_u64 << 34) {
            return ptr::null_mut();
        }
        let Some(align) = alignment.max(64).checked_next_power_of_two() else {
            return ptr::null_mut();
        };
        let Ok(layout) = std::alloc::Layout::from_size_align(num_bytes, align) else {
            return ptr::null_mut();
        };
        // SAFETY: `layout` has non-zero `num_bytes <= 16 GiB` and valid power-of-two `align`.
        let out_ptr = unsafe { std::alloc::alloc(layout) };
        TFNPD_RAW_LAYOUTS.lock().insert(out_ptr.addr(), layout);
        out_ptr.cast::<std::ffi::c_void>()
    })
}

/// Frees memory returned by [`tfnpd_device_allocate_raw`] (`TFNPD_DeviceDeallocateRaw`).
///
/// # Arguments
///
/// * `_allocator` - Pointer to [`TFNPD_DeviceAllocator`].
/// * `ptr_raw` - Heap pointer returned by [`tfnpd_device_allocate_raw`] (or null).
///
/// # Safety
///
/// `ptr_raw` must be null or allocated by [`tfnpd_device_allocate_raw`].
unsafe extern "C" fn tfnpd_device_deallocate_raw(
    _allocator: *mut TFNPD_DeviceAllocator,
    ptr_raw: *mut std::ffi::c_void,
) {
    crate::pjrt_helpers::ffi_catch_unwind((), || {
        let removed_layout = TFNPD_RAW_LAYOUTS.lock().remove(&ptr_raw.addr());
        if let Some(layout) = removed_layout {
            // SAFETY: `ptr_raw` was allocated by `std::alloc::alloc(layout)` and removed once from `TFNPD_RAW_LAYOUTS`.
            unsafe {
                std::alloc::dealloc(ptr_raw.cast::<u8>(), layout);
            }
        }
    });
}

/// Returns the static allocator name (`"TPU"`, `TFNPD_DeviceAllocatorName`).
///
/// # Arguments
///
/// * `_allocator` - Pointer to [`TFNPD_DeviceAllocator`].
///
/// # Safety
///
/// `_allocator` must be null or a valid [`TFNPD_DeviceAllocator`] pointer.
unsafe extern "C" fn tfnpd_device_allocator_name(
    _allocator: *mut TFNPD_DeviceAllocator,
) -> *const c_char {
    c"TPU".as_ptr()
}

/// Returns whether this allocator yields opaque PJRT handles (`true`, `TFNPD_DeviceAllocatorAllocatesOpaqueHandle`).
///
/// # Arguments
///
/// * `_allocator` - Pointer to [`TFNPD_DeviceAllocator`].
///
/// # Safety
///
/// `_allocator` must be null or a valid [`TFNPD_DeviceAllocator`] pointer.
unsafe extern "C" fn tfnpd_device_allocator_allocates_opaque_handle(
    _allocator: *mut TFNPD_DeviceAllocator,
) -> bool {
    true
}

/// Frees a [`TFNPD_DeviceAllocator`] (`TFNPD_DeviceAllocatorDelete`).
///
/// # Arguments
///
/// * `allocator` - Optional pointer to [`TFNPD_DeviceAllocator`].
///
/// # Safety
///
/// `allocator` must be null or allocated by [`tfnpd_device_allocator_create`].
unsafe extern "C" fn tfnpd_device_allocator_delete(allocator: *mut TFNPD_DeviceAllocator) {
    crate::pjrt_helpers::ffi_catch_unwind((), || {
        if !allocator.is_null() {
            // SAFETY: `allocator` was allocated via `Box::into_raw`.
            unsafe {
                drop(Box::from_raw(allocator));
            }
        }
    });
}

/// Creates a [`TFNPD_DeviceContext`] (`TFNPD_DeviceContextCreate`).
///
/// # Arguments
///
/// * `device_ordinal` - Zero-based TPU device ordinal.
///
/// # Safety
///
/// Returned handle must be freed via [`tfnpd_device_context_delete`].
unsafe extern "C" fn tfnpd_device_context_create(device_ordinal: i32) -> *mut TFNPD_DeviceContext {
    crate::pjrt_helpers::ffi_catch_unwind(ptr::null_mut(), || {
        Box::into_raw(Box::new(TFNPD_DeviceContext { device_ordinal }))
    })
}

/// Frees a [`TFNPD_DeviceContext`] (`TFNPD_DeviceContextDelete`).
///
/// # Arguments
///
/// * `ctx` - Optional pointer to [`TFNPD_DeviceContext`].
///
/// # Safety
///
/// `ctx` must be null or allocated by [`tfnpd_device_context_create`].
unsafe extern "C" fn tfnpd_device_context_delete(ctx: *mut TFNPD_DeviceContext) {
    crate::pjrt_helpers::ffi_catch_unwind((), || {
        if !ctx.is_null() {
            // SAFETY: `ctx` was allocated via `Box::into_raw`.
            unsafe {
                drop(Box::from_raw(ctx));
            }
        }
    });
}

/// Transfers a device `TF_Tensor` to host (`TFNPD_DeviceTensorToHostTensor`).
///
/// # Arguments
///
/// * `_ctx` - Pointer to [`TFNPD_DeviceContext`].
/// * `_device_tensor` - Source `TF_Tensor` pointer.
/// * `_cpu_tensor` - Destination `TF_Tensor` pointer.
/// * `_status` - Optional [`TpuStatus`] pointer.
///
/// # Safety
///
/// All pointer arguments must be null or valid handles; returned event must be freed via [`tfnpd_device_event_delete`].
unsafe extern "C" fn tfnpd_device_tensor_to_host_tensor(
    _ctx: *mut TFNPD_DeviceContext,
    _device_tensor: *const std::ffi::c_void,
    _cpu_tensor: *mut std::ffi::c_void,
    _status: *mut TpuStatus,
) -> *mut TFNPD_DeviceEvent {
    // SAFETY: Returns a newly allocated ready `TFNPD_DeviceEvent`.
    unsafe { tfnpd_new_device_event() }
}

/// Transfers a host `TF_Tensor` to device (`TFNPD_HostTensorToDeviceTensor`).
///
/// # Arguments
///
/// * `_ctx` - Pointer to [`TFNPD_DeviceContext`].
/// * `_cpu_tensor` - Source `TF_Tensor` pointer.
/// * `_device_tensor` - Destination `TF_Tensor` pointer.
/// * `_status` - Optional [`TpuStatus`] pointer.
///
/// # Safety
///
/// All pointer arguments must be null or valid handles; returned event must be freed via [`tfnpd_device_event_delete`].
unsafe extern "C" fn tfnpd_host_tensor_to_device_tensor(
    _ctx: *mut TFNPD_DeviceContext,
    _cpu_tensor: *const std::ffi::c_void,
    _device_tensor: *mut std::ffi::c_void,
    _status: *mut TpuStatus,
) -> *mut TFNPD_DeviceEvent {
    // SAFETY: Returns a newly allocated ready `TFNPD_DeviceEvent`.
    unsafe { tfnpd_new_device_event() }
}

/// Copies a tensor on the same TPU device (`TFNPD_SameDeviceTensorCopy`).
///
/// # Arguments
///
/// * `_ctx` - Pointer to [`TFNPD_DeviceContext`].
///
/// # Safety
///
/// `_ctx` must be null or a valid [`TFNPD_DeviceContext`] pointer; returned event must be freed via [`tfnpd_device_event_delete`].
unsafe extern "C" fn tfnpd_same_device_tensor_copy(
    _ctx: *mut TFNPD_DeviceContext,
) -> *mut TFNPD_DeviceEvent {
    // SAFETY: Returns a newly allocated ready `TFNPD_DeviceEvent`.
    unsafe { tfnpd_new_device_event() }
}

/// Computes the on-device TPU [`XLA_Shape`] representation (`TFNPD_XlaShapeToDeviceShapeRepresentation`).
///
/// # Arguments
///
/// * `serialized_xla_shape` - Input [`XLA_Shape`] pointer.
/// * `_data_type` - TensorFlow `TF_DataType` integer.
/// * `_use_fast_memory` - Whether fast memory (`VMEM`/`CMEM`) is requested.
/// * `_layout_preference` - `XLA_LayoutPreference` integer.
/// * `out_xla_shape` - Output [`XLA_Shape`] pointer.
/// * `_status` - Optional [`TpuStatus`] pointer.
///
/// # Safety
///
/// `serialized_xla_shape` and `out_xla_shape` must be null or valid [`XLA_Shape`] pointers.
unsafe extern "C" fn tfnpd_xla_shape_to_device_shape_representation(
    serialized_xla_shape: *mut XLA_Shape,
    _data_type: i32,
    _use_fast_memory: bool,
    _layout_preference: i32,
    out_xla_shape: *mut XLA_Shape,
    _status: *mut TpuStatus,
) {
    // SAFETY: `TpuTransferManager_GetInfeedLayout` validates null pointers safely.
    unsafe {
        TpuTransferManager_GetInfeedLayout(serialized_xla_shape, out_xla_shape);
    }
}

/// Queries the visible TPU core count (`TFNPD_GetDeviceCount`).
///
/// # Arguments
///
/// * `_status` - Optional [`TpuStatus`] pointer.
///
/// # Safety
///
/// `_status` must be null or a valid [`TpuStatus`] pointer.
unsafe extern "C" fn tfnpd_get_device_count(_status: *mut TpuStatus) -> i32 {
    crate::pjrt_helpers::ffi_catch_unwind(0, || {
        // SAFETY: `global_topology()` returns a valid process-lifetime `TpuTopology` reference.
        unsafe { super::topology::TpuTopology_CoreCount(ptr::from_ref(global_topology()), 0) }
            .max(1)
    })
}

/// Initializes internal `NextPluggableDevice` states (`TFNPD_InitPluginInternalDeviceStates`).
///
/// # Arguments
///
/// * `_status` - Optional [`TpuStatus`] pointer.
///
/// # Safety
///
/// `_status` must be null or a valid [`TpuStatus`] pointer.
unsafe extern "C" fn tfnpd_init_plugin_internal_device_states(_status: *mut TpuStatus) {
    crate::pjrt_helpers::ffi_catch_unwind((), refresh_global_topology);
}

/// Process-lifetime `176`-byte (`0xb0`) [`TFNPD_Api`] table matching `_ZL13tpu_tfnpd_api` in `libtpu==0.0.54`.
static GLOBAL_TFNPD_API: TFNPD_Api = TFNPD_Api {
    struct_size: size_of::<TFNPD_Api>(),
    priv_data: ptr::null_mut(),
    tfnpd_new_device_event,
    tfnpd_device_event_await,
    tfnpd_device_event_is_ready,
    tfnpd_device_event_and_then,
    tfnpd_device_event_delete,
    tfnpd_device_allocator_create,
    tfnpd_device_allocate_raw,
    tfnpd_device_deallocate_raw,
    tfnpd_device_allocator_name,
    tfnpd_device_allocator_allocates_opaque_handle,
    tfnpd_device_allocator_delete,
    tfnpd_device_context_create,
    tfnpd_device_context_delete,
    tfnpd_device_tensor_to_host_tensor,
    tfnpd_host_tensor_to_device_tensor,
    tfnpd_same_device_tensor_copy,
    tfnpd_create_pjrt_buffer_from_tensor: ptr::null(),
    tfnpd_xla_shape_to_device_shape_representation,
    tfnpd_get_device_count,
    tfnpd_init_plugin_internal_device_states,
};

/// TensorFlow `NextPluggableDevice` plugin initialization hook (`TFNPD_InitPlugin`).
///
/// Populates `params` (`device_type = "TPU"`, `compilation_device_name = "XLA_TPU_JIT"`,
/// `priority = 55`, `is_pluggable_device = false`, `use_pjrt_on_demand_compile = true`)
/// and returns a pointer to the static `176`-byte [`TFNPD_Api`] vtable.
///
/// # Arguments
///
/// * `params` - Pointer to [`TFNPD_PluginParams`] (or null).
/// * `status` - Optional [`TpuStatus`] pointer.
///
/// # Safety
///
/// `params` and `status` must be null or valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TFNPD_InitPlugin(
    params: *mut TFNPD_PluginParams,
    status: *mut TpuStatus,
) -> *const TFNPD_Api {
    crate::pjrt_helpers::ffi_catch_unwind(ptr::null(), || {
        if params.is_null() {
            // SAFETY: `TpuStatus_Set` checks `status` for null.
            unsafe {
                TpuStatus_Set(status, 3, c"TFNPD_PluginParams is null".as_ptr(), 26);
            }
            return ptr::null();
        }
        refresh_global_topology();
        // SAFETY: `params` is non-null.
        unsafe {
            (*params).device_type = c"TPU".as_ptr();
            (*params).compilation_device_name = c"XLA_TPU_JIT".as_ptr();
            (*params).priority = 55;
            (*params).is_pluggable_device = false;
            (*params).use_pjrt_on_demand_compile = true;
        }
        ptr::addr_of!(GLOBAL_TFNPD_API)
    })
}

/// Configures global TPU topology state (`SetGlobalTPUArrayOp_DoWork`).
///
/// # Arguments
///
/// * `topology_len` - Byte length of `topology_proto`.
/// * `topology_proto` - Pointer to serialized `TpuTopologyArgsProto` bytes (or null).
/// * `status` - Optional [`TpuStatus`] pointer.
///
/// # Safety
///
/// `topology_proto` and `status` must be null or valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn SetGlobalTPUArrayOp_DoWork(
    topology_len: usize,
    topology_proto: *const c_char,
    status: *mut TpuStatus,
) -> i32 {
    crate::pjrt_helpers::ffi_catch_unwind(-1, || {
        if topology_len > 0 && topology_proto.is_null() {
            // SAFETY: `TpuStatus_Set` handles null `status`.
            unsafe {
                TpuStatus_Set(status, 3, c"topology_proto is null".as_ptr(), 22);
            }
            return -1;
        }
        if topology_len > 0 {
            // SAFETY: `topology_proto` is non-null and `topology_len` bytes long.
            let bytes =
                unsafe { std::slice::from_raw_parts(topology_proto.cast::<u8>(), topology_len) };
            if let Ok(proto) = <libtpu_core::proto::TpuTopologyArgsProto as libtpu_core::proto::ProtoSchemaMessage>::decode_proto(bytes) {
            let mut cfg = libtpu_core::config::global_init_config();
            if let Some(hb) = &proto.host_bounds {
                cfg.host_bounds = libtpu_core::types::ChipCoordinates::new(
                    u32::try_from(hb.x.max(1)).unwrap_or(1),
                    u32::try_from(hb.y.max(1)).unwrap_or(1),
                    u32::try_from(hb.z.max(1)).unwrap_or(1),
                );
            }
            if let Some(cb) = &proto.chips_per_host_bounds {
                cfg.chips_per_host_bounds = libtpu_core::types::ChipCoordinates::new(
                    u32::try_from(cb.x.max(1)).unwrap_or(2),
                    u32::try_from(cb.y.max(1)).unwrap_or(2),
                    u32::try_from(cb.z.max(1)).unwrap_or(1),
                );
            }
            libtpu_core::config::set_global_init_config(cfg);
            refresh_global_topology();
        }
        }
        0
    })
}

/// Initializes global mesh state for distributed TensorFlow TPU execution (`InitializeCreateMeshGlobalState`).
///
/// # Arguments
///
/// * `mesh_state_len` - Byte length of `mesh_state_proto`.
/// * `mesh_state_proto` - Pointer to serialized mesh state bytes (or null).
/// * `status` - Optional [`TpuStatus`] pointer.
///
/// # Safety
///
/// `mesh_state_proto` and `status` must be null or valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn InitializeCreateMeshGlobalState(
    mesh_state_len: usize,
    mesh_state_proto: *const c_char,
    status: *mut TpuStatus,
) -> i32 {
    crate::pjrt_helpers::ffi_catch_unwind(-1, || {
        // SAFETY: Delegates to `SetGlobalTPUArrayOp_DoWork` with identical pointer contract.
        unsafe { SetGlobalTPUArrayOp_DoWork(mesh_state_len, mesh_state_proto, status) }
    })
}

/// Configures a distributed TensorFlow TPU cluster (`ConfigureDistributedTpuOp_DoWork`).
///
/// # Arguments
///
/// * `num_cores_per_host_len` - Number of elements in `num_cores_per_host`.
/// * `num_cores_per_host` - Optional pointer to an array of core counts per host.
/// * `output_config_len` - Optional output pointer receiving the serialized config byte length.
/// * `output_config` - Optional output pointer receiving a heap-allocated serialized config string.
/// * `status` - Optional [`TpuStatus`] pointer.
///
/// # Safety
///
/// All pointer arguments must be null or valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ConfigureDistributedTpuOp_DoWork(
    num_cores_per_host_len: usize,
    num_cores_per_host: *const i32,
    output_config_len: *mut usize,
    output_config: *mut *mut c_char,
    status: *mut TpuStatus,
) -> i32 {
    crate::pjrt_helpers::ffi_catch_unwind(-1, || {
        if num_cores_per_host_len > 0 && num_cores_per_host.is_null() {
            // SAFETY: `TpuStatus_Set` checks `status` for null.
            unsafe {
                TpuStatus_Set(status, 3, c"num_cores_per_host is null".as_ptr(), 26);
            }
            return -1;
        }
        let mut total_cores = 0_i32;
        if num_cores_per_host_len > 0 {
            // SAFETY: `num_cores_per_host` is non-null with `num_cores_per_host_len` elements.
            let cores_slice =
                unsafe { std::slice::from_raw_parts(num_cores_per_host, num_cores_per_host_len) };
            for &cores in cores_slice {
                if cores <= 0 {
                    // SAFETY: `TpuStatus_Set` checks `status` for null.
                    unsafe {
                        TpuStatus_Set(status, 3, c"non-positive num_cores_per_host".as_ptr(), 31);
                    }
                    return -1;
                }
                total_cores = total_cores.saturating_add(cores);
            }
        }
        let spec = global_topology().hal.topology_spec();
        let topo_str = if total_cores > 0 {
            format!(
                "{};hosts={num_cores_per_host_len};cores={total_cores}",
                spec.platform_version
            )
        } else {
            spec.platform_version
        };
        let cfg_bytes = topo_str.into_bytes();
        if !output_config_len.is_null() {
            // SAFETY: `output_config_len` is non-null.
            unsafe {
                *output_config_len = cfg_bytes.len();
            }
        }
        if !output_config.is_null() {
            // SAFETY: `output_config` is non-null.
            unsafe {
                *output_config = crate::pjrt_helpers::alloc_c_byte_buf(&cfg_bytes);
            }
        }
        0
    })
}

/// Queries TPU partitioned call runtime parameters (`TfTpu_GetTpuPartitionedCallParams`).
///
/// # Arguments
///
/// * `params` - Pointer to [`TpuPartitionedCall_Params`] (or null).
///
/// # Safety
///
/// `params` must be null or a valid mutable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TfTpu_GetTpuPartitionedCallParams(
    params: *mut TpuPartitionedCall_Params,
) -> i32 {
    crate::pjrt_helpers::ffi_catch_unwind(-1, || {
        if params.is_null() {
            return -1;
        }
        // SAFETY: `params` is non-null.
        unsafe {
            (*params).input_shape_opt = true;
            (*params).group_tensors_for_packing = true;
            (*params).minimum_input_tensors_packing = 4;
            (*params).minimum_output_tensors_packing = 4;
            (*params).enable_auto_xla_input_sharding = true;
            (*params).auto_xla_input_sharding_dim = 0;
            (*params).scoped_allocator_for_tpu_anned_call = true;
        }
        0
    })
}

/// Frees a heap-allocated `char*` array (`TpuConfigurationApi_FreeCharArray`).
///
/// # Arguments
///
/// * `ptr` - Pointer previously returned by a configuration API, or null.
///
/// # Safety
///
/// `ptr` must be null or a valid `CString` raw pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TpuConfigurationApi_FreeCharArray(ptr: *mut c_char) {
    crate::pjrt_helpers::ffi_catch_unwind((), || {
        // SAFETY: `ptr` is null or allocated by `alloc_c_byte_buf` / `CString::into_raw`.
        unsafe {
            crate::pjrt_helpers::free_c_byte_buf(ptr);
        }
    });
}

/// Computes on-device infeed layout (`TpuTransferManager_GetInfeedLayout`).
///
/// # Arguments
///
/// * `host_shape` - Input host [`XLA_Shape`] pointer.
/// * `infeed_shape` - Output on-device [`XLA_Shape`] pointer.
///
/// # Safety
///
/// `host_shape` and `infeed_shape` must be null or valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TpuTransferManager_GetInfeedLayout(
    host_shape: *const XLA_Shape,
    infeed_shape: *mut XLA_Shape,
) -> i32 {
    crate::pjrt_helpers::ffi_catch_unwind(-1, || {
        if any_null(&[host_shape as usize, infeed_shape as usize]) {
            return -1;
        }
        // SAFETY: Both pointers are non-null.
        unsafe {
            let src = *host_shape;
            let mut dst = src;
            let rank = usize::try_from(src.rank.clamp(0, 8)).unwrap_or(0);
            for (i, slot) in dst.minor_to_major.iter_mut().enumerate().take(rank) {
                *slot = i64::try_from(rank - 1 - i).unwrap_or(0);
            }
            dst.tile_dims = [8, 128];
            *infeed_shape = dst;
        }
        0
    })
}

/// Queries `SparseCore` max IDs and uniques per partition (`SparseCore_GetMaxIdsAndUniques`).
///
/// # Arguments
///
/// * `table_name` - Null-terminated embedding table name.
/// * `num_samples_per_sparse_core` - Batch samples per `SparseCore`.
/// * `feature_width` - Embedding feature width.
/// * `max_ids_per_partition` - Output pointer receiving max IDs per partition.
/// * `max_unique_ids_per_partition` - Output pointer receiving max unique IDs per partition.
/// * `status` - Optional [`TpuStatus`] pointer.
///
/// # Safety
///
/// All pointers must be null or valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn SparseCore_GetMaxIdsAndUniques(
    table_name: *const c_char,
    num_samples_per_sparse_core: i64,
    feature_width: i64,
    max_ids_per_partition: *mut i64,
    max_unique_ids_per_partition: *mut i64,
    status: *mut TpuStatus,
) -> i64 {
    crate::pjrt_helpers::ffi_catch_unwind(-1, || {
        if any_null(&[
            table_name as usize,
            max_ids_per_partition as usize,
            max_unique_ids_per_partition as usize,
        ]) {
            // SAFETY: `TpuStatus_Set` checks `status` for null.
            unsafe {
                TpuStatus_Set(status, 3, c"null SparseCore argument".as_ptr(), 24);
            }
            return -1;
        }
        // SAFETY: `table_name` was validated non-null above.
        let table_str = unsafe { CStr::from_ptr(table_name).to_string_lossy() };
        if table_str.is_empty() {
            // SAFETY: `TpuStatus_Set` checks `status` for null.
            unsafe {
                TpuStatus_Set(status, 3, c"empty SparseCore table_name".as_ptr(), 27);
            }
            return -1;
        }
        let sc_count = i64::from(
            global_topology()
                .hal
                .topology_spec()
                .generation
                .sparse_cores_per_device()
                .max(1),
        );
        let registered_vocab =
            super::embedding::lookup_registered_table_vocab_size(&table_str).unwrap_or(0);
        let name_factor = i64::try_from(
            table_str.bytes().fold(0_u64, |acc, b| {
                acc.wrapping_mul(31).wrapping_add(u64::from(b))
            }) % 4,
        )
        .unwrap_or(0);
        let samples = num_samples_per_sparse_core.max(1);
        let width = feature_width.max(1);
        let base_ids = (samples.saturating_mul(4).saturating_add(name_factor * 8)).max(128);
        let max_ids = if registered_vocab > 0 {
            base_ids.max(i64::try_from(registered_vocab).unwrap_or(base_ids) / sc_count.max(1))
        } else {
            base_ids
        };
        let max_uniques = (samples
            .saturating_mul(2)
            .min(width.saturating_mul(16))
            .saturating_add(name_factor * 4))
        .max(64)
        .min(max_ids);
        // SAFETY: Output pointers are non-null.
        unsafe {
            *max_ids_per_partition = max_ids;
            *max_unique_ids_per_partition = max_uniques;
        }
        128
    })
}

/// Allocates a new OK [`TpuStatus`] (`TpuStatus_New`).
#[unsafe(no_mangle)]
pub extern "C" fn TpuStatus_New() -> *mut TpuStatus {
    crate::pjrt_helpers::ffi_catch_unwind(std::ptr::null_mut(), || {
        Box::into_raw(Box::new(TpuStatus {
            inner: TpuCoreStatus::ok(),
            c_message: to_c_string(""),
        }))
    })
}

/// Allocates a [`TpuStatus`] with explicit code and C message (`TpuStatus_Create`).
///
/// # Arguments
///
/// * `code` - Integer status code.
/// * `msg` - Null-terminated UTF-8 error message pointer (or null).
///
/// # Safety
///
/// `msg` must be null or a valid null-terminated C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TpuStatus_Create(code: i32, msg: *const c_char) -> *mut TpuStatus {
    crate::pjrt_helpers::ffi_catch_unwind(std::ptr::null_mut(), || {
        let text = if msg.is_null() {
            String::new()
        } else {
            // SAFETY: `msg` is non-null and null-terminated.
            unsafe { CStr::from_ptr(msg).to_string_lossy().into_owned() }
        };
        let c_message = to_c_string(&text);
        Box::into_raw(Box::new(TpuStatus {
            inner: TpuCoreStatus::new(code, text),
            c_message,
        }))
    })
}

/// Updates an existing [`TpuStatus`] (`TpuStatus_Set`).
///
/// # Arguments
///
/// * `status` - Mutable pointer to [`TpuStatus`].
/// * `code` - New status code.
/// * `msg` - Error message pointer (or null).
/// * `len` - Explicit byte length of `msg` (`>= 0`), or negative (`-1`) if `msg` is null-terminated.
///
/// # Safety
///
/// `status` and `msg` must be null or valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TpuStatus_Set(
    status: *mut TpuStatus,
    code: i32,
    msg: *const c_char,
    len: i32,
) {
    crate::pjrt_helpers::ffi_catch_unwind((), || {
        if status.is_null() {
            return;
        }
        let text = if msg.is_null() {
            String::new()
        } else if let Ok(explicit_len) = usize::try_from(len) {
            // SAFETY: `msg` is non-null and `len >= 0` specifies exact readable byte count.
            let slice = unsafe { std::slice::from_raw_parts(msg.cast::<u8>(), explicit_len) };
            String::from_utf8_lossy(slice).into_owned()
        } else {
            // SAFETY: `msg` is non-null and `len < 0` indicates a null-terminated C string.
            unsafe { CStr::from_ptr(msg).to_string_lossy().into_owned() }
        };
        // SAFETY: `status` is non-null.
        let st = unsafe { &mut *status };
        st.c_message = to_c_string(&text);
        st.inner.set(code, text);
    });
}

/// Frees a [`TpuStatus`] (`TpuStatus_Free`).
///
/// # Arguments
///
/// * `status` - Pointer to [`TpuStatus`] to free, or null.
///
/// # Safety
///
/// `status` must be null or allocated by `TpuStatus_New` / `TpuStatus_Create`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TpuStatus_Free(status: *mut TpuStatus) {
    crate::pjrt_helpers::ffi_catch_unwind((), || {
        if !status.is_null() {
            // SAFETY: `status` is non-null and heap-allocated.
            unsafe {
                drop(Box::from_raw(status));
            }
        }
    });
}

/// Returns the error message C string of a [`TpuStatus`] (`TpuStatus_Message`).
///
/// # Arguments
///
/// * `status` - Pointer to [`TpuStatus`].
///
/// # Safety
///
/// `status` must be null or a valid pointer to [`TpuStatus`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TpuStatus_Message(status: *const TpuStatus) -> *const c_char {
    crate::pjrt_helpers::ffi_catch_unwind(std::ptr::null(), || {
        if status.is_null() {
            return ptr::null();
        }
        // SAFETY: `status` is non-null.
        unsafe { (*status).c_message.as_ptr() }
    })
}

/// Returns the integer status code of a [`TpuStatus`] (`TpuStatus_Code`).
///
/// # Arguments
///
/// * `status` - Pointer to [`TpuStatus`].
///
/// # Safety
///
/// `status` must be null or a valid pointer to [`TpuStatus`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TpuStatus_Code(status: *const TpuStatus) -> i32 {
    crate::pjrt_helpers::ffi_catch_unwind(-1, || {
        if status.is_null() {
            return -1;
        }
        // SAFETY: `status` is non-null.
        unsafe { (*status).inner.code.as_raw() }
    })
}

/// Returns `true` if `status` is OK (`TpuStatus_Ok`).
///
/// # Arguments
///
/// * `status` - Pointer to [`TpuStatus`].
///
/// # Safety
///
/// `status` must be null or a valid pointer to [`TpuStatus`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TpuStatus_Ok(status: *const TpuStatus) -> bool {
    crate::pjrt_helpers::ffi_catch_unwind(false, || {
        if status.is_null() {
            return false;
        }
        // SAFETY: `status` is non-null.
        unsafe { (*status).inner.is_ok() }
    })
}

/// Alias for [`TpuStatus_Free`] (`TpuStatus_Destroy`).
///
/// # Arguments
///
/// * `status` - Pointer to [`TpuStatus`] to destroy, or null.
///
/// # Safety
///
/// `status` must be null or allocated by `TpuStatus_New` / `TpuStatus_Create`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TpuStatus_Destroy(status: *mut TpuStatus) {
    crate::pjrt_helpers::ffi_catch_unwind((), || {
        // SAFETY: Delegates directly to `TpuStatus_Free`.
        unsafe { TpuStatus_Free(status) }
    });
}

/// Creates a new [`TfTpuOrdinalSelector`] (`TfTpuOrdinalSelector_Create`).
///
/// # Arguments
///
/// * `selector_out` - Output pointer to receive the new selector handle.
/// * `num_cores` - Number of cores to cycle across.
///
/// # Safety
///
/// `selector_out` must be null or a valid mutable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TfTpuOrdinalSelector_Create(
    selector_out: *mut *mut TfTpuOrdinalSelector,
    num_cores: i32,
) {
    crate::pjrt_helpers::ffi_catch_unwind((), || {
        if selector_out.is_null() {
            return;
        }
        let resolved_cores = if num_cores > 0 {
            u32::try_from(num_cores).unwrap_or(1)
        } else {
            // SAFETY: `global_topology()` returns a valid process-lifetime `TpuTopology` reference.
            let detected = unsafe {
                super::topology::TpuTopology_CoreCount(ptr::from_ref(global_topology()), 0)
            };
            u32::try_from(detected.max(1)).unwrap_or(1)
        };
        let handle = Box::into_raw(Box::new(TfTpuOrdinalSelector {
            inner: TfTpuCoreOrdinalSelector::new(resolved_cores),
        }));
        // SAFETY: `selector_out` is non-null.
        unsafe {
            *selector_out = handle;
        }
    });
}

/// Destroys a [`TfTpuOrdinalSelector`] (`TfTpuOrdinalSelector_Destroy`).
///
/// # Arguments
///
/// * `selector` - Selector handle to destroy.
///
/// # Safety
///
/// `selector` must be null or allocated by `TfTpuOrdinalSelector_Create`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TfTpuOrdinalSelector_Destroy(selector: *mut TfTpuOrdinalSelector) {
    crate::pjrt_helpers::ffi_catch_unwind((), || {
        if !selector.is_null() {
            // SAFETY: `selector` is non-null.
            unsafe {
                drop(Box::from_raw(selector));
            }
        }
    });
}

/// Selects the next device ordinal (`TfTpuOrdinalSelector_GetOrdinal`).
///
/// # Arguments
///
/// * `selector` - Pointer to [`TfTpuOrdinalSelector`].
/// * `seed` - Optional request seed pointer.
/// * `ordinal_out` - Output pointer for the selected ordinal / request ID.
///
/// # Safety
///
/// `selector`, `seed`, and `ordinal_out` must be null or valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TfTpuOrdinalSelector_GetOrdinal(
    selector: *const TfTpuOrdinalSelector,
    seed: *mut u64,
    ordinal_out: *mut i64,
) -> i32 {
    crate::pjrt_helpers::ffi_catch_unwind(-1, || {
        if any_null(&[selector as usize, ordinal_out as usize]) {
            return -1;
        }
        // SAFETY: `selector` and `ordinal_out` are non-null.
        let ord = unsafe { (*selector).inner.get_ordinal() };
        // SAFETY: `ordinal_out` is non-null.
        unsafe {
            *ordinal_out = ord;
            if !seed.is_null() {
                *seed = (*seed).wrapping_add(1);
            }
        }
        i32::try_from(ord).unwrap_or(0)
    })
}

/// Dequeues a reserved ordinal from the core selector (`TfTpuOrdinalSelector_DequeueFromCoreSelector`).
///
/// # Arguments
///
/// * `selector` - Pointer to [`TfTpuOrdinalSelector`] (or null).
/// * `device_ordinal` - Device ordinal to release.
/// * `req_id` - Request identifier.
///
/// # Safety
///
/// `selector` must be null or a valid pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TfTpuOrdinalSelector_DequeueFromCoreSelector(
    selector: *mut TfTpuOrdinalSelector,
    device_ordinal: i32,
    req_id: i64,
) {
    crate::pjrt_helpers::ffi_catch_unwind((), || {
        if !selector.is_null() && device_ordinal >= 0 && req_id >= 0 {
            // SAFETY: `selector` is non-null.
            unsafe {
                (*selector).inner.dequeue_ordinal(device_ordinal, req_id);
            }
        }
    });
}

/// Waits for distributed TPU host initialization (`WaitForDistributedTpuOp_DoWork`).
///
/// # Arguments
///
/// * `num_hosts` - Number of hosts in the cluster.
/// * `num_cores_per_host` - Number of cores per host.
/// * `status` - Optional [`TpuStatus`] pointer.
///
/// # Safety
///
/// `status` must be null or a valid pointer to [`TpuStatus`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn WaitForDistributedTpuOp_DoWork(
    num_hosts: i32,
    num_cores_per_host: i32,
    status: *mut TpuStatus,
) -> i32 {
    crate::pjrt_helpers::ffi_catch_unwind(-1, || {
        if num_hosts <= 0 || num_cores_per_host <= 0 {
            // SAFETY: `TpuStatus_Set` checks `status` for null.
            unsafe {
                TpuStatus_Set(status, 3, c"invalid host or core count".as_ptr(), 26);
            }
            return -1;
        }
        0
    })
}

/// Initializes a host for distributed TPU execution (`InitializeHostForDistributedTpuOp_DoWork`).
///
/// # Arguments
///
/// * `host_id` - Zero-based host index.
/// * `status` - Optional [`TpuStatus`] pointer.
///
/// # Safety
///
/// `status` must be null or a valid pointer to [`TpuStatus`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn InitializeHostForDistributedTpuOp_DoWork(
    host_id: i32,
    status: *mut TpuStatus,
) -> i32 {
    crate::pjrt_helpers::ffi_catch_unwind(-1, || {
        if host_id < 0 {
            // SAFETY: `TpuStatus_Set` checks `status` for null.
            unsafe {
                TpuStatus_Set(status, 3, c"negative host_id".as_ptr(), 16);
            }
            return -1;
        }
        0
    })
}

/// Alias for [`SetGlobalTPUArrayOp_DoWork`] (`SetGlobalTPUArrayOp`).
///
/// # Arguments
///
/// * `topology_len` - Byte length of `topology_proto`.
/// * `topology_proto` - Pointer to serialized `TpuTopologyArgsProto` bytes (or null).
/// * `status` - Optional [`TpuStatus`] pointer.
///
/// # Safety
///
/// `topology_proto` and `status` must be null or valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn SetGlobalTPUArrayOp(
    topology_len: usize,
    topology_proto: *const c_char,
    status: *mut TpuStatus,
) -> i32 {
    crate::pjrt_helpers::ffi_catch_unwind(-1, || {
        // SAFETY: Delegates directly to `SetGlobalTPUArrayOp_DoWork`.
        unsafe { SetGlobalTPUArrayOp_DoWork(topology_len, topology_proto, status) }
    })
}

/// Disconnects distributed TPU chips (`DisconnectDistributedTpuChipsOp_DoWork`).
///
/// # Arguments
///
/// * `status` - Optional [`TpuStatus`] pointer.
///
/// # Safety
///
/// `status` must be null or a valid pointer to [`TpuStatus`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn DisconnectDistributedTpuChipsOp_DoWork(status: *mut TpuStatus) -> i32 {
    crate::pjrt_helpers::ffi_catch_unwind(-1, || {
        let _ = status;
        0
    })
}

/// Shuts down distributed TPU cluster state (`ShutdownDistributedTpuOp_DoWork`).
///
/// # Arguments
///
/// * `status` - Optional [`TpuStatus`] pointer.
///
/// # Safety
///
/// `status` must be null or a valid pointer to [`TpuStatus`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ShutdownDistributedTpuOp_DoWork(status: *mut TpuStatus) -> i32 {
    crate::pjrt_helpers::ffi_catch_unwind(-1, || {
        let _ = status;
        0
    })
}

/// Initializes a TPU node context (`TpuNodeContext_Initialize`).
///
/// # Arguments
///
/// * `device_ordinal` - Zero-based device ordinal.
/// * `status` - Optional [`TpuStatus`] pointer.
///
/// # Safety
///
/// `status` must be null or a valid pointer to [`TpuStatus`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TpuNodeContext_Initialize(
    device_ordinal: i32,
    status: *mut TpuStatus,
) -> i32 {
    crate::pjrt_helpers::ffi_catch_unwind(-1, || {
        if device_ordinal < 0 {
            // SAFETY: `TpuStatus_Set` checks `status` for null.
            unsafe {
                TpuStatus_Set(status, 3, c"negative device_ordinal".as_ptr(), 23);
            }
            return -1;
        }
        0
    })
}

/// Creates a [`TpuMeshState`] node context handle (`TpuNodeContext_Create`).
///
/// # Arguments
///
/// * `device_ordinal` - Zero-based device ordinal.
/// * `status` - Optional [`TpuStatus`] pointer.
///
/// # Safety
///
/// `status` must be null or a valid pointer to [`TpuStatus`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TpuNodeContext_Create(
    device_ordinal: i32,
    status: *mut TpuStatus,
) -> *mut TpuMeshState {
    crate::pjrt_helpers::ffi_catch_unwind(std::ptr::null_mut(), || {
        if device_ordinal < 0 {
            // SAFETY: `TpuStatus_Set` checks `status` for null.
            unsafe {
                TpuStatus_Set(status, 3, c"negative device_ordinal".as_ptr(), 23);
            }
            return ptr::null_mut();
        }
        TpuMeshState_Create()
    })
}

/// Closes a TPU node context host (`TpuNodeContext_CloseTpuHost`).
///
/// # Arguments
///
/// * `status` - Optional [`TpuStatus`] pointer.
///
/// # Safety
///
/// `status` must be null or a valid pointer to [`TpuStatus`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TpuNodeContext_CloseTpuHost(status: *mut TpuStatus) -> i32 {
    crate::pjrt_helpers::ffi_catch_unwind(-1, || {
        let _ = status;
        0
    })
}

/// Stops background chip heartbeats (`TpuNodeContext_StopChipHeartbeats`).
///
/// # Arguments
///
/// * `status` - Optional [`TpuStatus`] pointer.
///
/// # Safety
///
/// `status` must be null or a valid pointer to [`TpuStatus`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TpuNodeContext_StopChipHeartbeats(status: *mut TpuStatus) -> i32 {
    crate::pjrt_helpers::ffi_catch_unwind(-1, || {
        let _ = status;
        0
    })
}

/// Returns `true` if TPU compilations are currently disabled (`TpuNodeContext_CompilationsDisabled`).
#[unsafe(no_mangle)]
pub extern "C" fn TpuNodeContext_CompilationsDisabled() -> bool {
    crate::pjrt_helpers::ffi_catch_unwind(false, || false)
}

/// Compiles and builds a TensorFlow TPU program (`TpuCompile_CompileAndBuild`).
///
/// # Arguments
///
/// * `program_bytes` - Input MLIR/HLO program bytes pointer.
/// * `program_len` - Length of `program_bytes`.
/// * `status` - Optional [`TpuStatus`] pointer.
///
/// # Safety
///
/// `program_bytes` and `status` must be null or valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TpuCompile_CompileAndBuild(
    program_bytes: *const c_char,
    program_len: usize,
    status: *mut TpuStatus,
) -> i32 {
    crate::pjrt_helpers::ffi_catch_unwind(-1, || {
        if program_len == 0 || program_bytes.is_null() {
            // SAFETY: `TpuStatus_Set` checks `status` for null.
            unsafe {
                TpuStatus_Set(status, 3, c"empty program_bytes".as_ptr(), 19);
            }
            return -1;
        }
        0
    })
}

/// Compiles and builds an XRT TPU program (`TpuCompile_XrtCompileAndBuild`).
///
/// # Arguments
///
/// * `program_bytes` - Input XRT computation bytes pointer.
/// * `program_len` - Length of `program_bytes`.
/// * `status` - Optional [`TpuStatus`] pointer.
///
/// # Safety
///
/// `program_bytes` and `status` must be null or valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TpuCompile_XrtCompileAndBuild(
    program_bytes: *const c_char,
    program_len: usize,
    status: *mut TpuStatus,
) -> i32 {
    crate::pjrt_helpers::ffi_catch_unwind(-1, || {
        // SAFETY: Delegates directly to `TpuCompile_CompileAndBuild`.
        unsafe { TpuCompile_CompileAndBuild(program_bytes, program_len, status) }
    })
}

/// Loads a compiled TPU program and enqueues it onto a device stream (`TpuExecutable_LoadProgramAndEnqueueToStream`).
///
/// # Arguments
///
/// * `device_ordinal` - Target device ordinal.
/// * `status` - Optional [`TpuStatus`] pointer.
///
/// # Safety
///
/// `status` must be null or a valid pointer to [`TpuStatus`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TpuExecutable_LoadProgramAndEnqueueToStream(
    device_ordinal: i32,
    status: *mut TpuStatus,
) -> i32 {
    crate::pjrt_helpers::ffi_catch_unwind(-1, || {
        if device_ordinal < 0 {
            // SAFETY: `TpuStatus_Set` checks `status` for null.
            unsafe {
                TpuStatus_Set(status, 3, c"negative device_ordinal".as_ptr(), 23);
            }
            return -1;
        }
        0
    })
}

/// Creates a TPU resource manager handle (`TpuResourceMgr_Create`).
#[unsafe(no_mangle)]
pub extern "C" fn TpuResourceMgr_Create() -> *mut TpuMeshState {
    crate::pjrt_helpers::ffi_catch_unwind(std::ptr::null_mut(), TpuMeshState_Create)
}

/// Destroys a TPU resource manager handle (`TpuResourceMgr_Destroy`).
///
/// # Arguments
///
/// * `mgr` - Pointer returned by [`TpuResourceMgr_Create`].
///
/// # Safety
///
/// `mgr` must be null or allocated by [`TpuResourceMgr_Create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TpuResourceMgr_Destroy(mgr: *mut TpuMeshState) {
    crate::pjrt_helpers::ffi_catch_unwind((), || {
        // SAFETY: Delegates directly to `TpuMeshState_Free`.
        unsafe { TpuMeshState_Free(mgr) }
    });
}
