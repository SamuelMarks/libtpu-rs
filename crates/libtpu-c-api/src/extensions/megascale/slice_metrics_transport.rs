//! `PJRT_Megascale_*` DCN topology, slice lifecycle, error callback, metrics, and vtable assembly.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Strongly-typed handler for [`PJRT_Megascale_GetDcnTopology`].
///
/// # Arguments
///
/// * `args` - Validated [`PJRT_Megascale_GetDcnTopology_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`PJRT_Megascale_GetDcnTopology_Args`].
pub(super) unsafe fn handle_megascale_dcn_topology(args: &mut PJRT_Megascale_GetDcnTopology_Args) {
    let cfg = global_init_config();
    let tr = borrow_live_handle(args.context.cast_const()).map_or_else(
        || MEGASCALE_DEFAULT_TRANSPORT.load(Ordering::Relaxed).max(1),
        |ctx| ctx.transport_type.load(Ordering::Relaxed).max(1),
    );
    let dcn_bytes = libtpu_core::proto::MegascaleDcnTopologyProto {
        num_slices: i32::try_from(cfg.megascale_num_slices.max(1)).unwrap_or(1),
        num_hosts_per_slice: i32::try_from(cfg.total_hosts()).unwrap_or(1),
        transport_type: i32::try_from(tr).unwrap_or(1),
    }
    .encode();
    args.serialized_size = dcn_bytes.len();
}

/// Queries the Megascale DCN topology (`PJRT_Megascale_GetDcnTopology`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_Megascale_GetDcnTopology_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_Megascale_GetDcnTopology_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Megascale_GetDcnTopology(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_extension_args`.
    unsafe {
        dispatch_typed_extension_args::<PJRT_Megascale_GetDcnTopology_Args>(
            raw_args,
            handle_megascale_dcn_topology,
        )
    }
}

/// Strongly-typed handler for [`PJRT_Megascale_GetSliceId`].
///
/// # Arguments
///
/// * `args` - Validated [`PJRT_Megascale_GetSliceId_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`PJRT_Megascale_GetSliceId_Args`].
pub(super) unsafe fn handle_megascale_get_slice_id(args: &mut PJRT_Megascale_GetSliceId_Args) {
    args.slice_id = usize::try_from(global_init_config().megascale_slice_id).unwrap_or(0);
}

/// Queries the active Megascale slice ID (`PJRT_Megascale_GetSliceId`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_Megascale_GetSliceId_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_Megascale_GetSliceId_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Megascale_GetSliceId(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_extension_args`.
    unsafe {
        dispatch_typed_extension_args::<PJRT_Megascale_GetSliceId_Args>(
            raw_args,
            handle_megascale_get_slice_id,
        )
    }
}

/// Strongly-typed handler for [`PJRT_Megascale_GetNumSlices`].
///
/// # Arguments
///
/// * `args` - Validated [`PJRT_Megascale_GetNumSlices_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`PJRT_Megascale_GetNumSlices_Args`].
pub(super) unsafe fn handle_megascale_get_num_slices(args: &mut PJRT_Megascale_GetNumSlices_Args) {
    args.num_slices =
        usize::try_from(global_init_config().megascale_num_slices.max(1)).unwrap_or(1);
}

/// Queries the total Megascale slice count (`PJRT_Megascale_GetNumSlices`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_Megascale_GetNumSlices_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_Megascale_GetNumSlices_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Megascale_GetNumSlices(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_extension_args`.
    unsafe {
        dispatch_typed_extension_args::<PJRT_Megascale_GetNumSlices_Args>(
            raw_args,
            handle_megascale_get_num_slices,
        )
    }
}

/// Strongly-typed handler for [`PJRT_Megascale_InitializeSlice`].
///
/// # Arguments
///
/// * `args` - Validated [`PJRT_Megascale_InitializeSlice_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`PJRT_Megascale_InitializeSlice_Args`].
pub(super) unsafe fn handle_megascale_initialize_slice(
    args: &mut PJRT_Megascale_InitializeSlice_Args,
) {
    args.status_out = 1;
}

/// Initializes a Megascale slice (`PJRT_Megascale_InitializeSlice`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_Megascale_InitializeSlice_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_Megascale_InitializeSlice_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Megascale_InitializeSlice(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_extension_args`.
    unsafe {
        dispatch_typed_extension_args::<PJRT_Megascale_InitializeSlice_Args>(
            raw_args,
            handle_megascale_initialize_slice,
        )
    }
}

/// Strongly-typed handler for [`PJRT_Megascale_FinalizeSlice`].
///
/// # Arguments
///
/// * `args` - Validated [`PJRT_Megascale_FinalizeSlice_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`PJRT_Megascale_FinalizeSlice_Args`].
pub(super) unsafe fn handle_megascale_finalize_slice(args: &mut PJRT_Megascale_FinalizeSlice_Args) {
    MEGASCALE_BARRIER_SEQ.fetch_add(1, Ordering::Relaxed);
    args.handle = ptr::null_mut();
}

/// Finalizes a Megascale slice (`PJRT_Megascale_FinalizeSlice`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_Megascale_FinalizeSlice_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_Megascale_FinalizeSlice_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Megascale_FinalizeSlice(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_extension_args`.
    unsafe {
        dispatch_typed_extension_args::<PJRT_Megascale_FinalizeSlice_Args>(
            raw_args,
            handle_megascale_finalize_slice,
        )
    }
}

/// Strongly-typed handler for [`PJRT_Megascale_RegisterErrorHandler`].
///
/// # Arguments
///
/// * `args` - Validated [`PJRT_Megascale_RegisterErrorHandler_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`PJRT_Megascale_RegisterErrorHandler_Args`].
pub(super) unsafe fn handle_megascale_register_error_handler(
    args: &mut PJRT_Megascale_RegisterErrorHandler_Args,
) {
    let count = MEGASCALE_ERROR_HANDLERS.fetch_add(1, Ordering::Relaxed) + 1;
    *megascale_error_callback().lock() = args.callback_fn;
    args.handler_id_out = count;
}

/// Registers a Megascale error handler (`PJRT_Megascale_RegisterErrorHandler`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_Megascale_RegisterErrorHandler_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_Megascale_RegisterErrorHandler_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Megascale_RegisterErrorHandler(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_extension_args`.
    unsafe {
        dispatch_typed_extension_args::<PJRT_Megascale_RegisterErrorHandler_Args>(
            raw_args,
            handle_megascale_register_error_handler,
        )
    }
}

/// Strongly-typed handler for [`PJRT_Megascale_UnregisterErrorHandler`].
///
/// # Arguments
///
/// * `_args` - Validated [`PJRT_Megascale_UnregisterErrorHandler_Args`] structure.
///
/// # Safety
///
/// `_args` must be a valid [`PJRT_Megascale_UnregisterErrorHandler_Args`].
pub(super) unsafe fn handle_megascale_unregister_error_handler(
    _args: &mut PJRT_Megascale_UnregisterErrorHandler_Args,
) {
    let prev = MEGASCALE_ERROR_HANDLERS.load(Ordering::Acquire);
    let next = prev.saturating_sub(1);
    MEGASCALE_ERROR_HANDLERS.store(next, Ordering::Release);
    if next == 0 {
        *megascale_error_callback().lock() = None;
    }
}

/// Unregisters a Megascale error handler (`PJRT_Megascale_UnregisterErrorHandler`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_Megascale_UnregisterErrorHandler_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_Megascale_UnregisterErrorHandler_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Megascale_UnregisterErrorHandler(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_extension_args`.
    unsafe {
        dispatch_typed_extension_args::<PJRT_Megascale_UnregisterErrorHandler_Args>(
            raw_args,
            handle_megascale_unregister_error_handler,
        )
    }
}

/// Strongly-typed handler for [`PJRT_Megascale_CollectMetrics`].
///
/// # Arguments
///
/// * `args` - Validated [`PJRT_Megascale_CollectMetrics_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`PJRT_Megascale_CollectMetrics_Args`].
pub(super) unsafe fn handle_megascale_collect_metrics(
    args: &mut PJRT_Megascale_CollectMetrics_Args,
) {
    if let Some(ctx) = borrow_live_handle(args.context.cast_const()) {
        let coll_ops = COLLECTIVE_OPS_EXECUTED.load(Ordering::Relaxed);
        let encoded = libtpu_core::proto::MegascaleRuntimeMetricsProto {
            completed_barriers: u64::try_from(ctx.completed_barriers.load(Ordering::Relaxed))
                .unwrap_or(0),
            collective_ops_count: coll_ops,
            active_contexts: i32::try_from(MEGASCALE_ACTIVE_CTXS.load(Ordering::Relaxed))
                .unwrap_or(1),
            bytes_transferred: coll_ops.saturating_mul(64),
        }
        .encode()
        .into_boxed_slice();
        let ptr = encoded.as_ptr();
        let len = encoded.len();
        ctx.metrics_arena.lock().push(encoded);
        args.serialized_metrics_ptr = ptr;
        args.serialized_metrics_size = len;
    } else {
        args.serialized_metrics_ptr = DEFAULT_MEGASCALE_METRICS_WIRE.as_ptr();
        args.serialized_metrics_size = DEFAULT_MEGASCALE_METRICS_WIRE.len();
    }
}

/// Collects Megascale telemetry metrics (`PJRT_Megascale_CollectMetrics`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_Megascale_CollectMetrics_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_Megascale_CollectMetrics_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Megascale_CollectMetrics(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_extension_args`.
    unsafe {
        dispatch_typed_extension_args::<PJRT_Megascale_CollectMetrics_Args>(
            raw_args,
            handle_megascale_collect_metrics,
        )
    }
}

/// Strongly-typed handler for [`PJRT_Megascale_ResetMetrics`].
///
/// # Arguments
///
/// * `args` - Validated [`PJRT_Megascale_ResetMetrics_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`PJRT_Megascale_ResetMetrics_Args`].
pub(super) unsafe fn handle_megascale_reset_metrics(args: &mut PJRT_Megascale_ResetMetrics_Args) {
    MEGASCALE_BARRIER_SEQ.store(0, Ordering::Relaxed);
    if let Some(ctx) = borrow_live_handle(args.handle.cast_const()) {
        ctx.completed_barriers.store(0, Ordering::Relaxed);
        ctx.metrics_arena.lock().clear();
    }
}

/// Resets Megascale telemetry metrics (`PJRT_Megascale_ResetMetrics`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_Megascale_ResetMetrics_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_Megascale_ResetMetrics_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Megascale_ResetMetrics(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_extension_args`.
    unsafe {
        dispatch_typed_extension_args::<PJRT_Megascale_ResetMetrics_Args>(
            raw_args,
            handle_megascale_reset_metrics,
        )
    }
}

/// Strongly-typed handler for [`PJRT_Megascale_GetTransportType`].
///
/// # Arguments
///
/// * `args` - Validated [`PJRT_Megascale_GetTransportType_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`PJRT_Megascale_GetTransportType_Args`].
pub(super) unsafe fn handle_megascale_get_transport_type(
    args: &mut PJRT_Megascale_GetTransportType_Args,
) {
    args.transport_type_out = borrow_live_handle(args.context.cast_const()).map_or_else(
        || MEGASCALE_DEFAULT_TRANSPORT.load(Ordering::Relaxed),
        |ctx| ctx.transport_type.load(Ordering::Relaxed),
    );
}

/// Queries Megascale transport type (`PJRT_Megascale_GetTransportType`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_Megascale_GetTransportType_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_Megascale_GetTransportType_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Megascale_GetTransportType(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_extension_args`.
    unsafe {
        dispatch_typed_extension_args::<PJRT_Megascale_GetTransportType_Args>(
            raw_args,
            handle_megascale_get_transport_type,
        )
    }
}

/// Strongly-typed handler for [`PJRT_Megascale_SetTransportType`].
///
/// # Arguments
///
/// * `args` - Validated [`PJRT_Megascale_SetTransportType_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`PJRT_Megascale_SetTransportType_Args`].
pub(super) unsafe fn handle_megascale_set_transport_type(
    args: &mut PJRT_Megascale_SetTransportType_Args,
) {
    let requested = if let Some(ctx) =
        borrow_live_handle(args.requested_transport_type as *const PJRT_Megascale_ClientContext)
    {
        let next = if args.transport_type_out == 0 {
            1
        } else {
            args.transport_type_out
        };
        ctx.transport_type.store(next, Ordering::Relaxed);
        next
    } else if args.requested_transport_type == 0 {
        1
    } else {
        args.requested_transport_type
    };
    MEGASCALE_DEFAULT_TRANSPORT.store(requested, Ordering::Relaxed);
    args.transport_type_out = requested;
}

/// Sets Megascale transport type (`PJRT_Megascale_SetTransportType`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_Megascale_SetTransportType_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_Megascale_SetTransportType_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Megascale_SetTransportType(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_extension_args`.
    unsafe {
        dispatch_typed_extension_args::<PJRT_Megascale_SetTransportType_Args>(
            raw_args,
            handle_megascale_set_transport_type,
        )
    }
}

/// Strongly-typed handler for [`PJRT_Megascale_WaitForBarrier`].
///
/// # Arguments
///
/// * `args` - Validated [`PJRT_Megascale_WaitForBarrier_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`PJRT_Megascale_WaitForBarrier_Args`].
pub(super) unsafe fn handle_megascale_wait_for_barrier(
    args: &mut PJRT_Megascale_WaitForBarrier_Args,
) {
    MEGASCALE_BARRIER_SEQ.fetch_add(1, Ordering::Relaxed);
    args.handle = ptr::null_mut();
}

/// Waits for a Megascale barrier (`PJRT_Megascale_WaitForBarrier`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_Megascale_WaitForBarrier_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_Megascale_WaitForBarrier_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Megascale_WaitForBarrier(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_extension_args`.
    unsafe {
        dispatch_typed_extension_args::<PJRT_Megascale_WaitForBarrier_Args>(
            raw_args,
            handle_megascale_wait_for_barrier,
        )
    }
}

/// Strongly-typed handler for [`PJRT_Megascale_AbortCollectives`].
///
/// # Arguments
///
/// * `args` - Validated [`PJRT_Megascale_AbortCollectives_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`PJRT_Megascale_AbortCollectives_Args`].
pub(super) unsafe fn handle_megascale_abort_collectives(
    args: &mut PJRT_Megascale_AbortCollectives_Args,
) {
    MEGASCALE_BARRIER_SEQ.fetch_add(1, Ordering::Relaxed);
    let cb_opt = *megascale_error_callback().lock();
    if let Some(cb) = cb_opt {
        // SAFETY: Invoking caller-provided C error callback with `args.handle`.
        unsafe {
            cb(args.handle.cast::<std::ffi::c_void>());
        }
    }
    args.handle = ptr::null_mut();
}

/// Aborts in-flight Megascale collectives (`PJRT_Megascale_AbortCollectives`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_Megascale_AbortCollectives_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_Megascale_AbortCollectives_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Megascale_AbortCollectives(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_extension_args`.
    unsafe {
        dispatch_typed_extension_args::<PJRT_Megascale_AbortCollectives_Args>(
            raw_args,
            handle_megascale_abort_collectives,
        )
    }
}

/// Strongly-typed handler for [`PJRT_Megascale_DiscoverSlices`] (`0.0.54`).
///
/// # Arguments
///
/// * `args` - Validated [`PJRT_Megascale_DiscoverSlices_Args`] structure.
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] when `args.client_context` is non-null and unregistered.
///
/// # Safety
///
/// `args` must be a valid [`PJRT_Megascale_DiscoverSlices_Args`].
pub(super) unsafe fn handle_megascale_discover_slices(
    args: &mut PJRT_Megascale_DiscoverSlices_Args,
) -> Result<(), LibTpuError> {
    if !args.client_context.is_null()
        && borrow_live_handle(args.client_context.cast_const()).is_none()
    {
        return Err(LibTpuError::InvalidArgument {
            parameter: "client_context",
            reason: String::from("unregistered PJRT_Megascale_ClientContext handle"),
        });
    }
    // SAFETY: Passing null topology uses global defaults, returning a valid live handle.
    let handle = unsafe { alloc_multislice_config_handle(ptr::null()) };
    // SAFETY: `handle` was freshly allocated by `alloc_multislice_config_handle` and is valid.
    let _ =
        discover_pod_coordinates_for_config(unsafe { &*handle }, global_init_config().generation)?;
    args.multi_slice_config = handle;
    Ok(())
}

/// Discovers active multi-slice topology configuration (`PJRT_Megascale_DiscoverSlices`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_Megascale_DiscoverSlices_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_Megascale_DiscoverSlices_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Megascale_DiscoverSlices(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_fallible_extension_args`.
    unsafe {
        dispatch_typed_fallible_extension_args::<PJRT_Megascale_DiscoverSlices_Args>(
            raw_args,
            handle_megascale_discover_slices,
        )
    }
}

/// Strongly-typed handler for [`PJRT_Megascale_MultiSliceConfig_GetIncarnationId`] (`0.0.54`).
///
/// # Arguments
///
/// * `args` - Validated [`PJRT_Megascale_MultiSliceConfig_GetIncarnationId_Args`] structure.
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] when `args.config` is non-null and unregistered.
///
/// # Safety
///
/// `args` must be a valid [`PJRT_Megascale_MultiSliceConfig_GetIncarnationId_Args`].
pub(super) unsafe fn handle_megascale_get_incarnation_id(
    args: &mut PJRT_Megascale_MultiSliceConfig_GetIncarnationId_Args,
) -> Result<(), LibTpuError> {
    let ms = resolve_multislice_config(args.config)?;
    args.incarnation_id = ms.incarnation_id;
    Ok(())
}

/// Queries slice incarnation ID from a `PJRT_MultiSlice_Config` (`PJRT_Megascale_MultiSliceConfig_GetIncarnationId`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_Megascale_MultiSliceConfig_GetIncarnationId_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_Megascale_MultiSliceConfig_GetIncarnationId_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Megascale_MultiSliceConfig_GetIncarnationId(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_fallible_extension_args`.
    unsafe {
        dispatch_typed_fallible_extension_args::<
            PJRT_Megascale_MultiSliceConfig_GetIncarnationId_Args,
        >(raw_args, handle_megascale_get_incarnation_id)
    }
}

/// Queries local host ID from a `PJRT_MultiSlice_Config` (`PJRT_Megascale_MultiSliceConfig_GetLocalHostId`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_Megascale_MultiSliceConfig_GetLocalHostId_Args`] (`>= 20` bytes).
///
/// # Safety
///
/// `raw_args` must be null or point to at least 20 writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Megascale_MultiSliceConfig_GetLocalHostId(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    ffi_catch_unwind(ptr::null_mut(), || {
        if raw_args.is_null() {
            return crate::pjrt_helpers::box_pjrt_error(LibTpuError::NullPointer {
                parameter: "args",
            });
        }
        // SAFETY: `raw_args` is non-null.
        let actual_size = unsafe { *raw_args.cast::<usize>() };
        if actual_size < PJRT_Megascale_MultiSliceConfig_GetLocalHostId_Args::MIN_STRUCT_SIZE {
            return crate::pjrt_helpers::box_pjrt_error(LibTpuError::InvalidStructSize {
                struct_name: "PJRT_Megascale_MultiSliceConfig_GetLocalHostId_Args",
                expected_min: PJRT_Megascale_MultiSliceConfig_GetLocalHostId_Args::MIN_STRUCT_SIZE,
                actual: actual_size,
            });
        }
        // SAFETY: `actual_size >= 20` covers `config` (`+8`) and `int32_t local_host_id` (`+16`).
        let cfg_ptr = unsafe { *raw_args.byte_add(8).cast::<*const PJRT_MultiSlice_Config>() };
        match resolve_multislice_config(cfg_ptr) {
            Ok(ms) => {
                // SAFETY: Offset `+16` is `int32_t local_host_id`.
                unsafe {
                    *raw_args.byte_add(16).cast::<i32>() = ms.local_host_id;
                }
                ptr::null_mut()
            }
            Err(err) => crate::pjrt_helpers::box_pjrt_error(err),
        }
    })
}

/// Queries total host count from a `PJRT_MultiSlice_Config` (`PJRT_Megascale_MultiSliceConfig_GetNumHosts`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_Megascale_MultiSliceConfig_GetNumHosts_Args`] (`>= 20` bytes).
///
/// # Safety
///
/// `raw_args` must be null or point to at least 20 writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Megascale_MultiSliceConfig_GetNumHosts(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    ffi_catch_unwind(ptr::null_mut(), || {
        if raw_args.is_null() {
            return crate::pjrt_helpers::box_pjrt_error(LibTpuError::NullPointer {
                parameter: "args",
            });
        }
        // SAFETY: `raw_args` is non-null.
        let actual_size = unsafe { *raw_args.cast::<usize>() };
        if actual_size < PJRT_Megascale_MultiSliceConfig_GetNumHosts_Args::MIN_STRUCT_SIZE {
            return crate::pjrt_helpers::box_pjrt_error(LibTpuError::InvalidStructSize {
                struct_name: "PJRT_Megascale_MultiSliceConfig_GetNumHosts_Args",
                expected_min: PJRT_Megascale_MultiSliceConfig_GetNumHosts_Args::MIN_STRUCT_SIZE,
                actual: actual_size,
            });
        }
        // SAFETY: `actual_size >= 20` covers `config` (`+8`) and `int32_t num_hosts` (`+16`).
        let cfg_ptr = unsafe { *raw_args.byte_add(8).cast::<*const PJRT_MultiSlice_Config>() };
        match resolve_multislice_config(cfg_ptr) {
            Ok(ms) => {
                // SAFETY: Offset `+16` is `int32_t num_hosts`.
                unsafe {
                    *raw_args.byte_add(16).cast::<i32>() = ms.num_hosts;
                }
                ptr::null_mut()
            }
            Err(err) => crate::pjrt_helpers::box_pjrt_error(err),
        }
    })
}

/// Strongly-typed handler for [`PJRT_Megascale_GlobalBarrier`] (`0.0.54`).
///
/// # Arguments
///
/// * `args` - Validated [`PJRT_Megascale_GlobalBarrier_Args`] structure.
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if `args.config` is unregistered or `args.timeout_ms < 0`.
///
/// # Safety
///
/// `args` must be a valid [`PJRT_Megascale_GlobalBarrier_Args`].
pub(super) unsafe fn handle_megascale_global_barrier(
    args: &mut PJRT_Megascale_GlobalBarrier_Args,
) -> Result<(), LibTpuError> {
    let _ms = resolve_multislice_config(args.config)?;
    if args.timeout_ms < 0 {
        return Err(LibTpuError::InvalidArgument {
            parameter: "timeout_ms",
            reason: format!(
                "global barrier timeout_ms ({}) cannot be negative",
                args.timeout_ms
            ),
        });
    }
    MEGASCALE_BARRIER_SEQ.fetch_add(1, Ordering::Relaxed);
    Ok(())
}

/// Executes a named global multi-slice barrier (`PJRT_Megascale_GlobalBarrier`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_Megascale_GlobalBarrier_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_Megascale_GlobalBarrier_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Megascale_GlobalBarrier(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_fallible_extension_args`.
    unsafe {
        dispatch_typed_fallible_extension_args::<PJRT_Megascale_GlobalBarrier_Args>(
            raw_args,
            handle_megascale_global_barrier,
        )
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod phase4_pod_tests {
    #[allow(clippy::wildcard_imports)]
    use super::*;

    #[test]
    fn test_discover_pod_coordinates_for_multislice_configs() -> Result<(), LibTpuError> {
        for (gen_hw, hosts, devs, exp_bounds) in [
            (
                libtpu_core::types::TpuGeneration::V4,
                16_i32,
                64_u32,
                libtpu_core::types::ChipCoordinates::new(4, 4, 4),
            ),
            (
                libtpu_core::types::TpuGeneration::V5p,
                16_i32,
                64_u32,
                libtpu_core::types::ChipCoordinates::new(4, 4, 4),
            ),
            (
                libtpu_core::types::TpuGeneration::V6e,
                64_i32,
                256_u32,
                libtpu_core::types::ChipCoordinates::new(16, 16, 1),
            ),
        ] {
            let ms = PJRT_MultiSlice_Config {
                num_slices: 2,
                slice_id: 1,
                num_devices_per_slice: devs,
                incarnation_id: 77,
                local_host_id: 0,
                num_hosts: hosts,
            };
            let (bounds, coords) = discover_pod_coordinates_for_config(&ms, gen_hw)?;
            assert_eq!(bounds, exp_bounds);
            assert_eq!(coords.len(), devs as usize);
        }
        assert!(resolve_multislice_config(ptr::dangling::<PJRT_MultiSlice_Config>()).is_err());
        Ok(())
    }
}
