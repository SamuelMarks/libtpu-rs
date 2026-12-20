//! `LibtpuSdk_Api` (`tpumonitoring`, `tpuz`, `debug`, `slice`) C API entrypoints.

use super::*;

/// Slot 1 of `LibtpuSdk_Api`: populates the message of a [`LibtpuSdk_Error`] (`LibtpuSdk_Error_GetMessage`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`LibtpuSdk_Error_GetMessage_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`LibtpuSdk_Error_GetMessage_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn LibtpuSdk_Error_GetMessage(raw_args: *mut std::ffi::c_void) {
    crate::pjrt_helpers::ffi_catch_unwind((), || {
        let args_ptr = raw_args.cast::<LibtpuSdk_Error_GetMessage_Args>();
        if args_ptr.is_null() {
            return;
        }
        // SAFETY: `args_ptr` is non-null.
        let err_ptr = unsafe { (*args_ptr).error };
        if err_ptr.is_null() {
            // SAFETY: Deterministically zero output fields when error handle is null.
            unsafe {
                (*args_ptr).message = c"".as_ptr();
                (*args_ptr).message_size = 0;
            }
            return;
        }
        // SAFETY: `err_ptr` is non-null.
        let err_ref = unsafe { &*err_ptr };
        let bytes = err_ref.c_message.as_bytes();
        // SAFETY: Writing output message fields.
        unsafe {
            (*args_ptr).message = err_ref.c_message.as_ptr();
            (*args_ptr).message_size = bytes.len();
        }
    });
}

/// Slot 2 of `LibtpuSdk_Api`: destroys a [`LibtpuSdk_Error`] (`LibtpuSdk_Error_Destroy`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`LibtpuSdk_Error_Destroy_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`LibtpuSdk_Error_Destroy_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn LibtpuSdk_Error_Destroy(raw_args: *mut std::ffi::c_void) {
    crate::pjrt_helpers::ffi_catch_unwind((), || {
        let args_ptr = raw_args.cast::<LibtpuSdk_Error_Destroy_Args>();
        if args_ptr.is_null() {
            return;
        }
        // SAFETY: `args_ptr` is non-null.
        let err_ptr = unsafe { (*args_ptr).error };
        if !err_ptr.is_null() {
            // SAFETY: `err_ptr` was allocated by `box_sdk_error`; clear pointer to prevent double free.
            unsafe {
                (*args_ptr).error = ptr::null_mut();
                drop(Box::from_raw(err_ptr));
            }
        }
    });
}

/// Slot 3 of `LibtpuSdk_Api`: queries the error code of a [`LibtpuSdk_Error`] (`LibtpuSdk_Error_GetCode`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`LibtpuSdk_Error_GetCode_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`LibtpuSdk_Error_GetCode_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn LibtpuSdk_Error_GetCode(
    raw_args: *mut std::ffi::c_void,
) -> *mut LibtpuSdk_Error {
    crate::pjrt_helpers::ffi_catch_unwind(std::ptr::null_mut(), || {
        let args_ptr = raw_args.cast::<LibtpuSdk_Error_GetCode_Args>();
        if args_ptr.is_null() {
            return box_sdk_error(&LibTpuError::NullPointer { parameter: "args" });
        }
        // SAFETY: `args_ptr` is non-null.
        let err_ptr = unsafe { (*args_ptr).error };
        if err_ptr.is_null() {
            return box_sdk_error(&LibTpuError::NullPointer { parameter: "error" });
        }
        // SAFETY: `err_ptr` is non-null.
        unsafe {
            (*args_ptr).code = (*err_ptr).code;
        }
        ptr::null_mut()
    })
}

/// Slot 4 of `LibtpuSdk_Api`: creates a new [`LibtpuSdk_Client`] (`LibtpuSdk_Client_Create`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`LibtpuSdk_Client_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`LibtpuSdk_Client_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn LibtpuSdk_Client_Create(
    raw_args: *mut std::ffi::c_void,
) -> *mut LibtpuSdk_Error {
    crate::pjrt_helpers::ffi_catch_unwind(std::ptr::null_mut(), || {
        let args_ptr = raw_args.cast::<LibtpuSdk_Client_Args>();
        if args_ptr.is_null() {
            return box_sdk_error(&LibTpuError::NullPointer { parameter: "args" });
        }
        let inner = LibtpuSdkCoreClient::from_config(&libtpu_core::config::global_init_config());
        let mut host_names = Vec::with_capacity(inner.chip_coordinates.len());
        let mut coords_entries = Vec::with_capacity(inner.chip_coordinates.len());
        for (idx, c) in inner.chip_coordinates.iter().enumerate() {
            let cs = to_c_string(&inner.hostname);
            let host_name_ptr = cs.as_ptr();
            let host_name_len = cs.as_bytes().len();
            host_names.push(cs);
            coords_entries.push(LibtpuSdk_ChipLocationToCoordinates {
                host_name_ptr,
                host_name_len,
                chip_index: i32::try_from(idx).unwrap_or(0),
                pad: 0,
                coordinates: [i64::from(c.x), i64::from(c.y), i64::from(c.z)],
            });
        }
        let client = Box::into_raw(Box::new(LibtpuSdk_Client {
            inner,
            host_names,
            coords_entries,
            metric_names: Vec::new(),
            metrics: Vec::new(),
            c_debug_callbacks: parking_lot::Mutex::new(std::collections::BTreeMap::new()),
        }));
        // SAFETY: `args_ptr` is non-null.
        unsafe {
            (*args_ptr).client = client;
        }
        ptr::null_mut()
    })
}

/// Slot 5 of `LibtpuSdk_Api`: destroys a [`LibtpuSdk_Client`] (`LibtpuSdk_Client_Destroy`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`LibtpuSdk_Client_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`LibtpuSdk_Client_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn LibtpuSdk_Client_Destroy(
    raw_args: *mut std::ffi::c_void,
) -> *mut LibtpuSdk_Error {
    crate::pjrt_helpers::ffi_catch_unwind(std::ptr::null_mut(), || {
        let args_ptr = raw_args.cast::<LibtpuSdk_Client_Args>();
        if args_ptr.is_null() {
            return box_sdk_error(&LibTpuError::NullPointer { parameter: "args" });
        }
        // SAFETY: `args_ptr` is non-null.
        let client_ptr = unsafe { (*args_ptr).client };
        if client_ptr.is_null() {
            return box_sdk_error(&LibTpuError::NullPointer {
                parameter: "client",
            });
        }
        // SAFETY: `client_ptr` was allocated in `LibtpuSdk_Client_Create`.
        unsafe {
            drop(Box::from_raw(client_ptr));
        }
        ptr::null_mut()
    })
}

/// Slot 6 of `LibtpuSdk_Api`: queries all chip coordinate records (`LibtpuSdk_GetChipCoordinates`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`LibtpuSdk_GetChipCoordinates_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`LibtpuSdk_GetChipCoordinates_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn LibtpuSdk_GetChipCoordinates(
    raw_args: *mut std::ffi::c_void,
) -> *mut LibtpuSdk_Error {
    crate::pjrt_helpers::ffi_catch_unwind(std::ptr::null_mut(), || {
        let args_ptr = raw_args.cast::<LibtpuSdk_GetChipCoordinates_Args>();
        if args_ptr.is_null() {
            return box_sdk_error(&LibTpuError::NullPointer { parameter: "args" });
        }
        // SAFETY: `args_ptr` is non-null.
        let client_ptr = unsafe { (*args_ptr).client };
        if client_ptr.is_null() {
            return box_sdk_error(&LibTpuError::NullPointer {
                parameter: "client",
            });
        }
        // SAFETY: `client_ptr` is non-null.
        let client_ref = unsafe { &*client_ptr };
        // SAFETY: Writing output array pointer and length.
        unsafe {
            (*args_ptr).coords = client_ref.coords_entries.as_ptr();
            (*args_ptr).num_coords = client_ref.coords_entries.len();
        }
        ptr::null_mut()
    })
}

/// Slot 7 of `LibtpuSdk_Api`: queries the hostname of a chip coordinate entry (`LibtpuSdk_GetHostName`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`LibtpuSdk_GetHostName_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`LibtpuSdk_GetHostName_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn LibtpuSdk_GetHostName(
    raw_args: *mut std::ffi::c_void,
) -> *mut LibtpuSdk_Error {
    crate::pjrt_helpers::ffi_catch_unwind(std::ptr::null_mut(), || {
        let args_ptr = raw_args.cast::<LibtpuSdk_GetHostName_Args>();
        if args_ptr.is_null() {
            return box_sdk_error(&LibTpuError::NullPointer { parameter: "args" });
        }
        // SAFETY: `args_ptr` is non-null.
        let coord_ptr = unsafe { (*args_ptr).coord };
        if coord_ptr.is_null() {
            return box_sdk_error(&LibTpuError::NullPointer { parameter: "coord" });
        }
        // SAFETY: `coord_ptr` is non-null.
        let coord_ref = unsafe { &*coord_ptr };
        // SAFETY: Writing output hostname fields.
        unsafe {
            (*args_ptr).host_name = coord_ref.host_name_ptr;
            (*args_ptr).host_name_size = coord_ref.host_name_len;
        }
        ptr::null_mut()
    })
}

/// Slot 8 of `LibtpuSdk_Api`: queries the chip index of a chip coordinate entry (`LibtpuSdk_GetChipIndex`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`LibtpuSdk_GetChipIndex_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`LibtpuSdk_GetChipIndex_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn LibtpuSdk_GetChipIndex(
    raw_args: *mut std::ffi::c_void,
) -> *mut LibtpuSdk_Error {
    crate::pjrt_helpers::ffi_catch_unwind(std::ptr::null_mut(), || {
        let args_ptr = raw_args.cast::<LibtpuSdk_GetChipIndex_Args>();
        if args_ptr.is_null() {
            return box_sdk_error(&LibTpuError::NullPointer { parameter: "args" });
        }
        // SAFETY: `args_ptr` is non-null.
        let coord_ptr = unsafe { (*args_ptr).coord };
        if coord_ptr.is_null() {
            return box_sdk_error(&LibTpuError::NullPointer { parameter: "coord" });
        }
        // SAFETY: `coord_ptr` is non-null.
        unsafe {
            (*args_ptr).chip_index = (*coord_ptr).chip_index;
        }
        ptr::null_mut()
    })
}

/// Slot 9 of `LibtpuSdk_Api`: queries the Cartesian `[x, y, z]` coordinates (`LibtpuSdk_GetCartesianCoordinates`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`LibtpuSdk_GetCartesianCoordinates_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`LibtpuSdk_GetCartesianCoordinates_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn LibtpuSdk_GetCartesianCoordinates(
    raw_args: *mut std::ffi::c_void,
) -> *mut LibtpuSdk_Error {
    crate::pjrt_helpers::ffi_catch_unwind(std::ptr::null_mut(), || {
        let args_ptr = raw_args.cast::<LibtpuSdk_GetCartesianCoordinates_Args>();
        if args_ptr.is_null() {
            return box_sdk_error(&LibTpuError::NullPointer { parameter: "args" });
        }
        // SAFETY: `args_ptr` is non-null.
        let coord_ptr = unsafe { (*args_ptr).coord };
        if coord_ptr.is_null() {
            return box_sdk_error(&LibTpuError::NullPointer { parameter: "coord" });
        }
        // SAFETY: `coord_ptr` is non-null.
        let coord_ref = unsafe { &*coord_ptr };
        // SAFETY: Writing output coordinates pointer and length.
        unsafe {
            (*args_ptr).coordinates = coord_ref.coordinates.as_ptr();
            (*args_ptr).num_coordinates = coord_ref.coordinates.len();
        }
        ptr::null_mut()
    })
}

/// Slot 10 of `LibtpuSdk_Api`: queries a telemetry metric by name (`LibtpuSdk_GetMetric`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`LibtpuSdk_GetMetric_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`LibtpuSdk_GetMetric_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn LibtpuSdk_GetMetric(
    raw_args: *mut std::ffi::c_void,
) -> *mut LibtpuSdk_Error {
    crate::pjrt_helpers::ffi_catch_unwind(std::ptr::null_mut(), || {
        let args_ptr = raw_args.cast::<LibtpuSdk_GetMetric_Args>();
        if args_ptr.is_null() {
            return box_sdk_error(&LibTpuError::NullPointer { parameter: "args" });
        }
        // SAFETY: `args_ptr` is non-null.
        let (client_ptr, name_ptr) = unsafe { ((*args_ptr).client, (*args_ptr).metric_name) };
        if any_null(&[client_ptr as usize, name_ptr as usize]) {
            return box_sdk_error(&LibTpuError::NullPointer {
                parameter: "client_or_metric_name",
            });
        }
        // SAFETY: `name_ptr` is non-null.
        let metric_name = unsafe { CStr::from_ptr(name_ptr).to_string_lossy() };
        // SAFETY: `client_ptr` is non-null.
        let client_ref = unsafe { &mut *client_ptr };
        match client_ref.inner.get_metric(&metric_name) {
            Ok((desc, vals)) => {
                let description = to_c_string(&desc);
                let value_cstrings: Vec<CString> =
                    vals.iter().map(|v| to_c_string(&v.to_string())).collect();
                let value_ptrs: Vec<*const c_char> =
                    value_cstrings.iter().map(|cs| cs.as_ptr()).collect();
                let new_metric = LibtpuSdk_Metric {
                    description,
                    value_cstrings,
                    value_ptrs,
                };
                if let Some(idx) = client_ref
                    .metric_names
                    .iter()
                    .position(|n| n == metric_name.as_ref())
                {
                    let _ = client_ref.metrics.remove(idx);
                    let _ = client_ref.metric_names.remove(idx);
                }
                let mut boxed_metric = Box::new(new_metric);
                let metric_handle: *mut LibtpuSdk_Metric = ptr::from_mut(&mut *boxed_metric);
                client_ref.metric_names.push(metric_name.into_owned());
                client_ref.metrics.push(boxed_metric);
                // SAFETY: Writing output metric pointer.
                unsafe {
                    (*args_ptr).metric = metric_handle;
                }
                ptr::null_mut()
            }
            Err(e) => box_sdk_error(&e),
        }
    })
}

/// Slot 11 of `LibtpuSdk_Api`: queries the description of a [`LibtpuSdk_Metric`] (`LibtpuSdk_GetMetricDescription`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`LibtpuSdk_GetMetricDescription_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`LibtpuSdk_GetMetricDescription_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn LibtpuSdk_GetMetricDescription(
    raw_args: *mut std::ffi::c_void,
) -> *mut LibtpuSdk_Error {
    crate::pjrt_helpers::ffi_catch_unwind(std::ptr::null_mut(), || {
        let args_ptr = raw_args.cast::<LibtpuSdk_GetMetricDescription_Args>();
        if args_ptr.is_null() {
            return box_sdk_error(&LibTpuError::NullPointer { parameter: "args" });
        }
        // SAFETY: `args_ptr` is non-null.
        let metric_ptr = unsafe { (*args_ptr).metric };
        if metric_ptr.is_null() {
            return box_sdk_error(&LibTpuError::NullPointer {
                parameter: "metric",
            });
        }
        // SAFETY: `metric_ptr` is non-null.
        let metric_ref = unsafe { &*metric_ptr };
        let bytes = metric_ref.description.as_bytes();
        // SAFETY: Writing output description fields.
        unsafe {
            (*args_ptr).description = metric_ref.description.as_ptr();
            (*args_ptr).description_size = bytes.len();
        }
        ptr::null_mut()
    })
}

/// Slot 12 of `LibtpuSdk_Api`: queries the value strings of a [`LibtpuSdk_Metric`] (`LibtpuSdk_GetMetricValues`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`LibtpuSdk_GetMetricValues_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`LibtpuSdk_GetMetricValues_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn LibtpuSdk_GetMetricValues(
    raw_args: *mut std::ffi::c_void,
) -> *mut LibtpuSdk_Error {
    crate::pjrt_helpers::ffi_catch_unwind(std::ptr::null_mut(), || {
        let args_ptr = raw_args.cast::<LibtpuSdk_GetMetricValues_Args>();
        if args_ptr.is_null() {
            return box_sdk_error(&LibTpuError::NullPointer { parameter: "args" });
        }
        // SAFETY: `args_ptr` is non-null.
        let metric_ptr = unsafe { (*args_ptr).metric };
        if metric_ptr.is_null() {
            return box_sdk_error(&LibTpuError::NullPointer {
                parameter: "metric",
            });
        }
        // SAFETY: `metric_ptr` is non-null.
        let metric_ref = unsafe { &*metric_ptr };
        // SAFETY: Writing output values pointer and count.
        unsafe {
            (*args_ptr).values = metric_ref.value_ptrs.as_ptr();
            (*args_ptr).num_values = metric_ref.value_ptrs.len();
        }
        ptr::null_mut()
    })
}

/// Slot 13 of `LibtpuSdk_Api`: queries runtime core state (`LibtpuSdk_GetRuntimeStatus`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`LibtpuSdk_GetRuntimeStatus_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`LibtpuSdk_GetRuntimeStatus_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn LibtpuSdk_GetRuntimeStatus(
    raw_args: *mut std::ffi::c_void,
) -> *mut LibtpuSdk_Error {
    crate::pjrt_helpers::ffi_catch_unwind(std::ptr::null_mut(), || {
        let args_ptr = raw_args.cast::<LibtpuSdk_GetRuntimeStatus_Args>();
        if args_ptr.is_null() {
            return box_sdk_error(&LibTpuError::NullPointer { parameter: "args" });
        }
        // SAFETY: `args_ptr` is non-null.
        let client_ptr = unsafe { (*args_ptr).client };
        if client_ptr.is_null() {
            return box_sdk_error(&LibTpuError::NullPointer {
                parameter: "client",
            });
        }
        // SAFETY: `client_ptr` is non-null.
        let summary_text = unsafe { (*client_ptr).inner.core_state_summary() };
        let status_handle = Box::into_raw(Box::new(LibtpuSdk_RuntimeStatus {
            summary: to_c_string(&summary_text),
        }));
        // SAFETY: Writing output status pointer.
        unsafe {
            (*args_ptr).status = status_handle;
        }
        ptr::null_mut()
    })
}

/// Slot 14 of `LibtpuSdk_Api`: extracts the summary string from [`LibtpuSdk_RuntimeStatus`]
/// (`LibtpuSdk_RuntimeStatus_GetCoreStateSummary`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`LibtpuSdk_RuntimeStatus_GetCoreStateSummary_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`LibtpuSdk_RuntimeStatus_GetCoreStateSummary_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn LibtpuSdk_RuntimeStatus_GetCoreStateSummary(
    raw_args: *mut std::ffi::c_void,
) -> *mut LibtpuSdk_Error {
    crate::pjrt_helpers::ffi_catch_unwind(std::ptr::null_mut(), || {
        let args_ptr = raw_args.cast::<LibtpuSdk_RuntimeStatus_GetCoreStateSummary_Args>();
        if args_ptr.is_null() {
            return box_sdk_error(&LibTpuError::NullPointer { parameter: "args" });
        }
        // SAFETY: `args_ptr` is non-null.
        let status_ptr = unsafe { (*args_ptr).status };
        if status_ptr.is_null() {
            return box_sdk_error(&LibTpuError::NullPointer {
                parameter: "status",
            });
        }
        // SAFETY: `status_ptr` is non-null.
        let status_ref = unsafe { &*status_ptr };
        let bytes = status_ref.summary.as_bytes();
        // SAFETY: Writing output summary fields.
        unsafe {
            (*args_ptr).summary = status_ref.summary.as_ptr();
            (*args_ptr).summary_size = bytes.len();
        }
        ptr::null_mut()
    })
}

/// Slot 15 of `LibtpuSdk_Api`: destroys a [`LibtpuSdk_RuntimeStatus`] (`LibtpuSdk_RuntimeStatus_Destroy`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`LibtpuSdk_RuntimeStatus_Destroy_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`LibtpuSdk_RuntimeStatus_Destroy_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn LibtpuSdk_RuntimeStatus_Destroy(
    raw_args: *mut std::ffi::c_void,
) -> *mut LibtpuSdk_Error {
    crate::pjrt_helpers::ffi_catch_unwind(std::ptr::null_mut(), || {
        let args_ptr = raw_args.cast::<LibtpuSdk_RuntimeStatus_Destroy_Args>();
        if args_ptr.is_null() {
            return box_sdk_error(&LibTpuError::NullPointer { parameter: "args" });
        }
        // SAFETY: `args_ptr` is non-null.
        let status_ptr = unsafe { (*args_ptr).status };
        if !status_ptr.is_null() {
            // SAFETY: `status_ptr` was allocated in `LibtpuSdk_GetRuntimeStatus`.
            unsafe {
                drop(Box::from_raw(status_ptr));
            }
        }
        ptr::null_mut()
    })
}

/// Slot 16 of `LibtpuSdk_Api`: registers a debug callback (`LibtpuSdk_RegisterDebugCallback`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`LibtpuSdk_RegisterDebugCallback_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`LibtpuSdk_RegisterDebugCallback_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn LibtpuSdk_RegisterDebugCallback(
    raw_args: *mut std::ffi::c_void,
) -> *mut LibtpuSdk_Error {
    crate::pjrt_helpers::ffi_catch_unwind(std::ptr::null_mut(), || {
        let args_ptr = raw_args.cast::<LibtpuSdk_RegisterDebugCallback_Args>();
        if args_ptr.is_null() {
            return box_sdk_error(&LibTpuError::NullPointer { parameter: "args" });
        }
        // SAFETY: `args_ptr` is non-null.
        let client_ptr = unsafe { (*args_ptr).client };
        if client_ptr.is_null() {
            return box_sdk_error(&LibTpuError::NullPointer {
                parameter: "client",
            });
        }
        // SAFETY: `client_ptr` is non-null.
        let (cb_opt, user_data_addr) =
            unsafe { ((*args_ptr).callback, (*args_ptr).user_data as usize) };
        let cb_addr = cb_opt.map_or(0, |f| f as usize);
        // SAFETY: `client_ptr` is non-null.
        let id = unsafe {
            (*client_ptr)
                .inner
                .register_debug_callback(cb_addr, user_data_addr)
        };
        if let Some(cb_fn) = cb_opt {
            // SAFETY: `client_ptr` is non-null.
            unsafe {
                (*client_ptr)
                    .c_debug_callbacks
                    .lock()
                    .insert(id.0, (cb_fn, user_data_addr));
            }
        }
        // SAFETY: Writing output callback_id.
        unsafe {
            (*args_ptr).callback_id = i64::try_from(id.0).unwrap_or(0);
        }
        ptr::null_mut()
    })
}

/// Slot 17 of `LibtpuSdk_Api`: unregisters a debug callback (`LibtpuSdk_UnregisterDebugCallback`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`LibtpuSdk_UnregisterDebugCallback_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`LibtpuSdk_UnregisterDebugCallback_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn LibtpuSdk_UnregisterDebugCallback(
    raw_args: *mut std::ffi::c_void,
) -> *mut LibtpuSdk_Error {
    crate::pjrt_helpers::ffi_catch_unwind(std::ptr::null_mut(), || {
        let args_ptr = raw_args.cast::<LibtpuSdk_UnregisterDebugCallback_Args>();
        if args_ptr.is_null() {
            return box_sdk_error(&LibTpuError::NullPointer { parameter: "args" });
        }
        // SAFETY: `args_ptr` is non-null.
        let (client_ptr, cb_id) = unsafe { ((*args_ptr).client, (*args_ptr).callback_id) };
        if client_ptr.is_null() {
            return box_sdk_error(&LibTpuError::NullPointer {
                parameter: "client",
            });
        }
        let raw_id = u64::try_from(cb_id).unwrap_or(u64::MAX);
        // SAFETY: `client_ptr` is non-null.
        if let Err(e) = unsafe {
            (*client_ptr)
                .inner
                .unregister_debug_callback(CallbackId(raw_id))
        } {
            return box_sdk_error(&e);
        }
        // SAFETY: `client_ptr` is non-null.
        unsafe {
            (*client_ptr).c_debug_callbacks.lock().remove(&raw_id);
        }
        ptr::null_mut()
    })
}

/// Invokes all registered C debug callbacks (`void (*)(void*)`) on `client`
/// (`LibtpuSdk_TriggerDebugCallbacks`).
///
/// # Arguments
///
/// * `client` - Pointer to [`LibtpuSdk_Client`] (or null).
///
/// # Safety
///
/// `client` must be null or a valid pointer to [`LibtpuSdk_Client`], and any registered
/// non-null callback pointers must be valid `extern "C" fn(*mut c_void)` function pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn LibtpuSdk_TriggerDebugCallbacks(client: *const LibtpuSdk_Client) -> usize {
    crate::pjrt_helpers::ffi_catch_unwind(0, || {
        if client.is_null() {
            return 0;
        }
        // SAFETY: `client` is non-null.
        let client_ref = unsafe { &*client };
        let total = client_ref.inner.registered_debug_callbacks().len();
        let typed_cbs: Vec<(crate::tpu_driver_types::SdkVoidFn, usize)> = client_ref
            .c_debug_callbacks
            .lock()
            .values()
            .copied()
            .collect();
        for (cb_fn, user_data_addr) in typed_cbs {
            // SAFETY: Invoking registered C callback with its opaque `user_data` pointer.
            unsafe {
                cb_fn(user_data_addr as *mut std::ffi::c_void);
            }
        }
        total
    })
}

/// Static 144-byte `LibtpuSdk_Api` vtable returned by [`GetLibtpuSdkApi`].
static GLOBAL_SDK_API: LibtpuSdk_Api = LibtpuSdk_Api {
    version_header: 0x0000_0001_0000_0000,
    error_get_message: LibtpuSdk_Error_GetMessage,
    error_destroy: LibtpuSdk_Error_Destroy,
    error_get_code: LibtpuSdk_Error_GetCode,
    client_create: LibtpuSdk_Client_Create,
    client_destroy: LibtpuSdk_Client_Destroy,
    get_chip_coordinates: LibtpuSdk_GetChipCoordinates,
    get_host_name: LibtpuSdk_GetHostName,
    get_chip_index: LibtpuSdk_GetChipIndex,
    get_cartesian_coordinates: LibtpuSdk_GetCartesianCoordinates,
    get_metric: LibtpuSdk_GetMetric,
    get_metric_description: LibtpuSdk_GetMetricDescription,
    get_metric_values: LibtpuSdk_GetMetricValues,
    get_runtime_status: LibtpuSdk_GetRuntimeStatus,
    runtime_status_get_core_state_summary: LibtpuSdk_RuntimeStatus_GetCoreStateSummary,
    runtime_status_destroy: LibtpuSdk_RuntimeStatus_Destroy,
    register_debug_callback: LibtpuSdk_RegisterDebugCallback,
    unregister_debug_callback: LibtpuSdk_UnregisterDebugCallback,
};

/// Secondary SDK C API entrypoint exported by `libtpu.so` (`GetLibtpuSdkApi`).
#[unsafe(no_mangle)]
pub extern "C" fn GetLibtpuSdkApi() -> *const LibtpuSdk_Api {
    crate::pjrt_helpers::ffi_catch_unwind(std::ptr::null(), || ptr::addr_of!(GLOBAL_SDK_API))
}

/// Native `CPython` extension entrypoint exported by `sdk.so` (`PyInit_sdk`).
#[unsafe(no_mangle)]
pub extern "C" fn PyInit_sdk() -> *const LibtpuSdk_Api {
    crate::pjrt_helpers::ffi_catch_unwind(std::ptr::null(), || ptr::addr_of!(GLOBAL_SDK_API))
}

/// Fixed-layout 64-byte C11/C++20 argument structure for [`libtpu_rs_load_safetensors_sharded_p2p`].
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LibTpuSafetensorsP2pLoadArgs {
    /// Size of this structure in bytes (`64`).
    pub struct_size: usize,
    /// Target [`PJRT_Client`] handle.
    pub client: *mut PJRT_Client,
    /// Null-terminated UTF-8 filesystem path to the `.safetensors` shard.
    pub file_path: *const c_char,
    /// Null-terminated UTF-8 tensor identifier inside the `.safetensors` header.
    pub tensor_name: *const c_char,
    /// Pointer to `num_devices` logical TPU device ordinals (`u32`).
    pub device_ids: *const u32,
    /// Number of target TPU devices (`>= 1`).
    pub num_devices: usize,
    /// Shard placement discriminant (`0 = ReplicatedAllChips`, `1 = RowShardedAxis0`, `2 = ColumnShardedAxis1`).
    pub placement: u8,
    /// When `true`, rejects non-P2P topologies instead of falling back to NUMA hugepage staging.
    pub strict_p2p: bool,
    /// Explicit 6-byte ABI alignment padding (`0`).
    pub reserved_pad: [u8; 6],
    /// Caller-allocated output array of `num_devices` `*mut PJRT_Buffer` slots.
    pub buffers_out: *mut *mut PJRT_Buffer,
}

const _: () = assert!(std::mem::size_of::<LibTpuSafetensorsP2pLoadArgs>() == 64);

/// Streams a named tensor from a `.safetensors` checkpoint directly into single-device or sharded
/// multi-chip [`PJRT_Buffer`] handles via BAR2 P2P (`libtpu_rs_load_safetensors_sharded_p2p`).
///
/// # Arguments
///
/// * `args` - Mutable pointer to a 64-byte [`LibTpuSafetensorsP2pLoadArgs`] descriptor.
///
/// # Safety
///
/// `args` and all pointer fields inside `*args` must be null or valid for their declared counts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_load_safetensors_sharded_p2p(
    args: *mut LibTpuSafetensorsP2pLoadArgs,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: ptr::null_mut(),
        },
        || {
            if args.is_null() {
                return crate::rust_ergonomic_api::c_status_err(&LibTpuError::NullPointer {
                    parameter: "args",
                });
            }
            // SAFETY: `args` was verified non-null above.
            let desc = unsafe { *args };
            if desc.struct_size < std::mem::size_of::<LibTpuSafetensorsP2pLoadArgs>() {
                return crate::rust_ergonomic_api::c_status_err(&LibTpuError::InvalidArgument {
                    parameter: "struct_size",
                    reason: format!(
                        "LibTpuSafetensorsP2pLoadArgs struct_size ({}) < 64",
                        desc.struct_size
                    ),
                });
            }
            if any_null(&[
                desc.client as usize,
                desc.file_path as usize,
                desc.tensor_name as usize,
                desc.device_ids as usize,
                desc.buffers_out as usize,
            ]) || desc.num_devices == 0
            {
                return crate::rust_ergonomic_api::c_status_err(&LibTpuError::NullPointer {
                    parameter: "safetensors_p2p_load_args_fields",
                });
            }
            if desc.placement > 2 {
                return crate::rust_ergonomic_api::c_status_err(&LibTpuError::InvalidArgument {
                    parameter: "placement",
                    reason: format!("Invalid CheckpointShardPlacementSpec {}", desc.placement),
                });
            }
            // SAFETY: `file_path` was checked non-null and points to a NUL-terminated C string.
            let Ok(path_str) = unsafe { CStr::from_ptr(desc.file_path) }.to_str() else {
                return crate::rust_ergonomic_api::c_status_err(&LibTpuError::InvalidArgument {
                    parameter: "file_path",
                    reason: String::from("Safetensors file_path is not valid UTF-8"),
                });
            };
            // SAFETY: `tensor_name` was checked non-null and points to a NUL-terminated C string.
            let Ok(tensor_str) = unsafe { CStr::from_ptr(desc.tensor_name) }.to_str() else {
                return crate::rust_ergonomic_api::c_status_err(&LibTpuError::InvalidArgument {
                    parameter: "tensor_name",
                    reason: String::from("Safetensors tensor_name is not valid UTF-8"),
                });
            };
            // SAFETY: `device_ids` is non-null with `num_devices` elements.
            let raw_devs = unsafe { std::slice::from_raw_parts(desc.device_ids, desc.num_devices) };
            let target_devs: Vec<DeviceId> = raw_devs.iter().copied().map(DeviceId).collect();
            let placement =
                libtpu_core::types::CheckpointShardPlacementSpec::from_raw(desc.placement);
            // SAFETY: `client` was checked non-null.
            let client_ref = unsafe { &*desc.client };
            match client_ref.inner.load_safetensors_sharded_p2p(
                std::path::Path::new(path_str),
                tensor_str,
                &target_devs,
                placement,
                desc.strict_p2p,
            ) {
                Ok(core_bufs) => {
                    let mem_ptr = client_ref
                        .memory_ptrs
                        .first()
                        .copied()
                        .unwrap_or(ptr::null_mut());
                    for (idx, core_buf) in core_bufs.into_iter().enumerate() {
                        let dev_ord = core_buf.device_id.0 as usize;
                        let dev_ptr = client_ref
                            .device_ptrs
                            .get(dev_ord)
                            .copied()
                            .unwrap_or(ptr::null_mut());
                        let handle =
                            Box::into_raw(Box::new(PJRT_Buffer::new(core_buf, dev_ptr, mem_ptr)));
                        // SAFETY: `buffers_out` has capacity for `num_devices` elements.
                        unsafe {
                            *desc.buffers_out.add(idx) = handle;
                        }
                    }
                    crate::rust_ergonomic_api::c_status_ok()
                }
                Err(e) => crate::rust_ergonomic_api::c_status_err(&e),
            }
        },
    )
}

/// Fixed-layout 64-byte C11/C++20 argument structure for [`libtpu_rs_load_orbax_ocdbt_sharded_p2p`]
/// (`LibTpuOrbaxP2pLoadArgs`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LibTpuOrbaxP2pLoadArgs {
    /// Size of this structure in bytes (`64`).
    pub struct_size: usize,
    /// Target [`PJRT_Client`] handle.
    pub client: *mut PJRT_Client,
    /// Null-terminated UTF-8 filesystem path to the `Orbax` `.ocdbt` shard.
    pub manifest_path: *const c_char,
    /// Null-terminated UTF-8 Zarr v3 array key inside the OCDBT manifest.
    pub array_key: *const c_char,
    /// Pointer to `num_devices` logical TPU device ordinals (`u32`).
    pub device_ids: *const u32,
    /// Number of target TPU devices (`>= 1`).
    pub num_devices: usize,
    /// Shard placement discriminant (`0 = ReplicatedAllChips`, `1 = RowShardedAxis0`, `2 = ColumnShardedAxis1`).
    pub placement: u8,
    /// Reject non-P2P topologies when `true`.
    pub strict_p2p: bool,
    /// Explicit 6-byte ABI alignment padding (`0`).
    pub reserved_pad: [u8; 6],
    /// Caller-allocated output array of `num_devices` `*mut PJRT_Buffer` slots.
    pub buffers_out: *mut *mut PJRT_Buffer,
}

const _: () = assert!(std::mem::size_of::<LibTpuOrbaxP2pLoadArgs>() == 64);

/// Streams an `Orbax` (`OCDBT` B-tree + Zarr v3) tensor directly into single-device or sharded
/// multi-chip [`PJRT_Buffer`] handles via BAR2 P2P (`libtpu_rs_load_orbax_ocdbt_sharded_p2p`).
///
/// # Arguments
///
/// * `args` - Mutable pointer to a 64-byte [`LibTpuOrbaxP2pLoadArgs`] descriptor.
///
/// # Safety
///
/// `args` and all pointer fields inside `*args` must be null or valid for their declared counts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_load_orbax_ocdbt_sharded_p2p(
    args: *mut LibTpuOrbaxP2pLoadArgs,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: ptr::null_mut(),
        },
        || {
            if args.is_null() {
                return crate::rust_ergonomic_api::c_status_err(&LibTpuError::NullPointer {
                    parameter: "args",
                });
            }
            // SAFETY: `args` was verified non-null above.
            let desc = unsafe { *args };
            if desc.struct_size < std::mem::size_of::<LibTpuOrbaxP2pLoadArgs>() {
                return crate::rust_ergonomic_api::c_status_err(&LibTpuError::InvalidArgument {
                    parameter: "struct_size",
                    reason: format!(
                        "LibTpuOrbaxP2pLoadArgs struct_size ({}) < 64",
                        desc.struct_size
                    ),
                });
            }
            if any_null(&[
                desc.client as usize,
                desc.manifest_path as usize,
                desc.array_key as usize,
                desc.device_ids as usize,
                desc.buffers_out as usize,
            ]) || desc.num_devices == 0
            {
                return crate::rust_ergonomic_api::c_status_err(&LibTpuError::NullPointer {
                    parameter: "orbax_p2p_load_args_fields",
                });
            }
            if desc.placement > 2 {
                return crate::rust_ergonomic_api::c_status_err(&LibTpuError::InvalidArgument {
                    parameter: "placement",
                    reason: format!("Invalid CheckpointShardPlacementSpec {}", desc.placement),
                });
            }
            // SAFETY: `manifest_path` was checked non-null and points to a NUL-terminated C string.
            let Ok(path_str) = unsafe { CStr::from_ptr(desc.manifest_path) }.to_str() else {
                return crate::rust_ergonomic_api::c_status_err(&LibTpuError::InvalidArgument {
                    parameter: "manifest_path",
                    reason: String::from("Orbax manifest_path is not valid UTF-8"),
                });
            };
            // SAFETY: `array_key` was checked non-null and points to a NUL-terminated C string.
            let Ok(array_str) = unsafe { CStr::from_ptr(desc.array_key) }.to_str() else {
                return crate::rust_ergonomic_api::c_status_err(&LibTpuError::InvalidArgument {
                    parameter: "array_key",
                    reason: String::from("Orbax array_key is not valid UTF-8"),
                });
            };
            // SAFETY: `device_ids` is non-null with `num_devices` elements.
            let raw_devs = unsafe { std::slice::from_raw_parts(desc.device_ids, desc.num_devices) };
            let target_devs: Vec<DeviceId> = raw_devs.iter().copied().map(DeviceId).collect();
            let placement =
                libtpu_core::types::CheckpointShardPlacementSpec::from_raw(desc.placement);
            // SAFETY: `client` was checked non-null.
            let client_ref = unsafe { &*desc.client };
            match client_ref.inner.load_orbax_ocdbt_sharded_p2p(
                std::path::Path::new(path_str),
                array_str,
                &target_devs,
                placement,
                desc.strict_p2p,
            ) {
                Ok(core_bufs) => {
                    let mem_ptr = client_ref
                        .memory_ptrs
                        .first()
                        .copied()
                        .unwrap_or(ptr::null_mut());
                    for (idx, core_buf) in core_bufs.into_iter().enumerate() {
                        let dev_ord = core_buf.device_id.0 as usize;
                        let dev_ptr = client_ref
                            .device_ptrs
                            .get(dev_ord)
                            .copied()
                            .unwrap_or(ptr::null_mut());
                        let handle =
                            Box::into_raw(Box::new(PJRT_Buffer::new(core_buf, dev_ptr, mem_ptr)));
                        // SAFETY: `buffers_out` has capacity for `num_devices` elements.
                        unsafe {
                            *desc.buffers_out.add(idx) = handle;
                        }
                    }
                    crate::rust_ergonomic_api::c_status_ok()
                }
                Err(e) => crate::rust_ergonomic_api::c_status_err(&e),
            }
        },
    )
}

/// Fixed-layout 80-byte C11/C++20 argument structure for [`libtpu_rs_merge_multihost_xspace_pb`]
/// (`LibTpuMultiHostXSpaceMergeArgs`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LibTpuMultiHostXSpaceMergeArgs {
    /// Size of this structure in bytes (`80`).
    pub struct_size: usize,
    /// Multi-host pod slice identifier.
    pub pod_slice_id: u32,
    /// Number of participating pod hosts (`>= 1`).
    pub num_hosts: u32,
    /// Maximum tolerated inter-host PTP/OCS clock skew in nanoseconds.
    pub skew_budget_ns: u64,
    /// Array of `num_hosts` host ordinals (`u32`).
    pub host_ids: *const u32,
    /// Array of `num_hosts` signed IEEE-1588 PTP host offsets (`i64` nanoseconds).
    pub ptp_offsets_ns: *const i64,
    /// Array of `num_hosts` pointers to serialized `XSpace` protobuf blobs.
    pub xspace_ptrs: *const *const u8,
    /// Array of `num_hosts` byte lengths for each `xspace_ptrs[i]` blob.
    pub xspace_lens: *const usize,
    /// Optional caller output buffer (`null` queries required `*out_len`).
    pub out_bytes: *mut u8,
    /// Byte capacity of `out_bytes`.
    pub max_out_len: usize,
    /// Output pointer receiving the merged `XSpace` byte length.
    pub out_len: *mut usize,
}

const _: () = assert!(std::mem::size_of::<LibTpuMultiHostXSpaceMergeArgs>() == 80);

/// Merges `num_hosts` per-host `tensorflow.profiler.XSpace` protobufs onto a unified
/// PTP/OCS-aligned pod timeline with cross-host optical ICI flow events
/// (`libtpu_rs_merge_multihost_xspace_pb`).
///
/// # Arguments
///
/// * `args` - Mutable pointer to an 80-byte [`LibTpuMultiHostXSpaceMergeArgs`] descriptor.
///
/// # Safety
///
/// `args` and all pointer fields inside `*args` must be null or valid for their declared counts.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_lines)]
pub unsafe extern "C" fn libtpu_rs_merge_multihost_xspace_pb(
    args: *mut LibTpuMultiHostXSpaceMergeArgs,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: ptr::null_mut(),
        },
        || {
            use libtpu_core::proto::MultiHostXSpaceMergerPort as _;
            if args.is_null() {
                return crate::rust_ergonomic_api::c_status_err(&LibTpuError::NullPointer {
                    parameter: "args",
                });
            }
            // SAFETY: `args` was verified non-null above.
            let desc = unsafe { *args };
            if desc.struct_size < std::mem::size_of::<LibTpuMultiHostXSpaceMergeArgs>() {
                return crate::rust_ergonomic_api::c_status_err(&LibTpuError::InvalidArgument {
                    parameter: "struct_size",
                    reason: format!(
                        "LibTpuMultiHostXSpaceMergeArgs struct_size ({}) < 80",
                        desc.struct_size
                    ),
                });
            }
            let nh = desc.num_hosts as usize;
            if nh == 0
                || any_null(&[
                    desc.host_ids as usize,
                    desc.ptp_offsets_ns as usize,
                    desc.xspace_ptrs as usize,
                    desc.xspace_lens as usize,
                    desc.out_len as usize,
                ])
            {
                return crate::rust_ergonomic_api::c_status_err(&LibTpuError::NullPointer {
                    parameter: "multihost_xspace_merge_args_fields",
                });
            }
            // SAFETY: All 4 arrays were checked non-null with `nh` elements.
            let (raw_hosts, ptp_offsets, blob_ptrs, blob_lens) = unsafe {
                (
                    std::slice::from_raw_parts(desc.host_ids, nh),
                    std::slice::from_raw_parts(desc.ptp_offsets_ns, nh),
                    std::slice::from_raw_parts(desc.xspace_ptrs, nh),
                    std::slice::from_raw_parts(desc.xspace_lens, nh),
                )
            };
            let mut inputs = Vec::with_capacity(nh);
            for (((&hid, &ptp), &pb_ptr), &pb_len) in raw_hosts
                .iter()
                .zip(ptp_offsets.iter())
                .zip(blob_ptrs.iter())
                .zip(blob_lens.iter())
            {
                let pb_slice: &[u8] = if pb_len == 0 {
                    &[]
                } else if pb_ptr.is_null() {
                    return crate::rust_ergonomic_api::c_status_err(&LibTpuError::NullPointer {
                        parameter: "xspace_ptrs[i]",
                    });
                } else {
                    // SAFETY: `pb_ptr` is non-null with `pb_len > 0` bytes.
                    unsafe { std::slice::from_raw_parts(pb_ptr, pb_len) }
                };
                inputs.push(libtpu_core::proto::MultiHostXSpaceInput {
                    host_rank: libtpu_core::types::PodSliceHostRank(hid),
                    ptp_offset_ns: libtpu_core::types::PtpClockOffsetNs(ptp),
                    xspace_pb: pb_slice,
                });
            }
            let merger = libtpu_core::proto::DefaultMultiHostXSpaceMerger;
            match merger.merge_multihost_xspaces_pb(
                desc.pod_slice_id,
                libtpu_core::types::PtpMaxSkewBudgetNs(desc.skew_budget_ns),
                libtpu_core::types::XSpaceClockAlignmentAnchorNs(0),
                &inputs,
            ) {
                Ok(encoded) => {
                    // SAFETY: `desc.out_len` was verified non-null above.
                    unsafe {
                        *desc.out_len = encoded.len();
                    }
                    if !desc.out_bytes.is_null() {
                        if desc.max_out_len < encoded.len() {
                            return crate::rust_ergonomic_api::c_status_err(
                                &LibTpuError::InvalidArgument {
                                    parameter: "max_out_len",
                                    reason: format!(
                                        "max_out_len ({}) < merged XSpace length ({})",
                                        desc.max_out_len,
                                        encoded.len()
                                    ),
                                },
                            );
                        }
                        // SAFETY: `desc.out_bytes` is non-null with capacity `>= encoded.len()`.
                        unsafe {
                            ptr::copy_nonoverlapping(
                                encoded.as_ptr(),
                                desc.out_bytes,
                                encoded.len(),
                            );
                        }
                    }
                    crate::rust_ergonomic_api::c_status_ok()
                }
                Err(e) => crate::rust_ergonomic_api::c_status_err(&e),
            }
        },
    )
}

#[cfg(test)]
#[allow(
    clippy::cognitive_complexity,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::items_after_statements
)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    #[test]
    fn test_libtpu_sdk_api_vtable_and_lifecycle() {
        let sdk_ptr = GetLibtpuSdkApi();
        assert!(!sdk_ptr.is_null());
        assert_eq!(PyInit_sdk(), sdk_ptr);
        // SAFETY: Testing all 17 LibtpuSdk_Api entrypoints with null and valid arguments.
        unsafe {
            let sdk = *sdk_ptr;
            assert_eq!(sdk.version_header, 0x0000_0001_0000_0000);

            LibtpuSdk_Error_GetMessage(ptr::null_mut());
            let mut sdk_msg_args = LibtpuSdk_Error_GetMessage_Args {
                error: ptr::null(),
                message: ptr::null(),
                message_size: 0,
            };
            assert_ne!(format!("{sdk_msg_args:?}"), "");
            LibtpuSdk_Error_GetMessage(ptr::addr_of_mut!(sdk_msg_args).cast());
            let sdk_err = LibtpuSdk_Error_GetCode(ptr::null_mut());
            assert!(!sdk_err.is_null());
            assert_ne!(format!("{:?}", *sdk_err), "");
            sdk_msg_args.error = sdk_err;
            LibtpuSdk_Error_GetMessage(ptr::addr_of_mut!(sdk_msg_args).cast());
            assert!(sdk_msg_args.message_size > 0);

            let mut sdk_code_args = LibtpuSdk_Error_GetCode_Args {
                error: ptr::null(),
                code: 0,
                pad: 0,
            };
            assert_ne!(format!("{sdk_code_args:?}"), "");
            drop(Box::from_raw(LibtpuSdk_Error_GetCode(
                ptr::addr_of_mut!(sdk_code_args).cast(),
            )));
            sdk_code_args.error = sdk_err;
            assert!(LibtpuSdk_Error_GetCode(ptr::addr_of_mut!(sdk_code_args).cast()).is_null());
            assert_eq!(sdk_code_args.code, 3);

            LibtpuSdk_Error_Destroy(ptr::null_mut());
            let mut sdk_del_args = LibtpuSdk_Error_Destroy_Args {
                error: ptr::null_mut(),
            };
            assert_ne!(format!("{sdk_del_args:?}"), "");
            LibtpuSdk_Error_Destroy(ptr::addr_of_mut!(sdk_del_args).cast());
            sdk_del_args.error = sdk_err;
            LibtpuSdk_Error_Destroy(ptr::addr_of_mut!(sdk_del_args).cast());

            drop(Box::from_raw(LibtpuSdk_Client_Create(ptr::null_mut())));
            let mut sdk_cli_args = LibtpuSdk_Client_Args {
                client: ptr::null_mut(),
            };
            assert_ne!(format!("{sdk_cli_args:?}"), "");
            assert!(LibtpuSdk_Client_Create(ptr::addr_of_mut!(sdk_cli_args).cast()).is_null());
            let sdk_client = sdk_cli_args.client;
            assert!(!sdk_client.is_null());

            drop(Box::from_raw(LibtpuSdk_GetChipCoordinates(ptr::null_mut())));
            let mut coords_args = LibtpuSdk_GetChipCoordinates_Args {
                client: ptr::null_mut(),
                coords: ptr::null(),
                num_coords: 0,
            };
            assert_ne!(format!("{coords_args:?}"), "");
            drop(Box::from_raw(LibtpuSdk_GetChipCoordinates(
                ptr::addr_of_mut!(coords_args).cast(),
            )));
            coords_args.client = sdk_client;
            assert!(LibtpuSdk_GetChipCoordinates(ptr::addr_of_mut!(coords_args).cast()).is_null());
            assert_eq!(coords_args.num_coords, 4);
            assert_ne!(format!("{:?}", *coords_args.coords), "");

            drop(Box::from_raw(LibtpuSdk_GetHostName(ptr::null_mut())));
            let mut host_args = LibtpuSdk_GetHostName_Args {
                coord: ptr::null(),
                host_name: ptr::null(),
                host_name_size: 0,
            };
            assert_ne!(format!("{host_args:?}"), "");
            drop(Box::from_raw(LibtpuSdk_GetHostName(
                ptr::addr_of_mut!(host_args).cast(),
            )));
            host_args.coord = coords_args.coords;
            assert!(LibtpuSdk_GetHostName(ptr::addr_of_mut!(host_args).cast()).is_null());
            assert!(host_args.host_name_size > 0);

            drop(Box::from_raw(LibtpuSdk_GetChipIndex(ptr::null_mut())));
            let mut cidx_args = LibtpuSdk_GetChipIndex_Args {
                coord: ptr::null(),
                chip_index: -1,
                pad: 0,
            };
            assert_ne!(format!("{cidx_args:?}"), "");
            drop(Box::from_raw(LibtpuSdk_GetChipIndex(
                ptr::addr_of_mut!(cidx_args).cast(),
            )));
            cidx_args.coord = coords_args.coords;
            assert!(LibtpuSdk_GetChipIndex(ptr::addr_of_mut!(cidx_args).cast()).is_null());
            assert_eq!(cidx_args.chip_index, 0);

            drop(Box::from_raw(LibtpuSdk_GetCartesianCoordinates(
                ptr::null_mut(),
            )));
            let mut cart_args = LibtpuSdk_GetCartesianCoordinates_Args {
                coord: ptr::null(),
                coordinates: ptr::null(),
                num_coordinates: 0,
            };
            assert_ne!(format!("{cart_args:?}"), "");
            drop(Box::from_raw(LibtpuSdk_GetCartesianCoordinates(
                ptr::addr_of_mut!(cart_args).cast(),
            )));
            cart_args.coord = coords_args.coords;
            assert!(
                LibtpuSdk_GetCartesianCoordinates(ptr::addr_of_mut!(cart_args).cast()).is_null()
            );
            assert_eq!(cart_args.num_coordinates, 3);

            drop(Box::from_raw(LibtpuSdk_GetMetric(ptr::null_mut())));
            let mut met_args = LibtpuSdk_GetMetric_Args {
                client: ptr::null_mut(),
                metric_name: ptr::null(),
                metric: ptr::null_mut(),
            };
            assert_ne!(format!("{met_args:?}"), "");
            drop(Box::from_raw(LibtpuSdk_GetMetric(
                ptr::addr_of_mut!(met_args).cast(),
            )));
            met_args.client = sdk_client;
            met_args.metric_name = c"unknown_metric".as_ptr();
            drop(Box::from_raw(LibtpuSdk_GetMetric(
                ptr::addr_of_mut!(met_args).cast(),
            )));
            met_args.metric_name = c"tpu.runtime.hbm.usage_bytes".as_ptr();
            assert!(LibtpuSdk_GetMetric(ptr::addr_of_mut!(met_args).cast()).is_null());
            assert!(!met_args.metric.is_null());
            assert!(LibtpuSdk_GetMetric(ptr::addr_of_mut!(met_args).cast()).is_null());
            assert_eq!((*sdk_cli_args.client).metrics.len(), 1);
            assert_ne!(format!("{:?}", *met_args.metric), "");

            drop(Box::from_raw(LibtpuSdk_GetMetricDescription(
                ptr::null_mut(),
            )));
            let mut mdesc_args = LibtpuSdk_GetMetricDescription_Args {
                metric: ptr::null(),
                description: ptr::null(),
                description_size: 0,
            };
            assert_ne!(format!("{mdesc_args:?}"), "");
            drop(Box::from_raw(LibtpuSdk_GetMetricDescription(
                ptr::addr_of_mut!(mdesc_args).cast(),
            )));
            mdesc_args.metric = met_args.metric;
            assert!(LibtpuSdk_GetMetricDescription(ptr::addr_of_mut!(mdesc_args).cast()).is_null());
            assert!(mdesc_args.description_size > 0);

            drop(Box::from_raw(LibtpuSdk_GetMetricValues(ptr::null_mut())));
            let mut mvals_args = LibtpuSdk_GetMetricValues_Args {
                metric: ptr::null(),
                values: ptr::null(),
                num_values: 0,
            };
            assert_ne!(format!("{mvals_args:?}"), "");
            drop(Box::from_raw(LibtpuSdk_GetMetricValues(
                ptr::addr_of_mut!(mvals_args).cast(),
            )));
            mvals_args.metric = met_args.metric;
            assert!(LibtpuSdk_GetMetricValues(ptr::addr_of_mut!(mvals_args).cast()).is_null());
            assert_eq!(mvals_args.num_values % 4, 0);

            drop(Box::from_raw(LibtpuSdk_GetRuntimeStatus(ptr::null_mut())));
            let mut rstat_args = LibtpuSdk_GetRuntimeStatus_Args {
                client: ptr::null_mut(),
                include_hlo_info: true,
                pad: [0; 7],
                status: ptr::null_mut(),
            };
            assert_ne!(format!("{rstat_args:?}"), "");
            drop(Box::from_raw(LibtpuSdk_GetRuntimeStatus(
                ptr::addr_of_mut!(rstat_args).cast(),
            )));
            rstat_args.client = sdk_client;
            assert!(LibtpuSdk_GetRuntimeStatus(ptr::addr_of_mut!(rstat_args).cast()).is_null());
            assert!(!rstat_args.status.is_null());
            assert_ne!(format!("{:?}", *rstat_args.status), "");

            drop(Box::from_raw(LibtpuSdk_RuntimeStatus_GetCoreStateSummary(
                ptr::null_mut(),
            )));
            let mut sum_args = LibtpuSdk_RuntimeStatus_GetCoreStateSummary_Args {
                status: ptr::null(),
                summary: ptr::null(),
                summary_size: 0,
            };
            assert_ne!(format!("{sum_args:?}"), "");
            drop(Box::from_raw(LibtpuSdk_RuntimeStatus_GetCoreStateSummary(
                ptr::addr_of_mut!(sum_args).cast(),
            )));
            sum_args.status = rstat_args.status;
            assert!(
                LibtpuSdk_RuntimeStatus_GetCoreStateSummary(ptr::addr_of_mut!(sum_args).cast())
                    .is_null()
            );
            assert!(sum_args.summary_size > 0);

            drop(Box::from_raw(LibtpuSdk_RuntimeStatus_Destroy(
                ptr::null_mut(),
            )));
            let mut rdel_args = LibtpuSdk_RuntimeStatus_Destroy_Args {
                status: ptr::null_mut(),
            };
            assert_ne!(format!("{rdel_args:?}"), "");
            assert!(LibtpuSdk_RuntimeStatus_Destroy(ptr::addr_of_mut!(rdel_args).cast()).is_null());
            rdel_args.status = rstat_args.status;
            assert!(LibtpuSdk_RuntimeStatus_Destroy(ptr::addr_of_mut!(rdel_args).cast()).is_null());

            drop(Box::from_raw(LibtpuSdk_RegisterDebugCallback(
                ptr::null_mut(),
            )));
            let mut reg_cb_args = LibtpuSdk_RegisterDebugCallback_Args {
                client: ptr::null_mut(),
                callback: None,
                user_data: ptr::null_mut(),
                callback_id: 0,
            };
            assert_ne!(format!("{reg_cb_args:?}"), "");
            drop(Box::from_raw(LibtpuSdk_RegisterDebugCallback(
                ptr::addr_of_mut!(reg_cb_args).cast(),
            )));
            reg_cb_args.client = sdk_client;
            assert!(
                LibtpuSdk_RegisterDebugCallback(ptr::addr_of_mut!(reg_cb_args).cast()).is_null()
            );
            assert!(reg_cb_args.callback_id > 0);
            assert_eq!(LibtpuSdk_TriggerDebugCallbacks(ptr::null()), 0);
            assert_eq!(LibtpuSdk_TriggerDebugCallbacks(sdk_client), 1);

            unsafe extern "C" fn rust_debug_cb(user_data: *mut std::ffi::c_void) {
                // SAFETY: `user_data` points to `cb_counter`.
                unsafe {
                    *user_data.cast::<u32>() += 1;
                }
            }
            let mut cb_counter = 0_u32;
            let mut real_cb_args = LibtpuSdk_RegisterDebugCallback_Args {
                client: sdk_client,
                callback: Some(rust_debug_cb),
                user_data: ptr::addr_of_mut!(cb_counter).cast(),
                callback_id: 0,
            };
            assert!(
                LibtpuSdk_RegisterDebugCallback(ptr::addr_of_mut!(real_cb_args).cast()).is_null()
            );
            assert_eq!(LibtpuSdk_TriggerDebugCallbacks(sdk_client), 2);
            assert_eq!(cb_counter, 1);
            let mut unreg_real = LibtpuSdk_UnregisterDebugCallback_Args {
                client: sdk_client,
                callback_id: real_cb_args.callback_id,
            };
            assert!(
                LibtpuSdk_UnregisterDebugCallback(ptr::addr_of_mut!(unreg_real).cast()).is_null()
            );

            drop(Box::from_raw(LibtpuSdk_UnregisterDebugCallback(
                ptr::null_mut(),
            )));
            let mut unreg_cb_args = LibtpuSdk_UnregisterDebugCallback_Args {
                client: ptr::null_mut(),
                callback_id: reg_cb_args.callback_id,
            };
            assert_ne!(format!("{unreg_cb_args:?}"), "");
            drop(Box::from_raw(LibtpuSdk_UnregisterDebugCallback(
                ptr::addr_of_mut!(unreg_cb_args).cast(),
            )));
            unreg_cb_args.client = sdk_client;
            assert!(
                LibtpuSdk_UnregisterDebugCallback(ptr::addr_of_mut!(unreg_cb_args).cast())
                    .is_null()
            );
            drop(Box::from_raw(LibtpuSdk_UnregisterDebugCallback(
                ptr::addr_of_mut!(unreg_cb_args).cast(),
            )));

            drop(Box::from_raw(LibtpuSdk_Client_Destroy(ptr::null_mut())));
            let mut null_cli_args = LibtpuSdk_Client_Args {
                client: ptr::null_mut(),
            };
            drop(Box::from_raw(LibtpuSdk_Client_Destroy(
                ptr::addr_of_mut!(null_cli_args).cast(),
            )));
            assert!(LibtpuSdk_Client_Destroy(ptr::addr_of_mut!(sdk_cli_args).cast()).is_null());

            // Phase 2 §5.3 `libtpu_rs_load_safetensors_sharded_p2p` all branches
            let null_st = libtpu_rs_load_safetensors_sharded_p2p(ptr::null_mut());
            assert_ne!(null_st.code, 0);
            libtpu_rs_status_free(null_st);

            let mut pjrt_cli: *mut PJRT_Client = ptr::null_mut();
            assert_eq!(libtpu_rs_client_create(ptr::addr_of_mut!(pjrt_cli)).code, 0);
            let dev_ids = [0_u32];
            let mut out_handles: [*mut PJRT_Buffer; 1] = [ptr::null_mut()];

            let mut small_args = LibTpuSafetensorsP2pLoadArgs {
                struct_size: 16,
                client: pjrt_cli,
                file_path: c"/tmp/x.safetensors".as_ptr(),
                tensor_name: c"w".as_ptr(),
                device_ids: dev_ids.as_ptr(),
                num_devices: 1,
                placement: 0,
                strict_p2p: false,
                reserved_pad: [0; 6],
                buffers_out: out_handles.as_mut_ptr(),
            };
            assert_ne!(format!("{small_args:?}"), "");
            let small_st = libtpu_rs_load_safetensors_sharded_p2p(ptr::addr_of_mut!(small_args));
            assert_ne!(small_st.code, 0);
            libtpu_rs_status_free(small_st);

            small_args.struct_size = std::mem::size_of::<LibTpuSafetensorsP2pLoadArgs>();
            small_args.num_devices = 0;
            let zero_dev_st = libtpu_rs_load_safetensors_sharded_p2p(ptr::addr_of_mut!(small_args));
            assert_ne!(zero_dev_st.code, 0);
            libtpu_rs_status_free(zero_dev_st);

            small_args.client = ptr::null_mut();
            small_args.num_devices = 1;
            let null_field_st =
                libtpu_rs_load_safetensors_sharded_p2p(ptr::addr_of_mut!(small_args));
            assert_ne!(null_field_st.code, 0);
            libtpu_rs_status_free(null_field_st);

            small_args.client = pjrt_cli;
            small_args.placement = 9;
            let bad_place_st =
                libtpu_rs_load_safetensors_sharded_p2p(ptr::addr_of_mut!(small_args));
            assert_ne!(bad_place_st.code, 0);
            libtpu_rs_status_free(bad_place_st);

            let bad_utf8: [u8; 2] = [0xFF, 0x00];
            small_args.placement = 0;
            small_args.file_path = bad_utf8.as_ptr().cast();
            let bad_path_st = libtpu_rs_load_safetensors_sharded_p2p(ptr::addr_of_mut!(small_args));
            assert_ne!(bad_path_st.code, 0);
            libtpu_rs_status_free(bad_path_st);

            small_args.file_path = c"/tmp/x.safetensors".as_ptr();
            small_args.tensor_name = bad_utf8.as_ptr().cast();
            let bad_tname_st =
                libtpu_rs_load_safetensors_sharded_p2p(ptr::addr_of_mut!(small_args));
            assert_ne!(bad_tname_st.code, 0);
            libtpu_rs_status_free(bad_tname_st);

            let st_tmp = std::env::temp_dir()
                .join(format!("libtpu_sdk_st_{}.safetensors", std::process::id()));
            let mut f32_payload = Vec::new();
            for val in [3.5_f32, 7.0, 10.5, 14.0] {
                f32_payload.extend_from_slice(&val.to_le_bytes());
            }
            let st_bytes = libtpu_core::hal::encode_safetensors_checkpoint_bytes(&[(
                "layer0.weight",
                "F32",
                &[2, 2],
                &f32_payload,
            )]);
            let _ = std::fs::write(&st_tmp, &st_bytes);
            let c_st_path = CString::new(st_tmp.to_string_lossy().as_bytes()).unwrap_or_default();

            small_args.file_path = c_st_path.as_ptr();
            small_args.tensor_name = c"layer0.weight".as_ptr();
            small_args.strict_p2p = true;
            let strict_err_st =
                libtpu_rs_load_safetensors_sharded_p2p(ptr::addr_of_mut!(small_args));
            assert_ne!(strict_err_st.code, 0);
            libtpu_rs_status_free(strict_err_st);

            small_args.strict_p2p = false;
            let ok_st = libtpu_rs_load_safetensors_sharded_p2p(ptr::addr_of_mut!(small_args));
            assert_eq!(ok_st.code, 0);
            let mut host_vals = [0.0_f32; 4];
            assert_eq!(
                libtpu_rs_buffer_to_host(out_handles[0], host_vals.as_mut_ptr().cast(), 16).code,
                0
            );
            assert!((host_vals[0] - 3.5_f32).abs() < 1e-6);
            assert!((host_vals[3] - 14.0_f32).abs() < 1e-6);
            libtpu_rs_buffer_destroy(out_handles[0]);
            let _ = std::fs::remove_file(&st_tmp);

            // Phase 2 §5.3 `libtpu_rs_load_orbax_ocdbt_sharded_p2p` all branches
            let null_orb_st = libtpu_rs_load_orbax_ocdbt_sharded_p2p(ptr::null_mut());
            assert_ne!(null_orb_st.code, 0);
            libtpu_rs_status_free(null_orb_st);

            let mut orb_out_handles: [*mut PJRT_Buffer; 1] = [ptr::null_mut()];
            let mut orb_args = LibTpuOrbaxP2pLoadArgs {
                struct_size: 16,
                client: pjrt_cli,
                manifest_path: c"/tmp/x.ocdbt".as_ptr(),
                array_key: c"w".as_ptr(),
                device_ids: dev_ids.as_ptr(),
                num_devices: 1,
                placement: 0,
                strict_p2p: false,
                reserved_pad: [0; 6],
                buffers_out: orb_out_handles.as_mut_ptr(),
            };
            assert_ne!(format!("{orb_args:?}"), "");
            let s1 = libtpu_rs_load_orbax_ocdbt_sharded_p2p(ptr::addr_of_mut!(orb_args));
            assert_ne!(s1.code, 0);
            libtpu_rs_status_free(s1);

            orb_args.struct_size = std::mem::size_of::<LibTpuOrbaxP2pLoadArgs>();
            orb_args.num_devices = 0;
            let s2 = libtpu_rs_load_orbax_ocdbt_sharded_p2p(ptr::addr_of_mut!(orb_args));
            assert_ne!(s2.code, 0);
            libtpu_rs_status_free(s2);

            orb_args.client = ptr::null_mut();
            orb_args.num_devices = 1;
            let s3 = libtpu_rs_load_orbax_ocdbt_sharded_p2p(ptr::addr_of_mut!(orb_args));
            assert_ne!(s3.code, 0);
            libtpu_rs_status_free(s3);

            orb_args.client = pjrt_cli;
            orb_args.placement = 9;
            let s4 = libtpu_rs_load_orbax_ocdbt_sharded_p2p(ptr::addr_of_mut!(orb_args));
            assert_ne!(s4.code, 0);
            libtpu_rs_status_free(s4);

            orb_args.placement = 0;
            orb_args.manifest_path = bad_utf8.as_ptr().cast();
            let s5 = libtpu_rs_load_orbax_ocdbt_sharded_p2p(ptr::addr_of_mut!(orb_args));
            assert_ne!(s5.code, 0);
            libtpu_rs_status_free(s5);

            orb_args.manifest_path = c"/tmp/x.ocdbt".as_ptr();
            orb_args.array_key = bad_utf8.as_ptr().cast();
            let s6 = libtpu_rs_load_orbax_ocdbt_sharded_p2p(ptr::addr_of_mut!(orb_args));
            assert_ne!(s6.code, 0);
            libtpu_rs_status_free(s6);

            let orb_tmp =
                std::env::temp_dir().join(format!("libtpu_sdk_orb_{}.ocdbt", std::process::id()));
            let orb_bytes = libtpu_core::hal::encode_orbax_ocdbt_checkpoint_bytes(&[(
                "layer0.weight",
                "float32",
                &[2, 2],
                &f32_payload,
            )]);
            let _ = std::fs::write(&orb_tmp, &orb_bytes);
            let c_orb_path = CString::new(orb_tmp.to_string_lossy().as_bytes()).unwrap_or_default();
            orb_args.manifest_path = c_orb_path.as_ptr();
            orb_args.array_key = c"layer0.weight".as_ptr();
            orb_args.strict_p2p = true;
            let s7 = libtpu_rs_load_orbax_ocdbt_sharded_p2p(ptr::addr_of_mut!(orb_args));
            assert_ne!(s7.code, 0);
            libtpu_rs_status_free(s7);

            orb_args.strict_p2p = false;
            assert_eq!(
                libtpu_rs_load_orbax_ocdbt_sharded_p2p(ptr::addr_of_mut!(orb_args)).code,
                0
            );
            libtpu_rs_buffer_destroy(orb_out_handles[0]);
            let _ = std::fs::remove_file(&orb_tmp);

            // Phase 5 §8.3 `libtpu_rs_merge_multihost_xspace_pb` all branches
            let null_xsp = libtpu_rs_merge_multihost_xspace_pb(ptr::null_mut());
            assert_ne!(null_xsp.code, 0);
            libtpu_rs_status_free(null_xsp);

            let h_ids = [0_u32, 1_u32];
            let bad_ptps = [0_i64, 200_i64];
            let good_ptps = [-4_i64, 6_i64];
            let dummy_b = [0_u8; 1];
            let pb_ptrs: [*const u8; 2] = [dummy_b.as_ptr(), ptr::null()];
            let mut pb_lens = [0_usize, 4_usize];
            let mut merged_len = 0_usize;
            let mut xsp_args = LibTpuMultiHostXSpaceMergeArgs {
                struct_size: 16,
                pod_slice_id: 3,
                num_hosts: 2,
                skew_budget_ns: 50,
                host_ids: h_ids.as_ptr(),
                ptp_offsets_ns: bad_ptps.as_ptr(),
                xspace_ptrs: pb_ptrs.as_ptr(),
                xspace_lens: pb_lens.as_ptr(),
                out_bytes: ptr::null_mut(),
                max_out_len: 0,
                out_len: ptr::addr_of_mut!(merged_len),
            };
            assert_ne!(format!("{xsp_args:?}"), "");
            let xs1 = libtpu_rs_merge_multihost_xspace_pb(ptr::addr_of_mut!(xsp_args));
            assert_ne!(xs1.code, 0);
            libtpu_rs_status_free(xs1);

            xsp_args.struct_size = std::mem::size_of::<LibTpuMultiHostXSpaceMergeArgs>();
            xsp_args.num_hosts = 0;
            let xs2 = libtpu_rs_merge_multihost_xspace_pb(ptr::addr_of_mut!(xsp_args));
            assert_ne!(xs2.code, 0);
            libtpu_rs_status_free(xs2);

            xsp_args.num_hosts = 2;
            xsp_args.out_len = ptr::null_mut();
            let xs3 = libtpu_rs_merge_multihost_xspace_pb(ptr::addr_of_mut!(xsp_args));
            assert_ne!(xs3.code, 0);
            libtpu_rs_status_free(xs3);

            xsp_args.out_len = ptr::addr_of_mut!(merged_len);
            let xs4 = libtpu_rs_merge_multihost_xspace_pb(ptr::addr_of_mut!(xsp_args));
            assert_ne!(xs4.code, 0);
            libtpu_rs_status_free(xs4);

            pb_lens = [0_usize, 0_usize];
            xsp_args.xspace_lens = pb_lens.as_ptr();
            let xs5 = libtpu_rs_merge_multihost_xspace_pb(ptr::addr_of_mut!(xsp_args));
            assert_ne!(xs5.code, 0);
            libtpu_rs_status_free(xs5);

            xsp_args.ptp_offsets_ns = good_ptps.as_ptr();
            assert_eq!(
                libtpu_rs_merge_multihost_xspace_pb(ptr::addr_of_mut!(xsp_args)).code,
                0
            );
            assert!(merged_len > 0);

            let mut out_vec = vec![0_u8; merged_len];
            xsp_args.out_bytes = out_vec.as_mut_ptr();
            xsp_args.max_out_len = 1;
            let xs6 = libtpu_rs_merge_multihost_xspace_pb(ptr::addr_of_mut!(xsp_args));
            assert_ne!(xs6.code, 0);
            libtpu_rs_status_free(xs6);

            use libtpu_core::proto::ProtoSchemaMessage as _;
            let mut host0_xspace = libtpu_core::proto::XSpaceProto::default();
            host0_xspace.hostnames.push(String::from("host0"));
            let valid_host0_pb = host0_xspace.encode_proto();
            let real_ptrs: [*const u8; 2] = [valid_host0_pb.as_ptr(), dummy_b.as_ptr()];
            let real_lens = [valid_host0_pb.len(), 0_usize];
            xsp_args.xspace_ptrs = real_ptrs.as_ptr();
            xsp_args.xspace_lens = real_lens.as_ptr();
            xsp_args.max_out_len = out_vec.len();
            assert_eq!(
                libtpu_rs_merge_multihost_xspace_pb(ptr::addr_of_mut!(xsp_args)).code,
                0
            );

            libtpu_rs_client_destroy(pjrt_cli);
        }
    }
}
