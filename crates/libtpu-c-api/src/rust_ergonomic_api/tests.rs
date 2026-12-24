//! Unit tests for the ergonomic `libtpu_rs_*` C/C++/Python FFI surface.

#![allow(clippy::too_many_lines, unused_imports)]

#[allow(clippy::wildcard_imports)]
use super::*;
use crate::pjrt_buffer_api::{PJRT_Buffer_DynamicDimensionIndices, PJRT_Buffer_ReadyEvent};
use crate::pjrt_client_api::{
    PJRT_Client_CreateAliasBuffer, PJRT_Client_CreateErrorBuffer, PJRT_Client_FulfillAliasBuffer,
    PJRT_Client_UpdateGlobalProcessInfo, PJRT_TopologyDescription_MakeCanonicalShapeForMemorySpace,
};
use crate::pjrt_error_api::{PJRT_Error_Destroy, PJRT_Event_Destroy, PJRT_Event_Error};

/// Dummy `TpuDriver` completion callback incrementing a stack `usize` counter.
///
/// # Arguments
///
/// * `_st` - Unused `TpuStatus*`.
/// * `user_arg` - Writable `usize*` counter.
///
/// # Safety
///
/// `user_arg` must be null or point to a valid `usize` counter.
pub(super) unsafe extern "C" fn test_driver_cb(
    _st: *mut crate::tpu_driver_types::TpuStatus,
    user_arg: *mut std::ffi::c_void,
) {
    if !user_arg.is_null() {
        // SAFETY: `user_arg` points to `cb_counter`.
        unsafe {
            *user_arg.cast::<usize>() += 1;
        }
    }
}

/// Test `OpenXLA` Typed FFI v0.2 handler doubling each `f32` element.
///
/// # Arguments
///
/// * `frame` - Pointer to [`crate::extensions::XLA_FFI_CallFrame`].
///
/// # Safety
///
/// `frame` must be null or point to a valid `XLA_FFI_CallFrame`.
pub(super) unsafe extern "C" fn test_xla_ffi_ok_handler(
    frame: *mut crate::extensions::XLA_FFI_CallFrame,
) -> *mut crate::pjrt_types::PJRT_Error {
    if !frame.is_null() {
        // SAFETY: `frame` is non-null and initialized by `libtpu_rs_register_ffi_handler`.
        unsafe {
            let f = &*frame;
            if f.num_args > 0 && !f.args.is_null() && f.num_rets > 0 && !f.rets.is_null() {
                let in_b = &*(*f.args);
                let out_b = &mut *(*f.rets);
                if !in_b.data.is_null() && !out_b.data.is_null() {
                    let in_f32 = in_b.data.cast::<f32>();
                    let out_f32 = out_b.data.cast::<f32>();
                    for i in 0..4 {
                        *out_f32.add(i) = (*in_f32.add(i)) * 2.0;
                    }
                }
            }
        }
    }
    ptr::null_mut()
}

/// Test `OpenXLA` Typed FFI v0.2 handler returning a non-null [`crate::pjrt_types::PJRT_Error`].
///
/// # Arguments
///
/// * `_frame` - Pointer to [`crate::extensions::XLA_FFI_CallFrame`].
///
/// # Safety
///
/// `_frame` may be any pointer; it is not dereferenced.
pub(super) unsafe extern "C" fn test_xla_ffi_err_handler(
    _frame: *mut crate::extensions::XLA_FFI_CallFrame,
) -> *mut crate::pjrt_types::PJRT_Error {
    Box::into_raw(Box::new(crate::pjrt_types::PJRT_Error {
        error: LibTpuError::InvalidArgument {
            parameter: "frame",
            reason: String::from("synthetic FFI error"),
        },
        c_message: std::ffi::CString::new("err").unwrap_or_default(),
    }))
}

/// Unit tests for `libtpu_rs_*` client, buffer, P2P, compile, execute, and coordinator APIs.
///
mod client_buffer_exec_tests;
/// Unit tests for `libtpu_rs_*` Typed FFI, CSR lookup, `BarnaCore`, telemetry, and sensors.
///
mod ffi_telemetry_sensor_tests;
