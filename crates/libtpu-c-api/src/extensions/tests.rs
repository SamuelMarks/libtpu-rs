//! Layer 1 (negative/error contract) and Layer 2 (real-handle behavioral lifecycle) tests
//! for all 18 `libtpu==0.0.54` PJRT extensions (`EXT_01_FFI` .. `EXT_18_PROFILER`).
#![allow(unused_imports)]
#![allow(
    clippy::cognitive_complexity,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::items_after_statements,
    clippy::float_cmp
)]

#[allow(clippy::wildcard_imports)]
use super::*;
use crate::pjrt_buffer_api::{PJRT_Buffer_Destroy, PJRT_Buffer_ToHostBuffer};
use crate::pjrt_client_api::{
    PJRT_Client_BufferFromHostBuffer, PJRT_Client_Compile, PJRT_Client_Create, PJRT_Client_Destroy,
};
use crate::pjrt_error_api::{PJRT_Error_Destroy, PJRT_Error_GetCode, PJRT_Event_Destroy};
use crate::pjrt_executable_api::PJRT_LoadedExecutable_Destroy;
use crate::pjrt_helpers::pjrt_serialized_artifact_deleter;
use crate::pjrt_types::{
    PJRT_Buffer, PJRT_Buffer_Destroy_Args, PJRT_Buffer_ToHostBuffer_Args, PJRT_Client,
    PJRT_Client_BufferFromHostBuffer_Args, PJRT_Client_Compile_Args, PJRT_Client_Create_Args,
    PJRT_Client_Destroy_Args, PJRT_Error_Destroy_Args, PJRT_Error_GetCode_Args,
    PJRT_Event_Destroy_Args, PJRT_LoadedExecutable, PJRT_LoadedExecutable_Destroy_Args,
    PJRT_Program,
};

/// Asserts that `err_ptr` is a non-null [`PJRT_Error`] with exact `expected_code`, then frees it.
///
/// # Arguments
///
/// * `err_ptr` - Returned `PJRT_Error*` pointer to validate and free.
/// * `expected_code` - Expected `PJRT_Error_Code` integer (`3` = `INVALID_ARGUMENT`, etc.).
///
/// # Safety
///
/// `err_ptr` must be a valid heap-allocated `PJRT_Error*`.
#[track_caller]
pub(super) unsafe fn assert_and_free_pjrt_error(err_ptr: *mut PJRT_Error, expected_code: i32) {
    assert!(!err_ptr.is_null());
    let mut code_args = PJRT_Error_GetCode_Args {
        struct_size: size_of::<PJRT_Error_GetCode_Args>(),
        extension_start: ptr::null_mut(),
        error: err_ptr,
        code: 0,
    };
    // SAFETY: `code_args` and `err_ptr` are valid.
    unsafe {
        assert!(PJRT_Error_GetCode(ptr::addr_of_mut!(code_args).cast()).is_null());
    }
    assert_eq!(code_args.code, expected_code);
    let mut del_args = PJRT_Error_Destroy_Args {
        struct_size: size_of::<PJRT_Error_Destroy_Args>(),
        extension_start: ptr::null_mut(),
        error: err_ptr,
    };
    // SAFETY: Destroying `err_ptr`.
    unsafe {
        PJRT_Error_Destroy(ptr::addr_of_mut!(del_args).cast());
    }
}

/// Allocates a 1-D `F32` [`PJRT_Buffer`] initialized from `vals` on device 0 of `client`.
///
/// # Arguments
///
/// * `client` - Valid `PJRT_Client*` handle.
/// * `vals` - Host `f32` values to upload.
///
/// # Safety
///
/// `client` must point to a valid [`PJRT_Client`].
pub(super) unsafe fn upload_f32_buffer(client: *mut PJRT_Client, vals: &[f32]) -> *mut PJRT_Buffer {
    // SAFETY: `client` is valid.
    let dev0 = unsafe { *(*client).device_ptrs.first().unwrap_or(&ptr::null_mut()) };
    // SAFETY: `client` is valid.
    let mem0 = unsafe { *(*client).memory_ptrs.first().unwrap_or(&ptr::null_mut()) };
    let dims = [i64::try_from(vals.len()).unwrap_or(0)];
    let mut h2d = PJRT_Client_BufferFromHostBuffer_Args {
        struct_size: size_of::<PJRT_Client_BufferFromHostBuffer_Args>(),
        extension_start: ptr::null_mut(),
        client,
        data: vals.as_ptr().cast(),
        element_type: 11,
        pad0: 0,
        dims: dims.as_ptr(),
        num_dims: 1,
        byte_strides: ptr::null(),
        num_byte_strides: 0,
        host_buffer_semantics: 0,
        pad1: 0,
        device: dev0,
        memory: mem0,
        device_layout: ptr::null(),
        done_with_host_buffer: ptr::null_mut(),
        out_buffer: ptr::null_mut(),
    };
    // SAFETY: `h2d` is valid.
    unsafe {
        assert!(PJRT_Client_BufferFromHostBuffer(ptr::addr_of_mut!(h2d).cast()).is_null());
        let mut ev_del = PJRT_Event_Destroy_Args {
            struct_size: size_of::<PJRT_Event_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            event: h2d.done_with_host_buffer,
        };
        assert!(PJRT_Event_Destroy(ptr::addr_of_mut!(ev_del).cast()).is_null());
    }
    h2d.out_buffer
}

/// Reads `len` `f32` elements from `buf` back to host memory.
///
/// # Arguments
///
/// * `buf` - Valid `PJRT_Buffer*` handle.
/// * `len` - Number of `f32` elements to read.
///
/// # Safety
///
/// `buf` must point to a valid [`PJRT_Buffer`] of `len` `f32` elements.
pub(super) unsafe fn download_f32_buffer(buf: *mut PJRT_Buffer, len: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; len];
    let mut d2h = PJRT_Buffer_ToHostBuffer_Args {
        struct_size: size_of::<PJRT_Buffer_ToHostBuffer_Args>(),
        extension_start: ptr::null_mut(),
        src: buf,
        host_layout: ptr::null_mut(),
        dst: out.as_mut_ptr().cast(),
        dst_size: len * size_of::<f32>(),
        event: ptr::null_mut(),
    };
    // SAFETY: `d2h` is valid.
    unsafe {
        assert!(PJRT_Buffer_ToHostBuffer(ptr::addr_of_mut!(d2h).cast()).is_null());
        let mut ev_del = PJRT_Event_Destroy_Args {
            struct_size: size_of::<PJRT_Event_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            event: d2h.event,
        };
        assert!(PJRT_Event_Destroy(ptr::addr_of_mut!(ev_del).cast()).is_null());
    }
    out
}

/// Dummy C error handler invoked during Megascale error handler registration tests.
///
/// # Arguments
///
/// * `_ctx` - Opaque callback context pointer.
///
/// # Safety
///
/// Safe to invoke with any pointer value.
pub(super) unsafe extern "C" fn dummy_megascale_err_cb(_ctx: *mut std::ffi::c_void) {}

/// Dummy user-data deleter recording invocation count for `PJRT_FFI_UserData_Add`.
///
/// # Arguments
///
/// * `data` - Pointer to an `AtomicUsize` counter.
///
/// # Safety
///
/// `data` must point to a valid `std::sync::atomic::AtomicUsize`.
pub(super) unsafe extern "C" fn dummy_ffi_user_data_deleter(data: *mut std::ffi::c_void) {
    // SAFETY: `data` points to `AtomicUsize` in the test stack frame.
    unsafe {
        (*data.cast::<std::sync::atomic::AtomicUsize>())
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Dummy `OpenXLA` Typed FFI custom-call handler returning null (`OK`).
///
/// # Arguments
///
/// * `_call_frame` - Pointer to `XLA_FFI_CallFrame`.
///
/// # Safety
///
/// Safe to invoke with any pointer.
pub(super) unsafe extern "C" fn dummy_typed_ffi_handler(
    _call_frame: *mut XLA_FFI_CallFrame,
) -> *mut PJRT_Error {
    ptr::null_mut()
}

/// Dummy runtime callback invoked via `PJRT_Callback_InvokeCallback`.
///
/// # Arguments
///
/// * `_payload` - Callback payload pointer.
/// * `user_arg` - Pointer to a `usize` counter incremented on invocation.
///
/// # Safety
///
/// `user_arg` must point to a writable `usize`.
pub(super) unsafe extern "C" fn dummy_runtime_cb(
    _payload: *mut std::ffi::c_void,
    user_arg: *mut std::ffi::c_void,
) {
    // SAFETY: `user_arg` points to `usize` in the test stack frame.
    unsafe {
        *user_arg.cast::<usize>() += 1;
    }
}

/// Dummy cross-host transfer descriptor callback recording invocation.
///
/// # Arguments
///
/// * `user_arg` - Pointer to a `usize` counter.
/// * `_desc` - Serialized descriptor bytes pointer.
/// * `desc_len` - Serialized descriptor byte length.
///
/// # Safety
///
/// `user_arg` must point to a writable `usize`.
pub(super) unsafe extern "C" fn dummy_xh_desc_cb(
    _desc: *const std::os::raw::c_char,
    desc_len: usize,
    user_arg: *mut std::ffi::c_void,
) {
    // SAFETY: `user_arg` points to `usize` in the test stack frame.
    unsafe {
        *user_arg.cast::<usize>() += desc_len;
    }
}

/// Helper returning a heap-allocated `PJRT_Error*` via `PLUGIN_Profiler_Create(null)` for profiler error tests.
///
/// # Safety
///
/// Caller must destroy the returned `PJRT_Error*` via `PLUGIN_Profiler_Error_Destroy`.
pub(super) unsafe fn PJRT_Error_From_Code_Profiler_Helper() -> *mut PJRT_Error {
    // SAFETY: Passing null to `PLUGIN_Profiler_Create` returns a fresh `PJRT_Error*`.
    unsafe { PLUGIN_Profiler_Create(ptr::null_mut()) }
}

/// Dummy unwind invoker exercising `dispatch_erased_extension_args` panic containment without `panic!`.
///
/// # Arguments
///
/// * `_raw_args` - Unused args pointer.
/// * `_handler_ref` - Unused handler pointer.
///
/// # Safety
///
/// Always unwinds via `std::panic::resume_unwind`.
pub(super) unsafe fn unwinding_ext_invoker(
    _raw_args: *mut std::ffi::c_void,
    _handler_ref: *const std::ffi::c_void,
) {
    std::panic::resume_unwind(Box::new("simulated extension unwind"));
}

/// Dummy fallible unwind invoker exercising `dispatch_erased_fallible_extension_args` panic containment without `panic!`.
///
/// # Arguments
///
/// * `_raw_args` - Unused args pointer.
/// * `_handler_ref` - Unused handler pointer.
///
/// # Safety
///
/// Always unwinds via `std::panic::resume_unwind`.
pub(super) unsafe fn unwinding_fallible_ext_invoker(
    _raw_args: *mut std::ffi::c_void,
    _handler_ref: *const std::ffi::c_void,
) -> *mut PJRT_Error {
    std::panic::resume_unwind(Box::new("simulated fallible extension unwind"))
}

/// Extension chain layout, Layer-1 negative contracts, and Layer-2 real-handle lifecycles.
///
mod chain_handle_lifecycle_tests;
/// Exhaustive compiler, executable, memory, collectives, and profiler extension tests.
///
mod compiler_memory_profiler_tests;
/// Exhaustive edge and error contracts for collectives, FFI, compiler, executable, and memory.
///
mod exhaustive_closure_part1_tests;
/// Exhaustive edge and error contracts for `MegaScale`, profiler, and remaining branches.
///
mod exhaustive_closure_part2_tests;
/// Legacy struct-size negotiation, unwind containment, and compact `OpenXLA` ABI tests.
///
mod legacy_unwind_abi_tests;
/// Exhaustive `PJRT_Megascale_*` (33 slots) and `PJRT_TpuTopology_*` (32 slots) tests.
///
mod megascale_topology_tests;
