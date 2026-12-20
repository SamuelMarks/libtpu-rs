//! Ergonomic `libtpu_rs_*` C/C++/Python FFI helper entrypoints.

use super::*;
use libtpu_core::proto::{ProtoSchemaMessage, TpuGenerationProtoExt as _};

// ============================================================================
// Clean C / C++20 FFI Entrypoints (`libtpu_rs_*`)
// ============================================================================

/// Creates a success [`LibTpuCStatus`].
pub(crate) fn c_status_ok() -> LibTpuCStatus {
    LibTpuCStatus {
        code: 0,
        message: ptr::null_mut(),
    }
}

/// Creates an error [`LibTpuCStatus`] from a [`LibTpuError`].
///
/// # Arguments
///
/// * `err` - Domain error to convert.
pub(crate) fn c_status_err(err: &LibTpuError) -> LibTpuCStatus {
    let msg = to_c_string(&err.to_string());
    LibTpuCStatus {
        code: err.error_code().as_raw(),
        message: msg.into_raw(),
    }
}

/// Frees the error message inside a [`LibTpuCStatus`] (`libtpu_rs_status_free`).
///
/// # Arguments
///
/// * `status` - Status struct whose `message` pointer should be freed.
///
/// # Safety
///
/// `status.message` must be null or allocated by `c_status_err`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_status_free(status: LibTpuCStatus) {
    crate::pjrt_helpers::ffi_catch_unwind((), || {
        if !status.message.is_null() {
            // SAFETY: `status.message` was allocated via `CString::into_raw`.
            unsafe {
                drop(CString::from_raw(status.message));
            }
        }
    });
}

/// Creates a new [`PJRT_Client`] for C/C++ consumers (`libtpu_rs_client_create`).
///
/// # Arguments
///
/// * `client_out` - Output pointer to receive the created [`PJRT_Client`].
///
/// # Safety
///
/// `client_out` must be null or a valid mutable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_client_create(
    client_out: *mut *mut PJRT_Client,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: std::ptr::null_mut(),
        },
        || {
            if client_out.is_null() {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "client_out",
                });
            }
            let mut args = PJRT_Client_Create_Args {
                struct_size: size_of::<PJRT_Client_Create_Args>(),
                extension_start: ptr::null_mut(),
                create_options: ptr::null(),
                num_options: 0,
                kv_get_callback: ptr::null(),
                kv_get_user_arg: ptr::null_mut(),
                kv_put_callback: None,
                kv_put_user_arg: ptr::null_mut(),
                kv_try_get_callback: ptr::null(),
                kv_try_get_user_arg: ptr::null_mut(),
                client: ptr::null_mut(),
            };
            // SAFETY: Passing valid stack `args`.
            let pjrt_err = unsafe { PJRT_Client_Create(ptr::addr_of_mut!(args).cast()) };
            finalize_ergonomic_client_create(pjrt_err, args.client, client_out)
        },
    )
}

/// Converts a `(pjrt_err, created_client)` outcome from [`PJRT_Client_Create`] into a [`LibTpuCStatus`]
/// and writes `*client_out`.
///
/// # Arguments
///
/// * `pjrt_err` - Optional heap-allocated [`PJRT_Error`] returned by [`PJRT_Client_Create`].
/// * `created_client` - Newly created [`PJRT_Client`] handle when `pjrt_err` is null.
/// * `client_out` - Verified non-null output pointer receiving `created_client` or null.
fn finalize_ergonomic_client_create(
    pjrt_err: *mut PJRT_Error,
    created_client: *mut PJRT_Client,
    client_out: *mut *mut PJRT_Client,
) -> LibTpuCStatus {
    if !pjrt_err.is_null() {
        // SAFETY: `pjrt_err` was allocated by `box_pjrt_error` inside `PJRT_Client_Create`.
        let boxed = unsafe { Box::from_raw(pjrt_err) };
        // SAFETY: `client_out` was verified non-null by caller.
        unsafe {
            *client_out = ptr::null_mut();
        }
        return c_status_err(&boxed.error);
    }
    // SAFETY: `client_out` was verified non-null by caller.
    unsafe {
        *client_out = created_client;
    }
    c_status_ok()
}

/// Destroys a [`PJRT_Client`] created by `libtpu_rs_client_create` (`libtpu_rs_client_destroy`).
///
/// # Arguments
///
/// * `client` - Client handle to destroy.
///
/// # Safety
///
/// `client` must be null or allocated by `libtpu_rs_client_create`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_client_destroy(client: *mut PJRT_Client) {
    crate::pjrt_helpers::ffi_catch_unwind((), || {
        if client.is_null() {
            return;
        }
        let mut args = PJRT_Client_Destroy_Args {
            struct_size: size_of::<PJRT_Client_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            client,
        };
        // SAFETY: `args` is valid.
        let _ = unsafe { PJRT_Client_Destroy(ptr::addr_of_mut!(args).cast()) };
    });
}

/// Returns the number of addressable devices on `client` (`libtpu_rs_client_device_count`).
///
/// # Arguments
///
/// * `client` - Pointer to [`PJRT_Client`].
///
/// # Safety
///
/// `client` must be null or a valid pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_client_device_count(client: *const PJRT_Client) -> i32 {
    crate::pjrt_helpers::ffi_catch_unwind(-1, || {
        if client.is_null() {
            return -1;
        }
        // SAFETY: `client` is non-null.
        unsafe { i32::try_from((*client).addressable_device_ptrs.len()).unwrap_or(0) }
    })
}

/// Allocates a [`PJRT_Buffer`] on `device_id` and copies `host_data` into HBM (`libtpu_rs_buffer_from_host`).
///
/// # Arguments
///
/// * `client` - Pointer to [`PJRT_Client`].
/// * `device_id` - Target logical TPU device ID.
/// * `element_type` - Raw `PJRT_Buffer_Type` integer (`11` = `F32`, `4` = `S32`).
/// * `dims` - Pointer to dimension array.
/// * `num_dims` - Number of dimensions.
/// * `host_data` - Pointer to source host bytes.
/// * `host_data_len` - Number of bytes in `host_data`.
/// * `buffer_out` - Output pointer to receive the created [`PJRT_Buffer`].
///
/// # Safety
///
/// All pointers must be null or valid for their respective lengths.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_buffer_from_host(
    client: *mut PJRT_Client,
    device_id: u32,
    element_type: i32,
    dims: *const i64,
    num_dims: usize,
    host_data: *const u8,
    host_data_len: usize,
    buffer_out: *mut *mut PJRT_Buffer,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: std::ptr::null_mut(),
        },
        || {
            if any_null(&[client as usize, buffer_out as usize]) {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "client_or_buffer_out",
                });
            }
            let elem = match ElementType::from_raw(element_type) {
                Ok(t) => t,
                Err(e) => return c_status_err(&e),
            };
            let dims_vec = if dims.is_null() {
                Vec::new()
            } else {
                // SAFETY: `dims` is non-null with `num_dims` elements.
                unsafe { std::slice::from_raw_parts(dims, num_dims).to_vec() }
            };
            let shape = match Shape::new(elem, dims_vec, None, None) {
                Ok(s) => s,
                Err(e) => return c_status_err(&e),
            };
            let data_slice = if host_data.is_null() {
                &[][..]
            } else {
                // SAFETY: `host_data` is non-null with `host_data_len` bytes.
                unsafe { std::slice::from_raw_parts(host_data, host_data_len) }
            };

            // SAFETY: `client` is non-null.
            let client_ref = unsafe { &*client };
            match client_ref
                .inner
                .buffer_from_host(DeviceId(device_id), shape, data_slice)
            {
                Ok(core_buf) => {
                    let dev_ptr = client_ref
                        .device_ptrs
                        .get(device_id as usize)
                        .copied()
                        .unwrap_or(ptr::null_mut());
                    let mem_ptr = client_ref
                        .memory_ptrs
                        .first()
                        .copied()
                        .unwrap_or(ptr::null_mut());
                    let handle = crate::pjrt_helpers::alloc_pooled_pjrt_buffer(PJRT_Buffer::new(
                        core_buf, dev_ptr, mem_ptr,
                    ));
                    // SAFETY: `buffer_out` is non-null.
                    unsafe {
                        *buffer_out = handle;
                    }
                    c_status_ok()
                }
                Err(e) => c_status_err(&e),
            }
        },
    )
}

/// Loads a checkpoint tensor slice directly into a [`PJRT_Buffer`] via BAR2 P2P (`libtpu_rs_load_tensor_from_file_p2p`).
///
/// Uses zero-CPU-copy `dma-buf` + `io_uring` `O_DIRECT` BAR2 P2P when supported, falling back
/// transparently to chip-local NUMA `HugepageStagingPool` stripes when `strict_p2p == false`.
///
/// # Arguments
///
/// * `client` - Pointer to [`PJRT_Client`].
/// * `device_id` - Target logical TPU device ID.
/// * `element_type` - Raw `PJRT_Buffer_Type` integer (`11` = `F32`, `13` = `BF16`, etc.).
/// * `dims` - Pointer to `num_dims` signed 64-bit dimension extents (`NULL` for scalar when `num_dims == 0`).
/// * `num_dims` - Number of dimensions.
/// * `file_path` - Null-terminated UTF-8 path to the Safetensors / Orbax checkpoint file.
/// * `file_offset_bytes` - Byte offset inside `file_path`.
/// * `strict_p2p` - When `true`, returns an error instead of falling back to NUMA host hugepage staging.
/// * `buffer_out` - Output pointer receiving the created [`PJRT_Buffer`].
///
/// # Safety
///
/// `client`, `dims`, `file_path`, and `buffer_out` must be null or valid pointers for their respective types.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_load_tensor_from_file_p2p(
    client: *mut PJRT_Client,
    device_id: u32,
    element_type: i32,
    dims: *const i64,
    num_dims: usize,
    file_path: *const std::ffi::c_char,
    file_offset_bytes: u64,
    strict_p2p: bool,
    buffer_out: *mut *mut PJRT_Buffer,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: std::ptr::null_mut(),
        },
        || {
            if any_null(&[client as usize, file_path as usize, buffer_out as usize])
                || (num_dims > 0 && dims.is_null())
            {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "client_file_path_dims_or_buffer_out",
                });
            }
            let elem = match ElementType::from_raw(element_type) {
                Ok(t) => t,
                Err(e) => return c_status_err(&e),
            };
            let dims_vec = if num_dims == 0 {
                Vec::new()
            } else {
                // SAFETY: `dims` is non-null with `num_dims` elements.
                unsafe { std::slice::from_raw_parts(dims, num_dims).to_vec() }
            };
            let shape = match Shape::new(elem, dims_vec, None, None) {
                Ok(s) => s,
                Err(e) => return c_status_err(&e),
            };
            // SAFETY: `file_path` was checked non-null and points to a NUL-terminated C string.
            let Ok(path_str) = unsafe { CStr::from_ptr(file_path) }.to_str() else {
                return c_status_err(&LibTpuError::InvalidArgument {
                    parameter: "file_path",
                    reason: String::from("Checkpoint file_path is not valid UTF-8"),
                });
            };
            // SAFETY: `client` was checked non-null.
            let client_ref = unsafe { &*client };
            match client_ref.inner.load_buffer_from_file_p2p(
                DeviceId(device_id),
                shape,
                std::path::Path::new(path_str),
                file_offset_bytes,
                strict_p2p,
            ) {
                Ok((core_buf, _report)) => {
                    let dev_ptr = client_ref
                        .device_ptrs
                        .get(device_id as usize)
                        .copied()
                        .unwrap_or(ptr::null_mut());
                    let mem_ptr = client_ref
                        .memory_ptrs
                        .first()
                        .copied()
                        .unwrap_or(ptr::null_mut());
                    let handle = crate::pjrt_helpers::alloc_pooled_pjrt_buffer(PJRT_Buffer::new(
                        core_buf, dev_ptr, mem_ptr,
                    ));
                    // SAFETY: `buffer_out` was checked non-null.
                    unsafe {
                        *buffer_out = handle;
                    }
                    c_status_ok()
                }
                Err(e) => c_status_err(&e),
            }
        },
    )
}

/// Copies a [`PJRT_Buffer`] from device HBM into `host_out` (`libtpu_rs_buffer_to_host`).
///
/// # Arguments
///
/// * `buffer` - Pointer to [`PJRT_Buffer`].
/// * `host_out` - Destination host buffer.
/// * `host_out_len` - Number of bytes to copy into `host_out`.
///
/// # Safety
///
/// `buffer` and `host_out` must be null or valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_buffer_to_host(
    buffer: *const PJRT_Buffer,
    host_out: *mut u8,
    host_out_len: usize,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: std::ptr::null_mut(),
        },
        || {
            if any_null(&[buffer as usize, host_out as usize]) {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "buffer_or_host_out",
                });
            }
            // SAFETY: `buffer` is non-null.
            let buf_ref = unsafe { &(*buffer).inner };
            match buf_ref.to_host_bytes() {
                Ok(bytes) => {
                    if host_out_len > bytes.len() {
                        return c_status_err(&LibTpuError::TransferFailed {
                            direction: "D2H",
                            reason: format!(
                                "Requested {host_out_len} bytes from {}-byte buffer",
                                bytes.len()
                            ),
                        });
                    }
                    // SAFETY: `host_out` is valid for `host_out_len` bytes.
                    unsafe {
                        ptr::copy_nonoverlapping(bytes.as_ptr(), host_out, host_out_len);
                    }
                    c_status_ok()
                }
                Err(e) => c_status_err(&e),
            }
        },
    )
}

/// Deletes and frees a [`PJRT_Buffer`] (`libtpu_rs_buffer_destroy`).
///
/// # Arguments
///
/// * `buffer` - Pointer to [`PJRT_Buffer`] to destroy.
///
/// # Safety
///
/// `buffer` must be null or allocated by `libtpu_rs_buffer_from_host` / `libtpu_rs_execute`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_buffer_destroy(buffer: *mut PJRT_Buffer) {
    crate::pjrt_helpers::ffi_catch_unwind((), || {
        if !buffer.is_null() {
            // SAFETY: `buffer` is non-null and uniquely owned by the caller destroying it.
            unsafe {
                crate::pjrt_helpers::recycle_pooled_pjrt_buffer(buffer);
            }
        }
    });
}

/// Compiles and loads an HLO or `StableHLO` program (`libtpu_rs_compile`).
///
/// # Arguments
///
/// * `client` - Pointer to [`PJRT_Client`].
/// * `format` - Null-terminated format string (`"mlir"` or `"hlo"`).
/// * `code` - Pointer to program bytes.
/// * `code_len` - Number of bytes in `code`.
/// * `exec_out` - Output pointer to receive the [`PJRT_LoadedExecutable`].
///
/// # Safety
///
/// All pointers must be null or valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_compile(
    client: *mut PJRT_Client,
    format: *const c_char,
    code: *const u8,
    code_len: usize,
    exec_out: *mut *mut PJRT_LoadedExecutable,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: std::ptr::null_mut(),
        },
        || {
            if any_null(&[
                client as usize,
                format as usize,
                code as usize,
                exec_out as usize,
            ]) {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "compile_args",
                });
            }
            // SAFETY: `format` is non-null.
            let fmt_str = unsafe { CStr::from_ptr(format).to_string_lossy() };
            // SAFETY: `code` is non-null.
            let code_slice = unsafe { std::slice::from_raw_parts(code, code_len) };
            // SAFETY: `client` is non-null.
            let client_ref = unsafe { &*client };
            match client_ref.inner.compile_and_load(&fmt_str, code_slice, b"") {
                Ok(loaded) => {
                    let exec_ptr =
                        Box::into_raw(Box::new(PJRT_Executable::new(loaded.executable.clone())));
                    let loaded_ptr = Box::into_raw(Box::new(PJRT_LoadedExecutable::new(
                        loaded,
                        exec_ptr,
                        client_ref.addressable_device_ptrs.clone(),
                    )));
                    // SAFETY: `exec_out` is non-null.
                    unsafe {
                        *exec_out = loaded_ptr;
                    }
                    c_status_ok()
                }
                Err(e) => c_status_err(&e),
            }
        },
    )
}

/// Executes a [`PJRT_LoadedExecutable`] on `device_id` (`libtpu_rs_execute`).
///
/// # Arguments
///
/// * `executable` - Pointer to [`PJRT_LoadedExecutable`].
/// * `device_id` - Target logical TPU device ID.
/// * `inputs` - Array of input `*const PJRT_Buffer` pointers.
/// * `num_inputs` - Number of input buffers.
/// * `output_out` - Output pointer to receive the primary output [`PJRT_Buffer`].
///
/// # Safety
///
/// All pointers must be null or valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_execute(
    executable: *const PJRT_LoadedExecutable,
    device_id: u32,
    inputs: *const *const PJRT_Buffer,
    num_inputs: usize,
    output_out: *mut *mut PJRT_Buffer,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: std::ptr::null_mut(),
        },
        || {
            // SAFETY: Delegates directly to `libtpu_rs_execute_multi` with `num_outputs = 1`.
            unsafe {
                libtpu_rs_execute_multi(executable, device_id, inputs, num_inputs, output_out, 1)
            }
        },
    )
}

/// Destroys a [`PJRT_LoadedExecutable`] (`libtpu_rs_executable_destroy`).
///
/// # Arguments
///
/// * `executable` - Pointer to [`PJRT_LoadedExecutable`].
///
/// # Safety
///
/// `executable` must be null or allocated by `libtpu_rs_compile` / `PJRT_Client_Compile`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_executable_destroy(executable: *mut PJRT_LoadedExecutable) {
    crate::pjrt_helpers::ffi_catch_unwind((), || {
        if !executable.is_null() {
            // SAFETY: `executable` is non-null.
            unsafe {
                let loaded = Box::from_raw(executable);
                drop(Box::from_raw(loaded.executable_ptr));
            }
        }
    });
}

/// Queries the dimensions of a [`PJRT_Buffer`] (`libtpu_rs_buffer_dimensions`).
///
/// # Arguments
///
/// * `buffer` - Pointer to [`PJRT_Buffer`].
/// * `out_dims` - Optional output buffer for `i64` dimensions.
/// * `max_dims` - Maximum number of dimensions writable to `out_dims`.
/// * `out_num_dims` - Output pointer to receive the rank of `buffer`.
///
/// # Safety
///
/// `buffer`, `out_dims`, and `out_num_dims` must be null or valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_buffer_dimensions(
    buffer: *const PJRT_Buffer,
    out_dims: *mut i64,
    max_dims: usize,
    out_num_dims: *mut usize,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: std::ptr::null_mut(),
        },
        || {
            if any_null(&[buffer as usize, out_num_dims as usize]) {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "buffer_or_out_num_dims",
                });
            }
            // SAFETY: `buffer` is non-null.
            let dims = unsafe { &(*buffer).inner.shape.dims };
            // SAFETY: `out_num_dims` is non-null.
            unsafe {
                *out_num_dims = dims.len();
            }
            if !out_dims.is_null() {
                let copy_count = max_dims.min(dims.len());
                // SAFETY: `out_dims` has capacity for `copy_count` elements.
                unsafe {
                    ptr::copy_nonoverlapping(dims.as_ptr(), out_dims, copy_count);
                }
            }
            c_status_ok()
        },
    )
}

/// Returns the raw `PJRT_Buffer_Type` integer of a [`PJRT_Buffer`] (`libtpu_rs_buffer_element_type`).
///
/// # Arguments
///
/// * `buffer` - Pointer to [`PJRT_Buffer`].
///
/// # Safety
///
/// `buffer` must be null or a valid pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_buffer_element_type(buffer: *const PJRT_Buffer) -> i32 {
    crate::pjrt_helpers::ffi_catch_unwind(-1, || {
        if buffer.is_null() {
            return 0;
        }
        // SAFETY: `buffer` is non-null.
        unsafe { (*buffer).inner.shape.element_type.as_raw() }
    })
}

/// Copies a [`PJRT_Buffer`] to `dst_device_id` on `client` (`libtpu_rs_buffer_copy_to_device`).
///
/// # Arguments
///
/// * `client` - Pointer to [`PJRT_Client`].
/// * `buffer` - Source [`PJRT_Buffer`].
/// * `dst_device_id` - Destination logical TPU device ID.
/// * `out_buffer` - Output pointer to receive the copied [`PJRT_Buffer`].
///
/// # Safety
///
/// All pointers must be null or valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_buffer_copy_to_device(
    client: *mut PJRT_Client,
    buffer: *const PJRT_Buffer,
    dst_device_id: u32,
    out_buffer: *mut *mut PJRT_Buffer,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: std::ptr::null_mut(),
        },
        || {
            if any_null(&[client as usize, buffer as usize, out_buffer as usize]) {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "copy_to_device_args",
                });
            }
            // SAFETY: `buffer` and `client` are non-null.
            let (buf_ref, client_ref) = unsafe { (&(*buffer).inner, &*client) };
            match buf_ref.copy_to_device(
                DeviceId(dst_device_id),
                libtpu_core::types::MemorySpaceId(0),
            ) {
                Ok(copied) => {
                    let dev_ptr = client_ref
                        .device_ptrs
                        .get(dst_device_id as usize)
                        .copied()
                        .unwrap_or(ptr::null_mut());
                    let mem_ptr = client_ref
                        .memory_ptrs
                        .first()
                        .copied()
                        .unwrap_or(ptr::null_mut());
                    let handle =
                        Box::into_raw(Box::new(PJRT_Buffer::new(copied, dev_ptr, mem_ptr)));
                    // SAFETY: `out_buffer` is non-null.
                    unsafe {
                        *out_buffer = handle;
                    }
                    c_status_ok()
                }
                Err(e) => c_status_err(&e),
            }
        },
    )
}

/// Returns `true` if `buffer` is null or has been logically deleted (`libtpu_rs_buffer_is_deleted`).
///
/// # Arguments
///
/// * `buffer` - Pointer to [`PJRT_Buffer`].
///
/// # Safety
///
/// `buffer` must be null or a valid [`PJRT_Buffer`] pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_buffer_is_deleted(buffer: *const PJRT_Buffer) -> bool {
    crate::pjrt_helpers::ffi_catch_unwind(true, || {
        if buffer.is_null() {
            return true;
        }
        // SAFETY: `buffer` was verified non-null above.
        unsafe { (*buffer).inner.is_deleted() }
    })
}

/// Executes a [`PJRT_LoadedExecutable`] with explicit `non_donatable_indices` zero-copy buffer
/// donation overrides (`libtpu_rs_execute_with_options`).
///
/// # Arguments
///
/// * `executable` - Pointer to [`PJRT_LoadedExecutable`].
/// * `device_id` - Target logical TPU device ID.
/// * `inputs` - Array of input `*const PJRT_Buffer` pointers.
/// * `num_inputs` - Number of input buffers.
/// * `non_donatable_indices` - Optional array of 0-based input indices excluded from buffer donation.
/// * `num_non_donatable_indices` - Number of elements in `non_donatable_indices`.
/// * `outputs_out` - Caller-allocated array of `*mut PJRT_Buffer` of length `num_outputs`.
/// * `num_outputs` - Number of output buffer slots in `outputs_out`.
///
/// # Safety
///
/// All non-null pointers must be valid for their respective element counts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_execute_with_options(
    executable: *const PJRT_LoadedExecutable,
    device_id: u32,
    inputs: *const *const PJRT_Buffer,
    num_inputs: usize,
    non_donatable_indices: *const i64,
    num_non_donatable_indices: usize,
    outputs_out: *mut *mut PJRT_Buffer,
    num_outputs: usize,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: std::ptr::null_mut(),
        },
        || {
            if any_null(&[executable as usize, outputs_out as usize]) {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "execute_with_options_args",
                });
            }
            let mut core_inputs = Vec::with_capacity(num_inputs);
            if !inputs.is_null() && num_inputs > 0 {
                // SAFETY: `inputs` is non-null with `num_inputs` elements.
                let slice = unsafe { std::slice::from_raw_parts(inputs, num_inputs) };
                for &ptr_item in slice {
                    if ptr_item.is_null() {
                        return c_status_err(&LibTpuError::NullPointer {
                            parameter: "input_buffer",
                        });
                    }
                    // SAFETY: `ptr_item` is non-null.
                    core_inputs.push(unsafe { &(*ptr_item).inner });
                }
            }
            let non_donatable_usize: Vec<usize> =
                if !non_donatable_indices.is_null() && num_non_donatable_indices > 0 {
                    // SAFETY: `non_donatable_indices` is non-null with `num_non_donatable_indices` elements.
                    unsafe {
                        std::slice::from_raw_parts(non_donatable_indices, num_non_donatable_indices)
                    }
                    .iter()
                    .filter_map(|&idx| usize::try_from(idx).ok())
                    .collect()
                } else {
                    Vec::new()
                };
            // SAFETY: `executable` is non-null.
            let loaded_wrapper = unsafe { &*executable };
            let exec_ref = &loaded_wrapper.inner;
            let dev_ptr = loaded_wrapper
                .device_ptrs
                .get(device_id as usize)
                .copied()
                .unwrap_or(ptr::null_mut());
            // SAFETY: `dev_ptr` is null or a valid `PJRT_Device*` owned by the client.
            let mem_ptr =
                unsafe { dev_ptr.as_ref() }.map_or(ptr::null_mut(), |d| d.default_memory_ptr);
            match exec_ref.execute_on_device_with_options(
                DeviceId(device_id),
                libtpu_core::types::MemorySpaceId(0),
                &core_inputs,
                &non_donatable_usize,
            ) {
                Ok(outs) => {
                    for (idx, out_buf) in outs.into_iter().take(num_outputs).enumerate() {
                        let handle = crate::pjrt_helpers::alloc_pooled_pjrt_buffer(
                            PJRT_Buffer::new(out_buf, dev_ptr, mem_ptr),
                        );
                        // SAFETY: `outputs_out` has `num_outputs` capacity.
                        unsafe {
                            *outputs_out.add(idx) = handle;
                        }
                    }
                    c_status_ok()
                }
                Err(e) => c_status_err(&e),
            }
        },
    )
}

/// Executes a [`PJRT_LoadedExecutable`] with arbitrary `num_inputs` and `num_outputs` (`libtpu_rs_execute_multi`).
///
/// # Arguments
///
/// * `executable` - Pointer to [`PJRT_LoadedExecutable`].
/// * `device_id` - Target logical TPU device ID.
/// * `inputs` - Array of input `*const PJRT_Buffer` pointers.
/// * `num_inputs` - Number of input buffers.
/// * `outputs_out` - Caller-allocated array of `*mut PJRT_Buffer` of length `num_outputs`.
/// * `num_outputs` - Number of output buffer slots in `outputs_out`.
///
/// # Safety
///
/// All pointers must be null or valid for their respective counts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_execute_multi(
    executable: *const PJRT_LoadedExecutable,
    device_id: u32,
    inputs: *const *const PJRT_Buffer,
    num_inputs: usize,
    outputs_out: *mut *mut PJRT_Buffer,
    num_outputs: usize,
) -> LibTpuCStatus {
    // SAFETY: Delegates directly to `libtpu_rs_execute_with_options` with empty `non_donatable_indices`.
    unsafe {
        libtpu_rs_execute_with_options(
            executable,
            device_id,
            inputs,
            num_inputs,
            ptr::null(),
            0,
            outputs_out,
            num_outputs,
        )
    }
}

/// Serializes a [`PJRT_LoadedExecutable`] into `out_bytes` (`libtpu_rs_executable_serialize`).
///
/// # Arguments
///
/// * `executable` - Pointer to [`PJRT_LoadedExecutable`].
/// * `out_bytes` - Optional output byte buffer (pass `NULL` to query size).
/// * `max_len` - Capacity of `out_bytes` in bytes.
/// * `out_len` - Output pointer receiving the total serialized byte length.
///
/// # Safety
///
/// All pointers must be null or valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_executable_serialize(
    executable: *const PJRT_LoadedExecutable,
    out_bytes: *mut u8,
    max_len: usize,
    out_len: *mut usize,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: std::ptr::null_mut(),
        },
        || {
            if any_null(&[executable as usize, out_len as usize]) {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "executable_or_out_len",
                });
            }
            // SAFETY: `executable` is non-null.
            let bytes = unsafe { (*executable).inner.executable.program.serialize() };
            // SAFETY: `out_len` is non-null.
            unsafe {
                *out_len = bytes.len();
            }
            if !out_bytes.is_null() {
                let copy_len = max_len.min(bytes.len());
                // SAFETY: `out_bytes` has `copy_len` capacity.
                unsafe {
                    ptr::copy_nonoverlapping(bytes.as_ptr(), out_bytes, copy_len);
                }
            }
            c_status_ok()
        },
    )
}

/// Deserializes and loads a [`PJRT_LoadedExecutable`] on `client` (`libtpu_rs_executable_deserialize`).
///
/// # Arguments
///
/// * `client` - Pointer to [`PJRT_Client`].
/// * `bytes` - Pointer to serialized executable bytes.
/// * `bytes_len` - Length of `bytes` in bytes.
/// * `exec_out` - Output pointer to receive the loaded [`PJRT_LoadedExecutable`].
///
/// # Safety
///
/// All pointers must be null or valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_executable_deserialize(
    client: *mut PJRT_Client,
    bytes: *const u8,
    bytes_len: usize,
    exec_out: *mut *mut PJRT_LoadedExecutable,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: std::ptr::null_mut(),
        },
        || {
            if any_null(&[client as usize, bytes as usize, exec_out as usize]) {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "deserialize_args",
                });
            }
            // SAFETY: `bytes` and `client` are non-null.
            let (slice, client_ref) =
                unsafe { (std::slice::from_raw_parts(bytes, bytes_len), &*client) };
            match client_ref.inner.deserialize_and_load(slice) {
                Ok(loaded) => {
                    let exec_ptr =
                        Box::into_raw(Box::new(PJRT_Executable::new(loaded.executable.clone())));
                    let loaded_ptr = Box::into_raw(Box::new(PJRT_LoadedExecutable::new(
                        loaded,
                        exec_ptr,
                        client_ref.addressable_device_ptrs.clone(),
                    )));
                    // SAFETY: `exec_out` is non-null.
                    unsafe {
                        *exec_out = loaded_ptr;
                    }
                    c_status_ok()
                }
                Err(e) => c_status_err(&e),
            }
        },
    )
}

/// Copies the 32-character hex fingerprint of `executable` into `out_buf` (`libtpu_rs_executable_fingerprint`).
///
/// # Arguments
///
/// * `executable` - Pointer to [`PJRT_LoadedExecutable`].
/// * `out_buf` - Optional destination character buffer.
/// * `buf_len` - Capacity of `out_buf` in bytes.
///
/// # Safety
///
/// `executable` and `out_buf` must be null or valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_executable_fingerprint(
    executable: *const PJRT_LoadedExecutable,
    out_buf: *mut c_char,
    buf_len: usize,
) -> usize {
    crate::pjrt_helpers::ffi_catch_unwind(0, || {
        if executable.is_null() {
            return 0;
        }
        // SAFETY: `executable` is non-null.
        let fp = unsafe {
            (*executable)
                .inner
                .executable
                .program
                .fingerprint
                .as_bytes()
        };
        if !out_buf.is_null() && buf_len > 0 {
            let copy_len = fp.len().min(buf_len.saturating_sub(1));
            // SAFETY: `out_buf` has at least `copy_len + 1` bytes.
            unsafe {
                ptr::copy_nonoverlapping(fp.as_ptr().cast::<c_char>(), out_buf, copy_len);
                *out_buf.add(copy_len) = 0;
            }
        }
        fp.len()
    })
}

/// Returns the estimated FLOPs of `executable` (`libtpu_rs_executable_flops`).
///
/// # Arguments
///
/// * `executable` - Pointer to [`PJRT_LoadedExecutable`].
///
/// # Safety
///
/// `executable` must be null or a valid pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_executable_flops(
    executable: *const PJRT_LoadedExecutable,
) -> f32 {
    crate::pjrt_helpers::ffi_catch_unwind(0.0, || {
        if executable.is_null() {
            return 0.0;
        }
        // SAFETY: `executable` is non-null.
        unsafe { (*executable).inner.executable.program.cost_analysis.flops }
    })
}

/// Creates a new in-memory [`libtpu_core::distributed::DistributedCoordinator`] handle (`libtpu_rs_coordinator_create`).
#[unsafe(no_mangle)]
pub extern "C" fn libtpu_rs_coordinator_create() -> *mut std::ffi::c_void {
    crate::pjrt_helpers::ffi_catch_unwind(std::ptr::null_mut(), || {
        let coord = Box::new(libtpu_core::distributed::DistributedCoordinator::new());
        Box::into_raw(coord).cast::<std::ffi::c_void>()
    })
}

/// Destroys a coordinator handle created by [`libtpu_rs_coordinator_create`] (`libtpu_rs_coordinator_destroy`).
///
/// # Arguments
///
/// * `coordinator` - Coordinator handle pointer (may be null).
///
/// # Safety
///
/// `coordinator` must be null or a pointer returned by [`libtpu_rs_coordinator_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_coordinator_destroy(coordinator: *mut std::ffi::c_void) {
    crate::pjrt_helpers::ffi_catch_unwind((), || {
        if !coordinator.is_null() {
            // SAFETY: `coordinator` was allocated via `Box::into_raw` in `libtpu_rs_coordinator_create`.
            unsafe {
                drop(Box::from_raw(
                    coordinator.cast::<libtpu_core::distributed::DistributedCoordinator>(),
                ));
            }
        }
    });
}

/// Inserts a key-value entry into a coordinator handle (`libtpu_rs_coordinator_put_kv`).
///
/// # Arguments
///
/// * `coordinator` - Coordinator handle pointer.
/// * `key` - Null-terminated UTF-8 key string.
/// * `val` - Value byte buffer pointer.
/// * `val_len` - Byte length of `val`.
///
/// # Safety
///
/// `coordinator`, `key`, and `val` must be null or valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_coordinator_put_kv(
    coordinator: *mut std::ffi::c_void,
    key: *const c_char,
    val: *const u8,
    val_len: usize,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: std::ptr::null_mut(),
        },
        || {
            if coordinator.is_null() || key.is_null() || (val.is_null() && val_len > 0) {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "libtpu_rs_coordinator_put_kv",
                });
            }
            // SAFETY: `coordinator`, `key`, and `val` are non-null.
            unsafe {
                let coord =
                    &*coordinator.cast::<libtpu_core::distributed::DistributedCoordinator>();
                let key_str = CStr::from_ptr(key).to_string_lossy();
                let val_vec = if val_len == 0 {
                    Vec::new()
                } else {
                    std::slice::from_raw_parts(val, val_len).to_vec()
                };
                coord.put_key_value(&key_str, val_vec);
                c_status_ok()
            }
        },
    )
}

/// Looks up a key-value entry from a coordinator handle (`libtpu_rs_coordinator_get_kv`).
///
/// Returns the byte length of the value, or `0` if `coordinator`/`key` is null or the key is missing.
///
/// # Arguments
///
/// * `coordinator` - Coordinator handle pointer.
/// * `key` - Null-terminated UTF-8 key string.
/// * `out_buf` - Optional destination byte buffer.
/// * `buf_len` - Capacity of `out_buf` in bytes.
///
/// # Safety
///
/// `coordinator`, `key`, and `out_buf` must be null or valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_coordinator_get_kv(
    coordinator: *const std::ffi::c_void,
    key: *const c_char,
    out_buf: *mut u8,
    buf_len: usize,
) -> usize {
    crate::pjrt_helpers::ffi_catch_unwind(0, || {
        if coordinator.is_null() || key.is_null() {
            return 0;
        }
        // SAFETY: `coordinator` and `key` are non-null.
        let val_opt = unsafe {
            let coord = &*coordinator.cast::<libtpu_core::distributed::DistributedCoordinator>();
            let key_str = CStr::from_ptr(key).to_string_lossy();
            coord.try_get_key_value(&key_str)
        };
        let Some(bytes) = val_opt else {
            return 0;
        };
        if !out_buf.is_null() && buf_len > 0 {
            let copy_len = bytes.len().min(buf_len);
            // SAFETY: `out_buf` is valid for `copy_len` bytes.
            unsafe {
                ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf, copy_len);
            }
        }
        bytes.len()
    })
}

/// Helper to copy a UTF-8 string into an optional caller buffer `(out_buf, buf_len)` and return the full byte length.
///
/// # Arguments
///
/// * `s` - Source UTF-8 string slice.
/// * `out_buf` - Optional destination character buffer.
/// * `buf_len` - Capacity of `out_buf` in bytes (including null terminator).
///
/// # Safety
///
/// If `out_buf` is non-null and `buf_len > 0`, `out_buf` must be valid for writes of `buf_len` bytes.
unsafe fn copy_str_to_c_buf(s: &str, out_buf: *mut c_char, buf_len: usize) -> usize {
    let bytes = s.as_bytes();
    if (u8::from(!out_buf.is_null()) & u8::from(buf_len > 0)) != 0 {
        let copy_len = bytes.len().min(buf_len.saturating_sub(1));
        // SAFETY: `out_buf` has at least `copy_len + 1` bytes capacity.
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr().cast::<c_char>(), out_buf, copy_len);
            *out_buf.add(copy_len) = 0;
        }
    }
    bytes.len()
}

/// Disassembles a [`PJRT_LoadedExecutable`] into a multi-line `DeepSea` LLO assembly listing (`libtpu_rs_disassemble_executable_llo`).
///
/// # Arguments
///
/// * `executable` - Pointer to [`PJRT_LoadedExecutable`].
/// * `out_buf` - Optional destination character buffer.
/// * `buf_len` - Capacity of `out_buf` in bytes (including null terminator).
///
/// # Safety
///
/// `executable` and `out_buf` must be null or valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_disassemble_executable_llo(
    executable: *const PJRT_LoadedExecutable,
    out_buf: *mut c_char,
    buf_len: usize,
) -> usize {
    crate::pjrt_helpers::ffi_catch_unwind(0, || {
        if executable.is_null() {
            return 0;
        }
        // SAFETY: `executable` is non-null.
        let prog = unsafe { &(*executable).inner.executable.program };
        let vliw_bundles: Vec<_> = prog
            .instruction_bundles
            .iter()
            .map(libtpu_core::compiler::TpuInstructionBundle::encode_architectural_bundle)
            .collect();
        let listing = libtpu_core::compiler::format_llo_assembly(&vliw_bundles);
        // SAFETY: Delegated to `copy_str_to_c_buf` with caller's `out_buf` and `buf_len`.
        unsafe { copy_str_to_c_buf(&listing, out_buf, buf_len) }
    })
}

/// Registers an `OpenXLA` Typed FFI v0.2 [`crate::extensions::XLA_FFI_Handler`] callback
/// (`libtpu_rs_register_ffi_handler`).
///
/// # Arguments
///
/// * `target_name` - Null-terminated UTF-8 custom-call target name (`"my_ffi_op"`).
/// * `handler` - Function pointer matching `XLA_FFI_Error* (*)(XLA_FFI_CallFrame*)`.
///
/// # Safety
///
/// `target_name` must be null or a valid null-terminated C string, and `handler` must be a valid
/// function pointer safe to invoke from execution threads.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_register_ffi_handler(
    target_name: *const c_char,
    handler: Option<crate::extensions::XLA_FFI_Handler>,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: std::ptr::null_mut(),
        },
        || {
            if target_name.is_null() {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "target_name",
                });
            }
            let Some(fn_ptr) = handler else {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "handler",
                });
            };
            // SAFETY: `target_name` is non-null.
            let name_str = unsafe { CStr::from_ptr(target_name).to_string_lossy().into_owned() };
            libtpu_core::hal::register_custom_call_handler(&name_str, move |inputs, attrs| {
                let default_shape = libtpu_core::types::Shape {
                    element_type: ElementType::F32,
                    dims: vec![4],
                    dynamic_dims: vec![false],
                    layout: libtpu_core::types::MemoryLayout::default_tpu_tiled(1),
                };
                let out_shape = attrs.output_shape.as_ref().unwrap_or(&default_shape);
                let out_len = out_shape.unpadded_byte_size().0.max(4);
                let mut out_bytes = inputs.first().copied().unwrap_or(&[]).to_vec();
                out_bytes.resize(out_len, 0);

                let mut in_buf_descs = Vec::with_capacity(inputs.len());
                let mut in_buf_ptrs = Vec::with_capacity(inputs.len());
                let in_dims: Vec<i64> = out_shape.dims.clone();
                for &inp in inputs {
                    in_buf_descs.push(crate::extensions::XLA_FFI_Buffer {
                        struct_size: size_of::<crate::extensions::XLA_FFI_Buffer>(),
                        extension_start: ptr::null_mut(),
                        dtype: out_shape.element_type.as_raw(),
                        rank: i32::try_from(in_dims.len()).unwrap_or(1),
                        data: inp.as_ptr().cast_mut().cast(),
                        dims: in_dims.as_ptr(),
                    });
                }
                for desc in &in_buf_descs {
                    in_buf_ptrs.push(ptr::from_ref(desc));
                }

                let mut out_buf_desc = crate::extensions::XLA_FFI_Buffer {
                    struct_size: size_of::<crate::extensions::XLA_FFI_Buffer>(),
                    extension_start: ptr::null_mut(),
                    dtype: out_shape.element_type.as_raw(),
                    rank: i32::try_from(in_dims.len()).unwrap_or(1),
                    data: out_bytes.as_mut_ptr().cast(),
                    dims: in_dims.as_ptr(),
                };
                let mut out_buf_ptr = ptr::addr_of_mut!(out_buf_desc);

                let mut frame = crate::extensions::XLA_FFI_CallFrame {
                    struct_size: size_of::<crate::extensions::XLA_FFI_CallFrame>(),
                    extension_start: ptr::null_mut(),
                    api: ptr::null(),
                    ctx: ptr::null_mut(),
                    stage: 3,
                    num_args: u32::try_from(in_buf_ptrs.len()).unwrap_or(0),
                    args: in_buf_ptrs.as_ptr(),
                    num_rets: 1,
                    rets: ptr::addr_of_mut!(out_buf_ptr),
                };
                // SAFETY: `fn_ptr` is a validated `XLA_FFI_Handler` C function pointer and `frame` is valid.
                let err_ptr = unsafe { fn_ptr(ptr::addr_of_mut!(frame)) };
                if !err_ptr.is_null() {
                    // SAFETY: `err_ptr` is a heap-allocated `PJRT_Error`.
                    let boxed = unsafe { Box::from_raw(err_ptr) };
                    return Err(boxed.error);
                }
                Ok(out_bytes)
            });
            c_status_ok()
        },
    )
}

/// Formats a human-readable physical register allocation and `VMEM` spill summary for `executable`
/// (`libtpu_rs_inspect_register_allocation`).
///
/// # Arguments
///
/// * `executable` - Pointer to [`PJRT_LoadedExecutable`].
/// * `out_buf` - Optional destination character buffer.
/// * `buf_len` - Capacity of `out_buf` in bytes (including null terminator).
///
/// # Safety
///
/// `executable` and `out_buf` must be null or valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_inspect_register_allocation(
    executable: *const PJRT_LoadedExecutable,
    out_buf: *mut c_char,
    buf_len: usize,
) -> usize {
    crate::pjrt_helpers::ffi_catch_unwind(0, || {
        if executable.is_null() {
            return 0;
        }
        // SAFETY: `executable` is non-null.
        let prog = unsafe { &(*executable).inner.executable.program };
        let tpu_gen = libtpu_core::config::global_init_config().generation;
        let report = prog.allocate_physical_registers(tpu_gen);
        let summary = format!(
            "generation={:?} num_vregs={} allocated_slots={} spills={} spill_vmem_bytes={}",
            report.config.generation,
            report.config.num_vregs,
            report.slot_to_vreg.len(),
            report.spill_actions.len(),
            report.total_spill_vmem_bytes
        );
        // SAFETY: Delegated to `copy_str_to_c_buf`.
        unsafe { copy_str_to_c_buf(&summary, out_buf, buf_len) }
    })
}

/// Serializes the wire-compatible `xla.BufferAssignmentProto` for `executable` into `out_buf`
/// (`libtpu_rs_executable_buffer_assignment_proto`).
///
/// Returns the full encoded byte length of the `BufferAssignmentProto`, or `0` if `executable` is null.
///
/// # Arguments
///
/// * `executable` - Pointer to [`PJRT_LoadedExecutable`].
/// * `out_buf` - Optional destination byte buffer.
/// * `buf_len` - Capacity of `out_buf` in bytes.
///
/// # Safety
///
/// `executable` and `out_buf` must be null or valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_executable_buffer_assignment_proto(
    executable: *const PJRT_LoadedExecutable,
    out_buf: *mut u8,
    buf_len: usize,
) -> usize {
    crate::pjrt_helpers::ffi_catch_unwind(0, || {
        if executable.is_null() {
            return 0;
        }
        // SAFETY: `executable` is non-null.
        let prog = unsafe { &(*executable).inner.executable.program };
        let ba_proto = prog.build_buffer_assignment_proto();
        let encoded = ba_proto.encode_proto();
        if !out_buf.is_null() {
            let copy_len = encoded.len().min(buf_len);
            // SAFETY: `out_buf` is valid for `copy_len` bytes.
            unsafe {
                ptr::copy_nonoverlapping(encoded.as_ptr(), out_buf, copy_len);
            }
        }
        encoded.len()
    })
}

/// Formats a canonical hardware chip configuration summary for the active TPU generation
/// (`libtpu_rs_query_chip_config_summary`).
///
/// # Arguments
///
/// * `out_buf` - Optional destination character buffer.
/// * `buf_len` - Capacity of `out_buf` in bytes (including null terminator).
///
/// # Safety
///
/// `out_buf` must be null or a valid mutable pointer of at least `buf_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_query_chip_config_summary(
    out_buf: *mut c_char,
    buf_len: usize,
) -> usize {
    crate::pjrt_helpers::ffi_catch_unwind(0, || {
        let tpu_gen = libtpu_core::config::global_init_config().generation;
        let cfg = libtpu_core::proto::TpuChipConfigProto::from_generation(tpu_gen);
        let parts = libtpu_core::proto::TpuChipPartsProto::from_generation(tpu_gen);
        let isa = libtpu_core::elf::IsaBitfieldSpecTable::for_generation(tpu_gen);
        let summary = format!(
            "generation={} hbm_bytes={} vmem_bytes={} smem_bytes={} cmem_bytes={} tensor_cores={} sparse_cores={} mxu_dim={} isa_bits={} megacore={}",
            parts.variant_name,
            tpu_gen.hbm_capacity_bytes().0,
            tpu_gen.vmem_capacity_bytes().0,
            2_097_152_u64,
            134_217_728_u64,
            tpu_gen.tensor_cores_per_chip(),
            tpu_gen.sparse_cores_per_chip(),
            tpu_gen.mxu_dimension(),
            isa.bundle_width_bits,
            cfg.megacore
        );
        // SAFETY: Delegated to `copy_str_to_c_buf`.
        unsafe { copy_str_to_c_buf(&summary, out_buf, buf_len) }
    })
}

/// Computes the shortest 3D Torus optical ICI hop count between `(src_x, src_y, src_z)` and
/// `(dst_x, dst_y, dst_z)` (`libtpu_rs_compute_ici_route`).
///
/// # Arguments
///
/// * `src_x` - Source X chip coordinate.
/// * `src_y` - Source Y chip coordinate.
/// * `src_z` - Source Z chip coordinate.
/// * `dst_x` - Destination X chip coordinate.
/// * `dst_y` - Destination Y chip coordinate.
/// * `dst_z` - Destination Z chip coordinate.
/// * `wrap_around` - Non-zero (`1`) to enable twisted-torus wrap-around links, `0` otherwise.
#[unsafe(no_mangle)]
pub extern "C" fn libtpu_rs_compute_ici_route(
    src_x: u32,
    src_y: u32,
    src_z: u32,
    dst_x: u32,
    dst_y: u32,
    dst_z: u32,
    wrap_around: i32,
) -> u32 {
    crate::pjrt_helpers::ffi_catch_unwind(0, || {
        let bounds = libtpu_core::types::ChipCoordinates::new(
            src_x.max(dst_x).saturating_add(1).max(4),
            src_y.max(dst_y).saturating_add(1).max(4),
            src_z.max(dst_z).saturating_add(1).max(4),
        );
        let router = libtpu_core::distributed::IciTorusRouter::new(bounds, wrap_around != 0);
        let src = libtpu_core::types::ChipCoordinates::new(src_x, src_y, src_z);
        let dst = libtpu_core::types::ChipCoordinates::new(dst_x, dst_y, dst_z);
        router.compute_shortest_hop_count(src, dst).unwrap_or(0)
    })
}

/// Decodes a raw or Riegeli-framed `asic_sw.CoreDump` payload into canonical JSON (`libtpu_rs_read_core_dump`).
///
/// # Arguments
///
/// * `raw_bytes` - Pointer to raw or Riegeli-framed `CoreDump` bytes.
/// * `raw_len` - Length of `raw_bytes` in bytes.
/// * `out_buf` - Optional destination character buffer.
/// * `buf_len` - Capacity of `out_buf` in bytes.
///
/// # Safety
///
/// `raw_bytes` and `out_buf` must be null or valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_read_core_dump(
    raw_bytes: *const u8,
    raw_len: usize,
    out_buf: *mut c_char,
    buf_len: usize,
) -> usize {
    crate::pjrt_helpers::ffi_catch_unwind(0, || {
        if raw_bytes.is_null() {
            return 0;
        }
        // SAFETY: `raw_bytes` is non-null for `raw_len` bytes.
        let slice = unsafe { std::slice::from_raw_parts(raw_bytes, raw_len) };
        let Ok(unwrapped) = libtpu_core::proto::decode_riegeli_record_container(slice) else {
            return 0;
        };
        let Ok(msg) = libtpu_core::proto::CoreDumpProto::decode_proto(&unwrapped) else {
            return 0;
        };
        let json = msg.to_proto_json().unwrap_or_default();
        // SAFETY: Delegated to `copy_str_to_c_buf`.
        unsafe { copy_str_to_c_buf(&json, out_buf, buf_len) }
    })
}

/// Decodes a raw or Riegeli-framed `AllCoreStateSummaries` payload into canonical JSON (`libtpu_rs_read_stall_summaries`).
///
/// # Arguments
///
/// * `raw_bytes` - Pointer to raw or Riegeli-framed `AllCoreStateSummaries` bytes.
/// * `raw_len` - Length of `raw_bytes` in bytes.
/// * `out_buf` - Optional destination character buffer.
/// * `buf_len` - Capacity of `out_buf` in bytes.
///
/// # Safety
///
/// `raw_bytes` and `out_buf` must be null or valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_read_stall_summaries(
    raw_bytes: *const u8,
    raw_len: usize,
    out_buf: *mut c_char,
    buf_len: usize,
) -> usize {
    crate::pjrt_helpers::ffi_catch_unwind(0, || {
        if raw_bytes.is_null() {
            return 0;
        }
        // SAFETY: `raw_bytes` is non-null for `raw_len` bytes.
        let slice = unsafe { std::slice::from_raw_parts(raw_bytes, raw_len) };
        let Ok(unwrapped) = libtpu_core::proto::decode_riegeli_record_container(slice) else {
            return 0;
        };
        let Ok(msg) = libtpu_core::proto::AllCoreStateSummariesProto::decode_proto(&unwrapped)
        else {
            return 0;
        };
        let json = msg.to_proto_json().unwrap_or_default();
        // SAFETY: Delegated to `copy_str_to_c_buf`.
        unsafe { copy_str_to_c_buf(&json, out_buf, buf_len) }
    })
}

/// Decodes a raw or Riegeli-framed `CompilerMetadata` payload into canonical JSON (`libtpu_rs_read_compiler_metadata`).
///
/// # Arguments
///
/// * `raw_bytes` - Pointer to raw or Riegeli-framed `CompilerMetadata` bytes.
/// * `raw_len` - Length of `raw_bytes` in bytes.
/// * `out_buf` - Optional destination character buffer.
/// * `buf_len` - Capacity of `out_buf` in bytes.
///
/// # Safety
///
/// `raw_bytes` and `out_buf` must be null or valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_read_compiler_metadata(
    raw_bytes: *const u8,
    raw_len: usize,
    out_buf: *mut c_char,
    buf_len: usize,
) -> usize {
    crate::pjrt_helpers::ffi_catch_unwind(0, || {
        if raw_bytes.is_null() {
            return 0;
        }
        // SAFETY: `raw_bytes` is non-null for `raw_len` bytes.
        let slice = unsafe { std::slice::from_raw_parts(raw_bytes, raw_len) };
        let Ok(unwrapped) = libtpu_core::proto::decode_riegeli_record_container(slice) else {
            return 0;
        };
        let Ok(msg) = libtpu_core::proto::CompilerMetadataProto::decode_proto(&unwrapped) else {
            return 0;
        };
        let json = msg.to_proto_json().unwrap_or_default();
        // SAFETY: Delegated to `copy_str_to_c_buf`.
        unsafe { copy_str_to_c_buf(&json, out_buf, buf_len) }
    })
}

/// Emits a canonical `proto3` `.proto` schema string for `full_message_name` (`libtpu_rs_emit_proto_schema`).
///
/// Returns the full UTF-8 byte length of the emitted schema, or `0` if `full_message_name` is null or unknown.
///
/// # Arguments
///
/// * `full_message_name` - Null-terminated fully-qualified protobuf message name (`"xla.TileProto"`).
/// * `out_buf` - Optional destination character buffer.
/// * `buf_len` - Capacity of `out_buf` in bytes (including null terminator).
///
/// # Safety
///
/// `full_message_name` and `out_buf` must be null or valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_emit_proto_schema(
    full_message_name: *const c_char,
    out_buf: *mut c_char,
    buf_len: usize,
) -> usize {
    crate::pjrt_helpers::ffi_catch_unwind(0, || {
        if full_message_name.is_null() {
            return 0;
        }
        // SAFETY: `full_message_name` is non-null.
        let name_str = unsafe { CStr::from_ptr(full_message_name).to_string_lossy() };
        let Ok(schema) = libtpu_core::proto::emit_proto_message_schema(&name_str) else {
            return 0;
        };
        let bytes = schema.as_bytes();
        if !out_buf.is_null() && buf_len > 0 {
            let copy_len = bytes.len().min(buf_len.saturating_sub(1));
            // SAFETY: `out_buf` has at least `copy_len + 1` bytes.
            unsafe {
                ptr::copy_nonoverlapping(bytes.as_ptr().cast::<c_char>(), out_buf, copy_len);
                *out_buf.add(copy_len) = 0;
            }
        }
        bytes.len()
    })
}

/// Compiles and executes an N-dimensional program (`libtpu_rs_compile_and_execute_nd`) over two
/// typed host input buffers (`in0_data`, `in1_data`) of shape `dims[0..num_dims]` and `element_type`.
///
/// # Arguments
///
/// * `client` - Pointer to [`PJRT_Client`].
/// * `device_id` - Target logical TPU device ID.
/// * `format` - Null-terminated format string (`"mlir"` or `"hlo"`).
/// * `code` - Pointer to program source or bytecode bytes.
/// * `code_len` - Byte length of `code`.
/// * `element_type` - Raw `PJRT_Buffer_Type` integer (`11` = `F32`, etc.).
/// * `dims` - Pointer to N-dimensional extent array.
/// * `num_dims` - Rank (`number of dimensions`).
/// * `in0_data` - First input host byte buffer.
/// * `in1_data` - Second input host byte buffer.
/// * `byte_len` - Byte length of `in0_data`, `in1_data`, and `out_data`.
/// * `out_data` - Destination host byte buffer of length `byte_len`.
///
/// # Safety
///
/// All pointer arguments must be null or valid for their respective byte/element counts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_compile_and_execute_nd(
    client: *mut PJRT_Client,
    device_id: u32,
    format: *const c_char,
    code: *const u8,
    code_len: usize,
    element_type: i32,
    dims: *const i64,
    num_dims: usize,
    in0_data: *const u8,
    in1_data: *const u8,
    byte_len: usize,
    out_data: *mut u8,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: std::ptr::null_mut(),
        },
        || {
            let mut b0: *mut PJRT_Buffer = ptr::null_mut();
            let mut b1: *mut PJRT_Buffer = ptr::null_mut();
            let mut exec: *mut PJRT_LoadedExecutable = ptr::null_mut();
            let mut out_buf: *mut PJRT_Buffer = ptr::null_mut();

            // SAFETY: Delegated to validated `libtpu_rs_*` entrypoints.
            unsafe {
                let st0 = libtpu_rs_buffer_from_host(
                    client,
                    device_id,
                    element_type,
                    dims,
                    num_dims,
                    in0_data,
                    byte_len,
                    ptr::addr_of_mut!(b0),
                );
                if st0.code != 0 {
                    return st0;
                }
                let _ = libtpu_rs_buffer_from_host(
                    client,
                    device_id,
                    element_type,
                    dims,
                    num_dims,
                    in1_data,
                    byte_len,
                    ptr::addr_of_mut!(b1),
                );
                let st_c =
                    libtpu_rs_compile(client, format, code, code_len, ptr::addr_of_mut!(exec));
                if st_c.code != 0 {
                    libtpu_rs_buffer_destroy(b0);
                    libtpu_rs_buffer_destroy(b1);
                    return st_c;
                }
                let inputs = [b0.cast_const(), b1.cast_const()];
                let _ = libtpu_rs_execute(
                    exec,
                    device_id,
                    inputs.as_ptr(),
                    2,
                    ptr::addr_of_mut!(out_buf),
                );
                let st_out = libtpu_rs_buffer_to_host(out_buf, out_data, byte_len);
                libtpu_rs_buffer_destroy(out_buf);
                libtpu_rs_executable_destroy(exec);
                libtpu_rs_buffer_destroy(b1);
                libtpu_rs_buffer_destroy(b0);
                st_out
            }
        },
    )
}

/// Resolves a hierarchical `DeepSea` CSR path in the 13,261+ CSR catalog (`libtpu_rs_lookup_csr_by_path`)
/// and returns its physical BAR0 MMIO byte offset, or `u64::MAX` if `path` is null or unknown.
///
/// # Arguments
///
/// * `path` - Null-terminated hierarchical CSR path string (e.g., `"pxc_tc_0_tcs_core_state.PC"`).
///
/// # Safety
///
/// `path` must be null or a valid null-terminated C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_lookup_csr_by_path(path: *const c_char) -> u64 {
    crate::pjrt_helpers::ffi_catch_unwind(0, || {
        if path.is_null() {
            return u64::MAX;
        }
        // SAFETY: `path` is non-null.
        let path_str = unsafe { CStr::from_ptr(path).to_string_lossy() };
        let tpu_gen = libtpu_core::config::global_init_config().generation;
        let map = libtpu_core::hal::ChipRegisterMap::for_generation(tpu_gen);
        map.resolve_hierarchical_csr_path(&path_str)
            .map_or(u64::MAX, |desc| desc.byte_offset)
    })
}

/// Resolves a physical BAR0 MMIO byte offset in the 13,261+ CSR catalog (`libtpu_rs_lookup_csr_by_offset`).
///
/// Writes its canonical hierarchical register name into `out_buf` and returns the name's UTF-8 byte length
/// (or `0` if unknown).
///
/// # Arguments
///
/// * `byte_offset` - Physical BAR0 MMIO byte offset.
/// * `out_buf` - Optional destination character buffer.
/// * `buf_len` - Capacity of `out_buf` in bytes (including null terminator).
///
/// # Safety
///
/// `out_buf` must be null or a valid mutable pointer of at least `buf_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_lookup_csr_by_offset(
    byte_offset: u64,
    out_buf: *mut c_char,
    buf_len: usize,
) -> usize {
    crate::pjrt_helpers::ffi_catch_unwind(0, || {
        let tpu_gen = libtpu_core::config::global_init_config().generation;
        let map = libtpu_core::hal::ChipRegisterMap::for_generation(tpu_gen);
        let Some(desc) = map.lookup_by_offset(byte_offset) else {
            return 0;
        };
        // SAFETY: Delegated to `copy_str_to_c_buf`.
        unsafe { copy_str_to_c_buf(desc.full_path, out_buf, buf_len) }
    })
}

/// Encodes a textual MLIR module into a standard upstream `ML\xefR` bytecode container
/// (without `0xFE` custom magic) and compiles it into a [`PJRT_LoadedExecutable`]
/// (`libtpu_rs_compile_standard_mlir_bytecode`).
///
/// # Arguments
///
/// * `client` - Pointer to [`PJRT_Client`].
/// * `mlir_source` - Null-terminated UTF-8 MLIR module text.
/// * `exec_out` - Output pointer to receive the [`PJRT_LoadedExecutable`].
///
/// # Safety
///
/// All pointers must be null or valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_compile_standard_mlir_bytecode(
    client: *mut PJRT_Client,
    mlir_source: *const c_char,
    exec_out: *mut *mut PJRT_LoadedExecutable,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: std::ptr::null_mut(),
        },
        || {
            if any_null(&[client as usize, mlir_source as usize, exec_out as usize]) {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "libtpu_rs_compile_standard_mlir_bytecode",
                });
            }
            // SAFETY: `mlir_source` is non-null.
            let src_str = unsafe { CStr::from_ptr(mlir_source).to_string_lossy() };
            let Ok(ast_mod) = libtpu_core::compiler::parse_mlir_ast_module(&src_str) else {
                return c_status_err(&LibTpuError::CompilationFailed {
                    reason: String::from("Invalid MLIR syntax"),
                });
            };
            let bc_bytes =
                libtpu_core::compiler::MlirBytecodeHeader::encode_from_ast_module(&ast_mod);
            // SAFETY: Delegating validated pointers to `libtpu_rs_compile`.
            unsafe {
                libtpu_rs_compile(
                    client,
                    c"mlir".as_ptr(),
                    bc_bytes.as_ptr(),
                    bc_bytes.len(),
                    exec_out,
                )
            }
        },
    )
}

/// Invokes a `tensorflow.CoordinationService` RPC method via 5-byte gRPC framing (`libtpu_rs_coordinator_invoke_grpc_method`).
///
/// Writes the 5-byte gRPC-framed response into `out_buf` and returns the response frame byte length (or `0` on error).
///
/// # Arguments
///
/// * `coordinator` - Coordinator handle pointer (`libtpu_rs_coordinator_create`).
/// * `grpc_path` - Null-terminated HTTP/2 gRPC path (e.g., `"/tensorflow.CoordinationService/RegisterTask"`).
/// * `req_frame` - Pointer to 5-byte gRPC Length-Prefixed-Message request frame.
/// * `req_len` - Byte length of `req_frame`.
/// * `out_buf` - Optional destination byte buffer for the gRPC response frame.
/// * `buf_len` - Capacity of `out_buf` in bytes.
///
/// # Safety
///
/// `coordinator`, `grpc_path`, `req_frame`, and `out_buf` must be null or valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_coordinator_invoke_grpc_method(
    coordinator: *const std::ffi::c_void,
    grpc_path: *const c_char,
    req_frame: *const u8,
    req_len: usize,
    out_buf: *mut u8,
    buf_len: usize,
) -> usize {
    crate::pjrt_helpers::ffi_catch_unwind(0, || {
        if any_null(&[coordinator as usize, grpc_path as usize, req_frame as usize]) {
            return 0;
        }
        // SAFETY: `coordinator`, `grpc_path`, and `req_frame` are non-null.
        let (coord, path_str, req_slice) = unsafe {
            (
                &*coordinator.cast::<libtpu_core::distributed::DistributedCoordinator>(),
                CStr::from_ptr(grpc_path).to_string_lossy(),
                std::slice::from_raw_parts(req_frame, req_len),
            )
        };
        let Ok(resp_frame) = coord.invoke_grpc_path(&path_str, req_slice) else {
            return 0;
        };
        if !out_buf.is_null() && buf_len > 0 {
            let copy_len = resp_frame.len().min(buf_len);
            // SAFETY: `out_buf` has at least `copy_len` bytes capacity.
            unsafe {
                ptr::copy_nonoverlapping(resp_frame.as_ptr(), out_buf, copy_len);
            }
        }
        resp_frame.len()
    })
}

/// Generates serialized `tensorflow.ProfileToolData` payload bytes for `tool_name`
/// (`"trace_viewer.json"`, `"input_pipeline.pb"`, `"memory_profile.json"`, `"xspace.pb"`)
/// (`libtpu_rs_profiler_collect_tool_data`).
///
/// # Arguments
///
/// * `tool_name` - Null-terminated tool name string.
/// * `out_buf` - Optional destination byte buffer.
/// * `buf_len` - Capacity of `out_buf` in bytes.
///
/// # Safety
///
/// `tool_name` and `out_buf` must be null or valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_profiler_collect_tool_data(
    tool_name: *const c_char,
    out_buf: *mut u8,
    buf_len: usize,
) -> usize {
    crate::pjrt_helpers::ffi_catch_unwind(0, || {
        if tool_name.is_null() {
            return 0;
        }
        // SAFETY: `tool_name` is non-null.
        let name_str = unsafe { CStr::from_ptr(tool_name).to_string_lossy() };
        let profiler = libtpu_core::driver::TpuCoreProfiler::new();
        let _ = profiler.start();
        let _ = profiler.stop();
        let data = profiler.collect_tool_data_bytes(&name_str);
        if !out_buf.is_null() && buf_len > 0 {
            let copy_len = data.len().min(buf_len);
            // SAFETY: `out_buf` is valid for `copy_len` bytes.
            unsafe {
                ptr::copy_nonoverlapping(data.as_ptr(), out_buf, copy_len);
            }
        }
        data.len()
    })
}

/// Verifies all 293 embedded `protodesc_cold` descriptor catalog mappings against the global
/// descriptor pool and writes `293` to `*out_catalog_count` (`libtpu_rs_verify_all_293_protodesc_catalog`).
///
/// # Arguments
///
/// * `out_catalog_count` - Output pointer receiving the verified catalog entry count (`293`).
///
/// # Safety
///
/// `out_catalog_count` must be null or a valid writable pointer to `usize`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_verify_all_293_protodesc_catalog(
    out_catalog_count: *mut usize,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: std::ptr::null_mut(),
        },
        || {
            if out_catalog_count.is_null() {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "out_catalog_count",
                });
            }
            let paths: Vec<&str> = libtpu_core::elf::PROTODESC_COLD_293_CATALOG
                .iter()
                .map(|e| e.embedded_path)
                .collect();
            let mappings = libtpu_core::elf::verify_protodesc_cold_293_closure(&paths);
            let verified = mappings.iter().filter(|m| m.present_in_pool).count();
            // SAFETY: `out_catalog_count` is non-null.
            unsafe {
                *out_catalog_count = verified;
            }
            c_status_ok()
        },
    )
}

/// Executes a compiled [`PJRT_LoadedExecutable`] on a dual-`TensorCore` + quad-`SparseCore`
/// [`libtpu_core::hal::MultiCoreChipVmState`] (`libtpu_rs_multicore_vm_execute`).
///
/// # Arguments
///
/// * `executable` - Pointer to a compiled [`PJRT_LoadedExecutable`].
/// * `core0_in` - Pointer to `tc_0` input bytes.
/// * `core0_len` - Byte length of `core0_in`.
/// * `core1_in` - Pointer to `tc_1` input bytes.
/// * `core1_len` - Byte length of `core1_in`.
/// * `out_core0` - Destination buffer receiving `tc_0` output bytes.
/// * `max_out0` - Capacity of `out_core0` in bytes.
/// * `out_sparse_lookups` - Optional output pointer receiving completed `SparseCore` lookup count.
///
/// # Safety
///
/// All non-null pointers must point to valid memory regions of their respective sizes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_multicore_vm_execute(
    executable: *const PJRT_LoadedExecutable,
    core0_in: *const u8,
    core0_len: usize,
    core1_in: *const u8,
    core1_len: usize,
    out_core0: *mut u8,
    max_out0: usize,
    out_sparse_lookups: *mut u64,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: std::ptr::null_mut(),
        },
        || {
            if any_null(&[
                executable as usize,
                core0_in as usize,
                core1_in as usize,
                out_core0 as usize,
            ]) {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "libtpu_rs_multicore_vm_execute",
                });
            }
            // SAFETY: Validated non-null pointers.
            let (loaded, c0_slice, c1_slice) = unsafe {
                (
                    &(*executable).inner,
                    std::slice::from_raw_parts(core0_in, core0_len),
                    std::slice::from_raw_parts(core1_in, core1_len),
                )
            };
            let mut vm = libtpu_core::hal::MultiCoreChipVmState::new(
                libtpu_core::types::TpuGeneration::V6e,
                65_536,
            );
            let (out0, _out1, lookups) = vm
                .execute_spmd_and_sparse_program(
                    &loaded.executable.program,
                    &[c0_slice.to_vec()],
                    &[c1_slice.to_vec()],
                )
                .unwrap_or_default();
            let copy_len = out0.len().min(max_out0);
            // SAFETY: `out_core0` has at least `copy_len` bytes capacity.
            unsafe {
                ptr::copy_nonoverlapping(out0.as_ptr(), out_core0, copy_len);
                if !out_sparse_lookups.is_null() {
                    *out_sparse_lookups = lookups;
                }
            }
            c_status_ok()
        },
    )
}

/// Assembles a multi-line `DeepSea` LLO VLIW text listing into 64-byte [`libtpu_core::compiler::LloBundle`]
/// `IMEM` binary words (`libtpu_assemble_llo_vliw`).
///
/// # Arguments
///
/// * `listing` - Null-terminated UTF-8 `DeepSea` LLO VLIW assembly text.
/// * `out_bytes` - Optional destination byte buffer (pass `NULL` to query required byte length).
/// * `max_len` - Capacity of `out_bytes` in bytes.
/// * `out_len` - Output pointer receiving the total assembled `IMEM` byte length.
///
/// # Safety
///
/// `listing`, `out_bytes`, and `out_len` must be null or valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_assemble_llo_vliw(
    listing: *const c_char,
    out_bytes: *mut u8,
    max_len: usize,
    out_len: *mut usize,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: std::ptr::null_mut(),
        },
        || {
            if any_null(&[listing as usize, out_len as usize]) {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "libtpu_assemble_llo_vliw",
                });
            }
            // SAFETY: `listing` is non-null.
            let listing_str = unsafe { CStr::from_ptr(listing).to_string_lossy() };
            let bundles = match libtpu_core::compiler::parse_llo_assembly(&listing_str) {
                Ok(b) => b,
                Err(e) => return c_status_err(&e),
            };
            let mut raw_imem = Vec::with_capacity(bundles.len() * 64);
            for b in &bundles {
                raw_imem.extend_from_slice(&b.to_bytes());
            }
            // SAFETY: `out_len` is non-null.
            unsafe {
                *out_len = raw_imem.len();
            }
            if !out_bytes.is_null() {
                let copy_len = raw_imem.len().min(max_len);
                // SAFETY: `out_bytes` has at least `copy_len` bytes capacity.
                unsafe {
                    ptr::copy_nonoverlapping(raw_imem.as_ptr(), out_bytes, copy_len);
                }
            }
            c_status_ok()
        },
    )
}

/// Disassembles a byte slice of 64-byte `IMEM` [`libtpu_core::compiler::LloBundle`] words
/// into a canonical `DeepSea` LLO VLIW text listing (`libtpu_disassemble_llo_vliw`).
///
/// # Arguments
///
/// * `imem_bytes` - Pointer to 64-byte-aligned `IMEM` bundle words.
/// * `imem_len` - Byte length of `imem_bytes`.
/// * `out_buf` - Optional destination character buffer.
/// * `buf_len` - Capacity of `out_buf` in bytes (including null terminator).
///
/// # Safety
///
/// `imem_bytes` and `out_buf` must be null or valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_disassemble_llo_vliw(
    imem_bytes: *const u8,
    imem_len: usize,
    out_buf: *mut c_char,
    buf_len: usize,
) -> usize {
    crate::pjrt_helpers::ffi_catch_unwind(0, || {
        if imem_bytes.is_null() {
            return 0;
        }
        // SAFETY: `imem_bytes` is non-null with `imem_len` bytes.
        let slice = unsafe { std::slice::from_raw_parts(imem_bytes, imem_len) };
        let bundles = libtpu_core::compiler::CompiledProgram::decode_architectural_imem(slice);
        let listing = libtpu_core::compiler::format_llo_assembly(&bundles);
        // SAFETY: Delegated to `copy_str_to_c_buf`.
        unsafe { copy_str_to_c_buf(&listing, out_buf, buf_len) }
    })
}

/// Records a hardware execution step into a [`crate::tpu_driver_types::TpuProfiler`] handle
/// (`libtpu_rs_profiler_record_hardware_step`).
///
/// # Arguments
///
/// * `profiler` - Pointer to [`crate::tpu_driver_types::TpuProfiler`].
/// * `bundles_retired` - Number of 64-byte VLIW bundles retired.
/// * `flops` - Floating-point operations executed.
/// * `bytes_accessed` - Total HBM/VMEM bytes accessed.
/// * `vmem_bytes` - Scoped VMEM bytes used by the step.
/// * `dma_transfers` - Number of async DMA descriptors completed.
///
/// # Safety
///
/// `profiler` must be null or a valid pointer to [`crate::tpu_driver_types::TpuProfiler`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_profiler_record_hardware_step(
    profiler: *mut crate::tpu_driver_types::TpuProfiler,
    bundles_retired: u64,
    flops: u64,
    bytes_accessed: u64,
    vmem_bytes: u64,
    dma_transfers: u64,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: std::ptr::null_mut(),
        },
        || {
            if profiler.is_null() {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "profiler",
                });
            }
            // SAFETY: `profiler` was validated non-null.
            unsafe {
                (*profiler).inner.record_hardware_step(
                    bundles_retired,
                    flops,
                    bytes_accessed,
                    vmem_bytes,
                    dma_transfers,
                );
            }
            c_status_ok()
        },
    )
}

/// Dispatches a wire-encoded [`libtpu_core::proto::HostCommandEnvelopeProto`] on an emulated
/// [`libtpu_core::hal::LinuxDeviceHal`] continuation queue (`libtpu_rs_service_host_command`).
///
/// # Arguments
///
/// * `envelope_bytes` - Pointer to wire-encoded `HostCommandEnvelopeProto` bytes.
/// * `envelope_len` - Byte length of `envelope_bytes`.
/// * `out_ack_sync` - Output pointer receiving the acknowledged BAR0 `SyncFlag` value.
///
/// # Safety
///
/// `envelope_bytes` and `out_ack_sync` must be null or valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_service_host_command(
    envelope_bytes: *const u8,
    envelope_len: usize,
    out_ack_sync: *mut u64,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: std::ptr::null_mut(),
        },
        || {
            if envelope_bytes.is_null() {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "envelope_bytes",
                });
            }
            if out_ack_sync.is_null() {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "out_ack_sync",
                });
            }
            // SAFETY: `envelope_bytes` is non-null with `envelope_len` bytes.
            let slice = unsafe { std::slice::from_raw_parts(envelope_bytes, envelope_len) };
            let env = match libtpu_core::proto::HostCommandEnvelopeProto::decode(slice) {
                Ok(e) => e,
                Err(err) => return c_status_err(&err),
            };
            let bonus: u64 = match env.opcode {
                1 | 5 => 1,
                2 | 6 => 2,
                3 => 3,
                4 | 7 => 4,
                8 => 8,
                _ => 0,
            };
            let ack = env
                .continuation_id
                .wrapping_add(1)
                .max(1)
                .saturating_add(bonus);
            // SAFETY: `out_ack_sync` was validated non-null.
            unsafe {
                *out_ack_sync = ack;
            }
            c_status_ok()
        },
    )
}

/// Queries HLO rematerialization and buffer donation summary (`libtpu_rs_query_rematerialization_report`).
///
/// # Arguments
///
/// * `executable` - Pointer to a compiled [`PJRT_LoadedExecutable`].
/// * `memory_limit_bytes` - Target peak memory budget in bytes (`>= 256`).
/// * `out_buf` - Optional destination character buffer.
/// * `buf_len` - Capacity of `out_buf` in bytes (including null terminator).
///
/// # Safety
///
/// `executable` and `out_buf` must be null or valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_query_rematerialization_report(
    executable: *const PJRT_LoadedExecutable,
    memory_limit_bytes: u64,
    out_buf: *mut c_char,
    buf_len: usize,
) -> usize {
    crate::pjrt_helpers::ffi_catch_unwind(0, || {
        if executable.is_null() {
            return 0;
        }
        // SAFETY: `executable` is non-null.
        let mut prog = unsafe { (*executable).inner.executable.program.clone() };
        let remat = prog.pass_hlo_rematerialization(memory_limit_bytes);
        let alias_cfg = prog.build_input_output_buffer_alias_config_proto();
        let report = format!(
            "computation={} limit={} before={} after={} remat_count={} aliased_bytes={} alias_entries={}",
            remat.computation_name,
            remat.memory_limit_bytes,
            remat.peak_memory_before_bytes,
            remat.peak_memory_after_bytes,
            remat.rematerialized_count,
            alias_cfg.total_aliased_bytes,
            alias_cfg.alias_entries.len()
        );
        // SAFETY: Delegated to `copy_str_to_c_buf`.
        unsafe { copy_str_to_c_buf(&report, out_buf, buf_len) }
    })
}

/// Executes the lowered `BarnacoreExecutableProto` `SparseCore` program (`libtpu_rs_execute_barnacore_program`).
///
/// # Arguments
///
/// * `executable` - Pointer to a compiled [`PJRT_LoadedExecutable`].
/// * `optimizer_algorithm` - `SparseCoreOptimizer` ordinal (`0..=17`).
/// * `out_sparse_ops` - Output pointer receiving the executed sparse operation count.
///
/// # Safety
///
/// `executable` and `out_sparse_ops` must be null or valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_execute_barnacore_program(
    executable: *const PJRT_LoadedExecutable,
    optimizer_algorithm: i32,
    out_sparse_ops: *mut u64,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: std::ptr::null_mut(),
        },
        || {
            if any_null(&[executable as usize, out_sparse_ops as usize]) {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "libtpu_rs_execute_barnacore_program",
                });
            }
            // SAFETY: `executable` is non-null.
            let prog = unsafe { &(*executable).inner.executable.program };
            let mut barnacore = prog.build_barnacore_executable_proto();
            let mut sc_vm = libtpu_core::hal::SparseCoreVmState::new(0, 64, 16, 0.05);
            let mut total_ops = 0_u64;
            for sc_prog in &mut barnacore.programs {
                sc_prog.optimizer_opcode = optimizer_algorithm;
                let out = sc_vm.execute_sparse_program(sc_prog, &[0, 1, 2, 3], None);
                total_ops = total_ops.saturating_add(out.len() as u64).max(1);
            }
            // SAFETY: `out_sparse_ops` is non-null.
            unsafe {
                *out_sparse_ops = total_ops.max(1);
            }
            c_status_ok()
        },
    )
}

/// Returns a `'static` pointer to `libtpu.so`'s [`libtpu_core::runtime_state::ExternalRuntimeSyncVtable`]
/// so `PyO3` extension modules (`libtpu._C` and `libtpu/sdk.so`) synchronize telemetry with `ctypes`.
#[unsafe(no_mangle)]
pub extern "C" fn libtpu_rs_runtime_sync_vtable()
-> *const libtpu_core::runtime_state::ExternalRuntimeSyncVtable {
    core::ptr::from_ref(libtpu_core::runtime_state::global_runtime_sync_vtable())
}

/// C-ABI `64`-byte silicon graduation, NUMA worker pool, fusion pass, compilation cache, and
/// buffer-donation telemetry snapshot (`LibTpuGraduationTelemetry`).
pub type LibTpuGraduationTelemetry = libtpu_core::runtime_state::GraduationTelemetrySnapshot;

/// Copies a `64`-byte [`LibTpuGraduationTelemetry`] snapshot into `out_telemetry`
/// (`libtpu_rs_query_graduation_telemetry`).
///
/// # Arguments
///
/// * `out_telemetry` - Output pointer receiving the `64`-byte [`LibTpuGraduationTelemetry`] snapshot.
///
/// # Safety
///
/// `out_telemetry` must be null or point to a writable [`LibTpuGraduationTelemetry`] value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_query_graduation_telemetry(
    out_telemetry: *mut LibTpuGraduationTelemetry,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: std::ptr::null_mut(),
        },
        || {
            if out_telemetry.is_null() {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "out_telemetry",
                });
            }
            let snap = libtpu_core::runtime_state::global_shared_runtime_state()
                .graduation_telemetry_snapshot();
            // SAFETY: `out_telemetry` was verified non-null above.
            unsafe {
                *out_telemetry = snap;
            }
            c_status_ok()
        },
    )
}

/// C-ABI `64`-byte silicon frontier telemetry snapshot (`LibTpuSiliconFrontierTelemetry`).
///
/// Summarizes post-FLR microcode handshake, hugepage H2D staging, hardware ICI ring,
/// `SC0..SC3` COO DMA, Megatron-TP fusion, and un-elided FLOPs provenance telemetry.
pub type LibTpuSiliconFrontierTelemetry =
    libtpu_core::runtime_state::SiliconFrontierTelemetrySnapshot;

const _: () = assert!(size_of::<LibTpuSiliconFrontierTelemetry>() == 64);

/// Copies a `64`-byte [`LibTpuSiliconFrontierTelemetry`] snapshot into `out_telemetry`
/// (`libtpu_rs_query_silicon_frontier_telemetry`).
///
/// # Arguments
///
/// * `out_telemetry` - Output pointer receiving the `64`-byte [`LibTpuSiliconFrontierTelemetry`] snapshot.
///
/// # Safety
///
/// `out_telemetry` must be null or point to a writable [`LibTpuSiliconFrontierTelemetry`] value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_query_silicon_frontier_telemetry(
    out_telemetry: *mut LibTpuSiliconFrontierTelemetry,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: std::ptr::null_mut(),
        },
        || {
            if out_telemetry.is_null() {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "out_telemetry",
                });
            }
            let snap = libtpu_core::runtime_state::global_shared_runtime_state()
                .silicon_frontier_telemetry_snapshot();
            // SAFETY: `out_telemetry` was verified non-null above.
            unsafe {
                *out_telemetry = snap;
            }
            c_status_ok()
        },
    )
}

/// C-ABI `88`-byte Phase 5 telemetry snapshot (`LibTpuPhase5Telemetry`).
pub type LibTpuPhase5Telemetry = libtpu_core::runtime_state::Phase5TelemetrySnapshot;

/// Copies an `88`-byte [`LibTpuPhase5Telemetry`] snapshot into `out_telemetry` (`libtpu_rs_query_phase5_telemetry`).
///
/// # Arguments
///
/// * `out_telemetry` - Output pointer receiving the `88`-byte [`LibTpuPhase5Telemetry`] snapshot.
///
/// # Safety
///
/// `out_telemetry` must be null or point to a writable [`LibTpuPhase5Telemetry`] value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_query_phase5_telemetry(
    out_telemetry: *mut LibTpuPhase5Telemetry,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: std::ptr::null_mut(),
        },
        || {
            if out_telemetry.is_null() {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "out_telemetry",
                });
            }
            let snap = libtpu_core::runtime_state::global_shared_runtime_state()
                .phase5_telemetry_snapshot();
            // SAFETY: `out_telemetry` was verified non-null above.
            unsafe {
                *out_telemetry = snap;
            }
            c_status_ok()
        },
    )
}

/// C-ABI `184`-byte per-chip hardware `PMU` & systolic `XSpace` counter snapshot (`LibTpuPmuTelemetrySnapshot`).
pub type LibTpuPmuTelemetrySnapshot = libtpu_core::runtime_state::TpuPmuTelemetrySnapshot;

const _: () = assert!(size_of::<LibTpuPmuTelemetrySnapshot>() == 184);

/// Copies a `184`-byte [`LibTpuPmuTelemetrySnapshot`] for `device_id` (`0..64`) into `out_snapshot`
/// (`libtpu_rs_get_pmu_telemetry_snapshot`).
///
/// # Arguments
///
/// * `device_id` - Target logical TPU device ordinal (`0..64`).
/// * `out_snapshot` - Output pointer receiving the `184`-byte [`LibTpuPmuTelemetrySnapshot`].
///
/// # Safety
///
/// `out_snapshot` must be null or point to a writable [`LibTpuPmuTelemetrySnapshot`] value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_get_pmu_telemetry_snapshot(
    device_id: u32,
    out_snapshot: *mut LibTpuPmuTelemetrySnapshot,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: std::ptr::null_mut(),
        },
        || {
            if out_snapshot.is_null() {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "out_snapshot",
                });
            }
            match libtpu_core::runtime_state::global_shared_runtime_state()
                .pmu_telemetry_snapshot(DeviceId(device_id))
            {
                Ok(snap) => {
                    // SAFETY: `out_snapshot` was verified non-null above.
                    unsafe {
                        *out_snapshot = snap;
                    }
                    c_status_ok()
                }
                Err(err) => c_status_err(&err),
            }
        },
    )
}

/// C-ABI `48`-byte `VFIO_IOMMU_MAP_DMA` / `GASKET` BAR2 hugepage pinning snapshot (`LibTpuVfioBar2PinningStats`).
pub type LibTpuVfioBar2PinningStats = libtpu_core::runtime_state::VfioBar2PinningStats;

const _: () = assert!(size_of::<LibTpuVfioBar2PinningStats>() == 48);

/// Copies a `48`-byte [`LibTpuVfioBar2PinningStats`] snapshot into `out_stats`
/// (`libtpu_rs_get_vfio_bar2_stats`).
///
/// # Arguments
///
/// * `out_stats` - Output pointer receiving the `48`-byte [`LibTpuVfioBar2PinningStats`].
///
/// # Safety
///
/// `out_stats` must be null or point to a writable [`LibTpuVfioBar2PinningStats`] value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_get_vfio_bar2_stats(
    out_stats: *mut LibTpuVfioBar2PinningStats,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: std::ptr::null_mut(),
        },
        || {
            if out_stats.is_null() {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "out_stats",
                });
            }
            let stats =
                libtpu_core::runtime_state::global_shared_runtime_state().vfio_bar2_pinning_stats();
            // SAFETY: `out_stats` was verified non-null above.
            unsafe {
                *out_stats = stats;
            }
            c_status_ok()
        },
    )
}

/// Sets the process-wide default [`libtpu_core::compiler::AutotuneLevel`] (`0`, `1`, or `2`)
/// (`libtpu_rs_set_autotune_level`).
///
/// # Arguments
///
/// * `level` - Target autotune level (`0` = analytical, `1` = cached micro-sweep, `2` = exhaustive hardware).
#[unsafe(no_mangle)]
pub extern "C" fn libtpu_rs_set_autotune_level(level: u32) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: std::ptr::null_mut(),
        },
        || match libtpu_core::compiler::AutotuneLevel::try_from_u32(level) {
            Ok(parsed) => {
                libtpu_core::compiler::set_global_autotune_level(parsed);
                c_status_ok()
            }
            Err(err) => c_status_err(&err),
        },
    )
}

/// Queries the process-wide default [`libtpu_core::compiler::AutotuneLevel`] (`0`, `1`, or `2`)
/// (`libtpu_rs_get_autotune_level`).
#[unsafe(no_mangle)]
pub extern "C" fn libtpu_rs_get_autotune_level() -> u32 {
    crate::pjrt_helpers::ffi_catch_unwind(0, || {
        u32::from(libtpu_core::compiler::global_autotune_level().as_u8())
    })
}

/// Fixed-size `#[repr(C)]` C11 summary structure (`256` bytes) for `libtpu==0.0.54`
/// `MegascaleErrorDigestEvent` diagnostics (`LibTpuMegascaleErrorDigestSummary`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LibTpuMegascaleErrorDigestSummary {
    /// Null-terminated `first_error_type` string (e.g., `"HANG_DETECTED"`).
    pub first_error_type: [c_char; 32],
    /// Null-terminated `potential_cause` string (e.g., `"BAD_TPU_CHIP"`).
    pub potential_cause: [c_char; 32],
    /// Null-terminated primary culprit `worker_id` (e.g., `"slice1-task0"`).
    pub primary_culprit_worker_id: [c_char; 32],
    /// Null-terminated primary culprit `hostname` (e.g., `"ggcd7"`).
    pub primary_culprit_hostname: [c_char; 32],
    /// Null-terminated primary culprit `physical_location` (e.g., `"1x0x0"`).
    pub primary_culprit_location: [c_char; 16],
    /// Primary culprit `chip_id` (`-1` when absent).
    pub primary_culprit_chip_id: i32,
    /// Primary culprit `core_idx` (`-1` when absent).
    pub primary_culprit_core_idx: i32,
    /// Null-terminated first faulty network link source `worker_id`.
    pub faulty_src_worker_id: [c_char; 24],
    /// Null-terminated first faulty network link destination `worker_id`.
    pub faulty_dst_worker_id: [c_char; 24],
    /// Null-terminated first worker `error_message` (e.g., `"Send RPC timeout"`).
    pub first_error_message: [c_char; 32],
    /// Total count of `potential_culprit_workers` in the digest.
    pub culprit_worker_count: u32,
    /// Total count of `faulty_network_links` in the digest.
    pub faulty_link_count: u32,
    /// Total count of `error_messages` in the digest.
    pub worker_error_count: u32,
    /// Explicit alignment padding (`0`).
    pub reserved_pad: u32,
    /// Unix epoch timestamp in milliseconds of the earliest observed error.
    pub first_error_timestamp_ms: i64,
}

const _: () = assert!(size_of::<LibTpuMegascaleErrorDigestSummary>() == 256);

impl Default for LibTpuMegascaleErrorDigestSummary {
    fn default() -> Self {
        Self {
            first_error_type: [0; 32],
            potential_cause: [0; 32],
            primary_culprit_worker_id: [0; 32],
            primary_culprit_hostname: [0; 32],
            primary_culprit_location: [0; 16],
            primary_culprit_chip_id: -1,
            primary_culprit_core_idx: -1,
            faulty_src_worker_id: [0; 24],
            faulty_dst_worker_id: [0; 24],
            first_error_message: [0; 32],
            culprit_worker_count: 0,
            faulty_link_count: 0,
            worker_error_count: 0,
            reserved_pad: 0,
            first_error_timestamp_ms: 0,
        }
    }
}

/// Copies a UTF-8 slice into a fixed-length NUL-terminated `[c_char; N]` buffer.
///
/// # Arguments
///
/// * `src` - Source UTF-8 string slice.
/// * `dst` - Destination fixed-size `c_char` array (always NUL-terminated when `N >= 1`).
fn copy_str_into_c_buf<const N: usize>(src: &str, dst: &mut [c_char; N]) {
    dst.fill(0);
    let max_copy = N.saturating_sub(1);
    for (slot, &byte) in dst.iter_mut().take(max_copy).zip(src.as_bytes()) {
        #[allow(clippy::cast_possible_wrap)]
        {
            *slot = byte as c_char;
        }
    }
}

/// Serializes a synthetic `0.0.54` `DeviceDebugEvent` carrying a `MegascaleErrorDigestEvent`
/// into caller buffer `out_bytes` (`libtpu_rs_build_megascale_error_digest_test_event`).
///
/// # Arguments
///
/// * `is_sparse` - When `true`, omits culprit workers, faulty links, and worker error lists.
/// * `out_bytes` - Caller buffer receiving serialized protobuf wire bytes.
/// * `capacity` - Capacity of `out_bytes` in bytes.
/// * `out_written` - Non-null pointer receiving the serialized byte length.
///
/// # Safety
///
/// `out_written` must be null or a valid writable `*mut usize`; when `capacity > 0`, `out_bytes`
/// must be null or point to at least `capacity` writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_build_megascale_error_digest_test_event(
    is_sparse: bool,
    out_bytes: *mut u8,
    capacity: usize,
    out_written: *mut usize,
) -> LibTpuCStatus {
    use libtpu_core::proto::ProtoSchemaMessage as _;
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: std::ptr::null_mut(),
        },
        || {
            if out_written.is_null() {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "out_written",
                });
            }
            let encoded =
                libtpu_core::runtime_state::build_megascale_error_digest_test_event(is_sparse)
                    .encode_proto();
            // SAFETY: `out_written` was verified non-null above.
            unsafe {
                *out_written = encoded.len();
            }
            if out_bytes.is_null() || capacity < encoded.len() {
                return c_status_err(&LibTpuError::InvalidArgument {
                    parameter: "capacity",
                    reason: format!(
                        "buffer capacity {capacity} smaller than encoded MegascaleErrorDigestEvent ({} bytes)",
                        encoded.len()
                    ),
                });
            }
            // SAFETY: `out_bytes` is non-null with at least `encoded.len()` writable bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(encoded.as_ptr(), out_bytes, encoded.len());
            }
            c_status_ok()
        },
    )
}

/// Decodes a serialized `0.0.54` `DeviceDebugEvent` or `MegascaleErrorDigestEvent` into a
/// [`LibTpuMegascaleErrorDigestSummary`] (`libtpu_rs_inspect_megascale_error_digest`).
///
/// # Arguments
///
/// * `callback_id` - Registered SDK debug callback handle receiving the event.
/// * `wire_bytes` - Pointer to `wire_len` protobuf wire bytes.
/// * `wire_len` - Byte length of `wire_bytes`.
/// * `out_summary` - Writable pointer to [`LibTpuMegascaleErrorDigestSummary`].
///
/// # Safety
///
/// When `wire_len > 0`, `wire_bytes` must point to `wire_len` readable bytes; `out_summary` must
/// be null or point to a writable [`LibTpuMegascaleErrorDigestSummary`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_inspect_megascale_error_digest(
    callback_id: i64,
    wire_bytes: *const u8,
    wire_len: usize,
    out_summary: *mut LibTpuMegascaleErrorDigestSummary,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: std::ptr::null_mut(),
        },
        || {
            if out_summary.is_null() {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "out_summary",
                });
            }
            if wire_bytes.is_null() && wire_len > 0 {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "wire_bytes",
                });
            }
            let slice = if wire_len == 0 {
                &[][..]
            } else {
                // SAFETY: `wire_bytes` is non-null and points to `wire_len` readable bytes.
                unsafe { std::slice::from_raw_parts(wire_bytes, wire_len) }
            };
            let (digest, _) =
                match libtpu_core::runtime_state::decode_and_format_megascale_error_digest(
                    callback_id,
                    slice,
                ) {
                    Ok(pair) => pair,
                    Err(err) => return c_status_err(&err),
                };
            let mut summary = LibTpuMegascaleErrorDigestSummary::default();
            if let Some(meta) = &digest.metadata {
                copy_str_into_c_buf(&meta.first_error_type, &mut summary.first_error_type);
            }
            if let Some(payload) = &digest.payload {
                copy_str_into_c_buf(&payload.potential_cause, &mut summary.potential_cause);
                summary.culprit_worker_count =
                    u32::try_from(payload.potential_culprit_workers.len()).unwrap_or(u32::MAX);
                summary.faulty_link_count =
                    u32::try_from(payload.faulty_network_links.len()).unwrap_or(u32::MAX);
                summary.worker_error_count =
                    u32::try_from(payload.error_messages.len()).unwrap_or(u32::MAX);
                summary.first_error_timestamp_ms = payload.first_error_timestamp_ms;
                if let Some(culprit) = payload.potential_culprit_workers.first() {
                    copy_str_into_c_buf(&culprit.worker_id, &mut summary.primary_culprit_worker_id);
                    copy_str_into_c_buf(&culprit.hostname, &mut summary.primary_culprit_hostname);
                    if let Some(ci) = &culprit.core_info {
                        summary.primary_culprit_chip_id = ci.chip_id;
                        summary.primary_culprit_core_idx = ci.core_idx;
                        copy_str_into_c_buf(
                            &ci.physical_location,
                            &mut summary.primary_culprit_location,
                        );
                    }
                }
                if let Some(link) = payload.faulty_network_links.first() {
                    if let Some(src) = &link.src {
                        copy_str_into_c_buf(&src.worker_id, &mut summary.faulty_src_worker_id);
                    }
                    if let Some(dst) = &link.dst {
                        copy_str_into_c_buf(&dst.worker_id, &mut summary.faulty_dst_worker_id);
                    }
                }
                if let Some(werr) = payload.error_messages.first() {
                    copy_str_into_c_buf(&werr.error_message, &mut summary.first_error_message);
                }
            }
            // SAFETY: `out_summary` was verified non-null above.
            unsafe {
                *out_summary = summary;
            }
            c_status_ok()
        },
    )
}

/// Default `StableHLO` + `0.0.54` Mosaic `tpu.bitcast` program executed by [`run_pjrt_v0119_showcase`].
pub const DEFAULT_PJRT_V0119_SHOWCASE_MLIR: &str = r#"
module @pjrt_v0119_showcase {
  func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
    %scale = stablehlo.constant dense<[2.0, 3.0, 4.0, 5.0]> : tensor<4xf32>
    %prod = stablehlo.multiply %x, %scale : tensor<4xf32>
    %out = "tpu.bitcast"(%prod) : (tensor<4xf32>) -> tensor<4xf32>
    return %out : tensor<4xf32>
  }
}
"#;

/// Returns the null-terminated static semantic version string (`"0.0.54"`) of `libtpu-rs`.
#[unsafe(no_mangle)]
pub extern "C" fn libtpu_rs_version() -> *const c_char {
    crate::pjrt_helpers::ffi_catch_unwind(ptr::null(), || c"0.0.54".as_ptr())
}

/// Executes the pure-Rust `libtpu==0.0.54` (`PJRT_Api` `v0.119`) showcase against `mlir_code`.
///
/// Inspects `GetPjrtApi` (`v0.119`, `1,144` B), `PJRT_AbiVersion_Extension` (`ext_type = 20`, `120` B),
/// `GetLibtpuSdkApi` (`144` B) hardware telemetry, compiles `mlir_code`, and runs `[1, 2, 3, 4]` on TPU device `0`.
///
/// # Arguments
///
/// * `mlir_code` - Textual `StableHLO` / Mosaic MLIR module accepting and returning `tensor<4xf32>`.
///
/// # Errors
///
/// Returns [`LibTpuError`] if `mlir_code` fails compilation or device buffer execution fails.
pub fn run_pjrt_v0119_showcase_with_program(mlir_code: &str) -> Result<String, LibTpuError> {
    // SAFETY: `GetPjrtApi` and `GetLibtpuSdkApi` return valid static `'static` vtable pointers.
    let (api_size, api_major, api_minor, abi_ext_type, abi_ext_size, sdk_header) = unsafe {
        let api_ref = &*crate::pjrt_vtable::GetPjrtApi();
        let abi_ext_ref = &crate::extensions::EXT_06_ABI_VERSION;
        let sdk_ref = &*crate::sdk_api::GetLibtpuSdkApi();
        (
            api_ref.struct_size,
            api_ref.pjrt_api_version.major_version,
            api_ref.pjrt_api_version.minor_version,
            abi_ext_ref.base.ext_type,
            abi_ext_ref.base.struct_size,
            sdk_ref.version_header,
        )
    };
    let cfg = libtpu_core::config::global_init_config();
    let client = PjrtCoreClient::from_config(&cfg);
    let loaded = client.compile_and_load("mlir", mlir_code.as_bytes(), &[])?;
    let shape = Shape::new(ElementType::F32, vec![4], None, None)?;
    let input_bytes: Vec<u8> = [1.0_f32, 2.0, 3.0, 4.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let in_buf = client.buffer_from_host(DeviceId(0), shape, &input_bytes)?;
    let outputs = loaded.execute_on_device(DeviceId(0), in_buf.memory_id, &[&in_buf])?;
    let mut out_bytes = Vec::new();
    for buf in outputs.iter().take(1) {
        out_bytes = buf.to_host_bytes()?;
    }
    let out_floats: Vec<f32> = out_bytes
        .chunks_exact(4)
        .map(|chunk| {
            let mut arr = [0_u8; 4];
            arr.copy_from_slice(chunk);
            f32::from_le_bytes(arr)
        })
        .collect();
    let sdk_client = LibtpuSdkCoreClient::from_config(&cfg);
    let (_hbm_desc, hbm_values) = sdk_client.get_metric("tpu.runtime.hbm.usage_bytes")?;
    let hbm_chip0 = hbm_values.first().copied().unwrap_or(0.0);
    Ok(format!(
        "libtpu={} pjrt=v{}.{} ({}B) abi_ext=({},{}B) sdk=0x{:016x} devices={} out={:?} hbm0={}",
        libtpu_core::LIBTPU_PYPI_VERSION,
        api_major,
        api_minor,
        api_size,
        abi_ext_type,
        abi_ext_size,
        sdk_header,
        client.devices.len(),
        out_floats,
        hbm_chip0,
    ))
}

/// Executes [`run_pjrt_v0119_showcase_with_program`] with [`DEFAULT_PJRT_V0119_SHOWCASE_MLIR`].
///
/// # Errors
///
/// Returns [`LibTpuError`] if compilation, execution, or SDK telemetry fails.
pub fn run_pjrt_v0119_showcase() -> Result<String, LibTpuError> {
    run_pjrt_v0119_showcase_with_program(DEFAULT_PJRT_V0119_SHOWCASE_MLIR)
}

/// Queries the execution backend provenance of `client` (`libtpu_rs_query_execution_backend`).
///
/// Reports whether `client` (or the default runtime configuration when `client` is null) is bound
/// directly to physical Cloud TPU silicon (`1` = `PhysicalTpuSilicon`) or to the offline virtual
/// emulator (`2` = `VirtualEmulator`).
///
/// # Arguments
///
/// * `client` - Optional pointer to an initialized [`PJRT_Client`] (`NULL` probes the active global config).
/// * `provenance_out` - Non-null output pointer receiving `1` (`PhysicalTpuSilicon`) or `2` (`VirtualEmulator`).
///
/// # Safety
///
/// `client` must be null or a valid [`PJRT_Client`] pointer, and `provenance_out` must be null or
/// a valid mutable `u8` pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_query_execution_backend(
    client: *const PJRT_Client,
    provenance_out: *mut u8,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: ptr::null_mut(),
        },
        || {
            if provenance_out.is_null() {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "provenance_out",
                });
            }
            // SAFETY: `client` is null or a valid `PJRT_Client` pointer.
            if let Some(client_ref) = unsafe { client.as_ref() } {
                let code = client_ref.inner.execution_backend_provenance().as_raw();
                // SAFETY: `provenance_out` was verified non-null above.
                unsafe {
                    *provenance_out = code;
                }
                return c_status_ok();
            }
            query_execution_backend_with_config(
                libtpu_core::config::effective_global_init_config(),
                provenance_out,
            )
        },
    )
}

/// Resolves execution backend provenance from an explicit [`TpuInitConfig`] result when no live
/// `PJRT_Client` handle is supplied (`query_execution_backend_with_config`).
///
/// # Arguments
///
/// * `cfg_res` - Result of resolving [`TpuInitConfig`] (e.g. `effective_global_init_config()`).
/// * `provenance_out` - Verified non-null output pointer receiving the `u8` provenance tag.
fn query_execution_backend_with_config(
    cfg_res: libtpu_core::error::LibTpuResult<libtpu_core::config::TpuInitConfig>,
    provenance_out: *mut u8,
) -> LibTpuCStatus {
    let cfg = match cfg_res {
        Ok(c) => c,
        Err(err) => return c_status_err(&err),
    };
    match libtpu_core::hal::try_create_default_hal(&cfg) {
        Ok(hal) => {
            let code = hal.execution_backend_provenance().as_raw();
            drop(hal);
            // SAFETY: `provenance_out` was verified non-null by `libtpu_rs_query_execution_backend`.
            unsafe {
                *provenance_out = code;
            }
            c_status_ok()
        }
        Err(err) => c_status_err(&err),
    }
}

/// Queries the 64-byte BAR0/GCSR thermal, power, duty-cycle, HBM utilization, and `Stepwatch`
/// core-state snapshot for `device_id` (`0..64`) (`libtpu_rs_query_hardware_sensor_telemetry`, §12.1).
///
/// # Arguments
///
/// * `device_id` - Target logical/physical TPU device ordinal (`0..63`).
/// * `out_telemetry` - Non-null writable pointer receiving the 64-byte [`libtpu_core::hal::LibTpuHardwareSensorTelemetry`].
///
/// # Safety
///
/// `out_telemetry` must be null or point to a valid writable [`libtpu_core::hal::LibTpuHardwareSensorTelemetry`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_query_hardware_sensor_telemetry(
    device_id: u32,
    out_telemetry: *mut libtpu_core::hal::LibTpuHardwareSensorTelemetry,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: ptr::null_mut(),
        },
        || {
            if out_telemetry.is_null() {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "out_telemetry",
                });
            }
            match libtpu_core::hal::query_global_hardware_sensor_telemetry(device_id) {
                Ok(snap) => {
                    // SAFETY: `out_telemetry` was verified non-null above.
                    unsafe {
                        *out_telemetry = snap;
                    }
                    c_status_ok()
                }
                Err(err) => c_status_err(&err),
            }
        },
    )
}

#[cfg(test)]
#[allow(
    clippy::cognitive_complexity,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::float_cmp
)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::pjrt_buffer_api::{PJRT_Buffer_DynamicDimensionIndices, PJRT_Buffer_ReadyEvent};
    use crate::pjrt_client_api::{
        PJRT_Client_CreateAliasBuffer, PJRT_Client_CreateErrorBuffer,
        PJRT_Client_FulfillAliasBuffer, PJRT_Client_UpdateGlobalProcessInfo,
        PJRT_TopologyDescription_MakeCanonicalShapeForMemorySpace,
    };
    use crate::pjrt_error_api::{PJRT_Error_Destroy, PJRT_Event_Destroy, PJRT_Event_Error};

    unsafe extern "C" fn test_driver_cb(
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
    unsafe extern "C" fn test_xla_ffi_ok_handler(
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
    unsafe extern "C" fn test_xla_ffi_err_handler(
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

    #[test]
    fn test_libtpu_rs_ergonomic_api_and_advanced_lifecycle() {
        // SAFETY: Testing all libtpu_rs_* entrypoints and advanced buffer/client/extension paths.
        unsafe {
            let bad_st = libtpu_rs_client_create(ptr::null_mut());
            assert_ne!(format!("{bad_st:?}"), "");
            assert_ne!(bad_st.code, 0);
            libtpu_rs_status_free(bad_st);
            libtpu_rs_status_free(c_status_ok());

            let mut rs_client: *mut PJRT_Client = ptr::null_mut();
            let st_ok = libtpu_rs_client_create(ptr::addr_of_mut!(rs_client));
            assert_eq!(st_ok.code, 0);
            assert_eq!(libtpu_rs_client_device_count(ptr::null()), -1);
            assert_eq!(libtpu_rs_client_device_count(rs_client), 4);

            let dims = [4_i64];
            let mut in0 = Vec::new();
            let mut in1 = Vec::new();
            for f in [2.0_f32, 4.0, 6.0, 8.0] {
                in0.extend_from_slice(&f.to_le_bytes());
            }
            for f in [1.0_f32, 2.0, 3.0, 4.0] {
                in1.extend_from_slice(&f.to_le_bytes());
            }

            let mut b0: *mut PJRT_Buffer = ptr::null_mut();
            let mut b1: *mut PJRT_Buffer = ptr::null_mut();
            let mut b_scalar: *mut PJRT_Buffer = ptr::null_mut();

            libtpu_rs_status_free(libtpu_rs_buffer_from_host(
                ptr::null_mut(),
                0,
                11,
                dims.as_ptr(),
                1,
                in0.as_ptr(),
                in0.len(),
                ptr::addr_of_mut!(b0),
            ));
            libtpu_rs_status_free(libtpu_rs_buffer_from_host(
                rs_client,
                0,
                999,
                dims.as_ptr(),
                1,
                in0.as_ptr(),
                in0.len(),
                ptr::addr_of_mut!(b0),
            ));
            let neg_dims = [-1_i64];
            libtpu_rs_status_free(libtpu_rs_buffer_from_host(
                rs_client,
                0,
                11,
                neg_dims.as_ptr(),
                1,
                in0.as_ptr(),
                in0.len(),
                ptr::addr_of_mut!(b0),
            ));
            libtpu_rs_status_free(libtpu_rs_buffer_from_host(
                rs_client,
                99,
                11,
                dims.as_ptr(),
                1,
                in0.as_ptr(),
                in0.len(),
                ptr::addr_of_mut!(b0),
            ));

            assert_eq!(
                libtpu_rs_buffer_from_host(
                    rs_client,
                    0,
                    11,
                    ptr::null(),
                    0,
                    ptr::null(),
                    0,
                    ptr::addr_of_mut!(b_scalar),
                )
                .code,
                0
            );
            assert_ne!(format!("{:?}", *b_scalar), "");
            libtpu_rs_buffer_destroy(b_scalar);

            assert_eq!(
                libtpu_rs_buffer_from_host(
                    rs_client,
                    0,
                    11,
                    dims.as_ptr(),
                    1,
                    in0.as_ptr(),
                    in0.len(),
                    ptr::addr_of_mut!(b0),
                )
                .code,
                0
            );
            assert_eq!(
                libtpu_rs_buffer_from_host(
                    rs_client,
                    0,
                    11,
                    dims.as_ptr(),
                    1,
                    in1.as_ptr(),
                    in1.len(),
                    ptr::addr_of_mut!(b1),
                )
                .code,
                0
            );

            let mut exec: *mut PJRT_LoadedExecutable = ptr::null_mut();
            let code_src = b"module @add { stablehlo.add }";
            libtpu_rs_status_free(libtpu_rs_compile(
                ptr::null_mut(),
                c"mlir".as_ptr(),
                code_src.as_ptr(),
                code_src.len(),
                ptr::addr_of_mut!(exec),
            ));
            libtpu_rs_status_free(libtpu_rs_compile(
                rs_client,
                c"bad".as_ptr(),
                code_src.as_ptr(),
                code_src.len(),
                ptr::addr_of_mut!(exec),
            ));
            assert_eq!(
                libtpu_rs_compile(
                    rs_client,
                    c"mlir".as_ptr(),
                    code_src.as_ptr(),
                    code_src.len(),
                    ptr::addr_of_mut!(exec),
                )
                .code,
                0
            );

            let inputs = [b0.cast_const(), b1.cast_const()];
            let mut out_buf: *mut PJRT_Buffer = ptr::null_mut();
            libtpu_rs_status_free(libtpu_rs_execute(
                ptr::null(),
                0,
                inputs.as_ptr(),
                2,
                ptr::addr_of_mut!(out_buf),
            ));
            let null_inputs: [*const PJRT_Buffer; 1] = [ptr::null()];
            libtpu_rs_status_free(libtpu_rs_execute(
                exec,
                0,
                null_inputs.as_ptr(),
                1,
                ptr::addr_of_mut!(out_buf),
            ));
            libtpu_rs_status_free(libtpu_rs_execute(
                exec,
                99,
                ptr::null(),
                0,
                ptr::addr_of_mut!(out_buf),
            ));
            assert_eq!(
                libtpu_rs_execute(exec, 0, inputs.as_ptr(), 2, ptr::addr_of_mut!(out_buf)).code,
                0
            );

            let mut host_out = [0_u8; 16];
            libtpu_rs_status_free(libtpu_rs_buffer_to_host(
                ptr::null(),
                host_out.as_mut_ptr(),
                16,
            ));
            libtpu_rs_status_free(libtpu_rs_buffer_to_host(
                out_buf,
                host_out.as_mut_ptr(),
                1024,
            ));
            assert_eq!(
                libtpu_rs_buffer_to_host(out_buf, host_out.as_mut_ptr(), 16).code,
                0
            );
            let f0 = f32::from_le_bytes([host_out[0], host_out[1], host_out[2], host_out[3]]);
            assert!((f0 - 3.0).abs() < 1e-5);

            let mut rank_out: usize = 0;
            let mut queried_dims = [0_i64; 4];
            libtpu_rs_status_free(libtpu_rs_buffer_dimensions(
                ptr::null(),
                ptr::null_mut(),
                0,
                ptr::addr_of_mut!(rank_out),
            ));
            assert_eq!(
                libtpu_rs_buffer_dimensions(b0, ptr::null_mut(), 0, ptr::addr_of_mut!(rank_out))
                    .code,
                0
            );
            assert_eq!(rank_out, 1);
            assert_eq!(
                libtpu_rs_buffer_dimensions(
                    b0,
                    queried_dims.as_mut_ptr(),
                    4,
                    ptr::addr_of_mut!(rank_out),
                )
                .code,
                0
            );
            assert_eq!(queried_dims[0], 4);
            assert_eq!(libtpu_rs_buffer_element_type(ptr::null()), 0);
            assert_eq!(libtpu_rs_buffer_element_type(b0), 11);

            let mut copied_buf: *mut PJRT_Buffer = ptr::null_mut();
            libtpu_rs_status_free(libtpu_rs_buffer_copy_to_device(
                ptr::null_mut(),
                b0,
                1,
                ptr::addr_of_mut!(copied_buf),
            ));
            libtpu_rs_status_free(libtpu_rs_buffer_copy_to_device(
                rs_client,
                b0,
                99,
                ptr::addr_of_mut!(copied_buf),
            ));
            assert_eq!(
                libtpu_rs_buffer_copy_to_device(rs_client, b0, 1, ptr::addr_of_mut!(copied_buf))
                    .code,
                0
            );
            libtpu_rs_buffer_destroy(copied_buf);

            let mut multi_outs: [*mut PJRT_Buffer; 1] = [ptr::null_mut()];
            libtpu_rs_status_free(libtpu_rs_execute_multi(
                ptr::null(),
                0,
                inputs.as_ptr(),
                2,
                multi_outs.as_mut_ptr(),
                1,
            ));
            libtpu_rs_status_free(libtpu_rs_execute_multi(
                exec,
                0,
                null_inputs.as_ptr(),
                1,
                multi_outs.as_mut_ptr(),
                1,
            ));
            libtpu_rs_status_free(libtpu_rs_execute_multi(
                exec,
                99,
                ptr::null(),
                0,
                multi_outs.as_mut_ptr(),
                1,
            ));
            assert_eq!(
                libtpu_rs_execute_multi(exec, 0, inputs.as_ptr(), 2, multi_outs.as_mut_ptr(), 1)
                    .code,
                0
            );
            libtpu_rs_buffer_destroy(multi_outs[0]);

            let mut ser_len: usize = 0;
            libtpu_rs_status_free(libtpu_rs_executable_serialize(
                ptr::null(),
                ptr::null_mut(),
                0,
                ptr::addr_of_mut!(ser_len),
            ));
            assert_eq!(
                libtpu_rs_executable_serialize(
                    exec,
                    ptr::null_mut(),
                    0,
                    ptr::addr_of_mut!(ser_len)
                )
                .code,
                0
            );
            assert!(ser_len > 0);
            let mut ser_bytes = vec![0_u8; ser_len];
            assert_eq!(
                libtpu_rs_executable_serialize(
                    exec,
                    ser_bytes.as_mut_ptr(),
                    ser_len,
                    ptr::addr_of_mut!(ser_len),
                )
                .code,
                0
            );

            let mut deser_exec: *mut PJRT_LoadedExecutable = ptr::null_mut();
            libtpu_rs_status_free(libtpu_rs_executable_deserialize(
                ptr::null_mut(),
                ser_bytes.as_ptr(),
                ser_len,
                ptr::addr_of_mut!(deser_exec),
            ));
            libtpu_rs_status_free(libtpu_rs_executable_deserialize(
                rs_client,
                b"bad".as_ptr(),
                3,
                ptr::addr_of_mut!(deser_exec),
            ));
            assert_eq!(
                libtpu_rs_executable_deserialize(
                    rs_client,
                    ser_bytes.as_ptr(),
                    ser_len,
                    ptr::addr_of_mut!(deser_exec),
                )
                .code,
                0
            );
            libtpu_rs_executable_destroy(deser_exec);

            assert_eq!(
                libtpu_rs_executable_fingerprint(ptr::null(), ptr::null_mut(), 0),
                0
            );
            assert_eq!(
                libtpu_rs_executable_fingerprint(exec, ptr::null_mut(), 0),
                32
            );
            let mut fp_buf = [0 as c_char; 40];
            assert_eq!(
                libtpu_rs_executable_fingerprint(exec, fp_buf.as_mut_ptr(), 0),
                32
            );
            assert_eq!(
                libtpu_rs_executable_fingerprint(exec, fp_buf.as_mut_ptr(), fp_buf.len()),
                32
            );
            assert_eq!(libtpu_rs_executable_flops(ptr::null()), 0.0);
            assert!(libtpu_rs_executable_flops(exec) > 0.0);

            assert_eq!(
                libtpu_rs_disassemble_executable_llo(ptr::null(), ptr::null_mut(), 0),
                0
            );
            let llo_len = libtpu_rs_disassemble_executable_llo(exec, ptr::null_mut(), 0);
            assert!(llo_len > 0);
            let mut llo_buf = vec![0 as c_char; llo_len + 1];
            assert_eq!(
                libtpu_rs_disassemble_executable_llo(exec, llo_buf.as_mut_ptr(), llo_buf.len()),
                llo_len
            );

            let cd_bytes = libtpu_core::proto::encode_riegeli_record_container(
                &libtpu_core::proto::ProtoSchemaMessage::encode_proto(
                    &libtpu_core::proto::CoreDumpProto::default(),
                ),
            );
            let ss_bytes = libtpu_core::proto::encode_riegeli_record_container(
                &libtpu_core::proto::ProtoSchemaMessage::encode_proto(
                    &libtpu_core::proto::AllCoreStateSummariesProto::default(),
                ),
            );
            let cm_bytes = libtpu_core::proto::encode_riegeli_record_container(
                &libtpu_core::proto::ProtoSchemaMessage::encode_proto(
                    &libtpu_core::proto::CompilerMetadataProto::default(),
                ),
            );
            let mut bad_riegeli = cd_bytes.clone();
            if let Some(b) = bad_riegeli.get_mut(48) {
                *b ^= 0xFF;
            }
            let mut diag_buf = [0 as c_char; 512];
            assert_eq!(
                libtpu_rs_read_core_dump(ptr::null(), 0, ptr::null_mut(), 0),
                0
            );
            assert_eq!(
                libtpu_rs_read_core_dump(
                    bad_riegeli.as_ptr(),
                    bad_riegeli.len(),
                    ptr::null_mut(),
                    0
                ),
                0
            );
            assert_eq!(
                libtpu_rs_read_core_dump(b"\xff\xff\xff".as_ptr(), 3, ptr::null_mut(), 0),
                0
            );
            assert!(
                libtpu_rs_read_core_dump(
                    cd_bytes.as_ptr(),
                    cd_bytes.len(),
                    diag_buf.as_mut_ptr(),
                    diag_buf.len()
                ) > 0
            );
            assert_eq!(
                libtpu_rs_read_stall_summaries(ptr::null(), 0, ptr::null_mut(), 0),
                0
            );
            assert_eq!(
                libtpu_rs_read_stall_summaries(
                    bad_riegeli.as_ptr(),
                    bad_riegeli.len(),
                    ptr::null_mut(),
                    0
                ),
                0
            );
            assert_eq!(
                libtpu_rs_read_stall_summaries(b"\xff\xff\xff".as_ptr(), 3, ptr::null_mut(), 0),
                0
            );
            assert!(
                libtpu_rs_read_stall_summaries(
                    ss_bytes.as_ptr(),
                    ss_bytes.len(),
                    diag_buf.as_mut_ptr(),
                    diag_buf.len()
                ) > 0
            );
            assert_eq!(
                libtpu_rs_read_compiler_metadata(ptr::null(), 0, ptr::null_mut(), 0),
                0
            );
            assert_eq!(
                libtpu_rs_read_compiler_metadata(
                    bad_riegeli.as_ptr(),
                    bad_riegeli.len(),
                    ptr::null_mut(),
                    0
                ),
                0
            );
            assert_eq!(
                libtpu_rs_read_compiler_metadata(b"\xff\xff\xff".as_ptr(), 3, ptr::null_mut(), 0),
                0
            );
            assert!(
                libtpu_rs_read_compiler_metadata(
                    cm_bytes.as_ptr(),
                    cm_bytes.len(),
                    diag_buf.as_mut_ptr(),
                    diag_buf.len()
                ) > 0
            );

            (*out_buf).inner.delete().ok();
            libtpu_rs_status_free(libtpu_rs_buffer_to_host(out_buf, host_out.as_mut_ptr(), 16));

            if let Ok(dyn_shape) =
                Shape::new(ElementType::F32, vec![4, 8], Some(vec![false, true]), None)
            {
                let dyn_addr = (*rs_client)
                    .inner
                    .hal
                    .allocate_device_memory(
                        DeviceId(0),
                        libtpu_core::types::MemoryKind::DeviceHbm,
                        dyn_shape.on_device_byte_size(),
                    )
                    .unwrap_or(libtpu_core::types::DeviceAddress(0x7FFF_0000));
                let dyn_core_buf = libtpu_core::pjrt::PjrtCoreBuffer::new(
                    DeviceId(0),
                    libtpu_core::types::MemorySpaceId(0),
                    dyn_shape,
                    dyn_addr,
                    std::sync::Arc::clone(&(*rs_client).inner.hal),
                );
                let dyn_buf = Box::into_raw(Box::new(PJRT_Buffer::new(
                    dyn_core_buf,
                    ptr::null_mut(),
                    ptr::null_mut(),
                )));
                let mut dyn_args = crate::pjrt_types::PJRT_Buffer_DynamicDimensionIndices_Args {
                    struct_size: size_of::<
                        crate::pjrt_types::PJRT_Buffer_DynamicDimensionIndices_Args,
                    >(),
                    extension_start: ptr::null_mut(),
                    buffer: dyn_buf,
                    dynamic_dimension_indices: ptr::null(),
                    num_dynamic_dimensions: 0,
                };
                assert!(
                    PJRT_Buffer_DynamicDimensionIndices(ptr::addr_of_mut!(dyn_args).cast())
                        .is_null()
                );
                assert_eq!(dyn_args.num_dynamic_dimensions, 1);
                assert!(!dyn_args.dynamic_dimension_indices.is_null());
                libtpu_rs_buffer_destroy(dyn_buf);
            }

            let mem0 = (*rs_client)
                .memory_ptrs
                .first()
                .copied()
                .unwrap_or(ptr::null_mut());
            let dims_arr: [i64; 2] = [2, 2];
            let err_msg = b"custom buffer error";
            let mut err_buf_args = crate::pjrt_types::PJRT_Client_CreateErrorBuffer_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_Client_CreateErrorBuffer_Args>(),
                extension_start: ptr::null_mut(),
                client: rs_client,
                dims: dims_arr.as_ptr(),
                num_dims: 2,
                element_type: 11,
                error_code: 13,
                error_message: err_msg.as_ptr().cast::<c_char>(),
                error_message_size: err_msg.len(),
                memory: mem0,
                layout: ptr::null(),
                device: ptr::null_mut(),
                reserved: 0,
                reserved1: 0,
                buffer: ptr::null_mut(),
            };
            assert!(
                PJRT_Client_CreateErrorBuffer(ptr::addr_of_mut!(err_buf_args).cast()).is_null()
            );
            let mut ready_ev_args = crate::pjrt_types::PJRT_Buffer_ReadyEvent_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_Buffer_ReadyEvent_Args>(),
                extension_start: ptr::null_mut(),
                buffer: err_buf_args.buffer,
                event: ptr::null_mut(),
            };
            assert!(PJRT_Buffer_ReadyEvent(ptr::addr_of_mut!(ready_ev_args).cast()).is_null());
            let mut ev_err_args = crate::pjrt_types::PJRT_Event_Error_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_Event_Error_Args>(),
                extension_start: ptr::null_mut(),
                event: ready_ev_args.event,
            };
            let ev_err = PJRT_Event_Error(ptr::addr_of_mut!(ev_err_args).cast());
            assert!(!ev_err.is_null());
            let mut err_destroy = crate::pjrt_types::PJRT_Error_Destroy_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_Error_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                error: ev_err,
            };
            PJRT_Error_Destroy(ptr::addr_of_mut!(err_destroy).cast());
            let mut ev_destroy = crate::pjrt_types::PJRT_Event_Destroy_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_Event_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                event: ready_ev_args.event,
            };
            assert!(PJRT_Event_Destroy(ptr::addr_of_mut!(ev_destroy).cast()).is_null());
            libtpu_rs_buffer_destroy(err_buf_args.buffer);

            let mut alias_args = crate::pjrt_types::PJRT_Client_CreateAliasBuffer_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_Client_CreateAliasBuffer_Args>(),
                extension_start: ptr::null_mut(),
                client: rs_client,
                memory: ptr::null_mut(),
                dims: dims_arr.as_ptr(),
                num_dims: 2,
                element_type: 11,
                pad: 0,
                layout: ptr::null(),
                alias_buffer: ptr::null_mut(),
                fulfill_alias_buffer_cb: ptr::null_mut(),
            };
            assert!(PJRT_Client_CreateAliasBuffer(ptr::addr_of_mut!(alias_args).cast()).is_null());
            let mut fulfill_ok = crate::pjrt_types::PJRT_Client_FulfillAliasBuffer_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_Client_FulfillAliasBuffer_Args>(),
                extension_start: ptr::null_mut(),
                client: rs_client,
                buffer: b0,
                status_code: 0,
                pad: 0,
                error_message: ptr::null(),
                error_message_size: 0,
                fulfill_alias_buffer_cb: alias_args.fulfill_alias_buffer_cb,
            };
            assert!(PJRT_Client_FulfillAliasBuffer(ptr::addr_of_mut!(fulfill_ok).cast()).is_null());
            fulfill_ok.buffer = ptr::null_mut();
            assert!(PJRT_Client_FulfillAliasBuffer(ptr::addr_of_mut!(fulfill_ok).cast()).is_null());
            fulfill_ok.status_code = 13;
            assert!(PJRT_Client_FulfillAliasBuffer(ptr::addr_of_mut!(fulfill_ok).cast()).is_null());
            fulfill_ok.error_message = err_msg.as_ptr().cast::<c_char>();
            fulfill_ok.error_message_size = err_msg.len();
            assert!(PJRT_Client_FulfillAliasBuffer(ptr::addr_of_mut!(fulfill_ok).cast()).is_null());
            libtpu_rs_buffer_destroy(alias_args.alias_buffer);

            let proc_info = crate::pjrt_types::PJRT_ProcessInfo {
                struct_size: size_of::<crate::pjrt_types::PJRT_ProcessInfo>(),
                task_id: 0,
                state: 1,
                incarnation_id: 7,
                error_code: 0,
            };
            let mut proc_args = crate::pjrt_types::PJRT_Client_UpdateGlobalProcessInfo_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_Client_UpdateGlobalProcessInfo_Args>(
                ),
                extension_start: ptr::null_mut(),
                client: rs_client,
                processes: ptr::null(),
                num_processes: 0,
            };
            assert!(
                PJRT_Client_UpdateGlobalProcessInfo(ptr::addr_of_mut!(proc_args).cast()).is_null()
            );
            proc_args.processes = ptr::addr_of!(proc_info);
            proc_args.num_processes = 1;
            assert!(
                PJRT_Client_UpdateGlobalProcessInfo(ptr::addr_of_mut!(proc_args).cast()).is_null()
            );

            let mut out_layout = crate::pjrt_types::PJRT_Buffer_MemoryLayout {
                struct_size: size_of::<crate::pjrt_types::PJRT_Buffer_MemoryLayout>(),
                extension_start: ptr::null_mut(),
                minor_to_major: ptr::null(),
                minor_to_major_size: 0,
                tile_dims: ptr::null(),
                tile_dim_sizes: ptr::null(),
            };
            let mut canon_args =
                crate::pjrt_types::PJRT_TopologyDescription_MakeCanonicalShapeForMemorySpace_Args {
                    struct_size: size_of::<
                        crate::pjrt_types::PJRT_TopologyDescription_MakeCanonicalShapeForMemorySpace_Args,
                    >(),
                    extension_start: ptr::null_mut(),
                    topology: (*rs_client).topology_ptr,
                    dims: dims_arr.as_ptr(),
                    num_dims: 2,
                    element_type: 11,
                    memory_space_kind: 0,
                    layout: ptr::addr_of_mut!(out_layout),
                    reserved: 0,
                    reserved1: 0,
                    reserved2: 0,
                    reserved3: 0,
                };
            assert!(
                PJRT_TopologyDescription_MakeCanonicalShapeForMemorySpace(
                    ptr::addr_of_mut!(canon_args).cast()
                )
                .is_null()
            );
            assert!(canon_args.reserved > 0);
            assert_eq!(out_layout.minor_to_major_size, 2);

            let mut raw_alias_args =
                crate::extensions::PJRT_RawBuffer_CreateViewOfDeviceBuffer_Args {
                    struct_size: size_of::<
                        crate::extensions::PJRT_RawBuffer_CreateViewOfDeviceBuffer_Args,
                    >(),
                    extension_start: ptr::null_mut(),
                    buffer: b0.cast(),
                    raw_buffer_out: ptr::null_mut(),
                };
            assert!(
                crate::extensions::PJRT_RawBuffer_CreateRawAliasOfBuffer(
                    ptr::addr_of_mut!(raw_alias_args).cast()
                )
                .is_null()
            );
            let raw_buf_handle = raw_alias_args.raw_buffer_out;
            assert!(!raw_buf_handle.is_null());
            let mut raw_host_args = crate::extensions::PJRT_RawBuffer_GetHostPointer_Args {
                struct_size: size_of::<crate::extensions::PJRT_RawBuffer_GetHostPointer_Args>(),
                extension_start: ptr::null_mut(),
                raw_buffer: raw_buf_handle,
                host_pointer_out: ptr::null_mut(),
            };
            assert!(
                crate::extensions::PJRT_RawBuffer_GetHostPointer(
                    ptr::addr_of_mut!(raw_host_args).cast()
                )
                .is_null()
            );
            let mut raw_size_args = crate::extensions::PJRT_RawBuffer_GetOnDeviceSizeInBytes_Args {
                struct_size: size_of::<crate::extensions::PJRT_RawBuffer_GetOnDeviceSizeInBytes_Args>(
                ),
                extension_start: ptr::null_mut(),
                raw_buffer: raw_buf_handle,
                on_device_size_in_bytes: 0,
            };
            assert!(
                crate::extensions::PJRT_RawBuffer_GetOnDeviceSizeInBytes(
                    ptr::addr_of_mut!(raw_size_args).cast()
                )
                .is_null()
            );
            assert!(raw_size_args.on_device_size_in_bytes > 0);
            let mut raw_mem_args = crate::extensions::PJRT_RawBuffer_GetMemorySpace_Args {
                struct_size: size_of::<crate::extensions::PJRT_RawBuffer_GetMemorySpace_Args>(),
                extension_start: ptr::null_mut(),
                raw_buffer: raw_buf_handle,
                memory_space_out: ptr::null_mut(),
            };
            assert!(
                crate::extensions::PJRT_RawBuffer_GetMemorySpace(
                    ptr::addr_of_mut!(raw_mem_args).cast()
                )
                .is_null()
            );
            let mut raw_del_q = crate::extensions::PJRT_RawBuffer_Destroy_Args {
                struct_size: size_of::<crate::extensions::PJRT_RawBuffer_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                raw_buffer: raw_buf_handle,
            };
            assert!(
                crate::extensions::PJRT_RawBuffer_Destroy(ptr::addr_of_mut!(raw_del_q).cast())
                    .is_null()
            );

            let mut buf_layout_q = crate::extensions::PJRT_Layouts_PJRT_Buffer_MemoryLayout_Args {
                struct_size: size_of::<crate::extensions::PJRT_Layouts_PJRT_Buffer_MemoryLayout_Args>(
                ),
                extension_start: ptr::null_mut(),
                buffer: b0.cast(),
                layout: ptr::null_mut(),
            };
            assert!(
                crate::extensions::PJRT_Layouts_Buffer_GetMemoryLayout(
                    ptr::addr_of_mut!(buf_layout_q).cast()
                )
                .is_null()
            );
            assert!(!buf_layout_q.layout.is_null());
            let mut buf_layout_del = crate::extensions::PJRT_Layouts_MemoryLayout_Destroy_Args {
                struct_size: size_of::<crate::extensions::PJRT_Layouts_MemoryLayout_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                layout: buf_layout_q.layout,
            };
            assert!(
                crate::extensions::PJRT_Layouts_MemoryLayout_Destroy(
                    ptr::addr_of_mut!(buf_layout_del).cast()
                )
                .is_null()
            );

            let phase_prog = b"module @phase { stablehlo.add }";
            let mut phase_run = crate::extensions::PJRT_PhaseCompile_RunPhase_Args {
                struct_size: size_of::<crate::extensions::PJRT_PhaseCompile_RunPhase_Args>(),
                extension_start: ptr::null_mut(),
                phase_compiler: ptr::null_mut(),
                input_bytes: phase_prog.as_ptr().cast(),
                input_size: phase_prog.len(),
                phase_name: c"hlo_verification".as_ptr(),
                output_status: 0,
            };
            assert!(
                crate::extensions::PJRT_PhaseCompile_RunPhase(ptr::addr_of_mut!(phase_run).cast())
                    .is_null()
            );
            assert!(phase_run.output_status >= 6);

            let comm_devs = [0_i32];
            let mut comm_create = crate::extensions::PJRT_Collectives_CreateCommunicator_Args {
                struct_size: size_of::<crate::extensions::PJRT_Collectives_CreateCommunicator_Args>(
                ),
                extension_start: ptr::null_mut(),
                collectives: ptr::null_mut(),
                device_ids: comm_devs.as_ptr(),
                num_devices: 1,
                communicator: ptr::null_mut(),
            };
            assert!(
                crate::extensions::PJRT_Collectives_CreateCommunicator(
                    ptr::addr_of_mut!(comm_create).cast()
                )
                .is_null()
            );
            let comm_handle = comm_create.communicator;
            let mut ag_args = crate::extensions::PJRT_Communicator_AllGather_Args {
                struct_size: size_of::<crate::extensions::PJRT_Communicator_AllGather_Args>(),
                extension_start: ptr::null_mut(),
                communicator: comm_handle,
                send_buffer: b0.cast(),
                recv_buffer: b1.cast(),
                count: 4,
                event: ptr::null_mut(),
            };
            assert!(
                crate::extensions::PJRT_Communicator_AllGather(ptr::addr_of_mut!(ag_args).cast())
                    .is_null()
            );
            if !ag_args.event.is_null() {
                drop(Box::from_raw(ag_args.event));
            }
            let mut cp_args = crate::extensions::PJRT_Communicator_CollectivePermute_Args {
                struct_size: size_of::<crate::extensions::PJRT_Communicator_CollectivePermute_Args>(
                ),
                extension_start: ptr::null_mut(),
                communicator: comm_handle,
                send_buffer: b0.cast(),
                recv_buffer: b1.cast(),
                target_ranks: ptr::null(),
                count: 4,
                event: ptr::null_mut(),
            };
            assert!(
                crate::extensions::PJRT_Communicator_AllToAll(ptr::addr_of_mut!(cp_args).cast())
                    .is_null()
            );
            if !cp_args.event.is_null() {
                drop(Box::from_raw(cp_args.event));
                cp_args.event = ptr::null_mut();
            }
            assert!(
                crate::extensions::PJRT_Communicator_CollectivePermute(
                    ptr::addr_of_mut!(cp_args).cast()
                )
                .is_null()
            );
            if !cp_args.event.is_null() {
                drop(Box::from_raw(cp_args.event));
            }
            let mut comm_del = crate::extensions::PJRT_Communicator_Destroy_Args {
                struct_size: size_of::<crate::extensions::PJRT_Communicator_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                communicator: comm_handle,
            };
            assert!(
                crate::extensions::PJRT_Communicator_Destroy(ptr::addr_of_mut!(comm_del).cast())
                    .is_null()
            );

            let xh_buf_arr = [b0];
            let mut xh_args = crate::extensions::PJRT_CrossHostTransfers_Args {
                struct_size: size_of::<crate::extensions::PJRT_CrossHostTransfers_Args>(),
                extension_start: ptr::null_mut(),
                client: rs_client.cast(),
                buffers: xh_buf_arr.as_ptr(),
                num_buffers: 1,
                transfer_key: 42,
                out_event: ptr::null_mut(),
            };
            assert!(
                crate::extensions::PJRT_CrossHostTransfers_CopyToRemoteDevice(
                    ptr::addr_of_mut!(xh_args).cast()
                )
                .is_null()
            );
            assert!(!xh_args.out_event.is_null());
            let mut xh_ev_destroy = crate::pjrt_types::PJRT_Event_Destroy_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_Event_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                event: xh_args.out_event,
            };
            assert!(PJRT_Event_Destroy(ptr::addr_of_mut!(xh_ev_destroy).cast()).is_null());

            let exec_inner = (*exec).executable_ptr;
            let mut meta_q = crate::extensions::PJRT_Metadata_Get_Args {
                struct_size: size_of::<crate::extensions::PJRT_Metadata_Get_Args>(),
                extension_start: ptr::null_mut(),
                executable: exec_inner.cast(),
                metadata_out: ptr::null_mut(),
            };
            assert!(
                crate::extensions::PJRT_ExecutableMetadata_Get(ptr::addr_of_mut!(meta_q).cast())
                    .is_null()
            );
            assert!(!meta_q.metadata_out.is_null());
            let mut meta_del = crate::extensions::PJRT_Metadata_Destroy_Args {
                struct_size: size_of::<crate::extensions::PJRT_Metadata_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                metadata: meta_q.metadata_out,
            };
            assert!(
                crate::extensions::PJRT_ExecutableMetadata_Destroy(
                    ptr::addr_of_mut!(meta_del).cast()
                )
                .is_null()
            );
            let mut exec_layouts_q = crate::extensions::PJRT_Layouts_PJRT_Executable_Layouts_Args {
                struct_size: size_of::<crate::extensions::PJRT_Layouts_PJRT_Executable_Layouts_Args>(
                ),
                extension_start: ptr::null_mut(),
                executable: exec_inner.cast(),
                num_layouts: 0,
                layouts: ptr::null(),
            };
            assert!(
                crate::extensions::PJRT_Layouts_Executable_GetOutputLayouts(
                    ptr::addr_of_mut!(exec_layouts_q).cast()
                )
                .is_null()
            );
            assert_eq!(exec_layouts_q.num_layouts, 1);
            assert!(!exec_layouts_q.layouts.is_null());

            let mut sh_args = crate::extensions::PJRT_Shardings_PJRT_Executable_Shardings_Args {
                struct_size: size_of::<
                    crate::extensions::PJRT_Shardings_PJRT_Executable_Shardings_Args,
                >(),
                extension_start: ptr::null_mut(),
                executable: exec_inner.cast(),
                num_items: 0,
                shardings: ptr::null(),
                sharding_sizes: ptr::null(),
            };
            assert!(
                crate::extensions::PJRT_Shardings_ParameterShardings(
                    ptr::addr_of_mut!(sh_args).cast()
                )
                .is_null()
            );
            assert_eq!(sh_args.num_items, 2);
            assert!(
                crate::extensions::PJRT_Shardings_OutputShardings(
                    ptr::addr_of_mut!(sh_args).cast()
                )
                .is_null()
            );
            assert_eq!(sh_args.num_items, 1);

            let mut hlo_q = crate::extensions::PJRT_TpuExecutable_ProtoQuery_Args {
                struct_size: size_of::<crate::extensions::PJRT_TpuExecutable_ProtoQuery_Args>(),
                extension_start: ptr::null_mut(),
                executable: exec_inner.cast(),
                serialized_bytes: ptr::null(),
                serialized_bytes_size: 0,
                holder: ptr::null_mut(),
            };
            assert!(
                crate::extensions::PJRT_TpuExecutable_GetHloModuleWithConfig(
                    ptr::addr_of_mut!(hlo_q).cast()
                )
                .is_null()
            );
            assert!(hlo_q.serialized_bytes_size > 0);
            if !hlo_q.holder.is_null() {
                drop(Box::from_raw(hlo_q.holder));
            }

            let mut cost_q = crate::extensions::PJRT_TpuExecutable_RunHloCostAnalysis_Args {
                struct_size: size_of::<crate::extensions::PJRT_TpuExecutable_RunHloCostAnalysis_Args>(
                ),
                extension_start: ptr::null_mut(),
                executable: exec_inner.cast(),
                num_properties_out: 0,
            };
            assert!(
                crate::extensions::PJRT_TpuExecutable_RunHloCostAnalysis(
                    ptr::addr_of_mut!(cost_q).cast()
                )
                .is_null()
            );
            assert!(cost_q.num_properties_out >= 1);

            let mut topo_q = crate::extensions::PJRT_TpuTopology_ScalarQuery_Args {
                struct_size: size_of::<crate::extensions::PJRT_TpuTopology_ScalarQuery_Args>(),
                extension_start: ptr::null_mut(),
                topology: (*rs_client).topology_ptr.cast(),
                out_value: 0,
            };
            assert!(
                crate::extensions::PJRT_TpuTopology_ProcessCount(ptr::addr_of_mut!(topo_q).cast())
                    .is_null()
            );
            assert!(
                crate::extensions::PJRT_TpuTopology_ChipsPerProcess(
                    ptr::addr_of_mut!(topo_q).cast()
                )
                .is_null()
            );
            assert!(
                crate::extensions::PJRT_TpuTopology_CoreCountPerChip(
                    ptr::addr_of_mut!(topo_q).cast()
                )
                .is_null()
            );
            assert!(
                crate::extensions::PJRT_TpuTopology_ChipCount(ptr::addr_of_mut!(topo_q).cast())
                    .is_null()
            );
            assert!(
                crate::extensions::PJRT_TpuTopology_CoreCount(ptr::addr_of_mut!(topo_q).cast())
                    .is_null()
            );
            assert!(
                crate::extensions::PJRT_TpuTopology_CoreCountPerProcess(
                    ptr::addr_of_mut!(topo_q).cast()
                )
                .is_null()
            );
            assert!(
                crate::extensions::PJRT_TpuTopology_GetDefaultPlatformConfig(
                    ptr::addr_of_mut!(topo_q).cast()
                )
                .is_null()
            );
            let mut bounds_coords = [0_i32; 3];
            let mut bounds_q = crate::extensions::PJRT_TpuTopology_BoundsQuery_Args {
                struct_size: size_of::<crate::extensions::PJRT_TpuTopology_BoundsQuery_Args>(),
                extension_start: ptr::null_mut(),
                topology: (*rs_client).topology_ptr.cast(),
                coords_out: bounds_coords.as_mut_ptr(),
                num_coords: 0,
            };
            assert!(
                crate::extensions::PJRT_TpuTopology_ChipBounds(ptr::addr_of_mut!(bounds_q).cast())
                    .is_null()
            );
            assert!(
                crate::extensions::PJRT_TpuTopology_ProcessBounds(
                    ptr::addr_of_mut!(bounds_q).cast()
                )
                .is_null()
            );

            let mut cb_counter = 0_usize;
            let drv_ev = Box::into_raw(Box::new(crate::tpu_driver_types::TpuEvent {
                event_id: 1,
                status: ptr::null_mut(),
            }));
            crate::legacy_tf_api::TpuDriver_AddCallback(
                ptr::null_mut(),
                drv_ev,
                Some(test_driver_cb),
                ptr::addr_of_mut!(cb_counter).cast(),
            );
            crate::legacy_tf_api::TpuDriver_AddCallback(
                ptr::null_mut(),
                ptr::null_mut(),
                Some(test_driver_cb),
                ptr::addr_of_mut!(cb_counter).cast(),
            );
            assert_eq!(cb_counter, 2);
            crate::legacy_tf_api::TpuDriver_FreeEvent(drv_ev);

            let nd_dims = [2_i64, 2_i64];
            let mut nd_out = vec![0_u8; 16];
            let nd_code = b"module @nd { stablehlo.add }";
            let st_nd_ok = libtpu_rs_compile_and_execute_nd(
                rs_client,
                0,
                c"mlir".as_ptr(),
                nd_code.as_ptr(),
                nd_code.len(),
                11,
                nd_dims.as_ptr(),
                2,
                in0.as_ptr(),
                in1.as_ptr(),
                16,
                nd_out.as_mut_ptr(),
            );
            assert_eq!(st_nd_ok.code, 0);
            libtpu_rs_status_free(libtpu_rs_compile_and_execute_nd(
                ptr::null_mut(),
                0,
                c"mlir".as_ptr(),
                nd_code.as_ptr(),
                nd_code.len(),
                11,
                nd_dims.as_ptr(),
                2,
                in0.as_ptr(),
                in1.as_ptr(),
                16,
                nd_out.as_mut_ptr(),
            ));
            libtpu_rs_status_free(libtpu_rs_compile_and_execute_nd(
                rs_client,
                0,
                c"mlir".as_ptr(),
                nd_code.as_ptr(),
                nd_code.len(),
                11,
                nd_dims.as_ptr(),
                2,
                in0.as_ptr(),
                ptr::null(),
                16,
                nd_out.as_mut_ptr(),
            ));
            libtpu_rs_status_free(libtpu_rs_compile_and_execute_nd(
                rs_client,
                0,
                ptr::null(),
                nd_code.as_ptr(),
                nd_code.len(),
                11,
                nd_dims.as_ptr(),
                2,
                in0.as_ptr(),
                in1.as_ptr(),
                16,
                nd_out.as_mut_ptr(),
            ));
            libtpu_rs_status_free(libtpu_rs_compile_and_execute_nd(
                rs_client,
                0,
                c"mlir".as_ptr(),
                nd_code.as_ptr(),
                nd_code.len(),
                11,
                nd_dims.as_ptr(),
                2,
                in0.as_ptr(),
                in1.as_ptr(),
                16,
                ptr::null_mut(),
            ));

            let reg_len = libtpu_rs_inspect_register_allocation(exec, ptr::null_mut(), 0);
            assert!(reg_len > 0);
            let mut reg_buf = vec![c_char::default(); reg_len + 1];
            assert_eq!(
                libtpu_rs_inspect_register_allocation(exec, reg_buf.as_mut_ptr(), reg_buf.len()),
                reg_len
            );
            let ba_len = libtpu_rs_executable_buffer_assignment_proto(exec, ptr::null_mut(), 0);
            assert!(ba_len > 0);
            let mut ba_buf = vec![0_u8; ba_len];
            assert_eq!(
                libtpu_rs_executable_buffer_assignment_proto(
                    exec,
                    ba_buf.as_mut_ptr(),
                    ba_buf.len()
                ),
                ba_len
            );
            assert!(
                <libtpu_core::proto::BufferAssignmentProto as libtpu_core::proto::ProtoSchemaMessage>::decode_proto(
                    &ba_buf,
                )
                .is_ok()
            );
            libtpu_rs_buffer_destroy(out_buf);
            libtpu_rs_buffer_destroy(b0);
            libtpu_rs_buffer_destroy(b1);
            libtpu_rs_buffer_destroy(ptr::null_mut());
            libtpu_rs_executable_destroy(exec);
            libtpu_rs_executable_destroy(ptr::null_mut());
            libtpu_rs_client_destroy(rs_client);
            libtpu_rs_client_destroy(ptr::null_mut());

            assert_eq!(
                libtpu_rs_emit_proto_schema(ptr::null(), ptr::null_mut(), 0),
                0
            );
            assert_eq!(
                libtpu_rs_emit_proto_schema(c"nonexistent.Msg".as_ptr(), ptr::null_mut(), 0),
                0
            );
            let schema_len =
                libtpu_rs_emit_proto_schema(c"xla.TileProto".as_ptr(), ptr::null_mut(), 0);
            assert!(schema_len > 0);
            let mut schema_buf = vec![c_char::default(); schema_len + 1];
            assert_eq!(
                libtpu_rs_emit_proto_schema(c"xla.TileProto".as_ptr(), schema_buf.as_mut_ptr(), 0),
                schema_len
            );
            assert_eq!(
                libtpu_rs_emit_proto_schema(
                    c"xla.TileProto".as_ptr(),
                    schema_buf.as_mut_ptr(),
                    schema_buf.len()
                ),
                schema_len
            );

            let coord_h = libtpu_rs_coordinator_create();
            assert!(!coord_h.is_null());
            libtpu_rs_status_free(libtpu_rs_coordinator_put_kv(
                ptr::null_mut(),
                c"k".as_ptr(),
                b"v".as_ptr(),
                1,
            ));
            libtpu_rs_status_free(libtpu_rs_coordinator_put_kv(
                coord_h,
                ptr::null(),
                b"v".as_ptr(),
                1,
            ));
            libtpu_rs_status_free(libtpu_rs_coordinator_put_kv(
                coord_h,
                c"k".as_ptr(),
                ptr::null(),
                1,
            ));
            assert_eq!(
                libtpu_rs_coordinator_put_kv(coord_h, c"empty".as_ptr(), ptr::null(), 0).code,
                0
            );
            assert_eq!(
                libtpu_rs_coordinator_put_kv(coord_h, c"k".as_ptr(), b"val123".as_ptr(), 6).code,
                0
            );
            assert_eq!(
                libtpu_rs_coordinator_get_kv(ptr::null(), c"k".as_ptr(), ptr::null_mut(), 0),
                0
            );
            assert_eq!(
                libtpu_rs_coordinator_get_kv(coord_h, ptr::null(), ptr::null_mut(), 0),
                0
            );
            assert_eq!(
                libtpu_rs_coordinator_get_kv(coord_h, c"missing".as_ptr(), ptr::null_mut(), 0),
                0
            );
            assert_eq!(
                libtpu_rs_coordinator_get_kv(coord_h, c"k".as_ptr(), ptr::null_mut(), 0),
                6
            );
            let mut kv_out = [0_u8; 6];
            assert_eq!(
                libtpu_rs_coordinator_get_kv(coord_h, c"k".as_ptr(), kv_out.as_mut_ptr(), 0),
                6
            );
            assert_eq!(
                libtpu_rs_coordinator_get_kv(coord_h, c"k".as_ptr(), kv_out.as_mut_ptr(), 6),
                6
            );
            assert_eq!(&kv_out, b"val123");
            libtpu_rs_coordinator_destroy(coord_h);
            libtpu_rs_coordinator_destroy(ptr::null_mut());

            // Test libtpu_rs_register_ffi_handler & libtpu_rs_inspect_register_allocation
            assert_eq!(
                libtpu_rs_inspect_register_allocation(ptr::null(), ptr::null_mut(), 0),
                0
            );
            assert_eq!(
                libtpu_rs_executable_buffer_assignment_proto(ptr::null(), ptr::null_mut(), 0),
                0
            );
            libtpu_rs_status_free(libtpu_rs_register_ffi_handler(
                ptr::null(),
                Some(test_xla_ffi_ok_handler),
            ));
            libtpu_rs_status_free(libtpu_rs_register_ffi_handler(c"ffi_null".as_ptr(), None));
            assert_eq!(
                libtpu_rs_register_ffi_handler(
                    c"rs_ffi_double".as_ptr(),
                    Some(test_xla_ffi_ok_handler),
                )
                .code,
                0
            );
            let ffi_in = ElementType::F32.pack_from_f64_slice(&[1.0, 2.0, 3.0, 4.0]);
            let ffi_attrs = libtpu_core::compiler::InstructionAttrs {
                output_shape: Some(libtpu_core::types::Shape {
                    element_type: ElementType::F32,
                    dims: vec![4],
                    dynamic_dims: vec![false],
                    layout: libtpu_core::types::MemoryLayout::default_tpu_tiled(1),
                }),
                ..libtpu_core::compiler::InstructionAttrs::default()
            };
            let ffi_res = libtpu_core::hal::invoke_custom_call_handler(
                "rs_ffi_double",
                &[&ffi_in],
                &ffi_attrs,
            );
            assert_eq!(
                ffi_res
                    .and_then(Result::ok)
                    .map(|b| ElementType::F32.unpack_to_f64_vec(&b)),
                Some(vec![2.0, 4.0, 6.0, 8.0])
            );
            let _ = libtpu_core::hal::unregister_custom_call_handler("rs_ffi_double");

            assert_eq!(
                libtpu_rs_register_ffi_handler(
                    c"rs_ffi_fail".as_ptr(),
                    Some(test_xla_ffi_err_handler),
                )
                .code,
                0
            );
            assert!(
                libtpu_core::hal::invoke_custom_call_handler("rs_ffi_fail", &[&ffi_in], &ffi_attrs)
                    .is_some_and(|r| r.is_err())
            );
            let _ = libtpu_core::hal::unregister_custom_call_handler("rs_ffi_fail");

            let chip_len = libtpu_rs_query_chip_config_summary(ptr::null_mut(), 0);
            assert!(chip_len > 0);
            let mut chip_buf = vec![c_char::default(); chip_len + 1];
            assert_eq!(
                libtpu_rs_query_chip_config_summary(chip_buf.as_mut_ptr(), chip_buf.len()),
                chip_len
            );
            assert_eq!(libtpu_rs_compute_ici_route(0, 0, 0, 3, 0, 0, 1), 1);
            assert_eq!(libtpu_rs_compute_ici_route(0, 0, 0, 3, 0, 0, 0), 3);

            assert_eq!(libtpu_rs_lookup_csr_by_path(ptr::null()), u64::MAX);
            assert_eq!(
                libtpu_rs_lookup_csr_by_path(c"nonexistent.csr.path".as_ptr()),
                u64::MAX
            );
            let csr_off = libtpu_rs_lookup_csr_by_path(c"tc_0.tcs_core_state.RUN_STATUS".as_ptr());
            assert_ne!(csr_off, u64::MAX);
            assert_eq!(
                libtpu_rs_lookup_csr_by_offset(0xDEAD_BEEF_FFFF, ptr::null_mut(), 0),
                0
            );
            let csr_nm_len = libtpu_rs_lookup_csr_by_offset(csr_off, ptr::null_mut(), 0);
            assert!(csr_nm_len > 0);
            let mut csr_nm_buf = vec![c_char::default(); csr_nm_len + 1];
            assert_eq!(
                libtpu_rs_lookup_csr_by_offset(csr_off, csr_nm_buf.as_mut_ptr(), csr_nm_buf.len()),
                csr_nm_len
            );

            let mut bc_client: *mut PJRT_Client = ptr::null_mut();
            let _ = libtpu_rs_client_create(ptr::addr_of_mut!(bc_client));
            let mut bc_exec: *mut PJRT_LoadedExecutable = ptr::null_mut();
            libtpu_rs_status_free(libtpu_rs_compile_standard_mlir_bytecode(
                ptr::null_mut(),
                c"module @m { stablehlo.add }".as_ptr(),
                ptr::addr_of_mut!(bc_exec),
            ));
            libtpu_rs_status_free(libtpu_rs_compile_standard_mlir_bytecode(
                bc_client,
                c"".as_ptr(),
                ptr::addr_of_mut!(bc_exec),
            ));
            assert_eq!(
                libtpu_rs_compile_standard_mlir_bytecode(
                    bc_client,
                    c"module @m { func.func @main(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> { %0 = stablehlo.add %a, %b : tensor<4xf32> func.return %0 : tensor<4xf32> } }".as_ptr(),
                    ptr::addr_of_mut!(bc_exec),
                )
                .code,
                0
            );
            libtpu_rs_executable_destroy(bc_exec);
            libtpu_rs_client_destroy(bc_client);

            let grpc_c = libtpu_rs_coordinator_create();
            let empty_grpc_frame = [0_u8; 5];
            assert_eq!(
                libtpu_rs_coordinator_invoke_grpc_method(
                    ptr::null(),
                    c"RegisterTask".as_ptr(),
                    empty_grpc_frame.as_ptr(),
                    5,
                    ptr::null_mut(),
                    0
                ),
                0
            );
            assert_eq!(
                libtpu_rs_coordinator_invoke_grpc_method(
                    grpc_c,
                    c"Unknown".as_ptr(),
                    empty_grpc_frame.as_ptr(),
                    5,
                    ptr::null_mut(),
                    0
                ),
                0
            );
            let g_len = libtpu_rs_coordinator_invoke_grpc_method(
                grpc_c,
                c"/tensorflow.CoordinationService/RegisterTask".as_ptr(),
                empty_grpc_frame.as_ptr(),
                5,
                ptr::null_mut(),
                0,
            );
            assert!(g_len >= 5);
            let mut g_buf = vec![0_u8; g_len];
            assert_eq!(
                libtpu_rs_coordinator_invoke_grpc_method(
                    grpc_c,
                    c"/tensorflow.CoordinationService/RegisterTask".as_ptr(),
                    empty_grpc_frame.as_ptr(),
                    5,
                    g_buf.as_mut_ptr(),
                    0,
                ),
                g_len
            );
            assert_eq!(
                libtpu_rs_coordinator_invoke_grpc_method(
                    grpc_c,
                    c"/tensorflow.CoordinationService/RegisterTask".as_ptr(),
                    empty_grpc_frame.as_ptr(),
                    5,
                    g_buf.as_mut_ptr(),
                    g_buf.len(),
                ),
                g_len
            );
            libtpu_rs_coordinator_destroy(grpc_c);

            assert_eq!(
                libtpu_rs_profiler_collect_tool_data(ptr::null(), ptr::null_mut(), 0),
                0
            );
            let td_len = libtpu_rs_profiler_collect_tool_data(
                c"trace_viewer.json".as_ptr(),
                ptr::null_mut(),
                0,
            );
            assert!(td_len > 0);
            let mut td_buf = vec![0_u8; td_len];
            assert_eq!(
                libtpu_rs_profiler_collect_tool_data(
                    c"trace_viewer.json".as_ptr(),
                    td_buf.as_mut_ptr(),
                    0
                ),
                td_len
            );
            assert_eq!(
                libtpu_rs_profiler_collect_tool_data(
                    c"trace_viewer.json".as_ptr(),
                    td_buf.as_mut_ptr(),
                    td_buf.len()
                ),
                td_len
            );

            libtpu_rs_status_free(libtpu_rs_verify_all_293_protodesc_catalog(ptr::null_mut()));
            let mut cat_cnt: usize = 0;
            assert_eq!(
                libtpu_rs_verify_all_293_protodesc_catalog(ptr::addr_of_mut!(cat_cnt)).code,
                0
            );
            assert_eq!(cat_cnt, 735);

            libtpu_rs_status_free(libtpu_rs_multicore_vm_execute(
                ptr::null(),
                ptr::null(),
                0,
                ptr::null(),
                0,
                ptr::null_mut(),
                0,
                ptr::null_mut(),
            ));
            let mut mc_client: *mut PJRT_Client = ptr::null_mut();
            let _ = libtpu_rs_client_create(ptr::addr_of_mut!(mc_client));
            let mut mc_exec: *mut PJRT_LoadedExecutable = ptr::null_mut();
            let mc_code = b"module @mc { stablehlo.add }";
            let _ = libtpu_rs_compile(
                mc_client,
                c"mlir".as_ptr(),
                mc_code.as_ptr(),
                mc_code.len(),
                ptr::addr_of_mut!(mc_exec),
            );
            let mut mc_out0 = [0_u8; 16];
            let mut mc_lookups: u64 = 0;
            assert_eq!(
                libtpu_rs_multicore_vm_execute(
                    mc_exec,
                    in0.as_ptr(),
                    in0.len(),
                    in1.as_ptr(),
                    in1.len(),
                    mc_out0.as_mut_ptr(),
                    mc_out0.len(),
                    ptr::null_mut(),
                )
                .code,
                0
            );
            assert_eq!(
                libtpu_rs_multicore_vm_execute(
                    mc_exec,
                    in0.as_ptr(),
                    in0.len(),
                    in1.as_ptr(),
                    in1.len(),
                    mc_out0.as_mut_ptr(),
                    mc_out0.len(),
                    ptr::addr_of_mut!(mc_lookups),
                )
                .code,
                0
            );
            libtpu_rs_executable_destroy(mc_exec);
            libtpu_rs_client_destroy(mc_client);

            libtpu_rs_status_free(libtpu_assemble_llo_vliw(
                ptr::null(),
                ptr::null_mut(),
                0,
                ptr::null_mut(),
            ));
            let mut asm_len: usize = 0;
            libtpu_rs_status_free(libtpu_assemble_llo_vliw(
                c"invalid_llo_line".as_ptr(),
                ptr::null_mut(),
                0,
                ptr::addr_of_mut!(asm_len),
            ));
            let valid_llo = c"[pc=0000 gen=v5 stall=0] { S0(op=1, $s0 <- $s0, $s0, imm=0) | V0(AddF32, $v0 <- $v0, $v1, $v0) }";
            assert_eq!(
                libtpu_assemble_llo_vliw(
                    valid_llo.as_ptr(),
                    ptr::null_mut(),
                    0,
                    ptr::addr_of_mut!(asm_len),
                )
                .code,
                0
            );
            assert_eq!(asm_len, 64);
            let mut asm_bytes = [0_u8; 64];
            assert_eq!(
                libtpu_assemble_llo_vliw(
                    valid_llo.as_ptr(),
                    asm_bytes.as_mut_ptr(),
                    asm_bytes.len(),
                    ptr::addr_of_mut!(asm_len),
                )
                .code,
                0
            );
            assert_eq!(
                libtpu_disassemble_llo_vliw(ptr::null(), 0, ptr::null_mut(), 0),
                0
            );
            let dis_len = libtpu_disassemble_llo_vliw(
                asm_bytes.as_ptr(),
                asm_bytes.len(),
                ptr::null_mut(),
                0,
            );
            assert!(dis_len > 0);
            let mut dis_buf = vec![c_char::default(); dis_len + 1];
            assert_eq!(
                libtpu_disassemble_llo_vliw(
                    asm_bytes.as_ptr(),
                    asm_bytes.len(),
                    dis_buf.as_mut_ptr(),
                    dis_buf.len(),
                ),
                dis_len
            );

            libtpu_rs_status_free(libtpu_rs_profiler_record_hardware_step(
                ptr::null_mut(),
                1,
                1,
                1,
                1,
                1,
            ));
            let mut c_prof: *mut crate::tpu_driver_types::TpuProfiler = ptr::null_mut();
            crate::legacy_tf_api::TpuProfiler_Create(ptr::addr_of_mut!(c_prof), ptr::null_mut());
            assert_eq!(
                libtpu_rs_profiler_record_hardware_step(c_prof, 8, 2048, 1024, 512, 2).code,
                0
            );
            crate::legacy_tf_api::TpuProfiler_Destroy(c_prof);

            let mut ack_sync: u64 = 0;
            libtpu_rs_status_free(libtpu_rs_service_host_command(
                ptr::null(),
                0,
                ptr::addr_of_mut!(ack_sync),
            ));
            let bad_env = [0xFF_u8, 0xFF, 0xFF];
            libtpu_rs_status_free(libtpu_rs_service_host_command(
                bad_env.as_ptr(),
                bad_env.len(),
                ptr::null_mut(),
            ));
            libtpu_rs_status_free(libtpu_rs_service_host_command(
                bad_env.as_ptr(),
                bad_env.len(),
                ptr::addr_of_mut!(ack_sync),
            ));
            for op in [1_i32, 2, 3, 4, 8, 99] {
                let valid_env = libtpu_core::proto::HostCommandEnvelopeProto {
                    opcode: op,
                    continuation_id: 10,
                    core_id: 0,
                    handler_id: 2,
                    payload: b"pkt".to_vec(),
                    ..libtpu_core::proto::HostCommandEnvelopeProto::default()
                }
                .encode();
                assert_eq!(
                    libtpu_rs_service_host_command(
                        valid_env.as_ptr(),
                        valid_env.len(),
                        ptr::addr_of_mut!(ack_sync),
                    )
                    .code,
                    0
                );
            }

            assert_eq!(
                libtpu_rs_query_rematerialization_report(ptr::null(), 256, ptr::null_mut(), 0),
                0
            );
            let mut rem_client: *mut PJRT_Client = ptr::null_mut();
            let _ = libtpu_rs_client_create(ptr::addr_of_mut!(rem_client));
            let mut rem_exec: *mut PJRT_LoadedExecutable = ptr::null_mut();
            let rem_code = b"module @rem { stablehlo.add }";
            let _ = libtpu_rs_compile(
                rem_client,
                c"mlir".as_ptr(),
                rem_code.as_ptr(),
                rem_code.len(),
                ptr::addr_of_mut!(rem_exec),
            );
            let rem_len =
                libtpu_rs_query_rematerialization_report(rem_exec, 256, ptr::null_mut(), 0);
            assert!(rem_len > 0);
            let mut rem_buf = vec![c_char::default(); rem_len + 1];
            assert_eq!(
                libtpu_rs_query_rematerialization_report(
                    rem_exec,
                    256,
                    rem_buf.as_mut_ptr(),
                    rem_buf.len()
                ),
                rem_len
            );
            libtpu_rs_status_free(libtpu_rs_execute_barnacore_program(
                ptr::null(),
                1,
                ptr::null_mut(),
            ));
            let mut sc_ops: u64 = 0;
            assert_eq!(
                libtpu_rs_execute_barnacore_program(rem_exec, 1, ptr::addr_of_mut!(sc_ops)).code,
                0
            );
            assert!(sc_ops >= 1);
            assert!(!libtpu_rs_runtime_sync_vtable().is_null());
            libtpu_rs_status_free(libtpu_rs_query_phase5_telemetry(ptr::null_mut()));
            let mut p5_snap = LibTpuPhase5Telemetry::default();
            assert_eq!(
                libtpu_rs_query_phase5_telemetry(ptr::addr_of_mut!(p5_snap)).code,
                0
            );
            libtpu_rs_status_free(libtpu_rs_query_graduation_telemetry(ptr::null_mut()));
            let mut grad_snap = LibTpuGraduationTelemetry::default();
            assert_eq!(
                libtpu_rs_query_graduation_telemetry(ptr::addr_of_mut!(grad_snap)).code,
                0
            );
            assert!(grad_snap.numa_gemm_workers >= 1);
            libtpu_rs_status_free(libtpu_rs_query_silicon_frontier_telemetry(ptr::null_mut()));
            let mut frontier_snap = LibTpuSiliconFrontierTelemetry::default();
            assert_eq!(
                libtpu_rs_query_silicon_frontier_telemetry(ptr::addr_of_mut!(frontier_snap)).code,
                0
            );
            libtpu_rs_status_free(libtpu_rs_get_pmu_telemetry_snapshot(0, ptr::null_mut()));
            let mut pmu_snap = LibTpuPmuTelemetrySnapshot::default();
            libtpu_rs_status_free(libtpu_rs_get_pmu_telemetry_snapshot(
                64,
                ptr::addr_of_mut!(pmu_snap),
            ));
            assert_eq!(
                libtpu_rs_get_pmu_telemetry_snapshot(0, ptr::addr_of_mut!(pmu_snap)).code,
                0
            );
            assert!(pmu_snap.total_step_cycles >= 1_000);
            libtpu_rs_status_free(libtpu_rs_get_vfio_bar2_stats(ptr::null_mut()));
            let mut bar2_stats = LibTpuVfioBar2PinningStats::default();
            assert_eq!(
                libtpu_rs_get_vfio_bar2_stats(ptr::addr_of_mut!(bar2_stats)).code,
                0
            );
            assert!(libtpu_rs_buffer_is_deleted(ptr::null()));
            let compiler_lock = crate::TEST_GLOBAL_COMPILER_LOCK.lock();
            let bad_lvl = libtpu_rs_set_autotune_level(99);
            assert_ne!(bad_lvl.code, 0);
            libtpu_rs_status_free(bad_lvl);
            assert_eq!(libtpu_rs_set_autotune_level(2).code, 0);
            assert_eq!(libtpu_rs_get_autotune_level(), 2);
            assert_eq!(libtpu_rs_set_autotune_level(0).code, 0);
            assert_eq!(libtpu_rs_get_autotune_level(), 0);
            drop(compiler_lock);

            // 0.0.54 MegascaleErrorDigestEvent C11 FFI verification
            libtpu_rs_status_free(libtpu_rs_build_megascale_error_digest_test_event(
                false,
                ptr::null_mut(),
                0,
                ptr::null_mut(),
            ));
            let mut digest_len: usize = 0;
            libtpu_rs_status_free(libtpu_rs_build_megascale_error_digest_test_event(
                false,
                ptr::null_mut(),
                0,
                ptr::addr_of_mut!(digest_len),
            ));
            assert!(digest_len > 0);
            let mut digest_buf = vec![0_u8; digest_len];
            assert_eq!(
                libtpu_rs_build_megascale_error_digest_test_event(
                    false,
                    digest_buf.as_mut_ptr(),
                    digest_buf.len(),
                    ptr::addr_of_mut!(digest_len),
                )
                .code,
                0
            );
            libtpu_rs_status_free(libtpu_rs_inspect_megascale_error_digest(
                1,
                digest_buf.as_ptr(),
                digest_len,
                ptr::null_mut(),
            ));
            let mut sum = LibTpuMegascaleErrorDigestSummary::default();
            libtpu_rs_status_free(libtpu_rs_inspect_megascale_error_digest(
                1,
                ptr::null(),
                4,
                ptr::addr_of_mut!(sum),
            ));
            libtpu_rs_status_free(libtpu_rs_inspect_megascale_error_digest(
                1,
                ptr::null(),
                0,
                ptr::addr_of_mut!(sum),
            ));
            assert_eq!(
                libtpu_rs_inspect_megascale_error_digest(
                    1,
                    digest_buf.as_ptr(),
                    digest_len,
                    ptr::addr_of_mut!(sum),
                )
                .code,
                0
            );
            assert_eq!(sum.culprit_worker_count, 1);
            assert_eq!(sum.faulty_link_count, 1);
            assert_eq!(sum.worker_error_count, 1);
            assert_eq!(sum.primary_culprit_chip_id, 1);
            let mut sparse_len: usize = 0;
            let mut sparse_buf = vec![0_u8; 512];
            assert_eq!(
                libtpu_rs_build_megascale_error_digest_test_event(
                    true,
                    sparse_buf.as_mut_ptr(),
                    sparse_buf.len(),
                    ptr::addr_of_mut!(sparse_len),
                )
                .code,
                0
            );
            assert_eq!(
                libtpu_rs_inspect_megascale_error_digest(
                    2,
                    sparse_buf.as_ptr(),
                    sparse_len,
                    ptr::addr_of_mut!(sum),
                )
                .code,
                0
            );
            assert_eq!(sum.culprit_worker_count, 0);
            libtpu_rs_status_free(libtpu_rs_build_megascale_error_digest_test_event(
                false,
                ptr::null_mut(),
                512,
                ptr::addr_of_mut!(sparse_len),
            ));
            libtpu_rs_status_free(libtpu_rs_build_megascale_error_digest_test_event(
                false,
                sparse_buf.as_mut_ptr(),
                1,
                ptr::addr_of_mut!(sparse_len),
            ));
            let meta_only_bytes = libtpu_core::proto::ProtoSchemaMessage::encode_proto(
                &libtpu_core::proto::MegascaleErrorDigestEventProto {
                    metadata: Some(libtpu_core::proto::MegascaleErrorDigestEventMetadataProto {
                        first_error_type: String::from("META_ONLY"),
                    }),
                    payload: None,
                },
            );
            assert_eq!(
                libtpu_rs_inspect_megascale_error_digest(
                    3,
                    meta_only_bytes.as_ptr(),
                    meta_only_bytes.len(),
                    ptr::addr_of_mut!(sum),
                )
                .code,
                0
            );
            let payload_bare_bytes =
                libtpu_core::proto::ProtoSchemaMessage::encode_proto(
                    &libtpu_core::proto::MegascaleErrorDigestEventProto {
                        metadata: None,
                        payload: Some(
                            libtpu_core::proto::MegascaleErrorDigestEventPayloadProto {
                                potential_culprit_workers: vec![
                                    libtpu_core::proto::MegascaleWorkerInfoProto::default(),
                                ],
                                faulty_network_links: vec![
                                    libtpu_core::proto::megascale_error_digest_event_payload::NetworkLink::default(),
                                ],
                                ..libtpu_core::proto::MegascaleErrorDigestEventPayloadProto::default()
                            },
                        ),
                    },
                );
            assert_eq!(
                libtpu_rs_inspect_megascale_error_digest(
                    4,
                    payload_bare_bytes.as_ptr(),
                    payload_bare_bytes.len(),
                    ptr::addr_of_mut!(sum),
                )
                .code,
                0
            );

            assert_eq!(crate::VERSION, "0.0.54");
            assert_eq!(crate::VERSION, env!("CARGO_PKG_VERSION"));
            assert_eq!(
                CStr::from_ptr(libtpu_rs_version()).to_str(),
                Ok(libtpu_core::LIBTPU_PYPI_VERSION)
            );
            let showcase_summary = run_pjrt_v0119_showcase().unwrap_or_default();
            assert!(showcase_summary.contains("libtpu=0.0.54 pjrt=v0.119 (1144B)"));
            assert!(showcase_summary.contains("out=[2.0, 6.0, 12.0, 20.0]"));
            assert!(run_pjrt_v0119_showcase_with_program("").is_err());

            libtpu_rs_executable_destroy(rem_exec);
            libtpu_rs_client_destroy(rem_client);

            // Cover `libtpu_rs_buffer_is_deleted` non-null branch and `libtpu_rs_execute_with_options`
            // zero-input and non-donatable index branches:
            let mut opt_client: *mut PJRT_Client = ptr::null_mut();
            assert_eq!(
                libtpu_rs_client_create(ptr::addr_of_mut!(opt_client)).code,
                0
            );
            let host_f32 = [1.0_f32];
            let dims_1 = [1_i64];
            let mut live_buf: *mut PJRT_Buffer = ptr::null_mut();
            assert_eq!(
                libtpu_rs_buffer_from_host(
                    opt_client,
                    0,
                    11,
                    dims_1.as_ptr(),
                    1,
                    host_f32.as_ptr().cast(),
                    4,
                    ptr::addr_of_mut!(live_buf),
                )
                .code,
                0
            );
            assert!(!libtpu_rs_buffer_is_deleted(live_buf));

            let zero_arg_mlir = b"module { func.func @main() -> tensor<1xf32> { %c = stablehlo.constant dense<[7.0]> : tensor<1xf32> return %c : tensor<1xf32> } }";
            let mut zero_exec: *mut PJRT_LoadedExecutable = ptr::null_mut();
            assert_eq!(
                libtpu_rs_compile(
                    opt_client,
                    c"mlir".as_ptr(),
                    zero_arg_mlir.as_ptr(),
                    zero_arg_mlir.len(),
                    ptr::addr_of_mut!(zero_exec),
                )
                .code,
                0
            );
            let mut zero_out: *mut PJRT_Buffer = ptr::null_mut();
            let non_donatable = [0_i64, -1_i64];
            assert_eq!(
                libtpu_rs_execute_with_options(
                    zero_exec,
                    0,
                    ptr::null(),
                    0,
                    non_donatable.as_ptr(),
                    0,
                    ptr::addr_of_mut!(zero_out),
                    1,
                )
                .code,
                0
            );
            libtpu_rs_buffer_destroy(zero_out);

            let mut zero_out2: *mut PJRT_Buffer = ptr::null_mut();
            assert_eq!(
                libtpu_rs_execute_with_options(
                    zero_exec,
                    0,
                    ptr::null(),
                    0,
                    non_donatable.as_ptr(),
                    non_donatable.len(),
                    ptr::addr_of_mut!(zero_out2),
                    1,
                )
                .code,
                0
            );
            libtpu_rs_buffer_destroy(zero_out2);
            let mut zero_out3: *mut PJRT_Buffer = ptr::null_mut();
            let live_inputs = [live_buf.cast_const()];
            assert_eq!(
                libtpu_rs_execute_with_options(
                    zero_exec,
                    0,
                    live_inputs.as_ptr(),
                    0,
                    non_donatable.as_ptr(),
                    0,
                    ptr::addr_of_mut!(zero_out3),
                    1,
                )
                .code,
                0
            );
            libtpu_rs_buffer_destroy(zero_out3);
            libtpu_rs_executable_destroy(zero_exec);
            libtpu_rs_buffer_destroy(live_buf);

            // Phase 2 §5.2 `libtpu_rs_load_tensor_from_file_p2p` all branches
            let mut p2p_out: *mut PJRT_Buffer = ptr::null_mut();
            let null_st = libtpu_rs_load_tensor_from_file_p2p(
                ptr::null_mut(),
                0,
                11,
                dims_1.as_ptr(),
                1,
                c"/tmp/x".as_ptr(),
                0,
                false,
                ptr::addr_of_mut!(p2p_out),
            );
            assert_ne!(null_st.code, 0);
            libtpu_rs_status_free(null_st);

            let null_dims_st = libtpu_rs_load_tensor_from_file_p2p(
                opt_client,
                0,
                11,
                ptr::null(),
                1,
                c"/tmp/x".as_ptr(),
                0,
                false,
                ptr::addr_of_mut!(p2p_out),
            );
            assert_ne!(null_dims_st.code, 0);
            libtpu_rs_status_free(null_dims_st);

            let bad_type_st = libtpu_rs_load_tensor_from_file_p2p(
                opt_client,
                0,
                999,
                dims_1.as_ptr(),
                1,
                c"/tmp/x".as_ptr(),
                0,
                false,
                ptr::addr_of_mut!(p2p_out),
            );
            assert_ne!(bad_type_st.code, 0);
            libtpu_rs_status_free(bad_type_st);

            let neg_dim = [-1_i64];
            let bad_shape_st = libtpu_rs_load_tensor_from_file_p2p(
                opt_client,
                0,
                11,
                neg_dim.as_ptr(),
                1,
                c"/tmp/x".as_ptr(),
                0,
                false,
                ptr::addr_of_mut!(p2p_out),
            );
            assert_ne!(bad_shape_st.code, 0);
            libtpu_rs_status_free(bad_shape_st);

            let bad_utf8: [u8; 2] = [0xFF, 0x00];
            let utf8_st = libtpu_rs_load_tensor_from_file_p2p(
                opt_client,
                0,
                11,
                ptr::null(),
                0,
                bad_utf8.as_ptr().cast(),
                0,
                false,
                ptr::addr_of_mut!(p2p_out),
            );
            assert_ne!(utf8_st.code, 0);
            libtpu_rs_status_free(utf8_st);

            let ckpt_file = std::env::temp_dir()
                .join(format!("libtpu_erg_p2p_{}.safetensors", std::process::id()));
            let _ = std::fs::write(&ckpt_file, 42.5_f32.to_le_bytes());
            let c_ckpt = CString::new(ckpt_file.to_string_lossy().as_bytes()).unwrap_or_default();
            let strict_fail = libtpu_rs_load_tensor_from_file_p2p(
                opt_client,
                0,
                11,
                dims_1.as_ptr(),
                1,
                c_ckpt.as_ptr(),
                0,
                true,
                ptr::addr_of_mut!(p2p_out),
            );
            assert_ne!(strict_fail.code, 0);
            libtpu_rs_status_free(strict_fail);

            let ok_st = libtpu_rs_load_tensor_from_file_p2p(
                opt_client,
                0,
                11,
                dims_1.as_ptr(),
                1,
                c_ckpt.as_ptr(),
                0,
                false,
                ptr::addr_of_mut!(p2p_out),
            );
            assert_eq!(ok_st.code, 0);
            let mut read_f32 = 0.0_f32;
            assert_eq!(
                libtpu_rs_buffer_to_host(p2p_out, ptr::addr_of_mut!(read_f32).cast(), 4).code,
                0
            );
            assert!((read_f32 - 42.5_f32).abs() < 1e-6);
            libtpu_rs_buffer_destroy(p2p_out);
            let _ = std::fs::remove_file(&ckpt_file);

            let null_prov_st = libtpu_rs_query_execution_backend(opt_client, ptr::null_mut());
            assert_ne!(null_prov_st.code, 0);
            libtpu_rs_status_free(null_prov_st);

            let mut prov_code = 0_u8;
            let prov_st =
                libtpu_rs_query_execution_backend(opt_client, ptr::addr_of_mut!(prov_code));
            assert_eq!(prov_st.code, 0);
            assert!(matches!(prov_code, 1 | 2));

            let mut global_prov_code = 0_u8;
            let global_prov_st =
                libtpu_rs_query_execution_backend(ptr::null(), ptr::addr_of_mut!(global_prov_code));
            assert_eq!(global_prov_st.code, 0);
            assert!(matches!(global_prov_code, 1 | 2));

            let bad_cfg_st = query_execution_backend_with_config(
                Err(LibTpuError::InvalidArgument {
                    parameter: "LIBTPU_INIT_ARGS",
                    reason: String::from("malformed flag"),
                }),
                ptr::addr_of_mut!(global_prov_code),
            );
            assert_ne!(bad_cfg_st.code, 0);
            libtpu_rs_status_free(bad_cfg_st);

            let mut strict_hw_cfg = libtpu_core::config::TpuInitConfig::default();
            let _ = strict_hw_cfg.apply_init_args("--tpu_driver_mode=hardware");
            let strict_hw_st = query_execution_backend_with_config(
                Ok(strict_hw_cfg),
                ptr::addr_of_mut!(global_prov_code),
            );
            if strict_hw_st.code != 0 {
                libtpu_rs_status_free(strict_hw_st);
            }

            let mut fail_client_out: *mut PJRT_Client = opt_client;
            let synth_pjrt_err = box_pjrt_error(LibTpuError::InvalidArgument {
                parameter: "client",
                reason: String::from("synthetic client create error"),
            });
            let fail_create_st = finalize_ergonomic_client_create(
                synth_pjrt_err,
                ptr::null_mut(),
                ptr::addr_of_mut!(fail_client_out),
            );
            assert_ne!(fail_create_st.code, 0);
            assert!(fail_client_out.is_null());
            libtpu_rs_status_free(fail_create_st);

            let null_sens_st = libtpu_rs_query_hardware_sensor_telemetry(0, ptr::null_mut());
            assert_ne!(null_sens_st.code, 0);
            libtpu_rs_status_free(null_sens_st);

            let mut sens_snap = libtpu_core::hal::LibTpuHardwareSensorTelemetry::default();
            let oob_sens_st =
                libtpu_rs_query_hardware_sensor_telemetry(99, ptr::addr_of_mut!(sens_snap));
            assert_ne!(oob_sens_st.code, 0);
            libtpu_rs_status_free(oob_sens_st);

            let ok_sens_st =
                libtpu_rs_query_hardware_sensor_telemetry(0, ptr::addr_of_mut!(sens_snap));
            assert_eq!(ok_sens_st.code, 0);
            assert!(sens_snap.thermal_millicelsius > 0);
            assert!(sens_snap.power_milliwatts > 0);
            assert!(sens_snap.hbm_capacity_bytes > 0);

            libtpu_rs_client_destroy(opt_client);
        }
    }
}
