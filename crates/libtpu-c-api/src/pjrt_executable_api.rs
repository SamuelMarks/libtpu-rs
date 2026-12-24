//! PJRT executable, loaded executable, and AOT compilation C API entrypoints.
//!
//! Exports `PJRT_Executable_*`, `PJRT_LoadedExecutable_*`, and `PJRT_Compile`.
#![allow(unused_imports)]

#[allow(clippy::wildcard_imports)]
use super::*;

/// Deleter freeing a heap-allocated `Vec<u8>` passed inside a [`crate::pjrt_types::PJRT_Chunk`] to a host `PJRT_SendCallback`.
///
/// # Arguments
///
/// * `_data` - Data pointer inside the `Vec<u8>`.
/// * `deleter_arg` - Raw `Box<Vec<u8>>` pointer.
///
/// # Safety
///
/// `deleter_arg` must be null or a pointer returned by `Box::into_raw(Box::new(Vec<u8>))`.
pub(super) unsafe extern "C" fn free_vec_chunk_deleter(
    _data: *mut std::ffi::c_void,
    deleter_arg: *mut std::ffi::c_void,
) {
    if !deleter_arg.is_null() {
        // SAFETY: Reclaiming `Box<Vec<u8>>` created immediately prior to `send_callback`.
        unsafe {
            drop(Box::from_raw(deleter_arg.cast::<Vec<u8>>()));
        }
    }
}

/// Callback error constructor passed to `PJRT_SendCallback` (`PJRT_CallbackError*`).
///
/// # Arguments
///
/// * `code` - PJRT error code discriminant.
/// * `message` - UTF-8 error message pointer.
/// * `message_size` - Byte length of `message`.
///
/// # Safety
///
/// `message` must be null or valid for `message_size` bytes.
pub(super) unsafe extern "C" fn pjrt_send_callback_error_ctor(
    code: i32,
    message: *const std::ffi::c_char,
    message_size: usize,
) -> *mut PJRT_Error {
    let msg = if message.is_null() || message_size == 0 {
        String::from("host send callback error")
    } else {
        // SAFETY: `message` is non-null and valid for `message_size` bytes.
        let sl = unsafe { std::slice::from_raw_parts(message.cast::<u8>(), message_size) };
        String::from_utf8_lossy(sl).into_owned()
    };
    let _ = code;
    crate::box_pjrt_error(LibTpuError::ExecutionFailed {
        device_id: 0,
        reason: msg,
    })
}

/// Invokes a host `PJRT_SendCallback` for `channel_id` on `dev_idx`.
///
/// # Arguments
///
/// * `opts` - Host [`crate::pjrt_types::PJRT_ExecuteOptions`] carrying callback arrays.
/// * `dev_idx` - Device slot index (`0..num_devices`).
/// * `channel_id` - Host transfer channel identifier.
/// * `bytes` - Device-to-host byte payload.
///
/// # Safety
///
/// `opts.send_callbacks` must point to valid `PJRT_SendCallbackInfo` rows when non-null.
pub(super) unsafe fn invoke_pjrt_host_send_callback(
    opts: &crate::pjrt_types::PJRT_ExecuteOptions,
    dev_idx: usize,
    channel_id: i64,
    bytes: &[u8],
) -> Result<(), LibTpuError> {
    if !opts.send_callbacks.is_null() && opts.num_send_ops > 0 {
        // SAFETY: `send_callbacks[dev_idx]` points to `opts.num_send_ops` `PJRT_SendCallbackInfo` entries.
        let dev_sends = unsafe {
            let row = *opts.send_callbacks.add(dev_idx);
            if row.is_null() {
                &[][..]
            } else {
                std::slice::from_raw_parts(row, opts.num_send_ops)
            }
        };
        if let Some(info) = dev_sends
            .iter()
            .find(|i| i.channel_id == channel_id)
            .or_else(|| dev_sends.first())
            && let Some(cb) = info.send_callback
        {
            let mut owned = Box::new(bytes.to_vec());
            let data_ptr = owned.as_mut_ptr().cast::<std::ffi::c_void>();
            let total_len = owned.len();
            let del_arg = Box::into_raw(owned).cast::<std::ffi::c_void>();
            let mut chunk = crate::pjrt_types::PJRT_Chunk {
                data: data_ptr,
                size: total_len,
                deleter: Some(free_vec_chunk_deleter),
                deleter_arg: del_arg,
            };
            // SAFETY: Invoking host `PJRT_SendCallback` with owned `PJRT_Chunk`.
            let err_ptr = unsafe {
                cb(
                    ptr::addr_of_mut!(chunk),
                    pjrt_send_callback_error_ctor,
                    total_len,
                    true,
                    info.user_arg,
                )
            };
            if !err_ptr.is_null() {
                // SAFETY: Reclaiming `PJRT_Error*` returned by `pjrt_send_callback_error_ctor`.
                let boxed_err = unsafe { Box::from_raw(err_ptr) };
                return Err(boxed_err.error);
            }
        }
    }
    Ok(())
}

/// Invokes a host `PJRT_RecvCallback` for `channel_id` on `dev_idx`.
///
/// # Arguments
///
/// * `opts` - Host [`crate::pjrt_types::PJRT_ExecuteOptions`] carrying callback arrays.
/// * `dev_idx` - Device slot index (`0..num_devices`).
/// * `channel_id` - Host transfer channel identifier.
///
/// # Safety
///
/// `opts.recv_callbacks` must point to valid `PJRT_RecvCallbackInfo` rows when non-null.
pub(super) unsafe fn invoke_pjrt_host_recv_callback(
    opts: &crate::pjrt_types::PJRT_ExecuteOptions,
    dev_idx: usize,
    channel_id: i64,
) -> Result<Vec<u8>, LibTpuError> {
    if !opts.recv_callbacks.is_null() && opts.num_recv_ops > 0 {
        // SAFETY: `recv_callbacks[dev_idx]` points to `opts.num_recv_ops` `PJRT_RecvCallbackInfo` entries.
        let dev_recvs = unsafe {
            let row = *opts.recv_callbacks.add(dev_idx);
            if row.is_null() {
                &[][..]
            } else {
                std::slice::from_raw_parts(row, opts.num_recv_ops)
            }
        };
        if let Some(info) = dev_recvs
            .iter()
            .find(|i| i.channel_id == channel_id)
            .or_else(|| dev_recvs.first())
            && let Some(cb) = info.recv_callback
        {
            let core_stream = libtpu_core::pjrt::PjrtCoreCopyToDeviceStream::new(1 << 30, 1);
            let shared = core_stream.shared_staged_bytes();
            let stream_ptr = Box::into_raw(Box::new(crate::pjrt_types::PJRT_CopyToDeviceStream {
                inner: core_stream,
            }));
            // SAFETY: Invoking host `PJRT_RecvCallback` which streams bytes via `AddChunk` and destroys `stream_ptr`.
            unsafe {
                cb(stream_ptr, info.user_arg);
            }
            let out_vec = shared.lock().clone();
            return Ok(out_vec);
        }
    }
    Ok(Vec::new())
}

/// Extracts stack-inline `non_donatable_input_indices` from an optional [`crate::pjrt_types::PJRT_ExecuteOptions`] pointer.
///
/// # Arguments
///
/// * `exec_options` - Optional `PJRT_ExecuteOptions*` pointer passed to `PJRT_LoadedExecutable_Execute`.
///
/// # Safety
///
/// When `exec_options` is non-null, its `struct_size` must accurately describe readable fields, and
/// `non_donatable_input_indices` (when non-null) must reference `num_non_donatable_input_indices` `i64` values.
pub(super) unsafe fn extract_non_donatable_indices(
    exec_options: *const crate::pjrt_types::PJRT_ExecuteOptions,
) -> smallvec::SmallVec<[usize; 8]> {
    let mut out = smallvec::SmallVec::new();
    // SAFETY: `exec_options` is null or a valid `PJRT_ExecuteOptions*`.
    let Some(opts) = (unsafe { exec_options.as_ref() }) else {
        return out;
    };
    let min_sz = std::mem::offset_of!(
        crate::pjrt_types::PJRT_ExecuteOptions,
        num_non_donatable_input_indices
    ) + size_of::<usize>();
    if opts.struct_size >= min_sz
        && !opts.non_donatable_input_indices.is_null()
        && opts.num_non_donatable_input_indices > 0
    {
        // SAFETY: `opts.non_donatable_input_indices` points to `opts.num_non_donatable_input_indices` `i64` elements.
        let raw_slice = unsafe {
            std::slice::from_raw_parts(
                opts.non_donatable_input_indices,
                opts.num_non_donatable_input_indices,
            )
        };
        for &raw_idx in raw_slice {
            if let Ok(idx) = usize::try_from(raw_idx) {
                out.push(idx);
            }
        }
    }
    out
}

/// Stack-marshaled FFI output buffer pointer slot used on the multi-output `SmallVec` fast path.
pub type PjrtOutputSlot = *mut PJRT_Buffer;

/// Executes a loaded program on a single device slot, writing output buffers and completion event.
///
/// # Arguments
///
/// * `loaded_ref` - Core loaded executable.
/// * `dev_idx` - Device slot index (`0..num_devices`).
/// * `dev_id` - Target [`libtpu_core::types::DeviceId`].
/// * `dev_ptr` - Target `PJRT_Device*`.
/// * `num_args` - Number of input buffers.
/// * `dev_args_ptr` - Pointer to input `PJRT_Buffer*` array.
/// * `dev_outs_ptr` - Pointer to output `PJRT_Buffer*` array.
/// * `complete_ev_out` - Optional output `PJRT_Event*` pointer.
/// * `exec_options` - Optional `PJRT_ExecuteOptions*` carrying host `send_callbacks`/`recv_callbacks` and `non_donatable_input_indices`.
///
/// # Safety
///
/// `dev_ptr`, `dev_args_ptr`, `dev_outs_ptr`, `complete_ev_out`, and `exec_options` (when non-null) must be valid pointers.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn execute_single_device_slot(
    loaded_ref: &libtpu_core::pjrt::PjrtCoreLoadedExecutable,
    dev_idx: usize,
    dev_id: libtpu_core::types::DeviceId,
    dev_ptr: *mut PJRT_Device,
    num_args: usize,
    dev_args_ptr: *const *const PJRT_Buffer,
    dev_outs_ptr: *mut *mut PJRT_Buffer,
    complete_ev_out: *mut *mut crate::pjrt_types::PJRT_Event,
    exec_options: *const crate::pjrt_types::PJRT_ExecuteOptions,
) -> Result<(), LibTpuError> {
    // SAFETY: `dev_ptr` is a valid `PJRT_Device*` owned by the client.
    let mem_ptr = unsafe { (*dev_ptr).default_memory_ptr };
    let arg_slice: &[*const PJRT_Buffer] = if num_args == 0 {
        &[]
    } else {
        // SAFETY: `dev_args_ptr` is non-null and points to `num_args` input buffer pointers.
        unsafe { std::slice::from_raw_parts(dev_args_ptr, num_args) }
    };
    let mut core_inputs: smallvec::SmallVec<[&libtpu_core::pjrt::PjrtCoreBuffer; 16]> =
        smallvec::SmallVec::with_capacity(arg_slice.len());
    for &b_ptr in arg_slice {
        if b_ptr.is_null() {
            return Err(LibTpuError::NullPointer {
                parameter: "argument_buffer",
            });
        }
        // SAFETY: `b_ptr` was checked non-null and is a valid `PJRT_Buffer*`.
        core_inputs.push(unsafe { &(*b_ptr).inner });
    }
    let mem_space = libtpu_core::types::MemorySpaceId(i32::try_from(dev_id.0 * 3).unwrap_or(0));
    // SAFETY: `exec_options` is null or a valid `PJRT_ExecuteOptions*`.
    let non_donatable = unsafe { extract_non_donatable_indices(exec_options) };
    // SAFETY: `exec_options` is null or a valid `PJRT_ExecuteOptions*`.
    let opts_opt = unsafe { exec_options.as_ref() };
    let has_host_cb = opts_opt.is_some_and(|o| o.num_send_ops > 0 || o.num_recv_ops > 0);
    let outs: libtpu_core::pjrt::PjrtCoreOutputVec = if let Some(opts) =
        opts_opt.filter(|_| has_host_cb)
    {
        loaded_ref
            .execute_on_device_with_host_io_and_options(
                dev_id,
                mem_space,
                &core_inputs,
                &non_donatable,
                // SAFETY: `opts` was validated as a live `PJRT_ExecuteOptions` reference.
                |channel_id, bytes| unsafe {
                    invoke_pjrt_host_send_callback(opts, dev_idx, channel_id, bytes)
                },
                // SAFETY: `opts` was validated as a live `PJRT_ExecuteOptions` reference.
                |channel_id| unsafe { invoke_pjrt_host_recv_callback(opts, dev_idx, channel_id) },
            )?
            .into()
    } else {
        loaded_ref.execute_on_device_fast_slots(dev_id, mem_space, &core_inputs, &non_donatable)?
    };
    let mut staged_out_handles: smallvec::SmallVec<[PjrtOutputSlot; 16]> =
        smallvec::SmallVec::with_capacity(outs.len());
    for out_buf in outs {
        staged_out_handles.push(crate::pjrt_helpers::alloc_pooled_pjrt_buffer(
            PJRT_Buffer::new(out_buf, dev_ptr, mem_ptr),
        ));
    }
    for (idx, out_handle) in staged_out_handles.into_iter().enumerate() {
        // SAFETY: Writing output buffer handle at `idx`.
        unsafe {
            *dev_outs_ptr.add(idx) = out_handle;
        }
    }
    if !complete_ev_out.is_null() {
        let ev = crate::pjrt_helpers::box_ready_event();
        // SAFETY: `complete_ev_out` points to a valid `PJRT_Event*` slot.
        unsafe {
            *complete_ev_out = ev;
        }
    }
    Ok(())
}

/// Executes a lock-step SPMD program simultaneously across all `n_devs` addressable devices using stack-inline [`smallvec::SmallVec`] marshaling and pooled FFI
///
/// output/event handles.
///
/// # Arguments
///
/// * `loaded` - Loaded C-ABI executable handle.
/// * `args` - Validated [`crate::pjrt_types::PJRT_LoadedExecutable_Execute_Args`] structure.
/// * `n_devs` - Number of participating devices.
/// * `num_args` - Number of per-device input buffers.
///
/// # Safety
///
/// `args.argument_lists`, `args.output_lists`, and `args.device_complete_events` (when non-null) must be valid for `n_devs` devices.
pub(super) unsafe fn execute_multi_device_spmd(
    loaded: &crate::pjrt_types::PJRT_LoadedExecutable,
    args: &mut crate::pjrt_types::PJRT_LoadedExecutable_Execute_Args,
    n_devs: usize,
    num_args: usize,
) -> Result<(), LibTpuError> {
    let mut per_dev_vecs: smallvec::SmallVec<
        [smallvec::SmallVec<[&libtpu_core::pjrt::PjrtCoreBuffer; 16]>; 8],
    > = smallvec::SmallVec::with_capacity(n_devs);
    for dev_idx in 0..n_devs {
        let arg_slice: &[*const PJRT_Buffer] = if num_args == 0 {
            &[]
        } else {
            // SAFETY: `args.argument_lists` has `n_devs` rows of `num_args` buffer pointers.
            let row_ptr = unsafe { *args.argument_lists.add(dev_idx) };
            if row_ptr.is_null() {
                &[]
            } else {
                // SAFETY: `row_ptr` is non-null and points to `num_args` valid `PJRT_Buffer*` handles.
                unsafe { std::slice::from_raw_parts(row_ptr, num_args) }
            }
        };
        let mut dev_in: smallvec::SmallVec<[&libtpu_core::pjrt::PjrtCoreBuffer; 16]> =
            smallvec::SmallVec::with_capacity(num_args);
        for &b_ptr in arg_slice {
            if b_ptr.is_null() {
                return Err(LibTpuError::NullPointer {
                    parameter: "argument_buffer",
                });
            }
            // SAFETY: `b_ptr` was checked non-null and is a valid `PJRT_Buffer*`.
            dev_in.push(unsafe { &(*b_ptr).inner });
        }
        per_dev_vecs.push(dev_in);
    }
    let per_dev_slices: smallvec::SmallVec<[&[&libtpu_core::pjrt::PjrtCoreBuffer]; 8]> =
        per_dev_vecs
            .iter()
            .map(smallvec::SmallVec::as_slice)
            .collect();
    // SAFETY: `args.options` is null or a valid `PJRT_ExecuteOptions*`.
    let non_donatable = unsafe { extract_non_donatable_indices(args.options) };
    let all_outs = loaded.inner.execute_all_devices_with_options(
        libtpu_core::types::MemorySpaceId(0),
        &per_dev_slices,
        &non_donatable,
    )?;
    for (dev_idx, ((dev_outs, &dev_ptr), &mem_ptr)) in all_outs
        .into_iter()
        .zip(&loaded.device_ptrs)
        .zip(&loaded.default_memory_ptrs)
        .enumerate()
    {
        // SAFETY: `args.output_lists` has `n_devs` rows.
        let dev_outs_ptr = unsafe { *args.output_lists.add(dev_idx) };
        let mut staged_out_handles: smallvec::SmallVec<[PjrtOutputSlot; 16]> =
            smallvec::SmallVec::with_capacity(dev_outs.len());
        for out_buf in dev_outs {
            staged_out_handles.push(crate::pjrt_helpers::alloc_pooled_pjrt_buffer(
                PJRT_Buffer::new(out_buf, dev_ptr, mem_ptr),
            ));
        }
        for (o_idx, out_handle) in staged_out_handles.into_iter().enumerate() {
            // SAFETY: Writing output buffer handle at `o_idx`.
            unsafe {
                *dev_outs_ptr.add(o_idx) = out_handle;
            }
        }
        if !args.device_complete_events.is_null() {
            let ev = crate::pjrt_helpers::box_ready_event();
            // SAFETY: Writing completion event for `dev_idx`.
            unsafe {
                *args.device_complete_events.add(dev_idx) = ev;
            }
        }
    }
    Ok(())
}

/// Strongly-typed handler for [`PJRT_LoadedExecutable_Execute`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_LoadedExecutable_Execute_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_LoadedExecutable_Execute_Args`].
#[allow(clippy::too_many_lines)]
pub(super) unsafe fn handle_loaded_executable_execute(
    args: &mut crate::pjrt_types::PJRT_LoadedExecutable_Execute_Args,
) -> Result<(), LibTpuError> {
    if !any_null(&[args.executable as usize, args.output_lists as usize]) {
        // SAFETY: `args.executable` is a valid `PJRT_LoadedExecutable*`.
        let loaded = unsafe { &*args.executable };
        let loaded_ref = &loaded.inner;
        let num_args = if args.num_args > 0 {
            args.num_args
        } else {
            loaded_ref.executable.program.parameter_shapes.len()
        };
        if num_args > 0 && args.argument_lists.is_null() {
            return Ok(());
        }
        if !args.execute_device.is_null() {
            let dev_ptr = args.execute_device;
            // SAFETY: `args.execute_device` is a valid `PJRT_Device*`.
            let dev_id = unsafe { (*dev_ptr).inner.description.spec.device_id };
            let dev_args_ptr = if num_args == 0 {
                ptr::null()
            } else {
                // SAFETY: `args.argument_lists` points to device 0's input buffer pointer array.
                unsafe { *args.argument_lists }
            };
            // SAFETY: `args.output_lists` points to device 0's output buffer pointer array.
            let dev_outs_ptr = unsafe { *args.output_lists };
            // SAFETY: Pointers validated above.
            return unsafe {
                execute_single_device_slot(
                    loaded_ref,
                    0,
                    dev_id,
                    dev_ptr,
                    num_args,
                    dev_args_ptr,
                    dev_outs_ptr,
                    args.device_complete_events,
                    args.options,
                )
            };
        }
        if args.num_devices > loaded_ref.addressable_devices.len() {
            return Err(LibTpuError::DeviceNotFound {
                device_id: u32::try_from(args.num_devices).unwrap_or(99),
            });
        }
        let n_devs = args.num_devices.max(1);
        if n_devs == 1 {
            let dev_id = loaded_ref
                .addressable_devices
                .first()
                .copied()
                .unwrap_or(libtpu_core::types::DeviceId(0));
            let dev_ptr = loaded
                .device_ptrs
                .first()
                .copied()
                .unwrap_or(ptr::null_mut());
            let dev_args_ptr = if num_args == 0 {
                ptr::null()
            } else {
                // SAFETY: `args.argument_lists` points to device 0's input buffer pointer array.
                unsafe { *args.argument_lists }
            };
            // SAFETY: `args.output_lists` points to device 0's output buffer pointer array.
            let dev_outs_ptr = unsafe { *args.output_lists };
            // SAFETY: Pointers validated above for single-device fast path.
            return unsafe {
                execute_single_device_slot(
                    loaded_ref,
                    0,
                    dev_id,
                    dev_ptr,
                    num_args,
                    dev_args_ptr,
                    dev_outs_ptr,
                    args.device_complete_events,
                    args.options,
                )
            };
        }
        if n_devs == loaded_ref.addressable_devices.len() {
            // SAFETY: Pointers validated for `n_devs` devices above.
            return unsafe { execute_multi_device_spmd(loaded, args, n_devs, num_args) };
        }
        for (dev_idx, (&dev_id, &dev_ptr)) in loaded_ref
            .addressable_devices
            .iter()
            .zip(&loaded.device_ptrs)
            .take(n_devs)
            .enumerate()
        {
            let dev_args_ptr = if num_args == 0 {
                ptr::null()
            } else {
                // SAFETY: `args.argument_lists` points to `dev_idx`'s input buffer pointer array.
                unsafe { *args.argument_lists.add(dev_idx) }
            };
            // SAFETY: `args.output_lists` points to `dev_idx`'s output buffer pointer array.
            let dev_outs_ptr = unsafe { *args.output_lists.add(dev_idx) };
            let ev_slot = if args.device_complete_events.is_null() {
                ptr::null_mut()
            } else {
                // SAFETY: `device_complete_events` has space for `num_devices` event pointers.
                unsafe { args.device_complete_events.add(dev_idx) }
            };
            // SAFETY: Pointers validated above.
            unsafe {
                execute_single_device_slot(
                    loaded_ref,
                    dev_idx,
                    dev_id,
                    dev_ptr,
                    num_args,
                    dev_args_ptr,
                    dev_outs_ptr,
                    ev_slot,
                    args.options,
                )?;
            }
        }
    }
    Ok(())
}

/// Executes a `PJRT_LoadedExecutable` across devices (`PJRT_LoadedExecutable_Execute`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_LoadedExecutable_Execute_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_LoadedExecutable_Execute_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_LoadedExecutable_Execute(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_LoadedExecutable_Execute_Args>(
            raw_args,
            handle_loaded_executable_execute,
        )
    }
}

/// Strongly-typed handler for [`PJRT_LoadedExecutable_Destroy`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_LoadedExecutable_Destroy_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_LoadedExecutable_Destroy_Args`].
pub(super) unsafe fn handle_loaded_executable_destroy(
    args: &mut crate::pjrt_types::PJRT_LoadedExecutable_Destroy_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `args.executable` is a heap-allocated `PJRT_LoadedExecutable*` or null.
    unsafe {
        libtpu_rs_executable_destroy(args.executable);
    }
    Ok(())
}

/// Destroys a `PJRT_LoadedExecutable` (`PJRT_LoadedExecutable_Destroy`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_LoadedExecutable_Destroy_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_LoadedExecutable_Destroy_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_LoadedExecutable_Destroy(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_LoadedExecutable_Destroy_Args>(
            raw_args,
            handle_loaded_executable_destroy,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_Executable_Destroy_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Executable_Destroy_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Executable_Destroy_Args`].
pub(super) unsafe fn handle_executable_destroy(
    args: &mut crate::pjrt_types::PJRT_Executable_Destroy_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `executable` is null or a valid `PJRT_Executable*`.
    if let Some(exec_ref) = unsafe { args.executable.as_ref() } {
        if !exec_ref
            .owned_by_loaded
            .load(std::sync::atomic::Ordering::Acquire)
        {
            // SAFETY: Standalone `PJRT_Executable` was allocated via `Box::into_raw`.
            unsafe {
                drop(Box::from_raw(args.executable));
            }
        }
    }
    Ok(())
}

/// Destroys a `PJRT_Executable` (`PJRT_Executable_Destroy`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Executable_Destroy_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Executable_Destroy_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Executable_Destroy(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Executable_Destroy_Args>(
            raw_args,
            handle_executable_destroy,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_Executable_Name_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Executable_Name_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Executable_Name_Args`].
pub(super) unsafe fn handle_executable_name(
    args: &mut crate::pjrt_types::PJRT_Executable_Name_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `executable` is null or a valid `PJRT_Executable*`.
    let exec_opt = unsafe { args.executable.as_ref() };
    let (ptr, len) = exec_opt.map_or((c"tpu_executable".as_ptr(), 14), |e| {
        (
            e.inner.program.name.as_ptr().cast::<c_char>(),
            e.inner.program.name.len(),
        )
    });
    args.executable_name = ptr;
    args.executable_name_size = len;
    Ok(())
}

/// Queries the module name of a `PJRT_Executable` (`PJRT_Executable_Name`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Executable_Name_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Executable_Name_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Executable_Name(raw_args: *mut std::ffi::c_void) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Executable_Name_Args>(
            raw_args,
            handle_executable_name,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_Executable_NumReplicas_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Executable_NumReplicas_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Executable_NumReplicas_Args`].
pub(super) unsafe fn handle_executable_num_replicas(
    args: &mut crate::pjrt_types::PJRT_Executable_NumReplicas_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `executable` is null or a valid `PJRT_Executable*`.
    let exec_opt = unsafe { args.executable.as_ref() };
    args.num_replicas = exec_opt.map_or(1, |e| e.inner.program.num_replicas);
    Ok(())
}

/// Queries the replica count of a `PJRT_Executable` (`PJRT_Executable_NumReplicas`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Executable_NumReplicas_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Executable_NumReplicas_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Executable_NumReplicas(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Executable_NumReplicas_Args>(
            raw_args,
            handle_executable_num_replicas,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_Executable_NumPartitions_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Executable_NumPartitions_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Executable_NumPartitions_Args`].
pub(super) unsafe fn handle_executable_num_partitions(
    args: &mut crate::pjrt_types::PJRT_Executable_NumPartitions_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `executable` is null or a valid `PJRT_Executable*`.
    let exec_opt = unsafe { args.executable.as_ref() };
    args.num_partitions = exec_opt.map_or(1, |e| e.inner.program.num_partitions);
    Ok(())
}

/// Queries the partition count of a `PJRT_Executable` (`PJRT_Executable_NumPartitions`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Executable_NumPartitions_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Executable_NumPartitions_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Executable_NumPartitions(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Executable_NumPartitions_Args>(
            raw_args,
            handle_executable_num_partitions,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_Executable_NumOutputs_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Executable_NumOutputs_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Executable_NumOutputs_Args`].
pub(super) unsafe fn handle_executable_num_outputs(
    args: &mut crate::pjrt_types::PJRT_Executable_NumOutputs_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `executable` is null or a valid `PJRT_Executable*`.
    args.num_outputs = unsafe { args.executable.as_ref() }
        .map_or(1, |e| e.inner.program.output_shapes.len().max(1));
    Ok(())
}

/// Queries the number of outputs of a `PJRT_Executable` (`PJRT_Executable_NumOutputs`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Executable_NumOutputs_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Executable_NumOutputs_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Executable_NumOutputs(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Executable_NumOutputs_Args>(
            raw_args,
            handle_executable_num_outputs,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_Executable_SizeOfGeneratedCodeInBytes_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Executable_SizeOfGeneratedCodeInBytes_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Executable_SizeOfGeneratedCodeInBytes_Args`].
pub(super) unsafe fn handle_executable_size_of_generated_code(
    args: &mut crate::pjrt_types::PJRT_Executable_SizeOfGeneratedCodeInBytes_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `executable` is null or a valid `PJRT_Executable*`.
    args.size_in_bytes = unsafe { args.executable.as_ref() }.map_or(256, |e| {
        e.inner.program.memory_stats.generated_code_size_in_bytes
    });
    Ok(())
}

/// Queries the generated machine code byte size (`PJRT_Executable_SizeOfGeneratedCodeInBytes`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Executable_SizeOfGeneratedCodeInBytes_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Executable_SizeOfGeneratedCodeInBytes_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Executable_SizeOfGeneratedCodeInBytes(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Executable_SizeOfGeneratedCodeInBytes_Args>(
            raw_args,
            handle_executable_size_of_generated_code,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_Executable_GetCostAnalysis_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Executable_GetCostAnalysis_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Executable_GetCostAnalysis_Args`].
pub(super) unsafe fn handle_executable_get_cost_analysis(
    args: &mut crate::pjrt_types::PJRT_Executable_GetCostAnalysis_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `executable` is null or a valid `PJRT_Executable*`.
    let (ptr, len) = unsafe { args.executable.as_ref() }.map_or(
        (
            GLOBAL_PLUGIN_ATTRIBUTES.as_ptr(),
            GLOBAL_PLUGIN_ATTRIBUTES.len(),
        ),
        |e| (e.cost_properties.as_ptr(), e.cost_properties.len()),
    );
    args.properties = ptr;
    args.num_properties = len;
    Ok(())
}

/// Queries static cost analysis metrics (`PJRT_Executable_GetCostAnalysis`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Executable_GetCostAnalysis_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Executable_GetCostAnalysis_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Executable_GetCostAnalysis(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Executable_GetCostAnalysis_Args>(
            raw_args,
            handle_executable_get_cost_analysis,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_Executable_OutputMemoryKinds_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Executable_OutputMemoryKinds_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Executable_OutputMemoryKinds_Args`].
pub(super) unsafe fn handle_executable_output_memory_kinds(
    args: &mut crate::pjrt_types::PJRT_Executable_OutputMemoryKinds_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `executable` is null or a valid `PJRT_Executable*`.
    let (num, ptrs, sizes) = unsafe { args.executable.as_ref() }.map_or(
        (
            1,
            DEFAULT_MEMORY_KIND_PTRS.0.as_ptr(),
            DEFAULT_MEMORY_KIND_SIZES.as_ptr(),
        ),
        |e| {
            (
                e.output_memory_kind_ptrs.len(),
                e.output_memory_kind_ptrs.as_ptr(),
                e.output_memory_kind_sizes.as_ptr(),
            )
        },
    );
    args.num_outputs = num;
    args.memory_kinds = ptrs;
    args.memory_kind_sizes = sizes;
    Ok(())
}

/// Queries output memory kinds of a `PJRT_Executable` (`PJRT_Executable_OutputMemoryKinds`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Executable_OutputMemoryKinds_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Executable_OutputMemoryKinds_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Executable_OutputMemoryKinds(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Executable_OutputMemoryKinds_Args>(
            raw_args,
            handle_executable_output_memory_kinds,
        )
    }
}

/// `PJRT_Executable_*` HLO proto export, serialization, `PJRT_Compile`, and memory stats.
///
mod executable_queries_serialize;
pub use self::executable_queries_serialize::*;

/// Unit tests for `PJRT_Executable_*`, `PJRT_LoadedExecutable_*`, and `PJRT_Compile`.
///
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
