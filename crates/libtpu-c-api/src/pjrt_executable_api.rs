//! PJRT executable, loaded executable, and AOT compilation C API entrypoints.
//!
//! Exports `PJRT_Executable_*`, `PJRT_LoadedExecutable_*`, and `PJRT_Compile`.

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
unsafe extern "C" fn free_vec_chunk_deleter(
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
unsafe extern "C" fn pjrt_send_callback_error_ctor(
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
unsafe fn invoke_pjrt_host_send_callback(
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
unsafe fn invoke_pjrt_host_recv_callback(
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
unsafe fn extract_non_donatable_indices(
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
unsafe fn execute_single_device_slot(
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

/// Executes a lock-step SPMD program simultaneously across all `n_devs` addressable devices
/// using stack-inline [`smallvec::SmallVec`] marshaling and pooled FFI output/event handles.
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
unsafe fn execute_multi_device_spmd(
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
    for (dev_idx, (dev_outs, &dev_ptr)) in all_outs.into_iter().zip(&loaded.device_ptrs).enumerate()
    {
        // SAFETY: `dev_ptr` is owned by the client.
        let mem_ptr = unsafe { (*dev_ptr).default_memory_ptr };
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
unsafe fn handle_loaded_executable_execute(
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
unsafe fn handle_loaded_executable_destroy(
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
unsafe fn handle_executable_destroy(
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
unsafe fn handle_executable_name(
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
unsafe fn handle_executable_num_replicas(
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
unsafe fn handle_executable_num_partitions(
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
unsafe fn handle_executable_num_outputs(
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
unsafe fn handle_executable_size_of_generated_code(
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
unsafe fn handle_executable_get_cost_analysis(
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
unsafe fn handle_executable_output_memory_kinds(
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

/// Converts a [`libtpu_core::types::Shape`] into an `OpenXLA` [`libtpu_core::proto::ShapeProto`] with default minor-to-major layout.
///
/// # Arguments
///
/// * `sh` - Core tensor [`libtpu_core::types::Shape`].
#[allow(clippy::indexing_slicing)]
fn core_shape_to_xla_proto(sh: &libtpu_core::types::Shape) -> libtpu_core::proto::ShapeProto {
    let rank = sh.dims.len();
    let (minor_to_major, tiles) = match &sh.layout {
        libtpu_core::types::MemoryLayout::Tiled {
            minor_to_major: m2m,
            tile_dims,
            tile_dim_sizes,
        } => {
            let order = if m2m.len() == rank {
                m2m.clone()
            } else {
                (0..rank)
                    .rev()
                    .map(|d| i64::try_from(d).unwrap_or(0))
                    .collect()
            };
            let ts = if tile_dims.is_empty() || rank == 0 {
                Vec::new()
            } else if tile_dim_sizes.len() >= 2 {
                let mut groups = Vec::with_capacity(tile_dim_sizes.len());
                let mut offset = 0_usize;
                for &sz in tile_dim_sizes {
                    let end = (offset + sz).min(tile_dims.len());
                    groups.push(libtpu_core::proto::TileProto {
                        dimensions: tile_dims[offset..end].to_vec(),
                    });
                    offset = end;
                }
                groups
            } else {
                vec![libtpu_core::proto::TileProto {
                    dimensions: tile_dims.clone(),
                }]
            };
            (order, ts)
        }
        libtpu_core::types::MemoryLayout::Strides { .. } => (
            (0..rank)
                .rev()
                .map(|d| i64::try_from(d).unwrap_or(0))
                .collect(),
            Vec::new(),
        ),
    };
    let is_non_array = matches!(
        sh.element_type,
        libtpu_core::types::ElementType::Tuple
            | libtpu_core::types::ElementType::Token
            | libtpu_core::types::ElementType::Invalid
    );
    let layout = if is_non_array {
        None
    } else {
        Some(Box::new(libtpu_core::proto::LayoutProto {
            minor_to_major,
            tiles,
            ..libtpu_core::proto::LayoutProto::default()
        }))
    };
    libtpu_core::proto::ShapeProto {
        element_type: sh.element_type.to_xla_primitive_type(),
        dimensions: sh.dims.clone(),
        is_dynamic_dimension: vec![false; rank],
        layout,
        ..libtpu_core::proto::ShapeProto::default()
    }
}

/// Builds `parameter` HLO instructions, parameter `ShapeProto`s, names, and operand IDs.
///
/// # Arguments
///
/// * `param_shapes` - Slice of parameter [`libtpu_core::types::Shape`]s.
/// * `param_shardings` - Optional per-parameter `OpShardingProto` entries.
fn build_hlo_parameter_instructions(
    param_shapes: &[libtpu_core::types::Shape],
    param_shardings: &[libtpu_core::proto::OpShardingProto],
) -> (
    Vec<libtpu_core::proto::HloInstructionProto>,
    Vec<libtpu_core::proto::ShapeProto>,
    Vec<String>,
    Vec<i64>,
) {
    let mut insts = Vec::with_capacity(param_shapes.len() + 2);
    let mut param_protos = Vec::with_capacity(param_shapes.len());
    let mut param_names = Vec::with_capacity(param_shapes.len());
    let mut operand_ids = Vec::with_capacity(param_shapes.len());
    for (idx, psh) in param_shapes.iter().enumerate() {
        let id = i64::try_from(idx + 1).unwrap_or(1);
        let sp = core_shape_to_xla_proto(psh);
        let pname = format!("Arg_{idx}");
        param_protos.push(sp.clone());
        param_names.push(pname.clone());
        operand_ids.push(id);
        insts.push(libtpu_core::proto::HloInstructionProto {
            name: pname,
            opcode: String::from("parameter"),
            shape: Some(sp),
            id,
            parameter_number: i64::try_from(idx).unwrap_or(0),
            sharding: param_shardings.get(idx).cloned(),
            ..libtpu_core::proto::HloInstructionProto::default()
        });
    }
    (insts, param_protos, param_names, operand_ids)
}

/// Selects global vs local parameter and output shape slices for `HloModuleProto` generation.
///
/// # Arguments
///
/// * `p_opt` - Optional [`libtpu_core::compiler::CompiledProgram`] reference.
/// * `fb_params` - Fallback parameter shapes.
/// * `fb_outs` - Fallback output shapes.
fn select_hlo_proto_shapes<'a>(
    p_opt: Option<&'a libtpu_core::compiler::CompiledProgram>,
    fb_params: &'a [libtpu_core::types::Shape],
    fb_outs: &'a [libtpu_core::types::Shape],
) -> (
    &'a [libtpu_core::types::Shape],
    &'a [libtpu_core::types::Shape],
) {
    let Some(p) = p_opt else {
        return (fb_params, fb_outs);
    };
    let use_global =
        !p.explicit_parameter_shardings.is_empty() || !p.explicit_output_shardings.is_empty();
    let ps = if use_global {
        p.global_parameter_shapes.as_slice()
    } else {
        p.parameter_shapes.as_slice()
    };
    let os = if use_global {
        p.global_output_shapes.as_slice()
    } else {
        p.output_shapes.as_slice()
    };
    (ps, os)
}

/// Synthesizes a wire-valid `xla::HloModuleProtoWithConfig` byte vector for [`PJRT_Executable_OptimizedProgram`].
///
/// # Arguments
///
/// * `exec_opt` - Optional reference to the queried [`PJRT_Executable`].
fn build_optimized_hlo_with_config_bytes(exec_opt: Option<&PJRT_Executable>) -> Vec<u8> {
    use libtpu_core::proto::{
        HloComputationProto, HloInstructionProto, HloModuleConfigProto, HloModuleProto,
        HloModuleProtoWithConfig, ProgramShapeProto, ProtoSchemaMessage as _, ShapeProto,
    };
    let default_f32_4 = libtpu_core::types::Shape {
        element_type: libtpu_core::types::ElementType::F32,
        dims: vec![4],
        dynamic_dims: vec![false],
        layout: libtpu_core::types::MemoryLayout::default_tpu_tiled(1),
    };
    let fallback_params = [default_f32_4.clone(), default_f32_4.clone()];
    let fallback_outs = [default_f32_4.clone()];
    let p_opt = exec_opt.map(|e| &e.inner.program);
    let mod_name = p_opt.map_or_else(|| String::from("tpu_optimized"), |p| p.name.clone());
    let src_bytes = p_opt.map_or_else(
        || b"module @tpu_optimized { stablehlo.add }".to_vec(),
        |p| p.source_bytes.clone(),
    );
    let (param_shapes, out_shapes) =
        select_hlo_proto_shapes(p_opt, &fallback_params, &fallback_outs);
    let param_shardings = p_opt.map_or_else(Vec::new, |p| p.parameter_shardings.clone());
    let out_shardings = p_opt.map_or(&[][..], |p| p.output_shardings.as_slice());
    let (n_rep, n_part) = p_opt.map_or((1_usize, 1_usize), |p| (p.num_replicas, p.num_partitions));

    let (mut insts, param_protos, param_names, operand_ids) =
        build_hlo_parameter_instructions(param_shapes, &param_shardings);
    let result_shape = if out_shapes.len() == 1 {
        core_shape_to_xla_proto(out_shapes.first().unwrap_or(&default_f32_4))
    } else {
        ShapeProto {
            element_type: libtpu_core::types::ElementType::Tuple.to_xla_primitive_type(),
            tuple_shapes: out_shapes.iter().map(core_shape_to_xla_proto).collect(),
            ..ShapeProto::default()
        }
    };
    let root_sharding = if out_shapes.len() > 1 {
        let leaves: Vec<libtpu_core::proto::OpShardingProto> = (0..out_shapes.len())
            .map(|idx| out_shardings.get(idx).cloned().unwrap_or_default())
            .collect();
        Some(libtpu_core::proto::OpShardingProto {
            r#type: 2,
            tuple_shardings: leaves,
            ..libtpu_core::proto::OpShardingProto::default()
        })
    } else {
        out_shardings.first().cloned()
    };
    let root_id = i64::try_from(param_shapes.len() + 1).unwrap_or(1);
    insts.push(HloInstructionProto {
        name: String::from("tpu_kernel_root"),
        opcode: String::from("custom-call"),
        shape: Some(result_shape.clone()),
        operand_ids,
        id: root_id,
        custom_call_target: String::from("tpu_llo_kernel"),
        backend_config: src_bytes,
        sharding: root_sharding.clone(),
        ..HloInstructionProto::default()
    });
    let prog_shape = ProgramShapeProto {
        parameters: param_protos,
        result: Some(result_shape),
        parameter_names: param_names,
    };
    let entry_comp = HloComputationProto {
        name: String::from("main"),
        instructions: insts,
        program_shape: Some(prog_shape.clone()),
        id: 1,
        root_id,
        execution_thread: String::from("main"),
        ..HloComputationProto::default()
    };
    let hlo_mod = HloModuleProto {
        name: mod_name,
        entry_computation_name: String::from("main"),
        entry_computation_id: 1,
        computations: vec![entry_comp],
        host_program_shape: Some(prog_shape.clone()),
        id: 1,
        spmd_output_sharding: root_sharding,
        spmd_parameters_shardings: param_shardings,
        ..HloModuleProto::default()
    };
    let cfg = HloModuleConfigProto {
        entry_computation_layout: Some(prog_shape),
        replica_count: i64::try_from(n_rep.max(1)).unwrap_or(1),
        num_partitions: i64::try_from(n_part.max(1)).unwrap_or(1),
        use_spmd_partitioning: n_part > 1,
        ..HloModuleConfigProto::default()
    };
    HloModuleProtoWithConfig {
        hlo_module: Some(hlo_mod),
        config: Some(cfg),
    }
    .encode_proto()
}

/// Populates [`crate::pjrt_types::PJRT_Executable_OptimizedProgram_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Executable_OptimizedProgram_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Executable_OptimizedProgram_Args`].
unsafe fn handle_executable_optimized_program(
    args: &mut crate::pjrt_types::PJRT_Executable_OptimizedProgram_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `executable` is null or a valid `PJRT_Executable*`.
    let encoded = build_optimized_hlo_with_config_bytes(unsafe { args.executable.as_ref() });
    let src_bytes = encoded.as_slice();
    // SAFETY: `args.program` is null or a valid `PJRT_Program*`.
    if let Some(prog) = unsafe { args.program.as_mut() } {
        prog.format = c"hlo_with_config".as_ptr();
        prog.format_size = 15;
        if !prog.code.is_null() {
            if prog.code_size < src_bytes.len() {
                return Err(LibTpuError::InvalidArgument {
                    parameter: "program.code_size",
                    reason: format!(
                        "Provided buffer size {} is smaller than optimized program size {}",
                        prog.code_size,
                        src_bytes.len()
                    ),
                });
            }
            // SAFETY: `prog.code` was allocated by the caller with at least `src_bytes.len()` bytes.
            unsafe {
                ptr::copy_nonoverlapping(
                    src_bytes.as_ptr(),
                    prog.code.cast_mut().cast::<u8>(),
                    src_bytes.len(),
                );
            }
        }
        prog.code_size = src_bytes.len();
    }
    Ok(())
}

/// Queries the optimized HLO program of a `PJRT_Executable` (`PJRT_Executable_OptimizedProgram`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Executable_OptimizedProgram_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Executable_OptimizedProgram_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Executable_OptimizedProgram(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Executable_OptimizedProgram_Args>(
            raw_args,
            handle_executable_optimized_program,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_Executable_Serialize_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Executable_Serialize_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Executable_Serialize_Args`].
unsafe fn handle_executable_serialize(
    args: &mut crate::pjrt_types::PJRT_Executable_Serialize_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `executable` is null or a valid `PJRT_Executable*`.
    let ser_bytes = unsafe { args.executable.as_ref() }
        .map_or_else(|| b"TPU_EXEC".to_vec(), |e| e.inner.program.serialize());
    let (ptr, len, holder) = crate::box_serialized_artifact(ser_bytes);
    args.serialized_bytes = ptr;
    args.serialized_bytes_size = len;
    args.serialized_executable = holder.cast();
    args.serialized_executable_deleter = Some(crate::pjrt_serialized_artifact_deleter);
    Ok(())
}

/// Serializes a `PJRT_Executable` (`PJRT_Executable_Serialize`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Executable_Serialize_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Executable_Serialize_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Executable_Serialize(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Executable_Serialize_Args>(
            raw_args,
            handle_executable_serialize,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_LoadedExecutable_GetExecutable_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_LoadedExecutable_GetExecutable_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_LoadedExecutable_GetExecutable_Args`].
unsafe fn handle_loaded_executable_get_executable(
    args: &mut crate::pjrt_types::PJRT_LoadedExecutable_GetExecutable_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `loaded_executable` is null or a valid `PJRT_LoadedExecutable*`.
    let le_opt = unsafe { args.loaded_executable.as_ref() };
    args.executable = le_opt.map_or(ptr::null_mut(), |le| le.executable_ptr);
    Ok(())
}

/// Queries the underlying `PJRT_Executable` (`PJRT_LoadedExecutable_GetExecutable`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_LoadedExecutable_GetExecutable_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_LoadedExecutable_GetExecutable_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_LoadedExecutable_GetExecutable(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_LoadedExecutable_GetExecutable_Args>(
            raw_args,
            handle_loaded_executable_get_executable,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_LoadedExecutable_AddressableDevices_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_LoadedExecutable_AddressableDevices_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_LoadedExecutable_AddressableDevices_Args`].
unsafe fn handle_loaded_executable_addressable_devices(
    args: &mut crate::pjrt_types::PJRT_LoadedExecutable_AddressableDevices_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `executable` is null or a valid `PJRT_LoadedExecutable*`.
    let (ptr, len) = unsafe { args.executable.as_ref() }.map_or((ptr::null(), 0), |le| {
        (le.device_ptrs.as_ptr(), le.inner.addressable_devices.len())
    });
    args.addressable_devices = ptr;
    args.num_addressable_devices = len;
    Ok(())
}

/// Queries addressable devices of a `PJRT_LoadedExecutable` (`PJRT_LoadedExecutable_AddressableDevices`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_LoadedExecutable_AddressableDevices_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_LoadedExecutable_AddressableDevices_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_LoadedExecutable_AddressableDevices(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_LoadedExecutable_AddressableDevices_Args>(
            raw_args,
            handle_loaded_executable_addressable_devices,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_LoadedExecutable_Delete_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_LoadedExecutable_Delete_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_LoadedExecutable_Delete_Args`].
unsafe fn handle_loaded_executable_delete(
    args: &mut crate::pjrt_types::PJRT_LoadedExecutable_Delete_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `executable` is null or a valid `PJRT_LoadedExecutable*`.
    if let Some(le) = unsafe { args.executable.as_ref() } {
        le.inner.delete();
    }
    Ok(())
}

/// Deletes device resources of a `PJRT_LoadedExecutable` (`PJRT_LoadedExecutable_Delete`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_LoadedExecutable_Delete_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_LoadedExecutable_Delete_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_LoadedExecutable_Delete(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_LoadedExecutable_Delete_Args>(
            raw_args,
            handle_loaded_executable_delete,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_LoadedExecutable_IsDeleted_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_LoadedExecutable_IsDeleted_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_LoadedExecutable_IsDeleted_Args`].
unsafe fn handle_loaded_executable_is_deleted(
    args: &mut crate::pjrt_types::PJRT_LoadedExecutable_IsDeleted_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `executable` is null or a valid `PJRT_LoadedExecutable*`.
    let le_opt = unsafe { args.executable.as_ref() };
    args.is_deleted = le_opt.is_some_and(|le| le.inner.is_deleted());
    Ok(())
}

/// Checks whether a `PJRT_LoadedExecutable` has been deleted (`PJRT_LoadedExecutable_IsDeleted`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_LoadedExecutable_IsDeleted_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_LoadedExecutable_IsDeleted_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_LoadedExecutable_IsDeleted(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_LoadedExecutable_IsDeleted_Args>(
            raw_args,
            handle_loaded_executable_is_deleted,
        )
    }
}

/// Strongly-typed handler for [`PJRT_Executable_DeserializeAndLoad`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Executable_DeserializeAndLoad_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Executable_DeserializeAndLoad_Args`].
unsafe fn handle_executable_deserialize_and_load(
    args: &mut crate::pjrt_types::PJRT_Executable_DeserializeAndLoad_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `args.client` is null or a valid `PJRT_Client*`.
    if let Some(client) = unsafe { args.client.as_ref() } {
        let loaded_inner = if !args.serialized_executable.is_null() {
            // SAFETY: `serialized_executable` has `serialized_executable_size` bytes.
            let slice = unsafe {
                std::slice::from_raw_parts(
                    args.serialized_executable.cast::<u8>(),
                    args.serialized_executable_size,
                )
            };
            client.inner.deserialize_and_load(slice)?
        } else {
            client
                .inner
                .compile_and_load("mlir", b"module @deser { stablehlo.add }", b"")?
        };
        let exec_dev_ptrs = client
            .addressable_device_ptrs
            .iter()
            .copied()
            .take(loaded_inner.addressable_devices.len().max(1))
            .collect();
        let exec_ptr = Box::into_raw(Box::new(PJRT_Executable::new(
            loaded_inner.executable.clone(),
        )));
        args.loaded_executable = Box::into_raw(Box::new(PJRT_LoadedExecutable::new(
            loaded_inner,
            exec_ptr,
            exec_dev_ptrs,
        )));
    } else {
        args.loaded_executable = ptr::null_mut();
    }
    Ok(())
}

/// Deserializes and loads a serialized executable (`PJRT_Executable_DeserializeAndLoad`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Executable_DeserializeAndLoad_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Executable_DeserializeAndLoad_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Executable_DeserializeAndLoad(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Executable_DeserializeAndLoad_Args>(
            raw_args,
            handle_executable_deserialize_and_load,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_LoadedExecutable_Fingerprint_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_LoadedExecutable_Fingerprint_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_LoadedExecutable_Fingerprint_Args`].
unsafe fn handle_loaded_executable_fingerprint(
    args: &mut crate::pjrt_types::PJRT_LoadedExecutable_Fingerprint_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `executable` is null or a valid `PJRT_LoadedExecutable*`.
    let le_opt = unsafe { args.executable.as_ref() };
    let (ptr, len) = le_opt.map_or((c"0000000000000000".as_ptr(), 16), |le| {
        (
            le.inner
                .executable
                .program
                .fingerprint
                .as_ptr()
                .cast::<c_char>(),
            le.inner.executable.program.fingerprint.len(),
        )
    });
    args.executable_fingerprint = ptr;
    args.executable_fingerprint_size = len;
    Ok(())
}

/// Queries the fingerprint of a `PJRT_LoadedExecutable` (`PJRT_LoadedExecutable_Fingerprint`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_LoadedExecutable_Fingerprint_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_LoadedExecutable_Fingerprint_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_LoadedExecutable_Fingerprint(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_LoadedExecutable_Fingerprint_Args>(
            raw_args,
            handle_loaded_executable_fingerprint,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_Compile_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Compile_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Compile_Args`].
unsafe fn handle_pjrt_compile(
    args: &mut crate::pjrt_types::PJRT_Compile_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `program` is null or a valid `PJRT_Program*`.
    let (fmt_str, code_slice): (&str, &[u8]) = unsafe { args.program.as_ref() }.map_or(
        (
            "mlir",
            b"module @aot { stablehlo.add tensor<4xf32> }" as &[u8],
        ),
        |p| {
            let f = if !p.format.is_null() {
                // SAFETY: `p.format` has `p.format_size` bytes.
                std::str::from_utf8(unsafe {
                    std::slice::from_raw_parts(p.format.cast::<u8>(), p.format_size)
                })
                .unwrap_or("mlir")
            } else {
                "mlir"
            };
            let c = if !p.code.is_null() {
                // SAFETY: `p.code` has `p.code_size` bytes.
                unsafe { std::slice::from_raw_parts(p.code.cast::<u8>(), p.code_size) }
            } else {
                b"module @aot { stablehlo.add tensor<4xf32> }"
            };
            (f, c)
        },
    );
    let opts_slice: &[u8] = if !args.compile_options.is_null() {
        // SAFETY: `args.compile_options` has `args.compile_options_size` bytes.
        unsafe {
            std::slice::from_raw_parts(args.compile_options.cast::<u8>(), args.compile_options_size)
        }
    } else {
        b""
    };
    // SAFETY: `args.topology` is null or a valid `PJRT_TopologyDescription*`.
    let topo_gen = unsafe { args.topology.as_ref() }.map(|t| t.inner.spec.generation);
    let mut prog =
        libtpu_core::compiler::CompiledProgram::compile(fmt_str, code_slice, opts_slice)?;
    if prog.mosaic_metadata.compilation_target.is_empty()
        && let Some(g) = topo_gen
    {
        prog.mosaic_metadata.compilation_target = String::from(g.short_name());
    }
    args.executable = Box::into_raw(Box::new(PJRT_Executable::new(
        libtpu_core::pjrt::PjrtCoreExecutable::new(prog),
    )));
    Ok(())
}

/// Performs ahead-of-time compilation against a topology (`PJRT_Compile`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Compile_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Compile_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Compile(raw_args: *mut std::ffi::c_void) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Compile_Args>(
            raw_args,
            handle_pjrt_compile,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_Executable_OutputElementTypes_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Executable_OutputElementTypes_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Executable_OutputElementTypes_Args`].
unsafe fn handle_executable_output_element_types(
    args: &mut crate::pjrt_types::PJRT_Executable_OutputElementTypes_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `executable` is null or a valid `PJRT_Executable*`.
    let (ptr, len) = unsafe { args.executable.as_ref() }.map_or(
        (
            DEFAULT_OUTPUT_ELEMENT_TYPES.as_ptr(),
            DEFAULT_OUTPUT_ELEMENT_TYPES.len(),
        ),
        |e| {
            (
                e.output_element_types.as_ptr(),
                e.output_element_types.len(),
            )
        },
    );
    args.output_types = ptr;
    args.num_output_types = len;
    Ok(())
}

/// Queries output element types of a `PJRT_Executable` (`PJRT_Executable_OutputElementTypes`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Executable_OutputElementTypes_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Executable_OutputElementTypes_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Executable_OutputElementTypes(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Executable_OutputElementTypes_Args>(
            raw_args,
            handle_executable_output_element_types,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_Executable_OutputDimensions_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Executable_OutputDimensions_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Executable_OutputDimensions_Args`].
unsafe fn handle_executable_output_dimensions(
    args: &mut crate::pjrt_types::PJRT_Executable_OutputDimensions_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `executable` is null or a valid `PJRT_Executable*`.
    let (dims_ptr, sizes_ptr, len) = unsafe { args.executable.as_ref() }.map_or(
        (
            DEFAULT_OUTPUT_DIMS.as_ptr(),
            DEFAULT_OUTPUT_DIM_SIZES.as_ptr(),
            DEFAULT_OUTPUT_DIM_SIZES.len(),
        ),
        |e| {
            (
                e.output_dims_flat.as_ptr(),
                e.output_dim_sizes.as_ptr(),
                e.output_dim_sizes.len(),
            )
        },
    );
    args.dims = dims_ptr;
    args.dim_sizes = sizes_ptr;
    args.num_outputs = len;
    Ok(())
}

/// Queries output dimensions of a `PJRT_Executable` (`PJRT_Executable_OutputDimensions`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Executable_OutputDimensions_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Executable_OutputDimensions_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Executable_OutputDimensions(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Executable_OutputDimensions_Args>(
            raw_args,
            handle_executable_output_dimensions,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_Executable_Fingerprint_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Executable_Fingerprint_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Executable_Fingerprint_Args`].
unsafe fn handle_executable_fingerprint(
    args: &mut crate::pjrt_types::PJRT_Executable_Fingerprint_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `executable` is null or a valid `PJRT_Executable*`.
    let exec_opt = unsafe { args.executable.as_ref() };
    let (ptr, len) = exec_opt.map_or((c"0000000000000000".as_ptr(), 16), |e| {
        (
            e.inner.program.fingerprint.as_ptr().cast::<c_char>(),
            e.inner.program.fingerprint.len(),
        )
    });
    args.executable_fingerprint = ptr;
    args.executable_fingerprint_size = len;
    Ok(())
}

/// Queries the fingerprint of a `PJRT_Executable` (`PJRT_Executable_Fingerprint`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Executable_Fingerprint_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Executable_Fingerprint_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Executable_Fingerprint(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Executable_Fingerprint_Args>(
            raw_args,
            handle_executable_fingerprint,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_Executable_GetCompiledMemoryStats_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Executable_GetCompiledMemoryStats_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Executable_GetCompiledMemoryStats_Args`].
unsafe fn handle_executable_get_compiled_memory_stats(
    args: &mut crate::pjrt_types::PJRT_Executable_GetCompiledMemoryStats_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `executable` is null or a valid `PJRT_Executable*`.
    let exec_opt = unsafe { args.executable.as_ref() };
    let (gen_sz, arg_sz, out_sz, alias_sz, temp_sz) = exec_opt.map_or((256, 64, 64, 0, 128), |e| {
        let ms = &e.inner.program.memory_stats;
        (
            ms.generated_code_size_in_bytes,
            ms.argument_size_in_bytes,
            ms.output_size_in_bytes,
            ms.alias_size_in_bytes,
            ms.temp_size_in_bytes,
        )
    });
    args.generated_code_size_in_bytes = gen_sz;
    args.argument_size_in_bytes = arg_sz;
    args.output_size_in_bytes = out_sz;
    args.alias_size_in_bytes = alias_sz;
    args.temp_size_in_bytes = temp_sz;
    args.host_generated_code_size_in_bytes = 0;
    args.host_argument_size_in_bytes = 0;
    args.host_output_size_in_bytes = 0;
    args.host_alias_size_in_bytes = 0;
    args.host_temp_size_in_bytes = 0;
    args.peak_memory_in_bytes = gen_sz + arg_sz + out_sz + temp_sz;
    Ok(())
}

/// Queries compiled memory statistics of a `PJRT_Executable` (`PJRT_Executable_GetCompiledMemoryStats`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Executable_GetCompiledMemoryStats_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Executable_GetCompiledMemoryStats_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Executable_GetCompiledMemoryStats(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Executable_GetCompiledMemoryStats_Args>(
            raw_args,
            handle_executable_get_compiled_memory_stats,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_LoadedExecutable_GetDeviceAssignment_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_LoadedExecutable_GetDeviceAssignment_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_LoadedExecutable_GetDeviceAssignment_Args`].
unsafe fn handle_loaded_executable_get_device_assignment(
    args: &mut crate::pjrt_types::PJRT_LoadedExecutable_GetDeviceAssignment_Args,
) -> Result<(), LibTpuError> {
    use libtpu_core::proto::ProtoSchemaMessage as _;
    // SAFETY: `executable` is null or a valid `PJRT_LoadedExecutable*`.
    let da_bytes = unsafe { args.executable.as_ref() }.map_or_else(
        || {
            libtpu_core::proto::DeviceAssignmentProto {
                replica_count: 1,
                computation_count: 1,
                computation_devices: vec![libtpu_core::proto::ComputationDeviceProto {
                    replica_device_ids: vec![0],
                }],
            }
            .encode_proto()
        },
        |le| {
            let num_replicas = le.inner.executable.program.num_replicas.max(1);
            let num_partitions = le.inner.executable.program.num_partitions.max(1);
            let mut computation_devices = Vec::with_capacity(num_partitions);
            for p in 0..num_partitions {
                let mut replica_device_ids = Vec::with_capacity(num_replicas);
                for r in 0..num_replicas {
                    let fallback_id = i64::try_from(p).unwrap_or(0);
                    let dev_id = le
                        .inner
                        .addressable_devices
                        .get(r * num_partitions + p)
                        .map_or(fallback_id, |d| i64::from(d.0));
                    replica_device_ids.push(dev_id);
                }
                computation_devices
                    .push(libtpu_core::proto::ComputationDeviceProto { replica_device_ids });
            }
            libtpu_core::proto::DeviceAssignmentProto {
                replica_count: i32::try_from(num_replicas).unwrap_or(1),
                computation_count: i32::try_from(num_partitions).unwrap_or(1),
                computation_devices,
            }
            .encode_proto()
        },
    );
    let (ptr, len, holder) = crate::box_serialized_artifact(da_bytes);
    args.serialized_bytes = ptr;
    args.serialized_bytes_size = len;
    args.serialized_device_assignment = holder.cast();
    args.serialized_device_assignment_deleter = Some(crate::pjrt_serialized_artifact_deleter);
    Ok(())
}

/// Serializes the `DeviceAssignmentProto` of a loaded executable (`PJRT_LoadedExecutable_GetDeviceAssignment`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_LoadedExecutable_GetDeviceAssignment_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_LoadedExecutable_GetDeviceAssignment_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_LoadedExecutable_GetDeviceAssignment(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_LoadedExecutable_GetDeviceAssignment_Args>(
            raw_args,
            handle_loaded_executable_get_device_assignment,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_Executable_GetCompileOptions_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Executable_GetCompileOptions_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Executable_GetCompileOptions_Args`].
unsafe fn handle_executable_get_compile_options(
    args: &mut crate::pjrt_types::PJRT_Executable_GetCompileOptions_Args,
) -> Result<(), LibTpuError> {
    use libtpu_core::proto::ProtoSchemaMessage as _;
    // SAFETY: `executable` is null or a valid `PJRT_Executable*`.
    let co_bytes = unsafe { args.executable.as_ref() }.map_or_else(
        || {
            libtpu_core::proto::CompileOptionsProto {
                argument_layouts: Vec::new(),
                parameter_is_tupled_arguments: false,
                executable_build_options: Some(libtpu_core::proto::ExecutableBuildOptionsProto {
                    device_ordinal: 0,
                    num_replicas: 1,
                    num_partitions: 1,
                    use_spmd_partitioning: true,
                    result_layout: None,
                    ..libtpu_core::proto::ExecutableBuildOptionsProto::default()
                }),
                compile_portable_executable: false,
                env_option_overrides: std::collections::BTreeMap::new(),
                profile_version: 1,
                serialized_multi_slice_config: Vec::new(),
                ..libtpu_core::proto::CompileOptionsProto::default()
            }
            .encode_proto()
        },
        |e| e.inner.program.compile_options_bytes.clone(),
    );
    let (ptr, len, holder) = crate::box_serialized_artifact(co_bytes);
    args.serialized_bytes = ptr;
    args.serialized_bytes_size = len;
    args.serialized_compile_options = holder.cast();
    args.serialized_compile_options_deleter = Some(crate::pjrt_serialized_artifact_deleter);
    Ok(())
}

/// Serializes the `CompileOptionsProto` of a `PJRT_Executable` (`PJRT_Executable_GetCompileOptions`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Executable_GetCompileOptions_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Executable_GetCompileOptions_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Executable_GetCompileOptions(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Executable_GetCompileOptions_Args>(
            raw_args,
            handle_executable_get_compile_options,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_LoadedExecutable_AddressableDeviceLogicalIds_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_LoadedExecutable_AddressableDeviceLogicalIds_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_LoadedExecutable_AddressableDeviceLogicalIds_Args`].
unsafe fn handle_loaded_executable_logical_ids(
    args: &mut crate::pjrt_types::PJRT_LoadedExecutable_AddressableDeviceLogicalIds_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `executable` is null or a valid `PJRT_LoadedExecutable*`.
    let (ptr, len) = unsafe { args.executable.as_ref() }.map_or(
        (
            GLOBAL_LOGICAL_DEVICE_IDS.as_ptr(),
            GLOBAL_LOGICAL_DEVICE_IDS.len(),
        ),
        |le| (le.logical_device_ids.as_ptr(), le.logical_device_ids.len()),
    );
    args.addressable_device_logical_ids = ptr;
    args.num_addressable_device_logical_ids = len;
    Ok(())
}

/// Queries logical replica/partition IDs of addressable devices (`PJRT_LoadedExecutable_AddressableDeviceLogicalIds`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_LoadedExecutable_AddressableDeviceLogicalIds_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_LoadedExecutable_AddressableDeviceLogicalIds_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_LoadedExecutable_AddressableDeviceLogicalIds(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<
            crate::pjrt_types::PJRT_LoadedExecutable_AddressableDeviceLogicalIds_Args,
        >(raw_args, handle_loaded_executable_logical_ids)
    }
}

/// Populates [`crate::pjrt_types::PJRT_Executable_ParameterMemoryKinds_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Executable_ParameterMemoryKinds_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Executable_ParameterMemoryKinds_Args`].
unsafe fn handle_executable_parameter_memory_kinds(
    args: &mut crate::pjrt_types::PJRT_Executable_ParameterMemoryKinds_Args,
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
                e.param_memory_kind_ptrs.len(),
                e.param_memory_kind_ptrs.as_ptr(),
                e.param_memory_kind_sizes.as_ptr(),
            )
        },
    );
    args.num_parameters = num;
    args.memory_kinds = ptrs;
    args.memory_kind_sizes = sizes;
    Ok(())
}

/// Queries input parameter memory kinds of a `PJRT_Executable` (`PJRT_Executable_ParameterMemoryKinds`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Executable_ParameterMemoryKinds_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Executable_ParameterMemoryKinds_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Executable_ParameterMemoryKinds(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Executable_ParameterMemoryKinds_Args>(
            raw_args,
            handle_executable_parameter_memory_kinds,
        )
    }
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
    use crate::pjrt_buffer_api::{
        PJRT_Buffer_Delete, PJRT_Buffer_Destroy, PJRT_Buffer_IsDeleted, PJRT_Buffer_ToHostBuffer,
    };
    use crate::pjrt_client_api::{
        PJRT_Client_BufferFromHostBuffer, PJRT_Client_Compile, PJRT_Client_Create,
        PJRT_Client_Destroy, PJRT_Client_LookupDevice,
    };
    use crate::pjrt_types::{
        PJRT_Buffer_Delete_Args, PJRT_Buffer_Destroy_Args, PJRT_Buffer_IsDeleted_Args,
        PJRT_Buffer_ToHostBuffer_Args, PJRT_Client_BufferFromHostBuffer_Args,
        PJRT_Client_Compile_Args, PJRT_Client_Create_Args, PJRT_Client_Destroy_Args,
        PJRT_Client_LookupDevice_Args, PJRT_LoadedExecutable_Destroy_Args, PJRT_Program,
    };
    use crate::rust_ergonomic_api::libtpu_rs_executable_destroy;

    #[test]
    fn test_pjrt_executable_and_loaded_executable_api() {
        // SAFETY: Testing PJRT executable and loaded executable entrypoints with a valid client and buffers.
        unsafe {
            drop(Box::from_raw(
                PJRT_LoadedExecutable_Execute(ptr::null_mut()),
            ));
            drop(Box::from_raw(
                PJRT_LoadedExecutable_Destroy(ptr::null_mut()),
            ));

            let mut create_args = PJRT_Client_Create_Args {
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
            assert!(PJRT_Client_Create(ptr::addr_of_mut!(create_args).cast()).is_null());
            let client = create_args.client;

            let mut look_args = PJRT_Client_LookupDevice_Args {
                struct_size: size_of::<PJRT_Client_LookupDevice_Args>(),
                extension_start: ptr::null_mut(),
                client,
                id: 0,
                pad: 0,
                device: ptr::null_mut(),
            };
            assert!(PJRT_Client_LookupDevice(ptr::addr_of_mut!(look_args).cast()).is_null());

            let code_bytes = b"module @test { stablehlo.add }";
            let fmt_bytes = b"mlir";
            let prog = PJRT_Program {
                struct_size: size_of::<PJRT_Program>(),
                extension_start: ptr::null_mut(),
                code: code_bytes.as_ptr().cast(),
                code_size: code_bytes.len(),
                format: fmt_bytes.as_ptr().cast(),
                format_size: fmt_bytes.len(),
            };
            let mut comp_args = PJRT_Client_Compile_Args {
                struct_size: size_of::<PJRT_Client_Compile_Args>(),
                extension_start: ptr::null_mut(),
                client,
                program: ptr::addr_of!(prog),
                compile_options: ptr::null(),
                compile_options_size: 0,
                executable: ptr::null_mut(),
            };
            assert!(PJRT_Client_Compile(ptr::addr_of_mut!(comp_args).cast()).is_null());

            let host_floats = [1.0_f32, 2.0, 3.0, 4.0];
            let dims_arr = [4_i64];
            let mut h2d_args = PJRT_Client_BufferFromHostBuffer_Args {
                struct_size: size_of::<PJRT_Client_BufferFromHostBuffer_Args>(),
                extension_start: ptr::null_mut(),
                client,
                data: host_floats.as_ptr().cast(),
                element_type: 11,
                pad0: 0,
                dims: dims_arr.as_ptr(),
                num_dims: 1,
                byte_strides: ptr::null(),
                num_byte_strides: 0,
                host_buffer_semantics: 0,
                pad1: 0,
                device: look_args.device,
                memory: ptr::null_mut(),
                device_layout: ptr::null(),
                done_with_host_buffer: ptr::null_mut(),
                out_buffer: ptr::null_mut(),
            };
            assert!(PJRT_Client_BufferFromHostBuffer(ptr::addr_of_mut!(h2d_args).cast()).is_null());
            let buf_in = h2d_args.out_buffer;
            h2d_args.out_buffer = ptr::null_mut();
            assert!(PJRT_Client_BufferFromHostBuffer(ptr::addr_of_mut!(h2d_args).cast()).is_null());
            let buf_in2 = h2d_args.out_buffer;

            let exec0 = (*comp_args.executable).executable_ptr;
            let mut ex_name = crate::pjrt_types::PJRT_Executable_Name_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_Executable_Name_Args>(),
                extension_start: ptr::null_mut(),
                executable: exec0,
                executable_name: ptr::null(),
                executable_name_size: 0,
            };
            assert!(PJRT_Executable_Name(ptr::addr_of_mut!(ex_name).cast()).is_null());
            assert!(ex_name.executable_name_size > 0);

            let mut ex_rep = crate::pjrt_types::PJRT_Executable_NumReplicas_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_Executable_NumReplicas_Args>(),
                extension_start: ptr::null_mut(),
                executable: exec0,
                num_replicas: 0,
            };
            assert!(PJRT_Executable_NumReplicas(ptr::addr_of_mut!(ex_rep).cast()).is_null());
            assert_eq!(ex_rep.num_replicas, 1);

            let mut ex_part = crate::pjrt_types::PJRT_Executable_NumPartitions_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_Executable_NumPartitions_Args>(),
                extension_start: ptr::null_mut(),
                executable: exec0,
                num_partitions: 0,
            };
            assert!(PJRT_Executable_NumPartitions(ptr::addr_of_mut!(ex_part).cast()).is_null());
            assert_eq!(ex_part.num_partitions, 1);

            let mut ex_outs = crate::pjrt_types::PJRT_Executable_NumOutputs_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_Executable_NumOutputs_Args>(),
                extension_start: ptr::null_mut(),
                executable: exec0,
                num_outputs: 0,
            };
            assert!(PJRT_Executable_NumOutputs(ptr::addr_of_mut!(ex_outs).cast()).is_null());
            assert_eq!(ex_outs.num_outputs, 1);

            let mut ex_code_sz =
                crate::pjrt_types::PJRT_Executable_SizeOfGeneratedCodeInBytes_Args {
                    struct_size: size_of::<
                        crate::pjrt_types::PJRT_Executable_SizeOfGeneratedCodeInBytes_Args,
                    >(),
                    extension_start: ptr::null_mut(),
                    executable: exec0,
                    size_in_bytes: 0,
                };
            assert!(
                PJRT_Executable_SizeOfGeneratedCodeInBytes(ptr::addr_of_mut!(ex_code_sz).cast())
                    .is_null()
            );
            assert!(ex_code_sz.size_in_bytes >= 256);

            let mut ex_cost = crate::pjrt_types::PJRT_Executable_GetCostAnalysis_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_Executable_GetCostAnalysis_Args>(),
                extension_start: ptr::null_mut(),
                executable: exec0,
                num_properties: 0,
                properties: ptr::null(),
            };
            assert!(PJRT_Executable_GetCostAnalysis(ptr::addr_of_mut!(ex_cost).cast()).is_null());
            assert_eq!(ex_cost.num_properties, 3);

            let mut ex_omk = crate::pjrt_types::PJRT_Executable_OutputMemoryKinds_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_Executable_OutputMemoryKinds_Args>(),
                extension_start: ptr::null_mut(),
                executable: exec0,
                num_outputs: 0,
                memory_kinds: ptr::null(),
                memory_kind_sizes: ptr::null(),
            };
            assert!(PJRT_Executable_OutputMemoryKinds(ptr::addr_of_mut!(ex_omk).cast()).is_null());
            assert_eq!(ex_omk.num_outputs, 1);

            let mut ex_opt = crate::pjrt_types::PJRT_Executable_OptimizedProgram_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_Executable_OptimizedProgram_Args>(),
                extension_start: ptr::null_mut(),
                executable: exec0,
                program: ptr::null_mut(),
            };
            assert!(PJRT_Executable_OptimizedProgram(ptr::addr_of_mut!(ex_opt).cast()).is_null());
            let mut opt_prog = PJRT_Program {
                struct_size: size_of::<PJRT_Program>(),
                extension_start: ptr::null_mut(),
                code: ptr::null(),
                code_size: 0,
                format: ptr::null(),
                format_size: 0,
            };
            ex_opt.program = ptr::addr_of_mut!(opt_prog);
            assert!(PJRT_Executable_OptimizedProgram(ptr::addr_of_mut!(ex_opt).cast()).is_null());
            assert!(opt_prog.code_size > 0);
            let req_opt_size = opt_prog.code_size;
            let mut opt_prog_buf = vec![0_u8; req_opt_size + 64];
            opt_prog.code = opt_prog_buf.as_mut_ptr().cast();
            opt_prog.code_size = 1;
            drop(Box::from_raw(PJRT_Executable_OptimizedProgram(
                ptr::addr_of_mut!(ex_opt).cast(),
            )));
            opt_prog.code_size = opt_prog_buf.len();
            assert!(PJRT_Executable_OptimizedProgram(ptr::addr_of_mut!(ex_opt).cast()).is_null());
            assert_eq!(opt_prog.code_size, req_opt_size);
            {
                use libtpu_core::proto::ProtoSchemaMessage as _;
                let decoded_opt = libtpu_core::proto::HloModuleProtoWithConfig::decode_proto(
                    opt_prog_buf.get(..req_opt_size).unwrap_or_default(),
                );
                assert!(decoded_opt.is_ok());
            }

            let mut ex_ser = crate::pjrt_types::PJRT_Executable_Serialize_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_Executable_Serialize_Args>(),
                extension_start: ptr::null_mut(),
                executable: exec0,
                serialized_bytes: ptr::null(),
                serialized_bytes_size: 0,
                serialized_executable: ptr::null_mut(),
                serialized_executable_deleter: None,
            };
            assert!(PJRT_Executable_Serialize(ptr::addr_of_mut!(ex_ser).cast()).is_null());
            assert!(ex_ser.serialized_bytes_size > 0);

            let mut ex_oet = crate::pjrt_types::PJRT_Executable_OutputElementTypes_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_Executable_OutputElementTypes_Args>(
                ),
                extension_start: ptr::null_mut(),
                executable: exec0,
                output_types: ptr::null(),
                num_output_types: 0,
            };
            assert!(PJRT_Executable_OutputElementTypes(ptr::addr_of_mut!(ex_oet).cast()).is_null());
            assert_eq!(ex_oet.num_output_types, 1);

            let mut ex_odim = crate::pjrt_types::PJRT_Executable_OutputDimensions_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_Executable_OutputDimensions_Args>(),
                extension_start: ptr::null_mut(),
                executable: exec0,
                num_outputs: 0,
                dims: ptr::null(),
                dim_sizes: ptr::null(),
            };
            assert!(PJRT_Executable_OutputDimensions(ptr::addr_of_mut!(ex_odim).cast()).is_null());
            assert_eq!(ex_odim.num_outputs, 1);

            let mut ex_fp = crate::pjrt_types::PJRT_Executable_Fingerprint_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_Executable_Fingerprint_Args>(),
                extension_start: ptr::null_mut(),
                executable: exec0,
                executable_fingerprint: ptr::null(),
                executable_fingerprint_size: 0,
            };
            assert!(PJRT_Executable_Fingerprint(ptr::addr_of_mut!(ex_fp).cast()).is_null());
            assert_eq!(ex_fp.executable_fingerprint_size, 32);

            let mut ex_cms = crate::pjrt_types::PJRT_Executable_GetCompiledMemoryStats_Args {
                struct_size: size_of::<
                    crate::pjrt_types::PJRT_Executable_GetCompiledMemoryStats_Args,
                >(),
                extension_start: ptr::null_mut(),
                executable: exec0,
                generated_code_size_in_bytes: 0,
                argument_size_in_bytes: 0,
                output_size_in_bytes: 0,
                alias_size_in_bytes: 0,
                temp_size_in_bytes: 0,
                host_generated_code_size_in_bytes: 0,
                host_argument_size_in_bytes: 0,
                host_output_size_in_bytes: 0,
                host_alias_size_in_bytes: 0,
                host_temp_size_in_bytes: 0,
                peak_memory_in_bytes: 0,
            };
            assert!(
                PJRT_Executable_GetCompiledMemoryStats(ptr::addr_of_mut!(ex_cms).cast()).is_null()
            );
            assert!(ex_cms.generated_code_size_in_bytes >= 256);

            let mut ex_gco = crate::pjrt_types::PJRT_Executable_GetCompileOptions_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_Executable_GetCompileOptions_Args>(),
                extension_start: ptr::null_mut(),
                executable: exec0,
                serialized_bytes: ptr::null(),
                serialized_bytes_size: 0,
                serialized_compile_options: ptr::null_mut(),
                serialized_compile_options_deleter: None,
            };
            assert!(PJRT_Executable_GetCompileOptions(ptr::addr_of_mut!(ex_gco).cast()).is_null());

            let mut ex_pmk = crate::pjrt_types::PJRT_Executable_ParameterMemoryKinds_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_Executable_ParameterMemoryKinds_Args>(
                ),
                extension_start: ptr::null_mut(),
                executable: exec0,
                num_parameters: 0,
                memory_kinds: ptr::null(),
                memory_kind_sizes: ptr::null(),
            };
            assert!(
                PJRT_Executable_ParameterMemoryKinds(ptr::addr_of_mut!(ex_pmk).cast()).is_null()
            );

            let mut ex_del_noop = crate::pjrt_types::PJRT_Executable_Destroy_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_Executable_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                executable: exec0,
            };
            assert!(PJRT_Executable_Destroy(ptr::addr_of_mut!(ex_del_noop).cast()).is_null());

            let loaded0 = comp_args.executable;
            let mut le_get = crate::pjrt_types::PJRT_LoadedExecutable_GetExecutable_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_LoadedExecutable_GetExecutable_Args>(
                ),
                extension_start: ptr::null_mut(),
                loaded_executable: loaded0,
                executable: ptr::null_mut(),
            };
            assert!(
                PJRT_LoadedExecutable_GetExecutable(ptr::addr_of_mut!(le_get).cast()).is_null()
            );
            assert_eq!(le_get.executable, exec0);

            let mut le_devs = crate::pjrt_types::PJRT_LoadedExecutable_AddressableDevices_Args {
                struct_size: size_of::<
                    crate::pjrt_types::PJRT_LoadedExecutable_AddressableDevices_Args,
                >(),
                extension_start: ptr::null_mut(),
                executable: loaded0,
                addressable_devices: ptr::null(),
                num_addressable_devices: 0,
            };
            assert!(
                PJRT_LoadedExecutable_AddressableDevices(ptr::addr_of_mut!(le_devs).cast())
                    .is_null()
            );
            assert_eq!(le_devs.num_addressable_devices, 4);

            let mut le_isdel = crate::pjrt_types::PJRT_LoadedExecutable_IsDeleted_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_LoadedExecutable_IsDeleted_Args>(),
                extension_start: ptr::null_mut(),
                executable: loaded0,
                is_deleted: true,
                pad: [0; 7],
            };
            assert!(PJRT_LoadedExecutable_IsDeleted(ptr::addr_of_mut!(le_isdel).cast()).is_null());
            assert!(!le_isdel.is_deleted);

            let mut le_fp = crate::pjrt_types::PJRT_LoadedExecutable_Fingerprint_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_LoadedExecutable_Fingerprint_Args>(),
                extension_start: ptr::null_mut(),
                executable: loaded0,
                executable_fingerprint: ptr::null(),
                executable_fingerprint_size: 0,
            };
            assert!(PJRT_LoadedExecutable_Fingerprint(ptr::addr_of_mut!(le_fp).cast()).is_null());
            assert_eq!(le_fp.executable_fingerprint_size, 32);

            let mut le_da = crate::pjrt_types::PJRT_LoadedExecutable_GetDeviceAssignment_Args {
                struct_size: size_of::<
                    crate::pjrt_types::PJRT_LoadedExecutable_GetDeviceAssignment_Args,
                >(),
                extension_start: ptr::null_mut(),
                executable: loaded0,
                serialized_bytes: ptr::null(),
                serialized_bytes_size: 0,
                serialized_device_assignment: ptr::null_mut(),
                serialized_device_assignment_deleter: None,
            };
            assert!(
                PJRT_LoadedExecutable_GetDeviceAssignment(ptr::addr_of_mut!(le_da).cast())
                    .is_null()
            );
            assert!(le_da.serialized_bytes_size > 0);

            let mut le_lids =
                crate::pjrt_types::PJRT_LoadedExecutable_AddressableDeviceLogicalIds_Args {
                    struct_size: size_of::<
                        crate::pjrt_types::PJRT_LoadedExecutable_AddressableDeviceLogicalIds_Args,
                    >(),
                    extension_start: ptr::null_mut(),
                    executable: loaded0,
                    addressable_device_logical_ids: ptr::null(),
                    num_addressable_device_logical_ids: 0,
                };
            assert!(
                PJRT_LoadedExecutable_AddressableDeviceLogicalIds(
                    ptr::addr_of_mut!(le_lids).cast()
                )
                .is_null()
            );
            assert_eq!(le_lids.num_addressable_device_logical_ids, 4);

            let mut deser_args = crate::pjrt_types::PJRT_Executable_DeserializeAndLoad_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_Executable_DeserializeAndLoad_Args>(
                ),
                extension_start: ptr::null_mut(),
                client,
                serialized_executable: ex_ser.serialized_bytes,
                serialized_executable_size: ex_ser.serialized_bytes_size,
                loaded_executable: ptr::null_mut(),
                overridden_serialized_compile_options: ptr::null(),
                overridden_serialized_compile_options_size: 0,
            };
            assert!(
                PJRT_Executable_DeserializeAndLoad(ptr::addr_of_mut!(deser_args).cast()).is_null()
            );
            assert!(!deser_args.loaded_executable.is_null());
            libtpu_rs_executable_destroy(deser_args.loaded_executable);

            if let Some(del) = ex_ser.serialized_executable_deleter {
                del(ex_ser.serialized_executable.cast());
            }
            if let Some(del) = ex_gco.serialized_compile_options_deleter {
                del(ex_gco.serialized_compile_options.cast());
            }
            if let Some(del) = le_da.serialized_device_assignment_deleter {
                del(le_da.serialized_device_assignment.cast());
            }

            deser_args.serialized_executable = ptr::null();
            deser_args.serialized_executable_size = 0;
            deser_args.loaded_executable = ptr::null_mut();
            assert!(
                PJRT_Executable_DeserializeAndLoad(ptr::addr_of_mut!(deser_args).cast()).is_null()
            );
            libtpu_rs_executable_destroy(deser_args.loaded_executable);
            deser_args.serialized_executable = c"bad".as_ptr();
            deser_args.serialized_executable_size = 3;
            deser_args.loaded_executable = ptr::null_mut();
            drop(Box::from_raw(PJRT_Executable_DeserializeAndLoad(
                ptr::addr_of_mut!(deser_args).cast(),
            )));
            drop(Box::from_raw(PJRT_Executable_DeserializeAndLoad(
                ptr::null_mut(),
            )));

            let dev0_inputs: [*const PJRT_Buffer; 2] = [buf_in, buf_in2];
            let dev0_inputs_ptr: *const *const PJRT_Buffer = dev0_inputs.as_ptr();
            let mut out_buf_ptr: *mut PJRT_Buffer = ptr::null_mut();
            let dev0_outputs_ptr: *mut *mut PJRT_Buffer = ptr::addr_of_mut!(out_buf_ptr);
            let mut exec_vtable_args = crate::pjrt_types::PJRT_LoadedExecutable_Execute_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_LoadedExecutable_Execute_Args>(),
                extension_start: ptr::null_mut(),
                executable: comp_args.executable,
                options: ptr::null(),
                argument_lists: ptr::addr_of!(dev0_inputs_ptr),
                num_devices: 1,
                num_args: 2,
                output_lists: ptr::addr_of!(dev0_outputs_ptr),
                device_complete_events: ptr::null_mut(),
                execute_device: ptr::null_mut(),
            };
            assert!(
                PJRT_LoadedExecutable_Execute(ptr::addr_of_mut!(exec_vtable_args).cast()).is_null()
            );
            assert!(!out_buf_ptr.is_null());

            // Test execute_device (portable single-device execution) and device_complete_events
            let mut single_out_ptr: *mut PJRT_Buffer = ptr::null_mut();
            let single_outputs_ptr: *mut *mut PJRT_Buffer = ptr::addr_of_mut!(single_out_ptr);
            let mut complete_ev: *mut crate::pjrt_types::PJRT_Event = ptr::null_mut();
            let mut exec_dev_args = crate::pjrt_types::PJRT_LoadedExecutable_Execute_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_LoadedExecutable_Execute_Args>(),
                extension_start: ptr::null_mut(),
                executable: comp_args.executable,
                options: ptr::null(),
                argument_lists: ptr::addr_of!(dev0_inputs_ptr),
                num_devices: 1,
                num_args: 0,
                output_lists: ptr::addr_of!(single_outputs_ptr),
                device_complete_events: ptr::addr_of_mut!(complete_ev),
                execute_device: (*buf_in).device_ptr,
            };
            assert!(
                PJRT_LoadedExecutable_Execute(ptr::addr_of_mut!(exec_dev_args).cast()).is_null()
            );
            assert!(!single_out_ptr.is_null());
            assert!(!complete_ev.is_null());
            libtpu_rs_buffer_destroy(single_out_ptr);
            drop(Box::from_raw(complete_ev));

            // Also test device_complete_events on multi-device path
            let mut multi_out_ptr: *mut PJRT_Buffer = ptr::null_mut();
            let multi_outputs_ptr: *mut *mut PJRT_Buffer = ptr::addr_of_mut!(multi_out_ptr);
            let mut multi_ev: *mut crate::pjrt_types::PJRT_Event = ptr::null_mut();
            exec_vtable_args.output_lists = ptr::addr_of!(multi_outputs_ptr);
            exec_vtable_args.device_complete_events = ptr::addr_of_mut!(multi_ev);
            assert!(
                PJRT_LoadedExecutable_Execute(ptr::addr_of_mut!(exec_vtable_args).cast()).is_null()
            );
            assert!(!multi_out_ptr.is_null());
            assert!(!multi_ev.is_null());
            libtpu_rs_buffer_destroy(multi_out_ptr);
            drop(Box::from_raw(multi_ev));
            exec_vtable_args.output_lists = ptr::addr_of!(dev0_outputs_ptr);
            exec_vtable_args.device_complete_events = ptr::null_mut();
            exec_vtable_args.num_devices = 99;
            drop(Box::from_raw(PJRT_LoadedExecutable_Execute(
                ptr::addr_of_mut!(exec_vtable_args).cast(),
            )));
            exec_vtable_args.num_devices = 1;

            let mut d2h_size_args = PJRT_Buffer_ToHostBuffer_Args {
                struct_size: size_of::<PJRT_Buffer_ToHostBuffer_Args>(),
                extension_start: ptr::null_mut(),
                src: out_buf_ptr,
                host_layout: ptr::null(),
                dst: ptr::null_mut(),
                dst_size: 0,
                event: ptr::null_mut(),
            };
            assert!(PJRT_Buffer_ToHostBuffer(ptr::addr_of_mut!(d2h_size_args).cast()).is_null());
            assert_eq!(d2h_size_args.dst_size, 16);

            let mut out_floats = [0.0_f32; 4];
            d2h_size_args.dst = out_floats.as_mut_ptr().cast();
            assert!(PJRT_Buffer_ToHostBuffer(ptr::addr_of_mut!(d2h_size_args).cast()).is_null());
            assert_eq!(out_floats, [2.0, 4.0, 6.0, 8.0]);

            let mut b_del_call = PJRT_Buffer_Delete_Args {
                struct_size: size_of::<PJRT_Buffer_Delete_Args>(),
                extension_start: ptr::null_mut(),
                buffer: out_buf_ptr,
            };
            assert!(PJRT_Buffer_Delete(ptr::addr_of_mut!(b_del_call).cast()).is_null());
            let mut b_is_del_call = PJRT_Buffer_IsDeleted_Args {
                struct_size: size_of::<PJRT_Buffer_IsDeleted_Args>(),
                extension_start: ptr::null_mut(),
                buffer: out_buf_ptr,
                is_deleted: false,
                pad: [0; 7],
            };
            assert!(PJRT_Buffer_IsDeleted(ptr::addr_of_mut!(b_is_del_call).cast()).is_null());
            assert!(b_is_del_call.is_deleted);

            drop(Box::from_raw(PJRT_Buffer_ToHostBuffer(
                ptr::addr_of_mut!(d2h_size_args).cast(),
            )));
            let deleted_inputs: [*const PJRT_Buffer; 2] = [out_buf_ptr, buf_in2];
            let deleted_inputs_ptr: *const *const PJRT_Buffer = deleted_inputs.as_ptr();
            exec_vtable_args.argument_lists = ptr::addr_of!(deleted_inputs_ptr);
            drop(Box::from_raw(PJRT_LoadedExecutable_Execute(
                ptr::addr_of_mut!(exec_vtable_args).cast(),
            )));

            let mut le_del_call = crate::pjrt_types::PJRT_LoadedExecutable_Delete_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_LoadedExecutable_Delete_Args>(),
                extension_start: ptr::null_mut(),
                executable: comp_args.executable,
            };
            assert!(PJRT_LoadedExecutable_Delete(ptr::addr_of_mut!(le_del_call).cast()).is_null());
            let mut le_is_del_call = crate::pjrt_types::PJRT_LoadedExecutable_IsDeleted_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_LoadedExecutable_IsDeleted_Args>(),
                extension_start: ptr::null_mut(),
                executable: comp_args.executable,
                is_deleted: false,
                pad: [0; 7],
            };
            assert!(
                PJRT_LoadedExecutable_IsDeleted(ptr::addr_of_mut!(le_is_del_call).cast()).is_null()
            );
            assert!(le_is_del_call.is_deleted);

            for b_del in [buf_in, buf_in2, out_buf_ptr] {
                let mut del_b_args = PJRT_Buffer_Destroy_Args {
                    struct_size: size_of::<PJRT_Buffer_Destroy_Args>(),
                    extension_start: ptr::null_mut(),
                    buffer: b_del,
                };
                assert!(PJRT_Buffer_Destroy(ptr::addr_of_mut!(del_b_args).cast()).is_null());
            }

            let mut del_exec_args = PJRT_LoadedExecutable_Destroy_Args {
                struct_size: size_of::<PJRT_LoadedExecutable_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                executable: comp_args.executable,
            };
            assert!(
                PJRT_LoadedExecutable_Destroy(ptr::addr_of_mut!(del_exec_args).cast()).is_null()
            );

            let mut destroy_client_args = PJRT_Client_Destroy_Args {
                struct_size: size_of::<PJRT_Client_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                client,
            };
            assert!(PJRT_Client_Destroy(ptr::addr_of_mut!(destroy_client_args).cast()).is_null());
        }
    }

    #[test]
    fn test_pjrt_executable_host_callbacks_spmd_and_tuple_optimized_hlo() {
        use crate::pjrt_types::PJRT_LoadedExecutable_Execute_Args;
        unsafe extern "C" fn ok_send_cb(
            chunk: *mut crate::pjrt_types::PJRT_Chunk,
            _err_fn: unsafe extern "C" fn(i32, *const std::ffi::c_char, usize) -> *mut PJRT_Error,
            _total: usize,
            _done: bool,
            user_arg: *mut std::ffi::c_void,
        ) -> *mut PJRT_Error {
            if !user_arg.is_null() {
                // SAFETY: `user_arg` points to a test `usize` counter.
                unsafe {
                    *user_arg.cast::<usize>() += 1;
                }
            }
            if !chunk.is_null() {
                // SAFETY: `chunk` is a valid `PJRT_Chunk*`.
                let c = unsafe { &*chunk };
                if let Some(del) = c.deleter {
                    // SAFETY: Invoking chunk deleter with owned `deleter_arg`.
                    unsafe {
                        del(c.data, c.deleter_arg);
                    }
                }
            }
            ptr::null_mut()
        }

        unsafe extern "C" fn fail_send_cb(
            chunk: *mut crate::pjrt_types::PJRT_Chunk,
            err_fn: unsafe extern "C" fn(i32, *const std::ffi::c_char, usize) -> *mut PJRT_Error,
            _total: usize,
            _done: bool,
            _user_arg: *mut std::ffi::c_void,
        ) -> *mut PJRT_Error {
            if !chunk.is_null() {
                // SAFETY: `chunk` is valid.
                let c = unsafe { &*chunk };
                if let Some(del) = c.deleter {
                    // SAFETY: Reclaiming owned `Vec<u8>`.
                    unsafe {
                        del(c.data, c.deleter_arg);
                    }
                }
            }
            let msg = b"custom_send_failure";
            // SAFETY: Calling callback error constructor with valid UTF-8 slice.
            unsafe { err_fn(2, msg.as_ptr().cast(), msg.len()) }
        }

        unsafe extern "C" fn ok_recv_cb(
            stream: *mut crate::pjrt_types::PJRT_CopyToDeviceStream,
            _user_arg: *mut std::ffi::c_void,
        ) {
            let vals = [10.0_f32, 20.0, 30.0, 40.0];
            let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            let mut boxed = Box::new(bytes);
            let data_ptr = boxed.as_mut_ptr().cast::<std::ffi::c_void>();
            let len = boxed.len();
            let del_arg = Box::into_raw(boxed).cast::<std::ffi::c_void>();
            let mut chunk = crate::pjrt_types::PJRT_Chunk {
                data: data_ptr,
                size: len,
                deleter: Some(free_vec_chunk_deleter),
                deleter_arg: del_arg,
            };
            let mut add_args = crate::pjrt_types::PJRT_CopyToDeviceStream_AddChunk_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_CopyToDeviceStream_AddChunk_Args>(),
                extension_start: ptr::null_mut(),
                stream,
                chunk: ptr::addr_of_mut!(chunk),
                transfer_complete: ptr::null_mut(),
            };
            // SAFETY: Streaming 16 bytes into `stream` and destroying completion event and stream.
            unsafe {
                assert!(
                    crate::pjrt_buffer_api::PJRT_CopyToDeviceStream_AddChunk(
                        ptr::addr_of_mut!(add_args).cast()
                    )
                    .is_null()
                );
                if !add_args.transfer_complete.is_null() {
                    drop(Box::from_raw(add_args.transfer_complete));
                }
                let mut del_stream = crate::pjrt_types::PJRT_CopyToDeviceStream_Destroy_Args {
                    struct_size: size_of::<crate::pjrt_types::PJRT_CopyToDeviceStream_Destroy_Args>(
                    ),
                    extension_start: ptr::null_mut(),
                    stream,
                };
                assert!(
                    crate::pjrt_buffer_api::PJRT_CopyToDeviceStream_Destroy(
                        ptr::addr_of_mut!(del_stream).cast()
                    )
                    .is_null()
                );
            }
        }

        // SAFETY: All FFI structures and pointers are stack/heap-allocated with valid sizes and lifetimes.
        unsafe {
            free_vec_chunk_deleter(ptr::null_mut(), ptr::null_mut());
            let err_empty = pjrt_send_callback_error_ctor(2, ptr::null(), 0);
            assert!(!err_empty.is_null());
            drop(Box::from_raw(err_empty));
            let err_zero_len = pjrt_send_callback_error_ctor(2, c"x".as_ptr(), 0);
            assert!(!err_zero_len.is_null());
            drop(Box::from_raw(err_zero_len));

            let base_empty_opts = crate::pjrt_types::PJRT_ExecuteOptions {
                struct_size: size_of::<crate::pjrt_types::PJRT_ExecuteOptions>(),
                extension_start: ptr::null_mut(),
                send_callbacks: ptr::null(),
                recv_callbacks: ptr::null(),
                num_send_ops: 0,
                num_recv_ops: 0,
                launch_id: 0,
                pad: 0,
                non_donatable_input_indices: ptr::null(),
                num_non_donatable_input_indices: 0,
                context: ptr::null_mut(),
            };
            assert!(invoke_pjrt_host_send_callback(&base_empty_opts, 0, 1, &[1, 2]).is_ok());
            assert!(invoke_pjrt_host_recv_callback(&base_empty_opts, 0, 1).is_ok());

            let non_null_zero_ops = crate::pjrt_types::PJRT_ExecuteOptions {
                send_callbacks: std::ptr::dangling::<*const crate::pjrt_types::PJRT_SendCallbackInfo>(
                ),
                recv_callbacks: std::ptr::dangling::<*const crate::pjrt_types::PJRT_RecvCallbackInfo>(
                ),
                num_send_ops: 0,
                num_recv_ops: 0,
                ..base_empty_opts
            };
            assert!(invoke_pjrt_host_send_callback(&non_null_zero_ops, 0, 1, &[1]).is_ok());
            assert!(invoke_pjrt_host_recv_callback(&non_null_zero_ops, 0, 1).is_ok());

            let null_send_row: *const crate::pjrt_types::PJRT_SendCallbackInfo = ptr::null();
            let null_recv_row: *const crate::pjrt_types::PJRT_RecvCallbackInfo = ptr::null();
            let null_row_opts = crate::pjrt_types::PJRT_ExecuteOptions {
                send_callbacks: ptr::addr_of!(null_send_row),
                recv_callbacks: ptr::addr_of!(null_recv_row),
                num_send_ops: 1,
                num_recv_ops: 1,
                ..base_empty_opts
            };
            assert!(invoke_pjrt_host_send_callback(&null_row_opts, 0, 1, &[1]).is_ok());
            assert!(invoke_pjrt_host_recv_callback(&null_row_opts, 0, 1).is_ok());

            let null_cb_send = crate::pjrt_types::PJRT_SendCallbackInfo {
                channel_id: 99,
                user_arg: ptr::null_mut(),
                send_callback: None,
                extension_start: ptr::null_mut(),
            };
            let null_cb_recv = crate::pjrt_types::PJRT_RecvCallbackInfo {
                channel_id: 99,
                user_arg: ptr::null_mut(),
                recv_callback: None,
                extension_start: ptr::null_mut(),
            };
            let null_cb_send_row = ptr::addr_of!(null_cb_send);
            let null_cb_recv_row = ptr::addr_of!(null_cb_recv);
            let null_cb_opts = crate::pjrt_types::PJRT_ExecuteOptions {
                send_callbacks: ptr::addr_of!(null_cb_send_row),
                recv_callbacks: ptr::addr_of!(null_cb_recv_row),
                num_send_ops: 1,
                num_recv_ops: 1,
                ..base_empty_opts
            };
            assert!(invoke_pjrt_host_send_callback(&null_cb_opts, 0, 1, &[1]).is_ok());
            assert!(invoke_pjrt_host_recv_callback(&null_cb_opts, 0, 1).is_ok());

            let mut send_counter = 0_usize;
            let live_send_info = crate::pjrt_types::PJRT_SendCallbackInfo {
                channel_id: 7,
                user_arg: ptr::addr_of_mut!(send_counter).cast(),
                send_callback: Some(ok_send_cb),
                extension_start: ptr::null_mut(),
            };
            let live_recv_info = crate::pjrt_types::PJRT_RecvCallbackInfo {
                channel_id: 8,
                user_arg: ptr::null_mut(),
                recv_callback: Some(ok_recv_cb),
                extension_start: ptr::null_mut(),
            };
            let live_send_row = ptr::addr_of!(live_send_info);
            let live_recv_row = ptr::addr_of!(live_recv_info);
            let live_cb_opts = crate::pjrt_types::PJRT_ExecuteOptions {
                send_callbacks: ptr::addr_of!(live_send_row),
                recv_callbacks: ptr::addr_of!(live_recv_row),
                num_send_ops: 1,
                num_recv_ops: 1,
                ..base_empty_opts
            };
            assert!(invoke_pjrt_host_send_callback(&live_cb_opts, 0, 7, &[1, 2, 3, 4]).is_ok());
            let mut no_user_send_info = live_send_info;
            no_user_send_info.user_arg = ptr::null_mut();
            let no_user_send_row = ptr::addr_of!(no_user_send_info);
            let no_user_opts = crate::pjrt_types::PJRT_ExecuteOptions {
                send_callbacks: ptr::addr_of!(no_user_send_row),
                ..live_cb_opts
            };
            assert!(invoke_pjrt_host_send_callback(&no_user_opts, 0, 7, &[1]).is_ok());
            assert_eq!(send_counter, 1);

            let mut create_args = crate::pjrt_types::PJRT_Client_Create_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_Client_Create_Args>(),
                extension_start: ptr::null_mut(),
                create_options: ptr::null(),
                num_options: 0,
                kv_get_callback: ptr::null(),
                kv_get_user_arg: ptr::null_mut(),
                kv_put_callback: None,
                kv_put_user_arg: ptr::null_mut(),
                client: ptr::null_mut(),
                kv_try_get_callback: ptr::null(),
                kv_try_get_user_arg: ptr::null_mut(),
            };
            assert!(
                crate::pjrt_client_api::PJRT_Client_Create(ptr::addr_of_mut!(create_args).cast())
                    .is_null()
            );
            let client = create_args.client;

            let host_ir = br"module @host_io {
  func.func @main(%arg0: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
    %tok0 = stablehlo.send %arg0 {channel_id = 7} : (tensor<4xf32>) -> tensor<4xf32>
    %rec = stablehlo.recv %tok0 {channel_id = 8} : (tensor<4xf32>) -> tensor<4xf32>
    func.return %arg0, %rec : tensor<4xf32>, tensor<4xf32>
  }
}";
            let prog = PJRT_Program {
                struct_size: size_of::<PJRT_Program>(),
                extension_start: ptr::null_mut(),
                code: host_ir.as_ptr().cast(),
                code_size: host_ir.len(),
                format: b"mlir".as_ptr().cast(),
                format_size: 4,
            };
            let mut comp_args = crate::pjrt_types::PJRT_Client_Compile_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_Client_Compile_Args>(),
                extension_start: ptr::null_mut(),
                client,
                program: ptr::addr_of!(prog),
                compile_options: ptr::null(),
                compile_options_size: 0,
                executable: ptr::null_mut(),
            };
            assert!(
                crate::pjrt_client_api::PJRT_Client_Compile(ptr::addr_of_mut!(comp_args).cast())
                    .is_null()
            );
            let loaded_exec = comp_args.executable;

            let mut get_ex = crate::pjrt_types::PJRT_LoadedExecutable_GetExecutable_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_LoadedExecutable_GetExecutable_Args>(
                ),
                extension_start: ptr::null_mut(),
                loaded_executable: loaded_exec,
                executable: ptr::null_mut(),
            };
            assert!(
                PJRT_LoadedExecutable_GetExecutable(ptr::addr_of_mut!(get_ex).cast()).is_null()
            );
            let mut opt_prog = PJRT_Program {
                struct_size: size_of::<PJRT_Program>(),
                extension_start: ptr::null_mut(),
                code: ptr::null(),
                code_size: 0,
                format: ptr::null(),
                format_size: 0,
            };
            let mut ex_opt = crate::pjrt_types::PJRT_Executable_OptimizedProgram_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_Executable_OptimizedProgram_Args>(),
                extension_start: ptr::null_mut(),
                executable: get_ex.executable,
                program: ptr::addr_of_mut!(opt_prog),
            };
            assert!(PJRT_Executable_OptimizedProgram(ptr::addr_of_mut!(ex_opt).cast()).is_null());
            assert!(opt_prog.code_size > 0);
            let mut del_base_ex = crate::pjrt_types::PJRT_Executable_Destroy_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_Executable_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                executable: get_ex.executable,
            };
            assert!(PJRT_Executable_Destroy(ptr::addr_of_mut!(del_base_ex).cast()).is_null());

            let cli_ref = &*client;
            let host_vals = [1.0_f32, 2.0, 3.0, 4.0];
            let dims = [4_i64];
            let mut dev_bufs = Vec::with_capacity(4);
            for &dev_p in cli_ref.device_ptrs.iter().take(4) {
                let mut h2d = crate::pjrt_types::PJRT_Client_BufferFromHostBuffer_Args {
                    struct_size: size_of::<crate::pjrt_types::PJRT_Client_BufferFromHostBuffer_Args>(
                    ),
                    extension_start: ptr::null_mut(),
                    client,
                    data: host_vals.as_ptr().cast(),
                    element_type: 11,
                    pad0: 0,
                    dims: dims.as_ptr(),
                    num_dims: 1,
                    byte_strides: ptr::null(),
                    num_byte_strides: 0,
                    host_buffer_semantics: 0,
                    pad1: 0,
                    device: dev_p,
                    memory: ptr::null_mut(),
                    device_layout: ptr::null(),
                    done_with_host_buffer: ptr::null_mut(),
                    out_buffer: ptr::null_mut(),
                };
                assert!(
                    crate::pjrt_client_api::PJRT_Client_BufferFromHostBuffer(
                        ptr::addr_of_mut!(h2d).cast()
                    )
                    .is_null()
                );
                dev_bufs.push(h2d.out_buffer);
            }
            let db0 = dev_bufs.first().copied().unwrap_or(ptr::null_mut());
            let db1 = dev_bufs.get(1).copied().unwrap_or(ptr::null_mut());
            let db2 = dev_bufs.get(2).copied().unwrap_or(ptr::null_mut());
            let db3 = dev_bufs.get(3).copied().unwrap_or(ptr::null_mut());
            let dev0_ptr = cli_ref
                .device_ptrs
                .first()
                .copied()
                .unwrap_or(ptr::null_mut());

            let null_buf_ptr: *const PJRT_Buffer = ptr::null();
            let null_arg_row = [null_buf_ptr];
            let null_arg_lists = [null_arg_row.as_ptr()];
            let mut out_row0 = [ptr::null_mut::<PJRT_Buffer>(); 2];
            let mut out_lists0 = [out_row0.as_mut_ptr()];
            let mut null_arg_exec = PJRT_LoadedExecutable_Execute_Args {
                struct_size: size_of::<PJRT_LoadedExecutable_Execute_Args>(),
                extension_start: ptr::null_mut(),
                executable: loaded_exec,
                options: ptr::addr_of!(base_empty_opts),
                argument_lists: null_arg_lists.as_ptr(),
                num_devices: 1,
                num_args: 1,
                output_lists: out_lists0.as_mut_ptr(),
                device_complete_events: ptr::null_mut(),
                execute_device: dev0_ptr,
            };
            let null_arg_err =
                PJRT_LoadedExecutable_Execute(ptr::addr_of_mut!(null_arg_exec).cast());
            assert!(!null_arg_err.is_null());
            drop(Box::from_raw(null_arg_err));

            let valid_arg_row0 = [db0.cast_const()];
            let valid_arg_lists0 = [valid_arg_row0.as_ptr()];
            let mut empty_opts_exec = PJRT_LoadedExecutable_Execute_Args {
                argument_lists: valid_arg_lists0.as_ptr(),
                ..null_arg_exec
            };
            assert!(
                PJRT_LoadedExecutable_Execute(ptr::addr_of_mut!(empty_opts_exec).cast()).is_null()
            );
            for b in out_row0 {
                crate::rust_ergonomic_api::libtpu_rs_buffer_destroy(b);
            }

            out_row0 = [ptr::null_mut(); 2];
            let mut recv_only_opts = live_cb_opts;
            recv_only_opts.num_send_ops = 0;
            let mut recv_only_exec = PJRT_LoadedExecutable_Execute_Args {
                options: ptr::addr_of!(recv_only_opts),
                ..empty_opts_exec
            };
            assert!(
                PJRT_LoadedExecutable_Execute(ptr::addr_of_mut!(recv_only_exec).cast()).is_null()
            );
            for b in out_row0 {
                crate::rust_ergonomic_api::libtpu_rs_buffer_destroy(b);
            }

            out_row0 = [ptr::null_mut(); 2];
            let mut live_cb_exec = PJRT_LoadedExecutable_Execute_Args {
                options: ptr::addr_of!(live_cb_opts),
                ..empty_opts_exec
            };
            assert!(
                PJRT_LoadedExecutable_Execute(ptr::addr_of_mut!(live_cb_exec).cast()).is_null()
            );
            for b in out_row0 {
                crate::rust_ergonomic_api::libtpu_rs_buffer_destroy(b);
            }

            let fail_send_info = crate::pjrt_types::PJRT_SendCallbackInfo {
                channel_id: 7,
                user_arg: ptr::null_mut(),
                send_callback: Some(fail_send_cb),
                extension_start: ptr::null_mut(),
            };
            let fail_send_row = ptr::addr_of!(fail_send_info);
            let fail_cb_opts = crate::pjrt_types::PJRT_ExecuteOptions {
                send_callbacks: ptr::addr_of!(fail_send_row),
                recv_callbacks: ptr::null(),
                num_send_ops: 1,
                num_recv_ops: 0,
                ..base_empty_opts
            };
            let mut fail_cb_exec = PJRT_LoadedExecutable_Execute_Args {
                options: ptr::addr_of!(fail_cb_opts),
                ..empty_opts_exec
            };
            let fail_cb_err = PJRT_LoadedExecutable_Execute(ptr::addr_of_mut!(fail_cb_exec).cast());
            assert!(!fail_cb_err.is_null());
            drop(Box::from_raw(fail_cb_err));

            let r0 = [db0.cast_const()];
            let r1 = [db1.cast_const()];
            let r2 = [db2.cast_const()];
            let r3 = [db3.cast_const()];
            let spmd_arg_ptrs = [r0.as_ptr(), r1.as_ptr(), r2.as_ptr(), r3.as_ptr()];
            let mut o0 = [ptr::null_mut::<PJRT_Buffer>(); 2];
            let mut o1 = [ptr::null_mut::<PJRT_Buffer>(); 2];
            let mut o2 = [ptr::null_mut::<PJRT_Buffer>(); 2];
            let mut o3 = [ptr::null_mut::<PJRT_Buffer>(); 2];
            let mut spmd_out_ptrs = [
                o0.as_mut_ptr(),
                o1.as_mut_ptr(),
                o2.as_mut_ptr(),
                o3.as_mut_ptr(),
            ];
            let mut spmd_events = [ptr::null_mut::<crate::pjrt_types::PJRT_Event>(); 4];

            let mut two_dev_exec = PJRT_LoadedExecutable_Execute_Args {
                struct_size: size_of::<PJRT_LoadedExecutable_Execute_Args>(),
                extension_start: ptr::null_mut(),
                executable: loaded_exec,
                options: ptr::null(),
                argument_lists: spmd_arg_ptrs.as_ptr(),
                num_devices: 2,
                num_args: 1,
                output_lists: spmd_out_ptrs.as_mut_ptr(),
                device_complete_events: ptr::null_mut(),
                execute_device: ptr::null_mut(),
            };
            assert!(
                PJRT_LoadedExecutable_Execute(ptr::addr_of_mut!(two_dev_exec).cast()).is_null()
            );
            for row in [&mut o0, &mut o1] {
                for b in row {
                    crate::rust_ergonomic_api::libtpu_rs_buffer_destroy(*b);
                    *b = ptr::null_mut();
                }
            }

            let mut four_dev_no_ev = PJRT_LoadedExecutable_Execute_Args {
                num_devices: 4,
                ..two_dev_exec
            };
            assert!(
                PJRT_LoadedExecutable_Execute(ptr::addr_of_mut!(four_dev_no_ev).cast()).is_null()
            );
            for row in [&mut o0, &mut o1, &mut o2, &mut o3] {
                for b in row {
                    crate::rust_ergonomic_api::libtpu_rs_buffer_destroy(*b);
                    *b = ptr::null_mut();
                }
            }

            let mut four_dev_with_ev = PJRT_LoadedExecutable_Execute_Args {
                device_complete_events: spmd_events.as_mut_ptr(),
                ..four_dev_no_ev
            };
            assert!(
                PJRT_LoadedExecutable_Execute(ptr::addr_of_mut!(four_dev_with_ev).cast()).is_null()
            );
            for row in [&mut o0, &mut o1, &mut o2, &mut o3] {
                for b in row {
                    crate::rust_ergonomic_api::libtpu_rs_buffer_destroy(*b);
                    *b = ptr::null_mut();
                }
            }
            for ev in spmd_events {
                if !ev.is_null() {
                    drop(Box::from_raw(ev));
                }
            }

            let mut del_first = crate::pjrt_types::PJRT_Buffer_Delete_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_Buffer_Delete_Args>(),
                extension_start: ptr::null_mut(),
                buffer: db0,
            };
            assert!(PJRT_Buffer_Delete(ptr::addr_of_mut!(del_first).cast()).is_null());
            let spmd_del_err =
                PJRT_LoadedExecutable_Execute(ptr::addr_of_mut!(four_dev_no_ev).cast());
            assert!(!spmd_del_err.is_null());
            drop(Box::from_raw(spmd_del_err));

            for b in dev_bufs {
                crate::rust_ergonomic_api::libtpu_rs_buffer_destroy(b);
            }
            let mut del_exec = PJRT_LoadedExecutable_Destroy_Args {
                struct_size: size_of::<PJRT_LoadedExecutable_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                executable: loaded_exec,
            };
            assert!(PJRT_LoadedExecutable_Destroy(ptr::addr_of_mut!(del_exec).cast()).is_null());

            // Zero-parameter MLIR (`func.func @main() -> tensor<4xf32>`): parameter layouts/memory
            // kinds report 0 parameters, and single-device + SPMD execute accept null/empty args.
            let zero_arg_mlir = b"module @zero_arg attributes { num_partitions = 4 : i64 } {\n  func.func @main() -> tensor<4xf32> {\n    %0 = stablehlo.iota dim = 0 : tensor<4xf32>\n    return %0 : tensor<4xf32>\n  }\n}\n";
            let zero_prog = PJRT_Program {
                struct_size: size_of::<PJRT_Program>(),
                extension_start: ptr::null_mut(),
                code: zero_arg_mlir.as_ptr().cast(),
                code_size: zero_arg_mlir.len(),
                format: b"mlir".as_ptr().cast(),
                format_size: 4,
            };
            let mut zero_comp = crate::pjrt_types::PJRT_Client_Compile_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_Client_Compile_Args>(),
                extension_start: ptr::null_mut(),
                client,
                program: ptr::addr_of!(zero_prog),
                compile_options: ptr::null(),
                compile_options_size: 0,
                executable: ptr::null_mut(),
            };
            assert!(
                crate::pjrt_client_api::PJRT_Client_Compile(ptr::addr_of_mut!(zero_comp).cast())
                    .is_null()
            );
            let zero_loaded = zero_comp.executable;
            let mut zero_get_ex = crate::pjrt_types::PJRT_LoadedExecutable_GetExecutable_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_LoadedExecutable_GetExecutable_Args>(
                ),
                extension_start: ptr::null_mut(),
                loaded_executable: zero_loaded,
                executable: ptr::null_mut(),
            };
            assert!(
                PJRT_LoadedExecutable_GetExecutable(ptr::addr_of_mut!(zero_get_ex).cast())
                    .is_null()
            );
            let mut zero_pmk = crate::pjrt_types::PJRT_Executable_ParameterMemoryKinds_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_Executable_ParameterMemoryKinds_Args>(
                ),
                extension_start: ptr::null_mut(),
                executable: zero_get_ex.executable,
                num_parameters: 99,
                memory_kinds: ptr::null(),
                memory_kind_sizes: ptr::null(),
            };
            assert!(
                PJRT_Executable_ParameterMemoryKinds(ptr::addr_of_mut!(zero_pmk).cast()).is_null()
            );
            assert_eq!(zero_pmk.num_parameters, 0);

            let mut z_out0 = [ptr::null_mut::<PJRT_Buffer>(); 1];
            let mut z_out1 = [ptr::null_mut::<PJRT_Buffer>(); 1];
            let mut z_out2 = [ptr::null_mut::<PJRT_Buffer>(); 1];
            let mut z_out3 = [ptr::null_mut::<PJRT_Buffer>(); 1];
            let mut z_out_rows = [
                z_out0.as_mut_ptr(),
                z_out1.as_mut_ptr(),
                z_out2.as_mut_ptr(),
                z_out3.as_mut_ptr(),
            ];
            let z_null_arg_rows = [ptr::null::<*const PJRT_Buffer>(); 4];
            let mut z_single = PJRT_LoadedExecutable_Execute_Args {
                struct_size: size_of::<PJRT_LoadedExecutable_Execute_Args>(),
                extension_start: ptr::null_mut(),
                executable: zero_loaded,
                options: ptr::null_mut(),
                argument_lists: ptr::null(),
                num_devices: 1,
                num_args: 0,
                output_lists: z_out_rows.as_mut_ptr(),
                device_complete_events: ptr::null_mut(),
                execute_device: dev0_ptr,
            };
            assert!(PJRT_LoadedExecutable_Execute(ptr::addr_of_mut!(z_single).cast()).is_null());
            crate::rust_ergonomic_api::libtpu_rs_buffer_destroy(z_out0[0]);
            z_out0[0] = ptr::null_mut();

            let mut z_two = PJRT_LoadedExecutable_Execute_Args {
                execute_device: ptr::null_mut(),
                num_devices: 2,
                ..z_single
            };
            assert!(PJRT_LoadedExecutable_Execute(ptr::addr_of_mut!(z_two).cast()).is_null());
            for row in [&mut z_out0, &mut z_out1] {
                crate::rust_ergonomic_api::libtpu_rs_buffer_destroy(row[0]);
                row[0] = ptr::null_mut();
            }

            let mut z_spmd = PJRT_LoadedExecutable_Execute_Args {
                argument_lists: z_null_arg_rows.as_ptr(),
                num_devices: 4,
                ..z_two
            };
            assert!(PJRT_LoadedExecutable_Execute(ptr::addr_of_mut!(z_spmd).cast()).is_null());
            for row in [&mut z_out0, &mut z_out1, &mut z_out2, &mut z_out3] {
                crate::rust_ergonomic_api::libtpu_rs_buffer_destroy(row[0]);
                row[0] = ptr::null_mut();
            }

            // Cover zero-arg single-device (both execute_device and num_devices=1) & SPMD num_args=0
            let mut z_single_dev = PJRT_LoadedExecutable_Execute_Args {
                argument_lists: ptr::null(),
                num_args: 0,
                num_devices: 1,
                execute_device: (&*zero_loaded)
                    .device_ptrs
                    .first()
                    .copied()
                    .unwrap_or(ptr::null_mut()),
                ..z_two
            };
            assert!(
                PJRT_LoadedExecutable_Execute(ptr::addr_of_mut!(z_single_dev).cast()).is_null()
            );
            crate::rust_ergonomic_api::libtpu_rs_buffer_destroy(z_out0[0]);
            z_out0[0] = ptr::null_mut();

            let mut z_one_null = PJRT_LoadedExecutable_Execute_Args {
                argument_lists: ptr::null(),
                num_args: 0,
                num_devices: 1,
                ..z_two
            };
            assert!(PJRT_LoadedExecutable_Execute(ptr::addr_of_mut!(z_one_null).cast()).is_null());
            crate::rust_ergonomic_api::libtpu_rs_buffer_destroy(z_out0[0]);
            z_out0[0] = ptr::null_mut();

            let mut z_spmd_null_args = PJRT_LoadedExecutable_Execute_Args {
                argument_lists: ptr::null(),
                num_args: 0,
                num_devices: 4,
                ..z_two
            };
            assert!(
                PJRT_LoadedExecutable_Execute(ptr::addr_of_mut!(z_spmd_null_args).cast()).is_null()
            );
            for row in [&mut z_out0, &mut z_out1, &mut z_out2, &mut z_out3] {
                crate::rust_ergonomic_api::libtpu_rs_buffer_destroy(row[0]);
                row[0] = ptr::null_mut();
            }

            // Cover num_args > 0 && argument_lists.is_null() no-op early return & SPMD null row_ptr
            let spmd_explicit_mlir = br#"module @spmd attributes {mhlo.num_partitions = 4 : i32} {
              func.func @main(%arg0: tensor<4x2xf32> {mhlo.sharding = "{devices=[4,1]<=[4]}"}) -> (tensor<4x2xf32> {mhlo.sharding = "{devices=[4,1]<=[4]}"}) {
                %0 = stablehlo.add %arg0, %arg0 : tensor<4x2xf32>
                return %0 : tensor<4x2xf32>
              }
            }"#;
            let mut spmd_prog_desc = crate::pjrt_types::PJRT_Program {
                struct_size: size_of::<crate::pjrt_types::PJRT_Program>(),
                extension_start: ptr::null_mut(),
                code: spmd_explicit_mlir
                    .as_ptr()
                    .cast::<std::ffi::c_char>()
                    .cast_mut(),
                code_size: spmd_explicit_mlir.len(),
                format: c"mlir".as_ptr(),
                format_size: 4,
            };
            let mut aot_null_topo = crate::pjrt_types::PJRT_Compile_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_Compile_Args>(),
                extension_start: ptr::null_mut(),
                topology: ptr::null(),
                program: ptr::addr_of!(spmd_prog_desc),
                compile_options: ptr::null(),
                compile_options_size: 0,
                client: ptr::null_mut(),
                executable: ptr::null_mut(),
            };
            assert!(crate::PJRT_Compile(ptr::addr_of_mut!(aot_null_topo).cast()).is_null());
            let mut opt_q = crate::pjrt_types::PJRT_Executable_OptimizedProgram_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_Executable_OptimizedProgram_Args>(),
                extension_start: ptr::null_mut(),
                executable: aot_null_topo.executable,
                program: ptr::addr_of_mut!(spmd_prog_desc),
            };
            spmd_prog_desc.code = ptr::null_mut();
            spmd_prog_desc.code_size = 0;
            assert!(
                crate::PJRT_Executable_OptimizedProgram(ptr::addr_of_mut!(opt_q).cast()).is_null()
            );
            let mut opt_buf = vec![0_u8; spmd_prog_desc.code_size];
            spmd_prog_desc.code = opt_buf.as_mut_ptr().cast();
            opt_q.program = ptr::addr_of_mut!(spmd_prog_desc);
            assert!(
                crate::PJRT_Executable_OptimizedProgram(ptr::addr_of_mut!(opt_q).cast()).is_null()
            );
            let mut del_aot = crate::pjrt_types::PJRT_Executable_Destroy_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_Executable_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                executable: aot_null_topo.executable,
            };
            assert!(PJRT_Executable_Destroy(ptr::addr_of_mut!(del_aot).cast()).is_null());

            // Cover PJRT_Compile with non-empty compilation_target (Mosaic) + TopologyDescription 1D/2D/3D
            for topo_str in ["v6e:4", "v6e=2x2", "v5p_2x2x2", "v4:none"] {
                let mut tc = crate::pjrt_types::PJRT_TopologyDescription_Create_Args {
                    struct_size: size_of::<crate::pjrt_types::PJRT_TopologyDescription_Create_Args>(
                    ),
                    extension_start: ptr::null_mut(),
                    topology_name: topo_str.as_ptr().cast(),
                    topology_name_size: topo_str.len(),
                    create_options: ptr::null(),
                    num_options: 0,
                    topology: ptr::null_mut(),
                };
                assert!(
                    crate::PJRT_TopologyDescription_Create(ptr::addr_of_mut!(tc).cast()).is_null()
                );
                let mosaic_src = br#"module @m attributes {tpu.compilation_target = "v6e"} { func.func @main(%a: tensor<4xf32>) -> tensor<4xf32> { %0 = stablehlo.custom_call @tpu_custom_call(%a) {backend_config = "v6e"} : (tensor<4xf32>) -> tensor<4xf32> return %0 : tensor<4xf32> } }"#;
                let m_prog = crate::pjrt_types::PJRT_Program {
                    struct_size: size_of::<crate::pjrt_types::PJRT_Program>(),
                    extension_start: ptr::null_mut(),
                    code: mosaic_src.as_ptr().cast::<std::ffi::c_char>().cast_mut(),
                    code_size: mosaic_src.len(),
                    format: c"mlir".as_ptr(),
                    format_size: 4,
                };
                let mut aot_m = crate::pjrt_types::PJRT_Compile_Args {
                    struct_size: size_of::<crate::pjrt_types::PJRT_Compile_Args>(),
                    extension_start: ptr::null_mut(),
                    topology: tc.topology,
                    program: ptr::addr_of!(m_prog),
                    compile_options: ptr::null(),
                    compile_options_size: 0,
                    client: ptr::null_mut(),
                    executable: ptr::null_mut(),
                };
                assert!(crate::PJRT_Compile(ptr::addr_of_mut!(aot_m).cast()).is_null());
                let mut del_m = crate::pjrt_types::PJRT_Executable_Destroy_Args {
                    struct_size: size_of::<crate::pjrt_types::PJRT_Executable_Destroy_Args>(),
                    extension_start: ptr::null_mut(),
                    executable: aot_m.executable,
                };
                assert!(PJRT_Executable_Destroy(ptr::addr_of_mut!(del_m).cast()).is_null());
                let mut td = crate::pjrt_types::PJRT_TopologyDescription_Destroy_Args {
                    struct_size: size_of::<crate::pjrt_types::PJRT_TopologyDescription_Destroy_Args>(
                    ),
                    extension_start: ptr::null_mut(),
                    topology: tc.topology,
                };
                assert!(
                    crate::PJRT_TopologyDescription_Destroy(ptr::addr_of_mut!(td).cast()).is_null()
                );
            }

            // Cover core_shape_to_xla_proto edge cases (mismatched m2m, rank 0, multi-tile, Strides)
            let sh_mismatch_m2m = libtpu_core::types::Shape {
                element_type: libtpu_core::types::ElementType::Pred,
                dims: vec![4, 4],
                dynamic_dims: vec![false, false],
                layout: libtpu_core::types::MemoryLayout::Tiled {
                    minor_to_major: vec![0],
                    tile_dims: vec![8, 128, 4, 1],
                    tile_dim_sizes: vec![2, 2],
                },
            };
            assert_eq!(
                core_shape_to_xla_proto(&sh_mismatch_m2m)
                    .layout
                    .as_ref()
                    .map_or(0, |l| l.tiles.len()),
                2
            );
            let sh_empty_tiles = libtpu_core::types::Shape {
                element_type: libtpu_core::types::ElementType::F32,
                dims: vec![4, 4],
                dynamic_dims: vec![false, false],
                layout: libtpu_core::types::MemoryLayout::Tiled {
                    minor_to_major: vec![1, 0],
                    tile_dims: Vec::new(),
                    tile_dim_sizes: Vec::new(),
                },
            };
            assert!(
                core_shape_to_xla_proto(&sh_empty_tiles)
                    .layout
                    .as_ref()
                    .is_some_and(|l| l.tiles.is_empty())
            );
            let sh_scalar = libtpu_core::types::Shape {
                element_type: libtpu_core::types::ElementType::F32,
                dims: Vec::new(),
                dynamic_dims: Vec::new(),
                layout: libtpu_core::types::MemoryLayout::Tiled {
                    minor_to_major: Vec::new(),
                    tile_dims: vec![128],
                    tile_dim_sizes: vec![1],
                },
            };
            assert!(
                core_shape_to_xla_proto(&sh_scalar)
                    .layout
                    .as_ref()
                    .is_some_and(|l| l.tiles.is_empty())
            );
            let sh_strides = libtpu_core::types::Shape {
                element_type: libtpu_core::types::ElementType::F32,
                dims: vec![2, 3],
                dynamic_dims: vec![false, false],
                layout: libtpu_core::types::MemoryLayout::Strides {
                    byte_strides: vec![12, 4],
                },
            };
            assert!(
                core_shape_to_xla_proto(&sh_strides)
                    .layout
                    .as_ref()
                    .is_some_and(|l| l.tiles.is_empty())
            );
            let sh_bf16 = libtpu_core::types::Shape {
                element_type: libtpu_core::types::ElementType::Bf16,
                dims: vec![16, 16],
                dynamic_dims: vec![false, false],
                layout: libtpu_core::types::MemoryLayout::default_tpu_tiled(2),
            };
            let bf16_proto = core_shape_to_xla_proto(&sh_bf16);
            assert_eq!(bf16_proto.element_type, 16);
            assert!(bf16_proto.layout.is_some());
            let sh_tup_non_arr = libtpu_core::types::Shape {
                element_type: libtpu_core::types::ElementType::Tuple,
                dims: Vec::new(),
                dynamic_dims: Vec::new(),
                layout: libtpu_core::types::MemoryLayout::default_tpu_tiled(0),
            };
            let tup_proto = core_shape_to_xla_proto(&sh_tup_non_arr);
            assert_eq!(tup_proto.element_type, 13);
            assert!(tup_proto.layout.is_none());

            // Cover handle_loaded_executable_execute num_args > 0 && argument_lists.is_null() and SPMD null row_ptr
            let one_arg_mlir = br"module @m { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { return %x : tensor<4xf32> } }";
            let oa_prog = crate::pjrt_types::PJRT_Program {
                struct_size: size_of::<crate::pjrt_types::PJRT_Program>(),
                extension_start: ptr::null_mut(),
                code: one_arg_mlir.as_ptr().cast::<std::ffi::c_char>().cast_mut(),
                code_size: one_arg_mlir.len(),
                format: c"mlir".as_ptr(),
                format_size: 4,
            };
            let mut oa_comp = crate::pjrt_types::PJRT_Client_Compile_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_Client_Compile_Args>(),
                extension_start: ptr::null_mut(),
                client,
                program: ptr::addr_of!(oa_prog),
                compile_options: ptr::null(),
                compile_options_size: 0,
                executable: ptr::null_mut(),
            };
            assert!(crate::PJRT_Client_Compile(ptr::addr_of_mut!(oa_comp).cast()).is_null());
            let mut oa_noop = PJRT_LoadedExecutable_Execute_Args {
                struct_size: size_of::<PJRT_LoadedExecutable_Execute_Args>(),
                extension_start: ptr::null_mut(),
                executable: oa_comp.executable,
                options: ptr::null_mut(),
                argument_lists: ptr::null(),
                num_devices: 1,
                num_args: 1,
                output_lists: z_out_rows.as_ptr(),
                device_complete_events: ptr::null_mut(),
                execute_device: ptr::null_mut(),
            };
            assert!(PJRT_LoadedExecutable_Execute(ptr::addr_of_mut!(oa_noop).cast()).is_null());
            let spmd_null_rows: [*const *const PJRT_Buffer; 4] = [ptr::null(); 4];
            let mut oa_spmd_null_row = PJRT_LoadedExecutable_Execute_Args {
                argument_lists: spmd_null_rows.as_ptr(),
                num_devices: 4,
                num_args: 1,
                ..oa_noop
            };
            let err_null_row =
                PJRT_LoadedExecutable_Execute(ptr::addr_of_mut!(oa_spmd_null_row).cast());
            assert!(!err_null_row.is_null());
            drop(Box::from_raw(err_null_row));
            let mut del_oa = PJRT_LoadedExecutable_Destroy_Args {
                struct_size: size_of::<PJRT_LoadedExecutable_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                executable: oa_comp.executable,
            };
            assert!(PJRT_LoadedExecutable_Destroy(ptr::addr_of_mut!(del_oa).cast()).is_null());

            let mut del_z_ex = crate::pjrt_types::PJRT_Executable_Destroy_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_Executable_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                executable: zero_get_ex.executable,
            };
            assert!(PJRT_Executable_Destroy(ptr::addr_of_mut!(del_z_ex).cast()).is_null());
            let mut del_z_le = PJRT_LoadedExecutable_Destroy_Args {
                struct_size: size_of::<PJRT_LoadedExecutable_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                executable: zero_loaded,
            };
            assert!(PJRT_LoadedExecutable_Destroy(ptr::addr_of_mut!(del_z_le).cast()).is_null());

            let mut destroy_cli = PJRT_Client_Destroy_Args {
                struct_size: size_of::<PJRT_Client_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                client,
            };
            assert!(PJRT_Client_Destroy(ptr::addr_of_mut!(destroy_cli).cast()).is_null());
        }
    }

    #[test]
    fn test_phase3_zero_copy_buffer_donation_handle_slabs_strided_h2d_and_tf_ordinal() {
        // SAFETY: Exercising PJRT C ABI buffer donation, non_donatable_input_indices, conflict errors,
        // thread-local slab pooling, 2D strided H2D gather, and 4-chip TfTpuOrdinalSelector.
        unsafe {
            let mut create_args = PJRT_Client_Create_Args {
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
            assert!(PJRT_Client_Create(ptr::addr_of_mut!(create_args).cast()).is_null());
            let client = create_args.client;
            assert!(!client.is_null());
            let dev0 = (&*client)
                .addressable_device_ptrs
                .first()
                .copied()
                .unwrap_or(ptr::null_mut());

            // 1. Compile StableHLO with `tf.aliasing_output = 0 : i32` and `jax.buffer_donor = true`
            let mlir_donate = br"
module @adamw_donate {
  func.func @main(%param: tensor<4xf32> {tf.aliasing_output = 0 : i32}, %grad: tensor<4xf32> {jax.buffer_donor = true}) -> (tensor<4xf32>, tensor<4xf32>) {
    %p_next = stablehlo.subtract %param, %grad : tensor<4xf32>
    %g_sq = stablehlo.multiply %grad, %grad : tensor<4xf32>
    return %p_next, %g_sq : tensor<4xf32>, tensor<4xf32>
  }
}
";
            let prog = PJRT_Program {
                struct_size: size_of::<PJRT_Program>(),
                extension_start: ptr::null_mut(),
                code: mlir_donate.as_ptr().cast::<c_char>(),
                code_size: mlir_donate.len(),
                format: c"mlir".as_ptr(),
                format_size: 4,
            };
            let mut comp_args = crate::pjrt_types::PJRT_Client_Compile_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_Client_Compile_Args>(),
                extension_start: ptr::null_mut(),
                client,
                program: ptr::addr_of!(prog),
                compile_options: ptr::null(),
                compile_options_size: 0,
                executable: ptr::null_mut(),
            };
            let compiler_lock = crate::TEST_GLOBAL_COMPILER_LOCK.lock();
            assert!(crate::PJRT_Client_Compile(ptr::addr_of_mut!(comp_args).cast()).is_null());
            let loaded = comp_args.executable;
            assert!(!loaded.is_null());
            assert_eq!((*loaded).inner.executable.program.buffer_donations.len(), 2);

            // Re-compile identical program to verify `TfnpdExecutableCache` hit
            let (hits_before, _, _) =
                libtpu_core::runtime_state::global_shared_runtime_state().executable_cache_stats();
            let mut comp_cached = comp_args;
            comp_cached.executable = ptr::null_mut();
            assert!(crate::PJRT_Client_Compile(ptr::addr_of_mut!(comp_cached).cast()).is_null());
            let (hits_after, _, _) =
                libtpu_core::runtime_state::global_shared_runtime_state().executable_cache_stats();
            drop(compiler_lock);
            assert!(hits_after > hits_before);
            let mut del_cached = PJRT_LoadedExecutable_Destroy_Args {
                struct_size: size_of::<PJRT_LoadedExecutable_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                executable: comp_cached.executable,
            };
            assert!(PJRT_LoadedExecutable_Destroy(ptr::addr_of_mut!(del_cached).cast()).is_null());

            let dims = [4_i64];
            let p_vals = [10.0_f32, 20.0, 30.0, 40.0];
            let g_vals = [1.0_f32, 2.0, 3.0, 4.0];
            let mut b0: *mut PJRT_Buffer = ptr::null_mut();
            let mut b1: *mut PJRT_Buffer = ptr::null_mut();
            assert_eq!(
                crate::libtpu_rs_buffer_from_host(
                    client,
                    0,
                    11,
                    dims.as_ptr(),
                    1,
                    p_vals.as_ptr().cast::<u8>(),
                    16,
                    ptr::addr_of_mut!(b0),
                )
                .code,
                0
            );
            assert_eq!(
                crate::libtpu_rs_buffer_from_host(
                    client,
                    0,
                    11,
                    dims.as_ptr(),
                    1,
                    g_vals.as_ptr().cast::<u8>(),
                    16,
                    ptr::addr_of_mut!(b1),
                )
                .code,
                0
            );
            let orig_b0_addr = (*b0).inner.address;
            let orig_b1_addr = (*b1).inner.address;

            // Execute with `non_donatable_input_indices = [0, 1]` -> neither buffer is donated!
            let non_donatable = [0_i64, 1_i64];
            let exec_opts = crate::pjrt_types::PJRT_ExecuteOptions {
                struct_size: size_of::<crate::pjrt_types::PJRT_ExecuteOptions>(),
                extension_start: ptr::null_mut(),
                send_callbacks: ptr::null(),
                recv_callbacks: ptr::null(),
                num_send_ops: 0,
                num_recv_ops: 0,
                launch_id: 1,
                pad: 0,
                non_donatable_input_indices: non_donatable.as_ptr(),
                num_non_donatable_input_indices: non_donatable.len(),
                context: ptr::null_mut(),
            };
            let in_row: [*const PJRT_Buffer; 2] = [b0, b1];
            let in_lists: [*const *const PJRT_Buffer; 1] = [in_row.as_ptr()];
            let mut out_row: [*mut PJRT_Buffer; 2] = [ptr::null_mut(); 2];
            let out_lists: [*mut *mut PJRT_Buffer; 1] = [out_row.as_mut_ptr()];
            let mut ev_out: *mut crate::pjrt_types::PJRT_Event = ptr::null_mut();
            let mut exec_args = crate::pjrt_types::PJRT_LoadedExecutable_Execute_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_LoadedExecutable_Execute_Args>(),
                extension_start: ptr::null_mut(),
                executable: loaded,
                options: ptr::addr_of!(exec_opts),
                argument_lists: in_lists.as_ptr(),
                num_devices: 1,
                num_args: 2,
                output_lists: out_lists.as_ptr(),
                device_complete_events: ptr::addr_of_mut!(ev_out),
                execute_device: dev0,
            };
            assert!(PJRT_LoadedExecutable_Execute(ptr::addr_of_mut!(exec_args).cast()).is_null());
            assert!(!(*b0).inner.is_deleted());
            assert!(!(*b1).inner.is_deleted());
            assert_ne!((*out_row[0]).inner.address, orig_b0_addr);
            crate::libtpu_rs_buffer_destroy(out_row[0]);
            crate::libtpu_rs_buffer_destroy(out_row[1]);
            let mut ev_del = crate::pjrt_types::PJRT_Event_Destroy_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_Event_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                event: ev_out,
            };
            assert!(crate::PJRT_Event_Destroy(ptr::addr_of_mut!(ev_del).cast()).is_null());
            let (pooled_bufs, pooled_evs) = crate::pjrt_helpers::pooled_handle_slab_counts();
            assert!(pooled_bufs >= 2);
            assert!(pooled_evs >= 1);

            // Execute WITHOUT `non_donatable_input_indices` -> zero-copy in-place donation!
            exec_args.options = ptr::null();
            out_row = [ptr::null_mut(); 2];
            ev_out = ptr::null_mut();
            assert!(PJRT_LoadedExecutable_Execute(ptr::addr_of_mut!(exec_args).cast()).is_null());
            assert!((*b0).inner.is_deleted());
            assert!((*b1).inner.is_deleted());
            assert_eq!((*out_row[0]).inner.address, orig_b0_addr);
            assert_eq!((*out_row[1]).inner.address, orig_b1_addr);
            let mut host_out0 = [0.0_f32; 4];
            assert_eq!(
                crate::libtpu_rs_buffer_to_host(
                    out_row[0],
                    host_out0.as_mut_ptr().cast::<u8>(),
                    16,
                )
                .code,
                0
            );
            assert_eq!(host_out0, [9.0_f32, 18.0, 27.0, 36.0]);

            // Re-executing with already-deleted `b0` must return `BufferDonationAliasConflict`!
            let mut conflict_out: [*mut PJRT_Buffer; 2] = [ptr::null_mut(); 2];
            let conflict_lists: [*mut *mut PJRT_Buffer; 1] = [conflict_out.as_mut_ptr()];
            exec_args.output_lists = conflict_lists.as_ptr();
            exec_args.device_complete_events = ptr::null_mut();
            let conflict_err = PJRT_LoadedExecutable_Execute(ptr::addr_of_mut!(exec_args).cast());
            assert!(!conflict_err.is_null());
            assert!(
                (*conflict_err)
                    .error
                    .to_string()
                    .contains("Buffer donation alias conflict")
            );
            drop(Box::from_raw(conflict_err));

            crate::libtpu_rs_buffer_destroy(b0);
            crate::libtpu_rs_buffer_destroy(b1);
            crate::libtpu_rs_buffer_destroy(out_row[0]);
            crate::libtpu_rs_buffer_destroy(out_row[1]);
            ev_del.event = ev_out;
            assert!(crate::PJRT_Event_Destroy(ptr::addr_of_mut!(ev_del).cast()).is_null());

            // 2. Strided 2D transpose (`[4, 16]`) and column-slice (`[16, 8]`) H2D gather fast paths
            let mat_4x4: [f32; 16] = [
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0,
                16.0,
            ];
            let dims_2d = [4_i64, 4_i64];
            let transpose_strides = [4_i64, 16_i64];
            let mut h2d_args = crate::pjrt_types::PJRT_Client_BufferFromHostBuffer_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_Client_BufferFromHostBuffer_Args>(),
                extension_start: ptr::null_mut(),
                client,
                data: mat_4x4.as_ptr().cast(),
                element_type: 11, // F32
                pad0: 0,
                dims: dims_2d.as_ptr(),
                num_dims: 2,
                byte_strides: transpose_strides.as_ptr(),
                num_byte_strides: 2,
                host_buffer_semantics: 0,
                pad1: 0,
                device: dev0,
                memory: ptr::null_mut(),
                device_layout: ptr::null_mut(),
                done_with_host_buffer: ptr::null_mut(),
                out_buffer: ptr::null_mut(),
            };
            assert!(
                crate::PJRT_Client_BufferFromHostBuffer(ptr::addr_of_mut!(h2d_args).cast())
                    .is_null()
            );
            let mut transposed = [0.0_f32; 16];
            assert_eq!(
                crate::libtpu_rs_buffer_to_host(
                    h2d_args.out_buffer,
                    transposed.as_mut_ptr().cast::<u8>(),
                    64,
                )
                .code,
                0
            );
            assert_eq!(transposed[0], 1.0);
            assert_eq!(transposed[1], 5.0);
            assert_eq!(transposed[2], 9.0);
            assert_eq!(transposed[3], 13.0);
            crate::libtpu_rs_buffer_destroy(h2d_args.out_buffer);

            // 3. TensorFlow `TfTpuOrdinalSelector_Create(..., -1)` auto-detecting all host TPU cores
            let mut selector: *mut crate::TfTpuOrdinalSelector = ptr::null_mut();
            crate::legacy_tf_api::TfTpuOrdinalSelector_Create(ptr::addr_of_mut!(selector), -1);
            assert!(!selector.is_null());
            let mut seen_ordinals = std::collections::BTreeSet::new();
            for _ in 0..4 {
                let mut seed: u64 = 0;
                let mut ord_out: i64 = 0;
                let ord = crate::legacy_tf_api::TfTpuOrdinalSelector_GetOrdinal(
                    selector,
                    ptr::addr_of_mut!(seed),
                    ptr::addr_of_mut!(ord_out),
                );
                seen_ordinals.insert(ord);
            }
            assert!(seen_ordinals.len() >= 2);
            crate::legacy_tf_api::TfTpuOrdinalSelector_Destroy(selector);

            let mut del_exec = PJRT_LoadedExecutable_Destroy_Args {
                struct_size: size_of::<PJRT_LoadedExecutable_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                executable: loaded,
            };
            assert!(PJRT_LoadedExecutable_Destroy(ptr::addr_of_mut!(del_exec).cast()).is_null());
            let mut destroy_cli = PJRT_Client_Destroy_Args {
                struct_size: size_of::<PJRT_Client_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                client,
            };
            assert!(PJRT_Client_Destroy(ptr::addr_of_mut!(destroy_cli).cast()).is_null());
        }
    }

    /// Verifies `extract_non_donatable_indices` boundary branches and `execute_multi_device_spmd` null-buffer rejection.
    #[test]
    fn test_extract_non_donatable_and_spmd_null_buffer_branches() {
        use crate::pjrt_types::{PJRT_ExecuteOptions, PJRT_LoadedExecutable_Execute_Args};
        // SAFETY: Valid stack `PJRT_ExecuteOptions` pointers and test C-API handles.
        unsafe {
            let opts_small = PJRT_ExecuteOptions {
                struct_size: 8,
                extension_start: ptr::null_mut(),
                send_callbacks: ptr::null(),
                recv_callbacks: ptr::null(),
                num_send_ops: 0,
                num_recv_ops: 0,
                launch_id: 0,
                pad: 0,
                non_donatable_input_indices: ptr::null(),
                num_non_donatable_input_indices: 0,
                context: ptr::null_mut(),
            };
            assert!(extract_non_donatable_indices(ptr::addr_of!(opts_small)).is_empty());

            let raw_indices = [-1_i64, 2_i64];
            let mut opts_zero_len = opts_small;
            opts_zero_len.struct_size = size_of::<PJRT_ExecuteOptions>();
            opts_zero_len.non_donatable_input_indices = raw_indices.as_ptr();
            opts_zero_len.num_non_donatable_input_indices = 0;
            assert!(extract_non_donatable_indices(ptr::addr_of!(opts_zero_len)).is_empty());

            opts_zero_len.num_non_donatable_input_indices = raw_indices.len();
            assert_eq!(
                extract_non_donatable_indices(ptr::addr_of!(opts_zero_len)).as_slice(),
                &[2_usize]
            );

            // Multi-device SPMD execution with a null input buffer pointer inside `argument_lists`
            let cfg_opt = CString::new("chips_per_host_bounds").unwrap_or_default();
            let cfg_val = CString::new("2,1,1").unwrap_or_default();
            let create_opt = crate::pjrt_types::PJRT_NamedValue {
                struct_size: size_of::<crate::pjrt_types::PJRT_NamedValue>(),
                extension_start: ptr::null_mut(),
                name: cfg_opt.as_ptr(),
                name_size: cfg_opt.as_bytes().len(),
                value_type_and_pad: 0,
                value_payload: cfg_val.as_ptr() as usize,
                value_size: cfg_val.as_bytes().len(),
            };
            let mut cli_args = PJRT_Client_Create_Args {
                struct_size: size_of::<PJRT_Client_Create_Args>(),
                extension_start: ptr::null_mut(),
                create_options: ptr::addr_of!(create_opt).cast(),
                num_options: 1,
                kv_get_callback: ptr::null(),
                kv_get_user_arg: ptr::null_mut(),
                kv_put_callback: None,
                kv_put_user_arg: ptr::null_mut(),
                client: ptr::null_mut(),
                kv_try_get_callback: ptr::null(),
                kv_try_get_user_arg: ptr::null_mut(),
            };
            assert!(PJRT_Client_Create(ptr::addr_of_mut!(cli_args).cast()).is_null());
            let client = cli_args.client;
            let mlir = b"module { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { return %x : tensor<4xf32> } }";
            let fmt = b"mlir";
            let prog = crate::pjrt_types::PJRT_Program {
                struct_size: size_of::<crate::pjrt_types::PJRT_Program>(),
                extension_start: ptr::null_mut(),
                code: mlir.as_ptr().cast::<std::ffi::c_char>().cast_mut(),
                code_size: mlir.len(),
                format: fmt.as_ptr().cast::<std::ffi::c_char>(),
                format_size: fmt.len(),
            };
            let mut comp_args = PJRT_Client_Compile_Args {
                struct_size: size_of::<PJRT_Client_Compile_Args>(),
                extension_start: ptr::null_mut(),
                client,
                program: ptr::addr_of!(prog),
                compile_options: ptr::null(),
                compile_options_size: 0,
                executable: ptr::null_mut(),
            };
            assert!(PJRT_Client_Compile(ptr::addr_of_mut!(comp_args).cast()).is_null());
            let loaded = comp_args.executable;
            let n_devs = (*loaded).device_ptrs.len();
            let null_arg_row: [*const PJRT_Buffer; 1] = [ptr::null()];
            let arg_rows: Vec<*const *const PJRT_Buffer> = vec![null_arg_row.as_ptr(); n_devs];
            let mut out_slots: Vec<[*mut PJRT_Buffer; 1]> = vec![[ptr::null_mut()]; n_devs];
            let mut out_rows: Vec<*mut *mut PJRT_Buffer> =
                out_slots.iter_mut().map(|r| r.as_mut_ptr()).collect();
            let mut exec_args = PJRT_LoadedExecutable_Execute_Args {
                struct_size: size_of::<PJRT_LoadedExecutable_Execute_Args>(),
                extension_start: ptr::null_mut(),
                executable: loaded,
                options: ptr::null_mut(),
                argument_lists: arg_rows.as_ptr(),
                num_devices: n_devs,
                num_args: 1,
                output_lists: out_rows.as_mut_ptr(),
                device_complete_events: ptr::null_mut(),
                execute_device: ptr::null_mut(),
            };
            let err_ptr = PJRT_LoadedExecutable_Execute(ptr::addr_of_mut!(exec_args).cast());
            assert!(!err_ptr.is_null());
            drop(Box::from_raw(err_ptr));

            // Subset multi-device (`1 < num_devices < addressable_devices.len()`) with non-null `device_complete_events`
            let mut sub_ev_ptrs: [*mut crate::pjrt_types::PJRT_Event; 2] = [ptr::null_mut(); 2];
            exec_args.num_devices = 2;
            exec_args.device_complete_events = sub_ev_ptrs.as_mut_ptr();
            let sub_err = PJRT_LoadedExecutable_Execute(ptr::addr_of_mut!(exec_args).cast());
            assert!(!sub_err.is_null());
            drop(Box::from_raw(sub_err));

            let mut del_exec = PJRT_LoadedExecutable_Destroy_Args {
                struct_size: size_of::<PJRT_LoadedExecutable_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                executable: loaded,
            };
            assert!(PJRT_LoadedExecutable_Destroy(ptr::addr_of_mut!(del_exec).cast()).is_null());
            let mut destroy_cli = PJRT_Client_Destroy_Args {
                struct_size: size_of::<PJRT_Client_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                client,
            };
            assert!(PJRT_Client_Destroy(ptr::addr_of_mut!(destroy_cli).cast()).is_null());

            let reg_ev =
                crate::pjrt_helpers::box_registered_handle(crate::pjrt_types::PJRT_Event {
                    inner: libtpu_core::pjrt::PjrtCoreEvent::ready_ok(),
                });
            let pooled_ev = crate::pjrt_helpers::box_ready_event();
            let mut ev_del = crate::pjrt_types::PJRT_Event_Destroy_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_Event_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                event: pooled_ev,
            };
            assert!(crate::PJRT_Event_Destroy(ptr::addr_of_mut!(ev_del).cast()).is_null());
            ev_del.event = reg_ev;
            assert!(crate::PJRT_Event_Destroy(ptr::addr_of_mut!(ev_del).cast()).is_null());
        }
    }
}
