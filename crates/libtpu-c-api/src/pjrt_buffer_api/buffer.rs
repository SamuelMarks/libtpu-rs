//! `PJRT_Buffer_*` C API entrypoints for buffer metadata, host/device/memory copies, and lifecycle.

#[allow(clippy::wildcard_imports)]
use super::*;

/// Strongly-typed handler for [`PJRT_Buffer_ToHostBuffer`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Buffer_ToHostBuffer_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Buffer_ToHostBuffer_Args`].
unsafe fn handle_buffer_to_host_buffer(
    args: &mut crate::pjrt_types::PJRT_Buffer_ToHostBuffer_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `args.src` is null or a valid `PJRT_Buffer*`.
    if let Some(buf) = unsafe { args.src.as_ref() } {
        if buf.inner.is_deleted() {
            return Err(LibTpuError::BufferDeleted {
                buffer_id: buf.inner.id.0,
            });
        }
        let unpadded_sz = buf.inner.shape.unpadded_byte_size().0;
        if args.dst.is_null() {
            args.dst_size = unpadded_sz;
        } else {
            let copy_len = args.dst_size.min(unpadded_sz);
            if copy_len > 0 {
                // SAFETY: Caller's non-null `args.dst` has capacity for at least `args.dst_size >= copy_len` bytes.
                let dst_slice =
                    unsafe { std::slice::from_raw_parts_mut(args.dst.cast::<u8>(), copy_len) };
                let _ = buf.inner.read_into_host_slice(dst_slice)?;
            }
            args.event = crate::pjrt_error_api::immortal_ready_pjrt_event_ptr();
        }
    }
    Ok(())
}

/// Copies a `PJRT_Buffer` from device HBM to host memory (`PJRT_Buffer_ToHostBuffer`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Buffer_ToHostBuffer_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Buffer_ToHostBuffer_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Buffer_ToHostBuffer(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Buffer_ToHostBuffer_Args>(
            raw_args,
            handle_buffer_to_host_buffer,
        )
    }
}

/// Strongly-typed handler for [`PJRT_Buffer_Dimensions`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Buffer_Dimensions_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Buffer_Dimensions_Args`].
unsafe fn handle_buffer_dimensions(
    args: &mut crate::pjrt_types::PJRT_Buffer_Dimensions_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `args.buffer` is null or a valid `PJRT_Buffer*`.
    if let Some(buf) = unsafe { args.buffer.as_ref() } {
        args.dims = buf.inner.shape.dims.as_ptr();
        args.num_dims = buf.inner.shape.dims.len();
    }
    Ok(())
}

/// Queries the static dimensions of a `PJRT_Buffer` (`PJRT_Buffer_Dimensions`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Buffer_Dimensions_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Buffer_Dimensions_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Buffer_Dimensions(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Buffer_Dimensions_Args>(
            raw_args,
            handle_buffer_dimensions,
        )
    }
}

/// Strongly-typed handler for [`PJRT_Buffer_ElementType`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Buffer_ElementType_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Buffer_ElementType_Args`].
unsafe fn handle_buffer_element_type(
    args: &mut crate::pjrt_types::PJRT_Buffer_ElementType_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `args.buffer` is null or a valid `PJRT_Buffer*`.
    if let Some(buf) = unsafe { args.buffer.as_ref() } {
        args.element_type = buf.inner.shape.element_type.as_raw();
    }
    Ok(())
}

/// Queries the element type of a `PJRT_Buffer` (`PJRT_Buffer_ElementType`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Buffer_ElementType_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Buffer_ElementType_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Buffer_ElementType(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Buffer_ElementType_Args>(
            raw_args,
            handle_buffer_element_type,
        )
    }
}

/// Strongly-typed handler for [`PJRT_Buffer_OnDeviceSizeInBytes`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Buffer_OnDeviceSizeInBytes_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Buffer_OnDeviceSizeInBytes_Args`].
unsafe fn handle_buffer_on_device_size_in_bytes(
    args: &mut crate::pjrt_types::PJRT_Buffer_OnDeviceSizeInBytes_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `args.buffer` is null or a valid `PJRT_Buffer*`.
    if let Some(buf) = unsafe { args.buffer.as_ref() } {
        args.on_device_size_in_bytes = buf.inner.shape.on_device_byte_size().0;
    }
    Ok(())
}

/// Queries the on-device byte size of a `PJRT_Buffer` (`PJRT_Buffer_OnDeviceSizeInBytes`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Buffer_OnDeviceSizeInBytes_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Buffer_OnDeviceSizeInBytes_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Buffer_OnDeviceSizeInBytes(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Buffer_OnDeviceSizeInBytes_Args>(
            raw_args,
            handle_buffer_on_device_size_in_bytes,
        )
    }
}

/// Strongly-typed handler for [`PJRT_Buffer_Destroy`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Buffer_Destroy_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Buffer_Destroy_Args`].
unsafe fn handle_buffer_destroy(
    args: &mut crate::pjrt_types::PJRT_Buffer_Destroy_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `args.buffer` is a heap-allocated `PJRT_Buffer*` or null.
    unsafe {
        libtpu_rs_buffer_destroy(args.buffer);
    }
    Ok(())
}

/// Destroys a `PJRT_Buffer` (`PJRT_Buffer_Destroy`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Buffer_Destroy_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Buffer_Destroy_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Buffer_Destroy(raw_args: *mut std::ffi::c_void) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Buffer_Destroy_Args>(
            raw_args,
            handle_buffer_destroy,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_Buffer_UnpaddedDimensions_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Buffer_UnpaddedDimensions_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Buffer_UnpaddedDimensions_Args`].
unsafe fn handle_buffer_unpadded_dimensions(
    args: &mut crate::pjrt_types::PJRT_Buffer_UnpaddedDimensions_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `buffer` is null or a valid `PJRT_Buffer*`.
    let (ptr, len) = unsafe { args.buffer.as_ref() }.map_or((ptr::null(), 0), |b| {
        (b.inner.shape.dims.as_ptr(), b.inner.shape.dims.len())
    });
    args.unpadded_dims = ptr;
    args.num_dims = len;
    Ok(())
}

/// Queries the unpadded dimensions of a `PJRT_Buffer` (`PJRT_Buffer_UnpaddedDimensions`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Buffer_UnpaddedDimensions_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Buffer_UnpaddedDimensions_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Buffer_UnpaddedDimensions(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Buffer_UnpaddedDimensions_Args>(
            raw_args,
            handle_buffer_unpadded_dimensions,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_Buffer_DynamicDimensionIndices_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Buffer_DynamicDimensionIndices_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Buffer_DynamicDimensionIndices_Args`].
unsafe fn handle_buffer_dynamic_dimension_indices(
    args: &mut crate::pjrt_types::PJRT_Buffer_DynamicDimensionIndices_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `args.buffer` is null or a valid `PJRT_Buffer*`.
    let (ptr, len) = unsafe { args.buffer.as_ref() }.map_or((ptr::null(), 0), |b| {
        (b.dynamic_dim_indices.as_ptr(), b.dynamic_dim_indices.len())
    });
    args.dynamic_dimension_indices = ptr;
    args.num_dynamic_dimensions = len;
    Ok(())
}

/// Queries dynamic dimension indices of a `PJRT_Buffer` (`PJRT_Buffer_DynamicDimensionIndices`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Buffer_DynamicDimensionIndices_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Buffer_DynamicDimensionIndices_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Buffer_DynamicDimensionIndices(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Buffer_DynamicDimensionIndices_Args>(
            raw_args,
            handle_buffer_dynamic_dimension_indices,
        )
    }
}

/// Default static tile dimensions (`[8, 128]`) for `PJRT_Buffer_GetMemoryLayout`.
static DEFAULT_TILE_DIMS: [i64; 2] = [8, 128];

/// Default static tile dimension count (`[2]`) for `PJRT_Buffer_GetMemoryLayout`.
static DEFAULT_TILE_DIM_SIZES: [usize; 1] = [2];

/// Populates [`crate::pjrt_types::PJRT_Buffer_GetMemoryLayout_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Buffer_GetMemoryLayout_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Buffer_GetMemoryLayout_Args`].
unsafe fn handle_buffer_get_memory_layout(
    args: &mut crate::pjrt_types::PJRT_Buffer_GetMemoryLayout_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `buffer` is null or a valid `PJRT_Buffer*`.
    let (m2m_ptr, m2m_len, tile_dims_ptr, tile_sizes_ptr, num_tiles, layout_type) =
        unsafe { args.buffer.as_ref() }.map_or(
            (
                ptr::null(),
                0,
                DEFAULT_TILE_DIMS.as_ptr(),
                DEFAULT_TILE_DIM_SIZES.as_ptr(),
                1_usize,
                0_usize,
            ),
            |b| match &b.inner.shape.layout {
                libtpu_core::types::MemoryLayout::Tiled { minor_to_major, .. } => (
                    minor_to_major.as_ptr(),
                    minor_to_major.len(),
                    b.tile_dims_flat.as_ptr(),
                    b.tile_dim_sizes.as_ptr(),
                    b.tile_dim_sizes.len(),
                    0_usize,
                ),
                libtpu_core::types::MemoryLayout::Strides { byte_strides } => (
                    byte_strides.as_ptr(),
                    byte_strides.len(),
                    b.tile_dims_flat.as_ptr(),
                    b.tile_dim_sizes.as_ptr(),
                    b.tile_dim_sizes.len(),
                    1_usize,
                ),
            },
        );
    args.layout = crate::pjrt_types::PJRT_Buffer_MemoryLayout_Output {
        struct_size: 80,
        extension_start: ptr::null_mut(),
        sub_struct_size: if layout_type == 0 { 56 } else { 32 },
        sub_extension_start: ptr::null_mut(),
        minor_to_major: m2m_ptr,
        minor_to_major_size: m2m_len,
        tile_dims: tile_dims_ptr,
        tile_dim_sizes: tile_sizes_ptr,
        num_tiles,
        layout_type,
    };
    Ok(())
}

/// Queries the tiled memory layout of a `PJRT_Buffer` (`PJRT_Buffer_GetMemoryLayout`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Buffer_GetMemoryLayout_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Buffer_GetMemoryLayout_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Buffer_GetMemoryLayout(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Buffer_GetMemoryLayout_Args>(
            raw_args,
            handle_buffer_get_memory_layout,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_Buffer_Device_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Buffer_Device_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Buffer_Device_Args`].
unsafe fn handle_buffer_device(
    args: &mut crate::pjrt_types::PJRT_Buffer_Device_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `buffer` is null or a valid `PJRT_Buffer*`.
    args.device = unsafe { args.buffer.as_ref() }.map_or(ptr::null_mut(), |b| b.device_ptr);
    Ok(())
}

/// Queries the owning `PJRT_Device` of a `PJRT_Buffer` (`PJRT_Buffer_Device`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Buffer_Device_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Buffer_Device_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Buffer_Device(raw_args: *mut std::ffi::c_void) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Buffer_Device_Args>(
            raw_args,
            handle_buffer_device,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_Buffer_Memory_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Buffer_Memory_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Buffer_Memory_Args`].
unsafe fn handle_buffer_memory(
    args: &mut crate::pjrt_types::PJRT_Buffer_Memory_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `buffer` is null or a valid `PJRT_Buffer*`.
    args.memory = unsafe { args.buffer.as_ref() }.map_or(ptr::null_mut(), |b| b.memory_ptr);
    Ok(())
}

/// Queries the owning `PJRT_Memory` of a `PJRT_Buffer` (`PJRT_Buffer_Memory`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Buffer_Memory_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Buffer_Memory_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Buffer_Memory(raw_args: *mut std::ffi::c_void) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Buffer_Memory_Args>(
            raw_args,
            handle_buffer_memory,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_Buffer_Delete_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Buffer_Delete_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Buffer_Delete_Args`].
unsafe fn handle_buffer_delete(
    args: &mut crate::pjrt_types::PJRT_Buffer_Delete_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `buffer` is null or a valid `PJRT_Buffer*`.
    if let Some(b) = unsafe { args.buffer.as_ref() } {
        let _ = b.inner.delete();
    }
    Ok(())
}

/// Deletes the underlying storage of a `PJRT_Buffer` (`PJRT_Buffer_Delete`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Buffer_Delete_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Buffer_Delete_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Buffer_Delete(raw_args: *mut std::ffi::c_void) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Buffer_Delete_Args>(
            raw_args,
            handle_buffer_delete,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_Buffer_IsDeleted_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Buffer_IsDeleted_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Buffer_IsDeleted_Args`].
unsafe fn handle_buffer_is_deleted(
    args: &mut crate::pjrt_types::PJRT_Buffer_IsDeleted_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `buffer` is null or a valid `PJRT_Buffer*`.
    let buf_opt = unsafe { args.buffer.as_ref() };
    args.is_deleted = buf_opt.is_some_and(|b| b.inner.is_deleted());
    Ok(())
}

/// Checks whether a `PJRT_Buffer` is deleted (`PJRT_Buffer_IsDeleted`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Buffer_IsDeleted_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Buffer_IsDeleted_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Buffer_IsDeleted(raw_args: *mut std::ffi::c_void) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Buffer_IsDeleted_Args>(
            raw_args,
            handle_buffer_is_deleted,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_Buffer_CopyToDevice_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Buffer_CopyToDevice_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Buffer_CopyToDevice_Args`].
unsafe fn handle_buffer_copy_to_device(
    args: &mut crate::pjrt_types::PJRT_Buffer_CopyToDevice_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `buffer` and `dst_device` are null or valid pointers.
    let (buf_opt, dev_opt) = unsafe { (args.buffer.as_ref(), args.dst_device.as_ref()) };
    args.dst_buffer = match (buf_opt, dev_opt) {
        (Some(b), Some(d)) => {
            let (dst_mem_id, dst_mem_ptr) = if d.default_memory_ptr.is_null() {
                (b.inner.memory_id, b.memory_ptr)
            } else {
                // SAFETY: `d.default_memory_ptr` is owned by the `PJRT_Client` that owns `d`.
                (
                    unsafe { (*d.default_memory_ptr).inner.id },
                    d.default_memory_ptr,
                )
            };
            b.inner
                .copy_to_device(d.inner.description.spec.device_id, dst_mem_id)
                .map_or(ptr::null_mut(), |copied| {
                    crate::pjrt_helpers::alloc_pooled_pjrt_buffer(PJRT_Buffer::new(
                        copied,
                        args.dst_device,
                        dst_mem_ptr,
                    ))
                })
        }
        _ => ptr::null_mut(),
    };
    Ok(())
}

/// Copies a `PJRT_Buffer` to another `PJRT_Device` (`PJRT_Buffer_CopyToDevice`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Buffer_CopyToDevice_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Buffer_CopyToDevice_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Buffer_CopyToDevice(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Buffer_CopyToDevice_Args>(
            raw_args,
            handle_buffer_copy_to_device,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_Buffer_IsOnCpu_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Buffer_IsOnCpu_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Buffer_IsOnCpu_Args`].
unsafe fn handle_buffer_is_on_cpu(
    args: &mut crate::pjrt_types::PJRT_Buffer_IsOnCpu_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `buffer` is null or a valid `PJRT_Buffer*`.
    args.is_on_cpu = unsafe { args.buffer.as_ref() }.is_some_and(|b| b.inner.memory_id.0 % 3 == 2);
    Ok(())
}

/// Checks whether a `PJRT_Buffer` resides in CPU memory (`PJRT_Buffer_IsOnCpu`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Buffer_IsOnCpu_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Buffer_IsOnCpu_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Buffer_IsOnCpu(raw_args: *mut std::ffi::c_void) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Buffer_IsOnCpu_Args>(
            raw_args,
            handle_buffer_is_on_cpu,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_Buffer_ReadyEvent_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Buffer_ReadyEvent_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Buffer_ReadyEvent_Args`].
unsafe fn handle_buffer_ready_event(
    args: &mut crate::pjrt_types::PJRT_Buffer_ReadyEvent_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `buffer` is null or a valid `PJRT_Buffer*`.
    let inner_event = unsafe { args.buffer.as_ref() }
        .map_or_else(libtpu_core::pjrt::PjrtCoreEvent::ready_ok, |b| {
            b.inner.ready_event()
        });
    args.event = crate::pjrt_helpers::alloc_pooled_pjrt_event(crate::pjrt_types::PJRT_Event {
        inner: inner_event,
    });
    Ok(())
}

/// Queries the readiness event of a `PJRT_Buffer` (`PJRT_Buffer_ReadyEvent`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Buffer_ReadyEvent_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Buffer_ReadyEvent_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Buffer_ReadyEvent(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Buffer_ReadyEvent_Args>(
            raw_args,
            handle_buffer_ready_event,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_Buffer_UnsafePointer_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Buffer_UnsafePointer_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Buffer_UnsafePointer_Args`].
unsafe fn handle_buffer_unsafe_pointer(
    args: &mut crate::pjrt_types::PJRT_Buffer_UnsafePointer_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `buffer` is null or a valid `PJRT_Buffer*`.
    let buf = unsafe { args.buffer.as_ref() }.ok_or(LibTpuError::NullPointer {
        parameter: "buffer",
    })?;
    buf.inner.flush_dirty_hbm_if_needed()?;
    args.buffer_pointer = usize::try_from(buf.inner.address.0).unwrap_or(0);
    Ok(())
}

/// Queries the raw device address of a `PJRT_Buffer` (`PJRT_Buffer_UnsafePointer`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Buffer_UnsafePointer_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Buffer_UnsafePointer_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Buffer_UnsafePointer(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Buffer_UnsafePointer_Args>(
            raw_args,
            handle_buffer_unsafe_pointer,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_Buffer_IncreaseExternalReferenceCount_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Buffer_IncreaseExternalReferenceCount_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Buffer_IncreaseExternalReferenceCount_Args`].
unsafe fn handle_buffer_inc_ref(
    args: &mut crate::pjrt_types::PJRT_Buffer_IncreaseExternalReferenceCount_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `buffer` is null or a valid `PJRT_Buffer*`.
    let _ = unsafe { args.buffer.as_ref() }.map(|b| b.inner.inc_external_ref());
    Ok(())
}

/// Increments external reference count on a `PJRT_Buffer` (`PJRT_Buffer_IncreaseExternalReferenceCount`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Buffer_IncreaseExternalReferenceCount_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Buffer_IncreaseExternalReferenceCount_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Buffer_IncreaseExternalReferenceCount(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Buffer_IncreaseExternalReferenceCount_Args>(
            raw_args,
            handle_buffer_inc_ref,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_Buffer_DecreaseExternalReferenceCount_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Buffer_DecreaseExternalReferenceCount_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Buffer_DecreaseExternalReferenceCount_Args`].
unsafe fn handle_buffer_dec_ref(
    args: &mut crate::pjrt_types::PJRT_Buffer_DecreaseExternalReferenceCount_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `buffer` is null or a valid `PJRT_Buffer*`.
    let _ = unsafe { args.buffer.as_ref() }.map(|b| b.inner.dec_external_ref());
    Ok(())
}

/// Decrements external reference count on a `PJRT_Buffer` (`PJRT_Buffer_DecreaseExternalReferenceCount`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Buffer_DecreaseExternalReferenceCount_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Buffer_DecreaseExternalReferenceCount_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Buffer_DecreaseExternalReferenceCount(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Buffer_DecreaseExternalReferenceCount_Args>(
            raw_args,
            handle_buffer_dec_ref,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_Buffer_OpaqueDeviceMemoryDataPointer_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Buffer_OpaqueDeviceMemoryDataPointer_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Buffer_OpaqueDeviceMemoryDataPointer_Args`].
unsafe fn handle_buffer_opaque_ptr(
    args: &mut crate::pjrt_types::PJRT_Buffer_OpaqueDeviceMemoryDataPointer_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `buffer` is null or a valid `PJRT_Buffer*`.
    let buf = unsafe { args.buffer.as_ref() }.ok_or(LibTpuError::NullPointer {
        parameter: "buffer",
    })?;
    buf.inner.flush_dirty_hbm_if_needed()?;
    args.device_memory_ptr =
        usize::try_from(buf.inner.address.0).unwrap_or(0) as *mut std::ffi::c_void;
    Ok(())
}

/// Queries the opaque device memory data pointer (`PJRT_Buffer_OpaqueDeviceMemoryDataPointer`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Buffer_OpaqueDeviceMemoryDataPointer_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Buffer_OpaqueDeviceMemoryDataPointer_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Buffer_OpaqueDeviceMemoryDataPointer(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Buffer_OpaqueDeviceMemoryDataPointer_Args>(
            raw_args,
            handle_buffer_opaque_ptr,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_Buffer_CopyToMemory_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Buffer_CopyToMemory_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Buffer_CopyToMemory_Args`].
unsafe fn handle_buffer_copy_to_memory(
    args: &mut crate::pjrt_types::PJRT_Buffer_CopyToMemory_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `buffer` and `dst_memory` are null or valid pointers.
    let (buf_opt, mem_opt) = unsafe { (args.buffer.as_ref(), args.dst_memory.as_ref()) };
    args.dst_buffer = match (buf_opt, mem_opt) {
        (Some(b), Some(m)) => {
            let dst_dev_ptr = m
                .addressable_by_device_ptrs
                .first()
                .copied()
                .unwrap_or(b.device_ptr);
            let dst_dev_id = m
                .inner
                .device_ids
                .first()
                .copied()
                .unwrap_or(b.inner.device_id);
            let copied = b.inner.copy_to_device(dst_dev_id, m.inner.id)?;
            crate::pjrt_helpers::alloc_pooled_pjrt_buffer(PJRT_Buffer::new(
                copied,
                dst_dev_ptr,
                args.dst_memory,
            ))
        }
        _ => ptr::null_mut(),
    };
    Ok(())
}

/// Copies a `PJRT_Buffer` to another `PJRT_Memory` space (`PJRT_Buffer_CopyToMemory`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Buffer_CopyToMemory_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Buffer_CopyToMemory_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Buffer_CopyToMemory(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Buffer_CopyToMemory_Args>(
            raw_args,
            handle_buffer_copy_to_memory,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_Buffer_CopyRawToHost_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Buffer_CopyRawToHost_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Buffer_CopyRawToHost_Args`].
unsafe fn handle_buffer_copy_raw_to_host(
    args: &mut crate::pjrt_types::PJRT_Buffer_CopyRawToHost_Args,
) -> Result<(), LibTpuError> {
    if !any_null(&[args.buffer as usize, args.dst as usize]) {
        // SAFETY: `args.buffer` is non-null.
        let b = unsafe { &*args.buffer };
        if b.inner.is_deleted() {
            return Err(LibTpuError::BufferDeleted {
                buffer_id: b.inner.id.0,
            });
        }
        let total_len = b.inner.shape.unpadded_byte_size().0;
        let off = usize::try_from(args.offset).map_err(|_| LibTpuError::BufferSizeMismatch {
            expected_bytes: total_len,
            actual_bytes: usize::MAX,
        })?;
        let req =
            usize::try_from(args.transfer_size).map_err(|_| LibTpuError::BufferSizeMismatch {
                expected_bytes: total_len,
                actual_bytes: usize::MAX,
            })?;
        let end = off.saturating_add(req);
        if end > total_len {
            return Err(LibTpuError::BufferSizeMismatch {
                expected_bytes: total_len,
                actual_bytes: end,
            });
        }
        if off == 0 && req > 0 {
            // SAFETY: Caller's `dst` has capacity for at least `req` bytes.
            let dst_slice = unsafe { std::slice::from_raw_parts_mut(args.dst.cast::<u8>(), req) };
            let _ = b.inner.read_into_host_slice(dst_slice)?;
        } else if req > 0 {
            let bytes = b.inner.to_host_bytes()?;
            let slice = bytes.get(off..end).unwrap_or(&[]);
            // SAFETY: `end <= total_len == bytes.len()`, and caller's `dst` holds at least `req` bytes.
            unsafe {
                ptr::copy_nonoverlapping(slice.as_ptr(), args.dst.cast::<u8>(), slice.len());
            }
        }
    }
    args.event = crate::pjrt_helpers::alloc_pooled_pjrt_event(crate::pjrt_types::PJRT_Event {
        inner: libtpu_core::pjrt::PjrtCoreEvent::ready_ok(),
    });
    Ok(())
}

/// Copies a raw byte slice of a `PJRT_Buffer` to host memory (`PJRT_Buffer_CopyRawToHost`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Buffer_CopyRawToHost_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Buffer_CopyRawToHost_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Buffer_CopyRawToHost(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Buffer_CopyRawToHost_Args>(
            raw_args,
            handle_buffer_copy_raw_to_host,
        )
    }
}

/// Callback invoked when a [`PJRT_Buffer_CopyRawToHostFuture`] host destination pointer becomes ready.
///
/// # Arguments
///
/// * `callback_data` - Opaque transfer state pointer (or null).
/// * `_error_code` - PJRT status code (`0` for OK).
/// * `_error_message` - Optional error message string pointer.
/// * `_error_message_size` - Length of `_error_message` in bytes.
/// * `dst` - Host destination buffer pointer to populate.
///
/// # Safety
///
/// `callback_data` must be null or allocated by [`PJRT_Buffer_CopyRawToHostFuture`], and `dst`
/// must be null or point to at least `transfer_size` writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pjrt_copy_raw_to_host_future_ready_cb(
    callback_data: *mut std::ffi::c_void,
    _error_code: i32,
    _error_message: *const std::ffi::c_char,
    _error_message_size: usize,
    dst: *mut std::ffi::c_void,
) {
    crate::pjrt_helpers::ffi_catch_unwind((), || {
        if !any_null(&[callback_data as usize, dst as usize]) {
            // SAFETY: `callback_data` was allocated via `Box::into_raw(Box::new(Vec<u8>))`.
            let payload = unsafe { Box::from_raw(callback_data.cast::<Vec<u8>>()) };
            // SAFETY: Caller's `dst` has capacity for `payload.len()` bytes.
            unsafe {
                ptr::copy_nonoverlapping(payload.as_ptr(), dst.cast::<u8>(), payload.len());
            }
        }
    });
}

/// Populates [`crate::pjrt_types::PJRT_Buffer_CopyRawToHostFuture_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Buffer_CopyRawToHostFuture_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Buffer_CopyRawToHostFuture_Args`].
unsafe fn handle_buffer_copy_raw_to_host_future(
    args: &mut crate::pjrt_types::PJRT_Buffer_CopyRawToHostFuture_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `buffer` is null or a valid `PJRT_Buffer*`.
    if let Some(b) = unsafe { args.buffer.as_ref() } {
        let bytes = b.inner.to_host_bytes().unwrap_or_default();
        let off = usize::try_from(args.offset.max(0)).unwrap_or(0);
        let req = usize::try_from(args.transfer_size.max(0)).unwrap_or(0);
        let slice = bytes
            .get(off..off.saturating_add(req).min(bytes.len()))
            .unwrap_or(&[]);
        args.callback_data = Box::into_raw(Box::new(slice.to_vec())).cast();
        args.future_ready_callback =
            pjrt_copy_raw_to_host_future_ready_cb as *const std::ffi::c_void;
    }
    args.event = crate::pjrt_helpers::alloc_pooled_pjrt_event(crate::pjrt_types::PJRT_Event {
        inner: libtpu_core::pjrt::PjrtCoreEvent::ready_ok(),
    });
    Ok(())
}

/// Copies raw buffer bytes to host with a future readiness callback (`PJRT_Buffer_CopyRawToHostFuture`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Buffer_CopyRawToHostFuture_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Buffer_CopyRawToHostFuture_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Buffer_CopyRawToHostFuture(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Buffer_CopyRawToHostFuture_Args>(
            raw_args,
            handle_buffer_copy_raw_to_host_future,
        )
    }
}

/// Control-dependency completion callback for [`PJRT_Buffer_DonateWithControlDependency`].
///
/// # Arguments
///
/// * `callback_data` - Opaque donated [`PJRT_Buffer`] pointer (or null).
/// * `_error_code` - Status code (`0` for OK).
/// * `_error_message` - Optional error message string pointer.
/// * `_error_message_size` - Length of `_error_message` in bytes.
///
/// # Safety
///
/// `callback_data` must be null or a valid [`PJRT_Buffer`] pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pjrt_donate_control_dependency_cb(
    callback_data: *mut std::ffi::c_void,
    _error_code: i32,
    _error_message: *const std::ffi::c_char,
    _error_message_size: usize,
) {
    crate::pjrt_helpers::ffi_catch_unwind((), || {
        if !callback_data.is_null() {
            // SAFETY: `callback_data` is a valid `PJRT_Buffer*`.
            let buf = unsafe { &*callback_data.cast::<PJRT_Buffer>() };
            let _ = buf.inner.ready_event();
        }
    });
}

/// Populates [`crate::pjrt_types::PJRT_Buffer_DonateWithControlDependency_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Buffer_DonateWithControlDependency_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Buffer_DonateWithControlDependency_Args`].
unsafe fn handle_buffer_donate_with_control_dependency(
    args: &mut crate::pjrt_types::PJRT_Buffer_DonateWithControlDependency_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `args.buffer` is null or a valid `PJRT_Buffer*`.
    if let Some(buf_ref) = unsafe { args.buffer.as_ref() } {
        buf_ref.inner.inc_external_ref();
        buf_ref.inner.dec_external_ref();
        args.callback_data = args.buffer.cast();
        args.dependency_callback = pjrt_donate_control_dependency_cb as *const std::ffi::c_void;
    }
    args.out_buffer = args.buffer;
    Ok(())
}

/// Donates a buffer with an explicit control dependency (`PJRT_Buffer_DonateWithControlDependency`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Buffer_DonateWithControlDependency_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Buffer_DonateWithControlDependency_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Buffer_DonateWithControlDependency(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Buffer_DonateWithControlDependency_Args>(
            raw_args,
            handle_buffer_donate_with_control_dependency,
        )
    }
}

/// Strongly-typed handler for [`PJRT_Buffer_Bitcast`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Buffer_Bitcast_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Buffer_Bitcast_Args`].
unsafe fn handle_buffer_bitcast(
    args: &mut crate::pjrt_types::PJRT_Buffer_Bitcast_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `args.buffer` is null or a valid `PJRT_Buffer*`.
    if let Some(buf_ref) = unsafe { args.buffer.as_ref() } {
        let elem_type = ElementType::from_raw(args.element_type)?;
        let dims = if !args.dims.is_null() {
            // SAFETY: `args.dims` points to `args.num_dims` `i64` dimensions.
            unsafe { std::slice::from_raw_parts(args.dims, args.num_dims).to_vec() }
        } else {
            buf_ref.inner.shape.dims.clone()
        };
        let bitcast_core = buf_ref.inner.bitcast(elem_type, dims)?;
        args.out_buffer = Box::into_raw(Box::new(PJRT_Buffer::new(
            bitcast_core,
            buf_ref.device_ptr,
            buf_ref.memory_ptr,
        )));
    }
    Ok(())
}

/// Zero-copy bitcasts a `PJRT_Buffer` to a new element type and shape (`PJRT_Buffer_Bitcast`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Buffer_Bitcast_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Buffer_Bitcast_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Buffer_Bitcast(raw_args: *mut std::ffi::c_void) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Buffer_Bitcast_Args>(
            raw_args,
            handle_buffer_bitcast,
        )
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! Unit tests for `PJRT_Buffer_ToHostBuffer` edge and error-buffer paths.
    #[allow(clippy::wildcard_imports)]
    use super::*;
    use crate::pjrt_types::{
        PJRT_Buffer_Destroy_Args, PJRT_Buffer_ToHostBuffer_Args, PJRT_Client_Create_Args,
        PJRT_Client_CreateErrorBuffer_Args, PJRT_Client_Destroy_Args,
    };
    use std::ffi::CString;

    /// Verifies `PJRT_Buffer_ToHostBuffer` zero-byte destination and error-buffer read failure branches.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_to_host_buffer_zero_len_and_error_buffer() {
        let mut create_cli = PJRT_Client_Create_Args {
            struct_size: size_of::<PJRT_Client_Create_Args>(),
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
        // SAFETY: Valid C-API struct pointers.
        unsafe {
            assert!(
                crate::pjrt_client_api::PJRT_Client_Create(ptr::addr_of_mut!(create_cli).cast())
                    .is_null()
            );
            let client = create_cli.client;
            let dev_ptr = (*client)
                .device_ptrs
                .first()
                .copied()
                .unwrap_or(ptr::null_mut());
            let mem_ptr = (*dev_ptr).default_memory_ptr;
            let msg = CString::new("synthetic buffer error").unwrap_or_default();
            let dims = [4_i64];
            let mut err_buf_args = PJRT_Client_CreateErrorBuffer_Args {
                struct_size: size_of::<PJRT_Client_CreateErrorBuffer_Args>(),
                extension_start: ptr::null_mut(),
                client,
                dims: dims.as_ptr(),
                num_dims: dims.len(),
                element_type: 11,
                error_code: 3,
                error_message: msg.as_ptr(),
                error_message_size: msg.as_bytes().len(),
                memory: mem_ptr,
                layout: ptr::null(),
                device: dev_ptr,
                reserved: 0,
                reserved1: 0,
                buffer: ptr::null_mut(),
            };
            assert!(
                crate::pjrt_client_api::PJRT_Client_CreateErrorBuffer(
                    ptr::addr_of_mut!(err_buf_args).cast()
                )
                .is_null()
            );
            let mut scratch = [0_u8; 16];

            // Branch 1: `copy_len == 0` (`dst` non-null, `dst_size == 0`)
            let mut zero_to_host = PJRT_Buffer_ToHostBuffer_Args {
                struct_size: size_of::<PJRT_Buffer_ToHostBuffer_Args>(),
                extension_start: ptr::null_mut(),
                src: err_buf_args.buffer,
                host_layout: ptr::null_mut(),
                dst: scratch.as_mut_ptr().cast(),
                dst_size: 0,
                event: ptr::null_mut(),
            };
            assert!(PJRT_Buffer_ToHostBuffer(ptr::addr_of_mut!(zero_to_host).cast()).is_null());

            // Branch 2: `copy_len > 0` when underlying HBM allocation is missing -> `read_into_host_slice` returns `Err`
            let _ = (*client).inner.hal.deallocate_device_memory(
                (*err_buf_args.buffer).inner.device_id,
                (*err_buf_args.buffer).inner.address,
            );
            let mut fail_to_host = PJRT_Buffer_ToHostBuffer_Args {
                struct_size: size_of::<PJRT_Buffer_ToHostBuffer_Args>(),
                extension_start: ptr::null_mut(),
                src: err_buf_args.buffer,
                host_layout: ptr::null_mut(),
                dst: scratch.as_mut_ptr().cast(),
                dst_size: scratch.len(),
                event: ptr::null_mut(),
            };
            let err_ptr = PJRT_Buffer_ToHostBuffer(ptr::addr_of_mut!(fail_to_host).cast());
            assert!(!err_ptr.is_null());
            drop(Box::from_raw(err_ptr));

            let mut del_buf = PJRT_Buffer_Destroy_Args {
                struct_size: size_of::<PJRT_Buffer_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                buffer: err_buf_args.buffer,
            };
            assert!(PJRT_Buffer_Destroy(ptr::addr_of_mut!(del_buf).cast()).is_null());

            // Cover PJRT_Buffer_CopyRawToHost zero-offset fast path, non-zero offset, zero-size,
            // out-of-bounds, and deleted-buffer error branches.
            let host_vals = [10.0_f32, 20.0, 30.0, 40.0];
            let mut h2d_args = crate::pjrt_types::PJRT_Client_BufferFromHostBuffer_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_Client_BufferFromHostBuffer_Args>(),
                extension_start: ptr::null_mut(),
                client,
                data: host_vals.as_ptr().cast(),
                element_type: 11,
                pad0: 0,
                dims: dims.as_ptr(),
                num_dims: dims.len(),
                byte_strides: ptr::null(),
                num_byte_strides: 0,
                host_buffer_semantics: 0,
                pad1: 0,
                device: dev_ptr,
                memory: mem_ptr,
                device_layout: ptr::null(),
                done_with_host_buffer: ptr::null_mut(),
                out_buffer: ptr::null_mut(),
            };
            assert!(
                crate::pjrt_client_api::PJRT_Client_BufferFromHostBuffer(
                    ptr::addr_of_mut!(h2d_args).cast()
                )
                .is_null()
            );
            let mut raw_dst = [0_u8; 16];
            let mut copy_raw = crate::pjrt_types::PJRT_Buffer_CopyRawToHost_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_Buffer_CopyRawToHost_Args>(),
                extension_start: ptr::null_mut(),
                buffer: h2d_args.out_buffer,
                dst: raw_dst.as_mut_ptr().cast(),
                offset: 0,
                transfer_size: 16,
                event: ptr::null_mut(),
            };
            assert!(PJRT_Buffer_CopyRawToHost(ptr::addr_of_mut!(copy_raw).cast()).is_null());
            drop(Box::from_raw(copy_raw.event));

            copy_raw.offset = 4;
            copy_raw.transfer_size = 8;
            copy_raw.event = ptr::null_mut();
            assert!(PJRT_Buffer_CopyRawToHost(ptr::addr_of_mut!(copy_raw).cast()).is_null());
            drop(Box::from_raw(copy_raw.event));

            copy_raw.offset = 0;
            copy_raw.transfer_size = 0;
            copy_raw.event = ptr::null_mut();
            assert!(PJRT_Buffer_CopyRawToHost(ptr::addr_of_mut!(copy_raw).cast()).is_null());
            drop(Box::from_raw(copy_raw.event));

            copy_raw.offset = 8;
            copy_raw.transfer_size = 16;
            copy_raw.event = ptr::null_mut();
            let oob_err = PJRT_Buffer_CopyRawToHost(ptr::addr_of_mut!(copy_raw).cast());
            assert!(!oob_err.is_null());
            drop(Box::from_raw(oob_err));

            let mut del_live = crate::pjrt_types::PJRT_Buffer_Delete_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_Buffer_Delete_Args>(),
                extension_start: ptr::null_mut(),
                buffer: h2d_args.out_buffer,
            };
            assert!(PJRT_Buffer_Delete(ptr::addr_of_mut!(del_live).cast()).is_null());
            copy_raw.offset = 0;
            copy_raw.transfer_size = 0;
            let del_err = PJRT_Buffer_CopyRawToHost(ptr::addr_of_mut!(copy_raw).cast());
            assert!(!del_err.is_null());
            drop(Box::from_raw(del_err));

            let mut destroy_h2d = PJRT_Buffer_Destroy_Args {
                struct_size: size_of::<PJRT_Buffer_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                buffer: h2d_args.out_buffer,
            };
            assert!(PJRT_Buffer_Destroy(ptr::addr_of_mut!(destroy_h2d).cast()).is_null());

            let mut del_cli = PJRT_Client_Destroy_Args {
                struct_size: size_of::<PJRT_Client_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                client,
            };
            assert!(
                crate::pjrt_client_api::PJRT_Client_Destroy(ptr::addr_of_mut!(del_cli).cast())
                    .is_null()
            );
        }
    }
}
