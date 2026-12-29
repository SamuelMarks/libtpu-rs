//! `PJRT_Client_*` C API entrypoints for buffer creation, aliases, async H2D, and DMA mapping.

#[allow(clippy::wildcard_imports)]
use super::*;

/// Cache-blocked `16x16` / `8x8` 2D transpose and strided column-slice (`[:, ::k]`) H2D host-buffer gather kernel accelerating `PyTorch` `TorchTPU` transposed and sliced
///
/// tensor views.
///
/// # Arguments
///
/// * `data_ptr` - Validated base pointer to strided host memory (`max_end <= isize::MAX`).
/// * `rows` - Row count (`>= 1`).
/// * `cols` - Column count (`>= 1`).
/// * `row_stride` - Byte stride between consecutive rows.
/// * `col_stride` - Byte stride between consecutive columns.
/// * `elem_bytes` - Element byte width (`>= 1`).
/// * `gathered` - Destination dense row-major buffer of length `rows * cols * elem_bytes`.
///
/// # Safety
///
/// `data_ptr` must reference readable host memory for `(rows - 1) * row_stride + (cols - 1) * col_stride + elem_bytes` bytes.
#[allow(clippy::too_many_lines)]
unsafe fn gather_strided_2d_fast(
    data_ptr: *const u8,
    rows: usize,
    cols: usize,
    row_stride: usize,
    col_stride: usize,
    elem_bytes: usize,
    gathered: &mut [u8],
) {
    let dst_row_bytes = cols.saturating_mul(elem_bytes);
    if col_stride == elem_bytes {
        // Contiguous rows with padded outer row stride (e.g., sliced sub-matrix `A[:, :cols]`):
        for (r, dst_row) in gathered
            .chunks_exact_mut(dst_row_bytes)
            .take(rows)
            .enumerate()
        {
            let src_off = r.saturating_mul(row_stride);
            // SAFETY: `src_off + dst_row_bytes` was bounds-checked against `isize::MAX`.
            let src_row =
                unsafe { std::slice::from_raw_parts(data_ptr.add(src_off), dst_row_bytes) };
            dst_row.copy_from_slice(src_row);
        }
        return;
    }

    let is_pure_transpose = row_stride == elem_bytes;
    let block = if is_pure_transpose && elem_bytes <= 4 {
        16_usize
    } else {
        8_usize
    };
    let mut r0 = 0_usize;
    while r0 < rows {
        let r_end = (r0 + block).min(rows);
        let mut c0 = 0_usize;
        while c0 < cols {
            let c_end = (c0 + block).min(cols);
            match elem_bytes {
                2 => {
                    for (r_rel, dst_row) in gathered
                        .chunks_exact_mut(dst_row_bytes)
                        .skip(r0)
                        .take(r_end - r0)
                        .enumerate()
                    {
                        let r_off = (r0 + r_rel) * row_stride;
                        for (c_rel, dst_elem) in dst_row
                            .chunks_exact_mut(2)
                            .skip(c0)
                            .take(c_end - c0)
                            .enumerate()
                        {
                            let src_off = r_off + (c0 + c_rel) * col_stride;
                            // SAFETY: Checked `src_off + 2 <= max_end`.
                            let val =
                                unsafe { ptr::read_unaligned(data_ptr.add(src_off).cast::<u16>()) };
                            dst_elem.copy_from_slice(&val.to_ne_bytes());
                        }
                    }
                }
                4 => {
                    for (r_rel, dst_row) in gathered
                        .chunks_exact_mut(dst_row_bytes)
                        .skip(r0)
                        .take(r_end - r0)
                        .enumerate()
                    {
                        let r_off = (r0 + r_rel) * row_stride;
                        for (c_rel, dst_elem) in dst_row
                            .chunks_exact_mut(4)
                            .skip(c0)
                            .take(c_end - c0)
                            .enumerate()
                        {
                            let src_off = r_off + (c0 + c_rel) * col_stride;
                            // SAFETY: Checked `src_off + 4 <= max_end`.
                            let val =
                                unsafe { ptr::read_unaligned(data_ptr.add(src_off).cast::<u32>()) };
                            dst_elem.copy_from_slice(&val.to_ne_bytes());
                        }
                    }
                }
                8 => {
                    for (r_rel, dst_row) in gathered
                        .chunks_exact_mut(dst_row_bytes)
                        .skip(r0)
                        .take(r_end - r0)
                        .enumerate()
                    {
                        let r_off = (r0 + r_rel) * row_stride;
                        for (c_rel, dst_elem) in dst_row
                            .chunks_exact_mut(8)
                            .skip(c0)
                            .take(c_end - c0)
                            .enumerate()
                        {
                            let src_off = r_off + (c0 + c_rel) * col_stride;
                            // SAFETY: Checked `src_off + 8 <= max_end`.
                            let val =
                                unsafe { ptr::read_unaligned(data_ptr.add(src_off).cast::<u64>()) };
                            dst_elem.copy_from_slice(&val.to_ne_bytes());
                        }
                    }
                }
                _ => {
                    for (r_rel, dst_row) in gathered
                        .chunks_exact_mut(dst_row_bytes)
                        .skip(r0)
                        .take(r_end - r0)
                        .enumerate()
                    {
                        let r_off = (r0 + r_rel) * row_stride;
                        for (c_rel, dst_elem) in dst_row
                            .chunks_exact_mut(elem_bytes)
                            .skip(c0)
                            .take(c_end - c0)
                            .enumerate()
                        {
                            let src_off = r_off + (c0 + c_rel) * col_stride;
                            // SAFETY: Checked `src_off + elem_bytes <= max_end`.
                            let src_chunk = unsafe {
                                std::slice::from_raw_parts(data_ptr.add(src_off), elem_bytes)
                            };
                            dst_elem.copy_from_slice(src_chunk);
                        }
                    }
                }
            }
            c0 += block;
        }
        r0 += block;
    }
}

/// Returns `true` when `strides_slice` represents standard compact row-major layout for `dims_slice`
/// with `elem_bytes` per element (treating extent-1 axes as stride-insensitive).
///
/// # Arguments
///
/// * `dims_slice` - Logical tensor dimension extents.
/// * `strides_slice` - Per-dimension byte strides.
/// * `elem_bytes` - Byte width of a single element (`>= 1`).
fn is_compact_row_major_strides(
    dims_slice: &[i64],
    strides_slice: &[i64],
    elem_bytes: usize,
) -> bool {
    let mut expected_stride = i64::try_from(elem_bytes).unwrap_or(1);
    for (&dim, &stride) in dims_slice.iter().rev().zip(strides_slice.iter().rev()) {
        if dim > 1 {
            if stride != expected_stride {
                return false;
            }
            expected_stride = expected_stride.saturating_mul(dim);
        }
    }
    true
}

/// Builds a validated `0.0.55` `xla.StridedGatherProto` + [`libtpu_core::types::StridedGatherSpec`]
/// plan for non-compact / signed-stride [`PJRT_Client_BufferFromHostBuffer`] transfers.
///
/// Supports negative `byte_strides` (where `data_ptr` points into the interior of the host allocation)
/// as well as positive non-contiguous strides, returning `(window_base_ptr, StridedGatherSpec)`.
///
/// # Arguments
///
/// * `data_ptr` - Caller-supplied pointer to logical element `(0, 0, ...)`.
/// * `dims_slice` - Logical tensor dimension extents.
/// * `strides_slice` - Raw signed per-axis byte strides.
/// * `elem_bytes` - Byte width of a single element (`>= 1`).
///
/// # Errors
///
/// Returns [`LibTpuError::StridedGatherPlanInvalid`] on signed/unsigned stride overflow or
/// base-pointer address underflow.
fn plan_strided_host_gather_proto(
    data_ptr: *const u8,
    dims_slice: &[i64],
    strides_slice: &[i64],
    elem_bytes: usize,
) -> Result<(*const u8, libtpu_core::types::StridedGatherSpec), LibTpuError> {
    use libtpu_core::proto::StridedGatherProtoExt as _;
    let element_width_u64 = elem_bytes as u64;
    let signed_elem_width = i64::try_from(elem_bytes).unwrap_or(1);
    let fail = |reason: String| -> LibTpuError {
        LibTpuError::strided_gather_plan_invalid(
            element_width_u64,
            0,
            0,
            dims_slice.to_vec(),
            strides_slice.to_vec(),
            0,
            reason,
        )
    };
    let mut normalized_strides = Vec::with_capacity(strides_slice.len());
    let mut min_delta: i64 = 0;
    let mut max_delta: i64 = 0;
    for (&dim, &stride) in dims_slice.iter().zip(strides_slice.iter()) {
        if dim <= 1 {
            normalized_strides.push(0_i64);
        } else {
            let steps = dim - 1;
            let span = steps
                .checked_mul(stride)
                .ok_or_else(|| fail(String::from("Strided host buffer byte offset overflow")))?;
            if span < 0 {
                min_delta = min_delta.checked_add(span).ok_or_else(|| {
                    fail(String::from(
                        "Negative strided host buffer offset underflow",
                    ))
                })?;
            } else {
                max_delta = max_delta.checked_add(span).ok_or_else(|| {
                    fail(String::from("Positive strided host buffer offset overflow"))
                })?;
            }
            normalized_strides.push(stride);
        }
    }
    let back_i64 = min_delta
        .checked_neg()
        .ok_or_else(|| fail(String::from("Negative stride back-offset overflow")))?;
    let back_usize = usize::try_from(back_i64).unwrap_or(0);
    if back_usize > 0 && (data_ptr as usize) < back_usize {
        return Err(fail(String::from(
            "Negative byte stride underflows host data pointer address",
        )));
    }
    let total_span_i64 = max_delta
        .checked_add(back_i64)
        .and_then(|s| s.checked_add(signed_elem_width))
        .ok_or_else(|| fail(String::from("Strided host buffer span overflow")))?;
    let total_span_usize = usize::try_from(total_span_i64).unwrap_or(0);
    let proto = libtpu_core::proto::StridedGatherProto {
        element_size: signed_elem_width,
        counts: dims_slice.to_vec(),
        src_byte_offset: back_i64,
        src_byte_size: total_span_i64,
        src_byte_strides: normalized_strides,
    };
    let spec = proto.to_validated_gather_spec(total_span_usize)?;
    let window_base = data_ptr.wrapping_sub(back_usize);
    Ok((window_base, spec))
}

/// Resolves host buffer bytes for [`PJRT_Client_BufferFromHostBuffer`], gathering non-contiguous strided views (`byte_strides`, e.g.
///
/// `PyTorch` `TorchTPU` or `NumPy`/`JAX` transposed, sliced, or negative-stride views) into dense row-major storage via `0.0.55` `xla.StridedGatherProto` / [`libtpu_core::types::StridedGatherSpec`] while taking a zero-allocation borrowed slice for contiguous inputs.
///
/// # Arguments
///
/// * `data_ptr` - Base pointer to host element storage (may point into the interior when `byte_strides` has negative entries).
/// * `elem_type` - [`ElementType`] of the buffer.
/// * `dims_slice` - Validated non-negative tensor dimensions.
/// * `byte_len` - Dense unpadded byte size of the target shape.
/// * `byte_strides_ptr` - Optional pointer to `num_byte_strides` `i64` byte strides.
/// * `num_byte_strides` - Length of `byte_strides_ptr` when non-null.
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if `num_byte_strides` does not match `dims_slice.len()`
/// or [`LibTpuError::StridedGatherPlanInvalid`] if a stride overflows or underflows the host pointer.
///
/// # Safety
///
/// `data_ptr` must reference readable host memory covering all addressed elements, and when
/// `byte_strides_ptr` is non-null with `num_byte_strides > 0`, it must reference `num_byte_strides`
/// readable `i64` values.
#[allow(clippy::too_many_lines)]
unsafe fn resolve_host_buffer_bytes<'a>(
    data_ptr: *const u8,
    elem_type: ElementType,
    dims_slice: &[i64],
    byte_len: usize,
    byte_strides_ptr: *const i64,
    num_byte_strides: usize,
) -> Result<std::borrow::Cow<'a, [u8]>, LibTpuError> {
    let elem_bits = elem_type.bit_size();
    if byte_len == 0 {
        if !byte_strides_ptr.is_null()
            && num_byte_strides > 0
            && num_byte_strides != dims_slice.len()
        {
            return Err(LibTpuError::InvalidArgument {
                parameter: "num_byte_strides",
                reason: format!(
                    "num_byte_strides ({num_byte_strides}) must equal num_dims ({})",
                    dims_slice.len()
                ),
            });
        }
        return Ok(std::borrow::Cow::Borrowed(&[]));
    }
    if byte_strides_ptr.is_null() || num_byte_strides == 0 {
        // SAFETY: Contiguous host buffer of `byte_len` (`> 0`) bytes.
        return Ok(std::borrow::Cow::Borrowed(unsafe {
            std::slice::from_raw_parts(data_ptr, byte_len)
        }));
    }
    if num_byte_strides != dims_slice.len() {
        return Err(LibTpuError::InvalidArgument {
            parameter: "num_byte_strides",
            reason: format!(
                "num_byte_strides ({num_byte_strides}) must equal num_dims ({})",
                dims_slice.len()
            ),
        });
    }
    // SAFETY: `byte_strides_ptr` points to `num_byte_strides` `i64` strides.
    let strides_slice = unsafe { std::slice::from_raw_parts(byte_strides_ptr, num_byte_strides) };
    if elem_bits % 8 != 0 {
        // Sub-byte packed elements (`F4E2M1FN`, `Int4`, `U4`, `Int2`, `U2`): reject negative or overflowing strides.
        let _ = plan_strided_host_gather_proto(data_ptr, dims_slice, strides_slice, 1)?;
        // SAFETY: Sub-byte packed buffer of `byte_len` bytes.
        return Ok(std::borrow::Cow::Borrowed(unsafe {
            std::slice::from_raw_parts(data_ptr, byte_len)
        }));
    }
    let elem_bytes = elem_bits / 8;
    if is_compact_row_major_strides(dims_slice, strides_slice, elem_bytes) {
        // SAFETY: Strides match dense row-major layout of `byte_len` bytes.
        return Ok(std::borrow::Cow::Borrowed(unsafe {
            std::slice::from_raw_parts(data_ptr, byte_len)
        }));
    }
    let (window_base, spec) =
        plan_strided_host_gather_proto(data_ptr, dims_slice, strides_slice, elem_bytes)?;
    if spec.src_byte_offset == 0
        && let ([rows, cols], [row_stride_isize, col_stride_isize]) =
            (spec.counts.as_slice(), spec.src_byte_strides.as_slice())
    {
        let row_stride = usize::try_from(*row_stride_isize).unwrap_or(0);
        let col_stride = usize::try_from(*col_stride_isize).unwrap_or(0);
        let mut gathered = vec![0_u8; byte_len];
        // SAFETY: `spec.src_byte_size <= isize::MAX` was validated upfront for `(rows, cols, row_stride, col_stride)`.
        unsafe {
            gather_strided_2d_fast(
                data_ptr,
                *rows,
                *cols,
                row_stride,
                col_stride,
                elem_bytes,
                &mut gathered,
            );
        }
        return Ok(std::borrow::Cow::Owned(gathered));
    }
    // SAFETY: Caller's strided host buffer spans `[window_base, window_base + spec.src_byte_size)`.
    let host_window = unsafe { std::slice::from_raw_parts(window_base, spec.src_byte_size) };
    let gathered = spec.gather_into_contiguous(host_window)?;
    Ok(std::borrow::Cow::Owned(gathered))
}

/// Strongly-typed handler for [`PJRT_Client_BufferFromHostBuffer`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Client_BufferFromHostBuffer_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Client_BufferFromHostBuffer_Args`].
pub(super) unsafe fn handle_client_buffer_from_host_buffer(
    args: &mut crate::pjrt_types::PJRT_Client_BufferFromHostBuffer_Args,
) -> Result<(), LibTpuError> {
    if !args.client.is_null() {
        let elem_type = ElementType::from_raw(args.element_type)?;
        let has_target =
            !args.device.is_null() || (args.struct_size >= 120 && !args.memory.is_null());
        let dims_slice = if !args.dims.is_null() && args.num_dims > 0 {
            // SAFETY: `args.dims` points to `args.num_dims` `i64` dimensions.
            unsafe { std::slice::from_raw_parts(args.dims, args.num_dims) }
        } else if has_target {
            &[][..]
        } else {
            &[4_i64][..]
        };
        let shape = Shape::new(elem_type, dims_slice.to_vec(), None, None)?;
        let byte_len = shape.unpadded_byte_size().0;
        if args.data.is_null() && byte_len > 0 {
            return Ok(());
        }
        // SAFETY: `args.data` (when `byte_len > 0`) and optional `args.byte_strides` are valid for `shape`.
        let host_bytes = unsafe {
            resolve_host_buffer_bytes(
                args.data.cast::<u8>(),
                elem_type,
                dims_slice,
                byte_len,
                args.byte_strides,
                args.num_byte_strides,
            )?
        };
        // SAFETY: `args.client` is valid.
        let client_ref = unsafe { &*args.client };
        let (dev_id, dev_ptr, mem_ptr) = if !args.device.is_null() {
            // SAFETY: `args.device` is a valid `PJRT_Device*`.
            let d_id = unsafe { (*args.device).inner.description.spec.device_id };
            // SAFETY: `args.device` is valid.
            let m_ptr = unsafe { (*args.device).default_memory_ptr };
            (d_id, args.device, m_ptr)
        } else if args.struct_size >= 96 && !args.memory.is_null() {
            // SAFETY: `args.memory` is a valid `PJRT_Memory*`.
            let d_ptr = unsafe {
                (*args.memory)
                    .addressable_by_device_ptrs
                    .first()
                    .copied()
                    .unwrap_or(ptr::null_mut())
            };
            let d_id = if d_ptr.is_null() {
                DeviceId(0)
            } else {
                // SAFETY: `d_ptr` was checked to be non-null and is a valid `PJRT_Device*`.
                unsafe { (*d_ptr).inner.description.spec.device_id }
            };
            (d_id, d_ptr, args.memory)
        } else {
            let d_ptr = client_ref
                .device_ptrs
                .first()
                .copied()
                .unwrap_or(ptr::null_mut());
            let m_ptr = client_ref
                .memory_ptrs
                .first()
                .copied()
                .unwrap_or(ptr::null_mut());
            (DeviceId(0), d_ptr, m_ptr)
        };
        let semantics =
            libtpu_core::types::HostBufferSemantics::from_raw(args.host_buffer_semantics);
        let is_contiguous_aligned = matches!(host_bytes, std::borrow::Cow::Borrowed(_))
            && (args.data as usize).trailing_zeros() >= 12;
        let core_buf = client_ref
            .inner
            .buffer_from_host_deferred_small_with_semantics(
                dev_id,
                shape,
                &host_bytes,
                semantics,
                is_contiguous_aligned,
            )?;
        args.done_with_host_buffer = ptr::null_mut();
        args.out_buffer = crate::pjrt_helpers::alloc_pooled_pjrt_buffer(PJRT_Buffer::new(
            core_buf, dev_ptr, mem_ptr,
        ));
    }
    Ok(())
}

/// Creates a device buffer from a host memory buffer (`PJRT_Client_BufferFromHostBuffer`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Client_BufferFromHostBuffer_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Client_BufferFromHostBuffer_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Client_BufferFromHostBuffer(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Client_BufferFromHostBuffer_Args>(
            raw_args,
            handle_client_buffer_from_host_buffer,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_Client_CreateViewOfDeviceBuffer_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Client_CreateViewOfDeviceBuffer_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Client_CreateViewOfDeviceBuffer_Args`].
unsafe fn handle_client_create_view_of_device_buffer(
    args: &mut crate::pjrt_types::PJRT_Client_CreateViewOfDeviceBuffer_Args,
) -> Result<(), LibTpuError> {
    if let Some(cb) = args.on_delete_callback {
        // SAFETY: Invoking delete callback with `(device_buffer_ptr, on_delete_callback_arg)`.
        unsafe {
            cb(
                args.device_buffer_ptr.cast_mut(),
                args.on_delete_callback_arg,
            );
        }
    }
    let resolved_device = if args.device.is_null() && !args.memory.is_null() {
        // SAFETY: `args.memory` is non-null and was allocated by `PJRT_Client_Create`.
        unsafe {
            (*args.memory)
                .addressable_by_device_ptrs
                .first()
                .copied()
                .unwrap_or(ptr::null_mut())
        }
    } else {
        args.device
    };
    args.buffer = alloc_shaped_pjrt_buffer(
        args.client,
        resolved_device,
        args.memory,
        args.element_type,
        args.dims,
        args.num_dims,
    );
    Ok(())
}

/// Creates a zero-copy buffer view over an external device pointer (`PJRT_Client_CreateViewOfDeviceBuffer`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Client_CreateViewOfDeviceBuffer_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Client_CreateViewOfDeviceBuffer_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Client_CreateViewOfDeviceBuffer(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Client_CreateViewOfDeviceBuffer_Args>(
            raw_args,
            handle_client_create_view_of_device_buffer,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_Client_CreateBuffersForAsyncHostToDevice_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Client_CreateBuffersForAsyncHostToDevice_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Client_CreateBuffersForAsyncHostToDevice_Args`].
unsafe fn handle_client_create_buffers_for_async_h2d(
    args: &mut crate::pjrt_types::PJRT_Client_CreateBuffersForAsyncHostToDevice_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `args.client` is null or a valid `PJRT_Client*`.
    let (dev_ptr, mem_ptr, dev_id, mem_id, hal) = unsafe {
        args.client.as_ref().map_or_else(
            || {
                let cfg = libtpu_core::config::global_init_config();
                (
                    ptr::null_mut(),
                    args.memory,
                    DeviceId(0),
                    libtpu_core::types::MemorySpaceId(0),
                    libtpu_core::hal::create_default_hal(&cfg),
                )
            },
            |client_ref| {
                let d_ptr = client_ref
                    .addressable_device_ptrs
                    .first()
                    .copied()
                    .unwrap_or(ptr::null_mut());
                (
                    d_ptr,
                    args.memory,
                    DeviceId(0),
                    libtpu_core::types::MemorySpaceId(0),
                    std::sync::Arc::clone(&client_ref.inner.hal),
                )
            },
        )
    };
    let mut shapes = Vec::new();
    if !args.shape_specs.is_null() {
        // SAFETY: `args.shape_specs` points to `args.num_shape_specs` elements.
        let specs = unsafe { std::slice::from_raw_parts(args.shape_specs, args.num_shape_specs) };
        for spec in specs {
            let elem = ElementType::from_raw(spec.element_type).unwrap_or(ElementType::F32);
            let dims = if spec.dims.is_null() {
                vec![4]
            } else {
                // SAFETY: `spec.dims` points to `spec.num_dims` `i64` elements.
                unsafe { std::slice::from_raw_parts(spec.dims, spec.num_dims).to_vec() }
            };
            let s = Shape::new(elem, dims, None, None).unwrap_or_else(|_| Shape {
                element_type: ElementType::F32,
                dims: vec![4],
                dynamic_dims: vec![false],
                layout: libtpu_core::types::MemoryLayout::default_tpu_tiled(1),
            });
            shapes.push(s);
        }
    } else {
        shapes.push(Shape {
            element_type: ElementType::F32,
            dims: vec![4],
            dynamic_dims: vec![false],
            layout: libtpu_core::types::MemoryLayout::default_tpu_tiled(1),
        });
    }
    args.transfer_manager =
        libtpu_core::pjrt::PjrtCoreAsyncTransferManager::create(dev_id, mem_id, shapes, &hal)
            .map_or(ptr::null_mut(), |tm| {
                Box::into_raw(Box::new(
                    crate::pjrt_types::PJRT_AsyncHostToDeviceTransferManager {
                        inner: tm,
                        device_ptr: dev_ptr,
                        memory_ptr: mem_ptr,
                    },
                ))
            });
    Ok(())
}

/// Streams a checkpoint slice directly into an async host-to-device buffer slot via BAR2 P2P.
///
/// Uses zero-copy `dma-buf` + `io_uring` `O_DIRECT` BAR2 P2P when supported, or falls back
/// transparently to chip-local NUMA `HugepageStagingPool` stripes when `strict_p2p` is `false`.
///
/// # Arguments
///
/// * `transfer_manager` - Non-null [`crate::pjrt_types::PJRT_AsyncHostToDeviceTransferManager`] handle.
/// * `buffer_index` - Zero-based buffer slot index inside `transfer_manager`.
/// * `file_path` - Source checkpoint filesystem path.
/// * `file_offset_bytes` - Byte offset inside `file_path`.
/// * `strict_p2p` - When `true`, returns [`LibTpuError::P2pDmaBufTransferError`] if direct P2P is unavailable.
///
/// # Errors
///
/// Returns [`LibTpuError::NullPointer`] if `transfer_manager` is null, or propagates [`LibTpuError`] on transfer failure.
///
/// # Safety
///
/// `transfer_manager` must be null or a valid live pointer returned by [`PJRT_Client_CreateBuffersForAsyncHostToDevice`].
pub unsafe fn ingest_async_h2d_file_slice_p2p(
    transfer_manager: *const crate::pjrt_types::PJRT_AsyncHostToDeviceTransferManager,
    buffer_index: usize,
    file_path: &std::path::Path,
    file_offset_bytes: u64,
    strict_p2p: bool,
) -> Result<libtpu_core::hal::P2pTransferReport, LibTpuError> {
    // SAFETY: Caller guarantees `transfer_manager` is null or a valid `PJRT_AsyncHostToDeviceTransferManager*`.
    let tm = unsafe { transfer_manager.as_ref() }.ok_or(LibTpuError::NullPointer {
        parameter: "transfer_manager",
    })?;
    tm.inner
        .transfer_file_slice_p2p(buffer_index, file_path, file_offset_bytes, strict_p2p)
}

/// Creates an async host-to-device transfer manager (`PJRT_Client_CreateBuffersForAsyncHostToDevice`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Client_CreateBuffersForAsyncHostToDevice_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Client_CreateBuffersForAsyncHostToDevice_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Client_CreateBuffersForAsyncHostToDevice(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<
            crate::pjrt_types::PJRT_Client_CreateBuffersForAsyncHostToDevice_Args,
        >(raw_args, handle_client_create_buffers_for_async_h2d)
    }
}

/// Populates [`crate::pjrt_types::PJRT_Client_DmaMap_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Client_DmaMap_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Client_DmaMap_Args`].
unsafe fn handle_client_dma_map(
    args: &mut crate::pjrt_types::PJRT_Client_DmaMap_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `client` is null or a valid `PJRT_Client*`.
    let client = unsafe { args.client.as_ref() }.ok_or(LibTpuError::NullPointer {
        parameter: "client",
    })?;
    if args.data.is_null() {
        return Err(LibTpuError::NullPointer { parameter: "data" });
    }
    let base_addr = args.data as u64;
    let size = args.size.max(4096);
    client.inner.dma_map(base_addr, size)
}

/// Pins and maps a host memory region for zero-copy DMA (`PJRT_Client_DmaMap`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Client_DmaMap_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Client_DmaMap_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Client_DmaMap(raw_args: *mut std::ffi::c_void) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Client_DmaMap_Args>(
            raw_args,
            handle_client_dma_map,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_Client_DmaUnmap_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Client_DmaUnmap_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Client_DmaUnmap_Args`].
unsafe fn handle_client_dma_unmap(
    args: &mut crate::pjrt_types::PJRT_Client_DmaUnmap_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `client` is null or a valid `PJRT_Client*`.
    let client = unsafe { args.client.as_ref() }.ok_or(LibTpuError::NullPointer {
        parameter: "client",
    })?;
    if args.data.is_null() {
        return Err(LibTpuError::NullPointer { parameter: "data" });
    }
    let base_addr = args.data as u64;
    client.inner.dma_unmap(base_addr)
}

/// Unmaps a previously pinned DMA host memory region (`PJRT_Client_DmaUnmap`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Client_DmaUnmap_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Client_DmaUnmap_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Client_DmaUnmap(raw_args: *mut std::ffi::c_void) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Client_DmaUnmap_Args>(
            raw_args,
            handle_client_dma_unmap,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_Client_CreateAliasBuffer_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Client_CreateAliasBuffer_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Client_CreateAliasBuffer_Args`].
unsafe fn handle_client_create_alias_buffer(
    args: &mut crate::pjrt_types::PJRT_Client_CreateAliasBuffer_Args,
) -> Result<(), LibTpuError> {
    let buf = alloc_shaped_pjrt_buffer(
        args.client,
        ptr::null_mut(),
        args.memory,
        args.element_type,
        args.dims,
        args.num_dims,
    );
    args.alias_buffer = buf;
    args.fulfill_alias_buffer_cb = buf.cast();
    Ok(())
}

/// Creates an unfulfilled alias buffer (`PJRT_Client_CreateAliasBuffer`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Client_CreateAliasBuffer_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Client_CreateAliasBuffer_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Client_CreateAliasBuffer(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Client_CreateAliasBuffer_Args>(
            raw_args,
            handle_client_create_alias_buffer,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_Client_FulfillAliasBuffer_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Client_FulfillAliasBuffer_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Client_FulfillAliasBuffer_Args`].
unsafe fn handle_client_fulfill_alias_buffer(
    args: &mut crate::pjrt_types::PJRT_Client_FulfillAliasBuffer_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `fulfill_alias_buffer_cb` and `buffer` are null or valid `PJRT_Buffer*` handles.
    let (alias_opt, real_opt) = unsafe {
        (
            args.fulfill_alias_buffer_cb.cast::<PJRT_Buffer>().as_ref(),
            args.buffer.as_ref(),
        )
    };
    if let Some(alias_buf) = alias_opt {
        if args.status_code != 0 {
            let msg = if args.error_message.is_null() {
                format!("alias fulfillment failed with code {}", args.status_code)
            } else {
                // SAFETY: `error_message` points to `error_message_size` bytes.
                let slice = unsafe {
                    std::slice::from_raw_parts(
                        args.error_message.cast::<u8>(),
                        args.error_message_size,
                    )
                };
                String::from_utf8_lossy(slice).into_owned()
            };
            alias_buf
                .inner
                .set_error(LibTpuError::EventFailed { reason: msg });
        } else if let Some(real_buf) = real_opt {
            let _ = alias_buf.inner.fulfill_from(&real_buf.inner);
        }
    }
    Ok(())
}

/// Fulfills an alias buffer with a concrete backing buffer (`PJRT_Client_FulfillAliasBuffer`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Client_FulfillAliasBuffer_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Client_FulfillAliasBuffer_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Client_FulfillAliasBuffer(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Client_FulfillAliasBuffer_Args>(
            raw_args,
            handle_client_fulfill_alias_buffer,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_Client_CreateErrorBuffer_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Client_CreateErrorBuffer_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Client_CreateErrorBuffer_Args`].
unsafe fn handle_client_create_error_buffer(
    args: &mut crate::pjrt_types::PJRT_Client_CreateErrorBuffer_Args,
) -> Result<(), LibTpuError> {
    let buf = alloc_shaped_pjrt_buffer(
        args.client,
        args.device,
        args.memory,
        args.element_type,
        args.dims,
        args.num_dims,
    );
    let msg = if args.error_message.is_null() {
        format!("error buffer code {}", args.error_code)
    } else {
        // SAFETY: `error_message` points to `error_message_size` bytes.
        let slice = unsafe {
            std::slice::from_raw_parts(args.error_message.cast::<u8>(), args.error_message_size)
        };
        String::from_utf8_lossy(slice).into_owned()
    };
    // SAFETY: `buf` is a valid heap-allocated `PJRT_Buffer*`.
    unsafe {
        (*buf)
            .inner
            .set_error(LibTpuError::EventFailed { reason: msg });
    }
    args.buffer = buf;
    Ok(())
}

/// Creates a buffer in an error state (`PJRT_Client_CreateErrorBuffer`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Client_CreateErrorBuffer_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Client_CreateErrorBuffer_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Client_CreateErrorBuffer(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Client_CreateErrorBuffer_Args>(
            raw_args,
            handle_client_create_error_buffer,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_Client_CreateUninitializedBuffer_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Client_CreateUninitializedBuffer_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Client_CreateUninitializedBuffer_Args`].
unsafe fn handle_client_create_uninitialized_buffer(
    args: &mut crate::pjrt_types::PJRT_Client_CreateUninitializedBuffer_Args,
) -> Result<(), LibTpuError> {
    args.buffer = alloc_shaped_pjrt_buffer(
        args.client,
        args.device,
        args.memory,
        args.element_type,
        args.dims,
        args.num_dims,
    );
    Ok(())
}

/// Creates an uninitialized device buffer (`PJRT_Client_CreateUninitializedBuffer`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Client_CreateUninitializedBuffer_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Client_CreateUninitializedBuffer_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Client_CreateUninitializedBuffer(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Client_CreateUninitializedBuffer_Args>(
            raw_args,
            handle_client_create_uninitialized_buffer,
        )
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! Unit tests for 2D/3D non-contiguous strided host-buffer gathering.
    #[allow(clippy::wildcard_imports)]
    use super::*;

    /// Verifies all element-width and stride-layout branches of [`resolve_host_buffer_bytes`] and [`gather_strided_2d_fast`].
    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_resolve_host_buffer_strided_2d_and_3d_branches() -> Result<(), LibTpuError> {
        let arena = [0x5A_u8; 512];
        // SAFETY: `arena` has 512 readable bytes covering every strided access below.
        unsafe {
            // 1. Padded outer row stride with contiguous inner `col_stride == elem_bytes` (`F32`, 4B)
            let dims_2d = [2_i64, 3_i64];
            let strides_padded_row = [16_i64, 4_i64];
            let out_padded = resolve_host_buffer_bytes(
                arena.as_ptr(),
                ElementType::F32,
                &dims_2d,
                24,
                strides_padded_row.as_ptr(),
                2,
            )?;
            assert_eq!(out_padded.len(), 24);

            // 2. 2-byte (`BF16`) non-pure-transpose strided (`row_stride != 2`, `col_stride != 2` -> `block = 8`)
            let strides_bf16 = [16_i64, 4_i64];
            let out_bf16 = resolve_host_buffer_bytes(
                arena.as_ptr(),
                ElementType::Bf16,
                &dims_2d,
                12,
                strides_bf16.as_ptr(),
                2,
            )?;
            assert_eq!(out_bf16.len(), 12);

            // 3. 8-byte (`F64`) pure transpose (`row_stride == 8`, `elem_bytes > 4` -> `block = 8`)
            let strides_f64_t = [8_i64, 16_i64];
            let out_f64 = resolve_host_buffer_bytes(
                arena.as_ptr(),
                ElementType::F64,
                &dims_2d,
                48,
                strides_f64_t.as_ptr(),
                2,
            )?;
            assert_eq!(out_f64.len(), 48);

            // 4. 1-byte (`U8`) pure transpose (`elem_bytes == 1` -> `_` match arm, `block = 16`)
            let strides_u8_t = [1_i64, 2_i64];
            let out_u8 = resolve_host_buffer_bytes(
                arena.as_ptr(),
                ElementType::U8,
                &dims_2d,
                6,
                strides_u8_t.as_ptr(),
                2,
            )?;
            assert_eq!(out_u8.len(), 6);

            // 5. 3D non-compact strided gather (routes through `StridedGatherSpec::gather_into_contiguous`)
            let dims_3d = [2_i64, 2_i64, 2_i64];
            let strides_3d = [4_i64, 8_i64, 16_i64];
            let out_3d = resolve_host_buffer_bytes(
                arena.as_ptr(),
                ElementType::F32,
                &dims_3d,
                32,
                strides_3d.as_ptr(),
                3,
            )?;
            assert_eq!(out_3d.len(), 32);

            // 6. Negative-stride 2D gather (`data_ptr` pointing to interior element `[0, 0]` at `+16`)
            let neg_src: [f32; 4] = [1.0, 2.0, 3.0, 4.0];
            let neg_dims = [2_i64, 2_i64];
            let neg_strides_2d = [-8_i64, 4_i64];
            let out_neg = resolve_host_buffer_bytes(
                neg_src.as_ptr().add(2).cast::<u8>(),
                ElementType::F32,
                &neg_dims,
                16,
                neg_strides_2d.as_ptr(),
                2,
            )?;
            let expected_neg: Vec<u8> = [3.0_f32, 4.0, 1.0, 2.0]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect();
            assert_eq!(out_neg.as_ref(), expected_neg.as_slice());

            // 7. Negative stride underflowing low synthetic pointer & overflowing i64::MIN / i64::MAX
            let low_ptr = std::ptr::without_provenance::<u8>(4);
            assert!(matches!(
                plan_strided_host_gather_proto(low_ptr, &neg_dims, &neg_strides_2d, 4),
                Err(LibTpuError::StridedGatherPlanInvalid(_))
            ));
            assert!(matches!(
                plan_strided_host_gather_proto(arena.as_ptr(), &[3_i64], &[i64::MIN], 4),
                Err(LibTpuError::StridedGatherPlanInvalid(_))
            ));
            assert!(matches!(
                plan_strided_host_gather_proto(
                    arena.as_ptr(),
                    &[2_i64, 2_i64],
                    &[-i64::MAX, -i64::MAX],
                    4
                ),
                Err(LibTpuError::StridedGatherPlanInvalid(_))
            ));
            assert!(matches!(
                plan_strided_host_gather_proto(
                    arena.as_ptr(),
                    &[2_i64, 2_i64],
                    &[i64::MAX, i64::MAX],
                    4
                ),
                Err(LibTpuError::StridedGatherPlanInvalid(_))
            ));
            assert!(matches!(
                plan_strided_host_gather_proto(arena.as_ptr(), &[2_i64], &[i64::MAX], 4),
                Err(LibTpuError::StridedGatherPlanInvalid(_))
            ));
        }

        // Phase 2 §5.2 `ingest_async_h2d_file_slice_p2p` null + valid file slice ingestion
        // SAFETY: Testing null pointer guard and valid owned `PJRT_AsyncHostToDeviceTransferManager`.
        unsafe {
            assert!(
                ingest_async_h2d_file_slice_p2p(
                    ptr::null(),
                    0,
                    std::path::Path::new("/nonexistent"),
                    0,
                    false
                )
                .is_err()
            );
            let mut create_args =
                crate::pjrt_types::PJRT_Client_CreateBuffersForAsyncHostToDevice_Args {
                    struct_size: size_of::<
                        crate::pjrt_types::PJRT_Client_CreateBuffersForAsyncHostToDevice_Args,
                    >(),
                    extension_start: ptr::null_mut(),
                    client: ptr::null_mut(),
                    shape_specs: ptr::null(),
                    num_shape_specs: 0,
                    device_layouts: ptr::null(),
                    num_device_layouts: 0,
                    memory: ptr::null_mut(),
                    transfer_manager: ptr::null_mut(),
                };
            let err = PJRT_Client_CreateBuffersForAsyncHostToDevice(
                ptr::addr_of_mut!(create_args).cast(),
            );
            assert!(err.is_null());
            assert!(!create_args.transfer_manager.is_null());
            let tmp_file =
                std::env::temp_dir().join(format!("libtpu_capi_p2p_{}.bin", std::process::id()));
            let _ = std::fs::write(&tmp_file, [0x11_u8; 64]);
            let rep = ingest_async_h2d_file_slice_p2p(
                create_args.transfer_manager,
                0,
                &tmp_file,
                0,
                false,
            )?;
            assert_eq!(rep.bytes_transferred, 16);
            let _ = std::fs::remove_file(&tmp_file);
            drop(Box::from_raw(create_args.transfer_manager));
        }
        Ok(())
    }
}
