//! Shared PJRT and `LibtpuSdk` FFI dispatchers and error/buffer helpers.

use crate::pjrt_types::{
    PJRT_Buffer, PJRT_Client, PJRT_Device, PJRT_DeviceDescription, PJRT_Error, PJRT_Event,
    PJRT_Memory, PJRT_TopologyDescription,
};
use crate::tpu_driver_types::LibtpuSdk_Error;
use libtpu_core::error::LibTpuError;
use libtpu_core::types::{DeviceId, ElementType, Shape};
use std::ffi::CString;
use std::os::raw::c_char;
use std::ptr;

/// Returns `true` if any pointer address in `addrs` is zero (`NULL`).
///
/// # Arguments
///
/// * `addrs` - Slice of pointer addresses cast to `usize`.
pub(crate) fn any_null(addrs: &[usize]) -> bool {
    addrs.contains(&0)
}

/// Helper to convert a Rust string into a sanitized [`CString`] without interior NUL errors.
///
/// # Arguments
///
/// * `text` - Input UTF-8 string.
#[inline(never)]
pub(crate) fn to_c_string(text: &str) -> CString {
    let sanitized: Vec<u8> = text.bytes().filter(|&b| b != 0).collect();
    // SAFETY: `sanitized` contains no zero bytes because `filter(|&b| b != 0)` removed them.
    unsafe { CString::from_vec_unchecked(sanitized) }
}

/// Allocates a heap-backed [`PJRT_Error`] from a [`LibTpuError`].
///
/// # Arguments
///
/// * `error` - The domain error to wrap.
#[cold]
#[inline(never)]
#[must_use]
pub fn box_pjrt_error(error: LibTpuError) -> *mut PJRT_Error {
    let c_message = to_c_string(&error.to_string());
    Box::into_raw(Box::new(PJRT_Error { error, c_message }))
}

/// Outlined cold helper allocating a [`LibTpuError::NullPointer`] [`PJRT_Error`].
///
/// # Arguments
///
/// * `parameter` - Static name of the null FFI parameter.
#[cold]
#[inline(never)]
#[must_use]
pub(crate) fn box_null_pjrt_error(parameter: &'static str) -> *mut PJRT_Error {
    box_pjrt_error(LibTpuError::NullPointer { parameter })
}

/// Outlined cold helper allocating a [`LibTpuError::InvalidStructSize`] [`PJRT_Error`].
///
/// # Arguments
///
/// * `struct_name` - Static name of the `#[repr(C)]` argument struct.
/// * `expected_min` - Minimum required `struct_size` in bytes.
/// * `actual` - Caller-supplied `struct_size` in bytes.
#[cold]
#[inline(never)]
#[must_use]
pub(crate) fn box_invalid_struct_size_pjrt_error(
    struct_name: &'static str,
    expected_min: usize,
    actual: usize,
) -> *mut PJRT_Error {
    box_pjrt_error(LibTpuError::InvalidStructSize {
        struct_name,
        expected_min,
        actual,
    })
}

/// Maximum number of recycled handles retained per thread in [`TLS_PJRT_BUFFER_SLAB`] and [`TLS_PJRT_EVENT_SLAB`].
const MAX_TLS_POOL_HANDLES: usize = 256;

/// Recycled heap allocation slot retaining a stable `Box<MaybeUninit<T>>` address inside a free-list.
#[repr(transparent)]
struct PooledBoxSlot<T>(Box<std::mem::MaybeUninit<T>>);

thread_local! {
    /// Per-thread slab free-list of uninitialized `PJRT_Buffer` heap allocations.
    pub(super) static TLS_PJRT_BUFFER_SLAB: std::cell::RefCell<Vec<PooledBoxSlot<PJRT_Buffer>>> =
        const { std::cell::RefCell::new(Vec::new()) };

    /// Per-thread slab free-list of uninitialized `PJRT_Event` heap allocations.
    pub(super) static TLS_PJRT_EVENT_SLAB: std::cell::RefCell<Vec<PooledBoxSlot<PJRT_Event>>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Allocates or reuses a thread-local pooled [`PJRT_Buffer`] handle box without heap churn.
///
/// # Arguments
///
/// * `buffer` - Initialized [`PJRT_Buffer`] value to place in a heap handle slot.
#[inline]
#[must_use]
pub(crate) fn alloc_pooled_pjrt_buffer(buffer: PJRT_Buffer) -> *mut PJRT_Buffer {
    let popped = TLS_PJRT_BUFFER_SLAB
        .try_with(|cell| cell.borrow_mut().pop())
        .ok()
        .flatten();
    if let Some(mut slot) = popped {
        slot.0.write(buffer);
        Box::into_raw(slot.0).cast::<PJRT_Buffer>()
    } else {
        Box::into_raw(Box::new(buffer))
    }
}

/// Deletes the inner core buffer, drops `buffer` in place, and returns its backing box
/// to [`TLS_PJRT_BUFFER_SLAB`] when capacity permits.
///
/// # Arguments
///
/// * `buffer` - Non-null `PJRT_Buffer*` allocated by [`alloc_pooled_pjrt_buffer`] or `Box::into_raw`.
///
/// # Safety
///
/// `buffer` must be a valid, uniquely owned heap-allocated `PJRT_Buffer*`.
#[inline]
pub(crate) unsafe fn recycle_pooled_pjrt_buffer(buffer: *mut PJRT_Buffer) {
    // SAFETY: `MaybeUninit<PJRT_Buffer>` is `#[repr(transparent)]` over `PJRT_Buffer` and `buffer` is uniquely owned.
    let mut slot = unsafe { Box::from_raw(buffer.cast::<std::mem::MaybeUninit<PJRT_Buffer>>()) };
    // SAFETY: `buffer` points to an initialized `PJRT_Buffer` which we delete and drop exactly once.
    unsafe {
        let buf_ref = slot.assume_init_mut();
        let _ = buf_ref.inner.delete();
        ptr::drop_in_place(buf_ref);
    }
    let _ = TLS_PJRT_BUFFER_SLAB.try_with(|cell| {
        let mut vec = cell.borrow_mut();
        if vec.len() < MAX_TLS_POOL_HANDLES {
            vec.push(PooledBoxSlot(slot));
        }
    });
}

/// Allocates or reuses a thread-local pooled [`PJRT_Event`] handle box without heap churn.
///
/// # Arguments
///
/// * `event` - Initialized [`PJRT_Event`] value to place in a heap handle slot.
#[must_use]
pub(crate) fn alloc_pooled_pjrt_event(event: PJRT_Event) -> *mut PJRT_Event {
    let popped = TLS_PJRT_EVENT_SLAB
        .try_with(|cell| cell.borrow_mut().pop())
        .ok()
        .flatten();
    if let Some(mut slot) = popped {
        slot.0.write(event);
        Box::into_raw(slot.0).cast::<PJRT_Event>()
    } else {
        Box::into_raw(Box::new(event))
    }
}

/// Drops `event` in place and returns its backing box to `TLS_PJRT_EVENT_SLAB` when capacity permits.
///
/// # Arguments
///
/// * `event` - Non-null `PJRT_Event*` allocated by `alloc_pooled_pjrt_event` or `Box::into_raw`.
///
/// # Safety
///
/// `event` must be a valid, uniquely owned heap-allocated `PJRT_Event*`.
pub unsafe fn recycle_pooled_pjrt_event(event: *mut PJRT_Event) {
    // SAFETY: Caller guarantees `event` is a valid, uniquely owned heap-allocated `PJRT_Event*`.
    let unparked = match unsafe {
        crate::pjrt_event_slab::global_lock_free_pjrt_event_slab().try_recycle_ready(event)
    } {
        Ok(()) => return,
        Err(ptr) => ptr,
    };
    // SAFETY: `MaybeUninit<PJRT_Event>` is `#[repr(transparent)]` over `PJRT_Event` and `unparked` is uniquely owned.
    let mut slot = unsafe { Box::from_raw(unparked.cast::<std::mem::MaybeUninit<PJRT_Event>>()) };
    // SAFETY: `unparked` points to an initialized `PJRT_Event` which we drop exactly once.
    unsafe {
        ptr::drop_in_place(slot.assume_init_mut());
    }
    let _ = TLS_PJRT_EVENT_SLAB.try_with(|cell| {
        let mut vec = cell.borrow_mut();
        if vec.len() < MAX_TLS_POOL_HANDLES {
            vec.push(PooledBoxSlot(slot));
        }
    });
}

/// Returns `(pooled_buffer_slots, pooled_event_slots)` currently resident on the calling thread's slab free-lists.
#[must_use]
pub fn pooled_handle_slab_counts() -> (usize, usize) {
    let bufs = TLS_PJRT_BUFFER_SLAB
        .try_with(|c| c.borrow().len())
        .unwrap_or(0);
    let evs = TLS_PJRT_EVENT_SLAB
        .try_with(|c| c.borrow().len())
        .unwrap_or(0);
    (bufs, evs)
}

/// Allocates a pooled, immediately completed [`PJRT_Event`].
#[must_use]
pub(crate) fn box_ready_event() -> *mut PJRT_Event {
    if let Some(reused) =
        crate::pjrt_event_slab::global_lock_free_pjrt_event_slab().try_checkout_ready()
    {
        return reused;
    }
    alloc_pooled_pjrt_event(PJRT_Event {
        inner: libtpu_core::pjrt::PjrtCoreEvent::ready_ok(),
    })
}

/// Allocates a heap-backed [`LibtpuSdk_Error`] from a [`LibTpuError`].
///
/// # Arguments
///
/// * `error` - The domain error to wrap.
#[cold]
#[inline(never)]
#[must_use]
pub fn box_sdk_error(error: &LibTpuError) -> *mut LibtpuSdk_Error {
    let c_message = to_c_string(&error.to_string());
    Box::into_raw(Box::new(LibtpuSdk_Error {
        error: error.clone(),
        code: error.sdk_error_code().as_raw(),
        c_message,
    }))
}

/// Monotonic counter recording `PJRT_Api` vtable dispatches.
static PJRT_SLOT_DISPATCH_COUNT: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Returns the cumulative number of `PJRT_Api` slot dispatches.
#[must_use]
pub fn pjrt_slot_dispatch_count() -> u64 {
    PJRT_SLOT_DISPATCH_COUNT.load(std::sync::atomic::Ordering::Relaxed)
}

/// Non-generic `catch_unwind` FFI trampoline deduplicating unwinding landing pads across all
/// `535+` `extern "C"` wrappers in `libtpu-c-api` (`Phase 6` §9.2).
///
/// # Arguments
///
/// * `body` - Type-erased single-shot closure executed inside `catch_unwind`.
#[inline(never)]
pub(crate) fn invoke_erased_ffi_unwind(body: &mut dyn FnMut()) -> bool {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(body)).is_ok()
}

/// Non-generic cold status-marshaling FFI trampoline converting a dynamic
/// `&mut dyn FnMut() -> LibTpuResult<()>` result (or caught panic) into `*mut PJRT_Error` (`Phase 6` §9.2).
///
/// # Arguments
///
/// * `body` - Type-erased fallible FFI handler body.
#[inline(never)]
pub(crate) fn dispatch_pjrt_status_dyn(
    body: &mut dyn FnMut() -> libtpu_core::error::LibTpuResult<()>,
) -> *mut PJRT_Error {
    let mut out_ptr: *mut PJRT_Error = ptr::null_mut();
    let ok = invoke_erased_ffi_unwind(&mut || {
        if let Err(err) = body() {
            out_ptr = box_pjrt_error(err);
        }
    });
    if ok { out_ptr } else { ffi_panic_pjrt_error() }
}

/// Executes a single-shot `FnOnce() -> LibTpuResult<()>` through [`dispatch_pjrt_status_dyn`]
/// without monomorphizing `catch_unwind` or [`box_pjrt_error`].
///
/// # Arguments
///
/// * `f` - Single-shot fallible FFI closure.
#[inline]
pub(crate) fn dispatch_pjrt_status_once<F>(f: F) -> *mut PJRT_Error
where
    F: FnOnce() -> libtpu_core::error::LibTpuResult<()>,
{
    let mut opt = Some(f);
    dispatch_pjrt_status_dyn(&mut || opt.take().map_or(Ok(()), |func| func()))
}

/// Executes `f` inside [`invoke_erased_ffi_unwind`], returning `fallback` if a panic occurs
/// so an unwinding panic can never cross an `extern "C"` ABI boundary.
///
/// # Arguments
///
/// * `fallback` - Value returned if `f` panics.
/// * `f` - Closure executing the FFI entrypoint body.
#[inline]
pub(crate) fn ffi_catch_unwind<T, F: FnOnce() -> T>(fallback: T, f: F) -> T {
    let mut slot = Some(f);
    let mut out: Option<T> = None;
    let ok = invoke_erased_ffi_unwind(&mut || {
        let _ = slot.take().map(|func| {
            out = Some(func());
        });
    });
    out.filter(|_| ok).unwrap_or(fallback)
}

/// Allocates a [`PJRT_Error`] representing a caught FFI boundary panic (`InternalError`).
#[cold]
#[inline(never)]
pub(crate) fn ffi_panic_pjrt_error() -> *mut PJRT_Error {
    box_pjrt_error(LibTpuError::InternalError {
        context: String::from("Rust panic caught at C ABI boundary"),
    })
}

/// Validates `struct_size` of a PJRT argument struct (`PJRT_CheckMatchingStructSizes`).
///
/// # Arguments
///
/// * `raw_args` - Generic PJRT argument structure pointer whose first field is `size_t struct_size`.
///
/// # Safety
///
/// `raw_args` may be null or a valid pointer to a PJRT args struct beginning with `usize`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_CheckMatchingStructSizes(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    ffi_catch_unwind(ptr::null_mut(), || {
        if raw_args.is_null() {
            return box_null_pjrt_error("args");
        }
        // SAFETY: `raw_args` is non-null and starts with `usize struct_size`.
        let actual_size = unsafe { *raw_args.cast::<usize>() };
        if actual_size < size_of::<usize>() {
            return box_invalid_struct_size_pjrt_error(
                "PJRT_Args",
                size_of::<usize>(),
                actual_size,
            );
        }
        PJRT_SLOT_DISPATCH_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        ptr::null_mut()
    })
}

/// Invokes a strongly-typed `unsafe fn(&mut T)` from a type-erased reference.
///
/// # Arguments
///
/// * `raw_args` - Raw pointer to the `T` argument structure.
/// * `handler_ref` - Type-erased pointer to the `unsafe fn(&mut T)` callback.
///
/// # Safety
///
/// `raw_args` must point to a valid `T` and `handler_ref` must point to `unsafe fn(&mut T)`.
unsafe fn invoke_typed_pjrt_void_handler<T>(
    raw_args: *mut std::ffi::c_void,
    handler_ref: *const std::ffi::c_void,
) {
    // SAFETY: `handler_ref` points to `handler` on the stack of `dispatch_typed_pjrt_void_args`.
    let handler = unsafe { *handler_ref.cast::<unsafe fn(&mut T)>() };
    // SAFETY: `raw_args` was validated non-null by `dispatch_erased_pjrt_void_args`.
    unsafe {
        handler(&mut *raw_args.cast::<T>());
    }
}

/// Non-generic void dispatcher backing [`dispatch_typed_pjrt_void_args`].
///
/// # Arguments
///
/// * `raw_args` - Raw pointer to the `PJRT_Error_*_Args` structure.
/// * `handler_ref` - Type-erased pointer to the strongly-typed callback.
/// * `invoker` - Monomorphized trampoline invoking the strongly-typed callback.
///
/// # Safety
///
/// `raw_args` must be null or point to a valid `T`.
pub(crate) unsafe fn dispatch_erased_pjrt_void_args(
    raw_args: *mut std::ffi::c_void,
    handler_ref: *const std::ffi::c_void,
    invoker: unsafe fn(*mut std::ffi::c_void, *const std::ffi::c_void),
) {
    ffi_catch_unwind((), || {
        if !raw_args.is_null() {
            PJRT_SLOT_DISPATCH_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            // SAFETY: `raw_args` is non-null.
            unsafe {
                invoker(raw_args, handler_ref);
            }
        }
    });
}

/// Validates `raw_args != null` and dispatches to a strongly-typed `&mut T` void handler.
///
/// # Arguments
///
/// * `raw_args` - Raw pointer to a `#[repr(C)]` `PJRT_Error_*_Args` structure of type `T`.
/// * `handler` - Strongly-typed callback invoked with `&mut T`.
///
/// # Safety
///
/// `raw_args` must be null or point to a valid `T` structure.
#[inline]
pub(crate) unsafe fn dispatch_typed_pjrt_void_args<T>(
    raw_args: *mut std::ffi::c_void,
    handler: unsafe fn(&mut T),
) {
    let handler_ref = ptr::from_ref(&handler).cast::<std::ffi::c_void>();
    // SAFETY: Caller upholds `raw_args` contract; `handler_ref` points to `handler`.
    unsafe {
        dispatch_erased_pjrt_void_args(raw_args, handler_ref, invoke_typed_pjrt_void_handler::<T>);
    }
}

/// Invokes a strongly-typed `unsafe fn(&mut T) -> Result<(), LibTpuError>` handler.
///
/// # Arguments
///
/// * `raw_args` - Raw pointer to the validated `T` argument structure.
/// * `handler_ref` - Type-erased pointer to the `unsafe fn(&mut T) -> Result<(), LibTpuError>` callback.
///
/// # Safety
///
/// `raw_args` must point to a valid `T` and `handler_ref` must point to `unsafe fn(&mut T) -> Result<(), LibTpuError>`.
unsafe fn invoke_typed_pjrt_handler<T: crate::pjrt_types::PjrtArgsStruct>(
    raw_args: *mut std::ffi::c_void,
    handler_ref: *const std::ffi::c_void,
) -> Result<(), LibTpuError> {
    // SAFETY: `handler_ref` points to `handler` on the stack of `dispatch_typed_pjrt_args`.
    let handler = unsafe { *handler_ref.cast::<unsafe fn(&mut T) -> Result<(), LibTpuError>>() };
    // SAFETY: `raw_args` was validated non-null and begins with `usize struct_size`.
    let actual_size = unsafe { *raw_args.cast::<usize>() };
    if actual_size >= size_of::<T>() {
        // SAFETY: `raw_args` points to at least `size_of::<T>()` initialized bytes.
        return unsafe { handler(&mut *raw_args.cast::<T>()) };
    }
    let mut bounce = std::mem::MaybeUninit::<T>::zeroed();
    let copy_in = actual_size.min(size_of::<T>());
    // SAFETY: `raw_args` has `copy_in` readable bytes and `bounce` has `size_of::<T>()` writable bytes.
    unsafe {
        ptr::copy_nonoverlapping(
            raw_args.cast::<u8>(),
            bounce.as_mut_ptr().cast::<u8>(),
            copy_in,
        );
    }
    // SAFETY: All `T` fields in `PJRT_*_Args` are `usize`, raw pointers, `i32`/`i64`, or `bool`/`u8`
    // (`0` is a valid bit-pattern for every field), overwritten up to `copy_in` from caller bytes.
    let res = unsafe { handler(&mut *bounce.as_mut_ptr()) };
    if res.is_ok() {
        let copy_out = T::writeback_size(actual_size);
        // SAFETY: Caller struct has `copy_out` writable bytes (`actual_size`, or `32` for `PJRT_Plugin_Attributes_Args`).
        unsafe {
            ptr::copy_nonoverlapping(
                bounce.as_ptr().cast::<u8>(),
                raw_args.cast::<u8>(),
                copy_out,
            );
        }
    }
    res
}

/// Non-generic validation and error-conversion dispatcher backing [`dispatch_typed_pjrt_args`].
///
/// # Arguments
///
/// * `raw_args` - Raw pointer to the `PJRT_*_Args` structure.
/// * `expected_size` - Minimum required `struct_size` in bytes.
/// * `struct_name` - Static name of the `PJRT_*_Args` structure for diagnostics.
/// * `handler_ref` - Type-erased pointer to the strongly-typed callback.
/// * `invoker` - Monomorphized trampoline invoking the strongly-typed callback.
///
/// # Safety
///
/// `raw_args` must be null or point to a `PJRT_*_Args` structure of at least `expected_size` bytes.
pub(crate) unsafe fn dispatch_erased_pjrt_args(
    raw_args: *mut std::ffi::c_void,
    expected_size: usize,
    struct_name: &'static str,
    handler_ref: *const std::ffi::c_void,
    invoker: unsafe fn(*mut std::ffi::c_void, *const std::ffi::c_void) -> Result<(), LibTpuError>,
) -> *mut PJRT_Error {
    dispatch_pjrt_status_once(|| {
        PJRT_SLOT_DISPATCH_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if raw_args.is_null() {
            return Err(LibTpuError::NullPointer { parameter: "args" });
        }
        // SAFETY: `raw_args` is non-null and starts with `struct_size: usize`.
        let actual_size = unsafe { *raw_args.cast::<usize>() };
        if actual_size < size_of::<usize>() {
            return Err(LibTpuError::InvalidStructSize {
                struct_name: "PJRT_Args",
                expected_min: size_of::<usize>(),
                actual: actual_size,
            });
        }
        PJRT_SLOT_DISPATCH_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        maybe_trace_pjrt_dispatch(
            std::env::var_os("LIBTPU_TRACE_PJRT").is_some(),
            struct_name,
            actual_size,
        );
        if actual_size < expected_size {
            return Err(LibTpuError::InvalidStructSize {
                struct_name,
                expected_min: expected_size,
                actual: actual_size,
            });
        }
        // SAFETY: `raw_args` is non-null and has at least `expected_size` bytes.
        unsafe { invoker(raw_args, handler_ref) }
    })
}

/// Emits a diagnostic trace line to stderr when `trace_enabled` (`LIBTPU_TRACE_PJRT`) is active.
///
/// # Arguments
///
/// * `trace_enabled` - Whether `LIBTPU_TRACE_PJRT` is set in the process environment.
/// * `struct_name` - Rust type name of the dispatched `PJRT_*_Args` structure.
/// * `actual_size` - Caller-supplied `struct_size` byte count.
#[cold]
#[inline(never)]
pub(crate) fn maybe_trace_pjrt_dispatch(
    trace_enabled: bool,
    struct_name: &str,
    actual_size: usize,
) {
    if trace_enabled {
        eprintln!("[PJRT] {struct_name} (sz={actual_size})");
    }
}

/// Validates a `PJRT_*_Args` pointer against `T::MIN_STRUCT_SIZE` and invokes `handler`.
///
/// # Arguments
///
/// * `raw_args` - Raw pointer to a `#[repr(C)]` `PJRT_*_Args` structure of type `T`.
/// * `handler` - Strongly-typed callback invoked with `&mut T` when `raw_args` is valid.
///
/// # Safety
///
/// `raw_args` must be null or point to a `T` structure whose first field is `struct_size: usize`.
#[inline]
pub(crate) unsafe fn dispatch_typed_pjrt_args<T: crate::pjrt_types::PjrtArgsStruct>(
    raw_args: *mut std::ffi::c_void,
    handler: unsafe fn(&mut T) -> Result<(), LibTpuError>,
) -> *mut PJRT_Error {
    let handler_ref = ptr::from_ref(&handler).cast::<std::ffi::c_void>();
    // SAFETY: Caller upholds `raw_args` contract; `handler_ref` points to `handler`.
    unsafe {
        dispatch_erased_pjrt_args(
            raw_args,
            T::effective_min_struct_size(),
            std::any::type_name::<T>(),
            handler_ref,
            invoke_typed_pjrt_handler::<T>,
        )
    }
}

/// Deleter callback for heap-allocated [`crate::pjrt_types::PjrtSerializedArtifact`] holders.
///
/// Used by `PJRT_SerializedExecutable`, `PJRT_SerializedTopology`,
/// `PJRT_SerializedDeviceAssignment`, and `PJRT_SerializedCompileOptions`.
///
/// # Arguments
///
/// * `holder` - Opaque [`crate::pjrt_types::PjrtSerializedArtifact`] pointer.
#[unsafe(no_mangle)]
pub extern "C" fn pjrt_serialized_artifact_deleter(holder: *mut std::ffi::c_void) {
    crate::pjrt_helpers::ffi_catch_unwind((), || {
        if !holder.is_null() {
            // SAFETY: `holder` was allocated via `Box::into_raw(Box::new(PjrtSerializedArtifact { .. }))`.
            unsafe {
                drop(Box::from_raw(
                    holder.cast::<crate::pjrt_types::PjrtSerializedArtifact>(),
                ));
            }
        }
    });
}

/// Backwards-compatible alias for [`pjrt_serialized_artifact_deleter`].
///
/// # Arguments
///
/// * `holder` - Opaque serialized artifact holder pointer.
#[unsafe(no_mangle)]
pub extern "C" fn pjrt_serialized_noop_deleter(holder: *mut std::ffi::c_void) {
    crate::pjrt_helpers::ffi_catch_unwind((), || {
        pjrt_serialized_artifact_deleter(holder);
    });
}

/// Allocates a heap-owned [`crate::pjrt_types::PjrtSerializedArtifact`] tuple.
///
/// # Arguments
///
/// * `bytes` - Owned serialized byte buffer to wrap.
pub(crate) fn box_serialized_artifact(
    bytes: Vec<u8>,
) -> (
    *const c_char,
    usize,
    *mut crate::pjrt_types::PjrtSerializedArtifact,
) {
    let mut holder = Box::new(crate::pjrt_types::PjrtSerializedArtifact {
        raw: crate::extensions::PJRT_ExecutableMetadata {
            serialized_metadata: ptr::null(),
            serialized_metadata_size: bytes.len(),
        },
        bytes,
    });
    let ptr = holder.bytes.as_ptr().cast::<c_char>();
    let len = holder.bytes.len();
    holder.raw.serialized_metadata = ptr;
    (ptr, len, Box::into_raw(holder))
}

/// Wraps a [`libtpu_core::pjrt::PjrtCoreTopology`] into a boxed [`PJRT_TopologyDescription`].
///
/// # Arguments
///
/// * `core_topo` - Core topology instance to wrap.
pub(crate) fn box_topology_description(
    core_topo: libtpu_core::pjrt::PjrtCoreTopology,
) -> *mut PJRT_TopologyDescription {
    let mut desc_ptrs = Vec::with_capacity(core_topo.device_descriptions.len());
    for desc in &core_topo.device_descriptions {
        desc_ptrs.push(Box::into_raw(Box::new(PJRT_DeviceDescription::new(
            desc.clone(),
        ))));
    }
    Box::into_raw(Box::new(PJRT_TopologyDescription {
        inner: core_topo,
        desc_ptrs,
        is_subslice: std::sync::atomic::AtomicBool::new(false),
        ext_arena: parking_lot::Mutex::new(Vec::new()),
    }))
}

/// Allocates a boxed [`PJRT_TopologyDescription`] from the global init config.
pub(crate) fn box_default_topology_description() -> *mut PJRT_TopologyDescription {
    let cfg = libtpu_core::config::global_init_config();
    let hal = libtpu_core::hal::SimulatedTpuHal::new(&cfg);
    let spec = hal.topology_spec();
    box_topology_description(libtpu_core::pjrt::PjrtCoreTopology::new(spec))
}

/// Strictly validates `raw_element_type` and `dims_ptr` and allocates a [`PJRT_Buffer`] on `client_ptr`, `device_ptr`, and `memory_ptr`.
///
/// # Arguments
///
/// * `client_ptr` - Optional owning `PJRT_Client*`.
/// * `device_ptr` - Optional target `PJRT_Device*`.
/// * `memory_ptr` - Optional target `PJRT_Memory*`.
/// * `raw_element_type` - Raw `PJRT_Buffer_Type` (`i32`).
/// * `dims_ptr` - Optional dimensions array pointer.
/// * `num_dims` - Number of dimensions.
///
/// # Errors
///
/// Returns [`LibTpuError`] if `raw_element_type` or `dims_ptr` is invalid.
///
/// # Safety
///
/// `client_ptr`, `device_ptr`, `memory_ptr`, and `dims_ptr` must be null or valid pointers.
#[inline]
pub unsafe fn alloc_shaped_pjrt_buffer_checked(
    client_ptr: *mut PJRT_Client,
    device_ptr: *mut PJRT_Device,
    memory_ptr: *mut PJRT_Memory,
    raw_element_type: i32,
    dims_ptr: *const i64,
    num_dims: usize,
) -> Result<*mut PJRT_Buffer, LibTpuError> {
    let elem = ElementType::from_raw(raw_element_type)?;
    let dims = if dims_ptr.is_null() {
        vec![4]
    } else {
        // SAFETY: `dims_ptr` is non-null and points to `num_dims` `i64` elements.
        unsafe { std::slice::from_raw_parts(dims_ptr, num_dims).to_vec() }
    };
    let _shape = Shape::new(elem, dims, None, None)?;
    Ok(alloc_shaped_pjrt_buffer(
        client_ptr,
        device_ptr,
        memory_ptr,
        raw_element_type,
        dims_ptr,
        num_dims,
    ))
}

/// Allocates a [`PJRT_Buffer`] on `client_ptr`, `device_ptr`, and `memory_ptr`.
///
/// # Arguments
///
/// * `client_ptr` - Optional owning `PJRT_Client*`.
/// * `device_ptr` - Optional target `PJRT_Device*`.
/// * `memory_ptr` - Optional target `PJRT_Memory*`.
/// * `raw_element_type` - Raw `PJRT_Buffer_Type` (`i32`).
/// * `dims_ptr` - Optional dimensions array pointer.
/// * `num_dims` - Number of dimensions.
pub(crate) fn alloc_shaped_pjrt_buffer(
    client_ptr: *mut PJRT_Client,
    device_ptr: *mut PJRT_Device,
    memory_ptr: *mut PJRT_Memory,
    raw_element_type: i32,
    dims_ptr: *const i64,
    num_dims: usize,
) -> *mut PJRT_Buffer {
    let elem = ElementType::from_raw(raw_element_type).unwrap_or(ElementType::F32);
    let dims = if dims_ptr.is_null() {
        vec![4]
    } else {
        // SAFETY: `dims_ptr` is non-null and points to `num_dims` `i64` elements.
        unsafe { std::slice::from_raw_parts(dims_ptr, num_dims).to_vec() }
    };
    let shape = Shape::new(elem, dims, None, None).unwrap_or_else(|_| Shape {
        element_type: ElementType::F32,
        dims: vec![4],
        dynamic_dims: vec![false],
        layout: libtpu_core::types::MemoryLayout::default_tpu_tiled(1),
    });
    // SAFETY: `client_ptr`, `device_ptr`, and `memory_ptr` are null or valid C handles.
    let effective_dev_ptr = unsafe {
        if !device_ptr.is_null() {
            device_ptr
        } else if let Some(mem_ref) = memory_ptr.as_ref() {
            mem_ref
                .addressable_by_device_ptrs
                .first()
                .copied()
                .unwrap_or(ptr::null_mut())
        } else if let Some(client_ref) = client_ptr.as_ref() {
            client_ref
                .addressable_device_ptrs
                .first()
                .copied()
                .unwrap_or(ptr::null_mut())
        } else {
            ptr::null_mut()
        }
    };
    // SAFETY: `effective_dev_ptr` is null or a valid `PJRT_Device*`.
    let (resolved_dev_ptr, resolved_mem_ptr, dev_id, mem_id, hal) = unsafe {
        effective_dev_ptr.as_ref().map_or_else(
            || {
                let cfg = libtpu_core::config::global_init_config();
                (
                    effective_dev_ptr,
                    memory_ptr,
                    DeviceId(0),
                    libtpu_core::types::MemorySpaceId(0),
                    libtpu_core::hal::create_default_hal(&cfg),
                )
            },
            |dev_ref| {
                let mem_out = if memory_ptr.is_null() {
                    dev_ref.default_memory_ptr
                } else {
                    memory_ptr
                };
                (
                    effective_dev_ptr,
                    mem_out,
                    dev_ref.inner.description.spec.device_id,
                    dev_ref.inner.default_memory_id,
                    std::sync::Arc::clone(&dev_ref.hal),
                )
            },
        )
    };
    let on_dev = shape.on_device_byte_size();
    let addr = hal
        .allocate_device_memory(dev_id, libtpu_core::types::MemoryKind::DeviceHbm, on_dev)
        .unwrap_or(libtpu_core::types::DeviceAddress(0x10_0000));
    let core_buf = libtpu_core::pjrt::PjrtCoreBuffer::new(dev_id, mem_id, shape, addr, hal);
    Box::into_raw(Box::new(PJRT_Buffer::new(
        core_buf,
        resolved_dev_ptr,
        resolved_mem_ptr,
    )))
}

/// Allocates a default 4-element `F32` [`PJRT_Buffer`] on `device_ptr` and `memory_ptr`.
///
/// # Arguments
///
/// * `device_ptr` - Optional target `PJRT_Device*`.
/// * `memory_ptr` - Optional target `PJRT_Memory*`.
pub(crate) fn alloc_default_pjrt_buffer(
    device_ptr: *mut PJRT_Device,
    memory_ptr: *mut PJRT_Memory,
) -> *mut PJRT_Buffer {
    alloc_shaped_pjrt_buffer(ptr::null_mut(), device_ptr, memory_ptr, 11, ptr::null(), 0)
}

/// Global registry of binary-safe heap byte buffers allocated via [`alloc_c_byte_buf`].
static LIVE_C_BYTE_BUFS: std::sync::OnceLock<
    parking_lot::Mutex<std::collections::BTreeMap<usize, Box<[u8]>>>,
> = std::sync::OnceLock::new();

/// Returns a reference to the process-wide [`LIVE_C_BYTE_BUFS`] map.
fn live_c_byte_bufs() -> &'static parking_lot::Mutex<std::collections::BTreeMap<usize, Box<[u8]>>> {
    LIVE_C_BYTE_BUFS.get_or_init(|| parking_lot::Mutex::new(std::collections::BTreeMap::new()))
}

/// Allocates a binary-safe heap byte buffer preserving embedded `0x00` and `0x80..=0xFF` bytes verbatim while appending a trailing `0x00` sentinel for C-string callers
///
/// (`TpuConfigurationApi_FreeCharArray`).
///
/// # Arguments
///
/// * `bytes` - Raw binary payload slice to copy into heap storage.
#[must_use]
pub(crate) fn alloc_c_byte_buf(bytes: &[u8]) -> *mut c_char {
    let mut vec_buf = Vec::with_capacity(bytes.len().saturating_add(1));
    vec_buf.extend_from_slice(bytes);
    vec_buf.push(0);
    let mut boxed = vec_buf.into_boxed_slice();
    let raw_ptr = boxed.as_mut_ptr().cast::<c_char>();
    live_c_byte_bufs().lock().insert(raw_ptr as usize, boxed);
    raw_ptr
}

/// Frees a heap buffer previously returned by [`alloc_c_byte_buf`] or `CString::into_raw`.
///
/// # Arguments
///
/// * `ptr` - Pointer to heap buffer, or null.
///
/// # Safety
///
/// If `ptr` is non-null and was not allocated by [`alloc_c_byte_buf`], it must have been allocated
/// via `CString::into_raw`.
pub(crate) unsafe fn free_c_byte_buf(ptr: *mut c_char) {
    if ptr.is_null() {
        return;
    }
    if live_c_byte_bufs().lock().remove(&(ptr as usize)).is_some() {
        return;
    }
    // SAFETY: Caller guarantees non-registry `ptr` originated from `CString::into_raw`.
    unsafe {
        drop(CString::from_raw(ptr));
    }
}

/// Global type-indexed set of live opaque extension/driver handles allocated on the Rust heap.
static LIVE_TYPED_HANDLES: std::sync::OnceLock<
    parking_lot::Mutex<std::collections::BTreeSet<(std::any::TypeId, usize)>>,
> = std::sync::OnceLock::new();

/// Returns a reference to the process-wide [`LIVE_TYPED_HANDLES`] registry.
fn live_typed_handles()
-> &'static parking_lot::Mutex<std::collections::BTreeSet<(std::any::TypeId, usize)>> {
    LIVE_TYPED_HANDLES.get_or_init(|| parking_lot::Mutex::new(std::collections::BTreeSet::new()))
}

/// Fast atomic count of registered `PJRT_Event` handles in [`LIVE_TYPED_HANDLES`] so synchronous [`PJRT_Event_Destroy`](crate::pjrt_error_api::PJRT_Event_Destroy) avoids
///
/// locking [`LIVE_TYPED_HANDLES`] when no cross-host async `PJRT_Event` handles are active.
static LIVE_REGISTERED_EVENT_COUNT: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Inserts `(type_id, addr)` into [`LIVE_TYPED_HANDLES`].
///
/// # Arguments
///
/// * `type_id` - Rust [`std::any::TypeId`] of the boxed handle type.
/// * `addr` - Heap pointer address cast to `usize`.
fn register_live_handle_entry(type_id: std::any::TypeId, addr: usize) {
    live_typed_handles().lock().insert((type_id, addr));
    if type_id == std::any::TypeId::of::<PJRT_Event>() {
        LIVE_REGISTERED_EVENT_COUNT.fetch_add(1, std::sync::atomic::Ordering::Release);
    }
}

/// Checks whether `(type_id, addr)` is non-zero and present in [`LIVE_TYPED_HANDLES`].
///
/// # Arguments
///
/// * `type_id` - Rust [`std::any::TypeId`] of the boxed handle type.
/// * `addr` - Candidate pointer address cast to `usize`.
#[must_use]
fn contains_live_handle_entry(type_id: std::any::TypeId, addr: usize) -> bool {
    addr != 0 && live_typed_handles().lock().contains(&(type_id, addr))
}

/// Removes `(type_id, addr)` from [`LIVE_TYPED_HANDLES`], returning `true` when it was present.
///
/// # Arguments
///
/// * `type_id` - Rust [`std::any::TypeId`] of the boxed handle type.
/// * `addr` - Candidate pointer address cast to `usize`.
#[must_use]
fn remove_live_handle_entry(type_id: std::any::TypeId, addr: usize) -> bool {
    let is_event = type_id == std::any::TypeId::of::<PJRT_Event>();
    if addr == 0
        || (is_event && LIVE_REGISTERED_EVENT_COUNT.load(std::sync::atomic::Ordering::Acquire) == 0)
    {
        return false;
    }
    let removed = live_typed_handles().lock().remove(&(type_id, addr));
    if removed && is_event {
        let _ = LIVE_REGISTERED_EVENT_COUNT.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
    }
    removed
}

/// Boxes `value` on the heap, records its typed address in [`LIVE_TYPED_HANDLES`], and returns `*mut T`.
///
/// # Arguments
///
/// * `value` - Owned handle instance to box and register.
#[must_use]
pub(crate) fn box_registered_handle<T: 'static>(value: T) -> *mut T {
    let raw = Box::into_raw(Box::new(value));
    register_live_handle_entry(std::any::TypeId::of::<T>(), raw as usize);
    raw
}

/// Checks whether `ptr` is currently registered as a live `T` handle in [`LIVE_TYPED_HANDLES`].
///
/// # Arguments
///
/// * `ptr` - Candidate handle pointer to validate.
#[must_use]
pub(crate) fn is_live_handle<T: 'static>(ptr: *const T) -> bool {
    contains_live_handle_entry(std::any::TypeId::of::<T>(), ptr as usize)
}

/// Borrows `ptr` as `&T` if and only if `ptr` is registered in [`LIVE_TYPED_HANDLES`].
///
/// # Arguments
///
/// * `ptr` - Candidate handle pointer to validate and borrow.
#[must_use]
pub(crate) fn borrow_live_handle<'a, T: 'static>(ptr: *const T) -> Option<&'a T> {
    is_live_handle(ptr).then(|| {
        // SAFETY: `ptr` was allocated via `box_registered_handle::<T>` and has not been reclaimed.
        unsafe { &*ptr }
    })
}

/// Mutably borrows `ptr` as `&mut T` if and only if `ptr` is registered in [`LIVE_TYPED_HANDLES`].
///
/// # Arguments
///
/// * `ptr` - Candidate handle pointer to validate and mutably borrow.
#[must_use]
pub(crate) fn borrow_live_handle_mut<'a, T: 'static>(ptr: *mut T) -> Option<&'a mut T> {
    is_live_handle(ptr.cast_const()).then(|| {
        // SAFETY: `ptr` was allocated via `box_registered_handle::<T>` and caller holds exclusive C API access.
        unsafe { &mut *ptr }
    })
}

/// Executes `f(&*ptr)` while holding the [`LIVE_TYPED_HANDLES`] mutex so concurrent
/// [`take_live_handle`] calls cannot reclaim `ptr` mid-invocation.
///
/// # Arguments
///
/// * `addr` - Candidate handle address cast to `usize`.
/// * `f` - Closure receiving `&T` while [`LIVE_TYPED_HANDLES`] remains locked.
pub(crate) fn with_live_handle<T: 'static, R>(addr: usize, f: impl FnOnce(&T) -> R) -> Option<R> {
    let guard = live_typed_handles().lock();
    if guard.contains(&(std::any::TypeId::of::<T>(), addr)) {
        // SAFETY: `addr` was allocated via `box_registered_handle::<T>` and cannot be reclaimed while `guard` is held.
        let out = f(unsafe { &*(addr as *const T) });
        drop(guard);
        Some(out)
    } else {
        None
    }
}

/// Unregisters and reclaims `Box<T>` if `ptr` is currently live in [`LIVE_TYPED_HANDLES`].
///
/// # Arguments
///
/// * `ptr` - Candidate handle pointer to unregister and reclaim.
#[must_use]
pub(crate) fn take_live_handle<T: 'static>(ptr: *mut T) -> Option<Box<T>> {
    remove_live_handle_entry(std::any::TypeId::of::<T>(), ptr as usize).then(|| {
        // SAFETY: `ptr` was allocated via `box_registered_handle::<T>` and was just removed once.
        unsafe { Box::from_raw(ptr) }
    })
}

/// Wrapper allowing static `*const c_char` arrays in `static` items.
#[repr(transparent)]
pub(crate) struct SyncCharPtrArray<const N: usize>(pub(crate) [*const c_char; N]);

// SAFETY: Contains only `'static` C-string literal pointers.
unsafe impl<const N: usize> Sync for SyncCharPtrArray<N> {}

/// Static default memory kind string pointer array (`["device"]`).
pub(crate) static DEFAULT_MEMORY_KIND_PTRS: SyncCharPtrArray<1> =
    SyncCharPtrArray([c"device".as_ptr()]);

/// Static default memory kind byte length array (`[6]`).
pub(crate) static DEFAULT_MEMORY_KIND_SIZES: [usize; 1] = [6];

/// Static default output element types array (`[F32 = 11]`).
pub(crate) static DEFAULT_OUTPUT_ELEMENT_TYPES: [i32; 1] = [11];

/// Static default output dimensions array (`[4]`).
pub(crate) static DEFAULT_OUTPUT_DIMS: [i64; 1] = [4];

/// Static default output dimension rank array (`[1]`).
pub(crate) static DEFAULT_OUTPUT_DIM_SIZES: [usize; 1] = [1];

/// Static default logical device IDs array (`[(0, 0)]`).
pub(crate) static GLOBAL_LOGICAL_DEVICE_IDS: [crate::pjrt_types::PJRT_LogicalDeviceIds; 1] =
    [crate::pjrt_types::PJRT_LogicalDeviceIds {
        replica: 0,
        partition: 0,
    }];

/// Static default memory space kind IDs array (`[0, 1, 2, 3]`).
pub(crate) static GLOBAL_MEMORY_KIND_IDS: [i32; 4] = [0, 1, 2, 3];

/// Static device/topology attributes array (`xla_tpu_version`, `tpu_generation`, `supports_cross_host_transfers`).
pub(crate) static GLOBAL_PLUGIN_ATTRIBUTES: [crate::pjrt_types::PJRT_NamedValue; 3] = [
    crate::pjrt_types::PJRT_NamedValue {
        struct_size: size_of::<crate::pjrt_types::PJRT_NamedValue>(),
        extension_start: ptr::null_mut(),
        name: c"xla_tpu_version".as_ptr(),
        name_size: 15,
        value_type_and_pad: 1,
        value_payload: 54,
        value_size: 1,
    },
    crate::pjrt_types::PJRT_NamedValue {
        struct_size: size_of::<crate::pjrt_types::PJRT_NamedValue>(),
        extension_start: ptr::null_mut(),
        name: c"tpu_generation".as_ptr(),
        name_size: 14,
        value_type_and_pad: 1,
        value_payload: 5,
        value_size: 1,
    },
    crate::pjrt_types::PJRT_NamedValue {
        struct_size: size_of::<crate::pjrt_types::PJRT_NamedValue>(),
        extension_start: ptr::null_mut(),
        name: c"supports_cross_host_transfers".as_ptr(),
        name_size: 29,
        value_type_and_pad: 4, // PJRT_NamedValue_kBool
        value_payload: 1,
        value_size: 1,
    },
];

/// Upstream `libtpu==0.0.54` (`PJRT_Api` `v0.119`) `stablehlo_current_version` triple (`[1, 27, 1]`).
pub(crate) static STABLEHLO_CURRENT_VERSION_TRIPLE: [i64; 3] = [1, 27, 1];

/// Upstream `libtpu==0.0.54` (`PJRT_Api` `v0.119`) `stablehlo_minimum_version` triple (`[0, 9, 0]`).
pub(crate) static STABLEHLO_MINIMUM_VERSION_TRIPLE: [i64; 3] = [0, 9, 0];

/// Process-lifetime XLA plugin attributes returned by [`crate::PJRT_Plugin_Attributes`].
static XLA_PLUGIN_ATTRIBUTES: std::sync::OnceLock<[crate::pjrt_types::PJRT_NamedValue; 3]> =
    std::sync::OnceLock::new();

/// Returns the canonical 3-element XLA plugin attributes array matching `GetXlaPluginCAttributes()` in `0.0.54` `libtpu.so`:
///
/// `xla_version = 2`, `stablehlo_current_version = [1, 27, 1]`, and `stablehlo_minimum_version = [0, 9, 0]`.
#[must_use]
pub(crate) fn global_xla_plugin_attributes() -> &'static [crate::pjrt_types::PJRT_NamedValue; 3] {
    XLA_PLUGIN_ATTRIBUTES.get_or_init(|| {
        [
            crate::pjrt_types::PJRT_NamedValue {
                struct_size: size_of::<crate::pjrt_types::PJRT_NamedValue>(),
                extension_start: ptr::null_mut(),
                name: c"xla_version".as_ptr(),
                name_size: 11,
                value_type_and_pad: 1, // PJRT_NamedValue_kInt64
                value_payload: 2,
                value_size: 1,
            },
            crate::pjrt_types::PJRT_NamedValue {
                struct_size: size_of::<crate::pjrt_types::PJRT_NamedValue>(),
                extension_start: ptr::null_mut(),
                name: c"stablehlo_current_version".as_ptr(),
                name_size: 25,
                value_type_and_pad: 2, // PJRT_NamedValue_kInt64List
                value_payload: STABLEHLO_CURRENT_VERSION_TRIPLE.as_ptr() as usize,
                value_size: STABLEHLO_CURRENT_VERSION_TRIPLE.len(),
            },
            crate::pjrt_types::PJRT_NamedValue {
                struct_size: size_of::<crate::pjrt_types::PJRT_NamedValue>(),
                extension_start: ptr::null_mut(),
                name: c"stablehlo_minimum_version".as_ptr(),
                name_size: 25,
                value_type_and_pad: 2, // PJRT_NamedValue_kInt64List
                value_payload: STABLEHLO_MINIMUM_VERSION_TRIPLE.as_ptr() as usize,
                value_size: STABLEHLO_MINIMUM_VERSION_TRIPLE.len(),
            },
        ]
    })
}

// SAFETY: `GLOBAL_PLUGIN_ATTRIBUTES` and `XLA_PLUGIN_ATTRIBUTES` contain only `'static` pointers and integer constants.
unsafe impl Sync for crate::pjrt_types::PJRT_NamedValue {}
// SAFETY: `PJRT_NamedValue` inside `XLA_PLUGIN_ATTRIBUTES` points exclusively to `'static` read-only data.
unsafe impl Send for crate::pjrt_types::PJRT_NamedValue {}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    #[allow(clippy::wildcard_imports)]
    use super::*;

    unsafe fn unwind_pjrt_invoker(
        _raw: *mut std::ffi::c_void,
        _h: *const std::ffi::c_void,
    ) -> Result<(), LibTpuError> {
        std::panic::resume_unwind(Box::new("simulated_pjrt_unwind"))
    }

    unsafe fn unwind_void_invoker(_raw: *mut std::ffi::c_void, _h: *const std::ffi::c_void) {
        std::panic::resume_unwind(Box::new("simulated_void_unwind"))
    }

    #[test]
    fn test_ffi_catch_unwind_and_trampoline_panic_containment() {
        let caught = ffi_catch_unwind(42_i32, || -> i32 {
            std::panic::resume_unwind(Box::new("simulated_ffi_panic"))
        });
        assert_eq!(caught, 42);
        maybe_trace_pjrt_dispatch(false, "TestArgs", 8);
        maybe_trace_pjrt_dispatch(true, "TestArgs", 8);

        let live_u64 = box_registered_handle(99_u64);
        assert_eq!(
            with_live_handle::<u64, u64>(live_u64 as usize, |v| *v),
            Some(99_u64)
        );
        assert!(take_live_handle(live_u64).is_some());
        assert_eq!(
            with_live_handle::<u64, u64>(live_u64 as usize, |v| *v),
            None
        );

        let mut dummy_args: usize = size_of::<usize>();
        let raw_ptr = ptr::addr_of_mut!(dummy_args).cast::<std::ffi::c_void>();
        // SAFETY: `raw_ptr` points to a valid `usize` (`struct_size == 8`).
        unsafe {
            let err_pjrt = dispatch_erased_pjrt_args(
                raw_ptr,
                size_of::<usize>(),
                "TestArgs",
                ptr::null(),
                unwind_pjrt_invoker,
            );
            assert!(!err_pjrt.is_null());
            drop(Box::from_raw(err_pjrt));

            dispatch_erased_pjrt_void_args(raw_ptr, ptr::null(), unwind_void_invoker);

            let err_ext = crate::extensions::dispatch_erased_extension_args(
                raw_ptr,
                size_of::<usize>(),
                ptr::null(),
                unwind_void_invoker,
            );
            assert!(!err_ext.is_null());
            drop(Box::from_raw(err_ext));

            // Cover invoke_typed_pjrt_handler bounce buffer (`actual_size < size_of::<T>()`) Ok & Err
            let mut legacy_buf = [0_usize; 8];
            legacy_buf[0] = 2 * size_of::<usize>();
            let ok_fn: fn(
                &mut crate::pjrt_types::PJRT_Client_Create_Args,
            ) -> Result<(), LibTpuError> = |_a| Ok(());
            let err_fn: fn(
                &mut crate::pjrt_types::PJRT_Client_Create_Args,
            ) -> Result<(), LibTpuError> = |_a| Err(LibTpuError::NullPointer { parameter: "test" });
            assert!(
                invoke_typed_pjrt_handler::<crate::pjrt_types::PJRT_Client_Create_Args>(
                    legacy_buf.as_mut_ptr().cast(),
                    ptr::addr_of!(ok_fn).cast(),
                )
                .is_ok()
            );
            assert!(
                invoke_typed_pjrt_handler::<crate::pjrt_types::PJRT_Client_Create_Args>(
                    legacy_buf.as_mut_ptr().cast(),
                    ptr::addr_of!(err_fn).cast(),
                )
                .is_err()
            );
        }
    }

    /// Verifies slab capacity overflow drop paths in [`recycle_pooled_pjrt_buffer`] and [`recycle_pooled_pjrt_event`].
    #[test]
    fn test_pooled_slab_capacity_overflow_branches() -> Result<(), LibTpuError> {
        let client = libtpu_core::pjrt::PjrtCoreClient::from_simulated(
            &libtpu_core::config::TpuInitConfig::default(),
        );
        let shape = libtpu_core::types::Shape::new(
            libtpu_core::types::ElementType::F32,
            vec![1],
            None,
            None,
        )?;
        let mut buf_ptrs = Vec::with_capacity(MAX_TLS_POOL_HANDLES + 4);
        let mut ev_ptrs = Vec::with_capacity(MAX_TLS_POOL_HANDLES + 80);
        for _ in 0..(MAX_TLS_POOL_HANDLES + 4) {
            let core_buf = client.buffer_from_host(
                libtpu_core::types::DeviceId(0),
                shape.clone(),
                &[0_u8; 4],
            )?;
            buf_ptrs.push(alloc_pooled_pjrt_buffer(PJRT_Buffer::new(
                core_buf,
                ptr::null_mut(),
                ptr::null_mut(),
            )));
        }
        for _ in 0..(MAX_TLS_POOL_HANDLES + 80) {
            ev_ptrs.push(alloc_pooled_pjrt_event(PJRT_Event {
                inner: libtpu_core::pjrt::PjrtCoreEvent::ready_ok(),
            }));
        }
        // SAFETY: Every pointer in `buf_ptrs` and `ev_ptrs` was uniquely allocated above.
        unsafe {
            for b in buf_ptrs {
                recycle_pooled_pjrt_buffer(b);
            }
            for e in ev_ptrs {
                recycle_pooled_pjrt_event(e);
            }
        }
        let (buf_cnt, ev_cnt) = pooled_handle_slab_counts();
        assert_eq!(buf_cnt, MAX_TLS_POOL_HANDLES);
        assert_eq!(ev_cnt, MAX_TLS_POOL_HANDLES);

        let reused_ev = alloc_pooled_pjrt_event(PJRT_Event {
            inner: libtpu_core::pjrt::PjrtCoreEvent::ready_ok(),
        });
        assert!(!reused_ev.is_null());
        // SAFETY: `reused_ev` was just allocated by `alloc_pooled_pjrt_event`.
        unsafe {
            recycle_pooled_pjrt_event(reused_ev);
        }

        // Phase 6 §9.2: Exercise `dispatch_pjrt_status_once` / `dispatch_pjrt_status_dyn` (`Ok`, `Err`, and panic!)
        assert!(dispatch_pjrt_status_once(|| Ok(())).is_null());
        let err_ptr = dispatch_pjrt_status_once(|| {
            Err(LibTpuError::NullPointer {
                parameter: "trampoline_test",
            })
        });
        assert!(!err_ptr.is_null());
        // SAFETY: `err_ptr` was allocated by `box_pjrt_error`.
        unsafe {
            drop(Box::from_raw(err_ptr));
        }
        let panic_ptr = dispatch_pjrt_status_once(|| -> libtpu_core::error::LibTpuResult<()> {
            std::panic::resume_unwind(Box::new("synthetic_ffi_unwind"));
        });
        assert!(!panic_ptr.is_null());
        // SAFETY: `panic_ptr` was allocated by `ffi_panic_pjrt_error`.
        unsafe {
            drop(Box::from_raw(panic_ptr));
        }
        assert_eq!(
            ffi_catch_unwind(77_i32, || -> i32 {
                std::panic::resume_unwind(Box::new("synthetic_void_unwind"));
            }),
            77_i32
        );

        // Cover `actual_size < size_of::<usize>()` in `dispatch_erased_pjrt_args` (L490..495).
        let mut sub_word_args: usize = 0;
        let sub_word_ptr = ptr::addr_of_mut!(sub_word_args).cast::<std::ffi::c_void>();
        // SAFETY: `sub_word_ptr` points to an initialized `usize` header (`struct_size == 0`).
        unsafe {
            let err_sub_word = dispatch_erased_pjrt_args(
                sub_word_ptr,
                2 * size_of::<usize>(),
                "SubWordArgs",
                ptr::null(),
                unwind_pjrt_invoker,
            );
            assert!(!err_sub_word.is_null());
            drop(Box::from_raw(err_sub_word));
        }
        Ok(())
    }
}
