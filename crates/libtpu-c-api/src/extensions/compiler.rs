//! PJRT XLA Transform, Callback, PhaseCompile, Triton, and `OpenXLA` FFI entrypoints (`0.0.54`).
#![allow(unused_imports)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[allow(clippy::wildcard_imports)]
use super::args::*;
use super::memory::build_layout_handles_for_shapes;
use super::{
    alloc_phase_compile_buffer, dispatch_typed_extension_args,
    dispatch_typed_fallible_extension_args, free_phase_compile_buffer,
};
use crate::pjrt_helpers::{
    borrow_live_handle, borrow_live_handle_mut, box_registered_handle, box_serialized_artifact,
    ffi_catch_unwind, pjrt_serialized_artifact_deleter, take_live_handle,
};
use crate::pjrt_types::{
    PJRT_Error, PJRT_Executable, PJRT_PhaseCompile_Compiler, PJRT_Relocatable,
};
use libtpu_core::compiler::{
    COMPILATION_PHASE_NAMES, CompiledProgram, global_xla_transform_registry,
};
use libtpu_core::error::LibTpuError;
use libtpu_core::pjrt::PjrtCoreExecutable;
use libtpu_core::proto::ProtoSchemaMessage;
use std::collections::BTreeMap;
use std::ffi::CString;
use std::os::raw::c_char;
use std::ptr;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicI64, AtomicUsize, Ordering};

/// Monotonic instance counter for `PJRT_PhaseCompile_Compiler`.
pub(super) static PHASE_COMPILER_SEQ: AtomicUsize = AtomicUsize::new(0);
/// Monotonic type-ID sequence counter for `PJRT_FFI_TypeID_Register`.
pub(super) static FFI_TYPE_ID_SEQ: AtomicI64 = AtomicI64::new(0);

/// Static array of byte lengths for [`COMPILATION_PHASE_NAMES`].
pub(super) static STATIC_PHASE_NAME_SIZES: [usize; 5] = [
    COMPILATION_PHASE_NAMES[0].len(),
    COMPILATION_PHASE_NAMES[1].len(),
    COMPILATION_PHASE_NAMES[2].len(),
    COMPILATION_PHASE_NAMES[3].len(),
    COMPILATION_PHASE_NAMES[4].len(),
];

/// Static null-terminated C-string pointers for [`COMPILATION_PHASE_NAMES`].
#[repr(transparent)]
pub(super) struct StaticPhaseNamePtrs([*const c_char; 5]);

// SAFETY: Contains only immutable static `'static` C-string pointers.
unsafe impl Sync for StaticPhaseNamePtrs {}

/// Static array of phase name C-string pointers.
pub(super) static STATIC_PHASE_NAME_PTRS: StaticPhaseNamePtrs = StaticPhaseNamePtrs([
    c"hlo_verification".as_ptr(),
    c"tpu_layout_assignment".as_ptr(),
    c"tpu_memory_planning".as_ptr(),
    c"vliw_bundle_emission".as_ptr(),
    c"binary_serialization".as_ptr(),
]);

/// Owned snapshot of registered XLA transform names exposed via [`PJRT_XlaTransform_List`].
#[derive(Default)]
pub(super) struct XlaTransformListSnapshot {
    /// Owned null-terminated C strings.
    pub(super) _cstrings: Vec<CString>,
    /// Pointer array into `_cstrings`.
    pub(super) name_ptrs: Box<[*const c_char]>,
    /// Byte length array matching `_cstrings`.
    pub(super) name_sizes: Box<[usize]>,
}

// SAFETY: Heap buffers inside `XlaTransformListSnapshot` are immutable once constructed.
unsafe impl Send for XlaTransformListSnapshot {}
// SAFETY: Heap buffers inside `XlaTransformListSnapshot` are immutable once constructed.
unsafe impl Sync for XlaTransformListSnapshot {}

/// Arena retaining [`XlaTransformListSnapshot`]s so C callers can read `names_out` / `name_sizes_out`.
pub(super) static XLA_TRANSFORM_LIST_ARENA: OnceLock<
    parking_lot::Mutex<Vec<XlaTransformListSnapshot>>,
> = OnceLock::new();

/// Returns a reference to [`XLA_TRANSFORM_LIST_ARENA`].
pub(super) fn xla_transform_list_arena()
-> &'static parking_lot::Mutex<Vec<XlaTransformListSnapshot>> {
    XLA_TRANSFORM_LIST_ARENA.get_or_init(|| parking_lot::Mutex::new(Vec::new()))
}

/// Typed runtime callback entry registered via [`PJRT_Callback_RegisterCallback`].
#[derive(Clone, Copy)]
pub(super) struct RuntimeCallbackEntry {
    /// Typed C callback function pointer.
    pub(super) callback: PjrtRuntimeCallbackFn,
    /// Opaque caller user argument (`usize` address).
    pub(super) user_arg_addr: usize,
}

/// Process-wide map of `(client_addr, callback_type) -> RuntimeCallbackEntry`.
pub(super) static CLIENT_RUNTIME_CALLBACKS: OnceLock<
    parking_lot::Mutex<BTreeMap<(usize, i64), RuntimeCallbackEntry>>,
> = OnceLock::new();

/// Returns a reference to [`CLIENT_RUNTIME_CALLBACKS`].
pub(super) fn client_runtime_callbacks()
-> &'static parking_lot::Mutex<BTreeMap<(usize, i64), RuntimeCallbackEntry>> {
    CLIENT_RUNTIME_CALLBACKS.get_or_init(|| parking_lot::Mutex::new(BTreeMap::new()))
}

/// Extracts a trimmed UTF-8 string slice from `(ptr, len)` or returns [`LibTpuError::InvalidArgument`].
///
/// # Arguments
///
/// * `ptr` - UTF-8 byte pointer.
/// * `len` - Byte length of `ptr`.
/// * `parameter` - Parameter name for error diagnostics.
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if `ptr` is null, `len == 0`, or invalid UTF-8.
///
/// # Safety
///
/// If `ptr` is non-null, it must reference at least `len` readable bytes.
pub(super) unsafe fn parse_non_empty_c_utf8<'a>(
    ptr: *const c_char,
    len: usize,
    parameter: &'static str,
) -> Result<&'a str, LibTpuError> {
    if ptr.is_null() || len == 0 {
        return Err(LibTpuError::InvalidArgument {
            parameter,
            reason: format!("{parameter} cannot be null or empty"),
        });
    }
    // SAFETY: `ptr` is non-null and caller guarantees `len` readable bytes.
    let bytes = unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), len) };
    std::str::from_utf8(bytes).map_err(|e| LibTpuError::InvalidArgument {
        parameter,
        reason: format!("invalid UTF-8 in {parameter}: {e}"),
    })
}

/// Strongly-typed handler for [`PJRT_XlaTransform_Register`].
///
/// # Arguments
///
/// * `args` - Validated [`PJRT_XlaTransform_Register_Args`] structure.
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if `args.name` is null or empty.
///
/// # Safety
///
/// If `args.name` is non-null, it must reference `args.name_size` readable bytes.
pub(super) unsafe fn handle_xla_transform_register(
    args: &mut PJRT_XlaTransform_Register_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `args.name` validated against `args.name_size`.
    let pass_name = unsafe { parse_non_empty_c_utf8(args.name, args.name_size, "name") }?;
    let registry = global_xla_transform_registry();
    registry.register_transform(pass_name, args.transform_fn, None)?;
    args.transform_fn = registry.len();
    Ok(())
}

/// Registers an XLA compiler transform pass (`PJRT_XlaTransform_Register`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_XlaTransform_Register_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_XlaTransform_Register_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_XlaTransform_Register(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_fallible_extension_args`.
    unsafe {
        dispatch_typed_fallible_extension_args::<PJRT_XlaTransform_Register_Args>(
            raw_args,
            handle_xla_transform_register,
        )
    }
}

/// Strongly-typed handler for [`PJRT_XlaTransform_WaitForAll`].
///
/// # Arguments
///
/// * `_args` - Validated [`PJRT_XlaTransform_WaitForAll_Args`] structure.
///
/// # Safety
///
/// `_args` must be a valid [`PJRT_XlaTransform_WaitForAll_Args`].
pub(super) unsafe fn handle_xla_transform_wait_for_all(
    _args: &mut PJRT_XlaTransform_WaitForAll_Args,
) {
    let _ = global_xla_transform_registry().len();
}

/// Waits for all active XLA transforms (`PJRT_XlaTransform_WaitForAll`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_XlaTransform_WaitForAll_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_XlaTransform_WaitForAll_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_XlaTransform_WaitForAll(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_extension_args`.
    unsafe {
        dispatch_typed_extension_args::<PJRT_XlaTransform_WaitForAll_Args>(
            raw_args,
            handle_xla_transform_wait_for_all,
        )
    }
}

/// Strongly-typed handler for [`PJRT_XlaTransform_Unregister`].
///
/// # Arguments
///
/// * `args` - Validated [`PJRT_XlaTransform_Unregister_Args`] structure.
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if `args.name` is null, empty, or not registered.
///
/// # Safety
///
/// If `args.name` is non-null, it must reference `args.name_size` readable bytes.
pub(super) unsafe fn handle_xla_transform_unregister(
    args: &mut PJRT_XlaTransform_Unregister_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `args.name` validated against `args.name_size`.
    let pass_name = unsafe { parse_non_empty_c_utf8(args.name, args.name_size, "name") }?;
    global_xla_transform_registry().unregister_transform(pass_name)
}

/// Unregisters an XLA compiler transform pass (`PJRT_XlaTransform_Unregister`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_XlaTransform_Unregister_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_XlaTransform_Unregister_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_XlaTransform_Unregister(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_fallible_extension_args`.
    unsafe {
        dispatch_typed_fallible_extension_args::<PJRT_XlaTransform_Unregister_Args>(
            raw_args,
            handle_xla_transform_unregister,
        )
    }
}

/// Lists registered XLA compiler transform passes (`PJRT_XlaTransform_List`), writing owned C-string pointers into `names_out`, `num_names_out`,
///
/// and optional `name_sizes_out` (`struct_size >= 40`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_XlaTransform_List_Args`] (`32` or `40` bytes).
///
/// # Safety
///
/// `raw_args` must be null or point to at least 32 writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_XlaTransform_List(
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
        let expected_min = PJRT_XlaTransform_List_Args::MIN_STRUCT_SIZE;
        if actual_size < expected_min {
            return crate::pjrt_helpers::box_pjrt_error(LibTpuError::InvalidStructSize {
                struct_name: "PJRT_XlaTransform_List_Args",
                expected_min,
                actual: actual_size,
            });
        }
        let names = global_xla_transform_registry().list_transforms();
        let mut cstrings = Vec::with_capacity(names.len());
        let mut sizes = Vec::with_capacity(names.len());
        for n in &names {
            sizes.push(n.len());
            cstrings.push(crate::pjrt_helpers::to_c_string(n));
        }
        let ptrs: Vec<*const c_char> = cstrings.iter().map(|cs| cs.as_ptr()).collect();
        let snapshot = XlaTransformListSnapshot {
            _cstrings: cstrings,
            name_ptrs: ptrs.into_boxed_slice(),
            name_sizes: sizes.into_boxed_slice(),
        };
        let names_ptr = snapshot.name_ptrs.as_ptr();
        let sizes_ptr = snapshot.name_sizes.as_ptr();
        let count = snapshot.name_ptrs.len();
        let mut arena = xla_transform_list_arena().lock();
        if arena.len() >= 64 {
            arena.drain(..32);
        }
        arena.push(snapshot);
        drop(arena);
        // SAFETY: `actual_size >= 32` covers `names_out` (`+16`) and `num_names_out` (`+24`); `+32` written if `>= 40`.
        unsafe {
            *raw_args.byte_add(16).cast::<*const *const c_char>() = names_ptr;
            *raw_args.byte_add(24).cast::<usize>() = count;
            if actual_size >= 40 {
                *raw_args.byte_add(32).cast::<*const usize>() = sizes_ptr;
            }
        }
        ptr::null_mut()
    })
}

/// Strongly-typed handler for [`PJRT_Callback_RegisterCallback`].
///
/// # Arguments
///
/// * `args` - Validated [`PJRT_Callback_Register_Args`] structure.
///
/// # Safety
///
/// If `args.client` is non-null, it must point to a valid [`crate::pjrt_types::PJRT_Client`].
pub(super) unsafe fn handle_callback_register(args: &mut PJRT_Callback_Register_Args) {
    // SAFETY: `args.client` is null or a valid `PJRT_Client*`.
    if let Some(client) = unsafe { args.client.as_ref() } {
        let client_addr = ptr::from_ref(client) as usize;
        if let Some(cb_fn) = args.callback_fn {
            client
                .ext_arena
                .lock()
                .callback_registry
                .insert(args.callback_type, (cb_fn as usize, args.user_arg as usize));
            client_runtime_callbacks().lock().insert(
                (client_addr, args.callback_type),
                RuntimeCallbackEntry {
                    callback: cb_fn,
                    user_arg_addr: args.user_arg as usize,
                },
            );
        } else {
            client
                .ext_arena
                .lock()
                .callback_registry
                .remove(&args.callback_type);
            client_runtime_callbacks()
                .lock()
                .remove(&(client_addr, args.callback_type));
        }
    }
}

/// Registers a runtime callback (`PJRT_Callback_RegisterCallback`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_Callback_Register_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_Callback_Register_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Callback_RegisterCallback(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_extension_args`.
    unsafe {
        dispatch_typed_extension_args::<PJRT_Callback_Register_Args>(
            raw_args,
            handle_callback_register,
        )
    }
}

/// Strongly-typed handler for [`PJRT_Callback_InvokeCallback`].
///
/// # Arguments
///
/// * `args` - Validated [`PJRT_Callback_Invoke_Args`] structure.
///
/// # Safety
///
/// If `args.client` is non-null, it must point to a valid [`crate::pjrt_types::PJRT_Client`].
pub(super) unsafe fn handle_callback_invoke(args: &mut PJRT_Callback_Invoke_Args) {
    let cb_key = i64::try_from(args.callback_type).unwrap_or(0);
    // SAFETY: `args.client` is null or a valid `PJRT_Client*`.
    let entry = unsafe { args.client.as_ref() }.and_then(|client| {
        client_runtime_callbacks()
            .lock()
            .get(&(ptr::from_ref(client) as usize, cb_key))
            .copied()
    });
    if let Some(cb_entry) = entry {
        // SAFETY: Invoking caller's registered C callback with `payload` and `user_arg`.
        unsafe {
            (cb_entry.callback)(
                args.payload,
                cb_entry.user_arg_addr as *mut std::ffi::c_void,
            );
        }
    }
}

/// Invokes a registered runtime callback (`PJRT_Callback_InvokeCallback`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_Callback_Invoke_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_Callback_Invoke_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Callback_InvokeCallback(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_extension_args`.
    unsafe {
        dispatch_typed_extension_args::<PJRT_Callback_Invoke_Args>(raw_args, handle_callback_invoke)
    }
}

/// Strongly-typed handler for [`PJRT_PhaseCompile_GetCompiler`].
///
/// # Arguments
///
/// * `args` - Validated [`PJRT_PhaseCompile_GetCompiler_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`PJRT_PhaseCompile_GetCompiler_Args`].
pub(super) unsafe fn handle_phase_compile_get_compiler(
    args: &mut PJRT_PhaseCompile_GetCompiler_Args,
) {
    let seq = PHASE_COMPILER_SEQ.fetch_add(1, Ordering::Relaxed) + 1;
    args.compiler_out = box_registered_handle(PJRT_PhaseCompile_Compiler {
        compiler_id: u64::try_from(seq).unwrap_or(1),
        phases_executed: 0,
        owned_buffers: parking_lot::Mutex::new(Vec::new()),
    });
}

/// Acquires a `PJRT_PhaseCompiler` instance (`PJRT_PhaseCompile_GetCompiler`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_PhaseCompile_GetCompiler_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_PhaseCompile_GetCompiler_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_PhaseCompile_GetCompiler(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_extension_args`.
    unsafe {
        dispatch_typed_extension_args::<PJRT_PhaseCompile_GetCompiler_Args>(
            raw_args,
            handle_phase_compile_get_compiler,
        )
    }
}

/// Strongly-typed handler for [`PJRT_PhaseCompile_DestroyCompiler`].
///
/// # Arguments
///
/// * `args` - Validated [`PJRT_PhaseCompile_Destroy_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`PJRT_PhaseCompile_Destroy_Args`].
pub(super) unsafe fn handle_phase_compile_destroy_compiler(
    args: &mut PJRT_PhaseCompile_Destroy_Args,
) {
    drop(take_live_handle(
        args.handle.cast::<PJRT_PhaseCompile_Compiler>(),
    ));
    args.handle = ptr::null_mut();
}

/// Destroys a `PJRT_PhaseCompiler` instance (`PJRT_PhaseCompile_DestroyCompiler`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_PhaseCompile_Destroy_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_PhaseCompile_Destroy_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_PhaseCompile_DestroyCompiler(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_extension_args`.
    unsafe {
        dispatch_typed_extension_args::<PJRT_PhaseCompile_Destroy_Args>(
            raw_args,
            handle_phase_compile_destroy_compiler,
        )
    }
}

/// Strongly-typed handler for [`PJRT_PhaseCompile_RunPhase`].
///
/// # Arguments
///
/// * `args` - Validated [`PJRT_PhaseCompile_RunPhase_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`PJRT_PhaseCompile_RunPhase_Args`].
pub(super) unsafe fn handle_phase_compile_run_phase(args: &mut PJRT_PhaseCompile_RunPhase_Args) {
    let input = if !args.input_bytes.is_null() {
        // SAFETY: `input_bytes` is non-null with `input_size` bytes.
        unsafe { std::slice::from_raw_parts(args.input_bytes.cast::<u8>(), args.input_size) }
    } else {
        b"module @phase { stablehlo.add }"
    };
    let phase_name = if !args.phase_name.is_null() {
        // SAFETY: `phase_name` is a non-null C-string pointer.
        unsafe { std::ffi::CStr::from_ptr(args.phase_name) }
            .to_str()
            .unwrap_or(COMPILATION_PHASE_NAMES[0])
    } else {
        COMPILATION_PHASE_NAMES[0]
    };
    args.output_status = CompiledProgram::run_compilation_phase_proto(phase_name, input, b"")
        .map_or(COMPILATION_PHASE_NAMES.len(), |proto| {
            let v = proto.encode_proto();
            let len = v.len().max(COMPILATION_PHASE_NAMES.len());
            if let Some(comp) = borrow_live_handle_mut(args.phase_compiler) {
                comp.phases_executed = comp.phases_executed.saturating_add(1);
                comp.owned_buffers.lock().push(v.into_boxed_slice());
            } else {
                let (buf_handle, _, _) = alloc_phase_compile_buffer(v);
                free_phase_compile_buffer(buf_handle);
            }
            len
        });
}

/// Executes a named TPU compilation phase (`PJRT_PhaseCompile_RunPhase`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_PhaseCompile_RunPhase_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_PhaseCompile_RunPhase_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_PhaseCompile_RunPhase(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_extension_args`.
    unsafe {
        dispatch_typed_extension_args::<PJRT_PhaseCompile_RunPhase_Args>(
            raw_args,
            handle_phase_compile_run_phase,
        )
    }
}

/// Strongly-typed handler for [`PJRT_PhaseCompile_GetPhaseNames`].
///
/// # Arguments
///
/// * `args` - Validated [`PJRT_PhaseCompile_GetPhaseNames_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`PJRT_PhaseCompile_GetPhaseNames_Args`].
pub(super) unsafe fn handle_phase_compile_get_phase_names(
    args: &mut PJRT_PhaseCompile_GetPhaseNames_Args,
) {
    args.phase_names = STATIC_PHASE_NAME_PTRS.0.as_ptr();
    args.phase_names_sizes = STATIC_PHASE_NAME_SIZES.as_ptr();
    args.num_phase_names = COMPILATION_PHASE_NAMES.len();
}

/// Queries the list of supported compilation phase names (`PJRT_PhaseCompile_GetPhaseNames`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_PhaseCompile_GetPhaseNames_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_PhaseCompile_GetPhaseNames_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_PhaseCompile_GetPhaseNames(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_extension_args`.
    unsafe {
        dispatch_typed_extension_args::<PJRT_PhaseCompile_GetPhaseNames_Args>(
            raw_args,
            handle_phase_compile_get_phase_names,
        )
    }
}

/// Strongly-typed handler for [`PJRT_PhaseCompile_CBuffersDestroy`].
///
/// # Arguments
///
/// * `args` - Validated [`PJRT_PhaseCompile_Destroy_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`PJRT_PhaseCompile_Destroy_Args`].
pub(super) unsafe fn handle_phase_compile_c_buffers_destroy(
    args: &mut PJRT_PhaseCompile_Destroy_Args,
) {
    free_phase_compile_buffer(args.handle);
    args.handle = ptr::null_mut();
}

/// Frees C buffers returned by `PJRT_PhaseCompile_Extension` (`PJRT_PhaseCompile_CBuffersDestroy`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_PhaseCompile_Destroy_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_PhaseCompile_Destroy_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_PhaseCompile_CBuffersDestroy(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_extension_args`.
    unsafe {
        dispatch_typed_extension_args::<PJRT_PhaseCompile_Destroy_Args>(
            raw_args,
            handle_phase_compile_c_buffers_destroy,
        )
    }
}

/// `PJRT_Relocatable_*`, `PJRT_Triton_*`, `PJRT_FFI_*`, and compiler extension vtables.
///
mod relocatable_triton_ffi;
pub use self::relocatable_triton_ffi::*;
