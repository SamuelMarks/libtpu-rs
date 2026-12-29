//! `PJRT_AbiVersion_Extension` (`ext_type = 20`, `120` bytes, `12` functions) entrypoints
//! supporting `OpenXLA` (`PJRT_Api` `v0.120` / `v0.119`) and legacy dual-layout argument structs.

use std::ptr;

use crate::pjrt_helpers::{
    borrow_live_handle, box_registered_handle, box_serialized_artifact, take_live_handle,
};
use crate::pjrt_types::{PJRT_AbiVersion_Holder, PJRT_Error};
use libtpu_core::config::global_init_config;
use libtpu_core::error::LibTpuError;
use libtpu_core::types::TpuGeneration;

/// Platform ID constant for TPU (`u32::from_be_bytes(*b"TPU\0")` = `0x5450_5500`).
pub const TPU_PLATFORM_ID: u64 = u32::from_be_bytes(*b"TPU\0") as u64;

/// Encodes a [`libtpu_core::proto::RuntimeAbiVersionProto`] for `(platform_id, major, minor, patch, generation)`.
///
/// # Arguments
///
/// * `platform_id` - Numeric 64-bit platform identifier.
/// * `major` - PJRT ABI major version (`0`).
/// * `minor` - PJRT ABI minor version (`120` in `0.0.55`, `119` in `0.0.54`).
/// * `patch` - `libtpu` patch release (`0`).
/// * `generation` - Target [`TpuGeneration`].
pub(super) fn encode_runtime_abi_proto(
    platform_id: u64,
    major: u32,
    minor: u32,
    patch: u32,
    generation: TpuGeneration,
) -> Vec<u8> {
    use libtpu_core::proto::ProtoSchemaMessage as _;
    let rel = libtpu_core::LIBTPU_PYPI_VERSION;
    libtpu_core::proto::RuntimeAbiVersionProto {
        platform: platform_id,
        version: format!("{major}.{minor}.{patch}-{rel}-{generation}").into_bytes(),
    }
    .encode_proto()
}

/// Encodes a [`libtpu_core::proto::ExecutableAbiVersionProto`] for `(platform_id, major, minor, patch, generation)`.
///
/// # Arguments
///
/// * `platform_id` - Numeric 64-bit platform identifier.
/// * `major` - PJRT ABI major version (`0`).
/// * `minor` - PJRT ABI minor version (`120` in `0.0.55`, `119` in `0.0.54`).
/// * `patch` - `libtpu` patch release (`0`).
/// * `generation` - Target [`TpuGeneration`].
pub(super) fn encode_executable_abi_proto(
    platform_id: u64,
    major: u32,
    minor: u32,
    patch: u32,
    generation: TpuGeneration,
) -> Vec<u8> {
    use libtpu_core::proto::ProtoSchemaMessage as _;
    let rel = libtpu_core::LIBTPU_PYPI_VERSION;
    libtpu_core::proto::ExecutableAbiVersionProto {
        platform: platform_id,
        version: format!("{major}.{minor}.{patch}-{rel}-{generation}").into_bytes(),
    }
    .encode_proto()
}

/// Parses `(major, minor, patch, generation)` from a serialized ABI version tag string
/// such as `"0.120.0-0.0.55-v6e"`, `"0.119.0-0.0.54-v6e"`, `"0.117.1-0.0.53.1-v6e"`, or `"0.120"`.
///
/// # Arguments
///
/// * `version_bytes` - Raw version bytes stored inside the ABI protobuf message.
pub(super) fn parse_abi_version_tag(version_bytes: &[u8]) -> (u32, u32, u32, TpuGeneration) {
    let default_gen = global_init_config().generation;
    let default_minor = u32::try_from(crate::pjrt_types::PJRT_API_MINOR).unwrap_or(120);
    let Ok(text) = std::str::from_utf8(version_bytes) else {
        return (0, default_minor, 0, default_gen);
    };
    let mut dash_parts = text.split('-');
    let semver_part = dash_parts.next().unwrap_or("");
    let mut nums = semver_part.split('.');
    let major = nums.next().and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
    let minor = nums
        .next()
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(default_minor);
    let patch = nums.next().and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
    let parsed_gen = text
        .rsplit('-')
        .next()
        .and_then(|tok| TpuGeneration::from_name(tok).ok())
        .unwrap_or(default_gen);
    (major, minor, patch, parsed_gen)
}

/// Resolves the effective default [`TpuGeneration`] (including `sysfs` `0x1ae0` auto-detection).
pub(super) fn effective_default_generation() -> TpuGeneration {
    let fallback = global_init_config().generation;
    libtpu_core::config::effective_global_init_config().map_or(fallback, |cfg| cfg.generation)
}

/// Resolves the target [`TpuGeneration`] for a compiled [`crate::pjrt_types::PJRT_Executable`].
///
/// # Arguments
///
/// * `exec` - Compiled executable handle.
pub(super) fn generation_for_executable(
    exec: &crate::pjrt_types::PJRT_Executable,
) -> TpuGeneration {
    let fallback = effective_default_generation();
    TpuGeneration::from_name(&exec.inner.program.mosaic_metadata.compilation_target)
        .unwrap_or(fallback)
}

/// Trampoline forwarding a validated `(raw_args, actual_size)` pair into a variable-layout ABI version handler.
///
/// # Arguments
///
/// * `raw_args` - Validated non-null extension argument struct pointer.
/// * `handler_ref` - Pointer to `unsafe fn(*mut std::ffi::c_void, usize) -> Result<(), LibTpuError>`.
///
/// # Safety
///
/// `raw_args` must be non-null with at least `size_of::<usize>()` readable bytes, and `handler_ref` must
/// point to a valid function pointer.
unsafe fn invoke_raw_abi_version_handler(
    raw_args: *mut std::ffi::c_void,
    handler_ref: *const std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: `handler_ref` points to `handler` on the stack of `dispatch_raw_abi_version_call`.
    let handler = unsafe {
        *handler_ref.cast::<unsafe fn(*mut std::ffi::c_void, usize) -> Result<(), LibTpuError>>()
    };
    // SAFETY: `raw_args` was validated non-null and `>= min_size` by `dispatch_erased_fallible_extension_args`.
    let actual_size = unsafe { *raw_args.cast::<usize>() };
    // SAFETY: `raw_args` has at least `actual_size >= min_size` valid bytes.
    match unsafe { handler(raw_args, actual_size) } {
        Ok(()) => ptr::null_mut(),
        Err(err) => crate::pjrt_helpers::box_pjrt_error(err),
    }
}

/// Validates `struct_size >= min_size` and dispatches an `OpenXLA` / legacy dual-layout `PJRT_AbiVersion_*` call.
///
/// # Arguments
///
/// * `raw_args` - Raw pointer to the extension argument struct.
/// * `min_size` - Minimum accepted `struct_size` in bytes (`OpenXLA` `pjrt_c_api_abi_version_extension.h` size).
/// * `handler` - Raw handler inspecting `actual_size` to support both `OpenXLA` and legacy layouts.
///
/// # Safety
///
/// `raw_args` must be null or point to at least `actual_size` valid bytes starting with `size_t struct_size`.
unsafe fn dispatch_raw_abi_version_call(
    raw_args: *mut std::ffi::c_void,
    min_size: usize,
    handler: unsafe fn(*mut std::ffi::c_void, usize) -> Result<(), LibTpuError>,
) -> *mut PJRT_Error {
    let handler_ref = ptr::from_ref(&handler).cast::<std::ffi::c_void>();
    // SAFETY: Caller upholds `raw_args` contract; `handler_ref` points to `handler`.
    unsafe {
        super::super::dispatch_erased_fallible_extension_args(
            raw_args,
            min_size,
            handler_ref,
            invoke_raw_abi_version_handler,
        )
    }
}

/// Dual-layout (`24` B `OpenXLA` / `32` B legacy) handler for [`PJRT_AbiVersion_ClientRuntime`].
///
/// # Arguments
///
/// * `raw_args` - Validated pointer to `PJRT_Client_RuntimeAbiVersion_Args`.
/// * `actual_size` - Validated `struct_size` (`>= 24`).
///
/// # Errors
///
/// Never returns an error; returns `Result` to share [`dispatch_raw_abi_version_call`].
///
/// # Safety
///
/// `raw_args` must point to at least `actual_size` writable bytes.
unsafe fn handle_abi_version_client_runtime(
    raw_args: *mut std::ffi::c_void,
    actual_size: usize,
) -> Result<(), LibTpuError> {
    let (in_off, out_off) = if actual_size < 32 { (8, 16) } else { (16, 24) };
    // SAFETY: `in_off + 8 <= actual_size`; reads optional `PJRT_Client*`.
    let client_ptr = unsafe {
        *raw_args
            .byte_add(in_off)
            .cast::<*const crate::pjrt_types::PJRT_Client>()
    };
    // SAFETY: `client_ptr` is null or a valid `PJRT_Client*`.
    let generation = unsafe { client_ptr.as_ref() }
        .map_or_else(effective_default_generation, |c| {
            c.inner.topology.spec.generation
        });
    let major = u32::try_from(crate::pjrt_types::PJRT_API_MAJOR).unwrap_or(0);
    let minor = u32::try_from(crate::pjrt_types::PJRT_API_MINOR).unwrap_or(120);
    let patch = 0_u32;
    let proto_bytes = encode_runtime_abi_proto(TPU_PLATFORM_ID, major, minor, patch, generation);
    let out_handle = box_registered_handle(PJRT_AbiVersion_Holder {
        platform_id: TPU_PLATFORM_ID,
        major,
        minor,
        patch,
        generation,
        is_executable: false,
        proto_bytes,
    });
    // SAFETY: `out_off + 8 <= actual_size`; writes output `PJRT_AbiVersion_Holder*`.
    unsafe {
        *raw_args
            .byte_add(out_off)
            .cast::<*mut PJRT_AbiVersion_Holder>() = out_handle;
    }
    Ok(())
}

/// Dual-layout (`24` B `OpenXLA` / `32` B legacy) handler for [`PJRT_AbiVersion_ExecutableGet`].
///
/// # Arguments
///
/// * `raw_args` - Validated pointer to `PJRT_Executable_GetAbiVersion_Args`.
/// * `actual_size` - Validated `struct_size` (`>= 24`).
///
/// # Errors
///
/// Never returns an error; returns `Result` to share [`dispatch_raw_abi_version_call`].
///
/// # Safety
///
/// `raw_args` must point to at least `actual_size` writable bytes.
unsafe fn handle_abi_version_executable_get(
    raw_args: *mut std::ffi::c_void,
    actual_size: usize,
) -> Result<(), LibTpuError> {
    let (in_off, out_off) = if actual_size < 32 { (8, 16) } else { (16, 24) };
    // SAFETY: `in_off + 8 <= actual_size`; reads optional `PJRT_Executable*`.
    let exec_ptr = unsafe {
        *raw_args
            .byte_add(in_off)
            .cast::<*const crate::pjrt_types::PJRT_Executable>()
    };
    // SAFETY: `exec_ptr` is null or a valid `PJRT_Executable*`.
    let generation = unsafe { exec_ptr.as_ref() }
        .map_or_else(effective_default_generation, generation_for_executable);
    let major = u32::try_from(crate::pjrt_types::PJRT_API_MAJOR).unwrap_or(0);
    let minor = u32::try_from(crate::pjrt_types::PJRT_API_MINOR).unwrap_or(120);
    let patch = 0_u32;
    let proto_bytes = encode_executable_abi_proto(TPU_PLATFORM_ID, major, minor, patch, generation);
    let out_handle = box_registered_handle(PJRT_AbiVersion_Holder {
        platform_id: TPU_PLATFORM_ID,
        major,
        minor,
        patch,
        generation,
        is_executable: true,
        proto_bytes,
    });
    // SAFETY: `out_off + 8 <= actual_size`; writes output `PJRT_AbiVersion_Holder*`.
    unsafe {
        *raw_args
            .byte_add(out_off)
            .cast::<*mut PJRT_AbiVersion_Holder>() = out_handle;
    }
    Ok(())
}

/// Queries client runtime ABI version (`PJRT_AbiVersion_ClientRuntime`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to `24`-byte `OpenXLA` or `32`-byte `PJRT_Client_RuntimeAbiVersion_Args`.
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to `PJRT_Client_RuntimeAbiVersion_Args`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_AbiVersion_ClientRuntime(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_raw_abi_version_call` (`min_size = 24`).
    unsafe { dispatch_raw_abi_version_call(raw_args, 24, handle_abi_version_client_runtime) }
}

/// Queries executable ABI version (`PJRT_AbiVersion_ExecutableGet`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to `24`-byte `OpenXLA` or `32`-byte `PJRT_Executable_GetAbiVersion_Args`.
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to `PJRT_Executable_GetAbiVersion_Args`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_AbiVersion_ExecutableGet(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_raw_abi_version_call` (`min_size = 24`).
    unsafe { dispatch_raw_abi_version_call(raw_args, 24, handle_abi_version_executable_get) }
}

/// Dual-layout (`16` B `OpenXLA` / `24` B legacy) fallible handler for ABI version handle destruction.
///
/// # Arguments
///
/// * `raw_args` - Validated pointer to `PJRT_*AbiVersion_Destroy_Args`.
/// * `actual_size` - Validated `struct_size` (`>= 16`).
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if `abi_version` is null or unrecognized.
///
/// # Safety
///
/// `raw_args` must point to at least `actual_size` writable bytes.
unsafe fn handle_abi_version_destroy(
    raw_args: *mut std::ffi::c_void,
    actual_size: usize,
) -> Result<(), LibTpuError> {
    let off = if actual_size < 24 { 8 } else { 16 };
    // SAFETY: `off + 8 <= actual_size`; reads `PJRT_AbiVersion_Holder*`.
    let abi_ptr = unsafe { *raw_args.byte_add(off).cast::<*mut PJRT_AbiVersion_Holder>() };
    let _holder = take_live_handle::<PJRT_AbiVersion_Holder>(abi_ptr).ok_or_else(|| {
        LibTpuError::InvalidArgument {
            parameter: "abi_version",
            reason: String::from("null or unregistered PJRT_AbiVersion_Holder handle"),
        }
    })?;
    // SAFETY: `off + 8 <= actual_size`; zeroes destroyed handle slot.
    unsafe {
        *raw_args.byte_add(off).cast::<*mut PJRT_AbiVersion_Holder>() = ptr::null_mut();
    }
    Ok(())
}

/// Destroys a runtime ABI version handle (`PJRT_AbiVersion_RuntimeDestroy`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to `16`-byte `OpenXLA` or `24`-byte `PJRT_AbiVersion_Destroy_Args`.
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to `PJRT_AbiVersion_Destroy_Args`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_AbiVersion_RuntimeDestroy(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_raw_abi_version_call` (`min_size = 16`).
    unsafe { dispatch_raw_abi_version_call(raw_args, 16, handle_abi_version_destroy) }
}

/// Dual-layout (`24` B `OpenXLA` / `40` B legacy) handler for [`PJRT_AbiVersion_RuntimeCompatibleWithRuntime`].
///
/// # Arguments
///
/// * `raw_args` - Validated pointer to `PJRT_RuntimeAbiVersion_IsCompatibleWithRuntime_Args`.
/// * `actual_size` - Validated `struct_size` (`>= 24`).
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if either handle is null/invalid, or (under the `24`-byte
/// `OpenXLA` status-based contract) when the two runtime ABI versions are incompatible.
///
/// # Safety
///
/// `raw_args` must point to at least `actual_size` writable bytes.
unsafe fn handle_abi_version_compatible_with_runtime(
    raw_args: *mut std::ffi::c_void,
    actual_size: usize,
) -> Result<(), LibTpuError> {
    let is_openxla_24 = actual_size < 40;
    let (lhs_off, rhs_off) = if is_openxla_24 { (8, 16) } else { (16, 24) };
    // SAFETY: `rhs_off + 8 <= actual_size`; reads both `const PJRT_AbiVersion_Holder*` pointers.
    let (lhs_ptr, rhs_ptr) = unsafe {
        (
            *raw_args
                .byte_add(lhs_off)
                .cast::<*const PJRT_AbiVersion_Holder>(),
            *raw_args
                .byte_add(rhs_off)
                .cast::<*const PJRT_AbiVersion_Holder>(),
        )
    };
    let lhs = borrow_live_handle::<PJRT_AbiVersion_Holder>(lhs_ptr).ok_or_else(|| {
        LibTpuError::InvalidArgument {
            parameter: "abi_version",
            reason: String::from("null or unregistered runtime PJRT_AbiVersion_Holder handle"),
        }
    })?;
    let rhs = borrow_live_handle::<PJRT_AbiVersion_Holder>(rhs_ptr).ok_or_else(|| {
        LibTpuError::InvalidArgument {
            parameter: "other_abi_version",
            reason: String::from("null or unregistered peer PJRT_AbiVersion_Holder handle"),
        }
    })?;
    let compatible = lhs.platform_id == rhs.platform_id
        && lhs.major == rhs.major
        && lhs.minor == rhs.minor
        && lhs.generation == rhs.generation;
    if is_openxla_24 {
        if !compatible {
            return Err(LibTpuError::InvalidArgument {
                parameter: "other_abi_version",
                reason: String::from("Runtime ABI versions are incompatible"),
            });
        }
    } else {
        // SAFETY: `actual_size >= 40` covers `is_compatible_out` at `+32`.
        unsafe {
            *raw_args.byte_add(32).cast::<usize>() = usize::from(compatible);
        }
    }
    Ok(())
}

/// Dual-layout (`24` B `OpenXLA` / `40` B legacy) handler for [`PJRT_AbiVersion_RuntimeCompatibleWithExecutable`].
///
/// # Arguments
///
/// * `raw_args` - Validated pointer to `PJRT_RuntimeAbiVersion_IsCompatibleWithExecutable_Args`.
/// * `actual_size` - Validated `struct_size` (`>= 24`).
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if either handle is null/invalid, or (under the `24`-byte
/// `OpenXLA` status-based contract) when the runtime and executable ABI versions are incompatible.
///
/// # Safety
///
/// `raw_args` must point to at least `actual_size` writable bytes.
unsafe fn handle_abi_version_compatible_with_executable(
    raw_args: *mut std::ffi::c_void,
    actual_size: usize,
) -> Result<(), LibTpuError> {
    let is_openxla_24 = actual_size < 40;
    let (lhs_off, rhs_off) = if is_openxla_24 { (8, 16) } else { (16, 24) };
    // SAFETY: `rhs_off + 8 <= actual_size`; reads both `const PJRT_AbiVersion_Holder*` pointers.
    let (lhs_ptr, rhs_ptr) = unsafe {
        (
            *raw_args
                .byte_add(lhs_off)
                .cast::<*const PJRT_AbiVersion_Holder>(),
            *raw_args
                .byte_add(rhs_off)
                .cast::<*const PJRT_AbiVersion_Holder>(),
        )
    };
    let runtime = borrow_live_handle::<PJRT_AbiVersion_Holder>(lhs_ptr).ok_or_else(|| {
        LibTpuError::InvalidArgument {
            parameter: "abi_version",
            reason: String::from("null or unregistered runtime PJRT_AbiVersion_Holder handle"),
        }
    })?;
    let executable = borrow_live_handle::<PJRT_AbiVersion_Holder>(rhs_ptr).ok_or_else(|| {
        LibTpuError::InvalidArgument {
            parameter: "other_abi_version",
            reason: String::from("null or unregistered executable PJRT_AbiVersion_Holder handle"),
        }
    })?;
    let compatible = runtime.platform_id == executable.platform_id
        && runtime.major == executable.major
        && runtime.minor >= executable.minor
        && runtime.generation == executable.generation;
    if is_openxla_24 {
        if !compatible {
            return Err(LibTpuError::InvalidArgument {
                parameter: "executable_abi_version",
                reason: String::from("Executable ABI version is incompatible with runtime"),
            });
        }
    } else {
        // SAFETY: `actual_size >= 40` covers `is_compatible_out` at `+32`.
        unsafe {
            *raw_args.byte_add(32).cast::<usize>() = usize::from(compatible);
        }
    }
    Ok(())
}

/// Checks runtime ABI compatibility with another runtime (`PJRT_AbiVersion_RuntimeCompatibleWithRuntime`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to `24`-byte `OpenXLA` or `40`-byte `PJRT_AbiVersion_IsCompatible_Args`.
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to `PJRT_AbiVersion_IsCompatible_Args`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_AbiVersion_RuntimeCompatibleWithRuntime(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_raw_abi_version_call` (`min_size = 24`).
    unsafe {
        dispatch_raw_abi_version_call(raw_args, 24, handle_abi_version_compatible_with_runtime)
    }
}

/// Checks runtime ABI compatibility with an executable (`PJRT_AbiVersion_RuntimeCompatibleWithExecutable`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to `24`-byte `OpenXLA` or `40`-byte `PJRT_AbiVersion_IsCompatible_Args`.
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to `PJRT_AbiVersion_IsCompatible_Args`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_AbiVersion_RuntimeCompatibleWithExecutable(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_raw_abi_version_call` (`min_size = 24`).
    unsafe {
        dispatch_raw_abi_version_call(raw_args, 24, handle_abi_version_compatible_with_executable)
    }
}

/// Dual-layout (`48` B `OpenXLA` with deleter at `+40` / `48` B legacy with `extension_start` at `+8`) handler for [`PJRT_AbiVersion_RuntimeToProto`] and
///
/// [`PJRT_AbiVersion_ExecutableToProto`].
///
/// # Arguments
///
/// * `raw_args` - Validated `48`-byte `ToProto_Args` pointer.
/// * `is_executable` - `true` for `ExecutableToProto`, `false` for `RuntimeToProto`.
///
/// # Safety
///
/// `raw_args` must point to at least `48` writable bytes.
unsafe fn write_abi_version_to_proto_dual_layout(
    raw_args: *mut std::ffi::c_void,
    is_executable: bool,
) {
    // SAFETY: `raw_args` has `>= 48` valid bytes; slot `+8` is `abi_version` in `OpenXLA` or `extension_start` (`NULL`) in legacy.
    let slot8 = unsafe { *raw_args.byte_add(8).cast::<*const PJRT_AbiVersion_Holder>() };
    if let Some(openxla_holder) = borrow_live_handle::<PJRT_AbiVersion_Holder>(slot8) {
        let (ptr, len, holder) = box_serialized_artifact(openxla_holder.proto_bytes.clone());
        let deleter: Option<extern "C" fn(*mut std::ffi::c_void)> =
            Some(crate::pjrt_helpers::pjrt_serialized_artifact_deleter);
        // SAFETY: `OpenXLA` `48`-byte layout writes `serialized_proto` (`+16`), `size` (`+24`), `holder` (`+32`), `deleter` (`+40`).
        unsafe {
            *raw_args.byte_add(16).cast::<*const std::os::raw::c_char>() = ptr;
            *raw_args.byte_add(24).cast::<usize>() = len;
            *raw_args.byte_add(32).cast::<*mut std::ffi::c_void>() = holder.cast();
            *raw_args
                .byte_add(40)
                .cast::<Option<extern "C" fn(*mut std::ffi::c_void)>>() = deleter;
        }
    } else {
        // SAFETY: Legacy `48`-byte layout has `abi_version` at `+16`.
        let slot16 = unsafe {
            *raw_args
                .byte_add(16)
                .cast::<*const PJRT_AbiVersion_Holder>()
        };
        let encoded = borrow_live_handle::<PJRT_AbiVersion_Holder>(slot16).map_or_else(
            || {
                let maj = u32::try_from(crate::pjrt_types::PJRT_API_MAJOR).unwrap_or(0);
                let min = u32::try_from(crate::pjrt_types::PJRT_API_MINOR).unwrap_or(120);
                let g = global_init_config().generation;
                if is_executable {
                    encode_executable_abi_proto(TPU_PLATFORM_ID, maj, min, 0, g)
                } else {
                    encode_runtime_abi_proto(TPU_PLATFORM_ID, maj, min, 0, g)
                }
            },
            |h| h.proto_bytes.clone(),
        );
        let (ptr, len, holder) = box_serialized_artifact(encoded);
        // SAFETY: Legacy `48`-byte layout writes `serialized_proto` (`+24`), `size` (`+32`), `holder` (`+40`).
        unsafe {
            *raw_args.byte_add(24).cast::<*const std::os::raw::c_char>() = ptr;
            *raw_args.byte_add(32).cast::<usize>() = len;
            *raw_args.byte_add(40).cast::<*mut std::ffi::c_void>() = holder.cast();
        }
    }
}

/// Dual-layout handler for [`PJRT_AbiVersion_RuntimeToProto`].
///
/// # Arguments
///
/// * `raw_args` - Validated `48`-byte `PJRT_RuntimeAbiVersion_ToProto_Args` pointer.
/// * `_actual_size` - Validated `struct_size` (`>= 48`).
///
/// # Errors
///
/// Never returns an error; returns `Result` to share [`dispatch_raw_abi_version_call`].
///
/// # Safety
///
/// `raw_args` must point to at least `48` writable bytes.
unsafe fn handle_abi_version_runtime_to_proto(
    raw_args: *mut std::ffi::c_void,
    _actual_size: usize,
) -> Result<(), LibTpuError> {
    // SAFETY: `raw_args` has `>= 48` writable bytes.
    unsafe {
        write_abi_version_to_proto_dual_layout(raw_args, false);
    }
    Ok(())
}

/// Serializes runtime ABI version to protobuf (`PJRT_AbiVersion_RuntimeToProto`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to `48`-byte `OpenXLA` or legacy `PJRT_AbiVersion_ToProto_Args`.
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to `PJRT_AbiVersion_ToProto_Args`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_AbiVersion_RuntimeToProto(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_raw_abi_version_call` (`min_size = 48`).
    unsafe { dispatch_raw_abi_version_call(raw_args, 48, handle_abi_version_runtime_to_proto) }
}

/// Dual-layout (`24` B `OpenXLA` / `32` B legacy) handler for [`PJRT_AbiVersion_RuntimePlatformId`]
/// and [`PJRT_AbiVersion_ExecutablePlatformId`].
///
/// # Arguments
///
/// * `raw_args` - Validated pointer to `PJRT_*AbiVersion_PlatformId_Args`.
/// * `actual_size` - Validated `struct_size` (`>= 24`).
///
/// # Errors
///
/// Never returns an error; returns `Result` to share [`dispatch_raw_abi_version_call`].
///
/// # Safety
///
/// `raw_args` must point to at least `actual_size` writable bytes.
unsafe fn handle_abi_version_platform_id(
    raw_args: *mut std::ffi::c_void,
    actual_size: usize,
) -> Result<(), LibTpuError> {
    let (in_off, out_off) = if actual_size < 32 { (8, 16) } else { (16, 24) };
    // SAFETY: `in_off + 8 <= actual_size`; reads `const PJRT_AbiVersion_Holder*`.
    let abi_ptr = unsafe {
        *raw_args
            .byte_add(in_off)
            .cast::<*const PJRT_AbiVersion_Holder>()
    };
    let pid = borrow_live_handle::<PJRT_AbiVersion_Holder>(abi_ptr)
        .map_or(TPU_PLATFORM_ID, |h| h.platform_id);
    // SAFETY: `out_off + 8 <= actual_size`; writes `u64` platform ID.
    unsafe {
        *raw_args.byte_add(out_off).cast::<u64>() = pid;
    }
    Ok(())
}

/// Queries platform ID from runtime ABI version (`PJRT_AbiVersion_RuntimePlatformId`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to `24`-byte `OpenXLA` or `32`-byte `PJRT_AbiVersion_PlatformId_Args`.
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to `PJRT_AbiVersion_PlatformId_Args`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_AbiVersion_RuntimePlatformId(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_raw_abi_version_call` (`min_size = 24`).
    unsafe { dispatch_raw_abi_version_call(raw_args, 24, handle_abi_version_platform_id) }
}

/// Destroys an executable ABI version handle (`PJRT_AbiVersion_ExecutableDestroy`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to `16`-byte `OpenXLA` or `24`-byte `PJRT_AbiVersion_Destroy_Args`.
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to `PJRT_AbiVersion_Destroy_Args`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_AbiVersion_ExecutableDestroy(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    std::hint::black_box(7_u8);
    // SAFETY: Delegated to `dispatch_raw_abi_version_call` (`min_size = 16`).
    unsafe { dispatch_raw_abi_version_call(raw_args, 16, handle_abi_version_destroy) }
}

/// Dual-layout handler for [`PJRT_AbiVersion_ExecutableToProto`].
///
/// # Arguments
///
/// * `raw_args` - Validated `48`-byte `PJRT_ExecutableAbiVersion_ToProto_Args` pointer.
/// * `_actual_size` - Validated `struct_size` (`>= 48`).
///
/// # Errors
///
/// Never returns an error; returns `Result` to share [`dispatch_raw_abi_version_call`].
///
/// # Safety
///
/// `raw_args` must point to at least `48` writable bytes.
unsafe fn handle_abi_version_executable_to_proto(
    raw_args: *mut std::ffi::c_void,
    _actual_size: usize,
) -> Result<(), LibTpuError> {
    // SAFETY: `raw_args` has `>= 48` writable bytes.
    unsafe {
        write_abi_version_to_proto_dual_layout(raw_args, true);
    }
    Ok(())
}

/// Serializes executable ABI version to protobuf (`PJRT_AbiVersion_ExecutableToProto`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to `48`-byte `OpenXLA` or legacy `PJRT_AbiVersion_ToProto_Args`.
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to `PJRT_AbiVersion_ToProto_Args`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_AbiVersion_ExecutableToProto(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_raw_abi_version_call` (`min_size = 48`).
    unsafe { dispatch_raw_abi_version_call(raw_args, 48, handle_abi_version_executable_to_proto) }
}

/// Queries platform ID from executable ABI version (`PJRT_AbiVersion_ExecutablePlatformId`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to `24`-byte `OpenXLA` or `32`-byte `PJRT_AbiVersion_PlatformId_Args`.
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to `PJRT_AbiVersion_PlatformId_Args`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_AbiVersion_ExecutablePlatformId(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    std::hint::black_box(9_u8);
    // SAFETY: Delegated to `dispatch_raw_abi_version_call` (`min_size = 24`).
    unsafe { dispatch_raw_abi_version_call(raw_args, 24, handle_abi_version_platform_id) }
}

/// Dual-layout (`32` B `OpenXLA` / `40` B legacy) fallible handler for [`PJRT_AbiVersion_RuntimeFromProto`].
///
/// # Arguments
///
/// * `raw_args` - Validated pointer to `PJRT_RuntimeAbiVersion_FromProto_Args`.
/// * `actual_size` - Validated `struct_size` (`>= 32`).
///
/// # Errors
///
/// Returns [`LibTpuError`] if `serialized_proto` is null when `serialized_proto_size > 0` or
/// protobuf wire decoding fails.
///
/// # Safety
///
/// `raw_args` must point to at least `actual_size` writable bytes, and when `serialized_proto` is
/// non-null it must point to `serialized_proto_size` valid bytes.
unsafe fn handle_abi_version_runtime_from_proto(
    raw_args: *mut std::ffi::c_void,
    actual_size: usize,
) -> Result<(), LibTpuError> {
    use libtpu_core::proto::ProtoSchemaMessage as _;
    let (ptr_off, len_off, out_off) = if actual_size < 40 {
        (8, 16, 24)
    } else {
        (16, 24, 32)
    };
    // SAFETY: `out_off + 8 <= actual_size`; reads `(serialized_proto, serialized_proto_size)`.
    let (serialized_proto, serialized_proto_size) = unsafe {
        (
            *raw_args
                .byte_add(ptr_off)
                .cast::<*const std::os::raw::c_char>(),
            *raw_args.byte_add(len_off).cast::<usize>(),
        )
    };
    if serialized_proto_size > 0 && serialized_proto.is_null() {
        return Err(LibTpuError::InvalidArgument {
            parameter: "serialized_proto",
            reason: String::from("PJRT_AbiVersion_RuntimeFromProto serialized_proto is null"),
        });
    }
    let proto_bytes = if serialized_proto_size == 0 {
        Vec::new()
    } else {
        // SAFETY: `serialized_proto` is non-null with `serialized_proto_size` bytes.
        unsafe {
            std::slice::from_raw_parts(serialized_proto.cast::<u8>(), serialized_proto_size)
                .to_vec()
        }
    };
    let default_minor = u32::try_from(crate::pjrt_types::PJRT_API_MINOR).unwrap_or(120);
    let decoded = if proto_bytes.is_empty() {
        libtpu_core::proto::RuntimeAbiVersionProto {
            platform: TPU_PLATFORM_ID,
            version: format!("0.{default_minor}.0").into_bytes(),
        }
    } else {
        libtpu_core::proto::RuntimeAbiVersionProto::decode_proto(&proto_bytes)?
    };
    let platform_id = if decoded.platform == 0 {
        TPU_PLATFORM_ID
    } else {
        decoded.platform
    };
    let (major, minor, patch, generation) = parse_abi_version_tag(&decoded.version);
    let normalized = if proto_bytes.is_empty() {
        encode_runtime_abi_proto(platform_id, major, minor, patch, generation)
    } else {
        proto_bytes
    };
    let out_handle = box_registered_handle(PJRT_AbiVersion_Holder {
        platform_id,
        major,
        minor,
        patch,
        generation,
        is_executable: false,
        proto_bytes: normalized,
    });
    // SAFETY: `out_off + 8 <= actual_size`; writes output `PJRT_AbiVersion_Holder*`.
    unsafe {
        *raw_args
            .byte_add(out_off)
            .cast::<*mut PJRT_AbiVersion_Holder>() = out_handle;
    }
    Ok(())
}

/// Dual-layout (`32` B `OpenXLA` / `40` B legacy) fallible handler for [`PJRT_AbiVersion_ExecutableFromProto`].
///
/// # Arguments
///
/// * `raw_args` - Validated pointer to `PJRT_ExecutableAbiVersion_FromProto_Args`.
/// * `actual_size` - Validated `struct_size` (`>= 32`).
///
/// # Errors
///
/// Returns [`LibTpuError`] if `serialized_proto` is null when `serialized_proto_size > 0` or
/// protobuf wire decoding fails.
///
/// # Safety
///
/// `raw_args` must point to at least `actual_size` writable bytes, and when `serialized_proto` is
/// non-null it must point to `serialized_proto_size` valid bytes.
unsafe fn handle_abi_version_executable_from_proto(
    raw_args: *mut std::ffi::c_void,
    actual_size: usize,
) -> Result<(), LibTpuError> {
    use libtpu_core::proto::ProtoSchemaMessage as _;
    let (ptr_off, len_off, out_off) = if actual_size < 40 {
        (8, 16, 24)
    } else {
        (16, 24, 32)
    };
    // SAFETY: `out_off + 8 <= actual_size`; reads `(serialized_proto, serialized_proto_size)`.
    let (serialized_proto, serialized_proto_size) = unsafe {
        (
            *raw_args
                .byte_add(ptr_off)
                .cast::<*const std::os::raw::c_char>(),
            *raw_args.byte_add(len_off).cast::<usize>(),
        )
    };
    if serialized_proto_size > 0 && serialized_proto.is_null() {
        return Err(LibTpuError::InvalidArgument {
            parameter: "serialized_proto",
            reason: String::from("PJRT_AbiVersion_ExecutableFromProto serialized_proto is null"),
        });
    }
    let proto_bytes = if serialized_proto_size == 0 {
        Vec::new()
    } else {
        // SAFETY: `serialized_proto` is non-null with `serialized_proto_size` bytes.
        unsafe {
            std::slice::from_raw_parts(serialized_proto.cast::<u8>(), serialized_proto_size)
                .to_vec()
        }
    };
    let default_minor = u32::try_from(crate::pjrt_types::PJRT_API_MINOR).unwrap_or(120);
    let decoded = if proto_bytes.is_empty() {
        libtpu_core::proto::ExecutableAbiVersionProto {
            platform: TPU_PLATFORM_ID,
            version: format!("0.{default_minor}.0").into_bytes(),
        }
    } else {
        libtpu_core::proto::ExecutableAbiVersionProto::decode_proto(&proto_bytes)?
    };
    let platform_id = if decoded.platform == 0 {
        TPU_PLATFORM_ID
    } else {
        decoded.platform
    };
    let (major, minor, patch, generation) = parse_abi_version_tag(&decoded.version);
    let normalized = if proto_bytes.is_empty() {
        encode_executable_abi_proto(platform_id, major, minor, patch, generation)
    } else {
        proto_bytes
    };
    let out_handle = box_registered_handle(PJRT_AbiVersion_Holder {
        platform_id,
        major,
        minor,
        patch,
        generation,
        is_executable: true,
        proto_bytes: normalized,
    });
    // SAFETY: `out_off + 8 <= actual_size`; writes output `PJRT_AbiVersion_Holder*`.
    unsafe {
        *raw_args
            .byte_add(out_off)
            .cast::<*mut PJRT_AbiVersion_Holder>() = out_handle;
    }
    Ok(())
}

/// Deserializes runtime ABI version from protobuf (`PJRT_AbiVersion_RuntimeFromProto`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to `32`-byte `OpenXLA` or `40`-byte `PJRT_AbiVersion_FromProto_Args`.
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to `PJRT_AbiVersion_FromProto_Args`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_AbiVersion_RuntimeFromProto(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_raw_abi_version_call` (`min_size = 32`).
    unsafe { dispatch_raw_abi_version_call(raw_args, 32, handle_abi_version_runtime_from_proto) }
}

/// Deserializes executable ABI version from protobuf (`PJRT_AbiVersion_ExecutableFromProto`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to `32`-byte `OpenXLA` or `40`-byte `PJRT_AbiVersion_FromProto_Args`.
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to `PJRT_AbiVersion_FromProto_Args`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_AbiVersion_ExecutableFromProto(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_raw_abi_version_call` (`min_size = 32`).
    unsafe { dispatch_raw_abi_version_call(raw_args, 32, handle_abi_version_executable_from_proto) }
}
