//! PJRT ABI Version, Shardings, and TPU Executable extension entrypoints (`0.0.54`).
//!
//! Implements `PJRT_AbiVersion_Extension`, `PJRT_Shardings_Extension`, and `PJRT_TpuExecutable_Extension`.

#[allow(clippy::wildcard_imports)]
use super::args::*;
use super::dispatch_typed_extension_args;
use crate::pjrt_helpers::box_serialized_artifact;
use crate::pjrt_types::PJRT_Error;
use libtpu_core::config::global_init_config;
use libtpu_core::error::LibTpuError;
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Static wire-encoded replicated `xla.OpSharding` (`type = REPLICATED`) for null-executable probes.
static DEFAULT_OP_SHARDING_WIRE: [u8; 2] = [0x08, 0x00];

/// Static pointer wrapper for [`DEFAULT_OP_SHARDING_WIRE`].
#[repr(transparent)]
struct StaticDefaultShardingPtrs([*const std::os::raw::c_char; 1]);

// SAFETY: Points to immutable `'static` bytes in `DEFAULT_OP_SHARDING_WIRE`.
unsafe impl Sync for StaticDefaultShardingPtrs {}

/// Static default sharding pointer array for null-handle probes.
static DEFAULT_SHARDING_PTRS: StaticDefaultShardingPtrs =
    StaticDefaultShardingPtrs([DEFAULT_OP_SHARDING_WIRE.as_ptr().cast()]);

/// Static default sharding byte-length array for null-handle probes.
static DEFAULT_SHARDING_SIZES: [usize; 1] = [DEFAULT_OP_SHARDING_WIRE.len()];

/// Atomic counter tracking standalone compilation environment override calls when no executable handle is supplied.
static STANDALONE_ENV_OVERRIDES: AtomicUsize = AtomicUsize::new(0);

/// `PJRT_AbiVersion_Extension` (`ext_type = 20`, `120` bytes) dual-layout entrypoints.
///
mod abi_version;
use abi_version::generation_for_executable;
pub use abi_version::*;

/// Strongly-typed handler for [`PJRT_Shardings_ParameterShardings`].
///
/// # Arguments
///
/// * `args` - Validated [`PJRT_Shardings_PJRT_Executable_Shardings_Args`] structure.
///
/// # Safety
///
/// If `args.executable` is non-null, it must point to a valid [`crate::pjrt_types::PJRT_Executable`].
unsafe fn handle_executable_parameter_shardings(
    args: &mut PJRT_Shardings_PJRT_Executable_Shardings_Args,
) {
    // SAFETY: `args.executable` is null or a valid `PJRT_Executable*`.
    if let Some(exec) = unsafe { args.executable.as_ref() } {
        args.shardings = exec.param_sharding_ptrs.as_ptr();
        args.sharding_sizes = exec.param_sharding_sizes.as_ptr();
        args.num_items = exec.param_sharding_ptrs.len();
    } else {
        args.shardings = DEFAULT_SHARDING_PTRS.0.as_ptr();
        args.sharding_sizes = DEFAULT_SHARDING_SIZES.as_ptr();
        args.num_items = 1;
    }
}

/// Strongly-typed handler for [`PJRT_Shardings_OutputShardings`].
///
/// # Arguments
///
/// * `args` - Validated [`PJRT_Shardings_PJRT_Executable_Shardings_Args`] structure.
///
/// # Safety
///
/// If `args.executable` is non-null, it must point to a valid [`crate::pjrt_types::PJRT_Executable`].
unsafe fn handle_executable_output_shardings(
    args: &mut PJRT_Shardings_PJRT_Executable_Shardings_Args,
) {
    // SAFETY: `args.executable` is null or a valid `PJRT_Executable*`.
    if let Some(exec) = unsafe { args.executable.as_ref() } {
        args.shardings = exec.output_sharding_ptrs.as_ptr();
        args.sharding_sizes = exec.output_sharding_sizes.as_ptr();
        args.num_items = exec.output_sharding_ptrs.len();
    } else {
        args.shardings = DEFAULT_SHARDING_PTRS.0.as_ptr();
        args.sharding_sizes = DEFAULT_SHARDING_SIZES.as_ptr();
        args.num_items = 1;
    }
}

/// Queries parameter shardings (`xla.OpSharding` proto) of an executable (`PJRT_Shardings_ParameterShardings`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_Shardings_PJRT_Executable_Shardings_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_Shardings_PJRT_Executable_Shardings_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Shardings_ParameterShardings(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_extension_args`.
    unsafe {
        dispatch_typed_extension_args::<PJRT_Shardings_PJRT_Executable_Shardings_Args>(
            raw_args,
            handle_executable_parameter_shardings,
        )
    }
}

/// Queries output shardings (`xla.OpSharding` proto) of an executable (`PJRT_Shardings_OutputShardings`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_Shardings_PJRT_Executable_Shardings_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_Shardings_PJRT_Executable_Shardings_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Shardings_OutputShardings(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_extension_args`.
    unsafe {
        dispatch_typed_extension_args::<PJRT_Shardings_PJRT_Executable_Shardings_Args>(
            raw_args,
            handle_executable_output_shardings,
        )
    }
}

/// Strongly-typed handler for [`PJRT_TpuExecutable_GetTargetArguments`].
///
/// # Arguments
///
/// * `args` - Validated [`PJRT_TpuExecutable_ProtoQuery_Args`] structure.
///
/// # Safety
///
/// If `args.executable` is non-null, it must point to a valid [`crate::pjrt_types::PJRT_Executable`].
unsafe fn handle_tpu_executable_target_arguments(args: &mut PJRT_TpuExecutable_ProtoQuery_Args) {
    use libtpu_core::proto::{ProtoSchemaMessage as _, TpuGenerationProtoExt as _};
    // SAFETY: `args.executable` is null or a valid `PJRT_Executable*`.
    let tpu_gen = unsafe { args.executable.as_ref() }.map_or_else(
        || global_init_config().generation,
        generation_for_executable,
    );
    let target_bytes =
        libtpu_core::proto::TargetArgumentsProto::from_generation(tpu_gen).encode_proto();
    let (ptr, len, holder) = box_serialized_artifact(target_bytes);
    args.serialized_bytes = ptr;
    args.serialized_bytes_size = len;
    args.holder = holder;
}

/// Queries TPU target arguments from an executable (`PJRT_TpuExecutable_GetTargetArguments`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_TpuExecutable_ProtoQuery_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_TpuExecutable_ProtoQuery_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_TpuExecutable_GetTargetArguments(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_extension_args`.
    unsafe {
        dispatch_typed_extension_args::<PJRT_TpuExecutable_ProtoQuery_Args>(
            raw_args,
            handle_tpu_executable_target_arguments,
        )
    }
}

/// Strongly-typed handler for [`PJRT_TpuExecutable_GetHloModuleWithConfig`].
///
/// # Arguments
///
/// * `args` - Validated [`PJRT_TpuExecutable_ProtoQuery_Args`] structure.
///
/// # Safety
///
/// If `args.executable` is non-null, it must point to a valid [`crate::pjrt_types::PJRT_Executable`].
unsafe fn handle_tpu_executable_hlo_module_with_config(
    args: &mut PJRT_TpuExecutable_ProtoQuery_Args,
) {
    use libtpu_core::proto::ProtoSchemaMessage as _;
    // SAFETY: `args.executable` is null or a valid `PJRT_Executable*`.
    let exec_opt = unsafe { args.executable.as_ref() };
    let (hlo_mod, cfg_proto) = exec_opt.map_or_else(
        || {
            (
                libtpu_core::proto::HloModuleProto::default(),
                libtpu_core::proto::HloModuleConfigProto::default(),
            )
        },
        |e| {
            let prog = &e.inner.program;
            let cfg = libtpu_core::proto::HloModuleConfigProto {
                replica_count: i64::try_from(prog.num_replicas).unwrap_or(1),
                num_partitions: i64::try_from(prog.num_partitions).unwrap_or(1),
                use_spmd_partitioning: prog.num_partitions > 1,
                ..libtpu_core::proto::HloModuleConfigProto::default()
            };
            (prog.resolved_hlo_module_proto(), cfg)
        },
    );
    let encoded = libtpu_core::proto::HloModuleProtoWithConfig {
        hlo_module: Some(hlo_mod),
        config: Some(cfg_proto),
    }
    .encode_proto();
    let (ptr, len, holder) = box_serialized_artifact(encoded);
    args.serialized_bytes = ptr;
    args.serialized_bytes_size = len;
    args.holder = holder;
}

/// Queries `HloModuleProtoWithConfig` from an executable (`PJRT_TpuExecutable_GetHloModuleWithConfig`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_TpuExecutable_ProtoQuery_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_TpuExecutable_ProtoQuery_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_TpuExecutable_GetHloModuleWithConfig(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_extension_args`.
    unsafe {
        dispatch_typed_extension_args::<PJRT_TpuExecutable_ProtoQuery_Args>(
            raw_args,
            handle_tpu_executable_hlo_module_with_config,
        )
    }
}

/// Strongly-typed handler for [`PJRT_TpuExecutable_Reserved`].
///
/// # Arguments
///
/// * `args` - Validated [`PJRT_Megascale_Handle_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid mutable [`PJRT_Megascale_Handle_Args`] reference.
unsafe fn handle_tpu_executable_reserved(args: &mut PJRT_Megascale_Handle_Args) {
    STANDALONE_ENV_OVERRIDES.fetch_add(1, Ordering::Relaxed);
    args.handle = ptr::null_mut();
}

/// Reserved slot 3 of `PJRT_TpuExecutable_Extension` (`PJRT_TpuExecutable_Reserved`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_Megascale_Handle_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_Megascale_Handle_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_TpuExecutable_Reserved(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_extension_args`.
    unsafe {
        dispatch_typed_extension_args::<PJRT_Megascale_Handle_Args>(
            raw_args,
            handle_tpu_executable_reserved,
        )
    }
}

/// Strongly-typed handler for [`PJRT_TpuExecutable_GetCompiledMemoryStats`].
///
/// # Arguments
///
/// * `args` - Validated [`PJRT_TpuExecutable_GetCompiledMemoryStats_Args`] structure.
///
/// # Safety
///
/// If `args.executable` is non-null, it must point to a valid [`crate::pjrt_types::PJRT_Executable`].
unsafe fn handle_tpu_executable_get_compiled_memory_stats(
    args: &mut PJRT_TpuExecutable_GetCompiledMemoryStats_Args,
) {
    // SAFETY: `args.executable` is null or a valid `PJRT_Executable*`.
    let exec_opt = unsafe { args.executable.as_ref() };
    let (code_sz, arg_sz, out_sz, alias_sz, temp_sz) =
        exec_opt.map_or((256, 64, 32, 0, 128), |e| {
            let ms = &e.inner.program.memory_stats;
            (
                ms.generated_code_size_in_bytes,
                ms.argument_size_in_bytes,
                ms.output_size_in_bytes,
                ms.alias_size_in_bytes,
                ms.temp_size_in_bytes,
            )
        });
    args.generated_code_size_in_bytes = code_sz;
    args.argument_size_in_bytes = arg_sz;
    args.output_size_in_bytes = out_sz;
    args.alias_size_in_bytes = alias_sz;
    args.temp_size_in_bytes = temp_sz;
}

/// Queries compiled HBM/VMEM memory statistics from an executable (`PJRT_TpuExecutable_GetCompiledMemoryStats`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_TpuExecutable_GetCompiledMemoryStats_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_TpuExecutable_GetCompiledMemoryStats_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_TpuExecutable_GetCompiledMemoryStats(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_extension_args`.
    unsafe {
        dispatch_typed_extension_args::<PJRT_TpuExecutable_GetCompiledMemoryStats_Args>(
            raw_args,
            handle_tpu_executable_get_compiled_memory_stats,
        )
    }
}

/// Strongly-typed handler for [`PJRT_TpuExecutable_RunHloCostAnalysis`].
///
/// # Arguments
///
/// * `args` - Validated [`PJRT_TpuExecutable_RunHloCostAnalysis_Args`] structure.
///
/// # Safety
///
/// If `args.executable` is non-null, it must point to a valid [`crate::pjrt_types::PJRT_Executable`].
unsafe fn handle_tpu_executable_cost_analysis(
    args: &mut PJRT_TpuExecutable_RunHloCostAnalysis_Args,
) {
    // SAFETY: `args.executable` is null or a valid `PJRT_Executable*`.
    args.num_properties_out = unsafe { args.executable.as_ref() }.map_or(4, |exec| {
        let prog = &exec.inner.program;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let flops_cost = prog.cost_analysis.flops.max(1.0) as usize;
        flops_cost.max(prog.instruction_bundles.len().max(1))
    });
}

/// Runs HLO cost analysis on an executable (`PJRT_TpuExecutable_RunHloCostAnalysis`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_TpuExecutable_RunHloCostAnalysis_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_TpuExecutable_RunHloCostAnalysis_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_TpuExecutable_RunHloCostAnalysis(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_extension_args`.
    unsafe {
        dispatch_typed_extension_args::<PJRT_TpuExecutable_RunHloCostAnalysis_Args>(
            raw_args,
            handle_tpu_executable_cost_analysis,
        )
    }
}

/// Strongly-typed handler for [`PJRT_TpuExecutable_SetTpuCompilationEnv`].
///
/// # Arguments
///
/// * `args` - Validated [`PJRT_TpuExecutable_SetTpuCompilationEnv_Args`] structure.
///
/// # Safety
///
/// If `args.executable` is non-null, it must point to a valid [`crate::pjrt_types::PJRT_Executable`].
unsafe fn handle_tpu_executable_set_env(args: &mut PJRT_TpuExecutable_SetTpuCompilationEnv_Args) {
    use libtpu_core::proto::ProtoSchemaMessage as _;
    // SAFETY: `args.executable` is null or a valid `PJRT_Executable*`.
    if let Some(exec) = unsafe { args.executable.as_ref() } {
        let mut arena = exec.ext_arena.lock();
        if !args.serialized_env.is_null() && args.serialized_env_size > 0 {
            // SAFETY: `serialized_env` is non-null with `serialized_env_size` bytes.
            let raw_env = unsafe {
                std::slice::from_raw_parts(args.serialized_env, args.serialized_env_size)
            };
            if let Ok(decoded) =
                libtpu_core::proto::TpuCompilationEnvironmentProto::decode_proto(raw_env)
            {
                arena.tpu_compilation_env = decoded;
            }
        }
        arena.overrides_count = arena.overrides_count.saturating_add(1);
        arena.tpu_compilation_env.xla_tpu_enable_flash_attention = Some(true);
        args.serialized_env_size = arena.overrides_count;
    } else {
        args.serialized_env_size = STANDALONE_ENV_OVERRIDES.fetch_add(1, Ordering::Relaxed) + 1;
    }
}

/// Sets `TpuCompilationEnvironmentProto` field overrides (`PJRT_TpuExecutable_SetTpuCompilationEnv`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_TpuExecutable_SetTpuCompilationEnv_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_TpuExecutable_SetTpuCompilationEnv_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_TpuExecutable_SetTpuCompilationEnv(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_extension_args`.
    unsafe {
        dispatch_typed_extension_args::<PJRT_TpuExecutable_SetTpuCompilationEnv_Args>(
            raw_args,
            handle_tpu_executable_set_env,
        )
    }
}

/// Strongly-typed handler for [`PJRT_TpuExecutable_GetTpuCompilationEnvFieldAsString`].
///
/// # Arguments
///
/// * `args` - Validated [`PJRT_TpuExecutable_ProtoQuery_Args`] structure.
///
/// # Safety
///
/// If `args.executable` is non-null, it must point to a valid [`crate::pjrt_types::PJRT_Executable`].
unsafe fn handle_tpu_executable_get_env_field(args: &mut PJRT_TpuExecutable_ProtoQuery_Args) {
    use libtpu_core::proto::ProtoSchemaMessage as _;
    // SAFETY: `args.executable` is null or a valid `PJRT_Executable*`.
    let encoded = unsafe { args.executable.as_ref() }.map_or_else(
        || {
            libtpu_core::proto::TpuCompilationEnvironmentProto {
                xla_tpu_enable_flash_attention: Some(true),
                ..libtpu_core::proto::TpuCompilationEnvironmentProto::default()
            }
            .encode_proto()
        },
        |exec| exec.ext_arena.lock().tpu_compilation_env.encode_proto(),
    );
    let (ptr, len, holder) = box_serialized_artifact(encoded);
    args.serialized_bytes = ptr;
    args.serialized_bytes_size = len;
    args.holder = holder;
}

/// Queries a `TpuCompilationEnvironmentProto` field as string (`PJRT_TpuExecutable_GetTpuCompilationEnvFieldAsString`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_TpuExecutable_ProtoQuery_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_TpuExecutable_ProtoQuery_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_TpuExecutable_GetTpuCompilationEnvFieldAsString(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_extension_args`.
    unsafe {
        dispatch_typed_extension_args::<PJRT_TpuExecutable_ProtoQuery_Args>(
            raw_args,
            handle_tpu_executable_get_env_field,
        )
    }
}

/// Strongly-typed handler for [`PJRT_TpuExecutable_IsPredeterminedError`].
///
/// # Arguments
///
/// * `args` - Validated [`PJRT_TpuExecutable_ErrorCheck_Args`] structure.
///
/// # Safety
///
/// If `args.error` is non-null, it must point to a valid [`PJRT_Error`].
unsafe fn handle_tpu_executable_is_predetermined_error(
    args: &mut PJRT_TpuExecutable_ErrorCheck_Args,
) {
    // SAFETY: `args.error` is null or a valid `PJRT_Error*`.
    let err_opt = unsafe { args.error.as_ref() };
    let matched = err_opt.map_or_else(
        || {
            LibTpuError::DevicePoisoned {
                device_id: 0,
                launch_id: 0,
                reason: String::new(),
            }
            .is_predetermined_error()
        },
        |e| e.error.is_predetermined_error(),
    );
    args.is_matched = usize::from(matched);
}

/// Checks whether a `PJRT_Error` is a TPU predetermined error (`PJRT_TpuExecutable_IsPredeterminedError`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_TpuExecutable_ErrorCheck_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_TpuExecutable_ErrorCheck_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_TpuExecutable_IsPredeterminedError(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_extension_args`.
    unsafe {
        dispatch_typed_extension_args::<PJRT_TpuExecutable_ErrorCheck_Args>(
            raw_args,
            handle_tpu_executable_is_predetermined_error,
        )
    }
}

/// Strongly-typed handler for [`PJRT_TpuExecutable_IsCancellationPlaceholderError`].
///
/// # Arguments
///
/// * `args` - Validated [`PJRT_TpuExecutable_ErrorCheck_Args`] structure.
///
/// # Safety
///
/// If `args.error` is non-null, it must point to a valid [`PJRT_Error`].
unsafe fn handle_tpu_executable_is_cancellation_error(
    args: &mut PJRT_TpuExecutable_ErrorCheck_Args,
) {
    // SAFETY: `args.error` is null or a valid `PJRT_Error*`.
    let err_opt = unsafe { args.error.as_ref() };
    let matched = err_opt.map_or_else(
        || {
            LibTpuError::EventFailed {
                reason: String::new(),
            }
            .is_cancellation_placeholder_error()
        },
        |e| e.error.is_cancellation_placeholder_error(),
    );
    args.is_matched = usize::from(matched);
}

/// Checks whether a `PJRT_Error` is a TPU cancellation placeholder error (`PJRT_TpuExecutable_IsCancellationPlaceholderError`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_TpuExecutable_ErrorCheck_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_TpuExecutable_ErrorCheck_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_TpuExecutable_IsCancellationPlaceholderError(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_extension_args`.
    unsafe {
        dispatch_typed_extension_args::<PJRT_TpuExecutable_ErrorCheck_Args>(
            raw_args,
            handle_tpu_executable_is_cancellation_error,
        )
    }
}

/// Strongly-typed handler for [`PJRT_TpuExecutable_GetFingerprint`].
///
/// # Arguments
///
/// * `args` - Validated [`PJRT_TpuExecutable_GetFingerprint_Args`] structure.
///
/// # Safety
///
/// If `args.executable` is non-null, it must point to a valid [`crate::pjrt_types::PJRT_Executable`].
unsafe fn handle_tpu_executable_get_fingerprint(args: &mut PJRT_TpuExecutable_GetFingerprint_Args) {
    // SAFETY: `args.executable` is null or a valid `PJRT_Executable*`.
    let fp = unsafe { args.executable.as_ref() }.map_or_else(
        || String::from("libtpu-rs-0.0.55-default"),
        |e| e.inner.program.fingerprint.clone(),
    );
    let (ptr, len, holder) = box_serialized_artifact(fp.into_bytes());
    args.fingerprint_bytes = ptr;
    args.fingerprint_size = len;
    args.holder = holder;
}

/// Queries the SHA-256 compilation fingerprint of a TPU executable (`PJRT_TpuExecutable_GetFingerprint`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_TpuExecutable_GetFingerprint_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_TpuExecutable_GetFingerprint_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_TpuExecutable_GetFingerprint(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_extension_args`.
    unsafe {
        dispatch_typed_extension_args::<PJRT_TpuExecutable_GetFingerprint_Args>(
            raw_args,
            handle_tpu_executable_get_fingerprint,
        )
    }
}
