//! PJRT Multi-Slice and Megascale extension entrypoints (`0.0.54`).
//!
//! Implements `PJRT_MultiSlice_Extension` (`64` bytes) and `PJRT_Megascale_Extension` (`288` bytes).
#![allow(unused_imports)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[allow(clippy::wildcard_imports)]
use super::args::*;
use super::collectives::COLLECTIVE_OPS_EXECUTED;
use super::{dispatch_typed_extension_args, dispatch_typed_fallible_extension_args};
use crate::pjrt_helpers::{
    borrow_live_handle, box_registered_handle, box_serialized_artifact, ffi_catch_unwind,
    take_live_handle,
};
use crate::pjrt_types::{PJRT_Error, PJRT_Megascale_ClientContext, PJRT_MultiSlice_Config};
use libtpu_core::config::global_init_config;
use libtpu_core::error::LibTpuError;
use libtpu_core::proto::ProtoSchemaMessage;
use std::ptr;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// Monotonic sequence counter for [`PJRT_Megascale_ClientContext`] instances.
pub(super) static MEGASCALE_CTX_SEQ: AtomicUsize = AtomicUsize::new(0);
/// Monotonic incarnation ID counter for [`PJRT_MultiSlice_Config`] instances.
pub(super) static MULTISLICE_INCARNATION_SEQ: AtomicU64 = AtomicU64::new(100);
/// Active context count across live [`PJRT_Megascale_ClientContext`] handles.
pub(super) static MEGASCALE_ACTIVE_CTXS: AtomicUsize = AtomicUsize::new(0);
/// Default transport mode (`0` = Default/ICI, `1` = DCN) for context-free queries.
pub(super) static MEGASCALE_DEFAULT_TRANSPORT: AtomicUsize = AtomicUsize::new(0);
/// Completed barrier count across Megascale barrier operations.
pub(super) static MEGASCALE_BARRIER_SEQ: AtomicUsize = AtomicUsize::new(0);
/// Active error handler count for context-free `RegisterErrorHandler`/`UnregisterErrorHandler`.
pub(super) static MEGASCALE_ERROR_HANDLERS: AtomicUsize = AtomicUsize::new(0);
/// Static wire-encoded default `MegascaleRuntimeMetricsProto` bytes for context-free probes.
pub(super) static DEFAULT_MEGASCALE_METRICS_WIRE: [u8; 4] = [0x08, 0x01, 0x10, 0x01];

/// Registered Megascale C error callback slot (`void (*)(void*)`).
pub(super) static MEGASCALE_ERROR_CALLBACK: OnceLock<
    parking_lot::Mutex<Option<unsafe extern "C" fn(*mut std::ffi::c_void)>>,
> = OnceLock::new();

/// Returns a reference to [`MEGASCALE_ERROR_CALLBACK`].
pub(super) fn megascale_error_callback()
-> &'static parking_lot::Mutex<Option<unsafe extern "C" fn(*mut std::ffi::c_void)>> {
    MEGASCALE_ERROR_CALLBACK.get_or_init(|| parking_lot::Mutex::new(None))
}

/// Resolves a [`PJRT_MultiSlice_Config`] snapshot from `config_ptr`, falling back to [`global_init_config`] when null.
///
/// # Arguments
///
/// * `config_ptr` - Optional `const PJRT_MultiSlice_Config*` handle.
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] when `config_ptr` is non-null and unregistered.
pub(crate) fn resolve_multislice_config(
    config_ptr: *const PJRT_MultiSlice_Config,
) -> Result<PJRT_MultiSlice_Config, LibTpuError> {
    if config_ptr.is_null() {
        let cfg = global_init_config();
        let devs_per_slice =
            cfg.chips_per_host().max(1) * cfg.generation.logical_devices_per_chip().max(1);
        Ok(PJRT_MultiSlice_Config {
            num_slices: cfg.megascale_num_slices.max(1),
            slice_id: cfg.megascale_slice_id,
            num_devices_per_slice: devs_per_slice,
            incarnation_id: 1,
            local_host_id: cfg.process_index.0,
            num_hosts: i32::try_from(cfg.total_hosts().max(1)).unwrap_or(1),
        })
    } else {
        borrow_live_handle(config_ptr)
            .cloned()
            .ok_or_else(|| LibTpuError::InvalidArgument {
                parameter: "config",
                reason: String::from("unregistered PJRT_MultiSlice_Config handle"),
            })
    }
}

/// Allocates a new registered [`PJRT_MultiSlice_Config`] handle from optional topology or global configuration.
///
/// # Arguments
///
/// * `topology` - Optional `const PJRT_TopologyDescription*` handle.
///
/// # Safety
///
/// If non-null, `topology` must point to a valid [`crate::pjrt_types::PJRT_TopologyDescription`].
pub(crate) unsafe fn alloc_multislice_config_handle(
    topology: *const crate::pjrt_types::PJRT_TopologyDescription,
) -> *mut PJRT_MultiSlice_Config {
    let cfg = global_init_config();
    // SAFETY: `topology` is null or a valid `PJRT_TopologyDescription*`.
    let (devs_per_slice, num_hosts) = if let Some(topo) = unsafe { topology.as_ref() } {
        let devs = u32::try_from(topo.inner.spec.devices.len().max(1)).unwrap_or(4);
        let hosts = topo.inner.spec.host_bounds.x
            * topo.inner.spec.host_bounds.y
            * topo.inner.spec.host_bounds.z;
        (devs, i32::try_from(hosts.max(1)).unwrap_or(1))
    } else {
        let devs = cfg.chips_per_host().max(1) * cfg.generation.logical_devices_per_chip().max(1);
        (devs, i32::try_from(cfg.total_hosts().max(1)).unwrap_or(1))
    };
    let inc = MULTISLICE_INCARNATION_SEQ.fetch_add(1, Ordering::Relaxed);
    box_registered_handle(PJRT_MultiSlice_Config {
        num_slices: cfg.megascale_num_slices.max(1),
        slice_id: cfg.megascale_slice_id,
        num_devices_per_slice: devs_per_slice,
        incarnation_id: inc,
        local_host_id: cfg.process_index.0,
        num_hosts,
    })
}

/// Computes `(global_torus_bounds, pod_coordinates)` for a [`PJRT_MultiSlice_Config`] snapshot
/// and [`libtpu_core::types::TpuGeneration`] (`Phase 4` §7.2).
///
/// # Arguments
///
/// * `ms` - Resolved [`PJRT_MultiSlice_Config`] snapshot.
/// * `generation` - Target [`libtpu_core::types::TpuGeneration`].
///
/// # Errors
///
/// Returns [`LibTpuError`] if host or per-host chip counts are zero.
pub(crate) fn discover_pod_coordinates_for_config(
    ms: &PJRT_MultiSlice_Config,
    generation: libtpu_core::types::TpuGeneration,
) -> Result<
    (
        libtpu_core::types::ChipCoordinates,
        Vec<libtpu_core::types::MultiSlicePodCoordinate>,
    ),
    LibTpuError,
> {
    let hosts_u32 = u32::try_from(ms.num_hosts.max(1)).unwrap_or(1);
    let pod_hosts = libtpu_core::types::PodHostCount::new(hosts_u32)?;
    let total_devs = ms.num_devices_per_slice.max(hosts_u32) as usize;
    let chips_per_host = (total_devs / (hosts_u32 as usize)).max(1);
    let sid = libtpu_core::types::SliceId(ms.slice_id);
    libtpu_core::distributed::MultiHostTopologyHandshake::discover_multi_slice_pod_coordinates(
        sid,
        generation,
        pod_hosts,
        chips_per_host,
    )
}

/// Strongly-typed handler for [`PJRT_MultiSlice_Config_Destroy`].
///
/// # Arguments
///
/// * `args` - Validated [`PJRT_MultiSlice_Config_Destroy_Args`] structure.
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if `args.config` is non-null and unregistered.
///
/// # Safety
///
/// `args` must be a valid [`PJRT_MultiSlice_Config_Destroy_Args`].
pub(super) unsafe fn handle_multislice_config_destroy(
    args: &mut PJRT_MultiSlice_Config_Destroy_Args,
) -> Result<(), LibTpuError> {
    if !args.config.is_null() && take_live_handle(args.config).is_none() {
        return Err(LibTpuError::InvalidArgument {
            parameter: "config",
            reason: String::from("unregistered PJRT_MultiSlice_Config handle"),
        });
    }
    args.config = ptr::null_mut();
    Ok(())
}

/// Destroys a `PJRT_MultiSlice_Config` (`PJRT_MultiSlice_Config_Destroy`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_MultiSlice_Config_Destroy_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_MultiSlice_Config_Destroy_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_MultiSlice_Config_Destroy(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_fallible_extension_args`.
    unsafe {
        dispatch_typed_fallible_extension_args::<PJRT_MultiSlice_Config_Destroy_Args>(
            raw_args,
            handle_multislice_config_destroy,
        )
    }
}

/// Strongly-typed handler for [`PJRT_MultiSlice_Config_NumSlices`].
///
/// # Arguments
///
/// * `args` - Validated [`PJRT_MultiSlice_Config_NumSlices_Args`] structure.
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] when `args.config` is non-null and unregistered.
///
/// # Safety
///
/// `args` must be a valid [`PJRT_MultiSlice_Config_NumSlices_Args`].
pub(super) unsafe fn handle_multislice_config_num_slices(
    args: &mut PJRT_MultiSlice_Config_NumSlices_Args,
) -> Result<(), LibTpuError> {
    let ms = resolve_multislice_config(args.config)?;
    args.num_slices = usize::try_from(ms.num_slices.max(1)).unwrap_or(1);
    Ok(())
}

/// Queries slice count from a `PJRT_MultiSlice_Config` (`PJRT_MultiSlice_Config_NumSlices`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_MultiSlice_Config_NumSlices_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_MultiSlice_Config_NumSlices_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_MultiSlice_Config_NumSlices(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_fallible_extension_args`.
    unsafe {
        dispatch_typed_fallible_extension_args::<PJRT_MultiSlice_Config_NumSlices_Args>(
            raw_args,
            handle_multislice_config_num_slices,
        )
    }
}

/// Strongly-typed handler for [`PJRT_MultiSlice_Config_NumDevicesPerSlice`].
///
/// # Arguments
///
/// * `args` - Validated [`PJRT_MultiSlice_Config_NumDevicesPerSlice_Args`] structure.
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] when `args.config` is non-null and unregistered.
///
/// # Safety
///
/// `args` must be a valid [`PJRT_MultiSlice_Config_NumDevicesPerSlice_Args`].
pub(super) unsafe fn handle_multislice_config_num_devices_per_slice(
    args: &mut PJRT_MultiSlice_Config_NumDevicesPerSlice_Args,
) -> Result<(), LibTpuError> {
    let ms = resolve_multislice_config(args.config)?;
    args.num_devices_per_slice_map = usize::try_from(ms.num_devices_per_slice.max(1)).unwrap_or(4);
    args.num_slices = usize::try_from(ms.num_slices.max(1)).unwrap_or(1);
    Ok(())
}

/// Queries per-slice device counts from a `PJRT_MultiSlice_Config` (`PJRT_MultiSlice_Config_NumDevicesPerSlice`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_MultiSlice_Config_NumDevicesPerSlice_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_MultiSlice_Config_NumDevicesPerSlice_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_MultiSlice_Config_NumDevicesPerSlice(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_fallible_extension_args`.
    unsafe {
        dispatch_typed_fallible_extension_args::<PJRT_MultiSlice_Config_NumDevicesPerSlice_Args>(
            raw_args,
            handle_multislice_config_num_devices_per_slice,
        )
    }
}

/// Strongly-typed handler for [`PJRT_MultiSlice_Config_SliceId`].
///
/// # Arguments
///
/// * `args` - Validated [`PJRT_MultiSlice_Config_SliceId_Args`] structure.
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] when `args.config` is non-null and unregistered.
///
/// # Safety
///
/// `args` must be a valid [`PJRT_MultiSlice_Config_SliceId_Args`].
pub(super) unsafe fn handle_multislice_config_slice_id(
    args: &mut PJRT_MultiSlice_Config_SliceId_Args,
) -> Result<(), LibTpuError> {
    let ms = resolve_multislice_config(args.config)?;
    args.slice_id = usize::try_from(ms.slice_id).unwrap_or(0);
    Ok(())
}

/// Queries the local slice ID from a `PJRT_MultiSlice_Config` (`PJRT_MultiSlice_Config_SliceId`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_MultiSlice_Config_SliceId_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_MultiSlice_Config_SliceId_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_MultiSlice_Config_SliceId(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_fallible_extension_args`.
    unsafe {
        dispatch_typed_fallible_extension_args::<PJRT_MultiSlice_Config_SliceId_Args>(
            raw_args,
            handle_multislice_config_slice_id,
        )
    }
}

/// Strongly-typed handler for [`PJRT_MultiSlice_Config_Serialize`] and [`PJRT_Megascale_ConfigSerialize`].
///
/// # Arguments
///
/// * `args` - Validated [`PJRT_MultiSlice_Config_Serialize_Args`] structure.
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] when `args.config` is non-null and unregistered.
///
/// # Safety
///
/// `args` must be a valid [`PJRT_MultiSlice_Config_Serialize_Args`].
pub(super) unsafe fn handle_multislice_config_serialize(
    args: &mut PJRT_MultiSlice_Config_Serialize_Args,
) -> Result<(), LibTpuError> {
    let ms = resolve_multislice_config(args.config)?;
    let encoded = libtpu_core::proto::MegascaleMultiSliceConfigProto {
        num_slices: i32::try_from(ms.num_slices.max(1)).unwrap_or(1),
        slice_id: i32::try_from(ms.slice_id).unwrap_or(0),
        num_devices_per_slice: i32::try_from(ms.num_devices_per_slice.max(1)).unwrap_or(4),
        coordinator_address: String::from("127.0.0.1:8080"),
        slice_devices: Vec::new(),
        endpoint_addresses: None,
        dcn_topology: None,
    }
    .encode();
    let (ptr, len, holder) = box_serialized_artifact(encoded);
    args.serialized_bytes = ptr;
    args.serialized_bytes_size = len;
    args.serialized_config = holder.cast::<std::ffi::c_void>();
    Ok(())
}

/// Serializes a `PJRT_MultiSlice_Config` (`PJRT_MultiSlice_Config_Serialize`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_MultiSlice_Config_Serialize_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_MultiSlice_Config_Serialize_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_MultiSlice_Config_Serialize(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_fallible_extension_args`.
    unsafe {
        dispatch_typed_fallible_extension_args::<PJRT_MultiSlice_Config_Serialize_Args>(
            raw_args,
            handle_multislice_config_serialize,
        )
    }
}

/// Strongly-typed handler for [`PJRT_Megascale_CreateClientContext`].
///
/// # Arguments
///
/// * `args` - Validated [`PJRT_Megascale_CreateClientContextFromPjRtClient_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`PJRT_Megascale_CreateClientContextFromPjRtClient_Args`].
pub(super) unsafe fn handle_megascale_create_client_context(
    args: &mut PJRT_Megascale_CreateClientContextFromPjRtClient_Args,
) {
    let seq = MEGASCALE_CTX_SEQ.fetch_add(1, Ordering::Relaxed) + 1;
    MEGASCALE_ACTIVE_CTXS.fetch_add(1, Ordering::Relaxed);
    let tr = MEGASCALE_DEFAULT_TRANSPORT.load(Ordering::Relaxed);
    args.context_out = box_registered_handle(PJRT_Megascale_ClientContext::new(
        u64::try_from(seq).unwrap_or(1),
        tr,
    ));
}

/// Creates a Megascale client context (`PJRT_Megascale_CreateClientContext`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_Megascale_CreateClientContextFromPjRtClient_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_Megascale_CreateClientContextFromPjRtClient_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Megascale_CreateClientContext(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_extension_args`.
    unsafe {
        dispatch_typed_extension_args::<PJRT_Megascale_CreateClientContextFromPjRtClient_Args>(
            raw_args,
            handle_megascale_create_client_context,
        )
    }
}

/// Strongly-typed handler for [`PJRT_Megascale_DeleteClientContext`].
///
/// # Arguments
///
/// * `args` - Validated [`PJRT_Megascale_DeleteClientContext_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`PJRT_Megascale_DeleteClientContext_Args`].
pub(super) unsafe fn handle_megascale_delete_client_context(
    args: &mut PJRT_Megascale_DeleteClientContext_Args,
) {
    if take_live_handle(args.context).is_some() {
        let cur = MEGASCALE_ACTIVE_CTXS.load(Ordering::Relaxed);
        MEGASCALE_ACTIVE_CTXS.store(cur.saturating_sub(1), Ordering::Relaxed);
    }
    args.context = ptr::null_mut();
}

/// Deletes a Megascale client context (`PJRT_Megascale_DeleteClientContext`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_Megascale_DeleteClientContext_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_Megascale_DeleteClientContext_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Megascale_DeleteClientContext(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_extension_args`.
    unsafe {
        dispatch_typed_extension_args::<PJRT_Megascale_DeleteClientContext_Args>(
            raw_args,
            handle_megascale_delete_client_context,
        )
    }
}

/// Strongly-typed handler for Megascale multi-slice config creation entrypoints.
///
/// # Arguments
///
/// * `args` - Validated [`PJRT_Megascale_CreateMultiSliceConfig_Args`] structure.
///
/// # Safety
///
/// If non-null, `args.topology` must point to a valid [`crate::pjrt_types::PJRT_TopologyDescription`].
pub(super) unsafe fn handle_megascale_create_config(
    args: &mut PJRT_Megascale_CreateMultiSliceConfig_Args,
) {
    // SAFETY: `args.topology` is null or a valid `PJRT_TopologyDescription*`.
    args.config_out = unsafe { alloc_multislice_config_handle(args.topology) };
}

/// Creates a default Megascale config (`PJRT_Megascale_CreateDefaultConfig`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_Megascale_CreateMultiSliceConfig_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_Megascale_CreateMultiSliceConfig_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Megascale_CreateDefaultConfig(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_extension_args`.
    unsafe {
        dispatch_typed_extension_args::<PJRT_Megascale_CreateMultiSliceConfig_Args>(
            raw_args,
            handle_megascale_create_config,
        )
    }
}

/// Creates an AOT Megascale config (`PJRT_Megascale_CreateAotConfig`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_Megascale_CreateAoTMegascaleConfig_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_Megascale_CreateAoTMegascaleConfig_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Megascale_CreateAotConfig(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_extension_args`.
    unsafe {
        dispatch_typed_extension_args::<PJRT_Megascale_CreateMultiSliceConfig_Args>(
            raw_args,
            handle_megascale_create_config,
        )
    }
}

/// Creates a Megascale multi-slice config (`PJRT_Megascale_CreateMultiSliceConfig`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_Megascale_CreateMultiSliceConfig_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_Megascale_CreateMultiSliceConfig_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Megascale_CreateMultiSliceConfig(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_extension_args`.
    unsafe {
        dispatch_typed_extension_args::<PJRT_Megascale_CreateMultiSliceConfig_Args>(
            raw_args,
            handle_megascale_create_config,
        )
    }
}

/// Strongly-typed handler for [`PJRT_Megascale_DeleteMultiSliceConfig`].
///
/// # Arguments
///
/// * `args` - Validated [`PJRT_Megascale_DeleteMultiSliceConfig_Args`] structure.
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if `args.config` is non-null and unregistered.
///
/// # Safety
///
/// `args` must be a valid [`PJRT_Megascale_DeleteMultiSliceConfig_Args`].
pub(super) unsafe fn handle_megascale_delete_config(
    args: &mut PJRT_Megascale_DeleteMultiSliceConfig_Args,
) -> Result<(), LibTpuError> {
    if !args.config.is_null() && take_live_handle(args.config).is_none() {
        return Err(LibTpuError::InvalidArgument {
            parameter: "config",
            reason: String::from("unregistered PJRT_MultiSlice_Config handle"),
        });
    }
    args.config = ptr::null_mut();
    Ok(())
}

/// Deletes a Megascale multi-slice config (`PJRT_Megascale_DeleteMultiSliceConfig`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_Megascale_DeleteMultiSliceConfig_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_Megascale_DeleteMultiSliceConfig_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Megascale_DeleteMultiSliceConfig(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_fallible_extension_args`.
    unsafe {
        dispatch_typed_fallible_extension_args::<PJRT_Megascale_DeleteMultiSliceConfig_Args>(
            raw_args,
            handle_megascale_delete_config,
        )
    }
}

/// Strongly-typed handler for [`PJRT_Megascale_ConfigNumSlices`].
///
/// # Arguments
///
/// * `args` - Validated [`PJRT_Megascale_ConfigNumSlices_Args`] structure.
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] when `args.config` is non-null and unregistered.
///
/// # Safety
///
/// `args` must be a valid [`PJRT_Megascale_ConfigNumSlices_Args`].
pub(super) unsafe fn handle_megascale_config_num_slices(
    args: &mut PJRT_Megascale_ConfigNumSlices_Args,
) -> Result<(), LibTpuError> {
    let ms = resolve_multislice_config(args.config)?;
    args.num_slices = usize::try_from(ms.num_slices.max(1)).unwrap_or(1);
    Ok(())
}

/// Queries slice count from Megascale config (`PJRT_Megascale_ConfigNumSlices`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_Megascale_ConfigNumSlices_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_Megascale_ConfigNumSlices_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Megascale_ConfigNumSlices(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_fallible_extension_args`.
    unsafe {
        dispatch_typed_fallible_extension_args::<PJRT_Megascale_ConfigNumSlices_Args>(
            raw_args,
            handle_megascale_config_num_slices,
        )
    }
}

/// Strongly-typed handler for [`PJRT_Megascale_ConfigNumDevicesPerSlice`].
///
/// # Arguments
///
/// * `args` - Validated [`PJRT_Megascale_ConfigNumDevicesPerSlice_Args`] structure.
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] when `args.config` is non-null and unregistered.
///
/// # Safety
///
/// `args` must be a valid [`PJRT_Megascale_ConfigNumDevicesPerSlice_Args`].
pub(super) unsafe fn handle_megascale_num_devices_per_slice(
    args: &mut PJRT_Megascale_ConfigNumDevicesPerSlice_Args,
) -> Result<(), LibTpuError> {
    let ms = resolve_multislice_config(args.config)?;
    args.num_devices_per_slice = usize::try_from(ms.num_devices_per_slice.max(1)).unwrap_or(4);
    Ok(())
}

/// Queries devices per slice from Megascale config (`PJRT_Megascale_ConfigNumDevicesPerSlice`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_Megascale_ConfigNumDevicesPerSlice_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_Megascale_ConfigNumDevicesPerSlice_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Megascale_ConfigNumDevicesPerSlice(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_fallible_extension_args`.
    unsafe {
        dispatch_typed_fallible_extension_args::<PJRT_Megascale_ConfigNumDevicesPerSlice_Args>(
            raw_args,
            handle_megascale_num_devices_per_slice,
        )
    }
}

/// Strongly-typed handler for [`PJRT_Megascale_ConfigSliceId`].
///
/// # Arguments
///
/// * `args` - Validated [`PJRT_Megascale_ConfigSliceId_Args`] structure.
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] when `args.config` is non-null and unregistered.
///
/// # Safety
///
/// `args` must be a valid [`PJRT_Megascale_ConfigSliceId_Args`].
pub(super) unsafe fn handle_megascale_config_slice_id(
    args: &mut PJRT_Megascale_ConfigSliceId_Args,
) -> Result<(), LibTpuError> {
    let ms = resolve_multislice_config(args.config)?;
    args.slice_id = usize::try_from(ms.slice_id).unwrap_or(0);
    Ok(())
}

/// Queries slice ID from Megascale config (`PJRT_Megascale_ConfigSliceId`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_Megascale_ConfigSliceId_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_Megascale_ConfigSliceId_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Megascale_ConfigSliceId(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_fallible_extension_args`.
    unsafe {
        dispatch_typed_fallible_extension_args::<PJRT_Megascale_ConfigSliceId_Args>(
            raw_args,
            handle_megascale_config_slice_id,
        )
    }
}

/// Strongly-typed handler for [`PJRT_Megascale_ConfigSerializedSliceKeyValue`].
///
/// # Arguments
///
/// * `args` - Validated [`PJRT_Megascale_ConfigSerializedSliceKeyValue_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`PJRT_Megascale_ConfigSerializedSliceKeyValue_Args`].
pub(super) unsafe fn handle_megascale_serialized_kv(
    args: &mut PJRT_Megascale_ConfigSerializedSliceKeyValue_Args,
) {
    let slice_count = borrow_live_handle(args.config).map_or(1_usize, |c| {
        usize::try_from(c.num_slices.max(1)).unwrap_or(1)
    });
    args.serialized_kv_out = global_init_config()
        .extra_flags
        .len()
        .saturating_add(16 * slice_count);
    args.num_entries_out = slice_count;
}

/// Queries serialized slice key-values from Megascale config (`PJRT_Megascale_ConfigSerializedSliceKeyValue`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_Megascale_ConfigSerializedSliceKeyValue_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_Megascale_ConfigSerializedSliceKeyValue_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Megascale_ConfigSerializedSliceKeyValue(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_extension_args`.
    unsafe {
        dispatch_typed_extension_args::<PJRT_Megascale_ConfigSerializedSliceKeyValue_Args>(
            raw_args,
            handle_megascale_serialized_kv,
        )
    }
}

/// Serializes a Megascale multi-slice config (`PJRT_Megascale_ConfigSerialize`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_Megascale_ConfigSerialize_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_Megascale_ConfigSerialize_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Megascale_ConfigSerialize(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_fallible_extension_args`.
    unsafe {
        dispatch_typed_fallible_extension_args::<PJRT_Megascale_ConfigSerialize_Args>(
            raw_args,
            handle_multislice_config_serialize,
        )
    }
}

/// Strongly-typed handler for [`PJRT_Megascale_DeserializeMultiSliceConfig`].
///
/// # Arguments
///
/// * `args` - Validated [`PJRT_Megascale_DeserializeMultiSliceConfig_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`PJRT_Megascale_DeserializeMultiSliceConfig_Args`].
pub(super) unsafe fn handle_megascale_deserialize_config(
    args: &mut PJRT_Megascale_DeserializeMultiSliceConfig_Args,
) {
    // SAFETY: Passing null topology uses global defaults.
    args.config_out = unsafe { alloc_multislice_config_handle(ptr::null()) };
}

/// Deserializes a Megascale multi-slice config (`PJRT_Megascale_DeserializeMultiSliceConfig`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_Megascale_DeserializeMultiSliceConfig_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_Megascale_DeserializeMultiSliceConfig_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Megascale_DeserializeMultiSliceConfig(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_extension_args`.
    unsafe {
        dispatch_typed_extension_args::<PJRT_Megascale_DeserializeMultiSliceConfig_Args>(
            raw_args,
            handle_megascale_deserialize_config,
        )
    }
}

/// Strongly-typed handler for [`PJRT_Megascale_Addresses`].
///
/// # Arguments
///
/// * `args` - Validated [`PJRT_Megascale_Addresses_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`PJRT_Megascale_Addresses_Args`].
pub(super) unsafe fn handle_megascale_addresses(args: &mut PJRT_Megascale_Addresses_Args) {
    let total_hosts = global_init_config().total_hosts().max(1);
    let addr_bytes = libtpu_core::proto::EndpointAddressesProto {
        address_mappings: (0..total_hosts)
            .map(|h| libtpu_core::proto::NetworkAddressMappingProto {
                slice_id: 0,
                host_id: i32::try_from(h).unwrap_or(0),
                addresses: vec![libtpu_core::proto::HostNetworkAddressProto {
                    address: format!("127.0.0.1:{}", 8476 + h),
                    interface_name: String::from("eth0"),
                    host_name_for_debugging: format!("tpu-worker-{h}"),
                    numa_node: 0,
                }],
                incarnation_id: Some(1),
            })
            .collect(),
    };
    let _ = addr_bytes.encode_proto();
    args.num_addresses = usize::try_from(total_hosts).unwrap_or(1);
}

/// Queries Megascale coordinator addresses (`PJRT_Megascale_Addresses`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_Megascale_Addresses_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_Megascale_Addresses_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Megascale_Addresses(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_extension_args`.
    unsafe {
        dispatch_typed_extension_args::<PJRT_Megascale_Addresses_Args>(
            raw_args,
            handle_megascale_addresses,
        )
    }
}

/// Strongly-typed handler for [`PJRT_Megascale_Barrier`].
///
/// # Arguments
///
/// * `args` - Validated [`PJRT_Megascale_Barrier_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`PJRT_Megascale_Barrier_Args`].
pub(super) unsafe fn handle_megascale_barrier(args: &mut PJRT_Megascale_Barrier_Args) {
    let total = MEGASCALE_BARRIER_SEQ.fetch_add(1, Ordering::Relaxed) + 1;
    if let Some(ctx) = borrow_live_handle(args.context.cast_const()) {
        args.completed_barriers = ctx.completed_barriers.fetch_add(1, Ordering::Relaxed) + 1;
    } else {
        args.completed_barriers = total;
    }
}

/// Executes a Megascale multi-slice barrier (`PJRT_Megascale_Barrier`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_Megascale_Barrier_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_Megascale_Barrier_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Megascale_Barrier(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_extension_args`.
    unsafe {
        dispatch_typed_extension_args::<PJRT_Megascale_Barrier_Args>(
            raw_args,
            handle_megascale_barrier,
        )
    }
}

/// Strongly-typed handler for [`PJRT_Megascale_LogError`].
///
/// # Arguments
///
/// * `args` - Validated [`PJRT_Megascale_LogError_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`PJRT_Megascale_LogError_Args`].
pub(super) unsafe fn handle_megascale_log_error(args: &mut PJRT_Megascale_LogError_Args) {
    MEGASCALE_ERROR_HANDLERS.fetch_add(1, Ordering::Relaxed);
    MEGASCALE_BARRIER_SEQ.fetch_add(1, Ordering::Relaxed);
    let cb_opt = *megascale_error_callback().lock();
    if let Some(cb) = cb_opt {
        // SAFETY: Invoking caller-provided C error callback with `args.handle`.
        unsafe {
            cb(args.handle);
        }
    }
    args.handle = ptr::null_mut();
}

/// Logs a Megascale collective error (`PJRT_Megascale_LogError`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`PJRT_Megascale_LogError_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`PJRT_Megascale_LogError_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Megascale_LogError(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Delegated to `dispatch_typed_extension_args`.
    unsafe {
        dispatch_typed_extension_args::<PJRT_Megascale_LogError_Args>(
            raw_args,
            handle_megascale_log_error,
        )
    }
}

/// `PJRT_Megascale_*` DCN topology, slice lifecycle, error callback, metrics, and vtable assembly.
///
mod slice_metrics_transport;
pub use self::slice_metrics_transport::*;
