//! Unit tests for `PJRT_Api` vtable assembly, minor-version negotiation, and `dlopen` proxy.

#![allow(clippy::too_many_lines, unused_imports)]

#[allow(clippy::wildcard_imports)]
use super::*;
use crate::pjrt_helpers::{
    PJRT_CheckMatchingStructSizes, pjrt_serialized_artifact_deleter, pjrt_serialized_noop_deleter,
    pjrt_slot_dispatch_count, to_c_string,
};
use crate::pjrt_types::{
    PJRT_CopyToDeviceStream, PJRT_Error, PJRT_Event, PJRT_ExecuteContext,
    PJRT_Plugin_Initialize_Args, PJRT_TopologyDescription,
};
use crate::tpu_driver_types::LibtpuSdk_Client;
use libtpu_core::driver::LibtpuSdkCoreClient;
use libtpu_core::pjrt::{PjrtCoreCopyToDeviceStream, PjrtCoreEvent};

/// No-op deletion callback used when testing `PJRT_Client_CreateViewOfDeviceBuffer`.
///
/// # Arguments
///
/// * `_ctx` - Opaque device buffer pointer.
/// * `_user_arg` - Opaque user callback argument pointer.
///
/// # Safety
///
/// Safe for any `_ctx` and `_user_arg` pointer values.
pub(super) unsafe extern "C" fn view_del_cb(
    _ctx: *mut std::ffi::c_void,
    _user_arg: *mut std::ffi::c_void,
) {
}

/// Unit tests for null/edge contracts and `PJRT_TPU_LIBRARY_PATH` dynamic proxy loading.
///
mod null_edge_proxy_tests;
/// Unit tests for `PJRT_Api` v0.119 1,144-byte vtable slot dispatch and struct-size checks.
///
mod vtable_layout_slots_tests;
