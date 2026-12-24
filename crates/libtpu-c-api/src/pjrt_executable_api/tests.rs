//! Unit tests for `PJRT_Executable_*`, `PJRT_LoadedExecutable_*`, and `PJRT_Compile`.

#![allow(clippy::too_many_lines, unused_imports)]

#[allow(clippy::wildcard_imports)]
use super::*;
use crate::pjrt_buffer_api::{
    PJRT_Buffer_Delete, PJRT_Buffer_Destroy, PJRT_Buffer_IsDeleted, PJRT_Buffer_ToHostBuffer,
};
use crate::pjrt_client_api::{
    PJRT_Client_BufferFromHostBuffer, PJRT_Client_Compile, PJRT_Client_Create, PJRT_Client_Destroy,
    PJRT_Client_LookupDevice,
};
use crate::pjrt_types::{
    PJRT_Buffer_Delete_Args, PJRT_Buffer_Destroy_Args, PJRT_Buffer_IsDeleted_Args,
    PJRT_Buffer_ToHostBuffer_Args, PJRT_Client_BufferFromHostBuffer_Args, PJRT_Client_Compile_Args,
    PJRT_Client_Create_Args, PJRT_Client_Destroy_Args, PJRT_Client_LookupDevice_Args,
    PJRT_LoadedExecutable_Destroy_Args, PJRT_Program,
};
use crate::rust_ergonomic_api::libtpu_rs_executable_destroy;

/// Unit tests for host send/recv callbacks, SPMD execution, and zero-copy buffer donations.
///
mod execute_callback_donation_tests;
/// Unit tests for `PJRT_Executable_*` queries, serialization, and `PJRT_LoadedExecutable_*`.
///
mod metadata_serialize_tests;
