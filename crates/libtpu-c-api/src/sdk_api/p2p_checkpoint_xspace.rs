//! Safetensors P2P loader, Orbax OCDBT P2P loader, and multi-host `XSpace` merger FFI.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Fixed-layout 64-byte C11/C++20 argument structure for [`libtpu_rs_load_safetensors_sharded_p2p`].
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LibTpuSafetensorsP2pLoadArgs {
    /// Size of this structure in bytes (`64`).
    pub struct_size: usize,
    /// Target [`PJRT_Client`] handle.
    pub client: *mut PJRT_Client,
    /// Null-terminated UTF-8 filesystem path to the `.safetensors` shard.
    pub file_path: *const c_char,
    /// Null-terminated UTF-8 tensor identifier inside the `.safetensors` header.
    pub tensor_name: *const c_char,
    /// Pointer to `num_devices` logical TPU device ordinals (`u32`).
    pub device_ids: *const u32,
    /// Number of target TPU devices (`>= 1`).
    pub num_devices: usize,
    /// Shard placement discriminant (`0 = ReplicatedAllChips`, `1 = RowShardedAxis0`, `2 = ColumnShardedAxis1`).
    pub placement: u8,
    /// When `true`, rejects non-P2P topologies instead of falling back to NUMA hugepage staging.
    pub strict_p2p: bool,
    /// Explicit 6-byte ABI alignment padding (`0`).
    pub reserved_pad: [u8; 6],
    /// Caller-allocated output array of `num_devices` `*mut PJRT_Buffer` slots.
    pub buffers_out: *mut *mut PJRT_Buffer,
}

#[cfg(target_pointer_width = "64")]
const _: () = assert!(std::mem::size_of::<LibTpuSafetensorsP2pLoadArgs>() == 64);

/// Streams a named tensor from a `.safetensors` checkpoint directly into single-device or sharded multi-chip [`PJRT_Buffer`] handles via BAR2 P2P
///
/// (`libtpu_rs_load_safetensors_sharded_p2p`).
///
/// # Arguments
///
/// * `args` - Mutable pointer to a 64-byte [`LibTpuSafetensorsP2pLoadArgs`] descriptor.
///
/// # Safety
///
/// `args` and all pointer fields inside `*args` must be null or valid for their declared counts.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_lines)]
pub unsafe extern "C" fn libtpu_rs_load_safetensors_sharded_p2p(
    args: *mut LibTpuSafetensorsP2pLoadArgs,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: ptr::null_mut(),
        },
        || {
            if args.is_null() {
                return crate::rust_ergonomic_api::c_status_err(&LibTpuError::NullPointer {
                    parameter: "args",
                });
            }
            // SAFETY: `args` was verified non-null above.
            let desc = unsafe { *args };
            if desc.struct_size < std::mem::size_of::<LibTpuSafetensorsP2pLoadArgs>() {
                return crate::rust_ergonomic_api::c_status_err(&LibTpuError::InvalidArgument {
                    parameter: "struct_size",
                    reason: format!(
                        "LibTpuSafetensorsP2pLoadArgs struct_size ({}) < 64",
                        desc.struct_size
                    ),
                });
            }
            if any_null(&[
                desc.client as usize,
                desc.file_path as usize,
                desc.tensor_name as usize,
                desc.device_ids as usize,
                desc.buffers_out as usize,
            ]) || desc.num_devices == 0
            {
                return crate::rust_ergonomic_api::c_status_err(&LibTpuError::NullPointer {
                    parameter: "safetensors_p2p_load_args_fields",
                });
            }
            if desc.placement > 2 {
                return crate::rust_ergonomic_api::c_status_err(&LibTpuError::InvalidArgument {
                    parameter: "placement",
                    reason: format!("Invalid CheckpointShardPlacementSpec {}", desc.placement),
                });
            }
            // SAFETY: `file_path` was checked non-null and points to a NUL-terminated C string.
            let Ok(path_str) = unsafe { CStr::from_ptr(desc.file_path) }.to_str() else {
                return crate::rust_ergonomic_api::c_status_err(&LibTpuError::InvalidArgument {
                    parameter: "file_path",
                    reason: String::from("Safetensors file_path is not valid UTF-8"),
                });
            };
            // SAFETY: `tensor_name` was checked non-null and points to a NUL-terminated C string.
            let Ok(tensor_str) = unsafe { CStr::from_ptr(desc.tensor_name) }.to_str() else {
                return crate::rust_ergonomic_api::c_status_err(&LibTpuError::InvalidArgument {
                    parameter: "tensor_name",
                    reason: String::from("Safetensors tensor_name is not valid UTF-8"),
                });
            };
            // SAFETY: `device_ids` is non-null with `num_devices` elements.
            let raw_devs = unsafe { std::slice::from_raw_parts(desc.device_ids, desc.num_devices) };
            let target_devs: Vec<DeviceId> = raw_devs.iter().copied().map(DeviceId).collect();
            let placement =
                libtpu_core::types::CheckpointShardPlacementSpec::from_raw(desc.placement);
            // SAFETY: `client` was checked non-null.
            let client_ref = unsafe { &*desc.client };
            match client_ref.inner.load_safetensors_sharded_p2p(
                std::path::Path::new(path_str),
                tensor_str,
                &target_devs,
                placement,
                desc.strict_p2p,
            ) {
                Ok(core_bufs) => {
                    let mem_ptr = client_ref
                        .memory_ptrs
                        .first()
                        .copied()
                        .unwrap_or(ptr::null_mut());
                    for (idx, core_buf) in core_bufs.into_iter().enumerate() {
                        let dev_ord = core_buf.device_id.0 as usize;
                        let dev_ptr = client_ref
                            .device_ptrs
                            .get(dev_ord)
                            .copied()
                            .unwrap_or(ptr::null_mut());
                        let handle =
                            Box::into_raw(Box::new(PJRT_Buffer::new(core_buf, dev_ptr, mem_ptr)));
                        // SAFETY: `buffers_out` has capacity for `num_devices` elements.
                        unsafe {
                            *desc.buffers_out.add(idx) = handle;
                        }
                    }
                    crate::rust_ergonomic_api::c_status_ok()
                }
                Err(e) => crate::rust_ergonomic_api::c_status_err(&e),
            }
        },
    )
}

/// Fixed-layout 64-byte C11/C++20 argument structure for [`libtpu_rs_load_orbax_ocdbt_sharded_p2p`]
/// (`LibTpuOrbaxP2pLoadArgs`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LibTpuOrbaxP2pLoadArgs {
    /// Size of this structure in bytes (`64`).
    pub struct_size: usize,
    /// Target [`PJRT_Client`] handle.
    pub client: *mut PJRT_Client,
    /// Null-terminated UTF-8 filesystem path to the `Orbax` `.ocdbt` shard.
    pub manifest_path: *const c_char,
    /// Null-terminated UTF-8 Zarr v3 array key inside the OCDBT manifest.
    pub array_key: *const c_char,
    /// Pointer to `num_devices` logical TPU device ordinals (`u32`).
    pub device_ids: *const u32,
    /// Number of target TPU devices (`>= 1`).
    pub num_devices: usize,
    /// Shard placement discriminant (`0 = ReplicatedAllChips`, `1 = RowShardedAxis0`, `2 = ColumnShardedAxis1`).
    pub placement: u8,
    /// Reject non-P2P topologies when `true`.
    pub strict_p2p: bool,
    /// Explicit 6-byte ABI alignment padding (`0`).
    pub reserved_pad: [u8; 6],
    /// Caller-allocated output array of `num_devices` `*mut PJRT_Buffer` slots.
    pub buffers_out: *mut *mut PJRT_Buffer,
}

#[cfg(target_pointer_width = "64")]
const _: () = assert!(std::mem::size_of::<LibTpuOrbaxP2pLoadArgs>() == 64);

/// Streams an `Orbax` (`OCDBT` B-tree + Zarr v3) tensor directly into single-device or sharded multi-chip [`PJRT_Buffer`] handles via BAR2 P2P
///
/// (`libtpu_rs_load_orbax_ocdbt_sharded_p2p`).
///
/// # Arguments
///
/// * `args` - Mutable pointer to a 64-byte [`LibTpuOrbaxP2pLoadArgs`] descriptor.
///
/// # Safety
///
/// `args` and all pointer fields inside `*args` must be null or valid for their declared counts.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_lines)]
pub unsafe extern "C" fn libtpu_rs_load_orbax_ocdbt_sharded_p2p(
    args: *mut LibTpuOrbaxP2pLoadArgs,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: ptr::null_mut(),
        },
        || {
            if args.is_null() {
                return crate::rust_ergonomic_api::c_status_err(&LibTpuError::NullPointer {
                    parameter: "args",
                });
            }
            // SAFETY: `args` was verified non-null above.
            let desc = unsafe { *args };
            if desc.struct_size < std::mem::size_of::<LibTpuOrbaxP2pLoadArgs>() {
                return crate::rust_ergonomic_api::c_status_err(&LibTpuError::InvalidArgument {
                    parameter: "struct_size",
                    reason: format!(
                        "LibTpuOrbaxP2pLoadArgs struct_size ({}) < 64",
                        desc.struct_size
                    ),
                });
            }
            if any_null(&[
                desc.client as usize,
                desc.manifest_path as usize,
                desc.array_key as usize,
                desc.device_ids as usize,
                desc.buffers_out as usize,
            ]) || desc.num_devices == 0
            {
                return crate::rust_ergonomic_api::c_status_err(&LibTpuError::NullPointer {
                    parameter: "orbax_p2p_load_args_fields",
                });
            }
            if desc.placement > 2 {
                return crate::rust_ergonomic_api::c_status_err(&LibTpuError::InvalidArgument {
                    parameter: "placement",
                    reason: format!("Invalid CheckpointShardPlacementSpec {}", desc.placement),
                });
            }
            // SAFETY: `manifest_path` was checked non-null and points to a NUL-terminated C string.
            let Ok(path_str) = unsafe { CStr::from_ptr(desc.manifest_path) }.to_str() else {
                return crate::rust_ergonomic_api::c_status_err(&LibTpuError::InvalidArgument {
                    parameter: "manifest_path",
                    reason: String::from("Orbax manifest_path is not valid UTF-8"),
                });
            };
            // SAFETY: `array_key` was checked non-null and points to a NUL-terminated C string.
            let Ok(array_str) = unsafe { CStr::from_ptr(desc.array_key) }.to_str() else {
                return crate::rust_ergonomic_api::c_status_err(&LibTpuError::InvalidArgument {
                    parameter: "array_key",
                    reason: String::from("Orbax array_key is not valid UTF-8"),
                });
            };
            // SAFETY: `device_ids` is non-null with `num_devices` elements.
            let raw_devs = unsafe { std::slice::from_raw_parts(desc.device_ids, desc.num_devices) };
            let target_devs: Vec<DeviceId> = raw_devs.iter().copied().map(DeviceId).collect();
            let placement =
                libtpu_core::types::CheckpointShardPlacementSpec::from_raw(desc.placement);
            // SAFETY: `client` was checked non-null.
            let client_ref = unsafe { &*desc.client };
            match client_ref.inner.load_orbax_ocdbt_sharded_p2p(
                std::path::Path::new(path_str),
                array_str,
                &target_devs,
                placement,
                desc.strict_p2p,
            ) {
                Ok(core_bufs) => {
                    let mem_ptr = client_ref
                        .memory_ptrs
                        .first()
                        .copied()
                        .unwrap_or(ptr::null_mut());
                    for (idx, core_buf) in core_bufs.into_iter().enumerate() {
                        let dev_ord = core_buf.device_id.0 as usize;
                        let dev_ptr = client_ref
                            .device_ptrs
                            .get(dev_ord)
                            .copied()
                            .unwrap_or(ptr::null_mut());
                        let handle =
                            Box::into_raw(Box::new(PJRT_Buffer::new(core_buf, dev_ptr, mem_ptr)));
                        // SAFETY: `buffers_out` has capacity for `num_devices` elements.
                        unsafe {
                            *desc.buffers_out.add(idx) = handle;
                        }
                    }
                    crate::rust_ergonomic_api::c_status_ok()
                }
                Err(e) => crate::rust_ergonomic_api::c_status_err(&e),
            }
        },
    )
}

/// Fixed-layout 80-byte C11/C++20 argument structure for [`libtpu_rs_merge_multihost_xspace_pb`]
/// (`LibTpuMultiHostXSpaceMergeArgs`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LibTpuMultiHostXSpaceMergeArgs {
    /// Size of this structure in bytes (`80`).
    pub struct_size: usize,
    /// Multi-host pod slice identifier.
    pub pod_slice_id: u32,
    /// Number of participating pod hosts (`>= 1`).
    pub num_hosts: u32,
    /// Maximum tolerated inter-host PTP/OCS clock skew in nanoseconds.
    pub skew_budget_ns: u64,
    /// Array of `num_hosts` host ordinals (`u32`).
    pub host_ids: *const u32,
    /// Array of `num_hosts` signed IEEE-1588 PTP host offsets (`i64` nanoseconds).
    pub ptp_offsets_ns: *const i64,
    /// Array of `num_hosts` pointers to serialized `XSpace` protobuf blobs.
    pub xspace_ptrs: *const *const u8,
    /// Array of `num_hosts` byte lengths for each `xspace_ptrs[i]` blob.
    pub xspace_lens: *const usize,
    /// Optional caller output buffer (`null` queries required `*out_len`).
    pub out_bytes: *mut u8,
    /// Byte capacity of `out_bytes`.
    pub max_out_len: usize,
    /// Output pointer receiving the merged `XSpace` byte length.
    pub out_len: *mut usize,
}

#[cfg(target_pointer_width = "64")]
const _: () = assert!(std::mem::size_of::<LibTpuMultiHostXSpaceMergeArgs>() == 80);

/// Merges `num_hosts` per-host `tensorflow.profiler.XSpace` protobufs onto a unified PTP/OCS-aligned pod timeline with cross-host optical ICI flow events
///
/// (`libtpu_rs_merge_multihost_xspace_pb`).
///
/// # Arguments
///
/// * `args` - Mutable pointer to an 80-byte [`LibTpuMultiHostXSpaceMergeArgs`] descriptor.
///
/// # Safety
///
/// `args` and all pointer fields inside `*args` must be null or valid for their declared counts.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_lines)]
pub unsafe extern "C" fn libtpu_rs_merge_multihost_xspace_pb(
    args: *mut LibTpuMultiHostXSpaceMergeArgs,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: ptr::null_mut(),
        },
        || {
            use libtpu_core::proto::MultiHostXSpaceMergerPort as _;
            if args.is_null() {
                return crate::rust_ergonomic_api::c_status_err(&LibTpuError::NullPointer {
                    parameter: "args",
                });
            }
            // SAFETY: `args` was verified non-null above.
            let desc = unsafe { *args };
            if desc.struct_size < std::mem::size_of::<LibTpuMultiHostXSpaceMergeArgs>() {
                return crate::rust_ergonomic_api::c_status_err(&LibTpuError::InvalidArgument {
                    parameter: "struct_size",
                    reason: format!(
                        "LibTpuMultiHostXSpaceMergeArgs struct_size ({}) < 80",
                        desc.struct_size
                    ),
                });
            }
            let nh = desc.num_hosts as usize;
            if nh == 0
                || any_null(&[
                    desc.host_ids as usize,
                    desc.ptp_offsets_ns as usize,
                    desc.xspace_ptrs as usize,
                    desc.xspace_lens as usize,
                    desc.out_len as usize,
                ])
            {
                return crate::rust_ergonomic_api::c_status_err(&LibTpuError::NullPointer {
                    parameter: "multihost_xspace_merge_args_fields",
                });
            }
            // SAFETY: All 4 arrays were checked non-null with `nh` elements.
            let (raw_hosts, ptp_offsets, blob_ptrs, blob_lens) = unsafe {
                (
                    std::slice::from_raw_parts(desc.host_ids, nh),
                    std::slice::from_raw_parts(desc.ptp_offsets_ns, nh),
                    std::slice::from_raw_parts(desc.xspace_ptrs, nh),
                    std::slice::from_raw_parts(desc.xspace_lens, nh),
                )
            };
            let mut inputs = Vec::with_capacity(nh);
            for (((&hid, &ptp), &pb_ptr), &pb_len) in raw_hosts
                .iter()
                .zip(ptp_offsets.iter())
                .zip(blob_ptrs.iter())
                .zip(blob_lens.iter())
            {
                let pb_slice: &[u8] = if pb_len == 0 {
                    &[]
                } else if pb_ptr.is_null() {
                    return crate::rust_ergonomic_api::c_status_err(&LibTpuError::NullPointer {
                        parameter: "xspace_ptrs[i]",
                    });
                } else {
                    // SAFETY: `pb_ptr` is non-null with `pb_len > 0` bytes.
                    unsafe { std::slice::from_raw_parts(pb_ptr, pb_len) }
                };
                inputs.push(libtpu_core::proto::MultiHostXSpaceInput {
                    host_rank: libtpu_core::types::PodSliceHostRank(hid),
                    ptp_offset_ns: libtpu_core::types::PtpClockOffsetNs(ptp),
                    xspace_pb: pb_slice,
                });
            }
            let merger = libtpu_core::proto::DefaultMultiHostXSpaceMerger;
            match merger.merge_multihost_xspaces_pb(
                desc.pod_slice_id,
                libtpu_core::types::PtpMaxSkewBudgetNs(desc.skew_budget_ns),
                libtpu_core::types::XSpaceClockAlignmentAnchorNs(0),
                &inputs,
            ) {
                Ok(encoded) => {
                    // SAFETY: `desc.out_len` was verified non-null above.
                    unsafe {
                        *desc.out_len = encoded.len();
                    }
                    if !desc.out_bytes.is_null() {
                        if desc.max_out_len < encoded.len() {
                            return crate::rust_ergonomic_api::c_status_err(
                                &LibTpuError::InvalidArgument {
                                    parameter: "max_out_len",
                                    reason: format!(
                                        "max_out_len ({}) < merged XSpace length ({})",
                                        desc.max_out_len,
                                        encoded.len()
                                    ),
                                },
                            );
                        }
                        // SAFETY: `desc.out_bytes` is non-null with capacity `>= encoded.len()`.
                        unsafe {
                            ptr::copy_nonoverlapping(
                                encoded.as_ptr(),
                                desc.out_bytes,
                                encoded.len(),
                            );
                        }
                    }
                    crate::rust_ergonomic_api::c_status_ok()
                }
                Err(e) => crate::rust_ergonomic_api::c_status_err(&e),
            }
        },
    )
}

/// Merges `num_hosts` (`2`–`64+` multi-rack pod hosts) `XSpace` protobufs (`libtpu_rs_merge_multihost_xspace`, `Phase 5` §8.3).
///
/// Correlates `/dev/ptp*` PHC (`CLOCK_TAI`) + `OcsGlobalSyncEpoch` (`<= 50 ns` skew budget) across
/// `/device:TPU:0..N`, `/sparsecore:SC:0..3`, `/ici:Router`, and `/ocs:CircuitSwitch` planes.
///
/// # Arguments
///
/// * `args` - Mutable pointer to an 80-byte [`LibTpuMultiHostXSpaceMergeArgs`] descriptor.
///
/// # Safety
///
/// `args` and all pointer fields inside `*args` must be null or valid for their declared counts.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_lines)]
pub unsafe extern "C" fn libtpu_rs_merge_multihost_xspace(
    args: *mut LibTpuMultiHostXSpaceMergeArgs,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: ptr::null_mut(),
        },
        || {
            use libtpu_core::proto::MultiHostXSpaceMergerPort as _;
            if args.is_null() {
                return crate::rust_ergonomic_api::c_status_err(&LibTpuError::NullPointer {
                    parameter: "args",
                });
            }
            // SAFETY: `args` was verified non-null above.
            let desc = unsafe { *args };
            if desc.struct_size < std::mem::size_of::<LibTpuMultiHostXSpaceMergeArgs>() {
                return crate::rust_ergonomic_api::c_status_err(&LibTpuError::InvalidArgument {
                    parameter: "struct_size",
                    reason: format!(
                        "LibTpuMultiHostXSpaceMergeArgs struct_size ({}) < 80",
                        desc.struct_size
                    ),
                });
            }
            let nh = desc.num_hosts as usize;
            if nh == 0
                || any_null(&[
                    desc.host_ids as usize,
                    desc.ptp_offsets_ns as usize,
                    desc.xspace_ptrs as usize,
                    desc.xspace_lens as usize,
                    desc.out_len as usize,
                ])
            {
                return crate::rust_ergonomic_api::c_status_err(&LibTpuError::NullPointer {
                    parameter: "multihost_xspace_merge_args_fields",
                });
            }
            // SAFETY: All 4 arrays were checked non-null with `nh` elements.
            let (raw_hosts, ptp_offsets, blob_ptrs, blob_lens) = unsafe {
                (
                    std::slice::from_raw_parts(desc.host_ids, nh),
                    std::slice::from_raw_parts(desc.ptp_offsets_ns, nh),
                    std::slice::from_raw_parts(desc.xspace_ptrs, nh),
                    std::slice::from_raw_parts(desc.xspace_lens, nh),
                )
            };
            let mut inputs = Vec::with_capacity(nh);
            for (((&hid, &ptp), &pb_ptr), &pb_len) in raw_hosts
                .iter()
                .zip(ptp_offsets.iter())
                .zip(blob_ptrs.iter())
                .zip(blob_lens.iter())
            {
                let pb_slice: &[u8] = if pb_len == 0 {
                    &[]
                } else if pb_ptr.is_null() {
                    return crate::rust_ergonomic_api::c_status_err(&LibTpuError::NullPointer {
                        parameter: "xspace_ptrs[i]",
                    });
                } else {
                    // SAFETY: `pb_ptr` is non-null with `pb_len > 0` bytes.
                    unsafe { std::slice::from_raw_parts(pb_ptr, pb_len) }
                };
                inputs.push(libtpu_core::proto::MultiRackHostXSpaceInput {
                    rack_coord: libtpu_core::types::OcsRackCoordinate {
                        rack_x: u16::try_from(hid / 16).unwrap_or(0),
                        rack_y: u16::try_from((hid / 4) & 3).unwrap_or(0),
                        rack_z: 0,
                    },
                    host_rank: libtpu_core::types::PodSliceHostRank(hid),
                    ptp_tai_offset_ns: libtpu_core::types::PtpClockOffsetNs(ptp),
                    ocs_sync_epoch: libtpu_core::types::OcsGlobalSyncEpoch(1),
                    xspace_pb: pb_slice,
                });
            }
            let merger = libtpu_core::proto::DefaultMultiHostXSpaceMerger;
            match merger.merge_multirack_ptp_ocs_xspaces_pb(
                desc.pod_slice_id,
                libtpu_core::types::PtpMaxSkewBudgetNs(desc.skew_budget_ns),
                libtpu_core::types::XSpaceClockAlignmentAnchorNs(0),
                &inputs,
            ) {
                Ok(encoded) => {
                    // SAFETY: `desc.out_len` was verified non-null above.
                    unsafe {
                        *desc.out_len = encoded.len();
                    }
                    if !desc.out_bytes.is_null() {
                        if desc.max_out_len < encoded.len() {
                            return crate::rust_ergonomic_api::c_status_err(
                                &LibTpuError::InvalidArgument {
                                    parameter: "max_out_len",
                                    reason: format!(
                                        "max_out_len ({}) < merged multi-rack XSpace length ({})",
                                        desc.max_out_len,
                                        encoded.len()
                                    ),
                                },
                            );
                        }
                        // SAFETY: `desc.out_bytes` is non-null with capacity `>= encoded.len()`.
                        unsafe {
                            ptr::copy_nonoverlapping(
                                encoded.as_ptr(),
                                desc.out_bytes,
                                encoded.len(),
                            );
                        }
                    }
                    crate::rust_ergonomic_api::c_status_ok()
                }
                Err(e) => crate::rust_ergonomic_api::c_status_err(&e),
            }
        },
    )
}
