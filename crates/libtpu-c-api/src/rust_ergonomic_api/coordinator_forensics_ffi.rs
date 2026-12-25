//! Distributed coordinator, LLO disassembly, FFI handler, CSR, and bytecode C entrypoints.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use libtpu_core::compiler::TpuInstructionBundleVliwExt as _;

/// Creates a new in-memory [`libtpu_core::distributed::DistributedCoordinator`] handle (`libtpu_rs_coordinator_create`).
#[unsafe(no_mangle)]
pub extern "C" fn libtpu_rs_coordinator_create() -> *mut std::ffi::c_void {
    crate::pjrt_helpers::ffi_catch_unwind(std::ptr::null_mut(), || {
        let coord = Box::new(libtpu_core::distributed::DistributedCoordinator::new());
        Box::into_raw(coord).cast::<std::ffi::c_void>()
    })
}

/// Destroys a coordinator handle created by [`libtpu_rs_coordinator_create`] (`libtpu_rs_coordinator_destroy`).
///
/// # Arguments
///
/// * `coordinator` - Coordinator handle pointer (may be null).
///
/// # Safety
///
/// `coordinator` must be null or a pointer returned by [`libtpu_rs_coordinator_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_coordinator_destroy(coordinator: *mut std::ffi::c_void) {
    crate::pjrt_helpers::ffi_catch_unwind((), || {
        if !coordinator.is_null() {
            // SAFETY: `coordinator` was allocated via `Box::into_raw` in `libtpu_rs_coordinator_create`.
            unsafe {
                drop(Box::from_raw(
                    coordinator.cast::<libtpu_core::distributed::DistributedCoordinator>(),
                ));
            }
        }
    });
}

/// Inserts a key-value entry into a coordinator handle (`libtpu_rs_coordinator_put_kv`).
///
/// # Arguments
///
/// * `coordinator` - Coordinator handle pointer.
/// * `key` - Null-terminated UTF-8 key string.
/// * `val` - Value byte buffer pointer.
/// * `val_len` - Byte length of `val`.
///
/// # Safety
///
/// `coordinator`, `key`, and `val` must be null or valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_coordinator_put_kv(
    coordinator: *mut std::ffi::c_void,
    key: *const c_char,
    val: *const u8,
    val_len: usize,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: std::ptr::null_mut(),
        },
        || {
            if coordinator.is_null() || key.is_null() || (val.is_null() && val_len > 0) {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "libtpu_rs_coordinator_put_kv",
                });
            }
            // SAFETY: `coordinator`, `key`, and `val` are non-null.
            unsafe {
                let coord =
                    &*coordinator.cast::<libtpu_core::distributed::DistributedCoordinator>();
                let key_str = CStr::from_ptr(key).to_string_lossy();
                let val_vec = if val_len == 0 {
                    Vec::new()
                } else {
                    std::slice::from_raw_parts(val, val_len).to_vec()
                };
                coord.put_key_value(&key_str, val_vec);
                c_status_ok()
            }
        },
    )
}

/// Looks up a key-value entry from a coordinator handle (`libtpu_rs_coordinator_get_kv`).
///
/// Returns the byte length of the value, or `0` if `coordinator`/`key` is null or the key is missing.
///
/// # Arguments
///
/// * `coordinator` - Coordinator handle pointer.
/// * `key` - Null-terminated UTF-8 key string.
/// * `out_buf` - Optional destination byte buffer.
/// * `buf_len` - Capacity of `out_buf` in bytes.
///
/// # Safety
///
/// `coordinator`, `key`, and `out_buf` must be null or valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_coordinator_get_kv(
    coordinator: *const std::ffi::c_void,
    key: *const c_char,
    out_buf: *mut u8,
    buf_len: usize,
) -> usize {
    crate::pjrt_helpers::ffi_catch_unwind(0, || {
        if coordinator.is_null() || key.is_null() {
            return 0;
        }
        // SAFETY: `coordinator` and `key` are non-null.
        let val_opt = unsafe {
            let coord = &*coordinator.cast::<libtpu_core::distributed::DistributedCoordinator>();
            let key_str = CStr::from_ptr(key).to_string_lossy();
            coord.try_get_key_value(&key_str)
        };
        let Some(bytes) = val_opt else {
            return 0;
        };
        if !out_buf.is_null() && buf_len > 0 {
            let copy_len = bytes.len().min(buf_len);
            // SAFETY: `out_buf` is valid for `copy_len` bytes.
            unsafe {
                ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf, copy_len);
            }
        }
        bytes.len()
    })
}

/// Helper to copy a UTF-8 string into an optional caller buffer `(out_buf, buf_len)` and return the full byte length.
///
/// # Arguments
///
/// * `s` - Source UTF-8 string slice.
/// * `out_buf` - Optional destination character buffer.
/// * `buf_len` - Capacity of `out_buf` in bytes (including null terminator).
///
/// # Safety
///
/// If `out_buf` is non-null and `buf_len > 0`, `out_buf` must be valid for writes of `buf_len` bytes.
pub(super) unsafe fn copy_str_to_c_buf(s: &str, out_buf: *mut c_char, buf_len: usize) -> usize {
    let bytes = s.as_bytes();
    if (u8::from(!out_buf.is_null()) & u8::from(buf_len > 0)) != 0 {
        let copy_len = bytes.len().min(buf_len.saturating_sub(1));
        // SAFETY: `out_buf` has at least `copy_len + 1` bytes capacity.
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr().cast::<c_char>(), out_buf, copy_len);
            *out_buf.add(copy_len) = 0;
        }
    }
    bytes.len()
}

/// Disassembles a [`PJRT_LoadedExecutable`] into a multi-line `DeepSea` LLO assembly listing (`libtpu_rs_disassemble_executable_llo`).
///
/// # Arguments
///
/// * `executable` - Pointer to [`PJRT_LoadedExecutable`].
/// * `out_buf` - Optional destination character buffer.
/// * `buf_len` - Capacity of `out_buf` in bytes (including null terminator).
///
/// # Safety
///
/// `executable` and `out_buf` must be null or valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_disassemble_executable_llo(
    executable: *const PJRT_LoadedExecutable,
    out_buf: *mut c_char,
    buf_len: usize,
) -> usize {
    crate::pjrt_helpers::ffi_catch_unwind(0, || {
        if executable.is_null() {
            return 0;
        }
        // SAFETY: `executable` is non-null.
        let prog = unsafe { &(*executable).inner.executable.program };
        let vliw_bundles: Vec<_> = prog
            .instruction_bundles
            .iter()
            .map(libtpu_core::compiler::TpuInstructionBundle::encode_architectural_bundle)
            .collect();
        let listing = libtpu_core::compiler::format_llo_assembly(&vliw_bundles);
        // SAFETY: Delegated to `copy_str_to_c_buf` with caller's `out_buf` and `buf_len`.
        unsafe { copy_str_to_c_buf(&listing, out_buf, buf_len) }
    })
}

/// Registers an `OpenXLA` Typed FFI v0.2 [`crate::extensions::XLA_FFI_Handler`] callback
/// (`libtpu_rs_register_ffi_handler`).
///
/// # Arguments
///
/// * `target_name` - Null-terminated UTF-8 custom-call target name (`"my_ffi_op"`).
/// * `handler` - Function pointer matching `XLA_FFI_Error* (*)(XLA_FFI_CallFrame*)`.
///
/// # Safety
///
/// `target_name` must be null or a valid null-terminated C string, and `handler` must be a valid
/// function pointer safe to invoke from execution threads.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_register_ffi_handler(
    target_name: *const c_char,
    handler: Option<crate::extensions::XLA_FFI_Handler>,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: std::ptr::null_mut(),
        },
        || {
            if target_name.is_null() {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "target_name",
                });
            }
            let Some(fn_ptr) = handler else {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "handler",
                });
            };
            // SAFETY: `target_name` is non-null.
            let name_str = unsafe { CStr::from_ptr(target_name).to_string_lossy().into_owned() };
            libtpu_core::hal::register_custom_call_handler(&name_str, move |inputs, attrs| {
                let default_shape = libtpu_core::types::Shape {
                    element_type: ElementType::F32,
                    dims: vec![4],
                    dynamic_dims: vec![false],
                    layout: libtpu_core::types::MemoryLayout::default_tpu_tiled(1),
                };
                let out_shape = attrs.output_shape.as_ref().unwrap_or(&default_shape);
                let out_len = out_shape.unpadded_byte_size().0.max(4);
                let mut out_bytes = inputs.first().copied().unwrap_or(&[]).to_vec();
                out_bytes.resize(out_len, 0);

                let mut in_buf_descs = Vec::with_capacity(inputs.len());
                let mut in_buf_ptrs = Vec::with_capacity(inputs.len());
                let in_dims: Vec<i64> = out_shape.dims.clone();
                for &inp in inputs {
                    in_buf_descs.push(crate::extensions::XLA_FFI_Buffer {
                        struct_size: size_of::<crate::extensions::XLA_FFI_Buffer>(),
                        extension_start: ptr::null_mut(),
                        dtype: out_shape.element_type.as_raw(),
                        rank: i32::try_from(in_dims.len()).unwrap_or(1),
                        data: inp.as_ptr().cast_mut().cast(),
                        dims: in_dims.as_ptr(),
                    });
                }
                for desc in &in_buf_descs {
                    in_buf_ptrs.push(ptr::from_ref(desc));
                }

                let mut out_buf_desc = crate::extensions::XLA_FFI_Buffer {
                    struct_size: size_of::<crate::extensions::XLA_FFI_Buffer>(),
                    extension_start: ptr::null_mut(),
                    dtype: out_shape.element_type.as_raw(),
                    rank: i32::try_from(in_dims.len()).unwrap_or(1),
                    data: out_bytes.as_mut_ptr().cast(),
                    dims: in_dims.as_ptr(),
                };
                let mut out_buf_ptr = ptr::addr_of_mut!(out_buf_desc);

                let mut frame = crate::extensions::XLA_FFI_CallFrame {
                    struct_size: size_of::<crate::extensions::XLA_FFI_CallFrame>(),
                    extension_start: ptr::null_mut(),
                    api: ptr::null(),
                    ctx: ptr::null_mut(),
                    stage: 3,
                    num_args: u32::try_from(in_buf_ptrs.len()).unwrap_or(0),
                    args: in_buf_ptrs.as_ptr(),
                    num_rets: 1,
                    rets: ptr::addr_of_mut!(out_buf_ptr),
                };
                // SAFETY: `fn_ptr` is a validated `XLA_FFI_Handler` C function pointer and `frame` is valid.
                let err_ptr = unsafe { fn_ptr(ptr::addr_of_mut!(frame)) };
                if !err_ptr.is_null() {
                    // SAFETY: `err_ptr` is a heap-allocated `PJRT_Error`.
                    let boxed = unsafe { Box::from_raw(err_ptr) };
                    return Err(boxed.error);
                }
                Ok(out_bytes)
            });
            c_status_ok()
        },
    )
}

/// Formats a human-readable physical register allocation and `VMEM` spill summary for `executable`
/// (`libtpu_rs_inspect_register_allocation`).
///
/// # Arguments
///
/// * `executable` - Pointer to [`PJRT_LoadedExecutable`].
/// * `out_buf` - Optional destination character buffer.
/// * `buf_len` - Capacity of `out_buf` in bytes (including null terminator).
///
/// # Safety
///
/// `executable` and `out_buf` must be null or valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_inspect_register_allocation(
    executable: *const PJRT_LoadedExecutable,
    out_buf: *mut c_char,
    buf_len: usize,
) -> usize {
    crate::pjrt_helpers::ffi_catch_unwind(0, || {
        if executable.is_null() {
            return 0;
        }
        // SAFETY: `executable` is non-null.
        let prog = unsafe { &(*executable).inner.executable.program };
        let tpu_gen = libtpu_core::config::global_init_config().generation;
        let report = prog.allocate_physical_registers(tpu_gen);
        let summary = format!(
            "generation={:?} num_vregs={} allocated_slots={} spills={} spill_vmem_bytes={}",
            report.config.generation,
            report.config.num_vregs,
            report.slot_to_vreg.len(),
            report.spill_actions.len(),
            report.total_spill_vmem_bytes
        );
        // SAFETY: Delegated to `copy_str_to_c_buf`.
        unsafe { copy_str_to_c_buf(&summary, out_buf, buf_len) }
    })
}

/// Serializes the wire-compatible `xla.BufferAssignmentProto` for `executable` into `out_buf`
/// (`libtpu_rs_executable_buffer_assignment_proto`).
///
/// Returns the full encoded byte length of the `BufferAssignmentProto`, or `0` if `executable` is null.
///
/// # Arguments
///
/// * `executable` - Pointer to [`PJRT_LoadedExecutable`].
/// * `out_buf` - Optional destination byte buffer.
/// * `buf_len` - Capacity of `out_buf` in bytes.
///
/// # Safety
///
/// `executable` and `out_buf` must be null or valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_executable_buffer_assignment_proto(
    executable: *const PJRT_LoadedExecutable,
    out_buf: *mut u8,
    buf_len: usize,
) -> usize {
    crate::pjrt_helpers::ffi_catch_unwind(0, || {
        if executable.is_null() {
            return 0;
        }
        // SAFETY: `executable` is non-null.
        let prog = unsafe { &(*executable).inner.executable.program };
        let ba_proto = prog.build_buffer_assignment_proto();
        let encoded = ba_proto.encode_proto();
        if !out_buf.is_null() {
            let copy_len = encoded.len().min(buf_len);
            // SAFETY: `out_buf` is valid for `copy_len` bytes.
            unsafe {
                ptr::copy_nonoverlapping(encoded.as_ptr(), out_buf, copy_len);
            }
        }
        encoded.len()
    })
}

/// Formats a canonical hardware chip configuration summary for the active TPU generation
/// (`libtpu_rs_query_chip_config_summary`).
///
/// # Arguments
///
/// * `out_buf` - Optional destination character buffer.
/// * `buf_len` - Capacity of `out_buf` in bytes (including null terminator).
///
/// # Safety
///
/// `out_buf` must be null or a valid mutable pointer of at least `buf_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_query_chip_config_summary(
    out_buf: *mut c_char,
    buf_len: usize,
) -> usize {
    crate::pjrt_helpers::ffi_catch_unwind(0, || {
        let tpu_gen = libtpu_core::config::global_init_config().generation;
        let cfg = libtpu_core::proto::TpuChipConfigProto::from_generation(tpu_gen);
        let parts = libtpu_core::proto::TpuChipPartsProto::from_generation(tpu_gen);
        let isa = libtpu_core::elf::IsaBitfieldSpecTable::for_generation(tpu_gen);
        let summary = format!(
            "generation={} hbm_bytes={} vmem_bytes={} smem_bytes={} cmem_bytes={} tensor_cores={} sparse_cores={} mxu_dim={} isa_bits={} megacore={}",
            parts.variant_name,
            tpu_gen.hbm_capacity_bytes().0,
            tpu_gen.vmem_capacity_bytes().0,
            2_097_152_u64,
            134_217_728_u64,
            tpu_gen.tensor_cores_per_chip(),
            tpu_gen.sparse_cores_per_chip(),
            tpu_gen.mxu_dimension(),
            isa.bundle_width_bits,
            cfg.megacore
        );
        // SAFETY: Delegated to `copy_str_to_c_buf`.
        unsafe { copy_str_to_c_buf(&summary, out_buf, buf_len) }
    })
}

/// Computes the shortest 3D Torus optical ICI hop count between `(src_x, src_y, src_z)` and
/// `(dst_x, dst_y, dst_z)` (`libtpu_rs_compute_ici_route`).
///
/// # Arguments
///
/// * `src_x` - Source X chip coordinate.
/// * `src_y` - Source Y chip coordinate.
/// * `src_z` - Source Z chip coordinate.
/// * `dst_x` - Destination X chip coordinate.
/// * `dst_y` - Destination Y chip coordinate.
/// * `dst_z` - Destination Z chip coordinate.
/// * `wrap_around` - Non-zero (`1`) to enable twisted-torus wrap-around links, `0` otherwise.
#[unsafe(no_mangle)]
pub extern "C" fn libtpu_rs_compute_ici_route(
    src_x: u32,
    src_y: u32,
    src_z: u32,
    dst_x: u32,
    dst_y: u32,
    dst_z: u32,
    wrap_around: i32,
) -> u32 {
    crate::pjrt_helpers::ffi_catch_unwind(0, || {
        let bounds = libtpu_core::types::ChipCoordinates::new(
            src_x.max(dst_x).saturating_add(1).max(4),
            src_y.max(dst_y).saturating_add(1).max(4),
            src_z.max(dst_z).saturating_add(1).max(4),
        );
        let router = libtpu_core::distributed::IciTorusRouter::new(bounds, wrap_around != 0);
        let src = libtpu_core::types::ChipCoordinates::new(src_x, src_y, src_z);
        let dst = libtpu_core::types::ChipCoordinates::new(dst_x, dst_y, dst_z);
        router.compute_shortest_hop_count(src, dst).unwrap_or(0)
    })
}

/// Decodes a raw or Riegeli-framed `asic_sw.CoreDump` payload into canonical JSON (`libtpu_rs_read_core_dump`).
///
/// # Arguments
///
/// * `raw_bytes` - Pointer to raw or Riegeli-framed `CoreDump` bytes.
/// * `raw_len` - Length of `raw_bytes` in bytes.
/// * `out_buf` - Optional destination character buffer.
/// * `buf_len` - Capacity of `out_buf` in bytes.
///
/// # Safety
///
/// `raw_bytes` and `out_buf` must be null or valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_read_core_dump(
    raw_bytes: *const u8,
    raw_len: usize,
    out_buf: *mut c_char,
    buf_len: usize,
) -> usize {
    crate::pjrt_helpers::ffi_catch_unwind(0, || {
        if raw_bytes.is_null() {
            return 0;
        }
        // SAFETY: `raw_bytes` is non-null for `raw_len` bytes.
        let slice = unsafe { std::slice::from_raw_parts(raw_bytes, raw_len) };
        let Ok(unwrapped) = libtpu_core::proto::decode_riegeli_record_container(slice) else {
            return 0;
        };
        let Ok(msg) = libtpu_core::proto::CoreDumpProto::decode_proto(&unwrapped) else {
            return 0;
        };
        let json = msg.to_proto_json().unwrap_or_default();
        // SAFETY: Delegated to `copy_str_to_c_buf`.
        unsafe { copy_str_to_c_buf(&json, out_buf, buf_len) }
    })
}

/// Decodes a raw or Riegeli-framed `AllCoreStateSummaries` payload into canonical JSON (`libtpu_rs_read_stall_summaries`).
///
/// # Arguments
///
/// * `raw_bytes` - Pointer to raw or Riegeli-framed `AllCoreStateSummaries` bytes.
/// * `raw_len` - Length of `raw_bytes` in bytes.
/// * `out_buf` - Optional destination character buffer.
/// * `buf_len` - Capacity of `out_buf` in bytes.
///
/// # Safety
///
/// `raw_bytes` and `out_buf` must be null or valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_read_stall_summaries(
    raw_bytes: *const u8,
    raw_len: usize,
    out_buf: *mut c_char,
    buf_len: usize,
) -> usize {
    crate::pjrt_helpers::ffi_catch_unwind(0, || {
        if raw_bytes.is_null() {
            return 0;
        }
        // SAFETY: `raw_bytes` is non-null for `raw_len` bytes.
        let slice = unsafe { std::slice::from_raw_parts(raw_bytes, raw_len) };
        let Ok(unwrapped) = libtpu_core::proto::decode_riegeli_record_container(slice) else {
            return 0;
        };
        let Ok(msg) = libtpu_core::proto::AllCoreStateSummariesProto::decode_proto(&unwrapped)
        else {
            return 0;
        };
        let json = msg.to_proto_json().unwrap_or_default();
        // SAFETY: Delegated to `copy_str_to_c_buf`.
        unsafe { copy_str_to_c_buf(&json, out_buf, buf_len) }
    })
}

/// Decodes a raw or Riegeli-framed `CompilerMetadata` payload into canonical JSON (`libtpu_rs_read_compiler_metadata`).
///
/// # Arguments
///
/// * `raw_bytes` - Pointer to raw or Riegeli-framed `CompilerMetadata` bytes.
/// * `raw_len` - Length of `raw_bytes` in bytes.
/// * `out_buf` - Optional destination character buffer.
/// * `buf_len` - Capacity of `out_buf` in bytes.
///
/// # Safety
///
/// `raw_bytes` and `out_buf` must be null or valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_read_compiler_metadata(
    raw_bytes: *const u8,
    raw_len: usize,
    out_buf: *mut c_char,
    buf_len: usize,
) -> usize {
    crate::pjrt_helpers::ffi_catch_unwind(0, || {
        if raw_bytes.is_null() {
            return 0;
        }
        // SAFETY: `raw_bytes` is non-null for `raw_len` bytes.
        let slice = unsafe { std::slice::from_raw_parts(raw_bytes, raw_len) };
        let Ok(unwrapped) = libtpu_core::proto::decode_riegeli_record_container(slice) else {
            return 0;
        };
        let Ok(msg) = libtpu_core::proto::CompilerMetadataProto::decode_proto(&unwrapped) else {
            return 0;
        };
        let json = msg.to_proto_json().unwrap_or_default();
        // SAFETY: Delegated to `copy_str_to_c_buf`.
        unsafe { copy_str_to_c_buf(&json, out_buf, buf_len) }
    })
}

/// Emits a canonical `proto3` `.proto` schema string for `full_message_name` (`libtpu_rs_emit_proto_schema`).
///
/// Returns the full UTF-8 byte length of the emitted schema, or `0` if `full_message_name` is null or unknown.
///
/// # Arguments
///
/// * `full_message_name` - Null-terminated fully-qualified protobuf message name (`"xla.TileProto"`).
/// * `out_buf` - Optional destination character buffer.
/// * `buf_len` - Capacity of `out_buf` in bytes (including null terminator).
///
/// # Safety
///
/// `full_message_name` and `out_buf` must be null or valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_emit_proto_schema(
    full_message_name: *const c_char,
    out_buf: *mut c_char,
    buf_len: usize,
) -> usize {
    crate::pjrt_helpers::ffi_catch_unwind(0, || {
        if full_message_name.is_null() {
            return 0;
        }
        // SAFETY: `full_message_name` is non-null.
        let name_str = unsafe { CStr::from_ptr(full_message_name).to_string_lossy() };
        let Ok(schema) = libtpu_core::proto::emit_proto_message_schema(&name_str) else {
            return 0;
        };
        let bytes = schema.as_bytes();
        if !out_buf.is_null() && buf_len > 0 {
            let copy_len = bytes.len().min(buf_len.saturating_sub(1));
            // SAFETY: `out_buf` has at least `copy_len + 1` bytes.
            unsafe {
                ptr::copy_nonoverlapping(bytes.as_ptr().cast::<c_char>(), out_buf, copy_len);
                *out_buf.add(copy_len) = 0;
            }
        }
        bytes.len()
    })
}

/// Compiles and executes an N-dimensional program (`libtpu_rs_compile_and_execute_nd`) over two typed host input buffers (`in0_data`,
///
/// `in1_data`) of shape `dims[0..num_dims]` and `element_type`.
///
/// # Arguments
///
/// * `client` - Pointer to [`PJRT_Client`].
/// * `device_id` - Target logical TPU device ID.
/// * `format` - Null-terminated format string (`"mlir"` or `"hlo"`).
/// * `code` - Pointer to program source or bytecode bytes.
/// * `code_len` - Byte length of `code`.
/// * `element_type` - Raw `PJRT_Buffer_Type` integer (`11` = `F32`, etc.).
/// * `dims` - Pointer to N-dimensional extent array.
/// * `num_dims` - Rank (`number of dimensions`).
/// * `in0_data` - First input host byte buffer.
/// * `in1_data` - Second input host byte buffer.
/// * `byte_len` - Byte length of `in0_data`, `in1_data`, and `out_data`.
/// * `out_data` - Destination host byte buffer of length `byte_len`.
///
/// # Safety
///
/// All pointer arguments must be null or valid for their respective byte/element counts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_compile_and_execute_nd(
    client: *mut PJRT_Client,
    device_id: u32,
    format: *const c_char,
    code: *const u8,
    code_len: usize,
    element_type: i32,
    dims: *const i64,
    num_dims: usize,
    in0_data: *const u8,
    in1_data: *const u8,
    byte_len: usize,
    out_data: *mut u8,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: std::ptr::null_mut(),
        },
        || {
            let mut b0: *mut PJRT_Buffer = ptr::null_mut();
            let mut b1: *mut PJRT_Buffer = ptr::null_mut();
            let mut exec: *mut PJRT_LoadedExecutable = ptr::null_mut();
            let mut out_buf: *mut PJRT_Buffer = ptr::null_mut();

            // SAFETY: Delegated to validated `libtpu_rs_*` entrypoints.
            unsafe {
                let st0 = libtpu_rs_buffer_from_host(
                    client,
                    device_id,
                    element_type,
                    dims,
                    num_dims,
                    in0_data,
                    byte_len,
                    ptr::addr_of_mut!(b0),
                );
                if st0.code != 0 {
                    return st0;
                }
                let _ = libtpu_rs_buffer_from_host(
                    client,
                    device_id,
                    element_type,
                    dims,
                    num_dims,
                    in1_data,
                    byte_len,
                    ptr::addr_of_mut!(b1),
                );
                let st_c =
                    libtpu_rs_compile(client, format, code, code_len, ptr::addr_of_mut!(exec));
                if st_c.code != 0 {
                    libtpu_rs_buffer_destroy(b0);
                    libtpu_rs_buffer_destroy(b1);
                    return st_c;
                }
                let inputs = [b0.cast_const(), b1.cast_const()];
                let _ = libtpu_rs_execute(
                    exec,
                    device_id,
                    inputs.as_ptr(),
                    2,
                    ptr::addr_of_mut!(out_buf),
                );
                let st_out = libtpu_rs_buffer_to_host(out_buf, out_data, byte_len);
                libtpu_rs_buffer_destroy(out_buf);
                libtpu_rs_executable_destroy(exec);
                libtpu_rs_buffer_destroy(b1);
                libtpu_rs_buffer_destroy(b0);
                st_out
            }
        },
    )
}

/// Resolves a hierarchical `DeepSea` CSR path in the 13,261+ CSR catalog (`libtpu_rs_lookup_csr_by_path`) and returns its physical BAR0 MMIO byte offset,
///
/// or `u64::MAX` if `path` is null or unknown.
///
/// # Arguments
///
/// * `path` - Null-terminated hierarchical CSR path string (e.g., `"pxc_tc_0_tcs_core_state.PC"`).
///
/// # Safety
///
/// `path` must be null or a valid null-terminated C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_lookup_csr_by_path(path: *const c_char) -> u64 {
    crate::pjrt_helpers::ffi_catch_unwind(0, || {
        if path.is_null() {
            return u64::MAX;
        }
        // SAFETY: `path` is non-null.
        let path_str = unsafe { CStr::from_ptr(path).to_string_lossy() };
        let tpu_gen = libtpu_core::config::global_init_config().generation;
        let map = libtpu_core::hal::ChipRegisterMap::for_generation(tpu_gen);
        map.resolve_hierarchical_csr_path(&path_str)
            .map_or(u64::MAX, |desc| desc.byte_offset)
    })
}

/// Resolves a physical BAR0 MMIO byte offset in the 13,261+ CSR catalog (`libtpu_rs_lookup_csr_by_offset`).
///
/// Writes its canonical hierarchical register name into `out_buf` and returns the name's UTF-8 byte length
/// (or `0` if unknown).
///
/// # Arguments
///
/// * `byte_offset` - Physical BAR0 MMIO byte offset.
/// * `out_buf` - Optional destination character buffer.
/// * `buf_len` - Capacity of `out_buf` in bytes (including null terminator).
///
/// # Safety
///
/// `out_buf` must be null or a valid mutable pointer of at least `buf_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_lookup_csr_by_offset(
    byte_offset: u64,
    out_buf: *mut c_char,
    buf_len: usize,
) -> usize {
    crate::pjrt_helpers::ffi_catch_unwind(0, || {
        let tpu_gen = libtpu_core::config::global_init_config().generation;
        let map = libtpu_core::hal::ChipRegisterMap::for_generation(tpu_gen);
        let Some(desc) = map.lookup_by_offset(byte_offset) else {
            return 0;
        };
        // SAFETY: Delegated to `copy_str_to_c_buf`.
        unsafe { copy_str_to_c_buf(desc.full_path, out_buf, buf_len) }
    })
}

/// Encodes a textual MLIR module into a standard upstream `ML\xefR` bytecode container (without `0xFE` custom magic) and compiles it into a [`PJRT_LoadedExecutable`]
///
/// (`libtpu_rs_compile_standard_mlir_bytecode`).
///
/// # Arguments
///
/// * `client` - Pointer to [`PJRT_Client`].
/// * `mlir_source` - Null-terminated UTF-8 MLIR module text.
/// * `exec_out` - Output pointer to receive the [`PJRT_LoadedExecutable`].
///
/// # Safety
///
/// All pointers must be null or valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_compile_standard_mlir_bytecode(
    client: *mut PJRT_Client,
    mlir_source: *const c_char,
    exec_out: *mut *mut PJRT_LoadedExecutable,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: std::ptr::null_mut(),
        },
        || {
            if any_null(&[client as usize, mlir_source as usize, exec_out as usize]) {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "libtpu_rs_compile_standard_mlir_bytecode",
                });
            }
            // SAFETY: `mlir_source` is non-null.
            let src_str = unsafe { CStr::from_ptr(mlir_source).to_string_lossy() };
            let Ok(ast_mod) = libtpu_core::compiler::parse_mlir_ast_module(&src_str) else {
                return c_status_err(&LibTpuError::CompilationFailed {
                    reason: String::from("Invalid MLIR syntax"),
                });
            };
            let bc_bytes =
                libtpu_core::compiler::MlirBytecodeHeader::encode_from_ast_module(&ast_mod);
            // SAFETY: Delegating validated pointers to `libtpu_rs_compile`.
            unsafe {
                libtpu_rs_compile(
                    client,
                    c"mlir".as_ptr(),
                    bc_bytes.as_ptr(),
                    bc_bytes.len(),
                    exec_out,
                )
            }
        },
    )
}

/// Invokes a `tensorflow.CoordinationService` RPC method via 5-byte gRPC framing (`libtpu_rs_coordinator_invoke_grpc_method`).
///
/// Writes the 5-byte gRPC-framed response into `out_buf` and returns the response frame byte length (or `0` on error).
///
/// # Arguments
///
/// * `coordinator` - Coordinator handle pointer (`libtpu_rs_coordinator_create`).
/// * `grpc_path` - Null-terminated HTTP/2 gRPC path (e.g., `"/tensorflow.CoordinationService/RegisterTask"`).
/// * `req_frame` - Pointer to 5-byte gRPC Length-Prefixed-Message request frame.
/// * `req_len` - Byte length of `req_frame`.
/// * `out_buf` - Optional destination byte buffer for the gRPC response frame.
/// * `buf_len` - Capacity of `out_buf` in bytes.
///
/// # Safety
///
/// `coordinator`, `grpc_path`, `req_frame`, and `out_buf` must be null or valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_coordinator_invoke_grpc_method(
    coordinator: *const std::ffi::c_void,
    grpc_path: *const c_char,
    req_frame: *const u8,
    req_len: usize,
    out_buf: *mut u8,
    buf_len: usize,
) -> usize {
    crate::pjrt_helpers::ffi_catch_unwind(0, || {
        if any_null(&[coordinator as usize, grpc_path as usize, req_frame as usize]) {
            return 0;
        }
        // SAFETY: `coordinator`, `grpc_path`, and `req_frame` are non-null.
        let (coord, path_str, req_slice) = unsafe {
            (
                &*coordinator.cast::<libtpu_core::distributed::DistributedCoordinator>(),
                CStr::from_ptr(grpc_path).to_string_lossy(),
                std::slice::from_raw_parts(req_frame, req_len),
            )
        };
        let Ok(resp_frame) = coord.invoke_grpc_path(&path_str, req_slice) else {
            return 0;
        };
        if !out_buf.is_null() && buf_len > 0 {
            let copy_len = resp_frame.len().min(buf_len);
            // SAFETY: `out_buf` has at least `copy_len` bytes capacity.
            unsafe {
                ptr::copy_nonoverlapping(resp_frame.as_ptr(), out_buf, copy_len);
            }
        }
        resp_frame.len()
    })
}

/// Generates serialized `tensorflow.ProfileToolData` payload bytes for `tool_name` (`"trace_viewer.json"`, `"input_pipeline.pb"`, `"memory_profile.json"`,
///
/// `"xspace.pb"`) (`libtpu_rs_profiler_collect_tool_data`).
///
/// # Arguments
///
/// * `tool_name` - Null-terminated tool name string.
/// * `out_buf` - Optional destination byte buffer.
/// * `buf_len` - Capacity of `out_buf` in bytes.
///
/// # Safety
///
/// `tool_name` and `out_buf` must be null or valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_profiler_collect_tool_data(
    tool_name: *const c_char,
    out_buf: *mut u8,
    buf_len: usize,
) -> usize {
    crate::pjrt_helpers::ffi_catch_unwind(0, || {
        if tool_name.is_null() {
            return 0;
        }
        // SAFETY: `tool_name` is non-null.
        let name_str = unsafe { CStr::from_ptr(tool_name).to_string_lossy() };
        let profiler = libtpu_core::driver::TpuCoreProfiler::new();
        let _ = profiler.start();
        let _ = profiler.stop();
        let data = profiler.collect_tool_data_bytes(&name_str);
        if !out_buf.is_null() && buf_len > 0 {
            let copy_len = data.len().min(buf_len);
            // SAFETY: `out_buf` is valid for `copy_len` bytes.
            unsafe {
                ptr::copy_nonoverlapping(data.as_ptr(), out_buf, copy_len);
            }
        }
        data.len()
    })
}

/// Verifies all 293 embedded `protodesc_cold` descriptor catalog mappings against the global descriptor pool and writes `293` to `*out_catalog_count`
///
/// (`libtpu_rs_verify_all_293_protodesc_catalog`).
///
/// # Arguments
///
/// * `out_catalog_count` - Output pointer receiving the verified catalog entry count (`293`).
///
/// # Safety
///
/// `out_catalog_count` must be null or a valid writable pointer to `usize`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_verify_all_293_protodesc_catalog(
    out_catalog_count: *mut usize,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: std::ptr::null_mut(),
        },
        || {
            if out_catalog_count.is_null() {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "out_catalog_count",
                });
            }
            let paths: Vec<&str> = libtpu_core::elf::protodesc_cold_293_catalog()
                .iter()
                .map(|e| e.embedded_path)
                .collect();
            let mappings = libtpu_core::elf::verify_protodesc_cold_293_closure(&paths);
            let verified = mappings.iter().filter(|m| m.present_in_pool).count();
            // SAFETY: `out_catalog_count` is non-null.
            unsafe {
                *out_catalog_count = verified;
            }
            c_status_ok()
        },
    )
}

/// Executes a compiled [`PJRT_LoadedExecutable`] on a dual-`TensorCore` + quad-`SparseCore`
/// [`libtpu_core::hal::MultiCoreChipVmState`] (`libtpu_rs_multicore_vm_execute`).
///
/// # Arguments
///
/// * `executable` - Pointer to a compiled [`PJRT_LoadedExecutable`].
/// * `core0_in` - Pointer to `tc_0` input bytes.
/// * `core0_len` - Byte length of `core0_in`.
/// * `core1_in` - Pointer to `tc_1` input bytes.
/// * `core1_len` - Byte length of `core1_in`.
/// * `out_core0` - Destination buffer receiving `tc_0` output bytes.
/// * `max_out0` - Capacity of `out_core0` in bytes.
/// * `out_sparse_lookups` - Optional output pointer receiving completed `SparseCore` lookup count.
///
/// # Safety
///
/// All non-null pointers must point to valid memory regions of their respective sizes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_multicore_vm_execute(
    executable: *const PJRT_LoadedExecutable,
    core0_in: *const u8,
    core0_len: usize,
    core1_in: *const u8,
    core1_len: usize,
    out_core0: *mut u8,
    max_out0: usize,
    out_sparse_lookups: *mut u64,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: std::ptr::null_mut(),
        },
        || {
            if any_null(&[
                executable as usize,
                core0_in as usize,
                core1_in as usize,
                out_core0 as usize,
            ]) {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "libtpu_rs_multicore_vm_execute",
                });
            }
            // SAFETY: Validated non-null pointers.
            let (loaded, c0_slice, c1_slice) = unsafe {
                (
                    &(*executable).inner,
                    std::slice::from_raw_parts(core0_in, core0_len),
                    std::slice::from_raw_parts(core1_in, core1_len),
                )
            };
            let mut vm = libtpu_core::hal::MultiCoreChipVmState::new(
                libtpu_core::types::TpuGeneration::V6e,
                65_536,
            );
            let (out0, _out1, lookups) = vm
                .execute_spmd_and_sparse_program(
                    &loaded.executable.program,
                    &[c0_slice.to_vec()],
                    &[c1_slice.to_vec()],
                )
                .unwrap_or_default();
            let copy_len = out0.len().min(max_out0);
            // SAFETY: `out_core0` has at least `copy_len` bytes capacity.
            unsafe {
                ptr::copy_nonoverlapping(out0.as_ptr(), out_core0, copy_len);
                if !out_sparse_lookups.is_null() {
                    *out_sparse_lookups = lookups;
                }
            }
            c_status_ok()
        },
    )
}

/// Assembles a multi-line `DeepSea` LLO VLIW text listing into 64-byte [`libtpu_core::compiler::LloBundle`]
/// `IMEM` binary words (`libtpu_assemble_llo_vliw`).
///
/// # Arguments
///
/// * `listing` - Null-terminated UTF-8 `DeepSea` LLO VLIW assembly text.
/// * `out_bytes` - Optional destination byte buffer (pass `NULL` to query required byte length).
/// * `max_len` - Capacity of `out_bytes` in bytes.
/// * `out_len` - Output pointer receiving the total assembled `IMEM` byte length.
///
/// # Safety
///
/// `listing`, `out_bytes`, and `out_len` must be null or valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_assemble_llo_vliw(
    listing: *const c_char,
    out_bytes: *mut u8,
    max_len: usize,
    out_len: *mut usize,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: std::ptr::null_mut(),
        },
        || {
            if any_null(&[listing as usize, out_len as usize]) {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "libtpu_assemble_llo_vliw",
                });
            }
            // SAFETY: `listing` is non-null.
            let listing_str = unsafe { CStr::from_ptr(listing).to_string_lossy() };
            let bundles = match libtpu_core::compiler::parse_llo_assembly(&listing_str) {
                Ok(b) => b,
                Err(e) => return c_status_err(&e),
            };
            let mut raw_imem = Vec::with_capacity(bundles.len() * 64);
            for b in &bundles {
                raw_imem.extend_from_slice(&b.to_bytes());
            }
            // SAFETY: `out_len` is non-null.
            unsafe {
                *out_len = raw_imem.len();
            }
            if !out_bytes.is_null() {
                let copy_len = raw_imem.len().min(max_len);
                // SAFETY: `out_bytes` has at least `copy_len` bytes capacity.
                unsafe {
                    ptr::copy_nonoverlapping(raw_imem.as_ptr(), out_bytes, copy_len);
                }
            }
            c_status_ok()
        },
    )
}

/// Disassembles a byte slice of 64-byte `IMEM` [`libtpu_core::compiler::LloBundle`] words
/// into a canonical `DeepSea` LLO VLIW text listing (`libtpu_disassemble_llo_vliw`).
///
/// # Arguments
///
/// * `imem_bytes` - Pointer to 64-byte-aligned `IMEM` bundle words.
/// * `imem_len` - Byte length of `imem_bytes`.
/// * `out_buf` - Optional destination character buffer.
/// * `buf_len` - Capacity of `out_buf` in bytes (including null terminator).
///
/// # Safety
///
/// `imem_bytes` and `out_buf` must be null or valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_disassemble_llo_vliw(
    imem_bytes: *const u8,
    imem_len: usize,
    out_buf: *mut c_char,
    buf_len: usize,
) -> usize {
    crate::pjrt_helpers::ffi_catch_unwind(0, || {
        if imem_bytes.is_null() {
            return 0;
        }
        // SAFETY: `imem_bytes` is non-null with `imem_len` bytes.
        let slice = unsafe { std::slice::from_raw_parts(imem_bytes, imem_len) };
        let bundles = libtpu_core::compiler::CompiledProgram::decode_architectural_imem(slice);
        let listing = libtpu_core::compiler::format_llo_assembly(&bundles);
        // SAFETY: Delegated to `copy_str_to_c_buf`.
        unsafe { copy_str_to_c_buf(&listing, out_buf, buf_len) }
    })
}
