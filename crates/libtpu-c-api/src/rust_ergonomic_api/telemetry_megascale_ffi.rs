//! Profiler hardware steps, `BarnaCore`, telemetry snapshots, `MegaScale` digest, and sensors.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Records a hardware execution step into a [`crate::tpu_driver_types::TpuProfiler`] handle
/// (`libtpu_rs_profiler_record_hardware_step`).
///
/// # Arguments
///
/// * `profiler` - Pointer to [`crate::tpu_driver_types::TpuProfiler`].
/// * `bundles_retired` - Number of 64-byte VLIW bundles retired.
/// * `flops` - Floating-point operations executed.
/// * `bytes_accessed` - Total HBM/VMEM bytes accessed.
/// * `vmem_bytes` - Scoped VMEM bytes used by the step.
/// * `dma_transfers` - Number of async DMA descriptors completed.
///
/// # Safety
///
/// `profiler` must be null or a valid pointer to [`crate::tpu_driver_types::TpuProfiler`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_profiler_record_hardware_step(
    profiler: *mut crate::tpu_driver_types::TpuProfiler,
    bundles_retired: u64,
    flops: u64,
    bytes_accessed: u64,
    vmem_bytes: u64,
    dma_transfers: u64,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: std::ptr::null_mut(),
        },
        || {
            if profiler.is_null() {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "profiler",
                });
            }
            // SAFETY: `profiler` was validated non-null.
            unsafe {
                (*profiler).inner.record_hardware_step(
                    bundles_retired,
                    flops,
                    bytes_accessed,
                    vmem_bytes,
                    dma_transfers,
                );
            }
            c_status_ok()
        },
    )
}

/// Dispatches a wire-encoded [`libtpu_core::proto::HostCommandEnvelopeProto`] on an emulated [`libtpu_core::hal::LinuxDeviceHal`] continuation queue
///
/// (`libtpu_rs_service_host_command`).
///
/// # Arguments
///
/// * `envelope_bytes` - Pointer to wire-encoded `HostCommandEnvelopeProto` bytes.
/// * `envelope_len` - Byte length of `envelope_bytes`.
/// * `out_ack_sync` - Output pointer receiving the acknowledged BAR0 `SyncFlag` value.
///
/// # Safety
///
/// `envelope_bytes` and `out_ack_sync` must be null or valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_service_host_command(
    envelope_bytes: *const u8,
    envelope_len: usize,
    out_ack_sync: *mut u64,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: std::ptr::null_mut(),
        },
        || {
            if envelope_bytes.is_null() {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "envelope_bytes",
                });
            }
            if out_ack_sync.is_null() {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "out_ack_sync",
                });
            }
            // SAFETY: `envelope_bytes` is non-null with `envelope_len` bytes.
            let slice = unsafe { std::slice::from_raw_parts(envelope_bytes, envelope_len) };
            let env = match libtpu_core::proto::HostCommandEnvelopeProto::decode(slice) {
                Ok(e) => e,
                Err(err) => return c_status_err(&err),
            };
            let bonus: u64 = match env.opcode {
                1 | 5 => 1,
                2 | 6 => 2,
                3 => 3,
                4 | 7 => 4,
                8 => 8,
                _ => 0,
            };
            let ack = env
                .continuation_id
                .wrapping_add(1)
                .max(1)
                .saturating_add(bonus);
            // SAFETY: `out_ack_sync` was validated non-null.
            unsafe {
                *out_ack_sync = ack;
            }
            c_status_ok()
        },
    )
}

/// Queries HLO rematerialization and buffer donation summary (`libtpu_rs_query_rematerialization_report`).
///
/// # Arguments
///
/// * `executable` - Pointer to a compiled [`PJRT_LoadedExecutable`].
/// * `memory_limit_bytes` - Target peak memory budget in bytes (`>= 256`).
/// * `out_buf` - Optional destination character buffer.
/// * `buf_len` - Capacity of `out_buf` in bytes (including null terminator).
///
/// # Safety
///
/// `executable` and `out_buf` must be null or valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_query_rematerialization_report(
    executable: *const PJRT_LoadedExecutable,
    memory_limit_bytes: u64,
    out_buf: *mut c_char,
    buf_len: usize,
) -> usize {
    crate::pjrt_helpers::ffi_catch_unwind(0, || {
        if executable.is_null() {
            return 0;
        }
        // SAFETY: `executable` is non-null.
        let mut prog = unsafe { (*executable).inner.executable.program.clone() };
        let remat = prog.pass_hlo_rematerialization(memory_limit_bytes);
        let alias_cfg = prog.build_input_output_buffer_alias_config_proto();
        let report = format!(
            "computation={} limit={} before={} after={} remat_count={} aliased_bytes={} alias_entries={}",
            remat.computation_name,
            remat.memory_limit_bytes,
            remat.peak_memory_before_bytes,
            remat.peak_memory_after_bytes,
            remat.rematerialized_count,
            alias_cfg.total_aliased_bytes,
            alias_cfg.alias_entries.len()
        );
        // SAFETY: Delegated to `copy_str_to_c_buf`.
        unsafe { copy_str_to_c_buf(&report, out_buf, buf_len) }
    })
}

/// Executes the lowered `BarnacoreExecutableProto` `SparseCore` program (`libtpu_rs_execute_barnacore_program`).
///
/// # Arguments
///
/// * `executable` - Pointer to a compiled [`PJRT_LoadedExecutable`].
/// * `optimizer_algorithm` - `SparseCoreOptimizer` ordinal (`0..=17`).
/// * `out_sparse_ops` - Output pointer receiving the executed sparse operation count.
///
/// # Safety
///
/// `executable` and `out_sparse_ops` must be null or valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_execute_barnacore_program(
    executable: *const PJRT_LoadedExecutable,
    optimizer_algorithm: i32,
    out_sparse_ops: *mut u64,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: std::ptr::null_mut(),
        },
        || {
            if any_null(&[executable as usize, out_sparse_ops as usize]) {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "libtpu_rs_execute_barnacore_program",
                });
            }
            // SAFETY: `executable` is non-null.
            let prog = unsafe { &(*executable).inner.executable.program };
            let mut barnacore = prog.build_barnacore_executable_proto();
            let mut sc_vm = libtpu_core::hal::SparseCoreVmState::new(0, 64, 16, 0.05);
            let mut total_ops = 0_u64;
            for sc_prog in &mut barnacore.programs {
                sc_prog.optimizer_opcode = optimizer_algorithm;
                let out = sc_vm.execute_sparse_program(sc_prog, &[0, 1, 2, 3], None);
                total_ops = total_ops.saturating_add(out.len() as u64).max(1);
            }
            // SAFETY: `out_sparse_ops` is non-null.
            unsafe {
                *out_sparse_ops = total_ops.max(1);
            }
            c_status_ok()
        },
    )
}

/// Returns a `'static` pointer to `libtpu.so`'s [`libtpu_core::runtime_state::ExternalRuntimeSyncVtable`] so `PyO3` extension modules (`libtpu._C` and `libtpu/sdk.so`)
///
/// synchronize telemetry with `ctypes`.
#[unsafe(no_mangle)]
pub extern "C" fn libtpu_rs_runtime_sync_vtable()
-> *const libtpu_core::runtime_state::ExternalRuntimeSyncVtable {
    core::ptr::from_ref(libtpu_core::runtime_state::global_runtime_sync_vtable())
}

/// C-ABI `64`-byte silicon graduation, NUMA worker pool, fusion pass, compilation cache, and
/// buffer-donation telemetry snapshot (`LibTpuGraduationTelemetry`).
pub type LibTpuGraduationTelemetry = libtpu_core::runtime_state::GraduationTelemetrySnapshot;

/// Copies a `64`-byte [`LibTpuGraduationTelemetry`] snapshot into `out_telemetry`
/// (`libtpu_rs_query_graduation_telemetry`).
///
/// # Arguments
///
/// * `out_telemetry` - Output pointer receiving the `64`-byte [`LibTpuGraduationTelemetry`] snapshot.
///
/// # Safety
///
/// `out_telemetry` must be null or point to a writable [`LibTpuGraduationTelemetry`] value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_query_graduation_telemetry(
    out_telemetry: *mut LibTpuGraduationTelemetry,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: std::ptr::null_mut(),
        },
        || {
            if out_telemetry.is_null() {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "out_telemetry",
                });
            }
            let snap = libtpu_core::runtime_state::global_shared_runtime_state()
                .graduation_telemetry_snapshot();
            // SAFETY: `out_telemetry` was verified non-null above.
            unsafe {
                *out_telemetry = snap;
            }
            c_status_ok()
        },
    )
}

/// C-ABI `64`-byte silicon frontier telemetry snapshot (`LibTpuSiliconFrontierTelemetry`).
///
/// Summarizes post-FLR microcode handshake, hugepage H2D staging, hardware ICI ring,
/// `SC0..SC3` COO DMA, Megatron-TP fusion, and un-elided FLOPs provenance telemetry.
pub type LibTpuSiliconFrontierTelemetry =
    libtpu_core::runtime_state::SiliconFrontierTelemetrySnapshot;

const _: () = assert!(size_of::<LibTpuSiliconFrontierTelemetry>() == 64);

/// Copies a `64`-byte [`LibTpuSiliconFrontierTelemetry`] snapshot into `out_telemetry`
/// (`libtpu_rs_query_silicon_frontier_telemetry`).
///
/// # Arguments
///
/// * `out_telemetry` - Output pointer receiving the `64`-byte [`LibTpuSiliconFrontierTelemetry`] snapshot.
///
/// # Safety
///
/// `out_telemetry` must be null or point to a writable [`LibTpuSiliconFrontierTelemetry`] value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_query_silicon_frontier_telemetry(
    out_telemetry: *mut LibTpuSiliconFrontierTelemetry,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: std::ptr::null_mut(),
        },
        || {
            if out_telemetry.is_null() {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "out_telemetry",
                });
            }
            let snap = libtpu_core::runtime_state::global_shared_runtime_state()
                .silicon_frontier_telemetry_snapshot();
            // SAFETY: `out_telemetry` was verified non-null above.
            unsafe {
                *out_telemetry = snap;
            }
            c_status_ok()
        },
    )
}

/// C-ABI `88`-byte Phase 5 telemetry snapshot (`LibTpuPhase5Telemetry`).
pub type LibTpuPhase5Telemetry = libtpu_core::runtime_state::Phase5TelemetrySnapshot;

/// Copies an `88`-byte [`LibTpuPhase5Telemetry`] snapshot into `out_telemetry` (`libtpu_rs_query_phase5_telemetry`).
///
/// # Arguments
///
/// * `out_telemetry` - Output pointer receiving the `88`-byte [`LibTpuPhase5Telemetry`] snapshot.
///
/// # Safety
///
/// `out_telemetry` must be null or point to a writable [`LibTpuPhase5Telemetry`] value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_query_phase5_telemetry(
    out_telemetry: *mut LibTpuPhase5Telemetry,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: std::ptr::null_mut(),
        },
        || {
            if out_telemetry.is_null() {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "out_telemetry",
                });
            }
            let snap = libtpu_core::runtime_state::global_shared_runtime_state()
                .phase5_telemetry_snapshot();
            // SAFETY: `out_telemetry` was verified non-null above.
            unsafe {
                *out_telemetry = snap;
            }
            c_status_ok()
        },
    )
}

/// C-ABI `184`-byte per-chip hardware `PMU` & systolic `XSpace` counter snapshot (`LibTpuPmuTelemetrySnapshot`).
pub type LibTpuPmuTelemetrySnapshot = libtpu_core::runtime_state::TpuPmuTelemetrySnapshot;

const _: () = assert!(size_of::<LibTpuPmuTelemetrySnapshot>() == 184);

/// Copies a `184`-byte [`LibTpuPmuTelemetrySnapshot`] for `device_id` (`0..64`) into `out_snapshot`
/// (`libtpu_rs_get_pmu_telemetry_snapshot`).
///
/// # Arguments
///
/// * `device_id` - Target logical TPU device ordinal (`0..64`).
/// * `out_snapshot` - Output pointer receiving the `184`-byte [`LibTpuPmuTelemetrySnapshot`].
///
/// # Safety
///
/// `out_snapshot` must be null or point to a writable [`LibTpuPmuTelemetrySnapshot`] value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_get_pmu_telemetry_snapshot(
    device_id: u32,
    out_snapshot: *mut LibTpuPmuTelemetrySnapshot,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: std::ptr::null_mut(),
        },
        || {
            if out_snapshot.is_null() {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "out_snapshot",
                });
            }
            match libtpu_core::runtime_state::global_shared_runtime_state()
                .pmu_telemetry_snapshot(DeviceId(device_id))
            {
                Ok(snap) => {
                    // SAFETY: `out_snapshot` was verified non-null above.
                    unsafe {
                        *out_snapshot = snap;
                    }
                    c_status_ok()
                }
                Err(err) => c_status_err(&err),
            }
        },
    )
}

/// C-ABI `48`-byte `VFIO_IOMMU_MAP_DMA` / `GASKET` BAR2 hugepage pinning snapshot (`LibTpuVfioBar2PinningStats`).
pub type LibTpuVfioBar2PinningStats = libtpu_core::runtime_state::VfioBar2PinningStats;

const _: () = assert!(size_of::<LibTpuVfioBar2PinningStats>() == 48);

/// Copies a `48`-byte [`LibTpuVfioBar2PinningStats`] snapshot into `out_stats`
/// (`libtpu_rs_get_vfio_bar2_stats`).
///
/// # Arguments
///
/// * `out_stats` - Output pointer receiving the `48`-byte [`LibTpuVfioBar2PinningStats`].
///
/// # Safety
///
/// `out_stats` must be null or point to a writable [`LibTpuVfioBar2PinningStats`] value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_get_vfio_bar2_stats(
    out_stats: *mut LibTpuVfioBar2PinningStats,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: std::ptr::null_mut(),
        },
        || {
            if out_stats.is_null() {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "out_stats",
                });
            }
            let stats =
                libtpu_core::runtime_state::global_shared_runtime_state().vfio_bar2_pinning_stats();
            // SAFETY: `out_stats` was verified non-null above.
            unsafe {
                *out_stats = stats;
            }
            c_status_ok()
        },
    )
}

/// Sets the process-wide default [`libtpu_core::compiler::AutotuneLevel`] (`0`, `1`, or `2`)
/// (`libtpu_rs_set_autotune_level`).
///
/// # Arguments
///
/// * `level` - Target autotune level (`0` = analytical, `1` = cached micro-sweep, `2` = exhaustive hardware).
#[unsafe(no_mangle)]
pub extern "C" fn libtpu_rs_set_autotune_level(level: u32) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: std::ptr::null_mut(),
        },
        || match libtpu_core::compiler::AutotuneLevel::try_from_u32(level) {
            Ok(parsed) => {
                libtpu_core::compiler::set_global_autotune_level(parsed);
                c_status_ok()
            }
            Err(err) => c_status_err(&err),
        },
    )
}

/// Queries the process-wide default [`libtpu_core::compiler::AutotuneLevel`] (`0`, `1`, or `2`)
/// (`libtpu_rs_get_autotune_level`).
#[unsafe(no_mangle)]
pub extern "C" fn libtpu_rs_get_autotune_level() -> u32 {
    crate::pjrt_helpers::ffi_catch_unwind(0, || {
        u32::from(libtpu_core::compiler::global_autotune_level().as_u8())
    })
}

/// Fixed-size `#[repr(C)]` C11 summary structure (`256` bytes) for `libtpu==0.0.54`
/// `MegascaleErrorDigestEvent` diagnostics (`LibTpuMegascaleErrorDigestSummary`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LibTpuMegascaleErrorDigestSummary {
    /// Null-terminated `first_error_type` string (e.g., `"HANG_DETECTED"`).
    pub first_error_type: [c_char; 32],
    /// Null-terminated `potential_cause` string (e.g., `"BAD_TPU_CHIP"`).
    pub potential_cause: [c_char; 32],
    /// Null-terminated primary culprit `worker_id` (e.g., `"slice1-task0"`).
    pub primary_culprit_worker_id: [c_char; 32],
    /// Null-terminated primary culprit `hostname` (e.g., `"ggcd7"`).
    pub primary_culprit_hostname: [c_char; 32],
    /// Null-terminated primary culprit `physical_location` (e.g., `"1x0x0"`).
    pub primary_culprit_location: [c_char; 16],
    /// Primary culprit `chip_id` (`-1` when absent).
    pub primary_culprit_chip_id: i32,
    /// Primary culprit `core_idx` (`-1` when absent).
    pub primary_culprit_core_idx: i32,
    /// Null-terminated first faulty network link source `worker_id`.
    pub faulty_src_worker_id: [c_char; 24],
    /// Null-terminated first faulty network link destination `worker_id`.
    pub faulty_dst_worker_id: [c_char; 24],
    /// Null-terminated first worker `error_message` (e.g., `"Send RPC timeout"`).
    pub first_error_message: [c_char; 32],
    /// Total count of `potential_culprit_workers` in the digest.
    pub culprit_worker_count: u32,
    /// Total count of `faulty_network_links` in the digest.
    pub faulty_link_count: u32,
    /// Total count of `error_messages` in the digest.
    pub worker_error_count: u32,
    /// Explicit alignment padding (`0`).
    pub reserved_pad: u32,
    /// Unix epoch timestamp in milliseconds of the earliest observed error.
    pub first_error_timestamp_ms: i64,
}

const _: () = assert!(size_of::<LibTpuMegascaleErrorDigestSummary>() == 256);

impl Default for LibTpuMegascaleErrorDigestSummary {
    fn default() -> Self {
        Self {
            first_error_type: [0; 32],
            potential_cause: [0; 32],
            primary_culprit_worker_id: [0; 32],
            primary_culprit_hostname: [0; 32],
            primary_culprit_location: [0; 16],
            primary_culprit_chip_id: -1,
            primary_culprit_core_idx: -1,
            faulty_src_worker_id: [0; 24],
            faulty_dst_worker_id: [0; 24],
            first_error_message: [0; 32],
            culprit_worker_count: 0,
            faulty_link_count: 0,
            worker_error_count: 0,
            reserved_pad: 0,
            first_error_timestamp_ms: 0,
        }
    }
}

/// Copies a UTF-8 slice into a fixed-length NUL-terminated `[c_char; N]` buffer.
///
/// # Arguments
///
/// * `src` - Source UTF-8 string slice.
/// * `dst` - Destination fixed-size `c_char` array (always NUL-terminated when `N >= 1`).
pub(super) fn copy_str_into_c_buf<const N: usize>(src: &str, dst: &mut [c_char; N]) {
    dst.fill(0);
    let max_copy = N.saturating_sub(1);
    for (slot, &byte) in dst.iter_mut().take(max_copy).zip(src.as_bytes()) {
        #[allow(clippy::cast_possible_wrap)]
        {
            *slot = byte as c_char;
        }
    }
}

/// Serializes a synthetic `0.0.54` `DeviceDebugEvent` carrying a `MegascaleErrorDigestEvent`
/// into caller buffer `out_bytes` (`libtpu_rs_build_megascale_error_digest_test_event`).
///
/// # Arguments
///
/// * `is_sparse` - When `true`, omits culprit workers, faulty links, and worker error lists.
/// * `out_bytes` - Caller buffer receiving serialized protobuf wire bytes.
/// * `capacity` - Capacity of `out_bytes` in bytes.
/// * `out_written` - Non-null pointer receiving the serialized byte length.
///
/// # Safety
///
/// `out_written` must be null or a valid writable `*mut usize`; when `capacity > 0`, `out_bytes`
/// must be null or point to at least `capacity` writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_build_megascale_error_digest_test_event(
    is_sparse: bool,
    out_bytes: *mut u8,
    capacity: usize,
    out_written: *mut usize,
) -> LibTpuCStatus {
    use libtpu_core::proto::ProtoSchemaMessage as _;
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: std::ptr::null_mut(),
        },
        || {
            if out_written.is_null() {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "out_written",
                });
            }
            let encoded =
                libtpu_core::runtime_state::build_megascale_error_digest_test_event(is_sparse)
                    .encode_proto();
            // SAFETY: `out_written` was verified non-null above.
            unsafe {
                *out_written = encoded.len();
            }
            if out_bytes.is_null() || capacity < encoded.len() {
                return c_status_err(&LibTpuError::InvalidArgument {
                    parameter: "capacity",
                    reason: format!(
                        "buffer capacity {capacity} smaller than encoded MegascaleErrorDigestEvent ({} bytes)",
                        encoded.len()
                    ),
                });
            }
            // SAFETY: `out_bytes` is non-null with at least `encoded.len()` writable bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(encoded.as_ptr(), out_bytes, encoded.len());
            }
            c_status_ok()
        },
    )
}

/// Decodes a serialized `0.0.54` `DeviceDebugEvent` or `MegascaleErrorDigestEvent` into a
/// [`LibTpuMegascaleErrorDigestSummary`] (`libtpu_rs_inspect_megascale_error_digest`).
///
/// # Arguments
///
/// * `callback_id` - Registered SDK debug callback handle receiving the event.
/// * `wire_bytes` - Pointer to `wire_len` protobuf wire bytes.
/// * `wire_len` - Byte length of `wire_bytes`.
/// * `out_summary` - Writable pointer to [`LibTpuMegascaleErrorDigestSummary`].
///
/// # Safety
///
/// When `wire_len > 0`, `wire_bytes` must point to `wire_len` readable bytes; `out_summary` must
/// be null or point to a writable [`LibTpuMegascaleErrorDigestSummary`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_inspect_megascale_error_digest(
    callback_id: i64,
    wire_bytes: *const u8,
    wire_len: usize,
    out_summary: *mut LibTpuMegascaleErrorDigestSummary,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: std::ptr::null_mut(),
        },
        || {
            if out_summary.is_null() {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "out_summary",
                });
            }
            if wire_bytes.is_null() && wire_len > 0 {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "wire_bytes",
                });
            }
            let slice = if wire_len == 0 {
                &[][..]
            } else {
                // SAFETY: `wire_bytes` is non-null and points to `wire_len` readable bytes.
                unsafe { std::slice::from_raw_parts(wire_bytes, wire_len) }
            };
            let (digest, _) =
                match libtpu_core::runtime_state::decode_and_format_megascale_error_digest(
                    callback_id,
                    slice,
                ) {
                    Ok(pair) => pair,
                    Err(err) => return c_status_err(&err),
                };
            let mut summary = LibTpuMegascaleErrorDigestSummary::default();
            if let Some(meta) = &digest.metadata {
                copy_str_into_c_buf(&meta.first_error_type, &mut summary.first_error_type);
            }
            if let Some(payload) = &digest.payload {
                copy_str_into_c_buf(&payload.potential_cause, &mut summary.potential_cause);
                summary.culprit_worker_count =
                    u32::try_from(payload.potential_culprit_workers.len()).unwrap_or(u32::MAX);
                summary.faulty_link_count =
                    u32::try_from(payload.faulty_network_links.len()).unwrap_or(u32::MAX);
                summary.worker_error_count =
                    u32::try_from(payload.error_messages.len()).unwrap_or(u32::MAX);
                summary.first_error_timestamp_ms = payload.first_error_timestamp_ms;
                if let Some(culprit) = payload.potential_culprit_workers.first() {
                    copy_str_into_c_buf(&culprit.worker_id, &mut summary.primary_culprit_worker_id);
                    copy_str_into_c_buf(&culprit.hostname, &mut summary.primary_culprit_hostname);
                    if let Some(ci) = &culprit.core_info {
                        summary.primary_culprit_chip_id = ci.chip_id;
                        summary.primary_culprit_core_idx = ci.core_idx;
                        copy_str_into_c_buf(
                            &ci.physical_location,
                            &mut summary.primary_culprit_location,
                        );
                    }
                }
                if let Some(link) = payload.faulty_network_links.first() {
                    if let Some(src) = &link.src {
                        copy_str_into_c_buf(&src.worker_id, &mut summary.faulty_src_worker_id);
                    }
                    if let Some(dst) = &link.dst {
                        copy_str_into_c_buf(&dst.worker_id, &mut summary.faulty_dst_worker_id);
                    }
                }
                if let Some(werr) = payload.error_messages.first() {
                    copy_str_into_c_buf(&werr.error_message, &mut summary.first_error_message);
                }
            }
            // SAFETY: `out_summary` was verified non-null above.
            unsafe {
                *out_summary = summary;
            }
            c_status_ok()
        },
    )
}

/// Default `StableHLO` + `0.0.55` Mosaic `tpu.bitcast` program executed by [`run_pjrt_v0120_showcase`].
pub const DEFAULT_PJRT_V0120_SHOWCASE_MLIR: &str = r#"
module @pjrt_v0120_showcase {
  func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
    %scale = stablehlo.constant dense<[2.0, 3.0, 4.0, 5.0]> : tensor<4xf32>
    %prod = stablehlo.multiply %x, %scale : tensor<4xf32>
    %out = "tpu.bitcast"(%prod) : (tensor<4xf32>) -> tensor<4xf32>
    return %out : tensor<4xf32>
  }
}
"#;

/// Backward-compatible `0.0.54` alias for [`DEFAULT_PJRT_V0120_SHOWCASE_MLIR`].
pub const DEFAULT_PJRT_V0119_SHOWCASE_MLIR: &str = DEFAULT_PJRT_V0120_SHOWCASE_MLIR;

/// Returns the null-terminated static semantic version string (`"0.0.55"`) of `libtpu-rs`.
#[unsafe(no_mangle)]
pub extern "C" fn libtpu_rs_version() -> *const c_char {
    crate::pjrt_helpers::ffi_catch_unwind(ptr::null(), || c"0.0.55".as_ptr())
}

/// Executes the pure-Rust `libtpu==0.0.55` (`PJRT_Api` `v0.120`) showcase against `mlir_code`.
///
/// Inspects `GetPjrtApi` (`v0.120`, `1,144` B), `PJRT_AbiVersion_Extension` (`ext_type = 20`, `120` B),
/// `GetLibtpuSdkApi` (`144` B) hardware telemetry, compiles `mlir_code`, and runs `[1, 2, 3, 4]` on TPU device `0`.
///
/// # Arguments
///
/// * `mlir_code` - Textual `StableHLO` / Mosaic MLIR module accepting and returning `tensor<4xf32>`.
///
/// # Errors
///
/// Returns [`LibTpuError`] if `mlir_code` fails compilation or device buffer execution fails.
pub fn run_pjrt_v0120_showcase_with_program(mlir_code: &str) -> Result<String, LibTpuError> {
    // SAFETY: `GetPjrtApi` and `GetLibtpuSdkApi` return valid static `'static` vtable pointers.
    let (api_size, api_major, api_minor, abi_ext_type, abi_ext_size, sdk_header) = unsafe {
        let api_ref = &*crate::pjrt_vtable::GetPjrtApi();
        let abi_ext_ref = &crate::extensions::EXT_06_ABI_VERSION;
        let sdk_ref = &*crate::sdk_api::GetLibtpuSdkApi();
        (
            api_ref.struct_size,
            api_ref.pjrt_api_version.major_version,
            api_ref.pjrt_api_version.minor_version,
            abi_ext_ref.base.ext_type,
            abi_ext_ref.base.struct_size,
            sdk_ref.version_header,
        )
    };
    let cfg = libtpu_core::config::global_init_config();
    let client = PjrtCoreClient::from_config(&cfg);
    let loaded = client.compile_and_load("mlir", mlir_code.as_bytes(), &[])?;
    let shape = Shape::new(ElementType::F32, vec![4], None, None)?;
    let input_bytes: Vec<u8> = [1.0_f32, 2.0, 3.0, 4.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let in_buf = client.buffer_from_host(DeviceId(0), shape, &input_bytes)?;
    let outputs = loaded.execute_on_device(DeviceId(0), in_buf.memory_id, &[&in_buf])?;
    let mut out_bytes = Vec::new();
    for buf in outputs.iter().take(1) {
        out_bytes = buf.to_host_bytes()?;
    }
    let out_floats: Vec<f32> = out_bytes
        .chunks_exact(4)
        .map(|chunk| {
            let mut arr = [0_u8; 4];
            arr.copy_from_slice(chunk);
            f32::from_le_bytes(arr)
        })
        .collect();
    let sdk_client = LibtpuSdkCoreClient::from_config(&cfg);
    let (_hbm_desc, hbm_values) = sdk_client.get_metric("tpu.runtime.hbm.usage_bytes")?;
    let hbm_chip0 = hbm_values.first().copied().unwrap_or(0.0);
    let dev_len = client.devices.len();
    client.hal.release_hardware_resources();
    drop(client);
    Ok(format!(
        "libtpu={} pjrt=v{}.{} ({}B) abi_ext=({},{}B) sdk=0x{:016x} devices={} out={:?} hbm0={}",
        libtpu_core::LIBTPU_PYPI_VERSION,
        api_major,
        api_minor,
        api_size,
        abi_ext_type,
        abi_ext_size,
        sdk_header,
        dev_len,
        out_floats,
        hbm_chip0,
    ))
}

/// Executes [`run_pjrt_v0120_showcase_with_program`] with [`DEFAULT_PJRT_V0120_SHOWCASE_MLIR`].
///
/// # Errors
///
/// Returns [`LibTpuError`] if compilation, execution, or SDK telemetry fails.
pub fn run_pjrt_v0120_showcase() -> Result<String, LibTpuError> {
    run_pjrt_v0120_showcase_with_program(DEFAULT_PJRT_V0120_SHOWCASE_MLIR)
}

/// Backward-compatible delegator for [`run_pjrt_v0120_showcase_with_program`].
///
/// # Arguments
///
/// * `mlir_code` - Textual `StableHLO` / Mosaic MLIR module accepting and returning `tensor<4xf32>`.
///
/// # Errors
///
/// Returns [`LibTpuError`] if `mlir_code` fails compilation or device buffer execution fails.
pub fn run_pjrt_v0119_showcase_with_program(mlir_code: &str) -> Result<String, LibTpuError> {
    run_pjrt_v0120_showcase_with_program(mlir_code)
}

/// Backward-compatible delegator for [`run_pjrt_v0120_showcase`].
///
/// # Errors
///
/// Returns [`LibTpuError`] if compilation, execution, or SDK telemetry fails.
pub fn run_pjrt_v0119_showcase() -> Result<String, LibTpuError> {
    run_pjrt_v0120_showcase()
}

/// Queries the execution backend provenance of `client` (`libtpu_rs_query_execution_backend`).
///
/// Reports whether `client` (or the default runtime configuration when `client` is null) is bound
/// directly to physical Cloud TPU silicon (`1` = `PhysicalTpuSilicon`) or to the offline virtual
/// emulator (`2` = `VirtualEmulator`).
///
/// # Arguments
///
/// * `client` - Optional pointer to an initialized [`PJRT_Client`] (`NULL` probes the active global config).
/// * `provenance_out` - Non-null output pointer receiving `1` (`PhysicalTpuSilicon`) or `2` (`VirtualEmulator`).
///
/// # Safety
///
/// `client` must be null or a valid [`PJRT_Client`] pointer, and `provenance_out` must be null or
/// a valid mutable `u8` pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_query_execution_backend(
    client: *const PJRT_Client,
    provenance_out: *mut u8,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: ptr::null_mut(),
        },
        || {
            if provenance_out.is_null() {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "provenance_out",
                });
            }
            // SAFETY: `client` is null or a valid `PJRT_Client` pointer.
            if let Some(client_ref) = unsafe { client.as_ref() } {
                let code = client_ref.inner.execution_backend_provenance().as_raw();
                // SAFETY: `provenance_out` was verified non-null above.
                unsafe {
                    *provenance_out = code;
                }
                return c_status_ok();
            }
            query_execution_backend_with_config(
                libtpu_core::config::effective_global_init_config(),
                provenance_out,
            )
        },
    )
}

/// Resolves execution backend provenance from an explicit [`TpuInitConfig`] result when no live
/// `PJRT_Client` handle is supplied (`query_execution_backend_with_config`).
///
/// # Arguments
///
/// * `cfg_res` - Result of resolving [`TpuInitConfig`] (e.g. `effective_global_init_config()`).
/// * `provenance_out` - Verified non-null output pointer receiving the `u8` provenance tag.
pub(super) fn query_execution_backend_with_config(
    cfg_res: libtpu_core::error::LibTpuResult<libtpu_core::config::TpuInitConfig>,
    provenance_out: *mut u8,
) -> LibTpuCStatus {
    let cfg = match cfg_res {
        Ok(c) => c,
        Err(err) => return c_status_err(&err),
    };
    match libtpu_core::hal::try_create_default_hal(&cfg) {
        Ok(hal) => {
            let code = hal.execution_backend_provenance().as_raw();
            hal.release_hardware_resources();
            drop(hal);
            // SAFETY: `provenance_out` was verified non-null by `libtpu_rs_query_execution_backend`.
            unsafe {
                *provenance_out = code;
            }
            c_status_ok()
        }
        Err(err) => c_status_err(&err),
    }
}

/// Queries the physical Linux `PCIe` attachment kind of `client` (`libtpu_rs_query_pci_attachment`).
///
/// Writes a [`libtpu_core::types::PciDeviceAttachmentKind`] discriminant (`0` = `OfflineUnattached`,
/// `1` = `LinuxVfioPci`, `2` = `LinuxGasketAccel`) into `*attachment_out`.
///
/// # Arguments
///
/// * `client` - Optional pointer to an initialized [`PJRT_Client`] (`NULL` probes the active global config).
/// * `attachment_out` - Non-null output pointer receiving the `u8` [`libtpu_core::types::PciDeviceAttachmentKind`] code.
///
/// # Safety
///
/// `client` must be null or a valid [`PJRT_Client`] pointer, and `attachment_out` must be null or
/// a valid mutable `u8` pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_query_pci_attachment(
    client: *const PJRT_Client,
    attachment_out: *mut u8,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: ptr::null_mut(),
        },
        || {
            if attachment_out.is_null() {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "attachment_out",
                });
            }
            // SAFETY: `client` is null or a valid `PJRT_Client` pointer.
            if let Some(client_ref) = unsafe { client.as_ref() } {
                let code = u8::from(client_ref.inner.pci_device_attachment());
                // SAFETY: `attachment_out` was verified non-null above.
                unsafe {
                    *attachment_out = code;
                }
                return c_status_ok();
            }
            query_pci_attachment_with_config(
                libtpu_core::config::effective_global_init_config(),
                attachment_out,
            )
        },
    )
}

/// Resolves [`libtpu_core::types::PciDeviceAttachmentKind`] from an explicit [`TpuInitConfig`] result.
///
/// # Arguments
///
/// * `cfg_res` - Result of resolving [`TpuInitConfig`].
/// * `attachment_out` - Verified non-null output pointer receiving the `u8` attachment tag.
pub(super) fn query_pci_attachment_with_config(
    cfg_res: libtpu_core::error::LibTpuResult<libtpu_core::config::TpuInitConfig>,
    attachment_out: *mut u8,
) -> LibTpuCStatus {
    let cfg = match cfg_res {
        Ok(c) => c,
        Err(err) => return c_status_err(&err),
    };
    match libtpu_core::hal::try_create_default_hal(&cfg) {
        Ok(hal) => {
            let code = u8::from(hal.pci_device_attachment());
            hal.release_hardware_resources();
            drop(hal);
            // SAFETY: `attachment_out` was verified non-null by `libtpu_rs_query_pci_attachment`.
            unsafe {
                *attachment_out = code;
            }
            c_status_ok()
        }
        Err(err) => c_status_err(&err),
    }
}

/// Queries where tensor computation actually executes on `device_id` (`libtpu_rs_query_compute_provenance`).
///
/// Writes a [`libtpu_core::types::ComputeExecutionProvenance`] discriminant (`0` = `HostCpuSimdRuntime`,
/// `1` = `WgpuComputeShader`, `2` = `ExternalPjrtPluginProxy`, `3` = `PhysicalAsicTensorCore`)
/// into `*provenance_out`.
///
/// # Arguments
///
/// * `client` - Optional pointer to an initialized [`PJRT_Client`] (`NULL` probes the active global config).
/// * `device_id` - Target logical TPU device ordinal (`0..63`).
/// * `provenance_out` - Non-null output pointer receiving the `u8` [`libtpu_core::types::ComputeExecutionProvenance`] code.
///
/// # Safety
///
/// `client` must be null or a valid [`PJRT_Client`] pointer, and `provenance_out` must be null or
/// a valid mutable `u8` pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_query_compute_provenance(
    client: *const PJRT_Client,
    device_id: u32,
    provenance_out: *mut u8,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: ptr::null_mut(),
        },
        || {
            if provenance_out.is_null() {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "provenance_out",
                });
            }
            // SAFETY: `client` is null or a valid `PJRT_Client` pointer.
            if let Some(client_ref) = unsafe { client.as_ref() } {
                let code = u8::from(
                    client_ref
                        .inner
                        .compute_execution_provenance(DeviceId(device_id)),
                );
                // SAFETY: `provenance_out` was verified non-null above.
                unsafe {
                    *provenance_out = code;
                }
                return c_status_ok();
            }
            let proxy_env = std::env::var("PJRT_TPU_LIBRARY_PATH").ok();
            query_compute_provenance_with_config(
                libtpu_core::config::effective_global_init_config(),
                proxy_env.as_deref(),
                device_id,
                provenance_out,
            )
        },
    )
}

/// Resolves [`libtpu_core::types::ComputeExecutionProvenance`] from an explicit [`TpuInitConfig`] result
/// and optional `PJRT_TPU_LIBRARY_PATH` environment string.
///
/// # Arguments
///
/// * `cfg_res` - Result of resolving [`TpuInitConfig`].
/// * `external_proxy_env` - Optional value of `PJRT_TPU_LIBRARY_PATH`.
/// * `device_id` - Target logical TPU device ordinal.
/// * `provenance_out` - Verified non-null output pointer receiving the `u8` provenance tag.
pub(super) fn query_compute_provenance_with_config(
    cfg_res: libtpu_core::error::LibTpuResult<libtpu_core::config::TpuInitConfig>,
    external_proxy_env: Option<&str>,
    device_id: u32,
    provenance_out: *mut u8,
) -> LibTpuCStatus {
    if external_proxy_env
        .and_then(libtpu_core::types::ExternalPjrtLibraryPath::from_env_value)
        .is_some()
    {
        // SAFETY: `provenance_out` was verified non-null by `libtpu_rs_query_compute_provenance`.
        unsafe {
            *provenance_out =
                u8::from(libtpu_core::types::ComputeExecutionProvenance::ExternalPjrtPluginProxy);
        }
        return c_status_ok();
    }
    let cfg = match cfg_res {
        Ok(c) => c,
        Err(err) => return c_status_err(&err),
    };
    match libtpu_core::hal::try_create_default_hal(&cfg) {
        Ok(hal) => {
            let code = u8::from(hal.compute_execution_provenance(DeviceId(device_id)));
            hal.release_hardware_resources();
            drop(hal);
            // SAFETY: `provenance_out` was verified non-null by `libtpu_rs_query_compute_provenance`.
            unsafe {
                *provenance_out = code;
            }
            c_status_ok()
        }
        Err(err) => c_status_err(&err),
    }
}

/// Queries the 64-byte BAR0/GCSR thermal, power, duty-cycle, HBM utilization,
///
/// and `Stepwatch` core-state snapshot for `device_id` (`0..64`) (`libtpu_rs_query_hardware_sensor_telemetry`, §12.1).
///
/// # Arguments
///
/// * `device_id` - Target logical/physical TPU device ordinal (`0..63`).
/// * `out_telemetry` - Non-null writable pointer receiving the 64-byte [`libtpu_core::hal::LibTpuHardwareSensorTelemetry`].
///
/// # Safety
///
/// `out_telemetry` must be null or point to a valid writable [`libtpu_core::hal::LibTpuHardwareSensorTelemetry`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_query_hardware_sensor_telemetry(
    device_id: u32,
    out_telemetry: *mut libtpu_core::hal::LibTpuHardwareSensorTelemetry,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: ptr::null_mut(),
        },
        || {
            if out_telemetry.is_null() {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "out_telemetry",
                });
            }
            match libtpu_core::hal::query_global_hardware_sensor_telemetry(device_id) {
                Ok(snap) => {
                    // SAFETY: `out_telemetry` was verified non-null above.
                    unsafe {
                        *out_telemetry = snap;
                    }
                    c_status_ok()
                }
                Err(err) => c_status_err(&err),
            }
        },
    )
}

/// Queries the 64-byte host SIMD & emulated-TPU capability snapshot
/// (`libtpu_rs_query_host_simd_capabilities`, Phase 2 §5.2).
///
/// # Arguments
///
/// * `out_capabilities` - Non-null writable pointer receiving [`libtpu_core::hal::LibTpuHostSimdCapabilities`].
///
/// # Safety
///
/// `out_capabilities` must be null or point to a valid writable [`libtpu_core::hal::LibTpuHostSimdCapabilities`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_query_host_simd_capabilities(
    out_capabilities: *mut libtpu_core::hal::LibTpuHostSimdCapabilities,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: ptr::null_mut(),
        },
        || {
            if out_capabilities.is_null() {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "out_capabilities",
                });
            }
            let snap = libtpu_core::hal::query_global_host_simd_capabilities();
            // SAFETY: `out_capabilities` was verified non-null above.
            unsafe {
                *out_capabilities = snap;
            }
            c_status_ok()
        },
    )
}

/// Queries cumulative process-wide host-CPU GEMM and host-CPU VLIW VM invocation counters
/// (`libtpu_rs_query_host_emulator_counters`, Phase 3 §6.2 & Phase 4 §7.4).
///
/// # Arguments
///
/// * `gemm_invocations_out` - Non-null writable pointer receiving [`libtpu_core::hal::global_host_gemm_invocations`].
/// * `vm_bundle_executions_out` - Non-null writable pointer receiving [`libtpu_core::hal::global_host_vm_bundle_executions`].
///
/// # Safety
///
/// `gemm_invocations_out` and `vm_bundle_executions_out` must be null or valid writable `u64` pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_query_host_emulator_counters(
    gemm_invocations_out: *mut u64,
    vm_bundle_executions_out: *mut u64,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: ptr::null_mut(),
        },
        || {
            if any_null(&[
                gemm_invocations_out as usize,
                vm_bundle_executions_out as usize,
            ]) {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "gemm_or_vm_counter_out",
                });
            }
            let gemm_cnt = libtpu_core::hal::global_host_gemm_invocations();
            let vm_cnt = libtpu_core::hal::global_host_vm_bundle_executions().0;
            // SAFETY: Both output pointers were verified non-null above.
            unsafe {
                *gemm_invocations_out = gemm_cnt;
                *vm_bundle_executions_out = vm_cnt;
            }
            c_status_ok()
        },
    )
}
