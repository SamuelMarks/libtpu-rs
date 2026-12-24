//! Native `PyO3` (`abi3`) `CPython` extension modules (`libtpu._C` and `libtpu/sdk.so`).
//!
//! Exports PEP 489 multi-phase module initializers [`PyInit__C`], [`PyInit_sdk`], and
//! [`PyInit_libtpu_py`] backed by genuine `pyo3` (`abi3`) runtime bindings and mapping every
//! [`libtpu_core::error::LibTpuError`] cleanly to a typed Python `TpuError` exception.

use crate::dlpack::{DlDataType, DlDevice, consume_dlpack_capsule, export_dlpack_capsule};
use crate::{PySdkBridge, PyTpuRuntime};
use core::cell::UnsafeCell;
use core::ffi::{CStr, c_int, c_void};
use libtpu_core::config::TpuInitConfig;
use libtpu_core::error::LibTpuError;
use libtpu_core::types::{DeviceId, ElementType, MemoryLayout, Shape, TpuGeneration};
use pyo3::PyTypeInfo;
use pyo3::exceptions::PyRuntimeError;
use pyo3::ffi;
#[allow(clippy::wildcard_imports, unused_imports)]
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBytes, PyCFunction, PyDict, PyTuple, PyType};

/// Cached `libtpu.TpuError` Python exception class (`RuntimeError` subclass).
static TPU_ERROR_CLASS: PyOnceLock<Py<PyType>> = PyOnceLock::new();

/// Number of PEP 489 / PEP 703 `PyModuleDef_Slot` entries (`3` on `Py_GIL_DISABLED`, `2` otherwise).
#[cfg(Py_GIL_DISABLED)]
const MODULE_SLOT_COUNT: usize = 3;

/// Number of PEP 489 `PyModuleDef_Slot` entries on standard GIL `CPython` builds.
#[cfg(not(Py_GIL_DISABLED))]
const MODULE_SLOT_COUNT: usize = 2;

/// Thread-safe static wrapper around a PEP 489 `PyModuleDef_Slot` table.
struct SyncModuleSlots(UnsafeCell<[ffi::PyModuleDef_Slot; MODULE_SLOT_COUNT]>);

// SAFETY: `PyModuleDef_Slot` entries contain immutable function pointers read by `CPython` under the GIL.
unsafe impl Sync for SyncModuleSlots {}

/// Thread-safe static wrapper around a `CPython` `PyModuleDef` descriptor.
struct SyncModuleDef(UnsafeCell<ffi::PyModuleDef>);

// SAFETY: `CPython` mutates `PyModuleDef::m_base` atomically or under the import lock / GIL.
unsafe impl Sync for SyncModuleDef {}

/// Allocates a Python exception type `qualname` subclassing `RuntimeError`, falling back to
/// `RuntimeError` if `qualname` is rejected by `CPython`.
///
/// # Arguments
///
/// * `py` - Active `CPython` GIL token.
/// * `qualname` - Dotted `"module.ClassName"` exception identifier.
pub(crate) fn create_exception_or_fallback(py: Python<'_>, qualname: &'static CStr) -> Py<PyType> {
    let base = PyRuntimeError::type_object(py);
    PyErr::new_type(
        py,
        qualname,
        Some(c"Typed exception raised when a libtpu C/Rust runtime operation fails."),
        Some(&base),
        None,
    )
    .unwrap_or_else(|_| base.unbind())
}

/// Returns the shared `libtpu.TpuError` Python exception type, initializing it once per process.
///
/// # Arguments
///
/// * `py` - Active `CPython` GIL token.
#[must_use]
pub fn tpu_error_type(py: Python<'_>) -> Bound<'_, PyType> {
    TPU_ERROR_CLASS
        .get_or_init(py, || create_exception_or_fallback(py, c"libtpu.TpuError"))
        .bind(py)
        .clone()
}

/// Converts a [`LibTpuError`] into a typed Python `libtpu.TpuError(code, message)` exception
/// carrying `.code` (`PjrtErrorCode`) and `.sdk_code` (`LibtpuSdkErrorCode`) attributes.
///
/// # Arguments
///
/// * `py` - Active `CPython` GIL token.
/// * `err` - Workspace [`LibTpuError`] value to convert.
#[must_use]
pub fn lib_tpu_error_to_py_err(py: Python<'_>, err: &LibTpuError) -> PyErr {
    let pjrt_code = err.error_code() as i32;
    let sdk_code = err.sdk_code() as i32;
    let message = err.to_string();
    let exc_cls = tpu_error_type(py);
    let py_err = PyErr::from_type(exc_cls, (pjrt_code, message.clone()));
    let val = py_err.value(py);
    let _ = val.setattr("code", pjrt_code);
    let _ = val.setattr("sdk_code", sdk_code);
    let _ = val.setattr("message", message);
    py_err
}

/// Attaches a Python attribute `name` onto `module` from a fallible `Bound<PyAny>` constructor.
///
/// # Arguments
///
/// * `module` - Target Python module or object.
/// * `name` - Attribute identifier.
/// * `value` - Fallible attribute value result.
///
/// # Errors
///
/// Returns [`PyErr`] if `value` is `Err` or `module.setattr` fails.
pub(crate) fn set_module_attr(
    module: &Bound<'_, PyAny>,
    name: &str,
    value: PyResult<Bound<'_, PyAny>>,
) -> PyResult<()> {
    let bound_val = value?;
    module.setattr(name, bound_val)
}

/// Registers a typed closure function `name` on `module`.
///
/// # Arguments
///
/// * `py` - Active `CPython` GIL token.
/// * `module` - Target Python module.
/// * `attr_name` - Attribute name to bind on `module`.
/// * `c_name` - NUL-terminated function name for `__name__`.
/// * `c_doc` - NUL-terminated docstring for `__doc__`.
/// * `closure` - Rust closure accepting `(args, kwargs)`.
///
/// # Errors
///
/// Returns [`PyErr`] if `PyCFunction` allocation or `setattr` fails.
fn register_closure<F, R>(
    py: Python<'_>,
    module: &Bound<'_, PyAny>,
    attr_name: &str,
    c_name: &'static CStr,
    c_doc: &'static CStr,
    closure: F,
) -> PyResult<()>
where
    F: Fn(&Bound<'_, PyTuple>, Option<&Bound<'_, PyDict>>) -> PyResult<R> + Send + Sync + 'static,
    for<'p> R: IntoPyObject<'p>,
{
    let cfn = PyCFunction::new_closure(py, Some(c_name), Some(c_doc), closure).map(Bound::into_any);
    set_module_attr(module, attr_name, cfn)
}

/// Parses a generation name (`"v2"`..`"v7x"`) into [`TpuGeneration`], mapping invalid names to `TpuError`.
///
/// # Arguments
///
/// * `py` - Active `CPython` GIL token.
/// * `gen_name` - Generation identifier string.
///
/// # Errors
///
/// Returns `TpuError` (`PyErr`) if `gen_name` is unrecognized.
fn parse_generation_py(py: Python<'_>, gen_name: &str) -> PyResult<TpuGeneration> {
    TpuGeneration::from_name(gen_name).map_err(|e| lib_tpu_error_to_py_err(py, &e))
}

/// Resolves an integer XLA `PrimitiveType` discriminant (`1..=28`) into [`ElementType`].
///
/// # Arguments
///
/// * `py` - Active `CPython` GIL token.
/// * `dtype_code` - Raw XLA `PrimitiveType` integer.
///
/// # Errors
///
/// Returns `TpuError` (`PyErr`) if `dtype_code` is out of range or `Invalid`.
fn parse_element_type_py(py: Python<'_>, dtype_code: i32) -> PyResult<ElementType> {
    let elem = ElementType::from_raw(dtype_code).map_err(|e| lib_tpu_error_to_py_err(py, &e))?;
    if elem == ElementType::Invalid {
        return Err(lib_tpu_error_to_py_err(
            py,
            &LibTpuError::InvalidArgument {
                parameter: "dtype_code",
                reason: format!("unsupported XLA PrimitiveType discriminant {dtype_code}"),
            },
        ));
    }
    Ok(elem)
}

/// Populates core metadata, dtype codecs, and compiler helpers onto `libtpu._C`.
///
/// # Arguments
///
/// * `py` - Active `CPython` GIL token.
/// * `module` - Target `libtpu._C` module object.
///
/// # Errors
///
/// Returns [`PyErr`] if module attribute registration fails.
fn register_c_core_functions(py: Python<'_>, module: &Bound<'_, PyAny>) -> PyResult<()> {
    let mut res = module.setattr("__version__", libtpu_core::LIBTPU_PYPI_VERSION);
    res = res.and_then(|()| module.setattr("TpuError", tpu_error_type(py)));
    res = res.and_then(|()| {
        register_closure(
            py,
            module,
            "pjrt_api_version",
            c"pjrt_api_version",
            c"Returns the `(major, minor)` PJRT C API version tuple.",
            |_args, _kwargs| Ok(PyTpuRuntime::pjrt_api_version()),
        )
    });
    res = res.and_then(|()| {
        register_closure(
            py,
            module,
            "protodesc_cold_count",
            c"protodesc_cold_count",
            c"Returns the number of reconstructed `.proto` schemas in `protodesc_cold`.",
            |_args, _kwargs| Ok(libtpu_core::proto::protodesc_cold_293_file_count()),
        )
    });
    res = res.and_then(|()| {
        register_closure(
            py,
            module,
            "parse_init_args",
            c"parse_init_args",
            c"Validates `LIBTPU_INIT_ARGS` flags and returns `(generation, process_index, num_slices, slice_id)`.",
            |args, _kwargs| {
                let py_tok = args.py();
                let (raw_flags,): (String,) = args.extract()?;
                let mut cfg = TpuInitConfig::default();
                cfg.apply_init_args(&raw_flags)
                    .map_err(|e| lib_tpu_error_to_py_err(py_tok, &e))?;
                Ok((
                    cfg.generation.to_string(),
                    cfg.process_index.0,
                    cfg.megascale_num_slices,
                    cfg.megascale_slice_id,
                ))
            },
        )
    });
    res = res.and_then(|()| {
        register_closure(
            py,
            module,
            "pack_dtype_f64",
            c"pack_dtype_f64",
            c"Packs a list of `float` values into exact TPU `ElementType` wire bytes.",
            |args, _kwargs| {
                let py_tok = args.py();
                let (dtype_code, values): (i32, Vec<f64>) = args.extract()?;
                let elem = parse_element_type_py(py_tok, dtype_code)?;
                let packed = elem.pack_from_f64_slice(&values);
                Ok(PyBytes::new(py_tok, &packed).unbind())
            },
        )
    });
    res = res.and_then(|()| {
        register_closure(
            py,
            module,
            "unpack_dtype_f64",
            c"unpack_dtype_f64",
            c"Unpacks TPU `ElementType` wire bytes into a list of `float` values.",
            |args, _kwargs| {
                let py_tok = args.py();
                let (dtype_code, raw_bytes): (i32, Vec<u8>) = args.extract()?;
                let elem = parse_element_type_py(py_tok, dtype_code)?;
                Ok(elem.unpack_to_f64_vec(&raw_bytes))
            },
        )
    });
    res
}

/// Populates `--xla_tpu_autotune_level` configuration and formatting helpers onto `libtpu._C`.
///
/// # Arguments
///
/// * `py` - Active `CPython` GIL token.
/// * `module` - Target `libtpu._C` module object.
///
/// # Errors
///
/// Returns [`PyErr`] if module attribute registration fails.
fn register_c_autotune_functions(py: Python<'_>, module: &Bound<'_, PyAny>) -> PyResult<()> {
    let mut res = register_closure(
        py,
        module,
        "set_autotune_level",
        c"set_autotune_level",
        c"Sets the process-wide `--xla_tpu_autotune_level` (`0`, `1`, or `2`).",
        |args, _kwargs| {
            let py_tok = args.py();
            let (level,): (u32,) = args.extract()?;
            let parsed = libtpu_core::compiler::AutotuneLevel::try_from_u32(level)
                .map_err(|e| lib_tpu_error_to_py_err(py_tok, &e))?;
            libtpu_core::compiler::set_global_autotune_level(parsed);
            Ok(())
        },
    );
    res = res.and_then(|()| {
        register_closure(
            py,
            module,
            "get_autotune_level",
            c"get_autotune_level",
            c"Returns the active process-wide `--xla_tpu_autotune_level` (`0`, `1`, or `2`).",
            |_args, _kwargs| {
                Ok(u32::from(
                    libtpu_core::compiler::global_autotune_level().as_u8(),
                ))
            },
        )
    });
    res = res.and_then(|()| {
        register_closure(
            py,
            module,
            "format_autotune_init_flag",
            c"format_autotune_init_flag",
            c"Validates `level` (`0..=2`) and formats `--xla_tpu_autotune_level=<level>`.",
            |args, _kwargs| {
                let py_tok = args.py();
                let (level,): (u32,) = args.extract()?;
                let parsed = libtpu_core::compiler::AutotuneLevel::try_from_u32(level)
                    .map_err(|e| lib_tpu_error_to_py_err(py_tok, &e))?;
                Ok(format!("--xla_tpu_autotune_level={}", parsed.as_u8()))
            },
        )
    });
    res
}

/// Tuple argument signature extracted by `compile_and_execute`.
type CompileExecArgs = (String, Vec<u8>, Vec<i64>, i32, Vec<Vec<u8>>, String);

/// Populates runtime execution, PEP 3118 `memoryview`, `DLPack`, and ELF/Mach-O helpers onto `libtpu._C`.
///
/// # Arguments
///
/// * `py` - Active `CPython` GIL token.
/// * `module` - Target `libtpu._C` module object.
///
/// # Errors
///
/// Returns [`PyErr`] if module attribute registration fails.
#[allow(clippy::too_many_lines)]
fn register_c_io_functions(py: Python<'_>, module: &Bound<'_, PyAny>) -> PyResult<()> {
    let mut res = register_closure(
        py,
        module,
        "compile_and_execute",
        c"compile_and_execute",
        c"Compiles and executes an MLIR/HLO program on `PyTpuRuntime` returning output byte buffers.",
        |args, _kwargs| {
            let py_tok = args.py();
            let (fmt, code, dims, dtype_code, inputs, init_args): CompileExecArgs =
                args.extract()?;
            let elem = parse_element_type_py(py_tok, dtype_code)?;
            let rt = PyTpuRuntime::shared(&init_args)
                .map_err(|e| lib_tpu_error_to_py_err(py_tok, &e))?;
            let rank = dims.len();
            let shape = Shape {
                element_type: elem,
                dynamic_dims: vec![false; rank],
                layout: MemoryLayout::default_tpu_tiled(rank),
                dims,
            };
            let in_refs: Vec<&[u8]> = inputs.iter().map(Vec::as_slice).collect();
            let outs = rt
                .execute_shaped_tensor(DeviceId(0), &fmt, &code, &shape, &in_refs)
                .map_err(|e| lib_tpu_error_to_py_err(py_tok, &e))?;
            let py_outs: Vec<Py<PyBytes>> = outs
                .iter()
                .map(|b| PyBytes::new(py_tok, b).unbind())
                .collect();
            Ok(py_outs)
        },
    );
    res = res.and_then(|()| {
        register_closure(
            py,
            module,
            "buffer_view",
            c"buffer_view",
            c"Constructs a zero-copy PEP 3118 `memoryview` over an exporter object.",
            |args, _kwargs| {
                let py_tok = args.py();
                let (exporter,): (Bound<'_, PyAny>,) = args.extract()?;
                // SAFETY: `exporter.as_ptr()` is a valid borrowed `PyObject*` under the GIL.
                let mv_ptr = unsafe { ffi::PyMemoryView_FromObject(exporter.as_ptr()) };
                // SAFETY: `PyMemoryView_FromObject` returns a new reference or null with Python error set.
                let bound_mv = unsafe { Bound::from_owned_ptr_or_err(py_tok, mv_ptr)? };
                Ok(bound_mv.unbind())
            },
        )
    });
    res = res.and_then(|()| {
        register_closure(
            py,
            module,
            "export_dlpack",
            c"export_dlpack",
            c"Exports contiguous tensor bytes as a `DLPack` v1.0 `dltensor` PyCapsule.",
            |args, _kwargs| {
                let py_tok = args.py();
                let (payload, shape, code, bits, dev_type, dev_id): (
                    Vec<u8>,
                    Vec<i64>,
                    u8,
                    u8,
                    i32,
                    i32,
                ) = args.extract()?;
                export_dlpack_capsule(
                    py_tok,
                    &payload,
                    &shape,
                    DlDataType {
                        code,
                        bits,
                        lanes: 1,
                    },
                    DlDevice {
                        device_type: dev_type,
                        device_id: dev_id,
                    },
                )
                .map(Bound::unbind)
            },
        )
    });
    res = res.and_then(|()| {
        register_closure(
            py,
            module,
            "consume_dlpack",
            c"consume_dlpack",
            c"Consumes a `DLPack` v1.0 `dltensor` PyCapsule into `(bytes, shape, code, bits, lanes, dev_type, dev_id)`.",
            |args, _kwargs| {
                let py_tok = args.py();
                let (cap_obj,): (Bound<'_, PyAny>,) = args.extract()?;
                let consumed = consume_dlpack_capsule(&cap_obj)
                    .map_err(|e| lib_tpu_error_to_py_err(py_tok, &e))?;
                Ok((
                    PyBytes::new(py_tok, &consumed.raw_bytes).unbind(),
                    consumed.shape,
                    consumed.dtype_code,
                    consumed.bits,
                    consumed.lanes,
                    consumed.device_type,
                    consumed.device_id,
                ))
            },
        )
    });
    res = res.and_then(|()| {
        register_closure(
            py,
            module,
            "inspect_binary_symbols",
            c"inspect_binary_symbols",
            c"Parses exported dynamic symbols from an ELF or Mach-O shared library image.",
            |args, _kwargs| {
                let py_tok = args.py();
                let (raw_bin,): (Vec<u8>,) = args.extract()?;
                let report = PyTpuRuntime::inspect_binary_symbol_names(&raw_bin)
                    .map_err(|e| lib_tpu_error_to_py_err(py_tok, &e))?;
                let names: Vec<String> = report
                    .exported_symbols
                    .into_iter()
                    .map(|s| s.name)
                    .collect();
                Ok(names)
            },
        )
    });
    res = res.and_then(|()| {
        register_closure(
            py,
            module,
            "decode_mlir_v6_text",
            c"decode_mlir_v6_text",
            c"Decodes an LLVM/StableHLO `ML\\xefR` bytecode container into synthesized MLIR text.",
            |args, _kwargs| {
                let (raw_bc,): (Vec<u8>,) = args.extract()?;
                Ok(
                    libtpu_core::compiler::mlir_bytecode::decode_llvm_mlir_v6_to_text(&raw_bc)
                        .unwrap_or_default(),
                )
            },
        )
    });
    res = res.and_then(|()| register_runtime_sync_binder(py, module));
    res
}

/// Registers `bind_c_api_runtime_sync(vtable_addr: int)` onto `module` so `libtpu._C` and `sdk.so`
/// synchronize telemetry with `libtpu.so`.
///
/// # Arguments
///
/// * `py` - Active `CPython` GIL token.
/// * `module` - Target Python module object.
///
/// # Errors
///
/// Returns [`PyErr`] if attribute binding fails.
fn register_runtime_sync_binder(py: Python<'_>, module: &Bound<'_, PyAny>) -> PyResult<()> {
    register_closure(
        py,
        module,
        "bind_c_api_runtime_sync",
        c"bind_c_api_runtime_sync",
        c"Binds `libtpu.so`'s `ExternalRuntimeSyncVtable` pointer into `SharedTpuRuntimeState`.",
        |args, _kwargs| {
            let (vtable_addr,): (usize,) = args.extract()?;
            let ptr = vtable_addr as *const libtpu_core::runtime_state::ExternalRuntimeSyncVtable;
            // SAFETY: Caller passes either `0` (unbind) or a `'static` vtable exported by `libtpu.so`.
            unsafe {
                libtpu_core::runtime_state::global_shared_runtime_state()
                    .bind_peer_sync_vtable(ptr);
            }
            Ok(())
        },
    )
}

/// Populates the `libtpu._C` native module (`PyInit__C`).
///
/// # Arguments
///
/// * `py` - Active `CPython` GIL token.
/// * `module` - Borrowed Python module object.
///
/// # Errors
///
/// Returns [`PyErr`] if attribute binding fails.
pub(crate) fn populate_c_module(py: Python<'_>, module: &Bound<'_, PyAny>) -> PyResult<()> {
    register_c_core_functions(py, module)
        .and_then(|()| register_c_autotune_functions(py, module))
        .and_then(|()| register_c_io_functions(py, module))
}

/// Populates Phase 6 hardware `PMU` & `VFIO` BAR2 telemetry closures onto `libtpu/sdk.so`.
///
/// # Arguments
///
/// * `py` - Active `CPython` GIL token.
/// * `module` - Target `libtpu/sdk.so` module object.
///
/// # Errors
///
/// Returns [`PyErr`] if attribute binding fails.
#[allow(clippy::too_many_lines)]
fn register_sdk_pmu_and_bar2_functions(py: Python<'_>, module: &Bound<'_, PyAny>) -> PyResult<()> {
    let mut res = register_closure(
        py,
        module,
        "get_pmu_telemetry_snapshot",
        c"get_pmu_telemetry_snapshot",
        c"Returns the 26-element hardware PMU, PTP/OCS clock, & systolic XSpace counter array for `device_id` (`0..64`).",
        |args, _kwargs| {
            let py_tok = args.py();
            let device_id = if args.is_empty() {
                0_u32
            } else {
                let (dev,): (u32,) = args.extract()?;
                dev
            };
            let p = libtpu_core::runtime_state::global_shared_runtime_state()
                .pmu_telemetry_snapshot(DeviceId(device_id))
                .map_err(|e| lib_tpu_error_to_py_err(py_tok, &e))?;
            Ok([
                u64::from(p.device_id),
                u64::from(p.mxu_utilization_bps),
                u64::from(p.hbm_occupancy_bps),
                p.mxu_busy_cycles,
                p.vpu_busy_cycles,
                p.total_step_cycles,
                p.hbm_read_bytes,
                p.hbm_write_bytes,
                p.hbm_bw_gbps_x100,
                p.vmem_bank_conflict_stalls,
                p.vmem_peak_bytes,
                p.sc_unique_ids,
                p.sc_coalesced_updates,
                p.sc_spmem_dma_cycles,
                p.ici_tx_bytes,
                p.ici_rx_bytes,
                p.ici_credit_stall_cycles,
                p.ici_fec_corrected,
                p.h2d_pinned_bytes,
                p.h2d_zero_copy_hits,
                p.h2d_hugepage_arena_hits,
                u64::from(p.pll_frequency_khz),
                u64::from(p.ring_overflow_count),
                p.calibrated_wall_duration_ns,
                u64::from_ne_bytes(p.ptp_clock_offset_ns.to_ne_bytes()),
                p.ocs_sync_epoch,
            ])
        },
    );
    res = res.and_then(|()| {
        register_closure(
            py,
            module,
            "get_vfio_bar2_stats",
            c"get_vfio_bar2_stats",
            c"Returns the 7-element `VFIO_IOMMU_MAP_DMA` / `GASKET` BAR2 hugepage pinning statistics array.",
            |_args, _kwargs| {
                let b = libtpu_core::runtime_state::global_shared_runtime_state()
                    .vfio_bar2_pinning_stats();
                Ok([
                    u64::from(b.pinned_windows_active),
                    u64::from(b.numa_bound_arenas),
                    u64::from(b.max_bar_vmas_per_chip),
                    b.pinned_bytes_total,
                    b.direct_p2p_transfers,
                    b.direct_p2p_bytes,
                    b.hugepage_fallback_transfers,
                ])
            },
        )
    });
    res = res.and_then(|()| {
        register_closure(
            py,
            module,
            "build_pmu_stall_megascale_error_digest",
            c"build_pmu_stall_megascale_error_digest",
            c"Serializes a `0.0.54` `DeviceDebugEvent` carrying a PMU stall-attributed `MegascaleErrorDigestEvent`.",
            |args, _kwargs| {
                use libtpu_core::proto::ProtoSchemaMessage as _;
                let py_tok = args.py();
                let (potential_cause, formatted_digest): (String, String) = args.extract()?;
                let wire =
                    libtpu_core::runtime_state::build_megascale_error_digest_event_with_cause(
                        &potential_cause,
                        &formatted_digest,
                    )
                    .encode_proto();
                Ok(PyBytes::new(py_tok, &wire).unbind())
            },
        )
    });
    res
}

/// Populates the `libtpu/sdk.so` native module (`PyInit_sdk`).
///
/// # Arguments
///
/// * `py` - Active `CPython` GIL token.
/// * `module` - Borrowed Python module object.
///
/// # Errors
///
/// Returns [`PyErr`] if attribute binding fails.
#[allow(clippy::too_many_lines)]
pub(crate) fn populate_sdk_module(py: Python<'_>, module: &Bound<'_, PyAny>) -> PyResult<()> {
    let mut res = module.setattr("__version__", libtpu_core::LIBTPU_PYPI_VERSION);
    res = res.and_then(|()| module.setattr("TpuError", tpu_error_type(py)));
    res = res.and_then(|()| {
        register_closure(
            py,
            module,
            "list_supported_metrics",
            c"list_supported_metrics",
            c"Returns the canonical list of supported `libtpu.sdk` runtime metric names.",
            |_args, _kwargs| {
                let bridge = PySdkBridge::shared(TpuGeneration::V5e);
                Ok(bridge.sdk_client.list_metric_names())
            },
        )
    });
    res = res.and_then(|()| {
        register_closure(
            py,
            module,
            "get_metric",
            c"get_metric",
            c"Queries `(description, values)` for `metric_name` on `generation`.",
            |args, _kwargs| {
                let py_tok = args.py();
                let (metric_name, gen_name): (String, String) = args.extract()?;
                let generation = parse_generation_py(py_tok, &gen_name)?;
                let bridge = PySdkBridge::shared(generation);
                let (desc, vals) = bridge
                    .sdk_client
                    .get_metric(&metric_name)
                    .map_err(|e| lib_tpu_error_to_py_err(py_tok, &e))?;
                Ok((desc, vals))
            },
        )
    });
    res = res.and_then(|()| {
        register_closure(
            py,
            module,
            "get_chip_coordinates",
            c"get_chip_coordinates",
            c"Returns `(x, y, z, chip_id)` tuples for all chips in `generation`.",
            |args, _kwargs| {
                let py_tok = args.py();
                let (gen_name,): (String,) = args.extract()?;
                let generation = parse_generation_py(py_tok, &gen_name)?;
                let bridge = PySdkBridge::shared(generation);
                let coords: Vec<(u32, u32, u32, i32)> = bridge
                    .sdk_client
                    .chip_coordinates
                    .iter()
                    .enumerate()
                    .map(|(idx, c)| (c.x, c.y, c.z, i32::try_from(idx).unwrap_or(0)))
                    .collect();
                Ok(coords)
            },
        )
    });
    res = res.and_then(|()| {
        register_closure(
            py,
            module,
            "get_core_state_summary",
            c"get_core_state_summary",
            c"Returns the human-readable TensorCore state summary for `generation`.",
            |args, _kwargs| {
                let py_tok = args.py();
                let (gen_name, include_hlo) = args
                    .extract::<(String, bool)>()
                    .or_else(|_| args.extract::<(String,)>().map(|(g,)| (g, false)))?;
                let generation = parse_generation_py(py_tok, &gen_name)?;
                let bridge = PySdkBridge::shared(generation);
                Ok(bridge.core_state_summary_with_hlo(include_hlo))
            },
        )
    });
    res = res.and_then(|()| {
        register_closure(
            py,
            module,
            "capture_xspace",
            c"capture_xspace",
            c"Captures a serialized `tensorflow.profiler.XSpace` protobuf byte payload.",
            |args, _kwargs| {
                let py_tok = args.py();
                let (gen_name,): (String,) = args.extract()?;
                let generation = parse_generation_py(py_tok, &gen_name)?;
                let bridge = PySdkBridge::shared(generation);
                let _ = bridge.profiler.start();
                let _ = bridge.profiler.stop();
                let xspace = bridge.profiler.collect_xspace_bytes();
                Ok(PyBytes::new(py_tok, &xspace).unbind())
            },
        )
    });
    res = res.and_then(|()| {
        register_closure(
            py,
            module,
            "lookup_csr_offset",
            c"lookup_csr_offset",
            c"Resolves a hierarchical hardware CSR path on `generation` to its BAR0 byte offset.",
            |args, _kwargs| {
                let py_tok = args.py();
                let (csr_path, gen_name): (String, String) = args.extract()?;
                let generation = parse_generation_py(py_tok, &gen_name)?;
                let bridge = PySdkBridge::shared(generation);
                bridge.lookup_csr_by_path(&csr_path).ok_or_else(|| {
                    lib_tpu_error_to_py_err(
                        py_tok,
                        &LibTpuError::InvalidArgument {
                            parameter: "csr_path",
                            reason: format!("unknown CSR path '{csr_path}'"),
                        },
                    )
                })
            },
        )
    });
    res = res.and_then(|()| {
        register_closure(
            py,
            module,
            "get_phase5_telemetry",
            c"get_phase5_telemetry",
            c"Returns the 11-tuple Phase 5 telemetry snapshot from `SharedTpuRuntimeState`.",
            |_args, _kwargs| {
                let s = libtpu_core::runtime_state::global_shared_runtime_state()
                    .phase5_telemetry_snapshot();
                Ok((
                    s.sequencer_ready_mask,
                    s.ici_link_health_bits,
                    s.ici_fec_symbol_errors,
                    s.ici_credit_stall_cycles,
                    s.ici_bypass_reroutes,
                    s.sparsecore_subcore_active_mask,
                    s.sparsecore_dispatches,
                    s.sparsecore_cycles,
                    s.autotuner_cache_hits,
                    s.autotuner_cache_misses,
                    s.autotuner_candidates_evaluated,
                ))
            },
        )
    });
    res = res.and_then(|()| {
        register_closure(
            py,
            module,
            "get_graduation_telemetry",
            c"get_graduation_telemetry",
            c"Returns the 13-element silicon graduation, NUMA worker, fusion, cache, and donation telemetry array.",
            |_args, _kwargs| {
                let g = libtpu_core::runtime_state::global_shared_runtime_state()
                    .graduation_telemetry_snapshot();
                Ok([
                    u64::from(g.graduation_policy),
                    u64::from(g.vfio_flr_reset_state),
                    u64::from(g.hw_dispatch_mode),
                    u64::from(g.host_simd_isa_level),
                    u64::from(g.numa_gemm_workers),
                    u64::from(g.executable_cache_entries),
                    g.executable_cache_hits,
                    g.executable_cache_misses,
                    g.flash_attention_fusions,
                    g.sparsecore_embedding_fusions,
                    g.buffer_donation_hits,
                    g.buffer_donation_conflicts,
                    g.hbm_write_epoch,
                ])
            },
        )
    });
    res = res.and_then(|()| {
        register_closure(
            py,
            module,
            "get_silicon_frontier_telemetry",
            c"get_silicon_frontier_telemetry",
            c"Returns the 13-element post-FLR microcode, hugepage H2D, ICI ring, SparseCore DMA, and FLOPs provenance telemetry array.",
            |_args, _kwargs| {
                let f = libtpu_core::runtime_state::global_shared_runtime_state()
                    .silicon_frontier_telemetry_snapshot();
                Ok([
                    u64::from(f.microcode_handshake_state),
                    u64::from(f.active_hib_firmware_slot),
                    u64::from(f.unelided_execution_mode),
                    u64::from(f.active_sparsecore_subcore_mask),
                    u64::from(f.hugepage_active_slabs),
                    u64::from(f.ici_active_ring_channels),
                    f.hugepage_h2d_staging_hits,
                    f.hugepage_h2d_staged_bytes,
                    f.hardware_ici_ring_collectives,
                    f.sparsecore_coo_dma_batches,
                    f.megatron_tp_fusions,
                    f.unelided_silicon_flops_retired,
                    f.elided_algebraic_flops_retired,
                ])
            },
        )
    });
    res = res.and_then(|()| register_sdk_pmu_and_bar2_functions(py, module));
    res = res.and_then(|()| {
        register_closure(
            py,
            module,
            "build_megascale_error_digest_test_event",
            c"build_megascale_error_digest_test_event",
            c"Serializes a synthetic `0.0.54` `DeviceDebugEvent` carrying a `MegascaleErrorDigestEvent`.",
            |args, _kwargs| {
                use libtpu_core::proto::ProtoSchemaMessage as _;
                let py_tok = args.py();
                let (is_sparse,): (bool,) = args.extract()?;
                let wire =
                    libtpu_core::runtime_state::build_megascale_error_digest_test_event(is_sparse)
                        .encode_proto();
                Ok(PyBytes::new(py_tok, &wire).unbind())
            },
        )
    });
    res = res.and_then(|()| {
        register_closure(
            py,
            module,
            "decode_megascale_error_digest",
            c"decode_megascale_error_digest",
            c"Decodes a `0.0.54` `DeviceDebugEvent` or `MegascaleErrorDigestEvent` byte buffer into structured tuples.",
            |args, _kwargs| {
                let py_tok = args.py();
                let (callback_id, wire_bytes): (i64, Vec<u8>) = args.extract()?;
                let (digest, summary) =
                    libtpu_core::runtime_state::decode_and_format_megascale_error_digest(
                        callback_id,
                        &wire_bytes,
                    )
                    .map_err(|e| lib_tpu_error_to_py_err(py_tok, &e))?;
                let first_error_type = digest
                    .metadata
                    .map_or_else(String::new, |m| m.first_error_type);
                let (
                    potential_cause,
                    culprits,
                    links,
                    errors,
                    first_error_timestamp_ms,
                    formatted_digest,
                ) = digest.payload.map_or_else(
                    || {
                        (
                            String::new(),
                            Vec::new(),
                            Vec::new(),
                            Vec::new(),
                            0_i64,
                            String::new(),
                        )
                    },
                    |p| {
                        let c_vec: Vec<(String, String, bool, i32, i32, String)> = p
                            .potential_culprit_workers
                            .into_iter()
                            .map(|w| {
                                let (has_ci, chip_id, core_idx, loc) = w.core_info.map_or_else(
                                    || (false, -1, -1, String::new()),
                                    |ci| (true, ci.chip_id, ci.core_idx, ci.physical_location),
                                );
                                (w.worker_id, w.hostname, has_ci, chip_id, core_idx, loc)
                            })
                            .collect();
                        let l_vec: Vec<(String, String, String, String)> = p
                            .faulty_network_links
                            .into_iter()
                            .map(|l| {
                                let (sw, sh) = l
                                    .src
                                    .map_or_else(|| (String::new(), String::new()), |s| (s.worker_id, s.hostname));
                                let (dw, dh) = l
                                    .dst
                                    .map_or_else(|| (String::new(), String::new()), |d| (d.worker_id, d.hostname));
                                (sw, sh, dw, dh)
                            })
                            .collect();
                        let e_vec: Vec<(String, String, String)> = p
                            .error_messages
                            .into_iter()
                            .map(|e| {
                                let (ew, eh) = e
                                    .worker
                                    .map_or_else(|| (String::new(), String::new()), |w| (w.worker_id, w.hostname));
                                (ew, eh, e.error_message)
                            })
                            .collect();
                        (
                            p.potential_cause,
                            c_vec,
                            l_vec,
                            e_vec,
                            p.first_error_timestamp_ms,
                            p.formatted_digest,
                        )
                    },
                );
                Ok((
                    first_error_type,
                    potential_cause,
                    culprits,
                    links,
                    errors,
                    first_error_timestamp_ms,
                    formatted_digest,
                    summary,
                ))
            },
        )
    });
    res = res.and_then(|()| register_runtime_sync_binder(py, module));
    res
}

/// PEP 489 `Py_mod_exec` callback initializing `libtpu._C`.
///
/// # Arguments
///
/// * `module` - Borrowed `PyObject*` module instance supplied by `CPython`.
///
/// # Safety
///
/// Must be called with the `CPython` GIL held; `module` must be null or a valid borrowed `PyObject*`.
pub(crate) unsafe extern "C" fn c_module_exec(module: *mut ffi::PyObject) -> c_int {
    if module.is_null() {
        return -1;
    }
    Python::attach(|py| {
        // SAFETY: `module` was checked non-null and is a valid borrowed `PyObject*`.
        let bound = unsafe { Bound::from_borrowed_ptr(py, module) };
        match populate_c_module(py, &bound) {
            Ok(()) => 0,
            Err(err) => {
                err.restore(py);
                -1
            }
        }
    })
}

/// PEP 489 `Py_mod_exec` callback initializing `libtpu/sdk.so` (`PyInit_sdk`).
///
/// # Arguments
///
/// * `module` - Borrowed `PyObject*` module instance supplied by `CPython`.
///
/// # Safety
///
/// Must be called with the `CPython` GIL held; `module` must be null or a valid borrowed `PyObject*`.
pub(crate) unsafe extern "C" fn sdk_module_exec(module: *mut ffi::PyObject) -> c_int {
    if module.is_null() {
        return -1;
    }
    Python::attach(|py| {
        // SAFETY: `module` was checked non-null and is a valid borrowed `PyObject*`.
        let bound = unsafe { Bound::from_borrowed_ptr(py, module) };
        match populate_sdk_module(py, &bound) {
            Ok(()) => 0,
            Err(err) => {
                err.restore(py);
                -1
            }
        }
    })
}

/// PEP 489 / PEP 703 slot array for `libtpu._C`.
static C_MODULE_SLOTS: SyncModuleSlots = SyncModuleSlots(UnsafeCell::new([
    ffi::PyModuleDef_Slot {
        slot: ffi::Py_mod_exec,
        value: c_module_exec as *mut c_void,
    },
    #[cfg(Py_GIL_DISABLED)]
    ffi::PyModuleDef_Slot {
        slot: ffi::Py_mod_gil,
        value: ffi::Py_MOD_GIL_NOT_USED,
    },
    ffi::PyModuleDef_Slot {
        slot: 0,
        value: core::ptr::null_mut(),
    },
]));

/// PEP 489 `PyModuleDef` descriptor for `libtpu._C`.
static C_MODULE_DEF: SyncModuleDef = SyncModuleDef(UnsafeCell::new(ffi::PyModuleDef {
    m_base: ffi::PyModuleDef_HEAD_INIT,
    m_name: c"_C".as_ptr(),
    m_doc: c"Native PyO3 (abi3) Rust extension backing `libtpu._C`.".as_ptr(),
    m_size: 0,
    m_methods: core::ptr::null_mut(),
    m_slots: C_MODULE_SLOTS.0.get().cast(),
    m_traverse: None,
    m_clear: None,
    m_free: None,
}));

/// PEP 489 / PEP 703 slot array for `libtpu/sdk.so`.
static SDK_MODULE_SLOTS: SyncModuleSlots = SyncModuleSlots(UnsafeCell::new([
    ffi::PyModuleDef_Slot {
        slot: ffi::Py_mod_exec,
        value: sdk_module_exec as *mut c_void,
    },
    #[cfg(Py_GIL_DISABLED)]
    ffi::PyModuleDef_Slot {
        slot: ffi::Py_mod_gil,
        value: ffi::Py_MOD_GIL_NOT_USED,
    },
    ffi::PyModuleDef_Slot {
        slot: 0,
        value: core::ptr::null_mut(),
    },
]));

/// PEP 489 `PyModuleDef` descriptor for `libtpu/sdk.so` (`PyInit_sdk`).
static SDK_MODULE_DEF: SyncModuleDef = SyncModuleDef(UnsafeCell::new(ffi::PyModuleDef {
    m_base: ffi::PyModuleDef_HEAD_INIT,
    m_name: c"sdk".as_ptr(),
    m_doc: c"Native PyO3 (abi3) Rust extension backing `libtpu/sdk.so` (`PyInit_sdk`).".as_ptr(),
    m_size: 0,
    m_methods: core::ptr::null_mut(),
    m_slots: SDK_MODULE_SLOTS.0.get().cast(),
    m_traverse: None,
    m_clear: None,
    m_free: None,
}));

/// PEP 489 `PyModuleDef` descriptor for `libtpu_py` (`PyInit_libtpu_py`).
static LIBTPU_PY_MODULE_DEF: SyncModuleDef = SyncModuleDef(UnsafeCell::new(ffi::PyModuleDef {
    m_base: ffi::PyModuleDef_HEAD_INIT,
    m_name: c"libtpu_py".as_ptr(),
    m_doc: c"Native PyO3 (abi3) Rust extension entrypoint `libtpu_py`.".as_ptr(),
    m_size: 0,
    m_methods: core::ptr::null_mut(),
    m_slots: C_MODULE_SLOTS.0.get().cast(),
    m_traverse: None,
    m_clear: None,
    m_free: None,
}));

/// Native `PyO3` (`abi3`) PEP 489 module initializer for `libtpu._C` (`PyInit__C`).
///
/// # Safety
///
/// Must be called by an initialized `CPython` interpreter holding the GIL.
#[allow(non_snake_case)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyInit__C() -> *mut ffi::PyObject {
    // SAFETY: `C_MODULE_DEF` is a valid static `PyModuleDef` initialized under the `CPython` GIL.
    unsafe { ffi::PyModuleDef_Init(C_MODULE_DEF.0.get()) }
}

/// Native `PyO3` (`abi3`) PEP 489 module initializer for `libtpu/sdk.so` (`PyInit_sdk`).
///
/// # Safety
///
/// Must be called by an initialized `CPython` interpreter holding the GIL.
#[allow(non_snake_case)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyInit_sdk() -> *mut ffi::PyObject {
    // SAFETY: `SDK_MODULE_DEF` is a valid static `PyModuleDef` initialized under the `CPython` GIL.
    unsafe { ffi::PyModuleDef_Init(SDK_MODULE_DEF.0.get()) }
}

/// Native `PyO3` (`abi3`) PEP 489 module initializer for `libtpu_py` (`PyInit_libtpu_py`).
///
/// # Safety
///
/// Must be called by an initialized `CPython` interpreter holding the GIL.
#[allow(non_snake_case)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyInit_libtpu_py() -> *mut ffi::PyObject {
    // SAFETY: `LIBTPU_PY_MODULE_DEF` is a valid static `PyModuleDef` initialized under the `CPython` GIL.
    unsafe { ffi::PyModuleDef_Init(LIBTPU_PY_MODULE_DEF.0.get()) }
}
