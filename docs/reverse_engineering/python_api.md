# `libtpu` Python Wheel & Package API Specification (`libtpu-0.0.55`)

## 1. Wheel Distribution Metadata
- **Package Name**: `libtpu`
- **Version Analyzed**: `0.0.55`
- **Wheel Archives**:
  - Standard GIL: `libtpu-0.0.55-cp311-cp311-manylinux_2_31_x86_64.whl` (146,158,654 bytes compressed, SHA-256 `42f11fcd905b03e50d555eb1abfe769a1483695a30cd80e52f7c6c86b8902abc`)
  - Free-Threaded: `libtpu-0.0.55-cp314-cp314t-manylinux_2_31_x86_64.whl` (146,159,571 bytes compressed, SHA-256 `8dd7c36fe5a684ab8ac13bf1ca4452035bdaa54928896f7e92962d4db02887b4`)
- **Supported Python ABIs**: `cp311`, `cp312`, `cp313`, `cp314`, `cp314t` (free-threaded), `cp315`, `cp315t` (free-threaded)

## 2. Packaged Files (`RECORD`)
| File Path | Size (Bytes) | SHA-256 Digest (Hex) | Purpose |
| :--- | ---: | :--- | :--- |
| `libtpu/__init__.py` | 1,939 | — | Python entrypoint, `TPU_LIBRARY_PATH` auto-configurator, and `_has_tcmalloc` / `_suggest_tcmalloc_preload` helpers |
| `libtpu/libtpu.so` | 477,323,520 | `b9450617b45e9e0939d82199cb2e660d49d9ea4bd57ff357502ee8eb09cd1f1d` | Primary ELF64 shared library exporting PJRT (`v0.120`), TfTpu, TpuTopology, TpuProfiler, TpuEmbeddingEngine, and LibtpuSdk C APIs |
| `libtpu/sdk.so` (GIL) | 38,129,344 | `f5009076d148c32be60495945e1a3724963a730f842aec620dc48f378b5163c9` | Standard-GIL C++/Python SDK shared library |
| `libtpu/sdk.so` (`cp314t`/`cp315t`) | 38,134,304 | `cc4c90043a916bfe1dd51cc07f399dbf277307d30f31eae42200e7bf4aba0252` | Free-threaded PEP 703 (`Py_MOD_GIL_NOT_USED`) C++/Python SDK shared library |
| `libtpu/LICENSE` | 298 | — | License notice |
| `libtpu/THIRD_PARTY_NOTICES.txt` | 813,136 | — | Open-source attributions for `libtpu.so` |
| `libtpu/SDK_THIRD_PARTY_NOTICES.txt` | 243,577 | — | Open-source attributions for `sdk.so` |
| `libtpu-0.0.55.dist-info/METADATA` | 2,061 | — | Wheel package metadata |
| `libtpu-0.0.55.dist-info/WHEEL` | 113 | — | Wheel build tags |
| `libtpu-0.0.55.dist-info/top_level.txt` | 7 | — | Top-level module name (`libtpu`) |

## 3. Exact `libtpu/__init__.py` Behavior
1. **`__version__: str`**:
   - Populated via `importlib.metadata.version(__name__)` (with fallback in `libtpu-rs` when running from an unpacked source tree).
2. **`get_library_path() -> str`**:
   - Returns `os.path.join(os.path.dirname(__file__), 'libtpu.so')`.
3. **`configure_library_path() -> str`**:
   - Checks `if not os.environ.get('TPU_LIBRARY_PATH'): os.environ['TPU_LIBRARY_PATH'] = get_library_path()`.
   - Invoked automatically upon `import libtpu`.
4. **`set_init_args(args: Sequence[str]) -> None` & `get_init_args() -> list[str]`**:
   - Configures and retrieves `LIBTPU_INIT_ARGS` flags and synchronizes them with `TfTpu_Initialize`.
5. **`_has_tcmalloc() -> bool` & `_suggest_tcmalloc_preload() -> None` (`0.0.55`)**:
   - Inspects `/proc/self/maps` on Linux for `\blibtcmalloc[._-]` and, when absent and `sys.stderr is not None`, writes `'Tip: For better libtpu host performance, consider installing google-perftools and preloading libtcmalloc via LD_PRELOAD.\n'` directly to `sys.stderr` (dropping `warnings.warn` so `-Werror` runs never fail).

## 4. `libtpu/sdk.so` (`PyInit_sdk`) Nanobind Submodule Hierarchy
Disassembly of `PyInit_sdk` (`0x00ad84b8`) and its submodule constructors (`BuildDebugSubModule`, `BuildDiagnosticsSubModule`, `BuildSliceSubModule`, `BuildTpuMonitoringSubModule`, `BuildTpuzSubModule`) in `libtpu/sdk.so` reveals the exact Python API of `libtpu.sdk`:

1. **`libtpu.sdk.slice`**:
   - `ChipCoordinates(hostname: str, chip_index: int, coordinates: Sequence[int])`:
     - `.hostname: str` — Name of the TPU host.
     - `.chip_index: int` — Index of the chip on the tray within a TPU host.
     - `.coordinates: list[int]` — Cartesian coordinates `[x, y, z]` of the TPU chip within the TPU slice.
   - `get_chip_coordinates() -> list[ChipCoordinates]` — Returns chip coordinate records for all TPU chips on the host.
2. **`libtpu.sdk.tpumonitoring`**:
   - `LibtpuSdkMetric(description: str, data: Sequence[str])`:
     - `.help() -> str` — Returns the human-readable metric description.
     - `.data() -> list[str]` — Returns the metric value strings across cores/devices.
   - `list_supported_metrics() -> list[str]` — Lists all supported telemetry metric names.
   - `get_metric(metric_name: str) -> LibtpuSdkMetric` — Queries a telemetry metric by name via `LibtpuSdk_GetMetric`, `LibtpuSdk_GetMetricDescription`, and `LibtpuSdk_GetMetricValues`.
3. **`libtpu.sdk.tpuz`**:
   - `get_core_state_summary(include_hlo_info: bool = False) -> str` — Queries `LibtpuSdk_GetRuntimeStatus` and `LibtpuSdk_RuntimeStatus_GetCoreStateSummary`.
4. **`libtpu.sdk.debug`**:
   - `register_debug_callback(cb: Callable[..., None]) -> int` — Registers a debug callback via `LibtpuSdk_RegisterDebugCallback` and returns `callback_id`.
   - `unregister_debug_callback(callback_id: int) -> None` — Unregisters `callback_id` via `LibtpuSdk_UnregisterDebugCallback`.
   - `_trigger_debug_callback_for_test(...) -> None` — Triggers registered debug callbacks for testing (expanded in `0.0.54`–`0.0.55` with `is_megascale_error_digest: bool = False` and `is_megascale_error_digest_sparse: bool = False` emitting `MegascaleErrorDigestEvent` diagnostics).
5. **`libtpu.sdk.diagnostics`**:
   - `read_compiler_metadata(path: str) -> dict[str, object]` — Reads a `CompilerMetadata` (`platforms_deepsea.jellyfish.xdb.CompilerMetadata`) binary proto from disk and returns a sanitized dictionary with `program_id`, `replica_count`, `num_cores_per_replica`, `is_haltless`, `executable_size`, `optimized_hlo_instruction_count`, `module_name`, and `executable_fingerprint`.
   - `read_stall_summaries(path: str) -> dict[str, object]` — Reads an `AllCoreStateSummaries` (`libtpu.sdk.tpu_telemetry.AllCoreStateSummaries`) binary proto from disk and returns a dictionary with per-core sequencer state (`core_states`) and optional `artifact_metadata`.
   - `read_core_dump(path: str) -> dict[str, object]` — Reads and sanitizes a TPU `CoreDump` (`asic_sw.CoreDump`) from a Riegeli or binary protobuf file, returning a dictionary with sanitized `machine_info`, `timestamps`, `hardware`, `core_states`, and `analyzer_reports`.
