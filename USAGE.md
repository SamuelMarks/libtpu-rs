# `libtpu-rs` Usage & Integration Guide

`libtpu-rs` is a clean-room, pure-Rust drop-in replacement for the Google Cloud TPU runtime library (`libtpu` v0.0.55). It exports the exact C11 binary ABI expected by OpenXLA PJRT (`GetPjrtApi` v0.120 + `PJRT_TPU_LIBRARY_PATH` external proxy + 18 chained TPU extensions), the TPU monitoring SDK (`GetLibtpuSdkApi`, including `0.0.55` `MegascaleErrorDigestEvent`), TensorFlow `NextPluggableDevice` & `StreamExecutor` TPU symbols (`TFNPD_InitPlugin`, `TfTpu_*`, `TpuDriver_*`, `TpuProfiler_*`, `TpuEmbeddingEngine_*`), a zero-exception C++20 RAII + `Result<T>` SDK, `PyO3` (`abi3-py39` + PEP 703 `cp314t`/`cp315t` free-threaded + `Pyodide` `wasm32-unknown-emscripten`) native Python extensions (`libtpu._C` and `libtpu/sdk.so`) with unified `SharedTpuRuntimeState` telemetry and zero-copy NumPy / PEP 3118 / DLPack interop, and dedicated leaf crates for cross-platform `wgpu` GPUs (`Metal`, `Vulkan`, `DirectX 12`, Browser `WebGPU` + `WGSL`), Browser JS/TS (`wasm-bindgen` zero-header `+simd128` + opt-in `SharedArrayBuffer` workers in `1.56 MiB` Brotli-11 `.wasm.br`), and `WASI` (`wasm32-wasip1`/`wasm32-wasip2`).

On non-TPU hosts (and under `--tpu_driver_mode=pci_attached_cpu`, or `--tpu_driver_mode=auto` whenever physical `ContinuationEngine` attach is unavailable), tensor computation in `libtpu-rs` executes on the **multi-core host CPU SIMD runtime** (`ComputeExecutionProvenance::HostCpuSimdRuntime`: `32×32×32` `AMX-BF16`, `AVX-512_BF16`, `AVX2+FMA`, Apple AMX / ARMv8.6 `8×16` `BFMMLA`, `NEON`, and `FP8`/`MXFP4` LUTs), on cross-platform GPUs & browsers via **`wgpu` / `WebGPU` (`WGSL`) & `WasmSimd128`** (`ComputeExecutionProvenance::WgpuComputeShader`), or via loop-safe **`PJRT_TPU_LIBRARY_PATH`** delegation to an external PJRT library (`ComputeExecutionProvenance::ExternalPjrtPluginProxy`). On Linux hosts with PCIe `0x1ae0` TPU devices (`/dev/vfio/*` `BAR0` `4 GiB` + `BAR4` `16 MiB` SR-IOV VF `VfFirmwareQueue` on `v5e`/`v5p`/`v6e`, `/dev/accel*` `BAR0` `64 MiB` + `BAR2` `2 GiB` `PxcUhiDriver` on `v4`, paired with `ContinuationEngine` + `silicon_emitter` currently in active Cloud TPU silicon verification with zero external private-key firmware blobs required), `libtpu-rs` reports PCIe device attachment (`PciDeviceAttachmentKind`) orthogonally from compute provenance (`ComputeExecutionProvenance`), and setting **`LIBTPU_REQUIRE_REAL_HARDWARE=1`** (or `--tpu_driver_mode=hardware`) **fails fast** whenever verified physical `TensorCore`/`MXU` compute is unavailable — never silently falling back to host CPU threads. This architecture:

0. **Opens up less-supported and unsupported CPU ecosystems (like `XLA:CPU`)** to native Pallas Mosaic (`interpret=False`) kernels, `BF16` / `FP8` / `TPU7x` `MXFP4` contractions, `SparseCore` embeddings, and GPU/TPU-centric stacks (`SGLang-JAX`, `SGLang-TorchTPU`, `vLLM-JAX` / `tpu-inference`, `vLLM-TorchTPU`, `MaxText`, `Tokamax`, `TorchTPU`, `TPUStrategy`) with zero upstream code changes; and
1. **Enables local & CI testing and simulation of TPU-specific code, compiler optimisations, 2D/3D torus sharding, and distribution** without waiting on expensive or quota-constrained real Cloud TPUs *(complementing, rather than replacing, real Cloud TPU silicon; see [`BENCHMARKS.md`](BENCHMARKS.md) and [`IMPLEMENTATION_DETAILS.md`](IMPLEMENTATION_DETAILS.md))*.

---

## Table of Contents

1. [Building from Source](#1-building-from-source)
2. [Environment Variables & Runtime Flags](#2-environment-variables--runtime-flags)
3. [Drop-In Integration with JAX & OpenXLA](#3-drop-in-integration-with-jax--openxla)
4. [Python SDK, Zero-Copy DLPack/NumPy & `libtpu.sdk`](#4-python-sdk-zero-copy-dlpacknumpy--libtpusdk)
5. [Rust Core API (`libtpu-core`)](#5-rust-core-api-libtpu-core)
6. [C11 ABI (`libtpu.h`)](#6-c11-abi-libtpuh)
7. [C++20 Zero-Exception RAII & `Result<T>` SDK (`libtpu.hpp`)](#7-c20-zero-exception-raii--resultt-sdk-libtpuhpp)
8. [Web (`WebGPU` + `WGSL`, JS/TS SDK, `Pyodide`, `WASI`) & Native `wgpu` GPUs](#8-web-webgpu--wgsl-jsts-sdk-pyodide-wasi--native-wgpu-gpus)
9. [Supported Cloud TPU Generations (`v2` – `v7x`)](#9-supported-cloud-tpu-generations-v2--v7x)
10. [Diagnostics, CSR Inspection & Verification](#10-diagnostics-csr-inspection--verification)

---

## 1. Building from Source

### Prerequisites

- **Rust**: Toolchain supporting Rust 2024 edition (`rustc >= 1.85`; nightly + `cargo-llvm-cov` only required for branch coverage reports).
- **Python** *(for Python wheel, SDK, and JAX integration)*: Python `>= 3.9` (`abi3-py39` standard wheels + `3.14t`/`3.15t` free-threaded wheels via `maturin`), `numpy`, `ml_dtypes`, `pytest`, `ruff`, `mypy`.
- **C/C++** *(optional, for C11/C++20 SDK)*: `cmake >= 3.20`, C11 & C++20 compiler (`clang` / `clang++`), and `doxygen`.

### Unified Cross-Platform Build & Test Runner ([`Makefile`](Makefile) / [`make.bat`](make.bat))

[`Makefile`](Makefile) (macOS / Linux) and [`make.bat`](make.bat) (Windows Batch, 1:1 target parity) wrap the Rust workspace, C11/C++20 CMake SDK, WebAssembly/WebGPU bundle, drop-in Python wheel, and 8-stage verification pipeline:

```bash
make build              # Build 17-crate Rust workspace, C11/C++20 SDK, and WebAssembly bundle
make build_production   # Build stripped release binaries, Release C++20 SDK, WASM, and wheel
make test               # Run all local Rust, Python, and C11/C++20 test suites
make check              # Run unified 8-stage pre-commit verification pipeline (--check)
```

*(On Windows `cmd.exe`, substitute `make.bat <target>`, e.g., `make.bat build` and `make.bat check`.)*

### Build the Shared & Static Libraries (`libtpu.so` / `libtpu.dylib` / `tpu.dll` / `libtpu.a`)

```bash
cargo build --release -p libtpu-c-api -p libtpu-py
```

### Build & Test the C11 / C++20 SDK (`libtpu_cpp`)

`cpp/src/CMakeLists.txt` auto-discovers `target/debug/libtpu.dylib` (`libtpu.so` on Linux, `tpu.dll.lib` on Windows; falling back to `target/debug/libtpu.a`). When linking explicitly against a `--release` static archive, pass `-DLIBTPU_RUST_STATICLIB`:

```bash
cmake -B cpp/build -S cpp -DLIBTPU_RUST_STATICLIB="$PWD/target/release/libtpu.a"
cmake --build cpp/build
ctest --test-dir cpp/build --output-on-failure
```

### Build & Install the Drop-In Python Wheel

`pyproject.toml` uses `scripts.maturin_backend` to bundle `libtpu._C`, `libtpu/sdk.so` (`PyInit_sdk`), and `libtpu/libtpu.so` (or `.dylib` / `.dll`) into a single PEP 517 wheel at the exact paths expected by `jax` and `torch_xla`:

```bash
pip install .
```

---

## 2. Environment Variables & Runtime Flags

`libtpu-rs` parses the same environment variables and `LIBTPU_INIT_ARGS` flags as Google's `libtpu` (validated against the typed `TpuCompilationEnvironmentProto` and MegaScale schema definitions):

| Environment Variable | Default | Description |
| :--- | :--- | :--- |
| `TPU_LIBRARY_PATH` | Auto-detected | Explicit path to `libtpu.so` / `libtpu.dylib` / `tpu.dll` consumed by JAX, TorchTPU, and XLA. |
| `PJRT_TPU_LIBRARY_PATH` | Unset | `0.0.55` external PJRT plugin proxy path inspected by `GetPjrtApi()` (`ComputeExecutionProvenance::ExternalPjrtPluginProxy`); guarded via `(st_dev, st_ino)` inode identity against recursive self-`dlopen` loops. |
| `LIBTPU_REQUIRE_REAL_HARDWARE` | `"0"` | When set to `"1"` (equivalent to `--tpu_driver_mode=hardware`), activates `PhysicalSiliconStrict` fail-fast mode: forbids host-CPU execution (`TpuCoreVmState` / `GemmWorkerPool`) and returns `LibTpuError::RealHardwareComputeUnavailable` if physical `TensorCore`/`MXU` silicon compute is unavailable. |
| `LIBTPU_HIB_FIRMWARE_PATH` | Unset | Optional filesystem path to a vendor-signed bare-metal HIB management-controller firmware manifest inspected by `LinuxDeviceHal` (falls back to `/lib/firmware/google/`). |
| `TF_NEXT_PLUGGABLE_DEVICE_LIBRARY_PATH` | `TPU_LIBRARY_PATH` | Shared library path loaded by TensorFlow `NextPluggableDevice` (`TFNPD_InitPlugin`). |
| `PJRT_NAMES_AND_LIBRARY_PATHS` | `tpu:<path>` | OpenXLA PJRT plugin registration mapping (`<platform>:<library_path>`). |
| `LIBTPU_WARN_TCMALLOC` | `"0"` | When set to `"1"` on Linux, `libtpu._suggest_tcmalloc_preload()` writes `0.0.55`'s `-Werror`-safe tip directly to `sys.stderr` if `libtcmalloc` is absent from `/proc/self/maps`. |
| `LIBTPU_INIT_ARGS` | `""` | Space-separated `--flag=value` flags (including `--tpu_generation`, `--tpu_chips_per_host_bounds` / `--chips_per_host`, `--tpu_host_bounds` / `--host_bounds`, `--tpu_driver_mode={hardware,auto,pci_attached_cpu,simulated}`, `--xla_tpu_host_isa={scalar_portable,aarch64_neon,aarch64_neon_bf16,x86_avx2_fma,x86_avx512_fma,x86_avx512_bf16,x86_avx512_fp16_fp8,x86_amx_bf16,wasm32_simd128}`, `--xla_tpu_wgsl_mode={auto,fused_kernels,raw_vliw_vm,wasm_simd128}`, `--xla_tpu_wgpu_power={high_performance,low_power}`, `--xla_tpu_emulated_hbm_limit_mib=<MiB>`, `--xla_tpu_virtual_chip_threads={auto,<N>}`, `--xla_tpu_hw_dispatch={auto,true,false}`, `--xla_tpu_disable_dead_output_elision={false,true}`, `--xla_tpu_enable_pure_output_memoization={false,true}` [default `false`], `--xla_tpu_hw_timeout_ms=<ms>`, and `--xla_tpu_*`). |
| `TPU_ACCELERATOR_TYPE` | Auto / `"v5e"` | Target generation (`v2`, `v3`, `v4`, `v4lite`, `v5e`/`v5lite`, `v5p`, `v6e`/`trillium`, `v7x`/`tpu7x`/`ironwood`); auto-detected from Linux `sysfs`/`TPU_ENV` when `0x1ae0` hardware is present. |
| `TPU_CHIPS_PER_HOST_BOUNDS` | `"2,2,1"` | 3D torus chip mesh dimensions per host (`X,Y,Z` or `XxYxZ`). |
| `TPU_HOST_BOUNDS` | `"1,1,1"` | Global 3D host mesh dimensions across the slice (`X,Y,Z`). |
| `TPU_WORKER_ID` | `"0"` | Zero-based worker process index in multi-host slices. |
| `TPU_VISIBLE_DEVICES` | All chips | Comma-separated logical device indices visible to the current process (e.g., `"0,1"`). |
| `TPU_MEGACORE` | Auto | Controls unified Megacore / Megachip HBM addressing (`"true"`/`"megacore"` vs. `"false"`/`"split"`) on Megacore TPU generations (`v4`, `v5p`, `v7x`). |
| `TPU_PREMAPPED_BUFFER_SIZE` | `67108864` | Host pinned / premapped DMA staging buffer size in bytes (`64 MiB` default). |
| `TPU_PREMAPPED_BUFFER_PARTITION_COUNT` | `"4"` | Number of host premapped DMA staging ring partitions (`1..=64`). |
| `TPU_PREMAPPED_BUFFER_TRANSFER_THRESHOLD_BYTES` | `16777216` | Byte threshold (`>= 4096`, `16 MiB` default) above which H2D/D2H transfers use direct zero-copy IOMMU page pinning. |
| `MEGASCALE_NUM_SLICES` | `"1"` | Number of DCN-connected TPU slices for MegaScale collectives. |
| `MEGASCALE_SLICE_ID` | `"0"` | Zero-based MegaScale slice identifier for this worker. |
| `LIBTPU_PJRT_API_MINOR_VERSION` | Auto (`120`) | Optional PJRT minor-version override (`-1..=256`); advertises `v0.120` by default while negotiating `v0.54..=v0.120` seamlessly. |
| `LIBTPU_TRACE_PJRT` | Unset | When set to any value, traces every PJRT C-API vtable call to `stderr`. |

### 2.1 Execution Driver Modes, Benchmark Integrity Flags & Provenance Semantics

- **`LIBTPU_REQUIRE_REAL_HARDWARE=1` / `--tpu_driver_mode=hardware` (`PhysicalSiliconStrict`)**: Requires verified physical TPU `TensorCore`/`MXU` execution over SR-IOV VF `VfFirmwareQueue` / BAR2 `PxcUhiDriver` + `ContinuationEngine` (or explicit `PJRT_TPU_LIBRARY_PATH` external delegation). Never silently falls back to host CPU threads — returns a structured `LibTpuError` (`PJRT_Error_Code_UNAVAILABLE`) immediately if PCIe `0x1ae0` hardware is absent or physical silicon queue/continuation execution fails.
- **`--tpu_driver_mode=auto` (Default)**: Attaches `/dev/vfio/*` (`BAR0` `4 GiB` + `BAR4` `16 MiB`) or `/dev/accel*` (`BAR0` `64 MiB` + `BAR2` `2 GiB`) when available and runs tensor compute on the multi-core host CPU SIMD runtime (`ComputeExecutionProvenance::HostCpuSimdRuntime`) whenever physical `TensorCore` dispatch is gated or offline.
- **`--tpu_driver_mode=pci_attached_cpu` (`PciAttachedHostCpu`)**: Exercises real Linux `/dev/vfio/*` and `/dev/accel*` device leasing, BAR MMIO probing, and IOMMU page pinning while intentionally running tensor compute on the host CPU SIMD runtime (`ComputeExecutionProvenance::HostCpuSimdRuntime`).
- **`--tpu_driver_mode=simulated` (`VirtualEmulatorOnly`)**: Pure offline software emulator (`SimulatedTpuHal`) bypassing Linux `sysfs`/`/dev` hardware discovery.
- **`--xla_tpu_enable_pure_output_memoization={false,true}` (Default `false`)**: Pure-output lineage memoization (`OutputMemoizationPolicy`) is **disabled by default** (`Disabled`) so warm `Execute` benchmarks always execute real kernels; when explicitly opted in (`true`), memoized cache hits record `0` compute FLOPs.
- **`--xla_tpu_disable_dead_output_elision=true`**: Disables compile-time prefix-slice (`[:k, :k]`) and `SlicedDiagonalDotPass` (`jnp.diag(...)[:k]`) sub-output elision so full dense matrices are materialized end-to-end.

---

## 3. Drop-In Integration with JAX & OpenXLA

```python
import libtpu

# Configure TPU_LIBRARY_PATH and PJRT_NAMES_AND_LIBRARY_PATHS automatically (pass for_jax=True to also negotiate legacy jaxlib <= 0.4)
lib_path = libtpu.configure_library_path(for_jax=True)
libtpu.set_init_args("--tpu_generation=v6e", "--tpu_chips_per_host_bounds=2,2,1")

import jax
import jax.numpy as jnp

tpu_devs = jax.devices("tpu")
print("TPU devices:", tpu_devs)


# Standard JAX transformations: jit, grad, vmap, scan, shard_map, pallas_call, profiler
@jax.jit
def block_step(x: jax.Array, w: jax.Array) -> jax.Array:
    return jax.nn.relu(jnp.matmul(x, w))


x = jax.device_put(jnp.ones((4, 4), dtype=jnp.bfloat16), tpu_devs[0])
w = jax.device_put(jnp.eye(4, dtype=jnp.bfloat16) * 2.0, tpu_devs[0])
print(block_step(x, w))
```

See [`python/tests/test_jax_integration.py`](python/tests/test_jax_integration.py) for complete live JAX tests, and run the first-class multi-framework showcase examples directly from the repository root:

```bash
# 1. JAX (0.12.2+): Shardy shard_map BF16 SwiGLU Transformer + Pallas Mosaic 0.0.55 kernel + XPlane profiler
python3 examples/jax_tpu_showcase.py --steps 4 --batch-size 8 --hidden-dim 32 --json

# 2. TensorFlow (2.22.1 / TPUStrategy): distributed @tf.function(jit_compile=True) + SparseCore + TpuProfiler
python3 examples/tensorflow_tpu_showcase.py --steps 4 --batch-size 8 --hidden-dim 32 --json

# 3. PyTorch (2.15.0 + TorchTPU 0.3.0): eager torch.device("tpu") + strided H2D + torch.compile(backend="tpu") + DLPack
python3 examples/torchtpu_showcase.py --steps 4 --batch-size 8 --hidden-dim 32 --json

# 4. Cross-Framework Zero-Copy DLPack & Serialized 0.0.55 AOT PJRT Executable Interop
python3 examples/multi_framework_dlpack_interop.py --steps 3 --batch-size 4 --hidden-dim 16 --json

# 5. Pure-Rust PJRT_Api v0.120 + PJRT_AbiVersion_Extension (0.0.55 / v168) + LibtpuSdk_Api Showcase
cargo run -p libtpu-c-api --example pjrt_v0120_showcase
```

### 3.1 Pre-Quota TPU Testing & Zero-Code Drop-In CPU / Apple Silicon Acceleration

Because `libtpu-rs` exports Google's upstream `libtpu` C ABI (`GetPjrtApi` `v0.120` + `18` extensions + `TFNPD_InitPlugin`), `python -m libtpu` lets you retrofit unmodified TPU frameworks and GPU/TPU-only serving engines onto `macOS arm64` (Apple Silicon), `Linux aarch64` (Graviton/Grace), `Linux x86_64`, and `Windows x86_64` with zero upstream code changes:

#### 1. `SGLang-JAX` & `SGLang-TorchTPU`

```bash
# POSIX sh / zsh / bash — configure 4-chip virtual v6e mesh and launch unmodified SGLang-JAX
eval "$(python3 -m libtpu --print-env --for=sglang-jax --generation=v6e --topology=2,2,1)"
python3 -m sgl_jax.launch_server --model-path meta-llama/Llama-3.2-1B --tp-size 4

# Or wrap SGLang-TorchTPU directly via --exec on arm64 Linux, macOS, or Windows
python3 -m libtpu --for=sglang-torchtpu --generation=v6e --topology=2,2,1 --exec -- python3 -m sglang.launch_server --device tpu
```

#### 2. `vLLM-JAX` (`tpu-inference`) & `vLLM-TorchTPU`

```bash
# Enable native Pallas Ragged Paged Attention (interpret=False) & virtual multi-chip TP
eval "$(python3 -m libtpu --print-env --for=vllm-jax --generation=v6e --topology=2,2,1)"

# Run the standalone RadixCache + 4-chip TP prefill + Pallas paged-KV decode showcase locally
python3 examples/llm_serving_tpu_showcase.py --steps 4 --batch-size 4 --hidden-dim 32 --json
```

#### 3. `MaxText`, `Tunix` (RL/GRPO/SFT) & `Tokamax` Pallas Mosaic Kernels (+ Pre-Quota HBM OOM Checks)

```bash
# Cap emulated per-chip HBM to 16 GiB (v5e) or any custom MiB budget to catch TPU OOMs locally
eval "$(python3 -m libtpu --print-env --for=maxtext --generation=v5e --topology=2,2,1 --emulated-hbm-limit-mib=16384)"

# Inspect detected host SIMD ISA (e.g. aarch64_neon_bf16 / x86_amx_bf16), sub-team threads, and HBM caps (human-readable or --info-json; also accepts --host-isa and --virtual-chip-threads)
python3 -m libtpu --info
python3 -m libtpu --info-json
```

#### 4. `Keras 3` & `KerasHub` (`DeviceMesh` + `ModelParallel` `bfloat16`)

```bash
eval "$(python3 -m libtpu --print-env --for=keras --generation=v6e --topology=2,2,1)"
python3 examples/keras_tpu_showcase.py --steps 4 --batch-size 8 --hidden-dim 32 --json
```

#### 5. Cross-Platform `JAX`, `PyTorch + TorchTPU`, and `TensorFlow TPUStrategy` / `TPUEmbedding`

```powershell
# Windows PowerShell (also supports --shell=cmd, --shell=fish, and --shell=json)
Invoke-Expression (python -m libtpu --print-env --for=tensorflow --generation=v6e --topology=2,2,1 --shell=powershell)
```

```python
import libtpu
from libtpu.sdk import diagnostics

# Programmatic Python bootstrap + live host SIMD & PackedPanelCache capability snapshot
libtpu.configure_library_path(for_jax=True, for_keras=True, generation="v6e", topology="2,2,1")
print(diagnostics.get_host_simd_capabilities())
```

---

## 4. Python SDK, Zero-Copy DLPack/NumPy & `libtpu.sdk`

### 4.1 `TpuClient`, Zero-Copy `DLPack` / `NumPy` (`ml_dtypes`), Compilation & Profiling

```python
import ml_dtypes
import numpy as np
import libtpu

STABLEHLO_ADD = """
module @jit_add {
  func.func public @main(
    %arg0: tensor<4xf32>,
    %arg1: tensor<4xf32>
  ) -> tensor<4xf32> {
    %0 = stablehlo.add %arg0, %arg1 : tensor<4xf32>
    return %0 : tensor<4xf32>
  }
}
"""

with libtpu.TpuClient() as client:
    print("Topology:", client.topology().platform_version(), "Devices:", len(client.devices()))

    # Upload NumPy arrays onto logical device 0 (float32, ml_dtypes.bfloat16, float8_e4m3fn, int4)
    arr0 = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float32)
    arr1 = np.array([1.5, 2.5, 3.5, 4.5], dtype=np.float32)
    with client.buffer_from_numpy(0, arr0) as b0, client.buffer_from_numpy(0, arr1) as b1:
        # Zero-copy PEP 3118 memoryview, __array_interface__, and DLPack round-trip
        with libtpu.from_dlpack(b0, client=client) as dlpack_view:
            assert np.allclose(dlpack_view.to_numpy(), arr0)

        # bfloat16 interop via ml_dtypes
        with client.buffer_from_numpy(0, arr0.astype(ml_dtypes.bfloat16)) as bf16_buf:
            assert bf16_buf.dtype() == libtpu.DataType.BF16

        # Compile StableHLO MLIR, execute on TPU device 0, and read back
        with client.compile(STABLEHLO_ADD, fmt="mlir") as exe:
            print("SHA-256 Fingerprint:", exe.fingerprint(), "FLOPs:", exe.flops())
            with exe.execute(0, [b0, b1]) as out:
                print("Result:", out.to_numpy())  # [11.5, 22.5, 33.5, 44.5]

    # Collect wire-compatible XSpace protobuf trace
    with libtpu.TpuProfiler() as prof:
        prof.start()
        prof.stop()
        xspace_pb = prof.collect_data()
        print("Captured XSpace bytes:", len(xspace_pb))
```

### 4.2 Monitoring, Slice Coordinates, Diagnostics & Debug Callbacks (`libtpu.sdk`)

```python
import libtpu
from libtpu.sdk import debug, diagnostics, slice as sdk_slice, tpumonitoring, tpuz

# Native PyO3 module inspection (libtpu._C & libtpu/sdk.so)
c_ext = libtpu.load_native_c_module()
print("Embedded protodesc_cold schemas:", c_ext.protodesc_cold_count())  # 739

# Runtime metrics (HBM usage, TensorCore duty cycle, ICI bandwidth, DMA throughput)
for name in tpumonitoring.list_supported_metrics():
    m = tpumonitoring.get_metric(name)
    print(f"{name}: {m.data()} ({m.description()})")

# 3D torus coordinates & core state summary
print("Host:", sdk_slice.get_host_name(), "Chips:", len(sdk_slice.get_chip_coordinates()))
print("Core summary:", tpuz.get_core_state_summary())
print("Schema preview:", diagnostics.emit_proto_schema("xla.TileProto").splitlines()[0])

# Orthogonal PCIe attachment vs. actual tensor compute provenance inspection
print("PCIe attachment:", diagnostics.query_pci_attachment())
print("Compute provenance (dev 0):", diagnostics.query_compute_provenance(device_id=0))

# Hardware diagnostics & real CSR lookup
csr_offset = libtpu.lookup_csr_by_path("pxc_tc_0_tcs_core_state.PC")
cb_id = debug.register_debug_callback(lambda: print("TPU debug callback invoked"))
debug.unregister_debug_callback(cb_id)
```

---

## 5. Rust Core API (`libtpu-core`)

```rust
use libtpu_core::config::TpuInitConfig;
use libtpu_core::error::LibTpuResult;
use libtpu_core::pjrt::PjrtCoreClient;
use libtpu_core::types::{DeviceId, ElementType, MemorySpaceId, Shape};

/// Compiles and executes a StableHLO vector addition program on `LinuxDeviceHal`.
pub fn run_vector_add() -> LibTpuResult<Vec<f32>> {
    let mut cfg = TpuInitConfig::default();
    cfg.apply_init_args("--tpu_generation=v6e --tpu_chips_per_host_bounds=1,1,1")?;

    let client = PjrtCoreClient::from_config(&cfg);
    let shape = Shape::new(ElementType::F32, vec![4], None, None)?;

    let lhs_bytes: Vec<u8> = [1.0_f32, 2.0, 3.0, 4.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let rhs_bytes: Vec<u8> = [10.0_f32, 20.0, 30.0, 40.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();

    let b0 = client.buffer_from_host(DeviceId(0), shape.clone(), &lhs_bytes)?;
    let b1 = client.buffer_from_host(DeviceId(0), shape, &rhs_bytes)?;

    let mlir = br"
      module @add {
        func.func public @main(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
          %0 = stablehlo.add %a, %b : tensor<4xf32>
          return %0 : tensor<4xf32>
        }
      }
    ";

    let loaded = client.compile_and_load("mlir", mlir, b"")?;
    let outputs = loaded.execute_on_device(DeviceId(0), MemorySpaceId(0), &[&b0, &b1])?;
    let raw = outputs
        .first()
        .map(|buf| buf.to_host_bytes())
        .transpose()?
        .unwrap_or_default();

    Ok(raw
        .chunks_exact(4)
        .map(|c| {
            let mut arr = [0_u8; 4];
            arr.copy_from_slice(c);
            f32::from_le_bytes(arr)
        })
        .collect())
}
```

---

## 6. C11 ABI (`libtpu.h`)

`cpp/src/libtpu.h` compiles cleanly under `-std=c11 -Wall -Wextra -Wpedantic -Wconversion -Werror` (verified in `cpp/tests/test_libtpu_c11.c`):

```c
#include "libtpu.h"
#include <stddef.h>

int verify_pjrt_c11_lifecycle(void) {
  const PJRT_Api *api = GetPjrtApi();
  PJRT_Plugin_Initialize_Args init_args = {
      sizeof(PJRT_Plugin_Initialize_Args),
      NULL,
  };
  if (api->pjrt_plugin_initialize(&init_args) != NULL) {
    return 1;
  }

  PJRT_Client_Create_Args create_args = {
      sizeof(PJRT_Client_Create_Args),
      NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
  };
  if (api->pjrt_client_create(&create_args) != NULL) {
    return 2;
  }

  uint8_t pci_attachment = 0;     /* 0=OfflineUnattached, 1=LinuxVfioPci, 2=LinuxGasketAccel */
  uint8_t compute_provenance = 0; /* 0=HostCpuSimdRuntime, 1=Wgpu, 2=Proxy, 3=PhysicalAsic */
  (void)libtpu_rs_query_pci_attachment(create_args.client, &pci_attachment);
  (void)libtpu_rs_query_compute_provenance(create_args.client, 0U, &compute_provenance);

  PJRT_Client_Destroy_Args destroy_args = {
      sizeof(PJRT_Client_Destroy_Args),
      NULL,
      create_args.client,
  };
  return api->pjrt_client_destroy(&destroy_args) == NULL ? 0 : 3;
}
```

- **OpenXLA PJRT v0.120 (`GetPjrtApi()`)**:
  - `PJRT_Api` (`1,144` bytes on 64-bit / `576` bytes on 32-bit `wasm32`, 138 function pointers).
  - All **18 chained TPU extensions**:
    1. `PJRT_FFI_Extension` (`ext_type = 5`, `48` B)
    2. `PJRT_XlaTransform_Extension` (`ext_type = 24`, `56` B)
    3. `PJRT_HostMemoryAllocator_Extension` (`ext_type = 23`, `32` B)
    4. `PJRT_MultiSlice_Extension` (`ext_type = 22`, `64` B)
    5. `PJRT_Collectives_Extension` (`ext_type = 21`, `96` B)
    6. `PJRT_AbiVersion_Extension` (`ext_type = 20`, `120` B)
    7. `PJRT_Shardings_Extension` (`ext_type = 19`, `40` B)
    8. `PJRT_Megascale_Extension` (`ext_type = 18`, `288` B)
    9. `PJRT_TpuExecutable_Extension` (`ext_type = 17`, `96` B)
    10. `PJRT_TpuTopology_Extension` (`ext_type = 16`, `280` B)
    11. `PJRT_Callback_Extension` (`ext_type = 14`, `40` B)
    12. `PJRT_PhaseCompile_Extension` (`ext_type = 9`, `192` B)
    13. `PJRT_CrossHostTransfers_Extension` (`ext_type = 12`, `56` B)
    14. `PJRT_ExecutableMetadata_Extension` (`ext_type = 13`, `40` B)
    15. `PJRT_MemoryDescriptions_Extension` (`ext_type = 6`, `40` B)
    16. `PJRT_Layouts_Extension` (`ext_type = 4`, `80` B)
    17. `PJRT_RawBuffer_Extension` (`ext_type = 8`, `80` B)
    18. `PJRT_Profiler_Extension` (`ext_type = 1`, `40` B) + `PLUGIN_Profiler_Api` (`104` B)
- **TPU SDK, Driver & Legacy TensorFlow C Symbols**: `GetLibtpuSdkApi()` (`144` B on 64-bit / `80` B on 32-bit `wasm32`, `17` slots), `TpuDriver_Open` (`TpuDriverFn`, `224` B, `28` slots), `TfTpu_*`, `TpuTopology_*`, `TpuProfiler_*`, `TpuEmbeddingEngine_*` (all `75` Google `libtpu.so` `.dynsym` exports + `3` legacy `TpuDriver_*`), and `74` ergonomic `libtpu_rs_*` C helpers (`551` exported C symbols total in `libtpu-c-api`, including `libtpu_rs_query_pci_attachment`, `libtpu_rs_query_compute_provenance`, `libtpu_rs_query_host_emulator_counters`, `libtpu_rs_query_host_simd_capabilities`, `libtpu_rs_merge_multihost_xspace`, and `libtpu_rs_lower_hlo_to_wgsl_bundle_proto`).

---

## 7. C++20 Zero-Exception RAII & `Result<T>` SDK (`libtpu.hpp`)

`cpp/src/libtpu.hpp` and `cpp/src/libtpu.cpp` build with `-std=c++20 -fno-exceptions -fno-rtti -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Werror` and provide move-only RAII wrappers (`Plugin`, `PjrtApiView`, `Client`, `TopologyDescription` / `Topology`, `Device`, `DeviceDescription`, `Memory`, `Buffer`, `RawBuffer`, `AsyncTransferManager`, `CopyToDeviceStream`, `DlPackTensor`, `Executable`, `LoadedExecutable`, `TpuExecutableInspector`, `ShardingsInspector`, `PhaseCompiler`, `XlaTransform`, `ExecuteContext`, `Event`, `CollectiveCommunicator` / `Communicator`, `MegaScaleContext` / `MegascaleContext`, `MultiSliceConfig`, `Coordinator`, `FfiCustomCallRegistry` / `FfiRegistry`, `Profiler`, `EmbeddingEngine`, `SdkClient`) plus monadic `libtpu::Result<T>`:

```cpp
#include "libtpu.hpp"
#include <cstdint>
#include <cstdio>
#include <string_view>

int main() {
  libtpu::Client client;
  if (!libtpu::Client::create(&client).is_ok()) {
    return 1;
  }
  const libtpu::PciAttachment pci_kind = client.pci_attachment();
  const libtpu::ComputeProvenance compute_kind = client.compute_provenance(0U);
  (void)pci_kind;
  (void)compute_kind;

  const int64_t dims[1] = {4};
  const float a[4] = {1.0F, 2.0F, 3.0F, 4.0F};
  const float b[4] = {5.0F, 6.0F, 7.0F, 8.0F};

  libtpu::Buffer b0;
  libtpu::Buffer b1;
  (void)client.buffer_from_host(0, libtpu::DataType::F32, dims, 1,
                                reinterpret_cast<const uint8_t *>(a),
                                sizeof(a), &b0);
  (void)client.buffer_from_host(0, libtpu::DataType::F32, dims, 1,
                                reinterpret_cast<const uint8_t *>(b),
                                sizeof(b), &b1);

  constexpr std::string_view kMlir =
      "module @m { func.func public @main(%x: tensor<4xf32>, %y: tensor<4xf32>)"
      " -> tensor<4xf32> { %0 = stablehlo.multiply %x, %y : tensor<4xf32> "
      "return %0 : tensor<4xf32> } }";

  libtpu::LoadedExecutable exec;
  if (!client.compile("mlir", kMlir, &exec).is_ok()) {
    return 2;
  }

  libtpu::Buffer out;
  if (!exec.execute_binary(0, b0, b1, &out).is_ok()) {
    return 3;
  }

  float host_out[4] = {};
  (void)out.to_host(reinterpret_cast<uint8_t *>(host_out), sizeof(host_out));

  // Zero-exception monadic Result<T> chaining
  const libtpu::Result<float> scaled =
      libtpu::Result<float>(host_out[3]).map([](const float &v) noexcept {
        return v * 2.0F;
      });
  std::printf("scaled[3] = %.1f\n", static_cast<double>(scaled.value_or(0.0F)));
  return 0;
}
```

---

## 8. Web (`WebGPU` + `WGSL`, JS/TS SDK, `Pyodide`, `WASI`) & Native `wgpu` GPUs

`libtpu-rs` runs natively in modern browsers (`WebGPU` + `WGSL` with automatic `wasm32` `simd128` fallback), cross-platform desktop/server GPUs via `wgpu` (`Metal`, `Vulkan`, `DirectX 12`), in-browser Python (`Pyodide` / JupyterLite), and `WASI` (`wasmtime`) sandboxes — retaining all **745** `.proto` schemas, **194,929** CSRs, **29** OpenXLA `ElementType`s, and **6** binary `DeepSea` VLIW codecs (`jfc`–`iwc`) + `SparseCore` `V2`/`V3`.

### 8.1 Browser JavaScript / TypeScript SDK (`crates/libtpu-web` & `examples/web_playground/`)

Build the zero-header single-threaded `+simd128` `.wasm` package (works on any static server such as `python3 -m http.server` or GitHub Pages with **no** `COOP`/`COEP` headers required):

```bash
RUSTFLAGS="-C target-feature=+simd128" wasm-pack build crates/libtpu-web --target web --release --out-dir ../../examples/web_playground/pkg
python3 -m http.server 8080 --directory examples/web_playground
```

*(For multi-worker `SharedArrayBuffer` CPU fallback parallelism on `crossOriginIsolated` origins, pass `--features wasm-threads` with `+simd128,+atomics,+bulk-memory,+mutable-globals`.)*

```typescript
import init, { LibTpuWebClient } from "./pkg/libtpu_web.js";

await init();
const client = await LibTpuWebClient.create({
  generation: "v6e",
  chipBounds: [2, 2, 1],
  wgslMode: "auto", // "auto" | "fused_kernels" | "raw_vliw_vm" | "wasm_simd128"
  powerPreference: "high_performance",
  workerThreads: 0, // 0 = zero-header single-thread; >1 uses SharedArrayBuffer when isolated
});

const exe = client.compile(`
module @trillium_webgpu {
  func.func @main(%a: tensor<4x4xbf16>, %b: tensor<4x4xbf16>) -> tensor<4x4xbf16> {
    %0 = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0]
      : (tensor<4x4xbf16>, tensor<4x4xbf16>) -> tensor<4x4xbf16>
    return %0 : tensor<4x4xbf16>
  }
}`);

console.log("Generated WGSL stages:", exe.compiledWgslStages("v6e", "fused_kernels"));
console.log("DeepSea gfc VLIW disassembly:", exe.disassembleDeepseaImem("v6e"));

const lhs = client.bufferFromFloat32(new Float32Array(16).fill(1.0), new Int32Array([4, 4]), "BF16", 0);
const rhs = client.bufferFromFloat32(new Float32Array(16).fill(2.0), new Int32Array([4, 4]), "BF16", 0);
const [out] = await client.executeAsync(exe, [lhs, rhs], new Uint32Array([0])); // donates lhs
console.log("Result:", await out.toFloat32ArrayAsync());

// Export wire-compatible XSpace trace for https://ui.perfetto.dev
const xspaceBytes = client.collectXSpaceProtobuf();
```

### 8.2 Cross-Platform Rust `wgpu` GPU Backend (`crates/libtpu-wgpu` — Metal, Vulkan, DX12)

```rust
use std::sync::Arc;
use libtpu_core::compiler::CompiledProgram;
use libtpu_core::config::TpuInitConfig;
use libtpu_core::hal::TpuHal as _;
use libtpu_types::{ByteSize, DeviceId, MemoryKind, TpuGeneration, WgpuPowerPreferenceKind, WgslDispatchMode};
use libtpu_wgpu::{RealWgpuBackend, WgpuRuntimePort, WgpuTpuHal};

pub fn run_on_wgpu() -> libtpu_types::LibTpuResult<Vec<f32>> {
    let port: Arc<dyn WgpuRuntimePort> =
        Arc::new(RealWgpuBackend::new_blocking(WgpuPowerPreferenceKind::HighPerformance)?);
    let mut cfg = TpuInitConfig::default();
    cfg.generation = TpuGeneration::V7x;
    cfg.wgsl_dispatch_mode = WgslDispatchMode::FusedStructuredKernels;

    let hal = WgpuTpuHal::new(&cfg, port);
    let dev0 = DeviceId(0);
    let a = hal.allocate_device_memory(dev0, MemoryKind::DeviceHbm, ByteSize(16))?;
    let b = hal.allocate_device_memory(dev0, MemoryKind::DeviceHbm, ByteSize(16))?;
    let c = hal.allocate_device_memory(dev0, MemoryKind::DeviceHbm, ByteSize(16))?;
    hal.write_device_memory(dev0, a, bytemuck::cast_slice(&[1.0_f32, 2.0, 3.0, 4.0]))?;
    hal.write_device_memory(dev0, b, bytemuck::cast_slice(&[5.0_f32, 6.0, 7.0, 8.0]))?;

    let prog = CompiledProgram::compile("mlir", br#"
      module @m { func.func @main(%x: tensor<4xf32>, %y: tensor<4xf32>) -> tensor<4xf32> {
        %0 = stablehlo.multiply %x, %y : tensor<4xf32>
        return %0 : tensor<4xf32>
      } }
    "#, &[])?;
    hal.execute_program(dev0, &prog, &[a, b], &[c])?;

    let mut out = [0_u8; 16];
    hal.read_device_memory(dev0, c, &mut out)?;
    Ok(bytemuck::cast_slice::<u8, f32>(&out).to_vec())
}
```

### 8.3 In-Browser Python (`Pyodide` / JupyterLite) & Async WebGPU Offload

Inside `Pyodide` (`sys.platform == "emscripten"`), synchronous `libtpu.TpuClient` operations automatically target `VirtualVfioGasketDevice` (`wasm32_simd128`), while async helpers offload heavy contractions and raw VLIW bitstreams to `navigator.gpu` (`WebGPU` + `WGSL`):

```python
import numpy as np
import libtpu

mlir = """
module @pyodide_webgpu {
  func.func @main(%x: tensor<4xf32>, %y: tensor<4xf32>) -> tensor<4xf32> {
    %0 = stablehlo.add %x, %y : tensor<4xf32>
    return %0 : tensor<4xf32>
  }
}
"""

# 1. Inspect lowered WgslExecutableBundleProto wire bytes (fused WGSL or raw_vliw_vm)
bundle_pb = libtpu.lower_hlo_to_wgsl_bundle_proto(mlir, generation="v6e", wgsl_mode="fused_kernels")

# 2. Async execution over browser navigator.gpu (falls back cleanly to wasm32_simd128 if absent)
outs = await libtpu.webgpu_execute_async(
    mlir,
    [
        np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32),
        np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float32),
    ],
)
print(outs[0])
```

### 8.4 `WASI` (`wasm32-wasip1` / `wasm32-wasip2`) Edge & `wasmtime` Execution

```bash
RUSTFLAGS="-C target-feature=+simd128" cargo build --release --target wasm32-wasip1 -p libtpu-core --example wasi_simd128_smoke
wasmtime run -W simd=y target/wasm32-wasip1/release/examples/wasi_simd128_smoke.wasm
```

---

## 9. Supported Cloud TPU Generations (`v2` – `v7x`)

| Generation | Codename / ISA | PCIe Device ID (`0x1ae0:*`) | Kernel Driver | Hardware ABI | HBM / Logical Device | VMEM / Core | MXU Array | Physical `TensorCores` / `SparseCores` (per Chip) | Logical PJRT Devices / Chip |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **TPU v2** | Jellyfish (`jfc`) | `0x0027` | Gasket (`0xdc`) | `0x10000` | `8 GiB` (`16 GiB`/chip) | `16 MiB` | `128x128` | `2` / `0` *(BarnaCore)* | `2` |
| **TPU v3** | Dragonfish (`dfc`) | `0x0027` | Gasket (`0xdc`) | `0x10000` | `16 GiB` (`32 GiB`/chip) | `16 MiB` | `128x128` | `2` / `0` *(BarnaCore)* | `2` |
| **TPU v4** | Pufferfish (`pfc`) | `0x005e` | Gasket (`0xdc`) / VFIO (`0x3b`) | `0x10001` | `32 GiB` | `32 MiB` | `128x128` | `2` *(Megacore)* / `4` | `1` |
| **TPU v4lite** | Pufferfish Lite (`pfc`) | `0x0056` | Gasket (`0xdc`) / VFIO (`0x3b`) | `0x10001` | `16 GiB` | `16 MiB` | `128x128` | `1` / `0` | `1` |
| **TPU v5e** | Viperfish Lite (`vfc`) | `0x0063` | VFIO (`0x3b`) | `0x10001` | `16 GiB` | `32 MiB` | `128x128` | `1` / `2` | `1` |
| **TPU v5p** | Viperfish (`vfc`) | `0x0062` | VFIO (`0x3b`) | `0x10003` | `95 GiB` | `64 MiB` | `128x128` | `2` *(Megacore)* / `4` | `1` |
| **TPU v6e** | Ghostfish / Trillium (`gfc`) | `0x006f` | VFIO (`0x3b`) | `0x10003` | `32 GiB` | `64 MiB` | `256x256` | `1` / `2` | `1` |
| **TPU7x** | Ironwood (`iwc`) | `0x0076` (`0x0073`/`0x007f`) | VFIO (`0x3b`) | `0x10003` | `192 GiB` | `64 MiB` | `256x256` | `2` *(Megacore)* / `4` | `1` |

---

## 10. Diagnostics, CSR Inspection & Verification

Run all formatting, native 17-crate + `wasm32` (`unknown-unknown` `+simd128` & `wasm-threads`, `wasip1`, `wasip2`) compilation & Clippy/Rustdoc/Ruff/Mypy/Doxygen lints, `<= 5.50 MiB` (`1.56 MiB` measured) `libtpu_web.wasm.br` footprint check, binary ABI verification, 1:1 `.proto` <-> `.rs` schema sync, Rust/Python/C11/C++20 + live JAX tests, and 100.0% doc/line/function/branch coverage checks with:

```bash
python3 scripts/pre_commit.py all --check  # or: make check (make.bat check on Windows)
```

Individual stages can also be run directly (`fmt`, `build`, `clippy`, `abi`, `proto-sync`, `benchmarks`, `test`, `shields`). To rerun local or Cloud TPU benchmarks and refresh [`BENCHMARKS.md`](BENCHMARKS.md), use `python3 scripts/update_benchmarks.py --run-local` or `./scripts/experiment_runner.sh diff-jax` (verified via `python3 scripts/update_benchmarks.py --check --assert-budgets`).
