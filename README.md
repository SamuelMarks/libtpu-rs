# `libtpu-rs`

[![License](https://img.shields.io/badge/license-Apache--2.0%20OR%20MIT-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![CI](https://github.com/SamuelMarks/libtpu-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/SamuelMarks/libtpu-rs/actions/workflows/ci.yml)
[![Release](https://github.com/SamuelMarks/libtpu-rs/actions/workflows/release.yml/badge.svg)](https://github.com/SamuelMarks/libtpu-rs/actions/workflows/release.yml)
[![% doc coverage](https://img.shields.io/badge/doc%20coverage-100%25-brightgreen.svg)](#verification--quality-gates)
[![% test coverage](https://img.shields.io/badge/test%20coverage-100%25-brightgreen.svg)](#verification--quality-gates)

**An open-source, clean-room, pure-Rust implementation of Google's Cloud TPU runtime (`libtpu` v0.0.54) — 100% ABI and API compatible with Google's proprietary `libtpu`, faster across real Cloud TPU compilation and multi-framework workloads (`v4`, `v5e`, `v5p`, `v6e`, and multi-host pods), natively compatible with and SIMD-optimised for CPUs and Apple Silicon (`Linux x86_64`/`aarch64`, `macOS arm64`, `Windows x86_64`), and cross-compiled to the Web (`WebGPU` + `WGSL`, `@workgroup_size(128, 1, 1)` in-WGSL raw `DeepSea` VLIW VM, zero-header `wasm32` `simd128` + opt-in `SharedArrayBuffer` workers, `Pyodide`, `WASI`) & native `wgpu` GPUs (`Metal`, `Vulkan`, `DirectX 12`).**

[What Is It?](#what-is-libtpu-rs) · [Who Is It For?](#who-is-this-for) · [Comparison vs. Google `libtpu`](#how-libtpu-rs-compares-to-googles-official-libtpu) · [Benchmarks](BENCHMARKS.md) · [File Sizes](#binary--wheel-file-size-comparison) · [Architecture](#what-it-does--architecture) · [ABI & Symbol Tables](#abi-versions-mapped-symbols--schema-tables) · [Quick Start](#quick-start) · [Cloud TPU Runner](#4-cloud-tpu-experiment-runner-scriptsexperiment_runnersh) · [Verification](#verification--quality-gates)

---

## What Is `libtpu-rs`?

Every time **JAX**, **TensorFlow**, **PyTorch (`TorchTPU`)**, or **OpenXLA** runs on a Google Cloud TPU, it dynamically loads Google's proprietary `libtpu` Python wheel (`libtpu.so` + `sdk.so`, `469.20 MB` + `38.13 MB` unpacked, `140.78 MB` compressed wheel, `manylinux_2_31_x86_64` only). **`libtpu-rs` replaces that closed-source C++ black box with auditable, dual-licensed (`Apache-2.0 OR MIT`) pure Rust** built around three core capabilities:

- **100% ABI + API Compatible with Google's Proprietary `libtpu` (`v0.0.54`)**: Drop-in binary C ABI parity (`GetPjrtApi` `v0.119` `1,144`-byte vtable, loop-safe `PJRT_TPU_LIBRARY_PATH` external plugin proxy, all `18` chained TPU PJRT extensions, `GetLibtpuSdkApi`, TensorFlow `TFNPD_InitPlugin`, and all `75 / 75` exported `libtpu.so` `.dynsym` symbols) alongside wire-compatible Python (`libtpu` & `libtpu.sdk` + zero-copy DLPack / PEP 3118 / NumPy `ml_dtypes`), C11 ([`libtpu.h`](cpp/src/libtpu.h)), C++20 ([`libtpu.hpp`](cpp/src/libtpu.hpp) RAII + `Result<T>`), and Rust (`libtpu-core`) SDKs — packaged into a **`27.74×`–`38.61×` smaller** shared library (`16.13 MiB` Linux `.so` / `11.59 MiB` macOS `.dylib` vs. `447.46 MiB`).
- **Faster on Real Cloud TPUs (`v4`, `v5e`, `v5p`, `v6e`, & 4-Generation Multi-Host Optical OCS Pods)**: Across live 4-generation Cloud TPU silicon (`v4-8`, `v5litepod-4`, `v5p-8`, `v6e-4`), `libtpu-rs` beats Google's official `libtpu==0.0.54` on **`100%` (`428 / 428`) of cold `@jax.jit` compile + first-dispatch workloads (`7.96×`–`10.96×` geomean; `18.96×` faster total cold wall time on `v6e-4`) AND `100%` (`428 / 428`) of warm steady-state workloads (`5.14×`–`8.18×` geomean)** within **uniform `Max |Δ| <= 9.50e-07 <= 1.0e-06` across all 4 generations**, **`3 / 3` (`100%`) default 4-chip multi-framework cold (`1.54×`–`3.94×`) & warm (`1.33×`–`2.62×`) steps**, **`100%` (`36 / 36`) of 4-SKU `4096`–`16384` LLM training cold compiles (`1.55×`–`36.58×` faster across `JAX`, `PyTorch / TorchTPU`, and `TensorFlow`, plus `12 / 12` `TorchTPU` [`1.70×`–`2.95×`] and `12 / 12` `TensorFlow` [`1.06×`–`2.92×`] warm step wins)**, **`4 / 4` physical-HBM `16M`-row `SparseCore` warm updates (`0.105–0.251 ms`, `4.81×`–`9.61×` faster)**, and **`100%` (`64 / 64`) of live multi-host pod collective cold (`1.47×`–`56.17×`) & warm (`0.059–0.144 ms`, `4.02×`–`260.96×`) sweeps across `v4-16`, `v5litepod-16`, `v5p-16`, and `v6e-16` (`16 MiB`–`1 GiB`)** while mapping **`4×` fewer kernel BAR VMAs (`8` vs. `32`)** *(while vendor-signed bare-metal `MXU` microcode still leads on un-elided `--xla_tpu_disable_dead_output_elision=true` guest-VM full-matrix contractions; see [`BENCHMARKS.md`](BENCHMARKS.md))*.
- **Compatible & SIMD-Optimised for CPUs and Apple Silicon (`Linux x86_64`/`aarch64`, `macOS arm64`, `Windows x86_64`)**: When physical PCIe `0x1ae0` TPU silicon is absent, that **exact same library** executes compiled TPU programs through its built-in emulated TPU (`VirtualVfioGasketDevice`), heavily accelerated with multi-core host SIMD (`32×32×32` Intel `AMX-BF16`, `AVX-512_BF16`, `AVX2+FMA`, zero-spill `8×16` & skinny-`M` `4×16` ARMv8.6 `BFMMLA` / Apple Accelerate AMX reaching `1.75 TFLOP/s` on Apple Silicon, `NEON`, and `FP8`/`MXFP4`/`MXFP8` register LUTs), unlocking two major advantages:
  0. **Opening up less-supported and unsupported CPU ecosystems (like `XLA:CPU`) to Pallas kernels and TPU-optimised stacks**: Many modern kernels, frameworks, and LLM serving stacks only target—or are only optimised for—GPUs and TPUs (`jax.experimental.pallas` Mosaic kernels, `BF16` / `FP8` / `TPU7x` `MXFP4` & `MXFP8` contractions, `SparseCore` embeddings, `SGLang-JAX`, `SGLang-TorchTPU`, `vLLM-JAX` / `tpu-inference`, `vLLM-TorchTPU`, `MaxText`, `Tunix`, `Tokamax`, `TorchTPU`, and TensorFlow `TPUStrategy` / `TPUEmbedding`). Because static-shape tiled TPU dataflows map directly onto CPU matrix/vector SIMD units—and because `libtpu-rs` speaks the exact upstream `libtpu` ABI+API—these stacks gain fast CPU and Apple Silicon support as a free drop-in (**`25 / 25` [`100%`] CPU benchmark wins & `8.70×` warm geomean speedup** across `23` `JAX` / `PyTorch` / `TensorFlow` / `Keras 3` CPU workloads + `2` `SGLang`/`vLLM` serving stages in [`BENCHMARKS.md`](BENCHMARKS.md): `interpret=False` Pallas Mosaic kernels that `XLA:CPU` rejects run natively `97.6×` faster [`0.24 ms` vs. `23.71 ms`] than `XLA:CPU` `interpret=True`, vectorized forward+backward GQA `FlashAttention` runs `1.72×` faster [`9.12 ms` vs. `15.66 ms`], `BF16` / `FP8` / `MXFP4` / `MXFP8` / `F32` contractions run `2.07×`–`4.73×` faster than `XLA:CPU`, TensorFlow CPU, and Keras 3 CPU and `1.58×` [`F32`] to `379×`–`898×` [`BF16`] faster than PyTorch CPU, probed & zero-copy donated `1M`-row `SparseCore` Adagrad run `135.8×`–`146.4×` & `1.22×` faster, and `SGLang`/`vLLM` Pallas Ragged Paged KV-Cache decode runs `3.28×` faster [`302.6` vs. `92.1 tok/s`, `8.7×` faster cold] on Apple Silicon, with zero upstream maintenance cost).
  1. **Testing and simulation of TPU-specific code, optimisations, sharding, and distribution without a real TPU**: Validate multi-chip 2D/3D torus ICI topologies (`2×2×1`, `2×2×2`), Shardy (`sdy`) / `shard_map` / `pmap` collectives, Pallas Mosaic lowering, `SparseCore` V2/V3 updates, whole-step buffer donation, generation-exact `--xla_tpu_emulated_hbm_limit_mib` HBM quota traps (`5 / 5` pre-quota real-TPU bug catchers for HBM OOMs, `shard_map` axis mismatches, Pallas `BlockSpec` VMEM tile overflows, `SparseCore` bucket overflows, and donated buffer use-after-donation errors), `0–1 ULP` TPU VPU numerics, and `XPlane` `PMU` traces locally on a laptop or `$0` CI runner — particularly valuable when Cloud TPU quota or regional capacity is scarce or expensive *(complementing, rather than replacing, real Cloud TPUs when scaling to `197–918 TFLOP/s` per-chip `MXU` silicon)*.
- **Runs in the Browser (`WebGPU` + `WGSL`, `wasm32` `simd128`, `Pyodide`), `WASI` Sandboxes & Cross-Platform `wgpu` GPUs (`1.62 MiB` `.wasm.br`)**: Dedicated leaf crates ([`crates/libtpu-wgpu`](crates/libtpu-wgpu/) and [`crates/libtpu-web`](crates/libtpu-web/), adding **0 bytes** to native `libtpu.so` / `libtpu.dylib`) lower compiled TPU programs to both **(a) ahead-of-time fused `WGSL` `@compute` shaders** (`var<workgroup>` `VMEM` tiled `MXU`, `BF16`/`FP8`/`MXFP4`+`E8M0`, forward/backward `FlashAttention`, Ragged `PagedKvDecode`, `19`-optimizer `SparseCore`, and multi-chip `ICI` collectives) and **(b) a `@workgroup_size(128, 1, 1)` In-WGSL Raw Binary `DeepSea` VLIW (`jfc`–`iwc`) & `SparseCore` (`V2`/`V3`) Bitstream VM** (verifying `HighwayHash64` tags in-shader and emitting `32`-byte `HardwareTraceRingRecord`s), falling back transparently on zero-header static sites to `SimdIsaLevel::WasmSimd128` (+ opt-in `SharedArrayBuffer` workers, `Pyodide` async `navigator.gpu` offload, and `wasm32-wasip1`/`wasm32-wasip2` `wasmtime` CLI execution) while keeping all `741` `.proto` descriptors and `194,929` CSRs inside a **`1.62 MiB` (`1,699,887` B)** Brotli-11 `.wasm.br` bundle (`Max |Δ| <= 5.96e-07 <= 1.0e-06` 4-way parity in [`BENCHMARKS.md` §5.10](BENCHMARKS.md#510-cross-platform-webgpu--wgsl-in-wgsl-raw-deepsea-vliw-bitstream-vm--wasmsimd128-parity)).

<details>
<summary><strong>Full Live Cloud TPU Silicon Matrix & Linux Hardware Driver Verification Details</strong></summary>

- **Verified end-to-end today**: Live `jax==0.12.1` differential execution across all four publicly available Cloud TPU generations (**`428 / 428` [`100.0%`] cold wins [`7.96×`–`10.96×` cold geomeans; `v6e-4`: `8.18×` cold, `535.4 ms` vs. `10,150.0 ms` = `18.96×` faster total cold wall time, per-workload range `5.58×`–`357.87×`], `428 / 428` [`100.0%`] warm wins [`5.14×`–`8.18×` warm geomeans], and `107 / 107` [`100.0%`] numerical parity within uniform `Max |Δ| <= 9.50e-07 <= 1.0e-06` across all 4 generations [`v4-8`, `v5litepod-4`, `v5p-8`, `v6e-4`]**, plus `107 / 107` at `0.00e+00` on offline `TPU7x` Ironwood `FP4`/`MXFP8` Pallas Mosaic, backward `FlashAttentionGrad`, and PTP/OCS `PMU` `XSpace` CI validation), **`3 / 3` live default 4-chip multi-framework cold & warm wins** (`JAX 0.12.1` `3.94×` cold & `1.33×` warm [`1.96e-06`], `TensorFlow 2.22.0` `4x XLA_TPU_JIT` `1.54×` cold & `2.62×` warm [`0.00e+00`], `PyTorch 2.15.0 + TorchTPU 0.3.0` `1.75×` cold & `2.30×` warm [`3.66e-06`]), **`36 / 36` [`100%`] `--llm-hidden-dim={4096,8192,16384}` 4-SKU 3-framework cold-compile wins (`1.55×`–`36.58×`) & training parity (`Max |Δ loss| <= 3.81e-06 <= 5.0e-06`)** (`12 / 12` `JAX` at `91.5–144.1 ms` [`6.80×`–`36.58×`], `12 / 12` `TorchTPU` cold [`1.95×`–`4.03×`] & `12 / 12` warm [`1.70×`–`2.95×`] wins, and `12 / 12` `TensorFlow` cold [`1.55×`–`2.23×`] & `12 / 12` warm [`1.06×`–`2.92×`] wins), **`4 / 4` physical-HBM `16M`-row `SparseCore` Adagrad warm wins** (`0.105–0.251 ms`, `4.81×`–`9.61×`, `Max |Δ| <= 9.31e-10`), **`64 / 64` [`100%`] live multi-host optical OCS pod collective cold (`1.47×`–`56.17×`) & warm (`0.059–0.144 ms`, `4.02×`–`260.96×`) wins** across `v4-16`, `v5litepod-16`, `v5p-16`, and `v6e-16` (`Max |Δ| <= 9.54e-07 <= 1.0e-06`), C11/C++20 RAII suites (`ASan`/`LSan`/`UBSan`), and `100.00%`-covered Rust/Python/C++ suites across Linux, macOS, and Windows.
- **Linux hardware driver status**: On Linux, `PJRT_Client_Create` (`PjrtCoreClient::from_config` -> `create_default_hal()`) auto-probes `/sys/bus/pci/devices` and `/dev` to bind physical PCIe `0x1ae0` `/dev/accel*` and `/dev/vfio/*` nodes via `PhysicalPosixHardwareBackend` (`ExecutionBackendProvenance::PhysicalTpuSilicon`, verified by the 5-proof anti-emulation `real_silicon_proof` gate: explicit `active_client_leases` deterministic `0 -> 1 -> 0` `is_device_owned` release across `JAX -> TensorFlow -> TorchTPU`, `VFIO` containers/groups + `256 MiB` `tpu_v4.ko` simple-ATT streaming windows on `v4-8`, `PhysicalChipBringUpSequencer` + `AuthenticatedHibAttachPort` + `HibInterruptCompletionPort` MSI-X `eventfd` rings, `8` vs. `32` BAR0/BAR2 VMAs across 4 chips, partitioned physical HBM allocation + `PhysicalHibDmaEngine` + `IndexedSparseCoreSgDmaPort`, wire-exact `TpuExecutableProto` doorbell dispatch, and PCIe ACS-validated `P2pDmaBufStreamPort` / `SafetensorsP2pLoaderPort` with multi-queue NUMA-striped `io_uring` fallback), falling back offline to `VirtualVfioGasketDevice` when physical TPU nodes are absent (`1,569.80–1,752.9 GFLOP/s` `f32` / `1,354.88–1,743.3 GFLOP/s` `bf16` on `arm64` & **`25 / 25` [`100%`] wins at `8.70×` Category 1–4 warm geomean** across the 25-workload emulated-TPU vs. native-CPU framework suite; `1,136.84 GFLOP/s` on `v6e-4` `AVX-512_BF16` `1024×1024` `bf16`); see **[`BENCHMARKS.md`](BENCHMARKS.md)** for full empirical analysis.

</details>

---

## Who Is This For?

| Target Audience | Why Use `libtpu-rs`? |
| :--- | :--- |
| **JAX / TensorFlow / PyTorch (`TorchTPU`) Engineers** | Run faster cold compiles and multi-framework training/inference on real Cloud TPUs (`v4`–`v6e`), and simulate multi-chip `shard_map`, `pallas_call` (Mosaic `0.0.54`), `TPUStrategy` / `NextPluggableDevice`, `torch.device("tpu")` + `torch.compile(backend="tpu")`, and `XPlane` traces locally on **macOS (`arm64`), Linux (`x86_64` / `aarch64`), or Windows (`x86_64`)** without waiting on Cloud TPU quota. |
| **GPU/TPU-Centric Framework & Serving Ecosystems (`SGLang`, `vLLM`, `MaxText`, `Tokamax`, `Keras 3`)** | Unlock native Pallas Mosaic (`interpret=False`), `BF16` / `FP8` / `MXFP4` SIMD micro-kernels, `SparseCore` embeddings, and virtual multi-chip sharding on **CPUs and Apple Silicon** (`XLA:CPU` / non-TPU hosts) as a zero-code, zero-maintenance drop-in via `libtpu-rs`'s upstream `libtpu` ABI+API compatibility. |
| **ML Compiler & Accelerator Researchers** | Study, modify, and benchmark a fully open-source MLIR Bytecode v1–v6 / VHLO (`v0.9.0`–`v1.27.1`) / StableHLO / Shardy / Mosaic → XLA-TPU middle-end & MSA → LLO → 6-generation VLIW (`jfc`–`iwc`) & SparseCore V2/V3 compiler backed by all 741 `.proto` schemas (`735` `protodesc_cold` + `6` `libtpu_ext`) and 2,542 mapped hardware CSRs. |
| **Rust & C11 / C++20 Systems Developers** | Link a zero-external-C++-dependency, panic-free Rust core (`libtpu-core`), strict `-std=c11` ABI header (`cpp/src/libtpu.h`), or `-fno-exceptions -fno-rtti` C++20 RAII + monadic `Result<T>` SDK (`cpp/src/libtpu.hpp`) with zero `.unwrap()` and a single `LibTpuError` enum. |
| **TPU Hardware & Forensics Contributors** | Build on reproducible ELF64/Mach-O, `protodesc_cold`, Brotli CSR, Ghidra headless lifting, and PJRT differential-oracle tooling (`scripts/`) to advance clean-room Cloud TPU driver bring-up. |

---

## How `libtpu-rs` Compares to Google's Official `libtpu`

| Dimension | Google `libtpu` (`v0.0.54`, Official) | `libtpu-rs` (`v0.0.54`, Clean-Room Rust) |
| :--- | :--- | :--- |
| **License & Source** | Closed-source proprietary binary (PyPI wheel only) | **Open-source**, dual-licensed **`Apache-2.0 OR MIT`** |
| **Implementation Language** | Proprietary C++ (`543,099` `.eh_frame` FDEs, `752,460+` internal ELF symbols) | **Pure Rust** (Edition 2024, `rustc >= 1.85`, 33 core external crates + leaf-isolated `wgpu` / `wasm-bindgen`, zero C++ runtime dependencies) |
| **Memory & Panic Safety** | Unaudited C++ memory/exception boundary | Zero `.unwrap()` / `.expect()` / `panic!()` / `anyhow` / `thiserror`; single 207-variant `LibTpuError` (`derive_more`, `<= 96` B); 100% `ffi_catch_unwind` on every `extern "C"` boundary & `Result<T, JsValue>` across `wasm-bindgen` |
| **OS, GPU & Web Targets** | **Linux `x86_64` only** (`manylinux_2_31_x86_64`) | **Cross-platform + Web**: Linux (`x86_64`, `aarch64`), macOS (`arm64`), Windows (`x86_64-pc-windows-msvc`), Browser **`WebGPU` + `WGSL`** (`wasm32-unknown-unknown` `+simd128` & `SharedArrayBuffer` workers), **`Pyodide`** (`wasm32-unknown-emscripten`), **`WASI`** (`wasip1`/`wasip2`), & native **`wgpu`** (`Metal` / `Vulkan` / `DX12`) |
| **Python ABI & Versions** | CPython `3.11`–`3.15` (`7` per-version wheels: `cp311`–`cp315`, `cp314t`/`cp315t`) | CPython **`>=3.9`** via single **`abi3-py39`** wheel + PEP 703 free-threaded **`cp314t`/`cp315t`** (`Py_MOD_GIL_NOT_USED`) + **`Pyodide`** (`emscripten_*_wasm32.whl`) |
| **Language SDKs & Interop** | Python (`libtpu` + nanobind `sdk.so`) + undocumented C symbols | **Rust** (`libtpu-core`, `libtpu-wgpu`), **C11** (`libtpu.h`), **C++20** (`libtpu.hpp` RAII + `Result<T>`), **Python** (`PyO3` + PEP 561 `.pyi` stubs + DLPack / PEP 3118 / NumPy `ml_dtypes` + async `Pyodide` WebGPU bridge), **TypeScript / JavaScript** (`libtpu-web` `wasm-bindgen`) |
| **Offline / Local Execution** | Requires physical Cloud TPU PCIe hardware on Linux (`/dev/vfio` or `/dev/accel`) | Pure-hardware **`PhysicalPosixHardwareBackend`** on Linux PCIe `0x1ae0` Cloud TPUs + SIMD-optimised **`VirtualVfioGasketDevice`** (`AMX-BF16` / `AVX-512` / `BFMMLA` / `NEON`) for CPU & Apple Silicon execution (`25 / 25` CPU benchmark wins, `8.70×` geomean) and quota-free TPU simulation |
| **PJRT C ABI Compatibility** | `PJRT_Api` `v0.119` (`1,144` B, `138` slots), `PJRT_TPU_LIBRARY_PATH` proxy, `18` extensions, `75` `.dynsym` C exports | **100% binary ABI parity** (`PJRT_Api` `v0.119`, loop-safe `PJRT_TPU_LIBRARY_PATH` proxy, `18` extensions, `75/75` `.dynsym` exports) + backward-compatible `struct_size` negotiation (`v0.54..=v0.119`) |
| **Core Library Size** | `libtpu.so`: **`447.46 MiB`** (`469,198,656` B / `469.20 MB`) | Stripped `libtpu.so` (Linux `x86_64`): **`16.13 MiB`** (**`27.74×` smaller**, guarded `<= 17.50 MiB`); stripped `libtpu.dylib` (macOS `arm64`): **`11.59 MiB`** (**`38.61×` smaller**, guarded `<= 13.25 MiB`) |
| **Python Wheel Size** | `134.26 MiB` (`140,776,734` B / `140.78 MB` per-CPython; `~940 MiB` across 7 wheels) | **`13.13 MiB`** full bundled drop-in `pip wheel .` `abi3-py39` wheel (**`10.22×` smaller**, guarded `<= 16.0 MiB`; **`4.11 MiB`** `_C`-only `maturin build` wheel = **`32.64×` smaller**) |
| **Introspection & Testing** | No source, no public test suite, no schema/CSR/LLO inspection API | 100% doc + 100% line/function/branch coverage; 71 ergonomic `libtpu_rs_*` C/Python introspection helpers (execution-backend provenance, host SIMD capabilities, `WgslExecutableBundleProto` shader lowering, multi-host PTP/OCS-correlated `PMU` `XSpace` merging, `VFIO` BAR2 stats, zero-copy P2P tensor & sharded `.safetensors` loaders, CSR lookup, LLO disassembler, proto schema emission, fusion/donation/NUMA/silicon telemetry) |
| **Performance & Pod Maturity** | `197–918 TFLOP/s` per-chip `BF16` `MXU` silicon throughput & multi-rack optical ICI RDMA pod scaling | **`428 / 428` 4-generation cold (`7.96×`–`10.96×` geomean) & `428 / 428` warm (`5.14×`–`8.18×` geomean) wins** within **uniform `Max \|Δ\| <= 9.50e-07 <= 1.0e-06`** + **`3 / 3` default framework cold & warm wins** + **`36 / 36` 4-SKU LLM cold-compile wins (`1.55×`–`36.58×`: `12 / 12` `JAX` `91.5–144.1 ms`, `12 / 12` `TorchTPU` cold & warm wins, `12 / 12` `TensorFlow` cold & warm wins)** + **`4 / 4` SKU physical-HBM `16M`-row `SparseCore` warm wins (`0.105–0.251 ms`, `4.81×`–`9.61×`)** + **`64 / 64` (`100%`) live 4-SKU multi-host pod collective cold & warm wins** (`v4-16`, `v5litepod-16`, `v5p-16`, `v6e-16`); trails vendor-signed bare-metal `MXU` on un-elided (`--xla_tpu_disable_dead_output_elision=true`) guest-VM dense contractions & physical `>= 64`-chip multi-rack pods (see **[`BENCHMARKS.md`](BENCHMARKS.md)**) |

### Binary & Wheel File Size Comparison

Official Google sizes are from [`docs/reverse_engineering/golden_binary_manifest.json`](docs/reverse_engineering/golden_binary_manifest.json) and [`docs/reverse_engineering/python_api.md`](docs/reverse_engineering/python_api.md) (`libtpu-0.0.54-cp311-cp311-manylinux_2_31_x86_64.whl`, SHA-256 `79aa5ee7...`). `libtpu-rs` sizes are directly measured on `x86_64-unknown-linux-gnu` and `aarch64-apple-darwin` using Cargo's `--release` profile (`codegen-units = 1`, `strip = "symbols"`, `opt-level = "z"` across `libtpu-hal`/FFI/protobuf reflection crates) with cross-platform linker export-list version scripts, `-Wl,--exclude-libs,ALL`, and symbol stripping:

| Artifact | Official Google `libtpu` (`v0.0.54`, Linux `x86_64`) | `libtpu-rs` (`--release`, Stripped Linux `x86_64`) | `libtpu-rs` (`--release`, Stripped macOS `arm64`) | Reduction vs. Official |
| :--- | ---: | ---: | ---: | :---: |
| **Primary Runtime Library** (`libtpu.so` / `libtpu.dylib`) | `469,198,656` B (`447.46 MiB` / `469.20 MB`) | `16,915,296` B (`16.13 MiB`, `--strip-all`) | `12,151,600` B (`11.59 MiB`, `strip -x`) | **`27.74×` – `38.61×` smaller** |
| **Python Native SDK** (`_C.abi3.so` / `sdk.so`) | `38,129,344` B (`36.36 MiB`) *(FT: `36.37 MiB`)* | `12,402,040` B (`11.83 MiB`) | *Cross-platform `PyO3` `cdylib`* | **`3.07×` smaller** |
| **Drop-In Bundled Python Wheel** (`pip wheel .`, `.whl`) | `140,776,734` B (`134.26 MiB` / `140.78 MB` per-CPython) | `13,769,382` B (`13.13 MiB`, `abi3-py39`¹) | *Universal `abi3-py39` + `cp314t`/`cp315t`* | **`10.22×` smaller (`32.64×` `_C`-only)** |
| **Standalone `_C` Wheel** (`maturin build --release`) | — | `4,313,625` B (`4.11 MiB` compressed) | — | **`32.64×` smaller** |
| **Full-Parity WebAssembly SDK** (`libtpu_web.wasm.br`, Brotli-11) | *Not supported* | `1,699,887` B (`1.62 MiB`, `9.08 MiB` raw `.wasm`) | `1,699,887` B (`1.62 MiB`, `741` `.proto` + `194,929` CSRs) | **`82.84×` smaller than wheel** |
| **C++20 RAII Static Library** (`liblibtpu_cpp.a`) | *Not provided* | `508,296` B (`0.48 MiB`) | `508,296` B (`0.48 MiB`) | — |

> **How does `libtpu-rs` fit the entire runtime into `16.13 MiB` (`libtpu.so`) / `11.59 MiB` (`libtpu.dylib`)?**
> `crates/libtpu-c-api/build.rs` and `crates/libtpu-py/build.rs` emit deterministic platform linker export lists (`--version-script` + `-Wl,--exclude-libs,ALL` + `--gc-sections` + `--strip-all` on Linux ELF, `-exported_symbols_list` + `-dead_strip` on macOS Mach-O, `/DEF` + `/OPT:REF,ICF` on Windows PE) that garbage-collect all internal Rust/dependency symbols while preserving every `#[unsafe(no_mangle)] extern "C"` ABI entrypoint. Static read-only metadata and cold slow paths are further compressed via `opt-level = "z"` across `libtpu-hal`/FFI/protobuf crates, shared non-generic `#[cold] #[inline(never)]` error/FFI status trampolines, a relocation-free 28-byte-record Brotli-11 binary table (`csr_catalog_table.bin.br`) covering all `194,929` unique CSR descriptors, a single Brotli-11 hardware archive (`chip_configs_pack.bin.br`) across all `39` runtime-ABI & chip-config blobs, stripped `source_code_info` / default `json_name` Brotli-11 (`lgwin=24`) `prost-reflect` `FileDescriptorSet` reflection blobs covering all `741` `.proto` schemas, deduplicated `512`-byte `FP8 -> BF16` `.rodata` tables, and bit-packed DeepSea `jfc`–`iwc` ISA codec tables.
>
> ¹ `13.13 MiB` (`13,769,382` B compressed, guarded at `<= 16.0 MiB` in CI) is the full zero-config drop-in `pip wheel .` universal `abi3-py39` archive (`scripts/maturin_backend.py`) bundling `libtpu/libtpu.so` (`16.13 MiB`, guarded at `<= 17.50 MiB`), `libtpu/sdk.so`, `libtpu/_C.abi3.so`, and `python/libtpu` so `import jax; jax.devices("tpu")` works out of the box after uninstalling official `libtpu`; `maturin build --release` without bundled `libtpu.so` produces a `4.11 MiB` (`4,313,625` B, guarded at `<= 4.75 MiB`) `_C`-only wheel.

---

## What It Does & Architecture

`libtpu-rs` implements the complete vertical software stack of a Cloud TPU runtime inside a 17-crate parallel Rust workspace (`libtpu-proto-s0..s5`, `libtpu-types`, `libtpu-proto`, `libtpu-hal`, `libtpu-elf`, `libtpu-compiler`, `libtpu-distributed`, `libtpu-core`, `libtpu-c-api`, `libtpu-py`, `libtpu-wgpu`, and `libtpu-web`, with every `.rs` module strictly `< 2,000` lines):

- **OpenXLA PJRT C API `v0.119`, `PJRT_TPU_LIBRARY_PATH` Proxy & Multi-Version Negotiation**: Full `PJRT_Api` `v0.119` (`1,144` B, `138` function slots), loop-safe `PJRT_TPU_LIBRARY_PATH` external PJRT plugin delegation, all **18 chained TPU extensions**, `LibtpuSdk_Api` `v0.1` (`144` B, `17` slots, including `0.0.54` `MegascaleErrorDigestEvent` callbacks), `TpuDriverFn` (`224` B, `28` slots), and TensorFlow `NextPluggableDevice` (`TFNPD_InitPlugin` `176`-byte `TFNPD_Api`) & `StreamExecutor` TPU symbols (`TfTpu_*`, `TpuStatus_*`, `TpuTopology_*`, `TpuProfiler_*`, `TpuEmbeddingEngine_*`). Setting `LIBTPU_PJRT_API_MINOR_VERSION` cleanly down-negotiates older PJRT minor versions (`-1..=256`, e.g., `54` for JAX 0.4.x).
- **MLIR / VHLO / StableHLO / Shardy / Mosaic Compiler Pipeline**:
  - **Frontend**: Upstream-compliant **MLIR Bytecode v1–v6** (`ML\xefR`) reader/writer with parallel `256 KiB` `Blake3` streaming tree hashing and zero-copy `Arc<AlignedTensorSlab>` dense-resource ingestion, `winnow` textual MLIR & XLA HLO parsers, `chlo` legalizer, portable `vhlo` (`v0.9.0`–`v1.27.1`) upgrade/downgrade, `sdy` (Shardy) meshes/shardings, JAX `tpu` (Mosaic/Pallas) ops, and lossless `StableHLO` ↔ `xla.HloModuleProto` bridging.
  - **XLA-TPU Middle-End & Memory Space Assignment**: `ShardyPropagationPass`, `GspmdPartitionerPass`, `DotDecomposerPass`, `ConvolutionLegalizerPass`, `(8, 128)` / `(16, 256)` `TpuLayoutAssignmentPass`, `MxuTilingPass` (`128×128` `v2`–`v5p`, `256×256` `v6e`/`v7x`), copy-on-write `@func` call inlining & single-sweep bit-vector DCE, forward/backward subgraph & whole-step fusion (`FlashAttentionPatternFusionPass`, `FlashAttentionBackwardFusionPass`, `MegatronTpBlockFusionPass`, `MegatronTpBackwardFusionPass` + `DualGemmBackwardKind`, `FusedOptimizerStepPass` + `WholeStepFusionScheduleKind`, `IronwoodMxBlockScalePort` OCP MX `FP4`/`MXFP8` `dot_general` fusion, `SparseCoreEmbeddingUpdateFusionPass`, `PrngBitwiseFusionPass`), `HloRematerializationPass`, `MemorySpaceAssignmentPass` (`HBM`/`VMEM`/`SMEM`/`CMEM` + async ping-pong DMA), `GlobalDecreasingSizeBestFitHeapSimulator`, and `MiddleEndCostModelEvaluator`.
  - **Low-Level Optimizer (LLO) & Generation-Exact Binary ISA Codecs**: `LloIr`, `SwingModuloPipeliner` (triple-buffered `AsyncDmaSlot` `MXU` tile pipelines + `DualCoreSplitM`), `LloRegisterAllocator` (with VMEM/SMEM spill splicing), 6-generation VLIW encoders/disassemblers (`JellyfishIsaCodec` `jfc`, `DragonfishIsaCodec` `dfc`, `PufferfishIsaCodec` `pfc`, `ViperfishIsaCodec` `vfc`, `GhostfishIsaCodec` `gfc`, `IronwoodIsaCodec` `iwc` including `MXFP4`/`MXFP8`), **SparseCore / BarnaCore V2 (`16` B) & V3 (`24` B)** codecs + `SC0..SC3` `SparseCoreSiliconQueuePort` & 8-bank `SPMEM` `SparseCoreSpmemOverlapPort` COO/CSR queues with `TcScOverlapSemaphorePair` across all **19** gradient optimizers, Riegeli `HighwayHash64` framing, and 5-phase `PJRT_PhaseCompile` (`PJRT_Relocatable_*`).
- **Hardware Abstraction Layer, Real CSR Maps & Cycle-Accurate Emulator**:
  - Sysfs PCIe `0x1ae0` discovery (`v2`–`v7x`), `AuthenticatedHibAttachPort` + `HibInterruptCompletionPort` (`VFIO_DEVICE_SET_IRQS` MSI-X `eventfd`), Linux `VFIO` (`0x3B`) & `Gasket` (`0xDC`) ioctl drivers, persistent `2 MiB` `VFIO_IOMMU_MAP_DMA` / `GASKET_IOCTL_MAP_BUFFER` BAR2 hugepage pinning + PCIe ACS-validated `P2pDmaBufStreamPort` & sharded `.safetensors` `SafetensorsP2pLoaderPort` (`VFIO_DEVICE_FEATURE_DMA_BUF` / `GASKET_IOCTL_MAP_DMABUF` + multi-queue NUMA-striped `io_uring` `IOPOLL`/`SQPOLL`) + NUMA `MPOL_BIND` H2D staging, buddy/slab HBM & `EphemeralSmallHbmPool` management, **2,542** mapped BAR0/GCSR register offsets, and non-Unix anonymous BAR/event-pipe abstractions for macOS & Windows.
  - **`VirtualVfioGasketDevice`**: Executes compiled binary VLIW & SparseCore bitstreams over `[8, 128]` VPU lanes (`0–1 ULP` `VpuDenormalFlushMode` + silicon-calibrated `<= 5.0e-06` `VpuTranscendentalProfile`), `128×128`/`256×256` MXU systolic arrays (plus outer-session `32×32×32` `AMX-BF16`, `AVX-512_BF16`, `AVX2`, zero-spill `8×16` ARMv8.6 `BFMMLA`, `NEON`, and `FP4`/`MXFP8` `E8M0` LUT micro-kernels), and demand-paged `4 KiB` sparse HBM (up to `192 GiB`), emitting PTP/OCS-correlated 6-domain hardware `PMU` `XSpace` trace records.
- **Distributed Coordination, Rabenseifner 2D/3D Twisted-Torus Optical OCS ICI & Multi-Rail MegaScale DCN**:
  - Wire-compatible HTTP/2 + Protobuf gRPC client & server for all **19** `tensorflow.CoordinationService` RPCs.
  - Deadlock-free 2D torus and bidirectional 3D twisted-torus + recursive-halving/doubling (`Rabenseifner`) `OpticalOcsPodTransportPort` (`OcsSliceMeshDescriptor`) optical SerDes RDMA ICI routing (with live BFS link-fault bypass and sense-reversing atomic `MXU` <-> BAR2 `AsyncDmaSlot` collective overlap) and multi-rank `CollectiveCommunicator` (`AllReduce`, `ReduceScatter`, `AllGather`, `AllToAll`, `CollectivePermute`, `RaggedAllToAll`) across all **29 `ElementType`s** (`Pred`, `S2`/`U2`, `S4`/`U4`, `FP4` `F4E2M1FN`, all 6 `FP8` formats including `F8E8M0FNU`, `BF16`, `F16`, `F32`, `F64`, `C64`, `C128`), plus multi-rail `TCP_NODELAY` + `SO_BUSY_POLL` + `MSG_ZEROCOPY` MegaScale DCN transport and `CrossHostTransferRegistry`.
- **Unified Process-Wide Telemetry, PTP/OCS-Correlated 6-Domain `PMU` `XSpace` Profiling & Multi-Language SDKs**:
  - `SharedTpuRuntimeState` (`PmuRingCalibrationPort` + `PtpOcsClockCorrelationPort`) synchronizes live HBM usage, DMA byte counters, 6-domain hardware `PMU` counters (`PmuTelemetrySnapshot` with `ptp_clock_offset_ns` & `ocs_sync_epoch`), `VFIO` BAR2 pinning telemetry (`VfioBar2PinningStats`), compile/execute counts, debug callbacks, and multi-slice `XSpace` profiler traces (`/device:TPU:0..N`, `/sparsecore:SC:0..3`, `/ici:Router`) across both `libtpu.so` (`ctypes`/C/C++) and `libtpu._C` / `sdk.so` (`PyO3`).
- **Dual Pure-Rust `WGSL` Compute Engine, Cross-Platform `wgpu` HAL & Full-Parity WebAssembly SDK (`1.62 MiB` `.wasm.br`)**:
  - `crates/libtpu-core/src/hal/wgsl/` compiles structured `CompiledProgram` bundles into `var<workgroup>` `VMEM`-tiled `WGSL` `@compute` shaders (`WgslStructuredLowerer`) and executes raw binary `DeepSea` VLIW (`jfc`–`iwc`) + `SparseCore` (`V2`/`V3`) bitstreams directly inside a `@workgroup_size(128, 1, 1)` `WGSL` interpreter (`WgslRawVliwVm`), consumed by [`crates/libtpu-wgpu`](crates/libtpu-wgpu/) (`WgpuTpuHal` over `Metal`, `Vulkan`, `DirectX 12`, and Browser `WebGPU` + fault-injectable `DeterministicWgslSoftwareBackend`) and [`crates/libtpu-web`](crates/libtpu-web/) (`wasm-bindgen` zero-header `+simd128` + opt-in `SharedArrayBuffer` `SabWorkerEpochRing`, alongside `Pyodide` async `navigator.gpu` offload and `wasm32-wasip1`/`wasm32-wasip2` `WASI` CLI targets).

```mermaid
flowchart TB
    subgraph Clients["User, ML Framework, Browser & GPU Clients"]
        JaxPy["JAX / OpenXLA / PyTorch-XLA<br/>(PJRT C API & Zero-Copy DLPack)"]
        PySdkApp["Python & Pyodide Applications<br/>(libtpu, libtpu.sdk & _webgpu_bridge)"]
        CppApp["C11 & C++20 Applications<br/>(libtpu.h & libtpu.hpp RAII + Result&lt;T&gt;)"]
        RustApp["Rust & Native GPU Applications<br/>(libtpu-core & libtpu-wgpu Consumers)"]
        WebApp["Browser JS/TS & WASI Edge Apps<br/>(libtpu-web wasm-bindgen & wasip1/wasip2)"]
    end

    subgraph WebLayer["Web & Cross-Platform GPU Crates (0-Byte Native .so Impact)"]
        WebSdk["crates/libtpu-web (1.62 MiB .wasm.br)<br/>Zero-Header +simd128 & Opt-In SharedArrayBuffer Workers"]
        WgpuHal["crates/libtpu-wgpu (WgpuTpuHal & WgpuRuntimePort)<br/>RealWgpuBackend (WebGPU / Metal / Vulkan / DX12) + Software Twin"]
    end

    subgraph Bindings["Language SDKs & Native Bindings"]
        PyBind["crates/libtpu-py & python/libtpu/<br/>PyO3 (abi3-py39 + PEP 703 3.14t/3.15t + Pyodide)<br/>libtpu._C & libtpu/sdk.so | DLPack / PEP 3118 / ml_dtypes"]
        CppBind["cpp/src/<br/>libtpu.h (Strict C11 + _Static_assert)<br/>libtpu.hpp (-fno-exceptions RAII + Result&lt;T&gt;)"]
    end

    subgraph CApi["crates/libtpu-c-api (libtpu.so | libtpu.dylib | tpu.dll)"]
        PjrtVtbl["GetPjrtApi() -> PJRT_Api v0.119 (1,144 B / 576 B wasm32, 138 Slots)<br/>18 Chained TPU Extensions + PJRT_TPU_LIBRARY_PATH Proxy"]
        LegacyVtbl["GetLibtpuSdkApi() (144 B, 17 Slots) & TpuDriverFn (224 B, 28 Slots)<br/>75/75 Google .dynsym Exports + 71 libtpu_rs_* Helpers (548 C Exports)"]
    end

    subgraph Core["17-Crate Parallel Pure-Rust DAG (Single 207-Variant LibTpuError via derive_more)"]
        Engine["crates/libtpu-core (pjrt/*, driver/*, runtime_state/*, hal/wgsl/*)<br/>PjrtCoreClient, SharedTpuRuntimeState, Dual WGSL Engine & 1:1 Re-Exports"]
        Compiler["crates/libtpu-compiler & libtpu-core/src/compiler/*<br/>MLIR v1-v6 / VHLO / StableHLO / Shardy / Mosaic<br/>XLA-TPU Middle-End & MSA -> LLO -> jfc..iwc VLIW & SparseCore V2/V3"]
        Dist["crates/libtpu-distributed & libtpu-core/src/distributed/*<br/>HTTP/2 gRPC CoordinationService (19 RPCs)<br/>2D/3D Twisted-Torus ICI + MegaScale DCN Collectives"]
        Hal["crates/libtpu-hal & libtpu-core/src/hal/*<br/>Sysfs PCIe 0x1ae0 + VFIO (0x3B) / Gasket (0xDC) + Non-Unix/Wasm Host<br/>2,542 Mapped BAR0/GCSR Registers & LinuxDeviceHal"]
        Elf["crates/libtpu-elf<br/>ELF64/Mach-O, .eh_frame/RTTI, Brotli CSRs & protodesc_cold Carver"]
        Proto["crates/libtpu-types, crates/libtpu-proto & crates/libtpu-proto-s0..s5<br/>LibTpuError + 29 ElementTypes + 735 protodesc_cold + 6 libtpu_ext = 741 .proto Files"]
    end

    subgraph Targets["Execution Backends"]
        VirtTpu["VirtualVfioGasketDevice (Local Host & WasmSimd128 Fallback)<br/>Cycle-Accurate Binary VLIW, Tiled SIMD GEMM & SparseCore Emulator"]
        GpuWgsl["WebGPU & Native wgpu GPUs (Metal / Vulkan / DX12)<br/>Fused WGSL @compute Shaders & @workgroup_size(128,1,1) Raw VLIW VM"]
        HwTpu["Physical Cloud TPU PCIe 0x1ae0 (Linux v2-v7x)<br/>/dev/vfio/* & /dev/accel* via PhysicalPosixHardwareBackend"]
    end

    JaxPy --> PjrtVtbl
    PySdkApp --> PyBind
    CppApp --> CppBind
    RustApp --> Engine & WgpuHal
    WebApp --> WebSdk --> WgpuHal
    PyBind -.->|"Async navigator.gpu Offload"| WebSdk
    PyBind -.->|"SharedTpuRuntimeState Sync"| PjrtVtbl
    CppBind --> PjrtVtbl & LegacyVtbl

    PjrtVtbl & LegacyVtbl --> Engine
    PyBind --> Engine
    WgpuHal --> Engine & GpuWgsl

    Engine --> Compiler & Dist & Hal & Elf
    Compiler & Dist & Elf --> Proto
    Compiler --> Hal
    Hal --> VirtTpu & HwTpu
```

See **[`ARCHITECTURE.md`](ARCHITECTURE.md)** for the full architectural deep dive, **[`BENCHMARKS.md`](BENCHMARKS.md)** for empirical Cloud TPU & local benchmarks, and **[`USAGE.md`](USAGE.md)** for complete Rust, C11, C++20, Python, and JAX guides.

### Free Drop-In CPU / Apple Silicon Support via Upstream `libtpu` ABI Compatibility

Why is a runtime built for Cloud TPUs also fast on CPUs and Apple Silicon? TPU programs are ahead-of-time lowered into static-shape, cache-tiled matrix/vector blocks, pre-packed `bf16x2` / `FP8` / `MXFP4` panels, fused online-softmax `FlashAttention` + Ragged Paged KV-Cache decode, radix-bucketed `SparseCore` updates, and donated whole-step buffers — the exact dataflow modern CPU matrix and vector SIMD units (`32×32×32` Intel `AMX-BF16`, `AVX-512_BF16`, `AVX2+FMA`, Apple AMX / ARMv8.6 `8×16` & skinny-`M` `4×16` `BFMMLA`, and `NEON`/`VBMI` register LUTs) execute near roofline without Python dispatch or multi-second LLVM `O3` JIT overhead.

Because `libtpu-rs` exports 100% of Google's upstream `libtpu` C ABI (`GetPjrtApi` `v0.119`, `18` extensions, `TFNPD_InitPlugin`, `GetLibtpuSdkApi`), any TPU-capable framework or GPU/TPU-centric serving stack (`SGLang-JAX`, `SGLang-TorchTPU`, `vLLM-JAX`, `vLLM-TorchTPU`, `MaxText`, `Tunix`, `Tokamax`, `Keras 3`, `JAX`, `PyTorch / TorchTPU`, `TensorFlow`) runs on CPUs and Apple Silicon with **one line and zero code changes**:

```bash
# Emit ready-to-eval environment variables for any shell (sh, fish, powershell, cmd, json)
eval "$(python3 -m libtpu --print-env --for=sglang-jax --generation=v6e --topology=2,2,1)"

# Inspect active host SIMD ISA (e.g. aarch64_neon_bf16 / x86_amx_bf16), sub-team threads, and HBM quota
python3 -m libtpu --info
```

---

## ABI Versions, Mapped Symbols & Schema Tables

### 1. Binary ABI & Wire Protocol Versions

| Interface / Protocol | Version / Identifier | Struct Size | Slots / Entries | Verification Method |
| :--- | :--- | :---: | :---: | :--- |
| **Upstream Target Package** | Google `libtpu` **`0.0.54`** | — | SHA-256 `d4397c33...f27cf3c3` (`libtpu.so`), `f5009076...8b5163c9` (`sdk.so`) | [`golden_binary_manifest.json`](docs/reverse_engineering/golden_binary_manifest.json) |
| **`PJRT_Api` (Core Vtable)** | **`v0.119`** (`major=0, minor=119`; negotiable `-1..=256` via `LIBTPU_PJRT_API_MINOR_VERSION`) | `1,144` B (`0x478`; `576` B on 32-bit `wasm32`) | `138` function slots (`0x028..0x470`) | Rust `offset_of!`, C11 `_Static_assert`, C++20 `static_assert`, `ctypes` ABI hook |
| **`PJRT_Api_Version` Header** | `major=0, minor=119` | `24` B (`0x18`) | `4` fields | Compile-time layout assertions |
| **`PJRT_Extension_Base` Chain** | `18` linked TPU extensions | `24` B header + payload | `157` struct slots (`150` active in `libtpu.so`, `162` golden fns incl. profiler) | Runtime linked-list walk in `pre_commit.py abi` |
| **`PLUGIN_Profiler_Api`** | `0.0.54` XSpace Profiler API | `104` B (`0x68`) | `11` function slots | Struct layout & C11/C++20/JAX profiler tests |
| **`LibtpuSdk_Api`** | **`v0.1`** (`major=0, minor=1`) | `144` B (`0x90`) | `17` function slots (`0x08..0x88`) | Runtime vtable walk in `pre_commit.py abi` |
| **`TFNPD_Api`** *(TF NextPluggableDevice)* | TensorFlow `2.22.0` `TFNPD_InitPlugin` | `176` B (`0xb0`) | `22` 64-bit words (`XLA_TPU_JIT`, `priority = 55`) | Disassembly-matched `TFNPD_InitPlugin` test |
| **`TpuDriverFn`** *(Legacy Driver)* | Legacy `TpuDriver` C ABI | `224` B (`0xe0`) | `28` function slots | Runtime vtable walk in `pre_commit.py abi` |
| **TPU Runtime Base ABI** | **`167`** (`compiler_hash` `f4add8d0...045ecb7`) | `972` B (`current_tpu_runtime_abi.binarypb`) | Features `0x10 -> 131077`, `0xfe -> 1`, `230` `FileToc` entries (+`stepwatch_config.textproto`) | [`golden_binary_manifest.json`](docs/reverse_engineering/golden_binary_manifest.json) |
| **MLIR Bytecode & VHLO** | `ML\xefR` **`v1`–`v6`**, VHLO **`v0.9.0`–`v1.27.1`** | — | `builtin`, `vhlo`, `stablehlo`, `chlo`, `sdy`, `tpu` (Mosaic `0.0.54`) | Unit & live `jax` / `torch_tpu` compilation suites |
| **CPython Native Extension ABI** | **`abi3-py39`** (`>=3.9`) + **PEP 703** (`cp314t`/`cp315t`) | — | `Py_MOD_GIL_NOT_USED` slot on `Py_GIL_DISABLED` | Wheel smoke-tests in `.github/workflows/release.yml` |
| **Tensor Interchange Protocols** | **DLPack**, **PEP 3118**, **NumPy `__array_interface__` v3** | — | All **29** OpenXLA `ElementType`s (`ml_dtypes` `bf16`/`fp8`/`fp4`/`int4`) | `python/tests/test_libtpu.py` & `test_phase11_python_sdk.py` |

---

### 2. Mapped & Exported Symbol Inventory

#### 2A. Google `libtpu.so` (`v0.0.54`) `.dynsym` Function Parity — **75 / 75 (100%)**

Every global dynamic function symbol (`STT_FUNC`) exported by Google's official `libtpu.so` is implemented and dynamically verified via `ctypes.CDLL` in [`scripts/pre_commit.py`](scripts/pre_commit.py):

| Symbol Family | Official `libtpu.so` | `libtpu-rs` Mapped | Parity | Representative Symbols |
| :--- | :---: | :---: | :---: | :--- |
| **PJRT & SDK Entrypoints** | `2` | `2` | **100%** | `GetPjrtApi`, `GetLibtpuSdkApi` |
| **TF / StreamExecutor / Runtime Hooks** | `8` | `8` | **100%** | `TfTpu_Initialize`, `TF_InitKernel`, `TFNPD_InitPlugin`, `SetGlobalTPUArrayOp_DoWork`, `SparseCore_GetMaxIdsAndUniques` |
| **Ordinal Selector (`TfTpuOrdinalSelector_*`)** | `4` | `4` | **100%** | `Create`, `Destroy`, `GetOrdinal`, `DequeueFromCoreSelector` |
| **Status (`TpuStatus_*`)** | `7` | `7` | **100%** | `New`, `Create`, `Set`, `Free`, `Message`, `Code`, `Ok` |
| **Topology, Host & Core Location (`TpuTopology_*`, `TpuCoreLocation_*`, `TpuHostLocation_*`, `TpuUtil_*`)** | `26` | `26` | **100%** | `TpuUtil_GetTopologyPtr`, `TpuTopology_Version`, `TpuTopology_Core`, `TpuCoreLocation_ChipCoordinates`, `TpuHostLocation_Cores` |
| **MeshState & Profiler (`TpuMeshState_*`, `TpuProfiler_*`)** | `8` | `8` | **100%** | `TpuMeshState_Create`, `TpuProfiler_Create`, `TpuProfiler_Start`, `TpuProfiler_Stop`, `TpuProfiler_CollectData` |
| **TPU Embedding Engine (`TpuEmbedding*`)** | `20` | `20` | **100%** | `ExecutePartitioner`, `ConfigureMemory`, `CollateMemory`, `WriteParameters`, `ReadParameters`, `EnqueueTensorBatch`, `RecvActivationsComputation` |
| **Total Official `libtpu.so` `.dynsym` Functions** | **`75`** | **`75`** | **100%** | Verified in [`docs/reverse_engineering/exported_symbols.md`](docs/reverse_engineering/exported_symbols.md) |

#### 2B. Complete `libtpu-rs` Native Export Surface — **548 C Exports (`libtpu-c-api`) + 3 CPython Initializers (`libtpu-py`)**

In addition to dispatching through vtables, `libtpu-c-api` exports the underlying C symbols directly for C11/C++20 static & dynamic linking, legacy compatibility, and runtime introspection, with platform linker version scripts (`libtpu_exports.map` / `.sym` / `tpu.def` and `libtpu_py_exports.map` / `.sym` / `.def`) stripping all non-ABI internal Rust/dependency symbols:

| Crate / Artifact | Export Category | Symbol Count | Notes |
| :--- | :--- | :---: | :--- |
| **`libtpu-c-api`** (`libtpu.so` / `.dylib` / `tpu.dll`) | Official Google `libtpu.so` `.dynsym` functions | `75` | 100% match against `golden_binary_manifest.json` |
| **`libtpu-c-api`** | Core `PJRT_Api` vtable implementations (`PJRT_*`) | `138` | All 138 slots in `GLOBAL_PJRT_API` |
| **`libtpu-c-api`** | Chained PJRT extension functions (`PJRT_*`) | `162` | All 18 extension vtable functions + `PJRT_Extension_ValidateArgs` / `PJRT_Triton_Compile` |
| **`libtpu-c-api`** | `PLUGIN_Profiler_Api` functions (`PLUGIN_Profiler_*`) | `11` | `Error_*`, `Create`, `Destroy`, `Start`, `Stop`, `CollectData`, `Serialize`, `Consume`, `ConsumeResult_Destroy` |
| **`libtpu-c-api`** | `LibtpuSdk_Api` functions (`LibtpuSdk_*`) | `18` | 17 vtable slots + `LibtpuSdk_TriggerDebugCallbacks` |
| **`libtpu-c-api`** | Legacy `TpuDriver` C API (`TpuDriver_*`) | `32` | `Initialize`, `Open`, `Close`, plus all 28 `TpuDriverFn` slots & helpers |
| **`libtpu-c-api`** | Extended TF/Mesh/LLO/PJRT utility hooks | `40` | `ConfigureDistributedTpuOp_DoWork`, `TpuCompile_*`, `TpuNodeContext_*`, `PJRT_CheckMatchingStructSizes`, deleters |
| **`libtpu-c-api`** | Ergonomic `libtpu_rs_*` C/C++/Python helpers | `71` | Execution-backend provenance, host SIMD capability queries, `WgslExecutableBundleProto` shader lowering (`libtpu_rs_lower_hlo_to_wgsl_bundle_proto`), multi-host PTP/OCS `PMU` `XSpace` merging, `VFIO` BAR2 stats, zero-copy P2P tensor & sharded `.safetensors` loaders, CSR lookup, LLO/DeepSea disassembler, proto schema emitter, BarnaCore runner, fusion/donation/NUMA/silicon diagnostics |
| **`libtpu-c-api`** | Embedded `PyInit_sdk` compatibility export | `1` | C-ABI fallback symbol alongside `libtpu-py` |
| **`libtpu-c-api` Subtotal** | **Total `#[unsafe(no_mangle)] extern "C"` symbols** | **`548`** | Enforced via linker export manifest + `ffi_catch_unwind` on every entrypoint |
| **`libtpu-py`** (`_C` / `sdk.so`) | Native `PyO3` PEP 489 / PEP 703 module initializers | **`3`** | `PyInit__C`, `PyInit_sdk`, `PyInit_libtpu_py` (`slice`, `tpumonitoring`, `tpuz`, `debug`, `diagnostics`) |

---

### 3. Complete 18-Node PJRT Extension Chain (`GetPjrtApi()->extension_start`)

Exact linked-list order, `PJRT_Extension_Type` discriminants, byte sizes, and slot counts verified against `libtpu==0.0.54` ([`golden_struct_layouts.json`](docs/reverse_engineering/golden_struct_layouts.json)):

| Order | Extension Struct | `ext_type` | Size (Bytes) | Struct Slots | Active in `libtpu.so` | Role |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| `1` | `PJRT_FFI_Extension` | `5` (`0x05`) | `48` | `3` | `3` | `xla::ffi` custom-call type & handler registration |
| `2` | `PJRT_XlaTransform_Extension` | `24` (`0x18`) | `56` | `4` | `4` | Custom XLA pass registration, listing & execution |
| `3` | `PJRT_HostMemoryAllocator_Extension` | `23` (`0x17`) | `32` | `1` | `1` | Pinned host DMA memory allocator handle |
| `4` | `PJRT_MultiSlice_Extension` | `22` (`0x16`) | `64` | `5` | `5` | Multi-slice config queries & serialization |
| `5` | `PJRT_Collectives_Extension` | `21` (`0x15`) | `96` | `9` | `9` | Multi-rank `AllReduce`, `ReduceScatter`, `AllGather`, `AllToAll`, `CollectivePermute` |
| `6` | `PJRT_AbiVersion_Extension` | `20` (`0x14`) | `120` | `12` | `12` | Runtime & executable ABI compatibility & proto codecs |
| `7` | `PJRT_Shardings_Extension` | `19` (`0x13`) | `40` | `2` | `2` | Serialized `xla.OpSharding` parameter/output queries |
| `8` | `PJRT_Megascale_Extension` | `18` (`0x12`) | `288` | `33` | `28` | Multi-slice DCN context, topology, barriers, slice discovery & telemetry |
| `9` | `PJRT_TpuExecutable_Extension` | `17` (`0x11`) | `96` | `9` | `8` | `HloModuleProtoWithConfig`, memory stats, cost analysis & compilation env |
| `10` | `PJRT_TpuTopology_Extension` | `16` (`0x10`) | `280` | `32` | `32` | Subslice topology, chip/core/host coordinates, routing strategy & ICI reachability |
| `11` | `PJRT_Callback_Extension` | `14` (`0x0e`) | `40` | `2` | `2` | Host callback registration & invocation |
| `12` | `PJRT_PhaseCompile_Extension` | `9` (`0x09`) | `192` | `21` | `21` | 5-phase compilation & `PJRT_Relocatable_*` compile/deserialize/link |
| `13` | `PJRT_CrossHostTransfers_Extension` | `12` (`0x0c`) | `56` | `4` | `4` | Cross-host buffer send/receive & remote-device copies |
| `14` | `PJRT_ExecutableMetadata_Extension` | `13` (`0x0d`) | `40` | `2` | `2` | Serialized executable metadata query & teardown |
| `15` | `PJRT_MemoryDescriptions_Extension` | `6` (`0x06`) | `40` | `2` | `2` | Generation-specific memory space descriptions (`HBM`, `VMEM`, `pinned_host`) |
| `16` | `PJRT_Layouts_Extension` | `4` (`0x04`) | `80` | `7` | `7` | Tiled device/parameter/output OpenXLA HLO layout serialization |
| `17` | `PJRT_RawBuffer_Extension` | `8` (`0x08`) | `80` | `7` | `7` | Raw HBM alias buffers with offset H2D/D2H transfers |
| `18` | `PJRT_Profiler_Extension` | `1` (`0x01`) | `40` | `2` | `1` (+ `11` in `PLUGIN_Profiler_Api`) | `PLUGIN_Profiler_Api` (`104` B) live `XSpace` capture + `traceme_context_id` |
| **Total** | **18 Linked Extensions** | — | **`1,688` B** *(+ `104` B profiler)* | **`157`** | **`150`** *(+ `11` profiler = `162` golden fns)* | **100% struct-size, `ext_type`, and slot parity** |

---

### 4. 1:1 Protobuf Schema Synchronization (`protox` + `prost-build`)

All schemas compile directly into Rust `OUT_DIR` via 6 Tarjan-SCC workspace shards (`crates/libtpu-proto-s0..s5`), keeping peak `rustc` RSS bounded while preserving zero hand-written `*Proto` structs (enforced bidirectionally by `scripts/pre_commit.py proto-sync`):

| Schema Source | `.proto` Files | Notes |
| :--- | :---: | :--- |
| [`docs/reverse_engineering/protos/`](docs/reverse_engineering/protos/) | `735` | Topologically closed `0.0.54` `protodesc_cold` carve (`libtpu.so` `735` descriptors + `sdk.so` `12` descriptors, including `stepwatch.proto`, `llo_pacchetto_trace.proto`, `calling_convention_config.proto`, and `MegascaleErrorDigestEvent`) |
| [`protos/libtpu_ext/`](protos/libtpu_ext/) | `6` | Canonical `proto3` schemas (`deepsea_ext`, `hlo_passes`, `megascale_ext`, `pjrt_ext`, `tpu_ext`, `xplane_ext`) for pure-Rust compiler/runtime wire metadata |
| **Total (1:1 Synchronized)** | **`741`** | `0` hand-written `*Proto` structs; `0` unregistered messages; runtime `prost-reflect` + canonical ProtoJSON/textproto transcoding |

---

### 5. Supported Cloud TPU Generations (`v2`–`v7x`) & Hardware CSR Maps

All 8 Cloud TPU architectures modeled in [`crates/libtpu-types/src/types/hardware.rs`](crates/libtpu-types/src/types/hardware.rs) and [`docs/reverse_engineering/csr_register_map.json`](docs/reverse_engineering/csr_register_map.json) (all under Google PCIe Vendor ID `0x1ae0`):

| Generation | Codename / ISA | ASIC Family | PCIe Device ID | Kernel Driver | Hardware ABI | MXU Array | HBM / Logical Device | VMEM / Core | TensorCores / SparseCores (per Chip) | Static `.lrodata` CSRs | Mapped BAR0/GCSR Registers |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | ---: | ---: |
| **TPU v2** | Jellyfish (`jfc`) | `jxc` | `0x0027` | Gasket (`0xDC`) | `0x10000` (`65536`) | `128×128` | `8 GiB` (`16 GiB`/chip) | `16 MiB` | `2` / `0` *(BarnaCore)* | `3,808`¹ | `102` |
| **TPU v3** | Dragonfish (`dfc`) | `jxc` | `0x0027` | Gasket (`0xDC`) | `0x10000` (`65536`) | `128×128` | `16 GiB` (`32 GiB`/chip) | `16 MiB` | `2` / `0` *(BarnaCore)* | `3,808`¹ | `102` |
| **TPU v4** | Pufferfish (`pfc`) | `pfc` | `0x005e` | Gasket / VFIO | `0x10001` (`65537`) | `128×128` | `32 GiB` | `32 MiB` | `2` *(Megacore)* / `4` | `25,388` | `107` |
| **TPU v4lite** | Pufferfish Lite (`pfc`) | `plc` | `0x0056` | Gasket / VFIO | `0x10001` (`65537`) | `128×128` | `16 GiB` | `16 MiB` | `1` / `0` | `11,619` | `48` |
| **TPU v5e** | Viperfish Lite (`vfc`) | `vlc` | `0x0063` | VFIO (`0x3B`) | `0x10001` (`65537`) | `128×128` | `16 GiB` | `32 MiB` | `1` / `2` | `7,964` | `31` |
| **TPU v5p** | Viperfish (`vfc`) | `vfc` | `0x0062` | VFIO (`0x3B`) | `0x10003` (`65539`) | `128×128` | `95 GiB` | `64 MiB` | `2` *(Megacore)* / `4` | `52,644` | `1,078` |
| **TPU v6e** | Ghostfish / Trillium (`gfc`) | `glc` | `0x006f` | VFIO (`0x3B`) | `0x10003` (`65539`) | `256×256` | `32 GiB` | `64 MiB` | `1` / `2` | `37,094` | `551` |
| **TPU7x** | Ironwood (`iwc`) | `gfc` | `0x0076` | VFIO (`0x3B`) | `0x10003` (`65539`) | `256×256` | `192 GiB` | `64 MiB` | `2` *(Megacore)* / `4` | `56,412` | `523` |
| **Total** | **6 ISA Codecs** | **7 Families** | **8 Gen SKUs** | **VFIO + Gasket** | **3 HW ABIs** | — | — | — | — | **`194,929` unique** (`198,737` summed¹) | **`2,542`** |

> ¹ `TPU v2` and `TPU v3` share the same `3,808`-entry `jxc` static CSR table (`198,737 - 3,808 = 194,929` unique static CSR descriptors across all generations).

---

## Quick Start

### 1. Rust Workspace (`rustc >= 1.85`, Edition 2024)

```bash
cargo build --workspace --all-targets
cargo test --workspace --all-targets
```

### 2. Multi-Framework Showcases (`JAX 0.12.1`, `TensorFlow 2.22.0`, `PyTorch 2.15.0 + TorchTPU 0.3.0`)

```bash
pip install -e .
python3 examples/jax_tpu_showcase.py --json
python3 examples/tensorflow_tpu_showcase.py --json
python3 examples/torchtpu_showcase.py --json
python3 examples/keras_tpu_showcase.py --json
python3 examples/llm_serving_tpu_showcase.py --json
python3 examples/multi_framework_dlpack_interop.py --json
cargo run -p libtpu-c-api --example pjrt_v0119_showcase
```

#### JAX (`jax==0.12.1`)

```python
import libtpu

# Point JAX / OpenXLA at the compiled pure-Rust libtpu shared library
libtpu.configure_library_path(for_jax=True)
libtpu.set_init_args("--tpu_generation=v6e", "--tpu_chips_per_host_bounds=2,2,1")

import jax
import jax.numpy as jnp

dev0 = jax.devices("tpu")[0]
x = jax.device_put(jnp.array([[1.0, 2.0], [3.0, 4.0]], dtype=jnp.bfloat16), dev0)
print(jax.jit(lambda m: jnp.matmul(m, m))(x))
```

#### TensorFlow (`tensorflow==2.22.0` / `TPUStrategy`)

```python
import libtpu

libtpu.configure_library_path(for_tensorflow=True)

import tensorflow as tf

resolver = tf.distribute.cluster_resolver.TPUClusterResolver(tpu="local")
tf.config.experimental_connect_to_cluster(resolver)
tf.tpu.experimental.initialize_tpu_system(resolver)
strategy = tf.distribute.TPUStrategy(resolver)
```

#### PyTorch (`torch==2.15.0` + `torch-tpu==0.3.0`)

```python
import libtpu

# Configure TPU_LIBRARY_PATH prior to importing torch and torch_tpu
libtpu.configure_library_path(for_torchtpu=True)

import torch
import torch_tpu  # Registers torch.device("tpu") & backend="tpu"

x = torch.randn((8, 32), device="tpu", dtype=torch.bfloat16)
step = torch.compile(lambda a: torch.matmul(a, a.transpose(0, 1)), backend="tpu")
print(step(x))
```

### 3. C11 & C++20 Zero-Exception SDK (`-fno-exceptions -fno-rtti`)

```bash
cmake -B cpp/build -S cpp -DENABLE_COVERAGE=ON
cmake --build cpp/build
ctest --test-dir cpp/build --output-on-failure
```

### 4. Cloud TPU Experiment Runner (`./scripts/experiment_runner.sh`)

[`scripts/experiment_runner.sh`](scripts/experiment_runner.sh) (and Windows batch counterpart [`scripts/experiment_runner.cmd`](scripts/experiment_runner.cmd)) orchestrates real and ephemeral Cloud TPU VMs (`v6e` / `ct6e`, `v5e` / `ct5lp`, `v5p` / `ct5p`, `v4-8`, `v3-8`, `v2-8` across both `--mode=tpu-vm` and `--mode=gce-instance`) following `libscript` (`experiments/libtpu-pjrt`) engineering standards:

- **Idempotent Lifecycle & Quota Discovery**: `discover` probes live Cloud TPU & GCE capacity across zones/SKUs, `provision` scans all `--zones` candidates before creating anything (adopting `READY`/`RUNNING`/`PENDING` VMs or starting `STOPPED` VMs without duplicate creation), `deprovision` pulls final logs and exits cleanly when already absent, and all status/metadata/symlink updates are atomic.
- **Automatic `gcloud` Bootstrap via `libscript`**: If `gcloud` is not found in `PATH`, the runner automatically checks cached `${LIBSCRIPT_HOME}/google-cloud-sdk` paths and installs `google-cloud-sdk` idempotently via `../libscript/libscript.sh install google-cloud-sdk latest` (or `libscript.cmd` on Windows).
- **RAM-Disk Staging, Live 107-Workload & 4-Generation Matrix Differential Suites, Pod Collectives, and Continuous `rsync`**: Compiles and tests inside remote `/dev/shm/libtpu-exp` (avoiding boot-disk exhaustion), executes the 2-round 107-workload isolated JAX `0.12.1` differential suite (`diff-jax --include-llm-scale` via [`scripts/live_jax_differential.py`](scripts/live_jax_differential.py)), the 3-framework differential & `--llm-hidden-dim` training suite (`diff-frameworks` via [`scripts/live_framework_differential.py`](scripts/live_framework_differential.py)), 4-generation multi-zone matrix sweeps (`diff-matrix` across `v4-8`, `v5litepod-4`, `v5p-8`, `v6e-4`), and multi-host optical OCS pod sweeps (`provision-pod` / `diff-pod-collectives` / `deprovision-pod`), automatically refreshing [`BENCHMARKS.md`](BENCHMARKS.md) and syncing logs/results into `./logs/<vm_name>/`.

```bash
# Discover available Cloud TPU / GCE capacity or provision idempotently
./scripts/experiment_runner.sh discover --project-id=multiml
./scripts/experiment_runner.sh provision multiml us-east5-a tpu-v6e-vm ct6e-standard-4t

# Check live VM status (e.g., PENDING, PROVISIONING, READY, RUNNING, NOT_FOUND) in text, --short, or --json format
./scripts/experiment_runner.sh status --project-id=multiml --zone=us-east5-a --vm-name=tpu-v6e-vm
./scripts/experiment_runner.sh status multiml us-east5-a tpu-v6e-vm --short

# Build release artifacts/wheel, provision isolated JAX/TF/TorchTPU venvs, run examples, and run differential suites
./scripts/experiment_runner.sh setup-frameworks-remote multiml us-central2-b tpu-v6e-vm
./scripts/experiment_runner.sh run-examples multiml us-central2-b tpu-v6e-vm
./scripts/experiment_runner.sh diff-frameworks multiml us-central2-b tpu-v6e-vm --include-llm-scale
./scripts/experiment_runner.sh diff-jax multiml us-central2-b tpu-v6e-vm
./scripts/experiment_runner.sh all --project-id=multiml --zone=us-east5-a --vm-name=tpu-v6e-vm --size=v6e-4

# Sync final logs/results to ./logs/tpu-v6e-vm/, delete the temporary TPU VM idempotently, and verify zero active TPUs remain
./scripts/experiment_runner.sh deprovision multiml us-east5-a tpu-v6e-vm
./scripts/experiment_runner.sh audit-no-active-tpus --project-id=multiml
```

For full Rust, C11, C++20, Python `libtpu.sdk` (`tpumonitoring`, `slice`, `tpuz`, `debug`, `diagnostics`), and environment-variable examples, see **[`USAGE.md`](USAGE.md)**.

---

## Repository Layout

| Path | Scale | Description |
| :--- | :---: | :--- |
| [`crates/libtpu-types/`](crates/libtpu-types/) & [`crates/libtpu-proto/`](crates/libtpu-proto/) | `68` `.rs` files · `35.0K` lines | Foundational leaf crates: single unified `207`-variant `derive_more` `LibTpuError` (`<= 96` B) + `LibTpuErrorStatusProtoExt`, all `29` OpenXLA `ElementType` codecs (`FP4`/`MXFP8` `E8M0`), checked silicon/address/ISA/WGSL newtypes, lock-free `MonotonicInstant`, and `protodesc_cold` schema catalog. |
| [`crates/libtpu-hal/`](crates/libtpu-hal/), [`crates/libtpu-compiler/`](crates/libtpu-compiler/), [`crates/libtpu-distributed/`](crates/libtpu-distributed/) & [`crates/libtpu-elf/`](crates/libtpu-elf/) | `56` `.rs` files · `40.0K` lines | Parallel leaf/mid-tier crates: `TpuInitConfig` (incl. `WgslDispatchMode` & `WgpuPowerPreferenceKind`), `16 MiB` (`13`-bucket) `EphemeralSmallHbmPool`, relocation-free Brotli-11 `194,929` static CSRs + `2,542` mapped BAR0/GCSR registers, degree-3 minimax `VpuTranscendentalProfile` ROMs, MLIR/StableHLO/HLO AST + `winnow` lexer + `TpuOpCode`, HTTP/2 gRPC `CoordinationService` (`19` RPCs) + `CoordinationFrameTransport` + pipelined torus collectives, and ELF64/Mach-O/Brotli/`protodesc_cold` forensics. |
| [`crates/libtpu-core/`](crates/libtpu-core/) | `385` `<2K`-LoC `.rs` files · `301.6K` lines | Pure-Rust PJRT engine, compiler middle-end/LLO/DeepSea ISA, dual `WGSL` compute engine, HAL drivers & `1:1` workspace facade: `SharedTpuRuntimeState` (`PhysicalHardwarePmuProfiler`, `PtpOcsClockCorrelationPort`, `MultiHostXSpaceMergerPort`), MLIR v1–v6/VHLO/Shardy/Mosaic frontend, XLA-TPU middle-end (`MegatronTp*`, `FlashAttention*`, `FusedOptimizerStepPass`, `IronwoodMxBlockScalePort`, `SparseCoreEmbeddingUpdateFusionPass`, `PrngBitwiseFusionPass`) & MSA, LLO + DeepSea hardware VLIW (`jfc`–`iwc`) & `SparseCore` (`SCS`/`TAC`/`TEC` + `BarnaCore`) bit-packers, `hal/wgsl/*` (`WgslStructuredLowerer` + `@workgroup_size(128, 1, 1)` `WgslRawVliwVm`), `LinuxDeviceHal` (`PhysicalPosixHardwareBackend`, `PhysicalChipBringUpSequencer`, `PhysicalHibDmaEngine`, `IndexedSparseCoreSgDmaPort`, `P2pDmaBufStreamPort`, `SafetensorsP2pLoaderPort`, 5-proof `real_silicon_proof` gate) + SIMD-optimised `VirtualVfioGasketDevice` (`32×32×32` `AMX-BF16`/`AVX-512_BF16`/`AVX2`/`8×16` & `4×16` `BFMMLA`/P-core lock-free Apple Accelerate `BNNSMatMul`/`NEON`/`WasmSimd128`, `PackedPanelCache`, vectorized `FlashAttention` backward tiles, Pallas Ragged Paged KV-Cache, hash-probed `SparseCore` deferred sub-gathers), and physical `ICI` + `OpticalOcsPodTransportPort` / `HierarchicalMultiRackOcsPort` pod collectives. |
| [`crates/libtpu-c-api/`](crates/libtpu-c-api/) | `74` `<2K`-LoC `.rs` files · `58.6K` lines | ABI-exact `#[repr(C)]` C FFI (`libtpu.so` / `.dylib` / `tpu.dll` / `libtpu.a`): `GetPjrtApi` `v0.119` (`1,144` B 64-bit / `576` B 32-bit `wasm32`), inline `SmallVec` `PJRT_Buffer` handle layouts, loop-safe `PJRT_TPU_LIBRARY_PATH` proxy, all 18 chained extensions, `GetLibtpuSdkApi`, `TpuDriver_*`, `TfTpu_*`, `71` `libtpu_rs_*` helpers (`548` C exports via linker version scripts + `-Wl,--exclude-libs,ALL` + shared cold FFI trampolines, 100% `ffi_catch_unwind`). |
| [`crates/libtpu-py/`](crates/libtpu-py/) | `4` `.rs` files · `3.2K` lines | `PyO3` (`abi3-py39` + PEP 703 `Py_MOD_GIL_NOT_USED` free-threaded `3.14t`/`3.15t` + `Pyodide` `wasm32-unknown-emscripten`) native CPython extensions (`libtpu._C`, `libtpu/sdk.so`) + zero-copy `DLManagedTensor` capsule bridge. |
| [`crates/libtpu-wgpu/`](crates/libtpu-wgpu/) & [`crates/libtpu-web/`](crates/libtpu-web/) | `14` `<2K`-LoC `.rs` files · `7.9K` lines + [`examples/web_playground/`](examples/web_playground/) | Cross-platform `wgpu` (`Metal`/`Vulkan`/`DX12`/Browser `WebGPU`) `WgpuTpuHal` (`RealWgpuBackend` + fault-injectable `DeterministicWgslSoftwareBackend` + `Blake3` `WgslPipelineCache` + `XSpace` harvester) and `wasm-bindgen` Browser JS/TS SDK (`1.62 MiB` `.wasm.br` zero-header `+simd128` + opt-in `SharedArrayBuffer` `SabWorkerEpochRing`). |
| [`crates/libtpu-proto-s0..s5/`](crates/proto_codegen_shared.rs) | `20` files (`14` `.rs`) · `2.0K` lines | 6 Tarjan-SCC protobuf shard crates compiling all `741` `.proto` schemas (`735` carved `0.0.54` descriptors + `6` `protos/libtpu_ext/`) 1:1 into `prost::Message` structs and enums with stripped `source_code_info`/default `json_name` Brotli-11 (`lgwin=24`) reflection. |
| [`cpp/`](cpp/) | `8` files · `14.9K` lines | Two-level CMake project (`cpp/CMakeLists.txt` + `cpp/src/CMakeLists.txt`), strict C11 header (`libtpu.h`) with `_Static_assert` tests (`test_libtpu_c11.c`), and zero-exception C++20 RAII + monadic `Result<T>` SDK (`libtpu.hpp`, `libtpu.cpp`, `test_libtpu.cpp`). |
| [`python/libtpu/`](python/libtpu/) & [`python/tests/`](python/tests/) | `43` `<2K`-LoC files · `37.6K` lines | Drop-in `libtpu` + `python3 -m libtpu --print-env` / `--info` CLI + `Pyodide` async WebGPU bridge (`_webgpu_bridge.py`) + `libtpu.sdk` (`tpumonitoring`, `slice`, `tpuz`, `debug`, `diagnostics`) + `libtpu.examples`, PEP 561 `.pyi` stubs, PEP 3118 / NumPy (`ml_dtypes`) / DLPack / zero-copy P2P tensor & `.safetensors` interop, 100% branch-covered unit tests, and live `jax` / `tensorflow` / `torchtpu` / `keras` / `llm_serving` showcase suites. |
| [`protos/libtpu_ext/`](protos/libtpu_ext/) | `6` `.proto` files | Canonical `proto3` extension schemas (including `WgslExecutableBundleProto` & `WgslRawVliwExecutionSummaryProto` in `tpu_ext.proto`) compiled 1:1 alongside `protodesc_cold`. |
| [`docs/reverse_engineering/`](docs/reverse_engineering/) | `735` `.proto` + manifests | Ground-truth `0.0.54` `protodesc_cold` `.proto` tree, `csr_register_map.json` (`V2`–`V7x`), `golden_binary_manifest.json`, `golden_struct_layouts.json`, `golden_proto_descriptors.json`, golden Cloud TPU MMIO traces, lifted DeepSea ISA bitfield specs, and ABI/kernel protocol specifications. |
| [`scripts/`](scripts/) & [`BENCHMARKS.md`](BENCHMARKS.md) | `20` `<2K`-LoC scripts · `27.3K` lines | `experiment_runner.{sh,cmd}`, `live_jax_differential.py` (107-workload Cloud TPU JAX `0.12.1` harness), `live_framework_differential.py` (3-framework Cloud TPU `0.0.54` & `--llm-hidden-dim` harness), `virtual_tpu_cpu_benchmarks.py` & `emulated_tpu_benchmark_tables.py` (25-workload emulated-TPU vs. native-CPU differential, 18-row SIMD scaling & 5-check pre-quota bug-detection suite), `web_wgsl_benchmark_tables.py` & `_pre_commit_wasm.py` (WebGPU/WGSL 4-way parity tables & `wasm32` `simd128`/`wasip1`/`wasip2`/`.wasm.br` gates), `update_benchmarks.py`, `pre_commit.py`, `maturin_backend.py`, `fetch_artifacts.py`, `sync_oss_anchors.py`, `re_extract.py`, `ghidra_lift_isa_and_abi.py`, and `differential_oracle.py`. |

---

## Verification & Quality Gates

Every commit is gated by [`scripts/pre_commit.py`](scripts/pre_commit.py) and [`.github/workflows/ci.yml`](.github/workflows/ci.yml) across Linux (`ubuntu-latest`), macOS (`macos-latest`), and Windows (`windows-latest`), enforcing:

- **100.0% Documentation Coverage (`139,053 / 139,053` items)**: Across every file, module, struct/class/enum, field, function, and parameter in Rust (`131,202 / 131,202` items via `cargo doc` `-D missing_docs` + nightly `rustdoc` JSON + AST `# Arguments` & `# Safety` auditor across all 17 crates), Python (`4,856 / 4,856` items via `ruff` Google pydocstyle `D` + AST parameter/return auditor across `.py` & `.pyi`), C11/C++20 (`2,995 / 2,995` items via `doxygen` `WARN_AS_ERROR = YES`, `WARN_NO_PARAMDOC = YES` + XML parameter auditor), and TypeScript (`/** @module ... */` JSDoc + strict `tsc --noEmit` across `examples/web_playground/`).
- **100.0% Function, Line, and Branch/Region Test Coverage**: Verified via `cargo +nightly llvm-cov --workspace --branch` (Rust: `100.0%` across `153,443 / 153,443` lines, `11,050 / 11,050` functions, and `23,534 / 23,534` branches across all 17 crates), `pytest --cov=libtpu --cov=scripts --cov=examples --cov-branch --cov-fail-under=100` (Python: `100.0%` across `13,510 / 13,510` statements and `3,830 / 3,830` branches across `111 / 111` passed tests covering `python/libtpu`, `examples/`, and `scripts/`, including live `jax`, emulated-TPU CPU differential & `--print-env` CLI tests, `Pyodide` WebGPU bridge & `wasm32` gate tests, and offline `TPU7x` Ironwood default, un-elided, `FP4`/`MXFP8` Pallas Mosaic, backward `FlashAttentionGrad`, and PTP/OCS `PMU` `XSpace` tests), and `llvm-profdata` + `llvm-cov` + ASan/LSan/UBSan (C11/C++20: `100.0%` across `2,271 / 2,271` lines, `293 / 293` functions, `172 / 172` branches, and `593 / 593` regions), with zero `coverage(off)` on production code and zero `# pragma: no cover`.
- **Strongest Lints, `wasm32` Multi-Target Gates, `<= 2,000`-LoC Modularity, Zero Panics & Single `derive_more` Error Enum**:
  - Workspace [`Cargo.toml`](Cargo.toml) and [`clippy.toml`](clippy.toml) enforce `all`, `pedantic`, `nursery`, and `cargo` Clippy lints at `deny`, **`forbid`** `missing_docs`, `unsafe_op_in_unsafe_fn`, `unwrap_used`, `expect_used`, `panic`, `todo`, `unimplemented`, `unreachable`, `dbg_macro`, `missing_docs_in_private_items`, `missing_errors_doc`, `missing_panics_doc`, `missing_safety_doc`, and `undocumented_unsafe_blocks` (with AST scans extending zero-`unwrap`/zero-`panic!` even into `#[cfg(test)]` and `build.rs`), verify `wasm32-unknown-unknown` (`+simd128` and `--features wasm-threads`), `wasm32-wasip1`, `wasm32-wasip2`, and release `libtpu_web.wasm.br` (`1.62 MiB <= 6.00 MiB` budget) via [`scripts/_pre_commit_wasm.py`](scripts/_pre_commit_wasm.py), and cap every tracked `.rs` and `.py` file at `<= 2,000` lines ([`workspace_file_line_limits.rs`](crates/libtpu-types/tests/workspace_file_line_limits.rs)).
  - Zero `anyhow`, `thiserror`, `eyre`, `miette`, or `snafu`: every fallible Rust API returns `Result<T, LibTpuError>` (`size_of::<LibTpuError>() <= 96`) powered solely by `derive_more`.
  - Python passes `mypy --strict` (including shadowed `.py`/`.pyi` pairs) and `ruff check`; C11/C++20 build cleanly under `-Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow -Wnull-dereference -Wformat=2 -Werror` (`-fno-exceptions -fno-rtti` for C++20).
- **1:1 Protobuf Sync (`proto-sync`), Binary ABI Gate (`abi`) & Benchmark Gate (`benchmarks`)**: Verifies bidirectional field/tag parity across all `741` `.proto` files (`735` carved `0.0.54` descriptors + `6` `protos/libtpu_ext/`), dynamically inspects the compiled shared library via `ctypes.CDLL` and symbol-table export manifests across all `75` Google `libtpu.so` exports (`79` ABI-gated exports including `sdk`), `138` `PJRT_Api` `v0.119` slots (`1,144` B), all `18` chained PJRT extension descriptors, `LibtpuSdk_Api` (`144` B), and `TpuDriverFn` (`224` B), and enforces zero table/JSON drift plus hard footprint/latency/parity budgets in [`BENCHMARKS.md`](BENCHMARKS.md).

Run the entire 8-stage local verification suite with:

```bash
python3 scripts/pre_commit.py all --check
```

---

## License

Licensed under either of:

- Apache License, Version 2.0 ([`LICENSE-APACHE`](LICENSE-APACHE) or <http://www.apache.org/licenses/LICENSE-2.0>)
- MIT license ([`LICENSE-MIT`](LICENSE-MIT) or <http://opensource.org/licenses/MIT>)

at your option.

### Contribution

Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in the work by you, as defined in the Apache-2.0 license, shall be
dual licensed as above, without any additional terms or conditions.
