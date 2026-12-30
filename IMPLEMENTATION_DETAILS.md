# `libtpu-rs` Implementation Details & Reference Tables

This document contains the low-level implementation details, side-by-side comparison matrices, binary/wheel footprint breakdowns, C ABI symbol & PJRT extension inventories, protobuf schema counts, 8-generation hardware CSR maps, Cloud TPU VM runner reference, repository layout, and verification gate totals for **`libtpu-rs`** (`v0.0.55`, `PJRT_Api` `v0.120`, `TpuRuntimeAbi` `v168`, `StableHLO` `v1.27.4`).

For a high-level introduction see [`README.md`](README.md); for framework & SDK tutorials see [`USAGE.md`](USAGE.md); for crate/compiler design see [`ARCHITECTURE.md`](ARCHITECTURE.md); and for empirical measurements see [`BENCHMARKS.md`](BENCHMARKS.md).

[Comparison vs. Official `libtpu`](#how-libtpu-rs-compares-to-googles-official-libtpu) · [File Sizes](#binary--wheel-file-size-comparison) · [Vertical Stack](#vertical-stack--17-crate-architecture) · [Provenance & Linux Drivers](#live-cloud-tpu-matrix-provenance-semantics--linux-hardware-drivers) · [ABI & Symbol Tables](#abi-versions-mapped-symbols--schema-tables) · [Cloud TPU Runner](#cloud-tpu-experiment-runner) · [Repository Layout](#repository-layout) · [Verification Gates](#verification--quality-gates)

---

## How `libtpu-rs` Compares to Google's Official `libtpu`

| Dimension | Google `libtpu` (`v0.0.55`, Official) | `libtpu-rs` (`v0.0.55`, Clean-Room Rust) |
| :--- | :--- | :--- |
| **License & Source** | Closed-source proprietary binary (PyPI wheel only) | **Open-source**, dual-licensed **`Apache-2.0 OR MIT`** |
| **Implementation Language** | Proprietary C++ (`543,099` `.eh_frame` FDEs, `752,460+` internal ELF symbols) | **Pure Rust** (Edition 2024, `rustc >= 1.85`, 33 core external crates + leaf-isolated `wgpu` / `wasm-bindgen`, zero C++ runtime dependencies) |
| **Memory & Panic Safety** | Unaudited C++ memory/exception boundary | Zero `.unwrap()` / `.expect()` / `panic!()` / `anyhow` / `thiserror`; single 213-variant `LibTpuError` (`derive_more`, `<= 96` B); 100% `ffi_catch_unwind` on every `extern "C"` boundary & `Result<T, JsValue>` across `wasm-bindgen` |
| **OS, GPU & Web Targets** | **Linux `x86_64` only** (`manylinux_2_31_x86_64`) | **Cross-platform + Web**: Linux (`x86_64`, `aarch64`), macOS (`arm64`), Windows (`x86_64-pc-windows-msvc`), Browser **`WebGPU` + `WGSL`** (`wasm32-unknown-unknown` `+simd128` & `SharedArrayBuffer` workers), **`Pyodide`** (`wasm32-unknown-emscripten`), **`WASI`** (`wasip1`/`wasip2`), & native **`wgpu`** (`Metal` / `Vulkan` / `DX12`) |
| **Python ABI & Versions** | CPython `3.11`–`3.15` (`7` per-version wheels: `cp311`–`cp315`, `cp314t`/`cp315t`) | CPython **`>=3.9`** via single **`abi3-py39`** wheel + PEP 703 free-threaded **`cp314t`/`cp315t`** (`Py_MOD_GIL_NOT_USED`) + **`Pyodide`** (`emscripten_*_wasm32.whl`) |
| **Language SDKs & Interop** | Python (`libtpu` + nanobind `sdk.so`) + undocumented C symbols | **Rust** (`libtpu-core`, `libtpu-wgpu`), **C11** ([`libtpu.h`](cpp/src/libtpu.h)), **C++20** ([`libtpu.hpp`](cpp/src/libtpu.hpp) RAII + `Result<T>`), **Python** (`PyO3` + PEP 561 `.pyi` stubs + DLPack / PEP 3118 / NumPy `ml_dtypes` + async `Pyodide` WebGPU bridge), **TypeScript / JavaScript** (`libtpu-web` `wasm-bindgen`) |
| **Compute Execution & Hardware Provenance** | Requires physical Cloud TPU PCIe hardware on Linux (`/dev/vfio` or `/dev/accel`); executes tensor compute on physical `TensorCore` / `MXU` silicon (`197–918 TFLOP/s` per chip) via SR-IOV VF `FirmwareQueue` / BAR2 `UHI` + `continuation_bootloader` | **Direct SR-IOV VF `FirmwareQueue` / `v4` BAR2 `UHI` + `ContinuationEngine` physical `MXU` bring-up** (in active live Cloud TPU verification, zero external firmware blobs needed), multi-core **host CPU SIMD runtime** (`ComputeExecutionProvenance::HostCpuSimdRuntime`: `AMX-BF16` / `AVX-512_BF16` / `BFMMLA` / `NEON`, `25 / 25` CPU benchmark wins & `8.70×` warm geomean vs. native CPU backends), **`wgpu` / `WebGPU` (`WGSL`) & `WasmSimd128`**, or **`PJRT_TPU_LIBRARY_PATH`** external PJRT delegation; **fails fast** (`0` CPU fallback) under `LIBTPU_REQUIRE_REAL_HARDWARE=1` whenever physical silicon execution is unavailable |
| **PJRT C ABI Compatibility** | `PJRT_Api` `v0.120` (`1,144` B, `138` slots), `PJRT_TPU_LIBRARY_PATH` proxy, `18` extensions, `75` `.dynsym` C exports | **100% binary ABI parity** (`PJRT_Api` `v0.120`, loop-safe `PJRT_TPU_LIBRARY_PATH` proxy, `18` extensions, `75/75` `.dynsym` exports) + backward-compatible `struct_size` negotiation (`v0.54..=v0.120`) |
| **Core Library Size** | `libtpu.so`: **`455.21 MiB`** (`477,323,520` B / `477.32 MB`) | Stripped `libtpu.so` (Linux `x86_64`): **`14.49 MiB`** (**`31.41×` smaller**, guarded `<= 17.50 MiB`); stripped `libtpu.dylib` (macOS `arm64`): **`10.11 MiB`** (**`45.00×` smaller**, guarded `<= 13.25 MiB`) |
| **Python Wheel Size** | `139.39 MiB` (`146,158,654` B / `146.16 MB` per-CPython; `~976 MiB` across 7 wheels) | **`12.96 MiB`** full bundled drop-in `pip wheel .` `abi3-py39` wheel (**`10.75×` smaller**, guarded `<= 16.0 MiB`; **`4.11 MiB`** `_C`-only `maturin build` wheel = **`33.88×` smaller**) |
| **Introspection & Testing** | No source, no public test suite, no schema/CSR/LLO inspection API | 100% doc + 100% line/function/branch coverage; 74 ergonomic `libtpu_rs_*` C/Python introspection helpers (PCIe attachment & compute-execution provenance, host emulator counters, host SIMD capabilities, `WgslExecutableBundleProto` shader lowering, multi-host PTP/OCS-correlated `PMU` `XSpace` merging, `VFIO` BAR2 stats, zero-copy P2P tensor & sharded `.safetensors` loaders, CSR lookup, LLO disassembler, proto schema emission, fusion/donation/NUMA/silicon telemetry) |
| **Performance Profile** | `197–918 TFLOP/s` per-chip `BF16` `MXU` silicon throughput (`185.73–724.85 TFLOP/s` on `0.01–0.04` busy host cores on `8× 8192×8192` `bf16` full-matrix chains) & multi-rack optical ICI RDMA pod scaling | **Sub-millisecond pure-Rust `@jax.jit` compilation** (`7.92×`–`11.55×` faster cold compile geomean across `v4`–`v6e`, `1.44×`–`36.58×` faster 3-framework cold compiles), **`25 / 25` (`100%`) un-elided local CPU / Apple Silicon wins (`8.70×` warm geomean)** vs. `XLA:CPU` / PyTorch CPU / TF CPU / Keras 3 CPU, and **`100%` (`107 / 107` + `6 / 6` full-GEMM) JAX `0.12.1` & `0.12.2` numerical parity**; dense contractions run at host-CPU SIMD speed (`0.08–9.70 TFLOP/s` across guest host CPU cores / `1.75 TFLOP/s` on `arm64`) rather than physical `MXU` speed unless delegated via `PJRT_TPU_LIBRARY_PATH` (see **[`BENCHMARKS.md`](BENCHMARKS.md)**) |

### Binary & Wheel File Size Comparison

Official Google sizes are from [`docs/reverse_engineering/golden_binary_manifest.json`](docs/reverse_engineering/golden_binary_manifest.json) and [`docs/reverse_engineering/python_api.md`](docs/reverse_engineering/python_api.md) (`libtpu-0.0.55-cp311-cp311-manylinux_2_31_x86_64.whl`, SHA-256 `42f11fcd...`). `libtpu-rs` sizes are directly measured on `x86_64-unknown-linux-gnu` and `aarch64-apple-darwin` using Cargo's `--release` profile (`codegen-units = 1`, `strip = "symbols"`, `opt-level = "z"` across `libtpu-hal`/FFI/protobuf reflection crates) with cross-platform linker export-list version scripts, `-Wl,--exclude-libs,ALL`, and symbol stripping:

| Artifact | Official Google `libtpu` (`v0.0.55`, Linux `x86_64`) | `libtpu-rs` (`--release`, Stripped Linux `x86_64`) | `libtpu-rs` (`--release`, Stripped macOS `arm64`) | Reduction vs. Official |
| :--- | ---: | ---: | ---: | :---: |
| **Primary Runtime Library** (`libtpu.so` / `libtpu.dylib`) | `477,323,520` B (`455.21 MiB` / `477.32 MB`) | `15,195,864` B (`14.49 MiB`, `--strip-all`) | `10,606,264` B (`10.11 MiB`, `strip -x`) | **`31.41×` – `45.00×` smaller** |
| **Python Native SDK** (`_C.abi3.so` / `sdk.so`) | `38,129,344` B (`36.36 MiB`) *(FT: `36.37 MiB`)* | `9,811,888` B (`9.36 MiB`) | *Cross-platform `PyO3` `cdylib`* | **`3.89×` smaller** |
| **Drop-In Bundled Python Wheel** (`pip wheel .`, `.whl`) | `146,158,654` B (`139.39 MiB` / `146.16 MB` per-CPython) | `13,590,761` B (`12.96 MiB`, `abi3-py39`¹) | *Universal `abi3-py39` + `cp314t`/`cp315t`* | **`10.75×` smaller (`33.88×` `_C`-only)** |
| **Standalone `_C` Wheel** (`maturin build --release`) | — | `4,313,625` B (`4.11 MiB` compressed) | — | **`33.88×` smaller** |
| **Full-Parity WebAssembly SDK** (`libtpu_web.wasm.br`, Brotli-11) | *Not supported* | `1,638,171` B (`1.56 MiB`, `7.11 MiB` raw `.wasm`) | `1,638,171` B (`1.56 MiB`, `745` `.proto` + `194,929` CSRs) | **`89.22×` smaller than wheel** |
| **C++20 RAII Static Library** (`liblibtpu_cpp.a`) | *Not provided* | `508,296` B (`0.48 MiB`) | `508,296` B (`0.48 MiB`) | — |

> **How does `libtpu-rs` fit the entire runtime into `14.49 MiB` (`libtpu.so`) / `10.11 MiB` (`libtpu.dylib`)?**
> [`crates/libtpu-c-api/build.rs`](crates/libtpu-c-api/build.rs) and [`crates/libtpu-py/build.rs`](crates/libtpu-py/build.rs) emit deterministic platform linker export lists (`--version-script` + `-Wl,--exclude-libs,ALL` + `--gc-sections` + `--strip-all` on Linux ELF, `-exported_symbols_list` + `-dead_strip` on macOS Mach-O, `/DEF` + `/OPT:REF,ICF` on Windows PE) that garbage-collect all internal Rust/dependency symbols while preserving every `#[unsafe(no_mangle)] extern "C"` ABI entrypoint. Static read-only metadata and cold slow paths are further compressed via `opt-level = "z"` across `libtpu-hal`/FFI/protobuf crates, shared non-generic `#[cold] #[inline(never)]` error/FFI status trampolines, a relocation-free 28-byte-record Brotli-11 binary table (`csr_catalog_table.bin.br`) covering all `194,929` unique CSR descriptors, a single Brotli-11 hardware archive (`chip_configs_pack.bin.br`) across all `39` runtime-ABI & chip-config blobs, stripped `source_code_info` / default `json_name` Brotli-11 (`lgwin=24`) `prost-reflect` `FileDescriptorSet` reflection blobs covering all `745` `.proto` schemas, deduplicated `512`-byte `FP8 -> BF16` `.rodata` tables, and bit-packed DeepSea `jfc`–`iwc` ISA codec tables.
>
> ¹ `12.96 MiB` (`13,590,761` B compressed, guarded at `<= 16.0 MiB` in CI) is the full zero-config drop-in `pip wheel .` universal `abi3-py39` archive ([`scripts/maturin_backend.py`](scripts/maturin_backend.py)) bundling `libtpu/libtpu.so` (`14.49 MiB`, guarded at `<= 17.50 MiB`), `libtpu/sdk.so`, `libtpu/_C.abi3.so`, and `python/libtpu` so `import jax; jax.devices("tpu")` works out of the box after uninstalling official `libtpu`; `maturin build --release` without bundled `libtpu.so` produces a `4.11 MiB` (`4,313,625` B, guarded at `<= 4.75 MiB`) `_C`-only wheel.

---

## Vertical Stack & 17-Crate Architecture

`libtpu-rs` implements the complete vertical software stack of a Cloud TPU runtime inside a 17-crate parallel Rust workspace (`libtpu-proto-s0..s5`, `libtpu-types`, `libtpu-proto`, `libtpu-hal`, `libtpu-elf`, `libtpu-compiler`, `libtpu-distributed`, `libtpu-core`, `libtpu-c-api`, `libtpu-py`, `libtpu-wgpu`, and `libtpu-web`, with every `.rs` module strictly `< 2,000` lines):

- **OpenXLA PJRT C API `v0.120`, `PJRT_TPU_LIBRARY_PATH` Proxy & Multi-Version Negotiation**: Full `PJRT_Api` `v0.120` (`1,144` B, `138` function slots), loop-safe `PJRT_TPU_LIBRARY_PATH` external PJRT plugin delegation, all **18 chained TPU extensions**, `LibtpuSdk_Api` `v0.1` (`144` B, `17` slots, including `0.0.55` `MegascaleErrorDigestEvent` callbacks), `TpuDriverFn` (`224` B, `28` slots), and TensorFlow `NextPluggableDevice` (`TFNPD_InitPlugin` `176`-byte `TFNPD_Api`) & `StreamExecutor` TPU symbols (`TfTpu_*`, `TpuStatus_*`, `TpuTopology_*`, `TpuProfiler_*`, `TpuEmbeddingEngine_*`). Setting `LIBTPU_PJRT_API_MINOR_VERSION` cleanly down-negotiates older PJRT minor versions (`-1..=256`, e.g., `54` for JAX 0.4.x).
- **MLIR / VHLO / StableHLO / Shardy / Mosaic Compiler Pipeline**:
  - **Frontend**: Upstream-compliant **MLIR Bytecode v1–v6** (`ML\xefR`) reader/writer with parallel `256 KiB` `Blake3` streaming tree hashing and zero-copy `Arc<AlignedTensorSlab>` dense-resource ingestion, `winnow` textual MLIR & XLA HLO parsers, `chlo` legalizer, portable `vhlo` (`v0.9.0`–`v1.27.4`, `dot_general_v1..v3` & `ScaleSubdimensions`) upgrade/downgrade, `sdy` (Shardy) meshes/shardings, JAX `tpu` (Mosaic/Pallas `v1`–`v24`) ops, and lossless `StableHLO` ↔ `xla.HloModuleProto` bridging.
  - **XLA-TPU Middle-End & Memory Space Assignment**: `ShardyPropagationPass`, `GspmdPartitionerPass`, `DotDecomposerPass`, `ConvolutionLegalizerPass`, `(8, 128)` / `(16, 256)` `TpuLayoutAssignmentPass`, `MxuTilingPass` (`128×128` `v2`–`v5p`, `256×256` `v6e`/`v7x`), copy-on-write `@func` call inlining & single-sweep bit-vector DCE, forward/backward subgraph & whole-step fusion (`FlashAttentionPatternFusionPass`, `FlashAttentionBackwardFusionPass`, `MegatronTpBlockFusionPass`, `MegatronTpBackwardFusionPass` + `DualGemmBackwardKind`, `FusedOptimizerStepPass` + `WholeStepFusionScheduleKind`, `IronwoodMxBlockScalePort` OCP MX `FP4`/`MXFP8` `dot_general` fusion, `SparseCoreEmbeddingUpdateFusionPass`, `PrngBitwiseFusionPass`), `HloRematerializationPass`, `MemorySpaceAssignmentPass` (`HBM`/`VMEM`/`SMEM`/`CMEM` + async ping-pong DMA), `GlobalDecreasingSizeBestFitHeapSimulator`, and `MiddleEndCostModelEvaluator`.
  - **Low-Level Optimizer (LLO) & Generation-Exact Binary ISA Codecs**: `LloIr`, `SwingModuloPipeliner` (triple-buffered `AsyncDmaSlot` `MXU` tile pipelines + `DualCoreSplitM`), `LloRegisterAllocator` (with VMEM/SMEM spill splicing), 6-generation VLIW encoders/disassemblers (`JellyfishIsaCodec` `jfc`, `DragonfishIsaCodec` `dfc`, `PufferfishIsaCodec` `pfc`, `ViperfishIsaCodec` `vfc`, `GhostfishIsaCodec` `gfc`, `IronwoodIsaCodec` `iwc` including `MXFP4`/`MXFP8`), **SparseCore / BarnaCore V2 (`16` B) & V3 (`24` B)** codecs + `SC0..SC3` `SparseCoreSiliconQueuePort` & 8-bank `SPMEM` `SparseCoreSpmemOverlapPort` COO/CSR queues with `TcScOverlapSemaphorePair` across all **19** gradient optimizers, Riegeli `HighwayHash64` framing, and 5-phase `PJRT_PhaseCompile` (`PJRT_Relocatable_*`).
- **Hardware Abstraction Layer, Real CSR Maps & Cycle-Accurate Emulator**:
  - Sysfs PCIe `0x1ae0` discovery (`v2`–`v7x`), `AuthenticatedHibAttachPort` + `HibInterruptCompletionPort` (`VFIO_DEVICE_SET_IRQS` MSI-X `eventfd`), Linux `VFIO` (`0x3B`) & `Gasket` (`0xDC`) ioctl drivers, persistent `2 MiB` `VFIO_IOMMU_MAP_DMA` / `GASKET_IOCTL_MAP_BUFFER` BAR2 hugepage pinning + PCIe ACS-validated `P2pDmaBufStreamPort` & sharded `.safetensors` `SafetensorsP2pLoaderPort` (`VFIO_DEVICE_FEATURE_DMA_BUF` / `GASKET_IOCTL_MAP_DMABUF` + multi-queue NUMA-striped `io_uring` `IOPOLL`/`SQPOLL`) + NUMA `MPOL_BIND` H2D staging, buddy/slab HBM & `EphemeralSmallHbmPool` management, **2,542** mapped BAR0/GCSR register offsets, and non-Unix anonymous BAR/event-pipe abstractions for macOS & Windows.
  - **`VirtualVfioGasketDevice`**: Executes compiled binary VLIW & SparseCore bitstreams over `[8, 128]` VPU lanes (`0–1 ULP` `VpuDenormalFlushMode` + silicon-calibrated `<= 1.0e-06` `VpuTranscendentalProfile`), `128×128`/`256×256` MXU systolic arrays (plus outer-session `32×32×32` `AMX-BF16`, `AVX-512_BF16`, `AVX2`, Apple AMX `BNNSMatMul`, zero-spill `8×16` ARMv8.6 `BFMMLA`, `NEON`, `WasmSimd128`, and `FP4`/`MXFP8` `E8M0` LUT micro-kernels), and demand-paged `4 KiB` sparse HBM (up to `192 GiB`), emitting PTP/OCS-correlated 6-domain hardware `PMU` `XSpace` trace records.
- **Distributed Coordination, Rabenseifner 2D/3D Twisted-Torus Optical OCS ICI & Multi-Rail MegaScale DCN**:
  - Wire-compatible HTTP/2 + Protobuf gRPC client & server for all **19** `tensorflow.CoordinationService` RPCs.
  - Deadlock-free 2D torus and bidirectional 3D twisted-torus + recursive-halving/doubling (`Rabenseifner`) `OpticalOcsPodTransportPort` (`OcsSliceMeshDescriptor`) optical SerDes RDMA ICI routing (with live BFS link-fault bypass and sense-reversing atomic `MXU` <-> BAR2 `AsyncDmaSlot` collective overlap) and multi-rank `CollectiveCommunicator` (`AllReduce`, `ReduceScatter`, `AllGather`, `AllToAll`, `CollectivePermute`, `RaggedAllToAll`) across all **29 `ElementType`s** (`Pred`, `S2`/`U2`, `S4`/`U4`, `FP4` `F4E2M1FN`, all 6 `FP8` formats including `F8E8M0FNU`, `BF16`, `F16`, `F32`, `F64`, `C64`, `C128`), plus multi-rail `TCP_NODELAY` + `SO_BUSY_POLL` + `MSG_ZEROCOPY` MegaScale DCN transport and `CrossHostTransferRegistry`.
- **Unified Process-Wide Telemetry, PTP/OCS-Correlated 6-Domain `PMU` `XSpace` Profiling & Multi-Language SDKs**:
  - `SharedTpuRuntimeState` (`PmuRingCalibrationPort` + `PtpOcsClockCorrelationPort`) synchronizes live HBM usage, DMA byte counters, 6-domain hardware `PMU` counters (`PmuTelemetrySnapshot` with `ptp_clock_offset_ns` & `ocs_sync_epoch`), `VFIO` BAR2 pinning telemetry (`VfioBar2PinningStats`), compile/execute counts, debug callbacks, and multi-slice `XSpace` profiler traces (`/device:TPU:0..N`, `/sparsecore:SC:0..3`, `/ici:Router`) across both `libtpu.so` (`ctypes`/C/C++) and `libtpu._C` / `sdk.so` (`PyO3`).
- **Dual Pure-Rust `WGSL` Compute Engine, Cross-Platform `wgpu` HAL & Full-Parity WebAssembly SDK (`1.56 MiB` `.wasm.br`)**:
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
        WebSdk["crates/libtpu-web (1.56 MiB .wasm.br)<br/>Zero-Header +simd128 & Opt-In SharedArrayBuffer Workers"]
        WgpuHal["crates/libtpu-wgpu (WgpuTpuHal & WgpuRuntimePort)<br/>RealWgpuBackend (WebGPU / Metal / Vulkan / DX12) + Software Twin"]
    end

    subgraph Bindings["Language SDKs & Native Bindings"]
        PyBind["crates/libtpu-py & python/libtpu/<br/>PyO3 (abi3-py39 + PEP 703 3.14t/3.15t + Pyodide)<br/>libtpu._C & libtpu/sdk.so | DLPack / PEP 3118 / ml_dtypes"]
        CppBind["cpp/src/<br/>libtpu.h (Strict C11 + _Static_assert)<br/>libtpu.hpp (-fno-exceptions RAII + Result&lt;T&gt;)"]
    end

    subgraph CApi["crates/libtpu-c-api (libtpu.so | libtpu.dylib | tpu.dll)"]
        PjrtVtbl["GetPjrtApi() -> PJRT_Api v0.120 (1,144 B / 576 B wasm32, 138 Slots)<br/>18 Chained TPU Extensions + PJRT_TPU_LIBRARY_PATH Proxy"]
        LegacyVtbl["GetLibtpuSdkApi() (144 B, 17 Slots) & TpuDriverFn (224 B, 28 Slots)<br/>75/75 Google .dynsym Exports + 74 libtpu_rs_* Helpers (551 C Exports)"]
    end

    subgraph Core["17-Crate Parallel Pure-Rust DAG (Single 213-Variant LibTpuError via derive_more)"]
        Engine["crates/libtpu-core (pjrt/*, driver/*, runtime_state/*, hal/wgsl/*)<br/>PjrtCoreClient, SharedTpuRuntimeState, Dual WGSL Engine & 1:1 Re-Exports"]
        Compiler["crates/libtpu-compiler & libtpu-core/src/compiler/*<br/>MLIR v1-v6 / VHLO / StableHLO / Shardy / Mosaic<br/>XLA-TPU Middle-End & MSA -> LLO -> jfc..iwc VLIW & SparseCore V2/V3"]
        Dist["crates/libtpu-distributed & libtpu-core/src/distributed/*<br/>HTTP/2 gRPC CoordinationService (19 RPCs)<br/>2D/3D Twisted-Torus ICI + MegaScale DCN Collectives"]
        Hal["crates/libtpu-hal & libtpu-core/src/hal/*<br/>Sysfs PCIe 0x1ae0 + VFIO (0x3B) / Gasket (0xDC) + Non-Unix/Wasm Host<br/>2,542 Mapped BAR0/GCSR Registers & LinuxDeviceHal"]
        Elf["crates/libtpu-elf<br/>ELF64/Mach-O, .eh_frame/RTTI, Brotli CSRs & protodesc_cold Carver"]
        Proto["crates/libtpu-types, crates/libtpu-proto & crates/libtpu-proto-s0..s5<br/>LibTpuError + 29 ElementTypes + 739 protodesc_cold + 6 libtpu_ext = 745 .proto Files"]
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

---

## Live Cloud TPU Matrix, Provenance Semantics & Linux Hardware Drivers

- **Verified end-to-end across Cloud TPU VMs (`v4-8`, `v5litepod-4`, `v5p-8`, `v6e-4`) & local hosts**: Live `jax==0.12.2` and `jax==0.12.1` differential execution across all `107` functional/LLM-scale workloads (`batch_matmul_transpose_lhs_rhs` `sum == 1405.8002` parity verified across 3- and 5-property `stablehlo.dot_general` & `vhlo.dot_general_v1..v3`) plus `6` un-elided Category A full-matrix `bf16` contractions (`446 / 446` total across the 4 Cloud TPU generations, including the 8-chained `8192×8192` `bf16` benchmark with fresh rotating inputs, `OutputMemoizationPolicy::Disabled`, and `getrusage` `busy_host_cores` accounting), `3 / 3` multi-framework (`JAX 0.12.2`, `TensorFlow 2.22.1`, `PyTorch 2.15.0 + TorchTPU 0.3.0`) cold-compile & numerical parity suites, `36 / 36` LLM scale training cold-compile wins, `64 / 64` multi-host pod collective cold & warm wins, offline `TPU7x` Ironwood `FP4`/`MXFP8` Pallas Mosaic validation, C11/C++20 RAII suites (`ASan`/`LSan`/`UBSan`), and `100.00%` doc & branch-covered Rust/Python/C++ suites across Linux, macOS, and Windows.
- **Linux PCIe attachment vs. compute execution provenance**: On Linux Cloud TPU VMs, `PhysicalPosixHardwareBackend` attaches `/dev/vfio/*` (`BAR0` `4 GiB` DeepSea GCSR/HBM + `BAR4` `16 MiB` HIB/PCIe management + MSI-X `eventfd`s + SR-IOV VF `VfFirmwareQueue` at `BAR0 + 0x10000` / `0x04080` on `v5e`/`v5p`/`v6e`) and `/dev/accel*` (`BAR0` `64 MiB` + `BAR2` `2 GiB` + BAR2 `UHI` `PxcUhiDriver` + deterministic `0 -> 1 -> 0` `is_device_owned` release on `v4`), paired with `ContinuationEngine` (`ReservedSmem` + `continuation_bootloader` + `ContinuationQueue`) and `silicon_emitter` (currently in active live Cloud TPU verification; zero private-key firmware blobs required). Under `LIBTPU_REQUIRE_REAL_HARDWARE=1` (`--tpu_driver_mode=hardware`), `libtpu-rs` never falls back to host CPU threads (enforced by the 6-proof anti-emulation gate in [`crates/libtpu-core/tests/real_silicon_proof.rs`](crates/libtpu-core/tests/real_silicon_proof.rs)), while `--tpu_driver_mode=pci_attached_cpu` (and `--tpu_driver_mode=auto` whenever offline or prior to `ContinuationEngine` attach) truthfully reports `ComputeExecutionProvenance::HostCpuSimdRuntime` alongside `PciDeviceAttachmentKind::{LinuxVfioPci, LinuxGasketAccel}` (`python3 -m libtpu --info`, `libtpu.sdk.diagnostics`, C11 [`libtpu.h`](cpp/src/libtpu.h), C++20 [`libtpu.hpp`](cpp/src/libtpu.hpp)).

---

## ABI Versions, Mapped Symbols & Schema Tables

### 1. Binary ABI & Wire Protocol Versions

| Interface / Protocol | Version / Identifier | Struct Size | Slots / Entries | Verification Method |
| :--- | :--- | :---: | :---: | :--- |
| **Upstream Target Package** | Google `libtpu` **`0.0.55`** | — | SHA-256 `b9450617...09cd1f1d` (`libtpu.so`), `f5009076...8b5163c9` (`sdk.so`) | [`golden_binary_manifest.json`](docs/reverse_engineering/golden_binary_manifest.json) |
| **`PJRT_Api` (Core Vtable)** | **`v0.120`** (`major=0, minor=120`; negotiable `-1..=256` via `LIBTPU_PJRT_API_MINOR_VERSION`) | `1,144` B (`0x478`; `576` B on 32-bit `wasm32`) | `138` function slots (`0x028..0x470`) | Rust `offset_of!`, C11 `_Static_assert`, C++20 `static_assert`, `ctypes` ABI hook |
| **`PJRT_Api_Version` Header** | `major=0, minor=120` | `24` B (`0x18`) | `4` fields | Compile-time layout assertions |
| **`PJRT_Extension_Base` Chain** | `18` linked TPU extensions | `24` B header + payload | `157` struct slots (`150` active in `libtpu.so`, `162` golden fns incl. profiler) | Runtime linked-list walk in `pre_commit.py abi` |
| **`PLUGIN_Profiler_Api`** | `0.0.55` XSpace Profiler API | `104` B (`0x68`) | `11` function slots | Struct layout & C11/C++20/JAX profiler tests |
| **`LibtpuSdk_Api`** | **`v0.1`** (`major=0, minor=1`) | `144` B (`0x90`) | `17` function slots (`0x08..0x88`) | Runtime vtable walk in `pre_commit.py abi` |
| **`TFNPD_Api`** *(TF NextPluggableDevice)* | TensorFlow `2.22.1` / `2.22.0` `TFNPD_InitPlugin` | `176` B (`0xb0`) | `22` 64-bit words (`XLA_TPU_JIT`, `priority = 55`) | Disassembly-matched `TFNPD_InitPlugin` test |
| **`TpuDriverFn`** *(Legacy Driver)* | Legacy `TpuDriver` C ABI | `224` B (`0xe0`) | `28` function slots | Runtime vtable walk in `pre_commit.py abi` |
| **TPU Runtime Base ABI** | **`168`** (`compiler_hash` `e3fedae1...06256b92`) | `972` B (`current_tpu_runtime_abi.binarypb`) | Features `0x10 -> 131077`, `0xfe -> 1`, `230` `FileToc` entries (+`1,174` B `stepwatch_config.textproto`) | [`golden_binary_manifest.json`](docs/reverse_engineering/golden_binary_manifest.json) |
| **MLIR Bytecode & VHLO** | `ML\xefR` **`v1`–`v6`**, VHLO **`v0.9.0`–`v1.27.4`** | — | `builtin`, `vhlo`, `stablehlo`, `chlo`, `sdy`, `tpu` (Mosaic `0.0.55` `v1`–`v24`) | Unit & live `jax` / `torch_tpu` compilation suites |
| **CPython Native Extension ABI** | **`abi3-py39`** (`>=3.9`) + **PEP 703** (`cp314t`/`cp315t`) | — | `Py_MOD_GIL_NOT_USED` slot on `Py_GIL_DISABLED` | Wheel smoke-tests in [`.github/workflows/release.yml`](.github/workflows/release.yml) |
| **Tensor Interchange Protocols** | **DLPack**, **PEP 3118**, **NumPy `__array_interface__` v3** | — | All **29** OpenXLA `ElementType`s (`ml_dtypes` `bf16`/`fp8`/`fp4`/`int4`) | [`python/tests/test_libtpu.py`](python/tests/test_libtpu.py) & [`test_phase11_python_sdk.py`](python/tests/test_phase11_python_sdk.py) |

---

### 2. Mapped & Exported Symbol Inventory

#### 2A. Google `libtpu.so` (`v0.0.55`) `.dynsym` Function Parity — **75 / 75 (100%)**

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

#### 2B. Complete `libtpu-rs` Native Export Surface — **551 C Exports (`libtpu-c-api`) + 3 CPython Initializers (`libtpu-py`)**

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
| **`libtpu-c-api`** | Ergonomic `libtpu_rs_*` C/C++/Python helpers | `74` | PCIe attachment & compute-execution provenance (`libtpu_rs_query_pci_attachment`, `libtpu_rs_query_compute_provenance`), host VM/GEMM counters (`libtpu_rs_query_host_emulator_counters`), host SIMD capability queries, `WgslExecutableBundleProto` shader lowering (`libtpu_rs_lower_hlo_to_wgsl_bundle_proto`), multi-host PTP/OCS `PMU` `XSpace` merging, `VFIO` BAR2 stats, zero-copy P2P tensor & sharded `.safetensors` loaders, CSR lookup, LLO/DeepSea disassembler, proto schema emitter, BarnaCore runner, fusion/donation/NUMA/silicon diagnostics |
| **`libtpu-c-api`** | Embedded `PyInit_sdk` compatibility export | `1` | C-ABI fallback symbol alongside `libtpu-py` |
| **`libtpu-c-api` Subtotal** | **Total `#[unsafe(no_mangle)] extern "C"` symbols** | **`551`** | Enforced via linker export manifest + `ffi_catch_unwind` on every entrypoint |
| **`libtpu-py`** (`_C` / `sdk.so`) | Native `PyO3` PEP 489 / PEP 703 module initializers | **`3`** | `PyInit__C`, `PyInit_sdk`, `PyInit_libtpu_py` (`slice`, `tpumonitoring`, `tpuz`, `debug`, `diagnostics`) |

---

### 3. Complete 18-Node PJRT Extension Chain (`GetPjrtApi()->extension_start`)

Exact linked-list order, `PJRT_Extension_Type` discriminants, byte sizes, and slot counts verified against `libtpu==0.0.55` ([`golden_struct_layouts.json`](docs/reverse_engineering/golden_struct_layouts.json)):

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
| [`docs/reverse_engineering/protos/`](docs/reverse_engineering/protos/) | `739` | Topologically closed `0.0.55` `protodesc_cold` carve (`libtpu.so` `739` descriptors + `sdk.so` `12` descriptors, including `strided_gather.proto`, `compiler_metadata_options.proto`, `topology_shape.proto`, `stepwatch.proto`, `llo_pacchetto_trace.proto`, and `MegascaleErrorDigestEvent`) |
| [`protos/libtpu_ext/`](protos/libtpu_ext/) | `6` | Canonical `proto3` schemas (`deepsea_ext`, `hlo_passes`, `megascale_ext`, `pjrt_ext`, `tpu_ext`, `xplane_ext`) for pure-Rust compiler/runtime wire metadata |
| **Total (1:1 Synchronized)** | **`745`** | `0` hand-written `*Proto` structs; `0` unregistered messages; runtime `prost-reflect` + canonical ProtoJSON/textproto transcoding |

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
| **TPU7x** | Ironwood (`iwc`) | `gfc` | `0x0076` (`0x0073`/`0x007f`) | VFIO (`0x3B`) | `0x10003` (`65539`) | `256×256` | `192 GiB` | `64 MiB` | `2` *(Megacore)* / `4` | `56,412` | `523` |
| **Total** | **6 ISA Codecs** | **7 Families** | **8 Gen SKUs** | **VFIO + Gasket** | **3 HW ABIs** | — | — | — | — | **`194,929` unique** (`198,737` summed¹) | **`2,542`** |

> ¹ `TPU v2` and `TPU v3` share the same `3,808`-entry `jxc` static CSR table (`198,737 - 3,808 = 194,929` unique static CSR descriptors across all generations).

---

## Cloud TPU Experiment Runner

[`scripts/experiment_runner.sh`](scripts/experiment_runner.sh) (and Windows batch counterpart [`scripts/experiment_runner.cmd`](scripts/experiment_runner.cmd)) orchestrates real and ephemeral Cloud TPU VMs (`v6e` / `ct6e`, `v5e` / `ct5lp`, `v5p` / `ct5p`, `v4-8`, `v3-8`, `v2-8` across both `--mode=tpu-vm` and `--mode=gce-instance`) following `libscript` (`experiments/libtpu-pjrt`) engineering standards:

- **Idempotent Lifecycle & Quota Discovery**: `discover` probes live Cloud TPU & GCE capacity across zones/SKUs, `provision` scans all `--zones` candidates before creating anything (adopting `READY`/`RUNNING`/`PENDING` VMs or starting `STOPPED` VMs without duplicate creation), `deprovision` pulls final logs and exits cleanly when already absent, and all status/metadata/symlink updates are atomic.
- **Automatic `gcloud` Bootstrap via `libscript`**: If `gcloud` is not found in `PATH`, the runner automatically checks cached `${LIBSCRIPT_HOME}/google-cloud-sdk` paths and installs `google-cloud-sdk` idempotently via `../libscript/libscript.sh install google-cloud-sdk latest` (or `libscript.cmd` on Windows).
- **RAM-Disk Staging, Live 113-Workload & 4-Generation Matrix Differential Suites, Pod Collectives, and Continuous `rsync`**: Compiles and tests inside remote `/dev/shm/libtpu-exp` (avoiding boot-disk exhaustion), executes the isolated 113-workload (`107` functional/LLM-scale + `6` Category A un-elided full-matrix GEMM) JAX `0.12.2` & `0.12.1` differential suite (`diff-jax --include-llm-scale` via [`scripts/live_jax_differential.py`](scripts/live_jax_differential.py)), the 3-framework differential & `--llm-hidden-dim` training suite (`diff-frameworks` via [`scripts/live_framework_differential.py`](scripts/live_framework_differential.py)), 4-generation multi-zone matrix sweeps (`diff-matrix` across `v4-8`, `v5litepod-4`, `v5p-8`, `v6e-4`), and multi-host optical OCS pod sweeps (`provision-pod` / `diff-pod-collectives` / `deprovision-pod`), automatically refreshing [`BENCHMARKS.md`](BENCHMARKS.md) and syncing logs/results into `./logs/<vm_name>/`.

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

---

## Repository Layout

| Path | Scale | Description |
| :--- | :---: | :--- |
| [`crates/libtpu-types/`](crates/libtpu-types/) & [`crates/libtpu-proto/`](crates/libtpu-proto/) | `80` `.rs` files · `38.4K` lines | Foundational leaf crates: single unified `213`-variant `derive_more` `LibTpuError` (`<= 96` B) + `LibTpuErrorStatusProtoExt`, orthogonal `PciDeviceAttachmentKind` / `ComputeExecutionProvenance` / `OutputMemoizationPolicy` provenance types, all `29` OpenXLA `ElementType` codecs (`FP4`/`MXFP8` `E8M0`), checked silicon/address/ISA/WGSL/`0.0.55` newtypes, lock-free `MonotonicInstant`, and `protodesc_cold` schema catalog. |
| [`crates/libtpu-hal/`](crates/libtpu-hal/), [`crates/libtpu-compiler/`](crates/libtpu-compiler/), [`crates/libtpu-distributed/`](crates/libtpu-distributed/) & [`crates/libtpu-elf/`](crates/libtpu-elf/) | `58` `.rs` files · `41.1K` lines | Parallel leaf/mid-tier crates: `TpuInitConfig` (incl. `LIBTPU_REQUIRE_REAL_HARDWARE`, `WgslDispatchMode` & `WgpuPowerPreferenceKind`), `16 MiB` (`13`-bucket) `EphemeralSmallHbmPool`, relocation-free Brotli-11 `194,929` static CSRs + `2,542` mapped BAR0/GCSR registers, degree-3 minimax `VpuTranscendentalProfile` ROMs, MLIR/StableHLO/HLO AST + `winnow` lexer + `TpuOpCode`, HTTP/2 gRPC `CoordinationService` (`19` RPCs) + `CoordinationFrameTransport` + pipelined torus collectives, and ELF64/Mach-O/Brotli/`protodesc_cold` forensics. |
| [`crates/libtpu-core/`](crates/libtpu-core/) | `391` `<2K`-LoC `.rs` files · `308.3K` lines | Pure-Rust PJRT engine, compiler middle-end/LLO/DeepSea ISA, dual `WGSL` compute engine, HAL drivers & `1:1` workspace facade: `SharedTpuRuntimeState` (`PhysicalHardwarePmuProfiler`, `PtpOcsClockCorrelationPort`, `MultiHostXSpaceMergerPort`), MLIR v1–v6/VHLO (`v0.9.0`–`v1.27.4`, `dot_general_v1..v3` & `ScaleSubdimensions`)/Shardy/Mosaic (`v1`–`v24`) frontend, XLA-TPU middle-end (`MegatronTp*`, `FlashAttention*`, `FusedOptimizerStepPass`, `IronwoodMxBlockScalePort`, `SparseCoreEmbeddingUpdateFusionPass`, `PrngBitwiseFusionPass`) & MSA, LLO + DeepSea hardware VLIW (`jfc`–`iwc`) & `SparseCore` (`SCS`/`TAC`/`TEC` + `BarnaCore`) bit-packers, `hal/wgsl/*` (`WgslStructuredLowerer` + `@workgroup_size(128, 1, 1)` `WgslRawVliwVm`), `LinuxDeviceHal` (`PhysicalPosixHardwareBackend`, `PhysicalChipBringUpSequencer`, `PhysicalHibDmaEngine`, `IndexedSparseCoreSgDmaPort`, `P2pDmaBufStreamPort`, `SafetensorsP2pLoaderPort`, 6-proof `real_silicon_proof` gate) + SIMD-optimised `VirtualVfioGasketDevice` (`32×32×32` `AMX-BF16`/`AVX-512_BF16`/`AVX2`/`8×16` & `4×16` `BFMMLA`/P-core lock-free Apple Accelerate `BNNSMatMul`/`NEON`/`WasmSimd128`, `PackedPanelCache`, vectorized `FlashAttention` backward tiles, Pallas Ragged Paged KV-Cache, hash-probed `SparseCore` deferred sub-gathers), and physical `ICI` + `OpticalOcsPodTransportPort` / `HierarchicalMultiRackOcsPort` pod collectives. |
| [`crates/libtpu-c-api/`](crates/libtpu-c-api/) | `77` `<2K`-LoC `.rs` files · `59.6K` lines | ABI-exact `#[repr(C)]` C FFI (`libtpu.so` / `.dylib` / `tpu.dll` / `libtpu.a`): `GetPjrtApi` `v0.120` (`1,144` B 64-bit / `576` B 32-bit `wasm32`), inline `SmallVec` `PJRT_Buffer` handle layouts, loop-safe `PJRT_TPU_LIBRARY_PATH` proxy, all 18 chained extensions, `GetLibtpuSdkApi`, `TpuDriver_*`, `TfTpu_*`, `74` `libtpu_rs_*` helpers (`551` C exports via linker version scripts + `-Wl,--exclude-libs,ALL` + shared cold FFI trampolines, 100% `ffi_catch_unwind`). |
| [`crates/libtpu-py/`](crates/libtpu-py/) | `4` `.rs` files · `3.2K` lines | `PyO3` (`abi3-py39` + PEP 703 `Py_MOD_GIL_NOT_USED` free-threaded `3.14t`/`3.15t` + `Pyodide` `wasm32-unknown-emscripten`) native CPython extensions (`libtpu._C`, `libtpu/sdk.so`) + zero-copy `DLManagedTensor` capsule bridge. |
| [`crates/libtpu-wgpu/`](crates/libtpu-wgpu/) & [`crates/libtpu-web/`](crates/libtpu-web/) | `14` `<2K`-LoC `.rs` files · `8.0K` lines + [`examples/web_playground/`](examples/web_playground/) | Cross-platform `wgpu` (`Metal`/`Vulkan`/`DX12`/Browser `WebGPU`) `WgpuTpuHal` (`RealWgpuBackend` + fault-injectable `DeterministicWgslSoftwareBackend` + `Blake3` `WgslPipelineCache` + `XSpace` harvester) and `wasm-bindgen` Browser JS/TS SDK (`1.56 MiB` `.wasm.br` zero-header `+simd128` + opt-in `SharedArrayBuffer` `SabWorkerEpochRing`). |
| [`crates/libtpu-proto-s0..s5/`](crates/proto_codegen_shared.rs) | `18` files (`12` `.rs`) + `2` shared codegen `.rs` · `2.2K` lines | 6 Tarjan-SCC protobuf shard crates compiling all `745` `.proto` schemas (`739` carved `0.0.55` descriptors + `6` `protos/libtpu_ext/`) 1:1 into `prost::Message` structs and enums with stripped `source_code_info`/default `json_name` Brotli-11 (`lgwin=24`) reflection. |
| [`cpp/`](cpp/) | `8` files · `15.4K` lines | Two-level CMake project (`cpp/CMakeLists.txt` + `cpp/src/CMakeLists.txt`), strict C11 header (`libtpu.h`) with `_Static_assert` tests (`test_libtpu_c11.c`), and zero-exception C++20 RAII + monadic `Result<T>` SDK (`libtpu.hpp`, `libtpu.cpp`, `test_libtpu.cpp`). |
| [`python/libtpu/`](python/libtpu/) & [`python/tests/`](python/tests/) | `46` files · `39.2K` lines | Drop-in `libtpu` + `python3 -m libtpu --print-env` / `--info` / `--info-json` CLI + `Pyodide` async WebGPU bridge (`_webgpu_bridge.py`) + `libtpu.sdk` (`tpumonitoring`, `slice`, `tpuz`, `debug`, `diagnostics`) + `libtpu.examples`, PEP 561 `.pyi` stubs, PEP 3118 / NumPy (`ml_dtypes`) / DLPack / zero-copy P2P tensor & `.safetensors` interop, 100% branch-covered unit tests, and live `jax` / `tensorflow` / `torchtpu` / `keras` / `llm_serving` showcase suites. |
| [`protos/libtpu_ext/`](protos/libtpu_ext/) | `6` `.proto` files | Canonical `proto3` extension schemas (including `WgslExecutableBundleProto` & `WgslRawVliwExecutionSummaryProto` in `tpu_ext.proto`) compiled 1:1 alongside `protodesc_cold`. |
| [`docs/reverse_engineering/`](docs/reverse_engineering/) | `739` `.proto` + manifests | Ground-truth `0.0.55` `protodesc_cold` `.proto` tree, `csr_register_map.json` (`V2`–`V7x`), `golden_binary_manifest.json`, `golden_struct_layouts.json`, `golden_proto_descriptors.json`, golden Cloud TPU MMIO traces, lifted DeepSea ISA bitfield specs, and ABI/kernel protocol specifications. |
| [`scripts/`](scripts/), [`Makefile`](Makefile), [`make.bat`](make.bat) & [`BENCHMARKS.md`](BENCHMARKS.md) | `22` scripts · `28.8K` lines | Cross-platform [`Makefile`](Makefile) & [`make.bat`](make.bat) runners, `experiment_runner.{sh,cmd}`, `live_jax_differential.py` (113-workload Cloud TPU JAX `0.12.2` & `0.12.1` harness), `live_framework_differential.py` (3-framework Cloud TPU `0.0.55` & `--llm-hidden-dim` harness), `_benchmark_integrity.py`, `_mmio_sigsegv_tracer.py`, `virtual_tpu_cpu_benchmarks.py` & `emulated_tpu_benchmark_tables.py` (25-workload emulated-TPU vs. native-CPU differential, 18-row SIMD scaling & 5-check pre-quota bug-detection suite), `web_wgsl_benchmark_tables.py` & `_pre_commit_wasm.py` (WebGPU/WGSL 4-way parity tables & `wasm32` `simd128`/`wasip1`/`wasip2`/`.wasm.br` gates), `update_benchmarks.py`, `pre_commit.py`, `maturin_backend.py`, `fetch_artifacts.py`, `sync_oss_anchors.py`, `re_extract.py`, `ghidra_lift_isa_and_abi.py`, and `differential_oracle.py`. |

---

## Verification & Quality Gates

Every commit is gated by [`scripts/pre_commit.py`](scripts/pre_commit.py) (`make check` / `make.bat check`) and [`.github/workflows/ci.yml`](.github/workflows/ci.yml) across Linux (`ubuntu-latest`), macOS (`macos-latest`), and Windows (`windows-latest`), enforcing:

- **100.0% Documentation Coverage (`117,198 / 117,198` items)**: Across every file, module, struct/class/enum, field, function, and parameter in Rust (`109,051 / 109,051` items via `cargo doc` `-D missing_docs` + nightly `rustdoc` JSON + AST `# Arguments` & `# Safety` auditor across all 17 crates), Python (`5,090 / 5,090` items via `ruff` Google pydocstyle `D` + AST parameter/return auditor across `.py` & `.pyi`), C11/C++20 (`3,057 / 3,057` items via `doxygen` `WARN_AS_ERROR = YES`, `WARN_NO_PARAMDOC = YES` + XML parameter auditor), and TypeScript (`/** @module ... */` JSDoc + strict `tsc --noEmit` across `examples/web_playground/`).
- **100.0% Function, Line, and Branch/Region Test Coverage**: Verified via `cargo +nightly llvm-cov --workspace --branch` (Rust: `100.0%` across `157,290 / 157,290` lines, `11,371 / 11,371` functions, and `24,054 / 24,054` branches across all 17 crates), `pytest --cov=libtpu --cov=scripts --cov=examples --cov-branch --cov-fail-under=100` (Python: `100.0%` across `14,047 / 14,047` statements and `4,002 / 4,002` branches across `120 / 120` passed tests covering `python/libtpu`, `examples/`, and `scripts/`, including live `jax`, benchmark-integrity & anti-memoization guards, emulated-TPU CPU differential & `--print-env` CLI tests, `Pyodide` WebGPU bridge & `wasm32` gate tests, and offline `TPU7x` Ironwood default, un-elided, `FP4`/`MXFP8` Pallas Mosaic, backward `FlashAttentionGrad`, and PTP/OCS `PMU` `XSpace` tests), and `llvm-profdata` + `llvm-cov` + ASan/LSan/UBSan (C11/C++20: `100.0%` across `2,395 / 2,395` lines, `299 / 299` functions, `228 / 228` branches, and `672 / 672` regions), with zero `coverage(off)` on production code and zero `# pragma: no cover`.
- **Strongest Lints, `wasm32` Multi-Target Gates, `<= 2,000`-LoC Modularity, Zero Panics & Single `derive_more` Error Enum**:
  - Workspace [`Cargo.toml`](Cargo.toml) and [`clippy.toml`](clippy.toml) enforce `all`, `pedantic`, `nursery`, and `cargo` Clippy lints at `deny`, **`forbid`** `missing_docs`, `unsafe_op_in_unsafe_fn`, `unwrap_used`, `expect_used`, `panic`, `todo`, `unimplemented`, `unreachable`, `dbg_macro`, `missing_docs_in_private_items`, `missing_errors_doc`, `missing_panics_doc`, `missing_safety_doc`, and `undocumented_unsafe_blocks` (with AST scans extending zero-`unwrap`/zero-`panic!` even into `#[cfg(test)]` and `build.rs`), verify `wasm32-unknown-unknown` (`+simd128` and `--features wasm-threads`), `wasm32-wasip1`, `wasm32-wasip2`, and release `libtpu_web.wasm.br` (`1.56 MiB <= 5.50 MiB` budget) via [`scripts/_pre_commit_wasm.py`](scripts/_pre_commit_wasm.py), and cap every tracked `.rs` file (`0` exceptions) and every new `.py` file at `<= 2,000` lines (with 7 pre-existing legacy `.py` modules locked behind non-growing ratchet ceilings in [`workspace_file_line_limits.rs`](crates/libtpu-types/tests/workspace_file_line_limits.rs)).
  - Zero `anyhow`, `thiserror`, `eyre`, `miette`, or `snafu`: every fallible Rust API returns `Result<T, LibTpuError>` (`size_of::<LibTpuError>() <= 96`) powered solely by `derive_more`.
  - Python passes `mypy --strict` (including shadowed `.py`/`.pyi` pairs) and `ruff check`; C11/C++20 build cleanly under `-Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow -Wnull-dereference -Wformat=2 -Werror` (`-fno-exceptions -fno-rtti` for C++20).
- **1:1 Protobuf Sync (`proto-sync`), Binary ABI Gate (`abi`) & Benchmark Gate (`benchmarks`)**: Verifies bidirectional field/tag parity across all `745` `.proto` files (`739` carved `0.0.55` descriptors + `6` `protos/libtpu_ext/`), dynamically inspects the compiled shared library via `ctypes.CDLL` and symbol-table export manifests across all `75` Google `libtpu.so` exports (`79` ABI-gated exports including `sdk`), `138` `PJRT_Api` `v0.120` slots (`1,144` B), all `18` chained PJRT extension descriptors, `LibtpuSdk_Api` (`144` B), and `TpuDriverFn` (`224` B), and enforces zero table/JSON drift plus hard footprint/latency/parity budgets in [`BENCHMARKS.md`](BENCHMARKS.md).

Run the entire 8-stage local verification suite with:

```bash
python3 scripts/pre_commit.py all --check  # or: make check
```
