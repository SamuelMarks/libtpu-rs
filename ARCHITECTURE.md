# `libtpu-rs` Architecture Guide

This document provides the ground-truth architectural reference for **`libtpu-rs`**, a pure-Rust, zero-external-C++-dependency, binary-ABI-exact re-implementation of Google Cloud's `libtpu.so` and `libtpu/sdk.so` (`v0.0.55`, `PJRT_Api` `v0.120`, `TpuRuntimeAbi` `v168`, `StableHLO` `v1.27.4`; see [`IMPLEMENTATION_DETAILS.md`](IMPLEMENTATION_DETAILS.md) for full ABI/symbol/CSR/footprint tables).

---

## Table of Contents

1. [Executive Summary & Design Philosophy](#1-executive-summary--design-philosophy)
2. [Workspace & Crate Dependency Graph](#2-workspace--crate-dependency-graph)
3. [Unified Error Model & Strong Domain Typing](#3-unified-error-model--strong-domain-typing)
4. [1:1 `.proto` <-> Rust `struct` Schema Architecture (`739` Carved + `6` Extension Schemas)](#4-11-proto---rust-struct-schema-architecture-739-carved--6-extension-schemas)
5. [Binary Forensics & Differential Oracle (`elf/*` & `scripts/*`)](#5-binary-forensics--differential-oracle-elf--scripts)
6. [Compiler Frontend, XLA-TPU Middle-End, LLO & VLIW/SparseCore Backend (`compiler/*`)](#6-compiler-frontend-xla-tpu-middle-end-llo--vliwsparsecore-backend-compiler)
7. [Linux Kernel Driver (`VFIO` & `Gasket`), Real CSR Maps & Hardware Emulator (`hal/*`)](#7-linux-kernel-driver-vfio--gasket-real-csr-maps--hardware-emulator-hal)
8. [Distributed Coordination, 2D/3D Twisted-Torus ICI & MegaScale DCN (`distributed/*`)](#8-distributed-coordination-2d3d-twisted-torus-ici--megascale-dcn-distributed)
9. [C11 ABI, 138-Slot `PJRT_Api` & 18-Node Extension Chain (`libtpu-c-api` & `cpp/src/libtpu.h`)](#9-c11-abi-138-slot-pjrt_api--18-node-extension-chain-libtpu-c-api--cppsrclibtpuh)
10. [Zero-Exception C++20 RAII & Monadic `Result<T>` SDK (`cpp/src/libtpu.hpp`)](#10-zero-exception-c20-raii--monadic-resultt-sdk-cppsrclibtpuhpp)
11. [Drop-In Python Wheel, `PyO3` (`abi3` + Free-Threaded + `Pyodide`), DLPack & Live JAX (`libtpu-py` & `python/`)](#11-drop-in-python-wheel-pyo3-abi3--free-threaded--pyodide-extensions-dlpack--live-jax-libtpu-py--python)
12. [Web (`WebGPU` + `WGSL`, `wasm32` `simd128`, `SharedArrayBuffer`, `WASI`) & Cross-Platform `wgpu` Architecture (`hal/wgsl/*`, `libtpu-wgpu`, `libtpu-web`)](#12-web-webgpu--wgsl-wasm32-simd128-sharedarraybuffer-wasi--cross-platform-wgpu-architecture-halwgsl-libtpu-wgpu-libtpu-web)
13. [Zero-Bypass 100% Doc & 100% Function/Line/Branch Coverage Gate (`scripts/pre_commit.py`)](#13-zero-bypass-100-doc--100-functionlinebranch-coverage-gate-scriptspre_commitpy)

---

## 1. Executive Summary & Design Philosophy

Google's closed-source `libtpu` Python wheel bundles two native shared libraries (`libtpu/libtpu.so` and `libtpu/sdk.so`) linking XLA-TPU, LLO, `asic_sw::driver`, MegaScale, and TensorFlow profiler runtimes behind C vtables (`GetPjrtApi`, `GetLibtpuSdkApi`, `TpuDriver_Open`, and `TfTpu_*`).

`libtpu-rs` replaces that binary cleanly while enforcing seven non-negotiable engineering invariants across every module:

1. **100% Documentation Coverage (`INV-1`)**: Every file, module, struct/class/enum, variant, field, function, and parameter is documented across Rust (`rustdoc` `-D missing_docs` + AST `# Arguments` verifier), C11 & C++20 (`doxygen` `WARN_AS_ERROR = YES`, `WARN_NO_PARAMDOC = YES` + XML auditor), Python (`ruff` `D` + AST `Args:`/`Returns:`/`Raises:` auditor), and TypeScript (`/** @module ... */` JSDoc + strict `tsc --noEmit`).
2. **100% Function, Line, and Branch/Region Test Coverage (`INV-2`)**: Enforced across Rust (`cargo +nightly llvm-cov --workspace --branch`), C11/C++20 (`llvm-cov` + ASan/UBSan), and Python (`pytest --cov-branch --cov-fail-under=100`), with zero `coverage(off)` on production code and zero `# pragma: no cover`.
3. **Strong Domain Typing (`INV-3`)**: `#[repr(transparent)]` checked-arithmetic hardware/memory/ISA/WGSL newtypes in Rust, `-fno-exceptions -fno-rtti` `enum class` / `std::span` / `Result<T>` in C++20, `mypy --strict` + PEP 561 `.pyi` stubs in Python, and strict `tsc --noEmit` (`noUncheckedIndexedAccess`, `exactOptionalPropertyTypes`) in TypeScript.
4. **Zero Panics or Unchecked Indexing (`INV-4`)**: Zero `.unwrap()`, `.expect()`, `panic!()`, `todo!()`, `unimplemented!()`, `unreachable!()`, or unchecked `slice[idx]` (`0` `clippy::indexing_slicing` exemptions across the entire workspace), plus 100% `ffi_catch_unwind` at every `extern "C"` boundary and deterministic `Result<T, JsValue>` conversion across `wasm-bindgen`.
5. **Single Unified `derive_more` Error Enum (`INV-5`)**: Zero `anyhow` or `thiserror`; every fallible Rust function returns `Result<T, LibTpuError>` using the single workspace-wide `LibTpuError` enum in `crates/libtpu-types/src/error.rs` (`size_of::<LibTpuError>() <= 96`).
6. **1:1 `.proto` <-> `.rs` Synchronization (`INV-6`)**: All **739** reconstructed `.proto` schemas in `docs/reverse_engineering/protos/` (plus `12` `sdk.so` descriptors including `MegascaleErrorDigestEvent`) together with the **6** pure-Rust extension schemas in `protos/libtpu_ext/` (`745` `.proto` files total) compile directly via 6 Tarjan-SCC shard crates (`crates/libtpu-proto-s0..s5`) and `crates/libtpu-proto` into the active Rust `prost` structs with zero hand-written `*Proto` structs outside `OUT_DIR`.
7. **`<= 2,000`-Line File Modularity & 17-Crate Parallel DAG (`INV-7`)**: Enforced natively via root [`clippy.toml`](clippy.toml) (`too-many-lines-threshold = 150`, `cognitive-complexity-threshold = 30`, `too-many-arguments-threshold = 8`) + `tests_outside_test_module = "deny"` in [`Cargo.toml`](Cargo.toml), pure-Rust workspace integration test [`crates/libtpu-types/tests/workspace_file_line_limits.rs`](crates/libtpu-types/tests/workspace_file_line_limits.rs) (`< 10 ms` inside `cargo test`), and `WorkspaceSourceSnapshot` in [`scripts/pre_commit.py`](scripts/pre_commit.py). Every `.rs` file across `crates/**` and `examples/**` is strictly `<= 2,000` lines (`0` exceptions, soft target `<= 1,500` lines), and every `.py` file across `python/**`, `scripts/**`, and `examples/**` is strictly `<= 2,000` lines (`0` new `> 2,000`-LoC `.py` files, with the 7 pre-existing legacy `.py` files locked behind non-growing ratchet ceilings; C/C++ files in `cpp/` and `.pyi` stubs are exempt) across the 17-crate parallel Cargo workspace DAG (`libtpu-proto-s0..s5`, `libtpu-types`, `libtpu-proto`, `libtpu-hal`, `libtpu-elf`, `libtpu-compiler`, `libtpu-distributed`, `libtpu-core`, `libtpu-c-api`, `libtpu-py`, `libtpu-wgpu`, `libtpu-web`).

---

## 2. Workspace & Crate Dependency Graph

```mermaid
flowchart TD
    subgraph External["Host, Browser & Edge Callers"]
        JAX["JAX 0.12.2 / TensorFlow 2.22.1 & 2.22.0 / PyTorch TorchTPU 0.3.0<br/>(dlopen GetPjrtApi v0.120 + TFNPD_InitPlugin + 18 Extensions)"]
        CppApp["C11 & C++20 Applications<br/>(cpp/src/libtpu.h & libtpu.hpp)"]
        PyApp["Python & Pyodide Applications<br/>(import libtpu / libtpu.sdk / _webgpu_bridge)"]
        WebApp["Browser JS/TS, WASI & Native GPU Apps<br/>(WebGPU navigator.gpu / WasmSimd128 / wgpu)"]
    end

    subgraph WebLayer["Web & Cross-Platform GPU Layer (crates/libtpu-wgpu & libtpu-web)"]
        WebSdk["crates/libtpu-web (wasm-bindgen + SabWorkerEpochRing)<br/>Zero-Header +simd128 & Opt-In SharedArrayBuffer Workers"]
        WgpuHal["crates/libtpu-wgpu (WgpuTpuHal & WgpuRuntimePort)<br/>RealWgpuBackend (Metal/Vulkan/DX12/WebGPU) + Software Twin"]
    end

    subgraph PyPkg["Python Layer (python/ & crates/libtpu-py)"]
        PyMod["python/libtpu/__init__.py & _interop.py<br/>PEP 3118 | __array_interface__ | DLPack"]
        PySdk["python/libtpu/sdk/*<br/>(tpumonitoring, slice, tpuz, debug, diagnostics)"]
        PyO3Crate["crates/libtpu-py (PyO3 abi3-py39 + 3.14t/3.15t)<br/>libtpu._C & libtpu/sdk.so (PyInit_sdk)"]
    end

    subgraph CppLayer["C11 / C++20 Layer (cpp/)"]
        CHdr["cpp/src/libtpu.h (C11 ABI + _Static_assert)"]
        CppSdk["cpp/src/libtpu.hpp & libtpu.cpp<br/>(RAII Handles + Monadic Result&lt;T&gt;)"]
    end

    subgraph CApi["C ABI Layer (crates/libtpu-c-api -> libtpu.so / .dylib / tpu.dll)"]
        PjrtVtbl["pjrt_vtable.rs & pjrt_*_api/<br/>PJRT_Api v0.120 (1,144 B, 138 Slots) + PJRT_TPU_LIBRARY_PATH Proxy"]
        ExtChain["extensions.rs & extensions/*<br/>18 Chained TPU Extensions (PJRT_FFI .. PJRT_Profiler)"]
        SdkVtbl["sdk_api.rs<br/>LibtpuSdk_Api v0.1 (144 B, 17 Slots)"]
        LegacyTf["legacy_tf_api/*<br/>TfTpu_*, TpuDriverFn (224 B), Profiler, Embedding"]
    end

    subgraph Core["17-Crate Parallel Pure-Rust DAG (crates/libtpu-*)"]
        ErrTypes["crates/libtpu-types (error.rs + error/* & types/*)<br/>Single LibTpuError (<= 96 B, derive_more) + 29 ElementTypes + Newtypes"]
        Proto["crates/libtpu-proto & crates/libtpu-proto-s0..s5<br/>739 + 6 .proto Schemas + Cached FileDescriptorSet & Brotli Catalogs"]
        HalCrate["crates/libtpu-hal (config, memory, pci, registers, vpu_eup_rom, slab_tokens)<br/>194,929 CSRs + Gasket/VFIO Ioctls + VPU EUP ROM"]
        Elf["crates/libtpu-elf (carver, proto_carver, disassembler, relocations, symbols)<br/>ELF64/Mach-O, CFI/RTTI, Brotli CSRs & protodesc_cold Carver"]
        CompCrate["crates/libtpu-compiler (ast, lexer, opcode, transform_registry)<br/>MLIR/StableHLO/HLO AST, Zero-Copy Tensor Slabs & winnow Lexer"]
        DistCrate["crates/libtpu-distributed (coordination, dcn_wire_transport, torus_collective_engine)<br/>HTTP/2 gRPC CoordinationService (19 RPCs) + DCN + 29-Dtype Collectives"]
        CoreFacade["crates/libtpu-core (pjrt/*, driver/*, runtime_state/*, compiler/*, hal/*, distributed/*)<br/>PJRT Engine, Middle-End/LLO/ISA/SparseCore, LinuxDeviceHal & VirtualVfioGasketDevice"]
    end

    JAX --> PjrtVtbl & ExtChain
    CppApp --> CppSdk --> CHdr --> PjrtVtbl & SdkVtbl & LegacyTf
    PyApp --> PyMod & PySdk
    PyMod --> PyO3Crate & PjrtVtbl
    PySdk --> PyO3Crate & SdkVtbl
    WebApp --> WebSdk --> WgpuHal --> CoreFacade
    PyMod -.->|"Async navigator.gpu Offload"| WebSdk
    PyO3Crate --> CoreFacade
    PjrtVtbl & ExtChain & SdkVtbl & LegacyTf --> CoreFacade
    CoreFacade --> CompCrate & DistCrate & Elf & HalCrate & Proto & ErrTypes
    CompCrate & Elf --> HalCrate & Proto & ErrTypes
    DistCrate & HalCrate --> Proto & ErrTypes
    Proto --> ErrTypes
```

---

## 3. Unified Error Model & Strong Domain Typing

- **Single `LibTpuError` (`crates/libtpu-types/src/error.rs`, re-exported at `crates/libtpu-core/src/error.rs`, `213` variants, `size_of::<LibTpuError>() <= 96`)**: Derived solely via `derive_more::{Display, Error, From}`, carrying structured context variants for binary forensics, protobuf wire/reflection errors, MLIR/VHLO/StableHLO/Shardy/Mosaic diagnostics (`DotGeneralDimensionContractMismatch`, `MosaicDialectVersionUnsupported`), `StridedGatherPlanInvalid`, `RelocatableLinkerFixupFailed`, MSA OOM, LLO scheduling/register allocation, DeepSea VLIW/SparseCore codecs, `VFIO`/`Gasket`/`dma-buf`/`mmap` syscalls, hardware HIB/PLL/CSR/ECC/watchdog/timeout faults, fail-fast hardware compute & anti-emulation guards (`RealHardwareComputeUnavailable`, `SiliconAntiEmulationGateFailed`), `CoordinationService`/ICI/MegaScale errors, `ExternalPjrtProxyLoadFailed` (`PJRT_TPU_LIBRARY_PATH`), `AbiVersionMismatch` (`v0.120`), `MegascaleDigestDecodeError`, `StepwatchConfigError`, `FrameworkInteropError`, `EmulatedHbmQuotaExceededError`, `PagedKvCacheBlockTableError`, WebGPU/WGSL/Wasm faults (`WgpuAdapterUnavailableError`, `WgslShaderLoweringError`, `WgpuBufferMappingError`, `WgslRawVliwBitstreamTrapError`, `WasmWorkerSabUnavailableError`), and FFI struct-size/null-pointer checks. Converts losslessly to `PjrtErrorCode` (`0..=16`), `LibtpuSdkErrorCode`, `tensorflow.StatusProto` (`LibTpuErrorStatusProtoExt` in `crates/libtpu-proto/src/status_proto.rs`), `MegaScaleRuntimeError`, `MegascaleErrorDigestEvent`, `LibTpuWebErrorPayload`, and `PJRT_Error_ForEachPayload`.
- **Hardware, Provenance, Memory, ISA & WGSL Newtypes (`crates/libtpu-types/src/types/`, re-exported at `crates/libtpu-core/src/types.rs`)**:
  - Orthogonal device-attachment vs. compute-execution provenance & benchmark-integrity types: `PciDeviceAttachmentKind` (`OfflineUnattached = 0`, `LinuxVfioPci = 1`, `LinuxGasketAccel = 2`), `ComputeExecutionProvenance` (`HostCpuSimdRuntime = 0`, `WgpuComputeShader = 1`, `ExternalPjrtPluginProxy = 2`, `PhysicalAsicTensorCore = 3`), `OutputMemoizationPolicy` (`Disabled = 0` default, `OptInPureLineage = 1`), `DotGeneralBytecodeLayout` (`StableHloStructuredDotDims`, `VhloV1FiveProps`, `VhloV2TwelveProps`, `VhloV3FourteenProps`, `VhloV3FifteenPropsSegmented`), `VfioBar0Offset64`, `VfioBar4Offset64`, `ProcessCpuTimeNs`, `HostBusyCoreCount`, and `HostVmExecutionCount`.
  - `#[repr(transparent)]` checked-arithmetic types & capability flags: `PcieDomainBusDevFn`, `PcieVendorId`, `PcieDeviceId`, `BarIndex`, `MmioOffset`, `IovaAddress`, `HbmAddress`, `VmemAddress`, `SmemAddress`, `CmemAddress`, `SpMemAddress`, `ImemPc`, `SregIndex`, `VregIndex`, `MregIndex`, `PredRegIndex`, `SyncFlagIndex`, `SublaneCount`, `LaneCount`, `CoreId`, `ChipId`, `HostId`, `SliceId`, `TaskId`, `CommunicatorId`, `ChannelId`, `WgslWorkgroupSize`, `WgslWorkgroupVmemBytes`, `WgslShaderBlake3Digest`, `WgpuStorageBufferHandle`, `WgpuBindGroupSlot`, `WgslVliwWordOffset`, `WasmLinearHbmCapBytes`, `WasmWorkerShardCount`, `WgpuAdapterFeatureMask`, `WgslDispatchMode`, and `WgslVliwTrapCode`.
  - Exact scalar codecs, sub-byte lane packing/unpacking, NaN/Inf handling, and stochastic rounding across all **29 OpenXLA `ElementType`s** (including `S2`/`U2`, `S4`/`U4`, FP4 `F4E2M1FN`, FP8 `F8E4M3FN` / `F8E5M2` / `F8E4M3B11FNUZ` / `F8E4M3FNUZ` / `F8E5M2FNUZ` / `F8E8M0FNU`, `BF16`, `F16`, `F32`, `F64`, `C64`, `C128`).

---

## 4. 1:1 `.proto` <-> Rust `struct` Schema Architecture (`739` Carved + `6` Extension Schemas)

`docs/reverse_engineering/protos/` contains all **739** `.proto` files reconstructed verbatim from `libtpu.so` (`0.0.55`)'s embedded `protodesc_cold` descriptor pool (including `strided_gather.proto`, `compiler_metadata_options.proto`, `topology_shape.proto`, `dma_locality_annotation.proto`, `routing_table_index_annotation.proto`, `stepwatch.proto`, `llo_pacchetto_trace.proto`, `calling_convention_config.proto`, `kernel_arguments.proto`, and `sdk/debug/debug_event.proto` `MegascaleErrorDigestEvent*`), complemented by `protos/libtpu_ext/*.proto` (**6** pure-Rust extension schemas for HLO passes, Shardy/Mosaic/LLO metadata, WebGPU/WGSL shader bundles & raw VLIW execution summaries [`WgslExecutableBundleProto`, `WgslComputeStageProto`, `WgslRawVliwExecutionSummaryProto`, `WgpuAdapterCapabilitiesProto`], MegaScale, and XPlane profiler RPCs).

- **Dual-Root Single Source of Truth (`crates/proto_codegen_shared.rs`, `crates/proto_codegen_manifest.rs`, `crates/libtpu-proto-s0..s5` & `crates/libtpu-proto/build.rs`)**: Compiles all **745** `.proto` files via Tarjan SCC sharding + `protox` + `prost-build` into `OUT_DIR` and auto-generates `ProtoSchemaMessage` implementations (`full_name()`, `descriptor()`, binary `encode`/`decode`, canonical ProtoJSON transcode, textproto transcode, SHA-256 & HighwayHash64 fingerprinting).
- **Zero Duplicate Structs**: `crates/libtpu-proto/src/{descriptor,xla_data,hlo,pjrt,tpu,deepsea,megascale,xplane}.rs` (re-exported via `crates/libtpu-core/src/proto.rs`) operate directly on the generated `prost` types; `scripts/pre_commit.py proto-sync` forbids any manual `#[derive(prost::Message)]` or hand-written `pub struct *Proto` / `pub enum *Proto` outside `OUT_DIR` and verifies 1:1 field/tag bijection.

---

## 5. Binary Forensics & Differential Oracle (`elf/*` & `scripts/*`)

- **`crates/libtpu-elf/src/proto_carver.rs` & `scripts/re_extract.py`**: Carves `protodesc_cold` wire-format `FileDescriptorProto` blobs, verifies topological dependency closure, and validates round-trip `FileDescriptorSet` parity (`golden_proto_descriptors.json`).
- **`crates/libtpu-elf/src/carver.rs` & `csr_register_map.json`**: Scans `FileToc` tables (verifying 16-byte MD5 checksums) and decompresses embedded Brotli (`*_pf_csrs.br`, `*_error_collector_error_sources.br`) hardware register maps (**2,542** mapped BAR0/GCSR register entries) plus **194,929** unique (**198,737** summed across 8 generations, as `V2`/`V3` share the 3,808-entry `jxc` catalog) static `.lrodata` CSR descriptors across Cloud TPU `v2` (`jf`), `v3` (`df`), `v4`/`v4lite` (`pf`), `v5e`/`v5p` (`vf`), `v6e` (`gf`), and `v7x` (`iw`).
- **`crates/libtpu-elf/src/{symbols,relocations,disassembler}.rs` & `scripts/ghidra_lift_isa_and_abi.py`**: Decodes Itanium C++ ABI RTTI (`_ZTI*`, `_ZTV*`), `.eh_frame` / `.eh_frame_hdr` CIE/FDE records (`x86_64` & `aarch64`), dynamic vtable relocations, `PJRT_*_Args` `struct_size` prologues, VLIW slot encodings, and `Gasket`/`VFIO` ioctls.
- **`scripts/differential_oracle.py`, `live_jax_differential.py`, `live_framework_differential.py`, `_benchmark_integrity.py`, `_mmio_sigsegv_tracer.py`, `update_benchmarks.py`, `experiment_runner.{sh,cmd}`, `fetch_artifacts.py` & `sync_oss_anchors.py`**: Deterministic PyPI `libtpu` wheel verifier/differ, OpenXLA/LLVM/StableHLO/Shardy/JAX/Linux UAPI anchor synchronizer, AOT compiler + `LD_PRELOAD` / `mprotect`+`SIGSEGV` MMIO & `IMEM` trace differential oracle, idempotent Cloud TPU VM orchestrator (`diff-jax`, `diff-frameworks`, `diff-matrix`, `diff-pod-collectives`), 113-workload (`107` functional/LLM-scale + `6` Category A full-matrix GEMM) live JAX `0.12.2` / `0.12.1` and 3-framework (`JAX`, `TensorFlow`, `PyTorch / TorchTPU`) differential runners, and `BENCHMARKS.md` benchmark-table + budget generator.

---

## 6. Compiler Frontend, XLA-TPU Middle-End, LLO & VLIW/SparseCore Backend (`compiler/*`)

1. **MLIR Bytecode v1–v6 & Multi-Dialect Frontend (`compiler/mlir_bytecode/*`, `parser.rs`, `hlo_parser.rs`, `chlo.rs`, `hlo_bridge.rs`)**:
   - Exact `ML\xefR` v1–v6 `DialectBytecodeReader` / `DialectBytecodeWriter` supporting `builtin`, `vhlo` (`v0.9.0`–`v1.27.4` upgrade/downgrade portable artifacts, including 3- and 5-property `stablehlo.dot_general`, `vhlo.dot_general_v1..v3` & `ScaleSubdimensions`), `stablehlo`, `chlo` decomposition, `sdy` (Shardy meshes & shardings), and JAX `tpu` (Mosaic `v1`–`v24` `#tpu.tiled`, `#tpu.memory_space`, `tpu.matmul`, `tpu.enqueue_dma`/`wait_dma`, semaphore ops, `vector.*`, `scf.*`), alongside textual MLIR, XLA HLO text, and binary `xla::HloModuleProto`.
2. **XLA-TPU Middle-End Optimizer & Memory Space Assignment (`compiler/middle_end/*`, `passes.rs`)**:
   - `ShardyPropagationPass` & `GspmdPartitionerPass` synthesizing `AllReduce`, `ReduceScatter`, `AllGather`, `AllToAll`, `CollectivePermute`, and `RaggedAllToAll`.
   - `DotDecomposerPass`, `ConvolutionLegalizerPass`, `MegatronTpBlockFusionPass`, `MegatronTpBackwardFusionPass`, `FlashAttentionPatternFusionPass`, `FlashAttentionBackwardFusionPass`, `FusedOptimizerStepPass`, `IronwoodMxBlockScalePort`, `SparseCoreEmbeddingUpdateFusionPass`, `PrngBitwiseFusionPass`, algebraic/constant/broadcast/reshape/transpose/tuple/LICM/CSE/DCE passes, `AsyncCollectiveFusionPass`, and `LatencyHidingSchedulerPass`.
   - `TpuLayoutAssignmentPass` (`(8, 128)` / `(4, 128)` / `(2, 128)` `TileProto` layouts + sub-32-bit lane packing), `MxuTilingPass` (`128x128` `v2`–`v5p` and `256x256` `v6e`/`v7x`), `TpuProducerConsumerFusionPass`, `MultiOutputFusionPass`, and `HloRematerializationPass`.
   - `MemorySpaceAssignmentPass` (HBM `0`, VMEM `1`, SMEM `2`, CMEM `3` + ping-pong async `CopyStart`/`CopyDone`), `GlobalDecreasingSizeBestFitHeapSimulator` (`BufferAssignmentProto` + buffer donation/aliasing), and `LearnedCostModelEvaluator`.
3. **LLO & Multi-Generation Binary VLIW / SparseCore Backend (`compiler/llo/*`, `compiler/isa/*`, `compiler/sparsecore/*`, `serialization.rs`)**:
   - `LloIr` across `(S0, S1, V0, V1/EUP, MXU0..3, XLU0..1, DMA, IMM)` slots, `SwingModuloPipeliner`, and `LloRegisterAllocator` (`SREG`, `VREG`, `MREG`, `PREG`, `SyncFlag` banks with VMEM/SMEM spill insertion).
   - Generation-exact binary VLIW encoders & disassemblers: `JellyfishIsaCodec` (`jfc`, v2), `DragonfishIsaCodec` (`dfc`, v3), `PufferfishIsaCodec` (`pfc`, v4/v4lite), `ViperfishIsaCodec` (`vfc`, v5e/v5p), `GhostfishIsaCodec` (`gfc`, v6e Trillium), and `IronwoodIsaCodec` (`iwc`, v7x Ironwood).
   - **SparseCore / BarnaCore V2 & V3**: Binary instruction codecs, SPMEM tiling, COO/CSR sorting, embedding gather/dedup, and all **19 gradient optimizers**.
   - Wire-exact `TpuExecutableProto` / `DeepseaExecutableProto` / `IsaProgramProto` packaging (Riegeli HighwayHash64 framing, `ProgramRelocation`, `HostCommandEnvelopeProto`, XDB HLO-to-LLO PC mappings) and 5-phase `PJRT_PhaseCompile` (`PjRtPartialProgramProto`).

---

## 7. Linux Kernel Driver (`VFIO` & `Gasket`), Real CSR Maps & Hardware Emulator (`hal/*`)

- **PCIe `0x1ae0` Sysfs Discovery & IOMMU (`hal/pcie.rs`, `hal/iommu.rs`)**: Enumerates `/sys/bus/pci/devices/*` (`0x0027` v2/v3, `0x005e` v4, `0x0056` v4lite, `0x0063` v5e, `0x0062` v5p, `0x006f` v6e, `0x0076`/`0x007f`/`0x0073` v7x), manages `VFIO` (`0x3B`, `VFIO_TYPE1v2_IOMMU`, 64-bit `BAR0` `4 GiB` DeepSea GCSR/HBM + `BAR4` `16 MiB` HIB/PCIe management `mmap`, MSI-X `VFIO_DEVICE_SET_IRQS` on `v5e`/`v5p`/`v6e`/`v7x`) and `Gasket` (`0xDC`, `BAR0` `64 MiB` + `BAR2` `2 GiB`, `NUMBER_PAGE_TABLES`, `PAGE_TABLE_SIZE`, `MAP_BUFFER`, `UNMAP_BUFFER`, `MAP_DMABUF`, `SET_EVENTFD` on `v2`–`v4`) lifecycles, buddy/slab HBM allocation, hugepage staging pools, and zero-copy `dma-buf` import/export.
- **Orthogonal `PciDeviceAttachmentKind` vs. `ComputeExecutionProvenance` & Fail-Fast `LIBTPU_REQUIRE_REAL_HARDWARE=1` (`hal/linux.rs`, `hal/silicon_proof.rs`, `pjrt/loaded_executable.rs`)**:
  - `TpuHal` separates physical character-device attachment (`pci_device_attachment()` -> `OfflineUnattached` / `LinuxVfioPci` / `LinuxGasketAccel`, exposed via `libtpu_rs_query_pci_attachment`, C++20 `Client::pci_attachment()`, Python `libtpu.sdk.diagnostics.query_pci_attachment()`, and `python3 -m libtpu --info`) from actual tensor compute execution (`compute_execution_provenance(device_id)` -> `HostCpuSimdRuntime` / `WgpuComputeShader` / `ExternalPjrtPluginProxy` / `PhysicalAsicTensorCore`, exposed via `libtpu_rs_query_compute_provenance`, C++20 `Client::compute_provenance()`, and Python `libtpu.sdk.diagnostics.query_compute_provenance()`).
  - Under `LIBTPU_REQUIRE_REAL_HARDWARE=1` or `--tpu_driver_mode=hardware` (`TpuExecutionTargetMode::PhysicalSiliconStrict`), host-CPU fallbacks (`execute_sriov_vf_iommu_staged_bitstream`, `ArchitecturalBitStreamEngine`, `TpuCoreVmState`, `GemmWorkerPool`, and host-CPU SPMD stitching) are **hard-forbidden**: if physical `TensorCore`/`MXU` doorbell compute is not ungated and verified by the 6-proof anti-emulation gate (`crates/libtpu-core/src/hal/silicon_proof.rs` & `tests/real_silicon_proof.rs`, tracking `global_host_vm_bundle_executions()` and `GemmWorkerPool::invocations()`), execution immediately returns `Err(LibTpuError::RealHardwareComputeUnavailable)` instead of running silently on host CPU cores.
  - `--tpu_driver_mode=auto` attaches `/dev/vfio/*` (`VfFirmwareQueue` at `BAR0 + 0x10000` on `v5e`/`v5p` and `BAR0 + 0x04080` on `v6e`/`v7x` + `ContinuationEngine`) or `/dev/accel*` (`PxcUhiDriver` at `BAR2 + 0x00080000` on `v4` + `ContinuationEngine`) when present, executing on physical `TensorCore`/`MXU` silicon once `ContinuationEngine` bring-up completes and falling back to the host CPU SIMD runtime (`ComputeExecutionProvenance::HostCpuSimdRuntime`) when offline or unavailable; `--tpu_driver_mode=pci_attached_cpu` (`TpuExecutionTargetMode::PciAttachedHostCpu`) intentionally exercises `/dev/vfio/*` & `/dev/accel*` leasing and IOMMU pinning with host-CPU compute; `--tpu_driver_mode=simulated` selects offline `SimulatedTpuHal`; and `PJRT_TPU_LIBRARY_PATH` delegates through an external PJRT library (`ComputeExecutionProvenance::ExternalPjrtPluginProxy`).
  - `OutputMemoizationPolicy` defaults to `OutputMemoizationPolicy::Disabled` (`--xla_tpu_enable_pure_output_memoization=false`, recording `0` hardware compute FLOPs even when `--xla_tpu_enable_pure_output_memoization=true` is explicitly opted in), and `--xla_tpu_disable_dead_output_elision=true` disables compile-time prefix-slice and `SlicedDiagonalDotPass` sub-output elision so full dense contractions are materialized end-to-end.
- **SIMD-Optimised `VirtualVfioGasketDevice`, Cast-Fed LUT GEMM, CoW `SparseCore` & Paged-KV Decode (`hal/emulator/*`, `hal/vm/*`, `pjrt/*`)**: Standalone virtual PCIe/VFIO/Gasket kernel backend trapping exact `VFIO`/`Gasket` ioctls and BAR0/BAR2 MMIO doorbells (plus `SyscallProvider::{try_fast_dma_h2d,try_fast_dma_d2h,try_fast_dma_d2d}` lock-free host-backed DMA), enforcing optional per-chip `EmulatedHbmQuotaBytes` (`--xla_tpu_emulated_hbm_limit_mib` in `sparse_hbm_store.rs` & `libtpu-hal/src/memory.rs` raising `LibTpuError::EmulatedHbmQuotaExceededError`), and executing compiled TPU programs across modular `< 1,500`-LoC fast-paths:
  - **Cast-Fed `DotGeneral` & `PackedPanelCache` (`compiler/middle_end/dag_fusion/cast_epilogue_folding.rs` + `hal/emulator/tiled_gemm/panel_cache.rs`)**: Folds single-consumer `Convert(F8E4M3FN | F8E5M2 | BF16 | F32 -> BF16 | F32)` (`DotOperandCastFoldKind`) directly into `DotGeneralF32` stationary panel packing (`NEON` `vqtbl4q_u8` / `AVX-512 VBMI` `vpermi2b` `FP8 -> BF16` LUTs and `F32 -> BF16` RNE vector quantization) across `32x32x32` `AMX-BF16`, `12x32` `AVX-512_BF16`, `AVX2+FMA`, Apple AMX `BNNSMatMul`, and zero-spill `8x16` / skinny-`M` `4x16` ARMv8.6 `BFMMLA` (`bf16_bfmmla_driver.rs`, `skinny_strided_gemm.rs`).
  - **Copy-on-Write / Donated In-Place `SparseCore` Scatter (`hal/vm/sparsecore_borrowed_plan.rs`, `sparsecore_multicore_vm.rs`, `typed_bundle_step_exec.rs`)**: Tracks last-use and donated `Arc<AlignedTensorSlab>` ownership (`Arc::strong_count == 1`) so live-out `1M`–`16M`-row `SparseCoreEmbeddingUpdateFused` scatters mutate only the `K` active rows in place while preserving parallel chunked CoW copies for aliased inputs.
  - **Batched `3D` `[B, S, K]` Megatron TP Fusion & Virtual-Mesh Sub-Teams (`compiler/middle_end/megatron_tp_fusion.rs`, `megatron_tp_bwd_fusion.rs`, `pjrt/spmd_worker_stream_exec.rs`, `tiled_gemm/worker_pool.rs`)**: Fuses rank-3+ `[B, S, K]` batched LLM `shard_map` blocks without reshape copies and partitions `GemmWorkerPool` sub-teams cleanly to `SubteamThreadsPerVirtualChip` (`max(1, physical_cores / active_virtual_chips)`, configurable via `--xla_tpu_virtual_chip_threads`) with zero thread oversubscription.
  - **Pallas Ragged Paged KV-Cache Decode (`hal/emulator/flash_attention/paged_kv_decode.rs`)**: Online-softmax GQA block-table gather-attention (`NEON`/`AVX2` + inline `ScalarPortable` twin) validating physical page bounds via `LibTpuError::PagedKvCacheBlockTableError`.
  - `--xla_tpu_hw_dispatch` defaults to `auto` (`HardwareDispatchMode::Auto` with `SequencerGraduationPolicy` and PCIe completion-timeout safety guards in `LinuxDeviceHal::submit_physical_asic_program`), falling back cleanly to `GemmWorkerPool` whenever physical `VfFirmwareQueue` / `PxcUhiDriver` + `ContinuationEngine` dispatch is disabled or offline.

---

## 8. Distributed Coordination, 2D/3D Twisted-Torus ICI & MegaScale DCN (`distributed/*`)

- **`CoordinationService` (`crates/libtpu-distributed/src/coordination.rs`)**: Wire-compatible HTTP/2 + Protobuf gRPC client and server implementing all **19** `tensorflow.CoordinationService` RPCs (`RegisterTask`, `WaitForAllTasks`, `Heartbeat`, `InsertKeyValue`, `GetKeyValue`, `TryGetKeyValue`, `IncrementKeyValue`, `GetKeyValueDir`, `DeleteKeyValue`, `Barrier`, `CancelBarrier`, `ReportErrorToTask`, `ReportErrorToService`, `GetTaskState`, `WatchJobState`, `GetAliveTasks`, `PollForError`, `ResetTask`, `ShutdownTask`) and `LocalTopologyProto` -> `GlobalTopologyProto` discovery.
- **2D/3D Twisted-Torus ICI Router (`distributed/ici.rs`)**: Deadlock-free 2D torus (`v2`/`v3`/`v5e`/`v6e`) and 3D twisted-torus (`v4`/`v5p`/`v7x`) routing with link-health bypass and multi-ring / mesh-torus / Halving-Doubling collectives across all 29 `ElementType`s.
- **MegaScale Multi-Slice Runtime (`distributed/megascale.rs`)**: Asynchronous multi-socket TCP/DCN transport, hierarchical `DCN`+`ICI` collectives, congestion pacing (`MegascaleCongestionControlConfigProto`), `MegaScaleActionGraph` execution, and `MegaScaleRuntimeError` / `RapidEyeInfo` telemetry.

---

## 9. C11 ABI, 138-Slot `PJRT_Api` & 18-Node Extension Chain (`libtpu-c-api` & `cpp/src/libtpu.h`)

- **Panic-Free & Strongly-Typed Handle Registries**: Every `extern "C"` entrypoint is wrapped in `ffi_catch_unwind` over exact `#[repr(C)]` `*_Args` structs and registered live handle tables, with lifetime-bound arenas owned by `PJRT_Client`, `PJRT_Executable`, or `PJRT_TopologyDescription`.
- **`PJRT_Api` v0.120 (`1,144` B on 64-bit / `576` B on 32-bit `wasm32`, 138 Slots) & `PJRT_TPU_LIBRARY_PATH` Proxy**: Verified slot-for-slot via Rust `offset_of!`, C11 `_Static_assert` (`cpp/tests/test_libtpu_c11.c`), and C++20 `static_assert` (`cpp/src/libtpu.cpp`). When `PJRT_TPU_LIBRARY_PATH` is set, `GetPjrtApi()` validates via `(st_dev, st_ino)` / canonical path identity (`ExternalPjrtLibraryPath`) that the target is not `libtpu-rs` itself (preventing recursive `dlopen` loops) before delegating through an injectable `DynamicLibraryLoader`.
- **`TFNPD_InitPlugin` (`176` B `TFNPD_Api`) & Multi-Framework Telemetry (`MegascaleErrorDigestEvent`)**: Exports `TFNPD_InitPlugin` returning the 22-word `TFNPD_Api` vtable (`XLA_TPU_JIT`, `priority = 55`) for TensorFlow `NextPluggableDevice`, advertises `[xla_version = 2, stablehlo_current_version = [1, 27, 4], stablehlo_minimum_version = [0, 9, 0]]` on `PJRT_Plugin_Attributes` for JAX `0.12.2` and TorchTPU `0.3.0`, and dispatches `0.0.55` `MegascaleErrorDigestEvent` slice error digests across Rust, C++20, and Python `libtpu.sdk.debug`.
- **18-Node `PJRT_Extension_Base` Chain (`GetPjrtApi()->extension_start`)**:

| Order | Extension Struct | `ext_type` | Size (Bytes) | Function Slots |
| :---: | :--- | :---: | :---: | :---: |
| 1 | `PJRT_FFI_Extension` | `5` (`0x05`) | `48` | `3` |
| 2 | `PJRT_XlaTransform_Extension` | `24` (`0x18`) | `56` | `4` |
| 3 | `PJRT_HostMemoryAllocator_Extension` | `23` (`0x17`) | `32` | `1` |
| 4 | `PJRT_MultiSlice_Extension` | `22` (`0x16`) | `64` | `5` |
| 5 | `PJRT_Collectives_Extension` | `21` (`0x15`) | `96` | `9` |
| 6 | `PJRT_AbiVersion_Extension` | `20` (`0x14`) | `120` | `12` |
| 7 | `PJRT_Shardings_Extension` | `19` (`0x13`) | `40` | `2` |
| 8 | `PJRT_Megascale_Extension` | `18` (`0x12`) | `288` | `33` |
| 9 | `PJRT_TpuExecutable_Extension` | `17` (`0x11`) | `96` | `9` |
| 10 | `PJRT_TpuTopology_Extension` | `16` (`0x10`) | `280` | `32` |
| 11 | `PJRT_Callback_Extension` | `14` (`0x0e`) | `40` | `2` |
| 12 | `PJRT_PhaseCompile_Extension` | `9` (`0x09`) | `192` | `21` |
| 13 | `PJRT_CrossHostTransfers_Extension` | `12` (`0x0c`) | `56` | `4` |
| 14 | `PJRT_ExecutableMetadata_Extension` | `13` (`0x0d`) | `40` | `2` |
| 15 | `PJRT_MemoryDescriptions_Extension` | `6` (`0x06`) | `40` | `2` |
| 16 | `PJRT_Layouts_Extension` | `4` (`0x04`) | `80` | `7` |
| 17 | `PJRT_RawBuffer_Extension` | `8` (`0x08`) | `80` | `7` |
| 18 | `PJRT_Profiler_Extension` | `1` (`0x01`) | `40` | `2` (`PLUGIN_Profiler_Api` `104` B, `11` slots + header) |

- **Additional C Vtables & Unified Telemetry (`SharedTpuRuntimeState`)**: `LibtpuSdk_Api` v0.1 (`144` B on 64-bit / `80` B on 32-bit `wasm32`, `17` slots), `TpuDriverFn` (`224` B, `28` slots), `TfTpu_*`, `TpuTopology_*`, `TpuProfiler_*`, `TpuEmbeddingEngine_*` (**75** Google `libtpu.so` `.dynsym` exports + `PyInit_sdk` + `3` legacy `TpuDriver_*` = **79** ABI-gated symbols, plus `74` ergonomic `libtpu_rs_*` helpers [including `libtpu_rs_query_pci_attachment`, `libtpu_rs_query_compute_provenance`, `libtpu_rs_query_host_emulator_counters`, `libtpu_rs_query_host_simd_capabilities`, `libtpu_rs_merge_multihost_xspace`, and `libtpu_rs_lower_hlo_to_wgsl_bundle_proto`] and directly exported vtable functions totaling **551** `#[unsafe(no_mangle)] extern "C"` symbols enforced via cross-platform linker export lists in `libtpu-c-api`, alongside **3** `PyInit_*` CPython module initializers in `libtpu-py`) — all unified over `libtpu_core::runtime_state::SharedTpuRuntimeState`.

---

## 10. Zero-Exception C++20 RAII & Monadic `Result<T>` SDK (`cpp/src/libtpu.hpp`)

Built via two-level CMake (`cpp/CMakeLists.txt` + `cpp/src/CMakeLists.txt`) under `-std=c++20 -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -fno-exceptions -fno-rtti -Werror`:
- **`libtpu::Status` & `libtpu::Result<T>`**: `[[nodiscard]]`, move-safe, zero-exception value/status container providing `.value()`, `.value_or()`, `.map()`, and `.and_then()`.
- **Complete RAII Handle Suite**: `Plugin`, `PjrtApiView`, `TopologyDescription` (`Topology`), `DeviceDescription`, `Client`, `Device`, `Memory`, `Buffer`, `RawBuffer`, `AsyncTransferManager`, `CopyToDeviceStream`, `DlPackTensor`, `Executable`, `LoadedExecutable`, `TpuExecutableInspector`, `ShardingsInspector`, `PhaseCompiler`, `XlaTransform`, `ExecuteContext`, `Event`, `CollectiveCommunicator` (`Communicator`), `MegaScaleContext` (`MegascaleContext`), `MultiSliceConfig`, `Coordinator`, `FfiCustomCallRegistry` (`FfiRegistry`), `Profiler`, `EmbeddingEngine`, and `SdkClient`.

---

## 11. Drop-In Python Wheel, `PyO3` (`abi3` + Free-Threaded + `Pyodide`) Extensions, DLPack & Live JAX (`libtpu-py` & `python/`)

- **Native `PyO3` (`abi3-py39` + PEP 703 `Py_MOD_GIL_NOT_USED` + `wasm32-unknown-emscripten`) Extensions (`crates/libtpu-py`)**: Exports both `libtpu._C` (`PyInit__C`) and `libtpu/sdk.so` (`PyInit_sdk`) for Python `>=3.9` through `3.15` (including free-threaded `cp314t`/`cp315t` and Emscripten `Pyodide` side modules where `crates/libtpu-py/build.rs` bypasses ELF/Mach-O/PE linker version scripts), synchronizing telemetry with `libtpu.so` via `ExternalRuntimeSyncVtable`, mapping `LibTpuError` to typed `libtpu.TpuError` exceptions, and constructing `PyCapsule("dltensor")` zero-copy views (`dlpack.rs`).
- **Custom PEP 517 Maturin Backend (`scripts/maturin_backend.py`) & `Pyodide` Async WebGPU Bridge (`python/libtpu/_webgpu_bridge.py`)**: Packages `libtpu/libtpu.so`, `libtpu/sdk.so`, and `libtpu/_C` into a single drop-in `pip install .` wheel, automatically switching from `abi3-py39` to `--no-default-features --features=extension-module,freethreaded` when `Py_GIL_DISABLED == 1` and `--no-default-features --features=extension-module` (skipping native `libtpu.so` injection) on `wasm32-unknown-emscripten` (`PYODIDE_PACKAGE_ABI`). Inside `Pyodide`, synchronous `libtpu.TpuClient` defaults to `VirtualVfioGasketDevice` (`wasm32_simd128`), while `await libtpu.webgpu_execute_async(...)` and `await libtpu.webgpu_execute_raw_vliw_async(...)` offload dispatches to browser `navigator.gpu` (`WebGPU` + `WGSL`).
- **Zero-Copy Tensor Protocols (`python/libtpu/_interop.py`)**: Full PEP 3118 buffer protocol, NumPy `__array_interface__` (including `ml_dtypes` `bfloat16`, `float8_*`, `int4`/`uint4`), and DLPack (`__dlpack__`, `__dlpack_device__`, `from_dlpack`).
- **Live End-to-End `jax` Validation (`python/tests/test_jax_integration.py` & `scripts/live_jax_differential.py`)**: Boots real `jax==0.12.1` and `jax==0.12.2` over `libtpu-rs` (both locally on `VirtualVfioGasketDevice` — including default and un-elided `TPU7x` Ironwood validation — and across all 113 isolated differential workloads [`107` functional/LLM-scale + `6` Category A un-elided full-matrix GEMMs] against official `libtpu.so` across 4-chip Cloud TPU `v4-8`, `v5litepod-4`, `v5p-8`, and `v6e-4` hardware; see [`BENCHMARKS.md`](BENCHMARKS.md)) across `jnp.matmul` (`f32`/`bf16`/`fp8`), `lax.dot_general`, `lax.conv_general_dilated`, `jax.jit`/`grad`/`vmap`, `lax.scan`/`while_loop`/`cond`, 4-chip `pmap`/`shard_map`/`NamedSharding` collectives, `pallas_call` Mosaic kernels, `1M`-row `SparseCore` Adagrad updates, `jax.pure_callback`, Transformer training steps, and `jax.profiler` `XPlane` capture.

---

## 12. Web (`WebGPU` + `WGSL`, `wasm32` `simd128`, `SharedArrayBuffer`, `WASI`) & Cross-Platform `wgpu` Architecture (`hal/wgsl/*`, `libtpu-wgpu`, `libtpu-web`)

`libtpu-rs` isolates all `wgpu` and `wasm-bindgen` dependencies into two dedicated leaf crates (`crates/libtpu-wgpu` and `crates/libtpu-web`) so native `libtpu.so` / `libtpu.dylib` (`crates/libtpu-c-api`) incurs **zero** byte growth while unlocking browser `WebGPU`, native cross-platform `wgpu` (`Metal`, `Vulkan`, `DirectX 12`), `WASI` (`wasm32-wasip1` / `wasm32-wasip2`), and `Pyodide`:

- **Dual Pure-Rust `WGSL` Compute Engine (`crates/libtpu-core/src/hal/wgsl/`)**:
  1. **`WgslStructuredLowerer` (`wgsl/{prelude_codecs,mxu_gemm_shader,elementwise_reduce_shader,attention_shader,sparsecore_ici_shader}.rs`)**: Dependency-free WGSL `@compute` shader compiler lowering `CompiledProgram` instruction bundles into `WgslExecutableBundleProto` stages across all **29** OpenXLA `ElementType`s — including IEEE-754 RNE `BF16`, opportunistic `enable f16;`, all 6 `FP8` formats, `Ironwood` `MXFP4` (`F4E2M1FN`) + `E8M0FNU` block-32 contractions, `@workgroup_size(16, 16, 1)` `64×64` `var<workgroup>` `VMEM` tiled GEMM & implicit-GEMM 1D/2D/3D `Convolution` (`<= 16 KiB` shared workgroup memory), `@workgroup_size(64, 4, 1)` skinny-`M` decode kernels, single-pass `FusedElementwiseDag` + calibrated VPU `EUP` polynomials, 20-round `ThreeFry2x32` PRNG, online-softmax forward/backward `FlashAttention` + GPU bounds-checked Pallas Ragged `PagedKvDecode`, two-pass **19-optimizer** `SparseCore` scatters with donated in-place buffer reuse, and multi-device virtual `ICI` collective shaders.
  2. **`@workgroup_size(128, 1, 1)` In-WGSL Raw Binary `DeepSea` VLIW & `SparseCore` Bitstream VM (`wgsl/vliw_vm/{decoder_shader,executor_shader,ici_pass_segmenter}.rs`)**: Hardware-authentic GPU bitstream interpreter executing raw binary `jfc` (`32` B), `dfc` (`32` B), `pfc` (`40` B), `vfc` (`52` B), `gfc` (`64` B), and `iwc` (`64` B) `TensorCore` VLIW bundles alongside `SparseCore V2` (`16` B) and `SparseCore V3` (`24` B) streams directly from GPU storage buffers (`HBM`). Verifies 64-bit `riegeli_highwayhash64` tags in-shader via `vec2<u32>` arithmetic (halting cleanly with structured `WgslVliwTrapCode` words on corrupt magic or tag mismatches), emits byte-exact `32`-byte `HardwareTraceRingRecord`s (`HBM[0x00E0_0000]`), and partitions cross-chip `ICI` collective DMA bundles into single-submission `VLIW VM -> Multi-Device ICI Collective -> VLIW VM` compute passes with zero cross-workgroup spin loops.
- **`SimdIsaLevel::WasmSimd128` & `wasm32` Portability (`libtpu-types`, `libtpu-hal`, `libtpu-distributed`, `libtpu-core`, `libtpu-c-api`)**: Lock-free `MonotonicInstant` (`register_wasm_monotonic_clock_fn`), `4096`-byte aligned `AnonBarBuffer`, `512 MiB` 32-bit default HBM clamp, `CoordinationFrameTransport` (`InMemoryChannelFrameTransport` + pluggable WebSocket/BroadcastChannel hooks), 32-bit `PJRT_Api` (`576` B) & `LibtpuSdk_Api` (`80` B) C-ABI layout parity, `4×12` register-blocked `core::arch::wasm32` `v128` `f32x4` GEMM micro-kernels (`wasm_simd128.rs` + `i8x16_swizzle` `FP8`/`MXFP4` LUTs + portable `ScalarPortable` twin), and zero-thread / `ExternalShardExecutorPort` `GemmWorkerPool`.
- **Dependency-Injected `WgpuRuntimePort` (`crates/libtpu-wgpu`) & Browser JS/TS SDK (`crates/libtpu-web`)**: `WgpuTpuHal` (`ExecutionBackendProvenance::WebGpuWgsl`) pairs `RealWgpuBackend` (`navigator.gpu` & native Metal/Vulkan/DX12) with `Blake3`-keyed `WgslPipelineCache`, `TIMESTAMP_QUERY` + `HardwareTraceRingRecord` `XSpace` harvesting, and a pure-Rust fault-injectable `DeterministicWgslSoftwareBackend` (`WgpuSimulatedFault`) guaranteeing `100.00%` deterministic branch coverage in headless CI. `crates/libtpu-web` (`1.56 MiB` / `1,638,171` B Brotli-11 `.wasm.br` [`7.11 MiB` / `7,456,315` B raw `.wasm`, `<= 5.50 MiB` budget], retaining all `745` `.proto` schemas and `194,929` CSRs) runs out-of-the-box on zero-header static origins (`+simd128` + `WebGPU`) and upgrades opportunistically to lock-free `SabWorkerEpochRing` Web Worker parallelism when `crossOriginIsolated === true` (`--features wasm-threads`).

---

## 13. Zero-Bypass 100% Doc & 100% Function/Line/Branch Coverage Gate (`scripts/pre_commit.py`)

`scripts/pre_commit.py all --check` (exposed as `make check` / `make check_full` in [`Makefile`](Makefile) and [`make.bat`](make.bat), unified as the single `libtpu-pre-commit` hook in `.pre-commit-config.yaml`, and executed once with `--check --no-cache` in `.github/workflows/ci.yml`) runs a single-pass, content-addressed verification pipeline over a shared in-memory `WorkspaceSourceSnapshot` (with `MAX_RUST_FILE_LINES = 2000`, `LEGACY_OVERSIZED_RUST_FILES = {}`, and `LEGACY_INDEXING_SLICING_MODULES = frozenset()`):

1. **`fmt`**: `cargo fmt --all -- --check`, `ruff format --check`, and `clang-format --dry-run --Werror` across `.h`, `.hpp`, `.c`, and `.cpp`.
2. **`build`**: `cargo build --workspace --all-targets` and `cmake -B cpp/build -S cpp -DENABLE_COVERAGE=ON && cmake --build cpp/build`.
3. **`clippy` (`lint` + `wasm-lint` + `wasm-size`)**: Strictest 17-crate workspace Clippy (`-D warnings`), `wasm32-unknown-unknown` (`+simd128` and `--features wasm-threads`), `wasm32-wasip1` (`+simd128`), `wasm32-wasip2` (`+simd128`), release `libtpu_web.wasm.br <= 5.50 MiB` size budget verification (`scripts/_pre_commit_wasm.py`), `cargo doc` (`-D missing_docs -F rustdoc::broken-intra-doc-links`), `ruff check` (`D` Google pydocstyle), `mypy --strict`, `doxygen` (`WARN_AS_ERROR = YES`, `WARN_NO_PARAMDOC = YES`), and AST auditors banning `unwrap`/`expect`/`panic`/`anyhow`/`thiserror`/`allow(dead_code)`/`coverage(off)`/`pragma: no cover` and verifying `# Arguments` / `Args:` / `@param` completeness + `ScalarPortable` SIMD twins.
4. **`abi`**: Source, symbol-table export manifest, & `ctypes.CDLL` binary verification of all **79** ABI-gated exported symbols (`75` Google `libtpu.so` `.dynsym` functions + `PyInit_sdk` + `3` legacy `TpuDriver_*`), `PJRT_Api` (`1,144` B, `138` slots, `v0.120`), all **18** chained PJRT extensions (`157` struct slots / `150` active + `11` `PLUGIN_Profiler_Api` slots = `162` golden functions), `LibtpuSdk_Api` (`144` B, `17` slots), and `TpuDriverFn` (`224` B, `28` slots).
5. **`proto-sync`**: Bidirectional AST + `prost-build` verification across all **745** `.proto` files (`739` `protodesc_cold` + `6` `protos/libtpu_ext/`).
6. **`benchmarks`**: `python3 scripts/update_benchmarks.py --check --assert-budgets` enforcing zero generated-table/JSON drift and hard footprint, latency, throughput, and differential-parity budgets in [`BENCHMARKS.md`](BENCHMARKS.md).
7. **`test`**: `cargo test --workspace --all-targets`, `pytest --cov=libtpu --cov=scripts --cov=examples --cov-branch --cov-fail-under=100` (including live `jax`, benchmark-integrity guards, offline `TPU7x`, `Pyodide` WebGPU bridge & `wasm32` gates, and all multi-framework showcase examples), and `ctest --test-dir cpp/build` (`test_libtpu` + `test_libtpu_c11`, plus ASan/UBSan in CI).
8. **`shields`**: Enforces **100.0% doc coverage** (`117,198 / 117,198` items: `109,051` Rust, `5,090` Python, `3,057` C11/C++20) and **100.0% function, line, and branch/region test coverage** across Rust (`157,290 / 157,290` lines, `11,371 / 11,371` functions, `24,054 / 24,054` branches), Python (`14,047 / 14,047` statements, `4,002 / 4,002` branches across `120` tests), and C11/C++20 (`2,395 / 2,395` lines, `299 / 299` functions, `228 / 228` branches, `672 / 672` regions), verifying `README.md` shields are up to date.
