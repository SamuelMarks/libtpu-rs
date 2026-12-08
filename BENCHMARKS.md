# `libtpu-rs` Benchmarks & Performance Analysis

**Empirical performance, footprint, and capability comparison between Google's official closed-source Cloud TPU runtime (`libtpu==0.0.53.1`) and `libtpu-rs` (`v0.0.53.1`), backed by live runs on 4-chip Google Cloud TPU `v4-8` (`PCIe 0x1ae0:0x005e`) and `v5litepod-4` (`PCIe 0x1ae0:0x0063`) VMs plus local host microbenchmarks.**

All tables in [Section 5](#5-generated-benchmark-tables-from-real-runs) are deterministically generated from the real-run telemetry embedded near the bottom of this file and are refreshed automatically on reruns via [`scripts/update_benchmarks.py`](scripts/update_benchmarks.py) and [`scripts/experiment_runner.sh`](scripts/experiment_runner.sh).

---

## Table of Contents

1. [Executive Summary: Two Distinct Performance Regimes](#1-executive-summary-two-distinct-performance-regimes)
2. [Testbeds & Measurement Methodology](#2-testbeds--measurement-methodology)
3. [Where `libtpu-rs` Is Better Than Official `libtpu`](#3-where-libtpu-rs-is-better-than-official-libtpu)
4. [Where `libtpu-rs` Is Worse Than Official `libtpu`](#4-where-libtpu-rs-is-worse-than-official-libtpu)
5. [Generated Benchmark Tables (From Real Runs)](#5-generated-benchmark-tables-from-real-runs)
6. [Rerunning & Updating Benchmarks](#6-rerunning--updating-benchmarks)
7. [Changelog](#7-changelog)

---

## 1. Executive Summary: Two Distinct Performance Regimes

Comparing `libtpu-rs` against Google's official `libtpu.so` (`v0.0.53.1`) spans two distinct operational regimes — interactive/moderate-tensor execution vs. sustained multi-teraflop systolic ASIC compute — and clarifies both current strengths and the remaining bare-metal silicon frontier:

- **Where `libtpu-rs` wins decisively (`100 / 100` live Cloud TPU `v4-8` cold JAX workloads at `3.60x` geometric-mean speedup, `97 / 100` warm `v4-8` workloads at `3.61x` geomean, `100 / 100` cold & warm workloads on `v5litepod-4`, `100.0%` numerical parity, and `6.55x`–`16.89x` smaller artifacts)**:
  Whenever end-to-end turnaround is governed by **JIT compilation, PJRT plugin initialization, Shardy/GSPMD partitioning, fused counter-based Threefry `2x32` PRNG pipelines, `CHLO` transcendental evaluation, whole-DAG elementwise & dot-epilogue fusion, higher-order autodiff/Jacobians, small-to-moderate tensor dispatch (`<= 512x512` warm and `<= 1024x1024` cold), binary/wheel distribution size, `/dev/accel*` BAR VMA pressure, cross-platform local execution (macOS / Windows / Linux without TPU silicon), or panic-contained FFI safety**, `libtpu-rs` is substantially faster and lighter than Google's `430.97 MiB` C++ shared library.
- **Where official `libtpu` wins decisively (`~1,000x`–`4,500x` higher sustained systolic MXU throughput on warm `>= 1024x1024` and LLM-scale matrix workloads, plus multi-host optical ICI RDMA)**:
  Whenever steady-state execution is dominated by **compute-bound systolic `MXU` contractions (`>= 1024x1024` through `16384x16384` `BF16`/`FP8` Transformer prefill and training), terabyte-per-second on-package HBM bandwidth, bare-metal `SparseCore` HBM scatter-gather silicon, or multi-host optical Inter-Chip Interconnect (ICI) RDMA pod collectives**, Google's physical `TensorCore`/`SparseCore` ASIC execution (`275 TFLOP/s` on `v4`, `459 TFLOP/s` on `v5p`, `918 TFLOP/s` on `v6e`) operates orders of magnitude above host-CPU packed SIMD (`274–307 GFLOP/s`) until live BAR0/HIB firmware bring-up graduations enable `--xla_tpu_hw_dispatch=auto` silicon doorbells by default.

---

## 2. Testbeds & Measurement Methodology

Every number in this document comes from reproducible automated harnesses in [`scripts/`](scripts/):

1. **Physical 4-Chip Google Cloud TPU Differential Suite ([`scripts/live_jax_differential.py`](scripts/live_jax_differential.py) & [`scripts/experiment_runner.sh`](scripts/experiment_runner.sh))**:
   - **Primary Hardware & OS (`v4-8`, Tables 5.2 & 5.4)**: Google Cloud TPU VM (`ct4p-hightpu-4t` / `v4-8`, `us-central2-b`, Linux `5.19.0-1022-gcp` `x86_64`, `240`-vCPU AMD EPYC 7B12), exposing four physical `Pufferfish` (`0x1ae0:0x005e`, `rev 0x01`) ASICs via Gasket `/dev/accel0..3` (`64 MiB` BAR0 + `2 GiB` BAR2 per chip).
   - **Cross-Generation Hardware Validation (`v5litepod-4` / `v5e-4`)**: Verified across the same 100-workload suite via `experiment_runner.sh diff-jax` on a 4-chip Cloud TPU `v5litepod-4` VM (`europe-west4-b`, Linux `6.5.0-1013-gcp` `x86_64`, `224`-vCPU AMD EPYC 7B13, four physical `Viperfish` `0x1ae0:0x0063` ASICs bound to `vfio-pci`), achieving **`100 / 100` (`100.0%`) parity**, **`100 / 100` cold wins (`3.21x` geomean, `2,853.4 ms` vs. `9,239.8 ms`)**, and **`100 / 100` warm wins (`3.39x` geomean)**.
   - **Isolation Protocol**: Official `libtpu==0.0.53.1` and `libtpu-rs` (`--release`) are never loaded into the same process. Each round spawns fresh worker subprocesses, inspects `/proc/self/maps` (`maps_isolated = True`) to verify shared-library provenance and count `/dev/accel*` VMAs, verifies `/sys/class/accel/accel0..3/device/is_device_owned` transitions cleanly (`0 -> 1 -> 0`) before, during, and after every round (`accel_clean = True`), and executes **100 JAX `0.6.2` workloads** across 17 functional categories (plus an optional `--include-llm-scale` tier covering `2048x2048`–`16384x16384` `BF16`/`FP8` GEMMs, grouped-query FlashAttention, `1M`-row `SparseCore` Adagrad updates, and 4-chip `shard_map` Megatron tensor-parallel Transformer blocks).
   - **Dual Cold & Warm Timing Semantics**: Every workload records **both** (a) **cold `@jax.jit` compile + first-dispatch latency** (`Official Cold` / `libtpu-rs Cold`) from fresh tracing and `PJRT_Client_Compile` through `.block_until_ready()`, and (b) **warm steady-state median execution latency** (`Official Warm Median` / `libtpu-rs Warm Median`) across `5` post-warmup `.block_until_ready()` runs on pre-resident device buffers.
2. **Sub-Millisecond Cold-Compile vs. Warm-Execute Microbenchmarks ([`scripts/update_benchmarks.py --run-local`](scripts/update_benchmarks.py))**:
   - [Table 3](#53-warm-steady-state-execution-vs-cold-compile-microbenchmarks) isolates pure C-API `PJRT_Client_Compile` latency (`0.275–1.141 ms`, median `0.337 ms`) from zero-allocation warm `PJRT_LoadedExecutable_Execute` latency (`0.011 ms` on `elem_fma_4096_f32`, `0.413 ms` on `reduce_sum_1024x1024_f32`, and `274.2–307.4 GFLOP/s` packed SIMD `1024x1024` GEMM).
3. **Static Footprint & Automated Regression Budgets ([`scripts/update_benchmarks.py --assert-budgets`](scripts/update_benchmarks.py))**:
   - Continuously enforces hard CI budgets on Linux `abi3-py39` wheel size (`<= 22.0 MiB`), stripped shared library size (`<= 28.0 MiB`), `/dev/accel*` BAR VMAs (`<= 2` per chip), offline AOT `PJRT_Executable_Serialize` corpus coverage (`64 / 64` across `v2`–`v7x`), cold compile median (`<= 1.5 ms`), and warm microbenchmark latencies.

---

## 3. Where `libtpu-rs` Is Better Than Official `libtpu`

### 3.1 Cold `@jax.jit` & Warm Interactive Dispatch (`100 / 100` Cold Wins, `97 / 100` Warm Wins on `v4-8`)

Across the 100-workload JAX `0.6.2` suite on a 4-chip Cloud TPU `v4-8` VM, **`libtpu-rs` finishes faster than official `libtpu.so` on all `100 / 100` cold workloads (`3.60x` geometric-mean speedup; `4,091.8 ms` vs. `14,329.8 ms` total wall time = `3.50x` faster) and `97 / 100` warm workloads (`3.61x` warm geometric-mean speedup)** with **`100 / 100` (`100.0%`) numerical parity**:

- **4-Chip `pmap` & `NamedSharding` Collectives (`4.60x`–`6.75x` cold, `4.64x`–`7.12x` warm)**: Multi-device collectives such as `pmap_pmax_and_pmin` (`34.4 ms` vs. `232.3 ms` cold = **`6.75x`**; `24.7 ms` vs. `175.7 ms` warm = **`7.12x`**), `pmap_all_gather_and_psum_scatter` (`52.5 ms` vs. `296.5 ms` = **`5.65x`**), `pmap_psum_and_pmean` (`35.2 ms` vs. `190.0 ms` = **`5.40x`**), `named_sharding_tp_2x2_mesh` (`34.9 ms` vs. `168.0 ms` = **`4.81x`**), and `named_sharding_dp_matmul_and_replicated_weight` (`79.4 ms` vs. `368.9 ms` = **`4.65x`**, `Max |Δ| = 0.00e+00`) parse Shardy (`sdy.mesh` / `sdy.sharding`) and `mhlo.sharding` annotations directly in `O(N)` and execute native typed `f32`/`bf16`/`i32` in-process collective reductions without XLA-TPU's heavy multi-pass ICI channel legalizer.
- **Direct EUP `CHLO` Transcendentals, Whole-DAG Fusion & Multi-Step Autodiff (`2.13x`–`5.37x` cold, `2.63x`–`5.56x` warm)**: Direct `ExtendedUnarySlot` minimax rational evaluators (`erf_erfc`: `13.4 ms` vs. `72.2 ms` cold = **`5.37x`**, `13.1 ms` vs. `72.8 ms` warm = **`5.56x`**, `Max |Δ| = 2.70e-07`), transitive multi-hop `FusedElementwiseDag` + `OutputDotEpilogue` strip-mining with dead-slot buffer recycling (`mlp_train_5steps_stacked_losses`: `119.1 ms` vs. `358.6 ms` = **`3.01x`**, `Max |Δ| = 6.00e-08`; `layernorm_and_linalg_norm`: `31.8 ms` vs. `79.2 ms` = **`2.50x`**; `cross_entropy_loss_and_grad`: `50.8 ms` vs. `108.0 ms` = **`2.13x`**), and algebraic identity-basis/trace/diag/outer-product folding (`outer_product_and_trace_diag`: `36.8 ms` vs. `92.6 ms` = **`2.52x`**, `Max |Δ| = 0.00e+00`; `jacobian_forward_and_reverse`: `51.5 ms` vs. `119.5 ms` = **`2.32x`**) execute deep activation and training graphs with zero intermediate heap churn.
- **Fused Threefry `2x32` PRNG & Lane-Vectorized Bitwise Pipelines (`2.40x`–`4.56x` cold, `2.16x`–`4.44x` warm)**: `PrngBitwiseFusionPass` collapses rolled and unrolled 20-round Threefry `2x32` graphs plus `key`/`split`, `uniform`, `normal` (`erf_inv`), and `randint` epilogues into single `[u32; 8]` lane-vectorized bundles (`population_count_and_clz_i32`: `20.0 ms` vs. `91.2 ms` = **`4.56x`**; `prng_key_and_split`: `67.1 ms` vs. `235.8 ms` = **`3.51x`**, `Max |Δ| = 0.00e+00`; `prng_uniform_f32`: `62.9 ms` vs. `172.3 ms` = **`2.74x`**, `Max |Δ| = 0.00e+00`; `prng_randint_i32`: `120.9 ms` vs. `315.9 ms` = **`2.61x`**, `Max |Δ| = 0.00e+00`; `prng_normal_f32`: `65.5 ms` vs. `157.2 ms` = **`2.40x`**, `Max |Δ| = 1.98e-05`).
- **Implicit-`im2col` Convolutions, Packed SIMD Contractions & Exact XLA `PrecisionConfig` Parity (`1.99x`–`4.72x` cold)**: `conv2d_same_and_strided_valid` (`120.4 ms` vs. `569.0 ms` = **`4.72x`**, `Max |Δ| = 0.00e+00`), `conv1d_dilated_causal` (`60.3 ms` vs. `272.6 ms` = **`4.52x`**, `Max |Δ| = 0.00e+00`), `depthwise_grouped_conv2d` (`54.4 ms` vs. `235.8 ms` = **`4.34x`**, `Max |Δ| = 3.81e-06`), `rope_rotary_embedding_2d` (`57.8 ms` vs. `240.1 ms` = **`4.16x`**), `batch_matmul_transpose_lhs_rhs` (`71.9 ms` vs. `291.8 ms` = **`4.06x`**, `Max |Δ| = 0.00e+00`), `matmul_3d_batched_einsum` (`67.6 ms` vs. `272.9 ms` = **`4.04x`**, `Max |Δ| = 0.00e+00`), and `matmul_1024x1024_bf16_throughput` (`404.2 ms` vs. `803.9 ms` = **`1.99x`** on `v4-8`; `276.6 ms` vs. `936.8 ms` = **`3.39x`** on `v5litepod-4`, `Max |Δ| = 0.00e+00`) combine sub-millisecond compilation with exact XLA MXU (`DefaultBf16` / `HighBf16ThreePass` / `HighestF32`) and VPU (`F32` `K <= 1` outer-product & depthwise conv) rounding parity.

### 3.2 Binary Size, Wheel Packaging, Kernel VMA Pressure & AOT Wire Footprint

Google's official `libtpu` links the monolithic C++/LLVM/XLA-TPU/MegaScale/TensorFlow stack into a `430.97 MiB` shared object (`537,404` `.eh_frame` unwind FDEs and `752,460` internal ELF symbols). `libtpu-rs` compiles the complete 9-crate Pure-Rust workspace — including all `7,267` generated `prost` protobuf message types and `2,542` mapped hardware CSRs — into a fraction of that footprint:

- **`12.30x`–`16.89x` Smaller Shared Library**: Unstripped Linux `x86_64` `libtpu.so` is **`35.03 MiB`** (`36,733,896` B) vs. `430.97 MiB` (`451,904,656` B); stripped `libtpu.dylib` (`strip -x`) is **`25.52 MiB`** (`26,757,936` B, guarded at `<= 28.0 MiB` by `--assert-budgets`).
- **`6.55x` Smaller Linux Wheel with Universal `abi3-py39` Coverage**: The Linux `x86_64` wheel (`libtpu-0.0.53.1-cp39-abi3-linux_x86_64.whl`) is **`19.85 MiB`** (`20,815,623` B, guarded at `<= 22.0 MiB`) vs. `129.98 MiB` (`136,292,813` B) per CPython minor version of Google's wheel — serving CPython `3.9` through `3.15` (plus PEP 703 free-threaded `3.14t`/`3.15t`) from a single artifact instead of `~910 MiB` across 7 interpreter wheels.
- **`4.0x` Fewer `/dev/accel*` Kernel BAR VMAs**: Live `/proc/self/maps` verification on the 4-chip TPU `v4-8` VM confirms official `libtpu.so` maps **`32` `rw-p` BAR2 VMAs** (`8` mappings x `2 GiB` per `/dev/accel<N>` chip), whereas `libtpu-rs` maps exactly **`8` BAR apertures** (`1` BAR0 + `1` BAR2 per chip, guarded at `<= 2` VMAs/chip).
- **`121.9x`–`154.2x` Smaller Serialized AOT Executables & Offline `TPU7x` Support**: On the 64-case AOT compilation corpus ([`scripts/differential_oracle.py`](scripts/differential_oracle.py)), `libtpu-rs` compiles all **`64 / 64` cases** across all 8 TPU generations (`v2`–`v7x`, including `TPU7x` Ironwood) into `257–262` B wire payloads, whereas official `libtpu==0.0.53.1` emits `31,334–40,400` B blobs and rejects `TPU7x` topology creation offline.

### 3.3 Cross-Platform Portability, Multi-Version ABI Reach & Multi-Language SDKs

- **Runs Everywhere Without Cloud TPU Hardware**: Official `libtpu` is strictly `manylinux_2_31_x86_64` and aborts initialization if `/dev/accel*` or `/dev/vfio/*` hardware is absent. `libtpu-rs` runs natively on **Linux (`x86_64`, `aarch64`), macOS (`arm64`), and Windows (`x86_64-pc-windows-msvc`)**, binding physical `0x1ae0` `/dev/accel*` and `vfio-pci` nodes on Cloud TPU VMs and falling back deterministically to `VirtualVfioGasketDevice` on developer workstations and CI runners.
- **Zero-Configuration JAX `0.4.x`–`0.6.x` PJRT Struct-Size Compatibility**: `PjrtArgsStruct` negotiates OpenXLA `LEGACY_MIN_STRUCT_SIZE` with bounded `writeback_size` copy-back automatically, allowing older and newer `jaxlib` releases to load the same `PJRT_Api` `v0.117` (`1,144` B, `138` slots, `18` extensions) plugin without manual flags.
- **Synchronized Rust, C11, C++20 RAII & Python SDKs**: Beyond Python (`libtpu` + `libtpu.sdk` + zero-copy DLPack / PEP 3118 / `ml_dtypes`), `libtpu-rs` ships a pure-Rust crate (`libtpu-core`), `_Static_assert`-verified C11 header (`cpp/src/libtpu.h`), `-fno-exceptions -fno-rtti` C++20 RAII + monadic `Result<T>` SDK (`cpp/src/libtpu.hpp`), and introspection APIs exposing sequencer readiness, optical ICI link health, `SparseCore` subcore utilization, autotuner controls, CSR lookup, and VLIW disassembly.

### 3.4 Memory Safety, Panic Containment & 100% Verification Gates

Every `extern "C"` ABI entrypoint is guarded by `ffi_catch_unwind`. The entire workspace forbids `.unwrap()`, `.expect()`, `panic!()`, `todo!()`, `unimplemented!()`, `unreachable!()`, `anyhow`, and `thiserror` (routing all fallible operations through a single unified `derive_more` `LibTpuError` enum), and enforces **`100.00%` documentation coverage** and **`100.00%` function, line, and branch test coverage** across Rust (`79,257 / 79,257` lines), Python, and C11/C++20 (including AddressSanitizer and UndefinedBehaviorSanitizer).

---

## 4. Where `libtpu-rs` Is Worse Than Official `libtpu`

### 4.1 Sustained Bare-Metal `TensorCore` / `MXU` Silicon Throughput at Large Matrix & LLM Scale

This remains the primary performance frontier between `libtpu-rs` and official `libtpu.so`:

- **Hardware Sequencer Readiness & `--xla_tpu_hw_dispatch=auto` Graduation**: On physical Cloud TPU `v4-8` (`/dev/accel0..3`) and `v5litepod-4` (`vfio-pci`) VMs, `libtpu-rs` claims device ownership (`is_device_owned`: `0 -> 1 -> 0`), maps BAR0/BAR2 MMIO apertures (`8` VMAs across 4 chips), and implements `AsicSequencerBringUpMachine`, `HugepageStagingPool`, 64-byte `HardwareDoorbellRing` HBM DMA descriptors, `GASKET_IOCTL_MAP_DMABUF`, and hybrid `50 µs` spin + `eventfd`/MSI-X `poll()` completion. Because `/sys/class/accel/accel<N>/device/reset_on_open` defaults to `1` and unverified MMIO accesses to clock-gated `PXC_CSRS` islands (`0x0403_A000..`) can stall PCIe completions, `--xla_tpu_hw_dispatch=auto` conservatively keeps physical `TensorCore` doorbells gated until live generation-specific BAR0/HIB firmware trace replay confirms `sequencer_ready == true` on physical silicon, routing compute to the persistent GotoBLAS/BLIS-style `GemmWorkerPool` ([`tiled_gemm.rs`](crates/libtpu-core/src/hal/emulator/tiled_gemm.rs)).
- **The Empirical Warm Crossover (`1024x1024` vs. `4096x4096`–`16384x16384` LLM Shapes)**:
  - Up through **`256x256`–`512x512`** (and on **cold** `1024x1024`, where `matmul_1024x1024_bf16_throughput` finishes in **`404.2 ms` vs. `803.9 ms` [`1.99x`]** on `v4-8` and **`276.6 ms` vs. `936.8 ms` [`3.39x`]** on `v5litepod-4`), `libtpu-rs`'s sub-millisecond compile time and packed `NEON`/`AVX2`/`AVX-512` micro-kernels (`274.2–307.4 GFLOP/s` on `arm64` in Table 3B) keep end-to-end latency ahead of official `libtpu.so`.
  - On **warm steady-state `1024x1024` BF16** (`matmul_1024x1024_bf16_throughput` warm median on `v4-8`: `292.3 ms` vs. `278.2 ms`, **`0.95x`**), physical TPU `v4` `MXU` silicon overtakes `240`-vCPU host SIMD.
  - At **`4096x4096`–`16384x16384`** (`llm_scale` catalog shapes for production LLM prefill and training), physical TPU `v4` (`275 TFLOP/s` BF16, `1.2 TB/s` HBM2e), `v5p` (`459 TFLOP/s`), and `v6e` (`918 TFLOP/s`) silicon delivers **`~1,000x`–`4,500x` higher sustained throughput** than host-CPU SIMD. Validating live BAR0/HIB clock-island bring-up traces on physical `v4`–`v6e` slices so `--xla_tpu_hw_dispatch=auto` transitions to native `MXU` dispatch by default is the top forward-looking hardware milestone.

### 4.2 Sub-Millisecond Python/JAX Host-Roundtrip Overhead on Tiny Scalar Ops

Across all 100 warm workloads in Table 5.4 on `v4-8`, the only two non-GEMM rows where `libtpu-rs` trails official `libtpu.so` are sub-millisecond 4-element remainder kernels (`rem_mod_f32`: `1.147 ms` vs. `0.560 ms` [`0.49x`]; `rem_mod_i32`: `1.333 ms` vs. `0.552 ms` [`0.41x`], though both still win cold by **`3.29x`–`3.40x`** and win both cold and warm on `v5litepod-4`). Pure C-API warm dispatch in `libtpu-rs` takes just **`0.011 ms` (`11 µs`)** (`elem_fma_4096_f32` in Table 3B); tightening JAX Python `PJRT_Event` inline readiness and tiny-buffer host readback pooling on Linux `x86_64` will eliminate that remaining `~0.6 ms` wrapper floor.

### 4.3 Live Multi-Host Optical ICI Pod RDMA & Physical `SparseCore` Silicon Graduation

`libtpu-rs` implements `DeepseaRoutingTableProto` optical ICI switch CSR programming, `VC0`/`VC1` deadlock-free twisted-torus routing with live `IciLinkHealthFlags` fault-bypass BFS re-routing, generation-specific `AsyncDmaSlot` RDMA collective ring programs, `SparseCore` V2/V3 `SC0..SC3` subcore `SyncFlag` handshakes across all 19 embedding optimizers, and `Blake3`-cached `TpuScheduleAutotuner` (`--xla_tpu_autotune_level={0,1,2}`) + `SwingModuloPipeliner` overlap. On live multi-host TPU pods (`v4-64` through `v5p-8960`), however, collective traffic currently executes over `MegaScaleMultiSocketTransport` pooled TCP framing and host-emulated `SparseCore` SIMD row gather/scatter until physical optical SerDes link training and `SC0..SC3` silicon doorbells are graduated alongside `TensorCore` HIB bring-up.

---

## 5. Generated Benchmark Tables (From Real Runs)

> [!IMPORTANT]
> Do not hand-edit the tables between `<!-- BEGIN GENERATED ... -->` and `<!-- END GENERATED ... -->`. Run `python3 scripts/update_benchmarks.py` (with `--run-local` or `--ingest-diff-report`) to regenerate them from real benchmark runs, and `python3 scripts/update_benchmarks.py --check` to verify zero drift.

### 5.1 Binary, Wheel, Kernel VMA & Peak Throughput Footprint

<!-- BEGIN GENERATED ARTIFACT TABLE -->

| Dimension / Artifact | Official Google `libtpu` (`v0.0.53.1`) | `libtpu-rs` (`v0.0.53.1`) | Ratio / Delta | Advantage |
| :--- | :--- | :--- | :--- | :---: |
| Linux `x86_64` Runtime Shared Library (`libtpu.so`) | 430.97 MiB (451,904,656 B) | 35.03 MiB (36,733,896 B, unstripped) | **12.30x smaller** | `libtpu-rs` |
| macOS `arm64` Stripped Runtime (`libtpu.dylib`, `strip -x`) | Unsupported (Linux `x86_64` only) | 25.52 MiB (26,757,936 B) | **16.89x smaller vs Linux `.so`** | `libtpu-rs` |
| Linux `x86_64` Python Wheel (`.whl`, compressed) | 129.98 MiB (136,292,813 B, per-CPython) | 19.85 MiB (20,815,623 B, `abi3-py39`) | **6.55x smaller (single `abi3` wheel)** | `libtpu-rs` |
| `/dev/accel0..3` Kernel BAR VMAs Mapped (4-chip TPU v4-8) | 32 `rw-p` VMAs (8 per chip) | 8 BAR VMAs (2 per chip: BAR0 + BAR2) | **4.00x fewer kernel VMAs** | `libtpu-rs` |
| Serialized AOT `PJRT_Executable` Blob (`v2`–`v4` `stablehlo.add`) | 31,334 – 40,400 B (6/64 corpus; `TPU7x` offline error) | 257 – 262 B (64/64 corpus across `v2`–`v7x`) | **121.9x – 154.2x smaller** | `libtpu-rs` |
| Peak Single-Chip BF16 Matrix Throughput (`TPU v4` / `TPU v6e`) | 275 TFLOP/s (`v4`) / 918 TFLOP/s (`v6e`) on MXU silicon | 274.2 GFLOP/s (`arm64` NEON; 307.4 GFLOP/s F32) / 75.7–200+ GFLOP/s (`x86_64`) CPU SIMD | **~1,000x – 4,500x faster on MXU silicon** | Official `libtpu` |

<!-- END GENERATED ARTIFACT TABLE -->

### 5.2 Live Cloud TPU v4-8 Differential Summary by Category (100 JAX Workloads)

<!-- BEGIN GENERATED CATEGORY TABLE -->

*Hardware: **Google Cloud TPU (4x TPU v4, PCIe 0x1ae0:0x005e)** · JAX `0.6.2` · `2` isolated fresh-process rounds · `100/100` (`100.0%`) numerical parity*

| Category | Workloads | Parity | `libtpu-rs` Faster | Official Total (ms) | `libtpu-rs` Total (ms) | Geomean (`og / rs`) | Range (`min`–`max`) | Max `\|Δ\|` |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: | :---: | ---: |
| `arithmetic` | 8 | 8/8 | 8/8 | 641.0 | 186.0 | **3.36x** | `2.81x`–`4.05x` | `2.29e-04` |
| `autodiff_control` | 9 | 9/9 | 9/9 | 1,718.8 | 582.6 | **3.05x** | `2.13x`–`4.62x` | `1.04e-04` |
| `chlo_math` | 4 | 4/4 | 4/4 | 226.9 | 55.1 | **4.07x** | `3.67x`–`5.37x` | `1.09e-04` |
| `compare_ods` | 5 | 5/5 | 5/5 | 510.3 | 146.7 | **3.41x** | `3.21x`–`3.58x` | `6.60e-07` |
| `dtypes` | 2 | 2/2 | 2/2 | 266.8 | 63.7 | **4.10x** | `3.90x`–`4.32x` | `6.25e-02` |
| `linalg_nn` | 20 | 20/20 | 20/20 | 4,612.0 | 1,422.9 | **3.37x** | `1.99x`–`4.72x` | `2.10e-05` |
| `math` | 7 | 7/7 | 7/7 | 377.8 | 113.7 | **3.43x** | `2.72x`–`3.89x` | `6.10e-05` |
| `multi_chip_pmap` | 4 | 4/4 | 4/4 | 938.3 | 163.6 | **5.75x** | `5.29x`–`6.75x` | `0.00e+00` |
| `named_sharding` | 3 | 3/3 | 3/3 | 826.9 | 177.4 | **4.68x** | `4.60x`–`4.81x` | `2.73e-04` |
| `pad_reverse_iota` | 6 | 6/6 | 6/6 | 306.5 | 89.2 | **3.48x** | `3.08x`–`3.99x` | `0.00e+00` |
| `prng_bitwise` | 8 | 8/8 | 8/8 | 1,152.0 | 384.1 | **3.31x** | `2.40x`–`4.56x` | `1.98e-05` |
| `reduce_window` | 3 | 3/3 | 3/3 | 400.8 | 100.7 | **3.88x** | `3.68x`–`4.29x` | `0.00e+00` |
| `reductions` | 6 | 6/6 | 6/6 | 496.5 | 139.4 | **3.52x** | `2.94x`–`4.15x` | `5.17e-05` |
| `scatter_gather` | 6 | 6/6 | 6/6 | 876.4 | 216.8 | **4.01x** | `3.72x`–`4.20x` | `0.00e+00` |
| `sort_topk` | 3 | 3/3 | 3/3 | 320.0 | 82.0 | **3.82x** | `3.37x`–`4.55x` | `0.00e+00` |
| `variadic_ops` | 4 | 4/4 | 4/4 | 451.0 | 112.7 | **4.06x** | `3.67x`–`4.38x` | `0.00e+00` |
| `variadic_reduce` | 2 | 2/2 | 2/2 | 207.9 | 55.1 | **3.79x** | `3.67x`–`3.92x` | `0.00e+00` |
| **All Categories (Total / Geomean)** | **100** | **100/100** | **100/100** | **14,329.8** | **4,091.8** | **3.60x** | `1.99x`–`6.75x` | `6.25e-02` |

<!-- END GENERATED CATEGORY TABLE -->

### 5.3 Warm Steady-State Execution vs. Cold Compile Microbenchmarks

<!-- BEGIN GENERATED MICROBENCH TABLE -->

#### 3A. Cloud TPU v4-8 Host CPU (`x86_64`) Warm Tiled GEMM (`VirtualVfioGasketDevice`)

| Precision | Matrix Shape (`M=N=K`) | Warm Best (ms) | Warm Median (ms) | Target Budget (ms) | Effective Host Throughput |
| :---: | :---: | ---: | ---: | ---: | ---: |
| `f32` | `256x256` | **3.212** | 3.248 | 5.0 | **10.45 GFLOP/s** |
| `f32` | `1024x1024` | **34.117** | 34.235 | 60.0 | **62.94 GFLOP/s** |
| `bf16` | `256x256` | **3.054** | 3.109 | 5.0 | **10.99 GFLOP/s** |
| `bf16` | `1024x1024` | **28.366** | 28.546 | 60.0 | **75.71 GFLOP/s** |

#### 3B. Local Host Cold-Compile vs. Warm-Execute (`Darwin arm64`, Python `3.9.13`, `n=5`, recorded `2026-12-07T17:31:54Z`)

| Workload | Dtype | Logical Shape | Cold Compile (ms) | Warm Min (ms) | Warm Median (ms) | Effective Throughput |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: |
| `elem_fma_4096_f32` | `f32` | `4096 (1D)` | 1.141 | **0.010** | 0.011 | **0.74 GFLOP/s** |
| `reduce_sum_1024x1024_f32` | `f32` | `1024x1024 -> 1024` | 0.543 | **0.362** | 0.413 | **2.54 GFLOP/s** |
| `matmul_64x64_f32` | `f32` | `64x64 x 64x64` | 0.321 | **0.053** | 0.123 | **4.26 GFLOP/s** |
| `matmul_256x256_f32` | `f32` | `256x256 x 256x256` | 0.275 | **0.264** | 0.363 | **92.44 GFLOP/s** |
| `matmul_256x256_bf16` | `bf16` | `256x256 x 256x256` | 0.287 | **0.349** | 0.383 | **87.61 GFLOP/s** |
| `matmul_512x512_f32` | `f32` | `512x512 x 512x512` | 0.362 | **1.185** | 1.264 | **212.37 GFLOP/s** |
| `matmul_1024x1024_f32` | `f32` | `1024x1024 x 1024x1024` | 0.339 | **6.844** | 6.986 | **307.40 GFLOP/s** |
| `matmul_1024x1024_bf16` | `bf16` | `1024x1024 x 1024x1024` | 0.335 | **7.361** | 7.831 | **274.23 GFLOP/s** |

<!-- END GENERATED MICROBENCH TABLE -->

### 5.4 Complete 100-Workload Live Cloud TPU v4-8 Differential Run Table

<!-- BEGIN GENERATED WORKLOAD TABLE -->

| # | Category | Workload | Official Cold (ms) | `libtpu-rs` Cold (ms) | Cold Speedup | Official Warm Median (ms) | `libtpu-rs` Warm Median (ms) | Warm Speedup | Max `\|Δ\|` | Parity |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | `arithmetic` | `scalar_0d_add_sin` | 103.220 | 29.917 | **3.45x** | 44.123 | 9.553 | **4.62x** | `0.00e+00` | `PASS` |
| 2 | `arithmetic` | `broadcast_2d_3d_add_mul` | 153.556 | 37.872 | **4.05x** | 42.299 | 11.160 | **3.79x** | `0.00e+00` | `PASS` |
| 3 | `arithmetic` | `elem_sub_div_power` | 79.361 | 28.198 | **2.81x** | 43.076 | 10.030 | **4.29x** | `2.29e-04` | `PASS` |
| 4 | `compare_ods` | `rem_mod_f32` | 49.963 | 15.167 | **3.29x** | 0.560 | 1.147 | 0.49x | `0.00e+00` | `PASS` |
| 5 | `compare_ods` | `rem_mod_i32` | 90.439 | 26.622 | **3.40x** | 0.552 | 1.333 | 0.41x | `0.00e+00` | `PASS` |
| 6 | `compare_ods` | `nn_one_hot` | 44.838 | 13.970 | **3.21x** | 44.226 | 11.756 | **3.76x** | `0.00e+00` | `PASS` |
| 7 | `compare_ods` | `tril_triu_2d` | 125.576 | 35.242 | **3.56x** | 50.135 | 15.342 | **3.27x** | `0.00e+00` | `PASS` |
| 8 | `math` | `exp_expm1_log_log1p` | 44.972 | 13.091 | **3.44x** | 42.586 | 10.952 | **3.89x** | `6.10e-05` | `PASS` |
| 9 | `math` | `sin_cos_tanh_atan2` | 50.197 | 12.909 | **3.89x** | 49.922 | 11.398 | **4.38x** | `9.06e-06` | `PASS` |
| 10 | `math` | `sqrt_rsqrt_cbrt` | 42.345 | 11.822 | **3.58x** | 41.812 | 10.412 | **4.02x** | `9.50e-07` | `PASS` |
| 11 | `chlo_math` | `erf_erfc` | 72.208 | 13.439 | **5.37x** | 72.786 | 13.080 | **5.56x** | `2.70e-07` | `PASS` |
| 12 | `chlo_math` | `arcsin_arccos_arctan` | 46.635 | 12.603 | **3.70x** | 44.961 | 10.890 | **4.13x** | `2.40e-07` | `PASS` |
| 13 | `chlo_math` | `sinh_cosh` | 49.222 | 13.396 | **3.67x** | 45.924 | 10.709 | **4.29x** | `4.17e-06` | `PASS` |
| 14 | `chlo_math` | `arcsinh_arccosh_arctanh` | 58.823 | 15.708 | **3.74x** | 57.827 | 14.052 | **4.12x** | `1.09e-04` | `PASS` |
| 15 | `math` | `floor_ceil_round_sign` | 47.799 | 14.688 | **3.25x** | 45.680 | 12.648 | **3.61x** | `0.00e+00` | `PASS` |
| 16 | `arithmetic` | `where_clip_minmax` | 54.055 | 18.631 | **2.90x** | 51.794 | 15.130 | **3.42x** | `0.00e+00` | `PASS` |
| 17 | `arithmetic` | `bool_comparisons_and_logic` | 47.098 | 14.701 | **3.20x** | 45.893 | 12.202 | **3.76x** | `0.00e+00` | `PASS` |
| 18 | `dtypes` | `bf16_cast_and_arith` | 77.147 | 19.803 | **3.90x** | 40.843 | 9.897 | **4.13x** | `6.25e-02` | `PASS` |
| 19 | `dtypes` | `f16_int8_uint8_casts` | 189.687 | 43.891 | **4.32x** | 44.601 | 11.772 | **3.79x** | `0.00e+00` | `PASS` |
| 20 | `reductions` | `reduce_sum_mean_all_axes` | 125.440 | 31.353 | **4.00x** | 52.785 | 12.616 | **4.18x** | `0.00e+00` | `PASS` |
| 21 | `reductions` | `reduce_max_min_keepdims` | 83.113 | 21.047 | **3.95x** | 47.407 | 11.103 | **4.27x** | `0.00e+00` | `PASS` |
| 22 | `reductions` | `reduce_prod_axis1` | 52.608 | 16.041 | **3.28x** | 44.116 | 10.538 | **4.19x** | `0.00e+00` | `PASS` |
| 23 | `reductions` | `reduce_all_any_bool` | 87.045 | 20.990 | **4.15x** | 48.658 | 11.829 | **4.11x** | `0.00e+00` | `PASS` |
| 24 | `pad_reverse_iota` | `pad_constant_negative_border` | 46.376 | 14.144 | **3.28x** | 45.076 | 12.581 | **3.58x** | `0.00e+00` | `PASS` |
| 25 | `pad_reverse_iota` | `pad_interior_dilation` | 42.014 | 10.524 | **3.99x** | 41.275 | 10.016 | **4.12x** | `0.00e+00` | `PASS` |
| 26 | `pad_reverse_iota` | `flip_axis0_axis1_and_roll` | 57.102 | 16.607 | **3.44x** | 55.988 | 14.746 | **3.80x** | `0.00e+00` | `PASS` |
| 27 | `pad_reverse_iota` | `flip_both_axes_2d` | 44.079 | 12.801 | **3.44x** | 43.409 | 11.478 | **3.78x** | `0.00e+00` | `PASS` |
| 28 | `pad_reverse_iota` | `broadcasted_iota_3d_axes_0_1_2` | 50.978 | 13.721 | **3.72x** | 49.829 | 12.217 | **4.08x** | `0.00e+00` | `PASS` |
| 29 | `variadic_ops` | `concat_2_3_5_8_operands` | 131.224 | 33.454 | **3.92x** | 55.938 | 16.062 | **3.48x** | `0.00e+00` | `PASS` |
| 30 | `variadic_ops` | `stack_5_tensors_and_split` | 135.140 | 36.871 | **3.67x** | 58.359 | 18.733 | **3.12x** | `0.00e+00` | `PASS` |
| 31 | `variadic_reduce` | `argmax_axis1_and_ties` | 92.024 | 23.487 | **3.92x** | 55.470 | 14.610 | **3.80x** | `0.00e+00` | `PASS` |
| 32 | `variadic_reduce` | `argmin_axis0_and_flat` | 115.918 | 31.607 | **3.67x** | 73.676 | 19.996 | **3.68x** | `0.00e+00` | `PASS` |
| 33 | `sort_topk` | `sort_1d_asc_desc` | 108.590 | 29.842 | **3.64x** | 70.860 | 20.334 | **3.48x** | `0.00e+00` | `PASS` |
| 34 | `sort_topk` | `argsort_1d_and_2d` | 74.051 | 21.989 | **3.37x** | 76.489 | 21.337 | **3.58x** | `0.00e+00` | `PASS` |
| 35 | `sort_topk` | `top_k_1d_and_2d` | 137.351 | 30.175 | **4.55x** | 53.710 | 10.654 | **5.04x** | `0.00e+00` | `PASS` |
| 36 | `reduce_window` | `cumsum_and_cumprod_axis1` | 94.935 | 25.606 | **3.71x** | 57.391 | 16.535 | **3.47x** | `0.00e+00` | `PASS` |
| 37 | `reduce_window` | `reduce_window_max_and_sum_pool_2d` | 206.784 | 48.169 | **4.29x** | 85.610 | 21.891 | **3.91x** | `0.00e+00` | `PASS` |
| 38 | `scatter_gather` | `scatter_set_1d_2d` | 176.033 | 41.930 | **4.20x** | 66.015 | 16.603 | **3.98x** | `0.00e+00` | `PASS` |
| 39 | `scatter_gather` | `scatter_add_duplicate_indices` | 166.884 | 39.886 | **4.18x** | 54.283 | 14.365 | **3.78x** | `0.00e+00` | `PASS` |
| 40 | `scatter_gather` | `scatter_mul_max_min_duplicate_indices` | 108.660 | 29.183 | **3.72x** | 72.268 | 20.107 | **3.59x** | `0.00e+00` | `PASS` |
| 41 | `scatter_gather` | `gather_1d_2d_and_dynamic_slice` | 128.663 | 32.074 | **4.01x** | 53.749 | 14.669 | **3.66x** | `0.00e+00` | `PASS` |
| 42 | `scatter_gather` | `dynamic_update_slice_and_transpose_3d` | 173.411 | 41.514 | **4.18x** | 49.707 | 12.069 | **4.12x** | `0.00e+00` | `PASS` |
| 43 | `prng_bitwise` | `bitwise_u32_and_shift_overflow_semantics` | 47.288 | 11.770 | **4.02x** | 47.841 | 11.225 | **4.26x** | `0.00e+00` | `PASS` |
| 44 | `prng_bitwise` | `bitcast_convert_u32_f32` | 77.713 | 17.812 | **4.36x** | 39.891 | 9.580 | **4.16x** | `0.00e+00` | `PASS` |
| 45 | `prng_bitwise` | `prng_key_and_split` | 235.841 | 67.122 | **3.51x** | 198.236 | 55.891 | **3.55x** | `0.00e+00` | `PASS` |
| 46 | `prng_bitwise` | `prng_uniform_f32` | 172.305 | 62.903 | **2.74x** | 128.965 | 59.758 | **2.16x** | `0.00e+00` | `PASS` |
| 47 | `prng_bitwise` | `prng_normal_f32` | 157.226 | 65.469 | **2.40x** | 158.599 | 62.830 | **2.52x** | `1.98e-05` | `PASS` |
| 48 | `prng_bitwise` | `prng_randint_i32` | 315.919 | 120.876 | **2.61x** | 316.339 | 109.218 | **2.90x** | `0.00e+00` | `PASS` |
| 49 | `linalg_nn` | `matmul_2d_f32_and_bf16` | 212.082 | 55.326 | **3.83x** | 50.665 | 13.879 | **3.65x** | `0.00e+00` | `PASS` |
| 50 | `linalg_nn` | `matmul_3d_batched_einsum` | 272.944 | 67.623 | **4.04x** | 45.931 | 11.742 | **3.91x** | `0.00e+00` | `PASS` |
| 51 | `linalg_nn` | `matmul_256x256_bf16_throughput` | 356.409 | 103.877 | **3.43x** | 54.385 | 31.023 | **1.75x** | `0.00e+00` | `PASS` |
| 52 | `linalg_nn` | `matmul_1024x1024_bf16_throughput` | 803.930 | 404.177 | **1.99x** | 278.163 | 292.271 | 0.95x | `0.00e+00` | `PASS` |
| 53 | `linalg_nn` | `multi_head_self_attention` | 193.943 | 51.521 | **3.76x** | 67.152 | 19.120 | **3.51x** | `0.00e+00` | `PASS` |
| 54 | `linalg_nn` | `activations_relu_gelu_silu_logsoftmax` | 131.429 | 48.356 | **2.72x** | 72.220 | 24.029 | **3.01x** | `2.10e-05` | `PASS` |
| 55 | `linalg_nn` | `layernorm_and_linalg_norm` | 79.246 | 31.760 | **2.50x** | 72.202 | 22.815 | **3.16x** | `9.50e-07` | `PASS` |
| 56 | `linalg_nn` | `conv2d_same_and_strided_valid` | 569.001 | 120.442 | **4.72x** | 126.701 | 24.001 | **5.28x** | `0.00e+00` | `PASS` |
| 57 | `autodiff_control` | `autodiff_grad_grad_and_vmap_grad` | 195.219 | 68.269 | **2.86x** | 97.652 | 31.228 | **3.13x** | `1.04e-04` | `PASS` |
| 58 | `autodiff_control` | `mlp_train_5steps_stacked_losses` | 358.619 | 119.129 | **3.01x** | 198.545 | 66.210 | **3.00x** | `6.00e-08` | `PASS` |
| 59 | `autodiff_control` | `control_cond_and_switch` | 212.234 | 45.971 | **4.62x** | 125.748 | 27.400 | **4.59x** | `0.00e+00` | `PASS` |
| 60 | `autodiff_control` | `control_fori_scan_while` | 552.872 | 196.926 | **2.81x** | 208.653 | 53.944 | **3.87x** | `0.00e+00` | `PASS` |
| 61 | `multi_chip_pmap` | `pmap_psum_and_pmean` | 190.048 | 35.190 | **5.40x** | 94.456 | 14.331 | **6.59x** | `0.00e+00` | `PASS` |
| 62 | `multi_chip_pmap` | `pmap_pmax_and_pmin` | 232.290 | 34.415 | **6.75x** | 175.715 | 24.666 | **7.12x** | `0.00e+00` | `PASS` |
| 63 | `multi_chip_pmap` | `pmap_all_gather_and_psum_scatter` | 296.489 | 52.480 | **5.65x** | 154.828 | 24.956 | **6.20x** | `0.00e+00` | `PASS` |
| 64 | `multi_chip_pmap` | `pmap_ppermute_and_all_to_all` | 219.482 | 41.471 | **5.29x** | 129.142 | 22.957 | **5.63x** | `0.00e+00` | `PASS` |
| 65 | `named_sharding` | `named_sharding_dp_matmul_and_replicated_weight` | 368.892 | 79.404 | **4.65x** | 62.257 | 13.418 | **4.64x** | `0.00e+00` | `PASS` |
| 66 | `named_sharding` | `named_sharding_tp_2x2_mesh` | 168.001 | 34.924 | **4.81x** | 63.145 | 12.836 | **4.92x** | `0.00e+00` | `PASS` |
| 67 | `named_sharding` | `named_sharding_dp_value_and_grad` | 289.969 | 63.059 | **4.60x** | 102.889 | 20.338 | **5.06x** | `2.73e-04` | `PASS` |
| 68 | `arithmetic` | `abs_neg_square_reciprocal` | 52.787 | 15.785 | **3.34x** | 50.231 | 12.460 | **4.03x** | `0.00e+00` | `PASS` |
| 69 | `math` | `tan_and_deg2rad_rad2deg` | 50.806 | 13.619 | **3.73x** | 49.341 | 12.203 | **4.04x** | `3.00e-08` | `PASS` |
| 70 | `math` | `exp2_and_log2_log10` | 54.210 | 15.363 | **3.53x** | 51.602 | 13.069 | **3.95x** | `2.26e-06` | `PASS` |
| 71 | `linalg_nn` | `sigmoid_softplus_leaky_relu` | 64.921 | 23.626 | **2.75x** | 63.221 | 20.988 | **3.01x** | `1.74e-05` | `PASS` |
| 72 | `linalg_nn` | `elu_celu_hard_swish` | 73.352 | 33.178 | **2.21x** | 66.317 | 23.232 | **2.85x** | `1.97e-06` | `PASS` |
| 73 | `linalg_nn` | `outer_product_and_trace_diag` | 92.580 | 36.802 | **2.52x** | 82.051 | 23.732 | **3.46x** | `0.00e+00` | `PASS` |
| 74 | `pad_reverse_iota` | `eye_and_diag_construct` | 65.934 | 21.398 | **3.08x** | 57.148 | 17.833 | **3.20x** | `0.00e+00` | `PASS` |
| 75 | `variadic_ops` | `repeat_and_tile_2d` | 94.182 | 21.732 | **4.33x** | 52.286 | 12.212 | **4.28x** | `0.00e+00` | `PASS` |
| 76 | `variadic_ops` | `squeeze_expand_dims_swapaxes` | 90.475 | 20.670 | **4.38x** | 47.668 | 11.250 | **4.24x** | `0.00e+00` | `PASS` |
| 77 | `math` | `meshgrid_and_hypot` | 87.442 | 32.184 | **2.72x** | 74.601 | 20.473 | **3.64x** | `1.91e-06` | `PASS` |
| 78 | `arithmetic` | `diff_1st_and_2nd_order` | 104.532 | 28.064 | **3.72x** | 58.300 | 15.260 | **3.82x** | `0.00e+00` | `PASS` |
| 79 | `reductions` | `var_and_std_axis0` | 75.433 | 25.189 | **2.99x** | 69.582 | 19.197 | **3.62x** | `0.00e+00` | `PASS` |
| 80 | `reductions` | `logsumexp_axis1` | 72.844 | 24.778 | **2.94x** | 65.577 | 18.197 | **3.60x** | `5.17e-05` | `PASS` |
| 81 | `prng_bitwise` | `bitwise_and_or_xor_not_i32` | 54.508 | 18.157 | **3.00x** | 52.053 | 12.546 | **4.15x** | `0.00e+00` | `PASS` |
| 82 | `prng_bitwise` | `population_count_and_clz_i32` | 91.198 | 19.995 | **4.56x** | 47.729 | 10.742 | **4.44x** | `0.00e+00` | `PASS` |
| 83 | `linalg_nn` | `conv1d_dilated_causal` | 272.580 | 60.271 | **4.52x** | 54.274 | 12.815 | **4.24x** | `0.00e+00` | `PASS` |
| 84 | `linalg_nn` | `depthwise_grouped_conv2d` | 235.755 | 54.373 | **4.34x** | 56.938 | 13.048 | **4.36x** | `3.81e-06` | `PASS` |
| 85 | `autodiff_control` | `jvp_and_linearize` | 54.254 | 15.348 | **3.53x** | 54.709 | 13.271 | **4.12x** | `6.00e-08` | `PASS` |
| 86 | `autodiff_control` | `jacobian_forward_and_reverse` | 119.492 | 51.480 | **2.32x** | 111.457 | 42.310 | **2.63x** | `1.20e-07` | `PASS` |
| 87 | `linalg_nn` | `cosine_similarity_matrix` | 151.639 | 41.087 | **3.69x** | 61.302 | 16.296 | **3.76x** | `2.40e-07` | `PASS` |
| 88 | `linalg_nn` | `rms_norm_residual_block` | 219.787 | 60.846 | **3.61x** | 61.908 | 15.571 | **3.98x** | `4.80e-07` | `PASS` |
| 89 | `linalg_nn` | `swiglu_ffn_block` | 70.660 | 23.326 | **3.03x** | 70.915 | 20.715 | **3.42x** | `0.00e+00` | `PASS` |
| 90 | `linalg_nn` | `rope_rotary_embedding_2d` | 240.108 | 57.769 | **4.16x** | 64.664 | 17.623 | **3.67x** | `4.80e-07` | `PASS` |
| 91 | `compare_ods` | `causal_masked_attention_scores` | 199.494 | 55.647 | **3.58x** | 66.972 | 18.846 | **3.55x** | `6.60e-07` | `PASS` |
| 92 | `autodiff_control` | `cross_entropy_loss_and_grad` | 108.030 | 50.767 | **2.13x** | 81.762 | 26.488 | **3.09x** | `2.10e-07` | `PASS` |
| 93 | `autodiff_control` | `adam_single_step_update` | 65.002 | 20.168 | **3.22x** | 65.838 | 19.464 | **3.38x** | `0.00e+00` | `PASS` |
| 94 | `autodiff_control` | `select_n_three_way` | 53.075 | 14.549 | **3.65x** | 49.861 | 13.634 | **3.66x** | `0.00e+00` | `PASS` |
| 95 | `arithmetic` | `clamp_and_integer_pow` | 46.344 | 12.876 | **3.60x** | 48.352 | 11.791 | **4.10x** | `0.00e+00` | `PASS` |
| 96 | `linalg_nn` | `batch_matmul_transpose_lhs_rhs` | 291.786 | 71.899 | **4.06x** | 53.006 | 13.489 | **3.93x** | `0.00e+00` | `PASS` |
| 97 | `reduce_window` | `cumsum_axis0_2d` | 99.102 | 26.923 | **3.68x** | 54.742 | 15.890 | **3.45x** | `0.00e+00` | `PASS` |
| 98 | `scatter_gather` | `take_along_axis_2d` | 122.747 | 32.252 | **3.81x** | 79.170 | 19.490 | **4.06x** | `0.00e+00` | `PASS` |
| 99 | `linalg_nn` | `bf16_device_put_matmul_256` | 184.352 | 51.273 | **3.60x** | 51.401 | 21.306 | **2.41x** | `0.00e+00` | `PASS` |
| 100 | `linalg_nn` | `f32_device_put_matmul_256` | 95.473 | 25.399 | **3.76x** | 50.697 | 14.647 | **3.46x** | `0.00e+00` | `PASS` |

<!-- END GENERATED WORKLOAD TABLE -->

---

## 6. Rerunning & Updating Benchmarks

### Local Host Microbenchmark Rerun (macOS / Linux / Windows)

Rebuilds the release shared library (if needed), executes the live `libtpu.TpuClient` cold-compile & warm-execute microbenchmark suite, updates the embedded JSON run manifest below, and regenerates [Table 3B](#53-warm-steady-state-execution-vs-cold-compile-microbenchmarks):

```bash
cargo build --release -p libtpu-c-api
TPU_LIBRARY_PATH="$PWD/target/release/libtpu.dylib" python3 scripts/update_benchmarks.py --run-local
```

*(On Linux use `target/release/libtpu.so`; on Windows use `target\release\tpu.dll`.)*

### Live Cloud TPU Differential & Multi-Accelerator Matrix Reruns (`experiment_runner.sh`)

Provisions (or reuses) a Cloud TPU VM, runs the 2-round 100-workload isolated cold+warm JAX differential suite against both official `libtpu.so` and `libtpu-rs` (with optional `--include-llm-scale`), syncs `jax_differential_report.json` back to `./logs/<vm_name>/results/`, refreshes `BENCHMARKS.md`, and deprovisions the TPU VM:

```bash
./scripts/experiment_runner.sh provision --project=multiml --zone=us-central2-b --vm-name=libtpu-v4-8 --size=v4-8 --spot --mode=tpu-vm
./scripts/experiment_runner.sh wait-ready --project=multiml --zone=us-central2-b --vm-name=libtpu-v4-8 --mode=tpu-vm
./scripts/experiment_runner.sh diff-jax --project=multiml --zone=us-central2-b --vm-name=libtpu-v4-8 --mode=tpu-vm --warm-runs=5
./scripts/experiment_runner.sh deprovision --project=multiml --zone=us-central2-b --vm-name=libtpu-v4-8 --mode=tpu-vm
```

To sweep a multi-zone / multi-accelerator Cloud TPU matrix (`v4-8`, `v5litepod-4`, `v5p-8`, `v6e-4`) end-to-end with automatic per-leg teardown:

```bash
./scripts/experiment_runner.sh diff-matrix --project=multiml --vm-name=libtpu-mtx --spot --matrix=us-central2-b:v4-8,europe-west4-b:v5litepod-4,us-east5-a:v5p-8,europe-west4-a:v6e-4
```

You can also re-ingest any captured `jax_differential_report.json` (plus optional warm GEMM logs and artifact directories) offline:

```bash
python3 scripts/update_benchmarks.py \
  --ingest-diff-report logs/libtpu-mtx-v4-8/results/jax_differential_report.json \
  --warm-log logs/tpu-v6e-vm/streams/20261206T184156Z_exec.stdout.log \
  --artifacts-dir logs/tpu-v6e-vm/results/artifacts
```

### Verify Zero Table Drift & Footprint/Latency Budgets (`--check --assert-budgets`)

```bash
python3 scripts/update_benchmarks.py --check --assert-budgets
```

### Embedded Benchmark Run Manifest

<!-- BEGIN EMBEDDED BENCHMARK JSON -->

<details>
<summary>Click to expand embedded raw benchmark run manifest (JSON)</summary>

```json
{
  "schema_version": "1.0.0",
  "artifact_footprints": [
    {
      "metric": "Linux `x86_64` Runtime Shared Library (`libtpu.so`)",
      "official_display": "430.97 MiB (451,904,656 B)",
      "rs_display": "35.03 MiB (36,733,896 B, unstripped)",
      "ratio_display": "12.30x smaller",
      "winner": "`libtpu-rs`"
    },
    {
      "metric": "macOS `arm64` Stripped Runtime (`libtpu.dylib`, `strip -x`)",
      "official_display": "Unsupported (Linux `x86_64` only)",
      "rs_display": "25.52 MiB (26,757,936 B)",
      "ratio_display": "16.89x smaller vs Linux `.so`",
      "winner": "`libtpu-rs`"
    },
    {
      "metric": "Linux `x86_64` Python Wheel (`.whl`, compressed)",
      "official_display": "129.98 MiB (136,292,813 B, per-CPython)",
      "rs_display": "19.85 MiB (20,815,623 B, `abi3-py39`)",
      "ratio_display": "6.55x smaller (single `abi3` wheel)",
      "winner": "`libtpu-rs`"
    },
    {
      "metric": "`/dev/accel0..3` Kernel BAR VMAs Mapped (4-chip TPU v4-8)",
      "official_display": "32 `rw-p` VMAs (8 per chip)",
      "rs_display": "8 BAR VMAs (2 per chip: BAR0 + BAR2)",
      "ratio_display": "4.00x fewer kernel VMAs",
      "winner": "`libtpu-rs`"
    },
    {
      "metric": "Serialized AOT `PJRT_Executable` Blob (`v2`\u2013`v4` `stablehlo.add`)",
      "official_display": "31,334 \u2013 40,400 B (6/64 corpus; `TPU7x` offline error)",
      "rs_display": "257 \u2013 262 B (64/64 corpus across `v2`\u2013`v7x`)",
      "ratio_display": "121.9x \u2013 154.2x smaller",
      "winner": "`libtpu-rs`"
    },
    {
      "metric": "Peak Single-Chip BF16 Matrix Throughput (`TPU v4` / `TPU v6e`)",
      "official_display": "275 TFLOP/s (`v4`) / 918 TFLOP/s (`v6e`) on MXU silicon",
      "rs_display": "274.2 GFLOP/s (`arm64` NEON; 307.4 GFLOP/s F32) / 75.7\u2013200+ GFLOP/s (`x86_64`) CPU SIMD",
      "ratio_display": "~1,000x \u2013 4,500x faster on MXU silicon",
      "winner": "Official `libtpu`"
    }
  ],
  "cloud_tpu_differential": {
    "hardware": "Google Cloud TPU (4x TPU v4, PCIe 0x1ae0:0x005e)",
    "jax_version": "0.6.2",
    "rounds": 2,
    "total_workloads": 100,
    "passed_workloads": 100,
    "og_accel_vmas": 32,
    "rs_accel_vmas": 8,
    "comparisons": [
      {
        "name": "scalar_0d_add_sin",
        "category": "arithmetic",
        "status": "PASS",
        "og_duration_ms": 103.22,
        "rs_duration_ms": 29.917,
        "max_abs_diff": 0.0,
        "og_cold_ms": 103.22,
        "rs_cold_ms": 29.917,
        "og_warm_median_ms": 44.123,
        "rs_warm_median_ms": 9.553
      },
      {
        "name": "broadcast_2d_3d_add_mul",
        "category": "arithmetic",
        "status": "PASS",
        "og_duration_ms": 153.556,
        "rs_duration_ms": 37.872,
        "max_abs_diff": 0.0,
        "og_cold_ms": 153.556,
        "rs_cold_ms": 37.872,
        "og_warm_median_ms": 42.299,
        "rs_warm_median_ms": 11.16
      },
      {
        "name": "elem_sub_div_power",
        "category": "arithmetic",
        "status": "PASS",
        "og_duration_ms": 79.361,
        "rs_duration_ms": 28.198,
        "max_abs_diff": 0.00022888,
        "og_cold_ms": 79.361,
        "rs_cold_ms": 28.198,
        "og_warm_median_ms": 43.076,
        "rs_warm_median_ms": 10.03
      },
      {
        "name": "rem_mod_f32",
        "category": "compare_ods",
        "status": "PASS",
        "og_duration_ms": 49.963,
        "rs_duration_ms": 15.167,
        "max_abs_diff": 0.0,
        "og_cold_ms": 49.963,
        "rs_cold_ms": 15.167,
        "og_warm_median_ms": 0.56,
        "rs_warm_median_ms": 1.147
      },
      {
        "name": "rem_mod_i32",
        "category": "compare_ods",
        "status": "PASS",
        "og_duration_ms": 90.439,
        "rs_duration_ms": 26.622,
        "max_abs_diff": 0.0,
        "og_cold_ms": 90.439,
        "rs_cold_ms": 26.622,
        "og_warm_median_ms": 0.552,
        "rs_warm_median_ms": 1.333
      },
      {
        "name": "nn_one_hot",
        "category": "compare_ods",
        "status": "PASS",
        "og_duration_ms": 44.838,
        "rs_duration_ms": 13.97,
        "max_abs_diff": 0.0,
        "og_cold_ms": 44.838,
        "rs_cold_ms": 13.97,
        "og_warm_median_ms": 44.226,
        "rs_warm_median_ms": 11.756
      },
      {
        "name": "tril_triu_2d",
        "category": "compare_ods",
        "status": "PASS",
        "og_duration_ms": 125.576,
        "rs_duration_ms": 35.242,
        "max_abs_diff": 0.0,
        "og_cold_ms": 125.576,
        "rs_cold_ms": 35.242,
        "og_warm_median_ms": 50.135,
        "rs_warm_median_ms": 15.342
      },
      {
        "name": "exp_expm1_log_log1p",
        "category": "math",
        "status": "PASS",
        "og_duration_ms": 44.972,
        "rs_duration_ms": 13.091,
        "max_abs_diff": 6.104e-05,
        "og_cold_ms": 44.972,
        "rs_cold_ms": 13.091,
        "og_warm_median_ms": 42.586,
        "rs_warm_median_ms": 10.952
      },
      {
        "name": "sin_cos_tanh_atan2",
        "category": "math",
        "status": "PASS",
        "og_duration_ms": 50.197,
        "rs_duration_ms": 12.909,
        "max_abs_diff": 9.06e-06,
        "og_cold_ms": 50.197,
        "rs_cold_ms": 12.909,
        "og_warm_median_ms": 49.922,
        "rs_warm_median_ms": 11.398
      },
      {
        "name": "sqrt_rsqrt_cbrt",
        "category": "math",
        "status": "PASS",
        "og_duration_ms": 42.345,
        "rs_duration_ms": 11.822,
        "max_abs_diff": 9.5e-07,
        "og_cold_ms": 42.345,
        "rs_cold_ms": 11.822,
        "og_warm_median_ms": 41.812,
        "rs_warm_median_ms": 10.412
      },
      {
        "name": "erf_erfc",
        "category": "chlo_math",
        "status": "PASS",
        "og_duration_ms": 72.208,
        "rs_duration_ms": 13.439,
        "max_abs_diff": 2.7e-07,
        "og_cold_ms": 72.208,
        "rs_cold_ms": 13.439,
        "og_warm_median_ms": 72.786,
        "rs_warm_median_ms": 13.08
      },
      {
        "name": "arcsin_arccos_arctan",
        "category": "chlo_math",
        "status": "PASS",
        "og_duration_ms": 46.635,
        "rs_duration_ms": 12.603,
        "max_abs_diff": 2.4e-07,
        "og_cold_ms": 46.635,
        "rs_cold_ms": 12.603,
        "og_warm_median_ms": 44.961,
        "rs_warm_median_ms": 10.89
      },
      {
        "name": "sinh_cosh",
        "category": "chlo_math",
        "status": "PASS",
        "og_duration_ms": 49.222,
        "rs_duration_ms": 13.396,
        "max_abs_diff": 4.17e-06,
        "og_cold_ms": 49.222,
        "rs_cold_ms": 13.396,
        "og_warm_median_ms": 45.924,
        "rs_warm_median_ms": 10.709
      },
      {
        "name": "arcsinh_arccosh_arctanh",
        "category": "chlo_math",
        "status": "PASS",
        "og_duration_ms": 58.823,
        "rs_duration_ms": 15.708,
        "max_abs_diff": 0.00010854,
        "og_cold_ms": 58.823,
        "rs_cold_ms": 15.708,
        "og_warm_median_ms": 57.827,
        "rs_warm_median_ms": 14.052
      },
      {
        "name": "floor_ceil_round_sign",
        "category": "math",
        "status": "PASS",
        "og_duration_ms": 47.799,
        "rs_duration_ms": 14.688,
        "max_abs_diff": 0.0,
        "og_cold_ms": 47.799,
        "rs_cold_ms": 14.688,
        "og_warm_median_ms": 45.68,
        "rs_warm_median_ms": 12.648
      },
      {
        "name": "where_clip_minmax",
        "category": "arithmetic",
        "status": "PASS",
        "og_duration_ms": 54.055,
        "rs_duration_ms": 18.631,
        "max_abs_diff": 0.0,
        "og_cold_ms": 54.055,
        "rs_cold_ms": 18.631,
        "og_warm_median_ms": 51.794,
        "rs_warm_median_ms": 15.13
      },
      {
        "name": "bool_comparisons_and_logic",
        "category": "arithmetic",
        "status": "PASS",
        "og_duration_ms": 47.098,
        "rs_duration_ms": 14.701,
        "max_abs_diff": 0.0,
        "og_cold_ms": 47.098,
        "rs_cold_ms": 14.701,
        "og_warm_median_ms": 45.893,
        "rs_warm_median_ms": 12.202
      },
      {
        "name": "bf16_cast_and_arith",
        "category": "dtypes",
        "status": "PASS",
        "og_duration_ms": 77.147,
        "rs_duration_ms": 19.803,
        "max_abs_diff": 0.0625,
        "og_cold_ms": 77.147,
        "rs_cold_ms": 19.803,
        "og_warm_median_ms": 40.843,
        "rs_warm_median_ms": 9.897
      },
      {
        "name": "f16_int8_uint8_casts",
        "category": "dtypes",
        "status": "PASS",
        "og_duration_ms": 189.687,
        "rs_duration_ms": 43.891,
        "max_abs_diff": 0.0,
        "og_cold_ms": 189.687,
        "rs_cold_ms": 43.891,
        "og_warm_median_ms": 44.601,
        "rs_warm_median_ms": 11.772
      },
      {
        "name": "reduce_sum_mean_all_axes",
        "category": "reductions",
        "status": "PASS",
        "og_duration_ms": 125.44,
        "rs_duration_ms": 31.353,
        "max_abs_diff": 0.0,
        "og_cold_ms": 125.44,
        "rs_cold_ms": 31.353,
        "og_warm_median_ms": 52.785,
        "rs_warm_median_ms": 12.616
      },
      {
        "name": "reduce_max_min_keepdims",
        "category": "reductions",
        "status": "PASS",
        "og_duration_ms": 83.113,
        "rs_duration_ms": 21.047,
        "max_abs_diff": 0.0,
        "og_cold_ms": 83.113,
        "rs_cold_ms": 21.047,
        "og_warm_median_ms": 47.407,
        "rs_warm_median_ms": 11.103
      },
      {
        "name": "reduce_prod_axis1",
        "category": "reductions",
        "status": "PASS",
        "og_duration_ms": 52.608,
        "rs_duration_ms": 16.041,
        "max_abs_diff": 0.0,
        "og_cold_ms": 52.608,
        "rs_cold_ms": 16.041,
        "og_warm_median_ms": 44.116,
        "rs_warm_median_ms": 10.538
      },
      {
        "name": "reduce_all_any_bool",
        "category": "reductions",
        "status": "PASS",
        "og_duration_ms": 87.045,
        "rs_duration_ms": 20.99,
        "max_abs_diff": 0.0,
        "og_cold_ms": 87.045,
        "rs_cold_ms": 20.99,
        "og_warm_median_ms": 48.658,
        "rs_warm_median_ms": 11.829
      },
      {
        "name": "pad_constant_negative_border",
        "category": "pad_reverse_iota",
        "status": "PASS",
        "og_duration_ms": 46.376,
        "rs_duration_ms": 14.144,
        "max_abs_diff": 0.0,
        "og_cold_ms": 46.376,
        "rs_cold_ms": 14.144,
        "og_warm_median_ms": 45.076,
        "rs_warm_median_ms": 12.581
      },
      {
        "name": "pad_interior_dilation",
        "category": "pad_reverse_iota",
        "status": "PASS",
        "og_duration_ms": 42.014,
        "rs_duration_ms": 10.524,
        "max_abs_diff": 0.0,
        "og_cold_ms": 42.014,
        "rs_cold_ms": 10.524,
        "og_warm_median_ms": 41.275,
        "rs_warm_median_ms": 10.016
      },
      {
        "name": "flip_axis0_axis1_and_roll",
        "category": "pad_reverse_iota",
        "status": "PASS",
        "og_duration_ms": 57.102,
        "rs_duration_ms": 16.607,
        "max_abs_diff": 0.0,
        "og_cold_ms": 57.102,
        "rs_cold_ms": 16.607,
        "og_warm_median_ms": 55.988,
        "rs_warm_median_ms": 14.746
      },
      {
        "name": "flip_both_axes_2d",
        "category": "pad_reverse_iota",
        "status": "PASS",
        "og_duration_ms": 44.079,
        "rs_duration_ms": 12.801,
        "max_abs_diff": 0.0,
        "og_cold_ms": 44.079,
        "rs_cold_ms": 12.801,
        "og_warm_median_ms": 43.409,
        "rs_warm_median_ms": 11.478
      },
      {
        "name": "broadcasted_iota_3d_axes_0_1_2",
        "category": "pad_reverse_iota",
        "status": "PASS",
        "og_duration_ms": 50.978,
        "rs_duration_ms": 13.721,
        "max_abs_diff": 0.0,
        "og_cold_ms": 50.978,
        "rs_cold_ms": 13.721,
        "og_warm_median_ms": 49.829,
        "rs_warm_median_ms": 12.217
      },
      {
        "name": "concat_2_3_5_8_operands",
        "category": "variadic_ops",
        "status": "PASS",
        "og_duration_ms": 131.224,
        "rs_duration_ms": 33.454,
        "max_abs_diff": 0.0,
        "og_cold_ms": 131.224,
        "rs_cold_ms": 33.454,
        "og_warm_median_ms": 55.938,
        "rs_warm_median_ms": 16.062
      },
      {
        "name": "stack_5_tensors_and_split",
        "category": "variadic_ops",
        "status": "PASS",
        "og_duration_ms": 135.14,
        "rs_duration_ms": 36.871,
        "max_abs_diff": 0.0,
        "og_cold_ms": 135.14,
        "rs_cold_ms": 36.871,
        "og_warm_median_ms": 58.359,
        "rs_warm_median_ms": 18.733
      },
      {
        "name": "argmax_axis1_and_ties",
        "category": "variadic_reduce",
        "status": "PASS",
        "og_duration_ms": 92.024,
        "rs_duration_ms": 23.487,
        "max_abs_diff": 0.0,
        "og_cold_ms": 92.024,
        "rs_cold_ms": 23.487,
        "og_warm_median_ms": 55.47,
        "rs_warm_median_ms": 14.61
      },
      {
        "name": "argmin_axis0_and_flat",
        "category": "variadic_reduce",
        "status": "PASS",
        "og_duration_ms": 115.918,
        "rs_duration_ms": 31.607,
        "max_abs_diff": 0.0,
        "og_cold_ms": 115.918,
        "rs_cold_ms": 31.607,
        "og_warm_median_ms": 73.676,
        "rs_warm_median_ms": 19.996
      },
      {
        "name": "sort_1d_asc_desc",
        "category": "sort_topk",
        "status": "PASS",
        "og_duration_ms": 108.59,
        "rs_duration_ms": 29.842,
        "max_abs_diff": 0.0,
        "og_cold_ms": 108.59,
        "rs_cold_ms": 29.842,
        "og_warm_median_ms": 70.86,
        "rs_warm_median_ms": 20.334
      },
      {
        "name": "argsort_1d_and_2d",
        "category": "sort_topk",
        "status": "PASS",
        "og_duration_ms": 74.051,
        "rs_duration_ms": 21.989,
        "max_abs_diff": 0.0,
        "og_cold_ms": 74.051,
        "rs_cold_ms": 21.989,
        "og_warm_median_ms": 76.489,
        "rs_warm_median_ms": 21.337
      },
      {
        "name": "top_k_1d_and_2d",
        "category": "sort_topk",
        "status": "PASS",
        "og_duration_ms": 137.351,
        "rs_duration_ms": 30.175,
        "max_abs_diff": 0.0,
        "og_cold_ms": 137.351,
        "rs_cold_ms": 30.175,
        "og_warm_median_ms": 53.71,
        "rs_warm_median_ms": 10.654
      },
      {
        "name": "cumsum_and_cumprod_axis1",
        "category": "reduce_window",
        "status": "PASS",
        "og_duration_ms": 94.935,
        "rs_duration_ms": 25.606,
        "max_abs_diff": 0.0,
        "og_cold_ms": 94.935,
        "rs_cold_ms": 25.606,
        "og_warm_median_ms": 57.391,
        "rs_warm_median_ms": 16.535
      },
      {
        "name": "reduce_window_max_and_sum_pool_2d",
        "category": "reduce_window",
        "status": "PASS",
        "og_duration_ms": 206.784,
        "rs_duration_ms": 48.169,
        "max_abs_diff": 0.0,
        "og_cold_ms": 206.784,
        "rs_cold_ms": 48.169,
        "og_warm_median_ms": 85.61,
        "rs_warm_median_ms": 21.891
      },
      {
        "name": "scatter_set_1d_2d",
        "category": "scatter_gather",
        "status": "PASS",
        "og_duration_ms": 176.033,
        "rs_duration_ms": 41.93,
        "max_abs_diff": 0.0,
        "og_cold_ms": 176.033,
        "rs_cold_ms": 41.93,
        "og_warm_median_ms": 66.015,
        "rs_warm_median_ms": 16.603
      },
      {
        "name": "scatter_add_duplicate_indices",
        "category": "scatter_gather",
        "status": "PASS",
        "og_duration_ms": 166.884,
        "rs_duration_ms": 39.886,
        "max_abs_diff": 0.0,
        "og_cold_ms": 166.884,
        "rs_cold_ms": 39.886,
        "og_warm_median_ms": 54.283,
        "rs_warm_median_ms": 14.365
      },
      {
        "name": "scatter_mul_max_min_duplicate_indices",
        "category": "scatter_gather",
        "status": "PASS",
        "og_duration_ms": 108.66,
        "rs_duration_ms": 29.183,
        "max_abs_diff": 0.0,
        "og_cold_ms": 108.66,
        "rs_cold_ms": 29.183,
        "og_warm_median_ms": 72.268,
        "rs_warm_median_ms": 20.107
      },
      {
        "name": "gather_1d_2d_and_dynamic_slice",
        "category": "scatter_gather",
        "status": "PASS",
        "og_duration_ms": 128.663,
        "rs_duration_ms": 32.074,
        "max_abs_diff": 0.0,
        "og_cold_ms": 128.663,
        "rs_cold_ms": 32.074,
        "og_warm_median_ms": 53.749,
        "rs_warm_median_ms": 14.669
      },
      {
        "name": "dynamic_update_slice_and_transpose_3d",
        "category": "scatter_gather",
        "status": "PASS",
        "og_duration_ms": 173.411,
        "rs_duration_ms": 41.514,
        "max_abs_diff": 0.0,
        "og_cold_ms": 173.411,
        "rs_cold_ms": 41.514,
        "og_warm_median_ms": 49.707,
        "rs_warm_median_ms": 12.069
      },
      {
        "name": "bitwise_u32_and_shift_overflow_semantics",
        "category": "prng_bitwise",
        "status": "PASS",
        "og_duration_ms": 47.288,
        "rs_duration_ms": 11.77,
        "max_abs_diff": 0.0,
        "og_cold_ms": 47.288,
        "rs_cold_ms": 11.77,
        "og_warm_median_ms": 47.841,
        "rs_warm_median_ms": 11.225
      },
      {
        "name": "bitcast_convert_u32_f32",
        "category": "prng_bitwise",
        "status": "PASS",
        "og_duration_ms": 77.713,
        "rs_duration_ms": 17.812,
        "max_abs_diff": 0.0,
        "og_cold_ms": 77.713,
        "rs_cold_ms": 17.812,
        "og_warm_median_ms": 39.891,
        "rs_warm_median_ms": 9.58
      },
      {
        "name": "prng_key_and_split",
        "category": "prng_bitwise",
        "status": "PASS",
        "og_duration_ms": 235.841,
        "rs_duration_ms": 67.122,
        "max_abs_diff": 0.0,
        "og_cold_ms": 235.841,
        "rs_cold_ms": 67.122,
        "og_warm_median_ms": 198.236,
        "rs_warm_median_ms": 55.891
      },
      {
        "name": "prng_uniform_f32",
        "category": "prng_bitwise",
        "status": "PASS",
        "og_duration_ms": 172.305,
        "rs_duration_ms": 62.903,
        "max_abs_diff": 0.0,
        "og_cold_ms": 172.305,
        "rs_cold_ms": 62.903,
        "og_warm_median_ms": 128.965,
        "rs_warm_median_ms": 59.758
      },
      {
        "name": "prng_normal_f32",
        "category": "prng_bitwise",
        "status": "PASS",
        "og_duration_ms": 157.226,
        "rs_duration_ms": 65.469,
        "max_abs_diff": 1.979e-05,
        "og_cold_ms": 157.226,
        "rs_cold_ms": 65.469,
        "og_warm_median_ms": 158.599,
        "rs_warm_median_ms": 62.83
      },
      {
        "name": "prng_randint_i32",
        "category": "prng_bitwise",
        "status": "PASS",
        "og_duration_ms": 315.919,
        "rs_duration_ms": 120.876,
        "max_abs_diff": 0.0,
        "og_cold_ms": 315.919,
        "rs_cold_ms": 120.876,
        "og_warm_median_ms": 316.339,
        "rs_warm_median_ms": 109.218
      },
      {
        "name": "matmul_2d_f32_and_bf16",
        "category": "linalg_nn",
        "status": "PASS",
        "og_duration_ms": 212.082,
        "rs_duration_ms": 55.326,
        "max_abs_diff": 0.0,
        "og_cold_ms": 212.082,
        "rs_cold_ms": 55.326,
        "og_warm_median_ms": 50.665,
        "rs_warm_median_ms": 13.879
      },
      {
        "name": "matmul_3d_batched_einsum",
        "category": "linalg_nn",
        "status": "PASS",
        "og_duration_ms": 272.944,
        "rs_duration_ms": 67.623,
        "max_abs_diff": 0.0,
        "og_cold_ms": 272.944,
        "rs_cold_ms": 67.623,
        "og_warm_median_ms": 45.931,
        "rs_warm_median_ms": 11.742
      },
      {
        "name": "matmul_256x256_bf16_throughput",
        "category": "linalg_nn",
        "status": "PASS",
        "og_duration_ms": 356.409,
        "rs_duration_ms": 103.877,
        "max_abs_diff": 0.0,
        "og_cold_ms": 356.409,
        "rs_cold_ms": 103.877,
        "og_warm_median_ms": 54.385,
        "rs_warm_median_ms": 31.023
      },
      {
        "name": "matmul_1024x1024_bf16_throughput",
        "category": "linalg_nn",
        "status": "PASS",
        "og_duration_ms": 803.93,
        "rs_duration_ms": 404.177,
        "max_abs_diff": 0.0,
        "og_cold_ms": 803.93,
        "rs_cold_ms": 404.177,
        "og_warm_median_ms": 278.163,
        "rs_warm_median_ms": 292.271
      },
      {
        "name": "multi_head_self_attention",
        "category": "linalg_nn",
        "status": "PASS",
        "og_duration_ms": 193.943,
        "rs_duration_ms": 51.521,
        "max_abs_diff": 0.0,
        "og_cold_ms": 193.943,
        "rs_cold_ms": 51.521,
        "og_warm_median_ms": 67.152,
        "rs_warm_median_ms": 19.12
      },
      {
        "name": "activations_relu_gelu_silu_logsoftmax",
        "category": "linalg_nn",
        "status": "PASS",
        "og_duration_ms": 131.429,
        "rs_duration_ms": 48.356,
        "max_abs_diff": 2.098e-05,
        "og_cold_ms": 131.429,
        "rs_cold_ms": 48.356,
        "og_warm_median_ms": 72.22,
        "rs_warm_median_ms": 24.029
      },
      {
        "name": "layernorm_and_linalg_norm",
        "category": "linalg_nn",
        "status": "PASS",
        "og_duration_ms": 79.246,
        "rs_duration_ms": 31.76,
        "max_abs_diff": 9.5e-07,
        "og_cold_ms": 79.246,
        "rs_cold_ms": 31.76,
        "og_warm_median_ms": 72.202,
        "rs_warm_median_ms": 22.815
      },
      {
        "name": "conv2d_same_and_strided_valid",
        "category": "linalg_nn",
        "status": "PASS",
        "og_duration_ms": 569.001,
        "rs_duration_ms": 120.442,
        "max_abs_diff": 0.0,
        "og_cold_ms": 569.001,
        "rs_cold_ms": 120.442,
        "og_warm_median_ms": 126.701,
        "rs_warm_median_ms": 24.001
      },
      {
        "name": "autodiff_grad_grad_and_vmap_grad",
        "category": "autodiff_control",
        "status": "PASS",
        "og_duration_ms": 195.219,
        "rs_duration_ms": 68.269,
        "max_abs_diff": 0.00010354,
        "og_cold_ms": 195.219,
        "rs_cold_ms": 68.269,
        "og_warm_median_ms": 97.652,
        "rs_warm_median_ms": 31.228
      },
      {
        "name": "mlp_train_5steps_stacked_losses",
        "category": "autodiff_control",
        "status": "PASS",
        "og_duration_ms": 358.619,
        "rs_duration_ms": 119.129,
        "max_abs_diff": 6e-08,
        "og_cold_ms": 358.619,
        "rs_cold_ms": 119.129,
        "og_warm_median_ms": 198.545,
        "rs_warm_median_ms": 66.21
      },
      {
        "name": "control_cond_and_switch",
        "category": "autodiff_control",
        "status": "PASS",
        "og_duration_ms": 212.234,
        "rs_duration_ms": 45.971,
        "max_abs_diff": 0.0,
        "og_cold_ms": 212.234,
        "rs_cold_ms": 45.971,
        "og_warm_median_ms": 125.748,
        "rs_warm_median_ms": 27.4
      },
      {
        "name": "control_fori_scan_while",
        "category": "autodiff_control",
        "status": "PASS",
        "og_duration_ms": 552.872,
        "rs_duration_ms": 196.926,
        "max_abs_diff": 0.0,
        "og_cold_ms": 552.872,
        "rs_cold_ms": 196.926,
        "og_warm_median_ms": 208.653,
        "rs_warm_median_ms": 53.944
      },
      {
        "name": "pmap_psum_and_pmean",
        "category": "multi_chip_pmap",
        "status": "PASS",
        "og_duration_ms": 190.048,
        "rs_duration_ms": 35.19,
        "max_abs_diff": 0.0,
        "og_cold_ms": 190.048,
        "rs_cold_ms": 35.19,
        "og_warm_median_ms": 94.456,
        "rs_warm_median_ms": 14.331
      },
      {
        "name": "pmap_pmax_and_pmin",
        "category": "multi_chip_pmap",
        "status": "PASS",
        "og_duration_ms": 232.29,
        "rs_duration_ms": 34.415,
        "max_abs_diff": 0.0,
        "og_cold_ms": 232.29,
        "rs_cold_ms": 34.415,
        "og_warm_median_ms": 175.715,
        "rs_warm_median_ms": 24.666
      },
      {
        "name": "pmap_all_gather_and_psum_scatter",
        "category": "multi_chip_pmap",
        "status": "PASS",
        "og_duration_ms": 296.489,
        "rs_duration_ms": 52.48,
        "max_abs_diff": 0.0,
        "og_cold_ms": 296.489,
        "rs_cold_ms": 52.48,
        "og_warm_median_ms": 154.828,
        "rs_warm_median_ms": 24.956
      },
      {
        "name": "pmap_ppermute_and_all_to_all",
        "category": "multi_chip_pmap",
        "status": "PASS",
        "og_duration_ms": 219.482,
        "rs_duration_ms": 41.471,
        "max_abs_diff": 0.0,
        "og_cold_ms": 219.482,
        "rs_cold_ms": 41.471,
        "og_warm_median_ms": 129.142,
        "rs_warm_median_ms": 22.957
      },
      {
        "name": "named_sharding_dp_matmul_and_replicated_weight",
        "category": "named_sharding",
        "status": "PASS",
        "og_duration_ms": 368.892,
        "rs_duration_ms": 79.404,
        "max_abs_diff": 0.0,
        "og_cold_ms": 368.892,
        "rs_cold_ms": 79.404,
        "og_warm_median_ms": 62.257,
        "rs_warm_median_ms": 13.418
      },
      {
        "name": "named_sharding_tp_2x2_mesh",
        "category": "named_sharding",
        "status": "PASS",
        "og_duration_ms": 168.001,
        "rs_duration_ms": 34.924,
        "max_abs_diff": 0.0,
        "og_cold_ms": 168.001,
        "rs_cold_ms": 34.924,
        "og_warm_median_ms": 63.145,
        "rs_warm_median_ms": 12.836
      },
      {
        "name": "named_sharding_dp_value_and_grad",
        "category": "named_sharding",
        "status": "PASS",
        "og_duration_ms": 289.969,
        "rs_duration_ms": 63.059,
        "max_abs_diff": 0.00027251,
        "og_cold_ms": 289.969,
        "rs_cold_ms": 63.059,
        "og_warm_median_ms": 102.889,
        "rs_warm_median_ms": 20.338
      },
      {
        "name": "abs_neg_square_reciprocal",
        "category": "arithmetic",
        "status": "PASS",
        "og_duration_ms": 52.787,
        "rs_duration_ms": 15.785,
        "max_abs_diff": 0.0,
        "og_cold_ms": 52.787,
        "rs_cold_ms": 15.785,
        "og_warm_median_ms": 50.231,
        "rs_warm_median_ms": 12.46
      },
      {
        "name": "tan_and_deg2rad_rad2deg",
        "category": "math",
        "status": "PASS",
        "og_duration_ms": 50.806,
        "rs_duration_ms": 13.619,
        "max_abs_diff": 3e-08,
        "og_cold_ms": 50.806,
        "rs_cold_ms": 13.619,
        "og_warm_median_ms": 49.341,
        "rs_warm_median_ms": 12.203
      },
      {
        "name": "exp2_and_log2_log10",
        "category": "math",
        "status": "PASS",
        "og_duration_ms": 54.21,
        "rs_duration_ms": 15.363,
        "max_abs_diff": 2.26e-06,
        "og_cold_ms": 54.21,
        "rs_cold_ms": 15.363,
        "og_warm_median_ms": 51.602,
        "rs_warm_median_ms": 13.069
      },
      {
        "name": "sigmoid_softplus_leaky_relu",
        "category": "linalg_nn",
        "status": "PASS",
        "og_duration_ms": 64.921,
        "rs_duration_ms": 23.626,
        "max_abs_diff": 1.74e-05,
        "og_cold_ms": 64.921,
        "rs_cold_ms": 23.626,
        "og_warm_median_ms": 63.221,
        "rs_warm_median_ms": 20.988
      },
      {
        "name": "elu_celu_hard_swish",
        "category": "linalg_nn",
        "status": "PASS",
        "og_duration_ms": 73.352,
        "rs_duration_ms": 33.178,
        "max_abs_diff": 1.97e-06,
        "og_cold_ms": 73.352,
        "rs_cold_ms": 33.178,
        "og_warm_median_ms": 66.317,
        "rs_warm_median_ms": 23.232
      },
      {
        "name": "outer_product_and_trace_diag",
        "category": "linalg_nn",
        "status": "PASS",
        "og_duration_ms": 92.58,
        "rs_duration_ms": 36.802,
        "max_abs_diff": 0.0,
        "og_cold_ms": 92.58,
        "rs_cold_ms": 36.802,
        "og_warm_median_ms": 82.051,
        "rs_warm_median_ms": 23.732
      },
      {
        "name": "eye_and_diag_construct",
        "category": "pad_reverse_iota",
        "status": "PASS",
        "og_duration_ms": 65.934,
        "rs_duration_ms": 21.398,
        "max_abs_diff": 0.0,
        "og_cold_ms": 65.934,
        "rs_cold_ms": 21.398,
        "og_warm_median_ms": 57.148,
        "rs_warm_median_ms": 17.833
      },
      {
        "name": "repeat_and_tile_2d",
        "category": "variadic_ops",
        "status": "PASS",
        "og_duration_ms": 94.182,
        "rs_duration_ms": 21.732,
        "max_abs_diff": 0.0,
        "og_cold_ms": 94.182,
        "rs_cold_ms": 21.732,
        "og_warm_median_ms": 52.286,
        "rs_warm_median_ms": 12.212
      },
      {
        "name": "squeeze_expand_dims_swapaxes",
        "category": "variadic_ops",
        "status": "PASS",
        "og_duration_ms": 90.475,
        "rs_duration_ms": 20.67,
        "max_abs_diff": 0.0,
        "og_cold_ms": 90.475,
        "rs_cold_ms": 20.67,
        "og_warm_median_ms": 47.668,
        "rs_warm_median_ms": 11.25
      },
      {
        "name": "meshgrid_and_hypot",
        "category": "math",
        "status": "PASS",
        "og_duration_ms": 87.442,
        "rs_duration_ms": 32.184,
        "max_abs_diff": 1.91e-06,
        "og_cold_ms": 87.442,
        "rs_cold_ms": 32.184,
        "og_warm_median_ms": 74.601,
        "rs_warm_median_ms": 20.473
      },
      {
        "name": "diff_1st_and_2nd_order",
        "category": "arithmetic",
        "status": "PASS",
        "og_duration_ms": 104.532,
        "rs_duration_ms": 28.064,
        "max_abs_diff": 0.0,
        "og_cold_ms": 104.532,
        "rs_cold_ms": 28.064,
        "og_warm_median_ms": 58.3,
        "rs_warm_median_ms": 15.26
      },
      {
        "name": "var_and_std_axis0",
        "category": "reductions",
        "status": "PASS",
        "og_duration_ms": 75.433,
        "rs_duration_ms": 25.189,
        "max_abs_diff": 0.0,
        "og_cold_ms": 75.433,
        "rs_cold_ms": 25.189,
        "og_warm_median_ms": 69.582,
        "rs_warm_median_ms": 19.197
      },
      {
        "name": "logsumexp_axis1",
        "category": "reductions",
        "status": "PASS",
        "og_duration_ms": 72.844,
        "rs_duration_ms": 24.778,
        "max_abs_diff": 5.174e-05,
        "og_cold_ms": 72.844,
        "rs_cold_ms": 24.778,
        "og_warm_median_ms": 65.577,
        "rs_warm_median_ms": 18.197
      },
      {
        "name": "bitwise_and_or_xor_not_i32",
        "category": "prng_bitwise",
        "status": "PASS",
        "og_duration_ms": 54.508,
        "rs_duration_ms": 18.157,
        "max_abs_diff": 0.0,
        "og_cold_ms": 54.508,
        "rs_cold_ms": 18.157,
        "og_warm_median_ms": 52.053,
        "rs_warm_median_ms": 12.546
      },
      {
        "name": "population_count_and_clz_i32",
        "category": "prng_bitwise",
        "status": "PASS",
        "og_duration_ms": 91.198,
        "rs_duration_ms": 19.995,
        "max_abs_diff": 0.0,
        "og_cold_ms": 91.198,
        "rs_cold_ms": 19.995,
        "og_warm_median_ms": 47.729,
        "rs_warm_median_ms": 10.742
      },
      {
        "name": "conv1d_dilated_causal",
        "category": "linalg_nn",
        "status": "PASS",
        "og_duration_ms": 272.58,
        "rs_duration_ms": 60.271,
        "max_abs_diff": 0.0,
        "og_cold_ms": 272.58,
        "rs_cold_ms": 60.271,
        "og_warm_median_ms": 54.274,
        "rs_warm_median_ms": 12.815
      },
      {
        "name": "depthwise_grouped_conv2d",
        "category": "linalg_nn",
        "status": "PASS",
        "og_duration_ms": 235.755,
        "rs_duration_ms": 54.373,
        "max_abs_diff": 3.81e-06,
        "og_cold_ms": 235.755,
        "rs_cold_ms": 54.373,
        "og_warm_median_ms": 56.938,
        "rs_warm_median_ms": 13.048
      },
      {
        "name": "jvp_and_linearize",
        "category": "autodiff_control",
        "status": "PASS",
        "og_duration_ms": 54.254,
        "rs_duration_ms": 15.348,
        "max_abs_diff": 6e-08,
        "og_cold_ms": 54.254,
        "rs_cold_ms": 15.348,
        "og_warm_median_ms": 54.709,
        "rs_warm_median_ms": 13.271
      },
      {
        "name": "jacobian_forward_and_reverse",
        "category": "autodiff_control",
        "status": "PASS",
        "og_duration_ms": 119.492,
        "rs_duration_ms": 51.48,
        "max_abs_diff": 1.2e-07,
        "og_cold_ms": 119.492,
        "rs_cold_ms": 51.48,
        "og_warm_median_ms": 111.457,
        "rs_warm_median_ms": 42.31
      },
      {
        "name": "cosine_similarity_matrix",
        "category": "linalg_nn",
        "status": "PASS",
        "og_duration_ms": 151.639,
        "rs_duration_ms": 41.087,
        "max_abs_diff": 2.4e-07,
        "og_cold_ms": 151.639,
        "rs_cold_ms": 41.087,
        "og_warm_median_ms": 61.302,
        "rs_warm_median_ms": 16.296
      },
      {
        "name": "rms_norm_residual_block",
        "category": "linalg_nn",
        "status": "PASS",
        "og_duration_ms": 219.787,
        "rs_duration_ms": 60.846,
        "max_abs_diff": 4.8e-07,
        "og_cold_ms": 219.787,
        "rs_cold_ms": 60.846,
        "og_warm_median_ms": 61.908,
        "rs_warm_median_ms": 15.571
      },
      {
        "name": "swiglu_ffn_block",
        "category": "linalg_nn",
        "status": "PASS",
        "og_duration_ms": 70.66,
        "rs_duration_ms": 23.326,
        "max_abs_diff": 0.0,
        "og_cold_ms": 70.66,
        "rs_cold_ms": 23.326,
        "og_warm_median_ms": 70.915,
        "rs_warm_median_ms": 20.715
      },
      {
        "name": "rope_rotary_embedding_2d",
        "category": "linalg_nn",
        "status": "PASS",
        "og_duration_ms": 240.108,
        "rs_duration_ms": 57.769,
        "max_abs_diff": 4.8e-07,
        "og_cold_ms": 240.108,
        "rs_cold_ms": 57.769,
        "og_warm_median_ms": 64.664,
        "rs_warm_median_ms": 17.623
      },
      {
        "name": "causal_masked_attention_scores",
        "category": "compare_ods",
        "status": "PASS",
        "og_duration_ms": 199.494,
        "rs_duration_ms": 55.647,
        "max_abs_diff": 6.6e-07,
        "og_cold_ms": 199.494,
        "rs_cold_ms": 55.647,
        "og_warm_median_ms": 66.972,
        "rs_warm_median_ms": 18.846
      },
      {
        "name": "cross_entropy_loss_and_grad",
        "category": "autodiff_control",
        "status": "PASS",
        "og_duration_ms": 108.03,
        "rs_duration_ms": 50.767,
        "max_abs_diff": 2.1e-07,
        "og_cold_ms": 108.03,
        "rs_cold_ms": 50.767,
        "og_warm_median_ms": 81.762,
        "rs_warm_median_ms": 26.488
      },
      {
        "name": "adam_single_step_update",
        "category": "autodiff_control",
        "status": "PASS",
        "og_duration_ms": 65.002,
        "rs_duration_ms": 20.168,
        "max_abs_diff": 0.0,
        "og_cold_ms": 65.002,
        "rs_cold_ms": 20.168,
        "og_warm_median_ms": 65.838,
        "rs_warm_median_ms": 19.464
      },
      {
        "name": "select_n_three_way",
        "category": "autodiff_control",
        "status": "PASS",
        "og_duration_ms": 53.075,
        "rs_duration_ms": 14.549,
        "max_abs_diff": 0.0,
        "og_cold_ms": 53.075,
        "rs_cold_ms": 14.549,
        "og_warm_median_ms": 49.861,
        "rs_warm_median_ms": 13.634
      },
      {
        "name": "clamp_and_integer_pow",
        "category": "arithmetic",
        "status": "PASS",
        "og_duration_ms": 46.344,
        "rs_duration_ms": 12.876,
        "max_abs_diff": 0.0,
        "og_cold_ms": 46.344,
        "rs_cold_ms": 12.876,
        "og_warm_median_ms": 48.352,
        "rs_warm_median_ms": 11.791
      },
      {
        "name": "batch_matmul_transpose_lhs_rhs",
        "category": "linalg_nn",
        "status": "PASS",
        "og_duration_ms": 291.786,
        "rs_duration_ms": 71.899,
        "max_abs_diff": 0.0,
        "og_cold_ms": 291.786,
        "rs_cold_ms": 71.899,
        "og_warm_median_ms": 53.006,
        "rs_warm_median_ms": 13.489
      },
      {
        "name": "cumsum_axis0_2d",
        "category": "reduce_window",
        "status": "PASS",
        "og_duration_ms": 99.102,
        "rs_duration_ms": 26.923,
        "max_abs_diff": 0.0,
        "og_cold_ms": 99.102,
        "rs_cold_ms": 26.923,
        "og_warm_median_ms": 54.742,
        "rs_warm_median_ms": 15.89
      },
      {
        "name": "take_along_axis_2d",
        "category": "scatter_gather",
        "status": "PASS",
        "og_duration_ms": 122.747,
        "rs_duration_ms": 32.252,
        "max_abs_diff": 0.0,
        "og_cold_ms": 122.747,
        "rs_cold_ms": 32.252,
        "og_warm_median_ms": 79.17,
        "rs_warm_median_ms": 19.49
      },
      {
        "name": "bf16_device_put_matmul_256",
        "category": "linalg_nn",
        "status": "PASS",
        "og_duration_ms": 184.352,
        "rs_duration_ms": 51.273,
        "max_abs_diff": 0.0,
        "og_cold_ms": 184.352,
        "rs_cold_ms": 51.273,
        "og_warm_median_ms": 51.401,
        "rs_warm_median_ms": 21.306
      },
      {
        "name": "f32_device_put_matmul_256",
        "category": "linalg_nn",
        "status": "PASS",
        "og_duration_ms": 95.473,
        "rs_duration_ms": 25.399,
        "max_abs_diff": 0.0,
        "og_cold_ms": 95.473,
        "rs_cold_ms": 25.399,
        "og_warm_median_ms": 50.697,
        "rs_warm_median_ms": 14.647
      }
    ],
    "warm_gemm": [
      {
        "dtype": "f32",
        "shape": "256x256",
        "best_ms": 3.212,
        "median_ms": 3.248,
        "budget_ms": 5.0,
        "gflops": 10.45
      },
      {
        "dtype": "f32",
        "shape": "1024x1024",
        "best_ms": 34.117,
        "median_ms": 34.235,
        "budget_ms": 60.0,
        "gflops": 62.94
      },
      {
        "dtype": "bf16",
        "shape": "256x256",
        "best_ms": 3.054,
        "median_ms": 3.109,
        "budget_ms": 5.0,
        "gflops": 10.99
      },
      {
        "dtype": "bf16",
        "shape": "1024x1024",
        "best_ms": 28.366,
        "median_ms": 28.546,
        "budget_ms": 60.0,
        "gflops": 75.71
      }
    ]
  },
  "local_microbenchmarks": {
    "host_platform": "Darwin arm64",
    "python_version": "3.9.13",
    "recorded_at_utc": "2026-12-07T17:31:54Z",
    "iterations": 5,
    "rows": [
      {
        "name": "elem_fma_4096_f32",
        "dtype": "f32",
        "shape_desc": "4096 (1D)",
        "flops": 8192,
        "compile_ms": 1.141,
        "warm_min_ms": 0.01,
        "warm_median_ms": 0.011,
        "gflops": 0.74
      },
      {
        "name": "reduce_sum_1024x1024_f32",
        "dtype": "f32",
        "shape_desc": "1024x1024 -> 1024",
        "flops": 1048576,
        "compile_ms": 0.543,
        "warm_min_ms": 0.362,
        "warm_median_ms": 0.413,
        "gflops": 2.54
      },
      {
        "name": "matmul_64x64_f32",
        "dtype": "f32",
        "shape_desc": "64x64 x 64x64",
        "flops": 524288,
        "compile_ms": 0.321,
        "warm_min_ms": 0.053,
        "warm_median_ms": 0.123,
        "gflops": 4.26
      },
      {
        "name": "matmul_256x256_f32",
        "dtype": "f32",
        "shape_desc": "256x256 x 256x256",
        "flops": 33554432,
        "compile_ms": 0.275,
        "warm_min_ms": 0.264,
        "warm_median_ms": 0.363,
        "gflops": 92.44
      },
      {
        "name": "matmul_256x256_bf16",
        "dtype": "bf16",
        "shape_desc": "256x256 x 256x256",
        "flops": 33554432,
        "compile_ms": 0.287,
        "warm_min_ms": 0.349,
        "warm_median_ms": 0.383,
        "gflops": 87.61
      },
      {
        "name": "matmul_512x512_f32",
        "dtype": "f32",
        "shape_desc": "512x512 x 512x512",
        "flops": 268435456,
        "compile_ms": 0.362,
        "warm_min_ms": 1.185,
        "warm_median_ms": 1.264,
        "gflops": 212.37
      },
      {
        "name": "matmul_1024x1024_f32",
        "dtype": "f32",
        "shape_desc": "1024x1024 x 1024x1024",
        "flops": 2147483648,
        "compile_ms": 0.339,
        "warm_min_ms": 6.844,
        "warm_median_ms": 6.986,
        "gflops": 307.4
      },
      {
        "name": "matmul_1024x1024_bf16",
        "dtype": "bf16",
        "shape_desc": "1024x1024 x 1024x1024",
        "flops": 2147483648,
        "compile_ms": 0.335,
        "warm_min_ms": 7.361,
        "warm_median_ms": 7.831,
        "gflops": 274.23
      }
    ]
  }
}
```

</details>

<!-- END EMBEDDED BENCHMARK JSON -->

---

## 7. Changelog

### `v0.0.53.1` — Closing the `88 / 100` -> `100 / 100` Cloud TPU Performance & Parity Gap

Summary of compiler, runtime, SIMD, and numerical precision changes that moved `libtpu-rs` from the initial `88 / 100` cold Cloud TPU `v4-8` baseline (`2.22x` geomean speedup, `13,109.3 ms` total wall time) to **`100 / 100` cold wins (`3.60x` geomean speedup, `4,091.8 ms` total wall time on `v4-8`; `100 / 100` cold & warm wins at `3.21x` / `3.39x` geomean on `v5litepod-4`) and `100 / 100` (`100.0%`) numerical parity**:

1. **Threefry `2x32` PRNG & Lane-Vectorized Bitwise Subgraph Fusion (`prng_bitwise`: `0.08x`–`0.29x` -> `2.40x`–`3.51x`)**:
   - Added `PrngBitwiseFusionPass` ([`prng_fusion.rs`](crates/libtpu-core/src/compiler/middle_end/prng_fusion.rs)) recognizing rolled `While` and unrolled 20-round Skein/Threefry `2x32` graphs (`0x1BD1_1BDA` parity schedule + canonical rotations) together with `key`/`split`, `uniform`, `normal` (`erf_inv`), and `randint` rejection/modulo epilogues, plus `[u32; 8]` lane-vectorized zero-allocation evaluators in [`eval.rs`](crates/libtpu-core/src/hal/eval.rs) (`prng_randint_i32`: `3,811.7 ms` -> `120.9 ms` [`31.5x` faster]; `prng_normal_f32`: `1,505.3 ms` -> `65.5 ms` [`23.0x` faster]; `prng_uniform_f32`: `955.5 ms` -> `62.9 ms` [`15.2x` faster]; `prng_key_and_split`: `816.6 ms` -> `67.1 ms` [`12.2x` faster]).
2. **Direct EUP `CHLO` Rational Evaluators, Whole-DAG & Dot-Epilogue Fusion, and Basis Folding (`0.49x`–`0.98x` -> `2.13x`–`5.37x`)**:
   - Lowered `chlo.erf`, `erfc`, `erf_inv`, `sinh`, `cosh`, `asinh`, `acosh`, and `atanh` directly to hardware `ExtendedUnarySlot` opcodes backed by IEEE-754 minimax rational polynomials (`erf_erfc`: `143.7 ms` -> `13.4 ms` [`10.7x` faster, `Max |Δ| = 2.70e-07`]).
   - Added transitive multi-hop `FusedElementwiseDag` + `OutputDotEpilogue` L1 strip-mining ([`dag_fusion.rs`](crates/libtpu-core/src/compiler/middle_end/dag_fusion.rs)), dead-slot buffer reuse across unrolled training steps (`mlp_train_5steps_stacked_losses`: `694.3 ms` -> `119.1 ms` [`5.8x` faster]), and algebraic `eye(N)`/basis/trace/diag/outer-product folding (`jacobian_forward_and_reverse`: `185.2 ms` -> `51.5 ms` [`3.6x` faster]).
3. **Zero-Allocation Dispatch, Axis-Coalesced Strided Reductions & Packed SIMD GEMM (`0.99x` -> `1.99x` on `v4-8` / `3.39x` on `v5litepod-4`)**:
   - Added `DecodedImemProgramCache`, `TypedRegisterSlot` + thread-local `ExecutionScratchPool` (`elem_fma_4096_f32` warm median: `0.193 ms` -> `0.011 ms`), `SparseHbmStore` multi-page slab extents, and zero-allocation `StridedReductionPlan` (`reduce_sum_1024x1024_f32` warm median: `51.74 ms` -> `0.413 ms`).
   - Replaced per-call `thread::scope` unpacked GEMM in [`tiled_gemm.rs`](crates/libtpu-core/src/hal/emulator/tiled_gemm.rs) with a persistent `GemmWorkerPool`, streaming raw-byte micro-panel packers, implicit-`im2col` convolution lowering, and register-blocked `NEON`/`AVX2`/`AVX-512` FMA micro-kernels (`1024x1024` host GEMM throughput: `62.9–83.9 GFLOP/s` -> `274.2–307.4 GFLOP/s`; `matmul_1024x1024_bf16_throughput` cold: `808.6 ms` -> `404.2 ms` on `v4-8` and `276.6 ms` on `v5litepod-4`).
4. **Exact XLA-TPU `PrecisionConfig` MXU vs. VPU Rounding Parity (`100 / 100` Hardware Parity)**:
   - Parsed `PrecisionConfig` (`DefaultBf16`, `HighBf16ThreePass`, `HighestF32`, `ExactF64`) across StableHLO/MHLO/VHLO/HLO frontends and implemented IEEE-754 RNE `BF16` pre-rounding for MXU contractions, eliminating `3.40e-02`–`1.60e-01` drift down to **`0.00e+00`** across `matmul_3d_batched_einsum`, `named_sharding_dp_matmul_and_replicated_weight`, `matmul_2d_f32_and_bf16`, `batch_matmul_transpose_lhs_rhs`, `swiglu_ffn_block`, and `conv2d_same_and_strided_valid`.
   - Matched XLA-TPU's `F32` VPU lowering for `K <= 1` outer-product contractions (`cosine_similarity_matrix`: `Max |Δ| = 2.40e-07`) and `k_c_in == 1` depthwise convolutions (`depthwise_grouped_conv2d`: `Max |Δ| = 3.81e-06`), achieving `100 / 100` live parity on both `v4-8` and `v5litepod-4`.
5. **Dual Cold/Warm Differential Harness, Multi-Accelerator `diff-matrix` & Automated Budget Guards**:
   - Upgraded [`scripts/live_jax_differential.py`](scripts/live_jax_differential.py), [`scripts/update_benchmarks.py`](scripts/update_benchmarks.py) (`--assert-budgets`), and [`scripts/experiment_runner.sh`](scripts/experiment_runner.sh) (`diff-matrix`, `--include-llm-scale`, `--warm-runs`) to record separate cold and warm steady-state medians and enforce static size, BAR VMA, AOT `v2`–`v7x` corpus, and latency budgets in pre-commit CI.
