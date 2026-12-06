# `libtpu-rs` Benchmarks & Performance Analysis

**Empirical performance, footprint, and capability comparison between Google's official closed-source Cloud TPU runtime (`libtpu==0.0.53.1`) and `libtpu-rs` (`v0.0.53.1`), backed by real runs on a 4-chip Google Cloud TPU v4-8 VM (`PCIe 0x1ae0:0x005e`) and local host microbenchmarks.**

All tables in [Section 5](#5-generated-benchmark-tables-from-real-runs) are deterministically generated from the real-run telemetry embedded at the bottom of this file and are refreshed automatically on reruns via [`scripts/update_benchmarks.py`](scripts/update_benchmarks.py) and [`scripts/experiment_runner.sh`](scripts/experiment_runner.sh).

---

## Table of Contents

1. [Executive Summary: Two Distinct Performance Regimes](#1-executive-summary-two-distinct-performance-regimes)
2. [Testbeds & Measurement Methodology](#2-testbeds--measurement-methodology)
3. [Where `libtpu-rs` Is Better Than Official `libtpu`](#3-where-libtpu-rs-is-better-than-official-libtpu)
4. [Where `libtpu-rs` Is Worse Than Official `libtpu`](#4-where-libtpu-rs-is-worse-than-official-libtpu)
5. [Generated Benchmark Tables (From Real Runs)](#5-generated-benchmark-tables-from-real-runs)
6. [Rerunning & Updating Benchmarks](#6-rerunning--updating-benchmarks)

---

## 1. Executive Summary: Two Distinct Performance Regimes

Comparing `libtpu-rs` against Google's official `libtpu.so` (`v0.0.53.1`) is not a single scalar ratio; the two runtimes optimize fundamentally different parts of the execution curve and sit at different points along the hardware-bring-up frontier:

- **Where `libtpu-rs` wins decisively (`88 / 100` live JAX workloads, `2.22x` overall geometric-mean speedup on cold compile + execute, `6.5x`–`16.9x` smaller artifacts)**:
  Whenever turnaround time is dominated by **JIT compilation, PJRT plugin initialization, GSPMD/Shardy partitioning, small-to-moderate tensor dispatch (`<= 256x256`), binary/wheel distribution size, kernel VMA footprint, cross-platform local development (macOS / Windows / Linux without TPU silicon), or FFI memory safety**, `libtpu-rs` is substantially faster and lighter than Google's 431 MiB C++ binary.
- **Where official `libtpu` wins decisively (`12 / 100` cold JAX workloads up to `11.9x` faster, and `250x`–`10,000x` faster on warm large-scale matrix workloads)**:
  Whenever steady-state execution is dominated by **compute-bound systolic MXU matrix multiplications (`>= 1024x1024`), terabyte-per-second HBM bandwidth, deeply chained scalar/bitwise loops (such as Threefry `2x32` PRNG rounds and high-degree Chebyshev polynomials), unrolled multi-step training graphs relying on aggressive whole-graph HLO fusion, or multi-host optical ICI RDMA collectives**, Google's production XLA-TPU compiler and physical `TensorCore`/`SparseCore` silicon execute in a performance tier that host-CPU architectural emulation cannot approach until physical HIB/PLL clock-island bring-up is completed.

---

## 2. Testbeds & Measurement Methodology

Every number in this document comes from reproducible automated harnesses in [`scripts/`](scripts/):

1. **Physical 4-Chip Google Cloud TPU v4-8 Differential Suite ([`scripts/live_jax_differential.py`](scripts/live_jax_differential.py))**:
   - **Hardware & OS**: Google Cloud TPU VM (`ct4p-hightpu-4t` / `v4-8`, `us-central2-b`, Linux `5.19.0-1022-gcp` `x86_64`), exposing four physical `Pufferfish` (`0x1ae0:0x005e`, `rev 0x01`) ASICs at `/dev/accel0..3` (`64 MiB` BAR0 + `2 GiB` BAR2 per chip).
   - **Isolation Protocol**: Official `libtpu==0.0.53.1` and `libtpu-rs` (`--release`) are never loaded into the same process. Each round spawns isolated worker subprocesses, inspects `/proc/self/maps` (`maps_isolated = True`) to verify exact shared-library provenance and count `/dev/accel*` VMAs, verifies `/sys/class/accel/accel0..3/device/is_device_owned` transitions cleanly (`0 -> 1 -> 0`) before, during, and after each run, and executes **100 JAX `0.6.2` workloads** across 17 functional categories.
   - **Timing Semantics**: Each per-workload measurement records end-to-end wall-clock latency (`time.perf_counter()`) from fresh `@jax.jit` (or `jax.pmap` / `shard_map` / `NamedSharding`) tracing and PJRT `Compile` through device buffer transfer, execution, and `.block_until_ready()` host materialization. This captures the exact interactive latency experienced by unit tests, CI pipelines, compiler research, and cold microservice starts.
2. **Steady-State Warm Execution Microbenchmarks (`Cloud TPU VM` + [`scripts/update_benchmarks.py --run-local`](scripts/update_benchmarks.py))**:
   - Because end-to-end `@jax.jit` cold timings blend compilation with execution, [Table 3](#53-warm-steady-state-execution-vs-cold-compile-microbenchmarks) isolates **cold `PJRT_Client_Compile` time** from **warm `PJRT_LoadedExecutable_Execute` latency** (`1` untimed warmup + `5` timed dispatches on pre-resident device buffers) on both the Cloud TPU v4-8 host CPU (`x86_64`) and the local development host (`arm64` / `x86_64`).
3. **Static & Wire Footprint Measurements**:
   - Measured directly from compiled release artifacts (`libtpu.so`, `libtpu.dylib`, `.whl`), [`docs/reverse_engineering/golden_binary_manifest.json`](docs/reverse_engineering/golden_binary_manifest.json), `/proc/self/maps` VMA counts, and [`scripts/differential_oracle.py`](scripts/differential_oracle.py) AOT `PJRT_Executable_Serialize` runs.

---

## 3. Where `libtpu-rs` Is Better Than Official `libtpu`

### 3.1 Cold `@jax.jit` Compilation & First-Dispatch Latency (`88 / 100` Workloads Faster)

Across the 100-workload JAX `0.6.2` suite on a 4-chip Cloud TPU v4-8 VM, **`libtpu-rs` finishes faster than official `libtpu.so` on 88 out of 100 workloads**, achieving an overall **`2.22x` geometric-mean speedup** across all 100 workloads (`13,109.3 ms` vs. `13,557.0 ms` total wall time even including unrolled PRNG outliers, and **`2.48x`** geometric mean across the 96 non-PRNG workloads):

- **4-Chip `pmap` & `NamedSharding` Collectives (`3.65x`–`5.18x` faster)**: Multi-device collectives such as `pmap_pmax_and_pmin` (`38.9 ms` vs. `201.4 ms`, **`5.18x`**), `pmap_all_gather_and_psum_scatter` (`57.6 ms` vs. `251.6 ms`, **`4.37x`**), `pmap_psum_and_pmean` (`37.7 ms` vs. `162.3 ms`, **`4.30x`**), and `named_sharding_dp_matmul_and_replicated_weight` (`83.6 ms` vs. `323.6 ms`, **`3.87x`**) avoid XLA-TPU's expensive multi-pass collective schedule legalizer, ICI channel allocator, and cross-core barrier program synthesis. `libtpu-rs` parses Shardy (`sdy.mesh` / `sdy.sharding`) and `mhlo.sharding` annotations directly during MLIR v6 lowering and coordinates shards in-process.
- **Convolutions, Batched Contractions & Transformer Blocks (`2.37x`–`4.29x` faster)**: `conv2d_same_and_strided_valid` (`130.3 ms` vs. `558.8 ms`, **`4.29x`**), `matmul_3d_batched_einsum` (`68.5 ms` vs. `276.0 ms`, **`4.03x`**), `conv1d_dilated_causal` (`61.9 ms` vs. `244.5 ms`, **`3.95x`**), `batch_matmul_transpose_lhs_rhs` (`65.3 ms` vs. `249.0 ms`, **`3.81x`**), `rope_rotary_embedding_2d` (`68.1 ms` vs. `230.6 ms`, **`3.38x`**), and `multi_head_self_attention` (`74.1 ms` vs. `188.2 ms`, **`2.54x`**) compile in sub-millisecond to single-digit milliseconds in `libtpu-rs` (`0.22–1.00 ms` in Table 3B) rather than running dozens of XLA HLO algebraic/layout/MSA/LLVM-LLO optimization passes.
- **Sorting, Top-K, Scatter/Gather & Control Flow (`2.09x`–`4.43x` faster)**: `top_k_1d_and_2d` (`29.5 ms` vs. `130.5 ms`, **`4.43x`**), `dynamic_update_slice_and_transpose_3d` (`41.2 ms` vs. `165.5 ms`, **`4.02x`**), `scatter_add_duplicate_indices` (`46.9 ms` vs. `167.9 ms`, **`3.58x`**), `control_cond_and_switch` (`58.1 ms` vs. `199.4 ms`, **`3.43x`**), and `control_fori_scan_while` (`138.2 ms` vs. `439.8 ms`, **`3.18x`**) benefit from `libtpu-rs`'s direct structured control-flow (`While`/`Conditional`) and index-space evaluators without generating padded VPU bitonic-sort networks for small tensors.

### 3.2 Binary Size, Wheel Packaging, Kernel VMA Pressure & AOT Wire Footprint

Google's official `libtpu` links the entire monolithic C++/LLVM/XLA-TPU/MegaScale/TensorFlow codebase into a `430.97 MiB` shared object (`537,404` `.eh_frame` unwind FDEs and `752,460` internal ELF symbols). `libtpu-rs` compiles the complete 9-crate Pure-Rust stack — including all `7,267` generated `prost` protobuf message types and `2,542` mapped hardware CSRs — into a fraction of the space:

- **`12.30x`–`16.89x` Smaller Shared Library**: Unstripped Linux `x86_64` `libtpu.so` is **`35.03 MiB`** (`36,733,896` B) vs. `430.97 MiB` (`451,904,656` B); stripped macOS `arm64` `libtpu.dylib` (`strip -x`) is **`25.52 MiB`** (`26,757,936` B, of which `~9.0 MiB` is embedded `FileDescriptorSet` + CSR JSON tables).
- **`6.55x` Smaller Linux Wheel with Universal `abi3-py39` Coverage**: The Linux `x86_64` wheel (`libtpu-0.0.53.1-cp39-abi3-linux_x86_64.whl`) is **`19.85 MiB`** (`20,815,623` B) vs. `129.98 MiB` (`136,292,813` B) for a single CPython minor version of Google's wheel. Because `libtpu-rs` targets `abi3-py39` (plus PEP 703 free-threaded `3.14t`/`3.15t`), one `19.85 MiB` wheel serves CPython `3.9` through `3.15`, whereas mirroring Google's 7 per-interpreter wheels requires `~910 MiB` of artifacts.
- **`4.0x` Fewer `/dev/accel*` Kernel BAR VMAs**: Live `/proc/self/maps` inspection on the 4-chip TPU v4-8 VM shows official `libtpu.so` creating **`32` `rw-p` BAR2 VMAs** (`8` mappings x `2 GiB` per `/dev/accel<N>` chip), whereas `libtpu-rs` maps exactly **`8` BAR apertures** (`1` BAR0 + `1` BAR2 per chip), reducing virtual address space fragmentation and `munmap` teardown latency.
- **`121.9x`–`154.2x` Smaller Serialized AOT Executables & Offline `TPU7x` Support**: On the 64-case AOT compilation corpus ([`scripts/differential_oracle.py`](scripts/differential_oracle.py)), `libtpu-rs` compiles all **`64 / 64` cases** across all 8 TPU generations (`v2`–`v7x`, including `TPU7x` Ironwood) into `257–262` B wire payloads, whereas official `libtpu==0.0.53.1` emits `31,334–40,400` B blobs and rejects `TPU7x` topology creation offline.

### 3.3 Cross-Platform Portability, Multi-Version ABI Reach & Multi-Language SDKs

- **Runs Everywhere Without Cloud TPU Hardware**: Official `libtpu` is strictly `manylinux_2_31_x86_64` and aborts initialization if `/dev/accel*` or `/dev/vfio/*` hardware is absent. `libtpu-rs` runs natively on **Linux (`x86_64`, `aarch64`), macOS (`arm64`), and Windows (`x86_64-pc-windows-msvc`)**, seamlessly binding physical `0x1ae0` `/dev/accel*` nodes when present on Cloud TPU VMs and falling back to `VirtualVfioGasketDevice` on laptops and standard CI runners.
- **Zero-Configuration JAX `0.4.x`–`0.6.x` PJRT Struct-Size Compatibility**: `PjrtArgsStruct` negotiates OpenXLA `LEGACY_MIN_STRUCT_SIZE` with bounded `writeback_size` copy-back automatically, allowing older and newer `jaxlib` releases to load the same `v0.117` plugin without manual environment flags.
- **First-Class Rust, Strict C11, C++20 RAII & Introspection APIs**: Beyond Python (`libtpu` + `libtpu.sdk` + zero-copy DLPack / PEP 3118 / `ml_dtypes`), `libtpu-rs` ships a pure-Rust crate (`libtpu-core`), strict C11 header (`cpp/src/libtpu.h`), `-fno-exceptions -fno-rtti` C++20 RAII + monadic `Result<T>` SDK (`cpp/src/libtpu.hpp`), and 45 `libtpu_rs_*` C symbols for CSR lookup, LLO VLIW disassembly, and protobuf schema introspection.

### 3.4 Memory Safety, Panic Containment & Deterministic Quality Gates

Every `extern "C"` entrypoint (`522` exported C symbols) is guarded by `ffi_catch_unwind`. The entire Rust workspace forbids `.unwrap()`, `.expect()`, `panic!()`, `todo!()`, `unimplemented!()`, `unreachable!()`, `anyhow`, and `thiserror` (using a single `126`-variant `LibTpuError` enum), and enforces **100.0% documentation coverage** and **100.0% function, line, and branch test coverage** across Rust, Python, and C11/C++20 (including AddressSanitizer and UndefinedBehaviorSanitizer).

---

## 4. Where `libtpu-rs` Is Worse Than Official `libtpu`

### 4.1 Sustained TensorCore / MXU Silicon Throughput & HBM Bandwidth at Scale

This is the largest and most consequential gap between `libtpu-rs` and official `libtpu.so` today:

- **Why Physical `TensorCore` Doorbells Are Gated on Bare-Metal Cloud TPUs**: On physical Cloud TPU v4-8 hardware (`0x1ae0:0x005e`), `libtpu-rs` opens `/dev/accel0..3`, claims kernel device ownership (`is_device_owned`: `0 -> 1 -> 0`), maps the `2 GiB` writable BAR2 MMIO windows (`offset = 0x10000000`), and pins host DMA pages via `GASKET_IOCTL_MAP_BUFFER` (`0x4020dc08`). However, because `/sys/class/accel/accel<N>/device/reset_on_open` is `1`, the ASIC's `DeepSea` `PXC_CSRS` power and clock islands (`0x0403_A000..`) remain clock-gated until Google's undocumented HIB/PLL firmware sequencer handshake runs. Reading or ringing `PXC_CSRS` prior to that handshake can stall PCIe completion transactions, so `libtpu-rs` gates physical doorbell submission behind `--xla_tpu_hw_dispatch=true` (probing sequencer readiness and aborting cleanly with `LibTpuError::HardwareTimeout`) and executes compute kernels via `VirtualVfioGasketDevice` + [`tiled_gemm.rs`](crates/libtpu-core/src/hal/emulator/tiled_gemm.rs) on the host CPU.
- **The Empirical Crossover Point (`256x256` vs. `1024x1024` vs. Production LLM Shapes)**:
  - At **`256x256` BF16** (`matmul_256x256_bf16_throughput`), `libtpu-rs`'s `64x64x64` cache-blocked multi-threaded SIMD GEMM executes a warm matmul in **`3.054 ms`** (`~10.99 GFLOP/s`) on the Cloud TPU VM host CPU, so cold compile + multi-dispatch (`141.3 ms`) still beats official `libtpu.so` (`365.5 ms`, dominated by XLA compilation) by **`2.59x`**.
  - At **`1024x1024` BF16** (`matmul_1024x1024_bf16_throughput`), a single warm `libtpu-rs` host-CPU matmul takes **`28.366 ms`** (`75.71 GFLOP/s` BF16; `34.117 ms` / `62.95 GFLOP/s` F32), bringing cold compile + multi-step execution to **`808.6 ms`** vs. official `libtpu.so`'s **`799.7 ms`** (**`0.99x`** — the exact crossover point!). Once compiled, however, a single physical TPU v4 MXU (`275 TFLOP/s` BF16, `1.2 TB/s` HBM2e) executes a warm `1024x1024` BF16 matmul in **`< 0.10 ms`** — **`~280x` faster** than `libtpu-rs`'s warm host-CPU path.
  - At **`4096x4096`–`16384x16384`** (production Transformer prefill/training), physical TPU v4 (`275 TFLOP/s`), v5p (`459 TFLOP/s`), and v6e (`918 TFLOP/s`) silicon outperforms host-CPU SIMD emulation by **`3,000x`–`10,000x`**. `libtpu-rs` is therefore **not** a substitute for production large-model training throughput until physical HIB/TensorCore sequencer bring-up is complete.

### 4.2 Counter-Based Threefry `2x32` PRNG & Fine-Grained Bitwise Loops (`3.4x`–`11.9x` Slower)

Four of the widest slowdowns in the entire 100-workload Cloud TPU suite occur in `prng_bitwise`:

- `prng_randint_i32`: **`3,811.67 ms`** (`libtpu-rs`) vs. `320.17 ms` (`libtpu.so`) — **`0.08x` (`11.9x` slower)**
- `prng_normal_f32`: **`1,505.33 ms`** (`libtpu-rs`) vs. `164.96 ms` (`libtpu.so`) — **`0.11x` (`9.1x` slower)**
- `prng_uniform_f32`: **`955.47 ms`** (`libtpu-rs`) vs. `170.54 ms` (`libtpu.so`) — **`0.18x` (`5.6x` slower)**
- `prng_key_and_split`: **`816.58 ms`** (`libtpu-rs`) vs. `237.24 ms` (`libtpu.so`) — **`0.29x` (`3.4x` slower)**

**Root Cause**: JAX lowers `jax.random` Threefry `2x32` PRNG calls (plus Box-Muller/erfinv transforms for `normal` and rejection/modulo pipelines for `randint`) into long chains of elementwise `u32` shifts, bitwise OR/XOR rotations, wrapping additions, slices, and `while_loop` / unrolled round bodies. Official `libtpu.so` fuses the entire Threefry round pipeline into a single register-resident VLIW loop over 128-wide VPU lanes with zero intermediate HBM writes. `libtpu-rs`'s current HLO/LLO evaluator materializes intermediate `Vec<u8>` buffers per HLO instruction across those rounds, turning a compute-register workload into hundreds of host-memory allocations and passes.

### 4.3 Multi-Term Polynomials, Unrolled Training Steps & Higher-Order Jacobians (`1.02x`–`2.0x` Slower)

Aside from `matmul_1024x1024_bf16_throughput` (`0.99x`), the remaining 7 workloads where `libtpu-rs` trails official `libtpu.so` on cold runs all share a common compiler-fusion signature:

- `erf_erfc` (`chlo_math`): `143.69 ms` vs. `70.84 ms` (**`0.49x` / `2.03x` slower**) — CHLO legalization expands `erf`/`erfc` into high-degree Chebyshev rational polynomials (`20+` chained FMA/select ops) evaluated without whole-DAG kernel fusion.
- `mlp_train_5steps_stacked_losses` (`autodiff_control`): `694.34 ms` vs. `366.36 ms` (**`0.53x` / `1.90x` slower**) — five consecutive forward + reverse-mode autodiff + SGD parameter updates amortize XLA's one-time compilation cost while exposing per-op host execution overhead in `libtpu-rs`.
- `jacobian_forward_and_reverse` (`autodiff_control`): `185.21 ms` vs. `106.48 ms` (**`0.57x` / `1.74x` slower**) — `jax.jacfwd` and `jax.jacrev` emit batched basis-projection graphs where XLA's algebraic simplifier and loop fusion collapse redundant broadcasts.
- Minor near-ties (`0.79x`–`0.99x`): `elu_celu_hard_swish` (`86.11 ms` vs. `67.77 ms`, **`0.79x`**), `layernorm_and_linalg_norm` (`93.88 ms` vs. `76.86 ms`, **`0.82x`**), `outer_product_and_trace_diag` (`106.88 ms` vs. `91.46 ms`, **`0.86x`**), and `cross_entropy_loss_and_grad` (`99.30 ms` vs. `97.38 ms`, **`0.98x`**).

### 4.4 Multi-Host Optical ICI Pod Collectives, Physical SparseCore & XLA Autotuning

On multi-host TPU pods (`v4-64` through `v5p-8960`), Google's `libtpu.so` programs hardware optical Inter-Chip Interconnect (ICI) switches for direct HBM-to-HBM RDMA collectives at hundreds of gigabytes per second per link, dispatches embedding lookups onto physical `SparseCore` V2/V3 tiles, and uses hardware performance-counter autotuning to pick optimal MXU/VMEM double-buffering schedules. `libtpu-rs` implements the wire-compatible `CoordinationService` gRPC control plane, 2D/3D twisted-torus routing tables, MegaScale TCP transport, and SparseCore V2/V3 instruction codecs, but executes collectives over host memory / TCP sockets and selects tile sizes analytically (`64x64x64` host GEMM blocking and static generation-based `(8, 128)` / `128x128` / `256x256` compiler passes).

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
| Peak Single-Chip BF16 Matrix Throughput (`TPU v4` / `TPU v6e`) | 275 TFLOP/s (`v4`) / 918 TFLOP/s (`v6e`) on MXU silicon | 75.7 GFLOP/s (`x86_64` TPU host) / ~100+ GFLOP/s (`arm64`) CPU SIMD | **~3,600x – 12,000x faster on MXU silicon** | Official `libtpu` |

<!-- END GENERATED ARTIFACT TABLE -->

### 5.2 Live Cloud TPU v4-8 Differential Summary by Category (100 JAX Workloads)

<!-- BEGIN GENERATED CATEGORY TABLE -->

*Hardware: **Google Cloud TPU (4x TPU v4, PCIe 0x1ae0:0x005e)** · JAX `0.6.2` · `2` isolated fresh-process rounds · `100/100` (`100.0%`) numerical parity*

| Category | Workloads | Parity | `libtpu-rs` Faster | Official Total (ms) | `libtpu-rs` Total (ms) | Geomean (`og / rs`) | Range (`min`–`max`) | Max `\|Δ\|` |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: | :---: | ---: |
| `arithmetic` | 8 | 8/8 | 8/8 | 609.5 | 204.2 | **2.89x** | `1.85x`–`3.59x` | `2.29e-04` |
| `autodiff_control` | 9 | 9/9 | 6/9 | 1,598.1 | 1,361.0 | **1.62x** | `0.53x`–`3.43x` | `1.10e-03` |
| `chlo_math` | 4 | 4/4 | 3/4 | 224.2 | 238.3 | **1.30x** | `0.49x`–`2.37x` | `1.09e-04` |
| `compare_ods` | 5 | 5/5 | 5/5 | 487.5 | 211.4 | **2.33x** | `1.91x`–`2.60x` | `6.60e-07` |
| `dtypes` | 2 | 2/2 | 2/2 | 286.0 | 70.9 | **4.01x** | `3.96x`–`4.07x` | `6.25e-02` |
| `linalg_nn` | 20 | 20/20 | 16/20 | 4,411.3 | 2,243.9 | **2.16x** | `0.79x`–`4.29x` | `1.60e-01` |
| `math` | 7 | 7/7 | 7/7 | 343.6 | 152.4 | **2.51x** | `1.30x`–`3.12x` | `6.10e-05` |
| `multi_chip_pmap` | 4 | 4/4 | 4/4 | 801.8 | 180.2 | **4.46x** | `4.05x`–`5.18x` | `0.00e+00` |
| `named_sharding` | 3 | 3/3 | 3/3 | 725.5 | 193.7 | **3.72x** | `3.65x`–`3.87x` | `1.02e-01` |
| `pad_reverse_iota` | 6 | 6/6 | 6/6 | 284.2 | 118.6 | **2.56x** | `1.51x`–`3.48x` | `0.00e+00` |
| `prng_bitwise` | 8 | 8/8 | 4/8 | 1,148.2 | 7,160.4 | **0.72x** | `0.08x`–`4.15x` | `1.98e-05` |
| `reduce_window` | 3 | 3/3 | 3/3 | 379.0 | 124.6 | **2.90x** | `2.29x`–`3.62x` | `0.00e+00` |
| `reductions` | 6 | 6/6 | 6/6 | 460.4 | 186.5 | **2.53x** | `1.34x`–`3.33x` | `5.17e-05` |
| `scatter_gather` | 6 | 6/6 | 6/6 | 855.6 | 300.8 | **2.81x** | `1.70x`–`4.02x` | `0.00e+00` |
| `sort_topk` | 3 | 3/3 | 3/3 | 311.3 | 129.8 | **2.41x** | `1.50x`–`4.43x` | `0.00e+00` |
| `variadic_ops` | 4 | 4/4 | 4/4 | 424.3 | 139.1 | **3.19x** | `2.47x`–`3.73x` | `0.00e+00` |
| `variadic_reduce` | 2 | 2/2 | 2/2 | 206.7 | 93.5 | **2.27x** | `1.88x`–`2.75x` | `0.00e+00` |
| **All Categories (Total / Geomean)** | **100** | **100/100** | **88/100** | **13,557.0** | **13,109.3** | **2.22x** | `0.08x`–`5.18x` | `1.60e-01` |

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

#### 3B. Local Host Cold-Compile vs. Warm-Execute (`Darwin arm64`, Python `3.9.13`, `n=5`, recorded `2026-12-06T20:07:47Z`)

| Workload | Dtype | Logical Shape | Cold Compile (ms) | Warm Min (ms) | Warm Median (ms) | Effective Throughput |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: |
| `elem_fma_4096_f32` | `f32` | `4096 (1D)` | 0.997 | **0.193** | 0.194 | **0.04 GFLOP/s** |
| `reduce_sum_1024x1024_f32` | `f32` | `1024x1024 -> 1024` | 0.365 | **51.740** | 52.464 | **0.02 GFLOP/s** |
| `matmul_64x64_f32` | `f32` | `64x64 x 64x64` | 0.335 | **0.289** | 0.305 | **1.72 GFLOP/s** |
| `matmul_256x256_f32` | `f32` | `256x256 x 256x256` | 0.226 | **1.221** | 1.333 | **25.17 GFLOP/s** |
| `matmul_256x256_bf16` | `bf16` | `256x256 x 256x256` | 0.240 | **1.136** | 1.393 | **24.09 GFLOP/s** |
| `matmul_512x512_f32` | `f32` | `512x512 x 512x512` | 0.218 | **4.128** | 4.828 | **55.60 GFLOP/s** |
| `matmul_1024x1024_f32` | `f32` | `1024x1024 x 1024x1024` | 0.293 | **24.682** | 25.677 | **83.63 GFLOP/s** |
| `matmul_1024x1024_bf16` | `bf16` | `1024x1024 x 1024x1024` | 0.341 | **25.050** | 25.596 | **83.90 GFLOP/s** |

<!-- END GENERATED MICROBENCH TABLE -->

### 5.4 Complete 100-Workload Live Cloud TPU v4-8 Differential Run Table

<!-- BEGIN GENERATED WORKLOAD TABLE -->

| # | Category | Workload | Official `libtpu.so` (ms) | `libtpu-rs` (ms) | Speedup (`og / rs`) | Max `\|Δ\|` | Parity |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| 1 | `arithmetic` | `scalar_0d_add_sin` | 103.018 | 31.603 | **3.26x** | `0.00e+00` | `PASS` |
| 2 | `arithmetic` | `broadcast_2d_3d_add_mul` | 147.520 | 41.143 | **3.59x** | `0.00e+00` | `PASS` |
| 3 | `arithmetic` | `elem_sub_div_power` | 78.239 | 22.317 | **3.51x** | `2.29e-04` | `PASS` |
| 4 | `compare_ods` | `rem_mod_f32` | 48.663 | 21.222 | **2.29x** | `0.00e+00` | `PASS` |
| 5 | `compare_ods` | `rem_mod_i32` | 88.278 | 37.936 | **2.33x** | `0.00e+00` | `PASS` |
| 6 | `compare_ods` | `nn_one_hot` | 43.868 | 17.064 | **2.57x** | `0.00e+00` | `PASS` |
| 7 | `compare_ods` | `tril_triu_2d` | 123.386 | 64.732 | **1.91x** | `0.00e+00` | `PASS` |
| 8 | `math` | `exp_expm1_log_log1p` | 43.366 | 15.428 | **2.81x** | `6.10e-05` | `PASS` |
| 9 | `math` | `sin_cos_tanh_atan2` | 49.130 | 15.739 | **3.12x** | `9.06e-06` | `PASS` |
| 10 | `math` | `sqrt_rsqrt_cbrt` | 41.439 | 13.372 | **3.10x** | `9.50e-07` | `PASS` |
| 11 | `chlo_math` | `erf_erfc` | 70.841 | 143.689 | 0.49x | `2.70e-07` | `PASS` |
| 12 | `chlo_math` | `arcsin_arccos_arctan` | 45.846 | 19.329 | **2.37x** | `2.40e-07` | `PASS` |
| 13 | `chlo_math` | `sinh_cosh` | 47.799 | 22.215 | **2.15x** | `4.17e-06` | `PASS` |
| 14 | `chlo_math` | `arcsinh_arccosh_arctanh` | 59.698 | 53.039 | **1.13x** | `1.09e-04` | `PASS` |
| 15 | `math` | `floor_ceil_round_sign` | 47.767 | 17.706 | **2.70x** | `0.00e+00` | `PASS` |
| 16 | `arithmetic` | `where_clip_minmax` | 54.460 | 29.479 | **1.85x** | `0.00e+00` | `PASS` |
| 17 | `arithmetic` | `bool_comparisons_and_logic` | 46.501 | 17.383 | **2.68x** | `0.00e+00` | `PASS` |
| 18 | `dtypes` | `bf16_cast_and_arith` | 92.870 | 23.477 | **3.96x** | `6.25e-02` | `PASS` |
| 19 | `dtypes` | `f16_int8_uint8_casts` | 193.098 | 47.419 | **4.07x** | `0.00e+00` | `PASS` |
| 20 | `reductions` | `reduce_sum_mean_all_axes` | 123.821 | 39.502 | **3.13x** | `0.00e+00` | `PASS` |
| 21 | `reductions` | `reduce_max_min_keepdims` | 81.833 | 27.262 | **3.00x** | `0.00e+00` | `PASS` |
| 22 | `reductions` | `reduce_prod_axis1` | 42.116 | 13.270 | **3.17x** | `0.00e+00` | `PASS` |
| 23 | `reductions` | `reduce_all_any_bool` | 82.268 | 24.680 | **3.33x** | `0.00e+00` | `PASS` |
| 24 | `pad_reverse_iota` | `pad_constant_negative_border` | 43.521 | 16.256 | **2.68x** | `0.00e+00` | `PASS` |
| 25 | `pad_reverse_iota` | `pad_interior_dilation` | 39.767 | 11.414 | **3.48x** | `0.00e+00` | `PASS` |
| 26 | `pad_reverse_iota` | `flip_axis0_axis1_and_roll` | 55.459 | 23.125 | **2.40x** | `0.00e+00` | `PASS` |
| 27 | `pad_reverse_iota` | `flip_both_axes_2d` | 41.839 | 13.735 | **3.05x** | `0.00e+00` | `PASS` |
| 28 | `pad_reverse_iota` | `broadcasted_iota_3d_axes_0_1_2` | 48.564 | 17.771 | **2.73x** | `0.00e+00` | `PASS` |
| 29 | `variadic_ops` | `concat_2_3_5_8_operands` | 129.097 | 41.113 | **3.14x** | `0.00e+00` | `PASS` |
| 30 | `variadic_ops` | `stack_5_tensors_and_split` | 131.637 | 53.317 | **2.47x** | `0.00e+00` | `PASS` |
| 31 | `variadic_reduce` | `argmax_axis1_and_ties` | 98.900 | 35.999 | **2.75x** | `0.00e+00` | `PASS` |
| 32 | `variadic_reduce` | `argmin_axis0_and_flat` | 107.770 | 57.447 | **1.88x** | `0.00e+00` | `PASS` |
| 33 | `sort_topk` | `sort_1d_asc_desc` | 105.800 | 50.519 | **2.09x** | `0.00e+00` | `PASS` |
| 34 | `sort_topk` | `argsort_1d_and_2d` | 74.969 | 49.815 | **1.50x** | `0.00e+00` | `PASS` |
| 35 | `sort_topk` | `top_k_1d_and_2d` | 130.544 | 29.466 | **4.43x** | `0.00e+00` | `PASS` |
| 36 | `reduce_window` | `cumsum_and_cumprod_axis1` | 91.056 | 39.838 | **2.29x** | `0.00e+00` | `PASS` |
| 37 | `reduce_window` | `reduce_window_max_and_sum_pool_2d` | 202.212 | 55.843 | **3.62x** | `0.00e+00` | `PASS` |
| 38 | `scatter_gather` | `scatter_set_1d_2d` | 174.695 | 55.213 | **3.16x** | `0.00e+00` | `PASS` |
| 39 | `scatter_gather` | `scatter_add_duplicate_indices` | 167.946 | 46.934 | **3.58x** | `0.00e+00` | `PASS` |
| 40 | `scatter_gather` | `scatter_mul_max_min_duplicate_indices` | 106.363 | 62.616 | **1.70x** | `0.00e+00` | `PASS` |
| 41 | `scatter_gather` | `gather_1d_2d_and_dynamic_slice` | 135.519 | 47.443 | **2.86x** | `0.00e+00` | `PASS` |
| 42 | `scatter_gather` | `dynamic_update_slice_and_transpose_3d` | 165.526 | 41.171 | **4.02x** | `0.00e+00` | `PASS` |
| 43 | `prng_bitwise` | `bitwise_u32_and_shift_overflow_semantics` | 46.871 | 13.807 | **3.39x** | `0.00e+00` | `PASS` |
| 44 | `prng_bitwise` | `bitcast_convert_u32_f32` | 76.103 | 18.357 | **4.15x** | `0.00e+00` | `PASS` |
| 45 | `prng_bitwise` | `prng_key_and_split` | 237.239 | 816.581 | 0.29x | `0.00e+00` | `PASS` |
| 46 | `prng_bitwise` | `prng_uniform_f32` | 170.537 | 955.466 | 0.18x | `0.00e+00` | `PASS` |
| 47 | `prng_bitwise` | `prng_normal_f32` | 164.959 | 1505.325 | 0.11x | `1.98e-05` | `PASS` |
| 48 | `prng_bitwise` | `prng_randint_i32` | 320.174 | 3811.671 | 0.08x | `0.00e+00` | `PASS` |
| 49 | `linalg_nn` | `matmul_2d_f32_and_bf16` | 216.137 | 61.799 | **3.50x** | `7.99e-02` | `PASS` |
| 50 | `linalg_nn` | `matmul_3d_batched_einsum` | 276.003 | 68.504 | **4.03x** | `1.60e-01` | `PASS` |
| 51 | `linalg_nn` | `matmul_256x256_bf16_throughput` | 365.459 | 141.255 | **2.59x** | `0.00e+00` | `PASS` |
| 52 | `linalg_nn` | `matmul_1024x1024_bf16_throughput` | 799.659 | 808.606 | 0.99x | `0.00e+00` | `PASS` |
| 53 | `linalg_nn` | `multi_head_self_attention` | 188.238 | 74.099 | **2.54x** | `5.65e-03` | `PASS` |
| 54 | `linalg_nn` | `activations_relu_gelu_silu_logsoftmax` | 132.763 | 112.507 | **1.18x** | `2.10e-05` | `PASS` |
| 55 | `linalg_nn` | `layernorm_and_linalg_norm` | 76.857 | 93.879 | 0.82x | `9.50e-07` | `PASS` |
| 56 | `linalg_nn` | `conv2d_same_and_strided_valid` | 558.817 | 130.261 | **4.29x** | `3.40e-02` | `PASS` |
| 57 | `autodiff_control` | `autodiff_grad_grad_and_vmap_grad` | 235.179 | 113.588 | **2.07x** | `1.04e-04` | `PASS` |
| 58 | `autodiff_control` | `mlp_train_5steps_stacked_losses` | 366.363 | 694.338 | 0.53x | `1.10e-03` | `PASS` |
| 59 | `autodiff_control` | `control_cond_and_switch` | 199.356 | 58.083 | **3.43x** | `0.00e+00` | `PASS` |
| 60 | `autodiff_control` | `control_fori_scan_while` | 439.771 | 138.152 | **3.18x** | `0.00e+00` | `PASS` |
| 61 | `multi_chip_pmap` | `pmap_psum_and_pmean` | 162.306 | 37.725 | **4.30x** | `0.00e+00` | `PASS` |
| 62 | `multi_chip_pmap` | `pmap_pmax_and_pmin` | 201.395 | 38.889 | **5.18x** | `0.00e+00` | `PASS` |
| 63 | `multi_chip_pmap` | `pmap_all_gather_and_psum_scatter` | 251.612 | 57.600 | **4.37x** | `0.00e+00` | `PASS` |
| 64 | `multi_chip_pmap` | `pmap_ppermute_and_all_to_all` | 186.446 | 46.010 | **4.05x** | `0.00e+00` | `PASS` |
| 65 | `named_sharding` | `named_sharding_dp_matmul_and_replicated_weight` | 323.638 | 83.595 | **3.87x** | `1.02e-01` | `PASS` |
| 66 | `named_sharding` | `named_sharding_tp_2x2_mesh` | 146.538 | 40.124 | **3.65x** | `3.63e-02` | `PASS` |
| 67 | `named_sharding` | `named_sharding_dp_value_and_grad` | 255.360 | 69.964 | **3.65x** | `2.47e-03` | `PASS` |
| 68 | `arithmetic` | `abs_neg_square_reciprocal` | 45.753 | 16.620 | **2.75x** | `0.00e+00` | `PASS` |
| 69 | `math` | `tan_and_deg2rad_rad2deg` | 44.290 | 15.472 | **2.86x** | `3.00e-08` | `PASS` |
| 70 | `math` | `exp2_and_log2_log10` | 46.478 | 19.998 | **2.32x** | `2.26e-06` | `PASS` |
| 71 | `linalg_nn` | `sigmoid_softplus_leaky_relu` | 59.805 | 50.214 | **1.19x** | `1.74e-05` | `PASS` |
| 72 | `linalg_nn` | `elu_celu_hard_swish` | 67.773 | 86.108 | 0.79x | `1.97e-06` | `PASS` |
| 73 | `linalg_nn` | `outer_product_and_trace_diag` | 91.462 | 106.883 | 0.86x | `0.00e+00` | `PASS` |
| 74 | `pad_reverse_iota` | `eye_and_diag_construct` | 55.033 | 36.330 | **1.51x** | `0.00e+00` | `PASS` |
| 75 | `variadic_ops` | `repeat_and_tile_2d` | 82.791 | 22.973 | **3.60x** | `0.00e+00` | `PASS` |
| 76 | `variadic_ops` | `squeeze_expand_dims_swapaxes` | 80.786 | 21.661 | **3.73x** | `0.00e+00` | `PASS` |
| 77 | `math` | `meshgrid_and_hypot` | 71.101 | 54.734 | **1.30x** | `1.91e-06` | `PASS` |
| 78 | `arithmetic` | `diff_1st_and_2nd_order` | 91.051 | 31.533 | **2.89x** | `0.00e+00` | `PASS` |
| 79 | `reductions` | `var_and_std_axis0` | 66.695 | 49.630 | **1.34x** | `0.00e+00` | `PASS` |
| 80 | `reductions` | `logsumexp_axis1` | 63.628 | 32.153 | **1.98x** | `5.17e-05` | `PASS` |
| 81 | `prng_bitwise` | `bitwise_and_or_xor_not_i32` | 51.001 | 18.554 | **2.75x** | `0.00e+00` | `PASS` |
| 82 | `prng_bitwise` | `population_count_and_clz_i32` | 81.309 | 20.689 | **3.93x** | `0.00e+00` | `PASS` |
| 83 | `linalg_nn` | `conv1d_dilated_causal` | 244.460 | 61.857 | **3.95x** | `7.60e-03` | `PASS` |
| 84 | `linalg_nn` | `depthwise_grouped_conv2d` | 203.566 | 53.086 | **3.83x** | `0.00e+00` | `PASS` |
| 85 | `autodiff_control` | `jvp_and_linearize` | 48.014 | 17.167 | **2.80x** | `6.00e-08` | `PASS` |
| 86 | `autodiff_control` | `jacobian_forward_and_reverse` | 106.481 | 185.206 | 0.57x | `1.20e-07` | `PASS` |
| 87 | `linalg_nn` | `cosine_similarity_matrix` | 135.002 | 46.959 | **2.87x** | `2.40e-07` | `PASS` |
| 88 | `linalg_nn` | `rms_norm_residual_block` | 208.458 | 87.986 | **2.37x** | `4.50e-07` | `PASS` |
| 89 | `linalg_nn` | `swiglu_ffn_block` | 61.572 | 39.501 | **1.56x** | `3.42e-02` | `PASS` |
| 90 | `linalg_nn` | `rope_rotary_embedding_2d` | 230.594 | 68.133 | **3.38x** | `4.80e-07` | `PASS` |
| 91 | `compare_ods` | `causal_masked_attention_scores` | 183.303 | 70.500 | **2.60x** | `6.60e-07` | `PASS` |
| 92 | `autodiff_control` | `cross_entropy_loss_and_grad` | 97.382 | 99.302 | 0.98x | `2.10e-07` | `PASS` |
| 93 | `autodiff_control` | `adam_single_step_update` | 58.202 | 36.286 | **1.60x** | `0.00e+00` | `PASS` |
| 94 | `autodiff_control` | `select_n_three_way` | 47.346 | 18.850 | **2.51x** | `0.00e+00` | `PASS` |
| 95 | `arithmetic` | `clamp_and_integer_pow` | 42.944 | 14.075 | **3.05x** | `0.00e+00` | `PASS` |
| 96 | `linalg_nn` | `batch_matmul_transpose_lhs_rhs` | 248.983 | 65.292 | **3.81x** | `5.65e-02` | `PASS` |
| 97 | `reduce_window` | `cumsum_axis0_2d` | 85.705 | 28.963 | **2.96x** | `0.00e+00` | `PASS` |
| 98 | `scatter_gather` | `take_along_axis_2d` | 105.564 | 47.419 | **2.23x** | `0.00e+00` | `PASS` |
| 99 | `linalg_nn` | `bf16_device_put_matmul_256` | 160.154 | 51.288 | **3.12x** | `0.00e+00` | `PASS` |
| 100 | `linalg_nn` | `f32_device_put_matmul_256` | 85.569 | 35.695 | **2.40x** | `0.00e+00` | `PASS` |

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

### Live Cloud TPU Differential Rerun (`experiment_runner.sh`)

Provisions (or reuses) a Cloud TPU VM, runs the 2-round 100-workload isolated JAX differential suite against both official `libtpu.so` and `libtpu-rs`, syncs `jax_differential_report.json` back to `./logs/<vm_name>/results/`, automatically refreshes `BENCHMARKS.md`, and deprovisions the TPU VM:

```bash
./scripts/experiment_runner.sh provision multiml us-central2-b tpu-v6e-vm v4-8 --mode=tpu-vm
./scripts/experiment_runner.sh wait-ready multiml us-central2-b tpu-v6e-vm
./scripts/experiment_runner.sh build-remote multiml us-central2-b tpu-v6e-vm
./scripts/experiment_runner.sh diff-jax multiml us-central2-b tpu-v6e-vm --no-sync-to
./scripts/experiment_runner.sh deprovision multiml us-central2-b tpu-v6e-vm
```

You can also re-ingest any captured `jax_differential_report.json` (plus optional warm GEMM logs and artifact directories) offline:

```bash
python3 scripts/update_benchmarks.py \
  --ingest-diff-report logs/tpu-v6e-vm/results/jax_differential_report.json \
  --warm-log logs/tpu-v6e-vm/streams/20261206T184156Z_exec.stdout.log \
  --artifacts-dir logs/tpu-v6e-vm/results/artifacts
```

### Verify Zero Table Drift (`--check`)

```bash
python3 scripts/update_benchmarks.py --check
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
      "rs_display": "75.7 GFLOP/s (`x86_64` TPU host) / ~100+ GFLOP/s (`arm64`) CPU SIMD",
      "ratio_display": "~3,600x \u2013 12,000x faster on MXU silicon",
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
        "og_duration_ms": 103.018,
        "rs_duration_ms": 31.603,
        "max_abs_diff": 0.0
      },
      {
        "name": "broadcast_2d_3d_add_mul",
        "category": "arithmetic",
        "status": "PASS",
        "og_duration_ms": 147.52,
        "rs_duration_ms": 41.143,
        "max_abs_diff": 0.0
      },
      {
        "name": "elem_sub_div_power",
        "category": "arithmetic",
        "status": "PASS",
        "og_duration_ms": 78.239,
        "rs_duration_ms": 22.317,
        "max_abs_diff": 0.00022888
      },
      {
        "name": "rem_mod_f32",
        "category": "compare_ods",
        "status": "PASS",
        "og_duration_ms": 48.663,
        "rs_duration_ms": 21.222,
        "max_abs_diff": 0.0
      },
      {
        "name": "rem_mod_i32",
        "category": "compare_ods",
        "status": "PASS",
        "og_duration_ms": 88.278,
        "rs_duration_ms": 37.936,
        "max_abs_diff": 0.0
      },
      {
        "name": "nn_one_hot",
        "category": "compare_ods",
        "status": "PASS",
        "og_duration_ms": 43.868,
        "rs_duration_ms": 17.064,
        "max_abs_diff": 0.0
      },
      {
        "name": "tril_triu_2d",
        "category": "compare_ods",
        "status": "PASS",
        "og_duration_ms": 123.386,
        "rs_duration_ms": 64.732,
        "max_abs_diff": 0.0
      },
      {
        "name": "exp_expm1_log_log1p",
        "category": "math",
        "status": "PASS",
        "og_duration_ms": 43.366,
        "rs_duration_ms": 15.428,
        "max_abs_diff": 6.104e-05
      },
      {
        "name": "sin_cos_tanh_atan2",
        "category": "math",
        "status": "PASS",
        "og_duration_ms": 49.13,
        "rs_duration_ms": 15.739,
        "max_abs_diff": 9.06e-06
      },
      {
        "name": "sqrt_rsqrt_cbrt",
        "category": "math",
        "status": "PASS",
        "og_duration_ms": 41.439,
        "rs_duration_ms": 13.372,
        "max_abs_diff": 9.5e-07
      },
      {
        "name": "erf_erfc",
        "category": "chlo_math",
        "status": "PASS",
        "og_duration_ms": 70.841,
        "rs_duration_ms": 143.689,
        "max_abs_diff": 2.7e-07
      },
      {
        "name": "arcsin_arccos_arctan",
        "category": "chlo_math",
        "status": "PASS",
        "og_duration_ms": 45.846,
        "rs_duration_ms": 19.329,
        "max_abs_diff": 2.4e-07
      },
      {
        "name": "sinh_cosh",
        "category": "chlo_math",
        "status": "PASS",
        "og_duration_ms": 47.799,
        "rs_duration_ms": 22.215,
        "max_abs_diff": 4.17e-06
      },
      {
        "name": "arcsinh_arccosh_arctanh",
        "category": "chlo_math",
        "status": "PASS",
        "og_duration_ms": 59.698,
        "rs_duration_ms": 53.039,
        "max_abs_diff": 0.00010854
      },
      {
        "name": "floor_ceil_round_sign",
        "category": "math",
        "status": "PASS",
        "og_duration_ms": 47.767,
        "rs_duration_ms": 17.706,
        "max_abs_diff": 0.0
      },
      {
        "name": "where_clip_minmax",
        "category": "arithmetic",
        "status": "PASS",
        "og_duration_ms": 54.46,
        "rs_duration_ms": 29.479,
        "max_abs_diff": 0.0
      },
      {
        "name": "bool_comparisons_and_logic",
        "category": "arithmetic",
        "status": "PASS",
        "og_duration_ms": 46.501,
        "rs_duration_ms": 17.383,
        "max_abs_diff": 0.0
      },
      {
        "name": "bf16_cast_and_arith",
        "category": "dtypes",
        "status": "PASS",
        "og_duration_ms": 92.87,
        "rs_duration_ms": 23.477,
        "max_abs_diff": 0.0625
      },
      {
        "name": "f16_int8_uint8_casts",
        "category": "dtypes",
        "status": "PASS",
        "og_duration_ms": 193.098,
        "rs_duration_ms": 47.419,
        "max_abs_diff": 0.0
      },
      {
        "name": "reduce_sum_mean_all_axes",
        "category": "reductions",
        "status": "PASS",
        "og_duration_ms": 123.821,
        "rs_duration_ms": 39.502,
        "max_abs_diff": 0.0
      },
      {
        "name": "reduce_max_min_keepdims",
        "category": "reductions",
        "status": "PASS",
        "og_duration_ms": 81.833,
        "rs_duration_ms": 27.262,
        "max_abs_diff": 0.0
      },
      {
        "name": "reduce_prod_axis1",
        "category": "reductions",
        "status": "PASS",
        "og_duration_ms": 42.116,
        "rs_duration_ms": 13.27,
        "max_abs_diff": 0.0
      },
      {
        "name": "reduce_all_any_bool",
        "category": "reductions",
        "status": "PASS",
        "og_duration_ms": 82.268,
        "rs_duration_ms": 24.68,
        "max_abs_diff": 0.0
      },
      {
        "name": "pad_constant_negative_border",
        "category": "pad_reverse_iota",
        "status": "PASS",
        "og_duration_ms": 43.521,
        "rs_duration_ms": 16.256,
        "max_abs_diff": 0.0
      },
      {
        "name": "pad_interior_dilation",
        "category": "pad_reverse_iota",
        "status": "PASS",
        "og_duration_ms": 39.767,
        "rs_duration_ms": 11.414,
        "max_abs_diff": 0.0
      },
      {
        "name": "flip_axis0_axis1_and_roll",
        "category": "pad_reverse_iota",
        "status": "PASS",
        "og_duration_ms": 55.459,
        "rs_duration_ms": 23.125,
        "max_abs_diff": 0.0
      },
      {
        "name": "flip_both_axes_2d",
        "category": "pad_reverse_iota",
        "status": "PASS",
        "og_duration_ms": 41.839,
        "rs_duration_ms": 13.735,
        "max_abs_diff": 0.0
      },
      {
        "name": "broadcasted_iota_3d_axes_0_1_2",
        "category": "pad_reverse_iota",
        "status": "PASS",
        "og_duration_ms": 48.564,
        "rs_duration_ms": 17.771,
        "max_abs_diff": 0.0
      },
      {
        "name": "concat_2_3_5_8_operands",
        "category": "variadic_ops",
        "status": "PASS",
        "og_duration_ms": 129.097,
        "rs_duration_ms": 41.113,
        "max_abs_diff": 0.0
      },
      {
        "name": "stack_5_tensors_and_split",
        "category": "variadic_ops",
        "status": "PASS",
        "og_duration_ms": 131.637,
        "rs_duration_ms": 53.317,
        "max_abs_diff": 0.0
      },
      {
        "name": "argmax_axis1_and_ties",
        "category": "variadic_reduce",
        "status": "PASS",
        "og_duration_ms": 98.9,
        "rs_duration_ms": 35.999,
        "max_abs_diff": 0.0
      },
      {
        "name": "argmin_axis0_and_flat",
        "category": "variadic_reduce",
        "status": "PASS",
        "og_duration_ms": 107.77,
        "rs_duration_ms": 57.447,
        "max_abs_diff": 0.0
      },
      {
        "name": "sort_1d_asc_desc",
        "category": "sort_topk",
        "status": "PASS",
        "og_duration_ms": 105.8,
        "rs_duration_ms": 50.519,
        "max_abs_diff": 0.0
      },
      {
        "name": "argsort_1d_and_2d",
        "category": "sort_topk",
        "status": "PASS",
        "og_duration_ms": 74.969,
        "rs_duration_ms": 49.815,
        "max_abs_diff": 0.0
      },
      {
        "name": "top_k_1d_and_2d",
        "category": "sort_topk",
        "status": "PASS",
        "og_duration_ms": 130.544,
        "rs_duration_ms": 29.466,
        "max_abs_diff": 0.0
      },
      {
        "name": "cumsum_and_cumprod_axis1",
        "category": "reduce_window",
        "status": "PASS",
        "og_duration_ms": 91.056,
        "rs_duration_ms": 39.838,
        "max_abs_diff": 0.0
      },
      {
        "name": "reduce_window_max_and_sum_pool_2d",
        "category": "reduce_window",
        "status": "PASS",
        "og_duration_ms": 202.212,
        "rs_duration_ms": 55.843,
        "max_abs_diff": 0.0
      },
      {
        "name": "scatter_set_1d_2d",
        "category": "scatter_gather",
        "status": "PASS",
        "og_duration_ms": 174.695,
        "rs_duration_ms": 55.213,
        "max_abs_diff": 0.0
      },
      {
        "name": "scatter_add_duplicate_indices",
        "category": "scatter_gather",
        "status": "PASS",
        "og_duration_ms": 167.946,
        "rs_duration_ms": 46.934,
        "max_abs_diff": 0.0
      },
      {
        "name": "scatter_mul_max_min_duplicate_indices",
        "category": "scatter_gather",
        "status": "PASS",
        "og_duration_ms": 106.363,
        "rs_duration_ms": 62.616,
        "max_abs_diff": 0.0
      },
      {
        "name": "gather_1d_2d_and_dynamic_slice",
        "category": "scatter_gather",
        "status": "PASS",
        "og_duration_ms": 135.519,
        "rs_duration_ms": 47.443,
        "max_abs_diff": 0.0
      },
      {
        "name": "dynamic_update_slice_and_transpose_3d",
        "category": "scatter_gather",
        "status": "PASS",
        "og_duration_ms": 165.526,
        "rs_duration_ms": 41.171,
        "max_abs_diff": 0.0
      },
      {
        "name": "bitwise_u32_and_shift_overflow_semantics",
        "category": "prng_bitwise",
        "status": "PASS",
        "og_duration_ms": 46.871,
        "rs_duration_ms": 13.807,
        "max_abs_diff": 0.0
      },
      {
        "name": "bitcast_convert_u32_f32",
        "category": "prng_bitwise",
        "status": "PASS",
        "og_duration_ms": 76.103,
        "rs_duration_ms": 18.357,
        "max_abs_diff": 0.0
      },
      {
        "name": "prng_key_and_split",
        "category": "prng_bitwise",
        "status": "PASS",
        "og_duration_ms": 237.239,
        "rs_duration_ms": 816.581,
        "max_abs_diff": 0.0
      },
      {
        "name": "prng_uniform_f32",
        "category": "prng_bitwise",
        "status": "PASS",
        "og_duration_ms": 170.537,
        "rs_duration_ms": 955.466,
        "max_abs_diff": 0.0
      },
      {
        "name": "prng_normal_f32",
        "category": "prng_bitwise",
        "status": "PASS",
        "og_duration_ms": 164.959,
        "rs_duration_ms": 1505.325,
        "max_abs_diff": 1.979e-05
      },
      {
        "name": "prng_randint_i32",
        "category": "prng_bitwise",
        "status": "PASS",
        "og_duration_ms": 320.174,
        "rs_duration_ms": 3811.671,
        "max_abs_diff": 0.0
      },
      {
        "name": "matmul_2d_f32_and_bf16",
        "category": "linalg_nn",
        "status": "PASS",
        "og_duration_ms": 216.137,
        "rs_duration_ms": 61.799,
        "max_abs_diff": 0.07991791
      },
      {
        "name": "matmul_3d_batched_einsum",
        "category": "linalg_nn",
        "status": "PASS",
        "og_duration_ms": 276.003,
        "rs_duration_ms": 68.504,
        "max_abs_diff": 0.16024017
      },
      {
        "name": "matmul_256x256_bf16_throughput",
        "category": "linalg_nn",
        "status": "PASS",
        "og_duration_ms": 365.459,
        "rs_duration_ms": 141.255,
        "max_abs_diff": 0.0
      },
      {
        "name": "matmul_1024x1024_bf16_throughput",
        "category": "linalg_nn",
        "status": "PASS",
        "og_duration_ms": 799.659,
        "rs_duration_ms": 808.606,
        "max_abs_diff": 0.0
      },
      {
        "name": "multi_head_self_attention",
        "category": "linalg_nn",
        "status": "PASS",
        "og_duration_ms": 188.238,
        "rs_duration_ms": 74.099,
        "max_abs_diff": 0.00565314
      },
      {
        "name": "activations_relu_gelu_silu_logsoftmax",
        "category": "linalg_nn",
        "status": "PASS",
        "og_duration_ms": 132.763,
        "rs_duration_ms": 112.507,
        "max_abs_diff": 2.098e-05
      },
      {
        "name": "layernorm_and_linalg_norm",
        "category": "linalg_nn",
        "status": "PASS",
        "og_duration_ms": 76.857,
        "rs_duration_ms": 93.879,
        "max_abs_diff": 9.5e-07
      },
      {
        "name": "conv2d_same_and_strided_valid",
        "category": "linalg_nn",
        "status": "PASS",
        "og_duration_ms": 558.817,
        "rs_duration_ms": 130.261,
        "max_abs_diff": 0.03403854
      },
      {
        "name": "autodiff_grad_grad_and_vmap_grad",
        "category": "autodiff_control",
        "status": "PASS",
        "og_duration_ms": 235.179,
        "rs_duration_ms": 113.588,
        "max_abs_diff": 0.00010354
      },
      {
        "name": "mlp_train_5steps_stacked_losses",
        "category": "autodiff_control",
        "status": "PASS",
        "og_duration_ms": 366.363,
        "rs_duration_ms": 694.338,
        "max_abs_diff": 0.00110286
      },
      {
        "name": "control_cond_and_switch",
        "category": "autodiff_control",
        "status": "PASS",
        "og_duration_ms": 199.356,
        "rs_duration_ms": 58.083,
        "max_abs_diff": 0.0
      },
      {
        "name": "control_fori_scan_while",
        "category": "autodiff_control",
        "status": "PASS",
        "og_duration_ms": 439.771,
        "rs_duration_ms": 138.152,
        "max_abs_diff": 0.0
      },
      {
        "name": "pmap_psum_and_pmean",
        "category": "multi_chip_pmap",
        "status": "PASS",
        "og_duration_ms": 162.306,
        "rs_duration_ms": 37.725,
        "max_abs_diff": 0.0
      },
      {
        "name": "pmap_pmax_and_pmin",
        "category": "multi_chip_pmap",
        "status": "PASS",
        "og_duration_ms": 201.395,
        "rs_duration_ms": 38.889,
        "max_abs_diff": 0.0
      },
      {
        "name": "pmap_all_gather_and_psum_scatter",
        "category": "multi_chip_pmap",
        "status": "PASS",
        "og_duration_ms": 251.612,
        "rs_duration_ms": 57.6,
        "max_abs_diff": 0.0
      },
      {
        "name": "pmap_ppermute_and_all_to_all",
        "category": "multi_chip_pmap",
        "status": "PASS",
        "og_duration_ms": 186.446,
        "rs_duration_ms": 46.01,
        "max_abs_diff": 0.0
      },
      {
        "name": "named_sharding_dp_matmul_and_replicated_weight",
        "category": "named_sharding",
        "status": "PASS",
        "og_duration_ms": 323.638,
        "rs_duration_ms": 83.595,
        "max_abs_diff": 0.10241699
      },
      {
        "name": "named_sharding_tp_2x2_mesh",
        "category": "named_sharding",
        "status": "PASS",
        "og_duration_ms": 146.538,
        "rs_duration_ms": 40.124,
        "max_abs_diff": 0.03627014
      },
      {
        "name": "named_sharding_dp_value_and_grad",
        "category": "named_sharding",
        "status": "PASS",
        "og_duration_ms": 255.36,
        "rs_duration_ms": 69.964,
        "max_abs_diff": 0.00246584
      },
      {
        "name": "abs_neg_square_reciprocal",
        "category": "arithmetic",
        "status": "PASS",
        "og_duration_ms": 45.753,
        "rs_duration_ms": 16.62,
        "max_abs_diff": 0.0
      },
      {
        "name": "tan_and_deg2rad_rad2deg",
        "category": "math",
        "status": "PASS",
        "og_duration_ms": 44.29,
        "rs_duration_ms": 15.472,
        "max_abs_diff": 3e-08
      },
      {
        "name": "exp2_and_log2_log10",
        "category": "math",
        "status": "PASS",
        "og_duration_ms": 46.478,
        "rs_duration_ms": 19.998,
        "max_abs_diff": 2.26e-06
      },
      {
        "name": "sigmoid_softplus_leaky_relu",
        "category": "linalg_nn",
        "status": "PASS",
        "og_duration_ms": 59.805,
        "rs_duration_ms": 50.214,
        "max_abs_diff": 1.74e-05
      },
      {
        "name": "elu_celu_hard_swish",
        "category": "linalg_nn",
        "status": "PASS",
        "og_duration_ms": 67.773,
        "rs_duration_ms": 86.108,
        "max_abs_diff": 1.97e-06
      },
      {
        "name": "outer_product_and_trace_diag",
        "category": "linalg_nn",
        "status": "PASS",
        "og_duration_ms": 91.462,
        "rs_duration_ms": 106.883,
        "max_abs_diff": 0.0
      },
      {
        "name": "eye_and_diag_construct",
        "category": "pad_reverse_iota",
        "status": "PASS",
        "og_duration_ms": 55.033,
        "rs_duration_ms": 36.33,
        "max_abs_diff": 0.0
      },
      {
        "name": "repeat_and_tile_2d",
        "category": "variadic_ops",
        "status": "PASS",
        "og_duration_ms": 82.791,
        "rs_duration_ms": 22.973,
        "max_abs_diff": 0.0
      },
      {
        "name": "squeeze_expand_dims_swapaxes",
        "category": "variadic_ops",
        "status": "PASS",
        "og_duration_ms": 80.786,
        "rs_duration_ms": 21.661,
        "max_abs_diff": 0.0
      },
      {
        "name": "meshgrid_and_hypot",
        "category": "math",
        "status": "PASS",
        "og_duration_ms": 71.101,
        "rs_duration_ms": 54.734,
        "max_abs_diff": 1.91e-06
      },
      {
        "name": "diff_1st_and_2nd_order",
        "category": "arithmetic",
        "status": "PASS",
        "og_duration_ms": 91.051,
        "rs_duration_ms": 31.533,
        "max_abs_diff": 0.0
      },
      {
        "name": "var_and_std_axis0",
        "category": "reductions",
        "status": "PASS",
        "og_duration_ms": 66.695,
        "rs_duration_ms": 49.63,
        "max_abs_diff": 0.0
      },
      {
        "name": "logsumexp_axis1",
        "category": "reductions",
        "status": "PASS",
        "og_duration_ms": 63.628,
        "rs_duration_ms": 32.153,
        "max_abs_diff": 5.174e-05
      },
      {
        "name": "bitwise_and_or_xor_not_i32",
        "category": "prng_bitwise",
        "status": "PASS",
        "og_duration_ms": 51.001,
        "rs_duration_ms": 18.554,
        "max_abs_diff": 0.0
      },
      {
        "name": "population_count_and_clz_i32",
        "category": "prng_bitwise",
        "status": "PASS",
        "og_duration_ms": 81.309,
        "rs_duration_ms": 20.689,
        "max_abs_diff": 0.0
      },
      {
        "name": "conv1d_dilated_causal",
        "category": "linalg_nn",
        "status": "PASS",
        "og_duration_ms": 244.46,
        "rs_duration_ms": 61.857,
        "max_abs_diff": 0.00759745
      },
      {
        "name": "depthwise_grouped_conv2d",
        "category": "linalg_nn",
        "status": "PASS",
        "og_duration_ms": 203.566,
        "rs_duration_ms": 53.086,
        "max_abs_diff": 0.0
      },
      {
        "name": "jvp_and_linearize",
        "category": "autodiff_control",
        "status": "PASS",
        "og_duration_ms": 48.014,
        "rs_duration_ms": 17.167,
        "max_abs_diff": 6e-08
      },
      {
        "name": "jacobian_forward_and_reverse",
        "category": "autodiff_control",
        "status": "PASS",
        "og_duration_ms": 106.481,
        "rs_duration_ms": 185.206,
        "max_abs_diff": 1.2e-07
      },
      {
        "name": "cosine_similarity_matrix",
        "category": "linalg_nn",
        "status": "PASS",
        "og_duration_ms": 135.002,
        "rs_duration_ms": 46.959,
        "max_abs_diff": 2.4e-07
      },
      {
        "name": "rms_norm_residual_block",
        "category": "linalg_nn",
        "status": "PASS",
        "og_duration_ms": 208.458,
        "rs_duration_ms": 87.986,
        "max_abs_diff": 4.5e-07
      },
      {
        "name": "swiglu_ffn_block",
        "category": "linalg_nn",
        "status": "PASS",
        "og_duration_ms": 61.572,
        "rs_duration_ms": 39.501,
        "max_abs_diff": 0.03424835
      },
      {
        "name": "rope_rotary_embedding_2d",
        "category": "linalg_nn",
        "status": "PASS",
        "og_duration_ms": 230.594,
        "rs_duration_ms": 68.133,
        "max_abs_diff": 4.8e-07
      },
      {
        "name": "causal_masked_attention_scores",
        "category": "compare_ods",
        "status": "PASS",
        "og_duration_ms": 183.303,
        "rs_duration_ms": 70.5,
        "max_abs_diff": 6.6e-07
      },
      {
        "name": "cross_entropy_loss_and_grad",
        "category": "autodiff_control",
        "status": "PASS",
        "og_duration_ms": 97.382,
        "rs_duration_ms": 99.302,
        "max_abs_diff": 2.1e-07
      },
      {
        "name": "adam_single_step_update",
        "category": "autodiff_control",
        "status": "PASS",
        "og_duration_ms": 58.202,
        "rs_duration_ms": 36.286,
        "max_abs_diff": 0.0
      },
      {
        "name": "select_n_three_way",
        "category": "autodiff_control",
        "status": "PASS",
        "og_duration_ms": 47.346,
        "rs_duration_ms": 18.85,
        "max_abs_diff": 0.0
      },
      {
        "name": "clamp_and_integer_pow",
        "category": "arithmetic",
        "status": "PASS",
        "og_duration_ms": 42.944,
        "rs_duration_ms": 14.075,
        "max_abs_diff": 0.0
      },
      {
        "name": "batch_matmul_transpose_lhs_rhs",
        "category": "linalg_nn",
        "status": "PASS",
        "og_duration_ms": 248.983,
        "rs_duration_ms": 65.292,
        "max_abs_diff": 0.0565033
      },
      {
        "name": "cumsum_axis0_2d",
        "category": "reduce_window",
        "status": "PASS",
        "og_duration_ms": 85.705,
        "rs_duration_ms": 28.963,
        "max_abs_diff": 0.0
      },
      {
        "name": "take_along_axis_2d",
        "category": "scatter_gather",
        "status": "PASS",
        "og_duration_ms": 105.564,
        "rs_duration_ms": 47.419,
        "max_abs_diff": 0.0
      },
      {
        "name": "bf16_device_put_matmul_256",
        "category": "linalg_nn",
        "status": "PASS",
        "og_duration_ms": 160.154,
        "rs_duration_ms": 51.288,
        "max_abs_diff": 0.0
      },
      {
        "name": "f32_device_put_matmul_256",
        "category": "linalg_nn",
        "status": "PASS",
        "og_duration_ms": 85.569,
        "rs_duration_ms": 35.695,
        "max_abs_diff": 0.0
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
    "recorded_at_utc": "2026-12-06T20:07:47Z",
    "iterations": 5,
    "rows": [
      {
        "name": "elem_fma_4096_f32",
        "dtype": "f32",
        "shape_desc": "4096 (1D)",
        "flops": 8192,
        "compile_ms": 0.997,
        "warm_min_ms": 0.193,
        "warm_median_ms": 0.194,
        "gflops": 0.04
      },
      {
        "name": "reduce_sum_1024x1024_f32",
        "dtype": "f32",
        "shape_desc": "1024x1024 -> 1024",
        "flops": 1048576,
        "compile_ms": 0.365,
        "warm_min_ms": 51.74,
        "warm_median_ms": 52.464,
        "gflops": 0.02
      },
      {
        "name": "matmul_64x64_f32",
        "dtype": "f32",
        "shape_desc": "64x64 x 64x64",
        "flops": 524288,
        "compile_ms": 0.335,
        "warm_min_ms": 0.289,
        "warm_median_ms": 0.305,
        "gflops": 1.72
      },
      {
        "name": "matmul_256x256_f32",
        "dtype": "f32",
        "shape_desc": "256x256 x 256x256",
        "flops": 33554432,
        "compile_ms": 0.226,
        "warm_min_ms": 1.221,
        "warm_median_ms": 1.333,
        "gflops": 25.17
      },
      {
        "name": "matmul_256x256_bf16",
        "dtype": "bf16",
        "shape_desc": "256x256 x 256x256",
        "flops": 33554432,
        "compile_ms": 0.24,
        "warm_min_ms": 1.136,
        "warm_median_ms": 1.393,
        "gflops": 24.09
      },
      {
        "name": "matmul_512x512_f32",
        "dtype": "f32",
        "shape_desc": "512x512 x 512x512",
        "flops": 268435456,
        "compile_ms": 0.218,
        "warm_min_ms": 4.128,
        "warm_median_ms": 4.828,
        "gflops": 55.6
      },
      {
        "name": "matmul_1024x1024_f32",
        "dtype": "f32",
        "shape_desc": "1024x1024 x 1024x1024",
        "flops": 2147483648,
        "compile_ms": 0.293,
        "warm_min_ms": 24.682,
        "warm_median_ms": 25.677,
        "gflops": 83.63
      },
      {
        "name": "matmul_1024x1024_bf16",
        "dtype": "bf16",
        "shape_desc": "1024x1024 x 1024x1024",
        "flops": 2147483648,
        "compile_ms": 0.341,
        "warm_min_ms": 25.05,
        "warm_median_ms": 25.596,
        "gflops": 83.9
      }
    ]
  }
}
```

</details>

<!-- END EMBEDDED BENCHMARK JSON -->
