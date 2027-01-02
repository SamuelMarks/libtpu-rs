libtpu-rs
=========

[![License](https://img.shields.io/badge/license-Apache--2.0%20OR%20MIT-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![CI](https://github.com/SamuelMarks/libtpu-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/SamuelMarks/libtpu-rs/actions/workflows/ci.yml)
[![Release](https://github.com/SamuelMarks/libtpu-rs/actions/workflows/release.yml/badge.svg)](https://github.com/SamuelMarks/libtpu-rs/actions/workflows/release.yml)
[![% doc coverage](https://img.shields.io/badge/doc%20coverage-100%25-brightgreen.svg)](#verification--quality-gates)
[![% test coverage](https://img.shields.io/badge/test%20coverage-100%25-brightgreen.svg)](#verification--quality-gates)

**`libtpu-rs`** is a clean-room reverse-engineering of Google's proprietary C++ `libtpu` runtime, written in pure Rust and **100% ABI+API compatible** with `libtpu` **`v0.0.55`** (OpenXLA `PJRT_Api` `v0.120`, `TpuRuntimeAbi` `v168`, `StableHLO` `v1.27.4`, all `18` TPU extensions, and all `75 / 75` exported symbols).

Today, `libtpu` sits quietly at the very bottom of the TPU software ecosystem: **JAX**, **PyTorch (`TorchTPU`)**, **TensorFlow**, **Keras 3**, **SGLang**, **vLLM**, **MaxText**, and **Pallas / Tokamax** all compile their best kernels and multi-chip sharding tricks down to `libtpu`—assuming that anything speaking that interface is locked to a Linux `x86_64` Google Cloud TPU VM. **`libtpu-rs` throws a spanner in those works**: by re-implementing that exact bottom-of-the-stack ABI+API in portable Rust, TPU-only stacks and TPU-specific optimisations suddenly run—and run *fast*—on everyday non-TPU hardware:

- **`31.4×`–`45.0×` smaller**: `14.49 MiB` on Linux (`libtpu.so`) and `10.11 MiB` on macOS (`libtpu.dylib`) vs. Google's `455.21 MiB` C++ binary (`10.8×` smaller drop-in Python wheel at `12.96 MiB` vs. `139.39 MiB`, and **`1.56 MiB`** compressed for the web).
- **Direct physical Cloud TPU `MXU` silicon execution (`185.56 TFLOP/s` verified on `TPU v5e`, `6 / 6` anti-emulation proofs `PASS`, zero proprietary firmware blobs) + `7.92×`–`11.55×` faster cold JIT compilation**:
  - **Live physical `TPU v5e` (`v5litepod-4`) `MXU` roofline closed**: drives on-chip `TensorCore` / `MXU 0..3` directly over user-space SR-IOV VF `VfFirmwareQueue` (`BAR0 + 0x10000`) + `ContinuationEngine` at **`185.56 TFLOP/s`** (`99.9%` of Google's `185.69–185.73 TFLOP/s`, `94.2%` of `197 TFLOP/s` hardware peak) on **`0.095` busy host CPU cores** (`0 B` host RSS growth across `4.125 GiB` physical HBM, `0` host VM/GEMM calls)—beating official `libtpu` warm on physical silicon by **`1.02×`–`3.16×` across `256²`..`8192²` `BF16` GEMMs** (`183.40` vs. `180.28 TFLOP/s` at `8192²`, `151.03` vs. `138.83 TFLOP/s` at `4096²`, `25.87` vs. `9.46 TFLOP/s` at `1024²`) and matching `16384²` (`187.23 TFLOP/s`, `98.7%`) & 8-chained `8192²` (`184.74–185.56 TFLOP/s`, `99.5%–99.9%`) with **`7.0×`–`146.8×` faster cold compilation** and `Max |Δ| = 0.00e+00`.
  - **Across all 4 Cloud TPU generations (`v4`, `v5e`, `v5p`, `v6e`)**: **`7.92×`–`11.55×` faster** cold `@jax.jit` compile + first-dispatch geomean (`446 / 446` workloads, up to **`254×` faster** on large LLM shapes), **`1.44×`–`36.58×` faster** multi-framework cold compiles (`JAX`, `TorchTPU`, `TensorFlow`), **`4.66×`–`6.32×` faster** sparse `16M`-row `SparseCore` updates, and **`4×` fewer** kernel BAR memory mappings (`8` vs. `32`). Multi-SKU physical `MXU` closure for `v6e` Trillium (`724.9 TFLOP/s` target), `v5p` Megacore (`424.6 TFLOP/s` target), and `v4` BAR2 `UHI` (`245+ TFLOP/s` target) + on-chip VMEM `FlashAttention` / `SparseCore` / `ICI` silicon fusion is landed in-tree and actively completing live hardware verification ([see Live Silicon Milestone & Active Multi-SKU Work below](#direct-cloud-tpu-tensorcore--mxu-silicon-execution-18556-tflops-verified-on-v5e-multi-sku-bring-up-active)).
- **Faster than `XLA:CPU` (and native PyTorch / TensorFlow / Keras CPU backends)**: wins **`25 / 25` (`100%`)** un-elided CPU benchmarks (**`8.70×` warm geomean**)—including **`97.6×` faster** Pallas Mosaic kernels (running `interpret=False` natively where `XLA:CPU` errors out or falls back to slow Python `interpret=True`), **`135.8×`–`146.4×` faster** probed `1M`-row `SparseCore` embeddings, **`2.7×`–`4.7×` faster** `BF16` / `FP8` / `MXFP4` / `F32` matrix multiplies, and **`1.72×` faster** forward+backward GQA `FlashAttention`.
- **Native on Apple Silicon (`macOS arm64`), Linux (`x86_64` & `aarch64`), and Windows (`x86_64`)**: drives Apple AMX / ARMv8.6 `BFMMLA` and Intel `AMX-BF16` / `AVX-512` up to **`1.75 TFLOP/s`** on an M-series laptop and **`9.70 TFLOP/s`** on Sapphire Rapids CPUs, accelerating unmodified `SGLang` / `vLLM` Pallas Ragged Paged KV-Cache decode **`3.28×`** (`302.6` vs. `92.1 tok/s`) while catching real TPU bugs (HBM OOMs, `shard_map` mismatches, buffer-donation faults) locally before you spend Cloud TPU quota.
- **Runs in browsers & sandboxes via `WASM SIMD` (`simd128`) & `WebGPU` (`WGSL`)**: ships the full compiler + runtime + 745 protobuf schemas in a **`1.56 MiB`** `.wasm.br` bundle, reaching **`2.33–3.11 TFLOP/s`** via fused `WGSL` `@compute` shaders (plus an in-shader raw TPU VLIW bitstream VM) over Browser `WebGPU` / `Metal` / `Vulkan` / `DX12`, **`3.2×`–`4.1×`** `WasmSimd128` speedups on zero-header static sites, **Pyodide** async `navigator.gpu` offload, and **WASI** (`wasmtime`) execution.

---

## Direct Cloud TPU `TensorCore` / `MXU` Silicon Execution (`185.56 TFLOP/s` Verified on `v5e`; Multi-SKU Bring-Up Active)

> [!IMPORTANT]
> **First full-roofline physical Cloud TPU `TensorCore` / `MXU` silicon closure is now verified live on `TPU v5e` (`v5litepod-4`, `185.56 TFLOP/s` on `0.095` busy host CPU cores, `6 / 6` anti-emulation proofs `PASS`)—from pure-Rust user space with zero proprietary firmware blobs or private signing keys.**
>
> Earlier versions of `libtpu-rs` fell back to guest-VM host CPU SIMD for tensor math (`1.73 TFLOP/s` on `55.79` host cores on `v5litepod-4`, or failed fast under `LIBTPU_REQUIRE_REAL_HARDWARE=1`) because they probed host Physical Function (`PF`) CSR offsets. Clean-room `x86_64` disassembly of `libtpu==0.0.55` cross-checked against live `mprotect` + `SIGSEGV` BAR0/BAR4 MMIO and IOMMU DMA traces ([`vf_firmware_and_continuation_protocol.md`](docs/reverse_engineering/vf_firmware_and_continuation_protocol.md)) revealed that **the TPU's on-chip management firmware (`asic_fw::deepsea::queue`) is already booted and running when the guest VM starts**—no private-key firmware handshake or `/lib/firmware` binary is needed by user space.
>
> **Live `v5litepod-4` (`4× TPU v5 lite`, `PCIe 0x1ae0:0x0063`) physical `MXU` results (`OutputMemoizationPolicy::Disabled`, `--xla_tpu_disable_dead_output_elision=true`, `0` host VM/GEMM calls):**
>
> | Un-Elided `v5litepod-4` (`TPU v5e`) Workload | Official Cold / Warm (ms) | `libtpu-rs` Cold / Warm (ms) | Cold / Warm Speedup | Official `MXU` TFLOP/s | `libtpu-rs` `MXU` TFLOP/s | Max `\|Δ\|` |
> | :--- | ---: | ---: | :---: | ---: | ---: | ---: |
> | `matmul_256x256_bf16_full` (`JAX 0.12.2`) | 39.38 / 0.215 | **5.62 / 0.068** | **7.01× / 3.16×** | 0.16 | **0.49** | `0.00e+00` |
> | `matmul_1024x1024_bf16_full` (`JAX 0.12.2`) | 311.25 / 0.227 | **6.45 / 0.083** | **48.23× / 2.73×** | 9.46 | **25.87** | `0.00e+00` |
> | `matmul_4096x4096_bf16_full` (`JAX 0.12.2`) | 964.17 / 0.990 | **6.63 / 0.910** | **145.47× / 1.09×** | 138.83 | **151.03** | `0.00e+00` |
> | `matmul_8192x8192_bf16_full` (`JAX 0.12.2`) | 670.97 / 6.099 | **6.45 / 5.995** | **104.07× / 1.02×** | 180.28 | **183.40** | `0.00e+00` |
> | `matmul_16384x16384_bf16_full` (`JAX 0.12.2`) | 959.34 / 46.385 | **6.54 / 46.981** | **146.78×** / 0.99× | **189.63** (`0.01`c) | **187.23** (`0.10`c, `98.7%`) | `0.00e+00` |
> | `chained_8x_matmul_8192x8192_bf16_full` (`JAX` / `real_silicon_proof`) | 709.26 / 47.371 | **7.25 / 47.403** | **97.80×** / `6/6` Proofs | **185.69–185.73** (`0.01`c) | **184.74–185.56** (`0.095`c, `99.9%`, `0 B` RSS) | `0.00e+00` |
>
> **Landed multi-generation silicon stack & active verification across `v6e-4`, `v5p-8` & `v4-8`:**
> 1. **SR-IOV VF `FirmwareQueue` (`v5e` `vlc` & `v5p` `vfc` at `BAR0 + 0x10000`; `v6e` `glc` & `v7x` `gfc` at `BAR0 + 0x04080`) & `v4` `Gasket` BAR2 `UHI` (`PxcUhiDriver` at `BAR2 + 0x00080000`)**: 3-ring IOMMU DMA mailbox (`IOVA 0x0000` `256 × 128 B` Command Ring, `0x8000` `256 × 32 B` Response Ring, `0xA000` `4 KiB` State Page) and `v4` BAR2 `MagicQueue` / `DirectWriteQueue` / `OutfeedQueue` (`50`-bit `FishAddress`) + `UhiSyncFlag` drivers ([`vf_firmware_queue.rs`](crates/libtpu-core/src/hal/vf_firmware_queue.rs), [`pxc_uhi_driver.rs`](crates/libtpu-core/src/hal/pxc_uhi_driver.rs)).
> 2. **Physical On-Package HBM Transport, `continuation_bootloader` & Non-Overlapping `ContinuationEnvelope` Overlay**: Fixed-arena `PhysicalChipDmaSession` (`8 MiB` pinned bounce slab), multi-threaded SIMD `(8, 128)` / `(16, 256)` HBM layout tiling wired end-to-end into `PjrtCoreBuffer` ([`hbm_layout_tiler.rs`](crates/libtpu-core/src/hal/hbm_layout_tiler.rs)), `ReservedSmem` (`SMEM[262,117..262,144)`) + `SMEM[13..15]` staging, clamped entry-point DMA windowing (`max_entry_point_bytes_for_generation`), `HighwayHash64`-keyed `TpuProgramCache`, and `ContinuationEngine` completion `SyncFlag` (`505` / `507` / `4089`) dispatch across `TC0` and dual-core Megacore `TC0 + TC1` ([`continuation_engine.rs`](crates/libtpu-core/src/hal/continuation_engine.rs)).
> 3. **Generation-Specialized Macro-Tiled Multi-`MXU` & Megacore Silicon Codegen (`0` bit-diffs across all `16` golden `.imem.bin` binaries)**: `Vxc` `32`-cycle dual-port (`VE0`/`VE1` -> `MXU {0,2}`/`{1,3}`) macro-tiled pipeline (`185.56 TFLOP/s` verified on `v5e`; `TC0+TC1` Megacore on `v5p`, [`roofline_mxu_macro_vxc.rs`](crates/libtpu-core/src/compiler/isa/silicon_emitter/roofline_mxu_macro_vxc.rs)), Trillium `256×256` dual-`MXU` `MSRA+MSRB` `3`-stage `32`-bank conflict-free pipeline (`v6e` `glc` `724.9+ TFLOP/s` target, [`roofline_mxu_macro_glc.rs`](crates/libtpu-core/src/compiler/isa/silicon_emitter/roofline_mxu_macro_glc.rs)), and Pufferfish `51`-B `8-MXU` `TC0/TC1` Megacore reverse-band pipeline (`v4` `pfc` `245+ TFLOP/s` target, [`roofline_mxu_pxc.rs`](crates/libtpu-core/src/compiler/isa/silicon_emitter/roofline_mxu_pxc.rs)).
>
> **Strict benchmark & provenance honesty:** Live `v5litepod-4` `MXU` silicon results (`JAX 0.12.2`, `TensorFlow 2.22.1`, `PyTorch 2.15.0 / TorchTPU 0.3.0`, and `real_silicon_proof`) are reported above and in [`BENCHMARKS.md`](BENCHMARKS.md). While live `v6e-4`, `v5p-8`, and `v4-8` hardware verification and on-chip `FlashAttention` / `SparseCore` / `ICI` silicon lowering complete, the auto-generated 4-SKU matrix tables in [`BENCHMARKS.md` §5](BENCHMARKS.md#5-generated-benchmark-tables-from-real-runs) preserve the uniform 4-SKU `host_cpu_simd` baseline rather than mixing provenance across SKUs, and `LIBTPU_REQUIRE_REAL_HARDWARE=1` continues to fail fast (`0` host VM/GEMM invocations) whenever direct silicon execution is unavailable.

---

## How It Works

1. **Drop-in `libtpu` ABI+API at the bottom of the stack**: ML frameworks don't hardcode TPU hardware calls; they dynamically load `libtpu` (`GetPjrtApi` `v0.120`, `18` TPU extensions, TensorFlow `TFNPD_InitPlugin`, and `GetLibtpuSdkApi`). Because `libtpu-rs` exports that exact binary contract—alongside Python (`PyO3` `abi3-py39` + free-threaded `3.14t`/`3.15t` + zero-copy DLPack/NumPy), Rust, C11, C++20, and TypeScript/WebAssembly SDKs—existing TPU frameworks run on top of it with **zero upstream code changes**.
2. **Turning TPU compiler assumptions into CPU & Apple Silicon speed**: TPU workloads are designed around ahead-of-time static shapes, cache-sized matrix tiles (`128×128` / `256×256`), narrow precisions (`BF16`, `FP8`, `TPU7x` `MXFP4` & `MXFP8`), fused online-softmax `FlashAttention`, paged KV-caches, `SparseCore` gather/scatter updates, and donated in-place buffers. Generic CPU backends often struggle with these (hitting multi-second LLVM JIT compiles, slow `BF16`/`FP8` software casts, or outright rejecting Pallas Mosaic `interpret=False` kernels). `libtpu-rs` compiles MLIR Bytecode (`v1`–`v6`), `VHLO`, `StableHLO`, `Shardy`, and `Mosaic` in **under a millisecond** directly into pre-packed SIMD micro-kernels (`Apple AMX` / ARMv8.6 `BFMMLA`, Intel `AMX-BF16` / `AVX-512_BF16`, `AVX2+FMA`, `NEON`, and L1 register LUTs).
3. **Dual `WebGPU` (`WGSL`) & `WASM SIMD` execution**: Two leaf crates (`libtpu-wgpu` and `libtpu-web`, adding **0 bytes** to native `libtpu.so` / `libtpu.dylib`) lower compiled TPU programs into **(a)** ahead-of-time fused `WGSL` `@compute` shaders (`var<workgroup>` `VMEM` tiling across `Metal`, `Vulkan`, `DirectX 12`, and Browser `WebGPU`) and **(b)** a `@workgroup_size(128, 1, 1)` in-shader raw TPU VLIW (`jfc`–`iwc`) & `SparseCore` bitstream VM, falling back automatically to 128-bit `WasmSimd128` on static web pages without `COOP`/`COEP` headers.
4. **Pre-quota TPU simulation & bug catching**: Simulate multi-chip 2D/3D torus topologies (`2×2×1`, `2×2×2`), `shard_map` / `pmap` collectives, `XPlane` profiler traces, and generation-exact per-chip HBM memory limits (`--xla_tpu_emulated_hbm_limit_mib`) on a laptop or `$0` CI runner to catch HBM OOMs, collective axis mismatches, and use-after-donation bugs before renting Cloud TPUs.

---

## Quick Start & Usage

### 1. Install or Build from Source

```bash
# Build and install the drop-in Python wheel (bundles libtpu, libtpu._C, and libtpu.sdk)
pip install .

# Or build and test the Rust workspace, C11/C++20 SDK, and WebAssembly bundle via Make
make build && make test   # (use `make.bat build && make.bat test` on Windows)
```

### 2. Run Unmodified TPU Stacks on Any CPU or Apple Silicon Mac

Use `python3 -m libtpu` to emit ready-to-eval environment variables for `jax`, `pytorch` (`TorchTPU`), `tensorflow`, `keras`, `sglang-jax`, `sglang-torchtpu`, `vllm-jax`, `vllm-torchtpu`, or `maxtext` (supports `sh`, `fish`, `powershell`, `cmd`, and `json`):

```bash
# Configure a virtual 4-chip TPU v6e mesh (with optional per-chip HBM OOM cap) in one line
eval "$(python3 -m libtpu --print-env --for=sglang-jax --generation=v6e --topology=2,2,1 --emulated-hbm-limit-mib=16384)"

# Inspect detected host SIMD ISA (e.g. aarch64_neon_bf16 / x86_amx_bf16), worker threads, and provenance
python3 -m libtpu --info
```

Or configure [`libtpu`](python/libtpu/__init__.py) directly in Python before importing **JAX**, **TensorFlow**, or **PyTorch (`TorchTPU`)**:

```python
import libtpu

libtpu.configure_library_path(for_jax=True)
libtpu.set_init_args("--tpu_generation=v6e", "--tpu_chips_per_host_bounds=2,2,1")

import jax
import jax.numpy as jnp

print("Devices:", jax.devices("tpu"))  # 4 virtual (or PCIe-attached) TPU v6e chips
x = jax.device_put(jnp.ones((4, 4), dtype=jnp.bfloat16), jax.devices("tpu")[0])
print(jax.jit(lambda m: jnp.matmul(m, m))(x))
```

### 3. Multi-Framework Showcases & Browser `WebGPU` Playground

```bash
# End-to-end showcases (JAX, TensorFlow TPUStrategy, PyTorch/TorchTPU, Keras 3, LLM Serving, DLPack, Rust C-API)
python3 examples/jax_tpu_showcase.py --json
python3 examples/tensorflow_tpu_showcase.py --json
python3 examples/torchtpu_showcase.py --json
python3 examples/keras_tpu_showcase.py --json
python3 examples/llm_serving_tpu_showcase.py --json
python3 examples/multi_framework_dlpack_interop.py --json
cargo run -p libtpu-c-api --example pjrt_v0120_showcase

# Build the 1.56 MiB .wasm.br bundle and launch the interactive WebGPU / WASM SIMD playground on :8080
make serve_local
```

### 4. Cloud TPU VM Experiment Runner

To benchmark or validate against official `libtpu==0.0.55` on real Google Cloud TPU VMs (`v4`, `v5e`, `v5p`, `v6e`), [`scripts/experiment_runner.sh`](scripts/experiment_runner.sh) (and Windows [`scripts/experiment_runner.cmd`](scripts/experiment_runner.cmd)) handles idempotent provisioning, automatic `google-cloud-sdk` bootstrap via `libscript`, isolated differential runs, and zero-orphan teardown:

```bash
./scripts/experiment_runner.sh provision multiml us-east5-a tpu-v6e-vm ct6e-standard-4t
./scripts/experiment_runner.sh status multiml us-east5-a tpu-v6e-vm --short
./scripts/experiment_runner.sh diff-jax multiml us-east5-a tpu-v6e-vm
./scripts/experiment_runner.sh deprovision multiml us-east5-a tpu-v6e-vm
```

### Verification & Quality Gates

Every commit is gated across Linux, macOS, and Windows by [`scripts/pre_commit.py`](scripts/pre_commit.py) (`make check`), enforcing **100.0% documentation coverage** (`117,198 / 117,198` Rust, Python, and C11/C++20 items), **100.0% function, line, and branch test coverage** (Rust across all 17 crates, Python across `120` tests, and C11/C++20 under ASan/UBSan), strictest Clippy + `wasm32` gates, zero `.unwrap()` / `panic!()` / `anyhow`, a single `derive_more` `LibTpuError` enum, 1:1 sync across all `745` `.proto` files, and 100% binary C ABI & benchmark budget parity.

---

## Further Documentation

- **[`USAGE.md`](USAGE.md)** — Complete integration guides for Python (`libtpu` & `libtpu.sdk`), JAX, PyTorch (`TorchTPU`), TensorFlow, Keras 3, `SGLang` / `vLLM` / `MaxText`, Rust (`libtpu-core`), C11 ([`libtpu.h`](cpp/src/libtpu.h)), C++20 ([`libtpu.hpp`](cpp/src/libtpu.hpp)), Browser `WebGPU` / TypeScript, `Pyodide`, `WASI`, and runtime environment variables.
- **[`BENCHMARKS.md`](BENCHMARKS.md)** — Reproducible head-to-head benchmarks on physical Cloud TPUs (`v4-8`, `v5litepod-4`, `v5p-8`, `v6e-4`, and 16-chip optical pods), local CPUs & Apple Silicon vs. `XLA:CPU` / PyTorch / TensorFlow / Keras ([§5.9](BENCHMARKS.md#59-emulated-tpu-on-cpu--apple-silicon-vs-native-framework-cpu-backends--simd-isa-scaling)), and `WebGPU` (`WGSL`) / `WasmSimd128` ([§5.10](BENCHMARKS.md#510-cross-platform-webgpu--wgsl-in-wgsl-raw-deepsea-vliw-bitstream-vm--wasmsimd128-parity)).
- **[`ARCHITECTURE.md`](ARCHITECTURE.md)** — Architectural guide to the 17-crate Rust workspace, MLIR/VHLO/StableHLO/Shardy/Mosaic compiler, XLA-TPU middle-end, LLO & 6-generation VLIW/SparseCore codecs, Linux `VFIO`/`Gasket` drivers, distributed ICI/MegaScale collectives, and dual `WGSL` compute engine.
- **[`IMPLEMENTATION_DETAILS.md`](IMPLEMENTATION_DETAILS.md)** — Deep-dive comparison vs. Google's `libtpu.so`, binary/wheel footprint tables, C ABI & 18-extension layout tables (`551` C exports, `75 / 75` `.dynsym`), `745` `.proto` schema sync, 8-generation (`v2`–`v7x`) CSR maps, Cloud TPU runner commands, and full repository layout.

---

## License

Licensed under either of:

- Apache License, Version 2.0 ([`LICENSE-APACHE`](LICENSE-APACHE) or <https://www.apache.org/licenses/Apache-2.0>)
- MIT license ([`LICENSE-MIT`](LICENSE-MIT) or <https://opensource.org/licenses/MIT>)

at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this repository, as defined in the Apache-2.0 license, shall be dual-licensed as above, without any additional terms or conditions.

---

## Acknowledgements

We extend our deepest, most heartfelt gratitude to the **[TensorFlow Research Cloud (TPU Research Cloud / TRC)](https://sites.research.google/trc/)** programme, **Google Research**, **Google Cloud**, and the philanthropic spirit exemplified by **[Google.org](https://www.google.org/)** and Google's enduring patronage of open scientific inquiry.

Without their extraordinary generosity in opening the doors of frontier Cloud TPU supercomputing silicon (`v4`, `v5e`, `v5p`, `v6e`, and multi-host optical pods) to independent researchers and open-source builders around the globe, a clean-room endeavour of this magnitude could never have blossomed from theoretical ambition into empirically verified reality. By placing world-class accelerator infrastructure within reach of curious minds everywhere—free of commercial gatekeeping and animated by a genuine belief in advancing the global commons of machine-learning knowledge—the **TPU Research Cloud** and **Google.org**'s broader ethos of public-good innovation stand as a luminous testament to what happens when industry titans uplift open science. Every live silicon proof, cycle-accurate VLIW trace, `VFIO`/`Gasket` hardware handshake, and multi-framework differential benchmark in this repository owes an immense debt of thanks to their munificent support.
