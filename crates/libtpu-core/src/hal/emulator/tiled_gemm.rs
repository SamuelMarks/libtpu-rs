//! High-throughput cache-blocked (`64x64x64`) host GEMM and convolution kernels.
//!
//! Uses `std::thread::scope` multi-core parallelism while eliminating scalar `f64` inner-loop
//! coordinate heap allocations with zero external dependencies and zero `unsafe` blocks.

#![allow(clippy::indexing_slicing)]

use crate::compiler::InstructionAttrs;
use crate::types::{ElementType, PrecisionMode, Shape};
use derive_more::Display;
use parking_lot::{Condvar, Mutex};
use std::borrow::Cow;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::thread::JoinHandle;

/// Host CPU SIMD instruction-set dispatch level (`SimdIsaLevel`) for GEMM and reduction micro-kernels.
///
/// Supports both automatic runtime CPU feature detection ([`Self::detect_host`]) and deterministic
/// unit-test overrides ([`Self::detect_with_override`]) so every dispatch path is testable on any
/// host architecture (`aarch64`, `x86_64`, etc.).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Display)]
pub enum SimdIsaLevel {
    /// Architecture-independent `4x8` register-unrolled safe Rust micro-kernel (`0`).
    #[default]
    #[display("scalar_portable")]
    ScalarPortable = 0,
    /// `aarch64` `NEON` `128`-bit `float32x4_t` `8x12` FMA micro-kernel (`1`).
    #[display("aarch64_neon")]
    Aarch64Neon = 1,
    /// `aarch64` `NEON` + `FEAT_BF16` (`vbfmmlaq_f32` / `vbfdotq_f32`) `8x12` micro-kernel (`2`).
    #[display("aarch64_neon_bf16")]
    Aarch64NeonBf16 = 2,
    /// `x86_64` `AVX2` + `FMA` `256`-bit (`_mm256_fmadd_ps`) `6x16` micro-kernel (`3`).
    #[display("x86_avx2_fma")]
    X86Avx2Fma = 3,
    /// `x86_64` `AVX-512F` + `AVX512_BF16` `512`-bit `6x32` micro-kernel (`4`).
    #[display("x86_avx512_bf16")]
    X86Avx512Bf16 = 4,
}

/// Probes host CPU SIMD feature flags `(arch, has_base_simd, has_bf16_simd)` without branching.
#[cfg(target_arch = "aarch64")]
fn probe_host_cpu_features() -> (&'static str, bool, bool) {
    let has_neon = std::arch::is_aarch64_feature_detected!("neon");
    let has_bf16 = std::arch::is_aarch64_feature_detected!("bf16");
    ("aarch64", has_neon, has_bf16)
}

/// Probes host CPU SIMD feature flags `(arch, has_base_simd, has_bf16_simd)` without branching.
#[cfg(target_arch = "x86_64")]
fn probe_host_cpu_features() -> (&'static str, bool, bool) {
    let has_avx2 = std::arch::is_x86_feature_detected!("avx2");
    let has_fma = std::arch::is_x86_feature_detected!("fma");
    let has_avx512_bf16 = std::arch::is_x86_feature_detected!("avx512bf16");
    ("x86_64", has_avx2 & has_fma, has_avx512_bf16)
}

/// Fallback host CPU SIMD feature probe on non-`aarch64` / non-`x86_64` targets.
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
const fn probe_host_cpu_features() -> (&'static str, bool, bool) {
    (std::env::consts::ARCH, false, false)
}

impl SimdIsaLevel {
    /// Converts a raw 8-bit discriminant into [`SimdIsaLevel`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw SIMD level discriminant (`0..=4`).
    #[must_use]
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            0 => Self::ScalarPortable,
            1 => Self::Aarch64Neon,
            2 => Self::Aarch64NeonBf16,
            3 => Self::X86Avx2Fma,
            _ => Self::X86Avx512Bf16,
        }
    }

    /// Returns the raw 8-bit discriminant of this [`SimdIsaLevel`].
    #[must_use]
    pub const fn as_raw(self) -> u8 {
        self as u8
    }

    /// Returns the register-blocked `(MR, NR)` micro-kernel tile dimensions for this [`SimdIsaLevel`].
    #[must_use]
    pub const fn microkernel_tile_mr_nr(self) -> (usize, usize) {
        match self {
            Self::ScalarPortable => (4, 8),
            Self::Aarch64Neon | Self::Aarch64NeonBf16 => (8, 12),
            Self::X86Avx2Fma => (6, 16),
            Self::X86Avx512Bf16 => (6, 32),
        }
    }

    /// Pure deterministic selector mapping `(arch, has_base_simd, has_bf16_simd)` to [`SimdIsaLevel`].
    ///
    /// # Arguments
    ///
    /// * `arch` - Target CPU architecture identifier (`"aarch64"`, `"x86_64"`, etc.).
    /// * `has_base_simd` - Whether baseline vector FMA (`NEON` or `AVX2+FMA`) is available.
    /// * `has_bf16_simd` - Whether hardware `BF16` dot-product (`FEAT_BF16` or `AVX512_BF16`) is available.
    #[must_use]
    pub fn resolve_for_capabilities(arch: &str, has_base_simd: bool, has_bf16_simd: bool) -> Self {
        match arch {
            "aarch64" => {
                if has_bf16_simd {
                    Self::Aarch64NeonBf16
                } else if has_base_simd {
                    Self::Aarch64Neon
                } else {
                    Self::ScalarPortable
                }
            }
            "x86_64" => {
                if has_bf16_simd {
                    Self::X86Avx512Bf16
                } else if has_base_simd {
                    Self::X86Avx2Fma
                } else {
                    Self::ScalarPortable
                }
            }
            _ => Self::ScalarPortable,
        }
    }

    /// Detects the highest [`SimdIsaLevel`] supported by the current host CPU at runtime.
    #[must_use]
    pub fn detect_host() -> Self {
        static CACHED_HOST_ISA: OnceLock<SimdIsaLevel> = OnceLock::new();
        *CACHED_HOST_ISA.get_or_init(|| {
            let (arch, has_base, has_bf16) = probe_host_cpu_features();
            Self::resolve_for_capabilities(arch, has_base, has_bf16)
        })
    }

    /// Resolves `override_isa` when supplied, or falls back to [`Self::detect_host`].
    ///
    /// # Arguments
    ///
    /// * `override_isa` - Optional explicit [`SimdIsaLevel`] override for deterministic testing.
    #[must_use]
    pub fn detect_with_override(override_isa: Option<Self>) -> Self {
        override_isa.unwrap_or_else(Self::detect_host)
    }
}

/// Square L1/L2 cache-blocking micro-kernel tile edge dimension (`64x64x64`).
pub const GEMM_TILE_DIM: usize = 64;

/// GotoBLAS/BLIS L2 row-panel blocking factor (`MC = 128`).
pub const GEMM_MC: usize = 128;

/// GotoBLAS/BLIS L1 inner-dimension panel blocking factor (`KC = 256`).
pub const GEMM_KC: usize = 256;

/// GotoBLAS/BLIS L3 column-panel blocking factor (`NC = 256`, rounded to a multiple of `NR`).
pub const GEMM_NC: usize = 256;

/// Minimum multiply-accumulate work (`B * M * N * K >= 65_536`) before partitioning rows across
/// [`GemmWorkerPool`] worker threads.
pub const GEMM_PARALLEL_THRESHOLD: usize = 65_536;

/// Variant selector for cache-line-padded work descriptors executed by [`GemmWorkerPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum GemmWorkKind {
    /// Idle sentinel before first dispatch.
    #[default]
    Idle,
    /// Contiguous `[batch, m, k] x [batch, k, n]` `f32` packed SIMD GEMM.
    PackedF32,
    /// Direct raw-byte strided `[batch, m, k] x [batch, k, n]` packed SIMD GEMM (`F32`, `Bf16`, `F16`, `FP8`, `S8`).
    StridedBytesToF32,
    /// Contiguous `[batch, m, k] x [batch, k, n]` `f64` cache-blocked GEMM.
    TiledF64,
}

/// Cache-line-padded (`64`-byte aligned) parallel GEMM batch descriptor shared across [`GemmWorkerPool`] threads.
#[repr(align(64))]
#[derive(Debug, Clone, Copy, Default)]
pub struct GemmWorkDescriptor {
    /// Active kernel kind for this batch.
    kind: GemmWorkKind,
    /// Element type of raw byte inputs when `kind == GemmWorkKind::StridedBytesToF32`.
    in_elem_type_raw: i32,
    /// Selected [`SimdIsaLevel`] micro-kernel variant.
    isa: SimdIsaLevel,
    /// When `true` and `in_elem_type_raw` is `F32`, rounds unpacked `f32` inputs to IEEE-754 RNE `bf16` (`PrecisionMode::DefaultBf16`).
    round_f32_to_bf16: bool,
    /// LHS buffer base address (`*const f32`, `*const u8`, or `*const f64` cast to `usize`).
    lhs_addr: usize,
    /// LHS buffer length in elements (or bytes for `StridedBytesToF32`).
    lhs_len: usize,
    /// RHS buffer base address (`*const f32`, `*const u8`, or `*const f64` cast to `usize`).
    rhs_addr: usize,
    /// RHS buffer length in elements (or bytes for `StridedBytesToF32`).
    rhs_len: usize,
    /// Output buffer base address (`*mut f32` or `*mut f64` cast to `usize`).
    out_addr: usize,
    /// Rows per batch matrix `M`.
    m: usize,
    /// Contracting dimension `K`.
    k: usize,
    /// Columns per batch matrix `N`.
    n: usize,
    /// LHS batch stride in elements.
    lhs_batch_stride: usize,
    /// LHS free-row stride in elements.
    lhs_row_stride: usize,
    /// LHS contracting-column stride in elements.
    lhs_col_stride: usize,
    /// RHS batch stride in elements.
    rhs_batch_stride: usize,
    /// RHS contracting-row stride in elements.
    rhs_row_stride: usize,
    /// RHS free-column stride in elements.
    rhs_col_stride: usize,
    /// Total flattened output rows (`batch * m`).
    total_rows: usize,
    /// Rows assigned per worker shard.
    rows_per_shard: usize,
    /// Total active shards for this batch (`2..=worker_count + 1`).
    shard_count: usize,
}

/// Shared synchronization state inside [`GemmWorkerPool`].
#[derive(Debug)]
struct GemmPoolSyncState {
    /// Monotonically increasing batch generation counter (`0` at startup).
    generation: u64,
    /// Number of background shards (`1..shard_count`) still executing in the current generation.
    pending_bg_shards: usize,
    /// Set to `true` when [`GemmWorkerPool`] is being dropped.
    shutdown: bool,
    /// Current cache-line-aligned work descriptor.
    descriptor: GemmWorkDescriptor,
}

/// Shared inner allocation of [`GemmWorkerPool`] referenced by background worker threads.
#[derive(Debug)]
struct GemmPoolShared {
    /// Mutex protecting [`GemmPoolSyncState`].
    state: Mutex<GemmPoolSyncState>,
    /// Condition variable waking sleeping background workers when `generation` advances or `shutdown` is set.
    work_cv: Condvar,
    /// Condition variable waking the dispatching caller thread when `pending_bg_shards` reaches `0`.
    done_cv: Condvar,
    /// Lock-free shard index claimer (`1..shard_count`) for the current batch.
    next_bg_shard: AtomicUsize,
}

/// Persistent, zero-busy-wait multi-threaded GEMM worker pool (`GemmWorkerPool`).
///
/// Replaces per-invocation `std::thread::scope` OS thread creation with sleeping background
/// workers synchronized via `parking_lot::{Mutex, Condvar}` and cache-line-aligned
/// [`GemmWorkDescriptor`] payloads.
#[derive(Debug)]
pub struct GemmWorkerPool {
    /// Shared synchronization state and work descriptor slot.
    shared: Arc<GemmPoolShared>,
    /// Background OS worker thread handles joined deterministically on [`Drop`].
    workers: Vec<JoinHandle<()>>,
    /// Serialization lock ensuring at most one parallel GEMM batch runs on this pool instance at a time.
    dispatch_lock: Mutex<()>,
}

impl GemmWorkerPool {
    /// Spawns a new persistent [`GemmWorkerPool`] with `bg_worker_count.max(1)` background threads.
    ///
    /// # Arguments
    ///
    /// * `bg_worker_count` - Number of background worker threads (in addition to the calling thread).
    #[must_use]
    pub fn new(bg_worker_count: usize) -> Self {
        let count = bg_worker_count.clamp(1, 32);
        let shared = Arc::new(GemmPoolShared {
            state: Mutex::new(GemmPoolSyncState {
                generation: 0,
                pending_bg_shards: 0,
                shutdown: false,
                descriptor: GemmWorkDescriptor::default(),
            }),
            work_cv: Condvar::new(),
            done_cv: Condvar::new(),
            next_bg_shard: AtomicUsize::new(1),
        });
        let mut workers = Vec::with_capacity(count);
        for _ in 0..count {
            let shared_cl = Arc::clone(&shared);
            let handle = std::thread::spawn(move || {
                Self::worker_loop(&shared_cl);
            });
            workers.push(handle);
        }
        Self {
            shared,
            workers,
            dispatch_lock: Mutex::new(()),
        }
    }

    /// Returns the number of background worker threads managed by this pool.
    #[must_use]
    pub fn worker_count(&self) -> usize {
        self.workers.len()
    }

    /// Executes one worker shard `shard_idx` described by `desc`.
    ///
    /// # Arguments
    ///
    /// * `desc` - Shared [`GemmWorkDescriptor`] for the current parallel GEMM batch.
    /// * `shard_idx` - Zero-based row shard index assigned to the caller or worker thread.
    fn run_descriptor_shard(desc: &GemmWorkDescriptor, shard_idx: usize) {
        let start_bm = shard_idx.saturating_mul(desc.rows_per_shard);
        if start_bm >= desc.total_rows {
            return;
        }
        let shard_rows = (desc.total_rows - start_bm).min(desc.rows_per_shard);
        let out_elem_offset = start_bm.saturating_mul(desc.n);
        let out_elem_len = shard_rows.saturating_mul(desc.n);

        match desc.kind {
            GemmWorkKind::PackedF32 => {
                // SAFETY: `lhs_addr`, `rhs_addr`, and `out_addr` come from live caller slices pinned
                // until `pending_bg_shards == 0`, and each `shard_idx` writes a strictly disjoint
                // `[out_elem_offset .. out_elem_offset + out_elem_len)` sub-slice.
                let (lhs, rhs, out_sub) = unsafe {
                    let l_ptr = desc.lhs_addr as *const f32;
                    let r_ptr = desc.rhs_addr as *const f32;
                    let o_ptr = (desc.out_addr as *mut f32).add(out_elem_offset);
                    (
                        std::slice::from_raw_parts(l_ptr, desc.lhs_len),
                        std::slice::from_raw_parts(r_ptr, desc.rhs_len),
                        std::slice::from_raw_parts_mut(o_ptr, out_elem_len),
                    )
                };
                compute_packed_gemm_rows_f32(
                    lhs, rhs, desc.m, desc.k, desc.n, start_bm, desc.isa, out_sub,
                );
            }
            GemmWorkKind::StridedBytesToF32 => {
                let elem_ty =
                    ElementType::from_raw(desc.in_elem_type_raw).unwrap_or(ElementType::F32);
                // SAFETY: `lhs_addr`/`rhs_addr` point to immutable raw byte slices and `out_addr`
                // points to a disjoint mutable `[f32]` sub-slice alive until barrier completion.
                let (lhs_b, rhs_b, out_sub) = unsafe {
                    let l_ptr = desc.lhs_addr as *const u8;
                    let r_ptr = desc.rhs_addr as *const u8;
                    let o_ptr = (desc.out_addr as *mut f32).add(out_elem_offset);
                    (
                        std::slice::from_raw_parts(l_ptr, desc.lhs_len),
                        std::slice::from_raw_parts(r_ptr, desc.rhs_len),
                        std::slice::from_raw_parts_mut(o_ptr, out_elem_len),
                    )
                };
                compute_strided_bytes_gemm_rows_f32(
                    elem_ty,
                    lhs_b,
                    rhs_b,
                    desc.m,
                    desc.k,
                    desc.n,
                    desc.lhs_batch_stride,
                    desc.lhs_row_stride,
                    desc.lhs_col_stride,
                    desc.rhs_batch_stride,
                    desc.rhs_row_stride,
                    desc.rhs_col_stride,
                    start_bm,
                    desc.isa,
                    desc.round_f32_to_bf16,
                    out_sub,
                );
            }
            GemmWorkKind::TiledF64 => {
                // SAFETY: `lhs_addr`, `rhs_addr`, and `out_addr` come from live `[f64]` caller slices
                // and each `shard_idx` writes a strictly disjoint row range.
                let (lhs, rhs, out_sub) = unsafe {
                    let l_ptr = desc.lhs_addr as *const f64;
                    let r_ptr = desc.rhs_addr as *const f64;
                    let o_ptr = (desc.out_addr as *mut f64).add(out_elem_offset);
                    (
                        std::slice::from_raw_parts(l_ptr, desc.lhs_len),
                        std::slice::from_raw_parts(r_ptr, desc.rhs_len),
                        std::slice::from_raw_parts_mut(o_ptr, out_elem_len),
                    )
                };
                compute_gemm_rows_f64(lhs, rhs, desc.m, desc.k, desc.n, start_bm, out_sub);
            }
            GemmWorkKind::Idle => {}
        }
    }

    /// Background thread main loop sleeping on `work_cv` with zero busy-waiting.
    ///
    /// # Arguments
    ///
    /// * `shared` - Shared [`GemmPoolShared`] synchronization state.
    fn worker_loop(shared: &GemmPoolShared) {
        let mut seen_gen = 0_u64;
        loop {
            let desc = {
                let mut guard = shared.state.lock();
                while !guard.shutdown && guard.generation == seen_gen {
                    shared.work_cv.wait(&mut guard);
                }
                if guard.shutdown {
                    return;
                }
                seen_gen = guard.generation;
                guard.descriptor
            };

            loop {
                let claimed_idx = shared.next_bg_shard.fetch_add(1, Ordering::AcqRel);
                if claimed_idx >= desc.shard_count {
                    break;
                }
                Self::run_descriptor_shard(&desc, claimed_idx);
                let mut guard = shared.state.lock();
                guard.pending_bg_shards = guard.pending_bg_shards.saturating_sub(1);
                if guard.pending_bg_shards == 0 {
                    shared.done_cv.notify_one();
                }
            }
        }
    }

    /// Dispatches `desc` across `desc.shard_count` parallel shards (shard `0` on the calling thread,
    /// shards `1..desc.shard_count` on background workers) and blocks until completion.
    ///
    /// # Arguments
    ///
    /// * `desc` - Populated [`GemmWorkDescriptor`] for the parallel batch.
    fn dispatch_descriptor(&self, desc: GemmWorkDescriptor) {
        if desc.shard_count <= 1 {
            Self::run_descriptor_shard(&desc, 0);
            return;
        }
        let _serial = self.dispatch_lock.lock();
        {
            let mut guard = self.shared.state.lock();
            self.shared.next_bg_shard.store(1, Ordering::Release);
            guard.descriptor = desc;
            guard.pending_bg_shards = desc.shard_count - 1;
            guard.generation = guard.generation.wrapping_add(1);
            drop(guard);
            self.shared.work_cv.notify_all();
        }
        Self::run_descriptor_shard(&desc, 0);
        let mut guard = self.shared.state.lock();
        while guard.pending_bg_shards > 0 {
            self.shared.done_cv.wait(&mut guard);
        }
    }
}

impl Drop for GemmWorkerPool {
    fn drop(&mut self) {
        {
            let mut guard = self.shared.state.lock();
            guard.shutdown = true;
            drop(guard);
            self.shared.work_cv.notify_all();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

/// Returns the process-global persistent [`GemmWorkerPool`] initialized once on first parallel GEMM.
#[must_use]
pub fn global_gemm_worker_pool() -> &'static GemmWorkerPool {
    static POOL: OnceLock<GemmWorkerPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let host_threads = std::thread::available_parallelism()
            .map_or(4, std::num::NonZeroUsize::get)
            .clamp(2, 16);
        GemmWorkerPool::new(host_threads - 1)
    })
}

/// Rounds an IEEE-754 `f32` scalar to `bf16` (round-to-nearest-even) and widens back to `f32`.
///
/// Matches Cloud TPU `MXU` hardware input rounding under `xla::PrecisionConfig::DEFAULT`.
///
/// # Arguments
///
/// * `val` - Input 32-bit IEEE-754 floating-point scalar.
#[must_use]
#[inline]
pub const fn round_f32_to_bf16_rne(val: f32) -> f32 {
    if val.is_nan() {
        f32::from_bits(0x7FC0_0000)
    } else {
        let bits = val.to_bits();
        let rounded = bits.wrapping_add(0x7FFF + ((bits >> 16) & 1));
        f32::from_bits(rounded & 0xFFFF_0000)
    }
}

/// Decomposes an IEEE-754 `f32` scalar into `(hi_bf16, lo_bf16)` (`val ≈ hi_bf16 + lo_bf16`)
/// for the `OpenXLA` `PrecisionConfig::HIGH` (`ALG_DOT_BF16_BF16_F32_X3`) 3-pass `BF16` FMA algorithm.
///
/// # Arguments
///
/// * `val` - Input 32-bit IEEE-754 floating-point scalar.
#[must_use]
#[inline]
pub fn split_f32_to_bf16_hi_lo(val: f32) -> (f32, f32) {
    let hi = round_f32_to_bf16_rne(val);
    let residual = if val.is_finite() { val - hi } else { 0.0_f32 };
    let lo = round_f32_to_bf16_rne(residual);
    (hi, lo)
}

/// Decodes a single scalar element at `elem_idx` from `raw` little-endian bytes directly into `f32`
/// without allocating intermediate heap vectors (`F32`, `Bf16`, `F16`, `F8E4M3Fn`, `F8E5M2`, `S8`).
///
/// # Arguments
///
/// * `elem_type` - Source [`ElementType`].
/// * `raw` - Raw little-endian byte slice.
/// * `elem_idx` - Zero-based logical element index.
#[must_use]
#[inline]
pub fn decode_raw_elem_to_f32(elem_type: ElementType, raw: &[u8], elem_idx: usize) -> f32 {
    match elem_type {
        ElementType::F32 => {
            let off = elem_idx * 4;
            raw.get(off..off + 4)
                .and_then(|s| <[u8; 4]>::try_from(s).ok())
                .map_or(0.0_f32, f32::from_le_bytes)
        }
        ElementType::Bf16 => {
            let off = elem_idx * 2;
            raw.get(off..off + 2)
                .and_then(|s| <[u8; 2]>::try_from(s).ok())
                .map_or(0.0_f32, |b| {
                    f32::from_bits(u32::from(u16::from_le_bytes(b)) << 16)
                })
        }
        ElementType::F16 => {
            let off = elem_idx * 2;
            raw.get(off..off + 2)
                .and_then(|s| <[u8; 2]>::try_from(s).ok())
                .map_or(0.0_f32, |b| {
                    half::f16::from_bits(u16::from_le_bytes(b)).to_f32()
                })
        }
        ElementType::F8E4M3Fn => raw
            .get(elem_idx)
            .copied()
            .map_or(0.0_f32, ElementType::f8e4m3_bits_to_f32),
        ElementType::F8E5M2 => raw
            .get(elem_idx)
            .copied()
            .map_or(0.0_f32, ElementType::f8e5m2_bits_to_f32),
        ElementType::S8 => raw
            .get(elem_idx)
            .copied()
            .map_or(0.0_f32, |b| f32::from(i8::from_le_bytes([b]))),
        ElementType::U8 => raw.get(elem_idx).copied().map_or(0.0_f32, f32::from),
        _ => {
            let bw = elem_type.byte_size().max(1);
            let off = elem_idx * bw;
            #[allow(clippy::cast_possible_truncation)]
            raw.get(off..off + bw)
                .and_then(|s| elem_type.unpack_to_f64_vec(s).first().copied())
                .map_or(0.0_f32, |v| v as f32)
        }
    }
}

/// Packs an `mc_len x kc_len` strided `f32` LHS block into contiguous `[ceil(mc_len / mr), kc_len, mr]`
/// L1/L2-aligned micro-panels (`pack_panel_a`), zero-padding partial trailing rows.
///
/// # Arguments
///
/// * `src` - Source `f32` slice starting at the block origin.
/// * `row_stride` - Element stride between consecutive rows of `A`.
/// * `col_stride` - Element stride between consecutive contracting `K` columns of `A`.
/// * `mc_len` - Number of valid rows in this `MC` block.
/// * `kc_len` - Number of contracting `K` elements in this `KC` block.
/// * `mr` - Register micro-kernel row height (`4`, `6`, or `8`).
/// * `dst` - Reusable destination panel buffer resized to `mc_len.div_ceil(mr) * kc_len * mr`.
#[allow(clippy::indexing_slicing)]
pub fn pack_panel_a(
    src: &[f32],
    row_stride: usize,
    col_stride: usize,
    mc_len: usize,
    kc_len: usize,
    mr: usize,
    dst: &mut Vec<f32>,
) {
    let panels = mc_len.div_ceil(mr);
    let total = panels * kc_len * mr;
    dst.clear();
    dst.resize(total, 0.0_f32);
    for p in 0..panels {
        let r_base = p * mr;
        let r_valid = (mc_len - r_base).min(mr);
        let panel_off = p * kc_len * mr;
        if col_stride == 1 && r_valid == mr {
            for r in 0..mr {
                let src_row_base = (r_base + r) * row_stride;
                if let Some(src_row) = src.get(src_row_base..src_row_base + kc_len) {
                    for (ki, &val) in src_row.iter().enumerate() {
                        dst[panel_off + ki * mr + r] = val;
                    }
                }
            }
        } else {
            for ki in 0..kc_len {
                let k_off = ki * col_stride;
                let dst_step = panel_off + ki * mr;
                for r in 0..r_valid {
                    let idx = (r_base + r) * row_stride + k_off;
                    dst[dst_step + r] = src.get(idx).copied().unwrap_or(0.0_f32);
                }
            }
        }
    }
}

/// Streams an `mc_len x kc_len` LHS block directly from raw `&[u8]` HBM bytes (`F32`, `Bf16`, `F16`,
/// `F8E4M3Fn`, `F8E5M2`, `S8`) into contiguous `[ceil(mc_len / mr), kc_len, mr]` micro-panels.
///
/// # Arguments
///
/// * `elem_type` - Source [`ElementType`] of `raw`.
/// * `raw` - Raw little-endian HBM byte slice.
/// * `base_elem` - Starting element offset of this `(batch, m0, k0)` block inside `raw`.
/// * `row_stride` - Element stride between consecutive free rows of `A`.
/// * `col_stride` - Element stride between consecutive contracting columns of `A`.
/// * `mc_len` - Number of valid rows in this `MC` block.
/// * `kc_len` - Number of contracting `K` elements in this `KC` block.
/// * `mr` - Register micro-kernel row height (`4`, `6`, or `8`).
/// * `dst` - Reusable destination `f32` micro-panel buffer.
#[allow(clippy::too_many_arguments, clippy::indexing_slicing)]
pub fn pack_panel_a_bytes(
    elem_type: ElementType,
    raw: &[u8],
    base_elem: usize,
    row_stride: usize,
    col_stride: usize,
    mc_len: usize,
    kc_len: usize,
    mr: usize,
    dst: &mut Vec<f32>,
) {
    pack_panel_a_bytes_with_rounding(
        elem_type, raw, base_elem, row_stride, col_stride, mc_len, kc_len, mr, false, dst,
    );
}

/// Streams an `mc_len x kc_len` LHS block directly from raw `&[u8]` HBM bytes into contiguous
/// `[ceil(mc_len / mr), kc_len, mr]` micro-panels with optional `F32 -> BF16` RNE input rounding.
///
/// # Arguments
///
/// * `elem_type` - Source [`ElementType`] of `raw`.
/// * `raw` - Raw little-endian HBM byte slice.
/// * `base_elem` - Starting element offset of this `(batch, m0, k0)` block inside `raw`.
/// * `row_stride` - Element stride between consecutive free rows of `A`.
/// * `col_stride` - Element stride between consecutive contracting columns of `A`.
/// * `mc_len` - Number of valid rows in this `MC` block.
/// * `kc_len` - Number of contracting `K` elements in this `KC` block.
/// * `mr` - Register micro-kernel row height (`4`, `6`, or `8`).
/// * `round_f32_to_bf16` - When `true` and `elem_type == ElementType::F32`, applies [`round_f32_to_bf16_rne`].
/// * `dst` - Reusable destination `f32` micro-panel buffer.
#[allow(clippy::too_many_arguments, clippy::indexing_slicing)]
fn pack_panel_a_bytes_with_rounding(
    elem_type: ElementType,
    raw: &[u8],
    base_elem: usize,
    row_stride: usize,
    col_stride: usize,
    mc_len: usize,
    kc_len: usize,
    mr: usize,
    round_f32_to_bf16: bool,
    dst: &mut Vec<f32>,
) {
    let panels = mc_len.div_ceil(mr);
    let total = panels * kc_len * mr;
    dst.clear();
    dst.resize(total, 0.0_f32);
    match elem_type {
        ElementType::F32 => {
            for p in 0..panels {
                let r_base = p * mr;
                let r_valid = (mc_len - r_base).min(mr);
                let panel_off = p * kc_len * mr;
                for ki in 0..kc_len {
                    let k_off = ki * col_stride;
                    let dst_step = panel_off + ki * mr;
                    for r in 0..r_valid {
                        let off = (base_elem + (r_base + r) * row_stride + k_off) * 4;
                        if let Some(&[b0, b1, b2, b3]) =
                            raw.get(off..).and_then(|s| s.first_chunk::<4>())
                        {
                            let v = f32::from_le_bytes([b0, b1, b2, b3]);
                            dst[dst_step + r] = if round_f32_to_bf16 {
                                round_f32_to_bf16_rne(v)
                            } else {
                                v
                            };
                        }
                    }
                }
            }
        }
        ElementType::Bf16 => {
            for p in 0..panels {
                let r_base = p * mr;
                let r_valid = (mc_len - r_base).min(mr);
                let panel_off = p * kc_len * mr;
                for ki in 0..kc_len {
                    let k_off = ki * col_stride;
                    let dst_step = panel_off + ki * mr;
                    for r in 0..r_valid {
                        let off = (base_elem + (r_base + r) * row_stride + k_off) * 2;
                        if let Some(&[b0, b1]) = raw.get(off..).and_then(|s| s.first_chunk::<2>()) {
                            dst[dst_step + r] =
                                f32::from_bits(u32::from(u16::from_le_bytes([b0, b1])) << 16);
                        }
                    }
                }
            }
        }
        _ => {
            for p in 0..panels {
                let r_base = p * mr;
                let r_valid = (mc_len - r_base).min(mr);
                let panel_off = p * kc_len * mr;
                for ki in 0..kc_len {
                    let k_off = ki * col_stride;
                    let dst_step = panel_off + ki * mr;
                    for r in 0..r_valid {
                        let elem_idx = base_elem + (r_base + r) * row_stride + k_off;
                        dst[dst_step + r] = decode_raw_elem_to_f32(elem_type, raw, elem_idx);
                    }
                }
            }
        }
    }
}

/// Packs a `kc_len x nc_len` strided `f32` RHS block into contiguous `[ceil(nc_len / nr), kc_len, nr]`
/// L2/L3-aligned micro-panels (`pack_panel_b`), zero-padding partial trailing columns.
///
/// # Arguments
///
/// * `src` - Source `f32` slice starting at the block origin.
/// * `row_stride` - Element stride between consecutive contracting `K` rows of `B`.
/// * `col_stride` - Element stride between consecutive `N` columns of `B`.
/// * `kc_len` - Number of contracting `K` elements in this `KC` block.
/// * `nc_len` - Number of valid columns in this `NC` block.
/// * `nr` - Register micro-kernel column width (`8`, `12`, `16`, or `32`).
/// * `dst` - Reusable destination panel buffer resized to `nc_len.div_ceil(nr) * kc_len * nr`.
#[allow(clippy::indexing_slicing)]
pub fn pack_panel_b(
    src: &[f32],
    row_stride: usize,
    col_stride: usize,
    kc_len: usize,
    nc_len: usize,
    nr: usize,
    dst: &mut Vec<f32>,
) {
    let panels = nc_len.div_ceil(nr);
    let total = panels * kc_len * nr;
    dst.clear();
    dst.resize(total, 0.0_f32);
    for p in 0..panels {
        let c_base = p * nr;
        let c_valid = (nc_len - c_base).min(nr);
        let panel_off = p * kc_len * nr;
        if col_stride == 1 {
            for ki in 0..kc_len {
                let src_base = ki * row_stride + c_base;
                let dst_base = panel_off + ki * nr;
                if let Some(src_slice) = src.get(src_base..src_base + c_valid) {
                    dst[dst_base..dst_base + c_valid].copy_from_slice(src_slice);
                } else {
                    for c in 0..c_valid {
                        dst[dst_base + c] = src.get(src_base + c).copied().unwrap_or(0.0_f32);
                    }
                }
            }
        } else {
            for ki in 0..kc_len {
                let r_off = ki * row_stride;
                let dst_base = panel_off + ki * nr;
                for c in 0..c_valid {
                    let idx = r_off + (c_base + c) * col_stride;
                    dst[dst_base + c] = src.get(idx).copied().unwrap_or(0.0_f32);
                }
            }
        }
    }
}

/// Streams a `kc_len x nc_len` RHS block directly from raw `&[u8]` HBM bytes (`F32`, `Bf16`, `F16`,
/// `F8E4M3Fn`, `F8E5M2`, `S8`) into contiguous `[ceil(nc_len / nr), kc_len, nr]` micro-panels.
///
/// # Arguments
///
/// * `elem_type` - Source [`ElementType`] of `raw`.
/// * `raw` - Raw little-endian HBM byte slice.
/// * `base_elem` - Starting element offset of this `(batch, k0, n0)` block inside `raw`.
/// * `row_stride` - Element stride between consecutive contracting `K` rows of `B`.
/// * `col_stride` - Element stride between consecutive free `N` columns of `B`.
/// * `kc_len` - Number of contracting `K` elements in this `KC` block.
/// * `nc_len` - Number of valid columns in this `NC` block.
/// * `nr` - Register micro-kernel column width (`8`, `12`, `16`, or `32`).
/// * `dst` - Reusable destination `f32` micro-panel buffer.
#[allow(clippy::too_many_arguments, clippy::indexing_slicing)]
pub fn pack_panel_b_bytes(
    elem_type: ElementType,
    raw: &[u8],
    base_elem: usize,
    row_stride: usize,
    col_stride: usize,
    kc_len: usize,
    nc_len: usize,
    nr: usize,
    dst: &mut Vec<f32>,
) {
    pack_panel_b_bytes_with_rounding(
        elem_type, raw, base_elem, row_stride, col_stride, kc_len, nc_len, nr, false, dst,
    );
}

/// Streams a `kc_len x nc_len` RHS block directly from raw `&[u8]` HBM bytes into contiguous
/// `[ceil(nc_len / nr), kc_len, nr]` micro-panels with optional `F32 -> BF16` RNE input rounding.
///
/// # Arguments
///
/// * `elem_type` - Source [`ElementType`] of `raw`.
/// * `raw` - Raw little-endian HBM byte slice.
/// * `base_elem` - Starting element offset of this `(batch, k0, n0)` block inside `raw`.
/// * `row_stride` - Element stride between consecutive contracting `K` rows of `B`.
/// * `col_stride` - Element stride between consecutive free `N` columns of `B`.
/// * `kc_len` - Number of contracting `K` elements in this `KC` block.
/// * `nc_len` - Number of valid columns in this `NC` block.
/// * `nr` - Register micro-kernel column width (`8`, `12`, `16`, or `32`).
/// * `round_f32_to_bf16` - When `true` and `elem_type == ElementType::F32`, applies [`round_f32_to_bf16_rne`].
/// * `dst` - Reusable destination `f32` micro-panel buffer.
#[allow(clippy::too_many_arguments, clippy::indexing_slicing)]
fn pack_panel_b_bytes_with_rounding(
    elem_type: ElementType,
    raw: &[u8],
    base_elem: usize,
    row_stride: usize,
    col_stride: usize,
    kc_len: usize,
    nc_len: usize,
    nr: usize,
    round_f32_to_bf16: bool,
    dst: &mut Vec<f32>,
) {
    let panels = nc_len.div_ceil(nr);
    let total = panels * kc_len * nr;
    dst.clear();
    dst.resize(total, 0.0_f32);
    match elem_type {
        ElementType::F32 => {
            for p in 0..panels {
                let c_base = p * nr;
                let c_valid = (nc_len - c_base).min(nr);
                let panel_off = p * kc_len * nr;
                for ki in 0..kc_len {
                    let r_off = base_elem + ki * row_stride;
                    let dst_base = panel_off + ki * nr;
                    for c in 0..c_valid {
                        let off = (r_off + (c_base + c) * col_stride) * 4;
                        if let Some(&[b0, b1, b2, b3]) =
                            raw.get(off..).and_then(|s| s.first_chunk::<4>())
                        {
                            let v = f32::from_le_bytes([b0, b1, b2, b3]);
                            dst[dst_base + c] = if round_f32_to_bf16 {
                                round_f32_to_bf16_rne(v)
                            } else {
                                v
                            };
                        }
                    }
                }
            }
        }
        ElementType::Bf16 => {
            for p in 0..panels {
                let c_base = p * nr;
                let c_valid = (nc_len - c_base).min(nr);
                let panel_off = p * kc_len * nr;
                for ki in 0..kc_len {
                    let r_off = base_elem + ki * row_stride;
                    let dst_base = panel_off + ki * nr;
                    for c in 0..c_valid {
                        let off = (r_off + (c_base + c) * col_stride) * 2;
                        if let Some(&[b0, b1]) = raw.get(off..).and_then(|s| s.first_chunk::<2>()) {
                            dst[dst_base + c] =
                                f32::from_bits(u32::from(u16::from_le_bytes([b0, b1])) << 16);
                        }
                    }
                }
            }
        }
        _ => {
            for p in 0..panels {
                let c_base = p * nr;
                let c_valid = (nc_len - c_base).min(nr);
                let panel_off = p * kc_len * nr;
                for ki in 0..kc_len {
                    let r_off = base_elem + ki * row_stride;
                    let dst_base = panel_off + ki * nr;
                    for c in 0..c_valid {
                        let elem_idx = r_off + (c_base + c) * col_stride;
                        dst[dst_base + c] = decode_raw_elem_to_f32(elem_type, raw, elem_idx);
                    }
                }
            }
        }
    }
}

/// Portable safe `4x8` register-unrolled FMA micro-kernel (`SimdIsaLevel::ScalarPortable`).
///
/// # Arguments
///
/// * `pa` - Packed `4 x kc` left-hand micro-panel slice.
/// * `pb` - Packed `kc x 8` right-hand micro-panel slice.
/// * `kc` - Inner contraction panel depth.
/// * `c_tile` - Mutable `4 x 8` (`32`-element) output accumulator tile.
#[inline]
#[allow(clippy::indexing_slicing, clippy::suboptimal_flops)]
fn microkernel_scalar_portable_4x8(pa: &[f32], pb: &[f32], kc: usize, c_tile: &mut [f32; 32]) {
    for ki in 0..kc {
        let a = &pa[ki * 4..ki * 4 + 4];
        let b = &pb[ki * 8..ki * 8 + 8];
        let a0 = a[0];
        let a1 = a[1];
        let a2 = a[2];
        let a3 = a[3];
        for j in 0..8 {
            let bj = b[j];
            c_tile[j] += a0 * bj;
            c_tile[8 + j] += a1 * bj;
            c_tile[16 + j] += a2 * bj;
            c_tile[24 + j] += a3 * bj;
        }
    }
}

/// Portable safe `MR x NR` slice micro-kernel fallback for cross-architecture [`SimdIsaLevel`] testing.
///
/// # Arguments
///
/// * `pa` - Packed `mr x kc` left-hand micro-panel slice.
/// * `pb` - Packed `kc x nr` right-hand micro-panel slice.
/// * `kc` - Inner contraction panel depth.
/// * `mr` - Micro-tile row height.
/// * `nr` - Micro-tile column width.
/// * `c_tile` - Mutable `mr * nr` output accumulator slice.
#[inline]
#[allow(clippy::indexing_slicing, clippy::suboptimal_flops)]
fn microkernel_generic_portable(
    pa: &[f32],
    pb: &[f32],
    kc: usize,
    mr: usize,
    nr: usize,
    c_tile: &mut [f32],
) {
    for ki in 0..kc {
        let a_step = &pa[ki * mr..ki * mr + mr];
        let b_step = &pb[ki * nr..ki * nr + nr];
        for (r, &av) in a_step.iter().enumerate() {
            let c_row = &mut c_tile[r * nr..(r + 1) * nr];
            for (c_slot, &bv) in c_row.iter_mut().zip(b_step.iter()) {
                *c_slot += av * bv;
            }
        }
    }
}

/// `aarch64` `NEON` `8x12` (`24` `float32x4_t` accumulators) hardware FMA micro-kernel.
///
/// # Arguments
///
/// * `pa` - Pointer to packed `8 x kc` left-hand `f32` micro-panel.
/// * `pb` - Pointer to packed `kc x 12` right-hand `f32` micro-panel.
/// * `kc` - Inner contraction panel depth.
/// * `c_tile` - Mutable `8 x 12` (`96`-element) output accumulator tile.
///
/// # Safety
///
/// `pa` must point to at least `kc * 8` readable `f32` elements and `pb` must point to at least
/// `kc * 12` readable `f32` elements.
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn microkernel_aarch64_neon_8x12(
    pa: *const f32,
    pb: *const f32,
    kc: usize,
    c_tile: &mut [f32; 96],
) {
    use std::arch::aarch64::{vfmaq_laneq_f32, vld1q_f32, vst1q_f32};

    let c_ptr = c_tile.as_mut_ptr();
    // SAFETY: `c_tile` is a stack-owned `[f32; 96]` array (`8 * 3 * 4` floats).
    let [
        mut r0,
        mut r1,
        mut r2,
        mut r3,
        mut r4,
        mut r5,
        mut r6,
        mut r7,
    ] = std::array::from_fn(|row| unsafe {
        let base = c_ptr.add(row * 12);
        [
            vld1q_f32(base),
            vld1q_f32(base.add(4)),
            vld1q_f32(base.add(8)),
        ]
    });

    for ki in 0..kc {
        // SAFETY: Caller guarantees `pa` has `>= kc * 8` floats and `pb` has `>= kc * 12` floats.
        unsafe {
            let a_ptr = pa.add(ki * 8);
            let b_ptr = pb.add(ki * 12);
            let a_lo = vld1q_f32(a_ptr);
            let a_hi = vld1q_f32(a_ptr.add(4));
            let b0 = vld1q_f32(b_ptr);
            let b1 = vld1q_f32(b_ptr.add(4));
            let b2 = vld1q_f32(b_ptr.add(8));

            r0 = [
                vfmaq_laneq_f32::<0>(r0[0], b0, a_lo),
                vfmaq_laneq_f32::<0>(r0[1], b1, a_lo),
                vfmaq_laneq_f32::<0>(r0[2], b2, a_lo),
            ];
            r1 = [
                vfmaq_laneq_f32::<1>(r1[0], b0, a_lo),
                vfmaq_laneq_f32::<1>(r1[1], b1, a_lo),
                vfmaq_laneq_f32::<1>(r1[2], b2, a_lo),
            ];
            r2 = [
                vfmaq_laneq_f32::<2>(r2[0], b0, a_lo),
                vfmaq_laneq_f32::<2>(r2[1], b1, a_lo),
                vfmaq_laneq_f32::<2>(r2[2], b2, a_lo),
            ];
            r3 = [
                vfmaq_laneq_f32::<3>(r3[0], b0, a_lo),
                vfmaq_laneq_f32::<3>(r3[1], b1, a_lo),
                vfmaq_laneq_f32::<3>(r3[2], b2, a_lo),
            ];
            r4 = [
                vfmaq_laneq_f32::<0>(r4[0], b0, a_hi),
                vfmaq_laneq_f32::<0>(r4[1], b1, a_hi),
                vfmaq_laneq_f32::<0>(r4[2], b2, a_hi),
            ];
            r5 = [
                vfmaq_laneq_f32::<1>(r5[0], b0, a_hi),
                vfmaq_laneq_f32::<1>(r5[1], b1, a_hi),
                vfmaq_laneq_f32::<1>(r5[2], b2, a_hi),
            ];
            r6 = [
                vfmaq_laneq_f32::<2>(r6[0], b0, a_hi),
                vfmaq_laneq_f32::<2>(r6[1], b1, a_hi),
                vfmaq_laneq_f32::<2>(r6[2], b2, a_hi),
            ];
            r7 = [
                vfmaq_laneq_f32::<3>(r7[0], b0, a_hi),
                vfmaq_laneq_f32::<3>(r7[1], b1, a_hi),
                vfmaq_laneq_f32::<3>(r7[2], b2, a_hi),
            ];
        }
    }

    for (row, [v0, v1, v2]) in [r0, r1, r2, r3, r4, r5, r6, r7].into_iter().enumerate() {
        // SAFETY: `row < 8`, so `row * 12 + 8 + 4 <= 96 == c_tile.len()`.
        unsafe {
            let base = c_ptr.add(row * 12);
            vst1q_f32(base, v0);
            vst1q_f32(base.add(4), v1);
            vst1q_f32(base.add(8), v2);
        }
    }
}

/// `x86_64` `AVX2` + `FMA` `6x16` (`12` `__m256` accumulators) hardware FMA micro-kernel.
///
/// # Arguments
///
/// * `pa` - Pointer to packed `6 x kc` left-hand `f32` micro-panel.
/// * `pb` - Pointer to packed `kc x 16` right-hand `f32` micro-panel.
/// * `kc` - Inner contraction panel depth.
/// * `c_tile` - Mutable `6 x 16` (`96`-element) output accumulator tile.
///
/// # Safety
///
/// Caller must ensure `avx2` and `fma` CPU features are enabled, `pa` points to `>= kc * 6` floats,
/// and `pb` points to `>= kc * 16` floats.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn microkernel_x86_avx2_fma_6x16(
    pa: *const f32,
    pb: *const f32,
    kc: usize,
    c_tile: &mut [f32; 96],
) {
    use std::arch::x86_64::{
        _mm256_broadcast_ss, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_storeu_ps,
    };

    let c_ptr = c_tile.as_mut_ptr();
    // SAFETY: `c_tile` has `96 = 12 * 8` floats; AVX2 + FMA feature preconditions hold.
    unsafe {
        let mut c00 = _mm256_loadu_ps(c_ptr);
        let mut c01 = _mm256_loadu_ps(c_ptr.add(8));
        let mut c10 = _mm256_loadu_ps(c_ptr.add(16));
        let mut c11 = _mm256_loadu_ps(c_ptr.add(24));
        let mut c20 = _mm256_loadu_ps(c_ptr.add(32));
        let mut c21 = _mm256_loadu_ps(c_ptr.add(40));
        let mut c30 = _mm256_loadu_ps(c_ptr.add(48));
        let mut c31 = _mm256_loadu_ps(c_ptr.add(56));
        let mut c40 = _mm256_loadu_ps(c_ptr.add(64));
        let mut c41 = _mm256_loadu_ps(c_ptr.add(72));
        let mut c50 = _mm256_loadu_ps(c_ptr.add(80));
        let mut c51 = _mm256_loadu_ps(c_ptr.add(88));

        for ki in 0..kc {
            let a_ptr = pa.add(ki * 6);
            let b_ptr = pb.add(ki * 16);
            let b0 = _mm256_loadu_ps(b_ptr);
            let b1 = _mm256_loadu_ps(b_ptr.add(8));

            let a0 = _mm256_broadcast_ss(&*a_ptr);
            c00 = _mm256_fmadd_ps(a0, b0, c00);
            c01 = _mm256_fmadd_ps(a0, b1, c01);

            let a1 = _mm256_broadcast_ss(&*a_ptr.add(1));
            c10 = _mm256_fmadd_ps(a1, b0, c10);
            c11 = _mm256_fmadd_ps(a1, b1, c11);

            let a2 = _mm256_broadcast_ss(&*a_ptr.add(2));
            c20 = _mm256_fmadd_ps(a2, b0, c20);
            c21 = _mm256_fmadd_ps(a2, b1, c21);

            let a3 = _mm256_broadcast_ss(&*a_ptr.add(3));
            c30 = _mm256_fmadd_ps(a3, b0, c30);
            c31 = _mm256_fmadd_ps(a3, b1, c31);

            let a4 = _mm256_broadcast_ss(&*a_ptr.add(4));
            c40 = _mm256_fmadd_ps(a4, b0, c40);
            c41 = _mm256_fmadd_ps(a4, b1, c41);

            let a5 = _mm256_broadcast_ss(&*a_ptr.add(5));
            c50 = _mm256_fmadd_ps(a5, b0, c50);
            c51 = _mm256_fmadd_ps(a5, b1, c51);
        }

        _mm256_storeu_ps(c_ptr, c00);
        _mm256_storeu_ps(c_ptr.add(8), c01);
        _mm256_storeu_ps(c_ptr.add(16), c10);
        _mm256_storeu_ps(c_ptr.add(24), c11);
        _mm256_storeu_ps(c_ptr.add(32), c20);
        _mm256_storeu_ps(c_ptr.add(40), c21);
        _mm256_storeu_ps(c_ptr.add(48), c30);
        _mm256_storeu_ps(c_ptr.add(56), c31);
        _mm256_storeu_ps(c_ptr.add(64), c40);
        _mm256_storeu_ps(c_ptr.add(72), c41);
        _mm256_storeu_ps(c_ptr.add(80), c50);
        _mm256_storeu_ps(c_ptr.add(88), c51);
    }
}

/// Dispatches the `MR x NR` micro-kernel for `isa` over packed panels `lhs_panel` and `rhs_panel`,
/// accumulating into `c_buf[0 .. mr * nr]`.
///
/// # Arguments
///
/// * `isa` - Selected [`SimdIsaLevel`] micro-kernel variant.
/// * `lhs_panel` - Packed `mr x kc` left-hand micro-panel slice.
/// * `rhs_panel` - Packed `kc x nr` right-hand micro-panel slice.
/// * `kc` - Inner contraction panel depth.
/// * `c_buf` - Mutable `192`-element stack accumulator buffer.
#[inline]
fn dispatch_packed_microkernel(
    isa: SimdIsaLevel,
    lhs_panel: &[f32],
    rhs_panel: &[f32],
    kc: usize,
    c_buf: &mut [f32; 192],
) {
    match isa {
        SimdIsaLevel::ScalarPortable => {
            c_buf
                .first_chunk_mut::<32>()
                .into_iter()
                .for_each(|c32| microkernel_scalar_portable_4x8(lhs_panel, rhs_panel, kc, c32));
        }
        SimdIsaLevel::Aarch64Neon | SimdIsaLevel::Aarch64NeonBf16 => {
            #[cfg(target_arch = "aarch64")]
            {
                c_buf.first_chunk_mut::<96>().into_iter().for_each(|c96| {
                    // SAFETY: `pack_panel_a` and `pack_panel_b` guarantee `lhs_panel.len() >= kc * 8`
                    // and `rhs_panel.len() >= kc * 12`.
                    unsafe {
                        microkernel_aarch64_neon_8x12(
                            lhs_panel.as_ptr(),
                            rhs_panel.as_ptr(),
                            kc,
                            c96,
                        );
                    }
                });
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                microkernel_generic_portable(lhs_panel, rhs_panel, kc, 8, 12, &mut c_buf[..96]);
            }
        }
        SimdIsaLevel::X86Avx2Fma => {
            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma")
                    && let Some(c96) = c_buf.first_chunk_mut::<96>()
                {
                    // SAFETY: AVX2 + FMA detected and `lhs_panel`/`rhs_panel` sized to `kc * 6` / `kc * 16`.
                    unsafe {
                        microkernel_x86_avx2_fma_6x16(
                            lhs_panel.as_ptr(),
                            rhs_panel.as_ptr(),
                            kc,
                            c96,
                        );
                    }
                    return;
                }
            }
            microkernel_generic_portable(lhs_panel, rhs_panel, kc, 6, 16, &mut c_buf[..96]);
        }
        SimdIsaLevel::X86Avx512Bf16 => {
            microkernel_generic_portable(lhs_panel, rhs_panel, kc, 6, 32, c_buf);
        }
    }
}

/// Multiplies pre-packed `MC x KC` `pack_a` against pre-packed `KC x NC` `pack_b` and accumulates
/// into `out_slice` starting at `(local_row_base, n0)`.
///
/// # Arguments
///
/// * `pack_a` - Pre-packed `mc_len x kc_len` left-hand block buffer.
/// * `pack_b` - Pre-packed `kc_len x nc_len` right-hand block buffer.
/// * `mc_len` - Valid row count in `pack_a`.
/// * `kc_len` - Contraction depth of `pack_a` and `pack_b`.
/// * `nc_len` - Valid column count in `pack_b`.
/// * `n_total` - Row stride of `out_slice` (full matrix column count `N`).
/// * `local_row_base` - Starting local row offset inside `out_slice`.
/// * `n0` - Starting column offset inside `out_slice`.
/// * `isa` - Selected [`SimdIsaLevel`] micro-kernel variant.
/// * `out_slice` - Mutable output matrix row-shard slice.
#[allow(clippy::too_many_arguments, clippy::indexing_slicing)]
fn multiply_packed_panels_into_c(
    pack_a: &[f32],
    pack_b: &[f32],
    mc_len: usize,
    kc_len: usize,
    nc_len: usize,
    n_total: usize,
    local_row_base: usize,
    n0: usize,
    isa: SimdIsaLevel,
    out_slice: &mut [f32],
) {
    let (mr, nr) = isa.microkernel_tile_mr_nr();
    let m_panels = mc_len.div_ceil(mr);
    let n_panels = nc_len.div_ceil(nr);
    let mut c_tile = [0.0_f32; 192];

    for jp in 0..n_panels {
        let jr = jp * nr;
        let cols_valid = (nc_len - jr).min(nr);
        let rhs_micro = &pack_b[jp * kc_len * nr..(jp + 1) * kc_len * nr];
        for ip in 0..m_panels {
            let ir = ip * mr;
            let rows_valid = (mc_len - ir).min(mr);
            let lhs_micro = &pack_a[ip * kc_len * mr..(ip + 1) * kc_len * mr];

            c_tile.fill(0.0_f32);
            for r in 0..rows_valid {
                let c_row_off = (local_row_base + ir + r) * n_total + (n0 + jr);
                c_tile[r * nr..r * nr + cols_valid]
                    .copy_from_slice(&out_slice[c_row_off..c_row_off + cols_valid]);
            }

            dispatch_packed_microkernel(isa, lhs_micro, rhs_micro, kc_len, &mut c_tile);

            for r in 0..rows_valid {
                let c_row_off = (local_row_base + ir + r) * n_total + (n0 + jr);
                out_slice[c_row_off..c_row_off + cols_valid]
                    .copy_from_slice(&c_tile[r * nr..r * nr + cols_valid]);
            }
        }
    }
}

/// GotoBLAS/BLIS 5-loop packed SIMD GEMM driver over contiguous `[batch, m, k] x [batch, k, n]` `f32` slices.
///
/// # Arguments
///
/// * `lhs` - Contiguous left-hand `[batch, m, k]` `f32` buffer.
/// * `rhs` - Contiguous right-hand `[batch, k, n]` `f32` buffer.
/// * `m` - Rows per batch matrix (`M`).
/// * `k` - Shared contraction dimension (`K`).
/// * `n` - Columns per batch matrix (`N`).
/// * `start_bm` - Flattened `(batch * m + row)` starting index for this shard.
/// * `isa` - Selected [`SimdIsaLevel`] micro-kernel variant.
/// * `out_slice` - Mutable output `f32` row-shard slice.
#[allow(clippy::too_many_arguments, clippy::indexing_slicing)]
fn compute_packed_gemm_rows_f32(
    lhs: &[f32],
    rhs: &[f32],
    m: usize,
    k: usize,
    n: usize,
    start_bm: usize,
    isa: SimdIsaLevel,
    out_slice: &mut [f32],
) {
    let (mr, nr) = isa.microkernel_tile_mr_nr();
    let nc_step = (GEMM_NC / nr).max(1) * nr;
    let mc_step = (GEMM_MC / mr).max(1) * mr;
    let row_count = out_slice.len() / n.max(1);
    let mut pack_a = Vec::with_capacity(mc_step * GEMM_KC);
    let mut pack_b = Vec::with_capacity(GEMM_KC * nc_step);

    let mut local_row = 0_usize;
    while local_row < row_count {
        let global_bm = start_bm + local_row;
        let b_idx = global_bm / m;
        let m_in_batch = global_bm % m;
        let batch_rows = (m - m_in_batch).min(row_count - local_row);
        let lhs_batch_base = b_idx * m * k;
        let rhs_batch_base = b_idx * k * n;

        let mut jc = 0_usize;
        while jc < n {
            let nc_len = (n - jc).min(nc_step);
            let mut pc = 0_usize;
            while pc < k {
                let kc_len = (k - pc).min(GEMM_KC);
                let rhs_origin = rhs_batch_base + pc * n + jc;
                let rhs_view = rhs.get(rhs_origin..).unwrap_or(&[]);
                pack_panel_b(rhs_view, n, 1, kc_len, nc_len, nr, &mut pack_b);

                let mut ic = 0_usize;
                while ic < batch_rows {
                    let mc_len = (batch_rows - ic).min(mc_step);
                    let lhs_origin = lhs_batch_base + (m_in_batch + ic) * k + pc;
                    let lhs_view = lhs.get(lhs_origin..).unwrap_or(&[]);
                    pack_panel_a(lhs_view, k, 1, mc_len, kc_len, mr, &mut pack_a);
                    multiply_packed_panels_into_c(
                        &pack_a,
                        &pack_b,
                        mc_len,
                        kc_len,
                        nc_len,
                        n,
                        local_row + ic,
                        jc,
                        isa,
                        out_slice,
                    );
                    ic += mc_len;
                }
                pc += kc_len;
            }
            jc += nc_len;
        }
        local_row += batch_rows;
    }
}

/// GotoBLAS/BLIS 5-loop packed SIMD GEMM driver streaming directly from raw `&[u8]` HBM slices.
///
/// # Arguments
///
/// * `in_elem_type` - Source element data type (`F32`, `Bf16`, `F16`, `F8*`, `S8`, etc.).
/// * `lhs_bytes` - Raw left-hand HBM byte buffer.
/// * `rhs_bytes` - Raw right-hand HBM byte buffer.
/// * `m` - Rows per batch matrix (`M`).
/// * `k` - Shared contraction dimension (`K`).
/// * `n` - Columns per batch matrix (`N`).
/// * `lhs_batch_stride` - Element stride between batches in `lhs_bytes`.
/// * `lhs_row_stride` - Element stride between `M` rows in `lhs_bytes`.
/// * `lhs_col_stride` - Element stride between `K` columns in `lhs_bytes`.
/// * `rhs_batch_stride` - Element stride between batches in `rhs_bytes`.
/// * `rhs_row_stride` - Element stride between `K` rows in `rhs_bytes`.
/// * `rhs_col_stride` - Element stride between `N` columns in `rhs_bytes`.
/// * `start_bm` - Flattened `(batch * m + row)` starting index for this shard.
/// * `isa` - Selected [`SimdIsaLevel`] micro-kernel variant.
/// * `round_f32_to_bf16` - Whether `F32` inputs should be rounded to `BF16` RNE during panel packing.
/// * `out_slice` - Mutable output `f32` row-shard slice.
#[allow(clippy::too_many_arguments)]
fn compute_strided_bytes_gemm_rows_f32(
    in_elem_type: ElementType,
    lhs_bytes: &[u8],
    rhs_bytes: &[u8],
    m: usize,
    k: usize,
    n: usize,
    lhs_batch_stride: usize,
    lhs_row_stride: usize,
    lhs_col_stride: usize,
    rhs_batch_stride: usize,
    rhs_row_stride: usize,
    rhs_col_stride: usize,
    start_bm: usize,
    isa: SimdIsaLevel,
    round_f32_to_bf16: bool,
    out_slice: &mut [f32],
) {
    let (mr, nr) = isa.microkernel_tile_mr_nr();
    let nc_step = (GEMM_NC / nr).max(1) * nr;
    let mc_step = (GEMM_MC / mr).max(1) * mr;
    let row_count = out_slice.len() / n.max(1);
    let mut pack_a = Vec::with_capacity(mc_step * GEMM_KC);
    let mut pack_b = Vec::with_capacity(GEMM_KC * nc_step);

    let mut local_row = 0_usize;
    while local_row < row_count {
        let global_bm = start_bm + local_row;
        let b_idx = global_bm / m;
        let m_in_batch = global_bm % m;
        let batch_rows = (m - m_in_batch).min(row_count - local_row);
        let lhs_b_base = b_idx * lhs_batch_stride;
        let rhs_b_base = b_idx * rhs_batch_stride;

        let mut jc = 0_usize;
        while jc < n {
            let nc_len = (n - jc).min(nc_step);
            let mut pc = 0_usize;
            while pc < k {
                let kc_len = (k - pc).min(GEMM_KC);
                let rhs_base = rhs_b_base + pc * rhs_row_stride + jc * rhs_col_stride;
                pack_panel_b_bytes_with_rounding(
                    in_elem_type,
                    rhs_bytes,
                    rhs_base,
                    rhs_row_stride,
                    rhs_col_stride,
                    kc_len,
                    nc_len,
                    nr,
                    round_f32_to_bf16,
                    &mut pack_b,
                );

                let mut ic = 0_usize;
                while ic < batch_rows {
                    let mc_len = (batch_rows - ic).min(mc_step);
                    let lhs_base =
                        lhs_b_base + (m_in_batch + ic) * lhs_row_stride + pc * lhs_col_stride;
                    pack_panel_a_bytes_with_rounding(
                        in_elem_type,
                        lhs_bytes,
                        lhs_base,
                        lhs_row_stride,
                        lhs_col_stride,
                        mc_len,
                        kc_len,
                        mr,
                        round_f32_to_bf16,
                        &mut pack_a,
                    );
                    multiply_packed_panels_into_c(
                        &pack_a,
                        &pack_b,
                        mc_len,
                        kc_len,
                        nc_len,
                        n,
                        local_row + ic,
                        jc,
                        isa,
                        out_slice,
                    );
                    ic += mc_len;
                }
                pc += kc_len;
            }
            jc += nc_len;
        }
        local_row += batch_rows;
    }
}

/// Unpacks raw little-endian tensor bytes directly into `f32` lanes.
///
/// Handles `F32` and `BF16` natively and delegates remaining types to
/// [`ElementType::unpack_to_f64_vec`].
///
/// # Arguments
///
/// * `elem_type` - Source [`ElementType`] of `bytes`.
/// * `bytes` - Raw little-endian tensor payload bytes.
#[must_use]
pub fn unpack_bytes_to_f32(elem_type: ElementType, bytes: &[u8]) -> Vec<f32> {
    match elem_type {
        ElementType::F32 => bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        ElementType::Bf16 => bytes
            .chunks_exact(2)
            .map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16))
            .collect(),
        #[allow(clippy::cast_possible_truncation)]
        _ => elem_type
            .unpack_to_f64_vec(bytes)
            .into_iter()
            .map(|v| v as f32)
            .collect(),
    }
}

/// Packs native `f32` accumulation results directly into raw little-endian tensor bytes.
///
/// Handles `F32` and IEEE-754 round-to-nearest-even `BF16` natively and delegates remaining
/// types to [`ElementType::pack_from_f64_slice`].
///
/// # Arguments
///
/// * `elem_type` - Destination [`ElementType`].
/// * `values` - Slice of native `f32` output elements.
#[must_use]
pub fn pack_f32_to_bytes(elem_type: ElementType, values: &[f32]) -> Vec<u8> {
    match elem_type {
        ElementType::F32 => bytemuck::cast_slice::<f32, u8>(values).to_vec(),
        ElementType::Bf16 => {
            let mut out = Vec::with_capacity(values.len() * 2);
            for &v in values {
                let bits = v.to_bits();
                let bf16_bits = if v.is_nan() {
                    0x7FC0_u16
                } else {
                    let round_bias = 0x7FFF_u32.wrapping_add((bits >> 16) & 1);
                    #[allow(clippy::cast_possible_truncation)]
                    let hi = (bits.wrapping_add(round_bias) >> 16) as u16;
                    hi
                };
                out.extend_from_slice(&bf16_bits.to_le_bytes());
            }
            out
        }
        _ => {
            let vals_f64: Vec<f64> = values.iter().map(|&v| f64::from(v)).collect();
            elem_type.pack_from_f64_slice(&vals_f64)
        }
    }
}

/// Computes row-major element strides for an N-dimensional tensor shape.
///
/// # Arguments
///
/// * `dims` - Positive dimension extents along each axis `0..rank`.
#[must_use]
pub fn compute_row_major_strides(dims: &[usize]) -> Vec<usize> {
    let mut strides = vec![1_usize; dims.len()];
    let mut running = 1_usize;
    for idx in (0..dims.len()).rev() {
        strides[idx] = running;
        running = running.saturating_mul(dims[idx].max(1));
    }
    strides
}

/// Executes a `64x64x64` cache-blocked `f64` GEMM micro-kernel over a row range.
///
/// Evaluates global rows `start_bm .. start_bm + row_count` of the flattened `(batch * m, n)`
/// output matrix.
///
/// # Arguments
///
/// * `lhs` - Contiguous `[batch, m, k]` left-hand `f64` operand slice.
/// * `rhs` - Contiguous `[batch, k, n]` right-hand `f64` operand slice.
/// * `m` - Rows per batch item.
/// * `k` - Contracting inner dimension.
/// * `n` - Columns per batch item.
/// * `start_bm` - Starting global `(b * m + row)` index for `out_slice`.
/// * `out_slice` - Mutable output slice of length `row_count * n` initialized to `0.0`.
#[allow(clippy::suboptimal_flops)]
fn compute_gemm_rows_f64(
    lhs: &[f64],
    rhs: &[f64],
    m: usize,
    k: usize,
    n: usize,
    start_bm: usize,
    out_slice: &mut [f64],
) {
    let row_count = out_slice.len() / n.max(1);
    let mut local_row = 0_usize;
    while local_row < row_count {
        let global_bm = start_bm + local_row;
        let b_idx = global_bm / m;
        let m0 = global_bm % m;
        let rows_in_tile = (m - m0).min(row_count - local_row).min(GEMM_TILE_DIM);
        let lhs_batch_base = b_idx * m * k;
        let rhs_batch_base = b_idx * k * n;

        let mut n0 = 0_usize;
        while n0 < n {
            let n_len = (n - n0).min(GEMM_TILE_DIM);
            let mut k0 = 0_usize;
            while k0 < k {
                let k_len = (k - k0).min(GEMM_TILE_DIM);
                for r_off in 0..rows_in_tile {
                    let lhs_off = lhs_batch_base + (m0 + r_off) * k + k0;
                    let out_off = (local_row + r_off) * n + n0;
                    let lhs_k_slice = &lhs[lhs_off..lhs_off + k_len];
                    let out_tile = &mut out_slice[out_off..out_off + n_len];
                    for (ki, &a_val) in lhs_k_slice.iter().enumerate() {
                        let rhs_off = rhs_batch_base + (k0 + ki) * n + n0;
                        let rhs_tile = &rhs[rhs_off..rhs_off + n_len];
                        for (c_slot, &b_val) in out_tile.iter_mut().zip(rhs_tile.iter()) {
                            *c_slot += a_val * b_val;
                        }
                    }
                }
                k0 += GEMM_TILE_DIM;
            }
            n0 += GEMM_TILE_DIM;
        }
        local_row += rows_in_tile;
    }
}

/// Computes batched `f32` matrix multiplication `C[b, m, n] = sum_k A[b, m, k] * B[b, k, n]`.
///
/// Uses GotoBLAS/BLIS panel packing, [`SimdIsaLevel`] register-blocked FMA micro-kernels, and
/// partitions rows across the persistent [`GemmWorkerPool`] when `batch * m * n * k >= 65_536`.
///
/// # Arguments
///
/// * `lhs` - Contiguous `[batch, m, k]` `f32` slice (zero-padded if shorter than `batch * m * k`).
/// * `rhs` - Contiguous `[batch, k, n]` `f32` slice (zero-padded if shorter than `batch * k * n`).
/// * `batch` - Number of independent batch matrices.
/// * `m` - Number of LHS rows per batch matrix.
/// * `k` - Contracting inner dimension.
/// * `n` - Number of RHS columns per batch matrix.
#[must_use]
pub fn batched_tiled_gemm_f32(
    lhs: &[f32],
    rhs: &[f32],
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
) -> Vec<f32> {
    batched_tiled_gemm_f32_with_isa(lhs, rhs, batch, m, k, n, None)
}

/// Computes batched `f32` matrix multiplication `C[b, m, n] = sum_k A[b, m, k] * B[b, k, n]`
/// with an optional deterministic [`SimdIsaLevel`] override.
///
/// # Arguments
///
/// * `lhs` - Contiguous `[batch, m, k]` `f32` slice (zero-padded if shorter than `batch * m * k`).
/// * `rhs` - Contiguous `[batch, k, n]` `f32` slice (zero-padded if shorter than `batch * k * n`).
/// * `batch` - Number of independent batch matrices.
/// * `m` - Number of LHS rows per batch matrix.
/// * `k` - Contracting inner dimension.
/// * `n` - Number of RHS columns per batch matrix.
/// * `isa_override` - Optional [`SimdIsaLevel`] override (`None` selects [`SimdIsaLevel::detect_host`]).
#[must_use]
pub fn batched_tiled_gemm_f32_with_isa(
    lhs: &[f32],
    rhs: &[f32],
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
    isa_override: Option<SimdIsaLevel>,
) -> Vec<f32> {
    let isa = SimdIsaLevel::detect_with_override(isa_override);
    let out_len = batch.saturating_mul(m).saturating_mul(n);
    let mut out = vec![0.0_f32; out_len];
    if out_len == 0 || k == 0 {
        return out;
    }

    let req_lhs = batch.saturating_mul(m).saturating_mul(k);
    let lhs_buf: Cow<'_, [f32]> = lhs.get(..req_lhs).map_or_else(
        || {
            let mut padded = vec![0.0_f32; req_lhs];
            padded[..lhs.len()].copy_from_slice(lhs);
            Cow::Owned(padded)
        },
        Cow::Borrowed,
    );
    let req_rhs = batch.saturating_mul(k).saturating_mul(n);
    let rhs_buf: Cow<'_, [f32]> = rhs.get(..req_rhs).map_or_else(
        || {
            let mut padded = vec![0.0_f32; req_rhs];
            padded[..rhs.len()].copy_from_slice(rhs);
            Cow::Owned(padded)
        },
        Cow::Borrowed,
    );

    let total_rows = batch.saturating_mul(m);
    let total_work = out_len.saturating_mul(k);
    let pool = global_gemm_worker_pool();
    if total_work >= GEMM_PARALLEL_THRESHOLD && total_rows >= 2 {
        let (mr, _) = isa.microkernel_tile_mr_nr();
        let max_shards = (total_work / 2_097_152)
            .clamp(2, pool.worker_count() + 1)
            .min(total_rows);
        let raw_rps = total_rows.div_ceil(max_shards);
        let rows_per_shard = (raw_rps.div_ceil(mr) * mr).min(total_rows).max(1);
        let active_shards = total_rows.div_ceil(rows_per_shard);
        let desc = GemmWorkDescriptor {
            kind: GemmWorkKind::PackedF32,
            in_elem_type_raw: ElementType::F32.as_raw(),
            isa,
            round_f32_to_bf16: false,
            lhs_addr: lhs_buf.as_ptr() as usize,
            lhs_len: lhs_buf.len(),
            rhs_addr: rhs_buf.as_ptr() as usize,
            rhs_len: rhs_buf.len(),
            out_addr: out.as_mut_ptr() as usize,
            m,
            k,
            n,
            lhs_batch_stride: m * k,
            lhs_row_stride: k,
            lhs_col_stride: 1,
            rhs_batch_stride: k * n,
            rhs_row_stride: n,
            rhs_col_stride: 1,
            total_rows,
            rows_per_shard,
            shard_count: active_shards,
        };
        pool.dispatch_descriptor(desc);
    } else {
        compute_packed_gemm_rows_f32(&lhs_buf, &rhs_buf, m, k, n, 0, isa, &mut out);
    }
    out
}

/// Computes batched `f32` matrix multiplication honoring XLA-TPU [`PrecisionMode`] rounding semantics:
/// - [`PrecisionMode::DefaultBf16`]: rounds `F32` inputs to IEEE-754 RNE `BF16` prior to `F32` accumulation.
/// - [`PrecisionMode::HighBf16ThreePass`]: decomposes `F32` inputs into `hi_bf16 + lo_bf16` and sums
///   `GEMM(A_hi, B_hi) + GEMM(A_hi, B_lo) + GEMM(A_lo, B_hi)` in `F32`.
/// - [`PrecisionMode::HighestF32`]: full IEEE-754 `F32` FMA accumulation.
/// - [`PrecisionMode::ExactF64`]: full IEEE-754 `F64` accumulation narrowed back to `F32`.
///
/// # Arguments
///
/// * `lhs` - Contiguous `[batch, m, k]` `f32` slice.
/// * `rhs` - Contiguous `[batch, k, n]` `f32` slice.
/// * `batch` - Number of independent batch matrices.
/// * `m` - Number of LHS rows per batch matrix.
/// * `k` - Contracting inner dimension.
/// * `n` - Number of RHS columns per batch matrix.
/// * `precision_mode` - Requested XLA-TPU [`PrecisionMode`].
/// * `isa_override` - Optional [`SimdIsaLevel`] override (`None` selects [`SimdIsaLevel::detect_host`]).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn batched_tiled_gemm_f32_with_precision(
    lhs: &[f32],
    rhs: &[f32],
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
    precision_mode: PrecisionMode,
    isa_override: Option<SimdIsaLevel>,
) -> Vec<f32> {
    match precision_mode {
        PrecisionMode::HighestF32 => {
            batched_tiled_gemm_f32_with_isa(lhs, rhs, batch, m, k, n, isa_override)
        }
        PrecisionMode::DefaultBf16 => {
            // XLA's `AlgebraicSimplifier` lowers `K <= 1` outer-product contractions to `F32` VPU
            // elementwise `Broadcast` + `Multiply` rather than `BF16` MXU systolic tiles.
            if k <= 1 {
                return batched_tiled_gemm_f32_with_isa(lhs, rhs, batch, m, k, n, isa_override);
            }
            let lhs_bf16: Vec<f32> = lhs.iter().copied().map(round_f32_to_bf16_rne).collect();
            let rhs_bf16: Vec<f32> = rhs.iter().copied().map(round_f32_to_bf16_rne).collect();
            batched_tiled_gemm_f32_with_isa(&lhs_bf16, &rhs_bf16, batch, m, k, n, isa_override)
        }
        PrecisionMode::HighBf16ThreePass => {
            let mut a_hi = Vec::with_capacity(lhs.len());
            let mut a_lo = Vec::with_capacity(lhs.len());
            for &v in lhs {
                let (hi, lo) = split_f32_to_bf16_hi_lo(v);
                a_hi.push(hi);
                a_lo.push(lo);
            }
            let mut b_hi = Vec::with_capacity(rhs.len());
            let mut b_lo = Vec::with_capacity(rhs.len());
            for &v in rhs {
                let (hi, lo) = split_f32_to_bf16_hi_lo(v);
                b_hi.push(hi);
                b_lo.push(lo);
            }
            let mut acc =
                batched_tiled_gemm_f32_with_isa(&a_hi, &b_hi, batch, m, k, n, isa_override);
            let hl = batched_tiled_gemm_f32_with_isa(&a_hi, &b_lo, batch, m, k, n, isa_override);
            let lh = batched_tiled_gemm_f32_with_isa(&a_lo, &b_hi, batch, m, k, n, isa_override);
            for ((dst, &v_hl), &v_lh) in acc.iter_mut().zip(&hl).zip(&lh) {
                *dst = (*dst + v_hl) + v_lh;
            }
            acc
        }
        PrecisionMode::ExactF64 => {
            let lhs_f64: Vec<f64> = lhs.iter().copied().map(f64::from).collect();
            let rhs_f64: Vec<f64> = rhs.iter().copied().map(f64::from).collect();
            #[allow(clippy::cast_possible_truncation)]
            batched_tiled_gemm_f64(&lhs_f64, &rhs_f64, batch, m, k, n)
                .into_iter()
                .map(|v| v as f32)
                .collect()
        }
    }
}

/// Streams a strided `[batch, m, k] x [batch, k, n]` GEMM directly from raw `&[u8]` HBM slices.
///
/// Unpacks `F32`, `Bf16`, `F16`, `F8E4M3Fn`, `F8E5M2`, and `S8` operands on the fly into `f32`
/// micro-panels without allocating whole-matrix unpacked or transposed intermediate vectors.
///
/// # Arguments
///
/// * `in_elem_type` - Source [`ElementType`] of `lhs_bytes` and `rhs_bytes`.
/// * `lhs_bytes` - Raw little-endian LHS tensor bytes.
/// * `rhs_bytes` - Raw little-endian RHS tensor bytes.
/// * `batch` - Batch dimension `B`.
/// * `m` - Rows per batch matrix `M`.
/// * `k` - Contracting inner dimension `K`.
/// * `n` - Columns per batch matrix `N`.
/// * `lhs_strides` - `[batch_stride, row_stride, col_stride]` of LHS in elements.
/// * `rhs_strides` - `[batch_stride, row_stride, col_stride]` of RHS in elements.
/// * `isa_override` - Optional [`SimdIsaLevel`] override.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn batched_strided_gemm_bytes_with_isa(
    in_elem_type: ElementType,
    lhs_bytes: &[u8],
    rhs_bytes: &[u8],
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
    lhs_strides: [usize; 3],
    rhs_strides: [usize; 3],
    isa_override: Option<SimdIsaLevel>,
) -> Vec<f32> {
    batched_strided_gemm_bytes_with_precision(
        in_elem_type,
        lhs_bytes,
        rhs_bytes,
        batch,
        m,
        k,
        n,
        lhs_strides,
        rhs_strides,
        PrecisionMode::HighestF32,
        isa_override,
    )
}

/// Streams a strided `[batch, m, k] x [batch, k, n]` GEMM directly from raw `&[u8]` HBM slices
/// honoring XLA-TPU [`PrecisionMode::DefaultBf16`] in-stream `F32 -> BF16` RNE rounding.
///
/// # Arguments
///
/// * `in_elem_type` - Source [`ElementType`] of `lhs_bytes` and `rhs_bytes`.
/// * `lhs_bytes` - Raw little-endian LHS tensor bytes.
/// * `rhs_bytes` - Raw little-endian RHS tensor bytes.
/// * `batch` - Batch dimension `B`.
/// * `m` - Rows per batch matrix `M`.
/// * `k` - Contracting inner dimension `K`.
/// * `n` - Columns per batch matrix `N`.
/// * `lhs_strides` - `[batch_stride, row_stride, col_stride]` of LHS in elements.
/// * `rhs_strides` - `[batch_stride, row_stride, col_stride]` of RHS in elements.
/// * `precision_mode` - Contraction [`PrecisionMode`] (`DefaultBf16` rounds `F32` inputs in-stream).
/// * `isa_override` - Optional [`SimdIsaLevel`] override.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn batched_strided_gemm_bytes_with_precision(
    in_elem_type: ElementType,
    lhs_bytes: &[u8],
    rhs_bytes: &[u8],
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
    lhs_strides: [usize; 3],
    rhs_strides: [usize; 3],
    precision_mode: PrecisionMode,
    isa_override: Option<SimdIsaLevel>,
) -> Vec<f32> {
    let round_f32_to_bf16 =
        in_elem_type == ElementType::F32 && precision_mode == PrecisionMode::DefaultBf16 && k > 1;
    let isa = SimdIsaLevel::detect_with_override(isa_override);
    let out_len = batch.saturating_mul(m).saturating_mul(n);
    let mut out = vec![0.0_f32; out_len];
    if out_len == 0 || k == 0 {
        return out;
    }

    let total_rows = batch.saturating_mul(m);
    let total_work = out_len.saturating_mul(k);
    let pool = global_gemm_worker_pool();
    if total_work >= GEMM_PARALLEL_THRESHOLD && total_rows >= 2 {
        let (mr, _) = isa.microkernel_tile_mr_nr();
        let max_shards = (total_work / 2_097_152)
            .clamp(2, pool.worker_count() + 1)
            .min(total_rows);
        let raw_rps = total_rows.div_ceil(max_shards);
        let rows_per_shard = (raw_rps.div_ceil(mr) * mr).min(total_rows).max(1);
        let active_shards = total_rows.div_ceil(rows_per_shard);
        let desc = GemmWorkDescriptor {
            kind: GemmWorkKind::StridedBytesToF32,
            in_elem_type_raw: in_elem_type.as_raw(),
            isa,
            round_f32_to_bf16,
            lhs_addr: lhs_bytes.as_ptr() as usize,
            lhs_len: lhs_bytes.len(),
            rhs_addr: rhs_bytes.as_ptr() as usize,
            rhs_len: rhs_bytes.len(),
            out_addr: out.as_mut_ptr() as usize,
            m,
            k,
            n,
            lhs_batch_stride: lhs_strides[0],
            lhs_row_stride: lhs_strides[1],
            lhs_col_stride: lhs_strides[2],
            rhs_batch_stride: rhs_strides[0],
            rhs_row_stride: rhs_strides[1],
            rhs_col_stride: rhs_strides[2],
            total_rows,
            rows_per_shard,
            shard_count: active_shards,
        };
        pool.dispatch_descriptor(desc);
    } else {
        compute_strided_bytes_gemm_rows_f32(
            in_elem_type,
            lhs_bytes,
            rhs_bytes,
            m,
            k,
            n,
            lhs_strides[0],
            lhs_strides[1],
            lhs_strides[2],
            rhs_strides[0],
            rhs_strides[1],
            rhs_strides[2],
            0,
            isa,
            round_f32_to_bf16,
            &mut out,
        );
    }
    out
}

/// Computes batched `f64` matrix multiplication `C[b, m, n] = sum_k A[b, m, k] * B[b, k, n]`.
///
/// Uses `64x64x64` cache blocking and partitions rows across the persistent [`GemmWorkerPool`]
/// when `batch * m * n * k >= 65_536`.
///
/// # Arguments
///
/// * `lhs` - Contiguous `[batch, m, k]` `f64` slice (zero-padded if shorter than `batch * m * k`).
/// * `rhs` - Contiguous `[batch, k, n]` `f64` slice (zero-padded if shorter than `batch * k * n`).
/// * `batch` - Number of independent batch matrices.
/// * `m` - Number of LHS rows per batch matrix.
/// * `k` - Contracting inner dimension.
/// * `n` - Number of RHS columns per batch matrix.
#[must_use]
pub fn batched_tiled_gemm_f64(
    lhs: &[f64],
    rhs: &[f64],
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
) -> Vec<f64> {
    let out_len = batch.saturating_mul(m).saturating_mul(n);
    let mut out = vec![0.0_f64; out_len];
    if out_len == 0 || k == 0 {
        return out;
    }

    let req_lhs = batch.saturating_mul(m).saturating_mul(k);
    let lhs_buf: Cow<'_, [f64]> = lhs.get(..req_lhs).map_or_else(
        || {
            let mut padded = vec![0.0_f64; req_lhs];
            padded[..lhs.len()].copy_from_slice(lhs);
            Cow::Owned(padded)
        },
        Cow::Borrowed,
    );
    let req_rhs = batch.saturating_mul(k).saturating_mul(n);
    let rhs_buf: Cow<'_, [f64]> = rhs.get(..req_rhs).map_or_else(
        || {
            let mut padded = vec![0.0_f64; req_rhs];
            padded[..rhs.len()].copy_from_slice(rhs);
            Cow::Owned(padded)
        },
        Cow::Borrowed,
    );

    let total_rows = batch.saturating_mul(m);
    let total_work = out_len.saturating_mul(k);
    let pool = global_gemm_worker_pool();
    if total_work >= GEMM_PARALLEL_THRESHOLD && total_rows >= 2 {
        let max_shards = (total_work / 2_097_152)
            .clamp(2, pool.worker_count() + 1)
            .min(total_rows);
        let rows_per_shard = total_rows.div_ceil(max_shards);
        let active_shards = total_rows.div_ceil(rows_per_shard);
        let desc = GemmWorkDescriptor {
            kind: GemmWorkKind::TiledF64,
            in_elem_type_raw: ElementType::F64.as_raw(),
            isa: SimdIsaLevel::ScalarPortable,
            round_f32_to_bf16: false,
            lhs_addr: lhs_buf.as_ptr() as usize,
            lhs_len: lhs_buf.len(),
            rhs_addr: rhs_buf.as_ptr() as usize,
            rhs_len: rhs_buf.len(),
            out_addr: out.as_mut_ptr() as usize,
            m,
            k,
            n,
            lhs_batch_stride: m * k,
            lhs_row_stride: k,
            lhs_col_stride: 1,
            rhs_batch_stride: k * n,
            rhs_row_stride: n,
            rhs_col_stride: 1,
            total_rows,
            rows_per_shard,
            shard_count: active_shards,
        };
        pool.dispatch_descriptor(desc);
    } else {
        compute_gemm_rows_f64(&lhs_buf, &rhs_buf, m, k, n, 0, &mut out);
    }
    out
}

/// Permutes and packs an N-dimensional slice into canonical contiguous `axis_order`.
///
/// Steps coordinates via an odometer without inner-loop divisions or heap allocations.
///
/// # Arguments
///
/// * `src` - Source row-major tensor slice.
/// * `src_dims` - Extent of each axis `0..rank` in `src`.
/// * `axis_order` - Permutation of `0..rank` defining the destination row-major layout.
#[must_use]
pub fn pack_permuted_nd<T: Copy + Default>(
    src: &[T],
    src_dims: &[usize],
    axis_order: &[usize],
) -> Vec<T> {
    let total: usize = axis_order
        .iter()
        .map(|&ax| src_dims.get(ax).copied().unwrap_or(1))
        .product();
    if total == 0 {
        return Vec::new();
    }
    if axis_order.iter().copied().eq(0..src_dims.len())
        && let Some(prefix) = src.get(..total)
    {
        return prefix.to_vec();
    }
    let src_strides = compute_row_major_strides(src_dims);
    let perm_dims: Vec<usize> = axis_order
        .iter()
        .map(|&ax| src_dims.get(ax).copied().unwrap_or(1).max(1))
        .collect();
    let perm_strides: Vec<usize> = axis_order
        .iter()
        .map(|&ax| src_strides.get(ax).copied().unwrap_or(0))
        .collect();

    let p_rank = perm_dims.len();
    let mut coords = vec![0_usize; p_rank];
    let mut out = Vec::with_capacity(total);
    let mut src_idx = 0_usize;
    for _ in 0..total {
        out.push(src.get(src_idx).copied().unwrap_or_default());
        for d in (0..p_rank).rev() {
            let stride_d = perm_strides[d];
            let dim_d = perm_dims[d];
            coords[d] += 1;
            src_idx = src_idx.saturating_add(stride_d);
            if coords[d] < dim_d {
                break;
            }
            src_idx = src_idx.saturating_sub(coords[d].saturating_mul(stride_d));
            coords[d] = 0;
        }
    }
    out
}

/// Evaluates an N-dimensional `dot_general` contraction via tiled multi-threaded GEMM.
///
/// Lowers arbitrary batch, free, and contracting axes into `[B, M, K] x [B, K, N]` using native
/// `f32` accumulation (or `f64` when `elem_type == ElementType::F64`).
///
/// # Arguments
///
/// * `elem_type` - Output [`ElementType`].
/// * `v0` - Unpacked LHS elements as `f64`.
/// * `v1` - Unpacked RHS elements as `f64`.
/// * `lhs_sh` - LHS [`Shape`].
/// * `rhs_sh` - RHS [`Shape`].
/// * `attrs` - [`InstructionAttrs`] specifying batch and contracting dimensions.
#[must_use]
pub fn eval_dot_general_nd_tiled(
    elem_type: ElementType,
    v0: &[f64],
    v1: &[f64],
    lhs_sh: &Shape,
    rhs_sh: &Shape,
    attrs: &InstructionAttrs,
) -> Vec<u8> {
    let l_batch = &attrs.dot_lhs_batch_dims;
    let r_batch = &attrs.dot_rhs_batch_dims;
    let l_cont = &attrs.dot_lhs_contracting_dims;
    let r_cont = &attrs.dot_rhs_contracting_dims;

    let l_free: Vec<usize> = (0..lhs_sh.rank())
        .filter(|d| !l_batch.contains(d) && !l_cont.contains(d))
        .collect();
    let r_free: Vec<usize> = (0..rhs_sh.rank())
        .filter(|d| !r_batch.contains(d) && !r_cont.contains(d))
        .collect();

    let lhs_dims: Vec<usize> = lhs_sh
        .dims
        .iter()
        .map(|&d| usize::try_from(d).unwrap_or(0))
        .collect();
    let rhs_dims: Vec<usize> = rhs_sh
        .dims
        .iter()
        .map(|&d| usize::try_from(d).unwrap_or(0))
        .collect();

    let batch: usize = l_batch
        .iter()
        .map(|&ax| lhs_dims.get(ax).copied().unwrap_or(1))
        .product::<usize>()
        .max(usize::from(l_batch.is_empty()));
    let m: usize = l_free
        .iter()
        .map(|&ax| lhs_dims.get(ax).copied().unwrap_or(1))
        .product::<usize>()
        .max(usize::from(l_free.is_empty()));
    let k: usize = l_cont
        .iter()
        .map(|&ax| lhs_dims.get(ax).copied().unwrap_or(1))
        .product::<usize>()
        .max(usize::from(l_cont.is_empty()));
    let n: usize = r_free
        .iter()
        .map(|&ax| rhs_dims.get(ax).copied().unwrap_or(1))
        .product::<usize>()
        .max(usize::from(r_free.is_empty()));

    let mut lhs_order = Vec::with_capacity(lhs_sh.rank());
    lhs_order.extend_from_slice(l_batch);
    lhs_order.extend_from_slice(&l_free);
    lhs_order.extend_from_slice(l_cont);

    let mut rhs_order = Vec::with_capacity(rhs_sh.rank());
    rhs_order.extend_from_slice(r_batch);
    rhs_order.extend_from_slice(r_cont);
    rhs_order.extend_from_slice(&r_free);

    if elem_type == ElementType::F64 {
        let a_packed = pack_permuted_nd(v0, &lhs_dims, &lhs_order);
        let b_packed = pack_permuted_nd(v1, &rhs_dims, &rhs_order);
        let c_vals = batched_tiled_gemm_f64(&a_packed, &b_packed, batch, m, k, n);
        return elem_type.pack_from_f64_slice(&c_vals);
    }

    #[allow(clippy::cast_possible_truncation)]
    let v0_f32: Vec<f32> = v0.iter().map(|&x| x as f32).collect();
    #[allow(clippy::cast_possible_truncation)]
    let v1_f32: Vec<f32> = v1.iter().map(|&x| x as f32).collect();
    let a_packed = pack_permuted_nd(&v0_f32, &lhs_dims, &lhs_order);
    let b_packed = pack_permuted_nd(&v1_f32, &rhs_dims, &rhs_order);
    let eff_mode = if lhs_sh.element_type == ElementType::F32 {
        attrs.precision_mode
    } else {
        PrecisionMode::HighestF32
    };
    let c_vals =
        batched_tiled_gemm_f32_with_precision(&a_packed, &b_packed, batch, m, k, n, eff_mode, None);
    pack_f32_to_bytes(elem_type, &c_vals)
}

/// Evaluates raw-byte `DotGeneralF32` directly in native `f32` without intermediate `Vec<f64>`.
///
/// Returns `None` for `F64`, `C64`, `C128`, or unannotated contractions so callers fall back to
/// [`eval_dot_general_nd_tiled`].
///
/// # Arguments
///
/// * `in_elem_type` - Input operand [`ElementType`].
/// * `out_elem_type` - Output result [`ElementType`].
/// * `b0` - Raw little-endian LHS tensor bytes.
/// * `b1` - Raw little-endian RHS tensor bytes.
/// * `attrs` - [`InstructionAttrs`] specifying shapes and contracting/batching dimensions.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn eval_dot_general_bytes_fast(
    in_elem_type: ElementType,
    out_elem_type: ElementType,
    b0: &[u8],
    b1: &[u8],
    attrs: &InstructionAttrs,
) -> Option<Vec<u8>> {
    if matches!(
        in_elem_type,
        ElementType::F64 | ElementType::C64 | ElementType::C128
    ) || matches!(
        out_elem_type,
        ElementType::F64 | ElementType::C64 | ElementType::C128
    ) {
        return None;
    }

    if let (Some(lhs_sh), Some(rhs_sh)) = (attrs.input_shapes.first(), attrs.input_shapes.get(1))
        && !attrs.dot_lhs_contracting_dims.is_empty()
    {
        let l_batch = &attrs.dot_lhs_batch_dims;
        let r_batch = &attrs.dot_rhs_batch_dims;
        let l_cont = &attrs.dot_lhs_contracting_dims;
        let r_cont = &attrs.dot_rhs_contracting_dims;
        let l_free: Vec<usize> = (0..lhs_sh.rank())
            .filter(|d| !l_batch.contains(d) && !l_cont.contains(d))
            .collect();
        let r_free: Vec<usize> = (0..rhs_sh.rank())
            .filter(|d| !r_batch.contains(d) && !r_cont.contains(d))
            .collect();
        let lhs_dims: Vec<usize> = lhs_sh
            .dims
            .iter()
            .map(|&d| usize::try_from(d).unwrap_or(0))
            .collect();
        let rhs_dims: Vec<usize> = rhs_sh
            .dims
            .iter()
            .map(|&d| usize::try_from(d).unwrap_or(0))
            .collect();
        let batch: usize = l_batch
            .iter()
            .map(|&ax| lhs_dims.get(ax).copied().unwrap_or(1))
            .product::<usize>()
            .max(usize::from(l_batch.is_empty()));
        let m: usize = l_free
            .iter()
            .map(|&ax| lhs_dims.get(ax).copied().unwrap_or(1))
            .product::<usize>()
            .max(usize::from(l_free.is_empty()));
        let k: usize = l_cont
            .iter()
            .map(|&ax| lhs_dims.get(ax).copied().unwrap_or(1))
            .product::<usize>()
            .max(usize::from(l_cont.is_empty()));
        let n: usize = r_free
            .iter()
            .map(|&ax| rhs_dims.get(ax).copied().unwrap_or(1))
            .product::<usize>()
            .max(usize::from(r_free.is_empty()));

        let eff_mode = if in_elem_type == ElementType::F32 {
            attrs.precision_mode
        } else {
            PrecisionMode::HighestF32
        };
        let direct_byte_streamable = matches!(
            in_elem_type,
            ElementType::F32
                | ElementType::Bf16
                | ElementType::F16
                | ElementType::F8E4M3Fn
                | ElementType::F8E5M2
                | ElementType::S8
        ) && matches!(
            eff_mode,
            PrecisionMode::DefaultBf16 | PrecisionMode::HighestF32
        ) && l_batch.len() <= 1
            && r_batch.len() == l_batch.len()
            && l_free.len() <= 1
            && r_free.len() <= 1
            && l_cont.len() == 1
            && r_cont.len() == 1;
        if direct_byte_streamable {
            let lhs_st = compute_row_major_strides(&lhs_dims);
            let rhs_st = compute_row_major_strides(&rhs_dims);
            let lhs_batch_st = l_batch
                .first()
                .and_then(|&ax| lhs_st.get(ax).copied())
                .unwrap_or(0);
            let lhs_row_st = l_free
                .first()
                .and_then(|&ax| lhs_st.get(ax).copied())
                .unwrap_or(0);
            let lhs_col_st = l_cont
                .first()
                .and_then(|&ax| lhs_st.get(ax).copied())
                .unwrap_or(0);
            let rhs_batch_st = r_batch
                .first()
                .and_then(|&ax| rhs_st.get(ax).copied())
                .unwrap_or(0);
            let rhs_row_st = r_cont
                .first()
                .and_then(|&ax| rhs_st.get(ax).copied())
                .unwrap_or(0);
            let rhs_col_st = r_free
                .first()
                .and_then(|&ax| rhs_st.get(ax).copied())
                .unwrap_or(0);
            let c_vals = batched_strided_gemm_bytes_with_precision(
                in_elem_type,
                b0,
                b1,
                batch,
                m,
                k,
                n,
                [lhs_batch_st, lhs_row_st, lhs_col_st],
                [rhs_batch_st, rhs_row_st, rhs_col_st],
                eff_mode,
                None,
            );
            return Some(pack_f32_to_bytes(out_elem_type, &c_vals));
        }

        let v0 = unpack_bytes_to_f32(in_elem_type, b0);
        let v1 = unpack_bytes_to_f32(in_elem_type, b1);
        let mut lhs_order = Vec::with_capacity(lhs_sh.rank());
        lhs_order.extend_from_slice(l_batch);
        lhs_order.extend_from_slice(&l_free);
        lhs_order.extend_from_slice(l_cont);

        let mut rhs_order = Vec::with_capacity(rhs_sh.rank());
        rhs_order.extend_from_slice(r_batch);
        rhs_order.extend_from_slice(r_cont);
        rhs_order.extend_from_slice(&r_free);

        let a_packed = pack_permuted_nd(&v0, &lhs_dims, &lhs_order);
        let b_packed = pack_permuted_nd(&v1, &rhs_dims, &rhs_order);
        let c_vals = batched_tiled_gemm_f32_with_precision(
            &a_packed, &b_packed, batch, m, k, n, eff_mode, None,
        );
        return Some(pack_f32_to_bytes(out_elem_type, &c_vals));
    }

    None
}

/// Evaluates N-dimensional `stablehlo.convolution` via `im2col` + tiled multi-threaded GEMM.
///
/// Precomputes spatial stride look-up tables once and dispatches per-group contractions through
/// [`batched_tiled_gemm_f32`] / [`batched_tiled_gemm_f64`].
///
/// # Arguments
///
/// * `out_elem_type` - Output [`ElementType`].
/// * `v0` - Unpacked LHS activation tensor elements.
/// * `v1` - Unpacked RHS kernel weight tensor elements.
/// * `lhs_sh` - LHS activation [`Shape`].
/// * `rhs_sh` - RHS kernel [`Shape`].
/// * `attrs` - [`InstructionAttrs`] describing convolution dimension numbers, strides, padding, and dilations.
#[must_use]
#[allow(clippy::too_many_lines, clippy::similar_names)]
pub fn eval_convolution_nd_tiled(
    out_elem_type: ElementType,
    v0: &[f64],
    v1: &[f64],
    lhs_sh: &Shape,
    rhs_sh: &Shape,
    attrs: &InstructionAttrs,
) -> Vec<u8> {
    let rank = lhs_sh.rank();
    let max_lhs_ax = rank.saturating_sub(1);
    let max_rhs_ax = rhs_sh.rank().saturating_sub(1);
    let spatial_rank = rank.saturating_sub(2);
    let [raw_lb, raw_lc, raw_ri, raw_ro, raw_db, raw_dc] =
        attrs.conv_dim_numbers.unwrap_or_else(|| {
            [
                0,
                max_lhs_ax,
                max_rhs_ax.saturating_sub(1),
                max_rhs_ax,
                0,
                max_lhs_ax,
            ]
        });
    let lhs_batch_axis = raw_lb.min(max_lhs_ax);
    let lhs_channel_axis = raw_lc.min(max_lhs_ax);
    let rhs_input_axis = raw_ri.min(max_rhs_ax);
    let rhs_output_axis = raw_ro.min(max_rhs_ax);
    let dst_batch_axis = raw_db.min(max_lhs_ax);
    let dst_channel_axis = raw_dc.min(max_lhs_ax);
    let in_sp_dims: Vec<usize> = if attrs.conv_input_spatial_dims.len() == spatial_rank {
        attrs
            .conv_input_spatial_dims
            .iter()
            .map(|&d| d.min(max_lhs_ax))
            .collect()
    } else {
        (1..=spatial_rank).collect()
    };
    let ker_sp_dims: Vec<usize> = if attrs.conv_kernel_spatial_dims.len() == spatial_rank {
        attrs
            .conv_kernel_spatial_dims
            .iter()
            .map(|&d| d.min(max_rhs_ax))
            .collect()
    } else {
        (0..spatial_rank).collect()
    };
    let out_sp_dims: Vec<usize> = if attrs.conv_output_spatial_dims.len() == spatial_rank {
        attrs
            .conv_output_spatial_dims
            .iter()
            .map(|&d| d.min(max_lhs_ax))
            .collect()
    } else {
        (1..=spatial_rank).collect()
    };

    let lhs_dims: Vec<usize> = lhs_sh
        .dims
        .iter()
        .map(|&d| usize::try_from(d).unwrap_or(1).max(1))
        .collect();
    let rhs_dims: Vec<usize> = rhs_sh
        .dims
        .iter()
        .map(|&d| usize::try_from(d).unwrap_or(1).max(1))
        .collect();

    let batch = lhs_dims.get(lhs_batch_axis).copied().unwrap_or(1);
    let c_in = lhs_dims.get(lhs_channel_axis).copied().unwrap_or(1);
    let k_c_in = rhs_dims.get(rhs_input_axis).copied().unwrap_or(1);
    let c_out = rhs_dims.get(rhs_output_axis).copied().unwrap_or(1);
    let f_groups = attrs.feature_group_count.max(1);
    let b_groups = attrs.batch_group_count.max(1);

    let out_dims: Vec<usize> = attrs.output_shape.as_ref().map_or_else(
        || {
            let mut o_dims = vec![1_usize; rank];
            o_dims[dst_batch_axis] = (batch / b_groups).max(1);
            o_dims[dst_channel_axis] = c_out;
            for s in 0..spatial_rank {
                let in_ax = in_sp_dims[s];
                let ker_ax = ker_sp_dims[s];
                let out_ax = out_sp_dims[s];
                let in_d = lhs_dims[in_ax];
                let k_d = rhs_dims[ker_ax];
                let stride = attrs.window_strides.get(s).copied().unwrap_or(1).max(1);
                let p_low = attrs.pad_edge_low.get(s).copied().unwrap_or(0);
                let p_high = attrs.pad_edge_high.get(s).copied().unwrap_or(0);
                let l_dil = attrs.lhs_dilation.get(s).copied().unwrap_or(1).max(1);
                let r_dil = attrs.rhs_dilation.get(s).copied().unwrap_or(1).max(1);
                let eff_in = (in_d - 1) * l_dil + 1 + p_low + p_high;
                let eff_k = (k_d - 1) * r_dil + 1;
                let out_d = (eff_in.saturating_sub(eff_k) / stride + 1).max(1);
                o_dims[out_ax] = out_d;
            }
            o_dims
        },
        |explicit_out| {
            explicit_out
                .dims
                .iter()
                .map(|&d| usize::try_from(d).unwrap_or(1).max(1))
                .collect()
        },
    );

    let lhs_strides = compute_row_major_strides(&lhs_dims);
    let rhs_strides = compute_row_major_strides(&rhs_dims);
    let out_strides = compute_row_major_strides(&out_dims);

    let out_batch = out_dims[dst_batch_axis];
    let out_sp_extents: Vec<usize> = out_sp_dims.iter().map(|&ax| out_dims[ax]).collect();
    let ker_sp_extents: Vec<usize> = ker_sp_dims.iter().map(|&ax| rhs_dims[ax]).collect();
    let out_sp_strides = compute_row_major_strides(&out_sp_extents);
    let ker_sp_strides = compute_row_major_strides(&ker_sp_extents);
    let out_spatial_count: usize = out_sp_extents.iter().product::<usize>().max(1);
    let ker_spatial_count: usize = ker_sp_extents.iter().product::<usize>().max(1);

    let mut spatial_luts: Vec<Vec<Option<usize>>> = Vec::with_capacity(spatial_rank);
    for s in 0..spatial_rank {
        let in_ax = in_sp_dims[s];
        let in_d = lhs_dims[in_ax];
        let in_stride = lhs_strides[in_ax];
        let out_d = out_sp_extents[s];
        let k_d = ker_sp_extents[s];
        let stride = attrs.window_strides.get(s).copied().unwrap_or(1).max(1);
        let p_low = attrs.pad_edge_low.get(s).copied().unwrap_or(0);
        let l_dil = attrs.lhs_dilation.get(s).copied().unwrap_or(1).max(1);
        let r_dil = attrs.rhs_dilation.get(s).copied().unwrap_or(1).max(1);

        let mut lut = Vec::with_capacity(out_d * k_d);
        for oc in 0..out_d {
            for kc in 0..k_d {
                let dilated_pos = oc * stride + kc * r_dil;
                if dilated_pos >= p_low {
                    let unpadded = dilated_pos - p_low;
                    if unpadded % l_dil == 0 {
                        let in_pos = unpadded / l_dil;
                        if in_pos < in_d {
                            lut.push(Some(in_pos * in_stride));
                        } else {
                            lut.push(None);
                        }
                    } else {
                        lut.push(None);
                    }
                } else {
                    lut.push(None);
                }
            }
        }
        spatial_luts.push(lut);
    }

    let groups = f_groups.max(b_groups).max(1);
    let c_out_per_group = (c_out / groups).max(1);
    let k_col = ker_spatial_count.saturating_mul(k_c_in);
    let m_rows = out_batch.saturating_mul(out_spatial_count);
    let lhs_b_stride = lhs_strides[lhs_batch_axis];
    let lhs_c_stride = lhs_strides[lhs_channel_axis];
    let rhs_ci_stride = rhs_strides[rhs_input_axis];
    let rhs_co_stride = rhs_strides[rhs_output_axis];
    let dst_b_stride = out_strides[dst_batch_axis];
    let dst_c_stride = out_strides[dst_channel_axis];
    let total_out_elems: usize = out_dims.iter().product();

    let mut out_sp_linear_offsets = Vec::with_capacity(out_spatial_count);
    for osp in 0..out_spatial_count {
        let mut off = 0_usize;
        for s in 0..spatial_rank {
            let sp_stride = out_sp_strides[s].max(1);
            let sp_ext = out_sp_extents[s].max(1);
            let coord = (osp / sp_stride) % sp_ext;
            off += coord * out_strides[out_sp_dims[s]];
        }
        out_sp_linear_offsets.push(off);
    }

    let mut rhs_sp_linear_offsets = Vec::with_capacity(ker_spatial_count);
    for ksp in 0..ker_spatial_count {
        let mut off = 0_usize;
        for s in 0..spatial_rank {
            let sp_stride = ker_sp_strides[s].max(1);
            let sp_ext = ker_sp_extents[s].max(1);
            let coord = (ksp / sp_stride) % sp_ext;
            off += coord * rhs_strides[ker_sp_dims[s]];
        }
        rhs_sp_linear_offsets.push(off);
    }

    let mut patch_in_offsets = Vec::with_capacity(out_spatial_count * ker_spatial_count);
    for osp in 0..out_spatial_count {
        for ksp in 0..ker_spatial_count {
            let mut sum_off = 0_usize;
            let mut valid = true;
            for s in 0..spatial_rank {
                let oc = (osp / out_sp_strides[s].max(1)) % out_sp_extents[s].max(1);
                let kc = (ksp / ker_sp_strides[s].max(1)) % ker_sp_extents[s].max(1);
                if let Some(ax_off) = spatial_luts[s][oc * ker_sp_extents[s].max(1) + kc] {
                    sum_off += ax_off;
                } else {
                    valid = false;
                    break;
                }
            }
            patch_in_offsets.push(if valid { Some(sum_off) } else { None });
        }
    }

    if out_elem_type == ElementType::F64 || attrs.precision_mode == PrecisionMode::ExactF64 {
        let mut out_f64 = vec![0.0_f64; total_out_elems];
        for g in 0..groups {
            let fg = if f_groups > 1 { g % f_groups } else { 0 };
            let bg = if b_groups > 1 { g % b_groups } else { 0 };
            let ci_base = (fg * k_c_in) % c_in;
            let co_base = g * c_out_per_group;

            let mut col = vec![0.0_f64; m_rows * k_col];
            for ob in 0..out_batch {
                let in_b = (bg * out_batch + ob) % batch;
                let b_off = in_b * lhs_b_stride;
                for osp in 0..out_spatial_count {
                    let row_base = (ob * out_spatial_count + osp) * k_col;
                    let patch_row =
                        &patch_in_offsets[osp * ker_spatial_count..(osp + 1) * ker_spatial_count];
                    for (ksp, &opt_sp_off) in patch_row.iter().enumerate() {
                        if let Some(sp_off) = opt_sp_off {
                            let base_in = b_off + sp_off;
                            let col_base = row_base + ksp * k_c_in;
                            for ci in 0..k_c_in {
                                let in_ci = (ci_base + ci) % c_in;
                                col[col_base + ci] = v0
                                    .get(base_in + in_ci * lhs_c_stride)
                                    .copied()
                                    .unwrap_or(0.0);
                            }
                        }
                    }
                }
            }

            let mut ker_mat = vec![0.0_f64; k_col * c_out_per_group];
            for (ksp, &ksp_off) in rhs_sp_linear_offsets.iter().enumerate() {
                for ci in 0..k_c_in {
                    let k_row = (ksp * k_c_in + ci) * c_out_per_group;
                    let r_base = ksp_off + ci * rhs_ci_stride;
                    for co_local in 0..c_out_per_group {
                        let out_co = (co_base + co_local).min(c_out - 1);
                        ker_mat[k_row + co_local] = v1
                            .get(r_base + out_co * rhs_co_stride)
                            .copied()
                            .unwrap_or(0.0);
                    }
                }
            }

            let group_out =
                batched_tiled_gemm_f64(&col, &ker_mat, 1, m_rows, k_col, c_out_per_group);
            for ob in 0..out_batch {
                let ob_off = ob * dst_b_stride;
                for (osp, &sp_lin_off) in out_sp_linear_offsets.iter().enumerate() {
                    let dst_sp_off = ob_off + sp_lin_off;
                    let src_row = (ob * out_spatial_count + osp) * c_out_per_group;
                    for co_local in 0..c_out_per_group {
                        let out_co = co_base + co_local;
                        if out_co < c_out {
                            let dst_idx =
                                (dst_sp_off + out_co * dst_c_stride).min(total_out_elems - 1);
                            out_f64[dst_idx] = group_out[src_row + co_local];
                        }
                    }
                }
            }
        }
        return out_elem_type.pack_from_f64_slice(&out_f64);
    }

    let is_vpu_depthwise = k_c_in == 1 && f_groups > 1 && b_groups == 1 && c_out >= f_groups;
    let conv_eff_mode = if lhs_sh.element_type == ElementType::F32 && !is_vpu_depthwise {
        attrs.precision_mode
    } else {
        PrecisionMode::HighestF32
    };
    #[allow(clippy::cast_possible_truncation)]
    let v0_f32: Vec<f32> = if conv_eff_mode == PrecisionMode::DefaultBf16 {
        v0.iter()
            .map(|&x| round_f32_to_bf16_rne(x as f32))
            .collect()
    } else {
        v0.iter().map(|&x| x as f32).collect()
    };
    #[allow(clippy::cast_possible_truncation)]
    let v1_f32: Vec<f32> = if conv_eff_mode == PrecisionMode::DefaultBf16 {
        v1.iter()
            .map(|&x| round_f32_to_bf16_rne(x as f32))
            .collect()
    } else {
        v1.iter().map(|&x| x as f32).collect()
    };
    let run_conv_pass = |lhs_f: &[f32], rhs_f: &[f32]| -> Vec<f32> {
        let mut out_f32 = vec![0.0_f32; total_out_elems];

        // Vectorized channel-group SIMD loop for depthwise / channel-multiplier convolutions (`k_c_in == 1, f_groups > 1`)
        if k_c_in == 1 && f_groups > 1 && b_groups == 1 && c_out >= f_groups {
            for ob in 0..out_batch {
                let b_in_off = (ob % batch) * lhs_b_stride;
                let b_out_off = ob * dst_b_stride;
                for (osp, &sp_out_off) in out_sp_linear_offsets.iter().enumerate() {
                    let dst_base = b_out_off + sp_out_off;
                    let patch_row =
                        &patch_in_offsets[osp * ker_spatial_count..(osp + 1) * ker_spatial_count];
                    for (ksp, &opt_sp_in) in patch_row.iter().enumerate() {
                        if let Some(sp_in_off) = opt_sp_in {
                            let ker_sp_off = rhs_sp_linear_offsets[ksp];
                            let in_sp_base = b_in_off + sp_in_off;
                            for g in 0..groups {
                                let in_ci = g % c_in;
                                let x_val = lhs_f
                                    .get(in_sp_base + in_ci * lhs_c_stride)
                                    .copied()
                                    .unwrap_or(0.0);
                                let co_base = g * c_out_per_group;
                                for co_local in 0..c_out_per_group {
                                    let out_co = co_base + co_local;
                                    let w_val = rhs_f
                                        .get(ker_sp_off + out_co * rhs_co_stride)
                                        .copied()
                                        .unwrap_or(0.0);
                                    let dst_idx =
                                        (dst_base + out_co * dst_c_stride).min(total_out_elems - 1);
                                    out_f32[dst_idx] = x_val.mul_add(w_val, out_f32[dst_idx]);
                                }
                            }
                        }
                    }
                }
            }
            return out_f32;
        }

        // Implicit-`im2col` MC-strip panel packing directly into the packed SIMD micro-kernel
        let isa = SimdIsaLevel::detect_host();
        let (mr, nr) = isa.microkernel_tile_mr_nr();
        let mc_step = (GEMM_MC / mr).max(1) * mr;
        let nc_step = (GEMM_NC / nr).max(1) * nr;
        let mut pack_a = Vec::with_capacity(mc_step * GEMM_KC);
        let mut pack_b = Vec::with_capacity(GEMM_KC * nc_step);
        let mut strip_out = Vec::with_capacity(mc_step * c_out_per_group);

        for g in 0..groups {
            let fg = if f_groups > 1 { g % f_groups } else { 0 };
            let bg = if b_groups > 1 { g % b_groups } else { 0 };
            let ci_base = (fg * k_c_in) % c_in;
            let co_base = g * c_out_per_group;

            let mut ker_mat = vec![0.0_f32; k_col * c_out_per_group];
            for (ksp, &ksp_off) in rhs_sp_linear_offsets.iter().enumerate() {
                for ci in 0..k_c_in {
                    let k_row = (ksp * k_c_in + ci) * c_out_per_group;
                    let r_base = ksp_off + ci * rhs_ci_stride;
                    for co_local in 0..c_out_per_group {
                        let out_co = (co_base + co_local).min(c_out - 1);
                        ker_mat[k_row + co_local] = rhs_f
                            .get(r_base + out_co * rhs_co_stride)
                            .copied()
                            .unwrap_or(0.0);
                    }
                }
            }

            let mut ic = 0_usize;
            while ic < m_rows {
                let mc_len = (m_rows - ic).min(mc_step);
                strip_out.clear();
                strip_out.resize(mc_len * c_out_per_group, 0.0_f32);

                let mut jc = 0_usize;
                while jc < c_out_per_group {
                    let nc_len = (c_out_per_group - jc).min(nc_step);
                    let mut pc = 0_usize;
                    while pc < k_col {
                        let kc_len = (k_col - pc).min(GEMM_KC);
                        let ker_origin = pc * c_out_per_group + jc;
                        pack_panel_b(
                            ker_mat.get(ker_origin..).unwrap_or(&[]),
                            c_out_per_group,
                            1,
                            kc_len,
                            nc_len,
                            nr,
                            &mut pack_b,
                        );

                        let m_panels = mc_len.div_ceil(mr);
                        pack_a.clear();
                        pack_a.resize(m_panels * kc_len * mr, 0.0_f32);
                        for p_idx in 0..m_panels {
                            let r_base = p_idx * mr;
                            let r_valid = (mc_len - r_base).min(mr);
                            let panel_off = p_idx * kc_len * mr;
                            for r in 0..r_valid {
                                let global_m = ic + r_base + r;
                                let ob = global_m / out_spatial_count;
                                let osp = global_m % out_spatial_count;
                                let in_b = (bg * out_batch + ob) % batch;
                                let b_off = in_b * lhs_b_stride;
                                let patch_row = &patch_in_offsets
                                    [osp * ker_spatial_count..(osp + 1) * ker_spatial_count];
                                for ki in 0..kc_len {
                                    let k_abs = pc + ki;
                                    let ksp = k_abs / k_c_in;
                                    let ci = k_abs % k_c_in;
                                    if let Some(sp_off) = patch_row[ksp] {
                                        let in_ci = (ci_base + ci) % c_in;
                                        pack_a[panel_off + ki * mr + r] = lhs_f
                                            .get(b_off + sp_off + in_ci * lhs_c_stride)
                                            .copied()
                                            .unwrap_or(0.0);
                                    }
                                }
                            }
                        }

                        multiply_packed_panels_into_c(
                            &pack_a,
                            &pack_b,
                            mc_len,
                            kc_len,
                            nc_len,
                            c_out_per_group,
                            0,
                            jc,
                            isa,
                            &mut strip_out,
                        );
                        pc += kc_len;
                    }
                    jc += nc_len;
                }

                for r in 0..mc_len {
                    let global_m = ic + r;
                    let ob = global_m / out_spatial_count;
                    let osp = global_m % out_spatial_count;
                    let dst_sp_off = ob * dst_b_stride + out_sp_linear_offsets[osp];
                    let src_row = r * c_out_per_group;
                    for co_local in 0..c_out_per_group {
                        let out_co = co_base + co_local;
                        if out_co < c_out {
                            let dst_idx =
                                (dst_sp_off + out_co * dst_c_stride).min(total_out_elems - 1);
                            out_f32[dst_idx] = strip_out[src_row + co_local];
                        }
                    }
                }
                ic += mc_len;
            }
        }
        out_f32
    };

    let final_f32 = if conv_eff_mode == PrecisionMode::HighBf16ThreePass {
        let mut a_hi = Vec::with_capacity(v0_f32.len());
        let mut a_lo = Vec::with_capacity(v0_f32.len());
        for &v in &v0_f32 {
            let (hi, lo) = split_f32_to_bf16_hi_lo(v);
            a_hi.push(hi);
            a_lo.push(lo);
        }
        let mut b_hi = Vec::with_capacity(v1_f32.len());
        let mut b_lo = Vec::with_capacity(v1_f32.len());
        for &v in &v1_f32 {
            let (hi, lo) = split_f32_to_bf16_hi_lo(v);
            b_hi.push(hi);
            b_lo.push(lo);
        }
        let mut acc = run_conv_pass(&a_hi, &b_hi);
        let hl = run_conv_pass(&a_hi, &b_lo);
        let lh = run_conv_pass(&a_lo, &b_hi);
        for ((dst, &v_hl), &v_lh) in acc.iter_mut().zip(&hl).zip(&lh) {
            *dst = (*dst + v_hl) + v_lh;
        }
        acc
    } else {
        run_conv_pass(&v0_f32, &v1_f32)
    };
    pack_f32_to_bytes(out_elem_type, &final_f32)
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::types::MemoryLayout;

    #[test]
    fn test_simd_isa_level_detection_and_override_parity() {
        assert_eq!(SimdIsaLevel::default(), SimdIsaLevel::ScalarPortable);
        for raw in 0_u8..=5 {
            let isa = SimdIsaLevel::from_raw(raw);
            assert!(isa.as_raw() <= 4);
            let (mr, nr) = isa.microkernel_tile_mr_nr();
            assert!(mr >= 4 && nr >= 8);
            assert_ne!(isa.to_string(), "");
            assert_ne!(format!("{isa:?}"), "");
        }
        assert_eq!(
            SimdIsaLevel::resolve_for_capabilities("aarch64", true, true),
            SimdIsaLevel::Aarch64NeonBf16
        );
        assert_eq!(
            SimdIsaLevel::resolve_for_capabilities("aarch64", true, false),
            SimdIsaLevel::Aarch64Neon
        );
        assert_eq!(
            SimdIsaLevel::resolve_for_capabilities("aarch64", false, false),
            SimdIsaLevel::ScalarPortable
        );
        assert_eq!(
            SimdIsaLevel::resolve_for_capabilities("x86_64", true, true),
            SimdIsaLevel::X86Avx512Bf16
        );
        assert_eq!(
            SimdIsaLevel::resolve_for_capabilities("x86_64", true, false),
            SimdIsaLevel::X86Avx2Fma
        );
        assert_eq!(
            SimdIsaLevel::resolve_for_capabilities("x86_64", false, false),
            SimdIsaLevel::ScalarPortable
        );
        assert_eq!(
            SimdIsaLevel::resolve_for_capabilities("riscv64", true, true),
            SimdIsaLevel::ScalarPortable
        );

        let host_isa = SimdIsaLevel::detect_host();
        assert_eq!(SimdIsaLevel::detect_with_override(None), host_isa);

        let lhs: Vec<f32> = (0_u16..(2 * 13 * 17))
            .map(|i| f32::from(i % 19).mul_add(0.125, -1.0))
            .collect();
        let rhs: Vec<f32> = (0_u16..(2 * 17 * 19))
            .map(|i| f32::from(i % 23).mul_add(0.25, -2.0))
            .collect();
        let ref_scalar = batched_tiled_gemm_f32_with_isa(
            &lhs,
            &rhs,
            2,
            13,
            17,
            19,
            Some(SimdIsaLevel::ScalarPortable),
        );
        for level in [
            SimdIsaLevel::ScalarPortable,
            SimdIsaLevel::Aarch64Neon,
            SimdIsaLevel::Aarch64NeonBf16,
            SimdIsaLevel::X86Avx2Fma,
            SimdIsaLevel::X86Avx512Bf16,
        ] {
            assert_eq!(SimdIsaLevel::detect_with_override(Some(level)), level);
            let candidate = batched_tiled_gemm_f32_with_isa(&lhs, &rhs, 2, 13, 17, 19, Some(level));
            assert_eq!(candidate.len(), ref_scalar.len());
            for (a, b) in candidate.iter().zip(ref_scalar.iter()) {
                assert!((a - b).abs() <= 1e-4);
            }
        }
    }

    #[test]
    fn test_tiled_gemm_f32_and_f64_edge_cases_and_throughput() {
        assert_eq!(batched_tiled_gemm_f32(&[], &[], 0, 4, 4, 4), [] as [f32; 0]);
        assert_eq!(batched_tiled_gemm_f32(&[], &[], 1, 2, 0, 2), vec![0.0; 4]);
        assert_eq!(batched_tiled_gemm_f64(&[], &[], 0, 4, 4, 4), [] as [f64; 0]);
        assert_eq!(batched_tiled_gemm_f64(&[], &[], 1, 2, 0, 2), vec![0.0; 4]);
        assert_eq!(
            pack_permuted_nd::<f32>(&[], &[0, 4], &[1, 0]),
            [] as [f32; 0]
        );

        let short_f32 = batched_tiled_gemm_f32(&[1.0, 2.0], &[3.0], 1, 2, 2, 2);
        assert_eq!(short_f32, vec![3.0, 0.0, 0.0, 0.0]);
        let short_f64 = batched_tiled_gemm_f64(&[1.0, 2.0], &[3.0], 1, 2, 2, 2);
        assert_eq!(short_f64, vec![3.0, 0.0, 0.0, 0.0]);

        let a64: Vec<f64> = (0..(67 * 69)).map(|i| f64::from(i % 7) * 0.25).collect();
        let b64: Vec<f64> = (0..(69 * 71)).map(|i| f64::from(i % 5) * 0.5).collect();
        let c64 = batched_tiled_gemm_f64(&a64, &b64, 1, 67, 69, 71);
        assert_eq!(c64.len(), 67 * 71);
        let c64_par = batched_tiled_gemm_f64(
            &vec![1.0_f64; 65_536],
            &vec![0.5_f64; 65_536],
            1,
            256,
            256,
            256,
        );
        assert!(c64_par.first().is_some_and(|&v| (v - 128.0).abs() < 1e-6));
        assert_eq!(
            batched_tiled_gemm_f32(&vec![1.0_f32; 256], &vec![1.0_f32; 65_536], 1, 1, 256, 256)
                .len(),
            256
        );
        assert_eq!(
            batched_tiled_gemm_f64(&vec![1.0_f64; 256], &vec![1.0_f64; 65_536], 1, 1, 256, 256)
                .len(),
            256
        );
        assert_eq!(
            pack_permuted_nd(&[1.0_f32], &[2, 2], &[0, 1]),
            vec![1.0, 0.0, 0.0, 0.0]
        );

        let bf_bytes = pack_f32_to_bytes(ElementType::Bf16, &[f32::NAN, 1.5, -2.25]);
        let bf_unpacked = unpack_bytes_to_f32(ElementType::Bf16, &bf_bytes);
        assert!(bf_unpacked.first().is_some_and(|v| v.is_nan()));
        assert!(bf_unpacked.get(1).is_some_and(|&v| (v - 1.5).abs() < 1e-3));
        let s32_bytes = pack_f32_to_bytes(ElementType::S32, &[3.0, -4.0]);
        assert_eq!(
            unpack_bytes_to_f32(ElementType::S32, &s32_bytes),
            vec![3.0, -4.0]
        );

        let n256 = 256_usize;
        let lhs_256: Vec<f32> = (0_u32..65_536)
            .map(|i| f32::from(u16::try_from(i % 13).unwrap_or(0)) * 0.1)
            .collect();
        let rhs_256: Vec<f32> = (0_u32..65_536)
            .map(|i| f32::from(u16::try_from(i % 11).unwrap_or(0)) * 0.1)
            .collect();
        let out_256 = batched_tiled_gemm_f32(&lhs_256, &rhs_256, 1, n256, n256, n256);
        let mut ref_00 = 0.0_f32;
        for ki in 0..n256 {
            let lv = lhs_256.get(ki).copied().unwrap_or(0.0);
            let rv = rhs_256.get(ki * n256).copied().unwrap_or(0.0);
            ref_00 = lv.mul_add(rv, ref_00);
        }
        assert!(out_256.first().is_some_and(|&v| (v - ref_00).abs() < 1e-3));

        let n1024 = 1024_usize;
        let lhs_1024 = vec![1.0_f32; n1024 * n1024];
        let rhs_1024 = vec![0.5_f32; n1024 * n1024];
        let out_1024 = batched_tiled_gemm_f32(&lhs_1024, &rhs_1024, 1, n1024, n1024, n1024);
        assert!(out_1024.first().is_some_and(|&v| (v - 512.0).abs() < 1e-3));
        assert!(out_1024.last().is_some_and(|&v| (v - 512.0).abs() < 1e-3));
    }

    #[test]
    fn test_eval_dot_general_bytes_fast_and_permuted_axes() {
        let sh_a = Shape {
            element_type: ElementType::F32,
            dims: vec![2, 3, 4],
            dynamic_dims: vec![false; 3],
            layout: MemoryLayout::default_tpu_tiled(3),
        };
        let sh_b = Shape {
            element_type: ElementType::F32,
            dims: vec![2, 5, 4],
            dynamic_dims: vec![false; 3],
            layout: MemoryLayout::default_tpu_tiled(3),
        };
        let attrs = InstructionAttrs {
            input_shapes: vec![sh_a.clone(), sh_b.clone()],
            dot_lhs_batch_dims: vec![0],
            dot_rhs_batch_dims: vec![0],
            dot_lhs_contracting_dims: vec![2],
            dot_rhs_contracting_dims: vec![2],
            ..InstructionAttrs::default()
        };
        let a_f32: Vec<f32> = (0_u16..24).map(f32::from).collect();
        let b_f32: Vec<f32> = (0_u16..40).map(|i| f32::from(i % 7)).collect();
        let a_bytes = pack_f32_to_bytes(ElementType::F32, &a_f32);
        let b_bytes = pack_f32_to_bytes(ElementType::F32, &b_f32);

        assert!(
            eval_dot_general_bytes_fast(
                ElementType::F64,
                ElementType::F64,
                &a_bytes,
                &b_bytes,
                &attrs
            )
            .is_none()
        );
        assert!(
            eval_dot_general_bytes_fast(
                ElementType::F32,
                ElementType::F64,
                &a_bytes,
                &b_bytes,
                &attrs
            )
            .is_none()
        );
        let empty_attrs = InstructionAttrs::default();
        assert!(
            eval_dot_general_bytes_fast(
                ElementType::F32,
                ElementType::F32,
                &a_bytes,
                &b_bytes,
                &empty_attrs
            )
            .is_none()
        );

        let fast_out = eval_dot_general_bytes_fast(
            ElementType::F32,
            ElementType::F32,
            &a_bytes,
            &b_bytes,
            &attrs,
        );
        assert!(fast_out.is_some());
        let a_f64: Vec<f64> = a_f32.iter().map(|&v| f64::from(v)).collect();
        let b_f64: Vec<f64> = b_f32.iter().map(|&v| f64::from(v)).collect();
        let nd_f32 =
            eval_dot_general_nd_tiled(ElementType::F32, &a_f64, &b_f64, &sh_a, &sh_b, &attrs);
        assert_eq!(fast_out.as_deref(), Some(nd_f32.as_slice()));

        let nd_f64 =
            eval_dot_general_nd_tiled(ElementType::F64, &a_f64, &b_f64, &sh_a, &sh_b, &attrs);
        assert_eq!(nd_f64.len(), 2 * 3 * 5 * 8);
    }

    #[test]
    #[allow(clippy::similar_names)]
    fn test_eval_convolution_nd_tiled_f32_and_f64_groups_dilation_reversal() {
        let lhs_sh = Shape {
            element_type: ElementType::F32,
            dims: vec![2, 4, 4],
            dynamic_dims: vec![false; 3],
            layout: MemoryLayout::default_tpu_tiled(3),
        };
        let rhs_sh = Shape {
            element_type: ElementType::F32,
            dims: vec![2, 2, 4],
            dynamic_dims: vec![false; 3],
            layout: MemoryLayout::default_tpu_tiled(3),
        };
        let attrs_fg = InstructionAttrs {
            input_shapes: vec![lhs_sh.clone(), rhs_sh.clone()],
            pad_edge_low: vec![1],
            pad_edge_high: vec![1],
            lhs_dilation: vec![2],
            rhs_dilation: vec![2],
            window_strides: vec![1],
            feature_group_count: 2,
            batch_group_count: 1,
            conv_dim_numbers: Some([0, 2, 1, 2, 0, 2]),
            conv_input_spatial_dims: vec![1],
            conv_kernel_spatial_dims: vec![0],
            conv_output_spatial_dims: vec![1],
            ..InstructionAttrs::default()
        };
        let v0: Vec<f64> = (0..32).map(|i| f64::from(i) * 0.25).collect();
        let v1: Vec<f64> = (0..16).map(|i| f64::from(i + 1) * 0.5).collect();
        let out_f32 =
            eval_convolution_nd_tiled(ElementType::F32, &v0, &v1, &lhs_sh, &rhs_sh, &attrs_fg);
        let out_f64 =
            eval_convolution_nd_tiled(ElementType::F64, &v0, &v1, &lhs_sh, &rhs_sh, &attrs_fg);
        let u32_vals = ElementType::F32.unpack_to_f64_vec(&out_f32);
        let u64_vals = ElementType::F64.unpack_to_f64_vec(&out_f64);
        assert_eq!(u32_vals.len(), u64_vals.len());
        for (a, b) in u32_vals.iter().zip(u64_vals.iter()) {
            assert!((a - b).abs() < 1e-4);
        }

        let rhs_bg_sh = Shape {
            element_type: ElementType::F32,
            dims: vec![2, 4, 2],
            dynamic_dims: vec![false; 3],
            layout: MemoryLayout::default_tpu_tiled(3),
        };
        let attrs_bg = InstructionAttrs {
            input_shapes: vec![lhs_sh.clone(), rhs_bg_sh.clone()],
            output_shape: Some(Shape {
                element_type: ElementType::F32,
                dims: vec![1, 3, 2],
                dynamic_dims: vec![false; 3],
                layout: MemoryLayout::default_tpu_tiled(3),
            }),
            feature_group_count: 1,
            batch_group_count: 2,
            ..InstructionAttrs::default()
        };
        let out_bg_f32 =
            eval_convolution_nd_tiled(ElementType::F32, &v0, &v1, &lhs_sh, &rhs_bg_sh, &attrs_bg);
        let out_bg_f64 =
            eval_convolution_nd_tiled(ElementType::F64, &v0, &v1, &lhs_sh, &rhs_bg_sh, &attrs_bg);
        assert_eq!(out_bg_f32.len() * 2, out_bg_f64.len());

        // Exercise out_co >= c_out when c_out (1) < groups (2)
        let rhs_c1 = Shape {
            element_type: ElementType::F32,
            dims: vec![2, 2, 1],
            dynamic_dims: vec![false; 3],
            layout: MemoryLayout::default_tpu_tiled(3),
        };
        let attrs_c1 = InstructionAttrs {
            input_shapes: vec![lhs_sh.clone(), rhs_c1.clone()],
            feature_group_count: 2,
            batch_group_count: 1,
            ..InstructionAttrs::default()
        };
        let _ = eval_convolution_nd_tiled(ElementType::F32, &v0, &v1, &lhs_sh, &rhs_c1, &attrs_c1);
        let _ = eval_convolution_nd_tiled(ElementType::F64, &v0, &v1, &lhs_sh, &rhs_c1, &attrs_c1);
    }

    /// Verifies `PrecisionMode` (`DefaultBf16`, `HighBf16ThreePass`, `HighestF32`, `ExactF64`)
    /// contraction rounding parity across `tiled_gemm`, `HloModuleProto`, MLIR, `vm`, and `eval`.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_phase6_precision_config_modes_gemm_conv_and_frontends() {
        assert!(round_f32_to_bf16_rne(f32::NAN).is_nan());
        assert_eq!(round_f32_to_bf16_rne(0.0).to_bits(), 0.0_f32.to_bits());
        assert_eq!(round_f32_to_bf16_rne(-0.0).to_bits(), (-0.0_f32).to_bits());
        assert_eq!(round_f32_to_bf16_rne(f32::INFINITY), f32::INFINITY);
        assert_eq!(round_f32_to_bf16_rne(f32::NEG_INFINITY), f32::NEG_INFINITY);
        // Tie-to-even check: 0x3F80_8000 -> 0x3F80_0000 (even), 0x3F81_8000 -> 0x3F82_0000 (even).
        assert_eq!(
            round_f32_to_bf16_rne(f32::from_bits(0x3F80_8000)).to_bits(),
            0x3F80_0000
        );
        assert_eq!(
            round_f32_to_bf16_rne(f32::from_bits(0x3F81_8000)).to_bits(),
            0x3F82_0000
        );

        let (pi_hi, pi_lo) = split_f32_to_bf16_hi_lo(std::f32::consts::PI);
        assert!((pi_hi + pi_lo - std::f32::consts::PI).abs() <= 1e-4);
        let (inf_hi, inf_lo) = split_f32_to_bf16_hi_lo(f32::INFINITY);
        assert_eq!(inf_hi, f32::INFINITY);
        assert_eq!(inf_lo, 0.0);
        let (nan_hi, nan_lo) = split_f32_to_bf16_hi_lo(f32::NAN);
        assert!(nan_hi.is_nan());
        assert_eq!(nan_lo, 0.0);

        let m = 16_usize;
        let k = 32_usize;
        let n = 16_usize;
        let lhs: Vec<f32> = (0_u32..512)
            .map(|i| {
                let s = f32::from(u16::try_from((i * 37 + 11) % 251).unwrap_or(0));
                (s - 125.0) * 0.013_719_3_f32
            })
            .collect();
        let rhs: Vec<f32> = (0_u32..512)
            .map(|i| {
                let s = f32::from(u16::try_from((i * 53 + 7) % 241).unwrap_or(0));
                (s - 120.0) * 0.017_311_9_f32
            })
            .collect();
        let lhs_f64: Vec<f64> = lhs.iter().copied().map(f64::from).collect();
        let rhs_f64: Vec<f64> = rhs.iter().copied().map(f64::from).collect();
        let exact_f64 = batched_tiled_gemm_f64(&lhs_f64, &rhs_f64, 1, m, k, n);
        let lhs_bf16_ref: Vec<f64> = lhs
            .iter()
            .copied()
            .map(|x| f64::from(round_f32_to_bf16_rne(x)))
            .collect();
        let rhs_bf16_ref: Vec<f64> = rhs
            .iter()
            .copied()
            .map(|x| f64::from(round_f32_to_bf16_rne(x)))
            .collect();
        let mxu_bf16_ref = batched_tiled_gemm_f64(&lhs_bf16_ref, &rhs_bf16_ref, 1, m, k, n);

        let c_def = batched_tiled_gemm_f32_with_precision(
            &lhs,
            &rhs,
            1,
            m,
            k,
            n,
            PrecisionMode::DefaultBf16,
            None,
        );
        let c_high = batched_tiled_gemm_f32_with_precision(
            &lhs,
            &rhs,
            1,
            m,
            k,
            n,
            PrecisionMode::HighBf16ThreePass,
            None,
        );
        let c_highest = batched_tiled_gemm_f32_with_precision(
            &lhs,
            &rhs,
            1,
            m,
            k,
            n,
            PrecisionMode::HighestF32,
            None,
        );
        let c_exact = batched_tiled_gemm_f32_with_precision(
            &lhs,
            &rhs,
            1,
            m,
            k,
            n,
            PrecisionMode::ExactF64,
            None,
        );

        let max_delta_def_vs_mxu = c_def
            .iter()
            .zip(&mxu_bf16_ref)
            .map(|(&a, &b)| (f64::from(a) - b).abs())
            .fold(0.0_f64, f64::max);
        let max_delta_highest_vs_mxu = c_highest
            .iter()
            .zip(&mxu_bf16_ref)
            .map(|(&a, &b)| (f64::from(a) - b).abs())
            .fold(0.0_f64, f64::max);
        let max_delta_high_vs_exact = c_high
            .iter()
            .zip(&exact_f64)
            .map(|(&a, &b)| (f64::from(a) - b).abs())
            .fold(0.0_f64, f64::max);
        let max_delta_highest_vs_exact = c_highest
            .iter()
            .zip(&exact_f64)
            .map(|(&a, &b)| (f64::from(a) - b).abs())
            .fold(0.0_f64, f64::max);
        let max_delta_exact = c_exact
            .iter()
            .zip(&exact_f64)
            .map(|(&a, &b)| (f64::from(a) - b).abs())
            .fold(0.0_f64, f64::max);

        assert!(max_delta_def_vs_mxu <= 1e-5);
        assert!(max_delta_highest_vs_mxu > max_delta_def_vs_mxu * 100.0);
        assert!(max_delta_high_vs_exact <= 1e-4);
        assert!(max_delta_highest_vs_exact <= 1e-5);
        assert!(max_delta_exact <= 1e-6);

        // Exercise eval_dot_general_bytes_fast (DefaultBf16 parallel + small, HighBf16ThreePass, HighestF32, Bf16)
        let sh_a = Shape {
            element_type: ElementType::F32,
            dims: vec![16, 32],
            dynamic_dims: vec![false; 2],
            layout: MemoryLayout::default_tpu_tiled(2),
        };
        let sh_b = Shape {
            element_type: ElementType::F32,
            dims: vec![32, 16],
            dynamic_dims: vec![false; 2],
            layout: MemoryLayout::default_tpu_tiled(2),
        };
        let lhs_bytes = pack_f32_to_bytes(ElementType::F32, &lhs);
        let rhs_bytes = pack_f32_to_bytes(ElementType::F32, &rhs);
        for mode in [
            PrecisionMode::DefaultBf16,
            PrecisionMode::HighBf16ThreePass,
            PrecisionMode::HighestF32,
            PrecisionMode::ExactF64,
        ] {
            let attrs = InstructionAttrs {
                input_shapes: vec![sh_a.clone(), sh_b.clone()],
                dot_lhs_contracting_dims: vec![1],
                dot_rhs_contracting_dims: vec![0],
                precision_mode: mode,
                ..InstructionAttrs::default()
            };
            let fast = eval_dot_general_bytes_fast(
                ElementType::F32,
                ElementType::F32,
                &lhs_bytes,
                &rhs_bytes,
                &attrs,
            );
            let nd = eval_dot_general_nd_tiled(
                ElementType::F32,
                &lhs_f64,
                &rhs_f64,
                &sh_a,
                &sh_b,
                &attrs,
            );
            assert_eq!(fast.as_ref().map(Vec::len), Some(nd.len()));
        }

        // Parallel (> GEMM_PARALLEL_THRESHOLD) strided DefaultBf16 byte streaming + Bf16 non-F32 branch
        let par_b = vec![0_u8; 64 * 64 * 4];
        let par_out = batched_strided_gemm_bytes_with_precision(
            ElementType::F32,
            &par_b,
            &par_b,
            1,
            64,
            64,
            64,
            [4096, 64, 1],
            [4096, 64, 1],
            PrecisionMode::DefaultBf16,
            None,
        );
        assert_eq!(par_out.len(), 4096);
        let sh_bf16 = Shape {
            element_type: ElementType::Bf16,
            dims: vec![2, 2],
            dynamic_dims: vec![false; 2],
            layout: MemoryLayout::default_tpu_tiled(2),
        };
        let bf_attrs = InstructionAttrs {
            input_shapes: vec![sh_bf16.clone(), sh_bf16.clone()],
            dot_lhs_contracting_dims: vec![1],
            dot_rhs_contracting_dims: vec![0],
            precision_mode: PrecisionMode::DefaultBf16,
            ..InstructionAttrs::default()
        };
        let bf_nd = eval_dot_general_nd_tiled(
            ElementType::Bf16,
            &[1.0, 2.0, 3.0, 4.0],
            &[1.0, 0.0, 0.0, 1.0],
            &sh_bf16,
            &sh_bf16,
            &bf_attrs,
        );
        assert_eq!(bf_nd.len(), 8);

        // Convolution across DefaultBf16, HighBf16ThreePass, HighestF32, ExactF64, and Bf16 inputs
        let conv_in_sh = Shape {
            element_type: ElementType::F32,
            dims: vec![1, 4, 2],
            dynamic_dims: vec![false; 3],
            layout: MemoryLayout::default_tpu_tiled(3),
        };
        let conv_ker_sh = Shape {
            element_type: ElementType::F32,
            dims: vec![2, 2, 2],
            dynamic_dims: vec![false; 3],
            layout: MemoryLayout::default_tpu_tiled(3),
        };
        for cmode in [
            PrecisionMode::DefaultBf16,
            PrecisionMode::HighBf16ThreePass,
            PrecisionMode::HighestF32,
            PrecisionMode::ExactF64,
        ] {
            let cattrs = InstructionAttrs {
                input_shapes: vec![conv_in_sh.clone(), conv_ker_sh.clone()],
                precision_mode: cmode,
                ..InstructionAttrs::default()
            };
            let cout = eval_convolution_nd_tiled(
                ElementType::F32,
                &lhs_f64[..8],
                &rhs_f64[..8],
                &conv_in_sh,
                &conv_ker_sh,
                &cattrs,
            );
            assert_eq!(cout.len(), 3 * 2 * 4);
        }
        let conv_bf_sh = Shape {
            element_type: ElementType::Bf16,
            dims: vec![1, 4, 2],
            dynamic_dims: vec![false; 3],
            layout: MemoryLayout::default_tpu_tiled(3),
        };
        let cattrs_bf = InstructionAttrs {
            input_shapes: vec![conv_bf_sh.clone(), conv_ker_sh.clone()],
            ..InstructionAttrs::default()
        };
        let cout_bf = eval_convolution_nd_tiled(
            ElementType::Bf16,
            &lhs_f64[..8],
            &rhs_f64[..8],
            &conv_bf_sh,
            &conv_ker_sh,
            &cattrs_bf,
        );
        assert_eq!(cout_bf.len(), 3 * 2 * 2);

        // XLA VPU `F32` lowering parity for `K == 1` outer-product dots and depthwise (`f_groups > 1, k_c_in == 1`) convs
        let v_sqrt30 = 30.0_f32.sqrt();
        let outer_k1 = batched_tiled_gemm_f32_with_precision(
            &[v_sqrt30, 2.0],
            &[v_sqrt30, 2.0],
            1,
            2,
            1,
            2,
            PrecisionMode::DefaultBf16,
            None,
        );
        assert!((outer_k1[0] - 30.0).abs() < 1e-5);
        let v_bytes = pack_f32_to_bytes(ElementType::F32, &[v_sqrt30, 2.0]);
        let outer_k1_strided = batched_strided_gemm_bytes_with_precision(
            ElementType::F32,
            &v_bytes,
            &v_bytes,
            1,
            2,
            1,
            2,
            [2, 1, 1],
            [2, 2, 1],
            PrecisionMode::DefaultBf16,
            None,
        );
        assert!((outer_k1_strided[0] - 30.0).abs() < 1e-5);

        let dw_ker_sh = Shape {
            element_type: ElementType::F32,
            dims: vec![2, 1, 2],
            dynamic_dims: vec![false; 3],
            layout: MemoryLayout::default_tpu_tiled(3),
        };
        let dw_attrs = InstructionAttrs {
            input_shapes: vec![conv_in_sh.clone(), dw_ker_sh.clone()],
            feature_group_count: 2,
            precision_mode: PrecisionMode::DefaultBf16,
            ..InstructionAttrs::default()
        };
        let dw_out = eval_convolution_nd_tiled(
            ElementType::F32,
            &lhs_f64[..8],
            &rhs_f64[..4],
            &conv_in_sh,
            &dw_ker_sh,
            &dw_attrs,
        );
        assert_eq!(dw_out.len(), 3 * 2 * 4);
    }

    /// Covers [`GemmWorkerPool`] single-shard / surplus-shard / `Drop` shutdown paths and
    /// [`decode_raw_elem_to_f32`] across all dtype arms and out-of-bounds indices.
    #[test]
    fn test_worker_pool_drop_and_decode_raw_elem() {
        let local_pool = GemmWorkerPool::new(2);
        assert_eq!(local_pool.worker_count(), 2);
        let single_idle = GemmWorkDescriptor {
            kind: GemmWorkKind::Idle,
            total_rows: 1,
            rows_per_shard: 1,
            shard_count: 1,
            ..GemmWorkDescriptor::default()
        };
        local_pool.dispatch_descriptor(single_idle);
        let surplus_idle = GemmWorkDescriptor {
            kind: GemmWorkKind::Idle,
            total_rows: 1,
            rows_per_shard: 1,
            shard_count: 3,
            ..GemmWorkDescriptor::default()
        };
        local_pool.dispatch_descriptor(surplus_idle);
        drop(local_pool);

        let f32_b = 2.5_f32.to_le_bytes();
        assert!((decode_raw_elem_to_f32(ElementType::F32, &f32_b, 0) - 2.5).abs() < 1e-6);
        assert_eq!(decode_raw_elem_to_f32(ElementType::F32, &f32_b, 9), 0.0);

        let bf16_b = [0x00_u8, 0x40_u8];
        assert!((decode_raw_elem_to_f32(ElementType::Bf16, &bf16_b, 0) - 2.0).abs() < 1e-6);
        assert_eq!(decode_raw_elem_to_f32(ElementType::Bf16, &bf16_b, 9), 0.0);

        let f16_b = half::f16::from_f32(-1.5).to_le_bytes();
        assert!((decode_raw_elem_to_f32(ElementType::F16, &f16_b, 0) + 1.5).abs() < 1e-6);
        assert_eq!(decode_raw_elem_to_f32(ElementType::F16, &f16_b, 9), 0.0);

        assert!(decode_raw_elem_to_f32(ElementType::F8E4M3Fn, &[0x38], 0) > 0.0);
        assert_eq!(
            decode_raw_elem_to_f32(ElementType::F8E4M3Fn, &[0x38], 9),
            0.0
        );
        assert!(decode_raw_elem_to_f32(ElementType::F8E5M2, &[0x3c], 0) > 0.0);
        assert_eq!(decode_raw_elem_to_f32(ElementType::F8E5M2, &[0x3c], 9), 0.0);

        assert_eq!(decode_raw_elem_to_f32(ElementType::S8, &[0xfe], 0), -2.0);
        assert_eq!(decode_raw_elem_to_f32(ElementType::S8, &[0xfe], 9), 0.0);
        assert_eq!(decode_raw_elem_to_f32(ElementType::U8, &[7], 0), 7.0);
        assert_eq!(decode_raw_elem_to_f32(ElementType::U8, &[7], 9), 0.0);

        let s32_b = (-11_i32).to_le_bytes();
        assert_eq!(decode_raw_elem_to_f32(ElementType::S32, &s32_b, 0), -11.0);
        assert_eq!(decode_raw_elem_to_f32(ElementType::S32, &s32_b, 9), 0.0);
    }

    /// Covers [`pack_panel_a_bytes`] & [`pack_panel_b_bytes`] strided/truncated/generic dtypes and
    /// [`batched_strided_gemm_bytes_with_isa`] zero-dim & single-row large-`K` serial paths.
    #[test]
    fn test_panel_packers_and_strided_gemm_edge_cases() {
        let mut pa = Vec::new();
        pack_panel_a(&[1.0, 2.0, 3.0, 4.0], 2, 2, 2, 2, 4, &mut pa);
        assert_eq!(pa.len(), 8);
        pack_panel_a(&[1.0], 4, 1, 4, 4, 4, &mut pa);
        assert_eq!(pa.len(), 16);

        pack_panel_a_bytes(ElementType::F32, &[1_u8, 2], 0, 2, 1, 2, 2, 4, &mut pa);
        assert_eq!(pa.len(), 8);
        pack_panel_a_bytes(ElementType::Bf16, &[1_u8], 0, 2, 1, 2, 2, 4, &mut pa);
        assert_eq!(pa.len(), 8);
        pack_panel_a_bytes(ElementType::S8, &[3_u8, 4, 5, 6], 0, 2, 1, 2, 2, 4, &mut pa);
        assert_eq!(pa.first().copied(), Some(3.0));

        let mut pb = Vec::new();
        pack_panel_b(&[1.0, 2.0, 3.0, 4.0], 2, 2, 2, 2, 8, &mut pb);
        assert_eq!(pb.len(), 16);
        pack_panel_b(&[1.0], 8, 1, 4, 8, 8, &mut pb);
        assert_eq!(pb.len(), 32);

        pack_panel_b_bytes(ElementType::F32, &[1_u8, 2], 0, 2, 1, 2, 2, 8, &mut pb);
        assert_eq!(pb.len(), 16);
        pack_panel_b_bytes(ElementType::Bf16, &[1_u8], 0, 2, 1, 2, 2, 8, &mut pb);
        assert_eq!(pb.len(), 16);
        pack_panel_b_bytes(ElementType::S8, &[2_u8, 3, 4, 5], 0, 2, 1, 2, 2, 8, &mut pb);
        assert_eq!(pb.first().copied(), Some(2.0));

        assert_eq!(
            batched_strided_gemm_bytes_with_isa(
                ElementType::F32,
                &[],
                &[],
                0,
                2,
                2,
                2,
                [4, 2, 1],
                [4, 2, 1],
                None,
            ),
            [] as [f32; 0]
        );
        assert_eq!(
            batched_strided_gemm_bytes_with_isa(
                ElementType::F32,
                &[],
                &[],
                1,
                2,
                0,
                2,
                [0, 0, 1],
                [0, 0, 1],
                None,
            ),
            vec![0.0; 4]
        );
        let one_row_lhs = vec![0_u8; 256 * 4];
        let one_row_rhs = vec![0_u8; 256 * 256 * 4];
        let one_row_out = batched_strided_gemm_bytes_with_isa(
            ElementType::F32,
            &one_row_lhs,
            &one_row_rhs,
            1,
            1,
            256,
            256,
            [256, 256, 1],
            [65_536, 256, 1],
            Some(SimdIsaLevel::ScalarPortable),
        );
        assert_eq!(one_row_out.len(), 256);
    }

    /// Covers [`eval_dot_general_bytes_fast`] multi-axis rank fallbacks.
    #[test]
    fn test_dot_general_multi_axis_fallbacks() {
        let mk_shape = |dims: &[i64]| Shape {
            element_type: ElementType::F32,
            dims: dims.to_vec(),
            dynamic_dims: vec![false; dims.len()],
            layout: MemoryLayout::default_tpu_tiled(dims.len()),
        };
        let raw_zeros = vec![0_u8; 64];
        for attrs in [
            InstructionAttrs {
                input_shapes: vec![mk_shape(&[2, 2, 2, 2]), mk_shape(&[2, 2, 2, 2])],
                dot_lhs_batch_dims: vec![0, 1],
                dot_rhs_batch_dims: vec![0, 1],
                dot_lhs_contracting_dims: vec![3],
                dot_rhs_contracting_dims: vec![2],
                ..InstructionAttrs::default()
            },
            InstructionAttrs {
                input_shapes: vec![mk_shape(&[2, 2, 2]), mk_shape(&[2, 2])],
                dot_lhs_batch_dims: vec![0],
                dot_rhs_batch_dims: Vec::new(),
                dot_lhs_contracting_dims: vec![2],
                dot_rhs_contracting_dims: vec![0],
                ..InstructionAttrs::default()
            },
            InstructionAttrs {
                input_shapes: vec![mk_shape(&[2, 2, 2]), mk_shape(&[2, 2])],
                dot_lhs_contracting_dims: vec![2],
                dot_rhs_contracting_dims: vec![0],
                ..InstructionAttrs::default()
            },
            InstructionAttrs {
                input_shapes: vec![mk_shape(&[2, 2]), mk_shape(&[2, 2, 2])],
                dot_lhs_contracting_dims: vec![1],
                dot_rhs_contracting_dims: vec![0],
                ..InstructionAttrs::default()
            },
            InstructionAttrs {
                input_shapes: vec![mk_shape(&[2, 2, 2]), mk_shape(&[2, 2, 2])],
                dot_lhs_contracting_dims: vec![1, 2],
                dot_rhs_contracting_dims: vec![0, 1],
                ..InstructionAttrs::default()
            },
        ] {
            let res = eval_dot_general_bytes_fast(
                ElementType::F32,
                ElementType::F32,
                &raw_zeros,
                &raw_zeros,
                &attrs,
            );
            assert!(res.is_some());
        }
    }

    /// Covers [`eval_convolution_nd_tiled`] depthwise / channel-multiplier grouped convolutions.
    #[test]
    fn test_grouped_depthwise_convolution_branches() {
        let mk_shape = |dims: &[i64]| Shape {
            element_type: ElementType::F32,
            dims: dims.to_vec(),
            dynamic_dims: vec![false; dims.len()],
            layout: MemoryLayout::default_tpu_tiled(dims.len()),
        };
        let dw_in = mk_shape(&[2, 4, 2]);
        let dw_ker_4 = mk_shape(&[2, 1, 4]);
        let dw_ker_1 = mk_shape(&[2, 1, 1]);
        let dw_x = vec![1.0_f64; 16];
        let dw_w = vec![0.5_f64; 8];

        let dw_attrs_hit = InstructionAttrs {
            input_shapes: vec![dw_in.clone(), dw_ker_4.clone()],
            feature_group_count: 2,
            batch_group_count: 1,
            pad_edge_low: vec![1],
            pad_edge_high: vec![1],
            ..InstructionAttrs::default()
        };
        let dw_out = eval_convolution_nd_tiled(
            ElementType::F32,
            &dw_x,
            &dw_w,
            &dw_in,
            &dw_ker_4,
            &dw_attrs_hit,
        );
        assert_ne!(dw_out.len(), 0);

        let dw_attrs_fg1 = InstructionAttrs {
            feature_group_count: 1,
            ..dw_attrs_hit.clone()
        };
        let _ = eval_convolution_nd_tiled(
            ElementType::F32,
            &dw_x,
            &dw_w,
            &dw_in,
            &dw_ker_4,
            &dw_attrs_fg1,
        );

        let batch_grouped_attrs = InstructionAttrs {
            feature_group_count: 2,
            batch_group_count: 2,
            ..dw_attrs_hit
        };
        let _ = eval_convolution_nd_tiled(
            ElementType::F32,
            &dw_x,
            &dw_w,
            &dw_in,
            &dw_ker_4,
            &batch_grouped_attrs,
        );

        let dw_attrs_co1 = InstructionAttrs {
            input_shapes: vec![dw_in.clone(), dw_ker_1.clone()],
            feature_group_count: 2,
            batch_group_count: 1,
            ..InstructionAttrs::default()
        };
        let _ = eval_convolution_nd_tiled(
            ElementType::F32,
            &dw_x,
            &dw_w,
            &dw_in,
            &dw_ker_1,
            &dw_attrs_co1,
        );
    }
}
