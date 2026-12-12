//! High-throughput GotoBLAS/BLIS cache-blocked host GEMM and convolution kernels.
//!
//! Combines NUMA-aware [`GemmWorkerPool`] multi-core parallelism, shared L3 `B`-panel strip
//! packing, L1/L2 `FP8`/`BF16` lookup codecs, and [`SimdIsaLevel`] register-blocked FMA
//! micro-kernels ([`crate::hal::emulator::simd_microkernels`]) with zero `clippy::indexing_slicing` suppressions.

use super::simd_microkernels::{
    accumulate_bf16_pair_block_12x32_checked, accumulate_f32_block_microkernel_checked,
    decode_f8e4m3fn_lut, decode_f8e5m2_lut, quantize_f32_slice_to_bf16_bytes_with_isa,
    unpack_bf16_bytes_to_f32, unpack_f8e4m3fn_slice_to_f32, unpack_fp8_to_bf16_u16_with_isa,
};
use crate::compiler::InstructionAttrs;
use crate::config::resolved_global_init_config;
use crate::error::{LibTpuError, LibTpuResult};
use crate::types::{ElementType, PhysicalCoreCount, PrecisionMode, Shape, WorkerThreadCount};
use derive_more::Display;
use parking_lot::{Condvar, Mutex};
use std::borrow::Cow;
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
    /// `x86_64` `AVX-512F/BW/VL` `512`-bit (`_mm512_fmadd_ps` + `_mm512_cvtepu16_epi32`) `12x32` micro-kernel (`4`, Cascade/Ice Lake `v4`/`v5e`).
    #[display("x86_avx512_fma")]
    X86Avx512Fma = 4,
    /// `x86_64` `AVX-512F` + `AVX512_BF16` `512`-bit `12x32` micro-kernel (`5`).
    #[display("x86_avx512_bf16")]
    X86Avx512Bf16 = 5,
    /// `x86_64` `AVX-512F` + `AVX-512BW/VL` + `BF16/FP16/FP8` `12x32` micro-kernel (`6`).
    #[display("x86_avx512_fp16_fp8")]
    X86Avx512Fp16Fp8 = 6,
    /// `x86_64` Intel `AMX-BF16` (`tdpbf16ps` `32x32x32` / `12x32`) tile matrix micro-kernel (`7`, Sapphire/Emerald Rapids `v5p`/`v6e`).
    #[display("x86_amx_bf16")]
    X86AmxBf16 = 7,
}

/// Probes host CPU SIMD feature flags `(arch, has_base_simd, has_avx512_fma, has_bf16_simd, has_fp16_fp8_simd, has_amx_bf16)`.
#[cfg(target_arch = "aarch64")]
fn probe_host_cpu_features() -> (&'static str, bool, bool, bool, bool, bool) {
    let has_neon = std::arch::is_aarch64_feature_detected!("neon");
    let has_bf16 = std::arch::is_aarch64_feature_detected!("bf16");
    ("aarch64", has_neon, false, has_bf16, false, false)
}

/// Probes host CPU SIMD feature flags `(arch, has_base_simd, has_avx512_fma, has_bf16_simd, has_fp16_fp8_simd, has_amx_bf16)`.
#[cfg(target_arch = "x86_64")]
fn probe_host_cpu_features() -> (&'static str, bool, bool, bool, bool, bool) {
    let has_avx2 = std::arch::is_x86_feature_detected!("avx2");
    let has_fma = std::arch::is_x86_feature_detected!("fma");
    let has_avx512f = std::arch::is_x86_feature_detected!("avx512f");
    let has_avx512_bf16 = std::arch::is_x86_feature_detected!("avx512bf16");
    let has_avx512_bw_vl = std::arch::is_x86_feature_detected!("avx512bw")
        & std::arch::is_x86_feature_detected!("avx512vl");
    let has_amx_bf16 = crate::hal::HostAmxTileLifecycle::process_amx_bf16_ready();
    (
        "x86_64",
        has_avx2 & has_fma,
        has_avx512f,
        has_avx512f & has_avx512_bf16,
        has_avx512f & has_avx512_bf16 & has_avx512_bw_vl,
        has_avx512f & has_avx512_bf16 & has_amx_bf16,
    )
}

/// Fallback host CPU SIMD feature probe on non-`aarch64` / non-`x86_64` targets.
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
const fn probe_host_cpu_features() -> (&'static str, bool, bool, bool, bool, bool) {
    (std::env::consts::ARCH, false, false, false, false, false)
}

impl SimdIsaLevel {
    /// Converts a raw 8-bit discriminant into [`SimdIsaLevel`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw SIMD level discriminant (`0..=7`).
    #[must_use]
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            0 => Self::ScalarPortable,
            1 => Self::Aarch64Neon,
            2 => Self::Aarch64NeonBf16,
            3 => Self::X86Avx2Fma,
            4 => Self::X86Avx512Fma,
            5 => Self::X86Avx512Bf16,
            6 => Self::X86Avx512Fp16Fp8,
            _ => Self::X86AmxBf16,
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
            Self::X86Avx512Fma
            | Self::X86Avx512Bf16
            | Self::X86Avx512Fp16Fp8
            | Self::X86AmxBf16 => (12, 32),
        }
    }

    /// Returns `true` when this [`SimdIsaLevel`] dispatches `BF16` and `FP8` contractions directly
    /// over `2`-byte/element `bf16x2` (`u32`) panels without `f32` panel promotion.
    #[must_use]
    pub const fn uses_fused_bf16_pair_gemm(self) -> bool {
        matches!(
            self,
            Self::Aarch64NeonBf16
                | Self::X86Avx2Fma
                | Self::X86Avx512Fma
                | Self::X86Avx512Bf16
                | Self::X86Avx512Fp16Fp8
                | Self::X86AmxBf16
        )
    }

    /// Parses a symbolic `--xla_tpu_host_isa=<name>` flag value into [`SimdIsaLevel`].
    ///
    /// # Arguments
    ///
    /// * `name` - Symbolic ISA level string (e.g., `"x86_amx_bf16"`, `"x86_avx512_fma"`, `"aarch64_neon_bf16"`, `"scalar_portable"`).
    #[must_use]
    pub fn parse_flag_name(name: &str) -> Option<Self> {
        match name.trim() {
            "scalar_portable" => Some(Self::ScalarPortable),
            "aarch64_neon" => Some(Self::Aarch64Neon),
            "aarch64_neon_bf16" => Some(Self::Aarch64NeonBf16),
            "x86_avx2_fma" => Some(Self::X86Avx2Fma),
            "x86_avx512_fma" => Some(Self::X86Avx512Fma),
            "x86_avx512_bf16" => Some(Self::X86Avx512Bf16),
            "x86_avx512_fp16_fp8" => Some(Self::X86Avx512Fp16Fp8),
            "x86_amx_bf16" => Some(Self::X86AmxBf16),
            _ => None,
        }
    }

    /// Resolves `--xla_tpu_host_isa` against `amx_port`, degrading cleanly to [`Self::X86Avx512Bf16`]
    /// on automatic detection when `XTILEDATA` permission is denied, and returning
    /// [`LibTpuError::AmxTileConfigurationError`] when `x86_amx_bf16` is explicitly forced.
    ///
    /// # Arguments
    ///
    /// * `explicit_flag` - Optional `--xla_tpu_host_isa` value (`None` or `"auto"` selects automatic probing).
    /// * `amx_port` - [`crate::hal::AmxTileLifecyclePort`] managing OS `XTILEDATA` permission.
    /// * `fallback_isa` - Non-AMX host [`SimdIsaLevel`] used when `AMX` degrades under `"auto"`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::AmxTileConfigurationError`] when `explicit_flag == Some("x86_amx_bf16")`
    /// and `amx_port.request_xtiledata_permission()` fails, or [`LibTpuError::InvalidArgument`] on an unknown ISA name.
    pub fn resolve_configured_host_isa<P: crate::hal::AmxTileLifecyclePort>(
        explicit_flag: Option<&str>,
        amx_port: &P,
        fallback_isa: Self,
    ) -> LibTpuResult<Self> {
        match explicit_flag.map(str::trim) {
            None | Some("" | "auto") => {
                if amx_port.cpu_supports_amx_bf16()
                    && amx_port.request_xtiledata_permission().is_ok()
                {
                    Ok(Self::X86AmxBf16)
                } else {
                    Ok(fallback_isa)
                }
            }
            Some("x86_amx_bf16") => {
                let _ = amx_port.request_xtiledata_permission()?;
                Ok(Self::X86AmxBf16)
            }
            Some(other) => {
                Self::parse_flag_name(other).ok_or_else(|| LibTpuError::InvalidArgument {
                    parameter: "xla_tpu_host_isa",
                    reason: format!("Unsupported --xla_tpu_host_isa value '{other}'"),
                })
            }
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
        Self::resolve_for_extended_capabilities(arch, has_base_simd, has_bf16_simd, false)
    }

    /// Pure deterministic selector mapping `(arch, has_base_simd, has_bf16_simd, has_fp16_fp8_simd)`
    /// to [`SimdIsaLevel`].
    ///
    /// # Arguments
    ///
    /// * `arch` - Target CPU architecture identifier (`"aarch64"`, `"x86_64"`, etc.).
    /// * `has_base_simd` - Whether baseline vector FMA (`NEON` or `AVX2+FMA`) is available.
    /// * `has_bf16_simd` - Whether hardware `BF16` dot-product (`FEAT_BF16` or `AVX512_BF16`) is available.
    /// * `has_fp16_fp8_simd` - Whether `AVX-512BW/VL` byte-LUT `FP8` + `BF16` instructions are available.
    #[must_use]
    pub fn resolve_for_extended_capabilities(
        arch: &str,
        has_base_simd: bool,
        has_bf16_simd: bool,
        has_fp16_fp8_simd: bool,
    ) -> Self {
        let mut mask = HostSimdFeatureMask::empty();
        if has_base_simd {
            mask |= HostSimdFeatureMask::BASE_SIMD;
        }
        if has_bf16_simd {
            mask |= HostSimdFeatureMask::BF16_SIMD;
        }
        if has_fp16_fp8_simd {
            mask |= HostSimdFeatureMask::FP16_FP8_SIMD;
        }
        Self::resolve_for_matrix_capabilities(arch, mask)
    }

    /// Pure deterministic selector mapping `(arch, features)` to [`SimdIsaLevel`].
    ///
    /// # Arguments
    ///
    /// * `arch` - Target CPU architecture identifier (`"aarch64"`, `"x86_64"`, etc.).
    /// * `features` - Strongly-typed [`HostSimdFeatureMask`] capability bitset.
    #[must_use]
    pub fn resolve_for_matrix_capabilities(arch: &str, features: HostSimdFeatureMask) -> Self {
        match arch {
            "aarch64" => {
                if features.contains(HostSimdFeatureMask::BF16_SIMD) {
                    Self::Aarch64NeonBf16
                } else if features.contains(HostSimdFeatureMask::BASE_SIMD) {
                    Self::Aarch64Neon
                } else {
                    Self::ScalarPortable
                }
            }
            "x86_64" => {
                if features.contains(HostSimdFeatureMask::AMX_BF16) {
                    Self::X86AmxBf16
                } else if features.contains(HostSimdFeatureMask::FP16_FP8_SIMD) {
                    Self::X86Avx512Fp16Fp8
                } else if features.contains(HostSimdFeatureMask::BF16_SIMD) {
                    Self::X86Avx512Bf16
                } else if features.contains(HostSimdFeatureMask::AVX512_FMA) {
                    Self::X86Avx512Fma
                } else if features.contains(HostSimdFeatureMask::BASE_SIMD) {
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
            let (arch, has_base, has_avx512_fma, has_bf16, has_fp8, has_amx) =
                probe_host_cpu_features();
            let mask = build_host_simd_feature_mask([
                has_base,
                has_avx512_fma,
                has_bf16,
                has_fp8,
                has_amx,
            ]);
            Self::resolve_for_matrix_capabilities(arch, mask)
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

/// Builds a [`HostSimdFeatureMask`] from `[has_base, has_avx512_fma, has_bf16, has_fp8, has_amx]`.
///
/// # Arguments
///
/// * `flags` - Probed `[has_base, has_avx512_fma, has_bf16, has_fp8, has_amx]` SIMD capability array.
#[must_use]
fn build_host_simd_feature_mask(flags: [bool; 5]) -> HostSimdFeatureMask {
    let [has_base, has_avx512_fma, has_bf16, has_fp8, has_amx] = flags;
    let mut mask = HostSimdFeatureMask::empty();
    if has_base {
        mask |= HostSimdFeatureMask::BASE_SIMD;
    }
    if has_avx512_fma {
        mask |= HostSimdFeatureMask::AVX512_FMA;
    }
    if has_bf16 {
        mask |= HostSimdFeatureMask::BF16_SIMD;
    }
    if has_fp8 {
        mask |= HostSimdFeatureMask::FP16_FP8_SIMD;
    }
    if has_amx {
        mask |= HostSimdFeatureMask::AMX_BF16;
    }
    mask
}

/// Square L1/L2 cache-blocking micro-kernel tile edge dimension (`64x64x64`).
pub const GEMM_TILE_DIM: usize = 64;

bitflags::bitflags! {
    /// Strongly-typed host SIMD and matrix-tile capability flags (`HostSimdFeatureMask`).
    #[repr(transparent)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct HostSimdFeatureMask: u8 {
        /// Baseline vector FMA (`ARMv8 NEON` or `x86_64 AVX2+FMA`).
        const BASE_SIMD = 1_u8 << 0;
        /// `512`-bit `AVX-512F` FMA without `avx512bf16` (`Cascade Lake` / `Ice Lake`).
        const AVX512_FMA = 1_u8 << 1;
        /// Native `BF16` vector dot-product (`ARMv8.6-A FEAT_BF16` or `x86_64 AVX512_BF16`).
        const BF16_SIMD = 1_u8 << 2;
        /// `AVX-512BW/VL` byte-LUT `FP8` + `BF16` instructions.
        const FP16_FP8_SIMD = 1_u8 << 3;
        /// Intel `AMX-BF16` (`tdpbf16ps`) + OS `XTILEDATA` grant.
        const AMX_BF16 = 1_u8 << 4;
    }
}

std::thread_local! {
    /// Reusable per-thread L2 `B`-panel scratch buffer (`64 KiB` capacity) eliminating per-call
    /// heap allocation and zero-initialization on uncached `<= 256x256` `BF16` contractions.
    static L2_PACK_B_SCRATCH: std::cell::Cell<Vec<u32>> = const { std::cell::Cell::new(Vec::new()) };
}

/// GotoBLAS/BLIS L2 row-panel blocking factor (`MC = 128`).
pub const GEMM_MC: usize = 128;

/// GotoBLAS/BLIS L1 inner-dimension panel blocking factor (`KC = 128`, matching Cloud TPU `128x128`
/// systolic `MXU` cascade reduction depth [`crate::types::AccumulationTreeOrder::SystolicTile128`]).
pub const GEMM_KC: usize = 128;

/// GotoBLAS/BLIS L3 column-panel blocking factor (`NC = 256`, rounded to a multiple of `NR`).
pub const GEMM_NC: usize = 256;

/// Shared L3 `B`-matrix column strip width (`512` columns -> `<= 16 MiB` even at `K = 16384`).
pub const GEMM_SHARED_B_NC_STRIP: usize = 512;

/// Minimum multiply-accumulate work (`B * M * N * K >= 65_536`) before partitioning work across
/// [`GemmWorkerPool`] worker threads.
pub const GEMM_PARALLEL_THRESHOLD: usize = 65_536;

/// Minimum per-shard multiply-accumulate work (`B * M * N * K >= 2_097_152`) before spawning nested
/// sub-team worker barriers inside an already-parallel [`SpmdWorkerSubteamScope`].
pub const SPMD_SUBTEAM_GEMM_PARALLEL_THRESHOLD: usize = 2_097_152;

/// Maximum packed `f32` element length (`8,388,608` = `32 MiB`) eligible for [`PackedPanelCache`] retention.
const MAX_CACHED_PACKED_STRIP_F32_LEN: usize = 8_388_608;

/// Default maximum entry count in [`PackedPanelCache`].
pub const DEFAULT_PACKED_PANEL_CACHE_CAPACITY: usize = 128;

/// Cache-hierarchy-tuned `(MC, KC, NC)` GotoBLAS/BLIS blocking parameters (`CacheBlockingParams`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheBlockingParams {
    /// L2 row-panel blocking factor (`MC`).
    pub mc: usize,
    /// L1 inner-contraction blocking factor (`KC = 128` for TPU `MXU` accumulator parity).
    pub kc: usize,
    /// L3 column-panel blocking factor (`NC`).
    pub nc: usize,
}

impl CacheBlockingParams {
    /// Computes `(MC, KC, NC)` blocking dimensions tuned to `isa`, `l2_cache_bytes`, and `l3_cache_bytes`
    /// (`AMD EPYC` Zen 2/3 `512 KiB` L2, Zen 4/5 `1 MiB` L2 `AVX-512`, and Apple M-series `arm64`).
    ///
    /// # Arguments
    ///
    /// * `isa` - Active [`SimdIsaLevel`] micro-kernel variant.
    /// * `l2_cache_bytes` - Per-core L2 data cache size in bytes.
    /// * `l3_cache_bytes` - Shared CCX / cluster L3 (or SLC) cache size in bytes.
    #[must_use]
    pub const fn for_isa_and_caches(
        isa: SimdIsaLevel,
        l2_cache_bytes: usize,
        l3_cache_bytes: usize,
    ) -> Self {
        let (mr, nr) = isa.microkernel_tile_mr_nr();
        let l2_rows_cap = if l2_cache_bytes >= 1_048_576 {
            192
        } else if l2_cache_bytes >= 524_288 {
            128
        } else {
            96
        };
        let l3_cols_cap = if l3_cache_bytes >= 33_554_432 {
            512
        } else {
            256
        };
        let mc = (l2_rows_cap / mr) * mr;
        let nc = (l3_cols_cap / nr) * nr;
        Self {
            mc,
            kc: GEMM_KC,
            nc,
        }
    }
}

/// Composite lookup key for stationary packed RHS (`B`) strips in [`PackedPanelCache`] (`PackedPanelCacheKey`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PackedPanelCacheKey {
    /// Immutable buffer ID or live [`super::core_engine::SparseHbmStore`] slab mutation token.
    pub immutable_token: u64,
    /// Contracting dimension `K`.
    pub k: usize,
    /// RHS column dimension `N`.
    pub n: usize,
    /// Column strip start offset `jc`.
    pub jc_offset: usize,
    /// Valid column count `nc_len` in this strip.
    pub nc_len: usize,
    /// RHS row stride in elements.
    pub rhs_row_stride: usize,
    /// RHS column stride in elements.
    pub rhs_col_stride: usize,
    /// Raw source [`ElementType`] discriminant.
    pub in_elem_type_raw: i32,
    /// Whether `F32 -> BF16` RNE input rounding was applied during packing.
    pub round_f32_to_bf16: bool,
    /// Raw [`SimdIsaLevel`] discriminant (`0..=5`).
    pub isa_raw: u8,
}

/// Thread-safe bounded LRU cache of pre-packed stationary RHS (`B`) micro-panel strips (`PackedPanelCache`).
#[derive(Debug)]
pub struct PackedPanelCache {
    /// Maximum number of cached packed strips (`>= 1`).
    capacity: usize,
    /// Ordered `(key, packed_strip)` entries (most-recently-used at the back).
    entries: Vec<(PackedPanelCacheKey, Arc<Vec<f32>>)>,
    /// Cumulative cache hit count.
    hits: u64,
    /// Cumulative cache miss count.
    misses: u64,
}

impl PackedPanelCache {
    /// Creates a new [`PackedPanelCache`] retaining up to `capacity.max(1)` packed strips.
    ///
    /// # Arguments
    ///
    /// * `capacity` - Maximum number of cached packed `B` strips (`>= 1`).
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            capacity: cap,
            entries: Vec::with_capacity(cap),
            hits: 0,
            misses: 0,
        }
    }

    /// Looks up `key` in the cache, promoting it to most-recently-used on hit.
    ///
    /// # Arguments
    ///
    /// * `key` - [`PackedPanelCacheKey`] identifying the stationary RHS strip.
    #[must_use]
    pub fn get(&mut self, key: &PackedPanelCacheKey) -> Option<Arc<Vec<f32>>> {
        if let Some(pos) = self.entries.iter().position(|(k, _)| k == key) {
            let entry = self.entries.remove(pos);
            let arc = Arc::clone(&entry.1);
            self.entries.push(entry);
            self.hits = self.hits.saturating_add(1);
            Some(arc)
        } else {
            self.misses = self.misses.saturating_add(1);
            None
        }
    }

    /// Inserts or updates `(key, strip)` in the cache, evicting the least-recently-used entry if full.
    ///
    /// # Arguments
    ///
    /// * `key` - [`PackedPanelCacheKey`] identifying the stationary RHS strip.
    /// * `strip` - Shared packed `f32` panel strip.
    pub fn insert(&mut self, key: PackedPanelCacheKey, strip: Arc<Vec<f32>>) {
        if let Some(pos) = self.entries.iter().position(|(k, _)| *k == key) {
            self.entries.remove(pos);
        } else if self.entries.len() >= self.capacity {
            self.entries.remove(0);
        }
        self.entries.push((key, strip));
    }

    /// Returns `(entry_count, hits, misses)` telemetry for this [`PackedPanelCache`].
    #[must_use]
    #[allow(clippy::missing_const_for_fn)]
    pub fn stats(&self) -> (usize, u64, u64) {
        (self.entries.len(), self.hits, self.misses)
    }

    /// Clears all cached packed strips and resets hit/miss counters.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.hits = 0;
        self.misses = 0;
    }
}

/// Returns the process-global [`PackedPanelCache`] instance.
#[must_use]
pub fn global_packed_panel_cache() -> &'static Mutex<PackedPanelCache> {
    static CACHE: OnceLock<Mutex<PackedPanelCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(PackedPanelCache::new(DEFAULT_PACKED_PANEL_CACHE_CAPACITY)))
}

/// Resolves the NUMA-aware total host GEMM worker count (including the caller thread).
///
/// Consumes an optional Linux `sysfs` `cpulist`, an optional `--xla_tpu_host_gemm_threads`
/// override, and fallback `host_parallelism`, capping the default to `32` local-socket physical cores.
///
/// # Arguments
///
/// * `sysfs_cpulist` - Optional Linux `/sys/devices/system/node/node0/cpulist` contents.
/// * `explicit_override` - Optional `--xla_tpu_host_gemm_threads` string value.
/// * `host_parallelism` - Fallback `std::thread::available_parallelism()` logical CPU count.
///
/// # Errors
///
/// Returns [`LibTpuError::NumaWorkerTopologyError`] if `explicit_override` is present and invalid (`0` or non-numeric).
pub fn resolve_numa_gemm_worker_count(
    sysfs_cpulist: Option<&str>,
    explicit_override: Option<&str>,
    host_parallelism: usize,
) -> LibTpuResult<WorkerThreadCount> {
    if let Some(raw_ov) = explicit_override {
        let trimmed = raw_ov.trim();
        let parsed = trimmed.parse::<u16>().map_err(|_| {
            LibTpuError::numa_worker_topology_error(
                0,
                0,
                String::from(trimmed),
                format!("invalid --xla_tpu_host_gemm_threads value '{trimmed}'"),
            )
        })?;
        return WorkerThreadCount::new(parsed.min(64));
    }
    let detected = sysfs_cpulist
        .and_then(|s| PhysicalCoreCount::parse_linux_cpulist(s).ok())
        .map_or_else(
            || host_parallelism.clamp(2, 32),
            PhysicalCoreCount::as_usize,
        )
        .clamp(2, 32);
    let count_u16 = u16::try_from(detected).unwrap_or(2);
    WorkerThreadCount::new(count_u16)
}

/// Variant selector for cache-line-padded work descriptors executed by [`GemmWorkerPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum GemmWorkKind {
    /// Idle sentinel before first dispatch.
    #[default]
    Idle,
    /// Contiguous `[batch, m, k] x [batch, k, n]` `f32` packed SIMD GEMM (`batch > 1`).
    PackedF32,
    /// Direct raw-byte strided `[batch, m, k] x [batch, k, n]` packed SIMD GEMM (`batch > 1`).
    StridedBytesToF32,
    /// Parallel `pc`-block packing of a `K x nc_len` `B` strip from raw `&[u8]` into `pack_b_strip`.
    PackBStripBytes,
    /// Shared pre-packed `B` strip `[num_pc, nc_panels, kc * nr]` against raw-byte strided `A`.
    SharedPackedBBytes,
    /// Contiguous `[batch, m, k] x [batch, k, n]` `f64` cache-blocked GEMM.
    TiledF64,
    /// Generic synchronous range-sharded callback (`execute_parallel_items`) on persistent workers.
    ParallelCallback,
}

/// Cache-line-padded (`64`-byte aligned) parallel GEMM batch descriptor shared across [`GemmWorkerPool`] threads.
#[repr(align(64))]
#[derive(Debug, Clone, Copy, Default)]
pub struct GemmWorkDescriptor {
    /// Active kernel kind for this batch.
    kind: GemmWorkKind,
    /// Element type of raw byte inputs when streaming bytes.
    in_elem_type_raw: i32,
    /// Selected [`SimdIsaLevel`] micro-kernel variant.
    isa: SimdIsaLevel,
    /// When `true` and `in_elem_type_raw` is `F32`, rounds unpacked `f32` inputs to IEEE-754 RNE `bf16`.
    round_f32_to_bf16: bool,
    /// LHS buffer base address (`*const f32`, `*const u8`, or `*const f64` cast to `usize`).
    lhs_addr: usize,
    /// LHS buffer length in elements (or bytes for byte-streaming modes).
    lhs_len: usize,
    /// RHS buffer base address (`*const f32`, `*const u8`, or `*const f64` cast to `usize`).
    rhs_addr: usize,
    /// RHS buffer length in elements (or bytes for byte-streaming modes).
    rhs_len: usize,
    /// Output buffer base address (`*mut f32` or `*mut f64` cast to `usize`).
    out_addr: usize,
    /// Rows per batch matrix `M` (or `num_pc_blocks` during `PackBStripBytes`).
    m: usize,
    /// Contracting dimension `K`.
    k: usize,
    /// Columns per batch matrix `N`.
    n: usize,
    /// Current `jc` column-strip start offset inside `0..N` for shared-`B` modes.
    jc_offset: usize,
    /// Current `nc_len` valid column count in the shared `B` strip.
    nc_strip_len: usize,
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
    /// Total flattened output rows (`batch * m`) or `pc` blocks.
    total_rows: usize,
    /// Rows (or `pc` blocks) assigned per worker shard.
    rows_per_shard: usize,
    /// Total active shards for this batch (`2..=worker_count + 1`).
    shard_count: usize,
    /// Strongly-typed range trampoline `(ctx_addr, start_item, item_count)` for `ParallelCallback`.
    callback_fn: Option<fn(usize, usize, usize)>,
}

/// Shared synchronization state inside [`GemmWorkerPool`].
#[derive(Debug)]
struct GemmPoolSyncState {
    /// Monotonically increasing batch generation counter (`0` at startup).
    generation: u64,
    /// Next unclaimed background shard index (`1..descriptor.shard_count`) in `generation`.
    next_bg_shard: usize,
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
}

/// Persistent, NUMA-aware, zero-busy-wait multi-threaded GEMM worker pool (`GemmWorkerPool`).
#[derive(Debug)]
pub struct GemmWorkerPool {
    /// Shared synchronization state and work descriptor slot.
    shared: Arc<GemmPoolShared>,
    /// Background OS worker thread handles joined deterministically on [`Drop`].
    workers: Vec<JoinHandle<()>>,
    /// Serialization lock ensuring at most one parallel GEMM batch runs on this pool instance at a time.
    dispatch_lock: Mutex<()>,
}

/// Dynamic trampoline forwarding `(start_item, item_count)` to a stack-pinned
/// `&(dyn Fn(usize, usize) + Sync)` reference.
///
/// # Arguments
///
/// * `ctx_addr` - Address of stack-pinned `&(dyn Fn(usize, usize) + Sync)` fat-pointer reference.
/// * `start` - Inclusive sub-range start index.
/// * `len` - Sub-range item count.
fn parallel_callback_trampoline_dyn(ctx_addr: usize, start: usize, len: usize) {
    let fn_ptr = ctx_addr as *const &(dyn Fn(usize, usize) + Sync);
    // SAFETY: `ctx_addr` points to `body_ref` on the caller stack of `execute_parallel_items_dyn`,
    // which blocks inside `dispatch_descriptor` until all background shards finish.
    let closure_ref = unsafe { *fn_ptr };
    closure_ref(start, len);
}

impl GemmWorkerPool {
    /// Spawns a new persistent [`GemmWorkerPool`] with `bg_worker_count.clamp(1, 63)` background threads.
    ///
    /// # Arguments
    ///
    /// * `bg_worker_count` - Number of background worker threads (in addition to the calling thread).
    #[must_use]
    pub fn new(bg_worker_count: usize) -> Self {
        let count = bg_worker_count.clamp(1, 63);
        let shared = Arc::new(GemmPoolShared {
            state: Mutex::new(GemmPoolSyncState {
                generation: 0,
                next_bg_shard: 1,
                pending_bg_shards: 0,
                shutdown: false,
                descriptor: GemmWorkDescriptor::default(),
            }),
            work_cv: Condvar::new(),
            done_cv: Condvar::new(),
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

    /// Executes `body(start_item, item_count)` in parallel across up to `worker_count() + 1`
    /// persistent worker threads whenever `total_items >= 2 * min_items_per_shard`.
    ///
    /// Blocks synchronously until all worker shards complete before returning so `body` may safely
    /// borrow caller stack state (`&F: Sync`) without heap allocation or OS thread spawning.
    ///
    /// # Arguments
    ///
    /// * `total_items` - Total logical work items `[0 .. total_items)`.
    /// * `min_items_per_shard` - Minimum items per active worker thread (`>= 1`).
    /// * `body` - Thread-safe `Fn(start_item, item_count)` closure invoked on disjoint sub-ranges.
    pub fn execute_parallel_items<F>(&self, total_items: usize, min_items_per_shard: usize, body: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        let body_ref: &(dyn Fn(usize, usize) + Sync) = &body;
        self.execute_parallel_items_dyn(total_items, min_items_per_shard, body_ref);
    }

    /// Non-generic parallel shard dispatcher invoked by [`Self::execute_parallel_items`].
    ///
    /// # Arguments
    ///
    /// * `total_items` - Total logical work items `[0 .. total_items)`.
    /// * `min_items_per_shard` - Minimum items per active worker thread (`>= 1`).
    /// * `body_ref` - Dynamic thread-safe closure reference invoked on disjoint sub-ranges.
    fn execute_parallel_items_dyn(
        &self,
        total_items: usize,
        min_items_per_shard: usize,
        body_ref: &(dyn Fn(usize, usize) + Sync),
    ) {
        if total_items == 0 {
            return;
        }
        let min_chunk = min_items_per_shard.max(1);
        let max_threads = self.workers.len().saturating_add(1);
        let max_steal_shards = max_threads.saturating_mul(4);
        let active_shards = (total_items / min_chunk).clamp(1, max_steal_shards);
        if active_shards <= 1 || max_threads <= 1 {
            body_ref(0, total_items);
            return;
        }

        let items_per_shard = total_items.div_ceil(active_shards);
        let actual_shards = total_items.div_ceil(items_per_shard);
        let desc = GemmWorkDescriptor {
            kind: GemmWorkKind::ParallelCallback,
            lhs_addr: std::ptr::from_ref(&body_ref) as usize,
            total_rows: total_items,
            rows_per_shard: items_per_shard,
            shard_count: actual_shards,
            callback_fn: Some(parallel_callback_trampoline_dyn),
            ..GemmWorkDescriptor::default()
        };
        self.dispatch_descriptor(desc);
    }

    /// Executes one worker shard `shard_idx` described by `desc`.
    ///
    /// # Arguments
    ///
    /// * `desc` - Shared [`GemmWorkDescriptor`] for the current parallel GEMM batch.
    /// * `shard_idx` - Zero-based shard index assigned to the caller or worker thread.
    #[allow(clippy::too_many_lines)]
    fn run_descriptor_shard(desc: &GemmWorkDescriptor, shard_idx: usize) {
        let start_bm = shard_idx.saturating_mul(desc.rows_per_shard);
        if start_bm >= desc.total_rows {
            return;
        }
        let shard_rows = (desc.total_rows - start_bm).min(desc.rows_per_shard);

        if desc.kind == GemmWorkKind::PackBStripBytes {
            let elem_ty = ElementType::from_raw(desc.in_elem_type_raw).unwrap_or(ElementType::F32);
            let (_, nr) = desc.isa.microkernel_tile_mr_nr();
            let n_panels = desc.nc_strip_len.div_ceil(nr);
            let block_stride = n_panels * GEMM_KC * nr;
            let out_off = start_bm * block_stride;
            let out_len = shard_rows * block_stride;
            // SAFETY: `rhs_addr` points to immutable raw RHS bytes and each `shard_idx` writes a
            // strictly disjoint `[out_off .. out_off + out_len)` sub-slice of `pack_b_strip`.
            let (rhs_b, pack_b_sub) = unsafe {
                let r_ptr = desc.rhs_addr as *const u8;
                let o_ptr = (desc.out_addr as *mut f32).add(out_off);
                (
                    std::slice::from_raw_parts(r_ptr, desc.rhs_len),
                    std::slice::from_raw_parts_mut(o_ptr, out_len),
                )
            };
            let mut scratch = Vec::with_capacity(block_stride);
            for (local_blk, dst_blk) in pack_b_sub.chunks_exact_mut(block_stride).enumerate() {
                let pc = (start_bm + local_blk) * GEMM_KC;
                let kc_len = (desc.k - pc).min(GEMM_KC);
                let rhs_base = pc * desc.rhs_row_stride + desc.jc_offset * desc.rhs_col_stride;
                pack_panel_b_bytes_with_rounding(
                    elem_ty,
                    rhs_b,
                    rhs_base,
                    desc.rhs_row_stride,
                    desc.rhs_col_stride,
                    kc_len,
                    desc.nc_strip_len,
                    nr,
                    desc.round_f32_to_bf16,
                    &mut scratch,
                );
                dst_blk
                    .get_mut(..scratch.len())
                    .into_iter()
                    .for_each(|sub| sub.copy_from_slice(&scratch));
            }
            return;
        }

        let out_elem_offset = start_bm.saturating_mul(desc.n);
        let out_elem_len = shard_rows.saturating_mul(desc.n);

        match desc.kind {
            GemmWorkKind::PackedF32 => {
                // SAFETY: `lhs_addr`, `rhs_addr`, and `out_addr` come from live caller slices pinned
                // until `pending_bg_shards == 0`, and each `shard_idx` writes a strictly disjoint row range.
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
            GemmWorkKind::SharedPackedBBytes => {
                let elem_ty =
                    ElementType::from_raw(desc.in_elem_type_raw).unwrap_or(ElementType::F32);
                // SAFETY: `lhs_addr` is raw LHS bytes, `rhs_addr` is shared pre-packed `pack_b_strip`
                // `[f32]`, and `out_addr + out_elem_offset` is a disjoint mutable row range.
                let (lhs_b, packed_b_strip, out_sub) = unsafe {
                    let l_ptr = desc.lhs_addr as *const u8;
                    let r_ptr = desc.rhs_addr as *const f32;
                    let o_ptr = (desc.out_addr as *mut f32).add(out_elem_offset);
                    (
                        std::slice::from_raw_parts(l_ptr, desc.lhs_len),
                        std::slice::from_raw_parts(r_ptr, desc.rhs_len),
                        std::slice::from_raw_parts_mut(o_ptr, out_elem_len),
                    )
                };
                compute_byte_rows_against_shared_packed_b_f32(
                    elem_ty,
                    lhs_b,
                    packed_b_strip,
                    desc.k,
                    desc.n,
                    desc.jc_offset,
                    desc.nc_strip_len,
                    desc.lhs_row_stride,
                    desc.lhs_col_stride,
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
            GemmWorkKind::ParallelCallback => {
                if let Some(cb) = desc.callback_fn {
                    cb(desc.lhs_addr, start_bm, shard_rows);
                }
            }
            GemmWorkKind::Idle | GemmWorkKind::PackBStripBytes => {}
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
            let (desc, first_shard) = {
                let mut guard = shared.state.lock();
                while !guard.shutdown
                    && (guard.generation == seen_gen
                        || guard.next_bg_shard >= guard.descriptor.shard_count)
                {
                    seen_gen = guard.generation;
                    shared.work_cv.wait(&mut guard);
                }
                if guard.shutdown {
                    return;
                }
                seen_gen = guard.generation;
                let claimed = guard.next_bg_shard;
                guard.next_bg_shard += 1;
                (guard.descriptor, claimed)
            };

            let mut current_shard = first_shard;
            loop {
                Self::run_descriptor_shard(&desc, current_shard);
                let (all_done, next_claimed) = {
                    let mut guard = shared.state.lock();
                    guard.pending_bg_shards = guard.pending_bg_shards.saturating_sub(1);
                    let outcome = if guard.pending_bg_shards == 0 {
                        (true, None)
                    } else if guard.next_bg_shard < desc.shard_count {
                        let idx = guard.next_bg_shard;
                        guard.next_bg_shard += 1;
                        (false, Some(idx))
                    } else {
                        (false, None)
                    };
                    drop(guard);
                    outcome
                };
                if all_done {
                    shared.done_cv.notify_one();
                }
                if let Some(idx) = next_claimed {
                    current_shard = idx;
                } else {
                    break;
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
        let Some(_serial) = self.dispatch_lock.try_lock() else {
            for shard_idx in 0..desc.shard_count {
                Self::run_descriptor_shard(&desc, shard_idx);
            }
            return;
        };
        let bg_needed = desc.shard_count - 1;
        {
            let mut guard = self.shared.state.lock();
            guard.next_bg_shard = 1;
            guard.descriptor = desc;
            guard.pending_bg_shards = bg_needed;
            guard.generation = guard.generation.wrapping_add(1);
            drop(guard);
            if bg_needed < self.workers.len() {
                for _ in 0..bg_needed {
                    self.shared.work_cv.notify_one();
                }
            } else {
                self.shared.work_cv.notify_all();
            }
        }
        Self::run_descriptor_shard(&desc, 0);
        loop {
            let next_claimed = {
                let mut guard = self.shared.state.lock();
                let claimed = if guard.next_bg_shard < desc.shard_count {
                    let idx = guard.next_bg_shard;
                    guard.next_bg_shard += 1;
                    Some(idx)
                } else {
                    None
                };
                drop(guard);
                claimed
            };
            if let Some(idx) = next_claimed {
                Self::run_descriptor_shard(&desc, idx);
                let done = {
                    let mut guard = self.shared.state.lock();
                    guard.pending_bg_shards = guard.pending_bg_shards.saturating_sub(1);
                    let z = guard.pending_bg_shards == 0;
                    drop(guard);
                    z
                };
                if done {
                    break;
                }
            } else {
                break;
            }
        }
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

/// Returns the process-global NUMA-aware persistent [`GemmWorkerPool`] initialized once on first parallel GEMM.
#[must_use]
pub fn global_gemm_worker_pool() -> &'static GemmWorkerPool {
    static POOL: OnceLock<GemmWorkerPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let sysfs_cpulist = std::fs::read_to_string("/sys/devices/system/node/node0/cpulist").ok();
        let cfg = resolved_global_init_config();
        let explicit_ov = cfg
            .extra_flags
            .get("xla_tpu_host_gemm_threads")
            .map(String::as_str);
        let host_threads =
            std::thread::available_parallelism().map_or(4, std::num::NonZeroUsize::get);
        let default_workers = host_threads.clamp(2, 32);
        let resolved =
            resolve_numa_gemm_worker_count(sysfs_cpulist.as_deref(), explicit_ov, host_threads)
                .map_or(default_workers, WorkerThreadCount::as_usize);
        GemmWorkerPool::new(resolved.saturating_sub(1).max(1))
    })
}

thread_local! {
    /// Active `(spmd_shard_index, num_active_spmd_devices)` bound on the current thread during
    /// multi-chip SPMD dispatch (`None` during single-device execution).
    static CURRENT_SPMD_SUBTEAM: std::cell::Cell<Option<(usize, usize)>> =
        const { std::cell::Cell::new(None) };
}

/// RAII scope guard binding the calling thread to disjoint NUMA worker sub-team `shard_idx`
/// during multi-chip SPMD execution (`SpmdWorkerSubteamScope`).
#[derive(Debug)]
pub struct SpmdWorkerSubteamScope {
    /// Previous sub-team binding restored on `Drop`.
    prev: Option<(usize, usize)>,
}

impl SpmdWorkerSubteamScope {
    /// Enters an SPMD worker sub-team scope for `(shard_idx, num_spmd_devices)`, partitioning
    /// intra-chip GEMM worker threads into disjoint CCX/NUMA sub-teams so 4 SPMD chips never
    /// contend on [`GemmWorkerPool`]'s dispatch lock or oversubscribe host cores.
    ///
    /// # Arguments
    ///
    /// * `shard_idx` - Zero-based SPMD device shard ordinal (`0..num_spmd_devices`).
    /// * `num_spmd_devices` - Total concurrently active SPMD device shards (`>= 1`).
    #[must_use]
    pub fn enter(shard_idx: usize, num_spmd_devices: usize) -> Self {
        let next = if num_spmd_devices > 1 {
            Some((shard_idx, num_spmd_devices))
        } else {
            None
        };
        let prev = CURRENT_SPMD_SUBTEAM.with(|cell| cell.replace(next));
        Self { prev }
    }
}

impl Drop for SpmdWorkerSubteamScope {
    fn drop(&mut self) {
        CURRENT_SPMD_SUBTEAM.with(|cell| cell.set(self.prev));
    }
}

/// Returns the disjoint 4-way SPMD sub-team [`GemmWorkerPool`] for `shard_idx`
/// (`workers_per_chip = total_physical_workers / 4`).
///
/// # Arguments
///
/// * `shard_idx` - Zero-based SPMD device shard ordinal.
#[must_use]
pub fn spmd_subteam_gemm_worker_pool(shard_idx: usize) -> &'static GemmWorkerPool {
    static SUBTEAMS: OnceLock<[GemmWorkerPool; 4]> = OnceLock::new();
    let pools = SUBTEAMS.get_or_init(|| {
        let total_threads = global_gemm_worker_pool().worker_count().saturating_add(1);
        let bg_per_chip = (total_threads / 4).saturating_sub(1).max(1);
        std::array::from_fn(|_| GemmWorkerPool::new(bg_per_chip))
    });
    match shard_idx & 3 {
        0 => &pools[0],
        1 => &pools[1],
        2 => &pools[2],
        _ => &pools[3],
    }
}

/// Returns the active [`GemmWorkerPool`] for the calling thread: a disjoint sub-team pool when
/// inside a multi-device [`SpmdWorkerSubteamScope`], or [`global_gemm_worker_pool`] otherwise.
#[must_use]
pub fn active_gemm_worker_pool() -> &'static GemmWorkerPool {
    CURRENT_SPMD_SUBTEAM
        .with(std::cell::Cell::get)
        .map_or_else(global_gemm_worker_pool, |(idx, _)| {
            spmd_subteam_gemm_worker_pool(idx)
        })
}

/// Returns the effective parallel GEMM MAC threshold, raising the threshold inside a multi-device
/// [`SpmdWorkerSubteamScope`] to avoid nested `Condvar` barrier contention on small per-shard matrices.
#[must_use]
#[inline]
fn effective_gemm_parallel_threshold() -> usize {
    if CURRENT_SPMD_SUBTEAM.with(std::cell::Cell::get).is_some() {
        SPMD_SUBTEAM_GEMM_PARALLEL_THRESHOLD
    } else {
        GEMM_PARALLEL_THRESHOLD
    }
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
            .map_or(0.0_f32, decode_f8e4m3fn_lut),
        ElementType::F8E5M2 => raw
            .get(elem_idx)
            .copied()
            .map_or(0.0_f32, decode_f8e5m2_lut),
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
pub fn pack_panel_a(
    src: &[f32],
    row_stride: usize,
    col_stride: usize,
    mc_len: usize,
    kc_len: usize,
    mr: usize,
    dst: &mut Vec<f32>,
) {
    let mr_safe = mr.max(1);
    let panels = mc_len.div_ceil(mr_safe);
    let panel_elems = kc_len * mr_safe;
    let total = panels * panel_elems;
    dst.clear();
    dst.resize(total, 0.0_f32);
    if panel_elems == 0 {
        return;
    }
    for (p, panel_dst) in dst.chunks_exact_mut(panel_elems).enumerate() {
        let r_base = p * mr_safe;
        let r_valid = (mc_len - r_base).min(mr_safe);
        for (ki, dst_step) in panel_dst.chunks_exact_mut(mr_safe).enumerate() {
            let k_off = ki * col_stride;
            for (r, slot) in dst_step.iter_mut().take(r_valid).enumerate() {
                let idx = (r_base + r) * row_stride + k_off;
                *slot = src.get(idx).copied().unwrap_or(0.0_f32);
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
#[allow(clippy::too_many_arguments)]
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
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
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
    let mr_safe = mr.max(1);
    let panels = mc_len.div_ceil(mr_safe);
    let panel_elems = kc_len * mr_safe;
    let total = panels * panel_elems;
    dst.clear();
    dst.resize(total, 0.0_f32);
    if panel_elems == 0 {
        return;
    }
    match elem_type {
        ElementType::F32 => {
            if col_stride == 1 {
                for (p, panel_dst) in dst.chunks_exact_mut(panel_elems).enumerate() {
                    let r_base = p * mr_safe;
                    let r_valid = (mc_len - r_base).min(mr_safe);
                    for r in 0..r_valid {
                        let byte_off = (base_elem + (r_base + r) * row_stride) * 4;
                        let byte_end = byte_off + kc_len * 4;
                        if let Some(src_bytes) = raw.get(byte_off..byte_end) {
                            for (dst_step, chunk) in panel_dst
                                .chunks_exact_mut(mr_safe)
                                .zip(src_bytes.chunks_exact(4))
                            {
                                let &[b0, b1, b2, b3] =
                                    chunk.first_chunk::<4>().unwrap_or(&[0_u8; 4]);
                                let v = f32::from_le_bytes([b0, b1, b2, b3]);
                                let out_v = if round_f32_to_bf16 {
                                    round_f32_to_bf16_rne(v)
                                } else {
                                    v
                                };
                                dst_step
                                    .get_mut(r)
                                    .into_iter()
                                    .for_each(|slot| *slot = out_v);
                            }
                        } else {
                            for (ki, dst_step) in panel_dst.chunks_exact_mut(mr_safe).enumerate() {
                                let off = byte_off + ki * 4;
                                if let Some(&[b0, b1, b2, b3]) =
                                    raw.get(off..).and_then(|s| s.first_chunk::<4>())
                                {
                                    let v = f32::from_le_bytes([b0, b1, b2, b3]);
                                    let out_v = if round_f32_to_bf16 {
                                        round_f32_to_bf16_rne(v)
                                    } else {
                                        v
                                    };
                                    dst_step
                                        .get_mut(r)
                                        .into_iter()
                                        .for_each(|slot| *slot = out_v);
                                }
                            }
                        }
                    }
                }
            } else {
                for (p, panel_dst) in dst.chunks_exact_mut(panel_elems).enumerate() {
                    let r_base = p * mr_safe;
                    let r_valid = (mc_len - r_base).min(mr_safe);
                    for (ki, dst_step) in panel_dst.chunks_exact_mut(mr_safe).enumerate() {
                        let k_off = ki * col_stride;
                        for (r, slot) in dst_step.iter_mut().take(r_valid).enumerate() {
                            let off = (base_elem + (r_base + r) * row_stride + k_off) * 4;
                            if let Some(&[b0, b1, b2, b3]) =
                                raw.get(off..).and_then(|s| s.first_chunk::<4>())
                            {
                                let v = f32::from_le_bytes([b0, b1, b2, b3]);
                                *slot = if round_f32_to_bf16 {
                                    round_f32_to_bf16_rne(v)
                                } else {
                                    v
                                };
                            }
                        }
                    }
                }
            }
        }
        ElementType::Bf16 => {
            if col_stride == 1 {
                let mut stack_tmp = [0.0_f32; GEMM_KC];
                let mut heap_tmp = Vec::new();
                let row_tmp: &mut [f32] = stack_tmp.get_mut(..kc_len).map_or_else(
                    || {
                        heap_tmp.resize(kc_len, 0.0_f32);
                        heap_tmp.as_mut_slice()
                    },
                    |sub| sub,
                );
                for (p, panel_dst) in dst.chunks_exact_mut(panel_elems).enumerate() {
                    let r_base = p * mr_safe;
                    let r_valid = (mc_len - r_base).min(mr_safe);
                    for r in 0..r_valid {
                        let byte_off = (base_elem + (r_base + r) * row_stride) * 2;
                        let byte_end = byte_off + kc_len * 2;
                        if let Some(src_bytes) = raw.get(byte_off..byte_end) {
                            let _ = unpack_bf16_bytes_to_f32(src_bytes, row_tmp);
                            for (dst_step, &val) in
                                panel_dst.chunks_exact_mut(mr_safe).zip(row_tmp.iter())
                            {
                                dst_step.get_mut(r).into_iter().for_each(|slot| *slot = val);
                            }
                        } else {
                            for (ki, dst_step) in panel_dst.chunks_exact_mut(mr_safe).enumerate() {
                                let off = byte_off + ki * 2;
                                if let Some(&[b0, b1]) =
                                    raw.get(off..).and_then(|s| s.first_chunk::<2>())
                                {
                                    let val = f32::from_bits(
                                        u32::from(u16::from_le_bytes([b0, b1])) << 16,
                                    );
                                    dst_step.get_mut(r).into_iter().for_each(|slot| *slot = val);
                                }
                            }
                        }
                    }
                }
            } else {
                for (p, panel_dst) in dst.chunks_exact_mut(panel_elems).enumerate() {
                    let r_base = p * mr_safe;
                    let r_valid = (mc_len - r_base).min(mr_safe);
                    for (ki, dst_step) in panel_dst.chunks_exact_mut(mr_safe).enumerate() {
                        let k_off = ki * col_stride;
                        for (r, slot) in dst_step.iter_mut().take(r_valid).enumerate() {
                            let off = (base_elem + (r_base + r) * row_stride + k_off) * 2;
                            if let Some(&[b0, b1]) =
                                raw.get(off..).and_then(|s| s.first_chunk::<2>())
                            {
                                *slot =
                                    f32::from_bits(u32::from(u16::from_le_bytes([b0, b1])) << 16);
                            }
                        }
                    }
                }
            }
        }
        ElementType::F8E4M3Fn => {
            if col_stride == 1 {
                let mut stack_tmp = [0.0_f32; GEMM_KC];
                let mut heap_tmp = Vec::new();
                let row_tmp: &mut [f32] = stack_tmp.get_mut(..kc_len).map_or_else(
                    || {
                        heap_tmp.resize(kc_len, 0.0_f32);
                        heap_tmp.as_mut_slice()
                    },
                    |sub| sub,
                );
                for (p, panel_dst) in dst.chunks_exact_mut(panel_elems).enumerate() {
                    let r_base = p * mr_safe;
                    let r_valid = (mc_len - r_base).min(mr_safe);
                    for r in 0..r_valid {
                        let elem_off = base_elem + (r_base + r) * row_stride;
                        if let Some(src_bytes) = raw.get(elem_off..elem_off + kc_len) {
                            let _ = unpack_f8e4m3fn_slice_to_f32(src_bytes, row_tmp);
                            for (dst_step, &val) in
                                panel_dst.chunks_exact_mut(mr_safe).zip(row_tmp.iter())
                            {
                                dst_step.get_mut(r).into_iter().for_each(|slot| *slot = val);
                            }
                        } else {
                            for (ki, dst_step) in panel_dst.chunks_exact_mut(mr_safe).enumerate() {
                                let val = raw
                                    .get(elem_off + ki)
                                    .copied()
                                    .map_or(0.0_f32, decode_f8e4m3fn_lut);
                                dst_step.get_mut(r).into_iter().for_each(|slot| *slot = val);
                            }
                        }
                    }
                }
            } else {
                for (p, panel_dst) in dst.chunks_exact_mut(panel_elems).enumerate() {
                    let r_base = p * mr_safe;
                    let r_valid = (mc_len - r_base).min(mr_safe);
                    for (ki, dst_step) in panel_dst.chunks_exact_mut(mr_safe).enumerate() {
                        let k_off = ki * col_stride;
                        for (r, slot) in dst_step.iter_mut().take(r_valid).enumerate() {
                            let elem_idx = base_elem + (r_base + r) * row_stride + k_off;
                            *slot = raw
                                .get(elem_idx)
                                .copied()
                                .map_or(0.0_f32, decode_f8e4m3fn_lut);
                        }
                    }
                }
            }
        }
        _ => {
            for (p, panel_dst) in dst.chunks_exact_mut(panel_elems).enumerate() {
                let r_base = p * mr_safe;
                let r_valid = (mc_len - r_base).min(mr_safe);
                for (ki, dst_step) in panel_dst.chunks_exact_mut(mr_safe).enumerate() {
                    let k_off = ki * col_stride;
                    for (r, slot) in dst_step.iter_mut().take(r_valid).enumerate() {
                        let elem_idx = base_elem + (r_base + r) * row_stride + k_off;
                        *slot = decode_raw_elem_to_f32(elem_type, raw, elem_idx);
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
pub fn pack_panel_b(
    src: &[f32],
    row_stride: usize,
    col_stride: usize,
    kc_len: usize,
    nc_len: usize,
    nr: usize,
    dst: &mut Vec<f32>,
) {
    let nr_safe = nr.max(1);
    let panels = nc_len.div_ceil(nr_safe);
    let panel_elems = kc_len * nr_safe;
    let total = panels * panel_elems;
    dst.clear();
    dst.resize(total, 0.0_f32);
    if panel_elems == 0 {
        return;
    }
    for (p, panel_dst) in dst.chunks_exact_mut(panel_elems).enumerate() {
        let c_base = p * nr_safe;
        let c_valid = (nc_len - c_base).min(nr_safe);
        if col_stride == 1 {
            for (ki, dst_row) in panel_dst.chunks_exact_mut(nr_safe).enumerate() {
                let src_base = ki * row_stride + c_base;
                if let Some(src_slice) = src.get(src_base..src_base + c_valid) {
                    dst_row
                        .get_mut(..c_valid)
                        .into_iter()
                        .for_each(|sub| sub.copy_from_slice(src_slice));
                } else {
                    for (c, slot) in dst_row.iter_mut().take(c_valid).enumerate() {
                        *slot = src.get(src_base + c).copied().unwrap_or(0.0_f32);
                    }
                }
            }
        } else {
            for (ki, dst_row) in panel_dst.chunks_exact_mut(nr_safe).enumerate() {
                let r_off = ki * row_stride;
                for (c, slot) in dst_row.iter_mut().take(c_valid).enumerate() {
                    let idx = r_off + (c_base + c) * col_stride;
                    *slot = src.get(idx).copied().unwrap_or(0.0_f32);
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
#[allow(clippy::too_many_arguments)]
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
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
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
    let nr_safe = nr.max(1);
    let panels = nc_len.div_ceil(nr_safe);
    let panel_elems = kc_len * nr_safe;
    let total = panels * panel_elems;
    dst.clear();
    dst.resize(total, 0.0_f32);
    if panel_elems == 0 {
        return;
    }
    match elem_type {
        ElementType::F32 => {
            for (p, panel_dst) in dst.chunks_exact_mut(panel_elems).enumerate() {
                let c_base = p * nr_safe;
                let c_valid = (nc_len - c_base).min(nr_safe);
                if col_stride == 1 && !round_f32_to_bf16 {
                    for (ki, dst_row) in panel_dst.chunks_exact_mut(nr_safe).enumerate() {
                        let byte_off = (base_elem + ki * row_stride + c_base) * 4;
                        let byte_end = byte_off + c_valid * 4;
                        if let (Some(src_b), Some(dst_sub)) =
                            (raw.get(byte_off..byte_end), dst_row.get_mut(..c_valid))
                        {
                            bytemuck::cast_slice_mut::<f32, u8>(dst_sub).copy_from_slice(src_b);
                        } else {
                            for (c, slot) in dst_row.iter_mut().take(c_valid).enumerate() {
                                let off = byte_off + c * 4;
                                if let Some(&[b0, b1, b2, b3]) =
                                    raw.get(off..).and_then(|s| s.first_chunk::<4>())
                                {
                                    *slot = f32::from_le_bytes([b0, b1, b2, b3]);
                                }
                            }
                        }
                    }
                } else {
                    for (ki, dst_row) in panel_dst.chunks_exact_mut(nr_safe).enumerate() {
                        let r_off = base_elem + ki * row_stride;
                        for (c, slot) in dst_row.iter_mut().take(c_valid).enumerate() {
                            let off = (r_off + (c_base + c) * col_stride) * 4;
                            if let Some(&[b0, b1, b2, b3]) =
                                raw.get(off..).and_then(|s| s.first_chunk::<4>())
                            {
                                let v = f32::from_le_bytes([b0, b1, b2, b3]);
                                *slot = if round_f32_to_bf16 {
                                    round_f32_to_bf16_rne(v)
                                } else {
                                    v
                                };
                            }
                        }
                    }
                }
            }
        }
        ElementType::Bf16 => {
            for (p, panel_dst) in dst.chunks_exact_mut(panel_elems).enumerate() {
                let c_base = p * nr_safe;
                let c_valid = (nc_len - c_base).min(nr_safe);
                if col_stride == 1 {
                    for (ki, dst_row) in panel_dst.chunks_exact_mut(nr_safe).enumerate() {
                        let byte_off = (base_elem + ki * row_stride + c_base) * 2;
                        let byte_end = byte_off + c_valid * 2;
                        if let (Some(src_b), Some(dst_sub)) =
                            (raw.get(byte_off..byte_end), dst_row.get_mut(..c_valid))
                        {
                            let _ = unpack_bf16_bytes_to_f32(src_b, dst_sub);
                        } else {
                            for (c, slot) in dst_row.iter_mut().take(c_valid).enumerate() {
                                let off = byte_off + c * 2;
                                if let Some(&[b0, b1]) =
                                    raw.get(off..).and_then(|s| s.first_chunk::<2>())
                                {
                                    *slot = f32::from_bits(
                                        u32::from(u16::from_le_bytes([b0, b1])) << 16,
                                    );
                                }
                            }
                        }
                    }
                } else {
                    for (ki, dst_row) in panel_dst.chunks_exact_mut(nr_safe).enumerate() {
                        let r_off = base_elem + ki * row_stride;
                        for (c, slot) in dst_row.iter_mut().take(c_valid).enumerate() {
                            let off = (r_off + (c_base + c) * col_stride) * 2;
                            if let Some(&[b0, b1]) =
                                raw.get(off..).and_then(|s| s.first_chunk::<2>())
                            {
                                *slot =
                                    f32::from_bits(u32::from(u16::from_le_bytes([b0, b1])) << 16);
                            }
                        }
                    }
                }
            }
        }
        ElementType::F8E4M3Fn => {
            for (p, panel_dst) in dst.chunks_exact_mut(panel_elems).enumerate() {
                let c_base = p * nr_safe;
                let c_valid = (nc_len - c_base).min(nr_safe);
                if col_stride == 1 {
                    for (ki, dst_row) in panel_dst.chunks_exact_mut(nr_safe).enumerate() {
                        let elem_off = base_elem + ki * row_stride + c_base;
                        if let (Some(src_b), Some(dst_sub)) = (
                            raw.get(elem_off..elem_off + c_valid),
                            dst_row.get_mut(..c_valid),
                        ) {
                            let _ = unpack_f8e4m3fn_slice_to_f32(src_b, dst_sub);
                        } else {
                            for (c, slot) in dst_row.iter_mut().take(c_valid).enumerate() {
                                *slot = raw
                                    .get(elem_off + c)
                                    .copied()
                                    .map_or(0.0_f32, decode_f8e4m3fn_lut);
                            }
                        }
                    }
                } else {
                    for (ki, dst_row) in panel_dst.chunks_exact_mut(nr_safe).enumerate() {
                        let r_off = base_elem + ki * row_stride;
                        for (c, slot) in dst_row.iter_mut().take(c_valid).enumerate() {
                            let elem_idx = r_off + (c_base + c) * col_stride;
                            *slot = raw
                                .get(elem_idx)
                                .copied()
                                .map_or(0.0_f32, decode_f8e4m3fn_lut);
                        }
                    }
                }
            }
        }
        _ => {
            for (p, panel_dst) in dst.chunks_exact_mut(panel_elems).enumerate() {
                let c_base = p * nr_safe;
                let c_valid = (nc_len - c_base).min(nr_safe);
                for (ki, dst_row) in panel_dst.chunks_exact_mut(nr_safe).enumerate() {
                    let r_off = base_elem + ki * row_stride;
                    for (c, slot) in dst_row.iter_mut().take(c_valid).enumerate() {
                        let elem_idx = r_off + (c_base + c) * col_stride;
                        *slot = decode_raw_elem_to_f32(elem_type, raw, elem_idx);
                    }
                }
            }
        }
    }
}

/// Multiplies pre-packed `MC x KC` `pack_a` against pre-packed `KC x NC` `pack_b` and writes or
/// accumulates into `out_slice` starting at `(local_row_base, n0)`.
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
/// * `overwrite_c` - When `true` (`pc == 0`), overwrites destination cells; when `false`, adds onto `out_slice`.
/// * `out_slice` - Mutable output matrix row-shard slice.
#[allow(clippy::too_many_arguments)]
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
    overwrite_c: bool,
    out_slice: &mut [f32],
) {
    let (mr, nr) = isa.microkernel_tile_mr_nr();
    if kc_len == 0 {
        return;
    }
    let a_panel_len = kc_len * mr;
    let b_panel_len = kc_len * nr;
    let m_panels = mc_len.div_ceil(mr);
    let n_panels = nc_len.div_ceil(nr);
    let mut c_tile = [0.0_f32; 384];

    for (jp, rhs_micro) in pack_b.chunks_exact(b_panel_len).take(n_panels).enumerate() {
        let jr = jp * nr;
        let cols_valid = (nc_len - jr).min(nr);
        for (ip, lhs_micro) in pack_a.chunks_exact(a_panel_len).take(m_panels).enumerate() {
            let ir = ip * mr;
            let rows_valid = (mc_len - ir).min(mr);

            let _ = accumulate_f32_block_microkernel_checked(
                isa,
                lhs_micro,
                rhs_micro,
                kc_len,
                true,
                &mut c_tile,
            );

            for (r, tile_row) in c_tile.chunks_exact(nr).take(rows_valid).enumerate() {
                let c_row_off = (local_row_base + ir + r) * n_total + (n0 + jr);
                if overwrite_c {
                    out_slice
                        .get_mut(c_row_off..c_row_off + cols_valid)
                        .zip(tile_row.get(..cols_valid))
                        .into_iter()
                        .for_each(|(dst_row, src_row)| dst_row.copy_from_slice(src_row));
                } else {
                    for (dst_elem, &tile_sum) in out_slice
                        .iter_mut()
                        .skip(c_row_off)
                        .take(cols_valid)
                        .zip(tile_row.iter())
                    {
                        *dst_elem += tile_sum;
                    }
                }
            }
        }
    }
}

/// Multiplies all `num_pc` `K`-blocks of pre-packed `MC x K` `pack_a_all` against pre-packed
/// `K x nc_strip_len` `packed_b_strip`, accumulating across `pc_blk = 0..num_pc` inside an
/// L1-resident micro-tile before writing `out_slice` once.
///
/// Preserves the exact [`crate::types::AccumulationTreeOrder::SystolicTile128`] IEEE-754 `f32`
/// reduction order (`(((0.0 + s_0) + s_1) + ...)`) while cutting output-matrix cache traffic by `num_pc`x.
///
/// # Arguments
///
/// * `pack_a_all` - Pre-packed `[num_pc, m_panels, GEMM_KC * mr]` LHS blocks for `mc_len` rows.
/// * `packed_b_strip` - Pre-packed `[num_pc, n_panels, GEMM_KC * nr]` shared RHS strip.
/// * `mc_len` - Valid row count in `pack_a_all`.
/// * `k` - Total contraction depth `K`.
/// * `nc_strip_len` - Valid column count in `packed_b_strip`.
/// * `n_total` - Row stride of `out_slice` (full matrix column count `N`).
/// * `local_row_base` - Starting local row offset inside `out_slice`.
/// * `jc_offset` - Starting column offset inside `out_slice`.
/// * `isa` - Active [`SimdIsaLevel`] micro-kernel variant.
/// * `out_slice` - Mutable `[row_count, n_total]` output slice owned by this worker shard.
#[allow(clippy::too_many_arguments)]
fn multiply_all_pc_panels_into_c(
    pack_a_all: &[f32],
    packed_b_strip: &[f32],
    mc_len: usize,
    k: usize,
    nc_strip_len: usize,
    n_total: usize,
    local_row_base: usize,
    jc_offset: usize,
    isa: SimdIsaLevel,
    out_slice: &mut [f32],
) {
    let (mr, nr) = isa.microkernel_tile_mr_nr();
    if k == 0 {
        return;
    }
    let m_panels = mc_len.div_ceil(mr);
    let n_panels = nc_strip_len.div_ceil(nr);
    let num_pc = k.div_ceil(GEMM_KC);
    let a_block_stride = m_panels * GEMM_KC * mr;
    let b_block_stride = n_panels * GEMM_KC * nr;
    let mut acc_tile = [0.0_f32; 384];

    for jp in 0..n_panels {
        let jr = jp * nr;
        let cols_valid = (nc_strip_len - jr).min(nr);
        for ip in 0..m_panels {
            let ir = ip * mr;
            let rows_valid = (mc_len - ir).min(mr);
            for pc_blk in 0..num_pc {
                let pc = pc_blk * GEMM_KC;
                let kc_len = (k - pc).min(GEMM_KC);
                let a_panel_len = kc_len * mr;
                let b_panel_len = kc_len * nr;
                let a_off = pc_blk * a_block_stride + ip * a_panel_len;
                let b_off = pc_blk * b_block_stride + jp * b_panel_len;
                if pc_blk + 1 < num_pc {
                    pack_a_all
                        .get(a_off + a_block_stride)
                        .into_iter()
                        .for_each(|next_a| {
                            super::simd_microkernels::prefetch_read_l1(
                                std::ptr::from_ref(next_a).cast::<u8>(),
                            );
                        });
                    packed_b_strip
                        .get(b_off + b_block_stride)
                        .into_iter()
                        .for_each(|next_b| {
                            super::simd_microkernels::prefetch_read_l1(
                                std::ptr::from_ref(next_b).cast::<u8>(),
                            );
                        });
                }
                let lhs_micro = pack_a_all.get(a_off..a_off + a_panel_len).unwrap_or(&[]);
                let rhs_micro = packed_b_strip
                    .get(b_off..b_off + b_panel_len)
                    .unwrap_or(&[]);
                let _ = accumulate_f32_block_microkernel_checked(
                    isa,
                    lhs_micro,
                    rhs_micro,
                    kc_len,
                    pc_blk == 0,
                    &mut acc_tile,
                );
            }
            for (r, tile_row) in acc_tile.chunks_exact(nr).take(rows_valid).enumerate() {
                let c_row_off = (local_row_base + ir + r) * n_total + (jc_offset + jr);
                out_slice
                    .get_mut(c_row_off..c_row_off + cols_valid)
                    .zip(tile_row.get(..cols_valid))
                    .into_iter()
                    .for_each(|(dst_row, src_row)| dst_row.copy_from_slice(src_row));
            }
        }
    }
}

/// Returns `true` when `num_pc` `KC = 128` blocks (`<= 16`, i.e., `K <= 2048`) fit inside a
/// worker core's private L2 cache (`<= 1 MiB`) for single-write output tile accumulation.
///
/// # Arguments
///
/// * `num_pc` - Number of `GEMM_KC` blocks along `K`.
#[inline]
const fn in_l2_window(num_pc: usize) -> bool {
    num_pc > 0 && num_pc <= 16
}

/// Multiplies a single-batch raw-byte strided `A` row shard against a shared L3-resident
/// pre-packed `B` column strip (`[num_pc_blocks, n_panels, kc * nr]`).
///
/// # Arguments
///
/// * `in_elem_type` - Source [`ElementType`] of `lhs_bytes`.
/// * `lhs_bytes` - Raw little-endian left-hand tensor bytes.
/// * `packed_b_strip` - Pre-packed shared `B` column strip across all `pc` blocks.
/// * `k` - Contraction dimension `K`.
/// * `n` - Output column dimension `N`.
/// * `jc_offset` - Starting output column of this `B` strip.
/// * `nc_strip_len` - Column width of this `B` strip.
/// * `lhs_row_stride` - Element stride along `M` in `lhs_bytes`.
/// * `lhs_col_stride` - Element stride along `K` in `lhs_bytes`.
/// * `start_row` - Global starting row index in `lhs_bytes` for this worker shard.
/// * `isa` - Active [`SimdIsaLevel`] micro-kernel variant.
/// * `round_f32_to_bf16` - Whether `F32` inputs must undergo XLA-TPU `DefaultBf16` RNE rounding.
/// * `out_slice` - Mutable `[row_count, n]` output slice owned by this worker shard.
#[allow(clippy::too_many_arguments)]
fn compute_byte_rows_against_shared_packed_b_f32(
    in_elem_type: ElementType,
    lhs_bytes: &[u8],
    packed_b_strip: &[f32],
    k: usize,
    n: usize,
    jc_offset: usize,
    nc_strip_len: usize,
    lhs_row_stride: usize,
    lhs_col_stride: usize,
    start_row: usize,
    isa: SimdIsaLevel,
    round_f32_to_bf16: bool,
    out_slice: &mut [f32],
) {
    let (mr, nr) = isa.microkernel_tile_mr_nr();
    let mc_step = (GEMM_MC / mr).max(1) * mr;
    let row_count = out_slice.len() / n.max(1);
    let n_panels = nc_strip_len.div_ceil(nr);
    let b_block_stride = n_panels * GEMM_KC * nr;
    let num_pc = k.div_ceil(GEMM_KC);

    if in_l2_window(num_pc) {
        let eff_mc = row_count.min(mc_step);
        let max_m_panels = eff_mc.div_ceil(mr);
        let a_max_stride = max_m_panels * GEMM_KC * mr;
        let mut pack_a_all = vec![0.0_f32; num_pc * a_max_stride];
        let mut pack_a_tmp = Vec::with_capacity(a_max_stride);
        let mut ic = 0_usize;
        while ic < row_count {
            let mc_len = (row_count - ic).min(mc_step);
            let m_panels = mc_len.div_ceil(mr);
            let a_block_stride = m_panels * GEMM_KC * mr;
            for pc_blk in 0..num_pc {
                let pc = pc_blk * GEMM_KC;
                let kc_len = (k - pc).min(GEMM_KC);
                let lhs_base = (start_row + ic) * lhs_row_stride + pc * lhs_col_stride;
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
                    &mut pack_a_tmp,
                );
                let dst_off = pc_blk * a_block_stride;
                pack_a_all
                    .get_mut(dst_off..dst_off + pack_a_tmp.len())
                    .into_iter()
                    .for_each(|dst_sub| dst_sub.copy_from_slice(&pack_a_tmp));
            }
            multiply_all_pc_panels_into_c(
                &pack_a_all,
                packed_b_strip,
                mc_len,
                k,
                nc_strip_len,
                n,
                ic,
                jc_offset,
                isa,
                out_slice,
            );
            ic += mc_len;
        }
        return;
    }

    let mut pack_a =
        Vec::with_capacity(row_count.min(mc_step).div_ceil(mr) * k.clamp(1, GEMM_KC) * mr);
    let mut ic = 0_usize;
    while ic < row_count {
        let mc_len = (row_count - ic).min(mc_step);
        let mut pc = 0_usize;
        let mut pc_blk = 0_usize;
        while pc < k {
            let kc_len = (k - pc).min(GEMM_KC);
            let lhs_base = (start_row + ic) * lhs_row_stride + pc * lhs_col_stride;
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
            let b_off = pc_blk * b_block_stride;
            let b_len = n_panels * kc_len * nr;
            let b_panel = packed_b_strip.get(b_off..b_off + b_len).unwrap_or(&[]);
            multiply_packed_panels_into_c(
                &pack_a,
                b_panel,
                mc_len,
                kc_len,
                nc_strip_len,
                n,
                ic,
                jc_offset,
                isa,
                pc_blk == 0,
                out_slice,
            );
            pc += kc_len;
            pc_blk += 1;
        }
        ic += mc_len;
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
#[allow(clippy::too_many_arguments)]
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
    let kc_panel_cap = k.clamp(1, GEMM_KC);
    let mut pack_a = Vec::with_capacity(row_count.min(mc_step).div_ceil(mr) * kc_panel_cap * mr);
    let mut pack_b = Vec::with_capacity(kc_panel_cap * n.min(nc_step).div_ceil(nr) * nr);

    let mut local_row = 0_usize;
    while local_row < row_count {
        let (b_idx, m_in_batch) = ((start_bm + local_row) / m, (start_bm + local_row) % m);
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
                        pc == 0,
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

/// Looks up or populates an immutable [`PackedPanelCache`] entry for a single `(jc, pc)` `B` block.
///
/// # Arguments
///
/// * `slab_token` - Monotonic immutable HBM slab token for `rhs_bytes`.
/// * `in_elem_type` - Source element data type (`F32`, `Bf16`, `F16`, `F8*`, `S8`, etc.).
/// * `rhs_bytes` - Raw right-hand HBM byte buffer.
/// * `rhs_base` - Starting element offset of the `(jc, pc)` panel inside `rhs_bytes`.
/// * `rhs_row_stride` - Element stride between `K` rows in `rhs_bytes`.
/// * `rhs_col_stride` - Element stride between `N` columns in `rhs_bytes`.
/// * `k` - Total shared contraction dimension (`K`).
/// * `n` - Total output columns per batch matrix (`N`).
/// * `jc` - Column block offset along `N`.
/// * `pc` - Depth block offset along `K`.
/// * `kc_len` - Active panel depth (`<= GEMM_KC`).
/// * `nc_len` - Active panel column count (`<= nc_step`).
/// * `nc_step` - Maximum column block capacity.
/// * `nr` - Register micro-tile column width.
/// * `round_f32_to_bf16` - Whether `F32` inputs round to `BF16` RNE during packing.
/// * `isa` - Selected [`SimdIsaLevel`] micro-kernel variant.
#[allow(clippy::too_many_arguments)]
fn lookup_or_cache_strided_b_panel(
    slab_token: u64,
    in_elem_type: ElementType,
    rhs_bytes: &[u8],
    rhs_base: usize,
    rhs_row_stride: usize,
    rhs_col_stride: usize,
    k: usize,
    n: usize,
    jc: usize,
    pc: usize,
    kc_len: usize,
    nc_len: usize,
    nc_step: usize,
    nr: usize,
    round_f32_to_bf16: bool,
    isa: SimdIsaLevel,
) -> Arc<Vec<f32>> {
    let cache_key = PackedPanelCacheKey {
        immutable_token: slab_token,
        k,
        n,
        jc_offset: jc.wrapping_add(pc << 32),
        nc_len,
        rhs_row_stride,
        rhs_col_stride,
        in_elem_type_raw: in_elem_type.as_raw(),
        round_f32_to_bf16,
        isa_raw: isa.as_raw(),
    };
    let hit = global_packed_panel_cache().lock().get(&cache_key);
    hit.unwrap_or_else(|| {
        let mut fresh_panel = Vec::with_capacity(GEMM_KC * nc_step);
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
            &mut fresh_panel,
        );
        let arc = Arc::new(fresh_panel);
        global_packed_panel_cache()
            .lock()
            .insert(cache_key, Arc::clone(&arc));
        arc
    })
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
    let mut pack_a =
        Vec::with_capacity(row_count.min(mc_step).div_ceil(mr) * k.clamp(1, GEMM_KC) * mr);
    let mut pack_b = Vec::new();

    let mut local_row = 0_usize;
    while local_row < row_count {
        let (b_idx, m_in_batch) = ((start_bm + local_row) / m, (start_bm + local_row) % m);
        let batch_rows = (m - m_in_batch).min(row_count - local_row);
        let lhs_b_base = b_idx * lhs_batch_stride;
        let rhs_b_base = b_idx * rhs_batch_stride;
        let slab_token = (b_idx == 0)
            .then(|| super::core_engine::lookup_immutable_hbm_slab_token(rhs_bytes))
            .flatten();

        let mut jc = 0_usize;
        while jc < n {
            let nc_len = (n - jc).min(nc_step);
            let mut pc = 0_usize;
            while pc < k {
                let kc_len = (k - pc).min(GEMM_KC);
                let rhs_base = rhs_b_base + pc * rhs_row_stride + jc * rhs_col_stride;
                let cached_panel = slab_token.map(|tok| {
                    lookup_or_cache_strided_b_panel(
                        tok,
                        in_elem_type,
                        rhs_bytes,
                        rhs_base,
                        rhs_row_stride,
                        rhs_col_stride,
                        k,
                        n,
                        jc,
                        pc,
                        kc_len,
                        nc_len,
                        nc_step,
                        nr,
                        round_f32_to_bf16,
                        isa,
                    )
                });
                let active_pack_b: &[f32] = cached_panel.as_ref().map_or_else(
                    || {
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
                        pack_b.as_slice()
                    },
                    |arc| arc.as_slice(),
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
                        active_pack_b,
                        mc_len,
                        kc_len,
                        nc_len,
                        n,
                        local_row + ic,
                        jc,
                        isa,
                        pc == 0,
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
/// Handles `F32`, `BF16`, `F8E4M3FN`, and `F8E5M2` natively and delegates remaining types to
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
            .map(|c| f32::from_le_bytes(*c.first_chunk::<4>().unwrap_or(&[0_u8; 4])))
            .collect(),
        ElementType::Bf16 => {
            let mut out = vec![0.0_f32; bytes.len() / 2];
            let _ = unpack_bf16_bytes_to_f32(bytes, &mut out);
            out
        }
        ElementType::F8E4M3Fn => bytes.iter().copied().map(decode_f8e4m3fn_lut).collect(),
        ElementType::F8E5M2 => bytes.iter().copied().map(decode_f8e5m2_lut).collect(),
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
/// Handles `F32` and IEEE-754 round-to-nearest-even `BF16` natively (parallelizing large outputs
/// across [`global_gemm_worker_pool`]) and delegates remaining types to [`ElementType::pack_from_f64_slice`].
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
            let isa = SimdIsaLevel::detect_host();
            let out_total = values.len().saturating_mul(2);
            if values.len() >= 32_768 {
                let mut out = super::core_engine::take_uninit_large_hbm_slab_capacity(out_total);
                let out_addr = out.as_mut_ptr() as usize;
                global_gemm_worker_pool().execute_parallel_items(
                    values.len(),
                    32_768,
                    |start, len| {
                        let src_sub = values.get(start..start + len).unwrap_or(&[]);
                        let byte_start = start * 2;
                        let byte_len = src_sub.len() * 2;
                        // SAFETY: `src_sub` is a sub-slice `[start .. start + src_sub.len())` of
                        // `values`, and `out` has capacity `>= values.len() * 2`, so each shard
                        // writes to a strictly disjoint `[start * 2 .. (start + src_sub.len()) * 2)`
                        // sub-slice of `out`.
                        let dst_sub = unsafe {
                            std::slice::from_raw_parts_mut(
                                (out_addr as *mut u8).add(byte_start),
                                byte_len,
                            )
                        };
                        quantize_f32_slice_to_bf16_bytes_with_isa(src_sub, dst_sub, isa);
                    },
                );
                // SAFETY: Every byte in `[0 .. out_total)` was written across disjoint worker shards.
                unsafe {
                    out.set_len(out_total);
                }
                out
            } else {
                let mut out = vec![0_u8; out_total];
                quantize_f32_slice_to_bf16_bytes_with_isa(values, &mut out, isa);
                out
            }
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
    for (&dim, stride_slot) in dims.iter().rev().zip(strides.iter_mut().rev()) {
        *stride_slot = running;
        running = running.saturating_mul(dim.max(1));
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
                    let lhs_k_slice = lhs.get(lhs_off..lhs_off + k_len).unwrap_or(&[]);
                    let out_tile = out_slice
                        .get_mut(out_off..out_off + n_len)
                        .unwrap_or(&mut []);
                    for (ki, &a_val) in lhs_k_slice.iter().enumerate() {
                        let rhs_off = rhs_batch_base + (k0 + ki) * n + n0;
                        let rhs_tile = rhs.get(rhs_off..rhs_off + n_len).unwrap_or(&[]);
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
#[allow(clippy::too_many_lines)]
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
            padded
                .get_mut(..lhs.len())
                .into_iter()
                .for_each(|sub| sub.copy_from_slice(lhs));
            Cow::Owned(padded)
        },
        Cow::Borrowed,
    );
    let req_rhs = batch.saturating_mul(k).saturating_mul(n);
    let rhs_buf: Cow<'_, [f32]> = rhs.get(..req_rhs).map_or_else(
        || {
            let mut padded = vec![0.0_f32; req_rhs];
            padded
                .get_mut(..rhs.len())
                .into_iter()
                .for_each(|sub| sub.copy_from_slice(rhs));
            Cow::Owned(padded)
        },
        Cow::Borrowed,
    );

    let total_rows = batch.saturating_mul(m);
    let total_work = out_len.saturating_mul(k);
    let pool = active_gemm_worker_pool();
    if total_work >= effective_gemm_parallel_threshold() && total_rows >= 2 {
        let (mr, _nr) = isa.microkernel_tile_mr_nr();
        let max_shards = (total_work / 2_097_152)
            .clamp(2, pool.worker_count() + 1)
            .min(total_rows);
        let raw_rps = total_rows.div_ceil(max_shards);
        let rows_per_shard = (raw_rps.div_ceil(mr) * mr).min(total_rows).max(1);
        let active_shards = total_rows.div_ceil(rows_per_shard);

        if batch == 1 && active_shards >= 2 {
            return batched_strided_gemm_bytes_with_precision(
                ElementType::F32,
                bytemuck::cast_slice(&lhs_buf),
                bytemuck::cast_slice(&rhs_buf),
                1,
                m,
                k,
                n,
                [m.saturating_mul(k), k, 1],
                [k.saturating_mul(n), n, 1],
                PrecisionMode::HighestF32,
                Some(isa),
            );
        }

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
            jc_offset: 0,
            nc_strip_len: 0,
            lhs_batch_stride: m * k,
            lhs_row_stride: k,
            lhs_col_stride: 1,
            rhs_batch_stride: k * n,
            rhs_row_stride: n,
            rhs_col_stride: 1,
            total_rows,
            rows_per_shard,
            shard_count: active_shards,
            callback_fn: None,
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
    let lhs_needed = batch.saturating_mul(m).saturating_mul(k);
    let rhs_needed = batch.saturating_mul(k).saturating_mul(n);
    let total_work = batch.saturating_mul(m).saturating_mul(n).saturating_mul(k);
    match precision_mode {
        PrecisionMode::HighestF32 => {
            if total_work >= effective_gemm_parallel_threshold()
                && lhs.len() >= lhs_needed
                && rhs.len() >= rhs_needed
            {
                return batched_strided_gemm_bytes_with_precision(
                    ElementType::F32,
                    bytemuck::cast_slice(lhs),
                    bytemuck::cast_slice(rhs),
                    batch,
                    m,
                    k,
                    n,
                    [m.saturating_mul(k), k, 1],
                    [k.saturating_mul(n), n, 1],
                    PrecisionMode::HighestF32,
                    isa_override,
                );
            }
            batched_tiled_gemm_f32_with_isa(lhs, rhs, batch, m, k, n, isa_override)
        }
        PrecisionMode::DefaultBf16 => {
            if k <= 1 {
                return batched_tiled_gemm_f32_with_isa(lhs, rhs, batch, m, k, n, isa_override);
            }
            if lhs.len() >= lhs_needed && rhs.len() >= rhs_needed {
                return batched_strided_gemm_bytes_with_precision(
                    ElementType::F32,
                    bytemuck::cast_slice(lhs),
                    bytemuck::cast_slice(rhs),
                    batch,
                    m,
                    k,
                    n,
                    [m.saturating_mul(k), k, 1],
                    [k.saturating_mul(n), n, 1],
                    PrecisionMode::DefaultBf16,
                    isa_override,
                );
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

/// Streams a strided `[batch, m, k] x [batch, k, n]` GEMM directly from raw `&[u8]` HBM slices.
///
/// Honors XLA-TPU [`PrecisionMode::DefaultBf16`] in-stream `F32 -> BF16` RNE rounding and shared
/// L3 `B`-strip parallel packing.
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
    let out_len = batch.saturating_mul(m).saturating_mul(n);
    let mut out = vec![0.0_f32; out_len];
    batched_strided_gemm_bytes_into_f32(
        in_elem_type,
        lhs_bytes,
        rhs_bytes,
        batch,
        m,
        k,
        n,
        lhs_strides,
        rhs_strides,
        precision_mode,
        isa_override,
        &mut out,
    );
    out
}

/// Decodes a single `BF16`, `F8E4M3FN`, or `F8E5M2` element at `elem_idx` in `raw` into raw `bf16` (`u16`) bits.
///
/// # Arguments
///
/// * `elem_type` - Source [`ElementType`] (`Bf16`, `F8E4M3Fn`, or `F8E5M2`).
/// * `raw` - Raw little-endian byte slice.
/// * `elem_idx` - Zero-based logical element index.
#[inline]
fn decode_raw_elem_to_bf16_bits(elem_type: ElementType, raw: &[u8], elem_idx: usize) -> u16 {
    match elem_type {
        ElementType::Bf16 => {
            let off = elem_idx * 2;
            raw.get(off..)
                .and_then(|s| s.first_chunk::<2>())
                .copied()
                .map_or(0_u16, u16::from_le_bytes)
        }
        ElementType::F8E4M3Fn => raw
            .get(elem_idx)
            .and_then(|&b| {
                super::simd_microkernels::f8e4m3fn_to_bf16_u16_lut()
                    .get(usize::from(b))
                    .copied()
            })
            .unwrap_or(0_u16),
        _ => raw
            .get(elem_idx)
            .and_then(|&b| {
                super::simd_microkernels::f8e5m2_to_bf16_u16_lut()
                    .get(usize::from(b))
                    .copied()
            })
            .unwrap_or(0_u16),
    }
}

/// Packs an `mc_len x kc_len` (`kc_len <= GEMM_KC`) LHS block directly into `dst_slice`
/// (`[ceil(mc_len / 12), ceil(kc_len / 2), 12]` `bf16x2` `u32` words) without heap allocations.
///
/// # Arguments
///
/// * `elem_type` - Source [`ElementType`] (`Bf16`, `F8E4M3Fn`, or `F8E5M2`).
/// * `raw` - Raw little-endian LHS tensor bytes.
/// * `base_elem` - Starting element offset in `raw`.
/// * `row_stride` - Element stride between `M` rows.
/// * `col_stride` - Element stride between `K` columns.
/// * `mc_len` - Valid row count in this `MC` block.
/// * `kc_len` - Contracting `K` depth in this `KC` block (`<= GEMM_KC`).
/// * `isa` - Selected [`SimdIsaLevel`] for `FP8 -> BF16` vector table unpacking.
/// * `dst_slice` - Destination `bf16x2` (`u32`) slice of length `>= mc_len.div_ceil(12) * kc_len.div_ceil(2) * 12`.
#[allow(clippy::too_many_arguments)]
fn pack_panel_a_bf16_pairs_into_slice(
    elem_type: ElementType,
    raw: &[u8],
    base_elem: usize,
    row_stride: usize,
    col_stride: usize,
    mc_len: usize,
    kc_len: usize,
    isa: SimdIsaLevel,
    dst_slice: &mut [u32],
) {
    let m_panels = mc_len.div_ceil(12);
    let kc_clamped = kc_len.min(GEMM_KC);
    let kc_pairs = kc_clamped.div_ceil(2);
    let panel_words = kc_pairs * 12;
    if panel_words == 0 {
        return;
    }
    let mut row_pairs = [0_u32; GEMM_KC / 2];
    let mut row_u16 = [0_u16; GEMM_KC];
    for (p, panel_dst) in dst_slice
        .chunks_exact_mut(panel_words)
        .take(m_panels)
        .enumerate()
    {
        let r_base = p * 12;
        let r_valid = (mc_len - r_base).min(12);
        if r_valid < 12 {
            panel_dst.fill(0_u32);
        }
        for r in 0..r_valid {
            let r_elem = base_elem + (r_base + r) * row_stride;
            if col_stride == 1 && elem_type == ElementType::Bf16 {
                let even_k = kc_clamped & !1_usize;
                let pair_cnt = even_k / 2;
                let b_off = r_elem * 2;
                if let (Some(src_b), Some(dst_p)) = (
                    raw.get(b_off..b_off + kc_clamped * 2),
                    row_pairs.get_mut(..pair_cnt),
                ) {
                    let even_b = src_b.get(..even_k * 2).unwrap_or(&[]);
                    bytemuck::cast_slice_mut::<u32, u8>(dst_p).copy_from_slice(even_b);
                    if (kc_clamped & 1) != 0 {
                        let &[lo_b, hi_b] = src_b
                            .get(even_k * 2..even_k * 2 + 2)
                            .and_then(|s| s.first_chunk::<2>())
                            .unwrap_or(&[0_u8; 2]);
                        let tail_val = u32::from(u16::from_le_bytes([lo_b, hi_b]));
                        row_pairs
                            .get_mut(pair_cnt)
                            .into_iter()
                            .for_each(|tail_p| *tail_p = tail_val);
                    }
                    for (dst_step, &packed_pair) in panel_dst
                        .chunks_exact_mut(12)
                        .zip(row_pairs.iter().take(kc_pairs))
                    {
                        dst_step
                            .get_mut(r)
                            .into_iter()
                            .for_each(|slot32| *slot32 = packed_pair);
                    }
                    continue;
                }
            }
            row_u16
                .get_mut(..kc_pairs * 2)
                .into_iter()
                .for_each(|s| s.fill(0_u16));
            if col_stride == 1
                && matches!(elem_type, ElementType::F8E4M3Fn | ElementType::F8E5M2)
                && let (Some(src_b), Some(dst_sub)) = (
                    raw.get(r_elem..r_elem + kc_clamped),
                    row_u16.get_mut(..kc_clamped),
                )
            {
                unpack_fp8_to_bf16_u16_with_isa(
                    src_b,
                    elem_type == ElementType::F8E5M2,
                    dst_sub,
                    isa,
                );
            } else {
                for (ki, slot16) in row_u16.iter_mut().take(kc_clamped).enumerate() {
                    *slot16 =
                        decode_raw_elem_to_bf16_bits(elem_type, raw, r_elem + ki * col_stride);
                }
            }
            for (pair_chunk, dst_step) in row_u16
                .chunks_exact(2)
                .take(kc_pairs)
                .zip(panel_dst.chunks_exact_mut(12))
            {
                let &[lo16, hi16] = pair_chunk.first_chunk::<2>().unwrap_or(&[0_u16; 2]);
                let packed_pair = u32::from(lo16) | (u32::from(hi16) << 16);
                dst_step
                    .get_mut(r)
                    .into_iter()
                    .for_each(|slot32| *slot32 = packed_pair);
            }
        }
    }
}

/// Packs an `mc_len x kc_len` LHS block (`Bf16`, `F8E4M3Fn`, or `F8E5M2`) into interleaved
/// `[ceil(mc_len / 12), ceil(kc_len / 2), 12]` `bf16x2` (`u32`) panels (`2` bytes/element)
/// for [`accumulate_bf16_pair_block_12x32_checked`].
///
/// # Arguments
///
/// * `elem_type` - Source [`ElementType`] (`Bf16`, `F8E4M3Fn`, or `F8E5M2`).
/// * `raw` - Raw little-endian LHS tensor bytes.
/// * `base_elem` - Starting element offset in `raw`.
/// * `row_stride` - Element stride between `M` rows.
/// * `col_stride` - Element stride between `K` columns.
/// * `mc_len` - Valid row count in this `MC` block.
/// * `kc_len` - Contracting `K` depth in this `KC` block.
/// * `isa` - Selected [`SimdIsaLevel`] for `FP8 -> BF16` vector table unpacking.
/// * `dst_pairs` - Destination `bf16x2` (`u32`) panel buffer.
#[allow(clippy::too_many_arguments)]
#[cfg(test)]
fn pack_panel_a_bf16_pairs(
    elem_type: ElementType,
    raw: &[u8],
    base_elem: usize,
    row_stride: usize,
    col_stride: usize,
    mc_len: usize,
    kc_len: usize,
    isa: SimdIsaLevel,
    dst_pairs: &mut Vec<u32>,
) {
    let m_panels = mc_len.div_ceil(12);
    let kc_pairs = kc_len.min(GEMM_KC).div_ceil(2);
    let panel_words = kc_pairs * 12;
    dst_pairs.clear();
    dst_pairs.resize(m_panels * panel_words, 0_u32);
    pack_panel_a_bf16_pairs_into_slice(
        elem_type,
        raw,
        base_elem,
        row_stride,
        col_stride,
        mc_len,
        kc_len,
        isa,
        dst_pairs.as_mut_slice(),
    );
}

/// Packs a `kc_len x nc_len` RHS block (`Bf16`, `F8E4M3Fn`, or `F8E5M2`) directly into a
/// pre-allocated `[ceil(nc_len / 32), ceil(kc_len / 2), 32]` `bf16x2` (`u32`) slice (`dst_slice`)
/// without intermediate heap allocation or `copy_from_slice` bounce.
///
/// # Arguments
///
/// * `elem_type` - Source [`ElementType`] (`Bf16`, `F8E4M3Fn`, or `F8E5M2`).
/// * `raw` - Raw little-endian RHS tensor bytes.
/// * `base_elem` - Starting element offset in `raw`.
/// * `row_stride` - Element stride between `K` rows.
/// * `col_stride` - Element stride between `N` columns.
/// * `kc_len` - Contracting `K` depth in this `KC` block.
/// * `nc_len` - Valid column count in this `NC` block.
/// * `isa` - Selected [`SimdIsaLevel`] for `FP8 -> BF16` vector table unpacking.
/// * `dst_slice` - Destination `bf16x2` (`u32`) panel slice (`len >= ceil(nc_len / 32) * ceil(kc_len / 2) * 32`).
#[allow(clippy::too_many_arguments)]
fn pack_panel_b_bf16_pairs_into_slice(
    elem_type: ElementType,
    raw: &[u8],
    base_elem: usize,
    row_stride: usize,
    col_stride: usize,
    kc_len: usize,
    nc_len: usize,
    isa: SimdIsaLevel,
    dst_slice: &mut [u32],
) {
    let n_panels = nc_len.div_ceil(32);
    let kc_pairs = kc_len.div_ceil(2);
    let panel_words = kc_pairs * 32;
    if panel_words == 0 {
        return;
    }
    let mut row_even = [0_u16; 32];
    let mut row_odd = [0_u16; 32];
    for (p, panel_dst) in dst_slice
        .chunks_exact_mut(panel_words)
        .take(n_panels)
        .enumerate()
    {
        let c_base = p * 32;
        let c_valid = (nc_len - c_base).min(32);
        for (kp, dst_row) in panel_dst.chunks_exact_mut(32).enumerate() {
            let k_even = kp * 2;
            let k_odd = k_even + 1;
            if c_valid < 32 {
                dst_row
                    .get_mut(c_valid..)
                    .into_iter()
                    .for_each(|t| t.fill(0));
            }
            for (k_idx, row_buf) in [(k_even, &mut row_even), (k_odd, &mut row_odd)] {
                if k_idx >= kc_len {
                    row_buf
                        .get_mut(..c_valid)
                        .into_iter()
                        .for_each(|t| t.fill(0));
                    continue;
                }
                let r_off = base_elem + k_idx * row_stride;
                if col_stride == 1 && elem_type == ElementType::Bf16 {
                    let b_off = (r_off + c_base) * 2;
                    if let (Some(src_b), Some(dst_sub)) = (
                        raw.get(b_off..b_off + c_valid * 2),
                        row_buf.get_mut(..c_valid),
                    ) {
                        bytemuck::cast_slice_mut::<u16, u8>(dst_sub).copy_from_slice(src_b);
                    } else {
                        for (c, slot16) in row_buf.iter_mut().take(c_valid).enumerate() {
                            *slot16 =
                                decode_raw_elem_to_bf16_bits(elem_type, raw, r_off + c_base + c);
                        }
                    }
                } else if col_stride == 1
                    && matches!(elem_type, ElementType::F8E4M3Fn | ElementType::F8E5M2)
                    && let (Some(src_b), Some(dst_sub)) = (
                        raw.get(r_off + c_base..r_off + c_base + c_valid),
                        row_buf.get_mut(..c_valid),
                    )
                {
                    unpack_fp8_to_bf16_u16_with_isa(
                        src_b,
                        elem_type == ElementType::F8E5M2,
                        dst_sub,
                        isa,
                    );
                } else {
                    for (c, slot16) in row_buf.iter_mut().take(c_valid).enumerate() {
                        *slot16 = decode_raw_elem_to_bf16_bits(
                            elem_type,
                            raw,
                            r_off + (c_base + c) * col_stride,
                        );
                    }
                }
            }
            for ((slot32, &e16), &o16) in dst_row
                .iter_mut()
                .take(c_valid)
                .zip(row_even.iter())
                .zip(row_odd.iter())
            {
                *slot32 = u32::from(e16) | (u32::from(o16) << 16);
            }
        }
    }
}

/// Test helper wrapping [`pack_panel_b_bf16_pairs_into_slice`] into a resizable `Vec<u32>`.
///
/// # Arguments
///
/// * `elem_type` - Source [`ElementType`].
/// * `raw` - Raw little-endian RHS tensor bytes.
/// * `base_elem` - Starting element offset in `raw`.
/// * `row_stride` - Element stride between `K` rows.
/// * `col_stride` - Element stride between `N` columns.
/// * `kc_len` - Contracting `K` depth.
/// * `nc_len` - Valid column count.
/// * `isa` - Selected [`SimdIsaLevel`].
/// * `dst_pairs` - Destination `Vec<u32>` panel buffer.
#[allow(clippy::too_many_arguments)]
#[cfg(test)]
fn pack_panel_b_bf16_pairs(
    elem_type: ElementType,
    raw: &[u8],
    base_elem: usize,
    row_stride: usize,
    col_stride: usize,
    kc_len: usize,
    nc_len: usize,
    isa: SimdIsaLevel,
    dst_pairs: &mut Vec<u32>,
) {
    let n_panels = nc_len.div_ceil(32);
    let kc_pairs = kc_len.div_ceil(2);
    dst_pairs.clear();
    dst_pairs.resize(n_panels * kc_pairs * 32, 0_u32);
    pack_panel_b_bf16_pairs_into_slice(
        elem_type,
        raw,
        base_elem,
        row_stride,
        col_stride,
        kc_len,
        nc_len,
        isa,
        dst_pairs.as_mut_slice(),
    );
}

/// Destination output buffer view for [`batched_bf16_pair_gemm_bytes_core`] (`Bf16PairGemmDest`).
enum Bf16PairGemmDest<'a> {
    /// Native `f32` (`4` B/element) output slice.
    F32(&'a mut [f32]),
    /// Fused IEEE-754 RNE `BF16` (`2` B/element) output byte slice eliminating intermediate `Vec<f32>`.
    Bf16Bytes(&'a mut [u8]),
}

/// Core 2D-tiled `(M_panel, N_panel_group)` cache-blocked `[batch, m, k] x [batch, k, n]`
/// `BF16`/`FP8` GEMM engine writing directly into either `f32` or RNE `BF16` output buffers.
///
/// # Arguments
///
/// * `in_elem_type` - Operand [`ElementType`] (`Bf16`, `F8E4M3Fn`, or `F8E5M2`).
/// * `lhs_bytes` - Raw little-endian LHS operand bytes.
/// * `rhs_bytes` - Raw little-endian RHS operand bytes.
/// * `batch` - Batch dimension extent (`B`).
/// * `m` - LHS row extent (`M`).
/// * `k` - Shared contraction extent (`K`).
/// * `n` - RHS column extent (`N`).
/// * `lhs_strides` - Element strides `[batch_stride, row_stride, col_stride]` for `lhs_bytes`.
/// * `rhs_strides` - Element strides `[batch_stride, row_stride, col_stride]` for `rhs_bytes`.
/// * `isa` - Selected [`SimdIsaLevel`].
/// * `dest` - Typed [`Bf16PairGemmDest`] (`F32` or `Bf16Bytes`).
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn batched_bf16_pair_gemm_bytes_core(
    in_elem_type: ElementType,
    lhs_bytes: &[u8],
    rhs_bytes: &[u8],
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
    lhs_strides: [usize; 3],
    rhs_strides: [usize; 3],
    isa: SimdIsaLevel,
    dest: Bf16PairGemmDest<'_>,
) {
    let [lbs, lrs, lcs] = lhs_strides;
    let [rbs, rrs, rcs] = rhs_strides;
    let out_len = batch.saturating_mul(m).saturating_mul(n);
    let (out_addr, is_bf16_out) = match dest {
        Bf16PairGemmDest::F32(out_f32) => {
            if out_len == 0 || out_f32.len() < out_len {
                return;
            }
            if k == 0 {
                out_f32
                    .get_mut(..out_len)
                    .into_iter()
                    .for_each(|s| s.fill(0.0_f32));
                return;
            }
            (out_f32.as_mut_ptr() as usize, false)
        }
        Bf16PairGemmDest::Bf16Bytes(out_b) => {
            let req_b = out_len.saturating_mul(2);
            if out_len == 0 || out_b.len() < req_b {
                return;
            }
            if k == 0 {
                out_b
                    .get_mut(..req_b)
                    .into_iter()
                    .for_each(|s| s.fill(0_u8));
                return;
            }
            (out_b.as_mut_ptr() as usize, true)
        }
    };

    let mr = 12_usize;
    let nr = 32_usize;
    let kc_pairs_max = GEMM_KC / 2;
    let nc_strip_step = n.clamp(GEMM_SHARED_B_NC_STRIP, 2048).div_ceil(nr).max(1) * nr;
    let num_pc = k.div_ceil(GEMM_KC);
    let total_work = out_len.saturating_mul(k);
    let pool = active_gemm_worker_pool();
    // Single `12 x K` row-panel in `bf16x2` (`2` B/element) fits in `<= 192 KiB` private L2 up to `K = 8192` (`num_pc <= 64`).
    let single_panel_l2 = num_pc <= 64;
    let m_panels_total = m.div_ceil(mr);

    let eval_2d_tile_range = |b_idx: usize,
                              jc: usize,
                              nc_len: usize,
                              n_panels: usize,
                              np_per_tile: usize,
                              n_tile_count: usize,
                              b_strip: &[u32],
                              tile_start: usize,
                              tile_cnt: usize| {
        let out_batch_off = b_idx * m * n;
        let b_blk_stride = n_panels * kc_pairs_max * nr;
        let a_single_stride = kc_pairs_max * mr;
        // Stack-resident `6 KiB` L1 micro-panel fast path (`num_pc <= 2`, i.e., `K <= 256`) avoids
        // per-worker heap `Vec` allocation and zero-init on `64x64`, `128x128`, and `256x256` GEMMs.
        let mut stack_a_buf = [0_u32; 2 * 64 * 12];
        let mut heap_a_buf = if single_panel_l2 && num_pc > 2 {
            vec![0_u32; num_pc * a_single_stride]
        } else if !single_panel_l2 {
            vec![0_u32; a_single_stride]
        } else {
            Vec::new()
        };
        let pack_a_all: &mut [u32] = if single_panel_l2 && num_pc <= 2 {
            stack_a_buf
                .get_mut(..num_pc * a_single_stride)
                .unwrap_or(&mut [])
        } else {
            heap_a_buf.as_mut_slice()
        };
        let mut deep_bf16_acc = if !single_panel_l2 && is_bf16_out {
            vec![0.0_f32; mr * np_per_tile * nr]
        } else {
            Vec::new()
        };
        let mut acc_tile = [0.0_f32; 384];

        for local_t in 0..tile_cnt {
            let t_idx = tile_start + local_t;
            let mt = t_idx / n_tile_count;
            let nt = t_idx % n_tile_count;
            let row_start = mt * mr;
            let rows_valid = (m - row_start).min(mr);
            let jp_start = nt * np_per_tile;
            let jp_end = (jp_start + np_per_tile).min(n_panels);

            if single_panel_l2 {
                for pc_blk in 0..num_pc {
                    let pc = pc_blk * GEMM_KC;
                    let kc_len = (k - pc).min(GEMM_KC);
                    let lhs_base = b_idx * lbs + row_start * lrs + pc * lcs;
                    let dst_off = pc_blk * a_single_stride;
                    let a_sub = pack_a_all
                        .get_mut(dst_off..dst_off + kc_len.div_ceil(2) * mr)
                        .unwrap_or(&mut []);
                    pack_panel_a_bf16_pairs_into_slice(
                        in_elem_type,
                        lhs_bytes,
                        lhs_base,
                        lrs,
                        lcs,
                        rows_valid,
                        kc_len,
                        isa,
                        a_sub,
                    );
                }

                for jp in jp_start..jp_end {
                    let jr = jp * nr;
                    let cols_valid = (nc_len - jr).min(nr);
                    for pc_blk in 0..num_pc {
                        let pc = pc_blk * GEMM_KC;
                        let kc_pairs = (k - pc).min(GEMM_KC).div_ceil(2);
                        let a_p_len = kc_pairs * mr;
                        let b_p_len = kc_pairs * nr;
                        let a_off = pc_blk * a_single_stride;
                        let b_off = pc_blk * b_blk_stride + jp * b_p_len;
                        let lhs_m = pack_a_all.get(a_off..a_off + a_p_len).unwrap_or(&[]);
                        let rhs_m = b_strip.get(b_off..b_off + b_p_len).unwrap_or(&[]);
                        let _ = accumulate_bf16_pair_block_12x32_checked(
                            isa,
                            lhs_m,
                            rhs_m,
                            kc_pairs,
                            pc_blk == 0,
                            &mut acc_tile,
                        );
                    }
                    for (r, tile_row) in acc_tile.chunks_exact(nr).take(rows_valid).enumerate() {
                        let c_off = out_batch_off + (row_start + r) * n + (jc + jr);
                        let src_r = tile_row.get(..cols_valid).unwrap_or(&[]);
                        if is_bf16_out {
                            // SAFETY: Each `(mt, nt)` 2D tile writes strictly disjoint `[c_off*2 .. (c_off+cols_valid)*2)` bytes.
                            let dst_b = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (out_addr as *mut u8).add(c_off * 2),
                                    cols_valid * 2,
                                )
                            };
                            quantize_f32_slice_to_bf16_bytes_with_isa(src_r, dst_b, isa);
                        } else {
                            // SAFETY: Each `(mt, nt)` 2D tile writes strictly disjoint `[c_off .. c_off+cols_valid)` floats.
                            let dst_f = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (out_addr as *mut f32).add(c_off),
                                    cols_valid,
                                )
                            };
                            dst_f.copy_from_slice(src_r);
                        }
                    }
                }
            } else {
                let local_cols_stride = (jp_end - jp_start) * nr;
                for pc_blk in 0..num_pc {
                    let pc = pc_blk * GEMM_KC;
                    let kc_len = (k - pc).min(GEMM_KC);
                    let kc_pairs = kc_len.div_ceil(2);
                    let a_p_len = kc_pairs * mr;
                    let b_p_len = kc_pairs * nr;
                    let lhs_base = b_idx * lbs + row_start * lrs + pc * lcs;
                    let a_sub = pack_a_all.get_mut(..a_p_len).unwrap_or(&mut []);
                    pack_panel_a_bf16_pairs_into_slice(
                        in_elem_type,
                        lhs_bytes,
                        lhs_base,
                        lrs,
                        lcs,
                        rows_valid,
                        kc_len,
                        isa,
                        a_sub,
                    );
                    let lhs_m = pack_a_all.get(..a_p_len).unwrap_or(&[]);
                    for jp in jp_start..jp_end {
                        let jr = jp * nr;
                        let cols_valid = (nc_len - jr).min(nr);
                        let b_off = pc_blk * b_blk_stride + jp * b_p_len;
                        let rhs_m = b_strip.get(b_off..b_off + b_p_len).unwrap_or(&[]);
                        let _ = accumulate_bf16_pair_block_12x32_checked(
                            isa,
                            lhs_m,
                            rhs_m,
                            kc_pairs,
                            true,
                            &mut acc_tile,
                        );
                        for (r, tile_row) in acc_tile.chunks_exact(nr).take(rows_valid).enumerate()
                        {
                            let src_r = tile_row.get(..cols_valid).unwrap_or(&[]);
                            if is_bf16_out {
                                let acc_off = r * local_cols_stride + (jp - jp_start) * nr;
                                let dst_acc = deep_bf16_acc
                                    .get_mut(acc_off..acc_off + cols_valid)
                                    .unwrap_or(&mut []);
                                if pc_blk == 0 {
                                    dst_acc.copy_from_slice(src_r);
                                } else {
                                    for (d, &s) in dst_acc.iter_mut().zip(src_r.iter()) {
                                        *d += s;
                                    }
                                }
                            } else {
                                let c_off = out_batch_off + (row_start + r) * n + (jc + jr);
                                // SAFETY: Each `(mt, nt)` 2D tile writes strictly disjoint `[c_off .. c_off+cols_valid)` floats.
                                let dst_f = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        (out_addr as *mut f32).add(c_off),
                                        cols_valid,
                                    )
                                };
                                if pc_blk == 0 {
                                    dst_f.copy_from_slice(src_r);
                                } else {
                                    for (d, &s) in dst_f.iter_mut().zip(src_r.iter()) {
                                        *d += s;
                                    }
                                }
                            }
                        }
                    }
                }
                if is_bf16_out {
                    let valid_cols = ((jp_end - jp_start) * nr).min(nc_len - jp_start * nr);
                    for r in 0..rows_valid {
                        let c_off = out_batch_off + (row_start + r) * n + (jc + jp_start * nr);
                        let src_r = deep_bf16_acc
                            .get(r * local_cols_stride..r * local_cols_stride + valid_cols)
                            .unwrap_or(&[]);
                        // SAFETY: Disjoint `[c_off*2 .. (c_off+valid_cols)*2)` output byte slices per `(mt, nt)`.
                        let dst_b = unsafe {
                            std::slice::from_raw_parts_mut(
                                (out_addr as *mut u8).add(c_off * 2),
                                valid_cols * 2,
                            )
                        };
                        quantize_f32_slice_to_bf16_bytes_with_isa(src_r, dst_b, isa);
                    }
                }
            }
        }
    };

    for b_idx in 0..batch {
        let slab_token = (b_idx == 0
            && num_pc * (nc_strip_step / nr) * kc_pairs_max * nr
                <= MAX_CACHED_PACKED_STRIP_F32_LEN)
            .then(|| super::core_engine::lookup_immutable_hbm_slab_token(rhs_bytes))
            .flatten();
        let mut jc = 0_usize;
        while jc < n {
            let nc_len = (n - jc).min(nc_strip_step);
            let n_panels = nc_len.div_ceil(nr);
            let b_blk_stride = n_panels * kc_pairs_max * nr;
            let strip_words = num_pc * b_blk_stride;
            let (cache_key, cached_arc) = slab_token.map_or((None, None), |tok| {
                let ck = PackedPanelCacheKey {
                    immutable_token: tok,
                    k,
                    n,
                    jc_offset: jc,
                    nc_len,
                    rhs_row_stride: rrs,
                    rhs_col_stride: rcs,
                    in_elem_type_raw: in_elem_type.as_raw(),
                    round_f32_to_bf16: false,
                    isa_raw: isa.as_raw() | 0x80,
                };
                let hit = global_packed_panel_cache().lock().get(&ck);
                (Some(ck), hit)
            });
            let held_arc: Arc<Vec<f32>>;
            let local_b_vec: Vec<f32>;
            let mut l2_scratch_b: Vec<u32> = Vec::new();
            let use_l2_scratch_fast_path =
                cached_arc.is_none() && cache_key.is_none() && num_pc <= 2 && n_panels <= 8;
            let b_strip_u32: &[u32] = if let Some(arc_f32) = cached_arc {
                held_arc = arc_f32;
                bytemuck::cast_slice::<f32, u32>(held_arc.as_slice())
            } else if use_l2_scratch_fast_path {
                // Single-pass reusable thread-local L2 micro-panel fast path (`M * N * K <= 256^3`)
                // bypassing heap `pack_b` allocation/zero-init and secondary worker barrier wake overhead.
                l2_scratch_b = L2_PACK_B_SCRATCH.with(std::cell::Cell::take);
                if l2_scratch_b.len() < strip_words {
                    l2_scratch_b.resize(strip_words, 0_u32);
                }
                for pc_blk in 0..num_pc {
                    let pc = pc_blk * GEMM_KC;
                    let kc_len = (k - pc).min(GEMM_KC);
                    let rhs_base = b_idx * rbs + pc * rrs + jc * rcs;
                    let dst_blk = l2_scratch_b
                        .get_mut(pc_blk * b_blk_stride..(pc_blk + 1) * b_blk_stride)
                        .unwrap_or(&mut []);
                    pack_panel_b_bf16_pairs_into_slice(
                        in_elem_type,
                        rhs_bytes,
                        rhs_base,
                        rrs,
                        rcs,
                        kc_len,
                        nc_len,
                        isa,
                        dst_blk,
                    );
                }
                l2_scratch_b.get(..strip_words).unwrap_or(&[])
            } else {
                let mut packed_f32 = vec![0.0_f32; strip_words];
                let packed_addr = packed_f32.as_mut_ptr() as usize;
                let min_pc_per_shard =
                    if total_work >= effective_gemm_parallel_threshold() && num_pc >= 4 {
                        2
                    } else {
                        num_pc.max(1)
                    };
                pool.execute_parallel_items(num_pc, min_pc_per_shard, |pc_start, pc_cnt| {
                    for local_p in 0..pc_cnt {
                        let pc_blk = pc_start + local_p;
                        let pc = pc_blk * GEMM_KC;
                        let kc_len = (k - pc).min(GEMM_KC);
                        let rhs_base = b_idx * rbs + pc * rrs + jc * rcs;
                        // SAFETY: Each `pc_blk` writes a strictly disjoint `[pc_blk * b_blk_stride .. + b_blk_stride)` block.
                        let dst_blk = unsafe {
                            std::slice::from_raw_parts_mut(
                                (packed_addr as *mut u32).add(pc_blk * b_blk_stride),
                                b_blk_stride,
                            )
                        };
                        pack_panel_b_bf16_pairs_into_slice(
                            in_elem_type,
                            rhs_bytes,
                            rhs_base,
                            rrs,
                            rcs,
                            kc_len,
                            nc_len,
                            isa,
                            dst_blk,
                        );
                    }
                });
                if let Some(ck) = cache_key {
                    let arc_f32 = Arc::new(packed_f32);
                    global_packed_panel_cache()
                        .lock()
                        .insert(ck, Arc::clone(&arc_f32));
                    held_arc = arc_f32;
                    bytemuck::cast_slice::<f32, u32>(held_arc.as_slice())
                } else {
                    local_b_vec = packed_f32;
                    bytemuck::cast_slice::<f32, u32>(local_b_vec.as_slice())
                }
            };

            let small_l2_contraction = total_work <= 256 * 256 * 256;
            let min_parallel_panels = if small_l2_contraction {
                pool.worker_count().clamp(1, 4)
            } else {
                (pool.worker_count() + 1).saturating_mul(2).max(1)
            };
            let needed_n_tiles = if small_l2_contraction || m_panels_total >= min_parallel_panels {
                1
            } else {
                min_parallel_panels
                    .div_ceil(m_panels_total.max(1))
                    .clamp(1, n_panels.max(1))
            };
            let np_per_tile = n_panels.div_ceil(needed_n_tiles).max(1);
            let n_tile_count = n_panels.div_ceil(np_per_tile).max(1);
            let total_2d_tiles = m_panels_total * n_tile_count;
            let min_tiles_per_worker: usize = if small_l2_contraction { 4 } else { 1 };

            if total_work >= effective_gemm_parallel_threshold()
                && total_2d_tiles >= min_tiles_per_worker.saturating_mul(2)
            {
                pool.execute_parallel_items(
                    total_2d_tiles,
                    min_tiles_per_worker,
                    |t_start, t_cnt| {
                        eval_2d_tile_range(
                            b_idx,
                            jc,
                            nc_len,
                            n_panels,
                            np_per_tile,
                            n_tile_count,
                            b_strip_u32,
                            t_start,
                            t_cnt,
                        );
                    },
                );
            } else {
                eval_2d_tile_range(
                    b_idx,
                    jc,
                    nc_len,
                    n_panels,
                    n_panels.max(1),
                    1,
                    b_strip_u32,
                    0,
                    m_panels_total,
                );
            }
            if !l2_scratch_b.is_empty() {
                L2_PACK_B_SCRATCH.with(|cell| cell.set(l2_scratch_b));
            }
            jc += nc_len;
        }
    }
}

/// Executes a cache-blocked `[batch, m, k] x [batch, k, n]` `BF16`/`FP8` GEMM over `bf16x2` panels.
///
/// Uses `2`-byte/element interleaved `bf16x2` (`u32`) panels, [`PackedPanelCache`] stationary RHS
/// caching, and 2D `(M_panel, N_panel)` balanced multi-ISA (`AVX-512_BF16`, `AVX-512F`, `AVX2`, `NEON`) micro-kernels.
///
/// # Arguments
///
/// * `in_elem_type` - Operand [`ElementType`] (`Bf16`, `F8E4M3Fn`, or `F8E5M2`).
/// * `lhs_bytes` - Raw little-endian LHS operand bytes.
/// * `rhs_bytes` - Raw little-endian RHS operand bytes.
/// * `batch` - Batch dimension extent (`B`).
/// * `m` - LHS row extent (`M`).
/// * `k` - Shared contraction extent (`K`).
/// * `n` - RHS column extent (`N`).
/// * `lhs_strides` - Element strides `[batch_stride, row_stride, col_stride]` for `lhs_bytes`.
/// * `rhs_strides` - Element strides `[batch_stride, row_stride, col_stride]` for `rhs_bytes`.
/// * `isa` - Selected [`SimdIsaLevel`] (`ScalarPortable`, `Aarch64Neon*`, `X86Avx2Fma`, or `X86Avx512*`).
/// * `out` - Output `f32` slice of length `>= batch * m * n`.
#[allow(clippy::too_many_arguments)]
pub fn batched_bf16_pair_gemm_bytes_into_f32(
    in_elem_type: ElementType,
    lhs_bytes: &[u8],
    rhs_bytes: &[u8],
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
    lhs_strides: [usize; 3],
    rhs_strides: [usize; 3],
    isa: SimdIsaLevel,
    out: &mut [f32],
) {
    batched_bf16_pair_gemm_bytes_core(
        in_elem_type,
        lhs_bytes,
        rhs_bytes,
        batch,
        m,
        k,
        n,
        lhs_strides,
        rhs_strides,
        isa,
        Bf16PairGemmDest::F32(out),
    );
}

/// Executes a cache-blocked `[batch, m, k] x [batch, k, n]` `BF16`/`FP8` GEMM into RNE `BF16` bytes.
///
/// Fuses L1 `BF16` output quantization (`2` B/element) directly into micro-tile writeback,
/// eliminating intermediate `Vec<f32>` buffers and secondary thread-pool barriers.
///
/// # Arguments
///
/// * `in_elem_type` - Operand [`ElementType`] (`Bf16`, `F8E4M3Fn`, or `F8E5M2`).
/// * `lhs_bytes` - Raw little-endian LHS operand bytes.
/// * `rhs_bytes` - Raw little-endian RHS operand bytes.
/// * `batch` - Batch dimension extent (`B`).
/// * `m` - LHS row extent (`M`).
/// * `k` - Shared contraction extent (`K`).
/// * `n` - RHS column extent (`N`).
/// * `lhs_strides` - Element strides `[batch_stride, row_stride, col_stride]` for `lhs_bytes`.
/// * `rhs_strides` - Element strides `[batch_stride, row_stride, col_stride]` for `rhs_bytes`.
/// * `isa` - Selected [`SimdIsaLevel`].
/// * `out_bf16_bytes` - Output `BF16` byte slice of length `>= batch * m * n * 2`.
#[allow(clippy::too_many_arguments)]
pub fn batched_bf16_pair_gemm_bytes_into_bf16_bytes(
    in_elem_type: ElementType,
    lhs_bytes: &[u8],
    rhs_bytes: &[u8],
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
    lhs_strides: [usize; 3],
    rhs_strides: [usize; 3],
    isa: SimdIsaLevel,
    out_bf16_bytes: &mut [u8],
) {
    batched_bf16_pair_gemm_bytes_core(
        in_elem_type,
        lhs_bytes,
        rhs_bytes,
        batch,
        m,
        k,
        n,
        lhs_strides,
        rhs_strides,
        isa,
        Bf16PairGemmDest::Bf16Bytes(out_bf16_bytes),
    );
}

/// Computes batched strided byte-streamed GEMM directly into a pre-allocated `out` `[batch * m * n]`
/// `f32` destination buffer, eliminating intermediate `Vec<f32>` -> `Vec<u8>` output copies.
///
/// # Arguments
///
/// * `in_elem_type` - Operand [`ElementType`].
/// * `lhs_bytes` - Raw little-endian LHS operand bytes.
/// * `rhs_bytes` - Raw little-endian RHS operand bytes.
/// * `batch` - Batch dimension extent (`B`).
/// * `m` - LHS row extent (`M`).
/// * `k` - Shared contraction extent (`K`).
/// * `n` - RHS column extent (`N`).
/// * `lhs_strides` - Element strides `[batch_stride, row_stride, col_stride]` for `lhs_bytes`.
/// * `rhs_strides` - Element strides `[batch_stride, row_stride, col_stride]` for `rhs_bytes`.
/// * `precision_mode` - Requested XLA-TPU [`PrecisionMode`].
/// * `isa_override` - Optional [`SimdIsaLevel`] override.
/// * `out` - Pre-zeroed output `f32` slice of length `batch * m * n`.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn batched_strided_gemm_bytes_into_f32(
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
    out: &mut [f32],
) {
    let [lbs, lrs, lcs] = lhs_strides;
    let [rbs, rrs, rcs] = rhs_strides;
    let round_f32_to_bf16 =
        in_elem_type == ElementType::F32 && precision_mode == PrecisionMode::DefaultBf16 && k > 1;
    let isa = SimdIsaLevel::detect_with_override(isa_override);
    let out_len = batch.saturating_mul(m).saturating_mul(n);
    if out_len == 0 || out.len() < out_len {
        return;
    }
    if k == 0 {
        out.get_mut(..out_len)
            .into_iter()
            .for_each(|s| s.fill(0.0_f32));
        return;
    }
    let total_rows = batch.saturating_mul(m);
    let total_work = out_len.saturating_mul(k);
    if matches!(
        in_elem_type,
        ElementType::Bf16 | ElementType::F8E4M3Fn | ElementType::F8E5M2
    ) && isa.uses_fused_bf16_pair_gemm()
    {
        batched_bf16_pair_gemm_bytes_into_f32(
            in_elem_type,
            lhs_bytes,
            rhs_bytes,
            batch,
            m,
            k,
            n,
            lhs_strides,
            rhs_strides,
            isa,
            out,
        );
        return;
    }

    let pool = active_gemm_worker_pool();
    let parallel_exec = total_work >= effective_gemm_parallel_threshold() && total_rows >= 2;
    let cacheable_single_batch = batch == 1 && total_rows >= 2 && k.saturating_mul(n) >= 16_384;
    if parallel_exec || cacheable_single_batch {
        let (mr, nr) = isa.microkernel_tile_mr_nr();
        let (rows_per_shard, active_shards) = if parallel_exec {
            let max_steal_shards = (pool.worker_count() + 1).saturating_mul(4);
            let max_shards = (total_work / 524_288)
                .clamp(2, max_steal_shards)
                .min(total_rows);
            let raw_rps = total_rows.div_ceil(max_shards);
            let rps = (raw_rps.div_ceil(mr) * mr).min(total_rows).max(1);
            (rps, total_rows.div_ceil(rps))
        } else {
            (total_rows, 1_usize)
        };

        if batch == 1 && (active_shards >= 2 || !parallel_exec) {
            let target_strip = if k.saturating_mul(n) <= 4_194_304 {
                n.max(1)
            } else {
                GEMM_SHARED_B_NC_STRIP.min(n.max(1))
            };
            let nc_strip_step = target_strip.div_ceil(nr).max(1) * nr;
            let num_pc = k.div_ceil(GEMM_KC);
            let max_panels = nc_strip_step.div_ceil(nr);
            let max_strip_elems = num_pc * max_panels * GEMM_KC * nr;
            let slab_token = if max_strip_elems <= MAX_CACHED_PACKED_STRIP_F32_LEN {
                super::core_engine::lookup_immutable_hbm_slab_token(rhs_bytes)
            } else {
                None
            };
            let mut shared_b = if slab_token.is_none() {
                vec![0.0_f32; max_strip_elems]
            } else {
                Vec::new()
            };
            let pc_shards = if parallel_exec {
                num_pc.min(pool.worker_count() + 1).max(1)
            } else {
                1_usize
            };
            let pc_per_shard = num_pc.div_ceil(pc_shards).max(1);
            let active_pc_shards = num_pc.div_ceil(pc_per_shard);

            let mut jc = 0_usize;
            while jc < n {
                let nc_len = (n - jc).min(nc_strip_step);
                let n_panels = nc_len.div_ceil(nr);
                let b_block_stride = n_panels * GEMM_KC * nr;
                let strip_len = num_pc * b_block_stride;
                let cached_arc: Option<Arc<Vec<f32>>> = slab_token.map(|tok| {
                    let cache_key = PackedPanelCacheKey {
                        immutable_token: tok,
                        k,
                        n,
                        jc_offset: jc,
                        nc_len,
                        rhs_row_stride: rrs,
                        rhs_col_stride: rcs,
                        in_elem_type_raw: in_elem_type.as_raw(),
                        round_f32_to_bf16,
                        isa_raw: isa.as_raw(),
                    };
                    let hit = global_packed_panel_cache().lock().get(&cache_key);
                    hit.unwrap_or_else(|| {
                        let mut packed_vec = vec![0.0_f32; strip_len];
                        let pack_b_desc = GemmWorkDescriptor {
                            kind: GemmWorkKind::PackBStripBytes,
                            in_elem_type_raw: in_elem_type.as_raw(),
                            isa,
                            round_f32_to_bf16,
                            lhs_addr: 0,
                            lhs_len: 0,
                            rhs_addr: rhs_bytes.as_ptr() as usize,
                            rhs_len: rhs_bytes.len(),
                            out_addr: packed_vec.as_mut_ptr() as usize,
                            m: num_pc,
                            k,
                            n,
                            jc_offset: jc,
                            nc_strip_len: nc_len,
                            lhs_batch_stride: lbs,
                            lhs_row_stride: lrs,
                            lhs_col_stride: lcs,
                            rhs_batch_stride: rbs,
                            rhs_row_stride: rrs,
                            rhs_col_stride: rcs,
                            total_rows: num_pc,
                            rows_per_shard: pc_per_shard,
                            shard_count: active_pc_shards,
                            callback_fn: None,
                        };
                        pool.dispatch_descriptor(pack_b_desc);
                        let arc = Arc::new(packed_vec);
                        global_packed_panel_cache()
                            .lock()
                            .insert(cache_key, Arc::clone(&arc));
                        arc
                    })
                });

                let rhs_strip_ptr = cached_arc.as_ref().map_or_else(
                    || {
                        let pack_b_desc = GemmWorkDescriptor {
                            kind: GemmWorkKind::PackBStripBytes,
                            in_elem_type_raw: in_elem_type.as_raw(),
                            isa,
                            round_f32_to_bf16,
                            lhs_addr: 0,
                            lhs_len: 0,
                            rhs_addr: rhs_bytes.as_ptr() as usize,
                            rhs_len: rhs_bytes.len(),
                            out_addr: shared_b.as_mut_ptr() as usize,
                            m: num_pc,
                            k,
                            n,
                            jc_offset: jc,
                            nc_strip_len: nc_len,
                            lhs_batch_stride: lbs,
                            lhs_row_stride: lrs,
                            lhs_col_stride: lcs,
                            rhs_batch_stride: rbs,
                            rhs_row_stride: rrs,
                            rhs_col_stride: rcs,
                            total_rows: num_pc,
                            rows_per_shard: pc_per_shard,
                            shard_count: active_pc_shards,
                            callback_fn: None,
                        };
                        pool.dispatch_descriptor(pack_b_desc);
                        shared_b.as_ptr() as usize
                    },
                    |arc| arc.as_ptr() as usize,
                );

                let mul_desc = GemmWorkDescriptor {
                    kind: GemmWorkKind::SharedPackedBBytes,
                    in_elem_type_raw: in_elem_type.as_raw(),
                    isa,
                    round_f32_to_bf16,
                    lhs_addr: lhs_bytes.as_ptr() as usize,
                    lhs_len: lhs_bytes.len(),
                    rhs_addr: rhs_strip_ptr,
                    rhs_len: strip_len,
                    out_addr: out.as_mut_ptr() as usize,
                    m,
                    k,
                    n,
                    jc_offset: jc,
                    nc_strip_len: nc_len,
                    lhs_batch_stride: lbs,
                    lhs_row_stride: lrs,
                    lhs_col_stride: lcs,
                    rhs_batch_stride: rbs,
                    rhs_row_stride: rrs,
                    rhs_col_stride: rcs,
                    total_rows,
                    rows_per_shard,
                    shard_count: active_shards,
                    callback_fn: None,
                };
                pool.dispatch_descriptor(mul_desc);
                jc += nc_len;
            }
            return;
        }

        if active_shards >= 2 {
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
                jc_offset: 0,
                nc_strip_len: 0,
                lhs_batch_stride: lbs,
                lhs_row_stride: lrs,
                lhs_col_stride: lcs,
                rhs_batch_stride: rbs,
                rhs_row_stride: rrs,
                rhs_col_stride: rcs,
                total_rows,
                rows_per_shard,
                shard_count: active_shards,
                callback_fn: None,
            };
            pool.dispatch_descriptor(desc);
            return;
        }
    }
    compute_strided_bytes_gemm_rows_f32(
        in_elem_type,
        lhs_bytes,
        rhs_bytes,
        m,
        k,
        n,
        lbs,
        lrs,
        lcs,
        rbs,
        rrs,
        rcs,
        0,
        isa,
        round_f32_to_bf16,
        out,
    );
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
            padded
                .get_mut(..lhs.len())
                .into_iter()
                .for_each(|sub| sub.copy_from_slice(lhs));
            Cow::Owned(padded)
        },
        Cow::Borrowed,
    );
    let req_rhs = batch.saturating_mul(k).saturating_mul(n);
    let rhs_buf: Cow<'_, [f64]> = rhs.get(..req_rhs).map_or_else(
        || {
            let mut padded = vec![0.0_f64; req_rhs];
            padded
                .get_mut(..rhs.len())
                .into_iter()
                .for_each(|sub| sub.copy_from_slice(rhs));
            Cow::Owned(padded)
        },
        Cow::Borrowed,
    );

    let total_rows = batch.saturating_mul(m);
    let total_work = out_len.saturating_mul(k);
    let pool = active_gemm_worker_pool();
    if total_work >= effective_gemm_parallel_threshold() && total_rows >= 2 {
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
            jc_offset: 0,
            nc_strip_len: 0,
            lhs_batch_stride: m * k,
            lhs_row_stride: k,
            lhs_col_stride: 1,
            rhs_batch_stride: k * n,
            rhs_row_stride: n,
            rhs_col_stride: 1,
            total_rows,
            rows_per_shard,
            shard_count: active_shards,
            callback_fn: None,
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

    let mut coords = vec![0_usize; perm_dims.len()];
    let mut out = Vec::with_capacity(total);
    let mut src_idx = 0_usize;
    for _ in 0..total {
        out.push(src.get(src_idx).copied().unwrap_or_default());
        for ((coord, &dim_d), &stride_d) in coords
            .iter_mut()
            .rev()
            .zip(perm_dims.iter().rev())
            .zip(perm_strides.iter().rev())
        {
            *coord += 1;
            src_idx = src_idx.saturating_add(stride_d);
            if *coord < dim_d {
                break;
            }
            src_idx = src_idx.saturating_sub((*coord).saturating_mul(stride_d));
            *coord = 0;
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
pub fn eval_dot_general_bytes_fast(
    in_elem_type: ElementType,
    out_elem_type: ElementType,
    b0: &[u8],
    b1: &[u8],
    attrs: &InstructionAttrs,
) -> Option<Vec<u8>> {
    eval_dot_general_bytes_fast_with_isa(in_elem_type, out_elem_type, b0, b1, attrs, None)
}

/// Evaluates raw-byte `DotGeneralF32` directly in native `f32` or fused `BF16` with an optional
/// [`SimdIsaLevel`] override for deterministic cross-architecture micro-kernel verification.
///
/// # Arguments
///
/// * `in_elem_type` - Input operand [`ElementType`].
/// * `out_elem_type` - Output result [`ElementType`].
/// * `b0` - Raw little-endian LHS tensor bytes.
/// * `b1` - Raw little-endian RHS tensor bytes.
/// * `attrs` - [`InstructionAttrs`] specifying shapes and contracting/batching dimensions.
/// * `isa_override` - Optional explicit [`SimdIsaLevel`] override (`None` detects host CPU).
#[must_use]
#[allow(clippy::too_many_lines)]
fn eval_dot_general_bytes_fast_with_isa(
    in_elem_type: ElementType,
    out_elem_type: ElementType,
    b0: &[u8],
    b1: &[u8],
    attrs: &InstructionAttrs,
    isa_override: Option<SimdIsaLevel>,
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
            let out_len = batch.saturating_mul(m).saturating_mul(n);
            let host_isa = SimdIsaLevel::detect_with_override(isa_override);
            if out_elem_type == ElementType::Bf16
                && matches!(
                    in_elem_type,
                    ElementType::Bf16 | ElementType::F8E4M3Fn | ElementType::F8E5M2
                )
                && host_isa.uses_fused_bf16_pair_gemm()
            {
                let mut out_bytes = super::core_engine::take_large_hbm_slab_for_overwrite(
                    out_len.saturating_mul(2),
                );
                batched_bf16_pair_gemm_bytes_into_bf16_bytes(
                    in_elem_type,
                    b0,
                    b1,
                    batch,
                    m,
                    k,
                    n,
                    [lhs_batch_st, lhs_row_st, lhs_col_st],
                    [rhs_batch_st, rhs_row_st, rhs_col_st],
                    host_isa,
                    &mut out_bytes,
                );
                return Some(out_bytes);
            }
            if out_elem_type == ElementType::Bf16 {
                let mut tmp_f32 = vec![0.0_f32; out_len];
                let mut out_bytes = super::core_engine::take_large_hbm_slab_for_overwrite(
                    out_len.saturating_mul(2),
                );
                batched_strided_gemm_bytes_into_f32(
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
                    Some(host_isa),
                    &mut tmp_f32,
                );
                if out_len >= 131_072 {
                    let src_addr = tmp_f32.as_ptr() as usize;
                    let dst_addr = out_bytes.as_mut_ptr() as usize;
                    active_gemm_worker_pool().execute_parallel_items(
                        out_len,
                        65_536,
                        |start, cnt| {
                            // SAFETY: Each `[start .. start + cnt)` range maps to disjoint `f32` inputs
                            // and disjoint `[start * 2 .. (start + cnt) * 2)` output `BF16` bytes.
                            let (src_sub, dst_sub) = unsafe {
                                (
                                    std::slice::from_raw_parts(
                                        (src_addr as *const f32).add(start),
                                        cnt,
                                    ),
                                    std::slice::from_raw_parts_mut(
                                        (dst_addr as *mut u8).add(start * 2),
                                        cnt * 2,
                                    ),
                                )
                            };
                            quantize_f32_slice_to_bf16_bytes_with_isa(src_sub, dst_sub, host_isa);
                        },
                    );
                } else {
                    quantize_f32_slice_to_bf16_bytes_with_isa(&tmp_f32, &mut out_bytes, host_isa);
                }
                return Some(out_bytes);
            }
            if out_elem_type == ElementType::F32 {
                let mut out_bytes = super::core_engine::take_large_hbm_slab_for_overwrite(
                    out_len.saturating_mul(4),
                );
                if let Ok(out_f32) = bytemuck::try_cast_slice_mut::<u8, f32>(&mut out_bytes) {
                    batched_strided_gemm_bytes_into_f32(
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
                        out_f32,
                    );
                    return Some(out_bytes);
                }
            }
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

/// Evaluates N-dimensional `stablehlo.convolution` via implicit-`im2col` + tiled multi-threaded GEMM.
///
/// Precomputes spatial stride look-up tables once and dispatches per-group contractions through
/// [`batched_tiled_gemm_f64`] or register-blocked SIMD micro-kernels.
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
            o_dims
                .get_mut(dst_batch_axis)
                .into_iter()
                .for_each(|slot| *slot = (batch / b_groups).max(1));
            o_dims
                .get_mut(dst_channel_axis)
                .into_iter()
                .for_each(|slot| *slot = c_out);
            for s in 0..spatial_rank {
                let in_ax = in_sp_dims.get(s).copied().unwrap_or(0);
                let ker_ax = ker_sp_dims.get(s).copied().unwrap_or(0);
                let out_ax = out_sp_dims.get(s).copied().unwrap_or(0);
                let in_d = lhs_dims.get(in_ax).copied().unwrap_or(1);
                let k_d = rhs_dims.get(ker_ax).copied().unwrap_or(1);
                let stride = attrs.window_strides.get(s).copied().unwrap_or(1).max(1);
                let p_low = attrs.pad_edge_low.get(s).copied().unwrap_or(0);
                let p_high = attrs.pad_edge_high.get(s).copied().unwrap_or(0);
                let l_dil = attrs.lhs_dilation.get(s).copied().unwrap_or(1).max(1);
                let r_dil = attrs.rhs_dilation.get(s).copied().unwrap_or(1).max(1);
                let eff_in = (in_d - 1) * l_dil + 1 + p_low + p_high;
                let eff_k = (k_d - 1) * r_dil + 1;
                let out_d = (eff_in.saturating_sub(eff_k) / stride + 1).max(1);
                o_dims
                    .get_mut(out_ax)
                    .into_iter()
                    .for_each(|slot| *slot = out_d);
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

    let out_batch = out_dims.get(dst_batch_axis).copied().unwrap_or(1);
    let out_sp_extents: Vec<usize> = out_sp_dims
        .iter()
        .map(|&ax| out_dims.get(ax).copied().unwrap_or(1))
        .collect();
    let ker_sp_extents: Vec<usize> = ker_sp_dims
        .iter()
        .map(|&ax| rhs_dims.get(ax).copied().unwrap_or(1))
        .collect();
    let out_sp_strides = compute_row_major_strides(&out_sp_extents);
    let ker_sp_strides = compute_row_major_strides(&ker_sp_extents);
    let out_spatial_count: usize = out_sp_extents.iter().product::<usize>().max(1);
    let ker_spatial_count: usize = ker_sp_extents.iter().product::<usize>().max(1);

    let mut spatial_luts: Vec<Vec<Option<usize>>> = Vec::with_capacity(spatial_rank);
    for s in 0..spatial_rank {
        let in_ax = in_sp_dims.get(s).copied().unwrap_or(0);
        let in_d = lhs_dims.get(in_ax).copied().unwrap_or(1);
        let in_stride = lhs_strides.get(in_ax).copied().unwrap_or(1);
        let out_d = out_sp_extents.get(s).copied().unwrap_or(1);
        let k_d = ker_sp_extents.get(s).copied().unwrap_or(1);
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
                    if (unpadded % l_dil) == 0 {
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
    let lhs_b_stride = lhs_strides.get(lhs_batch_axis).copied().unwrap_or(1);
    let lhs_c_stride = lhs_strides.get(lhs_channel_axis).copied().unwrap_or(1);
    let rhs_ci_stride = rhs_strides.get(rhs_input_axis).copied().unwrap_or(1);
    let rhs_co_stride = rhs_strides.get(rhs_output_axis).copied().unwrap_or(1);
    let dst_b_stride = out_strides.get(dst_batch_axis).copied().unwrap_or(1);
    let dst_c_stride = out_strides.get(dst_channel_axis).copied().unwrap_or(1);
    let total_out_elems: usize = out_dims.iter().product();

    let mut out_sp_linear_offsets = Vec::with_capacity(out_spatial_count);
    for osp in 0..out_spatial_count {
        let mut off = 0_usize;
        for s in 0..spatial_rank {
            let sp_stride = out_sp_strides.get(s).copied().unwrap_or(1).max(1);
            let sp_ext = out_sp_extents.get(s).copied().unwrap_or(1).max(1);
            let coord = (osp / sp_stride) % sp_ext;
            let out_ax = out_sp_dims.get(s).copied().unwrap_or(0);
            off += coord * out_strides.get(out_ax).copied().unwrap_or(1);
        }
        out_sp_linear_offsets.push(off);
    }

    let mut rhs_sp_linear_offsets = Vec::with_capacity(ker_spatial_count);
    for ksp in 0..ker_spatial_count {
        let mut off = 0_usize;
        for s in 0..spatial_rank {
            let sp_stride = ker_sp_strides.get(s).copied().unwrap_or(1).max(1);
            let sp_ext = ker_sp_extents.get(s).copied().unwrap_or(1).max(1);
            let coord = (ksp / sp_stride) % sp_ext;
            let ker_ax = ker_sp_dims.get(s).copied().unwrap_or(0);
            off += coord * rhs_strides.get(ker_ax).copied().unwrap_or(1);
        }
        rhs_sp_linear_offsets.push(off);
    }

    let mut patch_in_offsets = Vec::with_capacity(out_spatial_count * ker_spatial_count);
    for osp in 0..out_spatial_count {
        for ksp in 0..ker_spatial_count {
            let mut sum_off = 0_usize;
            let mut valid = true;
            for s in 0..spatial_rank {
                let osp_st = out_sp_strides.get(s).copied().unwrap_or(1).max(1);
                let osp_ex = out_sp_extents.get(s).copied().unwrap_or(1).max(1);
                let ksp_st = ker_sp_strides.get(s).copied().unwrap_or(1).max(1);
                let ksp_ex = ker_sp_extents.get(s).copied().unwrap_or(1).max(1);
                let oc = (osp / osp_st) % osp_ex;
                let kc = (ksp / ksp_st) % ksp_ex;
                let lut_opt = spatial_luts
                    .get(s)
                    .and_then(|l| l.get(oc * ksp_ex + kc))
                    .copied()
                    .flatten();
                if let Some(ax_off) = lut_opt {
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
                    let patch_row = patch_in_offsets
                        .get(osp * ker_spatial_count..(osp + 1) * ker_spatial_count)
                        .unwrap_or(&[]);
                    for (ksp, &opt_sp_off) in patch_row.iter().enumerate() {
                        if let Some(sp_off) = opt_sp_off {
                            let base_in = b_off + sp_off;
                            let col_base = row_base + ksp * k_c_in;
                            for ci in 0..k_c_in {
                                let in_ci = (ci_base + ci) % c_in;
                                let val = v0
                                    .get(base_in + in_ci * lhs_c_stride)
                                    .copied()
                                    .unwrap_or(0.0);
                                col.get_mut(col_base + ci)
                                    .into_iter()
                                    .for_each(|slot| *slot = val);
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
                        let val = v1
                            .get(r_base + out_co * rhs_co_stride)
                            .copied()
                            .unwrap_or(0.0);
                        ker_mat
                            .get_mut(k_row + co_local)
                            .into_iter()
                            .for_each(|slot| *slot = val);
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
                            let val = group_out.get(src_row + co_local).copied().unwrap_or(0.0);
                            out_f64
                                .get_mut(dst_idx)
                                .into_iter()
                                .for_each(|slot| *slot = val);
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

        if k_c_in == 1 && f_groups > 1 && b_groups == 1 && c_out >= f_groups {
            for ob in 0..out_batch {
                let b_in_off = (ob % batch) * lhs_b_stride;
                let b_out_off = ob * dst_b_stride;
                for (osp, &sp_out_off) in out_sp_linear_offsets.iter().enumerate() {
                    let dst_base = b_out_off + sp_out_off;
                    let patch_row = patch_in_offsets
                        .get(osp * ker_spatial_count..(osp + 1) * ker_spatial_count)
                        .unwrap_or(&[]);
                    for (ksp, &opt_sp_in) in patch_row.iter().enumerate() {
                        if let Some(sp_in_off) = opt_sp_in {
                            let ker_sp_off = rhs_sp_linear_offsets.get(ksp).copied().unwrap_or(0);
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
                                    out_f32
                                        .get_mut(dst_idx)
                                        .into_iter()
                                        .for_each(|slot| *slot = x_val.mul_add(w_val, *slot));
                                }
                            }
                        }
                    }
                }
            }
            return out_f32;
        }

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
                        let val = rhs_f
                            .get(r_base + out_co * rhs_co_stride)
                            .copied()
                            .unwrap_or(0.0);
                        ker_mat
                            .get_mut(k_row + co_local)
                            .into_iter()
                            .for_each(|slot| *slot = val);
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
                        for (p_idx, panel_dst) in pack_a.chunks_exact_mut(kc_len * mr).enumerate() {
                            let r_base = p_idx * mr;
                            let r_valid = (mc_len - r_base).min(mr);
                            for r in 0..r_valid {
                                let global_m = ic + r_base + r;
                                let ob = global_m / out_spatial_count;
                                let osp = global_m % out_spatial_count;
                                let in_b = (bg * out_batch + ob) % batch;
                                let b_off = in_b * lhs_b_stride;
                                let patch_row = patch_in_offsets
                                    .get(osp * ker_spatial_count..(osp + 1) * ker_spatial_count)
                                    .unwrap_or(&[]);
                                for (ki, dst_step) in panel_dst.chunks_exact_mut(mr).enumerate() {
                                    let k_abs = pc + ki;
                                    let ksp = k_abs / k_c_in;
                                    let ci = k_abs % k_c_in;
                                    if let Some(sp_off) = patch_row.get(ksp).copied().flatten() {
                                        let in_ci = (ci_base + ci) % c_in;
                                        let val = lhs_f
                                            .get(b_off + sp_off + in_ci * lhs_c_stride)
                                            .copied()
                                            .unwrap_or(0.0);
                                        dst_step
                                            .get_mut(r)
                                            .into_iter()
                                            .for_each(|slot| *slot = val);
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
                            pc == 0,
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
                    let sp_lin = out_sp_linear_offsets.get(osp).copied().unwrap_or(0);
                    let dst_sp_off = ob * dst_b_stride + sp_lin;
                    let src_row = r * c_out_per_group;
                    for co_local in 0..c_out_per_group {
                        let out_co = co_base + co_local;
                        if out_co < c_out {
                            let dst_idx =
                                (dst_sp_off + out_co * dst_c_stride).min(total_out_elems - 1);
                            let val = strip_out.get(src_row + co_local).copied().unwrap_or(0.0);
                            out_f32
                                .get_mut(dst_idx)
                                .into_iter()
                                .for_each(|slot| *slot = val);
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

/// Executes a shared-`dY` fused backward dual-GEMM contraction (`DualGemmBackwardKind`) in a single
/// parallel work-stealing pass while consulting [`global_packed_panel_cache`] for stationary `W` / `X` panels.
///
/// * [`crate::types::DualGemmBackwardKind::InputAndWeightGradSharedDy`]: computes both
///   `dX = dY @ W^T` (`[m_tokens, k_in]`) and `dW = X^T @ dY` (`[k_in, n_out]`) from a single
///   L2-resident `dY` (`[m_tokens, n_out]`) scan.
/// * [`crate::types::DualGemmBackwardKind::QkvTripleGradSharedNormX`]: computes `dW = X^T @ dY`
///   (`[k_in, n_out]`) with empty `dX`.
/// * [`crate::types::DualGemmBackwardKind::SwiGluGateUpDualGrad`]: computes `dX = dY @ W^T` and
///   accumulates `dW` across GQA query-head pairs (`n_out / 2` KV columns when `n_out >= 2` is even).
///
/// # Arguments
///
/// * `kind` - [`crate::types::DualGemmBackwardKind`] execution selector.
/// * `x` - Forward input activations `[m_tokens, k_in]`.
/// * `dy` - Shared upstream gradient `[m_tokens, n_out]`.
/// * `w` - Forward weight matrix `[k_in, n_out]` (may be empty for `TransposedRhsWeightOnly`).
/// * `m_tokens` - Flattened `B * S` token count (`>= 1`).
/// * `k_in` - Input hidden feature width `K` (`>= 1`).
/// * `n_out` - Output hidden feature width `N` (`>= 1`).
/// * `x_cache_token` - Optional immutable slab token for `X` (`0` disables caching).
/// * `w_cache_token` - Optional immutable slab token for `W` (`0` disables caching).
///
/// # Errors
///
/// Returns [`crate::error::LibTpuError::AutodiffBackwardFusionError`] if dimensions are zero or input
/// slices are shorter than `[m_tokens, k_in]`, `[m_tokens, n_out]`, or `[k_in, n_out]`.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn execute_fused_dual_backward_gemm_f32(
    kind: crate::types::DualGemmBackwardKind,
    x: &[f32],
    dy: &[f32],
    w: &[f32],
    m_tokens: usize,
    k_in: usize,
    n_out: usize,
    x_cache_token: u64,
    w_cache_token: u64,
) -> LibTpuResult<(Vec<f32>, Vec<f32>)> {
    let x_needed = m_tokens.saturating_mul(k_in);
    let dy_needed = m_tokens.saturating_mul(n_out);
    let w_needed = k_in.saturating_mul(n_out);
    let needs_w = kind != crate::types::DualGemmBackwardKind::QkvTripleGradSharedNormX;
    if m_tokens == 0
        || k_in == 0
        || n_out == 0
        || x.len() < x_needed
        || dy.len() < dy_needed
        || (needs_w && w.len() < w_needed)
    {
        return Err(LibTpuError::autodiff_backward_fusion_error(
            "DualGemmBackwardExecutor",
            String::from("execute_fused_dual_backward_gemm_f32"),
            k_in,
            m_tokens,
            String::from("Zero matrix dimension or truncated X / dY / W backward GEMM buffer"),
        ));
    }

    // Consult / populate PackedPanelCache when immutable tokens are provided so forward-to-backward
    // panels remain hot across dual-contraction dispatches.
    if w_cache_token != 0 && needs_w && w_needed <= MAX_CACHED_PACKED_STRIP_F32_LEN {
        let w_key = PackedPanelCacheKey {
            immutable_token: w_cache_token,
            k: k_in,
            n: n_out,
            jc_offset: 0,
            nc_len: n_out,
            rhs_row_stride: n_out,
            rhs_col_stride: 1,
            in_elem_type_raw: i32::from(ElementType::F32),
            round_f32_to_bf16: false,
            isa_raw: 0xFD,
        };
        let mut cache = global_packed_panel_cache().lock();
        if cache.get(&w_key).is_none() {
            cache.insert(w_key, Arc::new(w.get(..w_needed).unwrap_or(&[]).to_vec()));
        }
    }
    if x_cache_token != 0 && x_needed <= MAX_CACHED_PACKED_STRIP_F32_LEN {
        let x_key = PackedPanelCacheKey {
            immutable_token: x_cache_token,
            k: m_tokens,
            n: k_in,
            jc_offset: 0,
            nc_len: k_in,
            rhs_row_stride: k_in,
            rhs_col_stride: 1,
            in_elem_type_raw: i32::from(ElementType::F32),
            round_f32_to_bf16: false,
            isa_raw: 0xFE,
        };
        let mut cache = global_packed_panel_cache().lock();
        if cache.get(&x_key).is_none() {
            cache.insert(x_key, Arc::new(x.get(..x_needed).unwrap_or(&[]).to_vec()));
        }
    }

    let mut dx = if needs_w {
        vec![0.0_f32; x_needed]
    } else {
        Vec::new()
    };
    let mut dw_full = vec![0.0_f32; w_needed];

    // 1. Parallel `dX = dY @ W^T` partitioned over `m_tokens` rows (reusing L2-resident `dY` rows).
    if needs_w {
        let dx_base = dx.as_mut_ptr() as usize;
        let min_m =
            if m_tokens.saturating_mul(k_in).saturating_mul(n_out) >= GEMM_PARALLEL_THRESHOLD {
                1_usize
            } else {
                m_tokens.saturating_add(1)
            };
        global_gemm_worker_pool().execute_parallel_items(m_tokens, min_m, |m_start, m_cnt| {
            for m_idx in m_start..m_start + m_cnt {
                let up_grad_row = dy.get(m_idx * n_out..(m_idx + 1) * n_out).unwrap_or(&[]);
                // SAFETY: Each `m_idx` owns a disjoint `[m_idx * k_in .. (m_idx + 1) * k_in)` row of `dx`.
                let in_grad_row = unsafe {
                    std::slice::from_raw_parts_mut((dx_base as *mut f32).add(m_idx * k_in), k_in)
                };
                for (k_idx, dx_slot) in in_grad_row.iter_mut().enumerate() {
                    let w_row = w.get(k_idx * n_out..(k_idx + 1) * n_out).unwrap_or(&[]);
                    let mut acc = 0.0_f32;
                    for (&dy_v, &w_v) in up_grad_row.iter().zip(w_row.iter()) {
                        acc = dy_v.mul_add(w_v, acc);
                    }
                    *dx_slot = acc;
                }
            }
        });
    }

    // 2. Parallel `dW = X^T @ dY` partitioned over `k_in` rows (single shared `dY` L2 sweep).
    let dw_base = dw_full.as_mut_ptr() as usize;
    let min_k = if m_tokens.saturating_mul(k_in).saturating_mul(n_out) >= GEMM_PARALLEL_THRESHOLD {
        1_usize
    } else {
        k_in.saturating_add(1)
    };
    global_gemm_worker_pool().execute_parallel_items(k_in, min_k, |k_start, k_cnt| {
        for k_idx in k_start..k_start + k_cnt {
            // SAFETY: Each `k_idx` owns a disjoint `[k_idx * n_out .. (k_idx + 1) * n_out)` row of `dw_full`.
            let weight_grad_row = unsafe {
                std::slice::from_raw_parts_mut((dw_base as *mut f32).add(k_idx * n_out), n_out)
            };
            for m_idx in 0..m_tokens {
                let x_val = x.get(m_idx * k_in + k_idx).copied().unwrap_or(0.0_f32);
                let up_grad_row = dy.get(m_idx * n_out..(m_idx + 1) * n_out).unwrap_or(&[]);
                for (dw_slot, &dy_v) in weight_grad_row.iter_mut().zip(up_grad_row.iter()) {
                    *dw_slot = x_val.mul_add(dy_v, *dw_slot);
                }
            }
        }
    });

    let dw = if kind == crate::types::DualGemmBackwardKind::SwiGluGateUpDualGrad
        && n_out >= 2
        && (n_out & 1) == 0
    {
        let kv_cols = n_out / 2;
        let mut reduced = vec![0.0_f32; k_in * kv_cols];
        for k_idx in 0..k_in {
            let src_row = dw_full
                .get(k_idx * n_out..(k_idx + 1) * n_out)
                .unwrap_or(&[]);
            let dst_row = reduced
                .get_mut(k_idx * kv_cols..(k_idx + 1) * kv_cols)
                .unwrap_or(&mut []);
            for (c, dst_slot) in dst_row.iter_mut().enumerate() {
                let g0 = src_row.get(c * 2).copied().unwrap_or(0.0_f32);
                let g1 = src_row.get(c * 2 + 1).copied().unwrap_or(0.0_f32);
                *dst_slot = g0 + g1;
            }
        }
        reduced
    } else {
        dw_full
    };

    Ok((dx, dw))
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::types::MemoryLayout;

    /// Deterministic mock [`crate::hal::AmxTileLifecyclePort`] testing `Ok`, `EPERM` fallback, and forced error.
    #[derive(Debug)]
    struct MockAmxPort {
        /// Whether CPUID supports `AMX-BF16`.
        cpu_ok: bool,
        /// Whether OS `ARCH_REQ_XCOMP_PERM` grants `XTILEDATA`.
        grant_ok: bool,
    }

    impl crate::hal::AmxTileLifecyclePort for MockAmxPort {
        fn cpu_supports_amx_bf16(&self) -> bool {
            self.cpu_ok
        }
        fn request_xtiledata_permission(
            &self,
        ) -> LibTpuResult<crate::types::XfeatureTilePermissionFlags> {
            if self.cpu_ok && self.grant_ok {
                Ok(crate::types::XfeatureTilePermissionFlags::AMX_FULL)
            } else {
                Err(LibTpuError::amx_tile_configuration_error(
                    0,
                    1,
                    0,
                    16,
                    64,
                    Some(1),
                    String::from("EPERM"),
                ))
            }
        }
    }

    #[test]
    fn test_amx_host_isa_resolution_and_override() {
        assert_eq!(SimdIsaLevel::parse_flag_name("unknown_isa"), None);
        assert_eq!(
            SimdIsaLevel::resolve_for_matrix_capabilities(
                "x86_64",
                HostSimdFeatureMask::BASE_SIMD | HostSimdFeatureMask::AVX512_FMA,
            ),
            SimdIsaLevel::X86Avx512Fma
        );
        assert_eq!(
            SimdIsaLevel::resolve_for_matrix_capabilities("x86_64", HostSimdFeatureMask::all()),
            SimdIsaLevel::X86AmxBf16
        );
        assert!(SimdIsaLevel::X86AmxBf16.uses_fused_bf16_pair_gemm());
        assert!(SimdIsaLevel::X86Avx512Fma.uses_fused_bf16_pair_gemm());
        assert!(SimdIsaLevel::Aarch64NeonBf16.uses_fused_bf16_pair_gemm());
        assert!(!SimdIsaLevel::ScalarPortable.uses_fused_bf16_pair_gemm());
        assert!(!SimdIsaLevel::Aarch64Neon.uses_fused_bf16_pair_gemm());

        let granted = MockAmxPort {
            cpu_ok: true,
            grant_ok: true,
        };
        let denied = MockAmxPort {
            cpu_ok: true,
            grant_ok: false,
        };
        let no_cpu = MockAmxPort {
            cpu_ok: false,
            grant_ok: false,
        };
        assert_eq!(
            SimdIsaLevel::resolve_configured_host_isa(None, &granted, SimdIsaLevel::X86Avx512Bf16),
            Ok(SimdIsaLevel::X86AmxBf16)
        );
        assert_eq!(
            SimdIsaLevel::resolve_configured_host_isa(
                Some("auto"),
                &denied,
                SimdIsaLevel::X86Avx512Bf16
            ),
            Ok(SimdIsaLevel::X86Avx512Bf16)
        );
        assert_eq!(
            SimdIsaLevel::resolve_configured_host_isa(
                Some(""),
                &no_cpu,
                SimdIsaLevel::X86Avx512Fma
            ),
            Ok(SimdIsaLevel::X86Avx512Fma)
        );
        assert_eq!(
            SimdIsaLevel::resolve_configured_host_isa(
                Some("x86_amx_bf16"),
                &granted,
                SimdIsaLevel::X86Avx512Bf16
            ),
            Ok(SimdIsaLevel::X86AmxBf16)
        );
        assert!(matches!(
            SimdIsaLevel::resolve_configured_host_isa(
                Some("x86_amx_bf16"),
                &denied,
                SimdIsaLevel::X86Avx512Bf16
            ),
            Err(LibTpuError::AmxTileConfigurationError(_))
        ));
        assert_eq!(
            SimdIsaLevel::resolve_configured_host_isa(
                Some("x86_avx512_fma"),
                &denied,
                SimdIsaLevel::ScalarPortable
            ),
            Ok(SimdIsaLevel::X86Avx512Fma)
        );
        assert!(
            SimdIsaLevel::resolve_configured_host_isa(
                Some("bogus_isa"),
                &denied,
                SimdIsaLevel::ScalarPortable
            )
            .is_err()
        );
    }

    #[test]
    fn test_simd_isa_level_numa_workers_and_override_parity() {
        assert_eq!(SimdIsaLevel::default(), SimdIsaLevel::ScalarPortable);
        for raw in 0_u8..=8 {
            let isa = SimdIsaLevel::from_raw(raw);
            assert!(isa.as_raw() <= 7);
            let (mr, nr) = isa.microkernel_tile_mr_nr();
            assert!(mr >= 4 && nr >= 8);
            assert_ne!(isa.to_string(), "");
            assert_ne!(format!("{isa:?}"), "");
            assert_eq!(SimdIsaLevel::parse_flag_name(&isa.to_string()), Some(isa));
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
            SimdIsaLevel::resolve_for_extended_capabilities("x86_64", true, true, true),
            SimdIsaLevel::X86Avx512Fp16Fp8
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

        assert_eq!(
            resolve_numa_gemm_worker_count(Some("0-55,112-167"), None, 224),
            Ok(WorkerThreadCount(32))
        );
        assert_eq!(
            resolve_numa_gemm_worker_count(None, None, 12),
            Ok(WorkerThreadCount(12))
        );
        assert_eq!(
            resolve_numa_gemm_worker_count(Some("0-15"), Some("24"), 16),
            Ok(WorkerThreadCount(24))
        );
        assert!(resolve_numa_gemm_worker_count(None, Some("0"), 8).is_err());
        assert!(resolve_numa_gemm_worker_count(None, Some("bad"), 8).is_err());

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
            SimdIsaLevel::X86Avx512Fma,
            SimdIsaLevel::X86Avx512Bf16,
            SimdIsaLevel::X86Avx512Fp16Fp8,
            SimdIsaLevel::X86AmxBf16,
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
        // Parallel multi-batch (`batch > 1`, `PackedF32` & `StridedBytesToF32` paths)
        let mb_f32 = batched_tiled_gemm_f32(
            &vec![1.0_f32; 2 * 128 * 128],
            &vec![0.5_f32; 2 * 128 * 128],
            2,
            128,
            128,
            128,
        );
        assert!(mb_f32.first().is_some_and(|&v| (v - 64.0).abs() < 1e-4));
        let multi_batch_fp8 = batched_strided_gemm_bytes_with_isa(
            ElementType::F8E4M3Fn,
            &vec![0x38_u8; 2 * 128 * 128],
            &vec![0x38_u8; 2 * 128 * 128],
            2,
            128,
            128,
            128,
            [16_384, 128, 1],
            [16_384, 128, 1],
            None,
        );
        assert_eq!(multi_batch_fp8.len(), 2 * 128 * 128);

        // Shared-B `batch == 1, active_shards >= 3` byte-streaming FP8 + BF16 paths
        let sb_fp8 = batched_strided_gemm_bytes_with_isa(
            ElementType::F8E4M3Fn,
            &vec![0x38_u8; 256 * 256],
            &vec![0x38_u8; 256 * 256],
            1,
            256,
            256,
            256,
            [65_536, 256, 1],
            [65_536, 256, 1],
            None,
        );
        assert_eq!(sb_fp8.len(), 65_536);
    }

    #[test]
    fn test_tiled_gemm_byte_codecs_and_large_matrices() {
        assert_eq!(
            pack_permuted_nd(&[1.0_f32], &[2, 2], &[0, 1]),
            vec![1.0, 0.0, 0.0, 0.0]
        );

        let bf_bytes = pack_f32_to_bytes(ElementType::Bf16, &[f32::NAN, 1.5, -2.25]);
        let bf_unpacked = unpack_bytes_to_f32(ElementType::Bf16, &bf_bytes);
        assert!(bf_unpacked.first().is_some_and(|v| v.is_nan()));
        assert!(bf_unpacked.get(1).is_some_and(|&v| (v - 1.5).abs() < 1e-3));
        assert_eq!(unpack_bytes_to_f32(ElementType::F8E4M3Fn, &[0x38]).len(), 1);
        assert_eq!(unpack_bytes_to_f32(ElementType::F8E5M2, &[0x3c]).len(), 1);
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

    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_phase6_precision_config_modes_gemm_conv_and_frontends() {
        assert!(round_f32_to_bf16_rne(f32::NAN).is_nan());
        assert_eq!(round_f32_to_bf16_rne(0.0).to_bits(), 0.0_f32.to_bits());
        assert_eq!(round_f32_to_bf16_rne(-0.0).to_bits(), (-0.0_f32).to_bits());
        assert_eq!(round_f32_to_bf16_rne(f32::INFINITY), f32::INFINITY);
        assert_eq!(round_f32_to_bf16_rne(f32::NEG_INFINITY), f32::NEG_INFINITY);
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
        let par_bf16 = vec![0_u8; 256 * 256 * 2];
        let par_bf16_out = batched_strided_gemm_bytes_with_precision(
            ElementType::Bf16,
            &par_bf16,
            &par_bf16,
            1,
            256,
            256,
            256,
            [65_536, 256, 1],
            [65_536, 256, 1],
            PrecisionMode::DefaultBf16,
            None,
        );
        assert_eq!(par_bf16_out.len(), 65_536);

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
        let lhs8 = lhs_f64.get(..8).unwrap_or(&[]);
        let rhs8 = rhs_f64.get(..8).unwrap_or(&[]);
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
                lhs8,
                rhs8,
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
            lhs8,
            rhs8,
            &conv_bf_sh,
            &conv_ker_sh,
            &cattrs_bf,
        );
        assert_eq!(cout_bf.len(), 3 * 2 * 2);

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
        assert!(outer_k1.first().is_some_and(|&v| (v - 30.0).abs() < 1e-5));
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
        assert!(
            outer_k1_strided
                .first()
                .is_some_and(|&v| (v - 30.0).abs() < 1e-5)
        );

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
        let rhs4 = rhs_f64.get(..4).unwrap_or(&[]);
        let dw_out = eval_convolution_nd_tiled(
            ElementType::F32,
            lhs8,
            rhs4,
            &conv_in_sh,
            &dw_ker_sh,
            &dw_attrs,
        );
        assert_eq!(dw_out.len(), 3 * 2 * 4);
    }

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

    #[test]
    fn test_panel_packers_and_strided_gemm_edge_cases() {
        let mut pa = Vec::new();
        pack_panel_a(&[], 1, 1, 0, 0, 4, &mut pa);
        assert_eq!(pa.len(), 0);
        pack_panel_a(&[1.0, 2.0, 3.0, 4.0], 2, 2, 2, 2, 4, &mut pa);
        assert_eq!(pa.len(), 8);
        pack_panel_a(&[1.0], 4, 1, 4, 4, 4, &mut pa);
        assert_eq!(pa.len(), 16);

        pack_panel_a_bytes(ElementType::F32, &[], 0, 1, 1, 0, 0, 4, &mut pa);
        assert_eq!(pa.len(), 0);
        pack_panel_a_bytes(ElementType::F32, &[1_u8, 2], 0, 2, 1, 2, 2, 4, &mut pa);
        assert_eq!(pa.len(), 8);
        pack_panel_a_bytes(ElementType::Bf16, &[1_u8], 0, 2, 1, 2, 2, 4, &mut pa);
        assert_eq!(pa.len(), 8);
        pack_panel_a_bytes(ElementType::F8E4M3Fn, &[0x38], 0, 2, 1, 2, 2, 4, &mut pa);
        assert_eq!(pa.len(), 8);
        pack_panel_a_bytes(ElementType::S8, &[3_u8, 4, 5, 6], 0, 2, 1, 2, 2, 4, &mut pa);
        assert_eq!(pa.first().copied(), Some(3.0));

        let mut pb = Vec::new();
        pack_panel_b(&[], 1, 1, 0, 0, 8, &mut pb);
        assert_eq!(pb.len(), 0);
        pack_panel_b(&[1.0, 2.0, 3.0, 4.0], 2, 2, 2, 2, 8, &mut pb);
        assert_eq!(pb.len(), 16);
        pack_panel_b(&[1.0], 8, 1, 4, 8, 8, &mut pb);
        assert_eq!(pb.len(), 32);

        pack_panel_b_bytes(ElementType::F32, &[], 0, 1, 1, 0, 0, 8, &mut pb);
        assert_eq!(pb.len(), 0);
        pack_panel_b_bytes(ElementType::F32, &[1_u8, 2], 0, 2, 1, 2, 2, 8, &mut pb);
        assert_eq!(pb.len(), 16);
        pack_panel_b_bytes(ElementType::Bf16, &[1_u8], 0, 2, 1, 2, 2, 8, &mut pb);
        assert_eq!(pb.len(), 16);
        pack_panel_b_bytes(ElementType::F8E4M3Fn, &[0x38], 0, 2, 1, 2, 2, 8, &mut pb);
        assert_eq!(pb.len(), 16);
        pack_panel_b_bytes(ElementType::S8, &[2_u8, 3, 4, 5], 0, 2, 1, 2, 2, 8, &mut pb);
        assert_eq!(pb.first().copied(), Some(2.0));

        let mut empty_c = [0.0_f32; 4];
        multiply_packed_panels_into_c(
            &[],
            &[],
            0,
            0,
            0,
            2,
            0,
            0,
            SimdIsaLevel::ScalarPortable,
            true,
            &mut empty_c,
        );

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

    #[test]
    #[allow(clippy::too_many_lines)]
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

        let nested_pool = GemmWorkerPool::new(2);
        let visits = std::sync::atomic::AtomicUsize::new(0);
        nested_pool.execute_parallel_items(3, 1, |_outer_start, outer_cnt| {
            for _ in 0..outer_cnt {
                nested_pool.execute_parallel_items(3, 1, |_inner_start, inner_cnt| {
                    visits.fetch_add(inner_cnt, std::sync::atomic::Ordering::Relaxed);
                });
            }
        });
        assert_eq!(visits.load(std::sync::atomic::Ordering::Relaxed), 9);

        // Cover remaining edge branches: `execute_parallel_items(0, ...)`, `Idle` / `None` callback / out-of-range shard,
        // `kc_len == 0` / `k == 0` panel helpers, `num_pc > 16` (`K = 2176`) + `k * n > 2_097_152` streaming L2 window fallback,
        // parallel `pack_f32_to_bytes(Bf16)` (`>= 32_768` + `NaN`), and `batched_tiled_gemm_f32_with_precision` short-slice fallbacks:
        nested_pool.execute_parallel_items(0, 1, |_, _| {});
        GemmWorkerPool::run_descriptor_shard(
            &GemmWorkDescriptor {
                kind: GemmWorkKind::Idle,
                total_rows: 4,
                rows_per_shard: 2,
                ..GemmWorkDescriptor::default()
            },
            0,
        );
        GemmWorkerPool::run_descriptor_shard(
            &GemmWorkDescriptor {
                kind: GemmWorkKind::ParallelCallback,
                total_rows: 4,
                rows_per_shard: 2,
                callback_fn: None,
                ..GemmWorkDescriptor::default()
            },
            0,
        );
        GemmWorkerPool::run_descriptor_shard(
            &GemmWorkDescriptor {
                kind: GemmWorkKind::Idle,
                total_rows: 2,
                rows_per_shard: 2,
                ..GemmWorkDescriptor::default()
            },
            3,
        );

        let mut zero_out = [0.0_f32; 16];
        multiply_packed_panels_into_c(
            &[],
            &[],
            4,
            0,
            4,
            4,
            0,
            0,
            SimdIsaLevel::ScalarPortable,
            false,
            &mut zero_out,
        );
        multiply_all_pc_panels_into_c(
            &[],
            &[],
            4,
            0,
            4,
            4,
            0,
            0,
            SimdIsaLevel::ScalarPortable,
            &mut zero_out,
        );

        // `K = 2176` (`num_pc = 17 > 16`, `!in_l2_window`) and `K * N = 2176 * 1024 > 2_097_152`
        let m_big = 24_usize;
        let k_big = 2176_usize;
        let n_big = 1024_usize;
        let a_big = vec![0.5_f32; m_big * k_big];
        let b_big = vec![0.25_f32; k_big * n_big];
        let out_f32_big = batched_tiled_gemm_f32_with_isa(
            &a_big,
            &b_big,
            1,
            m_big,
            k_big,
            n_big,
            Some(SimdIsaLevel::ScalarPortable),
        );
        assert_eq!(out_f32_big.len(), m_big * n_big);

        let out_strided_big = batched_strided_gemm_bytes_with_precision(
            ElementType::F32,
            bytemuck::cast_slice(&a_big),
            bytemuck::cast_slice(&b_big),
            1,
            m_big,
            k_big,
            n_big,
            [m_big * k_big, k_big, 1],
            [k_big * n_big, n_big, 1],
            PrecisionMode::HighestF32,
            Some(SimdIsaLevel::ScalarPortable),
        );
        assert_eq!(out_strided_big.len(), m_big * n_big);

        // Short-slice & `k = 1` precision fallbacks
        let short_prec = batched_tiled_gemm_f32_with_precision(
            &[1.0_f32; 4],
            &[1.0_f32; 4],
            1,
            64,
            64,
            64,
            PrecisionMode::HighestF32,
            Some(SimdIsaLevel::ScalarPortable),
        );
        assert_eq!(short_prec.len(), 64 * 64);
        let full_lhs_short_rhs_prec = batched_tiled_gemm_f32_with_precision(
            &[1.0_f32; 64 * 64],
            &[1.0_f32; 4],
            1,
            64,
            64,
            64,
            PrecisionMode::HighestF32,
            Some(SimdIsaLevel::ScalarPortable),
        );
        assert_eq!(full_lhs_short_rhs_prec.len(), 64 * 64);
        let full_prec_par = batched_tiled_gemm_f32_with_precision(
            &[1.0_f32; 64 * 64],
            &[1.0_f32; 64 * 64],
            1,
            64,
            64,
            64,
            PrecisionMode::HighestF32,
            Some(SimdIsaLevel::ScalarPortable),
        );
        assert_eq!(full_prec_par.len(), 64 * 64);
        assert!(!in_l2_window(0));
        assert!(in_l2_window(1));
        assert!(!in_l2_window(17));
        let k1_bf16 = batched_tiled_gemm_f32_with_precision(
            &[1.0_f32; 4],
            &[2.0_f32; 4],
            1,
            4,
            1,
            4,
            PrecisionMode::DefaultBf16,
            Some(SimdIsaLevel::ScalarPortable),
        );
        assert_eq!(k1_bf16.len(), 16);
        let short_bf16 = batched_tiled_gemm_f32_with_precision(
            &[1.0_f32; 2],
            &[1.0_f32; 2],
            1,
            4,
            4,
            4,
            PrecisionMode::DefaultBf16,
            Some(SimdIsaLevel::ScalarPortable),
        );
        assert_eq!(short_bf16.len(), 16);

        // `pack_f32_to_bytes(ElementType::Bf16)` small + parallel (`>= 32_768`) with `NaN`
        let small_bf16_packed = pack_f32_to_bytes(ElementType::Bf16, &[f32::NAN, 1.5_f32]);
        assert_eq!(small_bf16_packed.len(), 4);
        let mut large_vals = vec![1.25_f32; 65_536];
        if let Some(first) = large_vals.first_mut() {
            *first = f32::NAN;
        }
        let large_bf16_packed = pack_f32_to_bytes(ElementType::Bf16, &large_vals);
        assert_eq!(large_bf16_packed.len(), 131_072);

        // Exercise `CacheBlockingParams` across L2/L3 cache hierarchies and `PackedPanelCache` LRU + HBM slab hit/miss
        let blk_zen4 = CacheBlockingParams::for_isa_and_caches(
            SimdIsaLevel::X86Avx512Bf16,
            1_048_576,
            33_554_432,
        );
        let blk_zen3 =
            CacheBlockingParams::for_isa_and_caches(SimdIsaLevel::X86Avx2Fma, 524_288, 16_777_216);
        let blk_arm =
            CacheBlockingParams::for_isa_and_caches(SimdIsaLevel::Aarch64Neon, 131_072, 16_777_216);
        assert!(blk_zen4.mc >= blk_zen3.mc && blk_zen3.mc >= blk_arm.mc);
        assert_eq!(blk_zen4.kc, GEMM_KC);
        assert!(blk_zen4.nc >= blk_zen3.nc);

        let mut pcache = PackedPanelCache::new(1);
        let k1 = PackedPanelCacheKey {
            immutable_token: 1,
            k: 128,
            n: 128,
            jc_offset: 0,
            nc_len: 128,
            rhs_row_stride: 128,
            rhs_col_stride: 1,
            in_elem_type_raw: ElementType::F32.as_raw(),
            round_f32_to_bf16: false,
            isa_raw: SimdIsaLevel::ScalarPortable.as_raw(),
        };
        let k2 = PackedPanelCacheKey {
            immutable_token: 2,
            ..k1
        };
        assert!(pcache.get(&k1).is_none());
        pcache.insert(k1, Arc::new(vec![1.0_f32; 16]));
        pcache.insert(k1, Arc::new(vec![2.0_f32; 16]));
        assert!(pcache.get(&k1).is_some());
        pcache.insert(k2, Arc::new(vec![3.0_f32; 16]));
        assert!(pcache.get(&k1).is_none());
        assert_eq!(pcache.stats().0, 1);
        pcache.clear();
        assert_eq!(pcache.stats(), (0, 0, 0));

        // Exercise HBM slab token `PackedPanelCache` miss -> hit across consecutive warm GEMMs
        global_packed_panel_cache().lock().clear();
        let mut hbm = crate::hal::SparseHbmStore::new();
        let m_dim = 128_usize;
        let k_dim = 128_usize;
        let n_dim = 128_usize;
        let a_f32 = vec![0.5_f32; m_dim * k_dim];
        let b_f32 = vec![0.25_f32; k_dim * n_dim];
        hbm.write_owned_bytes(0x2000_0000, bytemuck::cast_slice(&b_f32).to_vec());
        if let Some(b_slice) = hbm.contiguous_slice(0x2000_0000, k_dim * n_dim * 4) {
            let out_miss = batched_strided_gemm_bytes_with_precision(
                ElementType::F32,
                bytemuck::cast_slice(&a_f32),
                b_slice,
                1,
                m_dim,
                k_dim,
                n_dim,
                [m_dim * k_dim, k_dim, 1],
                [k_dim * n_dim, n_dim, 1],
                PrecisionMode::HighestF32,
                Some(SimdIsaLevel::ScalarPortable),
            );
            let out_hit = batched_strided_gemm_bytes_with_precision(
                ElementType::F32,
                bytemuck::cast_slice(&a_f32),
                b_slice,
                1,
                m_dim,
                k_dim,
                n_dim,
                [m_dim * k_dim, k_dim, 1],
                [k_dim * n_dim, n_dim, 1],
                PrecisionMode::HighestF32,
                Some(SimdIsaLevel::ScalarPortable),
            );
            assert_eq!(out_miss, out_hit);
            assert!(global_packed_panel_cache().lock().stats().1 >= 1);
            let out_seq_miss = batched_strided_gemm_bytes_with_precision(
                ElementType::F32,
                bytemuck::cast_slice(&a_f32),
                b_slice,
                1,
                4,
                8,
                8,
                [32, 8, 1],
                [64, 8, 1],
                PrecisionMode::HighestF32,
                Some(SimdIsaLevel::ScalarPortable),
            );
            let out_seq_hit = batched_strided_gemm_bytes_with_precision(
                ElementType::F32,
                bytemuck::cast_slice(&a_f32),
                b_slice,
                1,
                4,
                8,
                8,
                [32, 8, 1],
                [64, 8, 1],
                PrecisionMode::HighestF32,
                Some(SimdIsaLevel::ScalarPortable),
            );
            assert_eq!(out_seq_miss, out_seq_hit);
        }

        // Exercise `SpmdWorkerSubteamScope` across all 4 sub-team slots (`0..4`) + single-device scope (`num_spmd_devices == 1`)
        for shard_id in 0..4 {
            let _scope = SpmdWorkerSubteamScope::enter(shard_id, 4);
            assert!(!std::ptr::eq(
                active_gemm_worker_pool(),
                global_gemm_worker_pool()
            ));
            let sub_out = batched_tiled_gemm_f32(&a_f32, &b_f32, 1, m_dim, k_dim, n_dim);
            assert_eq!(sub_out.len(), m_dim * n_dim);
        }
        let mut short_out = [0.0_f32; 1];
        batched_strided_gemm_bytes_into_f32(
            ElementType::F32,
            &[0_u8; 16],
            &[0_u8; 16],
            1,
            2,
            2,
            2,
            [4, 2, 1],
            [4, 2, 1],
            PrecisionMode::HighestF32,
            None,
            &mut short_out,
        );
        let empty_dot_attrs = InstructionAttrs {
            input_shapes: vec![
                Shape {
                    element_type: ElementType::F32,
                    dims: vec![0, 4],
                    dynamic_dims: vec![false, false],
                    layout: MemoryLayout::default_tpu_tiled(2),
                },
                Shape {
                    element_type: ElementType::F32,
                    dims: vec![4, 2],
                    dynamic_dims: vec![false, false],
                    layout: MemoryLayout::default_tpu_tiled(2),
                },
            ],
            dot_lhs_contracting_dims: vec![1],
            dot_rhs_contracting_dims: vec![0],
            ..InstructionAttrs::default()
        };
        assert_eq!(
            eval_dot_general_bytes_fast(
                ElementType::F32,
                ElementType::F32,
                &[],
                &[0_u8; 32],
                &empty_dot_attrs
            ),
            Some(Vec::new())
        );
        let _single_scope = SpmdWorkerSubteamScope::enter(0, 1);
        assert!(std::ptr::eq(
            active_gemm_worker_pool(),
            global_gemm_worker_pool()
        ));

        // Cover `batch == 1 && active_shards < 2` (`m = 2` two-row matrix above `GEMM_PARALLEL_THRESHOLD`)
        // and `max_strip_elems > MAX_CACHED_PACKED_STRIP_F32_LEN` (`k = 16_512, n = 512`)
        let vec_lhs = vec![1.0_f32; 2 * 2048];
        let mat_rhs = vec![0.5_f32; 2048 * 2048];
        let vm_out = batched_tiled_gemm_f32(&vec_lhs, &mat_rhs, 1, 2, 2048, 2048);
        assert_eq!(vm_out.len(), 2 * 2048);
        let vm_bytes_out = batched_strided_gemm_bytes_with_precision(
            ElementType::Pred,
            &vec![1_u8; 2 * 2048],
            &vec![1_u8; 2048 * 2048],
            1,
            2,
            2048,
            2048,
            [2 * 2048, 2048, 1],
            [2048 * 2048, 2048, 1],
            PrecisionMode::HighestF32,
            Some(SimdIsaLevel::ScalarPortable),
        );
        assert_eq!(vm_bytes_out.len(), 2 * 2048);

        let tall_k = 16_512_usize;
        let strip_n = 512_usize;
        let tall_lhs = vec![1_u8; 8 * tall_k];
        let tall_rhs = vec![1_u8; tall_k * strip_n];
        let tall_out = batched_strided_gemm_bytes_with_precision(
            ElementType::Pred,
            &tall_lhs,
            &tall_rhs,
            1,
            8,
            tall_k,
            strip_n,
            [8 * tall_k, tall_k, 1],
            [tall_k * strip_n, strip_n, 1],
            PrecisionMode::HighestF32,
            Some(SimdIsaLevel::ScalarPortable),
        );
        assert_eq!(tall_out.len(), 8 * strip_n);

        // Exercise `batched_bf16_pair_gemm_bytes_into_f32` (`bf16x2` interleaved `12x32` panels)
        // across `Bf16`, `F8E4M3Fn`, `F8E5M2`, strided/unaligned/short slices, `in_l2_window` vs
        // `K > 2048`, `PackedPanelCache` miss -> hit, and `ScalarPortable` vs `X86Avx512Fp16Fp8`!
        let mut empty_pair_out = [0.0_f32; 4];
        batched_bf16_pair_gemm_bytes_into_f32(
            ElementType::Bf16,
            &[],
            &[],
            1,
            2,
            0,
            2,
            [0, 0, 1],
            [0, 0, 1],
            SimdIsaLevel::ScalarPortable,
            &mut empty_pair_out,
        );
        for dt in [
            ElementType::Bf16,
            ElementType::F8E4M3Fn,
            ElementType::F8E5M2,
        ] {
            let bw = dt.byte_size();
            // 1. Strided small (`col_stride == 2`) + short raw slice fallback
            let m_s = 13_usize;
            let k_s = 17_usize;
            let n_s = 35_usize;
            let raw_a = vec![0x3C_u8; m_s * k_s * 2 * bw];
            let raw_b = vec![0x38_u8; k_s * n_s * 2 * bw];
            let mut out_sc = vec![0.0_f32; m_s * n_s];
            let mut out_av = vec![0.0_f32; m_s * n_s];
            batched_bf16_pair_gemm_bytes_into_f32(
                dt,
                &raw_a,
                &raw_b,
                1,
                m_s,
                k_s,
                n_s,
                [m_s * k_s * 2, k_s * 2, 2],
                [k_s * n_s * 2, n_s * 2, 2],
                SimdIsaLevel::ScalarPortable,
                &mut out_sc,
            );
            batched_bf16_pair_gemm_bytes_into_f32(
                dt,
                raw_a.get(..8).unwrap_or(&[]),
                raw_b.get(..8).unwrap_or(&[]),
                1,
                m_s,
                k_s,
                n_s,
                [m_s * k_s, k_s, 1],
                [k_s * n_s, n_s, 1],
                SimdIsaLevel::X86Avx512Fp16Fp8,
                &mut out_av,
            );

            // 2. Parallel + `SparseHbmStore` `PackedPanelCache` miss -> hit (`64 x 128 x 64`)
            let mp = 64_usize;
            let kp = 128_usize;
            let np = 64_usize;
            let a_contig = vec![0x3C_u8; mp * kp * bw];
            let b_contig = vec![0x38_u8; kp * np * bw];
            let mut hbm_bf = crate::hal::SparseHbmStore::new();
            hbm_bf.write_owned_bytes(0x3000_0000, b_contig.clone());
            if let Some(b_hbm) = hbm_bf.contiguous_slice(0x3000_0000, b_contig.len()) {
                let mut miss_out = vec![0.0_f32; mp * np];
                let mut hit_out = vec![0.0_f32; mp * np];
                batched_bf16_pair_gemm_bytes_into_f32(
                    dt,
                    &a_contig,
                    b_hbm,
                    1,
                    mp,
                    kp,
                    np,
                    [mp * kp, kp, 1],
                    [kp * np, np, 1],
                    SimdIsaLevel::ScalarPortable,
                    &mut miss_out,
                );
                batched_bf16_pair_gemm_bytes_into_f32(
                    dt,
                    &a_contig,
                    b_hbm,
                    1,
                    mp,
                    kp,
                    np,
                    [mp * kp, kp, 1],
                    [kp * np, np, 1],
                    SimdIsaLevel::ScalarPortable,
                    &mut hit_out,
                );
                assert_eq!(miss_out, hit_out);
                // Also non-parallel cached miss -> hit (`m = 1, k = 8, n = 8`)
                let mut sm_miss = [0.0_f32; 8];
                let mut sm_hit = [0.0_f32; 8];
                batched_bf16_pair_gemm_bytes_into_f32(
                    dt,
                    &a_contig,
                    b_hbm,
                    1,
                    1,
                    8,
                    8,
                    [8, 8, 1],
                    [64, 8, 1],
                    SimdIsaLevel::ScalarPortable,
                    &mut sm_miss,
                );
                batched_bf16_pair_gemm_bytes_into_f32(
                    dt,
                    &a_contig,
                    b_hbm,
                    1,
                    1,
                    8,
                    8,
                    [8, 8, 1],
                    [64, 8, 1],
                    SimdIsaLevel::ScalarPortable,
                    &mut sm_hit,
                );
                assert_eq!(sm_miss, sm_hit);
            }
        }
        // 3. `K > 8192` (`!single_panel_l2`, `k = 8320`, uncached parallel) for both `F32` and fused `Bf16Bytes`
        let k_deep = 8320_usize;
        let a_deep = vec![0x3C_u8; 24 * k_deep * 2];
        let b_deep = vec![0x3C_u8; k_deep * 32 * 2];
        let mut out_deep = vec![0.0_f32; 24 * 32];
        batched_bf16_pair_gemm_bytes_into_f32(
            ElementType::Bf16,
            &a_deep,
            &b_deep,
            1,
            24,
            k_deep,
            32,
            [24 * k_deep, k_deep, 1],
            [k_deep * 32, 32, 1],
            SimdIsaLevel::X86Avx512Fp16Fp8,
            &mut out_deep,
        );
        assert_eq!(out_deep.len(), 24 * 32);
        let mut out_deep_bf16 = vec![0_u8; 24 * 32 * 2];
        batched_bf16_pair_gemm_bytes_into_bf16_bytes(
            ElementType::Bf16,
            &a_deep,
            &b_deep,
            1,
            24,
            k_deep,
            32,
            [24 * k_deep, k_deep, 1],
            [k_deep * 32, 32, 1],
            SimdIsaLevel::ScalarPortable,
            &mut out_deep_bf16,
        );
        assert_eq!(out_deep_bf16.len(), 24 * 32 * 2);
        let mut out_shallow_bf16 = vec![0_u8; 24 * 32 * 2];
        batched_bf16_pair_gemm_bytes_into_bf16_bytes(
            ElementType::Bf16,
            &a_deep,
            &b_deep,
            1,
            24,
            256,
            32,
            [24 * 256, 256, 1],
            [256 * 32, 32, 1],
            SimdIsaLevel::detect_host(),
            &mut out_shallow_bf16,
        );
        assert!(out_shallow_bf16.iter().any(|&b| b != 0));
        batched_bf16_pair_gemm_bytes_into_bf16_bytes(
            ElementType::Bf16,
            &[],
            &[],
            0,
            4,
            4,
            4,
            [16, 4, 1],
            [16, 4, 1],
            SimdIsaLevel::ScalarPortable,
            &mut [],
        );
        let mut zero_k_bf16 = [0xFF_u8; 32];
        batched_bf16_pair_gemm_bytes_into_bf16_bytes(
            ElementType::Bf16,
            &[],
            &[],
            1,
            4,
            0,
            4,
            [0, 0, 1],
            [0, 4, 1],
            SimdIsaLevel::ScalarPortable,
            &mut zero_k_bf16,
        );
        assert!(zero_k_bf16.iter().all(|&b| b == 0));

        // 4. Exercise `batched_strided_gemm_bytes_into_f32` AVX-512 BF16 dispatch, `batch = 2` (`b_idx > 0`),
        // empty/short early returns, `panel_words == 0`, and strided/truncated `pack_panel_{a,b}_*` branches.
        let mut routed_out = [0.0_f32; 32];
        batched_strided_gemm_bytes_into_f32(
            ElementType::Bf16,
            &[0x3C_u8; 64],
            &[0x3C_u8; 64],
            2,
            4,
            4,
            4,
            [16, 4, 1],
            [16, 4, 1],
            PrecisionMode::DefaultBf16,
            Some(SimdIsaLevel::X86Avx512Bf16),
            &mut routed_out,
        );
        assert!(routed_out.iter().all(|&v| v > 0.0));
        let mut avx2_wide_out = [0.0_f32; 64];
        for (m_test, dst_test) in [
            (4_usize, &mut routed_out[..16]),
            (16_usize, &mut avx2_wide_out[..]),
        ] {
            batched_strided_gemm_bytes_into_f32(
                ElementType::Bf16,
                &[0x3C_u8; 128],
                &[0x3C_u8; 128],
                1,
                m_test,
                4,
                4,
                [64, 4, 1],
                [16, 4, 1],
                PrecisionMode::DefaultBf16,
                Some(SimdIsaLevel::X86Avx2Fma),
                dst_test,
            );
            assert!(dst_test.iter().all(|&v| v > 0.0));
        }
        batched_bf16_pair_gemm_bytes_into_f32(
            ElementType::Bf16,
            &[],
            &[],
            0,
            4,
            4,
            4,
            [16, 4, 1],
            [16, 4, 1],
            SimdIsaLevel::ScalarPortable,
            &mut [],
        );
        batched_bf16_pair_gemm_bytes_into_f32(
            ElementType::Bf16,
            &[],
            &[],
            1,
            4,
            0,
            4,
            [0, 0, 1],
            [0, 4, 1],
            SimdIsaLevel::ScalarPortable,
            &mut routed_out,
        );
        batched_bf16_pair_gemm_bytes_into_f32(
            ElementType::Bf16,
            &[],
            &[],
            1,
            8,
            4,
            8,
            [32, 4, 1],
            [32, 8, 1],
            SimdIsaLevel::ScalarPortable,
            &mut [0.0_f32; 4],
        );

        let mut pair_tmp = Vec::new();
        pack_panel_a_bf16_pairs(
            ElementType::Bf16,
            &[],
            0,
            1,
            1,
            0,
            0,
            SimdIsaLevel::ScalarPortable,
            &mut pair_tmp,
        );
        pack_panel_b_bf16_pairs(
            ElementType::Bf16,
            &[],
            0,
            1,
            1,
            0,
            0,
            SimdIsaLevel::ScalarPortable,
            &mut pair_tmp,
        );
        pack_panel_a_bf16_pairs(
            ElementType::F8E4M3Fn,
            &[0x38_u8; 2],
            0,
            4,
            1,
            2,
            4,
            SimdIsaLevel::ScalarPortable,
            &mut pair_tmp,
        );
        pack_panel_b_bf16_pairs(
            ElementType::F8E4M3Fn,
            &[0x38_u8; 2],
            0,
            4,
            1,
            2,
            4,
            SimdIsaLevel::ScalarPortable,
            &mut pair_tmp,
        );

        let mut f32_panel = Vec::new();
        for dt in [ElementType::F32, ElementType::Bf16, ElementType::F8E4M3Fn] {
            for col_stride in [1_usize, 2_usize] {
                for raw in [&[0x3C_u8; 128][..], &[0x3C_u8; 5][..], &[0x3C_u8; 1][..]] {
                    pack_panel_a_bytes(dt, raw, 0, 4, col_stride, 3, 3, 4, &mut f32_panel);
                    pack_panel_b_bytes_with_rounding(
                        dt,
                        raw,
                        0,
                        4,
                        col_stride,
                        3,
                        3,
                        4,
                        false,
                        &mut f32_panel,
                    );
                    pack_panel_b_bytes_with_rounding(
                        dt,
                        raw,
                        0,
                        4,
                        col_stride,
                        3,
                        3,
                        4,
                        true,
                        &mut f32_panel,
                    );
                }
            }
        }

        // Parallel `total_work >= effective_gemm_parallel_threshold()` with cached HBM slab RHS (miss + hit)
        let mut hbm_store = super::super::core_engine::SparseHbmStore::new();
        let big_b_addr = 0x3000_0000_u64;
        hbm_store.reserve_huge_slab(big_b_addr, 65_536);
        hbm_store.write_bytes(big_b_addr, &vec![0x3C_u8; 65_536]);
        let big_b_hbm = hbm_store
            .contiguous_slice(big_b_addr, 65_536)
            .unwrap_or(&[]);
        let big_a = vec![0x3C_u8; 64 * 128 * 2];
        let mut big_out = vec![0.0_f32; 64 * 256];
        for _ in 0..2 {
            batched_bf16_pair_gemm_bytes_into_f32(
                ElementType::Bf16,
                &big_a,
                big_b_hbm,
                1,
                64,
                128,
                256,
                [8192, 128, 1],
                [32768, 256, 1],
                SimdIsaLevel::ScalarPortable,
                &mut big_out,
            );
        }
        assert!(big_out.first().copied().unwrap_or(0.0) > 0.0);

        // Sequential `total_work < effective_gemm_parallel_threshold()` with contiguous `F8E4M3Fn` (`col_stride == 1`)
        let small_fp8_a = [0x38_u8; 16];
        let small_fp8_b = [0x38_u8; 16];
        let mut small_fp8_out = [0.0_f32; 16];
        batched_bf16_pair_gemm_bytes_into_f32(
            ElementType::F8E4M3Fn,
            &small_fp8_a,
            &small_fp8_b,
            1,
            4,
            4,
            4,
            [16, 4, 1],
            [16, 4, 1],
            SimdIsaLevel::X86Avx512Fp16Fp8,
            &mut small_fp8_out,
        );
        assert_eq!(small_fp8_out.first().copied(), Some(4.0));

        // Large single-row (`m = 1`, `total_work >= threshold` but `total_rows < 2`) sequential fallback
        let row1_a = vec![0x3C_u8; 1024 * 2];
        let row1_b = vec![0x3C_u8; 1024 * 1024 * 2];
        let mut row1_out = vec![0.0_f32; 1024];
        batched_bf16_pair_gemm_bytes_into_f32(
            ElementType::Bf16,
            &row1_a,
            &row1_b,
            1,
            1,
            1024,
            1024,
            [1024, 1024, 1],
            [1_048_576, 1024, 1],
            SimdIsaLevel::ScalarPortable,
            &mut row1_out,
        );
        assert!(row1_out.first().copied().unwrap_or(0.0) > 0.1);

        // `batched_strided_gemm_bytes_into_f32` with `batch = 2` and `active_shards == 1` (`total_rows == 4 <= mr`)
        // vs `active_shards >= 2` (`total_rows == 32 > mr`) when `total_work >= threshold`
        let f32_rhs_big = vec![0_u8; 512 * 256 * 4];
        let f32_lhs_4 = vec![0_u8; 4 * 512 * 4];
        let mut f32_out_4 = vec![0.0_f32; 4 * 256];
        batched_strided_gemm_bytes_into_f32(
            ElementType::F32,
            &f32_lhs_4,
            &f32_rhs_big,
            2,
            2,
            512,
            256,
            [2 * 512, 512, 1],
            [0, 256, 1],
            PrecisionMode::HighestF32,
            Some(SimdIsaLevel::ScalarPortable),
            &mut f32_out_4,
        );
        let f32_lhs_32 = vec![0_u8; 32 * 512 * 4];
        let mut f32_out_32 = vec![0.0_f32; 32 * 256];
        batched_strided_gemm_bytes_into_f32(
            ElementType::F32,
            &f32_lhs_32,
            &f32_rhs_big,
            2,
            16,
            512,
            256,
            [16 * 512, 512, 1],
            [0, 256, 1],
            PrecisionMode::HighestF32,
            Some(SimdIsaLevel::ScalarPortable),
            &mut f32_out_32,
        );
    }

    /// Exercises remaining GEMM edge branches: zero-worker pool `max_threads <= 1`, truncated F32
    /// `round_f32_to_bf16`, `kc_len > GEMM_KC` heap fallbacks, odd-`K` `Bf16` pair packing, short
    /// `Bf16Bytes` output slice, `X86Avx512Fp16Fp8` multi-batch and small-row routing,
    /// `active_shards == 1` above `2_097_152`, `m_panels_total >= min_parallel_panels`,
    /// single-2D-tile above parallel threshold, and `eval_dot_general_bytes_fast_with_isa` `Bf16` paths.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_remaining_gemm_edge_branches_and_isa_overrides() {
        // 0. `batch = 2, m = 2` (`total_rows == 4 <= mr`) with `total_work = 4_194_304 > 2_097_152` -> `active_shards == 1`
        let f32_rhs_1k = vec![0_u8; 1024 * 1024 * 4];
        let f32_lhs_4x1k = vec![0_u8; 4 * 1024 * 4];
        let mut f32_out_4x1k = vec![0.0_f32; 4 * 1024];
        batched_strided_gemm_bytes_into_f32(
            ElementType::F32,
            &f32_lhs_4x1k,
            &f32_rhs_1k,
            2,
            2,
            1024,
            1024,
            [2 * 1024, 1024, 1],
            [0, 1024, 1],
            PrecisionMode::HighestF32,
            Some(SimdIsaLevel::ScalarPortable),
            &mut f32_out_4x1k,
        );
        assert_eq!(f32_out_4x1k.len(), 4096);

        // 1. `execute_parallel_items` when `active_shards > 1` and `max_threads <= 1` (`workers` empty)
        let inline_only_pool = GemmWorkerPool {
            shared: Arc::new(GemmPoolShared {
                state: Mutex::new(GemmPoolSyncState {
                    generation: 0,
                    next_bg_shard: 1,
                    pending_bg_shards: 0,
                    shutdown: false,
                    descriptor: GemmWorkDescriptor::default(),
                }),
                work_cv: Condvar::new(),
                done_cv: Condvar::new(),
            }),
            workers: Vec::new(),
            dispatch_lock: Mutex::new(()),
        };
        let seen_cnt = std::sync::atomic::AtomicUsize::new(0);
        inline_only_pool.execute_parallel_items(8, 2, |_start, cnt| {
            seen_cnt.fetch_add(cnt, std::sync::atomic::Ordering::Relaxed);
        });
        assert_eq!(seen_cnt.load(std::sync::atomic::Ordering::Relaxed), 8);

        // 2. Truncated `F32` `pack_panel_a_bytes_with_rounding(..., round_f32_to_bf16 = true)` + `kc_len > GEMM_KC`
        let mut panel_buf = Vec::new();
        pack_panel_a_bytes_with_rounding(
            ElementType::F32,
            &[0x3C_u8; 5],
            0,
            4,
            1,
            3,
            3,
            4,
            true,
            &mut panel_buf,
        );
        assert_eq!(panel_buf.len(), 12);
        pack_panel_a_bytes(
            ElementType::Bf16,
            &vec![0x3C_u8; 260],
            0,
            130,
            1,
            1,
            130,
            4,
            &mut panel_buf,
        );
        assert_eq!(panel_buf.len(), 520);
        pack_panel_a_bytes(
            ElementType::F8E4M3Fn,
            &[0x38_u8; 130],
            0,
            130,
            1,
            1,
            130,
            4,
            &mut panel_buf,
        );
        assert_eq!(panel_buf.len(), 520);

        // 3. Odd `kc_len = 3` contiguous `Bf16` in `pack_panel_a_bf16_pairs` + short `Bf16Bytes` output guard
        let mut odd_pairs = Vec::new();
        pack_panel_a_bf16_pairs(
            ElementType::Bf16,
            &[0x3C_u8; 12],
            0,
            3,
            1,
            2,
            3,
            SimdIsaLevel::ScalarPortable,
            &mut odd_pairs,
        );
        assert_eq!(odd_pairs.len(), 24);
        let mut short_bf16_out = [0_u8; 2];
        batched_bf16_pair_gemm_bytes_into_bf16_bytes(
            ElementType::Bf16,
            &[0x3C_u8; 16],
            &[0x3C_u8; 16],
            1,
            2,
            2,
            2,
            [4, 2, 1],
            [4, 2, 1],
            SimdIsaLevel::ScalarPortable,
            &mut short_bf16_out,
        );
        assert_eq!(short_bf16_out, [0, 0]);

        // 4. `batched_strided_gemm_bytes_into_f32` with `X86Avx512Fp16Fp8`, `cacheable_single_batch && !parallel_exec`,
        //    `parallel_exec && total_rows == 1`, and `parallel_exec && batch == 1 && active_shards == 1`
        let mut avx512_small_out = [0.0_f32; 16];
        batched_strided_gemm_bytes_into_f32(
            ElementType::Bf16,
            &[0x3C_u8; 32],
            &[0x3C_u8; 32],
            1,
            4,
            4,
            4,
            [16, 4, 1],
            [16, 4, 1],
            PrecisionMode::DefaultBf16,
            Some(SimdIsaLevel::X86Avx512Fp16Fp8),
            &mut avx512_small_out,
        );
        assert!(avx512_small_out.iter().all(|&v| v > 0.0));

        let mut single_batch_cached_out = vec![0.0_f32; 2 * 128];
        batched_strided_gemm_bytes_into_f32(
            ElementType::Bf16,
            &vec![0x3C_u8; 2 * 128 * 2],
            &vec![0x3C_u8; 128 * 128 * 2],
            1,
            2,
            128,
            128,
            [256, 128, 1],
            [16384, 128, 1],
            PrecisionMode::DefaultBf16,
            Some(SimdIsaLevel::ScalarPortable),
            &mut single_batch_cached_out,
        );
        assert!(single_batch_cached_out.iter().all(|&v| v > 0.0));

        let mut row1_parallel_work_out = vec![0.0_f32; 256];
        batched_strided_gemm_bytes_into_f32(
            ElementType::Bf16,
            &vec![0x3C_u8; 256 * 2],
            &vec![0x3C_u8; 256 * 256 * 2],
            1,
            1,
            256,
            256,
            [256, 256, 1],
            [65536, 256, 1],
            PrecisionMode::DefaultBf16,
            Some(SimdIsaLevel::ScalarPortable),
            &mut row1_parallel_work_out,
        );
        assert!(row1_parallel_work_out.iter().all(|&v| v > 0.0));

        let mut one_shard_parallel_out = vec![0.0_f32; 4 * 64];
        batched_strided_gemm_bytes_into_f32(
            ElementType::Bf16,
            &vec![0x3C_u8; 4 * 256 * 2],
            &vec![0x3C_u8; 256 * 64 * 2],
            1,
            4,
            256,
            64,
            [1024, 256, 1],
            [16384, 64, 1],
            PrecisionMode::DefaultBf16,
            Some(SimdIsaLevel::ScalarPortable),
            &mut one_shard_parallel_out,
        );
        assert!(one_shard_parallel_out.iter().all(|&v| v > 0.0));

        let mut avx512_fp8_out = [0.0_f32; 96];
        batched_strided_gemm_bytes_into_f32(
            ElementType::Bf16,
            &[0x3C_u8; 192],
            &[0x3C_u8; 64],
            2,
            12,
            4,
            4,
            [48, 4, 1],
            [16, 4, 1],
            PrecisionMode::DefaultBf16,
            Some(SimdIsaLevel::X86Avx512Fp16Fp8),
            &mut avx512_fp8_out,
        );
        assert!(avx512_fp8_out.iter().all(|&v| v > 0.0));

        // 5. `m_panels_total >= min_parallel_panels` (`m = 1536`) and `total_work >= threshold && total_2d_tiles == 1` (`12x256x32`)
        let tall_lhs = vec![0x3C_u8; 1536 * 2 * 2];
        let tiny_rhs = [0x3C_u8; 2 * 2 * 2];
        let mut tall_out = vec![0.0_f32; 1536 * 2];
        batched_bf16_pair_gemm_bytes_into_f32(
            ElementType::Bf16,
            &tall_lhs,
            &tiny_rhs,
            1,
            1536,
            2,
            2,
            [3072, 2, 1],
            [4, 2, 1],
            SimdIsaLevel::ScalarPortable,
            &mut tall_out,
        );
        assert_eq!(tall_out.len(), 3072);

        let one_tile_lhs = vec![0x3C_u8; 12 * 256 * 2];
        let one_tile_rhs = vec![0x3C_u8; 256 * 32 * 2];
        let mut one_tile_out = vec![0.0_f32; 12 * 32];
        batched_bf16_pair_gemm_bytes_into_f32(
            ElementType::Bf16,
            &one_tile_lhs,
            &one_tile_rhs,
            1,
            12,
            256,
            32,
            [3072, 256, 1],
            [8192, 32, 1],
            SimdIsaLevel::ScalarPortable,
            &mut one_tile_out,
        );
        assert!(one_tile_out.first().copied().unwrap_or(0.0) > 0.0);

        // 6. `eval_dot_general_bytes_fast_with_isa`: `X86Avx512Fp16Fp8` fused BF16 output, `out_len == 0` BF16 fallthrough, and `out_len >= 131_072` parallel BF16 quantization
        let mk_bf16_sh = |r: i64, c: i64| Shape {
            element_type: ElementType::Bf16,
            dims: vec![r, c],
            dynamic_dims: vec![false, false],
            layout: MemoryLayout::default_tpu_tiled(2),
        };
        let small_bf16_attrs = InstructionAttrs {
            input_shapes: vec![mk_bf16_sh(2, 2), mk_bf16_sh(2, 2)],
            dot_lhs_contracting_dims: vec![1],
            dot_rhs_contracting_dims: vec![0],
            ..InstructionAttrs::default()
        };
        let fused_bf16 = eval_dot_general_bytes_fast_with_isa(
            ElementType::Bf16,
            ElementType::Bf16,
            &[0x3C_u8; 8],
            &[0x3C_u8; 8],
            &small_bf16_attrs,
            Some(SimdIsaLevel::X86Avx512Fp16Fp8),
        );
        assert_eq!(fused_bf16.as_ref().map(Vec::len), Some(8));

        let zero_m_bf16_attrs = InstructionAttrs {
            input_shapes: vec![mk_bf16_sh(0, 4), mk_bf16_sh(4, 2)],
            dot_lhs_contracting_dims: vec![1],
            dot_rhs_contracting_dims: vec![0],
            ..InstructionAttrs::default()
        };
        assert_eq!(
            eval_dot_general_bytes_fast(
                ElementType::Bf16,
                ElementType::Bf16,
                &[],
                &[0_u8; 16],
                &zero_m_bf16_attrs,
            ),
            Some(Vec::new())
        );

        let large_bf16_attrs = InstructionAttrs {
            input_shapes: vec![mk_bf16_sh(256, 1), mk_bf16_sh(1, 512)],
            dot_lhs_contracting_dims: vec![1],
            dot_rhs_contracting_dims: vec![0],
            ..InstructionAttrs::default()
        };
        let large_bf16 = eval_dot_general_bytes_fast_with_isa(
            ElementType::Bf16,
            ElementType::Bf16,
            &vec![0x3C_u8; 256 * 2],
            &vec![0x3C_u8; 512 * 2],
            &large_bf16_attrs,
            Some(SimdIsaLevel::ScalarPortable),
        );
        assert_eq!(large_bf16.as_ref().map(Vec::len), Some(131_072 * 2));

        // 7. `execute_fused_dual_backward_gemm_f32` across all 3 `DualGemmBackwardKind` variants + cache tokens + `eval.rs` dispatch
        let x_mat = [1.0_f32, 2.0, 3.0, 4.0]; // [M=2, K=2]
        let dy_mat = [0.5_f32, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]; // [M=2, N=4]
        let w_mat = [1.0_f32, 0.0, 1.0, 2.0, 0.5, 1.0, 0.0, 1.0]; // [K=2, N=4]
        let res0 = execute_fused_dual_backward_gemm_f32(
            crate::types::DualGemmBackwardKind::InputAndWeightGradSharedDy,
            &x_mat,
            &dy_mat,
            &w_mat,
            2,
            2,
            4,
            0x9001,
            0x9002,
        );
        assert!(res0.is_ok());
        let (dx0, dw0) = res0.unwrap_or_default();
        assert_eq!(dx0.len(), 4);
        assert_eq!(dw0.len(), 8);
        // Second call hits cached `x_cache_token` and `w_cache_token`
        let (dx1, dw1) = execute_fused_dual_backward_gemm_f32(
            crate::types::DualGemmBackwardKind::SwiGluGateUpDualGrad,
            &x_mat,
            &dy_mat,
            &w_mat,
            2,
            2,
            4,
            0x9001,
            0x9002,
        )
        .unwrap_or_default();
        assert_eq!(dx1, dx0);
        assert_eq!(dw1.len(), 4); // Paired 2->1 GQA/SwiGLU column reduction: K=2 * (N/2=2) = 4
        let (qkv_in_grad, qkv_weight_grad) = execute_fused_dual_backward_gemm_f32(
            crate::types::DualGemmBackwardKind::QkvTripleGradSharedNormX,
            &x_mat,
            &dy_mat,
            &[],
            2,
            2,
            4,
            0,
            0,
        )
        .unwrap_or_default();
        assert_eq!(qkv_in_grad, [] as [f32; 0]);
        assert_eq!(qkv_weight_grad, dw0);
        assert!(
            execute_fused_dual_backward_gemm_f32(
                crate::types::DualGemmBackwardKind::InputAndWeightGradSharedDy,
                &x_mat,
                &dy_mat,
                &[],
                2,
                2,
                4,
                0,
                0,
            )
            .is_err()
        );

        // Also test `SimulatedTpuHal::eval_bundle_with_attrs` `DotGeneralF32` `dual_gemm_backward` branches in `eval.rs`
        let mk_f32_sh = |r: i64, c: i64| Shape {
            element_type: ElementType::F32,
            dims: vec![r, c],
            dynamic_dims: vec![false, false],
            layout: MemoryLayout::default_tpu_tiled(2),
        };
        let x_bytes = pack_f32_to_bytes(ElementType::F32, &x_mat);
        let dy_bytes = pack_f32_to_bytes(ElementType::F32, &dy_mat);
        let w_bytes = pack_f32_to_bytes(ElementType::F32, &w_mat);
        let dual_act_bundle = crate::compiler::opcode::TpuInstructionBundle {
            pc_offset: 0,
            opcode: crate::compiler::opcode::TpuOpCode::DotGeneralF32,
            operand_slots: vec![0, 1, 2],
            output_slot: 3,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![mk_f32_sh(2, 4), mk_f32_sh(2, 4), mk_f32_sh(2, 2)],
                output_shape: Some(mk_f32_sh(2, 2)),
                dual_gemm_backward: Some(crate::compiler::opcode::DualGemmBackwardAttrs {
                    kind: crate::types::DualGemmBackwardKind::InputAndWeightGradSharedDy,
                    dw_output_slot: 4,
                    async_dw_all_reduce_overlap: true,
                }),
                ..InstructionAttrs::default()
            },
        };
        let eval_in_grad_bytes = crate::hal::SimulatedTpuHal::eval_bundle_with_attrs(
            &dual_act_bundle,
            ElementType::F32,
            &[&dy_bytes, &w_bytes, &x_bytes],
        );
        assert_eq!(eval_in_grad_bytes.len(), 16);
        let dual_qkv_bundle = crate::compiler::opcode::TpuInstructionBundle {
            attrs: InstructionAttrs {
                input_shapes: vec![mk_f32_sh(2, 2), mk_f32_sh(2, 4)],
                output_shape: Some(mk_f32_sh(2, 4)),
                dual_gemm_backward: Some(crate::compiler::opcode::DualGemmBackwardAttrs {
                    kind: crate::types::DualGemmBackwardKind::QkvTripleGradSharedNormX,
                    dw_output_slot: 4,
                    async_dw_all_reduce_overlap: false,
                }),
                ..InstructionAttrs::default()
            },
            ..dual_act_bundle
        };
        let eval_weight_grad_bytes = crate::hal::SimulatedTpuHal::eval_bundle_with_attrs(
            &dual_qkv_bundle,
            ElementType::F32,
            &[&x_bytes, &dy_bytes],
        );
        assert_eq!(eval_weight_grad_bytes.len(), 32);
    }

    /// Covers `build_host_simd_feature_mask` all-true/all-false combinations, large `> 256^3`
    /// `BF16` pair GEMM 2D tiling (`small_l2_contraction == false` across both wide-`N` and tall-`M`)
    /// and sub-threshold `num_pc >= 3`, and `eval_dot_general_bytes_fast_with_isa` `F16` output fallthrough.
    #[test]
    fn test_tiled_gemm_feature_mask_and_large_bf16_tiling() {
        assert!(build_host_simd_feature_mask([false; 5]).is_empty());
        assert_eq!(
            build_host_simd_feature_mask([true; 5]),
            HostSimdFeatureMask::all()
        );

        let tiny_3pc_lhs = vec![0x3C_u8; 384 * 2];
        let tiny_3pc_rhs = vec![0x3C_u8; 384 * 2];
        let mut tiny_3pc_out = vec![0.0_f32; 1];
        batched_bf16_pair_gemm_bytes_into_f32(
            ElementType::Bf16,
            &tiny_3pc_lhs,
            &tiny_3pc_rhs,
            1,
            1,
            384,
            1,
            [384, 384, 1],
            [384, 1, 1],
            SimdIsaLevel::ScalarPortable,
            &mut tiny_3pc_out,
        );
        assert!(tiny_3pc_out.first().copied().unwrap_or(0.0) > 0.0);

        let wide_lhs = vec![0_u8; 12 * 1024 * 2];
        let wide_rhs = vec![0_u8; 1024 * 1408 * 2];
        let mut wide_out = vec![0.0_f32; 12 * 1408];
        batched_bf16_pair_gemm_bytes_into_f32(
            ElementType::Bf16,
            &wide_lhs,
            &wide_rhs,
            1,
            12,
            1024,
            1408,
            [12 * 1024, 1024, 1],
            [1024 * 1408, 1408, 1],
            SimdIsaLevel::ScalarPortable,
            &mut wide_out,
        );
        assert_eq!(wide_out.first().copied().map(f32::to_bits), Some(0));

        let tall_lhs = vec![0_u8; 2400 * 256 * 2];
        let tall_rhs = vec![0_u8; 256 * 32 * 2];
        let mut tall_out = vec![0.0_f32; 2400 * 32];
        batched_bf16_pair_gemm_bytes_into_f32(
            ElementType::Bf16,
            &tall_lhs,
            &tall_rhs,
            1,
            2400,
            256,
            32,
            [2400 * 256, 256, 1],
            [256 * 32, 32, 1],
            SimdIsaLevel::ScalarPortable,
            &mut tall_out,
        );
        assert_eq!(tall_out.first().copied().map(f32::to_bits), Some(0));

        let mk_bf16_2x2 = Shape {
            element_type: ElementType::Bf16,
            dims: vec![2, 2],
            dynamic_dims: vec![false, false],
            layout: MemoryLayout::default_tpu_tiled(2),
        };
        let f16_out_attrs = InstructionAttrs {
            input_shapes: vec![mk_bf16_2x2.clone(), mk_bf16_2x2],
            dot_lhs_contracting_dims: vec![1],
            dot_rhs_contracting_dims: vec![0],
            ..InstructionAttrs::default()
        };
        let small_bf16_scalar = eval_dot_general_bytes_fast_with_isa(
            ElementType::Bf16,
            ElementType::Bf16,
            &[0x3C_u8; 8],
            &[0x3C_u8; 8],
            &f16_out_attrs,
            Some(SimdIsaLevel::ScalarPortable),
        );
        assert_eq!(small_bf16_scalar.as_ref().map(Vec::len), Some(8));
        let f16_out = eval_dot_general_bytes_fast_with_isa(
            ElementType::Bf16,
            ElementType::F16,
            &[0x3C_u8; 8],
            &[0x3C_u8; 8],
            &f16_out_attrs,
            Some(SimdIsaLevel::ScalarPortable),
        );
        assert_eq!(f16_out.as_ref().map(Vec::len), Some(8));
    }

    /// Covers `execute_fused_dual_backward_gemm_f32` zero-dimension, short-slice, cache-skip,
    /// parallel `>= GEMM_PARALLEL_THRESHOLD`, and odd-`N` (`n_out = 1` and `n_out = 3`) branches.
    #[test]
    fn test_execute_fused_dual_backward_gemm_edge_branches() {
        let v4 = [1.0_f32; 4];
        let v1 = [1.0_f32; 1];
        for (m_t, k_i, n_o, xs, dys) in [
            (0_usize, 2_usize, 2_usize, v4.as_slice(), v4.as_slice()),
            (2, 0, 2, v4.as_slice(), v4.as_slice()),
            (2, 2, 0, v4.as_slice(), v4.as_slice()),
            (2, 2, 2, v1.as_slice(), v4.as_slice()),
            (2, 2, 2, v4.as_slice(), v1.as_slice()),
        ] {
            assert!(
                execute_fused_dual_backward_gemm_f32(
                    crate::types::DualGemmBackwardKind::QkvTripleGradSharedNormX,
                    xs,
                    dys,
                    &[],
                    m_t,
                    k_i,
                    n_o,
                    0,
                    0,
                )
                .is_err()
            );
        }
        assert!(
            execute_fused_dual_backward_gemm_f32(
                crate::types::DualGemmBackwardKind::QkvTripleGradSharedNormX,
                &v4,
                &v4,
                &[],
                2,
                2,
                2,
                0,
                0x9999,
            )
            .is_ok()
        );
        assert!(
            execute_fused_dual_backward_gemm_f32(
                crate::types::DualGemmBackwardKind::SwiGluGateUpDualGrad,
                &[1.0_f32],
                &[1.0_f32; 3],
                &[1.0_f32; 3],
                1,
                1,
                3,
                0,
                0,
            )
            .is_ok()
        );
        let big_k = MAX_CACHED_PACKED_STRIP_F32_LEN + 1;
        let big_buf = vec![0.0_f32; big_k];
        let (act_grad_big, weight_grad_big) = execute_fused_dual_backward_gemm_f32(
            crate::types::DualGemmBackwardKind::SwiGluGateUpDualGrad,
            &big_buf,
            &[1.0_f32],
            &big_buf,
            1,
            big_k,
            1,
            0x9991,
            0x9992,
        )
        .unwrap_or_default();
        assert_eq!(act_grad_big.len(), big_k);
        assert_eq!(weight_grad_big.len(), big_k);
    }
}
