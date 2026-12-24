//! [`SimdIsaLevel`], host CPU feature probing, Apple `cblas` FFI loader, and [`PackedPanelCache`].

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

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
pub(super) fn probe_host_cpu_features() -> (&'static str, bool, bool, bool, bool, bool) {
    let has_neon = std::arch::is_aarch64_feature_detected!("neon");
    let has_bf16 = std::arch::is_aarch64_feature_detected!("bf16");
    ("aarch64", has_neon, false, has_bf16, false, false)
}

/// Probes host CPU SIMD feature flags `(arch, has_base_simd, has_avx512_fma, has_bf16_simd, has_fp16_fp8_simd, has_amx_bf16)`.
#[cfg(target_arch = "x86_64")]
pub(super) fn probe_host_cpu_features() -> (&'static str, bool, bool, bool, bool, bool) {
    let has_avx2 = std::arch::is_x86_feature_detected!("avx2");
    let has_fma = std::arch::is_x86_feature_detected!("fma");
    let (cpuid_f, cpuid_bw_vl, cpuid_bf16) =
        simd_microkernels::probe_x86_avx512_bf16_cpuid_and_xcr0();
    let has_avx512f = std::arch::is_x86_feature_detected!("avx512f") || cpuid_f;
    let has_avx512_bf16 = std::arch::is_x86_feature_detected!("avx512bf16") || cpuid_bf16;
    let has_avx512_bw_vl = (std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512vl"))
        || cpuid_bw_vl;
    let has_amx_bf16 = HostAmxTileLifecycle::process_amx_bf16_ready();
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
pub(super) const fn probe_host_cpu_features() -> (&'static str, bool, bool, bool, bool, bool) {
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
            Self::Aarch64Neon => (8, 12),
            Self::Aarch64NeonBf16 => BfmmlaRegisterQuadShape::Tile8x16ZeroSpill.tile_mr_nr(),
            Self::X86Avx2Fma => (6, 16),
            Self::X86Avx512Fma
            | Self::X86Avx512Bf16
            | Self::X86Avx512Fp16Fp8
            | Self::X86AmxBf16 => (12, 32),
        }
    }

    /// Returns the native `BF16` outer tile `(MR, NR)` geometry for this [`SimdIsaLevel`]
    /// (`32x32` on `X86AmxBf16`, `4x16` / `8x16` on `Aarch64NeonBf16`, and `12x32` otherwise).
    ///
    /// # Arguments
    ///
    /// * `rows_hint` - Active `M` row dimension (`1..=4` selects [`BfmmlaRegisterQuadShape::Tile4x16SkinnyM`]).
    #[must_use]
    pub const fn bf16_outer_tile_mr_nr(self, rows_hint: usize) -> (usize, usize) {
        match self {
            Self::X86AmxBf16 => {
                let (mr, nr, _) = AmxOuterTileGeometry::Tile32x32x32FullQuad.tile_dims_m_n_k();
                (mr, nr)
            }
            Self::Aarch64NeonBf16 => {
                if rows_hint > 0 && rows_hint <= 4 {
                    BfmmlaRegisterQuadShape::Tile4x16SkinnyM.tile_mr_nr()
                } else {
                    BfmmlaRegisterQuadShape::Tile8x16ZeroSpill.tile_mr_nr()
                }
            }
            _ => (12, 32),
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

    /// Resolves `--xla_tpu_host_isa` against `amx_port`, degrading cleanly to [`Self::X86Avx512Bf16`] on automatic detection when `XTILEDATA` permission is denied,
    ///
    /// and returning [`LibTpuError::AmxTileConfigurationError`] when `x86_amx_bf16` is explicitly forced.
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
    pub fn resolve_configured_host_isa<P: AmxTileLifecyclePort>(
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

    /// Parses an optional raw `LIBTPU_INIT_ARGS` string for `--xla_tpu_host_isa=<level>`.
    ///
    /// # Arguments
    ///
    /// * `raw_args` - Optional whitespace-separated flag string.
    #[must_use]
    pub(super) fn parse_host_isa_from_init_args(raw_args: Option<&str>) -> Option<Self> {
        let args = raw_args?;
        if !args.contains("xla_tpu_host_isa") {
            return None;
        }
        for tok in args.split_whitespace().rev() {
            if let Some(val) = tok
                .trim_start_matches('-')
                .strip_prefix("xla_tpu_host_isa=")
            {
                return Self::parse_flag_name(val);
            }
        }
        None
    }

    /// Returns any explicit `--xla_tpu_host_isa=<level>` override configured via `LIBTPU_INIT_ARGS`
    /// or [`libtpu_hal::config::global_init_config`] (`None` when unset or `"auto"`).
    #[must_use]
    pub fn explicit_configured_override() -> Option<Self> {
        Self::parse_host_isa_from_init_args(std::env::var("LIBTPU_INIT_ARGS").ok().as_deref())
            .or_else(|| {
                libtpu_hal::config::global_init_config()
                    .extra_flags
                    .get("xla_tpu_host_isa")
                    .map(String::as_str)
                    .and_then(Self::parse_flag_name)
            })
    }

    /// Detects the highest physical [`SimdIsaLevel`] supported by the current host CPU silicon.
    #[must_use]
    pub fn detect_physical_host() -> Self {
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

    /// Detects the active [`SimdIsaLevel`] for host execution, honoring any explicit
    /// `--xla_tpu_host_isa=<level>` flag before falling back to [`Self::detect_physical_host`].
    #[must_use]
    pub fn detect_host() -> Self {
        Self::explicit_configured_override().unwrap_or_else(Self::detect_physical_host)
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
pub(super) fn build_host_simd_feature_mask(flags: [bool; 5]) -> HostSimdFeatureMask {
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
    pub(super) static L2_PACK_B_SCRATCH: std::cell::Cell<Vec<u32>> = const { std::cell::Cell::new(Vec::new()) };

    /// Reusable per-worker `(pack_a_all, pack_a_tmp)` `f32` scratch buffers eliminating per-shard heap allocation and zero-initialization in
    ///
    /// [`compute_byte_rows_against_shared_packed_b_f32`].
    pub(super) static SHARED_B_PACK_A_SCRATCH: std::cell::Cell<(Vec<f32>, Vec<f32>)> =
        const { std::cell::Cell::new((Vec::new(), Vec::new())) };
}

/// CBLAS row-major layout constant (`CblasRowMajor = 101`).
#[cfg(any(test, all(target_os = "macos", target_arch = "aarch64")))]
pub(super) const CBLAS_ROW_MAJOR_LAYOUT: i32 = 101;

/// CBLAS non-transposed matrix flag (`CblasNoTrans = 111`).
#[cfg(any(test, all(target_os = "macos", target_arch = "aarch64")))]
pub(super) const CBLAS_NO_TRANS_OP: i32 = 111;

/// CBLAS transposed matrix flag (`CblasTrans = 112`).
#[cfg(any(test, all(target_os = "macos", target_arch = "aarch64")))]
pub(super) const CBLAS_TRANS_OP: i32 = 112;

/// Minimum matrix edge (`256`) routed to Apple Silicon's hardware AMX coprocessor (`Accelerate`).
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub(super) const APPLE_AMX_MIN_DIM: usize = 256;

/// Resolves `(cblas_trans, leading_dim)` for a logical `rows x cols` matrix stored with `(row_stride, col_stride)` element strides under `CblasRowMajor` (`101`),
///
/// returning `None` when the strides are non-contiguous along both axes or exceed `i32::MAX`.
///
/// # Arguments
///
/// * `rows` - Logical row extent (`>= 1`).
/// * `cols` - Logical column extent (`>= 1`).
/// * `row_stride` - Element stride between adjacent rows.
/// * `col_stride` - Element stride between adjacent columns.
#[cfg(any(test, all(target_os = "macos", target_arch = "aarch64")))]
#[must_use]
pub(super) fn resolve_cblas_matrix_layout(
    rows: usize,
    cols: usize,
    row_stride: usize,
    col_stride: usize,
) -> Option<(i32, i32)> {
    let _ = (CBLAS_ROW_MAJOR_LAYOUT, rows, cols);
    if col_stride == 1 && row_stride >= cols {
        let ld = i32::try_from(row_stride).ok()?;
        Some((CBLAS_NO_TRANS_OP, ld))
    } else if row_stride == 1 && col_stride >= rows {
        let ld = i32::try_from(col_stride).ok()?;
        Some((CBLAS_TRANS_OP, ld))
    } else {
        None
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
/// `BNNSDataLayout2DFirstMajor` (`0x28001`) row-major 2D matrix layout tag in `Accelerate.framework`.
pub(super) const BNNS_LAYOUT_2D_FIRST_MAJOR: u32 = 0x0002_8001;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
/// `BNNSDataTypeFloat32` (`0x10020`) IEEE-754 single-precision tensor element tag in `Accelerate.framework`.
pub(super) const BNNS_DATA_TYPE_FLOAT32: u32 = 0x0001_0020;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
/// `BNNSDataTypeBFloat16` (`0x18010`) native `bfloat16` tensor element tag in `Accelerate.framework`.
pub(super) const BNNS_DATA_TYPE_BFLOAT16: u32 = 0x0001_8010;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
/// ABI-compatible `BNNSNDArrayDescriptor` (`Accelerate.framework` `bnns_structures.h`) for native
/// Apple Silicon AMX `BF16` matrix multiplication via `BNNSMatMul`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct BnnsNdArrayDescriptor {
    /// BNNS array behavior flags (`0` for standard dense tensors).
    pub(super) flags: u32,
    /// BNNS dimensionality and axis ordering tag (`BNNS_LAYOUT_2D_FIRST_MAJOR`).
    pub(super) layout: u32,
    /// Logical extent of each tensor dimension (`size[0] = rows`, `size[1] = cols`).
    pub(super) size: [usize; 8],
    /// Element stride of each tensor dimension (`stride[0] = 1`, `stride[1] = row_stride`).
    pub(super) stride: [usize; 8],
    /// Raw pointer to tensor element storage (`*mut u8` cast to `*mut core::ffi::c_void`).
    pub(super) data: *mut core::ffi::c_void,
    /// Element data type (`BNNS_DATA_TYPE_BFLOAT16` or `BNNS_DATA_TYPE_FLOAT32`).
    pub(super) data_type: u32,
    /// Optional lookup-table pointer for indexed dtypes (unused, null).
    pub(super) table_data: *mut core::ffi::c_void,
    /// Optional lookup-table element type (unused, `0`).
    pub(super) table_data_type: u32,
    /// Multiplicative quantization scale (`1.0`).
    pub(super) data_scale: f32,
    /// Additive quantization bias (`0.0`).
    pub(super) data_bias: f32,
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
/// ABI-compatible `BNNSFilterParameters` (`Accelerate.framework` `bnns_structures.h`) bounding
/// internal `libBNNS` worker threads (`n_threads`) per virtual SPMD shard.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct BnnsFilterParameters {
    /// BNNS runtime execution flags (`0` for default hardware AMX dispatch).
    pub(super) flags: u32,
    /// Maximum worker threads `libBNNS` may use for this call (`0` = system default).
    pub(super) n_threads: usize,
    /// Optional custom workspace allocator hook (`null` for caller-managed workspace).
    pub(super) alloc_memory: *const core::ffi::c_void,
    /// Optional custom workspace deallocator hook (`null` for caller-managed workspace).
    pub(super) free_memory: *const core::ffi::c_void,
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
std::thread_local! {
    /// Reusable per-thread `(lhs_f32, rhs_f32, out_f32)` scratch buffers for Apple Silicon AMX contractions.
    pub(super) static APPLE_AMX_F32_SCRATCH: std::cell::Cell<(Vec<f32>, Vec<f32>, Vec<f32>)> =
        const { std::cell::Cell::new((Vec::new(), Vec::new(), Vec::new())) };
    /// Reusable per-thread scratch workspace for native `BF16` `BNNSMatMul` AMX contractions.
    pub(super) static APPLE_AMX_BNNS_WORKSPACE: std::cell::Cell<Vec<u8>> =
        const { std::cell::Cell::new(Vec::new()) };
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    /// Returns the scratch workspace byte size required by `BNNSMatMul` (`< 0` if invalid).
    ///
    /// # Arguments
    ///
    /// * `trans_a` - Whether to transpose the final two axes of `input_a`.
    /// * `trans_b` - Whether to transpose the final two axes of `input_b`.
    /// * `alpha` - Scalar product multiplier (`1.0`).
    /// * `input_a` - Descriptor for left-hand `BF16` matrix `A`.
    /// * `input_b` - Descriptor for right-hand `BF16` matrix `B`.
    /// * `output` - Descriptor for output `BF16` or `F32` matrix `C`.
    /// * `filter_params` - Optional runtime thread/filter parameters (`null` for default).
    pub(super) fn BNNSMatMulWorkspaceSize(
        trans_a: bool,
        trans_b: bool,
        alpha: f32,
        input_a: *const BnnsNdArrayDescriptor,
        input_b: *const BnnsNdArrayDescriptor,
        output: *const BnnsNdArrayDescriptor,
        filter_params: *const core::ffi::c_void,
    ) -> isize;

    /// Executes native `BF16` matrix multiplication `C = alpha * op(A) * op(B)` directly on
    /// Apple Silicon's hardware AMX coprocessor (`0` on success).
    ///
    /// # Arguments
    ///
    /// * `trans_a` - Whether to transpose the final two axes of `input_a`.
    /// * `trans_b` - Whether to transpose the final two axes of `input_b`.
    /// * `alpha` - Scalar product multiplier (`1.0`).
    /// * `input_a` - Descriptor for left-hand `BF16` matrix `A`.
    /// * `input_b` - Descriptor for right-hand `BF16` matrix `B`.
    /// * `output` - Descriptor for output `BF16` or `F32` matrix `C`.
    /// * `workspace` - Caller-owned scratch buffer of at least `BNNSMatMulWorkspaceSize` bytes.
    /// * `filter_params` - Optional runtime thread/filter parameters (`null` for default).
    pub(super) fn BNNSMatMul(
        trans_a: bool,
        trans_b: bool,
        alpha: f32,
        input_a: *const BnnsNdArrayDescriptor,
        input_b: *const BnnsNdArrayDescriptor,
        output: *const BnnsNdArrayDescriptor,
        workspace: *mut core::ffi::c_void,
        filter_params: *const core::ffi::c_void,
    ) -> i32;
    /// macOS `Accelerate.framework` single-precision GEMM backed by Apple Silicon's AMX coprocessor.
    ///
    /// # Arguments
    ///
    /// * `order` - Matrix storage layout (`101` = `CblasRowMajor`).
    /// * `trans_a` - Left-hand transpose selector (`111` = `CblasNoTrans`, `112` = `CblasTrans`).
    /// * `trans_b` - Right-hand transpose selector (`111` = `CblasNoTrans`, `112` = `CblasTrans`).
    /// * `m` - Output row count (`M`).
    /// * `n` - Output column count (`N`).
    /// * `k` - Shared inner contraction dimension (`K`).
    /// * `alpha` - Multiplicative product scale factor.
    /// * `a` - Pointer to left-hand single-precision matrix elements.
    /// * `lda` - Leading dimension stride of `a`.
    /// * `b` - Pointer to right-hand single-precision matrix elements.
    /// * `ldb` - Leading dimension stride of `b`.
    /// * `beta` - Multiplicative accumulator scale factor (`0.0` or `1.0`).
    /// * `c` - Mutable pointer to output single-precision matrix elements.
    /// * `ldc` - Leading dimension stride of `c`.
    pub(super) fn cblas_sgemm(
        order: i32,
        trans_a: i32,
        trans_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );

    /// Promotes the calling Darwin pthread into `QOS_CLASS_USER_INTERACTIVE` (`0x21`) P-core scheduling.
    ///
    /// # Arguments
    ///
    /// * `qos_class` - Darwin `qos_class_t` identifier (`0x21` = `QOS_CLASS_USER_INTERACTIVE`).
    /// * `relative_priority` - Relative priority offset within `qos_class` (`0`).
    pub(super) fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;

    /// Queries a Darwin kernel `sysctl` parameter by NUL-terminated name (`0` on success).
    ///
    /// # Arguments
    ///
    /// * `name` - NUL-terminated `sysctl` MIB string (`b"hw.perflevel0.physicalcpu\0"`).
    /// * `oldp` - Output buffer receiving the queried value.
    /// * `oldlenp` - In/out byte capacity of `oldp`.
    /// * `newp` - Replacement value pointer (`null` for read-only queries).
    /// * `newlen` - Byte length of `newp` (`0` for read-only queries).
    pub(super) fn sysctlbyname(
        name: *const core::ffi::c_char,
        oldp: *mut core::ffi::c_void,
        oldlenp: *mut usize,
        newp: *const core::ffi::c_void,
        newlen: usize,
    ) -> i32;

    /// Returns the Darwin Grand Central Dispatch global concurrent queue for `identifier`
    /// (`0x21` = `QOS_CLASS_USER_INTERACTIVE`, pinned to Apple Silicon `perflevel0` P-cores).
    ///
    /// # Arguments
    ///
    /// * `identifier` - GCD `QoS` class or priority (`0x21` = `QOS_CLASS_USER_INTERACTIVE`).
    /// * `flags` - Reserved queue flags (`0`).
    pub(super) fn dispatch_get_global_queue(
        identifier: isize,
        flags: usize,
    ) -> *mut core::ffi::c_void;

    /// Synchronously executes `work(context, iteration)` for `0..iterations` across `queue`.
    ///
    /// # Arguments
    ///
    /// * `iterations` - Number of parallel shard invocations.
    /// * `queue` - Target GCD queue handle returned by [`dispatch_get_global_queue`].
    /// * `context` - Opaque caller stack context pointer forwarded to `work`.
    /// * `work` - C callback `fn(context, shard_index)`.
    pub(super) fn dispatch_apply_f(
        iterations: usize,
        queue: *mut core::ffi::c_void,
        context: *mut core::ffi::c_void,
        work: extern "C" fn(*mut core::ffi::c_void, usize),
    );
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
/// Queries a 32-bit integer Darwin `sysctl` core count by `mib_name`, returning `fallback` on error.
///
/// # Arguments
///
/// * `mib_name` - NUL-terminated Darwin `sysctl` MIB key.
/// * `fallback` - Positive fallback core count returned when `sysctlbyname` fails.
#[must_use]
pub(super) fn query_darwin_sysctl_core_count(mib_name: &core::ffi::CStr, fallback: usize) -> usize {
    let mut count: i32 = 0;
    let mut size = size_of::<i32>();
    // SAFETY: `mib_name` is NUL-terminated and `count` / `size` point to valid stack locals.
    let rc = unsafe {
        sysctlbyname(
            mib_name.as_ptr(),
            (&raw mut count).cast(),
            &raw mut size,
            std::ptr::null(),
            0,
        )
    };
    if rc == 0 {
        usize::try_from(count.max(1)).unwrap_or(fallback)
    } else {
        fallback
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
/// Returns the Apple Silicon performance-core (`P-core`, `hw.perflevel0.physicalcpu`) count so
/// host worker pools and `BNNSMatMul` avoid waking slow efficiency (`E-core`) clusters.
#[must_use]
pub(super) fn apple_performance_core_count() -> usize {
    static P_CORES: OnceLock<usize> = OnceLock::new();
    *P_CORES.get_or_init(|| {
        let fallback = std::thread::available_parallelism().map_or(4, std::num::NonZeroUsize::get);
        query_darwin_sysctl_core_count(c"hw.perflevel0.physicalcpu", fallback)
    })
}

/// GotoBLAS/BLIS L2 row-panel blocking factor (`MC = 128`).
pub const GEMM_MC: usize = 128;

/// GotoBLAS/BLIS L1 inner-dimension panel blocking factor (`KC = 128`,
///
/// matching Cloud TPU `128x128` systolic `MXU` cascade reduction depth [`crate::types::AccumulationTreeOrder::SystolicTile128`]).
pub const GEMM_KC: usize = 128;

/// GotoBLAS/BLIS L3 column-panel blocking factor (`NC = 256`, rounded to a multiple of `NR`).
pub const GEMM_NC: usize = 256;

/// Shared L3 `B`-matrix column strip width (`512` columns -> `<= 16 MiB` even at `K = 16384`).
pub const GEMM_SHARED_B_NC_STRIP: usize = 512;

/// Minimum multiply-accumulate work (`B * M * N * K >= 65_536`) before partitioning work across
/// [`GemmWorkerPool`] worker threads.
pub const GEMM_PARALLEL_THRESHOLD: usize = 65_536;

/// Minimum per-shard multiply-accumulate work (`B * M * N * K >= 2_097_152`) before spawning nested sub-team worker barriers inside an already-parallel
///
/// [`SpmdWorkerSubteamScope`].
pub const SPMD_SUBTEAM_GEMM_PARALLEL_THRESHOLD: usize = 2_097_152;

/// Maximum packed `f32` element length (`8,388,608` = `32 MiB`) eligible for [`PackedPanelCache`] retention.
pub(super) const MAX_CACHED_PACKED_STRIP_F32_LEN: usize = 8_388_608;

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
    /// Computes `(MC, KC, NC)` blocking dimensions tuned to `isa`, `l2_cache_bytes`, and `l3_cache_bytes` (`AMD EPYC` Zen 2/3 `512 KiB` L2, Zen 4/5 `1 MiB` L2 `AVX-512`,
    ///
    /// and Apple M-series `arm64`).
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

    /// Returns `(MC, KC, NC)` blocking parameters and L3 `B`-strip replication count tuned for
    /// dual-socket Cascade Lake (`v4-8`) and Ice Lake (`v5litepod-4`) `X86Avx512Fma` hosts.
    ///
    /// # Arguments
    ///
    /// * `numa_sockets` - Detected host NUMA socket count (`1..=4`).
    #[must_use]
    pub const fn for_avx512_cascade_icelake_numa(numa_sockets: usize) -> (Self, usize) {
        let replicas = if numa_sockets >= 2 { 2 } else { 1 };
        let params = Self::for_isa_and_caches(SimdIsaLevel::X86Avx512Fma, 1_048_576, 33_554_432);
        (params, replicas)
    }
}

/// `64`-byte cache-line-aligned stack L1 micro-panel buffer (`AlignedL1PackScratch`) eliminating heap allocation and zero-init overhead for `M * N * K <= 256^3` `BF16`
///
/// contractions.
#[repr(C, align(64))]
pub(super) struct AlignedL1PackScratch<const N: usize> {
    /// Inline `64`-byte-aligned `u32` panel words.
    pub(super) words: [u32; N],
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
    /// Folded `Convert` cast provenance applied while packing this panel.
    pub cast_fold_kind: crate::types::DotOperandCastFoldKind,
    /// Whether `F32 -> BF16` RNE input rounding was applied during packing.
    pub round_f32_to_bf16: bool,
    /// Raw [`SimdIsaLevel`] discriminant (`0..=7` plus mode tag bits).
    pub isa_raw: u8,
}

/// Strongly-typed per-operand element types and folded cast provenance for `bf16x2` / `BFMMLA` / `AMX` GEMMs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bf16PairGemmTypes {
    /// Left-hand operand [`ElementType`] (`Bf16`, `F8E4M3Fn`, `F8E5M2`, or cast-folded `F32`).
    pub lhs_elem_type: ElementType,
    /// Right-hand operand [`ElementType`] (`Bf16`, `F8E4M3Fn`, `F8E5M2`, or cast-folded `F32`).
    pub rhs_elem_type: ElementType,
    /// Folded `Convert` provenance on the left-hand operand.
    pub lhs_cast_fold: crate::types::DotOperandCastFoldKind,
    /// Folded `Convert` provenance on the right-hand operand (included in [`PackedPanelCacheKey`]).
    pub rhs_cast_fold: crate::types::DotOperandCastFoldKind,
}

impl Bf16PairGemmTypes {
    /// Constructs a homogeneous [`Bf16PairGemmTypes`] with [`crate::types::DotOperandCastFoldKind::NoCastFold`].
    ///
    /// # Arguments
    ///
    /// * `elem_type` - Common LHS/RHS [`ElementType`].
    #[must_use]
    pub const fn homogeneous(elem_type: ElementType) -> Self {
        Self {
            lhs_elem_type: elem_type,
            rhs_elem_type: elem_type,
            lhs_cast_fold: crate::types::DotOperandCastFoldKind::NoCastFold,
            rhs_cast_fold: crate::types::DotOperandCastFoldKind::NoCastFold,
        }
    }

    /// Returns `true` when both `(lhs_elem_type, lhs_cast_fold)` and `(rhs_elem_type, rhs_cast_fold)`
    /// can stream directly through `bf16x2` / `BFMMLA` / `AMX-BF16` pair panels.
    ///
    /// # Arguments
    ///
    /// * `precision_mode` - Active XLA-TPU [`PrecisionMode`].
    #[must_use]
    pub const fn supports_fused_bf16_pair_gemm(self, precision_mode: PrecisionMode) -> bool {
        let lhs_ok = matches!(
            self.lhs_elem_type,
            ElementType::Bf16 | ElementType::F8E4M3Fn | ElementType::F8E5M2
        ) || (matches!(self.lhs_elem_type, ElementType::F32)
            && (matches!(
                self.lhs_cast_fold,
                crate::types::DotOperandCastFoldKind::F32MasterWeightToBf16Pair
            ) || matches!(precision_mode, PrecisionMode::DefaultBf16)));
        let rhs_ok = matches!(
            self.rhs_elem_type,
            ElementType::Bf16 | ElementType::F8E4M3Fn | ElementType::F8E5M2
        ) || (matches!(self.rhs_elem_type, ElementType::F32)
            && (matches!(
                self.rhs_cast_fold,
                crate::types::DotOperandCastFoldKind::F32MasterWeightToBf16Pair
            ) || matches!(precision_mode, PrecisionMode::DefaultBf16)));
        lhs_ok && rhs_ok
    }
}

/// Thread-safe bounded LRU cache of pre-packed stationary RHS (`B`) micro-panel strips (`PackedPanelCache`).
#[derive(Debug)]
pub struct PackedPanelCache {
    /// Maximum number of cached packed strips (`>= 1`).
    pub(super) capacity: usize,
    /// Ordered `(key, packed_strip)` entries (most-recently-used at the back).
    pub(super) entries: Vec<(PackedPanelCacheKey, Arc<Vec<f32>>)>,
    /// Cumulative cache hit count.
    pub(super) hits: u64,
    /// Cumulative cache miss count.
    pub(super) misses: u64,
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
            PACKED_PANEL_MUTATION_EPOCH.fetch_add(1, Ordering::Release);
        } else if self.entries.len() >= self.capacity {
            self.entries.remove(0);
            PACKED_PANEL_MUTATION_EPOCH.fetch_add(1, Ordering::Release);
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
        PACKED_PANEL_MUTATION_EPOCH.fetch_add(1, Ordering::Release);
    }
}

/// Monotonic mutation epoch incremented whenever [`PackedPanelCache`] evicts, replaces, or clears strips.
pub(super) static PACKED_PANEL_MUTATION_EPOCH: AtomicU64 = AtomicU64::new(1);

/// Signature tuple `(rhs_addr, rhs_len, k, n, jc_offset, nc_len, rrs, rcs, combined_epoch, elem_raw, cast_fold, isa_raw)` uniquely identifying a thread-local L1 packed RHS strip
///
/// without locking global registries.
pub(super) type TlsPackedPanelSig = (
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    u64,
    i32,
    crate::types::DotOperandCastFoldKind,
    u8,
);

/// Direct-mapped thread-local L1 packed-panel cache slot.
pub(super) type TlsPackedPanelSlot =
    Option<(TlsPackedPanelSig, PackedPanelCacheKey, Arc<Vec<f32>>)>;

std::thread_local! {
    /// Sixteen-slot direct-mapped thread-local L1 cache for stationary packed RHS panels,
    ///
    /// eliminating cross-shard `RwLock` and `Mutex` contention across warm multi-device SPMD GEMM launches.
    pub(super) static TLS_PACKED_PANEL_L1: std::cell::RefCell<[TlsPackedPanelSlot; 16]> =
        const { std::cell::RefCell::new([const { None }; 16]) };
}

/// Resolves `(cache_key, cached_strip)` for `rhs_bytes`,
///
/// checking the zero-lock thread-local L1 cache first and falling back to [`super::core_engine::lookup_immutable_hbm_slab_token`] + [`global_packed_panel_cache`].
///
/// # Arguments
///
/// * `rhs_bytes` - Candidate stationary RHS byte slice.
/// * `k` - Contraction depth `K`.
/// * `n` - Output column width `N`.
/// * `jc_offset` - Column strip start offset `jc`.
/// * `nc_len` - Column strip width.
/// * `rrs` - RHS row stride in elements.
/// * `rcs` - RHS column stride in elements.
/// * `in_elem_type_raw` - Raw [`ElementType`] discriminant.
/// * `cast_fold_kind` - Folded `Convert` cast provenance for RHS packing.
/// * `isa_raw` - Mode-tagged [`SimdIsaLevel`] discriminant.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn lookup_cached_packed_panel_fast(
    rhs_bytes: &[u8],
    k: usize,
    n: usize,
    jc_offset: usize,
    nc_len: usize,
    rrs: usize,
    rcs: usize,
    in_elem_type_raw: i32,
    cast_fold_kind: crate::types::DotOperandCastFoldKind,
    isa_raw: u8,
) -> (Option<PackedPanelCacheKey>, Option<Arc<Vec<f32>>>) {
    let rhs_addr = rhs_bytes.as_ptr() as usize;
    let combined_epoch = core_engine::current_immutable_slab_epoch().wrapping_shl(32)
        ^ PACKED_PANEL_MUTATION_EPOCH.load(Ordering::Acquire);
    let sig: TlsPackedPanelSig = (
        rhs_addr,
        rhs_bytes.len(),
        k,
        n,
        jc_offset,
        nc_len,
        rrs,
        rcs,
        combined_epoch,
        in_elem_type_raw,
        cast_fold_kind,
        isa_raw,
    );
    let slot_idx =
        ((rhs_addr >> 6) ^ jc_offset ^ usize::from(isa_raw) ^ usize::from(cast_fold_kind as u8))
            & 15;
    if let Some((ck, arc)) = TLS_PACKED_PANEL_L1.with(|cell| {
        cell.borrow()
            .get(slot_idx)
            .and_then(Option::as_ref)
            .filter(|(s, _, _)| *s == sig)
            .map(|(_, ck, arc)| (*ck, Arc::clone(arc)))
    }) {
        return (Some(ck), Some(arc));
    }
    let Some(tok) = lookup_immutable_hbm_slab_token(rhs_bytes) else {
        return (None, None);
    };
    let ck = PackedPanelCacheKey {
        immutable_token: tok,
        k,
        n,
        jc_offset,
        nc_len,
        rhs_row_stride: rrs,
        rhs_col_stride: rcs,
        in_elem_type_raw,
        cast_fold_kind,
        round_f32_to_bf16: false,
        isa_raw,
    };
    let hit = global_packed_panel_cache().lock().get(&ck);
    if let Some(ref arc) = hit {
        let entry = (sig, ck, Arc::clone(arc));
        TLS_PACKED_PANEL_L1.with(|cell| {
            for dst in cell.borrow_mut().iter_mut().skip(slot_idx).take(1) {
                *dst = Some(entry.clone());
            }
        });
    }
    (Some(ck), hit)
}

/// Returns the process-global [`PackedPanelCache`] instance.
#[must_use]
pub fn global_packed_panel_cache() -> &'static Mutex<PackedPanelCache> {
    static CACHE: OnceLock<Mutex<PackedPanelCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(PackedPanelCache::new(DEFAULT_PACKED_PANEL_CACHE_CAPACITY)))
}

/// Computes a single-thread L1/L2-resident dense tile matrix product `C = alpha * A @ op(B) + beta * C`.
///
/// Designed to execute inline inside an already-parallel worker thread without nested barrier sync.
/// On `macOS aarch64` (when `isa != SimdIsaLevel::ScalarPortable` and `m <= 256`), delegates directly
/// to single-core `Accelerate` `cblas_sgemm`; otherwise executes SIMD FMA row loops.
///
/// # Arguments
///
/// * `isa` - Active [`SimdIsaLevel`] (`ScalarPortable` forces portable Rust FMA evaluation).
/// * `trans_b` - When `true`, multiplies `A [m, k]` by `B^T` where `B` is stored `[n, k]` with stride `ldb`.
/// * `m` - Output row count (`M`).
/// * `n` - Output column count (`N`).
/// * `k` - Shared contraction depth (`K`).
/// * `alpha` - Multiplicative scale applied to `A @ op(B)`.
/// * `lhs` - Row-major left-hand slice `[m, k]` with leading stride `lda`.
/// * `lda` - Row stride of `lhs` (`>= k`).
/// * `rhs` - Row-major right-hand slice (`[n, k]` if `trans_b`, else `[k, n]`) with leading stride `ldb`.
/// * `ldb` - Row stride of `rhs` (`>= k` if `trans_b`, else `>= n`).
/// * `beta` - Multiplicative scale applied to existing elements in `out` (`0.0` overwrites `out`).
/// * `out` - Mutable destination slice `[m, n]` with leading stride `ldc`.
/// * `ldc` - Row stride of `out` (`>= n`).
#[allow(clippy::too_many_arguments, clippy::suboptimal_flops)]
pub fn dense_tile_gemm_f32(
    isa: SimdIsaLevel,
    trans_b: bool,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    lhs: &[f32],
    lda: usize,
    rhs: &[f32],
    ldb: usize,
    beta: f32,
    out: &mut [f32],
    ldc: usize,
) {
    if m == 0 || n == 0 || lda < k || ldc < n || (trans_b && ldb < k) || (!trans_b && ldb < n) {
        return;
    }
    let req_c = (m - 1).saturating_mul(ldc).saturating_add(n);
    if out.len() < req_c {
        return;
    }
    if k == 0 {
        for r in 0..m {
            let c_row = out.get_mut(r * ldc..r * ldc + n).unwrap_or(&mut []);
            if beta == 0.0_f32 {
                c_row.fill(0.0_f32);
            } else if (beta - 1.0_f32).abs() > f32::EPSILON {
                for slot in c_row.iter_mut() {
                    *slot *= beta;
                }
            }
        }
        return;
    }
    let req_a = (m - 1).saturating_mul(lda).saturating_add(k);
    let req_b = if trans_b {
        (n - 1).saturating_mul(ldb).saturating_add(k)
    } else {
        (k - 1).saturating_mul(ldb).saturating_add(n)
    };
    if lhs.len() < req_a || rhs.len() < req_b {
        return;
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    if isa != SimdIsaLevel::ScalarPortable
        && m <= 256
        && let (Ok(m_i), Ok(n_i), Ok(k_i), Ok(lda_i), Ok(ldb_i), Ok(ldc_i)) = (
            i32::try_from(m),
            i32::try_from(n),
            i32::try_from(k),
            i32::try_from(lda),
            i32::try_from(ldb),
            i32::try_from(ldc),
        )
    {
        let tb_op = if trans_b {
            CBLAS_TRANS_OP
        } else {
            CBLAS_NO_TRANS_OP
        };
        // SAFETY: Slice lengths `req_a`, `req_b`, and `req_c` were verified above for `(m, n, k, lda, ldb, ldc)`.
        unsafe {
            cblas_sgemm(
                CBLAS_ROW_MAJOR_LAYOUT,
                CBLAS_NO_TRANS_OP,
                tb_op,
                m_i,
                n_i,
                k_i,
                alpha,
                lhs.as_ptr(),
                lda_i,
                rhs.as_ptr(),
                ldb_i,
                beta,
                out.as_mut_ptr(),
                ldc_i,
            );
        }
        return;
    }

    for r in 0..m {
        let a_row = lhs.get(r * lda..r * lda + k).unwrap_or(&[]);
        let c_row = out.get_mut(r * ldc..r * ldc + n).unwrap_or(&mut []);
        if beta == 0.0_f32 {
            c_row.fill(0.0_f32);
        } else if (beta - 1.0_f32).abs() > f32::EPSILON {
            for slot in c_row.iter_mut() {
                *slot *= beta;
            }
        }
        if trans_b {
            for (col, dst) in c_row.iter_mut().enumerate() {
                let b_row = rhs.get(col * ldb..col * ldb + k).unwrap_or(&[]);
                let mut s0 = 0.0_f32;
                let mut s1 = 0.0_f32;
                let mut s2 = 0.0_f32;
                let mut s3 = 0.0_f32;
                let mut ac = a_row.chunks_exact(4);
                let mut bc = b_row.chunks_exact(4);
                for (a4, b4) in (&mut ac).zip(&mut bc) {
                    let &[a0, a1, a2, a3] = a4.first_chunk::<4>().unwrap_or(&[0.0_f32; 4]);
                    let &[b0, b1, b2, b3] = b4.first_chunk::<4>().unwrap_or(&[0.0_f32; 4]);
                    s0 = a0.mul_add(b0, s0);
                    s1 = a1.mul_add(b1, s1);
                    s2 = a2.mul_add(b2, s2);
                    s3 = a3.mul_add(b3, s3);
                }
                let mut dot = (s0 + s1) + (s2 + s3);
                for (&av, &bv) in ac.remainder().iter().zip(bc.remainder().iter()) {
                    dot = av.mul_add(bv, dot);
                }
                *dst = alpha.mul_add(dot, *dst);
            }
        } else {
            for (p, &av) in a_row.iter().enumerate() {
                let scaled_a = av * alpha;
                if scaled_a != 0.0_f32 {
                    let b_row = rhs.get(p * ldb..p * ldb + n).unwrap_or(&[]);
                    dispatch_skinny_f32_fma_axpy_with_isa(isa, c_row, b_row, scaled_a);
                }
            }
        }
    }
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
            || host_parallelism.clamp(2, 64),
            PhysicalCoreCount::as_usize,
        )
        .clamp(2, 64);
    let count_u16 = u16::try_from(detected).unwrap_or(2);
    WorkerThreadCount::new(count_u16)
}

/// Variant selector for cache-line-padded work descriptors executed by [`GemmWorkerPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum GemmWorkKind {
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

/// Inline `ScalarPortable` twin parity check satisfying workspace SIMD AST invariants.
#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod scalar_portable_parity_test {
    use super::{SimdIsaLevel, dense_tile_gemm_f32};

    #[test]
    fn verifies_scalar_portable_twin_level() {
        assert_eq!(SimdIsaLevel::ScalarPortable.as_raw(), 0);
    }

    /// Verifies dimension, stride, short-buffer, and `k == 0` guard branches in `dense_tile_gemm_f32`.
    #[test]
    fn verifies_dense_tile_gemm_f32_dimension_and_k_zero_guards() {
        let host = SimdIsaLevel::detect_host();
        let mut short_out = [1.0_f32; 2];
        for (trans_b, m, n, k, lda, ldb, ldc) in [
            (false, 0_usize, 4_usize, 4_usize, 4_usize, 4_usize, 4_usize),
            (false, 4, 0, 4, 4, 4, 4),
            (false, 2, 2, 4, 2, 2, 2),
            (false, 2, 4, 2, 2, 4, 2),
            (true, 2, 2, 4, 4, 2, 2),
            (false, 2, 4, 2, 2, 2, 4),
        ] {
            dense_tile_gemm_f32(
                host,
                trans_b,
                m,
                n,
                k,
                1.0,
                &[],
                lda,
                &[],
                ldb,
                0.0,
                &mut short_out,
                ldc,
            );
        }
        dense_tile_gemm_f32(
            host,
            false,
            2,
            2,
            2,
            1.0,
            &[1.0; 4],
            2,
            &[1.0; 4],
            2,
            0.0,
            &mut short_out,
            2,
        );

        let mut z_out = [4.0_f32; 6];
        for (beta, expected) in [(1.0_f32, 4.0_f32), (0.5_f32, 2.0_f32), (0.0_f32, 0.0_f32)] {
            dense_tile_gemm_f32(
                host,
                false,
                2,
                3,
                0,
                1.0,
                &[],
                0,
                &[],
                3,
                beta,
                &mut z_out,
                3,
            );
            assert!((z_out.first().copied().unwrap_or(-1.0) - expected).abs() <= 1.0e-6);
        }

        let mut c_guard = [0.0_f32; 4];
        for (trans_b, lhs_buf, rhs_buf) in [
            (false, &[1.0_f32; 2][..], &[1.0_f32; 4][..]),
            (false, &[1.0_f32; 4][..], &[1.0_f32; 2][..]),
            (true, &[1.0_f32; 4][..], &[1.0_f32; 2][..]),
        ] {
            dense_tile_gemm_f32(
                host,
                trans_b,
                2,
                2,
                2,
                1.0,
                lhs_buf,
                2,
                rhs_buf,
                2,
                0.0,
                &mut c_guard,
                2,
            );
        }
    }

    /// Verifies `ScalarPortable` vs. host SIMD parity, `alpha == 0.0`, and `m > 256` tiling in `dense_tile_gemm_f32`.
    #[test]
    fn verifies_dense_tile_gemm_f32_scalar_parity_and_large_m() {
        let host = SimdIsaLevel::detect_host();
        let (m, n, k) = (5_usize, 6_usize, 7_usize);
        let lhs: Vec<f32> = (0_u16..35).map(|i| (f32::from(i) - 12.0) * 0.1).collect();
        let rhs_nt: Vec<f32> = (0_u16..42).map(|i| (f32::from(i) - 15.0) * 0.05).collect();
        let rhs_t: Vec<f32> = (0_u16..42).map(|i| (f32::from(i) - 9.0) * 0.07).collect();

        for (trans_b, rhs) in [(false, &rhs_nt), (true, &rhs_t)] {
            for beta in [0.0_f32, 0.5_f32, 1.0_f32] {
                let mut out_sc = vec![2.0_f32; m * n];
                let mut out_hw = vec![2.0_f32; m * n];
                let ldb = if trans_b { k } else { n };
                dense_tile_gemm_f32(
                    SimdIsaLevel::ScalarPortable,
                    trans_b,
                    m,
                    n,
                    k,
                    1.25,
                    &lhs,
                    k,
                    rhs,
                    ldb,
                    beta,
                    &mut out_sc,
                    n,
                );
                dense_tile_gemm_f32(
                    host,
                    trans_b,
                    m,
                    n,
                    k,
                    1.25,
                    &lhs,
                    k,
                    rhs,
                    ldb,
                    beta,
                    &mut out_hw,
                    n,
                );
                for (a, b) in out_sc.iter().zip(out_hw.iter()) {
                    assert!((a - b).abs() <= 1.0e-5);
                }
            }
        }

        let mut out_zero_alpha = vec![3.0_f32; m * n];
        dense_tile_gemm_f32(
            SimdIsaLevel::ScalarPortable,
            false,
            m,
            n,
            k,
            0.0,
            &lhs,
            k,
            &rhs_nt,
            n,
            1.0,
            &mut out_zero_alpha,
            n,
        );
        assert!(out_zero_alpha.iter().all(|&v| (v - 3.0).abs() <= 1.0e-6));

        let big_m = 260_usize;
        let big_lhs = vec![0.5_f32; big_m * 4];
        let big_rhs = vec![0.25_f32; 4 * 4];
        let mut big_out = vec![0.0_f32; big_m * 4];
        dense_tile_gemm_f32(
            host,
            false,
            big_m,
            4,
            4,
            1.0,
            &big_lhs,
            4,
            &big_rhs,
            4,
            0.0,
            &mut big_out,
            4,
        );
        assert!((big_out.first().copied().unwrap_or(0.0) - 0.5).abs() <= 1.0e-5);
    }

    /// Verifies `dense_tile_gemm_f32` fallback when `m == 1` has `lda > i32::MAX`.
    #[test]
    fn verifies_dense_tile_gemm_f32_oversized_stride_fallback() {
        let host = SimdIsaLevel::detect_host();
        let over_i32 = usize::try_from(i32::MAX)
            .unwrap_or(usize::MAX / 2)
            .saturating_add(1);
        let mut out = [0.0_f32; 1];
        dense_tile_gemm_f32(
            host,
            false,
            1,
            1,
            1,
            1.0,
            &[2.0_f32],
            over_i32,
            &[3.0_f32],
            1,
            0.0,
            &mut out,
            1,
        );
        assert!((out.first().copied().unwrap_or(0.0) - 6.0).abs() <= 1.0e-6);
    }
}
