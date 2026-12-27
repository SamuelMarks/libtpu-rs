//! Strongly-typed `WebGPU`, `WGSL` compute shader, raw VLIW VM, and `WebAssembly` domain primitives.

use crate::error::{LibTpuError, LibTpuResult};
use derive_more::{Add, Display, From, Into, Sub};
use num_enum::{IntoPrimitive, TryFromPrimitive};

/// Maximum `WebGPU` compute workgroup invocations (`1,024` across higher-tier desktop/Apple GPUs).
pub const MAX_WGSL_WORKGROUP_INVOCATIONS: u32 = 1024;

/// Maximum `WebGPU` compute workgroup shared memory (`var<workgroup>`) in bytes (`32 KiB`).
pub const MAX_WGSL_WORKGROUP_VMEM_BYTES: u32 = 32_768;

/// Baseline universal `WebGPU` compute workgroup shared memory guarantee in bytes (`16 KiB`).
pub const BASELINE_WGSL_WORKGROUP_VMEM_BYTES: u32 = 16_384;

/// Maximum supported `SharedArrayBuffer` Web Worker count per Wasm runtime (`64`).
pub const MAX_WASM_WORKER_THREADS: u16 = 64;

/// Validated 3D `@workgroup_size(x, y, z)` geometry for a `WGSL` `@compute` entrypoint (`WgslWorkgroupSize`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Display)]
#[display("({x}, {y}, {z})")]
pub struct WgslWorkgroupSize {
    /// Workgroup X dimension (`>= 1`).
    pub x: u32,
    /// Workgroup Y dimension (`>= 1`).
    pub y: u32,
    /// Workgroup Z dimension (`>= 1`).
    pub z: u32,
}

impl WgslWorkgroupSize {
    /// Canonical `128`-lane `1D` workgroup matching one Cloud TPU VPU lane vector (`(128, 1, 1)`).
    pub const RAW_VLIW_VM_128: Self = Self { x: 128, y: 1, z: 1 };

    /// Canonical `16x16` (`256`-invocation) 2D tiled `MXU` GEMM workgroup (`(16, 16, 1)`).
    pub const TILED_MXU_16X16: Self = Self { x: 16, y: 16, z: 1 };

    /// Canonical `256`-lane `1D` elementwise & reduction workgroup (`(256, 1, 1)`).
    pub const ELEMENTWISE_256: Self = Self { x: 256, y: 1, z: 1 };

    /// Constructs a validated [`WgslWorkgroupSize`] ensuring all axes are positive and
    /// `x * y * z <= MAX_WGSL_WORKGROUP_INVOCATIONS`.
    ///
    /// # Arguments
    ///
    /// * `x` - Workgroup X extent (`1..=1024`).
    /// * `y` - Workgroup Y extent (`1..=1024`).
    /// * `z` - Workgroup Z extent (`1..=64`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if any axis is `0`, `z > 64`, or total invocations exceed `1,024`.
    pub fn new(x: u32, y: u32, z: u32) -> LibTpuResult<Self> {
        if x == 0 || y == 0 || z == 0 || z > 64 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "wgsl_workgroup_size",
                reason: format!(
                    "Invalid workgroup axes ({x}, {y}, {z}); expected x,y >= 1 and 1 <= z <= 64"
                ),
            });
        }
        let total = x
            .checked_mul(y)
            .and_then(|xy| xy.checked_mul(z))
            .unwrap_or(u32::MAX);
        if total > MAX_WGSL_WORKGROUP_INVOCATIONS {
            return Err(LibTpuError::InvalidArgument {
                parameter: "wgsl_workgroup_size",
                reason: format!(
                    "Workgroup invocations {total} exceed maximum {MAX_WGSL_WORKGROUP_INVOCATIONS}"
                ),
            });
        }
        Ok(Self { x, y, z })
    }

    /// Returns total invocations (`x * y * z`) per workgroup.
    #[must_use]
    pub const fn total_invocations(self) -> u32 {
        self.x * self.y * self.z
    }
}

/// Strongly-typed `WGSL` `@group(N)` bind-group index (`WgslBindGroupIndex`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Display, From, Into,
)]
pub struct WgslBindGroupIndex(pub u32);

/// Strongly-typed `WGSL` `@binding(N)` resource slot index (`WgslBindingSlot`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Display, From, Into,
)]
pub struct WgslBindingSlot(pub u32);

/// Strongly-typed 64-bit `Blake3` content digest keying compiled `WGSL` pipelines (`WgslPipelineDigest64`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Display, From, Into,
)]
pub struct WgslPipelineDigest64(pub u64);

/// Strongly-typed `WebGPU` / `wgpu` storage buffer handle identifier (`WgpuBufferHandleId`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Display, From, Into,
)]
pub struct WgpuBufferHandleId(pub u64);

/// Validated `var<workgroup>` shared memory allocation byte count (`WgslWorkgroupVmemBytes`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Display, From, Into, Add, Sub,
)]
pub struct WgslWorkgroupVmemBytes(pub u32);

impl WgslWorkgroupVmemBytes {
    /// Validates that `bytes <= MAX_WGSL_WORKGROUP_VMEM_BYTES` (`32 KiB`).
    ///
    /// # Arguments
    ///
    /// * `bytes` - Requested shared workgroup `VMEM` byte count.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `bytes > 32_768`.
    pub fn new(bytes: u32) -> LibTpuResult<Self> {
        if bytes > MAX_WGSL_WORKGROUP_VMEM_BYTES {
            return Err(LibTpuError::InvalidArgument {
                parameter: "wgsl_workgroup_vmem_bytes",
                reason: format!(
                    "Requested {bytes} B workgroup VMEM exceeds {MAX_WGSL_WORKGROUP_VMEM_BYTES} B limit"
                ),
            });
        }
        Ok(Self(bytes))
    }
}

/// Default 32-bit `wasm32` linear-memory emulated HBM cap per virtual device (`WasmLinearMemoryHbmCapBytes`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
pub struct WasmLinearMemoryHbmCapBytes(pub u64);

impl WasmLinearMemoryHbmCapBytes {
    /// Safe default `512 MiB` per virtual TPU chip inside 32-bit (`4 GiB`) `wasm32` linear memory.
    pub const DEFAULT_32BIT_512_MIB: Self = Self(512 * 1024 * 1024);

    /// Constructs a [`WasmLinearMemoryHbmCapBytes`] from megabytes (`1..=3584` MiB on `wasm32`).
    ///
    /// # Arguments
    ///
    /// * `mib` - Requested linear-memory HBM ceiling in MiB (`1..=3584`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `mib == 0` or `mib > 3584`.
    pub fn from_mib(mib: u64) -> LibTpuResult<Self> {
        if mib == 0 || mib > 3584 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "wasm_linear_memory_hbm_cap_mib",
                reason: format!("Expected 1..=3584 MiB for wasm32 linear memory cap, got {mib}"),
            });
        }
        Ok(Self(mib * 1024 * 1024))
    }
}

impl Default for WasmLinearMemoryHbmCapBytes {
    fn default() -> Self {
        Self::DEFAULT_32BIT_512_MIB
    }
}

/// Validated `SharedArrayBuffer` Web Worker count (`0..=64`, where `0` = single-threaded inline) (`WasmWorkerThreadCount`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Display, From, Into,
)]
pub struct WasmWorkerThreadCount(pub u16);

impl WasmWorkerThreadCount {
    /// Validates a requested Web Worker count (`0..=64`).
    ///
    /// # Arguments
    ///
    /// * `threads` - Requested background Web Worker count.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `threads > 64`.
    pub fn new(threads: u16) -> LibTpuResult<Self> {
        if threads > MAX_WASM_WORKER_THREADS {
            return Err(LibTpuError::InvalidArgument {
                parameter: "wasm_worker_threads",
                reason: format!(
                    "Requested {threads} Web Workers exceeds maximum {MAX_WASM_WORKER_THREADS}"
                ),
            });
        }
        Ok(Self(threads))
    }
}

/// `WGSL` compute shader vs. in-WGSL raw VLIW bitstream VM execution selector (`WgslDispatchMode`).
#[repr(u8)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Display, IntoPrimitive, TryFromPrimitive,
)]
pub enum WgslDispatchMode {
    /// Automatically dispatch structured `CompiledProgram` ops via fused `WGSL` compute shaders and
    /// raw binary `IMEM` streams via the in-WGSL raw VLIW / `SparseCore` VM (`0`).
    #[default]
    #[display("auto")]
    Auto = 0,
    /// Strictly execute structured fused `WGSL` compute shaders (`1`).
    #[display("fused_kernels")]
    FusedStructuredKernels = 1,
    /// Strictly execute the `@workgroup_size(128, 1, 1)` in-WGSL raw `DeepSea` VLIW & `SparseCore` VM (`2`).
    #[display("raw_vliw_vm")]
    RawVliwBitstreamVm = 2,
    /// Bypass `WebGPU` and execute on CPU / `SimdIsaLevel::WasmSimd128` (`VirtualVfioGasketDevice`) (`3`).
    #[display("wasm_simd128")]
    WasmSimd128CpuFallback = 3,
}

impl WgslDispatchMode {
    /// Parses a `--xla_tpu_wgsl_mode` flag token into [`WgslDispatchMode`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Symbolic flag string (`"auto"`, `"fused_kernels"`, `"raw_vliw_vm"`, `"wasm_simd128"`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `raw` is not recognized.
    pub fn from_flag_str(raw: &str) -> LibTpuResult<Self> {
        match raw.trim() {
            "auto" => Ok(Self::Auto),
            "fused_kernels" | "fused" => Ok(Self::FusedStructuredKernels),
            "raw_vliw_vm" | "vliw_vm" | "bitstream_vm" => Ok(Self::RawVliwBitstreamVm),
            "wasm_simd128" | "cpu_fallback" => Ok(Self::WasmSimd128CpuFallback),
            other => Err(LibTpuError::InvalidArgument {
                parameter: "xla_tpu_wgsl_mode",
                reason: format!(
                    "Expected 'auto', 'fused_kernels', 'raw_vliw_vm', or 'wasm_simd128', got '{other}'"
                ),
            }),
        }
    }

    /// Returns the canonical flag string of this [`WgslDispatchMode`].
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::FusedStructuredKernels => "fused_kernels",
            Self::RawVliwBitstreamVm => "raw_vliw_vm",
            Self::WasmSimd128CpuFallback => "wasm_simd128",
        }
    }
}

bitflags::bitflags! {
    /// Optional `WebGPU` / `wgpu` adapter hardware feature bitmask (`WgpuAdapterFeatureMask`).
    #[repr(transparent)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
    pub struct WgpuAdapterFeatureMask: u32 {
        /// Native IEEE-754 `f16` (`enable f16;`) shader arithmetic (`shader-f16`).
        const SHADER_F16 = 1_u32 << 0;
        /// Hardware subgroup operations (`subgroups`).
        const SUBGROUPS = 1_u32 << 1;
        /// Hardware GPU pass nanosecond timestamp queries (`timestamp-query`).
        const TIMESTAMP_QUERY = 1_u32 << 2;
        /// Storage texture `bgra8unorm` support (`bgra8unorm-storage`).
        const BGRA8UNORM_STORAGE = 1_u32 << 3;
        /// IEEE-754 `f32` filterable texture sampling (`float32-filterable`).
        const FLOAT32_FILTERABLE = 1_u32 << 4;
    }
}

/// `WebGPU` / `wgpu` adapter power-preference policy (`WgpuPowerPreferenceKind`).
#[repr(u8)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Display, IntoPrimitive, TryFromPrimitive,
)]
pub enum WgpuPowerPreferenceKind {
    /// Prefer discrete / high-clock GPU silicon (`"high_performance"`, default).
    #[default]
    #[display("high_performance")]
    HighPerformance = 0,
    /// Prefer integrated / battery-efficient GPU silicon (`"low_power"`).
    #[display("low_power")]
    LowPower = 1,
}

impl WgpuPowerPreferenceKind {
    /// Parses `--xla_tpu_wgpu_power={high_performance,low_power}`.
    ///
    /// # Arguments
    ///
    /// * `raw` - Power preference token.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `raw` is invalid.
    pub fn from_flag_str(raw: &str) -> LibTpuResult<Self> {
        match raw.trim() {
            "high_performance" | "high" => Ok(Self::HighPerformance),
            "low_power" | "low" => Ok(Self::LowPower),
            other => Err(LibTpuError::InvalidArgument {
                parameter: "xla_tpu_wgpu_power",
                reason: format!("Expected 'high_performance' or 'low_power', got '{other}'"),
            }),
        }
    }

    /// Returns the canonical diagnostic string for this [`WgpuPowerPreferenceKind`].
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HighPerformance => "high_performance",
            Self::LowPower => "low_power",
        }
    }
}

/// Status / trap code written to `vm_status_out[0]` by the in-WGSL raw VLIW / `SparseCore` VM (`WgslVliwTrapCode`).
#[repr(u32)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Display, IntoPrimitive, TryFromPrimitive,
)]
pub enum WgslVliwTrapCode {
    /// Clean architectural execution with zero traps (`0`).
    #[default]
    #[display("ok")]
    None = 0,
    /// `IMEM` byte length was zero or not a multiple of the generation's bundle byte width (`1`).
    #[display("misaligned_imem_length")]
    MisalignedImemLength = 1,
    /// `TensorCore` bundle byte `0` did not match the generation's `HEADER_MAGIC` (`2`).
    #[display("invalid_bundle_magic")]
    InvalidBundleMagic = 2,
    /// `TensorCore` bundle byte `7` failed `HighwayHash64` tag8 verification (`3`).
    #[display("highway_hash_tag_mismatch")]
    HighwayHashTagMismatch = 3,
    /// `SparseCore` bundle byte `0` did not match `0x52` (V2) or `0x53` (V3) (`4`).
    #[display("invalid_sparsecore_magic")]
    InvalidSparseCoreMagic = 4,
    /// `SparseCore` bundle byte `3` failed `HighwayHash64` tag8 verification (`5`).
    #[display("sparsecore_highway_tag_mismatch")]
    SparseCoreHighwayTagMismatch = 5,
    /// `SparseCore` opcode nibble exceeded `6` (`SyncBarrier`) (`6`).
    #[display("invalid_sparsecore_opcode")]
    InvalidSparseCoreOpcode = 6,
    /// `AsyncDmaSlot` or `SparseCore` HBM offset exceeded bound storage buffer extents (`7`).
    #[display("out_of_bounds_hbm_dma")]
    OutOfBoundsHbmDma = 7,
}

impl WgslVliwTrapCode {
    /// Converts a raw 32-bit status word read from GPU `vm_status_out[0]` into [`WgslVliwTrapCode`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw 32-bit trap word written by the WGSL VLIW interpreter.
    #[must_use]
    pub fn from_raw_word(raw: u32) -> Self {
        Self::try_from(raw).unwrap_or(Self::OutOfBoundsHbmDma)
    }

    /// Returns `true` when `self != Self::None`.
    #[must_use]
    pub const fn is_trap(self) -> bool {
        !matches!(self, Self::None)
    }

    /// Returns the static trap classification string used in [`crate::error::WgslVliwBitstreamTrapDetail`].
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "ok",
            Self::MisalignedImemLength => "misaligned_imem_length",
            Self::InvalidBundleMagic => "invalid_bundle_magic",
            Self::HighwayHashTagMismatch => "highway_hash_tag_mismatch",
            Self::InvalidSparseCoreMagic => "invalid_sparsecore_magic",
            Self::SparseCoreHighwayTagMismatch => "sparsecore_highway_tag_mismatch",
            Self::InvalidSparseCoreOpcode => "invalid_sparsecore_opcode",
            Self::OutOfBoundsHbmDma => "out_of_bounds_hbm_dma",
        }
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    #[test]
    fn verifies_wgsl_workgroup_and_vmem_validation() {
        assert_eq!(WgslWorkgroupSize::RAW_VLIW_VM_128.total_invocations(), 128);
        assert_eq!(WgslWorkgroupSize::TILED_MXU_16X16.total_invocations(), 256);
        assert_eq!(WgslWorkgroupSize::ELEMENTWISE_256.total_invocations(), 256);
        let ok_wg = WgslWorkgroupSize::new(8, 8, 4);
        assert_eq!(
            ok_wg.clone().map(WgslWorkgroupSize::total_invocations),
            Ok(256)
        );
        assert_eq!(ok_wg.map(|w| w.to_string()), Ok(String::from("(8, 8, 4)")));
        for bad in [(0, 4, 1), (4, 0, 1), (4, 4, 0), (1, 1, 65), (64, 32, 1)] {
            assert!(WgslWorkgroupSize::new(bad.0, bad.1, bad.2).is_err());
        }
        assert!(WgslWorkgroupSize::new(u32::MAX, 2, 1).is_err());

        assert_eq!(
            WgslWorkgroupVmemBytes::new(BASELINE_WGSL_WORKGROUP_VMEM_BYTES),
            Ok(WgslWorkgroupVmemBytes(16_384))
        );
        assert!(WgslWorkgroupVmemBytes::new(MAX_WGSL_WORKGROUP_VMEM_BYTES + 1).is_err());
    }

    #[test]
    fn verifies_wasm_caps_modes_power_and_trap_codes() {
        assert_eq!(
            WasmLinearMemoryHbmCapBytes::default(),
            WasmLinearMemoryHbmCapBytes::DEFAULT_32BIT_512_MIB
        );
        assert_eq!(
            WasmLinearMemoryHbmCapBytes::from_mib(256),
            Ok(WasmLinearMemoryHbmCapBytes(256 * 1024 * 1024))
        );
        assert!(WasmLinearMemoryHbmCapBytes::from_mib(0).is_err());
        assert!(WasmLinearMemoryHbmCapBytes::from_mib(4096).is_err());

        assert_eq!(WasmWorkerThreadCount::new(4), Ok(WasmWorkerThreadCount(4)));
        assert!(WasmWorkerThreadCount::new(65).is_err());

        for (s, expected, canon) in [
            ("auto", WgslDispatchMode::Auto, "auto"),
            (
                "fused_kernels",
                WgslDispatchMode::FusedStructuredKernels,
                "fused_kernels",
            ),
            (
                "fused",
                WgslDispatchMode::FusedStructuredKernels,
                "fused_kernels",
            ),
            (
                "raw_vliw_vm",
                WgslDispatchMode::RawVliwBitstreamVm,
                "raw_vliw_vm",
            ),
            (
                "vliw_vm",
                WgslDispatchMode::RawVliwBitstreamVm,
                "raw_vliw_vm",
            ),
            (
                "bitstream_vm",
                WgslDispatchMode::RawVliwBitstreamVm,
                "raw_vliw_vm",
            ),
            (
                "wasm_simd128",
                WgslDispatchMode::WasmSimd128CpuFallback,
                "wasm_simd128",
            ),
            (
                "cpu_fallback",
                WgslDispatchMode::WasmSimd128CpuFallback,
                "wasm_simd128",
            ),
        ] {
            assert_eq!(WgslDispatchMode::from_flag_str(s), Ok(expected));
            assert_eq!(expected.as_str(), canon);
            assert_eq!(expected.to_string(), canon);
        }
        assert!(WgslDispatchMode::from_flag_str("webgl2").is_err());

        for (s, expected, canon) in [
            (
                "high_performance",
                WgpuPowerPreferenceKind::HighPerformance,
                "high_performance",
            ),
            (
                "high",
                WgpuPowerPreferenceKind::HighPerformance,
                "high_performance",
            ),
            ("low_power", WgpuPowerPreferenceKind::LowPower, "low_power"),
            ("low", WgpuPowerPreferenceKind::LowPower, "low_power"),
        ] {
            assert_eq!(WgpuPowerPreferenceKind::from_flag_str(s), Ok(expected));
            assert_eq!(expected.as_str(), canon);
            assert_eq!(expected.to_string(), canon);
        }
        assert!(WgpuPowerPreferenceKind::from_flag_str("invalid").is_err());

        let mask = WgpuAdapterFeatureMask::SHADER_F16 | WgpuAdapterFeatureMask::TIMESTAMP_QUERY;
        assert!(mask.contains(WgpuAdapterFeatureMask::SHADER_F16));
        assert_eq!(WgslBindGroupIndex::from(1_u32).to_string(), "1");
        assert_eq!(WgslBindingSlot::from(3_u32).to_string(), "3");
        assert_eq!(WgslPipelineDigest64::from(42_u64).to_string(), "42");
        assert_eq!(WgpuBufferHandleId::from(7_u64).to_string(), "7");

        assert!(!WgslVliwTrapCode::None.is_trap());
        assert_eq!(WgslVliwTrapCode::None.as_str(), "ok");
        for code_u32 in 1_u32..=8_u32 {
            let tc = WgslVliwTrapCode::from_raw_word(code_u32);
            assert!(tc.is_trap());
            assert_ne!(tc.as_str(), "ok");
            assert_eq!(tc.to_string(), tc.as_str());
        }
    }
}
