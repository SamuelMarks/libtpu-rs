//! Strongly-typed device-attachment and compute-execution provenance primitives.
//!
//! Defines [`PciDeviceAttachmentKind`], [`ComputeExecutionProvenance`], [`OutputMemoizationPolicy`],
//! [`DotGeneralBytecodeLayout`], [`VfioBar0Offset64`], [`VfioBar4Offset64`], and `getrusage`
//! host-CPU utilization newtypes.

use crate::error::{LibTpuError, LibTpuResult};
use derive_more::{Add, Display, From, Into, Sub};
use num_enum::{IntoPrimitive, TryFromPrimitive};

/// Canonical 64-bit `VFIO_PCI_BAR0_REGION_INDEX` aperture size on `v5e`, `v5p`, and `v6e` (`4 GiB`).
pub const VFIO_BAR0_APERTURE_SIZE_BYTES: u64 = 4_u64 * 1024 * 1024 * 1024;

/// Canonical 64-bit `VFIO_PCI_BAR4_REGION_INDEX` management/HIB aperture size on `v5e`, `v5p`, and `v6e` (`16 MiB`).
pub const VFIO_BAR4_APERTURE_SIZE_BYTES: u64 = 16_u64 * 1024 * 1024;

/// Physical `PCIe` / kernel character-device attachment classification (`PciDeviceAttachmentKind`).
///
/// Distinguishes whether the process has attached a Linux `vfio-pci` or `gasket` (`/dev/accel*`)
/// `PCIe` device handle from [`ComputeExecutionProvenance`], which reports where tensor arithmetic
/// actually executes.
#[repr(u8)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Display, IntoPrimitive, TryFromPrimitive,
)]
pub enum PciDeviceAttachmentKind {
    /// No physical `PCIe` `0x1ae0` device file descriptor is attached (`0`).
    #[default]
    #[display("offline_unattached")]
    OfflineUnattached = 0,
    /// Attached to Linux `vfio-pci` (`/dev/vfio/vfio` + `/dev/vfio/<group>`, `BAR0` `4 GiB` + `BAR4` `16 MiB`) (`1`).
    #[display("linux_vfio_pci")]
    LinuxVfioPci = 1,
    /// Attached to Linux `gasket` / `apex` (`/dev/accel0..N`, `BAR0` `64 MiB` + `BAR2` `2 GiB`) (`2`).
    #[display("linux_gasket_accel")]
    LinuxGasketAccel = 2,
}

impl PciDeviceAttachmentKind {
    /// Returns the canonical `snake_case` diagnostic label for this [`PciDeviceAttachmentKind`].
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OfflineUnattached => "offline_unattached",
            Self::LinuxVfioPci => "linux_vfio_pci",
            Self::LinuxGasketAccel => "linux_gasket_accel",
        }
    }

    /// Returns `true` when a real Linux `vfio-pci` or `gasket` `PCIe` device FD is attached.
    #[must_use]
    pub const fn is_pci_attached(self) -> bool {
        !matches!(self, Self::OfflineUnattached)
    }

    /// Parses a diagnostic label into [`PciDeviceAttachmentKind`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Canonical or short attachment label (`"offline_unattached"`, `"linux_vfio_pci"`, `"linux_gasket_accel"`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `raw` is not recognized.
    pub fn from_label(raw: &str) -> LibTpuResult<Self> {
        match raw.trim() {
            "offline_unattached" | "offline" | "none" => Ok(Self::OfflineUnattached),
            "linux_vfio_pci" | "vfio" | "vfio-pci" => Ok(Self::LinuxVfioPci),
            "linux_gasket_accel" | "gasket" | "accel" => Ok(Self::LinuxGasketAccel),
            other => Err(LibTpuError::InvalidArgument {
                parameter: "pci_device_attachment",
                reason: format!(
                    "Expected 'offline_unattached', 'linux_vfio_pci', or 'linux_gasket_accel', got '{other}'"
                ),
            }),
        }
    }
}

/// Truthful tensor compute execution provenance classification (`ComputeExecutionProvenance`).
///
/// Reports the actual hardware engine executing tensor contractions and VPU/ALU bundles,
/// independent of whether a `PCIe` `/dev/vfio/*` or `/dev/accel*` device is attached.
#[repr(u8)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Display, IntoPrimitive, TryFromPrimitive,
)]
pub enum ComputeExecutionProvenance {
    /// Tensor operations execute on the host CPU SIMD runtime (`TpuCoreVmState` / `ArchitecturalBitStreamEngine` / `GemmWorkerPool`) (`0`).
    #[default]
    #[display("host_cpu_simd_runtime")]
    HostCpuSimdRuntime = 0,
    /// Tensor operations execute on a GPU via `WgpuTpuHal` (`WGSL` `@compute` shaders or in-WGSL raw VLIW VM) (`1`).
    #[display("wgpu_compute_shader")]
    WgpuComputeShader = 1,
    /// Tensor operations are delegated to an external binary PJRT plugin via `PJRT_TPU_LIBRARY_PATH` (`2`).
    #[display("external_pjrt_plugin_proxy")]
    ExternalPjrtPluginProxy = 2,
    /// Tensor operations execute directly on physical Cloud TPU `TensorCore`/`MXU` silicon with zero host-CPU VM/GEMM invocations (`3`).
    #[display("physical_asic_tensor_core")]
    PhysicalAsicTensorCore = 3,
}

impl ComputeExecutionProvenance {
    /// Returns the canonical `snake_case` diagnostic label for this [`ComputeExecutionProvenance`].
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HostCpuSimdRuntime => "host_cpu_simd_runtime",
            Self::WgpuComputeShader => "wgpu_compute_shader",
            Self::ExternalPjrtPluginProxy => "external_pjrt_plugin_proxy",
            Self::PhysicalAsicTensorCore => "physical_asic_tensor_core",
        }
    }

    /// Returns `true` if and only if tensor arithmetic ran on physical Cloud TPU `TensorCore`/`MXU` silicon.
    #[must_use]
    pub const fn is_physical_asic(self) -> bool {
        matches!(self, Self::PhysicalAsicTensorCore)
    }

    /// Returns `true` when tensor arithmetic ran on the host CPU SIMD runtime.
    #[must_use]
    pub const fn is_host_cpu(self) -> bool {
        matches!(self, Self::HostCpuSimdRuntime)
    }

    /// Parses a diagnostic label into [`ComputeExecutionProvenance`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Canonical provenance string.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `raw` is not recognized.
    pub fn from_label(raw: &str) -> LibTpuResult<Self> {
        match raw.trim() {
            "host_cpu_simd_runtime" | "host_cpu_simd" | "cpu" => Ok(Self::HostCpuSimdRuntime),
            "wgpu_compute_shader" | "wgpu" | "webgpu" => Ok(Self::WgpuComputeShader),
            "external_pjrt_plugin_proxy" | "external_pjrt_proxy" => {
                Ok(Self::ExternalPjrtPluginProxy)
            }
            "physical_asic_tensor_core" | "physical_tpu_asic" => Ok(Self::PhysicalAsicTensorCore),
            other => Err(LibTpuError::InvalidArgument {
                parameter: "compute_execution_provenance",
                reason: format!(
                    "Expected 'host_cpu_simd_runtime', 'wgpu_compute_shader', 'external_pjrt_plugin_proxy', or 'physical_asic_tensor_core', got '{other}'"
                ),
            }),
        }
    }
}

/// PJRT pure-executable output memoization policy (`OutputMemoizationPolicy`).
///
/// Defaults to [`OutputMemoizationPolicy::Disabled`] so warm `PJRT_LoadedExecutable_Execute` calls
/// never return cached `Arc` output buffers unless `--xla_tpu_enable_pure_output_memoization=true`
/// is explicitly opted into.
#[repr(u8)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Display, IntoPrimitive, TryFromPrimitive,
)]
pub enum OutputMemoizationPolicy {
    /// Output memoization disabled; every `Execute` launch performs full device/runtime execution (`0`, default).
    #[default]
    #[display("disabled")]
    Disabled = 0,
    /// Explicit opt-in lineage memoization (`--xla_tpu_enable_pure_output_memoization=true`), recording `0` FLOPs on cache hits (`1`).
    #[display("opt_in_pure_lineage")]
    OptInPureLineage = 1,
}

impl OutputMemoizationPolicy {
    /// Constructs an [`OutputMemoizationPolicy`] from a parsed boolean flag value.
    ///
    /// # Arguments
    ///
    /// * `enabled` - Whether `--xla_tpu_enable_pure_output_memoization` was set to `true`.
    #[must_use]
    pub const fn from_bool_flag(enabled: bool) -> Self {
        if enabled {
            Self::OptInPureLineage
        } else {
            Self::Disabled
        }
    }

    /// Returns `true` when pure output memoization is explicitly enabled.
    #[must_use]
    pub const fn is_enabled(self) -> bool {
        matches!(self, Self::OptInPureLineage)
    }

    /// Returns the canonical `snake_case` policy label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Disabled => "disabled",
            Self::OptInPureLineage => "opt_in_pure_lineage",
        }
    }
}

/// MLIR Bytecode v6 `stablehlo.dot_general` / `vhlo.dot_general_v1..v3` property-layout classification (`DotGeneralBytecodeLayout`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Display, IntoPrimitive, TryFromPrimitive)]
pub enum DotGeneralBytecodeLayout {
    /// `stablehlo.dot_general` carrying a structured `#stablehlo.dot<...>` (`RawV6Attr::DotDims`) attribute (3-prop JAX `<= 0.12.1` or 5-prop JAX `>= 0.12.2`) (`0`).
    #[display("stablehlo_structured_dot_dims")]
    StableHloStructuredDotDims = 0,
    /// `vhlo.dot_general_v1` 5-property positional encoding (`[0, 1, 3, 4]`, precision `[2]`) (`1`).
    #[display("vhlo_v1_five_props")]
    VhloV1FiveProps = 1,
    /// `vhlo.dot_general_v2` 12-property positional encoding (`[2, 4, 8, 10]`, precision `[7]`) (`2`).
    #[display("vhlo_v2_twelve_props")]
    VhloV2TwelveProps = 2,
    /// `vhlo.dot_general_v3` 14-property positional encoding (`[3, 5, 9, 11]`, precision `[8]`) (`3`).
    #[display("vhlo_v3_fourteen_props")]
    VhloV3FourteenProps = 3,
    /// `vhlo.dot_general_v3` `>= 15`-property encoding with `AttrSizedOperandSegments` (`operandSegmentSizes`) (`4`).
    #[display("vhlo_v3_fifteen_props_segmented")]
    VhloV3FifteenPropsSegmented = 4,
}

impl DotGeneralBytecodeLayout {
    /// Returns the canonical `snake_case` layout identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::StableHloStructuredDotDims => "stablehlo_structured_dot_dims",
            Self::VhloV1FiveProps => "vhlo_v1_five_props",
            Self::VhloV2TwelveProps => "vhlo_v2_twelve_props",
            Self::VhloV3FourteenProps => "vhlo_v3_fourteen_props",
            Self::VhloV3FifteenPropsSegmented => "vhlo_v3_fifteen_props_segmented",
        }
    }
}

/// Checked 64-bit byte offset inside the `4 GiB` `VFIO_PCI_BAR0_REGION_INDEX` `DeepSea` GCSR/HBM aperture (`VfioBar0Offset64`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Display, From, Into, Add, Sub,
)]
pub struct VfioBar0Offset64(pub u64);

impl VfioBar0Offset64 {
    /// Validates that `[offset, offset + access_width_bytes)` lies strictly within the `4 GiB` `VFIO` `BAR0` aperture.
    ///
    /// # Arguments
    ///
    /// * `offset` - Requested 64-bit byte offset within `BAR0`.
    /// * `access_width_bytes` - Access width in bytes (`4` or `8`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::MmioOutOfBounds`] if `access_width_bytes == 0` or `offset + access_width_bytes > 4 GiB`.
    pub fn new_checked(offset: u64, access_width_bytes: u64) -> LibTpuResult<Self> {
        let end = offset.saturating_add(access_width_bytes);
        if access_width_bytes == 0 || end > VFIO_BAR0_APERTURE_SIZE_BYTES {
            return Err(LibTpuError::MmioOutOfBounds {
                bar_index: 0,
                offset,
                size: usize::try_from(access_width_bytes).unwrap_or(usize::MAX),
            });
        }
        Ok(Self(offset))
    }
}

/// Checked 64-bit byte offset inside the `16 MiB` `VFIO_PCI_BAR4_REGION_INDEX` HIB/`PCIe` management aperture (`VfioBar4Offset64`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Display, From, Into, Add, Sub,
)]
pub struct VfioBar4Offset64(pub u64);

impl VfioBar4Offset64 {
    /// Validates that `[offset, offset + access_width_bytes)` lies strictly within the `16 MiB` `VFIO` `BAR4` aperture.
    ///
    /// # Arguments
    ///
    /// * `offset` - Requested 64-bit byte offset within `BAR4`.
    /// * `access_width_bytes` - Access width in bytes (`4` or `8`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::MmioOutOfBounds`] if `access_width_bytes == 0` or `offset + access_width_bytes > 16 MiB`.
    pub fn new_checked(offset: u64, access_width_bytes: u64) -> LibTpuResult<Self> {
        let end = offset.saturating_add(access_width_bytes);
        if access_width_bytes == 0 || end > VFIO_BAR4_APERTURE_SIZE_BYTES {
            return Err(LibTpuError::MmioOutOfBounds {
                bar_index: 4,
                offset,
                size: usize::try_from(access_width_bytes).unwrap_or(usize::MAX),
            });
        }
        Ok(Self(offset))
    }
}

/// Process user + system CPU time measured via `getrusage(RUSAGE_SELF)` in nanoseconds (`ProcessCpuTimeNs`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Display, From, Into, Add, Sub,
)]
pub struct ProcessCpuTimeNs(pub u64);

impl ProcessCpuTimeNs {
    /// Computes the saturating CPU-time delta (`self - baseline`) and divides by `wall_elapsed_ns`
    /// to obtain average [`HostBusyCoreCount`].
    ///
    /// # Arguments
    ///
    /// * `baseline` - Process CPU time sampled immediately before execution.
    /// * `wall_elapsed_ns` - Monotonic wall-clock elapsed time in nanoseconds.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn busy_cores_since(self, baseline: Self, wall_elapsed_ns: u64) -> HostBusyCoreCount {
        if wall_elapsed_ns == 0 {
            return HostBusyCoreCount(0.0);
        }
        let cpu_delta_ns = self.0.saturating_sub(baseline.0);
        HostBusyCoreCount((cpu_delta_ns as f64) / (wall_elapsed_ns as f64))
    }
}

/// Average number of busy host CPU cores (`(Δru_utime + Δru_stime) / Δwall_time`) during an execution window (`HostBusyCoreCount`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialOrd, Default, Display, From, Into)]
pub struct HostBusyCoreCount(pub f64);

impl PartialEq for HostBusyCoreCount {
    fn eq(&self, other: &Self) -> bool {
        self.0.to_bits() == other.0.to_bits()
    }
}

impl Eq for HostBusyCoreCount {}

impl HostBusyCoreCount {
    /// Returns `true` if `self.0` is non-finite or strictly exceeds `max_allowed_cores`.
    ///
    /// # Arguments
    ///
    /// * `max_allowed_cores` - Maximum permitted busy host CPU core count (e.g., `2.5` for physical ASIC dispatch).
    #[must_use]
    pub fn exceeds_budget(self, max_allowed_cores: f64) -> bool {
        !self.0.is_finite() || self.0 > max_allowed_cores
    }
}

/// Monotonic count of host-CPU `TpuCoreVmState` / `ArchitecturalBitStreamEngine` bundle executions (`HostVmExecutionCount`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Display, From, Into, Add, Sub,
)]
pub struct HostVmExecutionCount(pub u64);

impl HostVmExecutionCount {
    /// Returns the saturating delta (`self.0.saturating_sub(baseline.0)`) since `baseline`.
    ///
    /// # Arguments
    ///
    /// * `baseline` - Snapshot captured prior to execution.
    #[must_use]
    pub const fn delta_since(self, baseline: Self) -> Self {
        Self(self.0.saturating_sub(baseline.0))
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    #[test]
    fn verifies_pci_attachment_and_compute_provenance_roundtrips() {
        assert_eq!(
            PciDeviceAttachmentKind::default(),
            PciDeviceAttachmentKind::OfflineUnattached
        );
        assert!(!PciDeviceAttachmentKind::OfflineUnattached.is_pci_attached());
        assert!(PciDeviceAttachmentKind::LinuxVfioPci.is_pci_attached());
        assert!(PciDeviceAttachmentKind::LinuxGasketAccel.is_pci_attached());

        for (raw, expected, canon) in [
            (
                "offline_unattached",
                PciDeviceAttachmentKind::OfflineUnattached,
                "offline_unattached",
            ),
            (
                "offline",
                PciDeviceAttachmentKind::OfflineUnattached,
                "offline_unattached",
            ),
            (
                "none",
                PciDeviceAttachmentKind::OfflineUnattached,
                "offline_unattached",
            ),
            (
                "linux_vfio_pci",
                PciDeviceAttachmentKind::LinuxVfioPci,
                "linux_vfio_pci",
            ),
            (
                "vfio",
                PciDeviceAttachmentKind::LinuxVfioPci,
                "linux_vfio_pci",
            ),
            (
                "vfio-pci",
                PciDeviceAttachmentKind::LinuxVfioPci,
                "linux_vfio_pci",
            ),
            (
                "linux_gasket_accel",
                PciDeviceAttachmentKind::LinuxGasketAccel,
                "linux_gasket_accel",
            ),
            (
                "gasket",
                PciDeviceAttachmentKind::LinuxGasketAccel,
                "linux_gasket_accel",
            ),
            (
                "accel",
                PciDeviceAttachmentKind::LinuxGasketAccel,
                "linux_gasket_accel",
            ),
        ] {
            assert_eq!(PciDeviceAttachmentKind::from_label(raw), Ok(expected));
            assert_eq!(expected.as_str(), canon);
            assert_eq!(expected.to_string(), canon);
        }
        assert!(PciDeviceAttachmentKind::from_label("unknown_bus").is_err());

        assert_eq!(
            ComputeExecutionProvenance::default(),
            ComputeExecutionProvenance::HostCpuSimdRuntime
        );
        assert!(ComputeExecutionProvenance::HostCpuSimdRuntime.is_host_cpu());
        assert!(!ComputeExecutionProvenance::HostCpuSimdRuntime.is_physical_asic());
        assert!(ComputeExecutionProvenance::PhysicalAsicTensorCore.is_physical_asic());
        assert!(!ComputeExecutionProvenance::PhysicalAsicTensorCore.is_host_cpu());

        for (raw, expected, canon) in [
            (
                "host_cpu_simd_runtime",
                ComputeExecutionProvenance::HostCpuSimdRuntime,
                "host_cpu_simd_runtime",
            ),
            (
                "host_cpu_simd",
                ComputeExecutionProvenance::HostCpuSimdRuntime,
                "host_cpu_simd_runtime",
            ),
            (
                "cpu",
                ComputeExecutionProvenance::HostCpuSimdRuntime,
                "host_cpu_simd_runtime",
            ),
            (
                "wgpu_compute_shader",
                ComputeExecutionProvenance::WgpuComputeShader,
                "wgpu_compute_shader",
            ),
            (
                "wgpu",
                ComputeExecutionProvenance::WgpuComputeShader,
                "wgpu_compute_shader",
            ),
            (
                "webgpu",
                ComputeExecutionProvenance::WgpuComputeShader,
                "wgpu_compute_shader",
            ),
            (
                "external_pjrt_plugin_proxy",
                ComputeExecutionProvenance::ExternalPjrtPluginProxy,
                "external_pjrt_plugin_proxy",
            ),
            (
                "external_pjrt_proxy",
                ComputeExecutionProvenance::ExternalPjrtPluginProxy,
                "external_pjrt_plugin_proxy",
            ),
            (
                "physical_asic_tensor_core",
                ComputeExecutionProvenance::PhysicalAsicTensorCore,
                "physical_asic_tensor_core",
            ),
            (
                "physical_tpu_asic",
                ComputeExecutionProvenance::PhysicalAsicTensorCore,
                "physical_asic_tensor_core",
            ),
        ] {
            assert_eq!(ComputeExecutionProvenance::from_label(raw), Ok(expected));
            assert_eq!(expected.as_str(), canon);
            assert_eq!(expected.to_string(), canon);
        }
        assert!(ComputeExecutionProvenance::from_label("mystery_engine").is_err());
    }

    #[test]
    fn verifies_memoization_dot_layout_bar_offsets_and_cpu_telemetry_newtypes() {
        assert_eq!(
            OutputMemoizationPolicy::default(),
            OutputMemoizationPolicy::Disabled
        );
        let disabled = OutputMemoizationPolicy::from_bool_flag(false);
        assert!(!disabled.is_enabled());
        assert_eq!(disabled.as_str(), "disabled");
        assert_eq!(disabled.to_string(), "disabled");

        let enabled = OutputMemoizationPolicy::from_bool_flag(true);
        assert!(enabled.is_enabled());
        assert_eq!(enabled.as_str(), "opt_in_pure_lineage");
        assert_eq!(enabled.to_string(), "opt_in_pure_lineage");

        for (layout, name) in [
            (
                DotGeneralBytecodeLayout::StableHloStructuredDotDims,
                "stablehlo_structured_dot_dims",
            ),
            (
                DotGeneralBytecodeLayout::VhloV1FiveProps,
                "vhlo_v1_five_props",
            ),
            (
                DotGeneralBytecodeLayout::VhloV2TwelveProps,
                "vhlo_v2_twelve_props",
            ),
            (
                DotGeneralBytecodeLayout::VhloV3FourteenProps,
                "vhlo_v3_fourteen_props",
            ),
            (
                DotGeneralBytecodeLayout::VhloV3FifteenPropsSegmented,
                "vhlo_v3_fifteen_props_segmented",
            ),
        ] {
            assert_eq!(layout.as_str(), name);
            assert_eq!(layout.to_string(), name);
        }

        assert_eq!(
            VfioBar0Offset64::new_checked(0xD284_0000, 8),
            Ok(VfioBar0Offset64(0xD284_0000))
        );
        assert!(VfioBar0Offset64::new_checked(0, 0).is_err());
        assert!(VfioBar0Offset64::new_checked(VFIO_BAR0_APERTURE_SIZE_BYTES - 4, 8).is_err());
        assert!(VfioBar0Offset64::new_checked(u64::MAX, 8).is_err());

        assert_eq!(
            VfioBar4Offset64::new_checked(0x0010_0000, 4),
            Ok(VfioBar4Offset64(0x0010_0000))
        );
        assert!(VfioBar4Offset64::new_checked(0, 0).is_err());
        assert!(VfioBar4Offset64::new_checked(VFIO_BAR4_APERTURE_SIZE_BYTES, 4).is_err());
        assert!(VfioBar4Offset64::new_checked(u64::MAX, 4).is_err());

        let t0 = ProcessCpuTimeNs(1_000_000_000);
        let t1 = ProcessCpuTimeNs(34_000_000_000);
        assert_eq!(t1.busy_cores_since(t0, 0), HostBusyCoreCount(0.0));
        let busy = t1.busy_cores_since(t0, 1_000_000_000);
        assert_eq!(busy, HostBusyCoreCount(33.0));
        assert!(busy.exceeds_budget(2.5));
        assert!(!HostBusyCoreCount(1.8).exceeds_budget(2.5));
        assert!(HostBusyCoreCount(f64::NAN).exceeds_budget(2.5));

        let vm0 = HostVmExecutionCount(10);
        let vm1 = HostVmExecutionCount(25);
        assert_eq!(vm1.delta_since(vm0), HostVmExecutionCount(15));
        assert_eq!(vm0.delta_since(vm1), HostVmExecutionCount(0));
    }
}
