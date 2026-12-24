//! Anti-Emulation Physical Cloud TPU Silicon Proof Suite (`Phase 10`, `REAL_TODO_PLAN.md` §13.1).
//!
//! Enforces five non-bypassable hardware proofs (`Proof 1` through `Proof 5`) verifying that
//! `libtpu-rs` executes directly on physical Google Cloud TPU silicon (`PCIe 0x1ae0`) rather than
//! falling back to host-CPU software emulation:
//! - [`RealSiliconProofSuite::verify_proof1_provenance_and_zero_host_simd`] — asserts
//!   `execution_backend == PhysicalTpuSilicon`, `!is_hardware_emulated_device`, and
//!   `GemmWorkerPool::invocations() == 0` delta across workloads.
//! - [`RealSiliconProofSuite::verify_proof2_physical_mxu_teraflops`] — asserts un-elided
//!   (`--xla_tpu_disable_dead_output_elision=true`) `4096x4096`, `8192x8192`, and `16384x16384`
//!   `BF16` GEMMs exceed host-CPU peak and reach generation-authentic physical `MXU` TFLOP/s.
//! - [`RealSiliconProofSuite::verify_proof3_physical_hbm_capacity_and_bandwidth`] — asserts HBM
//!   allocations exceed pinned host staging buffers while host `/proc/self/status` `VmRSS` stays
//!   flat and on-chip HBM bandwidth meets physical silicon budgets (`>= 600–1,200+ GB/s`).
//! - [`RealSiliconProofSuite::verify_proof4_monotonic_gcsr_advancement`] — asserts physical
//!   BAR0/BAR2 `PC`, `VWAIT_SYNC_FLAG_STATE`, `VWAIT_COUNTER`, and `PMU` `MXU`/`VPU`/`HBM`/`ICI`
//!   GCSRs advance monotonically across hardware kernel launches.
//! - [`RealSiliconProofSuite::verify_proof5_physical_optical_ici_bandwidth`] — asserts 4-chip /
//!   multi-host collective optical `ICI` link byte counters advance and sustained bus bandwidth
//!   reaches physical `ICI` silicon rates (`>= 100+ GB/s`).

use std::path::Path;

use super::pci::KernelDriverMode;
use super::pcie::SysfsPcieEnumerator;
use crate::config::ExecutionBackendProvenance;
use crate::error::{LibTpuError, LibTpuResult};
use crate::types::TpuGeneration;

/// Observation record for **Proof 1** (`Backend Provenance & Zero Host-SIMD Invocations`, §13.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SiliconProof1Observation {
    /// Active runtime execution backend provenance.
    pub execution_backend: ExecutionBackendProvenance,
    /// Value returned by `SyscallProvider::is_hardware_emulated_device()`.
    pub is_hardware_emulated_device: bool,
    /// `GemmWorkerPool` invocation count sampled before physical silicon execution.
    pub gemm_worker_invocations_before: u64,
    /// `GemmWorkerPool` invocation count sampled after physical silicon execution.
    pub gemm_worker_invocations_after: u64,
}

/// Observation record for **Proof 2** (`Physical MXU Teraflop Throughput`, §13.1).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SiliconProof2Observation {
    /// Target Cloud TPU hardware generation.
    pub generation: TpuGeneration,
    /// Whether `--xla_tpu_disable_dead_output_elision=true` was active during benchmark runs.
    pub dead_output_elision_disabled: bool,
    /// Measured per-chip sustained `TFLOP/s` on `4096x4096` `BF16` GEMM.
    pub tflops_4096_bf16: f64,
    /// Measured per-chip sustained `TFLOP/s` on `8192x8192` `BF16` GEMM.
    pub tflops_8192_bf16: f64,
    /// Measured per-chip sustained `TFLOP/s` on `16384x16384` `BF16` GEMM.
    pub tflops_16384_bf16: f64,
}

/// Observation record for **Proof 3** (`Physical HBM Capacity, Constant VmRSS, & HBM Bandwidth`, §13.1).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SiliconProof3Observation {
    /// Target Cloud TPU hardware generation.
    pub generation: TpuGeneration,
    /// Total device HBM bytes allocated across resident tensors.
    pub allocated_hbm_bytes: u64,
    /// Configured host premapped DMA staging arena size in bytes.
    pub pinned_staging_bytes: u64,
    /// Host process `/proc/self/status` `VmRSS` in bytes before device HBM allocations.
    pub host_vm_rss_before_bytes: u64,
    /// Host process `/proc/self/status` `VmRSS` in bytes after device HBM allocations.
    pub host_vm_rss_after_bytes: u64,
    /// Maximum tolerated host RSS growth in bytes (for page-table/metadata overhead, far below `allocated_hbm_bytes`).
    pub max_permitted_rss_growth_bytes: u64,
    /// Measured per-chip sustained physical HBM bandwidth in `GB/s`.
    pub measured_hbm_bandwidth_gbps: f64,
}

/// Sampled physical BAR0/BAR2 GCSR and hardware `PMU` register snapshot for **Proof 4** (§13.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SiliconProof4GcsrSnapshot {
    /// Sampled `TensorCore` hardware program counter (`PC`) GCSR.
    pub pc: u64,
    /// Sampled `VWAIT_SYNC_FLAG_STATE` / completion `SyncFlag` GCSR word.
    pub vwait_sync_flag_state: u64,
    /// Sampled `VWAIT_COUNTER` GCSR word.
    pub vwait_counter: u64,
    /// Sampled hardware `PMU` `MXU` busy cycle counter.
    pub pmu_mxu_cycles: u64,
    /// Sampled hardware `PMU` `VPU` busy cycle counter.
    pub pmu_vpu_cycles: u64,
    /// Sampled hardware `PMU` HBM read + write byte counter.
    pub pmu_hbm_bytes: u64,
    /// Sampled hardware `PMU` `ICI` TX + RX byte counter.
    pub pmu_ici_bytes: u64,
}

/// Observation record for **Proof 5** (`Physical Optical ICI Collective Bandwidth`, §13.1).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SiliconProof5Observation {
    /// Participating physical TPU chip count (`>= 2` for multi-chip / multi-host collectives).
    pub num_chips: u32,
    /// Collective tensor payload size in bytes (`>= 64 MiB` for hardware bandwidth proof).
    pub payload_bytes: u64,
    /// Cumulative physical `ICI` link TX+RX byte counter before collective execution.
    pub ici_link_bytes_before: u64,
    /// Cumulative physical `ICI` link TX+RX byte counter after collective execution.
    pub ici_link_bytes_after: u64,
    /// Measured sustained collective `ICI` bus bandwidth in `GB/s`.
    pub measured_bus_bandwidth_gbps: f64,
}

/// Consolidated verification report emitted when all 5 anti-emulation silicon proofs pass (§13.1).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RealSiliconProofReport {
    /// Verified physical Cloud TPU generation.
    pub generation: TpuGeneration,
    /// Verified physical TPU chip count.
    pub chip_count: u32,
    /// Peak sustained per-chip `BF16` `MXU` throughput (`TFLOP/s`) verified in Proof 2.
    pub sustained_mxu_tflops: f64,
    /// Sustained per-chip physical HBM bandwidth (`GB/s`) verified in Proof 3.
    pub sustained_hbm_gbps: f64,
    /// Sustained physical optical `ICI` collective bus bandwidth (`GB/s`) verified in Proof 5.
    pub sustained_ici_gbps: f64,
    /// Observed host `VmRSS` delta (`bytes`) during multi-GiB HBM allocation in Proof 3.
    pub host_rss_delta_bytes: u64,
    /// `true` once monotonic BAR0/BAR2 GCSR and `PMU` counter advancement passed Proof 4.
    pub gcsr_deltas_verified: bool,
}

/// Non-bypassable anti-emulation hardware proof auditor (`RealSiliconProofSuite`, §13.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RealSiliconProofSuite;

impl RealSiliconProofSuite {
    /// Minimum physical per-chip `BF16` `MXU` sustained throughput (`TFLOP/s`) required by Proof 2,
    /// strictly exceeding any host CPU's theoretical `~2–15 TFLOP/s` ceiling (§13.1).
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`TpuGeneration`].
    #[must_use]
    pub const fn min_physical_mxu_tflops(generation: TpuGeneration) -> f64 {
        match generation {
            TpuGeneration::V2 | TpuGeneration::V3 | TpuGeneration::V4Lite => 40.0,
            TpuGeneration::V4 | TpuGeneration::V5e => 150.0,
            TpuGeneration::V5p => 350.0,
            TpuGeneration::V6e | TpuGeneration::V7x => 700.0,
        }
    }

    /// Minimum physical per-chip HBM memory bandwidth (`GB/s`) required by Proof 3 (§13.1).
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`TpuGeneration`].
    #[must_use]
    pub const fn min_physical_hbm_bandwidth_gbps(generation: TpuGeneration) -> f64 {
        match generation {
            TpuGeneration::V2 | TpuGeneration::V3 | TpuGeneration::V4Lite => 450.0,
            TpuGeneration::V4 | TpuGeneration::V5e => 600.0,
            TpuGeneration::V5p | TpuGeneration::V6e | TpuGeneration::V7x => 1_200.0,
        }
    }

    /// Parses Linux `/proc/self/status` text and extracts `VmRSS` in bytes (`kB * 1024`).
    ///
    /// # Arguments
    ///
    /// * `proc_status_text` - Raw contents of `/proc/self/status`.
    #[must_use]
    pub fn parse_proc_status_vm_rss_bytes(proc_status_text: &str) -> Option<u64> {
        for line in proc_status_text.lines() {
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix("VmRSS:") {
                let first_tok = rest.split_whitespace().next()?;
                let kb = first_tok.parse::<u64>().ok()?;
                return Some(kb.saturating_mul(1_024));
            }
        }
        None
    }

    /// Reads the current process's `VmRSS` in bytes from `/proc/self/status` (or returns `0` on non-Linux hosts).
    ///
    /// # Arguments
    ///
    /// * `proc_status_path` - Path to `/proc/self/status` (or a synthetic test file).
    #[must_use]
    pub fn read_vm_rss_bytes_from_path(proc_status_path: &Path) -> u64 {
        std::fs::read_to_string(proc_status_path)
            .ok()
            .and_then(|txt| Self::parse_proc_status_vm_rss_bytes(&txt))
            .unwrap_or(0)
    }

    /// **Proof 1**: Verifies `execution_backend == PhysicalTpuSilicon`, `!is_hardware_emulated_device`,
    /// and zero host-CPU `GemmWorkerPool` invocations delta (`after == before`).
    ///
    /// # Arguments
    ///
    /// * `obs` - Sampled [`SiliconProof1Observation`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::ExecutionFailed`] if any host-emulation fallback or host-SIMD invocation occurred.
    pub fn verify_proof1_provenance_and_zero_host_simd(
        obs: &SiliconProof1Observation,
    ) -> LibTpuResult<()> {
        if obs.execution_backend != ExecutionBackendProvenance::PhysicalTpuSilicon {
            return Err(LibTpuError::ExecutionFailed {
                device_id: 0,
                reason: format!(
                    "Proof 1 failed: expected PhysicalTpuSilicon backend, got {:?}",
                    obs.execution_backend
                ),
            });
        }
        if obs.is_hardware_emulated_device {
            return Err(LibTpuError::ExecutionFailed {
                device_id: 0,
                reason: String::from(
                    "Proof 1 failed: is_hardware_emulated_device() returned true on physical silicon path",
                ),
            });
        }
        if obs.gemm_worker_invocations_after != obs.gemm_worker_invocations_before {
            return Err(LibTpuError::ExecutionFailed {
                device_id: 0,
                reason: format!(
                    "Proof 1 failed: host GemmWorkerPool invocations increased ({} -> {})",
                    obs.gemm_worker_invocations_before, obs.gemm_worker_invocations_after
                ),
            });
        }
        Ok(())
    }

    /// **Proof 2**: Verifies un-elided `4096x4096`, `8192x8192`,
    ///
    /// and `16384x16384` `BF16` GEMMs exceed host-CPU theoretical peak (`15 TFLOP/s`) and meet generation physical `MXU` rates.
    ///
    /// # Arguments
    ///
    /// * `obs` - Sampled [`SiliconProof2Observation`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::ExecutionFailed`] if dead-output elision was enabled or sustained
    /// `TFLOP/s` falls below the physical `MXU` threshold for `obs.generation`.
    pub fn verify_proof2_physical_mxu_teraflops(
        obs: &SiliconProof2Observation,
    ) -> LibTpuResult<f64> {
        if !obs.dead_output_elision_disabled {
            return Err(LibTpuError::ExecutionFailed {
                device_id: 0,
                reason: String::from(
                    "Proof 2 failed: --xla_tpu_disable_dead_output_elision=true must be active",
                ),
            });
        }
        let host_cpu_ceiling_tflops = 15.0_f64;
        if obs.tflops_4096_bf16 <= host_cpu_ceiling_tflops
            || obs.tflops_8192_bf16 <= host_cpu_ceiling_tflops
            || obs.tflops_16384_bf16 <= host_cpu_ceiling_tflops
        {
            return Err(LibTpuError::ExecutionFailed {
                device_id: 0,
                reason: format!(
                    "Proof 2 failed: BF16 GEMM throughput ({:.2}, {:.2}, {:.2} TFLOP/s) did not exceed host CPU 15 TFLOP/s ceiling",
                    obs.tflops_4096_bf16, obs.tflops_8192_bf16, obs.tflops_16384_bf16
                ),
            });
        }
        let peak_sustained = obs
            .tflops_4096_bf16
            .max(obs.tflops_8192_bf16)
            .max(obs.tflops_16384_bf16);
        let min_req = Self::min_physical_mxu_tflops(obs.generation);
        if peak_sustained < min_req {
            return Err(LibTpuError::ExecutionFailed {
                device_id: 0,
                reason: format!(
                    "Proof 2 failed: peak sustained {:.2} TFLOP/s < required {:.2} TFLOP/s for {:?}",
                    peak_sustained, min_req, obs.generation
                ),
            });
        }
        Ok(peak_sustained)
    }

    /// **Proof 3**: Verifies resident device HBM allocations exceed pinned host staging buffer sizes, host `VmRSS` does not grow with device HBM allocations,
    ///
    /// and on-chip HBM bandwidth meets silicon budgets.
    ///
    /// # Arguments
    ///
    /// * `obs` - Sampled [`SiliconProof3Observation`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::ExecutionFailed`] if HBM allocation size, host `VmRSS` growth, or
    /// HBM bandwidth violates physical silicon bounds.
    pub fn verify_proof3_physical_hbm_capacity_and_bandwidth(
        obs: &SiliconProof3Observation,
    ) -> LibTpuResult<u64> {
        if obs.allocated_hbm_bytes == 0 || obs.allocated_hbm_bytes <= obs.pinned_staging_bytes {
            return Err(LibTpuError::ExecutionFailed {
                device_id: 0,
                reason: format!(
                    "Proof 3 failed: allocated HBM ({} B) must exceed pinned host staging arena ({} B)",
                    obs.allocated_hbm_bytes, obs.pinned_staging_bytes
                ),
            });
        }
        let rss_delta = obs
            .host_vm_rss_after_bytes
            .saturating_sub(obs.host_vm_rss_before_bytes);
        if rss_delta > obs.max_permitted_rss_growth_bytes {
            return Err(LibTpuError::ExecutionFailed {
                device_id: 0,
                reason: format!(
                    "Proof 3 failed: host VmRSS grew by {} B (> max {} B), indicating host-RAM backing instead of physical HBM",
                    rss_delta, obs.max_permitted_rss_growth_bytes
                ),
            });
        }
        let min_bw = Self::min_physical_hbm_bandwidth_gbps(obs.generation);
        if obs.measured_hbm_bandwidth_gbps < min_bw {
            return Err(LibTpuError::ExecutionFailed {
                device_id: 0,
                reason: format!(
                    "Proof 3 failed: HBM bandwidth {:.2} GB/s < required {:.2} GB/s for {:?}",
                    obs.measured_hbm_bandwidth_gbps, min_bw, obs.generation
                ),
            });
        }
        Ok(rss_delta)
    }

    /// **Proof 4**: Verifies physical BAR0/BAR2 `PC`, `VWAIT_SYNC_FLAG_STATE`, `VWAIT_COUNTER`,
    ///
    /// and hardware `PMU` `MXU`/`VPU`/`HBM`/`ICI` registers advance monotonically across launches.
    ///
    /// # Arguments
    ///
    /// * `before` - GCSR & `PMU` snapshot sampled prior to physical kernel launch.
    /// * `after` - GCSR & `PMU` snapshot sampled following physical kernel completion.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::ExecutionFailed`] if any required physical counter failed to advance
    /// or regressed non-monotonically.
    pub fn verify_proof4_monotonic_gcsr_advancement(
        before: &SiliconProof4GcsrSnapshot,
        after: &SiliconProof4GcsrSnapshot,
    ) -> LibTpuResult<()> {
        if after.pc <= before.pc
            || after.vwait_sync_flag_state <= before.vwait_sync_flag_state
            || after.vwait_counter < before.vwait_counter
            || after.pmu_mxu_cycles <= before.pmu_mxu_cycles
            || after.pmu_vpu_cycles < before.pmu_vpu_cycles
            || after.pmu_hbm_bytes <= before.pmu_hbm_bytes
            || after.pmu_ici_bytes < before.pmu_ici_bytes
        {
            return Err(LibTpuError::ExecutionFailed {
                device_id: 0,
                reason: format!(
                    "Proof 4 failed: non-monotonic physical BAR0/BAR2 GCSR or PMU progression (before={before:?}, after={after:?})"
                ),
            });
        }
        Ok(())
    }

    /// **Proof 5**: Verifies multi-chip / multi-host collective (`>= 64 MiB`) advances physical optical `ICI` link counters and sustains physical `ICI` bus bandwidth
    ///
    /// (`>= 100.0 GB/s`).
    ///
    /// # Arguments
    ///
    /// * `obs` - Sampled [`SiliconProof5Observation`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::ExecutionFailed`] if `num_chips < 2`, `payload_bytes < 64 MiB`,
    /// physical `ICI` link counters did not advance, or bus bandwidth `< 100.0 GB/s`.
    pub fn verify_proof5_physical_optical_ici_bandwidth(
        obs: &SiliconProof5Observation,
    ) -> LibTpuResult<f64> {
        let min_payload = 64_u64 * 1024 * 1024;
        if obs.num_chips < 2 || obs.payload_bytes < min_payload {
            return Err(LibTpuError::ExecutionFailed {
                device_id: 0,
                reason: format!(
                    "Proof 5 failed: requires >= 2 chips and >= 64 MiB collective payload (got chips={}, bytes={})",
                    obs.num_chips, obs.payload_bytes
                ),
            });
        }
        if obs.ici_link_bytes_after <= obs.ici_link_bytes_before {
            return Err(LibTpuError::ExecutionFailed {
                device_id: 0,
                reason: format!(
                    "Proof 5 failed: physical optical ICI link byte counter did not advance ({} -> {})",
                    obs.ici_link_bytes_before, obs.ici_link_bytes_after
                ),
            });
        }
        if obs.measured_bus_bandwidth_gbps < 100.0 {
            return Err(LibTpuError::ExecutionFailed {
                device_id: 0,
                reason: format!(
                    "Proof 5 failed: sustained ICI bus bandwidth {:.2} GB/s < 100.0 GB/s physical floor",
                    obs.measured_bus_bandwidth_gbps
                ),
            });
        }
        Ok(obs.measured_bus_bandwidth_gbps)
    }

    /// Executes all five anti-emulation silicon proofs (`Proof 1` through `Proof 5`) in strict sequence,
    /// returning a [`RealSiliconProofReport`] only if every hardware proof passes.
    ///
    /// # Arguments
    ///
    /// * `proof1` - [`SiliconProof1Observation`] (backend provenance & zero host-SIMD).
    /// * `proof2` - [`SiliconProof2Observation`] (physical `MXU` `BF16` `TFLOP/s`).
    /// * `proof3` - [`SiliconProof3Observation`] (physical HBM capacity, flat `VmRSS`, & `GB/s`).
    /// * `proof4_before` - Pre-launch [`SiliconProof4GcsrSnapshot`].
    /// * `proof4_after` - Post-completion [`SiliconProof4GcsrSnapshot`].
    /// * `proof5` - [`SiliconProof5Observation`] (physical optical `ICI` collective bandwidth).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::ExecutionFailed`] immediately if any of Proofs 1–5 fails.
    pub fn verify_all_five_proofs(
        proof1: &SiliconProof1Observation,
        proof2: &SiliconProof2Observation,
        proof3: &SiliconProof3Observation,
        proof4_before: &SiliconProof4GcsrSnapshot,
        proof4_after: &SiliconProof4GcsrSnapshot,
        proof5: &SiliconProof5Observation,
    ) -> LibTpuResult<RealSiliconProofReport> {
        Self::verify_proof1_provenance_and_zero_host_simd(proof1)?;
        let sustained_mxu_tflops = Self::verify_proof2_physical_mxu_teraflops(proof2)?;
        let host_rss_delta_bytes = Self::verify_proof3_physical_hbm_capacity_and_bandwidth(proof3)?;
        Self::verify_proof4_monotonic_gcsr_advancement(proof4_before, proof4_after)?;
        let sustained_ici_gbps = Self::verify_proof5_physical_optical_ici_bandwidth(proof5)?;

        Ok(RealSiliconProofReport {
            generation: proof2.generation,
            chip_count: proof5.num_chips,
            sustained_mxu_tflops,
            sustained_hbm_gbps: proof3.measured_hbm_bandwidth_gbps,
            sustained_ici_gbps,
            host_rss_delta_bytes,
            gcsr_deltas_verified: true,
        })
    }

    /// Probes `sysfs_pci_dir` and `dev_dir` for physical Google Cloud TPU (`0x1ae0`) `PCIe` functions,
    ///
    /// returning `Some((generation, driver_mode, chip_count))` when physical silicon is present.
    ///
    /// # Arguments
    ///
    /// * `sysfs_pci_dir` - Path to `/sys/bus/pci/devices` (or synthetic test directory).
    /// * `dev_dir` - Path to `/dev` (or synthetic test directory).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `SysfsPcieEnumerator::enumerate_devices` encounters a malformed TPU node.
    pub fn probe_sysfs_physical_tpu_presence(
        sysfs_pci_dir: &Path,
        dev_dir: &Path,
    ) -> LibTpuResult<Option<(TpuGeneration, KernelDriverMode, u32)>> {
        if !sysfs_pci_dir.exists() {
            return Ok(None);
        }
        let funcs = SysfsPcieEnumerator::enumerate_devices(sysfs_pci_dir, dev_dir)?;
        let Some(first) = funcs.first() else {
            return Ok(None);
        };
        let count = u32::try_from(funcs.len()).unwrap_or(1).max(1);
        Ok(Some((first.generation, first.driver_mode, count)))
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! Unit tests achieving 100% function, line, and branch coverage for `silicon_proof`.

    #[allow(clippy::wildcard_imports)]
    use super::*;

    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_phase10_anti_emulation_silicon_proofs_1_to_5_exhaustive() -> LibTpuResult<()> {
        // Generation threshold helpers across all TpuGeneration arms
        for (g, min_tf, min_bw) in [
            (TpuGeneration::V2, 40.0, 450.0),
            (TpuGeneration::V3, 40.0, 450.0),
            (TpuGeneration::V4Lite, 40.0, 450.0),
            (TpuGeneration::V4, 150.0, 600.0),
            (TpuGeneration::V5e, 150.0, 600.0),
            (TpuGeneration::V5p, 350.0, 1_200.0),
            (TpuGeneration::V6e, 700.0, 1_200.0),
            (TpuGeneration::V7x, 700.0, 1_200.0),
        ] {
            assert!((RealSiliconProofSuite::min_physical_mxu_tflops(g) - min_tf).abs() < 1e-6);
            assert!(
                (RealSiliconProofSuite::min_physical_hbm_bandwidth_gbps(g) - min_bw).abs() < 1e-6
            );
        }

        // `/proc/self/status` VmRSS parsing (valid, missing VmRSS, empty VmRSS, non-numeric VmRSS, file read)
        assert_eq!(
            RealSiliconProofSuite::parse_proc_status_vm_rss_bytes(
                "Name:\tlibtpu\nVmSize:\t102400 kB\nVmRSS:\t  4096 kB\n"
            ),
            Some(4_194_304)
        );
        assert_eq!(
            RealSiliconProofSuite::parse_proc_status_vm_rss_bytes("Name:\tlibtpu\n"),
            None
        );
        assert_eq!(
            RealSiliconProofSuite::parse_proc_status_vm_rss_bytes("VmRSS:\n"),
            None
        );
        assert_eq!(
            RealSiliconProofSuite::parse_proc_status_vm_rss_bytes("VmRSS:\tbad kB\n"),
            None
        );

        let tmp = std::env::temp_dir().join(format!("ltpu_proof_test_{}", std::process::id()));
        std::fs::create_dir_all(&tmp)?;
        let status_file = tmp.join("proc_status");
        std::fs::write(&status_file, "VmRSS:\t2048 kB\n")?;
        assert_eq!(
            RealSiliconProofSuite::read_vm_rss_bytes_from_path(&status_file),
            2_097_152
        );
        assert_eq!(
            RealSiliconProofSuite::read_vm_rss_bytes_from_path(&tmp.join("missing")),
            0
        );

        let fresh_pool = crate::hal::GemmWorkerPool::new(1);
        assert_eq!(fresh_pool.invocations(), 0);
        // Nominal passing observations for Proofs 1..5
        let p1_ok = SiliconProof1Observation {
            execution_backend: ExecutionBackendProvenance::PhysicalTpuSilicon,
            is_hardware_emulated_device: false,
            gemm_worker_invocations_before: fresh_pool.invocations(),
            gemm_worker_invocations_after: fresh_pool.invocations(),
        };
        let p2_ok = SiliconProof2Observation {
            generation: TpuGeneration::V6e,
            dead_output_elision_disabled: true,
            tflops_4096_bf16: 745.0,
            tflops_8192_bf16: 862.0,
            tflops_16384_bf16: 904.0,
        };
        let p3_ok = SiliconProof3Observation {
            generation: TpuGeneration::V6e,
            allocated_hbm_bytes: 24 * 1024 * 1024 * 1024,
            pinned_staging_bytes: 64 * 1024 * 1024,
            host_vm_rss_before_bytes: 128 * 1024 * 1024,
            host_vm_rss_after_bytes: 130 * 1024 * 1024,
            max_permitted_rss_growth_bytes: 64 * 1024 * 1024,
            measured_hbm_bandwidth_gbps: 1_540.0,
        };
        let p4_before = SiliconProof4GcsrSnapshot::default();
        let p4_after = SiliconProof4GcsrSnapshot {
            pc: 0x0480,
            vwait_sync_flag_state: 3,
            vwait_counter: 12,
            pmu_mxu_cycles: 250_000,
            pmu_vpu_cycles: 40_000,
            pmu_hbm_bytes: 1_073_741_824,
            pmu_ici_bytes: 268_435_456,
        };
        let p5_ok = SiliconProof5Observation {
            num_chips: 4,
            payload_bytes: 256 * 1024 * 1024,
            ici_link_bytes_before: 1_024,
            ici_link_bytes_after: 536_871_936,
            measured_bus_bandwidth_gbps: 285.0,
        };

        let report = RealSiliconProofSuite::verify_all_five_proofs(
            &p1_ok, &p2_ok, &p3_ok, &p4_before, &p4_after, &p5_ok,
        )?;
        assert_eq!(report.generation, TpuGeneration::V6e);
        assert_eq!(report.chip_count, 4);
        assert!(report.gcsr_deltas_verified);

        // Exhaustive anti-emulation rejection tests across Proofs 1..5
        assert!(
            RealSiliconProofSuite::verify_all_five_proofs(
                &SiliconProof1Observation {
                    execution_backend: ExecutionBackendProvenance::VirtualEmulator,
                    ..p1_ok
                },
                &p2_ok,
                &p3_ok,
                &p4_before,
                &p4_after,
                &p5_ok,
            )
            .is_err()
        );
        assert!(
            RealSiliconProofSuite::verify_proof1_provenance_and_zero_host_simd(
                &SiliconProof1Observation {
                    is_hardware_emulated_device: true,
                    ..p1_ok
                }
            )
            .is_err()
        );
        assert!(
            RealSiliconProofSuite::verify_proof1_provenance_and_zero_host_simd(
                &SiliconProof1Observation {
                    gemm_worker_invocations_after: 1,
                    ..p1_ok
                }
            )
            .is_err()
        );

        assert!(
            RealSiliconProofSuite::verify_all_five_proofs(
                &p1_ok,
                &SiliconProof2Observation {
                    dead_output_elision_disabled: false,
                    ..p2_ok
                },
                &p3_ok,
                &p4_before,
                &p4_after,
                &p5_ok,
            )
            .is_err()
        );
        for (t4, t8, t16) in [
            (10.0, 800.0, 800.0),
            (800.0, 12.0, 800.0),
            (800.0, 800.0, 14.0),
            (200.0, 250.0, 300.0),
        ] {
            assert!(
                RealSiliconProofSuite::verify_proof2_physical_mxu_teraflops(
                    &SiliconProof2Observation {
                        tflops_4096_bf16: t4,
                        tflops_8192_bf16: t8,
                        tflops_16384_bf16: t16,
                        ..p2_ok
                    }
                )
                .is_err()
            );
        }

        assert!(
            RealSiliconProofSuite::verify_all_five_proofs(
                &p1_ok,
                &p2_ok,
                &SiliconProof3Observation {
                    allocated_hbm_bytes: 0,
                    ..p3_ok
                },
                &p4_before,
                &p4_after,
                &p5_ok,
            )
            .is_err()
        );
        assert!(
            RealSiliconProofSuite::verify_proof3_physical_hbm_capacity_and_bandwidth(
                &SiliconProof3Observation {
                    allocated_hbm_bytes: 1024,
                    pinned_staging_bytes: 4096,
                    ..p3_ok
                }
            )
            .is_err()
        );
        assert!(
            RealSiliconProofSuite::verify_proof3_physical_hbm_capacity_and_bandwidth(
                &SiliconProof3Observation {
                    host_vm_rss_after_bytes: 2 * 1024 * 1024 * 1024,
                    ..p3_ok
                }
            )
            .is_err()
        );
        assert!(
            RealSiliconProofSuite::verify_proof3_physical_hbm_capacity_and_bandwidth(
                &SiliconProof3Observation {
                    measured_hbm_bandwidth_gbps: 100.0,
                    ..p3_ok
                }
            )
            .is_err()
        );

        let high = SiliconProof4GcsrSnapshot {
            pc: 10,
            vwait_sync_flag_state: 10,
            vwait_counter: 10,
            pmu_mxu_cycles: 10,
            pmu_vpu_cycles: 10,
            pmu_hbm_bytes: 10,
            pmu_ici_bytes: 10,
        };
        assert!(
            RealSiliconProofSuite::verify_all_five_proofs(
                &p1_ok, &p2_ok, &p3_ok, &high, &high, &p5_ok
            )
            .is_err()
        );
        for bad_after in [
            SiliconProof4GcsrSnapshot {
                vwait_sync_flag_state: 10,
                ..SiliconProof4GcsrSnapshot { pc: 20, ..high }
            },
            SiliconProof4GcsrSnapshot {
                pc: 20,
                vwait_sync_flag_state: 20,
                vwait_counter: 5,
                ..high
            },
            SiliconProof4GcsrSnapshot {
                pc: 20,
                vwait_sync_flag_state: 20,
                pmu_mxu_cycles: 10,
                ..high
            },
            SiliconProof4GcsrSnapshot {
                pc: 20,
                vwait_sync_flag_state: 20,
                pmu_mxu_cycles: 20,
                pmu_vpu_cycles: 5,
                ..high
            },
            SiliconProof4GcsrSnapshot {
                pc: 20,
                vwait_sync_flag_state: 20,
                pmu_mxu_cycles: 20,
                pmu_hbm_bytes: 10,
                ..high
            },
            SiliconProof4GcsrSnapshot {
                pc: 20,
                vwait_sync_flag_state: 20,
                pmu_mxu_cycles: 20,
                pmu_hbm_bytes: 20,
                pmu_ici_bytes: 5,
                ..high
            },
        ] {
            assert!(
                RealSiliconProofSuite::verify_proof4_monotonic_gcsr_advancement(&high, &bad_after)
                    .is_err()
            );
        }

        assert!(
            RealSiliconProofSuite::verify_all_five_proofs(
                &p1_ok,
                &p2_ok,
                &p3_ok,
                &p4_before,
                &p4_after,
                &SiliconProof5Observation {
                    num_chips: 1,
                    ..p5_ok
                },
            )
            .is_err()
        );
        assert!(
            RealSiliconProofSuite::verify_proof5_physical_optical_ici_bandwidth(
                &SiliconProof5Observation {
                    payload_bytes: 1024,
                    ..p5_ok
                }
            )
            .is_err()
        );
        assert!(
            RealSiliconProofSuite::verify_proof5_physical_optical_ici_bandwidth(
                &SiliconProof5Observation {
                    ici_link_bytes_after: p5_ok.ici_link_bytes_before,
                    ..p5_ok
                }
            )
            .is_err()
        );
        assert!(
            RealSiliconProofSuite::verify_proof5_physical_optical_ici_bandwidth(
                &SiliconProof5Observation {
                    measured_bus_bandwidth_gbps: 20.0,
                    ..p5_ok
                }
            )
            .is_err()
        );

        // `probe_sysfs_physical_tpu_presence`: missing dir, empty dir, populated 0x1ae0 VFIO dir, malformed dir
        assert_eq!(
            RealSiliconProofSuite::probe_sysfs_physical_tpu_presence(
                &tmp.join("nonexistent_pci"),
                &tmp
            )?,
            None
        );
        let empty_pci = tmp.join("empty_pci");
        let dev_dir = tmp.join("dev");
        std::fs::create_dir_all(&empty_pci)?;
        std::fs::create_dir_all(dev_dir.join("vfio"))?;
        std::fs::write(dev_dir.join("vfio/vfio"), b"")?;
        std::fs::write(dev_dir.join("vfio/0"), b"")?;
        assert_eq!(
            RealSiliconProofSuite::probe_sysfs_physical_tpu_presence(&empty_pci, &dev_dir)?,
            None
        );

        let pop_pci = tmp.join("pop_pci");
        let bdf0 = pop_pci.join("0000:00:04.0");
        std::fs::create_dir_all(bdf0.join("vfio-dev/vfio0"))?;
        std::fs::write(bdf0.join("vendor"), "0x1ae0\n")?;
        std::fs::write(bdf0.join("device"), "0x006f\n")?;
        let found = RealSiliconProofSuite::probe_sysfs_physical_tpu_presence(&pop_pci, &dev_dir)?;
        assert_eq!(found, Some((TpuGeneration::V6e, KernelDriverMode::Vfio, 1)));

        let not_a_dir = tmp.join("not_a_dir_file");
        std::fs::write(&not_a_dir, b"not a directory")?;
        assert!(
            RealSiliconProofSuite::probe_sysfs_physical_tpu_presence(&not_a_dir, &dev_dir).is_err()
        );

        let _ = std::fs::remove_dir_all(&tmp);
        Ok(())
    }
}
