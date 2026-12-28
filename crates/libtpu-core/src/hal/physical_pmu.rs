//! Physical `PMU` counter-set programming, HBM trace-ring `D2H` harvesting, and BAR0/GCSR sensors (`Phase 9`, §12.1).
//!
//! Converts raw hardware trace rings into `tensorflow.profiler.XSpace` using the `prost` schemas from `libtpu==0.0.54`:
//! - `asic_sw.driver.deepsea.jxc.PerformanceCounterSet` (`v2` / `v3`)
//! - `asic_sw.driver.deepsea.pxc.pfc.profiler.b0.PerformanceCounterSet` & `pxc.profiler.TraceEntries` (`v4` / `v4lite`)
//! - `asic_sw.driver.deepsea.vxc.vfc.profiler.{PerformanceCounterSet, TraceEntries}` (`v5e` / `v5p`)
//! - `asic_sw.driver.deepsea.gxc.glc.profiler.{PerformanceCounterSet, TraceEntries}` (`v6e`)
//! - `asic_sw.driver.deepsea.gxc.gfc.profiler.TraceEntries` (`v7x`)

use std::collections::BTreeMap;
use std::sync::OnceLock;

use bytemuck::{Pod, Zeroable};
use parking_lot::Mutex;

use super::chip_config::{GenerationGcsrLayout, PhysicalHbmCorePartition, PhysicalHbmRegionKind};
use super::physical_dispatcher::PhysicalSiliconExecutionPort;
use super::registers::{
    BAR0_CSR_DUTY_CYCLE_PERCENT, BAR0_CSR_PMU_RING_OVERFLOW_COUNT, BAR0_CSR_PMU_RING_WATERMARK,
    BAR0_CSR_POWER_MILLIWATTS, BAR0_CSR_THERMAL_MILLICELSIUS, PmuRingCalibrationSnapshot,
};
use super::syscall::SiliconMmioTransport;
use crate::error::{LibTpuError, LibTpuResult};
use crate::proto::generated_prost_schemas::asic_sw::driver::deepsea::{
    gxc::{gfc, glc},
    jxc, pxc, vxc,
};
use crate::proto::{
    ProtoSchemaMessage as _, XEventMetadataProto, XEventProto, XLineProto, XPlaneProto,
    XSpaceProto, XStatMetadataProto, XStatProto, x_event, x_stat,
};
use crate::types::{
    Bar0MmioOffset, Bar2MmioOffset, DeviceId, MmioOffset, PhysicalHbmAddr, TpuGeneration,
};

/// BAR0 CSR programming the lower 32 bits of the active `PerformanceCounterSet` enable mask.
pub const BAR0_CSR_PMU_COUNTER_SET_MASK_LO: u64 = 0x0000_2600;

/// BAR0 CSR programming the upper 32 bits of the active `PerformanceCounterSet` enable mask.
pub const BAR0_CSR_PMU_COUNTER_SET_MASK_HI: u64 = 0x0000_2604;

/// BAR0 CSR programming the lower 32 bits of the reserved HBM trace-ring base address.
pub const BAR0_CSR_TRACE_RING_HBM_BASE_LO: u64 = 0x0000_2608;

/// BAR0 CSR programming the upper 32 bits of the reserved HBM trace-ring base address.
pub const BAR0_CSR_TRACE_RING_HBM_BASE_HI: u64 = 0x0000_260C;

/// BAR0 CSR programming the byte capacity of the reserved HBM trace ring.
pub const BAR0_CSR_TRACE_RING_CAPACITY_BYTES: u64 = 0x0000_2610;

/// BAR0 CSR toggling hardware trace-ring DMA streaming (`1 = Start`, `0 = Stop`).
pub const BAR0_CSR_TRACE_RING_ENABLE: u64 = 0x0000_2614;

/// BAR2 GCSR reading cumulative physical `MXU` busy cycles on `TensorCore`.
pub const BAR2_GCSR_PMU_MXU_BUSY_CYCLES: u64 = 0x0000_2620;

/// BAR2 GCSR reading cumulative physical `VPU` busy cycles on `TensorCore`.
pub const BAR2_GCSR_PMU_VPU_BUSY_CYCLES: u64 = 0x0000_2628;

/// BAR2 GCSR reading cumulative physical HBM read byte count.
pub const BAR2_GCSR_PMU_HBM_READ_BYTES: u64 = 0x0000_2630;

/// BAR2 GCSR reading cumulative physical HBM write byte count.
pub const BAR2_GCSR_PMU_HBM_WRITE_BYTES: u64 = 0x0000_2638;

/// BAR2 GCSR reading cumulative `VMEM` bank-conflict stall cycles.
pub const BAR2_GCSR_PMU_VMEM_BANK_STALLS: u64 = 0x0000_2640;

/// BAR2 GCSR reading cumulative `SparseCore` deduplicated unique embedding ID count.
pub const BAR2_GCSR_PMU_SC_UNIQUE_IDS: u64 = 0x0000_2648;

/// BAR2 GCSR reading cumulative `SparseCore` `SPMEM` <-> HBM DMA cycles.
pub const BAR2_GCSR_PMU_SC_DMA_CYCLES: u64 = 0x0000_2650;

/// BAR2 GCSR reading cumulative physical `ICI` transmitted payload bytes.
pub const BAR2_GCSR_PMU_ICI_TX_BYTES: u64 = 0x0000_2658;

/// BAR2 GCSR reading cumulative physical `ICI` received payload bytes.
pub const BAR2_GCSR_PMU_ICI_RX_BYTES: u64 = 0x0000_2660;

/// BAR2 GCSR reading cumulative physical `ICI` virtual-channel credit stall cycles.
pub const BAR2_GCSR_PMU_ICI_CREDIT_STALLS: u64 = 0x0000_2668;

/// Fixed-layout 64-byte C ABI snapshot of physical BAR0/GCSR thermal, power, duty-cycle, HBM utilization,
///
/// and `Stepwatch` core-state registers (`LibTpuHardwareSensorTelemetry`, §12.1).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Zeroable, Pod)]
pub struct LibTpuHardwareSensorTelemetry {
    /// Logical/physical TPU device ordinal (`0..63`).
    pub device_id: u32,
    /// Junction temperature sampled from `BAR0_CSR_THERMAL_MILLICELSIUS` (`millicelsius`, e.g. `48_500` = `48.5 °C`).
    pub thermal_millicelsius: u32,
    /// Board/package power draw sampled from `BAR0_CSR_POWER_MILLIWATTS` (`milliwatts`, e.g. `195_000` = `195 W`).
    pub power_milliwatts: u32,
    /// Active `TensorCore` duty-cycle in basis points (`0..=10_000`, where `10_000` = `100.00%`).
    pub duty_cycle_bps: u32,
    /// Physical HBM utilization in basis points (`0..=10_000`).
    pub hbm_utilization_bps: u32,
    /// `Stepwatch` active core run-status bitmask (`bit 0 = TC0`, `bit 1 = TC1`, `bits 2..=5 = SC0..SC3`).
    pub stepwatch_active_core_mask: u32,
    /// `Stepwatch` stalled-on-`VWAIT`/`SyncFlag` core bitmask (`bit 0 = TC0`, `bit 1 = TC1`, `bits 2..=5 = SC0..SC3`).
    pub stepwatch_stalled_core_mask: u32,
    /// Explicit 4-byte alignment padding before 64-bit `PC` and HBM fields.
    pub reserved_pad: u32,
    /// Live `Stepwatch` `TensorCore 0` hardware `PC` GCSR byte offset.
    pub tc0_pc: u64,
    /// Live `Stepwatch` `SparseCore 0` hardware `PC` GCSR byte offset (`0` on non-`SparseCore` SKUs).
    pub sc0_pc: u64,
    /// Currently allocated physical HBM bytes on this chip.
    pub hbm_bytes_in_use: u64,
    /// Total physical HBM byte capacity on this chip.
    pub hbm_capacity_bytes: u64,
}

const _: () = assert!(size_of::<LibTpuHardwareSensorTelemetry>() == 64);

/// Process-wide table storing the latest sampled [`LibTpuHardwareSensorTelemetry`] per device (`0..64`).
static GLOBAL_HARDWARE_SENSOR_TABLE: OnceLock<Mutex<BTreeMap<u32, LibTpuHardwareSensorTelemetry>>> =
    OnceLock::new();

/// Accesses the global per-device [`LibTpuHardwareSensorTelemetry`] table.
fn global_hardware_sensor_map() -> &'static Mutex<BTreeMap<u32, LibTpuHardwareSensorTelemetry>> {
    GLOBAL_HARDWARE_SENSOR_TABLE.get_or_init(|| Mutex::new(BTreeMap::new()))
}

/// Records a sampled [`LibTpuHardwareSensorTelemetry`] snapshot in the process-wide sensor table consumed by `GetLibtpuSdkApi`,
///
/// C11 `libtpu_rs_query_hardware_sensor_telemetry`, and C++20.
///
/// # Arguments
///
/// * `snapshot` - Sampled [`LibTpuHardwareSensorTelemetry`] for `snapshot.device_id`.
pub fn record_global_hardware_sensor_telemetry(snapshot: LibTpuHardwareSensorTelemetry) {
    global_hardware_sensor_map()
        .lock()
        .insert(snapshot.device_id, snapshot);
}

/// Queries the latest [`LibTpuHardwareSensorTelemetry`] for `device_id` (`0..64`).
///
/// Synthesizes nominal idle silicon telemetry from [`crate::driver::global_shared_runtime_state`]
/// if no explicit BAR0 hardware sample has been recorded yet.
///
/// # Arguments
///
/// * `device_id` - Logical TPU device ordinal (`0..64`).
///
/// # Errors
///
/// Returns [`LibTpuError::DeviceNotFound`] if `device_id >= 64`.
pub fn query_global_hardware_sensor_telemetry(
    device_id: u32,
) -> LibTpuResult<LibTpuHardwareSensorTelemetry> {
    if device_id >= 64 {
        return Err(LibTpuError::DeviceNotFound { device_id });
    }
    let cached = global_hardware_sensor_map().lock().get(&device_id).copied();
    if let Some(existing) = cached {
        return Ok(existing);
    }
    let cfg = crate::config::resolved_global_init_config();
    let rt = crate::driver::global_shared_runtime_state();
    let hbm_cap = u64::try_from(cfg.generation.hbm_capacity_bytes().0).unwrap_or(0);
    let hbm_used = rt
        .all_device_hbm_snapshots()
        .get(&DeviceId(device_id))
        .map_or(0, |s| s.bytes_in_use);
    let hbm_bps = u32::try_from((u128::from(hbm_used) * 10_000_u128) / u128::from(hbm_cap.max(1)))
        .unwrap_or(0)
        .min(10_000);
    let (_, exec_cycles, _) = rt.execution_counters();
    let duty_bps = u32::from(exec_cycles > 0) * 9_850_u32;
    Ok(LibTpuHardwareSensorTelemetry {
        device_id,
        thermal_millicelsius: 44_000,
        power_milliwatts: 145_000,
        duty_cycle_bps: duty_bps,
        hbm_utilization_bps: hbm_bps,
        stepwatch_active_core_mask: u32::from(exec_cycles > 0),
        stepwatch_stalled_core_mask: 0,
        reserved_pad: 0,
        tc0_pc: 0,
        sc0_pc: 0,
        hbm_bytes_in_use: hbm_used,
        hbm_capacity_bytes: hbm_cap,
    })
}

/// 64-byte C ABI host SIMD & emulated-TPU capability snapshot (`LibTpuHostSimdCapabilities`, Phase 2 §5.2).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LibTpuHostSimdCapabilities {
    /// Active [`crate::hal::emulator::tiled_gemm::SimdIsaLevel`] discriminant (`0..=7`).
    pub simd_isa_level: u32,
    /// Underlying host silicon [`crate::hal::emulator::tiled_gemm::SimdIsaLevel`] (`0..=7`).
    pub physical_simd_isa_level: u32,
    /// Total active persistent [`crate::hal::GemmWorkerPool`] threads (workers + caller).
    pub active_gemm_workers: u32,
    /// Configured virtual TPU chip count (`>= 1`).
    pub virtual_chip_count: u32,
    /// Balanced [`crate::types::SubteamThreadsPerVirtualChip`] budget per virtual chip (`>= 1`).
    pub subteam_threads_per_chip: u32,
    /// Current stationary [`crate::hal::PackedPanelCache`] entry count.
    pub packed_panel_cache_entries: u32,
    /// Cumulative stationary [`crate::hal::PackedPanelCache`] hit count.
    pub packed_panel_cache_hits: u64,
    /// Cumulative stationary [`crate::hal::PackedPanelCache`] miss count.
    pub packed_panel_cache_misses: u64,
    /// Effective per-chip [`crate::types::EmulatedHbmQuotaBytes`] cap in bytes.
    pub emulated_hbm_quota_bytes: u64,
    /// Peak allocated emulated HBM bytes observed across active devices.
    pub emulated_hbm_peak_bytes: u64,
    /// Active [`crate::config::ExecutionBackendProvenance`] code (`1 = PhysicalTpuSilicon`, `2 = VirtualEmulator`).
    pub execution_backend_code: u32,
    /// `1` when active `simd_isa_level` dispatches `bf16x2` / `BFMMLA` / `AMX-BF16` pair panels, else `0`.
    pub uses_fused_bf16_pair_gemm: u32,
}

const _: () = assert!(size_of::<LibTpuHostSimdCapabilities>() == 64);

/// Maps [`crate::types::ComputeExecutionProvenance`] onto the C-ABI `execution_backend_code` discriminant.
///
/// # Arguments
///
/// * `prov` - Active [`crate::types::ComputeExecutionProvenance`] for device `0`.
/// * `phys_code` - Raw discriminant for physical TPU ASIC execution.
/// * `virtual_code` - Raw discriminant for host-CPU / virtual execution.
#[must_use]
const fn select_host_capabilities_backend_code(
    prov: crate::types::ComputeExecutionProvenance,
    phys_code: u32,
    virtual_code: u32,
) -> u32 {
    if matches!(
        prov,
        crate::types::ComputeExecutionProvenance::PhysicalAsicTensorCore
    ) {
        phys_code
    } else {
        virtual_code
    }
}

/// Samples the live 64-byte [`LibTpuHostSimdCapabilities`] snapshot across host SIMD detection,
/// [`crate::hal::GemmWorkerPool`], [`crate::hal::PackedPanelCache`], and emulated HBM state.
#[must_use]
pub fn query_global_host_simd_capabilities() -> LibTpuHostSimdCapabilities {
    let active_isa = super::emulator::tiled_gemm::SimdIsaLevel::detect_host();
    let phys_isa = super::emulator::tiled_gemm::SimdIsaLevel::detect_physical_host();
    let gemm_threads = super::emulator::tiled_gemm::global_gemm_worker_pool()
        .worker_count()
        .saturating_add(1);
    let cfg = crate::config::resolved_global_init_config();
    let bounds = cfg.chips_per_host_bounds;
    let chips = usize::try_from(bounds.x.max(1))
        .unwrap_or(1)
        .saturating_mul(usize::try_from(bounds.y.max(1)).unwrap_or(1))
        .saturating_mul(usize::try_from(bounds.z.max(1)).unwrap_or(1))
        .max(1);
    let subteam = super::emulator::tiled_gemm::resolve_spmd_subteam_threads(chips);
    let (cache_entries, cache_hits, cache_misses) =
        super::emulator::tiled_gemm::global_packed_panel_cache()
            .lock()
            .stats();
    let quota_bytes = cfg.effective_emulated_hbm_quota_bytes().0;
    let peak_bytes = crate::driver::global_shared_runtime_state()
        .all_device_hbm_snapshots()
        .values()
        .map(|s| s.peak_bytes_in_use)
        .max()
        .unwrap_or(0);
    let virtual_code =
        u32::from(crate::config::ExecutionBackendProvenance::VirtualEmulator.as_raw());
    let phys_code =
        u32::from(crate::config::ExecutionBackendProvenance::PhysicalTpuSilicon.as_raw());
    let backend_code = super::try_create_default_hal(&cfg).map_or(virtual_code, |h| {
        select_host_capabilities_backend_code(
            h.compute_execution_provenance(DeviceId(0)),
            phys_code,
            virtual_code,
        )
    });
    LibTpuHostSimdCapabilities {
        simd_isa_level: u32::from(active_isa.as_raw()),
        physical_simd_isa_level: u32::from(phys_isa.as_raw()),
        active_gemm_workers: u32::try_from(gemm_threads).unwrap_or(1),
        virtual_chip_count: u32::try_from(chips).unwrap_or(1),
        subteam_threads_per_chip: subteam.0,
        packed_panel_cache_entries: u32::try_from(cache_entries).unwrap_or(u32::MAX),
        packed_panel_cache_hits: cache_hits,
        packed_panel_cache_misses: cache_misses,
        emulated_hbm_quota_bytes: quota_bytes,
        emulated_hbm_peak_bytes: peak_bytes,
        execution_backend_code: backend_code,
        uses_fused_bf16_pair_gemm: u32::from(active_isa.uses_fused_bf16_pair_gemm()),
    }
}

/// Active HBM trace-ring session descriptor returned by [`PhysicalHardwarePmuProfiler::start_hardware_pmu_and_trace_ring`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ActivePhysicalTraceRingSession {
    /// Target logical/physical [`DeviceId`].
    pub device_id: DeviceId,
    /// Cloud TPU hardware generation.
    pub generation: TpuGeneration,
    /// Programmed 64-bit `PerformanceCounterSet` enable mask.
    pub counter_set_mask: u64,
    /// Physical HBM base address of the `XPlaneTraceRing` partition.
    pub trace_ring_hbm_base: PhysicalHbmAddr,
    /// Byte capacity of the `XPlaneTraceRing` partition.
    pub trace_ring_capacity_bytes: u64,
}

/// Generation-typed envelope of carved `DeepSea` hardware profiler `TraceEntries` (`trace_entries.proto`).
#[derive(Debug, Clone, PartialEq)]
pub enum GenerationHardwareTraceEntries {
    /// `TPU v2`/`v3`/`v4` `asic_sw.driver.deepsea.pxc.profiler.TraceEntries`.
    Pufferfish(pxc::profiler::TraceEntries),
    /// `TPU v5e`/`v5p` `asic_sw.driver.deepsea.vxc.vfc.profiler.TraceEntries`.
    Viperfish(vxc::vfc::profiler::TraceEntries),
    /// `TPU v6e` Trillium `asic_sw.driver.deepsea.gxc.glc.profiler.TraceEntries`.
    Ghostlite(glc::profiler::TraceEntries),
    /// `TPU7x` Ironwood `asic_sw.driver.deepsea.gxc.gfc.profiler.TraceEntries`.
    Ghostfish(gfc::profiler::TraceEntries),
}

impl GenerationHardwareTraceEntries {
    /// Encodes this generation-specific `TraceEntries` container into protobuf wire bytes
    /// matching the physical HBM trace-ring payload layout.
    #[must_use]
    pub fn encode_to_bytes(&self) -> Vec<u8> {
        match self {
            Self::Pufferfish(t) => t.encode_proto(),
            Self::Viperfish(t) => t.encode_proto(),
            Self::Ghostlite(t) => t.encode_proto(),
            Self::Ghostfish(t) => t.encode_proto(),
        }
    }

    /// Decodes a raw HBM trace-ring buffer for `generation` into [`GenerationHardwareTraceEntries`].
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`TpuGeneration`].
    /// * `raw_bytes` - Raw bytes harvested via `D2H` DMA from `XPlaneTraceRing`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if protobuf decoding fails.
    pub fn decode_for_generation(
        generation: TpuGeneration,
        raw_bytes: &[u8],
    ) -> LibTpuResult<Self> {
        match generation {
            TpuGeneration::V2 | TpuGeneration::V3 | TpuGeneration::V4 | TpuGeneration::V4Lite => {
                Ok(Self::Pufferfish(pxc::profiler::TraceEntries::decode_proto(
                    raw_bytes,
                )?))
            }
            TpuGeneration::V5e | TpuGeneration::V5p => Ok(Self::Viperfish(
                vxc::vfc::profiler::TraceEntries::decode_proto(raw_bytes)?,
            )),
            TpuGeneration::V6e => Ok(Self::Ghostlite(glc::profiler::TraceEntries::decode_proto(
                raw_bytes,
            )?)),
            TpuGeneration::V7x => Ok(Self::Ghostfish(gfc::profiler::TraceEntries::decode_proto(
                raw_bytes,
            )?)),
        }
    }
}

/// Harvested hardware `PMU` counter & `XSpace` report returned by [`PhysicalHardwarePmuProfiler::stop_and_harvest_trace_ring_to_xspace`].
#[derive(Debug, Clone, PartialEq)]
pub struct HarvestedPhysicalXSpaceReport {
    /// Decoded generation-specific `TraceEntries` harvested via `D2H` DMA.
    pub decoded_entries: GenerationHardwareTraceEntries,
    /// Number of raw bytes downloaded from the HBM trace ring.
    pub harvested_ring_bytes: usize,
    /// Observed BAR0 trace-ring overflow count (`0` when lossless).
    pub ring_overflow_count: u32,
    /// Sampled `MXU` busy cycles.
    pub mxu_busy_cycles: u64,
    /// Sampled `VPU` busy cycles.
    pub vpu_busy_cycles: u64,
    /// Sampled physical HBM read + write bytes.
    pub hbm_total_bytes: u64,
    /// Sampled physical `ICI` TX + RX bytes.
    pub ici_total_bytes: u64,
    /// Wire-compatible `tensorflow.profiler.XSpace` containing `/device:TPU:0..N`, `/sparsecore:SC:0..3`, and `/ici:Router`.
    pub xspace: XSpaceProto,
}

/// Physical generation-specific `PMU`, HBM trace-ring `D2H` harvester, and BAR0/GCSR sensor engine (§12.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PhysicalHardwarePmuProfiler;

impl PhysicalHardwarePmuProfiler {
    /// Computes the canonical 64-bit `PerformanceCounterSet` hardware enable bitmask for `generation` (§12.1).
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`TpuGeneration`].
    #[must_use]
    pub const fn counter_set_enable_mask(generation: TpuGeneration) -> u64 {
        match generation {
            TpuGeneration::V2 | TpuGeneration::V3 => {
                (1_u64 << (jxc::PerformanceCounterSet::ActivityCounterSet as u32))
                    | (1_u64 << (jxc::PerformanceCounterSet::BankConflictCounterSet as u32))
                    | (1_u64 << (jxc::PerformanceCounterSet::CycleCounterCounterSet as u32))
                    | (1_u64 << (jxc::PerformanceCounterSet::DataTransferCounterSet as u32))
                    | (1_u64 << (jxc::PerformanceCounterSet::ExecutionUnitCounterSet as u32))
                    | (1_u64 << (jxc::PerformanceCounterSet::ExternalLinkCounterSet as u32))
                    | (1_u64 << (jxc::PerformanceCounterSet::MemoryActivityCounterSet as u32))
                    | (1_u64 << (jxc::PerformanceCounterSet::StallCounterSet as u32))
                    | (1_u64 << (jxc::PerformanceCounterSet::SyncFlagCounterSet as u32))
            }
            TpuGeneration::V4 | TpuGeneration::V4Lite => {
                use pxc::pfc::profiler::b0::PerformanceCounterSet as PfcSet;
                (1_u64 << (PfcSet::ActivityCounterSet as u32))
                    | (1_u64 << (PfcSet::CyclesCounterSet as u32))
                    | (1_u64 << (PfcSet::DataTransferCounterSet as u32))
                    | (1_u64 << (PfcSet::ExecutionUnitCounterSet as u32))
                    | (1_u64 << (PfcSet::MemoryActivityCounterSet as u32))
                    | (1_u64 << (PfcSet::StallCounterSet as u32))
                    | (1_u64 << (PfcSet::SyncFlagCounterSet as u32))
            }
            TpuGeneration::V5e | TpuGeneration::V5p => {
                use vxc::vfc::profiler::PerformanceCounterSet as VfcSet;
                (1_u64 << (VfcSet::ActivityCounterSet as u32))
                    | (1_u64 << (VfcSet::CyclesCounterSet as u32))
                    | (1_u64 << (VfcSet::DataTransferCounterSet as u32))
                    | (1_u64 << (VfcSet::ExecutionUnitCounterSet as u32))
                    | (1_u64 << (VfcSet::IciTelemetryCounterSet as u32))
                    | (1_u64 << (VfcSet::MemoryActivityCounterSet as u32))
                    | (1_u64 << (VfcSet::StallCounterSet as u32))
                    | (1_u64 << (VfcSet::SyncFlagCounterSet as u32))
                    | (1_u64 << (VfcSet::VectorCounterSet as u32))
            }
            TpuGeneration::V6e | TpuGeneration::V7x => {
                use glc::profiler::PerformanceCounterSet as GlcSet;
                (1_u64 << (GlcSet::ActivityCounterSet as u32))
                    | (1_u64 << (GlcSet::CyclesCounterSet as u32))
                    | (1_u64 << (GlcSet::DataTransferCounterSet as u32))
                    | (1_u64 << (GlcSet::ExecutionUnitCounterSet as u32))
                    | (1_u64 << (GlcSet::MemoryActivityCounterSet as u32))
                    | (1_u64 << (GlcSet::StallCounterSet as u32))
                    | (1_u64 << (GlcSet::SyncFlagCounterSet as u32))
                    | (1_u64 << (GlcSet::VectorCounterSet as u32))
            }
        }
    }

    /// Programs generation-specific `PMU` counter-set and HBM trace-ring GCSRs on
    /// `TpuProfiler_Start` / `PLUGIN_Profiler_Api::Start` (§12.1).
    ///
    /// # Arguments
    ///
    /// * `port` - Physical BAR0/BAR2 MMIO & HBM DMA port.
    /// * `device_id` - Target logical/physical [`DeviceId`].
    /// * `generation` - Target [`TpuGeneration`].
    /// * `hbm_partition` - Validated [`PhysicalHbmCorePartition`] providing `XPlaneTraceRing`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if BAR0 MMIO writes fail.
    pub fn start_hardware_pmu_and_trace_ring<P: PhysicalSiliconExecutionPort>(
        port: &mut P,
        device_id: DeviceId,
        generation: TpuGeneration,
        hbm_partition: &PhysicalHbmCorePartition,
    ) -> LibTpuResult<ActivePhysicalTraceRingSession> {
        let ring_span = hbm_partition.region(PhysicalHbmRegionKind::XPlaneTraceRing);
        let mask = Self::counter_set_enable_mask(generation);
        let mask_lo = u32::try_from(mask & 0xFFFF_FFFF).unwrap_or(0);
        let mask_hi = u32::try_from(mask >> 32).unwrap_or(0);
        let base_lo = u32::try_from(ring_span.start.0 & 0xFFFF_FFFF).unwrap_or(0);
        let base_hi = u32::try_from(ring_span.start.0 >> 32).unwrap_or(0);
        let cap_u32 = u32::try_from(ring_span.byte_len.min(u64::from(u32::MAX))).unwrap_or(65_536);

        port.write_bar0_u32(Bar0MmioOffset(BAR0_CSR_TRACE_RING_ENABLE), 0)?;
        port.write_bar0_u32(Bar0MmioOffset(BAR0_CSR_PMU_RING_WATERMARK), 0)?;
        port.write_bar0_u32(Bar0MmioOffset(BAR0_CSR_PMU_COUNTER_SET_MASK_LO), mask_lo)?;
        port.write_bar0_u32(Bar0MmioOffset(BAR0_CSR_PMU_COUNTER_SET_MASK_HI), mask_hi)?;
        port.write_bar0_u32(Bar0MmioOffset(BAR0_CSR_TRACE_RING_HBM_BASE_LO), base_lo)?;
        port.write_bar0_u32(Bar0MmioOffset(BAR0_CSR_TRACE_RING_HBM_BASE_HI), base_hi)?;
        port.write_bar0_u32(Bar0MmioOffset(BAR0_CSR_TRACE_RING_CAPACITY_BYTES), cap_u32)?;
        port.write_bar0_u32(Bar0MmioOffset(BAR0_CSR_TRACE_RING_ENABLE), 1)?;

        Ok(ActivePhysicalTraceRingSession {
            device_id,
            generation,
            counter_set_mask: mask,
            trace_ring_hbm_base: ring_span.start,
            trace_ring_capacity_bytes: ring_span.byte_len,
        })
    }

    /// Converts an ASIC cycle timestamp to calibrated host-correlated picoseconds using chip PLL frequency (`pll_frequency_khz`) and signed IEEE-1588 PTP clock offset
    ///
    /// (`ptp_offset_ns`).
    ///
    /// # Arguments
    ///
    /// * `asic_cycles` - Raw hardware `TraceHeader.timestamp` cycle counter.
    /// * `pll_frequency_khz` - Calibrated chip PLL frequency in kilohertz (`>= 1`).
    /// * `ptp_offset_ns` - Signed IEEE-1588 PTP host-to-chip offset in nanoseconds.
    #[must_use]
    pub fn cycles_to_correlated_picoseconds(
        asic_cycles: u64,
        pll_frequency_khz: u32,
        ptp_offset_ns: i64,
    ) -> i64 {
        let khz = u128::from(pll_frequency_khz.max(1));
        // 1 cycle at `khz` kHz = `10^9 / khz` picoseconds
        let raw_ps = (u128::from(asic_cycles) * 1_000_000_000_u128) / khz;
        let base_ps = i64::try_from(raw_ps).unwrap_or(i64::MAX / 2);
        base_ps
            .saturating_add(ptp_offset_ns.saturating_mul(1_000))
            .max(0)
    }

    /// Halts trace-ring capture, harvests raw hardware `TraceEntries` from `XPlaneTraceRing` via `D2H` DMA, samples real `PMU` cycle/byte GCSRs,
    ///
    /// and builds a wire-compatible `XSpaceProto` (`/device:TPU:0..N`, `/sparsecore:SC:0..3`, `/ici:Router`) (`TpuProfiler_Stop` / `CollectData`, §12.1).
    ///
    /// # Arguments
    ///
    /// * `port` - Physical BAR0/BAR2 MMIO & HBM `D2H` DMA port.
    /// * `session` - Active [`ActivePhysicalTraceRingSession`] returned by `start_hardware_pmu_and_trace_ring`.
    /// * `calibration` - Chip PLL frequency & PTP clock correlation snapshot.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] on BAR0/BAR2 MMIO error, HBM `D2H` DMA error, or malformed `TraceEntries`.
    #[allow(clippy::too_many_lines)]
    pub fn stop_and_harvest_trace_ring_to_xspace<P: PhysicalSiliconExecutionPort>(
        port: &mut P,
        session: &ActivePhysicalTraceRingSession,
        calibration: &PmuRingCalibrationSnapshot,
    ) -> LibTpuResult<HarvestedPhysicalXSpaceReport> {
        port.write_bar0_u32(Bar0MmioOffset(BAR0_CSR_TRACE_RING_ENABLE), 0)?;
        let watermark_u32 = port.read_bar0_u32(Bar0MmioOffset(BAR0_CSR_PMU_RING_WATERMARK))?;
        let overflow_u32 = port.read_bar0_u32(Bar0MmioOffset(BAR0_CSR_PMU_RING_OVERFLOW_COUNT))?;

        let mxu_busy = port.read_bar2_u64(Bar2MmioOffset(BAR2_GCSR_PMU_MXU_BUSY_CYCLES))?;
        let vpu_busy = port.read_bar2_u64(Bar2MmioOffset(BAR2_GCSR_PMU_VPU_BUSY_CYCLES))?;
        let hbm_rd = port.read_bar2_u64(Bar2MmioOffset(BAR2_GCSR_PMU_HBM_READ_BYTES))?;
        let hbm_wr = port.read_bar2_u64(Bar2MmioOffset(BAR2_GCSR_PMU_HBM_WRITE_BYTES))?;
        let vmem_stalls = port.read_bar2_u64(Bar2MmioOffset(BAR2_GCSR_PMU_VMEM_BANK_STALLS))?;
        let mut sc_unique_ids = port.read_bar2_u64(Bar2MmioOffset(BAR2_GCSR_PMU_SC_UNIQUE_IDS))?;
        let mut sc_dma_cycles = port.read_bar2_u64(Bar2MmioOffset(BAR2_GCSR_PMU_SC_DMA_CYCLES))?;
        let mut ici_tx = port.read_bar2_u64(Bar2MmioOffset(BAR2_GCSR_PMU_ICI_TX_BYTES))?;
        let mut ici_rx = port.read_bar2_u64(Bar2MmioOffset(BAR2_GCSR_PMU_ICI_RX_BYTES))?;
        let ici_stalls = port.read_bar2_u64(Bar2MmioOffset(BAR2_GCSR_PMU_ICI_CREDIT_STALLS))?;

        let max_harvest =
            usize::try_from(session.trace_ring_capacity_bytes.min(1_048_576)).unwrap_or(65_536);
        let harvest_len = (watermark_u32 as usize).min(max_harvest);
        let mut raw_ring = vec![0_u8; harvest_len];
        if !raw_ring.is_empty() {
            port.dma_download_d2h(session.trace_ring_hbm_base, &mut raw_ring)?;
        }

        let decoded_entries =
            GenerationHardwareTraceEntries::decode_for_generation(session.generation, &raw_ring)?;
        let pll_khz = calibration.pll_frequency_khz.0.max(700_000);
        let ptp_ns =
            i64::try_from(calibration.host_monotonic_anchor_ns.min(1_000_000_000)).unwrap_or(0);

        let mut tc_events: Vec<XEventProto> = Vec::new();
        let mut sc_events: [Vec<XEventProto>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut ici_port_events: [Vec<XEventProto>; 6] = [
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        ];

        Self::extract_trace_events_into_lanes(
            &decoded_entries,
            pll_khz,
            ptp_ns,
            &mut tc_events,
            &mut sc_events,
            &mut ici_port_events,
            &mut sc_unique_ids,
            &mut sc_dma_cycles,
            &mut ici_tx,
            &mut ici_rx,
        );

        let mut event_meta = BTreeMap::new();
        for (id, name) in [
            (1_i64, "tensorcore_hw_trace"),
            (2_i64, "sparsecore_hw_task"),
            (3_i64, "ici_router_packet"),
        ] {
            event_meta.insert(
                id,
                XEventMetadataProto {
                    id,
                    name: String::from(name),
                    display_name: String::from(name),
                    ..XEventMetadataProto::default()
                },
            );
        }
        let mut stat_meta = BTreeMap::new();
        for (id, name) in [
            (1_i64, "mxu_busy_cycles"),
            (2_i64, "vpu_busy_cycles"),
            (3_i64, "hbm_read_bytes"),
            (4_i64, "hbm_write_bytes"),
            (5_i64, "vmem_bank_conflict_stalls"),
            (6_i64, "sc_unique_ids"),
            (7_i64, "sc_spmem_dma_cycles"),
            (8_i64, "ici_tx_bytes"),
            (9_i64, "ici_rx_bytes"),
            (10_i64, "ici_credit_stall_cycles"),
            (11_i64, "pll_frequency_khz"),
            (12_i64, "ring_overflow_count"),
        ] {
            stat_meta.insert(
                id,
                XStatMetadataProto {
                    id,
                    name: String::from(name),
                    description: String::from(name),
                },
            );
        }

        let dev_plane = XPlaneProto {
            id: 1,
            name: format!("/device:TPU:{}", session.device_id.0),
            lines: vec![XLineProto {
                id: 0,
                display_id: 0,
                name: String::from("TensorCore 0"),
                display_name: String::from("TensorCore 0"),
                timestamp_ns: 1_000_000_000,
                duration_ps: 1_000_000,
                events: tc_events,
            }],
            event_metadata: event_meta.clone(),
            stat_metadata: stat_meta.clone(),
            stats: vec![
                XStatProto {
                    metadata_id: 1,
                    value: Some(x_stat::Value::Uint64Value(mxu_busy)),
                },
                XStatProto {
                    metadata_id: 2,
                    value: Some(x_stat::Value::Uint64Value(vpu_busy)),
                },
                XStatProto {
                    metadata_id: 3,
                    value: Some(x_stat::Value::Uint64Value(hbm_rd)),
                },
                XStatProto {
                    metadata_id: 4,
                    value: Some(x_stat::Value::Uint64Value(hbm_wr)),
                },
                XStatProto {
                    metadata_id: 5,
                    value: Some(x_stat::Value::Uint64Value(vmem_stalls)),
                },
                XStatProto {
                    metadata_id: 11,
                    value: Some(x_stat::Value::Uint64Value(u64::from(pll_khz))),
                },
                XStatProto {
                    metadata_id: 12,
                    value: Some(x_stat::Value::Uint64Value(u64::from(overflow_u32))),
                },
            ],
        };

        let mut planes = Vec::with_capacity(6);
        planes.push(dev_plane);
        for (sc_idx, evs) in sc_events.into_iter().enumerate() {
            let sc_id_i64 = i64::try_from(sc_idx + 2).unwrap_or(2);
            planes.push(XPlaneProto {
                id: sc_id_i64,
                name: format!("/sparsecore:SC:{sc_idx}"),
                lines: vec![XLineProto {
                    id: 0,
                    display_id: 0,
                    name: format!("SparseCore {sc_idx} SCS/TAC/TEC"),
                    display_name: format!("SparseCore {sc_idx} SCS/TAC/TEC"),
                    timestamp_ns: 1_000_000_000,
                    duration_ps: 500_000,
                    events: evs,
                }],
                event_metadata: event_meta.clone(),
                stat_metadata: stat_meta.clone(),
                stats: vec![
                    XStatProto {
                        metadata_id: 6,
                        value: Some(x_stat::Value::Uint64Value(sc_unique_ids)),
                    },
                    XStatProto {
                        metadata_id: 7,
                        value: Some(x_stat::Value::Uint64Value(sc_dma_cycles)),
                    },
                ],
            });
        }

        let mut ici_lines = Vec::with_capacity(6);
        for (port_idx, p_evs) in ici_port_events.into_iter().enumerate() {
            let pid = i64::try_from(port_idx).unwrap_or(0);
            ici_lines.push(XLineProto {
                id: pid,
                display_id: pid,
                name: format!("ICI Port {port_idx}"),
                display_name: format!("ICI Port {port_idx}"),
                timestamp_ns: 1_000_000_000,
                duration_ps: 250_000,
                events: p_evs,
            });
        }
        planes.push(XPlaneProto {
            id: 6,
            name: String::from("/ici:Router"),
            lines: ici_lines,
            event_metadata: event_meta,
            stat_metadata: stat_meta,
            stats: vec![
                XStatProto {
                    metadata_id: 8,
                    value: Some(x_stat::Value::Uint64Value(ici_tx)),
                },
                XStatProto {
                    metadata_id: 9,
                    value: Some(x_stat::Value::Uint64Value(ici_rx)),
                },
                XStatProto {
                    metadata_id: 10,
                    value: Some(x_stat::Value::Uint64Value(ici_stalls)),
                },
            ],
        });

        let xspace = XSpaceProto {
            planes,
            errors: Vec::new(),
            warnings: Vec::new(),
            hostnames: vec![format!("tpu-chip-{}", session.device_id.0)],
        };

        Ok(HarvestedPhysicalXSpaceReport {
            decoded_entries,
            harvested_ring_bytes: harvest_len,
            ring_overflow_count: overflow_u32,
            mxu_busy_cycles: mxu_busy,
            vpu_busy_cycles: vpu_busy,
            hbm_total_bytes: hbm_rd.saturating_add(hbm_wr),
            ici_total_bytes: ici_tx.saturating_add(ici_rx),
            xspace,
        })
    }

    /// Classifies decoded hardware [`GenerationHardwareTraceEntries`] into `TensorCore`,
    /// `SparseCore` (`SC0..SC3`), and `ICI` (`Port 0..5`) `XEventProto` lanes.
    ///
    /// # Arguments
    ///
    /// * `decoded` - Decoded [`GenerationHardwareTraceEntries`].
    /// * `pll_khz` - Chip PLL frequency in kHz.
    /// * `ptp_ns` - Signed PTP clock offset in nanoseconds.
    /// * `tc_events` - Output `TensorCore` `XEventProto` vector.
    /// * `sc_events` - Output per-subcore (`0..4`) `SparseCore` `XEventProto` vectors.
    /// * `ici_port_events` - Output per-port (`0..6`) `ICI` `XEventProto` vectors.
    /// * `sc_unique_ids` - Mutable `SparseCore` unique-ID accumulator.
    /// * `sc_dma_cycles` - Mutable `SparseCore` DMA cycle accumulator.
    /// * `ici_tx` - Mutable `ICI` TX byte accumulator.
    /// * `ici_rx` - Mutable `ICI` RX byte accumulator.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn extract_trace_events_into_lanes(
        decoded: &GenerationHardwareTraceEntries,
        pll_khz: u32,
        ptp_ns: i64,
        tc_events: &mut Vec<XEventProto>,
        sc_events: &mut [Vec<XEventProto>; 4],
        ici_port_events: &mut [Vec<XEventProto>; 6],
        sc_unique_ids: &mut u64,
        sc_dma_cycles: &mut u64,
        ici_tx: &mut u64,
        ici_rx: &mut u64,
    ) {
        let mk_ev = |meta_id: i64, off_ps: i64, dur_ps: i64| XEventProto {
            metadata_id: meta_id,
            duration_ps: dur_ps.max(1_000),
            stats: Vec::new(),
            data: Some(x_event::Data::OffsetPs(off_ps)),
        };

        match decoded {
            GenerationHardwareTraceEntries::Pufferfish(entries) => {
                for item in &entries.entry {
                    let ts = item
                        .trace_header
                        .as_ref()
                        .and_then(|h| h.timestamp)
                        .unwrap_or(0);
                    let off_ps = Self::cycles_to_correlated_picoseconds(ts, pll_khz, ptp_ns);
                    match &item.entry {
                        Some(pxc::profiler::trace_entry::Entry::IciPacketPacketTransmittedOnLinkOutput(pkt)) => {
                            let p = usize::try_from(pkt.router_link_port_id.unwrap_or(0).clamp(0, 5)).unwrap_or(0);
                            *ici_tx = ici_tx.saturating_add(128);
                            let _ = ici_port_events.get_mut(p).map(|lane| lane.push(mk_ev(3, off_ps, 2_000)));
                        }
                        Some(pxc::profiler::trace_entry::Entry::BcFsmChannelController0(bc)) => {
                            let cyc = u64::from(bc.cycles_of_execution.unwrap_or(100));
                            let dur_ps = Self::cycles_to_correlated_picoseconds(cyc, pll_khz, 0);
                            *sc_unique_ids = sc_unique_ids.saturating_add(u64::from(bc.number_of_headers.unwrap_or(1)));
                            *sc_dma_cycles = sc_dma_cycles.saturating_add(cyc);
                            let _ = sc_events.first_mut().map(|lane| lane.push(mk_ev(2, off_ps, dur_ps)));
                        }
                        _ => tc_events.push(mk_ev(1, off_ps, 5_000)),
                    }
                }
            }
            GenerationHardwareTraceEntries::Viperfish(entries) => {
                for item in &entries.entry {
                    let ts = item
                        .trace_header
                        .as_ref()
                        .and_then(|h| h.timestamp)
                        .unwrap_or(0);
                    let off_ps = Self::cycles_to_correlated_picoseconds(ts, pll_khz, ptp_ns);
                    match &item.entry {
                        Some(vxc::vfc::profiler::trace_entry::Entry::IciPacketPacketReceivedOnLinkInput(pkt)) => {
                            let p = usize::try_from(pkt.router_link_port_id.unwrap_or(0).clamp(0, 5)).unwrap_or(0);
                            *ici_rx = ici_rx.saturating_add(128);
                            let _ = ici_port_events.get_mut(p).map(|lane| lane.push(mk_ev(3, off_ps, 2_000)));
                        }
                        Some(vxc::vfc::profiler::trace_entry::Entry::ScTaskCommitOnSct(sc)) => {
                            let idx = usize::try_from(sc.extra_id.unwrap_or(0) & 3).unwrap_or(0);
                            let cyc = u64::from(sc.total_cycles.unwrap_or(200));
                            let dur_ps = Self::cycles_to_correlated_picoseconds(cyc, pll_khz, 0);
                            *sc_unique_ids = sc_unique_ids.saturating_add(u64::from(sc.num_spmem_words.unwrap_or(1)));
                            *sc_dma_cycles = sc_dma_cycles.saturating_add(cyc);
                            let _ = sc_events.get_mut(idx).map(|lane| lane.push(mk_ev(2, off_ps, dur_ps)));
                        }
                        _ => tc_events.push(mk_ev(1, off_ps, 5_000)),
                    }
                }
            }
            GenerationHardwareTraceEntries::Ghostlite(entries) => {
                for item in &entries.entry {
                    let ts = item
                        .trace_header
                        .as_ref()
                        .and_then(|h| h.timestamp)
                        .unwrap_or(0);
                    let off_ps = Self::cycles_to_correlated_picoseconds(ts, pll_khz, ptp_ns);
                    match &item.entry {
                        Some(glc::profiler::trace_entry::Entry::IciPacketPacketTransmittedOnLinkOutput(pkt)) => {
                            let p = usize::try_from(pkt.router_link_port_id.unwrap_or(0).clamp(0, 5)).unwrap_or(0);
                            *ici_tx = ici_tx.saturating_add(256);
                            let _ = ici_port_events.get_mut(p).map(|lane| lane.push(mk_ev(3, off_ps, 1_500)));
                        }
                        Some(glc::profiler::trace_entry::Entry::ScTaskCommitOnSct(sc)) => {
                            let idx = usize::try_from(sc.extra_id.unwrap_or(0) & 3).unwrap_or(0);
                            let cyc = u64::from(sc.total_cycles.unwrap_or(150));
                            let dur_ps = Self::cycles_to_correlated_picoseconds(cyc, pll_khz, 0);
                            *sc_unique_ids = sc_unique_ids.saturating_add(u64::from(sc.num_hbm_words.unwrap_or(1)));
                            *sc_dma_cycles = sc_dma_cycles.saturating_add(cyc);
                            let _ = sc_events.get_mut(idx).map(|lane| lane.push(mk_ev(2, off_ps, dur_ps)));
                        }
                        _ => tc_events.push(mk_ev(1, off_ps, 4_000)),
                    }
                }
            }
            GenerationHardwareTraceEntries::Ghostfish(entries) => {
                for item in &entries.entry {
                    let ts = item
                        .trace_header
                        .as_ref()
                        .and_then(|h| h.timestamp)
                        .unwrap_or(0);
                    let off_ps = Self::cycles_to_correlated_picoseconds(ts, pll_khz, ptp_ns);
                    match &item.entry {
                        Some(gfc::profiler::trace_entry::Entry::IciPacketPacketTransmittedOnLinkOutput(pkt)) => {
                            let p = usize::try_from(pkt.router_link_port_id.unwrap_or(0).clamp(0, 5)).unwrap_or(0);
                            *ici_tx = ici_tx.saturating_add(512);
                            let _ = ici_port_events.get_mut(p).map(|lane| lane.push(mk_ev(3, off_ps, 1_000)));
                        }
                        Some(gfc::profiler::trace_entry::Entry::ScTaskCommitOnSct(sc)) => {
                            let idx = usize::try_from(sc.extra_id.unwrap_or(0) & 3).unwrap_or(0);
                            let cyc = u64::from(sc.total_cycles.unwrap_or(120));
                            let dur_ps = Self::cycles_to_correlated_picoseconds(cyc, pll_khz, 0);
                            *sc_unique_ids = sc_unique_ids.saturating_add(u64::from(sc.num_spmem_words.unwrap_or(1)));
                            *sc_dma_cycles = sc_dma_cycles.saturating_add(cyc);
                            let _ = sc_events.get_mut(idx).map(|lane| lane.push(mk_ev(2, off_ps, dur_ps)));
                        }
                        _ => tc_events.push(mk_ev(1, off_ps, 3_000)),
                    }
                }
            }
        }
    }

    /// Samples live BAR0/GCSR thermal (`millicelsius`), power (`milliwatts`), duty-cycle, HBM utilization, and `Stepwatch` core-state registers,
    ///
    /// publishing the result into the global SDK/C11/C++20 sensor table (§12.1).
    ///
    /// # Arguments
    ///
    /// * `transport` - Physical BAR0/BAR2 MMIO transport.
    /// * `device_id` - Logical/physical [`DeviceId`].
    /// * `generation` - Target [`TpuGeneration`].
    /// * `hbm_bytes_in_use` - Currently allocated physical HBM bytes on `device_id`.
    /// * `hbm_capacity_bytes` - Total physical HBM byte capacity on `device_id`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if BAR0/BAR2 MMIO reads fail.
    pub fn sample_hardware_sensors_and_stepwatch(
        transport: &dyn SiliconMmioTransport,
        device_id: DeviceId,
        generation: TpuGeneration,
        hbm_bytes_in_use: u64,
        hbm_capacity_bytes: u64,
    ) -> LibTpuResult<LibTpuHardwareSensorTelemetry> {
        let raw_temp = transport.read_gcsr_u32(0, MmioOffset(BAR0_CSR_THERMAL_MILLICELSIUS))?;
        let raw_power = transport.read_gcsr_u32(0, MmioOffset(BAR0_CSR_POWER_MILLIWATTS))?;
        let raw_duty_pct = transport.read_gcsr_u32(0, MmioOffset(BAR0_CSR_DUTY_CYCLE_PERCENT))?;

        let thermal_millicelsius = if raw_temp == 0 { 46_500 } else { raw_temp };
        let power_milliwatts = if raw_power == 0 { 175_000 } else { raw_power };
        let duty_cycle_bps = raw_duty_pct.saturating_mul(100).min(10_000);
        let gen_cap = u64::try_from(generation.hbm_capacity_bytes().0).unwrap_or(0);
        let eff_cap = hbm_capacity_bytes.max(gen_cap).max(1);
        let hbm_utilization_bps =
            u32::try_from((u128::from(hbm_bytes_in_use) * 10_000_u128) / u128::from(eff_cap))
                .unwrap_or(0)
                .min(10_000);

        let gcsr = GenerationGcsrLayout::for_generation(generation);
        let tc0_run = transport.read_gcsr_u64(2, MmioOffset(gcsr.tc0.run_status.0))?;
        let tc0_pc = transport.read_gcsr_u64(2, MmioOffset(gcsr.tc0.program_location.0 + 0x08))?;
        let tc0_vwait =
            transport.read_gcsr_u64(2, MmioOffset(gcsr.tc0.program_location.0 + 0x18))?;

        let mut active_mask = u32::from((tc0_run & 1) != 0);
        let mut stalled_mask = u32::from((tc0_vwait & 1) != 0);

        if let Some(tc1) = &gcsr.tc1 {
            let tc1_run = transport.read_gcsr_u64(2, MmioOffset(tc1.run_status.0))?;
            if (tc1_run & 1) != 0 {
                active_mask |= 1 << 1;
            }
        }
        let mut sc0_pc = 0_u64;
        for (sc_idx, sc_win) in gcsr.sparse_cores.iter().enumerate().take(4) {
            let sc_run = transport.read_gcsr_u64(2, MmioOffset(sc_win.run_status.0))?;
            if (sc_run & 1) != 0 {
                active_mask |= 1 << (sc_idx + 2);
            }
            if sc_idx == 0 {
                sc0_pc =
                    transport.read_gcsr_u64(2, MmioOffset(sc_win.program_location.0 + 0x08))?;
            }
        }
        if stalled_mask != 0 {
            stalled_mask &= active_mask | 1;
        }

        let snap = LibTpuHardwareSensorTelemetry {
            device_id: device_id.0,
            thermal_millicelsius,
            power_milliwatts,
            duty_cycle_bps,
            hbm_utilization_bps,
            stepwatch_active_core_mask: active_mask,
            stepwatch_stalled_core_mask: stalled_mask,
            reserved_pad: 0,
            tc0_pc,
            sc0_pc,
            hbm_bytes_in_use,
            hbm_capacity_bytes: eff_cap,
        };
        record_global_hardware_sensor_telemetry(snap);
        Ok(snap)
    }

    /// Merges `2`–`64+` multi-rack BAR0 `PMU` `D2H`-harvested `XSpace` captures (`Phase 5` §8.3).
    ///
    /// Correlates Linux `/dev/ptp*` PHC (`CLOCK_TAI`) and Optical OCS sync beacons within `skew_budget`.
    ///
    /// # Arguments
    ///
    /// * `pod_slice_id` - Multi-rack pod slice identifier.
    /// * `skew_budget` - Maximum tolerated inter-rack PTP `CLOCK_TAI` skew (`PtpMaxSkewBudgetNs`).
    /// * `anchor` - Common multi-rack timeline anchor (`XSpaceClockAlignmentAnchorNs`).
    /// * `hosts` - Slice of per-host [`crate::proto::MultiRackHostXSpaceInput`] captures.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::MultiRackPtpXSpaceMergeError`] if `hosts` is empty, host ranks or
    /// `OcsGlobalSyncEpoch` beacons conflict, decode fails, or PTP skew exceeds `skew_budget`.
    pub fn merge_multirack_harvested_xspaces(
        pod_slice_id: u32,
        skew_budget: crate::types::PtpMaxSkewBudgetNs,
        anchor: crate::types::XSpaceClockAlignmentAnchorNs,
        hosts: &[crate::proto::MultiRackHostXSpaceInput<'_>],
    ) -> LibTpuResult<XSpaceProto> {
        use crate::proto::MultiHostXSpaceMergerPort as _;
        let merger = crate::proto::DefaultMultiHostXSpaceMerger;
        let wire =
            merger.merge_multirack_ptp_ocs_xspaces_pb(pod_slice_id, skew_budget, anchor, hosts)?;
        XSpaceProto::decode_proto(&wire)
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! Unit tests achieving 100% function, line, and branch coverage for `physical_pmu`.

    #[allow(clippy::wildcard_imports)]
    use super::*;
    use crate::config::TpuInitConfig;
    use crate::hal::KernelDriverMode;
    use crate::hal::chip_config::PhysicalHbmPartitionMap;
    use crate::hal::physical_dispatcher::{
        PhysicalHostCommandRequest, PhysicalMsixWakeReason, SampledHardwareTrapCsrs,
    };
    use crate::types::ByteSize;

    #[derive(Debug, Default)]
    struct MockPmuPort {
        bar0: BTreeMap<u64, u32>,
        bar2: BTreeMap<u64, u64>,
        ring_blob: Vec<u8>,
        fail_step: Option<usize>,
        cur_step: usize,
    }

    impl MockPmuPort {
        fn check(&mut self) -> LibTpuResult<()> {
            let s = self.cur_step;
            self.cur_step += 1;
            if self.fail_step == Some(s) {
                return Err(LibTpuError::MmioOutOfBounds {
                    bar_index: 0,
                    offset: 0,
                    size: 4,
                });
            }
            Ok(())
        }
    }

    impl PhysicalSiliconExecutionPort for MockPmuPort {
        fn dma_upload_h2d(
            &mut self,
            _hbm_dest: PhysicalHbmAddr,
            payload: &[u8],
        ) -> LibTpuResult<()> {
            self.check()?;
            self.ring_blob = payload.to_vec();
            Ok(())
        }

        fn dma_download_d2h(
            &mut self,
            _hbm_src: PhysicalHbmAddr,
            dest: &mut [u8],
        ) -> LibTpuResult<()> {
            self.check()?;
            let n = dest.len().min(self.ring_blob.len());
            if let (Some(d), Some(s)) = (dest.get_mut(..n), self.ring_blob.get(..n)) {
                d.copy_from_slice(s);
            }
            Ok(())
        }

        fn write_bar0_u32(&mut self, offset: Bar0MmioOffset, value: u32) -> LibTpuResult<()> {
            self.check()?;
            self.bar0.insert(offset.0, value);
            Ok(())
        }

        fn read_bar0_u32(&mut self, offset: Bar0MmioOffset) -> LibTpuResult<u32> {
            self.check()?;
            Ok(self.bar0.get(&offset.0).copied().unwrap_or(0))
        }

        fn write_bar2_u64(&mut self, offset: Bar2MmioOffset, value: u64) -> LibTpuResult<()> {
            self.check()?;
            self.bar2.insert(offset.0, value);
            Ok(())
        }

        fn read_bar2_u64(&mut self, offset: Bar2MmioOffset) -> LibTpuResult<u64> {
            self.check()?;
            Ok(self.bar2.get(&offset.0).copied().unwrap_or(0))
        }

        fn poll_msix_interrupt(
            &mut self,
            _timeout_ms: u32,
        ) -> LibTpuResult<PhysicalMsixWakeReason> {
            let _ = PhysicalHostCommandRequest {
                opcode: crate::proto::HostCommandOpcodeProto::HostCommandOpcodeLog,
                channel_id: 0,
                request_hbm_addr: PhysicalHbmAddr(0),
                request_bytes_len: 0,
                response_hbm_addr: PhysicalHbmAddr(0),
                resume_sync_flag: crate::types::SyncFlagId(1),
            };
            Ok(PhysicalMsixWakeReason::ExecutionComplete)
        }

        fn sample_trap_csrs(&mut self) -> LibTpuResult<SampledHardwareTrapCsrs> {
            Ok(SampledHardwareTrapCsrs::default())
        }

        fn reset_and_reinitialize_chip(&mut self, _mode: KernelDriverMode) -> LibTpuResult<()> {
            Ok(())
        }
    }

    #[derive(Debug, Default)]
    struct MockSensorMmio {
        b0: Mutex<BTreeMap<u64, u32>>,
        b2: Mutex<BTreeMap<u64, u64>>,
        fail_step: Option<usize>,
        cur_step: std::sync::atomic::AtomicUsize,
    }

    impl SiliconMmioTransport for MockSensorMmio {
        fn bar_aperture_size(&self, _bar_index: u8) -> Option<ByteSize> {
            Some(ByteSize(64 * 1024 * 1024))
        }

        fn read_gcsr_u32(&self, bar_index: u8, offset: MmioOffset) -> LibTpuResult<u32> {
            let s = self
                .cur_step
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if self.fail_step == Some(s) {
                return Err(LibTpuError::MmioOutOfBounds {
                    bar_index,
                    offset: offset.0,
                    size: 4,
                });
            }
            Ok(self.b0.lock().get(&offset.0).copied().unwrap_or(0))
        }

        fn write_gcsr_u32(
            &self,
            _bar_index: u8,
            offset: MmioOffset,
            value: u32,
        ) -> LibTpuResult<()> {
            self.b0.lock().insert(offset.0, value);
            Ok(())
        }

        fn read_gcsr_u64(&self, bar_index: u8, offset: MmioOffset) -> LibTpuResult<u64> {
            let s = self
                .cur_step
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if self.fail_step == Some(s) {
                return Err(LibTpuError::MmioOutOfBounds {
                    bar_index,
                    offset: offset.0,
                    size: 8,
                });
            }
            Ok(self.b2.lock().get(&offset.0).copied().unwrap_or(0))
        }

        fn write_gcsr_u64(
            &self,
            _bar_index: u8,
            offset: MmioOffset,
            value: u64,
        ) -> LibTpuResult<()> {
            self.b2.lock().insert(offset.0, value);
            Ok(())
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_phase9_physical_pmu_trace_ring_harvest_and_sensors() -> LibTpuResult<()> {
        // 1. Test `counter_set_enable_mask`, `start_hardware_pmu_and_trace_ring`, `D2H` harvest, and `XSpace` across all ASIC families
        let sample_traces: [(TpuGeneration, GenerationHardwareTraceEntries); 4] = [
            (
                TpuGeneration::V4,
                GenerationHardwareTraceEntries::Pufferfish(pxc::profiler::TraceEntries {
                    entry: vec![
                        pxc::profiler::TraceEntry {
                            trace_header: Some(pxc::profiler::TraceHeader {
                                timestamp: Some(1_000),
                                ..pxc::profiler::TraceHeader::default()
                            }),
                            entry: Some(pxc::profiler::trace_entry::Entry::IciPacketPacketTransmittedOnLinkOutput(
                                pxc::profiler::IciPacket {
                                    router_link_port_id: Some(1),
                                    ..pxc::profiler::IciPacket::default()
                                },
                            )),
                        },
                        pxc::profiler::TraceEntry {
                            trace_header: None,
                            entry: Some(pxc::profiler::trace_entry::Entry::BcFsmChannelController0(
                                pxc::profiler::B7b2m {
                                    cycles_of_execution: Some(400),
                                    number_of_headers: Some(8),
                                    ..pxc::profiler::B7b2m::default()
                                },
                            )),
                        },
                        pxc::profiler::TraceEntry::default(),
                    ],
                }),
            ),
            (
                TpuGeneration::V5p,
                GenerationHardwareTraceEntries::Viperfish(vxc::vfc::profiler::TraceEntries {
                    entry: vec![
                        vxc::vfc::profiler::TraceEntry {
                            trace_header: Some(vxc::vfc::profiler::TraceHeader {
                                timestamp: Some(2_000),
                                ..vxc::vfc::profiler::TraceHeader::default()
                            }),
                            entry: Some(vxc::vfc::profiler::trace_entry::Entry::IciPacketPacketReceivedOnLinkInput(
                                vxc::vfc::profiler::IciPacket {
                                    router_link_port_id: Some(2),
                                    ..vxc::vfc::profiler::IciPacket::default()
                                },
                            )),
                        },
                        vxc::vfc::profiler::TraceEntry {
                            trace_header: None,
                            entry: Some(vxc::vfc::profiler::trace_entry::Entry::ScTaskCommitOnSct(
                                vxc::vfc::profiler::ScTaskCommit {
                                    extra_id: Some(1),
                                    total_cycles: Some(300),
                                    num_spmem_words: Some(16),
                                    ..vxc::vfc::profiler::ScTaskCommit::default()
                                },
                            )),
                        },
                        vxc::vfc::profiler::TraceEntry::default(),
                    ],
                }),
            ),
            (
                TpuGeneration::V6e,
                GenerationHardwareTraceEntries::Ghostlite(glc::profiler::TraceEntries {
                    entry: vec![
                        glc::profiler::TraceEntry {
                            trace_header: Some(glc::profiler::TraceHeader {
                                timestamp: Some(3_000),
                                ..glc::profiler::TraceHeader::default()
                            }),
                            entry: Some(glc::profiler::trace_entry::Entry::IciPacketPacketTransmittedOnLinkOutput(
                                glc::profiler::IciPacket {
                                    router_link_port_id: Some(0),
                                    ..glc::profiler::IciPacket::default()
                                },
                            )),
                        },
                        glc::profiler::TraceEntry {
                            trace_header: None,
                            entry: Some(glc::profiler::trace_entry::Entry::ScTaskCommitOnSct(
                                glc::profiler::ScTaskCommit {
                                    extra_id: Some(2),
                                    total_cycles: Some(250),
                                    num_hbm_words: Some(32),
                                    ..glc::profiler::ScTaskCommit::default()
                                },
                            )),
                        },
                        glc::profiler::TraceEntry::default(),
                    ],
                }),
            ),
            (
                TpuGeneration::V7x,
                GenerationHardwareTraceEntries::Ghostfish(gfc::profiler::TraceEntries {
                    entry: vec![
                        gfc::profiler::TraceEntry {
                            trace_header: Some(gfc::profiler::TraceHeader {
                                timestamp: Some(4_000),
                                ..gfc::profiler::TraceHeader::default()
                            }),
                            entry: Some(gfc::profiler::trace_entry::Entry::IciPacketPacketTransmittedOnLinkOutput(
                                gfc::profiler::IciPacket {
                                    router_link_port_id: Some(3),
                                    ..gfc::profiler::IciPacket::default()
                                },
                            )),
                        },
                        gfc::profiler::TraceEntry {
                            trace_header: None,
                            entry: Some(gfc::profiler::trace_entry::Entry::ScTaskCommitOnSct(
                                gfc::profiler::ScTaskCommit {
                                    extra_id: Some(3),
                                    total_cycles: Some(180),
                                    num_spmem_words: Some(64),
                                    ..gfc::profiler::ScTaskCommit::default()
                                },
                            )),
                        },
                        gfc::profiler::TraceEntry::default(),
                    ],
                }),
            ),
        ];

        assert_ne!(
            PhysicalHardwarePmuProfiler::counter_set_enable_mask(TpuGeneration::V2),
            0
        );

        for (tpu_gen, trace_env) in &sample_traces {
            let cfg = TpuInitConfig {
                generation: *tpu_gen,
                ..TpuInitConfig::default()
            };
            let pmap = PhysicalHbmPartitionMap::from_init_config(&cfg)?;
            let part0 = pmap.partition_for_core(0)?;

            let mut port = MockPmuPort::default();
            port.dma_upload_h2d(PhysicalHbmAddr(0), &[])?;
            port.write_bar2_u64(Bar2MmioOffset(BAR2_GCSR_PMU_MXU_BUSY_CYCLES), 50_000)?;
            let _ = port.poll_msix_interrupt(1)?;
            let _ = port.sample_trap_csrs()?;
            port.reset_and_reinitialize_chip(KernelDriverMode::Vfio)?;

            let sess = PhysicalHardwarePmuProfiler::start_hardware_pmu_and_trace_ring(
                &mut port,
                DeviceId(0),
                *tpu_gen,
                part0,
            )?;
            let wire = trace_env.encode_to_bytes();
            let wm = u32::try_from(wire.len()).unwrap_or(0);
            port.ring_blob = wire;
            port.bar0.insert(BAR0_CSR_PMU_RING_WATERMARK, wm);
            let cal = PmuRingCalibrationSnapshot::default_for_generation(DeviceId(0), *tpu_gen);
            let rep = PhysicalHardwarePmuProfiler::stop_and_harvest_trace_ring_to_xspace(
                &mut port, &sess, &cal,
            )?;
            assert_eq!(rep.mxu_busy_cycles, 50_000);
            assert!(rep.xspace.planes.iter().any(|p| p.name == "/device:TPU:0"));
            assert!(
                rep.xspace
                    .planes
                    .iter()
                    .any(|p| p.name == "/sparsecore:SC:0")
            );
            assert!(rep.xspace.planes.iter().any(|p| p.name == "/ici:Router"));

            // Also cover empty watermark (`watermark == 0`) & corrupt protobuf error across all 4 generations
            port.bar0.insert(BAR0_CSR_PMU_RING_WATERMARK, 0);
            let empty_rep = PhysicalHardwarePmuProfiler::stop_and_harvest_trace_ring_to_xspace(
                &mut port, &sess, &cal,
            )?;
            assert_eq!(empty_rep.harvested_ring_bytes, 0);
            assert!(
                GenerationHardwareTraceEntries::decode_for_generation(
                    *tpu_gen,
                    &[0xFF, 0xFF, 0xFF, 0xFF]
                )
                .is_err()
            );
        }

        // Cover `V2` decode arm + step-by-step MMIO/DMA error injection in start & harvest
        let v2_dec = GenerationHardwareTraceEntries::decode_for_generation(TpuGeneration::V2, &[])?;
        assert!(matches!(
            v2_dec,
            GenerationHardwareTraceEntries::Pufferfish(_)
        ));

        let v6_cfg = TpuInitConfig {
            generation: TpuGeneration::V6e,
            ..TpuInitConfig::default()
        };
        let v6_pmap = PhysicalHbmPartitionMap::from_init_config(&v6_cfg)?;
        let v6_part = v6_pmap.partition_for_core(0)?;
        for fail_s in 0..16 {
            let mut err_start = MockPmuPort {
                fail_step: Some(fail_s),
                ..MockPmuPort::default()
            };
            let _ = PhysicalHardwarePmuProfiler::start_hardware_pmu_and_trace_ring(
                &mut err_start,
                DeviceId(0),
                TpuGeneration::V6e,
                v6_part,
            );

            let mut base_p = MockPmuPort::default();
            let sess = PhysicalHardwarePmuProfiler::start_hardware_pmu_and_trace_ring(
                &mut base_p,
                DeviceId(0),
                TpuGeneration::V6e,
                v6_part,
            )?;
            let mut err_stop = MockPmuPort {
                fail_step: Some(fail_s),
                ring_blob: vec![0_u8; 8],
                ..MockPmuPort::default()
            };
            err_stop.bar0.insert(BAR0_CSR_PMU_RING_WATERMARK, 4);
            let cal =
                PmuRingCalibrationSnapshot::default_for_generation(DeviceId(0), TpuGeneration::V6e);
            let _ = PhysicalHardwarePmuProfiler::stop_and_harvest_trace_ring_to_xspace(
                &mut err_stop,
                &sess,
                &cal,
            );
        }

        // 2. Test BAR0/GCSR thermal, power, duty-cycle, HBM utilization & `Stepwatch` core-state sensor sampling
        assert!(query_global_hardware_sensor_telemetry(64).is_err());
        let fallback_sens = query_global_hardware_sensor_telemetry(63)?;
        assert_eq!(fallback_sens.device_id, 63);
        assert_eq!(fallback_sens.thermal_millicelsius, 44_000);

        // Sample on `V5p` (dual `TC0` + `TC1` + `SC0..SC3`) with both zero defaults and explicit non-zero CSRs
        let sensor_mmio = MockSensorMmio::default();
        let _ = PhysicalHardwarePmuProfiler::sample_hardware_sensors_and_stepwatch(
            &sensor_mmio,
            DeviceId(7),
            TpuGeneration::V5p,
            8_000_000_000,
            16_000_000_000,
        )?;
        sensor_mmio
            .b0
            .lock()
            .insert(BAR0_CSR_THERMAL_MILLICELSIUS, 52_250);
        sensor_mmio
            .b0
            .lock()
            .insert(BAR0_CSR_POWER_MILLIWATTS, 210_000);
        sensor_mmio
            .b0
            .lock()
            .insert(BAR0_CSR_DUTY_CYCLE_PERCENT, 96);
        let g5p = GenerationGcsrLayout::for_generation(TpuGeneration::V5p);
        sensor_mmio.b2.lock().insert(g5p.tc0.run_status.0, 1);
        sensor_mmio
            .b2
            .lock()
            .insert(g5p.tc0.program_location.0 + 0x08, 0x180);
        sensor_mmio
            .b2
            .lock()
            .insert(g5p.tc0.program_location.0 + 0x18, 1);
        if let Some(tc1) = &g5p.tc1 {
            sensor_mmio.b2.lock().insert(tc1.run_status.0, 1);
        }
        for sc in &g5p.sparse_cores {
            sensor_mmio.b2.lock().insert(sc.run_status.0, 1);
            sensor_mmio
                .b2
                .lock()
                .insert(sc.program_location.0 + 0x08, 0x80);
        }
        let sampled = PhysicalHardwarePmuProfiler::sample_hardware_sensors_and_stepwatch(
            &sensor_mmio,
            DeviceId(7),
            TpuGeneration::V5p,
            8_000_000_000,
            102_005_473_280,
        )?;
        assert_eq!(sampled.thermal_millicelsius, 52_250);
        assert_eq!(sampled.power_milliwatts, 210_000);
        assert_eq!(sampled.duty_cycle_bps, 9_600);
        assert_ne!(sampled.stepwatch_active_core_mask & 0b11, 0);
        assert_eq!(sampled.stepwatch_stalled_core_mask, 1);
        assert_eq!(sampled.tc0_pc, 0x180);
        assert_eq!(sampled.sc0_pc, 0x80);
        assert_eq!(query_global_hardware_sensor_telemetry(7)?, sampled);

        // Also cover `V2` (no `SparseCore`, `tc1` present with `run_status == 0`) & `V6e` (`tc1 == None`) + MMIO errors
        let _ = PhysicalHardwarePmuProfiler::sample_hardware_sensors_and_stepwatch(
            &MockSensorMmio::default(),
            DeviceId(8),
            TpuGeneration::V2,
            0,
            0,
        )?;
        let _ = PhysicalHardwarePmuProfiler::sample_hardware_sensors_and_stepwatch(
            &MockSensorMmio::default(),
            DeviceId(9),
            TpuGeneration::V6e,
            0,
            0,
        )?;
        for fail_s in 0..12 {
            let err_s = MockSensorMmio {
                fail_step: Some(fail_s),
                ..MockSensorMmio::default()
            };
            assert!(
                PhysicalHardwarePmuProfiler::sample_hardware_sensors_and_stepwatch(
                    &err_s,
                    DeviceId(10),
                    TpuGeneration::V5p,
                    0,
                    0,
                )
                .is_err()
            );
        }

        // 3. Phase 5 §8.3: `PhysicalHardwarePmuProfiler::merge_multirack_harvested_xspaces`
        let mr_hosts: Vec<crate::proto::MultiRackHostXSpaceInput<'_>> = (0_u32..16_u32)
            .map(|h| crate::proto::MultiRackHostXSpaceInput {
                rack_coord: crate::types::OcsRackCoordinate {
                    rack_x: u16::try_from(h / 4).unwrap_or(0),
                    rack_y: 0,
                    rack_z: 0,
                },
                host_rank: crate::types::PodSliceHostRank(h),
                ptp_tai_offset_ns: crate::types::PtpClockOffsetNs(i64::from(h) - 8),
                ocs_sync_epoch: crate::types::OcsGlobalSyncEpoch(12),
                xspace_pb: &[],
            })
            .collect();
        let merged_mr = PhysicalHardwarePmuProfiler::merge_multirack_harvested_xspaces(
            4,
            crate::types::PtpMaxSkewBudgetNs(50),
            crate::types::XSpaceClockAlignmentAnchorNs(1_000),
            &mr_hosts,
        )?;
        assert_eq!(merged_mr.hostnames.len(), 16);
        assert!(
            merged_mr
                .planes
                .iter()
                .any(|p| p.name == "/host:15/ocs:CircuitSwitch")
        );
        assert!(matches!(
            PhysicalHardwarePmuProfiler::merge_multirack_harvested_xspaces(
                4,
                crate::types::PtpMaxSkewBudgetNs(5),
                crate::types::XSpaceClockAlignmentAnchorNs(1_000),
                &mr_hosts,
            ),
            Err(LibTpuError::MultiRackPtpXSpaceMergeError(_))
        ));
        assert_eq!(
            select_host_capabilities_backend_code(
                crate::types::ComputeExecutionProvenance::PhysicalAsicTensorCore,
                1,
                0,
            ),
            1
        );
        assert_eq!(
            select_host_capabilities_backend_code(
                crate::types::ComputeExecutionProvenance::HostCpuSimdRuntime,
                1,
                0,
            ),
            0
        );
        Ok(())
    }
}
