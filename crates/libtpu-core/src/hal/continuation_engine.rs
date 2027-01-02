//! `TpuCoreCommonImpl`, `RealProgramContinuator`, `ContinuationQueue`, and `continuation_bootloader`
//! runtime execution engine (`crates/libtpu-core/src/hal/continuation_engine.rs`, `REAL_1_TODO_PLAN.md` §8.1).
//!
//! Bridges [`crate::hal::PhysicalChipDmaSession`] (`VfFirmwareQueue` on `v5e`–`v7x` and `PxcUhiDriver`
//! on `v4`) to live on-chip `TensorCore` (`TC0`, `TC1`) and `SparseCore` (`SC0..SC3`) sequencers:
//! 1. Stages `ReservedSmem` (`[262,117..262,144)`) and launches the embedded
//!    `continuation_bootloader_program_*` (`CODE` in HBM + initial `IMEM` at `PC = 0`).
//! 2. Caches compiled kernel `IMEM` (`CODE`) and `CMEM` (`DATA`) in physical HBM keyed by
//!    `64`-bit Riegeli `HighwayHash64` (`LoadProgramMaybeFromCache`).
//! 3. Dispatches `ContinuationDescriptor` packets into the per-core circular HBM continuation ring,
//!    updates `producer_sync_flag`, and awaits `completion_state_sync_flag` (`505` / `507` / `4089`).

use std::time::Duration;

use crate::error::LibTpuResult;
use crate::hal::chip_config::{PhysicalHbmPartitionMap, PhysicalHbmRegionKind};
use crate::hal::physical_chip_dma::PhysicalChipDmaSession;
use crate::proto::riegeli_highwayhash64;
use crate::types::{DeviceId, PhysicalHbmAddr, TpuGeneration};

/// `ReservedSmem` layout, `ContinuationDescriptor` builder, and `continuation_bootloader` launcher.
///
pub mod bootloader_loader;
/// Circular HBM `ContinuationQueue` ring dispatcher and `SyncFlag` completion poller.
///
pub mod continuation_queue;
/// Per-device Riegeli `HighwayHash64`-keyed physical HBM `IMEM` / `CMEM` program cache.
///
pub mod program_cache;

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;

pub use self::bootloader_loader::{
    ContinuationBootloaderLaunchConfig, ContinuationBootloaderLoader, ContinuationBootloaderReport,
    ContinuationDescriptorRequest, EncodedContinuationDescriptor, FIRST_PARAMETER_SMEM_WORD,
    FIRST_XLA_BUFFER_SMEM_WORD, RESERVED_SMEM_WORDS, SMEM_WORD_CHIP_ID, SMEM_WORD_CMEM_OFFSET,
    SMEM_WORD_CMEM_STACK_OFFSET, SMEM_WORD_CORE_INDEX, SMEM_WORD_HBM_OFFSET,
    SMEM_WORD_HBM_STACK_OFFSET, SMEM_WORD_HOST_COMMAND_CACHED_PRODUCER_OFFSET,
    SMEM_WORD_HOST_COMMAND_IOVA_BASE, SMEM_WORD_HOST_COMMAND_PRODUCER_HOST_SYNC_FLAG_NUMBER,
    SMEM_WORD_LAUNCH_BARRIER_ID, SMEM_WORD_OVERLAY_ADDRESS, SMEM_WORD_PHYSICAL_CHIP_BOUNDS,
    SMEM_WORD_PROGRAM_DESCRIPTOR_SIZE, SMEM_WORD_PROGRAM_DESCRIPTOR_STATE,
    SMEM_WORD_PROGRAM_ENTRY_POINT_ADDRESS, SMEM_WORD_PROGRAM_ENTRY_POINT_SIZE,
    SMEM_WORD_RUN_ID_HIGH, SMEM_WORD_RUN_ID_LOW, SMEM_WORD_SAME_AS_LAST_PROGRAM,
    SMEM_WORD_TENSOR_CORE_STACK_SIZE, SMEM_WORD_XPROF_PROGRAM_ID, TENSORCORE_SMEM_TOTAL_WORDS,
    TENSORCORE_SMEM_USER_END_WORD, XLA_ROOT_OUTPUT_OR_TEMP_SMEM_WORD,
    XLA_TOP_SMEM_PROFILER_SENTINEL, XLA_USER_RESERVED_TOP_SMEM_WORDS,
    default_xla_user_reserved_top_smem_blocks, encode_continuation_descriptor,
    extract_core_program_code_and_data, max_entry_point_bytes_for_generation,
};
pub use self::continuation_queue::{
    ContinuationDispatchReceipt, ContinuationQueueEngine, CoreContinuationRingSpec,
    QueueFamilySpec,
};
pub use self::program_cache::{CachedPhysicalProgramEntry, TpuProgramCache};

/// Default `64 KiB` per-core scratch HBM stack carved for `continuation_bootloader` & kernels.
pub const DEFAULT_CONTINUATION_HBM_STACK_BYTES: u64 = 64 * 1024;

/// Unified per-chip `ContinuationEngine` owning bootloader state, `TpuProgramCache`, and `ContinuationQueueEngine`.
#[derive(Debug)]
pub struct ContinuationEngine {
    /// Logical owning [`DeviceId`].
    pub device_id: DeviceId,
    /// Hardware [`TpuGeneration`].
    pub generation: TpuGeneration,
    /// Report captured when `continuation_bootloader` was staged and started.
    pub bootloader_report: ContinuationBootloaderReport,
    /// Physical HBM `IMEM` / `CMEM` cache (`LoadProgramMaybeFromCache`).
    pub program_cache: TpuProgramCache,
    /// Per-core circular HBM continuation queue & `SyncFlag` completion tracker.
    pub queue: ContinuationQueueEngine,
    /// Base physical HBM address of the per-core scratch stack (`HBM_STACK_OFFSET`).
    pub scratch_hbm_stack_base: PhysicalHbmAddr,
    /// Whether unified dual-`TensorCore` Megacore lockstep dispatch (`TC0 + TC1`) is active on this chip.
    pub megacore_enabled: bool,
}

impl ContinuationEngine {
    /// Launches `continuation_bootloader` on `dma_session`, initializes `TpuProgramCache` from
    /// `partition_map`, and prepares the `ContinuationQueueEngine` rings.
    ///
    /// # Arguments
    ///
    /// * `dma_session` - Attached per-chip [`PhysicalChipDmaSession`].
    /// * `partition_map` - Chip [`PhysicalHbmPartitionMap`] providing `RelocatedImemCode` and `CmemRodata` bounds.
    /// * `launch_cfg` - [`ContinuationBootloaderLaunchConfig`] specifying chip ID, Megacore, and `SparseCore` activation.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::LibTpuError`] if bootloader extraction, HBM/IMEM DMA, core start, or queue setup fails.
    pub fn launch_and_attach(
        dma_session: &mut PhysicalChipDmaSession,
        partition_map: &PhysicalHbmPartitionMap,
        launch_cfg: &ContinuationBootloaderLaunchConfig,
    ) -> LibTpuResult<Self> {
        let part0 = partition_map.partition_for_core(0)?;
        let imem_region = part0.region(PhysicalHbmRegionKind::RelocatedImemCode);
        let cmem_region = part0.region(PhysicalHbmRegionKind::ConstantCmemData);

        // Reserve the bottom 512 KiB of `RelocatedImemCode` for `TC` + `SC` bootloaders & scratch stack,
        // and dedicate the remainder of `RelocatedImemCode` to `TpuProgramCache`.
        let tc_boot_addr = imem_region.start;
        let sc_boot_addr = PhysicalHbmAddr(tc_boot_addr.0.saturating_add(0x0002_0000));
        let scratch_stack_addr = PhysicalHbmAddr(tc_boot_addr.0.saturating_add(0x0003_0000));
        let code_cache_start = PhysicalHbmAddr(tc_boot_addr.0.saturating_add(0x0008_0000));
        let code_cache_end = PhysicalHbmAddr(
            imem_region
                .start
                .0
                .saturating_add(imem_region.byte_len.max(0x0020_0000)),
        );
        let rodata_cache_start = cmem_region.start;
        let rodata_cache_end = PhysicalHbmAddr(
            cmem_region
                .start
                .0
                .saturating_add(cmem_region.byte_len.max(0x0010_0000)),
        );

        let (chip_cfg, bootloader_report) = ContinuationBootloaderLoader::initialize_and_launch(
            dma_session,
            launch_cfg,
            tc_boot_addr,
            sc_boot_addr,
        )?;
        let queue = ContinuationQueueEngine::from_chip_config(
            launch_cfg.device_id,
            launch_cfg.generation,
            &chip_cfg,
        )?;
        let program_cache = TpuProgramCache::new(
            code_cache_start,
            code_cache_end,
            rodata_cache_start,
            rodata_cache_end,
        )?;

        let megacore_enabled =
            launch_cfg.megacore_enabled && queue.tensor_core_queue.per_core_rings.len() >= 2;

        Ok(Self {
            device_id: launch_cfg.device_id,
            generation: launch_cfg.generation,
            bootloader_report,
            program_cache,
            queue,
            scratch_hbm_stack_base: scratch_stack_addr,
            megacore_enabled,
        })
    }

    /// Uploads `(imem_bytes, cmem_bytes)` on cache miss (keyed by `fingerprint`) and dispatches
    /// the kernel onto `core_index` with `parameter_hbm_addrs`, awaiting `SyncFlag` completion.
    ///
    /// # Arguments
    ///
    /// * `dma_session` - Active [`PhysicalChipDmaSession`].
    /// * `core_index` - Target `TensorCore` index (`0` for `TC0`, `1` for `TC1`).
    /// * `fingerprint` - `64`-bit Riegeli `HighwayHash64` program fingerprint.
    /// * `imem_bytes` - Encoded `DeepSea` VLIW `IMEM` binary bytes.
    /// * `cmem_bytes` - Constant `CMEM` `.rodata` bytes (may be empty).
    /// * `parameter_hbm_addrs` - Ordered input/output/temp physical HBM byte addresses.
    /// * `timeout` - Maximum wait budget for `completion_state_sync_flag`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::LibTpuError`] if HBM program caching, descriptor DMA, or kernel execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_cached_or_upload_program(
        &mut self,
        dma_session: &mut PhysicalChipDmaSession,
        core_index: u8,
        fingerprint: u64,
        imem_bytes: &[u8],
        cmem_bytes: &[u8],
        parameter_hbm_addrs: &[u64],
        timeout: Duration,
    ) -> LibTpuResult<(CachedPhysicalProgramEntry, bool, ContinuationDispatchReceipt)> {
        let (entry, uploaded_now) = self.program_cache.load_or_upload(
            dma_session,
            fingerprint,
            imem_bytes,
            cmem_bytes,
        )?;
        let receipt = if self.megacore_enabled && core_index == 0 {
            self.queue.enqueue_megacore_tensorcores_and_await(
                dma_session,
                fingerprint,
                entry.imem_hbm_addr.0,
                entry.imem_byte_len,
                entry.cmem_hbm_addr.0,
                self.scratch_hbm_stack_base.0,
                DEFAULT_CONTINUATION_HBM_STACK_BYTES,
                parameter_hbm_addrs,
                timeout,
            )?
        } else {
            let stack_addr = self
                .scratch_hbm_stack_base
                .0
                .saturating_add(u64::from(core_index) * DEFAULT_CONTINUATION_HBM_STACK_BYTES);
            self.queue.enqueue_tensorcore_and_await(
                dma_session,
                core_index,
                fingerprint,
                entry.imem_hbm_addr.0,
                entry.imem_byte_len,
                entry.cmem_hbm_addr.0,
                stack_addr,
                parameter_hbm_addrs,
                timeout,
            )?
        };
        Ok((entry, uploaded_now, receipt))
    }

    /// Replays a raw captured `.imem.bin` payload (`Canary 1`, `REAL_1_TODO_PLAN.md` §8.2) by
    /// hashing it with Riegeli `HighwayHash64` and dispatching it through `ContinuationQueue`.
    ///
    /// # Arguments
    ///
    /// * `dma_session` - Active [`PhysicalChipDmaSession`].
    /// * `core_index` - Target `TensorCore` index (`0` or `1`).
    /// * `raw_imem_bin` - Captured `DeepSea` `.imem.bin` bytes.
    /// * `parameter_hbm_addrs` - Ordered input/output physical HBM byte addresses.
    /// * `timeout` - Completion timeout.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::LibTpuError`] if caching or continuation execution fails.
    pub fn replay_raw_imem_binary(
        &mut self,
        dma_session: &mut PhysicalChipDmaSession,
        core_index: u8,
        raw_imem_bin: &[u8],
        parameter_hbm_addrs: &[u64],
        timeout: Duration,
    ) -> LibTpuResult<ContinuationDispatchReceipt> {
        let fp = riegeli_highwayhash64(raw_imem_bin);
        let (_, _, receipt) = self.execute_cached_or_upload_program(
            dma_session,
            core_index,
            fp,
            raw_imem_bin,
            &[],
            parameter_hbm_addrs,
            timeout,
        )?;
        Ok(receipt)
    }
}
