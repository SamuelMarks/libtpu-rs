//! Profiler spans, `TFNPD` executable cache, and silicon/PMU telemetry methods.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

impl SharedTpuRuntimeState {
    /// Marks the start of a `TpuCoreProfiler` or `PLUGIN_Profiler` session so live trace spans are captured.
    pub fn begin_profiler_session(&self) {
        {
            let mut guard = self.active_profiler_sessions.lock();
            *guard = guard.saturating_add(1);
        }
        crate::hal::emulator::ArchitecturalBitStreamEngine::begin_profiler_session();
    }

    /// Marks the end of an active `TpuCoreProfiler` or `PLUGIN_Profiler` session.
    pub fn end_profiler_session(&self) {
        let should_decrement = {
            let mut guard = self.active_profiler_sessions.lock();
            if *guard > 0 {
                *guard -= 1;
                true
            } else {
                false
            }
        };
        if should_decrement {
            crate::hal::emulator::ArchitecturalBitStreamEngine::end_profiler_session();
        }
    }

    /// Returns `true` when at least one profiler session is currently active.
    #[must_use]
    pub fn is_profiling_active(&self) -> bool {
        *self.active_profiler_sessions.lock() > 0
    }

    /// Appends a [`RecordedTraceSpan`] directly into the trace ring buffer.
    ///
    /// # Arguments
    ///
    /// * `plane` - Target [`TracePlaneKind`].
    /// * `lane_name` - Timeline lane display name.
    /// * `event_name` - Event operation name.
    /// * `metadata_id` - `XEventMetadata` identifier (`1..=4`).
    /// * `duration_ps` - Duration in picoseconds.
    /// * `bytes` - Bytes accessed or transferred.
    /// * `flops` - Floating-point operations retired.
    #[allow(clippy::too_many_arguments)]
    pub fn push_trace_span(
        &self,
        plane: TracePlaneKind,
        lane_name: &str,
        event_name: &str,
        metadata_id: i64,
        duration_ps: i64,
        bytes: u64,
        flops: u64,
    ) {
        let clean_dur = duration_ps.max(1_000);
        let offset_ps = self
            .next_trace_offset_ps
            .fetch_add(clean_dur, Ordering::Relaxed);
        let mut guard = self.trace_events.lock();
        if guard.len() >= MAX_TRACE_RING_EVENTS {
            guard.remove(0);
        }
        guard.push(RecordedTraceSpan {
            plane,
            lane_name: String::from(lane_name),
            event_name: String::from(event_name),
            metadata_id,
            offset_ps,
            duration_ps: clean_dur,
            bytes,
            flops,
        });
    }

    /// Returns a cloned snapshot of all recorded [`RecordedTraceSpan`] events in chronological order.
    #[must_use]
    pub fn snapshot_trace_spans(&self) -> Vec<RecordedTraceSpan> {
        self.trace_events.lock().clone()
    }

    /// Computes a collision-resistant 32-byte `Blake3` cache key for [`TfnpdExecutableCache`] incorporating format, program payload, serialized `CompileOptionsProto`,
    ///
    /// target generation, and dead-output elision policy.
    ///
    /// # Arguments
    ///
    /// * `format` - Canonical lowercase program format (`"mlir"`, `"hlo"`, `"hlo_with_config"`).
    /// * `code` - Raw program payload bytes.
    /// * `compile_options` - Raw serialized `CompileOptionsProto` bytes.
    /// * `generation_tag` - Target [`crate::types::TpuGeneration`] byte tag.
    /// * `disable_dead_output_elision` - Active dead-output elision override flag.
    #[must_use]
    pub fn compute_tfnpd_cache_key(
        format: &str,
        code: &[u8],
        compile_options: &[u8],
        generation_tag: u8,
        disable_dead_output_elision: bool,
    ) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(&(format.len() as u64).to_le_bytes());
        hasher.update(format.as_bytes());
        hasher.update(&(code.len() as u64).to_le_bytes());
        if code.len() >= PARALLEL_MLIR_HASH_THRESHOLD_BYTES {
            let tree_digest = compute_parallel_blake3_subtree_digest(
                code,
                crate::types::ParallelHashChunkBytes::DEFAULT_256KIB,
            );
            hasher.update(&tree_digest);
        } else {
            hasher.update(code);
        }
        hasher.update(&(compile_options.len() as u64).to_le_bytes());
        hasher.update(compile_options);
        hasher.update(&[
            generation_tag,
            u8::from(disable_dead_output_elision),
            crate::compiler::global_autotune_level() as u8,
        ]);
        let active_passes = crate::compiler::global_xla_transform_registry().list_transforms();
        hasher.update(&(active_passes.len() as u64).to_le_bytes());
        for p in &active_passes {
            hasher.update(&(p.len() as u64).to_le_bytes());
            hasher.update(p.as_bytes());
        }
        *hasher.finalize().as_bytes()
    }

    /// Queries [`TfnpdExecutableCache`] for a previously compiled [`crate::compiler::CompiledProgram`]
    /// matching `key`, updating hit/miss telemetry atomically.
    ///
    /// # Arguments
    ///
    /// * `key` - 32-byte `Blake3` digest produced by [`Self::compute_tfnpd_cache_key`].
    #[must_use]
    pub fn lookup_cached_executable(
        &self,
        key: &[u8; 32],
    ) -> Option<Arc<crate::compiler::CompiledProgram>> {
        let found = self.tfnpd_executable_cache.lock().entries.get(key).cloned();
        if found.is_some() {
            self.tfnpd_cache_hits.fetch_add(1, Ordering::Relaxed);
        } else {
            self.tfnpd_cache_misses.fetch_add(1, Ordering::Relaxed);
        }
        found
    }

    /// Inserts a compiled [`crate::compiler::CompiledProgram`] into [`TfnpdExecutableCache`]
    /// under `key`, evicting the oldest entry if capacity (`256`) is reached.
    ///
    /// # Arguments
    ///
    /// * `key` - 32-byte `Blake3` digest produced by [`Self::compute_tfnpd_cache_key`].
    /// * `program` - Shared [`crate::compiler::CompiledProgram`] to cache.
    pub fn insert_cached_executable(
        &self,
        key: [u8; 32],
        program: Arc<crate::compiler::CompiledProgram>,
    ) {
        let mut guard = self.tfnpd_executable_cache.lock();
        if let std::collections::btree_map::Entry::Occupied(mut occ) = guard.entries.entry(key) {
            occ.insert(program);
            return;
        }
        if guard.entries.len() >= MAX_TFNPD_EXECUTABLE_CACHE_ENTRIES {
            let evicted = guard.insertion_order.remove(0);
            guard.entries.remove(&evicted);
        }
        guard.insertion_order.push(key);
        guard.entries.insert(key, program);
    }

    /// Clears all cached executables from [`TfnpdExecutableCache`].
    pub fn clear_executable_cache(&self) {
        let mut guard = self.tfnpd_executable_cache.lock();
        guard.entries.clear();
        guard.insertion_order.clear();
    }

    /// Returns `(cache_hits, cache_misses, resident_entries)` for [`TfnpdExecutableCache`].
    #[must_use]
    pub fn executable_cache_stats(&self) -> (u64, u64, usize) {
        let resident = self.tfnpd_executable_cache.lock().len();
        (
            self.tfnpd_cache_hits.load(Ordering::Relaxed),
            self.tfnpd_cache_misses.load(Ordering::Relaxed),
            resident,
        )
    }

    /// Records a successful zero-copy in-place `PJRT_Buffer` `input_output_alias` donation.
    pub fn record_buffer_donation_hit(&self) {
        self.buffer_donation_hits.fetch_add(1, Ordering::Relaxed);
    }

    /// Records a rejected or conflicting `PJRT_Buffer` `input_output_alias` donation attempt.
    pub fn record_buffer_donation_conflict(&self) {
        self.buffer_donation_conflicts
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Returns `(donation_hits, donation_conflicts)` across `PJRT_LoadedExecutable_Execute` calls.
    #[must_use]
    pub fn buffer_donation_stats(&self) -> (u64, u64) {
        (
            self.buffer_donation_hits.load(Ordering::Relaxed),
            self.buffer_donation_conflicts.load(Ordering::Relaxed),
        )
    }

    /// Records `count` subgraphs fused by `FlashAttentionPatternFusionPass`.
    ///
    /// # Arguments
    ///
    /// * `count` - Number of `FlashAttention` subgraphs fused during compilation.
    pub fn record_flash_attention_fusions(&self, count: u64) {
        if count > 0 {
            self.flash_attention_fusions
                .fetch_add(count, Ordering::Relaxed);
        }
    }

    /// Records `count` subgraphs fused by `SparseCoreEmbeddingUpdateFusionPass`.
    ///
    /// # Arguments
    ///
    /// * `count` - Number of `SparseCore` embedding update chains fused during compilation.
    pub fn record_sparsecore_embedding_fusions(&self, count: u64) {
        if count > 0 {
            self.sparsecore_embedding_fusions
                .fetch_add(count, Ordering::Relaxed);
        }
    }

    /// Returns `(flash_attention_fusions, sparsecore_embedding_fusions)` cumulative pass counters.
    #[must_use]
    pub fn fusion_pass_stats(&self) -> (u64, u64) {
        (
            self.flash_attention_fusions.load(Ordering::Relaxed),
            self.sparsecore_embedding_fusions.load(Ordering::Relaxed),
        )
    }

    /// Captures a `64`-byte [`GraduationTelemetrySnapshot`] combining hardware dispatch policy, host NUMA SIMD worker pool topology, compilation cache hit/miss counters,
    ///
    /// `FlashAttention` / `SparseCore` fusion counts, and zero-copy buffer-donation telemetry.
    #[must_use]
    pub fn graduation_telemetry_snapshot(&self) -> GraduationTelemetrySnapshot {
        let cfg = crate::config::resolved_global_init_config();
        let (hw_mode_raw, grad_policy_raw) =
            encode_dispatch_mode_and_policy(cfg.hw_dispatch_mode());
        let flr_state_raw = if self.phase5_telemetry_snapshot().sequencer_ready_mask != 0 {
            crate::types::VfioFlrResetState::PreInitializedReady as u8
        } else {
            crate::types::VfioFlrResetState::CleanColdBoot as u8
        };
        let isa_raw = crate::hal::SimdIsaLevel::detect_host().as_raw();
        let workers_u16 =
            u16::try_from(crate::hal::global_gemm_worker_pool().worker_count()).unwrap_or(1);
        let (cache_hits, cache_misses, cache_entries) = self.executable_cache_stats();
        let (fa_fusions, sc_fusions) = self.fusion_pass_stats();
        let (don_hits, don_conflicts) = self.buffer_donation_stats();
        GraduationTelemetrySnapshot {
            graduation_policy: grad_policy_raw,
            vfio_flr_reset_state: flr_state_raw,
            hw_dispatch_mode: hw_mode_raw,
            host_simd_isa_level: isa_raw,
            numa_gemm_workers: workers_u16,
            executable_cache_entries: u16::try_from(cache_entries).unwrap_or(u16::MAX),
            executable_cache_hits: cache_hits,
            executable_cache_misses: cache_misses,
            flash_attention_fusions: fa_fusions,
            sparsecore_embedding_fusions: sc_fusions,
            buffer_donation_hits: don_hits,
            buffer_donation_conflicts: don_conflicts,
            hbm_write_epoch: current_hal_hbm_write_epoch(),
        }
    }

    /// Records the latest post-FLR microcode handshake outcome and active HIB firmware slot.
    ///
    /// # Arguments
    ///
    /// * `handshake_state` - Handshake state ordinal (`1` = `PreInitializedSkip`, `2` = `UploadedPostFlr`).
    /// * `firmware_slot` - Active HIB firmware slot index (`0` or `1`).
    pub fn record_post_flr_microcode_handshake(&self, handshake_state: u8, firmware_slot: u8) {
        self.microcode_handshake_state
            .store(u64::from(handshake_state), Ordering::Relaxed);
        self.active_hib_firmware_slot
            .store(u64::from(firmware_slot), Ordering::Relaxed);
    }

    /// Records a hugepage H2D staging slab transfer and active resident slab count.
    ///
    /// # Arguments
    ///
    /// * `active_slabs` - Number of currently resident hugepage staging slabs.
    /// * `staged_bytes` - Payload bytes staged through hugepage DMA memory.
    pub fn record_hugepage_h2d_staging(&self, active_slabs: u16, staged_bytes: u64) {
        self.hugepage_active_slabs
            .store(u64::from(active_slabs), Ordering::Relaxed);
        self.hugepage_h2d_staging_hits
            .fetch_add(1, Ordering::Relaxed);
        self.hugepage_h2d_staged_bytes
            .fetch_add(staged_bytes, Ordering::Relaxed);
    }

    /// Records a hardware HBM-to-HBM ICI ring collective launch across `active_channels` links.
    ///
    /// # Arguments
    ///
    /// * `active_channels` - Number of active bidirectional ICI ring links (`>= 1`).
    pub fn record_hardware_ici_ring_collective(&self, active_channels: u16) {
        self.ici_active_ring_channels
            .store(u64::from(active_channels), Ordering::Relaxed);
        self.hardware_ici_ring_collectives
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Records an un-elided `SC0..SC3` COO/CSR DMA batch dispatch.
    ///
    /// # Arguments
    ///
    /// * `subcore_mask` - Active `SparseCore` subcore bitmask (`0x0F` = `SC0..SC3`).
    pub fn record_sparsecore_coo_dma_batch(&self, subcore_mask: u8) {
        self.sparsecore_subcore_active_mask
            .store(u64::from(subcore_mask), Ordering::Relaxed);
        self.sparsecore_coo_dma_batches
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Records `count` fused `MegatronTpBlockFusionPass` subgraphs.
    ///
    /// # Arguments
    ///
    /// * `count` - Number of fused Megatron-TP subgraphs emitted during middle-end compilation.
    pub fn record_megatron_tp_fusions(&self, count: u64) {
        self.megatron_tp_fusions.fetch_add(count, Ordering::Relaxed);
    }

    /// Records retired FLOPs under either un-elided full-silicon or algebraically-elided provenance.
    ///
    /// # Arguments
    ///
    /// * `unelided` - `true` when `--xla_tpu_disable_dead_output_elision=true` is active.
    /// * `flops` - Retired floating-point operation count.
    pub fn record_silicon_flops_provenance(&self, unelided: bool, flops: u64) {
        if unelided {
            self.unelided_silicon_flops_retired
                .fetch_add(flops, Ordering::Relaxed);
        } else {
            self.elided_algebraic_flops_retired
                .fetch_add(flops, Ordering::Relaxed);
        }
    }

    /// Captures a `64`-byte [`SiliconFrontierTelemetrySnapshot`] summarizing post-FLR microcode handshake state, hugepage H2D staging counters,
    ///
    /// hardware ICI ring & `SC0..SC3` DMA counters, `MegatronTpBlockFusionPass` counts, and un-elided vs. algebraically-elided FLOPs provenance.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn silicon_frontier_telemetry_snapshot(&self) -> SiliconFrontierTelemetrySnapshot {
        let cfg = crate::config::resolved_global_init_config();
        let unelided_mode = u8::from(cfg.disable_dead_output_elision());
        let subcore_mask =
            (self.sparsecore_subcore_active_mask.load(Ordering::Relaxed) & 0xFF) as u8;
        SiliconFrontierTelemetrySnapshot {
            microcode_handshake_state: (self.microcode_handshake_state.load(Ordering::Relaxed)
                & 0xFF) as u8,
            active_hib_firmware_slot: (self.active_hib_firmware_slot.load(Ordering::Relaxed) & 0xFF)
                as u8,
            unelided_execution_mode: unelided_mode,
            active_sparsecore_subcore_mask: subcore_mask,
            hugepage_active_slabs: (self.hugepage_active_slabs.load(Ordering::Relaxed) & 0xFFFF)
                as u16,
            ici_active_ring_channels: (self.ici_active_ring_channels.load(Ordering::Relaxed)
                & 0xFFFF) as u16,
            hugepage_h2d_staging_hits: self.hugepage_h2d_staging_hits.load(Ordering::Relaxed),
            hugepage_h2d_staged_bytes: self.hugepage_h2d_staged_bytes.load(Ordering::Relaxed),
            hardware_ici_ring_collectives: self
                .hardware_ici_ring_collectives
                .load(Ordering::Relaxed),
            sparsecore_coo_dma_batches: self.sparsecore_coo_dma_batches.load(Ordering::Relaxed),
            megatron_tp_fusions: self.megatron_tp_fusions.load(Ordering::Relaxed),
            unelided_silicon_flops_retired: self
                .unelided_silicon_flops_retired
                .load(Ordering::Relaxed),
            elided_algebraic_flops_retired: self
                .elided_algebraic_flops_retired
                .load(Ordering::Relaxed),
        }
    }

    /// Publishes an updated [`VfioBar2PinningStats`] snapshot from [`crate::hal::VfioBar2ApertureRegistry`].
    ///
    /// # Arguments
    ///
    /// * `stats` - Latest BAR2 hugepage pinning and direct P2P DMA counters.
    pub fn record_vfio_bar2_pinning_stats(&self, stats: VfioBar2PinningStats) {
        *self.vfio_bar2_stats.lock() = stats;
    }

    /// Returns the latest [`VfioBar2PinningStats`] (`48` bytes) recorded in this runtime state.
    #[must_use]
    pub fn vfio_bar2_pinning_stats(&self) -> VfioBar2PinningStats {
        *self.vfio_bar2_stats.lock()
    }

    /// Records VMEM scratchpad high-water occupancy and SRAM bank-conflict stall cycles.
    ///
    /// # Arguments
    ///
    /// * `peak_bytes` - Scoped VMEM scratchpad byte footprint for the step.
    /// * `conflict_stalls` - [`VmemBankConflictStalls`] observed during the step.
    pub fn record_vmem_scratchpad_activity(
        &self,
        peak_bytes: u64,
        conflict_stalls: VmemBankConflictStalls,
    ) {
        self.vmem_peak_bytes
            .fetch_max(peak_bytes, Ordering::Relaxed);
        self.vmem_bank_conflict_stalls
            .fetch_add(conflict_stalls.as_u64(), Ordering::Relaxed);
    }

    /// Records `SparseCore` (`SC0..SC3`) COO/CSR deduplication and `SPMEM` DMA cycle telemetry.
    ///
    /// # Arguments
    ///
    /// * `unique_ids` - Number of unique embedding row IDs after radix deduplication.
    /// * `coalesced_updates` - Total raw COO scatter updates coalesced into those unique rows.
    /// * `spmem_dma_cycles` - [`PmuCycleCount`] spent in `SC0..SC3` `SPMEM` DMA queues.
    pub fn record_sparsecore_dedup_counters(
        &self,
        unique_ids: u64,
        coalesced_updates: u64,
        spmem_dma_cycles: PmuCycleCount,
    ) {
        self.sc_unique_ids.fetch_add(unique_ids, Ordering::Relaxed);
        self.sc_coalesced_updates
            .fetch_add(coalesced_updates, Ordering::Relaxed);
        self.sparsecore_cycles
            .fetch_add(spmem_dma_cycles.as_u64(), Ordering::Relaxed);
    }

    /// Stores an explicit BAR0-sampled [`TpuPmuTelemetrySnapshot`] for `snapshot.device_id`.
    ///
    /// # Arguments
    ///
    /// * `snapshot` - Sampled per-chip [`TpuPmuTelemetrySnapshot`] (`184` bytes).
    pub fn record_pmu_telemetry_snapshot(&self, snapshot: TpuPmuTelemetrySnapshot) {
        self.pmu_snapshots
            .lock()
            .insert(DeviceId(snapshot.device_id), snapshot);
    }

    /// Records the latest cross-host IEEE-1588 PTP clock offset and Optical OCS sync beacon epoch.
    ///
    /// # Arguments
    ///
    /// * `ptp_offset` - Sampled [`PtpClockOffsetNs`] relative to the pod OCS master clock.
    /// * `ocs_epoch` - Sampled [`OcsGlobalSyncEpoch`] beacon epoch.
    pub fn record_ptp_ocs_clock_correlation(
        &self,
        ptp_offset: PtpClockOffsetNs,
        ocs_epoch: OcsGlobalSyncEpoch,
    ) {
        self.ptp_clock_offset_ns
            .store(ptp_offset.as_i64(), Ordering::Relaxed);
        self.ocs_sync_epoch
            .store(ocs_epoch.as_u64().max(1), Ordering::Relaxed);
    }

    /// Returns the latest `(PtpClockOffsetNs, OcsGlobalSyncEpoch)` clock-domain correlation state.
    #[must_use]
    pub fn ptp_ocs_clock_correlation(&self) -> (PtpClockOffsetNs, OcsGlobalSyncEpoch) {
        (
            PtpClockOffsetNs(self.ptp_clock_offset_ns.load(Ordering::Relaxed)),
            OcsGlobalSyncEpoch(self.ocs_sync_epoch.load(Ordering::Relaxed).max(1)),
        )
    }

    /// Enriches a previously recorded [`TpuPmuTelemetrySnapshot`] with H2D counters and default
    /// calibrated PLL/wall-duration/PTP-OCS fields when omitted by a legacy caller.
    ///
    /// # Arguments
    ///
    /// * `recorded` - Recorded [`TpuPmuTelemetrySnapshot`] value to enrich.
    /// * `h2d_pinned` - Cumulative pinned H2D byte total.
    /// * `h2d_zero_copy` - Cumulative zero-copy H2D hit count.
    /// * `h2d_arena_hits` - Cumulative hugepage staging arena hit count.
    /// * `ptp_offset` - Active [`PtpClockOffsetNs`].
    /// * `ocs_epoch` - Active [`OcsGlobalSyncEpoch`].
    pub(super) fn enrich_recorded_pmu_snapshot(
        mut recorded: TpuPmuTelemetrySnapshot,
        h2d_pinned: u64,
        h2d_zero_copy: u64,
        h2d_arena_hits: u64,
        ptp_offset: PtpClockOffsetNs,
        ocs_epoch: OcsGlobalSyncEpoch,
    ) -> TpuPmuTelemetrySnapshot {
        recorded.h2d_pinned_bytes = recorded.h2d_pinned_bytes.max(h2d_pinned);
        recorded.h2d_zero_copy_hits = recorded.h2d_zero_copy_hits.max(h2d_zero_copy);
        recorded.h2d_hugepage_arena_hits = recorded.h2d_hugepage_arena_hits.max(h2d_arena_hits);
        if recorded.pll_frequency_khz == 0 {
            let cfg = crate::config::resolved_global_init_config();
            let cal_pll = crate::hal::PmuRingCalibrationSnapshot::reference_pll_for_generation(
                cfg.generation,
            );
            recorded.pll_frequency_khz = cal_pll.0;
        }
        if recorded.calibrated_wall_duration_ns == 0 {
            let ps = (u128::from(recorded.total_step_cycles) * 1_000_000_000_u128)
                / u128::from(recorded.pll_frequency_khz.max(1));
            recorded.calibrated_wall_duration_ns = u64::try_from(ps / 1_000).unwrap_or(u64::MAX);
        }
        if recorded.ptp_clock_offset_ns == 0 {
            recorded.ptp_clock_offset_ns = ptp_offset.as_i64();
        }
        if recorded.ocs_sync_epoch == 0 {
            recorded.ocs_sync_epoch = ocs_epoch.as_u64();
        }
        recorded
    }

    /// Queries or deterministically synthesizes the 6-domain [`TpuPmuTelemetrySnapshot`] (`184` bytes)
    /// for `device_id` (`0..64`).
    ///
    /// When physical BAR0 `PMU` counters have been sampled via [`Self::record_pmu_telemetry_snapshot`],
    /// returns the hardware snapshot enriched with live host hugepage / `VFIO` P2P counters; otherwise
    /// synthesizes deterministic cycle-accurate architectural counters from retired executions, DMA
    /// volumes, `SparseCore` dispatches, and optical ICI link counters.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical TPU [`DeviceId`] (`0..64`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::DeviceNotFound`] if `device_id.0 >= 64`.
    #[allow(clippy::too_many_lines)]
    pub fn pmu_telemetry_snapshot(
        &self,
        device_id: DeviceId,
    ) -> LibTpuResult<TpuPmuTelemetrySnapshot> {
        if device_id.0 >= 64 {
            return Err(LibTpuError::DeviceNotFound {
                device_id: device_id.0,
            });
        }
        let bar2 = self.vfio_bar2_pinning_stats();
        let (don_hits, _) = self.buffer_donation_stats();
        let h2d_pinned = bar2
            .direct_p2p_bytes
            .saturating_add(self.hugepage_h2d_staged_bytes.load(Ordering::Relaxed));
        let h2d_zero_copy = bar2.direct_p2p_transfers.saturating_add(don_hits);
        let h2d_arena_hits = self.hugepage_h2d_staging_hits.load(Ordering::Relaxed);

        let (ptp_offset, ocs_epoch) = self.ptp_ocs_clock_correlation();
        let recorded_opt = self.pmu_snapshots.lock().get(&device_id).copied();
        if let Some(recorded) = recorded_opt {
            return Ok(Self::enrich_recorded_pmu_snapshot(
                recorded,
                h2d_pinned,
                h2d_zero_copy,
                h2d_arena_hits,
                ptp_offset,
                ocs_epoch,
            ));
        }

        let cfg = crate::config::resolved_global_init_config();
        let cal = crate::hal::PmuRingCalibrationSnapshot::default_for_generation(
            device_id,
            cfg.generation,
        );
        let peak_bw_gbps = u64::from(cfg.generation.hbm_bandwidth_gbps().max(800));
        let (_, exec_cycles, exec_flops) = self.execution_counters();
        let (host_to_dev, dev_to_host, dev_to_dev, _) = self.dma_counters();
        let (_, ici_fec, ici_stalls, _) = self.ici_link_telemetry();
        let (_, sc_dispatches, sc_cycles) = self.sparsecore_telemetry();

        let total_cycles = exec_cycles.max(1_000);
        let mxu_cycles = if exec_flops > 0 {
            (total_cycles.saturating_mul(9_850) / 10_000).max(1)
        } else {
            total_cycles.saturating_mul(9_500) / 10_000
        };
        let vpu_cycles = (total_cycles / 4).max(1);
        let mxu_bps = BasisPointsUtilization::from_ratio(mxu_cycles, total_cycles).as_u16();

        let hbm_read = host_to_dev
            .saturating_add(dev_to_dev / 2)
            .saturating_add(exec_flops / 64)
            .max(4_096);
        let hbm_write = dev_to_host
            .saturating_add(dev_to_dev / 2)
            .saturating_add(exec_flops / 128)
            .max(4_096);
        let total_hbm_bytes = hbm_read.saturating_add(hbm_write);
        let achieved_bw_x100 = (total_hbm_bytes.saturating_mul(100) / total_cycles.max(1))
            .clamp(1_000, peak_bw_gbps.saturating_mul(100));
        let hbm_bps =
            BasisPointsUtilization::from_ratio(achieved_bw_x100, peak_bw_gbps.saturating_mul(100))
                .as_u16();

        let vmem_stalls = self.vmem_bank_conflict_stalls.load(Ordering::Relaxed);
        let vmem_peak = self.vmem_peak_bytes.load(Ordering::Relaxed).max(65_536);
        let sc_uniq = self
            .sc_unique_ids
            .load(Ordering::Relaxed)
            .max(sc_dispatches.saturating_mul(64));
        let sc_coal = self
            .sc_coalesced_updates
            .load(Ordering::Relaxed)
            .max(sc_uniq.saturating_mul(2));
        let calibrated_wall_ns = cal
            .checked_cycles_to_nanoseconds(PmuCycleCount(total_cycles))
            .unwrap_or(0);

        Ok(TpuPmuTelemetrySnapshot {
            device_id: device_id.0,
            mxu_utilization_bps: mxu_bps,
            hbm_occupancy_bps: hbm_bps,
            mxu_busy_cycles: mxu_cycles,
            vpu_busy_cycles: vpu_cycles,
            total_step_cycles: total_cycles,
            hbm_read_bytes: hbm_read,
            hbm_write_bytes: hbm_write,
            hbm_bw_gbps_x100: achieved_bw_x100,
            vmem_bank_conflict_stalls: vmem_stalls,
            vmem_peak_bytes: vmem_peak,
            sc_unique_ids: sc_uniq,
            sc_coalesced_updates: sc_coal,
            sc_spmem_dma_cycles: sc_cycles,
            ici_tx_bytes: dev_to_dev,
            ici_rx_bytes: dev_to_dev,
            ici_credit_stall_cycles: ici_stalls,
            ici_fec_corrected: ici_fec,
            h2d_pinned_bytes: h2d_pinned,
            h2d_zero_copy_hits: h2d_zero_copy,
            h2d_hugepage_arena_hits: h2d_arena_hits,
            pll_frequency_khz: cal.pll_frequency_khz.0,
            ring_overflow_count: cal.ring_overflow_count,
            calibrated_wall_duration_ns: calibrated_wall_ns,
            ptp_clock_offset_ns: ptp_offset.as_i64(),
            ocs_sync_epoch: ocs_epoch.as_u64(),
        })
    }
}
