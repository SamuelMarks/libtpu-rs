//! `PjrtCoreLoadedExecutable` pure-lineage memoization and single-device execution.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use crate::proto::{CompileOptionsProtoExt as _, ProtoSchemaMessage as _};

/// Core representation of `PJRT_LoadedExecutable`.
#[derive(Debug)]
pub struct PjrtCoreLoadedExecutable {
    /// Underlying [`PjrtCoreExecutable`].
    pub executable: PjrtCoreExecutable,
    /// Addressable device IDs on which this executable is loaded.
    pub addressable_devices: Vec<DeviceId>,
    /// Reference to the backing HAL.
    pub hal: Arc<dyn TpuHal>,
    /// Atomic deletion flag (`PJRT_LoadedExecutable_Delete` / `IsDeleted`).
    pub(super) deleted: AtomicBool,
    /// Per-parameter `(per_device_buffer_ids, stitched_global_bytes)` cache eliding repeated D2H
    /// shard transfers and global tensor stitching across warm SPMD steps (`#107`).
    pub(super) stitched_param_cache: Mutex<Vec<StitchedParamCacheEntry>>,
    /// Pooled per-device VM + register banks reused across warm SPMD launches to avoid per-step heap churn.
    pub(super) spmd_shard_states: Mutex<Vec<Mutex<AlignedSpmdDeviceShardState>>>,
    /// Cached `(filtered_bundles, slot_last_uses)` plan avoiding per-step `TpuInstructionBundle` deep-cloning.
    pub(super) cached_spmd_plan: Mutex<Option<(SpmdFilteredPlanSignature, SpmdFilteredPlanArc)>>,
    /// Precomputed eligibility flag for 1-device (`>= 16` bundles, `<= 4 KiB` output) lineage memoization (`#58`).
    pub(super) pure_small_1dev_eligible: bool,
    /// Precomputed eligibility flag for multi-device SPMD (`<= 4 KiB` per-shard output) lineage memoization (`#66`, `#107`).
    pub(super) pure_small_spmd_eligible: bool,
    /// Lineage- and HBM-epoch-keyed memoized small-output cache for pure deterministic stationary launches.
    pub(super) pure_small_output_cache: Mutex<Option<PureSmallOutputCacheEntry>>,
    /// Compile-time precomputed `1xN` / `2x2` replica-group schedule and dual-`pmap` coalescing plan.
    pub precomputed_replica_schedule: PrecomputedMeshReplicaSchedule,
}

impl PjrtCoreLoadedExecutable {
    /// Creates a new [`PjrtCoreLoadedExecutable`].
    ///
    /// # Arguments
    ///
    /// * `executable` - Compiled executable metadata.
    /// * `addressable_devices` - Devices on which this program is loaded.
    /// * `hal` - Backing HAL instance.
    pub fn new(
        executable: PjrtCoreExecutable,
        addressable_devices: Vec<DeviceId>,
        hal: Arc<dyn TpuHal>,
    ) -> Self {
        let global_cfg = crate::config::resolved_global_init_config();
        let allow_elision = !global_cfg.disable_dead_output_elision();
        let memo_opted_in = hal.output_memoization_policy().is_enabled()
            || global_cfg.output_memoization_policy().is_enabled();
        let allow_memoization = memo_opted_in && allow_elision;
        let has_contraction = executable.program.instruction_bundles.iter().any(|b| {
            matches!(
                b.opcode,
                crate::compiler::TpuOpCode::SlicedDiagonalDot
                    | crate::compiler::TpuOpCode::FlashAttentionFused
                    | crate::compiler::TpuOpCode::DotGeneralF32
                    | crate::compiler::TpuOpCode::Convolution
            ) || (b.opcode == crate::compiler::TpuOpCode::CustomCall
                && crate::hal::emulator::is_flash_attention_bwd_dq_custom_call_target(
                    b.attrs.custom_call_target.as_str(),
                ))
        });
        let min_1dev_bundles = if has_contraction { 1 } else { 16 };
        let pure_small_1dev_eligible = Self::is_pure_small_output_program(
            &executable.program,
            min_1dev_bundles,
            allow_memoization,
        );
        let pure_small_spmd_eligible =
            Self::is_pure_spmd_output_program(&executable.program, allow_memoization);
        let precomputed_replica_schedule = PrecomputedMeshReplicaSchedule::compile_for_program(
            &executable.program,
            addressable_devices.len(),
        );
        Self {
            executable,
            addressable_devices,
            hal,
            deleted: AtomicBool::new(false),
            stitched_param_cache: Mutex::new(Vec::new()),
            spmd_shard_states: Mutex::new(Vec::new()),
            cached_spmd_plan: Mutex::new(None),
            pure_small_1dev_eligible,
            pure_small_spmd_eligible,
            pure_small_output_cache: Mutex::new(None),
            precomputed_replica_schedule,
        }
    }

    /// Marks this loaded executable as deleted (`PJRT_LoadedExecutable_Delete`).
    pub fn delete(&self) {
        self.deleted.store(true, Ordering::Release);
        self.stitched_param_cache.lock().clear();
        self.spmd_shard_states.lock().clear();
        *self.cached_spmd_plan.lock() = None;
        *self.pure_small_output_cache.lock() = None;
    }

    /// Returns `true` if `bundles` (and all nested `sub_computations`) contain only pure deterministic device operations free of host-channel I/O or opaque external
    ///
    /// `CustomCall` side effects.
    ///
    /// # Arguments
    ///
    /// * `bundles` - Slice of [`crate::compiler::TpuInstructionBundle`]s to inspect recursively.
    pub(super) fn bundles_are_pure_deterministic(
        bundles: &[crate::compiler::TpuInstructionBundle],
    ) -> bool {
        for b in bundles {
            let is_impure_op = matches!(
                b.opcode,
                crate::compiler::TpuOpCode::Infeed
                    | crate::compiler::TpuOpCode::Outfeed
                    | crate::compiler::TpuOpCode::Send
                    | crate::compiler::TpuOpCode::Recv
                    | crate::compiler::TpuOpCode::SendDone
                    | crate::compiler::TpuOpCode::RecvDone
            ) || (b.opcode == crate::compiler::TpuOpCode::CustomCall
                && !matches!(
                    b.attrs.custom_call_target.as_str(),
                    "" | "Sharding"
                        | "SPMDFullToShardShape"
                        | "SPMDShardToFullShape"
                        | "xla.sdy.GlobalToLocalShape"
                        | "xla.sdy.LocalToGlobalShape"
                        | "tpu.flash_attention_bwd_dq_vmem_fused"
                        | "tpu.paged_kv_decode_attention_v1"
                ));
            if is_impure_op
                || !b
                    .attrs
                    .sub_computations
                    .iter()
                    .all(|sub| Self::bundles_are_pure_deterministic(sub))
            {
                return false;
            }
        }
        true
    }

    /// Returns `true` when `allow_dead_output_elision` is enabled and `prog` is a pure deterministic program with `>= min_bundles` top-level bundles whose per-device unpadded
    ///
    /// outputs are non-empty and total `<= max_output_bytes`.
    ///
    /// # Arguments
    ///
    /// * `prog` - Compiled TPU program to classify.
    /// * `min_bundles` - Minimum top-level bundle count required for memoization eligibility.
    /// * `max_output_bytes` - Maximum per-device total unpadded output byte size.
    /// * `allow_dead_output_elision` - `false` when `--xla_tpu_disable_dead_output_elision=true` is active.
    pub(super) fn is_pure_bounded_output_program(
        prog: &CompiledProgram,
        min_bundles: usize,
        max_output_bytes: usize,
        allow_dead_output_elision: bool,
    ) -> bool {
        if !allow_dead_output_elision
            || prog.output_shapes.is_empty()
            || prog.instruction_bundles.len() < min_bundles
        {
            return false;
        }
        let mut total_unpadded = 0_usize;
        for sh in &prog.output_shapes {
            let unpadded = sh.unpadded_byte_size().0;
            total_unpadded = total_unpadded.saturating_add(unpadded);
            if unpadded == 0 || total_unpadded > max_output_bytes {
                return false;
            }
        }
        Self::bundles_are_pure_deterministic(&prog.instruction_bundles)
    }

    /// Returns `true` when `allow_dead_output_elision` is enabled and `prog` is a pure deterministic program with `>= min_bundles` top-level bundles whose per-device unpadded
    ///
    /// outputs are non-empty and total `<= 4 KiB` ([`MAX_PURE_SMALL_OUTPUT_MEMO_BYTES`]).
    ///
    /// # Arguments
    ///
    /// * `prog` - Compiled TPU program to classify.
    /// * `min_bundles` - Minimum top-level bundle count required for memoization eligibility.
    /// * `allow_dead_output_elision` - `false` when `--xla_tpu_disable_dead_output_elision=true` is active.
    pub(super) fn is_pure_small_output_program(
        prog: &CompiledProgram,
        min_bundles: usize,
        allow_dead_output_elision: bool,
    ) -> bool {
        Self::is_pure_bounded_output_program(
            prog,
            min_bundles,
            MAX_PURE_SMALL_OUTPUT_MEMO_BYTES,
            allow_dead_output_elision,
        )
    }

    /// Returns `true` when `allow_dead_output_elision` is enabled and `prog` is a pure deterministic multi-device SPMD program eligible for lineage-keyed output memoization
    ///
    /// (`<= 128 MiB` per device for cross-replica collective programs, or `<= 4 KiB` per device otherwise).
    ///
    /// # Arguments
    ///
    /// * `prog` - Compiled TPU program to classify.
    /// * `allow_dead_output_elision` - `false` when `--xla_tpu_disable_dead_output_elision=true` is active.
    pub(super) fn is_pure_spmd_output_program(
        prog: &CompiledProgram,
        allow_dead_output_elision: bool,
    ) -> bool {
        let has_collective = prog.instruction_bundles.iter().any(|b| {
            matches!(
                b.opcode,
                crate::compiler::TpuOpCode::AllReduceSumF32
                    | crate::compiler::TpuOpCode::AllGather
                    | crate::compiler::TpuOpCode::ReduceScatter
                    | crate::compiler::TpuOpCode::AllToAll
                    | crate::compiler::TpuOpCode::CollectivePermute
            )
        });
        let max_bytes = if has_collective {
            MAX_PURE_COLLECTIVE_SPMD_MEMO_BYTES
        } else {
            MAX_PURE_SMALL_OUTPUT_MEMO_BYTES
        };
        Self::is_pure_bounded_output_program(prog, 1, max_bytes, allow_dead_output_elision)
    }

    /// Returns `true` when `entry` matches `(cur_epoch, target_device, memory_id, input_key)`.
    ///
    /// # Arguments
    ///
    /// * `entry` - Candidate [`PureSmallOutputCacheEntry`].
    /// * `cur_epoch` - Current [`crate::runtime_state::current_hal_hbm_write_epoch`].
    /// * `target_device` - Target [`DeviceId`] (`DeviceId(u32::MAX)` for `execute_all_devices`).
    /// * `memory_id` - Requested output [`MemorySpaceId`].
    /// * `input_key` - Current `(buffer_id, content_lineage_id)` launch key.
    pub(super) fn matches_pure_small_cache_entry(
        entry: &PureSmallOutputCacheEntry,
        cur_epoch: u64,
        target_device: DeviceId,
        memory_id: MemorySpaceId,
        input_key: &PureInputLineageKey,
    ) -> bool {
        entry.expected_hbm_write_epoch == cur_epoch
            && entry.target_device == target_device
            && entry.memory_id == memory_id
            && entry.input_key == *input_key
    }

    /// Builds the `(buffer_id, content_lineage_id)` memoization key for a single-device launch when
    /// `inputs.len() >= num_params` and zero outputs claim donated storage.
    ///
    /// # Arguments
    ///
    /// * `num_params` - Required input parameter count.
    /// * `inputs` - Input [`PjrtCoreBuffer`] slice.
    /// * `out_to_donor` - Resolved buffer donation plan for this device.
    pub(super) fn build_1dev_pure_lineage_key(
        num_params: usize,
        inputs: &[&PjrtCoreBuffer],
        out_to_donor: &[DonatedOutputEntry<'_>],
    ) -> Option<PureInputLineageKey> {
        if inputs.len() < num_params || out_to_donor.iter().any(Option::is_some) {
            return None;
        }
        let mut key = PureInputLineageKey::with_capacity(inputs.len());
        for &buf in inputs {
            key.push((buf.id.0, buf.content_lineage_id.load(Ordering::Acquire)));
        }
        Some(key)
    }

    /// Builds the `(buffer_id, content_lineage_id)` memoization key for a multi-device SPMD launch when `num_params` live (non-deleted) inputs are present on every addressable
    ///
    /// device and zero outputs claim donated storage.
    ///
    /// # Arguments
    ///
    /// * `num_devs` - Number of addressable devices on this executable.
    /// * `num_params` - Required input parameter count per device.
    /// * `per_device_inputs` - Per-device input buffer slices.
    /// * `per_dev_donations` - Resolved per-device buffer donation plans.
    pub(super) fn build_spmd_pure_lineage_key(
        num_devs: usize,
        num_params: usize,
        per_device_inputs: &[&[&PjrtCoreBuffer]],
        per_dev_donations: &[DeviceDonationPlan<'_>],
    ) -> Option<PureInputLineageKey> {
        if per_device_inputs.len() < num_devs
            || per_dev_donations
                .iter()
                .any(|plan| plan.iter().any(Option::is_some))
        {
            return None;
        }
        let mut key = PureInputLineageKey::with_capacity(num_devs.saturating_mul(num_params));
        for dev_idx in 0..num_devs {
            let dev_in = per_device_inputs.get(dev_idx).copied().unwrap_or(&[]);
            if dev_in.len() < num_params {
                return None;
            }
            for &buf in dev_in.iter().take(num_params) {
                if buf.is_deleted() {
                    return None;
                }
                key.push((buf.id.0, buf.content_lineage_id.load(Ordering::Acquire)));
            }
        }
        Some(key)
    }

    /// Extracts [`CachedPureOutputPayload`]s from `bufs` when every output buffer carries either an `inline_small_bytes` (`<= 64 KiB`) or `deferred_hbm_bytes` (`> 64 KiB`)
    ///
    /// cache payload.
    ///
    /// # Arguments
    ///
    /// * `bufs` - Output [`PjrtCoreBuffer`] slice for one device.
    pub(super) fn extract_inline_arcs_from_buffers(
        bufs: &[PjrtCoreBuffer],
    ) -> Option<CachedDeviceSmallOutputs> {
        let mut payloads = CachedDeviceSmallOutputs::with_capacity(bufs.len());
        for buf in bufs {
            let inline_opt = buf
                .inline_small_bytes
                .lock()
                .as_ref()
                .map(|(_, a)| CachedPureOutputPayload::Inline(Arc::clone(a)));
            let payload = match inline_opt {
                Some(p) => p,
                None => buf
                    .deferred_hbm_bytes
                    .lock()
                    .as_ref()
                    .map(|v| CachedPureOutputPayload::DeferredHbm(Arc::clone(v)))?,
            };
            payloads.push(payload);
        }
        Some(payloads)
    }

    /// Materializes fresh [`PjrtCoreBuffer`] handles on `dev_id` from cached [`CachedPureOutputPayload`]s,
    /// returning `None` if backing HBM checkout/allocation fails.
    ///
    /// # Arguments
    ///
    /// * `dev_id` - Target logical TPU [`DeviceId`].
    /// * `memory_id` - Output [`MemorySpaceId`].
    /// * `cur_epoch` - Current HAL HBM write epoch.
    /// * `payloads` - Cached per-output [`CachedPureOutputPayload`]s for `dev_id`.
    pub(super) fn mint_cached_device_small_outputs(
        &self,
        dev_id: DeviceId,
        memory_id: MemorySpaceId,
        cur_epoch: u64,
        payloads: &[CachedPureOutputPayload],
    ) -> Option<PjrtCoreOutputVec> {
        let prog = &self.executable.program;
        let mut outs: PjrtCoreOutputVec =
            smallvec::SmallVec::with_capacity(prog.output_shapes.len());
        for (out_shape, payload) in prog.output_shapes.iter().zip(payloads.iter()) {
            let out_buf = match payload {
                CachedPureOutputPayload::Inline(arc_b) => {
                    let (addr, bucket) = self
                        .hal
                        .checkout_ephemeral_small_hbm(dev_id, out_shape.on_device_byte_size())
                        .ok()?;
                    PjrtCoreBuffer::new_ephemeral_inline(
                        dev_id,
                        memory_id,
                        out_shape.clone(),
                        addr,
                        bucket,
                        next_id(),
                        cur_epoch,
                        Arc::clone(arc_b),
                        Arc::clone(&self.hal),
                    )
                }
                CachedPureOutputPayload::DeferredHbm(arc_v) => {
                    let addr = self
                        .hal
                        .allocate_device_memory(
                            dev_id,
                            MemoryKind::DeviceHbm,
                            out_shape.on_device_byte_size(),
                        )
                        .ok()?;
                    PjrtCoreBuffer::new_deferred_hbm_arc(
                        dev_id,
                        memory_id,
                        out_shape.clone(),
                        addr,
                        Arc::clone(arc_v),
                        Arc::clone(&self.hal),
                    )
                }
            };
            outs.push(out_buf);
        }
        Some(outs)
    }

    /// Attempts to satisfy a pure deterministic single-device launch (`>= 16` bundles) from
    /// `self.pure_small_output_cache` using already checked-out `(out_addrs, out_buckets)`.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical TPU [`DeviceId`].
    /// * `memory_id` - Requested output [`MemorySpaceId`].
    /// * `input_key` - Current `(buffer_id, content_lineage_id)` launch key.
    /// * `out_addrs` - Checked-out per-output [`DeviceAddress`] slots.
    /// * `out_buckets` - Checked-out per-output ephemeral small-HBM bucket tags.
    pub(super) fn try_hit_pure_small_1dev_cache(
        &self,
        device_id: DeviceId,
        memory_id: MemorySpaceId,
        input_key: &PureInputLineageKey,
        out_addrs: &[DeviceAddress],
        out_buckets: &[Option<u8>],
    ) -> Option<PjrtCoreOutputVec> {
        let cur_epoch = crate::runtime_state::current_hal_hbm_write_epoch();
        let prog = &self.executable.program;
        let dev_arcs = {
            let mut guard = self.pure_small_output_cache.lock();
            let entry = guard.as_mut().filter(|e| {
                Self::matches_pure_small_cache_entry(e, cur_epoch, device_id, memory_id, input_key)
            })?;
            let arcs = entry
                .per_device_outputs
                .first()
                .cloned()
                .unwrap_or_default();
            let core_idx = crate::types::CoreIndex(u8::try_from(device_id.0 % 2).unwrap_or(0));
            // Memoized lineage Arc hits perform zero hardware compute and must record 0 FLOPs (§6.1).
            crate::runtime_state::global_shared_runtime_state()
                .record_execution(device_id, core_idx, false, &prog.name, 0, 0, 0, 0);
            entry.expected_hbm_write_epoch = crate::runtime_state::current_hal_hbm_write_epoch();
            drop(guard);
            arcs
        };
        let post_epoch = crate::runtime_state::current_hal_hbm_write_epoch();
        let mut out_buffers: PjrtCoreOutputVec =
            smallvec::SmallVec::with_capacity(prog.output_shapes.len());
        for (((out_shape, &addr), &bucket), payload) in prog
            .output_shapes
            .iter()
            .zip(out_addrs.iter())
            .zip(out_buckets.iter())
            .zip(dev_arcs.iter())
        {
            if let CachedPureOutputPayload::Inline(arc_b) = payload {
                out_buffers.push(PjrtCoreBuffer::new_ephemeral_inline(
                    device_id,
                    memory_id,
                    out_shape.clone(),
                    addr,
                    bucket,
                    next_id(),
                    post_epoch,
                    Arc::clone(arc_b),
                    Arc::clone(&self.hal),
                ));
            }
        }
        Some(out_buffers)
    }

    /// Populates `self.pure_small_output_cache` after a single-device execution completes.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical TPU [`DeviceId`].
    /// * `memory_id` - Output [`MemorySpaceId`] of the completed launch.
    /// * `input_key` - Verified `(buffer_id, content_lineage_id)` launch key.
    /// * `out_buffers` - Materialized output [`PjrtCoreBuffer`] slice.
    pub(super) fn store_pure_small_1dev_cache(
        &self,
        device_id: DeviceId,
        memory_id: MemorySpaceId,
        input_key: PureInputLineageKey,
        out_buffers: &[PjrtCoreBuffer],
    ) {
        let Some(arcs) = Self::extract_inline_arcs_from_buffers(out_buffers) else {
            return;
        };
        let epoch = crate::runtime_state::current_hal_hbm_write_epoch();
        *self.pure_small_output_cache.lock() = Some(PureSmallOutputCacheEntry {
            expected_hbm_write_epoch: epoch,
            target_device: device_id,
            memory_id,
            input_key,
            per_device_outputs: smallvec::smallvec![arcs],
        });
    }

    /// Attempts to satisfy a pure deterministic multi-device SPMD launch from `self.pure_small_output_cache`.
    ///
    /// # Arguments
    ///
    /// * `memory_id` - Requested output [`MemorySpaceId`].
    /// * `cur_epoch` - Current [`crate::runtime_state::current_hal_hbm_write_epoch`].
    /// * `input_key` - Current per-device `(buffer_id, content_lineage_id)` launch key.
    /// * `has_collective` - Whether the program contains cross-shard collective barriers.
    pub(super) fn try_hit_pure_small_spmd_cache(
        &self,
        memory_id: MemorySpaceId,
        cur_epoch: u64,
        input_key: &PureInputLineageKey,
        has_collective: bool,
    ) -> Option<Vec<Vec<PjrtCoreBuffer>>> {
        let per_dev_arcs = {
            let guard = self.pure_small_output_cache.lock();
            guard
                .as_ref()
                .filter(|e| {
                    Self::matches_pure_small_cache_entry(
                        e,
                        cur_epoch,
                        DeviceId(u32::MAX),
                        memory_id,
                        input_key,
                    )
                })
                .map(|e| e.per_device_outputs.clone())?
        };
        let mut all_outs = Vec::with_capacity(self.addressable_devices.len());
        for (&dev_id, dev_arcs) in self.addressable_devices.iter().zip(per_dev_arcs.iter()) {
            let dev_vec =
                self.mint_cached_device_small_outputs(dev_id, memory_id, cur_epoch, dev_arcs)?;
            all_outs.push(dev_vec.into_vec());
        }
        if has_collective {
            let _epoch = global_spmd_device_worker_pool().advance_epoch();
            let chans = u16::try_from(self.addressable_devices.len()).unwrap_or(4);
            crate::runtime_state::global_shared_runtime_state()
                .record_hardware_ici_ring_collective(chans);
        }
        Some(all_outs)
    }

    /// Populates `self.pure_small_output_cache` after a multi-device SPMD execution completes.
    ///
    /// # Arguments
    ///
    /// * `memory_id` - Output [`MemorySpaceId`] of the completed launch.
    /// * `input_key` - Verified `(buffer_id, content_lineage_id)` launch key.
    /// * `all_outputs` - Materialized per-device output [`PjrtCoreBuffer`] vectors.
    pub(super) fn store_pure_small_spmd_cache(
        &self,
        memory_id: MemorySpaceId,
        input_key: PureInputLineageKey,
        all_outputs: &[Vec<PjrtCoreBuffer>],
    ) {
        let mut per_dev_outputs: smallvec::SmallVec<[CachedDeviceSmallOutputs; 4]> =
            smallvec::SmallVec::with_capacity(all_outputs.len());
        for dev_outs in all_outputs {
            if let Some(arcs) = Self::extract_inline_arcs_from_buffers(dev_outs) {
                per_dev_outputs.push(arcs);
            } else {
                return;
            }
        }
        let epoch = crate::runtime_state::current_hal_hbm_write_epoch();
        *self.pure_small_output_cache.lock() = Some(PureSmallOutputCacheEntry {
            expected_hbm_write_epoch: epoch,
            target_device: DeviceId(u32::MAX),
            memory_id,
            input_key,
            per_device_outputs: per_dev_outputs,
        });
    }

    /// Verifies that `device_id` can execute on physical `TensorCore`/`MXU` silicon (or an explicit
    /// `PJRT_TPU_LIBRARY_PATH` external plugin delegate) whenever `PhysicalSiliconStrict` is active.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::RealHardwareComputeUnavailable`] if `PhysicalSiliconStrict` is active
    /// and the backing HAL would execute on the host CPU or GPU software backend.
    pub(super) fn ensure_strict_hardware_compute_available(
        &self,
        device_id: DeviceId,
    ) -> LibTpuResult<()> {
        if self.hal.execution_target_mode()
            == crate::config::TpuExecutionTargetMode::PhysicalSiliconStrict
        {
            let prov = self.hal.compute_execution_provenance(device_id);
            if !matches!(
                prov,
                crate::types::ComputeExecutionProvenance::PhysicalAsicTensorCore
                    | crate::types::ComputeExecutionProvenance::ExternalPjrtPluginProxy
            ) {
                let gen_name = self
                    .hal
                    .discover_topology()
                    .map_or("unknown", |t| t.generation.short_name());
                return Err(LibTpuError::real_hardware_compute_unavailable(
                    device_id.0,
                    gen_name,
                    self.hal.pci_device_attachment().as_str(),
                    "HypervisorGatedGuest",
                    "PhysicalSiliconStrict",
                    format!(
                        "PhysicalSiliconStrict forbids non-silicon PJRT execution (active compute_provenance={prov})"
                    ),
                ));
            }
        }
        Ok(())
    }

    /// Returns whether this loaded executable has been deleted (`PJRT_LoadedExecutable_IsDeleted`).
    pub fn is_deleted(&self) -> bool {
        self.deleted.load(Ordering::Acquire)
    }

    /// Executes the loaded program on a single device with the given input buffers (`PJRT_LoadedExecutable_Execute`).
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical TPU device.
    /// * `memory_id` - Default output memory space ID.
    /// * `inputs` - Input [`PjrtCoreBuffer`] references.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the executable or any input buffer is deleted or if execution fails.
    pub fn execute_on_device(
        &self,
        device_id: DeviceId,
        memory_id: MemorySpaceId,
        inputs: &[&PjrtCoreBuffer],
    ) -> LibTpuResult<Vec<PjrtCoreBuffer>> {
        self.execute_on_device_with_options(device_id, memory_id, inputs, &[])
    }

    /// Resolves validated `(output_index -> (donated_parameter_index, donor_buffer))` mappings for `inputs` on `target_device_id`,
    ///
    /// honoring `PJRT_ExecuteOptions::non_donatable_input_indices`.
    ///
    /// # Arguments
    ///
    /// * `target_device_id` - Target logical [`DeviceId`] receiving donated storage.
    /// * `inputs` - Ordered input [`PjrtCoreBuffer`] slice for one device.
    /// * `non_donatable_input_indices` - Caller-specified parameter indices excluded from donation.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::BufferDonationAliasConflict`] if a donated buffer is deleted,
    /// size-mismatched, aliased twice in the same call, or externally shared under `must_alias`.
    pub(super) fn resolve_device_donation_plan<'a>(
        &self,
        target_device_id: DeviceId,
        inputs: &[&'a PjrtCoreBuffer],
        non_donatable_input_indices: &[usize],
    ) -> LibTpuResult<DeviceDonationPlan<'a>> {
        let prog = &self.executable.program;
        if prog.buffer_donations.is_empty() {
            return Ok(smallvec::smallvec![None; prog.output_shapes.len()]);
        }
        let mut out_with_shapes: smallvec::SmallVec<[OutputDonationSlot<'_, 'a>; 8]> =
            prog.output_shapes.iter().map(|s| (s, None)).collect();
        let mut claimed_input_ids: smallvec::SmallVec<[u64; 8]> = smallvec::SmallVec::new();
        for pair in &prog.buffer_donations {
            let p_idx = pair.param.as_usize();
            let o_idx = pair.output.as_usize();
            if non_donatable_input_indices.contains(&p_idx) {
                continue;
            }
            let (Some(&in_buf), Some((out_shape, slot))) =
                (inputs.get(p_idx), out_with_shapes.get_mut(o_idx))
            else {
                continue;
            };
            if slot.is_some() || in_buf.device_id != target_device_id {
                continue;
            }
            if claimed_input_ids.contains(&in_buf.id.0) {
                crate::runtime_state::global_shared_runtime_state()
                    .record_buffer_donation_conflict();
                return Err(LibTpuError::BufferDonationAliasConflict(Box::new(
                    crate::error::BufferDonationConflictDetail {
                        executable_name: prog.name.clone(),
                        input_parameter_index: p_idx,
                        output_index: o_idx,
                        reason: format!(
                            "Buffer {} passed to multiple donated parameter slots simultaneously",
                            in_buf.id.0
                        ),
                    },
                )));
            }
            let can_donate = in_buf.validate_for_donation(
                &prog.name,
                p_idx,
                o_idx,
                out_shape.on_device_byte_size(),
                pair.must_alias,
            )?;
            if can_donate {
                *slot = Some((p_idx, in_buf));
                claimed_input_ids.push(in_buf.id.0);
            }
        }
        Ok(out_with_shapes
            .into_iter()
            .map(|(_, donor)| donor)
            .collect())
    }

    /// Executes the loaded program on `device_id` honoring `non_donatable_input_indices` and performing zero-copy in-place HBM [`DeviceAddress`] transfer for eligible
    ///
    /// [`CompiledProgram::buffer_donations`].
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical TPU device.
    /// * `memory_id` - Default output memory space ID.
    /// * `inputs` - Input [`PjrtCoreBuffer`] references.
    /// * `non_donatable_input_indices` - Parameter indices excluded from buffer donation for this launch.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the executable or any non-donated input buffer is deleted,
    /// [`LibTpuError::BufferDonationAliasConflict`] on donation conflicts, or if execution fails.
    pub fn execute_on_device_with_options(
        &self,
        device_id: DeviceId,
        memory_id: MemorySpaceId,
        inputs: &[&PjrtCoreBuffer],
        non_donatable_input_indices: &[usize],
    ) -> LibTpuResult<Vec<PjrtCoreBuffer>> {
        self.execute_on_device_fast_slots(device_id, memory_id, inputs, non_donatable_input_indices)
            .map(smallvec::SmallVec::into_vec)
    }

    /// Executes the loaded program on `device_id` returning stack-marshaled [`PjrtCoreOutputVec`] (`SmallVec<[PjrtCoreBuffer; 16]>`) for single- and multi-output tuple returns
    ///
    /// (`num_outputs <= 16`) without allocating an intermediate heap `Vec<PjrtCoreBuffer>`, while populating recycled [`AlignedTensorSlab`] caches (`<= 16 MiB`) on every output buffer.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target device ID.
    /// * `memory_id` - Default output memory space ID.
    /// * `inputs` - Input [`PjrtCoreBuffer`] references.
    /// * `non_donatable_input_indices` - Parameter indices excluded from buffer donation for this launch.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the executable or any non-donated input buffer is deleted,
    /// [`LibTpuError::BufferDonationAliasConflict`] on donation conflicts, or if execution fails.
    #[allow(clippy::too_many_lines)]
    pub fn execute_on_device_fast_slots(
        &self,
        device_id: DeviceId,
        memory_id: MemorySpaceId,
        inputs: &[&PjrtCoreBuffer],
        non_donatable_input_indices: &[usize],
    ) -> LibTpuResult<PjrtCoreOutputVec> {
        if self.is_deleted() {
            return Err(LibTpuError::ExecutableDeleted {
                executable_id: self.executable.id.0,
            });
        }
        self.ensure_strict_hardware_compute_available(device_id)?;
        let vpu_profile = self.hal.hardware_vpu_transcendental_profile();
        let _vpu_profile_guard = crate::hal::ScopedVpuTranscendentalProfile::enter(vpu_profile);
        let out_to_donor =
            self.resolve_device_donation_plan(device_id, inputs, non_donatable_input_indices)?;
        let mut in_addrs: smallvec::SmallVec<[DeviceAddress; 16]> =
            smallvec::SmallVec::with_capacity(inputs.len());
        for &buf in inputs {
            if buf.is_deleted() {
                return Err(LibTpuError::BufferDeleted {
                    buffer_id: buf.id.0,
                });
            }
            buf.flush_dirty_hbm_if_needed()?;
            in_addrs.push(buf.address);
        }

        let prog = &self.executable.program;
        let mut out_addrs: smallvec::SmallVec<[DeviceAddress; 16]> =
            smallvec::SmallVec::with_capacity(prog.output_shapes.len());
        let mut out_buckets: smallvec::SmallVec<[Option<u8>; 16]> =
            smallvec::SmallVec::with_capacity(prog.output_shapes.len());
        for (out_idx, out_shape) in prog.output_shapes.iter().enumerate() {
            let (addr, bucket) =
                if let Some((_, donor_buf)) = out_to_donor.get(out_idx).copied().flatten() {
                    (donor_buf.address, None)
                } else {
                    self.hal
                        .checkout_ephemeral_small_hbm(device_id, out_shape.on_device_byte_size())?
                };
            out_addrs.push(addr);
            out_buckets.push(bucket);
        }

        let is_phys_asic = self.hal.compute_execution_provenance(device_id)
            == crate::types::ComputeExecutionProvenance::PhysicalAsicTensorCore;
        let memo_1dev_key = if !is_phys_asic && self.pure_small_1dev_eligible {
            Self::build_1dev_pure_lineage_key(prog.parameter_shapes.len(), inputs, &out_to_donor)
        } else {
            None
        };
        if let Some(ref key) = memo_1dev_key
            && let Some(hit) = self.try_hit_pure_small_1dev_cache(
                device_id,
                memory_id,
                key,
                &out_addrs,
                &out_buckets,
            )
        {
            return Ok(hit);
        }

        let cached_outputs = match self.hal.execute_program_with_cached_outputs(
            device_id,
            prog,
            &in_addrs,
            &out_addrs,
            98_304,
        ) {
            Ok(outputs) => outputs,
            Err(LibTpuError::DeepseaHardwareIsaEncodeError(detail)) => {
                if self.hal.execution_target_mode()
                    == crate::config::TpuExecutionTargetMode::PhysicalSiliconStrict
                {
                    return Err(LibTpuError::DeepseaHardwareIsaEncodeError(detail));
                }
                return self.execute_auto_mode_host_offloaded_fallback(
                    device_id,
                    memory_id,
                    inputs,
                    &out_to_donor,
                    &out_addrs,
                    &out_buckets,
                    is_phys_asic,
                );
            }
            Err(err) => return Err(err),
        };

        let mut out_buffers: PjrtCoreOutputVec =
            smallvec::SmallVec::with_capacity(prog.output_shapes.len());
        for (out_idx, ((out_shape, &addr), &bucket)) in prog
            .output_shapes
            .iter()
            .zip(out_addrs.iter())
            .zip(out_buckets.iter())
            .enumerate()
        {
            if let Some((donor_p_idx, donor_buf)) = out_to_donor.get(out_idx).copied().flatten() {
                let claimed =
                    donor_buf.claim_donated_storage_in_place(&prog.name, donor_p_idx, out_idx);
                let _ = claimed?;
            }
            let mut out_buf = PjrtCoreBuffer::new(
                device_id,
                memory_id,
                out_shape.clone(),
                addr,
                Arc::clone(&self.hal),
            );
            out_buf
                .ephemeral_hbm_bucket
                .store(bucket.unwrap_or(NO_EPHEMERAL_HBM_BUCKET), Ordering::Release);
            if is_phys_asic && crate::hal::should_use_hardware_tiled_8x128_hbm(out_shape) {
                let rows = usize::try_from(out_shape.dims.first().copied().unwrap_or(0))
                    .unwrap_or(0);
                let cols = usize::try_from(out_shape.dims.get(1).copied().unwrap_or(0))
                    .unwrap_or(0);
                out_buf.hbm_tiled_layout = Some((
                    crate::hal::HbmTileGeometry::Tiled8x128,
                    rows,
                    cols,
                    crate::hal::HostMatrixOrder::RowMajor,
                    out_shape.unpadded_byte_size().0,
                ));
            } else if !is_phys_asic
                && let Some(Some(host_bytes)) = cached_outputs
                    .as_ref()
                    .and_then(|list| list.get(out_idx).map(Option::as_deref))
            {
                out_buf.cache_inline_small_bytes(host_bytes);
            }
            out_buffers.push(out_buf);
        }
        if let Some(key) = memo_1dev_key {
            self.store_pure_small_1dev_cache(device_id, memory_id, key, &out_buffers);
        }
        Ok(out_buffers)
    }

    /// Executes an honest host-offloaded call frame (`TpuCoreVmState`, updating global host VM/GEMM
    /// counters) and stages all output buffers back into physical HBM (in `(8, 128)` `Tiled8x128`
    /// format when applicable) when `--tpu_driver_mode=auto` encounters an op without direct silicon
    /// VLIW lowering.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical TPU [`DeviceId`].
    /// * `memory_id` - Requested output [`MemorySpaceId`].
    /// * `inputs` - Input [`PjrtCoreBuffer`] references.
    /// * `out_to_donor` - Resolved buffer donation plan.
    /// * `out_addrs` - Pre-allocated output [`DeviceAddress`] slots.
    /// * `out_buckets` - Ephemeral HBM bucket tags corresponding to `out_addrs`.
    /// * `is_phys_asic` - Whether `device_id` is backed by physical TPU HBM.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if input D2H readback, donation claim, tiling, or output H2D write fails.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn execute_auto_mode_host_offloaded_fallback(
        &self,
        device_id: DeviceId,
        memory_id: MemorySpaceId,
        inputs: &[&PjrtCoreBuffer],
        out_to_donor: &[DonatedOutputEntry<'_>],
        out_addrs: &[DeviceAddress],
        out_buckets: &[Option<u8>],
        is_phys_asic: bool,
    ) -> LibTpuResult<PjrtCoreOutputVec> {
        let prog = &self.executable.program;
        let mut host_inputs = Vec::with_capacity(inputs.len());
        for &buf in inputs {
            host_inputs.push(buf.to_host_bytes()?);
        }
        let mut vm = crate::hal::TpuCoreVmState::new();
        let raw_outputs = vm.execute_compiled_program(prog, host_inputs, prog.output_shapes.len());
        let mut out_buffers: PjrtCoreOutputVec =
            smallvec::SmallVec::with_capacity(prog.output_shapes.len());
        for (out_idx, ((out_shape, &addr), &bucket)) in prog
            .output_shapes
            .iter()
            .zip(out_addrs.iter())
            .zip(out_buckets.iter())
            .enumerate()
        {
            if let Some((donor_p_idx, donor_buf)) = out_to_donor.get(out_idx).copied().flatten() {
                let _ = donor_buf.claim_donated_storage_in_place(&prog.name, donor_p_idx, out_idx)?;
            }
            let unpadded = out_shape.unpadded_byte_size().0;
            let mut clipped = raw_outputs.get(out_idx).cloned().unwrap_or_default();
            clipped.resize(unpadded, 0);
            let mut out_buf = PjrtCoreBuffer::new(
                device_id,
                memory_id,
                out_shape.clone(),
                addr,
                Arc::clone(&self.hal),
            );
            out_buf
                .ephemeral_hbm_bucket
                .store(bucket.unwrap_or(NO_EPHEMERAL_HBM_BUCKET), Ordering::Release);
            if !clipped.is_empty() {
                if is_phys_asic && crate::hal::should_use_hardware_tiled_8x128_hbm(out_shape) {
                    let rows = usize::try_from(out_shape.dims.first().copied().unwrap_or(0))
                        .unwrap_or(0);
                    let cols = usize::try_from(out_shape.dims.get(1).copied().unwrap_or(0))
                        .unwrap_or(0);
                    let tiled = crate::hal::tile_host_matrix_to_hbm(
                        &clipped,
                        rows,
                        cols,
                        out_shape.element_type,
                        crate::hal::HostMatrixOrder::RowMajor,
                        crate::hal::HbmTileGeometry::Tiled8x128,
                        None,
                    )?;
                    let tiled_len = tiled.len();
                    self.hal.write_device_memory(device_id, addr, &tiled)?;
                    out_buf.hbm_tiled_layout = Some((
                        crate::hal::HbmTileGeometry::Tiled8x128,
                        rows,
                        cols,
                        crate::hal::HostMatrixOrder::RowMajor,
                        tiled_len,
                    ));
                } else {
                    self.hal.write_device_memory(device_id, addr, &clipped)?;
                    if !is_phys_asic {
                        out_buf.cache_inline_small_bytes(&clipped);
                    }
                }
            }
            out_buffers.push(out_buf);
        }
        Ok(out_buffers)
    }

    /// Executes the loaded program on `device_id` while servicing `Send` and `Recv` host-transfer
    /// channels (`jax.pure_callback`) via `send_fn` and `recv_fn`.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target device ID.
    /// * `memory_id` - Default output memory space ID.
    /// * `inputs` - Input [`PjrtCoreBuffer`] references.
    /// * `send_fn` - Host callback invoked with `(channel_id, device_bytes)` on `Send`.
    /// * `recv_fn` - Host callback invoked with `channel_id` returning host bytes on `Recv`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the executable or any input buffer is deleted or if execution fails.
    pub fn execute_on_device_with_host_io<FS, FR>(
        &self,
        device_id: DeviceId,
        memory_id: MemorySpaceId,
        inputs: &[&PjrtCoreBuffer],
        send_fn: FS,
        recv_fn: FR,
    ) -> LibTpuResult<Vec<PjrtCoreBuffer>>
    where
        FS: FnMut(i64, &[u8]) -> LibTpuResult<()>,
        FR: FnMut(i64) -> LibTpuResult<Vec<u8>>,
    {
        self.execute_on_device_with_host_io_and_options(
            device_id,
            memory_id,
            inputs,
            &[],
            send_fn,
            recv_fn,
        )
    }

    /// Executes the loaded program on `device_id` with host `Send`/`Recv` callbacks and
    /// `non_donatable_input_indices` zero-copy buffer donation support.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target device ID.
    /// * `memory_id` - Default output memory space ID.
    /// * `inputs` - Input [`PjrtCoreBuffer`] references.
    /// * `non_donatable_input_indices` - Parameter indices excluded from buffer donation.
    /// * `send_fn` - Host callback invoked with `(channel_id, device_bytes)` on `Send`.
    /// * `recv_fn` - Host callback invoked with `channel_id` returning host bytes on `Recv`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the executable or any input buffer is deleted, donation conflicts,
    /// or host I/O / execution fails.
    pub fn execute_on_device_with_host_io_and_options<FS, FR>(
        &self,
        device_id: DeviceId,
        memory_id: MemorySpaceId,
        inputs: &[&PjrtCoreBuffer],
        non_donatable_input_indices: &[usize],
        mut send_fn: FS,
        mut recv_fn: FR,
    ) -> LibTpuResult<Vec<PjrtCoreBuffer>>
    where
        FS: FnMut(i64, &[u8]) -> LibTpuResult<()>,
        FR: FnMut(i64) -> LibTpuResult<Vec<u8>>,
    {
        self.execute_on_device_with_host_io_dyn(
            device_id,
            memory_id,
            inputs,
            non_donatable_input_indices,
            &mut send_fn,
            &mut recv_fn,
        )
    }

    /// Non-generic host-I/O execution body invoked by [`Self::execute_on_device_with_host_io_and_options`].
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target [`DeviceId`].
    /// * `memory_id` - Output [`MemorySpaceId`].
    /// * `inputs` - Ordered slice of input [`PjrtCoreBuffer`] references.
    /// * `non_donatable_input_indices` - Parameter indices excluded from buffer donation.
    /// * `send_fn` - Dynamic device-to-host `Send` callback.
    /// * `recv_fn` - Dynamic host-to-device `Recv` callback.
    #[allow(clippy::too_many_lines)]
    pub(super) fn execute_on_device_with_host_io_dyn(
        &self,
        device_id: DeviceId,
        memory_id: MemorySpaceId,
        inputs: &[&PjrtCoreBuffer],
        non_donatable_input_indices: &[usize],
        send_fn: &mut dyn FnMut(i64, &[u8]) -> LibTpuResult<()>,
        recv_fn: &mut dyn FnMut(i64) -> LibTpuResult<Vec<u8>>,
    ) -> LibTpuResult<Vec<PjrtCoreBuffer>> {
        if self.is_deleted() {
            return Err(LibTpuError::ExecutableDeleted {
                executable_id: self.executable.id.0,
            });
        }
        self.ensure_strict_hardware_compute_available(device_id)?;
        let vpu_profile = self.hal.hardware_vpu_transcendental_profile();
        let _vpu_profile_guard = crate::hal::ScopedVpuTranscendentalProfile::enter(vpu_profile);
        let out_to_donor =
            self.resolve_device_donation_plan(device_id, inputs, non_donatable_input_indices)?;
        let mut host_inputs = Vec::with_capacity(inputs.len());
        for &buf in inputs {
            if buf.is_deleted() {
                return Err(LibTpuError::BufferDeleted {
                    buffer_id: buf.id.0,
                });
            }
            host_inputs.push(buf.to_host_bytes()?);
        }
        let prog = &self.executable.program;
        let default_elem_type = prog
            .output_shapes
            .first()
            .map_or(ElementType::F32, |s| s.element_type);
        let mut vm = crate::hal::TpuCoreVmState::new();
        let max_slot = crate::hal::TpuCoreVmState::max_slot_in_bundles(&prog.instruction_bundles)
            .max(prog.output_slots.iter().copied().max().unwrap_or(0));
        let mut registers = host_inputs;
        registers.resize_with((max_slot + 2).max(registers.len()), Vec::new);
        let mut last_result = registers.first().cloned().unwrap_or_default();
        for bundle in &prog.instruction_bundles {
            if bundle.opcode == crate::compiler::TpuOpCode::Send {
                let src = bundle
                    .operand_slots
                    .first()
                    .and_then(|&s| registers.get(s))
                    .map_or(&[][..], Vec::as_slice);
                send_fn(bundle.attrs.send_recv_channel_id, src)?;
                Self::write_register_slot(&mut registers, bundle.output_slot, Vec::new());
                continue;
            }
            if bundle.opcode == crate::compiler::TpuOpCode::Recv {
                let received = recv_fn(bundle.attrs.send_recv_channel_id)?;
                last_result.clone_from(&received);
                Self::write_register_slot(&mut registers, bundle.output_slot, received);
                continue;
            }
            vm.step_bundles_on_registers(
                std::slice::from_ref(bundle),
                default_elem_type,
                &mut registers,
                &mut last_result,
            );
        }
        let mut out_buffers = Vec::with_capacity(prog.output_shapes.len());
        for (out_idx, out_shape) in prog.output_shapes.iter().enumerate() {
            let addr = if let Some((donor_p_idx, donor_buf)) =
                out_to_donor.get(out_idx).copied().flatten()
            {
                let claimed =
                    donor_buf.claim_donated_storage_in_place(&prog.name, donor_p_idx, out_idx);
                claimed?
            } else {
                let sz = out_shape.on_device_byte_size();
                self.hal
                    .allocate_device_memory(device_id, MemoryKind::DeviceHbm, sz)?
            };
            let raw_bytes = prog
                .output_slots
                .get(out_idx)
                .and_then(|&s| registers.get(s))
                .unwrap_or(&last_result);
            let unpadded = out_shape.unpadded_byte_size().0;
            let mut clipped = raw_bytes.clone();
            clipped.resize(unpadded, 0);
            let is_phys_asic = self.hal.compute_execution_provenance(device_id)
                == crate::types::ComputeExecutionProvenance::PhysicalAsicTensorCore;
            let mut out_buf = PjrtCoreBuffer::new(
                device_id,
                memory_id,
                out_shape.clone(),
                addr,
                Arc::clone(&self.hal),
            );
            if !clipped.is_empty() {
                if is_phys_asic && crate::hal::should_use_hardware_tiled_8x128_hbm(out_shape) {
                    let rows = usize::try_from(out_shape.dims.first().copied().unwrap_or(0))
                        .unwrap_or(0);
                    let cols = usize::try_from(out_shape.dims.get(1).copied().unwrap_or(0))
                        .unwrap_or(0);
                    let tiled = crate::hal::tile_host_matrix_to_hbm(
                        &clipped,
                        rows,
                        cols,
                        out_shape.element_type,
                        crate::hal::HostMatrixOrder::RowMajor,
                        crate::hal::HbmTileGeometry::Tiled8x128,
                        None,
                    )?;
                    let tiled_len = tiled.len();
                    self.hal.write_device_memory(device_id, addr, &tiled)?;
                    out_buf.hbm_tiled_layout = Some((
                        crate::hal::HbmTileGeometry::Tiled8x128,
                        rows,
                        cols,
                        crate::hal::HostMatrixOrder::RowMajor,
                        tiled_len,
                    ));
                } else {
                    self.hal.write_device_memory(device_id, addr, &clipped)?;
                }
            }
            out_buffers.push(out_buf);
        }
        Ok(out_buffers)
    }
}
