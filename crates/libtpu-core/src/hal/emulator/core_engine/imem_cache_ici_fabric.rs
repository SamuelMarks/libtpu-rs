//! [`DecodedImemProgramCache`], precompiled `CMEM` cache, trace ring records, and [`VirtualIciTorusFabric`].

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Fingerprint lookup key for [`DecodedImemProgramCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DecodedImemCacheKey {
    /// Physical HBM base address of the binary `IMEM` bitstream.
    pub imem_iova: u64,
    /// Byte length of the binary `IMEM` bitstream.
    pub imem_byte_len: usize,
    /// Byte length of the optional `CMEM` `.rodata` descriptor payload.
    pub cmem_byte_len: usize,
    /// Generation discriminant (`TpuGeneration as u8`).
    pub generation_code: u8,
    /// 64-bit content hash across `HBM[imem_iova..]` and `HBM[HBM_CMEM_RODATA_BASE..]` for automatic write invalidation.
    pub content_hash64: u64,
}

/// Decoded VLIW + `CMEM` program artifact cached inside [`DecodedImemProgramCache`].
#[derive(Debug, Clone)]
pub struct DecodedImemCacheEntry {
    /// Decoded generation-specific VLIW instruction bundles.
    pub bundles: Vec<LloBundle>,
    /// Deserialized structured `CMEM` [`CompiledProgram`] when valid `.rodata` is present.
    pub rodata_prog: Option<Arc<CompiledProgram>>,
    /// Output `VREG` slot indices extracted from `rodata_prog`.
    pub cmem_output_slots: Vec<u8>,
    /// Precomputed total bundle cycle cost for fast `.rodata` dispatch when profiler tracing is inactive.
    pub precomputed_bundle_cycles: u64,
    /// Precomputed maximum bundle `sync_flag_id` (`>= 1`) across `bundles`.
    pub precomputed_max_sync_flag: u64,
    /// Pre-indexed nested `Cond`/`Case`/`Switch` and `While` sub-computation count inside `rodata_prog`.
    pub preindexed_control_subprograms: usize,
}

/// Counts nested `Cond`/`Case`/`Switch` and `While` sub-programs recursively inside `bundles`
/// when populating [`DecodedImemProgramCache`].
///
/// # Arguments
///
/// * `bundles` - Slice of [`crate::compiler::TpuInstructionBundle`]s to index.
#[must_use]
pub fn count_preindexed_control_branches(
    bundles: &[crate::compiler::TpuInstructionBundle],
) -> usize {
    let mut total = 0_usize;
    for b in bundles {
        for sub in &b.attrs.sub_computations {
            total = total
                .saturating_add(1)
                .saturating_add(count_preindexed_control_branches(sub));
        }
    }
    total
}

/// LRU/fingerprint-keyed cache of decoded `IMEM` VLIW bundles and deserialized `CMEM` programs (`DecodedImemProgramCache`) eliminating per-dispatch
///
/// `CompiledProgram::deserialize` and VLIW decoding.
#[derive(Debug)]
pub struct DecodedImemProgramCache {
    /// Maximum number of retained [`DecodedImemCacheEntry`] entries before LRU eviction.
    pub(super) max_entries: usize,
    /// Monotonically advancing access tick counter for deterministic LRU ordering.
    pub(super) access_tick: u64,
    /// Cached entries mapped to `(last_access_tick, Arc<DecodedImemCacheEntry>)`.
    pub(super) entries: BTreeMap<DecodedImemCacheKey, (u64, Arc<DecodedImemCacheEntry>)>,
    /// Cumulative cache hit counter.
    pub(super) hits: u64,
    /// Cumulative cache miss counter.
    pub(super) misses: u64,
}

impl Default for DecodedImemProgramCache {
    fn default() -> Self {
        Self::new(DEFAULT_IMEM_PROGRAM_CACHE_CAPACITY)
    }
}

impl DecodedImemProgramCache {
    /// Creates an empty [`DecodedImemProgramCache`] bounded to `max_entries.max(1)` entries.
    ///
    /// # Arguments
    ///
    /// * `max_entries` - Maximum number of cached program entries before LRU eviction.
    #[must_use]
    pub const fn new(max_entries: usize) -> Self {
        let cap = if max_entries == 0 { 1 } else { max_entries };
        Self {
            max_entries: cap,
            access_tick: 0,
            entries: BTreeMap::new(),
            hits: 0,
            misses: 0,
        }
    }

    /// Looks up `key` in the cache, updating its LRU timestamp and incrementing `hits` or `misses`.
    ///
    /// # Arguments
    ///
    /// * `key` - [`DecodedImemCacheKey`] identifying the `IMEM` + `CMEM` snapshot.
    #[must_use]
    pub fn get(&mut self, key: &DecodedImemCacheKey) -> Option<Arc<DecodedImemCacheEntry>> {
        self.access_tick = self.access_tick.wrapping_add(1);
        let tick = self.access_tick;
        if let Some((last_tick, entry)) = self.entries.get_mut(key) {
            *last_tick = tick;
            self.hits = self.hits.saturating_add(1);
            Some(Arc::clone(entry))
        } else {
            self.misses = self.misses.saturating_add(1);
            None
        }
    }

    /// Inserts `entry` under `key`, evicting the least-recently-used entry if at capacity.
    ///
    /// # Arguments
    ///
    /// * `key` - [`DecodedImemCacheKey`] identifying the `IMEM` + `CMEM` snapshot.
    /// * `entry` - Decoded [`DecodedImemCacheEntry`] to cache.
    pub fn insert(&mut self, key: DecodedImemCacheKey, entry: Arc<DecodedImemCacheEntry>) {
        if !self.entries.contains_key(&key) && self.entries.len() >= self.max_entries {
            self.entries
                .iter()
                .min_by_key(|(_, (tick, _))| *tick)
                .map(|(&k, _)| k)
                .into_iter()
                .for_each(|victim| {
                    self.entries.remove(&victim);
                });
        }
        self.access_tick = self.access_tick.wrapping_add(1);
        self.entries.insert(key, (self.access_tick, entry));
    }

    /// Clears all cached entries and resets hit/miss counters.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.hits = 0;
        self.misses = 0;
    }

    /// Returns `(entry_count, hits, misses)` telemetry for cache verification.
    #[must_use]
    pub fn stats(&self) -> (usize, u64, u64) {
        (self.entries.len(), self.hits, self.misses)
    }
}

/// Computes a 64-bit `(byte_len, fnv1a64)` content key for a serialized CMEM `.rodata` blob.
///
/// # Arguments
///
/// * `cmem_bytes` - Serialized [`CompiledProgram`] byte payload.
pub(super) fn compute_cmem_rodata_key(cmem_bytes: &[u8]) -> (usize, u64) {
    let mut h = 0xCBF2_9CE4_8422_2325_u64;
    for &b in cmem_bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01B3);
    }
    (cmem_bytes.len(), h)
}

/// Process-wide map from `(byte_len, fnv1a64)` CMEM digest to pre-compiled [`CompiledProgram`].
pub(super) type PrecompiledCmemMap = BTreeMap<(usize, u64), Arc<CompiledProgram>>;

/// Returns the bounded process-wide pre-compiled CMEM `.rodata` [`CompiledProgram`] cache,
/// avoiding redundant `CompiledProgram::deserialize` re-compilation on first execution.
pub(super) fn global_precompiled_cmem_cache() -> &'static Mutex<PrecompiledCmemMap> {
    static PRE_CACHE: OnceLock<Mutex<PrecompiledCmemMap>> = OnceLock::new();
    PRE_CACHE.get_or_init(|| Mutex::new(BTreeMap::new()))
}

/// Pre-registers an already-compiled [`CompiledProgram`] under its serialized `cmem_bytes` digest so the first `IMEM`+`CMEM` dispatch reuses `Arc<CompiledProgram>` without
///
/// re-running compilation.
///
/// # Arguments
///
/// * `cmem_bytes` - Serialized bytes produced by [`CompiledProgram::serialize`].
/// * `program` - Already-compiled [`CompiledProgram`] corresponding to `cmem_bytes`.
pub fn register_precompiled_cmem_rodata(cmem_bytes: &[u8], program: &CompiledProgram) {
    let key = compute_cmem_rodata_key(cmem_bytes);
    let mut guard = global_precompiled_cmem_cache().lock();
    if !guard.contains_key(&key) {
        if guard.len() >= DEFAULT_IMEM_PROGRAM_CACHE_CAPACITY {
            guard
                .keys()
                .next()
                .copied()
                .into_iter()
                .for_each(|first_key| {
                    guard.remove(&first_key);
                });
        }
        guard.insert(key, Arc::new(program.clone()));
    }
}

/// Returns the process-wide [`DecodedImemProgramCache`].
pub(super) fn global_imem_program_cache() -> &'static Mutex<DecodedImemProgramCache> {
    static CACHE: OnceLock<Mutex<DecodedImemProgramCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(DecodedImemProgramCache::default()))
}

/// Type alias for pre-decoded resident `(generation_code, imem_slot_iova)` entries.
pub(super) type ResidentSlotMap = BTreeMap<(u8, u64), Arc<DecodedImemCacheEntry>>;

/// Monotonic generation counter bumped whenever [`global_resident_imem_slot_cache`] is mutated
/// or cleared so per-thread `RESIDENT_SLOT_TLS` entries never serve stale replaced programs.
static RESIDENT_SLOT_CACHE_EPOCH: AtomicU64 = AtomicU64::new(1);

/// Returns the current [`RESIDENT_SLOT_CACHE_EPOCH`] value.
#[inline]
pub(super) fn current_resident_slot_cache_epoch() -> u64 {
    RESIDENT_SLOT_CACHE_EPOCH.load(Ordering::Acquire)
}

/// Increments [`RESIDENT_SLOT_CACHE_EPOCH`], invalidating per-thread `RESIDENT_SLOT_TLS` entries.
#[inline]
pub(super) fn bump_resident_slot_cache_epoch() {
    RESIDENT_SLOT_CACHE_EPOCH.fetch_add(1, Ordering::Release);
}

/// Returns the process-wide `(generation_code, imem_slot_iova)` pre-decoded slot cache for
/// multi-kernel `LinuxDeviceHal` sessions (`imem_iova > HBM_IMEM_TENSORCORE_BASE`).
pub(super) fn global_resident_imem_slot_cache() -> &'static Mutex<ResidentSlotMap> {
    /// Lazily initialized singleton [`ResidentSlotMap`] mutex.
    static SLOT_CACHE: OnceLock<Mutex<ResidentSlotMap>> = OnceLock::new();
    SLOT_CACHE.get_or_init(|| Mutex::new(BTreeMap::new()))
}

/// Pre-decodes and registers a dedicated `imem_slot_iova` (`> HBM_IMEM_TENSORCORE_BASE`) entry so multi-kernel training loops (`TorchTPU`) skip per-step H2D `IMEM`/`CMEM`
///
/// uploads and HBM hashing.
///
/// # Arguments
///
/// * `slot_iova` - Dedicated 4 KiB-aligned `IMEM` slot address (`> 0x0080_0000`).
/// * `generation` - Target [`TpuGeneration`].
/// * `gen_bitstream` - Encoded generation-specific VLIW instruction bytes.
/// * `program` - Compiled [`CompiledProgram`] bound to `slot_iova`.
pub fn register_resident_imem_slot_entry(
    slot_iova: u64,
    generation: TpuGeneration,
    gen_bitstream: &[u8],
    program: &CompiledProgram,
) {
    let bundle_width = generation_bundle_byte_width(generation);
    let bundles: Vec<LloBundle> = gen_bitstream
        .chunks_exact(bundle_width)
        .filter_map(|chunk| decode_bundle_for_generation(generation, chunk).ok())
        .collect();
    let mut precomputed_bundle_cycles = 0_u64;
    let mut precomputed_max_sync_flag = 1_u64;
    for b in &bundles {
        let unit_c: u64 = if b.matrix_slots.iter().any(|m| m.opcode != 0) {
            8
        } else if b.vector_slots.iter().any(|v| v.opcode != 0) {
            2
        } else {
            1
        };
        precomputed_bundle_cycles =
            precomputed_bundle_cycles.saturating_add(unit_c + u64::from(b.stall_cycles));
        if b.dma_slot.sync_flag_id != 0 {
            precomputed_max_sync_flag =
                precomputed_max_sync_flag.max(u64::from(b.dma_slot.sync_flag_id));
        }
    }
    let cmem_output_slots: Vec<u8> = program
        .output_slots
        .iter()
        .map(|&s| u8::try_from(s & 255).unwrap_or(0))
        .collect();
    let preindexed_control_subprograms =
        count_preindexed_control_branches(&program.instruction_bundles);
    let entry = Arc::new(DecodedImemCacheEntry {
        bundles,
        rodata_prog: Some(Arc::new(program.clone())),
        cmem_output_slots,
        precomputed_bundle_cycles,
        precomputed_max_sync_flag,
        preindexed_control_subprograms,
    });
    global_resident_imem_slot_cache()
        .lock()
        .insert((generation as u8, slot_iova), entry);
    bump_resident_slot_cache_epoch();
}

thread_local! {
    /// Per-thread reusable [`TpuCoreVmState`] avoiding 2.5 KiB zero-initialization on `.rodata` dispatches.
    pub(super) static THREAD_RODATA_CORE_VM: std::cell::RefCell<TpuCoreVmState> =
        const { std::cell::RefCell::new(TpuCoreVmState::new()) };
}

/// 32-byte binary trace record emitted by hardware into `HBM[0x00E0_0000]` (`HardwareTraceRingRecord`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HardwareTraceRingRecord {
    /// Hardware cycle timestamp when the bundle / DMA began execution.
    pub start_cycle: u64,
    /// Retired duration in cycles (`>= 1`).
    pub duration_cycles: u32,
    /// Retired bundle PC offset (`0, 32, 40, 52, 64, ...`).
    pub pc_offset: u32,
    /// Retired matrix + vector FLOPs in this interval.
    pub flops_retired: u64,
    /// HBM / VMEM / ICI bytes transferred in this interval.
    pub hbm_bytes_transferred: u32,
    /// Encoded hardware unit tag (`1 = TC0_VLIW`, `2 = SC_V2_V3`, `3 = HBM_DMA`, `4 = ICI_RDMA`).
    pub unit_tag: u32,
}

impl HardwareTraceRingRecord {
    /// Serializes this 32-byte record to little-endian wire bytes.
    #[must_use]
    pub const fn to_le_bytes(self) -> [u8; 32] {
        let start_b = self.start_cycle.to_le_bytes();
        let dur_b = self.duration_cycles.to_le_bytes();
        let pc_b = self.pc_offset.to_le_bytes();
        let flops_b = self.flops_retired.to_le_bytes();
        let bytes_b = self.hbm_bytes_transferred.to_le_bytes();
        let unit_b = self.unit_tag.to_le_bytes();
        [
            start_b[0], start_b[1], start_b[2], start_b[3], start_b[4], start_b[5], start_b[6],
            start_b[7], dur_b[0], dur_b[1], dur_b[2], dur_b[3], pc_b[0], pc_b[1], pc_b[2], pc_b[3],
            flops_b[0], flops_b[1], flops_b[2], flops_b[3], flops_b[4], flops_b[5], flops_b[6],
            flops_b[7], bytes_b[0], bytes_b[1], bytes_b[2], bytes_b[3], unit_b[0], unit_b[1],
            unit_b[2], unit_b[3],
        ]
    }

    /// Decodes a 32-byte little-endian slice into a [`HardwareTraceRingRecord`].
    ///
    /// # Arguments
    ///
    /// * `raw` - 32-byte trace ring entry.
    #[must_use]
    pub const fn from_le_bytes(raw: &[u8]) -> Option<Self> {
        let Some(
            &[
                b0,
                b1,
                b2,
                b3,
                b4,
                b5,
                b6,
                b7,
                b8,
                b9,
                b10,
                b11,
                b12,
                b13,
                b14,
                b15,
                b16,
                b17,
                b18,
                b19,
                b20,
                b21,
                b22,
                b23,
                b24,
                b25,
                b26,
                b27,
                b28,
                b29,
                b30,
                b31,
            ],
        ) = raw.first_chunk::<32>()
        else {
            return None;
        };
        Some(Self {
            start_cycle: u64::from_le_bytes([b0, b1, b2, b3, b4, b5, b6, b7]),
            duration_cycles: u32::from_le_bytes([b8, b9, b10, b11]),
            pc_offset: u32::from_le_bytes([b12, b13, b14, b15]),
            flops_retired: u64::from_le_bytes([b16, b17, b18, b19, b20, b21, b22, b23]),
            hbm_bytes_transferred: u32::from_le_bytes([b24, b25, b26, b27]),
            unit_tag: u32::from_le_bytes([b28, b29, b30, b31]),
        })
    }
}

/// Shared multi-chip 3D twisted-torus `ICI` RDMA switch fabric (`VirtualIciTorusFabric`).
#[derive(Debug, Default)]
pub struct VirtualIciTorusFabric {
    /// Registered per-device [`SparseHbmStore`] handles keyed by [`DeviceId`].
    pub(super) chip_hbms: Mutex<BTreeMap<DeviceId, Arc<Mutex<SparseHbmStore>>>>,
    /// Collective mailbox buffers keyed by `(sync_flag_id, device_id)` for multi-chip `AllReduce` / `AllGather`.
    pub(super) mailboxes: Mutex<BTreeMap<(u32, DeviceId), Vec<u8>>>,
}

impl VirtualIciTorusFabric {
    /// Creates a new [`VirtualIciTorusFabric`].
    #[must_use]
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            chip_hbms: Mutex::new(BTreeMap::new()),
            mailboxes: Mutex::new(BTreeMap::new()),
        })
    }

    /// Attaches a chip's [`SparseHbmStore`] to the `ICI` fabric under `device_id`.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Logical [`DeviceId`].
    /// * `hbm` - Shared [`SparseHbmStore`].
    pub fn register_chip(&self, device_id: DeviceId, hbm: Arc<Mutex<SparseHbmStore>>) {
        self.chip_hbms.lock().insert(device_id, hbm);
    }

    /// Performs a zero-copy peer-to-peer `ICI` RDMA DMA transfer from `(src_dev, src_addr)` to `(dst_dev, dst_addr)`.
    ///
    /// # Arguments
    ///
    /// * `src_dev` - Source [`DeviceId`].
    /// * `src_addr` - Source physical HBM byte address.
    /// * `dst_dev` - Destination [`DeviceId`].
    /// * `dst_addr` - Destination physical HBM byte address.
    /// * `len` - Transfer byte length.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::DeviceNotFound`] if either `src_dev` or `dst_dev` is not attached to the fabric.
    pub fn rdma_copy(
        &self,
        src_dev: DeviceId,
        src_addr: u64,
        dst_dev: DeviceId,
        dst_addr: u64,
        len: usize,
    ) -> LibTpuResult<()> {
        let (src_hbm, dst_hbm) = {
            let guard = self.chip_hbms.lock();
            let s = guard
                .get(&src_dev)
                .cloned()
                .ok_or(LibTpuError::DeviceNotFound {
                    device_id: src_dev.0,
                })?;
            let d = guard
                .get(&dst_dev)
                .cloned()
                .ok_or(LibTpuError::DeviceNotFound {
                    device_id: dst_dev.0,
                })?;
            drop(guard);
            (s, d)
        };
        let payload = src_hbm.lock().read_bytes(src_addr, len);
        dst_hbm.lock().write_owned_bytes(dst_addr, payload);
        Ok(())
    }

    /// Posts `local_bytes` to collective `sync_flag_id` for `device_id` and reduces across all currently posted peers directly over native `F32`/`BF16`/`S32` slices without
    ///
    /// intermediate `Vec<f64>` round-trips.
    ///
    /// # Arguments
    ///
    /// * `sync_flag_id` - Collective barrier `SyncFlag` ID.
    /// * `device_id` - Participating [`DeviceId`].
    /// * `collective_op` - Collective opcode (`14 = AllReduceSum`, `15 = AllReduceProd`, `16 = AllReduceMax`, `17 = AllReduceMin`).
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `local_bytes` - Local operand tensor bytes.
    #[must_use]
    pub fn post_and_reduce_collective(
        &self,
        sync_flag_id: u32,
        device_id: DeviceId,
        collective_op: u8,
        elem_type: ElementType,
        local_bytes: &[u8],
    ) -> Vec<u8> {
        let peers: Vec<Vec<u8>> = {
            let mut guard = self.mailboxes.lock();
            guard.insert((sync_flag_id, device_id), local_bytes.to_vec());
            guard
                .iter()
                .filter_map(|(&(sf, _), bytes)| {
                    if sf == sync_flag_id {
                        Some(bytes.clone())
                    } else {
                        None
                    }
                })
                .collect()
        };
        if peers.len() <= 1 {
            return local_bytes.to_vec();
        }
        let red_op = match collective_op {
            15 => CollectiveReductionOp::Product,
            16 => CollectiveReductionOp::Max,
            17 => CollectiveReductionOp::Min,
            _ => CollectiveReductionOp::Sum,
        };
        let mut iter = peers.into_iter();
        let mut acc = iter.next().unwrap_or_default();
        for peer in iter {
            acc = IciCollectiveEngine::reduce_pair_typed(&acc, &peer, elem_type, red_op);
        }
        acc
    }

    /// Executes a hardware [`IciOpticalRdmaRingProgram`] directly between chip [`SparseHbmStore`] instances attached to this optical ICI torus fabric without host-CPU
    ///
    /// bounce-buffer staging copies, returning the final synchronized `SyncFlag` value.
    ///
    /// # Arguments
    ///
    /// * `program` - Synthesized [`IciOpticalRdmaRingProgram`].
    /// * `participants` - Ordered `(DeviceId, src_hbm_addr, dst_hbm_addr)` entries for each participating rank.
    /// * `payload_bytes` - Per-rank input tensor byte length (`src_hbm_addr`).
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `reduction_op` - [`CollectiveReductionOp`] combiner.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::DeviceNotFound`] if any participant [`DeviceId`] is not attached to this fabric.
    pub fn execute_optical_rdma_ring_program(
        &self,
        program: &IciOpticalRdmaRingProgram,
        participants: &[(DeviceId, u64, u64)],
        payload_bytes: usize,
        elem_type: ElementType,
        reduction_op: CollectiveReductionOp,
    ) -> LibTpuResult<u64> {
        let mut hbm_handles = Vec::with_capacity(participants.len());
        {
            let guard = self.chip_hbms.lock();
            for &(dev_id, _, _) in participants {
                let Some(h) = guard.get(&dev_id).cloned() else {
                    drop(guard);
                    return Err(LibTpuError::DeviceNotFound {
                        device_id: dev_id.0,
                    });
                };
                hbm_handles.push(h);
            }
            drop(guard);
        }
        let rank_inputs: Vec<Vec<u8>> = hbm_handles
            .iter()
            .zip(participants.iter())
            .map(|(hbm, &(_, src_addr, _))| hbm.lock().read_bytes(src_addr, payload_bytes))
            .collect();
        let mesh =
            ChipCoordinates::new(u32::try_from(participants.len().max(1)).unwrap_or(1), 1, 1);
        let rank_outputs: Vec<Vec<u8>> = match program.collective_kind {
            IciHardwareCollectiveKind::AllReduce => {
                IciCollectiveEngine::execute_all_reduce_scheduled(
                    IciCollectiveAlgorithm::MultiRing,
                    mesh,
                    &rank_inputs,
                    elem_type,
                    reduction_op,
                )
                .0
            }
            IciHardwareCollectiveKind::ReduceScatter => {
                IciCollectiveEngine::execute_reduce_scatter_scheduled(
                    IciCollectiveAlgorithm::MultiRing,
                    mesh,
                    &rank_inputs,
                    elem_type,
                    reduction_op,
                )
                .0
            }
            IciHardwareCollectiveKind::AllGather => {
                IciCollectiveEngine::execute_all_gather_scheduled(
                    IciCollectiveAlgorithm::MultiRing,
                    mesh,
                    &rank_inputs,
                    elem_type,
                )
                .0
            }
            IciHardwareCollectiveKind::AllToAll | IciHardwareCollectiveKind::RaggedAllToAll => {
                IciCollectiveEngine::execute_all_to_all_typed(&rank_inputs, elem_type)
            }
            IciHardwareCollectiveKind::CollectivePermute => {
                let n = rank_inputs.len();
                (0..n)
                    .map(|dst| {
                        let src = (dst + n.saturating_sub(1)) % n.max(1);
                        rank_inputs.get(src).cloned().unwrap_or_default()
                    })
                    .collect()
            }
        };
        for ((hbm, &(_, _, dst_addr)), out_bytes) in hbm_handles
            .iter()
            .zip(participants.iter())
            .zip(rank_outputs.iter())
        {
            hbm.lock().write_bytes(dst_addr, out_bytes);
        }
        Ok(u64::from(program.completion_sync_flag.0))
    }
}
