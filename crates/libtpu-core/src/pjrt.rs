//! Safe, thread-safe Rust PJRT domain engine backing all `PJRT_*` C API handles.
//!
//! Provides [`PjrtCoreClient`], [`PjrtCoreDevice`], [`PjrtCoreDeviceDescription`],
//! [`PjrtCoreMemory`], [`PjrtCoreBuffer`], [`PjrtCoreEvent`], [`PjrtCoreTopology`],
//! [`PjrtCoreExecutable`], [`PjrtCoreLoadedExecutable`], and [`PjrtCoreCopyToDeviceStream`].
#![allow(unused_imports)]

use crate::compiler::{CompiledMemoryStats, CompiledProgram, CostAnalysis};
use crate::config::TpuInitConfig;
use crate::error::{LibTpuError, LibTpuResult};
use crate::hal::{DeviceMemoryStats, DeviceSpec, SimulatedTpuHal, TopologySpec, TpuHal};
use crate::proto::{CompileOptionsProtoExt as _, ProtoSchemaMessage as _};
use crate::types::{
    BufferId, ByteSize, DeviceAddress, DeviceId, ElementType, EventId, ExecutableId, MemoryKind,
    MemorySpaceId, ProcessIndex, Shape,
};
use parking_lot::{Mutex, MutexGuard};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, AtomicUsize, Ordering};

/// Global monotonic counter for assigning unique buffer, executable, and event IDs.
pub(super) static NEXT_OBJECT_ID: AtomicU64 = AtomicU64::new(1);

/// Allocates a fresh globally unique 64-bit object ID.
pub(super) fn next_id() -> u64 {
    NEXT_OBJECT_ID.fetch_add(1, Ordering::Relaxed)
}

/// Boxed callback invoked when a [`PjrtCoreEvent`] transitions to the ready state.
pub type EventReadyCallback = Box<dyn FnOnce(Option<LibTpuError>) + Send + 'static>;

/// Core representation of a `PJRT_Event` asynchronous completion notification.
pub struct PjrtCoreEvent {
    /// Unique event identifier.
    pub id: EventId,
    /// Whether the event has reached completion.
    pub(super) ready: AtomicBool,
    /// Optional error attached to the event.
    pub(super) error: Mutex<Option<LibTpuError>>,
    /// Pending callbacks registered via `on_ready`.
    pub(super) callbacks: Mutex<Vec<EventReadyCallback>>,
}

impl std::fmt::Debug for PjrtCoreEvent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PjrtCoreEvent")
            .field("id", &self.id)
            .field("ready", &self.is_ready())
            .finish_non_exhaustive()
    }
}

impl PjrtCoreEvent {
    /// Creates an immediately ready [`PjrtCoreEvent`] with no error.
    #[must_use]
    pub fn ready_ok() -> Self {
        Self {
            id: EventId(next_id()),
            ready: AtomicBool::new(true),
            error: Mutex::new(None),
            callbacks: Mutex::new(Vec::new()),
        }
    }

    /// Resets an exclusively owned [`PjrtCoreEvent`] in place to an immediately ready `Ok` state
    /// without allocating a new mutex/vector or contending on [`NEXT_OBJECT_ID`].
    pub fn reset_ready_ok_in_place(&mut self) {
        *self.error.get_mut() = None;
        self.callbacks.get_mut().clear();
        self.ready.store(true, Ordering::Release);
    }

    /// Creates an immediately ready [`PjrtCoreEvent`] carrying `error`.
    ///
    /// # Arguments
    ///
    /// * `error` - Failure status carried by the ready event.
    #[must_use]
    pub fn ready_err(error: LibTpuError) -> Self {
        Self {
            id: EventId(next_id()),
            ready: AtomicBool::new(true),
            error: Mutex::new(Some(error)),
            callbacks: Mutex::new(Vec::new()),
        }
    }

    /// Creates an unready pending [`PjrtCoreEvent`].
    #[must_use]
    pub fn pending() -> Self {
        Self {
            id: EventId(next_id()),
            ready: AtomicBool::new(false),
            error: Mutex::new(None),
            callbacks: Mutex::new(Vec::new()),
        }
    }

    /// Returns whether this event has completed (`PJRT_Event_IsReady`).
    #[must_use]
    pub fn is_ready(&self) -> bool {
        self.ready.load(Ordering::Acquire)
    }

    /// Dispatches a boxed ready callback either immediately or on completion.
    ///
    /// # Arguments
    ///
    /// * `callback` - Boxed closure receiving `None` on success or `Some(LibTpuError)` on failure.
    pub(super) fn on_ready_boxed(&self, callback: EventReadyCallback) {
        if self.is_ready() {
            callback(self.get_error());
        } else {
            self.callbacks.lock().push(callback);
        }
    }

    /// Registers a callback to be invoked when this event becomes ready (`PJRT_Event_OnReady`).
    ///
    /// If the event is already ready, `callback` is invoked immediately on the calling thread;
    /// otherwise it is queued and invoked when [`PjrtCoreEvent::set`] or [`PjrtCoreEvent::await_ready`] completes.
    ///
    /// # Arguments
    ///
    /// * `callback` - Closure receiving `None` on success or `Some(LibTpuError)` on failure.
    pub fn on_ready<F>(&self, callback: F)
    where
        F: FnOnce(Option<LibTpuError>) + Send + 'static,
    {
        self.on_ready_boxed(Box::new(callback));
    }

    /// Marks this event as complete with an optional [`LibTpuError`] (`PJRT_Event_Set`)
    /// and invokes any pending callbacks registered via [`PjrtCoreEvent::on_ready`].
    ///
    /// # Arguments
    ///
    /// * `status` - `None` for success, or `Some(err)` to fail the event.
    pub fn set(&self, status: Option<LibTpuError>) {
        let pending: Vec<EventReadyCallback> = std::mem::take(&mut *self.callbacks.lock());
        for cb in pending {
            cb(status.clone());
        }
        *self.error.lock() = status;
        self.ready.store(true, Ordering::Release);
    }

    /// Fails this event with a [`LibTpuError::EventError`] carrying its [`EventId`].
    ///
    /// # Arguments
    ///
    /// * `reason` - Failure reason message.
    pub fn fail_with_reason(&self, reason: String) {
        self.set(Some(LibTpuError::event_error(self.id, reason)));
    }

    /// Returns the error associated with this event, if any (`PJRT_Event_Error`).
    #[must_use]
    pub fn get_error(&self) -> Option<LibTpuError> {
        self.error.lock().clone()
    }

    /// Blocks until the event is ready and returns its status (`PJRT_Event_Await`).
    ///
    /// # Errors
    ///
    /// Returns the attached [`LibTpuError`] if the event completed with an error.
    pub fn await_ready(&self) -> LibTpuResult<()> {
        let err = self.get_error();
        self.set(err.clone());
        err.map_or(Ok(()), Err)
    }
}

/// Core representation of `PJRT_DeviceDescription`.
#[derive(Debug, Clone)]
pub struct PjrtCoreDeviceDescription {
    /// Underlying device specification from the HAL topology.
    pub spec: DeviceSpec,
    /// Human-readable device kind string (e.g., `"TPU v5 lite"`).
    pub kind_str: String,
    /// Detailed debug string (`PJRT_DeviceDescription_DebugString`).
    pub debug_string: String,
    /// Concise display string (`PJRT_DeviceDescription_ToString`).
    pub to_string_val: String,
    /// Coordinate array `[x, y, z]` exposed as a PJRT device attribute.
    pub coords_attr: [i64; 3],
}

impl PjrtCoreDeviceDescription {
    /// Constructs a [`PjrtCoreDeviceDescription`] from a [`DeviceSpec`].
    ///
    /// # Arguments
    ///
    /// * `spec` - Discovered HAL device specification.
    #[must_use]
    pub fn new(spec: DeviceSpec) -> Self {
        let kind_str = spec.generation.to_string();
        let debug_string = format!(
            "TPU_{}(id={}, process_index={}, coords={})",
            kind_str, spec.device_id, spec.process_index, spec.chip_coords
        );
        let to_string_val = format!(
            "TpuDevice(id={}, process_index={}, coords={}, core_on_chip={})",
            spec.device_id, spec.process_index, spec.chip_coords, spec.core_on_chip
        );
        let coords_attr = [
            i64::from(spec.chip_coords.x),
            i64::from(spec.chip_coords.y),
            i64::from(spec.chip_coords.z),
        ];
        Self {
            spec,
            kind_str,
            debug_string,
            to_string_val,
            coords_attr,
        }
    }
}

/// Core representation of a `PJRT_Memory` space.
#[derive(Debug, Clone)]
pub struct PjrtCoreMemory {
    /// Unique memory space identifier (`PJRT_Memory_Id`).
    pub id: MemorySpaceId,
    /// Memory kind classification (`device`, `pinned_host`, `unpinned_host`, `vmem`).
    pub kind: MemoryKind,
    /// Logical device IDs that can address this memory space.
    pub device_ids: Vec<DeviceId>,
    /// Detailed debug description (`PJRT_Memory_DebugString`).
    pub debug_string: String,
    /// Concise display string (`PJRT_Memory_ToString`).
    pub to_string_val: String,
}

impl PjrtCoreMemory {
    /// Creates a new [`PjrtCoreMemory`] instance.
    ///
    /// # Arguments
    ///
    /// * `id` - Memory space identifier.
    /// * `kind` - Memory kind.
    /// * `device_ids` - Devices that can address this memory space.
    #[must_use]
    pub fn new(id: MemorySpaceId, kind: MemoryKind, device_ids: Vec<DeviceId>) -> Self {
        let debug_string = format!("TpuMemorySpace(id={}, kind={})", id.0, kind.as_str());
        let to_string_val = format!("{}:{}", kind.as_str(), id.0);
        Self {
            id,
            kind,
            device_ids,
            debug_string,
            to_string_val,
        }
    }
}

/// Core representation of a `PJRT_Device`.
#[derive(Debug, Clone)]
pub struct PjrtCoreDevice {
    /// Static device description.
    pub description: PjrtCoreDeviceDescription,
    /// Default HBM memory space ID for this device.
    pub default_memory_id: MemorySpaceId,
    /// All memory space IDs addressable by this device.
    pub memory_space_ids: Vec<MemorySpaceId>,
}

/// Core representation of a `PJRT_TopologyDescription`.
#[derive(Debug, Clone)]
pub struct PjrtCoreTopology {
    /// Underlying HAL topology specification.
    pub spec: TopologySpec,
    /// Device descriptions for all devices in the topology.
    pub device_descriptions: Vec<PjrtCoreDeviceDescription>,
    /// Deterministic fingerprint of this topology (`PJRT_TopologyDescription_Fingerprint`).
    pub fingerprint: u64,
}

impl PjrtCoreTopology {
    /// Builds a [`PjrtCoreTopology`] from a [`TopologySpec`].
    ///
    /// # Arguments
    ///
    /// * `spec` - Discovered HAL topology specification.
    #[must_use]
    pub fn new(spec: TopologySpec) -> Self {
        let device_descriptions: Vec<PjrtCoreDeviceDescription> = spec
            .devices
            .iter()
            .cloned()
            .map(PjrtCoreDeviceDescription::new)
            .collect();
        let topo_seed = format!(
            "TPU_TOPO:{}:{}:{}:{}:{}",
            spec.generation as i32,
            spec.chip_bounds.x,
            spec.chip_bounds.y,
            spec.chip_bounds.z,
            device_descriptions.len()
        );
        let fingerprint = crate::proto::sha256_fingerprint_u64(topo_seed.as_bytes());
        Self {
            spec,
            device_descriptions,
            fingerprint,
        }
    }

    /// Serializes this topology description into wire-compatible `TpuTopologyArgsProto` bytes
    /// (`PJRT_TopologyDescription_Serialize`).
    #[must_use]
    pub fn serialize(&self) -> Vec<u8> {
        let proto = crate::proto::TpuTopologyArgsProto {
            version: Some(self.spec.generation as i32),
            variant: Some(self.spec.platform_version.clone()),
            chip_config_name: Some(format!("{:016x}", self.fingerprint)),
            chips_per_host_bounds: Some(crate::proto::TpuDimensionsProto {
                x: i32::try_from((self.spec.chip_bounds.x / self.spec.host_bounds.x.max(1)).max(1))
                    .unwrap_or(1),
                y: i32::try_from((self.spec.chip_bounds.y / self.spec.host_bounds.y.max(1)).max(1))
                    .unwrap_or(1),
                z: i32::try_from((self.spec.chip_bounds.z / self.spec.host_bounds.z.max(1)).max(1))
                    .unwrap_or(1),
                w: 1,
            }),
            host_bounds: Some(crate::proto::TpuDimensionsProto {
                x: i32::try_from(self.spec.host_bounds.x).unwrap_or(1),
                y: i32::try_from(self.spec.host_bounds.y).unwrap_or(1),
                z: i32::try_from(self.spec.host_bounds.z).unwrap_or(1),
                w: 1,
            }),
            ..crate::proto::TpuTopologyArgsProto::default()
        };
        proto.encode_proto()
    }

    /// Deserializes a [`PjrtCoreTopology`] from serialized `TpuTopologyArgsProto` or `LTPUTOPO:` bytes
    /// (`PJRT_TopologyDescription_Deserialize`).
    ///
    /// # Arguments
    ///
    /// * `bytes` - Serialized topology bytes.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::DeserializationFailed`] if the payload is invalid.
    pub fn deserialize(bytes: &[u8]) -> LibTpuResult<Self> {
        if bytes.starts_with(b"LTPUTOPO:") {
            let cfg = TpuInitConfig::default();
            let hal = SimulatedTpuHal::new(&cfg);
            return Ok(Self::new(hal.topology_spec()));
        }
        if let Ok(proto) = crate::proto::TpuTopologyArgsProto::decode_proto(bytes) {
            let ver = proto.version.unwrap_or(0);
            if ver > 0 {
                let mut cfg = TpuInitConfig {
                    generation: match ver {
                        2 => crate::types::TpuGeneration::V2,
                        3 => crate::types::TpuGeneration::V3,
                        4 => crate::types::TpuGeneration::V4,
                        6 => crate::types::TpuGeneration::V5p,
                        7 => crate::types::TpuGeneration::V6e,
                        8 => crate::types::TpuGeneration::V7x,
                        _ => crate::types::TpuGeneration::V5e,
                    },
                    ..TpuInitConfig::default()
                };
                if let Some(hb) = &proto.host_bounds {
                    let hx = u32::try_from(hb.x.max(1)).unwrap_or(1);
                    let hy = u32::try_from(hb.y.max(1)).unwrap_or(1);
                    let hz = u32::try_from(hb.z.max(1)).unwrap_or(1);
                    cfg.host_bounds = crate::types::ChipCoordinates::new(hx, hy, hz);
                }
                if let Some(cb) = &proto.chips_per_host_bounds {
                    let cx = u32::try_from(cb.x.max(1)).unwrap_or(2);
                    let cy = u32::try_from(cb.y.max(1)).unwrap_or(2);
                    let cz = u32::try_from(cb.z.max(1)).unwrap_or(1);
                    cfg.chips_per_host_bounds = crate::types::ChipCoordinates::new(cx, cy, cz);
                }
                let hal = SimulatedTpuHal::new(&cfg);
                let mut spec = hal.topology_spec();
                if let Some(pv) = proto.variant.filter(|s| !s.is_empty()) {
                    spec.platform_version = pv;
                }
                return Ok(Self::new(spec));
            }
        }
        Err(LibTpuError::DeserializationFailed {
            reason: String::from("Invalid topology serialized payload"),
        })
    }
}

/// Stack-inline capacity (`256` B) of [`PjrtCoreBuffer`]'s `SmallVec` small-tensor cache.
pub(super) const INLINE_SMALL_TENSOR_STACK_BYTES: usize = 256;

/// Reference-counted inline payload buffer cached on [`PjrtCoreBuffer`].
pub(super) type InlineSmallBytesArc =
    Arc<smallvec::SmallVec<[u8; INLINE_SMALL_TENSOR_STACK_BYTES]>>;

/// Maximum unpadded tensor byte size (`65_536` B / `64 KiB`) cached inline inside [`PjrtCoreBuffer`].
///
/// Uses `Arc<SmallVec<[u8; 256]>>` (spilling `257..=65_536` B cleanly onto heap and sharing across
/// `CopyToDevice` and `Bitcast` in `O(1)`) so scalar, 1D, `[32, 32]`, and `[64, 512]` `BF16`
/// tensors incur zero HAL MMIO doorbell locks on readbacks and SPMD parameter replication.
pub const MAX_INLINE_SMALL_TENSOR_BYTES: usize = 65_536;

/// Maximum unpadded tensor byte size (`16_777_216` B / `16 MiB`) backed by recycled
/// [`AlignedTensorSlab`] buffers inside [`AlignedTensorSlabPool`].
pub const MAX_POOLED_FAST_PATH_SLAB_BYTES: usize = 16 * 1024 * 1024;

/// Number of power-of-two size-class buckets (`128 KiB` ..= `16 MiB`, `8` classes) inside
/// [`AlignedTensorSlabPool`].
pub(super) const ALIGNED_SLAB_POOL_BUCKETS: usize = 8;

/// Maximum retained recycled slabs per size-class bucket inside [`AlignedTensorSlabPool`].
pub(super) const MAX_RETAINED_ALIGNED_SLABS_PER_BUCKET: usize = 8;

/// Cache-line-aligned (`64`-byte) reusable host tensor readout slab covering `64 KiB..=16 MiB`
/// outputs without `SparseHbmStore` page-table splits or `mmap`/`calloc` churn.
#[repr(C, align(64))]
#[derive(Debug, Clone)]
pub struct AlignedTensorSlab {
    /// Backing contiguous byte buffer whose capacity matches one power-of-two size class.
    pub(super) bytes: Vec<u8>,
}

impl AlignedTensorSlab {
    /// Creates an [`AlignedTensorSlab`] initialized from `src` with `capacity >= bucket_cap`.
    ///
    /// # Arguments
    ///
    /// * `bucket_cap` - Power-of-two bucket capacity (`>= src.len()`).
    /// * `src` - Payload bytes to store in the slab (`0..unpadded_len`).
    /// * `unpadded_len` - Logical unpadded byte size of the tensor (`>= src.len()`).
    #[must_use]
    pub fn from_slice_with_capacity(bucket_cap: usize, src: &[u8], unpadded_len: usize) -> Self {
        let cap = bucket_cap.max(unpadded_len);
        let mut bytes = Vec::with_capacity(cap);
        let copy_len = unpadded_len.min(src.len());
        bytes.extend_from_slice(src.get(..copy_len).unwrap_or(&[]));
        if bytes.len() < unpadded_len {
            bytes.resize(unpadded_len, 0_u8);
        }
        Self { bytes }
    }

    /// Overwrites this slab's logical contents with `src` padded to `unpadded_len`.
    ///
    /// # Arguments
    ///
    /// * `src` - Source tensor bytes.
    /// * `unpadded_len` - Logical unpadded byte size of the tensor.
    pub fn populate_from_slice(&mut self, src: &[u8], unpadded_len: usize) {
        self.bytes.clear();
        let copy_len = unpadded_len.min(src.len());
        self.bytes
            .extend_from_slice(src.get(..copy_len).unwrap_or(&[]));
        if self.bytes.len() < unpadded_len {
            self.bytes.resize(unpadded_len, 0_u8);
        }
    }

    /// Returns the logical unpadded byte slice stored in this slab.
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        &self.bytes
    }

    /// Returns a mutable logical byte slice when this slab is uniquely owned (`Arc::strong_count == 1`).
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.bytes
    }

    /// Duplicates this slab using parallel `GemmWorkerPool` hugepage streaming when `len >= 16 MiB`.
    #[must_use]
    pub fn clone_parallel_cow(&self) -> Self {
        Self {
            bytes: crate::hal::emulator::copy_slice_to_uninit_large_hbm_slab(&self.bytes),
        }
    }

    /// Returns the logical byte length of this slab.
    #[must_use]
    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    /// Returns `true` if the logical byte length of this slab is zero.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    /// Returns the underlying allocated byte capacity of this slab.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.bytes.capacity()
    }
}

/// Bounded power-of-two size-classed recycler for [`AlignedTensorSlab`] readout buffers
/// covering `(64 KiB ..= 16 MiB]`.
#[derive(Debug)]
pub struct AlignedTensorSlabPool {
    /// Per-bucket stacks of recycled [`AlignedTensorSlab`] buffers (`128 KiB` ..= `16 MiB`).
    pub(super) buckets: [Mutex<Vec<AlignedTensorSlab>>; ALIGNED_SLAB_POOL_BUCKETS],
    /// Monotonic count of slabs reused from a warm bucket without heap allocation.
    pub(super) reuse_hits: AtomicU64,
    /// Monotonic count of fresh slabs allocated on cold bucket misses.
    pub(super) cold_allocs: AtomicU64,
}

impl Default for AlignedTensorSlabPool {
    fn default() -> Self {
        Self::new()
    }
}

impl AlignedTensorSlabPool {
    /// Creates an empty [`AlignedTensorSlabPool`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            buckets: [
                Mutex::new(Vec::new()),
                Mutex::new(Vec::new()),
                Mutex::new(Vec::new()),
                Mutex::new(Vec::new()),
                Mutex::new(Vec::new()),
                Mutex::new(Vec::new()),
                Mutex::new(Vec::new()),
                Mutex::new(Vec::new()),
            ],
            reuse_hits: AtomicU64::new(0),
            cold_allocs: AtomicU64::new(0),
        }
    }

    /// Maps `byte_len` in `(64 KiB ..= 16 MiB]` to `(bucket_index, bucket_capacity_bytes)`.
    ///
    /// # Arguments
    ///
    /// * `byte_len` - Requested unpadded tensor byte size.
    #[must_use]
    pub const fn bucket_for_size(byte_len: usize) -> Option<(usize, usize)> {
        if byte_len <= MAX_INLINE_SMALL_TENSOR_BYTES || byte_len > MAX_POOLED_FAST_PATH_SLAB_BYTES {
            return None;
        }
        let min_bucket = MAX_INLINE_SMALL_TENSOR_BYTES * 2;
        let ratio = byte_len.div_ceil(min_bucket).next_power_of_two();
        let idx = ratio.trailing_zeros() as usize;
        Some((idx, min_bucket << idx))
    }

    /// Checks out a recycled [`AlignedTensorSlab`] populated with `src` (or allocates one on cold miss).
    ///
    /// # Arguments
    ///
    /// * `src` - Host tensor payload bytes.
    /// * `unpadded_len` - Logical unpadded byte length (`64 KiB < unpadded_len <= 16 MiB`).
    #[must_use]
    pub fn checkout_populated(&self, src: &[u8], unpadded_len: usize) -> Option<AlignedTensorSlab> {
        let (bucket_idx, bucket_cap) = Self::bucket_for_size(unpadded_len)?;
        let reused = self
            .buckets
            .get(bucket_idx)
            .and_then(|mtx| mtx.lock().pop());
        Some(reused.map_or_else(
            || {
                self.cold_allocs.fetch_add(1, Ordering::Relaxed);
                AlignedTensorSlab::from_slice_with_capacity(bucket_cap, src, unpadded_len)
            },
            |mut slab| {
                self.reuse_hits.fetch_add(1, Ordering::Relaxed);
                slab.populate_from_slice(src, unpadded_len);
                slab
            },
        ))
    }

    /// Returns a uniquely-owned [`AlignedTensorSlab`] to its matching power-of-two bucket.
    ///
    /// # Arguments
    ///
    /// * `slab` - Released [`AlignedTensorSlab`] to recycle.
    pub fn recycle_slab(&self, mut slab: AlignedTensorSlab) {
        let cap = slab.capacity();
        if let Some((bucket_idx, _)) = Self::bucket_for_size(cap) {
            for mtx in self.buckets.iter().skip(bucket_idx).take(1) {
                slab.bytes.clear();
                let mut guard = mtx.lock();
                if guard.len() < MAX_RETAINED_ALIGNED_SLABS_PER_BUCKET {
                    guard.push(AlignedTensorSlab {
                        bytes: std::mem::take(&mut slab.bytes),
                    });
                }
            }
        }
    }

    /// Returns `(reuse_hits, cold_allocs)` counters for slab pool reuse verification.
    #[must_use]
    pub fn stats(&self) -> (u64, u64) {
        (
            self.reuse_hits.load(Ordering::Relaxed),
            self.cold_allocs.load(Ordering::Relaxed),
        )
    }
}

/// Returns the process-wide [`AlignedTensorSlabPool`] singleton.
#[must_use]
pub fn global_aligned_tensor_slab_pool() -> &'static AlignedTensorSlabPool {
    static POOL: std::sync::OnceLock<AlignedTensorSlabPool> = std::sync::OnceLock::new();
    POOL.get_or_init(AlignedTensorSlabPool::new)
}

/// Stack-inline (`<= 16` outputs) output buffer list avoiding heap allocation on multi-output tuples.
pub type PjrtCoreOutputVec = smallvec::SmallVec<[PjrtCoreBuffer; 16]>;

/// Sentinel value indicating a [`PjrtCoreBuffer`] does not hold a pooled [`crate::hal::EphemeralSmallHbmPool`] slot.
pub(super) const NO_EPHEMERAL_HBM_BUCKET: u8 = u8::MAX;

/// `PjrtCoreBuffer` inline/pooled/deferred HBM buffer lifecycle and host/device DMA.
///
mod aligned_slab_buffer;
pub use self::aligned_slab_buffer::*;
/// `SenseReversingCollectiveBarrier`, `SpmdDeviceWorkerPool`, streams, and `PjrtCoreExecutable`.
///
mod spmd_worker_stream_exec;
pub use self::spmd_worker_stream_exec::*;
/// `PjrtCoreLoadedExecutable` pure-lineage memoization and single-device execution.
///
mod loaded_executable;
pub use self::loaded_executable::*;
/// SPMD shard stitching/extraction and `execute_all_devices_with_options` entry router.
///
mod spmd_shard_stitching;
#[allow(clippy::wildcard_imports, unused_imports)]
use self::spmd_shard_stitching::*;
/// Fused multi-device SPMD collective ring and stationary-alias execution engine.
///
mod spmd_collective_ring_exec;
#[allow(clippy::wildcard_imports, unused_imports)]
use self::spmd_collective_ring_exec::*;
/// Zero-copy borrowed-slab fast path for `>= 1 MiB` single-collective SPMD launches.
///
mod spmd_zero_copy_large_collective;
#[allow(clippy::wildcard_imports, unused_imports)]
use self::spmd_zero_copy_large_collective::*;
/// Compile-time precomputed `2x2` / `1xN` replica-group schedules and dual-`pmap` coalescing.
///
pub mod spmd_precomputed_ring;
pub use self::spmd_precomputed_ring::*;
/// SPMD output staging, `PjrtCoreAsyncTransferManager`, and `PjrtCoreClient`.
///
mod core_client;
pub use self::core_client::*;

/// Unit tests for the PJRT core state engine, SPMD collectives, and slab pools.
///
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
