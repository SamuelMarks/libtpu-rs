//! Safe, thread-safe Rust PJRT domain engine backing all `PJRT_*` C API handles.
//!
//! Provides [`PjrtCoreClient`], [`PjrtCoreDevice`], [`PjrtCoreDeviceDescription`],
//! [`PjrtCoreMemory`], [`PjrtCoreBuffer`], [`PjrtCoreEvent`], [`PjrtCoreTopology`],
//! [`PjrtCoreExecutable`], [`PjrtCoreLoadedExecutable`], and [`PjrtCoreCopyToDeviceStream`].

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
static NEXT_OBJECT_ID: AtomicU64 = AtomicU64::new(1);

/// Allocates a fresh globally unique 64-bit object ID.
fn next_id() -> u64 {
    NEXT_OBJECT_ID.fetch_add(1, Ordering::Relaxed)
}

/// Boxed callback invoked when a [`PjrtCoreEvent`] transitions to the ready state.
pub type EventReadyCallback = Box<dyn FnOnce(Option<LibTpuError>) + Send + 'static>;

/// Core representation of a `PJRT_Event` asynchronous completion notification.
pub struct PjrtCoreEvent {
    /// Unique event identifier.
    pub id: EventId,
    /// Whether the event has reached completion.
    ready: AtomicBool,
    /// Optional error attached to the event.
    error: Mutex<Option<LibTpuError>>,
    /// Pending callbacks registered via `on_ready`.
    callbacks: Mutex<Vec<EventReadyCallback>>,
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
    fn on_ready_boxed(&self, callback: EventReadyCallback) {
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
const INLINE_SMALL_TENSOR_STACK_BYTES: usize = 256;

/// Reference-counted inline payload buffer cached on [`PjrtCoreBuffer`].
type InlineSmallBytesArc = Arc<smallvec::SmallVec<[u8; INLINE_SMALL_TENSOR_STACK_BYTES]>>;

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
const ALIGNED_SLAB_POOL_BUCKETS: usize = 8;

/// Maximum retained recycled slabs per size-class bucket inside [`AlignedTensorSlabPool`].
const MAX_RETAINED_ALIGNED_SLABS_PER_BUCKET: usize = 8;

/// Cache-line-aligned (`64`-byte) reusable host tensor readout slab covering `64 KiB..=16 MiB`
/// outputs without `SparseHbmStore` page-table splits or `mmap`/`calloc` churn.
#[repr(C, align(64))]
#[derive(Debug, Clone)]
pub struct AlignedTensorSlab {
    /// Backing contiguous byte buffer whose capacity matches one power-of-two size class.
    bytes: Vec<u8>,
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
    buckets: [Mutex<Vec<AlignedTensorSlab>>; ALIGNED_SLAB_POOL_BUCKETS],
    /// Monotonic count of slabs reused from a warm bucket without heap allocation.
    reuse_hits: AtomicU64,
    /// Monotonic count of fresh slabs allocated on cold bucket misses.
    cold_allocs: AtomicU64,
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
const NO_EPHEMERAL_HBM_BUCKET: u8 = u8::MAX;

/// Core representation of a `PJRT_Buffer` on-device tensor allocation.
#[derive(Debug)]
pub struct PjrtCoreBuffer {
    /// Unique buffer ID.
    pub id: BufferId,
    /// Content-lineage ID shared across `CopyToDevice` replicas and zero-copy `Bitcast` views,
    /// invalidated automatically whenever the buffer's backing payload is mutated.
    pub content_lineage_id: AtomicU64,
    /// Owning device ID.
    pub device_id: DeviceId,
    /// Owning memory space ID.
    pub memory_id: MemorySpaceId,
    /// Validated tensor shape and layout.
    pub shape: Shape,
    /// Allocated HBM address on the HAL.
    pub address: DeviceAddress,
    /// Reference to the backing HAL for DMA reads and writes.
    pub hal: Arc<dyn TpuHal>,
    /// Optional `(hbm_write_epoch, inline_bytes)` `<= 64 KiB` cache avoiding HAL locks on small readbacks.
    inline_small_bytes: Mutex<Option<(u64, InlineSmallBytesArc)>>,
    /// Optional `(hbm_write_epoch, Arc<AlignedTensorSlab>)` `(64 KiB..=16 MiB]` pooled slab cache.
    pooled_fast_slab: Mutex<Option<(u64, Arc<AlignedTensorSlab>)>>,
    /// Optional deferred large (`>= 256 KiB`) donated output payload flushed lazily to HBM only if
    /// raw device-address access is requested, eliminating multi-GiB per-step HBM `memcpy`s.
    deferred_hbm_bytes: Mutex<Option<Arc<Vec<u8>>>>,
    /// Optional error status recorded on this buffer (`PJRT_Client_CreateErrorBuffer`).
    ready_error: Mutex<Option<LibTpuError>>,
    /// Atomic deletion flag (`PJRT_Buffer_Delete` / `PJRT_Buffer_IsDeleted`).
    deleted: AtomicBool,
    /// Atomic alias-fulfillment flag (`PJRT_Client_FulfillAliasBuffer`).
    fulfilled: AtomicBool,
    /// Tracks whether `inline_small_bytes` holds an authoritative payload not yet flushed to `address`.
    hbm_dirty: AtomicBool,
    /// Size-class bucket (`0..5`) when `address` was checked out from [`TpuHal::checkout_ephemeral_small_hbm`],
    /// or [`NO_EPHEMERAL_HBM_BUCKET`] when unpooled.
    ephemeral_hbm_bucket: std::sync::atomic::AtomicU8,
    /// External reference count (`PJRT_Buffer_IncreaseExternalReferenceCount`).
    external_ref_count: AtomicI64,
    /// Shared atomic HBM storage reference count across zero-copy `PJRT_Buffer_Bitcast` views.
    storage_refcount: Arc<AtomicUsize>,
    /// Host buffer pinning mode selected during `PJRT_Client_BufferFromHostBuffer`.
    pub host_pin_mode: crate::types::HostBufferPinMode,
}

impl PjrtCoreBuffer {
    /// Creates a new [`PjrtCoreBuffer`] backed by an allocated HBM [`DeviceAddress`].
    ///
    /// # Arguments
    ///
    /// * `device_id` - Owning logical TPU device.
    /// * `memory_id` - Owning memory space ID.
    /// * `shape` - Validated tensor shape.
    /// * `address` - Allocated HBM device address.
    /// * `hal` - Backing HAL instance.
    pub fn new(
        device_id: DeviceId,
        memory_id: MemorySpaceId,
        shape: Shape,
        address: DeviceAddress,
        hal: Arc<dyn TpuHal>,
    ) -> Self {
        let raw_id = next_id();
        Self {
            id: BufferId(raw_id),
            content_lineage_id: AtomicU64::new(raw_id),
            device_id,
            memory_id,
            shape,
            address,
            hal,
            inline_small_bytes: Mutex::new(None),
            pooled_fast_slab: Mutex::new(None),
            deferred_hbm_bytes: Mutex::new(None),
            ready_error: Mutex::new(None),
            deleted: AtomicBool::new(false),
            fulfilled: AtomicBool::new(false),
            hbm_dirty: AtomicBool::new(false),
            ephemeral_hbm_bucket: std::sync::atomic::AtomicU8::new(NO_EPHEMERAL_HBM_BUCKET),
            external_ref_count: AtomicI64::new(1),
            storage_refcount: Arc::new(AtomicUsize::new(1)),
            host_pin_mode: crate::types::HostBufferPinMode::BounceSlabStaged,
        }
    }

    /// Computes a deterministic high-bit-tagged content-lineage identifier (`>= 1 << 63`,
    /// disjoint from monotonic `next_id()` counters) for medium-small (`4 KiB..=64 KiB`) host
    /// payloads so repeated SPMD host-to-device broadcasts hit per-device VM register memoization.
    ///
    /// # Arguments
    ///
    /// * `host_data` - Contiguous host tensor bytes.
    #[inline]
    #[must_use]
    pub fn content_hash_lineage_id(host_data: &[u8]) -> u64 {
        let [b0, b1, b2, b3, b4, b5, b6, b7, ..] = *blake3::hash(host_data).as_bytes();
        u64::from_le_bytes([b0, b1, b2, b3, b4, b5, b6, b7]) | (1_u64 << 63)
    }

    /// Creates a transient small (`<= 64 KiB`) [`PjrtCoreBuffer`] whose authoritative payload is held
    /// in `inline_arc` and flushed lazily to `address` only if direct HBM access is requested.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Owning logical TPU device.
    /// * `memory_id` - Owning memory space ID.
    /// * `shape` - Validated tensor shape.
    /// * `address` - Pre-allocated HBM [`DeviceAddress`] from [`TpuHal::checkout_ephemeral_small_hbm`].
    /// * `ephemeral_bucket` - Optional [`crate::hal::EphemeralSmallHbmPool`] bucket (`0..5`).
    /// * `lineage_id` - Content-lineage identifier preserved across `CopyToDevice` replication.
    /// * `epoch` - Observed HBM write epoch at creation.
    /// * `inline_arc` - Shared `<= 64 KiB` inline byte buffer.
    /// * `hal` - Backing HAL instance.
    #[allow(clippy::too_many_arguments)]
    fn new_ephemeral_inline(
        device_id: DeviceId,
        memory_id: MemorySpaceId,
        shape: Shape,
        address: DeviceAddress,
        ephemeral_bucket: Option<u8>,
        lineage_id: u64,
        epoch: u64,
        inline_arc: InlineSmallBytesArc,
        hal: Arc<dyn TpuHal>,
    ) -> Self {
        let raw_id = next_id();
        Self {
            id: BufferId(raw_id),
            content_lineage_id: AtomicU64::new(lineage_id),
            device_id,
            memory_id,
            shape,
            address,
            hal,
            inline_small_bytes: Mutex::new(Some((epoch, inline_arc))),
            pooled_fast_slab: Mutex::new(None),
            deferred_hbm_bytes: Mutex::new(None),
            ready_error: Mutex::new(None),
            deleted: AtomicBool::new(false),
            fulfilled: AtomicBool::new(false),
            hbm_dirty: AtomicBool::new(true),
            ephemeral_hbm_bucket: std::sync::atomic::AtomicU8::new(
                ephemeral_bucket.unwrap_or(NO_EPHEMERAL_HBM_BUCKET),
            ),
            external_ref_count: AtomicI64::new(1),
            storage_refcount: Arc::new(AtomicUsize::new(1)),
            host_pin_mode: crate::types::HostBufferPinMode::BounceSlabStaged,
        }
    }

    /// Creates a large [`PjrtCoreBuffer`] backed by a reference-counted `deferred_arc` payload so
    /// replicated SPMD collective outputs (`AllReduce`, `AllGather`) share immutable output slabs
    /// across shards with zero per-shard post-barrier copies.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Owning logical TPU device.
    /// * `memory_id` - Owning memory space ID.
    /// * `shape` - Validated tensor shape.
    /// * `address` - Claimed or allocated HBM [`DeviceAddress`].
    /// * `deferred_arc` - Shared reference-counted unpadded output payload bytes.
    /// * `hal` - Backing HAL instance.
    fn new_deferred_hbm_arc(
        device_id: DeviceId,
        memory_id: MemorySpaceId,
        shape: Shape,
        address: DeviceAddress,
        deferred_arc: Arc<Vec<u8>>,
        hal: Arc<dyn TpuHal>,
    ) -> Self {
        let raw_id = next_id();
        Self {
            id: BufferId(raw_id),
            content_lineage_id: AtomicU64::new(raw_id),
            device_id,
            memory_id,
            shape,
            address,
            hal,
            inline_small_bytes: Mutex::new(None),
            pooled_fast_slab: Mutex::new(None),
            deferred_hbm_bytes: Mutex::new(Some(deferred_arc)),
            ready_error: Mutex::new(None),
            deleted: AtomicBool::new(false),
            fulfilled: AtomicBool::new(false),
            hbm_dirty: AtomicBool::new(true),
            ephemeral_hbm_bucket: std::sync::atomic::AtomicU8::new(NO_EPHEMERAL_HBM_BUCKET),
            external_ref_count: AtomicI64::new(1),
            storage_refcount: Arc::new(AtomicUsize::new(1)),
            host_pin_mode: crate::types::HostBufferPinMode::BounceSlabStaged,
        }
    }

    /// Takes ownership of any deferred HBM vector when this buffer is about to be donated into the
    /// next SPMD execution step, avoiding both `to_host_bytes` and HBM writeback copies.
    fn take_deferred_hbm_vec_for_donation(&self) -> Option<Vec<u8>> {
        let arc_v = self.deferred_hbm_bytes.lock().take()?;
        self.hbm_dirty.store(false, Ordering::Release);
        Some(Arc::try_unwrap(arc_v).unwrap_or_else(|shared| (*shared).clone()))
    }

    /// Flushes any deferred payload to `self.address` and detaches `self.address` from
    /// [`crate::hal::EphemeralSmallHbmPool`] recycling so a `PJRT_RawBuffer` alias observes true
    /// HBM deallocation on `PJRT_Buffer_Delete` without pool use-after-recycle aliasing.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if writing the deferred inline payload to HBM fails.
    pub fn flush_dirty_hbm_and_pin_raw_alias(&self) -> LibTpuResult<()> {
        self.flush_dirty_hbm_if_needed()?;
        self.ephemeral_hbm_bucket
            .store(NO_EPHEMERAL_HBM_BUCKET, Ordering::Release);
        Ok(())
    }

    /// Flushes any deferred inline payload to `self.address` in HBM before direct device-address access.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if writing the deferred inline payload to HBM fails.
    pub fn flush_dirty_hbm_if_needed(&self) -> LibTpuResult<()> {
        if self.hbm_dirty.swap(false, Ordering::AcqRel) {
            let deferred_arc = self.deferred_hbm_bytes.lock().clone();
            if let Some(arc_v) = deferred_arc {
                self.hal
                    .write_device_memory(self.device_id, self.address, arc_v.as_slice())?;
                return Ok(());
            }
            let payload = self
                .inline_small_bytes
                .lock()
                .as_ref()
                .map(|(_, arc_b)| Arc::clone(arc_b))
                .unwrap_or_default();
            self.hal
                .write_device_memory(self.device_id, self.address, payload.as_slice())?;
            let new_ep = crate::runtime_state::current_hal_hbm_write_epoch();
            *self.inline_small_bytes.lock() = Some((new_ep, payload));
        }
        Ok(())
    }

    /// Populates the inline `SmallVec` cache (`<= 64 KiB`) or recycled [`AlignedTensorSlab`] cache
    /// (`64 KiB < unpadded <= 16 MiB`).
    ///
    /// # Arguments
    ///
    /// * `host_data` - Host payload bytes written to this buffer.
    pub fn cache_inline_small_bytes(&self, host_data: &[u8]) {
        let unpadded = self.shape.unpadded_byte_size().0;
        let epoch = crate::runtime_state::current_hal_hbm_write_epoch();
        if unpadded <= MAX_INLINE_SMALL_TENSOR_BYTES {
            let mut inline = smallvec::SmallVec::<[u8; INLINE_SMALL_TENSOR_STACK_BYTES]>::from_elem(
                0_u8, unpadded,
            );
            for (dst_b, &src_b) in inline.iter_mut().zip(host_data.iter()) {
                *dst_b = src_b;
            }
            *self.inline_small_bytes.lock() = Some((epoch, Arc::new(inline)));
            self.recycle_pooled_fast_slab_locked();
        } else if let Some(slab) =
            global_aligned_tensor_slab_pool().checkout_populated(host_data, unpadded)
        {
            *self.inline_small_bytes.lock() = None;
            let prev = self
                .pooled_fast_slab
                .lock()
                .replace((epoch, Arc::new(slab)));
            if let Some((_, old_arc)) = prev
                && let Ok(owned) = Arc::try_unwrap(old_arc)
            {
                global_aligned_tensor_slab_pool().recycle_slab(owned);
            }
        }
    }

    /// Releases and recycles any uniquely-owned [`AlignedTensorSlab`] attached to this buffer.
    fn recycle_pooled_fast_slab_locked(&self) {
        let prev = self.pooled_fast_slab.lock().take();
        if let Some((_, arc_slab)) = prev
            && let Ok(owned) = Arc::try_unwrap(arc_slab)
        {
            global_aligned_tensor_slab_pool().recycle_slab(owned);
        }
    }

    /// Releases and recycles any uniquely-owned deferred HBM slab attached to this buffer.
    fn recycle_deferred_hbm_locked(&self) {
        let prev_deferred = self.deferred_hbm_bytes.lock().take();
        if let Some(arc_v) = prev_deferred
            && let Ok(owned_v) = Arc::try_unwrap(arc_v)
        {
            crate::hal::emulator::recycle_large_hbm_slab(owned_v);
        }
    }

    /// Clears any cached inline or pooled slab payload and advances `content_lineage_id` when backing HBM is mutated.
    pub fn clear_inline_small_bytes(&self) {
        self.hbm_dirty.store(false, Ordering::Release);
        *self.inline_small_bytes.lock() = None;
        self.recycle_deferred_hbm_locked();
        self.recycle_pooled_fast_slab_locked();
        self.content_lineage_id.store(next_id(), Ordering::Release);
    }

    /// Returns `true` if this buffer currently holds an inline `SmallVec` (`<= 64 KiB`) small-tensor cache.
    #[must_use]
    pub fn has_inline_small_bytes(&self) -> bool {
        self.inline_small_bytes.lock().is_some()
    }

    /// Returns `true` if this buffer currently holds a pooled [`AlignedTensorSlab`] (`64 KiB..=16 MiB`) cache.
    #[must_use]
    pub fn has_pooled_fast_slab(&self) -> bool {
        self.pooled_fast_slab.lock().is_some()
    }

    /// Records a readiness error on this buffer (`PJRT_Client_CreateErrorBuffer`).
    ///
    /// # Arguments
    ///
    /// * `error` - Error status to attach to the buffer's readiness event.
    pub fn set_error(&self, error: LibTpuError) {
        *self.ready_error.lock() = Some(error);
    }

    /// Returns a clone of the error status recorded on this buffer, if any.
    #[must_use]
    pub fn ready_error(&self) -> Option<LibTpuError> {
        self.ready_error.lock().clone()
    }

    /// Returns a [`PjrtCoreEvent`] representing the readiness state of this buffer (`PJRT_Buffer_ReadyEvent`).
    #[must_use]
    pub fn ready_event(&self) -> PjrtCoreEvent {
        self.ready_error()
            .map_or_else(PjrtCoreEvent::ready_ok, PjrtCoreEvent::ready_err)
    }

    /// Fulfills this alias buffer by copying the device memory contents of `src` (`PJRT_Client_FulfillAliasBuffer`).
    ///
    /// # Arguments
    ///
    /// * `src` - Source buffer providing the fulfilled device payload.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::BufferDeleted`] if either buffer is deleted,
    /// [`LibTpuError::AliasAlreadyFulfilled`] if already fulfilled, or [`LibTpuError`] if the device copy fails.
    pub fn fulfill_from(&self, src: &Self) -> LibTpuResult<()> {
        if self.is_deleted() {
            return Err(LibTpuError::buffer_deleted(self.id));
        }
        if self.fulfilled.swap(true, Ordering::AcqRel) {
            return Err(LibTpuError::alias_already_fulfilled(self.id));
        }
        let bytes = src.to_host_bytes()?;
        let copy_len = self.shape.unpadded_byte_size().0.min(bytes.len());
        let slice = bytes.get(..copy_len).unwrap_or(&bytes);
        self.hal
            .write_device_memory(self.device_id, self.address, slice)?;
        self.content_lineage_id.store(next_id(), Ordering::Release);
        self.cache_inline_small_bytes(slice);
        Ok(())
    }

    /// Marks this buffer as deleted and frees its underlying HBM allocation (`PJRT_Buffer_Delete`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if deallocation fails.
    pub fn delete(&self) -> LibTpuResult<()> {
        if !self.deleted.swap(true, Ordering::AcqRel) {
            self.clear_inline_small_bytes();
            let bucket = self
                .ephemeral_hbm_bucket
                .swap(NO_EPHEMERAL_HBM_BUCKET, Ordering::AcqRel);
            if self.storage_refcount.fetch_sub(1, Ordering::AcqRel) == 1 {
                if bucket == NO_EPHEMERAL_HBM_BUCKET {
                    self.hal
                        .deallocate_device_memory(self.device_id, self.address)?;
                } else {
                    self.hal
                        .recycle_ephemeral_small_hbm(self.device_id, self.address, bucket)?;
                }
            }
        }
        Ok(())
    }

    /// Returns whether this buffer has been deleted (`PJRT_Buffer_IsDeleted`).
    pub fn is_deleted(&self) -> bool {
        self.deleted.load(Ordering::Acquire)
    }

    /// Copies up to `dst.len()` unpadded tensor bytes directly into `dst` without allocating an
    /// intermediate `Vec<u8>` (`PJRT_Buffer_ToHostBuffer` zero-allocation fast path).
    ///
    /// # Arguments
    ///
    /// * `dst` - Destination host byte slice.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::BufferDeleted`] if deleted or [`LibTpuError`] on HAL read failure.
    pub fn read_into_host_slice(&self, dst: &mut [u8]) -> LibTpuResult<usize> {
        if self.is_deleted() {
            return Err(LibTpuError::BufferDeleted {
                buffer_id: self.id.0,
            });
        }
        let sz = self.shape.unpadded_byte_size().0;
        let copy_len = dst.len().min(sz);
        if copy_len == 0 {
            return Ok(0);
        }
        let is_dirty = self.hbm_dirty.load(Ordering::Acquire);
        let cur_epoch = crate::runtime_state::current_hal_hbm_write_epoch();
        {
            let guard = self.inline_small_bytes.lock();
            if let Some((ep, ref inline)) = *guard
                && (is_dirty || ep == cur_epoch)
            {
                let avail = copy_len.min(inline.len());
                for (dst_b, &src_b) in dst.iter_mut().zip(inline.iter()).take(avail) {
                    *dst_b = src_b;
                }
                drop(guard);
                return Ok(avail);
            }
        }
        {
            let def_guard = self.deferred_hbm_bytes.lock();
            if let Some(ref arc_v) = *def_guard {
                let avail = copy_len.min(arc_v.len());
                for (dst_b, &src_b) in dst.iter_mut().zip(arc_v.iter()).take(avail) {
                    *dst_b = src_b;
                }
                drop(def_guard);
                return Ok(avail);
            }
        }
        {
            let slab_guard = self.pooled_fast_slab.lock();
            if let Some((ep, ref slab)) = *slab_guard
                && ep == cur_epoch
            {
                let avail = copy_len.min(slab.len());
                for (dst_b, &src_b) in dst.iter_mut().zip(slab.as_slice().iter()).take(avail) {
                    *dst_b = src_b;
                }
                drop(slab_guard);
                return Ok(avail);
            }
        }
        let dst_sub = dst.get_mut(..copy_len).unwrap_or(&mut []);
        self.hal
            .read_device_memory(self.device_id, self.address, dst_sub)?;
        if copy_len == sz {
            self.cache_inline_small_bytes(dst_sub);
        }
        Ok(copy_len)
    }

    /// Copies the buffer contents to a host byte vector (`PJRT_Buffer_ToHostBuffer`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::BufferDeleted`] if deleted or [`LibTpuError::TransferFailed`] on DMA error.
    pub fn to_host_bytes(&self) -> LibTpuResult<Vec<u8>> {
        if self.is_deleted() {
            return Err(LibTpuError::BufferDeleted {
                buffer_id: self.id.0,
            });
        }
        let sz = self.shape.unpadded_byte_size().0;
        let is_dirty = self.hbm_dirty.load(Ordering::Acquire);
        let cur_epoch = crate::runtime_state::current_hal_hbm_write_epoch();
        {
            let guard = self.inline_small_bytes.lock();
            if let Some((ep, ref inline)) = *guard
                && (is_dirty || ep == cur_epoch)
            {
                let out = inline.to_vec();
                drop(guard);
                return Ok(out);
            }
        }
        {
            let def_guard = self.deferred_hbm_bytes.lock();
            if let Some(ref arc_v) = *def_guard {
                let out =
                    crate::hal::emulator::copy_slice_to_uninit_large_hbm_slab(arc_v.as_slice());
                drop(def_guard);
                return Ok(out);
            }
        }
        {
            let slab_guard = self.pooled_fast_slab.lock();
            if let Some((ep, ref slab)) = *slab_guard
                && ep == cur_epoch
            {
                let out =
                    crate::hal::emulator::copy_slice_to_uninit_large_hbm_slab(slab.as_slice());
                drop(slab_guard);
                return Ok(out);
            }
        }
        let mut out = crate::hal::emulator::take_large_hbm_slab_for_overwrite(sz);
        self.hal
            .read_device_memory(self.device_id, self.address, &mut out)?;
        self.cache_inline_small_bytes(&out);
        Ok(out)
    }

    /// Copies this buffer to another device or memory space (`PJRT_Buffer_CopyToDevice` / `CopyToMemory`).
    ///
    /// # Arguments
    ///
    /// * `dst_device` - Destination logical TPU device.
    /// * `dst_memory` - Destination memory space ID.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if this buffer is deleted or allocation/transfer fails.
    pub fn copy_to_device(
        &self,
        dst_device: DeviceId,
        dst_memory: MemorySpaceId,
    ) -> LibTpuResult<Self> {
        if self.is_deleted() {
            return Err(LibTpuError::BufferDeleted {
                buffer_id: self.id.0,
            });
        }
        let on_dev_size = self.shape.on_device_byte_size();
        let unpadded = self.shape.unpadded_byte_size();
        if unpadded.0 > 0 && unpadded.0 <= MAX_INLINE_SMALL_TENSOR_BYTES {
            let cur_ep = crate::runtime_state::current_hal_hbm_write_epoch();
            let is_dirty = self.hbm_dirty.load(Ordering::Acquire);
            let cached_arc = self
                .inline_small_bytes
                .lock()
                .as_ref()
                .filter(|(ep, _)| is_dirty || *ep == cur_ep)
                .map(|(_, arc_b)| Arc::clone(arc_b));
            let (valid_ep, arc_b) =
                if let Some(hit) = cached_arc {
                    (cur_ep, hit)
                } else {
                    let refreshed_bytes = self.to_host_bytes()?;
                    let new_ep = crate::runtime_state::current_hal_hbm_write_epoch();
                    let arc_new = Arc::new(smallvec::SmallVec::<
                        [u8; INLINE_SMALL_TENSOR_STACK_BYTES],
                    >::from_slice(&refreshed_bytes));
                    *self.inline_small_bytes.lock() = Some((new_ep, Arc::clone(&arc_new)));
                    (new_ep, arc_new)
                };
            let (new_addr, bucket) = self
                .hal
                .checkout_ephemeral_small_hbm(dst_device, on_dev_size)?;
            let lineage = self.content_lineage_id.load(Ordering::Acquire);
            return Ok(Self::new_ephemeral_inline(
                dst_device,
                dst_memory,
                self.shape.clone(),
                new_addr,
                bucket,
                lineage,
                valid_ep,
                arc_b,
                Arc::clone(&self.hal),
            ));
        }
        self.flush_dirty_hbm_if_needed()?;
        let pre_copy_epoch = crate::runtime_state::current_hal_hbm_write_epoch();
        let new_addr =
            self.hal
                .allocate_device_memory(dst_device, MemoryKind::DeviceHbm, on_dev_size)?;
        self.hal.copy_device_to_device(
            self.device_id,
            self.address,
            dst_device,
            new_addr,
            unpadded,
        )?;
        let post_copy_epoch = crate::runtime_state::current_hal_hbm_write_epoch();
        let copied = Self::new(
            dst_device,
            dst_memory,
            self.shape.clone(),
            new_addr,
            Arc::clone(&self.hal),
        );
        copied.content_lineage_id.store(
            self.content_lineage_id.load(Ordering::Acquire),
            Ordering::Release,
        );
        let refreshed_inline = {
            let mut guard = self.inline_small_bytes.lock();
            if let Some((ref mut ep, ref arc_b)) = *guard
                && *ep == pre_copy_epoch
            {
                *ep = post_copy_epoch;
                Some((post_copy_epoch, Arc::clone(arc_b)))
            } else {
                guard.clone()
            }
        };
        *copied.inline_small_bytes.lock() = refreshed_inline;
        let refreshed_slab = {
            let mut guard = self.pooled_fast_slab.lock();
            if let Some((ref mut ep, ref arc_s)) = *guard
                && *ep == pre_copy_epoch
            {
                *ep = post_copy_epoch;
                Some((post_copy_epoch, Arc::clone(arc_s)))
            } else {
                guard.clone()
            }
        };
        *copied.pooled_fast_slab.lock() = refreshed_slab;
        Ok(copied)
    }

    /// Reinterprets this buffer with a new element type and dimensions (`PJRT_Buffer_Bitcast`).
    ///
    /// # Arguments
    ///
    /// * `new_type` - Target element type.
    /// * `new_dims` - Target dimension sizes.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if deleted or if the new shape is invalid.
    pub fn bitcast(&self, new_type: ElementType, new_dims: Vec<i64>) -> LibTpuResult<Self> {
        if self.is_deleted() {
            return Err(LibTpuError::BufferDeleted {
                buffer_id: self.id.0,
            });
        }
        self.flush_dirty_hbm_if_needed()?;
        let new_shape = Shape::new(new_type, new_dims, None, None)?;
        let on_dev_size = new_shape.on_device_byte_size();
        if on_dev_size.0 >= 4096 && on_dev_size == self.shape.on_device_byte_size() {
            let _ = self
                .ephemeral_hbm_bucket
                .swap(NO_EPHEMERAL_HBM_BUCKET, Ordering::AcqRel);
            self.storage_refcount.fetch_add(1, Ordering::Relaxed);
            let cached_inline = self.inline_small_bytes.lock().clone();
            let cached_slab = self.pooled_fast_slab.lock().clone();
            let lineage = self.content_lineage_id.load(Ordering::Acquire);
            return Ok(Self {
                id: BufferId(next_id()),
                content_lineage_id: AtomicU64::new(lineage),
                device_id: self.device_id,
                memory_id: self.memory_id,
                shape: new_shape,
                address: self.address,
                hal: Arc::clone(&self.hal),
                inline_small_bytes: Mutex::new(cached_inline),
                pooled_fast_slab: Mutex::new(cached_slab),
                deferred_hbm_bytes: Mutex::new(None),
                ready_error: Mutex::new(None),
                deleted: AtomicBool::new(false),
                fulfilled: AtomicBool::new(false),
                hbm_dirty: AtomicBool::new(false),
                ephemeral_hbm_bucket: std::sync::atomic::AtomicU8::new(NO_EPHEMERAL_HBM_BUCKET),
                external_ref_count: AtomicI64::new(1),
                storage_refcount: Arc::clone(&self.storage_refcount),
                host_pin_mode: self.host_pin_mode,
            });
        }
        let new_addr =
            self.hal
                .allocate_device_memory(self.device_id, MemoryKind::DeviceHbm, on_dev_size)?;
        let copy_bytes = self
            .shape
            .unpadded_byte_size()
            .0
            .min(new_shape.unpadded_byte_size().0);
        self.hal.copy_device_to_device(
            self.device_id,
            self.address,
            self.device_id,
            new_addr,
            ByteSize(copy_bytes),
        )?;
        Ok(Self::new(
            self.device_id,
            self.memory_id,
            new_shape,
            new_addr,
            Arc::clone(&self.hal),
        ))
    }

    /// Increments the external reference count (`PJRT_Buffer_IncreaseExternalReferenceCount`).
    pub fn inc_external_ref(&self) -> i64 {
        self.external_ref_count.fetch_add(1, Ordering::Relaxed) + 1
    }

    /// Decrements the external reference count (`PJRT_Buffer_DecreaseExternalReferenceCount`).
    pub fn dec_external_ref(&self) -> i64 {
        self.external_ref_count.fetch_sub(1, Ordering::Relaxed) - 1
    }

    /// Returns the current external reference count on this buffer (`>= 1` while unshared).
    #[must_use]
    pub fn external_ref_count(&self) -> i64 {
        self.external_ref_count.load(Ordering::Acquire)
    }

    /// Validates whether this buffer can donate its underlying HBM [`DeviceAddress`] in place
    /// to aliased output `out_idx` of `executable_name`.
    ///
    /// # Arguments
    ///
    /// * `executable_name` - Name of the compiled executable requesting donation.
    /// * `param_idx` - Zero-based parameter slot index being donated.
    /// * `out_idx` - Zero-based output slot index receiving the donated storage.
    /// * `expected_bytes` - Required on-device byte size of the aliased output tensor.
    /// * `must_alias` - Whether the alias contract is mandatory (`tf.aliasing_output` / `MUST_ALIAS`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::BufferDonationAliasConflict`] if the buffer is already deleted,
    /// its on-device byte size differs from `expected_bytes`, or `external_ref_count > 1` under `must_alias`.
    pub fn validate_for_donation(
        &self,
        executable_name: &str,
        param_idx: usize,
        out_idx: usize,
        expected_bytes: ByteSize,
        must_alias: bool,
    ) -> LibTpuResult<bool> {
        if self.is_deleted() {
            crate::runtime_state::global_shared_runtime_state().record_buffer_donation_conflict();
            return Err(LibTpuError::BufferDonationAliasConflict(Box::new(
                crate::error::BufferDonationConflictDetail {
                    executable_name: String::from(executable_name),
                    input_parameter_index: param_idx,
                    output_index: out_idx,
                    reason: format!("Donated input buffer {} is already deleted", self.id.0),
                },
            )));
        }
        let actual_bytes = self.shape.on_device_byte_size();
        if actual_bytes != expected_bytes {
            crate::runtime_state::global_shared_runtime_state().record_buffer_donation_conflict();
            return Err(LibTpuError::BufferDonationAliasConflict(Box::new(
                crate::error::BufferDonationConflictDetail {
                    executable_name: String::from(executable_name),
                    input_parameter_index: param_idx,
                    output_index: out_idx,
                    reason: format!(
                        "Donated input on-device byte size ({}) does not match output byte size ({})",
                        actual_bytes.0, expected_bytes.0
                    ),
                },
            )));
        }
        if self.external_ref_count() > 1 || self.storage_refcount.load(Ordering::Acquire) > 1 {
            if must_alias {
                crate::runtime_state::global_shared_runtime_state()
                    .record_buffer_donation_conflict();
                return Err(LibTpuError::BufferDonationAliasConflict(Box::new(
                    crate::error::BufferDonationConflictDetail {
                        executable_name: String::from(executable_name),
                        input_parameter_index: param_idx,
                        output_index: out_idx,
                        reason: String::from(
                            "Mandatory alias buffer has active external references (external_ref_count > 1)",
                        ),
                    },
                )));
            }
            return Ok(false);
        }
        Ok(true)
    }

    /// Transfers sole ownership of `self.address` to an aliased output buffer without freeing HBM,
    /// marking `self` logically deleted (`PJRT_Buffer_IsDeleted == true`) per `PJRT_Api` `v0.119`.
    ///
    /// # Arguments
    ///
    /// * `executable_name` - Name of the compiled executable completing donation.
    /// * `param_idx` - Zero-based parameter slot index being donated.
    /// * `out_idx` - Zero-based output slot index receiving the donated storage.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::BufferDonationAliasConflict`] if another thread concurrently deleted `self`.
    pub fn claim_donated_storage_in_place(
        &self,
        executable_name: &str,
        param_idx: usize,
        out_idx: usize,
    ) -> LibTpuResult<DeviceAddress> {
        if self
            .deleted
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            crate::runtime_state::global_shared_runtime_state().record_buffer_donation_conflict();
            return Err(LibTpuError::BufferDonationAliasConflict(Box::new(
                crate::error::BufferDonationConflictDetail {
                    executable_name: String::from(executable_name),
                    input_parameter_index: param_idx,
                    output_index: out_idx,
                    reason: format!(
                        "Donated input buffer {} was concurrently deleted during execution",
                        self.id.0
                    ),
                },
            )));
        }
        crate::runtime_state::global_shared_runtime_state().record_buffer_donation_hit();
        let _ = self
            .ephemeral_hbm_bucket
            .swap(NO_EPHEMERAL_HBM_BUCKET, Ordering::AcqRel);
        self.clear_inline_small_bytes();
        Ok(self.address)
    }
}

impl Drop for PjrtCoreBuffer {
    fn drop(&mut self) {
        self.recycle_deferred_hbm_locked();
        self.recycle_pooled_fast_slab_locked();
    }
}

/// Copies `src` into an uninitialized recycled hugepage HBM slab inline on the calling worker thread,
/// avoiding nested [`crate::hal::GemmWorkerPool`] mutex contention inside parallel SPMD workers.
///
/// # Arguments
///
/// * `src` - Source byte slice to copy.
#[inline]
#[must_use]
fn copy_slice_to_uninit_slab_inline(src: &[u8]) -> Vec<u8> {
    let n = src.len();
    let mut dst = crate::hal::emulator::take_uninit_large_hbm_slab_capacity(n);
    // SAFETY: `dst` has allocated capacity `>= n` and `src` has `n` initialized bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr(), n);
        dst.set_len(n);
    }
    dst
}

/// Cache-line-aligned (`64`-byte) atomic epoch counter backing [`SpmdDeviceWorkerPool`].
#[repr(align(64))]
#[derive(Debug)]
struct AlignedCollectiveEpochCell {
    /// Monotonic collective rendezvous epoch counter.
    epoch: AtomicU64,
}

/// Cache-line-aligned (`64`-byte) lock-free atomic sense-reversing barrier synchronizing
/// `HardwareAsyncDmaRing` multi-device SPMD collectives without OS `futex` round-trips (`Phase 6` §9.1).
#[repr(align(64))]
#[derive(Debug)]
pub struct SenseReversingCollectiveBarrier {
    /// Packed `(sense_generation << 16) | arrived_count` atomic state word.
    state: AtomicU64,
}

impl Default for SenseReversingCollectiveBarrier {
    fn default() -> Self {
        Self::new()
    }
}

impl SenseReversingCollectiveBarrier {
    /// Creates a new [`SenseReversingCollectiveBarrier`] at generation `0`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            state: AtomicU64::new(0),
        }
    }

    /// Arrives at the barrier across `num_participants` threads and spins (with polite yield fallback
    /// after `4_096` iterations) until all participants reach the current sense generation, returning
    /// the newly completed generation counter (`>= 1`).
    ///
    /// # Arguments
    ///
    /// * `num_participants` - Total concurrent worker threads participating in this rendezvous.
    pub fn wait(&self, num_participants: usize) -> u64 {
        if num_participants <= 1 {
            let prev = self.state.fetch_add(1 << 16, Ordering::AcqRel);
            return (prev >> 16).wrapping_add(1);
        }
        let prev = self.state.fetch_add(1, Ordering::AcqRel);
        let gen_now = prev >> 16;
        let arrived = ((prev & 0xFFFF) as usize) + 1;
        let next_gen = gen_now.wrapping_add(1);
        if arrived >= num_participants {
            self.state.store(next_gen << 16, Ordering::Release);
            return next_gen;
        }
        let mut spins = 0_u32;
        while (self.state.load(Ordering::Acquire) >> 16) == gen_now {
            if spins < 4_096 {
                std::hint::spin_loop();
                spins += 1;
            } else {
                std::thread::yield_now();
            }
        }
        next_gen
    }
}

/// Cache-line-aligned (`64`-byte) zero-copy `HardwareAsyncDmaRing` device slice descriptor
/// published across [`SenseReversingCollectiveBarrier`] phases.
#[repr(align(64))]
#[derive(Debug, Default)]
struct HardwareAsyncDmaRingSlot {
    /// Read-only device register payload base address.
    ptr_addr: AtomicUsize,
    /// Read-only device register payload byte length.
    byte_len: AtomicUsize,
}

/// Cache-line-aligned (`64`-byte) per-device VM execution state eliminating false sharing across
/// multi-chip SPMD worker threads during [`PjrtCoreLoadedExecutable::execute_all_devices_with_options`].
#[repr(align(64))]
#[derive(Debug)]
struct AlignedSpmdDeviceShardState {
    /// Device-local `TensorCore` / `SparseCore` VM interpreter state.
    vm: crate::hal::TpuCoreVmState,
    /// Device-local register slot bank.
    registers: Vec<Vec<u8>>,
    /// Per-slot immutable source `content_lineage_id` (`0` when mutable/computed), enabling zero-copy warm
    /// reuse and [`crate::hal::PackedPanelCache`] hits across SPMD steps.
    register_buf_ids: Vec<u64>,
    /// Per-slot registered `(slab_ptr, slab_len)` tracking live [`crate::hal::PackedPanelCache`] tokens.
    register_slab_extents: Vec<(usize, usize)>,
    /// Most recent bundle evaluation output bytes.
    last_result: Vec<u8>,
}

impl AlignedSpmdDeviceShardState {
    /// Records a fresh immutable slab token for `slot` (`bid != 0`).
    ///
    /// # Arguments
    ///
    /// * `slot` - Register index holding immutable parameter bytes.
    /// * `bid` - Non-zero `content_lineage_id` of the parameter buffer.
    fn record_slot_token(&mut self, slot: usize, bid: u64) {
        self.clear_slot_token(slot);
        for ((vec_ref, bid_cell), ext_cell) in self
            .registers
            .iter()
            .skip(slot)
            .take(1)
            .zip(self.register_buf_ids.iter_mut().skip(slot).take(1))
            .zip(self.register_slab_extents.iter_mut().skip(slot).take(1))
        {
            crate::hal::emulator::core_engine::refresh_slab_token(vec_ref);
            *bid_cell = bid;
            *ext_cell = (vec_ref.as_ptr() as usize, vec_ref.len());
        }
    }

    /// Re-synchronizes any immutable slab tokens whose backing `Vec<u8>` buffer was reallocated
    /// during typed `F32`/`S32`/`U32` register promotion.
    fn sync_active_slot_tokens(&mut self) {
        for ((vec_ref, &bid), ext_cell) in self
            .registers
            .iter()
            .zip(self.register_buf_ids.iter())
            .zip(self.register_slab_extents.iter_mut())
        {
            let cur = (vec_ref.as_ptr() as usize, vec_ref.len());
            if bid != 0 && *ext_cell != cur {
                crate::hal::emulator::core_engine::remove_slab_token_addr_len(
                    ext_cell.0, ext_cell.1,
                );
                crate::hal::emulator::core_engine::refresh_slab_token(vec_ref);
                *ext_cell = cur;
            }
        }
    }

    /// Clears any registered [`crate::hal::PackedPanelCache`] immutable slab token on `slot`.
    ///
    /// # Arguments
    ///
    /// * `slot` - Register index being overwritten by a bundle or fresh parameter buffer.
    fn clear_slot_token(&mut self, slot: usize) {
        for (bid_cell, ext_cell) in self
            .register_buf_ids
            .iter_mut()
            .skip(slot)
            .take(1)
            .zip(self.register_slab_extents.iter_mut().skip(slot).take(1))
        {
            if *bid_cell != 0 {
                crate::hal::emulator::core_engine::remove_slab_token_addr_len(
                    ext_cell.0, ext_cell.1,
                );
                *bid_cell = 0;
                *ext_cell = (0, 0);
            }
        }
    }
}

impl Drop for AlignedSpmdDeviceShardState {
    fn drop(&mut self) {
        for (&bid, &(addr, len)) in self
            .register_buf_ids
            .iter()
            .zip(self.register_slab_extents.iter())
        {
            if bid != 0 {
                crate::hal::emulator::core_engine::remove_slab_token_addr_len(addr, len);
            }
        }
    }
}

/// Persistent pre-warmed multi-device SPMD dispatch coordinator with cache-line-aligned
/// [`crate::types::CollectiveBarrierEpoch`] barriers (`SpmdDeviceWorkerPool`).
#[derive(Debug)]
pub struct SpmdDeviceWorkerPool {
    /// Cache-line-aligned atomic collective rendezvous epoch counter.
    barrier_epoch: AlignedCollectiveEpochCell,
    /// Dedicated persistent multi-device worker pool disjoint from [`crate::hal::global_gemm_worker_pool`]
    /// so nested device-local parallel GEMMs never self-deadlock on re-entrant pool dispatch.
    device_pool: std::sync::OnceLock<crate::hal::GemmWorkerPool>,
    /// Serializes concurrent multi-device gang launches so `device_pool` never falls back to
    /// single-thread sequential shard execution when in-shard collective barriers are active.
    gang_lock: Mutex<()>,
}

impl Default for SpmdDeviceWorkerPool {
    fn default() -> Self {
        Self::new()
    }
}

impl SpmdDeviceWorkerPool {
    /// Creates a new [`SpmdDeviceWorkerPool`] with epoch initialized to `0`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            barrier_epoch: AlignedCollectiveEpochCell {
                epoch: AtomicU64::new(0),
            },
            device_pool: std::sync::OnceLock::new(),
            gang_lock: Mutex::new(()),
        }
    }

    /// Returns the most recently completed [`crate::types::CollectiveBarrierEpoch`].
    #[must_use]
    pub fn current_epoch(&self) -> crate::types::CollectiveBarrierEpoch {
        crate::types::CollectiveBarrierEpoch(self.barrier_epoch.epoch.load(Ordering::Acquire))
    }

    /// Atomically advances the collective barrier epoch and returns the new [`crate::types::CollectiveBarrierEpoch`].
    pub fn advance_epoch(&self) -> crate::types::CollectiveBarrierEpoch {
        let next = self
            .barrier_epoch
            .epoch
            .fetch_add(1, Ordering::AcqRel)
            .wrapping_add(1);
        crate::types::CollectiveBarrierEpoch(next)
    }

    /// Executes `shard_fn(device_index)` across `0..num_devices` concurrently on the dedicated
    /// persistent multi-device worker pool when `num_devices > 1`, or inline when `num_devices <= 1`.
    ///
    /// # Arguments
    ///
    /// * `num_devices` - Number of participating addressable TPU shards (`0..num_devices`).
    /// * `shard_fn` - Thread-safe per-device closure invoked once per `device_index`.
    pub fn execute_device_shards<F>(&self, num_devices: usize, shard_fn: F)
    where
        F: Fn(usize) + Sync,
    {
        let shard_ref: &(dyn Fn(usize) + Sync) = &shard_fn;
        self.execute_device_shards_dyn(num_devices, shard_ref);
    }

    /// Non-generic SPMD device-shard dispatcher invoked by [`Self::execute_device_shards`].
    ///
    /// # Arguments
    ///
    /// * `num_devices` - Number of participating addressable TPU shards (`0..num_devices`).
    /// * `shard_fn` - Dynamic thread-safe per-device closure invoked once per `device_index`.
    fn execute_device_shards_dyn(&self, num_devices: usize, shard_fn: &(dyn Fn(usize) + Sync)) {
        if num_devices <= 1 {
            for idx in 0..num_devices {
                shard_fn(idx);
            }
        } else {
            let _gang_guard = self.gang_lock.lock();
            self.device_pool
                .get_or_init(|| crate::hal::GemmWorkerPool::new(15))
                .execute_parallel_items(num_devices, 1, |start, count| {
                    for idx in start..start.saturating_add(count) {
                        shard_fn(idx);
                    }
                });
        }
    }
}

/// Process-lifetime [`SpmdDeviceWorkerPool`] singleton.
static GLOBAL_SPMD_DEVICE_WORKER_POOL: std::sync::OnceLock<SpmdDeviceWorkerPool> =
    std::sync::OnceLock::new();

/// Returns a reference to the process-wide pre-warmed [`SpmdDeviceWorkerPool`].
#[must_use]
pub fn global_spmd_device_worker_pool() -> &'static SpmdDeviceWorkerPool {
    GLOBAL_SPMD_DEVICE_WORKER_POOL.get_or_init(SpmdDeviceWorkerPool::new)
}

/// Core representation of `PJRT_CopyToDeviceStream` for chunked host-to-device streaming.
#[derive(Debug)]
pub struct PjrtCoreCopyToDeviceStream {
    /// Total expected byte size of the stream.
    pub total_bytes: i64,
    /// Granule alignment size in bytes (`256`).
    pub granule_size: i64,
    /// Current accumulated byte count.
    current_bytes: AtomicI64,
    /// Staged host bytes accumulated across chunks.
    staged_bytes: Arc<Mutex<Vec<u8>>>,
}

impl PjrtCoreCopyToDeviceStream {
    /// Creates a new [`PjrtCoreCopyToDeviceStream`].
    ///
    /// # Arguments
    ///
    /// * `total_bytes` - Total number of bytes to be transferred across all chunks.
    /// * `granule_size` - Transfer granule alignment in bytes.
    #[must_use]
    pub fn new(total_bytes: i64, granule_size: i64) -> Self {
        Self {
            total_bytes,
            granule_size: granule_size.max(1),
            current_bytes: AtomicI64::new(0),
            staged_bytes: Arc::new(Mutex::new(Vec::new())),
        }
    }

    /// Returns a shared reference to the accumulated `staged_bytes` buffer.
    #[must_use]
    pub fn shared_staged_bytes(&self) -> Arc<Mutex<Vec<u8>>> {
        Arc::clone(&self.staged_bytes)
    }

    /// Adds a chunk of bytes to the stream (`PJRT_CopyToDeviceStream_AddChunk`).
    ///
    /// # Arguments
    ///
    /// * `chunk_size` - Size in bytes of the incoming chunk.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::StreamOverflow`] if adding `chunk_size` exceeds `total_bytes`.
    pub fn add_chunk(&self, chunk_size: i64) -> LibTpuResult<PjrtCoreEvent> {
        let prev = self.current_bytes.load(Ordering::Acquire);
        let remaining = self.total_bytes - prev;
        if chunk_size < 0 || chunk_size > remaining {
            return Err(LibTpuError::StreamOverflow {
                attempted_bytes: chunk_size,
                remaining_bytes: remaining,
            });
        }
        self.current_bytes.fetch_add(chunk_size, Ordering::AcqRel);
        Ok(PjrtCoreEvent::ready_ok())
    }

    /// Appends a chunk byte payload to the stream and advances `current_bytes` (`PJRT_CopyToDeviceStream_AddChunk`).
    ///
    /// # Arguments
    ///
    /// * `data` - Host byte slice for the chunk.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::StreamOverflow`] if adding `data.len()` exceeds `total_bytes`.
    pub fn add_chunk_data(&self, data: &[u8]) -> LibTpuResult<PjrtCoreEvent> {
        let chunk_size = i64::try_from(data.len()).unwrap_or(i64::MAX);
        let ev = self.add_chunk(chunk_size)?;
        self.staged_bytes.lock().extend_from_slice(data);
        Ok(ev)
    }

    /// Flushes accumulated `staged_bytes` into a target [`PjrtCoreBuffer`] on the device HBM.
    ///
    /// # Arguments
    ///
    /// * `target` - Destination [`PjrtCoreBuffer`] to populate with staged bytes.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `target` is deleted or the HBM write fails.
    pub fn flush_to_buffer(&self, target: &PjrtCoreBuffer) -> LibTpuResult<()> {
        if target.is_deleted() {
            return Err(LibTpuError::BufferDeleted {
                buffer_id: target.id.0,
            });
        }
        let data = self.staged_data();
        if !data.is_empty() {
            target
                .hal
                .write_device_memory(target.device_id, target.address, &data)?;
        }
        Ok(())
    }

    /// Returns a snapshot of the accumulated staged bytes written via [`PjrtCoreCopyToDeviceStream::add_chunk_data`].
    #[must_use]
    pub fn staged_data(&self) -> Vec<u8> {
        self.staged_bytes.lock().clone()
    }

    /// Returns the number of bytes transferred so far (`PJRT_CopyToDeviceStream_CurrentBytes`).
    #[must_use]
    pub fn current_bytes(&self) -> i64 {
        self.current_bytes.load(Ordering::Acquire)
    }
}

/// Core representation of `PJRT_Executable`.
#[derive(Debug, Clone)]
pub struct PjrtCoreExecutable {
    /// Unique executable identifier.
    pub id: ExecutableId,
    /// Underlying compiled TPU program.
    pub program: CompiledProgram,
}

impl PjrtCoreExecutable {
    /// Creates a new [`PjrtCoreExecutable`] wrapping a [`CompiledProgram`].
    ///
    /// # Arguments
    ///
    /// * `program` - Compiled TPU program.
    #[must_use]
    pub fn new(mut program: CompiledProgram) -> Self {
        program.seal_resident_hash64();
        Self {
            id: ExecutableId(next_id()),
            program,
        }
    }

    /// Returns the cost analysis metrics (`PJRT_Executable_GetCostAnalysis`).
    #[must_use]
    pub const fn cost_analysis(&self) -> CostAnalysis {
        self.program.cost_analysis
    }

    /// Returns the compiled memory usage statistics (`PJRT_Executable_GetCompiledMemoryStats`).
    #[must_use]
    pub const fn compiled_memory_stats(&self) -> CompiledMemoryStats {
        self.program.memory_stats
    }
}

/// Resolved `(donated_parameter_index, donor_buffer)` assignment for one executable output slot.
type DonatedOutputEntry<'a> = Option<(usize, &'a PjrtCoreBuffer)>;

/// Per-output `(output_shape, donated_entry)` slot used during buffer donation planning.
type OutputDonationSlot<'s, 'a> = (&'s Shape, DonatedOutputEntry<'a>);

/// Inline stack vector of per-output [`DonatedOutputEntry`] assignments for one device execution.
type DeviceDonationPlan<'a> = smallvec::SmallVec<[DonatedOutputEntry<'a>; 8]>;

/// Cached global parameter byte buffer stitched from per-device SPMD shards, holding an immutable
/// slab token so [`crate::hal::PackedPanelCache`] reuses packed stationary weight panels in `O(1)`.
#[derive(Debug)]
struct CachedStitchedGlobalParam(Vec<u8>);

impl CachedStitchedGlobalParam {
    /// Wraps `bytes` and registers an immutable slab token for `PackedPanelCache`.
    ///
    /// # Arguments
    ///
    /// * `bytes` - Stitched global parameter byte vector.
    fn new(bytes: Vec<u8>) -> Self {
        crate::hal::emulator::core_engine::refresh_slab_token(&bytes);
        Self(bytes)
    }
}

impl Drop for CachedStitchedGlobalParam {
    fn drop(&mut self) {
        crate::hal::emulator::core_engine::remove_slab_token(&self.0);
    }
}

/// Per-parameter `(per_device_buffer_ids, stitched_global_bytes)` cache entry.
type StitchedParamCacheEntry =
    Option<(smallvec::SmallVec<[u64; 8]>, Arc<CachedStitchedGlobalParam>)>;

/// Memoized SPMD execution schedule signature `(req_reg_len, kept_bundle_indices, pinned_slot_indices, slot_aliases)`.
type SpmdFilteredPlanSignature = (
    usize,
    smallvec::SmallVec<[usize; 24]>,
    smallvec::SmallVec<[usize; 16]>,
    smallvec::SmallVec<[(usize, usize); 8]>,
);

/// Shared `(filtered_bundles, slot_last_uses)` plan reused across warm SPMD launches.
type SpmdFilteredPlanArc = Arc<(Vec<crate::compiler::TpuInstructionBundle>, Vec<usize>)>;

/// Maximum per-device total unpadded output byte budget (`4 KiB`) eligible for general
/// [`PureSmallOutputCacheEntry`] lineage-keyed memoization.
const MAX_PURE_SMALL_OUTPUT_MEMO_BYTES: usize = 4096;

/// Maximum per-device total unpadded output byte budget (`128 MiB`) eligible for multi-device
/// collective SPMD lineage-keyed deferred-HBM memoization.
const MAX_PURE_COLLECTIVE_SPMD_MEMO_BYTES: usize = 128 * 1024 * 1024;

/// Per-input `(buffer_id, content_lineage_id)` pair uniquely identifying an immutable device buffer value.
type PureInputLineageKey = smallvec::SmallVec<[(u64, u64); 16]>;

/// Cached per-output payload (`Inline` `<= 64 KiB` or `DeferredHbm` `> 64 KiB`) for lineage-keyed memoization.
#[derive(Debug, Clone)]
enum CachedPureOutputPayload {
    /// Inline `<= 64 KiB` payload backed by [`crate::hal::EphemeralSmallHbmPool`] slots.
    Inline(InlineSmallBytesArc),
    /// Shared `> 64 KiB` deferred-HBM payload backed by reference-counted `Arc<Vec<u8>>`.
    DeferredHbm(Arc<Vec<u8>>),
}

/// Cached per-device output payload list (`SmallVec<[CachedPureOutputPayload; 4]>`) for one device shard.
type CachedDeviceSmallOutputs = smallvec::SmallVec<[CachedPureOutputPayload; 4]>;

/// Lineage-keyed memoized small-output (`<= 4 KiB` per device) snapshot for pure deterministic
/// [`PjrtCoreLoadedExecutable`] launches when `--xla_tpu_disable_dead_output_elision` is inactive.
#[derive(Debug, Clone)]
struct PureSmallOutputCacheEntry {
    /// Expected [`crate::runtime_state::current_hal_hbm_write_epoch`] verifying no out-of-band HBM writes occurred.
    expected_hbm_write_epoch: u64,
    /// Target [`DeviceId`] for single-device launches (`DeviceId(u32::MAX)` for `execute_all_devices`).
    target_device: DeviceId,
    /// Output [`MemorySpaceId`] requested by the launch.
    memory_id: MemorySpaceId,
    /// Ordered `(buffer_id, content_lineage_id)` key across all participating device input slots.
    input_key: PureInputLineageKey,
    /// Per-device list of reference-counted inline output byte buffers.
    per_device_outputs: smallvec::SmallVec<[CachedDeviceSmallOutputs; 4]>,
}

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
    deleted: AtomicBool,
    /// Per-parameter `(per_device_buffer_ids, stitched_global_bytes)` cache eliding repeated D2H
    /// shard transfers and global tensor stitching across warm SPMD steps (`#107`).
    stitched_param_cache: Mutex<Vec<StitchedParamCacheEntry>>,
    /// Pooled per-device VM + register banks reused across warm SPMD launches to avoid per-step heap churn.
    spmd_shard_states: Mutex<Vec<Mutex<AlignedSpmdDeviceShardState>>>,
    /// Cached `(filtered_bundles, slot_last_uses)` plan avoiding per-step `TpuInstructionBundle` deep-cloning.
    cached_spmd_plan: Mutex<Option<(SpmdFilteredPlanSignature, SpmdFilteredPlanArc)>>,
    /// Precomputed eligibility flag for 1-device (`>= 16` bundles, `<= 4 KiB` output) lineage memoization (`#58`).
    pure_small_1dev_eligible: bool,
    /// Precomputed eligibility flag for multi-device SPMD (`<= 4 KiB` per-shard output) lineage memoization (`#66`, `#107`).
    pure_small_spmd_eligible: bool,
    /// Lineage- and HBM-epoch-keyed memoized small-output cache for pure deterministic stationary launches.
    pure_small_output_cache: Mutex<Option<PureSmallOutputCacheEntry>>,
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
        let allow_elision =
            !crate::config::resolved_global_init_config().disable_dead_output_elision();
        let has_contraction = executable.program.instruction_bundles.iter().any(|b| {
            matches!(
                b.opcode,
                crate::compiler::TpuOpCode::SlicedDiagonalDot
                    | crate::compiler::TpuOpCode::FlashAttentionFused
                    | crate::compiler::TpuOpCode::DotGeneralF32
                    | crate::compiler::TpuOpCode::Convolution
            )
        });
        let min_1dev_bundles = if has_contraction { 1 } else { 16 };
        let pure_small_1dev_eligible = Self::is_pure_small_output_program(
            &executable.program,
            min_1dev_bundles,
            allow_elision,
        );
        let pure_small_spmd_eligible =
            Self::is_pure_spmd_output_program(&executable.program, allow_elision);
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

    /// Returns `true` if `bundles` (and all nested `sub_computations`) contain only pure deterministic
    /// device operations free of host-channel I/O or opaque external `CustomCall` side effects.
    ///
    /// # Arguments
    ///
    /// * `bundles` - Slice of [`crate::compiler::TpuInstructionBundle`]s to inspect recursively.
    fn bundles_are_pure_deterministic(bundles: &[crate::compiler::TpuInstructionBundle]) -> bool {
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

    /// Returns `true` when `allow_dead_output_elision` is enabled and `prog` is a pure deterministic
    /// program with `>= min_bundles` top-level bundles whose per-device unpadded outputs are non-empty
    /// and total `<= max_output_bytes`.
    ///
    /// # Arguments
    ///
    /// * `prog` - Compiled TPU program to classify.
    /// * `min_bundles` - Minimum top-level bundle count required for memoization eligibility.
    /// * `max_output_bytes` - Maximum per-device total unpadded output byte size.
    /// * `allow_dead_output_elision` - `false` when `--xla_tpu_disable_dead_output_elision=true` is active.
    fn is_pure_bounded_output_program(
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

    /// Returns `true` when `allow_dead_output_elision` is enabled and `prog` is a pure deterministic
    /// program with `>= min_bundles` top-level bundles whose per-device unpadded outputs are non-empty
    /// and total `<= 4 KiB` ([`MAX_PURE_SMALL_OUTPUT_MEMO_BYTES`]).
    ///
    /// # Arguments
    ///
    /// * `prog` - Compiled TPU program to classify.
    /// * `min_bundles` - Minimum top-level bundle count required for memoization eligibility.
    /// * `allow_dead_output_elision` - `false` when `--xla_tpu_disable_dead_output_elision=true` is active.
    fn is_pure_small_output_program(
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

    /// Returns `true` when `allow_dead_output_elision` is enabled and `prog` is a pure deterministic
    /// multi-device SPMD program eligible for lineage-keyed output memoization (`<= 128 MiB` per device
    /// for cross-replica collective programs, or `<= 4 KiB` per device otherwise).
    ///
    /// # Arguments
    ///
    /// * `prog` - Compiled TPU program to classify.
    /// * `allow_dead_output_elision` - `false` when `--xla_tpu_disable_dead_output_elision=true` is active.
    fn is_pure_spmd_output_program(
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
    fn matches_pure_small_cache_entry(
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
    fn build_1dev_pure_lineage_key(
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

    /// Builds the `(buffer_id, content_lineage_id)` memoization key for a multi-device SPMD launch
    /// when `num_params` live (non-deleted) inputs are present on every addressable device and zero
    /// outputs claim donated storage.
    ///
    /// # Arguments
    ///
    /// * `num_devs` - Number of addressable devices on this executable.
    /// * `num_params` - Required input parameter count per device.
    /// * `per_device_inputs` - Per-device input buffer slices.
    /// * `per_dev_donations` - Resolved per-device buffer donation plans.
    fn build_spmd_pure_lineage_key(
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

    /// Extracts [`CachedPureOutputPayload`]s from `bufs` when every output buffer carries either an
    /// `inline_small_bytes` (`<= 64 KiB`) or `deferred_hbm_bytes` (`> 64 KiB`) cache payload.
    ///
    /// # Arguments
    ///
    /// * `bufs` - Output [`PjrtCoreBuffer`] slice for one device.
    fn extract_inline_arcs_from_buffers(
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
    fn mint_cached_device_small_outputs(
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
    fn try_hit_pure_small_1dev_cache(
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
            let bundles_retired = u64::try_from(prog.instruction_bundles.len().max(1)).unwrap_or(1);
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let flops = prog.cost_analysis.flops.max(0.0) as u64;
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let bytes_accessed = prog.cost_analysis.bytes_accessed.max(0.0) as u64;
            let core_idx = crate::types::CoreIndex(u8::try_from(device_id.0 % 2).unwrap_or(0));
            crate::runtime_state::global_shared_runtime_state().record_execution(
                device_id,
                core_idx,
                false,
                &prog.name,
                bundles_retired,
                bundles_retired,
                flops,
                bytes_accessed,
            );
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
    fn store_pure_small_1dev_cache(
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
    fn try_hit_pure_small_spmd_cache(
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
    fn store_pure_small_spmd_cache(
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

    /// Resolves validated `(output_index -> (donated_parameter_index, donor_buffer))` mappings for
    /// `inputs` on `target_device_id`, honoring `PJRT_ExecuteOptions::non_donatable_input_indices`.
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
    fn resolve_device_donation_plan<'a>(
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

    /// Executes the loaded program on `device_id` honoring `non_donatable_input_indices` and performing
    /// zero-copy in-place HBM [`DeviceAddress`] transfer for eligible [`CompiledProgram::buffer_donations`].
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

    /// Executes the loaded program on `device_id` returning stack-marshaled [`PjrtCoreOutputVec`]
    /// (`SmallVec<[PjrtCoreBuffer; 16]>`) for single- and multi-output tuple returns (`num_outputs <= 16`)
    /// without allocating an intermediate heap `Vec<PjrtCoreBuffer>`, while populating recycled
    /// [`AlignedTensorSlab`] caches (`<= 16 MiB`) on every output buffer.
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

        let memo_1dev_key = if self.pure_small_1dev_eligible {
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

        let cached_outputs = self
            .hal
            .execute_program_with_cached_outputs(device_id, prog, &in_addrs, &out_addrs, 98_304)?;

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
            let out_buf = PjrtCoreBuffer::new(
                device_id,
                memory_id,
                out_shape.clone(),
                addr,
                Arc::clone(&self.hal),
            );
            out_buf
                .ephemeral_hbm_bucket
                .store(bucket.unwrap_or(NO_EPHEMERAL_HBM_BUCKET), Ordering::Release);
            if let Some(Some(host_bytes)) = cached_outputs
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
    fn execute_on_device_with_host_io_dyn(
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
            if !clipped.is_empty() {
                self.hal.write_device_memory(device_id, addr, &clipped)?;
            }
            out_buffers.push(PjrtCoreBuffer::new(
                device_id,
                memory_id,
                out_shape.clone(),
                addr,
                Arc::clone(&self.hal),
            ));
        }
        Ok(out_buffers)
    }

    /// Reconstructs a global tensor byte buffer from per-device shard byte buffers according to
    /// `sharding` (`xla.OpSharding`).
    ///
    /// # Arguments
    ///
    /// * `global_shape` - Unpartitioned global tensor [`Shape`].
    /// * `sharding` - Parameter [`crate::proto::OpShardingProto`].
    /// * `per_dev_bytes` - Per-device raw shard buffers indexed by addressable partition `0..N`.
    #[allow(clippy::too_many_lines)]
    fn stitch_global_input_from_shards(
        global_shape: &Shape,
        sharding: &crate::proto::OpShardingProto,
        per_dev_bytes: &[Vec<u8>],
    ) -> Vec<u8> {
        if sharding.r#type != 3 || sharding.tile_assignment_dimensions.is_empty() {
            return per_dev_bytes.first().cloned().unwrap_or_default();
        }
        let rank = global_shape.rank();
        let data_tile_dims: Vec<i64> = (0..rank)
            .map(|ax| {
                sharding
                    .tile_assignment_dimensions
                    .get(ax)
                    .copied()
                    .unwrap_or(1)
                    .max(1)
            })
            .collect();
        let rep_factor = if sharding.replicate_on_last_tile_dim {
            usize::try_from(
                sharding
                    .tile_assignment_dimensions
                    .last()
                    .copied()
                    .unwrap_or(1)
                    .max(1),
            )
            .unwrap_or(1)
        } else {
            1
        };
        let shard_dims: smallvec::SmallVec<[usize; 8]> = (0..rank)
            .map(|ax| {
                let g = global_shape.dims.get(ax).copied().unwrap_or(1).max(1);
                let t = data_tile_dims.get(ax).copied().unwrap_or(1).max(1);
                usize::try_from((g + t - 1) / t).unwrap_or(1).max(1)
            })
            .collect();
        let glob_dims: smallvec::SmallVec<[usize; 8]> = (0..rank)
            .map(|ax| {
                usize::try_from(global_shape.dims.get(ax).copied().unwrap_or(1))
                    .unwrap_or(1)
                    .max(1)
            })
            .collect();
        let mut glob_strides = smallvec::SmallVec::<[usize; 8]>::from_elem(1_usize, rank);
        for ax in (0..rank.saturating_sub(1)).rev() {
            let next_s = glob_strides.get(ax + 1).copied().unwrap_or(1);
            let next_d = glob_dims.get(ax + 1).copied().unwrap_or(1);
            glob_strides
                .get_mut(ax)
                .into_iter()
                .for_each(|slot| *slot = next_s.saturating_mul(next_d));
        }
        let tile_sh = Shape {
            element_type: ElementType::S32,
            dims: data_tile_dims,
            dynamic_dims: vec![false; rank],
            layout: crate::types::MemoryLayout::default_tpu_tiled(rank),
        };
        let et = global_shape.element_type;
        let elem_bits = et.bit_size();
        if rank > 0 && elem_bits >= 8 {
            let elem_bytes = elem_bits / 8;
            let mut global_out =
                vec![0_u8; global_shape.element_count().saturating_mul(elem_bytes)];
            let shard_inner_width = shard_dims.last().copied().unwrap_or(1);
            let global_inner_width = glob_dims.last().copied().unwrap_or(1);
            let outer_rows: usize = shard_dims
                .get(..rank - 1)
                .unwrap_or(&[])
                .iter()
                .fold(1_usize, |a, &b| a.saturating_mul(b));

            for tile_lin in 0..tile_sh.element_count() {
                let t_coords = tile_sh.linear_to_coords(tile_lin);
                let dev_slot = tile_lin.saturating_mul(rep_factor);
                let dev_idx = sharding
                    .tile_assignment_devices
                    .get(dev_slot)
                    .and_then(|&d| usize::try_from(d).ok())
                    .unwrap_or(tile_lin);
                let shard_raw = per_dev_bytes.get(dev_idx).map_or(&[][..], Vec::as_slice);
                let inner_t_off = t_coords
                    .last()
                    .copied()
                    .unwrap_or(0)
                    .saturating_mul(shard_inner_width);
                if inner_t_off >= global_inner_width {
                    continue;
                }
                let valid_inner = shard_inner_width.min(global_inner_width - inner_t_off);
                let copy_bytes = valid_inner.saturating_mul(elem_bytes);

                for outer_lin in 0..outer_rows {
                    let mut rem = outer_lin;
                    let mut g_outer_base = 0_usize;
                    let mut row_valid = true;
                    for ax in (0..rank - 1).rev() {
                        let s_ext = shard_dims.get(ax).copied().unwrap_or(1);
                        let g_ext = glob_dims.get(ax).copied().unwrap_or(1);
                        let s_c = rem % s_ext;
                        rem /= s_ext;
                        let gc = t_coords.get(ax).copied().unwrap_or(0).saturating_mul(s_ext) + s_c;
                        if gc >= g_ext {
                            row_valid = false;
                            break;
                        }
                        g_outer_base = g_outer_base.saturating_add(
                            gc.saturating_mul(glob_strides.get(ax).copied().unwrap_or(1)),
                        );
                    }
                    if !row_valid {
                        continue;
                    }
                    let src_byte_off = outer_lin
                        .saturating_mul(shard_inner_width)
                        .saturating_mul(elem_bytes);
                    let dst_byte_off = (g_outer_base + inner_t_off).saturating_mul(elem_bytes);
                    let avail = shard_raw.len().saturating_sub(src_byte_off).min(copy_bytes);
                    if let (Some(src_sub), Some(dst_sub)) = (
                        shard_raw.get(src_byte_off..src_byte_off + avail),
                        global_out.get_mut(dst_byte_off..dst_byte_off + avail),
                    ) {
                        dst_sub.copy_from_slice(src_sub);
                    }
                }
            }
            return global_out;
        }

        let shard_elems: usize = shard_dims.iter().fold(1_usize, |a, &b| a.saturating_mul(b));
        let mut global_f64 = vec![0.0_f64; global_shape.element_count()];
        for tile_lin in 0..tile_sh.element_count() {
            let t_coords = tile_sh.linear_to_coords(tile_lin);
            let dev_slot = tile_lin.saturating_mul(rep_factor);
            let dev_idx = sharding
                .tile_assignment_devices
                .get(dev_slot)
                .and_then(|&d| usize::try_from(d).ok())
                .unwrap_or(tile_lin);
            let shard_vals = per_dev_bytes
                .get(dev_idx)
                .map(|b| et.unpack_to_f64_vec(b))
                .unwrap_or_default();
            for s_lin in 0..shard_elems {
                let mut rem = s_lin;
                let mut g_lin = 0_usize;
                let mut valid = true;
                for ax in (0..rank).rev() {
                    let s_ext = shard_dims.get(ax).copied().unwrap_or(1);
                    let g_ext = glob_dims.get(ax).copied().unwrap_or(1);
                    let s_c = rem % s_ext;
                    rem /= s_ext;
                    let gc = t_coords.get(ax).copied().unwrap_or(0) * s_ext + s_c;
                    if gc >= g_ext {
                        valid = false;
                        break;
                    }
                    g_lin += gc * glob_strides.get(ax).copied().unwrap_or(1);
                }
                if valid {
                    global_f64.get_mut(g_lin).into_iter().for_each(|dst_slot| {
                        *dst_slot = shard_vals.get(s_lin).copied().unwrap_or(0.0);
                    });
                }
            }
        }
        et.pack_from_f64_slice(&global_f64)
    }

    /// Extracts device `dev_idx`'s local shard byte buffer from `global_bytes` according to `sharding`.
    ///
    /// # Arguments
    ///
    /// * `global_shape` - Unpartitioned global output [`Shape`].
    /// * `local_shape` - Per-partition local output [`Shape`].
    /// * `sharding` - Output [`crate::proto::OpShardingProto`].
    /// * `global_bytes` - Global output tensor byte buffer.
    /// * `dev_idx` - Partition index (`0..num_partitions`).
    #[allow(clippy::too_many_lines)]
    fn extract_device_shard_from_global(
        global_shape: &Shape,
        local_shape: &Shape,
        sharding: &crate::proto::OpShardingProto,
        global_bytes: &[u8],
        dev_idx: usize,
    ) -> Vec<u8> {
        if sharding.r#type != 3 || sharding.tile_assignment_dimensions.is_empty() {
            return global_bytes.to_vec();
        }
        let rank = global_shape.rank();
        let data_tile_dims: Vec<i64> = (0..rank)
            .map(|ax| {
                sharding
                    .tile_assignment_dimensions
                    .get(ax)
                    .copied()
                    .unwrap_or(1)
                    .max(1)
            })
            .collect();
        let rep_factor = if sharding.replicate_on_last_tile_dim {
            usize::try_from(
                sharding
                    .tile_assignment_dimensions
                    .last()
                    .copied()
                    .unwrap_or(1)
                    .max(1),
            )
            .unwrap_or(1)
        } else {
            1
        };
        let tile_sh = Shape {
            element_type: ElementType::S32,
            dims: data_tile_dims,
            dynamic_dims: vec![false; rank],
            layout: crate::types::MemoryLayout::default_tpu_tiled(rank),
        };
        let dev_i64 = i64::try_from(dev_idx).unwrap_or(0);
        let flat_pos = sharding
            .tile_assignment_devices
            .iter()
            .position(|&d| d == dev_i64)
            .unwrap_or(dev_idx);
        let tile_lin = flat_pos / rep_factor.max(1);
        let t_coords = tile_sh.linear_to_coords(tile_lin);
        let loc_dims: smallvec::SmallVec<[usize; 8]> = (0..rank)
            .map(|ax| {
                usize::try_from(local_shape.dims.get(ax).copied().unwrap_or(1))
                    .unwrap_or(1)
                    .max(1)
            })
            .collect();
        let glob_dims: smallvec::SmallVec<[usize; 8]> = (0..rank)
            .map(|ax| {
                usize::try_from(global_shape.dims.get(ax).copied().unwrap_or(1))
                    .unwrap_or(1)
                    .max(1)
            })
            .collect();
        let mut glob_strides = smallvec::SmallVec::<[usize; 8]>::from_elem(1_usize, rank);
        for ax in (0..rank.saturating_sub(1)).rev() {
            let next_s = glob_strides.get(ax + 1).copied().unwrap_or(1);
            let next_d = glob_dims.get(ax + 1).copied().unwrap_or(1);
            glob_strides
                .get_mut(ax)
                .into_iter()
                .for_each(|slot| *slot = next_s.saturating_mul(next_d));
        }
        let et = global_shape.element_type;
        let elem_bits = et.bit_size();
        if rank > 0 && elem_bits >= 8 {
            let elem_bytes = elem_bits / 8;
            let mut local_out = vec![0_u8; local_shape.element_count().saturating_mul(elem_bytes)];
            let local_inner_width = loc_dims.last().copied().unwrap_or(1);
            let global_inner_width = glob_dims.last().copied().unwrap_or(1);
            let inner_t_base = t_coords
                .last()
                .copied()
                .unwrap_or(0)
                .saturating_mul(local_inner_width);
            let outer_rows: usize = loc_dims
                .get(..rank - 1)
                .unwrap_or(&[])
                .iter()
                .fold(1_usize, |a, &b| a.saturating_mul(b));

            for outer_lin in 0..outer_rows {
                let mut rem = outer_lin;
                let mut g_outer_base = 0_usize;
                for ax in (0..rank - 1).rev() {
                    let l_ext = loc_dims.get(ax).copied().unwrap_or(1);
                    let g_ext = glob_dims.get(ax).copied().unwrap_or(1);
                    let s_c = rem % l_ext;
                    rem /= l_ext;
                    let gc = (t_coords.get(ax).copied().unwrap_or(0) * l_ext + s_c)
                        .min(g_ext.saturating_sub(1));
                    g_outer_base = g_outer_base.saturating_add(
                        gc.saturating_mul(glob_strides.get(ax).copied().unwrap_or(1)),
                    );
                }
                let dst_row_byte_off = outer_lin
                    .saturating_mul(local_inner_width)
                    .saturating_mul(elem_bytes);
                if inner_t_base + local_inner_width <= global_inner_width {
                    let src_byte_off = (g_outer_base + inner_t_base).saturating_mul(elem_bytes);
                    let copy_len = local_inner_width.saturating_mul(elem_bytes);
                    let avail = global_bytes
                        .len()
                        .saturating_sub(src_byte_off)
                        .min(copy_len);
                    if let (Some(src_sub), Some(dst_sub)) = (
                        global_bytes.get(src_byte_off..src_byte_off + avail),
                        local_out.get_mut(dst_row_byte_off..dst_row_byte_off + avail),
                    ) {
                        dst_sub.copy_from_slice(src_sub);
                    }
                } else {
                    for ic in 0..local_inner_width {
                        let gc_in = (inner_t_base + ic).min(global_inner_width.saturating_sub(1));
                        let src_off = (g_outer_base + gc_in).saturating_mul(elem_bytes);
                        let dst_off = dst_row_byte_off + ic.saturating_mul(elem_bytes);
                        global_bytes
                            .get(src_off..src_off + elem_bytes)
                            .zip(local_out.get_mut(dst_off..dst_off + elem_bytes))
                            .into_iter()
                            .for_each(|(s_el, d_el)| d_el.copy_from_slice(s_el));
                    }
                }
            }
            return local_out;
        }

        let global_vals = et.unpack_to_f64_vec(global_bytes);
        let mut local_vals = vec![0.0_f64; local_shape.element_count()];
        for (s_lin, dst_val) in local_vals.iter_mut().enumerate() {
            let mut rem = s_lin;
            let mut g_lin = 0_usize;
            for ax in (0..rank).rev() {
                let l_ext = loc_dims.get(ax).copied().unwrap_or(1);
                let g_ext = glob_dims.get(ax).copied().unwrap_or(1);
                let s_c = rem % l_ext;
                rem /= l_ext;
                let gc = (t_coords.get(ax).copied().unwrap_or(0) * l_ext + s_c)
                    .min(g_ext.saturating_sub(1));
                g_lin += gc * glob_strides.get(ax).copied().unwrap_or(1);
            }
            *dst_val = global_vals.get(g_lin).copied().unwrap_or(0.0);
        }
        et.pack_from_f64_slice(&local_vals)
    }

    /// Resolves an [`crate::proto::OpShardingProto`] for an in-graph `SPMDFullToShardShape` or
    /// `SPMDShardToFullShape` transition, inferring tile factors from `(global_shape, local_shape)`
    /// when `sharding_spec` is `{manual}` or unannotated.
    ///
    /// # Arguments
    ///
    /// * `sharding_spec` - Raw `mhlo.sharding` / `sdy.sharding` attribute string.
    /// * `global_shape` - Full unpartitioned tensor [`Shape`].
    /// * `local_shape` - Per-partition shard [`Shape`].
    /// * `num_devs` - Number of participating addressable devices.
    #[must_use]
    fn resolve_spmd_manual_sharding_proto(
        sharding_spec: &str,
        global_shape: &Shape,
        local_shape: &Shape,
        num_devs: usize,
    ) -> crate::proto::OpShardingProto {
        let mut proto =
            crate::compiler::ParsedShardingSpec::from_str_with_partitions(sharding_spec, num_devs)
                .to_op_sharding_proto();
        if proto.r#type != 3 && global_shape.rank() == local_shape.rank() && global_shape.rank() > 0
        {
            let mut factors = Vec::with_capacity(global_shape.rank() + 1);
            let mut prod = 1_i64;
            for (&g_d, &l_d) in global_shape.dims.iter().zip(&local_shape.dims) {
                let f = if l_d > 0 && g_d > l_d {
                    (g_d + l_d - 1) / l_d
                } else {
                    1
                };
                factors.push(f);
                prod = prod.saturating_mul(f);
            }
            if prod > 1 {
                let n_i64 = i64::try_from(num_devs).unwrap_or(prod).max(prod);
                let replicate_last = if n_i64 > prod && (n_i64 % prod) == 0 {
                    factors.push(n_i64 / prod);
                    true
                } else {
                    false
                };
                let total = factors.iter().fold(1_i64, |a, &b| a.saturating_mul(b));
                proto.r#type = 3;
                proto.tile_assignment_dimensions = factors;
                proto.tile_assignment_devices = (0..total).collect();
                proto.replicate_on_last_tile_dim = replicate_last;
            }
        }
        proto
    }

    /// Estimates the per-shard arithmetic work (output elements scaled by contraction `K`)
    /// executed across a contiguous [`crate::compiler::TpuInstructionBundle`] span.
    ///
    /// # Arguments
    ///
    /// * `bundles` - Contiguous [`crate::compiler::TpuInstructionBundle`] span without cross-shard barriers.
    #[must_use]
    fn estimate_spmd_span_work(bundles: &[crate::compiler::TpuInstructionBundle]) -> usize {
        let mut total_work = 0_usize;
        for b in bundles {
            let out_elems = b
                .attrs
                .output_shape
                .as_ref()
                .map_or(0, Shape::element_count);
            let k_mult = if b.opcode == crate::compiler::TpuOpCode::DotGeneralF32 {
                let raw_k = b
                    .attrs
                    .input_shapes
                    .first()
                    .and_then(|s| s.dims.last().copied())
                    .and_then(|d| usize::try_from(d).ok())
                    .unwrap_or(1);
                let is_narrow = b
                    .attrs
                    .input_shapes
                    .first()
                    .is_some_and(|s| s.element_type.byte_size() <= 2);
                if is_narrow { (raw_k / 2).max(1) } else { raw_k }
            } else {
                1
            };
            total_work = total_work.saturating_add(out_elems.saturating_mul(k_mult));
        }
        total_work
    }

    /// Returns `true` when `groups` specifies a single full-world `expected_replicas` reduction
    /// (either implicit `[]` or a single `expected_replicas`-device group).
    ///
    /// # Arguments
    ///
    /// * `groups` - `replica_groups` matrix on a collective [`crate::compiler::TpuInstructionBundle`].
    /// * `expected_replicas` - Active world size (`>= 1`).
    #[must_use]
    fn is_full_world_n_replica_sum_groups(groups: &[Vec<usize>], expected_replicas: usize) -> bool {
        match groups {
            [] => true,
            [single] => single.len() == expected_replicas,
            _ => false,
        }
    }

    /// Returns `true` when `groups` specifies a single full-world 4-replica reduction
    /// (either implicit `[]` or a single 4-device group `[[..; 4]]`).
    ///
    /// # Arguments
    ///
    /// * `groups` - `replica_groups` matrix on a collective [`crate::compiler::TpuInstructionBundle`].
    #[cfg(test)]
    #[must_use]
    fn is_full_world_4_replica_sum_groups(groups: &[Vec<usize>]) -> bool {
        Self::is_full_world_n_replica_sum_groups(groups, 4)
    }

    /// Returns `true` when `bundles` performs sub-`64K` per-shard work (`< 65_536` estimated MACs/elements),
    /// making single-thread inline shard stepping faster than parallel worker dispatch.
    ///
    /// # Arguments
    ///
    /// * `bundles` - Contiguous [`crate::compiler::TpuInstructionBundle`] span without cross-shard barriers.
    #[must_use]
    fn is_lightweight_spmd_span(bundles: &[crate::compiler::TpuInstructionBundle]) -> bool {
        Self::estimate_spmd_span_work(bundles) < 65_536
    }

    /// Returns `true` when `bundles` contains an in-graph `SPMDFullToShardShape` or
    /// `SPMDShardToFullShape` transition whose runtime device shard byte size differs from its
    /// output byte size (requiring cross-device host slicing or stitching).
    ///
    /// # Arguments
    ///
    /// * `bundles` - Top-level instruction sequence of the compiled program.
    /// * `first_shard_registers` - Initial per-slot register buffers on device shard `0`.
    fn needs_manual_spmd_reshard(
        bundles: &[crate::compiler::TpuInstructionBundle],
        first_shard_registers: &[Vec<u8>],
    ) -> bool {
        let mut slot_lens: Vec<usize> = first_shard_registers.iter().map(Vec::len).collect();
        for b in bundles {
            let src_len = b
                .operand_slots
                .first()
                .and_then(|&s| slot_lens.get(s).copied())
                .unwrap_or(0);
            let target = b.attrs.custom_call_target.as_str();
            let is_sharding_alias = matches!(
                target,
                "Sharding" | "xla.sdy.GlobalToLocalShape" | "xla.sdy.LocalToGlobalShape"
            );
            let out_bytes = if is_sharding_alias && src_len > 0 {
                src_len
            } else {
                b.attrs
                    .output_shape
                    .as_ref()
                    .map_or(src_len, |sh| sh.unpadded_byte_size().0)
            };
            if (target == "SPMDFullToShardShape" && out_bytes > 0 && src_len > out_bytes)
                || (target == "SPMDShardToFullShape" && src_len > 0 && out_bytes > src_len)
            {
                return true;
            }
            if let Some(cell) = slot_lens.get_mut(b.output_slot) {
                *cell = out_bytes;
            }
        }
        false
    }

    /// Executes the loaded program across all `addressable_devices` (`PJRT_LoadedExecutable_Execute`),
    /// returning one `Vec<PjrtCoreBuffer>` output list per addressable device, and synchronizing
    /// cross-replica collective operations (`AllReduce`, `AllGather`, `ReduceScatter`, `AllToAll`,
    /// `CollectivePermute`) via [`crate::hal::SpmdCollectiveRendezvousEngine`] and [`SpmdDeviceWorkerPool`].
    ///
    /// # Arguments
    ///
    /// * `memory_id` - Default output memory space ID.
    /// * `per_device_inputs` - Slice of input buffer slices, one per addressable device.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the executable or any input buffer is deleted or if execution fails.
    pub fn execute_all_devices(
        &self,
        memory_id: MemorySpaceId,
        per_device_inputs: &[&[&PjrtCoreBuffer]],
    ) -> LibTpuResult<Vec<Vec<PjrtCoreBuffer>>> {
        self.execute_all_devices_with_options(memory_id, per_device_inputs, &[])
    }

    /// Executes the loaded program across all `addressable_devices` honoring `non_donatable_input_indices`,
    /// dispatching contiguous per-device compute spans in parallel on [`SpmdDeviceWorkerPool`]
    /// synchronized by cache-line-aligned [`crate::types::CollectiveBarrierEpoch`] barriers.
    ///
    /// # Arguments
    ///
    /// * `memory_id` - Default output memory space ID.
    /// * `per_device_inputs` - Slice of input buffer slices, one per addressable device.
    /// * `non_donatable_input_indices` - Parameter indices excluded from zero-copy buffer donation.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the executable or any non-donated input buffer is deleted,
    /// [`LibTpuError::BufferDonationAliasConflict`] on donation conflicts, or if execution fails.
    #[allow(clippy::too_many_lines)]
    pub fn execute_all_devices_with_options(
        &self,
        memory_id: MemorySpaceId,
        per_device_inputs: &[&[&PjrtCoreBuffer]],
        non_donatable_input_indices: &[usize],
    ) -> LibTpuResult<Vec<Vec<PjrtCoreBuffer>>> {
        if self.is_deleted() {
            return Err(LibTpuError::ExecutableDeleted {
                executable_id: self.executable.id.0,
            });
        }
        let vpu_profile = self.hal.hardware_vpu_transcendental_profile();
        let _vpu_profile_guard = crate::hal::ScopedVpuTranscendentalProfile::enter(vpu_profile);
        let prog = &self.executable.program;
        let num_devs = self.addressable_devices.len();
        let mut has_manual_spmd_body = false;
        for b in &prog.instruction_bundles {
            if b.attrs.custom_call_target == "SPMDFullToShardShape"
                || b.attrs.custom_call_target == "SPMDShardToFullShape"
            {
                has_manual_spmd_body = true;
                break;
            }
        }
        if prog.num_partitions > 1
            && num_devs > 1
            && (!prog.explicit_parameter_shardings.is_empty()
                || !prog.explicit_output_shardings.is_empty())
            && !has_manual_spmd_body
        {
            let mut per_dev_donations = Vec::with_capacity(num_devs);
            for (dev_idx, &dev_id) in self.addressable_devices.iter().enumerate() {
                let dev_in = per_device_inputs.get(dev_idx).copied().unwrap_or(&[]);
                let plan =
                    self.resolve_device_donation_plan(dev_id, dev_in, non_donatable_input_indices);
                per_dev_donations.push(plan?);
            }
            for dev_idx in 0..num_devs {
                let dev_in = per_device_inputs.get(dev_idx).copied().unwrap_or(&[]);
                for p_idx in 0..prog.global_parameter_shapes.len() {
                    if let Some(&buf) = dev_in.get(p_idx)
                        && buf.is_deleted()
                    {
                        return Err(LibTpuError::BufferDeleted {
                            buffer_id: buf.id.0,
                        });
                    }
                }
            }
            let auto_spmd_memo_key = if self.pure_small_spmd_eligible {
                Self::build_spmd_pure_lineage_key(
                    num_devs,
                    prog.global_parameter_shapes.len(),
                    per_device_inputs,
                    &per_dev_donations,
                )
            } else {
                None
            };
            if let Some(ref key) = auto_spmd_memo_key {
                let cur_ep = crate::runtime_state::current_hal_hbm_write_epoch();
                if let Some(hit) = self.try_hit_pure_small_spmd_cache(memory_id, cur_ep, key, false)
                {
                    return Ok(hit);
                }
            }
            let mut global_param_arcs: Vec<Arc<CachedStitchedGlobalParam>> =
                Vec::with_capacity(prog.global_parameter_shapes.len());
            for (p_idx, glob_sh) in prog.global_parameter_shapes.iter().enumerate() {
                let param_buf_ids: smallvec::SmallVec<[u64; 8]> = (0..num_devs)
                    .map(|dev_idx| {
                        per_device_inputs
                            .get(dev_idx)
                            .and_then(|s| s.get(p_idx))
                            .map_or(0, |b| b.id.0)
                    })
                    .collect();
                let cached_hit = self
                    .stitched_param_cache
                    .lock()
                    .get(p_idx)
                    .and_then(Option::as_ref)
                    .filter(|(ids, _)| *ids == param_buf_ids)
                    .map(|(_, arc_p)| Arc::clone(arc_p));
                let param_arc = if let Some(hit) = cached_hit {
                    hit
                } else {
                    let mut shards = Vec::with_capacity(num_devs);
                    for dev_idx in 0..num_devs {
                        let dev_in = per_device_inputs.get(dev_idx).copied().unwrap_or(&[]);
                        if let Some(&buf) = dev_in.get(p_idx) {
                            shards.push(buf.to_host_bytes()?);
                        } else {
                            shards.push(Vec::new());
                        }
                    }
                    let default_sharding = crate::proto::OpShardingProto::default();
                    let sh_proto = prog
                        .parameter_shardings
                        .get(p_idx)
                        .unwrap_or(&default_sharding);
                    let stitched = Arc::new(CachedStitchedGlobalParam::new(
                        Self::stitch_global_input_from_shards(glob_sh, sh_proto, &shards),
                    ));
                    let mut cache_guard = self.stitched_param_cache.lock();
                    if cache_guard.len() <= p_idx {
                        cache_guard.resize_with(p_idx + 1, || None);
                    }
                    cache_guard.get_mut(p_idx).into_iter().for_each(|slot| {
                        *slot = Some((param_buf_ids.clone(), Arc::clone(&stitched)));
                    });
                    stitched
                };
                global_param_arcs.push(param_arc);
            }
            let mut vm = crate::hal::TpuCoreVmState::new();
            let global_outs =
                if crate::hal::TpuCoreVmState::can_execute_program_with_borrowed_slices(prog) {
                    let slice_refs: Vec<&[u8]> =
                        global_param_arcs.iter().map(|a| a.0.as_slice()).collect();
                    vm.execute_compiled_program_borrowed_slices(
                        prog,
                        &slice_refs,
                        prog.output_shapes.len(),
                    )
                    .unwrap_or_default()
                } else {
                    let global_inputs: Vec<Vec<u8>> =
                        global_param_arcs.iter().map(|a| a.0.clone()).collect();
                    vm.execute_compiled_program(prog, global_inputs, prog.output_shapes.len())
                };
            let mut staged_dev_outputs = Vec::with_capacity(num_devs);
            let cur_epoch = crate::runtime_state::current_hal_hbm_write_epoch();
            for (dev_idx, &dev_id) in self.addressable_devices.iter().enumerate() {
                let out_to_donor = per_dev_donations.get(dev_idx);
                let mut dev_out_bufs = Vec::with_capacity(prog.output_shapes.len());
                for (out_idx, local_sh) in prog.output_shapes.iter().enumerate() {
                    let glob_sh = prog.global_output_shapes.get(out_idx).unwrap_or(local_sh);
                    let default_sharding = crate::proto::OpShardingProto::default();
                    let out_sh_proto = prog
                        .output_shardings
                        .get(out_idx)
                        .unwrap_or(&default_sharding);
                    let glob_bytes = global_outs.get(out_idx).map_or(&[][..], Vec::as_slice);
                    let mut shard_bytes = Self::extract_device_shard_from_global(
                        glob_sh,
                        local_sh,
                        out_sh_proto,
                        glob_bytes,
                        dev_idx,
                    );
                    let unpadded = local_sh.unpadded_byte_size().0;
                    shard_bytes.resize(unpadded, 0);
                    let staged = self.stage_spmd_output_slot(
                        dev_id,
                        memory_id,
                        local_sh,
                        out_to_donor.and_then(|plan| plan.get(out_idx).copied().flatten()),
                        &prog.name,
                        out_idx,
                        shard_bytes,
                        None,
                        cur_epoch,
                    )?;
                    dev_out_bufs.push(staged);
                }
                staged_dev_outputs.push(dev_out_bufs);
            }
            let finalized = Self::finalize_staged_spmd_outputs(staged_dev_outputs);
            if let Some(key) = auto_spmd_memo_key {
                self.store_pure_small_spmd_cache(memory_id, key, &finalized);
            }
            return Ok(finalized);
        }

        let is_hardware_collective_barrier = |b: &crate::compiler::TpuInstructionBundle| -> bool {
            matches!(
                b.opcode,
                crate::compiler::TpuOpCode::AllReduceSumF32
                    | crate::compiler::TpuOpCode::AllGather
                    | crate::compiler::TpuOpCode::ReduceScatter
                    | crate::compiler::TpuOpCode::AllToAll
                    | crate::compiler::TpuOpCode::CollectivePermute
                    | crate::compiler::TpuOpCode::ReplicaId
                    | crate::compiler::TpuOpCode::PartitionId
            )
        };
        let is_collective_or_spmd_barrier = |b: &crate::compiler::TpuInstructionBundle| -> bool {
            b.attrs.custom_call_target == "SPMDFullToShardShape"
                || b.attrs.custom_call_target == "SPMDShardToFullShape"
                || is_hardware_collective_barrier(b)
        };
        let has_collective = has_manual_spmd_body
            || prog
                .instruction_bundles
                .iter()
                .any(is_collective_or_spmd_barrier);
        let first_dev = self
            .addressable_devices
            .first()
            .copied()
            .unwrap_or(DeviceId(0));
        let bypass_host_spmd_for_physical_ici = self.hal.uses_bare_metal_physical_ici(first_dev);
        if bypass_host_spmd_for_physical_ici && has_collective && num_devs > 1 {
            crate::runtime_state::global_shared_runtime_state()
                .record_hardware_ici_ring_collective(u16::try_from(num_devs).unwrap_or(4));
        }
        if !has_collective || num_devs <= 1 || bypass_host_spmd_for_physical_ici {
            if !bypass_host_spmd_for_physical_ici
                && (num_devs <= 1
                    || Self::estimate_spmd_span_work(&prog.instruction_bundles) < 65_536)
            {
                let mut all_outputs = Vec::with_capacity(num_devs);
                for (idx, &dev_id) in self.addressable_devices.iter().enumerate() {
                    let dev_inputs = per_device_inputs.get(idx).copied().unwrap_or(&[]);
                    let dev_outs = self.execute_on_device_with_options(
                        dev_id,
                        memory_id,
                        dev_inputs,
                        non_donatable_input_indices,
                    );
                    all_outputs.push(dev_outs?);
                }
                return Ok(all_outputs);
            }
            let result_slots: Vec<Mutex<Option<LibTpuResult<Vec<PjrtCoreBuffer>>>>> =
                (0..num_devs).map(|_| Mutex::new(None)).collect();
            global_spmd_device_worker_pool().execute_device_shards(num_devs, |idx| {
                let _subteam_scope = crate::hal::SpmdWorkerSubteamScope::enter(idx, num_devs);
                for (&dev_id, slot) in self
                    .addressable_devices
                    .iter()
                    .zip(&result_slots)
                    .skip(idx)
                    .take(1)
                {
                    let dev_inputs = per_device_inputs.get(idx).copied().unwrap_or(&[]);
                    let res = self.execute_on_device_with_options(
                        dev_id,
                        memory_id,
                        dev_inputs,
                        non_donatable_input_indices,
                    );
                    *slot.lock() = Some(res);
                }
            });
            let mut all_outputs = Vec::with_capacity(num_devs);
            for res in result_slots.into_iter().filter_map(Mutex::into_inner) {
                all_outputs.push(res?);
            }
            return Ok(all_outputs);
        }

        let mut per_dev_donations = Vec::with_capacity(num_devs);
        for (dev_idx, &dev_id) in self.addressable_devices.iter().enumerate() {
            let dev_in = per_device_inputs.get(dev_idx).copied().unwrap_or(&[]);
            let plan =
                self.resolve_device_donation_plan(dev_id, dev_in, non_donatable_input_indices);
            per_dev_donations.push(plan?);
        }
        let spmd_memo_key = if self.pure_small_spmd_eligible {
            Self::build_spmd_pure_lineage_key(
                num_devs,
                prog.parameter_shapes.len(),
                per_device_inputs,
                &per_dev_donations,
            )
        } else {
            None
        };
        if let Some(ref key) = spmd_memo_key {
            let cur_ep = crate::runtime_state::current_hal_hbm_write_epoch();
            if let Some(hit) = self.try_hit_pure_small_spmd_cache(memory_id, cur_ep, key, true) {
                return Ok(hit);
            }
        }

        let default_elem_type = prog
            .output_shapes
            .first()
            .map_or(ElementType::F32, |s| s.element_type);
        let max_slot = crate::hal::TpuCoreVmState::max_slot_in_bundles(&prog.instruction_bundles)
            .max(prog.output_slots.iter().copied().max().unwrap_or(0));
        let mut shard_states = std::mem::take(&mut *self.spmd_shard_states.lock());
        while shard_states.len() < num_devs {
            shard_states.push(Mutex::new(AlignedSpmdDeviceShardState {
                vm: crate::hal::TpuCoreVmState::new(),
                registers: Vec::new(),
                register_buf_ids: Vec::new(),
                register_slab_extents: Vec::new(),
                last_result: Vec::new(),
            }));
        }
        shard_states.truncate(num_devs);
        for (idx, shard_mtx) in shard_states.iter_mut().enumerate() {
            let dev_inputs = per_device_inputs.get(idx).copied().unwrap_or(&[]);
            let dev_plan = per_dev_donations.get(idx);
            let req_slots = (max_slot + 2).max(dev_inputs.len());
            let st = shard_mtx.get_mut();
            if st.registers.len() < req_slots {
                st.registers.resize_with(req_slots, Vec::new);
                st.register_buf_ids.resize(req_slots, 0_u64);
                st.register_slab_extents
                    .resize(req_slots, (0_usize, 0_usize));
            }
            for (p_idx, &buf) in dev_inputs.iter().enumerate() {
                if buf.is_deleted() {
                    *self.spmd_shard_states.lock() = shard_states;
                    return Err(LibTpuError::BufferDeleted {
                        buffer_id: buf.id.0,
                    });
                }
                let is_donated =
                    dev_plan.is_some_and(|plan| plan.iter().flatten().any(|&(dp, _)| dp == p_idx));
                let lineage_id = buf.content_lineage_id.load(Ordering::Acquire);
                if !is_donated && st.register_buf_ids.get(p_idx).copied() == Some(lineage_id) {
                    continue;
                }
                st.clear_slot_token(p_idx);
                if is_donated && let Some(moved_vec) = buf.take_deferred_hbm_vec_for_donation() {
                    let old = st
                        .registers
                        .get_mut(p_idx)
                        .map(std::mem::take)
                        .unwrap_or_default();
                    Self::write_register_slot(&mut st.registers, p_idx, moved_vec);
                    crate::hal::emulator::recycle_large_hbm_slab(old);
                    continue;
                }
                let fetched = match buf.to_host_bytes() {
                    Ok(b) => b,
                    Err(e) => {
                        *self.spmd_shard_states.lock() = shard_states;
                        return Err(e);
                    }
                };
                let old = st
                    .registers
                    .get_mut(p_idx)
                    .map(std::mem::take)
                    .unwrap_or_default();
                Self::write_register_slot(&mut st.registers, p_idx, fetched);
                crate::hal::emulator::recycle_large_hbm_slab(old);
                if !is_donated {
                    st.record_slot_token(p_idx, lineage_id);
                }
            }
            if prog.output_slots.is_empty() {
                st.last_result.clear();
                st.registers
                    .first()
                    .into_iter()
                    .for_each(|first| st.last_result.extend_from_slice(first));
            }
        }

        let is_noop_dma_marker = |b: &crate::compiler::TpuInstructionBundle| -> bool {
            matches!(
                b.opcode,
                crate::compiler::TpuOpCode::OutboundDma | crate::compiler::TpuOpCode::WaitDma
            ) && b.operand_slots.len() == 1
                && b.operand_slots.first().copied() == Some(b.output_slot)
        };
        let is_zero_copy_spmd_alias = |b: &crate::compiler::TpuInstructionBundle| -> bool {
            !is_collective_or_spmd_barrier(b)
                && b.operand_slots.len() == 1
                && b.attrs.extra_output_shapes.is_empty()
                && b.attrs.fused_dag.is_none()
                && b.attrs
                    .input_shapes
                    .first()
                    .zip(b.attrs.output_shape.as_ref())
                    .is_some_and(|(i_sh, o_sh)| {
                        i_sh.element_type == o_sh.element_type
                            && i_sh.unpadded_byte_size() == o_sh.unpadded_byte_size()
                    })
                && match b.attrs.custom_call_target.as_str() {
                    "" => matches!(
                        b.opcode,
                        crate::compiler::TpuOpCode::Identity | crate::compiler::TpuOpCode::Reshape
                    ),
                    "Sharding" | "xla.sdy.GlobalToLocalShape" | "xla.sdy.LocalToGlobalShape" => {
                        matches!(
                            b.opcode,
                            crate::compiler::TpuOpCode::Identity
                                | crate::compiler::TpuOpCode::CustomCall
                        )
                    }
                    _ => false,
                }
        };
        let spmd_pool = global_spmd_device_worker_pool();
        let first_regs: &[Vec<u8>] = shard_states
            .first_mut()
            .map_or(&[], |m| m.get_mut().registers.as_slice());
        let needs_manual_reshard = has_manual_spmd_body
            && Self::needs_manual_spmd_reshard(&prog.instruction_bundles, first_regs);
        let span_work = Self::estimate_spmd_span_work(&prog.instruction_bundles);
        let can_fuse_single_launch_dma_ring =
            num_devs <= 16 && !needs_manual_reshard && (span_work >= 65_536 || num_devs >= 4);
        let mut shared_broadcast_out: Option<Arc<Vec<u8>>> = None;
        if can_fuse_single_launch_dma_ring {
            let derive_slice_bid = |src_bid: u64, pc: u32| -> u64 {
                (src_bid
                    ^ u64::from(pc)
                        .wrapping_add(1)
                        .wrapping_mul(0x9E37_79B9_7F4A_7C15))
                    | 1
            };
            let mut written_slots: smallvec::SmallVec<[usize; 32]> = smallvec::SmallVec::new();
            let mut kept_bundle_indices: smallvec::SmallVec<[usize; 24]> =
                smallvec::SmallVec::new();
            let mut pending_slice_tokens: smallvec::SmallVec<[(usize, usize, u32); 4]> =
                smallvec::SmallVec::new();
            let mut slot_aliases: smallvec::SmallVec<[(usize, usize); 8]> =
                smallvec::SmallVec::new();
            let resolve_alias = |aliases: &[(usize, usize)], raw_slot: usize| -> usize {
                aliases
                    .iter()
                    .rev()
                    .find(|&&(from_s, _)| from_s == raw_slot)
                    .map_or(raw_slot, |&(_, to_s)| to_s)
            };
            for (b_pos, b) in prog.instruction_bundles.iter().enumerate() {
                if is_noop_dma_marker(b) {
                    continue;
                }
                let raw_src_s = b.operand_slots.first().copied().unwrap_or(0);
                let src_s = resolve_alias(&slot_aliases, raw_src_s);
                let overwritten_later = prog
                    .instruction_bundles
                    .iter()
                    .skip(b_pos + 1)
                    .filter(|later| !is_noop_dma_marker(later))
                    .any(|later| {
                        (0..=later.attrs.extra_output_shapes.len())
                            .any(|off| later.output_slot.saturating_add(off) == b.output_slot)
                    });
                let stationary_src = !written_slots.contains(&src_s)
                    && !overwritten_later
                    && shard_states.iter_mut().all(|m| {
                        m.get_mut()
                            .register_buf_ids
                            .get(src_s)
                            .copied()
                            .unwrap_or(0)
                            != 0
                    });
                let is_manual_shape_passthrough = matches!(
                    b.attrs.custom_call_target.as_str(),
                    "SPMDFullToShardShape" | "SPMDShardToFullShape"
                );
                if stationary_src && (is_zero_copy_spmd_alias(b) || is_manual_shape_passthrough) {
                    if b.output_slot != src_s {
                        if !prog.output_slots.is_empty()
                            && !prog.output_slots.contains(&b.output_slot)
                        {
                            slot_aliases.push((b.output_slot, src_s));
                            continue;
                        }
                        for shard_mtx in &mut shard_states {
                            let st = shard_mtx.get_mut();
                            let src_bid = st.register_buf_ids.get(src_s).copied().unwrap_or(0);
                            if st.register_buf_ids.get(b.output_slot).copied() != Some(src_bid) {
                                st.clear_slot_token(b.output_slot);
                                let cloned = st.registers.get(src_s).map_or_else(Vec::new, |v| {
                                    crate::hal::emulator::copy_slice_to_uninit_large_hbm_slab(v)
                                });
                                Self::write_register_slot(&mut st.registers, b.output_slot, cloned);
                                st.record_slot_token(b.output_slot, src_bid);
                            }
                        }
                    }
                    continue;
                }
                if stationary_src && b.opcode == crate::compiler::TpuOpCode::Slice {
                    let already_memoized = shard_states.iter_mut().all(|m| {
                        let st = m.get_mut();
                        let s_bid = st.register_buf_ids.get(src_s).copied().unwrap_or(0);
                        st.register_buf_ids.get(b.output_slot).copied()
                            == Some(derive_slice_bid(s_bid, b.pc_offset))
                    });
                    if already_memoized {
                        continue;
                    }
                    for shard_mtx in &mut shard_states {
                        shard_mtx.get_mut().clear_slot_token(b.output_slot);
                    }
                    pending_slice_tokens.push((b.output_slot, src_s, b.pc_offset));
                    written_slots.push(b.output_slot);
                    kept_bundle_indices.push(b_pos);
                    continue;
                }
                slot_aliases.retain(|&mut (_, to_s)| {
                    !(0..=b.attrs.extra_output_shapes.len())
                        .any(|off| to_s == b.output_slot.saturating_add(off))
                });
                for shard_mtx in &mut shard_states {
                    let st = shard_mtx.get_mut();
                    for off in 0..=b.attrs.extra_output_shapes.len() {
                        st.clear_slot_token(b.output_slot.saturating_add(off));
                    }
                }
                for off in 0..=b.attrs.extra_output_shapes.len() {
                    written_slots.push(b.output_slot.saturating_add(off));
                }
                kept_bundle_indices.push(b_pos);
            }

            let req_reg_len = shard_states
                .first_mut()
                .map_or(max_slot + 2, |m| m.get_mut().registers.len());
            let mut pinned_slots: smallvec::SmallVec<[usize; 16]> = smallvec::SmallVec::new();
            for s_idx in 0..req_reg_len {
                let has_token = shard_states.iter_mut().any(|m| {
                    m.get_mut()
                        .register_buf_ids
                        .get(s_idx)
                        .copied()
                        .unwrap_or(0)
                        != 0
                }) || pending_slice_tokens
                    .iter()
                    .any(|&(out_s, _, _)| out_s == s_idx);
                if has_token {
                    pinned_slots.push(s_idx);
                }
            }
            let plan_sig: SpmdFilteredPlanSignature =
                (req_reg_len, kept_bundle_indices, pinned_slots, slot_aliases);
            let plan_arc: SpmdFilteredPlanArc = {
                let mut plan_guard = self.cached_spmd_plan.lock();
                if let Some(hit) = plan_guard
                    .as_ref()
                    .filter(|(sig, _)| *sig == plan_sig)
                    .map(|(_, arc)| Arc::clone(arc))
                {
                    hit
                } else {
                    let filtered_bundles: Vec<crate::compiler::TpuInstructionBundle> = plan_sig
                        .1
                        .iter()
                        .filter_map(|&idx| {
                            let mut fb = prog.instruction_bundles.get(idx)?.clone();
                            if !plan_sig.3.is_empty() {
                                for op_s in &mut fb.operand_slots {
                                    *op_s = resolve_alias(&plan_sig.3, *op_s);
                                }
                            }
                            Some(fb)
                        })
                        .collect();
                    let mut slot_last_uses =
                        crate::hal::TpuCoreVmState::compute_top_level_slot_last_uses(
                            &filtered_bundles,
                            &prog.output_slots,
                            req_reg_len,
                        );
                    if prog.output_slots.is_empty() {
                        for cell0 in slot_last_uses.iter_mut().take(1) {
                            *cell0 = usize::MAX;
                        }
                        let last_out = filtered_bundles.last().map_or(0, |b| b.output_slot);
                        for cell_last in slot_last_uses.iter_mut().skip(last_out).take(1) {
                            *cell_last = usize::MAX;
                        }
                    }
                    for &s_idx in &plan_sig.2 {
                        for lu in slot_last_uses.iter_mut().skip(s_idx).take(1) {
                            *lu = usize::MAX;
                        }
                    }
                    let built = Arc::new((filtered_bundles, slot_last_uses));
                    *plan_guard = Some((plan_sig, Arc::clone(&built)));
                    built
                }
            };
            let (ref filtered_bundles, ref slot_last_uses) = *plan_arc;

            if span_work < 786_432 {
                let mut per_dev_regs: Vec<Mutex<Vec<crate::hal::TypedRegisterSlot>>> = shard_states
                    .iter_mut()
                    .map(|m| {
                        Mutex::new(
                            m.get_mut()
                                .registers
                                .iter_mut()
                                .map(|r| crate::hal::TypedRegisterSlot::Bytes(std::mem::take(r)))
                                .collect(),
                        )
                    })
                    .collect();
                let mut cur = 0_usize;
                let bundles = filtered_bundles.as_slice();
                while cur < bundles.len() {
                    let mut span_end = cur;
                    while let Some(b) = bundles.get(span_end) {
                        if is_hardware_collective_barrier(b) {
                            break;
                        }
                        span_end += 1;
                    }
                    let span_slice = bundles.get(cur..span_end).unwrap_or(&[]);
                    if span_work >= 131_072 {
                        spmd_pool.execute_device_shards(num_devs, |dev_idx| {
                            let _subteam_scope =
                                crate::hal::SpmdWorkerSubteamScope::enter(dev_idx, num_devs);
                            for (shard_mtx, regs_mtx) in
                                shard_states.iter().zip(&per_dev_regs).skip(dev_idx).take(1)
                            {
                                let AlignedSpmdDeviceShardState {
                                    vm, last_result, ..
                                } = &mut *shard_mtx.lock();
                                vm.step_bundles_on_typed_registers_span(
                                    span_slice,
                                    cur,
                                    default_elem_type,
                                    &mut regs_mtx.lock(),
                                    last_result,
                                    Some(slot_last_uses),
                                );
                            }
                        });
                    } else {
                        let _subteam_scope = crate::hal::SpmdWorkerSubteamScope::enter(0, num_devs);
                        for (shard_mtx, regs_mtx) in shard_states.iter_mut().zip(&mut per_dev_regs)
                        {
                            let AlignedSpmdDeviceShardState {
                                vm, last_result, ..
                            } = shard_mtx.get_mut();
                            vm.step_bundles_on_typed_registers_span(
                                span_slice,
                                cur,
                                default_elem_type,
                                regs_mtx.get_mut(),
                                last_result,
                                Some(slot_last_uses),
                            );
                        }
                    }
                    cur = span_end;
                    let Some(cb) = bundles.get(cur) else {
                        break;
                    };
                    let _ = spmd_pool.advance_epoch();
                    crate::runtime_state::global_shared_runtime_state()
                        .record_hardware_ici_ring_collective(u16::try_from(num_devs).unwrap_or(4));
                    let src_slot = cb.operand_slots.first().copied().unwrap_or(0);
                    let elem_ty = cb
                        .attrs
                        .output_shape
                        .as_ref()
                        .map_or(default_elem_type, |s| s.element_type);
                    let synced = {
                        let views: smallvec::SmallVec<[&[u8]; 8]> = per_dev_regs
                            .iter_mut()
                            .map(|regs_mtx| {
                                regs_mtx.get_mut().get(src_slot).map_or(
                                    &[][..],
                                    crate::hal::TypedRegisterSlot::as_le_bytes_slice,
                                )
                            })
                            .collect();
                        crate::hal::SpmdCollectiveRendezvousEngine::execute_rendezvous_slices(
                            cb.opcode, elem_ty, &views, &cb.attrs,
                        )
                    };
                    crate::hal::ExecutionScratchPool::with_thread_local(|pool| {
                        for ((shard_mtx, regs_mtx), out_b) in
                            shard_states.iter_mut().zip(&mut per_dev_regs).zip(synced)
                        {
                            let st = shard_mtx.get_mut();
                            let typed_regs = regs_mtx.get_mut();
                            if prog.output_slots.is_empty() {
                                st.last_result.clone_from(&out_b);
                            }
                            let mut new_slot = Some(crate::hal::TypedRegisterSlot::Bytes(out_b));
                            for slot_ref in typed_regs.iter_mut().skip(cb.output_slot).take(1) {
                                let prev = std::mem::replace(
                                    slot_ref,
                                    new_slot.take().unwrap_or_default(),
                                );
                                pool.recycle_slot(prev);
                            }
                        }
                    });
                    cur += 1;
                }
                crate::hal::ExecutionScratchPool::with_thread_local(|pool| {
                    for (shard_mtx, regs_mtx) in shard_states.iter_mut().zip(per_dev_regs) {
                        let st = shard_mtx.get_mut();
                        let typed_regs = regs_mtx.into_inner();
                        for (dst, slot) in st.registers.iter_mut().zip(typed_regs) {
                            *dst = slot.into_le_bytes_vec(pool);
                        }
                        st.sync_active_slot_tokens();
                    }
                });
            } else {
                let max_ar_bytes = filtered_bundles
                    .iter()
                    .filter(|b| {
                        matches!(
                            b.opcode,
                            crate::compiler::TpuOpCode::AllReduceSumF32
                                | crate::compiler::TpuOpCode::AllGather
                        )
                    })
                    .filter_map(|b| b.attrs.output_shape.as_ref())
                    .map(|s| s.unpadded_byte_size().0)
                    .max()
                    .unwrap_or(0);
                let barrier = SenseReversingCollectiveBarrier::new();
                let dma_ring: Vec<HardwareAsyncDmaRingSlot> = (0..num_devs)
                    .map(|_| HardwareAsyncDmaRingSlot::default())
                    .collect();
                let mut shared_reduce_slab = if max_ar_bytes > 0 {
                    crate::hal::emulator::take_uninit_large_hbm_slab_capacity(
                        max_ar_bytes.div_ceil(4) * 4,
                    )
                } else {
                    Vec::new()
                };
                let shared_reduce_addr = shared_reduce_slab.as_ptr() as usize;
                let shared_reduce_len = shared_reduce_slab.capacity();
                let terminal_bcast_len = AtomicUsize::new(0);
                let fallback_coll_outs: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());
                let flush_mode = crate::hal::vpu_eup_rom::active_vpu_denormal_flush_mode();

                spmd_pool.execute_device_shards(num_devs, |dev_idx| {
                    let _worker_vpu_guard =
                        crate::hal::ScopedVpuTranscendentalProfile::enter(vpu_profile);
                    let _subteam_scope =
                        crate::hal::SpmdWorkerSubteamScope::enter(dev_idx, num_devs);
                    for shard_mtx in shard_states.iter().skip(dev_idx).take(1) {
                        let mut st = shard_mtx.lock();
                        let mut typed_regs: Vec<crate::hal::TypedRegisterSlot> = st
                            .registers
                            .iter_mut()
                            .map(|r| crate::hal::TypedRegisterSlot::Bytes(std::mem::take(r)))
                            .collect();
                        let mut cur = 0_usize;
                        let bundles = filtered_bundles.as_slice();
                        while cur < bundles.len() {
                            let mut span_end = cur;
                            while let Some(b) = bundles.get(span_end) {
                                if is_hardware_collective_barrier(b) {
                                    break;
                                }
                                span_end += 1;
                            }
                            if span_end > cur {
                                let span_slice = bundles.get(cur..span_end).unwrap_or(&[]);
                                {
                                    let AlignedSpmdDeviceShardState {
                                        vm, last_result, ..
                                    } = &mut *st;
                                    vm.step_bundles_on_typed_registers_span(
                                        span_slice,
                                        cur,
                                        default_elem_type,
                                        &mut typed_regs,
                                        last_result,
                                        Some(slot_last_uses),
                                    );
                                }
                                cur = span_end;
                            }
                            let Some(cb) = bundles.get(cur) else {
                                break;
                            };
                            let src_slot = cb.operand_slots.first().copied().unwrap_or(0);
                            let (src_ptr, src_len) = typed_regs
                                .get(src_slot)
                                .map(crate::hal::TypedRegisterSlot::as_le_bytes_slice)
                                .map_or((0_usize, 0_usize), |sl| (sl.as_ptr() as usize, sl.len()));
                            for ring_slot in dma_ring.iter().skip(dev_idx).take(1) {
                                ring_slot.ptr_addr.store(src_ptr, Ordering::Relaxed);
                                ring_slot.byte_len.store(src_len, Ordering::Release);
                            }
                            let _ = barrier.wait(num_devs);
                            if dev_idx == 0 {
                                let _ = spmd_pool.advance_epoch();
                                crate::runtime_state::global_shared_runtime_state()
                                    .record_hardware_ici_ring_collective(
                                        u16::try_from(num_devs).unwrap_or(4),
                                    );
                            }

                            let elem_ty = cb
                                .attrs
                                .output_shape
                                .as_ref()
                                .map_or(default_elem_type, |s| s.element_type);
                            let ordered_n_group = match cb.attrs.replica_groups.as_slice() {
                                [] => true,
                                [g] => {
                                    g.len() == num_devs
                                        && g.iter().enumerate().all(|(idx, &v)| v == idx)
                                }
                                _ => false,
                            };
                            let uniform_n_ring = num_devs >= 4
                                && src_len > 0
                                && dma_ring
                                    .iter()
                                    .all(|r| r.byte_len.load(Ordering::Acquire) == src_len);
                            let fast_f32_sum_n = uniform_n_ring
                                && cb.opcode == crate::compiler::TpuOpCode::AllReduceSumF32
                                && elem_ty == ElementType::F32
                                && cb.attrs.reduce_op_kind == crate::types::CollectiveReductionOp::Sum
                                && Self::is_full_world_n_replica_sum_groups(
                                    &cb.attrs.replica_groups,
                                    num_devs,
                                )
                                && (src_len % 4) == 0
                                && src_len <= shared_reduce_len;
                            let fast_byte_ag_a2a_n = uniform_n_ring
                                && ordered_n_group
                                && cb.attrs.concat_dim == 0
                                && (cb.opcode == crate::compiler::TpuOpCode::AllGather
                                    || (cb.opcode == crate::compiler::TpuOpCode::AllToAll
                                        && (src_len % num_devs) == 0));
                            let fast_f32_rs_n = uniform_n_ring
                                && ordered_n_group
                                && cb.opcode == crate::compiler::TpuOpCode::ReduceScatter
                                && cb.attrs.concat_dim == 0
                                && elem_ty == ElementType::F32
                                && cb.attrs.reduce_op_kind == crate::types::CollectiveReductionOp::Sum
                                && (src_len % (num_devs * 4)) == 0;
                            let can_bcast_terminal = Self::terminal_replicated_bcast_ok(
                                cb.output_slot,
                                bundles.get(cur + 1..).unwrap_or(&[]),
                                &prog.output_slots,
                                prog.output_shapes.len(),
                            );
                            let mut skip_remaining = false;
                            if fast_f32_sum_n {
                                let total_f32 = src_len / 4;
                                let chunk = total_f32.div_ceil(num_devs);
                                let f_start = (dev_idx * chunk).min(total_f32);
                                let f_end = ((dev_idx + 1) * chunk).min(total_f32);
                                if f_end > f_start {
                                    let ptrs: smallvec::SmallVec<[*const f32; 16]> = dma_ring
                                        .iter()
                                        .map(|slot| {
                                            slot.ptr_addr.load(Ordering::Acquire) as *const f32
                                        })
                                        .collect();
                                    let dst_p = shared_reduce_addr as *mut f32;
                                    let stripe_len = f_end - f_start;
                                    // SAFETY: All `num_devs` shards published `src_len` (`total_f32 * 4`)
                                    // bytes before `barrier.wait`, and `[f_start..f_end)` is disjoint per worker.
                                    let dst_stripe = unsafe {
                                        std::slice::from_raw_parts_mut(dst_p.add(f_start), stripe_len)
                                    };
                                    let mut tmp_src = [0.0_f32; 4096];
                                    for (tile_idx, dst_tile) in
                                        dst_stripe.chunks_mut(4096).enumerate()
                                    {
                                        let t_len = dst_tile.len();
                                        let base = f_start + tile_idx * 4096;
                                        if flush_mode
                                            == crate::types::VpuDenormalFlushMode::PreserveIeeeSubnormals
                                        {
                                            for (p_idx, &p) in ptrs.iter().enumerate() {
                                                if p_idx == 0 {
                                                    // SAFETY: `p.add(base)` has `t_len` readable `f32` values.
                                                    unsafe {
                                                        std::ptr::copy_nonoverlapping(
                                                            p.add(base),
                                                            dst_tile.as_mut_ptr(),
                                                            t_len,
                                                        );
                                                    }
                                                } else {
                                                    // SAFETY: `p.add(base)` has `t_len <= 4096` readable `f32` values.
                                                    unsafe {
                                                        std::ptr::copy_nonoverlapping(
                                                            p.add(base),
                                                            tmp_src.as_mut_ptr(),
                                                            t_len,
                                                        );
                                                    }
                                                    let src_tile =
                                                        tmp_src.get(..t_len).unwrap_or(&[]);
                                                    for (acc_f, &v) in
                                                        dst_tile.iter_mut().zip(src_tile.iter())
                                                    {
                                                        *acc_f += v;
                                                    }
                                                }
                                            }
                                        } else {
                                            dst_tile.fill(0.0_f32);
                                            for &p in &ptrs {
                                                for (k, slot_f) in dst_tile.iter_mut().enumerate() {
                                                    // SAFETY: `base + k < f_end <= total_f32` within each shard's buffer.
                                                    let v = unsafe {
                                                        flush_mode.apply_f32(
                                                            p.add(base + k).read_unaligned(),
                                                        )
                                                    };
                                                    *slot_f = flush_mode.apply_f32(*slot_f + v);
                                                }
                                            }
                                        }
                                    }
                                }
                                let _ = barrier.wait(num_devs);
                                if can_bcast_terminal && src_len > MAX_INLINE_SMALL_TENSOR_BYTES {
                                    if dev_idx == 0 {
                                        terminal_bcast_len.store(src_len, Ordering::Release);
                                    }
                                    skip_remaining = true;
                                } else {
                                    // SAFETY: `shared_reduce_addr` points to `shared_reduce_slab` (`capacity >= src_len` bytes)
                                    // completely written by all `num_devs` workers before `barrier.wait` above.
                                    let src_bytes = unsafe {
                                        std::slice::from_raw_parts(
                                            shared_reduce_addr as *const u8,
                                            src_len,
                                        )
                                    };
                                    let copied = copy_slice_to_uninit_slab_inline(src_bytes);
                                    if prog.output_slots.is_empty() {
                                        st.last_result.clear();
                                        st.last_result.extend_from_slice(&copied);
                                    }
                                    crate::hal::ExecutionScratchPool::with_thread_local(|pool| {
                                        let mut new_slot =
                                            Some(crate::hal::TypedRegisterSlot::Bytes(copied));
                                        for slot_ref in
                                            typed_regs.iter_mut().skip(cb.output_slot).take(1)
                                        {
                                            let prev = std::mem::replace(
                                                slot_ref,
                                                new_slot.take().unwrap_or_default(),
                                            );
                                            pool.recycle_slot(prev);
                                        }
                                    });
                                }
                            } else if fast_byte_ag_a2a_n {
                                let is_ag = cb.opcode == crate::compiler::TpuOpCode::AllGather;
                                let out_total = if is_ag { src_len * num_devs } else { src_len };
                                let seg_len = if is_ag { src_len } else { src_len / num_devs };
                                let src_off = if is_ag { 0 } else { dev_idx * seg_len };
                                if can_bcast_terminal
                                    && is_ag
                                    && out_total > MAX_INLINE_SMALL_TENSOR_BYTES
                                    && out_total <= shared_reduce_len
                                {
                                    for own_slot in dma_ring.iter().skip(dev_idx).take(1) {
                                        let p = own_slot.ptr_addr.load(Ordering::Acquire)
                                            as *const u8;
                                        // SAFETY: Worker `dev_idx` writes exclusively to disjoint
                                        // `[dev_idx * seg_len .. (dev_idx + 1) * seg_len)` inside `shared_reduce_slab`.
                                        unsafe {
                                            std::ptr::copy_nonoverlapping(
                                                p,
                                                (shared_reduce_addr as *mut u8)
                                                    .add(dev_idx * seg_len),
                                                seg_len,
                                            );
                                        }
                                    }
                                    if dev_idx == 0 {
                                        terminal_bcast_len.store(out_total, Ordering::Release);
                                    }
                                    skip_remaining = true;
                                } else {
                                    let mut dst_b =
                                        crate::hal::emulator::take_uninit_large_hbm_slab_capacity(
                                            out_total,
                                        );
                                    let dst_ptr = dst_b.as_mut_ptr();
                                    for step in 0..num_devs {
                                        let r_idx = (dev_idx + step) % num_devs;
                                        for r_slot in dma_ring.iter().skip(r_idx).take(1) {
                                            let p = r_slot.ptr_addr.load(Ordering::Acquire)
                                                as *const u8;
                                            // SAFETY: Each of the `num_devs` shards published `src_len` immutable bytes
                                            // before `barrier.wait`, `src_off + seg_len <= src_len`, and `dst_b` has
                                            // capacity `>= num_devs * seg_len == out_total`.
                                            unsafe {
                                                std::ptr::copy_nonoverlapping(
                                                    p.add(src_off),
                                                    dst_ptr.add(r_idx * seg_len),
                                                    seg_len,
                                                );
                                            }
                                        }
                                    }
                                    // SAFETY: All `[0 .. out_total)` bytes were initialized across `0..num_devs` above.
                                    unsafe {
                                        dst_b.set_len(out_total);
                                    }
                                    if prog.output_slots.is_empty() {
                                        st.last_result.clear();
                                        st.last_result.extend_from_slice(&dst_b);
                                    }
                                    crate::hal::ExecutionScratchPool::with_thread_local(|pool| {
                                        let mut new_slot =
                                            Some(crate::hal::TypedRegisterSlot::Bytes(dst_b));
                                        for slot_ref in
                                            typed_regs.iter_mut().skip(cb.output_slot).take(1)
                                        {
                                            let prev = std::mem::replace(
                                                slot_ref,
                                                new_slot.take().unwrap_or_default(),
                                            );
                                            pool.recycle_slot(prev);
                                        }
                                    });
                                }
                            } else if fast_f32_rs_n {
                                let shard_f32 = (src_len / 4) / num_devs;
                                let f_base = dev_idx * shard_f32;
                                let ptrs: smallvec::SmallVec<[*const f32; 16]> = dma_ring
                                    .iter()
                                    .map(|slot| slot.ptr_addr.load(Ordering::Acquire) as *const f32)
                                    .collect();
                                let out_bytes_len = shard_f32 * 4;
                                let mut dst_b =
                                    crate::hal::emulator::take_uninit_large_hbm_slab_capacity(
                                        out_bytes_len,
                                    );
                                let dst_ptr = dst_b.as_mut_ptr();
                                let mut tile_buf = [0.0_f32; 4096];
                                let mut tmp_src = [0.0_f32; 4096];
                                let mut tile_off = 0_usize;
                                while tile_off < shard_f32 {
                                    let t_len = (shard_f32 - tile_off).min(4096);
                                    let base = f_base + tile_off;
                                    if flush_mode
                                        == crate::types::VpuDenormalFlushMode::PreserveIeeeSubnormals
                                    {
                                        for (p_idx, &p) in ptrs.iter().enumerate() {
                                            if p_idx == 0 {
                                                // SAFETY: `p.add(base)` has `t_len <= 4096` readable `f32` values.
                                                unsafe {
                                                    std::ptr::copy_nonoverlapping(
                                                        p.add(base),
                                                        tile_buf.as_mut_ptr(),
                                                        t_len,
                                                    );
                                                }
                                            } else {
                                                // SAFETY: `p.add(base)` has `t_len <= 4096` readable `f32` values.
                                                unsafe {
                                                    std::ptr::copy_nonoverlapping(
                                                        p.add(base),
                                                        tmp_src.as_mut_ptr(),
                                                        t_len,
                                                    );
                                                }
                                                let dst_sub =
                                                    tile_buf.get_mut(..t_len).unwrap_or(&mut []);
                                                let src_sub = tmp_src.get(..t_len).unwrap_or(&[]);
                                                for (acc_f, &v) in
                                                    dst_sub.iter_mut().zip(src_sub.iter())
                                                {
                                                    *acc_f += v;
                                                }
                                            }
                                        }
                                    } else {
                                        for slot_f in tile_buf.iter_mut().take(t_len) {
                                            *slot_f = 0.0_f32;
                                        }
                                        for &p in &ptrs {
                                            for (k, slot_f) in
                                                tile_buf.iter_mut().take(t_len).enumerate()
                                            {
                                                // SAFETY: Each shard published `num_devs * shard_f32` `f32` elements.
                                                let v = unsafe {
                                                    flush_mode
                                                        .apply_f32(p.add(base + k).read_unaligned())
                                                };
                                                *slot_f = flush_mode.apply_f32(*slot_f + v);
                                            }
                                        }
                                    }
                                    #[cfg(target_endian = "little")]
                                    {
                                        let tile_le = bytemuck::cast_slice::<f32, u8>(&tile_buf);
                                        // SAFETY: `tile_off * 4 + t_len * 4 <= out_bytes_len <= dst_b.capacity()`.
                                        unsafe {
                                            std::ptr::copy_nonoverlapping(
                                                tile_le.as_ptr(),
                                                dst_ptr.add(tile_off * 4),
                                                t_len * 4,
                                            );
                                        }
                                    }
                                    #[cfg(not(target_endian = "little"))]
                                    for (k, &val) in tile_buf.iter().take(t_len).enumerate() {
                                        let le = val.to_le_bytes();
                                        // SAFETY: `(tile_off + k) * 4 + 4 <= out_bytes_len <= dst_b.capacity()`.
                                        unsafe {
                                            std::ptr::copy_nonoverlapping(
                                                le.as_ptr(),
                                                dst_ptr.add((tile_off + k) * 4),
                                                4,
                                            );
                                        }
                                    }
                                    tile_off += t_len;
                                }
                                // SAFETY: Every byte in `[0 .. out_bytes_len)` was initialized across tiles above.
                                unsafe {
                                    dst_b.set_len(out_bytes_len);
                                }
                                if prog.output_slots.is_empty() {
                                    st.last_result.clear();
                                    st.last_result.extend_from_slice(&dst_b);
                                }
                                crate::hal::ExecutionScratchPool::with_thread_local(|pool| {
                                    let mut new_slot =
                                        Some(crate::hal::TypedRegisterSlot::Bytes(dst_b));
                                    for slot_ref in typed_regs.iter_mut().skip(cb.output_slot).take(1)
                                    {
                                        let prev = std::mem::replace(
                                            slot_ref,
                                            new_slot.take().unwrap_or_default(),
                                        );
                                        pool.recycle_slot(prev);
                                    }
                                });
                            } else {
                                if dev_idx == 0 {
                                    let mut views: smallvec::SmallVec<[&[u8]; 8]> =
                                        smallvec::SmallVec::with_capacity(num_devs);
                                    for r in &dma_ring {
                                        let p = r.ptr_addr.load(Ordering::Acquire) as *const u8;
                                        let l = r.byte_len.load(Ordering::Acquire);
                                        let sl = if l == 0 {
                                            &[][..]
                                        } else {
                                            // SAFETY: `l > 0` implies `p` came from a non-empty register slice
                                            // in `typed_regs` that remains immutable until the second barrier.
                                            unsafe { std::slice::from_raw_parts(p, l) }
                                        };
                                        views.push(sl);
                                    }
                                    *fallback_coll_outs.lock() =
                                        crate::hal::SpmdCollectiveRendezvousEngine::execute_rendezvous_slices(
                                            cb.opcode,
                                            elem_ty,
                                            &views,
                                            &cb.attrs,
                                        );
                                }
                                let _ = barrier.wait(num_devs);
                                for out_slice in
                                    fallback_coll_outs.lock().iter().skip(dev_idx).take(1)
                                {
                                    let copied =
                                        crate::hal::emulator::copy_slice_to_uninit_large_hbm_slab(
                                            out_slice,
                                        );
                                    crate::hal::ExecutionScratchPool::with_thread_local(|pool| {
                                        let mut new_slot =
                                            Some(crate::hal::TypedRegisterSlot::Bytes(copied));
                                        for slot_ref in
                                            typed_regs.iter_mut().skip(cb.output_slot).take(1)
                                        {
                                            let prev = std::mem::replace(
                                                slot_ref,
                                                new_slot.take().unwrap_or_default(),
                                            );
                                            pool.recycle_slot(prev);
                                        }
                                    });
                                    if prog.output_slots.is_empty() {
                                        st.last_result.clear();
                                        st.last_result.extend_from_slice(out_slice);
                                    }
                                }
                            }
                            let _ = barrier.wait(num_devs);
                            if src_slot != cb.output_slot
                                && slot_last_uses.get(src_slot) == Some(&cur)
                            {
                                crate::hal::ExecutionScratchPool::with_thread_local(|pool| {
                                    for dead_reg in typed_regs.iter_mut().skip(src_slot).take(1) {
                                        let dead = std::mem::take(dead_reg);
                                        pool.recycle_slot(dead);
                                    }
                                });
                            }
                            cur = if skip_remaining {
                                bundles.len()
                            } else {
                                cur + 1
                            };
                        }
                        crate::hal::ExecutionScratchPool::with_thread_local(|pool| {
                            for (dst, slot) in st.registers.iter_mut().zip(typed_regs) {
                                *dst = slot.into_le_bytes_vec(pool);
                            }
                        });
                        st.sync_active_slot_tokens();
                        drop(st);
                    }
                });
                let bcast_bytes_len = terminal_bcast_len.load(Ordering::Acquire);
                if bcast_bytes_len > 0 {
                    // SAFETY: All `[0 .. bcast_bytes_len)` bytes (`<= shared_reduce_slab.capacity()`)
                    // were initialized across all `num_devs` workers before the collective barrier.
                    unsafe {
                        shared_reduce_slab.set_len(bcast_bytes_len);
                    }
                    shared_broadcast_out = Some(Arc::new(shared_reduce_slab));
                } else if shared_reduce_slab.capacity() > 0 {
                    crate::hal::recycle_large_hbm_slab(shared_reduce_slab);
                }
            }
            for &(out_s, src_s, pc) in &pending_slice_tokens {
                for shard_mtx in &mut shard_states {
                    let st = shard_mtx.get_mut();
                    let s_bid = st.register_buf_ids.get(src_s).copied().unwrap_or(0);
                    st.record_slot_token(out_s, derive_slice_bid(s_bid, pc));
                }
            }
        } else {
            let mut cursor = 0_usize;
            loop {
                while let Some(alias_b) = prog
                    .instruction_bundles
                    .get(cursor)
                    .filter(|b| is_zero_copy_spmd_alias(b))
                {
                    let src_slot = alias_b.operand_slots.first().copied().unwrap_or(0);
                    if alias_b.output_slot != src_slot {
                        for shard_mtx in &mut shard_states {
                            let st = shard_mtx.get_mut();
                            let src_bid = st.register_buf_ids.get(src_slot).copied().unwrap_or(0);
                            if src_bid != 0
                                && st.register_buf_ids.get(alias_b.output_slot).copied()
                                    == Some(src_bid)
                            {
                                continue;
                            }
                            st.clear_slot_token(alias_b.output_slot);
                            let lo = src_slot.min(alias_b.output_slot);
                            let hi = src_slot.max(alias_b.output_slot);
                            let (left, right) = st.registers.split_at_mut(hi);
                            for (lo_vec, hi_vec) in left
                                .iter_mut()
                                .skip(lo)
                                .take(1)
                                .zip(right.iter_mut().take(1))
                            {
                                if src_slot < alias_b.output_slot {
                                    hi_vec.clear();
                                    hi_vec.extend_from_slice(lo_vec);
                                    if prog.output_slots.is_empty() {
                                        st.last_result.clear();
                                        st.last_result.extend_from_slice(hi_vec);
                                    }
                                } else {
                                    lo_vec.clear();
                                    lo_vec.extend_from_slice(hi_vec);
                                    if prog.output_slots.is_empty() {
                                        st.last_result.clear();
                                        st.last_result.extend_from_slice(lo_vec);
                                    }
                                }
                            }
                            if src_bid != 0 {
                                st.record_slot_token(alias_b.output_slot, src_bid);
                            }
                        }
                    }
                    cursor += 1;
                }
                let mut span_end = cursor;
                while let Some(b) = prog.instruction_bundles.get(span_end) {
                    if is_collective_or_spmd_barrier(b) {
                        break;
                    }
                    span_end += 1;
                }
                if span_end > cursor {
                    let raw_span = prog
                        .instruction_bundles
                        .get(cursor..span_end)
                        .unwrap_or(&[]);
                    let mut written_in_span: smallvec::SmallVec<[usize; 16]> =
                        smallvec::SmallVec::new();
                    let mut kept_in_span: smallvec::SmallVec<[usize; 16]> =
                        smallvec::SmallVec::with_capacity(raw_span.len());
                    let mut any_skipped_in_span = false;
                    let mut pending_slice_tokens: smallvec::SmallVec<[(usize, usize, u32); 4]> =
                        smallvec::SmallVec::new();
                    for (b_pos, b) in raw_span.iter().enumerate() {
                        let src_s = b.operand_slots.first().copied().unwrap_or(0);
                        let overwritten_later = raw_span.iter().skip(b_pos + 1).any(|later| {
                            (0..=later.attrs.extra_output_shapes.len())
                                .any(|off| later.output_slot.saturating_add(off) == b.output_slot)
                        });
                        let stationary_slice = b.opcode == crate::compiler::TpuOpCode::Slice
                            && b.operand_slots.len() == 1
                            && b.attrs.extra_output_shapes.is_empty()
                            && !written_in_span.contains(&src_s)
                            && !overwritten_later
                            && shard_states.iter_mut().all(|m| {
                                m.get_mut()
                                    .register_buf_ids
                                    .get(src_s)
                                    .copied()
                                    .unwrap_or(0)
                                    != 0
                            });
                        let derive_slice_bid = |src_bid: u64, pc: u32| -> u64 {
                            (src_bid
                                ^ u64::from(pc)
                                    .wrapping_add(1)
                                    .wrapping_mul(0x9E37_79B9_7F4A_7C15))
                                | 1
                        };
                        let already_memoized = stationary_slice
                            && shard_states.iter_mut().all(|m| {
                                let st = m.get_mut();
                                let s_bid = st.register_buf_ids.get(src_s).copied().unwrap_or(0);
                                st.register_buf_ids.get(b.output_slot).copied()
                                    == Some(derive_slice_bid(s_bid, b.pc_offset))
                            });
                        for off in 0..=b.attrs.extra_output_shapes.len() {
                            written_in_span.push(b.output_slot.saturating_add(off));
                        }
                        if already_memoized {
                            any_skipped_in_span = true;
                            continue;
                        }
                        for shard_mtx in &mut shard_states {
                            let st = shard_mtx.get_mut();
                            for off in 0..=b.attrs.extra_output_shapes.len() {
                                st.clear_slot_token(b.output_slot.saturating_add(off));
                            }
                        }
                        if stationary_slice {
                            pending_slice_tokens.push((b.output_slot, src_s, b.pc_offset));
                        }
                        kept_in_span.push(b_pos);
                    }
                    if !kept_in_span.is_empty() {
                        let filtered_storage: Vec<crate::compiler::TpuInstructionBundle>;
                        let bundle_span: &[crate::compiler::TpuInstructionBundle] =
                            if any_skipped_in_span {
                                filtered_storage = kept_in_span
                                    .iter()
                                    .filter_map(|&pos| raw_span.get(pos).cloned())
                                    .collect();
                                filtered_storage.as_slice()
                            } else {
                                raw_span
                            };
                        if Self::is_lightweight_spmd_span(bundle_span) {
                            let _subteam_scope =
                                crate::hal::SpmdWorkerSubteamScope::enter(0, num_devs);
                            for shard_mtx in &mut shard_states {
                                let st = shard_mtx.get_mut();
                                {
                                    let AlignedSpmdDeviceShardState {
                                        vm,
                                        registers,
                                        last_result,
                                        ..
                                    } = st;
                                    vm.step_bundles_on_registers_typed(
                                        bundle_span,
                                        default_elem_type,
                                        registers,
                                        last_result,
                                    );
                                }
                                st.sync_active_slot_tokens();
                            }
                        } else {
                            spmd_pool.execute_device_shards(num_devs, |dev_idx| {
                                let _worker_vpu_guard =
                                    crate::hal::ScopedVpuTranscendentalProfile::enter(vpu_profile);
                                let _subteam_scope =
                                    crate::hal::SpmdWorkerSubteamScope::enter(dev_idx, num_devs);
                                for shard_mtx in shard_states.iter().skip(dev_idx).take(1) {
                                    let mut st = shard_mtx.lock();
                                    {
                                        let AlignedSpmdDeviceShardState {
                                            vm,
                                            registers,
                                            last_result,
                                            ..
                                        } = &mut *st;
                                        vm.step_bundles_on_registers_typed(
                                            bundle_span,
                                            default_elem_type,
                                            registers,
                                            last_result,
                                        );
                                    }
                                    st.sync_active_slot_tokens();
                                    drop(st);
                                }
                            });
                        }
                        for &(out_s, src_s, pc) in &pending_slice_tokens {
                            for shard_mtx in &mut shard_states {
                                let st = shard_mtx.get_mut();
                                let s_bid = st.register_buf_ids.get(src_s).copied().unwrap_or(0);
                                let derived = (s_bid
                                    ^ u64::from(pc)
                                        .wrapping_add(1)
                                        .wrapping_mul(0x9E37_79B9_7F4A_7C15))
                                    | 1;
                                st.record_slot_token(out_s, derived);
                            }
                        }
                    }
                    cursor = span_end;
                }

                let Some(bundle) = prog.instruction_bundles.get(cursor) else {
                    break;
                };
                if bundle.attrs.custom_call_target == "SPMDFullToShardShape" {
                    let src_slot = bundle.operand_slots.first().copied().unwrap_or(0);
                    let out_sh_opt = bundle.attrs.output_shape.as_ref();
                    let out_bytes = out_sh_opt.map_or(0, |s| s.unpadded_byte_size().0);
                    for (dev_idx, shard_mtx) in shard_states.iter_mut().enumerate() {
                        let st = shard_mtx.get_mut();
                        let src_len = st.registers.get(src_slot).map_or(0, Vec::len);
                        if let Some(out_sh) = out_sh_opt
                            && out_bytes > 0
                            && src_len > out_bytes
                        {
                            st.clear_slot_token(bundle.output_slot);
                            let src_bytes = st.registers.get(src_slot).cloned().unwrap_or_default();
                            let inferred_global = bundle
                                .attrs
                                .input_shapes
                                .first()
                                .filter(|s| s.unpadded_byte_size().0 == src_bytes.len())
                                .cloned()
                                .unwrap_or_else(|| {
                                    let mut g = out_sh.clone();
                                    let factor =
                                        i64::try_from((src_bytes.len() / out_bytes).max(1))
                                            .unwrap_or(1);
                                    if let Some(d0) = g.dims.first_mut() {
                                        *d0 = d0.saturating_mul(factor);
                                    }
                                    g
                                });
                            let sh_proto = Self::resolve_spmd_manual_sharding_proto(
                                &bundle.attrs.sharding_spec,
                                &inferred_global,
                                out_sh,
                                num_devs,
                            );
                            let mut extracted = Self::extract_device_shard_from_global(
                                &inferred_global,
                                out_sh,
                                &sh_proto,
                                &src_bytes,
                                dev_idx,
                            );
                            extracted.resize(out_bytes, 0);
                            st.last_result.clone_from(&extracted);
                            Self::write_register_slot(
                                &mut st.registers,
                                bundle.output_slot,
                                extracted,
                            );
                        } else if bundle.output_slot != src_slot {
                            let src_bid = st.register_buf_ids.get(src_slot).copied().unwrap_or(0);
                            if src_bid != 0
                                && st.register_buf_ids.get(bundle.output_slot).copied()
                                    == Some(src_bid)
                            {
                                continue;
                            }
                            st.clear_slot_token(bundle.output_slot);
                            let lo = src_slot.min(bundle.output_slot);
                            let hi = src_slot.max(bundle.output_slot);
                            let (left, right) = st.registers.split_at_mut(hi);
                            for (lo_vec, hi_vec) in left
                                .iter_mut()
                                .skip(lo)
                                .take(1)
                                .zip(right.iter_mut().take(1))
                            {
                                if src_slot < bundle.output_slot {
                                    hi_vec.clear();
                                    hi_vec.extend_from_slice(lo_vec);
                                } else {
                                    lo_vec.clear();
                                    lo_vec.extend_from_slice(hi_vec);
                                }
                            }
                            if src_bid != 0 {
                                st.record_slot_token(bundle.output_slot, src_bid);
                            }
                        }
                    }
                } else if bundle.attrs.custom_call_target == "SPMDShardToFullShape" {
                    let src_slot = bundle.operand_slots.first().copied().unwrap_or(0);
                    let first_len = shard_states
                        .first_mut()
                        .and_then(|m| m.get_mut().registers.get(src_slot))
                        .map_or(0, Vec::len);
                    if let Some(out_sh) = bundle.attrs.output_shape.as_ref()
                        && first_len > 0
                        && out_sh.unpadded_byte_size().0 > first_len
                    {
                        let per_dev_shards: Vec<Vec<u8>> = shard_states
                            .iter_mut()
                            .map(|m| {
                                m.get_mut()
                                    .registers
                                    .get(src_slot)
                                    .cloned()
                                    .unwrap_or_default()
                            })
                            .collect();
                        let out_bytes = out_sh.unpadded_byte_size().0;
                        let local_sh = bundle
                            .attrs
                            .input_shapes
                            .first()
                            .cloned()
                            .unwrap_or_else(|| out_sh.clone());
                        let sh_proto = Self::resolve_spmd_manual_sharding_proto(
                            &bundle.attrs.sharding_spec,
                            out_sh,
                            &local_sh,
                            num_devs,
                        );
                        let mut full_b = Self::stitch_global_input_from_shards(
                            out_sh,
                            &sh_proto,
                            &per_dev_shards,
                        );
                        full_b.resize(out_bytes, 0);
                        for shard_mtx in &mut shard_states {
                            let st = shard_mtx.get_mut();
                            st.clear_slot_token(bundle.output_slot);
                            st.last_result.clone_from(&full_b);
                            Self::write_register_slot(
                                &mut st.registers,
                                bundle.output_slot,
                                full_b.clone(),
                            );
                        }
                    } else {
                        for shard_mtx in &mut shard_states {
                            let st = shard_mtx.get_mut();
                            if bundle.output_slot == src_slot {
                                st.last_result.clear();
                                st.last_result.extend_from_slice(
                                    st.registers.get(src_slot).map_or(&[], Vec::as_slice),
                                );
                                continue;
                            }
                            st.clear_slot_token(bundle.output_slot);
                            let lo = src_slot.min(bundle.output_slot);
                            let hi = src_slot.max(bundle.output_slot);
                            let (left, right) = st.registers.split_at_mut(hi);
                            for (lo_vec, hi_vec) in left
                                .iter_mut()
                                .skip(lo)
                                .take(1)
                                .zip(right.iter_mut().take(1))
                            {
                                if src_slot < bundle.output_slot {
                                    hi_vec.clear();
                                    hi_vec.extend_from_slice(lo_vec);
                                    st.last_result.clear();
                                    st.last_result.extend_from_slice(hi_vec);
                                } else {
                                    lo_vec.clear();
                                    lo_vec.extend_from_slice(hi_vec);
                                    st.last_result.clear();
                                    st.last_result.extend_from_slice(lo_vec);
                                }
                            }
                        }
                    }
                } else {
                    let _epoch = spmd_pool.advance_epoch();
                    let elem_ty = bundle
                        .attrs
                        .output_shape
                        .as_ref()
                        .map_or(default_elem_type, |s| s.element_type);
                    let src_slot = bundle.operand_slots.first().copied().unwrap_or(0);
                    let synced = {
                        let shard_views: smallvec::SmallVec<[&[u8]; 8]> = shard_states
                            .iter_mut()
                            .map(|m| {
                                m.get_mut()
                                    .registers
                                    .get(src_slot)
                                    .map_or(&[][..], Vec::as_slice)
                            })
                            .collect();
                        crate::hal::SpmdCollectiveRendezvousEngine::execute_rendezvous_slices(
                            bundle.opcode,
                            elem_ty,
                            &shard_views,
                            &bundle.attrs,
                        )
                    };
                    for (shard_mtx, out_b) in shard_states.iter_mut().zip(synced) {
                        let st = shard_mtx.get_mut();
                        st.clear_slot_token(bundle.output_slot);
                        if prog.output_slots.is_empty() {
                            st.last_result.clone_from(&out_b);
                        }
                        Self::write_register_slot(&mut st.registers, bundle.output_slot, out_b);
                    }
                }
                cursor += 1;
            }
        }

        let mut staged_outputs = Vec::with_capacity(num_devs);
        let cur_epoch = crate::runtime_state::current_hal_hbm_write_epoch();
        for (idx, (&dev_id, shard_mtx)) in self
            .addressable_devices
            .iter()
            .zip(shard_states.iter_mut())
            .enumerate()
        {
            let st = shard_mtx.get_mut();
            let out_to_donor = per_dev_donations.get(idx);
            let mut dev_outs = Vec::with_capacity(prog.output_shapes.len());
            for (out_idx, out_shape) in prog.output_shapes.iter().enumerate() {
                let can_take_slot = prog.output_slots.get(out_idx).copied().filter(|&s| {
                    prog.output_slots
                        .get(out_idx + 1..)
                        .is_none_or(|rest| !rest.contains(&s))
                });
                let raw_bytes = if let Some(unique_s) = can_take_slot {
                    st.clear_slot_token(unique_s);
                    st.registers
                        .get_mut(unique_s)
                        .map(std::mem::take)
                        .unwrap_or_default()
                } else {
                    prog.output_slots
                        .get(out_idx)
                        .and_then(|&s| st.registers.get(s))
                        .unwrap_or(&st.last_result)
                        .clone()
                };
                let unpadded = out_shape.unpadded_byte_size().0;
                let mut clipped = if unpadded > 0 && raw_bytes.len() > unpadded {
                    let inferred_glob;
                    let glob_sh = match prog.global_output_shapes.get(out_idx) {
                        Some(gs) if gs.unpadded_byte_size().0 == raw_bytes.len() => gs,
                        _ => {
                            inferred_glob = prog
                                .output_slots
                                .get(out_idx)
                                .and_then(|&s| {
                                    prog.instruction_bundles
                                        .iter()
                                        .rev()
                                        .find(|b| b.output_slot == s)
                                        .and_then(|b| b.attrs.output_shape.clone())
                                })
                                .filter(|s| s.unpadded_byte_size().0 == raw_bytes.len())
                                .unwrap_or_else(|| {
                                    let mut g = out_shape.clone();
                                    let factor = i64::try_from((raw_bytes.len() / unpadded).max(1))
                                        .unwrap_or(1);
                                    if let Some(d0) = g.dims.first_mut() {
                                        *d0 = d0.saturating_mul(factor);
                                    }
                                    g
                                });
                            &inferred_glob
                        }
                    };
                    let default_sh = crate::proto::OpShardingProto::default();
                    let out_sh_proto = prog.output_shardings.get(out_idx).unwrap_or(&default_sh);
                    if out_sh_proto.r#type == 3 {
                        Self::extract_device_shard_from_global(
                            glob_sh,
                            out_shape,
                            out_sh_proto,
                            &raw_bytes,
                            idx,
                        )
                    } else {
                        let sh_proto = Self::resolve_spmd_manual_sharding_proto(
                            "", glob_sh, out_shape, num_devs,
                        );
                        Self::extract_device_shard_from_global(
                            glob_sh, out_shape, &sh_proto, &raw_bytes, idx,
                        )
                    }
                } else {
                    raw_bytes
                };
                let shared_arc_for_slot = shared_broadcast_out.as_ref().map(Arc::clone);
                if shared_arc_for_slot.is_none() {
                    clipped.resize(unpadded, 0);
                }
                let staged = match self.stage_spmd_output_slot(
                    dev_id,
                    memory_id,
                    out_shape,
                    out_to_donor.and_then(|plan| plan.get(out_idx).copied().flatten()),
                    &prog.name,
                    out_idx,
                    clipped,
                    shared_arc_for_slot,
                    cur_epoch,
                ) {
                    Ok(s) => s,
                    Err(e) => {
                        *self.spmd_shard_states.lock() = shard_states;
                        return Err(e);
                    }
                };
                dev_outs.push(staged);
            }
            staged_outputs.push(dev_outs);
        }
        let all_outputs = Self::finalize_staged_spmd_outputs(staged_outputs);
        *self.spmd_shard_states.lock() = shard_states;
        if let Some(key) = spmd_memo_key {
            self.store_pure_small_spmd_cache(memory_id, key, &all_outputs);
        }
        Ok(all_outputs)
    }

    /// Returns `true` when a replicated collective producing `coll_output_slot` is followed only
    /// by single-operand zero-copy shape/sharding passthroughs (`Identity`, `Reshape`, `Sharding`,
    /// `SPMDShardToFullShape`, `SPMDFullToShardShape`) terminating in a single live-out result.
    ///
    /// # Arguments
    ///
    /// * `coll_output_slot` - Register slot written by the replicated collective bundle.
    /// * `tail_bundles` - Remaining SPMD [`crate::compiler::TpuInstructionBundle`]s after the collective.
    /// * `output_slots` - Program live-out register slot indices.
    /// * `output_shapes_len` - Total number of program output shapes.
    fn terminal_replicated_bcast_ok(
        coll_output_slot: usize,
        tail_bundles: &[crate::compiler::TpuInstructionBundle],
        output_slots: &[usize],
        output_shapes_len: usize,
    ) -> bool {
        let [final_out] = output_slots else {
            return false;
        };
        if output_shapes_len != 1 {
            return false;
        }
        let mut tracked_slot = coll_output_slot;
        for tail_b in tail_bundles {
            let is_pt = tail_b.operand_slots.as_slice() == [tracked_slot]
                && matches!(
                    tail_b.opcode,
                    crate::compiler::TpuOpCode::Identity
                        | crate::compiler::TpuOpCode::Reshape
                        | crate::compiler::TpuOpCode::CustomCall
                )
                && matches!(
                    tail_b.attrs.custom_call_target.as_str(),
                    "" | "Sharding" | "SPMDShardToFullShape" | "SPMDFullToShardShape"
                );
            if !is_pt {
                return false;
            }
            tracked_slot = tail_b.output_slot;
        }
        tracked_slot == *final_out
    }

    /// Allocates (or checks out from [`TpuHal::checkout_ephemeral_small_hbm`] / claims donated storage)
    /// and stages one per-device SPMD output buffer slot.
    ///
    /// # Arguments
    ///
    /// * `dev_id` - Target logical TPU [`DeviceId`].
    /// * `memory_id` - Output [`MemorySpaceId`].
    /// * `out_shape` - Local per-device output [`Shape`].
    /// * `donor_opt` - Optional `(donated_param_idx, donor_buffer)` binding.
    /// * `prog_name` - Compiled program name for donation diagnostics.
    /// * `out_idx` - Zero-based output tuple index.
    /// * `clipped` - Unpadded output payload bytes (`len == out_shape.unpadded_byte_size()`).
    /// * `shared_bcast_arc` - Optional zero-copy shared `Arc<Vec<u8>>` payload for replicated collective outputs.
    /// * `cur_epoch` - Current HBM write epoch for ephemeral inline buffers.
    #[allow(clippy::too_many_arguments)]
    fn stage_spmd_output_slot(
        &self,
        dev_id: DeviceId,
        memory_id: MemorySpaceId,
        out_shape: &Shape,
        donor_opt: Option<(usize, &PjrtCoreBuffer)>,
        prog_name: &str,
        out_idx: usize,
        clipped: Vec<u8>,
        shared_bcast_arc: Option<Arc<Vec<u8>>>,
        cur_epoch: u64,
    ) -> LibTpuResult<(PjrtCoreBuffer, Option<Vec<u8>>)> {
        let on_dev_sz = out_shape.on_device_byte_size();
        if donor_opt.is_none()
            && !clipped.is_empty()
            && on_dev_sz.0 <= MAX_INLINE_SMALL_TENSOR_BYTES
        {
            let (addr, bucket) = self.hal.checkout_ephemeral_small_hbm(dev_id, on_dev_sz)?;
            let inline =
                smallvec::SmallVec::<[u8; INLINE_SMALL_TENSOR_STACK_BYTES]>::from_slice(&clipped);
            let out_buf = PjrtCoreBuffer::new_ephemeral_inline(
                dev_id,
                memory_id,
                out_shape.clone(),
                addr,
                bucket,
                next_id(),
                cur_epoch,
                Arc::new(inline),
                Arc::clone(&self.hal),
            );
            return Ok((out_buf, None));
        }
        let payload_arc_opt = match shared_bcast_arc {
            Some(arc_v) => Some(arc_v),
            None if !clipped.is_empty() => Some(Arc::new(clipped)),
            None => None,
        };
        if let Some((donor_p_idx, donor_buf)) = donor_opt {
            let claimed_addr =
                donor_buf.claim_donated_storage_in_place(prog_name, donor_p_idx, out_idx)?;
            let out_buf = PjrtCoreBuffer::new_deferred_hbm_arc(
                dev_id,
                memory_id,
                out_shape.clone(),
                claimed_addr,
                payload_arc_opt.unwrap_or_default(),
                Arc::clone(&self.hal),
            );
            return Ok((out_buf, None));
        }
        let addr = self
            .hal
            .allocate_device_memory(dev_id, MemoryKind::DeviceHbm, on_dev_sz)?;
        if let Some(arc_v) = payload_arc_opt {
            let out_buf = PjrtCoreBuffer::new_deferred_hbm_arc(
                dev_id,
                memory_id,
                out_shape.clone(),
                addr,
                arc_v,
                Arc::clone(&self.hal),
            );
            return Ok((out_buf, None));
        }
        let out_buf = PjrtCoreBuffer::new(
            dev_id,
            memory_id,
            out_shape.clone(),
            addr,
            Arc::clone(&self.hal),
        );
        Ok((out_buf, Some(Vec::new())))
    }

    /// Populates deferred inline/slab readout caches on HBM-backed SPMD output buffers after all
    /// device HBM writes for the step have completed.
    ///
    /// # Arguments
    ///
    /// * `staged` - Per-device lists of `(output_buffer, optional_deferred_cache_bytes)`.
    fn finalize_staged_spmd_outputs(
        staged: Vec<Vec<(PjrtCoreBuffer, Option<Vec<u8>>)>>,
    ) -> Vec<Vec<PjrtCoreBuffer>> {
        staged
            .into_iter()
            .map(|dev_list| {
                dev_list
                    .into_iter()
                    .map(|(out_buf, deferred_opt)| {
                        if let Some(bytes) = deferred_opt {
                            out_buf.cache_inline_small_bytes(&bytes);
                        }
                        out_buf
                    })
                    .collect()
            })
            .collect()
    }

    /// Writes `value` into `registers[slot]` when `slot` is in bounds.
    ///
    /// # Arguments
    ///
    /// * `registers` - Mutable register slot bank.
    /// * `slot` - Destination slot index.
    /// * `value` - Tensor byte payload to store.
    fn write_register_slot(registers: &mut [Vec<u8>], slot: usize, value: Vec<u8>) {
        if let Some(dst) = registers.get_mut(slot) {
            *dst = value;
        }
    }
}

/// Core representation of `PJRT_AsyncHostToDeviceTransferManager`.
#[derive(Debug)]
pub struct PjrtCoreAsyncTransferManager {
    /// Target logical TPU device.
    pub device_id: DeviceId,
    /// Created buffers managed by this transfer manager.
    pub buffers: Vec<Arc<PjrtCoreBuffer>>,
    /// Byte sizes of each managed buffer.
    pub buffer_sizes: Vec<i64>,
    /// Per-buffer error status set via `SetBufferError`.
    pub buffer_errors: Mutex<Vec<Option<LibTpuError>>>,
    /// Metadata key-value pairs attached via `AddMetadata`.
    pub metadata: Mutex<Vec<(String, String)>>,
}

impl PjrtCoreAsyncTransferManager {
    /// Creates a new [`PjrtCoreAsyncTransferManager`] for a list of shapes on `device_id`.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical TPU device.
    /// * `memory_id` - Target memory space ID.
    /// * `shapes` - Shapes of the buffers to pre-allocate.
    /// * `hal` - Backing HAL instance.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if any buffer allocation fails.
    pub fn create(
        device_id: DeviceId,
        memory_id: MemorySpaceId,
        shapes: Vec<Shape>,
        hal: &Arc<dyn TpuHal>,
    ) -> LibTpuResult<Self> {
        let count = shapes.len();
        let mut buffers = Vec::with_capacity(count);
        let mut buffer_sizes = Vec::with_capacity(count);
        for shape in shapes {
            let unpadded = i64::try_from(shape.unpadded_byte_size().0).unwrap_or(0);
            let on_dev = shape.on_device_byte_size();
            let addr = hal.allocate_device_memory(device_id, MemoryKind::DeviceHbm, on_dev)?;
            buffers.push(Arc::new(PjrtCoreBuffer::new(
                device_id,
                memory_id,
                shape,
                addr,
                Arc::clone(hal),
            )));
            buffer_sizes.push(unpadded);
        }
        Ok(Self {
            device_id,
            buffers,
            buffer_sizes,
            buffer_errors: Mutex::new(vec![None; count]),
            metadata: Mutex::new(Vec::new()),
        })
    }

    /// Transfers a slice of host data into buffer `buffer_index` (`TransferData`).
    ///
    /// # Arguments
    ///
    /// * `buffer_index` - Index of the target buffer.
    /// * `data` - Host bytes to write.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `buffer_index` is out of range.
    pub fn transfer_data(&self, buffer_index: usize, data: &[u8]) -> LibTpuResult<()> {
        let buf = self
            .buffers
            .get(buffer_index)
            .ok_or_else(|| LibTpuError::InvalidArgument {
                parameter: "buffer_index",
                reason: format!("Buffer index {buffer_index} out of range"),
            })?;
        buf.hal
            .write_device_memory(buf.device_id, buf.address, data)
    }

    /// Transfers a host literal into buffer `buffer_index`, applying TPU layout linearization (`TransferLiteral`).
    ///
    /// # Arguments
    ///
    /// * `buffer_index` - Index of the target buffer.
    /// * `literal_bytes` - Row-major host literal bytes.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `buffer_index` is out of range or if transfer fails.
    pub fn transfer_literal(&self, buffer_index: usize, literal_bytes: &[u8]) -> LibTpuResult<()> {
        let buf = self
            .buffers
            .get(buffer_index)
            .ok_or_else(|| LibTpuError::InvalidArgument {
                parameter: "buffer_index",
                reason: format!("Buffer index {buffer_index} out of range"),
            })?;
        let unpadded = buf.shape.unpadded_byte_size().0;
        let payload = literal_bytes
            .get(..unpadded.min(literal_bytes.len()))
            .unwrap_or(literal_bytes);
        buf.hal
            .write_device_memory(buf.device_id, buf.address, payload)
    }

    /// Streams a checkpoint slice `[file_offset_bytes .. +unpadded_bytes)` directly into buffer
    /// `buffer_index` via [`TpuHal::load_file_slice_to_device_p2p`].
    ///
    /// # Arguments
    ///
    /// * `buffer_index` - Target buffer index inside this transfer manager.
    /// * `file_path` - Source Safetensors / Orbax checkpoint filesystem path.
    /// * `file_offset_bytes` - Byte offset inside `file_path`.
    /// * `strict_p2p` - When `true`, rejects non-P2P topologies/filesystems with [`LibTpuError::P2pDmaBufTransferError`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `buffer_index` is out of range or propagates
    /// [`LibTpuError::P2pDmaBufTransferError`] on P2P/file failure.
    pub fn transfer_file_slice_p2p(
        &self,
        buffer_index: usize,
        file_path: &std::path::Path,
        file_offset_bytes: u64,
        strict_p2p: bool,
    ) -> LibTpuResult<crate::hal::P2pTransferReport> {
        let buf = self
            .buffers
            .get(buffer_index)
            .ok_or_else(|| LibTpuError::InvalidArgument {
                parameter: "buffer_index",
                reason: format!("Buffer index {buffer_index} out of range"),
            })?;
        let unpadded = buf.shape.unpadded_byte_size().0;
        buf.hal.load_file_slice_to_device_p2p(
            buf.device_id,
            buf.address,
            file_path,
            file_offset_bytes,
            unpadded,
            strict_p2p,
        )
    }

    /// Retrieves buffer `buffer_index` (`RetrieveBuffer`).
    ///
    /// # Arguments
    ///
    /// * `buffer_index` - Index of the buffer to retrieve.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `buffer_index` is out of range.
    pub fn retrieve_buffer(&self, buffer_index: usize) -> LibTpuResult<Arc<PjrtCoreBuffer>> {
        self.buffers
            .get(buffer_index)
            .cloned()
            .ok_or_else(|| LibTpuError::InvalidArgument {
                parameter: "buffer_index",
                reason: format!("Buffer index {buffer_index} out of range"),
            })
    }

    /// Records an error on buffer `buffer_index` (`SetBufferError`).
    ///
    /// # Arguments
    ///
    /// * `buffer_index` - Index of the target buffer.
    /// * `error` - Error to attach to the buffer.
    pub fn set_buffer_error(&self, buffer_index: usize, error: LibTpuError) {
        let mut guard: MutexGuard<'_, Vec<Option<LibTpuError>>> = self.buffer_errors.lock();
        if let Some(slot) = guard.get_mut(buffer_index) {
            *slot = Some(error);
        }
    }

    /// Adds key-value metadata to this transfer manager (`AddMetadata`).
    ///
    /// # Arguments
    ///
    /// * `entries` - Slice of `(key, value)` pairs.
    pub fn add_metadata(&self, entries: Vec<(String, String)>) {
        let mut guard: MutexGuard<'_, Vec<(String, String)>> = self.metadata.lock();
        guard.extend(entries);
    }
}

/// Multi-host process heartbeat record (`PJRT_ProcessInfo` / `PJRT_Client_UpdateGlobalProcessInfo`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProcessInfoRecord {
    /// Task / process ID in the multi-host job (`0..num_processes`).
    pub process_id: i32,
    /// Monotonic incarnation identifier for task restarts.
    pub incarnation_id: u64,
    /// Process state enum value (`PJRT_ProcessState`).
    pub state: i32,
    /// Latest `PJRT_Error_Code` reported for this process (`0` = OK).
    pub error_code: i32,
    /// Human-readable error message reported for this process.
    pub error_message: String,
}

/// Core representation of `PJRT_Client` managing topology, devices, memories, buffers, and compilation.
pub struct PjrtCoreClient {
    /// Backing HAL implementation.
    pub hal: Arc<dyn TpuHal>,
    /// Discovered topology description.
    pub topology: PjrtCoreTopology,
    /// All logical devices in the slice.
    pub devices: Vec<PjrtCoreDevice>,
    /// Indices into `devices` for devices addressable by this client process.
    pub addressable_device_indices: Vec<usize>,
    /// All addressable memory spaces.
    pub memories: Vec<PjrtCoreMemory>,
    /// Process index of this client (`PJRT_Client_ProcessIndex`).
    pub process_index: ProcessIndex,
    /// Registered DMA-mapped host regions (`(base_addr, size)`).
    pub dma_mappings: Mutex<Vec<(u64, usize)>>,
    /// Global multi-host process status table updated via `PJRT_Client_UpdateGlobalProcessInfo`.
    pub process_infos: Mutex<Vec<ProcessInfoRecord>>,
    /// Distributed multi-host key-value store backing `xla.LocalTopologyProto` and `xla.GlobalTopologyProto` exchange.
    pub distributed_kv: Mutex<BTreeMap<String, Vec<u8>>>,
}

impl std::fmt::Debug for PjrtCoreClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PjrtCoreClient")
            .field("process_index", &self.process_index)
            .field("num_devices", &self.devices.len())
            .finish_non_exhaustive()
    }
}

impl PjrtCoreClient {
    /// Creates a new [`PjrtCoreClient`] backed by `hal` and an already-discovered [`TopologySpec`].
    ///
    /// # Arguments
    ///
    /// * `hal` - Backing hardware abstraction layer.
    /// * `spec` - Discovered topology specification.
    /// * `process_index` - Process index of the client.
    pub fn from_topology(
        hal: Arc<dyn TpuHal>,
        spec: TopologySpec,
        process_index: ProcessIndex,
    ) -> Self {
        let topology = PjrtCoreTopology::new(spec);

        let mut devices = Vec::with_capacity(topology.device_descriptions.len());
        let mut addressable_device_indices = Vec::new();
        let mut memories = Vec::new();
        let mut next_mem_id: i32 = 0;

        for (idx, desc) in topology.device_descriptions.iter().enumerate() {
            let dev_id = desc.spec.device_id;
            let hbm_id = MemorySpaceId(next_mem_id);
            next_mem_id += 1;
            let pinned_id = MemorySpaceId(next_mem_id);
            next_mem_id += 1;
            let vmem_id = MemorySpaceId(next_mem_id);
            next_mem_id += 1;

            if desc.spec.is_addressable {
                addressable_device_indices.push(idx);
                memories.push(PjrtCoreMemory::new(
                    hbm_id,
                    MemoryKind::DeviceHbm,
                    vec![dev_id],
                ));
                memories.push(PjrtCoreMemory::new(
                    pinned_id,
                    MemoryKind::PinnedHost,
                    vec![dev_id],
                ));
                memories.push(PjrtCoreMemory::new(vmem_id, MemoryKind::Vmem, vec![dev_id]));
            }

            devices.push(PjrtCoreDevice {
                description: desc.clone(),
                default_memory_id: hbm_id,
                memory_space_ids: vec![hbm_id, pinned_id, vmem_id],
            });
        }

        CompiledProgram::prewarm_compiler_tables();
        Self {
            hal,
            topology,
            devices,
            addressable_device_indices,
            memories,
            process_index,
            dma_mappings: Mutex::new(Vec::new()),
            process_infos: Mutex::new(Vec::new()),
            distributed_kv: Mutex::new(BTreeMap::new()),
        }
    }

    /// Updates the client's global multi-host process status table (`PJRT_Client_UpdateGlobalProcessInfo`).
    ///
    /// # Arguments
    ///
    /// * `infos` - Latest [`ProcessInfoRecord`] snapshot across cluster processes.
    pub fn update_global_process_info(&self, infos: Vec<ProcessInfoRecord>) {
        *self.process_infos.lock() = infos;
    }

    /// Returns a snapshot of the client's global multi-host process status table.
    #[must_use]
    pub fn global_process_infos(&self) -> Vec<ProcessInfoRecord> {
        self.process_infos.lock().clone()
    }

    /// Creates a new [`PjrtCoreClient`] backed by `hal`.
    ///
    /// # Arguments
    ///
    /// * `hal` - Backing hardware abstraction layer.
    /// * `process_index` - Process index of the client.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if topology discovery fails.
    pub fn new(hal: Arc<dyn TpuHal>, process_index: ProcessIndex) -> LibTpuResult<Self> {
        let spec = hal.discover_topology()?;
        Ok(Self::from_topology(hal, spec, process_index))
    }

    /// Creates a [`PjrtCoreClient`] from a [`TpuInitConfig`] using [`crate::hal::create_default_hal`].
    ///
    /// # Arguments
    ///
    /// * `config` - Initialization configuration.
    #[must_use]
    pub fn from_config(config: &TpuInitConfig) -> Self {
        let hal = crate::hal::create_default_hal(config);
        let fallback_topo = crate::hal::HalBackend::from_config(config).topology_spec();
        let spec = hal.discover_topology().unwrap_or(fallback_topo);
        Self::from_topology(hal, spec, config.process_index)
    }

    /// Creates a [`PjrtCoreClient`] honoring [`crate::config::TpuExecutionTargetMode`], returning
    /// a structured [`LibTpuError`] immediately if `PhysicalSiliconStrict` hardware attach fails.
    ///
    /// # Arguments
    ///
    /// * `config` - Initialization configuration.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if hardware attach or topology discovery fails.
    pub fn try_from_config(config: &TpuInitConfig) -> LibTpuResult<Self> {
        let hal = crate::hal::try_create_default_hal(config)?;
        Self::new(hal, config.process_index)
    }

    /// Reports whether this client's devices are bound to [`crate::config::ExecutionBackendProvenance::PhysicalTpuSilicon`]
    /// or [`crate::config::ExecutionBackendProvenance::VirtualEmulator`].
    #[must_use]
    pub fn execution_backend_provenance(&self) -> crate::config::ExecutionBackendProvenance {
        self.hal.execution_backend_provenance()
    }

    /// Creates a [`PjrtCoreClient`] backed directly by [`crate::hal::HalBackend::from_config`].
    ///
    /// # Arguments
    ///
    /// * `config` - Initialization configuration.
    #[must_use]
    pub fn from_simulated(config: &TpuInitConfig) -> Self {
        let hal: Arc<dyn TpuHal> = Arc::new(crate::hal::HalBackend::from_config(config));
        let fallback_topo = crate::hal::HalBackend::from_config(config).topology_spec();
        let spec = hal.discover_topology().unwrap_or(fallback_topo);
        Self::from_topology(hal, spec, config.process_index)
    }

    /// Creates a [`PjrtCoreClient`] backed by [`crate::hal::HalBackend::from_config`].
    ///
    /// # Arguments
    ///
    /// * `config` - Initialization configuration.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if initialization fails.
    pub fn with_simulated_hal(config: &TpuInitConfig) -> LibTpuResult<Self> {
        let hal: Arc<dyn TpuHal> = Arc::new(crate::hal::HalBackend::from_config(config));
        Self::new(hal, config.process_index)
    }

    /// Looks up a device by its global [`DeviceId`] (`PJRT_Client_LookupDevice`).
    ///
    /// # Arguments
    ///
    /// * `id` - Global device identifier.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::DeviceNotFound`] if no device matches `id`.
    pub fn lookup_device(&self, id: DeviceId) -> LibTpuResult<&PjrtCoreDevice> {
        self.devices
            .iter()
            .find(|d| d.description.spec.device_id == id)
            .ok_or(LibTpuError::DeviceNotFound { device_id: id.0 })
    }

    /// Looks up an addressable device by its [` crate::types::LocalHardwareId `] (`PJRT_Client_LookupAddressableDevice`).
    ///
    /// # Arguments
    ///
    /// * `local_hardware_id` - Local hardware ordinal on this host.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::DeviceNotFound`] if no addressable device has `local_hardware_id`.
    pub fn lookup_addressable_device(
        &self,
        local_hardware_id: i32,
    ) -> LibTpuResult<&PjrtCoreDevice> {
        for dev in &self.devices {
            if dev.description.spec.is_addressable
                && dev.description.spec.local_hardware_id.0 == local_hardware_id
            {
                return Ok(dev);
            }
        }
        Err(LibTpuError::DeviceNotFound {
            device_id: u32::try_from(local_hardware_id).unwrap_or(u32::MAX),
        })
    }

    /// Computes the default device assignment array of length `num_replicas * num_partitions`
    /// (`PJRT_Client_DefaultDeviceAssignment`).
    ///
    /// # Arguments
    ///
    /// * `num_replicas` - Number of data-parallel replicas.
    /// * `num_partitions` - Number of model-parallel partitions.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if the requested count exceeds available devices.
    pub fn default_device_assignment(
        &self,
        num_replicas: usize,
        num_partitions: usize,
    ) -> LibTpuResult<Vec<i32>> {
        let needed = num_replicas.saturating_mul(num_partitions);
        if needed == 0 || needed > self.devices.len() {
            return Err(LibTpuError::InvalidArgument {
                parameter: "num_replicas * num_partitions",
                reason: format!(
                    "Requested {needed} devices, but topology has {}",
                    self.devices.len()
                ),
            });
        }
        let mut sorted_devs: Vec<&PjrtCoreDevice> = self.devices.iter().collect();
        sorted_devs.sort_by_key(|d| {
            let c = d.description.spec.chip_coords;
            (c.z, c.y, c.x, d.description.spec.core_on_chip.0)
        });
        Ok(sorted_devs
            .into_iter()
            .take(needed)
            .map(|d| i32::try_from(d.description.spec.device_id.0).unwrap_or(0))
            .collect())
    }

    /// Allocates and populates a device buffer from a host byte slice (`PJRT_Client_BufferFromHostBuffer`).
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical TPU device.
    /// * `shape` - Validated tensor shape.
    /// * `host_data` - Raw host bytes (if empty for non-zero tensor, buffer is zero-initialized).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the device is not found, OOM occurs, or transfer fails.
    pub fn buffer_from_host(
        &self,
        device_id: DeviceId,
        shape: Shape,
        host_data: &[u8],
    ) -> LibTpuResult<PjrtCoreBuffer> {
        self.buffer_from_host_with_semantics(
            device_id,
            shape,
            host_data,
            crate::types::HostBufferSemantics::ImmutableOnlyDuringCall,
            false,
        )
    }

    /// Creates a [`PjrtCoreBuffer`] from `host_data` honoring `PJRT_HostBufferSemantics`
    /// (`ZeroCopyBorrowed`, `ParallelHugepagePinned`, or `BounceSlabStaged`).
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical TPU device.
    /// * `shape` - Validated tensor shape.
    /// * `host_data` - Raw host bytes (if empty for non-zero tensor, buffer is zero-initialized).
    /// * `semantics` - Caller-supplied [`crate::types::HostBufferSemantics`].
    /// * `is_contiguous_page_aligned` - Whether `host_data` is a direct page-aligned compact row-major view.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the device is not found, OOM occurs, or transfer fails.
    pub fn buffer_from_host_with_semantics(
        &self,
        device_id: DeviceId,
        shape: Shape,
        host_data: &[u8],
        semantics: crate::types::HostBufferSemantics,
        is_contiguous_page_aligned: bool,
    ) -> LibTpuResult<PjrtCoreBuffer> {
        let dev = self.lookup_device(device_id)?;
        let on_dev_size = shape.on_device_byte_size();
        let pin_mode = semantics.select_pin_mode(host_data.len(), is_contiguous_page_aligned);
        let addr =
            self.hal
                .allocate_device_memory(device_id, MemoryKind::DeviceHbm, on_dev_size)?;
        if !host_data.is_empty() {
            let pre_ep = crate::runtime_state::current_hal_hbm_write_epoch();
            self.hal.write_device_memory(device_id, addr, host_data)?;
            crate::runtime_state::restore_hal_hbm_write_epoch(pre_ep);
        }
        let mut buf = PjrtCoreBuffer::new(
            device_id,
            dev.default_memory_id,
            shape,
            addr,
            Arc::clone(&self.hal),
        );
        buf.host_pin_mode = pin_mode;
        if !host_data.is_empty() {
            buf.cache_inline_small_bytes(host_data);
            if (4096..=MAX_INLINE_SMALL_TENSOR_BYTES).contains(&host_data.len()) {
                buf.content_lineage_id.store(
                    PjrtCoreBuffer::content_hash_lineage_id(host_data),
                    Ordering::Relaxed,
                );
            }
        }
        Ok(buf)
    }

    /// Creates a [`PjrtCoreBuffer`] from `host_data` using deferred [`TpuHal::checkout_ephemeral_small_hbm`]
    /// staging for non-empty `<= 64 KiB` payloads (eliminating transient `VFIO_IOMMU_MAP_DMA` /
    /// `VFIO_IOMMU_UNMAP_DMA` kernel round-trips on `pmap` and scalar parameter uploads while
    /// flushing lazily via [`PjrtCoreBuffer::flush_dirty_hbm_if_needed`] on direct HBM access),
    /// delegating empty or `> 64 KiB` buffers to [`Self::buffer_from_host_with_semantics`].
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical TPU device.
    /// * `shape` - Validated tensor shape.
    /// * `host_data` - Raw host bytes (if empty for non-zero tensor, buffer is zero-initialized).
    /// * `semantics` - Caller-supplied [`crate::types::HostBufferSemantics`].
    /// * `is_contiguous_page_aligned` - Whether `host_data` is a direct page-aligned compact row-major view.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the device is not found, OOM occurs, or transfer fails.
    pub fn buffer_from_host_deferred_small_with_semantics(
        &self,
        device_id: DeviceId,
        shape: Shape,
        host_data: &[u8],
        semantics: crate::types::HostBufferSemantics,
        is_contiguous_page_aligned: bool,
    ) -> LibTpuResult<PjrtCoreBuffer> {
        let on_dev_size = shape.on_device_byte_size();
        if host_data.is_empty() || on_dev_size.0 > MAX_INLINE_SMALL_TENSOR_BYTES {
            return self.buffer_from_host_with_semantics(
                device_id,
                shape,
                host_data,
                semantics,
                is_contiguous_page_aligned,
            );
        }
        let dev = self.lookup_device(device_id)?;
        let pin_mode = semantics.select_pin_mode(host_data.len(), is_contiguous_page_aligned);
        let (addr, bucket) = self
            .hal
            .checkout_ephemeral_small_hbm(device_id, on_dev_size)?;
        let lineage_id = if host_data.len() >= 4096 {
            PjrtCoreBuffer::content_hash_lineage_id(host_data)
        } else {
            next_id()
        };
        let cur_ep = crate::runtime_state::current_hal_hbm_write_epoch();
        let inline_arc = Arc::new(
            smallvec::SmallVec::<[u8; INLINE_SMALL_TENSOR_STACK_BYTES]>::from_slice(host_data),
        );
        let mut buf = PjrtCoreBuffer::new_ephemeral_inline(
            device_id,
            dev.default_memory_id,
            shape,
            addr,
            bucket,
            lineage_id,
            cur_ep,
            inline_arc,
            Arc::clone(&self.hal),
        );
        buf.host_pin_mode = pin_mode;
        Ok(buf)
    }

    /// Allocates a [`PjrtCoreBuffer`] on `device_id` and streams `[file_offset_bytes .. +shape.unpadded_byte_size())`
    /// from `file_path` directly into HBM via [`TpuHal::load_file_slice_to_device_p2p`] (`Phase 2` §5.2).
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical TPU [`DeviceId`].
    /// * `shape` - Validated tensor [`Shape`].
    /// * `file_path` - Source Safetensors / Orbax checkpoint path.
    /// * `file_offset_bytes` - Byte offset inside `file_path`.
    /// * `strict_p2p` - When `true`, rejects non-P2P topologies/filesystems with [`LibTpuError::P2pDmaBufTransferError`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `device_id` is invalid, HBM allocation fails, or P2P/NUMA file ingest fails.
    pub fn load_buffer_from_file_p2p(
        &self,
        device_id: DeviceId,
        shape: Shape,
        file_path: &std::path::Path,
        file_offset_bytes: u64,
        strict_p2p: bool,
    ) -> LibTpuResult<(PjrtCoreBuffer, crate::hal::P2pTransferReport)> {
        let dev = self.lookup_device(device_id)?;
        let on_dev_size = shape.on_device_byte_size();
        let unpadded = shape.unpadded_byte_size().0;
        let addr =
            self.hal
                .allocate_device_memory(device_id, MemoryKind::DeviceHbm, on_dev_size)?;
        let report = match self.hal.load_file_slice_to_device_p2p(
            device_id,
            addr,
            file_path,
            file_offset_bytes,
            unpadded,
            strict_p2p,
        ) {
            Ok(rep) => rep,
            Err(err) => {
                let _ = self.hal.deallocate_device_memory(device_id, addr);
                return Err(err);
            }
        };
        let mut buf = PjrtCoreBuffer::new(
            device_id,
            dev.default_memory_id,
            shape,
            addr,
            Arc::clone(&self.hal),
        );
        buf.host_pin_mode = if report.used_zero_copy_p2p {
            crate::types::HostBufferPinMode::ZeroCopyBorrowed
        } else {
            crate::types::HostBufferPinMode::ParallelHugepagePinned
        };
        Ok((buf, report))
    }

    /// Parses only the `8`-byte little-endian header of `file_path` and streams `tensor_name`
    /// directly into single-device or multi-chip sharded (`ReplicatedAllChips`, `RowShardedAxis0`,
    /// `ColumnShardedAxis1`) [`PjrtCoreBuffer`] handles with zero intermediate host tensor copies.
    ///
    /// # Arguments
    ///
    /// * `file_path` - Source `.safetensors` checkpoint shard path.
    /// * `tensor_name` - Target tensor identifier inside the `.safetensors` JSON header.
    /// * `target_devices` - Non-empty ordered slice of target logical TPU [`DeviceId`]s.
    /// * `placement` - [`crate::types::CheckpointShardPlacementSpec`] sharding policy.
    /// * `strict_p2p` - When `true`, rejects non-P2P topologies instead of NUMA hugepage fallback.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::SafetensorsCheckpointFormatError`] on malformed/corrupt checkpoint
    /// headers or incompatible shard geometries, [`LibTpuError::DeviceNotFound`] on unknown device
    /// IDs, or [`LibTpuError::P2pDmaBufTransferError`] if `strict_p2p` cannot be satisfied.
    pub fn load_safetensors_sharded_p2p(
        &self,
        file_path: &std::path::Path,
        tensor_name: &str,
        target_devices: &[DeviceId],
        placement: crate::types::CheckpointShardPlacementSpec,
        strict_p2p: bool,
    ) -> LibTpuResult<Vec<PjrtCoreBuffer>> {
        use crate::hal::SafetensorsP2pLoaderPort as _;
        let parser = crate::hal::SafetensorsHeaderParser;
        let manifest = parser.parse_safetensors_manifest(file_path)?;
        let plans = parser.plan_sharded_tensor_slices(
            file_path,
            &manifest,
            tensor_name,
            target_devices,
            placement,
        )?;
        self.execute_sharded_p2p_slice_plans(file_path, plans, strict_p2p)
    }

    /// Streams an `Orbax` (`OCDBT` B-tree + Zarr v3) array directly into replicated or sharded
    /// multi-chip [`PjrtCoreBuffer`] handles via BAR2 P2P (`Phase 2` §5.3).
    ///
    /// # Arguments
    ///
    /// * `manifest_path` - Path to the `Orbax` `.ocdbt` checkpoint shard.
    /// * `array_key` - Zarr v3 array key inside `manifest_path`.
    /// * `target_devices` - Ordered target [`DeviceId`] list.
    /// * `placement` - [`crate::types::CheckpointShardPlacementSpec`] sharding policy.
    /// * `strict_p2p` - Reject non-P2P topologies when `true`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::OrbaxOcdbtCheckpointFormatError`] on malformed OCDBT headers or
    /// incompatible shard geometries, [`LibTpuError::DeviceNotFound`] on unknown device IDs, or
    /// [`LibTpuError::P2pDmaBufTransferError`] if `strict_p2p` cannot be satisfied.
    pub fn load_orbax_ocdbt_sharded_p2p(
        &self,
        manifest_path: &std::path::Path,
        array_key: &str,
        target_devices: &[DeviceId],
        placement: crate::types::CheckpointShardPlacementSpec,
        strict_p2p: bool,
    ) -> LibTpuResult<Vec<PjrtCoreBuffer>> {
        use crate::hal::OrbaxOcdbtP2pLoaderPort as _;
        let parser = crate::hal::OrbaxOcdbtHeaderParser;
        let manifest = parser.parse_orbax_ocdbt_manifest(manifest_path)?;
        let plans = parser.plan_sharded_orbax_slices(
            manifest_path,
            &manifest,
            array_key,
            target_devices,
            placement,
        )?;
        self.execute_sharded_p2p_slice_plans(manifest_path, plans, strict_p2p)
    }

    /// Executes pre-planned contiguous or column-strided BAR2 P2P checkpoint slice transfers.
    ///
    /// # Arguments
    ///
    /// * `file_path` - Backing `.safetensors` or `.ocdbt` shard file path.
    /// * `plans` - Per-chip [`crate::hal::SafetensorsShardSlicePlan`] descriptors.
    /// * `strict_p2p` - Reject non-P2P topologies when `true`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if device lookup, HBM allocation, or P2P slice streaming fails.
    fn execute_sharded_p2p_slice_plans(
        &self,
        file_path: &std::path::Path,
        plans: Vec<crate::hal::SafetensorsShardSlicePlan>,
        strict_p2p: bool,
    ) -> LibTpuResult<Vec<PjrtCoreBuffer>> {
        let mut buffers = Vec::with_capacity(plans.len());
        for plan in plans {
            if let Some((file_off, _byte_len)) = plan.contiguous_file_slice {
                let (buf, _) = self.load_buffer_from_file_p2p(
                    plan.device_id,
                    plan.shard_shape,
                    file_path,
                    file_off,
                    strict_p2p,
                )?;
                buffers.push(buf);
            } else {
                let (base_file_off, num_rows, full_row_bytes, col_byte_off) =
                    plan.column_strided_plan.unwrap_or((0, 0, 0, 0));
                let dev = self.lookup_device(plan.device_id)?;
                let on_dev_size = plan.shard_shape.on_device_byte_size();
                let shard_row_bytes = plan
                    .shard_shape
                    .unpadded_byte_size()
                    .0
                    .checked_div(num_rows)
                    .unwrap_or(0);
                let alloc_res = self.hal.allocate_device_memory(
                    plan.device_id,
                    MemoryKind::DeviceHbm,
                    on_dev_size,
                );
                let addr = alloc_res?;
                let mut used_zc = true;
                for row_idx in 0..num_rows {
                    let row_file_off = base_file_off
                        .saturating_add((row_idx * full_row_bytes + col_byte_off) as u64);
                    let row_dst =
                        DeviceAddress(addr.0.saturating_add((row_idx * shard_row_bytes) as u64));
                    match self.hal.load_file_slice_to_device_p2p(
                        plan.device_id,
                        row_dst,
                        file_path,
                        row_file_off,
                        shard_row_bytes,
                        strict_p2p,
                    ) {
                        Ok(rep) => {
                            used_zc &= rep.used_zero_copy_p2p;
                        }
                        Err(err) => {
                            let _ = self.hal.deallocate_device_memory(plan.device_id, addr);
                            return Err(err);
                        }
                    }
                }
                let mut buf = PjrtCoreBuffer::new(
                    plan.device_id,
                    dev.default_memory_id,
                    plan.shard_shape,
                    addr,
                    Arc::clone(&self.hal),
                );
                buf.host_pin_mode = if used_zc && num_rows > 0 {
                    crate::types::HostBufferPinMode::ZeroCopyBorrowed
                } else {
                    crate::types::HostBufferPinMode::ParallelHugepagePinned
                };
                buffers.push(buf);
            }
        }
        Ok(buffers)
    }

    /// Resolves the ordered addressable [`DeviceId`] list for a compiled [`CompiledProgram`]
    /// from its serialized `CompileOptionsProto` (`device_assignment`, `device_ordinal`,
    /// `num_replicas`, `num_partitions`).
    ///
    /// # Arguments
    ///
    /// * `program` - Compiled program metadata.
    /// * `compile_options` - Raw serialized `CompileOptionsProto` bytes.
    fn resolve_executable_addressable_devices(
        &self,
        program: &CompiledProgram,
        compile_options: &[u8],
    ) -> Vec<DeviceId> {
        let all_addr: Vec<DeviceId> = self
            .addressable_device_indices
            .iter()
            .filter_map(|&idx| self.devices.get(idx).map(|d| d.description.spec.device_id))
            .collect();
        let Ok(parsed) = crate::proto::CompileOptionsProto::decode_or_empty(compile_options) else {
            return all_addr;
        };
        let Some(eb) = parsed.executable_build_options.as_ref() else {
            return all_addr;
        };
        if let Some(da) = eb.device_assignment.as_ref() {
            let rep_cnt = usize::try_from(da.replica_count).unwrap_or(0);
            if rep_cnt > 0 && !da.computation_devices.is_empty() {
                let mut assigned =
                    Vec::with_capacity(rep_cnt.saturating_mul(da.computation_devices.len()));
                for r in 0..rep_cnt {
                    for comp in &da.computation_devices {
                        if let Some(&raw_id) = comp.replica_device_ids.get(r) {
                            if let Ok(uid) = u32::try_from(raw_id) {
                                let did = DeviceId(uid);
                                if all_addr.contains(&did) {
                                    assigned.push(did);
                                }
                            }
                        }
                    }
                }
                if !assigned.is_empty() {
                    return assigned;
                }
            }
        }
        if eb.num_replicas > 0 || eb.num_partitions > 0 {
            let total = program
                .num_replicas
                .max(1)
                .saturating_mul(program.num_partitions.max(1));
            let start_ord = usize::try_from(eb.device_ordinal.max(0)).unwrap_or(0);
            let selected: Vec<DeviceId> = all_addr
                .iter()
                .copied()
                .skip(start_ord)
                .take(total)
                .collect();
            if !selected.is_empty() {
                return selected;
            }
        }
        all_addr
    }

    /// Compiles and loads an HLO or `StableHLO` program (`PJRT_Client_Compile`).
    ///
    /// # Arguments
    ///
    /// * `format` - Program format (`"mlir"`, `"hlo"`, or `"hlo_with_config"`).
    /// * `code` - Raw program bytes.
    /// * `compile_options` - Raw serialized `CompileOptionsProto` bytes.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::CompilationFailed`] if compilation fails.
    pub fn compile_and_load(
        &self,
        format: &str,
        code: &[u8],
        compile_options: &[u8],
    ) -> LibTpuResult<PjrtCoreLoadedExecutable> {
        let mut program = CompiledProgram::compile(format, code, compile_options)?;
        if program.mosaic_metadata.compilation_target.is_empty() {
            program.mosaic_metadata.compilation_target =
                String::from(self.topology.spec.generation.short_name());
        }
        let addr_devs = self.resolve_executable_addressable_devices(&program, compile_options);
        let executable = PjrtCoreExecutable::new(program);
        Ok(PjrtCoreLoadedExecutable::new(
            executable,
            addr_devs,
            Arc::clone(&self.hal),
        ))
    }

    /// Deserializes and loads a previously serialized executable (`PJRT_Executable_DeserializeAndLoad`).
    ///
    /// # Arguments
    ///
    /// * `serialized` - Bytes produced by [`CompiledProgram::serialize`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::DeserializationFailed`] if `serialized` is invalid.
    pub fn deserialize_and_load(
        &self,
        serialized: &[u8],
    ) -> LibTpuResult<PjrtCoreLoadedExecutable> {
        let program = CompiledProgram::deserialize(serialized)?;
        let addr_devs =
            self.resolve_executable_addressable_devices(&program, &program.compile_options_bytes);
        let executable = PjrtCoreExecutable::new(program);
        Ok(PjrtCoreLoadedExecutable::new(
            executable,
            addr_devs,
            Arc::clone(&self.hal),
        ))
    }

    /// Registers a host memory region for zero-copy DMA (`PJRT_Client_DmaMap`).
    ///
    /// # Arguments
    ///
    /// * `base_addr` - Host pointer address.
    /// * `size` - Size in bytes (`> 0`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `base_addr == 0` or `size == 0`.
    pub fn dma_map(&self, base_addr: u64, size: usize) -> LibTpuResult<()> {
        if base_addr == 0 || size == 0 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "dma_map",
                reason: String::from("DMA map address and size must be non-zero"),
            });
        }
        self.dma_mappings.lock().push((base_addr, size));
        Ok(())
    }

    /// Unregisters a previously DMA-mapped host memory region (`PJRT_Client_DmaUnmap`).
    ///
    /// # Arguments
    ///
    /// * `base_addr` - Host pointer address previously passed to [`PjrtCoreClient::dma_map`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `base_addr` is not currently mapped.
    pub fn dma_unmap(&self, base_addr: u64) -> LibTpuResult<()> {
        let mut guard = self.dma_mappings.lock();
        let mut found_pos = None;
        for (idx, &(addr, _)) in guard.iter().enumerate() {
            if addr == base_addr {
                found_pos = Some(idx);
                break;
            }
        }
        let Some(pos) = found_pos else {
            return Err(LibTpuError::InvalidArgument {
                parameter: "base_addr",
                reason: format!("DMA mapping {base_addr:#x} not found"),
            });
        };
        guard.remove(pos);
        drop(guard);
        Ok(())
    }

    /// Queries HBM memory statistics for `device_id` (`PJRT_Device_MemoryStats`).
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical TPU device.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::DeviceNotFound`] if `device_id` is invalid.
    pub fn device_memory_stats(&self, device_id: DeviceId) -> LibTpuResult<DeviceMemoryStats> {
        self.hal.memory_stats(device_id)
    }

    /// Stores a key-value entry in the client's distributed topology coordination store.
    ///
    /// # Arguments
    ///
    /// * `key` - Coordination key string.
    /// * `value` - Serialized protobuf payload bytes.
    pub fn kv_put(&self, key: &str, value: Vec<u8>) {
        self.distributed_kv.lock().insert(String::from(key), value);
    }

    /// Retrieves a key-value entry from the client's distributed topology coordination store.
    ///
    /// # Arguments
    ///
    /// * `key` - Coordination key string.
    #[must_use]
    pub fn kv_get(&self, key: &str) -> Option<Vec<u8>> {
        self.distributed_kv.lock().get(key).cloned()
    }

    /// Builds a wire-compatible [`crate::proto::LocalTopologyProto`] (`xla/pjrt/distributed/protocol.proto`)
    /// describing all addressable local TPU devices managed by this host process.
    #[must_use]
    pub fn build_local_topology_proto(&self) -> crate::proto::LocalTopologyProto {
        let devices = self
            .addressable_device_indices
            .iter()
            .filter_map(|&idx| self.devices.get(idx))
            .map(|dev| {
                let spec = &dev.description.spec;
                let hbm_limit = i64::try_from(spec.generation.hbm_capacity_bytes().0).unwrap_or(0);
                crate::proto::DistributedDeviceProto {
                    local_device_ordinal: spec.local_hardware_id.0,
                    name: format!("TPU:{}", spec.device_id.0),
                    vendor: String::from("Google"),
                    global_device_id: i32::try_from(spec.device_id.0).unwrap_or(0),
                    partition_index: spec.process_index.0,
                    compute_capability: spec.generation.to_string(),
                    core_count: i32::try_from(spec.generation.logical_devices_per_chip())
                        .unwrap_or(1),
                    device_kind: dev.description.kind_str.clone(),
                    to_string: dev.description.to_string_val.clone(),
                    debug_string: dev.description.debug_string.clone(),
                    fabric_uuid: format!("tpu_slice/{}", spec.process_index.0),
                    shared_memory_per_block_optin: 0,
                    numa_node: 0,
                    device_memory_bytes_limit: hbm_limit,
                }
            })
            .collect();
        crate::proto::LocalTopologyProto {
            process_id: self.process_index.0,
            boot_id: format!("boot-{}", self.process_index.0),
            devices,
            partition_index: self.process_index.0,
            network_nodes: vec![
                String::from("spine-0"),
                format!("rack-{}", self.process_index.0),
            ],
        }
    }

    /// Performs a distributed multi-host topology exchange (`xla.LocalTopologyProto` -> `xla.GlobalTopologyProto`),
    /// publishing this process's local topology into `kv_store`, aggregating all `num_nodes` host topologies,
    /// assigning deterministic global device IDs (`0..total_devices`), and storing `"global_topology"`.
    ///
    /// # Arguments
    ///
    /// * `num_nodes` - Total number of participating host processes (`>= 1`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::ProtobufDecodeError`] if any stored `LocalTopologyProto` is malformed.
    pub fn exchange_global_topology_proto(
        &self,
        num_nodes: usize,
    ) -> LibTpuResult<crate::proto::GlobalTopologyProto> {
        let local_proto = self.build_local_topology_proto();
        let local_key = format!("local_topology/{}", self.process_index.0);
        self.kv_put(&local_key, local_proto.encode());

        let total_nodes = num_nodes.max(1);
        let mut processes = Vec::with_capacity(total_nodes);
        let mut next_global_id: i32 = 0;

        for node_idx in 0..total_nodes {
            let key = format!("local_topology/{node_idx}");
            let mut proc_topo = if let Some(raw) = self.kv_get(&key) {
                crate::proto::LocalTopologyProto::decode(&raw)?
            } else {
                let mut synthesized = local_proto.clone();
                let pid = i32::try_from(node_idx).unwrap_or(0);
                synthesized.process_id = pid;
                synthesized.partition_index = pid;
                synthesized.boot_id = format!("boot-{pid}");
                synthesized
            };
            for dev in &mut proc_topo.devices {
                dev.global_device_id = next_global_id;
                dev.partition_index = proc_topo.partition_index;
                next_global_id = next_global_id.saturating_add(1);
            }
            processes.push(proc_topo);
        }

        let global = crate::proto::GlobalTopologyProto { processes };
        self.kv_put("global_topology", global.encode());
        Ok(global)
    }
}

#[cfg(test)]
#[allow(clippy::cognitive_complexity, clippy::too_many_lines)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    #[derive(Debug)]
    struct FailingTopologyHal;

    impl TpuHal for FailingTopologyHal {
        fn discover_topology(&self) -> LibTpuResult<TopologySpec> {
            Err(LibTpuError::DeviceNotFound { device_id: 0 })
        }
        fn allocate_device_memory(
            &self,
            d: DeviceId,
            _k: MemoryKind,
            _s: ByteSize,
        ) -> LibTpuResult<DeviceAddress> {
            Err(LibTpuError::DeviceNotFound { device_id: d.0 })
        }
        fn deallocate_device_memory(&self, d: DeviceId, _a: DeviceAddress) -> LibTpuResult<()> {
            Err(LibTpuError::DeviceNotFound { device_id: d.0 })
        }
        fn write_device_memory(
            &self,
            d: DeviceId,
            _a: DeviceAddress,
            _b: &[u8],
        ) -> LibTpuResult<()> {
            Err(LibTpuError::DeviceNotFound { device_id: d.0 })
        }
        fn read_device_memory(
            &self,
            d: DeviceId,
            _a: DeviceAddress,
            _o: &mut [u8],
        ) -> LibTpuResult<()> {
            Err(LibTpuError::DeviceNotFound { device_id: d.0 })
        }
        fn copy_device_to_device(
            &self,
            d: DeviceId,
            _sa: DeviceAddress,
            _dd: DeviceId,
            _da: DeviceAddress,
            _s: ByteSize,
        ) -> LibTpuResult<()> {
            Err(LibTpuError::DeviceNotFound { device_id: d.0 })
        }
        fn execute_program(
            &self,
            d: DeviceId,
            _p: &CompiledProgram,
            _i: &[DeviceAddress],
            _o: &[DeviceAddress],
        ) -> LibTpuResult<()> {
            Err(LibTpuError::DeviceNotFound { device_id: d.0 })
        }
        fn memory_stats(&self, d: DeviceId) -> LibTpuResult<DeviceMemoryStats> {
            Err(LibTpuError::DeviceNotFound { device_id: d.0 })
        }
        fn clear_memory_stats(&self, d: DeviceId) -> LibTpuResult<()> {
            Err(LibTpuError::DeviceNotFound { device_id: d.0 })
        }
        fn poison_device(&self, d: DeviceId, _r: String) -> LibTpuResult<()> {
            Err(LibTpuError::DeviceNotFound { device_id: d.0 })
        }
    }

    #[test]
    fn test_pjrt_events_and_stream() {
        let fhal = FailingTopologyHal;
        assert!(fhal.discover_topology().is_err());
        assert!(
            fhal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(1))
                .is_err()
        );
        assert!(
            fhal.deallocate_device_memory(DeviceId(0), DeviceAddress(0))
                .is_err()
        );
        assert!(
            fhal.write_device_memory(DeviceId(0), DeviceAddress(0), &[])
                .is_err()
        );
        assert!(
            fhal.read_device_memory(DeviceId(0), DeviceAddress(0), &mut [])
                .is_err()
        );
        assert!(
            fhal.copy_device_to_device(
                DeviceId(0),
                DeviceAddress(0),
                DeviceId(0),
                DeviceAddress(0),
                ByteSize(1)
            )
            .is_err()
        );
        if let Ok(p) = CompiledProgram::compile("mlir", b"return", b"") {
            assert!(fhal.execute_program(DeviceId(0), &p, &[], &[]).is_err());
        }
        assert!(fhal.memory_stats(DeviceId(0)).is_err());
        assert!(fhal.clear_memory_stats(DeviceId(0)).is_err());
        assert!(fhal.poison_device(DeviceId(0), String::new()).is_err());
        assert!(PjrtCoreClient::new(Arc::new(FailingTopologyHal), ProcessIndex(0)).is_err());
        let ev_ok = PjrtCoreEvent::ready_ok();
        assert!(ev_ok.is_ready());
        assert!(ev_ok.get_error().is_none());
        let imm_flag = Arc::new(AtomicBool::new(false));
        let imm_clone = Arc::clone(&imm_flag);
        ev_ok.on_ready(move |err| {
            if err.is_none() {
                imm_clone.store(true, Ordering::Release);
            }
        });
        assert!(imm_flag.load(Ordering::Acquire));
        assert!(ev_ok.await_ready().is_ok());
        assert_ne!(format!("{ev_ok:?}"), "");

        let ev_pend = PjrtCoreEvent::pending();
        assert!(!ev_pend.is_ready());
        let def_flag = Arc::new(AtomicBool::new(false));
        let def_clone = Arc::clone(&def_flag);
        ev_pend.on_ready(move |err| {
            if err.is_some() {
                def_clone.store(true, Ordering::Release);
            }
        });
        assert!(!def_flag.load(Ordering::Acquire));
        ev_pend.set(Some(LibTpuError::ProfilerNotActive));
        assert!(def_flag.load(Ordering::Acquire));
        assert!(ev_pend.is_ready());
        assert!(ev_pend.get_error().is_some());
        assert!(ev_pend.await_ready().is_err());

        let stream = PjrtCoreCopyToDeviceStream::new(256, 128);
        assert_ne!(format!("{stream:?}"), "");
        assert_eq!(stream.current_bytes(), 0);
        assert!(stream.add_chunk(-1).is_err());
        assert!(stream.add_chunk(512).is_err());
        assert!(stream.add_chunk_data(&vec![1_u8; 512]).is_err());
        assert!(stream.add_chunk_data(&[7_u8; 128]).is_ok());
        assert_eq!(stream.current_bytes(), 128);
        assert_eq!(stream.staged_data().len(), 128);
        assert!(stream.add_chunk(128).is_ok());
        assert_eq!(stream.current_bytes(), 256);
    }

    #[test]
    fn test_pjrt_client_buffers_compile_execute_and_dma() {
        let cfg = TpuInitConfig {
            host_bounds: crate::types::ChipCoordinates::new(2, 1, 1),
            chips_per_host_bounds: crate::types::ChipCoordinates::new(1, 1, 1),
            ..TpuInitConfig::default()
        };

        let _sim_client = PjrtCoreClient::from_simulated(&cfg);
        let mut sim_mode_cfg = cfg.clone();
        sim_mode_cfg
            .extra_flags
            .insert(String::from("--tpu_driver_mode"), String::from("simulated"));
        let _sim_mode_client = PjrtCoreClient::from_config(&sim_mode_cfg);
        if let Ok(client) = PjrtCoreClient::with_simulated_hal(&cfg) {
            assert_ne!(format!("{client:?}"), "");
            assert_ne!(format!("{:?}", client.topology), "");
            assert_ne!(format!("{:?}", client.devices), "");
            assert_ne!(format!("{:?}", client.memories), "");

            let topo_bytes = client.topology.serialize();
            assert!(PjrtCoreTopology::deserialize(&topo_bytes).is_ok());
            assert!(PjrtCoreTopology::deserialize(b"LTPUTOPO:gen=5").is_ok());
            for ver in [2, 3, 4, 5, 6, 7, 8] {
                let p_topo = crate::proto::TpuTopologyArgsProto {
                    version: Some(ver),
                    chips_per_host_bounds: if ver == 3 {
                        None
                    } else {
                        Some(crate::proto::TpuDimensionsProto {
                            x: 1,
                            y: 1,
                            z: 1,
                            w: 1,
                        })
                    },
                    host_bounds: if ver % 2 == 0 {
                        Some(crate::proto::TpuDimensionsProto {
                            x: 1,
                            y: 1,
                            z: 1,
                            w: 1,
                        })
                    } else {
                        None
                    },
                    variant: if ver == 2 {
                        None
                    } else {
                        Some(String::from("custom_ver"))
                    },
                    ..crate::proto::TpuTopologyArgsProto::default()
                };
                assert!(
                    PjrtCoreTopology::deserialize(&crate::proto::ProtoSchemaMessage::encode_proto(
                        &p_topo
                    ))
                    .is_ok()
                );
            }
            let zero_ver_topo = crate::proto::TpuTopologyArgsProto {
                version: Some(0),
                ..crate::proto::TpuTopologyArgsProto::default()
            };
            assert!(
                PjrtCoreTopology::deserialize(&crate::proto::ProtoSchemaMessage::encode_proto(
                    &zero_ver_topo
                ))
                .is_err()
            );
            assert!(PjrtCoreTopology::deserialize(&[0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x7F]).is_err());

            assert!(client.lookup_device(DeviceId(0)).is_ok());
            assert!(client.lookup_device(DeviceId(99)).is_err());
            assert!(client.lookup_addressable_device(0).is_ok());
            assert!(client.lookup_addressable_device(99).is_err());

            assert_eq!(
                client.default_device_assignment(1, 2).ok(),
                Some(vec![0, 1])
            );
            assert!(client.default_device_assignment(0, 1).is_err());
            assert!(client.default_device_assignment(10, 10).is_err());

            if let Ok(shape) = Shape::new(ElementType::F32, vec![4], None, None) {
                let mut host_in0 = Vec::new();
                let mut host_in1 = Vec::new();
                for f in [1.0_f32, 2.0, 3.0, 4.0] {
                    host_in0.extend_from_slice(&f.to_le_bytes());
                }
                for f in [10.0_f32, 20.0, 30.0, 40.0] {
                    host_in1.extend_from_slice(&f.to_le_bytes());
                }

                let buf0_res = client.buffer_from_host(DeviceId(0), shape.clone(), &host_in0);
                let buf1_res = client.buffer_from_host(DeviceId(0), shape.clone(), &host_in1);
                let empty_buf_res = client.buffer_from_host(DeviceId(0), shape.clone(), &[]);
                assert!(
                    client
                        .buffer_from_host(DeviceId(99), shape.clone(), &[])
                        .is_err()
                );
                assert!(
                    client
                        .buffer_from_host(DeviceId(0), shape.clone(), &vec![0_u8; 4096])
                        .is_err()
                );
                if let (Ok(buf0), Ok(buf1), Ok(empty_buf)) = (&buf0_res, &buf1_res, &empty_buf_res)
                {
                    assert_ne!(format!("{buf0:?}"), "");
                    let flush_stream = PjrtCoreCopyToDeviceStream::new(16, 16);
                    assert!(flush_stream.flush_to_buffer(buf0).is_ok());
                    assert!(flush_stream.add_chunk_data(&host_in0).is_ok());
                    assert!(flush_stream.flush_to_buffer(buf0).is_ok());
                    assert_eq!(buf0.inc_external_ref(), 2);
                    assert_eq!(buf0.dec_external_ref(), 1);

                    let copied_res = buf0.copy_to_device(DeviceId(0), MemorySpaceId(0));
                    assert!(copied_res.is_ok());
                    assert!(buf0.copy_to_device(DeviceId(99), MemorySpaceId(0)).is_err());
                    assert!(buf0.ready_error().is_none());
                    assert!(buf0.ready_event().get_error().is_none());
                    assert!(buf1.fulfill_from(buf0).is_ok());
                    assert!(buf1.fulfill_from(buf0).is_err());
                    let ev_fail = PjrtCoreEvent::pending();
                    ev_fail.fail_with_reason(String::from("ev_failed"));
                    assert!(ev_fail.await_ready().is_err());
                    buf0.set_error(LibTpuError::ProfilerNotActive);
                    assert!(buf0.ready_error().is_some());
                    assert!(buf0.ready_event().get_error().is_some());
                    let bitcast_res = buf0.bitcast(ElementType::S32, vec![4]);
                    assert!(bitcast_res.is_ok());
                    assert!(buf0.bitcast(ElementType::Invalid, vec![4]).is_err());

                    let bad_dev_buf = PjrtCoreBuffer::new(
                        DeviceId(99),
                        MemorySpaceId(0),
                        shape.clone(),
                        DeviceAddress(0x1000),
                        Arc::clone(&client.hal),
                    );
                    assert!(bad_dev_buf.bitcast(ElementType::S32, vec![4]).is_err());

                    if let Ok(hs) =
                        Shape::new(ElementType::F32, vec![1024 * 1024 * 1024 * 32], None, None)
                    {
                        assert!(client.buffer_from_host(DeviceId(0), hs, &[]).is_err());
                    }

                    let bad_addr_buf = PjrtCoreBuffer::new(
                        DeviceId(0),
                        MemorySpaceId(0),
                        shape.clone(),
                        DeviceAddress(0xdead_beef),
                        Arc::clone(&client.hal),
                    );
                    assert!(bad_addr_buf.to_host_bytes().is_err());
                    assert!(
                        bad_addr_buf
                            .copy_to_device(DeviceId(0), MemorySpaceId(0))
                            .is_err()
                    );
                    assert!(bad_addr_buf.bitcast(ElementType::S32, vec![4]).is_err());
                    assert!(bad_addr_buf.delete().is_err());

                    let loaded_res =
                        client.compile_and_load("mlir", b"module @add { stablehlo.add }", b"");
                    assert!(loaded_res.is_ok());
                    assert!(client.compile_and_load("bad_fmt", b"code", b"").is_err());
                    assert!(
                        client
                            .compile_and_load(
                                "mlir",
                                b"return",
                                &[0xff, 0xff, 0xff, 0xff, 0xff, 0x7f]
                            )
                            .is_err()
                    );
                    if let Ok(loaded) = loaded_res {
                        assert_ne!(format!("{loaded:?}"), "");
                        assert_ne!(format!("{:?}", loaded.executable), "");
                        let _ = loaded.executable.cost_analysis();
                        let _ = loaded.executable.compiled_memory_stats();

                        let serialized_exec = loaded.executable.program.serialize();
                        assert!(client.deserialize_and_load(&serialized_exec).is_ok());
                        assert!(client.deserialize_and_load(b"bad").is_err());

                        let outs_res =
                            loaded.execute_on_device(DeviceId(0), MemorySpaceId(0), &[buf0, buf1]);
                        assert!(outs_res.is_ok());
                        if let Ok(outs) = outs_res
                            && let Some(out0) = outs.first()
                        {
                            let host_out = out0.to_host_bytes();
                            assert!(host_out.is_ok());
                        }
                        let all_outs = loaded
                            .execute_all_devices(MemorySpaceId(0), &[&[buf0, buf1], &[buf0, buf1]]);
                        assert!(all_outs.is_ok());
                        if let Ok(spmd_buf) =
                            client.buffer_from_host(DeviceId(0), shape.clone(), &host_in0)
                            && let Ok(spmd_buf1) =
                                client.buffer_from_host(DeviceId(1), shape.clone(), &host_in1)
                            && let Ok(spmd_loaded) =
                                client.compile_and_load("mlir", b"module @spmd { all_reduce }", b"")
                        {
                            let spmd_outs = spmd_loaded.execute_all_devices(
                                MemorySpaceId(0),
                                &[&[&spmd_buf], &[&spmd_buf1]],
                            );
                            assert!(spmd_outs.is_ok());
                        }
                        assert!(
                            loaded
                                .execute_on_device(DeviceId(99), MemorySpaceId(0), &[buf0, buf1])
                                .is_err()
                        );
                        assert!(
                            loaded
                                .execute_on_device(DeviceId(0), MemorySpaceId(0), &[buf0])
                                .is_err()
                        );

                        assert!(empty_buf.delete().is_ok());
                        assert!(empty_buf.delete().is_ok());
                        assert!(empty_buf.is_deleted());
                        let del_stream = PjrtCoreCopyToDeviceStream::new(16, 16);
                        assert!(del_stream.flush_to_buffer(empty_buf).is_err());
                        assert!(empty_buf.fulfill_from(buf0).is_err());
                        assert!(buf0.fulfill_from(empty_buf).is_err());
                        assert!(empty_buf.to_host_bytes().is_err());
                        assert!(
                            empty_buf
                                .copy_to_device(DeviceId(0), MemorySpaceId(0))
                                .is_err()
                        );
                        assert!(empty_buf.bitcast(ElementType::S32, vec![4]).is_err());
                        assert!(
                            loaded
                                .execute_on_device(
                                    DeviceId(0),
                                    MemorySpaceId(0),
                                    &[empty_buf, buf1]
                                )
                                .is_err()
                        );

                        loaded.delete();
                        assert!(loaded.is_deleted());
                        assert!(
                            loaded
                                .execute_on_device(DeviceId(0), MemorySpaceId(0), &[buf0, buf1])
                                .is_err()
                        );
                    }
                }

                let mgr_res = PjrtCoreAsyncTransferManager::create(
                    DeviceId(0),
                    MemorySpaceId(0),
                    vec![shape.clone()],
                    &client.hal,
                );
                assert!(mgr_res.is_ok());
                assert!(
                    PjrtCoreAsyncTransferManager::create(
                        DeviceId(99),
                        MemorySpaceId(0),
                        vec![shape],
                        &client.hal,
                    )
                    .is_err()
                );
                if let Ok(mgr) = mgr_res {
                    assert_ne!(format!("{mgr:?}"), "");
                    assert!(mgr.transfer_data(0, &host_in0).is_ok());
                    assert!(mgr.transfer_data(99, &host_in0).is_err());
                    assert!(mgr.transfer_literal(0, &host_in0).is_ok());
                    assert!(mgr.transfer_literal(99, &host_in0).is_err());
                    assert!(mgr.retrieve_buffer(0).is_ok());
                    assert!(mgr.retrieve_buffer(99).is_err());
                    mgr.set_buffer_error(0, LibTpuError::ProfilerNotActive);
                    mgr.set_buffer_error(99, LibTpuError::ProfilerNotActive);
                    mgr.add_metadata(vec![(String::from("k"), String::from("v"))]);
                }
            }

            assert!(client.dma_map(0, 1024).is_err());
            assert!(client.dma_map(0x2000, 0).is_err());
            assert!(client.dma_map(0x2000, 4096).is_ok());
            assert!(client.dma_unmap(0x9999).is_err());
            assert!(client.dma_unmap(0x2000).is_ok());
            assert!(client.device_memory_stats(DeviceId(0)).is_ok());
            let proc_rec = ProcessInfoRecord {
                process_id: 0,
                incarnation_id: 42,
                state: 1,
                error_code: 0,
                error_message: String::from("ok"),
            };
            assert_ne!(format!("{proc_rec:?}"), "");
            client.update_global_process_info(vec![proc_rec.clone()]);
            assert_eq!(client.global_process_infos(), vec![proc_rec]);

            let local_topo = client.build_local_topology_proto();
            assert_eq!(local_topo.process_id, 0);
            assert_ne!(
                local_topo.devices,
                [] as [crate::proto::DistributedDeviceProto; 0]
            );
            if let Ok(global_topo) = client.exchange_global_topology_proto(2) {
                assert_eq!(global_topo.processes.len(), 2);
                assert!(client.kv_get("global_topology").is_some());
            }
            client.kv_put("local_topology/1", vec![0x80]);
            assert!(client.exchange_global_topology_proto(2).is_err());

            // Cover execute_on_device_with_host_io, execute_all_devices, and resolve_executable_addressable_devices
            {
                use crate::proto::ProtoSchemaMessage as _;
                use crate::types::MemoryLayout;
                let mut multi_cfg = TpuInitConfig::default();
                let _ = multi_cfg.apply_init_args("--xla_tpu_chips_per_host_bounds=2,1,1");
                let multi_client = PjrtCoreClient::from_config(&multi_cfg);
                assert!(multi_client.addressable_device_indices.len() >= 2);

                if let Ok(base_prog) = CompiledProgram::compile("mlir", b"add_f32", b"") {
                    assert_eq!(
                        multi_client
                            .resolve_executable_addressable_devices(&base_prog, &[0xFF, 0xFF, 0xFF])
                            .len(),
                        multi_client.addressable_device_indices.len()
                    );
                    assert_eq!(
                        multi_client
                            .resolve_executable_addressable_devices(&base_prog, b"")
                            .len(),
                        multi_client.addressable_device_indices.len()
                    );
                    let empty_da_opts = crate::proto::CompileOptionsProto {
                        executable_build_options: Some(crate::proto::ExecutableBuildOptionsProto {
                            device_assignment: Some(crate::proto::DeviceAssignmentProto {
                                replica_count: 2,
                                computation_count: 1,
                                computation_devices: Vec::new(),
                            }),
                            ..crate::proto::ExecutableBuildOptionsProto::default()
                        }),
                        ..crate::proto::CompileOptionsProto::default()
                    }
                    .encode_proto();
                    assert_eq!(
                        multi_client
                            .resolve_executable_addressable_devices(&base_prog, &empty_da_opts)
                            .len(),
                        multi_client.addressable_device_indices.len()
                    );
                    let no_da_parts_opts = crate::proto::CompileOptionsProto {
                        executable_build_options: Some(crate::proto::ExecutableBuildOptionsProto {
                            num_replicas: 0,
                            num_partitions: 2,
                            device_assignment: None,
                            ..crate::proto::ExecutableBuildOptionsProto::default()
                        }),
                        ..crate::proto::CompileOptionsProto::default()
                    }
                    .encode_proto();
                    assert_eq!(
                        multi_client
                            .resolve_executable_addressable_devices(&base_prog, &no_da_parts_opts)
                            .len(),
                        1
                    );
                    let zero_rep_da_opts = crate::proto::CompileOptionsProto {
                        executable_build_options: Some(crate::proto::ExecutableBuildOptionsProto {
                            device_assignment: Some(crate::proto::DeviceAssignmentProto {
                                replica_count: 0,
                                computation_count: 0,
                                computation_devices: Vec::new(),
                            }),
                            ..crate::proto::ExecutableBuildOptionsProto::default()
                        }),
                        ..crate::proto::CompileOptionsProto::default()
                    }
                    .encode_proto();
                    assert_eq!(
                        multi_client
                            .resolve_executable_addressable_devices(&base_prog, &zero_rep_da_opts)
                            .len(),
                        multi_client.addressable_device_indices.len()
                    );
                    let unmatched_da_opts = crate::proto::CompileOptionsProto {
                        executable_build_options: Some(crate::proto::ExecutableBuildOptionsProto {
                            num_replicas: 1,
                            num_partitions: 1,
                            device_ordinal: 1,
                            device_assignment: Some(crate::proto::DeviceAssignmentProto {
                                replica_count: 2,
                                computation_count: 1,
                                computation_devices: vec![crate::proto::ComputationDeviceProto {
                                    replica_device_ids: vec![-1, 9999],
                                }],
                            }),
                            ..crate::proto::ExecutableBuildOptionsProto::default()
                        }),
                        ..crate::proto::CompileOptionsProto::default()
                    }
                    .encode_proto();
                    assert_eq!(
                        multi_client
                            .resolve_executable_addressable_devices(&base_prog, &unmatched_da_opts),
                        vec![DeviceId(1)]
                    );
                    let oob_ord_opts = crate::proto::CompileOptionsProto {
                        executable_build_options: Some(crate::proto::ExecutableBuildOptionsProto {
                            num_replicas: 1,
                            num_partitions: 0,
                            device_ordinal: 999,
                            device_assignment: Some(crate::proto::DeviceAssignmentProto {
                                replica_count: 2,
                                computation_count: 1,
                                computation_devices: vec![crate::proto::ComputationDeviceProto {
                                    replica_device_ids: vec![9999],
                                }],
                            }),
                            ..crate::proto::ExecutableBuildOptionsProto::default()
                        }),
                        ..crate::proto::CompileOptionsProto::default()
                    }
                    .encode_proto();
                    assert_eq!(
                        multi_client
                            .resolve_executable_addressable_devices(&base_prog, &oob_ord_opts)
                            .len(),
                        multi_client.addressable_device_indices.len()
                    );
                    let matched_da_opts = crate::proto::CompileOptionsProto {
                        executable_build_options: Some(crate::proto::ExecutableBuildOptionsProto {
                            device_assignment: Some(crate::proto::DeviceAssignmentProto {
                                replica_count: 2,
                                computation_count: 1,
                                computation_devices: vec![crate::proto::ComputationDeviceProto {
                                    replica_device_ids: vec![0, 1],
                                }],
                            }),
                            ..crate::proto::ExecutableBuildOptionsProto::default()
                        }),
                        ..crate::proto::CompileOptionsProto::default()
                    }
                    .encode_proto();
                    assert_eq!(
                        multi_client
                            .resolve_executable_addressable_devices(&base_prog, &matched_da_opts),
                        vec![DeviceId(0), DeviceId(1)]
                    );

                    // 2. execute_on_device_with_host_io (including zero-sized output, Send/Recv errors, out-of-range output_slot, deleted input, deleted executable)
                    let host_io_mlir = br"module @hio {
                func.func @main(%arg0: tensor<4xf32>) -> (tensor<4xf32>, tensor<0xf32>) {
                    %t = stablehlo.send %arg0 {channel_id = 3} : (tensor<4xf32>) -> tensor<4xf32>
                    %r = stablehlo.recv %t {channel_id = 4} : (tensor<4xf32>) -> tensor<4xf32>
                    %s = stablehlo.add %arg0, %r : tensor<4xf32>
                    %z = stablehlo.constant dense<[]> : tensor<0xf32>
                    func.return %s, %z : tensor<4xf32>, tensor<0xf32>
                }
            }";
                    if let Ok(mut hio_exec) =
                        multi_client.compile_and_load("mlir", host_io_mlir, &matched_da_opts)
                    {
                        PjrtCoreLoadedExecutable::write_register_slot(&mut [], 0, Vec::new());
                        let zero_sh = Shape {
                            element_type: ElementType::F32,
                            dims: vec![0],
                            dynamic_dims: vec![false],
                            layout: MemoryLayout::default_tpu_tiled(1),
                        };
                        let mut h_prog = hio_exec.executable.program.clone();
                        h_prog.output_shapes.push(zero_sh);
                        if let Some(b0) = h_prog.instruction_bundles.first_mut() {
                            b0.output_slot = 999;
                        }
                        if let Some(b1) = h_prog.instruction_bundles.get_mut(1) {
                            b1.output_slot = 999;
                        }
                        h_prog.output_slots = vec![999];
                        hio_exec.executable = PjrtCoreExecutable::new(h_prog);

                        let f32_4 = Shape {
                            element_type: ElementType::F32,
                            dims: vec![4],
                            dynamic_dims: vec![false],
                            layout: MemoryLayout::default_tpu_tiled(1),
                        };
                        if let Ok(in_b0) =
                            multi_client.buffer_from_host(DeviceId(0), f32_4, &[0_u8; 16])
                        {
                            let ok_outs = hio_exec.execute_on_device_with_host_io(
                                DeviceId(0),
                                MemorySpaceId(0),
                                &[&in_b0],
                                |_ch, _bytes| Ok(()),
                                |_ch| Ok(vec![0_u8; 16]),
                            );
                            assert!(ok_outs.is_ok());
                            assert!(
                                hio_exec
                                    .execute_on_device_with_host_io(
                                        DeviceId(0),
                                        MemorySpaceId(0),
                                        &[&in_b0],
                                        |_ch, _bytes| Err(LibTpuError::ProfilerNotActive),
                                        |_ch| Ok(vec![0_u8; 16]),
                                    )
                                    .is_err()
                            );
                            assert!(
                                hio_exec
                                    .execute_on_device_with_host_io(
                                        DeviceId(0),
                                        MemorySpaceId(0),
                                        &[&in_b0],
                                        |_ch, _bytes| Ok(()),
                                        |_ch| Err(LibTpuError::ProfilerNotActive),
                                    )
                                    .is_err()
                            );
                            let _ = in_b0.delete();
                            assert!(
                                hio_exec
                                    .execute_on_device_with_host_io(
                                        DeviceId(0),
                                        MemorySpaceId(0),
                                        &[&in_b0],
                                        |_ch, _bytes| Ok(()),
                                        |_ch| Ok(vec![0_u8; 16]),
                                    )
                                    .is_err()
                            );
                        }
                        hio_exec.delete();
                        assert!(
                            hio_exec
                                .execute_on_device_with_host_io(
                                    DeviceId(0),
                                    MemorySpaceId(0),
                                    &[],
                                    |_ch, _bytes| Ok(()),
                                    |_ch| Ok(Vec::new()),
                                )
                                .is_err()
                        );
                        assert!(hio_exec.execute_all_devices(MemorySpaceId(0), &[]).is_err());
                    }

                    // 3. execute_all_devices (non-collective & collective across 2 devices, zero-sized output, out-of-range output_slot, deleted buffer)
                    let coll_mlir = br#"module @coll {
                func.func @main(%arg0: tensor<4xf32>) -> (tensor<4xf32>, tensor<0xf32>) {
                    %a = stablehlo.add %arg0, %arg0 : tensor<4xf32>
                    %g = "stablehlo.all_gather"(%a) {all_gather_dim = 0 : i64} : (tensor<4xf32>) -> tensor<4xf32>
                    %z = stablehlo.constant dense<[]> : tensor<0xf32>
                    func.return %g, %z : tensor<4xf32>, tensor<0xf32>
                }
            }"#;
                    if let Ok(non_coll_exec) =
                        multi_client.compile_and_load("mlir", b"add_f32", &matched_da_opts)
                        && let Ok(mut coll_exec) =
                            multi_client.compile_and_load("mlir", coll_mlir, &matched_da_opts)
                    {
                        let f32_4 = Shape {
                            element_type: ElementType::F32,
                            dims: vec![4],
                            dynamic_dims: vec![false],
                            layout: MemoryLayout::default_tpu_tiled(1),
                        };
                        if let (Ok(d0_buf), Ok(d1_buf)) = (
                            multi_client.buffer_from_host(DeviceId(0), f32_4.clone(), &[0_u8; 16]),
                            multi_client.buffer_from_host(DeviceId(1), f32_4, &[0_u8; 16]),
                        ) {
                            let s0 = [&d0_buf];
                            let s1 = [&d1_buf];
                            assert!(
                                non_coll_exec
                                    .execute_all_devices(MemorySpaceId(0), &[&s0, &s1])
                                    .is_ok()
                            );
                            assert!(
                                coll_exec
                                    .execute_all_devices(MemorySpaceId(0), &[&s0, &s1])
                                    .is_ok()
                            );

                            let mut c_prog = coll_exec.executable.program.clone();
                            c_prog.output_shapes.push(Shape {
                                element_type: ElementType::F32,
                                dims: vec![0],
                                dynamic_dims: vec![false],
                                layout: MemoryLayout::default_tpu_tiled(1),
                            });
                            for b in &mut c_prog.instruction_bundles {
                                if b.opcode == crate::compiler::TpuOpCode::AllGather {
                                    b.output_slot = 999;
                                }
                            }
                            c_prog.output_slots = vec![999];
                            coll_exec.executable = PjrtCoreExecutable::new(c_prog);
                            assert!(
                                coll_exec
                                    .execute_all_devices(MemorySpaceId(0), &[&s0, &s1])
                                    .is_ok()
                            );
                            // Also test 1-device collective `execute_all_devices` (`num_devs <= 1 == true`)
                            coll_exec.addressable_devices = vec![DeviceId(0)];
                            assert!(
                                coll_exec
                                    .execute_all_devices(MemorySpaceId(0), &[&s0])
                                    .is_ok()
                            );
                            coll_exec.addressable_devices = vec![DeviceId(0), DeviceId(1)];

                            let _ = d1_buf.delete();
                            assert!(
                                coll_exec
                                    .execute_all_devices(MemorySpaceId(0), &[&s0, &s1])
                                    .is_err()
                            );
                            assert!(
                                non_coll_exec
                                    .execute_all_devices(MemorySpaceId(0), &[&s0, &s1])
                                    .is_err()
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_usage_md_section5_rust_core_snippet() -> LibTpuResult<()> {
        let mut cfg = TpuInitConfig::default();
        cfg.apply_init_args("--tpu_generation=v6e --tpu_chips_per_host_bounds=1,1,1")?;

        let client = PjrtCoreClient::from_config(&cfg);
        let shape = Shape::new(ElementType::F32, vec![4], None, None)?;

        let lhs_bytes: Vec<u8> = [1.0_f32, 2.0, 3.0, 4.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let rhs_bytes: Vec<u8> = [10.0_f32, 20.0, 30.0, 40.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();

        let b0 = client.buffer_from_host(DeviceId(0), shape.clone(), &lhs_bytes)?;
        let b1 = client.buffer_from_host(DeviceId(0), shape, &rhs_bytes)?;

        let mlir = br"
          module @add {
            func.func public @main(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
              %0 = stablehlo.add %a, %b : tensor<4xf32>
              return %0 : tensor<4xf32>
            }
          }
        ";

        let loaded = client.compile_and_load("mlir", mlir, b"")?;
        let outputs = loaded.execute_on_device(DeviceId(0), MemorySpaceId(0), &[&b0, &b1])?;
        let raw = outputs
            .first()
            .map(PjrtCoreBuffer::to_host_bytes)
            .transpose()?
            .unwrap_or_default();

        let vals: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| {
                let mut arr = [0_u8; 4];
                arr.copy_from_slice(c);
                f32::from_le_bytes(arr)
            })
            .collect();
        assert_eq!(vals, vec![11.0_f32, 22.0, 33.0, 44.0]);
        let stream = PjrtCoreCopyToDeviceStream::new(16, 4);
        let staged = stream.shared_staged_bytes();
        staged.lock().extend_from_slice(&[1, 2, 3, 4]);
        assert_eq!(stream.shared_staged_bytes().lock().len(), 4);
        Ok(())
    }

    #[test]
    #[allow(clippy::too_many_lines, unused_qualifications)]
    fn test_pjrt_spmd_shard_stitching_and_extraction_exhaustive() -> LibTpuResult<()> {
        let sim_client = PjrtCoreClient::from_simulated(&TpuInitConfig::default());
        assert_eq!(sim_client.addressable_device_indices.len(), 4);

        // Mosaic compilation_target already populated (`!is_empty()` branch)
        let mosaic_mlir = br#"module @m attributes {tpu.compilation_target = "v6e"} {
          func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
            return %x : tensor<4xf32>
          }
        }"#;
        let m_loaded = sim_client.compile_and_load("mlir", mosaic_mlir, b"")?;
        assert_eq!(
            m_loaded
                .executable
                .program
                .mosaic_metadata
                .compilation_target,
            "v6e"
        );

        let empty_type3 = crate::proto::OpShardingProto {
            r#type: 3,
            tile_assignment_dimensions: Vec::new(),
            ..crate::proto::OpShardingProto::default()
        };
        let one_sh = Shape::new(ElementType::F32, vec![4], None, None)?;
        let _ = PjrtCoreLoadedExecutable::stitch_global_input_from_shards(
            &one_sh,
            &empty_type3,
            &[vec![1_u8; 16]],
        );
        let _ = PjrtCoreLoadedExecutable::extract_device_shard_from_global(
            &one_sh,
            &one_sh,
            &empty_type3,
            &[1_u8; 16],
            0,
        );

        let cfg_1dev = TpuInitConfig {
            chips_per_host_bounds: crate::types::ChipCoordinates::new(1, 1, 1),
            visible_devices: Some(vec![DeviceId(0)]),
            ..TpuInitConfig::default()
        };
        let sim_1 = PjrtCoreClient::from_simulated(&cfg_1dev);
        let spmd_1_src = br#"module @s1 {
          sdy.mesh @m = <["x"=2]>
          func.func @main(%x: tensor<4xf32> {mhlo.sharding = "{replicated}"}) -> tensor<4xf32> {
            return %x : tensor<4xf32>
          }
        }"#;
        let spmd_1_exe = sim_1.compile_and_load("mlir", spmd_1_src, b"")?;
        let b1 = sim_1.buffer_from_host(DeviceId(0), one_sh.clone(), &[0_u8; 16])?;
        let r1 = [&b1];
        let _ = spmd_1_exe.execute_all_devices(MemorySpaceId(0), &[&r1])?;

        let manual_spmd_src = br#"module @ms {
          sdy.mesh @m = <["x"=4]>
          func.func @main(%x: tensor<4xf32> {mhlo.sharding = "{replicated}"}) -> tensor<4xf32> {
            %0 = stablehlo.custom_call @SPMDFullToShardShape(%x) {call_target_name = "SPMDFullToShardShape", mhlo.sharding = "{manual}"} : (tensor<4xf32>) -> tensor<4xf32>
            return %0 : tensor<4xf32>
          }
        }"#;
        let manual_exe = sim_client.compile_and_load("mlir", manual_spmd_src, b"")?;
        let mb0 = sim_client.buffer_from_host(DeviceId(0), one_sh.clone(), &[0_u8; 16])?;
        let mb1 = sim_client.buffer_from_host(DeviceId(1), one_sh.clone(), &[0_u8; 16])?;
        let mb2 = sim_client.buffer_from_host(DeviceId(2), one_sh.clone(), &[0_u8; 16])?;
        let mb3 = sim_client.buffer_from_host(DeviceId(3), one_sh, &[0_u8; 16])?;
        let mr0 = [&mb0];
        let mr1 = [&mb1];
        let mr2 = [&mb2];
        let mr3 = [&mb3];
        let _ = manual_exe.execute_all_devices(MemorySpaceId(0), &[&mr0, &mr1, &mr2, &mr3])?;

        let unannotated_part_src = br"module @unsh {
          func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
            return %x : tensor<4xf32>
          }
        }";
        let part4_opts = crate::proto::CompileOptionsProto {
            executable_build_options: Some(crate::proto::ExecutableBuildOptionsProto {
                num_partitions: 4,
                ..crate::proto::ExecutableBuildOptionsProto::default()
            }),
            ..crate::proto::CompileOptionsProto::default()
        };
        let part4_bytes = prost::Message::encode_to_vec(&part4_opts);
        let unannotated_exe =
            sim_client.compile_and_load("mlir", unannotated_part_src, &part4_bytes)?;
        let _ = unannotated_exe.execute_all_devices(MemorySpaceId(0), &[&mr0, &mr1, &mr2, &mr3])?;

        let shard_to_full_only_src = br#"module @ms_rs {
          sdy.mesh @m = <["x"=4]>
          func.func @main(%x: tensor<4xf32> {mhlo.sharding = "{replicated}"}) -> tensor<4xf32> {
            %0 = "stablehlo.reduce_scatter"(%x) ({
            ^bb0(%a: tensor<f32>, %b: tensor<f32>):
              %s = stablehlo.add %a, %b : tensor<f32>
              stablehlo.return %s : tensor<f32>
            }) {scatter_dimension = 0 : i64} : (tensor<4xf32>) -> tensor<1xf32>
            %1 = stablehlo.custom_call @SPMDShardToFullShape(%0) {call_target_name = "SPMDShardToFullShape", mhlo.sharding = "{devices=[4]<=[4]}"} : (tensor<1xf32>) -> tensor<4xf32>
            return %1 : tensor<4xf32>
          }
        }"#;
        let rs_exe = sim_client.compile_and_load("mlir", shard_to_full_only_src, b"")?;
        let rs_in = ElementType::F32.pack_from_f64_slice(&[1.0, 2.0, 3.0, 4.0]);
        let vec4_sh = Shape::new(ElementType::F32, vec![4], None, None)?;
        let scatter_buf_0 = sim_client.buffer_from_host(DeviceId(0), vec4_sh.clone(), &rs_in)?;
        let scatter_buf_1 = sim_client.buffer_from_host(DeviceId(1), vec4_sh.clone(), &rs_in)?;
        let scatter_buf_2 = sim_client.buffer_from_host(DeviceId(2), vec4_sh.clone(), &rs_in)?;
        let scatter_buf_3 = sim_client.buffer_from_host(DeviceId(3), vec4_sh, &rs_in)?;
        let scatter_args_0 = [&scatter_buf_0];
        let scatter_args_1 = [&scatter_buf_1];
        let scatter_args_2 = [&scatter_buf_2];
        let scatter_args_3 = [&scatter_buf_3];
        let rs_outs = rs_exe.execute_all_devices(
            MemorySpaceId(0),
            &[
                &scatter_args_0,
                &scatter_args_1,
                &scatter_args_2,
                &scatter_args_3,
            ],
        )?;
        let out_bytes_0 = rs_outs
            .first()
            .and_then(|row| row.first())
            .map_or_else(|| Ok(Vec::new()), PjrtCoreBuffer::to_host_bytes)?;
        let out_bytes_3 = rs_outs
            .get(3)
            .and_then(|row| row.first())
            .map_or_else(|| Ok(Vec::new()), PjrtCoreBuffer::to_host_bytes)?;
        assert_eq!(ElementType::F32.unpack_to_f64_vec(&out_bytes_0), vec![4.0]);
        assert_eq!(ElementType::F32.unpack_to_f64_vec(&out_bytes_3), vec![16.0]);

        // Non-divisible global shape [3, 4] tiled [2, 2] triggers `gc >= g_ext` padding skip
        let odd_glob_sh = Shape::new(ElementType::F32, vec![3, 4], None, None)?;
        let odd_tiled = crate::proto::OpShardingProto {
            r#type: 3,
            tile_assignment_dimensions: vec![2, 2],
            tile_assignment_devices: vec![0, 1, 2, 3],
            replicate_on_last_tile_dim: false,
            ..crate::proto::OpShardingProto::default()
        };
        let _ = PjrtCoreLoadedExecutable::stitch_global_input_from_shards(
            &odd_glob_sh,
            &odd_tiled,
            &[
                vec![1_u8; 16],
                vec![1_u8; 16],
                vec![1_u8; 16],
                vec![1_u8; 16],
            ],
        );

        // Direct unit coverage of stitch_global_input_from_shards & extract_device_shard_from_global
        let glob_sh = Shape::new(ElementType::F32, vec![4, 4], None, None)?;
        let loc_sh = Shape::new(ElementType::F32, vec![2, 2], None, None)?;
        let rep_proto = crate::proto::OpShardingProto::default();
        assert_eq!(
            PjrtCoreLoadedExecutable::stitch_global_input_from_shards(&glob_sh, &rep_proto, &[])
                .len(),
            0
        );
        let one_dev = vec![vec![1_u8; 64]];
        assert_eq!(
            PjrtCoreLoadedExecutable::stitch_global_input_from_shards(
                &glob_sh, &rep_proto, &one_dev
            )
            .len(),
            64
        );
        assert_eq!(
            PjrtCoreLoadedExecutable::extract_device_shard_from_global(
                &glob_sh,
                &glob_sh,
                &rep_proto,
                &[7_u8; 64],
                0
            )
            .len(),
            64
        );

        let partial_rep_proto = crate::proto::OpShardingProto {
            r#type: 3,
            tile_assignment_dimensions: vec![2, 1, 2],
            tile_assignment_devices: vec![0, 1, 2, 3],
            replicate_on_last_tile_dim: true,
            ..crate::proto::OpShardingProto::default()
        };
        let half_sh = Shape::new(ElementType::F32, vec![2, 4], None, None)?;
        let short_shards = vec![vec![1_u8; 8], Vec::new(), vec![2_u8; 32], Vec::new()];
        let stitched_partial = PjrtCoreLoadedExecutable::stitch_global_input_from_shards(
            &glob_sh,
            &partial_rep_proto,
            &short_shards,
        );
        assert_eq!(stitched_partial.len(), 64);
        assert_eq!(
            PjrtCoreLoadedExecutable::extract_device_shard_from_global(
                &glob_sh,
                &half_sh,
                &partial_rep_proto,
                &[3_u8; 16],
                99,
            )
            .len(),
            32
        );

        let tiled_2x2 = crate::proto::OpShardingProto {
            r#type: 3,
            tile_assignment_dimensions: vec![2, 2],
            tile_assignment_devices: Vec::new(),
            replicate_on_last_tile_dim: false,
            ..crate::proto::OpShardingProto::default()
        };
        let s0 = ElementType::F32.pack_from_f64_slice(&[1.0, 2.0, 5.0, 6.0]);
        let s1 = ElementType::F32.pack_from_f64_slice(&[3.0, 4.0, 7.0, 8.0]);
        let s2 = ElementType::F32.pack_from_f64_slice(&[9.0, 10.0, 13.0, 14.0]);
        let s3 = ElementType::F32.pack_from_f64_slice(&[11.0, 12.0, 15.0, 16.0]);
        let stitched_2x2 = PjrtCoreLoadedExecutable::stitch_global_input_from_shards(
            &glob_sh,
            &tiled_2x2,
            &[s0, s1, s2, s3.clone()],
        );
        let expected_glob: Vec<f64> = (1..=16).map(f64::from).collect();
        assert_eq!(
            ElementType::F32.unpack_to_f64_vec(&stitched_2x2),
            expected_glob
        );
        let extracted_s3 = PjrtCoreLoadedExecutable::extract_device_shard_from_global(
            &glob_sh,
            &loc_sh,
            &tiled_2x2,
            &stitched_2x2,
            3,
        );
        assert_eq!(extracted_s3, s3);

        // Cover padded outer/inner shard edges (`inner_t_off >= inner_g_ext`, `gc >= g_ext`, `inner_t_base + inner_l_ext > inner_g_ext`)
        // and sub-byte (`ElementType::S4`) fallback in `stitch_global_input_from_shards` & `extract_device_shard_from_global`
        let odd_glob_sh = Shape::new(ElementType::F32, vec![3, 3], None, None)?;
        let odd_loc_sh = Shape::new(ElementType::F32, vec![2, 2], None, None)?;
        let odd_tiled_4x4 = crate::proto::OpShardingProto {
            r#type: 3,
            tile_assignment_dimensions: vec![4, 4],
            tile_assignment_devices: (0..16).collect(),
            replicate_on_last_tile_dim: false,
            ..crate::proto::OpShardingProto::default()
        };
        let odd_shards: Vec<Vec<u8>> = (0..16).map(|_| vec![1_u8; 16]).collect();
        let odd_stitched = PjrtCoreLoadedExecutable::stitch_global_input_from_shards(
            &odd_glob_sh,
            &odd_tiled_4x4,
            &odd_shards,
        );
        assert_eq!(odd_stitched.len(), 36);
        let odd_ext = PjrtCoreLoadedExecutable::extract_device_shard_from_global(
            &odd_glob_sh,
            &odd_loc_sh,
            &tiled_2x2,
            &odd_stitched,
            3,
        );
        assert_eq!(odd_ext.len(), 16);

        let s4_glob_sh = Shape::new(ElementType::S4, vec![3, 4], None, None)?;
        let s4_loc_sh = Shape::new(ElementType::S4, vec![2, 2], None, None)?;
        let s4_stitched = PjrtCoreLoadedExecutable::stitch_global_input_from_shards(
            &s4_glob_sh,
            &odd_tiled,
            &[
                vec![0x12_u8; 2],
                vec![0x34; 2],
                vec![0x56; 2],
                vec![0x71; 2],
            ],
        );
        let s4_ext = PjrtCoreLoadedExecutable::extract_device_shard_from_global(
            &s4_glob_sh,
            &s4_loc_sh,
            &odd_tiled,
            &s4_stitched,
            3,
        );
        assert_ne!(s4_ext.len(), 0);

        // Rank-0 scalar shape under type=3 sharding (`rank > 0` false branch)
        let scalar_sh = Shape::new(ElementType::F32, Vec::new(), None, None)?;
        let scalar_stitched = PjrtCoreLoadedExecutable::stitch_global_input_from_shards(
            &scalar_sh,
            &odd_tiled,
            &[vec![0_u8; 4]],
        );
        assert_eq!(scalar_stitched.len(), 4);
        let scalar_ext = PjrtCoreLoadedExecutable::extract_device_shard_from_global(
            &scalar_sh,
            &scalar_sh,
            &odd_tiled,
            &scalar_stitched,
            0,
        );
        assert_eq!(scalar_ext.len(), 4);

        // Full auto-SPMD execute_all_devices (live buffers, empty row, deleted buffer error)
        let spmd_mlir = br#"module @spmd {
          sdy.mesh @m = <["x"=4]>
          func.func @main(%x: tensor<4x2xf32> {mhlo.sharding = "{devices=[4,1]<=[4]}"}) -> (tensor<4x2xf32> {mhlo.sharding = "{devices=[4,1]<=[4]}"}) {
            %0 = stablehlo.add %x, %x : tensor<4x2xf32>
            return %0 : tensor<4x2xf32>
          }
        }"#;
        let spmd_loaded = sim_client.compile_and_load("mlir", spmd_mlir, b"")?;
        let row_sh = Shape::new(ElementType::F32, vec![1, 2], None, None)?;
        let d0 = sim_client.buffer_from_host(
            DeviceId(0),
            row_sh.clone(),
            &ElementType::F32.pack_from_f64_slice(&[1.0, 2.0]),
        )?;
        let d1 = sim_client.buffer_from_host(
            DeviceId(1),
            row_sh.clone(),
            &ElementType::F32.pack_from_f64_slice(&[3.0, 4.0]),
        )?;
        let d2 = sim_client.buffer_from_host(
            DeviceId(2),
            row_sh.clone(),
            &ElementType::F32.pack_from_f64_slice(&[5.0, 6.0]),
        )?;
        let d3 = sim_client.buffer_from_host(
            DeviceId(3),
            row_sh,
            &ElementType::F32.pack_from_f64_slice(&[7.0, 8.0]),
        )?;
        let s_r0 = [&d0];
        let s_r1 = [&d1];
        let s_r2 = [&d2];
        let s_r3 = [&d3];
        let outs_ok =
            spmd_loaded.execute_all_devices(MemorySpaceId(0), &[&s_r0, &s_r1, &s_r2, &s_r3])?;
        assert_eq!(outs_ok.len(), 4);

        // Missing input row (`else { p_vec.push(Vec::new()) }`)
        let empty_row: [&PjrtCoreBuffer; 0] = [];
        let outs_sparse =
            spmd_loaded.execute_all_devices(MemorySpaceId(0), &[&s_r0, &empty_row])?;
        assert_eq!(outs_sparse.len(), 4);

        // Deleted buffer in auto-SPMD returns BufferDeleted
        d0.delete()?;
        assert!(matches!(
            spmd_loaded.execute_all_devices(MemorySpaceId(0), &[&s_r0, &s_r1, &s_r2, &s_r3]),
            Err(LibTpuError::BufferDeleted { .. })
        ));

        // In-graph `SPMDFullToShardShape` + `SPMDShardToFullShape` roundtrip across 4 devices,
        // plus non-zero-axis `AllGather` / `ReduceScatter` and `PartitionId` / `ReplicaId`.
        let manual_ingraph_mlir = br#"module @manual_ingraph attributes {mhlo.num_partitions = 4 : i32, mhlo.num_replicas = 1 : i32} {
          func.func @main(%w: tensor<2xf32>) -> (tensor<1x2xf32>, tensor<f32>) {
            %full = stablehlo.constant dense<[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]> : tensor<4x2xf32>
            %s = stablehlo.custom_call @SPMDFullToShardShape(%full) {call_target_name = "SPMDFullToShardShape", mhlo.sharding = "{manual}"} : (tensor<4x2xf32>) -> tensor<1x2xf32>
            %wb = stablehlo.broadcast_in_dim %w, dims = [1] : (tensor<2xf32>) -> tensor<1x2xf32>
            %loc = stablehlo.add %s, %wb : tensor<1x2xf32>
            %stitched = stablehlo.custom_call @SPMDShardToFullShape(%loc) {call_target_name = "SPMDShardToFullShape", mhlo.sharding = "{devices=[4,1]<=[4]}"} : (tensor<1x2xf32>) -> tensor<4x2xf32>
            %zero = stablehlo.constant dense<0.0> : tensor<f32>
            %sum = stablehlo.reduce(%stitched init: %zero) applies stablehlo.add across dimensions = [0, 1] : (tensor<4x2xf32>, tensor<f32>) -> tensor<f32>
            return %stitched, %sum : tensor<1x2xf32>, tensor<f32>
          }
        }"#;
        let manual_loaded = sim_client.compile_and_load("mlir", manual_ingraph_mlir, b"")?;
        let w_sh = Shape::new(ElementType::F32, vec![2], None, None)?;
        let w_bytes = ElementType::F32.pack_from_f64_slice(&[10.0, 20.0]);
        let w0 = sim_client.buffer_from_host(DeviceId(0), w_sh.clone(), &w_bytes)?;
        let w1 = sim_client.buffer_from_host(DeviceId(1), w_sh.clone(), &w_bytes)?;
        let w2 = sim_client.buffer_from_host(DeviceId(2), w_sh.clone(), &w_bytes)?;
        let w3 = sim_client.buffer_from_host(DeviceId(3), w_sh, &w_bytes)?;
        let mw0 = [&w0];
        let mw1 = [&w1];
        let mw2 = [&w2];
        let mw3 = [&w3];
        let manual_outs =
            manual_loaded.execute_all_devices(MemorySpaceId(0), &[&mw0, &mw1, &mw2, &mw3])?;
        assert_eq!(manual_outs.len(), 4);
        // Device 2's local shard must be `[5+10, 6+20] = [15.0, 26.0]`, and scalar sum = `36 + 4*(10+20) = 156.0`.
        if let Some(dev2) = manual_outs.get(2)
            && let (Some(b_shard), Some(b_sum)) = (dev2.first(), dev2.get(1))
        {
            assert_eq!(
                ElementType::F32.unpack_to_f64_vec(&b_shard.to_host_bytes()?),
                vec![15.0, 26.0]
            );
            assert_eq!(
                ElementType::F32.unpack_to_f64_vec(&b_sum.to_host_bytes()?),
                vec![156.0]
            );
        }

        // Cover `resolve_spmd_manual_sharding_proto` partial replication (`n_i64 > prod`)
        let sub_glob = Shape::new(ElementType::F32, vec![4, 2], None, None)?;
        let sub_loc = Shape::new(ElementType::F32, vec![2, 2], None, None)?;
        let sub_proto = PjrtCoreLoadedExecutable::resolve_spmd_manual_sharding_proto(
            "{manual}", &sub_glob, &sub_loc, 4,
        );
        assert!(sub_proto.replicate_on_last_tile_dim);
        assert_eq!(sub_proto.tile_assignment_dimensions, vec![2, 1, 2]);

        // Cover `PartitionId`, `ReplicaId`, and `concat_dim = 1` `AllGather` / `ReduceScatter` (F32 & F64)
        let pid_out = crate::hal::SpmdCollectiveRendezvousEngine::execute_rendezvous(
            crate::compiler::TpuOpCode::PartitionId,
            ElementType::U32,
            &[vec![0; 4], vec![0; 4], vec![0; 4], vec![0; 4]],
            &crate::compiler::InstructionAttrs::default(),
        );
        assert_eq!(
            pid_out
                .iter()
                .map(|b| ElementType::U32.unpack_to_f64_vec(b))
                .collect::<Vec<_>>(),
            vec![vec![0.0], vec![1.0], vec![2.0], vec![3.0]]
        );
        let ag_in_sh = Shape::new(ElementType::F32, vec![2, 1], None, None)?;
        let mut ag_attrs = crate::compiler::InstructionAttrs {
            input_shapes: vec![ag_in_sh],
            concat_dim: 1,
            ..crate::compiler::InstructionAttrs::default()
        };
        let gather_left_f32 = ElementType::F32.pack_from_f64_slice(&[1.0, 3.0]);
        let gather_right_f32 = ElementType::F32.pack_from_f64_slice(&[2.0, 4.0]);
        let gathered_f32 = crate::hal::SpmdCollectiveRendezvousEngine::execute_rendezvous(
            crate::compiler::TpuOpCode::AllGather,
            ElementType::F32,
            &[gather_left_f32, gather_right_f32],
            &ag_attrs,
        );
        assert_eq!(
            gathered_f32
                .first()
                .map(|b| ElementType::F32.unpack_to_f64_vec(b))
                .unwrap_or_default(),
            vec![1.0, 2.0, 3.0, 4.0]
        );
        ag_attrs.input_shapes = vec![Shape::new(ElementType::F32, vec![2, 2], None, None)?];
        let scatter_left_f32 = ElementType::F32.pack_from_f64_slice(&[1.0, 2.0, 3.0, 4.0]);
        let scatter_right_f32 = ElementType::F32.pack_from_f64_slice(&[10.0, 20.0, 30.0, 40.0]);
        let scattered_f32 = crate::hal::SpmdCollectiveRendezvousEngine::execute_rendezvous(
            crate::compiler::TpuOpCode::ReduceScatter,
            ElementType::F32,
            &[scatter_left_f32, scatter_right_f32],
            &ag_attrs,
        );
        assert_eq!(
            scattered_f32
                .get(1)
                .map(|b| ElementType::F32.unpack_to_f64_vec(b))
                .unwrap_or_default(),
            vec![22.0, 44.0]
        );
        ag_attrs.input_shapes = vec![Shape::new(ElementType::F64, vec![2, 1], None, None)?];
        let gather_left_f64 = ElementType::F64.pack_from_f64_slice(&[1.0, 3.0]);
        let gather_right_f64 = ElementType::F64.pack_from_f64_slice(&[2.0, 4.0]);
        let gathered_f64 = crate::hal::SpmdCollectiveRendezvousEngine::execute_rendezvous(
            crate::compiler::TpuOpCode::AllGather,
            ElementType::F64,
            &[gather_left_f64, gather_right_f64],
            &ag_attrs,
        );
        assert_eq!(
            gathered_f64
                .first()
                .map(|b| ElementType::F64.unpack_to_f64_vec(b))
                .unwrap_or_default(),
            vec![1.0, 2.0, 3.0, 4.0]
        );
        ag_attrs.input_shapes = vec![Shape::new(ElementType::F64, vec![2, 2], None, None)?];
        let scatter_left_f64 = ElementType::F64.pack_from_f64_slice(&[1.0, 2.0, 3.0, 4.0]);
        let scatter_right_f64 = ElementType::F64.pack_from_f64_slice(&[10.0, 20.0, 30.0, 40.0]);
        let scattered_f64 = crate::hal::SpmdCollectiveRendezvousEngine::execute_rendezvous(
            crate::compiler::TpuOpCode::ReduceScatter,
            ElementType::F64,
            &[scatter_left_f64, scatter_right_f64],
            &ag_attrs,
        );
        assert_eq!(
            scattered_f64
                .get(1)
                .map(|b| ElementType::F64.unpack_to_f64_vec(b))
                .unwrap_or_default(),
            vec![22.0, 44.0]
        );

        // Additional edge branches across eval.rs dimension-aware collectives & pjrt.rs SPMD manual execution
        let mut oob_attrs = ag_attrs.clone();
        oob_attrs.concat_dim = 5;
        let _ = crate::hal::SpmdCollectiveRendezvousEngine::execute_rendezvous(
            crate::compiler::TpuOpCode::AllGather,
            ElementType::F32,
            &[vec![0_u8; 8], vec![0_u8; 8]],
            &oob_attrs,
        );
        let _ = crate::hal::SpmdCollectiveRendezvousEngine::execute_rendezvous(
            crate::compiler::TpuOpCode::AllGather,
            ElementType::U8,
            &[Vec::new(), Vec::new()],
            &ag_attrs,
        );
        let _ = crate::hal::SpmdCollectiveRendezvousEngine::execute_rendezvous(
            crate::compiler::TpuOpCode::AllGather,
            ElementType::U8,
            &[vec![1_u8, 2, 3], vec![4_u8, 5, 6]],
            &ag_attrs,
        );
        let _ = crate::hal::SpmdCollectiveRendezvousEngine::execute_rendezvous(
            crate::compiler::TpuOpCode::ReduceScatter,
            ElementType::U8,
            &[Vec::new(), Vec::new()],
            &ag_attrs,
        );
        let _ = crate::hal::SpmdCollectiveRendezvousEngine::execute_rendezvous(
            crate::compiler::TpuOpCode::ReduceScatter,
            ElementType::U8,
            &[vec![1_u8, 2, 3], vec![1_u8, 2, 3]],
            &ag_attrs,
        );

        let sh_scalar = Shape::new(ElementType::F32, Vec::new(), None, None)?;
        let sh_zero_1d = Shape::new(ElementType::F32, vec![0], None, None)?;
        let sh_2 = Shape::new(ElementType::F32, vec![2], None, None)?;
        let sh_4 = Shape::new(ElementType::F32, vec![4], None, None)?;
        let sh_2x2 = Shape::new(ElementType::F32, vec![2, 2], None, None)?;
        assert_eq!(
            PjrtCoreLoadedExecutable::resolve_spmd_manual_sharding_proto("", &sh_2x2, &sh_2, 2)
                .r#type,
            0
        );
        assert_eq!(
            PjrtCoreLoadedExecutable::resolve_spmd_manual_sharding_proto(
                "", &sh_scalar, &sh_scalar, 2
            )
            .r#type,
            0
        );
        assert_eq!(
            PjrtCoreLoadedExecutable::resolve_spmd_manual_sharding_proto("", &sh_2, &sh_zero_1d, 2)
                .r#type,
            0
        );
        assert_eq!(
            PjrtCoreLoadedExecutable::resolve_spmd_manual_sharding_proto("", &sh_2, &sh_2, 2)
                .r#type,
            0
        );
        assert!(
            !PjrtCoreLoadedExecutable::resolve_spmd_manual_sharding_proto("", &sh_4, &sh_2, 3)
                .replicate_on_last_tile_dim
        );

        // Exercise fallback closures and guard branches in `execute_all_devices`
        let mut edge_loaded = sim_client.compile_and_load(
            "mlir",
            br"module @m { func.func @main(%x: tensor<2xf32>) -> tensor<f32> { %0 = stablehlo.replica_id : tensor<ui32> %1 = stablehlo.constant dense<1.0> : tensor<f32> return %1 : tensor<f32> } }",
            b"",
        )?;
        let edge_prog = &mut edge_loaded.executable.program;
        edge_prog.output_shapes = vec![sh_scalar.clone()];
        edge_prog.global_output_shapes.clear();
        edge_prog.output_slots = vec![6];
        edge_prog.instruction_bundles = vec![
            crate::compiler::TpuInstructionBundle {
                pc_offset: 0,
                opcode: crate::compiler::TpuOpCode::Identity,
                operand_slots: vec![0],
                output_slot: 1,
                sync_flag_id: 1,
                attrs: crate::compiler::InstructionAttrs {
                    custom_call_target: String::from("SPMDFullToShardShape"),
                    output_shape: None,
                    ..crate::compiler::InstructionAttrs::default()
                },
            },
            crate::compiler::TpuInstructionBundle {
                pc_offset: 1,
                opcode: crate::compiler::TpuOpCode::Identity,
                operand_slots: vec![0],
                output_slot: 2,
                sync_flag_id: 2,
                attrs: crate::compiler::InstructionAttrs {
                    custom_call_target: String::from("SPMDFullToShardShape"),
                    output_shape: Some(sh_zero_1d),
                    ..crate::compiler::InstructionAttrs::default()
                },
            },
            crate::compiler::TpuInstructionBundle {
                pc_offset: 2,
                opcode: crate::compiler::TpuOpCode::Identity,
                operand_slots: vec![0],
                output_slot: 3,
                sync_flag_id: 3,
                attrs: crate::compiler::InstructionAttrs {
                    custom_call_target: String::from("SPMDFullToShardShape"),
                    input_shapes: Vec::new(),
                    output_shape: Some(sh_scalar),
                    ..crate::compiler::InstructionAttrs::default()
                },
            },
            crate::compiler::TpuInstructionBundle {
                pc_offset: 3,
                opcode: crate::compiler::TpuOpCode::Identity,
                operand_slots: vec![0],
                output_slot: 4,
                sync_flag_id: 4,
                attrs: crate::compiler::InstructionAttrs {
                    custom_call_target: String::from("SPMDFullToShardShape"),
                    input_shapes: Vec::new(),
                    output_shape: Some(Shape::new(ElementType::F32, vec![1], None, None)?),
                    ..crate::compiler::InstructionAttrs::default()
                },
            },
            crate::compiler::TpuInstructionBundle {
                pc_offset: 4,
                opcode: crate::compiler::TpuOpCode::Identity,
                operand_slots: vec![4],
                output_slot: 5,
                sync_flag_id: 5,
                attrs: crate::compiler::InstructionAttrs {
                    custom_call_target: String::from("SPMDShardToFullShape"),
                    input_shapes: Vec::new(),
                    output_shape: Some(sh_4),
                    ..crate::compiler::InstructionAttrs::default()
                },
            },
            crate::compiler::TpuInstructionBundle {
                pc_offset: 5,
                opcode: crate::compiler::TpuOpCode::Identity,
                operand_slots: vec![0],
                output_slot: 6,
                sync_flag_id: 6,
                attrs: crate::compiler::InstructionAttrs {
                    custom_call_target: String::from("SPMDShardToFullShape"),
                    output_shape: None,
                    ..crate::compiler::InstructionAttrs::default()
                },
            },
            crate::compiler::TpuInstructionBundle {
                pc_offset: 6,
                opcode: crate::compiler::TpuOpCode::Identity,
                operand_slots: vec![9],
                output_slot: 7,
                sync_flag_id: 7,
                attrs: crate::compiler::InstructionAttrs {
                    custom_call_target: String::from("SPMDShardToFullShape"),
                    output_shape: Some(sh_2.clone()),
                    ..crate::compiler::InstructionAttrs::default()
                },
            },
            crate::compiler::TpuInstructionBundle {
                pc_offset: 7,
                opcode: crate::compiler::TpuOpCode::Identity,
                operand_slots: vec![0],
                output_slot: 1,
                sync_flag_id: 8,
                attrs: crate::compiler::InstructionAttrs {
                    custom_call_target: String::from("SPMDShardToFullShape"),
                    output_shape: Some(sh_2.clone()),
                    ..crate::compiler::InstructionAttrs::default()
                },
            },
        ];
        let eb0 = sim_client.buffer_from_host(DeviceId(0), sh_2.clone(), &[0_u8; 8])?;
        let eb1 = sim_client.buffer_from_host(DeviceId(1), sh_2.clone(), &[0_u8; 8])?;
        let eb2 = sim_client.buffer_from_host(DeviceId(2), sh_2.clone(), &[0_u8; 8])?;
        let eb3 = sim_client.buffer_from_host(DeviceId(3), sh_2, &[0_u8; 8])?;
        let s0 = [&eb0];
        let s1 = [&eb1];
        let s2 = [&eb2];
        let s3 = [&eb3];
        let edge_outs = edge_loaded.execute_all_devices(MemorySpaceId(0), &[&s0, &s1, &s2, &s3])?;
        assert_eq!(edge_outs.len(), 4);
        let edge_outs_hit =
            edge_loaded.execute_all_devices(MemorySpaceId(0), &[&s0, &s1, &s2, &s3])?;
        assert_eq!(edge_outs_hit.len(), 4);
        let edge_outs_miss =
            edge_loaded.execute_all_devices(MemorySpaceId(0), &[&s1, &s0, &s2, &s3])?;
        assert_eq!(edge_outs_miss.len(), 4);
        edge_loaded.delete();

        // Exercise `?` error propagation on `allocate_device_memory` (`DeviceNotFound`) inside `explicit_parameter_shardings` `execute_all_devices`
        let mut oom_loaded = sim_client.compile_and_load(
            "mlir",
            br#"module @oom { func.func @main(%x: tensor<4xf32> {mhlo.sharding = "{devices=[4]<=[4]}"}) -> tensor<4xf32> { return %x : tensor<4xf32> } }"#,
            b"",
        )?;
        oom_loaded.executable.program.num_partitions = 4;
        oom_loaded.addressable_devices =
            vec![DeviceId(99), DeviceId(100), DeviceId(101), DeviceId(102)];
        assert!(
            oom_loaded
                .execute_all_devices(MemorySpaceId(0), &[&s0, &s1, &s2, &s3])
                .is_err()
        );

        // Cover remaining `PjrtCoreBuffer`, `SpmdDeviceWorkerPool`, and buffer donation branches:
        let pool_def = SpmdDeviceWorkerPool::default();
        assert_eq!(pool_def.current_epoch().0, 0);
        let single_shard_hits = AtomicU64::new(0);
        pool_def.execute_device_shards(1, |_| {
            single_shard_hits.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(single_shard_hits.load(Ordering::Relaxed), 1);

        // Phase 6 §9.1: Verify `SenseReversingCollectiveBarrier` single-thread & multi-thread sense handoffs!
        let sr_barrier = Arc::new(SenseReversingCollectiveBarrier::default());
        assert_eq!(sr_barrier.wait(1), 1);
        let sr_multi = Arc::new(SenseReversingCollectiveBarrier::new());
        pool_def.execute_device_shards(4, |_| {
            let g1 = sr_multi.wait(4);
            let g2 = sr_multi.wait(4);
            assert_eq!((g1, g2), (1, 2));
        });

        let sh_f32_4 = Shape::new(ElementType::F32, vec![4], None, None)?;
        let sh_f32_8 = Shape::new(ElementType::F32, vec![8], None, None)?;
        let buf_short = sim_client.buffer_from_host(DeviceId(0), sh_f32_4.clone(), &[1_u8; 16])?;
        buf_short.cache_inline_small_bytes(&[2_u8; 4]);
        let mut partial_dst = [0_u8; 4];
        assert_eq!(buf_short.read_into_host_slice(&mut [])?, 0);
        assert_eq!(buf_short.read_into_host_slice(&mut partial_dst)?, 4);
        buf_short.clear_inline_small_bytes();
        assert_eq!(buf_short.read_into_host_slice(&mut partial_dst)?, 4);
        assert!(!buf_short.has_inline_small_bytes());

        // `validate_for_donation` & `claim_donated_storage_in_place` conflict branches
        assert!(
            buf_short
                .validate_for_donation("don_test", 0, 0, ByteSize(9999), true)
                .is_err()
        );
        let _ = buf_short.inc_external_ref();
        assert!(
            buf_short
                .validate_for_donation("don_test", 0, 0, sh_f32_4.on_device_byte_size(), true)
                .is_err()
        );
        assert!(!buf_short.validate_for_donation(
            "don_test",
            0,
            0,
            sh_f32_4.on_device_byte_size(),
            false,
        )?);
        let _ = buf_short.dec_external_ref();
        buf_short.delete()?;
        assert!(buf_short.read_into_host_slice(&mut partial_dst).is_err());
        assert!(
            buf_short
                .validate_for_donation("don_test", 0, 0, sh_f32_4.on_device_byte_size(), false)
                .is_err()
        );
        assert!(
            buf_short
                .claim_donated_storage_in_place("don_test", 0, 0)
                .is_err()
        );

        // `resolve_device_donation_plan` duplicate-input conflict, `non_donatable_input_indices`, short inputs,
        // `execute_on_device_with_host_io_and_options` donation, `explicit_parameter_shardings` donation, and collective SPMD donation:
        let mut don_exec = sim_client.compile_and_load(
            "mlir",
            br"module @don2 { func.func @main(%a: tensor<4xf32> {tf.aliasing_output = 0 : i32}, %b: tensor<4xf32> {tf.aliasing_output = 1 : i32}) -> (tensor<4xf32>, tensor<4xf32>) { return %a, %b : tensor<4xf32>, tensor<4xf32> } }",
            b"",
        )?;
        let dup_buf = sim_client.buffer_from_host(DeviceId(0), sh_f32_4.clone(), &[0_u8; 16])?;
        assert!(
            don_exec
                .resolve_device_donation_plan(DeviceId(0), &[], &[])
                .is_ok()
        );
        assert!(
            don_exec
                .resolve_device_donation_plan(DeviceId(0), &[&dup_buf, &dup_buf], &[0, 1])
                .is_ok()
        );
        assert!(
            don_exec
                .resolve_device_donation_plan(DeviceId(0), &[&dup_buf, &dup_buf], &[])
                .is_err()
        );

        // Host-I/O execution with buffer donation (`1444-1448`)
        let hio_b0 = sim_client.buffer_from_host(DeviceId(0), sh_f32_4.clone(), &[3_u8; 16])?;
        let hio_b1 = sim_client.buffer_from_host(DeviceId(0), sh_f32_4.clone(), &[4_u8; 16])?;
        let hio_outs = don_exec.execute_on_device_with_host_io_and_options(
            DeviceId(0),
            MemorySpaceId(0),
            &[&hio_b0, &hio_b1],
            &[],
            |_, _| Ok(()),
            |_| Ok(vec![0_u8; 16]),
        )?;
        assert_eq!(hio_outs.len(), 2);
        assert!(hio_b0.is_deleted());
        assert!(hio_b1.is_deleted());

        // Single-device `execute_all_devices_with_options` (`num_devs <= 1`, `1884-1894`)
        don_exec.addressable_devices = vec![DeviceId(0)];
        let sd_b0 = sim_client.buffer_from_host(DeviceId(0), sh_f32_4.clone(), &[1_u8; 16])?;
        let sd_b1 = sim_client.buffer_from_host(DeviceId(0), sh_f32_4.clone(), &[2_u8; 16])?;
        let sd_row = [&sd_b0, &sd_b1];
        let sd_outs =
            don_exec.execute_all_devices_with_options(MemorySpaceId(0), &[&sd_row], &[])?;
        assert_eq!(sd_outs.len(), 1);

        // `explicit_parameter_shardings` multi-device SPMD with donation (`1832-1841`)
        let mut sharded_don = sim_client.compile_and_load(
            "mlir",
            br#"module @sdon { func.func @main(%x: tensor<8xf32> {mhlo.sharding = "{devices=[4]<=[4]}", tf.aliasing_output = 0 : i32}) -> (tensor<8xf32> {mhlo.sharding = "{devices=[4]<=[4]}"}) { return %x : tensor<8xf32> } }"#,
            b"",
        )?;
        sharded_don.executable.program.num_partitions = 4;
        let sh_f32_2 = Shape::new(ElementType::F32, vec![2], None, None)?;
        let sb0 = sim_client.buffer_from_host(DeviceId(0), sh_f32_2.clone(), &[1_u8; 8])?;
        let sb1 = sim_client.buffer_from_host(DeviceId(1), sh_f32_2.clone(), &[1_u8; 8])?;
        let sb2 = sim_client.buffer_from_host(DeviceId(2), sh_f32_2.clone(), &[1_u8; 8])?;
        let sb3 = sim_client.buffer_from_host(DeviceId(3), sh_f32_2.clone(), &[1_u8; 8])?;
        let shard_row0 = [&sb0];
        let shard_row1 = [&sb1];
        let shard_row2 = [&sb2];
        let shard_row3 = [&sb3];
        let sharded_don_outs = sharded_don.execute_all_devices_with_options(
            MemorySpaceId(0),
            &[&shard_row0, &shard_row1, &shard_row2, &shard_row3],
            &[],
        )?;
        assert_eq!(sharded_don_outs.len(), 4);
        assert!(sb0.is_deleted());

        // Collective multi-device SPMD (`AllReduceSumF32`) with buffer donation (`2137-2142`)
        let coll_don = sim_client.compile_and_load(
            "mlir",
            br#"module @cdon { func.func @main(%x: tensor<4xf32> {tf.aliasing_output = 0 : i32}) -> tensor<4xf32> { %r = "stablehlo.all_reduce"(%x) ({ ^bb0(%a: tensor<f32>, %b: tensor<f32>): %s = stablehlo.add %a, %b : tensor<f32> stablehlo.return %s : tensor<f32> }) {replica_groups = dense<[[0, 1, 2, 3]]> : tensor<1x4xi64>} : (tensor<4xf32>) -> tensor<4xf32> return %r : tensor<4xf32> } }"#,
            b"",
        )?;
        let cb0 = sim_client.buffer_from_host(DeviceId(0), sh_f32_4.clone(), &[1_u8; 16])?;
        let cb1 = sim_client.buffer_from_host(DeviceId(1), sh_f32_4.clone(), &[1_u8; 16])?;
        let cb2 = sim_client.buffer_from_host(DeviceId(2), sh_f32_4.clone(), &[1_u8; 16])?;
        let cb3 = sim_client.buffer_from_host(DeviceId(3), sh_f32_4, &[1_u8; 16])?;
        let cr0 = [&cb0];
        let cr1 = [&cb1];
        let cr2 = [&cb2];
        let cr3 = [&cb3];
        let coll_outs = coll_don.execute_all_devices_with_options(
            MemorySpaceId(0),
            &[&cr0, &cr1, &cr2, &cr3],
            &[],
        )?;
        assert_eq!(coll_outs.len(), 4);
        assert!(cb0.is_deleted());

        // Exercise heavy SPMD collective span (`total_work >= 2_097_152`, `is_lightweight_spmd_span == false`)
        let heavy_coll = sim_client.compile_and_load(
            "mlir",
            br#"module @heavy_spmd_dot {
              func.func @main(%x: tensor<128x128xf32>) -> tensor<128x128xf32> {
                %0 = "stablehlo.dot_general"(%x, %x) {dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>} : (tensor<128x128xf32>, tensor<128x128xf32>) -> tensor<128x128xf32>
                %1 = "stablehlo.all_reduce"(%0) ({
                ^bb0(%a: tensor<f32>, %b: tensor<f32>):
                  %s = stablehlo.add %a, %b : tensor<f32>
                  stablehlo.return %s : tensor<f32>
                }) {replica_groups = dense<[[0, 1, 2, 3]]> : tensor<1x4xi64>} : (tensor<128x128xf32>) -> tensor<128x128xf32>
                return %1 : tensor<128x128xf32>
              }
            }"#,
            b"",
        )?;
        let heavy_mat_shape = Shape::new(ElementType::F32, vec![128, 128], None, None)?;
        let hb_bytes = vec![0_u8; 128 * 128 * 4];
        let hb0 = sim_client.buffer_from_host(DeviceId(0), heavy_mat_shape.clone(), &hb_bytes)?;
        let hb1 = sim_client.buffer_from_host(DeviceId(1), heavy_mat_shape.clone(), &hb_bytes)?;
        let hb2 = sim_client.buffer_from_host(DeviceId(2), heavy_mat_shape.clone(), &hb_bytes)?;
        let hb3 = sim_client.buffer_from_host(DeviceId(3), heavy_mat_shape, &hb_bytes)?;
        let hr0 = [&hb0];
        let hr1 = [&hb1];
        let hr2 = [&hb2];
        let hr3 = [&hb3];
        let heavy_outs =
            heavy_coll.execute_all_devices(MemorySpaceId(0), &[&hr0, &hr1, &hr2, &hr3])?;
        assert_eq!(heavy_outs.len(), 4);
        let oversized_sh = Shape::new(ElementType::F32, vec![256, 128], None, None)?;
        let oversized_buf =
            sim_client.buffer_from_host(DeviceId(0), oversized_sh, &vec![0_u8; 256 * 128 * 4])?;
        assert!(!oversized_buf.has_inline_small_bytes());

        // Exercise `resolve_device_donation_plan` non-must-alias size mismatch, duplicate target
        // output slot, out-of-range output index, and cross-device buffer skip branches.
        let mut custom_don = sim_client.compile_and_load(
            "mlir",
            br"module @cdon_edges { func.func @main(%x: tensor<4xf32>, %y: tensor<4xf32>) -> tensor<4xf32> { return %x : tensor<4xf32> } }",
            b"",
        )?;
        custom_don.executable.program.buffer_donations = vec![
            crate::types::BufferDonationPair::new(
                crate::types::ParameterSlotIndex(0),
                crate::types::OutputSlotIndex(99),
                false,
            ),
            crate::types::BufferDonationPair::new(
                crate::types::ParameterSlotIndex(0),
                crate::types::OutputSlotIndex(0),
                false,
            ),
            crate::types::BufferDonationPair::new(
                crate::types::ParameterSlotIndex(1),
                crate::types::OutputSlotIndex(0),
                false,
            ),
        ];
        let sh_f32_512 = Shape::new(ElementType::F32, vec![512], None, None)?;
        let sh_f32_4_edge = Shape::new(ElementType::F32, vec![4], None, None)?;
        let big_buf = sim_client.buffer_from_host(DeviceId(0), sh_f32_512, &[0_u8; 2048])?;
        let cross_dev_buf =
            sim_client.buffer_from_host(DeviceId(1), sh_f32_4_edge.clone(), &[1_u8; 16])?;
        assert!(
            custom_don
                .execute_on_device_with_options(
                    DeviceId(0),
                    MemorySpaceId(0),
                    &[&big_buf, &cross_dev_buf],
                    &[],
                )
                .is_err()
        );
        let shared_buf =
            sim_client.buffer_from_host(DeviceId(0), sh_f32_4_edge.clone(), &[2_u8; 16])?;
        let _ = shared_buf.inc_external_ref();
        let edge_outs_1 = custom_don.execute_on_device_with_options(
            DeviceId(0),
            MemorySpaceId(0),
            &[&shared_buf, &cross_dev_buf],
            &[],
        )?;
        assert_eq!(edge_outs_1.len(), 1);
        assert!(!shared_buf.is_deleted());
        assert!(!cross_dev_buf.is_deleted());
        let _ = shared_buf.dec_external_ref();

        let ok_don_0 =
            sim_client.buffer_from_host(DeviceId(0), sh_f32_4_edge.clone(), &[3_u8; 16])?;
        let dup_don_1 = sim_client.buffer_from_host(DeviceId(0), sh_f32_4_edge, &[4_u8; 16])?;
        let edge_outs_2 = custom_don.execute_on_device_with_options(
            DeviceId(0),
            MemorySpaceId(0),
            &[&ok_don_0, &dup_don_1],
            &[],
        )?;
        assert_eq!(edge_outs_2.len(), 1);
        assert!(ok_don_0.is_deleted());
        assert!(!dup_don_1.is_deleted());

        // Exercise all `read_into_host_slice` branches (`is_deleted`, `copy_len == 0`, inline cache hit,
        // uncached `copy_len < sz`, and uncached `copy_len == sz`):
        assert!(ok_don_0.read_into_host_slice(&mut [0_u8; 4]).is_err());
        assert_eq!(dup_don_1.read_into_host_slice(&mut [])?, 0);
        let mut cached_part = [0_u8; 4];
        assert_eq!(dup_don_1.read_into_host_slice(&mut cached_part)?, 4);
        for _ in 0..16_usize {
            *dup_don_1.inline_small_bytes.lock() = None;
            let mut partial = [0_u8; 8];
            assert_eq!(dup_don_1.read_into_host_slice(&mut partial)?, 8);
            *dup_don_1.inline_small_bytes.lock() = None;
            let mut full = [0_u8; 16];
            assert_eq!(dup_don_1.read_into_host_slice(&mut full)?, 16);
        }
        // Exercise `shard_input_cache` warm hit and donated-input bypass on 4-device collective SPMD execution:
        let spmd_don_mlir = b"module @spmd_don {\n\
          func.func public @main(%a: tensor<8xf32> {tf.aliasing_output = 0 : i32}, %b: tensor<8xf32>) -> tensor<8xf32> {\n\
            %0 = stablehlo.add %a, %b : tensor<8xf32>\n\
            %1 = \"stablehlo.all_reduce\"(%0) ({ ^bb0(%x: tensor<f32>, %y: tensor<f32>): %s = stablehlo.add %x, %y : tensor<f32> stablehlo.return %s : tensor<f32> }) : (tensor<8xf32>) -> tensor<8xf32>\n\
            return %1 : tensor<8xf32>\n\
          }\n\
        }";
        let spmd_don_exec = sim_client.compile_and_load("mlir", spmd_don_mlir, b"")?;
        let sb_w0 = sim_client.buffer_from_host(DeviceId(0), sh_f32_8.clone(), &[1_u8; 32])?;
        let sb_w1 = sim_client.buffer_from_host(DeviceId(1), sh_f32_8.clone(), &[1_u8; 32])?;
        let sb_w2 = sim_client.buffer_from_host(DeviceId(2), sh_f32_8.clone(), &[1_u8; 32])?;
        let sb_w3 = sim_client.buffer_from_host(DeviceId(3), sh_f32_8.clone(), &[1_u8; 32])?;
        for _ in 0..2_usize {
            let sa0 = sim_client.buffer_from_host(DeviceId(0), sh_f32_8.clone(), &[2_u8; 32])?;
            let sa1 = sim_client.buffer_from_host(DeviceId(1), sh_f32_8.clone(), &[2_u8; 32])?;
            let sa2 = sim_client.buffer_from_host(DeviceId(2), sh_f32_8.clone(), &[2_u8; 32])?;
            let sa3 = sim_client.buffer_from_host(DeviceId(3), sh_f32_8.clone(), &[2_u8; 32])?;
            let spmd_outs = spmd_don_exec.execute_all_devices_with_options(
                MemorySpaceId(0),
                &[
                    &[&sa0, &sb_w0],
                    &[&sa1, &sb_w1],
                    &[&sa2, &sb_w2],
                    &[&sa3, &sb_w3],
                ],
                &[],
            )?;
            assert_eq!(spmd_outs.len(), 4);
        }
        spmd_don_exec.delete();

        // Cover zero-copy `PjrtCoreBuffer::bitcast` (`>= 4096` B, `storage_refcount > 1`) delete & donation checks
        let sh_f32_1024 = Shape::new(ElementType::F32, vec![1024], None, None)?;
        let base_bc =
            sim_client.buffer_from_host(DeviceId(0), sh_f32_1024.clone(), &[7_u8; 4096])?;
        let non_eq_bc = base_bc.bitcast(ElementType::F32, vec![2048])?;
        assert_ne!(non_eq_bc.address, base_bc.address);
        non_eq_bc.delete()?;
        let small_bc = sim_client
            .buffer_from_host(DeviceId(0), sh_f32_8.clone(), &[1_u8; 32])?
            .bitcast(ElementType::S32, vec![8])?;
        small_bc.delete()?;
        let view_bc = base_bc.bitcast(ElementType::S32, vec![32, 32])?;
        assert_eq!(view_bc.address, base_bc.address);
        assert!(!base_bc.validate_for_donation(
            "opt_alias",
            0,
            0,
            sh_f32_1024.on_device_byte_size(),
            false
        )?);
        assert!(
            base_bc
                .validate_for_donation("must_alias", 0, 0, sh_f32_1024.on_device_byte_size(), true)
                .is_err()
        );
        view_bc.delete()?;
        assert_eq!(base_bc.to_host_bytes()?, vec![7_u8; 4096]);
        assert!(base_bc.validate_for_donation(
            "sole_owner",
            0,
            0,
            sh_f32_1024.on_device_byte_size(),
            true
        )?);
        base_bc.delete()?;

        // Cover `spmd_shard_states` error restoration (`deleted` buffer + `to_host_bytes` HAL error)
        // and `SPMDFullToShardShape` `src_slot < output_slot`, `src_slot > output_slot`, `src_slot == output_slot`
        let mut f2s_prog = CompiledProgram::compile(
            "mlir",
            br"module @f2s_slots {
              func.func @main(%a: tensor<8xf32>) -> tensor<8xf32> {
                %0 = stablehlo.add %a, %a : tensor<8xf32>
                return %0 : tensor<8xf32>
              }
            }",
            b"",
        )?;
        let mk_f2s = |src: usize, dst: usize| crate::compiler::TpuInstructionBundle {
            pc_offset: 0,
            opcode: crate::compiler::TpuOpCode::Identity,
            operand_slots: vec![src],
            output_slot: dst,
            sync_flag_id: 1,
            attrs: crate::compiler::InstructionAttrs {
                custom_call_target: String::from("SPMDFullToShardShape"),
                output_shape: Some(sh_f32_8.clone()),
                ..crate::compiler::InstructionAttrs::default()
            },
        };
        let add_tmp = crate::compiler::TpuInstructionBundle {
            pc_offset: 0,
            opcode: crate::compiler::TpuOpCode::AddF32,
            operand_slots: vec![0, 0],
            output_slot: 3,
            sync_flag_id: 0,
            attrs: crate::compiler::InstructionAttrs {
                output_shape: Some(sh_f32_8.clone()),
                ..crate::compiler::InstructionAttrs::default()
            },
        };
        f2s_prog.instruction_bundles = vec![
            mk_f2s(0, 2),
            mk_f2s(2, 1),
            mk_f2s(1, 1),
            add_tmp,
            mk_f2s(3, 4),
            mk_f2s(4, 2),
        ];
        f2s_prog.output_slots = Vec::new();
        let f2s_exec = PjrtCoreLoadedExecutable::new(
            PjrtCoreExecutable::new(f2s_prog),
            vec![DeviceId(0), DeviceId(1), DeviceId(2), DeviceId(3)],
            Arc::clone(&sim_client.hal),
        );
        let fb0 = sim_client.buffer_from_host(DeviceId(0), sh_f32_8.clone(), &[3_u8; 32])?;
        let fb1 = sim_client.buffer_from_host(DeviceId(1), sh_f32_8.clone(), &[3_u8; 32])?;
        let fb2 = sim_client.buffer_from_host(DeviceId(2), sh_f32_8.clone(), &[3_u8; 32])?;
        let fb3 = sim_client.buffer_from_host(DeviceId(3), sh_f32_8.clone(), &[3_u8; 32])?;
        let f2s_ok = f2s_exec
            .execute_all_devices(MemorySpaceId(0), &[&[&fb0], &[&fb1], &[&fb2], &[&fb3]])?;
        assert_eq!(f2s_ok.len(), 4);
        let _ = crate::runtime_state::bump_hal_hbm_write_epoch();
        let f2s_warm = f2s_exec
            .execute_all_devices(MemorySpaceId(0), &[&[&fb0], &[&fb1], &[&fb2], &[&fb3]])?;
        assert_eq!(f2s_warm.len(), 4);
        // Exercise `shard_input_cache` hit after `register_buf_ids` swaps (`fb0` <-> `fb1`)
        let _ = f2s_exec
            .execute_all_devices(MemorySpaceId(0), &[&[&fb1], &[&fb0], &[&fb2], &[&fb3]])?;
        let _ = f2s_exec
            .execute_all_devices(MemorySpaceId(0), &[&[&fb0], &[&fb1], &[&fb2], &[&fb3]])?;
        // Exercise 2-device non-fused `is_zero_copy_spmd_alias` warm `register_buf_ids` hit (`continue`):
        let mut alias2_prog = CompiledProgram::compile(
            "mlir",
            br"module @alias2 {
              func.func @main(%a: tensor<8xf32>) -> tensor<8xf32> {
                return %a : tensor<8xf32>
              }
            }",
            b"",
        )?;
        alias2_prog.instruction_bundles = vec![
            crate::compiler::TpuInstructionBundle {
                pc_offset: 0,
                opcode: crate::compiler::TpuOpCode::Identity,
                operand_slots: vec![0],
                output_slot: 2,
                sync_flag_id: 0,
                attrs: crate::compiler::InstructionAttrs {
                    custom_call_target: String::from("Sharding"),
                    input_shapes: vec![sh_f32_8.clone()],
                    output_shape: Some(sh_f32_8.clone()),
                    ..crate::compiler::InstructionAttrs::default()
                },
            },
            mk_f2s(2, 1),
        ];
        alias2_prog.output_slots = vec![1];
        let alias2_exec = PjrtCoreLoadedExecutable::new(
            PjrtCoreExecutable::new(alias2_prog),
            vec![DeviceId(0), DeviceId(1)],
            Arc::clone(&sim_client.hal),
        );
        for _ in 0..2_usize {
            let _ = crate::runtime_state::bump_hal_hbm_write_epoch();
            assert_eq!(
                alias2_exec
                    .execute_all_devices(MemorySpaceId(0), &[&[&fb0], &[&fb1]])?
                    .len(),
                2
            );
        }
        // Exercise `stitched_param_cache` warm hit (`cached_hit == Some`) and non-borrowed (`Sort`) auto-SPMD path
        let mut sort_spmd = sim_client.compile_and_load(
            "mlir",
            br#"module @sort_spmd {
              func.func @main(%x: tensor<8xf32> {mhlo.sharding = "{devices=[4]<=[4]}"}) -> (tensor<8xf32> {mhlo.sharding = "{devices=[4]<=[4]}"}) {
                %0 = "stablehlo.sort"(%x) ({
                ^bb0(%a: tensor<f32>, %b: tensor<f32>):
                  %c = stablehlo.compare LT, %a, %b : (tensor<f32>, tensor<f32>) -> tensor<i1>
                  stablehlo.return %c : tensor<i1>
                }) {dimension = 0 : i64} : (tensor<8xf32>) -> tensor<8xf32>
                return %0 : tensor<8xf32>
              }
            }"#,
            b"",
        )?;
        sort_spmd.executable.program.num_partitions = 4;
        sort_spmd.pure_small_spmd_eligible = false;
        let ss0 = sim_client.buffer_from_host(DeviceId(0), sh_f32_2.clone(), &[1_u8; 8])?;
        let ss1 = sim_client.buffer_from_host(DeviceId(1), sh_f32_2.clone(), &[2_u8; 8])?;
        let ss2 = sim_client.buffer_from_host(DeviceId(2), sh_f32_2.clone(), &[3_u8; 8])?;
        let ss3 = sim_client.buffer_from_host(DeviceId(3), sh_f32_2, &[4_u8; 8])?;
        for _ in 0..2_usize {
            let sorted_spmd_outs = sort_spmd
                .execute_all_devices(MemorySpaceId(0), &[&[&ss0], &[&ss1], &[&ss2], &[&ss3]])?;
            assert_eq!(sorted_spmd_outs.len(), 4);
        }
        let del_in = sim_client.buffer_from_host(DeviceId(0), sh_f32_8.clone(), &[3_u8; 32])?;
        del_in.delete()?;
        assert!(
            f2s_exec
                .execute_all_devices(MemorySpaceId(0), &[&[&del_in], &[&fb1], &[&fb2], &[&fb3]])
                .is_err()
        );
        let bad_dev_buf = PjrtCoreBuffer::new(
            DeviceId(99),
            MemorySpaceId(0),
            Shape::new(ElementType::F32, vec![128], None, None)?,
            DeviceAddress(0x1000),
            Arc::clone(&sim_client.hal),
        );
        assert!(
            f2s_exec
                .execute_all_devices(
                    MemorySpaceId(0),
                    &[&[&bad_dev_buf], &[&fb1], &[&fb2], &[&fb3]]
                )
                .is_err()
        );
        Ok(())
    }

    /// Verifies [`AlignedTensorSlab`], [`AlignedTensorSlabPool`] size-class reuse/eviction,
    /// `64 KiB..=16 MiB` [`PjrtCoreBuffer`] pooled slab readouts, and multi-output
    /// [`PjrtCoreLoadedExecutable::execute_on_device_fast_slots`].
    #[test]
    fn test_aligned_tensor_slab_pool_and_multi_output_fast_slots() -> LibTpuResult<()> {
        assert_eq!(AlignedTensorSlabPool::bucket_for_size(0), None);
        assert_eq!(
            AlignedTensorSlabPool::bucket_for_size(MAX_INLINE_SMALL_TENSOR_BYTES),
            None
        );
        assert_eq!(
            AlignedTensorSlabPool::bucket_for_size(MAX_POOLED_FAST_PATH_SLAB_BYTES + 1),
            None
        );
        assert_eq!(
            AlignedTensorSlabPool::bucket_for_size(MAX_INLINE_SMALL_TENSOR_BYTES + 1),
            Some((0, MAX_INLINE_SMALL_TENSOR_BYTES * 2))
        );
        assert_eq!(
            AlignedTensorSlabPool::bucket_for_size(MAX_POOLED_FAST_PATH_SLAB_BYTES),
            Some((7, MAX_POOLED_FAST_PATH_SLAB_BYTES))
        );

        let empty_slab = AlignedTensorSlab::from_slice_with_capacity(0, &[], 0);
        assert!(empty_slab.is_empty());
        assert_eq!(empty_slab.len(), 0);

        let pool = AlignedTensorSlabPool::default();
        assert!(pool.checkout_populated(&[1, 2], 2).is_none());
        let len_96k = 96 * 1024;
        let payload_a = vec![0x5A_u8; len_96k - 16];
        let mut slab1 = pool
            .checkout_populated(&payload_a, len_96k)
            .ok_or_else(|| LibTpuError::InvalidArgument {
                parameter: "len_96k",
                reason: String::from("expected 128 KiB bucket"),
            })?;
        assert!(!slab1.is_empty());
        assert_eq!(slab1.len(), len_96k);
        assert!(slab1.capacity() >= 128 * 1024);
        assert_eq!(slab1.as_slice().first().copied(), Some(0x5A));
        assert_eq!(slab1.as_slice().last().copied(), Some(0x00));
        slab1.populate_from_slice(&[0x3C_u8; 8], 16);
        assert_eq!(slab1.len(), 16);
        pool.recycle_slab(slab1);

        let slab2 = pool
            .checkout_populated(&vec![0xA5_u8; len_96k], len_96k)
            .ok_or_else(|| LibTpuError::InvalidArgument {
                parameter: "len_96k",
                reason: String::from("expected reused 128 KiB slab"),
            })?;
        assert_eq!(slab2.as_slice().last().copied(), Some(0xA5));
        assert_eq!(pool.stats(), (1, 1));
        pool.recycle_slab(slab2);
        pool.recycle_slab(empty_slab);
        for _ in 0..(MAX_RETAINED_ALIGNED_SLABS_PER_BUCKET + 2) {
            pool.recycle_slab(AlignedTensorSlab::from_slice_with_capacity(
                128 * 1024,
                &[1_u8; 4],
                4,
            ));
        }

        let hal = Arc::new(SimulatedTpuHal::new(&TpuInitConfig::default()));
        let client = PjrtCoreClient::new(hal, ProcessIndex(0))?;
        let med_shape = Shape::new(ElementType::F32, vec![20_000], None, None)?; // 80,000 B (> 64 KiB)
        let med_bytes = vec![7_u8; 80_000];
        let med_buf = client.buffer_from_host(DeviceId(0), med_shape.clone(), &med_bytes)?;
        assert!(!med_buf.has_inline_small_bytes());
        assert!(med_buf.has_pooled_fast_slab());

        let mut dst_slice = vec![0_u8; 80_000];
        assert_eq!(med_buf.read_into_host_slice(&mut dst_slice)?, 80_000);
        assert_eq!(dst_slice.first().copied(), Some(7));
        assert_eq!(med_buf.to_host_bytes()?.len(), 80_000);

        // Overwrite HBM + cache with fresh payload to exercise previous-slab replacement + CopyToDevice/Bitcast sharing
        let updated_bytes = vec![9_u8; 80_000];
        client
            .hal
            .write_device_memory(DeviceId(0), med_buf.address, &updated_bytes)?;
        med_buf.cache_inline_small_bytes(&updated_bytes);
        let copied_med = med_buf.copy_to_device(DeviceId(1), MemorySpaceId(3))?;
        assert!(copied_med.has_pooled_fast_slab());
        let bitcast_med = med_buf.bitcast(ElementType::S32, vec![20_000])?;
        assert!(bitcast_med.has_pooled_fast_slab());
        assert_eq!(bitcast_med.to_host_bytes()?.first().copied(), Some(9));
        med_buf.delete()?;
        bitcast_med.delete()?;
        copied_med.delete()?;

        // Multi-output tuple fast slots (`num_outputs == 2`) with `> 64 KiB` output tensors
        let multi_mlir = br"
module @multi_out_fast {
  func.func @main(%x: tensor<20000xf32>) -> (tensor<20000xf32>, tensor<20000xf32>) {
    %0 = stablehlo.add %x, %x : tensor<20000xf32>
    %1 = stablehlo.multiply %x, %0 : tensor<20000xf32>
    return %0, %1 : tensor<20000xf32>, tensor<20000xf32>
  }
}
";
        let loaded = client.compile_and_load("mlir", multi_mlir, b"")?;
        let in_f32 = vec![2.0_f32; 20_000];
        let in_raw: &[u8] = bytemuck::cast_slice(&in_f32);
        let in_buf = client.buffer_from_host(DeviceId(0), med_shape, in_raw)?;
        let fast_outs =
            loaded.execute_on_device_fast_slots(DeviceId(0), MemorySpaceId(0), &[&in_buf], &[])?;
        assert_eq!(fast_outs.len(), 2);
        for out_b in &fast_outs {
            assert!(out_b.has_pooled_fast_slab());
        }
        let out0_bytes = fast_outs
            .first()
            .map(PjrtCoreBuffer::to_host_bytes)
            .transpose()?
            .unwrap_or_default();
        let out1_bytes = fast_outs
            .get(1)
            .map(PjrtCoreBuffer::to_host_bytes)
            .transpose()?
            .unwrap_or_default();
        assert_eq!(
            out0_bytes
                .get(..4)
                .and_then(|s| <[u8; 4]>::try_from(s).ok())
                .map(f32::from_le_bytes),
            Some(4.0_f32)
        );
        assert_eq!(
            out1_bytes
                .get(..4)
                .and_then(|s| <[u8; 4]>::try_from(s).ok())
                .map(f32::from_le_bytes),
            Some(8.0_f32)
        );

        // Cover non-pooled small slab recycle (`<= 64 KiB`), `> 16 MiB` `cache_inline_small_bytes`
        // skip, shared-`Arc` slab replacement, and stale-epoch `read_into_host_slice` / `to_host_bytes`
        // / `copy_to_device` branches on pooled fast slabs.
        let pool = AlignedTensorSlabPool::new();
        pool.recycle_slab(AlignedTensorSlab::from_slice_with_capacity(
            1024,
            &[1, 2],
            2,
        ));
        assert_eq!(pool.stats(), (0, 0));

        let huge_shape = Shape::new(ElementType::U8, vec![16_777_220], None, None)?;
        let huge_addr = client.hal.allocate_device_memory(
            DeviceId(0),
            MemoryKind::DeviceHbm,
            huge_shape.on_device_byte_size(),
        )?;
        let huge_buf = PjrtCoreBuffer::new(
            DeviceId(0),
            MemorySpaceId(0),
            huge_shape,
            huge_addr,
            Arc::clone(&client.hal),
        );
        huge_buf.cache_inline_small_bytes(&[1_u8; 64]);
        assert!(!huge_buf.has_inline_small_bytes());
        assert!(!huge_buf.has_pooled_fast_slab());
        huge_buf.delete()?;

        // Replace `pooled_fast_slab` both when uniquely owned and when shared via `bitcast`,
        // then bump HBM write epoch to exercise stale-epoch fallbacks.
        let epoch_shape = Shape::new(ElementType::U8, vec![80_000], None, None)?;
        let epoch_buf = client.buffer_from_host(DeviceId(0), epoch_shape, &vec![5_u8; 80_000])?;
        epoch_buf.cache_inline_small_bytes(&vec![6_u8; 80_000]);
        let shared_view = epoch_buf.bitcast(ElementType::U8, vec![80_000])?;
        epoch_buf.cache_inline_small_bytes(&vec![7_u8; 80_000]);
        let _ = crate::runtime_state::bump_hal_hbm_write_epoch();
        let mut partial_dst = [0_u8; 16];
        assert_eq!(epoch_buf.read_into_host_slice(&mut partial_dst)?, 16);
        let _ = crate::runtime_state::bump_hal_hbm_write_epoch();
        assert_eq!(epoch_buf.to_host_bytes()?.len(), 80_000);
        let _ = crate::runtime_state::bump_hal_hbm_write_epoch();
        let copied_stale = epoch_buf.copy_to_device(DeviceId(1), MemorySpaceId(3))?;
        copied_stale.delete()?;
        shared_view.delete()?;
        epoch_buf.delete()?;

        let small_shape = Shape::new(ElementType::F32, vec![4], None, None)?;
        let small_fresh = client.buffer_from_host(DeviceId(0), small_shape, &[0_u8; 16])?;
        let small_copied = small_fresh.copy_to_device(DeviceId(1), MemorySpaceId(3))?;
        small_copied.delete()?;
        small_fresh.delete()?;
        Ok(())
    }

    /// Exercises `is_zero_copy_spmd_alias` predicates, warm/cold/forward/reverse/empty-output
    /// SPMD zero-copy alias propagation, and in-place `SPMDShardToFullShape`.
    #[test]
    #[allow(clippy::too_many_lines, clippy::similar_names)]
    fn test_spmd_zero_copy_alias_and_shard_to_full_in_place_branches() -> LibTpuResult<()> {
        use crate::compiler::{
            FusedElementwiseDag, FusedExternalInputStride, FusedMicroInstruction,
            FusedOperandSource, InstructionAttrs, TpuInstructionBundle, TpuOpCode,
        };
        use crate::types::{FusionKind, FusionRegionId};

        let hal = Arc::new(SimulatedTpuHal::new(&TpuInitConfig::default()));
        let client = PjrtCoreClient::new(hal, ProcessIndex(0))?;
        let mk_sh = |et: ElementType, n: i64| Shape::new(et, vec![n], None, None);
        let sh_f32 = mk_sh(ElementType::F32, 4)?;
        let sh_s32 = mk_sh(ElementType::S32, 4)?;
        let d0 = client.buffer_from_host(DeviceId(0), sh_f32.clone(), &[1_u8; 16])?;
        let d1 = client.buffer_from_host(DeviceId(1), sh_f32.clone(), &[2_u8; 16])?;
        let s0 = [&d0];
        let s1 = [&d1];

        let mk_b = |opcode: TpuOpCode,
                    ops: &[usize],
                    out: usize,
                    attrs: InstructionAttrs|
         -> TpuInstructionBundle {
            TpuInstructionBundle {
                pc_offset: 0,
                opcode,
                operand_slots: ops.to_vec(),
                output_slot: out,
                sync_flag_id: 0,
                attrs,
            }
        };
        let alias_attrs = |target: &str| InstructionAttrs {
            custom_call_target: String::from(target),
            input_shapes: vec![sh_f32.clone()],
            output_shape: Some(sh_f32.clone()),
            ..InstructionAttrs::default()
        };
        let barrier = |slot: usize| {
            mk_b(
                TpuOpCode::AllReduceSumF32,
                &[slot],
                slot,
                InstructionAttrs {
                    input_shapes: vec![sh_f32.clone()],
                    output_shape: Some(sh_f32.clone()),
                    ..InstructionAttrs::default()
                },
            )
        };
        let dummy_dag = FusedElementwiseDag {
            kind: FusionKind::LoopElementwise,
            region_id: FusionRegionId(1),
            output_elems: 4,
            num_local_regs: 1,
            output_reg: 0,
            external_strides: vec![FusedExternalInputStride::contiguous(4)],
            ops: vec![FusedMicroInstruction {
                opcode: TpuOpCode::NegF32,
                dst_reg: 0,
                src0: FusedOperandSource::ExternalInput(0),
                src1: FusedOperandSource::InlineConstF32(0),
                src2: FusedOperandSource::InlineConstF32(0),
                cmp_dir: 0,
            }],
        };

        let base_loaded = client.compile_and_load(
            "mlir",
            br"module @spmd_alias { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { return %x : tensor<4xf32> } }",
            b"",
        )?;
        let mut p1 = base_loaded.executable.program.clone();
        p1.explicit_parameter_shardings.clear();
        p1.output_slots = vec![1];
        p1.instruction_bundles = vec![
            mk_b(TpuOpCode::Identity, &[0], 0, alias_attrs("")),
            mk_b(TpuOpCode::CustomCall, &[0], 2, alias_attrs("Sharding")),
            mk_b(
                TpuOpCode::Identity,
                &[2],
                3,
                InstructionAttrs {
                    extra_output_shapes: vec![sh_f32.clone()],
                    ..alias_attrs("")
                },
            ),
            barrier(3),
            mk_b(TpuOpCode::Identity, &[3], 1, alias_attrs("")),
            mk_b(
                TpuOpCode::FusedElementwise,
                &[1],
                4,
                InstructionAttrs {
                    fused_dag: Some(dummy_dag),
                    ..alias_attrs("")
                },
            ),
            barrier(1),
            mk_b(TpuOpCode::Identity, &[1], 4, InstructionAttrs::default()),
            barrier(1),
            mk_b(
                TpuOpCode::Convert,
                &[1],
                4,
                InstructionAttrs {
                    input_shapes: vec![sh_f32.clone()],
                    output_shape: Some(sh_s32),
                    ..InstructionAttrs::default()
                },
            ),
            barrier(1),
            mk_b(
                TpuOpCode::NegF32,
                &[1],
                4,
                alias_attrs("xla.sdy.GlobalToLocalShape"),
            ),
            barrier(1),
            mk_b(
                TpuOpCode::CustomCall,
                &[1],
                4,
                alias_attrs("UnknownSpmdCustomTarget"),
            ),
            mk_b(
                TpuOpCode::CustomCall,
                &[0],
                0,
                alias_attrs("SPMDFullToShardShape"),
            ),
            mk_b(
                TpuOpCode::CustomCall,
                &[0],
                5,
                alias_attrs("SPMDFullToShardShape"),
            ),
            mk_b(
                TpuOpCode::CustomCall,
                &[4],
                2,
                alias_attrs("SPMDFullToShardShape"),
            ),
            mk_b(
                TpuOpCode::CustomCall,
                &[1],
                1,
                alias_attrs("SPMDShardToFullShape"),
            ),
        ];
        let exec1 = PjrtCoreLoadedExecutable::new(
            PjrtCoreExecutable::new(p1),
            vec![DeviceId(0), DeviceId(1)],
            Arc::clone(&client.hal),
        );
        let r_cold = exec1.execute_all_devices(MemorySpaceId(0), &[&s0, &s1])?;
        assert_eq!(r_cold.len(), 2);
        let _ = crate::runtime_state::bump_hal_hbm_write_epoch();
        let r_warm = exec1.execute_all_devices(MemorySpaceId(0), &[&s0, &s1])?;
        assert_eq!(r_warm.len(), 2);

        let mut p2 = base_loaded.executable.program;
        p2.explicit_parameter_shardings.clear();
        p2.output_slots.clear();
        p2.instruction_bundles = vec![
            mk_b(TpuOpCode::Identity, &[0], 2, alias_attrs("")),
            barrier(2),
            mk_b(TpuOpCode::Identity, &[2], 3, alias_attrs("")),
            barrier(3),
            mk_b(TpuOpCode::Identity, &[3], 1, alias_attrs("")),
        ];
        let exec2 = PjrtCoreLoadedExecutable::new(
            PjrtCoreExecutable::new(p2),
            vec![DeviceId(0), DeviceId(1)],
            Arc::clone(&client.hal),
        );
        let r_empty_slots = exec2.execute_all_devices(MemorySpaceId(0), &[&s0, &s1])?;
        assert_eq!(r_empty_slots.len(), 2);

        // Cover stationary `Slice` memoization across all predicate branches:
        // 1) Span with ONLY stationary `Slice` (`active_span.is_empty()` on 2nd warm step)
        // 2) Span with stationary `Slice` + overwritten-later `Slice` + written-in-span `Slice`
        //    + multi-operand/extra-output `Slice` + donated (`register_buf_ids == 0`) `Slice`
        let sl_attrs = InstructionAttrs {
            input_shapes: vec![sh_f32.clone()],
            output_shape: Some(sh_f32.clone()),
            slice_starts: vec![0],
            slice_limits: vec![4],
            slice_strides: vec![1],
            ..InstructionAttrs::default()
        };
        let mut p_slice_only = exec2.executable.program;
        p_slice_only.output_slots = vec![5];
        p_slice_only.instruction_bundles = vec![
            mk_b(TpuOpCode::Slice, &[0], 4, sl_attrs.clone()),
            mk_b(
                TpuOpCode::AllReduceSumF32,
                &[4],
                5,
                InstructionAttrs {
                    input_shapes: vec![sh_f32.clone()],
                    output_shape: Some(sh_f32.clone()),
                    ..InstructionAttrs::default()
                },
            ),
        ];
        let exec_sl_only = PjrtCoreLoadedExecutable::new(
            PjrtCoreExecutable::new(p_slice_only),
            vec![DeviceId(0), DeviceId(1)],
            Arc::clone(&client.hal),
        );
        let _ = exec_sl_only.execute_all_devices(MemorySpaceId(0), &[&s0, &s1])?;
        let _ = crate::runtime_state::bump_hal_hbm_write_epoch();
        let _ = exec_sl_only.execute_all_devices(MemorySpaceId(0), &[&s0, &s1])?;

        let mut sl_extra_attrs = sl_attrs.clone();
        sl_extra_attrs.extra_output_shapes = vec![sh_f32.clone()];
        let mut p_slice_edges = exec_sl_only.executable.program;
        p_slice_edges.parameter_shapes = vec![sh_f32.clone(), sh_f32.clone()];
        p_slice_edges.buffer_donations = vec![crate::types::BufferDonationPair {
            param: crate::types::ParameterSlotIndex(1),
            output: crate::types::OutputSlotIndex(0),
            must_alias: false,
        }];
        p_slice_edges.instruction_bundles = vec![
            // Overwritten later in same span (`output_slot == 2` overwritten by `NegF32` -> slot 2)
            mk_b(TpuOpCode::Slice, &[0], 2, sl_attrs.clone()),
            mk_b(TpuOpCode::NegF32, &[0], 2, alias_attrs("")),
            // Reads `written_in_span` (`slot 2`)
            mk_b(TpuOpCode::Slice, &[2], 3, sl_attrs.clone()),
            // Multi-operand `Slice` (`operand_slots.len() != 1`)
            mk_b(TpuOpCode::Slice, &[0, 0], 4, sl_attrs.clone()),
            // Non-empty `extra_output_shapes`
            mk_b(TpuOpCode::Slice, &[0], 6, sl_extra_attrs),
            // Stationary `Slice` on immutable slot 0 (`already_memoized` hit on 2nd run while `active_span` non-empty)
            mk_b(TpuOpCode::Slice, &[0], 8, sl_attrs.clone()),
            // `Slice` on donated slot 1 (`register_buf_ids[1] == 0`)
            mk_b(TpuOpCode::Slice, &[1], 9, sl_attrs),
            mk_b(
                TpuOpCode::AllReduceSumF32,
                &[8],
                5,
                InstructionAttrs {
                    input_shapes: vec![sh_f32.clone()],
                    output_shape: Some(sh_f32.clone()),
                    ..InstructionAttrs::default()
                },
            ),
        ];
        let exec_sl_edges = PjrtCoreLoadedExecutable::new(
            PjrtCoreExecutable::new(p_slice_edges),
            vec![DeviceId(0), DeviceId(1)],
            Arc::clone(&client.hal),
        );
        let don_a0 = client.buffer_from_host(DeviceId(0), sh_f32.clone(), &[0_u8; 16])?;
        let don_a1 = client.buffer_from_host(DeviceId(1), sh_f32.clone(), &[0_u8; 16])?;
        let _ = exec_sl_edges
            .execute_all_devices(MemorySpaceId(0), &[&[&d0, &don_a0], &[&d1, &don_a1]])?;
        let don_b0 = client.buffer_from_host(DeviceId(0), sh_f32.clone(), &[0_u8; 16])?;
        let don_b1 = client.buffer_from_host(DeviceId(1), sh_f32, &[0_u8; 16])?;
        let _ = exec_sl_edges
            .execute_all_devices(MemorySpaceId(0), &[&[&d0, &don_b0], &[&d1, &don_b1]])?;

        d0.delete()?;
        d1.delete()?;
        Ok(())
    }

    /// Exercises `ephemeral_small_hbm_bucket`, `EphemeralSmallHbmPool`, `TpuHal`/`LinuxDeviceHal`/
    /// `HalBackend` ephemeral checkout/recycle, deferred `hbm_dirty` flushes, and SPMD output staging.
    #[test]
    #[allow(clippy::too_many_lines, clippy::similar_names)]
    fn test_ephemeral_small_hbm_pool_and_dirty_flush_branches() -> LibTpuResult<()> {
        use crate::compiler::{InstructionAttrs, TpuInstructionBundle, TpuOpCode};
        use crate::hal::{
            EphemeralSmallHbmPool, HalBackend, KernelDriverMode, LinuxDeviceHal,
            MockKernelSyscalls, VirtualVfioGasketDevice, ephemeral_small_hbm_bucket,
        };

        // 1. `ephemeral_small_hbm_bucket` & `EphemeralSmallHbmPool` edge cases.
        assert_eq!(
            ephemeral_small_hbm_bucket(ByteSize(128)),
            Some((0, ByteSize(4096)))
        );
        assert_eq!(
            ephemeral_small_hbm_bucket(ByteSize(8000)),
            Some((1, ByteSize(8192)))
        );
        assert_eq!(
            ephemeral_small_hbm_bucket(ByteSize(65_536)),
            Some((4, ByteSize(65_536)))
        );
        assert_eq!(
            ephemeral_small_hbm_bucket(ByteSize(131_072)),
            Some((5, ByteSize(131_072)))
        );
        assert_eq!(ephemeral_small_hbm_bucket(ByteSize(131_073)), None);

        let raw_pool = EphemeralSmallHbmPool::new();
        assert_eq!(raw_pool.try_checkout(9, DeviceId(0)), None);
        assert_eq!(raw_pool.try_checkout(0, DeviceId(0)), None);
        assert!(!raw_pool.try_recycle(9, DeviceId(0), DeviceAddress(0x1000)));
        assert!(raw_pool.try_recycle(0, DeviceId(1), DeviceAddress(0x2000)));
        assert_eq!(raw_pool.try_checkout(0, DeviceId(0)), None);
        for idx in 1..16_u64 {
            assert!(raw_pool.try_recycle(0, DeviceId(0), DeviceAddress(0x3000 + idx * 0x1000)));
        }
        assert!(!raw_pool.try_recycle(0, DeviceId(0), DeviceAddress(0x9_0000)));
        assert!(raw_pool.try_checkout(0, DeviceId(0)).is_some());
        assert_eq!(raw_pool.idle_bytes_for_device(DeviceId(0)), 14 * 4096);
        assert_eq!(raw_pool.idle_bytes_for_device(DeviceId(1)), 4096);
        assert_eq!(raw_pool.drain_all().len(), 15);
        assert_eq!(raw_pool.drain_all().len(), 0);

        // 2. Default `TpuHal`, `HalBackend::{Simulated, Linux}`, and non-emulated `LinuxDeviceHal`.
        let cfg = TpuInitConfig::default();
        let sim_backend = HalBackend::Simulated(SimulatedTpuHal::new(&cfg));
        let (sim_a, sim_b) =
            sim_backend.checkout_ephemeral_small_hbm(DeviceId(0), ByteSize(128))?;
        assert_eq!(sim_b, None);
        sim_backend.recycle_ephemeral_small_hbm(DeviceId(0), sim_a, 0)?;

        let vdev = VirtualVfioGasketDevice::from_config(&cfg);
        let linux_backend =
            HalBackend::Linux(LinuxDeviceHal::open(KernelDriverMode::Vfio, vdev, &cfg)?);
        let (lb_a, lb_b) =
            linux_backend.checkout_ephemeral_small_hbm(DeviceId(0), ByteSize(4096))?;
        assert_eq!(lb_b, Some(0));
        linux_backend.recycle_ephemeral_small_hbm(DeviceId(0), lb_a, 0)?;
        let (lb_reused, _) =
            linux_backend.checkout_ephemeral_small_hbm(DeviceId(0), ByteSize(4096))?;
        assert_eq!(lb_reused, lb_a);
        linux_backend.recycle_ephemeral_small_hbm(DeviceId(0), lb_reused, 0)?;
        let (lb_large, lb_large_b) =
            linux_backend.checkout_ephemeral_small_hbm(DeviceId(0), ByteSize(262_144))?;
        assert_eq!(lb_large_b, None);
        linux_backend.deallocate_device_memory(DeviceId(0), lb_large)?;
        assert!(
            linux_backend
                .checkout_ephemeral_small_hbm(DeviceId(99), ByteSize(4096))
                .is_err()
        );
        linux_backend.release_hardware_resources();

        let non_emu = LinuxDeviceHal::with_raw_fd(
            KernelDriverMode::Vfio,
            MockKernelSyscalls::new(65_536),
            77,
            &cfg,
        );
        let (ne_a, ne_b) = non_emu.checkout_ephemeral_small_hbm(DeviceId(0), ByteSize(128))?;
        assert_eq!(ne_b, None);
        non_emu.deallocate_device_memory(DeviceId(0), ne_a)?;

        // Overflow bucket on `LinuxDeviceHal` + `graceful_teardown_with_sysfs` non-empty drain.
        let vdev2 = VirtualVfioGasketDevice::from_config(&cfg);
        let lhal = Arc::new(LinuxDeviceHal::open(KernelDriverMode::Vfio, vdev2, &cfg)?);
        let mut checked_out = Vec::new();
        for _ in 0..17 {
            let (a, b) = lhal.checkout_ephemeral_small_hbm(DeviceId(0), ByteSize(128))?;
            assert_eq!(b, Some(0));
            checked_out.push(a);
        }
        for a in checked_out {
            lhal.recycle_ephemeral_small_hbm(DeviceId(0), a, 0)?;
        }
        assert!(
            lhal.recycle_ephemeral_small_hbm(DeviceId(0), DeviceAddress(0xdead_0000), 0)
                .is_err()
        );

        // 3. `PjrtCoreBuffer` ephemeral `copy_to_device`, epoch-independent dirty reads, bitcast,
        // `execute_on_device_fast_slots` flush (`Ok` + `Err`), `delete` (`Ok` + `Err`), and SPMD outputs.
        let lclient = PjrtCoreClient::new(Arc::clone(&lhal) as Arc<dyn TpuHal>, ProcessIndex(0))?;
        let sh4 = Shape::new(ElementType::F32, vec![4], None, None)?;
        let src = lclient.buffer_from_host(DeviceId(0), sh4.clone(), &[1_u8; 16])?;
        let ep_copy = src.copy_to_device(DeviceId(1), MemorySpaceId(3))?;
        let _ = crate::runtime_state::bump_hal_hbm_write_epoch();
        let mut host_sl = [0_u8; 16];
        assert_eq!(ep_copy.read_into_host_slice(&mut host_sl)?, 16);
        assert_eq!(host_sl, [1_u8; 16]);
        assert_eq!(ep_copy.to_host_bytes()?, vec![1_u8; 16]);
        let ep_chained = ep_copy.copy_to_device(DeviceId(0), MemorySpaceId(0))?;
        let bc_view = ep_chained.bitcast(ElementType::S32, vec![4])?;
        bc_view.delete()?;
        ep_chained.delete()?;

        // Zero-length buffer `copy_to_device` (`unpadded == 0` -> non-ephemeral fallback) + SPMD empty/large outputs.
        let sh0 = Shape::new(ElementType::F32, vec![0], None, None)?;
        let zbuf = lclient.buffer_from_host(DeviceId(0), sh0.clone(), &[])?;
        zbuf.cache_inline_small_bytes(&[]);
        let zcopy = zbuf.copy_to_device(DeviceId(1), MemorySpaceId(3))?;
        zcopy.delete()?;
        let _ = crate::runtime_state::bump_hal_hbm_write_epoch();
        let zcopy_stale = zbuf.copy_to_device(DeviceId(1), MemorySpaceId(3))?;
        zcopy_stale.delete()?;
        let stale_refreshed = src.copy_to_device(DeviceId(1), MemorySpaceId(3))?;
        stale_refreshed.delete()?;

        let add_exec = lclient.compile_and_load("mlir", b"module @add { stablehlo.add }", b"")?;
        let _ = src.to_host_bytes()?;
        let dirty_in0 = src.copy_to_device(DeviceId(0), MemorySpaceId(0))?;
        let dirty_in1 = src.copy_to_device(DeviceId(0), MemorySpaceId(0))?;
        let fast_outs = add_exec.execute_on_device_fast_slots(
            DeviceId(0),
            MemorySpaceId(0),
            &[&dirty_in0, &dirty_in1],
            &[],
        )?;
        for o in fast_outs {
            o.delete()?;
        }
        dirty_in0.delete()?;
        dirty_in1.delete()?;

        // Trigger `flush_dirty_hbm_if_needed` `Err` in `bitcast`, `execute_on_device_fast_slots`, and `delete` `Err`.
        let _ = src.to_host_bytes()?;
        let err_bc_buf = src.copy_to_device(DeviceId(0), MemorySpaceId(0))?;
        lhal.deallocate_device_memory(DeviceId(0), err_bc_buf.address)?;
        assert!(err_bc_buf.bitcast(ElementType::S32, vec![4]).is_err());

        let err_exec_buf = src.copy_to_device(DeviceId(0), MemorySpaceId(0))?;
        lhal.deallocate_device_memory(DeviceId(0), err_exec_buf.address)?;
        assert!(
            add_exec
                .execute_on_device_fast_slots(
                    DeviceId(0),
                    MemorySpaceId(0),
                    &[&err_exec_buf, &src],
                    &[],
                )
                .is_err()
        );

        let err_del_buf = src.copy_to_device(DeviceId(0), MemorySpaceId(0))?;
        // Fill bucket 0 BEFORE freeing `err_del_buf.address` so `err_del_buf.address` cannot be
        // re-issued by the buddy allocator and `err_del_buf.delete()` overflows into `Err`.
        let mut fillers = Vec::new();
        for _ in 0..16 {
            let (fa, _) = lhal.checkout_ephemeral_small_hbm(DeviceId(0), ByteSize(128))?;
            fillers.push(fa);
        }
        for fa in fillers {
            lhal.recycle_ephemeral_small_hbm(DeviceId(0), fa, 0)?;
        }
        lhal.deallocate_device_memory(DeviceId(0), err_del_buf.address)?;
        assert!(err_del_buf.delete().is_err());

        // SPMD output staging: `> 64 KiB` output, `0`-byte output, and invalid-device `checkout_ephemeral_small_hbm` `Err`.
        let sh_big = Shape::new(ElementType::U8, vec![80_000], None, None)?;
        let big0 = lclient.buffer_from_host(DeviceId(0), sh_big.clone(), &vec![2_u8; 80_000])?;
        let big1 = lclient.buffer_from_host(DeviceId(1), sh_big.clone(), &vec![2_u8; 80_000])?;
        let mk_ar_prog = |sh: &Shape| CompiledProgram {
            name: String::from("spmd_stage_test"),
            opcode: TpuOpCode::AllReduceSumF32,
            parameter_shapes: vec![sh.clone()],
            output_shapes: vec![sh.clone()],
            output_slots: vec![1],
            instruction_bundles: vec![TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::AllReduceSumF32,
                operand_slots: vec![0],
                output_slot: 1,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![sh.clone()],
                    output_shape: Some(sh.clone()),
                    ..InstructionAttrs::default()
                },
            }],
            ..add_exec.executable.program.clone()
        };
        let exec_big = PjrtCoreLoadedExecutable::new(
            PjrtCoreExecutable::new(mk_ar_prog(&sh_big)),
            vec![DeviceId(0), DeviceId(1)],
            Arc::clone(&lclient.hal),
        );
        for dev_outs in exec_big.execute_all_devices(MemorySpaceId(0), &[&[&big0], &[&big1]])? {
            for b in dev_outs {
                assert_eq!(b.to_host_bytes()?.len(), 80_000);
                b.delete()?;
            }
        }
        let z1 = lclient.buffer_from_host(DeviceId(1), sh0.clone(), &[])?;
        let exec_zero = PjrtCoreLoadedExecutable::new(
            PjrtCoreExecutable::new(mk_ar_prog(&sh0)),
            vec![DeviceId(0), DeviceId(1)],
            Arc::clone(&lclient.hal),
        );
        for dev_outs in exec_zero.execute_all_devices(MemorySpaceId(0), &[&[&zbuf], &[&z1]])? {
            for b in dev_outs {
                b.delete()?;
            }
        }
        let exec_bad_dev = PjrtCoreLoadedExecutable::new(
            PjrtCoreExecutable::new(mk_ar_prog(&sh4)),
            vec![DeviceId(0), DeviceId(99)],
            Arc::clone(&lclient.hal),
        );
        assert!(
            exec_bad_dev
                .execute_all_devices(MemorySpaceId(0), &[&[&src], &[&ep_copy]])
                .is_err()
        );

        big0.delete()?;
        big1.delete()?;
        zbuf.delete()?;
        z1.delete()?;
        ep_copy.delete()?;
        src.delete()?;

        // Phase 2 §5.2 `load_buffer_from_file_p2p` + `PjrtCoreAsyncTransferManager::transfer_file_slice_p2p`
        let p2p_tmp = std::env::temp_dir().join(format!("libtpu_pjrt_p2p_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&p2p_tmp);
        let p2p_file = p2p_tmp.join("shard.safetensors");
        let f32_payload: Vec<u8> = [1.5_f32, -2.5_f32, 3.25_f32, 8.0_f32]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let mut padded_file = vec![0_u8; 4096];
        padded_file.extend_from_slice(&f32_payload);
        let _ = std::fs::write(&p2p_file, &padded_file);
        let _ = lhal.pre_pin_bar2_hugepage_windows(2_097_152)?;
        let (p2p_buf, p2p_rep) =
            lclient.load_buffer_from_file_p2p(DeviceId(0), sh4.clone(), &p2p_file, 4096, false)?;
        assert_eq!(p2p_rep.bytes_transferred, 16);
        assert_eq!(p2p_buf.to_host_bytes()?, f32_payload);
        p2p_buf.delete()?;

        // Strict P2P failure on missing/unaligned file cleans up allocated HBM cleanly
        assert!(
            lclient
                .load_buffer_from_file_p2p(DeviceId(0), sh4.clone(), &p2p_file, 13, true)
                .is_err()
        );
        let tm = PjrtCoreAsyncTransferManager::create(
            DeviceId(0),
            MemorySpaceId(0),
            vec![sh4],
            &lclient.hal,
        )?;
        assert!(
            tm.transfer_file_slice_p2p(99, &p2p_file, 4096, false)
                .is_err()
        );
        let tm_rep = tm.transfer_file_slice_p2p(0, &p2p_file, 4096, false)?;
        assert_eq!(tm_rep.bytes_transferred, 16);
        let tm_buf = tm.retrieve_buffer(0)?;
        assert_eq!(tm_buf.to_host_bytes()?, f32_payload);

        {
            /// Mock `SyscallProvider` reporting `SamePciSwitchAcsCleared` for zero-copy `P2P` testing.
            #[derive(Debug)]
            struct ZeroCopySyscalls(MockKernelSyscalls);
            impl crate::hal::SyscallProvider for ZeroCopySyscalls {
                fn open_device(&self, path: &str) -> LibTpuResult<i32> {
                    self.0.open_device(path)
                }
                fn ioctl_device(
                    &self,
                    fd: i32,
                    request: u64,
                    payload_size: usize,
                ) -> LibTpuResult<i32> {
                    self.0.ioctl_device(fd, request, payload_size)
                }
                fn close_device(&self, fd: i32) -> LibTpuResult<()> {
                    self.0.close_device(fd)
                }
                fn probe_sysfs_pci_p2p_topology(
                    &self,
                    _sysfs_root: &std::path::Path,
                    _peer_bdf: &str,
                    _tpu_bdf: &str,
                ) -> crate::types::PcieP2pDistanceClass {
                    crate::types::PcieP2pDistanceClass::SamePciSwitchAcsCleared
                }
            }
            let zc_hal = Arc::new(LinuxDeviceHal::with_raw_fd(
                KernelDriverMode::Vfio,
                ZeroCopySyscalls(MockKernelSyscalls::new(65_536)),
                77,
                &cfg,
            ));
            let _ = zc_hal.pre_pin_bar2_hugepage_windows(2_097_152)?;
            let zc_client =
                PjrtCoreClient::new(Arc::clone(&zc_hal) as Arc<dyn TpuHal>, ProcessIndex(0))?;
            let (zc_buf, zc_rep) =
                zc_client.load_buffer_from_file_p2p(DeviceId(0), sh0, &p2p_file, 0, true)?;
            assert!(zc_rep.used_zero_copy_p2p);
            assert_eq!(
                zc_buf.host_pin_mode,
                crate::types::HostBufferPinMode::ZeroCopyBorrowed
            );
            zc_buf.delete()?;

            // Phase 2 §5.3 `load_safetensors_sharded_p2p` (ReplicatedAllChips, RowShardedAxis0, ColumnShardedAxis1, ZeroCopy + Fallback + Error)
            let st_path = p2p_tmp.join("sharded_4chip.safetensors");
            let mat_vals: [f32; 8] = [1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0]; // shape [2, 4]
            let mut mat_bytes = Vec::with_capacity(32);
            for v in mat_vals {
                mat_bytes.extend_from_slice(&v.to_le_bytes());
            }
            let st_img = crate::hal::encode_safetensors_checkpoint_bytes(&[
                ("weight", "F32", &[2, 4], &mat_bytes),
                ("empty_col", "F32", &[0, 2], &[]),
            ]);
            std::fs::write(&st_path, &st_img).map_err(|e| LibTpuError::HardwareIoError {
                operation: "write",
                errno: 5,
                message: e.to_string(),
            })?;

            let rep_bufs = lclient.load_safetensors_sharded_p2p(
                &st_path,
                "weight",
                &[DeviceId(0), DeviceId(1)],
                crate::types::CheckpointShardPlacementSpec::ReplicatedAllChips,
                false,
            )?;
            assert_eq!(rep_bufs.len(), 2);
            for b in &rep_bufs {
                assert_eq!(b.to_host_bytes()?, mat_bytes);
            }

            let row_bufs = lclient.load_safetensors_sharded_p2p(
                &st_path,
                "weight",
                &[DeviceId(0), DeviceId(1)],
                crate::types::CheckpointShardPlacementSpec::RowShardedAxis0,
                false,
            )?;
            assert_eq!(row_bufs.len(), 2);
            assert_eq!(
                row_bufs.first().map(PjrtCoreBuffer::to_host_bytes),
                Some(Ok(mat_bytes.get(..16).unwrap_or(&[]).to_vec()))
            );
            assert_eq!(
                row_bufs.get(1).map(PjrtCoreBuffer::to_host_bytes),
                Some(Ok(mat_bytes.get(16..).unwrap_or(&[]).to_vec()))
            );

            let col_bufs = lclient.load_safetensors_sharded_p2p(
                &st_path,
                "weight",
                &[DeviceId(0), DeviceId(1)],
                crate::types::CheckpointShardPlacementSpec::ColumnShardedAxis1,
                false,
            )?;
            assert_eq!(col_bufs.len(), 2);
            let mut expected_col0 = Vec::new();
            for v in [1.0_f32, 2.0, 10.0, 20.0] {
                expected_col0.extend_from_slice(&v.to_le_bytes());
            }
            let mut expected_col1 = Vec::new();
            for v in [3.0_f32, 4.0, 30.0, 40.0] {
                expected_col1.extend_from_slice(&v.to_le_bytes());
            }
            assert_eq!(
                col_bufs.first().map(PjrtCoreBuffer::to_host_bytes),
                Some(Ok(expected_col0))
            );
            assert_eq!(
                col_bufs.get(1).map(PjrtCoreBuffer::to_host_bytes),
                Some(Ok(expected_col1))
            );

            // Empty 0-row column sharded + strict_p2p error rollback on ColumnShardedAxis1 + zero-copy ColumnShardedAxis1
            let empty_col_bufs = lclient.load_safetensors_sharded_p2p(
                &st_path,
                "empty_col",
                &[DeviceId(0), DeviceId(1)],
                crate::types::CheckpointShardPlacementSpec::ColumnShardedAxis1,
                false,
            )?;
            assert_eq!(empty_col_bufs.len(), 2);

            assert!(
                lclient
                    .load_safetensors_sharded_p2p(
                        &st_path,
                        "weight",
                        &[DeviceId(0), DeviceId(1)],
                        crate::types::CheckpointShardPlacementSpec::ColumnShardedAxis1,
                        true,
                    )
                    .is_err()
            );

            // Also cover ZeroCopyBorrowed branch on ColumnShardedAxis1 with `zc_client` when 4 KiB-aligned!
            let aligned_hdr_pad = "p".repeat(3950);
            let mut aligned_json = format!(
                r#"{{"__metadata__":{{"pad":"{aligned_hdr_pad}"}},"w":{{"dtype":"F32","shape":[1,1],"data_offsets":[0,4]}}}}"#
            );
            while ((8 + aligned_json.len()) % 4096) != 0 {
                aligned_json.push(' ');
            }
            let mut aligned_st = (aligned_json.len() as u64).to_le_bytes().to_vec();
            aligned_st.extend_from_slice(aligned_json.as_bytes());
            aligned_st.extend_from_slice(&7.25_f32.to_le_bytes());
            let aligned_st_path = p2p_tmp.join("aligned_zc.safetensors");
            let _ = std::fs::write(&aligned_st_path, &aligned_st);
            let zc_col = zc_client.load_safetensors_sharded_p2p(
                &aligned_st_path,
                "w",
                &[DeviceId(0)],
                crate::types::CheckpointShardPlacementSpec::ColumnShardedAxis1,
                true,
            )?;
            assert_eq!(
                zc_col.first().map(|b| b.host_pin_mode),
                Some(crate::types::HostBufferPinMode::ZeroCopyBorrowed)
            );
        }

        let _ = std::fs::remove_dir_all(&p2p_tmp);

        let _ = lhal.graceful_teardown_with_sysfs(None)?;
        Ok(())
    }

    /// Exercises fused single-launch `HardwareAsyncDmaRing` 4-device `AllReduceSumF32` fast-path
    /// and fallback collective predicates, `> 16`-device non-lightweight SPMD parallel worker
    /// dispatch, large-buffer `copy_to_device` D2D failure propagation, and missing-tensor
    /// `load_safetensors_sharded_p2p` error propagation.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if simulated client initialization, buffer creation, or expected-ok
    /// multi-device collective execution fails.
    #[test]
    #[allow(clippy::too_many_lines, clippy::similar_names)]
    fn test_pjrt_fused_dma_ring_collectives_large_mesh_and_d2d_safetensors_errors()
    -> LibTpuResult<()> {
        use crate::compiler::{InstructionAttrs, TpuInstructionBundle, TpuOpCode};
        use crate::hal::encode_safetensors_checkpoint_bytes;
        use crate::types::{
            CheckpointShardPlacementSpec, ChipCoordinates, CollectiveReductionOp, TpuGeneration,
        };

        let hal = Arc::new(SimulatedTpuHal::new(&TpuInitConfig {
            generation: TpuGeneration::V6e,
            chips_per_host_bounds: ChipCoordinates::new(3, 3, 2),
            ..TpuInitConfig::default()
        }));
        let client = PjrtCoreClient::new(hal, ProcessIndex(0))?;
        let base_exec = client.compile_and_load("mlir", b"module @add { stablehlo.add }", b"")?;
        let base_prog = base_exec.executable.program;

        // 1. Large-buffer (`> MAX_INLINE_SMALL_TENSOR_BYTES`) `copy_to_device` D2D failure (`?` on L1066)
        let big_f32_sh = Shape::new(ElementType::F32, vec![16_385], None, None)?;
        let bogus_big = PjrtCoreBuffer::new(
            DeviceId(0),
            MemorySpaceId(0),
            big_f32_sh,
            DeviceAddress(0xDEAD_BEEF_0000),
            Arc::clone(&client.hal),
        );
        assert!(
            bogus_big
                .copy_to_device(DeviceId(1), MemorySpaceId(0))
                .is_err()
        );

        // 2. Missing tensor name in `load_safetensors_sharded_p2p` (`?` on L4373)
        let st_tmp =
            std::env::temp_dir().join(format!("libtpu_pjrt_st_cov_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&st_tmp);
        let st_file = st_tmp.join("cov.safetensors");
        let st_bytes = encode_safetensors_checkpoint_bytes(&[(
            "present",
            "F32",
            &[1],
            &1.0_f32.to_le_bytes(),
        )]);
        let _ = std::fs::write(&st_file, &st_bytes);
        assert!(
            client
                .load_safetensors_sharded_p2p(
                    &st_file,
                    "missing_tensor",
                    &[DeviceId(0)],
                    CheckpointShardPlacementSpec::ReplicatedAllChips,
                    false,
                )
                .is_err()
        );
        let _ = std::fs::remove_dir_all(&st_tmp);

        // Build a heavy `DotGeneralF32` bundle (`out_elems = 1024`, `k_mult = 2048` => `2,097,152 >= 2,097,152`)
        // so `is_lightweight_spmd_span` evaluates to `false` with tiny memory footprint.
        let dot_lhs_sh = Shape::new(ElementType::F32, vec![32, 2048], None, None)?;
        let dot_rhs_sh = Shape::new(ElementType::F32, vec![2048, 32], None, None)?;
        let dot_out_sh = Shape::new(ElementType::F32, vec![32, 32], None, None)?;
        let heavy_dot = TpuInstructionBundle {
            pc_offset: 64,
            opcode: TpuOpCode::DotGeneralF32,
            operand_slots: vec![2, 3],
            output_slot: 4,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![dot_lhs_sh, dot_rhs_sh],
                output_shape: Some(dot_out_sh),
                ..InstructionAttrs::default()
            },
        };

        let u32_1_sh = Shape::new(ElementType::U32, vec![1], None, None)?;
        let f32_1_sh = Shape::new(ElementType::F32, vec![1], None, None)?;
        let f32_0_sh = Shape::new(ElementType::F32, vec![0], None, None)?;
        let s32_1_sh = Shape::new(ElementType::S32, vec![1], None, None)?;
        let u8_3_sh = Shape::new(ElementType::U8, vec![3], None, None)?;

        let replica_id_bundle = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::ReplicaId,
            operand_slots: Vec::new(),
            output_slot: 1,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                output_shape: Some(u32_1_sh.clone()),
                ..InstructionAttrs::default()
            },
        };

        // 3. `num_devs = 18 > 16` (`can_fuse_single_launch_dma_ring == false`) + `!is_lightweight_spmd_span`
        //    covers `L2992(F)`, `L3305(F)`, and the parallel worker closure at `L3325..3349`.
        let devs18: Vec<DeviceId> = (0..18_u32).map(DeviceId).collect();
        let prog_18 = CompiledProgram {
            name: String::from("spmd_18_heavy"),
            opcode: TpuOpCode::ReplicaId,
            parameter_shapes: Vec::new(),
            output_shapes: vec![u32_1_sh.clone()],
            output_slots: vec![1],
            instruction_bundles: vec![heavy_dot.clone(), replica_id_bundle.clone()],
            ..base_prog.clone()
        };
        let exec_18 = PjrtCoreLoadedExecutable::new(
            PjrtCoreExecutable::new(prog_18),
            devs18,
            Arc::clone(&client.hal),
        );
        let empty_18: [&[&PjrtCoreBuffer]; 18] = [&[]; 18];
        let outs_18 = exec_18.execute_all_devices(MemorySpaceId(0), &empty_18)?;
        assert_eq!(outs_18.len(), 18);

        // 4. Fused `can_fuse_single_launch_dma_ring == true`: `fast_f32_sum4` (`output_slots` non-empty & empty)
        //    plus collective-first (`span_end == cur`) and trailing non-collective (`bundles.get(cur) == None`).
        let devs4 = vec![DeviceId(0), DeviceId(1), DeviceId(2), DeviceId(3)];
        let devs2 = vec![DeviceId(0), DeviceId(1)];
        let f0 = client.buffer_from_host(DeviceId(0), f32_1_sh.clone(), &1.0_f32.to_le_bytes())?;
        let f1 = client.buffer_from_host(DeviceId(1), f32_1_sh.clone(), &2.0_f32.to_le_bytes())?;
        let f2 = client.buffer_from_host(DeviceId(2), f32_1_sh.clone(), &3.0_f32.to_le_bytes())?;
        let f3 = client.buffer_from_host(DeviceId(3), f32_1_sh.clone(), &4.0_f32.to_le_bytes())?;
        let f_inputs: [&[&PjrtCoreBuffer]; 4] = [&[&f0], &[&f1], &[&f2], &[&f3]];

        let ar_f32_sum = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::AllReduceSumF32,
            operand_slots: vec![0],
            output_slot: 1,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![f32_1_sh.clone()],
                output_shape: Some(f32_1_sh.clone()),
                reduce_op_kind: CollectiveReductionOp::Sum,
                ..InstructionAttrs::default()
            },
        };
        let prog_sum4_trailing = CompiledProgram {
            name: String::from("sum4_trailing_dot"),
            opcode: TpuOpCode::AllReduceSumF32,
            parameter_shapes: vec![f32_1_sh.clone()],
            output_shapes: vec![f32_1_sh.clone()],
            output_slots: vec![1],
            instruction_bundles: vec![ar_f32_sum.clone(), heavy_dot.clone()],
            ..base_prog.clone()
        };
        let exec_sum4_trailing = PjrtCoreLoadedExecutable::new(
            PjrtCoreExecutable::new(prog_sum4_trailing),
            devs4.clone(),
            Arc::clone(&client.hal),
        );
        let sum4_outs = exec_sum4_trailing.execute_all_devices(MemorySpaceId(0), &f_inputs)?;
        assert_eq!(
            sum4_outs
                .first()
                .and_then(|v| v.first())
                .map(PjrtCoreBuffer::to_host_bytes),
            Some(Ok(10.0_f32.to_le_bytes().to_vec()))
        );

        // `fast_f32_sum4` with `prog.output_slots.is_empty()` (`L3136(T)`)
        let prog_sum4_no_slots = CompiledProgram {
            name: String::from("sum4_empty_output_slots"),
            opcode: TpuOpCode::AllReduceSumF32,
            parameter_shapes: vec![f32_1_sh.clone()],
            output_shapes: vec![f32_1_sh.clone()],
            output_slots: Vec::new(),
            instruction_bundles: vec![heavy_dot.clone(), ar_f32_sum.clone()],
            ..base_prog.clone()
        };
        let exec_sum4_no_slots = PjrtCoreLoadedExecutable::new(
            PjrtCoreExecutable::new(prog_sum4_no_slots),
            devs4.clone(),
            Arc::clone(&client.hal),
        );
        let sum4_empty_slots_outs =
            exec_sum4_no_slots.execute_all_devices(MemorySpaceId(0), &f_inputs)?;
        assert_eq!(sum4_empty_slots_outs.len(), 4);

        // 5. Fallback collective branches inside `can_fuse_single_launch_dma_ring`:
        // (a) `num_devs == 2 != 4` (`L3089(F)`), `l == 0` (`L3149(T)`), `output_slots.is_empty()` (`L3171(T)`)
        let prog_rep2 = CompiledProgram {
            name: String::from("rep2_empty_slots"),
            opcode: TpuOpCode::ReplicaId,
            parameter_shapes: Vec::new(),
            output_shapes: vec![u32_1_sh.clone()],
            output_slots: Vec::new(),
            instruction_bundles: vec![heavy_dot.clone(), replica_id_bundle.clone()],
            ..base_prog.clone()
        };
        let exec_rep2 = PjrtCoreLoadedExecutable::new(
            PjrtCoreExecutable::new(prog_rep2),
            devs2,
            Arc::clone(&client.hal),
        );
        assert_eq!(
            exec_rep2
                .execute_all_devices(MemorySpaceId(0), &[&[], &[]])?
                .len(),
            2
        );

        // (b) `num_devs == 4`, `opcode != AllReduceSumF32` (`L3090(F)`)
        let prog_rep4 = CompiledProgram {
            name: String::from("rep4"),
            opcode: TpuOpCode::ReplicaId,
            parameter_shapes: Vec::new(),
            output_shapes: vec![u32_1_sh],
            output_slots: vec![1],
            instruction_bundles: vec![replica_id_bundle, heavy_dot.clone()],
            ..base_prog.clone()
        };
        let exec_rep4 = PjrtCoreLoadedExecutable::new(
            PjrtCoreExecutable::new(prog_rep4),
            devs4.clone(),
            Arc::clone(&client.hal),
        );
        assert_eq!(
            exec_rep4
                .execute_all_devices(MemorySpaceId(0), &[&[], &[], &[], &[]])?
                .len(),
            4
        );

        // (c) `elem_ty == S32 != F32` (`L3091(F)`)
        let s0 = client.buffer_from_host(DeviceId(0), s32_1_sh.clone(), &5_i32.to_le_bytes())?;
        let s1 = client.buffer_from_host(DeviceId(1), s32_1_sh.clone(), &6_i32.to_le_bytes())?;
        let s2 = client.buffer_from_host(DeviceId(2), s32_1_sh.clone(), &7_i32.to_le_bytes())?;
        let s3 = client.buffer_from_host(DeviceId(3), s32_1_sh.clone(), &8_i32.to_le_bytes())?;
        let mut ar_s32 = ar_f32_sum.clone();
        ar_s32.attrs.input_shapes = vec![s32_1_sh.clone()];
        ar_s32.attrs.output_shape = Some(s32_1_sh.clone());
        let exec_s32 = PjrtCoreLoadedExecutable::new(
            PjrtCoreExecutable::new(CompiledProgram {
                name: String::from("ar_s32_4"),
                parameter_shapes: vec![s32_1_sh.clone()],
                output_shapes: vec![s32_1_sh],
                output_slots: vec![1],
                instruction_bundles: vec![ar_s32, heavy_dot.clone()],
                ..base_prog.clone()
            }),
            devs4.clone(),
            Arc::clone(&client.hal),
        );
        assert_eq!(
            exec_s32
                .execute_all_devices(MemorySpaceId(0), &[&[&s0], &[&s1], &[&s2], &[&s3]])?
                .len(),
            4
        );

        // (d) `reduce_op_kind == Max != Sum` (`L3092(F)`)
        let mut ar_max = ar_f32_sum.clone();
        ar_max.attrs.reduce_op_kind = CollectiveReductionOp::Max;
        let exec_max = PjrtCoreLoadedExecutable::new(
            PjrtCoreExecutable::new(CompiledProgram {
                name: String::from("ar_max_4"),
                parameter_shapes: vec![f32_1_sh.clone()],
                output_shapes: vec![f32_1_sh.clone()],
                output_slots: vec![1],
                instruction_bundles: vec![ar_max, heavy_dot.clone()],
                ..base_prog.clone()
            }),
            devs4.clone(),
            Arc::clone(&client.hal),
        );
        assert_eq!(
            exec_max
                .execute_all_devices(MemorySpaceId(0), &f_inputs)?
                .len(),
            4
        );

        // (e) `src_len == 0` (`L3094(F)`)
        let mut ar_zero_len = ar_f32_sum.clone();
        ar_zero_len.attrs.input_shapes = vec![f32_0_sh.clone()];
        ar_zero_len.attrs.output_shape = Some(f32_0_sh.clone());
        let exec_zero_len = PjrtCoreLoadedExecutable::new(
            PjrtCoreExecutable::new(CompiledProgram {
                name: String::from("ar_zero_4"),
                parameter_shapes: Vec::new(),
                output_shapes: vec![f32_0_sh],
                output_slots: vec![1],
                instruction_bundles: vec![ar_zero_len, heavy_dot.clone()],
                ..base_prog.clone()
            }),
            devs4.clone(),
            Arc::clone(&client.hal),
        );
        assert_eq!(
            exec_zero_len
                .execute_all_devices(MemorySpaceId(0), &[&[], &[], &[], &[]])?
                .len(),
            4
        );

        // (f) `src_len == 3` (`(src_len % 4) != 0`, `L3095(F)`)
        let u0 = client.buffer_from_host(DeviceId(0), u8_3_sh.clone(), &[1, 2, 3])?;
        let u1 = client.buffer_from_host(DeviceId(1), u8_3_sh.clone(), &[1, 2, 3])?;
        let u2 = client.buffer_from_host(DeviceId(2), u8_3_sh.clone(), &[1, 2, 3])?;
        let u3 = client.buffer_from_host(DeviceId(3), u8_3_sh.clone(), &[1, 2, 3])?;
        let exec_odd_bytes = PjrtCoreLoadedExecutable::new(
            PjrtCoreExecutable::new(CompiledProgram {
                name: String::from("ar_3bytes_4"),
                parameter_shapes: vec![u8_3_sh],
                output_shapes: vec![f32_1_sh.clone()],
                output_slots: vec![1],
                instruction_bundles: vec![ar_f32_sum.clone(), heavy_dot.clone()],
                ..base_prog.clone()
            }),
            devs4.clone(),
            Arc::clone(&client.hal),
        );
        assert_eq!(
            exec_odd_bytes
                .execute_all_devices(MemorySpaceId(0), &[&[&u0], &[&u1], &[&u2], &[&u3]])?
                .len(),
            4
        );

        // (g) `output_shape: None` (`shared_reduce_len == 0 < src_len`, `L3096(F)`) + subgroup `replica_groups`
        assert!(PjrtCoreLoadedExecutable::is_full_world_4_replica_sum_groups(&[]));
        assert!(PjrtCoreLoadedExecutable::is_full_world_4_replica_sum_groups(&[vec![0, 1, 2, 3]]));
        assert!(!PjrtCoreLoadedExecutable::is_full_world_4_replica_sum_groups(&[vec![0, 1]]));
        let mut ar_subgrp = ar_f32_sum.clone();
        ar_subgrp.attrs.replica_groups = vec![vec![0, 1], vec![2, 3]];
        let exec_subgrp = PjrtCoreLoadedExecutable::new(
            PjrtCoreExecutable::new(CompiledProgram {
                name: String::from("ar_subgrp_4"),
                parameter_shapes: vec![f32_1_sh.clone()],
                output_shapes: vec![f32_1_sh.clone()],
                output_slots: vec![1],
                instruction_bundles: vec![ar_subgrp, heavy_dot.clone()],
                ..base_prog.clone()
            }),
            devs4.clone(),
            Arc::clone(&client.hal),
        );
        assert_eq!(
            exec_subgrp
                .execute_all_devices(MemorySpaceId(0), &f_inputs)?
                .len(),
            4
        );
        let mut ar_no_out_sh = ar_f32_sum;
        ar_no_out_sh.attrs.output_shape = None;
        let exec_no_out_sh = PjrtCoreLoadedExecutable::new(
            PjrtCoreExecutable::new(CompiledProgram {
                name: String::from("ar_no_out_sh_4"),
                parameter_shapes: vec![f32_1_sh.clone()],
                output_shapes: vec![f32_1_sh.clone(), f32_1_sh],
                output_slots: vec![1, 1],
                instruction_bundles: vec![ar_no_out_sh, heavy_dot],
                ..base_prog
            }),
            devs4,
            Arc::clone(&client.hal),
        );
        assert_eq!(
            exec_no_out_sh
                .execute_all_devices(MemorySpaceId(0), &f_inputs)?
                .len(),
            4
        );
        let ep_before = crate::runtime_state::current_hal_hbm_write_epoch();
        let host_4k = vec![0x3F_u8; 4096];
        let b4k_a = client.buffer_from_host(
            DeviceId(0),
            Shape::new(ElementType::Bf16, vec![32, 64], None, None)?,
            &host_4k,
        )?;
        let b4k_b = client.buffer_from_host(
            DeviceId(1),
            Shape::new(ElementType::Bf16, vec![32, 64], None, None)?,
            &host_4k,
        )?;
        assert!(crate::runtime_state::current_hal_hbm_write_epoch() >= ep_before);
        assert_eq!(
            b4k_a.content_lineage_id.load(Ordering::Relaxed),
            b4k_b.content_lineage_id.load(Ordering::Relaxed),
        );
        assert!(b4k_a.content_lineage_id.load(Ordering::Relaxed) >= (1_u64 << 63));
        let host_128k = vec![0x3F_u8; 131_072];
        let b128k = client.buffer_from_host(
            DeviceId(0),
            Shape::new(ElementType::Bf16, vec![256, 256], None, None)?,
            &host_128k,
        )?;
        assert!(b128k.content_lineage_id.load(Ordering::Relaxed) < (1_u64 << 63));

        // (h) Deferred large (`>= 262_144` B) donated SPMD output round-trip:
        // covers `new_deferred_hbm`, `take_deferred_hbm_vec_for_donation` (unique & shared `Arc`),
        // `to_host_bytes`, `read_into_host_slice`, `copy_to_device` (`flush_dirty_hbm_if_needed`),
        // and `delete` (`recycle_large_hbm_slab`).
        let big_sh = Shape::new(ElementType::F32, vec![65_536], None, None)?; // 262,144 B
        let big_init = vec![3_u8; 262_144];
        let mut big_ar = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::AllReduceSumF32,
            operand_slots: vec![0],
            output_slot: 0,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![big_sh.clone()],
                output_shape: Some(big_sh.clone()),
                ..InstructionAttrs::default()
            },
        };
        big_ar.attrs.reduce_op_kind = CollectiveReductionOp::Max;
        let exec_big_don = PjrtCoreLoadedExecutable::new(
            PjrtCoreExecutable::new(CompiledProgram {
                name: String::from("big_spmd_donated"),
                opcode: TpuOpCode::AllReduceSumF32,
                parameter_shapes: vec![big_sh.clone()],
                output_shapes: vec![big_sh.clone()],
                output_slots: vec![0],
                buffer_donations: vec![crate::types::BufferDonationPair::new(
                    crate::types::ParameterSlotIndex(0),
                    crate::types::OutputSlotIndex(0),
                    false,
                )],
                instruction_bundles: vec![big_ar],
                ..CompiledProgram::compile(
                    "mlir",
                    b"module { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { return %x : tensor<4xf32> } }",
                    b"",
                )?
            }),
            vec![DeviceId(0), DeviceId(1)],
            Arc::clone(&client.hal),
        );
        let d0 = client.buffer_from_host(DeviceId(0), big_sh.clone(), &big_init)?;
        let d1 = client.buffer_from_host(DeviceId(1), big_sh, &big_init)?;
        let step1_outs = exec_big_don.execute_all_devices(MemorySpaceId(0), &[&[&d0], &[&d1]])?;
        let s1_0 = step1_outs.first().and_then(|v| v.first()).ok_or_else(|| {
            LibTpuError::InvalidArgument {
                parameter: "s1_0",
                reason: String::from("missing shard 0"),
            }
        })?;
        let s1_1 = step1_outs.get(1).and_then(|v| v.first()).ok_or_else(|| {
            LibTpuError::InvalidArgument {
                parameter: "s1_1",
                reason: String::from("missing shard 1"),
            }
        })?;
        assert_eq!(s1_0.to_host_bytes()?.len(), 262_144);
        let mut probe8 = [0_u8; 8];
        assert_eq!(s1_0.read_into_host_slice(&mut probe8)?, 8);
        let extra_shared = s1_1.deferred_hbm_bytes.lock().clone();
        let step2_outs = exec_big_don.execute_all_devices(MemorySpaceId(0), &[&[s1_0], &[s1_1]])?;
        drop(extra_shared);
        for (s_idx, dev_vec) in step2_outs.into_iter().enumerate() {
            for b in dev_vec {
                let copied = b.copy_to_device(DeviceId(0), MemorySpaceId(0))?;
                copied.delete()?;
                let held_on_del = (s_idx == 1).then(|| b.deferred_hbm_bytes.lock().clone());
                b.delete()?;
                drop(held_on_del);
            }
        }

        // (i) Stationary alias (`src == dst` & `src != dst`), overwritten alias, stationary `Slice`
        //     memoization across cold/warm runs, in-place collective (`src_slot == cb.output_slot`),
        //     and dead collective operand recycling (`slot_last_uses.get(src_slot) == Some(&cur)`).
        let f32_4_sh = Shape::new(ElementType::F32, vec![4], None, None)?;
        let f32_2_sh = Shape::new(ElementType::F32, vec![2], None, None)?;
        let alias_self = TpuInstructionBundle {
            pc_offset: 1,
            opcode: TpuOpCode::Identity,
            operand_slots: vec![0],
            output_slot: 0,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![f32_4_sh.clone()],
                output_shape: Some(f32_4_sh.clone()),
                ..InstructionAttrs::default()
            },
        };
        let alias_copy = TpuInstructionBundle {
            pc_offset: 2,
            opcode: TpuOpCode::CustomCall,
            operand_slots: vec![0],
            output_slot: 5,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                custom_call_target: String::from("Sharding"),
                input_shapes: vec![f32_4_sh.clone()],
                output_shape: Some(f32_4_sh.clone()),
                ..InstructionAttrs::default()
            },
        };
        let alias_overwritten = TpuInstructionBundle {
            pc_offset: 3,
            opcode: TpuOpCode::Identity,
            operand_slots: vec![0],
            output_slot: 6,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![f32_4_sh.clone()],
                output_shape: Some(f32_4_sh.clone()),
                ..InstructionAttrs::default()
            },
        };
        let stat_slice = TpuInstructionBundle {
            pc_offset: 4,
            opcode: TpuOpCode::Slice,
            operand_slots: vec![5],
            output_slot: 7,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![f32_4_sh.clone()],
                output_shape: Some(f32_2_sh.clone()),
                slice_starts: vec![0],
                slice_limits: vec![2],
                slice_strides: vec![1],
                ..InstructionAttrs::default()
            },
        };
        let overwrite_6 = TpuInstructionBundle {
            pc_offset: 5,
            opcode: TpuOpCode::AddF32,
            operand_slots: vec![7, 7],
            output_slot: 6,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![f32_2_sh.clone(), f32_2_sh.clone()],
                output_shape: Some(f32_2_sh.clone()),
                ..InstructionAttrs::default()
            },
        };
        let dot_heavy_2 = TpuInstructionBundle {
            pc_offset: 6,
            opcode: TpuOpCode::DotGeneralF32,
            operand_slots: vec![2, 3],
            output_slot: 8,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![
                    Shape::new(ElementType::F32, vec![32, 2048], None, None)?,
                    Shape::new(ElementType::F32, vec![2048, 32], None, None)?,
                ],
                output_shape: Some(Shape::new(ElementType::F32, vec![32, 32], None, None)?),
                ..InstructionAttrs::default()
            },
        };
        let ar_consume_6 = TpuInstructionBundle {
            pc_offset: 7,
            opcode: TpuOpCode::AllReduceSumF32,
            operand_slots: vec![6],
            output_slot: 9,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![f32_2_sh.clone()],
                output_shape: Some(f32_2_sh.clone()),
                reduce_op_kind: CollectiveReductionOp::Sum,
                ..InstructionAttrs::default()
            },
        };
        let ar_inplace_9 = TpuInstructionBundle {
            pc_offset: 8,
            opcode: TpuOpCode::AllReduceSumF32,
            operand_slots: vec![9],
            output_slot: 9,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![f32_2_sh.clone()],
                output_shape: Some(f32_2_sh.clone()),
                reduce_op_kind: CollectiveReductionOp::Sum,
                ..InstructionAttrs::default()
            },
        };
        let mut exec_memo = PjrtCoreLoadedExecutable::new(
            PjrtCoreExecutable::new(CompiledProgram {
                name: String::from("spmd_fused_stationary_memo"),
                opcode: TpuOpCode::AllReduceSumF32,
                parameter_shapes: vec![f32_4_sh.clone()],
                output_shapes: vec![f32_2_sh],
                output_slots: vec![9],
                instruction_bundles: vec![
                    alias_self,
                    alias_copy,
                    alias_overwritten,
                    stat_slice,
                    overwrite_6,
                    dot_heavy_2,
                    ar_consume_6,
                    ar_inplace_9,
                ],
                ..CompiledProgram::compile(
                    "mlir",
                    b"module { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { return %x : tensor<4xf32> } }",
                    b"",
                )?
            }),
            vec![DeviceId(0), DeviceId(1), DeviceId(2), DeviceId(3)],
            Arc::clone(&client.hal),
        );
        exec_memo.pure_small_spmd_eligible = false;
        let init_4 = [1.0_f32, 2.0, 3.0, 4.0].map(f32::to_le_bytes).concat();
        let m0 = client.buffer_from_host(DeviceId(0), f32_4_sh.clone(), &init_4)?;
        let m1 = client.buffer_from_host(DeviceId(1), f32_4_sh.clone(), &init_4)?;
        let m2 = client.buffer_from_host(DeviceId(2), f32_4_sh.clone(), &init_4)?;
        let m3 = client.buffer_from_host(DeviceId(3), f32_4_sh, &init_4)?;
        let memo_in: [&[&PjrtCoreBuffer]; 4] = [&[&m0], &[&m1], &[&m2], &[&m3]];
        let cold_memo = exec_memo.execute_all_devices(MemorySpaceId(0), &memo_in)?;
        let warm_memo = exec_memo.execute_all_devices(MemorySpaceId(0), &memo_in)?;
        assert_eq!(
            cold_memo
                .first()
                .and_then(|v| v.first())
                .map(PjrtCoreBuffer::to_host_bytes),
            warm_memo
                .first()
                .and_then(|v| v.first())
                .map(PjrtCoreBuffer::to_host_bytes),
        );

        // (j) `explicit_parameter_shardings.is_empty() && !explicit_output_shardings.is_empty()`
        let mut out_sharded_only = CompiledProgram::compile(
            "mlir",
            b"module { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { return %x : tensor<4xf32> } }",
            b"",
        )?;
        out_sharded_only.num_partitions = 2;
        out_sharded_only.explicit_parameter_shardings.clear();
        out_sharded_only.explicit_output_shardings = vec![Some(String::from("{devices=[2]<=[2]}"))];
        out_sharded_only.pass_spmd_partitioning();
        let exec_out_sharded = PjrtCoreLoadedExecutable::new(
            PjrtCoreExecutable::new(out_sharded_only),
            vec![DeviceId(0), DeviceId(1)],
            Arc::clone(&client.hal),
        );
        assert_eq!(
            exec_out_sharded
                .execute_all_devices(MemorySpaceId(0), &[&[&m0], &[&m1]])?
                .len(),
            2
        );

        // (k) `needs_manual_spmd_reshard` branch matrix + heavy manual-SPMD single-launch DMA ring fusion
        let sh_f32_4 = Shape::new(ElementType::F32, vec![4], None, None)?;
        let sh_f32_2 = Shape::new(ElementType::F32, vec![2], None, None)?;
        let sh_f32_0 = Shape::new(ElementType::F32, vec![0], None, None)?;
        let sh_mat_64 = Shape::new(ElementType::F32, vec![8, 8], None, None)?;
        let sh_mat_64_128 = Shape::new(ElementType::F32, vec![8, 16], None, None)?;
        let mk_spmd_b =
            |target: &str, ops: &[usize], out_s: usize, osh: Option<Shape>| TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::CustomCall,
                operand_slots: ops.to_vec(),
                output_slot: out_s,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    custom_call_target: String::from(target),
                    output_shape: osh,
                    ..InstructionAttrs::default()
                },
            };
        let regs_init = vec![vec![0_u8; 16], Vec::new()];
        assert!(!PjrtCoreLoadedExecutable::needs_manual_spmd_reshard(
            &[
                mk_spmd_b("", &[], 99, None),
                mk_spmd_b("SPMDFullToShardShape", &[0], 0, Some(sh_f32_0)),
                mk_spmd_b("SPMDFullToShardShape", &[0], 0, Some(sh_f32_4.clone())),
                mk_spmd_b("SPMDShardToFullShape", &[1], 1, Some(sh_f32_4.clone())),
                mk_spmd_b("SPMDShardToFullShape", &[0], 0, Some(sh_f32_4)),
            ],
            &regs_init,
        ));
        assert!(PjrtCoreLoadedExecutable::needs_manual_spmd_reshard(
            &[mk_spmd_b("SPMDFullToShardShape", &[0], 0, Some(sh_f32_2))],
            &regs_init,
        ));
        assert!(PjrtCoreLoadedExecutable::needs_manual_spmd_reshard(
            &[mk_spmd_b(
                "SPMDShardToFullShape",
                &[0],
                0,
                Some(sh_mat_64.clone())
            )],
            &regs_init,
        ));

        let heavy_f2s = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::CustomCall,
            operand_slots: vec![0],
            output_slot: 1,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                custom_call_target: String::from("SPMDFullToShardShape"),
                input_shapes: vec![sh_mat_64_128.clone()],
                output_shape: Some(sh_mat_64.clone()),
                ..InstructionAttrs::default()
            },
        };
        let heavy_dot = TpuInstructionBundle {
            pc_offset: 1,
            opcode: TpuOpCode::DotGeneralF32,
            operand_slots: vec![5, 6],
            output_slot: 7,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![
                    Shape::new(ElementType::F32, vec![32, 2048], None, None)?,
                    Shape::new(ElementType::F32, vec![2048, 32], None, None)?,
                ],
                output_shape: Some(Shape::new(ElementType::F32, vec![32, 32], None, None)?),
                dot_lhs_contracting_dims: vec![1],
                dot_rhs_contracting_dims: vec![0],
                ..InstructionAttrs::default()
            },
        };
        let heavy_ar = TpuInstructionBundle {
            pc_offset: 2,
            opcode: TpuOpCode::AllReduceSumF32,
            operand_slots: vec![1],
            output_slot: 3,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![sh_mat_64.clone()],
                output_shape: Some(sh_mat_64.clone()),
                reduce_op_kind: CollectiveReductionOp::Sum,
                ..InstructionAttrs::default()
            },
        };
        let heavy_s2f = TpuInstructionBundle {
            pc_offset: 3,
            opcode: TpuOpCode::CustomCall,
            operand_slots: vec![3],
            output_slot: 4,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                custom_call_target: String::from("SPMDShardToFullShape"),
                input_shapes: vec![sh_mat_64.clone()],
                output_shape: Some(sh_mat_64.clone()),
                ..InstructionAttrs::default()
            },
        };
        let base_heavy = CompiledProgram::compile(
            "mlir",
            b"module { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { return %x : tensor<4xf32> } }",
            b"",
        )?;
        let exec_manual_fused = PjrtCoreLoadedExecutable::new(
            PjrtCoreExecutable::new(CompiledProgram {
                name: String::from("spmd_manual_shape_preserving_fused"),
                opcode: TpuOpCode::AllReduceSumF32,
                parameter_shapes: vec![sh_mat_64.clone()],
                output_shapes: vec![sh_mat_64.clone()],
                output_slots: vec![4],
                instruction_bundles: vec![
                    heavy_f2s.clone(),
                    heavy_dot.clone(),
                    heavy_ar.clone(),
                    heavy_s2f.clone(),
                ],
                ..base_heavy.clone()
            }),
            vec![DeviceId(0), DeviceId(1)],
            Arc::clone(&client.hal),
        );
        let mat64_bytes = vec![0_u8; 8 * 8 * 4];
        let hm0 = client.buffer_from_host(DeviceId(0), sh_mat_64.clone(), &mat64_bytes)?;
        let hm1 = client.buffer_from_host(DeviceId(1), sh_mat_64.clone(), &mat64_bytes)?;
        let hm_in: [&[&PjrtCoreBuffer]; 2] = [&[&hm0], &[&hm1]];
        assert_eq!(
            exec_manual_fused
                .execute_all_devices(MemorySpaceId(0), &hm_in)?
                .len(),
            2
        );
        assert_eq!(
            exec_manual_fused
                .execute_all_devices(MemorySpaceId(0), &hm_in)?
                .len(),
            2
        );

        let exec_manual_reshard = PjrtCoreLoadedExecutable::new(
            PjrtCoreExecutable::new(CompiledProgram {
                name: String::from("spmd_manual_reshard_heavy"),
                opcode: TpuOpCode::AllReduceSumF32,
                parameter_shapes: vec![sh_mat_64_128.clone()],
                output_shapes: vec![sh_mat_64.clone()],
                output_slots: vec![4],
                instruction_bundles: vec![
                    heavy_f2s,
                    heavy_dot,
                    heavy_ar.clone(),
                    heavy_s2f.clone(),
                ],
                ..base_heavy.clone()
            }),
            vec![DeviceId(0), DeviceId(1)],
            Arc::clone(&client.hal),
        );
        let mat64_128_bytes = vec![0_u8; 8 * 16 * 4];
        let hfull0 =
            client.buffer_from_host(DeviceId(0), sh_mat_64_128.clone(), &mat64_128_bytes)?;
        let hfull1 =
            client.buffer_from_host(DeviceId(1), sh_mat_64_128.clone(), &mat64_128_bytes)?;
        assert_eq!(
            exec_manual_reshard
                .execute_all_devices(MemorySpaceId(0), &[&[&hfull0], &[&hfull1]])?
                .len(),
            2
        );
        let sharding_alias_bundle = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::CustomCall,
            operand_slots: vec![0],
            output_slot: 0,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                custom_call_target: String::from("Sharding"),
                output_shape: Some(sh_mat_64_128),
                ..InstructionAttrs::default()
            },
        };
        assert!(!PjrtCoreLoadedExecutable::needs_manual_spmd_reshard(
            std::slice::from_ref(&sharding_alias_bundle),
            std::slice::from_ref(&mat64_bytes),
        ));
        assert!(!PjrtCoreLoadedExecutable::needs_manual_spmd_reshard(
            &[sharding_alias_bundle],
            &[],
        ));

        // (l) Sub-`262K` (`65_536 <= span_work < 262_144`) single-thread fused SPMD fast path:
        // exercises both trailing non-collective (`bundles.get(cur) == None` break) and
        // collective-terminated (`cur == bundles.len()` loop exit + `output_slots.is_empty()`) schedules.
        let med_dot = TpuInstructionBundle {
            pc_offset: 1,
            opcode: TpuOpCode::DotGeneralF32,
            operand_slots: vec![5, 6],
            output_slot: 7,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![
                    Shape::new(ElementType::F32, vec![16, 512], None, None)?,
                    Shape::new(ElementType::F32, vec![512, 16], None, None)?,
                ],
                output_shape: Some(Shape::new(ElementType::F32, vec![16, 16], None, None)?),
                dot_lhs_contracting_dims: vec![1],
                dot_rhs_contracting_dims: vec![0],
                ..InstructionAttrs::default()
            },
        };
        let exec_sub2m_trailing = PjrtCoreLoadedExecutable::new(
            PjrtCoreExecutable::new(CompiledProgram {
                name: String::from("spmd_sub2m_trailing_bundle"),
                opcode: TpuOpCode::AllReduceSumF32,
                parameter_shapes: vec![sh_mat_64.clone()],
                output_shapes: vec![sh_mat_64.clone()],
                output_slots: vec![4],
                instruction_bundles: vec![med_dot.clone(), heavy_ar.clone(), heavy_s2f],
                ..base_heavy.clone()
            }),
            vec![DeviceId(0), DeviceId(1)],
            Arc::clone(&client.hal),
        );
        assert_eq!(
            exec_sub2m_trailing
                .execute_all_devices(MemorySpaceId(0), &hm_in)?
                .len(),
            2
        );
        let exec_sub2m_end_ar = PjrtCoreLoadedExecutable::new(
            PjrtCoreExecutable::new(CompiledProgram {
                name: String::from("spmd_sub2m_end_collective"),
                opcode: TpuOpCode::AllReduceSumF32,
                parameter_shapes: vec![sh_mat_64.clone()],
                output_shapes: vec![sh_mat_64],
                output_slots: Vec::new(),
                instruction_bundles: vec![med_dot, heavy_ar],
                ..base_heavy.clone()
            }),
            vec![DeviceId(0), DeviceId(1)],
            Arc::clone(&client.hal),
        );
        assert_eq!(
            exec_sub2m_end_ar
                .execute_all_devices(MemorySpaceId(0), &hm_in)?
                .len(),
            2
        );

        // (m) Deferred small host-to-device staging (`buffer_from_host_deferred_small_with_semantics`):
        // exercises `< 4 KiB` inline, `4 KiB..=64 KiB` content-hashed inline, empty/`> 64 KiB` fallback,
        // invalid `DeviceId` `Err`, and `checkout_ephemeral_small_hbm` OOM `Err`.
        let sem_imm = crate::types::HostBufferSemantics::ImmutableOnlyDuringCall;
        assert!(
            client
                .buffer_from_host_deferred_small_with_semantics(
                    DeviceId(999),
                    Shape::new(ElementType::F32, vec![4], None, None)?,
                    &[0_u8; 16],
                    sem_imm,
                    false,
                )
                .is_err()
        );
        let def_empty = client.buffer_from_host_deferred_small_with_semantics(
            DeviceId(0),
            Shape::new(ElementType::F32, vec![4], None, None)?,
            &[],
            sem_imm,
            false,
        )?;
        def_empty.delete()?;
        let def_large_sh = Shape::new(ElementType::U8, vec![70_000], None, None)?;
        let def_large = client.buffer_from_host_deferred_small_with_semantics(
            DeviceId(0),
            def_large_sh,
            &vec![1_u8; 70_000],
            sem_imm,
            true,
        )?;
        def_large.delete()?;
        let def_tiny = client.buffer_from_host_deferred_small_with_semantics(
            DeviceId(0),
            Shape::new(ElementType::F32, vec![4], None, None)?,
            &[3_u8; 16],
            sem_imm,
            false,
        )?;
        assert_eq!(def_tiny.to_host_bytes()?.len(), 16);
        def_tiny.flush_dirty_hbm_if_needed()?;
        def_tiny.delete()?;
        let def_med = client.buffer_from_host_deferred_small_with_semantics(
            DeviceId(0),
            Shape::new(ElementType::U8, vec![4096], None, None)?,
            &[7_u8; 4096],
            sem_imm,
            false,
        )?;
        assert_ne!(
            def_med.content_lineage_id.load(Ordering::Acquire) & (1_u64 << 63),
            0
        );
        def_med.delete()?;
        let mut ghost_dev_client = PjrtCoreClient::from_simulated(&TpuInitConfig::default());
        if let Some(mut ghost_dev) = ghost_dev_client.devices.first().cloned() {
            ghost_dev.description.spec.device_id = DeviceId(77);
            ghost_dev_client.devices.push(ghost_dev);
        }
        assert!(
            ghost_dev_client
                .buffer_from_host_deferred_small_with_semantics(
                    DeviceId(77),
                    Shape::new(ElementType::U8, vec![4096], None, None)?,
                    &[5_u8; 4096],
                    sem_imm,
                    false,
                )
                .is_err()
        );

        // Phase 2 §5.3 `load_orbax_ocdbt_sharded_p2p` & Phase 4 §7.2 parallel 4-way `AllGather`, `AllToAll`, `ReduceScatter`
        let orb_tmp =
            std::env::temp_dir().join(format!("libtpu_pjrt_orb_{}.ocdbt", std::process::id()));
        let mut orb_payload = Vec::new();
        for idx in 0_u16..16_u16 {
            orb_payload.extend_from_slice(&f32::from(idx).to_le_bytes());
        }
        let orb_img = crate::hal::encode_orbax_ocdbt_checkpoint_bytes(&[(
            "embed",
            "float32",
            &[4, 4],
            &orb_payload,
        )]);
        let _ = std::fs::write(&orb_tmp, &orb_img);
        assert!(
            client
                .load_orbax_ocdbt_sharded_p2p(
                    &orb_tmp.with_file_name("missing_orb.ocdbt"),
                    "embed",
                    &[DeviceId(0)],
                    CheckpointShardPlacementSpec::ReplicatedAllChips,
                    false,
                )
                .is_err()
        );
        assert!(
            client
                .load_orbax_ocdbt_sharded_p2p(
                    &orb_tmp,
                    "missing_key",
                    &[DeviceId(0)],
                    CheckpointShardPlacementSpec::ReplicatedAllChips,
                    false,
                )
                .is_err()
        );
        let orb_bufs = client.load_orbax_ocdbt_sharded_p2p(
            &orb_tmp,
            "embed",
            &[DeviceId(0), DeviceId(1), DeviceId(2), DeviceId(3)],
            CheckpointShardPlacementSpec::RowShardedAxis0,
            false,
        )?;
        assert_eq!(orb_bufs.len(), 4);
        let _ = std::fs::remove_file(&orb_tmp);

        // Exercise `fast_byte_ag_a2a_4` (`AllGather`, `AllToAll`, + `concat_dim == 1` fallback)
        // and `fast_f32_rs4` (`ReduceScatter` + `output_slots.is_empty()`) with `span_work >= 786_432`!
        let sh_4_f32 = Shape::new(ElementType::F32, vec![4], None, None)?;
        let sh_16_f32 = Shape::new(ElementType::F32, vec![16], None, None)?;
        let sh_1_f32 = Shape::new(ElementType::F32, vec![1], None, None)?;
        let sh_big_mat = Shape::new(ElementType::F32, vec![128, 128], None, None)?;
        let b0 = client.buffer_from_host(
            DeviceId(0),
            sh_4_f32.clone(),
            &[1.0_f32, 2.0, 3.0, 4.0].map(f32::to_le_bytes).concat(),
        )?;
        let b1 = client.buffer_from_host(
            DeviceId(1),
            sh_4_f32.clone(),
            &[10.0_f32, 20.0, 30.0, 40.0].map(f32::to_le_bytes).concat(),
        )?;
        let b2 = client.buffer_from_host(
            DeviceId(2),
            sh_4_f32.clone(),
            &[100.0_f32, 200.0, 300.0, 400.0]
                .map(f32::to_le_bytes)
                .concat(),
        )?;
        let b3 = client.buffer_from_host(
            DeviceId(3),
            sh_4_f32.clone(),
            &[1000.0_f32, 2000.0, 3000.0, 4000.0]
                .map(f32::to_le_bytes)
                .concat(),
        )?;
        let heavy_bundle = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::DotGeneralF32,
            operand_slots: vec![9, 9],
            output_slot: 10,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![sh_big_mat.clone(), sh_big_mat.clone()],
                output_shape: Some(sh_big_mat),
                dot_lhs_contracting_dims: vec![1],
                dot_rhs_contracting_dims: vec![0],
                ..InstructionAttrs::default()
            },
        };
        for (op, out_sh, empty_slots, concat_dim) in [
            (TpuOpCode::AllGather, sh_16_f32.clone(), false, 0_usize),
            (TpuOpCode::AllGather, sh_16_f32, true, 0),
            (TpuOpCode::AllToAll, sh_4_f32.clone(), false, 0),
            (TpuOpCode::AllToAll, sh_4_f32.clone(), false, 1),
            (TpuOpCode::ReduceScatter, sh_1_f32.clone(), false, 0),
            (TpuOpCode::ReduceScatter, sh_1_f32.clone(), true, 0),
        ] {
            let mut base_p = CompiledProgram::compile(
                "mlir",
                br"module @m { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { return %x : tensor<4xf32> } }",
                b"",
            )?;
            base_p.parameter_shapes = vec![sh_4_f32.clone()];
            base_p.output_shapes = vec![out_sh.clone()];
            base_p.output_slots = if empty_slots { Vec::new() } else { vec![1] };
            base_p.instruction_bundles = vec![
                heavy_bundle.clone(),
                TpuInstructionBundle {
                    pc_offset: 1,
                    opcode: op,
                    operand_slots: vec![0],
                    output_slot: 1,
                    sync_flag_id: 0,
                    attrs: InstructionAttrs {
                        input_shapes: vec![sh_4_f32.clone()],
                        output_shape: Some(out_sh),
                        concat_dim,
                        reduce_op_kind: CollectiveReductionOp::Sum,
                        ..InstructionAttrs::default()
                    },
                },
            ];
            let loaded = PjrtCoreLoadedExecutable::new(
                PjrtCoreExecutable::new(base_p),
                vec![DeviceId(0), DeviceId(1), DeviceId(2), DeviceId(3)],
                Arc::clone(&client.hal),
            );
            let outs =
                loaded.execute_all_devices(MemorySpaceId(0), &[&[&b0], &[&b1], &[&b2], &[&b3]])?;
            assert_eq!(outs.len(), 4);
        }

        // Zero-copy `shared_broadcast_out` multicast for `> 64 KiB` `AllReduceSumF32` & `AllGather`
        // and exhaustive `terminal_replicated_bcast_ok` branch verification:
        let mk_tail = |op: TpuOpCode, ops: &[usize], out: usize, tgt: &str| TpuInstructionBundle {
            pc_offset: 2,
            opcode: op,
            operand_slots: ops.to_vec(),
            output_slot: out,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                custom_call_target: String::from(tgt),
                ..InstructionAttrs::default()
            },
        };
        assert!(!PjrtCoreLoadedExecutable::terminal_replicated_bcast_ok(
            1,
            &[],
            &[],
            1
        ));
        assert!(!PjrtCoreLoadedExecutable::terminal_replicated_bcast_ok(
            1,
            &[],
            &[1],
            2
        ));
        assert!(!PjrtCoreLoadedExecutable::terminal_replicated_bcast_ok(
            1,
            &[mk_tail(TpuOpCode::Identity, &[0], 2, "")],
            &[2],
            1,
        ));
        assert!(!PjrtCoreLoadedExecutable::terminal_replicated_bcast_ok(
            1,
            &[mk_tail(TpuOpCode::NegF32, &[1], 2, "")],
            &[2],
            1,
        ));
        assert!(!PjrtCoreLoadedExecutable::terminal_replicated_bcast_ok(
            1,
            &[mk_tail(TpuOpCode::CustomCall, &[1], 2, "NonPassthrough")],
            &[2],
            1,
        ));
        let valid_tail = [
            mk_tail(TpuOpCode::Reshape, &[1], 2, ""),
            mk_tail(TpuOpCode::CustomCall, &[2], 3, "Sharding"),
            mk_tail(TpuOpCode::CustomCall, &[3], 4, "SPMDFullToShardShape"),
            mk_tail(TpuOpCode::Identity, &[4], 5, "SPMDShardToFullShape"),
        ];
        assert!(PjrtCoreLoadedExecutable::terminal_replicated_bcast_ok(
            1,
            &valid_tail,
            &[5],
            1,
        ));
        assert!(!PjrtCoreLoadedExecutable::terminal_replicated_bcast_ok(
            1,
            &valid_tail,
            &[4],
            1,
        ));

        let sh_8k_f32 = Shape::new(ElementType::F32, vec![8192], None, None)?;
        let sh_32k_f32 = Shape::new(ElementType::F32, vec![32_768], None, None)?;
        let raw_8k = vec![1.0_f32; 8192]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<u8>>();
        let raw_32k = vec![2.0_f32; 32_768]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<u8>>();
        let lb8 = [
            client.buffer_from_host(DeviceId(0), sh_8k_f32.clone(), &raw_8k)?,
            client.buffer_from_host(DeviceId(1), sh_8k_f32.clone(), &raw_8k)?,
            client.buffer_from_host(DeviceId(2), sh_8k_f32.clone(), &raw_8k)?,
            client.buffer_from_host(DeviceId(3), sh_8k_f32.clone(), &raw_8k)?,
        ];
        let lb32 = [
            client.buffer_from_host(DeviceId(0), sh_32k_f32.clone(), &raw_32k)?,
            client.buffer_from_host(DeviceId(1), sh_32k_f32.clone(), &raw_32k)?,
            client.buffer_from_host(DeviceId(2), sh_32k_f32.clone(), &raw_32k)?,
            client.buffer_from_host(DeviceId(3), sh_32k_f32.clone(), &raw_32k)?,
        ];
        for (op, in_32k, coll_out_sh, empty_out) in [
            (TpuOpCode::AllReduceSumF32, true, sh_32k_f32.clone(), false),
            (TpuOpCode::AllReduceSumF32, true, sh_32k_f32.clone(), true),
            (TpuOpCode::AllGather, false, sh_32k_f32.clone(), false),
            (TpuOpCode::AllGather, false, sh_8k_f32.clone(), false),
        ] {
            let mut bp = CompiledProgram::compile(
                "mlir",
                br"module @m { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { return %x : tensor<4xf32> } }",
                b"",
            )?;
            let in_sh = if in_32k {
                sh_32k_f32.clone()
            } else {
                sh_8k_f32.clone()
            };
            bp.parameter_shapes = vec![in_sh.clone()];
            bp.output_shapes = vec![sh_32k_f32.clone()];
            bp.output_slots = if empty_out { Vec::new() } else { vec![2] };
            bp.instruction_bundles = vec![
                heavy_bundle.clone(),
                TpuInstructionBundle {
                    pc_offset: 1,
                    opcode: op,
                    operand_slots: vec![0],
                    output_slot: 1,
                    sync_flag_id: 0,
                    attrs: InstructionAttrs {
                        input_shapes: vec![in_sh],
                        output_shape: Some(coll_out_sh),
                        concat_dim: 0,
                        reduce_op_kind: CollectiveReductionOp::Sum,
                        ..InstructionAttrs::default()
                    },
                },
                mk_tail(TpuOpCode::Identity, &[1], 2, "SPMDShardToFullShape"),
            ];
            let loaded_bcast = PjrtCoreLoadedExecutable::new(
                PjrtCoreExecutable::new(bp),
                vec![DeviceId(0), DeviceId(1), DeviceId(2), DeviceId(3)],
                Arc::clone(&client.hal),
            );
            let [d0, d1, d2, d3] = if in_32k { &lb32 } else { &lb8 };
            let r0 = [d0];
            let r1 = [d1];
            let r2 = [d2];
            let r3 = [d3];
            let per_dev: [&[&PjrtCoreBuffer]; 4] = [&r0, &r1, &r2, &r3];
            let outs = loaded_bcast.execute_all_devices(MemorySpaceId(0), &per_dev)?;
            assert_eq!(outs.len(), 4);
            let first_len = outs
                .first()
                .and_then(|v| v.first())
                .map(PjrtCoreBuffer::to_host_bytes)
                .transpose()?
                .map_or(0, |b| b.len());
            assert_eq!(first_len, 32_768 * 4);
        }

        // (n) Parallel non-collective multi-device dispatch (`!has_collective && span_work >= 65_536`),
        // `Bf16` narrow `estimate_spmd_span_work`, `is_noop_dma_marker` true/false branches,
        // live-out stationary alias cloning + warm memoization, `slot_aliases.retain` eviction,
        // FTZ denormal `AllReduceSumF32` / `ReduceScatter`, `ReduceScatter` fallback guards,
        // and `global_output_shapes` shard clipping:
        let bf16_mat_sh = Shape::new(ElementType::Bf16, vec![64, 64], None, None)?;
        let bf16_heavy_dot = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::DotGeneralF32,
            operand_slots: vec![9, 9],
            output_slot: 10,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![bf16_mat_sh.clone(), bf16_mat_sh.clone()],
                output_shape: Some(bf16_mat_sh),
                dot_lhs_contracting_dims: vec![1],
                dot_rhs_contracting_dims: vec![0],
                ..InstructionAttrs::default()
            },
        };
        let non_coll_heavy = PjrtCoreLoadedExecutable::new(
            PjrtCoreExecutable::new(CompiledProgram {
                name: String::from("non_collective_heavy_4dev"),
                parameter_shapes: vec![sh_4_f32.clone()],
                output_shapes: vec![sh_4_f32.clone()],
                output_slots: vec![0],
                instruction_bundles: vec![bf16_heavy_dot.clone()],
                ..base_heavy.clone()
            }),
            vec![DeviceId(0), DeviceId(1), DeviceId(2), DeviceId(3)],
            Arc::clone(&client.hal),
        );
        assert_eq!(
            non_coll_heavy
                .execute_all_devices(MemorySpaceId(0), &[&[&b0], &[&b1], &[&b2], &[&b3]])?
                .len(),
            4
        );
        let mid_coll_heavy = PjrtCoreLoadedExecutable::new(
            PjrtCoreExecutable::new(CompiledProgram {
                name: String::from("mid_span_parallel_collective_4dev"),
                parameter_shapes: vec![sh_4_f32.clone()],
                output_shapes: vec![sh_4_f32.clone()],
                output_slots: vec![1],
                instruction_bundles: vec![
                    bf16_heavy_dot,
                    TpuInstructionBundle {
                        pc_offset: 1,
                        opcode: TpuOpCode::AllReduceSumF32,
                        operand_slots: vec![0],
                        output_slot: 1,
                        sync_flag_id: 0,
                        attrs: InstructionAttrs {
                            input_shapes: vec![sh_4_f32.clone()],
                            output_shape: Some(sh_4_f32.clone()),
                            reduce_op_kind: CollectiveReductionOp::Sum,
                            ..InstructionAttrs::default()
                        },
                    },
                ],
                ..base_heavy.clone()
            }),
            vec![DeviceId(0), DeviceId(1), DeviceId(2), DeviceId(3)],
            Arc::clone(&client.hal),
        );
        assert_eq!(
            mid_coll_heavy
                .execute_all_devices(MemorySpaceId(0), &[&[&b0], &[&b1], &[&b2], &[&b3]])?
                .len(),
            4
        );

        let id_alias_bundle = |pc: u32, src: usize, dst: usize| TpuInstructionBundle {
            pc_offset: pc,
            opcode: TpuOpCode::Identity,
            operand_slots: vec![src],
            output_slot: dst,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![sh_4_f32.clone()],
                output_shape: Some(sh_4_f32.clone()),
                ..InstructionAttrs::default()
            },
        };
        let dma_and_alias_exec = PjrtCoreLoadedExecutable::new(
            PjrtCoreExecutable::new(CompiledProgram {
                name: String::from("spmd_dma_marker_and_liveout_alias"),
                parameter_shapes: vec![sh_4_f32.clone()],
                output_shapes: vec![sh_4_f32.clone(), sh_4_f32.clone()],
                output_slots: vec![1, 5],
                instruction_bundles: vec![
                    TpuInstructionBundle {
                        pc_offset: 0,
                        opcode: TpuOpCode::OutboundDma,
                        operand_slots: vec![0],
                        output_slot: 0,
                        sync_flag_id: 0,
                        attrs: InstructionAttrs::default(),
                    },
                    TpuInstructionBundle {
                        pc_offset: 1,
                        opcode: TpuOpCode::OutboundDma,
                        operand_slots: vec![0],
                        output_slot: 8,
                        sync_flag_id: 0,
                        attrs: InstructionAttrs::default(),
                    },
                    TpuInstructionBundle {
                        pc_offset: 2,
                        opcode: TpuOpCode::WaitDma,
                        operand_slots: vec![0, 0],
                        output_slot: 8,
                        sync_flag_id: 0,
                        attrs: InstructionAttrs::default(),
                    },
                    id_alias_bundle(3, 0, 2),
                    id_alias_bundle(4, 0, 3),
                    id_alias_bundle(5, 0, 5),
                    TpuInstructionBundle {
                        pc_offset: 6,
                        opcode: TpuOpCode::NegF32,
                        operand_slots: vec![2],
                        output_slot: 2,
                        sync_flag_id: 0,
                        attrs: InstructionAttrs {
                            input_shapes: vec![sh_4_f32.clone()],
                            output_shape: Some(sh_4_f32.clone()),
                            ..InstructionAttrs::default()
                        },
                    },
                    TpuInstructionBundle {
                        pc_offset: 7,
                        opcode: TpuOpCode::NegF32,
                        operand_slots: vec![2],
                        output_slot: 7,
                        sync_flag_id: 0,
                        attrs: InstructionAttrs {
                            input_shapes: vec![sh_4_f32.clone()],
                            output_shape: Some(sh_4_f32.clone()),
                            ..InstructionAttrs::default()
                        },
                    },
                    heavy_bundle.clone(),
                    TpuInstructionBundle {
                        pc_offset: 9,
                        opcode: TpuOpCode::AllReduceSumF32,
                        operand_slots: vec![2],
                        output_slot: 1,
                        sync_flag_id: 0,
                        attrs: InstructionAttrs {
                            input_shapes: vec![sh_4_f32.clone()],
                            output_shape: Some(sh_4_f32.clone()),
                            reduce_op_kind: CollectiveReductionOp::Sum,
                            ..InstructionAttrs::default()
                        },
                    },
                ],
                ..base_heavy.clone()
            }),
            vec![DeviceId(0), DeviceId(1), DeviceId(2), DeviceId(3)],
            Arc::clone(&client.hal),
        );
        {
            let _ftz_guard = crate::hal::vpu_eup_rom::ScopedVpuDenormalFlushMode::enter(
                crate::types::VpuDenormalFlushMode::FlushSignPreservingZero,
            );
            for _ in 0..2 {
                assert_eq!(
                    dma_and_alias_exec
                        .execute_all_devices(MemorySpaceId(0), &[&[&b0], &[&b1], &[&b2], &[&b3]])?
                        .len(),
                    4
                );
            }
        }

        // Also cover `output_slots.is_empty()` with stationary alias (`!prog.output_slots.is_empty()` false branch)
        // and `slot_aliases.retain` `to_s == out_s` (`slot 3 -> slot 6` where `slot 6` is overwritten later? No: `stationary_src` requires `!overwritten_later` on `b.output_slot` (`3`), NOT on `src_s` (`0`)! Overwriting `slot 0` (`to_s == 0`) hits `to_s == out_s`!):
        let mut empty_out_alias_exec = PjrtCoreLoadedExecutable::new(
            PjrtCoreExecutable::new(CompiledProgram {
                name: String::from("spmd_empty_out_slots_and_to_s_evict"),
                parameter_shapes: vec![sh_4_f32.clone()],
                output_shapes: vec![sh_4_f32.clone()],
                output_slots: Vec::new(),
                instruction_bundles: vec![
                    id_alias_bundle(0, 0, 3),
                    heavy_bundle.clone(),
                    TpuInstructionBundle {
                        pc_offset: 2,
                        opcode: TpuOpCode::AllReduceSumF32,
                        operand_slots: vec![3],
                        output_slot: 1,
                        sync_flag_id: 0,
                        attrs: InstructionAttrs {
                            input_shapes: vec![sh_4_f32.clone()],
                            output_shape: Some(sh_4_f32.clone()),
                            reduce_op_kind: CollectiveReductionOp::Sum,
                            ..InstructionAttrs::default()
                        },
                    },
                ],
                ..base_heavy.clone()
            }),
            vec![DeviceId(0), DeviceId(1), DeviceId(2), DeviceId(3)],
            Arc::clone(&client.hal),
        );
        empty_out_alias_exec.pure_small_spmd_eligible = false;
        for _ in 0..2 {
            assert_eq!(
                empty_out_alias_exec
                    .execute_all_devices(MemorySpaceId(0), &[&[&b0], &[&b1], &[&b2], &[&b3]])?
                    .len(),
                4
            );
        }
        let evict_to_s_exec = PjrtCoreLoadedExecutable::new(
            PjrtCoreExecutable::new(CompiledProgram {
                name: String::from("spmd_evict_alias_target_slot"),
                parameter_shapes: vec![sh_4_f32.clone()],
                output_shapes: vec![sh_4_f32.clone()],
                output_slots: vec![1],
                instruction_bundles: vec![
                    id_alias_bundle(0, 0, 3),
                    TpuInstructionBundle {
                        pc_offset: 1,
                        opcode: TpuOpCode::NegF32,
                        operand_slots: vec![0],
                        output_slot: 0,
                        sync_flag_id: 0,
                        attrs: InstructionAttrs {
                            input_shapes: vec![sh_4_f32.clone()],
                            output_shape: Some(sh_4_f32.clone()),
                            ..InstructionAttrs::default()
                        },
                    },
                    heavy_bundle.clone(),
                    TpuInstructionBundle {
                        pc_offset: 3,
                        opcode: TpuOpCode::AllReduceSumF32,
                        operand_slots: vec![0],
                        output_slot: 1,
                        sync_flag_id: 0,
                        attrs: InstructionAttrs {
                            input_shapes: vec![sh_4_f32.clone()],
                            output_shape: Some(sh_4_f32.clone()),
                            reduce_op_kind: CollectiveReductionOp::Sum,
                            ..InstructionAttrs::default()
                        },
                    },
                ],
                ..base_heavy.clone()
            }),
            vec![DeviceId(0), DeviceId(1), DeviceId(2), DeviceId(3)],
            Arc::clone(&client.hal),
        );
        assert_eq!(
            evict_to_s_exec
                .execute_all_devices(MemorySpaceId(0), &[&[&b0], &[&b1], &[&b2], &[&b3]])?
                .len(),
            4
        );

        // Exercise `ReduceScatter` FTZ mode, subgroup `replica_groups`, `concat_dim == 1`, `Bf16`, `Max`,
        // plus `global_output_shapes` clipping (`gs.unpadded_byte_size().0 == raw_bytes.len()`):
        let sh_4_bf16 = Shape::new(ElementType::Bf16, vec![4], None, None)?;
        let sh_1_bf16 = Shape::new(ElementType::Bf16, vec![1], None, None)?;
        for (rg, cdim, elem_sh, out_s, red_op, ftz, glob_clip) in [
            (
                Vec::new(),
                0_usize,
                sh_4_f32.clone(),
                sh_1_f32.clone(),
                CollectiveReductionOp::Sum,
                crate::types::VpuDenormalFlushMode::FlushSignPreservingZero,
                false,
            ),
            (
                vec![vec![0_usize, 1_usize]],
                0,
                sh_4_f32.clone(),
                sh_4_f32.clone(),
                CollectiveReductionOp::Sum,
                crate::types::VpuDenormalFlushMode::PreserveIeeeSubnormals,
                false,
            ),
            (
                Vec::new(),
                1,
                sh_4_f32.clone(),
                sh_1_f32.clone(),
                CollectiveReductionOp::Sum,
                crate::types::VpuDenormalFlushMode::PreserveIeeeSubnormals,
                false,
            ),
            (
                Vec::new(),
                0,
                sh_4_bf16,
                sh_1_bf16,
                CollectiveReductionOp::Sum,
                crate::types::VpuDenormalFlushMode::PreserveIeeeSubnormals,
                false,
            ),
            (
                Vec::new(),
                0,
                sh_4_f32.clone(),
                sh_1_f32,
                CollectiveReductionOp::Max,
                crate::types::VpuDenormalFlushMode::PreserveIeeeSubnormals,
                true,
            ),
        ] {
            let mut rs_prog = base_heavy.clone();
            rs_prog.parameter_shapes = vec![sh_4_f32.clone()];
            rs_prog.output_shapes = vec![out_s.clone()];
            rs_prog.global_output_shapes = if glob_clip {
                vec![sh_4_f32.clone()]
            } else {
                Vec::new()
            };
            rs_prog.output_slots = if glob_clip { vec![0] } else { vec![1] };
            rs_prog.instruction_bundles = vec![
                heavy_bundle.clone(),
                TpuInstructionBundle {
                    pc_offset: 1,
                    opcode: TpuOpCode::ReduceScatter,
                    operand_slots: vec![0],
                    output_slot: 1,
                    sync_flag_id: 0,
                    attrs: InstructionAttrs {
                        input_shapes: vec![elem_sh],
                        output_shape: Some(out_s),
                        replica_groups: rg,
                        concat_dim: cdim,
                        reduce_op_kind: red_op,
                        ..InstructionAttrs::default()
                    },
                },
            ];
            let rs_exec = PjrtCoreLoadedExecutable::new(
                PjrtCoreExecutable::new(rs_prog),
                vec![DeviceId(0), DeviceId(1), DeviceId(2), DeviceId(3)],
                Arc::clone(&client.hal),
            );
            let _ftz_guard = crate::hal::vpu_eup_rom::ScopedVpuDenormalFlushMode::enter(ftz);
            assert_eq!(
                rs_exec
                    .execute_all_devices(MemorySpaceId(0), &[&[&b0], &[&b1], &[&b2], &[&b3]])?
                    .len(),
                4
            );
        }
        Ok(())
    }

    /// Exercises all eligibility, hit, miss, invalidation, and error-fallback branches of
    /// [`PureSmallOutputCacheEntry`] across single-device and multi-device SPMD execution paths.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_pure_small_output_lineage_cache_all_branches() -> LibTpuResult<()> {
        use crate::compiler::{InstructionAttrs, TpuInstructionBundle, TpuOpCode};
        use crate::config::TpuInitConfig;
        use crate::hal::SimulatedTpuHal;
        use crate::types::{ChipCoordinates, TpuGeneration};

        let hal = Arc::new(SimulatedTpuHal::new(&TpuInitConfig {
            generation: TpuGeneration::V6e,
            chips_per_host_bounds: ChipCoordinates::new(2, 2, 1),
            ..TpuInitConfig::default()
        }));
        let client = PjrtCoreClient::new(hal, ProcessIndex(0))?;
        let sh_4_f32 = Shape::new(ElementType::F32, vec![4], None, None)?;
        let sh_0_f32 = Shape::new(ElementType::F32, vec![0], None, None)?;
        let sh_2k_f32 = Shape::new(ElementType::F32, vec![2048], None, None)?;

        let mk_bundle = |pc: u32, op: TpuOpCode, target: &str| TpuInstructionBundle {
            pc_offset: pc,
            opcode: op,
            operand_slots: vec![0],
            output_slot: 1,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                custom_call_target: String::from(target),
                input_shapes: vec![sh_4_f32.clone()],
                output_shape: Some(sh_4_f32.clone()),
                ..InstructionAttrs::default()
            },
        };

        let mut nested_pure = mk_bundle(0, TpuOpCode::Call, "");
        nested_pure.attrs.sub_computations = vec![vec![
            mk_bundle(0, TpuOpCode::CustomCall, ""),
            mk_bundle(1, TpuOpCode::CustomCall, "Sharding"),
            mk_bundle(2, TpuOpCode::CustomCall, "SPMDFullToShardShape"),
            mk_bundle(3, TpuOpCode::CustomCall, "SPMDShardToFullShape"),
            mk_bundle(4, TpuOpCode::CustomCall, "xla.sdy.GlobalToLocalShape"),
            mk_bundle(5, TpuOpCode::CustomCall, "xla.sdy.LocalToGlobalShape"),
        ]];
        assert!(PjrtCoreLoadedExecutable::bundles_are_pure_deterministic(
            std::slice::from_ref(&nested_pure)
        ));

        for impure_op in [
            TpuOpCode::Infeed,
            TpuOpCode::Outfeed,
            TpuOpCode::Send,
            TpuOpCode::Recv,
            TpuOpCode::SendDone,
            TpuOpCode::RecvDone,
        ] {
            assert!(!PjrtCoreLoadedExecutable::bundles_are_pure_deterministic(
                &[mk_bundle(0, impure_op, "")]
            ));
        }
        assert!(!PjrtCoreLoadedExecutable::bundles_are_pure_deterministic(
            &[mk_bundle(0, TpuOpCode::CustomCall, "OpaqueSideEffect")]
        ));
        let mut nested_impure = mk_bundle(0, TpuOpCode::Call, "");
        nested_impure.attrs.sub_computations = vec![vec![mk_bundle(0, TpuOpCode::Send, "")]];
        assert!(!PjrtCoreLoadedExecutable::bundles_are_pure_deterministic(
            &[nested_impure]
        ));

        let mut base_prog = CompiledProgram::compile(
            "mlir",
            b"module @memo { func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> { return %arg0 : tensor<4xf32> } }",
            b"",
        )?;
        base_prog.parameter_shapes = vec![sh_4_f32.clone()];
        base_prog.output_shapes = vec![sh_4_f32.clone()];
        base_prog.output_slots = vec![1];
        base_prog.instruction_bundles = (0_u32..16)
            .map(|pc| mk_bundle(pc, TpuOpCode::NegF32, ""))
            .collect();

        assert!(!PjrtCoreLoadedExecutable::is_pure_small_output_program(
            &base_prog, 16, false
        ));
        assert!(!PjrtCoreLoadedExecutable::is_pure_small_output_program(
            &base_prog, 17, true
        ));
        assert!(PjrtCoreLoadedExecutable::is_pure_small_output_program(
            &base_prog, 16, true
        ));

        let mut empty_out_prog = base_prog.clone();
        empty_out_prog.output_shapes.clear();
        assert!(!PjrtCoreLoadedExecutable::is_pure_small_output_program(
            &empty_out_prog,
            1,
            true
        ));

        let mut zero_bytes_prog = base_prog.clone();
        zero_bytes_prog.output_shapes = vec![sh_0_f32];
        assert!(!PjrtCoreLoadedExecutable::is_pure_small_output_program(
            &zero_bytes_prog,
            1,
            true
        ));

        let mut large_out_prog = base_prog.clone();
        large_out_prog.output_shapes = vec![sh_2k_f32];
        assert!(!PjrtCoreLoadedExecutable::is_pure_small_output_program(
            &large_out_prog,
            1,
            true
        ));

        let host_a = [1.0_f32, 2.0, 3.0, 4.0].map(f32::to_le_bytes).concat();
        let host_b = [5.0_f32, 6.0, 7.0, 8.0].map(f32::to_le_bytes).concat();
        let b0 = client.buffer_from_host(DeviceId(0), sh_4_f32.clone(), &host_a)?;
        let b0_alt = client.buffer_from_host(DeviceId(0), sh_4_f32.clone(), &host_b)?;
        let b1 = client.buffer_from_host(DeviceId(1), sh_4_f32.clone(), &host_a)?;
        let b2 = client.buffer_from_host(DeviceId(2), sh_4_f32.clone(), &host_a)?;
        let b3 = client.buffer_from_host(DeviceId(3), sh_4_f32.clone(), &host_a)?;

        assert!(
            PjrtCoreLoadedExecutable::build_1dev_pure_lineage_key(2, &[&b0], &[None]).is_none()
        );
        assert!(
            PjrtCoreLoadedExecutable::build_1dev_pure_lineage_key(1, &[&b0], &[Some((0, &b0))])
                .is_none()
        );
        let no_donations: Vec<DeviceDonationPlan<'_>> =
            vec![smallvec::smallvec![None], smallvec::smallvec![None]];
        let donated_plan: Vec<DeviceDonationPlan<'_>> = vec![
            smallvec::smallvec![Some((0, &b0))],
            smallvec::smallvec![None],
        ];
        assert!(
            PjrtCoreLoadedExecutable::build_spmd_pure_lineage_key(2, 1, &[&[&b0]], &no_donations)
                .is_none()
        );
        assert!(
            PjrtCoreLoadedExecutable::build_spmd_pure_lineage_key(
                2,
                1,
                &[&[&b0], &[&b1]],
                &donated_plan
            )
            .is_none()
        );
        assert!(
            PjrtCoreLoadedExecutable::build_spmd_pure_lineage_key(
                2,
                2,
                &[&[&b0], &[&b1]],
                &no_donations
            )
            .is_none()
        );
        let b_del = client.buffer_from_host(DeviceId(1), sh_4_f32.clone(), &host_a)?;
        b_del.delete()?;
        assert!(
            PjrtCoreLoadedExecutable::build_spmd_pure_lineage_key(
                2,
                1,
                &[&[&b0], &[&b_del]],
                &no_donations
            )
            .is_none()
        );

        // Uncached raw `PjrtCoreBuffer::new` exercises `extract_inline_arcs_from_buffers == None`
        // early-return branches in `store_pure_small_1dev_cache` and `store_pure_small_spmd_cache`.
        let raw_addr =
            client
                .hal
                .allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(16))?;
        let raw_uncached = PjrtCoreBuffer::new(
            DeviceId(0),
            MemorySpaceId(0),
            sh_4_f32.clone(),
            raw_addr,
            Arc::clone(&client.hal),
        );
        let exec_1dev = PjrtCoreLoadedExecutable::new(
            PjrtCoreExecutable::new(base_prog.clone()),
            vec![DeviceId(0)],
            Arc::clone(&client.hal),
        );
        exec_1dev.store_pure_small_1dev_cache(
            DeviceId(0),
            MemorySpaceId(0),
            smallvec::smallvec![(1, 1)],
            std::slice::from_ref(&raw_uncached),
        );
        assert!(exec_1dev.pure_small_output_cache.lock().is_none());
        exec_1dev.store_pure_small_spmd_cache(
            MemorySpaceId(0),
            smallvec::smallvec![(1, 1)],
            &[vec![raw_uncached]],
        );
        assert!(exec_1dev.pure_small_output_cache.lock().is_none());

        // Exercise 1-device miss -> hit -> memory_id miss -> device_id miss -> input miss -> epoch miss -> delete.
        let r1 = exec_1dev.execute_on_device(DeviceId(0), MemorySpaceId(0), &[&b0])?;
        let r2 = exec_1dev.execute_on_device(DeviceId(0), MemorySpaceId(0), &[&b0])?;
        assert_eq!(
            r1.first().map(PjrtCoreBuffer::to_host_bytes).transpose()?,
            r2.first().map(PjrtCoreBuffer::to_host_bytes).transpose()?
        );
        let _r_mem_miss = exec_1dev.execute_on_device(DeviceId(0), MemorySpaceId(1), &[&b0])?;
        let _r_mem_hit = exec_1dev.execute_on_device(DeviceId(0), MemorySpaceId(1), &[&b0])?;
        let _r_dev_miss = exec_1dev.execute_on_device(DeviceId(1), MemorySpaceId(1), &[&b1])?;
        let _r_in_miss = exec_1dev.execute_on_device(DeviceId(1), MemorySpaceId(1), &[&b0_alt])?;
        let _ = crate::runtime_state::bump_hal_hbm_write_epoch();
        let _r_ep_miss = exec_1dev.execute_on_device(DeviceId(1), MemorySpaceId(1), &[&b0_alt])?;
        assert_ne!(
            format!("{:?}", exec_1dev.pure_small_output_cache.lock().clone()),
            ""
        );

        // Exercise `mint_cached_device_small_outputs` failure branches (`Inline` + `DeferredHbm`) via `FailingTopologyHal`.
        let fail_exec = PjrtCoreLoadedExecutable::new(
            PjrtCoreExecutable::new(base_prog.clone()),
            vec![DeviceId(0)],
            Arc::new(FailingTopologyHal),
        );
        let inline_arc: InlineSmallBytesArc = Arc::new(smallvec::SmallVec::from_slice(&host_a));
        let deferred_arc: Arc<Vec<u8>> = Arc::new(vec![0_u8; 16]);
        let cur_ep = crate::runtime_state::current_hal_hbm_write_epoch();
        let sample_key: PureInputLineageKey = smallvec::smallvec![(7, 7)];
        *fail_exec.pure_small_output_cache.lock() = Some(PureSmallOutputCacheEntry {
            expected_hbm_write_epoch: cur_ep,
            target_device: DeviceId(u32::MAX),
            memory_id: MemorySpaceId(0),
            input_key: sample_key.clone(),
            per_device_outputs: smallvec::smallvec![smallvec::smallvec![
                CachedPureOutputPayload::Inline(inline_arc)
            ]],
        });
        assert!(
            fail_exec
                .try_hit_pure_small_spmd_cache(MemorySpaceId(0), cur_ep, &sample_key, false)
                .is_none()
        );
        *fail_exec.pure_small_output_cache.lock() = Some(PureSmallOutputCacheEntry {
            expected_hbm_write_epoch: cur_ep,
            target_device: DeviceId(u32::MAX),
            memory_id: MemorySpaceId(0),
            input_key: sample_key.clone(),
            per_device_outputs: smallvec::smallvec![smallvec::smallvec![
                CachedPureOutputPayload::DeferredHbm(Arc::clone(&deferred_arc))
            ]],
        });
        assert!(
            fail_exec
                .try_hit_pure_small_spmd_cache(MemorySpaceId(0), cur_ep, &sample_key, true)
                .is_none()
        );
        // Also exercise `try_hit_pure_small_1dev_cache` when a `DeferredHbm` variant is present in `per_device_outputs`.
        let cur_1dev_ep = crate::runtime_state::current_hal_hbm_write_epoch();
        let key_1dev: PureInputLineageKey = smallvec::smallvec![(b0.id.0, b0.id.0)];
        *exec_1dev.pure_small_output_cache.lock() = Some(PureSmallOutputCacheEntry {
            expected_hbm_write_epoch: cur_1dev_ep,
            target_device: DeviceId(0),
            memory_id: MemorySpaceId(0),
            input_key: key_1dev.clone(),
            per_device_outputs: smallvec::smallvec![smallvec::smallvec![
                CachedPureOutputPayload::DeferredHbm(deferred_arc)
            ]],
        });
        assert!(
            exec_1dev
                .try_hit_pure_small_1dev_cache(
                    DeviceId(0),
                    MemorySpaceId(0),
                    &key_1dev,
                    &[DeviceAddress(0)],
                    &[None],
                )
                .is_some_and(|v| v.is_empty())
        );
        exec_1dev.delete();
        assert!(exec_1dev.pure_small_output_cache.lock().is_none());

        // Exercise 4-device stitched auto-SPMD (`has_collective == false`) miss -> hit & collective SPMD (`has_collective == true`) miss -> hit (both `Inline` and `> 64 KiB` `DeferredHbm`).
        let mut auto_prog = base_prog.clone();
        auto_prog.num_partitions = 4;
        auto_prog.explicit_parameter_shardings = vec![Some(String::from("{replicated}"))];
        auto_prog.explicit_output_shardings = vec![Some(String::from("{replicated}"))];
        auto_prog.global_parameter_shapes = vec![sh_4_f32.clone()];
        auto_prog.global_output_shapes = vec![sh_4_f32.clone()];
        auto_prog.instruction_bundles = vec![mk_bundle(0, TpuOpCode::NegF32, "")];
        let auto_exec = PjrtCoreLoadedExecutable::new(
            PjrtCoreExecutable::new(auto_prog),
            vec![DeviceId(0), DeviceId(1), DeviceId(2), DeviceId(3)],
            Arc::clone(&client.hal),
        );
        let spmd_ins: [&[&PjrtCoreBuffer]; 4] = [&[&b0], &[&b1], &[&b2], &[&b3]];
        let a1 = auto_exec.execute_all_devices(MemorySpaceId(0), &spmd_ins)?;
        let a2 = auto_exec.execute_all_devices(MemorySpaceId(0), &spmd_ins)?;
        assert_eq!(a1.len(), 4);
        assert_eq!(a2.len(), 4);

        let mut coll_prog = base_prog.clone();
        coll_prog.instruction_bundles = vec![mk_bundle(0, TpuOpCode::AllReduceSumF32, "")];
        let coll_exec = PjrtCoreLoadedExecutable::new(
            PjrtCoreExecutable::new(coll_prog),
            vec![DeviceId(0), DeviceId(1), DeviceId(2), DeviceId(3)],
            Arc::clone(&client.hal),
        );
        let c1 = coll_exec.execute_all_devices(MemorySpaceId(0), &spmd_ins)?;
        let c2 = coll_exec.execute_all_devices(MemorySpaceId(0), &spmd_ins)?;
        assert_eq!(c1.len(), 4);
        assert_eq!(c2.len(), 4);

        let large_deferred_shape = Shape::new(ElementType::F32, vec![20_480], None, None)?;
        let mut big_coll_prog = base_prog;
        big_coll_prog.parameter_shapes = vec![large_deferred_shape.clone()];
        big_coll_prog.output_shapes = vec![large_deferred_shape.clone()];
        big_coll_prog.instruction_bundles = vec![TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::AllReduceSumF32,
            operand_slots: vec![0],
            output_slot: 1,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![large_deferred_shape.clone()],
                output_shape: Some(large_deferred_shape.clone()),
                reduce_op_kind: crate::types::CollectiveReductionOp::Sum,
                ..InstructionAttrs::default()
            },
        }];
        let big_coll_exec = PjrtCoreLoadedExecutable::new(
            PjrtCoreExecutable::new(big_coll_prog),
            vec![DeviceId(0), DeviceId(1), DeviceId(2), DeviceId(3)],
            Arc::clone(&client.hal),
        );
        let big_host = vec![0_u8; 20_480 * 4];
        let bb0 = client.buffer_from_host(DeviceId(0), large_deferred_shape.clone(), &big_host)?;
        let bb1 = client.buffer_from_host(DeviceId(1), large_deferred_shape.clone(), &big_host)?;
        let bb2 = client.buffer_from_host(DeviceId(2), large_deferred_shape.clone(), &big_host)?;
        let bb3 = client.buffer_from_host(DeviceId(3), large_deferred_shape, &big_host)?;
        let big_ins: [&[&PjrtCoreBuffer]; 4] = [&[&bb0], &[&bb1], &[&bb2], &[&bb3]];
        let bc1 = big_coll_exec.execute_all_devices(MemorySpaceId(0), &big_ins)?;
        let bc2 = big_coll_exec.execute_all_devices(MemorySpaceId(0), &big_ins)?;
        assert_eq!(bc1.len(), 4);
        assert_eq!(bc2.len(), 4);
        Ok(())
    }
}
