//! `PjrtCoreBuffer` inline/pooled/deferred HBM buffer lifecycle and host/device DMA.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use crate::proto::{CompileOptionsProtoExt as _, ProtoSchemaMessage as _};

/// Zero-copy deferred segmented gather view (`AllToAll` shard concatenation across `sources`).
#[derive(Debug, Clone)]
pub(super) struct DeferredSegmentedGather {
    /// Immutable per-shard input payloads (`len == num_devs`).
    pub(super) sources: Arc<Vec<Arc<Vec<u8>>>>,
    /// Byte offset inside each source shard (`dev_idx * seg_len`).
    pub(super) src_offset: usize,
    /// Contiguous segment length in bytes gathered from each source shard.
    pub(super) seg_len: usize,
}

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
    pub(super) inline_small_bytes: Mutex<Option<(u64, InlineSmallBytesArc)>>,
    /// Optional `(hbm_write_epoch, Arc<AlignedTensorSlab>)` `(64 KiB..=16 MiB]` pooled slab cache.
    pub(super) pooled_fast_slab: Mutex<Option<(u64, Arc<AlignedTensorSlab>)>>,
    /// Optional deferred large (`>= 256 KiB`) donated output payload flushed lazily to HBM only if raw device-address access is requested,
    ///
    /// eliminating multi-GiB per-step HBM `memcpy`s.
    pub(super) deferred_hbm_bytes: Mutex<Option<Arc<Vec<u8>>>>,
    /// Optional zero-copy `AllToAll` segmented gather descriptor materialized lazily on host readback.
    pub(super) deferred_segmented_gather: Mutex<Option<DeferredSegmentedGather>>,
    /// Optional error status recorded on this buffer (`PJRT_Client_CreateErrorBuffer`).
    pub(super) ready_error: Mutex<Option<LibTpuError>>,
    /// Atomic deletion flag (`PJRT_Buffer_Delete` / `PJRT_Buffer_IsDeleted`).
    pub(super) deleted: AtomicBool,
    /// Atomic alias-fulfillment flag (`PJRT_Client_FulfillAliasBuffer`).
    pub(super) fulfilled: AtomicBool,
    /// Tracks whether `inline_small_bytes` holds an authoritative payload not yet flushed to `address`.
    pub(super) hbm_dirty: AtomicBool,
    /// Size-class bucket (`0..5`) when `address` was checked out from [`TpuHal::checkout_ephemeral_small_hbm`],
    /// or [`NO_EPHEMERAL_HBM_BUCKET`] when unpooled.
    pub(super) ephemeral_hbm_bucket: std::sync::atomic::AtomicU8,
    /// External reference count (`PJRT_Buffer_IncreaseExternalReferenceCount`).
    pub(super) external_ref_count: AtomicI64,
    /// Shared atomic HBM storage reference count across zero-copy `PJRT_Buffer_Bitcast` views.
    pub(super) storage_refcount: Arc<AtomicUsize>,
    /// Host buffer pinning mode selected during `PJRT_Client_BufferFromHostBuffer`.
    pub host_pin_mode: crate::types::HostBufferPinMode,
    /// Optional active `DeepSea` hardware-tiled HBM layout `(geometry, rows, cols, host_order, tiled_bytes)`.
    pub hbm_tiled_layout: Option<(
        crate::hal::HbmTileGeometry,
        usize,
        usize,
        crate::hal::HostMatrixOrder,
        usize,
    )>,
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
            deferred_segmented_gather: Mutex::new(None),
            ready_error: Mutex::new(None),
            deleted: AtomicBool::new(false),
            fulfilled: AtomicBool::new(false),
            hbm_dirty: AtomicBool::new(false),
            ephemeral_hbm_bucket: std::sync::atomic::AtomicU8::new(NO_EPHEMERAL_HBM_BUCKET),
            external_ref_count: AtomicI64::new(1),
            storage_refcount: Arc::new(AtomicUsize::new(1)),
            host_pin_mode: crate::types::HostBufferPinMode::BounceSlabStaged,
            hbm_tiled_layout: None,
        }
    }

    /// Computes a deterministic high-bit-tagged content-lineage identifier (`>= 1 << 63`,
    ///
    /// disjoint from monotonic `next_id()` counters) for medium-small (`4 KiB..=64 KiB`) host payloads so repeated SPMD host-to-device broadcasts hit per-device VM register memoization.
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

    /// Creates a transient small (`<= 64 KiB`) [`PjrtCoreBuffer`] whose authoritative payload is held in `inline_arc` and flushed lazily to `address` only if direct HBM access
    ///
    /// is requested.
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
    pub(super) fn new_ephemeral_inline(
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
            deferred_segmented_gather: Mutex::new(None),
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
            hbm_tiled_layout: None,
        }
    }

    /// Creates a large [`PjrtCoreBuffer`] backed by a reference-counted `deferred_arc` payload so replicated SPMD collective outputs (`AllReduce`,
    ///
    /// `AllGather`) share immutable output slabs across shards with zero per-shard post-barrier copies.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Owning logical TPU device.
    /// * `memory_id` - Owning memory space ID.
    /// * `shape` - Validated tensor shape.
    /// * `address` - Claimed or allocated HBM [`DeviceAddress`].
    /// * `deferred_arc` - Shared reference-counted unpadded output payload bytes.
    /// * `hal` - Backing HAL instance.
    pub(super) fn new_deferred_hbm_arc(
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
            deferred_segmented_gather: Mutex::new(None),
            ready_error: Mutex::new(None),
            deleted: AtomicBool::new(false),
            fulfilled: AtomicBool::new(false),
            hbm_dirty: AtomicBool::new(true),
            ephemeral_hbm_bucket: std::sync::atomic::AtomicU8::new(NO_EPHEMERAL_HBM_BUCKET),
            external_ref_count: AtomicI64::new(1),
            storage_refcount: Arc::new(AtomicUsize::new(1)),
            host_pin_mode: crate::types::HostBufferPinMode::BounceSlabStaged,
            hbm_tiled_layout: None,
        }
    }

    /// Creates a large [`PjrtCoreBuffer`] backed by a zero-copy [`DeferredSegmentedGather`] view across `sources`.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Owning logical TPU device.
    /// * `memory_id` - Owning memory space ID.
    /// * `shape` - Validated tensor shape.
    /// * `address` - Allocated HBM [`DeviceAddress`].
    /// * `gather` - Zero-copy segmented gather descriptor.
    /// * `hal` - Backing HAL instance.
    pub(super) fn new_deferred_segmented_gather(
        device_id: DeviceId,
        memory_id: MemorySpaceId,
        shape: Shape,
        address: DeviceAddress,
        gather: DeferredSegmentedGather,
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
            deferred_segmented_gather: Mutex::new(Some(gather)),
            ready_error: Mutex::new(None),
            deleted: AtomicBool::new(false),
            fulfilled: AtomicBool::new(false),
            hbm_dirty: AtomicBool::new(true),
            ephemeral_hbm_bucket: std::sync::atomic::AtomicU8::new(NO_EPHEMERAL_HBM_BUCKET),
            external_ref_count: AtomicI64::new(1),
            storage_refcount: Arc::new(AtomicUsize::new(1)),
            host_pin_mode: crate::types::HostBufferPinMode::BounceSlabStaged,
            hbm_tiled_layout: None,
        }
    }

    /// Materializes `self.deferred_segmented_gather` (if present) into `self.deferred_hbm_bytes`.
    pub(super) fn materialize_segmented_gather_if_needed(&self) -> Option<Arc<Vec<u8>>> {
        let gather = self.deferred_segmented_gather.lock().take()?;
        let out_total = gather.sources.len().saturating_mul(gather.seg_len);
        let mut dst_b = crate::hal::emulator::take_uninit_large_hbm_slab_capacity(out_total);
        for src_arc in gather.sources.iter() {
            let sub = src_arc
                .get(gather.src_offset..gather.src_offset.saturating_add(gather.seg_len))
                .unwrap_or(&[]);
            dst_b.extend_from_slice(sub);
        }
        let arc_v = Arc::new(dst_b);
        *self.deferred_hbm_bytes.lock() = Some(Arc::clone(&arc_v));
        Some(arc_v)
    }

    /// Returns a zero-copy `Arc<Vec<u8>>` clone when this buffer holds a `> 16 MiB` deferred HBM payload
    /// or a fresh `64 KiB..=16 MiB` pooled slab snapshot without touching `PCIe` BAR2 MMIO.
    pub(super) fn borrow_deferred_hbm_arc(&self) -> Option<Arc<Vec<u8>>> {
        if let Some(arc_g) = self.materialize_segmented_gather_if_needed() {
            return Some(arc_g);
        }
        if let Some(ref arc_v) = *self.deferred_hbm_bytes.lock() {
            return Some(Arc::clone(arc_v));
        }
        let cur_ep = crate::runtime_state::current_hal_hbm_write_epoch();
        let slab_guard = self.pooled_fast_slab.lock();
        if let Some((ep, ref slab)) = *slab_guard
            && ep == cur_ep
        {
            let copied = crate::hal::emulator::copy_slice_to_uninit_large_hbm_slab(slab.as_slice());
            drop(slab_guard);
            let arc_v = Arc::new(copied);
            if arc_v.len() >= 1_048_576 {
                *self.deferred_hbm_bytes.lock() = Some(Arc::clone(&arc_v));
            }
            return Some(arc_v);
        }
        None
    }

    /// Takes ownership of any deferred HBM vector when this buffer is about to be donated into the
    /// next SPMD execution step, avoiding both `to_host_bytes` and HBM writeback copies.
    pub(super) fn take_deferred_hbm_vec_for_donation(&self) -> Option<Vec<u8>> {
        let _ = self.materialize_segmented_gather_if_needed();
        let arc_v = self.deferred_hbm_bytes.lock().take()?;
        self.hbm_dirty.store(false, Ordering::Release);
        Some(Arc::try_unwrap(arc_v).unwrap_or_else(|shared| (*shared).clone()))
    }

    /// Flushes any deferred payload to `self.address` and detaches `self.address` from [`crate::hal::EphemeralSmallHbmPool`] recycling so a `PJRT_RawBuffer` alias observes
    ///
    /// true HBM deallocation on `PJRT_Buffer_Delete` without pool use-after-recycle aliasing.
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
            let _ = self.materialize_segmented_gather_if_needed();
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
            let n_copy = unpadded.min(host_data.len());
            let mut inline =
                smallvec::SmallVec::<[u8; INLINE_SMALL_TENSOR_STACK_BYTES]>::with_capacity(
                    unpadded,
                );
            inline.extend_from_slice(host_data.get(..n_copy).unwrap_or(&[]));
            // SAFETY: `inline` was reserved for `unpadded >= n_copy` bytes; zero-filling the
            // remaining `unpadded - n_copy` bytes initializes the full `[0..unpadded)` span.
            unsafe {
                std::ptr::write_bytes(inline.as_mut_ptr().add(n_copy), 0, unpadded - n_copy);
                inline.set_len(unpadded);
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
        } else if host_data.len() >= unpadded {
            let slice = host_data.get(..unpadded).unwrap_or(host_data);
            let slab_vec = crate::hal::emulator::copy_slice_to_uninit_large_hbm_slab(slice);
            self.recycle_deferred_hbm_locked();
            *self.deferred_hbm_bytes.lock() = Some(Arc::new(slab_vec));
        }
    }

    /// Releases and recycles any uniquely-owned [`AlignedTensorSlab`] attached to this buffer.
    pub(super) fn recycle_pooled_fast_slab_locked(&self) {
        let prev = self.pooled_fast_slab.lock().take();
        if let Some((_, arc_slab)) = prev
            && let Ok(owned) = Arc::try_unwrap(arc_slab)
        {
            global_aligned_tensor_slab_pool().recycle_slab(owned);
        }
    }

    /// Releases and recycles any uniquely-owned deferred HBM slab attached to this buffer.
    pub(super) fn recycle_deferred_hbm_locked(&self) {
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
        *self.deferred_segmented_gather.lock() = None;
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
        if self.hbm_tiled_layout.is_some() {
            let untiled = self.to_host_bytes()?;
            let avail = copy_len.min(untiled.len());
            if let (Some(d), Some(s)) = (dst.get_mut(..avail), untiled.get(..avail)) {
                d.copy_from_slice(s);
            }
            return Ok(avail);
        }
        let is_dirty = self.hbm_dirty.load(Ordering::Acquire);
        let cur_epoch = crate::runtime_state::current_hal_hbm_write_epoch();
        {
            let guard = self.inline_small_bytes.lock();
            if let Some((ep, ref inline)) = *guard
                && (is_dirty || ep == cur_epoch)
            {
                let avail = copy_len.min(inline.len());
                dst.get_mut(..avail)
                    .unwrap_or(&mut [])
                    .copy_from_slice(inline.get(..avail).unwrap_or(&[]));
                drop(guard);
                return Ok(avail);
            }
        }
        {
            let gather_guard = self.deferred_segmented_gather.lock();
            if let Some(ref g) = *gather_guard
                && g.seg_len > 0
            {
                let total_avail = g.sources.len().saturating_mul(g.seg_len);
                let avail = copy_len.min(total_avail);
                let mut written = 0_usize;
                for src_arc in g.sources.iter() {
                    if written >= avail {
                        break;
                    }
                    let take_n = (avail - written).min(g.seg_len);
                    let src_sub = src_arc
                        .get(g.src_offset..g.src_offset.saturating_add(take_n))
                        .unwrap_or(&[]);
                    dst.get_mut(written..written + src_sub.len())
                        .into_iter()
                        .for_each(|dst_sub| dst_sub.copy_from_slice(src_sub));
                    written += src_sub.len();
                }
                drop(gather_guard);
                return Ok(written);
            }
        }
        {
            let def_guard = self.deferred_hbm_bytes.lock();
            if let Some(ref arc_v) = *def_guard {
                let avail = copy_len.min(arc_v.len());
                dst.get_mut(..avail)
                    .unwrap_or(&mut [])
                    .copy_from_slice(arc_v.get(..avail).unwrap_or(&[]));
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
                dst.get_mut(..avail)
                    .unwrap_or(&mut [])
                    .copy_from_slice(slab.as_slice().get(..avail).unwrap_or(&[]));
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
        if let Some((geometry, rows, cols, order, tiled_bytes)) = self.hbm_tiled_layout {
            let mut raw_tiled = vec![0_u8; tiled_bytes];
            self.hal
                .read_device_memory(self.device_id, self.address, &mut raw_tiled)?;
            return crate::hal::untile_hbm_to_host_matrix(
                &raw_tiled,
                rows,
                cols,
                self.shape.element_type,
                order,
                geometry,
            );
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
        let _ = self.materialize_segmented_gather_if_needed();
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
    #[allow(clippy::too_many_lines)]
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
        if let Some((geometry, rows, cols, order, tiled_bytes)) = self.hbm_tiled_layout {
            let new_addr = self.hal.allocate_device_memory(
                dst_device,
                MemoryKind::DeviceHbm,
                ByteSize(tiled_bytes),
            )?;
            self.hal.copy_device_to_device(
                self.device_id,
                self.address,
                dst_device,
                new_addr,
                ByteSize(tiled_bytes),
            )?;
            let mut copied = Self::new(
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
            copied.hbm_tiled_layout = Some((geometry, rows, cols, order, tiled_bytes));
            return Ok(copied);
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
                deferred_segmented_gather: Mutex::new(None),
                ready_error: Mutex::new(None),
                deleted: AtomicBool::new(false),
                fulfilled: AtomicBool::new(false),
                hbm_dirty: AtomicBool::new(false),
                ephemeral_hbm_bucket: std::sync::atomic::AtomicU8::new(NO_EPHEMERAL_HBM_BUCKET),
                external_ref_count: AtomicI64::new(1),
                storage_refcount: Arc::clone(&self.storage_refcount),
                host_pin_mode: self.host_pin_mode,
                hbm_tiled_layout: None,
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
    ///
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

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! Unit tests for `DeferredSegmentedGather` readback/materialization and `>= 1 MiB` slab promotion.

    use super::*;

    /// Verifies `new_deferred_segmented_gather`, partial/full `read_into_host_slice`, `seg_len == 0`
    /// fallback, `materialize_segmented_gather_if_needed`, and `>= 1 MiB` `borrow_deferred_hbm_arc` promotion.
    ///
    /// # Errors
    ///
    /// Returns `LibTpuError` if simulated buffer allocation or readback fails.
    #[test]
    fn test_deferred_segmented_gather_and_1mib_arc_promotion() -> LibTpuResult<()> {
        let client = PjrtCoreClient::from_simulated(&TpuInitConfig::default());
        let sh_16 = Shape::new(ElementType::U8, vec![16], None, None)?;
        let addr_zero = client.hal.allocate_device_memory(
            DeviceId(0),
            MemoryKind::DeviceHbm,
            sh_16.on_device_byte_size(),
        )?;
        client
            .hal
            .write_device_memory(DeviceId(0), addr_zero, &[9_u8; 16])?;
        let zero_seg_buf = PjrtCoreBuffer::new_deferred_segmented_gather(
            DeviceId(0),
            MemorySpaceId(0),
            sh_16.clone(),
            addr_zero,
            DeferredSegmentedGather {
                sources: Arc::new(vec![Arc::new(vec![1_u8; 16])]),
                src_offset: 0,
                seg_len: 0,
            },
            Arc::clone(&client.hal),
        );
        let mut fallback_out = [0_u8; 16];
        assert_eq!(zero_seg_buf.read_into_host_slice(&mut fallback_out)?, 16);
        assert_eq!(fallback_out, [9_u8; 16]);
        zero_seg_buf.delete()?;

        let sources = Arc::new(vec![
            Arc::new(vec![0_u8, 0, 0, 0, 1, 2, 3, 4]),
            Arc::new(vec![0_u8, 0, 0, 0, 5, 6, 7, 8]),
            Arc::new(vec![0_u8, 0, 0, 0, 9, 10, 11, 12]),
            Arc::new(vec![0_u8, 0, 0, 0, 13, 14, 15, 16]),
        ]);
        let addr_gather = client.hal.allocate_device_memory(
            DeviceId(0),
            MemoryKind::DeviceHbm,
            sh_16.on_device_byte_size(),
        )?;
        let gather_buf = PjrtCoreBuffer::new_deferred_segmented_gather(
            DeviceId(0),
            MemorySpaceId(0),
            sh_16,
            addr_gather,
            DeferredSegmentedGather {
                sources,
                src_offset: 4,
                seg_len: 4,
            },
            Arc::clone(&client.hal),
        );
        // Partial `dst` triggers `written >= avail` early break on remaining source shards
        let mut partial = [0_u8; 6];
        assert_eq!(gather_buf.read_into_host_slice(&mut partial)?, 6);
        assert_eq!(partial, [1, 2, 3, 4, 5, 6]);
        // Full `dst` reads all 4 segments without hitting `written >= avail`
        let mut full = [0_u8; 16];
        assert_eq!(gather_buf.read_into_host_slice(&mut full)?, 16);
        assert_eq!(
            full,
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
        );
        // First `borrow_deferred_hbm_arc` materializes `DeferredSegmentedGather`; second hits `deferred_hbm_bytes`
        let mat1 = gather_buf
            .borrow_deferred_hbm_arc()
            .ok_or(LibTpuError::NullPointer { parameter: "mat1" })?;
        assert_eq!(mat1.as_slice(), &full);
        let mat2 = gather_buf
            .borrow_deferred_hbm_arc()
            .ok_or(LibTpuError::NullPointer { parameter: "mat2" })?;
        assert_eq!(mat2.as_slice(), &full);
        gather_buf.delete()?;

        // `borrow_deferred_hbm_arc` promotes `>= 1_048_576`-byte pooled fast slab into `deferred_hbm_bytes`
        let sh_1mib = Shape::new(ElementType::U8, vec![1_048_576], None, None)?;
        let host_1mib = vec![0x5A_u8; 1_048_576];
        let buf_1mib = client.buffer_from_host(DeviceId(0), sh_1mib, &host_1mib)?;
        assert!(buf_1mib.has_pooled_fast_slab());
        let promoted = loop {
            if let Some((ref mut ep, _)) = *buf_1mib.pooled_fast_slab.lock() {
                *ep = crate::runtime_state::current_hal_hbm_write_epoch();
            }
            if let Some(arc_p) = buf_1mib.borrow_deferred_hbm_arc() {
                break arc_p;
            }
        };
        assert_eq!(promoted.len(), 1_048_576);
        assert!(buf_1mib.deferred_hbm_bytes.lock().is_some());
        buf_1mib.delete()?;

        // Stale `pooled_fast_slab` epoch (`ep != cur_ep`) returns `None` from `borrow_deferred_hbm_arc`.
        let sh_128k = Shape::new(ElementType::U8, vec![131_072], None, None)?;
        let stale_payload = vec![0x11_u8; 131_072];
        let buf_stale = client.buffer_from_host(DeviceId(0), sh_128k, &stale_payload)?;
        if let Some((ref mut ep, _)) = *buf_stale.pooled_fast_slab.lock() {
            *ep = crate::runtime_state::current_hal_hbm_write_epoch().wrapping_add(1_000_000_007);
        }
        assert!(buf_stale.borrow_deferred_hbm_arc().is_none());
        buf_stale.delete()?;
        Ok(())
    }
}
