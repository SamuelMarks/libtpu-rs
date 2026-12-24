//! `CrossHostTransferRegistry` asynchronous cross-host P2P send/recv rendezvous engine.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Waiting destination HBM buffer registered when `receive_buffers` arrives before `send_buffers`.
pub(super) struct PendingCrossHostReceive {
    /// Destination logical [`DeviceId`].
    pub(super) device_id: DeviceId,
    /// Destination HBM [`DeviceAddress`].
    pub(super) address: DeviceAddress,
    /// Destination unpadded byte capacity.
    pub(super) byte_len: usize,
    /// Backing [`TpuHal`] used to write received HBM payload bytes.
    pub(super) hal: Arc<dyn TpuHal>,
    /// Completion event signaled once payload bytes land in destination HBM.
    pub(super) done_event: Arc<PjrtCoreEvent>,
}

/// Synchronized mailbox pairing `PJRT_CrossHostTransfers` `SendBuffers` and `ReceiveBuffers` by key/tag.
pub struct CrossHostTransferRegistry {
    /// Staged outbound payloads waiting for a matching `receive_buffers` call, keyed by `transfer_key`.
    pub(super) staged_sends: Mutex<BTreeMap<i64, VecDeque<Vec<Vec<u8>>>>>,
    /// Waiting inbound destination buffers registered before `send_buffers`, keyed by `transfer_key`.
    pub(super) pending_receives: Mutex<BTreeMap<i64, VecDeque<Vec<PendingCrossHostReceive>>>>,
    /// Attached [`SharedTpuRuntimeState`] recording cross-host DMA bytes.
    pub(super) runtime_state: Arc<SharedTpuRuntimeState>,
}

impl std::fmt::Debug for CrossHostTransferRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CrossHostTransferRegistry")
            .field("staged_keys", &self.staged_sends.lock().len())
            .field("pending_receive_keys", &self.pending_receives.lock().len())
            .finish_non_exhaustive()
    }
}

impl Default for CrossHostTransferRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl CrossHostTransferRegistry {
    /// Creates an empty [`CrossHostTransferRegistry`] attached to [`global_shared_runtime_state`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_runtime_state(Arc::clone(global_shared_runtime_state()))
    }

    /// Creates an empty [`CrossHostTransferRegistry`] bound to `runtime_state`.
    ///
    /// # Arguments
    ///
    /// * `runtime_state` - Shared telemetry and `XSpace` trace state.
    #[must_use]
    pub const fn with_runtime_state(runtime_state: Arc<SharedTpuRuntimeState>) -> Self {
        Self {
            staged_sends: Mutex::new(BTreeMap::new()),
            pending_receives: Mutex::new(BTreeMap::new()),
            runtime_state,
        }
    }

    /// Synthesizes a deterministic wire transfer descriptor for `(transfer_key, buffer_index, byte_len)`.
    ///
    /// # Arguments
    ///
    /// * `transfer_key` - Rendezvous tag pairing sender and receiver.
    /// * `buffer_index` - Ordinal of the buffer within the batch.
    /// * `byte_len` - Unpadded payload byte length.
    #[must_use]
    pub fn format_serialized_descriptor(
        transfer_key: i64,
        buffer_index: usize,
        byte_len: usize,
    ) -> Vec<u8> {
        format!("LTPU_XHOST_V1:key={transfer_key}:idx={buffer_index}:bytes={byte_len}").into_bytes()
    }

    /// Reads HBM payload bytes from `src_buffers`, invokes `descriptor_cb` when supplied,
    ///
    /// fulfills any waiting `receive_buffers` call for `transfer_key` (or stages payloads in the mailbox), and returns ready send completion [`PjrtCoreEvent`]s.
    ///
    /// # Arguments
    ///
    /// * `transfer_key` - Rendezvous key/tag pairing sender and receiver.
    /// * `src_buffers` - Source [`PjrtCoreBuffer`] handles to transmit.
    /// * `descriptor_cb` - Optional callback invoked with `(buffer_index, serialized_descriptor)`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `src_buffers` is empty, any buffer is deleted, or HBM DMA fails.
    pub fn send_buffers(
        &self,
        transfer_key: i64,
        src_buffers: &[&PjrtCoreBuffer],
        mut descriptor_cb: Option<CrossHostDescriptorCallback<'_>>,
    ) -> LibTpuResult<Vec<Arc<PjrtCoreEvent>>> {
        if src_buffers.is_empty() {
            return Err(LibTpuError::InvalidArgument {
                parameter: "buffers",
                reason: String::from("CrossHostTransfers SendBuffers requires >= 1 buffer"),
            });
        }
        let mut payloads = Vec::with_capacity(src_buffers.len());
        let mut events = Vec::with_capacity(src_buffers.len());
        let mut total_bytes = 0_u64;
        for (idx, buf) in src_buffers.iter().enumerate() {
            let bytes = buf.to_host_bytes()?;
            total_bytes = total_bytes.saturating_add(u64::try_from(bytes.len()).unwrap_or(0));
            if let Some(cb) = descriptor_cb.as_deref_mut() {
                let desc = Self::format_serialized_descriptor(transfer_key, idx, bytes.len());
                cb(idx, &desc);
            }
            payloads.push(bytes);
            events.push(Arc::new(PjrtCoreEvent::ready_ok()));
        }

        let waiting = {
            let mut recv_guard = self.pending_receives.lock();
            let popped = recv_guard
                .get_mut(&transfer_key)
                .and_then(VecDeque::pop_front);
            if recv_guard
                .get(&transfer_key)
                .is_some_and(VecDeque::is_empty)
            {
                recv_guard.remove(&transfer_key);
            }
            popped
        };

        if let Some(recv_batch) = waiting {
            if recv_batch.len() != payloads.len() {
                for slot in &recv_batch {
                    slot.done_event.fail_with_reason(format!(
                        "CrossHostTransfers buffer count mismatch: sent {} vs expected {}",
                        payloads.len(),
                        recv_batch.len()
                    ));
                }
                return Err(LibTpuError::InvalidArgument {
                    parameter: "buffers",
                    reason: format!(
                        "CrossHostTransfers buffer count mismatch for key {transfer_key}"
                    ),
                });
            }
            for (payload, slot) in payloads.iter().zip(recv_batch.iter()) {
                let copy_len = slot.byte_len.min(payload.len());
                let slice = payload.get(..copy_len).unwrap_or(payload);
                slot.hal
                    .write_device_memory(slot.device_id, slot.address, slice)?;
                slot.done_event.set(None);
            }
        } else {
            self.staged_sends
                .lock()
                .entry(transfer_key)
                .or_default()
                .push_back(payloads);
        }

        self.runtime_state.record_dma_d2d(total_bytes);
        Ok(events)
    }

    /// Pairs `dst_buffers` with a matching `send_buffers` batch for `transfer_key`,
    ///
    /// copying real HBM payload bytes immediately when already staged (or registering pending HBM destinations completed when `send_buffers` arrives) and returning completion [`PjrtCoreEvent`]s.
    ///
    /// # Arguments
    ///
    /// * `transfer_key` - Rendezvous key/tag pairing sender and receiver.
    /// * `dst_buffers` - Destination [`PjrtCoreBuffer`] handles receiving HBM payloads.
    /// * `descriptor_cb` - Optional callback invoked with `(buffer_index, serialized_descriptor)`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `dst_buffers` is empty, any destination buffer is deleted,
    /// staged buffer counts mismatch, or HBM write fails.
    pub fn receive_buffers(
        &self,
        transfer_key: i64,
        dst_buffers: &[&PjrtCoreBuffer],
        mut descriptor_cb: Option<CrossHostDescriptorCallback<'_>>,
    ) -> LibTpuResult<Vec<Arc<PjrtCoreEvent>>> {
        if dst_buffers.is_empty() {
            return Err(LibTpuError::InvalidArgument {
                parameter: "buffers",
                reason: String::from("CrossHostTransfers ReceiveBuffers requires >= 1 buffer"),
            });
        }
        for (idx, dst) in dst_buffers.iter().enumerate() {
            if dst.is_deleted() {
                return Err(LibTpuError::BufferDeleted {
                    buffer_id: dst.id.0,
                });
            }
            if let Some(cb) = descriptor_cb.as_deref_mut() {
                let desc = Self::format_serialized_descriptor(
                    transfer_key,
                    idx,
                    dst.shape.unpadded_byte_size().0,
                );
                cb(idx, &desc);
            }
        }

        for dst in dst_buffers {
            dst.clear_inline_small_bytes();
        }
        let staged = {
            let mut send_guard = self.staged_sends.lock();
            let popped = send_guard
                .get_mut(&transfer_key)
                .and_then(VecDeque::pop_front);
            if send_guard
                .get(&transfer_key)
                .is_some_and(VecDeque::is_empty)
            {
                send_guard.remove(&transfer_key);
            }
            popped
        };

        if let Some(payloads) = staged {
            if payloads.len() != dst_buffers.len() {
                return Err(LibTpuError::InvalidArgument {
                    parameter: "buffers",
                    reason: format!(
                        "CrossHostTransfers staged count ({}) mismatches destination count ({})",
                        payloads.len(),
                        dst_buffers.len()
                    ),
                });
            }
            let mut events = Vec::with_capacity(dst_buffers.len());
            for (payload, dst) in payloads.iter().zip(dst_buffers.iter()) {
                let copy_len = dst.shape.unpadded_byte_size().0.min(payload.len());
                let slice = payload.get(..copy_len).unwrap_or(payload);
                dst.hal
                    .write_device_memory(dst.device_id, dst.address, slice)?;
                events.push(Arc::new(PjrtCoreEvent::ready_ok()));
            }
            Ok(events)
        } else {
            let mut slots = Vec::with_capacity(dst_buffers.len());
            let mut events = Vec::with_capacity(dst_buffers.len());
            for dst in dst_buffers {
                let ev = Arc::new(PjrtCoreEvent::pending());
                slots.push(PendingCrossHostReceive {
                    device_id: dst.device_id,
                    address: dst.address,
                    byte_len: dst.shape.unpadded_byte_size().0,
                    hal: Arc::clone(&dst.hal),
                    done_event: Arc::clone(&ev),
                });
                events.push(ev);
            }
            self.pending_receives
                .lock()
                .entry(transfer_key)
                .or_default()
                .push_back(slots);
            Ok(events)
        }
    }
}

/// Process-wide singleton [`CrossHostTransferRegistry`] backing `PJRT_CrossHostTransfers_Extension`.
pub(super) static GLOBAL_CROSS_HOST_TRANSFER_REGISTRY: OnceLock<CrossHostTransferRegistry> =
    OnceLock::new();

/// Returns a reference to the process-wide [`CrossHostTransferRegistry`].
#[must_use]
pub fn global_cross_host_transfer_registry() -> &'static CrossHostTransferRegistry {
    GLOBAL_CROSS_HOST_TRANSFER_REGISTRY.get_or_init(CrossHostTransferRegistry::new)
}
