//! SPMD output staging, `PjrtCoreAsyncTransferManager`, and `PjrtCoreClient`.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use crate::proto::{CompileOptionsProtoExt as _, ProtoSchemaMessage as _};

/// Extracts `(rows, cols)` when `shape` qualifies for automatic `(8, 128)` `Tiled8x128` HBM tiling
/// on physical `TensorCore`/`MXU` silicon.
///
/// # Arguments
///
/// * `shape` - Candidate tensor [`Shape`].
fn tiled_8x128_rows_cols(shape: &Shape) -> Option<(usize, usize)> {
    if !crate::hal::should_use_hardware_tiled_8x128_hbm(shape) {
        return None;
    }
    let rows = usize::try_from(shape.dims.first().copied()?).ok()?;
    let cols = usize::try_from(shape.dims.get(1).copied()?).ok()?;
    Some((rows, cols))
}

impl PjrtCoreLoadedExecutable {
    /// Returns `true` when a replicated collective producing `coll_output_slot` is followed only by single-operand zero-copy shape/sharding passthroughs (`Identity`,
    ///
    /// `Reshape`, `Sharding`, `SPMDShardToFullShape`, `SPMDFullToShardShape`) terminating in a single live-out result.
    ///
    /// # Arguments
    ///
    /// * `coll_output_slot` - Register slot written by the replicated collective bundle.
    /// * `tail_bundles` - Remaining SPMD [`crate::compiler::TpuInstructionBundle`]s after the collective.
    /// * `output_slots` - Program live-out register slot indices.
    /// * `output_shapes_len` - Total number of program output shapes.
    pub(super) fn terminal_replicated_bcast_ok(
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
    pub(super) fn stage_spmd_output_slot(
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
        if self.hal.compute_execution_provenance(dev_id)
            == crate::types::ComputeExecutionProvenance::PhysicalAsicTensorCore
        {
            let addr = if let Some((donor_p_idx, donor_buf)) = donor_opt {
                donor_buf.claim_donated_storage_in_place(prog_name, donor_p_idx, out_idx)?
            } else {
                self.hal
                    .allocate_device_memory(dev_id, MemoryKind::DeviceHbm, on_dev_sz)?
            };
            let raw_src: &[u8] = shared_bcast_arc
                .as_deref()
                .map_or(clipped.as_slice(), Vec::as_slice);
            let mut out_buf = PjrtCoreBuffer::new(
                dev_id,
                memory_id,
                out_shape.clone(),
                addr,
                Arc::clone(&self.hal),
            );
            if !raw_src.is_empty() {
                if let Some((rows, cols)) = tiled_8x128_rows_cols(out_shape)
                    && raw_src.len() == out_shape.unpadded_byte_size().0
                {
                    let tiled = crate::hal::tile_host_matrix_to_hbm(
                        raw_src,
                        rows,
                        cols,
                        out_shape.element_type,
                        crate::hal::HostMatrixOrder::RowMajor,
                        crate::hal::HbmTileGeometry::Tiled8x128,
                        None,
                    )?;
                    let tiled_len = tiled.len();
                    self.hal.write_device_memory(dev_id, addr, &tiled)?;
                    out_buf.hbm_tiled_layout = Some((
                        crate::hal::HbmTileGeometry::Tiled8x128,
                        rows,
                        cols,
                        crate::hal::HostMatrixOrder::RowMajor,
                        tiled_len,
                    ));
                } else {
                    self.hal.write_device_memory(dev_id, addr, raw_src)?;
                }
            }
            return Ok((out_buf, None));
        }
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
    pub(super) fn finalize_staged_spmd_outputs(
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
    pub(super) fn write_register_slot(registers: &mut [Vec<u8>], slot: usize, value: Vec<u8>) {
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
        let is_phys_asic = hal.compute_execution_provenance(device_id)
            == crate::types::ComputeExecutionProvenance::PhysicalAsicTensorCore;
        let mut buffers = Vec::with_capacity(count);
        let mut buffer_sizes = Vec::with_capacity(count);
        for shape in shapes {
            let unpadded_usize = shape.unpadded_byte_size().0;
            let unpadded = i64::try_from(unpadded_usize).unwrap_or(0);
            let on_dev = shape.on_device_byte_size();
            let addr = hal.allocate_device_memory(device_id, MemoryKind::DeviceHbm, on_dev)?;
            let tiled_dims = if is_phys_asic {
                tiled_8x128_rows_cols(&shape)
            } else {
                None
            };
            let mut buf = PjrtCoreBuffer::new(
                device_id,
                memory_id,
                shape,
                addr,
                Arc::clone(hal),
            );
            if let Some((rows, cols)) = tiled_dims {
                buf.hbm_tiled_layout = Some((
                    crate::hal::HbmTileGeometry::Tiled8x128,
                    rows,
                    cols,
                    crate::hal::HostMatrixOrder::RowMajor,
                    unpadded_usize,
                ));
            }
            buffers.push(Arc::new(buf));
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
        if let Some((geom, rows, cols, order, _)) = buf.hbm_tiled_layout
            && data.len() == buf.shape.unpadded_byte_size().0
        {
            let tiled = crate::hal::tile_host_matrix_to_hbm(
                data,
                rows,
                cols,
                buf.shape.element_type,
                order,
                geom,
                None,
            )?;
            return buf
                .hal
                .write_device_memory(buf.device_id, buf.address, &tiled);
        }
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
        if let Some((geom, rows, cols, order, _)) = buf.hbm_tiled_layout
            && payload.len() == unpadded
        {
            let tiled = crate::hal::tile_host_matrix_to_hbm(
                payload,
                rows,
                cols,
                buf.shape.element_type,
                order,
                geom,
                None,
            )?;
            return buf
                .hal
                .write_device_memory(buf.device_id, buf.address, &tiled);
        }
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

    /// Creates a [`PjrtCoreClient`] honoring [`crate::config::TpuExecutionTargetMode`],
    ///
    /// returning a structured [`LibTpuError`] immediately if `PhysicalSiliconStrict` hardware attach fails.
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

    /// Reports whether this client's devices are bound to [`crate::config::ExecutionBackendProvenance::PhysicalTpuSilicon`] or
    ///
    /// [`crate::config::ExecutionBackendProvenance::VirtualEmulator`].
    #[must_use]
    pub fn execution_backend_provenance(&self) -> crate::config::ExecutionBackendProvenance {
        self.hal.execution_backend_provenance()
    }

    /// Reports the physical Linux `PCIe` character-device attachment state of this client
    /// ([`crate::types::PciDeviceAttachmentKind`]).
    #[must_use]
    pub fn pci_device_attachment(&self) -> crate::types::PciDeviceAttachmentKind {
        self.hal.pci_device_attachment()
    }

    /// Reports where tensor operations actually execute for `device_id` on this client
    /// ([`crate::types::ComputeExecutionProvenance`]).
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical TPU [`DeviceId`].
    #[must_use]
    pub fn compute_execution_provenance(
        &self,
        device_id: DeviceId,
    ) -> crate::types::ComputeExecutionProvenance {
        self.hal.compute_execution_provenance(device_id)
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

    /// Gathers non-compact / signed-stride host elements via `0.0.55` [`crate::proto::StridedGatherProto`]
    /// into dense major-to-minor storage and allocates a [`PjrtCoreBuffer`].
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical TPU device.
    /// * `shape` - Validated logical destination tensor shape.
    /// * `host_allocation` - Backing host memory slice spanning `0..gather_proto.src_byte_size`.
    /// * `gather_proto` - `xla.StridedGatherProto` specifying `element_size`, `counts`, `src_byte_offset`, `src_byte_size`, and `src_byte_strides`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::StridedGatherPlanInvalid`] if `gather_proto` fails bounds or overflow validation,
    /// or [`LibTpuError`] if device allocation/upload fails.
    pub fn buffer_from_host_strided_gather(
        &self,
        device_id: DeviceId,
        shape: Shape,
        host_allocation: &[u8],
        gather_proto: &crate::proto::StridedGatherProto,
    ) -> LibTpuResult<PjrtCoreBuffer> {
        use crate::proto::StridedGatherProtoExt as _;
        let spec = gather_proto.to_validated_gather_spec(host_allocation.len())?;
        let gathered = spec.gather_into_contiguous(host_allocation)?;
        self.buffer_from_host(device_id, shape, &gathered)
    }

    /// Creates a [`PjrtCoreBuffer`] whose physical HBM storage is pre-packed into `DeepSea`
    /// hardware-tiled layout (`(8, 128)` on `v2`–`v5p` or `(16, 256)` on `v6e`/`v7x`) via
    /// [`crate::hal::tile_host_matrix_to_hbm`] so intermediate device-to-device buffers remain
    /// in native systolic tile format until [`PjrtCoreBuffer::to_host_bytes`] is requested.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical TPU device.
    /// * `shape` - Validated `>= 1D` tensor shape (`8`-, `16`-, or `32`-bit element type).
    /// * `host_data` - Compact host matrix bytes (`shape.unpadded_byte_size()`).
    /// * `order` - Logical host storage order ([`crate::hal::HostMatrixOrder`]).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `shape` dimensions are zero, tiling fails, or HBM DMA fails.
    pub fn buffer_from_host_hardware_tiled(
        &self,
        device_id: DeviceId,
        shape: Shape,
        host_data: &[u8],
        order: crate::hal::HostMatrixOrder,
    ) -> LibTpuResult<PjrtCoreBuffer> {
        let dev = self.lookup_device(device_id)?;
        let geometry = crate::hal::HbmTileGeometry::for_generation(dev.description.spec.generation);
        let (rows, cols) = if shape.dims.is_empty() {
            (1_usize, 1_usize)
        } else if shape.dims.len() == 1 {
            let c = usize::try_from(shape.dims.first().copied().unwrap_or(1)).unwrap_or(1);
            (1_usize, c)
        } else {
            let last_idx = shape.dims.len() - 1;
            let mut r_prod = 1_usize;
            for &d in shape.dims.get(..last_idx).unwrap_or(&[]) {
                r_prod = r_prod.saturating_mul(usize::try_from(d).unwrap_or(0));
            }
            let c = usize::try_from(shape.dims.get(last_idx).copied().unwrap_or(0)).unwrap_or(0);
            (r_prod, c)
        };
        let tiled_bytes_vec = crate::hal::tile_host_matrix_to_hbm(
            host_data,
            rows,
            cols,
            shape.element_type,
            order,
            geometry,
            None,
        )?;
        let tiled_len = tiled_bytes_vec.len();
        let addr = self.hal.allocate_device_memory(
            device_id,
            MemoryKind::DeviceHbm,
            ByteSize(tiled_len),
        )?;
        let pre_ep = crate::runtime_state::current_hal_hbm_write_epoch();
        self.hal
            .write_device_memory(device_id, addr, &tiled_bytes_vec)?;
        crate::runtime_state::restore_hal_hbm_write_epoch(pre_ep);
        let mut buf = PjrtCoreBuffer::new(
            device_id,
            dev.default_memory_id,
            shape,
            addr,
            Arc::clone(&self.hal),
        );
        buf.hbm_tiled_layout = Some((geometry, rows, cols, order, tiled_len));
        Ok(buf)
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
        let unpadded_bytes = shape.unpadded_byte_size().0;
        let pin_mode = semantics.select_pin_mode(host_data.len(), is_contiguous_page_aligned);
        let is_phys_asic = self.hal.compute_execution_provenance(device_id)
            == crate::types::ComputeExecutionProvenance::PhysicalAsicTensorCore;
        let tiled_dims = if is_phys_asic {
            tiled_8x128_rows_cols(&shape)
        } else {
            None
        };
        let addr =
            self.hal
                .allocate_device_memory(device_id, MemoryKind::DeviceHbm, on_dev_size)?;
        let mut applied_tiled_layout = None;
        if !host_data.is_empty() {
            let pre_ep = crate::runtime_state::current_hal_hbm_write_epoch();
            if let Some((rows, cols)) = tiled_dims
                && host_data.len() == unpadded_bytes
            {
                let tiled = crate::hal::tile_host_matrix_to_hbm(
                    host_data,
                    rows,
                    cols,
                    shape.element_type,
                    crate::hal::HostMatrixOrder::RowMajor,
                    crate::hal::HbmTileGeometry::Tiled8x128,
                    None,
                )?;
                let tiled_len = tiled.len();
                self.hal.write_device_memory(device_id, addr, &tiled)?;
                applied_tiled_layout = Some((
                    crate::hal::HbmTileGeometry::Tiled8x128,
                    rows,
                    cols,
                    crate::hal::HostMatrixOrder::RowMajor,
                    tiled_len,
                ));
            } else {
                self.hal.write_device_memory(device_id, addr, host_data)?;
            }
            crate::runtime_state::restore_hal_hbm_write_epoch(pre_ep);
        } else if is_phys_asic && on_dev_size.0 > 0 {
            let pre_ep = crate::runtime_state::current_hal_hbm_write_epoch();
            self.hal
                .write_device_memory(device_id, addr, &vec![0_u8; on_dev_size.0])?;
            crate::runtime_state::restore_hal_hbm_write_epoch(pre_ep);
            if let Some((rows, cols)) = tiled_dims {
                applied_tiled_layout = Some((
                    crate::hal::HbmTileGeometry::Tiled8x128,
                    rows,
                    cols,
                    crate::hal::HostMatrixOrder::RowMajor,
                    unpadded_bytes,
                ));
            }
        }
        let mut buf = PjrtCoreBuffer::new(
            device_id,
            dev.default_memory_id,
            shape,
            addr,
            Arc::clone(&self.hal),
        );
        buf.host_pin_mode = pin_mode;
        buf.hbm_tiled_layout = applied_tiled_layout;
        if !host_data.is_empty() {
            if !is_phys_asic && buf.hbm_tiled_layout.is_none() {
                buf.cache_inline_small_bytes(host_data);
            }
            if (4096..=MAX_INLINE_SMALL_TENSOR_BYTES).contains(&host_data.len()) {
                buf.content_lineage_id.store(
                    PjrtCoreBuffer::content_hash_lineage_id(host_data),
                    Ordering::Relaxed,
                );
            }
        }
        Ok(buf)
    }

    /// Creates a [`PjrtCoreBuffer`] from `host_data` using deferred [`TpuHal::checkout_ephemeral_small_hbm`] staging for non-empty `<= 64 KiB` payloads (eliminating transient
    ///
    /// `VFIO_IOMMU_MAP_DMA` / `VFIO_IOMMU_UNMAP_DMA` kernel round-trips on `pmap` and scalar parameter uploads while flushing lazily via [`PjrtCoreBuffer::flush_dirty_hbm_if_needed`] on direct HBM access), delegating empty, `> 64 KiB`, or physical-silicon buffers to [`Self::buffer_from_host_with_semantics`].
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
        if host_data.is_empty()
            || on_dev_size.0 > MAX_INLINE_SMALL_TENSOR_BYTES
            || self.hal.compute_execution_provenance(device_id)
                == crate::types::ComputeExecutionProvenance::PhysicalAsicTensorCore
        {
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

    /// Allocates a [`PjrtCoreBuffer`] on `device_id` and streams `[file_offset_bytes .. +shape.unpadded_byte_size())` from `file_path` directly into HBM via
    ///
    /// [`TpuHal::load_file_slice_to_device_p2p`] (`Phase 2` §5.2).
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

    /// Parses only the `8`-byte little-endian header of `file_path` and streams `tensor_name` directly into single-device or multi-chip sharded (`ReplicatedAllChips`,
    ///
    /// `RowShardedAxis0`, `ColumnShardedAxis1`) [`PjrtCoreBuffer`] handles with zero intermediate host tensor copies.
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
    pub(super) fn execute_sharded_p2p_slice_plans(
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

    /// Resolves the ordered addressable [`DeviceId`] list for a compiled [`CompiledProgram`] from its serialized `CompileOptionsProto` (`device_assignment`, `device_ordinal`,
    ///
    /// `num_replicas`, `num_partitions`).
    ///
    /// # Arguments
    ///
    /// * `program` - Compiled program metadata.
    /// * `compile_options` - Raw serialized `CompileOptionsProto` bytes.
    pub(super) fn resolve_executable_addressable_devices(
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

    /// Builds a wire-compatible [`crate::proto::LocalTopologyProto`] (`xla/pjrt/distributed/protocol.proto`) describing all addressable local TPU devices managed by this host
    ///
    /// process.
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

    /// Performs a distributed multi-host topology exchange (`xla.LocalTopologyProto` -> `xla.GlobalTopologyProto`), publishing this process's local topology into `kv_store`,
    ///
    /// aggregating all `num_nodes` host topologies, assigning deterministic global device IDs (`0..total_devices`), and storing `"global_topology"`.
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
