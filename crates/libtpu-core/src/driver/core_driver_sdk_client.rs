//! `DistributedCoordinationEngine`, `TpuCoreDriver`, and `LibtpuSdkCoreClient`.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use crate::proto::ProtoSchemaMessage as _;

/// Distributed multi-host coordination, cross-host rendezvous, and `MegaScale` DCN state machine backing `xla.CoordinationService`, `PJRT_CrossHostTransfers_Extension`,
///
/// and `PJRT_Megascale_Extension`.
#[derive(Debug, Default)]
pub struct DistributedCoordinationEngine {
    /// Distributed key-value store (`key -> raw_bytes`) for multi-host topology and barrier state.
    pub kv_store: Mutex<BTreeMap<String, Vec<u8>>>,
    /// Cross-host tensor transfer rendezvous mailboxes (`rendezvous_tag -> payload_bytes`).
    pub cross_host_mailboxes: Mutex<BTreeMap<i64, Vec<u8>>>,
    /// Completed `MegaScale` DCN barrier counts indexed by barrier identifier.
    pub megascale_barriers: Mutex<BTreeMap<String, u64>>,
    /// Recorded `MegaScale` runtime errors (`MegaScaleRuntimeErrorProto` payloads).
    pub recorded_errors: Mutex<Vec<crate::proto::MegaScaleRuntimeErrorProto>>,
}

impl DistributedCoordinationEngine {
    /// Creates a new [`DistributedCoordinationEngine`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts a key-value entry into the distributed coordination store (`InsertKeyValue`).
    ///
    /// # Arguments
    ///
    /// * `key` - Coordination key string.
    /// * `value` - Raw value payload bytes.
    pub fn kv_put(&self, key: String, value: Vec<u8>) {
        self.kv_store.lock().insert(key, value);
    }

    /// Retrieves a key-value entry from the distributed coordination store (`GetKeyValue` / `TryGetKeyValue`).
    ///
    /// # Arguments
    ///
    /// * `key` - Coordination key string to look up.
    #[must_use]
    pub fn kv_get(&self, key: &str) -> Option<Vec<u8>> {
        self.kv_store.lock().get(key).cloned()
    }

    /// Deletes a key-value entry from the distributed coordination store (`DeleteKeyValue`).
    ///
    /// # Arguments
    ///
    /// * `key` - Coordination key string to delete.
    pub fn kv_delete(&self, key: &str) -> bool {
        self.kv_store.lock().remove(key).is_some()
    }

    /// Assembles a wire-encoded [`crate::proto::GlobalTopologyProto`] from all registered [`crate::proto::LocalTopologyProto`] entries in the coordination key-value store,
    ///
    /// assigning sequential global device IDs.
    ///
    /// # Arguments
    ///
    /// * `local_topologies` - Slice of host-local topology descriptors to merge.
    #[must_use]
    pub fn assemble_global_topology(
        &self,
        local_topologies: &[crate::proto::LocalTopologyProto],
    ) -> crate::proto::GlobalTopologyProto {
        let mut processes = Vec::with_capacity(local_topologies.len());
        let mut next_global_id: i32 = 0;
        for local in local_topologies {
            let mut proc_topo = local.clone();
            for dev in &mut proc_topo.devices {
                dev.global_device_id = next_global_id;
                next_global_id += 1;
            }
            processes.push(proc_topo);
        }
        crate::proto::GlobalTopologyProto { processes }
    }

    /// Sends a tensor buffer payload to a cross-host rendezvous tag (`PJRT_CrossHostTransfers_SendBuffers`).
    ///
    /// # Arguments
    ///
    /// * `tag` - Rendezvous tag identifier.
    /// * `payload` - Serialized tensor payload bytes.
    pub fn send_cross_host_buffer(&self, tag: i64, payload: Vec<u8>) {
        self.cross_host_mailboxes.lock().insert(tag, payload);
    }

    /// Receives a tensor buffer payload from a cross-host rendezvous tag (`PJRT_CrossHostTransfers_ReceiveBuffers`).
    ///
    /// # Arguments
    ///
    /// * `tag` - Rendezvous tag identifier.
    #[must_use]
    pub fn receive_cross_host_buffer(&self, tag: i64) -> Option<Vec<u8>> {
        self.cross_host_mailboxes.lock().remove(&tag)
    }

    /// Arrives at a `MegaScale` DCN multi-slice barrier (`PJRT_Megascale_Barrier`) and returns the arrival count.
    ///
    /// # Arguments
    ///
    /// * `barrier_id` - Unique barrier name.
    pub fn arrive_megascale_barrier(&self, barrier_id: &str) -> u64 {
        let mut guard = self.megascale_barriers.lock();
        let next = guard
            .get(barrier_id)
            .copied()
            .unwrap_or(0)
            .saturating_add(1);
        guard.insert(String::from(barrier_id), next);
        drop(guard);
        next
    }

    /// Records a `MegaScale` DCN runtime error (`PJRT_Megascale_LogError`).
    ///
    /// # Arguments
    ///
    /// * `error` - Structured [`crate::proto::MegaScaleRuntimeErrorProto`] to record.
    pub fn record_megascale_error(&self, error: crate::proto::MegaScaleRuntimeErrorProto) {
        self.recorded_errors.lock().push(error);
    }
}

/// Supported `SparseCore` hardware embedding optimizer algorithms (`tpu_embedding_configuration.proto`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SparseCoreOptimizer {
    /// Stochastic Gradient Descent (`SGD`).
    Sgd,
    /// Adaptive Gradient (`Adagrad`).
    Adagrad,
    /// Adaptive Moment Estimation (`Adam`).
    Adam,
    /// Follow-The-Regularized-Leader (`FTRL`).
    Ftrl,
    /// Root Mean Square Propagation (`RMSProp`).
    RmsProp,
    /// Adagrad with Nesterov/heavy-ball momentum (`AdagradMomentum`).
    AdagradMomentum,
}

/// Core backing state for `TpuDriver` (`TpuDriver_Open`, `Allocate`, `Compile`, `ExecuteProgram`).
pub struct TpuCoreDriver {
    /// Backing HAL implementation.
    pub hal: Arc<dyn TpuHal>,
    /// Initialization configuration.
    pub config: TpuInitConfig,
}

impl std::fmt::Debug for TpuCoreDriver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TpuCoreDriver")
            .field("generation", &self.config.generation)
            .finish_non_exhaustive()
    }
}

impl TpuCoreDriver {
    /// Opens a [`TpuCoreDriver`] with the given [`TpuInitConfig`].
    ///
    /// # Arguments
    ///
    /// * `config` - Initialization configuration.
    #[must_use]
    pub fn open(config: TpuInitConfig) -> Self {
        let hal = Arc::new(SimulatedTpuHal::new(&config));
        Self { hal, config }
    }

    /// Resets HBM statistics on `device_id` (`TpuDriver_Reset`).
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical TPU device.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `device_id` is invalid.
    pub fn reset(&self, device_id: DeviceId) -> LibTpuResult<()> {
        self.hal.clear_memory_stats(device_id)
    }

    /// Queries a summary string of the driver system topology (`TpuDriver_QuerySystemInfo`).
    #[must_use]
    pub fn query_system_info(&self) -> String {
        format!(
            "TpuDriver(gen={},devices={})",
            self.config.generation,
            self.config.chips_per_host() * self.config.total_hosts()
        )
    }

    /// Allocates a device buffer via the legacy `TpuDriver_Allocate` interface.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical TPU device.
    /// * `size` - Number of bytes to allocate.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if allocation fails.
    pub fn allocate(&self, device_id: DeviceId, size: ByteSize) -> LibTpuResult<DeviceAddress> {
        self.hal
            .allocate_device_memory(device_id, MemoryKind::DeviceHbm, size)
    }

    /// Deallocates a device buffer via `TpuDriver_Deallocate`.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical TPU device.
    /// * `address` - Allocated HBM device address.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if deallocation fails.
    pub fn deallocate(&self, device_id: DeviceId, address: DeviceAddress) -> LibTpuResult<()> {
        self.hal.deallocate_device_memory(device_id, address)
    }

    /// Transfers host bytes to device memory (`TpuDriver_TransferToDevice`).
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical TPU device.
    /// * `address` - Destination HBM device address.
    /// * `data` - Source host byte slice.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the transfer fails.
    pub fn transfer_to_device(
        &self,
        device_id: DeviceId,
        address: DeviceAddress,
        data: &[u8],
    ) -> LibTpuResult<()> {
        self.hal.write_device_memory(device_id, address, data)
    }

    /// Transfers device memory bytes to a host slice (`TpuDriver_TransferFromDevice`).
    ///
    /// # Arguments
    ///
    /// * `device_id` - Source logical TPU device.
    /// * `address` - Source HBM device address.
    /// * `out` - Destination host mutable byte slice.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the transfer fails.
    pub fn transfer_from_device(
        &self,
        device_id: DeviceId,
        address: DeviceAddress,
        out: &mut [u8],
    ) -> LibTpuResult<()> {
        self.hal.read_device_memory(device_id, address, out)
    }

    /// Transfers bytes between two device buffers (`TpuDriver_TransferFromDeviceToDevice`).
    ///
    /// # Arguments
    ///
    /// * `src_device` - Source logical TPU device.
    /// * `src_addr` - Source HBM device address.
    /// * `dst_device` - Destination logical TPU device.
    /// * `dst_addr` - Destination HBM device address.
    /// * `size` - Number of bytes to copy.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the copy fails.
    pub fn transfer_device_to_device(
        &self,
        src_device: DeviceId,
        src_addr: DeviceAddress,
        dst_device: DeviceId,
        dst_addr: DeviceAddress,
        size: ByteSize,
    ) -> LibTpuResult<()> {
        self.hal
            .copy_device_to_device(src_device, src_addr, dst_device, dst_addr, size)
    }

    /// Compiles an HLO program via `TpuDriver_Compile`.
    ///
    /// # Arguments
    ///
    /// * `code` - Raw HLO program bytes.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::CompilationFailed`] if compilation fails.
    pub fn compile(&self, code: &[u8]) -> LibTpuResult<CompiledProgram> {
        CompiledProgram::compile("hlo", code, b"")
    }

    /// Executes a compiled program on `device_id` (`TpuDriver_ExecuteProgram`).
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical TPU device.
    /// * `program` - Compiled program.
    /// * `inputs` - Input buffer addresses.
    /// * `outputs` - Output buffer addresses.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if execution fails.
    pub fn execute_program(
        &self,
        device_id: DeviceId,
        program: &CompiledProgram,
        inputs: &[DeviceAddress],
        outputs: &[DeviceAddress],
    ) -> LibTpuResult<()> {
        self.hal
            .execute_program(device_id, program, inputs, outputs)
    }
}

/// Strongly-typed descriptor for a registered SDK diagnostic debug callback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegisteredDebugCallback {
    /// Unique callback registration identifier.
    pub id: CallbackId,
    /// C function pointer address (`extern "C" fn(*mut c_void)`).
    pub callback_addr: usize,
    /// Opaque user data pointer address.
    pub user_data_addr: usize,
}

/// Core backing state for `LibtpuSdk_Client` (`GetLibtpuSdkApi`).
#[derive(Debug)]
pub struct LibtpuSdkCoreClient {
    /// Hostname reported by the SDK (`LibtpuSdk_GetHostName`).
    pub hostname: String,
    /// TPU generation.
    pub generation: TpuGeneration,
    /// Chip coordinates indexed by chip ordinal.
    pub chip_coordinates: Vec<ChipCoordinates>,
    /// Runtime metrics map (`metric_name -> (description, values)`).
    pub metrics: Mutex<BTreeMap<String, (String, Vec<f64>)>>,
    /// Registered debug callbacks (`callback_id -> RegisteredDebugCallback`).
    pub debug_callbacks: Mutex<BTreeMap<CallbackId, RegisteredDebugCallback>>,
    /// Shared process-wide telemetry and callback state.
    pub(super) runtime_state: Arc<SharedTpuRuntimeState>,
}

impl Default for LibtpuSdkCoreClient {
    fn default() -> Self {
        Self::new()
    }
}

impl LibtpuSdkCoreClient {
    /// Creates a new [`LibtpuSdkCoreClient`] attached to [`global_shared_runtime_state`].
    #[must_use]
    pub fn new() -> Self {
        Self::from_config(&TpuInitConfig::default())
    }

    /// Creates a new [`LibtpuSdkCoreClient`] configured from `config` and attached to
    /// [`global_shared_runtime_state`].
    ///
    /// # Arguments
    ///
    /// * `config` - TPU initialization configuration snapshot.
    #[must_use]
    pub fn from_config(config: &TpuInitConfig) -> Self {
        Self::with_runtime_state(config, Arc::clone(global_shared_runtime_state()))
    }

    /// Creates a new [`LibtpuSdkCoreClient`] bound to an explicit [`SharedTpuRuntimeState`].
    ///
    /// # Arguments
    ///
    /// * `config` - TPU initialization configuration snapshot.
    /// * `runtime_state` - Shared telemetry and callback state.
    #[must_use]
    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    pub fn with_runtime_state(
        config: &TpuInitConfig,
        runtime_state: Arc<SharedTpuRuntimeState>,
    ) -> Self {
        let cap_f64 = config.generation.hbm_capacity_bytes().0 as f64;
        let mut metrics = BTreeMap::new();
        for (name, desc, defaults) in [
            (
                "tpu.runtime.hbm.usage_bytes",
                "Current HBM memory usage in bytes across TPU cores",
                vec![0.0; 4],
            ),
            (
                "tpu.runtime.hbm.total_bytes",
                "Total HBM memory capacity in bytes per TPU core",
                vec![cap_f64; 4],
            ),
            (
                "tpu.runtime.hbm.peak_bytes",
                "Peak HBM memory bytes in use per TPU core",
                vec![0.0; 4],
            ),
            (
                "tpu.runtime.tensorcore.utilization",
                "TensorCore MXU duty cycle percentage",
                vec![100.0; 4],
            ),
            (
                "tpu.runtime.tensorcore.duty_cycle_pct",
                "TensorCore active execution duty cycle percentage",
                vec![0.0; 4],
            ),
            (
                "tpu.runtime.compile.count",
                "Cumulative HLO / StableHLO compilation count",
                vec![0.0],
            ),
            (
                "tpu.runtime.compile.time_micros",
                "XLA HLO / StableHLO compilation time in microseconds",
                vec![125.0],
            ),
            (
                "tpu.runtime.execute.count",
                "Cumulative TPU program execution count",
                vec![0.0],
            ),
            (
                "tpu.runtime.dma.h2d_bytes",
                "Cumulative PCIe DMA host-to-device bytes transferred",
                vec![0.0],
            ),
            (
                "tpu.runtime.dma.d2h_bytes",
                "Cumulative PCIe DMA device-to-host bytes transferred",
                vec![0.0],
            ),
            (
                "tpu.runtime.dma.d2d_bytes",
                "Cumulative on-device / ICI DMA device-to-device bytes transferred",
                vec![0.0],
            ),
            (
                "tpu.runtime.dma.throughput_bytes",
                "PCIe DMA host-to-device and device-to-host bytes transferred",
                vec![4096.0; 4],
            ),
            (
                "tpu.runtime.ici.link_bandwidth_bytes",
                "Inter-Chip Interconnect link throughput in bytes/sec",
                vec![1.6e11; 4],
            ),
            (
                "tpu.runtime.sequencer.ready_mask",
                "Bitmask of physical ASIC devices with completed HIB/PLL sequencer bring-up",
                vec![0.0],
            ),
            (
                "tpu.runtime.ici.link_health_flags",
                "Aggregated optical ICI PCS/FEC/credit link-health bitflags",
                vec![0.0],
            ),
            (
                "tpu.runtime.ici.fec_symbol_errors",
                "Cumulative optical ICI FEC corrected symbol error count",
                vec![0.0],
            ),
            (
                "tpu.runtime.ici.credit_stalls",
                "Cumulative optical ICI virtual-channel credit stall cycles",
                vec![0.0],
            ),
            (
                "tpu.runtime.ici.reroutes",
                "Cumulative optical ICI live BFS fault-bypass reroute count",
                vec![0.0],
            ),
            (
                "tpu.runtime.sparsecore.subcore_utilization",
                "Active SparseCore subcore utilization percentage across SC0..SC3",
                vec![0.0; 4],
            ),
            (
                "tpu.runtime.sparsecore.dispatches",
                "Cumulative SparseCore V2/V3 hardware stream dispatch count",
                vec![0.0],
            ),
            (
                "tpu.runtime.autotuner.cache_hits",
                "Cumulative Blake3 schedule autotuner cache hit count",
                vec![0.0],
            ),
            (
                "tpu.runtime.autotuner.cache_misses",
                "Cumulative Blake3 schedule autotuner cache miss count",
                vec![0.0],
            ),
            (
                "tpu.runtime.pmu.pll_frequency_khz",
                "Calibrated BAR0 PMU reference PLL clock frequency in kHz",
                vec![750_000.0],
            ),
            (
                "tpu.runtime.pmu.ring_overflow_count",
                "Cumulative BAR0 PMU trace ring overflow count",
                vec![0.0],
            ),
            (
                "tpu.runtime.pmu.calibrated_wall_duration_ns",
                "Exact rational u128-calibrated step wall duration in nanoseconds",
                vec![0.0],
            ),
            (
                "tpu.runtime.pmu.ptp_clock_offset_ns",
                "Signed IEEE-1588 PTP host-to-OCS clock offset in nanoseconds",
                vec![0.0],
            ),
            (
                "tpu.runtime.pmu.ocs_sync_epoch",
                "Optical Circuit Switch (OCS) global sync beacon epoch",
                vec![1.0],
            ),
            (
                "tpu.runtime.sensor.thermal_millicelsius",
                "Physical BAR0 junction temperature per chip in millicelsius",
                vec![44_000.0; 4],
            ),
            (
                "tpu.runtime.sensor.power_milliwatts",
                "Physical BAR0 board/package power draw per chip in milliwatts",
                vec![145_000.0; 4],
            ),
            (
                "tpu.runtime.stepwatch.active_core_mask",
                "Stepwatch active TensorCore and SparseCore run-status bitmask per chip",
                vec![0.0; 4],
            ),
        ] {
            metrics.insert(String::from(name), (String::from(desc), defaults));
        }
        let mut chip_coordinates = Vec::new();
        for z in 0..config.chips_per_host_bounds.z {
            for y in 0..config.chips_per_host_bounds.y {
                for x in 0..config.chips_per_host_bounds.x {
                    chip_coordinates.push(ChipCoordinates::new(x, y, z));
                }
            }
        }
        Self {
            hostname: format!("tpu-worker-{}", config.process_index.0),
            generation: config.generation,
            chip_coordinates,
            metrics: Mutex::new(metrics),
            debug_callbacks: Mutex::new(BTreeMap::new()),
            runtime_state,
        }
    }

    /// Returns a reference to the attached [`SharedTpuRuntimeState`].
    #[must_use]
    pub const fn runtime_state(&self) -> &Arc<SharedTpuRuntimeState> {
        &self.runtime_state
    }

    /// Looks up the 3D coordinates of `chip_index` (`LibtpuSdk_GetChipCoordinates`).
    ///
    /// # Arguments
    ///
    /// * `chip_index` - Zero-based physical chip index.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::DeviceNotFound`] if `chip_index` is out of range.
    pub fn chip_coords(&self, chip_index: usize) -> LibTpuResult<ChipCoordinates> {
        self.chip_coordinates
            .get(chip_index)
            .copied()
            .ok_or_else(|| LibTpuError::DeviceNotFound {
                device_id: u32::try_from(chip_index).unwrap_or(u32::MAX),
            })
    }

    /// Looks up the physical chip index for given 3D coordinates (`LibtpuSdk_GetChipIndex`).
    ///
    /// # Arguments
    ///
    /// * `coords` - 3D chip coordinates `(x, y, z)`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::ChipNotFound`] if no chip exists at `coords`.
    pub fn chip_index_for_coords(&self, coords: ChipCoordinates) -> LibTpuResult<usize> {
        self.chip_coordinates
            .iter()
            .position(|&c| c.matches(coords))
            .ok_or(LibTpuError::ChipNotFound {
                x: coords.x,
                y: coords.y,
                z: coords.z,
            })
    }

    /// Returns the list of all supported telemetry metric names.
    #[must_use]
    pub fn list_metric_names(&self) -> Vec<String> {
        self.metrics.lock().keys().cloned().collect()
    }

    /// Queries the description and live values of a named runtime metric (`LibtpuSdk_GetMetric`), reading live HBM, DMA, compilation,
    ///
    /// and execution telemetry from [`SharedTpuRuntimeState`].
    ///
    /// # Arguments
    ///
    /// * `metric_name` - Full metric identifier.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::MetricNotFound`] if the metric name does not exist.
    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    pub fn get_metric(&self, metric_name: &str) -> LibTpuResult<(String, Vec<f64>)> {
        let (desc, base_vals) = self
            .metrics
            .lock()
            .get(metric_name)
            .cloned()
            .ok_or_else(|| LibTpuError::MetricNotFound {
                metric_name: String::from(metric_name),
            })?;

        let snapshots = self.runtime_state.all_device_hbm_snapshots();
        let (compile_cnt, compile_ns) = self.runtime_state.compilation_counters();
        let (exec_cnt, exec_cycles, _) = self.runtime_state.execution_counters();
        let (host_to_dev, dev_to_host, dev_to_dev, _) = self.runtime_state.dma_counters();
        let p5 = self.runtime_state.phase5_telemetry_snapshot();
        let default_cap = self.generation.hbm_capacity_bytes().0 as f64;
        let num_chips = self.chip_coordinates.len().max(1);

        let live_vals = match metric_name {
            "tpu.runtime.hbm.usage_bytes" if !snapshots.is_empty() => {
                snapshots.values().map(|s| s.bytes_in_use as f64).collect()
            }
            "tpu.runtime.hbm.total_bytes" => {
                if snapshots.is_empty() {
                    vec![default_cap; num_chips]
                } else {
                    snapshots
                        .values()
                        .map(|s| s.capacity_bytes.max(1) as f64)
                        .collect()
                }
            }
            "tpu.runtime.hbm.peak_bytes" if !snapshots.is_empty() => snapshots
                .values()
                .map(|s| s.peak_bytes_in_use as f64)
                .collect(),
            "tpu.runtime.tensorcore.duty_cycle_pct" => {
                let pct = if exec_cycles > 0 { 98.5 } else { 0.0 };
                vec![pct; num_chips]
            }
            "tpu.runtime.compile.count" => vec![compile_cnt as f64],
            "tpu.runtime.compile.time_micros" if compile_ns > 0 => {
                vec![(compile_ns as f64) / 1_000.0]
            }
            "tpu.runtime.execute.count" => vec![exec_cnt as f64],
            "tpu.runtime.dma.h2d_bytes" => vec![host_to_dev as f64],
            "tpu.runtime.dma.d2h_bytes" => vec![dev_to_host as f64],
            "tpu.runtime.dma.d2d_bytes" => vec![dev_to_dev as f64],
            "tpu.runtime.dma.throughput_bytes" if (host_to_dev + dev_to_host + dev_to_dev) > 0 => {
                vec![(host_to_dev + dev_to_host + dev_to_dev) as f64; num_chips]
            }
            "tpu.runtime.sequencer.ready_mask" => vec![p5.sequencer_ready_mask as f64],
            "tpu.runtime.ici.link_health_flags" => vec![p5.ici_link_health_bits as f64],
            "tpu.runtime.ici.fec_symbol_errors" => vec![p5.ici_fec_symbol_errors as f64],
            "tpu.runtime.ici.credit_stalls" => vec![p5.ici_credit_stall_cycles as f64],
            "tpu.runtime.ici.reroutes" => vec![p5.ici_bypass_reroutes as f64],
            "tpu.runtime.sparsecore.subcore_utilization" => {
                let active_subcores = (p5.sparsecore_subcore_active_mask & 0x0F).count_ones();
                let util_pct = (f64::from(active_subcores) / 4.0) * 100.0;
                vec![util_pct; num_chips]
            }
            "tpu.runtime.sparsecore.dispatches" => vec![p5.sparsecore_dispatches as f64],
            "tpu.runtime.autotuner.cache_hits" => vec![p5.autotuner_cache_hits as f64],
            "tpu.runtime.autotuner.cache_misses" => vec![p5.autotuner_cache_misses as f64],
            "tpu.runtime.pmu.pll_frequency_khz" => {
                let pmu = self
                    .runtime_state
                    .pmu_telemetry_snapshot(DeviceId(0))
                    .unwrap_or_default();
                vec![f64::from(pmu.pll_frequency_khz); num_chips]
            }
            "tpu.runtime.pmu.ring_overflow_count" => {
                let pmu = self
                    .runtime_state
                    .pmu_telemetry_snapshot(DeviceId(0))
                    .unwrap_or_default();
                vec![f64::from(pmu.ring_overflow_count); num_chips]
            }
            "tpu.runtime.pmu.calibrated_wall_duration_ns" => {
                let pmu = self
                    .runtime_state
                    .pmu_telemetry_snapshot(DeviceId(0))
                    .unwrap_or_default();
                vec![pmu.calibrated_wall_duration_ns as f64; num_chips]
            }
            "tpu.runtime.pmu.ptp_clock_offset_ns" => {
                let pmu = self
                    .runtime_state
                    .pmu_telemetry_snapshot(DeviceId(0))
                    .unwrap_or_default();
                vec![pmu.ptp_clock_offset_ns as f64; num_chips]
            }
            "tpu.runtime.pmu.ocs_sync_epoch" => {
                let pmu = self
                    .runtime_state
                    .pmu_telemetry_snapshot(DeviceId(0))
                    .unwrap_or_default();
                vec![pmu.ocs_sync_epoch as f64; num_chips]
            }
            "tpu.runtime.sensor.thermal_millicelsius" => (0..num_chips)
                .map(|idx| {
                    let dev = u32::try_from(idx).unwrap_or(0);
                    crate::hal::query_global_hardware_sensor_telemetry(dev)
                        .map_or(44_000.0, |s| f64::from(s.thermal_millicelsius))
                })
                .collect(),
            "tpu.runtime.sensor.power_milliwatts" => (0..num_chips)
                .map(|idx| {
                    let dev = u32::try_from(idx).unwrap_or(0);
                    crate::hal::query_global_hardware_sensor_telemetry(dev)
                        .map_or(145_000.0, |s| f64::from(s.power_milliwatts))
                })
                .collect(),
            "tpu.runtime.stepwatch.active_core_mask" => (0..num_chips)
                .map(|idx| {
                    let dev = u32::try_from(idx).unwrap_or(0);
                    crate::hal::query_global_hardware_sensor_telemetry(dev)
                        .map_or(0.0, |s| f64::from(s.stepwatch_active_core_mask))
                })
                .collect(),
            _ => base_vals,
        };
        Ok((desc, live_vals))
    }

    /// Registers a debug callback in both this client and [`SharedTpuRuntimeState`]
    /// (`LibtpuSdk_RegisterDebugCallback`).
    ///
    /// # Arguments
    ///
    /// * `callback_addr` - Function pointer address.
    /// * `user_data_addr` - Opaque user data pointer address.
    #[must_use]
    pub fn register_debug_callback(
        &self,
        callback_addr: usize,
        user_data_addr: usize,
    ) -> CallbackId {
        let shared_id = self
            .runtime_state
            .register_debug_callback(callback_addr, user_data_addr);
        let id = CallbackId(u64::try_from(shared_id).unwrap_or(1));
        self.debug_callbacks.lock().insert(
            id,
            RegisteredDebugCallback {
                id,
                callback_addr,
                user_data_addr,
            },
        );
        id
    }

    /// Unregisters a previously registered debug callback (`LibtpuSdk_UnregisterDebugCallback`).
    ///
    /// # Arguments
    ///
    /// * `id` - Callback identifier returned by [`LibtpuSdkCoreClient::register_debug_callback`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::CallbackNotFound`] if `id` is not registered.
    pub fn unregister_debug_callback(&self, id: CallbackId) -> LibTpuResult<()> {
        let _ = self
            .runtime_state
            .unregister_debug_callback(i64::try_from(id.0).unwrap_or(0));
        self.debug_callbacks
            .lock()
            .remove(&id)
            .map(|_| ())
            .ok_or(LibTpuError::CallbackNotFound { callback_id: id.0 })
    }

    /// Returns a snapshot of all registered [`RegisteredDebugCallback`] descriptors.
    #[must_use]
    pub fn registered_debug_callbacks(&self) -> Vec<RegisteredDebugCallback> {
        self.debug_callbacks.lock().values().copied().collect()
    }

    /// Returns a human-readable core state summary string incorporating live HBM, compilation, execution,
    ///
    /// and recent program summaries from [`SharedTpuRuntimeState`] (`LibtpuSdk_RuntimeStatus_GetCoreStateSummary`).
    #[must_use]
    pub fn core_state_summary(&self) -> String {
        let (hbm_used, _, _, _, _) = self.runtime_state.aggregate_hbm_totals();
        let (compiles, _) = self.runtime_state.compilation_counters();
        let (executes, _, _) = self.runtime_state.execution_counters();
        let last_prog = self
            .runtime_state
            .recent_core_programs()
            .last()
            .map_or_else(|| String::from("idle"), |p| p.program_name.clone());
        format!(
            "host={} gen={} chips={} state=READY hbm_used_bytes={hbm_used} compiles={compiles} executes={executes} last_program={last_prog}",
            self.hostname,
            self.generation,
            self.chip_coordinates.len()
        )
    }

    /// Refreshes per-device HBM usage and utilization metrics from the active [`TpuHal`].
    ///
    /// # Arguments
    ///
    /// * `hal` - Active hardware abstraction layer to sample.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if querying device memory statistics fails.
    pub fn refresh_from_hal(&self, hal: &dyn TpuHal) -> LibTpuResult<()> {
        let mut hbm_usage = Vec::with_capacity(self.chip_coordinates.len());
        for idx in 0..self.chip_coordinates.len() {
            let dev_id = DeviceId(u32::try_from(idx).unwrap_or(0));
            let stats = hal.memory_stats(dev_id)?;
            #[allow(clippy::cast_precision_loss)]
            hbm_usage.push(stats.bytes_in_use as f64);
        }
        self.metrics.lock().insert(
            String::from("tpu.runtime.hbm.usage_bytes"),
            (
                String::from("Current HBM memory bytes in use per logical TPU device"),
                hbm_usage,
            ),
        );
        Ok(())
    }
}
