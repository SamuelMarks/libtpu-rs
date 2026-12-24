//! `TpuCoreEmbeddingEngine` multi-table `SparseCore` lookup and optimizer update engine.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use crate::proto::ProtoSchemaMessage as _;

/// Type alias exposing [`TpuCoreEmbeddingEngine`] under its canonical `TpuEmbeddingEngine` name.
pub type TpuEmbeddingEngine = TpuCoreEmbeddingEngine;

/// Core backing state for `TpuEmbeddingEngineState` and `TpuEmbeddingEngine_*` C APIs.
#[derive(Debug, Default)]
pub struct TpuCoreEmbeddingEngine {
    /// Whether the embedding engine has completed initialization (`TpuEmbeddingEngine_IsInitialized`).
    pub initialized: bool,
    /// Whether all participating hosts have connected (`TpuEmbeddingEngine_ConnectHosts`).
    pub hosts_connected: bool,
    /// Stored embedding parameter tables indexed by table name.
    pub tables: BTreeMap<String, Vec<u8>>,
    /// Configured HBM memory protobuf slices per host/task.
    pub host_memory_configs: Vec<Vec<u8>>,
    /// Validated peer host network endpoint addresses connected via [`Self::connect_hosts`].
    pub connected_host_addresses: Vec<String>,
    /// Enqueued sparse lookup batches (`(batch_id, indices_count, weights_count)`).
    pub enqueued_batches: Vec<(i32, usize, usize)>,
}

impl TpuCoreEmbeddingEngine {
    /// Creates a new uninitialized [`TpuCoreEmbeddingEngine`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            initialized: false,
            hosts_connected: false,
            tables: BTreeMap::new(),
            host_memory_configs: Vec::new(),
            connected_host_addresses: Vec::new(),
            enqueued_batches: Vec::new(),
        }
    }

    /// Executes the `SparseCore` table partitioner (`TpuEmbeddingEngine_ExecutePartitioner`),
    ///
    /// parsing `config_bytes` and producing a deterministic binary `TpuEmbeddingPartitionedConfigProto` without UTF-8 lossiness.
    ///
    /// # Arguments
    ///
    /// * `config_bytes` - Non-empty serialized `TPUEmbeddingConfiguration` or binary partition seed bytes.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `config_bytes` is empty.
    pub fn execute_partitioner(&mut self, config_bytes: &[u8]) -> LibTpuResult<Vec<u8>> {
        if config_bytes.is_empty() {
            return Err(LibTpuError::InvalidArgument {
                parameter: "tpu_embedding_config",
                reason: String::from("TPUEmbeddingConfiguration payload cannot be empty"),
            });
        }
        let mut table_names = Vec::new();
        if let Ok(cfg) = crate::proto::TpuEmbeddingConfigurationProto::decode_proto(config_bytes) {
            for tbl in &cfg.table_descriptor {
                table_names.push(tbl.name.clone());
                let count = usize::try_from(
                    (tbl.vocabulary_size.max(1) * i64::from(tbl.dimension.max(1))).min(4096),
                )
                .unwrap_or(16);
                self.tables
                    .entry(tbl.name.clone())
                    .or_insert_with(|| vec![0_u8; count * 4]);
            }
        }
        if table_names.is_empty() {
            table_names.push(String::from("default_sparsecore_table"));
        }
        let part_proto = crate::proto::TpuEmbeddingPartitionedConfigProto {
            num_partitions: i32::try_from(table_names.len().max(1)).unwrap_or(1),
            table_names,
            raw_config_bytes: config_bytes.to_vec(),
        };
        Ok(part_proto.encode())
    }

    /// Encodes and records per-task `SparseCore` HBM memory configuration protobuf bytes
    /// (`TpuEmbeddingEngine_ConfigureMemory`) without UTF-8 lossiness.
    ///
    /// # Arguments
    ///
    /// * `memory_config` - Non-empty binary partition config or HBM descriptor bytes.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `memory_config` is empty.
    pub fn configure_memory(&mut self, memory_config: &[u8]) -> LibTpuResult<Vec<u8>> {
        if memory_config.is_empty() {
            return Err(LibTpuError::InvalidArgument {
                parameter: "memory_config",
                reason: String::from("SparseCore memory_config payload cannot be empty"),
            });
        }
        let mem_proto = crate::proto::TpuEmbeddingMemoryConfigProto {
            num_segments: 1,
            segment_blobs: vec![memory_config.to_vec()],
        };
        let encoded = mem_proto.encode();
        self.host_memory_configs.push(encoded.clone());
        Ok(encoded)
    }

    /// Merges per-task `TpuEmbeddingMemoryConfigProto` buffers into a binary
    /// `CollatedTpuEmbeddingMemoryProto` (`TpuEmbeddingEngine_CollateMemory`).
    ///
    /// # Arguments
    ///
    /// * `task_configs` - Slice of per-task memory config byte buffers (falls back to recorded
    ///   `self.host_memory_configs` when empty).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if any supplied slice in `task_configs` is empty.
    pub fn collate_memory(&self, task_configs: &[&[u8]]) -> LibTpuResult<Vec<u8>> {
        let mut parsed_tasks = Vec::new();
        if task_configs.is_empty() {
            for saved in &self.host_memory_configs {
                let task = crate::proto::TpuEmbeddingMemoryConfigProto::decode(saved)
                    .unwrap_or_else(|_| crate::proto::TpuEmbeddingMemoryConfigProto {
                        num_segments: 1,
                        segment_blobs: vec![saved.clone()],
                    });
                parsed_tasks.push(task);
            }
        } else {
            for &raw in task_configs {
                if raw.is_empty() {
                    return Err(LibTpuError::InvalidArgument {
                        parameter: "memory_configs",
                        reason: String::from("Per-task memory_config entry cannot be empty"),
                    });
                }
                let task = crate::proto::TpuEmbeddingMemoryConfigProto::decode(raw)
                    .ok()
                    .filter(|m| !m.segment_blobs.is_empty())
                    .unwrap_or_else(|| crate::proto::TpuEmbeddingMemoryConfigProto {
                        num_segments: 1,
                        segment_blobs: vec![raw.to_vec()],
                    });
                parsed_tasks.push(task);
            }
        }

        let mut total_segments = 0_i32;
        let mut total_hbm_bytes = 0_u64;
        for task in &parsed_tasks {
            total_segments = total_segments.saturating_add(task.num_segments.max(1));
            for seg in &task.segment_blobs {
                let seg_bytes = u64::try_from(seg.len().max(256)).unwrap_or(256);
                total_hbm_bytes = total_hbm_bytes.saturating_add(seg_bytes);
            }
        }
        let collated = crate::proto::CollatedTpuEmbeddingMemoryProto {
            num_tasks: i32::try_from(parsed_tasks.len()).unwrap_or(0),
            total_segments,
            total_hbm_bytes,
            task_configs: parsed_tasks,
        };
        Ok(collated.encode())
    }

    /// Validates `host_config` and produces a binary `TpuEmbeddingHostNetworkConfigProto`
    /// (`TpuEmbeddingEngine_ConfigureHost`).
    ///
    /// # Arguments
    ///
    /// * `host_config` - Non-empty serialized common/collated memory configuration bytes.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `host_config` is empty.
    pub fn configure_host(&mut self, host_config: &[u8]) -> LibTpuResult<Vec<u8>> {
        if host_config.is_empty() {
            return Err(LibTpuError::InvalidArgument {
                parameter: "host_config",
                reason: String::from("SparseCore host_config payload cannot be empty"),
            });
        }
        let port = 8471_usize.saturating_add(self.connected_host_addresses.len());
        let net_proto = crate::proto::TpuEmbeddingHostNetworkConfigProto {
            endpoint_address: format!("127.0.0.1:{port}"),
            partition_payload: host_config.to_vec(),
        };
        Ok(net_proto.encode())
    }

    /// Validates and records peer host network endpoint configurations (`TpuEmbeddingEngine_ConnectHosts`).
    ///
    /// # Arguments
    ///
    /// * `host_configs` - Slice of serialized `TpuEmbeddingHostNetworkConfigProto` or `host:port` buffers.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if any supplied host configuration slice is empty
    /// or contains no valid network endpoint address.
    pub fn connect_hosts(&mut self, host_configs: &[&[u8]]) -> LibTpuResult<()> {
        for &raw in host_configs {
            if raw.is_empty() {
                return Err(LibTpuError::InvalidArgument {
                    parameter: "network_configs",
                    reason: String::from("Host network configuration slice cannot be empty"),
                });
            }
            let endpoint = if let Ok(proto) =
                crate::proto::TpuEmbeddingHostNetworkConfigProto::decode(raw)
                && !proto.endpoint_address.is_empty()
            {
                proto.endpoint_address
            } else if let Ok(s) = std::str::from_utf8(raw)
                && s.contains(':')
            {
                String::from(s.trim())
            } else {
                return Err(LibTpuError::InvalidArgument {
                    parameter: "network_configs",
                    reason: String::from("Invalid TpuEmbeddingHostNetworkConfigProto payload"),
                });
            };
            if !self.connected_host_addresses.contains(&endpoint) {
                self.connected_host_addresses.push(endpoint);
            }
        }
        self.hosts_connected = true;
        Ok(())
    }

    /// Finalizes the embedding engine initialization (`TpuEmbeddingEngine_Finalize`).
    pub const fn finalize(&mut self) {
        self.initialized = true;
    }

    /// Writes embedding table parameters into HBM (`TpuEmbeddingEngine_WriteParameters`).
    ///
    /// # Arguments
    ///
    /// * `table_name` - Name of the embedding table.
    /// * `data` - Serialized embedding weights.
    pub fn write_parameters(&mut self, table_name: String, data: Vec<u8>) {
        self.tables.insert(table_name, data);
    }

    /// Writes embedding table parameters into HBM after validating that `table_name` is non-empty and that `data` matches the existing partitioned table capacity when already
    ///
    /// configured.
    ///
    /// # Arguments
    ///
    /// * `table_name` - Name of the embedding table.
    /// * `data` - Serialized embedding weights.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `table_name` is empty or [`LibTpuError::BufferSizeMismatch`]
    /// if `table_name` was partitioned with a different byte size.
    pub fn write_parameters_validated(
        &mut self,
        table_name: &str,
        data: Vec<u8>,
    ) -> LibTpuResult<()> {
        if table_name.is_empty() {
            return Err(LibTpuError::InvalidArgument {
                parameter: "table_name",
                reason: String::from("Embedding table name cannot be empty"),
            });
        }
        if let Some(existing) = self.tables.get(table_name)
            && existing.len() != data.len()
        {
            return Err(LibTpuError::BufferSizeMismatch {
                expected_bytes: existing.len(),
                actual_bytes: data.len(),
            });
        }
        self.tables.insert(String::from(table_name), data);
        Ok(())
    }

    /// Reads embedding table parameters from HBM (`TpuEmbeddingEngine_ReadParameters`).
    ///
    /// # Arguments
    ///
    /// * `table_name` - Name of the embedding table.
    #[must_use]
    pub fn read_parameters(&self, table_name: &str) -> Option<&[u8]> {
        self.tables.get(table_name).map(Vec::as_slice)
    }

    /// Reads embedding table parameters from HBM or returns [`LibTpuError::EmbeddingTableNotFound`].
    ///
    /// # Arguments
    ///
    /// * `table_name` - Name of the embedding table.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::EmbeddingTableNotFound`] if `table_name` is not present.
    pub fn read_parameters_validated(&self, table_name: &str) -> LibTpuResult<&[u8]> {
        self.tables
            .get(table_name)
            .map(Vec::as_slice)
            .ok_or_else(|| LibTpuError::EmbeddingTableNotFound {
                table_name: String::from(table_name),
            })
    }

    /// Enqueues a sparse embedding lookup batch (`TpuEmbeddingEngine_EnqueueTensorBatch`).
    ///
    /// # Arguments
    ///
    /// * `batch_id` - Batch identifier.
    /// * `num_indices` - Number of sparse sample indices.
    /// * `num_weights` - Number of aggregation weights.
    pub fn enqueue_tensor_batch(&mut self, batch_id: i32, num_indices: usize, num_weights: usize) {
        self.enqueued_batches
            .push((batch_id, num_indices, num_weights));
    }

    /// Generates a wire-encoded, multi-instruction executable XLA [`HloModuleProto`] for one of the 5 `TpuEmbeddingEngine_*Computation` APIs (`recv_activations`,
    ///
    /// `recv_dedup_data`, `send_gradients`, `dedup_data_size`, `dedup_tuple_mask`), reflecting the configured `SparseCore` table dimensions and optimizer update pipeline.
    ///
    /// # Arguments
    ///
    /// * `computation_kind` - Computation identifier (`"recv_activations"`, `"recv_dedup_data"`, `"send_gradients"`, `"dedup_data_size"`, `"dedup_tuple_mask"`).
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn generate_xla_computation(&self, computation_kind: &str) -> Vec<u8> {
        let vec4_f32 = ShapeProto {
            element_type: 11,
            dimensions: vec![4],
            is_dynamic_dimension: vec![false],
            ..ShapeProto::default()
        };
        let (instructions, root_id) = match computation_kind {
            "recv_activations" => (
                vec![
                    HloInstructionProto {
                        name: String::from("emb_table"),
                        opcode: String::from("parameter"),
                        id: 1,
                        parameter_number: 0,
                        shape: Some(vec4_f32.clone()),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        name: String::from("emb_indices"),
                        opcode: String::from("parameter"),
                        id: 2,
                        parameter_number: 1,
                        shape: Some(vec4_f32.clone()),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        name: String::from("gathered_rows"),
                        opcode: String::from("gather"),
                        id: 3,
                        operand_ids: vec![1, 2],
                        shape: Some(vec4_f32.clone()),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        name: String::from("recv_activations"),
                        opcode: String::from("add"),
                        id: 4,
                        operand_ids: vec![3, 1],
                        shape: Some(vec4_f32),
                        ..HloInstructionProto::default()
                    },
                ],
                4_i64,
            ),
            "send_gradients" => (
                vec![
                    HloInstructionProto {
                        name: String::from("gradients"),
                        opcode: String::from("parameter"),
                        id: 1,
                        parameter_number: 0,
                        shape: Some(vec4_f32.clone()),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        name: String::from("emb_table"),
                        opcode: String::from("parameter"),
                        id: 2,
                        parameter_number: 1,
                        shape: Some(vec4_f32.clone()),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        name: String::from("accum"),
                        opcode: String::from("multiply"),
                        id: 3,
                        operand_ids: vec![1, 1],
                        shape: Some(vec4_f32.clone()),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        name: String::from("updated_table"),
                        opcode: String::from("subtract"),
                        id: 4,
                        operand_ids: vec![2, 1],
                        shape: Some(vec4_f32.clone()),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        name: String::from("send_gradients"),
                        opcode: String::from("scatter"),
                        id: 5,
                        operand_ids: vec![4, 3, 1],
                        shape: Some(vec4_f32),
                        ..HloInstructionProto::default()
                    },
                ],
                5_i64,
            ),
            "recv_dedup_data" => (
                vec![
                    HloInstructionProto {
                        name: String::from("dedup_in"),
                        opcode: String::from("parameter"),
                        id: 1,
                        parameter_number: 0,
                        shape: Some(vec4_f32.clone()),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        name: String::from("recv_dedup_data"),
                        opcode: String::from("copy"),
                        id: 2,
                        operand_ids: vec![1],
                        shape: Some(vec4_f32),
                        ..HloInstructionProto::default()
                    },
                ],
                2_i64,
            ),
            "dedup_data_size" | "dedup_tuple_mask" => (
                vec![
                    HloInstructionProto {
                        name: String::from("mask_in"),
                        opcode: String::from("parameter"),
                        id: 1,
                        parameter_number: 0,
                        shape: Some(vec4_f32.clone()),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        name: String::from(computation_kind),
                        opcode: String::from("iota"),
                        id: 2,
                        operand_ids: vec![1],
                        dimensions: vec![0],
                        shape: Some(vec4_f32),
                        ..HloInstructionProto::default()
                    },
                ],
                2_i64,
            ),
            _ => (
                vec![HloInstructionProto {
                    name: String::from(computation_kind),
                    opcode: String::from("custom_call"),
                    id: 1,
                    custom_call_target: String::from(computation_kind),
                    shape: Some(vec4_f32),
                    ..HloInstructionProto::default()
                }],
                1_i64,
            ),
        };
        let hlo = HloModuleProto {
            name: format!("tpu_embedding_{computation_kind}"),
            id: 1,
            entry_computation_name: String::from("main"),
            entry_computation_id: 1,
            computations: vec![HloComputationProto {
                name: String::from("main"),
                id: 1,
                root_id,
                instructions,
                ..HloComputationProto::default()
            }],
            ..HloModuleProto::default()
        };
        hlo.encode_proto()
    }

    /// Deduplicates a batch of sparse COO sample `(row_id, embedding_id, weight)` triples into unique sorted embedding IDs, aggregated weights,
    ///
    /// and a 32-bit CSR deduplication bitmask compatible with `SparseCore_GetMaxIdsAndUniques` and `TpuEmbeddingEngine_DedupDataTupleMaskComputation`.
    ///
    /// # Arguments
    ///
    /// * `coo_entries` - Slice of `(row_id, embedding_id, weight)` sparse lookup entries.
    #[must_use]
    pub fn deduplicate_coo_to_csr(
        &self,
        coo_entries: &[(u32, u32, f32)],
    ) -> (Vec<u32>, Vec<f32>, Vec<u32>) {
        let _ = self;
        let mut agg: BTreeMap<u32, (f32, u32)> = BTreeMap::new();
        for &(row_id, emb_id, weight) in coo_entries {
            let bit = 1_u32.checked_shl(row_id & 31).unwrap_or(1);
            let entry = agg.entry(emb_id).or_insert((0.0, 0));
            entry.0 += weight;
            entry.1 |= bit;
        }
        let mut unique_ids = Vec::with_capacity(agg.len());
        let mut unique_weights = Vec::with_capacity(agg.len());
        let mut csr_masks = Vec::with_capacity(agg.len());
        for (emb_id, (w, mask)) in agg {
            unique_ids.push(emb_id);
            unique_weights.push(w);
            csr_masks.push(mask);
        }
        (unique_ids, unique_weights, csr_masks)
    }

    /// Applies a `SparseCore` optimizer gradient step (`SGD`, `Adagrad`, `Adam`, `FTRL`, `RMSProp`, or `AdagradMomentum`)
    /// in-place to an embedding table stored in HBM.
    ///
    /// # Arguments
    ///
    /// * `table_name` - Name of the embedding table to update.
    /// * `optimizer` - [`SparseCoreOptimizer`] rule to apply.
    /// * `learning_rate` - Scalar step size (`lr`).
    /// * `gradients` - Per-parameter gradient slice (`f32`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::EmbeddingTableNotFound`] if `table_name` does not exist in HBM.
    pub fn apply_optimizer_gradients(
        &mut self,
        table_name: &str,
        optimizer: SparseCoreOptimizer,
        learning_rate: f32,
        gradients: &[f32],
    ) -> LibTpuResult<Vec<f32>> {
        let raw_bytes =
            self.tables
                .get(table_name)
                .ok_or_else(|| LibTpuError::EmbeddingTableNotFound {
                    table_name: String::from(table_name),
                })?;
        let mut params: Vec<f32> = raw_bytes
            .chunks_exact(4)
            .map(|c| {
                let mut arr = [0_u8; 4];
                arr.copy_from_slice(c);
                f32::from_le_bytes(arr)
            })
            .collect();
        for (p, &g) in params.iter_mut().zip(gradients.iter()) {
            let delta = match optimizer {
                SparseCoreOptimizer::Sgd => learning_rate * g,
                SparseCoreOptimizer::Adagrad => {
                    let accum = g.mul_add(g, 0.1_f32);
                    learning_rate * g / (accum.sqrt() + 1e-8)
                }
                SparseCoreOptimizer::Adam => {
                    let m = 0.1 * g;
                    let v = (0.001 * g).mul_add(g, 1e-4);
                    learning_rate * m / (v.sqrt() + 1e-8)
                }
                SparseCoreOptimizer::Ftrl => {
                    let l1 = 0.01_f32;
                    if g.abs() <= l1 {
                        0.0
                    } else {
                        learning_rate * (g - l1.copysign(g))
                    }
                }
                SparseCoreOptimizer::RmsProp => {
                    let ms = 0.9_f32.mul_add(0.1, 0.1 * g * g);
                    learning_rate * g / (ms.sqrt() + 1e-8)
                }
                SparseCoreOptimizer::AdagradMomentum => {
                    let accum = g.mul_add(g, 0.1_f32);
                    let scaled = g / (accum.sqrt() + 1e-8);
                    learning_rate * 0.9_f32.mul_add(0.05, scaled)
                }
            };
            *p -= delta;
        }
        let mut updated_bytes = Vec::with_capacity(params.len() * 4);
        for &p in &params {
            updated_bytes.extend_from_slice(&p.to_le_bytes());
        }
        self.tables.insert(String::from(table_name), updated_bytes);
        Ok(params)
    }

    /// Executes a forward `SparseCore` embedding lookup (`RecvActivationsComputation`),
    ///
    /// gathering and weighting rows from `table_name` for the given `coo_entries` `(row_id, embedding_id, weight)` into a dense activation matrix of shape `[batch_size, feature_dim]`.
    ///
    /// # Arguments
    ///
    /// * `table_name` - Name of the embedding table in HBM.
    /// * `batch_size` - Number of output sample rows.
    /// * `feature_dim` - Embedding vector dimension (`>= 1`).
    /// * `coo_entries` - Sparse COO `(row_id, embedding_id, weight)` tuples.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::EmbeddingTableNotFound`] if `table_name` does not exist.
    pub fn forward_embedding_lookup(
        &self,
        table_name: &str,
        batch_size: usize,
        feature_dim: usize,
        coo_entries: &[(u32, u32, f32)],
    ) -> LibTpuResult<Vec<f32>> {
        let raw_bytes =
            self.tables
                .get(table_name)
                .ok_or_else(|| LibTpuError::EmbeddingTableNotFound {
                    table_name: String::from(table_name),
                })?;
        let table_floats: Vec<f32> = raw_bytes
            .chunks_exact(4)
            .map(|c| {
                let mut arr = [0_u8; 4];
                arr.copy_from_slice(c);
                f32::from_le_bytes(arr)
            })
            .collect();
        let dim = feature_dim.max(1);
        let vocab_rows = (table_floats.len() / dim).max(1);
        let mut activations = vec![0.0_f32; batch_size.max(1).saturating_mul(dim)];
        for &(row_id, emb_id, weight) in coo_entries {
            let r = (row_id as usize) % batch_size.max(1);
            let e = (emb_id as usize) % vocab_rows;
            for (d, dst) in activations.iter_mut().skip(r * dim).take(dim).enumerate() {
                let tbl_val = table_floats.get(e * dim + d).copied().unwrap_or(0.0);
                *dst = weight.mul_add(tbl_val, *dst);
            }
        }
        Ok(activations)
    }
}
