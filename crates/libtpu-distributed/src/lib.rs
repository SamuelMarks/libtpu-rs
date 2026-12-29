//! Pure-Rust distributed multi-slice coordinator, HTTP/2 gRPC `CoordinationService`, DCN transport, and Torus/MegaScale collective engine (`libtpu-distributed`).

#![cfg_attr(all(test, coverage_nightly), feature(coverage_attribute))]
#![allow(unused_imports)]

/// Unified error types re-exported from `libtpu-types` and `libtpu-proto`.
pub mod error {
    pub use libtpu_proto::LibTpuErrorStatusProtoExt;
    pub use libtpu_types::error::*;
}
/// Compiled protobuf schemas re-exported from `libtpu-proto`.
pub mod proto {
    pub use libtpu_proto::*;
}
/// Foundational hardware domain types re-exported from `libtpu-types`.
pub mod types {
    pub use libtpu_types::types::*;
}

/// Wire-compatible HTTP/2 + Protobuf gRPC `tensorflow.CoordinationService` (`Phase 8.1`).
///
pub mod coordination;
/// Target-portable POSIX TCP and `WebAssembly` in-memory coordination wire-frame transport.
///
pub mod frame_transport;
#[cfg(not(target_family = "wasm"))]
pub use self::coordination::serve_http2_unary_stream;
pub use self::coordination::{
    CoordinationGrpcClient, CoordinationGrpcServer, CoordinationServiceState, GrpcProtoEnvelope,
    HTTP2_CLIENT_PREFACE, HpackCodec, Http2Frame, Http2FrameType, MultiHostTopologyHandshake,
    serve_http2_unary_bytes,
};
pub use self::frame_transport::*;

use crate::error::{LibTpuError, LibTpuResult};
use crate::proto::{
    EndpointAddressesProto, GlobalTopologyProto, HostNetworkAddressProto, LocalTopologyProto,
    MegaScaleRuntimeErrorProto, MegascaleTransportConfigProto, NetworkAddressMappingProto,
};
use crate::types::{CollectiveReductionOp, ElementType};
use parking_lot::Mutex;
use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;

/// Thread-safe distributed coordination service (`DistributedCoordinator`) modelling
/// `tensorflow.CoordinationService` and `xla.megascale.runtime`.
#[derive(Debug, Default)]
pub struct DistributedCoordinator {
    /// Key-value directory used for exchanging `LocalTopologyProto` and barrier state.
    pub(crate) kv_store: Mutex<BTreeMap<String, Vec<u8>>>,
    /// Condition variable notified whenever a key-value entry is inserted or updated.
    pub(crate) kv_condvar: parking_lot::Condvar,
    /// Barrier arrival sets keyed by `(barrier_id, slice_id)` -> set of participating `task_id`s.
    pub(crate) barriers: Mutex<BTreeMap<(u64, i32), BTreeSet<i32>>>,
    /// Last recorded heartbeat timestamp (ms) per `(slice_id, task_id)`.
    pub(crate) heartbeats_ms: Mutex<BTreeMap<(i32, i32), u64>>,
    /// Count of completed cross-slice barriers.
    pub(crate) completed_barriers: std::sync::atomic::AtomicU64,
}

impl DistributedCoordinator {
    /// Creates a new empty [`DistributedCoordinator`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts or updates a key-value entry in the coordination directory and wakes any threads
    /// blocked in [`Self::wait_get_key_value`].
    ///
    /// # Arguments
    ///
    /// * `key` - Directory key string.
    /// * `value` - Raw value payload bytes.
    pub fn put_key_value(&self, key: &str, value: Vec<u8>) {
        self.kv_store.lock().insert(String::from(key), value);
        self.kv_condvar.notify_all();
    }

    /// Blocks up to `timeout_ms` milliseconds waiting for `key` to be inserted into the
    /// coordination directory (`WaitGetKeyValue`), returning the value as soon as it is present.
    ///
    /// # Arguments
    ///
    /// * `key` - Directory key string to await.
    /// * `timeout_ms` - Maximum wait timeout in milliseconds (`0` performs an immediate check).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::MegascaleBarrierTimeout`] if `key` does not appear within `timeout_ms`.
    pub fn wait_get_key_value(&self, key: &str, timeout_ms: u64) -> LibTpuResult<Vec<u8>> {
        let mut guard = self.kv_store.lock();
        if let Some(val) = guard.get(key) {
            return Ok(val.clone());
        }
        if timeout_ms > 0 {
            let _ = self
                .kv_condvar
                .wait_for(&mut guard, std::time::Duration::from_millis(timeout_ms));
            if let Some(val) = guard.get(key) {
                return Ok(val.clone());
            }
        }
        Err(LibTpuError::MegascaleBarrierTimeout {
            slice_id: 0,
            barrier_id: timeout_ms,
        })
    }

    /// Retrieves a value by `key` from the coordination directory.
    ///
    /// # Arguments
    ///
    /// * `key` - Directory key string to look up.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::CollectiveError`] if `key` is not present.
    pub fn get_key_value(&self, key: &str) -> LibTpuResult<Vec<u8>> {
        self.kv_store
            .lock()
            .get(key)
            .cloned()
            .ok_or_else(|| LibTpuError::CollectiveError {
                communicator_id: 0,
                op_name: "GetKeyValue",
                reason: format!("Key '{key}' not found in coordinator"),
            })
    }

    /// Deletes a key from the coordination directory, returning `true` if an entry was removed.
    ///
    /// # Arguments
    ///
    /// * `key` - Directory key string to remove.
    #[must_use]
    pub fn delete_key_value(&self, key: &str) -> bool {
        self.kv_store.lock().remove(key).is_some()
    }

    /// Non-blocking key lookup (`TryGetKeyValue`), returning `Some(value)` if present or `None` if absent.
    ///
    /// # Arguments
    ///
    /// * `key` - Directory key string to query.
    #[must_use]
    pub fn try_get_key_value(&self, key: &str) -> Option<Vec<u8>> {
        self.kv_store.lock().get(key).cloned()
    }

    /// Returns all `(key, value)` pairs in the coordination directory whose key begins with `prefix` (`GetKeyValueDir`).
    ///
    /// # Arguments
    ///
    /// * `prefix` - Directory prefix string (e.g., `"topo/"`).
    #[must_use]
    pub fn get_key_value_dir(&self, prefix: &str) -> Vec<(String, Vec<u8>)> {
        self.kv_store
            .lock()
            .iter()
            .filter(|(k, _)| k.starts_with(prefix))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect()
    }

    /// Cancels an active `(barrier_id, slice_id)` barrier (`CancelBarrier`), returning `true` if a pending barrier was cleared.
    ///
    /// # Arguments
    ///
    /// * `slice_id` - Zero-based Megascale slice index.
    /// * `barrier_id` - Monotonic barrier identifier to cancel.
    #[must_use]
    pub fn cancel_barrier(&self, slice_id: i32, barrier_id: u64) -> bool {
        self.barriers
            .lock()
            .remove(&(barrier_id, slice_id))
            .is_some()
    }

    /// Records a runtime error reported by `(slice_id, task_id)` (`ReportErrorToService`) under `"errors/<slice_id>/<task_id>"`.
    ///
    /// # Arguments
    ///
    /// * `slice_id` - Reporting slice index.
    /// * `task_id` - Reporting worker task index.
    /// * `error_message` - Diagnostic fault message.
    #[must_use]
    pub fn report_error_to_service(
        &self,
        slice_id: i32,
        task_id: i32,
        error_message: &str,
    ) -> MegaScaleRuntimeErrorProto {
        let err = MegaScaleRuntimeErrorProto {
            error_type: 2, //TASK_REPORTED_ERROR
            error_message: String::from(error_message),
            estimated_start_time_ms: 0,
            runtime_state: None,
            triggering_launch_id: slice_id,
            hostname: format!("tpu-slice{slice_id}-worker{task_id}"),
            job_name: String::from("megascale_worker"),
            task_id,
            event_id: u64::try_from(task_id.max(0)).unwrap_or(0),
            unrecoverable_error_type: 1,
            runtime_error_id: 1,
            hang_error_type: 0,
            ..MegaScaleRuntimeErrorProto::default()
        };
        self.put_key_value(
            &format!("errors/{slice_id}/{task_id}"),
            error_message.as_bytes().to_vec(),
        );
        err
    }

    /// Registers arrival of `task_id` at `(barrier_id, slice_id)` and checks whether
    /// `expected_participants` have all arrived.
    ///
    /// # Arguments
    ///
    /// * `slice_id` - Zero-based Megascale slice index.
    /// * `barrier_id` - Monotonic barrier identifier.
    /// * `task_id` - Arriving worker task ordinal.
    /// * `expected_participants` - Total tasks required to release the barrier.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::MegascaleBarrierTimeout`] if fewer than `expected_participants` have arrived.
    pub fn wait_at_barrier(
        &self,
        slice_id: i32,
        barrier_id: u64,
        task_id: i32,
        expected_participants: usize,
    ) -> LibTpuResult<u64> {
        let mut guard = self.barriers.lock();
        let participants = guard.entry((barrier_id, slice_id)).or_default();
        participants.insert(task_id);
        if participants.len() < expected_participants {
            return Err(LibTpuError::MegascaleBarrierTimeout {
                slice_id,
                barrier_id,
            });
        }
        drop(guard);
        let total = self
            .completed_barriers
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            + 1;
        Ok(total)
    }

    /// Records a heartbeat timestamp in milliseconds for `(slice_id, task_id)`.
    ///
    /// # Arguments
    ///
    /// * `slice_id` - Slice identifier.
    /// * `task_id` - Worker task identifier.
    /// * `timestamp_ms` - Monotonic timestamp in milliseconds.
    pub fn record_heartbeat(&self, slice_id: i32, task_id: i32, timestamp_ms: u64) {
        self.heartbeats_ms
            .lock()
            .insert((slice_id, task_id), timestamp_ms);
    }

    /// Checks all registered task heartbeats against `now_ms` and `timeout_ms`, returning
    /// [`MegaScaleRuntimeErrorProto`] descriptors for any unresponsive tasks.
    ///
    /// # Arguments
    ///
    /// * `now_ms` - Current monotonic timestamp in milliseconds.
    /// * `timeout_ms` - Maximum allowed elapsed milliseconds since last heartbeat.
    #[must_use]
    pub fn check_stale_tasks(
        &self,
        now_ms: u64,
        timeout_ms: u64,
    ) -> Vec<MegaScaleRuntimeErrorProto> {
        let guard = self.heartbeats_ms.lock();
        let mut errors = Vec::new();
        for (&(slice_id, task_id), &last_ms) in guard.iter() {
            if now_ms.saturating_sub(last_ms) > timeout_ms {
                errors.push(MegaScaleRuntimeErrorProto {
                    error_type: 1, // HANG_DETECTED
                    error_message: format!(
                        "Task {task_id} on slice {slice_id} exceeded heartbeat timeout ({timeout_ms} ms)"
                    ),
                    estimated_start_time_ms: last_ms,
                    runtime_state: None,
                    triggering_launch_id: slice_id,
                    hostname: format!("tpu-slice{slice_id}-worker{task_id}"),
                    job_name: String::from("megascale_worker"),
                    task_id,
                    event_id: u64::try_from(task_id.max(0)).unwrap_or(0),
                    unrecoverable_error_type: 0,
                    runtime_error_id: now_ms,
                    hang_error_type: 1, // Timeout
                    ..MegaScaleRuntimeErrorProto::default()
                });
            }
        }
        drop(guard);
        errors
    }

    /// Dispatches an incoming [`CoordinationWireFrame`] against this [`DistributedCoordinator`]
    /// and returns a response [`CoordinationWireFrame`].
    ///
    /// Supported opcodes:
    /// - `1` (`RegisterTask`): Registers heartbeat for `(0, 0)` and echoes `"REGISTERED"`.
    /// - `2` (`Heartbeat`): Records a fresh heartbeat for `(0, 0)` and echoes `"HEARTBEAT_OK"`.
    /// - `3` (`InsertKeyValue`): Splits `"key=value"` payload and inserts into `kv_store`.
    /// - `4` (`GetKeyValue`): Looks up `payload` as UTF-8 key and returns its value bytes.
    /// - `5` (`DeleteKeyValue`): Deletes `payload` key and returns `[1]` or `[0]`.
    /// - `6` (`WaitAtBarrier`): Waits at single-participant barrier `(0, request_id)` and returns 8-byte counter.
    /// - `7` (`ShutdownTask`): Removes task `(0, 0)` from `heartbeats_ms` and returns `"SHUTDOWN_OK"`.
    ///
    /// # Arguments
    ///
    /// * `req` - Incoming [`CoordinationWireFrame`] RPC request.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `GetKeyValue` or `WaitAtBarrier` fails.
    #[allow(clippy::too_many_lines)]
    pub fn handle_wire_frame(
        &self,
        req: &CoordinationWireFrame,
    ) -> LibTpuResult<CoordinationWireFrame> {
        let resp_payload = match req.opcode {
            1 => {
                self.record_heartbeat(0, 0, req.request_id);
                b"REGISTERED".to_vec()
            }
            2 => {
                self.record_heartbeat(0, 0, req.request_id);
                b"HEARTBEAT_OK".to_vec()
            }
            3 => {
                let text = String::from_utf8_lossy(&req.payload);
                let default_pair = (text.as_ref(), "");
                let (k, v) = text.split_once('=').unwrap_or(default_pair);
                self.put_key_value(k, v.as_bytes().to_vec());
                b"INSERTED".to_vec()
            }
            4 => {
                let key = String::from_utf8_lossy(&req.payload);
                self.get_key_value(&key)?
            }
            5 => {
                let key = String::from_utf8_lossy(&req.payload);
                vec![u8::from(self.delete_key_value(&key))]
            }
            6 => {
                let (slice_id, barrier_id, task_id, expected) = if let [
                    s0,
                    s1,
                    s2,
                    s3,
                    b0,
                    b1,
                    b2,
                    b3,
                    b4,
                    b5,
                    b6,
                    b7,
                    t0,
                    t1,
                    t2,
                    t3,
                    e0,
                    e1,
                    e2,
                    e3,
                    ..,
                ] = req.payload.as_slice()
                {
                    let s_id = i32::from_le_bytes([*s0, *s1, *s2, *s3]);
                    let b_id = u64::from_le_bytes([*b0, *b1, *b2, *b3, *b4, *b5, *b6, *b7]);
                    let t_id = i32::from_le_bytes([*t0, *t1, *t2, *t3]);
                    let exp = u32::from_le_bytes([*e0, *e1, *e2, *e3]);
                    (s_id, b_id, t_id, (exp as usize).max(1))
                } else {
                    (0, req.request_id, 0, 1)
                };
                let count = self.wait_at_barrier(slice_id, barrier_id, task_id, expected)?;
                count.to_le_bytes().to_vec()
            }
            8 => {
                let key = String::from_utf8_lossy(&req.payload);
                self.try_get_key_value(&key).unwrap_or_default()
            }
            9 => {
                let prefix = String::from_utf8_lossy(&req.payload);
                let entries = self.get_key_value_dir(&prefix);
                let joined: Vec<String> = entries
                    .into_iter()
                    .map(|(k, v)| format!("{k}={}", String::from_utf8_lossy(&v)))
                    .collect();
                joined.join("\n").into_bytes()
            }
            10 => vec![u8::from(self.cancel_barrier(0, req.request_id))],
            11 => {
                let msg = String::from_utf8_lossy(&req.payload);
                let _ = self.report_error_to_service(0, 0, &msg);
                b"ERROR_RECORDED".to_vec()
            }
            12 => {
                let local = LocalTopologyProto::decode(&req.payload)?;
                let key = format!(
                    "topo/part{}_proc{}",
                    local.partition_index, local.process_id
                );
                self.put_key_value(&key, req.payload.clone());
                let locals: Vec<LocalTopologyProto> = self
                    .get_key_value_dir("topo/")
                    .into_iter()
                    .filter_map(|(_, bytes)| LocalTopologyProto::decode(&bytes).ok())
                    .collect();
                MultiSliceTopologyAssembler::assemble_global_topology(&locals).encode()
            }
            _ => {
                let _ = self.heartbeats_ms.lock().remove(&(0, 0));
                b"SHUTDOWN_OK".to_vec()
            }
        };
        Ok(CoordinationWireFrame {
            request_id: req.request_id,
            opcode: req.opcode,
            payload: resp_payload,
        })
    }

    /// Dispatches a protobuf-encoded `tensorflow.CoordinationService` RPC request payload across all 19 official `CoordinationService` methods (`1..=19`) and returns the
    ///
    /// serialized protobuf response bytes.
    ///
    /// # Arguments
    ///
    /// * `method_id` - Numeric `CoordinationService` method ID (`1` = `RegisterTask`, `2` = `Heartbeat`, `3` = `InsertKeyValue`, `4` = `GetKeyValue`, `5` = `TryGetKeyValue`, `6` = `IncrementKeyValue`, `7` = `GetKeyValueDir`, `8` = `DeleteKeyValue`, `9` = `Barrier`, `10` = `CancelBarrier`, `11` = `GetAliveTasks`, `12` = `ShutdownTask`, `13` = `WaitForAllTasks`, `14` = `ResetTask`, `15` = `ReportErrorToTask`, `16` = `ReportErrorToService`, `17` = `GetTaskState`, `18` = `WatchJobState`, `19` = `PollForError`).
    /// * `request_bytes` - Wire-encoded protobuf request message.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if decoding the protobuf request or executing the coordination operation fails.
    #[allow(clippy::too_many_lines)]
    pub fn handle_protobuf_rpc(
        &self,
        method_id: u8,
        request_bytes: &[u8],
    ) -> LibTpuResult<Vec<u8>> {
        use crate::proto::{
            BarrierRequestProto, BarrierResponseProto, CancelBarrierRequestProto,
            CancelBarrierResponseProto, CoordinatedTaskStateInfoProto, DeleteKeyValueRequestProto,
            DeleteKeyValueResponseProto, GetAliveTasksRequestProto, GetAliveTasksResponseProto,
            GetKeyValueDirRequestProto, GetKeyValueDirResponseProto, GetKeyValueRequestProto,
            GetKeyValueResponseProto, GetTaskStateRequestProto, GetTaskStateResponseProto,
            HeartbeatRequestProto, HeartbeatResponseProto, IncrementKeyValueRequestProto,
            IncrementKeyValueResponseProto, InsertKeyValueRequestProto,
            InsertKeyValueResponseProto, KeyValueEntryProto, PollForErrorRequestProto,
            PollForErrorResponseProto, ProtoSchemaMessage as _, RegisterTaskRequestProto,
            RegisterTaskResponseProto, ReportErrorToServiceRequestProto,
            ReportErrorToServiceResponseProto, ReportErrorToTaskRequestProto,
            ReportErrorToTaskResponseProto, ResetTaskRequestProto, ResetTaskResponseProto,
            ShutdownTaskRequestProto, ShutdownTaskResponseProto, TryGetKeyValueRequestProto,
            TryGetKeyValueResponseProto, WaitForAllTasksRequestProto, WaitForAllTasksResponseProto,
            WatchJobStateRequestProto, WatchJobStateResponseProto,
        };
        match method_id {
            1 => {
                let req = RegisterTaskRequestProto::decode_proto(request_bytes)?;
                let task_id = req.source_task.as_ref().map_or(0, |t| t.task_id);
                self.record_heartbeat(0, task_id, req.incarnation.max(1));
                Ok(RegisterTaskResponseProto {
                    leader_incarnation: 1,
                }
                .encode_proto())
            }
            2 => {
                let req = HeartbeatRequestProto::decode_proto(request_bytes)?;
                let task_id = req.source_task.as_ref().map_or(0, |t| t.task_id);
                self.record_heartbeat(0, task_id, req.incarnation.max(1));
                Ok(HeartbeatResponseProto {
                    leader_incarnation: 1,
                }
                .encode_proto())
            }
            3 => {
                let req = InsertKeyValueRequestProto::decode_proto(request_bytes)?;
                if let Some(kv) = req.kv {
                    if !req.allow_overwrite && self.try_get_key_value(&kv.key).is_some() {
                        return Err(LibTpuError::CollectiveError {
                            communicator_id: 0,
                            op_name: "InsertKeyValue",
                            reason: format!("Key '{}' already exists", kv.key),
                        });
                    }
                    self.put_key_value(&kv.key, kv.value);
                }
                Ok(InsertKeyValueResponseProto {}.encode_proto())
            }
            4 => {
                let req = GetKeyValueRequestProto::decode_proto(request_bytes)?;
                let val = self.get_key_value(&req.key)?;
                Ok(GetKeyValueResponseProto {
                    kv: Some(KeyValueEntryProto {
                        key: req.key,
                        value: val,
                    }),
                }
                .encode_proto())
            }
            5 => {
                let req = TryGetKeyValueRequestProto::decode_proto(request_bytes)?;
                let kv = self
                    .try_get_key_value(&req.key)
                    .map(|value| KeyValueEntryProto {
                        key: req.key,
                        value,
                    });
                Ok(TryGetKeyValueResponseProto { kv }.encode_proto())
            }
            6 => {
                let req = IncrementKeyValueRequestProto::decode_proto(request_bytes)?;
                let cur = self
                    .try_get_key_value(&req.key)
                    .and_then(|b| String::from_utf8(b).ok())
                    .and_then(|s| s.parse::<i64>().ok())
                    .unwrap_or(0);
                let next = cur.saturating_add(req.increment);
                let val_bytes = next.to_string().into_bytes();
                self.put_key_value(&req.key, val_bytes.clone());
                Ok(IncrementKeyValueResponseProto {
                    kv: Some(KeyValueEntryProto {
                        key: req.key,
                        value: val_bytes,
                    }),
                }
                .encode_proto())
            }
            7 => {
                let req = GetKeyValueDirRequestProto::decode_proto(request_bytes)?;
                let mut kv = Vec::new();
                for (key, value) in self.get_key_value_dir(&req.directory_key) {
                    kv.push(KeyValueEntryProto { key, value });
                }
                Ok(GetKeyValueDirResponseProto {
                    directory_key: req.directory_key,
                    kv,
                }
                .encode_proto())
            }
            8 => {
                let req = DeleteKeyValueRequestProto::decode_proto(request_bytes)?;
                if req.is_directory {
                    for (k, _) in self.get_key_value_dir(&req.key) {
                        let _ = self.delete_key_value(&k);
                    }
                } else {
                    let _ = self.delete_key_value(&req.key);
                }
                Ok(DeleteKeyValueResponseProto {}.encode_proto())
            }
            9 => {
                let req = BarrierRequestProto::decode_proto(request_bytes)?;
                let task_id = req.source_task.unwrap_or_default().task_id;
                let expected = req.tasks.len().max(1);
                let b_id = u64::try_from(req.counter.max(1)).unwrap_or(1);
                let count = self.wait_at_barrier(0, b_id, task_id, expected)?;
                Ok(BarrierResponseProto {
                    counter: i64::try_from(count).unwrap_or(1),
                }
                .encode_proto())
            }
            10 => {
                let req = CancelBarrierRequestProto::decode_proto(request_bytes)?;
                let b_id = u64::try_from(req.counter.max(1)).unwrap_or(1);
                let _ = self.cancel_barrier(0, b_id);
                Ok(CancelBarrierResponseProto {}.encode_proto())
            }
            11 => {
                let req = GetAliveTasksRequestProto::decode_proto(request_bytes)?;
                let incarnations = vec![1_u64; req.tasks.len()];
                Ok(GetAliveTasksResponseProto {
                    alive_tasks: req.tasks,
                    incarnations,
                }
                .encode_proto())
            }
            13 => {
                let req = WaitForAllTasksRequestProto::decode_proto(request_bytes)?;
                let task_id = req.source_task.unwrap_or_default().task_id;
                self.record_heartbeat(0, task_id, 1);
                Ok(WaitForAllTasksResponseProto {
                    leader_incarnation: 1,
                    device_info: req.device_info,
                }
                .encode_proto())
            }
            14 => {
                let req = ResetTaskRequestProto::decode_proto(request_bytes)?;
                let task_id = req.source_task.unwrap_or_default().task_id;
                let _ = self.heartbeats_ms.lock().remove(&(0, task_id));
                Ok(ResetTaskResponseProto {}.encode_proto())
            }
            15 => {
                let req = ReportErrorToTaskRequestProto::decode_proto(request_bytes)?;
                let task_id = req
                    .error_payload
                    .unwrap_or_default()
                    .source_task
                    .unwrap_or_default()
                    .task_id;
                let _ = self.report_error_to_service(0, task_id, &req.error_message);
                Ok(ReportErrorToTaskResponseProto {}.encode_proto())
            }
            16 => {
                let req = ReportErrorToServiceRequestProto::decode_proto(request_bytes)?;
                let task_id = req.error_origin.unwrap_or_default().task_id;
                let _ = self.report_error_to_service(0, task_id, &req.error_message);
                Ok(ReportErrorToServiceResponseProto {}.encode_proto())
            }
            17 => {
                let req = GetTaskStateRequestProto::decode_proto(request_bytes)?;
                let hb = self.heartbeats_ms.lock();
                let mut task_state = Vec::with_capacity(req.source_task.len());
                for t in req.source_task {
                    let alive = hb.contains_key(&(0, t.task_id));
                    task_state.push(CoordinatedTaskStateInfoProto {
                        task: Some(t),
                        state: if alive { 2 } else { 1 },
                        error_code: 0,
                        error_message: String::new(),
                        error_payload: None,
                        incarnation: 1,
                    });
                }
                drop(hb);
                Ok(GetTaskStateResponseProto { task_state }.encode_proto())
            }
            18 => {
                let req = WatchJobStateRequestProto::decode_proto(request_bytes)?;
                let hb = self.heartbeats_ms.lock();
                let mut task_state = Vec::with_capacity(hb.len());
                for &(_, tid) in hb.keys() {
                    task_state.push(CoordinatedTaskStateInfoProto {
                        task: Some(proto::CoordinatedTaskProto {
                            job_name: req.job_name.clone(),
                            task_id: tid,
                            recoverable: true,
                        }),
                        state: 2,
                        error_code: 0,
                        error_message: String::new(),
                        error_payload: None,
                        incarnation: 1,
                    });
                }
                drop(hb);
                Ok(WatchJobStateResponseProto {
                    task_state,
                    version_number: req.version_number.saturating_add(1).max(1),
                }
                .encode_proto())
            }
            19 => {
                let _req = PollForErrorRequestProto::decode_proto(request_bytes)?;
                Ok(PollForErrorResponseProto {}.encode_proto())
            }
            _ => {
                let req = ShutdownTaskRequestProto::decode_proto(request_bytes)?;
                let task_id = req.source_task.unwrap_or_default().task_id;
                let _ = self.heartbeats_ms.lock().remove(&(0, task_id));
                Ok(ShutdownTaskResponseProto {}.encode_proto())
            }
        }
    }

    /// Encodes a protobuf payload into standard 5-byte gRPC Length-Prefixed-Message framing
    /// (`[1B compressed_flag][4B big-endian length][payload]`).
    ///
    /// # Arguments
    ///
    /// * `payload` - Serialized protobuf message bytes.
    /// * `compressed` - Whether to Brotli-compress `payload` (`compressed_flag = 1`).
    #[must_use]
    pub fn encode_grpc_frame(payload: &[u8], compressed: bool) -> Vec<u8> {
        let body = if compressed {
            MegascaleTransport::compress_brotli_payload(payload)
        } else {
            payload.to_vec()
        };
        let len_u32 = u32::try_from(body.len()).unwrap_or(u32::MAX);
        let mut frame = Vec::with_capacity(5 + body.len());
        frame.push(u8::from(compressed));
        frame.extend_from_slice(&len_u32.to_be_bytes());
        frame.extend_from_slice(&body);
        frame
    }

    /// Decodes a 5-byte gRPC Length-Prefixed-Message frame (`[1B compressed_flag][4B big-endian length][payload]`).
    ///
    /// # Arguments
    ///
    /// * `frame` - Raw gRPC Length-Prefixed-Message bytes.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::DeserializationFailed`] if the 5-byte header or payload is truncated.
    pub fn decode_grpc_frame(frame: &[u8]) -> LibTpuResult<Vec<u8>> {
        let Some((&flag, rest)) = frame.split_first() else {
            return Err(LibTpuError::DeserializationFailed {
                reason: String::from("empty gRPC frame"),
            });
        };
        let Some((len_bytes, body_rest)) = rest.split_first_chunk::<4>() else {
            return Err(LibTpuError::DeserializationFailed {
                reason: String::from("truncated 5-byte gRPC frame header"),
            });
        };
        let msg_len = u32::from_be_bytes(*len_bytes) as usize;
        let Some(body) = body_rest.get(..msg_len) else {
            return Err(LibTpuError::DeserializationFailed {
                reason: format!(
                    "truncated gRPC frame payload: expected {msg_len} bytes, got {}",
                    body_rest.len()
                ),
            });
        };
        if flag != 0 {
            MegascaleTransport::decompress_payload(body)
        } else {
            Ok(body.to_vec())
        }
    }

    /// Routes an HTTP/2 gRPC path (e.g., `"/tensorflow.CoordinationService/RegisterTask"`) and 5-byte gRPC Length-Prefixed-Message request frame to
    ///
    /// [`Self::handle_protobuf_rpc`], returning a 5-byte gRPC Length-Prefixed-Message response frame.
    ///
    /// # Arguments
    ///
    /// * `grpc_path` - Full HTTP/2 gRPC method path or short method name.
    /// * `grpc_request_frame` - 5-byte gRPC-framed request message.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the gRPC frame is malformed or the method execution fails.
    pub fn invoke_grpc_path(
        &self,
        grpc_path: &str,
        grpc_request_frame: &[u8],
    ) -> LibTpuResult<Vec<u8>> {
        let compressed = grpc_request_frame.first().copied().unwrap_or(0) != 0;
        let req_bytes = Self::decode_grpc_frame(grpc_request_frame)?;
        let method_name = grpc_path.rsplit('/').next().unwrap_or(grpc_path);
        let method_id = match method_name {
            "RegisterTask" => 1,
            "Heartbeat" => 2,
            "InsertKeyValue" => 3,
            "GetKeyValue" => 4,
            "TryGetKeyValue" => 5,
            "IncrementKeyValue" => 6,
            "GetKeyValueDir" => 7,
            "DeleteKeyValue" => 8,
            "Barrier" => 9,
            "CancelBarrier" => 10,
            "GetAliveTasks" => 11,
            "ShutdownTask" => 12,
            "WaitForAllTasks" => 13,
            "ResetTask" => 14,
            "ReportErrorToTask" => 15,
            "ReportErrorToService" => 16,
            "GetTaskState" => 17,
            "WatchJobState" => 18,
            "PollForError" => 19,
            _ => {
                return Err(LibTpuError::InvalidArgument {
                    parameter: "grpc_path",
                    reason: format!("Unknown CoordinationService method: {grpc_path}"),
                });
            }
        };
        let resp_bytes = self.handle_protobuf_rpc(method_id, &req_bytes)?;
        Ok(Self::encode_grpc_frame(&resp_bytes, compressed))
    }

    /// Executes a complete request-response RPC cycle over a real OS `127.0.0.1:0` `TcpListener`
    /// and `TcpStream` socket pair, dispatching `req` through [`Self::handle_wire_frame`].
    ///
    /// # Arguments
    ///
    /// * `req` - Outgoing [`CoordinationWireFrame`] RPC request.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if TCP socket I/O or RPC handling fails.
    pub fn serve_tcp_rpc_once(
        &self,
        req: &CoordinationWireFrame,
    ) -> LibTpuResult<CoordinationWireFrame> {
        #[cfg(not(target_family = "wasm"))]
        {
            use std::io::Write;
            let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
            let local_addr = listener.local_addr()?;
            let mut client = std::net::TcpStream::connect(local_addr)?;
            let (mut server_stream, _) = listener.accept()?;

            let req_bytes = req.encode_to_bytes();
            client.write_all(&req_bytes)?;
            client.shutdown(std::net::Shutdown::Write)?;

            let mut server_rx = Vec::new();
            server_stream.read_to_end(&mut server_rx)?;
            let decoded_req = CoordinationWireFrame::decode_from_bytes(&server_rx)?;
            let resp = self.handle_wire_frame(&decoded_req)?;
            let resp_bytes = resp.encode_to_bytes();
            server_stream.write_all(&resp_bytes)?;
            drop(server_stream);

            let mut client_rx = Vec::new();
            client.read_to_end(&mut client_rx)?;
            CoordinationWireFrame::decode_from_bytes(&client_rx)
        }
        #[cfg(target_family = "wasm")]
        {
            let req_bytes = req.encode_to_bytes();
            let echoed =
                CoordinationFrameTransport::InMemoryChannel.loopback_roundtrip(&req_bytes)?;
            let decoded_req = CoordinationWireFrame::decode_from_bytes(&echoed)?;
            let resp = self.handle_wire_frame(&decoded_req)?;
            let resp_wire = CoordinationFrameTransport::InMemoryChannel
                .loopback_roundtrip(&resp.encode_to_bytes())?;
            CoordinationWireFrame::decode_from_bytes(&resp_wire)
        }
    }
}

/// `MultiSliceTopologyAssembler`, `MegascaleTransport`, and `DcnLoopbackAndTcpTransport`.
///
mod dcn_wire_transport;
pub use self::dcn_wire_transport::*;
/// `CoordinationTcpServer`, `TorusIciRouter`, `MegaScaleActionGraphExecutor`, and collectives.
///
mod torus_collective_engine;
pub use self::torus_collective_engine::*;
/// `libtpu==0.0.55` Superpod `TopologyShape`, `TpuGenerationProto`, and `MegaScale` extensions.
///
pub mod v055_topology_megascale;
pub use self::v055_topology_megascale::*;

/// Unit tests for `DistributedCoordinator`, DCN TCP transport, and `TorusIciRouter`.
///
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
