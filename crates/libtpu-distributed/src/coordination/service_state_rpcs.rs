//! `CoordinationServiceState` 19-RPC state machine, heartbeats, and barrier lifecycle.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use prost::Message as _;

/// Computes the remaining wait duration until `deadline`, returning `None` when `deadline` has already expired.
///
/// # Arguments
///
/// * `deadline` - Target [`MonotonicInstant`] expiration timestamp.
#[must_use]
fn remaining_monotonic_wait(deadline: MonotonicInstant) -> Option<Duration> {
    let now = MonotonicInstant::now();
    if now >= deadline {
        None
    } else {
        Some(deadline.saturating_duration_since(now))
    }
}

/// Waits on `cv` until `deadline` using [`MonotonicInstant`], returning `true` when `deadline`
/// has expired without invoking `std::time::Instant::now()` on `wasm32-unknown-unknown`.
///
/// # Arguments
///
/// * `cv` - Condition variable associated with `guard`.
/// * `guard` - Held mutex guard.
/// * `deadline` - Target [`MonotonicInstant`] expiration timestamp.
#[allow(unused_variables, clippy::needless_pass_by_ref_mut)]
fn wait_condvar_until_monotonic<T>(
    cv: &Condvar,
    guard: &mut parking_lot::MutexGuard<'_, T>,
    deadline: MonotonicInstant,
) -> bool {
    let Some(rem) = remaining_monotonic_wait(deadline) else {
        return true;
    };
    #[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
    {
        cv.wait_for(guard, rem).timed_out()
    }
    #[cfg(all(target_family = "wasm", target_os = "unknown"))]
    {
        true
    }
}

/// Canonical `(job_name, task_id)` key identifying a worker task in `CoordinationService`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct TaskKey {
    /// Coordinated job name (defaults to `"jax_worker"` when empty).
    pub(super) job_name: String,
    /// Zero-based worker task index.
    pub(super) task_id: i32,
}

impl TaskKey {
    /// Normalizes an optional [`CoordinatedTaskProto`] into a [`TaskKey`].
    ///
    /// # Arguments
    ///
    /// * `task` - Optional [`CoordinatedTaskProto`] descriptor.
    pub(super) fn from_proto(task: Option<&CoordinatedTaskProto>) -> Self {
        let (job, id) = task.map_or_else(
            || (String::from("jax_worker"), 0),
            |t| {
                let j = if t.job_name.is_empty() {
                    String::from("jax_worker")
                } else {
                    t.job_name.clone()
                };
                (j, t.task_id)
            },
        );
        Self {
            job_name: job,
            task_id: id,
        }
    }

    /// Converts this [`TaskKey`] back into a [`CoordinatedTaskProto`].
    pub(super) fn to_proto(&self) -> CoordinatedTaskProto {
        CoordinatedTaskProto {
            job_name: self.job_name.clone(),
            task_id: self.task_id,
            recoverable: false,
        }
    }
}

/// Active state of a named distributed barrier inside [`CoordinationServiceState`].
#[derive(Debug, Clone, Default)]
pub(super) struct BarrierSlot {
    /// Expected set of participating tasks (or cluster size when `explicit_tasks` is empty).
    pub(super) arrived_tasks: BTreeSet<TaskKey>,
    /// Whether `CancelBarrier` was invoked for `(barrier_id, counter)`.
    pub(super) cancelled: bool,
}

/// Mutable inner cluster state synchronized by `Mutex` + `Condvar` inside [`CoordinationServiceState`].
#[derive(Debug)]
pub(super) struct InnerCoordState {
    /// Leader service incarnation ID (`fixed64`).
    pub(super) leader_incarnation: u64,
    /// Expected total cluster task count (`num_tasks`).
    pub(super) expected_num_tasks: usize,
    /// Per-task state records keyed by `(job_name, task_id)`.
    pub(super) tasks: BTreeMap<TaskKey, CoordinatedTaskStateInfoProto>,
    /// Per-task `DeviceInfo` contributed during `WaitForAllTasks`.
    pub(super) task_devices: BTreeMap<TaskKey, Vec<ProtobufAny>>,
    /// Monotonic job state version incremented on every task state transition.
    pub(super) job_state_version: i64,
    /// Distributed Key-Value store (`key -> bytes`).
    pub(super) kv_store: BTreeMap<String, Vec<u8>>,
    /// Active barrier slots keyed by `(barrier_id, counter)`.
    pub(super) barriers: BTreeMap<(String, i64), BarrierSlot>,
    /// Optional service-wide fatal error `(status_code, message, source_task)` reported via `ReportErrorToService`.
    pub(super) service_error: Option<(i32, String, CoordinatedTaskProto)>,
}

/// Thread-safe state machine implementing all 19 `tensorflow.CoordinationService` RPCs.
#[derive(Debug)]
pub struct CoordinationServiceState {
    /// Synchronized cluster state.
    pub(super) inner: Mutex<InnerCoordState>,
    /// Condition variable notified on KV inserts, task arrivals, barrier updates, and errors.
    pub(super) cv: Condvar,
}

impl Default for CoordinationServiceState {
    fn default() -> Self {
        Self::new(1, 0xC00D_2026_0000_0001)
    }
}

impl CoordinationServiceState {
    /// Creates a new [`CoordinationServiceState`] expecting `expected_num_tasks` workers.
    ///
    /// # Arguments
    ///
    /// * `expected_num_tasks` - Total tasks required before `WaitForAllTasks` and implicit barriers release.
    /// * `leader_incarnation` - Unique `fixed64` leader incarnation identifier.
    #[must_use]
    pub const fn new(expected_num_tasks: usize, leader_incarnation: u64) -> Self {
        let count = if expected_num_tasks == 0 {
            1
        } else {
            expected_num_tasks
        };
        Self {
            inner: Mutex::new(InnerCoordState {
                leader_incarnation,
                expected_num_tasks: count,
                tasks: BTreeMap::new(),
                task_devices: BTreeMap::new(),
                job_state_version: 1,
                kv_store: BTreeMap::new(),
                barriers: BTreeMap::new(),
                service_error: None,
            }),
            cv: Condvar::new(),
        }
    }

    /// Returns the number of barrier slots currently tracked in this service state.
    #[must_use]
    pub fn tracked_barrier_count(&self) -> usize {
        self.inner.lock().barriers.len()
    }

    /// Returns the number of tasks that have submitted `WaitForAllTasks` device metadata.
    #[must_use]
    pub fn waiting_device_task_count(&self) -> usize {
        self.inner.lock().task_devices.len()
    }

    /// Dispatches a raw unary gRPC method path (`/tensorflow.CoordinationService/<Method>`) and serialized request Protobuf payload,
    ///
    /// returning `(grpc_status_code, grpc_message, resp_proto_bytes)`.
    ///
    /// # Arguments
    ///
    /// * `path` - HTTP/2 `:path` header value.
    /// * `req_bytes` - Unframed Protobuf request bytes.
    #[must_use]
    pub fn dispatch_unary_rpc(&self, path: &str, req_bytes: &[u8]) -> (i32, String, Vec<u8>) {
        let method = path
            .strip_prefix("/tensorflow.CoordinationService/")
            .unwrap_or(path);
        match self.dispatch_method_inner(method, req_bytes) {
            Ok(resp_bytes) => (0, String::new(), resp_bytes),
            Err(err) => {
                let (code, msg) = err.grpc_status_and_message();
                (code, msg, Vec::new())
            }
        }
    }

    /// Decodes `T`, invokes `handler`, and encodes the response message.
    ///
    /// # Arguments
    ///
    /// * `rpc_method` - Static `CoordinationService` RPC name.
    /// * `req_bytes` - Raw request Protobuf payload bytes.
    /// * `handler` - Typed request handler closure.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::CoordinationServiceError`] if request decoding or `handler` fails.
    pub(super) fn decode_and_run<Req, Resp, F>(
        rpc_method: &'static str,
        req_bytes: &[u8],
        handler: F,
    ) -> LibTpuResult<Vec<u8>>
    where
        Req: ProtoSchemaMessage,
        Resp: ProtoSchemaMessage,
        F: FnOnce(Req) -> LibTpuResult<Resp>,
    {
        let req = match Req::decode_proto(req_bytes) {
            Ok(val) => val,
            Err(e) => {
                return Err(LibTpuError::CoordinationServiceError {
                    rpc_method,
                    task_id: 0,
                    status_code: PjrtErrorCode::InvalidArgument as i32,
                    message: e.to_string(),
                });
            }
        };
        let resp = handler(req)?;
        Ok(resp.encode_proto())
    }

    /// Routes `method` across all 19 `CoordinationService` RPCs.
    ///
    /// # Arguments
    ///
    /// * `method` - Unqualified `CoordinationService` RPC method name.
    /// * `req_bytes` - Raw request Protobuf payload bytes.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::CoordinationServiceError`] if `method` is unknown or handler execution fails.
    pub(super) fn dispatch_method_inner(
        &self,
        method: &str,
        req_bytes: &[u8],
    ) -> LibTpuResult<Vec<u8>> {
        match method {
            "RegisterTask" => {
                Self::decode_and_run("RegisterTask", req_bytes, |r| self.handle_register_task(&r))
            }
            "WaitForAllTasks" => Self::decode_and_run("WaitForAllTasks", req_bytes, |r| {
                self.handle_wait_for_all_tasks(r)
            }),
            "ShutdownTask" => {
                Self::decode_and_run("ShutdownTask", req_bytes, |r| self.handle_shutdown_task(&r))
            }
            "ResetTask" => {
                Self::decode_and_run("ResetTask", req_bytes, |r| Ok(self.handle_reset_task(&r)))
            }
            "Heartbeat" => {
                Self::decode_and_run("Heartbeat", req_bytes, |r| self.handle_heartbeat(&r))
            }
            "ReportErrorToTask" => Self::decode_and_run("ReportErrorToTask", req_bytes, |r| {
                Ok(self.handle_report_error_to_task(r))
            }),
            "ReportErrorToService" => {
                Self::decode_and_run("ReportErrorToService", req_bytes, |r| {
                    Ok(self.handle_report_error_to_service(r))
                })
            }
            "GetTaskState" => Self::decode_and_run("GetTaskState", req_bytes, |r| {
                Ok(self.handle_get_task_state(&r))
            }),
            "WatchJobState" => Self::decode_and_run("WatchJobState", req_bytes, |r| {
                Ok(self.handle_watch_job_state(&r))
            }),
            "InsertKeyValue" => Self::decode_and_run("InsertKeyValue", req_bytes, |r| {
                self.handle_insert_key_value(r)
            }),
            "GetKeyValue" => Self::decode_and_run("GetKeyValue", req_bytes, |r| {
                self.handle_get_key_value(&r, Duration::from_millis(2_000))
            }),
            "TryGetKeyValue" => Self::decode_and_run("TryGetKeyValue", req_bytes, |r| {
                self.handle_try_get_key_value(&r)
            }),
            "IncrementKeyValue" => Self::decode_and_run("IncrementKeyValue", req_bytes, |r| {
                self.handle_increment_key_value(&r)
            }),
            "GetKeyValueDir" => Self::decode_and_run("GetKeyValueDir", req_bytes, |r| {
                Ok(self.handle_get_key_value_dir(&r))
            }),
            "DeleteKeyValue" => Self::decode_and_run("DeleteKeyValue", req_bytes, |r| {
                Ok(self.handle_delete_key_value(&r))
            }),
            "Barrier" => Self::decode_and_run("Barrier", req_bytes, |r| self.handle_barrier(&r)),
            "CancelBarrier" => Self::decode_and_run("CancelBarrier", req_bytes, |r| {
                self.handle_cancel_barrier(&r)
            }),
            "GetAliveTasks" => Self::decode_and_run("GetAliveTasks", req_bytes, |r| {
                Ok(self.handle_get_alive_tasks(&r))
            }),
            "PollForError" => Self::decode_and_run("PollForError", req_bytes, |r| {
                self.handle_poll_for_error(&r)
            }),
            _ => Err(LibTpuError::CoordinationServiceError {
                rpc_method: "UnknownMethod",
                task_id: 0,
                status_code: PjrtErrorCode::Unimplemented as i32,
                message: format!("Unknown CoordinationService RPC '{method}'"),
            }),
        }
    }

    /// Handles `RegisterTask`: registers `(job_name, task_id)` with `incarnation`, rejecting
    /// duplicate registrations with a conflicting incarnation while `TASKSTATE_CONNECTED`.
    ///
    /// # Arguments
    ///
    /// * `req` - [`RegisterTaskRequestProto`] payload.
    pub(super) fn handle_register_task(
        &self,
        req: &RegisterTaskRequestProto,
    ) -> Result<RegisterTaskResponseProto, LibTpuError> {
        let key = TaskKey::from_proto(req.source_task.as_ref());
        let mut guard = self.inner.lock();
        if let Some(existing) = guard.tasks.get(&key)
            && existing.state == CoordinatedTaskStateProto::TaskstateConnected as i32
            && existing.incarnation != req.incarnation
        {
            return Err(LibTpuError::CoordinationServiceError {
                rpc_method: "RegisterTask",
                task_id: key.task_id,
                status_code: PjrtErrorCode::Aborted as i32,
                message: format!(
                    "Task {}:{} already connected with incarnation {} != {}",
                    key.job_name, key.task_id, existing.incarnation, req.incarnation
                ),
            });
        }
        let info = CoordinatedTaskStateInfoProto {
            task: Some(key.to_proto()),
            incarnation: req.incarnation,
            state: CoordinatedTaskStateProto::TaskstateConnected as i32,
            error_code: 0,
            error_message: String::new(),
            error_payload: None,
        };
        guard.tasks.insert(key, info);
        guard.job_state_version = guard.job_state_version.saturating_add(1);
        let leader = guard.leader_incarnation;
        drop(guard);
        self.cv.notify_all();
        Ok(RegisterTaskResponseProto {
            leader_incarnation: leader,
        })
    }

    /// Handles `WaitForAllTasks`: records local `device_info` and blocks (up to `2s`) until `expected_num_tasks` tasks are connected,
    ///
    /// returning merged cluster [`CoordinationDeviceInfoProto`].
    ///
    /// # Arguments
    ///
    /// * `req` - [`WaitForAllTasksRequestProto`] payload.
    pub(super) fn handle_wait_for_all_tasks(
        &self,
        req: WaitForAllTasksRequestProto,
    ) -> Result<WaitForAllTasksResponseProto, LibTpuError> {
        let key = TaskKey::from_proto(req.source_task.as_ref());
        let devs = req.device_info.map(|d| d.device).unwrap_or_default();
        let mut guard = self.inner.lock();
        guard.task_devices.insert(key.clone(), devs);
        self.cv.notify_all();

        let deadline = MonotonicInstant::now() + Duration::from_secs(2);
        while guard
            .tasks
            .values()
            .filter(|t| t.state == CoordinatedTaskStateProto::TaskstateConnected as i32)
            .count()
            < guard.expected_num_tasks
            && guard.service_error.is_none()
        {
            if wait_condvar_until_monotonic(&self.cv, &mut guard, deadline) {
                return Err(LibTpuError::CoordinationServiceError {
                    rpc_method: "WaitForAllTasks",
                    task_id: key.task_id,
                    status_code: PjrtErrorCode::DeadlineExceeded as i32,
                    message: String::from("Timed out waiting for all cluster tasks to register"),
                });
            }
        }
        if let Some((code, ref msg, _)) = guard.service_error {
            return Err(LibTpuError::CoordinationServiceError {
                rpc_method: "WaitForAllTasks",
                task_id: key.task_id,
                status_code: code,
                message: msg.clone(),
            });
        }
        let mut merged = Vec::new();
        for dlist in guard.task_devices.values() {
            merged.extend(dlist.iter().cloned());
        }
        let leader = guard.leader_incarnation;
        drop(guard);
        Ok(WaitForAllTasksResponseProto {
            leader_incarnation: leader,
            device_info: Some(CoordinationDeviceInfoProto { device: merged }),
        })
    }

    /// Handles `ShutdownTask`: transitions the task to `TASKSTATE_DISCONNECTED`.
    ///
    /// # Arguments
    ///
    /// * `req` - [`ShutdownTaskRequestProto`] payload.
    pub(super) fn handle_shutdown_task(
        &self,
        req: &ShutdownTaskRequestProto,
    ) -> Result<ShutdownTaskResponseProto, LibTpuError> {
        let key = TaskKey::from_proto(req.source_task.as_ref());
        let mut guard = self.inner.lock();
        let Some(entry) = guard.tasks.get_mut(&key) else {
            return Err(LibTpuError::CoordinationServiceError {
                rpc_method: "ShutdownTask",
                task_id: key.task_id,
                status_code: PjrtErrorCode::FailedPrecondition as i32,
                message: format!("Task {}:{} is not registered", key.job_name, key.task_id),
            });
        };
        entry.state = CoordinatedTaskStateProto::TaskstateDisconnected as i32;
        guard.job_state_version = guard.job_state_version.saturating_add(1);
        drop(guard);
        self.cv.notify_all();
        Ok(ShutdownTaskResponseProto {})
    }

    /// Handles `ResetTask`: resets the task to `TASKSTATE_UNINITIALIZED` and clears task errors.
    ///
    /// # Arguments
    ///
    /// * `req` - [`ResetTaskRequestProto`] payload.
    pub(super) fn handle_reset_task(&self, req: &ResetTaskRequestProto) -> ResetTaskResponseProto {
        let key = TaskKey::from_proto(req.source_task.as_ref());
        let mut guard = self.inner.lock();
        guard.tasks.insert(
            key.clone(),
            CoordinatedTaskStateInfoProto {
                task: Some(key.to_proto()),
                incarnation: 0,
                state: CoordinatedTaskStateProto::TaskstateUninitialized as i32,
                error_code: 0,
                error_message: String::new(),
                error_payload: None,
            },
        );
        guard.task_devices.remove(&key);
        guard.job_state_version = guard.job_state_version.saturating_add(1);
        drop(guard);
        self.cv.notify_all();
        ResetTaskResponseProto {}
    }

    /// Handles `Heartbeat`: verifies `incarnation` matches the registered task and returns `leader_incarnation`.
    ///
    /// # Arguments
    ///
    /// * `req` - [`HeartbeatRequestProto`] payload.
    pub(super) fn handle_heartbeat(
        &self,
        req: &HeartbeatRequestProto,
    ) -> Result<HeartbeatResponseProto, LibTpuError> {
        let key = TaskKey::from_proto(req.source_task.as_ref());
        let guard = self.inner.lock();
        let Some(entry) = guard.tasks.get(&key) else {
            return Err(LibTpuError::CoordinationServiceError {
                rpc_method: "Heartbeat",
                task_id: key.task_id,
                status_code: PjrtErrorCode::InvalidArgument as i32,
                message: format!("Unregistered task {}:{}", key.job_name, key.task_id),
            });
        };
        if entry.incarnation != req.incarnation {
            return Err(LibTpuError::CoordinationServiceError {
                rpc_method: "Heartbeat",
                task_id: key.task_id,
                status_code: PjrtErrorCode::Aborted as i32,
                message: format!(
                    "Task incarnation mismatch: expected {}, got {}",
                    entry.incarnation, req.incarnation
                ),
            });
        }
        Ok(HeartbeatResponseProto {
            leader_incarnation: guard.leader_incarnation,
        })
    }

    /// Handles `ReportErrorToTask`: transitions the target task into `TASKSTATE_ERROR`.
    ///
    /// # Arguments
    ///
    /// * `req` - [`ReportErrorToTaskRequestProto`] payload.
    pub(super) fn handle_report_error_to_task(
        &self,
        req: ReportErrorToTaskRequestProto,
    ) -> ReportErrorToTaskResponseProto {
        let src_task = req
            .error_payload
            .as_ref()
            .and_then(|p| p.source_task.as_ref());
        let key = TaskKey::from_proto(src_task);
        let mut guard = self.inner.lock();
        let code = if req.error_code == 0 {
            PjrtErrorCode::Internal as i32
        } else {
            req.error_code
        };
        guard.tasks.insert(
            key.clone(),
            CoordinatedTaskStateInfoProto {
                task: Some(key.to_proto()),
                incarnation: 0,
                state: CoordinatedTaskStateProto::TaskstateError as i32,
                error_code: code,
                error_message: req.error_message,
                error_payload: req.error_payload,
            },
        );
        guard.job_state_version = guard.job_state_version.saturating_add(1);
        drop(guard);
        self.cv.notify_all();
        ReportErrorToTaskResponseProto {}
    }

    /// Handles `ReportErrorToService`: records a cluster-wide fatal error and marks all tasks in error.
    ///
    /// # Arguments
    ///
    /// * `req` - [`ReportErrorToServiceRequestProto`] payload.
    pub(super) fn handle_report_error_to_service(
        &self,
        req: ReportErrorToServiceRequestProto,
    ) -> ReportErrorToServiceResponseProto {
        let origin_key = TaskKey::from_proto(req.error_origin.as_ref());
        let origin_proto = origin_key.to_proto();
        let code = if req.error_code == 0 {
            PjrtErrorCode::Internal as i32
        } else {
            req.error_code
        };
        let mut guard = self.inner.lock();
        for info in guard.tasks.values_mut() {
            info.state = CoordinatedTaskStateProto::TaskstateError as i32;
            info.error_code = code;
            info.error_message.clone_from(&req.error_message);
            info.error_payload = Some(CoordinationServiceErrorProto {
                is_reported_error: true,
                source_task: Some(origin_proto.clone()),
            });
        }
        guard.service_error = Some((code, req.error_message, origin_proto));
        guard.job_state_version = guard.job_state_version.saturating_add(1);
        drop(guard);
        self.cv.notify_all();
        ReportErrorToServiceResponseProto {}
    }

    /// Handles `GetTaskState`: returns [`CoordinatedTaskStateInfoProto`] for each requested task.
    ///
    /// # Arguments
    ///
    /// * `req` - [`GetTaskStateRequestProto`] payload.
    pub(super) fn handle_get_task_state(
        &self,
        req: &GetTaskStateRequestProto,
    ) -> GetTaskStateResponseProto {
        let guard = self.inner.lock();
        let states = req
            .source_task
            .iter()
            .map(|t| {
                let k = TaskKey::from_proto(Some(t));
                guard
                    .tasks
                    .get(&k)
                    .cloned()
                    .unwrap_or_else(|| CoordinatedTaskStateInfoProto {
                        task: Some(k.to_proto()),
                        incarnation: 0,
                        state: CoordinatedTaskStateProto::TaskstateUninitialized as i32,
                        error_code: 0,
                        error_message: String::new(),
                        error_payload: None,
                    })
            })
            .collect();
        GetTaskStateResponseProto { task_state: states }
    }

    /// Handles `WatchJobState`: returns all task states matching `job_name` (or all tasks if empty)
    /// along with the current monotonic `version_number`.
    ///
    /// # Arguments
    ///
    /// * `req` - [`WatchJobStateRequestProto`] payload.
    pub(super) fn handle_watch_job_state(
        &self,
        req: &WatchJobStateRequestProto,
    ) -> WatchJobStateResponseProto {
        let guard = self.inner.lock();
        let states = guard
            .tasks
            .iter()
            .filter(|(k, _)| req.job_name.is_empty() || k.job_name == req.job_name)
            .map(|(_, v)| v.clone())
            .collect();
        let ver = if guard.job_state_version <= req.version_number {
            req.version_number.saturating_add(1)
        } else {
            guard.job_state_version
        };
        WatchJobStateResponseProto {
            task_state: states,
            version_number: ver,
        }
    }

    /// Handles `InsertKeyValue`: inserts `kv` and wakes blocked `GetKeyValue` callers, rejecting
    /// duplicate keys with `AlreadyExists` when `!allow_overwrite`.
    ///
    /// # Arguments
    ///
    /// * `req` - [`InsertKeyValueRequestProto`] payload.
    pub(super) fn handle_insert_key_value(
        &self,
        req: InsertKeyValueRequestProto,
    ) -> Result<InsertKeyValueResponseProto, LibTpuError> {
        let Some(kv) = req.kv else {
            return Err(LibTpuError::CoordinationServiceError {
                rpc_method: "InsertKeyValue",
                task_id: 0,
                status_code: PjrtErrorCode::InvalidArgument as i32,
                message: String::from("InsertKeyValue missing KeyValueEntry"),
            });
        };
        let mut guard = self.inner.lock();
        if !req.allow_overwrite && guard.kv_store.contains_key(&kv.key) {
            return Err(LibTpuError::CoordinationServiceError {
                rpc_method: "InsertKeyValue",
                task_id: 0,
                status_code: PjrtErrorCode::AlreadyExists as i32,
                message: format!("Key '{}' already exists in CoordinationService", kv.key),
            });
        }
        guard.kv_store.insert(kv.key, kv.value);
        drop(guard);
        self.cv.notify_all();
        Ok(InsertKeyValueResponseProto {})
    }

    /// Handles `GetKeyValue`: waits up to `timeout` for `req.key` to appear, returning `NotFound` if absent.
    ///
    /// # Arguments
    ///
    /// * `req` - [`GetKeyValueRequestProto`] payload.
    /// * `timeout` - Maximum wait duration for `req.key`.
    pub(super) fn handle_get_key_value(
        &self,
        req: &GetKeyValueRequestProto,
        timeout: Duration,
    ) -> Result<GetKeyValueResponseProto, LibTpuError> {
        let found = {
            let mut guard = self.inner.lock();
            let deadline = MonotonicInstant::now() + timeout;
            while !guard.kv_store.contains_key(&req.key) {
                if wait_condvar_until_monotonic(&self.cv, &mut guard, deadline) {
                    break;
                }
            }
            guard.kv_store.get(&req.key).cloned()
        };
        let Some(val) = found else {
            return Err(LibTpuError::CoordinationServiceError {
                rpc_method: "GetKeyValue",
                task_id: 0,
                status_code: PjrtErrorCode::NotFound as i32,
                message: format!("Key '{}' not found in CoordinationService", req.key),
            });
        };
        Ok(GetKeyValueResponseProto {
            kv: Some(KeyValueEntryProto {
                key: req.key.clone(),
                value: val,
            }),
        })
    }

    /// Handles `TryGetKeyValue`: immediately returns `req.key` or `NotFound` without blocking.
    ///
    /// # Arguments
    ///
    /// * `req` - [`TryGetKeyValueRequestProto`] payload.
    pub(super) fn handle_try_get_key_value(
        &self,
        req: &TryGetKeyValueRequestProto,
    ) -> Result<TryGetKeyValueResponseProto, LibTpuError> {
        let found = self.inner.lock().kv_store.get(&req.key).cloned();
        let Some(val) = found else {
            return Err(LibTpuError::CoordinationServiceError {
                rpc_method: "TryGetKeyValue",
                task_id: 0,
                status_code: PjrtErrorCode::NotFound as i32,
                message: format!("Key '{}' not present", req.key),
            });
        };
        Ok(TryGetKeyValueResponseProto {
            kv: Some(KeyValueEntryProto {
                key: req.key.clone(),
                value: val,
            }),
        })
    }

    /// Handles `IncrementKeyValue`: parses existing ASCII decimal value (or `0`), adds `increment`,
    /// stores the updated decimal string, and returns the updated [`KeyValueEntryProto`].
    ///
    /// # Arguments
    ///
    /// * `req` - [`IncrementKeyValueRequestProto`] payload.
    pub(super) fn handle_increment_key_value(
        &self,
        req: &IncrementKeyValueRequestProto,
    ) -> Result<IncrementKeyValueResponseProto, LibTpuError> {
        let mut guard = self.inner.lock();
        let cur = match guard.kv_store.get(&req.key) {
            Some(bytes) => {
                let s = std::str::from_utf8(bytes).map_err(|_| {
                    LibTpuError::CoordinationServiceError {
                        rpc_method: "IncrementKeyValue",
                        task_id: 0,
                        status_code: PjrtErrorCode::FailedPrecondition as i32,
                        message: format!("Key '{}' is not valid UTF-8 integer", req.key),
                    }
                })?;
                s.parse::<i64>()
                    .map_err(|_| LibTpuError::CoordinationServiceError {
                        rpc_method: "IncrementKeyValue",
                        task_id: 0,
                        status_code: PjrtErrorCode::FailedPrecondition as i32,
                        message: format!(
                            "Key '{}' value '{s}' is not a signed 64-bit integer",
                            req.key
                        ),
                    })?
            }
            None => 0_i64,
        };
        let next = cur.saturating_add(req.increment);
        let encoded = next.to_string().into_bytes();
        guard.kv_store.insert(req.key.clone(), encoded.clone());
        drop(guard);
        self.cv.notify_all();
        Ok(IncrementKeyValueResponseProto {
            kv: Some(KeyValueEntryProto {
                key: req.key.clone(),
                value: encoded,
            }),
        })
    }

    /// Handles `GetKeyValueDir`: returns all KV entries matching `directory_key` prefix.
    ///
    /// # Arguments
    ///
    /// * `req` - [`GetKeyValueDirRequestProto`] payload.
    pub(super) fn handle_get_key_value_dir(
        &self,
        req: &GetKeyValueDirRequestProto,
    ) -> GetKeyValueDirResponseProto {
        let entries = self
            .inner
            .lock()
            .kv_store
            .iter()
            .filter(|(k, _)| k.starts_with(&req.directory_key))
            .map(|(k, v)| KeyValueEntryProto {
                key: k.clone(),
                value: v.clone(),
            })
            .collect();
        GetKeyValueDirResponseProto {
            directory_key: req.directory_key.clone(),
            kv: entries,
        }
    }

    /// Handles `DeleteKeyValue`: deletes `req.key` or all keys sharing prefix `req.key` when `is_directory`.
    ///
    /// # Arguments
    ///
    /// * `req` - [`DeleteKeyValueRequestProto`] payload.
    pub(super) fn handle_delete_key_value(
        &self,
        req: &DeleteKeyValueRequestProto,
    ) -> DeleteKeyValueResponseProto {
        {
            let mut guard = self.inner.lock();
            if req.is_directory {
                guard.kv_store.retain(|k, _| !k.starts_with(&req.key));
            } else {
                guard.kv_store.remove(&req.key);
            }
        }
        DeleteKeyValueResponseProto {}
    }

    /// Handles `Barrier`: blocks the calling task at `(barrier_id, counter)` until all participating tasks arrive, the barrier is cancelled via `CancelBarrier`,
    ///
    /// or `barrier_timeout_in_ms` expires.
    ///
    /// # Arguments
    ///
    /// * `req` - [`BarrierRequestProto`] payload.
    pub(super) fn handle_barrier(
        &self,
        req: &BarrierRequestProto,
    ) -> Result<BarrierResponseProto, LibTpuError> {
        let src_key = TaskKey::from_proto(req.source_task.as_ref());
        let target_count = if req.tasks.is_empty() {
            self.inner.lock().expected_num_tasks
        } else {
            req.tasks.len()
        };
        let timeout_ms = if req.barrier_timeout_in_ms <= 0 {
            2_000_u64
        } else {
            u64::try_from(req.barrier_timeout_in_ms).unwrap_or(2_000)
        };
        let bkey = (req.barrier_id.clone(), req.counter);

        let mut guard = self.inner.lock();
        {
            let slot = guard.barriers.entry(bkey.clone()).or_default();
            if slot.cancelled {
                drop(guard);
                return Err(LibTpuError::CoordinationServiceError {
                    rpc_method: "Barrier",
                    task_id: src_key.task_id,
                    status_code: PjrtErrorCode::Cancelled as i32,
                    message: format!("Barrier '{}' (counter={}) was cancelled", bkey.0, bkey.1),
                });
            }
            slot.arrived_tasks.insert(src_key.clone());
        }
        self.cv.notify_all();

        let deadline = MonotonicInstant::now() + Duration::from_millis(timeout_ms);
        loop {
            if let Some((code, ref msg, _)) = guard.service_error {
                let err_msg = msg.clone();
                drop(guard);
                return Err(LibTpuError::CoordinationServiceError {
                    rpc_method: "Barrier",
                    task_id: src_key.task_id,
                    status_code: code,
                    message: err_msg,
                });
            }
            let (arrived, cancelled) = guard
                .barriers
                .get(&bkey)
                .map_or((0, true), |s| (s.arrived_tasks.len(), s.cancelled));
            if cancelled {
                drop(guard);
                return Err(LibTpuError::CoordinationServiceError {
                    rpc_method: "Barrier",
                    task_id: src_key.task_id,
                    status_code: PjrtErrorCode::Cancelled as i32,
                    message: format!("Barrier '{}' cancelled while waiting", bkey.0),
                });
            }
            if arrived >= target_count {
                drop(guard);
                return Ok(BarrierResponseProto {
                    counter: req.counter,
                });
            }
            if wait_condvar_until_monotonic(&self.cv, &mut guard, deadline) {
                drop(guard);
                return Err(LibTpuError::CoordinationServiceError {
                    rpc_method: "Barrier",
                    task_id: src_key.task_id,
                    status_code: PjrtErrorCode::DeadlineExceeded as i32,
                    message: format!(
                        "Barrier '{}' timed out ({arrived}/{target_count} arrived)",
                        bkey.0
                    ),
                });
            }
        }
    }

    /// Handles `CancelBarrier`: marks `(barrier_id, counter)` cancelled and wakes any blocked waiters.
    ///
    /// # Arguments
    ///
    /// * `req` - [`CancelBarrierRequestProto`] payload.
    pub(super) fn handle_cancel_barrier(
        &self,
        req: &CancelBarrierRequestProto,
    ) -> Result<CancelBarrierResponseProto, LibTpuError> {
        if req.barrier_id.is_empty() {
            return Err(LibTpuError::CoordinationServiceError {
                rpc_method: "CancelBarrier",
                task_id: 0,
                status_code: PjrtErrorCode::InvalidArgument as i32,
                message: String::from("CancelBarrier requires non-empty barrier_id"),
            });
        }
        let mut guard = self.inner.lock();
        let slot = guard
            .barriers
            .entry((req.barrier_id.clone(), req.counter))
            .or_default();
        slot.cancelled = true;
        drop(guard);
        self.cv.notify_all();
        Ok(CancelBarrierResponseProto {})
    }

    /// Handles `GetAliveTasks`: returns all currently `TASKSTATE_CONNECTED` tasks among `req.tasks` (or across the whole cluster when `req.tasks` is empty) and their `fixed64`
    ///
    /// incarnations.
    ///
    /// # Arguments
    ///
    /// * `req` - [`GetAliveTasksRequestProto`] payload.
    pub(super) fn handle_get_alive_tasks(
        &self,
        req: &GetAliveTasksRequestProto,
    ) -> GetAliveTasksResponseProto {
        let filter_keys: BTreeSet<TaskKey> = req
            .tasks
            .iter()
            .map(|t| TaskKey::from_proto(Some(t)))
            .collect();
        let mut alive_tasks = Vec::new();
        let mut incarnations = Vec::new();
        {
            let guard = self.inner.lock();
            for (k, info) in &guard.tasks {
                if info.state == CoordinatedTaskStateProto::TaskstateConnected as i32
                    && (filter_keys.is_empty() || filter_keys.contains(k))
                {
                    alive_tasks.push(k.to_proto());
                    incarnations.push(info.incarnation);
                }
            }
        }
        GetAliveTasksResponseProto {
            alive_tasks,
            incarnations,
        }
    }

    /// Handles `PollForError`: returns `Ok` if both the cluster and calling task are healthy, or
    /// returns the active service/task error status code and message.
    ///
    /// # Arguments
    ///
    /// * `req` - [`PollForErrorRequestProto`] payload.
    pub(super) fn handle_poll_for_error(
        &self,
        req: &PollForErrorRequestProto,
    ) -> Result<PollForErrorResponseProto, LibTpuError> {
        let key = TaskKey::from_proto(req.source_task.as_ref());
        let active_err = {
            let guard = self.inner.lock();
            if let Some((code, ref msg, _)) = guard.service_error {
                Some((code, msg.clone()))
            } else if let Some(info) = guard.tasks.get(&key)
                && info.state == CoordinatedTaskStateProto::TaskstateError as i32
            {
                Some((info.error_code, info.error_message.clone()))
            } else {
                None
            }
        };
        if let Some((status_code, message)) = active_err {
            return Err(LibTpuError::CoordinationServiceError {
                rpc_method: "PollForError",
                task_id: key.task_id,
                status_code,
                message,
            });
        }
        Ok(PollForErrorResponseProto {})
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod monotonic_condvar_tests {
    //! Unit tests covering immediate expiration in [`wait_condvar_until_monotonic`].
    use super::*;

    #[test]
    fn expired_and_future_monotonic_deadlines_behave_deterministically() {
        let mtx = Mutex::new(0_u32);
        let cv = Condvar::new();
        let past_deadline = MonotonicInstant::now();
        let mut guard = mtx.lock();
        assert!(wait_condvar_until_monotonic(&cv, &mut guard, past_deadline));
        let future_deadline = MonotonicInstant::now() + Duration::from_millis(1);
        assert!(wait_condvar_until_monotonic(
            &cv,
            &mut guard,
            future_deadline
        ));
    }

    #[test]
    fn barrier_in_flight_cancel_and_service_error_wake_deterministically() {
        let state_cancel = CoordinationServiceState::new(2, 1);
        std::thread::scope(|s| {
            let waiter = s.spawn(|| {
                state_cancel.handle_barrier(&BarrierRequestProto {
                    barrier_id: String::from("det_cancel"),
                    barrier_timeout_in_ms: 5_000,
                    tasks: Vec::new(),
                    source_task: None,
                    counter: 7,
                })
            });
            while state_cancel.tracked_barrier_count() == 0 {
                std::thread::yield_now();
            }
            assert!(
                state_cancel
                    .handle_cancel_barrier(&CancelBarrierRequestProto {
                        barrier_id: String::from("det_cancel"),
                        source_task: None,
                        counter: 7,
                    })
                    .is_ok()
            );
            let res = waiter.join();
            assert!(matches!(
                res,
                Ok(Err(LibTpuError::CoordinationServiceError { ref message, .. }))
                    if message.contains("cancelled while waiting")
            ));
        });

        let state_err = CoordinationServiceState::new(2, 1);
        assert_eq!(state_err.waiting_device_task_count(), 0);
        std::thread::scope(|s| {
            let waiter = s.spawn(|| {
                state_err.handle_barrier(&BarrierRequestProto {
                    barrier_id: String::from("det_err"),
                    barrier_timeout_in_ms: 10_000,
                    tasks: Vec::new(),
                    source_task: None,
                    counter: 8,
                })
            });
            while state_err.tracked_barrier_count() == 0 {
                std::thread::yield_now();
            }
            let _ = state_err.handle_report_error_to_service(ReportErrorToServiceRequestProto {
                error_code: PjrtErrorCode::Aborted as i32,
                error_message: String::from("det_abort"),
                error_origin: None,
            });
            let res = waiter.join();
            assert!(matches!(
                res,
                Ok(Err(LibTpuError::CoordinationServiceError { ref message, .. }))
                    if message == "det_abort"
            ));
        });
        let sync_res = state_err.handle_barrier(&BarrierRequestProto {
            barrier_id: String::from("det_err_sync"),
            barrier_timeout_in_ms: 1_000,
            tasks: Vec::new(),
            source_task: None,
            counter: 9,
        });
        assert!(matches!(
            sync_res,
            Err(LibTpuError::CoordinationServiceError { ref message, .. })
                if message == "det_abort"
        ));
    }
}
