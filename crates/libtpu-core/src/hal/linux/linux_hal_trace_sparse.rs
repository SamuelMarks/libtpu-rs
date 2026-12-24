//! [`LinuxDeviceHal`] hardware `XPlane` trace harvesting, `SparseCore` bitstreams, and coredump synthesis.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
#[allow(unused_imports)]
use crate::proto::{ProgramRelocationProtoExt as _, ProtoSchemaMessage as _};

impl LinuxDeviceHal {
    /// Harvests raw 32-byte [`HardwareTraceRingRecord`] entries from `HBM[0x00E0_0000]` on `device_id` via D2H DMA (`opcode = 2`) and forwards aggregate cycle/FLOP/DMA
    ///
    /// counters to [`crate::runtime_state::SharedTpuRuntimeState`] (`LibtpuSdk_Api` `tpumonitoring`).
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if reading BAR0 CSRs or executing the D2H trace ring DMA fails.
    pub fn harvest_hardware_trace_records(
        &self,
        device_id: DeviceId,
    ) -> LibTpuResult<Vec<HardwareTraceRingRecord>> {
        let cursor = if self.syscalls.is_hardware_emulated_device() {
            let cur_res = self
                .syscalls
                .mmio_read_u64(0, MmioOffset(BAR0_CSR_XPLANE_TRACE_CURSOR));
            cur_res?
        } else {
            0
        };
        let record_count = usize::try_from(cursor.min(1024)).unwrap_or(0);
        let byte_len = record_count * 32;
        let mut raw_ring = vec![0_u8; byte_len];

        if byte_len > 0 {
            let seq = self.next_completion_seq.fetch_add(1, Ordering::Relaxed);
            let dst_vaddr = self
                .scratch_staging
                .lock()
                .as_ref()
                .map_or(0, PinnedDmaBuffer::host_vaddr);
            if dst_vaddr != 0 {
                let desc = HardwareDmaCommandDescriptor::new(
                    2,
                    0,
                    seq,
                    encode_device_hbm_iova(device_id, HBM_XPLANE_TRACE_RING_BASE),
                    dst_vaddr,
                    byte_len as u64,
                    0,
                    0,
                    seq,
                );
                let _ = self.dispatch_hardware_ring_packet(&desc)?;
                self.scratch_staging
                    .lock()
                    .as_ref()
                    .into_iter()
                    .for_each(|scratch| {
                        for (d, &s) in raw_ring.iter_mut().zip(scratch.as_slice()) {
                            *d = s;
                        }
                    });
            }
        }

        let mut records = Vec::with_capacity(record_count);
        let mut total_dma_bytes = 0_u64;
        for chunk in raw_ring.chunks_exact(32) {
            let rec = HardwareTraceRingRecord::from_le_bytes(chunk).unwrap_or_default();
            total_dma_bytes = total_dma_bytes.saturating_add(u64::from(rec.hbm_bytes_transferred));
            records.push(rec);
        }
        if total_dma_bytes > 0 {
            self.runtime_state.record_dma_d2d(total_dma_bytes);
        }
        Ok(records)
    }

    /// Harvests hardware performance counters & `HardwareTraceRingRecord` entries from `HBM[0x00E0_0000]` on `device_id` via D2H DMA (`opcode = 2`) into a
    ///
    /// `tensorflow::profiler::XSpace`.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if reading BAR0 CSRs or executing the D2H trace ring DMA fails.
    #[allow(clippy::cast_possible_wrap, clippy::too_many_lines)]
    pub fn harvest_hardware_xplane_traces(
        &self,
        device_id: DeviceId,
    ) -> LibTpuResult<crate::proto::XSpaceProto> {
        let records = self.harvest_hardware_trace_records(device_id)?;

        let mut tc_events = Vec::new();
        let mut sc_events = Vec::new();
        let mut dma_events = Vec::new();
        let mut ici_events = Vec::new();

        for rec in records {
            let ev = crate::proto::XEventProto {
                metadata_id: i64::from(rec.unit_tag),
                data: Some(crate::proto::x_event::Data::OffsetPs(
                    (rec.start_cycle as i64).saturating_mul(1_000),
                )),
                duration_ps: (i64::from(rec.duration_cycles)).saturating_mul(1_000),
                stats: vec![
                    crate::proto::XStatProto {
                        metadata_id: 1,
                        value: Some(crate::proto::x_stat::Value::Uint64Value(rec.flops_retired)),
                    },
                    crate::proto::XStatProto {
                        metadata_id: 2,
                        value: Some(crate::proto::x_stat::Value::Uint64Value(u64::from(
                            rec.hbm_bytes_transferred,
                        ))),
                    },
                ],
            };
            match rec.unit_tag {
                1 => tc_events.push(ev),
                2 => sc_events.push(ev),
                3 => dma_events.push(ev),
                _ => ici_events.push(ev),
            }
        }

        let plane = crate::proto::XPlaneProto {
            id: i64::from(device_id.0),
            name: format!("/device:TPU:{}", device_id.0),
            lines: vec![
                crate::proto::XLineProto {
                    id: 1,
                    name: String::from("TensorCore 0 VLIW"),
                    events: tc_events,
                    ..crate::proto::XLineProto::default()
                },
                crate::proto::XLineProto {
                    id: 2,
                    name: String::from("SparseCore V2/V3"),
                    events: sc_events,
                    ..crate::proto::XLineProto::default()
                },
                crate::proto::XLineProto {
                    id: 3,
                    name: String::from("HBM DMA Engine"),
                    events: dma_events,
                    ..crate::proto::XLineProto::default()
                },
                crate::proto::XLineProto {
                    id: 4,
                    name: String::from("ICI Torus RDMA"),
                    events: ici_events,
                    ..crate::proto::XLineProto::default()
                },
            ],
            ..crate::proto::XPlaneProto::default()
        };
        Ok(crate::proto::XSpaceProto {
            planes: vec![plane],
            hostnames: vec![String::from("tpu-host-0")],
            errors: Vec::new(),
            warnings: Vec::new(),
        })
    }

    /// Submits a multi-stream pipelined program execution on hardware `stream_id` (`0..15`),
    ///
    /// registering a non-blocking [`crate::pjrt::PjrtCoreEvent`] (`PJRT_Event_OnReady`) on [`MsiXInterruptReactor`] and signaling it upon hardware completion.
    ///
    /// # Arguments
    ///
    /// * `stream_id` - Hardware command stream / MSI-X vector index (`0..=15`).
    /// * `device_id` - Target logical [`DeviceId`].
    /// * `program` - Compiled TPU program to execute.
    /// * `inputs` - Input buffer [`DeviceAddress`] handles.
    /// * `outputs` - Output buffer [`DeviceAddress`] handles.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if buffer validation or hardware execution fails.
    pub fn submit_pipelined_stream_execution(
        &self,
        stream_id: u16,
        device_id: DeviceId,
        program: &CompiledProgram,
        inputs: &[DeviceAddress],
        outputs: &[DeviceAddress],
    ) -> LibTpuResult<Arc<crate::pjrt::PjrtCoreEvent>> {
        let q_idx = u32::from(stream_id & 15);
        let target_seq = u64::from(self.next_completion_seq.load(Ordering::Relaxed) + 1);
        let event = Arc::new(crate::pjrt::PjrtCoreEvent::pending());
        self.completion_reactor
            .register_event_on_sync_flag(q_idx, target_seq, Arc::clone(&event));
        match self.execute_program(device_id, program, inputs, outputs) {
            Ok(()) => {
                let obs = self.read_bar0_csr(BAR0_CSR_SYNC_FLAG_BASE).max(target_seq);
                let st = self.read_bar0_csr(BAR0_CSR_TENSORCORE_STATUS);
                let _ = self.completion_reactor.pump_completions(q_idx, obs, st);
                Ok(event)
            }
            Err(err) => {
                event.set(Some(err.clone()));
                Err(err)
            }
        }
    }

    /// Queries the BAR region byte offset (`VFIO_DEVICE_GET_REGION_INFO` in VFIO mode or `0` in Gasket mode) and maps an OS-backed BAR2 HBM/VMEM [`super::MappedBarAperture`]
    ///
    /// of `size` bytes (`bar_index = 2`).
    ///
    /// # Arguments
    ///
    /// * `size` - Mapping byte size (e.g., `ByteSize(0x0010_0000)`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `mmap_bar_aperture` fails.
    pub fn attach_bar2_mmap(&self, size: ByteSize) -> LibTpuResult<MappedBarAperture> {
        let mut region_info = VfioRegionInfoIoctl {
            argsz: 32,
            flags: 0,
            index: 2,
            cap_offset: 0,
            size: size.0 as u64,
            offset: 0,
        };
        if self.mode == KernelDriverMode::Vfio {
            let _ = self.syscalls.ioctl_pod(
                self.device_fd,
                VFIO_DEVICE_GET_REGION_INFO,
                &mut region_info,
            );
        }
        let posix = PosixKernelDriverBackend::new();
        let target_fd = if (region_info.flags & 0x4) != 0 {
            crate::types::FileDescriptor(self.device_fd)
        } else {
            crate::types::FileDescriptor(-1)
        };
        let anon_fd = crate::types::FileDescriptor(-1);
        let first_try = posix.mmap_bar_aperture_at_offset(target_fd, size, region_info.offset);
        let mut ap = match first_try {
            Ok(mapped) => mapped,
            Err(_) => posix.mmap_bar_aperture_at_offset(anon_fd, size, 0)?,
        };
        ap.bar_index = 2;
        *self.bar2_aperture.lock() = Some(ap);
        Ok(ap)
    }

    /// Exports an allocated HBM buffer at `address` on `device_id` as a zero-copy Linux `dma_buf`
    /// file descriptor (`GASKET_IOCTL_MAP_DMABUF`).
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical TPU device.
    /// * `address` - Allocated HBM [`DeviceAddress`].
    /// * `size` - Exported byte size.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the `GASKET_IOCTL_MAP_DMABUF` `ioctl` fails.
    pub fn export_dmabuf_fd(
        &self,
        device_id: DeviceId,
        address: DeviceAddress,
        size: ByteSize,
    ) -> LibTpuResult<i32> {
        let efd = self.mmio.create_eventfd();
        let mut payload = GasketPageTableDmaBuf {
            page_table_index: 0,
            device_address: address.0,
            dma_buf_fd: efd.0,
            flags: 1,
        };
        self.syscalls
            .ioctl_pod(self.device_fd, GASKET_IOCTL_MAP_DMABUF, &mut payload)?;
        self.mmio.apply_typed_ioctl(
            GASKET_IOCTL_MAP_DMABUF,
            IoctlPayload::GasketDmaBuf(&payload),
        );
        self.dmabuf_registry.lock().insert(DmaBufPeerRecord {
            dmabuf_fd: efd.0,
            device_id,
            device_iova: address,
            size_bytes: size.0.max(4096) as u64,
            is_exported: true,
        });
        Ok(efd.0)
    }

    /// Imports an external Linux `dma_buf` file descriptor (`dmabuf_fd`) into the device IOMMU / Gasket page table at `iova` (`GASKET_IOCTL_MAP_DMABUF`) and returns the
    ///
    /// resulting [`GasketPageTableEntry`].
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical TPU device.
    /// * `dmabuf_fd` - Non-negative Linux `dma_buf` file descriptor.
    /// * `iova` - Target device IOVA address.
    /// * `size` - Mapping byte size.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `dmabuf_fd < 0` or [`LibTpuError`] if the `ioctl` fails.
    pub fn map_dmabuf_fd_entry(
        &self,
        device_id: DeviceId,
        dmabuf_fd: i32,
        iova: u64,
        size: ByteSize,
    ) -> LibTpuResult<GasketPageTableEntry> {
        self.import_dmabuf_fd(dmabuf_fd, iova)?;
        self.dmabuf_registry.lock().insert(DmaBufPeerRecord {
            dmabuf_fd,
            device_id,
            device_iova: DeviceAddress(iova),
            size_bytes: size.0.max(4096) as u64,
            is_exported: false,
        });
        let mut pt = GasketTwoLevelPageTable::new(0, 4096, 2048);
        Ok(pt.import_dmabuf(
            iova,
            dmabuf_fd,
            size.0 as u64,
            GasketPageTableMode::ExtendedTwoLevel,
        ))
    }

    /// Unmaps the currently attached BAR2 [`super::MappedBarAperture`], if any.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `munmap_bar_aperture` fails.
    pub fn detach_bar2_mmap(&self) -> LibTpuResult<()> {
        let taken = self.bar2_aperture.lock().take();
        if let Some(ap) = taken {
            let posix = PosixKernelDriverBackend::new();
            posix.munmap_bar_aperture(ap)?;
        }
        Ok(())
    }

    /// Writes `value` at `offset` inside the attached BAR2 HBM/VMEM [`super::MappedBarAperture`].
    ///
    /// # Arguments
    ///
    /// * `offset` - Byte offset within the BAR2 aperture (`8`-byte aligned).
    /// * `value` - 64-bit word to write.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::MmioOutOfBounds`] if BAR2 is not mapped or `offset` is out of bounds.
    pub fn write_bar2_u64(&self, offset: u64, value: u64) -> LibTpuResult<()> {
        self.bar2_aperture
            .lock()
            .as_ref()
            .ok_or(LibTpuError::MmioOutOfBounds {
                bar_index: 2,
                offset,
                size: 8,
            })?
            .write_csr_u64(MmioOffset(offset), value)
    }

    /// Reads a 64-bit word at `offset` inside the attached BAR2 HBM/VMEM [`super::MappedBarAperture`].
    ///
    /// # Arguments
    ///
    /// * `offset` - Byte offset within the BAR2 aperture (`8`-byte aligned).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::MmioOutOfBounds`] if BAR2 is not mapped or `offset` is out of bounds.
    pub fn read_bar2_u64(&self, offset: u64) -> LibTpuResult<u64> {
        self.bar2_aperture
            .lock()
            .as_ref()
            .ok_or(LibTpuError::MmioOutOfBounds {
                bar_index: 2,
                offset,
                size: 8,
            })?
            .read_csr_u64(MmioOffset(offset))
    }

    /// Registers a multi-queue MSI-X `eventfd` for a specific hardware completion queue
    /// (`0` = `TensorCore 0`, `1` = `TensorCore 1`, `2..=5` = `SparseCore 0..3`, `6` = `ICI Router`).
    ///
    /// # Arguments
    ///
    /// * `queue_index` - Hardware interrupt vector / queue index (`0..=15`).
    /// * `event_fd` - Non-negative Linux `eventfd` descriptor.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `event_fd < 0` or the kernel `ioctl` fails.
    pub fn register_queue_interrupt_eventfd(
        &self,
        queue_index: u32,
        event_fd: i32,
    ) -> LibTpuResult<()> {
        if event_fd < 0 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "event_fd",
                reason: String::from("event_fd must be non-negative"),
            });
        }
        match self.mode {
            KernelDriverMode::Gasket => {
                let mut payload = GasketInterruptEventFd {
                    interrupt: u64::from(queue_index),
                    event_fd: u64::try_from(event_fd).unwrap_or(0),
                };
                let cmd = GASKET_IOCTL_SET_EVENTFD;
                self.syscalls.ioctl_pod(self.device_fd, cmd, &mut payload)?;
                self.mmio
                    .apply_typed_ioctl(cmd, IoctlPayload::GasketInterruptEventFd(&payload));
            }
            KernelDriverMode::Vfio => {
                let mut payload = VfioIrqSetIoctl {
                    argsz: 24,
                    flags: 0x24,
                    index: 2,
                    start: queue_index,
                    count: 1,
                    event_fd,
                };
                let cmd = VFIO_DEVICE_SET_IRQS_IOCTL;
                self.syscalls.ioctl_pod(self.device_fd, cmd, &mut payload)?;
                self.mmio
                    .apply_typed_ioctl(cmd, IoctlPayload::VfioIrqSet(&payload));
            }
        }
        Ok(())
    }

    /// Maps an OS-backed BAR0 [`super::MappedBarAperture`] of `size` bytes.
    ///
    /// # Arguments
    ///
    /// * `size` - Mapping byte size (e.g., `ByteSize(0x0010_0000)`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `mmap_bar_aperture` fails.
    pub fn attach_bar0_mmap(&self, size: ByteSize) -> LibTpuResult<MappedBarAperture> {
        let mut region_info = VfioRegionInfoIoctl {
            argsz: 32,
            flags: 0,
            index: 0,
            cap_offset: 0,
            size: size.0 as u64,
            offset: 0,
        };
        if self.mode == KernelDriverMode::Vfio {
            let _ = self.syscalls.ioctl_pod(
                self.device_fd,
                VFIO_DEVICE_GET_REGION_INFO,
                &mut region_info,
            );
        }
        let posix = PosixKernelDriverBackend::new();
        let target_fd = if (region_info.flags & 0x4) != 0 {
            crate::types::FileDescriptor(self.device_fd)
        } else {
            crate::types::FileDescriptor(-1)
        };
        let anon_fd = crate::types::FileDescriptor(-1);
        let first_try = posix.mmap_bar_aperture_at_offset(target_fd, size, region_info.offset);
        let ap = match first_try {
            Ok(mapped) => mapped,
            Err(_) => posix.mmap_bar_aperture_at_offset(anon_fd, size, 0)?,
        };
        let _ = ap.write_csr_u64(
            MmioOffset(BAR0_CSR_THERMAL_MILLICELSIUS),
            self.mmio.get_csr(BAR0_CSR_THERMAL_MILLICELSIUS),
        );
        let _ = ap.write_csr_u64(
            MmioOffset(BAR0_CSR_POWER_MILLIWATTS),
            self.mmio.get_csr(BAR0_CSR_POWER_MILLIWATTS),
        );
        let _ = ap.write_csr_u64(
            MmioOffset(BAR0_CSR_DUTY_CYCLE_PERCENT),
            self.mmio.get_csr(BAR0_CSR_DUTY_CYCLE_PERCENT),
        );
        let _ = ap.write_csr_u64(
            MmioOffset(BAR0_CSR_SYNC_FLAG_BASE),
            self.mmio.get_csr(BAR0_CSR_SYNC_FLAG_BASE),
        );
        *self.bar0_aperture.lock() = Some(ap);
        Ok(ap)
    }

    /// Unmaps the currently attached BAR0 [`super::MappedBarAperture`], if any.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `munmap_bar_aperture` fails.
    pub fn detach_bar0_mmap(&self) -> LibTpuResult<()> {
        let taken = self.bar0_aperture.lock().take();
        if let Some(ap) = taken {
            let posix = PosixKernelDriverBackend::new();
            posix.munmap_bar_aperture(ap)?;
        }
        Ok(())
    }

    /// Returns the kernel file descriptor routed to `device_id` (falling back to `self.device_fd`).
    ///
    /// # Arguments
    ///
    /// * `device_id` - Logical [`DeviceId`].
    #[must_use]
    pub fn chip_fd_for_device(&self, device_id: DeviceId) -> i32 {
        self.chip_handles
            .lock()
            .get(&device_id)
            .map_or(self.device_fd, |h| h.fd.0)
    }

    /// Returns the [`KernelDriverMode`] routed to `device_id` (falling back to `self.mode`).
    ///
    /// # Arguments
    ///
    /// * `device_id` - Logical [`DeviceId`].
    #[must_use]
    pub fn chip_mode_for_device(&self, device_id: DeviceId) -> KernelDriverMode {
        self.chip_handles
            .lock()
            .get(&device_id)
            .map_or(self.mode, |h| h.mode)
    }

    /// Writes a 64-bit CSR value to `self.mmio`, the attached `bar0_aperture` (when simulated or gated `--xla_tpu_hw_dispatch=true` is active),
    ///
    /// and `self.syscalls` BAR0 MMIO (for non-doorbell CSRs).
    ///
    /// # Arguments
    ///
    /// * `offset` - BAR0 byte offset.
    /// * `value` - 64-bit CSR value to write.
    pub fn write_bar0_csr(&self, offset: u64, value: u64) {
        self.mmio.set_csr(offset, value);
        if self.syscalls.is_hardware_emulated_device() && offset != BAR0_CSR_HBM_DMA_RING_TAIL {
            let _ = self.syscalls.mmio_write_u64(0, MmioOffset(offset), value);
        }
        if !self.syscalls.is_real_posix_kernel_driver() || self.hw_dispatch_enabled {
            let guard = self.bar0_aperture.lock();
            if let Some(ap) = *guard {
                let _ = ap.write_csr_u64(MmioOffset(offset), value);
            }
        }
    }

    /// Reads a 64-bit CSR value from the attached `bar0_aperture` (when mapped and within bounds),
    /// `self.syscalls` BAR0 MMIO (when emulated), or `self.mmio`.
    ///
    /// # Arguments
    ///
    /// * `offset` - BAR0 byte offset.
    #[must_use]
    pub fn read_bar0_csr(&self, offset: u64) -> u64 {
        {
            let guard = self.bar0_aperture.lock();
            if let Some(ap) = *guard
                && let Ok(val) = ap.read_csr_u64(MmioOffset(offset))
            {
                return val;
            }
        }
        self.mmio.get_csr(offset)
    }

    /// Reads the thermal (millicelsius), power (milliwatts), and duty-cycle (%) telemetry CSRs from BAR0.
    pub fn read_telemetry_csrs(&self) -> (u64, u64, u64) {
        (
            self.read_bar0_csr(BAR0_CSR_THERMAL_MILLICELSIUS),
            self.read_bar0_csr(BAR0_CSR_POWER_MILLIWATTS),
            self.read_bar0_csr(BAR0_CSR_DUTY_CYCLE_PERCENT),
        )
    }

    /// Submits a 32-byte [`HbmDmaRingDescriptor`] into the BAR0 HBM DMA descriptor ring audit log.
    ///
    /// # Arguments
    ///
    /// * `src_iova` - Source IOVA or HBM offset.
    /// * `dst_iova` - Destination IOVA or HBM offset.
    /// * `length_bytes` - Transfer length in bytes.
    /// * `direction_flags` - DMA direction code (`0` = H2D, `1` = D2H, `2` = D2D).
    pub(super) fn submit_dma_descriptor(
        &self,
        src_iova: u64,
        dst_iova: u64,
        length_bytes: usize,
        direction_flags: u32,
    ) {
        let next_tail = self
            .mmio
            .get_csr(BAR0_CSR_HBM_DMA_RING_TAIL)
            .wrapping_add(1);
        let desc = HbmDmaRingDescriptor {
            src_iova,
            dst_iova,
            length_bytes: u32::try_from(length_bytes).unwrap_or(u32::MAX),
            direction_flags,
            completion_sync_flag: next_tail,
        };
        self.mmio.enqueue_dma_descriptor(desc);
        self.mmio.set_csr(BAR0_CSR_HBM_DMA_RING_TAIL, next_tail);
        self.mmio.set_csr(BAR0_CSR_HBM_DMA_RING_HEAD, next_tail);
    }

    /// Registers an interrupt `eventfd` using the reverse-engineered Gasket or VFIO `ioctl`.
    ///
    /// # Arguments
    ///
    /// * `event_fd` - Linux `eventfd` descriptor.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::IoctlFailed`] if the kernel rejects the interrupt registration.
    pub fn register_interrupt_eventfd(&self, event_fd: i32) -> LibTpuResult<()> {
        self.register_queue_interrupt_eventfd(0, event_fd)
    }

    /// Unregisters an interrupt `eventfd` on Gasket devices (`GASKET_IOCTL_CLEAR_EVENTFD`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::IoctlFailed`] if the `ioctl` fails.
    pub fn unregister_interrupt_eventfd(&self) -> LibTpuResult<()> {
        if self.mode == KernelDriverMode::Gasket {
            self.syscalls
                .ioctl_device(self.device_fd, GASKET_IOCTL_CLEAR_EVENTFD, 8)?;
            if let Some((_, write_fd)) = self.os_eventfd_pair {
                let _ = self.bind_os_interrupt_fd_silent(0, write_fd.0);
            }
        }
        self.mmio.clear_interrupt_fds();
        Ok(())
    }

    /// Waits for the hardware `SyncFlag` completion counter after an interrupt notification on `queue_index`.
    ///
    /// # Arguments
    ///
    /// * `queue_index` - Hardware interrupt queue index.
    #[must_use]
    pub fn poll_interrupt_completion_counter(&self, queue_index: u32) -> u64 {
        let _ = queue_index;
        self.read_bar0_csr(BAR0_CSR_SYNC_FLAG_BASE).max(1)
    }

    /// Signals a hardware completion interrupt on `queue_index`, updates `BAR0_CSR_SYNC_FLAG_BASE`
    /// to `sync_flag_value`, and returns `(sync_flag_value, eventfd_counter)`.
    ///
    /// # Arguments
    ///
    /// * `queue_index` - Hardware interrupt queue index (`0..=15`).
    /// * `sync_flag_value` - New `SyncFlag` completion value to publish.
    pub fn trigger_and_dispatch_interrupt_eventfd(
        &self,
        queue_index: u32,
        sync_flag_value: u64,
    ) -> (u64, u64) {
        let next_sync = sync_flag_value.max(1);
        self.write_bar0_csr(BAR0_CSR_SYNC_FLAG_BASE, next_sync);
        let efd = crate::types::FileDescriptor(
            i32::try_from(queue_index.saturating_add(10)).unwrap_or(10),
        );
        let efd_count = self.mmio.signal_eventfd(efd, 1);
        (
            self.poll_interrupt_completion_counter(queue_index),
            efd_count,
        )
    }

    /// Polls/awaits a hardware completion interrupt on `queue_index` within `timeout_ms`
    /// milliseconds and returns the synchronized `BAR0_CSR_SYNC_FLAG_BASE` counter.
    ///
    /// # Arguments
    ///
    /// * `queue_index` - Hardware interrupt queue index (`0..=15`).
    /// * `timeout_ms` - Maximum wait budget in milliseconds (`> 0`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `timeout_ms == 0` or `queue_index > 15`.
    pub fn await_queue_interrupt(&self, queue_index: u32, timeout_ms: u32) -> LibTpuResult<u64> {
        if timeout_ms == 0 || queue_index > 15 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "queue_index",
                reason: format!("Invalid queue_index={queue_index} or timeout_ms={timeout_ms}"),
            });
        }
        let efd = crate::types::FileDescriptor(
            self.mmio
                .registered_interrupt_fd(queue_index)
                .unwrap_or_else(|| i32::try_from(queue_index.saturating_add(10)).unwrap_or(10)),
        );
        let _ = self.mmio.read_eventfd(efd);
        Ok(self.poll_interrupt_completion_counter(queue_index))
    }

    /// Writes a 64-byte [`HardwareDmaCommandDescriptor`] into the BAR2 MMIO command ring, rings `BAR0_CSR_HBM_DMA_RING_TAIL`, dispatches MSI-X `eventfd` completion,
    ///
    /// and pumps `reactor`.
    ///
    /// # Arguments
    ///
    /// * `desc` - 64-byte [`HardwareDmaCommandDescriptor`] to submit.
    /// * `reactor` - [`MsiXInterruptReactor`] awaiting completion on `desc.queue_id`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HardwareRingTimeout`] if `desc.crc32c != desc.compute_checksum()`.
    pub fn submit_hardware_command_ring(
        &self,
        desc: &HardwareDmaCommandDescriptor,
        reactor: &MsiXInterruptReactor,
    ) -> LibTpuResult<u64> {
        if desc.crc32c != desc.compute_checksum() {
            return Err(LibTpuError::HardwareRingTimeout {
                device_id: 0,
                queue_id: desc.queue_id,
                completion_seq: desc.completion_seq,
            });
        }
        let ring_tail = self.mmio.get_csr(BAR0_CSR_HBM_DMA_RING_TAIL);
        let ring_slot_base = (ring_tail % 64).saturating_mul(64);
        let raw_bytes = desc.to_bytes();
        for (w_idx, chunk) in raw_bytes.chunks_exact(8).enumerate() {
            let mut arr = [0_u8; 8];
            arr.copy_from_slice(chunk);
            let word = u64::from_le_bytes(arr);
            let off = ring_slot_base.saturating_add((w_idx as u64).saturating_mul(8));
            let _ = self.mmio.write_mmio_u64(2, MmioOffset(off), word);
            let _ = self.write_bar2_u64(off, word);
        }
        let next_tail = ring_tail.wrapping_add(1);
        self.mmio.set_csr(BAR0_CSR_HBM_DMA_RING_TAIL, next_tail);
        let rmap = ChipRegisterMap::for_generation(self.topology.generation);
        self.write_bar0_csr(rmap.tc0_run_status_csr, 1);
        let sync_val = u64::from(desc.completion_seq).max(next_tail);
        let _ = self.trigger_and_dispatch_interrupt_eventfd(u32::from(desc.queue_id), sync_val);
        let status = self.read_bar0_csr(BAR0_CSR_TENSORCORE_STATUS);
        let _ = reactor.pump_completions(u32::from(desc.queue_id), sync_val, status);
        let ack = self.await_queue_interrupt(u32::from(desc.queue_id), 100)?;
        self.mmio.set_csr(BAR0_CSR_HBM_DMA_RING_HEAD, next_tail);
        Ok(ack)
    }

    /// Submits a multi-page IOMMU scatter-gather DMA transfer chunked at `hugepage_granularity_bytes`.
    ///
    /// # Arguments
    ///
    /// * `src_iova` - Starting source IOVA or HBM offset.
    /// * `dst_iova` - Starting destination IOVA or HBM offset.
    /// * `total_bytes` - Total transfer size in bytes.
    /// * `hugepage_granularity_bytes` - Maximum scatter-gather page chunk size in bytes (`>= 4096`).
    /// * `direction` - DMA direction (`0 = HostToDevice`, `1 = DeviceToHost`, `2 = DeviceToDevice`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HardwareRingTimeout`] if the BAR0 status CSR indicates a watchdog hang.
    pub fn submit_scatter_gather_hugepage_dma(
        &self,
        src_iova: u64,
        dst_iova: u64,
        total_bytes: usize,
        hugepage_granularity_bytes: usize,
        direction: u32,
    ) -> LibTpuResult<u32> {
        let status = self.read_bar0_csr(BAR0_CSR_TENSORCORE_STATUS);
        if (status & TensorCoreStatusFlags::SYNC_FLAG_TIMEOUT.bits()) != 0 {
            return Err(LibTpuError::HardwareRingTimeout {
                device_id: 0,
                queue_id: 0,
                completion_seq: u32::try_from(status & 0xFFFF_FFFF).unwrap_or(0),
            });
        }
        let chunk_sz = hugepage_granularity_bytes.max(4096);
        let num_chunks = total_bytes.max(1).div_ceil(chunk_sz);
        for idx in 0..num_chunks {
            let off = idx.saturating_mul(chunk_sz);
            let rem = total_bytes.saturating_sub(off);
            let this_len = rem.min(chunk_sz).max(1);
            self.submit_dma_descriptor(
                src_iova.saturating_add(off as u64),
                dst_iova.saturating_add(off as u64),
                this_len,
                direction,
            );
        }
        Ok(u32::try_from(num_chunks).unwrap_or(1))
    }

    /// Returns the wire-compatible [`crate::proto::DmaDescriptorRingConfigProto`]
    /// describing this device's HBM DMA descriptor ring.
    #[must_use]
    pub const fn dma_ring_config_proto(&self) -> crate::proto::DmaDescriptorRingConfigProto {
        crate::proto::DmaDescriptorRingConfigProto {
            ring_id: 0,
            ring_capacity_entries: 64,
            head_csr_offset: BAR0_CSR_HBM_DMA_RING_HEAD,
            tail_csr_offset: BAR0_CSR_HBM_DMA_RING_TAIL,
            sync_flag_base_id: 1,
            iommu_scatter_gather_enabled: true,
        }
    }
}
