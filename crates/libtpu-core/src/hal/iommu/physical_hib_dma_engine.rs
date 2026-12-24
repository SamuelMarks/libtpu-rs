//! [`PhysicalHibDmaEngine`] multi-channel HIB hardware DMA ring and IOMMU range mapper.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Maps `[host_vaddr, host_vaddr + size)` at `iova` into either `VFIO` (`VFIO_IOMMU_MAP_DMA_IOCTL`)
/// or `Gasket` (`GASKET_IOCTL_MAP_BUFFER`).
///
/// # Arguments
///
/// * `syscalls` - Active [`SyscallProvider`] issuing kernel `ioctl`s.
/// * `driver_mode` - [`super::KernelDriverMode`] (`Vfio` or `Gasket`).
/// * `iommu_fd` - Open VFIO container or Gasket `/dev/accel*` descriptor.
/// * `iova` - Target page-aligned [`crate::types::HardwareIova`].
/// * `host_vaddr` - Page-aligned host virtual address to map.
/// * `size` - Page-aligned mapping length in bytes.
pub(super) fn iommu_map_range(
    syscalls: &dyn SyscallProvider,
    driver_mode: KernelDriverMode,
    iommu_fd: i32,
    iova: crate::types::HardwareIova,
    host_vaddr: u64,
    size: ByteSize,
) -> LibTpuResult<()> {
    match driver_mode {
        KernelDriverMode::Vfio => {
            let mut req = VfioDmaMapIoctl {
                argsz: 32,
                flags: (VfioDmaMapFlags::READ | VfioDmaMapFlags::WRITE).bits(),
                vaddr: host_vaddr,
                iova: iova.0,
                size: size.0 as u64,
            };
            let _ = syscalls.ioctl_bytes(
                iommu_fd,
                VFIO_IOMMU_MAP_DMA_IOCTL,
                bytemuck::bytes_of_mut(&mut req),
            )?;
        }
        KernelDriverMode::Gasket => {
            let mut req = GasketPageTableIoctl {
                page_table_index: 0,
                size: size.0 as u64,
                host_address: host_vaddr,
                device_address: iova.0,
            };
            let _ = syscalls.ioctl_bytes(
                iommu_fd,
                GASKET_IOCTL_MAP_BUFFER,
                bytemuck::bytes_of_mut(&mut req),
            )?;
        }
    }
    Ok(())
}

/// Unmaps `[iova, iova + size)` from either `VFIO` (`VFIO_IOMMU_UNMAP_DMA_IOCTL`) or `Gasket` (`GASKET_IOCTL_UNMAP_BUFFER`).
///
/// # Arguments
///
/// * `syscalls` - Active [`SyscallProvider`] issuing kernel `ioctl`s.
/// * `driver_mode` - [`super::KernelDriverMode`] (`Vfio` or `Gasket`).
/// * `iommu_fd` - Open VFIO container or Gasket `/dev/accel*` descriptor.
/// * `iova` - Mapped [`crate::types::HardwareIova`] to unmap.
/// * `host_vaddr` - Host virtual address originally mapped at `iova`.
/// * `size` - Mapped byte span to unmap.
pub(super) fn iommu_unmap_range(
    syscalls: &dyn SyscallProvider,
    driver_mode: KernelDriverMode,
    iommu_fd: i32,
    iova: crate::types::HardwareIova,
    host_vaddr: u64,
    size: ByteSize,
) -> LibTpuResult<()> {
    match driver_mode {
        KernelDriverMode::Vfio => {
            let mut req = VfioDmaUnmapIoctl {
                argsz: 24,
                flags: 0,
                iova: iova.0,
                size: size.0 as u64,
            };
            let _ = syscalls.ioctl_bytes(
                iommu_fd,
                VFIO_IOMMU_UNMAP_DMA_IOCTL,
                bytemuck::bytes_of_mut(&mut req),
            )?;
        }
        KernelDriverMode::Gasket => {
            let mut req = GasketPageTableIoctl {
                page_table_index: 0,
                size: size.0 as u64,
                host_address: host_vaddr,
                device_address: iova.0,
            };
            let _ = syscalls.ioctl_bytes(
                iommu_fd,
                GASKET_IOCTL_UNMAP_BUFFER,
                bytemuck::bytes_of_mut(&mut req),
            )?;
        }
    }
    Ok(())
}

impl PhysicalHibDmaEngine {
    /// Initializes a [`PhysicalHibDmaEngine`],
    ///
    /// pre-allocating the 64-byte HIB descriptor ring and `config.partition_count` NUMA-bound (`MPOL_BIND`) hugepage staging partitions and pinning all of them into the chip IOMMU (`VFIO_IOMMU_MAP_DMA` or `GASKET_IOCTL_MAP_BUFFER`).
    ///
    /// # Arguments
    ///
    /// * `syscalls` - Shared [`SyscallProvider`].
    /// * `mmio_transport` - Physical BAR MMIO transport ([`super::syscall::PhysicalMmioTransport`] or replay).
    /// * `reactor` - Shared [`super::linux::MsiXInterruptReactor`] resolving `PJRT_Event` callbacks.
    /// * `config` - [`HibDmaStagingConfig`] parameters.
    /// * `hbm_partition` - Validated [`super::chip_config::PhysicalHbmCorePartition`] for bounds enforcement.
    /// * `direct_bar_aperture` - Optional writable BAR2/BAR4 physical memory aperture.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `partition_count == 0`, `ring_capacity_descriptors` is not a power
    /// of two `>= 4`, anonymous hugepage allocation fails, or any kernel IOMMU mapping `ioctl` fails
    /// (cleaning up all partial mappings before returning).
    #[allow(clippy::too_many_lines)]
    pub fn attach(
        syscalls: std::sync::Arc<dyn SyscallProvider>,
        mmio_transport: std::sync::Arc<dyn SiliconMmioTransport>,
        reactor: std::sync::Arc<MsiXInterruptReactor>,
        config: HibDmaStagingConfig,
        hbm_partition: PhysicalHbmCorePartition,
        direct_bar_aperture: Option<MappedBarAperture>,
    ) -> LibTpuResult<Self> {
        if config.partition_count == 0 || config.partition_count > 64 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "partition_count",
                reason: format!(
                    "HibDmaStagingConfig.partition_count ({}) must be in 1..=64",
                    config.partition_count
                ),
            });
        }
        if config.ring_capacity_descriptors < 4
            || !config.ring_capacity_descriptors.is_power_of_two()
        {
            return Err(LibTpuError::InvalidArgument {
                parameter: "ring_capacity_descriptors",
                reason: format!(
                    "ring_capacity_descriptors ({}) must be a power of two >= 4",
                    config.ring_capacity_descriptors
                ),
            });
        }

        let ring_bytes = (config.ring_capacity_descriptors as usize)
            .saturating_mul(64)
            .max(4096);
        let ring_buffer = PinnedDmaBuffer::allocate(ring_bytes)?;
        let per_part_raw =
            (config.premapped_buffer_size.0 / (config.partition_count as usize)).max(4096);
        let mut raw_part_buffers: Vec<PinnedDmaBuffer> =
            Vec::with_capacity(config.partition_count as usize);
        for _ in 0..config.partition_count {
            raw_part_buffers.push(PinnedDmaBuffer::allocate(per_part_raw)?);
        }

        iommu_map_range(
            syscalls.as_ref(),
            config.driver_mode,
            config.iommu_fd,
            config.ring_base_iova,
            ring_buffer.host_vaddr(),
            ByteSize(ring_buffer.capacity()),
        )?;

        let mut staging_partitions: Vec<HibPinnedStagingPartition> =
            Vec::with_capacity(config.partition_count as usize);
        let mut cur_iova = config.base_staging_iova.0;
        let mask = NumaNodeMask::from_node_id(config.numa_node);

        for (part_idx, buf) in (0..config.partition_count).zip(raw_part_buffers) {
            let numa_bound = if mask.as_u64() != 0 {
                syscalls
                    .bind_numa_memory_node(
                        buf.host_vaddr(),
                        buf.capacity(),
                        NumaMemoryPolicyKind::StrictBindChipNode,
                        mask,
                    )
                    .is_ok()
            } else {
                false
            };
            let part_iova = crate::types::HardwareIova(cur_iova);
            let mapped_sz = ByteSize(buf.capacity());
            if let Err(err) = iommu_map_range(
                syscalls.as_ref(),
                config.driver_mode,
                config.iommu_fd,
                part_iova,
                buf.host_vaddr(),
                mapped_sz,
            ) {
                Self::rollback_partial_attach(
                    syscalls.as_ref(),
                    &config,
                    &ring_buffer,
                    &staging_partitions,
                );
                return Err(err);
            }
            cur_iova = cur_iova.saturating_add(mapped_sz.0 as u64);
            staging_partitions.push(HibPinnedStagingPartition {
                partition_index: part_idx,
                iova: part_iova,
                mapped_bytes: mapped_sz,
                numa_bound,
                buffer: buf,
            });
        }

        let valid_direct_ap =
            direct_bar_aperture.filter(|ap| ap.writable && ap.base_vaddr != 0 && ap.size.0 > 0);
        let dyn_start = config.dynamic_zero_copy_base_iova.0.max(cur_iova);
        Ok(Self {
            syscalls,
            mmio_transport,
            reactor,
            config,
            hbm_partition,
            ring_buffer,
            staging_partitions,
            ring_head: crate::types::HibRingHead(0),
            ring_tail: crate::types::HibRingTail(0),
            next_partition_cursor: 0,
            next_sync_flag: 1,
            next_dynamic_iova: dyn_start,
            active_zero_copy_pins: BTreeMap::new(),
            direct_bar_aperture: valid_direct_ap,
            loopback_pages: BTreeMap::new(),
            torn_down: false,
        })
    }

    /// Rolls back already-mapped ring and staging partitions if `attach` fails partway through.
    ///
    /// # Arguments
    ///
    /// * `syscalls` - Active [`SyscallProvider`] issuing kernel unmap `ioctl`s.
    /// * `config` - [`HibDmaStagingConfig`] holding `driver_mode`, `iommu_fd`, and `ring_base_iova`.
    /// * `ring_buffer` - Mapped HIB submission descriptor ring buffer.
    /// * `partitions` - Slice of already-mapped [`HibPinnedStagingPartition`] entries to unmap.
    pub(super) fn rollback_partial_attach(
        syscalls: &dyn SyscallProvider,
        config: &HibDmaStagingConfig,
        ring_buffer: &PinnedDmaBuffer,
        partitions: &[HibPinnedStagingPartition],
    ) {
        for part in partitions {
            let _ = iommu_unmap_range(
                syscalls,
                config.driver_mode,
                config.iommu_fd,
                part.iova,
                part.buffer.host_vaddr(),
                part.mapped_bytes,
            );
        }
        let _ = iommu_unmap_range(
            syscalls,
            config.driver_mode,
            config.iommu_fd,
            config.ring_base_iova,
            ring_buffer.host_vaddr(),
            ByteSize(ring_buffer.capacity()),
        );
    }

    /// Dynamically pins an external `4 KiB`-page-aligned host buffer (`host_vaddr`,
    ///
    /// `size_bytes`) directly into the chip IOMMU (`VFIO_IOMMU_MAP_DMA` / `GASKET_IOCTL_MAP_BUFFER`) for zero-copy large transfers (`>= TPU_PREMAPPED_BUFFER_TRANSFER_THRESHOLD_BYTES`) and `PJRT_HostMemoryAllocator_Extension` allocations.
    ///
    /// # Arguments
    ///
    /// * `host_vaddr` - `4096`-byte-aligned host virtual address.
    /// * `size_bytes` - Positive `4096`-byte-aligned mapping length.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if unaligned or zero-sized, or [`LibTpuError`] if
    /// the kernel IOMMU map `ioctl` fails.
    pub fn pin_zero_copy_host_buffer(
        &mut self,
        host_vaddr: u64,
        size_bytes: ByteSize,
    ) -> LibTpuResult<crate::types::HardwareIova> {
        if size_bytes.0 == 0 || (host_vaddr & 0xFFF) != 0 || (size_bytes.0 & 0xFFF) != 0 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "pin_zero_copy_host_buffer",
                reason: format!(
                    "Zero-copy IOMMU pin requires non-zero 4 KiB-aligned host_vaddr={host_vaddr:#x}, size={}",
                    size_bytes.0
                ),
            });
        }
        // Never overlap the x86-64 `0xFE00_0000..0xFFFF_FFFF` IOAPIC / MSI-X interrupt IOVA hole
        // reserved by Linux `vfio_iommu_type1` (`Intel VT-d` / `AMD-Vi`).
        if self.next_dynamic_iova < 0x0001_0000_0000
            && self.next_dynamic_iova.saturating_add(size_bytes.0 as u64) > 0xFE00_0000
        {
            self.next_dynamic_iova = 0x0001_0000_0000;
        }
        let iova = crate::types::HardwareIova(self.next_dynamic_iova);
        iommu_map_range(
            self.syscalls.as_ref(),
            self.config.driver_mode,
            self.config.iommu_fd,
            iova,
            host_vaddr,
            size_bytes,
        )?;
        self.next_dynamic_iova = self.next_dynamic_iova.saturating_add(size_bytes.0 as u64);
        self.active_zero_copy_pins.insert(iova, size_bytes);
        Ok(iova)
    }

    /// Unpins a dynamically mapped zero-copy [`crate::types::HardwareIova`] previously returned by
    /// [`Self::pin_zero_copy_host_buffer`].
    ///
    /// # Arguments
    ///
    /// * `iova` - Starting [`crate::types::HardwareIova`] to unmap.
    /// * `host_vaddr` - Host virtual address passed to [`Self::pin_zero_copy_host_buffer`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `iova` is not tracked, or [`LibTpuError`] if
    /// the kernel IOMMU unmap `ioctl` fails.
    pub fn unpin_zero_copy_host_buffer(
        &mut self,
        iova: crate::types::HardwareIova,
        host_vaddr: u64,
    ) -> LibTpuResult<ByteSize> {
        let Some(sz) = self.active_zero_copy_pins.remove(&iova) else {
            return Err(LibTpuError::InvalidArgument {
                parameter: "iova",
                reason: format!("Dynamic zero-copy IOVA {iova} is not active"),
            });
        };
        iommu_unmap_range(
            self.syscalls.as_ref(),
            self.config.driver_mode,
            self.config.iommu_fd,
            iova,
            host_vaddr,
            sz,
        )?;
        if self.active_zero_copy_pins.is_empty() {
            let min_dyn = self
                .staging_partitions
                .last()
                .map_or(0, |p| p.iova.0.saturating_add(p.mapped_bytes.0 as u64));
            self.next_dynamic_iova = self.config.dynamic_zero_copy_base_iova.0.max(min_dyn);
        }
        Ok(sz)
    }

    /// Returns the number of currently active dynamic zero-copy IOMMU mappings.
    #[must_use]
    pub fn active_zero_copy_pin_count(&self) -> usize {
        self.active_zero_copy_pins.len()
    }

    /// Writes `desc.hardware_words` into the current producer slot of `self.ring_buffer`,
    ///
    /// rings [`BAR0_HIB_DMA_RING_TAIL_DOORBELL_OFFSET`] via [`super::syscall::SiliconMmioTransport::write_doorbell_u64`], awaits completion on `config.completion_eventfd` without busy-spinning, checks [`BAR0_HIB_DMA_RING_STATUS_OFFSET`], and pumps `self.reactor`.
    ///
    /// # Arguments
    ///
    /// * `desc` - [`EncodedHibDmaHardwareDescriptor`] to enqueue into the 64-byte producer slot.
    /// * `event` - Asynchronous [`crate::pjrt::PjrtCoreEvent`] resolved upon completion or fault.
    pub(super) fn submit_descriptor_and_await(
        &mut self,
        desc: &EncodedHibDmaHardwareDescriptor,
        event: &std::sync::Arc<crate::pjrt::PjrtCoreEvent>,
    ) -> LibTpuResult<()> {
        let cap = self.config.ring_capacity_descriptors;
        #[allow(clippy::cast_possible_truncation)]
        let slot_idx = (self.ring_tail.0 % u64::from(cap)) as usize;
        let byte_off = slot_idx * 64;
        let raw_bytes: &[u8] = bytemuck::cast_slice(&desc.hardware_words);
        self.ring_buffer
            .as_mut_slice()
            .get_mut(byte_off..byte_off + 64)
            .into_iter()
            .for_each(|slot_slice| slot_slice.copy_from_slice(raw_bytes));
        self.ring_tail = crate::types::HibRingTail(self.ring_tail.0.wrapping_add(1));

        if self.config.ring_mmio_doorbell_enabled {
            self.mmio_transport.write_doorbell_u64(
                0,
                crate::types::MmioOffset(BAR0_HIB_DMA_RING_TAIL_DOORBELL_OFFSET),
                self.ring_tail.0,
            )?;
        }

        if let Some(sig_fd) = self.config.loopback_signal_eventfd {
            PosixKernelDriverBackend::new().signal_eventfd(sig_fd, 1)?;
        }
        if let Some(wait_fd) = self.config.completion_eventfd {
            if let Err(wait_err) = self
                .syscalls
                .wait_for_interrupt_eventfd(wait_fd, self.config.completion_timeout_ms)
            {
                let err = LibTpuError::physical_hbm_dma_engine_error(
                    self.config.device_id.0,
                    u32::from(self.config.queue_index.0),
                    String::from(desc.direction.as_str()),
                    desc.source_addr,
                    desc.dest_addr,
                    0x01,
                    format!(
                        "Timed out awaiting MSI-X eventfd completion on {}: {wait_err}",
                        wait_fd.0
                    ),
                );
                event.set(Some(err.clone()));
                return Err(err);
            }
        }

        if self.config.ring_mmio_doorbell_enabled {
            let status_word = self.mmio_transport.read_completion_status_u64(
                0,
                crate::types::MmioOffset(BAR0_HIB_DMA_RING_STATUS_OFFSET),
            )?;
            if status_word != u64::MAX && (status_word & HIB_DMA_STATUS_FAULT_MASK) != 0 {
                let err = LibTpuError::physical_hbm_dma_engine_error(
                    self.config.device_id.0,
                    u32::from(self.config.queue_index.0),
                    String::from(desc.direction.as_str()),
                    desc.source_addr,
                    desc.dest_addr,
                    status_word,
                    format!(
                        "HIB DMA status CSR latched IOVA page-fault / descriptor error ({status_word:#x})"
                    ),
                );
                event.set(Some(err.clone()));
                return Err(err);
            }
        }

        self.ring_head = crate::types::HibRingHead(self.ring_tail.0);
        let _ = self.reactor.pump_completions(
            u32::from(self.config.queue_index.0),
            desc.completion_sync_flag,
            0,
        );
        Ok(())
    }

    /// Mirrors `src` into either `self.direct_bar_aperture` (when within the mapped BAR HBM/SRAM window,
    /// using 64-byte write-combining non-temporal SIMD bursts) or `64 KiB` loopback pages when
    /// `loopback_signal_eventfd` is active.
    ///
    /// # Arguments
    ///
    /// * `dst_hbm` - Destination physical HBM byte address.
    /// * `src` - Source payload byte slice to mirror.
    pub(super) fn mirror_hbm_write(&mut self, dst_hbm: u64, src: &[u8]) {
        let rel = dst_hbm.saturating_sub(self.hbm_partition.physical_base.0);
        if let Some(ap) = self.direct_bar_aperture
            && rel.saturating_add(src.len() as u64) <= (ap.size.0 as u64)
        {
            #[allow(clippy::cast_possible_truncation)]
            let rel_usize = rel as usize;
            // SAFETY: `rel + src.len() <= ap.size.0` inside validated writable `ap.base_vaddr`.
            let dst_bar = unsafe {
                std::slice::from_raw_parts_mut((ap.base_vaddr + rel_usize) as *mut u8, src.len())
            };
            emulator::simd_microkernels::stream_copy_bytes_chunk(src, dst_bar);
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            return;
        }
        if self.config.loopback_signal_eventfd.is_some() {
            const PAGE: u64 = 65_536;
            let mut written = 0_usize;
            while written < src.len() {
                let cur_addr = dst_hbm + (written as u64);
                let page_base = cur_addr & !(PAGE - 1);
                let page_off = usize::try_from(cur_addr - page_base).unwrap_or(0);
                let chunk = (src.len() - written).min(65_536 - page_off);
                let page = self
                    .loopback_pages
                    .entry(page_base)
                    .or_insert_with(|| vec![0_u8; 65_536]);
                page.get_mut(page_off..page_off + chunk)
                    .into_iter()
                    .zip(src.get(written..written + chunk))
                    .for_each(|(dst_s, src_s)| dst_s.copy_from_slice(src_s));
                written += chunk;
            }
        }
    }

    /// Reads `dst.len()` bytes from either `self.direct_bar_aperture` or `self.loopback_pages` into `dst`.
    ///
    /// # Arguments
    ///
    /// * `src_hbm` - Source physical HBM byte address.
    /// * `dst` - Mutable destination byte buffer.
    pub(super) fn mirror_hbm_read(&self, src_hbm: u64, dst: &mut [u8]) {
        let rel = src_hbm.saturating_sub(self.hbm_partition.physical_base.0);
        if let Some(ap) = self.direct_bar_aperture
            && rel.saturating_add(dst.len() as u64) <= (ap.size.0 as u64)
        {
            #[allow(clippy::cast_possible_truncation)]
            let rel_usize = rel as usize;
            std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
            // SAFETY: `rel + dst.len() <= ap.size.0` inside validated mapped `ap.base_vaddr`.
            let src_bar = unsafe {
                std::slice::from_raw_parts((ap.base_vaddr + rel_usize) as *const u8, dst.len())
            };
            dst.copy_from_slice(src_bar);
            return;
        }
        if self.config.loopback_signal_eventfd.is_some() {
            const PAGE: u64 = 65_536;
            let mut copied = 0_usize;
            while copied < dst.len() {
                let cur_addr = src_hbm + (copied as u64);
                let page_base = cur_addr & !(PAGE - 1);
                let page_off = usize::try_from(cur_addr - page_base).unwrap_or(0);
                let chunk = (dst.len() - copied).min(65_536 - page_off);
                let page_slice_opt = self
                    .loopback_pages
                    .get(&page_base)
                    .and_then(|page| page.get(page_off..page_off + chunk));
                dst.get_mut(copied..copied + chunk)
                    .into_iter()
                    .for_each(|dst_s| match page_slice_opt {
                        Some(src_s) => dst_s.copy_from_slice(src_s),
                        None => dst_s.fill(0),
                    });
                copied += chunk;
            }
        }
    }

    /// Streams `payload` into physical HBM at `dst_hbm_addr` using double-buffered ping-pong
    /// [`crate::types::GasketAttWindowSlot`] (`PingWindow0` / `PongWindow1`) `GASKET_IOCTL_MAP_BUFFER`
    /// windows (`<= 256 MiB` per half-window on `tpu_v4.ko`'s `512 MiB` simple ATT), overlapping
    /// kernel page-pinning of window `i + 1` with HIB DMA draining of window `i`.
    ///
    /// # Arguments
    ///
    /// * `payload` - `4`-byte-aligned host payload bytes.
    /// * `dst_hbm_addr` - Destination [`crate::types::PhysicalHbmAddr`].
    /// * `window_cap_bytes` - Per-slot ATT half-window capacity (`4 KiB`-aligned, e.g. `256 MiB`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if payload length/window alignment is invalid, IOMMU pinning fails,
    /// or HIB DMA completion faults.
    #[allow(clippy::too_many_lines)]
    pub fn submit_h2d_double_buffered_gasket_att(
        &mut self,
        payload: &[u8],
        dst_hbm_addr: crate::types::PhysicalHbmAddr,
        window_cap_bytes: usize,
    ) -> LibTpuResult<(PhysicalHibDmaTransferReport, u32)> {
        let win_cap = (window_cap_bytes.max(4096)) & !0xFFF_usize;
        if payload.is_empty() || (payload.len() & 3) != 0 {
            return Err(LibTpuError::physical_hbm_dma_engine_error(
                self.config.device_id.0,
                u32::from(self.config.queue_index.0),
                String::from("H2D"),
                0,
                dst_hbm_addr.0,
                0x04,
                format!(
                    "Double-buffered Gasket ATT H2D payload ({}) must be non-zero and 4-byte aligned",
                    payload.len()
                ),
            ));
        }

        let event = std::sync::Arc::new(crate::pjrt::PjrtCoreEvent::pending());
        let mut slot0_buf = PinnedDmaBuffer::allocate(payload.len().min(win_cap))?;
        let mut slot1_buf = PinnedDmaBuffer::allocate(payload.len().min(win_cap))?;
        let mask = NumaNodeMask::from_node_id(self.config.numa_node);
        if mask.as_u64() != 0 {
            for b in [&slot0_buf, &slot1_buf] {
                let _ = self.syscalls.bind_numa_memory_node(
                    b.host_vaddr(),
                    b.capacity(),
                    NumaMemoryPolicyKind::StrictBindChipNode,
                    mask,
                );
            }
        }

        let mut slot = crate::types::GasketAttWindowSlot::PingWindow0;
        let mut cursor = 0_usize;
        let mut descriptors_submitted = 0_u32;
        let mut overlapped_windows = 0_u32;
        let mut last_sync = self.next_sync_flag;

        let first_len = payload.len().min(win_cap);
        payload
            .get(..first_len)
            .zip(slot0_buf.as_mut_slice().get_mut(..first_len))
            .into_iter()
            .for_each(|(src_first, dst_first)| {
                emulator::simd_microkernels::stream_copy_bytes_chunk(src_first, dst_first);
            });
        let mut active_pin: (crate::types::HardwareIova, u64) = (
            self.pin_zero_copy_host_buffer(slot0_buf.host_vaddr(), ByteSize(slot0_buf.capacity()))?,
            slot0_buf.host_vaddr(),
        );

        while cursor < payload.len() {
            let chunk_len = (payload.len() - cursor).min(win_cap);
            let next_cursor = cursor + chunk_len;
            let (cur_iova, cur_vaddr) = active_pin;

            // Pre-stage and pre-pin next window `i + 1` in the alternate ping-pong ATT half-window
            // before draining window `i` so kernel `GASKET_IOCTL_MAP_BUFFER` overlaps DMA drain!
            let next_pin = if next_cursor < payload.len() {
                let next_slot = slot.toggled();
                let next_len = (payload.len() - next_cursor).min(win_cap);
                let next_buf = if next_slot == crate::types::GasketAttWindowSlot::PingWindow0 {
                    &mut slot0_buf
                } else {
                    &mut slot1_buf
                };
                payload
                    .get(next_cursor..next_cursor + next_len)
                    .zip(next_buf.as_mut_slice().get_mut(..next_len))
                    .into_iter()
                    .for_each(|(s_nxt, d_nxt)| {
                        emulator::simd_microkernels::stream_copy_bytes_chunk(s_nxt, d_nxt);
                    });
                match self
                    .pin_zero_copy_host_buffer(next_buf.host_vaddr(), ByteSize(next_buf.capacity()))
                {
                    Ok(n_iova) => {
                        overlapped_windows = overlapped_windows.saturating_add(1);
                        Some((n_iova, next_buf.host_vaddr()))
                    }
                    Err(pin_err) => {
                        let _ = self.unpin_zero_copy_host_buffer(cur_iova, cur_vaddr);
                        return Err(pin_err);
                    }
                }
            } else {
                None
            };

            let is_final = next_cursor >= payload.len();
            let sync_val = self.next_sync_flag;
            self.next_sync_flag = self.next_sync_flag.saturating_add(1);
            last_sync = sync_val;
            if is_final {
                self.reactor.register_event_on_sync_flag(
                    u32::from(self.config.queue_index.0),
                    sync_val,
                    std::sync::Arc::clone(&event),
                );
            }
            let hbm_dst = dst_hbm_addr.0.saturating_add(cursor as u64);
            let desc = match EncodedHibDmaHardwareDescriptor::encode(
                self.config.device_id,
                self.config.queue_index,
                self.config.generation,
                HibDmaTransferDirection::HostToDevice,
                cur_iova.0,
                hbm_dst,
                chunk_len as u64,
                sync_val,
                None,
                Some(&self.hbm_partition),
            ) {
                Ok(d) => d,
                Err(err) => {
                    let _ = self.unpin_zero_copy_host_buffer(cur_iova, cur_vaddr);
                    if let Some((ni, nv)) = next_pin {
                        let _ = self.unpin_zero_copy_host_buffer(ni, nv);
                    }
                    event.set(Some(err.clone()));
                    return Err(err);
                }
            };
            payload
                .get(cursor..cursor + chunk_len)
                .into_iter()
                .for_each(|src_s| self.mirror_hbm_write(hbm_dst, src_s));
            let submit_res = self.submit_descriptor_and_await(&desc, &event);
            let _ = self.unpin_zero_copy_host_buffer(cur_iova, cur_vaddr);
            if let Err(err) = submit_res {
                if let Some((ni, nv)) = next_pin {
                    let _ = self.unpin_zero_copy_host_buffer(ni, nv);
                }
                return Err(err);
            }
            descriptors_submitted = descriptors_submitted.saturating_add(1);
            active_pin = next_pin.unwrap_or(active_pin);
            slot = slot.toggled();
            cursor = next_cursor;
        }

        Ok((
            PhysicalHibDmaTransferReport {
                direction: HibDmaTransferDirection::HostToDevice,
                bytes_transferred: payload.len() as u64,
                descriptors_submitted,
                used_zero_copy_dynamic_pin: true,
                final_ring_tail: self.ring_tail,
                completion_sync_flag: last_sync,
                completion_event: event,
            },
            overlapped_windows,
        ))
    }

    /// Uploads `host_bytes` to physical on-package HBM at `dst_hbm_addr` (`PJRT_Client_BufferFromHostBuffer` & `CopyToDeviceStream`),
    ///
    /// applying `layout_policy` (`(8, 128)` / `(16, 256)` + sub-byte packing), using either NUMA-pinned staging partitions or dynamic zero-copy IOMMU pinning when `payload >= transfer_threshold_bytes`, ringing the HIB doorbell, awaiting MSI-X `eventfd`, and resolving the returned [`crate::pjrt::PjrtCoreEvent`].
    ///
    /// # Arguments
    ///
    /// * `host_bytes` - Source host tensor byte slice.
    /// * `dst_hbm_addr` - Destination [`crate::types::PhysicalHbmAddr`].
    /// * `layout_policy` - [`HibDmaHostLayoutPolicy`] host-to-HBM tiling transformation.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] on layout mismatch, HBM out-of-bounds, IOMMU error, DMA status fault, or `eventfd` timeout.
    #[allow(clippy::too_many_lines)]
    pub fn submit_h2d(
        &mut self,
        host_bytes: &[u8],
        dst_hbm_addr: crate::types::PhysicalHbmAddr,
        layout_policy: &HibDmaHostLayoutPolicy,
    ) -> LibTpuResult<PhysicalHibDmaTransferReport> {
        let transformed_owned: Option<Vec<u8>> = match layout_policy {
            HibDmaHostLayoutPolicy::ContiguousRaw => None,
            HibDmaHostLayoutPolicy::RowMajorToTpuTiled8x128(shape) => {
                Some(shape.linearize_to_tpu_tiles(host_bytes)?)
            }
            HibDmaHostLayoutPolicy::RowMajorToTrilliumTiled16x256 {
                rows,
                cols,
                elem_bytes,
            } => Some(tile_row_major_to_16x256(
                host_bytes,
                *rows,
                *cols,
                *elem_bytes,
            )?),
        };
        let payload: &[u8] = transformed_owned.as_deref().unwrap_or(host_bytes);
        if payload.is_empty() || (payload.len() & 3) != 0 {
            return Err(LibTpuError::physical_hbm_dma_engine_error(
                self.config.device_id.0,
                u32::from(self.config.queue_index.0),
                String::from("H2D"),
                0,
                dst_hbm_addr.0,
                0x04,
                format!(
                    "H2D payload length ({}) must be non-zero and 4-byte aligned",
                    payload.len()
                ),
            ));
        }

        let event = std::sync::Arc::new(crate::pjrt::PjrtCoreEvent::pending());
        let mut descriptors_submitted = 0_u32;

        // Double-buffered `256 MiB` `GasketAttWindowSlot` (`PingWindow0`/`PongWindow1`) overlap on `tpu_v4.ko`
        if self.config.driver_mode == KernelDriverMode::Gasket && payload.len() > 268_435_456 {
            let (rep, _) =
                self.submit_h2d_double_buffered_gasket_att(payload, dst_hbm_addr, 268_435_456)?;
            return Ok(rep);
        }

        // Dynamic zero-copy IOMMU pinning fast-path when `payload.len() >= transfer_threshold_bytes`
        if payload.len() >= self.config.transfer_threshold_bytes.0 {
            let mut zc_buf = PinnedDmaBuffer::allocate(payload.len())?;
            let mask = NumaNodeMask::from_node_id(self.config.numa_node);
            if mask.as_u64() != 0 {
                let _ = self.syscalls.bind_numa_memory_node(
                    zc_buf.host_vaddr(),
                    zc_buf.capacity(),
                    NumaMemoryPolicyKind::StrictBindChipNode,
                    mask,
                );
            }
            zc_buf
                .as_mut_slice()
                .get_mut(..payload.len())
                .into_iter()
                .for_each(|dst_s| vm::copy_bytes_parallel_fast(payload, dst_s));
            let zc_iova =
                self.pin_zero_copy_host_buffer(zc_buf.host_vaddr(), ByteSize(zc_buf.capacity()))?;
            let sync_val = self.next_sync_flag;
            self.next_sync_flag = self.next_sync_flag.saturating_add(1);
            self.reactor.register_event_on_sync_flag(
                u32::from(self.config.queue_index.0),
                sync_val,
                std::sync::Arc::clone(&event),
            );
            let desc_res = EncodedHibDmaHardwareDescriptor::encode(
                self.config.device_id,
                self.config.queue_index,
                self.config.generation,
                HibDmaTransferDirection::HostToDevice,
                zc_iova.0,
                dst_hbm_addr.0,
                payload.len() as u64,
                sync_val,
                None,
                Some(&self.hbm_partition),
            );
            let desc = match desc_res {
                Ok(d) => d,
                Err(err) => {
                    let _ = self.unpin_zero_copy_host_buffer(zc_iova, zc_buf.host_vaddr());
                    event.set(Some(err.clone()));
                    return Err(err);
                }
            };
            self.mirror_hbm_write(dst_hbm_addr.0, payload);
            let submit_res = self.submit_descriptor_and_await(&desc, &event);
            let unpin_res = self.unpin_zero_copy_host_buffer(zc_iova, zc_buf.host_vaddr());
            submit_res?;
            let _ = unpin_res?;
            return Ok(PhysicalHibDmaTransferReport {
                direction: HibDmaTransferDirection::HostToDevice,
                bytes_transferred: payload.len() as u64,
                descriptors_submitted: 1,
                used_zero_copy_dynamic_pin: true,
                final_ring_tail: self.ring_tail,
                completion_sync_flag: sync_val,
                completion_event: event,
            });
        }

        // Striped NUMA-pinned hugepage staging partition path
        let mut cursor = 0_usize;
        let mut last_sync = self.next_sync_flag;
        while cursor < payload.len() {
            let part_idx = self.next_partition_cursor % self.staging_partitions.len();
            self.next_partition_cursor = self.next_partition_cursor.wrapping_add(1);
            let (part_iova, chunk_len) = {
                let max_chunk = self
                    .staging_partitions
                    .get(part_idx)
                    .map_or(4096, |p| p.mapped_bytes.0 & !3_usize);
                let c_len = (payload.len() - cursor).min(max_chunk);
                let p_iova = self
                    .staging_partitions
                    .get(part_idx)
                    .map_or(self.config.base_staging_iova, |p| p.iova);
                self.staging_partitions
                    .get_mut(part_idx)
                    .and_then(|part| part.buffer.as_mut_slice().get_mut(..c_len))
                    .into_iter()
                    .zip(payload.get(cursor..cursor + c_len))
                    .for_each(|(dst_s, src_s)| {
                        vm::copy_bytes_parallel_fast(src_s, dst_s);
                    });
                (p_iova, c_len)
            };
            let is_final = cursor + chunk_len >= payload.len();
            let sync_val = self.next_sync_flag;
            self.next_sync_flag = self.next_sync_flag.saturating_add(1);
            last_sync = sync_val;
            if is_final {
                self.reactor.register_event_on_sync_flag(
                    u32::from(self.config.queue_index.0),
                    sync_val,
                    std::sync::Arc::clone(&event),
                );
            }
            let hbm_dst = dst_hbm_addr.0.saturating_add(cursor as u64);
            let desc = EncodedHibDmaHardwareDescriptor::encode(
                self.config.device_id,
                self.config.queue_index,
                self.config.generation,
                HibDmaTransferDirection::HostToDevice,
                part_iova.0,
                hbm_dst,
                chunk_len as u64,
                sync_val,
                None,
                Some(&self.hbm_partition),
            )?;
            payload
                .get(cursor..cursor + chunk_len)
                .into_iter()
                .for_each(|src_s| self.mirror_hbm_write(hbm_dst, src_s));
            self.submit_descriptor_and_await(&desc, &event)?;
            descriptors_submitted = descriptors_submitted.saturating_add(1);
            cursor += chunk_len;
        }

        Ok(PhysicalHibDmaTransferReport {
            direction: HibDmaTransferDirection::HostToDevice,
            bytes_transferred: payload.len() as u64,
            descriptors_submitted,
            used_zero_copy_dynamic_pin: false,
            final_ring_tail: self.ring_tail,
            completion_sync_flag: last_sync,
            completion_event: event,
        })
    }

    /// Reads physical on-package HBM at `src_hbm_addr` back to `host_out` (`PJRT_Buffer_ToHostBuffer`), untiling hardware tiled HBM layouts according to `layout_policy`,
    ///
    /// awaiting MSI-X `eventfd` completion, and resolving the returned [`crate::pjrt::PjrtCoreEvent`].
    ///
    /// # Arguments
    ///
    /// * `src_hbm_addr` - Source [`crate::types::PhysicalHbmAddr`].
    /// * `host_out` - Destination host buffer receiving untiled row-major bytes.
    /// * `layout_policy` - [`HibDmaHostLayoutPolicy`] HBM-to-host untiling transformation.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] on layout mismatch, HBM out-of-bounds, IOMMU error, DMA status fault, or `eventfd` timeout.
    #[allow(clippy::too_many_lines)]
    pub fn submit_d2h(
        &mut self,
        src_hbm_addr: crate::types::PhysicalHbmAddr,
        host_out: &mut [u8],
        layout_policy: &HibDmaHostLayoutPolicy,
    ) -> LibTpuResult<PhysicalHibDmaTransferReport> {
        let on_device_bytes = match layout_policy {
            HibDmaHostLayoutPolicy::ContiguousRaw => host_out.len(),
            HibDmaHostLayoutPolicy::RowMajorToTpuTiled8x128(shape) => {
                let unpadded = shape.unpadded_byte_size().0;
                if host_out.len() != unpadded {
                    return Err(LibTpuError::InvalidArgument {
                        parameter: "host_out",
                        reason: format!(
                            "host_out ({} B) does not match Shape unpadded size ({unpadded} B)",
                            host_out.len()
                        ),
                    });
                }
                shape.on_device_byte_size().0
            }
            HibDmaHostLayoutPolicy::RowMajorToTrilliumTiled16x256 {
                rows,
                cols,
                elem_bytes,
            } => {
                if *rows == 0 || *cols == 0 || !matches!(elem_bytes, 1 | 2 | 4) {
                    return Err(LibTpuError::InvalidArgument {
                        parameter: "layout_policy",
                        reason: String::from("Invalid 16x256 untile parameters"),
                    });
                }
                let expected_host = rows * cols * elem_bytes;
                if host_out.len() != expected_host {
                    return Err(LibTpuError::InvalidArgument {
                        parameter: "host_out",
                        reason: format!(
                            "host_out ({} B) does not match 16x256 matrix size ({expected_host} B)",
                            host_out.len()
                        ),
                    });
                }
                (rows.div_ceil(16) * cols.div_ceil(256) * 16 * 256 * elem_bytes).div_ceil(256) * 256
            }
        };

        if on_device_bytes == 0 || (on_device_bytes & 3) != 0 {
            return Err(LibTpuError::physical_hbm_dma_engine_error(
                self.config.device_id.0,
                u32::from(self.config.queue_index.0),
                String::from("D2H"),
                0,
                src_hbm_addr.0,
                0x04,
                format!(
                    "D2H on-device length ({on_device_bytes}) must be non-zero and 4-byte aligned"
                ),
            ));
        }

        let event = std::sync::Arc::new(crate::pjrt::PjrtCoreEvent::pending());
        let needs_untile = !matches!(layout_policy, HibDmaHostLayoutPolicy::ContiguousRaw);
        let mut raw_device_bytes = if needs_untile {
            vec![0_u8; on_device_bytes]
        } else {
            Vec::new()
        };
        let target_raw: &mut [u8] = if needs_untile {
            raw_device_bytes.as_mut_slice()
        } else {
            host_out
        };

        if on_device_bytes >= self.config.transfer_threshold_bytes.0 {
            let mut zc_buf = PinnedDmaBuffer::allocate(on_device_bytes)?;
            let mask = NumaNodeMask::from_node_id(self.config.numa_node);
            if mask.as_u64() != 0 {
                let _ = self.syscalls.bind_numa_memory_node(
                    zc_buf.host_vaddr(),
                    zc_buf.capacity(),
                    NumaMemoryPolicyKind::StrictBindChipNode,
                    mask,
                );
            }
            let zc_iova =
                self.pin_zero_copy_host_buffer(zc_buf.host_vaddr(), ByteSize(zc_buf.capacity()))?;
            let sync_val = self.next_sync_flag;
            self.next_sync_flag = self.next_sync_flag.saturating_add(1);
            self.reactor.register_event_on_sync_flag(
                u32::from(self.config.queue_index.0),
                sync_val,
                std::sync::Arc::clone(&event),
            );
            let desc = match EncodedHibDmaHardwareDescriptor::encode(
                self.config.device_id,
                self.config.queue_index,
                self.config.generation,
                HibDmaTransferDirection::DeviceToHost,
                src_hbm_addr.0,
                zc_iova.0,
                on_device_bytes as u64,
                sync_val,
                None,
                Some(&self.hbm_partition),
            ) {
                Ok(d) => d,
                Err(err) => {
                    let _ = self.unpin_zero_copy_host_buffer(zc_iova, zc_buf.host_vaddr());
                    event.set(Some(err.clone()));
                    return Err(err);
                }
            };
            zc_buf
                .as_mut_slice()
                .get_mut(..on_device_bytes)
                .into_iter()
                .for_each(|zc_dst| self.mirror_hbm_read(src_hbm_addr.0, zc_dst));
            let submit_res = self.submit_descriptor_and_await(&desc, &event);
            let unpin_res = self.unpin_zero_copy_host_buffer(zc_iova, zc_buf.host_vaddr());
            submit_res?;
            let _ = unpin_res?;
            zc_buf
                .as_slice()
                .get(..on_device_bytes)
                .into_iter()
                .for_each(|zc_src| vm::copy_bytes_parallel_fast(zc_src, target_raw));
            Self::finalize_d2h_untile(layout_policy, &raw_device_bytes, host_out)?;
            return Ok(PhysicalHibDmaTransferReport {
                direction: HibDmaTransferDirection::DeviceToHost,
                bytes_transferred: on_device_bytes as u64,
                descriptors_submitted: 1,
                used_zero_copy_dynamic_pin: true,
                final_ring_tail: self.ring_tail,
                completion_sync_flag: sync_val,
                completion_event: event,
            });
        }

        let mut cursor = 0_usize;
        let mut descriptors_submitted = 0_u32;
        let mut last_sync = self.next_sync_flag;
        while cursor < on_device_bytes {
            let part_idx = self.next_partition_cursor % self.staging_partitions.len();
            self.next_partition_cursor = self.next_partition_cursor.wrapping_add(1);
            let (part_iova, max_chunk) = self
                .staging_partitions
                .get(part_idx)
                .map_or((self.config.base_staging_iova, 4096), |p| {
                    (p.iova, p.mapped_bytes.0 & !3_usize)
                });
            let chunk_len = (on_device_bytes - cursor).min(max_chunk);
            let is_final = cursor + chunk_len >= on_device_bytes;
            let sync_val = self.next_sync_flag;
            self.next_sync_flag = self.next_sync_flag.saturating_add(1);
            last_sync = sync_val;
            if is_final {
                self.reactor.register_event_on_sync_flag(
                    u32::from(self.config.queue_index.0),
                    sync_val,
                    std::sync::Arc::clone(&event),
                );
            }
            let hbm_src = src_hbm_addr.0.saturating_add(cursor as u64);
            let desc = EncodedHibDmaHardwareDescriptor::encode(
                self.config.device_id,
                self.config.queue_index,
                self.config.generation,
                HibDmaTransferDirection::DeviceToHost,
                hbm_src,
                part_iova.0,
                chunk_len as u64,
                sync_val,
                None,
                Some(&self.hbm_partition),
            )?;
            let mut mirrored_chunk = vec![0_u8; chunk_len];
            self.mirror_hbm_read(hbm_src, &mut mirrored_chunk);
            self.staging_partitions
                .get_mut(part_idx)
                .and_then(|part| part.buffer.as_mut_slice().get_mut(..chunk_len))
                .into_iter()
                .for_each(|p_dst| p_dst.copy_from_slice(&mirrored_chunk));
            self.submit_descriptor_and_await(&desc, &event)?;
            self.staging_partitions
                .get(part_idx)
                .and_then(|part| part.buffer.as_slice().get(..chunk_len))
                .into_iter()
                .zip(target_raw.get_mut(cursor..cursor + chunk_len))
                .for_each(|(p_src, out_s)| {
                    vm::copy_bytes_parallel_fast(p_src, out_s);
                });
            descriptors_submitted = descriptors_submitted.saturating_add(1);
            cursor += chunk_len;
        }

        Self::finalize_d2h_untile(layout_policy, &raw_device_bytes, host_out)?;
        Ok(PhysicalHibDmaTransferReport {
            direction: HibDmaTransferDirection::DeviceToHost,
            bytes_transferred: on_device_bytes as u64,
            descriptors_submitted,
            used_zero_copy_dynamic_pin: false,
            final_ring_tail: self.ring_tail,
            completion_sync_flag: last_sync,
            completion_event: event,
        })
    }

    /// Applies post-D2H untiling from `raw_device_bytes` into `host_out` when `layout_policy` is tiled.
    ///
    /// # Arguments
    ///
    /// * `layout_policy` - [`HibDmaHostLayoutPolicy`] untiling policy to apply.
    /// * `raw_device_bytes` - Tiled HBM payload bytes when `layout_policy` is non-contiguous.
    /// * `host_out` - Destination host output slice receiving untiled row-major elements.
    pub(super) fn finalize_d2h_untile(
        layout_policy: &HibDmaHostLayoutPolicy,
        raw_device_bytes: &[u8],
        host_out: &mut [u8],
    ) -> LibTpuResult<()> {
        match layout_policy {
            HibDmaHostLayoutPolicy::ContiguousRaw => Ok(()),
            HibDmaHostLayoutPolicy::RowMajorToTpuTiled8x128(shape) => {
                let untiled = shape.delinearize_from_tpu_tiles(raw_device_bytes)?;
                host_out.copy_from_slice(&untiled);
                Ok(())
            }
            HibDmaHostLayoutPolicy::RowMajorToTrilliumTiled16x256 {
                rows,
                cols,
                elem_bytes,
            } => {
                let untiled =
                    untile_16x256_to_row_major(raw_device_bytes, *rows, *cols, *elem_bytes)?;
                host_out.copy_from_slice(&untiled);
                Ok(())
            }
        }
    }

    /// Executes an intra-chip or intra-host `Physical HBM -> Physical HBM` DMA copy (`PJRT_Buffer_CopyToDevice`) via hardware HIB / ICI unicast DMA descriptor submission and
    ///
    /// MSI-X `eventfd` completion.
    ///
    /// # Arguments
    ///
    /// * `src_hbm_addr` - Source [`crate::types::PhysicalHbmAddr`].
    /// * `dst_hbm_addr` - Destination [`crate::types::PhysicalHbmAddr`].
    /// * `byte_len` - Positive `4`-byte-aligned transfer length.
    /// * `remote_target_chip_id` - `None` for intra-chip HBM copy, or `Some(chip_id)` for cross-chip ICI unicast DMA.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if out of bounds, misaligned, or DMA completion faults/times out.
    pub fn submit_d2d(
        &mut self,
        src_hbm_addr: crate::types::PhysicalHbmAddr,
        dst_hbm_addr: crate::types::PhysicalHbmAddr,
        byte_len: u64,
        remote_target_chip_id: Option<i32>,
    ) -> LibTpuResult<PhysicalHibDmaTransferReport> {
        let event = std::sync::Arc::new(crate::pjrt::PjrtCoreEvent::pending());
        let sync_val = self.next_sync_flag;
        self.next_sync_flag = self.next_sync_flag.saturating_add(1);
        self.reactor.register_event_on_sync_flag(
            u32::from(self.config.queue_index.0),
            sync_val,
            std::sync::Arc::clone(&event),
        );
        let desc = match EncodedHibDmaHardwareDescriptor::encode(
            self.config.device_id,
            self.config.queue_index,
            self.config.generation,
            HibDmaTransferDirection::DeviceToDevice,
            src_hbm_addr.0,
            dst_hbm_addr.0,
            byte_len,
            sync_val,
            remote_target_chip_id,
            Some(&self.hbm_partition),
        ) {
            Ok(d) => d,
            Err(err) => {
                event.set(Some(err.clone()));
                return Err(err);
            }
        };
        if remote_target_chip_id.is_none() {
            #[allow(clippy::cast_possible_truncation)]
            let len_usize = byte_len as usize;
            let mut tmp = vec![0_u8; len_usize];
            self.mirror_hbm_read(src_hbm_addr.0, &mut tmp);
            self.mirror_hbm_write(dst_hbm_addr.0, &tmp);
        }
        self.submit_descriptor_and_await(&desc, &event)?;
        Ok(PhysicalHibDmaTransferReport {
            direction: HibDmaTransferDirection::DeviceToDevice,
            bytes_transferred: byte_len,
            descriptors_submitted: 1,
            used_zero_copy_dynamic_pin: false,
            final_ring_tail: self.ring_tail,
            completion_sync_flag: sync_val,
            completion_event: event,
        })
    }

    /// Releases cached `64 KiB` loopback pages between verified streaming stripes so multi-GiB
    /// `H2D -> D2H` hardware IOMMU stress tests maintain bounded `O(stripe_bytes)` host RSS.
    pub fn clear_loopback_pages(&mut self) {
        self.loopback_pages.clear();
    }

    /// Deterministically unmaps all remaining dynamic zero-copy IOMMU pins, all premapped NUMA
    /// staging partitions, and the HIB DMA descriptor ring buffer.
    pub fn teardown(&mut self) {
        if self.torn_down {
            return;
        }
        self.torn_down = true;
        let active_zc: Vec<(crate::types::HardwareIova, ByteSize)> = self
            .active_zero_copy_pins
            .iter()
            .map(|(&k, &v)| (k, v))
            .collect();
        self.active_zero_copy_pins.clear();
        for (iova, sz) in active_zc {
            let _ = iommu_unmap_range(
                self.syscalls.as_ref(),
                self.config.driver_mode,
                self.config.iommu_fd,
                iova,
                0,
                sz,
            );
        }
        for part in &self.staging_partitions {
            let _ = iommu_unmap_range(
                self.syscalls.as_ref(),
                self.config.driver_mode,
                self.config.iommu_fd,
                part.iova,
                part.buffer.host_vaddr(),
                part.mapped_bytes,
            );
        }
        let _ = iommu_unmap_range(
            self.syscalls.as_ref(),
            self.config.driver_mode,
            self.config.iommu_fd,
            self.config.ring_base_iova,
            self.ring_buffer.host_vaddr(),
            ByteSize(self.ring_buffer.capacity()),
        );
    }
}

impl Drop for PhysicalHibDmaEngine {
    fn drop(&mut self) {
        self.teardown();
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod hib_dma_engine_cov_tests {
    //! Unit tests covering single-window Gasket ATT error paths, `numa_node = -1`, and `> 256 MiB`
    //! `submit_h2d` auto-delegation in [`PhysicalHibDmaEngine`].

    #[allow(clippy::wildcard_imports)]
    use super::*;
    use crate::config::TpuInitConfig;
    use crate::hal::chip_config::{PhysicalHbmPartitionMap, PhysicalHbmRegionKind};
    use crate::hal::linux::MsiXInterruptReactor;
    use crate::hal::syscall::{
        EmulatedKernelDriverBackend, PhysicalMmioTransport, SiliconMmioTransport,
    };
    use crate::types::{MmioOffset, PhysicalHbmAddr, TpuGeneration};

    /// Exercises `submit_h2d_double_buffered_gasket_att` with `numa_node = -1`, single-window
    /// (`next_pin == None`) descriptor-encode and completion-status error rollbacks, and
    /// `submit_h2d`'s `> 256 MiB` `KernelDriverMode::Gasket` double-buffered ATT dispatch branch.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if partition discovery or engine attach fails unexpectedly.
    #[test]
    fn test_gasket_att_single_window_errors_unpinned_numa_and_large_h2d_dispatch()
    -> LibTpuResult<()> {
        let mut bar0_words = vec![0_u64; 0x3000];
        let mmio_t: std::sync::Arc<dyn SiliconMmioTransport> =
            std::sync::Arc::new(PhysicalMmioTransport::new(
                Some(MappedBarAperture {
                    bar_index: 0,
                    base_vaddr: bar0_words.as_mut_ptr() as usize,
                    size: ByteSize(bar0_words.len() * 8),
                    writable: true,
                }),
                None,
                None,
            ));
        let init_cfg = TpuInitConfig {
            generation: TpuGeneration::V6e,
            premapped_buffer_size: ByteSize(16 * 4096),
            ..TpuInitConfig::default()
        };
        let pmap = PhysicalHbmPartitionMap::from_init_config(&init_cfg)?;
        let core0_part = pmap.partition_for_core(0)?.clone();
        let user_base = core0_part
            .region(PhysicalHbmRegionKind::UserTensorPool)
            .start;

        let syscalls: std::sync::Arc<dyn SyscallProvider> =
            std::sync::Arc::new(EmulatedKernelDriverBackend::default());
        let reactor = std::sync::Arc::new(MsiXInterruptReactor::new());
        let st_cfg = HibDmaStagingConfig::from_init_config(
            &init_cfg,
            DeviceId(0),
            KernelDriverMode::Gasket,
            42,
            -1,
        );
        let mut eng = PhysicalHibDmaEngine::attach(
            syscalls,
            std::sync::Arc::clone(&mmio_t),
            reactor,
            st_cfg,
            core0_part.clone(),
            None,
        )?;

        // 1. Single-window (`next_pin == None`, `numa_node == -1`) out-of-bounds encode error
        let oob_addr = PhysicalHbmAddr(core0_part.physical_capacity_bytes.saturating_add(4096));
        assert!(
            eng.submit_h2d_double_buffered_gasket_att(&[0_u8; 4096], oob_addr, 4096)
                .is_err()
        );
        assert_eq!(eng.active_zero_copy_pin_count(), 0);

        // 2. Single-window (`next_pin == None`) DMA status fault during `submit_descriptor_and_await`
        mmio_t.write_gcsr_u64(
            0,
            MmioOffset(BAR0_HIB_DMA_RING_STATUS_OFFSET),
            HIB_DMA_STATUS_FAULT_MASK,
        )?;
        assert!(
            eng.submit_h2d_double_buffered_gasket_att(&[0_u8; 4096], user_base, 4096)
                .is_err()
        );
        assert_eq!(eng.active_zero_copy_pin_count(), 0);
        mmio_t.write_gcsr_u64(0, MmioOffset(BAR0_HIB_DMA_RING_STATUS_OFFSET), 0)?;

        // 3. `submit_h2d` with `driver_mode == KernelDriverMode::Gasket` and `payload.len() > 268_435_456`
        let large_payload = vec![0_u8; 268_435_460];
        let rep = eng.submit_h2d(
            &large_payload,
            user_base,
            &HibDmaHostLayoutPolicy::ContiguousRaw,
        )?;
        assert_eq!(rep.descriptors_submitted, 2);
        assert!(rep.used_zero_copy_dynamic_pin);
        Ok(())
    }
}
