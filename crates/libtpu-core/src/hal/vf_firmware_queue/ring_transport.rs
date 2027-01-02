//! 3-ring IOMMU `VfFirmwareQueue` lifecycle (`open`, `submit_sync`, `discover`, `close`, `Drop`).

use std::sync::Arc;
use std::sync::atomic::{Ordering, fence};
use std::time::{Duration, Instant};

use super::commands::{
    CommandQueueEntry, DiscoveredVfAttributes, FW_COMMAND_ENTRY_BYTES, FW_COMMAND_RING_IOVA,
    FW_RESPONSE_ENTRY_BYTES, FW_RESPONSE_RING_IOVA, FW_STATE_PAGE_FAULT_BIT, FW_STATE_PAGE_IOVA,
    FwArchitecturalResource, FwDmaDescriptorRequest, FwRunControlAction, FwSyncFlagOp,
    ResponseQueueEntry, VfAttributesQueryKind, encode_context_status_command, encode_dma_command,
    encode_error_control_command, encode_get_throttle_command, encode_global_chip_id_read,
    encode_indirect_state_command, encode_run_control_command, encode_run_control_command_u64,
    encode_run_status_command, encode_set_throttle_command, encode_sync_flag_command,
    encode_system_attribute_slice_mode, encode_vf_attributes_command, read_le_u32, read_le_u64,
};
use crate::error::{LibTpuError, LibTpuResult};
use crate::hal::iommu::PinnedDmaBuffer;
use crate::hal::registers::{
    VFIO_DEVICE_SET_IRQS_IOCTL, VFIO_IOMMU_MAP_DMA_IOCTL, VFIO_IOMMU_UNMAP_DMA_IOCTL,
    VfFirmwareQueueOffsets, VfioDmaMapIoctl, VfioDmaUnmapIoctl, VfioIrqSetIoctl,
};
use crate::hal::syscall::{SiliconMmioTransport, SyscallProvider};
use crate::proto::VfFirmwareQueueTelemetryProto;
use crate::types::{
    DeepseaFwCoreType, DeviceId, FirmwareCommandTag, FirmwareQueueCapacity,
    FirmwareQueueControlMode, FirmwareQueueStateFlags, MmioOffset, TpuGeneration,
    VfSyncFlagDoorbellOffset, VfioDmaMapFlags,
};

/// Configuration parameters for [`VfFirmwareQueue::open`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VfFirmwareQueueConfig {
    /// Logical TPU device identifier.
    pub device_id: DeviceId,
    /// Target Cloud TPU generation (`V5e`, `V5p`, `V6e`, or `V7x`).
    pub generation: TpuGeneration,
    /// Open `VFIO` container file descriptor receiving `VFIO_IOMMU_MAP_DMA`.
    pub vfio_container_fd: i32,
    /// Open `VFIO` device file descriptor receiving optional `VFIO_DEVICE_SET_IRQS`.
    pub vfio_device_fd: i32,
    /// Optional MSI-X `eventfd` bound to vector `0` (`FirmwareQueue` completion).
    pub msix_event_fd: Option<i32>,
    /// Queue slot capacity (`256` by default).
    pub capacity: FirmwareQueueCapacity,
    /// Maximum polling timeout for `0x10 (CLOSED) -> 0x04 (OPEN)` and command completions.
    pub timeout: Duration,
}

impl VfFirmwareQueueConfig {
    /// Builds the default `256`-slot [`VfFirmwareQueueConfig`] (`500 ms` timeout) for `(device_id, generation)`.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Logical [`DeviceId`].
    /// * `generation` - Target VF [`TpuGeneration`].
    /// * `vfio_container_fd` - Open `VFIO` container file descriptor.
    /// * `vfio_device_fd` - Open `VFIO` device file descriptor.
    #[must_use]
    pub const fn new(
        device_id: DeviceId,
        generation: TpuGeneration,
        vfio_container_fd: i32,
        vfio_device_fd: i32,
    ) -> Self {
        Self {
            device_id,
            generation,
            vfio_container_fd,
            vfio_device_fd,
            msix_event_fd: None,
            capacity: FirmwareQueueCapacity::DEFAULT,
            timeout: Duration::from_millis(500),
        }
    }
}

/// Live SR-IOV VF `FirmwareQueue` 3-ring IOMMU driver (`asic_sw::driver::FirmwareQueue`).
#[derive(Debug)]
pub struct VfFirmwareQueue {
    /// Queue open configuration.
    pub config: VfFirmwareQueueConfig,
    /// Lifted generation BAR0 register map.
    pub offsets: VfFirmwareQueueOffsets,
    /// Shared kernel `ioctl` provider.
    syscalls: Arc<dyn SyscallProvider>,
    /// Physical or mock BAR0 volatile MMIO transport.
    transport: Arc<dyn SiliconMmioTransport>,
    /// Pinned `256 × 128`-B Command Ring (`IOVA 0x0000`, `32,768` B).
    cmd_ring: PinnedDmaBuffer,
    /// Pinned `256 × 32`-B Response Ring (`IOVA 0x8000`, `8,192` B).
    resp_ring: PinnedDmaBuffer,
    /// Pinned `4,096`-B Head/Tail State Page (`IOVA 0xA000`, `4,096` B).
    state_page: PinnedDmaBuffer,
    /// Monotonic command ring producer tail index.
    cmd_tail: u32,
    /// Monotonic response ring consumer head index.
    resp_head: u32,
    /// Next `32`-bit `command_id` tag.
    next_tag: u32,
    /// Total commands rung via `cmd_tail_doorbell`.
    submitted_commands: u64,
    /// Total responses harvested from `resp_ring`.
    completed_responses: u64,
    /// Last observed on-chip firmware tick counter.
    last_firmware_ticks: u64,
    /// Guard tracking whether the queue is currently open and IOMMU-mapped.
    is_open: bool,
}

impl VfFirmwareQueue {
    /// Maps a single `[host_vaddr, host_vaddr + size)` buffer into `vfio_container_fd` at `iova`.
    fn map_vfio_ring(
        syscalls: &dyn SyscallProvider,
        container_fd: i32,
        iova: u64,
        buf: &PinnedDmaBuffer,
    ) -> LibTpuResult<()> {
        let mut req = VfioDmaMapIoctl {
            argsz: 32,
            flags: (VfioDmaMapFlags::READ | VfioDmaMapFlags::WRITE).bits(),
            vaddr: buf.host_vaddr(),
            iova,
            size: buf.capacity() as u64,
        };
        let _ = syscalls.ioctl_bytes(
            container_fd,
            VFIO_IOMMU_MAP_DMA_IOCTL,
            bytemuck::bytes_of_mut(&mut req),
        )?;
        Ok(())
    }

    /// Unmaps a single `[iova, iova + size)` range from `vfio_container_fd`.
    fn unmap_vfio_ring(
        syscalls: &dyn SyscallProvider,
        container_fd: i32,
        iova: u64,
        size: usize,
    ) {
        let mut req = VfioDmaUnmapIoctl {
            argsz: 24,
            flags: 0,
            iova,
            size: size as u64,
        };
        let _ = syscalls.ioctl_bytes(
            container_fd,
            VFIO_IOMMU_UNMAP_DMA_IOCTL,
            bytemuck::bytes_of_mut(&mut req),
        );
    }

    /// Opens the SR-IOV VF `FirmwareQueue`, pinning the 3 IOMMU rings (`0x0`, `0x8000`, `0xA000`),
    /// programming BAR0 registers (`WriteAddressToRegisters`), and polling `queue_status` until `OPEN` (`0x04`).
    ///
    /// # Arguments
    ///
    /// * `syscalls` - Shared [`SyscallProvider`].
    /// * `transport` - BAR0 [`SiliconMmioTransport`].
    /// * `config` - [`VfFirmwareQueueConfig`] parameters.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::VfFirmwareQueueOpenError`] if `queue_status` reports `ERROR` (`0x20`)
    /// or fails to reach `OPEN` (`0x04`) within `config.timeout`, or [`LibTpuError`] on IOMMU/MMIO failure.
    #[allow(clippy::cast_possible_truncation, clippy::too_many_lines)]
    pub fn open(
        syscalls: Arc<dyn SyscallProvider>,
        transport: Arc<dyn SiliconMmioTransport>,
        config: VfFirmwareQueueConfig,
    ) -> LibTpuResult<Self> {
        let _ = FirmwareQueueCapacity::new(config.capacity.0)?;
        let offsets = VfFirmwareQueueOffsets::for_generation(config.generation)?;

        let cmd_bytes = (config.capacity.0 as usize) * FW_COMMAND_ENTRY_BYTES;
        let resp_bytes = (config.capacity.0 as usize) * FW_RESPONSE_ENTRY_BYTES;
        let cmd_ring = PinnedDmaBuffer::allocate(cmd_bytes)?;
        let resp_ring = PinnedDmaBuffer::allocate(resp_bytes)?;
        let state_page = PinnedDmaBuffer::allocate(4096)?;

        Self::map_vfio_ring(
            syscalls.as_ref(),
            config.vfio_container_fd,
            FW_COMMAND_RING_IOVA,
            &cmd_ring,
        )?;
        if let Err(err) = Self::map_vfio_ring(
            syscalls.as_ref(),
            config.vfio_container_fd,
            FW_RESPONSE_RING_IOVA,
            &resp_ring,
        ) {
            Self::unmap_vfio_ring(
                syscalls.as_ref(),
                config.vfio_container_fd,
                FW_COMMAND_RING_IOVA,
                cmd_ring.capacity(),
            );
            return Err(err);
        }
        if let Err(err) = Self::map_vfio_ring(
            syscalls.as_ref(),
            config.vfio_container_fd,
            FW_STATE_PAGE_IOVA,
            &state_page,
        ) {
            Self::unmap_vfio_ring(
                syscalls.as_ref(),
                config.vfio_container_fd,
                FW_RESPONSE_RING_IOVA,
                resp_ring.capacity(),
            );
            Self::unmap_vfio_ring(
                syscalls.as_ref(),
                config.vfio_container_fd,
                FW_COMMAND_RING_IOVA,
                cmd_ring.capacity(),
            );
            return Err(err);
        }

        if let Some(ev_fd) = config.msix_event_fd {
            let mut irq = VfioIrqSetIoctl {
                argsz: 24,
                flags: 0x24,
                index: 2,
                start: 0,
                count: 1,
                event_fd: ev_fd,
            };
            let _ = syscalls.ioctl_bytes(
                config.vfio_device_fd,
                VFIO_DEVICE_SET_IRQS_IOCTL,
                bytemuck::bytes_of_mut(&mut irq),
            )?;
        }

        // Claim VF DeviceOwner (`DeviceOwner::TakeOwnership` @ `0x13119500`).
        transport.write_gcsr_u32(0, offsets.device_owner, std::process::id())?;

        // If the queue was left enabled (`bit 0 == 1`, `FirmwareQueue::Open` @ `0x1311aa07`)
        // by an abnormally terminated process, disable it and wait for `(queue_status & 0x01) == 0`.
        let initial_status = transport.read_gcsr_u32(0, offsets.queue_status)?;
        if (initial_status & FirmwareQueueStateFlags::OPEN.bits()) != 0 {
            transport.write_gcsr_u32(
                0,
                offsets.queue_control,
                u32::from(FirmwareQueueControlMode::Close),
            )?;
            let close_deadline = Instant::now() + config.timeout;
            let mut close_spins = 0_u32;
            while (transport.read_gcsr_u32(0, offsets.queue_status)?
                & FirmwareQueueStateFlags::OPEN.bits())
                != 0
                && Instant::now() < close_deadline
            {
                close_spins = close_spins.saturating_add(1);
                if close_spins > 64 {
                    std::thread::sleep(Duration::from_micros(100));
                } else {
                    std::hint::spin_loop();
                }
            }
        }

        fence(Ordering::SeqCst);

        // Configure MSI-X vector routing, clear pending interrupt status, and enable FirmwareQueue &
        // VfStatusChange interrupts (`InitializeFirmwareInterrupt` @ `0x131430a0`, `Enable` @ `0x13137590`).
        transport.write_gcsr_u32(0, offsets.firmware_queue_irq.msix_vector, 0)?;
        transport.write_gcsr_u32(0, offsets.firmware_queue_irq.status, 0)?;
        transport.write_gcsr_u32(0, offsets.firmware_queue_irq.enable, 1)?;
        transport.write_gcsr_u32(0, offsets.vf_status_change_irq.msix_vector, 1)?;
        transport.write_gcsr_u32(0, offsets.vf_status_change_irq.status, 0)?;
        transport.write_gcsr_u32(0, offsets.vf_status_change_irq.enable, 1)?;

        // Program queue_size and WriteAddressToRegisters (`FirmwareQueue::Open` @ `0x1311aa18..0x1311abff`).
        transport.write_gcsr_u32(0, offsets.queue_size, config.capacity.0)?;
        transport.write_gcsr_u32(0, offsets.cmd_addr_hi, (FW_COMMAND_RING_IOVA >> 32) as u32)?;
        transport.write_gcsr_u32(0, offsets.cmd_addr_lo, FW_COMMAND_RING_IOVA as u32)?;
        transport.write_gcsr_u32(
            0,
            offsets.resp_addr_hi,
            (FW_RESPONSE_RING_IOVA >> 32) as u32,
        )?;
        transport.write_gcsr_u32(0, offsets.resp_addr_lo, FW_RESPONSE_RING_IOVA as u32)?;
        transport.write_gcsr_u32(
            0,
            offsets.state_page_addr_hi,
            (FW_STATE_PAGE_IOVA >> 32) as u32,
        )?;
        transport.write_gcsr_u32(0, offsets.state_page_addr_lo, FW_STATE_PAGE_IOVA as u32)?;

        transport.write_gcsr_u32(
            0,
            offsets.queue_control,
            u32::from(FirmwareQueueControlMode::Open),
        )?;

        // Poll `queue_status` until bit `0` (`OPEN` = `0x01`) settles (`ChangeQueueStatusWithTimeout` @ `0x1311b040`).
        let deadline = Instant::now() + config.timeout;
        let mut last_status;
        let mut open_spins = 0_u32;
        loop {
            last_status = transport.read_gcsr_u32(0, offsets.queue_status)?;
            if (last_status & FirmwareQueueStateFlags::ERROR.bits()) != 0 {
                Self::unmap_all_rings(
                    syscalls.as_ref(),
                    config.vfio_container_fd,
                    &cmd_ring,
                    &resp_ring,
                    &state_page,
                );
                return Err(LibTpuError::vf_firmware_queue_open_error(
                    config.device_id.0,
                    config.generation.short_name(),
                    offsets.base_offset.0,
                    last_status,
                    FirmwareQueueStateFlags::OPEN.bits(),
                    config.timeout.as_millis() as u64,
                    String::from("FirmwareQueue reported ERROR status bit (0x20) during Open"),
                ));
            }
            if (last_status & FirmwareQueueStateFlags::OPEN.bits()) != 0 {
                break;
            }
            if Instant::now() >= deadline {
                Self::unmap_all_rings(
                    syscalls.as_ref(),
                    config.vfio_container_fd,
                    &cmd_ring,
                    &resp_ring,
                    &state_page,
                );
                return Err(LibTpuError::vf_firmware_queue_open_error(
                    config.device_id.0,
                    config.generation.short_name(),
                    offsets.base_offset.0,
                    last_status,
                    FirmwareQueueStateFlags::OPEN.bits(),
                    config.timeout.as_millis() as u64,
                    String::from("Timed out waiting for FirmwareQueue status bit 0 (0x01 = OPEN)"),
                ));
            }
            open_spins = open_spins.saturating_add(1);
            if open_spins > 64 {
                std::thread::sleep(Duration::from_micros(100));
            } else {
                std::hint::spin_loop();
            }
        }

        Ok(Self {
            config,
            offsets,
            syscalls,
            transport,
            cmd_ring,
            resp_ring,
            state_page,
            cmd_tail: 0,
            resp_head: 0,
            next_tag: 0,
            submitted_commands: 0,
            completed_responses: 0,
            last_firmware_ticks: 0,
            is_open: true,
        })
    }

    /// Unmaps all three pinned rings from `container_fd`.
    fn unmap_all_rings(
        syscalls: &dyn SyscallProvider,
        container_fd: i32,
        cmd_ring: &PinnedDmaBuffer,
        resp_ring: &PinnedDmaBuffer,
        state_page: &PinnedDmaBuffer,
    ) {
        Self::unmap_vfio_ring(
            syscalls,
            container_fd,
            FW_STATE_PAGE_IOVA,
            state_page.capacity(),
        );
        Self::unmap_vfio_ring(
            syscalls,
            container_fd,
            FW_RESPONSE_RING_IOVA,
            resp_ring.capacity(),
        );
        Self::unmap_vfio_ring(
            syscalls,
            container_fd,
            FW_COMMAND_RING_IOVA,
            cmd_ring.capacity(),
        );
    }

    /// Returns `(cmd_ring_vaddr, cmd_ring_cap, resp_ring_vaddr, resp_ring_cap, state_page_vaddr, state_page_cap)`
    /// so offline tests can register the 3 live `PinnedDmaBuffer` slices with [`super::MockVfFirmwareQueueResponder`].
    #[must_use]
    pub const fn ring_host_vaddrs(&self) -> [(u64, usize, u64); 3] {
        [
            (
                FW_COMMAND_RING_IOVA,
                self.cmd_ring.capacity(),
                self.cmd_ring.host_vaddr(),
            ),
            (
                FW_RESPONSE_RING_IOVA,
                self.resp_ring.capacity(),
                self.resp_ring.host_vaddr(),
            ),
            (
                FW_STATE_PAGE_IOVA,
                self.state_page.capacity(),
                self.state_page.host_vaddr(),
            ),
        ]
    }

    /// Reads `(cmd_head, resp_tail, status_flags)` from the pinned `4,096`-B State Page (`IOVA 0xA000`)
    /// using volatile byte loads so `LLVM` `-O3` never caches `PCIe` DMA-written state words across poll iterations.
    #[must_use]
    pub fn read_state_page_indices(&self) -> (u32, u32, u32) {
        fence(Ordering::Acquire);
        let sp = self.state_page.as_slice();
        (
            Self::read_volatile_dma_u32(sp, 0),
            Self::read_volatile_dma_u32(sp, 4),
            Self::read_volatile_dma_u32(sp, 8),
        )
    }

    /// Reads a little-endian `u32` via volatile byte loads from a DMA-pinned host slice.
    fn read_volatile_dma_u32(slice: &[u8], byte_offset: usize) -> u32 {
        if byte_offset.saturating_add(4) > slice.len() {
            return 0;
        }
        // SAFETY: `byte_offset + 4 <= slice.len()` is verified above; volatile byte reads observe
        // asynchronous PCIe DMA writes without Rust shared-reference invariance hoisting.
        let bytes = unsafe {
            let p = slice.as_ptr().add(byte_offset);
            [
                std::ptr::read_volatile(p),
                std::ptr::read_volatile(p.add(1)),
                std::ptr::read_volatile(p.add(2)),
                std::ptr::read_volatile(p.add(3)),
            ]
        };
        u32::from_le_bytes(bytes)
    }

    /// Copies a `32`-byte `ResponseQueueEntry` slot via volatile byte loads from `resp_ring`.
    fn read_volatile_response_slot(
        slice: &[u8],
        byte_offset: usize,
    ) -> [u8; FW_RESPONSE_ENTRY_BYTES] {
        let mut out = [0_u8; FW_RESPONSE_ENTRY_BYTES];
        if byte_offset.saturating_add(FW_RESPONSE_ENTRY_BYTES) <= slice.len() {
            for (idx, dst) in out.iter_mut().enumerate() {
                // SAFETY: `byte_offset + FW_RESPONSE_ENTRY_BYTES <= slice.len()` and `idx < 32`.
                *dst = unsafe { std::ptr::read_volatile(slice.as_ptr().add(byte_offset + idx)) };
            }
        }
        out
    }

    /// Enqueues `entry` into the Command Ring, rings `cmd_tail_doorbell` (`base + 0x18`) with the
    /// modulo-`capacity` wrapped tail index (`0..capacity`), awaits the matching
    /// `ResponseQueueEntry` in the Response Ring, and updates `resp_head` (`base + 0x2C`).
    ///
    /// # Arguments
    ///
    /// * `entry` - Typed `128`-byte [`CommandQueueEntry`] to submit.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::VfFirmwareCommandFailed`] if the queue is closed, faults,
    /// times out, or returns a non-zero firmware status code.
    pub fn submit_sync(&mut self, mut entry: CommandQueueEntry) -> LibTpuResult<ResponseQueueEntry> {
        let raw_opcode = entry.raw_opcode();
        if !self.is_open {
            return Err(LibTpuError::vf_firmware_command_failed(
                self.config.device_id.0,
                raw_opcode,
                self.next_tag,
                0,
                0,
                self.cmd_tail,
                String::from("Cannot submit command to a closed VfFirmwareQueue"),
            ));
        }
        let wrap_mask = self.config.capacity.wrap_mask();
        let (init_cmd_head, _, init_status_flags) = self.read_state_page_indices();
        if (init_status_flags & FW_STATE_PAGE_FAULT_BIT) != 0 {
            return Err(LibTpuError::vf_firmware_command_failed(
                self.config.device_id.0,
                raw_opcode,
                self.next_tag,
                init_status_flags,
                init_cmd_head,
                self.cmd_tail,
                String::from("State page reported fault bit (0x02) prior to command enqueue"),
            ));
        }
        let in_flight_slots = (self.cmd_tail.wrapping_sub(init_cmd_head)) & wrap_mask;
        if in_flight_slots.saturating_add(1) >= self.config.capacity.0 {
            return Err(LibTpuError::vf_firmware_command_failed(
                self.config.device_id.0,
                raw_opcode,
                self.next_tag,
                init_status_flags,
                init_cmd_head,
                self.cmd_tail,
                String::from("VF FirmwareQueue Command Ring is full"),
            ));
        }
        let tag = FirmwareCommandTag(self.next_tag);
        self.next_tag = self.next_tag.wrapping_add(1);
        entry.set_command_tag(tag);

        let slot = usize::from(self.config.capacity.slot_for_counter(self.cmd_tail).0);
        let byte_off = slot * FW_COMMAND_ENTRY_BYTES;
        if let Some(dst) = self
            .cmd_ring
            .as_mut_slice()
            .get_mut(byte_off..byte_off + FW_COMMAND_ENTRY_BYTES)
        {
            for (src_b, dst_b) in entry.raw.iter().zip(dst.iter_mut()) {
                // SAFETY: `dst_b` is a valid mutable byte within the pinned `cmd_ring` allocation.
                unsafe { std::ptr::write_volatile(std::ptr::from_mut(dst_b), *src_b) };
            }
        }
        fence(Ordering::SeqCst);

        self.cmd_tail = self.cmd_tail.wrapping_add(1) & wrap_mask;
        self.submitted_commands = self.submitted_commands.saturating_add(1);
        self.transport
            .write_gcsr_u32(0, self.offsets.cmd_tail_doorbell, self.cmd_tail)?;

        let deadline = Instant::now() + self.config.timeout;
        loop {
            let (cmd_head, resp_tail, status_flags) = self.read_state_page_indices();
            if (status_flags & FW_STATE_PAGE_FAULT_BIT) != 0 {
                return Err(LibTpuError::vf_firmware_command_failed(
                    self.config.device_id.0,
                    raw_opcode,
                    tag.0,
                    status_flags,
                    cmd_head,
                    self.cmd_tail,
                    String::from("State page reported fault bit (0x02) during command execution"),
                ));
            }
            // Match `asic_sw::driver::FirmwareQueue::ProcessResponses` (`0x1311d174..0x1311d191`):
            // poll `resp_tail` strictly from the DMA-ordered `state_page` (`IOVA 0xA000 + 4`),
            // never from BAR0 `offsets.resp_tail` (`0x10028`/`0x040A8`, which reads `0xFFFF_FFFF`
            // on SR-IOV VF BAR0 and is unordered with respect to PCIe posted DMA writes).
            let sp_resp_tail = resp_tail & wrap_mask;
            if sp_resp_tail != self.resp_head {
                fence(Ordering::Acquire);
                let r_slot = usize::from(self.config.capacity.slot_for_counter(self.resp_head).0);
                let r_off = r_slot * FW_RESPONSE_ENTRY_BYTES;
                let raw_resp = Self::read_volatile_response_slot(self.resp_ring.as_slice(), r_off);
                let resp = ResponseQueueEntry::from_slice(&raw_resp)?;
                self.resp_head = self.resp_head.wrapping_add(1) & wrap_mask;
                self.completed_responses = self.completed_responses.saturating_add(1);
                self.last_firmware_ticks = resp.firmware_ticks;
                self.transport
                    .write_gcsr_u32(0, self.offsets.resp_head, self.resp_head)?;
                if resp.command_tag != tag {
                    return Err(LibTpuError::vf_firmware_command_failed(
                        self.config.device_id.0,
                        raw_opcode,
                        tag.0,
                        resp.packed_status(),
                        cmd_head,
                        self.cmd_tail,
                        format!(
                            "FirmwareQueue response command_id mismatch: expected {}, got {}",
                            tag.0, resp.command_tag.0
                        ),
                    ));
                }
                if !resp.is_ok() {
                    return Err(LibTpuError::vf_firmware_command_failed(
                        self.config.device_id.0,
                        raw_opcode,
                        tag.0,
                        resp.packed_status(),
                        cmd_head,
                        self.cmd_tail,
                        format!(
                            "Firmware rejected opcode {raw_opcode} (domain={:#x}, code={:#x})",
                            resp.status_domain, resp.status_code
                        ),
                    ));
                }
                return Ok(resp);
            }
            if Instant::now() >= deadline {
                let q_status = self
                    .transport
                    .read_gcsr_u32(0, self.offsets.queue_status)
                    .unwrap_or(0);
                let q_error = self
                    .transport
                    .read_gcsr_u32(0, self.offsets.queue_error)
                    .unwrap_or(0);
                let bar_cmd_head = self
                    .transport
                    .read_gcsr_u32(0, self.offsets.cmd_head)
                    .unwrap_or(0);
                let bar_resp_tail = self
                    .transport
                    .read_gcsr_u32(0, self.offsets.resp_tail)
                    .unwrap_or(0);
                return Err(LibTpuError::vf_firmware_command_failed(
                    self.config.device_id.0,
                    raw_opcode,
                    tag.0,
                    0,
                    cmd_head,
                    self.cmd_tail,
                    format!(
                        "Timed out waiting for FirmwareQueue ResponseQueueEntry \
                         (q_status={q_status:#x}, q_error={q_error:#x}, \
                         bar_cmd_head={bar_cmd_head}, bar_resp_tail={bar_resp_tail:#x}, \
                         sp_head={cmd_head}, sp_resp_tail={resp_tail}, sp_flags={status_flags:#x})"
                    ),
                ));
            }
            std::hint::spin_loop();
        }
    }

    /// Submits an optional VF attribute/management query (`SystemAttribute`, `ErrorControl`,
    /// `Throttle`), tolerating explicit non-zero firmware status rejections (where the response
    /// entry was cleanly consumed) while propagating any queue timeout or state-page fault.
    fn submit_optional_vf_query(
        &mut self,
        entry: CommandQueueEntry,
    ) -> LibTpuResult<Option<ResponseQueueEntry>> {
        match self.submit_sync(entry) {
            Ok(resp) => Ok(Some(resp)),
            Err(LibTpuError::VfFirmwareCommandFailed(detail))
                if detail.firmware_status_code != 0
                    && !detail.reason.contains("State page reported fault") =>
            {
                Ok(None)
            }
            Err(err) => Err(err),
        }
    }

    /// Executes the full chip & VF discovery handshake (`VfAttributes` × 3, `GlobalChipId`,
    /// `ContextStatus`, `SystemAttribute`, `ErrorControl`, `GetThrottle`, and `SetThrottle(100)`).
    ///
    /// On SR-IOV VF firmware revisions where `FirmwareVfAttributesCommand` (`opcode = 19`) returns
    /// `UNIMPLEMENTED` (`domain = 0x2, code = 0x13`, e.g. `v5e` `vlc`), falls back to the hardware
    /// generation defaults (`32` VF host sync flags `[0..32)` and `generation.hbm_bytes_per_chip()`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the queue transport times out or reports a state-page fault.
    pub fn discover_chip_and_vf_attributes(&mut self) -> LibTpuResult<DiscoveredVfAttributes> {
        let _ = self.submit_optional_vf_query(encode_get_throttle_command())?;
        let thr_opt = self.submit_optional_vf_query(encode_set_throttle_command(100))?;
        let sys_opt = self.submit_optional_vf_query(encode_system_attribute_slice_mode())?;
        let sf_opt = self.submit_optional_vf_query(encode_vf_attributes_command(
            VfAttributesQueryKind::HostSyncFlagRange,
        ))?;
        let tot_opt = self.submit_optional_vf_query(encode_vf_attributes_command(
            VfAttributesQueryKind::TotalHbmSize,
        ))?;
        let adj_opt = self.submit_optional_vf_query(encode_vf_attributes_command(
            VfAttributesQueryKind::AdjustedHbmSize,
        ))?;
        let gid_opt = self.submit_optional_vf_query(encode_global_chip_id_read())?;
        let ctx_opt = self.submit_optional_vf_query(encode_context_status_command())?;
        let _ = self.submit_optional_vf_query(encode_error_control_command(0xFFFF_FFFF))?;

        let (sf_start, sf_count) = sf_opt.map_or((0_u32, 32_u32), |sf_resp| {
            if (sf_resp.inline_data[0] & 0x0F) == 1
                && read_le_u64(&sf_resp.inline_data, 8) != 0
            {
                (
                    read_le_u32(&sf_resp.inline_data, 8),
                    read_le_u32(&sf_resp.inline_data, 12),
                )
            } else {
                (
                    read_le_u32(&sf_resp.inline_data, 0),
                    read_le_u32(&sf_resp.inline_data, 4),
                )
            }
        });
        let default_hbm = self.config.generation.hbm_bytes_per_chip();
        let tot_hbm = tot_opt.map_or(default_hbm, |tot_resp| {
            if (tot_resp.inline_data[0] & 0x0F) == 1 && tot_resp.inline_u64_hi() != 0 {
                tot_resp.inline_u64_hi()
            } else {
                tot_resp.inline_u64_lo()
            }
        });
        let adj_hbm = adj_opt.map_or(tot_hbm, |adj_resp| {
            if (adj_resp.inline_data[0] & 0x0F) == 1 && adj_resp.inline_u64_hi() != 0 {
                adj_resp.inline_u64_hi()
            } else {
                adj_resp.inline_u64_lo()
            }
        });
        let gid = gid_opt.map_or(0, |gid_resp| {
            if (gid_resp.inline_data[0] & 0x0F) == 1
                && (gid_resp.inline_u64_hi() != 0 || read_le_u32(&gid_resp.inline_data, 4) == 0)
            {
                read_le_u32(&gid_resp.inline_data, 8)
            } else {
                read_le_u32(&gid_resp.inline_data, 0)
            }
        });
        let slice_mode = sys_opt.map_or(1, |r| read_le_u32(&r.inline_data, 0));
        let ctx_status = ctx_opt.map_or(1, |r| r.inline_u64_lo());
        let duty = thr_opt
            .map_or(100, |r| read_le_u32(&r.inline_data, 0))
            .max(100);

        Ok(DiscoveredVfAttributes {
            slice_configuration_mode: slice_mode,
            host_sync_flag_start: sf_start,
            host_sync_flag_count: sf_count,
            total_hbm_bytes: tot_hbm,
            adjusted_hbm_bytes: adj_hbm,
            global_chip_id: gid,
            context_status: ctx_status,
            active_duty_cycle_percent: duty,
        })
    }

    /// Submits a typed hardware DMA transfer (`H2D`, `D2H`, `D2D`, `Host <-> SMEM/IMEM`) via `DmaCommand`.
    ///
    /// # Arguments
    ///
    /// * `req` - [`FwDmaDescriptorRequest`] specifying endpoints, byte length, and optional `SyncFlag`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if encoding or firmware execution fails.
    pub fn submit_dma(&mut self, req: &FwDmaDescriptorRequest) -> LibTpuResult<ResponseQueueEntry> {
        let cmd = encode_dma_command(req)?;
        self.submit_sync(cmd)
    }

    /// Reads or writes an architectural core resource (`PC`, `PROGRAM_LOCATION`, `IMEM`, `SMEM`, `CoreState`).
    ///
    /// # Arguments
    ///
    /// * `core` - Target [`DeepseaFwCoreType`].
    /// * `resource` - Target [`FwArchitecturalResource`].
    /// * `is_write` - `true` for write, `false` for read.
    /// * `device_word_offset` - Starting 4-byte word offset.
    /// * `host_iova` - IOMMU-mapped host buffer IOVA.
    /// * `byte_len` - Transfer size in bytes.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if firmware rejects or times out on the command.
    pub fn submit_indirect_state(
        &mut self,
        core: DeepseaFwCoreType,
        resource: FwArchitecturalResource,
        is_write: bool,
        device_word_offset: u64,
        host_iova: u64,
        byte_len: u32,
    ) -> LibTpuResult<ResponseQueueEntry> {
        self.submit_sync(encode_indirect_state_command(
            core,
            resource,
            is_write,
            device_word_offset,
            host_iova,
            byte_len,
        ))
    }

    /// Issues a `FirmwareRunControlCommand` (`Halt`, `Run`, `Reset`, `SingleStep`) to `core`.
    ///
    /// # Arguments
    ///
    /// * `core` - Target [`DeepseaFwCoreType`].
    /// * `action` - [`FwRunControlAction`].
    /// * `clear_error` - Whether to clear latched core halt errors.
    /// * `steps` - Single-step count when `action == SingleStep`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if firmware command execution fails.
    pub fn control_core(
        &mut self,
        core: DeepseaFwCoreType,
        action: FwRunControlAction,
        clear_error: bool,
        steps: u32,
    ) -> LibTpuResult<ResponseQueueEntry> {
        self.submit_sync(encode_run_control_command(core, action, clear_error, steps))
    }

    /// Programs `core`'s hardware `PC` via `FirmwareRunControlCommand(SetProgramCounter = 6)`
    /// (`AsyncCore::SetProgramCounter` @ `0x13150360`).
    ///
    /// # Arguments
    ///
    /// * `core` - Target [`DeepseaFwCoreType`].
    /// * `pc` - Target program counter (`0` for `IMEM` entry).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if firmware command execution fails.
    pub fn set_core_program_counter(
        &mut self,
        core: DeepseaFwCoreType,
        pc: u64,
    ) -> LibTpuResult<ResponseQueueEntry> {
        self.submit_sync(encode_run_control_command_u64(
            core,
            FwRunControlAction::SetProgramCounter,
            pc,
        ))
    }

    /// Queries `FirmwareRunStatusCommand` (`opcode = 11`) for `core` and returns `(is_running, raw_lo)`
    /// using `kCoreStateMap` (`@ .rodata 0x0481d457` in `libtpu.so` `v0.0.55`:
    /// `fw_state == 3 -> CoreState::RUNNING (0)`, `fw_state == 2 -> HALTED (2)`,
    /// `fw_state == 1 -> RESET/STOPPED (1)`, `fw_state == 4 -> FATAL_HALTED (3)`).
    ///
    /// # Arguments
    ///
    /// * `core` - Target [`DeepseaFwCoreType`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if firmware command execution fails.
    pub fn query_core_run_status_with_raw(
        &mut self,
        core: DeepseaFwCoreType,
    ) -> LibTpuResult<(bool, u64)> {
        let resp = self.submit_sync(encode_run_status_command(core))?;
        let lo = resp.inline_u64_lo();
        if (lo & 0x0F) == 1 && ((lo >> 8) & 0xFF) != 0 {
            let fw_state = (lo >> 8) & 0xFF;
            return Ok((fw_state == 3, lo));
        }
        Ok((lo != 0, lo))
    }

    /// Queries `FirmwareRunStatusCommand` (`opcode = 11`) for `core` and returns `1` when
    /// running (`fw_state == 3` in `kCoreStateMap` `@ 0x0481d457`) or `0` when halted/reset
    /// (`fw_state` in `{1, 2, 4}`).
    ///
    /// # Arguments
    ///
    /// * `core` - Target [`DeepseaFwCoreType`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if firmware command execution fails.
    pub fn query_core_run_status(&mut self, core: DeepseaFwCoreType) -> LibTpuResult<u64> {
        let (running, _raw_lo) = self.query_core_run_status_with_raw(core)?;
        Ok(u64::from(running))
    }

    /// Reads, writes, or increments a hardware `SyncFlag` via `SyncFlagCommand` (`opcode = 6`).
    ///
    /// # Arguments
    ///
    /// * `sflag_core_id` - `ConvertSyncFlagCore` target (`1=TC`, `2=SC`, `3`/`4=Host`).
    /// * `core_index` - Zero-based core index (`0..4`).
    /// * `word_offset` - `16`-bit `SyncFlag` word offset.
    /// * `op` - [`FwSyncFlagOp`].
    /// * `value` - `32`-bit write or increment value.
    /// * `done_bit` - `done` flag value.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if firmware command execution fails.
    pub fn mutate_sync_flag(
        &mut self,
        sflag_core_id: u8,
        core_index: u8,
        word_offset: u16,
        op: FwSyncFlagOp,
        value: u32,
        done_bit: bool,
    ) -> LibTpuResult<(u32, bool)> {
        let resp = self.submit_sync(encode_sync_flag_command(
            sflag_core_id,
            core_index,
            word_offset,
            op,
            value,
            done_bit,
        ))?;
        if (resp.inline_data[0] & 0x0F) == 1 {
            Ok((
                read_le_u32(&resp.inline_data, 4),
                ((resp.inline_data[0] & 0x10) != 0) || (resp.inline_data[8] != 0),
            ))
        } else {
            Ok((
                read_le_u32(&resp.inline_data, 0),
                read_le_u32(&resp.inline_data, 4) != 0,
            ))
        }
    }

    /// Rings a direct BAR0 user-space VF `SyncFlag` doorbell (`0x11F08 + idx * 0x10`) on `v5e`/`v5p`.
    ///
    /// # Arguments
    ///
    /// * `doorbell_index` - Doorbell slot (`0..4`).
    /// * `value` - `32`-bit doorbell payload.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `doorbell_index >= 4` or `MMIO` write fails.
    pub fn ring_vxc_doorbell(&self, doorbell_index: u32, value: u32) -> LibTpuResult<()> {
        let off = VfSyncFlagDoorbellOffset::vxc_doorbell(doorbell_index)?;
        self.transport.write_gcsr_u32(0, MmioOffset(off.0), value)
    }

    /// Captures a wire-sync [`VfFirmwareQueueTelemetryProto`] snapshot of this queue's live counters.
    #[must_use]
    pub fn telemetry_proto(&self) -> VfFirmwareQueueTelemetryProto {
        let (cmd_head, resp_tail, _) = self.read_state_page_indices();
        let status = self
            .transport
            .read_gcsr_u32(0, self.offsets.queue_status)
            .unwrap_or(0);
        VfFirmwareQueueTelemetryProto {
            device_id: self.config.device_id.0,
            generation: String::from(self.config.generation.short_name()),
            bar0_queue_base: self.offsets.base_offset.0,
            queue_capacity: self.config.capacity.0,
            queue_status_flags: status,
            cmd_head,
            cmd_tail: self.cmd_tail,
            resp_head: self.resp_head,
            resp_tail,
            submitted_commands: self.submitted_commands,
            completed_responses: self.completed_responses,
            last_firmware_ticks: self.last_firmware_ticks,
        }
    }

    /// Closes the VF `FirmwareQueue` (`bit 0`: `1 -> 0`), clears BAR0 ring address registers,
    /// releases `device_owner`, and unmaps all 3 IOMMU rings idempotently (`FirmwareQueue::Close` @ `0x1311b640`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if BAR0 MMIO register writes fail during close.
    pub fn close(&mut self) -> LibTpuResult<()> {
        if !self.is_open {
            return Ok(());
        }
        self.is_open = false;
        let _ = self
            .transport
            .write_gcsr_u32(0, self.offsets.firmware_queue_irq.enable, 0);
        let _ = self
            .transport
            .write_gcsr_u32(0, self.offsets.vf_status_change_irq.enable, 0);
        let close_res = self.transport.write_gcsr_u32(
            0,
            self.offsets.queue_control,
            u32::from(FirmwareQueueControlMode::Close),
        );
        if close_res.is_ok() {
            let close_wait = self.config.timeout.min(Duration::from_millis(50));
            let close_deadline = Instant::now() + close_wait;
            while self
                .transport
                .read_gcsr_u32(0, self.offsets.queue_status)
                .is_ok_and(|s| (s & FirmwareQueueStateFlags::OPEN.bits()) != 0)
                && Instant::now() < close_deadline
            {
                std::hint::spin_loop();
            }
        }
        for reg in [
            self.offsets.cmd_addr_hi,
            self.offsets.cmd_addr_lo,
            self.offsets.resp_addr_hi,
            self.offsets.resp_addr_lo,
            self.offsets.state_page_addr_hi,
            self.offsets.state_page_addr_lo,
            self.offsets.device_owner,
        ] {
            let _ = self.transport.write_gcsr_u32(0, reg, 0);
        }
        Self::unmap_all_rings(
            self.syscalls.as_ref(),
            self.config.vfio_container_fd,
            &self.cmd_ring,
            &self.resp_ring,
            &self.state_page,
        );
        close_res
    }
}

impl Drop for VfFirmwareQueue {
    fn drop(&mut self) {
        let _ = self.close();
    }
}
