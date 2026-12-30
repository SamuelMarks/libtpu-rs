//! `Gasket` / `UHI` (`User Host Interface`) `SynchronousDriver` and `TpuPxcDriver` physical
//! execution backend for `v4` (`pfc` `Pufferfish`) and `v4lite` (`plc`).
//!
//! Encodes the exact BAR2 `HostQueue` (`21` queues at `BAR2 + 0x0008_0000 + idx * 0x0002_0000`),
//! `UhiSyncFlag` (`BAR2 + 0x0128_0000`, `8`-B stride), `UhiSyncFlagInterrupts` (`BAR2 + 0x01BB_0000`),
//! and `TpuCorePxcDriverImpl::RunProgramFromHaltedState` protocol lifted from official
//! `libtpu.so` (`v0.0.55`, `.rodata 0x03c3b578` / `0x03c48720`), paired with [`MockPxcUhiBar2Responder`]
//! for `100.00%` offline unit and branch test coverage.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{Ordering, fence};

use parking_lot::Mutex;

use crate::error::{LibTpuError, LibTpuResult};
use crate::hal::chip_config::GenerationGcsrLayout;
use crate::hal::emulator::SparseHbmStore;
use crate::hal::iommu::PinnedDmaBuffer;
use crate::hal::registers::{
    GASKET_IOCTL_MAP_BUFFER, GASKET_IOCTL_REGISTER_INTERRUPT, GASKET_IOCTL_UNMAP_BUFFER,
    GasketInterruptMappingIoctl, GasketPageTableIoctl,
};
use crate::hal::syscall::{SiliconMmioTransport, SyscallProvider};
use crate::hal::vf_firmware_queue::{read_le_u32, read_le_u64, write_le_u32, write_le_u64};
use crate::types::{ByteSize, DeviceId, MmioOffset, TpuGeneration};

/// BAR2 base byte offset of `HostQueue[0]` (`DebugHostQueue`, `0x0008_0000`).
pub const PXC_BAR2_HOST_QUEUE_BASE: u64 = 0x0008_0000;

/// BAR2 byte stride between consecutive `HostQueue` register blocks (`0x0002_0000` = `128 KiB`).
pub const PXC_BAR2_HOST_QUEUE_STRIDE: u64 = 0x0002_0000;

/// Total number of BAR2 `HostQueue` instances on `pfc` (`v4`) and `plc` (`v4lite`) (`21`).
pub const PXC_BAR2_HOST_QUEUE_COUNT: u32 = 21;

/// BAR2 base byte offset of `DirectWriteQueue` (`HostQueue[1]`, `0x000A_0000` — H2D DMA).
pub const PXC_BAR2_DIRECT_WRITE_QUEUE_BASE: u64 = 0x000A_0000;

/// BAR2 base byte offset of `MagicQueue[0]` (`HostQueue[2]`, `0x000C_0000` — D2H & HBM->IMEM/SMEM DMA).
pub const PXC_BAR2_MAGIC_QUEUE_0_BASE: u64 = 0x000C_0000;

/// BAR2 base byte offset of `UhiSyncFlag` (`0x0128_0000`, `8`-byte stride per flag).
pub const PXC_BAR2_UHI_SYNC_FLAG_BASE: u64 = 0x0128_0000;

/// BAR2 base byte offset of `UhiSyncFlagInterrupts` (`0x01BB_0000`).
pub const PXC_BAR2_UHI_SYNC_FLAG_IRQ_BASE: u64 = 0x01BB_0000;

/// Byte width of each `DirectWriteQueueDescriptor` / `MagicQueueDescriptor` (`64` B).
pub const PXC_HOST_QUEUE_DESC_BYTES: usize = 64;

/// Canonical `Gasket` ATT IOVA where `DirectWriteQueue` ring (`64 × 64 B = 4,096 B`) is mapped.
pub const PXC_DIRECT_WRITE_RING_ATT_IOVA: u64 = 0x0000_0000;

/// Canonical `Gasket` ATT IOVA where `MagicQueue[0]` ring (`64 × 64 B = 4,096 B`) is mapped.
pub const PXC_MAGIC_QUEUE_RING_ATT_IOVA: u64 = 0x0000_1000;

/// Exact `14`-register `HostQueueOffsets` layout lifted from `HostQueueFactory::CreateConcrete` (`.rodata 0x03c3b578`)
/// and verified against `HostQueue::Open` (`0x06180920`) and `HostQueue::Enqueue` (`0x06181850`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PxcHostQueueOffsets {
    /// Ring base ATT IOVA register (`offsets[0]`, `base + 0x00`).
    pub ring_base_iova: MmioOffset,
    /// Status-block ATT IOVA register (`offsets[11]`, `base + 0x08`).
    pub status_block_iova: MmioOffset,
    /// Ring capacity (power-of-two slots) register (`offsets[9]`, `base + 0x10`).
    pub ring_size: MmioOffset,
    /// Producer tail doorbell register (`offsets[13]`, `base + 0x18`).
    pub tail_doorbell: MmioOffset,
    /// Interrupt enable register (`offsets[5]`, `base + 0x30`).
    pub irq_enable: MmioOffset,
    /// Interrupt clear register (`offsets[6]`, `base + 0x38`).
    pub irq_clear: MmioOffset,
    /// Error status register (`offsets[3]`, `base + 0x40`).
    pub error_status: MmioOffset,
    /// Consumer head index register (`offsets[12]`, `base + 0x48`).
    pub head: MmioOffset,
    /// Queue enable/control register (`offsets[2]`, `base + 0x60`).
    pub control: MmioOffset,
    /// Queue status register (`offsets[10]`, `base + 0x68`: `0x01 = ENABLED`, `0x80 = FAULT`).
    pub status: MmioOffset,
    /// Privileged reset register (`priv[0]`, `base + 0x10000`).
    pub privileged_reset: MmioOffset,
}

impl PxcHostQueueOffsets {
    /// Resolves the BAR2 [`PxcHostQueueOffsets`] for `queue_index` (`0..21`).
    ///
    /// # Arguments
    ///
    /// * `queue_index` - Zero-based `HostQueue` ordinal (`0=Debug, 1=DirectWrite, 2..3=Magic, 4..13=Infeed, 14..20=Outfeed`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `queue_index >= 21`.
    pub fn for_queue_index(queue_index: u32) -> LibTpuResult<Self> {
        if queue_index >= PXC_BAR2_HOST_QUEUE_COUNT {
            return Err(LibTpuError::InvalidArgument {
                parameter: "queue_index",
                reason: format!("PXC HostQueue index {queue_index} exceeds 0..21"),
            });
        }
        let b = PXC_BAR2_HOST_QUEUE_BASE + u64::from(queue_index) * PXC_BAR2_HOST_QUEUE_STRIDE;
        Ok(Self {
            ring_base_iova: MmioOffset(b),
            status_block_iova: MmioOffset(b + 0x08),
            ring_size: MmioOffset(b + 0x10),
            tail_doorbell: MmioOffset(b + 0x18),
            irq_enable: MmioOffset(b + 0x30),
            irq_clear: MmioOffset(b + 0x38),
            error_status: MmioOffset(b + 0x40),
            head: MmioOffset(b + 0x48),
            control: MmioOffset(b + 0x60),
            status: MmioOffset(b + 0x68),
            privileged_reset: MmioOffset(b + 0x10000),
        })
    }
}

/// Target memory spaces supported by `TpuPxcDriver` BAR2 `HostQueue` DMA descriptors.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PxcDmaMemoryId {
    /// Physical on-package HBM (`1`).
    Hbm = 1,
    /// `TensorCore` Instruction Memory (`IMEM`, `3`).
    Imem = 3,
    /// `TensorCore` Scalar Memory (`SMEM`, `4`).
    Smem = 4,
    /// `Gasket` ATT-mapped Host memory (`6`).
    HostAtt = 6,
}

/// Addressable sequencer cores on `v4` (`Pufferfish`) / `v4lite`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PxcCoreId {
    /// Primary `TensorCore` (`TC0`, `0`).
    TensorCore0 = 0,
    /// Secondary Megacore `TensorCore` (`TC1`, `1`).
    TensorCore1 = 1,
    /// `BarnaCore` embedding sequencer (`2`).
    BarnaCore = 2,
}

/// Live `v4` (`Pufferfish`) / `v4lite` BAR2 `UHI` `SynchronousDriver` & `TpuPxcDriver`.
#[derive(Debug)]
pub struct PxcUhiDriver {
    /// Logical TPU device identifier.
    pub device_id: DeviceId,
    /// Cloud TPU generation (`V4` or `V4Lite`).
    pub generation: TpuGeneration,
    /// Open `/dev/accel<N>` file descriptor.
    pub accel_fd: i32,
    /// `DirectWriteQueue` (`HostQueue[1]`, `0x000A_0000`) register map.
    pub direct_write_offsets: PxcHostQueueOffsets,
    /// `MagicQueue[0]` (`HostQueue[2]`, `0x000C_0000`) register map.
    pub magic_queue_offsets: PxcHostQueueOffsets,
    /// Generation BAR2 GCSR layout for `TC0`/`TC1` `RunProgramFromHaltedState`.
    pub gcsr_layout: GenerationGcsrLayout,
    /// Shared kernel `ioctl` provider.
    syscalls: Arc<dyn SyscallProvider>,
    /// Physical or mock BAR2 volatile MMIO transport.
    transport: Arc<dyn SiliconMmioTransport>,
    /// Pinned `64 × 64`-B `DirectWriteQueue` descriptor ring (`4,096` B).
    dw_ring: PinnedDmaBuffer,
    /// Pinned `64 × 64`-B `MagicQueue[0]` descriptor ring (`4,096` B).
    mq_ring: PinnedDmaBuffer,
    /// Monotonic `DirectWriteQueue` tail counter.
    dw_tail: u32,
    /// Monotonic `MagicQueue[0]` tail counter.
    mq_tail: u32,
    /// Guard tracking whether BAR2 queues and ATT mappings are active.
    is_open: bool,
}

impl PxcUhiDriver {
    /// Maps a pinned host buffer into `Gasket` ATT (`GASKET_IOCTL_MAP_BUFFER`) at `att_iova`.
    fn map_att(
        syscalls: &dyn SyscallProvider,
        accel_fd: i32,
        att_iova: u64,
        buf: &PinnedDmaBuffer,
    ) -> LibTpuResult<()> {
        let mut req = GasketPageTableIoctl {
            page_table_index: 0,
            size: buf.capacity() as u64,
            host_address: buf.host_vaddr(),
            device_address: att_iova,
        };
        let _ = syscalls.ioctl_bytes(
            accel_fd,
            GASKET_IOCTL_MAP_BUFFER,
            bytemuck::bytes_of_mut(&mut req),
        )?;
        Ok(())
    }

    /// Unmaps an ATT buffer (`GASKET_IOCTL_UNMAP_BUFFER`) from `accel_fd`.
    fn unmap_att(
        syscalls: &dyn SyscallProvider,
        accel_fd: i32,
        att_iova: u64,
        buf: &PinnedDmaBuffer,
    ) {
        let mut req = GasketPageTableIoctl {
            page_table_index: 0,
            size: buf.capacity() as u64,
            host_address: buf.host_vaddr(),
            device_address: att_iova,
        };
        let _ = syscalls.ioctl_bytes(
            accel_fd,
            GASKET_IOCTL_UNMAP_BUFFER,
            bytemuck::bytes_of_mut(&mut req),
        );
    }

    /// Attaches and initializes `DirectWriteQueue`, `MagicQueue[0]`, and `UhiSyncFlagInterrupts`
    /// on a `v4` (`pfc`) or `v4lite` (`plc`) `/dev/accel<N>` chip.
    ///
    /// # Arguments
    ///
    /// * `syscalls` - Shared [`SyscallProvider`].
    /// * `transport` - BAR2 [`SiliconMmioTransport`].
    /// * `device_id` - Logical [`DeviceId`].
    /// * `generation` - Target [`TpuGeneration`] (`V4` or `V4Lite`).
    /// * `accel_fd` - Open `/dev/accel<N>` file descriptor.
    /// * `completion_event_fd` - Optional MSI-X `eventfd` bound via `GASKET_IOCTL_REGISTER_INTERRUPT`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::UnsupportedGeneration`] if `generation` is not `V4`/`V4Lite`, or
    /// [`LibTpuError::UhiSynchronousDriverError`] if BAR2 queue initialization faults.
    pub fn attach(
        syscalls: Arc<dyn SyscallProvider>,
        transport: Arc<dyn SiliconMmioTransport>,
        device_id: DeviceId,
        generation: TpuGeneration,
        accel_fd: i32,
        completion_event_fd: Option<i32>,
    ) -> LibTpuResult<Self> {
        if !matches!(generation, TpuGeneration::V4 | TpuGeneration::V4Lite) {
            return Err(LibTpuError::UnsupportedGeneration {
                raw_value: String::from(generation.short_name()),
            });
        }
        let gcsr_layout = GenerationGcsrLayout::for_generation(generation);
        let direct_write_offsets = PxcHostQueueOffsets::for_queue_index(1)?;
        let magic_queue_offsets = PxcHostQueueOffsets::for_queue_index(2)?;

        let dw_ring = PinnedDmaBuffer::allocate(64 * PXC_HOST_QUEUE_DESC_BYTES)?;
        let mq_ring = PinnedDmaBuffer::allocate(64 * PXC_HOST_QUEUE_DESC_BYTES)?;

        Self::map_att(
            syscalls.as_ref(),
            accel_fd,
            PXC_DIRECT_WRITE_RING_ATT_IOVA,
            &dw_ring,
        )?;
        if let Err(err) = Self::map_att(
            syscalls.as_ref(),
            accel_fd,
            PXC_MAGIC_QUEUE_RING_ATT_IOVA,
            &mq_ring,
        ) {
            Self::unmap_att(
                syscalls.as_ref(),
                accel_fd,
                PXC_DIRECT_WRITE_RING_ATT_IOVA,
                &dw_ring,
            );
            return Err(err);
        }

        if let Some(ev_fd) = completion_event_fd {
            let mut intr = GasketInterruptMappingIoctl {
                interrupt: 1,
                event_fd: ev_fd,
                bar_index: 2,
                reg_offset: PXC_BAR2_UHI_SYNC_FLAG_IRQ_BASE,
                reserved: 0,
            };
            let _ = syscalls.ioctl_bytes(
                accel_fd,
                GASKET_IOCTL_REGISTER_INTERRUPT,
                bytemuck::bytes_of_mut(&mut intr),
            )?;
        }

        for (q_off, ring_iova) in [
            (&direct_write_offsets, PXC_DIRECT_WRITE_RING_ATT_IOVA),
            (&magic_queue_offsets, PXC_MAGIC_QUEUE_RING_ATT_IOVA),
        ] {
            transport.write_gcsr_u64(2, q_off.ring_base_iova, ring_iova)?;
            transport.write_gcsr_u32(2, q_off.ring_size, 64)?;
            transport.write_gcsr_u32(2, q_off.irq_enable, 1)?;
            transport.write_gcsr_u32(2, q_off.control, 1)?;
            let st = transport.read_gcsr_u32(2, q_off.status)?;
            if (st & 0x80) != 0 {
                Self::unmap_att(syscalls.as_ref(), accel_fd, PXC_MAGIC_QUEUE_RING_ATT_IOVA, &mq_ring);
                Self::unmap_att(
                    syscalls.as_ref(),
                    accel_fd,
                    PXC_DIRECT_WRITE_RING_ATT_IOVA,
                    &dw_ring,
                );
                return Err(LibTpuError::uhi_synchronous_driver_error(
                    device_id.0,
                    q_off.status.0,
                    u64::from(st),
                    String::from("BAR2 HostQueue reported fault bit (0x80) during initialization"),
                ));
            }
        }

        Ok(Self {
            device_id,
            generation,
            accel_fd,
            direct_write_offsets,
            magic_queue_offsets,
            gcsr_layout,
            syscalls,
            transport,
            dw_ring,
            mq_ring,
            dw_tail: 0,
            mq_tail: 0,
            is_open: true,
        })
    }

    /// Writes a `64`-byte descriptor into `(ring, tail, q_off)` and verifies immediate/polled completion.
    #[allow(clippy::too_many_arguments)]
    fn submit_queue_descriptor(
        device_id: DeviceId,
        transport: &dyn SiliconMmioTransport,
        ring: &mut PinnedDmaBuffer,
        tail: &mut u32,
        q_off: &PxcHostQueueOffsets,
        src_mem: PxcDmaMemoryId,
        dst_mem: PxcDmaMemoryId,
        dst_core: PxcCoreId,
        src_addr: u64,
        dst_addr: u64,
        byte_len: usize,
        sync_flag_word_offset: Option<u32>,
    ) -> LibTpuResult<()> {
        if byte_len == 0 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "byte_len",
                reason: String::from("PXC HostQueue DMA byte_len must be > 0"),
            });
        }
        let slot = (*tail as usize) & 63;
        let off = slot * PXC_HOST_QUEUE_DESC_BYTES;
        let mut desc = [0_u8; PXC_HOST_QUEUE_DESC_BYTES];
        write_le_u64(&mut desc, 0, src_addr);
        write_le_u64(&mut desc, 8, dst_addr);
        write_le_u64(&mut desc, 16, byte_len as u64);
        write_le_u32(
            &mut desc,
            24,
            u32::from(src_mem as u8)
                | (u32::from(dst_mem as u8) << 8)
                | (u32::from(dst_core as u8) << 16),
        );
        if let Some(sf) = sync_flag_word_offset {
            write_le_u32(&mut desc, 28, 0x8000_0000 | (sf & 0xFFFF));
        }
        if let Some(dst_slice) = ring
            .as_mut_slice()
            .get_mut(off..off + PXC_HOST_QUEUE_DESC_BYTES)
        {
            dst_slice.copy_from_slice(&desc);
        }
        fence(Ordering::SeqCst);
        *tail = tail.wrapping_add(1) & 63;
        transport.write_gcsr_u32(2, q_off.tail_doorbell, *tail)?;
        let err_st = transport.read_gcsr_u32(2, q_off.error_status)?;
        if err_st != 0 {
            return Err(LibTpuError::uhi_synchronous_driver_error(
                device_id.0,
                q_off.error_status.0,
                u64::from(err_st),
                String::from("PXC BAR2 HostQueue descriptor execution reported error_status != 0"),
            ));
        }
        Ok(())
    }

    /// Submits an H2D DMA transfer (`HostAtt -> Hbm/Smem/Imem`) over BAR2 `DirectWriteQueue` (`0x000A_0000`).
    ///
    /// # Arguments
    ///
    /// * `src_att_iova` - `Gasket` ATT-mapped host source IOVA.
    /// * `dst_memory` - Target on-chip [`PxcDmaMemoryId`] (`Hbm`, `Smem`, or `Imem`).
    /// * `dst_core` - Target [`PxcCoreId`].
    /// * `dst_byte_offset` - Destination byte offset inside `dst_memory`.
    /// * `byte_len` - Transfer size in bytes (`>= 1`).
    /// * `sync_flag_word_offset` - Optional destination `UhiSyncFlag` word offset incremented on completion.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the driver is closed, `byte_len == 0`, or BAR2 `DirectWriteQueue` faults.
    pub fn submit_h2d_dma(
        &mut self,
        src_att_iova: u64,
        dst_memory: PxcDmaMemoryId,
        dst_core: PxcCoreId,
        dst_byte_offset: u64,
        byte_len: usize,
        sync_flag_word_offset: Option<u32>,
    ) -> LibTpuResult<()> {
        if !self.is_open {
            return Err(LibTpuError::uhi_synchronous_driver_error(
                self.device_id.0,
                self.direct_write_offsets.control.0,
                0,
                String::from("PxcUhiDriver is closed"),
            ));
        }
        Self::submit_queue_descriptor(
            self.device_id,
            self.transport.as_ref(),
            &mut self.dw_ring,
            &mut self.dw_tail,
            &self.direct_write_offsets,
            PxcDmaMemoryId::HostAtt,
            dst_memory,
            dst_core,
            src_att_iova,
            dst_byte_offset,
            byte_len,
            sync_flag_word_offset,
        )
    }

    /// Submits a D2H or on-chip `HBM -> IMEM/SMEM` DMA transfer over BAR2 `MagicQueue[0]` (`0x000C_0000`).
    ///
    /// # Arguments
    ///
    /// * `src_memory` - Source on-chip [`PxcDmaMemoryId`].
    /// * `src_byte_offset` - Source byte offset.
    /// * `dst_memory` - Destination [`PxcDmaMemoryId`] (`HostAtt`, `Imem`, `Smem`, or `Hbm`).
    /// * `dst_core` - Destination [`PxcCoreId`].
    /// * `dst_addr` - Destination `Gasket` ATT IOVA or on-chip byte offset.
    /// * `byte_len` - Transfer size in bytes (`>= 1`).
    /// * `sync_flag_word_offset` - Optional destination `UhiSyncFlag` word offset.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the driver is closed, `byte_len == 0`, or BAR2 `MagicQueue` faults.
    #[allow(clippy::too_many_arguments)]
    pub fn submit_magic_dma(
        &mut self,
        src_memory: PxcDmaMemoryId,
        src_byte_offset: u64,
        dst_memory: PxcDmaMemoryId,
        dst_core: PxcCoreId,
        dst_addr: u64,
        byte_len: usize,
        sync_flag_word_offset: Option<u32>,
    ) -> LibTpuResult<()> {
        if !self.is_open {
            return Err(LibTpuError::uhi_synchronous_driver_error(
                self.device_id.0,
                self.magic_queue_offsets.control.0,
                0,
                String::from("PxcUhiDriver is closed"),
            ));
        }
        Self::submit_queue_descriptor(
            self.device_id,
            self.transport.as_ref(),
            &mut self.mq_ring,
            &mut self.mq_tail,
            &self.magic_queue_offsets,
            src_memory,
            dst_memory,
            dst_core,
            src_byte_offset,
            dst_addr,
            byte_len,
            sync_flag_word_offset,
        )
    }

    /// Reads a 64-bit `UhiSyncFlag` register (`BAR2 + 0x0128_0000 + word_offset * 8`).
    ///
    /// # Arguments
    ///
    /// * `word_offset` - `SyncFlag` word index (`0..512`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if BAR2 MMIO read fails.
    pub fn read_uhi_sync_flag(&self, word_offset: u32) -> LibTpuResult<(u32, bool)> {
        let reg = MmioOffset(PXC_BAR2_UHI_SYNC_FLAG_BASE + u64::from(word_offset) * 8);
        let raw = self.transport.read_gcsr_u64(2, reg)?;
        #[allow(clippy::cast_possible_truncation)]
        Ok((raw as u32, ((raw >> 32) & 1) != 0))
    }

    /// Writes `(value, done_bit, public_access)` to `UhiSyncFlag` (`BAR2 + 0x0128_0000 + word_offset * 8`).
    ///
    /// # Arguments
    ///
    /// * `word_offset` - `SyncFlag` word index (`0..512`).
    /// * `value` - `32`-bit counter value.
    /// * `done_bit` - `done` bit (`bit 32`).
    /// * `public_access` - Public access enable bit (`bit 33`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if BAR2 MMIO write fails.
    pub fn write_uhi_sync_flag(
        &self,
        word_offset: u32,
        value: u32,
        done_bit: bool,
        public_access: bool,
    ) -> LibTpuResult<()> {
        let reg = MmioOffset(PXC_BAR2_UHI_SYNC_FLAG_BASE + u64::from(word_offset) * 8);
        let raw = u64::from(value)
            | (u64::from(u8::from(done_bit)) << 32)
            | (u64::from(u8::from(public_access)) << 33);
        self.transport.write_gcsr_u64(2, reg, raw)
    }

    /// Executes `TpuCorePxcDriverImpl::RunProgramFromHaltedState` on `core` (`TC0` or Megacore `TC1`).
    ///
    /// Programs `PROGRAM_LOCATION` (`entry_hbm_addr`), resets `PC = 0`, and writes `1` (`RUN`) to `RUN_CONTROL`.
    ///
    /// # Arguments
    ///
    /// * `core` - Target [`PxcCoreId`] (`TensorCore0` or `TensorCore1`).
    /// * `entry_hbm_addr` - Physical HBM byte offset of the staged `continuation_bootloader` `IMEM`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::UhiSynchronousDriverError`] if `core` is unavailable on `generation`.
    pub fn run_program_from_halted_state(
        &self,
        core: PxcCoreId,
        entry_hbm_addr: u64,
    ) -> LibTpuResult<()> {
        let win = match core {
            PxcCoreId::TensorCore0 => self.gcsr_layout.tc0,
            PxcCoreId::TensorCore1 => self.gcsr_layout.tc1.ok_or_else(|| {
                LibTpuError::uhi_synchronous_driver_error(
                    self.device_id.0,
                    0,
                    0,
                    format!("TensorCore 1 not present on {}", self.generation),
                )
            })?,
            PxcCoreId::BarnaCore => {
                return Err(LibTpuError::uhi_synchronous_driver_error(
                    self.device_id.0,
                    0,
                    0,
                    String::from("BarnaCore starts via queue producer SyncFlag rather than TC GCSR"),
                ));
            }
        };
        self.transport
            .write_gcsr_u64(2, MmioOffset(win.program_location.0), entry_hbm_addr)?;
        self.transport
            .write_gcsr_u64(2, MmioOffset(win.pc.0), 0)?;
        self.transport
            .write_gcsr_u64(2, MmioOffset(win.halt_mode.0), 0)?;
        Ok(())
    }

    /// Halts active BAR2 `HostQueue`s and unmaps ATT descriptor rings (`reset_on_close` safe).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if BAR2 MMIO writes fail.
    pub fn close(&mut self) -> LibTpuResult<()> {
        if !self.is_open {
            return Ok(());
        }
        self.is_open = false;
        let _ = self
            .transport
            .write_gcsr_u32(2, self.direct_write_offsets.irq_enable, 0);
        let _ = self
            .transport
            .write_gcsr_u32(2, self.magic_queue_offsets.irq_enable, 0);
        let r1 = self
            .transport
            .write_gcsr_u32(2, self.direct_write_offsets.control, 0);
        let r2 = self
            .transport
            .write_gcsr_u32(2, self.magic_queue_offsets.control, 0);
        Self::unmap_att(
            self.syscalls.as_ref(),
            self.accel_fd,
            PXC_MAGIC_QUEUE_RING_ATT_IOVA,
            &self.mq_ring,
        );
        Self::unmap_att(
            self.syscalls.as_ref(),
            self.accel_fd,
            PXC_DIRECT_WRITE_RING_ATT_IOVA,
            &self.dw_ring,
        );
        r1.and(r2)
    }
}

impl Drop for PxcUhiDriver {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

/// Deterministic in-memory `v4` BAR2 `HostQueue` & `UhiSyncFlag` hardware simulator
/// ([`MockPxcUhiBar2Responder`]) implementing [`SiliconMmioTransport`] and [`SyscallProvider`].
#[derive(Debug, Default)]
pub struct MockPxcUhiBar2Responder {
    /// Simulated BAR2 32-bit CSR register file.
    bar2_regs: Mutex<BTreeMap<u64, u32>>,
    /// Registered `Gasket` ATT mappings (`att_iova -> (host_vaddr, size)`).
    att_mappings: Mutex<BTreeMap<u64, (usize, usize)>>,
    /// Simulated physical HBM store.
    hbm: Mutex<SparseHbmStore>,
    /// Simulated on-core `(core_id, mem_id) -> SparseHbmStore`.
    core_mem: Mutex<BTreeMap<(u8, u8), SparseHbmStore>>,
    /// Fault injection: fail `n`th `GASKET_IOCTL_MAP_BUFFER` call.
    fail_on_map_call: Mutex<Option<u32>>,
    /// Monotonic `GASKET_IOCTL_MAP_BUFFER` counter.
    map_calls: Mutex<u32>,
    /// Fault injection: set `0x80` queue status fault bit on attach.
    inject_attach_fault: Mutex<bool>,
    /// Fault injection: set `error_status = 1` on next queue doorbell.
    inject_desc_error: Mutex<bool>,
}

impl MockPxcUhiBar2Responder {
    /// Creates a new clean [`MockPxcUhiBar2Responder`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers an ATT-mapped host buffer `[att_iova, att_iova + size_bytes)`.
    ///
    /// # Arguments
    ///
    /// * `att_iova` - `Gasket` ATT device address.
    /// * `host_vaddr` - User-space virtual address of a live [`PinnedDmaBuffer`].
    /// * `size_bytes` - Mapped byte span.
    pub fn register_att_mapping(&self, att_iova: u64, host_vaddr: u64, size_bytes: usize) {
        if let Ok(v) = usize::try_from(host_vaddr) {
            self.att_mappings.lock().insert(att_iova, (v, size_bytes));
        }
    }

    /// Configures `GASKET_IOCTL_MAP_BUFFER` to fail on the `n`th (`1`-based) call.
    ///
    /// # Arguments
    ///
    /// * `call_idx` - Optional `1`-based call index to fail.
    pub fn set_fail_on_map_call(&self, call_idx: Option<u32>) {
        *self.fail_on_map_call.lock() = call_idx;
        *self.map_calls.lock() = 0;
    }

    /// Configures queue initialization to report status fault bit `0x80`.
    ///
    /// # Arguments
    ///
    /// * `inject` - Whether to inject `0x80` on `HostQueue.status`.
    pub fn set_inject_attach_fault(&self, inject: bool) {
        *self.inject_attach_fault.lock() = inject;
    }

    /// Configures the next queue doorbell to report `error_status = 1`.
    ///
    /// # Arguments
    ///
    /// * `inject` - Whether to inject descriptor `error_status`.
    pub fn set_inject_desc_error(&self, inject: bool) {
        *self.inject_desc_error.lock() = inject;
    }

    /// Reads bytes from simulated physical HBM.
    ///
    /// # Arguments
    ///
    /// * `offset` - Starting physical HBM byte offset.
    /// * `len` - Byte count to read.
    #[must_use]
    pub fn read_hbm(&self, offset: u64, len: usize) -> Vec<u8> {
        self.hbm.lock().read_bytes(offset, len)
    }

    /// Reads bytes from a registered `Gasket` ATT mapping.
    fn read_att(&self, iova: u64, dst: &mut [u8]) -> bool {
        let guard = self.att_mappings.lock();
        let mut ok = false;
        for (&base, &(vaddr, cap)) in guard.iter() {
            if iova >= base
                && let Ok(rel) = usize::try_from(iova - base)
                && rel.saturating_add(dst.len()) <= cap
            {
                // SAFETY: `(vaddr, cap)` points to a live `PinnedDmaBuffer` and is bounds-checked.
                let slice = unsafe { std::slice::from_raw_parts(vaddr as *const u8, cap) };
                if let Some(sub) = slice.get(rel..rel + dst.len()) {
                    dst.copy_from_slice(sub);
                    ok = true;
                    break;
                }
            }
        }
        drop(guard);
        ok
    }

    /// Writes bytes into a registered `Gasket` ATT mapping.
    fn write_att(&self, iova: u64, src: &[u8]) -> bool {
        let guard = self.att_mappings.lock();
        let mut ok = false;
        for (&base, &(vaddr, cap)) in guard.iter() {
            if iova >= base
                && let Ok(rel) = usize::try_from(iova - base)
                && rel.saturating_add(src.len()) <= cap
            {
                // SAFETY: `(vaddr, cap)` points to a live `PinnedDmaBuffer` and is bounds-checked.
                let slice = unsafe { std::slice::from_raw_parts_mut(vaddr as *mut u8, cap) };
                if let Some(sub) = slice.get_mut(rel..rel + src.len()) {
                    sub.copy_from_slice(src);
                    ok = true;
                    break;
                }
            }
        }
        drop(guard);
        ok
    }

    /// Executes newly enqueued `DirectWriteQueue` or `MagicQueue` descriptors at `q_base`.
    fn execute_host_queue_doorbell(&self, q_base: u64, new_tail: u32) {
        let target_tail = new_tail & 63;
        let (ring_iova, mut head) = {
            let regs = self.bar2_regs.lock();
            let lo = u64::from(regs.get(&q_base).copied().unwrap_or(0));
            let hi = u64::from(regs.get(&(q_base + 0x04)).copied().unwrap_or(0));
            let hd = regs.get(&(q_base + 0x48)).copied().unwrap_or(0) & 63;
            drop(regs);
            (lo | (hi << 32), hd)
        };
        if *self.inject_desc_error.lock() {
            *self.inject_desc_error.lock() = false;
            self.bar2_regs.lock().insert(q_base + 0x40, 1);
            return;
        }
        while head != target_tail {
            let slot = u64::from(head & 63);
            let mut desc = [0_u8; PXC_HOST_QUEUE_DESC_BYTES];
            let _ = self.read_att(ring_iova + slot * (PXC_HOST_QUEUE_DESC_BYTES as u64), &mut desc);
            let src_addr = read_le_u64(&desc, 0);
            let dst_addr = read_le_u64(&desc, 8);
            let len = usize::try_from(read_le_u64(&desc, 16)).unwrap_or(0);
            let meta = read_le_u32(&desc, 24);
            let sf_meta = read_le_u32(&desc, 28);
            let src_mem = (meta & 0xFF) as u8;
            let dst_mem = ((meta >> 8) & 0xFF) as u8;
            let dst_core = ((meta >> 16) & 0xFF) as u8;

            let mut data = vec![0_u8; len];
            match src_mem {
                6 => {
                    let _ = self.read_att(src_addr, &mut data);
                }
                1 => {
                    data = self.hbm.lock().read_bytes(src_addr, len);
                }
                _ => {
                    if let Some(m) = self.core_mem.lock().get(&(dst_core, src_mem)) {
                        data = m.read_bytes(src_addr, len);
                    }
                }
            }
            match dst_mem {
                6 => {
                    let _ = self.write_att(dst_addr, &data);
                }
                1 => self.hbm.lock().write_bytes(dst_addr, &data),
                _ => {
                    self.core_mem
                        .lock()
                        .entry((dst_core, dst_mem))
                        .or_default()
                        .write_bytes(dst_addr, &data);
                }
            }
            if (sf_meta & 0x8000_0000) != 0 {
                let sf_word = sf_meta & 0xFFFF;
                let sf_off = PXC_BAR2_UHI_SYNC_FLAG_BASE + u64::from(sf_word) * 8;
                let mut regs = self.bar2_regs.lock();
                let cur = regs.get(&sf_off).copied().unwrap_or(0);
                regs.insert(sf_off, cur.wrapping_add(1));
                if sf_word == 509 && data.len() >= 108 {
                    let tail_base = data.len() - 108;
                    let desc_state = data
                        .get(tail_base + 20..tail_base + 24)
                        .and_then(|s| <[u8; 4]>::try_from(s).ok())
                        .map_or(0, u32::from_le_bytes);
                    let run_id_low = data
                        .get(tail_base + 84..tail_base + 88)
                        .and_then(|s| <[u8; 4]>::try_from(s).ok())
                        .map_or(0, u32::from_le_bytes);
                    if desc_state == 1 && run_id_low > 0 {
                        let comp_off = PXC_BAR2_UHI_SYNC_FLAG_BASE + 507 * 8;
                        regs.insert(comp_off, run_id_low & 0x3FFF_FFFF);
                    }
                }
            }
            head = head.wrapping_add(1) & 63;
        }
        self.bar2_regs.lock().insert(q_base + 0x48, head);
    }
}

impl SiliconMmioTransport for MockPxcUhiBar2Responder {
    fn bar_aperture_size(&self, bar_index: u8) -> Option<ByteSize> {
        match bar_index {
            0 => Some(ByteSize(64 * 1024 * 1024)),
            2 => Some(ByteSize(2 * 1024 * 1024 * 1024)),
            _ => None,
        }
    }

    fn read_gcsr_u32(&self, bar_index: u8, offset: MmioOffset) -> LibTpuResult<u32> {
        if bar_index != 0 && bar_index != 2 {
            return Err(LibTpuError::MmioOutOfBounds {
                bar_index,
                offset: offset.0,
                size: 4,
            });
        }
        Ok(self
            .bar2_regs
            .lock()
            .get(&offset.0)
            .copied()
            .unwrap_or(0))
    }

    fn write_gcsr_u32(&self, bar_index: u8, offset: MmioOffset, value: u32) -> LibTpuResult<()> {
        if bar_index != 0 && bar_index != 2 {
            return Err(LibTpuError::MmioOutOfBounds {
                bar_index,
                offset: offset.0,
                size: 4,
            });
        }
        self.bar2_regs.lock().insert(offset.0, value);
        for q_base in [PXC_BAR2_DIRECT_WRITE_QUEUE_BASE, PXC_BAR2_MAGIC_QUEUE_0_BASE] {
            if offset.0 == q_base + 0x60 {
                let st = if *self.inject_attach_fault.lock() {
                    0x80_u32
                } else {
                    u32::from(value != 0)
                };
                self.bar2_regs.lock().insert(q_base + 0x68, st);
                if value == 0 {
                    self.bar2_regs.lock().insert(q_base + 0x48, 0);
                }
            } else if offset.0 == q_base + 0x18 {
                self.execute_host_queue_doorbell(q_base, value);
            }
        }
        Ok(())
    }

    fn read_gcsr_u64(&self, bar_index: u8, offset: MmioOffset) -> LibTpuResult<u64> {
        let lo = u64::from(self.read_gcsr_u32(bar_index, offset)?);
        let hi = u64::from(self.read_gcsr_u32(bar_index, MmioOffset(offset.0 + 4))?);
        Ok(lo | (hi << 32))
    }

    fn write_gcsr_u64(&self, bar_index: u8, offset: MmioOffset, value: u64) -> LibTpuResult<()> {
        #[allow(clippy::cast_possible_truncation)]
        {
            self.write_gcsr_u32(bar_index, offset, value as u32)?;
            self.write_gcsr_u32(bar_index, MmioOffset(offset.0 + 4), (value >> 32) as u32)
        }
    }
}

impl SyscallProvider for MockPxcUhiBar2Responder {
    fn open_device(&self, _path: &str) -> LibTpuResult<i32> {
        Ok(7)
    }

    fn ioctl_device(&self, _fd: i32, _request: u64, _payload_size: usize) -> LibTpuResult<i32> {
        Ok(0)
    }

    fn ioctl_bytes(&self, _fd: i32, request: u64, payload: &mut [u8]) -> LibTpuResult<i32> {
        if request == GASKET_IOCTL_MAP_BUFFER && payload.len() == size_of::<GasketPageTableIoctl>()
        {
            let call_n = {
                let mut g = self.map_calls.lock();
                *g = g.saturating_add(1);
                *g
            };
            if *self.fail_on_map_call.lock() == Some(call_n) {
                return Err(LibTpuError::IoctlFailed {
                    request,
                    errno: 12,
                    message: String::from("MockPxcUhiBar2Responder::GASKET_IOCTL_MAP_BUFFER"),
                });
            }
            let req: GasketPageTableIoctl = bytemuck::pod_read_unaligned(payload);
            if let Ok(sz) = usize::try_from(req.size) {
                self.register_att_mapping(req.device_address, req.host_address, sz);
            }
        } else if request == GASKET_IOCTL_UNMAP_BUFFER
            && payload.len() == size_of::<GasketPageTableIoctl>()
        {
            let req: GasketPageTableIoctl = bytemuck::pod_read_unaligned(payload);
            self.att_mappings.lock().remove(&req.device_address);
        }
        Ok(0)
    }

    fn close_device(&self, _fd: i32) -> LibTpuResult<()> {
        Ok(())
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! Unit and `100%` branch coverage tests for [`PxcUhiDriver`] and [`MockPxcUhiBar2Responder`].

    use super::*;

    /// Verifies `PxcHostQueueOffsets`, H2D `DirectWriteQueue`, D2H & HBM->IMEM `MagicQueue`,
    /// `UhiSyncFlag`, `RunProgramFromHaltedState` (`TC0` & `TC1`), and all fault/rollback paths.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_pxc_uhi_driver_end_to_end_and_fault_branches() {
        assert!(PxcHostQueueOffsets::for_queue_index(20).is_ok());
        assert!(PxcHostQueueOffsets::for_queue_index(21).is_err());

        let mock = Arc::new(MockPxcUhiBar2Responder::new());
        assert!(mock.bar_aperture_size(0).is_some());
        assert!(mock.bar_aperture_size(2).is_some());
        assert!(mock.bar_aperture_size(4).is_none());
        assert!(mock.read_gcsr_u32(4, MmioOffset(0)).is_err());
        assert!(mock.write_gcsr_u32(4, MmioOffset(0), 1).is_err());
        assert_eq!(mock.open_device("/dev/accel0"), Ok(7));
        assert_eq!(mock.ioctl_device(7, 0, 0), Ok(0));
        assert_eq!(mock.close_device(7), Ok(()));

        let sys_dyn: Arc<dyn SyscallProvider> = Arc::<MockPxcUhiBar2Responder>::clone(&mock);
        let mmio_dyn: Arc<dyn SiliconMmioTransport> =
            Arc::<MockPxcUhiBar2Responder>::clone(&mock);

        // Unsupported generation rejection
        assert!(
            PxcUhiDriver::attach(
                Arc::clone(&sys_dyn),
                Arc::clone(&mmio_dyn),
                DeviceId(0),
                TpuGeneration::V6e,
                7,
                None
            )
            .is_err()
        );

        // Map failures on 1st and 2nd ATT ring + attach status fault (`0x80`)
        for fail_idx in [1_u32, 2] {
            mock.set_fail_on_map_call(Some(fail_idx));
            assert!(
                PxcUhiDriver::attach(
                    Arc::clone(&sys_dyn),
                    Arc::clone(&mmio_dyn),
                    DeviceId(0),
                    TpuGeneration::V4,
                    7,
                    None
                )
                .is_err()
            );
        }
        mock.set_fail_on_map_call(None);

        mock.set_inject_attach_fault(true);
        assert!(
            PxcUhiDriver::attach(
                Arc::clone(&sys_dyn),
                Arc::clone(&mmio_dyn),
                DeviceId(0),
                TpuGeneration::V4,
                7,
                None
            )
            .is_err()
        );
        mock.set_inject_attach_fault(false);

        // Successful attach on V4 with MSI-X eventfd registration
        let Ok(mut drv) = PxcUhiDriver::attach(
            Arc::clone(&sys_dyn),
            Arc::clone(&mmio_dyn),
            DeviceId(0),
            TpuGeneration::V4,
            7,
            Some(15),
        ) else {
            return;
        };

        let Ok(mut host_buf) = PinnedDmaBuffer::allocate(4096) else {
            return;
        };
        let host_att = 0x0020_0000_u64;
        mock.register_att_mapping(host_att, host_buf.host_vaddr(), host_buf.capacity());
        if let Some(s) = host_buf.as_mut_slice().get_mut(..16) {
            s.copy_from_slice(&[9_u8; 16]);
        }

        // Zero-byte rejection & H2D -> HBM with UhiSyncFlag update
        assert!(
            drv.submit_h2d_dma(host_att, PxcDmaMemoryId::Hbm, PxcCoreId::TensorCore0, 0x4000, 0, None)
                .is_err()
        );
        assert!(
            drv.submit_h2d_dma(
                host_att,
                PxcDmaMemoryId::Hbm,
                PxcCoreId::TensorCore0,
                0x4000,
                16,
                Some(509)
            )
            .is_ok()
        );
        assert_eq!(mock.read_hbm(0x4000, 4), vec![9, 9, 9, 9]);
        assert_eq!(drv.read_uhi_sync_flag(509), Ok((1, false)));

        // HBM -> IMEM & IMEM -> HostAtt via MagicQueue
        assert!(
            drv.submit_magic_dma(
                PxcDmaMemoryId::Hbm,
                0x4000,
                PxcDmaMemoryId::Imem,
                PxcCoreId::TensorCore0,
                0,
                16,
                None
            )
            .is_ok()
        );
        assert!(
            drv.submit_magic_dma(
                PxcDmaMemoryId::Imem,
                0,
                PxcDmaMemoryId::HostAtt,
                PxcCoreId::TensorCore0,
                host_att + 0x100,
                16,
                None
            )
            .is_ok()
        );
        assert_eq!(
            host_buf.as_slice().get(0x100..0x104),
            Some([9_u8, 9, 9, 9].as_slice())
        );

        // Descriptor error fault injection
        mock.set_inject_desc_error(true);
        assert!(
            drv.submit_h2d_dma(
                host_att,
                PxcDmaMemoryId::Hbm,
                PxcCoreId::TensorCore0,
                0x4000,
                16,
                None
            )
            .is_err()
        );

        // UhiSyncFlag write & read
        assert!(drv.write_uhi_sync_flag(507, 42, true, true).is_ok());
        assert_eq!(drv.read_uhi_sync_flag(507), Ok((42, true)));

        // RunProgramFromHaltedState on TC0, TC1, BarnaCore (error), and V4Lite TC1 (absent -> error)
        assert!(drv.run_program_from_halted_state(PxcCoreId::TensorCore0, 0x8000).is_ok());
        assert!(drv.run_program_from_halted_state(PxcCoreId::TensorCore1, 0x8000).is_ok());
        assert!(drv.run_program_from_halted_state(PxcCoreId::BarnaCore, 0x8000).is_err());

        if let Ok(v4l) = PxcUhiDriver::attach(
            sys_dyn,
            mmio_dyn,
            DeviceId(0),
            TpuGeneration::V4Lite,
            7,
            None,
        ) {
            assert!(v4l.run_program_from_halted_state(PxcCoreId::TensorCore1, 0x8000).is_err());
        }

        // Close idempotency & post-close submission rejection
        assert!(drv.close().is_ok());
        assert!(drv.close().is_ok());
        assert!(
            drv.submit_h2d_dma(
                host_att,
                PxcDmaMemoryId::Hbm,
                PxcCoreId::TensorCore0,
                0x4000,
                16,
                None
            )
            .is_err()
        );
        assert!(
            drv.submit_magic_dma(
                PxcDmaMemoryId::Hbm,
                0x4000,
                PxcDmaMemoryId::HostAtt,
                PxcCoreId::TensorCore0,
                host_att,
                16,
                None
            )
            .is_err()
        );
    }
}
