//! Lifted SR-IOV VF `FirmwareQueueOffsets` and MSI-X `InterruptControlOffsets` (`v5e`–`v7x`).
//!
//! Encodes the exact `14 × u64` `.rodata` register tables lifted from `FirmwareQueueFactory::CreateConcrete`
//! in official `libtpu.so` (`v0.0.55`) and cross-verified against live Cloud TPU `SIGSEGV` MMIO traces:
//! - `vlc` (`v5e` @ `.rodata 0x0481a6a0`) & `vfc` (`v5p` @ `.rodata 0x047d9250`): `BAR0 + 0x10000`.
//! - `glc` (`v6e` @ `.rodata 0x04815150`) & `gfc` (`v7x` @ `.rodata 0x04810260`): `BAR0 + 0x04080`.

use crate::error::{LibTpuError, LibTpuResult};
use crate::proto::VfFirmwareQueueOffsetsProto;
use crate::types::{
    MmioOffset, TpuGeneration, VfFirmwareQueueBaseOffset, VfSyncFlagDoorbellOffset,
};

/// Three-register MSI-X interrupt control node (`asic_sw::driver::InterruptControlOffsets`).
///
/// Lifted from `FirmwareInterruptFactory::CreateConcrete` (`0x13122418`) and
/// `FirmwareInterrupt` (`0x13137590`): `{ enable: base + 0x00, status: base + 0x04, msix_vector: base + 0x08 }`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VfInterruptControlTriplet {
    /// Read/write interrupt enable register (`base + 0x00`: `1` = enabled, `0` = disabled).
    pub enable: MmioOffset,
    /// Interrupt pending status & clear register (`base + 0x04`: bit `0` = pending, write `0` to clear).
    pub status: MmioOffset,
    /// MSI-X vector assignment register (`base + 0x08`: MSI-X vector index `0..N`).
    pub msix_vector: MmioOffset,
}

impl VfInterruptControlTriplet {
    /// Constructs a [`VfInterruptControlTriplet`] rooted at `base`.
    ///
    /// # Arguments
    ///
    /// * `base` - Base BAR0 byte offset of the 12-byte interrupt control node.
    #[must_use]
    pub const fn at_base(base: u64) -> Self {
        Self {
            enable: MmioOffset(base),
            status: MmioOffset(base + 4),
            msix_vector: MmioOffset(base + 8),
        }
    }
}

/// Complete SR-IOV Virtual Function (`VF`) `FirmwareQueue` BAR0 register map for `v5e`, `v5p`, `v6e`, and `v7x`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VfFirmwareQueueOffsets {
    /// Cloud TPU hardware generation (`V5e`, `V5p`, `V6e`, or `V7x`).
    pub generation: TpuGeneration,
    /// Canonical `DeepSea` ASIC family code (`"vlc"`, `"vfc"`, `"glc"`, or `"gfc"`).
    pub asic_family: &'static str,
    /// `PCIe` BAR index hosting the VF `FirmwareQueue` (`0`).
    pub bar_index: u8,
    /// Strongly-typed BAR0 base offset (`0x10000` on `vlc`/`vfc`, `0x04080` on `glc`/`gfc`).
    pub base_offset: VfFirmwareQueueBaseOffset,
    /// Queue state-transition control register (`base + 0x00`: `0=Close, 1=Open, 2=Reset`).
    pub queue_control: MmioOffset,
    /// Queue state bitmask register (`base + 0x04`: bit `0` (`0x01`) = `OPEN`/`ENABLED`, `0` = `CLOSED`).
    pub queue_status: MmioOffset,
    /// Firmware error code register (`base + 0x08`).
    pub queue_error: MmioOffset,
    /// Ring slot capacity register (`base + 0x0C`, `256`).
    pub queue_size: MmioOffset,
    /// Command ring IOVA upper 32 bits (`base + 0x10`).
    pub cmd_addr_hi: MmioOffset,
    /// Command ring IOVA lower 32 bits (`base + 0x14`, `0x0000`).
    pub cmd_addr_lo: MmioOffset,
    /// Command ring firmware consumer head (`base + 0x1C`).
    pub cmd_head: MmioOffset,
    /// Command ring host producer tail doorbell (`base + 0x18`).
    pub cmd_tail_doorbell: MmioOffset,
    /// Response ring IOVA upper 32 bits (`base + 0x20`).
    pub resp_addr_hi: MmioOffset,
    /// Response ring IOVA lower 32 bits (`base + 0x24`, `0x8000`).
    pub resp_addr_lo: MmioOffset,
    /// Response ring host consumer head doorbell (`base + 0x2C`).
    pub resp_head: MmioOffset,
    /// Response ring firmware producer tail (`base + 0x28`).
    pub resp_tail: MmioOffset,
    /// State page IOVA upper 32 bits (`base + 0x30`).
    pub state_page_addr_hi: MmioOffset,
    /// State page IOVA lower 32 bits (`base + 0x34`, `0xA000`).
    pub state_page_addr_lo: MmioOffset,
    /// VF `DeviceOwner` lock CSR (`0x10188` on `vlc`/`vfc`, `0x04008` on `glc`/`gfc`).
    pub device_owner: MmioOffset,
    /// `FirmwareQueue` completion interrupt control node (`Kind 0`).
    pub firmware_queue_irq: VfInterruptControlTriplet,
    /// `VfStatusChange` interrupt control node (`Kind 1` on `vxc`, `Kind 3` on `gxc`).
    pub vf_status_change_irq: VfInterruptControlTriplet,
    /// Base BAR0 offset of the 32 `VfSyncFlag` interrupt control nodes.
    pub vf_sync_flag_irq_base: MmioOffset,
    /// Byte stride between consecutive `VfSyncFlag` interrupt control nodes (`16` on `vxc`, `12` on `gxc`).
    pub vf_sync_flag_irq_stride: u64,
    /// Total number of `VfSyncFlag` interrupt nodes exposed on the VF (`32`).
    pub vf_sync_flag_irq_count: u32,
    /// Optional VXC user-space doorbell base (`0x11F08` on `v5e`/`v5p`, `None` on `v6e`/`v7x`).
    pub vxc_doorbell_base: Option<VfSyncFlagDoorbellOffset>,
}

impl VfFirmwareQueueOffsets {
    /// Resolves the lifted SR-IOV VF `FirmwareQueue` BAR0 register map for `generation`.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target Cloud TPU generation (`V5e`, `V5p`, `V6e`, or `V7x`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::UnsupportedGeneration`] if `generation` uses Gasket/UHI (`V2..=V4Lite`).
    pub fn for_generation(generation: TpuGeneration) -> LibTpuResult<Self> {
        let (asic_family, base, owner, fwq_irq, status_irq, sflag_base, sflag_stride, doorbell) =
            match generation {
                TpuGeneration::V5e => (
                    "vlc",
                    VfFirmwareQueueBaseOffset::VLC_VFC_BASE,
                    0x0001_0188_u64,
                    0x0001_0040_u64,
                    0x0001_0100_u64,
                    0x0001_0110_u64,
                    0x10_u64,
                    Some(VfSyncFlagDoorbellOffset(0x0001_1F08)),
                ),
                TpuGeneration::V5p => (
                    "vfc",
                    VfFirmwareQueueBaseOffset::VLC_VFC_BASE,
                    0x0001_0188_u64,
                    0x0001_0040_u64,
                    0x0001_0100_u64,
                    0x0001_0110_u64,
                    0x10_u64,
                    Some(VfSyncFlagDoorbellOffset(0x0001_1F08)),
                ),
                TpuGeneration::V6e => (
                    "glc",
                    VfFirmwareQueueBaseOffset::GLC_GFC_BASE,
                    0x0000_4008_u64,
                    0x0000_40B8_u64,
                    0x0000_4300_u64,
                    0x0000_4318_u64,
                    0x0C_u64,
                    None,
                ),
                TpuGeneration::V7x => (
                    "gfc",
                    VfFirmwareQueueBaseOffset::GLC_GFC_BASE,
                    0x0000_4008_u64,
                    0x0000_40B8_u64,
                    0x0000_4300_u64,
                    0x0000_4318_u64,
                    0x0C_u64,
                    None,
                ),
                TpuGeneration::V2
                | TpuGeneration::V3
                | TpuGeneration::V4
                | TpuGeneration::V4Lite => {
                    return Err(LibTpuError::UnsupportedGeneration {
                        raw_value: String::from(generation.short_name()),
                    });
                }
            };
        let b = base.0;
        Ok(Self {
            generation,
            asic_family,
            bar_index: 0,
            base_offset: base,
            queue_control: MmioOffset(b),
            queue_status: MmioOffset(b + 0x04),
            queue_error: MmioOffset(b + 0x08),
            queue_size: MmioOffset(b + 0x0C),
            cmd_addr_hi: MmioOffset(b + 0x10),
            cmd_addr_lo: MmioOffset(b + 0x14),
            cmd_head: MmioOffset(b + 0x1C),
            cmd_tail_doorbell: MmioOffset(b + 0x18),
            resp_addr_hi: MmioOffset(b + 0x20),
            resp_addr_lo: MmioOffset(b + 0x24),
            resp_head: MmioOffset(b + 0x2C),
            resp_tail: MmioOffset(b + 0x28),
            state_page_addr_hi: MmioOffset(b + 0x30),
            state_page_addr_lo: MmioOffset(b + 0x34),
            device_owner: MmioOffset(owner),
            firmware_queue_irq: VfInterruptControlTriplet::at_base(fwq_irq),
            vf_status_change_irq: VfInterruptControlTriplet::at_base(status_irq),
            vf_sync_flag_irq_base: MmioOffset(sflag_base),
            vf_sync_flag_irq_stride: sflag_stride,
            vf_sync_flag_irq_count: 32,
            vxc_doorbell_base: doorbell,
        })
    }

    /// Computes the [`VfInterruptControlTriplet`] for `VfSyncFlag` interrupt slot `index` (`0..32`).
    ///
    /// # Arguments
    ///
    /// * `index` - Zero-based `VfSyncFlag` interrupt index (`0..self.vf_sync_flag_irq_count`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `index >= self.vf_sync_flag_irq_count`.
    pub fn sync_flag_irq(&self, index: u32) -> LibTpuResult<VfInterruptControlTriplet> {
        if index >= self.vf_sync_flag_irq_count {
            return Err(LibTpuError::InvalidArgument {
                parameter: "index",
                reason: format!(
                    "VfSyncFlag interrupt index {index} exceeds 0..{}",
                    self.vf_sync_flag_irq_count
                ),
            });
        }
        let base = self.vf_sync_flag_irq_base.0 + u64::from(index) * self.vf_sync_flag_irq_stride;
        Ok(VfInterruptControlTriplet::at_base(base))
    }

    /// Exports this [`VfFirmwareQueueOffsets`] table into a wire-sync [`VfFirmwareQueueOffsetsProto`].
    #[must_use]
    pub fn to_proto(&self) -> VfFirmwareQueueOffsetsProto {
        VfFirmwareQueueOffsetsProto {
            asic_family: String::from(self.asic_family),
            generation: String::from(self.generation.short_name()),
            bar_index: u32::from(self.bar_index),
            queue_control_offset: self.queue_control.0,
            queue_status_offset: self.queue_status.0,
            queue_error_offset: self.queue_error.0,
            queue_size_offset: self.queue_size.0,
            cmd_addr_hi_offset: self.cmd_addr_hi.0,
            cmd_addr_lo_offset: self.cmd_addr_lo.0,
            cmd_head_offset: self.cmd_head.0,
            cmd_tail_doorbell_offset: self.cmd_tail_doorbell.0,
            resp_addr_hi_offset: self.resp_addr_hi.0,
            resp_addr_lo_offset: self.resp_addr_lo.0,
            resp_head_offset: self.resp_head.0,
            resp_tail_offset: self.resp_tail.0,
            state_page_addr_hi_offset: self.state_page_addr_hi.0,
            state_page_addr_lo_offset: self.state_page_addr_lo.0,
            device_owner_offset: self.device_owner.0,
            irq_enable_offset: self.firmware_queue_irq.enable.0,
        }
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod vf_offsets_tests {
    //! Unit and 100% branch coverage tests for [`VfFirmwareQueueOffsets`].

    use super::*;

    /// Verifies exact lifted BAR0 offsets across `V5e`, `V5p`, `V6e`, `V7x`, and error branches on `V2..=V4Lite`.
    #[test]
    fn test_vf_firmware_queue_offsets_all_generations() {
        for legacy in [
            TpuGeneration::V2,
            TpuGeneration::V3,
            TpuGeneration::V4,
            TpuGeneration::V4Lite,
        ] {
            assert!(VfFirmwareQueueOffsets::for_generation(legacy).is_err());
        }

        let v5e = VfFirmwareQueueOffsets::for_generation(TpuGeneration::V5e);
        assert!(v5e.is_ok());
        if let Ok(off) = v5e {
            assert_eq!(off.asic_family, "vlc");
            assert_eq!(off.queue_control, MmioOffset(0x10000));
            assert_eq!(off.cmd_tail_doorbell, MmioOffset(0x10018));
            assert_eq!(off.cmd_head, MmioOffset(0x1001C));
            assert_eq!(off.resp_tail, MmioOffset(0x10028));
            assert_eq!(off.resp_head, MmioOffset(0x1002C));
            assert_eq!(off.state_page_addr_lo, MmioOffset(0x10034));
            assert_eq!(off.firmware_queue_irq.enable, MmioOffset(0x10040));
            assert_eq!(off.firmware_queue_irq.status, MmioOffset(0x10044));
            assert_eq!(off.firmware_queue_irq.msix_vector, MmioOffset(0x10048));
            assert_eq!(
                off.vxc_doorbell_base,
                Some(VfSyncFlagDoorbellOffset(0x11F08))
            );
            assert_eq!(
                off.sync_flag_irq(1).map(|t| t.enable),
                Ok(MmioOffset(0x10120))
            );
            assert!(off.sync_flag_irq(32).is_err());
            assert_eq!(off.to_proto().queue_control_offset, 0x10000);
        }

        let v5p = VfFirmwareQueueOffsets::for_generation(TpuGeneration::V5p);
        assert_eq!(v5p.map(|o| o.asic_family), Ok("vfc"));

        let v6e = VfFirmwareQueueOffsets::for_generation(TpuGeneration::V6e);
        assert!(v6e.is_ok());
        if let Ok(off) = v6e {
            assert_eq!(off.asic_family, "glc");
            assert_eq!(off.queue_control, MmioOffset(0x04080));
            assert_eq!(off.cmd_tail_doorbell, MmioOffset(0x04098));
            assert_eq!(off.cmd_head, MmioOffset(0x0409C));
            assert_eq!(off.resp_tail, MmioOffset(0x040A8));
            assert_eq!(off.resp_head, MmioOffset(0x040AC));
            assert_eq!(off.state_page_addr_lo, MmioOffset(0x040B4));
            assert_eq!(off.firmware_queue_irq.enable, MmioOffset(0x040B8));
            assert_eq!(off.firmware_queue_irq.msix_vector, MmioOffset(0x040C0));
            assert_eq!(off.vf_status_change_irq.status, MmioOffset(0x04304));
            assert_eq!(off.vxc_doorbell_base, None);
            assert_eq!(
                off.sync_flag_irq(2).map(|t| t.msix_vector),
                Ok(MmioOffset(0x04338))
            );
            assert_eq!(off.to_proto().irq_enable_offset, 0x040B8);
        }

        let v7x = VfFirmwareQueueOffsets::for_generation(TpuGeneration::V7x);
        assert_eq!(v7x.map(|o| o.asic_family), Ok("gfc"));
    }
}
