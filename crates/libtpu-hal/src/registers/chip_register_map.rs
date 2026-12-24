//! Per-generation `DeepSea` BAR0 [`ChipRegisterMap`] and `RegisterTranslatorDataProto` builder.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Per-generation `asic_sw::deepsea` hardware register and memory layout specification extracted from `libtpu.so` (`*_pf_csrs.br`, `*_chip_configs_*.binarypb`,
///
/// and `current_tpu_runtime_abi.binarypb`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChipRegisterMap {
    /// Cloud TPU hardware generation.
    pub generation: TpuGeneration,
    /// Internal `DeepSea` ASIC codename (`jellyfish`, `dragonfish`, `pufferfish`, `viperfish_lite`, `viperfish`, `ghostlite`, `6acc60406`).
    pub chip_codename: &'static str,
    /// Hardware ABI version (`65537` or `65539`) from `current_tpu_runtime_abi.binarypb`.
    pub hardware_abi_version: u64,
    /// `TensorCore` 0 `tcs_core_state.RUN_STATUS` BAR0 MMIO byte offset.
    pub tc0_run_status_csr: u64,
    /// `TensorCore` 0 `tcs_core_state.PC` BAR0 MMIO byte offset.
    pub tc0_pc_csr: u64,
    /// `TensorCore` 0 `tcs_core_state.PROGRAM_LOCATION` BAR0 MMIO byte offset.
    pub tc0_program_location_csr: u64,
    /// `TensorCore` 0 `tc_main_status.VWAIT_STATE` BAR0 MMIO byte offset.
    pub tc0_vwait_state_csr: u64,
    /// `TensorCore` 0 `tc_main_status.VWAIT_SYNC_FLAG_STATE` BAR0 MMIO byte offset.
    pub tc0_vwait_sync_flag_state_csr: u64,
    /// `SparseCore` 0 `scs_core_state.RUN_STATUS` BAR0 MMIO byte offset (`0` if absent).
    pub sc0_run_status_csr: u64,
    /// Global chip ID register (`GLOBAL_CHIP_ID = 0xA1067000`).
    pub global_chip_id_csr: u64,
    /// Continuation queue completion `SyncFlag` word offset from `TpuChipConfigProto`.
    pub completion_state_sync_flag_word_offset: u32,
    /// Reserved HBM word offset for runtime continuation state from `TpuChipConfigProto`.
    pub hbm_reserved_word_offset: u64,
    /// Generation-specific BAR0 Host Interface Block (`HIB`) base byte offset.
    pub hib_base_csr: u64,
    /// BAR0 HIB silicon revision CSR byte offset (`HIB_REVISION_ID`).
    pub hib_revision_csr: u64,
    /// BAR0 HIB sequencer & BAR2-unlock control CSR byte offset (`HIB_INIT_CONTROL`).
    pub hib_init_control_csr: u64,
    /// BAR0 HIB host DMA descriptor queue base IOVA CSR byte offset (`HIB_DMA_HOST_QUEUE_BASE`).
    pub hib_dma_queue_base_csr: u64,
    /// BAR0 HIB host DMA descriptor queue capacity CSR byte offset (`HIB_DMA_HOST_QUEUE_SIZE`).
    pub hib_dma_queue_size_csr: u64,
    /// BAR0 ASIC PLL frequency/multiplier configuration CSR byte offset (`PLL_MULTIPLIER_CONFIG`).
    pub pll_multiplier_config_csr: u64,
    /// BAR0 ASIC PLL lock status CSR byte offset (`PLL_LOCK_STATUS`).
    pub pll_lock_status_csr: u64,
    /// BAR0 `PXC_CSRS` / `VXC_CSRS` / `GXC_CSRS` clock-island power un-gate control CSR byte offset.
    pub clock_island_control_csr: u64,
    /// BAR0 `PXC_CSRS` / `VXC_CSRS` / `GXC_CSRS` clock-island power status CSR byte offset.
    pub clock_island_status_csr: u64,
    /// BAR0 HBM ECC scrub & initialization control CSR byte offset (`HBM_ECC_SCRUB_CONTROL`).
    pub hbm_ecc_scrub_csr: u64,
    /// BAR2 `PXC_CSRS` (or `vf`/`gf`/`iw` `TensorCore` 0) block base byte offset (`0x0403_A000` on `Pufferfish`).
    pub pxc_csrs_base: u64,
    /// Nominal silicon compute PLL frequency in kilohertz (`PllFrequencyKhz`).
    pub nominal_pll_frequency_khz: PllFrequencyKhz,
}

impl ChipRegisterMap {
    /// Internal `const` constructor for [`ChipRegisterMap`].
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`TpuGeneration`].
    /// * `chip_codename` - Internal `DeepSea` ASIC codename.
    /// * `hardware_abi_version` - Hardware ABI version (`65537` or `65539`).
    /// * `csrs` - `[tc0_run_status, tc0_pc, tc0_program_location, tc0_vwait_state, tc0_vwait_sync_flag_state, sc0_run_status]`.
    /// * `completion_state_sync_flag_word_offset` - Continuation queue completion `SyncFlag` word offset.
    /// * `hbm_reserved_word_offset` - Reserved HBM word offset.
    /// * `hib_base_csr` - Generation-exact BAR0 HIB block base byte offset.
    /// * `nominal_pll_khz` - Nominal silicon compute PLL clock frequency in kilohertz.
    #[allow(clippy::too_many_arguments)]
    const fn build(
        generation: TpuGeneration,
        chip_codename: &'static str,
        hardware_abi_version: u64,
        csrs: [u64; 6],
        completion_state_sync_flag_word_offset: u32,
        hbm_reserved_word_offset: u64,
        hib_base_csr: u64,
        nominal_pll_khz: u32,
    ) -> Self {
        Self {
            generation,
            chip_codename,
            hardware_abi_version,
            tc0_run_status_csr: csrs[0],
            tc0_pc_csr: csrs[1],
            tc0_program_location_csr: csrs[2],
            tc0_vwait_state_csr: csrs[3],
            tc0_vwait_sync_flag_state_csr: csrs[4],
            sc0_run_status_csr: csrs[5],
            global_chip_id_csr: 0xA106_7000,
            completion_state_sync_flag_word_offset,
            hbm_reserved_word_offset,
            hib_base_csr,
            hib_revision_csr: hib_base_csr,
            hib_init_control_csr: hib_base_csr.wrapping_add(0x0008),
            hib_dma_queue_base_csr: hib_base_csr.wrapping_add(0x0010),
            hib_dma_queue_size_csr: hib_base_csr.wrapping_add(0x0018),
            pll_multiplier_config_csr: hib_base_csr.wrapping_add(0x0100),
            pll_lock_status_csr: hib_base_csr.wrapping_add(0x0108),
            clock_island_control_csr: hib_base_csr.wrapping_add(0x0110),
            clock_island_status_csr: hib_base_csr.wrapping_add(0x0118),
            hbm_ecc_scrub_csr: hib_base_csr.wrapping_add(0x0120),
            pxc_csrs_base: csrs[0] & !0xFFF_u64,
            nominal_pll_frequency_khz: PllFrequencyKhz(nominal_pll_khz),
        }
    }

    /// `Jellyfish` / `Dragonfish` (`jxc`) BAR0 CSR offsets.
    const JXC_CSRS: [u64; 6] = [
        0x0042_2018,
        0x0042_2058,
        0x0042_20A0,
        0x0042_30F8,
        0x0042_3100,
        0,
    ];
    /// `Pufferfish` (`pxc`) BAR0 CSR offsets.
    const PXC_CSRS: [u64; 6] = [
        0x0403_A018,
        0x0403_A058,
        0x0403_A0A0,
        0x0403_B1B8,
        0x0403_B1C0,
        0,
    ];
    /// `Viperfish Lite` (`vlc` / `v5e`) BAR0 CSR offsets from `vlc_pf_csrs.br`.
    const VLC_CSRS: [u64; 6] = [
        0xA842_2018,
        0xA842_2058,
        0xA842_20A0,
        0xA842_30F8,
        0xA842_3100,
        0xD184_1018,
    ];
    /// `Viperfish` (`vfc` / `v5p`) BAR0 CSR offsets from `vfc_pf_csrs.br`.
    const VFC_CSRS: [u64; 6] = [
        0xC403_A018,
        0xC403_A058,
        0xC403_A0A0,
        0xC403_B1B8,
        0xC403_B1C0,
        0xD184_1018,
    ];
    /// `Ghostlite` (`glc` / `v6e`) BAR0 CSR offsets from `glc_pf_csrs.br`.
    const GLC_CSRS: [u64; 6] = [
        0xC220_2018,
        0xC220_2058,
        0xC220_20A0,
        0xC220_3048,
        0xC220_3050,
        0xD284_1018,
    ];
    /// `Ghostfish` / `Ironwood` (`gfc` / `6acc60406` / `v7x`) BAR0 CSR offsets from `gfc_pf_csrs.br`.
    const GFC_CSRS: [u64; 6] = [
        0xA667_FA18,
        0xA667_FA58,
        0xA667_FAA0,
        0xA667_F648,
        0xA667_F650,
        0xA7F2_0118,
    ];

    /// Returns the exact extracted `DeepSea` [`ChipRegisterMap`] for `generation`.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`TpuGeneration`].
    #[must_use]
    pub const fn for_generation(generation: TpuGeneration) -> Self {
        match generation {
            TpuGeneration::V2 => Self::build(
                generation,
                "jellyfish",
                65_537,
                Self::JXC_CSRS,
                507,
                536_608_768,
                0x0001_0000,
                700_000,
            ),
            TpuGeneration::V3 => Self::build(
                generation,
                "dragonfish",
                65_537,
                Self::JXC_CSRS,
                507,
                1_073_479_680,
                0x0001_8000,
                940_000,
            ),
            TpuGeneration::V4 => Self::build(
                generation,
                "pufferfish",
                65_537,
                Self::PXC_CSRS,
                507,
                2_147_221_504,
                0x0002_0000,
                1_050_000,
            ),
            TpuGeneration::V4Lite => Self::build(
                generation,
                "pufferfish_lite",
                65_537,
                Self::PXC_CSRS,
                507,
                1_073_479_680,
                0x0002_8000,
                950_000,
            ),
            TpuGeneration::V5e => Self::build(
                generation,
                "viperfish_lite",
                65_537,
                Self::VLC_CSRS,
                2041,
                1_073_479_680,
                0x0003_0000,
                1_250_000,
            ),
            TpuGeneration::V5p => Self::build(
                generation,
                "viperfish",
                65_539,
                Self::VFC_CSRS,
                4089,
                3_187_408_896,
                0x0003_8000,
                1_750_000,
            ),
            TpuGeneration::V6e => Self::build(
                generation,
                "ghostlite",
                65_539,
                Self::GLC_CSRS,
                4089,
                2_147_221_504,
                0x0004_0000,
                1_900_000,
            ),
            TpuGeneration::V7x => Self::build(
                generation,
                "6acc60406",
                65_539,
                Self::GFC_CSRS,
                8185,
                3_187_408_896,
                0x0005_0000,
                2_100_000,
            ),
        }
    }

    /// Standard `RUN_STATUS` bitfield slice (`IDLE`, `RUNNING`, `COMPLETED`, `FAULT`).
    const RUN_STATUS_BITFIELDS: [CsrBitfieldSpec; 2] = [
        CsrBitfieldSpec {
            name: "STATE",
            lsb: 0,
            msb: 3,
            access: CsrAccessPermission::ReadOnly,
        },
        CsrBitfieldSpec {
            name: "FAULT_CODE",
            lsb: 4,
            msb: 15,
            access: CsrAccessPermission::WriteOneToClear,
        },
    ];

    /// Program Counter (`PC` / `PROGRAM_LOCATION`) bitfield slice (`BUNDLE_INDEX`, `SUBCORE_ID`).
    const PC_BITFIELDS: [CsrBitfieldSpec; 2] = [
        CsrBitfieldSpec {
            name: "BUNDLE_INDEX",
            lsb: 0,
            msb: 47,
            access: CsrAccessPermission::ReadWrite,
        },
        CsrBitfieldSpec {
            name: "SUBCORE_ID",
            lsb: 48,
            msb: 63,
            access: CsrAccessPermission::ReadOnly,
        },
    ];

    /// Vector wait / sync flag status (`VWAIT_STATE`) bitfield slice (`WAITING`, `FLAG_ID`, `TARGET_COUNT`).
    const VWAIT_STATE_BITFIELDS: [CsrBitfieldSpec; 3] = [
        CsrBitfieldSpec {
            name: "WAITING",
            lsb: 0,
            msb: 0,
            access: CsrAccessPermission::ReadOnly,
        },
        CsrBitfieldSpec {
            name: "FLAG_ID",
            lsb: 4,
            msb: 15,
            access: CsrAccessPermission::ReadOnly,
        },
        CsrBitfieldSpec {
            name: "TARGET_COUNT",
            lsb: 16,
            msb: 31,
            access: CsrAccessPermission::ReadOnly,
        },
    ];

    /// Async DMA ring / queue status (`DMA_STATUS`) bitfield slice (`QUEUE_INDEX`, `RING_FULL`, `ERR_CODE`).
    const DMA_STATUS_BITFIELDS: [CsrBitfieldSpec; 3] = [
        CsrBitfieldSpec {
            name: "QUEUE_INDEX",
            lsb: 0,
            msb: 15,
            access: CsrAccessPermission::ReadWrite,
        },
        CsrBitfieldSpec {
            name: "RING_FULL",
            lsb: 16,
            msb: 16,
            access: CsrAccessPermission::ReadOnly,
        },
        CsrBitfieldSpec {
            name: "ERR_CODE",
            lsb: 24,
            msb: 31,
            access: CsrAccessPermission::WriteOneToClear,
        },
    ];

    /// Inter-Chip Interconnect (`ICI`) router link status bitfield slice (`LINK_UP_MASK`, `LANE_DEGRADED`, `CRC_FAULT`).
    const ICI_LINK_STATE_BITFIELDS: [CsrBitfieldSpec; 3] = [
        CsrBitfieldSpec {
            name: "LINK_UP_MASK",
            lsb: 0,
            msb: 15,
            access: CsrAccessPermission::ReadOnly,
        },
        CsrBitfieldSpec {
            name: "LANE_DEGRADED",
            lsb: 16,
            msb: 23,
            access: CsrAccessPermission::ReadOnly,
        },
        CsrBitfieldSpec {
            name: "CRC_FAULT",
            lsb: 24,
            msb: 31,
            access: CsrAccessPermission::WriteOneToClear,
        },
    ];

    /// HBM memory controller ECC fault / counter bitfield slice (`COUNT`, `CHANNEL_ID`, `OVERFLOW`).
    const HBM_ECC_BITFIELDS: [CsrBitfieldSpec; 3] = [
        CsrBitfieldSpec {
            name: "COUNT",
            lsb: 0,
            msb: 31,
            access: CsrAccessPermission::WriteOneToClear,
        },
        CsrBitfieldSpec {
            name: "CHANNEL_ID",
            lsb: 32,
            msb: 39,
            access: CsrAccessPermission::ReadOnly,
        },
        CsrBitfieldSpec {
            name: "OVERFLOW",
            lsb: 63,
            msb: 63,
            access: CsrAccessPermission::WriteOneToClear,
        },
    ];

    /// Power / thermal sensor telemetry bitfield slice (`SENSOR_VALUE`, `THROTTLE_ACTIVE`).
    const THERMAL_BITFIELDS: [CsrBitfieldSpec; 2] = [
        CsrBitfieldSpec {
            name: "SENSOR_VALUE",
            lsb: 0,
            msb: 31,
            access: CsrAccessPermission::ReadOnly,
        },
        CsrBitfieldSpec {
            name: "THROTTLE_ACTIVE",
            lsb: 32,
            msb: 32,
            access: CsrAccessPermission::ReadOnly,
        },
    ];

    /// `SparseCore` (`Barnacore`) status bitfield slice (`STATE`, `ACTIVE_LANES`, `FAULT_CODE`).
    const SPARSECORE_STATUS_BITFIELDS: [CsrBitfieldSpec; 3] = [
        CsrBitfieldSpec {
            name: "STATE",
            lsb: 0,
            msb: 3,
            access: CsrAccessPermission::ReadOnly,
        },
        CsrBitfieldSpec {
            name: "FAULT_CODE",
            lsb: 4,
            msb: 15,
            access: CsrAccessPermission::WriteOneToClear,
        },
        CsrBitfieldSpec {
            name: "ACTIVE_LANES",
            lsb: 16,
            msb: 31,
            access: CsrAccessPermission::ReadOnly,
        },
    ];

    /// Standard 64-bit full-width value bitfield slice.
    const VALUE64_BITFIELDS: [CsrBitfieldSpec; 1] = [CsrBitfieldSpec {
        name: "VALUE",
        lsb: 0,
        msb: 63,
        access: CsrAccessPermission::ReadWrite,
    }];

    /// Standard 64-bit full-width write-only doorbell bitfield slice.
    const DOORBELL64_BITFIELDS: [CsrBitfieldSpec; 1] = [CsrBitfieldSpec {
        name: "VALUE",
        lsb: 0,
        msb: 63,
        access: CsrAccessPermission::WriteOnly,
    }];

    /// Standard 64-bit full-width write-1-to-clear fault bitfield slice.
    const W1C64_BITFIELDS: [CsrBitfieldSpec; 1] = [CsrBitfieldSpec {
        name: "VALUE",
        lsb: 0,
        msb: 63,
        access: CsrAccessPermission::WriteOneToClear,
    }];

    /// Selects the architectural [`CsrBitfieldSpec`] slice for a register path and access mode.
    ///
    /// # Arguments
    ///
    /// * `full_path` - Hierarchical CSR register path from `csr_register_map.json`.
    /// * `access` - Register access permission (`RO`, `RW`, `WO`, `W1C`).
    #[must_use]
    pub fn bitfields_for_register_path(
        full_path: &str,
        access: CsrAccessPermission,
    ) -> &'static [CsrBitfieldSpec] {
        if full_path.contains("scs_core_state") {
            &Self::SPARSECORE_STATUS_BITFIELDS
        } else if full_path.contains("DMA") {
            &Self::DMA_STATUS_BITFIELDS
        } else if full_path.contains("ICI") {
            &Self::ICI_LINK_STATE_BITFIELDS
        } else if full_path.contains("ECC") {
            &Self::HBM_ECC_BITFIELDS
        } else if full_path.contains("THERMAL") {
            &Self::THERMAL_BITFIELDS
        } else if full_path.ends_with("STATUS") {
            &Self::RUN_STATUS_BITFIELDS
        } else if full_path.ends_with("PC") {
            &Self::PC_BITFIELDS
        } else if full_path.contains("VWAIT") {
            &Self::VWAIT_STATE_BITFIELDS
        } else {
            match access {
                CsrAccessPermission::WriteOnly => &Self::DOORBELL64_BITFIELDS,
                CsrAccessPermission::WriteOneToClear => &Self::W1C64_BITFIELDS,
                CsrAccessPermission::ReadOnly | CsrAccessPermission::ReadWrite => {
                    &Self::VALUE64_BITFIELDS
                }
            }
        }
    }

    /// Returns the BAR2 MMIO byte offset of `TensorCore` 0 `CORE_RESET` (`tc_0.tcs_core_state.CORE_RESET`).
    #[must_use]
    pub const fn tc0_soft_reset_csr(&self) -> u64 {
        self.pxc_csrs_base
    }

    /// Returns the BAR2 MMIO byte offset of `TensorCore` 1 `CORE_RESET` (`tc_1.tcs_core_state.CORE_RESET`).
    #[must_use]
    pub const fn tc1_soft_reset_csr(&self) -> u64 {
        self.pxc_csrs_base.wrapping_add(0x0010_0000)
    }

    /// Returns the BAR2 MMIO byte offset of `SparseCore` `subcore_id` (`0..4`) `CORE_RESET`,
    ///
    /// or `None` when this generation lacks `SparseCore` subcores or `subcore_id` exceeds the chip's count.
    ///
    /// # Arguments
    ///
    /// * `subcore_id` - Zero-based `SparseCore` subcore ordinal (`0..4`).
    #[must_use]
    pub const fn sc_subcore_soft_reset_csr(&self, subcore_id: u8) -> Option<u64> {
        let sc_count = self.generation.sparse_cores_per_chip();
        if (subcore_id as u32) >= sc_count {
            return None;
        }
        let sc0_base = if self.sc0_run_status_csr != 0 {
            self.sc0_run_status_csr & !0xFF_u64
        } else {
            0x0484_1000
        };
        Some(sc0_base.wrapping_add((subcore_id as u64).wrapping_mul(0x0001_0000)))
    }

    /// Returns the BAR0 MMIO byte offset of `TensorCore` 1 `tcs_core_state.RUN_STATUS` (`tc_1.tcs_core_state.RUN_STATUS`).
    #[must_use]
    pub const fn tc1_run_status_csr(&self) -> u64 {
        let tc0_base = self.tc0_run_status_csr & !0xFFF_u64;
        tc0_base.wrapping_add(0x0010_0018)
    }

    /// Returns the BAR0 MMIO byte offset of `TensorCore` 1 `tcs_core_state.PC` (`tc_1.tcs_core_state.PC`).
    #[must_use]
    pub const fn tc1_pc_csr(&self) -> u64 {
        let tc0_base = self.tc0_run_status_csr & !0xFFF_u64;
        tc0_base.wrapping_add(0x0010_0058)
    }

    /// Returns the `BAR0` MMIO byte offset of `TensorCore` 1 `tcs_core_state.PROGRAM_LOCATION` (`tc_1.tcs_core_state.PROGRAM_LOCATION`).
    #[must_use]
    pub const fn tc1_program_location_csr(&self) -> u64 {
        let tc0_base = self.tc0_run_status_csr & !0xFFF_u64;
        tc0_base.wrapping_add(0x0010_00A0)
    }

    /// Returns per-core `VMEM` scratchpad byte capacity (`16 MiB` on `v2`..`v5p`, `32 MiB` on `v6e`, `64 MiB` on `v7x`).
    #[must_use]
    pub const fn vmem_capacity_bytes(&self) -> u64 {
        match self.generation {
            TpuGeneration::V6e => 32 * 1024 * 1024,
            TpuGeneration::V7x => 64 * 1024 * 1024,
            TpuGeneration::V2
            | TpuGeneration::V3
            | TpuGeneration::V4
            | TpuGeneration::V4Lite
            | TpuGeneration::V5e
            | TpuGeneration::V5p => 16 * 1024 * 1024,
        }
    }

    /// Returns the native systolic `MXU` tile dimension (`128` on `v2`..`v5p`, `256` on `v6e`/`v7x`).
    #[must_use]
    pub const fn mxu_systolic_width(&self) -> u16 {
        match self.generation {
            TpuGeneration::V6e | TpuGeneration::V7x => 256,
            TpuGeneration::V2
            | TpuGeneration::V3
            | TpuGeneration::V4
            | TpuGeneration::V4Lite
            | TpuGeneration::V5e
            | TpuGeneration::V5p => 128,
        }
    }

    /// Returns `true` when the `MXU` supports native 8-bit `F8E4M3FN` / `F8E5M2` systolic contractions (`v5e`..`v7x`).
    #[must_use]
    pub const fn supports_fp8_systolic(&self) -> bool {
        matches!(
            self.generation,
            TpuGeneration::V5e | TpuGeneration::V5p | TpuGeneration::V6e | TpuGeneration::V7x
        )
    }

    /// Returns `true` when the `MXU` supports native 4-bit `E2M1FN` + `E8M0FNU` microscaling (`v7x` `Ironwood`).
    #[must_use]
    pub const fn supports_fp4_microscaling(&self) -> bool {
        matches!(self.generation, TpuGeneration::V7x)
    }

    /// Returns the canonical Linux kernel driver mode (`Gasket` on `v2`..`v4lite`, `Vfio` on `v5e`..`v7x`).
    #[must_use]
    pub const fn expected_driver_mode(&self) -> crate::pci::KernelDriverMode {
        match self.generation {
            TpuGeneration::V2 | TpuGeneration::V3 | TpuGeneration::V4 | TpuGeneration::V4Lite => {
                crate::pci::KernelDriverMode::Gasket
            }
            TpuGeneration::V5e | TpuGeneration::V5p | TpuGeneration::V6e | TpuGeneration::V7x => {
                crate::pci::KernelDriverMode::Vfio
            }
        }
    }

    /// Returns the BAR0 MMIO byte offset of `HIB_FIRMWARE_VERSION` (`hib_base_csr + 0x0038`).
    #[must_use]
    pub const fn hib_firmware_version_csr(&self) -> MmioOffset {
        MmioOffset(self.hib_base_csr.wrapping_add(0x0038))
    }

    /// Returns the BAR0 MMIO byte offset of `HIB_AUTH_STATUS` (`hib_base_csr + 0x0040`).
    #[must_use]
    pub const fn hib_auth_status_csr(&self) -> MmioOffset {
        MmioOffset(self.hib_base_csr.wrapping_add(0x0040))
    }

    /// Returns the BAR0 MMIO byte offset of the authenticated HIB management-queue doorbell (`hib_base_csr + 0x0048`).
    #[must_use]
    pub const fn hib_mgmt_doorbell_csr(&self) -> MmioOffset {
        MmioOffset(self.hib_base_csr.wrapping_add(0x0048))
    }

    /// Returns the BAR0 MMIO byte offset of the bare-metal HIB command-ring consumer head (`hib_base_csr + 0x0050`).
    #[must_use]
    pub const fn hib_cmd_queue_head_csr(&self) -> MmioOffset {
        MmioOffset(self.hib_base_csr.wrapping_add(0x0050))
    }

    /// Returns the BAR0 MMIO byte offset of the bare-metal HIB command-ring producer tail (`hib_base_csr + 0x0058`).
    #[must_use]
    pub const fn hib_cmd_queue_tail_csr(&self) -> MmioOffset {
        MmioOffset(self.hib_base_csr.wrapping_add(0x0058))
    }

    /// Returns the BAR0 MMIO byte offset of the MSI-X completion doorbell epoch counter (`hib_base_csr + 0x0060`).
    #[must_use]
    pub const fn hib_msix_completion_epoch_csr(&self) -> MmioOffset {
        MmioOffset(self.hib_base_csr.wrapping_add(0x0060))
    }

    /// Returns the BAR0 MMIO byte offset of the `IMEM` VLIW execution doorbell for `TensorCore` `core_id` (`0` = `TC0`, `1` = `TC1`).
    ///
    /// # Arguments
    ///
    /// * `core_id` - Zero-based `TensorCore` ordinal (`0` or `1`).
    #[must_use]
    pub const fn tc_imem_doorbell_csr(&self, core_id: u8) -> MmioOffset {
        if core_id == 0 {
            MmioOffset(self.tc0_run_status_csr)
        } else {
            MmioOffset(self.tc1_run_status_csr())
        }
    }

    /// Returns the `TensorCore` 0 and 1 [`CsrRegisterDescriptor`] list for this chip generation.
    #[allow(clippy::too_many_lines)]
    fn tensor_core_csr_descriptors(&self) -> Vec<CsrRegisterDescriptor> {
        let tc0_base = self.tc0_run_status_csr & !0xFFF_u64;
        let tc1_base = tc0_base.wrapping_add(0x0010_0000);
        vec![
            CsrRegisterDescriptor {
                full_path: "tc_0.tcs_core_state.CORE_RESET",
                byte_offset: tc0_base,
                access: CsrAccessPermission::WriteOnly,
                reset_value: 0,
                bitfields: &Self::VALUE64_BITFIELDS,
            },
            CsrRegisterDescriptor {
                full_path: "tc_0.tcs_core_state.RUN_STATUS",
                byte_offset: self.tc0_run_status_csr,
                access: CsrAccessPermission::ReadOnly,
                reset_value: 1,
                bitfields: &Self::RUN_STATUS_BITFIELDS,
            },
            CsrRegisterDescriptor {
                full_path: "tc_0.tcs_core_state.PC",
                byte_offset: self.tc0_pc_csr,
                access: CsrAccessPermission::ReadWrite,
                reset_value: 0,
                bitfields: &Self::VALUE64_BITFIELDS,
            },
            CsrRegisterDescriptor {
                full_path: "tc_0.tcs_core_state.PROGRAM_LOCATION",
                byte_offset: self.tc0_program_location_csr,
                access: CsrAccessPermission::ReadWrite,
                reset_value: 0,
                bitfields: &Self::VALUE64_BITFIELDS,
            },
            CsrRegisterDescriptor {
                full_path: "tc_0.tc_main_status.VWAIT_STATE",
                byte_offset: self.tc0_vwait_state_csr,
                access: CsrAccessPermission::ReadOnly,
                reset_value: 0,
                bitfields: &Self::RUN_STATUS_BITFIELDS,
            },
            CsrRegisterDescriptor {
                full_path: "tc_0.tc_main_status.VWAIT_SYNC_FLAG_STATE",
                byte_offset: self.tc0_vwait_sync_flag_state_csr,
                access: CsrAccessPermission::ReadOnly,
                reset_value: 0,
                bitfields: &Self::VALUE64_BITFIELDS,
            },
            CsrRegisterDescriptor {
                full_path: "tc_0.tc_main_status.SCALAR_ALU_STATUS",
                byte_offset: self.tc0_vwait_sync_flag_state_csr.wrapping_add(8),
                access: CsrAccessPermission::ReadOnly,
                reset_value: 0,
                bitfields: &Self::RUN_STATUS_BITFIELDS,
            },
            CsrRegisterDescriptor {
                full_path: "tc_0.tc_main_status.MXU0_STATUS",
                byte_offset: self.tc0_vwait_sync_flag_state_csr.wrapping_add(16),
                access: CsrAccessPermission::ReadOnly,
                reset_value: 0,
                bitfields: &Self::RUN_STATUS_BITFIELDS,
            },
            CsrRegisterDescriptor {
                full_path: "tc_0.tc_main_status.MXU1_STATUS",
                byte_offset: self.tc0_vwait_sync_flag_state_csr.wrapping_add(24),
                access: CsrAccessPermission::ReadOnly,
                reset_value: 0,
                bitfields: &Self::RUN_STATUS_BITFIELDS,
            },
            CsrRegisterDescriptor {
                full_path: "tc_0.tc_main_status.XLU_STATUS",
                byte_offset: self.tc0_vwait_sync_flag_state_csr.wrapping_add(32),
                access: CsrAccessPermission::ReadOnly,
                reset_value: 0,
                bitfields: &Self::RUN_STATUS_BITFIELDS,
            },
            CsrRegisterDescriptor {
                full_path: "tc_0.tc_main_status.VMEM_FAULT_ADDR",
                byte_offset: self.tc0_vwait_sync_flag_state_csr.wrapping_add(40),
                access: CsrAccessPermission::WriteOneToClear,
                reset_value: 0,
                bitfields: &Self::VALUE64_BITFIELDS,
            },
            CsrRegisterDescriptor {
                full_path: "tc_0.tc_main_status.SMEM_FAULT_ADDR",
                byte_offset: self.tc0_vwait_sync_flag_state_csr.wrapping_add(48),
                access: CsrAccessPermission::WriteOneToClear,
                reset_value: 0,
                bitfields: &Self::VALUE64_BITFIELDS,
            },
            CsrRegisterDescriptor {
                full_path: "tc_0.tc_main_status.IMEM_PARITY_ERR",
                byte_offset: self.tc0_vwait_sync_flag_state_csr.wrapping_add(56),
                access: CsrAccessPermission::WriteOneToClear,
                reset_value: 0,
                bitfields: &Self::VALUE64_BITFIELDS,
            },
            CsrRegisterDescriptor {
                full_path: "tc_1.tcs_core_state.RUN_STATUS",
                byte_offset: tc1_base.wrapping_add(0x18),
                access: CsrAccessPermission::ReadOnly,
                reset_value: 1,
                bitfields: &Self::RUN_STATUS_BITFIELDS,
            },
            CsrRegisterDescriptor {
                full_path: "tc_1.tcs_core_state.PC",
                byte_offset: tc1_base.wrapping_add(0x58),
                access: CsrAccessPermission::ReadWrite,
                reset_value: 0,
                bitfields: &Self::VALUE64_BITFIELDS,
            },
            CsrRegisterDescriptor {
                full_path: "tc_1.tcs_core_state.PROGRAM_LOCATION",
                byte_offset: tc1_base.wrapping_add(0xA0),
                access: CsrAccessPermission::ReadWrite,
                reset_value: 0,
                bitfields: &Self::VALUE64_BITFIELDS,
            },
        ]
    }

    /// Returns the structured `asic_sw.tools.RegisterTranslatorData` [`CsrRegisterDescriptor`] list
    /// for this chip generation.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn csr_descriptors(&self) -> Vec<CsrRegisterDescriptor> {
        let mut list = self.tensor_core_csr_descriptors();
        list.extend([
            CsrRegisterDescriptor {
                full_path: "ici_router.ICI_ROUTER_LINK_STATUS_0",
                byte_offset: BAR0_CSR_ICI_ROUTER_LINK_STATE,
                access: CsrAccessPermission::ReadOnly,
                reset_value: 0x0F,
                bitfields: &Self::VALUE64_BITFIELDS,
            },
            CsrRegisterDescriptor {
                full_path: "ici_router.ICI_BARRIERS_STATE",
                byte_offset: BAR0_CSR_ICI_ROUTER_LINK_STATE.wrapping_add(8),
                access: CsrAccessPermission::ReadWrite,
                reset_value: 0,
                bitfields: &Self::VALUE64_BITFIELDS,
            },
            CsrRegisterDescriptor {
                full_path: "ici_router.ICI_CRC_ERROR_COUNT",
                byte_offset: BAR0_CSR_ICI_ROUTER_LINK_STATE.wrapping_add(16),
                access: CsrAccessPermission::WriteOneToClear,
                reset_value: 0,
                bitfields: &Self::VALUE64_BITFIELDS,
            },
            CsrRegisterDescriptor {
                full_path: "ici_router.ICI_ROUTING_TABLE_CTRL",
                byte_offset: BAR0_CSR_ICI_ROUTING_TABLE_CTRL,
                access: CsrAccessPermission::ReadWrite,
                reset_value: 0,
                bitfields: &Self::VALUE64_BITFIELDS,
            },
            CsrRegisterDescriptor {
                full_path: "ici_router.ICI_PORT_0_HEALTH_FLAGS",
                byte_offset: BAR0_CSR_ICI_PORT_HEALTH_BASE,
                access: CsrAccessPermission::ReadOnly,
                reset_value: IciLinkHealthFlags::nominal_healthy_for_generation(self.generation)
                    .bits(),
                bitfields: &Self::VALUE64_BITFIELDS,
            },
            CsrRegisterDescriptor {
                full_path: "sc_0.scs_core_state.SPMEM_WINDOW_BASE",
                byte_offset: BAR0_CSR_SPARSECORE_SPMEM_WINDOW_BASE,
                access: CsrAccessPermission::ReadWrite,
                reset_value: 0,
                bitfields: &Self::VALUE64_BITFIELDS,
            },
            CsrRegisterDescriptor {
                full_path: "sc_0.scs_core_state.SYNC_HANDSHAKE",
                byte_offset: BAR0_CSR_SPARSECORE_SYNC_HANDSHAKE,
                access: CsrAccessPermission::ReadWrite,
                reset_value: 0,
                bitfields: &Self::VALUE64_BITFIELDS,
            },
            CsrRegisterDescriptor {
                full_path: "hbm_mc.HBM_MC_ECC_CORR_COUNT",
                byte_offset: BAR0_CSR_HBM_DMA_RING_HEAD.wrapping_add(0x100),
                access: CsrAccessPermission::WriteOneToClear,
                reset_value: 0,
                bitfields: &Self::VALUE64_BITFIELDS,
            },
            CsrRegisterDescriptor {
                full_path: "hbm_mc.HBM_MC_ECC_UNCORR_COUNT",
                byte_offset: BAR0_CSR_HBM_DMA_RING_HEAD.wrapping_add(0x108),
                access: CsrAccessPermission::WriteOneToClear,
                reset_value: 0,
                bitfields: &Self::VALUE64_BITFIELDS,
            },
            CsrRegisterDescriptor {
                full_path: "hbm_mc.HBM_BANDWIDTH_COUNTER",
                byte_offset: BAR0_CSR_HBM_DMA_RING_HEAD.wrapping_add(0x110),
                access: CsrAccessPermission::ReadOnly,
                reset_value: 0,
                bitfields: &Self::VALUE64_BITFIELDS,
            },
            CsrRegisterDescriptor {
                full_path: "chip_id.GLOBAL_CHIP_ID",
                byte_offset: self.global_chip_id_csr,
                access: CsrAccessPermission::ReadOnly,
                reset_value: 0,
                bitfields: &Self::VALUE64_BITFIELDS,
            },
            CsrRegisterDescriptor {
                full_path: "gasket_att.ATT_BASE",
                byte_offset: BAR0_CSR_GASKET_ATT_BASE,
                access: CsrAccessPermission::ReadWrite,
                reset_value: 0,
                bitfields: &Self::VALUE64_BITFIELDS,
            },
            CsrRegisterDescriptor {
                full_path: "gasket_att.EXTENDED_ATT_BASE",
                byte_offset: BAR0_CSR_GASKET_EXTENDED_ATT_BASE,
                access: CsrAccessPermission::ReadWrite,
                reset_value: 0,
                bitfields: &Self::VALUE64_BITFIELDS,
            },
            CsrRegisterDescriptor {
                full_path: "gasket_irq.MSI_X_TABLE",
                byte_offset: BAR0_CSR_GASKET_EXTENDED_ATT_BASE.wrapping_add(0x1000),
                access: CsrAccessPermission::ReadWrite,
                reset_value: 0,
                bitfields: &Self::VALUE64_BITFIELDS,
            },
            CsrRegisterDescriptor {
                full_path: "gasket_irq.INTERRUPT_MASK",
                byte_offset: BAR0_CSR_GASKET_EXTENDED_ATT_BASE.wrapping_add(0x1008),
                access: CsrAccessPermission::ReadWrite,
                reset_value: 0,
                bitfields: &Self::VALUE64_BITFIELDS,
            },
            CsrRegisterDescriptor {
                full_path: "gasket_irq.INTERRUPT_STATUS",
                byte_offset: BAR0_CSR_GASKET_EXTENDED_ATT_BASE.wrapping_add(0x1010),
                access: CsrAccessPermission::WriteOneToClear,
                reset_value: 0,
                bitfields: &Self::VALUE64_BITFIELDS,
            },
            CsrRegisterDescriptor {
                full_path: "telemetry.THERMAL_MILLICELSIUS",
                byte_offset: BAR0_CSR_THERMAL_MILLICELSIUS,
                access: CsrAccessPermission::ReadOnly,
                reset_value: 42_000,
                bitfields: &Self::VALUE64_BITFIELDS,
            },
            CsrRegisterDescriptor {
                full_path: "telemetry.POWER_MILLIWATTS",
                byte_offset: BAR0_CSR_POWER_MILLIWATTS,
                access: CsrAccessPermission::ReadOnly,
                reset_value: 195_000,
                bitfields: &Self::VALUE64_BITFIELDS,
            },
            CsrRegisterDescriptor {
                full_path: "telemetry.DUTY_CYCLE_PCT",
                byte_offset: BAR0_CSR_POWER_MILLIWATTS.wrapping_add(8),
                access: CsrAccessPermission::ReadOnly,
                reset_value: 95,
                bitfields: &Self::VALUE64_BITFIELDS,
            },
            CsrRegisterDescriptor {
                full_path: "hib.HIB_REVISION_ID",
                byte_offset: self.hib_revision_csr,
                access: CsrAccessPermission::ReadOnly,
                reset_value: (u64::from(self.generation.pcie_device_id()) << 16) | 0x0101,
                bitfields: &Self::VALUE64_BITFIELDS,
            },
            CsrRegisterDescriptor {
                full_path: "hib.HIB_INIT_CONTROL",
                byte_offset: self.hib_init_control_csr,
                access: CsrAccessPermission::ReadWrite,
                reset_value: 0,
                bitfields: &Self::VALUE64_BITFIELDS,
            },
            CsrRegisterDescriptor {
                full_path: "hib.HIB_DMA_HOST_QUEUE_BASE",
                byte_offset: self.hib_dma_queue_base_csr,
                access: CsrAccessPermission::ReadWrite,
                reset_value: 0,
                bitfields: &Self::VALUE64_BITFIELDS,
            },
            CsrRegisterDescriptor {
                full_path: "hib.HIB_DMA_HOST_QUEUE_SIZE",
                byte_offset: self.hib_dma_queue_size_csr,
                access: CsrAccessPermission::ReadWrite,
                reset_value: 64,
                bitfields: &Self::VALUE64_BITFIELDS,
            },
            CsrRegisterDescriptor {
                full_path: "hib_pll.PLL_MULTIPLIER_CONFIG",
                byte_offset: self.pll_multiplier_config_csr,
                access: CsrAccessPermission::ReadWrite,
                reset_value: u64::from(self.nominal_pll_frequency_khz.0),
                bitfields: &Self::VALUE64_BITFIELDS,
            },
            CsrRegisterDescriptor {
                full_path: "hib_pll.PLL_LOCK_STATUS",
                byte_offset: self.pll_lock_status_csr,
                access: CsrAccessPermission::ReadOnly,
                reset_value: PllLockStatusFlags::required_for_generation(self.generation).bits(),
                bitfields: &Self::VALUE64_BITFIELDS,
            },
            CsrRegisterDescriptor {
                full_path: "hib_pll.CLOCK_ISLAND_POWER_CONTROL",
                byte_offset: self.clock_island_control_csr,
                access: CsrAccessPermission::ReadWrite,
                reset_value: 0,
                bitfields: &Self::VALUE64_BITFIELDS,
            },
            CsrRegisterDescriptor {
                full_path: "hib_pll.CLOCK_ISLAND_POWER_STATUS",
                byte_offset: self.clock_island_status_csr,
                access: CsrAccessPermission::ReadOnly,
                reset_value: ClockIslandPowerFlags::required_for_generation(self.generation).bits(),
                bitfields: &Self::VALUE64_BITFIELDS,
            },
            CsrRegisterDescriptor {
                full_path: "hbm_mc.HBM_ECC_SCRUB_CONTROL",
                byte_offset: self.hbm_ecc_scrub_csr,
                access: CsrAccessPermission::ReadWrite,
                reset_value: 0,
                bitfields: &Self::VALUE64_BITFIELDS,
            },
        ]);
        if self.sc0_run_status_csr != 0 {
            let sc0_base = self.sc0_run_status_csr & !0xFF_u64;
            list.extend([
                CsrRegisterDescriptor {
                    full_path: "sc_0.scs_core_state.CORE_RESET",
                    byte_offset: sc0_base,
                    access: CsrAccessPermission::WriteOnly,
                    reset_value: 0,
                    bitfields: &Self::VALUE64_BITFIELDS,
                },
                CsrRegisterDescriptor {
                    full_path: "sc_0.scs_core_state.RUN_STATUS",
                    byte_offset: self.sc0_run_status_csr,
                    access: CsrAccessPermission::ReadOnly,
                    reset_value: 1,
                    bitfields: &Self::RUN_STATUS_BITFIELDS,
                },
                CsrRegisterDescriptor {
                    full_path: "sc_0.scs_core_state.PC",
                    byte_offset: sc0_base.wrapping_add(0x58),
                    access: CsrAccessPermission::ReadWrite,
                    reset_value: 0,
                    bitfields: &Self::VALUE64_BITFIELDS,
                },
                CsrRegisterDescriptor {
                    full_path: "sc_0.scs_core_state.PROGRAM_LOCATION",
                    byte_offset: sc0_base.wrapping_add(0xA0),
                    access: CsrAccessPermission::ReadWrite,
                    reset_value: 0,
                    bitfields: &Self::VALUE64_BITFIELDS,
                },
                CsrRegisterDescriptor {
                    full_path: "sc_0.scs_core_state.DMA_QUEUE_HEAD",
                    byte_offset: sc0_base.wrapping_add(0xB0),
                    access: CsrAccessPermission::ReadWrite,
                    reset_value: 0,
                    bitfields: &Self::VALUE64_BITFIELDS,
                },
                CsrRegisterDescriptor {
                    full_path: "sc_0.scs_core_state.DMA_QUEUE_TAIL",
                    byte_offset: sc0_base.wrapping_add(0xB8),
                    access: CsrAccessPermission::ReadWrite,
                    reset_value: 0,
                    bitfields: &Self::VALUE64_BITFIELDS,
                },
                CsrRegisterDescriptor {
                    full_path: "sc_0.scs_core_state.GATHER_SCATTER_STATUS",
                    byte_offset: sc0_base.wrapping_add(0xC0),
                    access: CsrAccessPermission::ReadOnly,
                    reset_value: 0,
                    bitfields: &Self::RUN_STATUS_BITFIELDS,
                },
            ]);
        }
        list
    }

    /// Converts this [`ChipRegisterMap`]'s full CSR descriptor tree into a wire-compatible
    /// [`crate::proto::RegisterTranslatorDataProto`].
    #[must_use]
    pub fn to_register_translator_proto(&self) -> crate::proto::RegisterTranslatorDataProto {
        let registers = self
            .csr_descriptors()
            .into_iter()
            .map(|d| crate::proto::EncodedRegister {
                name: String::from(d.full_path),
                offset: d.byte_offset,
                width: 8,
                register_data_index: 0,
                register_data: Vec::new(),
            })
            .collect();
        crate::proto::RegisterTranslatorDataProto {
            nodes: vec![crate::proto::EncodedNode {
                mnemonic: String::from(self.chip_codename),
                registers,
                memories: Vec::new(),
                tag: vec![format!("abi_{}", self.hardware_abi_version)],
                base_offset: 0,
                layout_index: self.generation as i32,
            }],
            register_data_table: Vec::new(),
            node_layout_table: Vec::new(),
        }
    }

    /// Returns all [`CsrCatalogEntry`] records for this chip generation from [`global_csr_register_catalog`].
    #[must_use]
    pub fn catalog_entries(&self) -> Vec<CsrCatalogEntry> {
        global_csr_register_catalog()
            .iter()
            .copied()
            .filter(|e| e.generation == self.generation)
            .collect()
    }

    /// Looks up a hardware [`CsrRegisterDescriptor`] on this [`ChipRegisterMap`] by full or leaf symbolic name,
    ///
    /// searching both core architectural CSRs and the full [`global_csr_register_catalog`].
    ///
    /// # Arguments
    ///
    /// * `query_name` - Full hierarchical CSR path or leaf register name.
    #[must_use]
    pub fn lookup_by_name(&self, query_name: &str) -> Option<CsrRegisterDescriptor> {
        let trimmed = query_name.trim();
        if let Some(core_desc) = self.csr_descriptors().into_iter().find(|desc| {
            desc.full_path == trimmed
                || desc
                    .full_path
                    .rsplit_once('.')
                    .is_some_and(|(_, leaf)| leaf == trimmed)
        }) {
            return Some(core_desc);
        }
        global_csr_register_catalog()
            .iter()
            .find(|entry| {
                entry.generation == self.generation
                    && (entry.full_path == trimmed
                        || entry
                            .full_path
                            .rsplit_once('.')
                            .is_some_and(|(_, leaf)| leaf == trimmed))
            })
            .map(|e| e.to_descriptor())
    }

    /// Looks up a hardware [`CsrRegisterDescriptor`] on this [`ChipRegisterMap`] by physical BAR0 MMIO byte offset,
    ///
    /// searching both core architectural CSRs and the full [`global_csr_register_catalog`].
    ///
    /// # Arguments
    ///
    /// * `byte_offset` - Physical BAR0 MMIO byte offset.
    #[must_use]
    pub fn lookup_by_offset(&self, byte_offset: u64) -> Option<CsrRegisterDescriptor> {
        if let Some(core_desc) = self
            .csr_descriptors()
            .into_iter()
            .find(|desc| desc.byte_offset == byte_offset)
        {
            return Some(core_desc);
        }
        global_csr_register_catalog()
            .iter()
            .find(|entry| entry.generation == self.generation && entry.byte_offset == byte_offset)
            .map(|e| e.to_descriptor())
    }

    /// Looks up a hardware [`CsrRegisterDescriptor`] by full or suffix symbolic name
    /// (e.g., `"tc_0.tcs_core_state.RUN_STATUS"`, `"RUN_STATUS"`, `"PC"`, `"GLOBAL_CHIP_ID"`).
    ///
    /// # Arguments
    ///
    /// * `generation` - Cloud TPU hardware generation (`V2..=V7x`).
    /// * `query_name` - Full hierarchical CSR path or leaf register name.
    #[must_use]
    pub fn lookup_csr_by_name(
        generation: TpuGeneration,
        query_name: &str,
    ) -> Option<CsrRegisterDescriptor> {
        Self::for_generation(generation).lookup_by_name(query_name)
    }

    /// Looks up a hardware [`CsrRegisterDescriptor`] by physical BAR0 MMIO byte offset.
    ///
    /// # Arguments
    ///
    /// * `generation` - Cloud TPU hardware generation (`V2..=V7x`).
    /// * `byte_offset` - Physical BAR0 MMIO byte offset.
    #[must_use]
    pub fn lookup_csr_by_offset(
        generation: TpuGeneration,
        byte_offset: u64,
    ) -> Option<CsrRegisterDescriptor> {
        Self::for_generation(generation).lookup_by_offset(byte_offset)
    }

    /// Resolves a hierarchical `asic_sw` CSR path (including `csr_register_map.json` paths such as `"tile0.tensor_core0.pxc.run_status"`, `"ici.router.link_status_0"`,
    ///
    /// `"sparse_core0.scs.status"`, `"hbm.mc0.ecc_corr_count"`) to its [`CsrRegisterDescriptor`] on this [`ChipRegisterMap`].
    ///
    /// # Arguments
    ///
    /// * `hierarchical_path` - Hierarchical CSR register path string.
    #[must_use]
    pub fn resolve_hierarchical_csr_path(
        &self,
        hierarchical_path: &str,
    ) -> Option<CsrRegisterDescriptor> {
        if let Some(exact) = self.lookup_by_name(hierarchical_path) {
            return Some(exact);
        }
        let lower = hierarchical_path.trim().to_ascii_lowercase();
        if let Some(cat_match) = global_csr_register_catalog().iter().find(|entry| {
            entry.generation == self.generation && entry.full_path.to_ascii_lowercase() == lower
        }) {
            return Some(cat_match.to_descriptor());
        }
        let mapped_name = if lower.contains("tensor_core1") {
            if lower.contains("pc") {
                "tc_1.tcs_core_state.PC"
            } else if lower.contains("program_location") {
                "tc_1.tcs_core_state.PROGRAM_LOCATION"
            } else {
                "tc_1.tcs_core_state.RUN_STATUS"
            }
        } else if lower.contains("sparse_core") {
            if lower.contains("pc") {
                "sc_0.scs_core_state.PC"
            } else {
                "sc_0.scs_core_state.RUN_STATUS"
            }
        } else if lower.contains("ici") {
            "ici_router.ICI_ROUTER_LINK_STATUS_0"
        } else if lower.contains("ecc_corr") {
            "hbm_mc.HBM_MC_ECC_CORR_COUNT"
        } else if lower.contains("ecc_uncorr") {
            "hbm_mc.HBM_MC_ECC_UNCORR_COUNT"
        } else if lower.contains("thermal") {
            "telemetry.THERMAL_MILLICELSIUS"
        } else if lower.contains("power") {
            "telemetry.POWER_MILLIWATTS"
        } else if lower.contains("run_status") {
            "tc_0.tcs_core_state.RUN_STATUS"
        } else {
            return None;
        };
        self.lookup_by_name(mapped_name)
    }
}

/// `PCIe` BAR0 MMIO register offset for `TensorCore` 0 Run Control CSR.
pub const BAR0_CSR_TENSORCORE_RUN_CONTROL: u64 = 0x0000_1000;

/// `PCIe` BAR0 MMIO register offset for `TensorCore` 0 `SyncFlag` Completion Counter CSR.
pub const BAR0_CSR_TENSORCORE_SYNC_FLAG: u64 = 0x0000_1008;

/// `PCIe` BAR0 MMIO register offset for `TensorCore` 0 Execution Status CSR.
pub const BAR0_CSR_TENSORCORE_STATUS: u64 = 0x0000_1010;

/// `PCIe` BAR0 MMIO register offset for `TensorCore` 0 Program Counter CSR.
pub const BAR0_CSR_TENSORCORE_PC: u64 = 0x0000_1018;

/// `PCIe` BAR0 MMIO register offset for `SyncFlag` table base (`0x2000`).
pub const BAR0_CSR_SYNC_FLAG_BASE: u64 = 0x0000_2000;

/// `PCIe` BAR0 MMIO register offset for `SparseCore` `SC0..SC3` Run Control CSR (`0x4000`).
pub const BAR0_CSR_SPARSECORE_RUN_CONTROL: u64 = 0x0000_4000;

/// `PCIe` BAR0 MMIO register base offset for `SparseCore` `SC0..SC3` `SpMemAddress` scratchpad tile windows (`0x4020`, stride `0x10`).
pub const BAR0_CSR_SPARSECORE_SPMEM_WINDOW_BASE: u64 = 0x0000_4020;

/// `PCIe` BAR0 MMIO byte stride between adjacent `SparseCore` subcore (`SC0..SC3`) `SpMemAddress` tile window CSR pairs (`16` B).
pub const BAR0_CSR_SPARSECORE_SPMEM_WINDOW_STRIDE: u64 = 0x0010;

/// `PCIe` BAR0 MMIO register offset for `SparseCore` <-> `TensorCore` producer-consumer `SyncFlag` handshake CSR (`0x4060`).
pub const BAR0_CSR_SPARSECORE_SYNC_HANDSHAKE: u64 = 0x0000_4060;

/// `PCIe` BAR0 MMIO register offset for Gasket simple Address Translation Table (ATT) base (`0x5000`).
pub const BAR0_CSR_GASKET_ATT_BASE: u64 = 0x0000_5000;

/// `PCIe` BAR0 MMIO register offset for Gasket 2-level extended Address Translation Table (ATT) base (`0x6000`).
pub const BAR0_CSR_GASKET_EXTENDED_ATT_BASE: u64 = 0x0000_6000;

/// `PCIe` BAR0 MMIO register offset for HBM DMA descriptor ring head pointer (`0x8000`).
pub const BAR0_CSR_HBM_DMA_RING_HEAD: u64 = 0x0000_8000;

/// `PCIe` BAR0 MMIO register offset for HBM DMA descriptor ring tail doorbell (`0x8008`).
pub const BAR0_CSR_HBM_DMA_RING_TAIL: u64 = 0x0000_8008;

/// `PCIe` BAR0 MMIO register offset for ICI optical/electrical router link state (`0x9000`).
pub const BAR0_CSR_ICI_ROUTER_LINK_STATE: u64 = 0x0000_9000;

/// `PCIe` BAR0 MMIO register offset for optical ICI switch routing table control & commit CSR (`0x9020`).
pub const BAR0_CSR_ICI_ROUTING_TABLE_CTRL: u64 = 0x0000_9020;

/// `PCIe` BAR0 MMIO register base offset for per-port optical ICI link-health telemetry (`0x9100`, ports `0..=5`, stride `0x18`).
pub const BAR0_CSR_ICI_PORT_HEALTH_BASE: u64 = 0x0000_9100;

/// `PCIe` BAR0 MMIO byte stride between adjacent optical ICI port telemetry blocks (`+0x00` flags, `+0x08` FEC errors, `+0x10` credit stalls).
pub const BAR0_CSR_ICI_PORT_HEALTH_STRIDE: u64 = 0x0018;

/// `PCIe` BAR2 MMIO byte offset for the `DeepSea` ICI switch unicast routing table (`0x0009_0000`).
pub const BAR2_ICI_SWITCH_UNICAST_TABLE_OFFSET: u64 = 0x0009_0000;

/// `PCIe` BAR0 MMIO register offset for ASIC junction temperature in millicelsius (`0xA000`).
pub const BAR0_CSR_THERMAL_MILLICELSIUS: u64 = 0x0000_A000;

/// `PCIe` BAR0 MMIO register offset for board power draw in milliwatts (`0xA008`).
pub const BAR0_CSR_POWER_MILLIWATTS: u64 = 0x0000_A008;

/// `PCIe` BAR0 MMIO register offset for `TensorCore` duty cycle percentage (`0xA010`).
pub const BAR0_CSR_DUTY_CYCLE_PERCENT: u64 = 0x0000_A010;
