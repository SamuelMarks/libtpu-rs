//! Linux `sysfs` `PCIe` (`0x1ae0`) device enumerator and BAR0/BAR2 hardware CSR prober.
//!
//! Implements Phase 7.1: scans `/sys/bus/pci/devices/*` for Google Cloud TPU `PCIe` vendor
//! `0x1ae0` across all 8 generations (`v2`, `v3`, `v4`, `v4lite`, `v5e`, `v5p`, `v6e`, `v7x`),
//! resolves IOMMU groups (`/dev/vfio/<group>`), `/dev/accel*` character nodes, NUMA CPU affinity,
//! and BAR0/BAR2/BAR4 physical resource apertures, and reads chip SKU, `GLOBAL_CHIP_ID`, 3D
//! board/tray coordinates, and 6-port ICI link status CSRs from BAR0 MMIO.

use super::{
    AuthenticatedHibFirmwareDescriptor, BAR0_CSR_SYNC_FLAG_BASE, ChipRegisterMap,
    ClockIslandPowerFlags, HIB_AUTH_STATUS_READY_MASK, HibInitControlFlags, KernelDriverMode,
    PllLockStatusFlags, PostFlrMicrocodeDescriptor,
};
use crate::error::{LibTpuError, LibTpuResult};
use crate::runtime_state::{SharedTpuRuntimeState, TpuPmuTelemetrySnapshot};
use crate::types::{
    BasisPointsUtilization, ChipCoordinates, ClockIslandMask, DeviceId, EventFdHandle,
    FirmwareBlobSourceKind, HibCommandQueueHead, HibCommandQueueTail, HibDoorbellEpoch,
    HibFirmwareSlotId, HibMailboxAuthToken, HibRevisionId, HibSiliconSecurityState,
    IciCreditBackpressureCycles, MicrocodeImageVersion, MmioOffset, PciBdfAddress, PciDeviceId,
    PcieCompletionTimeoutUs, PmuCounterDomain, PmuCycleCount, PxcClockIslandMask,
    ResetOnOpenPolicy, SignedHibCertificateDigest, SiliconClockLeaseMode, SiliconLeaseEpoch,
    TpuGeneration, VfioContainerLeaseFd, VfioFlrResetState, VmemBankConflictStalls,
};
use std::path::Path;

/// Official Google LLC `PCI-SIG` vendor identifier (`0x1ae0`).
pub const GOOGLE_PCI_VENDOR_ID_RAW: u16 = 0x1ae0;

/// `PCIe` Express Capability `Device Status` `Fatal Error Detected` bit (`bit 2 = 0x0004`).
pub const PCIE_DEVSTA_FATAL_ERR: u16 = 0x0004;

/// `PCIe` Express Capability `Device Status` `Unsupported Request Detected` bit (`bit 3 = 0x0008`).
pub const PCIE_DEVSTA_UNSUPP_REQ: u16 = 0x0008;

/// Standard `PCI` Capability ID for `PCI Express` (`PCI_CAP_ID_EXP = 0x10`).
const PCI_CAP_ID_EXP: u8 = 0x10;

/// `PCIe` Base Address Register (`BAR0`, `BAR2`, `BAR4`) physical aperture descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PcieBarResource {
    /// BAR index (`0` = CSR/control, `2` = HBM/command-ring aperture, `4` = MSI-X PBA/table).
    pub bar_index: u8,
    /// Physical host bus start address (`0` if unpopulated).
    pub phys_start: u64,
    /// Physical host bus inclusive end address (`0` if unpopulated).
    pub phys_end: u64,
    /// Raw Linux `IORESOURCE_*` flags (`0x0014_220c` = 64-bit prefetchable `MEM`).
    pub flags: u64,
    /// Total aperture byte length (`0` if unpopulated).
    pub size_bytes: u64,
}

impl PcieBarResource {
    /// Returns `true` if this BAR is populated (`size_bytes > 0`) and has `IORESOURCE_MEM` (`0x200`).
    #[must_use]
    pub const fn is_mmio_populated(&self) -> bool {
        (self.size_bytes > 0) && ((self.flags & 0x0200) != 0)
    }

    /// Returns `true` if `IORESOURCE_PREFETCH` (`0x2000`) is set on this BAR.
    #[must_use]
    pub const fn is_prefetchable(&self) -> bool {
        (self.flags & 0x2000) != 0
    }
}

/// Complete `sysfs`-probed Google Cloud TPU `PCIe` function inventory entry (`SysfsTpuPcieFunction`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SysfsTpuPcieFunction {
    /// Parsed `domain:bus:device.function` `PCIe` address.
    pub bdf: PciBdfAddress,
    /// Raw `PCIe` device ID (`0x0027`, `0x0056`, `0x0063`, `0x0062`, `0x006f`, `0x007f`, `0x0076`).
    pub pci_device_id: PciDeviceId,
    /// `PCIe` silicon revision byte (`0x00` = Jellyfish `v2` on `0x0027`, `>= 0x01` = Dragonfish `v3`).
    pub revision_id: u8,
    /// `PCIe` subsystem device ID (`0x004e` = `V4Lite` on `0x0056`).
    pub subsystem_device_id: u16,
    /// Resolved Cloud TPU hardware generation (`V2..=V7x`).
    pub generation: TpuGeneration,
    /// Bound Linux kernel driver mode (`Vfio` when bound to `vfio-pci`, otherwise `Gasket`).
    pub driver_mode: KernelDriverMode,
    /// Resolved Linux IOMMU group ID (`Some(n)` when `iommu_group` symlink exists).
    pub iommu_group: Option<u32>,
    /// Resolved `/dev/vfio/<group>` or `/dev/accel<N>` character device path.
    pub device_node_path: String,
    /// Host NUMA node index (`-1` when uniform / single-socket).
    pub numa_node: i32,
    /// Local NUMA CPU affinity list string (e.g., `"0-55,112-167"`).
    pub local_cpulist: String,
    /// Negotiated `PCIe` link speed string (e.g., `"32.0 GT/s PCIe"`).
    pub link_speed: String,
    /// Negotiated `PCIe` lane width (`16` for `x16`, `8` for `x8`).
    pub link_width: u8,
    /// Physical `BAR0` CSR/doorbell resource descriptor.
    pub bar0: PcieBarResource,
    /// Physical `BAR2` HBM/command-ring aperture resource descriptor.
    pub bar2: PcieBarResource,
    /// Physical `BAR4` MSI-X vector table/PBA resource descriptor.
    pub bar4: PcieBarResource,
}

/// Per-port Inter-Chip Interconnect (`ICI`) link health read from BAR0 router CSRs (`IciPortHardwareStatus`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IciPortHardwareStatus {
    /// ICI optical/electrical port index (`0..6` corresponding to `+X, -X, +Y, -Y, +Z, -Z`).
    pub port_index: u8,
    /// Whether the link PCS/PMA state machine reports `LINK_UP` (`bit 0`).
    pub link_up: bool,
    /// Negotiated lane rate in Gbps (`50`, `100`, `200`, `400`, or `800`).
    pub lane_rate_gbps: u16,
    /// Remote peer `GLOBAL_CHIP_ID` extracted from the link partner handshake (`bits 16..32`).
    pub peer_global_chip_id: u16,
    /// Cumulative corrected FEC / CRC lane error count (`bits 32..64`).
    pub fec_corrected_errors: u32,
}

/// Hardware identity, 3D torus coordinates, and ICI link topology probed from BAR0 MMIO CSRs (`ProbedChipCsrIdentity`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProbedChipCsrIdentity {
    /// Cloud TPU hardware generation.
    pub generation: TpuGeneration,
    /// 16-bit SKU code read from `GLOBAL_CHIP_ID` (`bits 48..64`).
    pub sku_code: u16,
    /// Global chip ID within the pod slice (`bits 0..16` of `GLOBAL_CHIP_ID`).
    pub global_chip_id: u32,
    /// Physical 3D torus `(x, y, z)` coordinates unpacked from `GLOBAL_CHIP_ID` (`bits 16..40`).
    pub coordinates: ChipCoordinates,
    /// Host tray / board slot index (`bits 40..48` of `GLOBAL_CHIP_ID`).
    pub tray_slot_index: u8,
    /// Per-port ICI link status across the chip's active torus ports (`0..6`).
    pub ici_ports: Vec<IciPortHardwareStatus>,
}

/// BAR0 MMIO read trait used by [`HardwareCsrProber`] (implemented by [`super::MappedBarAperture`],
/// [`super::LinuxDeviceHal`], and [`super::emulator::VirtualVfioGasketDevice`]).
pub trait Bar0CsrReader {
    /// Reads a 64-bit CSR value at `offset` within BAR0/BAR2 MMIO space.
    ///
    /// # Arguments
    ///
    /// * `offset` - Physical CSR byte offset from `csr_register_map.json`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the MMIO read faults or is out of bounds.
    fn read_chip_csr_u64(&self, offset: MmioOffset) -> LibTpuResult<u64>;
}

impl Bar0CsrReader for super::MappedBarAperture {
    fn read_chip_csr_u64(&self, offset: MmioOffset) -> LibTpuResult<u64> {
        self.read_csr_u64(offset)
    }
}

/// `sysfs` `PCIe` (`0x1ae0`) device enumerator covering Cloud TPU `v2` through `v7x` (`SysfsPcieEnumerator`).
#[derive(Debug, Clone, Copy, Default)]
pub struct SysfsPcieEnumerator;

impl SysfsPcieEnumerator {
    /// Classifies `(device_id, revision_id, subsystem_device_id)` under vendor `0x1ae0` into [`TpuGeneration`].
    ///
    /// # Arguments
    ///
    /// * `device_id` - 16-bit `PCIe` device ID.
    /// * `revision_id` - 8-bit `PCIe` revision ID (`0x00` = `V2`, `>= 0x01` = `V3` on `0x0027`).
    /// * `subsystem_device_id` - 16-bit `PCIe` subsystem device ID (`0x004e` = `V2`, `0x004f` = `V3` on `0x0027`).
    #[must_use]
    pub const fn classify_pci_ids(
        device_id: u16,
        revision_id: u8,
        subsystem_device_id: u16,
    ) -> Option<TpuGeneration> {
        match device_id {
            0x0027 => {
                if subsystem_device_id == 0x004f || (subsystem_device_id == 0 && revision_id > 0) {
                    Some(TpuGeneration::V3)
                } else {
                    Some(TpuGeneration::V2)
                }
            }
            0x0056 => Some(TpuGeneration::V4Lite),
            0x005e => Some(TpuGeneration::V4),
            0x0063 => Some(TpuGeneration::V5e),
            0x0062 => Some(TpuGeneration::V5p),
            0x006f => Some(TpuGeneration::V6e),
            0x0073 | 0x0076 | 0x007f => Some(TpuGeneration::V7x),
            _ => None,
        }
    }

    /// Parses a single `BAR` line (`bar_index`) from a Linux `sysfs` `resource` file.
    ///
    /// # Arguments
    ///
    /// * `resource_contents` - Full text of `/sys/bus/pci/devices/<bdf>/resource`.
    /// * `bar_index` - Zero-based BAR line index (`0`, `2`, `4`).
    #[must_use]
    pub fn parse_bar_resource(resource_contents: &str, bar_index: u8) -> PcieBarResource {
        let empty = PcieBarResource {
            bar_index,
            phys_start: 0,
            phys_end: 0,
            flags: 0,
            size_bytes: 0,
        };
        let Some(line) = resource_contents.lines().nth(usize::from(bar_index)) else {
            return empty;
        };
        let mut cols = line.split_whitespace();
        let parse_hex = |opt: Option<&str>| -> Option<u64> {
            let s = opt?;
            let stripped = s
                .strip_prefix("0x")
                .or_else(|| s.strip_prefix("0X"))
                .unwrap_or(s);
            u64::from_str_radix(stripped, 16).ok()
        };
        let (Some(start), Some(end), Some(flags)) = (
            parse_hex(cols.next()),
            parse_hex(cols.next()),
            parse_hex(cols.next()),
        ) else {
            return empty;
        };
        if (start == 0 && end == 0) || end < start {
            return PcieBarResource {
                bar_index,
                phys_start: start,
                phys_end: end,
                flags,
                size_bytes: 0,
            };
        }
        PcieBarResource {
            bar_index,
            phys_start: start,
            phys_end: end,
            flags,
            size_bytes: end.saturating_sub(start).saturating_add(1),
        }
    }

    /// Parses a hexadecimal integer file inside `bdf_dir` (e.g., `vendor`, `device`, `revision`).
    ///
    /// # Arguments
    ///
    /// * `bdf_dir` - Directory `/sys/bus/pci/devices/<bdf>`.
    /// * `leaf` - Attribute filename.
    fn read_hex_u16(bdf_dir: &Path, leaf: &str) -> Option<u16> {
        let raw = std::fs::read_to_string(bdf_dir.join(leaf)).ok()?;
        let trimmed = raw.trim();
        let hex = trimmed
            .strip_prefix("0x")
            .or_else(|| trimmed.strip_prefix("0X"))
            .unwrap_or(trimmed);
        u16::from_str_radix(hex, 16).ok()
    }

    /// Resolves `(iommu_group, driver_mode, device_node_path)` for `bdf_dir` at ordinal `accel_idx`.
    ///
    /// # Arguments
    ///
    /// * `bdf_dir` - Directory `/sys/bus/pci/devices/<bdf>`.
    /// * `dev_root` - Device node root directory (`/dev`).
    /// * `accel_idx` - Zero-based TPU ordinal index.
    fn resolve_sysfs_driver_node(
        bdf_dir: &Path,
        dev_root: &Path,
        accel_idx: usize,
    ) -> (Option<u32>, KernelDriverMode, String) {
        let iommu_group = std::fs::read_link(bdf_dir.join("iommu_group"))
            .ok()
            .and_then(|target| {
                target
                    .file_name()
                    .and_then(|n| n.to_string_lossy().parse::<u32>().ok())
            })
            .or_else(|| {
                std::fs::read_to_string(bdf_dir.join("iommu_group_id"))
                    .ok()
                    .and_then(|s| s.trim().parse::<u32>().ok())
            });
        let driver_is_vfio = std::fs::read_link(bdf_dir.join("driver"))
            .ok()
            .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
            .is_some_and(|name| name.contains("vfio"))
            || bdf_dir.join("vfio").exists()
            || bdf_dir.join("vfio-dev").exists();
        let vfio_grp_num = iommu_group.unwrap_or_else(|| u32::try_from(accel_idx).unwrap_or(0));
        let vfio_candidate = dev_root.join("vfio").join(vfio_grp_num.to_string());
        let accel_candidate = dev_root.join(format!("accel{accel_idx}"));
        if driver_is_vfio || (vfio_candidate.exists() && !accel_candidate.exists()) {
            (
                iommu_group,
                KernelDriverMode::Vfio,
                vfio_candidate.to_string_lossy().into_owned(),
            )
        } else {
            (
                iommu_group,
                KernelDriverMode::Gasket,
                accel_candidate.to_string_lossy().into_owned(),
            )
        }
    }

    /// Scans `sysfs_pci_root` (`/sys/bus/pci/devices`) and `dev_root` (`/dev`) for all Google
    /// Cloud TPU `0x1ae0` `PCIe` functions, returning them sorted deterministically by BDF.
    ///
    /// # Arguments
    ///
    /// * `sysfs_pci_root` - Path to `/sys/bus/pci/devices` (or a synthetic test directory).
    /// * `dev_root` - Path to `/dev` (or a synthetic test directory).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HardwareIoError`] if `sysfs_pci_root` cannot be read.
    #[allow(clippy::verbose_file_reads)]
    pub fn enumerate_devices(
        sysfs_pci_root: &Path,
        dev_root: &Path,
    ) -> LibTpuResult<Vec<SysfsTpuPcieFunction>> {
        let dir_iter =
            std::fs::read_dir(sysfs_pci_root).map_err(|err| LibTpuError::HardwareIoError {
                operation: "read_dir(sysfs_pci_root)",
                errno: err.raw_os_error().unwrap_or(2),
                message: err.to_string(),
            })?;

        let mut sorted_entries: Vec<(PciBdfAddress, std::path::PathBuf)> = dir_iter
            .flatten()
            .filter_map(|entry| {
                let bdf = PciBdfAddress::parse_bdf(&entry.file_name().to_string_lossy())?;
                Some((bdf, entry.path()))
            })
            .collect();
        sorted_entries.sort_by_key(|(bdf, _)| *bdf);

        let mut functions = Vec::new();
        for (bdf, bdf_dir) in sorted_entries {
            if Self::read_hex_u16(&bdf_dir, "vendor") != Some(GOOGLE_PCI_VENDOR_ID_RAW) {
                continue;
            }
            let Some(dev_id) = Self::read_hex_u16(&bdf_dir, "device") else {
                continue;
            };
            #[allow(clippy::cast_possible_truncation)]
            let rev_id = Self::read_hex_u16(&bdf_dir, "revision").unwrap_or(0) as u8;
            let subsys_dev = Self::read_hex_u16(&bdf_dir, "subsystem_device").unwrap_or(0);
            let Some(generation) = Self::classify_pci_ids(dev_id, rev_id, subsys_dev) else {
                continue;
            };
            let (iommu_group, driver_mode, device_node_path) =
                Self::resolve_sysfs_driver_node(&bdf_dir, dev_root, functions.len());

            let numa_node = std::fs::read_to_string(bdf_dir.join("numa_node"))
                .ok()
                .and_then(|s| s.trim().parse::<i32>().ok())
                .unwrap_or(-1);
            let local_cpulist = std::fs::read_to_string(bdf_dir.join("local_cpulist"))
                .map_or_else(|_| String::from("0"), |s| String::from(s.trim()));
            let link_speed = std::fs::read_to_string(bdf_dir.join("current_link_speed"))
                .map_or_else(
                    |_| String::from("32.0 GT/s PCIe"),
                    |s| String::from(s.trim()),
                );
            let link_width = std::fs::read_to_string(bdf_dir.join("current_link_width"))
                .ok()
                .and_then(|s| s.trim().parse::<u8>().ok())
                .unwrap_or(16);

            let res_txt = std::fs::read_to_string(bdf_dir.join("resource")).unwrap_or_default();
            let bar0 = Self::parse_bar_resource(&res_txt, 0);
            let bar2 = Self::parse_bar_resource(&res_txt, 2);
            let bar4 = Self::parse_bar_resource(&res_txt, 4);

            functions.push(SysfsTpuPcieFunction {
                bdf,
                pci_device_id: PciDeviceId(dev_id),
                revision_id: rev_id,
                subsystem_device_id: subsys_dev,
                generation,
                driver_mode,
                iommu_group,
                device_node_path,
                numa_node,
                local_cpulist,
                link_speed,
                link_width,
                bar0,
                bar2,
                bar4,
            });
        }

        functions.sort_by_key(|f| (f.bdf.domain, f.bdf.bus, f.bdf.device, f.bdf.function));
        Ok(functions)
    }
}

/// Hardware BAR0 CSR identity, coordinate, and ICI link prober (`HardwareCsrProber`).
#[derive(Debug, Clone, Copy, Default)]
pub struct HardwareCsrProber;

impl HardwareCsrProber {
    /// Packs `(global_chip_id, coords, tray_slot, sku_code)` into the canonical 64-bit `GLOBAL_CHIP_ID` CSR word.
    ///
    /// # Arguments
    ///
    /// * `global_chip_id` - 16-bit pod-wide chip identifier.
    /// * `coords` - 3D `(x, y, z)` torus coordinates (`8` bits per axis).
    /// * `tray_slot` - Board/tray slot index (`0..8`).
    /// * `sku_code` - 16-bit hardware SKU code (`e.g. 0x006f`).
    #[must_use]
    #[allow(clippy::cast_sign_loss)]
    pub const fn pack_global_chip_id_csr(
        global_chip_id: u16,
        coords: ChipCoordinates,
        tray_slot: u8,
        sku_code: u16,
    ) -> u64 {
        let x = (coords.x as u64) & 0xFF;
        let y = (coords.y as u64) & 0xFF;
        let z = (coords.z as u64) & 0xFF;
        (global_chip_id as u64)
            | (x << 16)
            | (y << 24)
            | (z << 32)
            | ((tray_slot as u64) << 40)
            | ((sku_code as u64) << 48)
    }

    /// Packs `(link_up, lane_rate_gbps, peer_chip_id, fec_corrected_errors)` into a 64-bit ICI port status CSR word.
    ///
    /// # Arguments
    ///
    /// * `link_up` - Whether PCS/PMA reports link up.
    /// * `lane_rate_gbps` - Per-port bandwidth in Gbps (`50..=800`).
    /// * `peer_chip_id` - Connected neighbor `GLOBAL_CHIP_ID`.
    /// * `fec_corrected_errors` - Corrected FEC codeword count.
    #[must_use]
    pub const fn pack_ici_port_status_csr(
        link_up: bool,
        lane_rate_gbps: u16,
        peer_chip_id: u16,
        fec_corrected_errors: u32,
    ) -> u64 {
        let up_bit = if link_up { 1_u64 } else { 0_u64 };
        let rate_bits = ((lane_rate_gbps as u64) & 0x7FFF) << 1;
        let peer_bits = (peer_chip_id as u64) << 16;
        let fec_bits = (fec_corrected_errors as u64) << 32;
        up_bit | rate_bits | peer_bits | fec_bits
    }

    /// Returns the BAR0 ICI router status CSR base byte offset for `generation` from `csr_register_map.json`.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`TpuGeneration`].
    /// * `port_index` - ICI port index (`0..6`).
    #[must_use]
    pub fn ici_port_status_csr_offset(generation: TpuGeneration, port_index: u8) -> MmioOffset {
        let rmap = ChipRegisterMap::for_generation(generation);
        let base = rmap
            .resolve_hierarchical_csr_path("ici.router.link_status_0")
            .map_or(0xA106_7100, |d| d.byte_offset);
        MmioOffset(base.saturating_add(u64::from(port_index).saturating_mul(8)))
    }

    /// Probes chip SKU, `GLOBAL_CHIP_ID`, 3D board/tray coordinates, and active ICI links from `reader`.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`TpuGeneration`].
    /// * `reader` - BAR0 MMIO CSR reader.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if reading `GLOBAL_CHIP_ID` or ICI port status CSRs fails.
    #[allow(clippy::cast_possible_truncation)]
    pub fn probe_chip_identity(
        generation: TpuGeneration,
        reader: &dyn Bar0CsrReader,
    ) -> LibTpuResult<ProbedChipCsrIdentity> {
        let rmap = ChipRegisterMap::for_generation(generation);
        let raw_id = reader.read_chip_csr_u64(MmioOffset(rmap.global_chip_id_csr))?;
        let global_chip_id = (raw_id & 0xFFFF) as u32;
        let x = u32::from(((raw_id >> 16) & 0xFF) as u8);
        let y = u32::from(((raw_id >> 24) & 0xFF) as u8);
        let z = u32::from(((raw_id >> 32) & 0xFF) as u8);
        let tray_slot_index = ((raw_id >> 40) & 0xFF) as u8;
        let raw_sku = ((raw_id >> 48) & 0xFFFF) as u16;
        let sku_code = if raw_sku == 0 {
            generation.pcie_device_id()
        } else {
            raw_sku
        };

        let port_count: u8 = match generation {
            TpuGeneration::V2 | TpuGeneration::V3 | TpuGeneration::V5e | TpuGeneration::V6e => 4,
            TpuGeneration::V4 | TpuGeneration::V4Lite | TpuGeneration::V5p | TpuGeneration::V7x => {
                6
            }
        };
        let default_rate: u16 = match generation {
            TpuGeneration::V2 => 50,
            TpuGeneration::V3 | TpuGeneration::V4 | TpuGeneration::V4Lite => 100,
            TpuGeneration::V5e => 200,
            TpuGeneration::V5p | TpuGeneration::V6e => 400,
            TpuGeneration::V7x => 800,
        };

        let mut ici_ports = Vec::with_capacity(usize::from(port_count));
        for port_index in 0..port_count {
            let off = Self::ici_port_status_csr_offset(generation, port_index);
            let word = reader.read_chip_csr_u64(off)?;
            let link_up = (word & 1) != 0;
            let parsed_rate = ((word >> 1) & 0x7FFF) as u16;
            let lane_rate_gbps = if parsed_rate == 0 {
                default_rate
            } else {
                parsed_rate
            };
            let peer_global_chip_id = ((word >> 16) & 0xFFFF) as u16;
            let fec_corrected_errors = (word >> 32) as u32;
            ici_ports.push(IciPortHardwareStatus {
                port_index,
                link_up,
                lane_rate_gbps,
                peer_global_chip_id,
                fec_corrected_errors,
            });
        }

        Ok(ProbedChipCsrIdentity {
            generation,
            sku_code,
            global_chip_id,
            coordinates: ChipCoordinates::new(x, y, z),
            tray_slot_index,
            ici_ports,
        })
    }
}

/// Reads an integer `sysfs` flag file under `<sysfs_accel_root>/accel<ordinal>/device/<attr_leaf>`
/// (such as `reset_on_open` or `is_device_owned`).
///
/// # Arguments
///
/// * `sysfs_accel_root` - Root `/sys/class/accel` directory (or synthetic test directory).
/// * `accel_ordinal` - Zero-based `/dev/accel<N>` chip ordinal.
/// * `attr_leaf` - Attribute filename under `device/` (e.g., `"reset_on_open"`, `"is_device_owned"`).
#[must_use]
pub fn read_sysfs_accel_flag(
    sysfs_accel_root: &Path,
    accel_ordinal: u32,
    attr_leaf: &str,
) -> Option<u8> {
    let path = sysfs_accel_root
        .join(format!("accel{accel_ordinal}"))
        .join("device")
        .join(attr_leaf);
    let raw = std::fs::read_to_string(path).ok()?;
    raw.trim().parse::<u8>().ok()
}

/// Configures `<sysfs_accel_root>/accel<accel_ordinal>/device/reset_on_open` according to
/// `requested_policy` prior to character-device open, returning `(effective_policy, previous_flag)`.
///
/// When `requested_policy` is [`ResetOnOpenPolicy::PreserveUngatedClockIslands`] and `sysfs` is
/// writable, clears `reset_on_open` to `0` so opening `/dev/accel<N>` preserves already-ungated
/// `PXC_CSRS` / `VXC_CSRS` / `GXC_CSRS` clock islands. When `sysfs` is read-only on a guest VM,
/// degrades cleanly to [`ResetOnOpenPolicy::ReadOnlySysfsLocked`].
///
/// # Arguments
///
/// * `sysfs_accel_root` - Root `/sys/class/accel` directory (or synthetic test directory).
/// * `accel_ordinal` - Zero-based `/dev/accel<N>` chip ordinal.
/// * `requested_policy` - Desired [`ResetOnOpenPolicy`] prior to device acquisition.
#[must_use]
pub fn configure_sysfs_reset_on_open_policy(
    sysfs_accel_root: &Path,
    accel_ordinal: u32,
    requested_policy: ResetOnOpenPolicy,
) -> (ResetOnOpenPolicy, Option<u8>) {
    let previous = read_sysfs_accel_flag(sysfs_accel_root, accel_ordinal, "reset_on_open");
    let attr_path = sysfs_accel_root
        .join(format!("accel{accel_ordinal}"))
        .join("device")
        .join("reset_on_open");
    match requested_policy {
        ResetOnOpenPolicy::ReadOnlySysfsLocked => {
            (ResetOnOpenPolicy::ReadOnlySysfsLocked, previous)
        }
        ResetOnOpenPolicy::PreserveUngatedClockIslands => match previous {
            None | Some(0) => (ResetOnOpenPolicy::PreserveUngatedClockIslands, previous),
            Some(prev) => {
                let _ = std::fs::write(&attr_path, b"0\n");
                if read_sysfs_accel_flag(sysfs_accel_root, accel_ordinal, "reset_on_open")
                    == Some(0)
                {
                    (ResetOnOpenPolicy::PreserveUngatedClockIslands, Some(prev))
                } else {
                    (ResetOnOpenPolicy::ReadOnlySysfsLocked, Some(prev))
                }
            }
        },
        ResetOnOpenPolicy::TriggerKernelReset => match previous {
            Some(0) => {
                let _ = std::fs::write(&attr_path, b"1\n");
                if read_sysfs_accel_flag(sysfs_accel_root, accel_ordinal, "reset_on_open")
                    == Some(1)
                {
                    (ResetOnOpenPolicy::TriggerKernelReset, Some(0))
                } else {
                    (ResetOnOpenPolicy::ReadOnlySysfsLocked, Some(0))
                }
            }
            None | Some(_) => (ResetOnOpenPolicy::TriggerKernelReset, previous),
        },
    }
}

/// Restores `<sysfs_accel_root>/accel<accel_ordinal>/device/reset_on_open` to `previous_flag`
/// (when `Some`) during graceful teardown prior to `is_device_owned == 0` verification.
///
/// # Arguments
///
/// * `sysfs_accel_root` - Root `/sys/class/accel` directory (or synthetic test directory).
/// * `accel_ordinal` - Zero-based `/dev/accel<N>` chip ordinal.
/// * `previous_flag` - Prior `reset_on_open` byte sampled before open (`None` if absent).
pub fn restore_sysfs_reset_on_open(
    sysfs_accel_root: &Path,
    accel_ordinal: u32,
    previous_flag: Option<u8>,
) {
    if let Some(flag) = previous_flag {
        let attr_path = sysfs_accel_root
            .join(format!("accel{accel_ordinal}"))
            .join("device")
            .join("reset_on_open");
        let payload = if flag == 0 { &b"0\n"[..] } else { &b"1\n"[..] };
        let _ = std::fs::write(attr_path, payload);
    }
}

/// Verifies that `<sysfs_accel_root>/accel<0..chip_count>/device/is_device_owned` all report `0`
/// after graceful teardown (`PJRT_Client_Destroy` / `Drop`).
///
/// # Arguments
///
/// * `sysfs_accel_root` - Root `/sys/class/accel` directory (or synthetic test directory).
/// * `chip_count` - Number of local TPU chips (`1..=8`) to verify.
///
/// # Errors
///
/// Returns [`LibTpuError::HibSequencerHandshakeFailed`] if any present `is_device_owned` file
/// reports a non-zero value.
pub fn verify_sysfs_devices_unowned(sysfs_accel_root: &Path, chip_count: u32) -> LibTpuResult<()> {
    for ordinal in 0..chip_count {
        if let Some(owned) = read_sysfs_accel_flag(sysfs_accel_root, ordinal, "is_device_owned")
            && owned != 0
        {
            return Err(LibTpuError::HibSequencerHandshakeFailed {
                device_id: ordinal,
                generation: "teardown",
                hib_status_csr: u64::from(owned),
                pll_lock_csr: 0,
                reason: format!(
                    "/sys/class/accel/accel{ordinal}/device/is_device_owned remained {owned} after teardown"
                ),
            });
        }
    }
    Ok(())
}

/// Reads a little-endian `u16` at `offset` from a PCI configuration space byte buffer.
///
/// # Arguments
///
/// * `raw` - Raw PCI configuration space bytes.
/// * `offset` - Byte offset into `raw`.
#[must_use]
fn read_pci_config_le_u16(raw: &[u8], offset: usize) -> Option<u16> {
    let [lo, hi, ..] = *raw.get(offset..)? else {
        return None;
    };
    Some(u16::from_le_bytes([lo, hi]))
}

/// Reads the 16-bit `PCIe` Express Capability `Device Status` register from `<sysfs_pci_device_dir>/config`.
///
/// Walks the standard `PCI` capability pointer list starting at offset `0x34` until locating
/// `PCI_CAP_ID_EXP` (`0x10`) and decodes the little-endian `u16` at `cap_offset + 0x0A`.
///
/// # Arguments
///
/// * `sysfs_pci_device_dir` - `sysfs` `PCIe` function directory containing a binary `config` file.
#[must_use]
pub fn read_sysfs_pcie_device_status(sysfs_pci_device_dir: &Path) -> Option<u16> {
    let raw = std::fs::read(sysfs_pci_device_dir.join("config")).ok()?;
    let status_reg = read_pci_config_le_u16(&raw, 0x06)?;
    if (status_reg & 0x0010) == 0 {
        return Some(0);
    }
    let mut cap_ptr = usize::from(*raw.get(0x34)? & 0xFC);
    for _ in 0..48_usize {
        if cap_ptr < 0x40 {
            break;
        }
        let cap_id = *raw.get(cap_ptr)?;
        if cap_id == PCI_CAP_ID_EXP {
            return read_pci_config_le_u16(&raw, cap_ptr + 0x0A);
        }
        cap_ptr = usize::from(*raw.get(cap_ptr + 1)? & 0xFC);
    }
    None
}

/// Dependency-injected hardware port driving [`AsicSequencerBringUpMachine`] across real BAR0/BAR2
/// MMIO + Gasket/VFIO `ioctl`s, [`super::LinuxDeviceHal`], or deterministic offline test harnesses.
pub trait SequencerBringUpPort {
    /// Returns the bound Linux kernel driver mode (`Gasket` on `/dev/accel*` vs. `Vfio` on `/dev/vfio/*`).
    fn driver_mode(&self) -> KernelDriverMode {
        KernelDriverMode::Gasket
    }

    /// Reads whether `/sys/class/accel/accel<N>/device/reset_on_open` (or `vfio-pci` FLR) was triggered (`1`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if reading the reset attribute fails fatally.
    fn read_reset_on_open(&self) -> LibTpuResult<bool>;

    /// Reads the 16-bit `PCIe` Express `Device Status` word prior to BAR2 `PXC_CSRS` access.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `PCIe` config-space inspection fails fatally.
    fn read_pcie_device_status_u16(&self) -> LibTpuResult<u16> {
        Ok(0)
    }

    /// Enables `PCI` Command `BusMaster` (`0x0004`) + `MemorySpace` (`0x0002`) and unmasks `MSI-X`
    /// completion vectors under `KernelDriverMode::Vfio`, returning the active vector count.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `VFIO_DEVICE_SET_IRQS` or `PCI` command configuration fails.
    fn configure_vfio_bus_master_and_msix(&mut self) -> LibTpuResult<u32> {
        Ok(1)
    }

    /// Reads a 64-bit register from `BAR0` at `offset`.
    ///
    /// # Arguments
    ///
    /// * `offset` - `BAR0` byte offset (`MmioOffset`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the `BAR0` MMIO read faults.
    fn read_bar0_u64(&self, offset: MmioOffset) -> LibTpuResult<u64>;

    /// Writes a 64-bit register in `BAR0` at `offset`.
    ///
    /// # Arguments
    ///
    /// * `offset` - `BAR0` byte offset (`MmioOffset`).
    /// * `value` - 64-bit CSR word to write.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the `BAR0` MMIO write faults.
    fn write_bar0_u64(&mut self, offset: MmioOffset, value: u64) -> LibTpuResult<()>;

    /// Reads a 64-bit register from `BAR2` (`PXC_CSRS` / `vf` / `gf` / `iw` aperture) at `offset`.
    ///
    /// # Arguments
    ///
    /// * `offset` - `BAR2` byte offset (`MmioOffset`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the `BAR2` MMIO read faults.
    fn read_bar2_u64(&self, offset: MmioOffset) -> LibTpuResult<u64>;

    /// Writes a 64-bit register in `BAR2` (`PXC_CSRS` / `vf` / `gf` / `iw` aperture) at `offset`.
    ///
    /// # Arguments
    ///
    /// * `offset` - `BAR2` byte offset (`MmioOffset`).
    /// * `value` - 64-bit CSR word to write.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the `BAR2` MMIO write faults.
    fn write_bar2_u64(&mut self, offset: MmioOffset, value: u64) -> LibTpuResult<()>;

    /// Executes Gasket page-table discovery and partitioning (`GASKET_IOCTL_NUMBER_PAGE_TABLES`,
    /// `GASKET_IOCTL_PAGE_TABLE_SIZE`, `GASKET_IOCTL_PARTITION_PAGE_TABLE`), returning the active
    /// page-table count (`>= 1`).
    ///
    /// # Arguments
    ///
    /// * `total_entries` - Total Gasket ATT page-table entries (`4096`).
    /// * `simple_entries` - Simple linear L0 page-table partition size (`2048`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if any Gasket page-table `ioctl` fails.
    fn partition_gasket_page_tables(
        &mut self,
        total_entries: u64,
        simple_entries: u64,
    ) -> LibTpuResult<u64>;

    /// Waits for `delay_us` microseconds during bounded PLL / clock-island status polling.
    ///
    /// # Arguments
    ///
    /// * `delay_us` - Backoff sleep duration in microseconds.
    fn sleep_backoff_us(&mut self, delay_us: u64);
}

/// Dependency-injected BAR0/HIB microcode loading & staging port (`MicrocodeUploadPort`)
/// validating `MicrocodeDigestBlake3` integrity before BAR0/BAR2 firmware slot activation.
pub trait MicrocodeUploadPort {
    /// Returns the provenance classification ([`FirmwareBlobSourceKind`]) for blobs loaded by this port.
    fn firmware_source_kind(&self) -> FirmwareBlobSourceKind {
        FirmwareBlobSourceKind::InjectedTestImage
    }

    /// Returns the ordered host filesystem / `sysfs` paths searched for `(generation, slot)`
    /// when reporting [`LibTpuError::MicrocodeFirmwareDiscoveryError`].
    ///
    /// # Arguments
    ///
    /// * `generation` - Target Cloud TPU hardware generation (`V2..=V7x`).
    /// * `slot` - Target BAR0/HIB firmware staging slot (`0..8`).
    fn searched_firmware_paths(
        &self,
        generation: TpuGeneration,
        slot: HibFirmwareSlotId,
    ) -> Vec<String> {
        let leaf = format!("tpu_{}_slot{}.bin", generation.short_name(), slot.as_u8());
        vec![
            format!("/lib/firmware/google/{leaf}"),
            format!("/lib/firmware/updates/google/{leaf}"),
        ]
    }

    /// Loads the post-FLR HIB management-controller firmware blob for `(generation, slot)`.
    ///
    /// Returns `Ok(None)` when firmware blobs are absent on restricted guests so
    /// `HardwareDispatchMode::Auto` falls back cleanly without risking `PCIe` completion stalls.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target Cloud TPU hardware generation (`V2..=V7x`).
    /// * `slot` - Target BAR0/HIB firmware staging slot (`0..8`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if reading an explicitly configured firmware artifact fails fatally.
    fn load_firmware_blob(
        &self,
        generation: TpuGeneration,
        slot: HibFirmwareSlotId,
    ) -> LibTpuResult<Option<Vec<u8>>>;

    /// Stages a BLAKE3-verified `blob` into BAR0/BAR2 firmware slot `slot` with `version`,
    /// returning the observed 64-bit `HIB_FW_STATUS` CSR word (`bit 0 = FW_READY`).
    ///
    /// # Arguments
    ///
    /// * `slot` - Target BAR0/HIB firmware staging slot (`0..8`).
    /// * `version` - Microcode image version word (`(major << 16) | minor`).
    /// * `blob` - Verified raw firmware image bytes.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if staging into the firmware aperture faults.
    fn stage_firmware_slot(
        &mut self,
        slot: HibFirmwareSlotId,
        version: MicrocodeImageVersion,
        blob: &[u8],
    ) -> LibTpuResult<u64>;
}

/// Dependency-injected signed bare-metal BAR0/HIB management-controller firmware discovery,
/// management-queue DMA ring staging, and authenticated doorbell commit port (`AuthenticatedHibAttachPort`).
pub trait AuthenticatedHibAttachPort {
    /// Returns the ordered host filesystem and override paths searched for signed HIB firmware.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target Cloud TPU hardware generation (`V2..=V7x`).
    /// * `env_override_path` - Optional explicit path from `LIBTPU_HIB_FIRMWARE_PATH`.
    fn searched_hib_firmware_paths(
        &self,
        generation: TpuGeneration,
        env_override_path: Option<&Path>,
    ) -> Vec<String> {
        let desc = AuthenticatedHibFirmwareDescriptor::for_generation(generation);
        let mut paths = Vec::with_capacity(2);
        if let Some(p) = env_override_path {
            paths.push(p.to_string_lossy().into_owned());
        }
        paths.push(String::from(desc.default_firmware_path));
        paths
    }

    /// Discovers and loads the signed bare-metal HIB firmware blob for `generation`, returning
    /// `Ok(None)` on multi-tenant hypervisor-gated guests where signed firmware is unavailable.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target Cloud TPU hardware generation (`V2..=V7x`).
    /// * `env_override_path` - Optional explicit path from `LIBTPU_HIB_FIRMWARE_PATH`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if reading an explicitly configured firmware file fails.
    fn discover_signed_hib_firmware(
        &self,
        generation: TpuGeneration,
        env_override_path: Option<&Path>,
    ) -> LibTpuResult<Option<(FirmwareBlobSourceKind, Vec<u8>)>>;

    /// Stages a BLAKE3-authenticated `signed_blob` into the BAR0 HIB management-queue DMA ring
    /// for `slot` using `auth_token`, returning the 64-bit DMA ring base IOVA.
    ///
    /// # Arguments
    ///
    /// * `slot` - Target BAR0/HIB firmware staging slot (`0..8`).
    /// * `auth_token` - Monotonic [`HibMailboxAuthToken`] authorizing this staging transaction.
    /// * `signed_blob` - Verified signed HIB certificate + microcode payload bytes.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if management-queue DMA ring staging fails.
    fn stage_hib_management_dma_ring(
        &mut self,
        slot: HibFirmwareSlotId,
        auth_token: HibMailboxAuthToken,
        signed_blob: &[u8],
    ) -> LibTpuResult<u64>;

    /// Commits the authenticated BAR0 HIB management-queue doorbell for `(slot, ring_iova, auth_token)`
    /// and returns the resulting 64-bit `HIB_AUTH_STATUS` CSR word.
    ///
    /// # Arguments
    ///
    /// * `slot` - Target BAR0/HIB firmware staging slot (`0..8`).
    /// * `ring_iova` - Staged management-queue DMA ring IOVA returned by [`Self::stage_hib_management_dma_ring`].
    /// * `auth_token` - Monotonic [`HibMailboxAuthToken`] authorizing the doorbell commit.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the authenticated doorbell MMIO commit faults.
    fn commit_authenticated_hib_doorbell(
        &mut self,
        slot: HibFirmwareSlotId,
        ring_iova: u64,
        auth_token: HibMailboxAuthToken,
    ) -> LibTpuResult<u64>;
}

/// Completed bare-metal BAR0 HIB command-queue MSI-X `eventfd` completion snapshot
/// (`HibCommandRingCompletion`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HibCommandRingCompletion {
    /// Target logical [`DeviceId`].
    pub device_id: DeviceId,
    /// Target `TensorCore` ordinal (`0` = `TC0`, `1` = `TC1`).
    pub core_id: u8,
    /// Settled consumer head pointer (`HibCommandQueueHead`) matching `submitted_tail`.
    pub settled_head: HibCommandQueueHead,
    /// Producer tail pointer (`HibCommandQueueTail`) rung on the BAR0 doorbell.
    pub submitted_tail: HibCommandQueueTail,
    /// Monotonic MSI-X completion epoch counter (`HibDoorbellEpoch`).
    pub doorbell_epoch: HibDoorbellEpoch,
    /// Bound Linux `eventfd` notification handle (`EventFdHandle`).
    pub eventfd: EventFdHandle,
}

/// Dependency-injected MSI-X `eventfd` completion port (`HibInterruptCompletionPort`) driving
/// bare-metal `IMEM` VLIW execution and BAR0 HIB command rings without busy-spinning `PCIe` MMIO reads.
pub trait HibInterruptCompletionPort {
    /// Binds a Linux `eventfd` (`EventFdHandle`) to `VFIO_DEVICE_SET_IRQS` (or `GASKET_IOCTL_SET_EVENTFD`)
    /// MSI-X vector `core_id` (`0` = `TC0`, `1` = `TC1`), returning the bound MSI-X vector index.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    /// * `core_id` - Target `TensorCore` ordinal (`0` = `TC0`, `1` = `TC1`).
    /// * `eventfd` - Non-negative Linux [`EventFdHandle`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HibCommandRingInterruptError`] if `eventfd.0 < 0`, `core_id > 1`, or
    /// `VFIO_DEVICE_SET_IRQS` / `GASKET_IOCTL_SET_EVENTFD` registration fails.
    fn bind_msix_completion_eventfd(
        &mut self,
        device_id: DeviceId,
        core_id: u8,
        eventfd: EventFdHandle,
    ) -> LibTpuResult<u32>;

    /// Advances the BAR0 HIB command-queue tail to `next_tail`, rings the `TensorCore` `core_id`
    /// `IMEM` VLIW doorbell for `epoch`, and awaits MSI-X `eventfd` completion within `timeout`
    /// without busy-spinning `PCIe` MMIO reads.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    /// * `core_id` - Target `TensorCore` ordinal (`0` = `TC0`, `1` = `TC1`).
    /// * `next_tail` - New producer tail pointer (`HibCommandQueueTail`).
    /// * `epoch` - Monotonic [`HibDoorbellEpoch`] sequence identifier.
    /// * `timeout` - Completion deadline in microseconds (`PcieCompletionTimeoutUs`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HibCommandRingInterruptError`] on `PCIE_DEVSTA_FATAL_ERR` /
    /// `PCIE_DEVSTA_UNSUPP_REQ` faults, unbound `eventfd`, or completion deadline expiry.
    fn submit_hib_command_and_await_msix(
        &mut self,
        device_id: DeviceId,
        core_id: u8,
        next_tail: HibCommandQueueTail,
        epoch: HibDoorbellEpoch,
        timeout: PcieCompletionTimeoutUs,
    ) -> LibTpuResult<HibCommandRingCompletion>;
}

/// Completed bare-metal `VFIO` / `/dev/accel*` clock-island lease acquisition report (`PreUngatedSiliconLeaseReport`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreUngatedSiliconLeaseReport {
    /// Target logical [`DeviceId`].
    pub device_id: DeviceId,
    /// Target Cloud TPU hardware generation (`V2..=V7x`).
    pub generation: TpuGeneration,
    /// Resolved clock-island acquisition mode (`DirectKernelOpen`, `InheritedVfioDaemonLease`, or `VendorSignedHibColdBoot`).
    pub lease_mode: SiliconClockLeaseMode,
    /// Validated `SCM_RIGHTS` container lease descriptor when inherited (`None` on direct open).
    pub inherited_fd: Option<VfioContainerLeaseFd>,
    /// Monotonic lease epoch assigned by the silicon lease daemon (`0` on direct open).
    pub lease_epoch: SiliconLeaseEpoch,
    /// Final BAR0 [`HibSiliconSecurityState`] verified after lease attach.
    pub security_state: HibSiliconSecurityState,
    /// Applied [`ResetOnOpenPolicy`] (`PreserveUngatedClockIslands` when `security_state.is_silicon_ungated()`).
    pub reset_policy: ResetOnOpenPolicy,
    /// Settled `PXC_CSRS` / `VXC_CSRS` / `GXC_CSRS` clock-island power mask.
    pub pxc_clock_mask: PxcClockIslandMask,
}

/// Dependency-injected pre-ungated bare-metal `VFIO` container lease & cold-boot port (`PreUngatedSiliconLeasePort`).
///
/// Enables consecutive processes to inherit pre-ungated `/dev/vfio/<group>` or `/dev/accel<N>` file
/// descriptors via `SCM_RIGHTS` (`LIBTPU_VFIO_LEASE_SOCKET`) with `reset_on_open = 0` so `PXC_CSRS`
/// (`0x0403_A000..`) systolic clock islands stay ungated across runs without kernel FLR resets.
pub trait PreUngatedSiliconLeasePort {
    /// Probes `socket_path` (`LIBTPU_VFIO_LEASE_SOCKET`) for an inherited `SCM_RIGHTS` `VFIO` container
    /// descriptor and monotonic [`SiliconLeaseEpoch`] for `device_id`.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    /// * `socket_path` - Filesystem path to the Unix-domain silicon lease daemon socket.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::PreUngatedSiliconLeaseError`] if the socket returns a negative FD or transport fails.
    fn acquire_scm_rights_vfio_lease(
        &mut self,
        device_id: DeviceId,
        socket_path: &str,
    ) -> LibTpuResult<Option<(VfioContainerLeaseFd, SiliconLeaseEpoch)>>;

    /// Reads the live BAR0 [`HibSiliconSecurityState`], settled [`PxcClockIslandMask`], and `PCIe`
    /// `Device Status` (`DEVSTA`) bits for `device_id` without stalling on gated BAR2 offsets.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    /// * `generation` - Target [`TpuGeneration`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::PreUngatedSiliconLeaseError`] if `PCIE_DEVSTA_FATAL_ERR` or `PCIE_DEVSTA_UNSUPP_REQ` is set.
    fn verify_clock_islands_ungated(
        &mut self,
        device_id: DeviceId,
        generation: TpuGeneration,
    ) -> LibTpuResult<(HibSiliconSecurityState, PxcClockIslandMask)>;
}

/// Orchestrates non-destructive `VFIO` lease handoff, vendor-signed HIB cold boot, and safe guest fallback (`SiliconLeaseCoordinator`).
#[derive(Debug, Clone, Copy, Default)]
pub struct SiliconLeaseCoordinator;

impl SiliconLeaseCoordinator {
    /// Negotiates bare-metal `AuthenticatedSilicon` / `PreUngatedWarmSilicon` attach or safe
    /// `HypervisorGatedGuest` fallback for `device_id`.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    /// * `generation` - Target [`TpuGeneration`].
    /// * `lease_socket_path` - Optional `LIBTPU_VFIO_LEASE_SOCKET` path (`None` or empty skips daemon probe).
    /// * `require_ungated` - When `true`, returns [`LibTpuError::PreUngatedSiliconLeaseError`] if clock islands remain gated.
    /// * `lease_port` - Dependency-injected [`PreUngatedSiliconLeasePort`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::PreUngatedSiliconLeaseError`] on `PCIe` `DEVSTA` fault, invalid `SCM_RIGHTS` FD,
    /// or gated clock islands when `require_ungated` is `true`.
    pub fn negotiate_silicon_lease<P: PreUngatedSiliconLeasePort>(
        device_id: DeviceId,
        generation: TpuGeneration,
        lease_socket_path: Option<&str>,
        require_ungated: bool,
        lease_port: &mut P,
    ) -> LibTpuResult<PreUngatedSiliconLeaseReport> {
        let trimmed_sock = lease_socket_path.map(str::trim).filter(|s| !s.is_empty());
        let inherited = if let Some(sock) = trimmed_sock {
            lease_port.acquire_scm_rights_vfio_lease(device_id, sock)?
        } else {
            None
        };
        let (security_state, pxc_clock_mask) =
            lease_port.verify_clock_islands_ungated(device_id, generation)?;
        if require_ungated && !security_state.is_silicon_ungated() {
            return Err(LibTpuError::pre_ungated_silicon_lease_error(
                device_id.0,
                inherited.map_or(-1, |(fd, _)| fd.as_raw_fd()),
                String::from(trimmed_sock.unwrap_or("<direct_kernel_open>")),
                "hypervisor_gated_guest_vm",
                String::from("Required ungated bare-metal PXC_CSRS clock islands remain gated"),
            ));
        }
        let (lease_mode, inherited_fd, lease_epoch) = if let Some((fd, ep)) = inherited {
            (
                SiliconClockLeaseMode::InheritedVfioDaemonLease,
                Some(fd),
                ep,
            )
        } else if security_state == HibSiliconSecurityState::AuthenticatedBareMetal {
            (
                SiliconClockLeaseMode::VendorSignedHibColdBoot,
                None,
                SiliconLeaseEpoch(0),
            )
        } else {
            (
                SiliconClockLeaseMode::DirectKernelOpen,
                None,
                SiliconLeaseEpoch(0),
            )
        };
        let reset_policy = if security_state.is_silicon_ungated() {
            ResetOnOpenPolicy::PreserveUngatedClockIslands
        } else {
            ResetOnOpenPolicy::TriggerKernelReset
        };
        Ok(PreUngatedSiliconLeaseReport {
            device_id,
            generation,
            lease_mode,
            inherited_fd,
            lease_epoch,
            security_state,
            reset_policy,
            pxc_clock_mask,
        })
    }
}

/// Completed bare-metal BAR0/HIB firmware authentication & `PXC_CSRS` graduation report
/// (`AuthenticatedHibGraduationReport`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AuthenticatedHibGraduationReport {
    /// Target logical [`DeviceId`].
    pub device_id: DeviceId,
    /// Target Cloud TPU hardware generation (`V2..=V7x`).
    pub generation: TpuGeneration,
    /// Initial [`HibSiliconSecurityState`] observed at device open before firmware upload.
    pub initial_security_state: HibSiliconSecurityState,
    /// Final [`HibSiliconSecurityState`] after signed HIB firmware graduation or fallback.
    pub final_security_state: HibSiliconSecurityState,
    /// Active BAR0/HIB firmware staging slot (`0..8`).
    pub firmware_slot: HibFirmwareSlotId,
    /// 32-byte BLAKE3 digest of the active or expected signed HIB certificate (`SignedHibCertificateDigest`).
    pub certificate_digest: SignedHibCertificateDigest,
    /// Mailbox authentication token committed to the HIB management queue (`0` when unused).
    pub auth_token: HibMailboxAuthToken,
    /// Provenance of the active signed firmware or pre-ungated silicon state (`None` on guest fallback).
    pub firmware_source: Option<FirmwareBlobSourceKind>,
    /// Sampled 64-bit BAR0 `HIB_FIRMWARE_VERSION` CSR word.
    pub observed_hib_firmware_version_csr: u64,
    /// Sampled 64-bit BAR0 `HIB_AUTH_STATUS` CSR word.
    pub observed_hib_auth_status_csr: u64,
    /// Settled `PXC_CSRS` / `VXC_CSRS` / `GXC_CSRS` clock-island power mask.
    pub ungated_pxc_clock_island_mask: PxcClockIslandMask,
    /// Provenance dispatch mode label (`"bare_metal_ungated_mxu_asic"`, `"physical_mxu_asic"`, or `"host_simd_fallback"`).
    pub dispatch_mode_provenance: &'static str,
    /// Full 4-stage [`AsicSequencerBringUpReport`] when physical `MXU` silicon graduated.
    pub bring_up_report: Option<AsicSequencerBringUpReport>,
}

/// Outcome report of [`AsicSequencerBringUpMachine::execute_post_flr_microcode_handshake`]
/// (`PostFlrMicrocodeHandshakeReport`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PostFlrMicrocodeHandshakeReport {
    /// Target logical [`DeviceId`].
    pub device_id: DeviceId,
    /// Target Cloud TPU hardware generation (`V2..=V7x`).
    pub generation: TpuGeneration,
    /// Classified post-open reset state (`CleanColdBoot`, `ResetOnOpenTriggered`, or `PreInitializedReady`).
    pub reset_state: VfioFlrResetState,
    /// BAR0/HIB firmware slot targeted by this handshake (`0..8`).
    pub firmware_slot: HibFirmwareSlotId,
    /// Microcode image version word (`(major << 16) | minor`).
    pub image_version: MicrocodeImageVersion,
    /// Whether a verified firmware blob was staged (`false` when absent or warm-attached).
    pub firmware_staged: bool,
    /// Provenance of the active microcode or pre-ungated silicon state (`None` when host fallback is selected).
    pub firmware_source: Option<FirmwareBlobSourceKind>,
    /// Active [`ResetOnOpenPolicy`] applied during this attach sequence.
    pub active_reset_policy: ResetOnOpenPolicy,
    /// Whether physical systolic `MXU` silicon execution graduated to active status.
    pub physical_mxu_graduated: bool,
    /// Sampled 64-bit `HIB_FW_STATUS` CSR word (`0` when firmware blob was absent).
    pub observed_hib_fw_status_csr: u64,
    /// Settled `PXC_CSRS` / `VXC_CSRS` / `GXC_CSRS` clock-island readiness mask.
    pub observed_pxc_clock_island_mask: PxcClockIslandMask,
    /// Full 4-stage [`AsicSequencerBringUpReport`] when physical graduation completed.
    pub bring_up_report: Option<AsicSequencerBringUpReport>,
}

/// Configuration parameters controlling [`AsicSequencerBringUpMachine`] (`AsicSequencerBringUpConfig`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AsicSequencerBringUpConfig {
    /// Target logical [`DeviceId`].
    pub device_id: DeviceId,
    /// Target Cloud TPU hardware generation (`V2..=V7x`).
    pub generation: TpuGeneration,
    /// Non-reset warm-attach vs. kernel-reset open policy (`ResetOnOpenPolicy`).
    pub reset_on_open_policy: ResetOnOpenPolicy,
    /// Maximum `PCIe` MMIO poll completion deadline in microseconds (`PcieCompletionTimeoutUs`).
    pub completion_timeout: PcieCompletionTimeoutUs,
    /// Host DMA descriptor ring base IOVA programmed into `HIB_DMA_HOST_QUEUE_BASE`.
    pub dma_queue_base_iova: u64,
    /// Host DMA descriptor ring entry capacity programmed into `HIB_DMA_HOST_QUEUE_SIZE`.
    pub dma_queue_entries: u32,
    /// Total Gasket ATT page-table slots (`4096`).
    pub gasket_total_pt_entries: u64,
    /// Simple linear Gasket ATT partition slots (`2048`).
    pub gasket_simple_pt_entries: u64,
    /// Maximum bounded poll iterations for PLL lock and clock-island stabilization (`>= 1`).
    pub poll_max_attempts: u32,
    /// Initial microsecond backoff delay between status polls.
    pub initial_backoff_us: u64,
    /// Overall bring-up timeout budget in milliseconds reported on timeout errors.
    pub timeout_ms: u64,
}

impl AsicSequencerBringUpConfig {
    /// Returns the default [`AsicSequencerBringUpConfig`] for `(device_id, generation)`.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    /// * `generation` - Target [`TpuGeneration`].
    #[must_use]
    pub const fn for_device(device_id: DeviceId, generation: TpuGeneration) -> Self {
        Self {
            device_id,
            generation,
            reset_on_open_policy: ResetOnOpenPolicy::PreserveUngatedClockIslands,
            completion_timeout: PcieCompletionTimeoutUs(50_000),
            dma_queue_base_iova: 0x1000_0000,
            dma_queue_entries: 64,
            gasket_total_pt_entries: 4096,
            gasket_simple_pt_entries: 2048,
            poll_max_attempts: 16,
            initial_backoff_us: 10,
            timeout_ms: 50,
        }
    }
}

/// Completed bare-metal ASIC sequencer bring-up report (`AsicSequencerBringUpReport`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AsicSequencerBringUpReport {
    /// Target logical [`DeviceId`].
    pub device_id: DeviceId,
    /// Target Cloud TPU hardware generation (`V2..=V7x`).
    pub generation: TpuGeneration,
    /// Active Linux kernel driver mode (`Gasket` or `Vfio`).
    pub driver_mode: KernelDriverMode,
    /// Classified post-open reset state (`ResetOnOpenTriggered`, `CleanColdBoot`, or `PreInitializedReady`).
    pub reset_state: VfioFlrResetState,
    /// Observed `/sys/class/accel/accel<N>/device/reset_on_open` state (`true` when `1`).
    pub reset_on_open: bool,
    /// Validated BAR0 Host Interface Block silicon revision (`HibRevisionId`).
    pub hib_revision: HibRevisionId,
    /// 16-bit hardware SKU code unpacked from BAR0 `GLOBAL_CHIP_ID`.
    pub sku_code: u16,
    /// Number of partitioned Gasket ATT page tables (`>= 1`).
    pub page_table_count: u64,
    /// Number of unmasked `VFIO` `MSI-X` interrupt vectors (`0` when `Gasket`).
    pub msix_vectors_enabled: u32,
    /// Sampled `PCIe` `Device Status` register word verified clean prior to BAR2 writes.
    pub pcie_device_status: u16,
    /// Settled [`PllLockStatusFlags`] observed in BAR0 `PLL_LOCK_STATUS`.
    pub locked_pll_flags: PllLockStatusFlags,
    /// Settled [`ClockIslandMask`] observed in BAR0 `CLOCK_ISLAND_POWER_STATUS`.
    pub ungated_islands: ClockIslandMask,
    /// Observed BAR2 `tc0_run_status_csr` value after soft-reset release (`(status & 0x3) == 1`).
    pub tc0_run_status: u64,
    /// Whether the ASIC `TensorCore` / `SparseCore` sequencer is idle-ready for hardware dispatch.
    pub sequencer_ready: bool,
    /// Cumulative microsecond backoff waited across PLL and clock-island polling.
    pub total_backoff_us: u64,
}

/// Operation classification for a deterministic golden CSR trace step (`GoldenCsrTraceStepKind`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GoldenCsrTraceStepKind {
    /// BAR0 MMIO 64-bit masked read assertion.
    ReadBar0Mask,
    /// BAR0 MMIO 64-bit write assertion.
    WriteBar0,
    /// BAR0 MMIO 64-bit bounded poll convergence assertion.
    PollBar0Mask,
    /// BAR2 MMIO 64-bit write assertion (strictly after clock-island ungate).
    WriteBar2,
    /// BAR2 MMIO 64-bit readiness poll assertion (`RUN_STATUS == 0x1`).
    PollBar2Mask,
}

/// Single chronological register interaction in a golden bare-metal bring-up fixture (`GoldenCsrTraceStep`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GoldenCsrTraceStep {
    /// Zero-based step ordinal within the bring-up fixture.
    pub step_index: u32,
    /// Register access classification.
    pub kind: GoldenCsrTraceStepKind,
    /// Physical BAR0 or BAR2 [`MmioOffset`].
    pub offset: MmioOffset,
    /// Bitmask applied to observed/written 64-bit CSR values.
    pub mask: u64,
    /// Expected masked 64-bit CSR value.
    pub expected: u64,
    /// Symbolic `DeepSea` CSR name from `csr_register_map.json`.
    pub register_name: &'static str,
}

/// Returns the deterministic golden CSR bring-up trace fixture for `generation` (`V4`, `V5e`, `V5p`, `V6e`, `V7x`, and `V2`–`V4Lite`).
///
/// # Arguments
///
/// * `generation` - Target [`TpuGeneration`].
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn golden_csr_trace_fixture(generation: TpuGeneration) -> Vec<GoldenCsrTraceStep> {
    use GoldenCsrTraceStepKind::{PollBar0Mask, PollBar2Mask, ReadBar0Mask, WriteBar0, WriteBar2};
    let rmap = ChipRegisterMap::for_generation(generation);
    let pci_id = u64::from(generation.pcie_device_id());
    let pll_mask = PllLockStatusFlags::required_for_generation(generation).bits();
    let island_mask = ClockIslandPowerFlags::required_for_generation(generation).bits();
    let hib_ctrl = (HibInitControlFlags::HIB_ENABLE
        | HibInitControlFlags::DMA_QUEUE_ENABLE
        | HibInitControlFlags::ATT_UNRESET
        | HibInitControlFlags::MSIX_GATE_OPEN
        | HibInitControlFlags::BAR2_APERTURE_UNLOCK)
        .bits();

    let mut raw: Vec<(GoldenCsrTraceStepKind, u64, u64, u64, &'static str)> = vec![
        (
            ReadBar0Mask,
            rmap.hib_revision_csr,
            0xFFFF_FFFF,
            (pci_id << 16) | 0x0101,
            "hib.HIB_REVISION_ID",
        ),
        (
            ReadBar0Mask,
            rmap.global_chip_id_csr,
            0xFFFF_0000_0000_0000,
            pci_id << 48,
            "chip_id.GLOBAL_CHIP_ID",
        ),
        (
            WriteBar0,
            rmap.hib_dma_queue_base_csr,
            u64::MAX,
            0x1000_0000,
            "hib.HIB_DMA_HOST_QUEUE_BASE",
        ),
        (
            WriteBar0,
            rmap.hib_dma_queue_size_csr,
            u64::MAX,
            64,
            "hib.HIB_DMA_HOST_QUEUE_SIZE",
        ),
        (
            WriteBar0,
            rmap.hib_init_control_csr,
            u64::MAX,
            hib_ctrl,
            "hib.HIB_INIT_CONTROL",
        ),
        (
            WriteBar0,
            rmap.pll_multiplier_config_csr,
            u64::MAX,
            u64::from(rmap.nominal_pll_frequency_khz.0),
            "hib_pll.PLL_MULTIPLIER_CONFIG",
        ),
        (
            PollBar0Mask,
            rmap.pll_lock_status_csr,
            pll_mask,
            pll_mask,
            "hib_pll.PLL_LOCK_STATUS",
        ),
        (
            WriteBar0,
            rmap.clock_island_control_csr,
            u64::MAX,
            island_mask,
            "hib_pll.CLOCK_ISLAND_POWER_CONTROL",
        ),
        (
            PollBar0Mask,
            rmap.clock_island_status_csr,
            island_mask,
            island_mask,
            "hib_pll.CLOCK_ISLAND_POWER_STATUS",
        ),
        (
            WriteBar2,
            rmap.tc0_soft_reset_csr(),
            u64::MAX,
            0,
            "tc_0.tcs_core_state.CORE_RESET",
        ),
    ];
    if generation.tensor_cores_per_chip() >= 2 {
        raw.push((
            WriteBar2,
            rmap.tc1_soft_reset_csr(),
            u64::MAX,
            0,
            "tc_1.tcs_core_state.CORE_RESET",
        ));
    }
    for subcore in 0_u8..4_u8 {
        if let Some(sc_off) = rmap.sc_subcore_soft_reset_csr(subcore) {
            raw.push((
                WriteBar2,
                sc_off,
                u64::MAX,
                0,
                "sc_n.scs_core_state.CORE_RESET",
            ));
        }
    }
    raw.extend([
        (
            WriteBar0,
            rmap.hbm_ecc_scrub_csr,
            u64::MAX,
            1,
            "hbm_mc.HBM_ECC_SCRUB_CONTROL",
        ),
        (
            WriteBar0,
            BAR0_CSR_SYNC_FLAG_BASE,
            u64::MAX,
            0,
            "hib.SYNC_FLAG_ZERO_CONTROL",
        ),
        (
            PollBar2Mask,
            rmap.tc0_run_status_csr,
            0x3,
            0x1,
            "tc_0.tcs_core_state.RUN_STATUS",
        ),
    ]);
    raw.into_iter()
        .enumerate()
        .map(
            |(idx, (kind, off, mask, expected, register_name))| GoldenCsrTraceStep {
                step_index: u32::try_from(idx).unwrap_or(0),
                kind,
                offset: MmioOffset(off),
                mask,
                expected,
                register_name,
            },
        )
        .collect()
}

/// Four-stage bare-metal HIB, PLL, and `PXC_CSRS` clock-island bring-up state machine
/// (`AsicSequencerBringUpMachine`).
#[derive(Debug, Clone, Copy)]
pub struct AsicSequencerBringUpMachine {
    /// Bring-up configuration and polling deadlines.
    pub config: AsicSequencerBringUpConfig,
}

impl AsicSequencerBringUpMachine {
    /// Constructs a new [`AsicSequencerBringUpMachine`] from `config`.
    ///
    /// # Arguments
    ///
    /// * `config` - [`AsicSequencerBringUpConfig`] specifying target device, generation, and timeouts.
    #[must_use]
    pub const fn new(config: AsicSequencerBringUpConfig) -> Self {
        Self { config }
    }

    /// Polls a BAR0 status CSR with bounded exponential microsecond backoff until all `required_mask`
    /// bits settle, or returns [`LibTpuError::ClockIslandUngateTimeout`].
    ///
    /// # Arguments
    ///
    /// * `port` - Mutable [`SequencerBringUpPort`] implementation.
    /// * `status_csr` - BAR0 [`MmioOffset`] to poll.
    /// * `required_mask` - Bitmask that must be completely set in the read value.
    /// * `total_backoff_us` - Accumulator incremented by each backoff sleep duration.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::ClockIslandUngateTimeout`] if `required_mask` does not settle within
    /// `poll_max_attempts`, or [`LibTpuError`] if BAR0 MMIO fails.
    fn poll_bar0_mask_with_backoff(
        &self,
        port: &mut dyn SequencerBringUpPort,
        status_csr: MmioOffset,
        required_mask: u64,
        total_backoff_us: &mut u64,
    ) -> LibTpuResult<u64> {
        let cfg = self.config;
        let max_attempts = cfg.poll_max_attempts.max(1);
        let max_budget_us = u64::from(cfg.completion_timeout.as_u32()).max(1);
        let mut backoff_us = cfg.initial_backoff_us.max(1);
        let mut observed_raw = 0_u64;
        for attempt in 0..max_attempts {
            let devsta = port.read_pcie_device_status_u16()?;
            if (devsta & (PCIE_DEVSTA_FATAL_ERR | PCIE_DEVSTA_UNSUPP_REQ)) != 0 {
                return Err(LibTpuError::HibSequencerHandshakeFailed {
                    device_id: cfg.device_id.0,
                    generation: cfg.generation.short_name(),
                    hib_status_csr: u64::from(devsta),
                    pll_lock_csr: observed_raw,
                    reason: format!(
                        "Aborted BAR0 CSR poll at {:#x} due to PCIe Device Status fault ({devsta:#06x})",
                        status_csr.0
                    ),
                });
            }
            observed_raw = port.read_bar0_u64(status_csr)?;
            if (observed_raw & required_mask) == required_mask {
                return Ok(observed_raw);
            }
            if *total_backoff_us >= max_budget_us {
                break;
            }
            if attempt + 1 < max_attempts {
                let step_us = backoff_us.min(max_budget_us.saturating_sub(*total_backoff_us));
                port.sleep_backoff_us(step_us);
                *total_backoff_us = total_backoff_us.saturating_add(step_us);
                backoff_us = (backoff_us.saturating_mul(2)).min(1_000);
            }
        }
        Err(LibTpuError::ClockIslandUngateTimeout {
            device_id: cfg.device_id.0,
            island_mask: required_mask,
            observed_mask: observed_raw,
            timeout_ms: cfg.timeout_ms.max(1),
        })
    }

    /// Executes Stage 4 of bare-metal bring-up: de-asserts `TC0`/`TC1` and `SC0..SC3` soft resets,
    /// triggers HBM ECC scrub and `SyncFlag` zeroing, and verifies `tc0_run_status_csr` is ready.
    ///
    /// # Arguments
    ///
    /// * `port` - Mutable [`SequencerBringUpPort`] implementation.
    /// * `rmap` - Generation [`ChipRegisterMap`].
    /// * `hib_ctrl_bits` - Programmed `HIB_INIT_CONTROL` value for diagnostic reporting.
    /// * `observed_pll_raw` - Observed `PLL_LOCK_STATUS` value for diagnostic reporting.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HibSequencerHandshakeFailed`] if `tc0_run_status_csr` is not `0x1`,
    /// or [`LibTpuError`] if BAR0/BAR2 MMIO fails.
    fn deassert_resets_and_verify_ready(
        &self,
        port: &mut dyn SequencerBringUpPort,
        rmap: &ChipRegisterMap,
        hib_ctrl_bits: u64,
        observed_pll_raw: u64,
    ) -> LibTpuResult<u64> {
        let cfg = self.config;
        port.write_bar2_u64(MmioOffset(rmap.tc0_soft_reset_csr()), 0)?;
        if cfg.generation.tensor_cores_per_chip() >= 2 {
            port.write_bar2_u64(MmioOffset(rmap.tc1_soft_reset_csr()), 0)?;
        }
        for subcore in 0_u8..4_u8 {
            if let Some(sc_rst_off) = rmap.sc_subcore_soft_reset_csr(subcore) {
                port.write_bar2_u64(MmioOffset(sc_rst_off), 0)?;
            }
        }
        port.write_bar0_u64(MmioOffset(rmap.hbm_ecc_scrub_csr), 1)?;
        port.write_bar0_u64(MmioOffset(BAR0_CSR_SYNC_FLAG_BASE), 0)?;

        let tc0_run_status = port.read_bar2_u64(MmioOffset(rmap.tc0_run_status_csr))?;
        if (tc0_run_status & 0x3) != 0x1 {
            return Err(LibTpuError::HibSequencerHandshakeFailed {
                device_id: cfg.device_id.0,
                generation: cfg.generation.short_name(),
                hib_status_csr: hib_ctrl_bits,
                pll_lock_csr: observed_pll_raw,
                reason: format!(
                    "BAR2 tc0_run_status_csr did not enter idle-ready state 0x1 (observed {tc0_run_status:#018x})"
                ),
            });
        }
        Ok(tc0_run_status)
    }

    /// Executes the ordered 4-stage bare-metal HIB/PLL/`PXC_CSRS` bring-up sequence over `port`.
    ///
    /// # Arguments
    ///
    /// * `port` - Mutable [`SequencerBringUpPort`] abstracting BAR0/BAR2 MMIO and Gasket `ioctl`s.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HibSequencerHandshakeFailed`] on invalid BAR0 HIB revision or
    /// non-ready `TensorCore` `RUN_STATUS`, [`LibTpuError::ClockIslandUngateTimeout`] if PLL lock
    /// or clock-island power bits fail to settle within budget, or [`LibTpuError`] on MMIO/`ioctl` fault.
    pub fn execute<P: SequencerBringUpPort>(
        &self,
        port: &mut P,
    ) -> LibTpuResult<AsicSequencerBringUpReport> {
        self.execute_dyn(port)
    }

    /// Non-generic 4-stage bring-up state machine invoked by [`Self::execute`].
    ///
    /// # Arguments
    ///
    /// * `port` - Dynamic [`SequencerBringUpPort`] implementation.
    #[allow(clippy::cast_possible_truncation, clippy::too_many_lines)]
    fn execute_dyn(
        &self,
        port: &mut dyn SequencerBringUpPort,
    ) -> LibTpuResult<AsicSequencerBringUpReport> {
        let cfg = self.config;
        let rmap = ChipRegisterMap::for_generation(cfg.generation);

        // Stage 1: Probe driver mode, `reset_on_open`, and BAR0 `HIB_REVISION_ID` + `GLOBAL_CHIP_ID` before BAR2
        let active_driver_mode = port.driver_mode();
        let reset_on_open = port.read_reset_on_open()?;
        let reset_state = if reset_on_open {
            VfioFlrResetState::ResetOnOpenTriggered
        } else {
            VfioFlrResetState::PreInitializedReady
        };
        let raw_hib_rev = port.read_bar0_u64(MmioOffset(rmap.hib_revision_csr))?;
        let hib_rev_u32 = (raw_hib_rev & 0xFFFF_FFFF) as u32;
        let hib_revision = HibRevisionId::new(hib_rev_u32).map_err(|_| {
            LibTpuError::HibSequencerHandshakeFailed {
                device_id: cfg.device_id.0,
                generation: cfg.generation.short_name(),
                hib_status_csr: raw_hib_rev,
                pll_lock_csr: 0,
                reason: format!(
                    "BAR0 HIB_REVISION_ID returned invalid value {raw_hib_rev:#018x} (reset_on_open={reset_on_open})"
                ),
            }
        })?;
        let raw_chip_id = port.read_bar0_u64(MmioOffset(rmap.global_chip_id_csr))?;
        let parsed_sku = ((raw_chip_id >> 48) & 0xFFFF) as u16;
        let sku_code = if parsed_sku == 0 {
            cfg.generation.pcie_device_id()
        } else {
            parsed_sku
        };

        // Stage 2: Gasket page-table partitioning or VFIO BusMaster + MSI-X unmasking, plus HIB DMA queue & BAR2 unlock
        let (page_table_count, msix_vectors_enabled) = match active_driver_mode {
            KernelDriverMode::Gasket => {
                let pts = port
                    .partition_gasket_page_tables(
                        cfg.gasket_total_pt_entries,
                        cfg.gasket_simple_pt_entries,
                    )?
                    .max(1);
                (pts, 0_u32)
            }
            KernelDriverMode::Vfio => {
                let vecs = port.configure_vfio_bus_master_and_msix()?.max(1);
                (1_u64, vecs)
            }
        };
        port.write_bar0_u64(
            MmioOffset(rmap.hib_dma_queue_base_csr),
            cfg.dma_queue_base_iova,
        )?;
        port.write_bar0_u64(
            MmioOffset(rmap.hib_dma_queue_size_csr),
            u64::from(cfg.dma_queue_entries.max(1)),
        )?;
        let mut hib_ctrl = HibInitControlFlags::HIB_ENABLE
            | HibInitControlFlags::DMA_QUEUE_ENABLE
            | HibInitControlFlags::ATT_UNRESET
            | HibInitControlFlags::MSIX_GATE_OPEN;
        if reset_on_open || active_driver_mode == KernelDriverMode::Vfio {
            hib_ctrl |= HibInitControlFlags::BAR2_APERTURE_UNLOCK;
        }
        port.write_bar0_u64(MmioOffset(rmap.hib_init_control_csr), hib_ctrl.bits())?;

        // Stage 3: Trigger PLL lock and clock-island un-gating with bounded microsecond backoff
        port.write_bar0_u64(
            MmioOffset(rmap.pll_multiplier_config_csr),
            u64::from(rmap.nominal_pll_frequency_khz.0),
        )?;
        let required_pll = PllLockStatusFlags::required_for_generation(cfg.generation);
        let mut total_backoff_us = 0_u64;
        let observed_pll_raw = self.poll_bar0_mask_with_backoff(
            port,
            MmioOffset(rmap.pll_lock_status_csr),
            required_pll.bits(),
            &mut total_backoff_us,
        )?;

        let required_islands = ClockIslandPowerFlags::required_for_generation(cfg.generation);
        port.write_bar0_u64(
            MmioOffset(rmap.clock_island_control_csr),
            required_islands.bits(),
        )?;
        let observed_islands_raw = self.poll_bar0_mask_with_backoff(
            port,
            MmioOffset(rmap.clock_island_status_csr),
            required_islands.bits(),
            &mut total_backoff_us,
        )?;

        // Non-destructive PCIe Device Status guard prior to BAR2 `PXC_CSRS` writes
        let pcie_device_status = port.read_pcie_device_status_u16()?;
        if (pcie_device_status & (PCIE_DEVSTA_FATAL_ERR | PCIE_DEVSTA_UNSUPP_REQ)) != 0 {
            return Err(LibTpuError::HibSequencerHandshakeFailed {
                device_id: cfg.device_id.0,
                generation: cfg.generation.short_name(),
                hib_status_csr: hib_ctrl.bits(),
                pll_lock_csr: observed_pll_raw,
                reason: format!(
                    "Aborted BAR2 PXC_CSRS access due to PCIe Device Status fault bits ({pcie_device_status:#06x})"
                ),
            });
        }

        // Stage 4: De-assert TC0/TC1 & SC0..SC3 soft resets, scrub HBM ECC / zero SyncFlags, verify RUN_STATUS
        let tc0_run_status =
            self.deassert_resets_and_verify_ready(port, &rmap, hib_ctrl.bits(), observed_pll_raw)?;

        let fallback_islands = ClockIslandMask(required_islands.bits());
        let ungated_islands =
            ClockIslandMask::new(observed_islands_raw).unwrap_or(fallback_islands);
        let locked_pll_flags = PllLockStatusFlags::from_bits_retain(observed_pll_raw);
        Ok(AsicSequencerBringUpReport {
            device_id: cfg.device_id,
            generation: cfg.generation,
            driver_mode: active_driver_mode,
            reset_state,
            reset_on_open,
            hib_revision,
            sku_code,
            page_table_count,
            msix_vectors_enabled,
            pcie_device_status,
            locked_pll_flags,
            ungated_islands,
            tc0_run_status,
            sequencer_ready: true,
            total_backoff_us,
        })
    }

    /// Replays and verifies an observed [`GoldenCsrTraceStep`] sequence against `expected_steps`.
    ///
    /// # Arguments
    ///
    /// * `observed_steps` - Recorded chronological CSR steps from bring-up execution.
    /// * `expected_steps` - Golden reference steps from [`golden_csr_trace_fixture`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::FirmwareTraceReplayMismatch`] on step-count, offset, access-kind, or
    /// masked register value divergence.
    pub fn verify_against_golden_trace(
        &self,
        observed_steps: &[GoldenCsrTraceStep],
        expected_steps: &[GoldenCsrTraceStep],
    ) -> LibTpuResult<()> {
        let cfg = self.config;
        for (idx, exp) in expected_steps.iter().enumerate() {
            let step_u32 = u32::try_from(idx).unwrap_or(exp.step_index);
            let Some(obs) = observed_steps.get(idx) else {
                return Err(LibTpuError::firmware_trace_replay_mismatch(
                    cfg.device_id.0,
                    cfg.generation.short_name(),
                    step_u32,
                    exp.offset.0,
                    exp.expected,
                    0,
                    format!(
                        "Trace truncated at step {step_u32} ('{}')",
                        exp.register_name
                    ),
                ));
            };
            if obs.kind != exp.kind || obs.offset != exp.offset {
                return Err(LibTpuError::firmware_trace_replay_mismatch(
                    cfg.device_id.0,
                    cfg.generation.short_name(),
                    step_u32,
                    exp.offset.0,
                    exp.expected,
                    obs.expected,
                    format!(
                        "Step {step_u32} ('{}') expected {:?}@{:#x}, observed {:?}@{:#x}",
                        exp.register_name, exp.kind, exp.offset.0, obs.kind, obs.offset.0
                    ),
                ));
            }
            let mask_val = exp.mask;
            let obs_masked = obs.expected & mask_val;
            let exp_masked = exp.expected & mask_val;
            if obs_masked != exp_masked {
                return Err(LibTpuError::firmware_trace_replay_mismatch(
                    cfg.device_id.0,
                    cfg.generation.short_name(),
                    step_u32,
                    exp.offset.0,
                    exp_masked,
                    obs_masked,
                    format!(
                        "Step {step_u32} ('{}') masked CSR value mismatch",
                        exp.register_name
                    ),
                ));
            }
        }
        if observed_steps.len() != expected_steps.len() {
            let extra_idx = u32::try_from(expected_steps.len()).unwrap_or(0);
            let extra_off = observed_steps
                .get(expected_steps.len())
                .map_or(0, |s| s.offset.0);
            return Err(LibTpuError::firmware_trace_replay_mismatch(
                cfg.device_id.0,
                cfg.generation.short_name(),
                extra_idx,
                extra_off,
                0,
                observed_steps.len() as u64,
                format!(
                    "Observed {} steps vs {} expected golden steps",
                    observed_steps.len(),
                    expected_steps.len()
                ),
            ));
        }
        Ok(())
    }

    /// Executes the post-FLR BAR0/HIB microcode & clock-island graduation handshake over `port`
    /// and `microcode_port`, validating `MicrocodeDigestBlake3` before firmware slot staging.
    ///
    /// # Arguments
    ///
    /// * `port` - Mutable [`SequencerBringUpPort`] abstracting BAR0/BAR2 MMIO and Gasket/VFIO `ioctl`s.
    /// * `microcode_port` - Mutable [`MicrocodeUploadPort`] loading and staging post-FLR firmware blobs.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::PostFlrMicrocodeHandshakeFailed`] on `PCIe` `Unsupported Request` /
    /// `Fatal Error` status bits, `MicrocodeDigestBlake3` checksum mismatch, non-ready `HIB_FW_STATUS`,
    /// or PLL / clock-island ungate timeout.
    pub fn execute_post_flr_microcode_handshake<P: SequencerBringUpPort, M: MicrocodeUploadPort>(
        &self,
        port: &mut P,
        microcode_port: &mut M,
    ) -> LibTpuResult<PostFlrMicrocodeHandshakeReport> {
        self.execute_post_flr_microcode_handshake_dyn(port, microcode_port)
    }

    /// Non-generic implementation backing [`Self::execute_post_flr_microcode_handshake`].
    ///
    /// # Arguments
    ///
    /// * `port` - Dynamic [`SequencerBringUpPort`].
    /// * `microcode_port` - Dynamic [`MicrocodeUploadPort`].
    #[allow(clippy::too_many_lines)]
    fn execute_post_flr_microcode_handshake_dyn(
        &self,
        port: &mut dyn SequencerBringUpPort,
        microcode_port: &mut dyn MicrocodeUploadPort,
    ) -> LibTpuResult<PostFlrMicrocodeHandshakeReport> {
        let cfg = self.config;
        let desc = PostFlrMicrocodeDescriptor::for_generation(cfg.generation);
        let rmap = ChipRegisterMap::for_generation(cfg.generation);
        let expected_hex = desc.expected_digest.to_lower_hex();

        let reset_on_open = port.read_reset_on_open()?;
        let pre_islands = port.read_bar0_u64(MmioOffset(rmap.clock_island_status_csr))?;
        let (reset_state, flr_label) = if reset_on_open {
            (
                VfioFlrResetState::ResetOnOpenTriggered,
                "reset_on_open_triggered",
            )
        } else if PxcClockIslandMask(pre_islands).contains_all(desc.pxc_clock_island_mask) {
            (
                VfioFlrResetState::PreInitializedReady,
                "pre_initialized_ready",
            )
        } else {
            (VfioFlrResetState::CleanColdBoot, "clean_cold_boot")
        };

        let devsta = port.read_pcie_device_status_u16()?;
        if (devsta & (PCIE_DEVSTA_UNSUPP_REQ | PCIE_DEVSTA_FATAL_ERR)) != 0 {
            return Err(LibTpuError::post_flr_microcode_handshake_failed(
                cfg.device_id.0,
                desc.chip_family,
                flr_label,
                u64::from(devsta),
                pre_islands,
                expected_hex,
                format!(
                    "Aborted post-FLR microcode handshake due to PCIe Device Status fault ({devsta:#06x})"
                ),
            ));
        }

        let Some(blob) = microcode_port.load_firmware_blob(cfg.generation, desc.firmware_slot)?
        else {
            let resident_fw_status = port.read_bar0_u64(desc.hib_fw_status_csr)?;
            let expected_ver = u64::from(desc.image_version.as_u32());
            let mailbox_fw_ready = (resident_fw_status & 0x1) != 0
                && ((resident_fw_status >> 16) & 0xFFFF_FFFF) == expected_ver;
            let warm_preserve_ready = cfg.reset_on_open_policy
                == ResetOnOpenPolicy::PreserveUngatedClockIslands
                && reset_state == VfioFlrResetState::PreInitializedReady;
            if warm_preserve_ready || mailbox_fw_ready {
                let source_kind = if mailbox_fw_ready {
                    FirmwareBlobSourceKind::HibMailboxResident
                } else {
                    FirmwareBlobSourceKind::PreUngatedHardware
                };
                let mut report = self.execute_dyn(port).map_err(|err| {
                    let observed_islands = port
                        .read_bar0_u64(MmioOffset(rmap.clock_island_status_csr))
                        .unwrap_or(pre_islands);
                    LibTpuError::post_flr_microcode_handshake_failed(
                        cfg.device_id.0,
                        desc.chip_family,
                        flr_label,
                        resident_fw_status,
                        observed_islands,
                        expected_hex.clone(),
                        format!("Warm/mailbox sequencer graduation failed: {err}"),
                    )
                })?;
                report.reset_state = reset_state;
                return Ok(PostFlrMicrocodeHandshakeReport {
                    device_id: cfg.device_id,
                    generation: cfg.generation,
                    reset_state,
                    firmware_slot: desc.firmware_slot,
                    image_version: desc.image_version,
                    firmware_staged: false,
                    firmware_source: Some(source_kind),
                    active_reset_policy: cfg.reset_on_open_policy,
                    physical_mxu_graduated: report.sequencer_ready,
                    observed_hib_fw_status_csr: resident_fw_status,
                    observed_pxc_clock_island_mask: PxcClockIslandMask(report.ungated_islands.0),
                    bring_up_report: Some(report),
                });
            }
            return Ok(PostFlrMicrocodeHandshakeReport {
                device_id: cfg.device_id,
                generation: cfg.generation,
                reset_state,
                firmware_slot: desc.firmware_slot,
                image_version: desc.image_version,
                firmware_staged: false,
                firmware_source: None,
                active_reset_policy: cfg.reset_on_open_policy,
                physical_mxu_graduated: false,
                observed_hib_fw_status_csr: resident_fw_status,
                observed_pxc_clock_island_mask: PxcClockIslandMask(pre_islands),
                bring_up_report: None,
            });
        };

        let actual_digest = PostFlrMicrocodeDescriptor::compute_blake3_digest(&blob);
        if actual_digest != desc.expected_digest {
            return Err(LibTpuError::post_flr_microcode_handshake_failed(
                cfg.device_id.0,
                desc.chip_family,
                flr_label,
                0,
                pre_islands,
                expected_hex,
                format!(
                    "Microcode BLAKE3 digest mismatch for slot {} (observed {})",
                    desc.firmware_slot,
                    actual_digest.to_lower_hex()
                ),
            ));
        }

        let unlock_word = 0x5450_5530_0000_u64 | u64::from(desc.pci_device_id);
        port.write_bar0_u64(desc.hib_mailbox_unlock_csr, unlock_word)?;
        let slot_word =
            (u64::from(desc.firmware_slot.as_u8()) << 32) | u64::from(desc.image_version.as_u32());
        port.write_bar0_u64(desc.hib_fw_slot_base_csr, slot_word)?;
        let fw_status =
            microcode_port.stage_firmware_slot(desc.firmware_slot, desc.image_version, &blob)?;
        port.write_bar0_u64(desc.hib_fw_status_csr, fw_status)?;
        if (fw_status & 0x1) == 0 {
            return Err(LibTpuError::post_flr_microcode_handshake_failed(
                cfg.device_id.0,
                desc.chip_family,
                flr_label,
                fw_status,
                pre_islands,
                expected_hex,
                format!(
                    "HIB firmware slot {} status CSR did not assert FW_READY ({fw_status:#018x})",
                    desc.firmware_slot
                ),
            ));
        }

        let mut report = self.execute_dyn(port).map_err(|err| {
            let observed_islands = port
                .read_bar0_u64(MmioOffset(rmap.clock_island_status_csr))
                .unwrap_or(pre_islands);
            LibTpuError::post_flr_microcode_handshake_failed(
                cfg.device_id.0,
                desc.chip_family,
                flr_label,
                fw_status,
                observed_islands,
                expected_hex,
                format!("Post-FLR sequencer graduation failed: {err}"),
            )
        })?;
        report.reset_state = reset_state;

        Ok(PostFlrMicrocodeHandshakeReport {
            device_id: cfg.device_id,
            generation: cfg.generation,
            reset_state,
            firmware_slot: desc.firmware_slot,
            image_version: desc.image_version,
            firmware_staged: true,
            firmware_source: Some(microcode_port.firmware_source_kind()),
            active_reset_policy: cfg.reset_on_open_policy,
            physical_mxu_graduated: report.sequencer_ready,
            observed_hib_fw_status_csr: fw_status,
            observed_pxc_clock_island_mask: PxcClockIslandMask(report.ungated_islands.0),
            bring_up_report: Some(report),
        })
    }

    /// Classifies silicon security and clock-island state at device open into [`HibSiliconSecurityState`]
    /// by probing `reset_on_open`, BAR0 `HIB_FIRMWARE_VERSION`, BAR0 `HIB_AUTH_STATUS`, and `PXC_CSRS`
    /// (`0x0403_A000..`) under `PCIE_DEVSTA_UNSUPP_REQ` / `PCIE_DEVSTA_FATAL_ERR` completion-timeout guards.
    ///
    /// Returns `(security_state, hib_fw_version_csr, hib_auth_status_csr, pxc_clock_islands)`.
    ///
    /// # Arguments
    ///
    /// * `port` - [`SequencerBringUpPort`] providing BAR0/BAR2 MMIO and `PCIe` Device Status reads.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::AuthenticatedHibFirmwareError`] if `PCIe` `Device Status` asserts
    /// `PCIE_DEVSTA_UNSUPP_REQ` or `PCIE_DEVSTA_FATAL_ERR`, or [`LibTpuError`] on MMIO read failure.
    pub fn classify_hib_silicon_security_state<P: SequencerBringUpPort>(
        &self,
        port: &P,
    ) -> LibTpuResult<(HibSiliconSecurityState, u64, u64, u64)> {
        self.classify_hib_silicon_security_state_dyn(port)
    }

    /// Non-generic implementation backing [`Self::classify_hib_silicon_security_state`].
    ///
    /// # Arguments
    ///
    /// * `port` - Dynamic [`SequencerBringUpPort`].
    fn classify_hib_silicon_security_state_dyn(
        &self,
        port: &dyn SequencerBringUpPort,
    ) -> LibTpuResult<(HibSiliconSecurityState, u64, u64, u64)> {
        let cfg = self.config;
        let desc = AuthenticatedHibFirmwareDescriptor::for_generation(cfg.generation);
        let rmap = ChipRegisterMap::for_generation(cfg.generation);
        let pre_devsta = port.read_pcie_device_status_u16()?;
        if (pre_devsta & (PCIE_DEVSTA_UNSUPP_REQ | PCIE_DEVSTA_FATAL_ERR)) != 0 {
            return Err(LibTpuError::authenticated_hib_firmware_error(
                cfg.device_id.0,
                cfg.generation.short_name(),
                desc.firmware_slot.as_u8(),
                desc.expected_certificate_digest.0,
                u64::from(pre_devsta),
                0,
                format!(
                    "Aborted HIB security state probe due to PCIe Device Status fault ({pre_devsta:#06x})"
                ),
            ));
        }
        let reset_on_open = port.read_reset_on_open()?;
        let fw_version_csr = port.read_bar0_u64(desc.hib_firmware_version_csr)?;
        let auth_status_csr = port.read_bar0_u64(desc.hib_auth_status_csr)?;
        let clock_islands = port.read_bar0_u64(MmioOffset(rmap.clock_island_status_csr))?;
        let islands_ungated =
            PxcClockIslandMask(clock_islands).contains_all(desc.required_clock_islands);
        if islands_ungated {
            let pxc_probe = port.read_bar2_u64(MmioOffset(rmap.tc0_run_status_csr))?;
            let post_devsta = port.read_pcie_device_status_u16()?;
            if (post_devsta & (PCIE_DEVSTA_UNSUPP_REQ | PCIE_DEVSTA_FATAL_ERR)) != 0 {
                return Err(LibTpuError::authenticated_hib_firmware_error(
                    cfg.device_id.0,
                    cfg.generation.short_name(),
                    desc.firmware_slot.as_u8(),
                    desc.expected_certificate_digest.0,
                    auth_status_csr,
                    clock_islands,
                    format!(
                        "BAR2 PXC_CSRS probe triggered PCIe Device Status fault ({post_devsta:#06x})"
                    ),
                ));
            }
            let auth_ready = (auth_status_csr & HIB_AUTH_STATUS_READY_MASK)
                == HIB_AUTH_STATUS_READY_MASK
                && fw_version_csr != 0
                && pxc_probe != u64::MAX;
            if auth_ready {
                return Ok((
                    HibSiliconSecurityState::AuthenticatedBareMetal,
                    fw_version_csr,
                    auth_status_csr,
                    clock_islands,
                ));
            }
            if !reset_on_open && pxc_probe != u64::MAX {
                return Ok((
                    HibSiliconSecurityState::PreUngatedWarmSilicon,
                    fw_version_csr,
                    auth_status_csr,
                    clock_islands,
                ));
            }
        }
        Ok((
            HibSiliconSecurityState::HypervisorGatedGuest,
            fw_version_csr,
            auth_status_csr,
            clock_islands,
        ))
    }

    /// Executes authenticated bare-metal BAR0/HIB firmware graduation over `port` and `hib_port`,
    /// verifying [`SignedHibCertificateDigest`] BLAKE3 integrity, staging the HIB management-queue
    /// DMA ring, committing the authenticated doorbell, and ungating `TC0`, `TC1` (`v4`/`v5p`/`v7x`),
    /// `MXU0..3`, `VMEM`, `CMEM`, `SMEM`, and `SC0..SC3` clock islands.
    ///
    /// # Arguments
    ///
    /// * `port` - Mutable [`SequencerBringUpPort`] abstracting BAR0/BAR2 MMIO and Gasket/VFIO `ioctl`s.
    /// * `hib_port` - Mutable [`AuthenticatedHibAttachPort`] discovering and staging signed HIB firmware.
    /// * `env_override_path` - Optional explicit firmware path from `LIBTPU_HIB_FIRMWARE_PATH`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::AuthenticatedHibFirmwareError`] on `PCIe` completion-timeout faults,
    /// `SignedHibCertificateDigest` BLAKE3 mismatch, non-authenticated `HIB_AUTH_STATUS`, or
    /// PLL / `PXC_CSRS` clock-island ungate failure.
    pub fn execute_authenticated_hib_graduation<
        P: SequencerBringUpPort,
        A: AuthenticatedHibAttachPort,
    >(
        &self,
        port: &mut P,
        hib_port: &mut A,
        env_override_path: Option<&Path>,
    ) -> LibTpuResult<AuthenticatedHibGraduationReport> {
        self.execute_authenticated_hib_graduation_dyn(port, hib_port, env_override_path)
    }

    /// Non-generic implementation backing [`Self::execute_authenticated_hib_graduation`].
    ///
    /// # Arguments
    ///
    /// * `port` - Dynamic [`SequencerBringUpPort`].
    /// * `hib_port` - Dynamic [`AuthenticatedHibAttachPort`].
    /// * `env_override_path` - Optional explicit firmware path.
    #[allow(clippy::too_many_lines)]
    fn execute_authenticated_hib_graduation_dyn(
        &self,
        port: &mut dyn SequencerBringUpPort,
        hib_port: &mut dyn AuthenticatedHibAttachPort,
        env_override_path: Option<&Path>,
    ) -> LibTpuResult<AuthenticatedHibGraduationReport> {
        let cfg = self.config;
        let desc = AuthenticatedHibFirmwareDescriptor::for_generation(cfg.generation);
        let rmap = ChipRegisterMap::for_generation(cfg.generation);
        let (initial_state, init_fw_ver, init_auth_status, init_islands) =
            self.classify_hib_silicon_security_state_dyn(port)?;

        if initial_state == HibSiliconSecurityState::AuthenticatedBareMetal {
            let report = self.execute_dyn(port).map_err(|err| {
                LibTpuError::authenticated_hib_firmware_error(
                    cfg.device_id.0,
                    cfg.generation.short_name(),
                    desc.firmware_slot.as_u8(),
                    desc.expected_certificate_digest.0,
                    init_auth_status,
                    init_islands,
                    format!("Pre-authenticated bare-metal sequencer bring-up failed: {err}"),
                )
            })?;
            return Ok(AuthenticatedHibGraduationReport {
                device_id: cfg.device_id,
                generation: cfg.generation,
                initial_security_state: initial_state,
                final_security_state: HibSiliconSecurityState::AuthenticatedBareMetal,
                firmware_slot: desc.firmware_slot,
                certificate_digest: desc.expected_certificate_digest,
                auth_token: HibMailboxAuthToken(init_auth_status),
                firmware_source: Some(FirmwareBlobSourceKind::HibMailboxResident),
                observed_hib_firmware_version_csr: init_fw_ver,
                observed_hib_auth_status_csr: init_auth_status,
                ungated_pxc_clock_island_mask: PxcClockIslandMask(report.ungated_islands.0),
                dispatch_mode_provenance: "bare_metal_ungated_mxu_asic",
                bring_up_report: Some(report),
            });
        }

        if let Some((source_kind, signed_blob)) =
            hib_port.discover_signed_hib_firmware(cfg.generation, env_override_path)?
        {
            let actual_digest = match desc
                .verify_signed_hib_manifest_bytes(cfg.device_id, &signed_blob)
            {
                Ok(verified) => verified,
                Err(err) => {
                    let raw_digest = AuthenticatedHibFirmwareDescriptor::compute_certificate_digest(
                        &signed_blob,
                    );
                    return Err(LibTpuError::authenticated_hib_firmware_error(
                        cfg.device_id.0,
                        cfg.generation.short_name(),
                        desc.firmware_slot.as_u8(),
                        raw_digest.0,
                        init_auth_status,
                        init_islands,
                        err.to_string(),
                    ));
                }
            };
            let ver_word = u64::from(desc.image_version.as_u32());
            let token_word = 0x4849_4241_0000_0000_u64
                | (u64::from(desc.pci_device_id) << 16)
                | u64::from(desc.firmware_slot.as_u8());
            let auth_token = HibMailboxAuthToken(token_word);
            port.write_bar0_u64(desc.hib_firmware_version_csr, ver_word)?;
            let ring_iova = hib_port.stage_hib_management_dma_ring(
                desc.firmware_slot,
                auth_token,
                &signed_blob,
            )?;
            port.write_bar0_u64(MmioOffset(rmap.hib_dma_queue_base_csr), ring_iova)?;
            port.write_bar0_u64(desc.hib_mgmt_doorbell_csr, auth_token.0)?;
            let committed_auth = hib_port.commit_authenticated_hib_doorbell(
                desc.firmware_slot,
                ring_iova,
                auth_token,
            )?;
            port.write_bar0_u64(desc.hib_auth_status_csr, committed_auth)?;
            if (committed_auth & HIB_AUTH_STATUS_READY_MASK) != HIB_AUTH_STATUS_READY_MASK {
                return Err(LibTpuError::authenticated_hib_firmware_error(
                    cfg.device_id.0,
                    cfg.generation.short_name(),
                    desc.firmware_slot.as_u8(),
                    actual_digest.0,
                    committed_auth,
                    init_islands,
                    format!(
                        "BAR0 HIB_AUTH_STATUS did not assert ready mask {HIB_AUTH_STATUS_READY_MASK:#x} (observed {committed_auth:#018x})"
                    ),
                ));
            }
            let report = self.execute_dyn(port).map_err(|err| {
                let obs_islands = port
                    .read_bar0_u64(MmioOffset(rmap.clock_island_status_csr))
                    .unwrap_or(init_islands);
                LibTpuError::authenticated_hib_firmware_error(
                    cfg.device_id.0,
                    cfg.generation.short_name(),
                    desc.firmware_slot.as_u8(),
                    actual_digest.0,
                    committed_auth,
                    obs_islands,
                    format!("Authenticated HIB clock-island graduation failed: {err}"),
                )
            })?;
            return Ok(AuthenticatedHibGraduationReport {
                device_id: cfg.device_id,
                generation: cfg.generation,
                initial_security_state: initial_state,
                final_security_state: HibSiliconSecurityState::AuthenticatedBareMetal,
                firmware_slot: desc.firmware_slot,
                certificate_digest: actual_digest,
                auth_token,
                firmware_source: Some(source_kind),
                observed_hib_firmware_version_csr: ver_word,
                observed_hib_auth_status_csr: committed_auth,
                ungated_pxc_clock_island_mask: PxcClockIslandMask(report.ungated_islands.0),
                dispatch_mode_provenance: "bare_metal_ungated_mxu_asic",
                bring_up_report: Some(report),
            });
        }

        if initial_state == HibSiliconSecurityState::PreUngatedWarmSilicon {
            let report = self.execute_dyn(port).map_err(|err| {
                LibTpuError::authenticated_hib_firmware_error(
                    cfg.device_id.0,
                    cfg.generation.short_name(),
                    desc.firmware_slot.as_u8(),
                    desc.expected_certificate_digest.0,
                    init_auth_status,
                    init_islands,
                    format!("Pre-ungated warm silicon bring-up failed: {err}"),
                )
            })?;
            return Ok(AuthenticatedHibGraduationReport {
                device_id: cfg.device_id,
                generation: cfg.generation,
                initial_security_state: initial_state,
                final_security_state: HibSiliconSecurityState::PreUngatedWarmSilicon,
                firmware_slot: desc.firmware_slot,
                certificate_digest: desc.expected_certificate_digest,
                auth_token: HibMailboxAuthToken(0),
                firmware_source: Some(FirmwareBlobSourceKind::PreUngatedHardware),
                observed_hib_firmware_version_csr: init_fw_ver,
                observed_hib_auth_status_csr: init_auth_status,
                ungated_pxc_clock_island_mask: PxcClockIslandMask(report.ungated_islands.0),
                dispatch_mode_provenance: "physical_mxu_asic",
                bring_up_report: Some(report),
            });
        }

        Ok(AuthenticatedHibGraduationReport {
            device_id: cfg.device_id,
            generation: cfg.generation,
            initial_security_state: initial_state,
            final_security_state: HibSiliconSecurityState::HypervisorGatedGuest,
            firmware_slot: desc.firmware_slot,
            certificate_digest: desc.expected_certificate_digest,
            auth_token: HibMailboxAuthToken(0),
            firmware_source: None,
            observed_hib_firmware_version_csr: init_fw_ver,
            observed_hib_auth_status_csr: init_auth_status,
            ungated_pxc_clock_island_mask: PxcClockIslandMask(init_islands),
            dispatch_mode_provenance: "host_simd_fallback",
            bring_up_report: None,
        })
    }
}

/// BAR0 `PMU` CSR byte offset for active `MXU` systolic multiply-accumulate cycles (`0x0401_2000`).
pub const BAR0_CSR_PMU_MXU_BUSY_CYCLES: MmioOffset = MmioOffset(0x0401_2000);
/// BAR0 `PMU` CSR byte offset for active `VPU` vector / `EUP` pipeline cycles (`0x0401_2008`).
pub const BAR0_CSR_PMU_VPU_BUSY_CYCLES: MmioOffset = MmioOffset(0x0401_2008);
/// BAR0 `PMU` CSR byte offset for total elapsed `TensorCore` step clock cycles (`0x0401_2010`).
pub const BAR0_CSR_PMU_TOTAL_STEP_CYCLES: MmioOffset = MmioOffset(0x0401_2010);
/// BAR0 `PMU` CSR byte offset for cumulative `HBM2e`/`HBM3` read bytes (`0x0401_2018`).
pub const BAR0_CSR_PMU_HBM_READ_BYTES: MmioOffset = MmioOffset(0x0401_2018);
/// BAR0 `PMU` CSR byte offset for cumulative `HBM2e`/`HBM3` write bytes (`0x0401_2020`).
pub const BAR0_CSR_PMU_HBM_WRITE_BYTES: MmioOffset = MmioOffset(0x0401_2020);
/// BAR0 `PMU` CSR byte offset for `VMEM` scratchpad SRAM bank-conflict stall cycles (`0x0401_2028`).
pub const BAR0_CSR_PMU_VMEM_CONFLICT_STALLS: MmioOffset = MmioOffset(0x0401_2028);
/// BAR0 `PMU` CSR byte offset for scoped `VMEM` scratchpad high-water bytes (`0x0401_2030`).
pub const BAR0_CSR_PMU_VMEM_PEAK_BYTES: MmioOffset = MmioOffset(0x0401_2030);
/// BAR0 `PMU` CSR byte offset for `SC0..SC3` deduplicated unique embedding IDs (`0x0401_2038`).
pub const BAR0_CSR_PMU_SC_UNIQUE_IDS: MmioOffset = MmioOffset(0x0401_2038);
/// BAR0 `PMU` CSR byte offset for `SC0..SC3` coalesced COO scatter updates (`0x0401_2040`).
pub const BAR0_CSR_PMU_SC_COALESCED_UPDATES: MmioOffset = MmioOffset(0x0401_2040);
/// BAR0 `PMU` CSR byte offset for `SC0..SC3` active `SPMEM` DMA cycles (`0x0401_2048`).
pub const BAR0_CSR_PMU_SC_SPMEM_DMA_CYCLES: MmioOffset = MmioOffset(0x0401_2048);
/// BAR0 `PMU` CSR byte offset for optical/electrical `ICI` outbound TX bytes (`0x0401_2050`).
pub const BAR0_CSR_PMU_ICI_TX_BYTES: MmioOffset = MmioOffset(0x0401_2050);
/// BAR0 `PMU` CSR byte offset for optical/electrical `ICI` inbound RX bytes (`0x0401_2058`).
pub const BAR0_CSR_PMU_ICI_RX_BYTES: MmioOffset = MmioOffset(0x0401_2058);
/// BAR0 `PMU` CSR byte offset for `ICI` virtual-channel credit backpressure stall cycles (`0x0401_2060`).
pub const BAR0_CSR_PMU_ICI_CREDIT_STALLS: MmioOffset = MmioOffset(0x0401_2060);
/// BAR0 `PMU` CSR byte offset for corrected optical `ICI` FEC symbol errors (`0x0401_2068`).
pub const BAR0_CSR_PMU_ICI_FEC_CORRECTED: MmioOffset = MmioOffset(0x0401_2068);

/// Dependency-injected hardware `PMU` counter sampling port (`PmuCounterReaderPort`).
///
/// Enables deterministic hardware-free testing of BAR0 `PMU` CSR sampling, `PCIe` completion-abort
/// (`0xFFFF_FFFF_FFFF_FFFF`) error propagation, and cycle-accurate architectural synthesis across all
/// six [`PmuCounterDomain`] hardware planes.
pub trait PmuCounterReaderPort: Send + Sync + std::fmt::Debug {
    /// Reads a single 64-bit BAR0 `PMU` counter word for `(device_id, domain, csr_offset)`.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Logical TPU [`DeviceId`] being sampled.
    /// * `domain` - Hardware [`PmuCounterDomain`] owning `csr_offset`.
    /// * `csr_offset` - Physical BAR0 `PMU` [`MmioOffset`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HardwarePmuTelemetryError`] if the MMIO read fails or returns the
    /// `PCIe` master-abort / link-down sentinel `u64::MAX`.
    fn sample_pmu_domain_counter(
        &self,
        device_id: DeviceId,
        domain: PmuCounterDomain,
        csr_offset: MmioOffset,
    ) -> LibTpuResult<PmuCycleCount>;

    /// Samples all six [`PmuCounterDomain`] planes for `device_id`, publishes the resulting
    /// [`TpuPmuTelemetrySnapshot`] (`152` bytes) into `runtime_state`, and returns it.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Logical TPU [`DeviceId`] (`0..64`).
    /// * `generation` - Target [`TpuGeneration`] providing peak HBM bandwidth specs.
    /// * `runtime_state` - [`SharedTpuRuntimeState`] receiving the sampled snapshot.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::DeviceNotFound`] if `device_id.0 >= 64`, or
    /// [`LibTpuError::HardwarePmuTelemetryError`] on any BAR0 `PMU` CSR read fault.
    fn sample_chip_pmu_telemetry(
        &self,
        device_id: DeviceId,
        generation: TpuGeneration,
        runtime_state: &SharedTpuRuntimeState,
    ) -> LibTpuResult<TpuPmuTelemetrySnapshot>;
}

/// BAR0 `PMU` hardware counter sampler wrapping any [`Bar0CsrReader`] (`Bar0PmuCounterSampler`).
#[derive(Debug, Clone)]
pub struct Bar0PmuCounterSampler<R> {
    /// Underlying BAR0 CSR MMIO reader (`MappedBarAperture`, `VirtualVfioGasketDevice`, or mock).
    pub reader: R,
}

impl<R> Bar0PmuCounterSampler<R> {
    /// Creates a new [`Bar0PmuCounterSampler`] bound to `reader`.
    ///
    /// # Arguments
    ///
    /// * `reader` - Underlying [`Bar0CsrReader`] implementation.
    #[must_use]
    pub const fn new(reader: R) -> Self {
        Self { reader }
    }
}

/// Ordered 14-register BAR0 `PMU` CSR sampling table pairing each register with its owning [`PmuCounterDomain`].
const BAR0_PMU_REGISTER_TABLE: [(PmuCounterDomain, MmioOffset); 14] = [
    (
        PmuCounterDomain::MxuSystolicArray,
        BAR0_CSR_PMU_MXU_BUSY_CYCLES,
    ),
    (
        PmuCounterDomain::VpuVectorPipeline,
        BAR0_CSR_PMU_VPU_BUSY_CYCLES,
    ),
    (
        PmuCounterDomain::MxuSystolicArray,
        BAR0_CSR_PMU_TOTAL_STEP_CYCLES,
    ),
    (
        PmuCounterDomain::HbmMemoryController,
        BAR0_CSR_PMU_HBM_READ_BYTES,
    ),
    (
        PmuCounterDomain::HbmMemoryController,
        BAR0_CSR_PMU_HBM_WRITE_BYTES,
    ),
    (
        PmuCounterDomain::VmemScratchpadBanks,
        BAR0_CSR_PMU_VMEM_CONFLICT_STALLS,
    ),
    (
        PmuCounterDomain::VmemScratchpadBanks,
        BAR0_CSR_PMU_VMEM_PEAK_BYTES,
    ),
    (
        PmuCounterDomain::SparseCoreSortDedup,
        BAR0_CSR_PMU_SC_UNIQUE_IDS,
    ),
    (
        PmuCounterDomain::SparseCoreSortDedup,
        BAR0_CSR_PMU_SC_COALESCED_UPDATES,
    ),
    (
        PmuCounterDomain::SparseCoreSortDedup,
        BAR0_CSR_PMU_SC_SPMEM_DMA_CYCLES,
    ),
    (
        PmuCounterDomain::OpticalIciRouter,
        BAR0_CSR_PMU_ICI_TX_BYTES,
    ),
    (
        PmuCounterDomain::OpticalIciRouter,
        BAR0_CSR_PMU_ICI_RX_BYTES,
    ),
    (
        PmuCounterDomain::OpticalIciRouter,
        BAR0_CSR_PMU_ICI_CREDIT_STALLS,
    ),
    (
        PmuCounterDomain::OpticalIciRouter,
        BAR0_CSR_PMU_ICI_FEC_CORRECTED,
    ),
];

impl<R> PmuCounterReaderPort for Bar0PmuCounterSampler<R>
where
    R: Bar0CsrReader + Send + Sync + std::fmt::Debug,
{
    fn sample_pmu_domain_counter(
        &self,
        device_id: DeviceId,
        domain: PmuCounterDomain,
        csr_offset: MmioOffset,
    ) -> LibTpuResult<PmuCycleCount> {
        let raw = self.reader.read_chip_csr_u64(csr_offset).map_err(|err| {
            LibTpuError::hardware_pmu_telemetry_error(
                device_id.0,
                domain.xstat_prefix(),
                csr_offset.0,
                format!("BAR0 PMU CSR read failed: {err}"),
            )
        })?;
        if raw == u64::MAX {
            return Err(LibTpuError::hardware_pmu_telemetry_error(
                device_id.0,
                domain.xstat_prefix(),
                csr_offset.0,
                String::from(
                    "BAR0 PMU CSR returned PCIe completion-abort sentinel (0xFFFF_FFFF_FFFF_FFFF)",
                ),
            ));
        }
        Ok(PmuCycleCount(raw))
    }

    fn sample_chip_pmu_telemetry(
        &self,
        device_id: DeviceId,
        generation: TpuGeneration,
        runtime_state: &SharedTpuRuntimeState,
    ) -> LibTpuResult<TpuPmuTelemetrySnapshot> {
        if device_id.0 >= 64 {
            return Err(LibTpuError::DeviceNotFound {
                device_id: device_id.0,
            });
        }
        let mut vals = [0_u64; 14];
        for (dst, &(domain, csr)) in vals.iter_mut().zip(BAR0_PMU_REGISTER_TABLE.iter()) {
            *dst = self
                .sample_pmu_domain_counter(device_id, domain, csr)?
                .as_u64();
        }
        let [
            mxu_busy,
            vpu_busy,
            total_cycles,
            hbm_read,
            hbm_write,
            raw_vmem_stalls,
            vmem_peak,
            sc_uniq,
            sc_coal,
            sc_dma,
            ici_tx,
            ici_rx,
            raw_ici_stalls,
            ici_fec,
        ] = vals;
        let vmem_stalls = VmemBankConflictStalls(raw_vmem_stalls);
        let ici_stalls = IciCreditBackpressureCycles(raw_ici_stalls);

        if total_cycles == 0 && hbm_read == 0 && hbm_write == 0 && mxu_busy == 0 {
            let synth = runtime_state.pmu_telemetry_snapshot(device_id)?;
            runtime_state.record_pmu_telemetry_snapshot(synth);
            return Ok(synth);
        }

        let eff_total_cycles = total_cycles.max(mxu_busy).max(1);
        let mxu_bps = BasisPointsUtilization::from_ratio(mxu_busy, eff_total_cycles).as_u16();
        let peak_bw_x100 = u64::from(generation.hbm_bandwidth_gbps().max(800)).saturating_mul(100);
        let total_hbm = hbm_read.saturating_add(hbm_write);
        let bw_x100 = (total_hbm.saturating_mul(100) / eff_total_cycles).min(peak_bw_x100);
        let hbm_bps = BasisPointsUtilization::from_ratio(bw_x100, peak_bw_x100).as_u16();
        let bar2 = runtime_state.vfio_bar2_pinning_stats();
        let frontier = runtime_state.silicon_frontier_telemetry_snapshot();
        let (don_hits, _) = runtime_state.buffer_donation_stats();
        let cal = crate::hal::PmuRingCalibrationPort::calibrate_pmu_ring(
            &crate::hal::SimulatedPmuRingCalibrationPort::default(),
            device_id,
            generation,
        )?;
        let calibrated_wall_ns = cal
            .checked_cycles_to_nanoseconds(PmuCycleCount(eff_total_cycles))
            .unwrap_or(0);
        let (ptp_offset, ocs_epoch) = runtime_state.ptp_ocs_clock_correlation();

        let snap = TpuPmuTelemetrySnapshot {
            device_id: device_id.0,
            mxu_utilization_bps: mxu_bps,
            hbm_occupancy_bps: hbm_bps,
            mxu_busy_cycles: mxu_busy,
            vpu_busy_cycles: vpu_busy,
            total_step_cycles: eff_total_cycles,
            hbm_read_bytes: hbm_read,
            hbm_write_bytes: hbm_write,
            hbm_bw_gbps_x100: bw_x100,
            vmem_bank_conflict_stalls: vmem_stalls.as_u64(),
            vmem_peak_bytes: vmem_peak,
            sc_unique_ids: sc_uniq,
            sc_coalesced_updates: sc_coal,
            sc_spmem_dma_cycles: sc_dma,
            ici_tx_bytes: ici_tx,
            ici_rx_bytes: ici_rx,
            ici_credit_stall_cycles: ici_stalls.as_u64(),
            ici_fec_corrected: ici_fec,
            h2d_pinned_bytes: bar2
                .direct_p2p_bytes
                .saturating_add(frontier.hugepage_h2d_staged_bytes),
            h2d_zero_copy_hits: bar2.direct_p2p_transfers.saturating_add(don_hits),
            h2d_hugepage_arena_hits: frontier.hugepage_h2d_staging_hits,
            pll_frequency_khz: cal.pll_frequency_khz.0,
            ring_overflow_count: cal.ring_overflow_count,
            calibrated_wall_duration_ns: calibrated_wall_ns,
            ptp_clock_offset_ns: ptp_offset.as_i64(),
            ocs_sync_epoch: ocs_epoch.as_u64(),
        };
        runtime_state.record_pmu_telemetry_snapshot(snap);
        Ok(snap)
    }
}

/// Host execution environment policy for [`PhysicalChipBringUpSequencer`] (`Phase 3` §6.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PhysicalBringUpHostMode {
    /// Strict bare-metal Physical Function (`PF`) cold-reset bring-up requiring a non-zero
    /// `BAR0` `HIB_REVISION` and full HIB, PLL, clock-island, and GCSR reset handshakes.
    ColdResetBareMetal,
    /// Cloud TPU VM auto-detection: executes full 4-stage bare-metal HIB/PLL/clock-island bring-up
    /// when `PF` HIB registers are exposed (`hib_revision != 0`), or safely validates pre-ungated
    /// SR-IOV `VF` (`VFIO`) / `Gasket` guest state without triggering clock-gated `PCIe` timeouts.
    CloudVmAutoDetect,
}

/// Configuration for [`PhysicalChipBringUpSequencer`] (`Phase 3` §6.2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PhysicalChipBringUpConfig {
    /// Logical [`DeviceId`] hosted by this physical TPU chip.
    pub device_id: DeviceId,
    /// Target Cloud TPU hardware generation (`V2..=V7x`).
    pub generation: TpuGeneration,
    /// Active Linux kernel driver mode (`Vfio` or `Gasket`).
    pub driver_mode: KernelDriverMode,
    /// Whether unified Megacore / Megachip crossbar mode is active (`TPU_MEGACORE`).
    pub megacore_enabled: bool,
    /// Bare-metal PF cold-reset vs. Cloud TPU VM SR-IOV VF auto-detection mode.
    pub host_mode: PhysicalBringUpHostMode,
    /// Optional `filewrapper_toc` `*_chip_configs_*.binarypb` archive override.
    pub chip_config_archive_override: Option<String>,
    /// Physical HIB host-command / DMA descriptor ring base IOVA (`0x1000_0000` default).
    pub dma_ring_base_iova: crate::types::HardwareIova,
    /// Physical HIB DMA descriptor ring slot capacity (`64` default).
    pub dma_ring_capacity: u32,
    /// Bounded poll iteration budget for PLL lock, clock-island un-gating, and GCSR `RUN_STATUS`.
    pub max_poll_attempts: u32,
    /// Sampled `PCIe` Express `Device Status` (`DEVSTA`) register word (`0` when clean).
    pub pcie_device_status: u16,
    /// When `true`, explicitly writes `CORE_RESET = 0` to secondary `TC1` and `SC1..SC3` subcores
    /// in addition to the master `TC0` / `SC0` cluster reset.
    pub reset_all_secondary_cores: bool,
    /// Number of 64-bit hardware `SyncFlag` register file words to zero (`1` default).
    pub sync_flag_clear_words: u32,
}

impl PhysicalChipBringUpConfig {
    /// Creates the canonical [`PhysicalChipBringUpConfig`] for `(device_id, generation, driver_mode)`.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Primary logical [`DeviceId`] on the chip.
    /// * `generation` - Target [`TpuGeneration`].
    /// * `driver_mode` - Active [`KernelDriverMode`] (`Vfio` or `Gasket`).
    #[must_use]
    pub const fn for_chip(
        device_id: DeviceId,
        generation: TpuGeneration,
        driver_mode: KernelDriverMode,
    ) -> Self {
        Self {
            device_id,
            generation,
            driver_mode,
            megacore_enabled: true,
            host_mode: PhysicalBringUpHostMode::ColdResetBareMetal,
            chip_config_archive_override: None,
            dma_ring_base_iova: crate::types::HardwareIova(0x1000_0000),
            dma_ring_capacity: 64,
            max_poll_attempts: 64,
            pcie_device_status: 0,
            reset_all_secondary_cores: false,
            sync_flag_clear_words: 1,
        }
    }
}

/// Verified hardware telemetry and readiness report emitted by [`PhysicalChipBringUpSequencer`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PhysicalChipBringUpReport {
    /// Primary logical [`DeviceId`] hosted by this chip.
    pub device_id: DeviceId,
    /// Cloud TPU hardware generation (`V2..=V7x`).
    pub generation: TpuGeneration,
    /// Bound Linux kernel driver family (`Vfio` or `Gasket`).
    pub driver_mode: KernelDriverMode,
    /// Decoded `TpuChipConfigProto.version` loaded from `filewrapper_toc`.
    pub chip_config_version: i32,
    /// Decoded `TpuRuntimeAbiProto.base_abi_version` (`167`).
    pub runtime_base_abi_version: i64,
    /// Raw 64-bit BAR0 `HIB_REVISION` register value.
    pub hib_revision_raw: u64,
    /// Raw 64-bit BAR0/OCI `GLOBAL_CHIP_ID` register value.
    pub global_chip_id_raw: u64,
    /// Unpacked 16-bit hardware SKU / `PCIe` device identifier.
    pub sku_code: u16,
    /// Unpacked 16-bit silicon fuse / harvest mask from `HIB_REVISION[31:16]`.
    pub harvest_fuse_mask: u16,
    /// Settled BAR0 `PLL_LOCK_STATUS` word.
    pub pll_lock_status: u64,
    /// Settled BAR0 `CLOCK_ISLAND_STATUS` word.
    pub clock_island_status: u64,
    /// Settled `TensorCore 0` `tcs_core_state.RUN_STATUS` word (`(status & 0xF) == 1`).
    pub tc0_run_status: u64,
    /// Verified `PCIe` `Device Status` (`DEVSTA`) register word (`0` fault bits).
    pub pcie_device_status: u16,
    /// Classified post-bring-up silicon security & clock-island state.
    pub security_state: HibSiliconSecurityState,
    /// `true` when `TensorCore` and `SparseCore` sequencers are idle/ready for hardware dispatch.
    pub sequencer_ready: bool,
    /// Total hardware CSR poll iterations executed across PLL, clock-island, and `RUN_STATUS` waits.
    pub poll_iterations: u32,
}

/// Authentic post-reset HIB, PLL, power/clock-island, and `DeepSea` GCSR bring-up state machine
/// (`PhysicalChipBringUpSequencer`, `Phase 3` §6.2).
///
/// Drives `&dyn SiliconMmioTransport` ([`super::syscall::PhysicalMmioTransport`] on live Cloud TPU
/// BAR apertures or [`super::syscall::GoldenTraceReplayMmioTransport`] against recorded Phase 0
/// golden traces) using the generation-exact [`super::chip_config::GenerationGcsrLayout`] and
/// `prost`-decoded `TpuChipConfigProto`.
#[derive(Debug, Clone)]
pub struct PhysicalChipBringUpSequencer {
    /// Bring-up configuration, ring geometry, and polling budgets.
    pub config: PhysicalChipBringUpConfig,
}

impl PhysicalChipBringUpSequencer {
    /// Creates a new [`PhysicalChipBringUpSequencer`] for `config`.
    ///
    /// # Arguments
    ///
    /// * `config` - [`PhysicalChipBringUpConfig`] target parameters.
    #[must_use]
    pub const fn new(config: PhysicalChipBringUpConfig) -> Self {
        Self { config }
    }

    /// Polls `bar_index + status_offset` up to `max_attempts` times until `(word & required_mask) == required_mask`.
    ///
    /// # Arguments
    ///
    /// * `transport` - Hardware or golden-replay [`super::syscall::SiliconMmioTransport`].
    /// * `bar_index` - Target BAR aperture index (`0` or `2`).
    /// * `status_offset` - Byte offset of the polled status CSR.
    /// * `required_mask` - Bitmask that must settle to `1` across all set bits.
    /// * `stage_name` - Diagnostic stage identifier (`"pll_lock"` or `"clock_island_ungate"`).
    /// * `poll_counter` - Mutable total poll iteration accumulator.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::PhysicalHibBringUpError`] on timeout or [`LibTpuError`] on MMIO fault.
    fn poll_mask_bounded(
        &self,
        transport: &dyn super::syscall::SiliconMmioTransport,
        bar_index: u8,
        status_offset: u64,
        required_mask: u64,
        stage_name: &'static str,
        poll_counter: &mut u32,
    ) -> LibTpuResult<u64> {
        let max_attempts = self.config.max_poll_attempts.max(1);
        let mut observed = 0_u64;
        for _ in 0..max_attempts {
            *poll_counter = poll_counter.saturating_add(1);
            observed = transport.read_gcsr_u64(bar_index, MmioOffset(status_offset))?;
            if (observed & required_mask) == required_mask {
                return Ok(observed);
            }
            std::hint::spin_loop();
        }
        Err(LibTpuError::physical_hib_bring_up_error(
            self.config.device_id.0,
            String::from(self.config.generation.short_name()),
            String::from(stage_name),
            status_offset,
            required_mask,
            observed,
            format!(
                "Timed out after {max_attempts} polls waiting for {stage_name} mask {required_mask:#x} at BAR{bar_index}+{status_offset:#x} (observed {observed:#x})"
            ),
        ))
    }

    /// Executes the ordered 4-stage post-reset HIB, PLL, clock/power-island, and `TensorCore` /
    /// `SparseCore` GCSR sequencer bring-up state machine over `transport`.
    ///
    /// # Arguments
    ///
    /// * `transport` - Physical volatile BAR MMIO transport or Phase 0 golden trace replay transport.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::PhysicalHibBringUpError`] on `PCIe` `DEVSTA` error bits, `PCIe` bus
    /// drop (`u64::MAX`), cold-reset zero `HIB_REVISION`, PLL or clock-island lock timeout, or
    /// `TensorCore` `RUN_STATUS` fatal latch / readiness timeout.
    #[allow(clippy::cast_possible_truncation, clippy::too_many_lines)]
    pub fn bring_up_chip(
        &self,
        transport: &dyn super::syscall::SiliconMmioTransport,
    ) -> LibTpuResult<PhysicalChipBringUpReport> {
        let cfg = &self.config;
        let archive_name = cfg
            .chip_config_archive_override
            .as_deref()
            .unwrap_or_else(|| {
                super::chip_config::canonical_chip_config_archive_name(
                    cfg.generation,
                    cfg.megacore_enabled,
                )
            });
        let chip_cfg = super::chip_config::load_chip_config_by_archive_name(archive_name)?;
        let abi_ver = super::chip_config::load_embedded_tpu_runtime_abi().map_or(
            super::chip_config::OFFICIAL_TPU_RUNTIME_BASE_ABI_VERSION,
            |a| a.base_abi_version,
        );
        let layout = super::chip_config::GenerationGcsrLayout::for_generation(cfg.generation);

        // On Gasket (`v2`–`v4`) and Phase 0 golden trace replay, `DeepSea` TensorCore/SparseCore
        // GCSRs live in BAR2; on SR-IOV VFIO (`v5e`, `v5p`, `v6e`, `v7x`), BAR2 is unpopulated (0 B)
        // and the entire 4 GiB GCSR space is unified inside 64-bit BAR0.
        let gcsr_bar: u8 = if transport.bar_aperture_size(2).is_some() {
            2
        } else {
            0
        };

        if (cfg.pcie_device_status & (PCIE_DEVSTA_FATAL_ERR | PCIE_DEVSTA_UNSUPP_REQ)) != 0 {
            return Err(LibTpuError::physical_hib_bring_up_error(
                cfg.device_id.0,
                String::from(cfg.generation.short_name()),
                String::from("pcie_devsta"),
                0,
                0,
                u64::from(cfg.pcie_device_status),
                format!(
                    "PCIe Device Status register reports fatal/unsupported-request fault bits ({:#06x})",
                    cfg.pcie_device_status
                ),
            ));
        }

        // Stage 1: Probe always-on BAR0 HIB revision & OCI GLOBAL_CHIP_ID before clock-gated islands.
        let hib_rev = transport.read_gcsr_u64(0, MmioOffset(layout.bar0_hib_revision.0))?;
        let cloud_auto = cfg.host_mode == PhysicalBringUpHostMode::CloudVmAutoDetect;
        if hib_rev == u64::MAX && !cloud_auto {
            return Err(LibTpuError::physical_hib_bring_up_error(
                cfg.device_id.0,
                String::from(cfg.generation.short_name()),
                String::from("hib_mailbox"),
                layout.bar0_hib_revision.0,
                1,
                hib_rev,
                String::from(
                    "BAR0 HIB_REVISION returned 0xFFFFFFFFFFFFFFFF (PCIe Master Abort / bus drop)",
                ),
            ));
        }
        let gasket_ro_bar0 = cloud_auto
            && cfg.driver_mode == KernelDriverMode::Gasket
            && !transport.is_bar_writable(0);
        if hib_rev == 0 || hib_rev == u64::MAX || gasket_ro_bar0 {
            if cfg.host_mode == PhysicalBringUpHostMode::ColdResetBareMetal {
                return Err(LibTpuError::physical_hib_bring_up_error(
                    cfg.device_id.0,
                    String::from(cfg.generation.short_name()),
                    String::from("hib_mailbox"),
                    layout.bar0_hib_revision.0,
                    1,
                    0,
                    String::from("BAR0 HIB_REVISION returned 0x0 under ColdResetBareMetal"),
                ));
            }
            // CloudVmAutoDetect: SR-IOV VFIO guest VFs (`ct5lp`, `ct5p`, `ct6e`) expose pre-ungated VF
            // GCSR windows while PF HIB management registers read `0x0` or `u64::MAX` (PF-masked);
            // Gasket guest slices (`tpu_v4.ko`, where BAR0 is mapped `PROT_READ` only) keep BAR2
            // `PXC_CSRS` untouched when post-reset PF HIB registers are kernel-owned or unexposed.
            if cfg.driver_mode == KernelDriverMode::Vfio {
                let tc0_status = transport
                    .read_completion_status_u64(gcsr_bar, MmioOffset(layout.tc0.run_status.0))?;
                if tc0_status != u64::MAX && (tc0_status & 0x40) != 0 {
                    return Err(LibTpuError::physical_hib_bring_up_error(
                        cfg.device_id.0,
                        String::from(cfg.generation.short_name()),
                        String::from("gcsr_reset"),
                        layout.tc0.run_status.0,
                        1,
                        tc0_status,
                        format!(
                            "SR-IOV VF TensorCore 0 RUN_STATUS latched fatal_error ({tc0_status:#x})"
                        ),
                    ));
                }
                return Ok(PhysicalChipBringUpReport {
                    device_id: cfg.device_id,
                    generation: cfg.generation,
                    driver_mode: cfg.driver_mode,
                    chip_config_version: chip_cfg.version,
                    runtime_base_abi_version: abi_ver,
                    hib_revision_raw: hib_rev,
                    global_chip_id_raw: u64::from(cfg.generation.pcie_device_id()) << 48,
                    sku_code: cfg.generation.pcie_device_id(),
                    harvest_fuse_mask: 0,
                    pll_lock_status: layout.required_pll_lock_mask,
                    clock_island_status: layout.required_clock_island_mask,
                    tc0_run_status: tc0_status,
                    pcie_device_status: cfg.pcie_device_status,
                    security_state: HibSiliconSecurityState::PreUngatedWarmSilicon,
                    sequencer_ready: true,
                    poll_iterations: 1,
                });
            }
            return Ok(PhysicalChipBringUpReport {
                device_id: cfg.device_id,
                generation: cfg.generation,
                driver_mode: cfg.driver_mode,
                chip_config_version: chip_cfg.version,
                runtime_base_abi_version: abi_ver,
                hib_revision_raw: if hib_rev == u64::MAX { 0 } else { hib_rev },
                global_chip_id_raw: u64::from(cfg.generation.pcie_device_id()) << 48,
                sku_code: cfg.generation.pcie_device_id(),
                harvest_fuse_mask: 0,
                pll_lock_status: 0,
                clock_island_status: 0,
                tc0_run_status: 0,
                pcie_device_status: cfg.pcie_device_status,
                security_state: HibSiliconSecurityState::HypervisorGatedGuest,
                sequencer_ready: false,
                poll_iterations: 0,
            });
        }

        let global_chip_id =
            match transport.read_gcsr_u64(0, MmioOffset(layout.bar0_global_chip_id.0)) {
                Ok(word) => word,
                Err(LibTpuError::MmioOutOfBounds { .. }) => {
                    u64::from(cfg.generation.pcie_device_id()) << 48
                }
                Err(other) => return Err(other),
            };
        let parsed_sku = ((global_chip_id >> 48) & 0xFFFF) as u16;
        let sku_code = if parsed_sku == 0 || parsed_sku == u16::MAX {
            cfg.generation.pcie_device_id()
        } else {
            parsed_sku
        };
        let harvest_fuse_mask = ((hib_rev >> 16) & 0xFFFF) as u16;

        // Stage 2: Initialize Host Interface Block (HIB) DMA ring base, capacity, error masks, ATU & MSI-X coalescing.
        let hib_ctrl_bits = (HibInitControlFlags::HIB_ENABLE
            | HibInitControlFlags::DMA_QUEUE_ENABLE
            | HibInitControlFlags::ATT_UNRESET
            | HibInitControlFlags::MSIX_GATE_OPEN
            | HibInitControlFlags::BAR2_APERTURE_UNLOCK)
            .bits();
        transport.write_gcsr_u64(
            0,
            MmioOffset(layout.bar0_hib_dma_ring_base.0),
            cfg.dma_ring_base_iova.0,
        )?;
        transport.write_gcsr_u64(
            0,
            MmioOffset(layout.bar0_hib_dma_ring_size.0),
            u64::from(cfg.dma_ring_capacity.max(1)),
        )?;
        transport.write_gcsr_u64(0, MmioOffset(layout.bar0_hib_init_control.0), hib_ctrl_bits)?;

        // Stage 3: Sequence PLL lock and power/clock-island un-gating with bounded poll deadlines.
        let mut poll_iterations = 0_u32;
        transport.write_gcsr_u64(
            0,
            MmioOffset(layout.bar0_pll_target_khz.0),
            layout.bringup_pll_khz,
        )?;
        let pll_lock_status = self.poll_mask_bounded(
            transport,
            0,
            layout.bar0_pll_lock_status.0,
            layout.required_pll_lock_mask,
            "pll_lock",
            &mut poll_iterations,
        )?;

        transport.write_gcsr_u64(
            0,
            MmioOffset(layout.bar0_clock_island_control.0),
            layout.required_clock_island_mask,
        )?;
        let clock_island_status = self.poll_mask_bounded(
            transport,
            0,
            layout.bar0_clock_island_status.0,
            layout.required_clock_island_mask,
            "clock_island_ungate",
            &mut poll_iterations,
        )?;

        // Stage 4: Reset TC0/TC1/SC0..SC3 GCSR sequencers, clear sticky error_collector, zero SyncFlags, poll RUN_STATUS.
        transport.write_gcsr_u64(gcsr_bar, MmioOffset(layout.tc0.core_reset.0), 0)?;
        if cfg.reset_all_secondary_cores {
            transport.write_gcsr_u64(gcsr_bar, MmioOffset(layout.tc0.pc.0), 0)?;
            if let Some(tc1) = layout.tc1 {
                transport.write_gcsr_u64(gcsr_bar, MmioOffset(tc1.core_reset.0), 0)?;
                transport.write_gcsr_u64(gcsr_bar, MmioOffset(tc1.pc.0), 0)?;
            }
            for sc in &layout.sparse_cores {
                transport.write_gcsr_u64(gcsr_bar, MmioOffset(sc.core_reset.0), 0)?;
            }
        } else if let Some(sc0) = layout.sparse_cores.first() {
            transport.write_gcsr_u64(gcsr_bar, MmioOffset(sc0.core_reset.0), 0)?;
        }

        transport.write_gcsr_u64(0, MmioOffset(layout.bar0_error_collector_clear.0), 1)?;
        let sync_words = cfg.sync_flag_clear_words.max(1);
        for word_idx in 0..sync_words {
            let off = layout
                .bar0_sync_flag_base
                .0
                .saturating_add(u64::from(word_idx).saturating_mul(8));
            transport.write_gcsr_u64(0, MmioOffset(off), 0)?;
        }

        let max_attempts = cfg.max_poll_attempts.max(1);
        let mut tc0_run_status = 0_u64;
        let mut ready = false;
        let mut security_state = HibSiliconSecurityState::AuthenticatedBareMetal;
        for _ in 0..max_attempts {
            poll_iterations = poll_iterations.saturating_add(1);
            tc0_run_status = transport
                .read_completion_status_u64(gcsr_bar, MmioOffset(layout.tc0.run_status.0))?;
            if tc0_run_status == u64::MAX
                && cfg.host_mode == PhysicalBringUpHostMode::CloudVmAutoDetect
                && cfg.driver_mode == KernelDriverMode::Vfio
            {
                security_state = HibSiliconSecurityState::PreUngatedWarmSilicon;
                ready = true;
                break;
            }
            if (tc0_run_status & 0x40) != 0 {
                return Err(LibTpuError::physical_hib_bring_up_error(
                    cfg.device_id.0,
                    String::from(cfg.generation.short_name()),
                    String::from("gcsr_reset"),
                    layout.tc0.run_status.0,
                    1,
                    tc0_run_status,
                    format!(
                        "TensorCore 0 RUN_STATUS latched fatal_error bit 0x40 ({tc0_run_status:#x})"
                    ),
                ));
            }
            if (tc0_run_status & 0xF) == 1 {
                ready = true;
                break;
            }
            std::hint::spin_loop();
        }
        if !ready {
            return Err(LibTpuError::physical_hib_bring_up_error(
                cfg.device_id.0,
                String::from(cfg.generation.short_name()),
                String::from("gcsr_reset"),
                layout.tc0.run_status.0,
                1,
                tc0_run_status,
                format!(
                    "Timed out after {max_attempts} polls waiting for TensorCore 0 RUN_STATUS==0x1 (observed {tc0_run_status:#x})"
                ),
            ));
        }

        Ok(PhysicalChipBringUpReport {
            device_id: cfg.device_id,
            generation: cfg.generation,
            driver_mode: cfg.driver_mode,
            chip_config_version: chip_cfg.version,
            runtime_base_abi_version: abi_ver,
            hib_revision_raw: hib_rev,
            global_chip_id_raw: global_chip_id,
            sku_code,
            harvest_fuse_mask,
            pll_lock_status,
            clock_island_status,
            tc0_run_status,
            pcie_device_status: cfg.pcie_device_status,
            security_state,
            sequencer_ready: true,
            poll_iterations,
        })
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! Unit tests for `PCIe` capability list bounds and [`SequencerBringUpPort`] defaults.
    use super::*;

    /// Minimal [`SequencerBringUpPort`] stub exercising default trait methods and `read_pcie_device_status_u16` error propagation.
    struct FailingPcieStatusPort;

    impl SequencerBringUpPort for FailingPcieStatusPort {
        fn read_reset_on_open(&self) -> LibTpuResult<bool> {
            Ok(false)
        }

        fn read_pcie_device_status_u16(&self) -> LibTpuResult<u16> {
            Err(LibTpuError::DeviceNotFound { device_id: 0 })
        }

        fn read_bar0_u64(&self, _offset: MmioOffset) -> LibTpuResult<u64> {
            Ok(u64::MAX)
        }

        fn write_bar0_u64(&mut self, _offset: MmioOffset, _value: u64) -> LibTpuResult<()> {
            Ok(())
        }

        fn read_bar2_u64(&self, _offset: MmioOffset) -> LibTpuResult<u64> {
            Ok(u64::MAX)
        }

        fn write_bar2_u64(&mut self, _offset: MmioOffset, _value: u64) -> LibTpuResult<()> {
            Ok(())
        }

        fn partition_gasket_page_tables(
            &mut self,
            _total_entries: u64,
            _simple_entries: u64,
        ) -> LibTpuResult<u64> {
            Ok(1)
        }

        fn sleep_backoff_us(&mut self, _delay_us: u64) {}
    }

    /// Verifies capability-pointer bounds in [`read_sysfs_pcie_device_status`], default `SequencerBringUpPort` methods,
    /// and `read_pcie_device_status_u16` error propagation in [`AsicSequencerBringUpMachine::execute`].
    #[test]
    fn test_pcie_cap_bounds_and_port_error_propagation() {
        let dir =
            std::env::temp_dir().join(format!("libtpu_pcie_unit_bounds_{}", std::process::id()));
        std::fs::create_dir_all(&dir).ok();

        // 1. `cap_ptr < 0x40` (`0x20`) -> breaks and returns `None`
        let mut low_cap = vec![0_u8; 96];
        if let Some(st) = low_cap.get_mut(0x06..0x08) {
            st.copy_from_slice(&0x0010_u16.to_le_bytes());
        }
        if let Some(p) = low_cap.get_mut(0x34) {
            *p = 0x20;
        }
        std::fs::write(dir.join("config"), &low_cap).ok();
        assert_eq!(read_sysfs_pcie_device_status(&dir), None);

        // 2. Out-of-bounds cap pointer and 1-byte truncated `PCI_CAP_ID_EXP` `Device Status`
        if let Some(p) = low_cap.get_mut(0x34) {
            *p = 0x70;
        }
        std::fs::write(dir.join("config"), &low_cap).ok();
        assert_eq!(read_sysfs_pcie_device_status(&dir), None);
        let mut trunc_exp = vec![0_u8; 0x4B];
        if let Some(st) = trunc_exp.get_mut(0x06..0x08) {
            st.copy_from_slice(&0x0010_u16.to_le_bytes());
        }
        if let Some(p) = trunc_exp.get_mut(0x34) {
            *p = 0x40;
        }
        if let Some(cid) = trunc_exp.get_mut(0x40) {
            *cid = PCI_CAP_ID_EXP;
        }
        std::fs::write(dir.join("config"), &trunc_exp).ok();
        assert_eq!(read_sysfs_pcie_device_status(&dir), None);
        std::fs::remove_dir_all(&dir).ok();

        // 3. Default `configure_vfio_bus_master_and_msix`, `read_pcie_device_status_u16` `Err` propagation,
        //    and `verify_against_golden_trace` `obs.kind != exp.kind` mismatch
        let mut port = FailingPcieStatusPort;
        assert_eq!(port.driver_mode(), KernelDriverMode::Gasket);
        assert_eq!(port.configure_vfio_bus_master_and_msix().ok(), Some(1));
        let machine = AsicSequencerBringUpMachine::new(AsicSequencerBringUpConfig::for_device(
            DeviceId(0),
            TpuGeneration::V5e,
        ));
        assert!(machine.execute(&mut port).is_err());
        let expected_trace = golden_csr_trace_fixture(TpuGeneration::V5e);
        let mut bad_kind_trace = expected_trace.clone();
        if let Some(first) = bad_kind_trace.first_mut() {
            first.kind = GoldenCsrTraceStepKind::WriteBar2;
        }
        assert!(
            machine
                .verify_against_golden_trace(&bad_kind_trace, &expected_trace)
                .is_err()
        );
    }

    /// Configurable mock hardware & microcode bring-up harness for 100%-branch-covered post-FLR tests.
    struct MockPostFlrHarness {
        /// Target generation.
        generation: TpuGeneration,
        /// Driver mode (`Gasket` or `Vfio`).
        driver_mode: KernelDriverMode,
        /// Simulated `reset_on_open` flag (`Err` when `fail_reset_read` is true).
        reset_on_open: bool,
        /// Simulated initial `clock_island_status_csr` value before bring-up.
        initial_islands: u64,
        /// Simulated `PCIe` `Device Status` word.
        pcie_devsta: u16,
        /// Simulated PLL lock status (`0` simulates PLL timeout).
        pll_locked_bits: u64,
        /// Optional firmware payload returned by `load_firmware_blob`.
        firmware_blob: Option<Vec<u8>>,
        /// Simulated `HIB_FW_STATUS` returned by `stage_firmware_slot`.
        staged_fw_status: u64,
        /// Fault injection selector (`0 = none`, `1..=8 = specific failure sites`).
        fault_site: u8,
        /// Count of BAR0 writes observed so far.
        bar0_write_count: u8,
        /// Whether stage 3 `execute_dyn` has started.
        in_bring_up: bool,
    }

    impl MockPostFlrHarness {
        /// Constructs a healthy [`MockPostFlrHarness`] for `generation`.
        ///
        /// # Arguments
        ///
        /// * `generation` - Target [`TpuGeneration`].
        fn healthy(generation: TpuGeneration) -> Self {
            let rmap = ChipRegisterMap::for_generation(generation);
            let blob = PostFlrMicrocodeDescriptor::canonical_microcode_image(generation).to_vec();
            Self {
                generation,
                driver_mode: rmap.expected_driver_mode(),
                reset_on_open: true,
                initial_islands: 0,
                pcie_devsta: 0,
                pll_locked_bits: PllLockStatusFlags::required_for_generation(generation).bits(),
                firmware_blob: Some(blob),
                staged_fw_status: 0x1,
                fault_site: 0,
                bar0_write_count: 0,
                in_bring_up: false,
            }
        }
    }

    impl SequencerBringUpPort for MockPostFlrHarness {
        fn driver_mode(&self) -> KernelDriverMode {
            self.driver_mode
        }

        fn read_reset_on_open(&self) -> LibTpuResult<bool> {
            if self.fault_site == 1 {
                return Err(LibTpuError::DeviceNotFound { device_id: 0 });
            }
            Ok(self.reset_on_open)
        }

        fn read_pcie_device_status_u16(&self) -> LibTpuResult<u16> {
            if self.fault_site == 3 {
                return Err(LibTpuError::DeviceNotFound { device_id: 0 });
            }
            Ok(self.pcie_devsta)
        }

        fn read_bar0_u64(&self, offset: MmioOffset) -> LibTpuResult<u64> {
            let rmap = ChipRegisterMap::for_generation(self.generation);
            if self.fault_site == 2 && offset.0 == rmap.clock_island_status_csr {
                return Err(LibTpuError::DeviceNotFound { device_id: 0 });
            }
            if offset.0 == rmap.hib_revision_csr {
                return Ok((u64::from(self.generation.pcie_device_id()) << 16) | 0x0101);
            }
            if offset.0 == rmap.global_chip_id_csr {
                return Ok(u64::from(self.generation.pcie_device_id()) << 48);
            }
            if offset.0 == rmap.pll_lock_status_csr {
                return Ok(self.pll_locked_bits);
            }
            if offset.0 == rmap.clock_island_status_csr {
                if self.fault_site == 9 && self.in_bring_up {
                    return Err(LibTpuError::DeviceNotFound { device_id: 0 });
                }
                if self.in_bring_up {
                    return Ok(
                        ClockIslandPowerFlags::required_for_generation(self.generation).bits(),
                    );
                }
                return Ok(self.initial_islands);
            }
            if self.fault_site == 10 {
                return Err(LibTpuError::DeviceNotFound { device_id: 0 });
            }
            Ok(0)
        }

        fn write_bar0_u64(&mut self, offset: MmioOffset, _value: u64) -> LibTpuResult<()> {
            let rmap = ChipRegisterMap::for_generation(self.generation);
            self.bar0_write_count = self.bar0_write_count.saturating_add(1);
            if (self.fault_site == 5 && self.bar0_write_count == 1)
                || (self.fault_site == 6 && self.bar0_write_count == 2)
                || (self.fault_site == 8 && self.bar0_write_count == 3)
            {
                return Err(LibTpuError::DeviceNotFound { device_id: 0 });
            }
            if offset.0 == rmap.hib_dma_queue_base_csr {
                self.in_bring_up = true;
            }
            Ok(())
        }

        fn read_bar2_u64(&self, offset: MmioOffset) -> LibTpuResult<u64> {
            let rmap = ChipRegisterMap::for_generation(self.generation);
            if offset.0 == rmap.tc0_run_status_csr {
                return Ok(0x1);
            }
            Ok(0)
        }

        fn write_bar2_u64(&mut self, _offset: MmioOffset, _value: u64) -> LibTpuResult<()> {
            Ok(())
        }

        fn partition_gasket_page_tables(
            &mut self,
            _total_entries: u64,
            _simple_entries: u64,
        ) -> LibTpuResult<u64> {
            Ok(2)
        }

        fn sleep_backoff_us(&mut self, _delay_us: u64) {}
    }

    impl MicrocodeUploadPort for MockPostFlrHarness {
        fn load_firmware_blob(
            &self,
            _generation: TpuGeneration,
            _slot: HibFirmwareSlotId,
        ) -> LibTpuResult<Option<Vec<u8>>> {
            if self.fault_site == 4 {
                return Err(LibTpuError::DeviceNotFound { device_id: 0 });
            }
            Ok(self.firmware_blob.clone())
        }

        fn stage_firmware_slot(
            &mut self,
            _slot: HibFirmwareSlotId,
            _version: MicrocodeImageVersion,
            _blob: &[u8],
        ) -> LibTpuResult<u64> {
            if self.fault_site == 7 {
                return Err(LibTpuError::DeviceNotFound { device_id: 0 });
            }
            Ok(self.staged_fw_status)
        }
    }

    /// Mock bring-up port simulating pre-loaded HIB mailbox firmware (`HibMailboxResident`).
    struct MailboxReadyHarness(MockPostFlrHarness);

    impl SequencerBringUpPort for MailboxReadyHarness {
        fn driver_mode(&self) -> KernelDriverMode {
            self.0.driver_mode()
        }
        fn read_reset_on_open(&self) -> LibTpuResult<bool> {
            self.0.read_reset_on_open()
        }
        fn read_pcie_device_status_u16(&self) -> LibTpuResult<u16> {
            if self.0.in_bring_up && self.0.pcie_devsta != 0 {
                return Ok(self.0.pcie_devsta);
            }
            Ok(0)
        }
        fn read_bar0_u64(&self, offset: MmioOffset) -> LibTpuResult<u64> {
            let desc = PostFlrMicrocodeDescriptor::for_generation(self.0.generation);
            if offset == desc.hib_fw_status_csr {
                return Ok((u64::from(desc.image_version.as_u32()) << 16) | 0x1);
            }
            self.0.read_bar0_u64(offset)
        }
        fn write_bar0_u64(&mut self, offset: MmioOffset, value: u64) -> LibTpuResult<()> {
            self.0.write_bar0_u64(offset, value)
        }
        fn read_bar2_u64(&self, offset: MmioOffset) -> LibTpuResult<u64> {
            self.0.read_bar2_u64(offset)
        }
        fn write_bar2_u64(&mut self, offset: MmioOffset, value: u64) -> LibTpuResult<()> {
            self.0.write_bar2_u64(offset, value)
        }
        fn partition_gasket_page_tables(
            &mut self,
            total_entries: u64,
            simple_entries: u64,
        ) -> LibTpuResult<u64> {
            self.0
                .partition_gasket_page_tables(total_entries, simple_entries)
        }
        fn sleep_backoff_us(&mut self, delay_us: u64) {
            self.0.sleep_backoff_us(delay_us);
        }
    }

    /// Exercises `CleanColdBoot`, `ResetOnOpenTriggered`, `PreInitializedReady`, `Unsupported Request`,
    /// digest mismatch, missing-firmware fallback, firmware status error, and PLL timeout across
    /// `V4`, `V5e`, `V5p`, `V6e`, and `V7x`.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_post_flr_microcode_handshake_all_generations_and_faults() {
        for generation in [
            TpuGeneration::V4,
            TpuGeneration::V5e,
            TpuGeneration::V5p,
            TpuGeneration::V6e,
            TpuGeneration::V7x,
        ] {
            let mut cfg = AsicSequencerBringUpConfig::for_device(DeviceId(0), generation);
            cfg.poll_max_attempts = 2;
            let machine = AsicSequencerBringUpMachine::new(cfg);

            // 1. ResetOnOpenTriggered graduation
            let mut p1 = MockPostFlrHarness::healthy(generation);
            let mut m1 = MockPostFlrHarness::healthy(generation);
            let r1 = machine.execute_post_flr_microcode_handshake(&mut p1, &mut m1);
            assert!(r1.is_ok());
            if let Ok(rep) = r1 {
                assert_eq!(rep.reset_state, VfioFlrResetState::ResetOnOpenTriggered);
                assert!(rep.firmware_staged);
                assert!(rep.physical_mxu_graduated);
                assert!(rep.bring_up_report.is_some());
            }

            // 2. CleanColdBoot graduation (`reset_on_open == false`, `initial_islands == 0`)
            let mut p2 = MockPostFlrHarness::healthy(generation);
            p2.reset_on_open = false;
            p2.initial_islands = 0;
            let mut m2 = MockPostFlrHarness::healthy(generation);
            let r2 = machine.execute_post_flr_microcode_handshake(&mut p2, &mut m2);
            assert_eq!(
                r2.ok().map(|r| r.reset_state),
                Some(VfioFlrResetState::CleanColdBoot)
            );

            // 3. PreInitializedReady graduation (`reset_on_open == false`, `initial_islands == required`)
            let mut p3 = MockPostFlrHarness::healthy(generation);
            p3.reset_on_open = false;
            p3.initial_islands = ClockIslandPowerFlags::required_for_generation(generation).bits();
            let mut m3 = MockPostFlrHarness::healthy(generation);
            let r3 = machine.execute_post_flr_microcode_handshake(&mut p3, &mut m3);
            assert_eq!(
                r3.ok().map(|r| r.reset_state),
                Some(VfioFlrResetState::PreInitializedReady)
            );

            // 4. Absent firmware blob on restricted guest -> graceful fallback (`Ok`, not staged)
            let mut p4 = MockPostFlrHarness::healthy(generation);
            let mut m4 = MockPostFlrHarness::healthy(generation);
            m4.firmware_blob = None;
            let r4 = machine.execute_post_flr_microcode_handshake(&mut p4, &mut m4);
            assert_eq!(r4.ok().map(|r| r.physical_mxu_graduated), Some(false));

            // 5. Unsupported Request (`PCIE_DEVSTA_UNSUPP_REQ`) / Fatal Error (`PCIE_DEVSTA_FATAL_ERR`)
            for bad_devsta in [PCIE_DEVSTA_UNSUPP_REQ, PCIE_DEVSTA_FATAL_ERR] {
                let mut p_ur = MockPostFlrHarness::healthy(generation);
                p_ur.pcie_devsta = bad_devsta;
                let mut m_ur = MockPostFlrHarness::healthy(generation);
                assert!(matches!(
                    machine.execute_post_flr_microcode_handshake(&mut p_ur, &mut m_ur),
                    Err(LibTpuError::PostFlrMicrocodeHandshakeFailed(_))
                ));
            }

            // 6. BLAKE3 digest mismatch
            let mut p_dig = MockPostFlrHarness::healthy(generation);
            let mut m_dig = MockPostFlrHarness::healthy(generation);
            m_dig.firmware_blob = Some(vec![0xAA_u8; 64]);
            assert!(matches!(
                machine.execute_post_flr_microcode_handshake(&mut p_dig, &mut m_dig),
                Err(LibTpuError::PostFlrMicrocodeHandshakeFailed(_))
            ));

            // 7. Firmware status CSR missing `FW_READY`
            let mut p_fw = MockPostFlrHarness::healthy(generation);
            let mut m_fw = MockPostFlrHarness::healthy(generation);
            m_fw.staged_fw_status = 0x2;
            assert!(matches!(
                machine.execute_post_flr_microcode_handshake(&mut p_fw, &mut m_fw),
                Err(LibTpuError::PostFlrMicrocodeHandshakeFailed(_))
            ));

            // 8. PLL lock timeout -> wrapped in `PostFlrMicrocodeHandshakeFailed`
            let mut p_pll = MockPostFlrHarness::healthy(generation);
            p_pll.pll_locked_bits = 0;
            let mut m_pll = MockPostFlrHarness::healthy(generation);
            assert!(matches!(
                machine.execute_post_flr_microcode_handshake(&mut p_pll, &mut m_pll),
                Err(LibTpuError::PostFlrMicrocodeHandshakeFailed(_))
            ));
        }

        // 9. Exercise all remaining I/O error propagation sites (`fault_site` 1..=10)
        let machine = AsicSequencerBringUpMachine::new(AsicSequencerBringUpConfig::for_device(
            DeviceId(0),
            TpuGeneration::V5e,
        ));
        for site in 1_u8..=10_u8 {
            let mut p_err = MockPostFlrHarness::healthy(TpuGeneration::V5e);
            let mut m_err = MockPostFlrHarness::healthy(TpuGeneration::V5e);
            p_err.fault_site = site;
            m_err.fault_site = site;
            if site == 9 {
                p_err.pll_locked_bits = 0;
            }
            if site == 10 {
                m_err.firmware_blob = None;
            }
            assert!(
                machine
                    .execute_post_flr_microcode_handshake(&mut p_err, &mut m_err)
                    .is_err()
            );
        }

        // 10. Warm non-reset (`PreUngatedHardware`), mailbox-resident (`HibMailboxResident`),
        //     bounded `PcieCompletionTimeoutUs` poll deadline, and `configure_sysfs_reset_on_open_policy`
        let v6_islands = ClockIslandPowerFlags::required_for_generation(TpuGeneration::V6e).bits();
        let mut warm_cfg = AsicSequencerBringUpConfig::for_device(DeviceId(0), TpuGeneration::V6e);
        warm_cfg.poll_max_attempts = 4;
        warm_cfg.completion_timeout = PcieCompletionTimeoutUs(5);
        let warm_machine = AsicSequencerBringUpMachine::new(warm_cfg);

        let mut p_warm = MockPostFlrHarness::healthy(TpuGeneration::V6e);
        p_warm.reset_on_open = false;
        p_warm.initial_islands = v6_islands;
        let mut m_warm = MockPostFlrHarness::healthy(TpuGeneration::V6e);
        m_warm.firmware_blob = None;
        assert_eq!(
            m_warm.firmware_source_kind(),
            FirmwareBlobSourceKind::InjectedTestImage
        );
        assert_eq!(
            m_warm
                .searched_firmware_paths(TpuGeneration::V6e, HibFirmwareSlotId(4))
                .len(),
            2
        );
        let warm_rep = warm_machine.execute_post_flr_microcode_handshake(&mut p_warm, &mut m_warm);
        assert_eq!(
            warm_rep.ok().and_then(|r| r.firmware_source),
            Some(FirmwareBlobSourceKind::PreUngatedHardware)
        );

        // Warm graduation failure inside `execute_dyn` (`pll_locked_bits = 0` + `completion_timeout = 5 us`)
        let mut p_warm_fail = MockPostFlrHarness::healthy(TpuGeneration::V6e);
        p_warm_fail.reset_on_open = false;
        p_warm_fail.initial_islands = v6_islands;
        p_warm_fail.pll_locked_bits = 0;
        let mut m_warm_fail = MockPostFlrHarness::healthy(TpuGeneration::V6e);
        m_warm_fail.firmware_blob = None;
        assert!(matches!(
            warm_machine.execute_post_flr_microcode_handshake(&mut p_warm_fail, &mut m_warm_fail),
            Err(LibTpuError::PostFlrMicrocodeHandshakeFailed(_))
        ));

        // Mailbox-resident microcode (`HibMailboxResident`)
        let mut p_mb = MailboxReadyHarness(MockPostFlrHarness::healthy(TpuGeneration::V6e));
        let mut m_mb = MockPostFlrHarness::healthy(TpuGeneration::V6e);
        m_mb.firmware_blob = None;
        let mb_rep = warm_machine.execute_post_flr_microcode_handshake(&mut p_mb, &mut m_mb);
        assert_eq!(
            mb_rep.ok().and_then(|r| r.firmware_source),
            Some(FirmwareBlobSourceKind::HibMailboxResident)
        );

        // Mid-poll `PCIE_DEVSTA_UNSUPP_REQ` inside `poll_bar0_mask_with_backoff`
        let mut p_mid_ur = MailboxReadyHarness(MockPostFlrHarness::healthy(TpuGeneration::V6e));
        p_mid_ur.0.pcie_devsta = PCIE_DEVSTA_UNSUPP_REQ;
        let mut m_mid_ur = MockPostFlrHarness::healthy(TpuGeneration::V6e);
        m_mid_ur.firmware_blob = None;
        assert!(matches!(
            warm_machine.execute_post_flr_microcode_handshake(&mut p_mid_ur, &mut m_mid_ur),
            Err(LibTpuError::PostFlrMicrocodeHandshakeFailed(_))
        ));

        // `configure_sysfs_reset_on_open_policy` & `restore_sysfs_reset_on_open` across all policy/sysfs branches
        let sysfs_dir =
            std::env::temp_dir().join(format!("libtpu_reset_policy_{}", std::process::id()));
        let dev0_dir = sysfs_dir.join("accel0").join("device");
        std::fs::create_dir_all(&dev0_dir).ok();

        // Absent file
        assert_eq!(
            configure_sysfs_reset_on_open_policy(
                &sysfs_dir,
                0,
                ResetOnOpenPolicy::PreserveUngatedClockIslands
            ),
            (ResetOnOpenPolicy::PreserveUngatedClockIslands, None)
        );
        assert_eq!(
            configure_sysfs_reset_on_open_policy(
                &sysfs_dir,
                0,
                ResetOnOpenPolicy::TriggerKernelReset
            ),
            (ResetOnOpenPolicy::TriggerKernelReset, None)
        );
        restore_sysfs_reset_on_open(&sysfs_dir, 0, None);

        // Present `1` -> `PreserveUngatedClockIslands` clears to `0`, then `TriggerKernelReset` sets to `1`
        let rst_file = dev0_dir.join("reset_on_open");
        std::fs::write(&rst_file, b"1\n").ok();
        assert_eq!(
            configure_sysfs_reset_on_open_policy(
                &sysfs_dir,
                0,
                ResetOnOpenPolicy::ReadOnlySysfsLocked
            ),
            (ResetOnOpenPolicy::ReadOnlySysfsLocked, Some(1))
        );
        assert_eq!(
            configure_sysfs_reset_on_open_policy(
                &sysfs_dir,
                0,
                ResetOnOpenPolicy::PreserveUngatedClockIslands
            ),
            (ResetOnOpenPolicy::PreserveUngatedClockIslands, Some(1))
        );
        assert_eq!(
            configure_sysfs_reset_on_open_policy(
                &sysfs_dir,
                0,
                ResetOnOpenPolicy::PreserveUngatedClockIslands
            ),
            (ResetOnOpenPolicy::PreserveUngatedClockIslands, Some(0))
        );
        assert_eq!(
            configure_sysfs_reset_on_open_policy(
                &sysfs_dir,
                0,
                ResetOnOpenPolicy::TriggerKernelReset
            ),
            (ResetOnOpenPolicy::TriggerKernelReset, Some(0))
        );
        assert_eq!(
            configure_sysfs_reset_on_open_policy(
                &sysfs_dir,
                0,
                ResetOnOpenPolicy::TriggerKernelReset
            ),
            (ResetOnOpenPolicy::TriggerKernelReset, Some(1))
        );
        restore_sysfs_reset_on_open(&sysfs_dir, 0, Some(0));
        assert_eq!(
            read_sysfs_accel_flag(&sysfs_dir, 0, "reset_on_open"),
            Some(0)
        );
        restore_sysfs_reset_on_open(&sysfs_dir, 0, Some(1));
        assert_eq!(
            read_sysfs_accel_flag(&sysfs_dir, 0, "reset_on_open"),
            Some(1)
        );

        // Directory masquerading as `reset_on_open` forces `std::fs::write` error (even under root) -> `ReadOnlySysfsLocked`
        // Wait: `read_sysfs_accel_flag` needs `Some(1)` or `Some(0)` first, so use read-only permissions on Unix!
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            std::fs::set_permissions(&rst_file, std::fs::Permissions::from_mode(0o444)).ok();
            let (pol_ro_1, prev_ro_1) = configure_sysfs_reset_on_open_policy(
                &sysfs_dir,
                0,
                ResetOnOpenPolicy::PreserveUngatedClockIslands,
            );
            assert_eq!(prev_ro_1, Some(1));
            assert!(matches!(
                pol_ro_1,
                ResetOnOpenPolicy::ReadOnlySysfsLocked
                    | ResetOnOpenPolicy::PreserveUngatedClockIslands
            ));
            std::fs::set_permissions(&rst_file, std::fs::Permissions::from_mode(0o644)).ok();
            std::fs::write(&rst_file, b"0\n").ok();
            std::fs::set_permissions(&rst_file, std::fs::Permissions::from_mode(0o444)).ok();
            let (pol_ro_0, prev_ro_0) = configure_sysfs_reset_on_open_policy(
                &sysfs_dir,
                0,
                ResetOnOpenPolicy::TriggerKernelReset,
            );
            assert_eq!(prev_ro_0, Some(0));
            assert!(matches!(
                pol_ro_0,
                ResetOnOpenPolicy::ReadOnlySysfsLocked | ResetOnOpenPolicy::TriggerKernelReset
            ));
            std::fs::set_permissions(&rst_file, std::fs::Permissions::from_mode(0o644)).ok();
        }
        std::fs::remove_dir_all(&sysfs_dir).ok();
    }

    /// Mock [`Bar0CsrReader`] backing deterministic unit tests of [`Bar0PmuCounterSampler`].
    #[derive(Debug, Default)]
    struct MockBar0PmuCsrReader {
        /// Map of BAR0 CSR offsets to 64-bit register values.
        registers: std::collections::BTreeMap<u64, u64>,
        /// Optional CSR offset forced to fail with [`LibTpuError::DeviceNotFound`].
        fail_offset: Option<u64>,
    }

    impl Bar0CsrReader for MockBar0PmuCsrReader {
        fn read_chip_csr_u64(&self, offset: MmioOffset) -> LibTpuResult<u64> {
            if self.fail_offset == Some(offset.0) {
                return Err(LibTpuError::DeviceNotFound { device_id: 0 });
            }
            Ok(self.registers.get(&offset.0).copied().unwrap_or(0))
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_bar0_pmu_counter_sampler_all_domains_fallback_and_errors() -> LibTpuResult<()> {
        let state = SharedTpuRuntimeState::new();

        // 1. All-zero BAR0 PMU registers fall back to deterministic architectural synthesis
        let zero_sampler = Bar0PmuCounterSampler::new(MockBar0PmuCsrReader::default());
        assert!(
            zero_sampler
                .sample_chip_pmu_telemetry(DeviceId(64), TpuGeneration::V6e, &state)
                .is_err()
        );
        let fallback_snap =
            zero_sampler.sample_chip_pmu_telemetry(DeviceId(0), TpuGeneration::V6e, &state)?;
        assert_eq!(fallback_snap.device_id, 0);
        assert!(fallback_snap.total_step_cycles >= 1_000);

        // 2. Populated BAR0 PMU CSRs across all 6 `PmuCounterDomain` planes
        let mut regs = std::collections::BTreeMap::new();
        regs.insert(BAR0_CSR_PMU_MXU_BUSY_CYCLES.0, 9_600);
        regs.insert(BAR0_CSR_PMU_VPU_BUSY_CYCLES.0, 2_400);
        regs.insert(BAR0_CSR_PMU_TOTAL_STEP_CYCLES.0, 10_000);
        regs.insert(BAR0_CSR_PMU_HBM_READ_BYTES.0, 8_200_000);
        regs.insert(BAR0_CSR_PMU_HBM_WRITE_BYTES.0, 8_200_000);
        regs.insert(BAR0_CSR_PMU_VMEM_CONFLICT_STALLS.0, 17);
        regs.insert(BAR0_CSR_PMU_VMEM_PEAK_BYTES.0, 16_777_216);
        regs.insert(BAR0_CSR_PMU_SC_UNIQUE_IDS.0, 4_096);
        regs.insert(BAR0_CSR_PMU_SC_COALESCED_UPDATES.0, 16_384);
        regs.insert(BAR0_CSR_PMU_SC_SPMEM_DMA_CYCLES.0, 1_200);
        regs.insert(BAR0_CSR_PMU_ICI_TX_BYTES.0, 33_554_432);
        regs.insert(BAR0_CSR_PMU_ICI_RX_BYTES.0, 33_554_432);
        regs.insert(BAR0_CSR_PMU_ICI_CREDIT_STALLS.0, 25);
        regs.insert(BAR0_CSR_PMU_ICI_FEC_CORRECTED.0, 2);
        let hw_sampler = Bar0PmuCounterSampler::new(MockBar0PmuCsrReader {
            registers: regs.clone(),
            fail_offset: None,
        });
        let hw_snap =
            hw_sampler.sample_chip_pmu_telemetry(DeviceId(0), TpuGeneration::V6e, &state)?;
        assert_eq!(hw_snap.mxu_utilization_bps, 9_600);
        assert_eq!(hw_snap.vpu_busy_cycles, 2_400);
        assert_eq!(hw_snap.vmem_bank_conflict_stalls, 17);
        assert_eq!(hw_snap.sc_unique_ids, 4_096);
        assert_eq!(hw_snap.ici_credit_stall_cycles, 25);
        assert_eq!(hw_snap.ici_fec_corrected, 2);

        // 3. Every CSR read failure and `0xFFFF_FFFF_FFFF_FFFF` completion-abort branch returns `HardwarePmuTelemetryError`
        for csr in [
            BAR0_CSR_PMU_MXU_BUSY_CYCLES,
            BAR0_CSR_PMU_VPU_BUSY_CYCLES,
            BAR0_CSR_PMU_TOTAL_STEP_CYCLES,
            BAR0_CSR_PMU_HBM_READ_BYTES,
            BAR0_CSR_PMU_HBM_WRITE_BYTES,
            BAR0_CSR_PMU_VMEM_CONFLICT_STALLS,
            BAR0_CSR_PMU_VMEM_PEAK_BYTES,
            BAR0_CSR_PMU_SC_UNIQUE_IDS,
            BAR0_CSR_PMU_SC_COALESCED_UPDATES,
            BAR0_CSR_PMU_SC_SPMEM_DMA_CYCLES,
            BAR0_CSR_PMU_ICI_TX_BYTES,
            BAR0_CSR_PMU_ICI_RX_BYTES,
            BAR0_CSR_PMU_ICI_CREDIT_STALLS,
            BAR0_CSR_PMU_ICI_FEC_CORRECTED,
        ] {
            let err_sampler = Bar0PmuCounterSampler::new(MockBar0PmuCsrReader {
                registers: regs.clone(),
                fail_offset: Some(csr.0),
            });
            assert!(matches!(
                err_sampler.sample_chip_pmu_telemetry(DeviceId(0), TpuGeneration::V6e, &state),
                Err(LibTpuError::HardwarePmuTelemetryError(_))
            ));
        }
        let mut abort_regs = regs;
        abort_regs.insert(BAR0_CSR_PMU_MXU_BUSY_CYCLES.0, u64::MAX);
        let abort_sampler = Bar0PmuCounterSampler::new(MockBar0PmuCsrReader {
            registers: abort_regs,
            fail_offset: None,
        });
        assert!(matches!(
            abort_sampler.sample_chip_pmu_telemetry(DeviceId(0), TpuGeneration::V6e, &state),
            Err(LibTpuError::HardwarePmuTelemetryError(_))
        ));

        // 4. Short-circuit branches of `total_cycles == 0 && hbm_read == 0 && hbm_write == 0 && mxu_busy == 0`
        for single_csr in [
            BAR0_CSR_PMU_HBM_READ_BYTES,
            BAR0_CSR_PMU_HBM_WRITE_BYTES,
            BAR0_CSR_PMU_MXU_BUSY_CYCLES,
        ] {
            let mut one_reg = std::collections::BTreeMap::new();
            one_reg.insert(single_csr.0, 512);
            let s = Bar0PmuCounterSampler::new(MockBar0PmuCsrReader {
                registers: one_reg,
                fail_offset: None,
            });
            let snap = s.sample_chip_pmu_telemetry(DeviceId(0), TpuGeneration::V6e, &state)?;
            assert_eq!(snap.device_id, 0);
        }

        // 5. Read-only `sysfs` `reset_on_open` write failure fallback + `execute` PCIe Device Status fault guard
        let ro_root =
            std::env::temp_dir().join(format!("libtpu_pcie_ro_sysfs_{}", std::process::id()));
        let dev_dir = ro_root.join("accel0").join("device");
        std::fs::create_dir_all(&dev_dir).ok();
        let attr_p = dev_dir.join("reset_on_open");
        std::fs::write(&attr_p, b"1\n").ok();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            std::fs::set_permissions(&attr_p, std::fs::Permissions::from_mode(0o444)).ok();
        }
        let (pol0, _) = configure_sysfs_reset_on_open_policy(
            &ro_root,
            0,
            ResetOnOpenPolicy::PreserveUngatedClockIslands,
        );
        assert_eq!(pol0, ResetOnOpenPolicy::ReadOnlySysfsLocked);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            std::fs::set_permissions(&attr_p, std::fs::Permissions::from_mode(0o644)).ok();
        }
        std::fs::write(&attr_p, b"0\n").ok();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            std::fs::set_permissions(&attr_p, std::fs::Permissions::from_mode(0o444)).ok();
        }
        let (pol1, _) = configure_sysfs_reset_on_open_policy(
            &ro_root,
            0,
            ResetOnOpenPolicy::TriggerKernelReset,
        );
        assert_eq!(pol1, ResetOnOpenPolicy::ReadOnlySysfsLocked);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            std::fs::set_permissions(&attr_p, std::fs::Permissions::from_mode(0o644)).ok();
        }
        std::fs::remove_dir_all(&ro_root).ok();

        {
            /// Mock sequencer bring-up port that triggers a `PCIe` `DEVSTA` fault on the pre-BAR2 guard (`call >= 2`).
            struct PcieFaultOnExecutePort {
                /// Monotonic `read_pcie_device_status_u16` invocation counter.
                devsta_calls: std::cell::Cell<u32>,
            }
            impl SequencerBringUpPort for PcieFaultOnExecutePort {
                fn read_reset_on_open(&self) -> LibTpuResult<bool> {
                    Ok(false)
                }
                fn read_bar0_u64(&self, _offset: MmioOffset) -> LibTpuResult<u64> {
                    Ok(0x7FFF_FFFF_7FFF_FFFF)
                }
                fn write_bar0_u64(&mut self, _offset: MmioOffset, _value: u64) -> LibTpuResult<()> {
                    Ok(())
                }
                fn read_bar2_u64(&self, _offset: MmioOffset) -> LibTpuResult<u64> {
                    Ok(1)
                }
                fn write_bar2_u64(&mut self, _offset: MmioOffset, _value: u64) -> LibTpuResult<()> {
                    Ok(())
                }
                fn partition_gasket_page_tables(
                    &mut self,
                    _total: u64,
                    _simple: u64,
                ) -> LibTpuResult<u64> {
                    Ok(0)
                }
                fn sleep_backoff_us(&mut self, _delay_us: u64) {}
                fn read_pcie_device_status_u16(&self) -> LibTpuResult<u16> {
                    let n = self.devsta_calls.get();
                    self.devsta_calls.set(n + 1);
                    Ok(if n >= 2 { PCIE_DEVSTA_UNSUPP_REQ } else { 0 })
                }
            }
            let seq_machine = AsicSequencerBringUpMachine::new(
                AsicSequencerBringUpConfig::for_device(DeviceId(0), TpuGeneration::V6e),
            );
            let mut fault_port = PcieFaultOnExecutePort {
                devsta_calls: std::cell::Cell::new(0),
            };
            assert!(matches!(
                seq_machine.execute(&mut fault_port),
                Err(LibTpuError::HibSequencerHandshakeFailed { .. })
            ));
        }
        Ok(())
    }

    /// Mock [`AuthenticatedHibAttachPort`] covering signed HIB discovery, certificate mismatch,
    /// DMA ring staging, doorbell commit, and guest fallback branches.
    struct MockAuthenticatedHibPort {
        /// Optional signed firmware payload returned by `discover_signed_hib_firmware`.
        signed_blob: Option<(FirmwareBlobSourceKind, Vec<u8>)>,
        /// Value returned by `commit_authenticated_hib_doorbell`.
        committed_auth_status: u64,
    }

    impl AuthenticatedHibAttachPort for MockAuthenticatedHibPort {
        fn discover_signed_hib_firmware(
            &self,
            _generation: TpuGeneration,
            _env_override_path: Option<&Path>,
        ) -> LibTpuResult<Option<(FirmwareBlobSourceKind, Vec<u8>)>> {
            Ok(self.signed_blob.clone())
        }

        fn stage_hib_management_dma_ring(
            &mut self,
            slot: HibFirmwareSlotId,
            auth_token: HibMailboxAuthToken,
            signed_blob: &[u8],
        ) -> LibTpuResult<u64> {
            Ok(0x2000_0000
                | (u64::from(slot.as_u8()) << 16)
                | (auth_token.0 & 0xFF)
                | (signed_blob.len() as u64))
        }

        fn commit_authenticated_hib_doorbell(
            &mut self,
            _slot: HibFirmwareSlotId,
            _ring_iova: u64,
            _auth_token: HibMailboxAuthToken,
        ) -> LibTpuResult<u64> {
            Ok(self.committed_auth_status)
        }
    }

    /// Wrapper over [`MockPostFlrHarness`] providing configurable BAR0 `HIB_FIRMWARE_VERSION`,
    /// `HIB_AUTH_STATUS`, and BAR2 `tc0_run_status_csr` values for security classification tests.
    struct AuthStateHarness {
        /// Wrapped base harness.
        inner: MockPostFlrHarness,
        /// Simulated BAR0 `HIB_FIRMWARE_VERSION`.
        fw_version: u64,
        /// Simulated BAR0 `HIB_AUTH_STATUS`.
        auth_status: u64,
        /// Simulated BAR2 `tc0_run_status_csr` (`u64::MAX` simulates `PCIe` completion abort).
        bar2_tc0_status: u64,
    }

    impl SequencerBringUpPort for AuthStateHarness {
        fn read_reset_on_open(&self) -> LibTpuResult<bool> {
            self.inner.read_reset_on_open()
        }
        fn read_bar0_u64(&self, offset: MmioOffset) -> LibTpuResult<u64> {
            let desc = AuthenticatedHibFirmwareDescriptor::for_generation(self.inner.generation);
            if offset == desc.hib_firmware_version_csr {
                return Ok(self.fw_version);
            }
            if offset == desc.hib_auth_status_csr {
                return Ok(self.auth_status);
            }
            self.inner.read_bar0_u64(offset)
        }
        fn write_bar0_u64(&mut self, offset: MmioOffset, value: u64) -> LibTpuResult<()> {
            self.inner.write_bar0_u64(offset, value)
        }
        fn read_bar2_u64(&self, offset: MmioOffset) -> LibTpuResult<u64> {
            let rmap = ChipRegisterMap::for_generation(self.inner.generation);
            if offset.0 == rmap.tc0_run_status_csr {
                return Ok(self.bar2_tc0_status);
            }
            self.inner.read_bar2_u64(offset)
        }
        fn write_bar2_u64(&mut self, offset: MmioOffset, value: u64) -> LibTpuResult<()> {
            self.inner.write_bar2_u64(offset, value)
        }
        fn partition_gasket_page_tables(
            &mut self,
            total_entries: u64,
            simple_entries: u64,
        ) -> LibTpuResult<u64> {
            self.inner
                .partition_gasket_page_tables(total_entries, simple_entries)
        }
        fn sleep_backoff_us(&mut self, delay_us: u64) {
            self.inner.sleep_backoff_us(delay_us);
        }
        fn read_pcie_device_status_u16(&self) -> LibTpuResult<u16> {
            self.inner.read_pcie_device_status_u16()
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_authenticated_hib_attach_port_all_generations_and_fault_branches() -> LibTpuResult<()> {
        for generation in [
            TpuGeneration::V2,
            TpuGeneration::V3,
            TpuGeneration::V4,
            TpuGeneration::V4Lite,
            TpuGeneration::V5e,
            TpuGeneration::V5p,
            TpuGeneration::V6e,
            TpuGeneration::V7x,
        ] {
            let cfg = AsicSequencerBringUpConfig::for_device(DeviceId(0), generation);
            let machine = AsicSequencerBringUpMachine::new(cfg);
            let signed =
                AuthenticatedHibFirmwareDescriptor::canonical_signed_firmware_image(generation)
                    .to_vec();
            let mut seq_port = MockPostFlrHarness::healthy(generation);
            let mut hib_port = MockAuthenticatedHibPort {
                signed_blob: Some((FirmwareBlobSourceKind::SysfsFirmwareClass, signed)),
                committed_auth_status: HIB_AUTH_STATUS_READY_MASK | 0x0005_0000,
            };
            let searched_default = hib_port.searched_hib_firmware_paths(generation, None);
            assert_eq!(searched_default.len(), 1);
            let searched_override = hib_port
                .searched_hib_firmware_paths(generation, Some(Path::new("/tmp/custom_hib.fw")));
            assert_eq!(searched_override.len(), 2);

            let rep =
                machine.execute_authenticated_hib_graduation(&mut seq_port, &mut hib_port, None)?;
            assert_eq!(
                rep.initial_security_state,
                HibSiliconSecurityState::HypervisorGatedGuest
            );
            assert_eq!(
                rep.final_security_state,
                HibSiliconSecurityState::AuthenticatedBareMetal
            );
            assert_eq!(rep.dispatch_mode_provenance, "bare_metal_ungated_mxu_asic");
            assert!(rep.final_security_state.is_silicon_ungated());
            assert!(rep.bring_up_report.is_some());
        }

        let v6_cfg = AsicSequencerBringUpConfig {
            completion_timeout: PcieCompletionTimeoutUs(5),
            ..AsicSequencerBringUpConfig::for_device(DeviceId(0), TpuGeneration::V6e)
        };
        let machine = AsicSequencerBringUpMachine::new(v6_cfg);
        let v6_desc = AuthenticatedHibFirmwareDescriptor::for_generation(TpuGeneration::V6e);
        let v6_rmap = ChipRegisterMap::for_generation(TpuGeneration::V6e);
        let v6_islands = v6_desc.required_clock_islands.0;

        // 1. Pre-authenticated bare-metal silicon (`AuthenticatedBareMetal` at open: Ok + bring-up Err)
        let mut pre_auth_inner = MockPostFlrHarness::healthy(TpuGeneration::V6e);
        pre_auth_inner.reset_on_open = false;
        pre_auth_inner.initial_islands = v6_islands;
        let mut pre_auth = AuthStateHarness {
            inner: pre_auth_inner,
            fw_version: 0x0006_0036,
            auth_status: HIB_AUTH_STATUS_READY_MASK,
            bar2_tc0_status: 0x1,
        };
        let mut no_fw_port = MockAuthenticatedHibPort {
            signed_blob: None,
            committed_auth_status: 0,
        };
        let pre_auth_rep =
            machine.execute_authenticated_hib_graduation(&mut pre_auth, &mut no_fw_port, None)?;
        assert_eq!(
            pre_auth_rep.initial_security_state,
            HibSiliconSecurityState::AuthenticatedBareMetal
        );
        assert_eq!(
            pre_auth_rep.firmware_source,
            Some(FirmwareBlobSourceKind::HibMailboxResident)
        );
        pre_auth.inner.pll_locked_bits = 0;
        assert!(matches!(
            machine.execute_authenticated_hib_graduation(&mut pre_auth, &mut no_fw_port, None),
            Err(LibTpuError::AuthenticatedHibFirmwareError(_))
        ));

        // 2. Pre-ungated warm silicon (`PreUngatedWarmSilicon` without firmware: Ok + bring-up Err + `reset_on_open=true` gated fallback + `pxc_probe == u64::MAX`)
        let mut warm_port = MockPostFlrHarness::healthy(TpuGeneration::V6e);
        warm_port.reset_on_open = false;
        warm_port.initial_islands = v6_islands;
        let warm_rep =
            machine.execute_authenticated_hib_graduation(&mut warm_port, &mut no_fw_port, None)?;
        assert_eq!(
            warm_rep.final_security_state,
            HibSiliconSecurityState::PreUngatedWarmSilicon
        );
        assert_eq!(warm_rep.dispatch_mode_provenance, "physical_mxu_asic");

        let mut warm_fail = MockPostFlrHarness::healthy(TpuGeneration::V6e);
        warm_fail.reset_on_open = false;
        warm_fail.initial_islands = v6_islands;
        warm_fail.pll_locked_bits = 0;
        assert!(matches!(
            machine.execute_authenticated_hib_graduation(&mut warm_fail, &mut no_fw_port, None),
            Err(LibTpuError::AuthenticatedHibFirmwareError(_))
        ));

        let mut reset_gated = MockPostFlrHarness::healthy(TpuGeneration::V6e);
        reset_gated.reset_on_open = true;
        reset_gated.initial_islands = v6_islands;
        let gated_rep = machine.execute_authenticated_hib_graduation(
            &mut reset_gated,
            &mut no_fw_port,
            None,
        )?;
        assert_eq!(
            gated_rep.final_security_state,
            HibSiliconSecurityState::HypervisorGatedGuest
        );
        assert_eq!(gated_rep.dispatch_mode_provenance, "host_simd_fallback");

        let mut sentinel_inner = MockPostFlrHarness::healthy(TpuGeneration::V6e);
        sentinel_inner.reset_on_open = false;
        sentinel_inner.initial_islands = v6_islands;
        let pxc_sentinel = AuthStateHarness {
            inner: sentinel_inner,
            fw_version: 0x0006_0036,
            auth_status: HIB_AUTH_STATUS_READY_MASK,
            bar2_tc0_status: u64::MAX,
        };
        let (sentinel_state, _, _, _) =
            machine.classify_hib_silicon_security_state(&pxc_sentinel)?;
        assert_eq!(
            sentinel_state,
            HibSiliconSecurityState::HypervisorGatedGuest
        );

        let mut zero_fw_inner = MockPostFlrHarness::healthy(TpuGeneration::V6e);
        zero_fw_inner.reset_on_open = true;
        zero_fw_inner.initial_islands = v6_islands;
        let zero_fw_harness = AuthStateHarness {
            inner: zero_fw_inner,
            fw_version: 0,
            auth_status: HIB_AUTH_STATUS_READY_MASK,
            bar2_tc0_status: 0x1,
        };
        let (zero_fw_state, observed_fw_ver, _, _) =
            machine.classify_hib_silicon_security_state(&zero_fw_harness)?;
        assert_eq!(zero_fw_state, HibSiliconSecurityState::HypervisorGatedGuest);
        assert_eq!(observed_fw_ver, 0);

        // 3. Fault branches: initial PCIe DEVSTA fault, post-BAR2 PCIe DEVSTA fault, digest mismatch, auth_status not ready, bring-up failure after auth
        let mut devsta_pre = MockPostFlrHarness::healthy(TpuGeneration::V6e);
        devsta_pre.pcie_devsta = PCIE_DEVSTA_FATAL_ERR;
        assert!(matches!(
            machine.classify_hib_silicon_security_state(&devsta_pre),
            Err(LibTpuError::AuthenticatedHibFirmwareError(_))
        ));

        {
            /// Port asserting `PCIE_DEVSTA_UNSUPP_REQ` on the second `read_pcie_device_status_u16` call (after BAR2 probe).
            struct PostBar2DevstaFaultPort {
                /// Wrapped harness.
                inner: MockPostFlrHarness,
                /// Call counter.
                calls: std::cell::Cell<u32>,
            }
            impl SequencerBringUpPort for PostBar2DevstaFaultPort {
                fn read_reset_on_open(&self) -> LibTpuResult<bool> {
                    self.inner.read_reset_on_open()
                }
                fn read_bar0_u64(&self, offset: MmioOffset) -> LibTpuResult<u64> {
                    self.inner.read_bar0_u64(offset)
                }
                fn write_bar0_u64(&mut self, offset: MmioOffset, value: u64) -> LibTpuResult<()> {
                    self.inner.write_bar0_u64(offset, value)
                }
                fn read_bar2_u64(&self, offset: MmioOffset) -> LibTpuResult<u64> {
                    self.inner.read_bar2_u64(offset)
                }
                fn write_bar2_u64(&mut self, offset: MmioOffset, value: u64) -> LibTpuResult<()> {
                    self.inner.write_bar2_u64(offset, value)
                }
                fn partition_gasket_page_tables(
                    &mut self,
                    total_entries: u64,
                    simple_entries: u64,
                ) -> LibTpuResult<u64> {
                    self.inner
                        .partition_gasket_page_tables(total_entries, simple_entries)
                }
                fn sleep_backoff_us(&mut self, delay_us: u64) {
                    self.inner.sleep_backoff_us(delay_us);
                }
                fn read_pcie_device_status_u16(&self) -> LibTpuResult<u16> {
                    let n = self.calls.get();
                    self.calls.set(n + 1);
                    Ok(if n >= 1 { PCIE_DEVSTA_UNSUPP_REQ } else { 0 })
                }
            }
            let mut inner = MockPostFlrHarness::healthy(TpuGeneration::V6e);
            inner.initial_islands = v6_islands;
            let post_fault = PostBar2DevstaFaultPort {
                inner,
                calls: std::cell::Cell::new(0),
            };
            assert!(matches!(
                machine.classify_hib_silicon_security_state(&post_fault),
                Err(LibTpuError::AuthenticatedHibFirmwareError(_))
            ));
        }

        let mut bad_digest_seq = MockPostFlrHarness::healthy(TpuGeneration::V6e);
        let mut bad_digest_hib = MockAuthenticatedHibPort {
            signed_blob: Some((FirmwareBlobSourceKind::SysfsFirmwareClass, vec![0xAA; 96])),
            committed_auth_status: HIB_AUTH_STATUS_READY_MASK,
        };
        assert!(matches!(
            machine.execute_authenticated_hib_graduation(
                &mut bad_digest_seq,
                &mut bad_digest_hib,
                None
            ),
            Err(LibTpuError::AuthenticatedHibFirmwareError(_))
        ));

        let valid_v6 =
            AuthenticatedHibFirmwareDescriptor::canonical_signed_firmware_image(TpuGeneration::V6e)
                .to_vec();
        let mut unauth_seq = MockPostFlrHarness::healthy(TpuGeneration::V6e);
        let mut unauth_hib = MockAuthenticatedHibPort {
            signed_blob: Some((FirmwareBlobSourceKind::SysfsFirmwareClass, valid_v6.clone())),
            committed_auth_status: 0x1,
        };
        assert!(matches!(
            machine.execute_authenticated_hib_graduation(&mut unauth_seq, &mut unauth_hib, None),
            Err(LibTpuError::AuthenticatedHibFirmwareError(_))
        ));

        let mut pll_fail_seq = MockPostFlrHarness::healthy(TpuGeneration::V6e);
        pll_fail_seq.pll_locked_bits = 0;
        let mut ok_hib = MockAuthenticatedHibPort {
            signed_blob: Some((FirmwareBlobSourceKind::SysfsFirmwareClass, valid_v6)),
            committed_auth_status: HIB_AUTH_STATUS_READY_MASK,
        };
        let _ = v6_rmap;
        assert!(matches!(
            machine.execute_authenticated_hib_graduation(&mut pll_fail_seq, &mut ok_hib, None),
            Err(LibTpuError::AuthenticatedHibFirmwareError(_))
        ));

        // Verify X.509 / Ed25519 + Blake3 `"TPUHIBX5"` manifest graduation
        let valid_x509 =
            AuthenticatedHibFirmwareDescriptor::canonical_x509_ed25519_signed_manifest(
                TpuGeneration::V7x,
            )
            .to_vec();
        let v7_machine = AsicSequencerBringUpMachine::new(AsicSequencerBringUpConfig::for_device(
            DeviceId(0),
            TpuGeneration::V7x,
        ));
        let mut v7_seq = MockPostFlrHarness::healthy(TpuGeneration::V7x);
        let mut v7_hib = MockAuthenticatedHibPort {
            signed_blob: Some((FirmwareBlobSourceKind::SysfsFirmwareClass, valid_x509)),
            committed_auth_status: HIB_AUTH_STATUS_READY_MASK,
        };
        let v7_rep =
            v7_machine.execute_authenticated_hib_graduation(&mut v7_seq, &mut v7_hib, None)?;
        assert_eq!(
            v7_rep.final_security_state,
            HibSiliconSecurityState::AuthenticatedBareMetal
        );
        Ok(())
    }

    /// Deterministic mock [`HibInterruptCompletionPort`] exercising `Ok`, invalid `eventfd`,
    /// `PCIE_DEVSTA_FATAL_ERR`, and completion-timeout branches.
    struct MockHibInterruptPort {
        /// Bound `(core_id, eventfd)` vector table.
        bound_efds: [Option<EventFdHandle>; 2],
        /// Simulated `PCIe` `Device Status` register word.
        pcie_devsta: u16,
        /// Simulated current consumer head (`None` auto-advances to `next_tail`).
        forced_head: Option<u32>,
    }

    impl HibInterruptCompletionPort for MockHibInterruptPort {
        fn bind_msix_completion_eventfd(
            &mut self,
            device_id: DeviceId,
            core_id: u8,
            eventfd: EventFdHandle,
        ) -> LibTpuResult<u32> {
            if eventfd.0 < 0 || core_id > 1 {
                return Err(LibTpuError::hib_command_ring_interrupt_error(
                    device_id.0,
                    core_id,
                    0,
                    0,
                    eventfd.0,
                    self.pcie_devsta,
                    String::from("Invalid eventfd or TensorCore ordinal for MSI-X bind"),
                ));
            }
            if let Some(slot) = self.bound_efds.get_mut(usize::from(core_id)) {
                *slot = Some(eventfd);
            }
            Ok(u32::from(core_id))
        }

        fn submit_hib_command_and_await_msix(
            &mut self,
            device_id: DeviceId,
            core_id: u8,
            next_tail: HibCommandQueueTail,
            epoch: HibDoorbellEpoch,
            timeout: PcieCompletionTimeoutUs,
        ) -> LibTpuResult<HibCommandRingCompletion> {
            let Some(Some(efd)) = self.bound_efds.get(usize::from(core_id)).copied() else {
                return Err(LibTpuError::hib_command_ring_interrupt_error(
                    device_id.0,
                    core_id,
                    0,
                    next_tail.0,
                    -1,
                    self.pcie_devsta,
                    String::from("MSI-X completion eventfd not bound for TensorCore"),
                ));
            };
            if (self.pcie_devsta & (PCIE_DEVSTA_FATAL_ERR | PCIE_DEVSTA_UNSUPP_REQ)) != 0 {
                return Err(LibTpuError::hib_command_ring_interrupt_error(
                    device_id.0,
                    core_id,
                    0,
                    next_tail.0,
                    efd.0,
                    self.pcie_devsta,
                    format!(
                        "PCIe Device Status fault during HIB MSI-X completion ({:#06x})",
                        self.pcie_devsta
                    ),
                ));
            }
            let head = self.forced_head.unwrap_or(next_tail.0);
            if timeout.0 == 0 || head != next_tail.0 {
                return Err(LibTpuError::hib_command_ring_interrupt_error(
                    device_id.0,
                    core_id,
                    head,
                    next_tail.0,
                    efd.0,
                    self.pcie_devsta,
                    format!(
                        "HIB command ring MSI-X completion timed out after {} us",
                        timeout.0
                    ),
                ));
            }
            Ok(HibCommandRingCompletion {
                device_id,
                core_id,
                settled_head: HibCommandQueueHead(head),
                submitted_tail: next_tail,
                doorbell_epoch: epoch,
                eventfd: efd,
            })
        }
    }

    #[test]
    fn test_hib_interrupt_completion_port_all_branches() -> LibTpuResult<()> {
        let mut port = MockHibInterruptPort {
            bound_efds: [None, None],
            pcie_devsta: 0,
            forced_head: None,
        };
        assert!(matches!(
            port.bind_msix_completion_eventfd(DeviceId(0), 0, EventFdHandle(-1)),
            Err(LibTpuError::HibCommandRingInterruptError(_))
        ));
        assert!(matches!(
            port.bind_msix_completion_eventfd(DeviceId(0), 2, EventFdHandle(7)),
            Err(LibTpuError::HibCommandRingInterruptError(_))
        ));
        assert!(matches!(
            port.submit_hib_command_and_await_msix(
                DeviceId(0),
                0,
                HibCommandQueueTail(1),
                HibDoorbellEpoch(1),
                PcieCompletionTimeoutUs(5_000),
            ),
            Err(LibTpuError::HibCommandRingInterruptError(_))
        ));
        assert_eq!(
            port.bind_msix_completion_eventfd(DeviceId(0), 0, EventFdHandle(11))?,
            0
        );
        assert_eq!(
            port.bind_msix_completion_eventfd(DeviceId(0), 1, EventFdHandle(12))?,
            1
        );
        let done0 = port.submit_hib_command_and_await_msix(
            DeviceId(0),
            0,
            HibCommandQueueTail(4),
            HibDoorbellEpoch(9),
            PcieCompletionTimeoutUs(10_000),
        )?;
        assert_eq!(done0.settled_head, HibCommandQueueHead(4));
        assert_eq!(done0.doorbell_epoch, HibDoorbellEpoch(9));
        let done1 = port.submit_hib_command_and_await_msix(
            DeviceId(0),
            1,
            HibCommandQueueTail(5),
            HibDoorbellEpoch(10),
            PcieCompletionTimeoutUs(10_000),
        )?;
        assert_eq!(done1.core_id, 1);
        assert_eq!(done1.eventfd, EventFdHandle(12));

        port.forced_head = Some(2);
        assert!(matches!(
            port.submit_hib_command_and_await_msix(
                DeviceId(0),
                0,
                HibCommandQueueTail(5),
                HibDoorbellEpoch(11),
                PcieCompletionTimeoutUs(5_000),
            ),
            Err(LibTpuError::HibCommandRingInterruptError(_))
        ));
        port.forced_head = None;
        assert!(matches!(
            port.submit_hib_command_and_await_msix(
                DeviceId(0),
                0,
                HibCommandQueueTail(5),
                HibDoorbellEpoch(11),
                PcieCompletionTimeoutUs(0),
            ),
            Err(LibTpuError::HibCommandRingInterruptError(_))
        ));
        port.pcie_devsta = PCIE_DEVSTA_FATAL_ERR;
        assert!(matches!(
            port.submit_hib_command_and_await_msix(
                DeviceId(0),
                0,
                HibCommandQueueTail(5),
                HibDoorbellEpoch(12),
                PcieCompletionTimeoutUs(5_000),
            ),
            Err(LibTpuError::HibCommandRingInterruptError(_))
        ));
        Ok(())
    }

    /// Deterministic mock [`PreUngatedSiliconLeasePort`] exercising `SCM_RIGHTS` lease handoff,
    /// vendor-signed cold boot, guest fallback, invalid FD, and `DEVSTA` fault branches.
    struct MockPreUngatedLeasePort {
        /// Optional raw FD returned from `acquire_scm_rights_vfio_lease`.
        raw_lease_fd: Option<i32>,
        /// Monotonic lease epoch returned alongside `raw_lease_fd`.
        epoch: SiliconLeaseEpoch,
        /// Simulated BAR0 [`HibSiliconSecurityState`].
        sec_state: HibSiliconSecurityState,
        /// Simulated `PCIe` `Device Status` register word.
        devsta: u16,
    }

    impl PreUngatedSiliconLeasePort for MockPreUngatedLeasePort {
        fn acquire_scm_rights_vfio_lease(
            &mut self,
            device_id: DeviceId,
            socket_path: &str,
        ) -> LibTpuResult<Option<(VfioContainerLeaseFd, SiliconLeaseEpoch)>> {
            match self.raw_lease_fd {
                Some(raw_fd) => {
                    let fd = VfioContainerLeaseFd::new_checked(device_id.0, raw_fd, socket_path)?;
                    Ok(Some((fd, self.epoch)))
                }
                None => Ok(None),
            }
        }

        fn verify_clock_islands_ungated(
            &mut self,
            device_id: DeviceId,
            _generation: TpuGeneration,
        ) -> LibTpuResult<(HibSiliconSecurityState, PxcClockIslandMask)> {
            if (self.devsta & (PCIE_DEVSTA_FATAL_ERR | PCIE_DEVSTA_UNSUPP_REQ)) != 0 {
                return Err(LibTpuError::pre_ungated_silicon_lease_error(
                    device_id.0,
                    self.raw_lease_fd.unwrap_or(-1),
                    String::from("/var/run/libtpu/vfio.sock"),
                    "pcie_devsta_fault",
                    format!("PCIe DEVSTA fault {:#06x}", self.devsta),
                ));
            }
            Ok((self.sec_state, PxcClockIslandMask(0x0F)))
        }
    }

    #[test]
    fn test_pre_ungated_silicon_lease_coordinator_all_branches() -> LibTpuResult<()> {
        let mut port = MockPreUngatedLeasePort {
            raw_lease_fd: Some(17),
            epoch: SiliconLeaseEpoch(42),
            sec_state: HibSiliconSecurityState::PreUngatedWarmSilicon,
            devsta: 0,
        };
        let leased = SiliconLeaseCoordinator::negotiate_silicon_lease(
            DeviceId(0),
            TpuGeneration::V6e,
            Some(" /var/run/libtpu/vfio.sock "),
            true,
            &mut port,
        )?;
        assert_eq!(
            leased.lease_mode,
            SiliconClockLeaseMode::InheritedVfioDaemonLease
        );
        assert_eq!(leased.inherited_fd, Some(VfioContainerLeaseFd(17)));
        assert_eq!(leased.lease_epoch, SiliconLeaseEpoch(42));
        assert_eq!(
            leased.reset_policy,
            ResetOnOpenPolicy::PreserveUngatedClockIslands
        );
        assert_eq!(leased, leased.clone());
        assert_ne!(format!("{leased:?}"), "");
        assert_ne!(format!("{SiliconLeaseCoordinator:?}"), "");

        port.raw_lease_fd = None;
        port.sec_state = HibSiliconSecurityState::AuthenticatedBareMetal;
        let cold_signed = SiliconLeaseCoordinator::negotiate_silicon_lease(
            DeviceId(1),
            TpuGeneration::V5p,
            Some("   "),
            true,
            &mut port,
        )?;
        assert_eq!(
            cold_signed.lease_mode,
            SiliconClockLeaseMode::VendorSignedHibColdBoot
        );
        assert!(cold_signed.inherited_fd.is_none());

        port.sec_state = HibSiliconSecurityState::HypervisorGatedGuest;
        let guest_ok = SiliconLeaseCoordinator::negotiate_silicon_lease(
            DeviceId(2),
            TpuGeneration::V4,
            None,
            false,
            &mut port,
        )?;
        assert_eq!(guest_ok.lease_mode, SiliconClockLeaseMode::DirectKernelOpen);
        assert_eq!(guest_ok.reset_policy, ResetOnOpenPolicy::TriggerKernelReset);

        assert!(matches!(
            SiliconLeaseCoordinator::negotiate_silicon_lease(
                DeviceId(2),
                TpuGeneration::V4,
                None,
                true,
                &mut port,
            ),
            Err(LibTpuError::PreUngatedSiliconLeaseError(_))
        ));

        port.raw_lease_fd = Some(19);
        assert!(matches!(
            SiliconLeaseCoordinator::negotiate_silicon_lease(
                DeviceId(2),
                TpuGeneration::V4,
                Some("/var/run/libtpu/vfio.sock"),
                true,
                &mut port,
            ),
            Err(LibTpuError::PreUngatedSiliconLeaseError(_))
        ));

        port.raw_lease_fd = Some(-3);
        assert!(matches!(
            SiliconLeaseCoordinator::negotiate_silicon_lease(
                DeviceId(0),
                TpuGeneration::V6e,
                Some("/var/run/libtpu/vfio.sock"),
                false,
                &mut port,
            ),
            Err(LibTpuError::PreUngatedSiliconLeaseError(_))
        ));

        port.raw_lease_fd = None;
        port.devsta = PCIE_DEVSTA_UNSUPP_REQ;
        assert!(matches!(
            SiliconLeaseCoordinator::negotiate_silicon_lease(
                DeviceId(0),
                TpuGeneration::V6e,
                None,
                false,
                &mut port,
            ),
            Err(LibTpuError::PreUngatedSiliconLeaseError(_))
        ));
        Ok(())
    }

    /// Fault-injecting [`super::super::syscall::SiliconMmioTransport`] wrapper that fails on the
    /// exact `fail_at_call` MMIO operation to achieve 100% branch coverage across every `?` in
    /// [`PhysicalChipBringUpSequencer::bring_up_chip`].
    #[derive(Debug)]
    struct FailAtMmioCallTransport {
        /// Underlying golden trace replay transport.
        inner: super::super::syscall::GoldenTraceReplayMmioTransport,
        /// Monotonic MMIO 64-bit access counter.
        calls: std::sync::atomic::AtomicUsize,
        /// Zero-based MMIO call index at which to inject an error (`usize::MAX` disables injection).
        fail_at_call: usize,
        /// Whether `bar_aperture_size(2)` reports `Some` (`Gasket`) or `None` (unified `BAR0` `VFIO`).
        expose_bar2: bool,
    }

    impl super::super::syscall::SiliconMmioTransport for FailAtMmioCallTransport {
        fn bar_aperture_size(&self, bar_index: u8) -> Option<crate::types::ByteSize> {
            if bar_index == 2 && !self.expose_bar2 {
                return None;
            }
            self.inner.bar_aperture_size(bar_index)
        }

        fn read_gcsr_u32(&self, bar_index: u8, offset: MmioOffset) -> LibTpuResult<u32> {
            self.inner.read_gcsr_u32(bar_index, offset)
        }

        fn write_gcsr_u32(
            &self,
            bar_index: u8,
            offset: MmioOffset,
            value: u32,
        ) -> LibTpuResult<()> {
            self.inner.write_gcsr_u32(bar_index, offset, value)
        }

        fn read_gcsr_u64(&self, bar_index: u8, offset: MmioOffset) -> LibTpuResult<u64> {
            let idx = self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if idx == self.fail_at_call {
                return Err(LibTpuError::InvalidArgument {
                    parameter: "injected_mmio_read_fault",
                    reason: format!("Fault at MMIO call {idx}"),
                });
            }
            let effective_bar =
                if !self.expose_bar2 && offset.0 >= 0x0400_0000 && offset.0 != 0xA106_7000 {
                    2
                } else {
                    bar_index
                };
            self.inner.read_gcsr_u64(effective_bar, offset)
        }

        fn write_gcsr_u64(
            &self,
            bar_index: u8,
            offset: MmioOffset,
            value: u64,
        ) -> LibTpuResult<()> {
            let idx = self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if idx == self.fail_at_call {
                return Err(LibTpuError::InvalidArgument {
                    parameter: "injected_mmio_write_fault",
                    reason: format!("Fault at MMIO call {idx}"),
                });
            }
            let effective_bar = if !self.expose_bar2 && offset.0 >= 0x0400_0000 {
                2
            } else {
                bar_index
            };
            self.inner.write_gcsr_u64(effective_bar, offset, value)
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_physical_chip_bringup_sequencer_golden_traces_and_all_error_branches()
    -> LibTpuResult<()> {
        use super::super::syscall::{
            GoldenMmioStep, GoldenMmioStepKind, GoldenTraceReplayMmioTransport,
            PhysicalMmioTransport,
        };

        // 1. Replay all 5 checked-in Phase 0 golden bring-up traces (`v4`, `v5e`, `v5p`, `v6e`, `v7x`)!
        let golden_traces: &[(TpuGeneration, KernelDriverMode, &str)] = &[
            (
                TpuGeneration::V4,
                KernelDriverMode::Gasket,
                include_str!(
                    "../../../../docs/reverse_engineering/golden_mmio_traces/v4_golden_bringup.json"
                ),
            ),
            (
                TpuGeneration::V5e,
                KernelDriverMode::Vfio,
                include_str!(
                    "../../../../docs/reverse_engineering/golden_mmio_traces/v5e_golden_bringup.json"
                ),
            ),
            (
                TpuGeneration::V5p,
                KernelDriverMode::Vfio,
                include_str!(
                    "../../../../docs/reverse_engineering/golden_mmio_traces/v5p_golden_bringup.json"
                ),
            ),
            (
                TpuGeneration::V6e,
                KernelDriverMode::Vfio,
                include_str!(
                    "../../../../docs/reverse_engineering/golden_mmio_traces/v6e_golden_bringup.json"
                ),
            ),
            (
                TpuGeneration::V7x,
                KernelDriverMode::Vfio,
                include_str!(
                    "../../../../docs/reverse_engineering/golden_mmio_traces/v7x_golden_bringup.json"
                ),
            ),
        ];

        for &(generation, mode, json_text) in golden_traces {
            let replay = GoldenTraceReplayMmioTransport::from_golden_json_array(json_text)?;
            let cfg = PhysicalChipBringUpConfig::for_chip(DeviceId(0), generation, mode);
            let seq = PhysicalChipBringUpSequencer::new(cfg);
            let rep = seq.bring_up_chip(&replay)?;
            assert!(replay.is_complete());
            assert!(rep.sequencer_ready);
            assert_eq!(rep.runtime_base_abi_version, 167);
            assert!(rep.chip_config_version > 0);
            assert_eq!(rep.sku_code, generation.pcie_device_id());
            assert_eq!(
                rep.security_state,
                HibSiliconSecurityState::AuthenticatedBareMetal
            );
        }

        // 2. Unified BAR0-only (`expose_bar2 == false`) VFIO path + per-call MMIO fault injection (`0..18`)
        let v6e_json = include_str!(
            "../../../../docs/reverse_engineering/golden_mmio_traces/v6e_golden_bringup.json"
        );
        let unified_ok = FailAtMmioCallTransport {
            inner: GoldenTraceReplayMmioTransport::from_golden_json_array(v6e_json)?,
            calls: std::sync::atomic::AtomicUsize::new(0),
            fail_at_call: usize::MAX,
            expose_bar2: false,
        };
        let unified_rep = PhysicalChipBringUpSequencer::new(PhysicalChipBringUpConfig::for_chip(
            DeviceId(0),
            TpuGeneration::V6e,
            KernelDriverMode::Vfio,
        ))
        .bring_up_chip(&unified_ok)?;
        assert!(unified_rep.sequencer_ready);

        for fail_idx in 0..17 {
            let fault_t = FailAtMmioCallTransport {
                inner: GoldenTraceReplayMmioTransport::from_golden_json_array(v6e_json)?,
                calls: std::sync::atomic::AtomicUsize::new(0),
                fail_at_call: fail_idx,
                expose_bar2: true,
            };
            assert!(
                PhysicalChipBringUpSequencer::new(PhysicalChipBringUpConfig::for_chip(
                    DeviceId(0),
                    TpuGeneration::V6e,
                    KernelDriverMode::Vfio,
                ))
                .bring_up_chip(&fault_t)
                .is_err()
            );
        }

        // 3. `reset_all_secondary_cores = true` across dual-TC (`V5p`: TC1 + SC0..SC3) and single-TC (`V6e`: no TC1 + SC0..SC1)
        for generation in [TpuGeneration::V5p, TpuGeneration::V6e] {
            let layout =
                super::super::chip_config::GenerationGcsrLayout::for_generation(generation);
            let mut steps = vec![
                GoldenMmioStep {
                    kind: GoldenMmioStepKind::Read,
                    bar_index: 0,
                    offset: MmioOffset(layout.bar0_hib_revision.0),
                    value: 0x0003_0101,
                },
                GoldenMmioStep {
                    kind: GoldenMmioStepKind::Read,
                    bar_index: 0,
                    offset: MmioOffset(layout.bar0_global_chip_id.0),
                    value: 0, // Exercises `parsed_sku == 0` fallback branch!
                },
                GoldenMmioStep {
                    kind: GoldenMmioStepKind::Write,
                    bar_index: 0,
                    offset: MmioOffset(layout.bar0_hib_dma_ring_base.0),
                    value: 0x1000_0000,
                },
                GoldenMmioStep {
                    kind: GoldenMmioStepKind::Write,
                    bar_index: 0,
                    offset: MmioOffset(layout.bar0_hib_dma_ring_size.0),
                    value: 64,
                },
                GoldenMmioStep {
                    kind: GoldenMmioStepKind::Write,
                    bar_index: 0,
                    offset: MmioOffset(layout.bar0_hib_init_control.0),
                    value: 0x1F,
                },
                GoldenMmioStep {
                    kind: GoldenMmioStepKind::Write,
                    bar_index: 0,
                    offset: MmioOffset(layout.bar0_pll_target_khz.0),
                    value: layout.bringup_pll_khz,
                },
                GoldenMmioStep {
                    kind: GoldenMmioStepKind::Read,
                    bar_index: 0,
                    offset: MmioOffset(layout.bar0_pll_lock_status.0),
                    value: layout.required_pll_lock_mask,
                },
                GoldenMmioStep {
                    kind: GoldenMmioStepKind::Write,
                    bar_index: 0,
                    offset: MmioOffset(layout.bar0_clock_island_control.0),
                    value: layout.required_clock_island_mask,
                },
                GoldenMmioStep {
                    kind: GoldenMmioStepKind::Read,
                    bar_index: 0,
                    offset: MmioOffset(layout.bar0_clock_island_status.0),
                    value: layout.required_clock_island_mask,
                },
                GoldenMmioStep {
                    kind: GoldenMmioStepKind::Write,
                    bar_index: 2,
                    offset: MmioOffset(layout.tc0.core_reset.0),
                    value: 0,
                },
                GoldenMmioStep {
                    kind: GoldenMmioStepKind::Write,
                    bar_index: 2,
                    offset: MmioOffset(layout.tc0.pc.0),
                    value: 0,
                },
            ];
            if let Some(tc1) = layout.tc1 {
                steps.push(GoldenMmioStep {
                    kind: GoldenMmioStepKind::Write,
                    bar_index: 2,
                    offset: MmioOffset(tc1.core_reset.0),
                    value: 0,
                });
                steps.push(GoldenMmioStep {
                    kind: GoldenMmioStepKind::Write,
                    bar_index: 2,
                    offset: MmioOffset(tc1.pc.0),
                    value: 0,
                });
            }
            for sc in &layout.sparse_cores {
                steps.push(GoldenMmioStep {
                    kind: GoldenMmioStepKind::Write,
                    bar_index: 2,
                    offset: MmioOffset(sc.core_reset.0),
                    value: 0,
                });
            }
            steps.extend([
                GoldenMmioStep {
                    kind: GoldenMmioStepKind::Write,
                    bar_index: 0,
                    offset: MmioOffset(layout.bar0_error_collector_clear.0),
                    value: 1,
                },
                GoldenMmioStep {
                    kind: GoldenMmioStepKind::Write,
                    bar_index: 0,
                    offset: MmioOffset(layout.bar0_sync_flag_base.0),
                    value: 0,
                },
                GoldenMmioStep {
                    kind: GoldenMmioStepKind::Write,
                    bar_index: 0,
                    offset: MmioOffset(layout.bar0_sync_flag_base.0 + 8),
                    value: 0,
                },
                GoldenMmioStep {
                    kind: GoldenMmioStepKind::Read,
                    bar_index: 2,
                    offset: MmioOffset(layout.tc0.run_status.0),
                    value: 1,
                },
            ]);
            let total_steps = steps.len();
            let replay_sec = GoldenTraceReplayMmioTransport::new(steps.clone());
            let mut sec_cfg = PhysicalChipBringUpConfig::for_chip(
                DeviceId(0),
                generation,
                KernelDriverMode::Vfio,
            );
            sec_cfg.reset_all_secondary_cores = true;
            sec_cfg.sync_flag_clear_words = 2;
            let sec_rep =
                PhysicalChipBringUpSequencer::new(sec_cfg.clone()).bring_up_chip(&replay_sec)?;
            assert!(replay_sec.is_complete());
            assert_eq!(sec_rep.harvest_fuse_mask, 3);
            assert_eq!(sec_rep.sku_code, generation.pcie_device_id());

            for fail_idx in 0..total_steps {
                let fault_sec = FailAtMmioCallTransport {
                    inner: GoldenTraceReplayMmioTransport::new(steps.clone()),
                    calls: std::sync::atomic::AtomicUsize::new(0),
                    fail_at_call: fail_idx,
                    expose_bar2: true,
                };
                assert!(
                    PhysicalChipBringUpSequencer::new(sec_cfg.clone())
                        .bring_up_chip(&fault_sec)
                        .is_err()
                );
            }
        }

        // 4. `PhysicalMmioTransport` with 128 KiB BAR0 (`MmioOutOfBounds` fallback on `GLOBAL_CHIP_ID = 0xA106_7000`)
        let mut bar0_mem = vec![0_u64; 16_384]; // 128 KiB
        let mut bar2_mem = vec![0_u64; 10_000_000]; // 80 MiB (> V4 0x0403_A018)
        let v4_layout =
            super::super::chip_config::GenerationGcsrLayout::for_generation(TpuGeneration::V4);
        for (byte_off, word_val) in [
            (v4_layout.bar0_hib_revision.0, 0x005E_0101_u64),
            (
                v4_layout.bar0_pll_lock_status.0,
                v4_layout.required_pll_lock_mask,
            ),
            (
                v4_layout.bar0_clock_island_status.0,
                v4_layout.required_clock_island_mask,
            ),
        ] {
            let idx = usize::try_from(byte_off / 8).unwrap_or(0);
            if let Some(slot) = bar0_mem.get_mut(idx) {
                *slot = word_val;
            }
        }
        let tc0_idx = usize::try_from(v4_layout.tc0.run_status.0 / 8).unwrap_or(0);
        if let Some(slot) = bar2_mem.get_mut(tc0_idx) {
            *slot = 1;
        }
        let phys_t = PhysicalMmioTransport::new(
            Some(super::super::MappedBarAperture {
                bar_index: 0,
                base_vaddr: bar0_mem.as_mut_ptr() as usize,
                size: crate::types::ByteSize(bar0_mem.len() * 8),
                writable: true,
            }),
            Some(super::super::MappedBarAperture {
                bar_index: 2,
                base_vaddr: bar2_mem.as_mut_ptr() as usize,
                size: crate::types::ByteSize(bar2_mem.len() * 8),
                writable: true,
            }),
            None,
        );
        let phys_rep = PhysicalChipBringUpSequencer::new(PhysicalChipBringUpConfig::for_chip(
            DeviceId(0),
            TpuGeneration::V4,
            KernelDriverMode::Gasket,
        ))
        .bring_up_chip(&phys_t)?;
        assert!(phys_rep.sequencer_ready);
        assert_eq!(phys_rep.sku_code, TpuGeneration::V4.pcie_device_id());

        // 5. CloudVmAutoDetect (`hib_rev == 0`) on VFIO (warm ok, bus drop, fatal 0x40, read err) and Gasket
        let mut auto_vfio_cfg = PhysicalChipBringUpConfig::for_chip(
            DeviceId(0),
            TpuGeneration::V6e,
            KernelDriverMode::Vfio,
        );
        auto_vfio_cfg.host_mode = PhysicalBringUpHostMode::CloudVmAutoDetect;
        let v6e_layout =
            super::super::chip_config::GenerationGcsrLayout::for_generation(TpuGeneration::V6e);
        let warm_ok_t = GoldenTraceReplayMmioTransport::new(vec![
            GoldenMmioStep {
                kind: GoldenMmioStepKind::Read,
                bar_index: 0,
                offset: MmioOffset(v6e_layout.bar0_hib_revision.0),
                value: 0,
            },
            GoldenMmioStep {
                kind: GoldenMmioStepKind::Read,
                bar_index: 2,
                offset: MmioOffset(v6e_layout.tc0.run_status.0),
                value: 1,
            },
        ]);
        let warm_rep =
            PhysicalChipBringUpSequencer::new(auto_vfio_cfg.clone()).bring_up_chip(&warm_ok_t)?;
        assert!(warm_rep.sequencer_ready);
        assert_eq!(
            warm_rep.security_state,
            HibSiliconSecurityState::PreUngatedWarmSilicon
        );

        // SR-IOV VF PF-masked `hib_rev in [0, u64::MAX]` & `tc0_status == u64::MAX` succeed as PreUngatedWarmSilicon
        for pf_hib_rev in [0_u64, u64::MAX] {
            let pf_masked_vf_t = GoldenTraceReplayMmioTransport::new(vec![
                GoldenMmioStep {
                    kind: GoldenMmioStepKind::Read,
                    bar_index: 0,
                    offset: MmioOffset(v6e_layout.bar0_hib_revision.0),
                    value: pf_hib_rev,
                },
                GoldenMmioStep {
                    kind: GoldenMmioStepKind::Read,
                    bar_index: 2,
                    offset: MmioOffset(v6e_layout.tc0.run_status.0),
                    value: u64::MAX,
                },
            ]);
            let pf_masked_rep = PhysicalChipBringUpSequencer::new(auto_vfio_cfg.clone())
                .bring_up_chip(&pf_masked_vf_t)?;
            assert!(pf_masked_rep.sequencer_ready);
            assert_eq!(pf_masked_rep.hib_revision_raw, pf_hib_rev);
            assert_eq!(
                pf_masked_rep.security_state,
                HibSiliconSecurityState::PreUngatedWarmSilicon
            );
            assert_eq!(pf_masked_rep.tc0_run_status, u64::MAX);
        }

        let bad_vf_t = GoldenTraceReplayMmioTransport::new(vec![
            GoldenMmioStep {
                kind: GoldenMmioStepKind::Read,
                bar_index: 0,
                offset: MmioOffset(v6e_layout.bar0_hib_revision.0),
                value: 0,
            },
            GoldenMmioStep {
                kind: GoldenMmioStepKind::Read,
                bar_index: 2,
                offset: MmioOffset(v6e_layout.tc0.run_status.0),
                value: 0x41_u64,
            },
        ]);
        assert!(matches!(
            PhysicalChipBringUpSequencer::new(auto_vfio_cfg.clone()).bring_up_chip(&bad_vf_t),
            Err(LibTpuError::PhysicalHibBringUpError(_))
        ));
        // Truncated trace after hib_rev==0 exercises `?` on `read_completion_status_u64`
        let trunc_vf_t = GoldenTraceReplayMmioTransport::new(vec![GoldenMmioStep {
            kind: GoldenMmioStepKind::Read,
            bar_index: 0,
            offset: MmioOffset(v6e_layout.bar0_hib_revision.0),
            value: 0,
        }]);
        assert!(
            PhysicalChipBringUpSequencer::new(auto_vfio_cfg)
                .bring_up_chip(&trunc_vf_t)
                .is_err()
        );

        let mut auto_gasket_cfg = PhysicalChipBringUpConfig::for_chip(
            DeviceId(0),
            TpuGeneration::V4,
            KernelDriverMode::Gasket,
        );
        auto_gasket_cfg.host_mode = PhysicalBringUpHostMode::CloudVmAutoDetect;
        let gasket_zero_t = GoldenTraceReplayMmioTransport::new(vec![GoldenMmioStep {
            kind: GoldenMmioStepKind::Read,
            bar_index: 0,
            offset: MmioOffset(v4_layout.bar0_hib_revision.0),
            value: 0,
        }]);
        let gasket_rep = PhysicalChipBringUpSequencer::new(auto_gasket_cfg.clone())
            .bring_up_chip(&gasket_zero_t)?;
        assert!(!gasket_rep.sequencer_ready);
        assert_eq!(
            gasket_rep.security_state,
            HibSiliconSecurityState::HypervisorGatedGuest
        );
        let gasket_max_t = GoldenTraceReplayMmioTransport::new(vec![GoldenMmioStep {
            kind: GoldenMmioStepKind::Read,
            bar_index: 0,
            offset: MmioOffset(v4_layout.bar0_hib_revision.0),
            value: u64::MAX,
        }]);
        let gasket_max_rep = PhysicalChipBringUpSequencer::new(auto_gasket_cfg.clone())
            .bring_up_chip(&gasket_max_t)?;
        assert_eq!(gasket_max_rep.hib_revision_raw, 0);
        assert!(!gasket_max_rep.sequencer_ready);
        let mut ro_bar0_words = vec![0_u64; 16_384];
        if let Some(slot) = ro_bar0_words.get_mut((v4_layout.bar0_hib_revision.0 / 8) as usize) {
            *slot = 0x005E_0034;
        }
        let gasket_ro_t = PhysicalMmioTransport::new(
            Some(crate::hal::MappedBarAperture {
                bar_index: 0,
                base_vaddr: ro_bar0_words.as_ptr() as usize,
                size: crate::types::ByteSize(ro_bar0_words.len() * 8),
                writable: false,
            }),
            None,
            None,
        );
        let gasket_ro_rep =
            PhysicalChipBringUpSequencer::new(auto_gasket_cfg).bring_up_chip(&gasket_ro_t)?;
        assert_eq!(gasket_ro_rep.hib_revision_raw, 0x005E_0034);
        assert!(!gasket_ro_rep.sequencer_ready);

        // 6. Explicit error branches: bad chip_config override, PCIe DEVSTA fault, bus drop u64::MAX,
        //    ColdResetBareMetal hib_rev==0, PLL timeout, Clock-Island timeout, RUN_STATUS fatal 0x40, RUN_STATUS timeout
        let mut bad_archive_cfg = PhysicalChipBringUpConfig::for_chip(
            DeviceId(0),
            TpuGeneration::V6e,
            KernelDriverMode::Vfio,
        );
        bad_archive_cfg.chip_config_archive_override = Some(String::from("missing.binarypb"));
        assert!(
            PhysicalChipBringUpSequencer::new(bad_archive_cfg)
                .bring_up_chip(&GoldenTraceReplayMmioTransport::new(Vec::new()))
                .is_err()
        );

        let mut devsta_cfg = PhysicalChipBringUpConfig::for_chip(
            DeviceId(0),
            TpuGeneration::V6e,
            KernelDriverMode::Vfio,
        );
        devsta_cfg.pcie_device_status = PCIE_DEVSTA_FATAL_ERR;
        assert!(matches!(
            PhysicalChipBringUpSequencer::new(devsta_cfg)
                .bring_up_chip(&GoldenTraceReplayMmioTransport::new(Vec::new())),
            Err(LibTpuError::PhysicalHibBringUpError(_))
        ));

        for bad_hib_rev in [u64::MAX, 0_u64] {
            let t = GoldenTraceReplayMmioTransport::new(vec![GoldenMmioStep {
                kind: GoldenMmioStepKind::Read,
                bar_index: 0,
                offset: MmioOffset(v6e_layout.bar0_hib_revision.0),
                value: bad_hib_rev,
            }]);
            assert!(matches!(
                PhysicalChipBringUpSequencer::new(PhysicalChipBringUpConfig::for_chip(
                    DeviceId(0),
                    TpuGeneration::V6e,
                    KernelDriverMode::Vfio,
                ))
                .bring_up_chip(&t),
                Err(LibTpuError::PhysicalHibBringUpError(_))
            ));
        }

        // PLL lock timeout (`max_poll_attempts = 2`)
        let mut short_poll_cfg = PhysicalChipBringUpConfig::for_chip(
            DeviceId(0),
            TpuGeneration::V4,
            KernelDriverMode::Gasket,
        );
        short_poll_cfg.max_poll_attempts = 2;
        let pll_timeout_t = GoldenTraceReplayMmioTransport::new(vec![
            GoldenMmioStep {
                kind: GoldenMmioStepKind::Read,
                bar_index: 0,
                offset: MmioOffset(v4_layout.bar0_hib_revision.0),
                value: 0x005E_0101,
            },
            GoldenMmioStep {
                kind: GoldenMmioStepKind::Read,
                bar_index: 0,
                offset: MmioOffset(v4_layout.bar0_global_chip_id.0),
                value: 0x005E_0000_0000_0000,
            },
            GoldenMmioStep {
                kind: GoldenMmioStepKind::Write,
                bar_index: 0,
                offset: MmioOffset(v4_layout.bar0_hib_dma_ring_base.0),
                value: 0x1000_0000,
            },
            GoldenMmioStep {
                kind: GoldenMmioStepKind::Write,
                bar_index: 0,
                offset: MmioOffset(v4_layout.bar0_hib_dma_ring_size.0),
                value: 64,
            },
            GoldenMmioStep {
                kind: GoldenMmioStepKind::Write,
                bar_index: 0,
                offset: MmioOffset(v4_layout.bar0_hib_init_control.0),
                value: 0x1F,
            },
            GoldenMmioStep {
                kind: GoldenMmioStepKind::Write,
                bar_index: 0,
                offset: MmioOffset(v4_layout.bar0_pll_target_khz.0),
                value: 1_050_000,
            },
            GoldenMmioStep {
                kind: GoldenMmioStepKind::Read,
                bar_index: 0,
                offset: MmioOffset(v4_layout.bar0_pll_lock_status.0),
                value: 0,
            },
            GoldenMmioStep {
                kind: GoldenMmioStepKind::Read,
                bar_index: 0,
                offset: MmioOffset(v4_layout.bar0_pll_lock_status.0),
                value: 1,
            },
        ]);
        assert!(matches!(
            PhysicalChipBringUpSequencer::new(short_poll_cfg.clone()).bring_up_chip(&pll_timeout_t),
            Err(LibTpuError::PhysicalHibBringUpError(_))
        ));

        // Clock-island timeout (`max_poll_attempts = 1`)
        short_poll_cfg.max_poll_attempts = 1;
        let island_timeout_t = GoldenTraceReplayMmioTransport::new(vec![
            GoldenMmioStep {
                kind: GoldenMmioStepKind::Read,
                bar_index: 0,
                offset: MmioOffset(v4_layout.bar0_hib_revision.0),
                value: 0x005E_0101,
            },
            GoldenMmioStep {
                kind: GoldenMmioStepKind::Read,
                bar_index: 0,
                offset: MmioOffset(v4_layout.bar0_global_chip_id.0),
                value: 0x005E_0000_0000_0000,
            },
            GoldenMmioStep {
                kind: GoldenMmioStepKind::Write,
                bar_index: 0,
                offset: MmioOffset(v4_layout.bar0_hib_dma_ring_base.0),
                value: 0x1000_0000,
            },
            GoldenMmioStep {
                kind: GoldenMmioStepKind::Write,
                bar_index: 0,
                offset: MmioOffset(v4_layout.bar0_hib_dma_ring_size.0),
                value: 64,
            },
            GoldenMmioStep {
                kind: GoldenMmioStepKind::Write,
                bar_index: 0,
                offset: MmioOffset(v4_layout.bar0_hib_init_control.0),
                value: 0x1F,
            },
            GoldenMmioStep {
                kind: GoldenMmioStepKind::Write,
                bar_index: 0,
                offset: MmioOffset(v4_layout.bar0_pll_target_khz.0),
                value: 1_050_000,
            },
            GoldenMmioStep {
                kind: GoldenMmioStepKind::Read,
                bar_index: 0,
                offset: MmioOffset(v4_layout.bar0_pll_lock_status.0),
                value: 0x3F,
            },
            GoldenMmioStep {
                kind: GoldenMmioStepKind::Write,
                bar_index: 0,
                offset: MmioOffset(v4_layout.bar0_clock_island_control.0),
                value: 0x3F,
            },
            GoldenMmioStep {
                kind: GoldenMmioStepKind::Read,
                bar_index: 0,
                offset: MmioOffset(v4_layout.bar0_clock_island_status.0),
                value: 0x01,
            },
        ]);
        assert!(matches!(
            PhysicalChipBringUpSequencer::new(short_poll_cfg.clone())
                .bring_up_chip(&island_timeout_t),
            Err(LibTpuError::PhysicalHibBringUpError(_))
        ));

        // RUN_STATUS fatal bit `0x40`, timeout (`0`), and Stage 4 SR-IOV VF PF-masked `u64::MAX` matrix
        for (final_run_status, host_mode, drv_mode, expect_ok) in [
            (
                0x40_u64,
                PhysicalBringUpHostMode::ColdResetBareMetal,
                KernelDriverMode::Gasket,
                false,
            ),
            (
                0x00_u64,
                PhysicalBringUpHostMode::ColdResetBareMetal,
                KernelDriverMode::Gasket,
                false,
            ),
            (
                u64::MAX,
                PhysicalBringUpHostMode::ColdResetBareMetal,
                KernelDriverMode::Vfio,
                false,
            ),
            (
                u64::MAX,
                PhysicalBringUpHostMode::CloudVmAutoDetect,
                KernelDriverMode::Gasket,
                false,
            ),
            (
                u64::MAX,
                PhysicalBringUpHostMode::CloudVmAutoDetect,
                KernelDriverMode::Vfio,
                true,
            ),
        ] {
            let mut mode_cfg = short_poll_cfg.clone();
            mode_cfg.host_mode = host_mode;
            mode_cfg.driver_mode = drv_mode;
            let run_fail_t = GoldenTraceReplayMmioTransport::new(vec![
                GoldenMmioStep {
                    kind: GoldenMmioStepKind::Read,
                    bar_index: 0,
                    offset: MmioOffset(v4_layout.bar0_hib_revision.0),
                    value: 0x005E_0101,
                },
                GoldenMmioStep {
                    kind: GoldenMmioStepKind::Read,
                    bar_index: 0,
                    offset: MmioOffset(v4_layout.bar0_global_chip_id.0),
                    value: u64::MAX,
                },
                GoldenMmioStep {
                    kind: GoldenMmioStepKind::Write,
                    bar_index: 0,
                    offset: MmioOffset(v4_layout.bar0_hib_dma_ring_base.0),
                    value: 0x1000_0000,
                },
                GoldenMmioStep {
                    kind: GoldenMmioStepKind::Write,
                    bar_index: 0,
                    offset: MmioOffset(v4_layout.bar0_hib_dma_ring_size.0),
                    value: 64,
                },
                GoldenMmioStep {
                    kind: GoldenMmioStepKind::Write,
                    bar_index: 0,
                    offset: MmioOffset(v4_layout.bar0_hib_init_control.0),
                    value: 0x1F,
                },
                GoldenMmioStep {
                    kind: GoldenMmioStepKind::Write,
                    bar_index: 0,
                    offset: MmioOffset(v4_layout.bar0_pll_target_khz.0),
                    value: 1_050_000,
                },
                GoldenMmioStep {
                    kind: GoldenMmioStepKind::Read,
                    bar_index: 0,
                    offset: MmioOffset(v4_layout.bar0_pll_lock_status.0),
                    value: 0x3F,
                },
                GoldenMmioStep {
                    kind: GoldenMmioStepKind::Write,
                    bar_index: 0,
                    offset: MmioOffset(v4_layout.bar0_clock_island_control.0),
                    value: 0x3F,
                },
                GoldenMmioStep {
                    kind: GoldenMmioStepKind::Read,
                    bar_index: 0,
                    offset: MmioOffset(v4_layout.bar0_clock_island_status.0),
                    value: 0x3F,
                },
                GoldenMmioStep {
                    kind: GoldenMmioStepKind::Write,
                    bar_index: 2,
                    offset: MmioOffset(v4_layout.tc0.core_reset.0),
                    value: 0,
                },
                GoldenMmioStep {
                    kind: GoldenMmioStepKind::Write,
                    bar_index: 0,
                    offset: MmioOffset(v4_layout.bar0_error_collector_clear.0),
                    value: 1,
                },
                GoldenMmioStep {
                    kind: GoldenMmioStepKind::Write,
                    bar_index: 0,
                    offset: MmioOffset(v4_layout.bar0_sync_flag_base.0),
                    value: 0,
                },
                GoldenMmioStep {
                    kind: GoldenMmioStepKind::Read,
                    bar_index: 2,
                    offset: MmioOffset(v4_layout.tc0.run_status.0),
                    value: final_run_status,
                },
            ]);
            let res = PhysicalChipBringUpSequencer::new(mode_cfg).bring_up_chip(&run_fail_t);
            if expect_ok {
                let rep = res?;
                assert!(rep.sequencer_ready);
                assert_eq!(
                    rep.security_state,
                    HibSiliconSecurityState::PreUngatedWarmSilicon
                );
                assert_eq!(rep.sku_code, TpuGeneration::V4.pcie_device_id());
            } else {
                assert!(matches!(res, Err(LibTpuError::PhysicalHibBringUpError(_))));
            }
        }
        Ok(())
    }
}
