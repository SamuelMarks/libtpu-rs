//! Linux `sysfs` `PCIe` hardware discovery and TPU topology descriptors.
//!
//! Provides [`PciDeviceEnumerator`], [`scan_sysfs_pci_tpu_devices`], [`DeviceSpec`], and [`TopologySpec`].

use crate::error::{LibTpuError, LibTpuResult};
use crate::types::{
    ChipCoordinates, ChipId, CoreId, DeviceId, HostId, LocalHardwareId, NvmeCmbBarOffset,
    PciBdfAddress, PciDeviceId, PciVendorId, PcieAcsCapabilityFlags, PcieP2pDistanceClass,
    ProcessIndex, TpuGeneration,
};

/// Kernel driver mode used by `hal::LinuxDeviceHal`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KernelDriverMode {
    /// Legacy `/dev/accel*` Gasket kernel driver.
    Gasket,
    /// Modern `/dev/vfio/vfio` user-space `PCIe` IOMMU driver.
    Vfio,
}

/// Type alias matching the `sysfs` `PCIe` scanner name (`PciSysfsScanner`).
pub type PciSysfsScanner = PciDeviceEnumerator;

/// Discovered `PCIe` Google Cloud TPU device descriptor from `/sys/bus/pci/devices/*`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscoveredPciTpuDevice {
    /// `PCIe` BDF slot name (e.g., `"0000:00:04.0"`).
    pub bdf_slot: String,
    /// `PCIe` Vendor ID (`0x1ae0`).
    pub vendor_id: PciVendorId,
    /// `PCIe` Device ID (`0x0027`, `0x0056`, `0x005e`, `0x0062`, `0x0063`, `0x006f`, `0x0076`).
    pub device_id: PciDeviceId,
    /// Detected TPU architecture generation.
    pub generation: TpuGeneration,
    /// Detected kernel driver binding mode (`Gasket` or `Vfio`).
    pub driver_mode: KernelDriverMode,
    /// Device node path (e.g., `"/dev/accel0"` or `"/dev/vfio/0"`).
    pub device_node_path: String,
    /// Optional IOMMU group number resolved from `/sys/bus/pci/devices/<bdf>/iommu_group`.
    pub iommu_group_id: Option<u32>,
    /// NUMA node affinity parsed from `/sys/bus/pci/devices/<bdf>/numa_node` (`0` default).
    pub numa_node: i32,
    /// BAR0 CSR physical base address parsed from `/sys/bus/pci/devices/<bdf>/resource` (`0` if unavailable).
    pub bar0_phys_addr: u64,
    /// BAR0 CSR aperture byte size parsed from `resource` or `/sys/class/accel/accel*/bar_size`.
    pub bar0_size: u64,
    /// Gasket `mmap` cookie offset in bytes for BAR0 (`0x0` default, parsed from `bar_offsets`).
    pub bar0_mmap_offset: u64,
    /// BAR2 HBM/DeepSea CSR physical base address parsed from `/sys/bus/pci/devices/<bdf>/resource` (`0` if unavailable).
    pub bar2_phys_addr: u64,
    /// BAR2 HBM/VMEM aperture byte size parsed from `resource` (`0` on `v5e`/`v5p`/`v6e` VFIO).
    pub bar2_size: u64,
    /// Gasket `mmap` cookie offset in bytes for BAR2 (`0x1000_0000` default, parsed from `bar_offsets`).
    pub bar2_mmap_offset: u64,
    /// BAR4 64-bit HIB/PCIe management physical base address parsed from `resource` (`16 MiB` on `v5e`/`v5p`/`v6e`).
    pub bar4_phys_addr: u64,
    /// BAR4 64-bit HIB/PCIe management aperture byte size parsed from `resource` (`0` on `v4` Gasket).
    pub bar4_size: u64,
    /// Optional `mmap` cookie offset in bytes for BAR4 (`0x4000_0000` default when unprobed by `VFIO`).
    pub bar4_mmap_offset: u64,
    /// Kernel driver version string parsed from `/sys/class/accel/accel*/driver_version`.
    pub driver_version: String,
    /// Hardware chip model string parsed from `/sys/class/accel/accel*/chip_model`.
    pub chip_model: String,
    /// Whether an active process currently owns the accelerator device (`is_device_owned != 0`).
    pub is_device_owned: bool,
}

/// Linux `sysfs` `PCIe` hardware enumerator for Google Cloud TPU ASICs (`0x1ae0`).
#[derive(Debug, Clone, Copy, Default)]
pub struct PciDeviceEnumerator;

/// Joins a `PCIe` BDF slot identifier onto `devices_dir`, preserving `:` on POSIX `sysfs`.
///
/// # Arguments
///
/// * `devices_dir` - Parent `sysfs` `devices` directory.
/// * `bdf` - `PCIe` BDF slot identifier (e.g., `"0000:81:00.0"`).
#[cfg(not(windows))]
fn join_sysfs_bdf_dir(devices_dir: &std::path::Path, bdf: &str) -> std::path::PathBuf {
    devices_dir.join(bdf)
}

/// Joins a `PCIe` BDF slot identifier onto `devices_dir`, translating `:` to `-` on Windows NTFS
/// where `:` is reserved for drive letters and Alternate Data Streams (`ERROR_INVALID_NAME`).
///
/// # Arguments
///
/// * `devices_dir` - Parent `sysfs` `devices` directory.
/// * `bdf` - `PCIe` BDF slot identifier (e.g., `"0000:81:00.0"`).
#[cfg(windows)]
fn join_sysfs_bdf_dir(devices_dir: &std::path::Path, bdf: &str) -> std::path::PathBuf {
    devices_dir.join(bdf.replace(':', "-"))
}

impl PciDeviceEnumerator {
    /// Maps a Google `PCIe` Device ID (`0x1ae0:<device_id>`) to its [`TpuGeneration`].
    ///
    /// # Arguments
    ///
    /// * `device_id` - 16-bit `PCIe` Device ID.
    #[must_use]
    pub const fn generation_from_pci_device_id(device_id: PciDeviceId) -> Option<TpuGeneration> {
        match device_id.0 {
            0x0027 => Some(TpuGeneration::V3),
            0x0056 => Some(TpuGeneration::V4Lite),
            0x005e => Some(TpuGeneration::V4),
            0x0062 => Some(TpuGeneration::V5p),
            0x0063 => Some(TpuGeneration::V5e),
            0x006f => Some(TpuGeneration::V6e),
            0x0073 | 0x0076 | 0x007f => Some(TpuGeneration::V7x),
            _ => None,
        }
    }

    /// Maps a Google `PCIe` Device ID and optional Subsystem Device ID (`0x004e` = `V2`, `0x004f` = `V3`)
    /// to its [`TpuGeneration`].
    ///
    /// # Arguments
    ///
    /// * `device_id` - 16-bit `PCIe` Device ID.
    /// * `subsystem_device_id` - Optional 16-bit `PCIe` Subsystem Device ID.
    #[must_use]
    pub const fn generation_from_pci_ids(
        device_id: PciDeviceId,
        subsystem_device_id: Option<u16>,
    ) -> Option<TpuGeneration> {
        if device_id.0 == 0x0027 {
            return match subsystem_device_id {
                Some(0x004e) => Some(TpuGeneration::V2),
                _ => Some(TpuGeneration::V3),
            };
        }
        Self::generation_from_pci_device_id(device_id)
    }

    /// Parses a hexadecimal `sysfs` attribute string such as `"0x1ae0"` into a `u16`.
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw contents of a `sysfs` `vendor` or `device` file.
    #[must_use]
    pub fn parse_hex_u16(raw: &str) -> Option<u16> {
        let trimmed = raw.trim().trim_start_matches("0x").trim_start_matches("0X");
        u16::from_str_radix(trimmed, 16).ok()
    }

    /// Parses `(phys_start, size_bytes)` from a Linux `/sys/bus/pci/devices/<bdf>/resource` text
    /// where each line has format `0x<start> 0x<end> 0x<flags>`.
    ///
    /// # Arguments
    ///
    /// * `resource_text` - Contents of `<sysfs>/<bdf>/resource`.
    /// * `bar_index` - Zero-based PCI BAR line index (`0` = BAR0, `2` = BAR2).
    #[must_use]
    pub fn parse_sysfs_resource_bar_range(
        resource_text: &str,
        bar_index: usize,
    ) -> Option<(u64, u64)> {
        let line = resource_text.lines().nth(bar_index)?.trim();
        let mut parts = line.split_whitespace();
        let start_str = parts
            .next()?
            .trim_start_matches("0x")
            .trim_start_matches("0X");
        let end_str = parts
            .next()?
            .trim_start_matches("0x")
            .trim_start_matches("0X");
        let start = u64::from_str_radix(start_str, 16).ok()?;
        let end = u64::from_str_radix(end_str, 16).ok()?;
        if end > start {
            Some((start, end - start + 1))
        } else {
            None
        }
    }

    /// Parses a BAR aperture size in bytes from a Linux `/sys/bus/pci/devices/<bdf>/resource` text
    /// where each line has format `0x<start> 0x<end> 0x<flags>`.
    ///
    /// # Arguments
    ///
    /// * `resource_text` - Contents of `<sysfs>/<bdf>/resource`.
    /// * `bar_index` - Zero-based PCI BAR line index (`0` = BAR0, `2` = BAR2).
    #[must_use]
    pub fn parse_sysfs_resource_bar_size(resource_text: &str, bar_index: usize) -> Option<u64> {
        Self::parse_sysfs_resource_bar_range(resource_text, bar_index).map(|(_, sz)| sz)
    }

    /// Parses Gasket `(bar0_mmap_offset, bar2_mmap_offset)` cookies from `/sys/class/accel/accel<idx>/bar_offsets` where each line has format `<bar_index>: 0x<hex_offset>`
    ///
    /// (e.g. `0: 0x0`, `2: 0x10000000`).
    ///
    /// # Arguments
    ///
    /// * `bar_offsets_text` - Raw contents of `bar_offsets`.
    #[must_use]
    pub fn parse_accel_bar_offsets(bar_offsets_text: &str) -> (u64, u64) {
        let mut bar0_off = 0_u64;
        let mut bar2_off = 0x1000_0000_u64;
        for line in bar_offsets_text.lines() {
            let Some((idx_part, val_part)) = line.split_once(':') else {
                continue;
            };
            let Ok(bar_idx) = idx_part.trim().parse::<u32>() else {
                continue;
            };
            let trimmed = val_part.trim();
            let parsed = trimmed
                .strip_prefix("0x")
                .or_else(|| trimmed.strip_prefix("0X"))
                .map_or_else(
                    || trimmed.parse::<u64>().ok(),
                    |hex| u64::from_str_radix(hex, 16).ok(),
                );
            if let Some(off) = parsed {
                match bar_idx {
                    0 => bar0_off = off,
                    2 => bar2_off = off,
                    _ => {}
                }
            }
        }
        (bar0_off, bar2_off)
    }

    /// Scans a `sysfs` PCI devices directory (e.g., `/sys/bus/pci/devices`), `/dev` root,
    ///
    /// and optional `/sys/class/accel` directory to discover all attached Google Cloud TPU `PCIe` functions.
    ///
    /// # Arguments
    ///
    /// * `sysfs_pci_dir` - Path to `/sys/bus/pci/devices`.
    /// * `dev_root` - Path to `/dev`.
    #[must_use]
    pub fn scan_sysfs(
        sysfs_pci_dir: &std::path::Path,
        dev_root: &std::path::Path,
    ) -> Vec<DiscoveredPciTpuDevice> {
        let accel_root = if sysfs_pci_dir == std::path::Path::new("/sys/bus/pci/devices") {
            std::path::PathBuf::from("/sys/class/accel")
        } else {
            dev_root.join("__sys_class_accel")
        };
        Self::scan_sysfs_with_accel(sysfs_pci_dir, dev_root, &accel_root)
    }

    /// Reads `(driver_version, chip_model, is_device_owned)` from `/sys/class/accel/accel<idx>`.
    ///
    /// # Arguments
    ///
    /// * `accel_dir` - Path to `/sys/class/accel/accel<idx>`.
    /// * `generation` - Fallback [`TpuGeneration`] when `chip_model` is absent or empty.
    fn read_accel_sysfs_metadata(
        accel_dir: &std::path::Path,
        generation: TpuGeneration,
    ) -> (String, String, bool) {
        let driver_version = std::fs::read_to_string(accel_dir.join("driver_version"))
            .map_or_else(|_| String::from("1.0"), |s| String::from(s.trim()));
        let chip_model = std::fs::read_to_string(accel_dir.join("chip_model")).map_or_else(
            |_| generation.to_string(),
            |s| {
                let trimmed = s.trim();
                if trimmed.is_empty() {
                    generation.to_string()
                } else {
                    String::from(trimmed)
                }
            },
        );
        let write_open_busy = std::fs::read_to_string(accel_dir.join("write_open_count"))
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .is_some_and(|cnt| cnt > 0);
        let is_device_owned = write_open_busy
            || std::fs::read_to_string(accel_dir.join("is_device_owned"))
                .is_ok_and(|s| s.trim() == "1");
        (driver_version, chip_model, is_device_owned)
    }

    /// Probes BAR0/BAR2/BAR4 physical base addresses, sizes, and `mmap` offsets for a `sysfs` slot.
    ///
    /// # Arguments
    ///
    /// * `pci_slot_path` - Path to `/sys/bus/pci/devices/<bdf>`.
    /// * `accel_dir` - Path to `/sys/class/accel/accel<idx>`.
    /// * `generation` - Detected [`TpuGeneration`].
    #[allow(clippy::type_complexity)]
    fn probe_slot_bar_geometry(
        pci_slot_path: &std::path::Path,
        accel_dir: &std::path::Path,
        generation: TpuGeneration,
    ) -> (u64, u64, u64, u64, u64, u64, u64, u64, u64) {
        let resource_text =
            std::fs::read_to_string(pci_slot_path.join("resource")).unwrap_or_default();
        let has_pci_resource_table = resource_text.lines().count() >= 5;
        let bar0_range = Self::parse_sysfs_resource_bar_range(&resource_text, 0);
        let bar0_phys_addr = bar0_range.map_or(0, |(start, _)| start);
        let bar0_size = bar0_range
            .map(|(_, sz)| sz)
            .or_else(|| {
                std::fs::read_to_string(accel_dir.join("bar_size"))
                    .ok()
                    .and_then(|s| s.trim().parse::<u64>().ok())
            })
            .unwrap_or(0x0010_0000);
        let bar2_range = Self::parse_sysfs_resource_bar_range(&resource_text, 2);
        let bar2_phys_addr = bar2_range.map_or(0, |(start, _)| start);
        let bar2_size = bar2_range.map_or_else(
            || {
                if has_pci_resource_table {
                    0
                } else {
                    generation.hbm_capacity_bytes_per_chip().0 as u64
                }
            },
            |(_, sz)| sz,
        );
        let bar4_range = Self::parse_sysfs_resource_bar_range(&resource_text, 4);
        let bar4_phys_addr = bar4_range.map_or(0, |(start, _)| start);
        let bar4_size = bar4_range.map_or(0, |(_, sz)| sz);
        let bar_offsets_text =
            std::fs::read_to_string(accel_dir.join("bar_offsets")).unwrap_or_default();
        let (bar0_mmap_offset, bar2_mmap_offset) = Self::parse_accel_bar_offsets(&bar_offsets_text);
        let bar4_mmap_offset = 0x4000_0000_u64;
        (
            bar0_phys_addr,
            bar0_size,
            bar0_mmap_offset,
            bar2_phys_addr,
            bar2_size,
            bar2_mmap_offset,
            bar4_phys_addr,
            bar4_size,
            bar4_mmap_offset,
        )
    }

    /// Resolves `(KernelDriverMode, device_node_path)` for a `sysfs` `PCIe` slot.
    ///
    /// # Arguments
    ///
    /// * `pci_slot_path` - Path to `/sys/bus/pci/devices/<bdf>`.
    /// * `dev_root` - Path to `/dev`.
    /// * `idx` - Zero-based discovered TPU chip index.
    /// * `iommu_group_id` - Optional IOMMU group number.
    fn resolve_driver_mode_and_node(
        pci_slot_path: &std::path::Path,
        dev_root: &std::path::Path,
        idx: usize,
        iommu_group_id: Option<u32>,
    ) -> (KernelDriverMode, String) {
        let vfio_grp = iommu_group_id.unwrap_or_else(|| u32::try_from(idx).unwrap_or(0));
        let driver_is_vfio = pci_slot_path.join("vfio").exists()
            || pci_slot_path.join("vfio-dev").exists()
            || std::fs::read_link(pci_slot_path.join("driver"))
                .ok()
                .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
                .is_some_and(|name| name.contains("vfio"));
        if driver_is_vfio {
            (
                KernelDriverMode::Vfio,
                dev_root
                    .join("vfio")
                    .join(vfio_grp.to_string())
                    .to_string_lossy()
                    .into_owned(),
            )
        } else {
            (
                KernelDriverMode::Gasket,
                dev_root
                    .join(format!("accel{idx}"))
                    .to_string_lossy()
                    .into_owned(),
            )
        }
    }

    /// Scans a `sysfs` PCI devices directory, `/dev` root, and `/sys/class/accel` directory.
    ///
    /// # Arguments
    ///
    /// * `sysfs_pci_dir` - Path to `/sys/bus/pci/devices`.
    /// * `dev_root` - Path to `/dev`.
    /// * `sysfs_accel_dir` - Path to `/sys/class/accel`.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn scan_sysfs_with_accel(
        sysfs_pci_dir: &std::path::Path,
        dev_root: &std::path::Path,
        sysfs_accel_dir: &std::path::Path,
    ) -> Vec<DiscoveredPciTpuDevice> {
        let Ok(entries) = std::fs::read_dir(sysfs_pci_dir) else {
            return Vec::new();
        };
        let mut slot_paths: Vec<std::path::PathBuf> =
            entries.filter_map(|e| e.ok().map(|d| d.path())).collect();
        slot_paths.sort();

        let mut discovered = Vec::new();
        for path in slot_paths {
            let vendor_str = std::fs::read_to_string(path.join("vendor")).unwrap_or_default();
            let device_str = std::fs::read_to_string(path.join("device")).unwrap_or_default();
            let Some(vendor_raw) = Self::parse_hex_u16(&vendor_str).filter(|&v| v == 0x1ae0) else {
                continue;
            };
            let Some(device_raw) = Self::parse_hex_u16(&device_str) else {
                continue;
            };
            let subsys_raw = std::fs::read_to_string(path.join("subsystem_device"))
                .ok()
                .and_then(|s| Self::parse_hex_u16(&s));
            let pci_dev_id = PciDeviceId(device_raw);
            let Some(generation) = Self::generation_from_pci_ids(pci_dev_id, subsys_raw) else {
                continue;
            };
            let idx = discovered.len();
            let bdf_slot = path
                .file_name()
                .map_or_else(String::new, |s| s.to_string_lossy().into_owned());
            let iommu_group_id = std::fs::read_link(path.join("iommu_group"))
                .ok()
                .and_then(|target| {
                    target
                        .file_name()
                        .and_then(|n| n.to_string_lossy().parse::<u32>().ok())
                })
                .or_else(|| {
                    std::fs::read_to_string(path.join("iommu_group"))
                        .ok()
                        .and_then(|s| s.trim().parse::<u32>().ok())
                });
            let numa_node = std::fs::read_to_string(path.join("numa_node"))
                .ok()
                .and_then(|s| s.trim().parse::<i32>().ok())
                .unwrap_or(0)
                .max(0);
            let class_accel_dir = sysfs_accel_dir.join(format!("accel{idx}"));
            let slot_accel_dir = path.join("accel").join(format!("accel{idx}"));
            let accel_dir = if class_accel_dir.exists() || !slot_accel_dir.exists() {
                class_accel_dir
            } else {
                slot_accel_dir
            };
            let (
                bar0_phys_addr,
                bar0_size,
                bar0_mmap_offset,
                bar2_phys_addr,
                bar2_size,
                bar2_mmap_offset,
                bar4_phys_addr,
                bar4_size,
                bar4_mmap_offset,
            ) = Self::probe_slot_bar_geometry(&path, &accel_dir, generation);
            let (driver_version, chip_model, is_device_owned) =
                Self::read_accel_sysfs_metadata(&accel_dir, generation);
            let (driver_mode, device_node_path) =
                Self::resolve_driver_mode_and_node(&path, dev_root, idx, iommu_group_id);
            discovered.push(DiscoveredPciTpuDevice {
                bdf_slot,
                vendor_id: PciVendorId(vendor_raw),
                device_id: pci_dev_id,
                generation,
                driver_mode,
                device_node_path,
                iommu_group_id,
                numa_node,
                bar0_phys_addr,
                bar0_size,
                bar0_mmap_offset,
                bar2_phys_addr,
                bar2_size,
                bar2_mmap_offset,
                bar4_phys_addr,
                bar4_size,
                bar4_mmap_offset,
                driver_version,
                chip_model,
                is_device_owned,
            });
        }
        discovered
    }

    /// Convenience wrapper discovering TPU devices from a virtual `sysfs` PCI devices directory.
    ///
    /// # Arguments
    ///
    /// * `sysfs_pci_dir` - Path to `/sys/bus/pci/devices` (or virtual test directory).
    #[must_use]
    pub fn discover_from_sysfs_root(
        sysfs_pci_dir: &std::path::Path,
    ) -> Vec<DiscoveredPciTpuDevice> {
        Self::scan_sysfs(sysfs_pci_dir, std::path::Path::new("/dev"))
    }

    /// Scans `PCIe` Extended Configuration Space (`0x100..0x1000`) for Capability `0x000D` (`PCI_EXT_CAP_ID_ACS`) and decodes its 16-bit `ACS Control` register into
    ///
    /// [`PcieAcsCapabilityFlags`].
    ///
    /// # Arguments
    ///
    /// * `cfg_bytes` - Raw `PCIe` configuration space bytes read from `/sys/bus/pci/devices/<bdf>/config`.
    #[must_use]
    pub fn parse_pcie_acs_capability_flags(cfg_bytes: &[u8]) -> Option<PcieAcsCapabilityFlags> {
        let mut off = 0x100_usize;
        let mut hops = 0_usize;
        while hops < 48 {
            let cap_window = cfg_bytes.get(off..off.saturating_add(8))?;
            let hdr = u32::from_le_bytes([
                cap_window.first().copied().unwrap_or(0),
                cap_window.get(1).copied().unwrap_or(0),
                cap_window.get(2).copied().unwrap_or(0),
                cap_window.get(3).copied().unwrap_or(0),
            ]);
            if hdr == 0 || hdr == u32::MAX {
                break;
            }
            let cap_id = u16::try_from(hdr & 0xFFFF).unwrap_or(0);
            if cap_id == crate::registers::PCI_EXT_CAP_ID_ACS {
                let acs_ctrl = u16::from_le_bytes([
                    cap_window.get(6).copied().unwrap_or(0),
                    cap_window.get(7).copied().unwrap_or(0),
                ]);
                return Some(PcieAcsCapabilityFlags::from_bits_truncate(acs_ctrl));
            }
            let next_off = usize::try_from((hdr >> 20) & 0xFFC).unwrap_or(0);
            if next_off < 0x100 || next_off == off {
                break;
            }
            off = next_off;
            hops += 1;
        }
        None
    }

    /// Walks `<sysfs_root>/bus/pci/devices/<bdf>` and its upstream `PCIe` switch/bridge chain,
    /// returning decoded [`PcieAcsBridgeHop`] entries in endpoint-to-root order.
    ///
    /// # Arguments
    ///
    /// * `sysfs_root` - Root `sysfs` path (e.g., `Path::new("/sys")`).
    /// * `bdf` - Endpoint `PCIe` BDF slot string (e.g., `"0000:81:00.0"`).
    #[must_use]
    pub fn inspect_upstream_acs_bridge_chain(
        sysfs_root: &std::path::Path,
        bdf: &str,
    ) -> Vec<PcieAcsBridgeHop> {
        let devices_dir = sysfs_root.join("bus").join("pci").join("devices");
        let slot_dir = join_sysfs_bdf_dir(&devices_dir, bdf);
        if !slot_dir.exists() {
            return Vec::new();
        }
        let mut hops = Vec::new();
        let endpoint_flags = std::fs::read(slot_dir.join("config"))
            .ok()
            .and_then(|cfg| Self::parse_pcie_acs_capability_flags(&cfg))
            .unwrap_or_else(PcieAcsCapabilityFlags::empty);
        hops.push(PcieAcsBridgeHop {
            bdf_slot: String::from(bdf),
            acs_flags: endpoint_flags,
        });
        if let Ok(switch_text) = std::fs::read_to_string(slot_dir.join("parent_switch")) {
            for token in switch_text.split([',', '\n', ' ', '\t']) {
                let bridge_bdf = token.trim();
                if bridge_bdf.is_empty() || bridge_bdf == bdf {
                    continue;
                }
                let bridge_cfg = join_sysfs_bdf_dir(&devices_dir, bridge_bdf).join("config");
                let bridge_flags = std::fs::read(bridge_cfg)
                    .ok()
                    .and_then(|cfg| Self::parse_pcie_acs_capability_flags(&cfg))
                    .unwrap_or_else(PcieAcsCapabilityFlags::empty);
                hops.push(PcieAcsBridgeHop {
                    bdf_slot: String::from(bridge_bdf),
                    acs_flags: bridge_flags,
                });
            }
        }
        hops
    }

    /// Probes `<peer_slot_dir>/p2pmem/` for an `nvme-pci` Controller Memory Buffer (`CMB`) BAR offset.
    ///
    /// # Arguments
    ///
    /// * `peer_slot_dir` - Path to `/sys/bus/pci/devices/<nvme_bdf>`.
    #[must_use]
    pub fn probe_nvme_cmb_bar_offset(peer_slot_dir: &std::path::Path) -> Option<NvmeCmbBarOffset> {
        let p2pmem_dir = peer_slot_dir.join("p2pmem");
        if !p2pmem_dir.exists() {
            return None;
        }
        if let Ok(raw_off) = std::fs::read_to_string(p2pmem_dir.join("cmb_bar_offset")) {
            let trimmed = raw_off.trim();
            let parsed = trimmed
                .strip_prefix("0x")
                .or_else(|| trimmed.strip_prefix("0X"))
                .map_or_else(
                    || trimmed.parse::<u64>().ok(),
                    |hex| u64::from_str_radix(hex, 16).ok(),
                );
            if let Some(off) = parsed {
                return Some(NvmeCmbBarOffset(off));
            }
        }
        let available_bytes = std::fs::read_to_string(p2pmem_dir.join("available"))
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(0);
        (available_bytes > 0).then_some(NvmeCmbBarOffset(0))
    }

    /// Returns `true` when `<peer_slot_dir>` exposes an `RDMA` NIC supporting `ibv_reg_dmabuf_mr`
    /// (`infiniband/` directory or `rdma_dmabuf_mr == 1`).
    ///
    /// # Arguments
    ///
    /// * `peer_slot_dir` - Path to `/sys/bus/pci/devices/<nic_bdf>`.
    #[must_use]
    pub fn probe_rdma_dmabuf_peer_capable(peer_slot_dir: &std::path::Path) -> bool {
        peer_slot_dir.join("infiniband").exists()
            || std::fs::read_to_string(peer_slot_dir.join("rdma_dmabuf_mr"))
                .is_ok_and(|s| s.trim() == "1")
    }

    /// Parses the standard `PCIe` Express Capability (`PCI_CAP_ID_EXP == 0x10`) `PCI_EXP_LNKSTA`
    /// register (`+0x12`) from `cfg_bytes` into `(PcieLinkSpeedGen, negotiated_lane_width)`.
    ///
    /// # Arguments
    ///
    /// * `cfg_bytes` - Raw `PCIe` configuration space bytes (`>= 0x40` bytes).
    #[must_use]
    pub fn parse_pcie_link_speed_and_width(
        cfg_bytes: &[u8],
    ) -> Option<(libtpu_types::types::PcieLinkSpeedGen, u8)> {
        let mut cap_ptr = usize::from(cfg_bytes.get(0x34).copied()? & !3_u8);
        for _ in 0..48_usize {
            if cap_ptr < 0x40 || cap_ptr.saturating_add(0x14) > cfg_bytes.len() {
                return None;
            }
            let cap_id = cfg_bytes.get(cap_ptr).copied().unwrap_or(0);
            let next_ptr = usize::from(cfg_bytes.get(cap_ptr + 1).copied().unwrap_or(0) & !3_u8);
            if cap_id == 0x10 {
                let lo = cfg_bytes.get(cap_ptr + 0x12).copied().unwrap_or(0);
                let hi = cfg_bytes.get(cap_ptr + 0x13).copied().unwrap_or(0);
                let lnksta = u16::from_le_bytes([lo, hi]);
                let speed_code = u8::try_from(lnksta & 0x000F).unwrap_or(0);
                let width = u8::try_from((lnksta >> 4) & 0x003F).unwrap_or(0);
                let link_gen =
                    libtpu_types::types::PcieLinkSpeedGen::from_lnksta_code(speed_code).ok()?;
                if width > 0 {
                    return Some((link_gen, width));
                }
                return None;
            }
            if next_ptr == 0 || next_ptr == cap_ptr {
                break;
            }
            cap_ptr = next_ptr;
        }
        None
    }

    /// Probes `<slot_dir>` (`config` `PCI_EXP_LNKSTA` or `current_link_speed` / `current_link_width`)
    /// for negotiated `(PcieLinkSpeedGen, lane_width)`.
    ///
    /// # Arguments
    ///
    /// * `slot_dir` - Path to `/sys/bus/pci/devices/<bdf>`.
    #[must_use]
    pub fn probe_sysfs_pcie_link_status(
        slot_dir: &std::path::Path,
    ) -> Option<(libtpu_types::types::PcieLinkSpeedGen, u8)> {
        if let Ok(cfg) = std::fs::read(slot_dir.join("config"))
            && let Some(parsed) = Self::parse_pcie_link_speed_and_width(&cfg)
        {
            return Some(parsed);
        }
        let speed_txt = std::fs::read_to_string(slot_dir.join("current_link_speed")).ok()?;
        let width_txt = std::fs::read_to_string(slot_dir.join("current_link_width")).ok()?;
        let link_gen = if speed_txt.contains("64.0") {
            libtpu_types::types::PcieLinkSpeedGen::Gen6_64GT
        } else if speed_txt.contains("32.0") {
            libtpu_types::types::PcieLinkSpeedGen::Gen5_32GT
        } else if speed_txt.contains("16.0") {
            libtpu_types::types::PcieLinkSpeedGen::Gen4_16GT
        } else if speed_txt.contains("8.0") {
            libtpu_types::types::PcieLinkSpeedGen::Gen3_8GT
        } else {
            return None;
        };
        let width = width_txt.trim().parse::<u8>().ok().filter(|&w| w > 0)?;
        Some((link_gen, width))
    }

    /// Validates Linux `>= 6.2` `ACS`-cleared `PCIe` Gen4/Gen5 x16 bare-metal switch P2PDMA
    /// between `peer_bdf` and `tpu_bdf`, returning [`LibTpuError::BareMetalPcieSwitchP2pError`]
    /// when `require_p2p_dmabuf` is `true` on an `ACS`-isolated bridge or under-trained link.
    ///
    /// # Arguments
    ///
    /// * `sysfs_root` - Root `sysfs` path (e.g., `Path::new("/sys")`).
    /// * `peer_bdf` - Source `NVMe` or `RDMA` NIC `PCIe` BDF.
    /// * `tpu_bdf` - Target Cloud TPU `PCIe` BDF.
    /// * `min_gen` - Minimum required [`libtpu_types::types::PcieLinkSpeedGen`] (`Gen4_16GT` or `Gen5_32GT`).
    /// * `min_width` - Minimum required negotiated lane width (`16` for x16 line rate).
    /// * `require_p2p_dmabuf` - When `true`, enforces `ACS`-cleared switch P2P and `(min_gen, min_width)`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::BareMetalPcieSwitchP2pError`] when `require_p2p_dmabuf` is `true`
    /// and `ACS` blocks direct BAR2 P2P or link negotiation falls below `(min_gen, min_width)`.
    pub fn validate_bare_metal_gen4_gen5_switch_p2p(
        sysfs_root: &std::path::Path,
        peer_bdf: &str,
        tpu_bdf: &str,
        min_gen: libtpu_types::types::PcieLinkSpeedGen,
        min_width: u8,
        require_p2p_dmabuf: bool,
    ) -> LibTpuResult<BareMetalPcieSwitchLinkReport> {
        let topo = Self::validate_acs_p2p_switch_topology(sysfs_root, peer_bdf, tpu_bdf, false)?;
        let devices_dir = sysfs_root.join("bus").join("pci").join("devices");
        let (peer_gen, peer_w) =
            Self::probe_sysfs_pcie_link_status(&join_sysfs_bdf_dir(&devices_dir, peer_bdf))
                .unwrap_or((libtpu_types::types::PcieLinkSpeedGen::Gen4_16GT, 16));
        let (tpu_gen, tpu_w) =
            Self::probe_sysfs_pcie_link_status(&join_sysfs_bdf_dir(&devices_dir, tpu_bdf))
                .unwrap_or((libtpu_types::types::PcieLinkSpeedGen::Gen4_16GT, 16));
        let eff_gen = peer_gen.min(tpu_gen);
        let eff_width = peer_w.min(tpu_w);
        let bridge_label = topo
            .common_switch_bdf
            .clone()
            .unwrap_or_else(|| String::from("isolated_root_complex"));

        if require_p2p_dmabuf {
            if !topo.distance_class.supports_direct_bar2_p2p() {
                return Err(LibTpuError::bare_metal_pcie_switch_p2p_error(
                    String::from(peer_bdf),
                    String::from(tpu_bdf),
                    bridge_label,
                    topo.aggregate_acs_flags.bits(),
                    eff_gen as u8,
                    eff_width,
                    format!(
                        "ACS-isolated or cross-socket PCIe bridge blocks bare-metal P2P dma-buf (acs={:#06x})",
                        topo.aggregate_acs_flags.bits()
                    ),
                ));
            }
            if eff_gen < min_gen || eff_width < min_width {
                return Err(LibTpuError::bare_metal_pcie_switch_p2p_error(
                    String::from(peer_bdf),
                    String::from(tpu_bdf),
                    bridge_label,
                    topo.aggregate_acs_flags.bits(),
                    eff_gen as u8,
                    eff_width,
                    format!(
                        "Negotiated PCIe link {eff_gen} x{eff_width} is below required {min_gen} x{min_width}"
                    ),
                ));
            }
        }

        let effective_bandwidth_mbs = eff_gen.theoretical_x_bandwidth_mbs(eff_width);
        Ok(BareMetalPcieSwitchLinkReport {
            topology: topo,
            peer_link_gen: peer_gen,
            peer_link_width: peer_w,
            tpu_link_gen: tpu_gen,
            tpu_link_width: tpu_w,
            effective_bandwidth_mbs,
        })
    }

    /// Validates Linux `>= 6.2` `ACS`-cleared `PCIe` switch P2PDMA, `NVMe` CMB BAR reachability,
    /// and `RDMA` `ibv_reg_dmabuf_mr` peer reachability between `peer_bdf` and `tpu_bdf`.
    ///
    /// # Arguments
    ///
    /// * `sysfs_root` - Root `sysfs` path (e.g., `Path::new("/sys")`).
    /// * `peer_bdf` - Source `NVMe` or `RDMA` NIC `PCIe` BDF (`"0000:81:00.0"`).
    /// * `tpu_bdf` - Target Cloud TPU `PCIe` BDF (`"0000:82:00.0"`).
    /// * `strict_bare_metal_p2p` - When `true`, returns [`LibTpuError::PcieAcsP2pTopologyError`]
    ///   if an upstream bridge has blocking `ACS` flags or cross-socket host bounce is required.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::PcieAcsP2pTopologyError`] when `strict_bare_metal_p2p` is `true` and
    /// direct `PCIe` peer-to-BAR2 switch routing is blocked by `ACS` or cross-socket root isolation.
    pub fn validate_acs_p2p_switch_topology(
        sysfs_root: &std::path::Path,
        peer_bdf: &str,
        tpu_bdf: &str,
        strict_bare_metal_p2p: bool,
    ) -> LibTpuResult<PcieAcsP2pTopologyReport> {
        let devices_dir = sysfs_root.join("bus").join("pci").join("devices");
        let peer_dir = join_sysfs_bdf_dir(&devices_dir, peer_bdf);
        let tpu_dir = join_sysfs_bdf_dir(&devices_dir, tpu_bdf);
        let peer_hops = Self::inspect_upstream_acs_bridge_chain(sysfs_root, peer_bdf);
        let tpu_hops = Self::inspect_upstream_acs_bridge_chain(sysfs_root, tpu_bdf);

        let common_switch_bdf = peer_hops
            .iter()
            .skip(1)
            .find(|ph| tpu_hops.iter().skip(1).any(|th| th.bdf_slot == ph.bdf_slot))
            .map(|h| h.bdf_slot.clone());

        let mut bridge_hops = peer_hops;
        for th in tpu_hops {
            if !bridge_hops
                .iter()
                .any(|existing| existing.bdf_slot == th.bdf_slot)
            {
                bridge_hops.push(th);
            }
        }
        let aggregate_acs_flags = bridge_hops
            .iter()
            .fold(PcieAcsCapabilityFlags::empty(), |acc, h| acc | h.acs_flags);
        let blocking_hop = bridge_hops
            .iter()
            .find(|h| !h.acs_flags.permits_direct_switch_p2p())
            .map(|h| h.bdf_slot.clone());

        let raw_distance = classify_sysfs_pci_p2p_distance(sysfs_root, peer_bdf, tpu_bdf);
        let distance_class = if !aggregate_acs_flags.permits_direct_switch_p2p() {
            PcieP2pDistanceClass::CrossSocketHostBounceRequired
        } else if common_switch_bdf.is_some() && raw_distance.supports_direct_bar2_p2p() {
            PcieP2pDistanceClass::SamePciSwitchAcsCleared
        } else {
            raw_distance
        };
        let nvme_cmb_bar_offset = Self::probe_nvme_cmb_bar_offset(&peer_dir);
        let rdma_dmabuf_capable = Self::probe_rdma_dmabuf_peer_capable(&peer_dir);

        if strict_bare_metal_p2p && !distance_class.supports_direct_bar2_p2p() {
            let iommu_group = std::fs::read_to_string(tpu_dir.join("iommu_group"))
                .ok()
                .and_then(|s| s.trim().parse::<u32>().ok())
                .unwrap_or(0);
            let reason = blocking_hop.as_ref().map_or_else(
                || {
                    format!(
                        "PCIe root complex isolation between '{peer_bdf}' and '{tpu_bdf}' prevents direct BAR2 P2PDMA"
                    )
                },
                |hop_bdf| {
                    format!(
                        "Upstream PCIe bridge '{hop_bdf}' enforces blocking ACS control bits ({:#06x})",
                        aggregate_acs_flags.bits()
                    )
                },
            );
            return Err(LibTpuError::pcie_acs_p2p_topology_error(
                String::from(peer_bdf),
                String::from(tpu_bdf),
                blocking_hop.or(common_switch_bdf),
                aggregate_acs_flags.bits(),
                iommu_group,
                reason,
            ));
        }

        Ok(PcieAcsP2pTopologyReport {
            source_bdf: String::from(peer_bdf),
            target_tpu_bdf: String::from(tpu_bdf),
            common_switch_bdf,
            distance_class,
            aggregate_acs_flags,
            nvme_cmb_bar_offset,
            rdma_dmabuf_capable,
            bridge_hops,
        })
    }
}

/// Single `PCIe` endpoint or upstream switch bridge `ACS` capability observation (`PcieAcsBridgeHop`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PcieAcsBridgeHop {
    /// `PCIe` BDF slot string (e.g., `"0000:80:01.0"`).
    pub bdf_slot: String,
    /// Decoded `PCI_EXT_CAP_ID_ACS` (`0x000D`) control register flags.
    pub acs_flags: PcieAcsCapabilityFlags,
}

/// Complete Linux `>= 6.2` `ACS` bridge-chain, `NVMe` CMB BAR, and `RDMA` `ibv_reg_dmabuf_mr`
/// peer reachability report (`PcieAcsP2pTopologyReport`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PcieAcsP2pTopologyReport {
    /// Source `NVMe` or `RDMA` NIC `PCIe` BDF.
    pub source_bdf: String,
    /// Target Cloud TPU `PCIe` BDF.
    pub target_tpu_bdf: String,
    /// Shared upstream `PCIe` switch BDF when discovered.
    pub common_switch_bdf: Option<String>,
    /// Classified peer-to-BAR2 `PCIe` topology distance.
    pub distance_class: PcieP2pDistanceClass,
    /// Union of [`PcieAcsCapabilityFlags`] observed across all inspected bridge hops.
    pub aggregate_acs_flags: PcieAcsCapabilityFlags,
    /// Discovered `/sys/bus/pci/devices/<source_bdf>/p2pmem/` `NVMe` CMB BAR offset, when available.
    pub nvme_cmb_bar_offset: Option<NvmeCmbBarOffset>,
    /// Whether `<source_bdf>` exposes `ibv_reg_dmabuf_mr`-capable `RDMA` NIC peer support.
    pub rdma_dmabuf_capable: bool,
    /// Ordered endpoint and upstream bridge `ACS` hops inspected across source and TPU paths.
    pub bridge_hops: Vec<PcieAcsBridgeHop>,
}

/// Validated Linux `>= 6.2` bare-metal `PCIe` Gen4/Gen5 x16 switch link and `ACS` P2PDMA report
/// (`BareMetalPcieSwitchLinkReport`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BareMetalPcieSwitchLinkReport {
    /// Inspected `ACS` bridge-chain, `NVMe` CMB BAR, and `RDMA` peer topology report.
    pub topology: PcieAcsP2pTopologyReport,
    /// Negotiated `PCIe` generation on the source `NVMe`/`RDMA` endpoint.
    pub peer_link_gen: libtpu_types::types::PcieLinkSpeedGen,
    /// Negotiated `PCIe` lane width on the source `NVMe`/`RDMA` endpoint.
    pub peer_link_width: u8,
    /// Negotiated `PCIe` generation on the target Cloud TPU endpoint.
    pub tpu_link_gen: libtpu_types::types::PcieLinkSpeedGen,
    /// Negotiated `PCIe` lane width on the target Cloud TPU endpoint.
    pub tpu_link_width: u8,
    /// Bottleneck unidirectional payload bandwidth in `MB/s` (`31,504` Gen4 x16; `63,008` Gen5 x16).
    pub effective_bandwidth_mbs: u64,
}

/// Scans `<sysfs_root>/<bdf>` for Google Cloud TPU `PCIe` devices (`0x1ae0`) and returns sorted [`PciBdfAddress`] slots.
///
/// # Arguments
///
/// * `sysfs_root` - Path to `/sys/bus/pci/devices` (or a synthetic test directory).
///
/// # Errors
///
/// Returns [`LibTpuError::HardwareIoError`] if `sysfs_root` does not exist or cannot be read.
pub fn scan_sysfs_pci_tpu_devices(
    sysfs_root: &std::path::Path,
) -> LibTpuResult<Vec<PciBdfAddress>> {
    if !sysfs_root.exists() {
        return Err(LibTpuError::HardwareIoError {
            operation: "scan_sysfs_pci_tpu_devices",
            errno: 2,
            message: format!("sysfs root '{}' does not exist", sysfs_root.display()),
        });
    }
    let discovered = PciDeviceEnumerator::discover_from_sysfs_root(sysfs_root);
    Ok(discovered
        .iter()
        .filter_map(|dev| PciBdfAddress::parse_bdf(&dev.bdf_slot))
        .collect())
}

/// Specification for a single logical TPU device in a discovered topology.
#[derive(Debug, Clone)]
pub struct DeviceSpec {
    /// Global logical device identifier.
    pub device_id: DeviceId,
    /// Physical chip identifier.
    pub chip_id: ChipId,
    /// Core index on the physical chip.
    pub core_on_chip: CoreId,
    /// Host identifier owning this chip.
    pub host_id: HostId,
    /// PJRT process index owning this device.
    pub process_index: ProcessIndex,
    /// Local hardware ordinal on the host.
    pub local_hardware_id: LocalHardwareId,
    /// 3D torus coordinates `(x, y, z)` of the chip.
    pub chip_coords: ChipCoordinates,
    /// 3D torus coordinates `(x, y, z)` of the host.
    pub host_coords: ChipCoordinates,
    /// Whether this device is directly addressable by the current process.
    pub is_addressable: bool,
    /// TPU hardware generation.
    pub generation: TpuGeneration,
}

/// Complete TPU slice topology specification discovered by a `hal::TpuHal`.
#[derive(Debug, Clone)]
pub struct TopologySpec {
    /// Platform identifier (`"tpu"`).
    pub platform_name: String,
    /// Platform human-readable version string.
    pub platform_version: String,
    /// Hardware generation of chips in the topology.
    pub generation: TpuGeneration,
    /// 3D mesh bounds of chips across the entire slice.
    pub chip_bounds: ChipCoordinates,
    /// 3D mesh bounds of hosts across the slice.
    pub host_bounds: ChipCoordinates,
    /// Number of physical chips per host.
    pub chips_per_host: u32,
    /// Ordered list of all logical devices in the slice.
    pub devices: Vec<DeviceSpec>,
}

/// Returns `true` if the `PCIe` extended configuration space (`4096` bytes) contains an `ACS` capability (`0x000D`) whose control bits force `P2P` Upstream Forwarding or
///
/// Request Redirect.
///
/// # Arguments
///
/// * `cfg_bytes` - Raw `sysfs` `config` binary slice (`<= 4096` bytes).
#[must_use]
pub fn pcie_config_has_acs_p2p_redirect(cfg_bytes: &[u8]) -> bool {
    PciDeviceEnumerator::parse_pcie_acs_capability_flags(cfg_bytes)
        .is_some_and(|flags| !flags.permits_direct_switch_p2p())
}

/// Inspects `<sysfs_root>/bus/pci/devices/<bdf>/` (`numa_node`, `parent_switch` / canonical topology path,
///
/// and `config` `PCIe` `ACS` capability bits) to classify `(peer_bdf, tpu_bdf)` into [`PcieP2pDistanceClass`].
///
/// # Arguments
///
/// * `sysfs_root` - Root `sysfs` directory (e.g., `Path::new("/sys")`).
/// * `peer_bdf` - Source `NVMe` or `RDMA` NIC `PCIe` BDF (`"0000:81:00.0"`).
/// * `tpu_bdf` - Target Cloud TPU `PCIe` BDF (`"0000:82:00.0"`).
#[must_use]
pub fn classify_sysfs_pci_p2p_distance(
    sysfs_root: &std::path::Path,
    peer_bdf: &str,
    tpu_bdf: &str,
) -> PcieP2pDistanceClass {
    let devices_dir = sysfs_root.join("bus").join("pci").join("devices");
    let peer_dir = join_sysfs_bdf_dir(&devices_dir, peer_bdf);
    let tpu_dir = join_sysfs_bdf_dir(&devices_dir, tpu_bdf);
    if !peer_dir.exists() || !tpu_dir.exists() {
        return PcieP2pDistanceClass::CrossSocketHostBounceRequired;
    }
    let read_numa = |dir: &std::path::Path| -> i32 {
        std::fs::read_to_string(dir.join("numa_node"))
            .ok()
            .and_then(|s| s.trim().parse::<i32>().ok())
            .unwrap_or(-1)
    };
    let peer_numa = read_numa(&peer_dir);
    let tpu_numa = read_numa(&tpu_dir);
    if peer_numa >= 0 && tpu_numa >= 0 && peer_numa != tpu_numa {
        return PcieP2pDistanceClass::CrossSocketHostBounceRequired;
    }
    for dir in [&peer_dir, &tpu_dir] {
        if let Ok(cfg) = std::fs::read(dir.join("config"))
            && pcie_config_has_acs_p2p_redirect(&cfg)
        {
            return PcieP2pDistanceClass::CrossSocketHostBounceRequired;
        }
    }
    let read_switch_tag = |dir: &std::path::Path| -> Option<String> {
        if let Ok(tag) = std::fs::read_to_string(dir.join("parent_switch")) {
            let trimmed = tag.trim();
            if !trimmed.is_empty() {
                return Some(String::from(trimmed));
            }
        }
        std::fs::canonicalize(dir)
            .ok()
            .and_then(|canon| canon.parent().map(|p| p.to_string_lossy().into_owned()))
            .filter(|parent_str| !parent_str.ends_with("devices"))
    };
    if let (Some(sw_a), Some(sw_b)) = (read_switch_tag(&peer_dir), read_switch_tag(&tpu_dir))
        && sw_a == sw_b
    {
        return PcieP2pDistanceClass::SamePciSwitchAcsCleared;
    }
    if peer_numa >= 0 && peer_numa == tpu_numa {
        return PcieP2pDistanceClass::SameRootComplexPeer;
    }
    PcieP2pDistanceClass::CrossSocketHostBounceRequired
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! Unit tests for `PCIe` `ACS` bridge-chain parsing, `NVMe` CMB BAR probing, and `RDMA` peer validation.

    #[allow(clippy::wildcard_imports)]
    use super::*;

    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_phase2_pcie_acs_bridge_chain_nvme_cmb_and_rdma_validation() -> LibTpuResult<()> {
        assert_eq!(
            PciDeviceEnumerator::parse_pcie_acs_capability_flags(&[0_u8; 0x104]),
            None
        );
        assert_eq!(
            PciDeviceEnumerator::parse_pcie_acs_capability_flags(&[0_u8; 0x108]),
            None
        );
        assert_eq!(
            PciDeviceEnumerator::parse_pcie_acs_capability_flags(&[0xFF_u8; 0x108]),
            None
        );
        let mut self_loop = vec![0_u8; 0x110];
        if let Some(s) = self_loop.get_mut(0x100..0x104) {
            s.copy_from_slice(&(0x0001_u32 | (0x100_u32 << 20)).to_le_bytes());
        }
        assert_eq!(
            PciDeviceEnumerator::parse_pcie_acs_capability_flags(&self_loop),
            None
        );
        let mut max_hops = vec![0_u8; 0x100 + 50 * 8];
        for hop in 0..50_usize {
            let cur = 0x100 + hop * 8;
            let nxt = u32::try_from(cur + 8).unwrap_or(0);
            if let Some(s) = max_hops.get_mut(cur..cur + 4) {
                s.copy_from_slice(&(0x0001_u32 | (nxt << 20)).to_le_bytes());
            }
        }
        assert_eq!(
            PciDeviceEnumerator::parse_pcie_acs_capability_flags(&max_hops),
            None
        );

        let mut cfg_acs = vec![0_u8; 0x140];
        if let Some(s) = cfg_acs.get_mut(0x100..0x104) {
            s.copy_from_slice(&(0x0001_u32 | (0x120_u32 << 20)).to_le_bytes());
        }
        if let Some(s) = cfg_acs.get_mut(0x120..0x124) {
            s.copy_from_slice(&u32::from(crate::registers::PCI_EXT_CAP_ID_ACS).to_le_bytes());
        }
        let clear_bits = PcieAcsCapabilityFlags::SOURCE_VALIDATION.bits();
        if let Some(s) = cfg_acs.get_mut(0x126..0x128) {
            s.copy_from_slice(&clear_bits.to_le_bytes());
        }
        assert_eq!(
            PciDeviceEnumerator::parse_pcie_acs_capability_flags(&cfg_acs),
            Some(PcieAcsCapabilityFlags::SOURCE_VALIDATION)
        );

        let tmp = std::env::temp_dir().join(format!("libtpu_pci_acs_p2_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        assert_eq!(
            PciDeviceEnumerator::inspect_upstream_acs_bridge_chain(&tmp, "0000:ff:00.0"),
            [] as [PcieAcsBridgeHop; 0]
        );
        // Root complex isolation without bridge error branch (`strict_bare_metal_p2p = true`)
        assert!(matches!(
            PciDeviceEnumerator::validate_acs_p2p_switch_topology(
                &tmp,
                "0000:81:00.0",
                "0000:82:00.0",
                true,
            ),
            Err(LibTpuError::PcieAcsP2pTopologyError(_))
        ));

        let devs = tmp.join("bus").join("pci").join("devices");
        let switch_dir = join_sysfs_bdf_dir(&devs, "0000:80:01.0");
        let nvme_dir = join_sysfs_bdf_dir(&devs, "0000:81:00.0");
        let tpu_dir = join_sysfs_bdf_dir(&devs, "0000:82:00.0");
        for dir in [&switch_dir, &nvme_dir, &tpu_dir] {
            std::fs::create_dir_all(dir).map_err(|e| LibTpuError::HardwareIoError {
                operation: "mkdir",
                errno: 1,
                message: e.to_string(),
            })?;
        }
        let _ = std::fs::write(nvme_dir.join("numa_node"), "0\n");
        let _ = std::fs::write(tpu_dir.join("numa_node"), "0\n");
        let _ = std::fs::write(tpu_dir.join("iommu_group"), "7\n");
        let _ = std::fs::write(
            nvme_dir.join("parent_switch"),
            "0000:81:00.0, 0000:80:01.0\n",
        );
        let _ = std::fs::write(tpu_dir.join("parent_switch"), "0000:80:01.0\n");
        let _ = std::fs::write(switch_dir.join("config"), &cfg_acs);

        // NVMe CMB BAR probing branches: absent -> available=0 -> available>0 -> decimal -> hex
        assert_eq!(
            PciDeviceEnumerator::probe_nvme_cmb_bar_offset(&nvme_dir),
            None
        );
        let p2pmem = nvme_dir.join("p2pmem");
        let _ = std::fs::create_dir_all(&p2pmem);
        let _ = std::fs::write(p2pmem.join("available"), "0\n");
        assert_eq!(
            PciDeviceEnumerator::probe_nvme_cmb_bar_offset(&nvme_dir),
            None
        );
        let _ = std::fs::write(p2pmem.join("available"), "16777216\n");
        assert_eq!(
            PciDeviceEnumerator::probe_nvme_cmb_bar_offset(&nvme_dir),
            Some(NvmeCmbBarOffset(0))
        );
        let _ = std::fs::write(p2pmem.join("cmb_bar_offset"), "4096\n");
        assert_eq!(
            PciDeviceEnumerator::probe_nvme_cmb_bar_offset(&nvme_dir),
            Some(NvmeCmbBarOffset(4096))
        );
        let _ = std::fs::write(p2pmem.join("cmb_bar_offset"), "0x200000\n");
        assert_eq!(
            PciDeviceEnumerator::probe_nvme_cmb_bar_offset(&nvme_dir),
            Some(NvmeCmbBarOffset(0x0020_0000))
        );
        let _ = std::fs::write(p2pmem.join("cmb_bar_offset"), "0X400000\n");
        assert_eq!(
            PciDeviceEnumerator::probe_nvme_cmb_bar_offset(&nvme_dir),
            Some(NvmeCmbBarOffset(0x0040_0000))
        );
        let _ = std::fs::write(p2pmem.join("cmb_bar_offset"), "not_hex\n");
        assert_eq!(
            PciDeviceEnumerator::probe_nvme_cmb_bar_offset(&nvme_dir),
            Some(NvmeCmbBarOffset(0))
        );
        let _ = std::fs::write(p2pmem.join("cmb_bar_offset"), "0x200000\n");

        // RDMA NIC dmabuf probing branches
        assert!(!PciDeviceEnumerator::probe_rdma_dmabuf_peer_capable(
            &nvme_dir
        ));
        let _ = std::fs::write(nvme_dir.join("rdma_dmabuf_mr"), "1\n");
        assert!(PciDeviceEnumerator::probe_rdma_dmabuf_peer_capable(
            &nvme_dir
        ));
        let _ = std::fs::create_dir_all(nvme_dir.join("infiniband"));
        assert!(PciDeviceEnumerator::probe_rdma_dmabuf_peer_capable(
            &nvme_dir
        ));

        // Valid ACS-cleared bare-metal switch P2P report
        let ok_rep = PciDeviceEnumerator::validate_acs_p2p_switch_topology(
            &tmp,
            "0000:81:00.0",
            "0000:82:00.0",
            true,
        )?;
        assert_eq!(ok_rep.common_switch_bdf.as_deref(), Some("0000:80:01.0"));
        assert_eq!(
            ok_rep.distance_class,
            PcieP2pDistanceClass::SamePciSwitchAcsCleared
        );
        assert_eq!(
            ok_rep.nvme_cmb_bar_offset,
            Some(NvmeCmbBarOffset(0x0020_0000))
        );
        assert!(ok_rep.rdma_dmabuf_capable);

        // Blocking ACS flag (`TRANSLATION_BLOCKING | P2P_REQUEST_REDIRECT`) on upstream switch bridge
        let block_bits = (PcieAcsCapabilityFlags::TRANSLATION_BLOCKING
            | PcieAcsCapabilityFlags::P2P_REQUEST_REDIRECT)
            .bits();
        if let Some(s) = cfg_acs.get_mut(0x126..0x128) {
            s.copy_from_slice(&block_bits.to_le_bytes());
        }
        let _ = std::fs::write(switch_dir.join("config"), &cfg_acs);
        assert!(matches!(
            PciDeviceEnumerator::validate_acs_p2p_switch_topology(
                &tmp,
                "0000:81:00.0",
                "0000:82:00.0",
                true,
            ),
            Err(LibTpuError::PcieAcsP2pTopologyError(_))
        ));
        let non_strict_rep = PciDeviceEnumerator::validate_acs_p2p_switch_topology(
            &tmp,
            "0000:81:00.0",
            "0000:82:00.0",
            false,
        )?;
        assert_eq!(
            non_strict_rep.distance_class,
            PcieP2pDistanceClass::CrossSocketHostBounceRequired
        );

        let _ = std::fs::remove_dir_all(&tmp);
        Ok(())
    }

    /// Exercises partial `sysfs` BAR resource lines, sub-`0x100` extended capability offsets, endpoint `ACS` config parsing without `parent_switch`,
    ///
    /// and cross-`NUMA` shared-switch `P2P`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if temporary `sysfs` directory creation or topology validation fails.
    #[test]
    fn test_pci_sysfs_resource_bar_acs_endpoint_and_cross_numa_p2p() -> LibTpuResult<()> {
        assert_eq!(
            PciDeviceEnumerator::parse_sysfs_resource_bar_range("   \n", 0),
            None
        );
        assert_eq!(
            PciDeviceEnumerator::parse_sysfs_resource_bar_range("0x1000\n", 0),
            None
        );

        let mut low_next = vec![0_u8; 0x110];
        if let Some(s) = low_next.get_mut(0x100..0x104) {
            s.copy_from_slice(&(0x0001_u32 | (0x080_u32 << 20)).to_le_bytes());
        }
        assert_eq!(
            PciDeviceEnumerator::parse_pcie_acs_capability_flags(&low_next),
            None
        );

        let mut cfg_acs = vec![0_u8; 0x110];
        if let Some(s) = cfg_acs.get_mut(0x100..0x104) {
            s.copy_from_slice(&u32::from(crate::registers::PCI_EXT_CAP_ID_ACS).to_le_bytes());
        }
        let sv_bits = PcieAcsCapabilityFlags::SOURCE_VALIDATION.bits();
        if let Some(s) = cfg_acs.get_mut(0x106..0x108) {
            s.copy_from_slice(&sv_bits.to_le_bytes());
        }

        let tmp = std::env::temp_dir().join(format!("libtpu_pci_acs_cov_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        assert!(scan_sysfs_pci_tpu_devices(&tmp.join("missing")).is_err());

        let devs = tmp.join("bus").join("pci").join("devices");
        let switch_dir = join_sysfs_bdf_dir(&devs, "0000:80:01.0");
        let peer_dir = join_sysfs_bdf_dir(&devs, "0000:81:00.0");
        let tpu_dir = join_sysfs_bdf_dir(&devs, "0000:82:00.0");
        for dir in [&switch_dir, &peer_dir, &tpu_dir] {
            std::fs::create_dir_all(dir).map_err(|e| LibTpuError::HardwareIoError {
                operation: "mkdir",
                errno: 1,
                message: e.to_string(),
            })?;
        }
        let _ = std::fs::write(peer_dir.join("config"), &cfg_acs);

        // Endpoint `config` present + `parent_switch` absent covers endpoint closure and missing-switch branch.
        let endpoint_only =
            PciDeviceEnumerator::inspect_upstream_acs_bridge_chain(&tmp, "0000:81:00.0");
        assert_eq!(endpoint_only.len(), 1);
        assert_eq!(
            endpoint_only.first().map(|h| h.acs_flags),
            Some(PcieAcsCapabilityFlags::SOURCE_VALIDATION)
        );

        // Shared upstream switch (`common_switch_bdf.is_some()`) with cross-NUMA (`!raw_distance.supports_direct_bar2_p2p()`).
        let _ = std::fs::write(switch_dir.join("config"), &cfg_acs);
        let _ = std::fs::write(peer_dir.join("parent_switch"), "0000:80:01.0\n");
        let _ = std::fs::write(tpu_dir.join("parent_switch"), "0000:80:01.0\n");
        let _ = std::fs::write(peer_dir.join("numa_node"), "0\n");
        let _ = std::fs::write(tpu_dir.join("numa_node"), "1\n");
        let cross_rep = PciDeviceEnumerator::validate_acs_p2p_switch_topology(
            &tmp,
            "0000:81:00.0",
            "0000:82:00.0",
            false,
        )?;
        assert_eq!(cross_rep.common_switch_bdf.as_deref(), Some("0000:80:01.0"));
        assert_eq!(
            cross_rep.distance_class,
            PcieP2pDistanceClass::CrossSocketHostBounceRequired
        );

        let _ = std::fs::write(tpu_dir.join("vendor"), "0x1ae0\n");
        let _ = std::fs::write(tpu_dir.join("device"), "0x006f\n");
        let scanned = scan_sysfs_pci_tpu_devices(&devs)?;
        assert_eq!(scanned.len(), 1);

        let _ = std::fs::remove_dir_all(&tmp);
        Ok(())
    }

    /// Verifies `PCI_EXP_LNKSTA` binary config parsing, `sysfs` `current_link_speed`/`width` fallback,
    /// and `validate_bare_metal_gen4_gen5_switch_p2p` across Gen3/Gen4/Gen5/Gen6 x8/x16 and ACS failures.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] on unexpected filesystem setup or valid topology validation failure.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_post_v054_bare_metal_gen4_gen5_pcie_link_and_switch_p2p() -> LibTpuResult<()> {
        use libtpu_types::types::PcieLinkSpeedGen;

        assert_eq!(
            PciDeviceEnumerator::parse_pcie_link_speed_and_width(&[0_u8; 0x30]),
            None
        );
        let mut short_ptr = vec![0_u8; 0x60];
        if let Some(p) = short_ptr.get_mut(0x34) {
            *p = 0x20;
        }
        assert_eq!(
            PciDeviceEnumerator::parse_pcie_link_speed_and_width(&short_ptr),
            None
        );

        // Chained vendor cap (`0x09` @ `0x40` -> `0x10` PCIe Express cap @ `0x50`)
        let mut cfg_gen5_x16 = vec![0_u8; 0x80];
        if let Some(p) = cfg_gen5_x16.get_mut(0x34) {
            *p = 0x40;
        }
        if let Some(s) = cfg_gen5_x16.get_mut(0x40..0x42) {
            s.copy_from_slice(&[0x09, 0x50]);
        }
        if let Some(s) = cfg_gen5_x16.get_mut(0x50..0x52) {
            s.copy_from_slice(&[0x10, 0x00]);
        }
        let lnksta_gen5_x16: u16 = 5_u16 | (16_u16 << 4);
        if let Some(s) = cfg_gen5_x16.get_mut(0x62..0x64) {
            s.copy_from_slice(&lnksta_gen5_x16.to_le_bytes());
        }
        assert_eq!(
            PciDeviceEnumerator::parse_pcie_link_speed_and_width(&cfg_gen5_x16),
            Some((PcieLinkSpeedGen::Gen5_32GT, 16))
        );

        // Zero width (`width == 0`) & self-loop / end-of-chain without `0x10`
        let mut cfg_zero_w = cfg_gen5_x16.clone();
        if let Some(s) = cfg_zero_w.get_mut(0x62..0x64) {
            s.copy_from_slice(&5_u16.to_le_bytes());
        }
        assert_eq!(
            PciDeviceEnumerator::parse_pcie_link_speed_and_width(&cfg_zero_w),
            None
        );
        let mut cfg_no_exp = vec![0_u8; 0x70];
        if let Some(p) = cfg_no_exp.get_mut(0x34) {
            *p = 0x40;
        }
        if let Some(s) = cfg_no_exp.get_mut(0x40..0x42) {
            s.copy_from_slice(&[0x09, 0x40]);
        }
        assert_eq!(
            PciDeviceEnumerator::parse_pcie_link_speed_and_width(&cfg_no_exp),
            None
        );

        let tmp = std::env::temp_dir().join(format!("libtpu_pci_gen5_p2p_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let devs = tmp.join("bus").join("pci").join("devices");
        let switch_dir = join_sysfs_bdf_dir(&devs, "0000:80:01.0");
        let peer_dir = join_sysfs_bdf_dir(&devs, "0000:81:00.0");
        let tpu_dir = join_sysfs_bdf_dir(&devs, "0000:82:00.0");
        for dir in [&switch_dir, &peer_dir, &tpu_dir] {
            std::fs::create_dir_all(dir).map_err(|e| LibTpuError::HardwareIoError {
                operation: "mkdir",
                errno: 1,
                message: e.to_string(),
            })?;
        }
        let _ = std::fs::write(peer_dir.join("numa_node"), "0\n");
        let _ = std::fs::write(tpu_dir.join("numa_node"), "0\n");
        let _ = std::fs::write(peer_dir.join("parent_switch"), "0000:80:01.0\n");
        let _ = std::fs::write(tpu_dir.join("parent_switch"), "0000:80:01.0\n");
        let _ = std::fs::write(peer_dir.join("config"), &cfg_gen5_x16);

        // Exercise all `sysfs` `current_link_speed` / `current_link_width` branches on `tpu_dir`
        for (txt, expected) in [
            ("64.0 GT/s PCIe\n", Some((PcieLinkSpeedGen::Gen6_64GT, 16))),
            ("32.0 GT/s PCIe\n", Some((PcieLinkSpeedGen::Gen5_32GT, 16))),
            ("16.0 GT/s PCIe\n", Some((PcieLinkSpeedGen::Gen4_16GT, 16))),
            ("8.0 GT/s PCIe\n", Some((PcieLinkSpeedGen::Gen3_8GT, 16))),
            ("2.5 GT/s PCIe\n", None),
        ] {
            let _ = std::fs::write(tpu_dir.join("current_link_speed"), txt);
            let _ = std::fs::write(tpu_dir.join("current_link_width"), "16\n");
            assert_eq!(
                PciDeviceEnumerator::probe_sysfs_pcie_link_status(&tpu_dir),
                expected
            );
        }

        // Gen5 x16 bare-metal switch P2P succeeds at `63,008 MB/s`
        let _ = std::fs::write(tpu_dir.join("current_link_speed"), "32.0 GT/s PCIe\n");
        let _ = std::fs::write(tpu_dir.join("current_link_width"), "16\n");
        let ok_gen5 = PciDeviceEnumerator::validate_bare_metal_gen4_gen5_switch_p2p(
            &tmp,
            "0000:81:00.0",
            "0000:82:00.0",
            PcieLinkSpeedGen::Gen5_32GT,
            16,
            true,
        )?;
        assert_eq!(ok_gen5.effective_bandwidth_mbs, 63_008);

        // Under-trained width (`x8` < `x16`) under `require_p2p_dmabuf == true` -> `BareMetalPcieSwitchP2pError`
        let _ = std::fs::write(tpu_dir.join("current_link_width"), "8\n");
        assert!(matches!(
            PciDeviceEnumerator::validate_bare_metal_gen4_gen5_switch_p2p(
                &tmp,
                "0000:81:00.0",
                "0000:82:00.0",
                PcieLinkSpeedGen::Gen5_32GT,
                16,
                true,
            ),
            Err(LibTpuError::BareMetalPcieSwitchP2pError(_))
        ));

        // Non-strict (`require_p2p_dmabuf == false`) allows fallback inspection
        let fallback_rep = PciDeviceEnumerator::validate_bare_metal_gen4_gen5_switch_p2p(
            &tmp,
            "0000:81:00.0",
            "0000:82:00.0",
            PcieLinkSpeedGen::Gen5_32GT,
            16,
            false,
        )?;
        assert_eq!(fallback_rep.tpu_link_width, 8);

        // ACS-isolated cross-NUMA topology under `require_p2p_dmabuf == true` -> `BareMetalPcieSwitchP2pError`
        let _ = std::fs::write(tpu_dir.join("numa_node"), "1\n");
        assert!(matches!(
            PciDeviceEnumerator::validate_bare_metal_gen4_gen5_switch_p2p(
                &tmp,
                "0000:81:00.0",
                "0000:82:00.0",
                PcieLinkSpeedGen::Gen4_16GT,
                16,
                true,
            ),
            Err(LibTpuError::BareMetalPcieSwitchP2pError(_))
        ));

        let _ = std::fs::remove_dir_all(&tmp);
        Ok(())
    }

    /// Covers `parse_pcie_link_speed_and_width` capability window overflow and null `next_ptr`,
    /// `probe_sysfs_pcie_link_status` non-`PCIe` `config` fallback, and under-trained `eff_gen < min_gen`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if temporary `sysfs` setup fails.
    #[test]
    fn test_pcie_link_cap_bounds_null_next_and_gen_mismatch() -> LibTpuResult<()> {
        use libtpu_types::types::PcieLinkSpeedGen;

        // `cap_ptr >= 0x40` with `cap_ptr + 0x14 > cfg_bytes.len()`
        let mut truncated_cap = vec![0_u8; 0x50];
        if let Some(p) = truncated_cap.get_mut(0x34) {
            *p = 0x40;
        }
        assert_eq!(
            PciDeviceEnumerator::parse_pcie_link_speed_and_width(&truncated_cap),
            None
        );

        // `next_ptr == 0` end-of-chain without `PCI_CAP_ID_EXP` (`0x10`)
        let mut null_next_cap = vec![0_u8; 0x70];
        if let Some(p) = null_next_cap.get_mut(0x34) {
            *p = 0x40;
        }
        if let Some(s) = null_next_cap.get_mut(0x40..0x42) {
            s.copy_from_slice(&[0x09, 0x00]);
        }
        assert_eq!(
            PciDeviceEnumerator::parse_pcie_link_speed_and_width(&null_next_cap),
            None
        );

        let tmp =
            std::env::temp_dir().join(format!("libtpu_pci_gen_mismatch_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let devs = tmp.join("bus").join("pci").join("devices");
        let switch_dir = join_sysfs_bdf_dir(&devs, "0000:80:01.0");
        let peer_dir = join_sysfs_bdf_dir(&devs, "0000:81:00.0");
        let tpu_dir = join_sysfs_bdf_dir(&devs, "0000:82:00.0");
        for dir in [&switch_dir, &peer_dir, &tpu_dir] {
            std::fs::create_dir_all(dir).map_err(|e| LibTpuError::HardwareIoError {
                operation: "mkdir",
                errno: 1,
                message: e.to_string(),
            })?;
        }
        let _ = std::fs::write(peer_dir.join("numa_node"), "0\n");
        let _ = std::fs::write(tpu_dir.join("numa_node"), "0\n");
        let _ = std::fs::write(peer_dir.join("parent_switch"), "0000:80:01.0\n");
        let _ = std::fs::write(tpu_dir.join("parent_switch"), "0000:80:01.0\n");
        let _ = std::fs::write(peer_dir.join("current_link_speed"), "32.0 GT/s PCIe\n");
        let _ = std::fs::write(peer_dir.join("current_link_width"), "16\n");

        // Present `config` without PCIe capability falls through to `current_link_speed`/`width` (`Gen4 x16`).
        let _ = std::fs::write(tpu_dir.join("config"), &null_next_cap);
        let _ = std::fs::write(tpu_dir.join("current_link_speed"), "16.0 GT/s PCIe\n");
        let _ = std::fs::write(tpu_dir.join("current_link_width"), "16\n");
        assert_eq!(
            PciDeviceEnumerator::probe_sysfs_pcie_link_status(&tpu_dir),
            Some((PcieLinkSpeedGen::Gen4_16GT, 16))
        );

        // `eff_gen < min_gen` (`Gen4 < Gen5`) with full `x16` width triggers `BareMetalPcieSwitchP2pError`.
        assert!(matches!(
            PciDeviceEnumerator::validate_bare_metal_gen4_gen5_switch_p2p(
                &tmp,
                "0000:81:00.0",
                "0000:82:00.0",
                PcieLinkSpeedGen::Gen5_32GT,
                16,
                true,
            ),
            Err(LibTpuError::BareMetalPcieSwitchP2pError(_))
        ));

        let _ = std::fs::remove_dir_all(&tmp);
        Ok(())
    }

    /// Verifies `PciDeviceEnumerator::scan_sysfs` against the exact `v6e` (`0x1ae0:0x006f`)
    /// `vfio-pci` multi-line `resource` layout (`BAR0` `4 GiB`, `BAR2` `0` B, `BAR4` `16 MiB`, §7.1).
    #[test]
    fn test_v6e_vfio_bar0_4gib_bar2_zero_bar4_16mib_sysfs_resource() -> LibTpuResult<()> {
        let tmp = std::env::temp_dir().join(format!("libtpu_pci_v6e_bar4_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let pci_dir = tmp.join("pci");
        let dev_dir = tmp.join("dev");
        let slot = join_sysfs_bdf_dir(&pci_dir, "0000:00:04.0");
        std::fs::create_dir_all(slot.join("vfio-dev"))
            .and_then(|()| std::fs::create_dir_all(dev_dir.join("vfio")))
            .map_err(|e| LibTpuError::HardwareIoError {
                operation: "mkdir",
                errno: 1,
                message: e.to_string(),
            })?;
        let _ = std::fs::write(slot.join("vendor"), "0x1ae0\n");
        let _ = std::fs::write(slot.join("device"), "0x006f\n");
        let _ = std::fs::write(slot.join("iommu_group"), "0\n");
        let _ = std::fs::write(
            slot.join("resource"),
            "0x0000021000000000 0x00000210ffffffff 0x0014220c\n\
             0x0000000000000000 0x0000000000000000 0x00000000\n\
             0x0000000000000000 0x0000000000000000 0x00000000\n\
             0x0000000000000000 0x0000000000000000 0x00000000\n\
             0x0000021100000000 0x0000021100ffffff 0x00140204\n\
             0x0000000000000000 0x0000000000000000 0x00000000\n",
        );
        let found = PciDeviceEnumerator::scan_sysfs(&pci_dir, &dev_dir);
        assert_eq!(found.len(), 1);
        let first = found
            .first()
            .ok_or(LibTpuError::DeviceNotFound { device_id: 0 })?;
        assert_eq!(first.generation, TpuGeneration::V6e);
        assert_eq!(first.driver_mode, KernelDriverMode::Vfio);
        assert_eq!(first.bar0_phys_addr, 0x0210_0000_0000);
        assert_eq!(first.bar0_size, 4 * 1024 * 1024 * 1024);
        assert_eq!(first.bar2_phys_addr, 0);
        assert_eq!(first.bar2_size, 0);
        assert_eq!(first.bar4_phys_addr, 0x0211_0000_0000);
        assert_eq!(first.bar4_size, 16 * 1024 * 1024);
        assert_eq!(first.bar4_mmap_offset, 0x4000_0000);
        let _ = std::fs::remove_dir_all(&tmp);
        Ok(())
    }
}
