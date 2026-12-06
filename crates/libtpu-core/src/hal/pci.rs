//! Linux `sysfs` `PCIe` hardware discovery and TPU topology descriptors.
//!
//! Provides [`PciDeviceEnumerator`], [`scan_sysfs_pci_tpu_devices`], [`DeviceSpec`], and [`TopologySpec`].

use crate::error::{LibTpuError, LibTpuResult};
use crate::types::{
    ChipCoordinates, ChipId, CoreId, DeviceId, HostId, LocalHardwareId, PciBdfAddress, PciDeviceId,
    PciVendorId, ProcessIndex, TpuGeneration,
};

/// Kernel driver mode used by [`crate::hal::LinuxDeviceHal`].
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
    /// BAR2 HBM/VMEM aperture byte size parsed from `resource`.
    pub bar2_size: u64,
    /// Gasket `mmap` cookie offset in bytes for BAR2 (`0x1000_0000` default, parsed from `bar_offsets`).
    pub bar2_mmap_offset: u64,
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

    /// Parses Gasket `(bar0_mmap_offset, bar2_mmap_offset)` cookies from `/sys/class/accel/accel<idx>/bar_offsets`
    /// where each line has format `<bar_index>: 0x<hex_offset>` (e.g. `0: 0x0`, `2: 0x10000000`).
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
        Self::scan_sysfs_with_accel(
            sysfs_pci_dir,
            dev_root,
            std::path::Path::new("/sys/class/accel"),
        )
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

    /// Probes BAR0/BAR2 physical base addresses, sizes, and `mmap` offsets for a `sysfs` slot.
    ///
    /// # Arguments
    ///
    /// * `pci_slot_path` - Path to `/sys/bus/pci/devices/<bdf>`.
    /// * `accel_dir` - Path to `/sys/class/accel/accel<idx>`.
    /// * `generation` - Detected [`TpuGeneration`].
    fn probe_slot_bar_geometry(
        pci_slot_path: &std::path::Path,
        accel_dir: &std::path::Path,
        generation: TpuGeneration,
    ) -> (u64, u64, u64, u64, u64, u64) {
        let resource_text =
            std::fs::read_to_string(pci_slot_path.join("resource")).unwrap_or_default();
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
            || generation.hbm_capacity_bytes_per_chip().0 as u64,
            |(_, sz)| sz,
        );
        let bar_offsets_text =
            std::fs::read_to_string(accel_dir.join("bar_offsets")).unwrap_or_default();
        let (bar0_mmap_offset, bar2_mmap_offset) = Self::parse_accel_bar_offsets(&bar_offsets_text);
        (
            bar0_phys_addr,
            bar0_size,
            bar0_mmap_offset,
            bar2_phys_addr,
            bar2_size,
            bar2_mmap_offset,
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

/// Complete TPU slice topology specification discovered by a [`crate::hal::TpuHal`].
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
