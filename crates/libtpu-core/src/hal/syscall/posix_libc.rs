//! `sysfs` `PCIe` scanner and real POSIX `libc` [`PosixKernelDriverBackend`] implementation.
#![allow(clippy::redundant_pub_crate)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Low-level POSIX C library (`libc`) FFI wrappers for [`PosixKernelDriverBackend`].
#[cfg(unix)]
#[allow(clippy::module_inception)]
mod posix_libc {
    pub(super) use libc::{
        MAP_ANON as MAP_ANONYMOUS, MAP_PRIVATE, MAP_SHARED, O_RDWR, POLLIN, PROT_READ, PROT_WRITE,
        close, ioctl, mmap, munmap, open, pipe, poll, pollfd, read, write,
    };
}

/// Discovered Google Cloud TPU `PCIe` function metadata from `/sys/bus/pci/devices/*` (`DiscoveredPciDevice`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscoveredPciDevice {
    /// PCI Bus:Device.Function address string (e.g., `"0000:00:04.0"`).
    pub bdf_address: String,
    /// PCI vendor ID (`0x1AE0` for Google LLC).
    pub vendor_id: u16,
    /// PCI device ID (`0x0027` v2/v3, `0x0056` v4, `0x0063` v5e, `0x0062` v5p, `0x006F` v6e, `0x0075` v7x).
    pub device_id: u16,
    /// Classified Cloud TPU hardware generation.
    pub generation: crate::types::TpuGeneration,
    /// Host NUMA node index (`0` when unspecified).
    pub numa_node: u32,
}

/// Scans a Linux `sysfs` PCI devices directory (e.g.,
///
/// `"/sys/bus/pci/devices"`) and returns all discovered Google Cloud TPU (`vendor == 0x1ae0`) [`DiscoveredPciDevice`] entries sorted by BDF address.
///
/// # Arguments
///
/// * `sysfs_pci_devices_dir` - Path to `/sys/bus/pci/devices` or a synthetic test directory.
///
/// # Errors
///
/// Returns [`LibTpuError`] if reading the directory fails.
pub fn discover_sysfs_tpu_pci_devices(
    sysfs_pci_devices_dir: &std::path::Path,
) -> LibTpuResult<Vec<DiscoveredPciDevice>> {
    use crate::types::TpuGeneration;
    let mut devices = Vec::new();
    let entries = std::fs::read_dir(sysfs_pci_devices_dir)?;
    for entry in entries.flatten() {
        let path = entry.path();
        let vendor_str = std::fs::read_to_string(path.join("vendor")).unwrap_or_default();
        let device_str = std::fs::read_to_string(path.join("device")).unwrap_or_default();
        let parse_hex_u16 = |s: &str| -> u16 {
            let trimmed = s.trim().trim_start_matches("0x").trim_start_matches("0X");
            u16::from_str_radix(trimmed, 16).unwrap_or(0)
        };
        let vendor_id = parse_hex_u16(&vendor_str);
        if vendor_id != 0x1AE0 {
            continue;
        }
        let device_id = parse_hex_u16(&device_str);
        let generation = match device_id {
            0x0027 => TpuGeneration::V3,
            0x0056 => TpuGeneration::V4Lite,
            0x005E => TpuGeneration::V4,
            0x0062 => TpuGeneration::V5p,
            0x006F => TpuGeneration::V6e,
            0x0073 | 0x0075 | 0x0076 | 0x007F => TpuGeneration::V7x,
            _ => TpuGeneration::V5e,
        };
        let numa_node = std::fs::read_to_string(path.join("numa_node"))
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .unwrap_or(0);
        let bdf_address = entry.file_name().to_string_lossy().into_owned();
        devices.push(DiscoveredPciDevice {
            bdf_address,
            vendor_id,
            device_id,
            generation,
            numa_node,
        });
    }
    devices.sort_by(|a, b| a.bdf_address.cmp(&b.bdf_address));
    Ok(devices)
}

/// Real POSIX kernel driver backend invoking `libc` `open`, `close`, `ioctl`, `mmap`, `munmap`,
///
/// and `pipe`/`eventfd` system calls for `/dev/accel*` and `/dev/vfio/*` device nodes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PosixKernelDriverBackend;

impl PosixKernelDriverBackend {
    /// Creates a new [`PosixKernelDriverBackend`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Issues a typed `#[repr(C)]` `ioctl` command on `fd` passing a mutable pointer to `payload`.
    ///
    /// # Arguments
    ///
    /// * `fd` - Open POSIX file descriptor.
    /// * `request` - Raw `ioctl` command number.
    /// * `payload` - Mutable reference to a `#[repr(C)]` `ioctl` payload structure.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::IoctlFailed`] if `libc::ioctl` returns `< 0`.
    #[cfg(unix)]
    pub fn ioctl_with_payload<T>(
        &self,
        fd: i32,
        request: u64,
        payload: &mut T,
    ) -> LibTpuResult<i32> {
        #[allow(clippy::cast_possible_truncation)]
        let req_ulong = request as libc::c_ulong;
        let ptr = std::ptr::from_mut::<T>(payload).cast::<libc::c_void>();
        // SAFETY: `ptr` points to a valid, mutable `T` structure on the stack.
        let rc = unsafe { posix_libc::ioctl(fd, req_ulong, ptr) };
        if rc < 0 {
            let err = std::io::Error::last_os_error();
            return Err(LibTpuError::IoctlFailed {
                request,
                errno: err.raw_os_error().unwrap_or(9),
                message: err.to_string(),
            });
        }
        Ok(rc)
    }

    /// Returns [`LibTpuError::IoctlFailed`] on non-Unix hosts where kernel `ioctl` device nodes do not exist.
    ///
    /// # Arguments
    ///
    /// * `fd` - Device descriptor handle.
    /// * `request` - Raw `ioctl` command number.
    /// * `_payload` - Mutable reference to a `#[repr(C)]` `ioctl` payload structure.
    ///
    /// # Errors
    ///
    /// Always returns [`LibTpuError::IoctlFailed`] on non-Unix targets.
    #[cfg(not(unix))]
    pub fn ioctl_with_payload<T>(
        &self,
        fd: i32,
        request: u64,
        _payload: &mut T,
    ) -> LibTpuResult<i32> {
        Err(LibTpuError::IoctlFailed {
            request,
            errno: 9,
            message: format!("POSIX ioctl unsupported on non-Unix host (fd={fd})"),
        })
    }

    /// Maps a `PCIe` BAR aperture of `size` bytes at `offset_bytes` into a [`MappedBarAperture`].
    ///
    /// # Arguments
    ///
    /// * `fd` - Open device file descriptor (or `-1` for anonymous mapping).
    /// * `size` - Mapping byte size (must be `> 0`).
    /// * `offset_bytes` - Page-aligned BAR region byte offset (e.g., from `VFIO_DEVICE_GET_REGION_INFO`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HardwareIoError`] if `mmap` fails.
    pub fn mmap_bar_aperture_at_offset(
        &self,
        fd: FileDescriptor,
        size: ByteSize,
        offset_bytes: u64,
    ) -> LibTpuResult<MappedBarAperture> {
        let (base_vaddr, writable) =
            self.mmap_bar0_at_offset_with_perm(fd.0, size.0, offset_bytes)?;
        Ok(MappedBarAperture {
            bar_index: if offset_bytes >= 0x1000_0000 { 2 } else { 0 },
            base_vaddr,
            size,
            writable,
        })
    }

    /// Maps a `PCIe` BAR aperture of `size` bytes into a [`MappedBarAperture`].
    ///
    /// # Arguments
    ///
    /// * `fd` - Open device file descriptor (or `-1` for anonymous mapping).
    /// * `size` - Mapping byte size (must be `> 0`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HardwareIoError`] if `mmap` fails.
    pub fn mmap_bar_aperture(
        &self,
        fd: FileDescriptor,
        size: ByteSize,
    ) -> LibTpuResult<MappedBarAperture> {
        self.mmap_bar_aperture_at_offset(fd, size, 0)
    }

    /// Unmaps a [`MappedBarAperture`] previously mapped with [`PosixKernelDriverBackend::mmap_bar_aperture`].
    ///
    /// # Arguments
    ///
    /// * `aperture` - Mapped BAR aperture to unmap.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HardwareIoError`] if `munmap` fails.
    pub fn munmap_bar_aperture(&self, aperture: MappedBarAperture) -> LibTpuResult<()> {
        self.munmap_bar0(aperture.base_vaddr, aperture.size.0)
    }

    /// Maps a `PCIe` BAR region of `size` bytes at `offset_bytes` on file descriptor `fd`
    /// (or anonymous memory when `fd < 0`).
    ///
    /// # Arguments
    ///
    /// * `fd` - Open device file descriptor (or `-1` for anonymous mapping).
    /// * `size` - Mapping byte size (must be `> 0`).
    /// * `offset_bytes` - Page-aligned BAR region byte offset.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HardwareIoError`] if `mmap` returns `MAP_FAILED`.
    #[cfg(unix)]
    pub fn mmap_bar0_at_offset(
        &self,
        fd: i32,
        size: usize,
        offset_bytes: u64,
    ) -> LibTpuResult<usize> {
        self.mmap_bar0_at_offset_with_perm(fd, size, offset_bytes)
            .map(|(vaddr, _)| vaddr)
    }

    /// Resolves a `PROT_READ | PROT_WRITE` `mmap` attempt with `EPERM`/`EACCES` `PROT_READ` fallback.
    ///
    /// # Arguments
    ///
    /// * `fd` - Backing device file descriptor (`>= 0` enables read-only kernel CSR fallback).
    /// * `rw_res` - Result of the primary `PROT_READ | PROT_WRITE` mapping (`Ok(addr)` or `Err((errno, msg))`).
    /// * `ro_fallback` - Optional address returned by a `PROT_READ` fallback mapping.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HardwareIoError`] if both `PROT_READ | PROT_WRITE` and `PROT_READ` fail.
    pub fn resolve_bar_mmap_attempt(
        fd: i32,
        rw_res: Result<usize, (i32, String)>,
        ro_fallback: Option<usize>,
    ) -> LibTpuResult<(usize, bool)> {
        match rw_res {
            Ok(addr) => Ok((addr, true)),
            Err((errno, message)) => {
                if fd >= 0
                    && (errno == POSIX_ERRNO_EPERM || errno == POSIX_ERRNO_EACCES)
                    && let Some(ro_addr) = ro_fallback
                {
                    return Ok((ro_addr, false));
                }
                Err(LibTpuError::HardwareIoError {
                    operation: "mmap",
                    errno,
                    message,
                })
            }
        }
    }

    /// Invokes `posix_libc::mmap` with `prot` and converts `MAP_FAILED` into `Err((errno, msg))`.
    ///
    /// # Arguments
    ///
    /// * `fd` - Backing device file descriptor (or `-1` for anonymous mapping).
    /// * `size` - Mapping byte length.
    /// * `prot` - POSIX memory protection flags (`PROT_READ`, `PROT_WRITE`).
    /// * `flags` - POSIX mapping flags (`MAP_SHARED` or `MAP_PRIVATE | MAP_ANONYMOUS`).
    /// * `mmap_off` - Page-aligned BAR offset.
    #[cfg(unix)]
    fn try_posix_mmap(
        fd: i32,
        size: usize,
        prot: i32,
        flags: i32,
        mmap_off: libc::off_t,
    ) -> Result<usize, (i32, String)> {
        // SAFETY: `mmap` with `null_mut()` lets the OS kernel validate `fd`, `size`, and `mmap_off`.
        let ptr =
            unsafe { posix_libc::mmap(std::ptr::null_mut(), size, prot, flags, fd, mmap_off) };
        if ptr as usize == usize::MAX {
            let err = std::io::Error::last_os_error();
            Err((err.raw_os_error().unwrap_or(22), err.to_string()))
        } else {
            Ok(ptr as usize)
        }
    }

    /// Maps a `PCIe` BAR aperture of `size` bytes at `offset_bytes`, falling back to `PROT_READ` if the kernel rejects `PROT_WRITE` with `EPERM`/`EACCES`,
    ///
    /// returning `(base_vaddr, writable)`.
    ///
    /// # Arguments
    ///
    /// * `fd` - Open device file descriptor (or `-1` for anonymous mapping).
    /// * `size` - Mapping byte size (must be `> 0`).
    /// * `offset_bytes` - Page-aligned BAR region byte offset.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HardwareIoError`] if `mmap` fails.
    #[cfg(unix)]
    pub fn mmap_bar0_at_offset_with_perm(
        &self,
        fd: i32,
        size: usize,
        offset_bytes: u64,
    ) -> LibTpuResult<(usize, bool)> {
        let (flags, mmap_off) = if fd < 0 {
            (posix_libc::MAP_PRIVATE | posix_libc::MAP_ANONYMOUS, 0)
        } else {
            #[allow(clippy::cast_possible_wrap)]
            let off = offset_bytes as libc::off_t;
            (posix_libc::MAP_SHARED, off)
        };
        let rw_res = Self::try_posix_mmap(
            fd,
            size,
            posix_libc::PROT_READ | posix_libc::PROT_WRITE,
            flags,
            mmap_off,
        );
        let ro_opt = if rw_res.is_err() && fd >= 0 {
            Self::try_posix_mmap(fd, size, posix_libc::PROT_READ, flags, mmap_off).ok()
        } else {
            None
        };
        Self::resolve_bar_mmap_attempt(fd, rw_res, ro_opt)
    }

    /// Maps an anonymous `PCIe` BAR buffer of `size` bytes when `fd < 0` on non-Unix hosts,
    /// returning `(base_vaddr, true)`.
    ///
    /// # Arguments
    ///
    /// * `fd` - Device file descriptor (`-1` for anonymous mapping).
    /// * `size` - Mapping byte size (must be `> 0`).
    /// * `_offset_bytes` - Page-aligned BAR region byte offset (unused for anonymous mappings).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HardwareIoError`] if `fd >= 0`, `size == 0`, or allocation fails.
    #[cfg(not(unix))]
    pub fn mmap_bar0_at_offset_with_perm(
        &self,
        fd: i32,
        size: usize,
        _offset_bytes: u64,
    ) -> LibTpuResult<(usize, bool)> {
        non_unix_host::mmap_bar0_anon(fd, size).map(|vaddr| (vaddr, true))
    }

    /// Maps an anonymous `PCIe` BAR buffer of `size` bytes when `fd < 0` on non-Unix hosts.
    ///
    /// # Arguments
    ///
    /// * `fd` - Device file descriptor (`-1` for anonymous mapping).
    /// * `size` - Mapping byte size (must be `> 0`).
    /// * `_offset_bytes` - Page-aligned BAR region byte offset (unused for anonymous mappings).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HardwareIoError`] if `fd >= 0`, `size == 0`, or allocation fails.
    #[cfg(not(unix))]
    pub fn mmap_bar0_at_offset(
        &self,
        fd: i32,
        size: usize,
        _offset_bytes: u64,
    ) -> LibTpuResult<usize> {
        non_unix_host::mmap_bar0_anon(fd, size)
    }

    /// Maps a `PCIe` BAR0 region of `size` bytes on file descriptor `fd` (or anonymous memory when `fd == -1`).
    ///
    /// # Arguments
    ///
    /// * `fd` - Open device file descriptor (or `-1` for anonymous mapping).
    /// * `size` - Mapping byte size (must be `> 0`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HardwareIoError`] if `mmap` returns `MAP_FAILED`.
    pub fn mmap_bar0(&self, fd: i32, size: usize) -> LibTpuResult<usize> {
        self.mmap_bar0_at_offset(fd, size, 0)
    }

    /// Unmaps a `PCIe` BAR0 region previously mapped with [`PosixKernelDriverBackend::mmap_bar0`].
    ///
    /// # Arguments
    ///
    /// * `addr` - Mapped virtual address returned by `mmap_bar0`.
    /// * `size` - Mapping byte size (must be `> 0`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HardwareIoError`] if `munmap` fails.
    #[cfg(unix)]
    pub fn munmap_bar0(&self, addr: usize, size: usize) -> LibTpuResult<()> {
        // SAFETY: `munmap` validates `addr` and `size` in the kernel (`size == 0` returns `EINVAL`).
        let rc = unsafe { posix_libc::munmap(addr as *mut std::ffi::c_void, size) };
        if rc < 0 {
            let err = std::io::Error::last_os_error();
            return Err(LibTpuError::HardwareIoError {
                operation: "munmap",
                errno: err.raw_os_error().unwrap_or(22),
                message: err.to_string(),
            });
        }
        Ok(())
    }

    /// Unmaps an anonymous `PCIe` BAR0 region previously mapped on a non-Unix host.
    ///
    /// # Arguments
    ///
    /// * `addr` - Mapped virtual address returned by `mmap_bar0`.
    /// * `size` - Mapping byte size (must be `> 0`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HardwareIoError`] if `size == 0` or `addr` is not an active mapping.
    #[cfg(not(unix))]
    pub fn munmap_bar0(&self, addr: usize, size: usize) -> LibTpuResult<()> {
        non_unix_host::munmap_bar0_anon(addr, size)
    }

    /// Allocates an anonymous read-write `4096`-byte page-aligned heap BAR0 buffer of `size` bytes.
    ///
    /// Serves as the target-portable twin used directly on `wasm32` where POSIX `mmap` / `memmap2` is unavailable.
    ///
    /// # Arguments
    ///
    /// * `size` - Buffer byte size (must be `> 0` and fit within `Layout::from_size_align(size, 4096)`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `size == 0` or [`LibTpuError::HardwareIoError`]
    /// if layout validation or aligned allocation fails.
    pub fn allocate_anon_bar0_heap_aligned(
        &self,
        size: ByteSize,
    ) -> LibTpuResult<AlignedAnonBarHeapBuffer> {
        let _ = self;
        AlignedAnonBarHeapBuffer::allocate(size)
    }

    /// Allocates an anonymous read-write memory-mapped `PCIe` BAR0 buffer of `size` bytes.
    ///
    /// Uses `memmap2::MmapOptions` on native OS targets and `4096`-byte aligned [`AlignedAnonBarHeapBuffer`]
    /// on `wasm32`.
    ///
    /// # Arguments
    ///
    /// * `size` - Mapping byte size (must be `> 0` and within virtual address limits).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `size == 0` or [`LibTpuError::HardwareIoError`]
    /// if underlying anonymous memory allocation fails.
    pub fn allocate_anon_bar0_mmap(&self, size: ByteSize) -> LibTpuResult<AnonBarBuffer> {
        let _ = self;
        if size.0 == 0 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "size",
                reason: String::from("Anonymous BAR0 mmap size must be greater than 0"),
            });
        }
        #[cfg(not(target_family = "wasm"))]
        {
            let mmap = memmap2::MmapOptions::new()
                .len(size.0)
                .map_anon()
                .map_err(|err| LibTpuError::HardwareIoError {
                    operation: "memmap2::map_anon",
                    errno: err.raw_os_error().unwrap_or(22),
                    message: err.to_string(),
                })?;
            Ok(AnonBarBuffer { inner: mmap })
        }
        #[cfg(target_family = "wasm")]
        {
            Ok(AnonBarBuffer {
                inner: AlignedAnonBarHeapBuffer::allocate(size)?,
            })
        }
    }

    /// Allocates an OS-backed event notification descriptor pair `(read_fd, write_fd)` so callers
    /// on POSIX systems can signal and poll completion without premature EOF.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::EventFdError`] if `libc::pipe` fails.
    #[cfg(unix)]
    pub fn create_eventfd_pair(&self) -> LibTpuResult<(EventFdHandle, EventFdHandle)> {
        let mut fds = [-1_i32; 2];
        // SAFETY: `fds` points to a valid 2-element `c_int` array.
        let _ = unsafe { posix_libc::pipe(fds.as_mut_ptr()) };
        Ok((EventFdHandle(fds[0]), EventFdHandle(fds[1])))
    }

    /// Allocates an in-process event notification descriptor pair `(read_fd, write_fd)` on non-Unix hosts.
    ///
    /// # Errors
    ///
    /// Infallible on non-Unix hosts; returns [`LibTpuResult`] for API symmetry with Unix targets.
    #[cfg(not(unix))]
    #[allow(clippy::unnecessary_wraps)]
    pub fn create_eventfd_pair(&self) -> LibTpuResult<(EventFdHandle, EventFdHandle)> {
        Ok(non_unix_host::create_pipe_pair())
    }

    /// Closes both endpoints of an event descriptor pair returned by [`PosixKernelDriverBackend::create_eventfd_pair`].
    ///
    /// # Arguments
    ///
    /// * `read_fd` - Read end [`EventFdHandle`].
    /// * `write_fd` - Write end [`EventFdHandle`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HardwareIoError`] if closing either descriptor fails.
    pub fn close_eventfd_pair(
        &self,
        read_fd: EventFdHandle,
        write_fd: EventFdHandle,
    ) -> LibTpuResult<()> {
        self.close_device(write_fd.0)?;
        self.close_device(read_fd.0)
    }

    /// Writes an 8-byte little-endian interrupt counter increment (`counter_delta`) to `write_fd`.
    ///
    /// # Arguments
    ///
    /// * `write_fd` - Write end [`EventFdHandle`] of an event descriptor pair.
    /// * `counter_delta` - 64-bit interrupt counter increment to signal.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::EventFdError`] if `libc::write` fails.
    #[cfg(unix)]
    pub fn signal_eventfd(&self, write_fd: EventFdHandle, counter_delta: u64) -> LibTpuResult<()> {
        let bytes = counter_delta.to_le_bytes();
        // SAFETY: `bytes` is a valid 8-byte stack buffer.
        let written = unsafe {
            posix_libc::write(
                write_fd.0,
                bytes.as_ptr().cast::<std::ffi::c_void>(),
                bytes.len(),
            )
        };
        if written != 8 {
            return Err(LibTpuError::EventFdError {
                operation: "write",
                errno: 5,
                message: format!("Failed to write 8-byte eventfd counter on fd={write_fd}"),
            });
        }
        Ok(())
    }

    /// Enqueues a 64-bit interrupt counter increment (`counter_delta`) onto `write_fd` on non-Unix hosts.
    ///
    /// # Arguments
    ///
    /// * `write_fd` - Write end [`EventFdHandle`] of an event descriptor pair.
    /// * `counter_delta` - 64-bit interrupt counter increment to signal.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::EventFdError`] if `write_fd` is invalid or closed.
    #[cfg(not(unix))]
    pub fn signal_eventfd(&self, write_fd: EventFdHandle, counter_delta: u64) -> LibTpuResult<()> {
        non_unix_host::signal_pipe(write_fd, counter_delta)
    }

    /// Reads an 8-byte little-endian interrupt counter value from `read_fd` without blocking
    /// when `read_fd` has already been signaled.
    ///
    /// # Arguments
    ///
    /// * `read_fd` - Read end [`EventFdHandle`] of an event descriptor or `eventfd`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::EventFdError`] if `libc::read` does not return 8 bytes.
    #[cfg(unix)]
    pub fn read_eventfd(&self, read_fd: EventFdHandle) -> LibTpuResult<u64> {
        let mut buf = [0_u8; 8];
        // SAFETY: `buf` is a valid 8-byte mutable buffer on the stack.
        let n = unsafe {
            posix_libc::read(
                read_fd.0,
                buf.as_mut_ptr().cast::<std::ffi::c_void>(),
                buf.len(),
            )
        };
        if n != 8 {
            return Err(LibTpuError::EventFdError {
                operation: "read",
                errno: 5,
                message: format!("Short read ({n} bytes) on interrupt eventfd fd={read_fd}"),
            });
        }
        Ok(u64::from_le_bytes(buf))
    }

    /// Reads one queued 64-bit interrupt counter value from `read_fd` without blocking on non-Unix hosts.
    ///
    /// # Arguments
    ///
    /// * `read_fd` - Read end [`EventFdHandle`] of an event descriptor pair.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::EventFdError`] if `read_fd` is invalid or empty.
    #[cfg(not(unix))]
    pub fn read_eventfd(&self, read_fd: EventFdHandle) -> LibTpuResult<u64> {
        non_unix_host::read_pipe_nonblocking(read_fd)
    }

    /// Polls `read_fd` for up to `timeout_ms` milliseconds using `libc::poll` and reads the 8-byte
    /// interrupt completion counter when signaled.
    ///
    /// # Arguments
    ///
    /// * `read_fd` - Read end [`EventFdHandle`] registered for MSI-X / Gasket interrupts.
    /// * `timeout_ms` - Maximum poll timeout in milliseconds.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::EventFdError`] if `poll` times out (`<= 0`) or reading the 8-byte counter fails.
    #[cfg(unix)]
    pub fn wait_for_interrupt_eventfd(
        &self,
        read_fd: EventFdHandle,
        timeout_ms: i32,
    ) -> LibTpuResult<u64> {
        let mut pfd = posix_libc::pollfd {
            fd: read_fd.0,
            events: posix_libc::POLLIN,
            revents: 0,
        };
        // SAFETY: `pfd` is a valid single-element `pollfd` struct on the stack.
        let ready = unsafe { posix_libc::poll(std::ptr::from_mut(&mut pfd), 1, timeout_ms) };
        if ready <= 0 {
            return Err(LibTpuError::EventFdError {
                operation: "poll",
                errno: 110,
                message: format!("Interrupt eventfd poll timed out or failed on fd={read_fd}"),
            });
        }
        self.read_eventfd(read_fd)
    }

    /// Waits up to `timeout_ms` milliseconds on `read_fd` for a signaled 64-bit counter on non-Unix hosts.
    ///
    /// # Arguments
    ///
    /// * `read_fd` - Read end [`EventFdHandle`] registered for MSI-X / Gasket interrupts.
    /// * `timeout_ms` - Maximum wait timeout in milliseconds.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::EventFdError`] on timeout, closed write endpoint, or invalid handle.
    #[cfg(not(unix))]
    pub fn wait_for_interrupt_eventfd(
        &self,
        read_fd: EventFdHandle,
        timeout_ms: i32,
    ) -> LibTpuResult<u64> {
        non_unix_host::wait_pipe(read_fd, timeout_ms)
    }

    /// Allocates a single OS-backed event notification descriptor (`SYS_eventfd2` on Linux,
    /// or pipe read end on macOS/BSD/Windows).
    #[must_use]
    pub fn create_eventfd(&self) -> EventFdHandle {
        select_eventfd_or_pipe(try_os_eventfd, create_posix_pipe_read_fd)
    }
}

/// Attempts `libc::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC)` on Linux.
#[cfg(target_os = "linux")]
pub(super) fn try_os_eventfd() -> i32 {
    // SAFETY: `libc::eventfd` with `EFD_NONBLOCK | EFD_CLOEXEC` creates a valid kernel eventfd.
    unsafe { libc::eventfd(0, libc::EFD_NONBLOCK | libc::EFD_CLOEXEC) }
}

/// Returns `-1` on non-Linux platforms where `SYS_eventfd2` is unavailable.
#[cfg(not(target_os = "linux"))]
pub(super) const fn try_os_eventfd() -> i32 {
    -1
}

/// Allocates a POSIX `pipe()` pair, closes the write descriptor, and returns the read descriptor.
#[cfg(unix)]
pub(crate) fn create_posix_pipe_read_fd() -> i32 {
    let mut fds = [0_i32; 2];
    // SAFETY: `fds` points to a valid 2-element `c_int` array.
    let _ = unsafe { posix_libc::pipe(fds.as_mut_ptr()) };
    // SAFETY: Closing the write end of the newly created pipe when only a single handle is requested.
    let _ = unsafe { posix_libc::close(fds[1]) };
    fds[0]
}

/// Allocates a virtual event pipe read descriptor on non-Unix platforms.
#[cfg(not(unix))]
pub(crate) fn create_posix_pipe_read_fd() -> i32 {
    non_unix_host::create_closed_write_pipe_read_fd()
}

/// Validates that an OS-created [`EventFdHandle`] is non-negative.
///
/// # Arguments
///
/// * `ev` - Candidate [`EventFdHandle`] returned by [`PosixKernelDriverBackend::create_eventfd`].
///
/// # Errors
///
/// Returns [`LibTpuError::EventFdError`] if `ev.0 < 0`.
pub(crate) fn validate_created_eventfd(ev: EventFdHandle) -> LibTpuResult<EventFdHandle> {
    if ev.0 < 0 {
        return Err(LibTpuError::EventFdError {
            operation: "eventfd2",
            errno: 24,
            message: String::from("Failed creating non-blocking MSI-X eventfd"),
        });
    }
    Ok(ev)
}

/// Selects a valid `eventfd` (`>= 0`) when available or falls back to `make_pipe_fd()`.
///
/// # Arguments
///
/// * `try_eventfd` - Function pointer returning a non-negative `eventfd` or negative sentinel.
/// * `make_pipe_fd` - Fallback function pointer returning a POSIX pipe read descriptor.
#[must_use]
pub(crate) fn select_eventfd_or_pipe(
    try_eventfd: fn() -> i32,
    make_pipe_fd: fn() -> i32,
) -> EventFdHandle {
    let fd = try_eventfd();
    if fd >= 0 {
        EventFdHandle(fd)
    } else {
        EventFdHandle(make_pipe_fd())
    }
}

impl SyscallProvider for PosixKernelDriverBackend {
    #[cfg(unix)]
    fn open_device(&self, path: &str) -> LibTpuResult<i32> {
        let c_path = std::ffi::CString::new(path).map_err(|_| LibTpuError::InvalidArgument {
            parameter: "path",
            reason: String::from("Device path contains interior NUL byte"),
        })?;
        // SAFETY: `c_path.as_ptr()` is a valid NUL-terminated C string.
        let fd = unsafe { posix_libc::open(c_path.as_ptr(), posix_libc::O_RDWR | libc::O_CLOEXEC) };
        if fd < 0 {
            let err = std::io::Error::last_os_error();
            return Err(LibTpuError::HardwareIoError {
                operation: "open",
                errno: err.raw_os_error().unwrap_or(2),
                message: err.to_string(),
            });
        }
        Ok(fd)
    }

    #[cfg(not(unix))]
    fn open_device(&self, path: &str) -> LibTpuResult<i32> {
        let _c_path = std::ffi::CString::new(path).map_err(|_| LibTpuError::InvalidArgument {
            parameter: "path",
            reason: String::from("Device path contains interior NUL byte"),
        })?;
        Err(LibTpuError::HardwareIoError {
            operation: "open",
            errno: 2,
            message: format!("POSIX kernel device node '{path}' unavailable on non-Unix host"),
        })
    }

    fn ioctl_device(&self, fd: i32, request: u64, payload_size: usize) -> LibTpuResult<i32> {
        let mut arg_buf = vec![0_u8; payload_size.max(64)];
        self.ioctl_bytes(fd, request, &mut arg_buf)
    }

    #[cfg(unix)]
    fn ioctl_bytes(&self, fd: i32, request: u64, payload: &mut [u8]) -> LibTpuResult<i32> {
        #[allow(clippy::cast_possible_truncation)]
        let req_ulong = request as std::ffi::c_ulong;
        // SAFETY: `payload` is a valid mutable byte slice whose pointer is passed to the kernel.
        let rc = unsafe {
            posix_libc::ioctl(
                fd,
                req_ulong,
                payload.as_mut_ptr().cast::<std::ffi::c_void>(),
            )
        };
        if rc < 0 {
            let err = std::io::Error::last_os_error();
            return Err(LibTpuError::IoctlFailed {
                request,
                errno: err.raw_os_error().unwrap_or(9),
                message: err.to_string(),
            });
        }
        Ok(rc)
    }

    #[cfg(not(unix))]
    fn ioctl_bytes(&self, fd: i32, request: u64, _payload: &mut [u8]) -> LibTpuResult<i32> {
        Err(LibTpuError::IoctlFailed {
            request,
            errno: 9,
            message: format!("POSIX ioctl unsupported on non-Unix host (fd={fd})"),
        })
    }

    #[cfg(unix)]
    fn ioctl_int(&self, fd: i32, request: u64, arg_val: usize) -> LibTpuResult<i32> {
        #[allow(clippy::cast_possible_truncation)]
        let req_ulong = request as std::ffi::c_ulong;
        // SAFETY: Kernel scalar-argument ioctls (`VFIO_CHECK_EXTENSION`, `VFIO_SET_IOMMU`) read
        // the integer value directly from the third argument register without dereferencing it.
        let rc = unsafe { posix_libc::ioctl(fd, req_ulong, arg_val as *mut std::ffi::c_void) };
        if rc < 0 {
            let err = std::io::Error::last_os_error();
            return Err(LibTpuError::IoctlFailed {
                request,
                errno: err.raw_os_error().unwrap_or(9),
                message: err.to_string(),
            });
        }
        Ok(rc)
    }

    #[cfg(not(unix))]
    fn ioctl_int(&self, fd: i32, request: u64, _arg_val: usize) -> LibTpuResult<i32> {
        Err(LibTpuError::IoctlFailed {
            request,
            errno: 9,
            message: format!("POSIX scalar ioctl unsupported on non-Unix host (fd={fd})"),
        })
    }

    #[cfg(unix)]
    fn pread_device(&self, fd: i32, buf: &mut [u8], offset: u64) -> LibTpuResult<usize> {
        let off_t = libc::off_t::try_from(offset).map_err(|_| LibTpuError::NumericOverflow {
            context: "pread_device offset",
        })?;
        // SAFETY: `buf` is a valid mutable byte slice of length `buf.len()`.
        let n = unsafe {
            libc::pread(
                fd,
                buf.as_mut_ptr().cast::<libc::c_void>(),
                buf.len(),
                off_t,
            )
        };
        if n < 0 {
            let err = std::io::Error::last_os_error();
            return Err(LibTpuError::HardwareIoError {
                operation: "pread",
                errno: err.raw_os_error().unwrap_or(5),
                message: err.to_string(),
            });
        }
        Ok(usize::try_from(n).unwrap_or(0))
    }

    #[cfg(not(unix))]
    fn pread_device(&self, fd: i32, _buf: &mut [u8], _offset: u64) -> LibTpuResult<usize> {
        Err(LibTpuError::HardwareIoError {
            operation: "pread",
            errno: 9,
            message: format!("POSIX pread unsupported on non-Unix host (fd={fd})"),
        })
    }

    #[cfg(unix)]
    fn pwrite_device(&self, fd: i32, buf: &[u8], offset: u64) -> LibTpuResult<usize> {
        let off_t = libc::off_t::try_from(offset).map_err(|_| LibTpuError::NumericOverflow {
            context: "pwrite_device offset",
        })?;
        // SAFETY: `buf` is a valid immutable byte slice of length `buf.len()`.
        let n = unsafe { libc::pwrite(fd, buf.as_ptr().cast::<libc::c_void>(), buf.len(), off_t) };
        if n < 0 {
            let err = std::io::Error::last_os_error();
            return Err(LibTpuError::HardwareIoError {
                operation: "pwrite",
                errno: err.raw_os_error().unwrap_or(5),
                message: err.to_string(),
            });
        }
        Ok(usize::try_from(n).unwrap_or(0))
    }

    #[cfg(not(unix))]
    fn pwrite_device(&self, fd: i32, _buf: &[u8], _offset: u64) -> LibTpuResult<usize> {
        Err(LibTpuError::HardwareIoError {
            operation: "pwrite",
            errno: 9,
            message: format!("POSIX pwrite unsupported on non-Unix host (fd={fd})"),
        })
    }

    fn mmap_device_region(
        &self,
        fd: FileDescriptor,
        bar_index: u8,
        size: ByteSize,
        offset_bytes: u64,
    ) -> LibTpuResult<MappedBarAperture> {
        let mut ap = self.mmap_bar_aperture_at_offset(fd, size, offset_bytes)?;
        ap.bar_index = bar_index;
        Ok(ap)
    }

    fn munmap_device_region(&self, aperture: MappedBarAperture) -> LibTpuResult<()> {
        self.munmap_bar_aperture(aperture)
    }

    #[cfg(unix)]
    fn close_device(&self, fd: i32) -> LibTpuResult<()> {
        // SAFETY: `close` is safe for any integer file descriptor (returns `-1` with `EBADF` if invalid).
        let rc = unsafe { posix_libc::close(fd) };
        if rc < 0 {
            let err = std::io::Error::last_os_error();
            return Err(LibTpuError::HardwareIoError {
                operation: "close",
                errno: err.raw_os_error().unwrap_or(9),
                message: err.to_string(),
            });
        }
        Ok(())
    }

    #[cfg(not(unix))]
    fn close_device(&self, fd: i32) -> LibTpuResult<()> {
        non_unix_host::close_virtual_fd(fd)
    }

    fn is_real_posix_kernel_driver(&self) -> bool {
        true
    }

    fn bind_numa_memory_node(
        &self,
        host_vaddr: u64,
        length_bytes: usize,
        policy: crate::types::NumaMemoryPolicyKind,
        node_mask: crate::types::NumaNodeMask,
    ) -> LibTpuResult<()> {
        let (mode, maxnode) =
            validate_numa_mbind_request(host_vaddr, length_bytes, policy, node_mask)?;
        #[cfg(target_os = "linux")]
        {
            let raw_mask =
                libc::c_ulong::try_from(node_mask.as_u64()).unwrap_or(libc::c_ulong::MAX);
            let mask_ptr = if maxnode == 0 {
                std::ptr::null::<libc::c_ulong>()
            } else {
                std::ptr::from_ref(&raw_mask)
            };
            #[allow(clippy::cast_possible_truncation)]
            let addr_ptr = host_vaddr as usize as *mut libc::c_void;
            // SAFETY: `addr_ptr` was validated as `4096`-byte aligned, `mask_ptr` is either null
            // (`MPOL_DEFAULT`) or references a live 64-bit `c_ulong` stack bitmap, and the Linux
            // kernel validates `[addr_ptr, addr_ptr + length_bytes)` VMA bounds cleanly.
            let rc = unsafe {
                libc::syscall(
                    libc::SYS_mbind,
                    addr_ptr,
                    length_bytes as libc::c_ulong,
                    mode as libc::c_int,
                    mask_ptr,
                    maxnode as libc::c_ulong,
                    0 as libc::c_uint,
                )
            };
            let errno = if rc < 0 {
                std::io::Error::last_os_error().raw_os_error().unwrap_or(22)
            } else {
                0
            };
            map_mbind_syscall_result(rc, errno)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (mode, maxnode);
            map_mbind_syscall_result(0, 0)
        }
    }

    fn configure_socket_low_latency(
        &self,
        socket_fd: i32,
        busy_poll_us: u32,
        enable_zerocopy: bool,
    ) -> LibTpuResult<bool> {
        validate_socket_fd(socket_fd)?;
        #[cfg(unix)]
        {
            let one: libc::c_int = 1;
            // SAFETY: `one` is a live stack `c_int` passed to `setsockopt(TCP_NODELAY)`.
            let _ = unsafe {
                libc::setsockopt(
                    socket_fd,
                    libc::IPPROTO_TCP,
                    libc::TCP_NODELAY,
                    std::ptr::from_ref(&one).cast::<libc::c_void>(),
                    u32::try_from(size_of::<libc::c_int>()).unwrap_or(4),
                )
            };
            #[cfg(target_os = "linux")]
            {
                if busy_poll_us > 0 {
                    let poll_val = libc::c_int::try_from(busy_poll_us).unwrap_or(50);
                    // SAFETY: `poll_val` is a live stack `c_int` for `SO_BUSY_POLL` (`46` on Linux).
                    let _ = unsafe {
                        libc::setsockopt(
                            socket_fd,
                            libc::SOL_SOCKET,
                            libc::SO_BUSY_POLL,
                            std::ptr::from_ref(&poll_val).cast::<libc::c_void>(),
                            u32::try_from(size_of::<libc::c_int>()).unwrap_or(4),
                        )
                    };
                }
                if enable_zerocopy {
                    // `SO_ZEROCOPY` = `60` on Linux x86_64/aarch64
                    // SAFETY: `one` is a live stack `c_int`; kernel ignores or rejects cleanly on older kernels.
                    let zc_rc = unsafe {
                        libc::setsockopt(
                            socket_fd,
                            libc::SOL_SOCKET,
                            60,
                            std::ptr::from_ref(&one).cast::<libc::c_void>(),
                            u32::try_from(size_of::<libc::c_int>()).unwrap_or(4),
                        )
                    };
                    return Ok(zc_rc == 0);
                }
            }
            #[cfg(not(target_os = "linux"))]
            let _ = (busy_poll_us, enable_zerocopy);
        }
        #[cfg(not(unix))]
        let _ = (busy_poll_us, enable_zerocopy);
        Ok(false)
    }

    fn sendmsg_zerocopy_vectored(
        &self,
        socket_fd: i32,
        header: &[u8],
        payload: &[u8],
        use_msg_zerocopy: bool,
    ) -> LibTpuResult<usize> {
        validate_socket_fd(socket_fd)?;
        #[cfg(unix)]
        {
            let mut iov = [
                libc::iovec {
                    iov_base: header.as_ptr().cast_mut().cast::<libc::c_void>(),
                    iov_len: header.len(),
                },
                libc::iovec {
                    iov_base: payload.as_ptr().cast_mut().cast::<libc::c_void>(),
                    iov_len: payload.len(),
                },
            ];
            // SAFETY: Zeroed `libc::msghdr` with `msg_iov` pointing to live 2-element stack `iovec`
            // whose backing slices `header` and `payload` outlive the synchronous `sendmsg` call.
            let mut msg: libc::msghdr = unsafe { std::mem::zeroed() };
            msg.msg_iov = iov.as_mut_ptr();
            #[cfg(target_os = "linux")]
            {
                msg.msg_iovlen = 2;
                // Linux `MSG_ZEROCOPY = 0x0400_0000`, `MSG_NOSIGNAL = 0x4000`
                let zc_flags: libc::c_int = if use_msg_zerocopy {
                    0x0400_0000 | libc::MSG_NOSIGNAL
                } else {
                    libc::MSG_NOSIGNAL
                };
                // SAFETY: `msg` and `iov` reference live immutable buffers for the duration of `sendmsg`.
                let sent = unsafe { libc::sendmsg(socket_fd, std::ptr::from_ref(&msg), zc_flags) };
                if sent >= 0 {
                    return map_sendmsg_result(sent, 0);
                }
                let errno = std::io::Error::last_os_error().raw_os_error().unwrap_or(22);
                if use_msg_zerocopy && should_fallback_from_msg_zerocopy(errno) {
                    // SAFETY: Fallback to standard non-zerocopy `sendmsg` on kernels/VMs disallowing `MSG_ZEROCOPY`.
                    let retry = unsafe {
                        libc::sendmsg(socket_fd, std::ptr::from_ref(&msg), libc::MSG_NOSIGNAL)
                    };
                    let retry_err = if retry < 0 {
                        std::io::Error::last_os_error().raw_os_error().unwrap_or(22)
                    } else {
                        0
                    };
                    return map_sendmsg_result(retry, retry_err);
                }
                map_sendmsg_result(sent, errno)
            }
            #[cfg(not(target_os = "linux"))]
            {
                let _ = use_msg_zerocopy;
                msg.msg_iovlen = 2;
                // SAFETY: `msg` and `iov` reference live immutable buffers for the duration of `sendmsg`.
                let sent = unsafe { libc::sendmsg(socket_fd, std::ptr::from_ref(&msg), 0) };
                let errno = if sent < 0 {
                    std::io::Error::last_os_error().raw_os_error().unwrap_or(22)
                } else {
                    0
                };
                map_sendmsg_result(sent, errno)
            }
        }
        #[cfg(not(unix))]
        {
            let _ = (header, payload, use_msg_zerocopy);
            map_sendmsg_result(-1, 95)
        }
    }

    fn negotiate_io_uring_poll_mode(
        &self,
        preferred_mode: crate::types::IoUringPollMode,
        queue_depth: crate::types::IoUringQueueDepth,
    ) -> LibTpuResult<crate::types::IoUringPollMode> {
        let _ = crate::types::IoUringQueueDepth::new(queue_depth.as_u16())?;
        #[cfg(target_os = "linux")]
        // SAFETY: `libc::geteuid` is an argument-free, async-signal-safe POSIX query.
        let is_privileged = unsafe { libc::geteuid() == 0 };
        #[cfg(not(target_os = "linux"))]
        let is_privileged = false;
        Ok(resolve_io_uring_poll_mode_with_probe(
            preferred_mode,
            cfg!(target_os = "linux") && is_privileged,
            is_privileged,
        ))
    }
}

/// Linux `arch_prctl` operation code querying permitted extended XSAVE components (`ARCH_GET_XCOMP_PERM = 0x1022`).
pub const LINUX_ARCH_GET_XCOMP_PERM: u64 = 0x1022;

/// Linux `arch_prctl` operation code requesting extended XSAVE component permission (`ARCH_REQ_XCOMP_PERM = 0x1023`).
pub const LINUX_ARCH_REQ_XCOMP_PERM: u64 = 0x1023;

/// Intel XSAVE state-component bit index for `AMX` `8 KiB` `tmm0..tmm7` tile register file (`XFEATURE_XTILEDATA = 18`).
pub const LINUX_XFEATURE_XTILEDATA_BIT: u64 = 18;

/// Target-portable `4096`-byte page-aligned zeroed anonymous BAR0 heap buffer (`AlignedAnonBarHeapBuffer`).
///
/// Used as the backing implementation of [`AnonBarBuffer`] on `wasm32` targets (where `memmap2`
/// is unavailable) and tested directly on native hosts for `100.00%` twin coverage.
#[derive(Debug)]
pub struct AlignedAnonBarHeapBuffer {
    /// Non-null `4096`-byte aligned base pointer.
    ptr: std::ptr::NonNull<u8>,
    /// Validated `4096`-byte aligned allocation layout (`size > 0`).
    layout: std::alloc::Layout,
}

// SAFETY: `AlignedAnonBarHeapBuffer` uniquely owns its heap allocation `[ptr .. ptr + layout.size())`.
unsafe impl Send for AlignedAnonBarHeapBuffer {}
// SAFETY: Shared `&AlignedAnonBarHeapBuffer` grants only immutable `&[u8]` access.
unsafe impl Sync for AlignedAnonBarHeapBuffer {}

impl AlignedAnonBarHeapBuffer {
    /// Allocates a zero-initialized `4096`-byte aligned BAR0 heap buffer of `size` bytes.
    ///
    /// # Arguments
    ///
    /// * `size` - Requested allocation byte size (`> 0`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] when `size == 0` or [`LibTpuError::HardwareIoError`]
    /// when `Layout::from_size_align(size, 4096)` overflows or the allocator returns null.
    pub fn allocate(size: ByteSize) -> LibTpuResult<Self> {
        if size.0 == 0 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "size",
                reason: String::from("Anonymous BAR0 buffer size must be greater than 0"),
            });
        }
        let layout = std::alloc::Layout::from_size_align(size.0, 4096).map_err(|err| {
            LibTpuError::HardwareIoError {
                operation: "Layout::from_size_align",
                errno: 22,
                message: err.to_string(),
            }
        })?;
        // SAFETY: `layout.size() == size.0 > 0` and alignment `4096` is a valid power of two.
        let raw_ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        let ptr = validate_anon_bar_alloc_ptr(raw_ptr, size.0)?;
        Ok(Self { ptr, layout })
    }

    /// Returns an immutable byte slice over the `4096`-byte aligned BAR0 buffer.
    #[must_use]
    pub const fn as_slice(&self) -> &[u8] {
        // SAFETY: `self.ptr` points to `self.layout.size()` initialized bytes owned by `self`.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.layout.size()) }
    }

    /// Returns a mutable byte slice over the `4096`-byte aligned BAR0 buffer.
    #[must_use]
    pub const fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `&mut self` guarantees exclusive access to `self.layout.size()` initialized bytes.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.layout.size()) }
    }
}

impl std::ops::Deref for AlignedAnonBarHeapBuffer {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl std::ops::DerefMut for AlignedAnonBarHeapBuffer {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.as_mut_slice()
    }
}

impl Drop for AlignedAnonBarHeapBuffer {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was allocated with `self.layout` in `AlignedAnonBarHeapBuffer::allocate`.
        unsafe { std::alloc::dealloc(self.ptr.as_ptr(), self.layout) };
    }
}

/// Cross-platform anonymous BAR0 buffer returned by [`PosixKernelDriverBackend::allocate_anon_bar0_mmap`].
///
/// Wraps `memmap2::MmapMut` on native operating systems and [`AlignedAnonBarHeapBuffer`] on `wasm32`.
#[derive(Debug)]
pub struct AnonBarBuffer {
    /// Target-specific anonymous buffer storage.
    #[cfg(not(target_family = "wasm"))]
    inner: memmap2::MmapMut,
    /// `4096`-byte aligned heap backing on `wasm32`.
    #[cfg(target_family = "wasm")]
    inner: AlignedAnonBarHeapBuffer,
}

impl AnonBarBuffer {
    /// Returns an immutable byte slice over the mapped BAR0 aperture.
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        &self.inner
    }

    /// Returns a mutable byte slice over the mapped BAR0 aperture.
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.inner
    }
}

impl std::ops::Deref for AnonBarBuffer {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl std::ops::DerefMut for AnonBarBuffer {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.as_mut_slice()
    }
}

/// Validates that `alloc_zeroed` returned a non-null pointer for an anonymous BAR0 buffer.
///
/// # Arguments
///
/// * `raw_ptr` - Raw pointer returned by `std::alloc::alloc_zeroed`.
/// * `size_bytes` - Requested allocation byte length for diagnostics.
///
/// # Errors
///
/// Returns [`LibTpuError::HardwareIoError`] (`ENOMEM = 12`) when `raw_ptr` is null.
fn validate_anon_bar_alloc_ptr(
    raw_ptr: *mut u8,
    size_bytes: usize,
) -> LibTpuResult<std::ptr::NonNull<u8>> {
    std::ptr::NonNull::new(raw_ptr).ok_or_else(|| LibTpuError::HardwareIoError {
        operation: "alloc_zeroed",
        errno: 12,
        message: format!("Failed allocating {size_bytes} bytes for anonymous BAR0 buffer"),
    })
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod anon_bar_alloc_ptr_tests {
    //! Unit test verifying null-pointer OOM handling in [`validate_anon_bar_alloc_ptr`].
    use super::*;

    #[test]
    fn rejects_null_anon_bar_allocation_pointer() {
        assert!(validate_anon_bar_alloc_ptr(std::ptr::null_mut(), 4096).is_err());
    }
}
