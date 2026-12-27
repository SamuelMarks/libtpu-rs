//! Cross-platform in-process anonymous BAR mapping and virtual event-pipe table for non-Unix hosts.

use crate::error::{LibTpuError, LibTpuResult};
use crate::types::EventFdHandle;
use parking_lot::{Condvar, Mutex};
use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

/// Shared state of an in-process event notification pipe on non-Unix hosts.
#[derive(Debug)]
struct EventPipeChannel {
    /// Queued 64-bit interrupt counter increments awaiting consumption.
    counter_queue: VecDeque<u64>,
    /// Whether the read endpoint remains open.
    read_open: bool,
    /// Whether the write endpoint remains open.
    write_open: bool,
}

/// Synchronized synchronization pair `(Mutex<EventPipeChannel>, Condvar)`.
type SharedEventPipe = Arc<(Mutex<EventPipeChannel>, Condvar)>;

/// Process-wide table of anonymous BAR allocations and virtual event descriptors on non-Unix hosts.
#[derive(Debug)]
struct NonUnixHostRegistry {
    /// Next monotonically increasing virtual file descriptor (`>= 1000`).
    next_fd: i32,
    /// Active 4096-byte-aligned anonymous BAR mappings keyed by base virtual address.
    anon_mmaps: BTreeMap<usize, Layout>,
    /// Open event pipe read endpoints keyed by virtual file descriptor.
    read_pipes: BTreeMap<i32, SharedEventPipe>,
    /// Open event pipe write endpoints keyed by virtual file descriptor.
    write_pipes: BTreeMap<i32, SharedEventPipe>,
}

/// Global singleton registry backing [`super::PosixKernelDriverBackend`] on non-Unix targets.
static NON_UNIX_REGISTRY: OnceLock<Mutex<NonUnixHostRegistry>> = OnceLock::new();

/// Returns a reference to the process-wide [`NonUnixHostRegistry`] mutex.
fn registry() -> &'static Mutex<NonUnixHostRegistry> {
    NON_UNIX_REGISTRY.get_or_init(|| {
        Mutex::new(NonUnixHostRegistry {
            next_fd: 1000,
            anon_mmaps: BTreeMap::new(),
            read_pipes: BTreeMap::new(),
            write_pipes: BTreeMap::new(),
        })
    })
}

/// Allocates a 4096-byte page-aligned zeroed anonymous BAR buffer when `fd < 0` and `size > 0`.
///
/// # Arguments
///
/// * `fd` - Requested file descriptor (`< 0` for anonymous mapping).
/// * `size` - Mapping byte length (`> 0`).
///
/// # Errors
///
/// Returns [`LibTpuError::HardwareIoError`] if `fd >= 0`, `size == 0`, or allocation fails.
pub(super) fn mmap_bar0_anon(fd: i32, size: usize) -> LibTpuResult<usize> {
    if fd >= 0 || size == 0 {
        return Err(LibTpuError::HardwareIoError {
            operation: "mmap",
            errno: 22,
            message: String::from("Non-Unix host BAR mmap requires anonymous fd < 0 and size > 0"),
        });
    }
    let layout = Layout::from_size_align(size, 4096).map_err(|_| LibTpuError::HardwareIoError {
        operation: "mmap",
        errno: 22,
        message: String::from("Invalid BAR mmap size/alignment"),
    })?;
    // SAFETY: `layout` has non-zero size (`size > 0`) and power-of-two alignment (`4096`).
    let ptr = unsafe { alloc_zeroed(layout) };
    if ptr.is_null() {
        return Err(LibTpuError::HardwareIoError {
            operation: "mmap",
            errno: 12,
            message: String::from("Failed to allocate anonymous BAR buffer"),
        });
    }
    let addr = ptr as usize;
    registry().lock().anon_mmaps.insert(addr, layout);
    Ok(addr)
}

/// Deallocates an anonymous BAR buffer previously mapped by [`mmap_bar0_anon`].
///
/// # Arguments
///
/// * `addr` - Base virtual address returned by [`mmap_bar0_anon`].
/// * `size` - Mapping byte length (`> 0`).
///
/// # Errors
///
/// Returns [`LibTpuError::HardwareIoError`] if `size == 0` or `(addr, size)` does not match an active mapping.
pub(super) fn munmap_bar0_anon(addr: usize, size: usize) -> LibTpuResult<()> {
    if size == 0 {
        return Err(LibTpuError::HardwareIoError {
            operation: "munmap",
            errno: 22,
            message: String::from("BAR munmap size must be greater than 0"),
        });
    }
    let removed = {
        let mut guard = registry().lock();
        match guard.anon_mmaps.get(&addr).copied() {
            Some(layout) if layout.size() == size => guard.anon_mmaps.remove(&addr),
            _ => None,
        }
    };
    let Some(layout) = removed else {
        return Err(LibTpuError::HardwareIoError {
            operation: "munmap",
            errno: 22,
            message: String::from("Unknown or mismatched anonymous BAR munmap range"),
        });
    };
    // SAFETY: `addr` was allocated with `layout` in `mmap_bar0_anon` and removed from `anon_mmaps`.
    unsafe { dealloc(addr as *mut u8, layout) };
    Ok(())
}

/// Allocates an in-process `(read_fd, write_fd)` event notification pair.
pub(super) fn create_pipe_pair() -> (EventFdHandle, EventFdHandle) {
    let chan = Arc::new((
        Mutex::new(EventPipeChannel {
            counter_queue: VecDeque::new(),
            read_open: true,
            write_open: true,
        }),
        Condvar::new(),
    ));
    let mut guard = registry().lock();
    let r = guard.next_fd;
    let w = r.saturating_add(1);
    guard.next_fd = r.saturating_add(2);
    guard.read_pipes.insert(r, Arc::clone(&chan));
    guard.write_pipes.insert(w, chan);
    drop(guard);
    (EventFdHandle(r), EventFdHandle(w))
}

/// Allocates an in-process event pipe, closes the write end, and returns the read descriptor.
pub(super) fn create_closed_write_pipe_read_fd() -> i32 {
    let (r_fd, w_fd) = create_pipe_pair();
    let _ = close_virtual_fd(w_fd.0);
    r_fd.0
}

/// Enqueues `counter_delta` onto `write_fd` and wakes any waiting reader.
///
/// # Arguments
///
/// * `write_fd` - Write endpoint [`EventFdHandle`].
/// * `counter_delta` - 64-bit interrupt counter increment.
///
/// # Errors
///
/// Returns [`LibTpuError::EventFdError`] if `write_fd` is not an open write endpoint.
pub(super) fn signal_pipe(write_fd: EventFdHandle, counter_delta: u64) -> LibTpuResult<()> {
    let chan_opt = registry().lock().write_pipes.get(&write_fd.0).cloned();
    let Some(chan) = chan_opt else {
        return Err(LibTpuError::EventFdError {
            operation: "write",
            errno: 9,
            message: format!("Invalid eventfd write handle fd={write_fd}"),
        });
    };
    let (lock, cvar) = &*chan;
    {
        let mut state = lock.lock();
        if !state.write_open || !state.read_open {
            return Err(LibTpuError::EventFdError {
                operation: "write",
                errno: 32,
                message: format!("Closed eventfd pipe on fd={write_fd}"),
            });
        }
        state.counter_queue.push_back(counter_delta);
    }
    cvar.notify_all();
    Ok(())
}

/// Pops one queued 64-bit counter value from `read_fd` without blocking.
///
/// # Arguments
///
/// * `read_fd` - Read endpoint [`EventFdHandle`].
///
/// # Errors
///
/// Returns [`LibTpuError::EventFdError`] if `read_fd` is invalid or has no queued value.
pub(super) fn read_pipe_nonblocking(read_fd: EventFdHandle) -> LibTpuResult<u64> {
    let chan_opt = registry().lock().read_pipes.get(&read_fd.0).cloned();
    let Some(chan) = chan_opt else {
        return Err(LibTpuError::EventFdError {
            operation: "read",
            errno: 9,
            message: format!("Invalid eventfd read handle fd={read_fd}"),
        });
    };
    let (lock, _cvar) = &*chan;
    let value_opt = {
        let mut state = lock.lock();
        if state.read_open {
            state.counter_queue.pop_front()
        } else {
            None
        }
    };
    value_opt.ok_or_else(|| LibTpuError::EventFdError {
        operation: "read",
        errno: 11,
        message: format!("No signaled counter available on interrupt eventfd fd={read_fd}"),
    })
}

/// Waits up to `timeout_ms` milliseconds for a 64-bit counter value on `read_fd`.
///
/// # Arguments
///
/// * `read_fd` - Read endpoint [`EventFdHandle`].
/// * `timeout_ms` - Maximum wait duration in milliseconds.
///
/// # Errors
///
/// Returns [`LibTpuError::EventFdError`] on invalid handle, closed write end (EOF), or timeout.
pub(super) fn wait_pipe(read_fd: EventFdHandle, timeout_ms: i32) -> LibTpuResult<u64> {
    let chan_opt = registry().lock().read_pipes.get(&read_fd.0).cloned();
    let Some(chan) = chan_opt else {
        return Err(LibTpuError::EventFdError {
            operation: "poll",
            errno: 9,
            message: format!("Invalid eventfd read handle fd={read_fd}"),
        });
    };
    let wait_ms = u64::try_from(timeout_ms).unwrap_or(0);
    let (lock, cvar) = &*chan;
    let value_opt = {
        let mut state = lock.lock();
        if state.counter_queue.is_empty() && state.write_open && wait_ms > 0 {
            #[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
            {
                let _ = cvar.wait_for(&mut state, Duration::from_millis(wait_ms));
            }
            #[cfg(all(target_family = "wasm", target_os = "unknown"))]
            {
                let _ = cvar;
            }
        }
        state.counter_queue.pop_front()
    };
    value_opt.ok_or_else(|| LibTpuError::EventFdError {
        operation: "poll",
        errno: 110,
        message: format!("Interrupt eventfd poll timed out or failed on fd={read_fd}"),
    })
}

/// Closes a virtual read or write descriptor created by [`create_pipe_pair`].
///
/// # Arguments
///
/// * `fd` - Virtual descriptor handle to close.
///
/// # Errors
///
/// Returns [`LibTpuError::HardwareIoError`] if `fd` is not an open virtual descriptor.
pub(super) fn close_virtual_fd(fd: i32) -> LibTpuResult<()> {
    let (read_chan, write_chan) = {
        let mut guard = registry().lock();
        (guard.read_pipes.remove(&fd), guard.write_pipes.remove(&fd))
    };
    if let Some(chan) = read_chan {
        let (lock, cvar) = &*chan;
        lock.lock().read_open = false;
        cvar.notify_all();
        return Ok(());
    }
    if let Some(chan) = write_chan {
        let (lock, cvar) = &*chan;
        lock.lock().write_open = false;
        cvar.notify_all();
        return Ok(());
    }
    Err(LibTpuError::HardwareIoError {
        operation: "close",
        errno: 9,
        message: format!("Bad virtual file descriptor fd={fd}"),
    })
}
