//! Hardware Abstraction Layer contract, DMA, VM, collective, and telemetry unit tests.
#![allow(clippy::too_many_lines)]

/// Collective rendezvous, CSR register translator, and VLIW tile tests.
///
mod collective_csr_vm_tests;
/// `SimulatedTpuHal` trait contract, topology, and opcode execution tests.
///
mod hal_trait_tests;
/// `EmulatedKernelDriverBackend`, `LinuxDeviceHal`, Gasket, and VFIO DMA tests.
///
mod memory_dma_tests;
/// Exact 64-bit integer ALU, N-D tensor, `SparseCore`, and `IMEM` branch tests.
///
mod program_exec_tests;
/// `MsiXInterruptReactor`, structured `While`/`Conditional`, and P2P transfer tests.
///
mod topology_telemetry_tests;

#[allow(clippy::wildcard_imports)]
use super::*;
use crate::compiler::{InstructionAttrs, TpuInstructionBundle, TpuOpCode};
use crate::config::TpuInitConfig;
use crate::error::LibTpuError;
use crate::types::{
    ChipCoordinates, ElementType, EventFdHandle, FileDescriptor, MemoryLayout, MmioOffset,
    PciDeviceId, Shape, TpuGeneration,
};
use std::sync::Arc;
use std::sync::atomic::Ordering;

/// Minimal mock [`SyscallProvider`] for testing `open`, `ioctl`, and `close` error paths.
#[derive(Debug)]
struct MockSyscalls {
    /// Whether `open_device` returns `ENOENT`.
    open_err: bool,
    /// Optional `ioctl` command code triggering `EINVAL`.
    ioctl_err_cmd: Option<u64>,
    /// Whether `close_device` returns `EBADF`.
    close_err: bool,
}

impl SyscallProvider for MockSyscalls {
    fn open_device(&self, _path: &str) -> LibTpuResult<i32> {
        if self.open_err {
            Err(LibTpuError::HardwareIoError {
                operation: "open",
                errno: 2,
                message: String::from("No such file"),
            })
        } else {
            Ok(42)
        }
    }

    fn ioctl_device(&self, _fd: i32, request: u64, _payload_size: usize) -> LibTpuResult<i32> {
        if self.ioctl_err_cmd == Some(request) {
            Err(LibTpuError::IoctlFailed {
                request,
                errno: 22,
                message: String::from("EINVAL"),
            })
        } else {
            Ok(0)
        }
    }

    fn close_device(&self, _fd: i32) -> LibTpuResult<()> {
        if self.close_err {
            Err(LibTpuError::HardwareIoError {
                operation: "close",
                errno: 9,
                message: String::from("EBADF"),
            })
        } else {
            Ok(())
        }
    }
}
