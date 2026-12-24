//! Unit and live-silicon tests for wire-exact packaging, physical program loading, and Coroner recovery.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
#[allow(unused_imports)]
use crate::proto::{ProtoSchemaMessage as _, TpuGenerationProtoExt as _};

/// Linux silicon execution port, host callback bridge, and live Cloud TPU tests.
///
mod loader_execution_tests;
/// Wire-exact packaging, Zstd segments, source maps, loader, and Coroner recovery tests.
///
mod packaging_source_map_tests;

/// Mock host-command handler with optional failure injection.
struct MockHostCmdHandler {
    /// Whether `service_host_command` should return an injected error.
    fail: bool,
}

impl PhysicalHostCommandHandler for MockHostCmdHandler {
    fn service_host_command(
        &mut self,
        request: &PhysicalHostCommandRequest,
        device_payload: &[u8],
    ) -> LibTpuResult<Vec<u8>> {
        if self.fail {
            return Err(LibTpuError::ExecutionFailed {
                device_id: 0,
                reason: String::from("mock host callback failure"),
            });
        }
        let mut out = Vec::from(device_payload);
        out.push(u8::try_from(request.opcode as i32).unwrap_or(1));
        Ok(out)
    }
}

/// Mock physical silicon execution port recording DMA uploads, BAR writes, and resets.
struct MockSiliconExecutionPort {
    /// Recorded `(hbm_dest, payload)` H2D DMA uploads.
    uploads: Vec<(PhysicalHbmAddr, Vec<u8>)>,
    /// Recorded BAR0 32-bit CSR writes.
    bar0_regs: BTreeMap<u64, u32>,
    /// Recorded BAR2 64-bit GCSR writes.
    bar2_regs: BTreeMap<u64, u64>,
    /// Scripted MSI-X wake reason queue.
    wake_queue: std::collections::VecDeque<PhysicalMsixWakeReason>,
    /// Scripted hardware trap CSR snapshot.
    trap_csrs: SampledHardwareTrapCsrs,
    /// Recorded hardware reset driver modes.
    resets: Vec<KernelDriverMode>,
    /// Current step counter for fault injection.
    step_idx: usize,
    /// Optional step index at which to inject an execution failure.
    fail_at_step: Option<usize>,
}

impl MockSiliconExecutionPort {
    /// Constructs a new [`MockSiliconExecutionPort`] with scripted wakes, trap CSRs, and optional fault step.
    ///
    /// # Arguments
    ///
    /// * `wake_queue` - Ordered MSI-X wake events to pop during execution.
    /// * `trap_csrs` - Hardware trap CSR values returned on fault inspection.
    /// * `fail_at_step` - Optional step ordinal at which to inject `ExecutionFailed`.
    fn new(
        wake_queue: Vec<PhysicalMsixWakeReason>,
        trap_csrs: SampledHardwareTrapCsrs,
        fail_at_step: Option<usize>,
    ) -> Self {
        Self {
            uploads: Vec::new(),
            bar0_regs: BTreeMap::new(),
            bar2_regs: BTreeMap::new(),
            wake_queue: wake_queue.into(),
            trap_csrs,
            resets: Vec::new(),
            step_idx: 0,
            fail_at_step,
        }
    }

    /// Advances `step_idx` and injects an error if `fail_at_step` matches.
    fn check_step(&mut self) -> LibTpuResult<()> {
        let cur = self.step_idx;
        self.step_idx += 1;
        if self.fail_at_step == Some(cur) {
            return Err(LibTpuError::ExecutionFailed {
                device_id: 0,
                reason: format!("injected mock silicon port error at step {cur}"),
            });
        }
        Ok(())
    }
}

impl PhysicalSiliconExecutionPort for MockSiliconExecutionPort {
    fn dma_upload_h2d(&mut self, hbm_dest: PhysicalHbmAddr, payload: &[u8]) -> LibTpuResult<()> {
        self.check_step()?;
        self.uploads.push((hbm_dest, payload.to_vec()));
        Ok(())
    }

    fn dma_download_d2h(&mut self, _hbm_src: PhysicalHbmAddr, dest: &mut [u8]) -> LibTpuResult<()> {
        self.check_step()?;
        for (i, b) in dest.iter_mut().enumerate() {
            *b = u8::try_from(i & 0xFF).unwrap_or(0);
        }
        Ok(())
    }

    fn write_bar0_u32(&mut self, offset: Bar0MmioOffset, value: u32) -> LibTpuResult<()> {
        self.check_step()?;
        self.bar0_regs.insert(offset.0, value);
        Ok(())
    }

    fn read_bar0_u32(&mut self, offset: Bar0MmioOffset) -> LibTpuResult<u32> {
        self.check_step()?;
        Ok(self.bar0_regs.get(&offset.0).copied().unwrap_or(1))
    }

    fn write_bar2_u64(&mut self, offset: Bar2MmioOffset, value: u64) -> LibTpuResult<()> {
        self.check_step()?;
        self.bar2_regs.insert(offset.0, value);
        Ok(())
    }

    fn read_bar2_u64(&mut self, offset: Bar2MmioOffset) -> LibTpuResult<u64> {
        self.check_step()?;
        Ok(self.bar2_regs.get(&offset.0).copied().unwrap_or(0))
    }

    fn poll_msix_interrupt(&mut self, _timeout_ms: u32) -> LibTpuResult<PhysicalMsixWakeReason> {
        self.check_step()?;
        Ok(self
            .wake_queue
            .pop_front()
            .unwrap_or(PhysicalMsixWakeReason::ExecutionComplete))
    }

    fn sample_trap_csrs(&mut self) -> LibTpuResult<SampledHardwareTrapCsrs> {
        self.check_step()?;
        Ok(self.trap_csrs)
    }

    fn reset_and_reinitialize_chip(&mut self, mode: KernelDriverMode) -> LibTpuResult<()> {
        self.check_step()?;
        self.resets.push(mode);
        self.trap_csrs = SampledHardwareTrapCsrs::default();
        Ok(())
    }
}
