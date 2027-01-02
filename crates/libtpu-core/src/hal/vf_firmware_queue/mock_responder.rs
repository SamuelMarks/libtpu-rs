//! Deterministic in-memory `asic_fw::deepsea::queue` RISC-V management firmware simulator
//! ([`MockVfFirmwareQueueResponder`]) implementing [`SiliconMmioTransport`].
//!
//! Enables `100.00%` offline unit and branch testing of `VfFirmwareQueue`, `DmaCommand` HBM/SMEM/IMEM
//! transfers, `SyncFlag` completions, and `ContinuationQueue` dispatches across macOS, Linux, and Windows.

use std::collections::BTreeMap;

use parking_lot::Mutex;

use super::commands::{
    CommandQueueEntry, FW_COMMAND_ENTRY_BYTES, FW_RESPONSE_ENTRY_BYTES, FW_STATE_PAGE_FAULT_BIT,
    FwDmaEndpoint, FwDmaMemoryKind, FwDmaSyncUpdateMode, ResponseQueueEntry, decode_dma_command,
    read_le_u32, read_le_u64, write_le_u32, write_le_u64,
};
use crate::error::{LibTpuError, LibTpuResult};
use crate::hal::emulator::SparseHbmStore;
use crate::hal::registers::{
    VFIO_IOMMU_MAP_DMA_IOCTL, VFIO_IOMMU_UNMAP_DMA_IOCTL, VfFirmwareQueueOffsets, VfioDmaMapIoctl,
    VfioDmaUnmapIoctl,
};
use crate::hal::syscall::{SiliconMmioTransport, SyscallProvider};
use crate::types::{
    ByteSize, DeepseaFwCommandOpcode, FirmwareQueueControlMode, FirmwareQueueStateFlags,
    MmioOffset, TpuGeneration,
};

bitflags::bitflags! {
    /// Strongly-typed fault-injection flags for [`MockVfFirmwareQueueResponder`].
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    struct MockVfFaultFlags: u8 {
        /// Set `FW_STATE_PAGE_FAULT_BIT` (`0x02`) in the state page after next doorbell.
        const STATE_PAGE_FAULT = 1 << 0;
        /// Corrupt `ResponseQueueEntry.command_tag` on the next response.
        const RESPONSE_TAG_MISMATCH = 1 << 1;
        /// Suppress response ring / state-page update on next doorbell to test command timeout.
        const HOLD_NEXT_RESPONSE = 1 << 2;
        /// Suppress automatic `continuation_bootloader` completion (`SyncFlag` `505`/`4089`).
        const HOLD_CONTINUATION_COMPLETION = 1 << 3;
        /// Set bit `30` (`0x4000_0000`) error status on next `continuation_bootloader` completion.
        const CONTINUATION_TRAP = 1 << 4;
    }
}

/// Mutable internal state of [`MockVfFirmwareQueueResponder`].
#[derive(Debug)]
struct MockVfFirmwareState {
    /// Simulated BAR0 32-bit CSR register file (`offset -> value`).
    bar0_regs: BTreeMap<u64, u32>,
    /// Registered IOMMU mappings (`iova -> (host_vaddr, byte_len)`).
    iommu_mappings: BTreeMap<u64, (usize, usize)>,
    /// Simulated physical on-package HBM store.
    hbm: SparseHbmStore,
    /// Simulated per-core `SMEM` (`(hw_core_type, hw_core_idx) -> SparseHbmStore`).
    core_smem: BTreeMap<(u8, u8), SparseHbmStore>,
    /// Simulated per-core `IMEM` (`(hw_core_type, hw_core_idx) -> SparseHbmStore`).
    core_imem: BTreeMap<(u8, u8), SparseHbmStore>,
    /// Simulated `SyncFlag` counters (`(sflag_core, core_idx, word_offset) -> (value, done, public)`).
    sync_flags: BTreeMap<(u8, u8, u16), (u32, bool, bool)>,
    /// Simulated core `RunStatus` (`(hw_core_type, hw_core_idx) -> u64`, `0` = halted, `1` = running).
    core_run_status: BTreeMap<(u8, u8), u64>,
    /// Simulated core `PROGRAM_LOCATION` / `PC` / `CoreState` (`(hw_core_type, hw_core_idx, res) -> u64`).
    arch_regs: BTreeMap<(u8, u8, u16), u64>,
    /// Simulated global chip ID (`0..256`).
    global_chip_id: u32,
    /// Simulated power/clock throttle percentage (`100` by default).
    duty_cycle_percent: u32,
    /// Monotonic simulated firmware clock ticks.
    fw_ticks: u64,
    /// Internal firmware response-ring producer tail (`state_page[4..8]`), independent of BAR0 `resp_tail` (`0xFFFF_FFFF` on SR-IOV VF).
    fw_resp_tail: u32,
    /// Fault injection: keep `queue_status` stuck at `CLOSED` (`0x10`) or set `ERROR` (`0x20`) on open.
    open_fault_status: Option<u32>,
    /// Fault injection: force next submitted command to return `(status_domain, status_code)`.
    next_command_error: Option<(u16, u16)>,
    /// Fault injection: reject every command matching `(raw_opcode, (status_domain, status_code))`.
    rejected_opcode_rule: Option<(u16, (u16, u16))>,
    /// Strongly-typed fault-injection bitmask ([`MockVfFaultFlags`]).
    fault_flags: MockVfFaultFlags,
}

/// In-memory `asic_fw::deepsea::queue` firmware responder implementing [`SiliconMmioTransport`].
#[derive(Debug)]
pub struct MockVfFirmwareQueueResponder {
    /// Generation-specific VF BAR0 register offsets.
    pub offsets: VfFirmwareQueueOffsets,
    /// Advertised physical HBM capacity in bytes.
    pub total_hbm_bytes: u64,
    /// Synchronized simulated firmware state.
    state: Mutex<MockVfFirmwareState>,
}

impl MockVfFirmwareQueueResponder {
    /// Creates a new [`MockVfFirmwareQueueResponder`] for `generation` starting in `CLOSED` (`0x10`) state.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target VF [`TpuGeneration`] (`V5e`, `V5p`, `V6e`, or `V7x`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::UnsupportedGeneration`] if `generation` is not VF-based.
    pub fn new(generation: TpuGeneration) -> LibTpuResult<Self> {
        let offsets = VfFirmwareQueueOffsets::for_generation(generation)?;
        let total_hbm_bytes = generation.hbm_capacity_bytes_per_chip().0 as u64;
        let mut bar0_regs = BTreeMap::new();
        bar0_regs.insert(
            offsets.queue_status.0,
            FirmwareQueueStateFlags::IDLE.bits(),
        );
        // Simulate physical SR-IOV VF BAR0 behavior where PF-only `resp_tail` CSR reads `0xFFFF_FFFF`.
        bar0_regs.insert(offsets.resp_tail.0, 0xFFFF_FFFF);
        Ok(Self {
            offsets,
            total_hbm_bytes,
            state: Mutex::new(MockVfFirmwareState {
                bar0_regs,
                iommu_mappings: BTreeMap::new(),
                hbm: SparseHbmStore::new(),
                core_smem: BTreeMap::new(),
                core_imem: BTreeMap::new(),
                sync_flags: BTreeMap::new(),
                core_run_status: BTreeMap::new(),
                arch_regs: BTreeMap::new(),
                global_chip_id: 0,
                duty_cycle_percent: 100,
                fw_ticks: 1_000,
                fw_resp_tail: 0,
                open_fault_status: None,
                next_command_error: None,
                rejected_opcode_rule: None,
                fault_flags: MockVfFaultFlags::empty(),
            }),
        })
    }

    /// Registers an IOMMU-mapped host memory region `[iova, iova + size_bytes)` backed by `host_vaddr`.
    ///
    /// # Arguments
    ///
    /// * `iova` - Device IOVA start address.
    /// * `host_vaddr` - User-space virtual address of the live [`crate::hal::iommu::PinnedDmaBuffer`].
    /// * `size_bytes` - Mapped byte length.
    pub fn register_iommu_mapping(&self, iova: u64, host_vaddr: u64, size_bytes: usize) {
        if let Ok(addr) = usize::try_from(host_vaddr) {
            self.state
                .lock()
                .iommu_mappings
                .insert(iova, (addr, size_bytes));
        }
    }

    /// Removes an IOMMU mapping previously registered at `iova`.
    ///
    /// # Arguments
    ///
    /// * `iova` - Device IOVA start address.
    pub fn unregister_iommu_mapping(&self, iova: u64) {
        self.state.lock().iommu_mappings.remove(&iova);
    }

    /// Injects an `Open` transition fault status (`Some(0x10)` for timeout or `Some(0x20)` for `ERROR`).
    ///
    /// # Arguments
    ///
    /// * `fault_status` - Overridden `queue_status` word, or `None` for normal `0x10 -> 0x04` transition.
    pub fn set_open_fault_status(&self, fault_status: Option<u32>) {
        self.state.lock().open_fault_status = fault_status;
    }

    /// Forces the next submitted `CommandQueueEntry` to fail with `(status_domain, status_code)`.
    ///
    /// # Arguments
    ///
    /// * `err` - Optional `(status_domain, status_code)` error tuple.
    pub fn set_next_command_error(&self, err: Option<(u16, u16)>) {
        self.state.lock().next_command_error = err;
    }

    /// Configures persistent rejection of a specific `raw_opcode` with `(status_domain, status_code)`
    /// (e.g. `(19, (2, 19))` simulating `v5e` `vlc` `UNIMPLEMENTED` on `FirmwareVfAttributesCommand`).
    ///
    /// # Arguments
    ///
    /// * `rule` - Optional `(raw_opcode, (status_domain, status_code))` rule.
    pub fn set_rejected_opcode_rule(&self, rule: Option<(u16, (u16, u16))>) {
        self.state.lock().rejected_opcode_rule = rule;
    }

    /// Injects `FW_STATE_PAGE_FAULT_BIT` (`0x02`) into `state_page.status_flags` on the next doorbell.
    ///
    /// # Arguments
    ///
    /// * `inject` - Whether to set the state-page fault bit.
    pub fn set_inject_state_page_fault(&self, inject: bool) {
        self.state
            .lock()
            .fault_flags
            .set(MockVfFaultFlags::STATE_PAGE_FAULT, inject);
    }

    /// Corrupts `ResponseQueueEntry.command_tag` on the next completed response to test tag-mismatch checks.
    ///
    /// # Arguments
    ///
    /// * `inject` - `true` to corrupt the next response's `command_tag`.
    pub fn set_inject_response_tag_mismatch(&self, inject: bool) {
        self.state
            .lock()
            .fault_flags
            .set(MockVfFaultFlags::RESPONSE_TAG_MISMATCH, inject);
    }

    /// Withholds the next response ring & state-page update so `submit_sync` exercises its timeout branch.
    ///
    /// # Arguments
    ///
    /// * `hold` - `true` to suppress response emission on the next doorbell.
    pub fn set_hold_next_response(&self, hold: bool) {
        self.state
            .lock()
            .fault_flags
            .set(MockVfFaultFlags::HOLD_NEXT_RESPONSE, hold);
    }

    /// Overwrites the `(cmd_head, resp_tail, status_flags)` words in the registered `state_page` (`IOVA 0xA000`).
    ///
    /// # Arguments
    ///
    /// * `state_iova` - Registered `state_page` IOVA (`FW_STATE_PAGE_IOVA`).
    /// * `cmd_head` - Simulated `cmd_head` word (`offset +0`).
    /// * `resp_tail` - Simulated `resp_tail` word (`offset +4`).
    /// * `status_flags` - Simulated `status_flags` word (`offset +8`).
    pub fn overwrite_state_page_words(
        &self,
        state_iova: u64,
        cmd_head: u32,
        resp_tail: u32,
        status_flags: u32,
    ) {
        let st = self.state.lock();
        let mut words = [0_u8; 12];
        write_le_u32(&mut words, 0, cmd_head);
        write_le_u32(&mut words, 4, resp_tail);
        write_le_u32(&mut words, 8, status_flags);
        let _ = Self::write_iommu_host_bytes(&st, state_iova, &words);
    }

    /// Configures whether simulated `continuation_bootloader` withholds completion `SyncFlag` updates (timeout testing).
    ///
    /// # Arguments
    ///
    /// * `hold` - `true` to withhold completion `SyncFlag` updates.
    pub fn set_hold_continuation_completion(&self, hold: bool) {
        self.state
            .lock()
            .fault_flags
            .set(MockVfFaultFlags::HOLD_CONTINUATION_COMPLETION, hold);
    }

    /// Configures whether simulated `continuation_bootloader` sets error bit `0x4000_0000` on next completion.
    ///
    /// # Arguments
    ///
    /// * `inject` - `true` to set error bit `0x4000_0000` on the next continuation completion.
    pub fn set_inject_continuation_trap(&self, inject: bool) {
        self.state
            .lock()
            .fault_flags
            .set(MockVfFaultFlags::CONTINUATION_TRAP, inject);
    }

    /// Reads `len` bytes directly from simulated physical HBM at `hbm_offset`.
    ///
    /// # Arguments
    ///
    /// * `hbm_offset` - Starting physical HBM byte offset.
    /// * `len` - Number of bytes to read.
    #[must_use]
    pub fn read_hbm_bytes(&self, hbm_offset: u64, len: usize) -> Vec<u8> {
        self.state.lock().hbm.read_bytes(hbm_offset, len)
    }

    /// Reads a `32`-bit `SMEM` word from simulated `(hw_core_type, hw_core_idx)` (`(1, 0)` = `TensorCore0`).
    ///
    /// # Arguments
    ///
    /// * `hw_core_type` - Hardware core family (`1 = TensorCore`, `2 = SparseCore`).
    /// * `hw_core_idx` - Zero-based core index within `hw_core_type`.
    /// * `word_offset` - `32`-bit `SMEM` word offset (`0..262_144`).
    #[must_use]
    pub fn read_core_smem_word(&self, hw_core_type: u8, hw_core_idx: u8, word_offset: u32) -> u32 {
        self.state
            .lock()
            .core_smem
            .get(&(hw_core_type, hw_core_idx))
            .and_then(|sm| {
                let raw = sm.read_bytes(u64::from(word_offset) * 4, 4);
                <[u8; 4]>::try_from(raw.as_slice()).ok()
            })
            .map_or(0, u32::from_le_bytes)
    }

    /// Reads the current `(counter, done)` tuple of a simulated `SyncFlag`.
    ///
    /// # Arguments
    ///
    /// * `sflag_core` - `ConvertSyncFlagCore` ID (`1=TC, 2=SC, 4=Host`).
    /// * `core_idx` - Core index (`0..4`).
    /// * `word_offset` - `SyncFlag` word offset.
    #[must_use]
    pub fn read_sync_flag(&self, sflag_core: u8, core_idx: u8, word_offset: u16) -> (u32, bool) {
        let (v, d, _) = self
            .state
            .lock()
            .sync_flags
            .get(&(sflag_core, core_idx, word_offset))
            .copied()
            .unwrap_or((0, false, false));
        (v, d)
    }

    /// Reads bytes from a registered host IOMMU IOVA range `[iova, iova + dst.len())`.
    fn read_iommu_host_bytes(st: &MockVfFirmwareState, iova: u64, dst: &mut [u8]) -> bool {
        for (&base_iova, &(host_vaddr, cap)) in &st.iommu_mappings {
            if iova >= base_iova
                && let Ok(rel) = usize::try_from(iova - base_iova)
                && rel.saturating_add(dst.len()) <= cap
            {
                // SAFETY: `(host_vaddr, cap)` was registered from a live `PinnedDmaBuffer` and bounds-checked.
                let slice = unsafe { std::slice::from_raw_parts(host_vaddr as *const u8, cap) };
                if let Some(sub) = slice.get(rel..rel + dst.len()) {
                    dst.copy_from_slice(sub);
                    return true;
                }
            }
        }
        false
    }

    /// Writes `src` into a registered host IOMMU IOVA range `[iova, iova + src.len())`.
    fn write_iommu_host_bytes(st: &MockVfFirmwareState, iova: u64, src: &[u8]) -> bool {
        for (&base_iova, &(host_vaddr, cap)) in &st.iommu_mappings {
            if iova >= base_iova
                && let Ok(rel) = usize::try_from(iova - base_iova)
                && rel.saturating_add(src.len()) <= cap
            {
                // SAFETY: `(host_vaddr, cap)` was registered from a live `PinnedDmaBuffer` and bounds-checked.
                let slice = unsafe { std::slice::from_raw_parts_mut(host_vaddr as *mut u8, cap) };
                if let Some(sub) = slice.get_mut(rel..rel + src.len()) {
                    sub.copy_from_slice(src);
                    return true;
                }
            }
        }
        false
    }

    /// Executes a DMA endpoint read inside `MockVfFirmwareState`.
    fn read_endpoint(st: &MockVfFirmwareState, ep: &FwDmaEndpoint, len: usize) -> Option<Vec<u8>> {
        match ep.memory {
            FwDmaMemoryKind::HostMemory => {
                let mut buf = vec![0_u8; len];
                if !Self::read_iommu_host_bytes(st, ep.byte_address, &mut buf) {
                    return None;
                }
                Some(buf)
            }
            FwDmaMemoryKind::Hbm => Some(st.hbm.read_bytes(ep.byte_address, len)),
            FwDmaMemoryKind::Smem => Some(
                st.core_smem
                    .get(&(ep.hw_core_type, ep.hw_core_index))
                    .map_or_else(|| vec![0_u8; len], |sm| sm.read_bytes(ep.byte_address, len)),
            ),
            FwDmaMemoryKind::Imem
            | FwDmaMemoryKind::Vmem
            | FwDmaMemoryKind::Timem
            | FwDmaMemoryKind::Spmem => Some(
                st.core_imem
                    .get(&(ep.hw_core_type, ep.hw_core_index))
                    .map_or_else(|| vec![0_u8; len], |im| im.read_bytes(ep.byte_address, len)),
            ),
        }
    }

    /// Executes a DMA endpoint write inside `MockVfFirmwareState`.
    fn write_endpoint(st: &mut MockVfFirmwareState, ep: &FwDmaEndpoint, data: &[u8]) -> bool {
        match ep.memory {
            FwDmaMemoryKind::HostMemory => {
                Self::write_iommu_host_bytes(st, ep.byte_address, data)
            }
            FwDmaMemoryKind::Hbm => {
                st.hbm.write_bytes(ep.byte_address, data);
                true
            }
            FwDmaMemoryKind::Smem => {
                st.core_smem
                    .entry((ep.hw_core_type, ep.hw_core_index))
                    .or_default()
                    .write_bytes(ep.byte_address, data);
                true
            }
            FwDmaMemoryKind::Imem
            | FwDmaMemoryKind::Vmem
            | FwDmaMemoryKind::Timem
            | FwDmaMemoryKind::Spmem => {
                st.core_imem
                    .entry((ep.hw_core_type, ep.hw_core_index))
                    .or_default()
                    .write_bytes(ep.byte_address, data);
                true
            }
        }
    }

    /// Processes all newly enqueued `CommandQueueEntry` slots up to `new_tail`.
    #[allow(clippy::too_many_lines, clippy::cast_possible_truncation)]
    fn process_doorbell(&self, st: &mut MockVfFirmwareState, new_tail: u32) {
        let cap = st
            .bar0_regs
            .get(&self.offsets.queue_size.0)
            .copied()
            .unwrap_or(256)
            .max(1);
        let cmd_iova = (u64::from(
            st.bar0_regs
                .get(&self.offsets.cmd_addr_hi.0)
                .copied()
                .unwrap_or(0),
        ) << 32)
            | u64::from(
                st.bar0_regs
                    .get(&self.offsets.cmd_addr_lo.0)
                    .copied()
                    .unwrap_or(0),
            );
        let resp_iova = (u64::from(
            st.bar0_regs
                .get(&self.offsets.resp_addr_hi.0)
                .copied()
                .unwrap_or(0),
        ) << 32)
            | u64::from(
                st.bar0_regs
                    .get(&self.offsets.resp_addr_lo.0)
                    .copied()
                    .unwrap_or(0),
            );
        let state_iova = (u64::from(
            st.bar0_regs
                .get(&self.offsets.state_page_addr_hi.0)
                .copied()
                .unwrap_or(0),
        ) << 32)
            | u64::from(
                st.bar0_regs
                    .get(&self.offsets.state_page_addr_lo.0)
                    .copied()
                    .unwrap_or(0),
            );

        if st.fault_flags.contains(MockVfFaultFlags::HOLD_NEXT_RESPONSE) {
            return;
        }
        let wrap_mask = cap - 1;
        let target_tail = new_tail & wrap_mask;
        let mut cur_head = st
            .bar0_regs
            .get(&self.offsets.cmd_head.0)
            .copied()
            .unwrap_or(0)
            & wrap_mask;
        let mut resp_tail = st.fw_resp_tail & wrap_mask;
        let host_resp_head = st
            .bar0_regs
            .get(&self.offsets.resp_head.0)
            .copied()
            .unwrap_or(0)
            & wrap_mask;

        while cur_head != target_tail {
            let slot = cur_head & wrap_mask;
            let mut raw_cmd = [0_u8; FW_COMMAND_ENTRY_BYTES];
            let _ = Self::read_iommu_host_bytes(
                st,
                cmd_iova + u64::from(slot) * (FW_COMMAND_ENTRY_BYTES as u64),
                &mut raw_cmd,
            );
            let cmd = CommandQueueEntry { raw: raw_cmd };
            st.fw_ticks = st.fw_ticks.saturating_add(125);
            let mut inline_data = [0_u8; 16];
            let (mut dom, mut code) = st.next_command_error.take().unwrap_or((0, 0));
            if dom == 0
                && code == 0
                && let Some((rej_op, rej_err)) = st.rejected_opcode_rule
                && cmd.raw_opcode() == rej_op
            {
                (dom, code) = rej_err;
            }

            if dom == 0 && code == 0 {
                match cmd.opcode() {
                    Ok(DeepseaFwCommandOpcode::Nop | DeepseaFwCommandOpcode::ErrorControl | DeepseaFwCommandOpcode::Breakpoint) => {}
                    Ok(DeepseaFwCommandOpcode::SystemAttribute) => {
                        write_le_u32(&mut inline_data, 0, 1);
                    }
                    Ok(DeepseaFwCommandOpcode::VfAttributes) => {
                        inline_data[0] = 0x01;
                        match cmd.payload_u64(0) as u8 {
                            0x11 => {
                                write_le_u32(&mut inline_data, 8, 0);
                                write_le_u32(&mut inline_data, 12, 32);
                            }
                            0x21 => {
                                write_le_u64(&mut inline_data, 8, self.total_hbm_bytes);
                            }
                            _ => {
                                let adj = self.total_hbm_bytes.saturating_sub(64 * 1024 * 1024);
                                write_le_u64(&mut inline_data, 8, adj);
                            }
                        }
                    }
                    Ok(DeepseaFwCommandOpcode::GlobalChipId) => {
                        let q0 = cmd.payload_u64(0);
                        if (q0 & 0xFF) == 0x21 {
                            st.global_chip_id = ((q0 >> 8) & 0xFFFF_FFFF) as u32;
                        }
                        inline_data[0] = 0x01;
                        write_le_u32(&mut inline_data, 8, st.global_chip_id);
                    }
                    Ok(DeepseaFwCommandOpcode::ContextStatus) => {
                        write_le_u64(&mut inline_data, 0, 1);
                    }
                    Ok(DeepseaFwCommandOpcode::GetThrottle | DeepseaFwCommandOpcode::SetThrottle) => {
                        let q0 = cmd.payload_u64(0);
                        let low_byte = (q0 & 0xFF) as u8;
                        if cmd.opcode() == Ok(DeepseaFwCommandOpcode::SetThrottle)
                            || low_byte == 0x11
                            || low_byte == 0x10
                        {
                            let duty = if low_byte == 0x11 || low_byte == 0x10 {
                                ((q0 >> 8) & 0xFF) as u32
                            } else {
                                q0 as u32
                            };
                            st.duty_cycle_percent = duty.clamp(1, 100);
                        }
                        write_le_u32(&mut inline_data, 0, st.duty_cycle_percent);
                    }
                    Ok(DeepseaFwCommandOpcode::RunControl) => {
                        let q0 = cmd.payload_u64(0);
                        let ctrl_val = ((q0 >> 4) & 0x0F) as u8;
                        let hw_t = ((q0 >> 8) & 0xFF) as u8;
                        let hw_i = ((q0 >> 16) & 0xFF) as u8;
                        match ctrl_val {
                            2 => {
                                st.core_run_status.insert((hw_t, hw_i), 1);
                            }
                            1 | 3 | 4 => {
                                st.core_run_status.insert((hw_t, hw_i), 0);
                                if ctrl_val == 4 {
                                    st.arch_regs.insert((hw_t, hw_i, 1), 0);
                                }
                            }
                            6 => {
                                st.arch_regs.insert((hw_t, hw_i, 1), cmd.payload_u64(1));
                            }
                            _ => {}
                        }
                    }
                    Ok(DeepseaFwCommandOpcode::RunStatus) => {
                        let q0 = cmd.payload_u64(0);
                        let hw_t = ((q0 >> 8) & 0xFF) as u8;
                        let hw_i = ((q0 >> 16) & 0xFF) as u8;
                        let rs = st.core_run_status.get(&(hw_t, hw_i)).copied().unwrap_or(0);
                        // Matches `kCoreStateMap` (`@ .rodata 0x0481d457` in `libtpu.so` `v0.0.55`):
                        // `fw_state = 3 -> CoreState::RUNNING (0)`, `fw_state = 2 -> CoreState::HALTED (2)`.
                        let fw_state = if rs == 1 { 3_u8 } else { 2_u8 };
                        inline_data[0] = 0x01;
                        inline_data[1] = fw_state;
                    }
                    Ok(DeepseaFwCommandOpcode::IndirectState) => {
                        let (host_iova, byte_len) = cmd.indirect_buffer();
                        let q0 = cmd.payload_u64(0);
                        let is_write = ((q0 >> 4) & 1) != 0;
                        let hw_t = ((q0 >> 8) & 0xFF) as u8;
                        let hw_i = ((q0 >> 16) & 0xFF) as u8;
                        let res = ((q0 >> 32) & 0xFFFF) as u16;
                        let word_off = cmd.payload_u64(1);
                        let mut buf = vec![0_u8; byte_len as usize];
                        if is_write {
                            if Self::read_iommu_host_bytes(st, host_iova, &mut buf) {
                                match res {
                                    3 => st.core_imem.entry((hw_t, hw_i)).or_default().write_bytes(word_off * 4, &buf),
                                    4 => st.core_smem.entry((hw_t, hw_i)).or_default().write_bytes(word_off * 4, &buf),
                                    _ => {
                                        let v = if buf.len() >= 8 {
                                            read_le_u64(&buf, 0)
                                        } else {
                                            u64::from(read_le_u32(&buf, 0))
                                        };
                                        st.arch_regs.insert((hw_t, hw_i, res), v);
                                    }
                                }
                            } else {
                                dom = 1;
                                code = 2;
                            }
                        } else {
                            match res {
                                3 => {
                                    if let Some(im) = st.core_imem.get(&(hw_t, hw_i)) {
                                        buf = im.read_bytes(word_off * 4, byte_len as usize);
                                    }
                                }
                                4 => {
                                    if let Some(sm) = st.core_smem.get(&(hw_t, hw_i)) {
                                        buf = sm.read_bytes(word_off * 4, byte_len as usize);
                                    }
                                }
                                _ => {
                                    let v = st.arch_regs.get(&(hw_t, hw_i, res)).copied().unwrap_or(0);
                                    let vb = v.to_le_bytes();
                                    let n = buf.len().min(8);
                                    if let (Some(dst_s), Some(src_s)) = (buf.get_mut(..n), vb.get(..n)) {
                                        dst_s.copy_from_slice(src_s);
                                    }
                                }
                            }
                            if !Self::write_iommu_host_bytes(st, host_iova, &buf) {
                                dom = 1;
                                code = 3;
                            }
                        }
                    }
                    Ok(DeepseaFwCommandOpcode::SyncFlag) => {
                        let q0 = cmd.payload_u64(0);
                        let q1 = cmd.payload_u64(1);
                        let val = ((q0 >> 32) & 0xFFFF_FFFF) as u32;
                        let done_mode = ((q0 >> 4) & 0x3) as u8;
                        let pub_bit = ((q0 >> 6) & 1) != 0;
                        let off = (q1 & 0xFFFF) as u16;
                        let op = ((q1 >> 16) & 0xFF) as u8;
                        let sf_core = ((q1 >> 24) & 0xFF) as u8;
                        let sf_idx = ((q1 >> 32) & 0xFF) as u8;
                        let entry = st.sync_flags.entry((sf_core, sf_idx, off)).or_insert((0, false, false));
                        match op {
                            2 => entry.0 = val,
                            4 => entry.1 = done_mode == 1,
                            6 => entry.2 = pub_bit,
                            7 => entry.0 = entry.0.wrapping_add(val),
                            _ => {}
                        }
                        inline_data[0] =
                            0x01 | (u8::from(entry.1) << 4) | (u8::from(entry.2) << 5);
                        write_le_u32(&mut inline_data, 4, entry.0);
                        inline_data[8] = u8::from(entry.1);
                    }
                    Ok(DeepseaFwCommandOpcode::Dma) => {
                        if let Ok(req) = decode_dma_command(&cmd)
                            && let Ok(len) = usize::try_from(req.byte_len)
                            && let Some(payload) = Self::read_endpoint(st, &req.source, len)
                            && Self::write_endpoint(st, &req.destination, &payload)
                        {
                            let delta = if req.sync_update_mode == FwDmaSyncUpdateMode::CountDones {
                                1_u32
                            } else {
                                (len.div_ceil(4)) as u32
                            };
                            for (sfc, sfi, sfo) in
                                [req.source.sync_flag, req.destination.sync_flag]
                                    .into_iter()
                                    .flatten()
                            {
                                let e = st
                                    .sync_flags
                                    .entry((sfc, sfi, sfo))
                                    .or_insert((0, false, false));
                                e.0 = e.0.wrapping_add(delta);
                                // Simulate running `continuation_bootloader` consuming a 27-word-tailed ContinuationDescriptor
                                if (sfc == 1 || sfc == 2)
                                    && matches!(sfo, 507 | 1 | 4046..=4078)
                                    && st.core_run_status.get(&(sfc, sfi)).copied().unwrap_or(0)
                                        == 1
                                    && payload.len() >= 108
                                    && !st
                                        .fault_flags
                                        .contains(MockVfFaultFlags::HOLD_CONTINUATION_COMPLETION)
                                {
                                    let tail_base = payload.len() - 108;
                                    let desc_state = read_le_u32(&payload, tail_base + 5 * 4);
                                    let run_id_low = read_le_u32(&payload, tail_base + 21 * 4);
                                    if desc_state == 1 && run_id_low > 0 {
                                        let comp_off = if sfc == 2 {
                                            7161_u16
                                        } else if sfo >= 4046 {
                                            4089_u16
                                        } else {
                                            505_u16
                                        };
                                        let comp_val = if st
                                            .fault_flags
                                            .contains(MockVfFaultFlags::CONTINUATION_TRAP)
                                        {
                                            st.fault_flags
                                                .remove(MockVfFaultFlags::CONTINUATION_TRAP);
                                            (run_id_low & 0x3FFF_FFFF) | 0x4000_0000
                                        } else {
                                            run_id_low & 0x3FFF_FFFF
                                        };
                                        st.sync_flags
                                            .insert((sfc, sfi, comp_off), (comp_val, false, false));
                                    }
                                }
                            }
                        } else {
                            dom = 2;
                            code = 1;
                        }
                    }
                    Ok(DeepseaFwCommandOpcode::CoreDump | DeepseaFwCommandOpcode::PowerManagement)
                    | Err(_) => {
                        dom = 1;
                        code = 0xFF;
                    }
                }
            }

            let next_resp_tail = resp_tail.wrapping_add(1) & wrap_mask;
            // Enforce genuine 256-slot response-ring capacity: if host failed to advance
            // `offsets.resp_head` (`base + 0x2C`), `next_resp_tail == host_resp_head` overflows!
            if next_resp_tail == host_resp_head {
                dom = 2;
                code = 0x1C;
            }
            let echoed_tag = if st
                .fault_flags
                .contains(MockVfFaultFlags::RESPONSE_TAG_MISMATCH)
            {
                st.fault_flags
                    .remove(MockVfFaultFlags::RESPONSE_TAG_MISMATCH);
                crate::types::FirmwareCommandTag(cmd.command_tag().0.wrapping_add(0xDEAD))
            } else {
                cmd.command_tag()
            };
            let resp = ResponseQueueEntry {
                command_tag: echoed_tag,
                status_domain: dom,
                status_code: code,
                firmware_ticks: st.fw_ticks,
                inline_data,
            };
            let resp_slot = resp_tail & wrap_mask;
            let _ = Self::write_iommu_host_bytes(
                st,
                resp_iova + u64::from(resp_slot) * (FW_RESPONSE_ENTRY_BYTES as u64),
                &resp.to_bytes(),
            );
            cur_head = cur_head.wrapping_add(1) & wrap_mask;
            resp_tail = next_resp_tail;
        }

        st.bar0_regs.insert(self.offsets.cmd_head.0, cur_head);
        // Keep BAR0 `resp_tail` at `0xFFFF_FFFF` matching physical SR-IOV VF BAR0 (`v5e`–`v7x`)!
        st.bar0_regs.insert(self.offsets.resp_tail.0, 0xFFFF_FFFF);
        st.fw_resp_tail = resp_tail;
        let status_flags = if st.fault_flags.contains(MockVfFaultFlags::STATE_PAGE_FAULT) {
            st.fault_flags.remove(MockVfFaultFlags::STATE_PAGE_FAULT);
            1_u32 | FW_STATE_PAGE_FAULT_BIT
        } else {
            1_u32
        };
        let mut state_words = [0_u8; 12];
        write_le_u32(&mut state_words, 0, cur_head);
        write_le_u32(&mut state_words, 4, resp_tail);
        write_le_u32(&mut state_words, 8, status_flags);
        let _ = Self::write_iommu_host_bytes(st, state_iova, &state_words);
    }
}

impl SiliconMmioTransport for MockVfFirmwareQueueResponder {
    fn bar_aperture_size(&self, bar_index: u8) -> Option<ByteSize> {
        match bar_index {
            0 => Some(ByteSize(usize::try_from(4_u64 << 30).unwrap_or(usize::MAX))),
            4 => Some(ByteSize(16 * 1024 * 1024)),
            _ => None,
        }
    }

    fn read_gcsr_u32(&self, bar_index: u8, offset: MmioOffset) -> LibTpuResult<u32> {
        if bar_index != 0 && bar_index != 4 {
            return Err(LibTpuError::MmioOutOfBounds {
                bar_index,
                offset: offset.0,
                size: 4,
            });
        }
        Ok(self
            .state
            .lock()
            .bar0_regs
            .get(&offset.0)
            .copied()
            .unwrap_or(0))
    }

    fn write_gcsr_u32(&self, bar_index: u8, offset: MmioOffset, value: u32) -> LibTpuResult<()> {
        if bar_index != 0 && bar_index != 4 {
            return Err(LibTpuError::MmioOutOfBounds {
                bar_index,
                offset: offset.0,
                size: 4,
            });
        }
        let mut st = self.state.lock();
        st.bar0_regs.insert(offset.0, value);
        if offset == self.offsets.queue_control {
            if value == u32::from(FirmwareQueueControlMode::Open) {
                let next_status = st.open_fault_status.unwrap_or_else(|| {
                    (FirmwareQueueStateFlags::OPEN | FirmwareQueueStateFlags::IDLE).bits()
                });
                st.bar0_regs.insert(self.offsets.queue_status.0, next_status);
            } else {
                st.bar0_regs.insert(
                    self.offsets.queue_status.0,
                    FirmwareQueueStateFlags::IDLE.bits(),
                );
                st.bar0_regs.insert(self.offsets.cmd_head.0, 0);
                st.bar0_regs.insert(self.offsets.resp_head.0, 0);
                st.bar0_regs.insert(self.offsets.resp_tail.0, 0xFFFF_FFFF);
                st.fw_resp_tail = 0;
            }
        } else if offset == self.offsets.cmd_tail_doorbell {
            self.process_doorbell(&mut st, value);
        }
        drop(st);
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

/// Deterministic `VFIO` `SyscallProvider` binding `VFIO_IOMMU_MAP_DMA` / `VFIO_IOMMU_UNMAP_DMA`
/// directly into [`MockVfFirmwareQueueResponder`] (with optional `ioctl` fault injection).
#[derive(Debug)]
pub struct MockVfioIommuSyscalls {
    /// Shared firmware responder receiving mapped host IOVA ranges.
    pub responder: std::sync::Arc<MockVfFirmwareQueueResponder>,
    /// Optional 1-based `VFIO_IOMMU_MAP_DMA` call index to fail (`Some(2)` fails 2nd map, etc.).
    fail_on_map_call: Mutex<Option<u32>>,
    /// Monotonic `VFIO_IOMMU_MAP_DMA` invocation counter.
    map_calls: Mutex<u32>,
}

impl MockVfioIommuSyscalls {
    /// Creates a new [`MockVfioIommuSyscalls`] attached to `responder`.
    ///
    /// # Arguments
    ///
    /// * `responder` - Target [`MockVfFirmwareQueueResponder`].
    #[must_use]
    pub const fn new(responder: std::sync::Arc<MockVfFirmwareQueueResponder>) -> Self {
        Self {
            responder,
            fail_on_map_call: Mutex::new(None),
            map_calls: Mutex::new(0),
        }
    }

    /// Configures `VFIO_IOMMU_MAP_DMA` to fail on the `n`th (`1`-based) call to test partial rollback.
    ///
    /// # Arguments
    ///
    /// * `call_index` - Optional `1`-based map call index to fail.
    pub fn set_fail_on_map_call(&self, call_index: Option<u32>) {
        *self.fail_on_map_call.lock() = call_index;
        *self.map_calls.lock() = 0;
    }
}

impl SyscallProvider for MockVfioIommuSyscalls {
    fn open_device(&self, _path: &str) -> LibTpuResult<i32> {
        Ok(10)
    }

    fn ioctl_device(&self, _fd: i32, _request: u64, _payload_size: usize) -> LibTpuResult<i32> {
        Ok(0)
    }

    fn ioctl_bytes(&self, _fd: i32, request: u64, payload: &mut [u8]) -> LibTpuResult<i32> {
        if request == VFIO_IOMMU_MAP_DMA_IOCTL && payload.len() == size_of::<VfioDmaMapIoctl>() {
            let call_num = {
                let mut g = self.map_calls.lock();
                *g = g.saturating_add(1);
                *g
            };
            if *self.fail_on_map_call.lock() == Some(call_num) {
                return Err(LibTpuError::IoctlFailed {
                    request,
                    errno: 12,
                    message: String::from("MockVfioIommuSyscalls::VFIO_IOMMU_MAP_DMA"),
                });
            }
            let req: VfioDmaMapIoctl = bytemuck::pod_read_unaligned(payload);
            if let Ok(sz) = usize::try_from(req.size) {
                self.responder.register_iommu_mapping(req.iova, req.vaddr, sz);
            }
        } else if request == VFIO_IOMMU_UNMAP_DMA_IOCTL
            && payload.len() == size_of::<VfioDmaUnmapIoctl>()
        {
            let req: VfioDmaUnmapIoctl = bytemuck::pod_read_unaligned(payload);
            self.responder.unregister_iommu_mapping(req.iova);
        }
        Ok(0)
    }

    fn close_device(&self, _fd: i32) -> LibTpuResult<()> {
        Ok(())
    }
}
