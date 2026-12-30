//! Authenticated BAR0 `SparseCore` (`SC0..SC3`) doorbell submission and HAL coverage tests.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

impl LinuxDeviceHal {
    /// Programs `SC0..SC3` BAR0 `SPMEM` bank window, `TC <-> SC` `SyncFlag` handshake, and
    /// `BAR0_CSR_SPARSECORE_RUN_CONTROL` hardware doorbell on ungated physical silicon.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target [`DeviceId`].
    /// * `subcore_id` - Physical `SparseCore` subcore index (`0..3`).
    /// * `spmem_bank_mask` - Active `8`-bank `SPMEM` bitmask (`0x0F` / `0xF0` / `0xFF`).
    /// * `optimizer_opcode` - Fused `TEC` optimizer opcode (`0` = gather, `1` = `SGD`, `2` = `Adagrad`, `3` = `Adam`).
    /// * `max_queue_depth` - Hardware queue capacity bound (`64` on V2, `128` on V3).
    /// * `descriptor_bytes` - Packed `16`-byte (V2) or `24`-byte (V3) DMA descriptor ring bytes.
    /// * `sem_pair` - Asynchronous `TC <-> SC` `SyncFlag` overlap semaphore pair.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::DeviceNotFound`] if `device_id` is unknown, or
    /// [`LibTpuError::SparseCoreHardwareDoorbellError`] if `device_id` is hypervisor-gated,
    /// `subcore_id >= 4`, `descriptor_bytes` is empty/misaligned, or `queue_depth > max_queue_depth`.
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_lines)]
    pub fn submit_authenticated_sparsecore_doorbell_ring(
        &self,
        device_id: DeviceId,
        subcore_id: u8,
        spmem_bank_mask: u8,
        optimizer_opcode: u8,
        max_queue_depth: u32,
        descriptor_bytes: &[u8],
        sem_pair: crate::types::TcScOverlapSemaphorePair,
    ) -> LibTpuResult<u32> {
        if !self
            .topology
            .devices
            .iter()
            .any(|spec| spec.device_id == device_id)
        {
            return Err(LibTpuError::DeviceNotFound {
                device_id: device_id.0,
            });
        }
        let is_v3 = matches!(
            self.topology.generation,
            TpuGeneration::V6e | TpuGeneration::V7x
        );
        let descriptor_version = if is_v3 { 3_u8 } else { 2_u8 };
        let stride = if is_v3 { 24_usize } else { 16_usize };
        let hib_state = self
            .hib_security_states
            .lock()
            .get(&device_id)
            .copied()
            .unwrap_or_default();
        if !hib_state.is_silicon_ungated()
            || subcore_id >= 4
            || max_queue_depth == 0
            || descriptor_bytes.is_empty()
            || (descriptor_bytes.len() % stride) != 0
        {
            return Err(LibTpuError::sparse_core_hardware_doorbell_error(
                device_id.0,
                subcore_id,
                descriptor_version,
                u32::try_from(descriptor_bytes.len() / stride).unwrap_or(u32::MAX),
                spmem_bank_mask,
                format!(
                    "Invalid SC{subcore_id} BAR0 doorbell on {} (hib_state={hib_state}, \
                     bytes={}, stride={stride}, max_depth={max_queue_depth})",
                    self.topology.generation,
                    descriptor_bytes.len()
                ),
            ));
        }
        let queue_depth = u32::try_from(descriptor_bytes.len() / stride).unwrap_or(u32::MAX);
        if queue_depth > max_queue_depth
            || self
                .device_poisons
                .lock()
                .get(&device_id)
                .is_some_and(Option::is_some)
        {
            return Err(LibTpuError::sparse_core_hardware_doorbell_error(
                device_id.0,
                subcore_id,
                descriptor_version,
                queue_depth,
                spmem_bank_mask,
                format!(
                    "SC{subcore_id} BAR0 descriptor ring overflow or poisoned device \
                     (depth={queue_depth}, max_depth={max_queue_depth})"
                ),
            ));
        }

        let spmem_half_base = if (spmem_bank_mask & 0xF0) != 0 {
            if is_v3 { 262_144_u64 } else { 131_072_u64 }
        } else {
            0_u64
        };
        let window_csr = BAR0_CSR_SPARSECORE_SPMEM_WINDOW_BASE
            + u64::from(subcore_id) * BAR0_CSR_SPARSECORE_SPMEM_WINDOW_STRIDE;
        let window_word = ((u64::from(spmem_bank_mask) << 48)
            | (u64::from(queue_depth).saturating_mul(stride as u64) << 32))
            | spmem_half_base;
        self.write_bar0_csr(window_csr, window_word);

        let prefetch_flag = sem_pair.sc_done_flag.0.saturating_add(1);
        let handshake_word = u64::from(sem_pair.tc_ready_flag.0 & 0xFFFF)
            | (u64::from(sem_pair.sc_done_flag.0 & 0xFFFF) << 16)
            | (u64::from(prefetch_flag & 0xFFFF) << 32);
        self.write_bar0_csr(BAR0_CSR_SPARSECORE_SYNC_HANDSHAKE, handshake_word);

        let run_ctrl = 1_u64
            | (u64::from(1_u8 << subcore_id) << 8)
            | (u64::from(subcore_id) << 16)
            | (u64::from(optimizer_opcode) << 24);
        self.write_bar0_csr(BAR0_CSR_SPARSECORE_RUN_CONTROL, run_ctrl);
        Ok(queue_depth)
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod doorbell_and_graduation_cov_tests {
    //! Unit tests covering SR-IOV dirty-set fallback, HIB graduation, and resident slab branches.

    #[allow(clippy::wildcard_imports)]
    use super::*;
    use crate::compiler::isa::{GenerationIsaCodec as _, ViperfishIsaCodec};
    use crate::compiler::llo::LloBundle;
    use crate::config::HardwareDispatchMode;
    use crate::hal::emulator::{HBM_SLAB_MIN_BYTES, SparseHbmStore};
    use crate::hal::registers::AuthenticatedHibFirmwareDescriptor;

    /// Verifies `read_device_memory` and `copy_device_to_device` fall back cleanly to host
    /// staging when `sriov_device_resident_dirty` is set without an active `sriov_vf_hbms` store.
    #[test]
    fn test_sriov_dirty_without_vf_hbm_falls_back_to_host_staging() {
        let mut hal = LinuxDeviceHal::with_raw_fd(
            KernelDriverMode::Gasket,
            EmulatedKernelDriverBackend::default(),
            3,
            &TpuInitConfig::default(),
        );
        hal.isolate_runtime_state_for_test();
        let dev = DeviceId(0);
        let src = hal
            .allocate_device_memory(dev, MemoryKind::DeviceHbm, ByteSize(256))
            .unwrap_or(DeviceAddress(0));
        let dst = hal
            .allocate_device_memory(dev, MemoryKind::DeviceHbm, ByteSize(256))
            .unwrap_or(DeviceAddress(0));
        assert_ne!(src.0, 0);
        assert_ne!(dst.0, 0);

        let payload = [0x42_u8; 16];
        assert!(hal.write_device_memory(dev, src, &payload).is_ok());

        let _ = hal.sriov_device_resident_dirty.lock().insert((dev, src.0));
        let mut read_back = [0_u8; 16];
        assert!(hal.read_device_memory(dev, src, &mut read_back).is_ok());
        assert_eq!(read_back, payload);

        let _ = hal.sriov_device_resident_dirty.lock().insert((dev, src.0));
        assert!(
            hal.copy_device_to_device(dev, src, dev, dst, ByteSize(16))
                .is_ok()
        );
        let mut copied_back = [0_u8; 16];
        assert!(hal.read_device_memory(dev, dst, &mut copied_back).is_ok());
        assert_eq!(copied_back, payload);

        assert!(hal.deallocate_device_memory(dev, src).is_ok());
        assert!(hal.deallocate_device_memory(dev, dst).is_ok());
    }

    /// Exercises `graduate_authenticated_hib_with_lease_and_mxu_islands` when firmware is supplied
    /// without an expected digest, when a lease socket is ignored under `ForceDisable`, and when a
    /// negotiated lease without `sysfs_accel_root` remains `HypervisorGatedGuest` under `Auto`.
    #[test]
    fn test_graduate_hib_optional_digest_force_disable_and_gated_lease() {
        let cfg = TpuInitConfig {
            generation: TpuGeneration::V5e,
            ..TpuInitConfig::default()
        };
        let mut hal = LinuxDeviceHal::with_raw_fd(
            KernelDriverMode::Gasket,
            EmulatedKernelDriverBackend::default(),
            3,
            &cfg,
        );
        hal.isolate_runtime_state_for_test();

        let pid = std::process::id();
        let tmp = std::env::temp_dir();
        let fw_path = tmp.join(format!("libtpu_hib_grad_cov_fw_{pid}.bin"));
        let lease_path = tmp.join(format!("libtpu_hib_grad_cov_lease_{pid}.sock"));
        let canonical_fw =
            AuthenticatedHibFirmwareDescriptor::canonical_signed_firmware_image(TpuGeneration::V5e);
        assert!(std::fs::write(&fw_path, canonical_fw).is_ok());
        assert!(std::fs::write(&lease_path, b"fd=42,epoch=7").is_ok());
        let lease_str = lease_path.to_string_lossy().into_owned();

        let disabled_rep = hal.graduate_authenticated_hib_with_lease_and_mxu_islands(
            DeviceId(0),
            HardwareDispatchMode::ForceDisable,
            None,
            None,
            Some(&fw_path),
            None,
            Some(&lease_str),
        );
        assert!(disabled_rep.is_ok());
        if let Ok(rep) = disabled_rep {
            assert!(rep.verified_microcode_digest.is_some());
            assert!(rep.inherited_lease_fd.is_none());
        }

        let missing_fw_path = tmp.join(format!("libtpu_hib_grad_cov_missing_fw_{pid}.bin"));
        let _ = std::fs::remove_file(&missing_fw_path);
        let missing_disabled_rep = hal.graduate_authenticated_hib_with_lease_and_mxu_islands(
            DeviceId(0),
            HardwareDispatchMode::ForceDisable,
            None,
            None,
            Some(&missing_fw_path),
            None,
            Some(&lease_str),
        );
        assert!(missing_disabled_rep.is_ok());

        let empty_fw_dir = tmp.join(format!("libtpu_hib_grad_cov_empty_dir_{pid}"));
        let _ = std::fs::create_dir_all(&empty_fw_dir);
        let auto_rep = hal.graduate_authenticated_hib_with_lease_and_mxu_islands(
            DeviceId(0),
            HardwareDispatchMode::Auto,
            None,
            Some(&empty_fw_dir),
            None,
            None,
            Some(&lease_str),
        );
        let _ = std::fs::remove_dir_all(&empty_fw_dir);
        assert!(auto_rep.is_ok());
        if let Ok(rep) = auto_rep {
            assert!(rep.verified_microcode_digest.is_none());
            assert_eq!(
                rep.inherited_lease_fd,
                crate::types::VfioDaemonLeaseFd::new(42).ok()
            );
            assert!(rep.active_mxu_islands.is_empty());
        }

        let _ = std::fs::remove_file(&fw_path);
        let _ = std::fs::remove_file(&lease_path);
    }

    /// Exercises `execute_sriov_vf_iommu_staged_bitstream` when non-contiguous inputs check
    /// `sriov_device_resident_dirty` and when `>= 64 KiB` outputs span both donated (unreserved)
    /// and non-donated HBM extents.
    #[test]
    fn test_sriov_vf_staged_bitstream_resident_dirty_and_huge_output_reservation() {
        let cfg = TpuInitConfig {
            generation: TpuGeneration::V5e,
            ..TpuInitConfig::default()
        };
        let mut hal = LinuxDeviceHal::with_raw_fd(
            KernelDriverMode::Gasket,
            EmulatedKernelDriverBackend::default(),
            3,
            &cfg,
        );
        hal.isolate_runtime_state_for_test();
        let dev = DeviceId(0);

        let one_bundle = ViperfishIsaCodec::encode_bundle(&LloBundle::default());
        let store = Arc::new(parking_lot::Mutex::new(SparseHbmStore::new()));
        store
            .lock()
            .write_bytes(HBM_IMEM_TENSORCORE_BASE, &one_bundle);
        let _ = hal.sriov_vf_hbms.lock().insert(dev, Arc::clone(&store));

        let donated_addr = 0x2000_0000_u64;
        let cold_in_addr = 0x2100_0000_u64;
        let fresh_out_addr = 0x2200_0000_u64;

        let _ = hal
            .sriov_device_resident_dirty
            .lock()
            .insert((dev, donated_addr));
        let in_descs = [(donated_addr, 8192_usize), (cold_in_addr, 8192_usize)];
        let out_descs = [
            (donated_addr, HBM_SLAB_MIN_BYTES),
            (fresh_out_addr, HBM_SLAB_MIN_BYTES),
        ];

        let exec_res = hal.execute_sriov_vf_iommu_staged_bitstream(
            dev,
            HBM_IMEM_TENSORCORE_BASE,
            one_bundle.len(),
            0,
            0,
            &in_descs,
            &out_descs,
            0,
        );
        assert!(exec_res.is_ok());
        assert!(
            store
                .lock()
                .contiguous_slice(donated_addr, HBM_SLAB_MIN_BYTES)
                .is_some()
        );
    }
}
