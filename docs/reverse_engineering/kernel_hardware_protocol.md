# Kernel, Hardware, Ioctl & Protobuf Protocol Specification (`libtpu-0.0.55`)

## 1. Kernel Driver Backends (`asic_sw::driver`)
`libtpu.so` contains two user-space PCIe device access backends in namespace `asic_sw::driver`:
1. **Gasket / Accel Kernel Driver (`KernelPcieEndpoint`, `KernelDmaMapper`, `GasketEventfdRegistrator`, `GasketDeviceInspector`)**:
   - Device paths: `/dev/accel0` .. `/dev/accel63`
   - Sysfs paths: `/sys/class/accel/accel<N>/` (`bar_size`, `mmap_offset`, `pci_address`, `driver_version`, `numa_node`, `reset_count`, `write_open_count`, `status`, `is_device_owned`, `device_owner`, `framework_version`, `user_mem_ranges`, `interrupt_counts`, `chip_model`).
2. **VFIO User-Space PCIe Driver (`VfioDeviceAccess`, `VfioPcieEndpoint`, `VfioKernelDmaMapper`, `VfioInterruptEventfdRegistrator`, `VfioDeviceInspector`)**:
   - Container path: `/dev/vfio/vfio` (`kVfioDevicePath` @ `0x0953670c`)
   - IOMMU group paths: `/dev/vfio/<iommu_group>`
   - Sysfs PCIe discovery paths: `/sys/bus/pci/devices/<bdf>/iommu_group`, `physfn`, `resource`, `sriov_vf`.

## 2. Exact `ioctl` Command Numbers Extracted from Machine Code

### 2.1 Gasket (`0xdc` Magic) Ioctls
| Method in `libtpu.so` | Address | Ioctl Hex | Decoded `_IO*` Macro | Payload Size | Purpose |
| :--- | :--- | :--- | :--- | ---: | :--- |
| `KernelDmaMapper::GetNumberSupportedSimpleAddresses` | `0x0b627090` | `0xc020dc05` | `_IOWR(0xdc, 0x05, gasket_page_table_ioctl)` | 32 bytes | Queries simple page table size |
| `KernelDmaMapper::SetNumberSimpleAddresses` | `0x0b627140` | `0x4020dc07` | `_IOW(0xdc, 0x07, gasket_page_table_ioctl)` | 32 bytes | Partitions simple vs extended page tables |
| `KernelDmaMapper::MapMemory` | `0x0b626e90` | `0x4020dc08` | `_IOW(0xdc, 0x08, gasket_page_table_ioctl)` | 32 bytes | Maps host virtual pages to device DMA address |
| `KernelDmaMapper::UnmapMemory` | `0x0b626f10` | `0x4020dc09` | `_IOW(0xdc, 0x09, gasket_page_table_ioctl)` | 32 bytes | Unmaps host virtual pages from device DMA address |
| `GasketEventfdRegistrator::RegisterEventFd` | `0x0b627950` | `0x4020dc0b` | `_IOW(0xdc, 0x0b, gasket_interrupt_eventfd)` | 32 bytes | Binds an `eventfd` to a TPU interrupt index |
| `GasketEventfdRegistrator::UnregisterEventFd` | `0x0b6279a0` | `0x4008dc0c` | `_IOW(0xdc, 0x0c, uint64_t)` | 8 bytes | Clears an interrupt `eventfd` binding |
| `KernelDmaMapper::MapDmaBufMemory` | `0x0b626ed0` | `0x4018dc0d` | `_IOW(0xdc, 0x0d, gasket_page_table_dmabuf)` | 24 bytes | Maps a `dma_buf` fd into TPU DMA space |

### 2.2 VFIO (`0x3b` / `';'` Magic) Ioctls
| Method in `libtpu.so` | Address | Ioctl Hex | Standard VFIO Constant | Payload Size | Purpose |
| :--- | :--- | :--- | :--- | ---: | :--- |
| `VfioInterruptEventfdRegistrator::RegisterEventFd` | `0x19f9e340` | `0x00003b6e` | `VFIO_DEVICE_SET_IRQS` | 24 bytes | Configures MSI-X interrupt signaling with `eventfd` (`flags = 0x24`) |
| `VfioKernelDmaMapper::MapMemory` | `0x19fa5b30` | `0x00003b71` | `VFIO_IOMMU_MAP_DMA` | 32 bytes | Maps host VMA into IOMMU IOVA (`flags = 0x3` READ\|WRITE, page shift `<< 12`) |
| `VfioKernelDmaMapper::UnmapMemory` | `0x19fa5ba0` | `0x00003b72` | `VFIO_IOMMU_UNMAP_DMA` | 24 bytes | Unmaps IOMMU IOVA range (page shift `<< 12`) |

## 3. TPU Chip Generations, PCIe IDs & Internal Codenames (`asic_sw::deepsea`)
All Google Cloud TPU PCIe endpoints share PCIe Vendor ID **`0x1AE0`** (`Google, Inc.`):
- **TPU v2 (`Jellyfish`, Device ID `0x0027`, rev `0x00`)**: 2 TensorCores/chip, 8 GiB HBM per core (16 GiB/chip), 1 MXU per core (`128x128`).
- **TPU v3 (`Dragonfish`, Device ID `0x0027`, rev `0x01`)**: 2 TensorCores/chip, 16 GiB HBM per core (32 GiB/chip), 2 MXUs per core (`128x128`).
- **TPU v4 (`Pufferfish` / `pxc` / `pfc`, Device ID `0x005e`, subsys `0x0051`)**: 2 TensorCores/chip (Megacore unified), 32 GiB HBM/chip, SparseCore v1 (4 per chip), 3D torus optical ICI.
- **TPU v4lite (`Pufferfish Lite` / `plc`, Device ID `0x0056`)**: 1 TensorCore/chip, 16 GiB HBM/chip.
- **TPU v5e / v5lite (`Viperfish` / `vxc` / `vlc`, Device ID `0x0063`)**: 1 TensorCore/chip, 16 GiB HBM/chip, 4 MXUs (`128x128`), 2D/3D ICI.
- **TPU v5p (`Viperfish` / `vxc` / `vfc`, Device ID `0x0062`)**: 2 TensorCores/chip (Megacore), 95 GiB HBM/chip, 4 SparseCores/chip, 3D torus ICI.
- **TPU v6e / Trillium (`Ghostfish` / `gxc` / `glc`, Device ID `0x006F`)**: 1 TensorCore/chip, 32 GiB HBM/chip, `256x256` MXU, SparseCore v2, 2x peak FLOPs and HBM bandwidth over v5e.
- **TPU7x (`Ironwood` / `iwc`, Device ID `0x0076`)**: 2 TensorCores/chip, 192 GiB HBM3e/chip, `256x256` MXU, SparseCore v3, 3D optical ICI.

## 4. BAR0 / BAR2 MMIO Control & Status Register (CSR) Map
Decompression of the Brotli-encoded `asic_sw.tools.RegisterTranslatorData` tables embedded in `filewrapper_toc` (`vfc_pf_csrs.br` @ `0x03f93db0`, `gfc_pf_csrs.br` @ `0x056192e0`, `glc_pf_csrs.br` @ `0x05922810`, `vlc_pf_csrs.br` @ `0x09536fb0`) and `TpuChipConfigProto` (`pufferfish_chip_configs_megacore_dense.binarypb`, `viperfish_chip_configs_megacore.binarypb`, `6acc60406_chip_configs_torch.binarypb`) yields the exact per-generation hardware offsets:
- **Viperfish Lite (`vlc` / TPU v5e)**:
  - `vlc_tc_tcs_tc_main_tcs_core_state`: `RUN_STATUS = 0xA842_2018`, `PC = 0xA842_2058`, `PROGRAM_LOCATION = 0xA842_20A0`
  - `vlc_tc_tcs_tc_main_status`: `SYNC_FLAG_OVERFLOW_REMOTE_ERROR_DATA = 0xA842_30B8`, `SCALAR_PROGRAM_ERROR_DATA = 0xA842_30C0`, `VECTOR_PROGRAM_ERROR_DATA = 0xA842_30C8`, `VWAIT_STATE = 0xA842_30F8`, `VWAIT_SYNC_FLAG_STATE = 0xA842_3100`, `VWAIT_COUNTER = 0xA842_3108`
- **Viperfish (`vfc` / TPU v5p)**:
  - `chip_tc_0_tcs_tc_main_tcs_core_state`: `RUN_STATUS = 0xC403_A018`, `PC = 0xC403_A058`, `PROGRAM_LOCATION = 0xC403_A0A0`
  - `chip_tc_0_tcs_tc_main_status`: `VWAIT_STATE = 0xC403_B1B8`, `VWAIT_SYNC_FLAG_STATE = 0xC403_B1C0`, `VWAIT_COUNTER = 0xC403_B1C8`
  - `chip_tc_1_tcs_tc_main_tcs_core_state`: `RUN_STATUS = 0xCC03_A018`, `PC = 0xCC03_A058`, `PROGRAM_LOCATION = 0xCC03_A0A0`
  - `chip_sc_0_scs_sc_main_scs_core_state`: `RUN_STATUS = 0xD184_1018`, `PC = 0xD184_1058`, `PROGRAM_LOCATION = 0xD184_10A0`
  - `completion_state_sync_flag_word_offset = 4089`, `hbm_reserved_word_offset = 3,187,408,896`
- **Ghostlite (`glc` / TPU v6e Trillium)**:
  - `chip_tc_tcs_tc_main_tcs_core_state`: `RUN_STATUS = 0xC220_2018`, `PC = 0xC220_2058`, `PROGRAM_LOCATION = 0xC220_20A0`
  - `chip_tc_tcs_tc_main_status`: `VWAIT_STATE = 0xC220_3048`, `VWAIT_SYNC_FLAG_STATE = 0xC220_3050`, `VWAIT_COUNTER = 0xC220_3058`
  - `chip_sc_0_scs_sc_main_scs_core_state`: `RUN_STATUS = 0xD284_1018`, `PC = 0xD284_1058`, `PROGRAM_LOCATION = 0xD284_10A0`
- **Ghostfish / Ironwood (`gfc` / `6acc60406` / TPU7x)**:
  - `chip_die0_oci_icr_0_global_config`: `GLOBAL_CHIP_ID = 0xA106_7000`
  - `chip_die0_tc_tcs_tc_main_tcs_core_state`: `RUN_STATUS = 0xA667_FA18`, `PC = 0xA667_FA58`, `PROGRAM_LOCATION = 0xA667_FAA0`
  - `chip_die0_tc_tcs_tc_main_status`: `VWAIT_STATE = 0xA667_F648`, `VWAIT_SYNC_FLAG_STATE = 0xA667_F650`, `VWAIT_COUNTER = 0xA667_F658`
  - `chip_die0_sc_0_scs_sc_main_scs_core_state`: `RUN_STATUS = 0xA7F2_0118`, `PROGRAM_LOCATION = 0xA7F2_01A0`
  - `completion_state_sync_flag_word_offset = 8185`, `hbm_reserved_word_offset = 3,187,408,896`
- **Runtime ABI (`current_tpu_runtime_abi.binarypb`, `972` bytes)**:
  - `base_abi_version = 168` (`TPU_RUNTIME_ABI_V168`)
  - `compiler_hash = "e3fedae1b04f1445cadc8008bb463434fe254ea86dd467c0b06c3e4e06256b92"` (`deepsea_compiler_hash.txt`)
  - `hardware_abi_versions`: `65537` (`0x10001` for `Jellyfish`/`Dragonfish`/`Pufferfish`/`Viperlite`) and `65539` (`0x10003` for `Viperfish`/`Ghostlite`/`6acc60406`).
  - `feature_versions`: includes `0x10 -> 131077` (`0x20005`) and `0xfe -> 1` in `0.0.55`, alongside `stepwatch_config.textproto` (`1,174` bytes, migrating `cause:` -> `attributed_cause:`) in `filewrapper_toc` (`230` entries) and `739` `protodesc_cold` `.proto` descriptors.
- **BAR2 (`0x0000_0000` ..)**: Direct HBM aperture / VMEM window mapping.

## 5. Embedded Protobuf Wire Schemas (`protodesc_cold`)
- **`xla.TileProto`**: tag `1` (`dimensions`, repeated `int64`).
- **`xla.LayoutProto`**: tag `1` (`minor_to_major`, repeated `int64`), tag `2` (`tiles`, repeated `TileProto`), tag `3` (`element_size_in_bits`, `int64`), tag `4` (`memory_space`, `int64`).
- **`xla.ShapeProto`**: tag `1` (`element_type`, `int32`), tag `2` (`dimensions`, repeated `int64`), tag `3` (`tuple_shapes`, repeated `ShapeProto`), tag `4` (`layout`, `LayoutProto`), tag `5` (`is_dynamic_dimension`, repeated `bool`).
- **`xla.OpSharding`**: tag `1` (`type`, `int32`), tag `2` (`tile_shape`, `ShapeProto`), tag `3` (`tile_assignment_dimensions`, repeated `int64`), tag `4` (`tile_assignment_devices`, repeated `int64`), tag `5` (`tuple_shardings`, repeated `OpSharding`), tag `6` (`replicate_on_last_tile_dim`, `bool`).
- **`xla.HloInstructionProto` / `xla.HloComputationProto` / `xla.HloModuleProto`**: wire-compatible XLA HLO DAG representation with instruction `name`, `opcode`, `shape`, `operand_ids`, `literal_bytes`, `dimensions`, and `id`.
- **`xla.ExecutableBuildOptionsProto` & `xla.CompileOptionsProto`**: `num_replicas`, `num_partitions`, `device_ordinal`, `result_layout`, `parameter_is_tupled_arguments`, and `env_option_overrides`.
- **`xla.DeviceAssignmentProto` & `xla.ComputationDeviceProto`**: `replica_count`, `computation_count`, and per-computation `replica_device_ids`.
- **`tpu.TpuTopologyArgsProto`, `tpu.TpuCompilationEnvironmentProto`, `tpu.TpuSerializedExecutableProto`, `tpu.TpuEmbeddingConfigurationProto`**: TPU mesh bounds, compilation flags, serialized VLIW executable payload, and SparseCore embedding table definitions.
- **`tensorflow.profiler.XSpace` (`XPlane`, `XLine`, `XEvent`, `XEventMetadata`, `XStat`, `XStatMetadata`)**: TensorBoard / `jax.profiler` trace protobuf hierarchy.

## 6. Environment Variables Read by `libtpu.so`
- **Initialization & Library Resolution**:
  - `TPU_LIBRARY_PATH`
  - `PJRT_TPU_LIBRARY_PATH` (delegates `GetTpuPjrtApi()` via `DlopenExternalPjrtApi` in `0.0.54+`)
  - `LIBTPU_INIT_ARGS`
  - `TPU_STDERR_LOG_LEVEL`, `TPU_MIN_LOG_LEVEL`, `TPU_MAX_LOG_SIZE_MB`, `TPU_VMODULE`
- **Topology & Device Discovery**:
  - `TPU_ACCELERATOR_TYPE`
  - `TPU_CHIPS_PER_HOST_BOUNDS`, `TPU_CHIPS_PER_PROCESS_BOUNDS`, `TPU_HOST_BOUNDS`, `TPU_PROCESS_BOUNDS`
  - `TPU_VISIBLE_DEVICES`, `TPU_VISIBLE_CHIPS`, `TPU_VISIBLE_DEVICE_PATHS`
  - `TPU_PROCESS_ADDRESSES`, `TPU_PROCESS_PORT`, `TPU_WORKER_HOSTNAMES`, `TPU_HOSTNAME_OVERRIDE`
  - `TPU_MEGACORE`, `TPU_TOPOLOGY_ALT`, `TPU_TOPOLOGY_WRAP`
- **DMA & Memory Management**:
  - `TPU_PREMAPPED_BUFFER_SIZE`, `TPU_PREMAPPED_BUFFER_PARTITION_COUNT`, `TPU_PREMAPPED_BUFFER_TRANSFER_THRESHOLD_BYTES`
  - `TPU_HBM_REPORT_ENABLE`, `TPU_HBM_REPORT_FREQUENCY`
- **Megascale & Multi-Slice**:
  - `MEGASCALE_COORDINATOR_ADDRESS`, `MEGASCALE_NUM_SLICES`, `MEGASCALE_SLICE_ID`, `MEGASCALE_TRANSPORT_TYPE`, `MEGASCALE_DEBUG_PORT`
- **Telemetry & Checkpointing**:
  - `TPU_RUNTIME_METRICS_ADDRESS`, `TPU_RUNTIME_METRICS_PORTS`, `TPU_RUNTIME_PRIMARY_METRIC_PORT`
  - `LIBTPU_CHECKPOINTING_ENABLED`, `LIBTPU_CHECKPOINTING_SAVE_PARALLEL`, `LIBTPU_CHECKPOINTING_IN_PLACE_RESTORE_ENABLE`

## 7. Live Cloud TPU v4-8 (`Pufferfish`, `0x1ae0:0x005e`) Empirical `strace` & `sysfs` Protocol

Captured directly on physical Google Cloud TPU v4-8 hardware (`project=multiml`, `zone=us-central2-b`, `instance=tpu-v6e-vm`, `Linux 5.19.0-1022-gcp`, `tpu_common` / `gasket` `driver_version=1.0.0`, `fw_version=2026.21.4.0`, `logic_model=0x34`) executing JAX `add` and `matmul` kernels under `libtpu-0.0.53.1`:

### 7.1 `PCIe` & `/sys/class/accel/accel0..3` Topology Layout
- **PCIe Functions**: `0000:00:04.0` (`accel0`), `0000:00:05.0` (`accel1`), `0000:00:06.0` (`accel2`), `0000:00:07.0` (`accel3`), each reporting `vendor=0x1ae0`, `device=0x005e`, `subsystem_device=0x0051`.
- **Physical `PCIe` `resource` BAR Windows**:
  - **BAR0** (`64 MiB` = `0x0400_0000`): `0x6800000000..0x6803ffffff` (`accel0`), `0x6804000000..0x6807ffffff` (`accel1`), `0x6808000000..0x680bffffff` (`accel2`), `0x680c000000..0x680fffffff` (`accel3`).
  - **BAR2** (`2 GiB` = `0x8000_0000`): `0x6600000000..0x667fffffff` (`accel0`), `0x6680000000..0x66ffffffff` (`accel1`), `0x6700000000..0x677fffffff` (`accel2`), `0x6780000000..0x67ffffffff` (`accel3`).
  - **BAR4** (`16 MiB` = `0x0100_0000`): `0x6810000000..0x6813ffffff`.
- **Gasket `sysfs` Attributes (`/sys/class/accel/accel<N>/`)**:
  - `bar_offsets`: `0: 0x0`, `2: 0x10000000` (user-space `mmap` `offset` cookies).
  - `bar_sizes` / `user_mem_ranges`: `0: 0x4000000` (`64 MiB`), `2: 0x80000000` (`2 GiB`).
  - `reset_on_open = 1`, `reset_on_close = 1`: opening `/dev/accel<N>` with `O_RDWR | O_CLOEXEC` automatically resets the ASIC slice and sets `is_device_owned = 1`; closing the last `O_RDWR` descriptor resets the chip and restores `is_device_owned = 0`.
  - `num_page_tables = 1`, `page_table_entries = 524288` (`524,288 * 4 KiB = 2 GiB` simple linear IOMMU window per chip).

### 7.2 Exact Runtime `openat` -> `mmap` -> `ioctl` Sequence (`add` & `matmul`)
Across initialization, compilation, buffer H2D/D2H transfers, `TensorCore` execution, and teardown, `libtpu.so` issues **only four** `ioctl` request codes per `/dev/accel<N>` chip:
1. **Chip Acquisition & Reset**:
   - `openat(AT_FDCWD, "/dev/accel0..3", O_RDWR | O_CLOEXEC)` -> sets `is_device_owned = 1` across all 4 chips (`GASKET_IOCTL_RESET` is implicit via `reset_on_open = 1`).
2. **BAR2 `DeepSea` CSR / HIB / HBM Window Mapping**:
   - `mmap(NULL, 0x80000000, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_LOCKED, fd, 0x10000000)` (`8` virtual mappings per chip = `32` `rw-p` VMAs across `accel0..3` backed by physical `0x6600000000`, `0x6680000000`, `0x6700000000`, `0x6780000000`).
3. **MSI-X Interrupt `eventfd` Registration (`31` vectors per chip)**:
   - `ioctl(fd, _IOW(0xdc, 0x0b, 0x20) /* 0x4020dc0b = GASKET_IOCTL_REGISTER_INTERRUPT */, &GasketInterruptMappingIoctl { interrupt, event_fd, bar_index: 2, reg_offset, reserved: 0 })`.
4. **Host Staging & Instruction Buffer IOMMU Pinning (`73` mappings on single-chip `add` + `matmul`)**:
   - `ioctl(fd, _IOW(0xdc, 0x08, 0x20) /* 0x4020dc08 = GASKET_IOCTL_MAP_BUFFER */, &GasketPageTableIoctl { page_table_index: 0, size, host_address, device_address })`.
5. **User-Space `TensorCore` Doorbell & SyncFlag Completion**:
   - With power/clock islands unclocked by the HIB/sequencer boot handshake, user space writes relocated VLIW `IMEM` bundles into IOMMU-mapped host/HBM memory (`HBM_IMEM_TENSORCORE_BASE = 0x0100_0000`), programs `PXC_CSRS` BAR2 `tc_0.tcs_core_state.PROGRAM_LOCATION` (`0x0403_A0A0`) and `PC` (`0x0403_A058`), rings `tc_0.tcs_core_state.RUN_STATUS` (`0x0403_A018`), and awaits `eventfd` wakeups + `tc_0.tc_main_status.VWAIT_SYNC_FLAG_STATE` (`0x0403_A108`).
   - **Clock-Gated MMIO Safety Invariant**: Directly reading or writing `PXC_CSRS` (`0x0403_A000..`) on a freshly reset `/dev/accel<N>` before the HIB/PLL clock-island handshake completes can stall PCIe transactions. `libtpu-rs` gates physical `TensorCore` submission behind `--xla_tpu_hw_dispatch=true` (`LinuxDeviceHal::submit_physical_asic_program`), probing sequencer readiness and returning `LibTpuError::HardwareTimeout` cleanly without wedging the kernel driver.
6. **Deterministic Teardown**:
   - `ioctl(fd, _IOW(0xdc, 0x09, 0x20) /* 0x4020dc09 = GASKET_IOCTL_UNMAP_BUFFER */, ...)`
   - `ioctl(fd, _IOW(0xdc, 0x0c, 0x08) /* 0x4008dc0c = GASKET_IOCTL_UNREGISTER_INTERRUPT */, &interrupt_idx)`
   - `munmap(...)` + `close(fd)` -> `reset_on_close = 1` transitions `is_device_owned` back `1 -> 0`.

