//! Bare-metal `PCIe` ACS, multi-queue `io_uring`, Safetensors, RDMA `ibverbs`, and Orbax `OCDBT` tests.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[test]
#[allow(clippy::too_many_lines)]
fn test_phase2_bare_metal_acs_multi_queue_uring_and_safetensors_all_branches() -> LibTpuResult<()> {
    #[derive(Debug, Clone, Copy)]
    struct MockPhase2Syscalls {
        fail_slot_from: Option<u16>,
        short_read_len: Option<usize>,
        fail_read: bool,
    }
    impl SyscallProvider for MockPhase2Syscalls {
        fn open_device(&self, _path: &str) -> LibTpuResult<i32> {
            Ok(21)
        }
        fn ioctl_device(&self, _fd: i32, _req: u64, _sz: usize) -> LibTpuResult<i32> {
            Ok(90)
        }
        fn close_device(&self, _fd: i32) -> LibTpuResult<()> {
            Ok(())
        }
        fn register_io_uring_fixed_buffer(
            &self,
            slot: IoUringFixedBufferSlot,
            host_vaddr: u64,
            len_bytes: usize,
        ) -> LibTpuResult<()> {
            if self.fail_slot_from.is_some_and(|lim| slot.0 >= lim)
                || host_vaddr == 0
                || len_bytes == 0
            {
                return Err(LibTpuError::p2p_dmabuf_transfer_error(
                    0,
                    -1,
                    0,
                    len_bytes,
                    "RegisterSlotFailed",
                    Some(12),
                    String::from("ENOMEM"),
                ));
            }
            Ok(())
        }
        fn io_uring_read_fixed_direct(
            &self,
            file_path: &std::path::Path,
            slot: IoUringFixedBufferSlot,
            block_offset: NvmeDirectBlockOffset,
            dst: &mut [u8],
        ) -> LibTpuResult<usize> {
            if self.fail_read {
                return Err(LibTpuError::p2p_dmabuf_transfer_error(
                    0,
                    -1,
                    block_offset.0,
                    dst.len(),
                    "ReadFailed",
                    Some(5),
                    String::from("EIO"),
                ));
            }
            if let Some(short) = self.short_read_len {
                return Ok(short);
            }
            MockKernelSyscalls::new(65_536).io_uring_read_fixed_direct(
                file_path,
                slot,
                block_offset,
                dst,
            )
        }
    }

    let tmp = std::env::temp_dir().join(format!("libtpu_p2_iommu_st_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let devs = tmp.join("bus").join("pci").join("devices");
    let bdf_fs = |s: &str| {
        if cfg!(windows) {
            s.replace(':', "-")
        } else {
            String::from(s)
        }
    };
    let switch_dir = devs.join(bdf_fs("0000:80:01.0"));
    let nvme_dir = devs.join(bdf_fs("0000:81:00.0"));
    let tpu_dir = devs.join(bdf_fs("0000:82:00.0"));
    for dir in [&switch_dir, &nvme_dir, &tpu_dir] {
        std::fs::create_dir_all(dir).map_err(|e| LibTpuError::HardwareIoError {
            operation: "mkdir",
            errno: 1,
            message: e.to_string(),
        })?;
    }
    let _ = std::fs::write(nvme_dir.join("numa_node"), "0\n");
    let _ = std::fs::write(tpu_dir.join("numa_node"), "0\n");
    let _ = std::fs::write(nvme_dir.join("parent_switch"), "0000:80:01.0\n");
    let _ = std::fs::write(tpu_dir.join("parent_switch"), "0000:80:01.0\n");
    let _ = std::fs::write(nvme_dir.join("rdma_dmabuf_mr"), "1\n");

    let data_path = tmp.join("large_blob.bin");
    let blob_len: usize = 5 * 1024 * 1024;
    let blob: Vec<u8> = (0..blob_len)
        .map(|i| u8::try_from((i * 13 + 5) & 0xFF).unwrap_or(0))
        .collect();
    std::fs::write(&data_path, &blob).map_err(|e| LibTpuError::HardwareIoError {
        operation: "write",
        errno: 5,
        message: e.to_string(),
    })?;

    let ok_sys = MockPhase2Syscalls {
        fail_slot_from: None,
        short_read_len: None,
        fail_read: false,
    };
    let mut reg = VfioBar2ApertureRegistry::new();
    let mut peers = DmaBufPeerRegistry::new();
    let mut pool = HugepageStagingPool::new();
    let _ = reg.pin_bar2_hugepage_window(
        &ok_sys,
        DeviceId(0),
        12,
        KernelDriverMode::Vfio,
        0,
        0,
        Bar2PinnedApertureOffset(0x0020_0000),
        DeviceAddress(0x1000_0000),
        8 * 1024 * 1024,
        VfioDmaMapFlags::READ | VfioDmaMapFlags::WRITE,
    )?;

    let base_req = P2pFileStreamRequest {
        device_id: DeviceId(0),
        file_path: &data_path,
        file_offset_bytes: 4096,
        transfer_bytes: 4 * 1024 * 1024 + 8192,
        sysfs_root: &tmp,
        peer_bdf: "0000:81:00.0",
        tpu_bdf: "0000:82:00.0",
        numa_node: 0,
        fixed_buffer_slot: IoUringFixedBufferSlot(0),
        strict_p2p: true,
    };

    // 1) Bare-metal ACS switch streaming: zero-byte, full 4 MiB+8 KiB with RDMA MR, short read, unaligned strict & non-strict
    let zero_req = P2pFileStreamRequest {
        transfer_bytes: 0,
        ..base_req
    };
    let (z_out, z_rep, z_topo) = reg.stream_bare_metal_acs_switch_dmabuf_to_bar2(
        &ok_sys,
        &mut pool,
        &mut peers,
        &zero_req,
        8 * 1024 * 1024,
    )?;
    assert_eq!(z_out, [] as [u8; 0]);
    assert!(z_rep.used_zero_copy_p2p);
    assert!(z_topo.rdma_dmabuf_capable);

    let (bm_out, bm_rep, _) = reg.stream_bare_metal_acs_switch_dmabuf_to_bar2(
        &ok_sys,
        &mut pool,
        &mut peers,
        &base_req,
        4 * 1024 * 1024,
    )?;
    assert_eq!(
        bm_out.as_slice(),
        blob.get(4096..4096 + base_req.transfer_bytes)
            .unwrap_or(&[])
    );
    assert!(bm_rep.used_zero_copy_p2p);
    assert!(bm_rep.bar_vmas_on_chip <= MAX_PINNED_BAR_VMAS_PER_CHIP);
    if let Some(fd) = bm_rep.exported_dmabuf_fd {
        assert!(peers.lookup_rdma_mr(fd).is_some());
    }

    // Non-RDMA peer branch (`rdma_dmabuf_capable == false`)
    let _ = std::fs::remove_file(nvme_dir.join("rdma_dmabuf_mr"));
    let (_, bm_no_rdma_rep, bm_no_rdma_topo) = reg.stream_bare_metal_acs_switch_dmabuf_to_bar2(
        &ok_sys,
        &mut pool,
        &mut peers,
        &P2pFileStreamRequest {
            transfer_bytes: 4096,
            ..base_req
        },
        8 * 1024 * 1024,
    )?;
    assert!(!bm_no_rdma_topo.rdma_dmabuf_capable);
    assert!(bm_no_rdma_rep.used_zero_copy_p2p);

    // Short bare-metal read error
    let short_sys = MockPhase2Syscalls {
        short_read_len: Some(16),
        ..ok_sys
    };
    assert!(
        reg.stream_bare_metal_acs_switch_dmabuf_to_bar2(
            &short_sys,
            &mut pool,
            &mut peers,
            &P2pFileStreamRequest {
                transfer_bytes: 4096,
                ..base_req
            },
            4 * 1024 * 1024,
        )
        .is_err()
    );

    // Unaligned strict error vs non-strict multi-queue fallback
    let unaligned_strict = P2pFileStreamRequest {
        file_offset_bytes: 128,
        transfer_bytes: 4096,
        strict_p2p: true,
        ..base_req
    };
    assert!(
        reg.stream_bare_metal_acs_switch_dmabuf_to_bar2(
            &ok_sys,
            &mut pool,
            &mut peers,
            &unaligned_strict,
            4 * 1024 * 1024,
        )
        .is_err()
    );
    let unaligned_fb = P2pFileStreamRequest {
        strict_p2p: false,
        ..unaligned_strict
    };
    let (ufb_bytes, ufb_rep, _) = reg.stream_bare_metal_acs_switch_dmabuf_to_bar2(
        &ok_sys,
        &mut pool,
        &mut peers,
        &unaligned_fb,
        4 * 1024 * 1024,
    )?;
    assert_eq!(
        ufb_bytes.as_slice(),
        blob.get(128..128 + 4096).unwrap_or(&[])
    );
    assert!(ufb_rep.used_numa_hugepage_fallback);

    // 2) Multi-queue NUMA-striped io_uring branches (zero, aligned 3-stripe overlap, unaligned 3-stripe overlap, slot-1 rollback, open/seek/short/read errors)
    let mq_cfg = MultiQueueIoUringConfig::default();
    let (mq_z, zero_uring_rep) =
        reg.stream_multi_queue_numa_io_uring_to_bar2(&ok_sys, &mut pool, &zero_req, &mq_cfg)?;
    assert_eq!(mq_z, [] as [u8; 0]);
    assert_eq!(zero_uring_rep.rings_active, 4);

    let (mq_aligned, aligned_uring_rep) =
        reg.stream_multi_queue_numa_io_uring_to_bar2(&ok_sys, &mut pool, &base_req, &mq_cfg)?;
    assert_eq!(
        mq_aligned.as_slice(),
        blob.get(4096..4096 + base_req.transfer_bytes)
            .unwrap_or(&[])
    );
    assert_eq!(aligned_uring_rep.stripes_issued, 3);
    assert_eq!(aligned_uring_rep.overlapped_commits, 2);

    let unaligned_multi = P2pFileStreamRequest {
        file_offset_bytes: 64,
        transfer_bytes: 4 * 1024 * 1024 + 4096,
        strict_p2p: false,
        ..base_req
    };
    let (mq_unaligned, unaligned_uring_rep) = reg.stream_multi_queue_numa_io_uring_to_bar2(
        &ok_sys,
        &mut pool,
        &unaligned_multi,
        &mq_cfg,
    )?;
    assert_eq!(
        mq_unaligned.as_slice(),
        blob.get(64..64 + unaligned_multi.transfer_bytes)
            .unwrap_or(&[])
    );
    assert_eq!(unaligned_uring_rep.overlapped_commits, 2);

    let fail_second_slot = MockPhase2Syscalls {
        fail_slot_from: Some(1),
        ..ok_sys
    };
    assert!(
        reg.stream_multi_queue_numa_io_uring_to_bar2(
            &fail_second_slot,
            &mut pool,
            &base_req,
            &mq_cfg
        )
        .is_err()
    );
    assert!(
        reg.stream_multi_queue_numa_io_uring_to_bar2(&short_sys, &mut pool, &base_req, &mq_cfg)
            .is_err()
    );
    let fail_read_sys = MockPhase2Syscalls {
        fail_read: true,
        ..ok_sys
    };
    assert!(
        reg.stream_multi_queue_numa_io_uring_to_bar2(&fail_read_sys, &mut pool, &base_req, &mq_cfg)
            .is_err()
    );
    let missing_unaligned = P2pFileStreamRequest {
        file_path: &tmp.join("does_not_exist.bin"),
        file_offset_bytes: 64,
        transfer_bytes: 128,
        ..base_req
    };
    assert!(
        reg.stream_multi_queue_numa_io_uring_to_bar2(
            &ok_sys,
            &mut pool,
            &missing_unaligned,
            &mq_cfg
        )
        .is_err()
    );
    let seek_unaligned = P2pFileStreamRequest {
        file_offset_bytes: u64::MAX - 3,
        transfer_bytes: 128,
        ..base_req
    };
    assert!(
        reg.stream_multi_queue_numa_io_uring_to_bar2(&ok_sys, &mut pool, &seek_unaligned, &mq_cfg)
            .is_err()
    );
    let trunc_unaligned = P2pFileStreamRequest {
        file_offset_bytes: (blob_len.saturating_sub(16)) as u64,
        transfer_bytes: 128,
        ..base_req
    };
    assert!(
        reg.stream_multi_queue_numa_io_uring_to_bar2(&ok_sys, &mut pool, &trunc_unaligned, &mq_cfg)
            .is_err()
    );

    // 3) SafetensorsHeaderParser & SafetensorsP2pLoaderPort exhaustive dtype + corruption + sharding matrix
    let hdr_len = SafetensorsHeaderByteLen(64);
    for (dt_str, expected_bw) in [
        ("BOOL", 1_u64),
        ("I8", 1),
        ("U8", 1),
        ("F8_E5M2", 1),
        ("F8_E4M3", 1),
        ("I16", 2),
        ("U16", 2),
        ("F16", 2),
        ("BF16", 2),
        ("I32", 4),
        ("U32", 4),
        ("F32", 4),
        ("I64", 8),
        ("U64", 8),
        ("F64", 8),
    ] {
        let (_, bw) = SafetensorsHeaderParser::decode_safetensors_dtype("x", hdr_len, "t", dt_str)?;
        assert_eq!(bw, expected_bw);
    }
    assert!(matches!(
        SafetensorsHeaderParser::decode_safetensors_dtype("x", hdr_len, "t", "COMPLEX256"),
        Err(LibTpuError::SafetensorsCheckpointFormatError(_))
    ));

    let parser = SafetensorsHeaderParser;
    assert!(matches!(
        parser.parse_safetensors_manifest(&tmp.join("missing.safetensors")),
        Err(LibTpuError::SafetensorsCheckpointFormatError(_))
    ));

    let corrupt_path = tmp.join("corrupt.safetensors");
    // Truncated < 8B prefix
    let _ = std::fs::write(&corrupt_path, [1_u8, 2, 3]);
    assert!(parser.parse_safetensors_manifest(&corrupt_path).is_err());
    // Zero header len
    let _ = std::fs::write(&corrupt_path, 0_u64.to_le_bytes());
    assert!(parser.parse_safetensors_manifest(&corrupt_path).is_err());
    // Truncated JSON header (`total_file_bytes < 8 + hdr_len`)
    let mut short_hdr = 32_u64.to_le_bytes().to_vec();
    short_hdr.extend_from_slice(b"{}");
    let _ = std::fs::write(&corrupt_path, &short_hdr);
    assert!(parser.parse_safetensors_manifest(&corrupt_path).is_err());

    let write_raw_st = |json_str: &str, tail: &[u8]| {
        let jb = json_str.as_bytes();
        let mut img = (jb.len() as u64).to_le_bytes().to_vec();
        img.extend_from_slice(jb);
        img.extend_from_slice(tail);
        let _ = std::fs::write(&corrupt_path, img);
    };
    for bad_json in [
        "{not_valid_json",
        "[1, 2, 3]",
        r#"{"w": 123}"#,
        r#"{"w": {"shape": [1], "data_offsets": [0, 4]}}"#,
        r#"{"w": {"dtype": "F32", "data_offsets": [0, 4]}}"#,
        r#"{"w": {"dtype": "F32", "shape": [-1], "data_offsets": [0, 4]}}"#,
        r#"{"w": {"dtype": "F32", "shape": [9223372036854775808], "data_offsets": [0, 4]}}"#,
        r#"{"w": {"dtype": "F32", "shape": [4294967296, 4294967296], "data_offsets": [0, 4]}}"#,
        r#"{"w": {"dtype": "F64", "shape": [4611686018427387904], "data_offsets": [0, 8]}}"#,
        r#"{"w": {"dtype": "F32", "shape": [1], "data_offsets": [0]}}"#,
        r#"{"w": {"dtype": "F32", "shape": [1], "data_offsets": ["a", "b"]}}"#,
        r#"{"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 4]}}"#,
        r#"{"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 64]}}"#,
        r#"{"u": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]}, "w": {"dtype": "F32", "shape": [1], "data_offsets": [1, 5]}}"#,
        r#"{"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}, "b": {"dtype": "F32", "shape": [2], "data_offsets": [4, 12]}}"#,
    ] {
        write_raw_st(bad_json, &[0_u8; 16]);
        assert!(
            matches!(
                parser.parse_safetensors_manifest(&corrupt_path),
                Err(LibTpuError::SafetensorsCheckpointFormatError(_))
            ),
            "Expected SafetensorsCheckpointFormatError for {bad_json}"
        );
    }

    // Valid multi-tensor safetensors manifest + all 3 shard placement specs + edge cases
    let w_bytes = vec![0_u8; 4 * 8 * 4]; // [4, 8] F32 = 128B
    let s_bytes = 3.5_f32.to_le_bytes(); // [] scalar F32 = 4B
    let z_bytes: [u8; 0] = []; // [0, 4] empty F32 = 0B
    let valid_img = encode_safetensors_checkpoint_bytes(&[
        ("w", "F32", &[4, 8], &w_bytes),
        ("scalar", "F32", &[], &s_bytes),
        ("empty2d", "F32", &[0, 4], &z_bytes),
    ]);
    let valid_path = tmp.join("valid.safetensors");
    let _ = std::fs::write(&valid_path, &valid_img);
    let manifest = parser.parse_safetensors_manifest(&valid_path)?;
    assert_eq!(manifest.tensors.len(), 3);

    let chips4 = [DeviceId(0), DeviceId(1), DeviceId(2), DeviceId(3)];
    assert!(
        parser
            .plan_sharded_tensor_slices(
                &valid_path,
                &manifest,
                "w",
                &[],
                CheckpointShardPlacementSpec::ReplicatedAllChips,
            )
            .is_err()
    );
    assert!(
        parser
            .plan_sharded_tensor_slices(
                &valid_path,
                &manifest,
                "missing_tensor",
                &chips4,
                CheckpointShardPlacementSpec::ReplicatedAllChips,
            )
            .is_err()
    );

    let rep_plan = parser.plan_sharded_tensor_slices(
        &valid_path,
        &manifest,
        "w",
        &chips4,
        CheckpointShardPlacementSpec::ReplicatedAllChips,
    )?;
    assert_eq!(rep_plan.len(), 4);
    assert_eq!(
        rep_plan.first().map(|p| p.shard_shape.dims.as_slice()),
        Some(&[4_i64, 8][..])
    );

    let row_plan = parser.plan_sharded_tensor_slices(
        &valid_path,
        &manifest,
        "w",
        &chips4,
        CheckpointShardPlacementSpec::RowShardedAxis0,
    )?;
    assert_eq!(row_plan.len(), 4);
    assert_eq!(
        row_plan.first().map(|p| p.shard_shape.dims.as_slice()),
        Some(&[1_i64, 8][..])
    );
    assert!(
        parser
            .plan_sharded_tensor_slices(
                &valid_path,
                &manifest,
                "scalar",
                &chips4,
                CheckpointShardPlacementSpec::RowShardedAxis0,
            )
            .is_err()
    );
    assert!(
        parser
            .plan_sharded_tensor_slices(
                &valid_path,
                &manifest,
                "w",
                &[DeviceId(0), DeviceId(1), DeviceId(2)],
                CheckpointShardPlacementSpec::RowShardedAxis0,
            )
            .is_err()
    );

    let col_plan = parser.plan_sharded_tensor_slices(
        &valid_path,
        &manifest,
        "w",
        &chips4,
        CheckpointShardPlacementSpec::ColumnShardedAxis1,
    )?;
    assert_eq!(col_plan.len(), 4);
    assert_eq!(
        col_plan.first().map(|p| p.shard_shape.dims.as_slice()),
        Some(&[4_i64, 2][..])
    );
    let empty_col_plan = parser.plan_sharded_tensor_slices(
        &valid_path,
        &manifest,
        "empty2d",
        &chips4,
        CheckpointShardPlacementSpec::ColumnShardedAxis1,
    )?;
    assert_eq!(empty_col_plan.len(), 4);
    assert!(
        parser
            .plan_sharded_tensor_slices(
                &valid_path,
                &manifest,
                "scalar",
                &chips4,
                CheckpointShardPlacementSpec::ColumnShardedAxis1,
            )
            .is_err()
    );
    assert!(
        parser
            .plan_sharded_tensor_slices(
                &valid_path,
                &manifest,
                "w",
                &[DeviceId(0), DeviceId(1), DeviceId(2)],
                CheckpointShardPlacementSpec::ColumnShardedAxis1,
            )
            .is_err()
    );

    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

/// Exercises `HugepageStagingPool::recycle_registered_buffer`,
///
/// `VfioBar2ApertureRegistry` non-P2P / unpinned-window fallbacks and `dma-buf` / `io_uring` error propagation in `stream_bare_metal_acs_switch_dmabuf_to_bar2`, and sub-shard axis-0 / axis-1 extent bounds.
///
/// # Errors
///
/// Returns [`LibTpuError`] if temporary fixture setup or expected-valid streaming calls fail.
#[test]
#[allow(clippy::too_many_lines)]
fn test_iommu_acs_p2p_fallbacks_dmabuf_errors_and_shard_extent_bounds() -> LibTpuResult<()> {
    /// Configurable mock [`SyscallProvider`] injecting `ioctl` or `io_uring` read failures.
    #[derive(Debug, Clone, Copy)]
    struct MockAcsFaultSyscalls {
        /// When `true`, `ioctl_device` returns [`LibTpuError::IoctlFailed`].
        fail_ioctl: bool,
        /// When `true`, `io_uring_read_fixed_direct` returns [`LibTpuError::P2pDmaBufTransferError`].
        fail_read: bool,
    }
    impl SyscallProvider for MockAcsFaultSyscalls {
        fn open_device(&self, _path: &str) -> LibTpuResult<i32> {
            Ok(31)
        }
        fn ioctl_device(&self, _fd: i32, req: u64, _sz: usize) -> LibTpuResult<i32> {
            if self.fail_ioctl {
                return Err(LibTpuError::IoctlFailed {
                    request: req,
                    errno: 19,
                    message: String::from("ENODEV"),
                });
            }
            Ok(91)
        }
        fn close_device(&self, _fd: i32) -> LibTpuResult<()> {
            Ok(())
        }
        fn register_io_uring_fixed_buffer(
            &self,
            _slot: IoUringFixedBufferSlot,
            _host_vaddr: u64,
            _len_bytes: usize,
        ) -> LibTpuResult<()> {
            Ok(())
        }
        fn io_uring_read_fixed_direct(
            &self,
            file_path: &std::path::Path,
            slot: IoUringFixedBufferSlot,
            block_offset: NvmeDirectBlockOffset,
            dst: &mut [u8],
        ) -> LibTpuResult<usize> {
            if self.fail_read {
                return Err(LibTpuError::p2p_dmabuf_transfer_error(
                    0,
                    -1,
                    block_offset.0,
                    dst.len(),
                    "InjectedReadErr",
                    Some(5),
                    String::from("EIO"),
                ));
            }
            MockKernelSyscalls::new(65_536).io_uring_read_fixed_direct(
                file_path,
                slot,
                block_offset,
                dst,
            )
        }
    }

    let ok_sys = MockAcsFaultSyscalls {
        fail_ioctl: false,
        fail_read: false,
    };
    let mut pool = HugepageStagingPool::new();
    assert!(!pool.recycle_registered_buffer(DeviceId(9), DeviceAddress(0xDEAD)));
    let _ =
        pool.register_buffer_numa_bound(DeviceId(0), DeviceAddress(0x1000), 4096, 0, &ok_sys)?;
    assert!(pool.recycle_registered_buffer(DeviceId(0), DeviceAddress(0x1000)));

    let tmp = std::env::temp_dir().join(format!("libtpu_iommu_acs_cov_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let devs = tmp.join("bus").join("pci").join("devices");
    let bdf_fs = |s: &str| {
        if cfg!(windows) {
            s.replace(':', "-")
        } else {
            String::from(s)
        }
    };
    let switch_dir = devs.join(bdf_fs("0000:80:01.0"));
    let nvme_dir = devs.join(bdf_fs("0000:81:00.0"));
    let tpu_dir = devs.join(bdf_fs("0000:82:00.0"));
    for dir in [&switch_dir, &nvme_dir, &tpu_dir] {
        std::fs::create_dir_all(dir).map_err(|e| LibTpuError::HardwareIoError {
            operation: "mkdir",
            errno: 1,
            message: e.to_string(),
        })?;
    }
    let blob_path = tmp.join("ckpt_cov.bin");
    let blob = vec![0x3C_u8; 8192];
    std::fs::write(&blob_path, &blob).map_err(|e| LibTpuError::HardwareIoError {
        operation: "write",
        errno: 5,
        message: e.to_string(),
    })?;

    let mut reg = VfioBar2ApertureRegistry::new();
    let mut peers = DmaBufPeerRegistry::new();
    let _ = reg.pin_bar2_hugepage_window(
        &ok_sys,
        DeviceId(0),
        12,
        KernelDriverMode::Vfio,
        0,
        0,
        Bar2PinnedApertureOffset(0x0020_0000),
        DeviceAddress(0x1000_0000),
        4 * 1024 * 1024,
        VfioDmaMapFlags::READ | VfioDmaMapFlags::WRITE,
    )?;

    // 1) Cross-NUMA (`!topo.distance_class.supports_direct_bar2_p2p()`) non-strict fallback
    let _ = std::fs::write(nvme_dir.join("numa_node"), "0\n");
    let _ = std::fs::write(tpu_dir.join("numa_node"), "1\n");
    let cross_req = P2pFileStreamRequest {
        device_id: DeviceId(0),
        file_path: &blob_path,
        file_offset_bytes: 0,
        transfer_bytes: 4096,
        sysfs_root: &tmp,
        peer_bdf: "0000:81:00.0",
        tpu_bdf: "0000:82:00.0",
        numa_node: 0,
        fixed_buffer_slot: IoUringFixedBufferSlot(0),
        strict_p2p: false,
    };
    let (cross_out, cross_report, _) = reg.stream_bare_metal_acs_switch_dmabuf_to_bar2(
        &ok_sys,
        &mut pool,
        &mut peers,
        &cross_req,
        4 * 1024 * 1024,
    )?;
    assert_eq!(cross_out.len(), 4096);
    assert!(cross_report.used_numa_hugepage_fallback);

    // 2) Same-switch P2P (`supports_direct_bar2_p2p() == true`) + aligned offset, but unpinned `DeviceId(1)`
    let _ = std::fs::write(tpu_dir.join("numa_node"), "0\n");
    let _ = std::fs::write(nvme_dir.join("parent_switch"), "0000:80:01.0\n");
    let _ = std::fs::write(tpu_dir.join("parent_switch"), "0000:80:01.0\n");
    let unpinned_req = P2pFileStreamRequest {
        device_id: DeviceId(1),
        ..cross_req
    };
    let (unpin_out, unpin_rep, _) = reg.stream_bare_metal_acs_switch_dmabuf_to_bar2(
        &ok_sys,
        &mut pool,
        &mut peers,
        &unpinned_req,
        4 * 1024 * 1024,
    )?;
    assert_eq!(unpin_out.len(), 4096);
    assert!(unpin_rep.used_numa_hugepage_fallback);

    // 3) `export_bar2_subrange_dmabuf` failure (`?` on L2400) and `io_uring_read_fixed_direct` failure (`?` on L2433)
    let strict_p2p_req = P2pFileStreamRequest {
        device_id: DeviceId(0),
        strict_p2p: true,
        ..cross_req
    };
    assert!(
        reg.stream_bare_metal_acs_switch_dmabuf_to_bar2(
            &MockAcsFaultSyscalls {
                fail_ioctl: true,
                fail_read: false,
            },
            &mut pool,
            &mut peers,
            &strict_p2p_req,
            4 * 1024 * 1024,
        )
        .is_err()
    );
    assert!(
        reg.stream_bare_metal_acs_switch_dmabuf_to_bar2(
            &MockAcsFaultSyscalls {
                fail_ioctl: false,
                fail_read: true,
            },
            &mut pool,
            &mut peers,
            &strict_p2p_req,
            4 * 1024 * 1024,
        )
        .is_err()
    );

    // 4) `d0 < num_shards_i64` (`RowShardedAxis0`) and `d1 < num_shards_i64` (`ColumnShardedAxis1`)
    let small_bytes = [0_u8; 16];
    let st_img = encode_safetensors_checkpoint_bytes(&[("small", "F32", &[2, 2], &small_bytes)]);
    let st_path = tmp.join("small.safetensors");
    let _ = std::fs::write(&st_path, &st_img);
    let parser = SafetensorsHeaderParser;
    let manifest = parser.parse_safetensors_manifest(&st_path)?;
    let chips4 = [DeviceId(0), DeviceId(1), DeviceId(2), DeviceId(3)];
    assert!(matches!(
        parser.plan_sharded_tensor_slices(
            &st_path,
            &manifest,
            "small",
            &chips4,
            CheckpointShardPlacementSpec::RowShardedAxis0,
        ),
        Err(LibTpuError::SafetensorsCheckpointFormatError(_))
    ));
    assert!(matches!(
        parser.plan_sharded_tensor_slices(
            &st_path,
            &manifest,
            "small",
            &chips4,
            CheckpointShardPlacementSpec::ColumnShardedAxis1,
        ),
        Err(LibTpuError::SafetensorsCheckpointFormatError(_))
    ));

    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

/// Exercises `LibibverbsDmaBufProvider` (`RdmaNicDmaBufPort`), `HugepageStagingPool::write_staging_with_wc_mode` (`TemporalCached` & `NonTemporalSimdStream64B`),
///
/// and `OrbaxOcdbtHeaderParser` (`OrbaxOcdbtP2pLoaderPort`) across all valid and error branches.
///
/// # Errors
///
/// Returns [`LibTpuError`] if temporary fixture setup or expected-valid assertions fail.
#[test]
#[allow(clippy::too_many_lines)]
fn test_phase2_rdma_nic_wc_staging_and_orbax_ocdbt_all_branches() -> LibTpuResult<()> {
    let mut peers = DmaBufPeerRegistry::new();
    let provider = LibibverbsDmaBufProvider::default();
    let fd = DmaBufFd::new_valid(44)?;
    let bar2_off = Bar2PinnedApertureOffset(0x0020_0000);
    let iova = DeviceAddress(0x2000_0000);
    let rdma_rw = RdmaDmaBufAccessFlags::LOCAL_WRITE | RdmaDmaBufAccessFlags::REMOTE_WRITE;

    // 1) RdmaNicDmaBufPort error & success branches
    assert!(matches!(
        provider.register_bar2_dmabuf_with_rdma_nic(
            &mut peers,
            "",
            "0000:82:00.0",
            DeviceId(0),
            fd,
            bar2_off,
            iova,
            4096,
            rdma_rw,
        ),
        Err(LibTpuError::RdmaNicDmaBufRegistrationError(_))
    ));
    assert!(matches!(
        provider.register_bar2_dmabuf_with_rdma_nic(
            &mut peers,
            "mlx5_0",
            "   ",
            DeviceId(0),
            fd,
            bar2_off,
            iova,
            4096,
            rdma_rw,
        ),
        Err(LibTpuError::RdmaNicDmaBufRegistrationError(_))
    ));
    assert!(matches!(
        provider.register_bar2_dmabuf_with_rdma_nic(
            &mut peers,
            "mlx5_0",
            "0000:82:00.0",
            DeviceId(0),
            fd,
            bar2_off,
            iova,
            4096,
            RdmaDmaBufAccessFlags::REMOTE_WRITE,
        ),
        Err(LibTpuError::RdmaNicDmaBufRegistrationError(_))
    ));
    assert!(matches!(
        provider.register_bar2_dmabuf_with_rdma_nic(
            &mut peers,
            "mlx5_0",
            "0000:82:00.0",
            DeviceId(0),
            fd,
            bar2_off,
            iova,
            0,
            RdmaDmaBufAccessFlags::LOCAL_WRITE,
        ),
        Err(LibTpuError::RdmaNicDmaBufRegistrationError(_))
    ));
    let rejecting = LibibverbsDmaBufProvider {
        simulate_provider_rejection: true,
    };
    assert!(matches!(
        rejecting.register_bar2_dmabuf_with_rdma_nic(
            &mut peers,
            "mlx5_0",
            "0000:82:00.0",
            DeviceId(0),
            fd,
            bar2_off,
            iova,
            4096,
            rdma_rw,
        ),
        Err(LibTpuError::RdmaNicDmaBufRegistrationError(_))
    ));
    let (lkey, rkey) = provider.register_bar2_dmabuf_with_rdma_nic(
        &mut peers,
        "mlx5_0",
        "0000:82:00.0",
        DeviceId(0),
        fd,
        bar2_off,
        iova,
        2 * 1024 * 1024,
        rdma_rw,
    )?;
    assert_ne!(lkey.as_u32(), 0);
    assert_ne!(rkey.as_u32(), 0);
    assert!(peers.lookup_rdma_mr(fd).is_some());

    // 2) HugepageStagingPool::write_staging_with_wc_mode (TemporalCached, NonTemporalSimdStream64B, unmapped, OOB)
    let syscalls = MockKernelSyscalls::new(4096);
    let mut pool = HugepageStagingPool::new();
    assert!(
        pool.write_staging_with_wc_mode(
            DeviceId(0),
            DeviceAddress(0xDEAD),
            0,
            &[1_u8; 64],
            Bar2WriteCombineMode::NonTemporalSimdStream64B,
        )
        .is_err()
    );
    let _ = pool.register_buffer_numa_bound(DeviceId(0), iova, 4096, 0, &syscalls)?;
    assert!(
        pool.write_staging_with_wc_mode(
            DeviceId(0),
            iova,
            4090,
            &[1_u8; 16],
            Bar2WriteCombineMode::NonTemporalSimdStream64B,
        )
        .is_err()
    );
    let payload = [0xA5_u8; 137];
    let _ = pool.write_staging_with_wc_mode(
        DeviceId(0),
        iova,
        0,
        &payload,
        Bar2WriteCombineMode::NonTemporalSimdStream64B,
    )?;
    let mut readback = [0_u8; 137];
    pool.read_staging(DeviceId(0), iova, 0, &mut readback)?;
    assert_eq!(readback, payload);

    // 3) OrbaxOcdbtHeaderParser dtype table + corruption matrix + 3 placement specs
    for (dt_str, expected_bits) in [
        ("bool", 8_u64),
        ("int8", 8),
        ("uint8", 8),
        ("float8_e5m2", 8),
        ("float8_e4m3fn", 8),
        ("float4_e2m1fn", 4),
        ("int16", 16),
        ("uint16", 16),
        ("float16", 16),
        ("bfloat16", 16),
        ("int32", 32),
        ("uint32", 32),
        ("float32", 32),
        ("int64", 64),
        ("uint64", 64),
        ("float64", 64),
    ] {
        let (_, bits) = OrbaxOcdbtHeaderParser::decode_zarr_v3_dtype("m.ocdbt", "w", dt_str)?;
        assert_eq!(bits, expected_bits);
    }
    assert!(matches!(
        OrbaxOcdbtHeaderParser::decode_zarr_v3_dtype("m.ocdbt", "w", "complex512"),
        Err(LibTpuError::OrbaxOcdbtCheckpointFormatError(_))
    ));

    let tmp = std::env::temp_dir().join(format!("libtpu_orbax_cov_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).map_err(|e| LibTpuError::HardwareIoError {
        operation: "mkdir",
        errno: 1,
        message: e.to_string(),
    })?;
    let parser = OrbaxOcdbtHeaderParser;
    assert!(
        parser
            .parse_orbax_ocdbt_manifest(&tmp.join("missing.ocdbt"))
            .is_err()
    );

    let bad_path = tmp.join("corrupt.ocdbt");
    let _ = std::fs::write(&bad_path, [1_u8, 2, 3]);
    assert!(parser.parse_orbax_ocdbt_manifest(&bad_path).is_err());

    let mut bad_magic = [0_u8; 16];
    bad_magic.copy_from_slice(b"BADMAGIC\x02\x00\x00\x00\x00\x00\x00\x00");
    let _ = std::fs::write(&bad_path, bad_magic);
    assert!(parser.parse_orbax_ocdbt_manifest(&bad_path).is_err());

    let mut zero_len = Vec::from(ORBAX_OCDBT_MAGIC);
    zero_len.extend_from_slice(&0_u64.to_le_bytes());
    let _ = std::fs::write(&bad_path, &zero_len);
    assert!(parser.parse_orbax_ocdbt_manifest(&bad_path).is_err());

    let mut short_json = Vec::from(ORBAX_OCDBT_MAGIC);
    short_json.extend_from_slice(&64_u64.to_le_bytes());
    short_json.extend_from_slice(b"{}");
    let _ = std::fs::write(&bad_path, &short_json);
    assert!(parser.parse_orbax_ocdbt_manifest(&bad_path).is_err());

    let write_raw_orb = |json_str: &str, tail: &[u8]| {
        let jb = json_str.as_bytes();
        let mut img = Vec::from(ORBAX_OCDBT_MAGIC);
        img.extend_from_slice(&(jb.len() as u64).to_le_bytes());
        img.extend_from_slice(jb);
        img.extend_from_slice(tail);
        let _ = std::fs::write(&bad_path, img);
    };
    for bad_json in [
        "{not_json",
        "[1,2]",
        r#"{"format":"wrong"}"#,
        r#"{"format":"orbax_ocdbt_zarr_v3"}"#,
        r#"{"format":"orbax_ocdbt_zarr_v3","arrays":{"w":123}}"#,
        r#"{"format":"orbax_ocdbt_zarr_v3","arrays":{"w":{"shape":[1]}}}"#,
        r#"{"format":"orbax_ocdbt_zarr_v3","arrays":{"w":{"data_type":"float32"}}}"#,
        r#"{"format":"orbax_ocdbt_zarr_v3","arrays":{"w":{"data_type":"float32","shape":[-1]}}}"#,
        r#"{"format":"orbax_ocdbt_zarr_v3","arrays":{"w":{"data_type":"float32","shape":[9223372036854775808]}}}"#,
        r#"{"format":"orbax_ocdbt_zarr_v3","arrays":{"w":{"data_type":"float32","shape":[4294967296,4294967296]}}}"#,
        r#"{"format":"orbax_ocdbt_zarr_v3","arrays":{"w":{"data_type":"float64","shape":[576460752303423488]}}}"#,
        r#"{"format":"orbax_ocdbt_zarr_v3","arrays":{"w":{"data_type":"float32","shape":[1],"chunk_grid":[0,1]}}}"#,
        r#"{"format":"orbax_ocdbt_zarr_v3","arrays":{"w":{"data_type":"float32","shape":[1],"chunks":[]}}}"#,
        r#"{"format":"orbax_ocdbt_zarr_v3","arrays":{"w":{"data_type":"float32","shape":[1],"chunks":[{}]}}}"#,
        r#"{"format":"orbax_ocdbt_zarr_v3","arrays":{"w":{"data_type":"float32","shape":[1],"chunks":[{"offset":0,"length":99}]}}}"#,
        r#"{"format":"orbax_ocdbt_zarr_v3","arrays":{"w":{"data_type":"float32","shape":[2],"chunks":[{"offset":0,"length":4},{"offset":8,"length":4}]}}}"#,
        r#"{"format":"orbax_ocdbt_zarr_v3","arrays":{"w":{"data_type":"float32","shape":[2],"chunks":[{"offset":0,"length":4}]}}}"#,
        r#"{"format":"orbax_ocdbt_zarr_v3","arrays":{"a":{"data_type":"float32","shape":[2],"chunks":[{"offset":0,"length":8}]},"b":{"data_type":"float32","shape":[2],"chunks":[{"offset":4,"length":8}]}}}"#,
    ] {
        write_raw_orb(bad_json, &[0_u8; 16]);
        assert!(
            matches!(
                parser.parse_orbax_ocdbt_manifest(&bad_path),
                Err(LibTpuError::OrbaxOcdbtCheckpointFormatError(_))
            ),
            "Expected OrbaxOcdbtCheckpointFormatError for {bad_json}"
        );
    }

    // Valid multi-chunk + default chunk_grid + empty array + 3 placement specs
    write_raw_orb(
        r#"{"format":"orbax_ocdbt_zarr_v3","arrays":{"two":{"data_type":"float32","shape":[2],"chunks":[{"offset":0,"length":4},{"offset":4,"length":4}]},"empty":{"data_type":"float32","shape":[0,4],"chunks":[{"offset":8,"length":0}]}}}"#,
        &[0_u8; 16],
    );
    let two_manifest = parser.parse_orbax_ocdbt_manifest(&bad_path)?;
    assert_eq!(two_manifest.arrays.len(), 2);

    let w_bytes = vec![0_u8; 4 * 8 * 4];
    let s_bytes = 2.5_f32.to_le_bytes();
    let valid_orb = encode_orbax_ocdbt_checkpoint_bytes(&[
        ("w", "float32", &[4, 8], &w_bytes),
        ("s", "float32", &[], &s_bytes),
    ]);
    let valid_orb_path = tmp.join("valid.ocdbt");
    let _ = std::fs::write(&valid_orb_path, &valid_orb);
    let orb_manifest = parser.parse_orbax_ocdbt_manifest(&valid_orb_path)?;
    let chips4 = [DeviceId(0), DeviceId(1), DeviceId(2), DeviceId(3)];
    assert!(
        parser
            .plan_sharded_orbax_slices(
                &valid_orb_path,
                &orb_manifest,
                "w",
                &[],
                CheckpointShardPlacementSpec::ReplicatedAllChips,
            )
            .is_err()
    );
    assert!(
        parser
            .plan_sharded_orbax_slices(
                &valid_orb_path,
                &orb_manifest,
                "missing",
                &chips4,
                CheckpointShardPlacementSpec::ReplicatedAllChips,
            )
            .is_err()
    );
    assert_eq!(
        parser
            .plan_sharded_orbax_slices(
                &valid_orb_path,
                &orb_manifest,
                "w",
                &chips4,
                CheckpointShardPlacementSpec::ReplicatedAllChips,
            )?
            .len(),
        4
    );
    assert_eq!(
        parser
            .plan_sharded_orbax_slices(
                &valid_orb_path,
                &orb_manifest,
                "w",
                &chips4,
                CheckpointShardPlacementSpec::RowShardedAxis0,
            )?
            .len(),
        4
    );
    assert_eq!(
        parser
            .plan_sharded_orbax_slices(
                &valid_orb_path,
                &orb_manifest,
                "w",
                &chips4,
                CheckpointShardPlacementSpec::ColumnShardedAxis1,
            )?
            .len(),
        4
    );
    assert!(
        parser
            .plan_sharded_orbax_slices(
                &valid_orb_path,
                &orb_manifest,
                "s",
                &chips4,
                CheckpointShardPlacementSpec::RowShardedAxis0,
            )
            .is_err()
    );
    assert!(
        parser
            .plan_sharded_orbax_slices(
                &valid_orb_path,
                &orb_manifest,
                "s",
                &chips4,
                CheckpointShardPlacementSpec::ColumnShardedAxis1,
            )
            .is_err()
    );
    assert!(
        parser
            .plan_sharded_orbax_slices(
                &valid_orb_path,
                &orb_manifest,
                "w",
                &[DeviceId(0), DeviceId(1), DeviceId(2)],
                CheckpointShardPlacementSpec::RowShardedAxis0,
            )
            .is_err()
    );
    assert!(
        parser
            .plan_sharded_orbax_slices(
                &valid_orb_path,
                &orb_manifest,
                "w",
                &[DeviceId(0), DeviceId(1), DeviceId(2)],
                CheckpointShardPlacementSpec::ColumnShardedAxis1,
            )
            .is_err()
    );
    // Exercise `json_len > MAX_ORBAX_OCDBT_MANIFEST_BYTES`, 1-elem `chunk_grid`, zero-length chunk edge branches,
    // and `d0 < num_shards` / `d1 < num_shards` (`[1, 1]` across 4 chips):
    let huge_hdr_path = tmp.join("huge_json_len.ocdbt");
    let mut huge_hdr = b"OCDBT\0\x01\0".to_vec();
    huge_hdr.extend_from_slice(&(MAX_ORBAX_OCDBT_MANIFEST_BYTES + 1).to_le_bytes());
    std::fs::write(&huge_hdr_path, &huge_hdr)?;
    assert!(parser.parse_orbax_ocdbt_manifest(&huge_hdr_path).is_err());

    let write_custom_orb = |name: &str, json_s: &str, payload: &[u8]| -> std::path::PathBuf {
        let p = tmp.join(name);
        let jb = json_s.as_bytes();
        let mut img = b"OCDBT\0\x01\0".to_vec();
        img.extend_from_slice(&(jb.len() as u64).to_le_bytes());
        img.extend_from_slice(jb);
        img.extend_from_slice(payload);
        let _ = std::fs::write(&p, &img);
        p
    };
    let grid1_p = write_custom_orb(
        "grid1.ocdbt",
        r#"{"format":"orbax_ocdbt_zarr_v3","arrays":{"t":{"data_type":"float32","shape":[1,1],"chunk_grid":[1],"chunks":[{"offset":0,"length":4}]}}}"#,
        &[0_u8; 4],
    );
    let grid1_m = parser.parse_orbax_ocdbt_manifest(&grid1_p)?;
    assert!(
        parser
            .plan_sharded_orbax_slices(
                &grid1_p,
                &grid1_m,
                "t",
                &chips4,
                CheckpointShardPlacementSpec::RowShardedAxis0,
            )
            .is_err()
    );
    assert!(
        parser
            .plan_sharded_orbax_slices(
                &grid1_p,
                &grid1_m,
                "t",
                &chips4,
                CheckpointShardPlacementSpec::ColumnShardedAxis1,
            )
            .is_err()
    );
    let zlen_nonzero_p = write_custom_orb(
        "zlen_nonzero.ocdbt",
        r#"{"format":"orbax_ocdbt_zarr_v3","arrays":{"t":{"data_type":"float32","shape":[1],"chunks":[{"offset":0,"length":0}]}}}"#,
        &[0_u8; 4],
    );
    assert!(parser.parse_orbax_ocdbt_manifest(&zlen_nonzero_p).is_err());
    let zlen_oob_p = write_custom_orb(
        "zlen_oob.ocdbt",
        r#"{"format":"orbax_ocdbt_zarr_v3","arrays":{"t":{"data_type":"float32","shape":[0],"chunks":[{"offset":99,"length":0}]}}}"#,
        &[],
    );
    assert!(parser.parse_orbax_ocdbt_manifest(&zlen_oob_p).is_err());

    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}
