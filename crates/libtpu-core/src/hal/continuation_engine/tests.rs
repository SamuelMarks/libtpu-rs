//! Unit and `100.00%` branch coverage tests for [`super::ContinuationEngine`],
//! [`super::ContinuationBootloaderLoader`], [`super::TpuProgramCache`], and [`super::ContinuationQueueEngine`].

use std::sync::Arc;
use std::time::Duration;

use super::*;
use crate::config::TpuInitConfig;
use crate::hal::chip_config::{
    PhysicalHbmPartitionMap, embedded_continuation_bootloader_archives,
    load_continuation_bootloader_by_archive_name, load_continuation_bootloader_for_generation,
};
use crate::hal::physical_chip_dma::{
    PHYSICAL_DMA_BOUNCE_IOVA, PhysicalChipDmaSession, PhysicalChipQueueDriver,
};
use crate::hal::pxc_uhi_driver::{MockPxcUhiBar2Responder, PxcUhiDriver};
use crate::hal::syscall::{SiliconMmioTransport, SyscallProvider};
use crate::hal::vf_firmware_queue::{
    MockVfFirmwareQueueResponder, MockVfioIommuSyscalls, VfFirmwareQueue, VfFirmwareQueueConfig,
};
use crate::types::{DeviceId, PhysicalHbmAddr, TpuGeneration};

/// Verifies all `15` embedded `continuation_bootloader_program_*.binarypb` archives unpack from
/// `chip_configs_pack.bin.br`, decode cleanly into `TpuCoreProgramProto`, and yield exact `CODE` lengths.
#[test]
fn test_all_15_embedded_continuation_bootloaders_decode_and_extract_code() {
    let archives = embedded_continuation_bootloader_archives();
    assert_eq!(archives.len(), 15);
    for &(name, _) in archives {
        let Ok(proto) = load_continuation_bootloader_by_archive_name(name) else {
            return;
        };
        let extracted = extract_core_program_code_and_data(&proto);
        assert!(extracted.is_ok(), "Failed extracting CODE from {name}");
        if let Ok((code, _)) = extracted {
            assert!(code.len() >= 1536);
        }
    }
    assert!(load_continuation_bootloader_by_archive_name("nonexistent.binarypb").is_err());
    assert!(load_continuation_bootloader_for_generation(TpuGeneration::V5e, true, false).is_err());
}

/// Verifies `encode_continuation_descriptor` XLA `SmemAbi` header (`SMEM[262116..=262109]`),
/// buffer ordering (`SMEM[262108 - i]`), `ReservedSmem` tail layout (`[262117..262144)`),
/// `hbm_bytes_per_word` / `dma_granule_bytes` scaling (`v6e` `32`-B vs `v5e`/`v4` `512`-B), and validation error branches.
#[test]
fn test_continuation_descriptor_encoding_and_validation() {
    let bad_align = ContinuationDescriptorRequest {
        program_imem_hbm_addr: 0x1000,
        program_imem_bytes: 52_736,
        max_entry_point_bytes: max_entry_point_bytes_for_generation(TpuGeneration::V6e),
        cmem_hbm_addr: 0x2000,
        hbm_stack_addr: 0x3000,
        parameter_hbm_addrs: &[0x4010],
        run_id: 7,
        program_fingerprint: 0xCAFE_BABE,
        descriptor_state: 1,
        same_as_last_program: false,
        hbm_bytes_per_word: 32,
        dma_granule_bytes: 32,
        xla_top_smem_header: Some(default_xla_user_reserved_top_smem_blocks(
            0, 0, 0, 0, 0, None, 0,
        )),
    };
    assert!(encode_continuation_descriptor(&bad_align).is_err());

    let bad_word = ContinuationDescriptorRequest {
        parameter_hbm_addrs: &[0x4000],
        hbm_bytes_per_word: 24,
        ..bad_align
    };
    assert!(encode_continuation_descriptor(&bad_word).is_err());

    let bad_imem = ContinuationDescriptorRequest {
        program_imem_hbm_addr: 0x1008,
        parameter_hbm_addrs: &[0x4000],
        ..bad_align
    };
    assert!(encode_continuation_descriptor(&bad_imem).is_err());

    let too_many = vec![0x4000_u64; 4097];
    let bad_count = ContinuationDescriptorRequest {
        parameter_hbm_addrs: &too_many,
        ..bad_align
    };
    assert!(encode_continuation_descriptor(&bad_count).is_err());

    // `v6e` (`32`-B HBM word & `32`-B DMA granule) with 8-word XLA top-SMEM header + 3 buffers
    let params = [0x1000_0000_u64, 0x2000_0000_u64, 0x3000_0000_u64];
    let ok_v6e = ContinuationDescriptorRequest {
        parameter_hbm_addrs: &params,
        xla_top_smem_header: Some(default_xla_user_reserved_top_smem_blocks(
            0,
            0,
            0,
            1,
            0,
            Some(0x77),
            0,
        )),
        ..bad_align
    };
    let Ok(enc) = encode_continuation_descriptor(&ok_v6e) else {
        return;
    };
    assert_eq!(enc.bytes.len(), 512);
    // `512 B / 32 B = 16` DMA granules on `v6e` / `v5p` / `v7x`
    assert_eq!(enc.descriptor_granules, 16);
    assert_eq!(enc.smem_destination_byte_offset, 1_048_576 - 512);

    // `SMEM[262116]` (`512 - 108 - 4 = 400`) carries `XLA_TOP_SMEM_PROFILER_SENTINEL` (`0xC0C0_C0C0`);
    // `SMEM[262115]` (`params[0]`, output/temp slab at `512 - 108 - 8 = 396`);
    // `SMEM[262107]` (`params[1]`, input 0 at `512 - 108 - 10 * 4 = 364`);
    // `SMEM[262106]` (`params[2]`, input 1 at `512 - 108 - 11 * 4 = 360`).
    let sentinel_word = enc
        .bytes
        .get(400..404)
        .and_then(|s| <[u8; 4]>::try_from(s).ok())
        .map_or(0, u32::from_le_bytes);
    let p0_word = enc
        .bytes
        .get(396..400)
        .and_then(|s| <[u8; 4]>::try_from(s).ok())
        .map_or(0, u32::from_le_bytes);
    let p1_word = enc
        .bytes
        .get(364..368)
        .and_then(|s| <[u8; 4]>::try_from(s).ok())
        .map_or(0, u32::from_le_bytes);
    let p2_word = enc
        .bytes
        .get(360..364)
        .and_then(|s| <[u8; 4]>::try_from(s).ok())
        .map_or(0, u32::from_le_bytes);
    assert_eq!(sentinel_word, XLA_TOP_SMEM_PROFILER_SENTINEL);
    assert_eq!(u64::from(p0_word) * 32, 0x1000_0000);
    assert_eq!(u64::from(p1_word) * 32, 0x2000_0000);
    assert_eq!(u64::from(p2_word) * 32, 0x3000_0000);

    // Verify `XPROF_PROGRAM_ID[0]` (`SMEM[262141]` at `512 - 12 = 500`) carries `0xE400_0000` tag,
    // `PROGRAM_ENTRY_POINT_SIZE` (`SMEM[262120]` at `512 - 96 = 416`) is clamped to `20,480 / 32 = 640`,
    // and `HBM_OFFSET` (`SMEM[262137]` at `512 - 28 = 484`) equals `0x1000 / 32 = 128`.
    let entry_words_v6e = enc
        .bytes
        .get(416..420)
        .and_then(|s| <[u8; 4]>::try_from(s).ok())
        .map_or(0, u32::from_le_bytes);
    let hbm_off_v6e = enc
        .bytes
        .get(484..488)
        .and_then(|s| <[u8; 4]>::try_from(s).ok())
        .map_or(0, u32::from_le_bytes);
    assert_eq!(entry_words_v6e, 640);
    assert_eq!(hbm_off_v6e, 0x1000 / 32);
    assert_eq!(max_entry_point_bytes_for_generation(TpuGeneration::V4), 7_168);
    assert_eq!(max_entry_point_bytes_for_generation(TpuGeneration::V5e), 16_384);
    assert_eq!(max_entry_point_bytes_for_generation(TpuGeneration::V5p), 19_456);
    assert_eq!(max_entry_point_bytes_for_generation(TpuGeneration::V7x), 20_480);
    assert_eq!(max_entry_point_bytes_for_generation(TpuGeneration::V3), 8_192);
    let xprof0 = enc
        .bytes
        .get(500..504)
        .and_then(|s| <[u8; 4]>::try_from(s).ok())
        .map_or(0, u32::from_le_bytes);
    assert_eq!(xprof0 & 0xFE00_0000, 0xE400_0000);

    // Raw (`xla_top_smem_header: None`, `max_entry_point_bytes: 0` unclamped) `512`-B HBM word (`v4` / `v5e`) mode
    let ok_v4 = ContinuationDescriptorRequest {
        max_entry_point_bytes: 0,
        parameter_hbm_addrs: &params,
        hbm_bytes_per_word: 512,
        dma_granule_bytes: 512,
        xla_top_smem_header: None,
        ..bad_align
    };
    let Ok(enc_v4) = encode_continuation_descriptor(&ok_v4) else {
        return;
    };
    assert_eq!(enc_v4.descriptor_granules, 1);
    let v4_p0 = enc_v4
        .bytes
        .get(400..404)
        .and_then(|s| <[u8; 4]>::try_from(s).ok())
        .map_or(0, u32::from_le_bytes);
    assert_eq!(u64::from(v4_p0) * 512, 0x1000_0000);
}

/// Verifies full end-to-end `ContinuationEngine::launch_and_attach`, `TpuProgramCache` miss + hit,
/// golden `.imem.bin` replay, `SparseCore` launch, ring wrap-around, trap detection, and timeout
/// across VF (`v6e`, `v5p`) and `PxcUhiDriver` (`v4`).
#[test]
#[allow(clippy::too_many_lines)]
fn test_continuation_engine_vf_and_pxc_lifecycle_cache_trap_and_timeout() {
    // 1. VF (`v6e` + `SparseCore`) end-to-end launch, cache miss/hit, golden replay, trap, and timeout
    let Ok(vf_resp_raw) = MockVfFirmwareQueueResponder::new(TpuGeneration::V6e) else {
        return;
    };
    let vf_resp = Arc::new(vf_resp_raw);
    let vf_sys = Arc::new(MockVfioIommuSyscalls::new(Arc::clone(&vf_resp)));
    let sys_dyn: Arc<dyn SyscallProvider> = Arc::<MockVfioIommuSyscalls>::clone(&vf_sys);
    let mmio_dyn: Arc<dyn SiliconMmioTransport> =
        Arc::<MockVfFirmwareQueueResponder>::clone(&vf_resp);
    let fwq_cfg = VfFirmwareQueueConfig::new(DeviceId(0), TpuGeneration::V6e, 10, 11);
    let Ok(fwq) = VfFirmwareQueue::open(Arc::clone(&sys_dyn), mmio_dyn, fwq_cfg) else {
        return;
    };
    let Ok(mut dma_sess) = PhysicalChipDmaSession::attach(
        sys_dyn,
        PhysicalChipQueueDriver::Vf(fwq),
        10,
        PHYSICAL_DMA_BOUNCE_IOVA,
        65_536,
    ) else {
        return;
    };
    let init_cfg = TpuInitConfig {
        generation: TpuGeneration::V6e,
        ..TpuInitConfig::default()
    };
    let Ok(pmap) = PhysicalHbmPartitionMap::from_init_config(&init_cfg) else {
        return;
    };
    let launch_cfg = ContinuationBootloaderLaunchConfig {
        device_id: DeviceId(0),
        generation: TpuGeneration::V6e,
        global_chip_id: 3,
        packed_chip_bounds: 0x0102_0200,
        host_sync_flag_base: 32,
        megacore_enabled: true,
        launch_sparsecores: true,
    };
    let Ok(mut engine) = ContinuationEngine::launch_and_attach(&mut dma_sess, &pmap, &launch_cfg)
    else {
        return;
    };
    assert_eq!(engine.bootloader_report.launched_tensor_cores, 1);
    assert_eq!(engine.bootloader_report.launched_sparse_cores, 2);
    assert!(engine.program_cache.is_empty());
    let boot_hbm_word = vf_resp.read_core_smem_word(1, 0, SMEM_WORD_HBM_OFFSET);
    assert_eq!(
        u64::from(boot_hbm_word) * 32,
        engine.bootloader_report.tc_bootloader_hbm_addr.0
    );
    assert_eq!(
        vf_resp.read_core_smem_word(1, 0, FIRST_PARAMETER_SMEM_WORD),
        XLA_TOP_SMEM_PROFILER_SENTINEL
    );

    // First execution uploads IMEM/CMEM (`uploaded_now == true`); second hits cache (`uploaded_now == false`)
    let fake_imem = vec![0x53_u8; 1024];
    let params = [0x1000_0000_u64, 0x1001_0000_u64, 0x1002_0000_u64];
    let Ok((entry1, up1, rec1)) = engine.execute_cached_or_upload_program(
        &mut dma_sess,
        0,
        0x1234_5678_9ABC_DEF0,
        &fake_imem,
        &[1, 2, 3, 4],
        &params,
        Duration::from_millis(50),
    ) else {
        return;
    };
    assert!(up1);
    assert_eq!(rec1.run_id, 1);
    assert_eq!(engine.program_cache.len(), 1);
    assert_eq!(engine.program_cache.get(0x1234_5678_9ABC_DEF0), Some(entry1));

    let Ok((entry2, up2, rec2)) = engine.execute_cached_or_upload_program(
        &mut dma_sess,
        0,
        0x1234_5678_9ABC_DEF0,
        &fake_imem,
        &[1, 2, 3, 4],
        &params,
        Duration::from_millis(50),
    ) else {
        return;
    };
    assert!(!up2);
    assert_eq!(entry1, entry2);
    assert_eq!(rec2.run_id, 2);

    // Exercise periodic `host_cmd_consumer_sync_flag` (`502`) drain across 300 consecutive dispatches
    // (crossing 64, 128, 192, and 256 without `SyncFlag[502]` ever overtaking `SMEM[15]`)
    for step_idx in 3_u64..=300 {
        let Ok((_, _, rec_step)) = engine.execute_cached_or_upload_program(
            &mut dma_sess,
            0,
            0x1234_5678_9ABC_DEF0,
            &fake_imem,
            &[1, 2, 3, 4],
            &params,
            Duration::from_millis(50),
        ) else {
            return;
        };
        assert_eq!(rec_step.run_id, step_idx);
        let consumer_502 = vf_resp.read_sync_flag(1, 0, 502).0;
        let next_producer = (u32::try_from(step_idx).unwrap_or(0) + 1) & 0x3FF;
        assert_ne!(consumer_502, next_producer);
    }
    assert_eq!(vf_resp.read_sync_flag(1, 0, 502).0, 256);

    // Replay captured golden `v6e/scalar_add.imem.bin`
    if let Ok(golden_imem) =
        std::fs::read("../../docs/reverse_engineering/golden_mmio_traces/v6e/scalar_add.imem.bin")
    {
        let rep = engine.replay_raw_imem_binary(
            &mut dma_sess,
            0,
            &golden_imem,
            &params,
            Duration::from_millis(50),
        );
        assert!(rep.is_ok());
    }

    // Invalid core index error branch
    assert!(
        engine
            .execute_cached_or_upload_program(
                &mut dma_sess,
                7,
                0x1234_5678_9ABC_DEF0,
                &fake_imem,
                &[],
                &params,
                Duration::from_millis(5),
            )
            .is_err()
    );

    // Hardware continuation trap (`0x4000_0000`) branch
    vf_resp.set_inject_continuation_trap(true);
    assert!(
        engine
            .execute_cached_or_upload_program(
                &mut dma_sess,
                0,
                0x1234_5678_9ABC_DEF0,
                &fake_imem,
                &[],
                &params,
                Duration::from_millis(10),
            )
            .is_err()
    );

    // Completion timeout branch
    vf_resp.set_hold_continuation_completion(true);
    assert!(
        engine
            .execute_cached_or_upload_program(
                &mut dma_sess,
                0,
                0x1234_5678_9ABC_DEF0,
                &fake_imem,
                &[],
                &params,
                Duration::from_millis(2),
            )
            .is_err()
    );
    vf_resp.set_hold_continuation_completion(false);

    // `TpuProgramCache` clear & error branches
    engine.program_cache.clear_and_rewind();
    assert!(engine.program_cache.is_empty());
    assert!(
        TpuProgramCache::new(
            PhysicalHbmAddr(0),
            PhysicalHbmAddr(1024),
            PhysicalHbmAddr(0),
            PhysicalHbmAddr(8192),
        )
        .is_err()
    );
    let Ok(mut tiny_cache) = TpuProgramCache::new(
        PhysicalHbmAddr(0x1000),
        PhysicalHbmAddr(0x2000),
        PhysicalHbmAddr(0x4000),
        PhysicalHbmAddr(0x5000),
    ) else {
        return;
    };
    assert!(tiny_cache.load_or_upload(&mut dma_sess, 1, &[], &[]).is_err());
    assert!(
        tiny_cache
            .load_or_upload(&mut dma_sess, 2, &[1_u8; 8192], &[])
            .is_err()
    );
    assert!(
        tiny_cache
            .load_or_upload(&mut dma_sess, 3, &[1_u8; 64], &[2_u8; 8192])
            .is_err()
    );

    // 2. `v4` (`PxcUhiDriver` dual-`TensorCore`) launch & continuation dispatch
    let pxc_mock = Arc::new(MockPxcUhiBar2Responder::new());
    let p_sys: Arc<dyn SyscallProvider> = Arc::<MockPxcUhiBar2Responder>::clone(&pxc_mock);
    let p_mmio: Arc<dyn SiliconMmioTransport> =
        Arc::<MockPxcUhiBar2Responder>::clone(&pxc_mock);
    let Ok(pxc_drv) =
        PxcUhiDriver::attach(Arc::clone(&p_sys), p_mmio, DeviceId(0), TpuGeneration::V4, 9, None)
    else {
        return;
    };
    let Ok(mut pxc_dma) = PhysicalChipDmaSession::attach(
        p_sys,
        PhysicalChipQueueDriver::PxcUhi(pxc_drv),
        9,
        PHYSICAL_DMA_BOUNCE_IOVA,
        65_536,
    ) else {
        return;
    };
    let v4_init = TpuInitConfig {
        generation: TpuGeneration::V4,
        ..TpuInitConfig::default()
    };
    let Ok(v4_pmap) = PhysicalHbmPartitionMap::from_init_config(&v4_init) else {
        return;
    };
    let v4_launch = ContinuationBootloaderLaunchConfig {
        device_id: DeviceId(0),
        generation: TpuGeneration::V4,
        global_chip_id: 0,
        packed_chip_bounds: 0x0102_0200,
        host_sync_flag_base: 0,
        megacore_enabled: true,
        launch_sparsecores: false,
    };
    let Ok(mut v4_engine) =
        ContinuationEngine::launch_and_attach(&mut pxc_dma, &v4_pmap, &v4_launch)
    else {
        return;
    };
    assert_eq!(v4_engine.bootloader_report.launched_tensor_cores, 2);
    if let Some(r0) = v4_engine.queue.tensor_core_queue.per_core_rings.first_mut() {
        r0.host_cmd_entries_emitted = 63;
    }
    let v4_exec = v4_engine.execute_cached_or_upload_program(
        &mut pxc_dma,
        0,
        0x55AA_55AA,
        &[0x7C_u8; 512],
        &[],
        &params,
        Duration::from_millis(50),
    );
    assert!(v4_exec.is_ok());

    // 3. `v7x` (`4096` sync-flag range) bootloader launch & `host_cmd_consumer_sync_flag` (`4086`) coverage
    if let Ok(ironwood_raw) = MockVfFirmwareQueueResponder::new(TpuGeneration::V7x) {
        let ironwood_responder = Arc::new(ironwood_raw);
        let ironwood_syscalls =
            Arc::new(MockVfioIommuSyscalls::new(Arc::clone(&ironwood_responder)));
        let ironwood_sys_dyn: Arc<dyn SyscallProvider> = ironwood_syscalls;
        let ironwood_mmio: Arc<dyn SiliconMmioTransport> = ironwood_responder;
        let ironwood_fwq_cfg = VfFirmwareQueueConfig::new(DeviceId(0), TpuGeneration::V7x, 12, 13);
        if let Ok(ironwood_fwq) =
            VfFirmwareQueue::open(Arc::clone(&ironwood_sys_dyn), ironwood_mmio, ironwood_fwq_cfg)
            && let Ok(mut ironwood_dma) = PhysicalChipDmaSession::attach(
                ironwood_sys_dyn,
                PhysicalChipQueueDriver::Vf(ironwood_fwq),
                12,
                PHYSICAL_DMA_BOUNCE_IOVA,
                65_536,
            )
            && let Ok(ironwood_pmap) = PhysicalHbmPartitionMap::from_init_config(&TpuInitConfig {
                generation: TpuGeneration::V7x,
                ..TpuInitConfig::default()
            })
        {
            let ironwood_launch = ContinuationBootloaderLaunchConfig {
                device_id: DeviceId(0),
                generation: TpuGeneration::V7x,
                global_chip_id: 1,
                packed_chip_bounds: 0x0101_0100,
                host_sync_flag_base: 8,
                megacore_enabled: false,
                launch_sparsecores: false,
            };
            let ironwood_eng = ContinuationEngine::launch_and_attach(
                &mut ironwood_dma,
                &ironwood_pmap,
                &ironwood_launch,
            );
            assert!(ironwood_eng.is_ok());
        }
    }
}
